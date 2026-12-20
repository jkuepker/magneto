// core/kernels/tests/test_p2p_allreduce_gpu.cpp — GPU tests for the 2-rank one-shot P2P-BAR AllReduce
// (`core/kernels/p2p_allreduce.{hpp,hip}`). CTest label `gpu` (file name matches MAGNETO_GPU_TEST_REGEX).
//
// Coverage:
//   1. Argument validation (wrong-device stream, misalignment, oversized payload, illegal aliasing, n=0).
//   2. Single-GPU loopback (peer == self): out = x + x [+ residual], BF16/FP32 in/out, odd tails,
//      in-place, parity alternation over consecutive calls, HipGraph capture + 10x replay.
//   3. Single-GPU two-rank (rank 0 on compute_stream, rank 1 on transfer_stream, same GPU): exercises
//      the real cross-rank protocol where only one GPU is available (skipped with a warning if the
//      runtime serializes the two streams: then rank 0 times out while rank 1 completes).
//   4. Dual-GPU 2-rank P2P-BAR AllReduce (GPU 0 <-> GPU 1, PCIe P2P): every dtype combination, residual,
//      tails, decode + prefill sizes, rank-0 == rank-1 BIT-EXACT and == CPU fixed-order reference, then
//      paired single-device HipGraphs (g0 on GPU 0, g1 on GPU 1, zero cross-device events) captured once
//      and replayed 10x with inputs varying with period 5 (stale-parity bugs show up as mismatches;
//      equal-input replays must be bit-identical). Skipped when < 2 GPUs; FAILS when 2 GPUs exist but
//      peer access is unavailable.
//   5. [P15-W4] 1-WG-per-token fused hc_write + RMSNorm (`k_p2p_allreduce_hc_write_norm_1wg`, own 1wg channel):
//      loopback T = 1..16 x wire x round on 1- and 8-block states, 0-bit-diff (h' AND hn) vs the multi-block fused
//      kernel, == launch_p2p_allreduce_hc_write == host h'; done_buf zeroing; an interleaved sequence of 1wg launches
//      (T = 4 -> 1 -> 16) with main-channel launches (generic AllReduce, hc_write, multi-block fused) on ONE state
//      (pair) -- loopback, single-GPU two-rank (two streams) and dual-GPU (nb = 32 / 1 / 8) -- rank0 == rank1 BITEXACT;
//      HipGraphs captured at different T replayed alternately (loopback + dual-GPU).
//      MAGNETO_Q4_P2P_1WG=2 (2 WGs / token for T <= kP2P1wg2MaxTokens = 16 since [P16-W9], was 4): every 1wg check above also runs mode 2,
//      0-bit-diff (h' AND hn) vs mode 1 and vs the multi-block fused kernel; mode-2 launches interleave with mode-1
//      launches on overlapping 1wg indices of one state (pair); a mode-2 graph joins the alternating replays.
//      MAGNETO_Q4_P2P_SPIN_SLEEP: knob plumbing; sleep = 1 really spins in the single-GPU two-rank 1wg sequence and the
//      dual-GPU nb = 8 pair, sleep = 0 in the single-GPU two-rank main-channel cases and dual-GPU nb = 32 / 1 (the
//      loopback sweep also alternates 0 / 1 per T, but loopback polls almost always hit on the first try).
//
//   6. [P16-W4] dual-GPU prefill hc_write modes (MAGNETO_Q4_P2P_PREFILL_MODE 0 legacy / 1 chunked / 2 copy-engine bulk
//      channel) and MAGNETO_Q4_P2P_1WG_PREFETCH on/off: for T = 256 / 1024 / 4096 (64-block state) and T = 300 / 777 (7-block
//      state: uneven slices + chunks) x round / exact, an interleaved sequence (large, T = 3, large, 1wg T = 7, F32 T = 16,
//      2-WG 1wg T = 4, large, 1wg T = 1) is run under {0, off} (== host h') and {0, on} / {1, on} / {2, on} / {2, off}: every
//      h / hn bitwise equal, rank0 == rank1; the resolved mode is CHECKed before each large call (no silent fallback). A mode-0
//      graph captured at T = 256 is replayed between eager mode-1 / mode-2 calls; a state created without mode 2 resolves
//      a later mode-2 request to mode 1.
//   7. [P16-W5] MAGNETO_Q4_P2P_PREFILL_MODE=3 (INT8 wire with per-64-element fp16 scales) on the dual-GPU states:
//      T = 256 / 1024 / 4096 (nb = 64) and 300 / 777 (nb = 7) with per-64-group magnitudes 1e-3 .. 1e3, zero rows and zero
//      groups, interleaved with small / 1wg calls: small calls bitwise == mode 0, large calls rank0 == rank1 BITEXACT,
//      rel_l2 < 5e-3 vs the exact-F32 host h', ~= the host INT8 model, zero non-finite, error word 0; NaN / Inf groups
//      propagate to exactly their group; the wire carries only ne + ne / 32 bytes (the rest of the bulk region stays 0);
//      defaults (prefill mode 3 since [P16-W8], 1wg prefetch off) when the env is unset; a mode-0 graph stays BF16 bit-exact.
//   8. [P16-W6] MAGNETO_Q4_P2P_PREFILL_MODE=4 (default; mode 3's INT8 wire split into 4 token chunks pipelined over the compute
//      stream + the device's transfer stream, per-chunk data / ack flags): every output (large AND small / 1wg calls, both ranks,
//      per-call and rank-major enqueue, back-to-back mode-4 calls, interleaved with main-channel calls) BITWISE equal to mode 3,
//      rank0 == rank1, rel_l2 < 5e-3 vs F32; T = 256 / 257 / 1024 / 4096 (nb = 64), 300 / 777 (nb = 7); NaN / Inf in three
//      different chunks propagate exactly like mode 3; a lone rank-0 mode-4 call times out (error word) instead of hanging; the
//      single-GPU loopback state runs mode 4 == mode 3 bitwise; mode 4 <-> mode 3 interleaving on one state pair; the override /
//      resolution table (mode 4 needs bulk buffers + pipe events, else resolves to 1 / 3).
//   9. [P16-W7] MAGNETO_Q4_P2P_PIPE_CHUNKS (default 2; override plumbing 4 -> 4, 3 -> 2, -1 -> default): the whole mode-4 suite runs
//      under C = 2 AND C = 4 (reduced T list for C = 4), every mode-4 config asserts that the pipe counter advanced by exactly the
//      number of large mode-4 calls (no silent demotion to mode 3); growing T (256 -> 257 -> 1024 -> 4096) with the chunk count
//      switching per call (2, 4, 2, 4 / 4, 2, 4, 2; per-call and rank-major enqueue) == mode 3 bitwise; mode 3 <-> 4 mixes under both
//      chunk counts; 50 back-to-back in-place mode-4 calls at T = 4096 (nb = 64 pair; fixed C = 2 and C alternating) == the identical
//      in-place mode-3 sequence bitwise (informational wall ms / call); a lone rank-0 mode-4 call times out cleanly under C = 4 and
//      C = 2 (the states' PRIVATE copy streams are drained, not `transfer_stream()`); a created bulk state owns a private non-blocking
//      copy stream (`own_copy_stream`, != the device's transfer stream). MAGNETO_Q4_P2P_1WG default 2 + the new 1wg mode 4 (4 WGs /
//      token for T <= 8, 32 channel indices): knob table (blocks_per_token T = 0, 1, 4, 5, 8, 9, 16, 17 -> 0, 4, 4, 4, 4, 1, 1, 0),
//      loopback sweep (0-bit-diff h AND hn vs mode 1 for T = 1..16), done_buf, the interleaved sequence (T = 8 uses all 32 indices;
//      rank0 == rank1, == mode 1 / multi-block references) and a mode-4 graph in the alternating replays (loopback, single-GPU
//      two-rank and dual-GPU).
//  10. [P16-W8] MAGNETO_Q4_P2P_PREFILL_MODE default 3 (mode 4 opt-in) and MAGNETO_Q4_P2P_BULK_OPT ([P16-W9]: default OFF = the legacy
//      mode-3 launch sequence, "1" opts in; every BULK_OPT = 1 case below sets the override explicitly; the gate fused into the INT8 pack, the ack + a u32 block-arrival counter fused into a two-vectors-per-thread
//      reduce kernel with one shuffled scale load per 8 lanes): knob plumbing; BULK_OPT = 1 vs 0 BITWISE equal on every output (both
//      ranks, per-call and rank-major enqueue, back-to-back calls, interleaved with small / 1wg calls) on the dual-GPU pairs and the
//      single-GPU loopback state; extra shapes (hidden 64 / 128 / 192 / 1024 / 2112, hc 1 / 2 / 3 / 4: the non-2048 and non-hc4
//      template branches) at T = 256 .. 4096; cross-mode sequences 2 / 3 / 4 with BULK_OPT on, off and DIFFERENT per rank (the wire
//      protocol is identical) with the bulk call counter / pipe call counter deltas and the arrival counter (must be 0) CHECKed; a lone
//      rank-0 mode-3 call times out cleanly and the arrival counter still returns to 0 (the ack + counter advance happen on error).
//      Mode-3 requests with T < 256 resolve to mode 0 (resolution table, see the earlier suites); hidden % 64 != 0 (96, 2080) demotes
//      to mode 2 at launch (invisible to the resolver): BULK_OPT 1 / 0 are both bitwise == a plain mode-2 run, the fused INT8 kernels never
//      engage (bulk counter +1 per call, pipe counter unchanged, arrival counter 0).
//  11. [P16-W9] (a) MAGNETO_Q4_P2P_BULK_OPT default flipped to 0 (knob plumbing); (b) kP2P1wg2MaxTokens 4 -> 16: blocks_per_token table
//      under mode 2 (T = 5 / 8 / 16 -> 2, T = 17 / 32 -> 0, default-mode check), T = 8 / 16 mode-2 launches == host h' == multi-block fused
//      (loopback nb = 1 / 8) and a T = 8 mode-2 launch in the interleaved 1wg sequences (loopback, single-GPU two-rank, dual-GPU);
//      (c) MAGNETO_Q4_P2P_PREFILL_MODE=5 (opt-in; default stays 3): direct BAR1 INT8 posted-write fused single-kernel main-channel
//      AllReduce. Override clamp (>= 5 -> 5), resolution tables (5 resolves like 2 / 3 / 4, to 1 without bulk buffers, to 0 under capture
//      / T < 256 / F32 wire); dual-GPU nb = 64 (T = 256 / 512 / 1024) and nb = 7 (T = 300 / 777) + single-GPU loopback: every output (large
//      AND small / 1wg calls, h AND hn, both ranks, per-call and rank-major enqueue) BITWISE == mode 3 (0-bit-diff), rel_l2 < 5e-3 vs F32,
//      nonfinite == 0, the main-channel seq[b] advanced on EVERY block by exactly the main-channel call count while the bulk / pipe counters
//      stayed put (a silent demotion to another path is caught); cross-mode sequences 5 / 3 / 0 (/ 1 / 2 / 4, BULK_OPT on / off) on ONE
//      state pair, per-call and rank-major: each output == its mode's reference and the main / bulk / pipe counters add up (main-channel
//      and bulk-channel epochs / parities stay in lockstep); a mode-0 graph replayed between eager mode-5 calls; extra shapes (hidden 64
//      .. 2112, hc 1 .. 4: the non-2048 / non-hc4 branches) == mode 3; hidden % 64 != 0 (96, 2080) demotes to mode 2 at launch; a fresh
//      pair with NaN / Inf (confined to their 64-element groups, == mode 3) and the wire layout (peer's recv[1] == own local_send, only
//      ne + ne / 32 bytes, bulk region untouched); a lone rank-0 mode-5 call times out cleanly (every seq[b] == 1, h untouched).
//
// Every state carries a bounded `spin_limit` and the process has a wall-clock watchdog, so a protocol
// bug fails the test instead of hanging a shared GPU.

#include "p2p_allreduce.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <cstdio>

#ifdef MAGNETO_ENABLE_HIP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace magneto;
using namespace magneto::k_p2p;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (!(cond)) {                                                                       \
            ++g_failures;                                                                    \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                                    \
    } while (0)

#define CHECK_OK(expr)                                                                       \
    do {                                                                                     \
        ++g_checks;                                                                          \
        const ::magneto::Status _st = (expr);                                                \
        if (!_st.ok()) {                                                                     \
            ++g_failures;                                                                    \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s -> %s\n", __FILE__, __LINE__,    \
                         #expr, _st.message.c_str());                                        \
        }                                                                                    \
    } while (0)

// Failed polls before error-out (>= 4M load round trips, i.e. seconds, with or without MAGNETO_Q4_P2P_SPIN_SLEEP).
constexpr uint64_t kTestSpinLimit   = 1ULL << 22;
constexpr int      kWatchdogSeconds = 2400;  // [P16-W4/W6/W7] the T = 4096 prefill parity sweeps move ~10s of GBs of host <-> device data
constexpr uint64_t kPinnedCap       = 64ULL << 20;

// Backup for `spin_limit`: abort the whole process (tearing down the GPU contexts) if it ever wedges.
class Watchdog {
public:
    explicit Watchdog(int seconds) {
        th_ = std::thread([this, seconds]() {
            for (int i = 0; i < seconds * 10; ++i) {
                if (done_.load(std::memory_order_acquire)) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::fprintf(stderr, "[FAIL] test_p2p_allreduce_gpu: watchdog expired after %d s\n", seconds);
            std::_Exit(1);
        });
    }
    ~Watchdog() {
        done_.store(true, std::memory_order_release);
        if (th_.joinable()) th_.join();
    }
    Watchdog(const Watchdog&)            = delete;
    Watchdog& operator=(const Watchdog&) = delete;

private:
    std::atomic<bool> done_{false};
    std::thread       th_;
};

// ---------------------------------------------------------------------------------------------------
// CPU reference (FP32 IEEE adds in fixed rank order, RNE BF16 cast — identical to the kernel)
// ---------------------------------------------------------------------------------------------------
float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

using Bytes = std::vector<uint8_t>;

float get_elem(const Bytes& v, P2PDType dt, uint64_t i) {
    if (dt == P2PDType::BF16) {
        uint16_t h;
        std::memcpy(&h, v.data() + i * 2u, 2u);
        return bf16_to_f32(h);
    }
    float f;
    std::memcpy(&f, v.data() + i * 4u, 4u);
    return f;
}

void put_elem(Bytes* v, P2PDType dt, uint64_t i, float f) {
    if (dt == P2PDType::BF16) {
        const uint16_t h = f32_to_bf16(f);
        std::memcpy(v->data() + i * 2u, &h, 2u);
    } else {
        std::memcpy(v->data() + i * 4u, &f, 4u);
    }
}

// Deterministic data with mixed magnitudes (exercises rounding / cancellation, no NaN / Inf).
Bytes make_data(P2PDType dt, uint64_t n, uint32_t seed) {
    Bytes    v(n * p2p_dtype_bytes(dt));
    uint64_t s = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
    for (uint64_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const int   mant  = static_cast<int>(s % 20001u) - 10000;
        const int   e     = static_cast<int>((s >> 32) % 13u) - 6;
        const float scale = (e >= 0) ? static_cast<float>(1u << e) : 1.0f / static_cast<float>(1u << (-e));
        put_elem(&v, dt, i, static_cast<float>(mant) / 1024.0f * scale);
    }
    return v;
}

Bytes reference(const Bytes& x_rank0, const Bytes& x_rank1, const Bytes* res, uint64_t n, P2PDType in_dt,
                P2PDType out_dt) {
    Bytes out(n * p2p_dtype_bytes(out_dt));
    for (uint64_t i = 0; i < n; ++i) {
        float s = get_elem(x_rank0, in_dt, i) + get_elem(x_rank1, in_dt, i);
        if (res != nullptr) s = s + get_elem(*res, out_dt, i);
        put_elem(&out, out_dt, i, s);
    }
    return out;
}

const char* dt_name(P2PDType t) {
    return t == P2PDType::BF16 ? "bf16" : "f32";
}

// ---------------------------------------------------------------------------------------------------
// One rank's per-case device buffers
// ---------------------------------------------------------------------------------------------------
struct RankBufs {
    DeviceBuffer in;
    DeviceBuffer out;
    DeviceBuffer res;
};

Status alloc_rank_bufs(HipDevice& dev, uint64_t n, P2PDType in_dt, P2PDType out_dt, bool with_res, RankBufs* b) {
    if (Status st = dev.alloc_device(n * p2p_dtype_bytes(in_dt), &b->in); !st.ok()) return st;
    if (Status st = dev.alloc_device(n * p2p_dtype_bytes(out_dt), &b->out); !st.ok()) return st;
    if (with_res) {
        if (Status st = dev.alloc_device(n * p2p_dtype_bytes(out_dt), &b->res); !st.ok()) return st;
    }
    return Status::Ok();
}

P2PAllReduceArgs make_args(const RankBufs& b, uint64_t n, P2PDType in_dt, P2PDType out_dt, bool in_place) {
    P2PAllReduceArgs a;
    a.input     = b.in.view();
    a.output    = in_place ? b.in.view() : b.out.view();
    a.residual  = b.res.valid() ? b.res.view() : DeviceView{};
    a.num_elems = n;
    a.in_dtype  = in_dt;
    a.out_dtype = out_dt;
    return a;
}

Bytes download(HipStream& s, const DeviceBuffer& b, uint64_t bytes) {
    Bytes h(bytes);
    if (!s.download_sync(b.view(), h.data(), bytes).ok()) h.clear();
    return h;
}

bool check_errors(HipStream& s0, const P2PAllReduceState& a, HipStream& s1, const P2PAllReduceState& b,
                  uint32_t* e0, uint32_t* e1) {
    *e0 = 0xFFFFFFFFu;
    *e1 = 0xFFFFFFFFu;
    const bool ok0 = p2p_allreduce_read_error(s0, a, e0).ok();
    const bool ok1 = p2p_allreduce_read_error(s1, b, e1).ok();
    return ok0 && ok1 && *e0 == 0u && *e1 == 0u;
}

// ---------------------------------------------------------------------------------------------------
// Two-rank eager case (ranks may share a GPU). Returns false (and leaves *timed_out) on spin timeout.
// ---------------------------------------------------------------------------------------------------
struct CaseSpec {
    uint64_t n;
    P2PDType in_dt;
    P2PDType out_dt;
    bool     with_res;
    bool     in_place;
};

std::string case_name(const CaseSpec& c) {
    return std::string(dt_name(c.in_dt)) + "->" + dt_name(c.out_dt) + (c.with_res ? "+res" : "") +
           (c.in_place ? " in-place" : "") + " n=" + std::to_string(c.n);
}

void run_two_rank_case(HipDevice& d0, HipStream& st0, P2PAllReduceState& s0,
                       HipDevice& d1, HipStream& st1, P2PAllReduceState& s1,
                       const CaseSpec& c, uint32_t seed, bool* timed_out_rank0_only) {
    *timed_out_rank0_only = false;
    const uint64_t n = c.n;
    RankBufs b0, b1;
    CHECK_OK(alloc_rank_bufs(d0, n, c.in_dt, c.out_dt, c.with_res, &b0));
    CHECK_OK(alloc_rank_bufs(d1, n, c.in_dt, c.out_dt, c.with_res, &b1));
    const Bytes x0  = make_data(c.in_dt, n, seed);
    const Bytes x1  = make_data(c.in_dt, n, seed + 1000u);
    const Bytes res = c.with_res ? make_data(c.out_dt, n, seed + 2000u) : Bytes{};
    CHECK_OK(st0.upload_sync(x0.data(), b0.in.view(), x0.size()));
    CHECK_OK(st1.upload_sync(x1.data(), b1.in.view(), x1.size()));
    if (c.with_res) {
        CHECK_OK(st0.upload_sync(res.data(), b0.res.view(), res.size()));
        CHECK_OK(st1.upload_sync(res.data(), b1.res.view(), res.size()));
    }

    // Enqueue BOTH ranks before synchronizing either (they handshake with each other).
    CHECK_OK(launch_p2p_allreduce(st0, s0, make_args(b0, n, c.in_dt, c.out_dt, c.in_place)));
    CHECK_OK(launch_p2p_allreduce(st1, s1, make_args(b1, n, c.in_dt, c.out_dt, c.in_place)));
    CHECK_OK(st0.synchronize());
    CHECK_OK(st1.synchronize());

    uint32_t e0 = 0, e1 = 0;
    if (!check_errors(st0, s0, st1, s1, &e0, &e1)) {
        *timed_out_rank0_only = (e0 == kP2PErrSpinTimeout && e1 == 0u);
        if (!*timed_out_rank0_only) {
            ++g_failures;
            std::fprintf(stderr, "  [FAIL] %s: error words rank0=0x%x rank1=0x%x\n", case_name(c).c_str(), e0, e1);
        }
        CHECK_OK(p2p_allreduce_reset(st0, s0, st1, s1));
        return;
    }

    const uint64_t out_bytes = n * p2p_dtype_bytes(c.out_dt);
    const Bytes    o0        = download(st0, c.in_place ? b0.in : b0.out, out_bytes);
    const Bytes    o1        = download(st1, c.in_place ? b1.in : b1.out, out_bytes);
    const Bytes    ref       = reference(x0, x1, c.with_res ? &res : nullptr, n, c.in_dt, c.out_dt);
    const bool     eq_ref    = (o0 == ref);
    const bool     eq_ranks  = (o0 == o1);
    CHECK(eq_ref);
    CHECK(eq_ranks);
    std::printf("  %-34s rank0==ref %s, rank0==rank1 %s\n", case_name(c).c_str(), eq_ref ? "BITEXACT" : "MISMATCH",
                eq_ranks ? "BITEXACT" : "MISMATCH");
}

// ---------------------------------------------------------------------------------------------------
// [P15-W4] fused hc_write + RMSNorm helpers (H = 2048, hc = 4): 1wg kernel vs multi-block fused kernel vs hc_write
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kH  = kP2PNormHidden;  // 2048
constexpr uint32_t kHc = kP2PNormHc;      // 4

std::vector<float> to_f32(const Bytes& b) {
    std::vector<float> v(b.size() / 4u);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

std::vector<uint16_t> to_u16(const Bytes& b) {
    std::vector<uint16_t> v(b.size() / 2u);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

// Both ranks hold the replicated residual h / gains inj; the partials x0 (rank 0) / x1 (rank 1) differ.
struct NormInputs {
    uint32_t              T = 0;
    std::vector<float>    x0, x1;  // [T, 2048]
    std::vector<uint16_t> h;       // [T, 4, 2048] BF16
    std::vector<float>    inj;     // [T, 4]
};

NormInputs make_norm_inputs(uint32_t T, uint32_t seed, bool loopback) {
    NormInputs in;
    in.T  = T;
    in.x0 = to_f32(make_data(P2PDType::F32, uint64_t(T) * kH, seed));
    in.x0[0] = -0.0f;
    in.x1 = loopback ? in.x0 : to_f32(make_data(P2PDType::F32, uint64_t(T) * kH, seed + 1u));
    in.h  = to_u16(make_data(P2PDType::BF16, uint64_t(T) * kHc * kH, seed + 2u));
    in.inj.resize(size_t(T) * kHc);
    for (size_t i = 0; i < in.inj.size(); ++i) in.inj[i] = 0.125f + 0.0625f * static_cast<float>((i * 7u + seed) % 29u);
    return in;
}

// h' = bf16(bf16(h) + inj * y) with y = x_rank0 + x_rank1 [wire: of the BF16-rounded partials] [round: 1x BF16 RNE].
// The product is exact in double and rounded once to FP32; the double add + FP32 rounding is innocuous double
// rounding (53 >= 2 * 24 + 2), so this equals the kernel's FP32 (h + (w * y)) without contraction.
std::vector<uint16_t> ref_hc_write(const NormInputs& in, uint32_t T, bool rnd, bool wire) {
    std::vector<uint16_t> out(in.h.begin(), in.h.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kHc * kH));
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < kH; ++c) {
            float a = in.x0[t * kH + c], b = in.x1[t * kH + c];
            if (wire) {
                a = bf16_to_f32(f32_to_bf16(a));
                b = bf16_to_f32(f32_to_bf16(b));
            }
            float y = a + b;
            if (rnd) y = bf16_to_f32(f32_to_bf16(y));
            for (size_t s = 0; s < kHc; ++s) {
                uint16_t&    hb  = out[(t * kHc + s) * kH + c];
                const float  w   = in.inj[t * kHc + s];
                const float  pf  = static_cast<float>(static_cast<double>(w) * static_cast<double>(y));
                const double sum = static_cast<double>(bf16_to_f32(hb)) + static_cast<double>(pf);
                hb               = f32_to_bf16(static_cast<float>(sum));
            }
        }
    }
    return out;
}

struct RankNorm {
    DeviceBuffer x, h, inj, hn;
};

// Rank `rank` buffers for the first T tokens of `in` (x = x0 or x1, fresh copy of h, hn poisoned with 0xFF).
void alloc_rank_norm(HipDevice& d, HipStream& st, const NormInputs& in, uint32_t T, int rank, RankNorm* b) {
    const std::vector<float>& x = (rank == 0) ? in.x0 : in.x1;
    CHECK_OK(d.alloc_device(uint64_t(T) * kH * 4u, &b->x));
    CHECK_OK(d.alloc_device(uint64_t(T) * kHc * kH * 2u, &b->h));
    CHECK_OK(d.alloc_device(uint64_t(T) * kHc * 4u, &b->inj));
    CHECK_OK(d.alloc_device(uint64_t(T) * kHc * kH * 4u, &b->hn));
    CHECK_OK(st.upload_sync(x.data(), b->x.view(), uint64_t(T) * kH * 4u));
    CHECK_OK(st.upload_sync(in.h.data(), b->h.view(), uint64_t(T) * kHc * kH * 2u));
    CHECK_OK(st.upload_sync(in.inj.data(), b->inj.view(), uint64_t(T) * kHc * 4u));
    CHECK_OK(st.memset_async(b->hn.view(), 0xFFu, b->hn.size()));
    CHECK_OK(st.synchronize());
}

void reload_h(HipStream& st, const NormInputs& in, uint32_t T, RankNorm& b) {
    CHECK_OK(st.upload_sync(in.h.data(), b.h.view(), uint64_t(T) * kHc * kH * 2u));
}

// mode: 1 = 1wg kernel (1 WG / token), 2 = 1wg kernel with 2 WGs / token for T <= kP2P1wg2MaxTokens (= 16, every 1wg T),
// 4 = [P16-W7] 1wg kernel with 4 WGs / token (one stream each, up to 32 channel indices) for T <= kP2P1wg4MaxTokens (1 above),
// 0 = multi-block fused kernel (the dispatch knob is read at launch time on the host; callers reset it to -1).
Status launch_norm(HipStream& st, const P2PAllReduceState& s, RankNorm& b, const DeviceBuffer& nw, uint32_t T,
                   bool rnd, bool wire, int mode, void* done = nullptr) {
    p2p_set_1wg_override_for_test(mode);
    P2PHcWriteNormArgs a;
    a.input      = b.x.view();
    a.h          = b.h.view();
    a.inj        = b.inj.view();
    a.norm_w     = nw.view();
    a.hn         = b.hn.view();
    a.num_tokens = T;
    a.eps        = 1e-6f;
    a.round_bf16 = rnd;
    a.wire_bf16  = wire;
    a.done_buf   = done;
    return launch_p2p_allreduce_hc_write_norm(st, s, a);
}

Status launch_hcw(HipStream& st, const P2PAllReduceState& s, RankNorm& b, uint32_t T, bool rnd, bool wire) {
    P2PAllReduceHcWriteArgs a;
    a.input      = b.x.view();
    a.h          = b.h.view();
    a.inj        = b.inj.view();
    a.num_tokens = T;
    a.hidden     = kH;
    a.hc         = kHc;
    a.round_bf16 = rnd;
    a.wire_bf16  = wire;
    return launch_p2p_allreduce_hc_write(st, s, a);
}

template <class E>
std::vector<E> dl_vec(HipStream& st, const DeviceBuffer& b, size_t n) {
    std::vector<E> v(n);
    if (!st.download_sync(b.view(), v.data(), n * sizeof(E)).ok()) v.clear();
    return v;
}

struct NormOut {
    std::vector<uint16_t> h;
    std::vector<float>    hn;
};

NormOut dl_norm(HipStream& st, const RankNorm& b, uint32_t T) {
    return {dl_vec<uint16_t>(st, b.h, size_t(T) * kHc * kH), dl_vec<float>(st, b.hn, size_t(T) * kHc * kH)};
}

template <class E>
bool same_bits(const std::vector<E>& a, const std::vector<E>& b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(E)) == 0;
}

std::string norm_tag(const char* where, uint32_t T, bool rnd, bool wire) {
    return std::string(where) + " T=" + std::to_string(T) + (wire ? " wire_bf16" : " wire_f32") +
           (rnd ? " round" : " exact");
}

// One rank of a 1-rank (loopback: x1 == x0, peer == self) or 2-rank (s0 <-> s1) group.
struct RankCtx {
    HipDevice*         d;
    HipStream*         st;
    P2PAllReduceState* s;
};

// Error words of every rank; on a failure the group is jointly reset. Returns 0 = clean, 1 = rank 0 alone timed
// out while rank 1 completed (two streams serialized on one GPU), 2 = any other error.
int group_errors(const std::vector<RankCtx>& rk) {
    uint32_t e[2] = {0u, 0u};
    for (size_t r = 0; r < rk.size(); ++r) {
        e[r] = 0xFFFFFFFFu;
        CHECK_OK(p2p_allreduce_read_error(*rk[r].st, *rk[r].s, &e[r]));
    }
    if (e[0] == 0u && e[1] == 0u) return 0;
    const RankCtx& b = rk.back();
    CHECK_OK(p2p_allreduce_reset(*rk[0].st, *rk[0].s, *b.st, *b.s));
    return (rk.size() == 2u && e[0] == kP2PErrSpinTimeout && e[1] == 0u) ? 1 : 2;
}

void sync_group(const std::vector<RankCtx>& rk) {
    for (const RankCtx& c : rk) CHECK_OK(c.st->synchronize());
}

// [P16-W7] A rank's mode-4 pipe call counter (ctrl pipe line, word 0): advances by exactly 1 per pipelined mode-4 call, never for
// a call that demoted to mode 3 (so a before / after delta catches a silent launch-time demotion the resolver check cannot see).
// Synchronous: the download is stream-ordered behind everything already enqueued on the rank's launch stream.
uint64_t pipe_seq_of(const RankCtx& c) {
    uint64_t v = ~uint64_t(0);
    CHECK_OK(c.st->download_sync(c.s->ctrl.view(kP2PCtrlBulkPipeOffset, sizeof(uint64_t)), &v, sizeof(uint64_t)));
    return v;
}

std::vector<DeviceBuffer> upload_norm_w(const std::vector<RankCtx>& rk, uint32_t seed) {
    const std::vector<uint16_t> nw = to_u16(make_data(P2PDType::BF16, uint64_t(kHc) * kH, seed));
    std::vector<DeviceBuffer>   out(rk.size());
    for (size_t r = 0; r < rk.size(); ++r) {
        CHECK_OK(rk[r].d->alloc_device(uint64_t(kHc) * kH * 2u, &out[r]));
        CHECK_OK(rk[r].st->upload_sync(nw.data(), out[r].view(), uint64_t(kHc) * kH * 2u));
    }
    return out;
}

// [P15-W4] The cross-call / cross-kernel stress the loopback parity sweep cannot provide: on ONE state (pair) it
// interleaves 1wg launches (grid = T, or 2T in mode 2, on the 1wg channel, T varying 4 -> 1 -> 16) with main-channel launches (generic
// AllReduce, hc_write, multi-block fused) that reuse the same recv slot / parity scheme, all enqueued back-to-back
// before any synchronization. Every output must be rank0 == rank1 bitwise and equal to its reference (host h', the
// multi-block fused kernel's hn, the host AllReduce). Returns false only for `allow_serialized` + serialized streams.
bool run_norm_sequence(const std::vector<RankCtx>& rk, uint32_t seed, bool allow_serialized, const char* label) {
    const bool                      loopback = (rk.size() == 1u);
    const std::vector<DeviceBuffer> nw       = upload_norm_w(rk, seed + 90u);
    bool                            all_ok   = true;
    for (const bool wire : {false, true}) {
        for (const bool rnd : {false, true}) {
            const NormInputs i4  = make_norm_inputs(4u, seed + 1u, loopback);
            const NormInputs i1  = make_norm_inputs(1u, seed + 11u, loopback);
            const NormInputs i16 = make_norm_inputs(16u, seed + 21u, loopback);
            const NormInputs i3  = make_norm_inputs(3u, seed + 31u, loopback);
            const NormInputs i8  = make_norm_inputs(8u, seed + 37u, loopback);
            const uint64_t   n_ar = 5u * 2048u + 3u;
            const Bytes      ax[2] = {make_data(P2PDType::F32, n_ar, seed + 41u),
                                      make_data(P2PDType::F32, n_ar, seed + (loopback ? 41u : 42u))};
            seed += 50u;

            // a* = mode 1, b* = mode 2 (2 WGs / token at T = 4 and T = 1), c* = [P16-W7] mode 4 (4 WGs / token at T = 4 and
            // T = 8: 16 / 32 indices), e* = multi-block fused reference.
            // [P16-W9] b8 = mode 2 at T = 8 (2 WGs / token, 16 indices overlapping c8's 32).
            RankNorm a4[2], b4[2], c4[2], e4[2], a1[2], b1[2], e1[2], a16[2], e16[2], w3[2], a8[2], b8[2], c8[2], e8[2];
            RankBufs ar[2];
            for (size_t r = 0; r < rk.size(); ++r) {
                const int rr = static_cast<int>(r);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &a4[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &b4[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &e4[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i1, 1u, rr, &a1[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i1, 1u, rr, &b1[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i1, 1u, rr, &e1[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i16, 16u, rr, &a16[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i16, 16u, rr, &e16[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i3, 3u, rr, &w3[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &c4[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i8, 8u, rr, &a8[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i8, 8u, rr, &b8[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i8, 8u, rr, &c8[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, i8, 8u, rr, &e8[r]);
                CHECK_OK(alloc_rank_bufs(*rk[r].d, n_ar, P2PDType::F32, P2PDType::BF16, false, &ar[r]));
                CHECK_OK(rk[r].st->upload_sync(ax[r].data(), ar[r].in.view(), ax[r].size()));
            }

            // Enqueue every step on every rank before synchronizing (ranks handshake with each other). Mode-2 launches
            // (1wg indices 0..1 at T = 1, 0..7 at T = 4) and [P16-W7] mode-4 launches (indices 0..15 at T = 4, 0..31 at T = 8:
            // every index of the channel) interleave with mode-1 launches on the same indices.
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, a4[r], nw[r], 4u, rnd, wire, 1));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, c8[r], nw[r], 8u, rnd, wire, 4));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, a8[r], nw[r], 8u, rnd, wire, 1));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, b8[r], nw[r], 8u, rnd, wire, 2));  // [P16-W9]
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, c4[r], nw[r], 4u, rnd, wire, 4));
            for (size_t r = 0; r < rk.size(); ++r) {
                CHECK_OK(launch_p2p_allreduce(*rk[r].st, *rk[r].s,
                                              make_args(ar[r], n_ar, P2PDType::F32, P2PDType::BF16, false)));
            }
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, b1[r], nw[r], 1u, rnd, wire, 2));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, a1[r], nw[r], 1u, rnd, wire, 1));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, w3[r], 3u, rnd, wire));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e4[r], nw[r], 4u, rnd, wire, 0));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, b4[r], nw[r], 4u, rnd, wire, 2));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, a16[r], nw[r], 16u, rnd, wire, 1));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e1[r], nw[r], 1u, rnd, wire, 0));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e16[r], nw[r], 16u, rnd, wire, 0));
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e8[r], nw[r], 8u, rnd, wire, 0));
            p2p_set_1wg_override_for_test(-1);
            sync_group(rk);

            const std::string tag = std::string(label) + (wire ? " wire_bf16" : " wire_f32") + (rnd ? " round" : " exact");
            const int         ge  = group_errors(rk);
            if (ge == 1 && allow_serialized) return false;
            CHECK(ge == 0);
            if (ge != 0) {
                std::fprintf(stderr, "  [FAIL] %s: error word set\n", tag.c_str());
                return true;
            }

            bool ok = true;
            // fused1 = mode 1, fused2 = mode 2 (nullable), fused4 = mode 4 (nullable), multi = multi-block fused reference.
            const auto check_pair = [&](const RankNorm* fused1, const RankNorm* fused2, const RankNorm* fused4,
                                        const RankNorm* multi, const NormInputs& in, uint32_t T) {
                const std::vector<uint16_t> href = ref_hc_write(in, T, rnd, wire);
                const NormOut               f0   = dl_norm(*rk[0].st, fused1[0], T);
                const NormOut               m0   = dl_norm(*rk[0].st, multi[0], T);
                bool c = same_bits(f0.h, href) && same_bits(m0.h, href) && same_bits(f0.hn, m0.hn);
                for (const RankNorm* fx : {fused2, fused4}) {
                    if (fx == nullptr) continue;
                    const NormOut g0 = dl_norm(*rk[0].st, fx[0], T);
                    const bool    c2 = same_bits(g0.h, f0.h) && same_bits(g0.hn, f0.hn);
                    if (!c2) std::fprintf(stderr, "  [FAIL] %s: T=%u 2wg / 4wg / 1wg mismatch\n", tag.c_str(), T);
                    c = c && c2;
                }
                if (rk.size() == 2u) {
                    const NormOut f1 = dl_norm(*rk[1].st, fused1[1], T);
                    const NormOut m1 = dl_norm(*rk[1].st, multi[1], T);
                    c = c && same_bits(f1.h, f0.h) && same_bits(f1.hn, f0.hn) && same_bits(m1.hn, m0.hn);
                    for (const RankNorm* fx : {fused2, fused4}) {
                        if (fx == nullptr) continue;
                        const NormOut g1 = dl_norm(*rk[1].st, fx[1], T);
                        c = c && same_bits(g1.h, f0.h) && same_bits(g1.hn, f0.hn);
                    }
                }
                if (!c) std::fprintf(stderr, "  [FAIL] %s: T=%u 1wg / 2wg / 4wg / multi-block mismatch\n", tag.c_str(), T);
                ok = ok && c;
            };
            check_pair(a4, b4, c4, e4, i4, 4u);
            check_pair(a1, b1, nullptr, e1, i1, 1u);
            check_pair(a16, nullptr, nullptr, e16, i16, 16u);
            check_pair(a8, b8, c8, e8, i8, 8u);  // [P16-W9] 1wg == 2wg (T = 8) == 4wg == multi-block == host h'
            {
                const std::vector<uint16_t> href = ref_hc_write(i3, 3u, rnd, wire);
                bool c = same_bits(dl_vec<uint16_t>(*rk[0].st, w3[0].h, href.size()), href);
                if (rk.size() == 2u) c = c && same_bits(dl_vec<uint16_t>(*rk[1].st, w3[1].h, href.size()), href);
                if (!c) std::fprintf(stderr, "  [FAIL] %s: interleaved hc_write T=3 mismatch\n", tag.c_str());
                ok = ok && c;
            }
            {
                const Bytes ref = reference(ax[0], ax[rk.size() == 2u ? 1u : 0u], nullptr, n_ar, P2PDType::F32,
                                            P2PDType::BF16);
                bool c = (download(*rk[0].st, ar[0].out, n_ar * 2u) == ref);
                if (rk.size() == 2u) c = c && (download(*rk[1].st, ar[1].out, n_ar * 2u) == ref);
                if (!c) std::fprintf(stderr, "  [FAIL] %s: interleaved generic AllReduce mismatch\n", tag.c_str());
                ok = ok && c;
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }
    std::printf("  %s (spin_sleep=%u): 1wg(T=4) / 4wg(T=8) / 1wg(T=8) / 4wg(T=4) / AR / 2wg(T=1) / 1wg(T=1) / hc_write(T=3) / "
                "fused(T=4) / 2wg(T=4) / 1wg(T=16) / fused(T=1,16,8) x wire x round: %s\n",
                label, p2p_spin_sleep(), all_ok ? "rank0==rank1 BITEXACT, ==ref BITEXACT, 2wg==4wg==1wg BITEXACT" : "FAILURES");
    return true;
}

// [P15-W4] Graphs captured at DIFFERENT T / 1wg mode on one state (pair), replayed in rotation: G4 = 1wg(T=4, wire_f32
// exact) + a main-channel generic AllReduce, G1 = 1wg(T=1, wire_bf16 round), G2 = 2wg(mode 2, T=4, wire_f32 exact;
// 1wg indices 0..7, overlapping G4's 0..3). h is re-uploaded before each replay; outputs must match the eager
// multi-block fused kernel bitwise (rank0 == rank1).
void run_norm_graphs(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    const bool                      loopback = (rk.size() == 1u);
    const std::vector<DeviceBuffer> nw       = upload_norm_w(rk, seed + 90u);
    const NormInputs                i4       = make_norm_inputs(4u, seed + 1u, loopback);
    const NormInputs                i1       = make_norm_inputs(1u, seed + 11u, loopback);
    const NormInputs                i8       = make_norm_inputs(8u, seed + 17u, loopback);
    const uint64_t                  n_ar     = 2u * 2048u + 1u;
    const Bytes ax[2] = {make_data(P2PDType::F32, n_ar, seed + 41u), make_data(P2PDType::F32, n_ar, seed + (loopback ? 41u : 42u))};

    RankNorm e4[2], e1[2], e8[2], g4[2], g1[2], g2[2], g8[2];
    RankBufs ar[2];
    for (size_t r = 0; r < rk.size(); ++r) {
        const int rr = static_cast<int>(r);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &e4[r]);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i1, 1u, rr, &e1[r]);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i8, 8u, rr, &e8[r]);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &g4[r]);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i1, 1u, rr, &g1[r]);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i4, 4u, rr, &g2[r]);
        alloc_rank_norm(*rk[r].d, *rk[r].st, i8, 8u, rr, &g8[r]);
        CHECK_OK(alloc_rank_bufs(*rk[r].d, n_ar, P2PDType::F32, P2PDType::F32, false, &ar[r]));
        CHECK_OK(rk[r].st->upload_sync(ax[r].data(), ar[r].in.view(), ax[r].size()));
    }
    // Eager references (multi-block fused kernel).
    for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e4[r], nw[r], 4u, false, false, 0));
    for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e1[r], nw[r], 1u, true, true, 0));
    for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, e8[r], nw[r], 8u, true, false, 0));
    p2p_set_1wg_override_for_test(-1);
    sync_group(rk);
    CHECK(group_errors(rk) == 0);
    const NormOut x4 = dl_norm(*rk[0].st, e4[0], 4u);
    const NormOut x1 = dl_norm(*rk[0].st, e1[0], 1u);
    const NormOut x8 = dl_norm(*rk[0].st, e8[0], 8u);
    const Bytes   xr = reference(ax[0], ax[rk.size() == 2u ? 1u : 0u], nullptr, n_ar, P2PDType::F32, P2PDType::F32);

    std::vector<std::unique_ptr<HipGraphExec>> G4(rk.size()), G1(rk.size()), G2(rk.size()), G8(rk.size());
    for (size_t r = 0; r < rk.size(); ++r) {
        CHECK_OK(rk[r].d->set_current());
        CHECK_OK(rk[r].st->begin_capture());
        CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, g4[r], nw[r], 4u, false, false, 1));
        CHECK_OK(launch_p2p_allreduce(*rk[r].st, *rk[r].s, make_args(ar[r], n_ar, P2PDType::F32, P2PDType::F32, false)));
        CHECK_OK(rk[r].st->end_capture(&G4[r]));
        CHECK_OK(rk[r].st->begin_capture());
        CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, g1[r], nw[r], 1u, true, true, 1));
        CHECK_OK(rk[r].st->end_capture(&G1[r]));
        CHECK_OK(rk[r].st->begin_capture());
        CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, g2[r], nw[r], 4u, false, false, 2));
        CHECK_OK(rk[r].st->end_capture(&G2[r]));
        CHECK_OK(rk[r].st->begin_capture());
        CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, g8[r], nw[r], 8u, true, false, 4));  // [P16-W7] 4 WGs / token, all 32 indices
        CHECK_OK(rk[r].st->end_capture(&G8[r]));
    }
    p2p_set_1wg_override_for_test(-1);
    CHECK_OK(rk[0].d->set_current());
    for (size_t r = 0; r < rk.size(); ++r) {
        if (!G4[r] || !G1[r] || !G2[r] || !G8[r]) {
            ++g_failures;
            std::fprintf(stderr, "  [FAIL] %s: graph capture failed\n", label);
            return;
        }
    }

    bool all_ok = true;
    for (uint32_t it = 0; it < 12u; ++it) {
        const uint32_t which = it % 4u;  // 0 = G4, 1 = G1, 2 = G2, 3 = G8 (mode 4)
        RankNorm*      gb    = (which == 0u) ? g4 : (which == 1u ? g1 : (which == 2u ? g2 : g8));
        const uint32_t T     = (which == 1u) ? 1u : (which == 3u ? 8u : 4u);
        const NormInputs& gin = (which == 1u) ? i1 : (which == 3u ? i8 : i4);
        for (size_t r = 0; r < rk.size(); ++r) reload_h(*rk[r].st, gin, T, gb[r]);
        for (size_t r = 0; r < rk.size(); ++r) {
            CHECK_OK(rk[r].st->launch_graph(which == 0u ? *G4[r] : (which == 1u ? *G1[r] : (which == 2u ? *G2[r] : *G8[r]))));
        }
        sync_group(rk);
        const int ge = group_errors(rk);
        CHECK(ge == 0);
        if (ge != 0) {
            all_ok = false;
            break;
        }
        bool ok = true;
        for (size_t r = 0; r < rk.size(); ++r) {
            const NormOut  o = dl_norm(*rk[r].st, gb[r], T);
            const NormOut& x = (which == 1u) ? x1 : (which == 3u ? x8 : x4);
            ok = ok && same_bits(o.h, x.h) && same_bits(o.hn, x.hn);
            if (which == 0u) ok = ok && (download(*rk[r].st, ar[r].out, n_ar * 4u) == xr);
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  %s: graphs G4 (1wg T=4 + AllReduce) / G1 (1wg T=1) / G2 (2wg T=4) / G8 (4wg T=8) x 12 rotating replays: %s\n", label,
                all_ok ? "BITEXACT vs eager multi-block fused" : "FAILURES");
}

// [P15-W4] Loopback parity sweep: the 1wg kernel in mode 1 (grid = T) AND mode 2 (grid = 2T for T <= 16) vs the
// multi-block fused kernel vs launch_p2p_allreduce_hc_write (+ host h'), T = 1..16 x wire x round, spin_sleep 0 / 1
// alternating per T, on a 1-block (ar_tiny_ shape) and an 8-block (ar_ shape) state; knob plumbing; done_buf zeroing
// under both modes; then the interleaved sequence and the mixed-T / mixed-mode graphs.
void test_hc_norm_1wg_loopback(HipDevice& d0) {
    std::printf("[p2p] [p15-w4] 1wg fused hc_write+RMSNorm vs multi-block fused vs hc_write (loopback)\n");
    HipStream&     st   = d0.compute_stream();
    const uint64_t slot = uint64_t(kP2P1wgMaxTokens) * kH * 4u;  // T = 16 F32 on the main channel (validation)
    P2PAllReduceState s1, s8;
    CHECK_OK(p2p_allreduce_create(d0, 0, slot, 1u, &s1));
    CHECK_OK(p2p_allreduce_create(d0, 0, slot, 8u, &s8));
    CHECK(s1.recv.size() >= 2u * s1.slot_bytes + kP2P1wgRecvBytes);
    CHECK(s1.flags.size() >= kP2PFlagsBytes && s1.ctrl.size() >= kP2PCtrlBytes);
    CHECK_OK(p2p_allreduce_connect_loopback(s1));
    CHECK_OK(p2p_allreduce_connect_loopback(s8));
    s1.spin_limit = kTestSpinLimit;
    s8.spin_limit = kTestSpinLimit;
    CHECK(!p2p_hc_write_norm_uses_1wg(0u));
    CHECK(!p2p_hc_write_norm_uses_1wg(kP2P1wgMaxTokens + 1u));
    p2p_set_1wg_override_for_test(0);
    CHECK(!p2p_hc_write_norm_uses_1wg(1u));
    p2p_set_1wg_override_for_test(1);
    CHECK(p2p_hc_write_norm_uses_1wg(1u) && p2p_hc_write_norm_uses_1wg(kP2P1wgMaxTokens));
    CHECK(p2p_hc_write_norm_uses_1wg(s1, 1u) && p2p_hc_write_norm_uses_1wg(s8, kP2P1wgMaxTokens));
    CHECK(p2p_1wg_mode() == 1 && p2p_1wg_enabled());
    for (const uint32_t T : {0u, 1u, 4u, 5u, 16u, 17u}) {
        const uint32_t want1 = (T >= 1u && T <= kP2P1wgMaxTokens) ? 1u : 0u;
        CHECK(p2p_hc_write_norm_1wg_blocks_per_token(T) == want1);
    }
    // mode 2: 2 WGs / token for T <= kP2P1wg2MaxTokens (4), 1 WG / token up to kP2P1wgMaxTokens (16), else off (T == 0 or T > kP2P1wgMaxTokens).
    static_assert(kP2P1wg2MaxTokens == 4u && 2u * kP2P1wg2MaxTokens <= kP2P1wgMaxIndices, "mode 2 uses <= 8 indices at T <= 4");
    p2p_set_1wg_override_for_test(2);
    CHECK(p2p_1wg_mode() == 2 && p2p_1wg_enabled());
    for (const uint32_t T : {0u, 1u, 4u, 5u, 8u, 9u, 16u, 17u, 32u}) {
        const uint32_t want2 = (T == 0u || T > kP2P1wgMaxTokens) ? 0u : (T <= kP2P1wg2MaxTokens ? 2u : 1u);
        CHECK(p2p_hc_write_norm_1wg_blocks_per_token(T) == want2);
        CHECK(p2p_hc_write_norm_uses_1wg(T) == (want2 != 0u));
    }
    {
        // explicit table (not derived from the constants): T <= 4 gets 2 WGs / token, 5..16 falls back to 1 WG / token, T > 16 is no 1wg launch
        const uint32_t Ts2[9]   = {0u, 1u, 4u, 5u, 8u, 9u, 16u, 17u, 32u};
        const uint32_t want2[9] = {0u, 2u, 2u, 1u, 1u, 1u, 1u, 0u, 0u};
        for (size_t i = 0; i < 9u; ++i) CHECK(p2p_hc_write_norm_1wg_blocks_per_token(Ts2[i]) == want2[i]);
    }
    CHECK(p2p_hc_write_norm_uses_1wg(s1, 1u) && p2p_hc_write_norm_uses_1wg(s8, kP2P1wg2MaxTokens));
    // [P16-W7] mode 4: 4 WGs / token for T <= kP2P1wg4MaxTokens (8), 1 WG / token up to kP2P1wgMaxTokens (16), else off.
    p2p_set_1wg_override_for_test(4);
    CHECK(p2p_1wg_mode() == 4 && p2p_1wg_enabled());
    {
        const uint32_t Ts4[8]   = {0u, 1u, 4u, 5u, 8u, 9u, 16u, 17u};
        const uint32_t want4[8] = {0u, 4u, 4u, 4u, 4u, 1u, 1u, 0u};
        for (size_t i = 0; i < 8u; ++i) {
            CHECK(p2p_hc_write_norm_1wg_blocks_per_token(Ts4[i]) == want4[i]);
            CHECK(p2p_hc_write_norm_uses_1wg(Ts4[i]) == (want4[i] != 0u));
        }
    }
    CHECK(p2p_hc_write_norm_uses_1wg(s1, 1u) && p2p_hc_write_norm_uses_1wg(s8, kP2P1wg4MaxTokens));
    p2p_set_1wg_override_for_test(0);
    CHECK(p2p_1wg_mode() == 0 && !p2p_1wg_enabled() && p2p_hc_write_norm_1wg_blocks_per_token(1u) == 0u);
    p2p_set_1wg_override_for_test(7);  // any other value = mode 1
    CHECK(p2p_1wg_mode() == 1 && p2p_hc_write_norm_1wg_blocks_per_token(1u) == 1u);
    p2p_set_1wg_override_for_test(-1);
    // [P16-W7] default (env unset): mode 2.
    if (std::getenv("MAGNETO_Q4_P2P_1WG") == nullptr) {
        CHECK(p2p_1wg_mode() == 2);
        CHECK(p2p_hc_write_norm_1wg_blocks_per_token(4u) == 2u && p2p_hc_write_norm_1wg_blocks_per_token(5u) == 1u);
        // [P16-W9 fix] T = 8 (TP=2 DFlash2 verify) and T = 16 fall back to 1 WG / token under MAGNETO_Q4_P2P_1WG=2; T = 17 is not a 1wg launch.
        CHECK(p2p_hc_write_norm_1wg_blocks_per_token(8u) == 1u && p2p_hc_write_norm_1wg_blocks_per_token(16u) == 1u);
        CHECK(p2p_hc_write_norm_1wg_blocks_per_token(17u) == 0u);
    }
    // [P16-W7] MAGNETO_Q4_P2P_PIPE_CHUNKS plumbing: default 2; override 4 -> 4, any other value >= 0 -> 2, -1 -> env / default.
    if (std::getenv("MAGNETO_Q4_P2P_PIPE_CHUNKS") == nullptr) CHECK(p2p_pipe_chunks() == 2u);
    p2p_set_pipe_chunks_override_for_test(4);
    CHECK(p2p_pipe_chunks() == 4u);
    p2p_set_pipe_chunks_override_for_test(3);
    CHECK(p2p_pipe_chunks() == 2u);
    p2p_set_pipe_chunks_override_for_test(2);
    CHECK(p2p_pipe_chunks() == 2u);
    p2p_set_pipe_chunks_override_for_test(0);
    CHECK(p2p_pipe_chunks() == 2u);
    p2p_set_pipe_chunks_override_for_test(-1);
    CHECK(p2p_pipe_chunks() == 2u || p2p_pipe_chunks() == 4u);
    if (std::getenv("MAGNETO_Q4_P2P_PIPE_CHUNKS") == nullptr) CHECK(p2p_pipe_chunks() == 2u);
    // MAGNETO_Q4_P2P_SPIN_SLEEP override plumbing (the env default is not asserted: the test env may set it).
    p2p_set_spin_sleep_override_for_test(1);
    CHECK(p2p_spin_sleep() == 1u);
    p2p_set_spin_sleep_override_for_test(5);
    CHECK(p2p_spin_sleep() == 1u);
    p2p_set_spin_sleep_override_for_test(0);
    CHECK(p2p_spin_sleep() == 0u);
    p2p_set_spin_sleep_override_for_test(-1);
    CHECK(p2p_spin_sleep() <= 1u);

    const std::vector<RankCtx> g1{{&d0, &st, &s1}};
    const std::vector<RankCtx> g8{{&d0, &st, &s8}};
    const std::vector<DeviceBuffer> nw = upload_norm_w(g1, 15004u);
    uint32_t seed = 15100u;
    for (const std::vector<RankCtx>* grp : {&g1, &g8}) {
        P2PAllReduceState& s     = *(*grp)[0].s;
        size_t             n_bad = 0, n_all = 0;
        for (uint32_t T = 1u; T <= kP2P1wgMaxTokens; ++T) {
            const NormInputs in = make_norm_inputs(T, seed, true);
            seed += 3u;
            p2p_set_spin_sleep_override_for_test(static_cast<int>(T & 1u));  // odd T: s_sleep(1), even T: no sleep
            for (const bool wire : {false, true}) {
                for (const bool rnd : {false, true}) {
                    RankNorm m, f, f2, f4, w;
                    alloc_rank_norm(d0, st, in, T, 0, &m);
                    alloc_rank_norm(d0, st, in, T, 0, &f);
                    alloc_rank_norm(d0, st, in, T, 0, &f2);
                    alloc_rank_norm(d0, st, in, T, 0, &f4);
                    alloc_rank_norm(d0, st, in, T, 0, &w);
                    CHECK_OK(launch_norm(st, s, m, nw[0], T, rnd, wire, 0));   // multi-block fused
                    CHECK_OK(launch_norm(st, s, f, nw[0], T, rnd, wire, 1));   // 1wg, 1 WG / token
                    CHECK_OK(launch_norm(st, s, f2, nw[0], T, rnd, wire, 2));  // 1wg mode 2 (2 WGs / token, T <= 16 since [P16-W9])
                    CHECK_OK(launch_norm(st, s, f4, nw[0], T, rnd, wire, 4));  // [P16-W7] 1wg mode 4 (4 WGs / token if T <= 8)
                    CHECK_OK(launch_hcw(st, s, w, T, rnd, wire));              // main-channel hc_write
                    p2p_set_1wg_override_for_test(-1);
                    CHECK_OK(st.synchronize());
                    const std::vector<uint16_t> href = ref_hc_write(in, T, rnd, wire);
                    const NormOut               om   = dl_norm(st, m, T);
                    const NormOut               of   = dl_norm(st, f, T);
                    const NormOut               o2   = dl_norm(st, f2, T);
                    const NormOut               o4   = dl_norm(st, f4, T);
                    const auto                  hw   = dl_vec<uint16_t>(st, w.h, href.size());
                    const bool ok2 = same_bits(o2.h, of.h) && same_bits(o2.hn, of.hn);
                    const bool ok4 = same_bits(o4.h, of.h) && same_bits(o4.hn, of.hn);
                    const bool ok  = same_bits(of.h, href) && same_bits(om.h, href) && same_bits(hw, href) &&
                                    same_bits(of.hn, om.hn) && ok2 && ok4;
                    CHECK(ok);
                    if (!ok) {
                        std::fprintf(stderr, "  [FAIL] %s nb=%u: 1wg==ref %s, 1wg==mb h %s, hn %s, 2wg==1wg (h, hn) %s, 4wg==1wg %s\n",
                                     norm_tag("1wg", T, rnd, wire).c_str(), s.num_blocks,
                                     same_bits(of.h, href) ? "ok" : "MISMATCH",
                                     same_bits(of.h, om.h) ? "ok" : "MISMATCH",
                                     same_bits(of.hn, om.hn) ? "ok" : "MISMATCH", ok2 ? "ok" : "MISMATCH",
                                     ok4 ? "ok" : "MISMATCH");
                    }
                    n_bad += ok ? 0u : 1u;
                    ++n_all;
                }
            }
        }
        p2p_set_spin_sleep_override_for_test(-1);
        CHECK(group_errors(*grp) == 0);
        std::printf("  nb=%u: 1wg == 2wg == 4wg == multi-block fused (h, hn) == hc_write == host h' (spin_sleep 0/1 alternating "
                    "per T): %zu / %zu cases BITEXACT\n",
                    s.num_blocks, n_all - n_bad, n_all);

        // [P16-W9 fix] T = 4 (2 WGs / token) and T = 8 / 16 (1 WG / token fallback) under MAGNETO_Q4_P2P_1WG=2:
        // h' == the CPU reference (fixed rank order, per-wire BF16 rounding), h' / hn == the multi-block fused kernel.
        {
            size_t n2 = 0, n2_ok = 0;
            for (const uint32_t T : {4u, 8u, 16u}) {
                const uint32_t   want_bpt = (T <= kP2P1wg2MaxTokens) ? 2u : 1u;
                const NormInputs in       = make_norm_inputs(T, seed, true);
                seed += 3u;
                for (const bool wire : {false, true}) {
                    for (const bool rnd : {false, true}) {
                        RankNorm f2, m;
                        alloc_rank_norm(d0, st, in, T, 0, &f2);
                        alloc_rank_norm(d0, st, in, T, 0, &m);
                        p2p_set_1wg_override_for_test(2);
                        CHECK(p2p_hc_write_norm_1wg_blocks_per_token(T) == want_bpt);
                        CHECK_OK(launch_norm(st, s, f2, nw[0], T, rnd, wire, 2));
                        CHECK_OK(launch_norm(st, s, m, nw[0], T, rnd, wire, 0));
                        p2p_set_1wg_override_for_test(-1);
                        CHECK_OK(st.synchronize());
                        const std::vector<uint16_t> href = ref_hc_write(in, T, rnd, wire);
                        const NormOut               o2   = dl_norm(st, f2, T);
                        const NormOut               om   = dl_norm(st, m, T);
                        const bool ok = same_bits(o2.h, href) && same_bits(om.h, href) && same_bits(o2.hn, om.hn);
                        CHECK(ok);
                        if (!ok) std::fprintf(stderr, "  [FAIL] %s nb=%u: mode2 != host h' / multi-block fused\n", norm_tag("mode2", T, rnd, wire).c_str(), s.num_blocks);
                        ++n2;
                        n2_ok += ok ? 1u : 0u;
                    }
                }
            }
            std::printf("  nb=%u: mode 2 at T = 4 (2 WGs) / T = 8, 16 (1 WG fallback) == host h' == multi-block fused (h, hn): %zu / %zu cases BITEXACT\n",
                        s.num_blocks, n2_ok, n2);
        }

        // done_buf under 1wg (mode 1, mode 2 and [P16-W7] mode 4): 256 B poisoned slice with guard words on both sides; only
        // the slice is zeroed.
        for (const int mode : {1, 2, 4}) {
            for (const uint32_t T : {1u, 4u, 16u}) {
                const NormInputs            in = make_norm_inputs(T, seed++, true);
                RankNorm                    b;
                alloc_rank_norm(d0, st, in, T, 0, &b);
                const std::vector<uint32_t> poison(192u, 0xFFFFFFFFu);
                DeviceBuffer                dd;
                CHECK_OK(d0.alloc_device(poison.size() * 4u, &dd));
                CHECK_OK(st.upload_sync(poison.data(), dd.view(), poison.size() * 4u));
                CHECK_OK(launch_norm(st, s, b, nw[0], T, false, false, mode,
                                     static_cast<uint8_t*>(dd.view().dev_ptr) + 256u));
                p2p_set_1wg_override_for_test(-1);
                CHECK_OK(st.synchronize());
                const auto d  = dl_vec<uint32_t>(st, dd, poison.size());
                bool       ok = d.size() == poison.size();
                for (size_t i = 0; ok && i < d.size(); ++i) ok = (d[i] == ((i >= 64u && i < 128u) ? 0u : 0xFFFFFFFFu));
                CHECK(ok);
                if (!ok) std::fprintf(stderr, "  [FAIL] 1wg mode %d done_buf nb=%u T=%u\n", mode, s.num_blocks, T);
            }
        }
        CHECK(group_errors(*grp) == 0);

        run_norm_sequence(*grp, seed, false, s.num_blocks == 1u ? "loopback nb=1 sequence" : "loopback nb=8 sequence");
        seed += 500u;
    }
    CHECK_OK(d0.set_current());
    run_norm_graphs(g1, seed, "loopback nb=1");
    run_norm_graphs(g8, seed + 100u, "loopback nb=8");
}

// ---------------------------------------------------------------------------------------------------
// 1. Argument validation
// ---------------------------------------------------------------------------------------------------
void test_validation(HipDevice& d0) {
    std::printf("[p2p] argument validation\n");
    P2PAllReduceState s;
    CHECK(p2p_allreduce_create(d0, 2, 1024, 4, &s).code == ErrorCode::InvalidArgument);
    CHECK(p2p_allreduce_create(d0, 0, 1024, kP2PMaxBlocks + 1u, &s).code == ErrorCode::InvalidArgument);
    CHECK(p2p_allreduce_create(d0, 0, 0, 4, &s).code == ErrorCode::InvalidArgument);
    CHECK_OK(p2p_allreduce_create(d0, 0, 1000, 0, &s));
    CHECK(s.slot_bytes == 1024u);
    CHECK(s.num_blocks == kP2PDefaultBlocks);
    CHECK(!s.connected());

    DeviceBuffer in, out;
    CHECK_OK(d0.alloc_device(4096, &in));
    CHECK_OK(d0.alloc_device(4096, &out));
    P2PAllReduceArgs a;
    a.input     = in.view(0, 1024);
    a.output    = out.view(0, 1024);
    a.num_elems = 512;
    CHECK(launch_p2p_allreduce(d0.compute_stream(), s, a).code == ErrorCode::InvalidArgument);  // not connected
    CHECK_OK(p2p_allreduce_connect_loopback(s));
    s.spin_limit = kTestSpinLimit;

    a.num_elems = 513;  // 1026 B > 1024 B slot
    a.input     = in.view();
    a.output    = out.view();
    CHECK(launch_p2p_allreduce(d0.compute_stream(), s, a).code == ErrorCode::InvalidArgument);
    a.num_elems = 64;
    a.input     = in.view(8, 1024);  // misaligned
    CHECK(launch_p2p_allreduce(d0.compute_stream(), s, a).code == ErrorCode::InvalidArgument);
    a.input     = in.view();
    a.output    = in.view(16, 1024);  // partial overlap with input
    CHECK(launch_p2p_allreduce(d0.compute_stream(), s, a).code == ErrorCode::InvalidArgument);
    a.output    = in.view();
    a.in_dtype  = P2PDType::F32;      // exact alias but dtype change -> rejected
    a.out_dtype = P2PDType::BF16;
    CHECK(launch_p2p_allreduce(d0.compute_stream(), s, a).code == ErrorCode::InvalidArgument);
    a.in_dtype  = P2PDType::BF16;
    a.num_elems = 0;                  // symmetric no-op
    CHECK_OK(launch_p2p_allreduce(d0.compute_stream(), s, a));

    P2PAllReduceState t;
    CHECK_OK(p2p_allreduce_create(d0, 0, 1024, 8, &t));
    CHECK(p2p_allreduce_connect(s, t).code == ErrorCode::InvalidArgument);  // same rank / grid mismatch
    CHECK(p2p_allreduce_connect(s, s).code == ErrorCode::InvalidArgument);
}

// ---------------------------------------------------------------------------------------------------
// 2. Single-GPU loopback (eager + HipGraph)
// ---------------------------------------------------------------------------------------------------
void test_loopback(HipDevice& d0) {
    std::printf("[p2p] single-GPU loopback (peer == self)\n");
    HipStream&        st = d0.compute_stream();
    P2PAllReduceState s;
    CHECK_OK(p2p_allreduce_create(d0, 0, 64ULL << 10, 8, &s));
    CHECK_OK(p2p_allreduce_connect_loopback(s));
    s.spin_limit = kTestSpinLimit;

    const CaseSpec cases[] = {
        {2048u, P2PDType::BF16, P2PDType::BF16, false, false},
        {2048u * 3u + 5u, P2PDType::BF16, P2PDType::BF16, true, false},
        {2048u + 3u, P2PDType::F32, P2PDType::F32, false, false},
        {4096u + 1u, P2PDType::F32, P2PDType::BF16, true, false},
        {2048u + 7u, P2PDType::BF16, P2PDType::F32, true, false},
        {2048u, P2PDType::BF16, P2PDType::BF16, true, true},
    };
    uint32_t seed = 1u;
    for (const CaseSpec& c : cases) {
        RankBufs b;
        CHECK_OK(alloc_rank_bufs(d0, c.n, c.in_dt, c.out_dt, c.with_res, &b));
        const Bytes x   = make_data(c.in_dt, c.n, seed);
        const Bytes res = c.with_res ? make_data(c.out_dt, c.n, seed + 77u) : Bytes{};
        CHECK_OK(st.upload_sync(x.data(), b.in.view(), x.size()));
        if (c.with_res) CHECK_OK(st.upload_sync(res.data(), b.res.view(), res.size()));
        CHECK_OK(launch_p2p_allreduce(st, s, make_args(b, c.n, c.in_dt, c.out_dt, c.in_place)));
        CHECK_OK(st.synchronize());
        uint32_t err = 1u;
        CHECK_OK(p2p_allreduce_read_error(st, s, &err));
        CHECK(err == 0u);
        const Bytes o   = download(st, c.in_place ? b.in : b.out, c.n * p2p_dtype_bytes(c.out_dt));
        const Bytes ref = reference(x, x, c.with_res ? &res : nullptr, c.n, c.in_dt, c.out_dt);
        CHECK(o == ref);
        std::printf("  %-34s %s\n", case_name(c).c_str(), (o == ref) ? "BITEXACT" : "MISMATCH");
        ++seed;
    }

    // HipGraph: capture once, replay 10x with inputs varying (period 5) between replays.
    std::printf("[p2p] loopback HipGraph capture + 10x replay\n");
    const uint64_t n = 2048u * 4u + 3u;
    RankBufs       b;
    CHECK_OK(alloc_rank_bufs(d0, n, P2PDType::BF16, P2PDType::BF16, true, &b));
    const Bytes res = make_data(P2PDType::BF16, n, 999u);
    CHECK_OK(st.upload_sync(res.data(), b.res.view(), res.size()));
    CHECK_OK(d0.set_current());
    CHECK_OK(st.begin_capture());
    CHECK_OK(launch_p2p_allreduce(st, s, make_args(b, n, P2PDType::BF16, P2PDType::BF16, false)));
    std::unique_ptr<HipGraphExec> g;
    CHECK_OK(st.end_capture(&g));
    if (!g) {
        ++g_failures;
        return;
    }
    std::vector<Bytes> outs;
    for (uint32_t it = 0; it < 10u; ++it) {
        const Bytes x = make_data(P2PDType::BF16, n, 500u + it % 5u);
        CHECK_OK(st.upload_sync(x.data(), b.in.view(), x.size()));
        CHECK_OK(st.launch_graph(*g));
        CHECK_OK(st.synchronize());
        outs.push_back(download(st, b.out, n * 2u));
        CHECK(outs.back() == reference(x, x, &res, n, P2PDType::BF16, P2PDType::BF16));
        if (it >= 5u) CHECK(outs[it] == outs[it - 5u]);
    }
    uint32_t err = 1u;
    CHECK_OK(p2p_allreduce_read_error(st, s, &err));
    CHECK(err == 0u);
    std::printf("  10 replays: %s\n", (g_failures == 0) ? "BITEXACT vs reference, deterministic" : "FAILURES");
}

// ---------------------------------------------------------------------------------------------------
// 3. Single-GPU two-rank (two streams on one GPU)
// ---------------------------------------------------------------------------------------------------
void test_two_rank_single_gpu(HipDevice& d0) {
    std::printf("[p2p] single-GPU two-rank (compute_stream <-> transfer_stream)\n");
    P2PAllReduceState s0, s1;
    CHECK_OK(p2p_allreduce_create(d0, 0, 256ULL << 10, 4, &s0));
    CHECK_OK(p2p_allreduce_create(d0, 1, 256ULL << 10, 4, &s1));
    CHECK_OK(p2p_allreduce_connect(s0, s1));
    s0.spin_limit = kTestSpinLimit;
    s1.spin_limit = kTestSpinLimit;
    HipStream& st0 = d0.compute_stream();
    HipStream& st1 = d0.transfer_stream();

    const CaseSpec cases[] = {
        {2048u, P2PDType::BF16, P2PDType::BF16, false, false},
        {2048u * 16u + 3u, P2PDType::F32, P2PDType::F32, true, false},
        {2048u * 8u + 1u, P2PDType::F32, P2PDType::BF16, true, false},
    };
    uint32_t seed = 31u;
    for (const CaseSpec& c : cases) {
        bool serialized = false;
        run_two_rank_case(d0, st0, s0, d0, st1, s1, c, seed++, &serialized);
        if (serialized) {
            std::printf("  [WARN] streams did not run concurrently on one GPU (rank 0 timed out, rank 1 "
                        "completed); single-GPU two-rank coverage skipped\n");
            return;
        }
    }

    // [P15-W4] real two-rank protocol (distinct partials, rank-order) for the 1wg channel interleaved with the main
    // channel on one state pair. Runs with MAGNETO_Q4_P2P_SPIN_SLEEP=1 (the main-channel cases above use the default 0),
    // so both sleep modes really spin on a single-GPU machine too.
    const std::vector<RankCtx> grp{{&d0, &st0, &s0}, {&d0, &st1, &s1}};
    p2p_set_spin_sleep_override_for_test(1);
    const bool seq_ran = run_norm_sequence(grp, 15700u, /*allow_serialized=*/true, "single-GPU two-rank sequence");
    p2p_set_spin_sleep_override_for_test(-1);
    if (!seq_ran) {
        std::printf("  [WARN] streams serialized during the 1wg sequence; single-GPU two-rank 1wg coverage skipped\n");
    }
}

// ---------------------------------------------------------------------------------------------------
// 4. Dual-GPU 2-rank P2P-BAR AllReduce (eager + paired single-device HipGraphs)
// ---------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------
// [P16-W4] Prefill hc_write modes (MAGNETO_Q4_P2P_PREFILL_MODE: 0 legacy wbf16, 1 chunked, 2 copy-engine bulk channel) and
// the 1wg prefetch knob (MAGNETO_Q4_P2P_1WG_PREFETCH): 0-bit-diff over real PCIe P2P.
// ---------------------------------------------------------------------------------------------------
struct PfConfig {
    int  mode;        // p2p_set_prefill_mode_override_for_test
    int  prefetch;    // p2p_set_1wg_prefetch_override_for_test
    bool rank_major;  // enqueue rank 0's whole sequence, then rank 1's (default: per call, r0 then r1)
};

struct PfCall {
    bool     norm;     // false = launch_p2p_allreduce_hc_write, true = launch_p2p_allreduce_hc_write_norm (1wg, T <= 16)
    uint32_t T;
    bool     rnd;
    bool     wire;
    int      wg_mode;  // norm: MAGNETO_Q4_P2P_1WG override (1 = 1 WG / token, 2 = 2 WGs / token for T <= 16)
    size_t   input;    // index into the input table (the call uses its first T tokens)
};

struct PfOut {
    std::vector<uint16_t> h[2];
    std::vector<float>    hn[2];  // norm calls only
};

// Rank buffers for the first T tokens of `in`; hn only for the fused-norm calls.
void alloc_rank_pf(HipDevice& d, HipStream& st, const NormInputs& in, uint32_t T, int rank, bool with_hn, RankNorm* b) {
    const std::vector<float>& x = (rank == 0) ? in.x0 : in.x1;
    CHECK_OK(d.alloc_device(uint64_t(T) * kH * 4u, &b->x));
    CHECK_OK(d.alloc_device(uint64_t(T) * kHc * kH * 2u, &b->h));
    CHECK_OK(d.alloc_device(uint64_t(T) * kHc * 4u, &b->inj));
    CHECK_OK(st.upload_sync(x.data(), b->x.view(), uint64_t(T) * kH * 4u));
    CHECK_OK(st.upload_sync(in.h.data(), b->h.view(), uint64_t(T) * kHc * kH * 2u));
    CHECK_OK(st.upload_sync(in.inj.data(), b->inj.view(), uint64_t(T) * kHc * 4u));
    if (with_hn) {
        CHECK_OK(d.alloc_device(uint64_t(T) * kHc * kH * 4u, &b->hn));
        CHECK_OK(st.memset_async(b->hn.view(), 0xFFu, b->hn.size()));
    }
    CHECK_OK(st.synchronize());
}

// Enqueues `calls` back-to-back on both ranks (no synchronization in between: interleaved large / small / 1wg calls on one
// state pair) under `cfg`, then downloads every output. Returns false when a rank reported an error.
bool run_pf_config(const std::vector<RankCtx>& rk, const std::vector<NormInputs>& ins, const std::vector<PfCall>& calls,
                   const std::vector<DeviceBuffer>& nw, const PfConfig& cfg, std::vector<PfOut>* outs) {
    p2p_set_prefill_mode_override_for_test(cfg.mode);
    p2p_set_1wg_prefetch_override_for_test(cfg.prefetch);
    std::vector<RankNorm> bufs(calls.size() * 2u);
    for (size_t i = 0; i < calls.size(); ++i) {
        for (int r = 0; r < 2; ++r) {
            alloc_rank_pf(*rk[size_t(r)].d, *rk[size_t(r)].st, ins[calls[i].input], calls[i].T, r, calls[i].norm,
                          &bufs[i * 2u + size_t(r)]);
        }
    }
    // [P16-W7] mode 4: every large wire call must run the PIPELINE (the pipe counter advances once per call; a launch-time
    // demotion to mode 3 would leave it untouched while the resolver still reports 4 and the output stays bitwise equal).
    uint64_t pipe0[2] = {0u, 0u};
    uint64_t want_pipe = 0u;
    if (cfg.mode == 4) {
        for (size_t r = 0; r < 2u; ++r) pipe0[r] = pipe_seq_of(rk[r]);
        for (const PfCall& c : calls) want_pipe += (!c.norm && c.wire && c.T >= kP2PPrefillMinTokens) ? 1u : 0u;
    }
    const auto enqueue = [&](size_t i, size_t r) {
        const PfCall& c = calls[i];
        RankNorm&     b = bufs[i * 2u + r];
        if (c.norm) {
            CHECK_OK(launch_norm(*rk[r].st, *rk[r].s, b, nw[r], c.T, c.rnd, c.wire, c.wg_mode));
        } else {
            // The resolved mode must be the requested one for large wire calls (no silent fallback), legacy otherwise.
            const int want = (c.wire && c.T >= kP2PPrefillMinTokens) ? cfg.mode : 0;
            CHECK(p2p_hc_write_prefill_mode(*rk[r].s, c.T, c.wire, false) == want);
            CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, b, c.T, c.rnd, c.wire));
        }
    };
    if (cfg.rank_major) {
        // Whole sequence of rank 0, then rank 1: rank 0's gate / flag kernels wait on rank 1 work that is not enqueued yet.
        // If the peer copy ever blocked the host this would hit spin_limit (error word) instead of working.
        for (size_t r = 0; r < 2u; ++r) {
            for (size_t i = 0; i < calls.size(); ++i) enqueue(i, r);
        }
    } else {
        for (size_t i = 0; i < calls.size(); ++i) {
            for (size_t r = 0; r < 2u; ++r) enqueue(i, r);
        }
    }
    p2p_set_1wg_override_for_test(-1);
    sync_group(rk);
    const int ge = group_errors(rk);
    CHECK(ge == 0);
    outs->assign(calls.size(), PfOut{});
    if (ge == 0 && cfg.mode == 4) {
        for (size_t r = 0; r < 2u; ++r) {
            const uint64_t got = pipe_seq_of(rk[r]) - pipe0[r];
            if (got != want_pipe) {
                std::fprintf(stderr, "  [FAIL] mode 4 (C=%u) rank %zu: pipe counter advanced by %llu, want %llu (silent demotion?)\n",
                             p2p_pipe_chunks(), r, static_cast<unsigned long long>(got), static_cast<unsigned long long>(want_pipe));
            }
            CHECK(got == want_pipe);
        }
    }
    if (ge == 0) {
        for (size_t i = 0; i < calls.size(); ++i) {
            for (size_t r = 0; r < 2u; ++r) {
                const RankNorm& b = bufs[i * 2u + r];
                (*outs)[i].h[r]   = dl_vec<uint16_t>(*rk[r].st, b.h, size_t(calls[i].T) * kHc * kH);
                if (calls[i].norm) (*outs)[i].hn[r] = dl_vec<float>(*rk[r].st, b.hn, size_t(calls[i].T) * kHc * kH);
            }
        }
    }
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_1wg_prefetch_override_for_test(-1);
    return ge == 0;
}

// ---------------------------------------------------------------------------------------------------
// [P16-W5] mode 3 (INT8 wire, per-64-element fp16 scales): host model + metrics + inputs.
// ---------------------------------------------------------------------------------------------------
struct Xs64 {
    uint64_t s;
    explicit Xs64(uint64_t seed) : s(0x9E3779B97F4A7C15ULL ^ (seed * 0xBF58476D1CE4E5B9ULL)) {}
    float next() {  // uniform [0, 1)
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>((s >> 40) & 0xFFFFFFu) / 16777216.0f;
    }
};

// fp16 grid spacing at / above a non-negative finite v (v on the grid, or inside the binade being rounded).
float f16_spacing(float v) {
    if (v < 6.103515625e-05f) return std::ldexp(1.0f, -24);  // subnormal range (and 0)
    int e = 0;
    (void)std::frexp(v, &e);  // v = m * 2^e, m in [0.5, 1) -> binade exponent e - 1
    return std::ldexp(1.0f, e - 1 - 10);
}

// RNE of s in [0, 65504] onto the fp16 grid (division by the power-of-two spacing is exact).
float round_to_f16(float s) {
    const float q = f16_spacing(s);
    return std::nearbyint(s / q) * q;
}

// Host model of the device INT8 wire: x.size() % 64 == 0; returns the dequantized values (NaN for a group with a non-finite
// element, +0 for an all-zero group).
std::vector<float> q8_roundtrip(const std::vector<float>& x) {
    std::vector<float> dq(x.size(), 0.0f);
    for (size_t g0 = 0; g0 + 64u <= x.size(); g0 += 64u) {
        uint32_t mb = 0u;
        for (size_t i = 0; i < 64u; ++i) {
            uint32_t u;
            std::memcpy(&u, &x[g0 + i], 4u);
            mb = std::max(mb, u & 0x7FFFFFFFu);
        }
        if (mb >= 0x7F800000u) {
            for (size_t i = 0; i < 64u; ++i) dq[g0 + i] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        if (mb == 0u) continue;
        float amax;
        std::memcpy(&amax, &mb, 4u);
        float sc = round_to_f16(std::fmin(amax / 127.0f, 65504.0f));
        if (sc < 65504.0f && sc * 127.0f < amax) sc += f16_spacing(sc);  // round up: amax / sc <= 127
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (size_t i = 0; i < 64u; ++i) {
            float t = x[g0 + i] * inv;
            t       = std::fmin(std::fmax(t, -127.0f), 127.0f);
            dq[g0 + i] = static_cast<float>(static_cast<int>(std::nearbyint(t))) * sc;
        }
    }
    return dq;
}

double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& ref) {
    if (a.size() != ref.size() || a.empty()) return 1e30;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_to_f32(a[i]), r = bf16_to_f32(ref[i]);
        if (!std::isfinite(x) || !std::isfinite(r)) return 1e30;
        num += (x - r) * (x - r);
        den += r * r;
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

size_t count_nonfinite_bf16(const std::vector<uint16_t>& v) {
    size_t n = 0;
    for (const uint16_t h : v) n += ((h & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    return n;
}

// Partials with per-64-element-group magnitudes log-uniform in [1e-3, 1e3] (rank 1's group scale = 0.5 .. 1.5 x rank 0's), every
// 7th token (t % 7 == 3) all-zero in both partials (zero rows), group 5 of every 5th token zero (zero groups); the residual h
// is ~6 x the group magnitude (a realistic residual stream), never -0.
NormInputs make_mixed_inputs(uint32_t T, uint32_t seed) {
    NormInputs in;
    in.T = T;
    in.x0.assign(size_t(T) * kH, 0.0f);
    in.x1.assign(size_t(T) * kH, 0.0f);
    in.h.resize(size_t(T) * kHc * kH);
    in.inj.resize(size_t(T) * kHc);
    for (size_t i = 0; i < in.inj.size(); ++i) in.inj[i] = 0.125f + 0.0625f * static_cast<float>((i * 7u + seed) % 29u);
    Xs64 rng(seed);
    for (size_t t = 0; t < T; ++t) {
        for (size_t g = 0; g < kH / 64u; ++g) {
            const float s0 = std::pow(10.0f, -3.0f + 6.0f * rng.next());
            const float s1 = s0 * (0.5f + rng.next());
            const bool  zero = (t % 7u == 3u) || (t % 5u == 0u && g == 5u);
            for (size_t i = 0; i < 64u; ++i) {
                const size_t c  = g * 64u + i;
                const float  u0 = rng.next() * 2.0f - 1.0f;
                const float  u1 = rng.next() * 2.0f - 1.0f;
                if (!zero) {
                    in.x0[t * kH + c] = s0 * u0;
                    in.x1[t * kH + c] = s1 * u1;
                }
                for (size_t st = 0; st < kHc; ++st) {
                    uint16_t hb = f32_to_bf16(6.0f * s0 * (rng.next() * 2.0f - 1.0f));
                    if (hb == 0x8000u) hb = 0u;
                    in.h[(t * kHc + st) * kH + c] = hb;
                }
            }
        }
    }
    return in;
}

// h' of the host INT8 model: the exact-F32 reference applied to the dequantized partials (the device reduces exactly these).
std::vector<uint16_t> ref_hc_write_q8(const NormInputs& in, uint32_t T, bool rnd) {
    NormInputs q;
    q.T  = T;
    q.x0 = q8_roundtrip(std::vector<float>(in.x0.begin(), in.x0.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kH)));
    q.x1 = q8_roundtrip(std::vector<float>(in.x1.begin(), in.x1.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kH)));
    q.h   = in.h;
    q.inj = in.inj;
    return ref_hc_write(q, T, rnd, false);
}

// One state pair: baseline {mode 0, prefetch off} vs {0, on} / {1, on} / {2, on} / {2, off}, for every T in `Ts` x round.
void run_prefill_suite(const std::vector<RankCtx>& rk, const std::vector<uint32_t>& Ts, uint32_t seed, const char* label) {
    const std::vector<DeviceBuffer> nw = upload_norm_w(rk, seed + 90u);
    const PfConfig                  base{0, 0, false};
    const PfConfig                  cfgs[] = {{0, 1, false}, {1, 1, false}, {2, 1, false}, {2, 0, true}};
    for (const uint32_t T : Ts) {
        std::vector<NormInputs> ins;
        ins.push_back(make_norm_inputs(T, seed + 1u, false));        // 0: A (large)
        ins.push_back(make_norm_inputs(T, seed + 11u, false));       // 1: B (large)
        ins.push_back(make_norm_inputs(3u, seed + 21u, false));      // 2
        ins.push_back(make_norm_inputs(7u, seed + 31u, false));      // 3
        ins.push_back(make_norm_inputs(16u, seed + 41u, false));     // 4
        ins.push_back(make_norm_inputs(4u, seed + 51u, false));      // 5
        ins.push_back(make_norm_inputs(1u, seed + 61u, false));      // 6
        seed += 100u;
        for (const bool rnd : {false, true}) {
            // large / small main-channel / 1wg (1 WG / token, 2 WGs / token) calls interleaved on the same state pair.
            const std::vector<PfCall> calls = {
                {false, T, rnd, true, 0, 0},      {false, 3u, rnd, true, 0, 2},   {false, T, rnd, true, 0, 1},
                {true, 7u, rnd, true, 1, 3},      {false, 16u, rnd, false, 0, 4}, {true, 4u, rnd, true, 2, 5},
                {false, T, rnd, true, 0, 0},      {true, 1u, !rnd, false, 1, 6},
            };
            const std::string tag = std::string(label) + " T=" + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<PfOut> ref;
            bool               ok = run_pf_config(rk, ins, calls, nw, base, &ref);
            CHECK(ok);
            if (!ok) return;
            // baseline: both ranks identical and == host h'
            for (size_t i = 0; i < calls.size(); ++i) {
                const std::vector<uint16_t> href = ref_hc_write(ins[calls[i].input], calls[i].T, calls[i].rnd, calls[i].wire);
                const bool c = same_bits(ref[i].h[0], href) && same_bits(ref[i].h[1], href);
                if (!c) std::fprintf(stderr, "  [FAIL] %s baseline call %zu (T=%u) != host h'\n", tag.c_str(), i, calls[i].T);
                CHECK(c);
            }
            for (const PfConfig& cfg : cfgs) {
                std::vector<PfOut> cur;
                ok = run_pf_config(rk, ins, calls, nw, cfg, &cur);
                CHECK(ok);
                if (!ok) return;
                bool all = true;
                for (size_t i = 0; i < calls.size(); ++i) {
                    bool c = same_bits(cur[i].h[0], ref[i].h[0]) && same_bits(cur[i].h[1], ref[i].h[0]);
                    if (calls[i].norm) c = c && same_bits(cur[i].hn[0], ref[i].hn[0]) && same_bits(cur[i].hn[1], ref[i].hn[0]);
                    if (!c) {
                        std::fprintf(stderr, "  [FAIL] %s mode=%d prefetch=%d call %zu (T=%u%s): != baseline\n", tag.c_str(),
                                     cfg.mode, cfg.prefetch, i, calls[i].T, calls[i].norm ? " norm" : "");
                    }
                    all = all && c;
                }
                CHECK(all);
            }
        }
    }
    std::printf("  %s: PREFILL_MODE 1 / 2 and 1WG_PREFETCH on/off == mode 0 BITEXACT (h, hn; rank0 == rank1; == host h'), "
                "interleaved with T=3 / 7 / 16 / 4(2wg) / 1 calls\n", label);
}

// [P16-W5] MAGNETO_Q4_P2P_PREFILL_MODE=3 vs the mode-0 baseline on one state pair, per T x round: small / 1wg calls of the same
// interleaved sequence stay BITWISE equal to the baseline (the INT8 wire only touches T >= 256 wire_bf16 hc_write calls); each
// large call: rank0 == rank1 bitwise, == the host INT8 model (rel_l2 < 1e-3, zero rows bit-exact), rel_l2 < 5e-3 vs the
// exact-F32 host h', zero non-finite, != the BF16-wire baseline (the INT8 path really ran), error word 0 (run_pf_config).
void run_mode3_suite(const std::vector<RankCtx>& rk, const std::vector<uint32_t>& Ts, uint32_t seed, const char* label) {
    const std::vector<DeviceBuffer> nw = upload_norm_w(rk, seed + 90u);
    const PfConfig                  base{0, 0, false};
    const PfConfig                  m3{3, 0, false};
    for (const uint32_t T : Ts) {
        std::vector<NormInputs> ins;
        ins.push_back(make_mixed_inputs(T, seed + 1u));         // 0: large
        ins.push_back(make_norm_inputs(3u, seed + 21u, false));  // 1
        ins.push_back(make_norm_inputs(7u, seed + 31u, false));  // 2
        seed += 100u;
        for (const bool rnd : {false, true}) {
            const std::vector<PfCall> calls = {
                {false, T, rnd, true, 0, 0},
                {false, 3u, rnd, true, 0, 1},
                {false, T, !rnd, true, 0, 0},
                {true, 7u, rnd, true, 1, 2},
            };
            const std::string tag = std::string(label) + " T=" + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<PfOut> ref, cur;
            bool               ok = run_pf_config(rk, ins, calls, nw, base, &ref);
            CHECK(ok);
            if (!ok) return;
            ok = run_pf_config(rk, ins, calls, nw, m3, &cur);
            CHECK(ok);  // error word 0 on both ranks
            if (!ok) return;
            for (size_t i = 0; i < calls.size(); ++i) {
                const PfCall& c     = calls[i];
                const bool    large = !c.norm && c.wire && c.T >= kP2PPrefillMinTokens;
                if (!large) {
                    bool same = same_bits(cur[i].h[0], ref[i].h[0]) && same_bits(cur[i].h[1], ref[i].h[0]);
                    if (c.norm) same = same && same_bits(cur[i].hn[0], ref[i].hn[0]) && same_bits(cur[i].hn[1], ref[i].hn[0]);
                    if (!same) std::fprintf(stderr, "  [FAIL] %s mode 3 call %zu (T=%u): small call != baseline\n", tag.c_str(), i, c.T);
                    CHECK(same);
                    continue;
                }
                const NormInputs&           in  = ins[c.input];
                const std::vector<uint16_t> hex = ref_hc_write(in, c.T, c.rnd, false);
                const std::vector<uint16_t> hq  = ref_hc_write_q8(in, c.T, c.rnd);
                const double rl_ex  = rel_l2_bf16(cur[i].h[0], hex);
                const double rl_mod = rel_l2_bf16(cur[i].h[0], hq);
                const bool   sym    = same_bits(cur[i].h[0], cur[i].h[1]);
                const size_t nf0 = count_nonfinite_bf16(cur[i].h[0]), nf1 = count_nonfinite_bf16(cur[i].h[1]);
                const bool   lossy  = !same_bits(cur[i].h[0], ref[i].h[0]);
                // zero rows (t % 7 == 3): h' == h bit-exact on every stream
                bool zero_rows = true;
                for (size_t t = 3; t < c.T; t += 7u) {
                    zero_rows = zero_rows && std::memcmp(cur[i].h[0].data() + t * kHc * kH, in.h.data() + t * kHc * kH,
                                                         size_t(kHc) * kH * 2u) == 0;
                }
                std::printf("    %s call %zu T=%u%s: rel_l2 vs F32 = %.3e, vs host INT8 model = %.3e\n", tag.c_str(), i, c.T,
                            c.rnd ? " round" : " exact", rl_ex, rl_mod);
                if (!(sym && nf0 == 0u && nf1 == 0u && lossy && zero_rows && rl_ex < 5e-3 && rl_mod < 1e-3)) {
                    std::fprintf(stderr,
                                 "  [FAIL] %s mode 3 call %zu (T=%u): sym=%d nonfinite=%zu/%zu lossy=%d zero_rows=%d rl_f32=%.3e "
                                 "rl_model=%.3e\n", tag.c_str(), i, c.T, sym, nf0, nf1, lossy, zero_rows, rl_ex, rl_mod);
                }
                CHECK(sym);
                CHECK(nf0 == 0u && nf1 == 0u);
                CHECK(lossy);
                CHECK(zero_rows);
                CHECK(rl_ex < 5e-3);
                CHECK(rl_mod < 1e-3);
            }
        }
    }
    std::printf("  %s: PREFILL_MODE 3 (INT8 wire): rank0 == rank1 BITEXACT, rel_l2 < 5e-3 vs F32, nonfinite == 0, small / 1wg "
                "calls == mode 0\n", label);
}

// [P16-W5] On a FRESH state pair (bulk region still zero): one mode-3 launch at T = 300 with a NaN (token 5, element 100) and an
// Inf (token 9, element 0) in the partials. Exactly the two 64-element groups holding them (x 4 streams) must be non-finite in
// h' on both ranks (identical bits), everything else finite; the wire must carry only ne + ne / 32 bytes (the rest of the
// BF16-sized bulk region stays 0), error word 0.
void test_mode3_wire_and_nonfinite(HipDevice& d0, HipDevice& d1) {
    constexpr uint32_t T = 300u;
    P2PAllReduceState  u0, u1;
    p2p_set_prefill_mode_override_for_test(3);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &u0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 4ULL << 20, 7u, &u1));
    CHECK_OK(p2p_allreduce_connect(u0, u1));
    u0.spin_limit = kTestSpinLimit;
    u1.spin_limit = kTestSpinLimit;
    if (!u0.connected() || !u1.connected()) {
        p2p_set_prefill_mode_override_for_test(-1);
        ++g_failures;
        return;
    }
    CHECK(u0.bulk_connected && p2p_hc_write_prefill_mode(u0, T, true, false) == 3);
    const std::vector<RankCtx> grp{{&d0, &d0.compute_stream(), &u0}, {&d1, &d1.compute_stream(), &u1}};
    NormInputs                 in = make_mixed_inputs(T, 31000u);
    in.x0[5u * kH + 100u]         = std::numeric_limits<float>::quiet_NaN();
    in.x1[9u * kH]                = std::numeric_limits<float>::infinity();
    RankNorm b[2];
    for (int r = 0; r < 2; ++r) alloc_rank_pf(*grp[size_t(r)].d, *grp[size_t(r)].st, in, T, r, false, &b[size_t(r)]);
    for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*grp[r].st, *grp[r].s, b[r], T, true, true));
    p2p_set_prefill_mode_override_for_test(-1);
    sync_group(grp);
    const int ge = group_errors(grp);
    CHECK(ge == 0);
    if (ge != 0) return;
    const std::vector<uint16_t> h0 = dl_vec<uint16_t>(*grp[0].st, b[0].h, size_t(T) * kHc * kH);
    const std::vector<uint16_t> h1 = dl_vec<uint16_t>(*grp[1].st, b[1].h, size_t(T) * kHc * kH);
    CHECK(same_bits(h0, h1));
    size_t wrong = 0, nonfinite = 0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t st = 0; st < kHc; ++st) {
            for (size_t c = 0; c < kH; ++c) {
                const uint16_t hv  = h0[(t * kHc + st) * kH + c];
                const bool     nf  = (hv & 0x7F80u) == 0x7F80u;
                const bool     want = (t == 5u && c >= 64u && c < 128u) || (t == 9u && c < 64u);
                nonfinite += nf ? 1u : 0u;
                wrong += (nf != want) ? 1u : 0u;
            }
        }
    }
    if (wrong != 0u) std::fprintf(stderr, "  [FAIL] mode 3 non-finite propagation: %zu misplaced (non-finite total %zu, want 512)\n", wrong, nonfinite);
    CHECK(wrong == 0u && nonfinite == 512u);

    const uint64_t ne       = uint64_t(T) * kH;
    const uint64_t wire_i8  = ne + ne / 32u;
    const uint64_t bulk_off = 2u * u0.slot_bytes + kP2P1wgRecvBytes;
    std::vector<uint8_t> head(256u), tail(size_t(ne * 2u - wire_i8));
    CHECK_OK(grp[0].st->download_sync(u0.recv.view(bulk_off, head.size()), head.data(), head.size()));
    CHECK_OK(grp[0].st->download_sync(u0.recv.view(bulk_off + wire_i8, tail.size()), tail.data(), tail.size()));
    bool head_nz = false, tail_zero = true;
    for (const uint8_t v : head) head_nz = head_nz || (v != 0u);
    for (const uint8_t v : tail) tail_zero = tail_zero && (v == 0u);
    CHECK(head_nz);     // the INT8 payload landed
    CHECK(tail_zero);   // ... and nothing beyond ne + ne / 32 bytes (a BF16 payload would have been 2 * ne)
    std::printf("  dual-GPU nb=7: mode 3 NaN / Inf confined to their 64-element group (512 elements), wire = %llu B (BF16 would be %llu B)\n",
                static_cast<unsigned long long>(wire_i8), static_cast<unsigned long long>(ne * 2u));
    CHECK_OK(d0.set_current());
}

// ---------------------------------------------------------------------------------------------------
// [P16-W6] mode 4 (4-chunk pipelined INT8 wire): must be BITWISE equal to mode 3 on every output.
// ---------------------------------------------------------------------------------------------------

// Six large calls of ONE input alternating mode 4 / 3 / 4 / 4 / 3 / 4 on one state pair (the cross-mode gates): every output
// of both ranks == `ref_h` (the mode-3 result of the same call). `rank_major`: rank 0's whole sequence, then rank 1's.
bool run_mode34_mix(const std::vector<RankCtx>& rk, const NormInputs& in, uint32_t T, bool rnd, const std::vector<uint16_t>& ref_h,
                    bool rank_major, const std::string& tag) {
    constexpr size_t kN             = 6;
    const int        kModes[kN]     = {4, 3, 4, 4, 3, 4};
    std::vector<RankNorm> bufs(kN * 2u);
    for (size_t i = 0; i < kN; ++i) {
        for (int r = 0; r < 2; ++r) alloc_rank_pf(*rk[size_t(r)].d, *rk[size_t(r)].st, in, T, r, false, &bufs[i * 2u + size_t(r)]);
    }
    const uint64_t pipe0[2] = {pipe_seq_of(rk[0]), pipe_seq_of(rk[1])};
    const auto enqueue = [&](size_t i, size_t r) {
        p2p_set_prefill_mode_override_for_test(kModes[i]);
        CHECK(p2p_hc_write_prefill_mode(*rk[r].s, T, true, false) == kModes[i]);
        CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, bufs[i * 2u + r], T, rnd, true));
    };
    if (rank_major) {
        for (size_t r = 0; r < 2u; ++r) {
            for (size_t i = 0; i < kN; ++i) enqueue(i, r);
        }
    } else {
        for (size_t i = 0; i < kN; ++i) {
            for (size_t r = 0; r < 2u; ++r) enqueue(i, r);
        }
    }
    p2p_set_prefill_mode_override_for_test(-1);
    sync_group(rk);
    const int ge = group_errors(rk);
    CHECK(ge == 0);
    if (ge != 0) return false;
    // [P16-W7] exactly the four mode-4 calls of the six ran the pipeline (the two mode-3 calls never advance the counter).
    for (size_t r = 0; r < 2u; ++r) CHECK(pipe_seq_of(rk[r]) == pipe0[r] + 4u);
    bool all = true;
    for (size_t i = 0; i < kN; ++i) {
        for (size_t r = 0; r < 2u; ++r) {
            const std::vector<uint16_t> h = dl_vec<uint16_t>(*rk[r].st, bufs[i * 2u + r].h, ref_h.size());
            const bool                  c = same_bits(h, ref_h);
            if (!c) std::fprintf(stderr, "  [FAIL] %s mode-4 / mode-3 mix%s call %zu (mode %d) rank %zu != mode-3 reference\n", tag.c_str(),
                                 rank_major ? " (rank-major)" : "", i, kModes[i], r);
            all = all && c;
        }
    }
    CHECK(all);
    return all;
}

// Per T x round on one state pair: the interleaved call list {large(rnd), small(3), large(!rnd), 1wg(7), large(rnd), large(rnd)
// [two consecutive mode-4 calls], main-channel F32 T = 16, large(rnd)} under {mode 3} (reference) and {mode 4, per-call
// enqueue} / {mode 4, rank-major enqueue}: EVERY output (large AND small / 1wg, both ranks) bitwise equal to the mode-3
// reference, rank0 == rank1, rel_l2 < 5e-3 vs the exact-F32 host h', zero non-finite; plus the 4 / 3 mode mix.
void run_mode4_suite(const std::vector<RankCtx>& rk, const std::vector<uint32_t>& Ts, uint32_t seed, const char* label) {
    const std::vector<DeviceBuffer> nw = upload_norm_w(rk, seed + 90u);
    const PfConfig                  m3{3, 0, false};
    const PfConfig                  cfgs[] = {{4, 0, false}, {4, 0, true}};
    for (const uint32_t T : Ts) {
        std::vector<NormInputs> ins;
        ins.push_back(make_mixed_inputs(T, seed + 1u));          // 0: large A
        ins.push_back(make_mixed_inputs(T, seed + 11u));         // 1: large B
        ins.push_back(make_norm_inputs(3u, seed + 21u, false));  // 2
        ins.push_back(make_norm_inputs(7u, seed + 31u, false));  // 3
        ins.push_back(make_norm_inputs(16u, seed + 41u, false)); // 4
        seed += 100u;
        std::vector<uint16_t> hex[2][2];  // exact-F32 host h' per (large input, round), computed on first use
        const auto exact = [&](size_t inp, bool rnd) -> const std::vector<uint16_t>& {
            std::vector<uint16_t>& v = hex[inp][rnd ? 1 : 0];
            if (v.empty()) v = ref_hc_write(ins[inp], T, rnd, false);
            return v;
        };
        for (const bool rnd : {false, true}) {
            const std::vector<PfCall> calls = {
                {false, T, rnd, true, 0, 0},       // large
                {false, 3u, rnd, true, 0, 2},      // small main channel
                {false, T, !rnd, true, 0, 1},      // large
                {true, 7u, rnd, true, 1, 3},       // 1wg
                {false, T, rnd, true, 0, 0},       // large
                {false, T, rnd, true, 0, 1},       // large, back to back with the previous one
                {false, 16u, rnd, false, 0, 4},    // main-channel F32
                {false, T, rnd, true, 0, 0},       // large
            };
            const std::string  tag = std::string(label) + " T=" + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<PfOut> ref;
            bool               ok = run_pf_config(rk, ins, calls, nw, m3, &ref);
            CHECK(ok);
            if (!ok) return;
            for (const PfConfig& cfg : cfgs) {
                std::vector<PfOut> cur;
                ok = run_pf_config(rk, ins, calls, nw, cfg, &cur);  // CHECKs the resolved mode (4) and the error word
                CHECK(ok);
                if (!ok) return;
                bool all = true;
                for (size_t i = 0; i < calls.size(); ++i) {
                    const PfCall& c = calls[i];
                    bool same = same_bits(cur[i].h[0], ref[i].h[0]) && same_bits(cur[i].h[1], ref[i].h[0]);
                    if (c.norm) same = same && same_bits(cur[i].hn[0], ref[i].hn[0]) && same_bits(cur[i].hn[1], ref[i].hn[0]);
                    if (!same) {
                        std::fprintf(stderr, "  [FAIL] %s mode 4%s call %zu (T=%u%s): != mode 3\n", tag.c_str(),
                                     cfg.rank_major ? " (rank-major)" : "", i, c.T, c.norm ? " norm" : "");
                    }
                    all = all && same;
                    if (!c.norm && c.wire && c.T >= kP2PPrefillMinTokens) {
                        const double rl  = rel_l2_bf16(cur[i].h[0], exact(c.input, c.rnd));
                        const size_t nf0 = count_nonfinite_bf16(cur[i].h[0]), nf1 = count_nonfinite_bf16(cur[i].h[1]);
                        if (!(rl < 5e-3 && nf0 == 0u && nf1 == 0u)) {
                            std::fprintf(stderr, "  [FAIL] %s mode 4 call %zu: rel_l2 vs F32 = %.3e, nonfinite = %zu / %zu\n",
                                         tag.c_str(), i, rl, nf0, nf1);
                        }
                        CHECK(rl < 5e-3);
                        CHECK(nf0 == 0u && nf1 == 0u);
                    }
                }
                CHECK(all);
            }
            const bool mixed = run_mode34_mix(rk, ins[0], T, rnd, ref[0].h[0], false, tag) &&
                               run_mode34_mix(rk, ins[0], T, rnd, ref[0].h[0], true, tag);
            if (!mixed) return;
        }
    }
    std::printf("  %s: PREFILL_MODE 4 (C = %u chunk pipelined INT8 wire) == mode 3 BITEXACT (large + small + 1wg calls, both ranks, per-call "
                "and rank-major enqueue, back-to-back calls, 4 / 3 mix; pipe counter advanced per large call), rel_l2 < 5e-3 vs F32, "
                "nonfinite == 0\n", label, p2p_pipe_chunks());
}

// [P16-W7] Growing T back-to-back on ONE state pair with the chunk count switching PER CALL (the quarter-ack protocol: a call
// with a different C / larger T must never overwrite a quarter the peer has not finished reading): the calls T_k = `Ts` (ascending)
// run mode 3 (reference) and then mode 4 with C_k = (k + first_c4) odd ? 4 : 2, set before EVERY (call, rank) enqueue with the
// same value on both ranks; per-call and rank-major enqueue. Every output of both ranks == the mode-3 result bitwise, the pipe
// counter advanced once per call, error word 0.
void run_mode4_grow(const std::vector<RankCtx>& rk, const std::vector<uint32_t>& Ts, uint32_t seed, const char* label) {
    std::vector<NormInputs> ins;
    for (size_t k = 0; k < Ts.size(); ++k) ins.push_back(make_mixed_inputs(Ts[k], seed + uint32_t(k)));
    std::vector<std::vector<RankNorm>> ref_bufs(rk.size());
    for (size_t r = 0; r < rk.size(); ++r) {
        ref_bufs[r].resize(Ts.size());
        for (size_t k = 0; k < Ts.size(); ++k) alloc_rank_pf(*rk[r].d, *rk[r].st, ins[k], Ts[k], int(r), false, &ref_bufs[r][k]);
    }
    p2p_set_prefill_mode_override_for_test(3);
    for (size_t k = 0; k < Ts.size(); ++k) {
        for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, ref_bufs[r][k], Ts[k], true, true));
    }
    p2p_set_prefill_mode_override_for_test(-1);
    sync_group(rk);
    CHECK(group_errors(rk) == 0);
    std::vector<std::vector<uint16_t>> href(Ts.size());
    for (size_t k = 0; k < Ts.size(); ++k) href[k] = dl_vec<uint16_t>(*rk[0].st, ref_bufs[0][k].h, size_t(Ts[k]) * kHc * kH);

    bool all = true;
    for (const bool rank_major : {false, true}) {
        for (const uint32_t first_c4 : {0u, 1u}) {  // C pattern 2, 4, 2, 4 ... / 4, 2, 4, 2 ...
            std::vector<std::vector<RankNorm>> cur(rk.size());
            for (size_t r = 0; r < rk.size(); ++r) {
                cur[r].resize(Ts.size());
                for (size_t k = 0; k < Ts.size(); ++k) alloc_rank_pf(*rk[r].d, *rk[r].st, ins[k], Ts[k], int(r), false, &cur[r][k]);
            }
            const uint64_t pipe0[2] = {pipe_seq_of(rk[0]), pipe_seq_of(rk[1])};
            const auto enqueue = [&](size_t k, size_t r) {
                p2p_set_prefill_mode_override_for_test(4);
                p2p_set_pipe_chunks_override_for_test(((uint32_t(k) + first_c4) & 1u) != 0u ? 4 : 2);
                CHECK(p2p_hc_write_prefill_mode(*rk[r].s, Ts[k], true, false) == 4);
                CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, cur[r][k], Ts[k], true, true));
            };
            if (rank_major) {
                for (size_t r = 0; r < rk.size(); ++r) {
                    for (size_t k = 0; k < Ts.size(); ++k) enqueue(k, r);
                }
            } else {
                for (size_t k = 0; k < Ts.size(); ++k) {
                    for (size_t r = 0; r < rk.size(); ++r) enqueue(k, r);
                }
            }
            p2p_set_prefill_mode_override_for_test(-1);
            p2p_set_pipe_chunks_override_for_test(-1);
            sync_group(rk);
            const int ge = group_errors(rk);
            CHECK(ge == 0);
            if (ge != 0) return;
            for (size_t r = 0; r < 2u; ++r) CHECK(pipe_seq_of(rk[r]) == pipe0[r] + Ts.size());
            for (size_t k = 0; k < Ts.size(); ++k) {
                for (size_t r = 0; r < rk.size(); ++r) {
                    const bool c = same_bits(dl_vec<uint16_t>(*rk[r].st, cur[r][k].h, href[k].size()), href[k]);
                    if (!c) {
                        std::fprintf(stderr, "  [FAIL] %s growing-T call %zu (T=%u, C=%d) rank %zu%s != mode 3\n", label, k, Ts[k],
                                     ((uint32_t(k) + first_c4) & 1u) != 0u ? 4 : 2, r, rank_major ? " (rank-major)" : "");
                    }
                    all = all && c;
                }
            }
        }
    }
    CHECK(all);
    std::printf("  %s: growing T (%u ... %u, %zu calls) with C switching 2 / 4 per call (both phases, per-call and rank-major) == mode 3 "
                "BITEXACT, pipe counter advanced once per call\n", label, Ts.front(), Ts.back(), Ts.size());
}

// [P16-W7] Long run on the nb = 64 pair: 50 back-to-back IN-PLACE large calls (one h buffer accumulating, the same x every call)
// under mode 3 (reference) vs mode 4 with C = 2 and C alternating 2 / 4 per call: final h bitwise equal on both ranks, error word
// 0, pipe counter +50. Prints the wall time per call of both (informational, never asserted).
void run_mode4_long(const std::vector<RankCtx>& rk, uint32_t T, uint32_t seed, const char* label) {
    constexpr uint32_t kCalls = 50u;
    const NormInputs   in     = make_norm_inputs(T, seed, false);
    const auto run = [&](int mode, int c_pattern, std::vector<uint16_t>* out_h, double* ms_per_call, uint64_t* pipe_delta) -> bool {
        // c_pattern: 0 = default / not applicable, 2 = fixed C = 2, 24 = alternating 2 / 4 per call
        RankNorm b[2];
        for (size_t r = 0; r < rk.size(); ++r) alloc_rank_pf(*rk[r].d, *rk[r].st, in, T, int(r), false, &b[r]);
        const uint64_t pipe0[2] = {pipe_seq_of(rk[0]), pipe_seq_of(rk[1])};
        p2p_set_prefill_mode_override_for_test(mode);
        const auto t_start = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < kCalls; ++i) {
            for (size_t r = 0; r < rk.size(); ++r) {
                if (c_pattern == 24) p2p_set_pipe_chunks_override_for_test((i & 1u) != 0u ? 4 : 2);
                else if (c_pattern == 2) p2p_set_pipe_chunks_override_for_test(2);
                CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, b[r], T, true, true));
            }
        }
        p2p_set_prefill_mode_override_for_test(-1);
        p2p_set_pipe_chunks_override_for_test(-1);
        sync_group(rk);
        *ms_per_call = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count() / kCalls;
        const int ge = group_errors(rk);
        CHECK(ge == 0);
        if (ge != 0) return false;
        *pipe_delta = pipe_seq_of(rk[0]) - pipe0[0];
        CHECK(pipe_seq_of(rk[1]) - pipe0[1] == *pipe_delta);
        out_h[0] = dl_vec<uint16_t>(*rk[0].st, b[0].h, size_t(T) * kHc * kH);
        out_h[1] = dl_vec<uint16_t>(*rk[1].st, b[1].h, size_t(T) * kHc * kH);
        return true;
    };
    std::vector<uint16_t> h3[2], h4a[2], h4b[2];
    double                ms3 = 0.0, ms4a = 0.0, ms4b = 0.0;
    uint64_t              d3 = 0u, d4a = 0u, d4b = 0u;
    if (!run(3, 0, h3, &ms3, &d3)) return;
    if (!run(4, 2, h4a, &ms4a, &d4a)) return;
    if (!run(4, 24, h4b, &ms4b, &d4b)) return;
    CHECK(d3 == 0u);
    CHECK(d4a == kCalls);
    CHECK(d4b == kCalls);
    const bool eq = same_bits(h3[0], h3[1]) && same_bits(h4a[0], h3[0]) && same_bits(h4a[1], h3[0]) && same_bits(h4b[0], h3[0]) &&
                    same_bits(h4b[1], h3[0]);
    if (!eq) std::fprintf(stderr, "  [FAIL] %s: %u in-place mode-4 calls != the mode-3 sequence\n", label, kCalls);
    CHECK(eq);
    std::printf("  %s: %u back-to-back in-place calls at T=%u: mode 4 (C=2, and C alternating 2 / 4) == mode 3 BITEXACT on both ranks, pipe "
                "counter +%u; wall ms / call (informational): mode 3 %.3f, mode 4 C=2 %.3f, mode 4 C=2/4 %.3f\n",
                label, kCalls, T, kCalls, ms3, ms4a, ms4b);
}

// [P16-W6] FRESH state pair (mode 4 requested at create => pipe events): T = 300 (75 tokens / chunk) with a NaN at token 5 / element 100 (chunk 0),
// an Inf at token 100 / element 0 (chunk 1) and a NaN at token 299 / element 63 (chunk 3). One mode-3 and one mode-4 call on the
// same pair: h bitwise equal on both ranks (mode 3 == mode 4, rank0 == rank1); exactly the three 64-element groups x 4 streams
// non-finite; error word 0.
void test_mode4_nonfinite(HipDevice& d0, HipDevice& d1) {
    constexpr uint32_t T = 300u;
    P2PAllReduceState  u0, u1;
    p2p_set_prefill_mode_override_for_test(4);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &u0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 4ULL << 20, 7u, &u1));
    CHECK_OK(p2p_allreduce_connect(u0, u1));
    p2p_set_prefill_mode_override_for_test(-1);
    u0.spin_limit = kTestSpinLimit;
    u1.spin_limit = kTestSpinLimit;
    if (!u0.connected() || !u1.connected() || !u0.pipe_connected || !u1.pipe_connected) {
        ++g_failures;
        return;
    }
    const std::vector<RankCtx> grp{{&d0, &d0.compute_stream(), &u0}, {&d1, &d1.compute_stream(), &u1}};
    NormInputs                 in = make_mixed_inputs(T, 32000u);
    in.x0[5u * kH + 100u]         = std::numeric_limits<float>::quiet_NaN();
    in.x1[100u * kH]              = std::numeric_limits<float>::infinity();
    in.x0[299u * kH + 63u]        = std::numeric_limits<float>::quiet_NaN();
    RankNorm b3[2], b4[2];
    for (int r = 0; r < 2; ++r) {
        alloc_rank_pf(*grp[size_t(r)].d, *grp[size_t(r)].st, in, T, r, false, &b3[size_t(r)]);
        alloc_rank_pf(*grp[size_t(r)].d, *grp[size_t(r)].st, in, T, r, false, &b4[size_t(r)]);
    }
    p2p_set_prefill_mode_override_for_test(3);
    CHECK(p2p_hc_write_prefill_mode(u0, T, true, false) == 3);
    for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*grp[r].st, *grp[r].s, b3[r], T, true, true));
    p2p_set_prefill_mode_override_for_test(4);
    CHECK(p2p_hc_write_prefill_mode(u0, T, true, false) == 4);
    for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*grp[r].st, *grp[r].s, b4[r], T, true, true));
    p2p_set_prefill_mode_override_for_test(-1);
    sync_group(grp);
    const int ge = group_errors(grp);
    CHECK(ge == 0);
    if (ge != 0) return;
    const size_t                n   = size_t(T) * kHc * kH;
    const std::vector<uint16_t> h30 = dl_vec<uint16_t>(*grp[0].st, b3[0].h, n);
    const std::vector<uint16_t> h31 = dl_vec<uint16_t>(*grp[1].st, b3[1].h, n);
    const std::vector<uint16_t> h40 = dl_vec<uint16_t>(*grp[0].st, b4[0].h, n);
    const std::vector<uint16_t> h41 = dl_vec<uint16_t>(*grp[1].st, b4[1].h, n);
    CHECK(same_bits(h30, h31));
    CHECK(same_bits(h30, h40));
    CHECK(same_bits(h30, h41));
    size_t wrong = 0, nonfinite = 0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t st = 0; st < kHc; ++st) {
            for (size_t c = 0; c < kH; ++c) {
                const uint16_t hv   = h40[(t * kHc + st) * kH + c];
                const bool     nf   = (hv & 0x7F80u) == 0x7F80u;
                const bool     want = (t == 5u && c >= 64u && c < 128u) || ((t == 100u || t == 299u) && c < 64u);
                nonfinite += nf ? 1u : 0u;
                wrong += (nf != want) ? 1u : 0u;
            }
        }
    }
    if (wrong != 0u) {
        std::fprintf(stderr, "  [FAIL] mode 4 non-finite propagation: %zu misplaced (non-finite total %zu, want 768)\n", wrong, nonfinite);
    }
    CHECK(wrong == 0u && nonfinite == 768u);
    std::printf("  dual-GPU nb=7: mode 4 NaN / Inf in chunks 0 / 1 / 3 confined to their 64-element groups (768 elements), == mode 3 BITEXACT\n");
    CHECK_OK(d0.set_current());
}

// [P16-W6] FRESH state pair, ONLY rank 0 launches a mode-4 call (rank 1 never does): rank 0's wait kernels must hit their (small)
// spin limit and set the error word instead of hanging; every stream drains. The pair is not reused afterwards.
void test_mode4_spin_timeout(HipDevice& d0, HipDevice& d1, int pipe_chunks) {
    constexpr uint32_t T = 256u;
    P2PAllReduceState  u0, u1;
    p2p_set_prefill_mode_override_for_test(4);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &u0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 4ULL << 20, 7u, &u1));
    CHECK_OK(p2p_allreduce_connect(u0, u1));
    u0.spin_limit = 1ULL << 14;
    u1.spin_limit = kTestSpinLimit;
    if (!u0.connected() || !u1.connected() || !u0.pipe_connected || !u1.pipe_connected) {
        p2p_set_prefill_mode_override_for_test(-1);
        ++g_failures;
        return;
    }
    CHECK(p2p_hc_write_prefill_mode(u0, T, true, false) == 4);
    CHECK(u0.copy_stream != nullptr && u1.copy_stream != nullptr);
    if (u0.copy_stream == nullptr || u1.copy_stream == nullptr) {
        p2p_set_prefill_mode_override_for_test(-1);
        return;
    }
    const NormInputs in = make_mixed_inputs(T, 33000u);
    RankNorm         b;
    alloc_rank_pf(d0, d0.compute_stream(), in, T, 0, false, &b);
    p2p_set_pipe_chunks_override_for_test(pipe_chunks);
    CHECK_OK(launch_hcw(d0.compute_stream(), u0, b, T, true, true));
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_pipe_chunks_override_for_test(-1);
    // [P16-W7] the states' PRIVATE copy streams carry the copies / posts (not the device's transfer stream)
    CHECK_OK(d0.compute_stream().synchronize());  // must return (bounded by the spin limit), not hang
    CHECK_OK(u0.copy_stream->synchronize());
    CHECK_OK(d1.compute_stream().synchronize());
    CHECK_OK(u1.copy_stream->synchronize());
    uint32_t e = 0u;
    CHECK_OK(p2p_allreduce_read_error(d0.compute_stream(), u0, &e));
    CHECK((e & kP2PErrSpinTimeout) != 0u);
    // leave nothing in flight before the states (and their events / buffers) are destroyed
    CHECK_OK(d0.compute_stream().synchronize());
    CHECK_OK(u0.copy_stream->synchronize());
    CHECK_OK(d1.compute_stream().synchronize());
    CHECK_OK(u1.copy_stream->synchronize());
    std::printf("  dual-GPU nb=7: lone rank-0 mode-4 call (C=%d) timed out cleanly (error word 0x%x)\n", pipe_chunks, e);
    CHECK_OK(d0.set_current());
}

// [P16-W6] Single-GPU loopback state (peer == self, copy stream = the same device's transfer stream): mode 3 then mode 4 of the
// same hc_write call (identical inputs) on the compute stream -> bitwise equal h, error word 0; then two more back-to-back
// mode-4 calls (per-chunk ack across calls) -> still equal.
void test_mode4_loopback(HipDevice& d0) {
    std::printf("[p2p] [p16-w6] mode 4 (pipelined INT8 wire) single-GPU loopback\n");
    P2PAllReduceState s;
    p2p_set_prefill_mode_override_for_test(4);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &s));
    CHECK_OK(p2p_allreduce_connect_loopback(s));
    p2p_set_prefill_mode_override_for_test(-1);
    s.spin_limit = kTestSpinLimit;
    CHECK(s.connected() && s.bulk_connected && s.pipe_connected);
    if (!s.connected() || !s.pipe_connected) return;
    // [P16-W7] a bulk state owns a PRIVATE non-blocking copy stream (never the device's shared transfer stream).
    CHECK(s.own_copy_stream != nullptr);
    CHECK(s.copy_stream != nullptr && s.copy_stream == s.own_copy_stream.get());
    CHECK(s.copy_stream != &d0.transfer_stream());
    CHECK(s.copy_stream == nullptr || s.copy_stream->device_id() == s.device_id);
    HipStream&                 st = d0.compute_stream();
    const std::vector<RankCtx> grp{{&d0, &st, &s}};
    uint32_t                   seed = 34000u;
    size_t                     n_ok = 0, n_all = 0;
    for (const int pipe_chunks : {2, 4}) {
    for (const uint32_t T : {256u, 257u, 1024u}) {
        const NormInputs in = make_mixed_inputs(T, seed);
        seed += 10u;
        for (const bool rnd : {false, true}) {
            RankNorm b3, b4, b5, b6;
            alloc_rank_pf(d0, st, in, T, 0, false, &b3);
            alloc_rank_pf(d0, st, in, T, 0, false, &b4);
            alloc_rank_pf(d0, st, in, T, 0, false, &b5);
            alloc_rank_pf(d0, st, in, T, 0, false, &b6);
            const uint64_t pipe0 = pipe_seq_of(grp[0]);
            p2p_set_prefill_mode_override_for_test(3);
            CHECK(p2p_hc_write_prefill_mode(s, T, true, false) == 3);
            CHECK_OK(launch_hcw(st, s, b3, T, rnd, true));
            p2p_set_prefill_mode_override_for_test(4);
            p2p_set_pipe_chunks_override_for_test(pipe_chunks);
            CHECK(p2p_hc_write_prefill_mode(s, T, true, false) == 4);
            CHECK_OK(launch_hcw(st, s, b4, T, rnd, true));
            CHECK_OK(launch_hcw(st, s, b5, T, rnd, true));  // back-to-back mode-4 calls
            CHECK_OK(launch_hcw(st, s, b6, T, rnd, true));
            p2p_set_prefill_mode_override_for_test(-1);
            p2p_set_pipe_chunks_override_for_test(-1);
            CHECK_OK(st.synchronize());
            CHECK_OK(s.copy_stream->synchronize());
            CHECK(group_errors(grp) == 0);
            CHECK(pipe_seq_of(grp[0]) == pipe0 + 3u);  // the three mode-4 calls really pipelined
            const size_t                n  = size_t(T) * kHc * kH;
            const std::vector<uint16_t> h3 = dl_vec<uint16_t>(st, b3.h, n);
            const bool                  ok = same_bits(h3, dl_vec<uint16_t>(st, b4.h, n)) &&
                            same_bits(h3, dl_vec<uint16_t>(st, b5.h, n)) && same_bits(h3, dl_vec<uint16_t>(st, b6.h, n));
            if (!ok) std::fprintf(stderr, "  [FAIL] loopback mode 4 (C=%d) != mode 3 at T=%u%s\n", pipe_chunks, T, rnd ? " round" : " exact");
            CHECK(ok);
            n_ok += ok ? 1u : 0u;
            ++n_all;
        }
    }
    }
    std::printf("  loopback nb=7: mode 4 (C = 2 and C = 4) == mode 3 BITEXACT (also two back-to-back mode-4 calls): %zu / %zu cases\n", n_ok, n_all);
    CHECK_OK(d0.set_current());
}

// A graph captured at T = 256 (forced mode 0 under capture, main channel) replayed BETWEEN eager mode-1 / mode-2 calls on
// the same state pair: the real cross-channel seq / parity check. Every output must equal the host h'.
void run_prefill_graph_interleave(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    constexpr uint32_t T = 256u;
    const NormInputs   in = make_mixed_inputs(T, seed);  // [P16-W5] mixed magnitudes: mode 3 is checked against F32 below
    const std::vector<uint16_t> href    = ref_hc_write(in, T, true, true);   // BF16-wire model (graph + modes 1 / 2: bitwise)
    const std::vector<uint16_t> href_ex = ref_hc_write(in, T, true, false);  // exact-F32 model (mode 3: rel_l2)
    // [P16-W9] mode 5 shares the main channel (seq / parity) with the captured mode-0 graph: the hardest lockstep case.
    for (const int mode : {1, 2, 3, 4, 5}) {
        p2p_set_prefill_mode_override_for_test(mode);
        CHECK(p2p_hc_write_prefill_mode(*rk[0].s, T, true, false) == mode);
        CHECK(p2p_hc_write_prefill_mode(*rk[0].s, T, true, true) == 0);  // capturing -> legacy kernel
        RankNorm gb[2];
        for (int r = 0; r < 2; ++r) alloc_rank_pf(*rk[size_t(r)].d, *rk[size_t(r)].st, in, T, r, false, &gb[r]);
        std::unique_ptr<HipGraphExec> g[2];
        for (size_t r = 0; r < 2u; ++r) {
            CHECK_OK(rk[r].d->set_current());
            CHECK_OK(rk[r].st->begin_capture());
            CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, gb[r], T, true, true));
            CHECK_OK(rk[r].st->end_capture(&g[r]));
        }
        CHECK_OK(rk[0].d->set_current());
        if (!g[0] || !g[1]) {
            ++g_failures;
            p2p_set_prefill_mode_override_for_test(-1);
            return;
        }
        bool all = true;
        for (int it = 0; it < 3; ++it) {
            RankNorm e1[2], e2[2];
            for (int r = 0; r < 2; ++r) {
                alloc_rank_pf(*rk[size_t(r)].d, *rk[size_t(r)].st, in, T, r, false, &e1[r]);
                alloc_rank_pf(*rk[size_t(r)].d, *rk[size_t(r)].st, in, T, r, false, &e2[r]);
                reload_h(*rk[size_t(r)].st, in, T, gb[r]);
            }
            for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, e1[r], T, true, true));
            for (size_t r = 0; r < 2u; ++r) CHECK_OK(rk[r].st->launch_graph(*g[r]));
            for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, e2[r], T, true, true));
            sync_group(rk);
            const int ge = group_errors(rk);
            CHECK(ge == 0);
            if (ge != 0) {
                p2p_set_prefill_mode_override_for_test(-1);
                return;
            }
            std::vector<uint16_t> e1_r0, e2_r0;  // mode 3: rank 1's eager outputs must equal rank 0's bitwise
            for (size_t r = 0; r < 2u; ++r) {
                const std::vector<uint16_t> a1 = dl_vec<uint16_t>(*rk[r].st, e1[r].h, href.size());
                const std::vector<uint16_t> ag = dl_vec<uint16_t>(*rk[r].st, gb[r].h, href.size());
                const std::vector<uint16_t> a2 = dl_vec<uint16_t>(*rk[r].st, e2[r].h, href.size());
                bool c = same_bits(ag, href);  // the replayed mode-0 graph stays BF16-wire bit-exact (decode / HipGraph unchanged)
                if (mode >= 3) {
                    // eager INT8 calls (modes 3 / 4 / 5): lossy vs F32 but finite, within 5e-3 and rank0 == rank1 bitwise
                    c = c && rel_l2_bf16(a1, href_ex) < 5e-3 && rel_l2_bf16(a2, href_ex) < 5e-3 &&
                        count_nonfinite_bf16(a1) == 0u && count_nonfinite_bf16(a2) == 0u && !same_bits(a1, href);
                    if (r == 0u) {
                        e1_r0 = a1;
                        e2_r0 = a2;
                    } else {
                        c = c && same_bits(a1, e1_r0) && same_bits(a2, e2_r0);
                    }
                } else {
                    c = c && same_bits(a1, href) && same_bits(a2, href);
                }
                if (!c) std::fprintf(stderr, "  [FAIL] %s mode %d iter %d rank %zu: eager / graph / eager != host h'\n", label, mode, it, r);
                all = all && c;
            }
        }
        CHECK(all);
        p2p_set_prefill_mode_override_for_test(-1);
    }
    std::printf("  %s: eager mode 1 / 2 <-> replayed mode-0 graph (T=256) interleaved x3: == host h' BITEXACT; eager mode 3 / 4 / 5: "
                "rel_l2 < 5e-3, rank0 == rank1, graph still == host h'\n", label);
}

// ---------------------------------------------------------------------------------------------------
// [P16-W8] MAGNETO_Q4_P2P_BULK_OPT: fused mode-3 gate (in the INT8 pack) + ack (in the reduce kernel, u32 block-arrival counter) +
// two-vectors-per-thread reduce with one shuffled scale load per 8 lanes. Every output must be BITWISE equal to the legacy sequence.
// ---------------------------------------------------------------------------------------------------
// [P16-W9] the default flipped to OFF (legacy mode-3 sequence): "1" opts in to the fused turbo path.
void test_bulk_opt_knob() {
    if (std::getenv("MAGNETO_Q4_P2P_BULK_OPT") == nullptr) CHECK(!p2p_bulk_opt());
    p2p_set_bulk_opt_override_for_test(0);
    CHECK(!p2p_bulk_opt());
    p2p_set_bulk_opt_override_for_test(1);
    CHECK(p2p_bulk_opt());
    p2p_set_bulk_opt_override_for_test(7);  // any non-zero value = on
    CHECK(p2p_bulk_opt());
    p2p_set_bulk_opt_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_P2P_BULK_OPT") == nullptr) CHECK(!p2p_bulk_opt());
}

// A rank's mode-2 / 3 bulk call counter (ctrl bulk line, word 0): +1 per mode-2 / 3 call (also on the error path and for the fused
// ack); the fused reduce kernel's u32 block-arrival counter (same line, kP2PBulkArriveOffset) must be 0 between kernels.
uint64_t bulk_seq_of(const RankCtx& c) {
    uint64_t v = ~uint64_t(0);
    CHECK_OK(c.st->download_sync(c.s->ctrl.view(kP2PCtrlBulkOffset, sizeof(uint64_t)), &v, sizeof(uint64_t)));
    return v;
}

uint32_t bulk_arrive_of(const RankCtx& c) {
    uint32_t v = ~0u;
    CHECK_OK(c.st->download_sync(c.s->ctrl.view(kP2PCtrlBulkOffset + kP2PBulkArriveOffset, sizeof(uint32_t)), &v, sizeof(uint32_t)));
    return v;
}

// Calls of a list that take the bulk channel (large eager wire_bf16 hc_write calls); the others use the main / 1wg channels.
size_t count_large_calls(const std::vector<PfCall>& calls) {
    size_t n = 0;
    for (const PfCall& c : calls) n += (!c.norm && c.wire && c.T >= kP2PPrefillMinTokens) ? 1u : 0u;
    return n;
}

// ONE large call per rank under (prefill mode, BULK_OPT override); out[r] = rank r's h.
bool run_one_large(const std::vector<RankCtx>& rk, const NormInputs& in, uint32_t T, bool rnd, int mode, int opt,
                   std::vector<std::vector<uint16_t>>* out) {
    std::vector<RankNorm> b(rk.size());
    for (size_t r = 0; r < rk.size(); ++r) alloc_rank_pf(*rk[r].d, *rk[r].st, in, T, int(r), false, &b[r]);
    p2p_set_prefill_mode_override_for_test(mode);
    p2p_set_bulk_opt_override_for_test(opt);
    for (size_t r = 0; r < rk.size(); ++r) {
        CHECK(p2p_hc_write_prefill_mode(*rk[r].s, T, true, false) == mode);
        CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, b[r], T, rnd, true));
    }
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_bulk_opt_override_for_test(-1);
    sync_group(rk);
    const int ge = group_errors(rk);
    CHECK(ge == 0);
    if (ge != 0) return false;
    out->assign(rk.size(), std::vector<uint16_t>());
    for (size_t r = 0; r < rk.size(); ++r) (*out)[r] = dl_vec<uint16_t>(*rk[r].st, b[r].h, size_t(T) * kHc * kH);
    return true;
}

struct BulkStep {
    int mode;  // 2 (BF16 bulk) | 3 (INT8) | 4 (pipelined INT8)
    int opt0;  // BULK_OPT override while rank 0's call of this step is enqueued
    int opt1;  // ... rank 1's (the wire protocol is identical, so the two may differ)
};

std::vector<std::vector<BulkStep>> bulk_mix_sequences() {
    return {
        {{2, 1, 1}, {3, 1, 1}, {4, 1, 1}, {3, 0, 0}, {2, 0, 0}, {4, 1, 1}, {2, 1, 1}, {3, 1, 0}},
        {{3, 1, 0}, {3, 0, 1}, {3, 1, 1}, {3, 0, 0}, {4, 1, 1}, {3, 1, 1}, {2, 0, 0}, {3, 0, 1}},
    };
}

// One cross-mode sequence of large calls of ONE input on one state (pair), back-to-back (per-call or rank-major enqueue): every mode-2
// output == `ref2`, every mode-3 / 4 output == `ref3` (the legacy mode-3 result) on every rank; the bulk counter advanced by the number
// of mode-2 / 3 calls, the pipe counter by the number of mode-4 calls, the arrival counter is 0, the error word is 0.
bool run_bulk_mix(const std::vector<RankCtx>& rk, const NormInputs& in, uint32_t T, bool rnd, const std::vector<uint16_t>& ref2,
                  const std::vector<uint16_t>& ref3, const std::vector<BulkStep>& steps, bool rank_major, const std::string& tag) {
    const size_t          nr = rk.size();
    std::vector<RankNorm> bufs(steps.size() * nr);
    for (size_t i = 0; i < steps.size(); ++i) {
        for (size_t r = 0; r < nr; ++r) alloc_rank_pf(*rk[r].d, *rk[r].st, in, T, int(r), false, &bufs[i * nr + r]);
    }
    std::vector<uint64_t> bulk0(nr), pipe0(nr);
    for (size_t r = 0; r < nr; ++r) {
        bulk0[r] = bulk_seq_of(rk[r]);
        pipe0[r] = pipe_seq_of(rk[r]);
    }
    uint64_t want_bulk = 0u, want_pipe = 0u;
    for (const BulkStep& bs : steps) {
        if (bs.mode == 4) ++want_pipe;
        else ++want_bulk;
    }
    const auto enqueue = [&](size_t i, size_t r) {
        p2p_set_prefill_mode_override_for_test(steps[i].mode);
        p2p_set_bulk_opt_override_for_test(r == 0u ? steps[i].opt0 : steps[i].opt1);
        CHECK(p2p_hc_write_prefill_mode(*rk[r].s, T, true, false) == steps[i].mode);
        CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, bufs[i * nr + r], T, rnd, true));
    };
    if (rank_major) {
        for (size_t r = 0; r < nr; ++r) {
            for (size_t i = 0; i < steps.size(); ++i) enqueue(i, r);
        }
    } else {
        for (size_t i = 0; i < steps.size(); ++i) {
            for (size_t r = 0; r < nr; ++r) enqueue(i, r);
        }
    }
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_bulk_opt_override_for_test(-1);
    sync_group(rk);
    const int ge = group_errors(rk);
    CHECK(ge == 0);
    if (ge != 0) return false;
    bool all = true;
    for (size_t r = 0; r < nr; ++r) {
        const bool cnt = bulk_seq_of(rk[r]) == bulk0[r] + want_bulk && pipe_seq_of(rk[r]) == pipe0[r] + want_pipe &&
                         bulk_arrive_of(rk[r]) == 0u;
        if (!cnt) std::fprintf(stderr, "  [FAIL] %s bulk mix%s rank %zu: bulk / pipe / arrival counters off\n", tag.c_str(),
                               rank_major ? " (rank-major)" : "", r);
        CHECK(cnt);
        all = all && cnt;
    }
    for (size_t i = 0; i < steps.size(); ++i) {
        const std::vector<uint16_t>& want = (steps[i].mode == 2) ? ref2 : ref3;
        for (size_t r = 0; r < nr; ++r) {
            const bool c = same_bits(dl_vec<uint16_t>(*rk[r].st, bufs[i * nr + r].h, want.size()), want);
            if (!c) {
                std::fprintf(stderr, "  [FAIL] %s bulk mix%s step %zu (mode %d, opt %d/%d) rank %zu != its mode reference\n", tag.c_str(),
                             rank_major ? " (rank-major)" : "", i, steps[i].mode, steps[i].opt0, steps[i].opt1, r);
            }
            all = all && c;
        }
    }
    CHECK(all);
    return all;
}

// Both mix sequences, per-call and rank-major, for one input (references: mode 2, and the LEGACY mode 3 = BULK_OPT 0).
bool run_bulk_mixes(const std::vector<RankCtx>& rk, const NormInputs& in, uint32_t T, bool rnd, const std::string& tag) {
    std::vector<std::vector<uint16_t>> r2, r3;
    if (!run_one_large(rk, in, T, rnd, 2, 1, &r2)) return false;
    if (!run_one_large(rk, in, T, rnd, 3, 0, &r3)) return false;
    bool ok = true;
    for (size_t r = 1; r < rk.size(); ++r) ok = ok && same_bits(r3[r], r3[0]) && same_bits(r2[r], r2[0]);
    CHECK(ok);
    if (!ok) return false;
    for (const std::vector<BulkStep>& seq : bulk_mix_sequences()) {
        for (const bool rank_major : {false, true}) {
            if (!run_bulk_mix(rk, in, T, rnd, r2[0], r3[0], seq, rank_major, tag)) return false;
        }
    }
    return true;
}

// Large calls with a hidden size / stream count other than the 2048 / 4 of every other test: the non-2048 and non-hc4 template
// branches of the mode-3 reduce kernels (hidden % 64 == 0 keeps them in mode 3).
struct GenCase {
    uint32_t T;
    uint32_t hidden;
    uint32_t hc;
};

struct GenInputs {
    std::vector<float>    x0, x1, inj;
    std::vector<uint16_t> h;
};

GenInputs make_gen_inputs(const GenCase& c, uint32_t seed) {
    GenInputs      g;
    const size_t   ne = size_t(c.T) * c.hidden;
    g.x0.resize(ne);
    g.x1.resize(ne);
    g.h.resize(ne * c.hc);
    g.inj.resize(size_t(c.T) * c.hc);
    Xs64 rng(seed);
    for (size_t grp64 = 0; grp64 < ne / 64u; ++grp64) {  // per-64-element-group magnitudes 1e-3 .. 1e3
        const float s0 = std::pow(10.0f, -3.0f + 6.0f * rng.next());
        const float s1 = s0 * (0.5f + rng.next());
        for (size_t i = 0; i < 64u; ++i) {
            g.x0[grp64 * 64u + i] = s0 * (rng.next() * 2.0f - 1.0f);
            g.x1[grp64 * 64u + i] = s1 * (rng.next() * 2.0f - 1.0f);
        }
    }
    for (uint16_t& hv : g.h) {
        const uint16_t hb = f32_to_bf16(rng.next() * 8.0f - 4.0f);
        hv                = (hb == 0x8000u) ? uint16_t(0u) : hb;
    }
    for (size_t i = 0; i < g.inj.size(); ++i) g.inj[i] = 0.125f + 0.0625f * static_cast<float>((i * 7u + seed) % 29u);
    return g;
}

void alloc_gen(HipDevice& d, HipStream& st, const GenCase& c, const GenInputs& g, int rank, RankNorm* b) {
    const std::vector<float>& x = (rank == 0) ? g.x0 : g.x1;
    CHECK_OK(d.alloc_device(uint64_t(c.T) * c.hidden * 4u, &b->x));
    CHECK_OK(d.alloc_device(uint64_t(c.T) * c.hc * c.hidden * 2u, &b->h));
    CHECK_OK(d.alloc_device(uint64_t(c.T) * c.hc * 4u, &b->inj));
    CHECK_OK(st.upload_sync(x.data(), b->x.view(), uint64_t(c.T) * c.hidden * 4u));
    CHECK_OK(st.upload_sync(g.h.data(), b->h.view(), uint64_t(c.T) * c.hc * c.hidden * 2u));
    CHECK_OK(st.upload_sync(g.inj.data(), b->inj.view(), uint64_t(c.T) * c.hc * 4u));
    CHECK_OK(st.synchronize());
}

Status launch_hcw_gen(HipStream& st, const P2PAllReduceState& s, RankNorm& b, const GenCase& c, bool rnd) {
    P2PAllReduceHcWriteArgs a;
    a.input      = b.x.view();
    a.h          = b.h.view();
    a.inj        = b.inj.view();
    a.num_tokens = c.T;
    a.hidden     = c.hidden;
    a.hc         = c.hc;
    a.round_bf16 = rnd;
    a.wire_bf16  = true;
    return launch_p2p_allreduce_hc_write(st, s, a);
}

// Three back-to-back calls of one input (distinct h buffers) requesting prefill `mode` under BULK_OPT `opt` (the resolver result must
// be `mode`; a launch-time demotion such as hidden % 64 != 0 -> mode 2 is NOT visible to it); out[call * nranks + rank] = h.
bool run_gen(const std::vector<RankCtx>& rk, const GenCase& c, const GenInputs& g, bool rnd, int mode, int opt, bool rank_major,
             std::vector<std::vector<uint16_t>>* out) {
    constexpr size_t      kCalls = 3;
    const size_t          nr     = rk.size();
    const size_t          hn     = size_t(c.T) * c.hc * c.hidden;
    std::vector<RankNorm> bufs(kCalls * nr);
    for (size_t i = 0; i < kCalls; ++i) {
        for (size_t r = 0; r < nr; ++r) alloc_gen(*rk[r].d, *rk[r].st, c, g, int(r), &bufs[i * nr + r]);
    }
    p2p_set_prefill_mode_override_for_test(mode);
    p2p_set_bulk_opt_override_for_test(opt);
    const auto enqueue = [&](size_t i, size_t r) {
        CHECK(p2p_hc_write_prefill_mode(*rk[r].s, c.T, true, false) == mode);
        CHECK_OK(launch_hcw_gen(*rk[r].st, *rk[r].s, bufs[i * nr + r], c, rnd));
    };
    if (rank_major) {
        for (size_t r = 0; r < nr; ++r) {
            for (size_t i = 0; i < kCalls; ++i) enqueue(i, r);
        }
    } else {
        for (size_t i = 0; i < kCalls; ++i) {
            for (size_t r = 0; r < nr; ++r) enqueue(i, r);
        }
    }
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_bulk_opt_override_for_test(-1);
    sync_group(rk);
    const int ge = group_errors(rk);
    CHECK(ge == 0);
    if (ge != 0) return false;
    for (size_t r = 0; r < nr; ++r) CHECK(bulk_arrive_of(rk[r]) == 0u);
    out->assign(kCalls * nr, std::vector<uint16_t>());
    for (size_t i = 0; i < kCalls; ++i) {
        for (size_t r = 0; r < nr; ++r) (*out)[i * nr + r] = dl_vec<uint16_t>(*rk[r].st, bufs[i * nr + r].h, hn);
    }
    return true;
}

void run_bulk_gen_suite(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    std::vector<GenCase> cases = {
        {256u, 2048u, 4u}, {257u, 2048u, 4u}, {1024u, 2048u, 4u}, {256u, 64u, 4u},  {300u, 192u, 4u},
        {257u, 2112u, 4u}, {256u, 1024u, 3u}, {300u, 2048u, 2u},  {256u, 128u, 1u},
    };
    if (rk[0].s->slot_bytes >= (16ULL << 20)) cases.push_back({4096u, 2048u, 4u});
    size_t n_cases = 0;
    for (const GenCase& c : cases) {
        for (const bool rnd : {false, true}) {
            if (c.T > 1024u && !rnd) continue;  // bound the runtime of the T = 4096 case
            const GenInputs                    g = make_gen_inputs(c, seed);
            seed += 7u;
            std::vector<std::vector<uint16_t>> ref;
            if (!run_gen(rk, c, g, rnd, 3, 0, false, &ref)) return;
            bool ok = (count_nonfinite_bf16(ref[0]) == 0u);
            for (const std::vector<uint16_t>& o : ref) ok = ok && same_bits(o, ref[0]);  // 3 calls x ranks all identical
            struct Run {
                int  opt;
                bool rank_major;
            };
            const Run runs[] = {{1, false}, {1, true}, {0, true}};
            for (const Run& run : runs) {
                if (c.T > 1024u && run.opt == 0) continue;
                std::vector<std::vector<uint16_t>> cur;
                if (!run_gen(rk, c, g, rnd, 3, run.opt, run.rank_major, &cur)) return;
                for (const std::vector<uint16_t>& o : cur) ok = ok && same_bits(o, ref[0]);
            }
            if (!ok) {
                std::fprintf(stderr, "  [FAIL] %s BULK_OPT shapes T=%u hidden=%u hc=%u %s: opt 1 / 0 != legacy (or non-finite)\n", label, c.T,
                             c.hidden, c.hc, rnd ? "round" : "exact");
            }
            CHECK(ok);
            ++n_cases;
        }
    }
    std::printf("  %s: BULK_OPT 1 == 0 BITEXACT on %zu (T, hidden, hc, round) shape cases (hidden 64..2112, hc 1..4; 3 back-to-back calls, "
                "per-call and rank-major, rank0 == rank1), arrival counter 0\n", label, n_cases);
}

// hidden % 64 != 0 (hidden % 8 == 0): a mode-3 request demotes to mode 2 (BF16 wire) AT LAUNCH, invisible to the resolver, and the
// fused INT8 kernels must never engage (`opt = int8 && ...`): BULK_OPT 1 and 0 are both BITWISE equal to a plain mode-2 run of the
// same input; each call advances the bulk counter by 1 (the mode-2 ack), the pipe counter is untouched, the arrival counter stays 0.
void run_bulk_demote_suite(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    const size_t          nr       = rk.size();
    const GenCase         cases[]  = {{256u, 96u, 4u}, {257u, 2080u, 4u}};
    for (const GenCase& c : cases) {
        const GenInputs                    g = make_gen_inputs(c, seed);
        seed += 5u;
        std::vector<std::vector<uint16_t>> ref2, on, off;
        if (!run_gen(rk, c, g, true, 2, 1, false, &ref2)) return;
        std::vector<uint64_t> bulk0(nr), pipe0(nr);
        for (size_t r = 0; r < nr; ++r) {
            bulk0[r] = bulk_seq_of(rk[r]);
            pipe0[r] = pipe_seq_of(rk[r]);
        }
        if (!run_gen(rk, c, g, true, 3, 1, false, &on)) return;
        if (!run_gen(rk, c, g, true, 3, 0, true, &off)) return;
        bool ok = true;
        for (const std::vector<uint16_t>& o : ref2) ok = ok && same_bits(o, ref2[0]);
        for (const std::vector<uint16_t>& o : on) ok = ok && same_bits(o, ref2[0]);
        for (const std::vector<uint16_t>& o : off) ok = ok && same_bits(o, ref2[0]);
        for (size_t r = 0; r < nr; ++r) {
            ok = ok && bulk_seq_of(rk[r]) == bulk0[r] + 6u && pipe_seq_of(rk[r]) == pipe0[r] && bulk_arrive_of(rk[r]) == 0u;
        }
        if (!ok) std::fprintf(stderr, "  [FAIL] %s hidden=%u (not a multiple of 64): mode 3 request != mode 2 / counters off\n", label, c.hidden);
        CHECK(ok);
    }
    std::printf("  %s: hidden not a multiple of 64 (96, 2080): mode-3 request demotes to mode 2 at launch under BULK_OPT 1 / 0, BITEXACT == mode 2, "
                "bulk counter +1 per call, pipe counter unchanged, arrival counter 0\n", label);
}

// Interleaved large / small / 1wg call lists (the mode-3 suite shape) under {BULK_OPT 1 per-call, 1 rank-major, 0 rank-major} vs the
// legacy {BULK_OPT 0 per-call} reference: EVERY output (large, small main-channel, 1wg h AND hn; both ranks) bitwise equal; bulk
// counter + arrival counter checked; then the cross-mode 2 / 3 / 4 sequences with BULK_OPT on / off / different per rank.
void run_bulk_opt_suite(const std::vector<RankCtx>& rk, const std::vector<uint32_t>& Ts, uint32_t seed, const char* label) {
    const std::vector<DeviceBuffer> nw = upload_norm_w(rk, seed + 90u);
    const PfConfig                  cfgs[] = {{3, 0, false}, {3, 0, true}, {3, 0, true}};
    const int                       opts[] = {1, 1, 0};
    for (const uint32_t T : Ts) {
        std::vector<NormInputs> ins;
        ins.push_back(make_mixed_inputs(T, seed + 1u));           // 0: large A
        ins.push_back(make_mixed_inputs(T, seed + 11u));          // 1: large B
        ins.push_back(make_norm_inputs(3u, seed + 21u, false));   // 2
        ins.push_back(make_norm_inputs(7u, seed + 31u, false));   // 3
        ins.push_back(make_norm_inputs(16u, seed + 41u, false));  // 4
        seed += 100u;
        for (const bool rnd : {false, true}) {
            if (T > 1024u && !rnd) continue;  // bound the runtime of the T = 4096 case
            const std::vector<PfCall> calls = {
                {false, T, rnd, true, 0, 0},     // large
                {false, 3u, rnd, true, 0, 2},    // small main channel
                {false, T, !rnd, true, 0, 1},    // large
                {true, 7u, rnd, true, 1, 3},     // 1wg (decode path), 1 WG / token
                {false, T, rnd, true, 0, 0},     // large
                {false, T, rnd, true, 0, 1},     // large, back to back with the previous one
                {true, 4u, rnd, true, 2, 3},     // 1wg, 2 WGs / token
                {false, 16u, rnd, false, 0, 4},  // main-channel F32
                {false, T, rnd, true, 0, 0},     // large
            };
            const std::string tag = std::string(label) + " T=" + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<PfOut> ref;
            p2p_set_bulk_opt_override_for_test(0);
            bool ok = run_pf_config(rk, ins, calls, nw, cfgs[0], &ref);
            p2p_set_bulk_opt_override_for_test(-1);
            CHECK(ok);
            if (!ok) return;
            for (size_t k = 0; k < 3u; ++k) {
                std::vector<uint64_t> bulk0(rk.size());
                for (size_t r = 0; r < rk.size(); ++r) bulk0[r] = bulk_seq_of(rk[r]);
                p2p_set_bulk_opt_override_for_test(opts[k]);
                std::vector<PfOut> cur;
                ok = run_pf_config(rk, ins, calls, nw, cfgs[k], &cur);  // CHECKs the resolved mode (3) and the error word
                p2p_set_bulk_opt_override_for_test(-1);
                CHECK(ok);
                if (!ok) return;
                for (size_t r = 0; r < rk.size(); ++r) {
                    CHECK(bulk_seq_of(rk[r]) == bulk0[r] + count_large_calls(calls));
                    CHECK(bulk_arrive_of(rk[r]) == 0u);
                }
                bool all = true;
                for (size_t i = 0; i < calls.size(); ++i) {
                    bool same = same_bits(cur[i].h[0], ref[i].h[0]) && same_bits(cur[i].h[1], ref[i].h[0]);
                    if (calls[i].norm) same = same && same_bits(cur[i].hn[0], ref[i].hn[0]) && same_bits(cur[i].hn[1], ref[i].hn[0]);
                    if (!same) {
                        std::fprintf(stderr, "  [FAIL] %s BULK_OPT=%d%s call %zu (T=%u%s): != legacy BULK_OPT=0\n", tag.c_str(), opts[k],
                                     cfgs[k].rank_major ? " (rank-major)" : "", i, calls[i].T, calls[i].norm ? " norm" : "");
                    }
                    all = all && same;
                }
                CHECK(all);
            }
            if (!run_bulk_mixes(rk, ins[0], T, rnd, tag)) return;
        }
    }
    std::printf("  %s: BULK_OPT 1 (per-call + rank-major) and 0 == legacy BITEXACT (large + small + 1wg + F32 calls, both ranks), bulk / "
                "arrival counters; cross-mode 2 / 3 / 4 sequences with BULK_OPT on / off / split per rank == per-mode references\n",
                label);
}

// FRESH state pair, ONLY rank 0 launches a mode-3 BULK_OPT=1 call: its ready-wait kernel hits the (small) spin limit and sets the
// error word; the fused reduce kernel then skips the reduce work but EVERY block still arrives: the arrival counter returns to 0 and
// the ack / bulk counter advance exactly like the legacy `ctl<2>` (counter == 1). The pair is not reused afterwards.
void test_bulk_opt_spin_timeout(HipDevice& d0, HipDevice& d1) {
    constexpr uint32_t T = 256u;
    P2PAllReduceState  u0, u1;
    p2p_set_prefill_mode_override_for_test(3);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &u0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 4ULL << 20, 7u, &u1));
    CHECK_OK(p2p_allreduce_connect(u0, u1));
    u0.spin_limit = 1ULL << 14;
    u1.spin_limit = kTestSpinLimit;
    if (!u0.connected() || !u1.connected() || !u0.bulk_connected) {
        p2p_set_prefill_mode_override_for_test(-1);
        ++g_failures;
        return;
    }
    const NormInputs in = make_mixed_inputs(T, 35000u);
    RankNorm         b;
    alloc_rank_pf(d0, d0.compute_stream(), in, T, 0, false, &b);
    p2p_set_bulk_opt_override_for_test(1);
    CHECK(p2p_hc_write_prefill_mode(u0, T, true, false) == 3);
    CHECK_OK(launch_hcw(d0.compute_stream(), u0, b, T, true, true));
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_bulk_opt_override_for_test(-1);
    CHECK_OK(d0.compute_stream().synchronize());  // must return (bounded by the spin limit), not hang
    CHECK_OK(d1.compute_stream().synchronize());
    uint32_t e = 0u;
    CHECK_OK(p2p_allreduce_read_error(d0.compute_stream(), u0, &e));
    CHECK((e & kP2PErrSpinTimeout) != 0u);
    const RankCtx c0{&d0, &d0.compute_stream(), &u0};
    CHECK(bulk_arrive_of(c0) == 0u);
    CHECK(bulk_seq_of(c0) == 1u);
    // the error path skipped the reduce work: h is still the untouched input residual
    CHECK(same_bits(dl_vec<uint16_t>(d0.compute_stream(), b.h, size_t(T) * kHc * kH),
                    std::vector<uint16_t>(in.h.begin(), in.h.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kHc * kH))));
    CHECK_OK(d0.compute_stream().synchronize());
    CHECK_OK(d1.compute_stream().synchronize());
    std::printf("  dual-GPU nb=7: lone rank-0 mode-3 BULK_OPT=1 call timed out cleanly (error word 0x%x), arrival counter 0, bulk counter 1\n", e);
    CHECK_OK(d0.set_current());
}

// ---------------------------------------------------------------------------------------------------
// [P16-W9] MAGNETO_Q4_P2P_PREFILL_MODE=5: direct BAR1 INT8 posted-write fused single-kernel AllReduce on the MAIN channel. Mode 3's
// INT8 wire (same quantizer, same reduce expressions) without the copy engine: h must be BITWISE equal to mode 3, rank0 == rank1, and
// the mode must interleave with modes 0 / 1 / 2 / 3 / 4 and the small / 1wg calls without desynchronizing the main (seq / parity) or
// the bulk channel.
// ---------------------------------------------------------------------------------------------------

// A rank's main-channel epoch words seq[0 .. num_blocks) (ctrl bytes [0, 8 * nb)): every main-channel call (prefill modes 0 / 1 / 5,
// small calls, F32 calls, graph replays) advances EVERY seq[b] by exactly 1 (one epoch per call, all blocks handshake, also blocks
// without work); the bulk / pipe channels never touch them. Catches a mode-5 request that silently ran another path.
std::vector<uint64_t> main_seq_of(const RankCtx& c) {
    std::vector<uint64_t> v(c.s->num_blocks, ~uint64_t(0));
    CHECK_OK(c.st->download_sync(c.s->ctrl.view(0, uint64_t(v.size()) * sizeof(uint64_t)), v.data(), v.size() * sizeof(uint64_t)));
    return v;
}

bool main_seq_advanced(const std::vector<uint64_t>& before, const std::vector<uint64_t>& after, uint64_t n) {
    if (before.size() != after.size() || before.empty()) return false;
    for (size_t b = 0; b < before.size(); ++b) {
        if (after[b] != before[b] + n) return false;
    }
    return true;
}

// Calls of a list that take the MAIN channel when the large wire calls run prefill mode `large_mode`: every non-norm call, except a
// large call under a bulk-channel mode (2 / 3 / 4). The norm calls of these lists use the 1wg channel (T <= 16).
size_t count_main_calls(const std::vector<PfCall>& calls, int large_mode) {
    size_t n = 0;
    for (const PfCall& c : calls) {
        if (c.norm) continue;
        const bool large = c.wire && c.T >= kP2PPrefillMinTokens;
        if (!large || large_mode == 0 || large_mode == 1 || large_mode == 5) ++n;
    }
    return n;
}

struct M5Step {
    int mode;  // 0 | 1 | 2 | 3 | 4 | 5
    int opt;   // MAGNETO_Q4_P2P_BULK_OPT override of the step (only modes 3 / 4 read it)
};

std::vector<std::vector<M5Step>> mode5_mix_sequences() {
    return {
        {{5, 0}, {3, 0}, {0, 0}, {5, 0}, {5, 0}, {3, 1}, {0, 0}, {5, 1}},
        {{3, 1}, {5, 0}, {4, 0}, {5, 0}, {2, 0}, {5, 1}, {1, 0}, {0, 0}, {5, 0}, {3, 0}},
    };
}

// One cross-mode sequence of large calls of ONE input on one state (pair), back-to-back (per-call or rank-major enqueue): every
// mode-0 / 1 / 2 output == `ref0` (the BF16-wire result), every mode-3 / 4 / 5 output == `ref3` (the mode-3 result) on every rank; the
// main-channel seq words advanced by the number of mode-0 / 1 / 5 calls (on EVERY block), the bulk counter by the number of mode-2 / 3
// calls, the pipe counter by the number of mode-4 calls, the arrival counter is 0, the error word is 0 (so mode 5 <-> 3 <-> 0 keeps
// both channels' epochs / parities in lockstep).
bool run_mode5_mix(const std::vector<RankCtx>& rk, const NormInputs& in, uint32_t T, bool rnd, const std::vector<uint16_t>& ref0,
                   const std::vector<uint16_t>& ref3, const std::vector<M5Step>& steps, bool rank_major, const std::string& tag) {
    const size_t          nr = rk.size();
    std::vector<RankNorm> bufs(steps.size() * nr);
    for (size_t i = 0; i < steps.size(); ++i) {
        for (size_t r = 0; r < nr; ++r) alloc_rank_pf(*rk[r].d, *rk[r].st, in, T, int(r), false, &bufs[i * nr + r]);
    }
    std::vector<std::vector<uint64_t>> main0(nr);
    std::vector<uint64_t>              bulk0(nr), pipe0(nr);
    for (size_t r = 0; r < nr; ++r) {
        main0[r] = main_seq_of(rk[r]);
        bulk0[r] = bulk_seq_of(rk[r]);
        pipe0[r] = pipe_seq_of(rk[r]);
    }
    uint64_t want_main = 0u, want_bulk = 0u, want_pipe = 0u;
    for (const M5Step& bs : steps) {
        if (bs.mode == 4) ++want_pipe;
        else if (bs.mode == 2 || bs.mode == 3) ++want_bulk;
        else ++want_main;  // modes 0 / 1 / 5
    }
    const auto enqueue = [&](size_t i, size_t r) {
        p2p_set_prefill_mode_override_for_test(steps[i].mode);
        p2p_set_bulk_opt_override_for_test(steps[i].opt);
        CHECK(p2p_hc_write_prefill_mode(*rk[r].s, T, true, false) == steps[i].mode);
        CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, bufs[i * nr + r], T, rnd, true));
    };
    if (rank_major) {
        for (size_t r = 0; r < nr; ++r) {
            for (size_t i = 0; i < steps.size(); ++i) enqueue(i, r);
        }
    } else {
        for (size_t i = 0; i < steps.size(); ++i) {
            for (size_t r = 0; r < nr; ++r) enqueue(i, r);
        }
    }
    p2p_set_prefill_mode_override_for_test(-1);
    p2p_set_bulk_opt_override_for_test(-1);
    sync_group(rk);
    const int ge = group_errors(rk);
    CHECK(ge == 0);
    if (ge != 0) return false;
    bool all = true;
    for (size_t r = 0; r < nr; ++r) {
        const bool cnt = main_seq_advanced(main0[r], main_seq_of(rk[r]), want_main) && bulk_seq_of(rk[r]) == bulk0[r] + want_bulk &&
                         pipe_seq_of(rk[r]) == pipe0[r] + want_pipe && bulk_arrive_of(rk[r]) == 0u;
        if (!cnt) {
            std::fprintf(stderr, "  [FAIL] %s mode-5 mix%s rank %zu: main seq / bulk / pipe / arrival counters off (want main +%llu, bulk +%llu, pipe +%llu)\n",
                         tag.c_str(), rank_major ? " (rank-major)" : "", r, static_cast<unsigned long long>(want_main),
                         static_cast<unsigned long long>(want_bulk), static_cast<unsigned long long>(want_pipe));
        }
        CHECK(cnt);
        all = all && cnt;
    }
    for (size_t i = 0; i < steps.size(); ++i) {
        const std::vector<uint16_t>& want = (steps[i].mode <= 2) ? ref0 : ref3;
        for (size_t r = 0; r < nr; ++r) {
            const bool c = same_bits(dl_vec<uint16_t>(*rk[r].st, bufs[i * nr + r].h, want.size()), want);
            if (!c) {
                std::fprintf(stderr, "  [FAIL] %s mode-5 mix%s step %zu (mode %d, opt %d) rank %zu != its mode reference\n", tag.c_str(),
                             rank_major ? " (rank-major)" : "", i, steps[i].mode, steps[i].opt, r);
            }
            all = all && c;
        }
    }
    CHECK(all);
    return all;
}

// Both mix sequences, per-call and rank-major, for one input (references: mode 0 = BF16 wire, and mode 3 = INT8 wire).
bool run_mode5_mixes(const std::vector<RankCtx>& rk, const NormInputs& in, uint32_t T, bool rnd, const std::string& tag) {
    std::vector<std::vector<uint16_t>> r0, r3;
    if (!run_one_large(rk, in, T, rnd, 0, 0, &r0)) return false;
    if (!run_one_large(rk, in, T, rnd, 3, 0, &r3)) return false;
    bool ok = true;
    for (size_t r = 1; r < rk.size(); ++r) ok = ok && same_bits(r0[r], r0[0]) && same_bits(r3[r], r3[0]);
    CHECK(ok);
    if (!ok) return false;
    for (const std::vector<M5Step>& seq : mode5_mix_sequences()) {
        for (const bool rank_major : {false, true}) {
            if (!run_mode5_mix(rk, in, T, rnd, r0[0], r3[0], seq, rank_major, tag)) return false;
        }
    }
    return true;
}

// Per T x round on one state pair: the interleaved call list (large, small, large, 1wg, back-to-back large, main-channel F32, large)
// under {mode 3} (reference) and {mode 5, per-call enqueue} / {mode 5, rank-major enqueue}: EVERY output (large AND small / 1wg, h AND
// hn, both ranks) bitwise equal to the mode-3 reference, rel_l2 < 5e-3 vs the exact-F32 host h', zero non-finite, the main-channel
// seq words advanced on every block by exactly the number of main-channel calls (the mode-5 calls took the main channel, not the
// bulk one: bulk / pipe counters unchanged); then the cross-mode mixes.
void run_mode5_suite(const std::vector<RankCtx>& rk, const std::vector<uint32_t>& Ts, uint32_t seed, const char* label) {
    const std::vector<DeviceBuffer> nw = upload_norm_w(rk, seed + 90u);
    const PfConfig                  m3{3, 0, false};
    const PfConfig                  cfgs[] = {{5, 0, false}, {5, 0, true}};
    for (const uint32_t T : Ts) {
        std::vector<NormInputs> ins;
        ins.push_back(make_mixed_inputs(T, seed + 1u));          // 0: large A
        ins.push_back(make_mixed_inputs(T, seed + 11u));         // 1: large B
        ins.push_back(make_norm_inputs(3u, seed + 21u, false));  // 2
        ins.push_back(make_norm_inputs(7u, seed + 31u, false));  // 3
        ins.push_back(make_norm_inputs(16u, seed + 41u, false)); // 4
        seed += 100u;
        std::vector<uint16_t> hex[2][2];  // exact-F32 host h' per (large input, round), computed on first use
        const auto exact = [&](size_t inp, bool rnd) -> const std::vector<uint16_t>& {
            std::vector<uint16_t>& v = hex[inp][rnd ? 1 : 0];
            if (v.empty()) v = ref_hc_write(ins[inp], T, rnd, false);
            return v;
        };
        for (const bool rnd : {false, true}) {
            const std::vector<PfCall> calls = {
                {false, T, rnd, true, 0, 0},       // large
                {false, 3u, rnd, true, 0, 2},      // small main channel
                {false, T, !rnd, true, 0, 1},      // large
                {true, 7u, rnd, true, 1, 3},       // 1wg
                {false, T, rnd, true, 0, 0},       // large
                {false, T, rnd, true, 0, 1},       // large, back to back with the previous one
                {false, 16u, rnd, false, 0, 4},    // main-channel F32
                {false, T, rnd, true, 0, 0},       // large
            };
            const std::string  tag = std::string(label) + " T=" + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<PfOut> ref;
            bool               ok = run_pf_config(rk, ins, calls, nw, m3, &ref);
            CHECK(ok);
            if (!ok) return;
            for (const PfConfig& cfg : cfgs) {
                std::vector<std::vector<uint64_t>> main0(rk.size());
                std::vector<uint64_t>              bulk0(rk.size()), pipe0(rk.size());
                for (size_t r = 0; r < rk.size(); ++r) {
                    main0[r] = main_seq_of(rk[r]);
                    bulk0[r] = bulk_seq_of(rk[r]);
                    pipe0[r] = pipe_seq_of(rk[r]);
                }
                std::vector<PfOut> cur;
                ok = run_pf_config(rk, ins, calls, nw, cfg, &cur);  // CHECKs the resolved mode (5) of every large call + the error word
                CHECK(ok);
                if (!ok) return;
                for (size_t r = 0; r < rk.size(); ++r) {
                    const bool cnt = main_seq_advanced(main0[r], main_seq_of(rk[r]), count_main_calls(calls, 5)) &&
                                     bulk_seq_of(rk[r]) == bulk0[r] && pipe_seq_of(rk[r]) == pipe0[r] && bulk_arrive_of(rk[r]) == 0u;
                    if (!cnt) {
                        std::fprintf(stderr, "  [FAIL] %s mode 5%s rank %zu: main seq did not advance by the %zu main-channel calls (or bulk / pipe moved)\n",
                                     tag.c_str(), cfg.rank_major ? " (rank-major)" : "", r, count_main_calls(calls, 5));
                    }
                    CHECK(cnt);
                }
                bool all = true;
                for (size_t i = 0; i < calls.size(); ++i) {
                    const PfCall& c = calls[i];
                    bool same = same_bits(cur[i].h[0], ref[i].h[0]) && same_bits(cur[i].h[1], ref[i].h[0]);
                    if (c.norm) same = same && same_bits(cur[i].hn[0], ref[i].hn[0]) && same_bits(cur[i].hn[1], ref[i].hn[0]);
                    if (!same) {
                        std::fprintf(stderr, "  [FAIL] %s mode 5%s call %zu (T=%u%s): != mode 3\n", tag.c_str(),
                                     cfg.rank_major ? " (rank-major)" : "", i, c.T, c.norm ? " norm" : "");
                    }
                    all = all && same;
                    if (!c.norm && c.wire && c.T >= kP2PPrefillMinTokens) {
                        const double rl  = rel_l2_bf16(cur[i].h[0], exact(c.input, c.rnd));
                        const size_t nf0 = count_nonfinite_bf16(cur[i].h[0]), nf1 = count_nonfinite_bf16(cur[i].h[1]);
                        if (!(rl < 5e-3 && nf0 == 0u && nf1 == 0u)) {
                            std::fprintf(stderr, "  [FAIL] %s mode 5 call %zu: rel_l2 vs F32 = %.3e, nonfinite = %zu / %zu\n",
                                         tag.c_str(), i, rl, nf0, nf1);
                        }
                        CHECK(rl < 5e-3);
                        CHECK(nf0 == 0u && nf1 == 0u);
                    }
                }
                CHECK(all);
            }
            if (!run_mode5_mixes(rk, ins[0], T, rnd, tag)) return;
        }
    }
    std::printf("  %s: PREFILL_MODE 5 (direct BAR1 INT8 posted writes, main channel) == mode 3 BITEXACT (large + small + 1wg calls, h AND hn, "
                "both ranks, per-call and rank-major enqueue, back-to-back calls), main seq advanced on every block per main-channel call "
                "(bulk / pipe counters untouched), rel_l2 < 5e-3 vs F32, nonfinite == 0; 5 <-> 3 <-> 0 (<-> 1 / 2 / 4) mixes == their "
                "mode references\n", label);
}

// Non-2048 / non-hc4 template branches of the mode-5 kernel (hidden % 64 == 0 keeps mode 5): three back-to-back calls per shape,
// per-call and rank-major, all outputs == the mode-3 result (rank0 == rank1), main seq +3 per run, bulk / pipe counters untouched.
void run_mode5_gen_suite(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    std::vector<GenCase> cases = {
        {256u, 2048u, 4u}, {257u, 2048u, 4u}, {1024u, 2048u, 4u}, {256u, 64u, 4u},  {300u, 192u, 4u},
        {257u, 2112u, 4u}, {256u, 1024u, 3u}, {300u, 2048u, 2u},  {256u, 128u, 1u},
    };
    const size_t nr      = rk.size();
    size_t       n_cases = 0;
    for (const GenCase& c : cases) {
        for (const bool rnd : {false, true}) {
            const GenInputs                    g = make_gen_inputs(c, seed);
            seed += 7u;
            std::vector<std::vector<uint16_t>> ref;
            if (!run_gen(rk, c, g, rnd, 3, 0, false, &ref)) return;
            bool ok = (count_nonfinite_bf16(ref[0]) == 0u);
            for (const std::vector<uint16_t>& o : ref) ok = ok && same_bits(o, ref[0]);  // 3 calls x ranks all identical
            for (const bool rank_major : {false, true}) {
                std::vector<std::vector<uint64_t>> main0(nr);
                std::vector<uint64_t>              bulk0(nr), pipe0(nr);
                for (size_t r = 0; r < nr; ++r) {
                    main0[r] = main_seq_of(rk[r]);
                    bulk0[r] = bulk_seq_of(rk[r]);
                    pipe0[r] = pipe_seq_of(rk[r]);
                }
                std::vector<std::vector<uint16_t>> cur;
                if (!run_gen(rk, c, g, rnd, 5, 0, rank_major, &cur)) return;
                for (const std::vector<uint16_t>& o : cur) ok = ok && same_bits(o, ref[0]);
                for (size_t r = 0; r < nr; ++r) {
                    ok = ok && main_seq_advanced(main0[r], main_seq_of(rk[r]), 3u) && bulk_seq_of(rk[r]) == bulk0[r] &&
                         pipe_seq_of(rk[r]) == pipe0[r];
                }
            }
            if (!ok) {
                std::fprintf(stderr, "  [FAIL] %s mode 5 shapes T=%u hidden=%u hc=%u %s: != mode 3 (or non-finite / counters off)\n", label,
                             c.T, c.hidden, c.hc, rnd ? "round" : "exact");
            }
            CHECK(ok);
            ++n_cases;
        }
    }
    std::printf("  %s: mode 5 == mode 3 BITEXACT on %zu (T, hidden, hc, round) shape cases (hidden 64..2112, hc 1..4; 3 back-to-back calls, "
                "per-call and rank-major, rank0 == rank1), main seq +3 per run\n", label, n_cases);
}

// hidden % 64 != 0 (hidden % 8 == 0): a mode-5 request demotes to mode 2 (BF16 bulk channel) AT LAUNCH, invisible to the resolver:
// BITWISE equal to a plain mode-2 run, the BULK channel advances (+1 per call), the main seq words do NOT, pipe counter untouched.
void run_mode5_demote_suite(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    const size_t  nr      = rk.size();
    const GenCase cases[] = {{256u, 96u, 4u}, {257u, 2080u, 4u}};
    for (const GenCase& c : cases) {
        const GenInputs                    g = make_gen_inputs(c, seed);
        seed += 5u;
        std::vector<std::vector<uint16_t>> ref2, cur5;
        if (!run_gen(rk, c, g, true, 2, 0, false, &ref2)) return;
        std::vector<std::vector<uint64_t>> main0(nr);
        std::vector<uint64_t>              bulk0(nr), pipe0(nr);
        for (size_t r = 0; r < nr; ++r) {
            main0[r] = main_seq_of(rk[r]);
            bulk0[r] = bulk_seq_of(rk[r]);
            pipe0[r] = pipe_seq_of(rk[r]);
        }
        if (!run_gen(rk, c, g, true, 5, 0, false, &cur5)) return;
        bool ok = true;
        for (const std::vector<uint16_t>& o : ref2) ok = ok && same_bits(o, ref2[0]);
        for (const std::vector<uint16_t>& o : cur5) ok = ok && same_bits(o, ref2[0]);
        for (size_t r = 0; r < nr; ++r) {
            ok = ok && main_seq_advanced(main0[r], main_seq_of(rk[r]), 0u) && bulk_seq_of(rk[r]) == bulk0[r] + 3u &&
                 pipe_seq_of(rk[r]) == pipe0[r] && bulk_arrive_of(rk[r]) == 0u;
        }
        if (!ok) std::fprintf(stderr, "  [FAIL] %s hidden=%u (not a multiple of 64): mode 5 request != mode 2 / counters off\n", label, c.hidden);
        CHECK(ok);
    }
    std::printf("  %s: hidden not a multiple of 64 (96, 2080): mode-5 request demotes to mode 2 at launch, BITEXACT == mode 2, bulk counter +1 "
                "per call, main seq / pipe counter unchanged\n", label);
}

// FRESH state pair (bulk + main regions still zero), mode 5 at T = 300 with a NaN (token 5, element 100) and an Inf (token 9, element
// 0): exactly the two 64-element groups holding them (x 4 streams) are non-finite in h' on both ranks, bitwise == mode 3 on the same
// input (run right after on the same pair). The wire: the first main-channel epoch is 1 -> parity 1, so rank r's recv[1] holds the
// peer's blob == the peer's `local_send` (ne + ne / 32 bytes only, the rest of the slot, parity 0 and the BULK region stay 0).
void test_mode5_wire_and_nonfinite(HipDevice& d0, HipDevice& d1) {
    constexpr uint32_t T = 300u;
    P2PAllReduceState  u0, u1;
    p2p_set_prefill_mode_override_for_test(5);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &u0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 4ULL << 20, 7u, &u1));
    CHECK_OK(p2p_allreduce_connect(u0, u1));
    u0.spin_limit = kTestSpinLimit;
    u1.spin_limit = kTestSpinLimit;
    if (!u0.connected() || !u1.connected()) {
        p2p_set_prefill_mode_override_for_test(-1);
        ++g_failures;
        return;
    }
    CHECK(u0.bulk_connected && p2p_hc_write_prefill_mode(u0, T, true, false) == 5);
    const std::vector<RankCtx> grp{{&d0, &d0.compute_stream(), &u0}, {&d1, &d1.compute_stream(), &u1}};
    NormInputs                 in = make_mixed_inputs(T, 33000u);
    in.x0[5u * kH + 100u]         = std::numeric_limits<float>::quiet_NaN();
    in.x1[9u * kH]                = std::numeric_limits<float>::infinity();
    RankNorm b5[2], b3[2];
    for (int r = 0; r < 2; ++r) {
        alloc_rank_pf(*grp[size_t(r)].d, *grp[size_t(r)].st, in, T, r, false, &b5[size_t(r)]);
        alloc_rank_pf(*grp[size_t(r)].d, *grp[size_t(r)].st, in, T, r, false, &b3[size_t(r)]);
    }
    for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*grp[r].st, *grp[r].s, b5[r], T, true, true));
    sync_group(grp);
    int ge = group_errors(grp);
    CHECK(ge == 0);
    if (ge != 0) {
        p2p_set_prefill_mode_override_for_test(-1);
        return;
    }
    // wire contents (before the mode-3 call below overwrites local_send)
    {
        const uint64_t ne       = uint64_t(T) * kH;
        const uint64_t wire_i8  = ne + ne / 32u;
        const uint64_t bulk_off = 2u * u0.slot_bytes + kP2P1wgRecvBytes;
        std::vector<uint8_t> send0(static_cast<size_t>(wire_i8));
        std::vector<uint8_t> got1(static_cast<size_t>(wire_i8));
        std::vector<uint8_t> send1(static_cast<size_t>(wire_i8));
        std::vector<uint8_t> got0(static_cast<size_t>(wire_i8));
        CHECK_OK(grp[0].st->download_sync(u0.local_send.view(0, wire_i8), send0.data(), wire_i8));
        CHECK_OK(grp[1].st->download_sync(u1.local_send.view(0, wire_i8), send1.data(), wire_i8));
        CHECK_OK(grp[1].st->download_sync(u1.recv.view(u1.slot_bytes, wire_i8), got1.data(), wire_i8));  // rank 0's blob in rank 1's recv[1]
        CHECK_OK(grp[0].st->download_sync(u0.recv.view(u0.slot_bytes, wire_i8), got0.data(), wire_i8));  // rank 1's blob in rank 0's recv[1]
        CHECK(send0 == got1);
        CHECK(send1 == got0);
        bool nz = false;
        for (const uint8_t v : send0) nz = nz || (v != 0u);
        CHECK(nz);  // the INT8 payload really was written
        std::vector<uint8_t> tail(size_t(ne * 2u - wire_i8)), par0(256u), bulk(4096u);
        CHECK_OK(grp[0].st->download_sync(u0.recv.view(u0.slot_bytes + wire_i8, tail.size()), tail.data(), tail.size()));
        CHECK_OK(grp[0].st->download_sync(u0.recv.view(0, par0.size()), par0.data(), par0.size()));
        CHECK_OK(grp[0].st->download_sync(u0.recv.view(bulk_off, bulk.size()), bulk.data(), bulk.size()));
        bool tail_zero = true, par0_zero = true, bulk_zero = true;
        for (const uint8_t v : tail) tail_zero = tail_zero && (v == 0u);
        for (const uint8_t v : par0) par0_zero = par0_zero && (v == 0u);
        for (const uint8_t v : bulk) bulk_zero = bulk_zero && (v == 0u);
        CHECK(tail_zero);  // nothing beyond ne + ne / 32 bytes (a BF16 payload would have been 2 * ne)
        CHECK(par0_zero);  // epoch 1 -> parity 1 only
        CHECK(bulk_zero);  // the bulk channel is never touched by mode 5
        CHECK(main_seq_advanced(std::vector<uint64_t>(u0.num_blocks, 0u), main_seq_of(grp[0]), 1u));
        CHECK(bulk_seq_of(grp[0]) == 0u && bulk_seq_of(grp[1]) == 0u);
        std::printf("  dual-GPU nb=7: mode 5 wire = %llu B in the main-channel slot (BF16 would be %llu B), peer's recv[1] == own local_send, "
                    "bulk region untouched\n", static_cast<unsigned long long>(wire_i8), static_cast<unsigned long long>(ne * 2u));
    }
    // the same input through mode 3 on the same pair (the main epoch is now 1, the bulk counter 0)
    p2p_set_prefill_mode_override_for_test(3);
    CHECK(p2p_hc_write_prefill_mode(u0, T, true, false) == 3);
    for (size_t r = 0; r < 2u; ++r) CHECK_OK(launch_hcw(*grp[r].st, *grp[r].s, b3[r], T, true, true));
    p2p_set_prefill_mode_override_for_test(-1);
    sync_group(grp);
    ge = group_errors(grp);
    CHECK(ge == 0);
    if (ge != 0) return;
    const std::vector<uint16_t> h5_0 = dl_vec<uint16_t>(*grp[0].st, b5[0].h, size_t(T) * kHc * kH);
    const std::vector<uint16_t> h5_1 = dl_vec<uint16_t>(*grp[1].st, b5[1].h, size_t(T) * kHc * kH);
    const std::vector<uint16_t> h3_0 = dl_vec<uint16_t>(*grp[0].st, b3[0].h, size_t(T) * kHc * kH);
    const std::vector<uint16_t> h3_1 = dl_vec<uint16_t>(*grp[1].st, b3[1].h, size_t(T) * kHc * kH);
    CHECK(same_bits(h5_0, h5_1));
    CHECK(same_bits(h3_0, h3_1));
    const bool eq3 = same_bits(h5_0, h3_0);
    if (!eq3) std::fprintf(stderr, "  [FAIL] mode 5 NaN / Inf run != mode 3 on the same input\n");
    CHECK(eq3);
    size_t wrong = 0, nonfinite = 0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t st = 0; st < kHc; ++st) {
            for (size_t c = 0; c < kH; ++c) {
                const uint16_t hv   = h5_0[(t * kHc + st) * kH + c];
                const bool     nf   = (hv & 0x7F80u) == 0x7F80u;
                const bool     want = (t == 5u && c >= 64u && c < 128u) || (t == 9u && c < 64u);
                nonfinite += nf ? 1u : 0u;
                wrong += (nf != want) ? 1u : 0u;
            }
        }
    }
    if (wrong != 0u) std::fprintf(stderr, "  [FAIL] mode 5 non-finite propagation: %zu misplaced (non-finite total %zu, want 512)\n", wrong, nonfinite);
    CHECK(wrong == 0u && nonfinite == 512u);
    std::printf("  dual-GPU nb=7: mode 5 NaN / Inf confined to their 64-element group (512 elements), == mode 3 bitwise, rank0 == rank1\n");
    CHECK_OK(d0.set_current());
}

// FRESH state pair, ONLY rank 0 launches a mode-5 call: every block posts its flag + advances seq[b], then its wait hits the (small)
// spin limit and sets the error word; the reduce is skipped (h untouched), the bulk counter stays 0. The pair is not reused.
void test_mode5_spin_timeout(HipDevice& d0, HipDevice& d1) {
    constexpr uint32_t T = 256u;
    P2PAllReduceState  u0, u1;
    p2p_set_prefill_mode_override_for_test(5);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4ULL << 20, 7u, &u0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 4ULL << 20, 7u, &u1));
    CHECK_OK(p2p_allreduce_connect(u0, u1));
    u0.spin_limit = 1ULL << 14;
    u1.spin_limit = kTestSpinLimit;
    if (!u0.connected() || !u1.connected() || !u0.bulk_connected) {
        p2p_set_prefill_mode_override_for_test(-1);
        ++g_failures;
        return;
    }
    const NormInputs in = make_mixed_inputs(T, 38000u);
    RankNorm         b;
    alloc_rank_pf(d0, d0.compute_stream(), in, T, 0, false, &b);
    CHECK(p2p_hc_write_prefill_mode(u0, T, true, false) == 5);
    CHECK_OK(launch_hcw(d0.compute_stream(), u0, b, T, true, true));
    p2p_set_prefill_mode_override_for_test(-1);
    CHECK_OK(d0.compute_stream().synchronize());  // must return (bounded by the spin limit), not hang
    CHECK_OK(d1.compute_stream().synchronize());
    uint32_t e = 0u;
    CHECK_OK(p2p_allreduce_read_error(d0.compute_stream(), u0, &e));
    CHECK((e & kP2PErrSpinTimeout) != 0u);
    const RankCtx c0{&d0, &d0.compute_stream(), &u0};
    CHECK(main_seq_advanced(std::vector<uint64_t>(u0.num_blocks, 0u), main_seq_of(c0), 1u));
    CHECK(bulk_seq_of(c0) == 0u);
    CHECK(same_bits(dl_vec<uint16_t>(d0.compute_stream(), b.h, size_t(T) * kHc * kH),
                    std::vector<uint16_t>(in.h.begin(), in.h.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kHc * kH))));
    std::printf("  dual-GPU nb=7: lone rank-0 mode-5 call timed out cleanly (error word 0x%x), every seq[b] == 1, h untouched\n", e);
    CHECK_OK(d0.set_current());
}

// Single-GPU loopback state (peer == self) created under mode 5: mode 5 == mode 3 bitwise (T = 256 / 257 / 1024), the cross-mode
// mixes, the shape sweep and the hidden % 64 demotion.
void test_mode5_loopback(HipDevice& d0) {
    std::printf("[p2p] [p16-w9] mode 5 (direct BAR1 INT8 posted writes) single-GPU loopback\n");
    if (std::getenv("MAGNETO_Q4_P2P_PREFILL_MODE") == nullptr) CHECK(p2p_prefill_mode() == 3);  // the default stays mode 3
    P2PAllReduceState s;
    p2p_set_prefill_mode_override_for_test(5);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4096ULL * 2048ULL * 2ULL, 7u, &s));
    CHECK_OK(p2p_allreduce_connect_loopback(s));
    p2p_set_prefill_mode_override_for_test(-1);
    s.spin_limit = kTestSpinLimit;
    CHECK(s.connected() && s.bulk_connected && s.pipe_connected);
    if (!s.connected() || !s.bulk_connected || !s.pipe_connected) return;
    HipStream&                 st = d0.compute_stream();
    const std::vector<RankCtx> grp{{&d0, &st, &s}};
    uint32_t                   seed = 39000u;
    size_t                     n_ok = 0, n_all = 0;
    for (const uint32_t T : {256u, 257u, 1024u}) {
        const NormInputs in = make_mixed_inputs(T, seed);
        seed += 10u;
        for (const bool rnd : {false, true}) {
            const std::string tag = std::string("loopback mode 5 T=") + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<std::vector<uint16_t>> h3, h5;
            if (!run_one_large(grp, in, T, rnd, 3, 0, &h3) || !run_one_large(grp, in, T, rnd, 5, 0, &h5)) return;
            const bool eq = same_bits(h3[0], h5[0]);
            if (!eq) std::fprintf(stderr, "  [FAIL] %s: loopback mode 5 != mode 3\n", tag.c_str());
            CHECK(eq);
            n_ok += eq ? 1u : 0u;
            ++n_all;
            if (!run_mode5_mixes(grp, in, T, rnd, tag)) return;
        }
    }
    run_mode5_gen_suite(grp, seed, "loopback");
    run_mode5_demote_suite(grp, seed + 5000u, "loopback");
    CHECK_OK(st.synchronize());
    if (s.copy_stream != nullptr) CHECK_OK(s.copy_stream->synchronize());  // nothing in flight before the state is destroyed
    std::printf("  loopback nb=7: mode 5 == mode 3 BITEXACT (T = 256 / 257 / 1024 x round / exact: %zu / %zu), cross-mode 5 / 3 / 0 / 1 / 2 / 4 "
                "sequences, extra shapes, hidden %% 64 demotion\n", n_ok, n_all);
    CHECK_OK(d0.set_current());
}

// Single-GPU loopback state (peer == self) created under mode 3: BULK_OPT 1 vs 0 bitwise (every shape), the cross-mode sequences.
void test_bulk_opt_loopback(HipDevice& d0) {
    std::printf("[p2p] [p16-w8] mode 3 BULK_OPT single-GPU loopback\n");
    test_bulk_opt_knob();
    if (std::getenv("MAGNETO_Q4_P2P_PREFILL_MODE") == nullptr) CHECK(p2p_prefill_mode() == 3);  // [P16-W8] new default
    P2PAllReduceState s;
    p2p_set_prefill_mode_override_for_test(3);
    CHECK_OK(p2p_allreduce_create(d0, 0, 4096ULL * 2048ULL * 2ULL, 7u, &s));
    CHECK_OK(p2p_allreduce_connect_loopback(s));
    p2p_set_prefill_mode_override_for_test(-1);
    s.spin_limit = kTestSpinLimit;
    CHECK(s.connected() && s.bulk_connected && s.pipe_connected);
    if (!s.connected() || !s.bulk_connected || !s.pipe_connected) return;
    HipStream&                 st = d0.compute_stream();
    const std::vector<RankCtx> grp{{&d0, &st, &s}};
    uint32_t                   seed = 36000u;
    for (const uint32_t T : {256u, 257u, 1024u, 4096u}) {
        const NormInputs in = make_mixed_inputs(T, seed);
        seed += 10u;
        for (const bool rnd : {false, true}) {
            if (T > 1024u && !rnd) continue;
            const std::string tag = std::string("loopback T=") + std::to_string(T) + (rnd ? " round" : " exact");
            std::vector<std::vector<uint16_t>> h0, h1;
            if (!run_one_large(grp, in, T, rnd, 3, 0, &h0) || !run_one_large(grp, in, T, rnd, 3, 1, &h1)) return;
            const bool eq = same_bits(h0[0], h1[0]);
            if (!eq) std::fprintf(stderr, "  [FAIL] %s: loopback BULK_OPT=1 != BULK_OPT=0\n", tag.c_str());
            CHECK(eq);
            if (!run_bulk_mixes(grp, in, T, rnd, tag)) return;
        }
    }
    run_bulk_gen_suite(grp, seed, "loopback");
    run_bulk_demote_suite(grp, seed + 5000u, "loopback");
    CHECK_OK(st.synchronize());
    if (s.copy_stream != nullptr) CHECK_OK(s.copy_stream->synchronize());  // nothing in flight before the state is destroyed
    std::printf("  loopback: BULK_OPT 1 == 0 BITEXACT (T = 256 / 257 / 1024 / 4096), cross-mode 2 / 3 / 4 sequences, extra shapes\n");
    CHECK_OK(d0.set_current());
}

void test_prefill_modes_dual_gpu(HipDevice& d0, HipDevice& d1) {
    std::printf("[p2p] [p16-w4/w5/w6] dual-GPU prefill hc_write modes (0 legacy / 1 chunked / 2 copy-engine / 3 INT8 wire / 4 pipelined INT8 wire) + 1wg prefetch\n");
    // [P16-W5] defaults (only meaningful when the knobs are not set in the environment; the test overrides are still -1 here).
    // [P16-W8] the default prefill mode is 3 (modes 4 / 5 = opt-in); [P16-W9] MAGNETO_Q4_P2P_BULK_OPT defaults OFF.
    if (std::getenv("MAGNETO_Q4_P2P_PREFILL_MODE") == nullptr) CHECK(p2p_prefill_mode() == 3);
    test_bulk_opt_knob();
    for (const int ov : {0, 1, 2, 3, 4, 5, 6, 99}) {  // [P16-W6 / W9] override clamp: >= 5 -> 5
        p2p_set_prefill_mode_override_for_test(ov);
        CHECK(p2p_prefill_mode() == (ov > 5 ? 5 : ov));
    }
    p2p_set_prefill_mode_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_P2P_1WG_PREFETCH") == nullptr) CHECK(!p2p_1wg_prefetch());
    p2p_set_1wg_prefetch_override_for_test(1);
    CHECK(p2p_1wg_prefetch());  // "1" stays an opt-in
    p2p_set_1wg_prefetch_override_for_test(0);
    CHECK(!p2p_1wg_prefetch());
    p2p_set_1wg_prefetch_override_for_test(-1);
    // [P16-W7] MAGNETO_Q4_P2P_PIPE_CHUNKS defaults + override plumbing (the env default is only asserted when the env is unset).
    if (std::getenv("MAGNETO_Q4_P2P_PIPE_CHUNKS") == nullptr) CHECK(p2p_pipe_chunks() == 2u);
    p2p_set_pipe_chunks_override_for_test(4);
    CHECK(p2p_pipe_chunks() == 4u);
    p2p_set_pipe_chunks_override_for_test(3);
    CHECK(p2p_pipe_chunks() == 2u);
    p2p_set_pipe_chunks_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_P2P_PIPE_CHUNKS") == nullptr) CHECK(p2p_pipe_chunks() == 2u);
    struct Shape {
        uint32_t           nb;
        uint64_t           slot;
        std::vector<uint32_t> Ts;     // modes 0 / 1 / 2 / 3 suites
        std::vector<uint32_t> Ts4;    // [P16-W6] mode-4 suite under C = 2 (includes T % 4 != 0 chunk partitions)
        std::vector<uint32_t> Ts4c4;  // [P16-W7] reduced mode-4 suite under C = 4 (bounds the runtime)
        std::vector<uint32_t> grow;   // [P16-W7] growing-T list (ascending) with the chunk count switching per call
        std::vector<uint32_t> Ts5;    // [P16-W9] mode-5 suite (== mode 3, cross-mode mixes)
        const char*        label;
    };
    // nb = 64 / 16 MiB slot = qwen4's `ar_large_` shape (even slices); nb = 7 / 4 MiB slot gives UNEVEN slices and chunks
    // (T * 256 vectors / 7 is never integral), odd T = 777.
    const Shape shapes[] = {
        {64u, 4096ULL * 2048ULL * 2ULL, {256u, 1024u, 4096u}, {256u, 257u, 1024u, 4096u}, {257u, 4096u},
         {256u, 257u, 1024u, 4096u}, {256u, 512u, 1024u}, "dual-GPU nb=64"},
        {7u, 4ULL << 20, {300u, 777u}, {300u, 777u}, {777u}, {256u, 257u, 777u}, {300u, 777u}, "dual-GPU nb=7"},
    };
    uint32_t seed = 17000u;
    for (const Shape& sh : shapes) {
        P2PAllReduceState u0, u1;
        p2p_set_prefill_mode_override_for_test(2);  // the bulk buffers are allocated only when mode 2 is requested at create
        CHECK_OK(p2p_allreduce_create(d0, 0, sh.slot, sh.nb, &u0));
        CHECK_OK(p2p_allreduce_create(d1, 1, sh.slot, sh.nb, &u1));
        CHECK_OK(p2p_allreduce_connect(u0, u1));
        p2p_set_prefill_mode_override_for_test(-1);
        u0.spin_limit = kTestSpinLimit;
        u1.spin_limit = kTestSpinLimit;
        if (!u0.connected() || !u1.connected()) {
            ++g_failures;
            return;
        }
        CHECK(u0.bulk_connected && u1.bulk_connected);
        CHECK(u0.local_send.size() >= u0.slot_bytes && u0.recv.size() >= 3u * u0.slot_bytes + kP2P1wgRecvBytes);

        // Resolution table (a silent fallback must not let the parity runs below pass vacuously).
        CHECK(u0.pipe_connected && u1.pipe_connected && u0.pipe_capable() && u1.pipe_capable());
        // [P16-W7] each bulk state owns a private non-blocking copy stream, distinct from the devices' shared transfer streams.
        CHECK(u0.own_copy_stream != nullptr && u1.own_copy_stream != nullptr);
        CHECK(u0.copy_stream == u0.own_copy_stream.get() && u1.copy_stream == u1.own_copy_stream.get());
        CHECK(u0.copy_stream != &d0.transfer_stream() && u1.copy_stream != &d1.transfer_stream());
        CHECK(u0.copy_stream != u1.copy_stream);
        CHECK(u0.copy_stream == nullptr || u0.copy_stream->device_id() == u0.device_id);
        CHECK(u1.copy_stream == nullptr || u1.copy_stream->device_id() == u1.device_id);
        for (const int m : {0, 1, 2, 3, 4, 5}) {  // [P16-W9] mode 5 resolves like modes 2 / 3 / 4 on a bulk-capable state
            p2p_set_prefill_mode_override_for_test(m);
            CHECK(p2p_prefill_mode() == m);
            CHECK(p2p_hc_write_prefill_mode(u0, kP2PPrefillMinTokens, true, false) == m);
            CHECK(p2p_hc_write_prefill_mode(u1, 4096u, true, false) == m);
            CHECK(p2p_hc_write_prefill_mode(u0, kP2PPrefillMinTokens - 1u, true, false) == 0);  // below the threshold
            CHECK(p2p_hc_write_prefill_mode(u0, 4096u, false, false) == 0);                     // F32 wire
            CHECK(p2p_hc_write_prefill_mode(u0, 4096u, true, true) == 0);                       // under capture
        }
        p2p_set_prefill_mode_override_for_test(-1);

        const std::vector<RankCtx> grp{{&d0, &d0.compute_stream(), &u0}, {&d1, &d1.compute_stream(), &u1}};
        run_prefill_suite(grp, sh.Ts, seed, sh.label);
        seed += 1000u;
        run_mode3_suite(grp, sh.Ts, seed, sh.label);  // [P16-W5] INT8 wire
        seed += 1000u;
        run_bulk_opt_suite(grp, sh.Ts, seed, sh.label);  // [P16-W8] BULK_OPT 1 / 0 + cross-mode sequences
        seed += 1000u;
        run_bulk_gen_suite(grp, seed, sh.label);  // [P16-W8] non-2048 / non-hc4 shapes
        seed += 1000u;
        run_bulk_demote_suite(grp, seed, sh.label);  // [P16-W8] hidden % 64 != 0: launch-time demotion to mode 2
        seed += 1000u;
        run_mode5_suite(grp, sh.Ts5, seed, sh.label);  // [P16-W9] mode 5 == mode 3 + 5 <-> 3 <-> 0 mixes (main / bulk epochs in lockstep)
        seed += 1000u;
        run_mode5_gen_suite(grp, seed, sh.label);  // [P16-W9] non-2048 / non-hc4 template branches
        seed += 1000u;
        run_mode5_demote_suite(grp, seed, sh.label);  // [P16-W9] hidden % 64 != 0: launch-time demotion to mode 2
        seed += 1000u;
        // [P16-W6 / W7] pipelined INT8 wire == mode 3 under C = 2 (default) and C = 4 (the override stays set for the whole
        // suite, i.e. for every host-side launch of its calls; reset to -1 right after).
        p2p_set_pipe_chunks_override_for_test(2);
        run_mode4_suite(grp, sh.Ts4, seed, sh.label);
        p2p_set_pipe_chunks_override_for_test(-1);
        seed += 1000u;
        p2p_set_pipe_chunks_override_for_test(4);
        run_mode4_suite(grp, sh.Ts4c4, seed, sh.label);
        p2p_set_pipe_chunks_override_for_test(-1);
        seed += 1000u;
        run_mode4_grow(grp, sh.grow, seed, sh.label);  // C switches per call inside
        p2p_set_pipe_chunks_override_for_test(-1);
        seed += 1000u;
        if (sh.nb == 64u) {
            run_mode4_long(grp, 4096u, seed, sh.label);  // 50 back-to-back in-place calls (T = 4096, nb = 64 pair)
            seed += 1000u;
        }
        run_prefill_graph_interleave(grp, seed, sh.label);
        seed += 1000u;
    }

    // A state created while mode 2 is NOT requested carries no bulk buffers; requesting mode 2 later resolves to mode 1.
    {
        P2PAllReduceState n0, n1;
        p2p_set_prefill_mode_override_for_test(1);
        CHECK_OK(p2p_allreduce_create(d0, 0, 2ULL << 20, 16u, &n0));
        CHECK_OK(p2p_allreduce_create(d1, 1, 2ULL << 20, 16u, &n1));
        CHECK_OK(p2p_allreduce_connect(n0, n1));
        p2p_set_prefill_mode_override_for_test(2);
        CHECK(!n0.bulk_connected && !n1.bulk_connected && !n0.local_send.valid());
        CHECK(p2p_hc_write_prefill_mode(n0, 512u, true, false) == 1);
        p2p_set_prefill_mode_override_for_test(3);  // [P16-W5] mode 3 shares the bulk channel: also resolves to 1 here
        CHECK(p2p_hc_write_prefill_mode(n0, 512u, true, false) == 1);
        p2p_set_prefill_mode_override_for_test(4);  // [P16-W6] mode 4 too (no bulk buffers, no pipe events)
        CHECK(!n0.pipe_connected && !n1.pipe_connected && !n0.pipe_capable());
        CHECK(p2p_hc_write_prefill_mode(n0, 512u, true, false) == 1);
        p2p_set_prefill_mode_override_for_test(5);  // [P16-W9] mode 5 needs `local_send` (allocated with the bulk buffers): also resolves to 1
        CHECK(p2p_hc_write_prefill_mode(n0, 512u, true, false) == 1);
        CHECK(p2p_hc_write_prefill_mode(n1, 4096u, true, false) == 1);
        p2p_set_prefill_mode_override_for_test(-1);
    }
    test_mode3_wire_and_nonfinite(d0, d1);  // [P16-W5] fresh state pair
    test_mode5_wire_and_nonfinite(d0, d1);  // [P16-W9] fresh state pair: wire layout, NaN / Inf confinement, == mode 3
    for (const int pipe_chunks : {4, 2}) {  // [P16-W7] NaN / Inf confinement under both chunk counts
        p2p_set_pipe_chunks_override_for_test(pipe_chunks);
        test_mode4_nonfinite(d0, d1);       // [P16-W6] fresh state pair
        p2p_set_pipe_chunks_override_for_test(-1);
    }
    // [P16-W7] fresh state pairs, never reused (each leaves a timed-out rank behind): C = 4 (the P16-W6 case) and C = 2
    test_mode4_spin_timeout(d0, d1, 4);
    test_mode4_spin_timeout(d0, d1, 2);
    test_bulk_opt_spin_timeout(d0, d1);  // [P16-W8] fresh pair, never reused
    test_mode5_spin_timeout(d0, d1);     // [P16-W9] fresh pair, never reused
    CHECK_OK(d0.set_current());
}

// ---------------------------------------------------------------------------------------------------
// [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32 (vec8 elimination: 1wg main-channel kernel for T <= 16, BulkF32 / Vec8Chunked for T >= 64) and
// MAGNETO_Q4_P2P_1WG_OPT_P32 (prefetch-lean legacy 1wg hc_write_norm): 0-bit-diff vs strict vec8 / legacy 1wg across T, a 32-iteration
// interleaved epoch / parity stress mixing every main-channel kernel, and HipGraph capture / replay == eager.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kP32Ts[] = {1u, 2u, 4u, 8u, 16u, 64u, 128u, 256u, 512u};

// F32-wire hc_write on `rk` (loopback = 1 rank, dual = 2): (a) per T x round: strict Vec8 (override 0) vs fast (default / override 1)
// vs host h', bitwise, rank0 == rank1; (b) HipGraph capture of the fast route replayed == eager; (c) 32 back-to-back interleaved
// calls with mixed T on one state (epoch / parity stress), all enqueued before any sync, strict + fast alternating.
void run_p32_suite(const std::vector<RankCtx>& rk, uint32_t seed, const char* label) {
    const bool loopback = (rk.size() == 1u);
    bool       all_ok   = true;
    p2p_reset_vec8_fast_p32_launches_for_test();
    for (const uint32_t T : kP32Ts) {
        for (const bool rnd : {false, true}) {
            const NormInputs in = make_norm_inputs(T, seed += 3u, loopback);
            RankNorm         strict[2], fast[2], gph[2];
            for (size_t r = 0; r < rk.size(); ++r) {
                alloc_rank_norm(*rk[r].d, *rk[r].st, in, T, static_cast<int>(r), &strict[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, in, T, static_cast<int>(r), &fast[r]);
                alloc_rank_norm(*rk[r].d, *rk[r].st, in, T, static_cast<int>(r), &gph[r]);
            }
            p2p_set_vec8_fast_p32_override_for_test(0);
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, strict[r], T, rnd, false));
            p2p_set_vec8_fast_p32_override_for_test(1);
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, fast[r], T, rnd, false));
            sync_group(rk);
            bool ok = (group_errors(rk) == 0);
            // HipGraph capture / replay of the fast route.
            std::vector<std::unique_ptr<HipGraphExec>> G(rk.size());
            p2p_set_vec8_fast_p32_override_for_test(1);  // explicit on: main() pins legacy overrides, which make the env default yield
            for (size_t r = 0; r < rk.size(); ++r) {
                CHECK_OK(rk[r].d->set_current());
                CHECK_OK(rk[r].st->begin_capture());
                CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, gph[r], T, rnd, false));
                CHECK_OK(rk[r].st->end_capture(&G[r]));
            }
            p2p_set_vec8_fast_p32_override_for_test(-1);
            CHECK_OK(rk[0].d->set_current());
            for (size_t r = 0; r < rk.size(); ++r) ok = ok && static_cast<bool>(G[r]);
            if (ok) {
                for (uint32_t rep = 0; rep < 3u; ++rep) {
                    for (size_t r = 0; r < rk.size(); ++r) reload_h(*rk[r].st, in, T, gph[r]);
                    for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(rk[r].st->launch_graph(*G[r]));
                    sync_group(rk);
                    ok = ok && (group_errors(rk) == 0);
                    const std::vector<uint16_t> href = ref_hc_write(in, T, rnd, false);
                    for (size_t r = 0; r < rk.size(); ++r) {
                        ok = ok && same_bits(dl_vec<uint16_t>(*rk[r].st, gph[r].h, href.size()), href);
                    }
                }
            }
            const std::vector<uint16_t> href = ref_hc_write(in, T, rnd, false);
            for (size_t r = 0; r < rk.size(); ++r) {
                const std::vector<uint16_t> hs = dl_vec<uint16_t>(*rk[r].st, strict[r].h, href.size());
                const std::vector<uint16_t> hf = dl_vec<uint16_t>(*rk[r].st, fast[r].h, href.size());
                ok = ok && same_bits(hs, href) && same_bits(hf, hs);
            }
            if (!ok) std::fprintf(stderr, "  [FAIL] %s: P32 T=%u %s mismatch (fast vs Vec8 vs host / graph)\n", label, T, rnd ? "round" : "exact");
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }
    // Knob off => the 1wg_p32 kernel is never enqueued.
    {
        const uint64_t before = p2p_vec8_fast_p32_launches_for_test();
        const NormInputs in   = make_norm_inputs(4u, seed + 7u, loopback);
        RankNorm         b[2];
        for (size_t r = 0; r < rk.size(); ++r) alloc_rank_norm(*rk[r].d, *rk[r].st, in, 4u, static_cast<int>(r), &b[r]);
        p2p_set_vec8_fast_p32_override_for_test(0);
        for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, b[r], 4u, false, false));
        p2p_set_vec8_fast_p32_override_for_test(-1);
        sync_group(rk);
        CHECK(group_errors(rk) == 0);
        CHECK(p2p_vec8_fast_p32_launches_for_test() == before);
    }
    // (c) epoch / parity stress.
    {
        constexpr uint32_t kIters = 32u;
        struct It {
            uint32_t  T;
            bool      rnd, fast;
            NormInputs in;
            RankNorm  b[2];
        };
        std::vector<It> its(kIters);
        for (uint32_t i = 0; i < kIters; ++i) {
            It& e = its[i];
            e.T    = kP32Ts[(i * 5u + 2u) % 9u];
            e.rnd  = (i & 2u) != 0u;
            e.fast = (i & 1u) == 0u;
            e.in   = make_norm_inputs(e.T, seed + 100u + i, loopback);
            for (size_t r = 0; r < rk.size(); ++r) alloc_rank_norm(*rk[r].d, *rk[r].st, e.in, e.T, static_cast<int>(r), &e.b[r]);
        }
        for (It& e : its) {
            p2p_set_vec8_fast_p32_override_for_test(e.fast ? 1 : 0);
            for (size_t r = 0; r < rk.size(); ++r) CHECK_OK(launch_hcw(*rk[r].st, *rk[r].s, e.b[r], e.T, e.rnd, false));
        }
        p2p_set_vec8_fast_p32_override_for_test(-1);
        sync_group(rk);
        bool ok = (group_errors(rk) == 0);
        for (It& e : its) {
            const std::vector<uint16_t> href = ref_hc_write(e.in, e.T, e.rnd, false);
            for (size_t r = 0; r < rk.size(); ++r) ok = ok && same_bits(dl_vec<uint16_t>(*rk[r].st, e.b[r].h, href.size()), href);
        }
        if (!ok) std::fprintf(stderr, "  [FAIL] %s: P32 epoch stress mismatch\n", label);
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  %s: P32 vec8-fast T={1,2,4,8,16,64,128,256,512} x round, graph x3, 32-call epoch stress: %s\n", label,
                all_ok ? "BITEXACT vs Vec8 / host" : "FAILURES");
}

void test_p32_loopback(HipDevice& d0) {
    std::printf("[p2p] [p32] vec8 elimination (loopback)\n");
    HipStream&        st = d0.compute_stream();
    P2PAllReduceState s;
    CHECK_OK(p2p_allreduce_create(d0, 0, 512ULL * kH * 4u, 8u, &s));
    CHECK_OK(p2p_allreduce_connect_loopback(s));
    s.spin_limit = kTestSpinLimit;
    const std::vector<RankCtx> g{{&d0, &st, &s}};
    run_p32_suite(g, 32000u, "loopback nb=8");
    p2p_set_vec8_fast_p32_override_for_test(-1);
}

void test_p32_dual(HipDevice& d0, HipDevice& d1) {
    std::printf("[p2p] [p32] vec8 elimination (dual-GPU)\n");
    bool can01 = false, can10 = false;
    CHECK_OK(d0.can_access_peer(d1.caps().device_id, &can01));
    CHECK_OK(d1.can_access_peer(d0.caps().device_id, &can10));
    if (!can01 || !can10) return;
    CHECK_OK(d0.enable_peer_access(d1.caps().device_id));
    CHECK_OK(d1.enable_peer_access(d0.caps().device_id));
    P2PAllReduceState s0, s1;
    CHECK_OK(p2p_allreduce_create(d0, 0, 512ULL * kH * 4u, kP2PDefaultBlocks, &s0));
    CHECK_OK(p2p_allreduce_create(d1, 1, 512ULL * kH * 4u, kP2PDefaultBlocks, &s1));
    CHECK_OK(p2p_allreduce_connect(s0, s1));
    s0.spin_limit = kTestSpinLimit;
    s1.spin_limit = kTestSpinLimit;
    const std::vector<RankCtx> g{{&d0, &d0.compute_stream(), &s0}, {&d1, &d1.compute_stream(), &s1}};
    run_p32_suite(g, 33000u, "dual-GPU");
    p2p_set_vec8_fast_p32_override_for_test(-1);
    CHECK_OK(d0.set_current());
}

void test_dual_gpu(HipDevice& d0, HipDevice& d1) {
    const int32_t id0 = d0.caps().device_id;
    const int32_t id1 = d1.caps().device_id;
    std::printf("[p2p] dual-GPU 2-rank P2P-BAR AllReduce (GPU %d <-> GPU %d)\n", id0, id1);

    bool can01 = false, can10 = false;
    CHECK_OK(d0.can_access_peer(id1, &can01));
    CHECK_OK(d1.can_access_peer(id0, &can10));
    if (!can01 || !can10) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] 2 GPUs present but P2P unavailable (0->1 %d, 1->0 %d)\n", can01, can10);
        return;
    }
    // Order: enable peer access both ways -> allocate -> connect.
    CHECK_OK(d0.enable_peer_access(id1));
    CHECK_OK(d1.enable_peer_access(id0));
    if (g_failures > 0) return;

    constexpr uint64_t kMaxPayload = (4096ULL * 2048ULL * 2ULL);  // [4096, 2048] BF16 prefill = 16 MiB
    P2PAllReduceState  s0, s1;
    CHECK_OK(p2p_allreduce_create(d0, 0, kMaxPayload, kP2PDefaultBlocks, &s0));
    CHECK_OK(p2p_allreduce_create(d1, 1, kMaxPayload, kP2PDefaultBlocks, &s1));
    CHECK_OK(p2p_allreduce_connect(s0, s1));
    s0.spin_limit = kTestSpinLimit;
    s1.spin_limit = kTestSpinLimit;
    HipStream& st0 = d0.compute_stream();
    HipStream& st1 = d1.compute_stream();
    if (!s0.connected() || !s1.connected()) {
        ++g_failures;
        return;
    }

    // Rank-1 stream on the wrong device must be rejected.
    {
        P2PAllReduceArgs a;
        a.num_elems = 1;
        CHECK(launch_p2p_allreduce(st1, s0, a).code == ErrorCode::InvalidArgument);
    }

    const CaseSpec cases[] = {
        {2048u, P2PDType::BF16, P2PDType::BF16, false, false},              // decode R=1
        {2048u, P2PDType::F32, P2PDType::F32, true, false},                 // decode FP32 partials
        {16u * 2048u, P2PDType::F32, P2PDType::BF16, true, false},          // verify R=16 -> BF16 residual
        {16u * 2048u + 3u, P2PDType::BF16, P2PDType::F32, true, false},     // odd tail
        {8u * 2048u + 7u, P2PDType::BF16, P2PDType::BF16, true, true},      // in-place + tail
        {4096u * 2048u, P2PDType::BF16, P2PDType::BF16, false, false},      // prefill T=4096 (16 MiB)
        {1024u * 2048u + 1u, P2PDType::F32, P2PDType::F32, true, false},    // 8 MiB FP32 + tail
    };
    uint32_t seed = 101u;
    for (const CaseSpec& c : cases) {
        bool unused = false;
        run_two_rank_case(d0, st0, s0, d1, st1, s1, c, seed++, &unused);
        if (unused) {
            ++g_failures;
            std::fprintf(stderr, "  [FAIL] dual-GPU rank 0 timed out\n");
        }
    }

    // Eager latency (informational): decode-size BF16 [1, 2048], back-to-back.
    {
        const uint64_t n = 2048u;
        RankBufs       b0, b1;
        CHECK_OK(alloc_rank_bufs(d0, n, P2PDType::BF16, P2PDType::BF16, false, &b0));
        CHECK_OK(alloc_rank_bufs(d1, n, P2PDType::BF16, P2PDType::BF16, false, &b1));
        const P2PAllReduceArgs a0 = make_args(b0, n, P2PDType::BF16, P2PDType::BF16, false);
        const P2PAllReduceArgs a1 = make_args(b1, n, P2PDType::BF16, P2PDType::BF16, false);
        constexpr int kIters      = 200;
        const auto    t0          = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            CHECK_OK(launch_p2p_allreduce(st0, s0, a0));
            CHECK_OK(launch_p2p_allreduce(st1, s1, a1));
        }
        CHECK_OK(st0.synchronize());
        CHECK_OK(st1.synchronize());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  eager bf16 [1,2048] x%d: %.2f us/call (wall, incl. launch overhead; informational)\n",
                    kIters, us / kIters);
    }

    // Paired single-device HipGraphs: g0 (GPU 0) + g1 (GPU 1), zero cross-device events.
    std::printf("[p2p] dual-GPU paired HipGraph capture + 10x replay\n");
    const uint64_t n = 16u * 2048u + 5u;
    RankBufs       b0, b1;
    CHECK_OK(alloc_rank_bufs(d0, n, P2PDType::F32, P2PDType::BF16, true, &b0));
    CHECK_OK(alloc_rank_bufs(d1, n, P2PDType::F32, P2PDType::BF16, true, &b1));
    const Bytes res = make_data(P2PDType::BF16, n, 4242u);
    CHECK_OK(st0.upload_sync(res.data(), b0.res.view(), res.size()));
    CHECK_OK(st1.upload_sync(res.data(), b1.res.view(), res.size()));

    std::unique_ptr<HipGraphExec> g0, g1;
    CHECK_OK(d0.set_current());
    CHECK_OK(st0.begin_capture());
    CHECK_OK(launch_p2p_allreduce(st0, s0, make_args(b0, n, P2PDType::F32, P2PDType::BF16, false)));
    CHECK_OK(st0.end_capture(&g0));
    CHECK_OK(d1.set_current());
    CHECK_OK(st1.begin_capture());
    CHECK_OK(launch_p2p_allreduce(st1, s1, make_args(b1, n, P2PDType::F32, P2PDType::BF16, false)));
    CHECK_OK(st1.end_capture(&g1));
    CHECK_OK(d0.set_current());
    if (!g0 || !g1) {
        ++g_failures;
        return;
    }
    CHECK(g0->node_count() == 1u);
    CHECK(g1->node_count() == 1u);

    std::vector<Bytes> outs0;
    bool               all_ok = true;
    for (uint32_t it = 0; it < 10u; ++it) {
        const Bytes x0 = make_data(P2PDType::F32, n, 700u + it % 5u);
        const Bytes x1 = make_data(P2PDType::F32, n, 800u + it % 5u);
        CHECK_OK(st0.upload_sync(x0.data(), b0.in.view(), x0.size()));
        CHECK_OK(st1.upload_sync(x1.data(), b1.in.view(), x1.size()));
        CHECK_OK(st0.launch_graph(*g0));
        CHECK_OK(st1.launch_graph(*g1));
        CHECK_OK(st0.synchronize());
        CHECK_OK(st1.synchronize());
        uint32_t e0 = 0, e1 = 0;
        const bool no_err = check_errors(st0, s0, st1, s1, &e0, &e1);
        CHECK(no_err);
        if (!no_err) {
            all_ok = false;
            break;
        }
        const Bytes o0  = download(st0, b0.out, n * 2u);
        const Bytes o1  = download(st1, b1.out, n * 2u);
        const Bytes ref = reference(x0, x1, &res, n, P2PDType::F32, P2PDType::BF16);
        const bool  ok  = (o0 == ref) && (o0 == o1) && (it < 5u || o0 == outs0[it - 5u]);
        CHECK(o0 == ref);
        CHECK(o0 == o1);
        if (it >= 5u) CHECK(o0 == outs0[it - 5u]);
        all_ok = all_ok && ok;
        outs0.push_back(o0);
    }
    std::printf("  10 paired replays: %s\n",
                all_ok ? "rank0==rank1 BITEXACT, ==ref BITEXACT, period-5 replays identical" : "FAILURES");

    // [P15-W4] 1wg fused hc_write + RMSNorm over real PCIe P2P: interleaved with the main channel on the
    // kP2PDefaultBlocks state pair AND on 1-block / 8-block pairs (the qwen4 ar_tiny_ / ar_ shapes), then paired
    // graphs captured at different T.
    std::printf("[p2p] [p15-w4] dual-GPU 1wg fused hc_write+RMSNorm\n");
    const std::vector<RankCtx> grp{{&d0, &st0, &s0}, {&d1, &st1, &s1}};
    CHECK(run_norm_sequence(grp, 15800u, /*allow_serialized=*/false, "dual-GPU nb=32 sequence"));
    for (const uint32_t nb : {1u, 8u}) {
        const uint64_t    slot = uint64_t(kP2P1wgMaxTokens) * kH * 4u;
        P2PAllReduceState t0, t1;
        CHECK_OK(p2p_allreduce_create(d0, 0, slot, nb, &t0));
        CHECK_OK(p2p_allreduce_create(d1, 1, slot, nb, &t1));
        CHECK_OK(p2p_allreduce_connect(t0, t1));
        t0.spin_limit = kTestSpinLimit;
        t1.spin_limit = kTestSpinLimit;
        if (!t0.connected() || !t1.connected()) {
            ++g_failures;
            return;
        }
        const std::vector<RankCtx> tg{{&d0, &st0, &t0}, {&d1, &st1, &t1}};
        // nb = 8 pair: MAGNETO_Q4_P2P_SPIN_SLEEP=1 over real PCIe (eager AND captured graphs); nb = 1 / 32: default.
        p2p_set_spin_sleep_override_for_test(nb == 8u ? 1 : -1);
        CHECK(run_norm_sequence(tg, 15900u + nb, false, nb == 1u ? "dual-GPU nb=1 sequence" : "dual-GPU nb=8 sequence"));
        run_norm_graphs(tg, 16000u + nb, nb == 1u ? "dual-GPU nb=1" : "dual-GPU nb=8");
        p2p_set_spin_sleep_override_for_test(-1);
    }
    CHECK_OK(d0.set_current());

    // [P16-W4] prefill hc_write modes + 1wg prefetch parity (own state pairs; the pairs above stay alive meanwhile).
    test_prefill_modes_dual_gpu(d0, d1);
    test_p32_dual(d0, d1);  // [P32]
}

} // namespace

int main() {
    Watchdog wd(kWatchdogSeconds);

    std::unique_ptr<HipDevice> d0;
    const Status st = HipDevice::create(0, kPinnedCap, &d0);
    if (!st.ok() || !d0) {
        if (st.code == ErrorCode::BackendError || st.code == ErrorCode::InvalidArgument ||
            st.code == ErrorCode::Unsupported) {
            std::printf("[SKIP] test_p2p_allreduce_gpu: no usable HIP device (%s)\n", st.message.c_str());
            return 0;
        }
        std::fprintf(stderr, "[FAIL] HipDevice::create(0): %s\n", st.message.c_str());
        return 1;
    }

    test_validation(*d0);
    // [P31W1] pin P31 P2P defaults off for legacy loopback / dual-GPU tests (tested by qwen4_p31w1_prefill_gdn_p2p_gpu_test):
    magneto::k_p2p::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
    magneto::k_p2p::p2p_set_dec_mwg_p31_override_for_test(0);
    test_loopback(*d0);
    test_hc_norm_1wg_loopback(*d0);
    test_mode4_loopback(*d0);  // [P16-W6]
    test_bulk_opt_loopback(*d0);  // [P16-W8]
    test_mode5_loopback(*d0);     // [P16-W9]
    test_two_rank_single_gpu(*d0);
    test_p32_loopback(*d0);  // [P32]

    std::unique_ptr<HipDevice> d1;
    const Status st1 = HipDevice::create(1, kPinnedCap, &d1);
    if (st1.ok() && d1) {
        CHECK_OK(d0->set_current());
        test_dual_gpu(*d0, *d1);
    } else if (st1.code == ErrorCode::InvalidArgument) {
        std::printf("[SKIP] dual-GPU P2P-BAR AllReduce: < 2 HIP devices visible (%s)\n", st1.message.c_str());
    } else {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] HipDevice::create(1): %s\n", st1.message.c_str());
    }
    CHECK_OK(d0->set_current());

    if (g_failures > 0) {
        std::fprintf(stderr, "=== test_p2p_allreduce_gpu FAILED (%d / %d checks) ===\n", g_failures, g_checks);
        return 1;
    }
    std::printf("=== test_p2p_allreduce_gpu PASSED (%d checks) ===\n", g_checks);
    return 0;
}

#else  // !MAGNETO_ENABLE_HIP

int main() {
    std::printf("[SKIP] test_p2p_allreduce_gpu: built without ROCm/HIP (MAGNETO_ENABLE_HIP=0)\n");
    return 0;
}

#endif  // MAGNETO_ENABLE_HIP
