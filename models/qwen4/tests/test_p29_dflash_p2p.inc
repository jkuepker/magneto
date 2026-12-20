// models/qwen4/tests/test_p29_dflash_p2p.inc -- [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 (barrier-lean 1wg SHARD fused AllReduce + hc_write +
// RMSNorm P2P kernel) and MAGNETO_Q4_DF_Q4_OPT_P29 (M <= 8 DFlash2 Q4_0 draft-block kernels) property tests (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `uni_bf16`, `CHECK`,
// `CHECK_OK`) and `#include "../src/qwen4_dflash.hpp"` + `#include "p2p_allreduce.hpp"`. Like test_p25_w3_mhc_p2p.inc /
// test_p27a_df_kern.inc it closes / reopens that anonymous namespace to include headers and forward-declare device-library hooks.
// Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29_dflash_p2p.inc"        // after the last test_p2*.inc include (test_p28_hs_gdn.inc), before the closing `} // namespace`
//     CHECK(qwen4_p29_dflash_p2p_gpu_test());   // in main(), after CHECK(qwen4_p28_hs_gdn_gpu_test());
//
// Every override this file touches is pinned per run and reset to -1 by an RAII Guard. P2P runs pin the 1wg SHARD dispatch (1wg mode 2,
// MAGNETO_Q4_P2P_1WG_SHARD_P18 = 1, WIDE_P20 = 0, PREFETCH = 0, DEC_MHC_P2P_P23 = 0, HC_NORM_P25 = 0) so P29 = 0 is EXACTLY the legacy
// k_p2p_allreduce_hc_write_norm_1wg<R, W, 2, true>. DFlash runs pin W13 = 0, DF_KERN_P25 = 0, FUSE_Q8_W14 = 1, DF_FUSE_P27 = 1 (all), so
// P29 = 0 is exactly the P27 Profile-A kernel set. Asserts:
//   KNOBS.      both knobs: override 0 / 1 / 7 / -5, getters, env default ON (unless exactly "0"), counter reset, constexpr predicates.
//   P2P LOOP.   single-GPU loopback, T in {1, 2, 4, 8, 12, 16} x F32 / BF16 wire x round_bf16 0 / 1: P29 == legacy shard 0-bit-diff on h' and hn
//               (edge tokens: zero partials + zero h => sum of squares 0, x4096 partials, negative partials), done_buf zeroed, err == 0,
//               shard seq line [0, 2T) == 1 and [2T, 32) == 0, dispatch predicate, P29 launch counter; rows_exact (T = 16 rows ==
//               T = 1 launches); a 5-call chain WITHOUT reset (h in place, parity 1 -> 0 -> 1 -> 0 -> 1) alternating P29 1 / 0 == the
//               all-legacy chain after every call, seq line == call count; [P23] trailing L2 warm-up blocks with P29 (warm counter).
//   P2P GRAPH.  loopback HipGraph capture with P29 = 1 (counter +1 at capture), 3 replays (parity wrap) == eager legacy on a fresh state.
//   P2P RANKS.  two ranks on ONE GPU (rank 1 on the transfer stream; WARN + skip when the GPU serializes the streams) and, when 2 GPUs
//               with P2P are visible, REAL dual-GPU ranks: per (T, wire, round) the rank modes {legacy, legacy}, {P29, P29}, {P29, legacy},
//               {legacy, P29} (wire-protocol interop) all give rank0 == rank1 == the legacy pair, bit for bit; err == 0; seq lines; counters.
//               Dual GPU also: paired single-device HipGraphs (P29) replayed 3x == the eager legacy pair.
//   DF LINEAR.  k_dflash_p29::launch_linear_q4_0_p29 vs k_dflash_q8::launch_linear_q4_0, the DFlash2 shapes fc [2048, 10240] (kW 8,
//               10 superblocks / wave), q|k|v [2560, 2048], o_proj [2048, 2048], down [2048, 6144] (6 superblocks / wave) + kW 4
//               [4096, 2048], 1 superblock [64, 512], odd 3 superblocks [80, 1536] x M in {1, 4, 8} (P29) and {9, 12, 16} (fallback):
//               byte-equal incl. the 0xA5 sentinel rows >= M; P29 / P27 counters; rows_exact (M = 8 rows == M = 1 launches).
//   DF SWIGLU.  launch_swiglu_gu_q4_0_to_q8_p29 vs the legacy launcher, (I, K) in {(6144, 2048), (4096, 2048), (96, 512), (160, 1536)}
//               (kW 4: P29) + (2048, 2048) (kW 8: fallback) x M: Q8_0 block [16, I] + scales (padded rows zero) byte-equal, counters.
//   DF P21.     launch_dflash_kp_dyn_conv_q8_p21 (auto-routed), (H, K_conv, bits) in {(2048, 2, 4), (1024, 1, 4), (512, 2, 4) kW 4,
//               (2048, 2, 8) Q8_0 bypass} x M x seq_len {M, 3}: dyn_out, c_out, a8_out, as_out byte-equal; P21 / P27 / P29 counters.
//   DF P22.     launch_dflash_qkv_rope_ring_q8_p22 (auto-routed; nq 16, nkv 2, hd 128, ring 37, pos0 30 wrap; + device anchor), K in
//               {2048 kW 8, 512, 1536 kW 4} Q4_0 + 2048 Q8_0 x M; and the 2-layer ingest: q_out, rings (incl. untouched slots), qkv /
//               kv out byte-equal; P22 / P27 / P29 counters.
//   DF GRAPH.   linear + swiglu + P21 + P22 captured with P29 = 1 at M = 8 (P29 counter +4 at capture), 3 replays == eager P29 = 0.
//   PRECEDENCE. DF_KERN_P25 = 1 (P25 kernels, P29 counter 0), DF_FUSE_P27 = 0 (P29 never fires) and W13 = 1 (linear fallback): same bytes.

} // namespace

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_dflash_q8.hpp"
#include "p2p_allreduce.hpp"

namespace magneto::qwen4 {
// Legacy DFlash knob hooks (defined in qwen4_dflash.hip; forward-declared verbatim, like test_p27a_df_kern.inc).
void     qwen4_dflash_set_w13_override_for_test(int mode);
void     qwen4_dflash_set_kern_p25_override_for_test(int mode);
uint64_t q4_dflash_kern_p25_launches_for_test() noexcept;
void     q4_dflash_reset_kern_p25_launches_for_test() noexcept;
void     qwen4_dflash_set_fuse_q8_w14_override_for_test(int mode);
} // namespace magneto::qwen4

namespace magneto::k_p2p {
// [P25] P2P hc_write_norm override (defined in p2p_allreduce.hip; forward-declared verbatim, like test_p25_w3_mhc_p2p.inc).
void p2p_set_hc_norm_p25_override_for_test(int mode) noexcept;
} // namespace magneto::k_p2p

namespace {
namespace p29_test {

namespace mq  = ::magneto::qwen4;
namespace kp  = ::magneto::k_p2p;
namespace dq8 = ::magneto::qwen4::k_dflash_q8;
namespace d21 = ::magneto::qwen4::k_dflash_p21;
namespace d22 = ::magneto::qwen4::k_dflash_p22;
namespace d29 = ::magneto::qwen4::k_dflash_p29;

// ---------------------------------------------------------------------------------------------------------------- shared
constexpr uint32_t kH    = kp::kP2PNormHidden;  // 2048
constexpr uint32_t kHc   = kp::kP2PNormHc;      // 4
constexpr uint32_t kRow  = kHc * kH;            // 8192 h / hn elements per token
constexpr uint32_t kTmax = kp::kP2P1wgMaxTokens;  // 16
constexpr uint64_t kSpin = 4000000u;
constexpr float    kEps  = 1e-6f;
constexpr uint32_t kTs[] = {1u, 2u, 4u, 8u, 12u, 16u};

static_assert(d29::p29_linear_applies(1u, 2048u, 2048u) && d29::p29_linear_applies(8u, 2048u, 10240u) &&
                  !d29::p29_linear_applies(9u, 2048u, 2048u) && !d29::p29_linear_applies(0u, 2048u, 2048u) &&
                  !d29::p29_linear_applies(8u, 2040u, 2048u) && !d29::p29_linear_applies(8u, 2048u, 1000u),
              "P29 linear: 1 <= M <= 8, N % 16 == 0, K % 512 == 0");
static_assert(d29::p29_q4_waves(2048u, 2048u) == 8u && d29::p29_q4_waves(4096u, 2048u) == 4u &&
                  d29::p29_q4_waves(2048u, 6144u) == 8u && d29::p29_q4_waves(64u, 512u) == 4u,
              "P29 split-K wave count == q4_waves");
static_assert(d29::p29_swiglu_applies(8u, 6144u, 2048u) && d29::p29_swiglu_applies(1u, 96u, 512u) &&
                  !d29::p29_swiglu_applies(8u, 2048u, 2048u) && !d29::p29_swiglu_applies(9u, 6144u, 2048u) &&
                  !d29::p29_swiglu_applies(8u, 100u, 512u),
              "P29 swiglu: M <= 8 and the launcher's kW == 4 shapes only");

struct Guard {
    Guard() {
        mq::qwen4_dflash_set_w13_override_for_test(0);
        mq::qwen4_dflash_set_kern_p25_override_for_test(0);
        mq::qwen4_dflash_set_fuse_q8_w14_override_for_test(1);
        mq::qwen4_dflash_set_fuse_p27_override_for_test(1);
    }
    ~Guard() {
        mq::qwen4_dflash_set_q4_opt_p29_override_for_test(-1);
        mq::qwen4_dflash_set_fuse_p27_override_for_test(-1);
        mq::qwen4_dflash_set_kern_p25_override_for_test(-1);
        mq::qwen4_dflash_set_w13_override_for_test(-1);
        mq::qwen4_dflash_set_fuse_q8_w14_override_for_test(-1);
        kp::p2p_set_1wg_opt_p29_override_for_test(-1);
        kp::p2p_set_1wg_override_for_test(-1);
        kp::p2p_set_1wg_shard_override_for_test(-1);
        kp::p2p_set_1wg_wide_p20_override_for_test(-1);
        kp::p2p_set_1wg_prefetch_override_for_test(-1);
        kp::p2p_set_dec_mhc_p2p_p23_override_for_test(-1);
        kp::p2p_set_hc_norm_p25_override_for_test(-1);
    }
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
};

bool env_is_exact0(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::string_view(e) == "0";
}

// ================================================================================================================ 1. KNOBS
bool knobs_test() {
    bool ok = true;
    // MAGNETO_Q4_P2P_1WG_OPT_P29
    kp::p2p_set_1wg_opt_p29_override_for_test(0);
    ok = ok && !kp::p2p_1wg_opt_p29_enabled() && kp::p2p_get_1wg_opt_p29_override_for_test() == 0;
    kp::p2p_set_1wg_opt_p29_override_for_test(1);
    ok = ok && kp::p2p_1wg_opt_p29_enabled() && kp::p2p_get_1wg_opt_p29_override_for_test() == 1;
    kp::p2p_set_1wg_opt_p29_override_for_test(7);
    ok = ok && kp::p2p_1wg_opt_p29_enabled() && kp::p2p_get_1wg_opt_p29_override_for_test() == 1;
    kp::p2p_set_1wg_opt_p29_override_for_test(-5);
    ok = ok && kp::p2p_get_1wg_opt_p29_override_for_test() == -1 &&
         kp::p2p_1wg_opt_p29_enabled() == !env_is_exact0("MAGNETO_Q4_P2P_1WG_OPT_P29");
    kp::p2p_reset_1wg_opt_p29_launches_for_test();
    ok = ok && kp::p2p_1wg_opt_p29_launches_for_test() == 0u;
    // MAGNETO_Q4_DF_Q4_OPT_P29
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(0);
    ok = ok && !mq::q4_dflash_q4_opt_p29_enabled() && mq::qwen4_dflash_get_q4_opt_p29_override_for_test() == 0;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(1);
    ok = ok && mq::q4_dflash_q4_opt_p29_enabled() && mq::qwen4_dflash_get_q4_opt_p29_override_for_test() == 1;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(7);
    ok = ok && mq::q4_dflash_q4_opt_p29_enabled() && mq::qwen4_dflash_get_q4_opt_p29_override_for_test() == 1;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(-5);
    ok = ok && mq::qwen4_dflash_get_q4_opt_p29_override_for_test() == -1 &&
         mq::q4_dflash_q4_opt_p29_enabled() == !env_is_exact0("MAGNETO_Q4_DF_Q4_OPT_P29");
    mq::q4_dflash_reset_q4_opt_p29_launches_for_test();
    ok = ok && mq::q4_dflash_q4_opt_p29_launches_for_test() == 0u;
    CHECK(ok);
    std::printf("  [p29] KNOBS (both knobs: override 0/1/7/-5, getters, env default ON unless \"0\", counter reset): %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================================ 2. P2P
// One rank's device + stream (rank buffers live on that device; synchronous uploads / downloads on that stream).
struct RankIo {
    HipDevice* dev = nullptr;
    HipStream* st  = nullptr;
};

DeviceBuffer ralloc(const RankIo& r, uint64_t bytes) {
    DeviceBuffer b;
    CHECK_OK(r.dev->alloc_device(bytes == 0u ? 256u : bytes, &b));
    return b;
}

template <class T>
void rup(const RankIo& r, const DeviceBuffer& b, const T* src, size_t n) {
    CHECK_OK(r.st->upload_sync(src, b.view(), uint64_t(n) * sizeof(T)));
}

template <class T>
std::vector<T> rdown(const RankIo& r, const DeviceView& v, size_t n) {
    std::vector<T> out(n);
    if (n != 0u) CHECK_OK(r.st->download_sync(v, out.data(), uint64_t(n) * sizeof(T)));
    return out;
}

// Pins the legacy 1wg SHARD dispatch (P29 = 0 is exactly k_p2p_allreduce_hc_write_norm_1wg<R, W, 2, true>) and the P29 knob.
void pin_shard(int p29) {
    kp::p2p_set_1wg_override_for_test(2);
    kp::p2p_set_1wg_shard_override_for_test(1);
    kp::p2p_set_1wg_wide_p20_override_for_test(0);
    kp::p2p_set_1wg_prefetch_override_for_test(0);
    kp::p2p_set_dec_mhc_p2p_p23_override_for_test(0);
    kp::p2p_set_hc_norm_p25_override_for_test(0);
    kp::p2p_set_1wg_opt_p29_override_for_test(p29);
}

std::vector<float> rand_f32(Rng& rg, size_t n, double scale) {
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(rg.gauss() * scale);
    return v;
}

// Host data for up to kTmax tokens: per-rank F32 partials, replicated BF16 h, F32 inj, BF16 zero-centered norm weights.
struct NormCase {
    std::vector<float>    x0, x1, inj;
    std::vector<uint16_t> h, nw;
};

NormCase make_norm_case(Rng& rg) {
    NormCase c;
    c.x0  = rand_f32(rg, size_t(kTmax) * kH, 1.0);
    c.x1  = rand_f32(rg, size_t(kTmax) * kH, 1.0);
    c.h   = rand_bf16(rg, size_t(kTmax) * kRow, 1.0);
    c.nw  = rand_bf16(rg, size_t(kHc) * kH, 0.1);
    c.inj = std::vector<float>(size_t(kTmax) * kHc);
    for (float& v : c.inj) v = static_cast<float>(0.5 + rg.uni());
    for (uint32_t e = 0u; e < kH; ++e) {
        c.x0[size_t(1u) * kH + e] = 0.0f;  // token 1: y == 0 and h == 0 => h' == 0, sum of squares 0 (inv_rms = 1 / sqrtf(eps))
        c.x1[size_t(1u) * kH + e] = 0.0f;
        c.x0[size_t(2u) * kH + e] *= 4096.0f;  // token 2: large partials (BF16 wire / round_bf16 rounding at large exponents)
        c.x1[size_t(2u) * kH + e] *= 4096.0f;
        c.x0[size_t(5u) * kH + e] = -std::fabs(c.x0[size_t(5u) * kH + e]);  // token 5: all-negative partials
        c.x1[size_t(5u) * kH + e] = -std::fabs(c.x1[size_t(5u) * kH + e]);
    }
    for (uint32_t e = 0u; e < kRow; ++e) c.h[size_t(1u) * kRow + e] = uint16_t(0u);
    return c;
}

struct NormBufs {
    DeviceBuffer x, h, inj, nw, hn, done;
};

// Rank `rank`'s buffers for tokens [row0, row0 + T) of the case (hn poisoned 0xFF, done poisoned 0x5A).
NormBufs make_norm_bufs(const RankIo& r, const NormCase& c, uint32_t row0, uint32_t T, int rank) {
    NormBufs b;
    b.x    = ralloc(r, uint64_t(T) * kH * 4u);
    b.h    = ralloc(r, uint64_t(T) * kRow * 2u);
    b.inj  = ralloc(r, uint64_t(T) * kHc * 4u);
    b.nw   = ralloc(r, uint64_t(kHc) * kH * 2u);
    b.hn   = ralloc(r, uint64_t(T) * kRow * 4u);
    b.done = ralloc(r, kp::kP2PDoneBytes);
    const std::vector<float>& x = (rank == 0) ? c.x0 : c.x1;
    rup(r, b.x, x.data() + size_t(row0) * kH, size_t(T) * kH);
    rup(r, b.h, c.h.data() + size_t(row0) * kRow, size_t(T) * kRow);
    rup(r, b.inj, c.inj.data() + size_t(row0) * kHc, size_t(T) * kHc);
    rup(r, b.nw, c.nw.data(), c.nw.size());
    CHECK_OK(r.st->memset_async(b.hn.view(), 0xFFu, uint64_t(T) * kRow * 4u));
    CHECK_OK(r.st->memset_async(b.done.view(), 0x5Au, kp::kP2PDoneBytes));
    CHECK_OK(r.st->synchronize());
    return b;
}

kp::P2PHcWriteNormArgs norm_args(const NormBufs& b, uint32_t T, bool wire, bool rnd) {
    kp::P2PHcWriteNormArgs a;
    a.input      = b.x.view(0, uint64_t(T) * kH * 4u);
    a.h          = b.h.view(0, uint64_t(T) * kRow * 2u);
    a.inj        = b.inj.view(0, uint64_t(T) * kHc * 4u);
    a.norm_w     = b.nw.view(0, uint64_t(kHc) * kH * 2u);
    a.hn         = b.hn.view(0, uint64_t(T) * kRow * 4u);
    a.num_tokens = T;
    a.eps        = kEps;
    a.round_bf16 = rnd;
    a.wire_bf16  = wire;
    a.done_buf   = b.done.dev_ptr();
    return a;
}

struct NormOut {
    std::vector<uint16_t> h;
    std::vector<uint32_t> hn, done;
    std::vector<uint64_t> seq;  // the shard seq line (kP2P1wgMaxIndices words)
    uint32_t              err = 0;
};

NormOut read_norm(const RankIo& r, const kp::P2PAllReduceState& st, const NormBufs& b, uint32_t T) {
    NormOut o;
    o.h    = rdown<uint16_t>(r, b.h.view(), size_t(T) * kRow);
    o.hn   = rdown<uint32_t>(r, b.hn.view(), size_t(T) * kRow);
    o.done = rdown<uint32_t>(r, b.done.view(), size_t(kp::kP2PDoneBytes / 4u));
    o.seq  = rdown<uint64_t>(r, st.ctrl.view(kp::kP2PCtrlSeq1wgShardOffset, uint64_t(kp::kP2P1wgMaxIndices) * 8u),
                            size_t(kp::kP2P1wgMaxIndices));
    CHECK_OK(kp::p2p_allreduce_read_error(*r.st, st, &o.err));
    return o;
}

bool same_norm(const NormOut& a, const NormOut& b) { return a.h == b.h && a.hn == b.hn; }

bool done_zero(const NormOut& o) {
    for (const uint32_t v : o.done) {
        if (v != 0u) return false;
    }
    return true;
}

// Shard seq line after `calls` shard calls at token count T (since the last reset): [0, 2T) == calls, [2T, 32) == 0.
bool seq_is(const NormOut& o, uint32_t T, uint64_t calls) {
    if (o.seq.size() != size_t(kp::kP2P1wgMaxIndices)) return false;
    for (uint32_t i = 0u; i < kp::kP2P1wgMaxIndices; ++i) {
        const uint64_t want = (i < 2u * T) ? calls : 0u;
        if (o.seq[i] != want) return false;
    }
    return true;
}

kp::P2PAllReduceState make_loopback_state() {
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &st));
    st.spin_limit = kSpin;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    return st;
}

// One loopback call on fresh buffers (optionally after a joint reset); *cnt = P29 launches of this call.
NormOut run_loopback(kp::P2PAllReduceState& st, const NormCase& c, uint32_t row0, uint32_t T, bool wire, bool rnd, int p29,
                     uint64_t* cnt) {
    const RankIo r{gpu.dev.get(), gpu.st};
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    pin_shard(p29);
    const NormBufs b = make_norm_bufs(r, c, row0, T, 0);
    kp::p2p_reset_1wg_opt_p29_launches_for_test();
    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, norm_args(b, T, wire, rnd)));
    CHECK_OK(gpu.st->synchronize());
    if (cnt != nullptr) *cnt = kp::p2p_1wg_opt_p29_launches_for_test();
    return read_norm(r, st, b, T);
}

bool p2p_loopback_test(const NormCase& c) {
    kp::P2PAllReduceState st     = make_loopback_state();
    bool                  all_ok = true;

    // (a) P29 == legacy shard, every T / wire / round
    for (const bool wire : {false, true}) {
        for (const bool rnd : {false, true}) {
            for (const uint32_t T : kTs) {
                pin_shard(0);
                const bool pred0 = !kp::p2p_hc_write_norm_uses_1wg_opt_p29(st, T);
                pin_shard(1);
                const bool    pred1 = kp::p2p_hc_write_norm_uses_1wg_opt_p29(st, T);
                uint64_t      c0 = 0u, c1 = 0u;
                const NormOut ref = run_loopback(st, c, 0u, T, wire, rnd, 0, &c0);
                const NormOut p29 = run_loopback(st, c, 0u, T, wire, rnd, 1, &c1);
                const bool    ok  = pred0 && pred1 && same_norm(p29, ref) && done_zero(p29) && done_zero(ref) &&
                                seq_is(p29, T, 1u) && seq_is(ref, T, 1u) && p29.err == 0u && ref.err == 0u && c0 == 0u &&
                                c1 == 1u;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  FAIL p29 P2P loopback wire=%d round=%d T=%u: pred=%d/%d bits=%d done=%d/%d seq=%d/%d err=%u/%u "
                                 "cnt=%llu/%llu\n",
                                 int(wire), int(rnd), T, int(pred0), int(pred1), int(same_norm(p29, ref)), int(done_zero(p29)),
                                 int(done_zero(ref)), int(seq_is(p29, T, 1u)), int(seq_is(ref, T, 1u)), p29.err, ref.err,
                                 static_cast<unsigned long long>(c0), static_cast<unsigned long long>(c1));
                }
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }

    // (b) rows_exact: every row of a T = 16 P29 call == a T = 1 P29 call on that token alone
    for (const bool wire : {false, true}) {
        const NormOut full = run_loopback(st, c, 0u, kTmax, wire, wire, 1, nullptr);
        bool          ok   = true;
        for (const uint32_t r : {0u, 1u, 2u, 5u, 7u, 15u}) {
            const NormOut one = run_loopback(st, c, r, 1u, wire, wire, 1, nullptr);
            ok = ok && one.h.size() == size_t(kRow) && one.hn.size() == size_t(kRow) &&
                 std::memcmp(one.h.data(), full.h.data() + size_t(r) * kRow, size_t(kRow) * 2u) == 0 &&
                 std::memcmp(one.hn.data(), full.hn.data() + size_t(r) * kRow, size_t(kRow) * 4u) == 0;
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29 P2P rows_exact wire=%d\n", int(wire));
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (c) 5-call chain without reset (h updated in place, parity 1 -> 0 -> 1 -> 0 -> 1): P29 1 / 0 / 1 / 0 / 1 == all legacy
    for (const uint32_t T : {4u, 16u}) {
        for (const bool wire : {false, true}) {
            const RankIo          r{gpu.dev.get(), gpu.st};
            kp::P2PAllReduceState sa = make_loopback_state();
            kp::P2PAllReduceState sb = make_loopback_state();
            const NormBufs        ba = make_norm_bufs(r, c, 0u, T, 0);
            const NormBufs        bb = make_norm_bufs(r, c, 0u, T, 0);
            kp::p2p_reset_1wg_opt_p29_launches_for_test();
            bool ok = true;
            for (uint32_t step = 0u; step < 5u; ++step) {
                const std::vector<float>& xs = ((step & 1u) != 0u) ? c.x1 : c.x0;  // a fresh partial every call
                rup(r, ba.x, xs.data(), size_t(T) * kH);
                rup(r, bb.x, xs.data(), size_t(T) * kH);
                pin_shard(0);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, sa, norm_args(ba, T, wire, true)));
                pin_shard((step & 1u) == 0u ? 1 : 0);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, sb, norm_args(bb, T, wire, true)));
                CHECK_OK(gpu.st->synchronize());
                const NormOut oa = read_norm(r, sa, ba, T);
                const NormOut ob = read_norm(r, sb, bb, T);
                ok = ok && same_norm(oa, ob) && oa.err == 0u && ob.err == 0u && seq_is(oa, T, step + 1u) &&
                     seq_is(ob, T, step + 1u);
            }
            ok = ok && kp::p2p_1wg_opt_p29_launches_for_test() == 3u;
            if (!ok) std::fprintf(stderr, "  FAIL p29 P2P 5-call chain T=%u wire=%d\n", T, int(wire));
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // (d) [P23] trailing L2 warm-up blocks (MAGNETO_Q4_DEC_MHC_P2P_P23 = 1 with l2_warm set): P29 == legacy, warm counter both
    {
        constexpr uint32_t T    = 4u;
        const RankIo       r{gpu.dev.get(), gpu.st};
        DeviceBuffer       warm = dalloc(64u << 10);
        NormOut            out[2];
        uint64_t           wc[2] = {0u, 0u}, pc[2] = {0u, 0u};
        for (const int p29 : {0, 1}) {
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            pin_shard(p29);
            kp::p2p_set_dec_mhc_p2p_p23_override_for_test(1);
            kp::p2p_reset_dec_mhc_p2p_p23_warm_launches_for_test();
            kp::p2p_reset_1wg_opt_p29_launches_for_test();
            const NormBufs         b = make_norm_bufs(r, c, 0u, T, 0);
            kp::P2PHcWriteNormArgs a = norm_args(b, T, true, true);
            a.l2_warm0               = warm.dev_ptr();
            a.l2_warm0_bytes         = 64u << 10;
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a));
            CHECK_OK(gpu.st->synchronize());
            wc[p29]  = kp::p2p_dec_mhc_p2p_p23_warm_launches_for_test();
            pc[p29]  = kp::p2p_1wg_opt_p29_launches_for_test();
            out[p29] = read_norm(r, st, b, T);
            kp::p2p_set_dec_mhc_p2p_p23_override_for_test(0);
        }
        const bool ok = same_norm(out[1], out[0]) && out[0].err == 0u && out[1].err == 0u && done_zero(out[1]) && wc[0] == 1u &&
                        wc[1] == 1u && pc[0] == 0u && pc[1] == 1u && seq_is(out[1], T, 1u);
        if (!ok) std::fprintf(stderr, "  FAIL p29 P2P P23 warm-up (warm=%llu/%llu)\n", static_cast<unsigned long long>(wc[0]),
                              static_cast<unsigned long long>(wc[1]));
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29] P2P loopback (T = 1/2/4/8/12/16 x wire x round: P29 == legacy shard, rows_exact, 5-call chain, P23 warm): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

bool p2p_graph_test(const NormCase& c) {
    bool all_ok = true;
    for (const uint32_t T : {4u, 16u}) {
        const bool            wire = (T == 16u);
        const bool            rnd  = (T == 16u);
        const RankIo          r{gpu.dev.get(), gpu.st};
        kp::P2PAllReduceState st = make_loopback_state();
        const NormBufs        b  = make_norm_bufs(r, c, 0u, T, 0);
        pin_shard(1);
        kp::p2p_reset_1wg_opt_p29_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, norm_args(b, T, wire, rnd)));
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = exec != nullptr && exec->valid() && kp::p2p_1wg_opt_p29_launches_for_test() == 1u;
        for (uint32_t rep = 0u; rep < 3u && exec != nullptr && exec->valid(); ++rep) {
            const uint32_t row0 = rep * 2u;  // different tokens every replay (row0 + T <= kTmax for T <= 4; T = 16 reuses row 0)
            const uint32_t r0   = (row0 + T <= kTmax) ? row0 : 0u;
            rup(r, b.x, c.x0.data() + size_t(r0) * kH, size_t(T) * kH);
            rup(r, b.h, c.h.data() + size_t(r0) * kRow, size_t(T) * kRow);
            rup(r, b.inj, c.inj.data() + size_t(r0) * kHc, size_t(T) * kHc);
            CHECK_OK(gpu.st->memset_async(b.hn.view(), 0xFFu, uint64_t(T) * kRow * 4u));
            CHECK_OK(gpu.st->memset_async(b.done.view(), 0x5Au, kp::kP2PDoneBytes));
            CHECK_OK(gpu.st->launch_graph(*exec));
            CHECK_OK(gpu.st->synchronize());
            const NormOut g = read_norm(r, st, b, T);
            // eager legacy reference on a fresh state with the same inputs
            kp::P2PAllReduceState sref = make_loopback_state();
            const NormBufs        bref = make_norm_bufs(r, c, r0, T, 0);
            pin_shard(0);
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, sref, norm_args(bref, T, wire, rnd)));
            CHECK_OK(gpu.st->synchronize());
            pin_shard(1);
            const NormOut e    = read_norm(r, sref, bref, T);
            const bool    same = same_norm(g, e) && g.err == 0u && e.err == 0u && done_zero(g) && seq_is(g, T, rep + 1u);
            if (!same) std::fprintf(stderr, "  FAIL p29 P2P graph T=%u replay %u != eager legacy\n", T, rep);
            ok = ok && same;
        }
        ok = ok && kp::p2p_1wg_opt_p29_launches_for_test() == 1u;  // replays never bump the host counter
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29] P2P HipGraph (loopback, T = 4 F32 / 16 BF16 + round, capture P29 + 3 replays == eager legacy): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// Two ranks (s0 rank 0 on r0, s1 rank 1 on r1): per (T, wire, round) the rank modes {L, L}, {P, P}, {P, L}, {L, P} after one joint
// reset; every mode must give rank0 == rank1 == the {L, L} pair bit for bit, err == 0 and seq == calls. `allow_serialized` (one GPU):
// a rank-0 timeout with a clean rank 1 means the GPU serialized the two streams -> WARN, reset, *skipped = true.
bool p2p_two_rank_test(const NormCase& c, const RankIo& r0, const RankIo& r1, kp::P2PAllReduceState& s0,
                       kp::P2PAllReduceState& s1, bool allow_serialized, const char* what, bool* skipped) {
    constexpr int kModes[4][2] = {{0, 0}, {1, 1}, {1, 0}, {0, 1}};
    bool          all_ok       = true;
    *skipped                   = false;
    for (const uint32_t T : kTs) {
        for (const bool wire : {false, true}) {
            for (const bool rnd : {false, true}) {
                CHECK_OK(kp::p2p_allreduce_reset(*r0.st, s0, *r1.st, s1));
                NormOut ref;
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    const NormBufs b0 = make_norm_bufs(r0, c, 0u, T, 0);
                    const NormBufs b1 = make_norm_bufs(r1, c, 0u, T, 1);
                    kp::p2p_reset_1wg_opt_p29_launches_for_test();
                    pin_shard(kModes[mi][0]);
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r0.st, s0, norm_args(b0, T, wire, rnd)));
                    pin_shard(kModes[mi][1]);
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r1.st, s1, norm_args(b1, T, wire, rnd)));
                    CHECK_OK(r0.st->synchronize());
                    CHECK_OK(r1.st->synchronize());
                    const uint64_t cnt = kp::p2p_1wg_opt_p29_launches_for_test();
                    const NormOut  o0  = read_norm(r0, s0, b0, T);
                    const NormOut  o1  = read_norm(r1, s1, b1, T);
                    if (allow_serialized && o0.err == kp::kP2PErrSpinTimeout && o1.err == 0u) {
                        std::printf("  [WARN] p29 %s: streams serialized on one GPU (rank 0 timed out, rank 1 completed); "
                                    "two-rank coverage skipped\n",
                                    what);
                        CHECK_OK(kp::p2p_allreduce_reset(*r0.st, s0, *r1.st, s1));
                        *skipped = true;
                        return all_ok;
                    }
                    const uint64_t want = uint64_t(kModes[mi][0]) + uint64_t(kModes[mi][1]);
                    bool ok = o0.err == 0u && o1.err == 0u && same_norm(o0, o1) && done_zero(o0) && done_zero(o1) &&
                              seq_is(o0, T, mi + 1u) && seq_is(o1, T, mi + 1u) && cnt == want;
                    if (mi == 0u) {
                        ref = o0;
                    } else {
                        ok = ok && same_norm(o0, ref);
                    }
                    if (!ok) {
                        std::fprintf(stderr,
                                     "  FAIL p29 %s T=%u wire=%d round=%d modes={%d,%d}: r0==r1=%d ==ref=%d err=%u/%u cnt=%llu\n",
                                     what, T, int(wire), int(rnd), kModes[mi][0], kModes[mi][1], int(same_norm(o0, o1)),
                                     int(same_norm(o0, ref)), o0.err, o1.err, static_cast<unsigned long long>(cnt));
                    }
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
        }
    }
    return all_ok;
}

bool p2p_ranks_test(const NormCase& c) {
    bool all_ok = true;
    // (a) two ranks on ONE GPU (rank 1 on the transfer stream)
    {
        const RankIo          r0{gpu.dev.get(), gpu.st};
        const RankIo          r1{gpu.dev.get(), &gpu.dev->transfer_stream()};
        kp::P2PAllReduceState s0, s1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &s0));
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 1, uint64_t(kTmax) * kH * 4u, 1u, &s1));
        CHECK_OK(kp::p2p_allreduce_connect(s0, s1));
        s0.spin_limit = kSpin;
        s1.spin_limit = kSpin;
        bool       skipped = false;
        const bool ok      = p2p_two_rank_test(c, r0, r1, s0, s1, true, "two-rank (one GPU)", &skipped);
        CHECK_OK(r1.st->synchronize());
        std::printf("  [p29] P2P two ranks on one GPU (modes LL/PP/PL/LP, rank0 == rank1 == legacy): %s\n",
                    skipped ? "SKIPPED (serialized streams)" : (ok ? "PASS" : "FAIL"));
        all_ok = all_ok && ok;
    }
    // (b) real dual-GPU ranks (only when a second GPU with P2P in both directions is visible)
    std::unique_ptr<HipDevice> dev1;
    const Status               cs = HipDevice::create(1, 16ULL << 20, &dev1);
    CHECK_OK(gpu.dev->set_current());
    if (!cs.ok() || dev1 == nullptr) {
        std::printf("  [p29] P2P dual-GPU ranks: SKIPPED (< 2 HIP devices: %s)\n", cs.message.c_str());
        return all_ok;
    }
    const int32_t id0 = gpu.dev->caps().device_id;
    const int32_t id1 = dev1->caps().device_id;
    bool          c01 = false, c10 = false;
    CHECK_OK(gpu.dev->can_access_peer(id1, &c01));
    CHECK_OK(dev1->can_access_peer(id0, &c10));
    if (!c01 || !c10) {
        std::printf("  [p29] P2P dual-GPU ranks: SKIPPED (P2P unavailable 0->1 %d, 1->0 %d)\n", int(c01), int(c10));
        CHECK_OK(gpu.dev->set_current());
        return all_ok;
    }
    CHECK_OK(gpu.dev->enable_peer_access(id1));
    CHECK_OK(dev1->enable_peer_access(id0));
    {
        const RankIo          r0{gpu.dev.get(), gpu.st};
        const RankIo          r1{dev1.get(), &dev1->compute_stream()};
        kp::P2PAllReduceState s0, s1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &s0));
        CHECK_OK(kp::p2p_allreduce_create(*dev1, 1, uint64_t(kTmax) * kH * 4u, 1u, &s1));
        CHECK_OK(kp::p2p_allreduce_connect(s0, s1));
        s0.spin_limit = kSpin;
        s1.spin_limit = kSpin;
        bool skipped  = false;
        bool ok       = p2p_two_rank_test(c, r0, r1, s0, s1, false, "dual-GPU", &skipped);

        // paired single-device HipGraphs (P29 on both ranks), 3 replays == the eager legacy pair on the same states
        constexpr uint32_t T = 8u;
        CHECK_OK(kp::p2p_allreduce_reset(*r0.st, s0, *r1.st, s1));
        const NormBufs b0 = make_norm_bufs(r0, c, 0u, T, 0);
        const NormBufs b1 = make_norm_bufs(r1, c, 0u, T, 1);
        pin_shard(1);
        kp::p2p_reset_1wg_opt_p29_launches_for_test();
        std::unique_ptr<HipGraphExec> g0, g1;
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(r0.st->begin_capture());
        CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r0.st, s0, norm_args(b0, T, true, false)));
        CHECK_OK(r0.st->end_capture(&g0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(r1.st->begin_capture());
        CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r1.st, s1, norm_args(b1, T, true, false)));
        CHECK_OK(r1.st->end_capture(&g1));
        CHECK_OK(gpu.dev->set_current());
        const bool graphs = g0 != nullptr && g1 != nullptr && g0->valid() && g1->valid();
        ok                = ok && graphs && kp::p2p_1wg_opt_p29_launches_for_test() == 2u;
        uint64_t calls    = 0u;
        for (uint32_t rep = 0u; rep < 3u && graphs; ++rep) {
            const uint32_t row0 = rep * 2u;
            const auto     load = [&]() {
                rup(r0, b0.x, c.x0.data() + size_t(row0) * kH, size_t(T) * kH);
                rup(r1, b1.x, c.x1.data() + size_t(row0) * kH, size_t(T) * kH);
                rup(r0, b0.h, c.h.data() + size_t(row0) * kRow, size_t(T) * kRow);
                rup(r1, b1.h, c.h.data() + size_t(row0) * kRow, size_t(T) * kRow);
            };
            load();
            CHECK_OK(r0.st->launch_graph(*g0));
            CHECK_OK(r1.st->launch_graph(*g1));
            CHECK_OK(r0.st->synchronize());
            CHECK_OK(r1.st->synchronize());
            ++calls;
            const NormOut gr0 = read_norm(r0, s0, b0, T);
            const NormOut gr1 = read_norm(r1, s1, b1, T);
            load();
            pin_shard(0);
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r0.st, s0, norm_args(b0, T, true, false)));
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r1.st, s1, norm_args(b1, T, true, false)));
            CHECK_OK(r0.st->synchronize());
            CHECK_OK(r1.st->synchronize());
            pin_shard(1);
            ++calls;
            const NormOut er0  = read_norm(r0, s0, b0, T);
            const bool    same = gr0.err == 0u && gr1.err == 0u && er0.err == 0u && same_norm(gr0, gr1) && same_norm(gr0, er0) &&
                              seq_is(er0, T, calls);
            if (!same) std::fprintf(stderr, "  FAIL p29 dual-GPU paired graph replay %u\n", rep);
            ok = ok && same;
        }
        ok = ok && kp::p2p_1wg_opt_p29_launches_for_test() == 2u;
        CHECK(ok);
        std::printf("  [p29] P2P dual-GPU ranks (modes LL/PP/PL/LP + paired HipGraphs, rank0 == rank1 == legacy): %s\n",
                    ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    CHECK_OK(gpu.dev->set_current());
    return all_ok;
}

// ================================================================================================================ 3. DFLASH
constexpr uint32_t kMs[] = {1u, 4u, 8u, 9u, 12u, 16u};

constexpr uint32_t pad16(uint32_t M) noexcept { return (M + 15u) / 16u * 16u; }

void reset_df_counters() {
    mq::q4_dflash_reset_q4_opt_p29_launches_for_test();
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
}

// Q4_0 / Q8_0 [N, K] weight quantized on the GPU from random BF16.
struct QW {
    DeviceBuffer w, s;
    uint32_t     N = 0, K = 0, bits = 4;
};

QW make_qw(Rng& rg, uint32_t N, uint32_t K, uint32_t bits) {
    QW q;
    q.N              = N;
    q.K              = K;
    q.bits           = bits;
    DeviceBuffer wbf = dup(rand_bf16(rg, size_t(N) * K, 0.05));
    q.w              = dalloc(bits == 4u ? uint64_t(N) * K / 2u : uint64_t(N) * K);
    q.s              = dalloc(uint64_t(N) * (K / 32u) * 2u);
    void* const   hs = gpu.st->native_handle();
    const int32_t rc = bits == 4u ? dq8::launch_quantize_weight_q4_0(hs, wbf.dev_ptr(), q.w.dev_ptr(), q.s.dev_ptr(), N, K)
                                  : dq8::launch_quantize_weight_q8_0(hs, wbf.dev_ptr(), q.w.dev_ptr(), q.s.dev_ptr(), N, K);
    CHECK(rc == 0);
    sync();
    return q;
}

// BF16 [M, K] rows: row 0 random, row 1 zero (M >= 2: d == 0 guard), row 2 all negative (M >= 4), last row x 4096 (M >= 3).
std::vector<uint16_t> edge_rows(Rng& rg, uint32_t M, uint32_t K) {
    std::vector<uint16_t> x = rand_bf16(rg, size_t(M) * K, 1.0);
    if (M >= 2u) {
        for (uint32_t c = 0u; c < K; ++c) x[size_t(1u) * K + c] = uint16_t(0u);
    }
    if (M >= 4u) {
        for (uint32_t c = 0u; c < K; ++c) x[size_t(2u) * K + c] = f2b(-std::fabs(b2f(x[size_t(2u) * K + c])));
    }
    if (M >= 3u) {
        for (uint32_t c = 0u; c < K; ++c) x[size_t(M - 1u) * K + c] = f2b(b2f(x[size_t(M - 1u) * K + c]) * 4096.0f);
    }
    return x;
}

// BF16 input rows + their Q8_0 activation block ([Mpad, K] int8, [Mpad / 16][K / 32][16] f32, padded rows zero).
struct Act {
    std::vector<uint16_t> hx;
    DeviceBuffer          x, a8, as;
    uint32_t              M = 0, K = 0;
};

Act make_act_from(const std::vector<uint16_t>& hx, uint32_t M, uint32_t K) {
    Act a;
    a.hx = hx;
    a.M  = M;
    a.K  = K;
    a.x  = dup(hx);
    a.a8 = dalloc(uint64_t(pad16(M)) * K);
    a.as = dalloc(uint64_t(pad16(M)) * (K / 32u) * 4u);
    CHECK(dq8::launch_quantize_act_q8_0(gpu.st->native_handle(), a.x.dev_ptr(), a.a8.dev_ptr(), a.as.dev_ptr(), M, K) == 0);
    sync();
    return a;
}

Act make_act(Rng& rg, uint32_t M, uint32_t K) { return make_act_from(edge_rows(rg, M, K), M, K); }

DeviceBuffer poisoned(uint64_t bytes) {
    DeviceBuffer b = dalloc(bytes, false);
    CHECK_OK(gpu.st->memset_async(b.view(), 0xA5u, bytes));
    return b;
}

std::vector<uint8_t> bytes_of(const DeviceBuffer& b, uint64_t n) { return dl<uint8_t>(b.view(), size_t(n)); }

bool all_a5(const std::vector<uint8_t>& v, size_t from) {
    for (size_t i = from; i < v.size(); ++i) {
        if (v[i] != 0xA5u) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- LINEAR
struct LinRun {
    std::vector<uint8_t> out;  // [Mpad, N] BF16 (rows >= M must stay 0xA5)
    uint64_t             p29 = 0, p27 = 0;
};

// via_p29: k_dflash_p29::launch_linear_q4_0_p29 with the P29 knob `p29`, else the legacy k_dflash_q8::launch_linear_q4_0.
LinRun run_linear(const QW& w, const Act& a, int p29, bool via_p29) {
    void* const    hs = gpu.st->native_handle();
    const uint64_t ob = uint64_t(pad16(a.M)) * w.N * 2u;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(p29);
    reset_df_counters();
    DeviceBuffer  o  = poisoned(ob);
    const int32_t rc = via_p29 ? d29::launch_linear_q4_0_p29(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(),
                                                             o.dev_ptr(), a.M, w.N, w.K)
                               : dq8::launch_linear_q4_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(),
                                                         o.dev_ptr(), a.M, w.N, w.K);
    CHECK(rc == 0);
    sync();
    LinRun r;
    r.p29 = mq::q4_dflash_q4_opt_p29_launches_for_test();
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    r.out = bytes_of(o, ob);
    return r;
}

bool linear_test(Rng& rg) {
    struct Shape {
        uint32_t    N, K;
        const char* name;
    };
    const Shape shapes[] = {{2048u, 10240u, "fc"},  {2560u, 2048u, "qkv"},      {2048u, 2048u, "o"},
                            {2048u, 6144u, "down"}, {4096u, 2048u, "kW4"},      {64u, 512u, "1sb"},
                            {80u, 1536u, "3sb"}};
    bool all_ok = true;
    for (const Shape& sh : shapes) {
        const QW w = make_qw(rg, sh.N, sh.K, 4u);
        for (const uint32_t M : kMs) {
            const Act      a       = make_act(rg, M, sh.K);
            const size_t   valid   = size_t(M) * sh.N * 2u;
            const uint64_t applies = (M <= d29::kP29MaxM) ? 1u : 0u;
            const LinRun   ref     = run_linear(w, a, 0, false);
            const LinRun   off     = run_linear(w, a, 0, true);
            const LinRun   on      = run_linear(w, a, 1, true);
            const LinRun   leg_on  = run_linear(w, a, 1, false);  // the legacy entry never consults the P29 knob
            const bool     ok      = off.out == ref.out && on.out == ref.out && leg_on.out == ref.out && all_a5(on.out, valid) &&
                            ref.p29 == 0u && off.p29 == 0u && leg_on.p29 == 0u && on.p29 == applies && ref.p27 == 1u &&
                            off.p27 == 1u && on.p27 == 1u;
            if (!ok) {
                std::fprintf(stderr, "  FAIL p29 LINEAR %s N=%u K=%u M=%u: off=%d on=%d tail=%d cnt p29=%llu p27=%llu\n", sh.name,
                             sh.N, sh.K, M, int(off.out == ref.out), int(on.out == ref.out), int(all_a5(on.out, valid)),
                             static_cast<unsigned long long>(on.p29), static_cast<unsigned long long>(on.p27));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }
    // rows_exact: every row of an M = 8 P29 launch == an M = 1 P29 launch on that row alone (o_proj and down shapes).
    for (const uint32_t K : {2048u, 6144u}) {
        const QW     w    = make_qw(rg, 2048u, K, 4u);
        const Act    a8r  = make_act(rg, 8u, K);
        const LinRun full = run_linear(w, a8r, 1, true);
        bool         ok   = full.p29 == 1u;
        for (const uint32_t r : {0u, 1u, 2u, 7u}) {
            const std::vector<uint16_t> row(a8r.hx.begin() + std::ptrdiff_t(size_t(r) * K),
                                            a8r.hx.begin() + std::ptrdiff_t(size_t(r + 1u) * K));
            const Act    a1  = make_act_from(row, 1u, K);
            const LinRun one = run_linear(w, a1, 1, true);
            ok = ok && std::memcmp(one.out.data(), full.out.data() + size_t(r) * 2048u * 2u, size_t(2048u) * 2u) == 0;
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29 LINEAR rows_exact K=%u\n", K);
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29] LINEAR (fc/qkv/o/down + kW4/1sb/3sb x M = 1/4/8 P29, 9/12/16 fallback, sentinel, rows_exact): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------- SWIGLU
struct GuRun {
    std::vector<uint8_t> q, s;  // [Mpad, I] int8, [Mpad / 16][I / 32][16] f32
    uint64_t             p29 = 0, p27 = 0;
};

GuRun run_swiglu(const QW& w, const Act& a, int p29, bool via_p29) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t I   = w.N / 2u;
    const uint64_t ab  = uint64_t(pad16(a.M)) * I;
    const uint64_t asb = uint64_t(pad16(a.M)) * (I / 32u) * 4u;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(p29);
    reset_df_counters();
    DeviceBuffer  oq = poisoned(ab);
    DeviceBuffer  os = poisoned(asb);
    const int32_t rc = via_p29 ? d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(),
                                                                      w.s.dev_ptr(), oq.dev_ptr(), os.dev_ptr(), a.M, I, w.K)
                               : dq8::launch_swiglu_gu_q4_0_to_q8(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(),
                                                                  w.s.dev_ptr(), oq.dev_ptr(), os.dev_ptr(), a.M, I, w.K);
    CHECK(rc == 0);
    sync();
    GuRun r;
    r.p29 = mq::q4_dflash_q4_opt_p29_launches_for_test();
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    r.q   = bytes_of(oq, ab);
    r.s   = bytes_of(os, asb);
    return r;
}

bool swiglu_test(Rng& rg) {
    struct Shape {
        uint32_t I, K;
    };
    const Shape shapes[] = {{6144u, 2048u}, {4096u, 2048u}, {96u, 512u}, {160u, 1536u}, {2048u, 2048u}};
    bool        all_ok   = true;
    for (const Shape& sh : shapes) {
        const QW w = make_qw(rg, 2u * sh.I, sh.K, 4u);
        for (const uint32_t M : kMs) {
            const Act      a       = make_act(rg, M, sh.K);
            const uint64_t applies = d29::p29_swiglu_applies(M, sh.I, sh.K) ? 1u : 0u;
            const GuRun    ref     = run_swiglu(w, a, 0, false);
            const GuRun    off     = run_swiglu(w, a, 0, true);
            const GuRun    on      = run_swiglu(w, a, 1, true);
            const bool     eq      = off.q == ref.q && off.s == ref.s && on.q == ref.q && on.s == ref.s;
            const bool     cnt     = ref.p29 == 0u && off.p29 == 0u && on.p29 == applies && off.p27 == ref.p27 && on.p27 == ref.p27;
            if (!(eq && cnt)) {
                std::fprintf(stderr, "  FAIL p29 SWIGLU I=%u K=%u M=%u: off=%d on=%d cnt=%d (p29=%llu)\n", sh.I, sh.K, M,
                             int(off.q == ref.q && off.s == ref.s), int(on.q == ref.q && on.s == ref.s), int(cnt),
                             static_cast<unsigned long long>(on.p29));
            }
            CHECK(eq && cnt);
            all_ok = all_ok && eq && cnt;
        }
    }
    std::printf("  [p29] SWIGLU->Q8 (I = 6144/4096/96/160 kW 4 + 2048 kW 8 x M, padded rows, counters): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------- P21
struct ConvRun {
    std::vector<uint8_t> dyn, c, q, s;
    uint64_t             p29 = 0, p27 = 0, p21 = 0;
};

ConvRun run_p21(const QW& w, const Act& a, const DeviceBuffer& base_k, uint32_t G, uint32_t Kc, uint32_t seq_len, int p29) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t H   = a.K;
    const uint32_t M   = a.M;
    const uint32_t N   = d21::p21_kp_rows(G, Kc);
    const uint64_t db  = uint64_t(M) * N * 2u;
    const uint64_t cb  = uint64_t(M) * H * 2u;
    const uint64_t ab  = d21::p21_act_bytes(M, H);
    const uint64_t asb = d21::p21_act_scale_bytes(M, H);
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(p29);
    reset_df_counters();
    const uint64_t p21_0 = mq::q4_dflash_fuse_p21_launches_for_test();
    DeviceBuffer   dyn   = poisoned(db);
    DeviceBuffer   c     = poisoned(cb);
    DeviceBuffer   oq    = poisoned(ab);
    DeviceBuffer   os    = poisoned(asb);
    CHECK(d21::launch_dflash_kp_dyn_conv_q8_p21(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), w.bits,
                                                a.x.dev_ptr(), base_k.dev_ptr(), dyn.dev_ptr(), c.dev_ptr(), oq.dev_ptr(),
                                                os.dev_ptr(), M, H, G, Kc, seq_len) == 0);
    sync();
    ConvRun r;
    r.p29 = mq::q4_dflash_q4_opt_p29_launches_for_test();
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    r.p21 = mq::q4_dflash_fuse_p21_launches_for_test() - p21_0;
    r.dyn = bytes_of(dyn, db);
    r.c   = bytes_of(c, cb);
    r.q   = bytes_of(oq, ab);
    r.s   = bytes_of(os, asb);
    return r;
}

bool p21_test(Rng& rg) {
    struct Shape {
        uint32_t H, Kc, bits;
    };
    const Shape shapes[] = {{2048u, 2u, 4u}, {1024u, 1u, 4u}, {512u, 2u, 4u}, {2048u, 2u, 8u}};
    bool        all_ok   = true;
    for (const Shape& sh : shapes) {
        const uint32_t G = sh.H / 16u;
        CHECK(d21::p21_kp_dyn_conv_supported(8u, sh.H, G, sh.Kc, sh.bits));
        const QW     w      = make_qw(rg, d21::p21_kp_rows(G, sh.Kc), sh.H, sh.bits);
        DeviceBuffer base_k = dup(rand_bf16(rg, size_t(2u) * sh.Kc * sh.H, 0.25));
        for (const uint32_t M : kMs) {
            const Act a = make_act(rg, M, sh.H);
            for (const uint32_t seq_len : {M, 3u}) {
                const uint64_t q4      = (sh.bits == 4u) ? 1u : 0u;
                const uint64_t applies = (q4 != 0u && M <= d29::kP29MaxM) ? 1u : 0u;
                const ConvRun  off     = run_p21(w, a, base_k, G, sh.Kc, seq_len, 0);
                const ConvRun  on      = run_p21(w, a, base_k, G, sh.Kc, seq_len, 1);
                const bool     eq      = on.dyn == off.dyn && on.c == off.c && on.q == off.q && on.s == off.s;
                const bool     cnt     = off.p29 == 0u && on.p29 == applies && off.p27 == q4 && on.p27 == q4 && off.p21 == 1u &&
                                 on.p21 == 1u;
                if (!(eq && cnt)) {
                    std::fprintf(stderr, "  FAIL p29 P21 H=%u Kc=%u bits=%u M=%u seq_len=%u: dyn=%d c=%d q=%d s=%d cnt=%d\n", sh.H,
                                 sh.Kc, sh.bits, M, seq_len, int(on.dyn == off.dyn), int(on.c == off.c), int(on.q == off.q),
                                 int(on.s == off.s), int(cnt));
                }
                CHECK(eq && cnt);
                all_ok = all_ok && eq && cnt;
            }
        }
    }
    std::printf("  [p29] P21 kp + dyn_conv -> q8 (Q4_0 kW 8 / 4, K_conv 1 / 2, Q8_0 bypass, x M x seq_len, counters): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------- P22
constexpr uint32_t kNq        = 16u;
constexpr uint32_t kNkv       = 2u;
constexpr uint32_t kHd        = 128u;
constexpr uint32_t kCap       = 37u;  // >= max M (no intra-launch slot collision); wraps for pos0 + M > 37
constexpr uint32_t kPos0      = 30u;
constexpr uint32_t kQkvN      = (kNq + 2u * kNkv) * kHd;  // 2560
constexpr uint64_t kRingBytes = uint64_t(kCap) * kNkv * kHd * 2u;
constexpr float    kTheta     = 1.0e7f;

struct RingInit {
    std::vector<uint16_t> k, v;
};

struct QkvRun {
    std::vector<uint8_t> q, rk, rv, qkv;
    uint64_t             p29 = 0, p27 = 0, p22 = 0;
};

QkvRun run_p22(const QW& w, const Act& a, const DeviceBuffer& qn, const DeviceBuffer& kn, const RingInit& ri,
               const void* d_step, int p29) {
    void* const    hs = gpu.st->native_handle();
    const uint32_t M  = a.M;
    const uint64_t qb = uint64_t(M) * kNq * kHd * 2u;
    const uint64_t ob = uint64_t(M) * kQkvN * 2u;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(p29);
    reset_df_counters();
    const uint64_t p22_0 = mq::q4_dflash_fuse_p22_launches_for_test();
    DeviceBuffer   q     = poisoned(qb);
    DeviceBuffer   qkv   = poisoned(ob);
    DeviceBuffer   rk    = dup(ri.k);
    DeviceBuffer   rv    = dup(ri.v);
    CHECK(d22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), w.bits,
                                                  qn.dev_ptr(), kn.dev_ptr(), qkv.dev_ptr(), q.dev_ptr(), rk.dev_ptr(),
                                                  rv.dev_ptr(), M, w.K, kNq, kNkv, kHd, kCap, kPos0, kEps, kTheta, d_step) == 0);
    sync();
    QkvRun r;
    r.p29 = mq::q4_dflash_q4_opt_p29_launches_for_test();
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    r.p22 = mq::q4_dflash_fuse_p22_launches_for_test() - p22_0;
    r.q   = bytes_of(q, qb);
    r.qkv = bytes_of(qkv, ob);
    r.rk  = bytes_of(rk, kRingBytes);
    r.rv  = bytes_of(rv, kRingBytes);
    return r;
}

constexpr uint32_t kIngestLayers = 2u;

struct IngestRun {
    std::vector<uint8_t> rk[kIngestLayers], rv[kIngestLayers], kv[kIngestLayers];
    uint64_t             p29 = 0, p22 = 0;
};

IngestRun run_ingest(const QW (&w)[kIngestLayers], const Act& a, const DeviceBuffer (&kn)[kIngestLayers], const RingInit& ri,
                     int p29) {
    void* const    hs = gpu.st->native_handle();
    const uint32_t M  = a.M;
    const uint64_t ob = uint64_t(M) * 2u * kNkv * kHd * 2u;
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(p29);
    reset_df_counters();
    const uint64_t         p22_0 = mq::q4_dflash_fuse_p22_launches_for_test();
    DeviceBuffer           rk[kIngestLayers], rv[kIngestLayers], kv[kIngestLayers];
    d22::IngestKvLayersP22 il{};
    for (uint32_t l = 0u; l < kIngestLayers; ++l) {
        rk[l]                  = dup(ri.k);
        rv[l]                  = dup(ri.v);
        kv[l]                  = poisoned(ob);
        il.w_qkv[l]            = w[l].w.dev_ptr();
        il.w_qkv_scales_f16[l] = w[l].s.dev_ptr();
        il.k_norm_w_bf16[l]    = kn[l].dev_ptr();
        il.kv_k_ring[l]        = rk[l].dev_ptr();
        il.kv_v_ring[l]        = rv[l].dev_ptr();
        il.kv_out_bf16[l]      = kv[l].dev_ptr();
    }
    CHECK(d22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w[0].bits, il, kIngestLayers, M,
                                                               w[0].K, kNq, kNkv, kHd, kCap, kPos0, kEps, kTheta, nullptr) == 0);
    sync();
    IngestRun r;
    r.p29 = mq::q4_dflash_q4_opt_p29_launches_for_test();
    r.p22 = mq::q4_dflash_fuse_p22_launches_for_test() - p22_0;
    for (uint32_t l = 0u; l < kIngestLayers; ++l) {
        r.rk[l] = bytes_of(rk[l], kRingBytes);
        r.rv[l] = bytes_of(rv[l], kRingBytes);
        r.kv[l] = bytes_of(kv[l], ob);
    }
    return r;
}

bool p22_test(Rng& rg) {
    bool         all_ok = true;
    DeviceBuffer qn     = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    DeviceBuffer kn     = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    RingInit     ri;
    ri.k = rand_bf16(rg, size_t(kCap) * kNkv * kHd, 0.5);
    ri.v = rand_bf16(rg, size_t(kCap) * kNkv * kHd, 0.5);
    // device anchor (DFlashStepParamsDev: anchor_pos at offset 0): 33 -> rows 33.. wrap the 37-slot ring at M >= 5
    const std::vector<uint32_t> step_host = {33u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    DeviceBuffer                d_step    = dup(step_host);

    // (a) single-layer q|k|v + rope + ring
    struct Shape {
        uint32_t K, bits;
    };
    const Shape shapes[] = {{2048u, 4u}, {512u, 4u}, {1536u, 4u}, {2048u, 8u}};
    for (const Shape& sh : shapes) {
        CHECK(d22::p22_qkv_rope_supported(1u, sh.K, kNq, kNkv, kHd, kCap, sh.bits));
        const QW w = make_qw(rg, kQkvN, sh.K, sh.bits);
        for (const uint32_t M : kMs) {
            const Act      a       = make_act(rg, M, sh.K);
            const uint64_t q4      = (sh.bits == 4u) ? 1u : 0u;  // P27 for every M <= 16 (one M tile)
            const uint64_t applies = (q4 != 0u && M <= d29::kP29MaxM) ? 1u : 0u;
            for (const bool dev_anchor : {false, true}) {
                if (dev_anchor && sh.K != 2048u) continue;  // the device-anchor variant on the production shapes only
                const void*  ds   = dev_anchor ? d_step.dev_ptr() : nullptr;
                const QkvRun off  = run_p22(w, a, qn, kn, ri, ds, 0);
                const QkvRun on   = run_p22(w, a, qn, kn, ri, ds, 1);
                const bool   eq   = on.q == off.q && on.rk == off.rk && on.rv == off.rv && on.qkv == off.qkv;
                const bool   cnt  = off.p29 == 0u && on.p29 == applies && off.p27 == q4 && on.p27 == q4 && off.p22 == 1u &&
                                 on.p22 == 1u;
                if (!(eq && cnt)) {
                    std::fprintf(stderr, "  FAIL p29 P22 K=%u bits=%u M=%u anchor=%d: q=%d rk=%d rv=%d qkv=%d cnt=%d\n", sh.K,
                                 sh.bits, M, int(dev_anchor), int(on.q == off.q), int(on.rk == off.rk), int(on.rv == off.rv),
                                 int(on.qkv == off.qkv), int(cnt));
                }
                CHECK(eq && cnt);
                all_ok = all_ok && eq && cnt;
            }
        }
    }

    // (b) multi-layer ingest (k | v rows of each layer's full q|k|v matrix + K-norm + RoPE + rings): nqe == 0 workgroups only
    for (const uint32_t K : {2048u, 512u}) {
        const QW     w[kIngestLayers]   = {make_qw(rg, kQkvN, K, 4u), make_qw(rg, kQkvN, K, 4u)};
        const DeviceBuffer kns[kIngestLayers] = {dup(uni_bf16(rg, kHd, 0.5, 1.5)), dup(uni_bf16(rg, kHd, 0.5, 1.5))};
        for (const uint32_t M : kMs) {
            const Act       a   = make_act(rg, M, K);
            const IngestRun off = run_ingest(w, a, kns, ri, 0);
            const IngestRun on  = run_ingest(w, a, kns, ri, 1);
            bool            eq  = true;
            for (uint32_t l = 0u; l < kIngestLayers; ++l) eq = eq && on.rk[l] == off.rk[l] && on.rv[l] == off.rv[l] && on.kv[l] == off.kv[l];
            const uint64_t applies = (M <= d29::kP29MaxM) ? 1u : 0u;
            const bool     cnt     = off.p29 == 0u && on.p29 == applies && off.p22 == 1u && on.p22 == 1u;
            if (!(eq && cnt)) std::fprintf(stderr, "  FAIL p29 P22 ingest K=%u M=%u: eq=%d cnt=%d\n", K, M, int(eq), int(cnt));
            CHECK(eq && cnt);
            all_ok = all_ok && eq && cnt;
        }
    }
    std::printf("  [p29] P22 q|k|v + rope + ring (Q4_0 kW 8 / 4, Q8_0 bypass, wrapping ring, device anchor, 2-layer ingest, x M): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------- GRAPH + PRECEDENCE
bool df_graph_precedence_test(Rng& rg) {
    void* const        hs = gpu.st->native_handle();
    constexpr uint32_t M = 8u, H = 2048u, I = 6144u, G = H / 16u, Kc = 2u;
    const QW           wl  = make_qw(rg, H, H, 4u);
    const QW           wgu = make_qw(rg, 2u * I, H, 4u);
    const QW           wkp = make_qw(rg, d21::p21_kp_rows(G, Kc), H, 4u);
    const QW           wqk = make_qw(rg, kQkvN, H, 4u);
    const Act          a   = make_act(rg, M, H);
    DeviceBuffer       bk  = dup(rand_bf16(rg, size_t(2u) * Kc * H, 0.25));
    DeviceBuffer       qn  = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    DeviceBuffer       kn  = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    RingInit           ri;
    ri.k = rand_bf16(rg, size_t(kCap) * kNkv * kHd, 0.5);
    ri.v = rand_bf16(rg, size_t(kCap) * kNkv * kHd, 0.5);

    // Outputs (fixed addresses, re-poisoned before every run).
    const uint64_t lb = uint64_t(M) * H * 2u, gqb = uint64_t(pad16(M)) * I, gsb = uint64_t(pad16(M)) * (I / 32u) * 4u;
    const uint64_t db = uint64_t(M) * d21::p21_kp_rows(G, Kc) * 2u, cb = uint64_t(M) * H * 2u;
    const uint64_t cqb = d21::p21_act_bytes(M, H), csb = d21::p21_act_scale_bytes(M, H);
    const uint64_t qb = uint64_t(M) * kNq * kHd * 2u;
    DeviceBuffer   o_l = dalloc(lb, false), o_gq = dalloc(gqb, false), o_gs = dalloc(gsb, false);
    DeviceBuffer   o_d = dalloc(db, false), o_c = dalloc(cb, false), o_cq = dalloc(cqb, false), o_cs = dalloc(csb, false);
    DeviceBuffer   o_q = dalloc(qb, false), o_rk = dalloc(kRingBytes, false), o_rv = dalloc(kRingBytes, false);

    const auto reset = [&]() {
        CHECK_OK(gpu.st->memset_async(o_l.view(), 0xA5u, lb));
        CHECK_OK(gpu.st->memset_async(o_gq.view(), 0xA5u, gqb));
        CHECK_OK(gpu.st->memset_async(o_gs.view(), 0xA5u, gsb));
        CHECK_OK(gpu.st->memset_async(o_d.view(), 0xA5u, db));
        CHECK_OK(gpu.st->memset_async(o_c.view(), 0xA5u, cb));
        CHECK_OK(gpu.st->memset_async(o_cq.view(), 0xA5u, cqb));
        CHECK_OK(gpu.st->memset_async(o_cs.view(), 0xA5u, csb));
        CHECK_OK(gpu.st->memset_async(o_q.view(), 0xA5u, qb));
        upload_bytes(o_rk.view(), ri.k.data(), kRingBytes);
        upload_bytes(o_rv.view(), ri.v.data(), kRingBytes);
        sync();
    };
    // the coordinator's wiring: the P29 linear / swiglu entry points + the auto-routed P21 / P22 launchers
    const auto enqueue = [&]() {
        CHECK(d29::launch_linear_q4_0_p29(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wl.w.dev_ptr(), wl.s.dev_ptr(), o_l.dev_ptr(), M, H,
                                          H) == 0);
        CHECK(d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wgu.w.dev_ptr(), wgu.s.dev_ptr(),
                                                   o_gq.dev_ptr(), o_gs.dev_ptr(), M, I, H) == 0);
        CHECK(d21::launch_dflash_kp_dyn_conv_q8_p21(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wkp.w.dev_ptr(), wkp.s.dev_ptr(), 4u,
                                                    a.x.dev_ptr(), bk.dev_ptr(), o_d.dev_ptr(), o_c.dev_ptr(), o_cq.dev_ptr(),
                                                    o_cs.dev_ptr(), M, H, G, Kc, M) == 0);
        CHECK(d22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wqk.w.dev_ptr(), wqk.s.dev_ptr(), 4u,
                                                      qn.dev_ptr(), kn.dev_ptr(), nullptr, o_q.dev_ptr(), o_rk.dev_ptr(),
                                                      o_rv.dev_ptr(), M, H, kNq, kNkv, kHd, kCap, kPos0, kEps, kTheta,
                                                      nullptr) == 0);
    };
    const auto snap = [&]() {
        std::vector<std::vector<uint8_t>> s;
        s.push_back(bytes_of(o_l, lb));
        s.push_back(bytes_of(o_gq, gqb));
        s.push_back(bytes_of(o_gs, gsb));
        s.push_back(bytes_of(o_d, db));
        s.push_back(bytes_of(o_c, cb));
        s.push_back(bytes_of(o_cq, cqb));
        s.push_back(bytes_of(o_cs, csb));
        s.push_back(bytes_of(o_q, qb));
        s.push_back(bytes_of(o_rk, kRingBytes));
        s.push_back(bytes_of(o_rv, kRingBytes));
        return s;
    };

    // eager reference, P29 off
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(0);
    reset();
    enqueue();
    sync();
    const std::vector<std::vector<uint8_t>> ref = snap();

    // capture with P29 on: 4 P29 launches at capture, 3 replays == the eager P29 = 0 reference, replays never count
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(1);
    reset_df_counters();
    reset();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    enqueue();
    CHECK_OK(gpu.st->end_capture(&exec));
    bool ok = exec != nullptr && exec->valid() && mq::q4_dflash_q4_opt_p29_launches_for_test() == 4u;
    CHECK(ok);
    for (int rep = 0; rep < 3 && exec != nullptr && exec->valid(); ++rep) {
        reset();
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        const bool same = snap() == ref;
        if (!same) std::fprintf(stderr, "  FAIL p29 DF GRAPH replay %d != eager P29 = 0\n", rep);
        CHECK(same);
        ok = ok && same;
    }
    const bool cnt = mq::q4_dflash_q4_opt_p29_launches_for_test() == 4u;
    CHECK(cnt);
    ok = ok && cnt;

    // PRECEDENCE: (1) DF_KERN_P25 = 1 keeps its own kernels (P29 never fires, P25 counter 4); (2) DF_FUSE_P27 = 0 (P29 is nested in
    // the P27 decisions: never fires); (3) W13 = 1 (the P29 linear falls back; the others still run P29). Same bytes every time.
    {
        mq::qwen4_dflash_set_q4_opt_p29_override_for_test(1);
        mq::qwen4_dflash_set_kern_p25_override_for_test(1);
        reset_df_counters();
        mq::q4_dflash_reset_kern_p25_launches_for_test();
        reset();
        enqueue();
        sync();
        const bool p25 = snap() == ref && mq::q4_dflash_q4_opt_p29_launches_for_test() == 0u &&
                         mq::q4_dflash_kern_p25_launches_for_test() == 4u;
        mq::qwen4_dflash_set_kern_p25_override_for_test(0);

        mq::qwen4_dflash_set_fuse_p27_override_for_test(0);
        reset_df_counters();
        reset();
        enqueue();
        sync();
        const bool p27off = snap() == ref && mq::q4_dflash_q4_opt_p29_launches_for_test() == 0u &&
                            mq::q4_dflash_fuse_p27_launches_for_test() == 0u;
        mq::qwen4_dflash_set_fuse_p27_override_for_test(1);

        mq::qwen4_dflash_set_w13_override_for_test(1);
        reset_df_counters();
        reset();
        enqueue();
        sync();
        const bool w13 = snap() == ref && mq::q4_dflash_q4_opt_p29_launches_for_test() == 3u;
        mq::qwen4_dflash_set_w13_override_for_test(0);

        const bool prec = p25 && p27off && w13;
        if (!prec) std::fprintf(stderr, "  FAIL p29 DF PRECEDENCE p25=%d p27off=%d w13=%d\n", int(p25), int(p27off), int(w13));
        CHECK(prec);
        ok = ok && prec;
    }
    std::printf("  [p29] DF GRAPH (linear + swiglu + P21 + P22 captured at P29 = 1, 3 replays == eager off) + precedence: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace p29_test

// ==================================================================================================================== ENTRY
[[maybe_unused]] inline bool qwen4_p29_dflash_p2p_gpu_test() {
    namespace pt = p29_test;
    const pt::Guard guard;
    std::printf("[p29] MAGNETO_Q4_P2P_1WG_OPT_P29 (1wg shard) + MAGNETO_Q4_DF_Q4_OPT_P29 (DFlash2 Q4_0 M <= 8), 0-bit-diff vs legacy\n");
    Rng                rg(0x29DF2B2CULL);
    const pt::NormCase nc = pt::make_norm_case(rg);
    bool               ok = pt::knobs_test();
    ok                    = pt::p2p_loopback_test(nc) && ok;
    ok                    = pt::p2p_graph_test(nc) && ok;
    ok                    = pt::p2p_ranks_test(nc) && ok;
    ok                    = pt::linear_test(rg) && ok;
    ok                    = pt::swiglu_test(rg) && ok;
    ok                    = pt::p21_test(rg) && ok;
    ok                    = pt::p22_test(rg) && ok;
    ok                    = pt::df_graph_precedence_test(rg) && ok;
    std::printf("[p29] %s\n", ok ? "ALL PASS" : "FAILURES (see above)");
    return ok;
}
