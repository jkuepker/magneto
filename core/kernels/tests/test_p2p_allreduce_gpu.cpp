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
//
// Every state carries a bounded `spin_limit` and the process has a wall-clock watchdog, so a protocol
// bug fails the test instead of hanging a shared GPU.

#include "p2p_allreduce.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <cstdio>

#ifdef MAGNETO_ENABLE_HIP

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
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

constexpr uint64_t kTestSpinLimit   = 1ULL << 22;  // ~seconds of s_sleep(1) polling, then error-out
constexpr int      kWatchdogSeconds = 300;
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
}

// ---------------------------------------------------------------------------------------------------
// 4. Dual-GPU 2-rank P2P-BAR AllReduce (eager + paired single-device HipGraphs)
// ---------------------------------------------------------------------------------------------------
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
}

} // namespace

int main() {
    Watchdog wd(kWatchdogSeconds);

    std::unique_ptr<HipDevice> d0;
    const Status st = HipDevice::create(0, kPinnedCap, &d0);
    if (!st.ok() || !d0) {
        if (st.code == ErrorCode::HipError || st.code == ErrorCode::InvalidArgument ||
            st.code == ErrorCode::Unsupported) {
            std::printf("[SKIP] test_p2p_allreduce_gpu: no usable HIP device (%s)\n", st.message.c_str());
            return 0;
        }
        std::fprintf(stderr, "[FAIL] HipDevice::create(0): %s\n", st.message.c_str());
        return 1;
    }

    test_validation(*d0);
    test_loopback(*d0);
    test_two_rank_single_gpu(*d0);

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
