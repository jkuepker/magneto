// models/qwen4/tests/test_p27a_df_kern.inc -- [P27a] MAGNETO_Q4_DF_FUSE_P27: 0-bit-diff DFlash2 Q4_0 kernels (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there),
// AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `uni_bf16`,
// `CHECK`, `CHECK_OK`) and `#include "../src/qwen4_dflash.hpp"`. Like test_p25_w3_mhc_p2p.inc it closes / reopens that anonymous
// namespace to forward-declare the device-library hooks. Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p27a_df_kern.inc"   // after the last test_p2*.inc include, before the closing `} // namespace`
//     p27a_df_kern_gpu_test();           // in main(), after the last run_p2*_tests()
//
// Every override this file touches is pinned on entry and reset to -1 by an RAII Guard (W13 = 0 and DF_KERN_P25 = 0 are pinned
// so P27 = 0 is EXACTLY the Profile A kernel set: k_q4_linear<kW>, k_q4_swiglu_gu_q8_w14<kW>, k_p21_kp_dyn_conv_q8<kW, Q4>,
// k_p22_qkv_rope_ring<kW, Q4>). Same-process differential tests via the P27 override (0 = reference, mask = P27 kernels):
//   KNOBS.   override 0 / 1 / 7 / 2 / 20 / 32 / -5, mask decoding, env default (ON unless "0"), counter reset, constexpr predicates.
//   LINEAR.  launch_linear_q4_0, (N, K) in {(2048, 2048) kW 8, (4096, 2048) kW 4, (48, 2048) 3 tiles, (2048, 6144) down-like
//            6 superblocks / wave, (64, 512) 1 superblock / wave, (80, 1536) odd 3 superblocks / wave} x
//            M in {1, 4, 5, 6, 8, 12, 16, 17, 33}: P27 off == linear-only == all == W13 (bypass), byte for byte, rows past M
//            untouched (0xA5 sentinel up to Mpad), counters (P27 launches exactly when the linear bit is set and W13 is off);
//            rows_exact (every row of M = 16 == an M = 1 launch on that row alone).
//   SWIGLU.  launch_swiglu_gu_q4_0_to_q8, (I, K) in {(4096, 2048), (6144, 2048), (96, 512), (160, 1536)} (kW 4: P27) and
//            (2048, 2048) (kW 8: W14 kept) x M: P27 off == swiglu-only == all == linear-only (bypass) == the UNFUSED
//            launch_swiglu_gu_q4_0 + launch_quantize_act_q8_0 pair, on the full [Mpad, I] int8 block + [Mpad / 16][I / 32][16]
//            scales (zeroed padded rows); W14 counter +1 per call, P27 counter only when it applies.
//   P21.     launch_dflash_kp_dyn_conv_q8_p21, (H, K_conv, bits) in {(2048, 2, 4) kW 8, (1024, 1, 4) kW 8 / K_conv 1,
//            (512, 2, 4) kW 4, (2048, 2, 8) Q8_0 (P27 not applied)} x M: dyn_out, c_out, a8_out, a_scales_out byte-equal across
//            off / conv-only / all / qkv-only, P21 + P27 counters.
//   P22.     launch_dflash_qkv_rope_ring_q8_p22 (nq 16, nkv 2, hd 128, ring_cap 37, pos0 30: wrapping ring), K in {2048 (kW 8),
//            512 (kW 4), 1536 (kW 4)} Q4_0 + K 2048 Q8_0 x M: q_out, K / V rings (incl. untouched slots), qkv_out; and
//            launch_dflash_ingest_kv_rope_ring_layers_q8_p22 (2 layers, K 2048 / 512): rings + kv_out per layer; counters.
//   GRAPH.   linear + swiglu->q8 + P21 + P22 captured with P27 = all at M = 8 (counter +4 at capture), 3 replays after poisoning
//            every output == the eager P27 = 0 reference; replays never bump the counter. PRECEDENCE: DF_KERN_P25 override 1 with
//            P27 = all runs the 4 P25 kernels (P25 counter 4, P27 counter 0) with the same bytes.
//   (P22 P27 applies only for M <= 16; M = 17 / 33 assert the P22 fallback: P27 counter 0, same bytes.)
} // namespace

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_dflash_q8.hpp"

namespace magneto::qwen4 {
// Legacy DFlash knob hooks (defined in qwen4_dflash.hip; forward-declared verbatim, like test_p25_w3_mhc_p2p.inc).
void     qwen4_dflash_set_w13_override_for_test(int mode);
void     qwen4_dflash_set_kern_p25_override_for_test(int mode);
uint64_t q4_dflash_kern_p25_launches_for_test() noexcept;
void     q4_dflash_reset_kern_p25_launches_for_test() noexcept;
void     qwen4_dflash_set_fuse_q8_w14_override_for_test(int mode);
uint64_t q4_dflash_fuse_q8_w14_launches_for_test() noexcept;
} // namespace magneto::qwen4

namespace {
namespace p27a_test {

namespace mq  = ::magneto::qwen4;
namespace dq8 = ::magneto::qwen4::k_dflash_q8;
namespace d21 = ::magneto::qwen4::k_dflash_p21;
namespace d22 = ::magneto::qwen4::k_dflash_p22;
namespace d27 = ::magneto::qwen4::k_dflash_p27;

constexpr uint32_t kMs[] = {1u, 4u, 5u, 6u, 8u, 12u, 16u, 17u, 33u};
constexpr float    kEps   = 1e-6f;
constexpr float    kTheta = 1.0e7f;

constexpr uint32_t pad16(uint32_t M) noexcept { return (M + 15u) / 16u * 16u; }

// P27 override modes of the differential runs.
constexpr int kOff = 0;
constexpr int kAll = 1;

static_assert(d27::p27_mask_from_value(0) == 0u && d27::p27_mask_from_value(-3) == 0u, "<= 0 is off");
static_assert(d27::p27_mask_from_value(1) == d27::kP27All && d27::p27_mask_from_value(7) == d27::kP27All, "odd is all");
static_assert(d27::p27_mask_from_value(2) == d27::kP27Linear && d27::p27_mask_from_value(20) == (d27::kP27Swiglu | d27::kP27Qkv),
              "even values select bits");
static_assert(d27::p27_mask_from_value(32) == 0u, "unknown bits are ignored");
static_assert(d27::p27_swiglu_q8_applies(4096u, 2048u) && d27::p27_swiglu_q8_applies(96u, 512u) &&
                  !d27::p27_swiglu_q8_applies(2048u, 2048u) && !d27::p27_swiglu_q8_applies(100u, 512u) &&
                  !d27::p27_swiglu_q8_applies(4096u, 1000u),
              "P27 swiglu runs exactly for the launcher's kW = 4 shapes");

struct Guard {
    Guard() {
        mq::qwen4_dflash_set_w13_override_for_test(0);
        mq::qwen4_dflash_set_kern_p25_override_for_test(0);
        mq::qwen4_dflash_set_fuse_q8_w14_override_for_test(1);
    }
    ~Guard() {
        mq::qwen4_dflash_set_fuse_p27_override_for_test(-1);
        mq::qwen4_dflash_set_kern_p25_override_for_test(-1);
        mq::qwen4_dflash_set_w13_override_for_test(-1);
        mq::qwen4_dflash_set_fuse_q8_w14_override_for_test(-1);
    }
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
};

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

// BF16 [M, K] rows with edge cases. Row 0 is ALWAYS random (M = 1, the decode case, must exercise real arithmetic); row 1 all zero
// (d == 0 guard, M >= 2), row 2 all negative (M >= 4), the last row large-magnitude (x 4096, M >= 3).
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

// The BF16 input rows + their Q8_0 activation block ([Mpad, K] int8, [Mpad / 16][K / 32][16] f32, padded rows zero).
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

std::vector<uint8_t> bytes_of(DeviceBuffer& b, uint64_t n) { return dl<uint8_t>(b.view(), size_t(n)); }

bool all_a5(const std::vector<uint8_t>& v, size_t from) {
    for (size_t i = from; i < v.size(); ++i) {
        if (v[i] != 0xA5u) return false;
    }
    return true;
}

// ================================================================================================================ 1. KNOBS
bool knobs_test() {
    bool ok = true;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(0);
    ok = ok && mq::q4_dflash_fuse_p27_mask() == 0u && !mq::q4_dflash_fuse_p27_enabled() &&
         mq::qwen4_dflash_get_fuse_p27_override_for_test() == 0;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(1);
    ok = ok && mq::q4_dflash_fuse_p27_mask() == d27::kP27All && mq::q4_dflash_fuse_p27_enabled() &&
         mq::qwen4_dflash_get_fuse_p27_override_for_test() == 1;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(7);
    ok = ok && mq::q4_dflash_fuse_p27_mask() == d27::kP27All;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(2);
    ok = ok && mq::q4_dflash_fuse_p27_mask() == d27::kP27Linear;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(20);
    ok = ok && mq::q4_dflash_fuse_p27_mask() == (d27::kP27Swiglu | d27::kP27Qkv);
    mq::qwen4_dflash_set_fuse_p27_override_for_test(32);
    ok = ok && mq::q4_dflash_fuse_p27_mask() == 0u && !mq::q4_dflash_fuse_p27_enabled();
    mq::qwen4_dflash_set_fuse_p27_override_for_test(-5);
    const uint32_t expected = d27::p27_mask_from_env(std::getenv("MAGNETO_Q4_DF_FUSE_P27"));
    ok = ok && mq::qwen4_dflash_get_fuse_p27_override_for_test() == -1 && mq::q4_dflash_fuse_p27_mask() == expected;
    // env string decoding (the knob's single source of truth)
    ok = ok && d27::p27_mask_from_env(nullptr) == d27::kP27All && d27::p27_mask_from_env("") == d27::kP27All &&
         d27::p27_mask_from_env("0") == 0u && d27::p27_mask_from_env("08") == 0u && d27::p27_mask_from_env("1") == d27::kP27All &&
         d27::p27_mask_from_env("on") == d27::kP27All && d27::p27_mask_from_env("4") == d27::kP27Swiglu &&
         d27::p27_mask_from_env("18") == (d27::kP27Linear | d27::kP27Qkv) && d27::p27_mask_from_env("64") == 0u;
    mq::q4_dflash_fuse_p27_bump_launch_for_internal();
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    ok = ok && mq::q4_dflash_fuse_p27_launches_for_test() == 0u;
    CHECK(ok);
    std::printf("  [p27a] KNOBS (override 0/1/7/2/20/32/-5, mask decode, env default, counter reset): %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================================ 2. LINEAR
struct LinRun {
    std::vector<uint8_t> out;  // [Mpad, N] BF16 (rows >= M must stay 0xA5)
    uint64_t             p27 = 0;
};

LinRun run_linear(const QW& w, Act& a, int p27_mode, int w13) {
    void* const hs = gpu.st->native_handle();
    const uint64_t fb = uint64_t(pad16(a.M)) * w.N * 2u;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(p27_mode);
    mq::qwen4_dflash_set_w13_override_for_test(w13);
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    DeviceBuffer o = poisoned(fb);
    CHECK(dq8::launch_linear_q4_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), o.dev_ptr(), a.M, w.N, w.K) ==
          0);
    sync();
    LinRun r;
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    r.out = bytes_of(o, fb);
    mq::qwen4_dflash_set_w13_override_for_test(0);
    return r;
}

bool linear_test(Rng& rg) {
    struct Shape {
        uint32_t N, K;
    };
    const Shape shapes[] = {{2048u, 2048u}, {4096u, 2048u}, {48u, 2048u}, {2048u, 6144u}, {64u, 512u}, {80u, 1536u}};
    bool        all_ok   = true;
    for (const Shape& sh : shapes) {
        const QW w = make_qw(rg, sh.N, sh.K, 4u);
        for (const uint32_t M : kMs) {
            Act            a     = make_act(rg, M, sh.K);
            const size_t   valid = size_t(M) * sh.N * 2u;
            const LinRun   off   = run_linear(w, a, kOff, 0);
            const LinRun   lin   = run_linear(w, a, int(d27::kP27Linear), 0);
            const LinRun   all   = run_linear(w, a, kAll, 0);
            const LinRun   oth   = run_linear(w, a, int(d27::kP27Swiglu | d27::kP27Conv | d27::kP27Qkv), 0);
            const LinRun   w13   = run_linear(w, a, kAll, 1);
            const bool ok = lin.out == off.out && all.out == off.out && oth.out == off.out && w13.out == off.out &&
                            all_a5(all.out, valid) && off.p27 == 0u && lin.p27 == 1u && all.p27 == 1u && oth.p27 == 0u &&
                            w13.p27 == 0u;
            if (!ok) {
                std::fprintf(stderr, "  FAIL p27a LINEAR N=%u K=%u M=%u: lin=%d all=%d oth=%d w13=%d tail=%d cnt=(%llu,%llu,%llu,%llu,%llu)\n",
                             sh.N, sh.K, M, int(lin.out == off.out), int(all.out == off.out), int(oth.out == off.out),
                             int(w13.out == off.out), int(all_a5(all.out, valid)), (unsigned long long)off.p27,
                             (unsigned long long)lin.p27, (unsigned long long)all.p27, (unsigned long long)oth.p27,
                             (unsigned long long)w13.p27);
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }
    // rows_exact: every row of an M = 16 P27 launch == an M = 1 P27 launch on that row alone.
    {
        const QW     w    = make_qw(rg, 2048u, 2048u, 4u);
        Act          a16  = make_act(rg, 16u, 2048u);
        const LinRun full = run_linear(w, a16, kAll, 0);
        bool         ok   = true;
        for (const uint32_t r : {0u, 1u, 2u, 7u, 15u}) {
            const std::vector<uint16_t> row(a16.hx.begin() + size_t(r) * 2048u, a16.hx.begin() + size_t(r + 1u) * 2048u);
            Act                         a1  = make_act_from(row, 1u, 2048u);
            const LinRun                one = run_linear(w, a1, kAll, 0);
            ok = ok && std::memcmp(one.out.data(), full.out.data() + size_t(r) * 2048u * 2u, size_t(2048u) * 2u) == 0;
        }
        if (!ok) std::fprintf(stderr, "  FAIL p27a LINEAR rows_exact\n");
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p27a] LINEAR (6 shapes x M = 1/4/5/6/8/12/16/17/33, off == p27 == W13, sentinel, rows_exact): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 3. SWIGLU
struct GuRun {
    std::vector<uint8_t> q, s;  // [Mpad, I] int8, [Mpad / 16][I / 32][16] f32
    uint64_t             p27 = 0, w14 = 0;
};

GuRun run_swiglu_q8(const QW& w, Act& a, int p27_mode) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t I   = w.N / 2u;
    const uint64_t ab  = uint64_t(pad16(a.M)) * I;
    const uint64_t asb = uint64_t(pad16(a.M)) * (I / 32u) * 4u;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(p27_mode);
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    const uint64_t w14_0 = mq::q4_dflash_fuse_q8_w14_launches_for_test();
    DeviceBuffer   oq    = poisoned(ab);
    DeviceBuffer   os    = poisoned(asb);
    CHECK(dq8::launch_swiglu_gu_q4_0_to_q8(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), oq.dev_ptr(),
                                           os.dev_ptr(), a.M, I, w.K) == 0);
    sync();
    GuRun r;
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    r.w14 = mq::q4_dflash_fuse_q8_w14_launches_for_test() - w14_0;
    r.q   = bytes_of(oq, ab);
    r.s   = bytes_of(os, asb);
    return r;
}

// The unfused reference: BF16 gate|up|SwiGLU (legacy k_q4_swiglu_gu, W13 pinned 0) then launch_quantize_act_q8_0.
GuRun run_swiglu_unfused(const QW& w, Act& a) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t I   = w.N / 2u;
    const uint64_t ab  = uint64_t(pad16(a.M)) * I;
    const uint64_t asb = uint64_t(pad16(a.M)) * (I / 32u) * 4u;
    DeviceBuffer   mid = poisoned(uint64_t(a.M) * I * 2u);
    DeviceBuffer   oq  = poisoned(ab);
    DeviceBuffer   os  = poisoned(asb);
    CHECK(dq8::launch_swiglu_gu_q4_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), mid.dev_ptr(), a.M, I,
                                     w.K) == 0);
    CHECK(dq8::launch_quantize_act_q8_0(hs, mid.dev_ptr(), oq.dev_ptr(), os.dev_ptr(), a.M, I) == 0);
    sync();
    GuRun r;
    r.q = bytes_of(oq, ab);
    r.s = bytes_of(os, asb);
    return r;
}

bool swiglu_test(Rng& rg) {
    struct Shape {
        uint32_t I, K;
    };
    const Shape shapes[] = {{4096u, 2048u}, {6144u, 2048u}, {96u, 512u}, {160u, 1536u}, {2048u, 2048u}};
    bool        all_ok   = true;
    for (const Shape& sh : shapes) {
        const QW       w       = make_qw(rg, 2u * sh.I, sh.K, 4u);
        const uint64_t applies = d27::p27_swiglu_q8_applies(sh.I, sh.K) ? 1u : 0u;
        for (const uint32_t M : kMs) {
            Act         a   = make_act(rg, M, sh.K);
            const GuRun ref = run_swiglu_unfused(w, a);
            const GuRun off = run_swiglu_q8(w, a, kOff);
            const GuRun gu  = run_swiglu_q8(w, a, int(d27::kP27Swiglu));
            const GuRun all = run_swiglu_q8(w, a, kAll);
            const GuRun oth = run_swiglu_q8(w, a, int(d27::kP27Linear | d27::kP27Conv | d27::kP27Qkv));
            const bool  eq  = off.q == ref.q && off.s == ref.s && gu.q == ref.q && gu.s == ref.s && all.q == ref.q &&
                             all.s == ref.s && oth.q == ref.q && oth.s == ref.s;
            const bool cnt = off.p27 == 0u && gu.p27 == applies && all.p27 == applies && oth.p27 == 0u && off.w14 == 1u &&
                             gu.w14 == 1u && all.w14 == 1u && oth.w14 == 1u;
            if (!(eq && cnt)) {
                std::fprintf(stderr, "  FAIL p27a SWIGLU I=%u K=%u M=%u: eq=%d (off=%d gu=%d all=%d) cnt=%d\n", sh.I, sh.K, M,
                             int(eq), int(off.q == ref.q && off.s == ref.s), int(gu.q == ref.q && gu.s == ref.s),
                             int(all.q == ref.q && all.s == ref.s), int(cnt));
            }
            CHECK(eq && cnt);
            all_ok = all_ok && eq && cnt;
        }
    }
    std::printf("  [p27a] SWIGLU->Q8 (5 shapes x M, off == p27 == unfused swiglu + quant_act, padded rows, counters): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 4. P21
struct ConvRun {
    std::vector<uint8_t> dyn, c, q, s;
    uint64_t             p27 = 0, p21 = 0;
};

ConvRun run_p21(const QW& w, Act& a, DeviceBuffer& base_k, uint32_t G, uint32_t Kc, int p27_mode) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t H   = a.K;
    const uint32_t M   = a.M;
    const uint32_t N   = d21::p21_kp_rows(G, Kc);
    const uint64_t db  = uint64_t(M) * N * 2u;
    const uint64_t cb  = uint64_t(M) * H * 2u;
    const uint64_t ab  = d21::p21_act_bytes(M, H);
    const uint64_t asb = d21::p21_act_scale_bytes(M, H);
    mq::qwen4_dflash_set_fuse_p27_override_for_test(p27_mode);
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    const uint64_t p21_0 = mq::q4_dflash_fuse_p21_launches_for_test();
    DeviceBuffer   dyn   = poisoned(db);
    DeviceBuffer   c     = poisoned(cb);
    DeviceBuffer   oq    = poisoned(ab);
    DeviceBuffer   os    = poisoned(asb);
    CHECK(d21::launch_dflash_kp_dyn_conv_q8_p21(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), w.bits,
                                                a.x.dev_ptr(), base_k.dev_ptr(), dyn.dev_ptr(), c.dev_ptr(), oq.dev_ptr(),
                                                os.dev_ptr(), M, H, G, Kc, M) == 0);
    sync();
    ConvRun r;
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
        CHECK(d21::p21_kp_dyn_conv_supported(16u, sh.H, G, sh.Kc, sh.bits));
        const QW       w       = make_qw(rg, d21::p21_kp_rows(G, sh.Kc), sh.H, sh.bits);
        DeviceBuffer   base_k  = dup(rand_bf16(rg, size_t(2u) * sh.Kc * sh.H, 0.25));
        const uint64_t applies = sh.bits == 4u ? 1u : 0u;
        for (const uint32_t M : kMs) {
            Act           a   = make_act(rg, M, sh.H);
            const ConvRun off = run_p21(w, a, base_k, G, sh.Kc, kOff);
            const ConvRun cv  = run_p21(w, a, base_k, G, sh.Kc, int(d27::kP27Conv));
            const ConvRun all = run_p21(w, a, base_k, G, sh.Kc, kAll);
            const ConvRun oth = run_p21(w, a, base_k, G, sh.Kc, int(d27::kP27Linear | d27::kP27Swiglu | d27::kP27Qkv));
            const auto    same = [&](const ConvRun& r) { return r.dyn == off.dyn && r.c == off.c && r.q == off.q && r.s == off.s; };
            const bool    eq   = same(cv) && same(all) && same(oth);
            const bool    cnt  = off.p27 == 0u && cv.p27 == applies && all.p27 == applies && oth.p27 == 0u && off.p21 == 1u &&
                             cv.p21 == 1u && all.p21 == 1u && oth.p21 == 1u;
            if (!(eq && cnt)) {
                std::fprintf(stderr, "  FAIL p27a P21 H=%u Kc=%u bits=%u M=%u: cv=%d all=%d oth=%d cnt=%d\n", sh.H, sh.Kc, sh.bits,
                             M, int(same(cv)), int(same(all)), int(same(oth)), int(cnt));
            }
            CHECK(eq && cnt);
            all_ok = all_ok && eq && cnt;
        }
    }
    std::printf("  [p27a] P21 kp + dyn_conv -> q8 (Q4_0 kW 8 / 4, K_conv 1 / 2, Q8_0 bypass, x M, counters): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 5. P22
constexpr uint32_t kNq   = 16u;
constexpr uint32_t kNkv  = 2u;
constexpr uint32_t kHd   = 128u;
constexpr uint32_t kCap  = 37u;  // >= max M (no intra-launch slot collision), wraps for pos0 + M > 37
constexpr uint32_t kPos0 = 30u;
constexpr uint32_t kQkvN = (kNq + 2u * kNkv) * kHd;  // 2560
constexpr uint64_t kRingBytes = uint64_t(kCap) * kNkv * kHd * 2u;

struct QkvRun {
    std::vector<uint8_t> q, rk, rv, qkv;
    uint64_t             p27 = 0, p22 = 0;
};

struct RingInit {
    std::vector<uint16_t> k, v;
};

QkvRun run_p22(const QW& w, Act& a, DeviceBuffer& qn, DeviceBuffer& kn, const RingInit& ri, int p27_mode) {
    void* const    hs = gpu.st->native_handle();
    const uint32_t M  = a.M;
    const uint64_t qb = uint64_t(M) * kNq * kHd * 2u;
    const uint64_t ob = uint64_t(M) * kQkvN * 2u;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(p27_mode);
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    const uint64_t p22_0 = mq::q4_dflash_fuse_p22_launches_for_test();
    DeviceBuffer   q     = poisoned(qb);
    DeviceBuffer   qkv   = poisoned(ob);
    DeviceBuffer   rk    = dup(ri.k);
    DeviceBuffer   rv    = dup(ri.v);
    CHECK(d22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), w.bits,
                                                  qn.dev_ptr(), kn.dev_ptr(), qkv.dev_ptr(), q.dev_ptr(), rk.dev_ptr(),
                                                  rv.dev_ptr(), M, w.K, kNq, kNkv, kHd, kCap, kPos0, kEps, kTheta,
                                                  nullptr) == 0);
    sync();
    QkvRun r;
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
    uint64_t             p27 = 0, p22 = 0;
};

IngestRun run_ingest(const QW (&w)[kIngestLayers], Act& a, DeviceBuffer (&kn)[kIngestLayers], const RingInit& ri, int p27_mode) {
    void* const    hs = gpu.st->native_handle();
    const uint32_t M  = a.M;
    const uint64_t ob = uint64_t(M) * 2u * kNkv * kHd * 2u;
    mq::qwen4_dflash_set_fuse_p27_override_for_test(p27_mode);
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    const uint64_t          p22_0 = mq::q4_dflash_fuse_p22_launches_for_test();
    DeviceBuffer            rk[kIngestLayers], rv[kIngestLayers], kv[kIngestLayers];
    d22::IngestKvLayersP22  il{};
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
    CHECK(d22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w[0].bits, il, kIngestLayers,
                                                               M, w[0].K, kNq, kNkv, kHd, kCap, kPos0, kEps, kTheta,
                                                               nullptr) == 0);
    sync();
    IngestRun r;
    r.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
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

    // (a) single-layer q|k|v + rope + ring
    struct Shape {
        uint32_t K, bits;
    };
    const Shape shapes[] = {{2048u, 4u}, {512u, 4u}, {1536u, 4u}, {2048u, 8u}};
    for (const Shape& sh : shapes) {
        CHECK(d22::p22_qkv_rope_supported(1u, sh.K, kNq, kNkv, kHd, kCap, sh.bits));
        const QW w = make_qw(rg, kQkvN, sh.K, sh.bits);
        for (const uint32_t M : kMs) {
            const uint64_t applies = (sh.bits == 4u && M <= 16u) ? 1u : 0u;  // Q4_0, one M tile (gy == 1) only
            Act          a    = make_act(rg, M, sh.K);
            const QkvRun off  = run_p22(w, a, qn, kn, ri, kOff);
            const QkvRun qk   = run_p22(w, a, qn, kn, ri, int(d27::kP27Qkv));
            const QkvRun all  = run_p22(w, a, qn, kn, ri, kAll);
            const QkvRun oth  = run_p22(w, a, qn, kn, ri, int(d27::kP27Linear | d27::kP27Swiglu | d27::kP27Conv));
            const auto   same = [&](const QkvRun& r) { return r.q == off.q && r.rk == off.rk && r.rv == off.rv && r.qkv == off.qkv; };
            const bool   eq   = same(qk) && same(all) && same(oth);
            const bool   cnt  = off.p27 == 0u && qk.p27 == applies && all.p27 == applies && oth.p27 == 0u && off.p22 == 1u &&
                             qk.p22 == 1u && all.p22 == 1u && oth.p22 == 1u;
            if (!(eq && cnt)) {
                std::fprintf(stderr, "  FAIL p27a P22 K=%u bits=%u M=%u: qk=%d all=%d oth=%d cnt=%d\n", sh.K, sh.bits, M,
                             int(same(qk)), int(same(all)), int(same(oth)), int(cnt));
            }
            CHECK(eq && cnt);
            all_ok = all_ok && eq && cnt;
        }
    }

    // (b) multi-layer ingest (k | v rows of each layer's full q|k|v matrix + K-norm + RoPE + rings)
    for (const uint32_t K : {2048u, 512u}) {
        const QW     w[kIngestLayers]  = {make_qw(rg, kQkvN, K, 4u), make_qw(rg, kQkvN, K, 4u)};
        DeviceBuffer kns[kIngestLayers] = {dup(uni_bf16(rg, kHd, 0.5, 1.5)), dup(uni_bf16(rg, kHd, 0.5, 1.5))};
        for (const uint32_t M : kMs) {
            Act             a   = make_act(rg, M, K);
            const IngestRun off = run_ingest(w, a, kns, ri, kOff);
            const IngestRun on  = run_ingest(w, a, kns, ri, kAll);
            bool            eq  = true;
            for (uint32_t l = 0u; l < kIngestLayers; ++l) eq = eq && on.rk[l] == off.rk[l] && on.rv[l] == off.rv[l] && on.kv[l] == off.kv[l];
            const uint64_t applies = M <= 16u ? 1u : 0u;  // long prompt ingest (M > 16) keeps P22
            const bool     cnt     = off.p27 == 0u && on.p27 == applies && off.p22 == 1u && on.p22 == 1u;
            if (!(eq && cnt)) std::fprintf(stderr, "  FAIL p27a P22 ingest K=%u M=%u: eq=%d cnt=%d\n", K, M, int(eq), int(cnt));
            CHECK(eq && cnt);
            all_ok = all_ok && eq && cnt;
        }
    }
    std::printf("  [p27a] P22 q|k|v + rope + ring (Q4_0 kW 8 / 4, Q8_0 bypass, wrapping ring, 2-layer ingest, x M): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 6. GRAPH
bool graph_test(Rng& rg) {
    void* const    hs = gpu.st->native_handle();
    constexpr uint32_t M = 8u, H = 2048u, I = 4096u, G = H / 16u, Kc = 2u;
    const QW       wl  = make_qw(rg, H, H, 4u);
    const QW       wgu = make_qw(rg, 2u * I, H, 4u);
    const QW       wkp = make_qw(rg, d21::p21_kp_rows(G, Kc), H, 4u);
    const QW       wqk = make_qw(rg, kQkvN, H, 4u);
    Act            a   = make_act(rg, M, H);
    DeviceBuffer   bk  = dup(rand_bf16(rg, size_t(2u) * Kc * H, 0.25));
    DeviceBuffer   qn  = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    DeviceBuffer   kn  = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    RingInit       ri;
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
    const auto enqueue = [&]() {
        CHECK(dq8::launch_linear_q4_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wl.w.dev_ptr(), wl.s.dev_ptr(), o_l.dev_ptr(), M, H, H) ==
              0);
        CHECK(dq8::launch_swiglu_gu_q4_0_to_q8(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wgu.w.dev_ptr(), wgu.s.dev_ptr(),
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

    // eager reference, P27 off
    mq::qwen4_dflash_set_fuse_p27_override_for_test(kOff);
    reset();
    enqueue();
    sync();
    const std::vector<std::vector<uint8_t>> ref = snap();

    // capture with P27 = all
    mq::qwen4_dflash_set_fuse_p27_override_for_test(kAll);
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    reset();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    enqueue();
    CHECK_OK(gpu.st->end_capture(&exec));
    bool ok = exec != nullptr && exec->valid() && mq::q4_dflash_fuse_p27_launches_for_test() == 4u;
    CHECK(ok);
    for (int rep = 0; rep < 3 && exec != nullptr; ++rep) {
        reset();
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        const bool same = snap() == ref;
        if (!same) std::fprintf(stderr, "  FAIL p27a GRAPH replay %d != eager P27 = 0\n", rep);
        CHECK(same);
        ok = ok && same;
    }
    const bool cnt = mq::q4_dflash_fuse_p27_launches_for_test() == 4u;  // replays never bump the host counter
    CHECK(cnt);
    ok = ok && cnt;

    // Precedence: MAGNETO_Q4_DF_KERN_P25 (override 1) keeps its own kernels even with P27 = all; same bytes, no P27 launch.
    {
        mq::qwen4_dflash_set_kern_p25_override_for_test(1);
        mq::qwen4_dflash_set_fuse_p27_override_for_test(kAll);
        mq::q4_dflash_reset_fuse_p27_launches_for_test();
        mq::q4_dflash_reset_kern_p25_launches_for_test();
        reset();
        enqueue();
        sync();
        const bool prec = snap() == ref && mq::q4_dflash_fuse_p27_launches_for_test() == 0u &&
                          mq::q4_dflash_kern_p25_launches_for_test() == 4u;
        mq::qwen4_dflash_set_kern_p25_override_for_test(0);
        if (!prec) std::fprintf(stderr, "  FAIL p27a P25 precedence (P25 = 1, P27 = all)\n");
        CHECK(prec);
        ok = ok && prec;
    }
    std::printf("  [p27a] GRAPH (4 kernels captured at P27 = all, 3 replays == eager off) + P25 precedence: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace p27a_test

// ==================================================================================================================== ENTRY
[[maybe_unused]] inline void p27a_df_kern_gpu_test() {
    namespace pt = p27a_test;
    const pt::Guard guard;
    std::printf("[p27a] MAGNETO_Q4_DF_FUSE_P27 DFlash2 Q4_0 kernels (0-bit-diff vs Profile A: W13 = 0, DF_KERN_P25 = 0)\n");
    Rng  rg(0x27A0DF4BULL);
    bool ok = pt::knobs_test();
    ok      = pt::linear_test(rg) && ok;
    ok      = pt::swiglu_test(rg) && ok;
    ok      = pt::p21_test(rg) && ok;
    ok      = pt::p22_test(rg) && ok;
    ok      = pt::graph_test(rg) && ok;
    std::printf("[p27a] %s\n", ok ? "ALL PASS" : "FAILURES (see above)");
}
