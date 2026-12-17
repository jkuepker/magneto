// models/qwen4/tests/test_p24_w1_mhc.inc -- [P24-W1] mHC INT8 Class X decode (MAGNETO_Q4_MHC_DEC_I8_P24) + BM = 128 Class F W16
// prefill down (MAGNETO_Q4_MHC_PF_BM128_P24) (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (gpu, sync, dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, uni_bf16, CHECK, CHECK_OK, check_bits). It
// briefly CLOSES that anonymous namespace to (a) #include the standard headers it needs at FILE scope, (b) #include
// `../kernels/qwen4_mhc.hpp` and (c) forward-declare the qwen4 test hooks no header declares (verbatim copies of the definitions'
// signatures; repeating other .inc files' declarations is harmless), then reopens it. Wire it up (coordinator), 2 lines in
// test_qwen4_kernels_gpu.cpp:
//
//     #include "test_p24_w1_mhc.inc"   // after #include "test_p23_w4_fitq.inc", before the closing `} // namespace`
//     run_p24_w1_mhc_tests();          // in main(), after test_p23_w4_fitq() (every P20..P23 mHC override is back at -1 there)
//
// Every helper lives in the inner namespace `p24_w1_test`; EVERY override this file touches is reset to -1 by an RAII guard (also on
// early exit / failed CHECKs).
//
// Asserts:
//   KNOBS.  MAGNETO_Q4_MHC_DEC_I8_P24 / MAGNETO_Q4_MHC_PF_BM128_P24: override 0 / 1 / 5 / -1 (stored -1 / 0 / 1), getters, env default
//           (on unless the env is exactly "0"), counter resets.
//   ROUTE.  Class X decode pins (experimental P20 / P17 / DU64 / WMMA-exact / MT_WMMA / native w32 off, T1_VEC16 / X_MTILE / MT_OPT /
//           FUSE_WRITE_NORM = 1, every legacy decode-dispatch override at -1): per run (launch_hc_read, launch_hc_mixer,
//           launch_hc_write_read BF16 y and F32 y, launch_hc_norm_w32_x + launch_hc_read_from_hn) at T = 1 and 8: P24 = 1 -> +5 down /
//           +5 up enqueues, 0 -> +0, -1 -> +5 when the env default is on (and no opt-in legacy decode env), a legacy pin
//           (DEC_FAST_P22 override) at -1 -> +0 (yield), the same pin with P24 = 1 -> +5 (forced), DOWN_WMMA_P20 on -> +0 even when
//           forced, T = 17 -> +0.
//   ROWS.   P24 forced on: every row of a T = 2 / 4 / 5 / 8 / 15 / 16 call == that row launched alone at T = 1 (sdot4 kernels), bit for
//           bit, for dws / x / inj / hn (read), dws / x (mixer), h / x / inj / dws / hn (write_read, BF16 and F32 y), x / inj / dws
//           (norm_w32_x + read_from_hn), on pool rows that include an all-zero row (sc == 0 guard), a subnormal-residual row (tiny
//           activation scale), a large-magnitude row, an all-negative row and an outlier row; read == norm_w32_x + read_from_hn.
//   PREC.   P24 vs the FP32 SIMT dispatch (P24 = 0) at T = 1, 2, 4, 5, 8, 15, 16: hn / inj (every entry point) / post-write h
//           bit-identical, the all-zero row's dws / x bit-identical, nonfinite == 0, and rel_l2(dws), rel_l2(x) of every entry point:
//             * < 5e-3 on a well-conditioned pool (uniform residual rows, unit norm gains: chunk crest factor ~1.7, expected ~4e-3);
//             * < 2e-2 on the Gaussian pool with random norm gains + the edge rows (the outlier row excluded), the P20 parity bound.
//           (Per-128-chunk symmetric INT8 activations have an inherent relative error ~ (amax / rms) * 2.3e-3: ~6..8e-3 on Gaussian
//           activations; the measured values are printed.)
//   GRAPH.  P24 forced on, T = 1 and 8: write_read (F32 y) + mixer + norm_w32_x + read_from_hn captured once (+3 down / +3 up at
//           capture), 3 replays with fresh h / inj and 0xFF-poisoned workspaces / outputs == eager, bit for bit; replays never count.
//   PF128.  Class F W16 prefill pins: launch_hc_read_f / launch_hc_mixer_f / launch_hc_write_read_f (BF16 y and F32 y) at T = 128,
//           1024, 2049, 4096: BM128_P24 = 1 vs 0 with DOWN_OCC_P21 = 1 (T = 128 / 1024: bm32_w16, 2049: P21, 4096: bm64_w16) vs 0
//           (bm32_w16 / bm64_w16) and, at T = 2049, vs P21 + PF_MHC_P23 (kWPf): x / h / inj / r_inv / d bit-identical; BM128 counter
//           +1 per call at T >= 1024, +0 at T = 128 and with the knob off; the W16 pair counter +1 per call (the W16 path is reached).
//           Default routing (-1): +1 when the env default is on, +0 when a DOWN_OCC_P21 / PF_MHC_P23 override is pinned, +1 when forced.
//           Token-sliced Class F (launch_hc_read_f_tokens_p21, 3 unaligned slices of T = 2049) == unsliced, +1 BM128 per slice.
//           HipGraph: write_read_f (F32 y) at T = 2049 captured once (+1), 2 replays with fresh h / inj == eager BM128 = 0, bit for bit.
// Not covered here (needs tatooine): rocprofv3 timings, the ISA PRIV / VSP / SSP / VGPR audit of the five new kernels, end-to-end KL
// and T = 0 parity of the wired engine.

} // namespace
// Standard headers (FILE scope, idempotent if already included).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "../kernels/qwen4_mhc.hpp"
namespace magneto::qwen4 {
void     qwen4_hc_set_dec_w10_override_for_test(int mode);
void     qwen4_hc_set_dec_w12_override_for_test(int mode);
bool     q4_hc_dec_w12_enabled() noexcept;
bool     q4_hc_dec_w15_enabled() noexcept;
void     qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void     qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;
void     qwen4_hc_set_prefill_w8_override_for_test(int mode);
void     qwen4_hc_set_prefill_w10_override_for_test(int mode);
void     qwen4_hc_set_down_w12_override_for_test(int mode);
void     qwen4_hc_set_up_w13_override_for_test(int mode);
void     qwen4_hc_set_down_w13_override_for_test(int mode);
void     qwen4_hc_set_write_down_w14_override_for_test(int mode);
} // namespace magneto::qwen4
namespace {
namespace p24_w1_test {

constexpr size_t kH  = kQ4Hidden;     // 2048
constexpr size_t kHC = kQ4HcCount;    // 4
constexpr size_t kLR = kQ4HcLowrank;  // 256
constexpr size_t kN  = kHC * kH;      // 8192

// Decode pool (32 rows) edge rows.
constexpr uint32_t kPool       = 32u;
constexpr uint32_t kZeroRow    = 2u;   // all-zero residual: hn = 0 -> amax = 0 -> sc = 0 guard
constexpr uint32_t kTinyRow    = 5u;   // BF16 subnormal residual: tiny activation scale
constexpr uint32_t kBigRow     = 7u;   // |h| ~ 1e4
constexpr uint32_t kNegRow     = 11u;  // all-negative residual
constexpr uint32_t kOutlierRow = 13u;  // N(0, 1.5) row with one |h| = 3e4 element per stream

struct Guard {
    ~Guard() {
        set_mhc_dec_i8_p24_override(-1);
        set_mhc_pf_bm128_p24_override(-1);
        // Class X decode pins
        qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
        qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        qwen4_hc_set_du_64wg_p17_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(-1);
        hc_set_int8_direct_override_for_test(-1);
        hc_set_mt_wmma_override_for_test(-1);
        hc_set_t1_vec16_override_for_test(-1);
        hc_set_x_mtile_override_for_test(-1);
        hc_set_mt_opt_override_for_test(-1);
        hc_set_mt8_override_for_test(-1);
        hc_set_mt_wide_override_for_test(-1);
        hc_set_fuse_write_norm_override_for_test(-1);
        hc_set_norm_x_override_for_test(-1);
        qwen4_hc_set_dec_w10_override_for_test(-1);
        qwen4_hc_set_dec_w12_override_for_test(-1);
        qwen4_hc_set_dec_w15_override_for_test(-1);
        q4_set_hc_down_p18_override_for_test(-1);
        q4_set_hc_up_p18_override_for_test(-1);
        set_mhc_dec_occ_p21_override(-1);
        set_mhc_dec_fast_p22_override(-1);
        set_dec_mhc_p2p_p23_override(-1);
        // Class F prefill pins
        set_mhc_down_occ_p21_override(-1);
        set_pf_mhc_p23_override(-1);
        hc_set_prefill_1pass_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        qwen4_hc_set_prefill_w8_override_for_test(-1);
        qwen4_hc_set_prefill_w10_override_for_test(-1);
        qwen4_hc_set_up_w13_override_for_test(-1);
        qwen4_hc_set_down_w12_override_for_test(-1);
        qwen4_hc_set_down_w13_override_for_test(-1);
        qwen4_hc_set_write_down_w14_override_for_test(-1);
        qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
    }
};

// Production Class X decode: every experimental opt-in decode path off (they own the dispatch: P24 yields to them), the legacy default
// knobs on, every legacy decode-dispatch override at -1 (an explicit value is a "legacy pin" the env-default P24 yields to).
void pin_decode() {
    qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_mt_wmma_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(1);
    hc_set_mt_wide_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    qwen4_hc_set_dec_w10_override_for_test(-1);
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w15_override_for_test(-1);
    q4_set_hc_down_p18_override_for_test(-1);
    q4_set_hc_up_p18_override_for_test(-1);
    set_mhc_dec_occ_p21_override(-1);
    set_mhc_dec_fast_p22_override(-1);
    set_dec_mhc_p2p_p23_override(-1);
}

// Class F W16 prefill pins (== test_p23_w2_nonmoe.inc pin_prefill_w16 / test_p21_w3_mhc_p2p.inc pin_prefill(1)): T >= 64 reaches the
// W16 INT8 pair (hc_collapse_f_i8_w16).
void pin_prefill_w16() {
    hc_set_prefill_1pass_override_for_test(0);
    hc_set_up_bm64_override_for_test(1);
    hc_set_f16_wmma_override_for_test(1);
    hc_set_prefill_w7_override_for_test(1);
    qwen4_hc_set_prefill_w8_override_for_test(1);
    qwen4_hc_set_prefill_w10_override_for_test(1);
    qwen4_hc_set_up_w13_override_for_test(0);
    qwen4_hc_set_down_w12_override_for_test(0);
    qwen4_hc_set_down_w13_override_for_test(1);
    qwen4_hc_set_write_down_w14_override_for_test(1);
    qwen4_hc_set_prefill_i8_w16_override_for_test(1);
}

[[maybe_unused]] bool env_is(const char* name, const char* v) {
    const char* e = std::getenv(name);
    return e != nullptr && std::strcmp(e, v) == 0;
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Rows [ra, ra + n) of a (row length `len`) == rows [rb, rb + n) of b, bitwise.
template <class T>
bool same_rows(const std::vector<T>& a, size_t ra, const std::vector<T>& b, size_t rb, size_t n, size_t len) {
    if ((ra + n) * len > a.size() || (rb + n) * len > b.size()) return false;
    return n == 0u || std::memcmp(a.data() + ra * len, b.data() + rb * len, n * len * sizeof(T)) == 0;
}

// Every output buffer of the Class X decode entry points over T token rows.
struct DecOut {
    std::vector<uint16_t> x, xm, hw_b, xw_b, hw_f, xw_f, xh;
    std::vector<float>    hn, dws, inj, dwsm, injw_b, dwsw_b, hnw_b, injw_f, dwsw_f, hnw_f, injh, dwsh;
};

// Row r (of a T-row DecOut a) == row s of b, bitwise, for every buffer.
bool same_dec_row(const DecOut& a, size_t r, const DecOut& b, size_t s) {
    return same_rows(a.x, r, b.x, s, 1u, kH) && same_rows(a.xm, r, b.xm, s, 1u, kH) && same_rows(a.hw_b, r, b.hw_b, s, 1u, kN) &&
           same_rows(a.xw_b, r, b.xw_b, s, 1u, kH) && same_rows(a.hw_f, r, b.hw_f, s, 1u, kN) &&
           same_rows(a.xw_f, r, b.xw_f, s, 1u, kH) && same_rows(a.xh, r, b.xh, s, 1u, kH) &&
           same_rows(a.hn, r, b.hn, s, 1u, kN) && same_rows(a.dws, r, b.dws, s, 1u, kLR) &&
           same_rows(a.inj, r, b.inj, s, 1u, kHC) && same_rows(a.dwsm, r, b.dwsm, s, 1u, kLR) &&
           same_rows(a.injw_b, r, b.injw_b, s, 1u, kHC) && same_rows(a.dwsw_b, r, b.dwsw_b, s, 1u, kLR) &&
           same_rows(a.hnw_b, r, b.hnw_b, s, 1u, kN) && same_rows(a.injw_f, r, b.injw_f, s, 1u, kHC) &&
           same_rows(a.dwsw_f, r, b.dwsw_f, s, 1u, kLR) && same_rows(a.hnw_f, r, b.hnw_f, s, 1u, kN) &&
           same_rows(a.injh, r, b.injh, s, 1u, kHC) && same_rows(a.dwsh, r, b.dwsh, s, 1u, kLR);
}

// rel_l2 / nonfinite of got vs ref over the rows of [0, T) except `skip` (row index inside the call; >= T = none).
struct Diff {
    double rel       = 0.0;
    size_t nonfinite = 0;
};
Diff diff_f32(const std::vector<float>& got, const std::vector<float>& ref, size_t len, uint32_t T, uint32_t skip) {
    Diff   d;
    double num = 0.0, den = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        for (size_t i = 0; i < len; ++i) {
            const size_t k = size_t(t) * len + i;
            if (k >= got.size() || k >= ref.size()) break;
            const double x = double(got[k]), y = double(ref[k]);
            if (!std::isfinite(x) || !std::isfinite(y)) {
                ++d.nonfinite;
                continue;
            }
            if (t == skip) continue;
            num += (x - y) * (x - y);
            den += y * y;
        }
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}
Diff diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, size_t len, uint32_t T, uint32_t skip) {
    std::vector<float> g(got.size()), r(ref.size());
    for (size_t i = 0; i < got.size(); ++i) g[i] = b2f(got[i]);
    for (size_t i = 0; i < ref.size(); ++i) r[i] = b2f(ref[i]);
    return diff_f32(g, r, len, T, skip);
}

// Builds a production-shape HcWeights (BF16 weights + per-row INT8 shadows). unit_gain: norm_w == 0 (zero-centered gains 1 + 0).
struct HcBufs {
    DeviceBuffer nw, wd, wu, wi, wd_i8, wd_s, wu_i8, wu_s;
    HcWeights    hw;
};
void make_weights(Rng& rg, bool unit_gain, HcBufs& b) {
    const auto nw_b = unit_gain ? std::vector<uint16_t>(kN, uint16_t(0)) : uni_bf16(rg, kN, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, kLR * kN, 1.0 / std::sqrt(static_cast<double>(kN)));
    const auto wu_b = rand_bf16(rg, kN * kLR, 3.0 / std::sqrt(static_cast<double>(kLR)));
    const auto wi_b = rand_bf16(rg, kHC * kN, 3.0 / std::sqrt(static_cast<double>(kN)));
    b.nw    = dup(nw_b);
    b.wd    = dup(wd_b);
    b.wu    = dup(wu_b);
    b.wi    = dup(wi_b);
    b.wd_i8 = dalloc(kLR * kN);
    b.wd_s  = dalloc(kLR * 4u);
    b.wu_i8 = dalloc(kN * kLR);
    b.wu_s  = dalloc(kN * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wd.view(), b.wd_i8.view(), b.wd_s.view(), uint32_t(kLR), uint32_t(kN)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wu.view(), b.wu_i8.view(), b.wu_s.view(), uint32_t(kN), uint32_t(kLR)));
    sync();
    b.hw = HcWeights{b.nw.view(),    b.wd.view(),   b.wu.view(),    b.wi.view(),   b.wd_i8.view(), b.wd_s.view(),
                     b.wu_i8.view(), b.wu_s.view(), uint32_t(kH),   uint32_t(kHC), uint32_t(kLR)};
}

} // namespace p24_w1_test

// ==================================================================================================================== KNOBS
[[maybe_unused]] void p24w1_knobs_test() {
    namespace pt = p24_w1_test;
    bool ok = true;
    set_mhc_dec_i8_p24_override(0);
    ok = ok && !q4_mhc_dec_i8_p24_enabled() && get_mhc_dec_i8_p24_override() == 0;
    set_mhc_dec_i8_p24_override(5);
    ok = ok && q4_mhc_dec_i8_p24_enabled() && get_mhc_dec_i8_p24_override() == 1;
    set_mhc_dec_i8_p24_override(1);
    ok = ok && q4_mhc_dec_i8_p24_enabled() && get_mhc_dec_i8_p24_override() == 1;
    set_mhc_dec_i8_p24_override(-7);
    ok = ok && get_mhc_dec_i8_p24_override() == -1;
    const auto env_opt_in = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    };
    set_mhc_dec_i8_p24_override(-1);
    ok = ok && get_mhc_dec_i8_p24_override() == -1 &&
         q4_mhc_dec_i8_p24_enabled() == env_opt_in("MAGNETO_Q4_MHC_DEC_I8_P24");
    reset_mhc_dec_i8_p24_launches();
    ok = ok && get_mhc_dec_i8_p24_down_launches() == 0u && get_mhc_dec_i8_p24_up_launches() == 0u;

    set_mhc_pf_bm128_p24_override(0);
    ok = ok && !q4_mhc_pf_bm128_p24_enabled() && get_mhc_pf_bm128_p24_override() == 0;
    set_mhc_pf_bm128_p24_override(5);
    ok = ok && q4_mhc_pf_bm128_p24_enabled() && get_mhc_pf_bm128_p24_override() == 1;
    set_mhc_pf_bm128_p24_override(1);
    ok = ok && q4_mhc_pf_bm128_p24_enabled() && get_mhc_pf_bm128_p24_override() == 1;
    set_mhc_pf_bm128_p24_override(-1);
    ok = ok && get_mhc_pf_bm128_p24_override() == -1 &&
         q4_mhc_pf_bm128_p24_enabled() == env_opt_in("MAGNETO_Q4_MHC_PF_BM128_P24");
    reset_mhc_pf_bm128_p24_launches();
    ok = ok && get_mhc_pf_bm128_p24_launches() == 0u;
    CHECK(ok);
    std::printf("  knobs DEC_I8_P24 / PF_BM128_P24 (override -1 / 0 / 1 / 5, getters, env default off, counter reset): %s\n",
                ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== DECODE
[[maybe_unused]] void p24w1_decode_test(const HcWeights& hx, const HcWeights& hxu, Rng& rg) {
    namespace pt = p24_w1_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    using pt::kPool;

    // ---- input pools: Gaussian residual rows with the edge rows, and a well-conditioned uniform pool (rows 0..15) ----
    std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    for (size_t i = 0; i < kN; ++i) {
        hpool[size_t(pt::kZeroRow) * kN + i] = 0u;
        hpool[size_t(pt::kTinyRow) * kN + i] = static_cast<uint16_t>(((i & 1u) ? 0x8000u : 0u) | (1u + (i % 127u)));
        hpool[size_t(pt::kBigRow) * kN + i] =
            f2b(static_cast<float>((i & 1u) ? -1.0 : 1.0) * (1.0e4f + static_cast<float>(i % 97u) * 211.0f));
        hpool[size_t(pt::kNegRow) * kN + i] = static_cast<uint16_t>(hpool[size_t(pt::kNegRow) * kN + i] | 0x8000u);
    }
    for (size_t s = 0; s < kHC; ++s) hpool[size_t(pt::kOutlierRow) * kN + s * kH + 517u + 3u * s] = f2b(s & 1u ? -3.0e4f : 3.0e4f);
    const std::vector<uint16_t> upool = uni_bf16(rg, size_t(16) * kN, -1.0, 1.0);
    const std::vector<uint16_t> uybpool = uni_bf16(rg, size_t(16) * kH, -0.5, 0.5);
    std::vector<float>          injpool(size_t(kPool) * kHC), yfpool(size_t(kPool) * kH), uyfpool(size_t(16) * kH);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
    for (float& v : uyfpool) v = static_cast<float>(-0.5 + 1.0 * rg.uni());
    yfpool[size_t(9) * kH + 3] = 3.0e4f;
    yfpool[size_t(9) * kH + 4] = -2.5e-39f;  // F32 subnormal y
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);

    const auto slice16 = [](const std::vector<uint16_t>& p, size_t len, uint32_t r0, uint32_t T) {
        return std::vector<uint16_t>(p.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * len),
                                     p.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * len));
    };
    const auto slicef = [](const std::vector<float>& p, size_t len, uint32_t r0, uint32_t T) {
        return std::vector<float>(p.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * len),
                                  p.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * len));
    };

    // One run of every Class X decode entry point over pool rows [r0, r0 + T) on fresh, 0xFF-poisoned buffers. 5 down + 5 up
    // dispatches (read, mixer, write_read BF16 y, write_read F32 y, read_from_hn).
    const auto run_dec = [&](const HcWeights& w, const std::vector<uint16_t>& hp, const std::vector<uint16_t>& ybp,
                             const std::vector<float>& yfp, uint32_t r0, uint32_t T) {
        pt::DecOut     o;
        const auto     hrows    = slice16(hp, kN, r0, T);
        const auto     irows    = slicef(injpool, kHC, r0, T);
        const uint64_t wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
        const uint64_t xb = uint64_t(T) * kH * 2u, ib = uint64_t(T) * kHC * 4u;
        auto dh = dup(hrows), dx = dalloc(xb), dxm = dalloc(xb), dinj = dalloc(ib), ws = dalloc(wsb), wsm = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(wsm.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, xb));
        CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFFu, xb));
        CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, ib));
        CHECK_OK(launch_hc_read(*gpu.st, w, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(launch_hc_mixer(*gpu.st, w, dh.view(), dxm.view(), wsm.view(), T));
        sync();
        o.hn   = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        o.dws  = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        o.x    = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.inj  = dl<float>(dinj.view(), size_t(T) * kHC);
        o.xm   = dl<uint16_t>(dxm.view(), size_t(T) * kH);
        o.dwsm = dl<float>(wsm.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        for (const bool bf : {true, false}) {
            auto dh2 = dup(hrows), di2 = dup(irows), dx2 = dalloc(xb), ws2 = dalloc(wsb);
            auto dyb = dup(slice16(ybp, kH, r0, T));
            auto dyf = dup(slicef(yfp, kH, r0, T));
            CHECK_OK(gpu.st->memset_async(ws2.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dx2.view(), 0xFFu, xb));
            CHECK_OK(launch_hc_write_read(*gpu.st, w, dh2.view(), bf ? dyb.view() : dyf.view(), bf ? Q4DType::BF16 : Q4DType::F32,
                                          di2.view(), dx2.view(), ws2.view(), T));
            sync();
            (bf ? o.hw_b : o.hw_f)     = dl<uint16_t>(dh2.view(), size_t(T) * kN);
            (bf ? o.xw_b : o.xw_f)     = dl<uint16_t>(dx2.view(), size_t(T) * kH);
            (bf ? o.injw_b : o.injw_f) = dl<float>(di2.view(), size_t(T) * kHC);
            (bf ? o.hnw_b : o.hnw_f)   = dl<float>(ws2.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
            (bf ? o.dwsw_b : o.dwsw_f) = dl<float>(ws2.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        }
        {  // TP = 2 shape: hn from the reference norm, then the post-norm half (launch_down_x_i8 + launch_up_mix_x_i8<4>)
            auto dxh = dalloc(xb), dih = dalloc(ib), ws3 = dalloc(wsb);
            CHECK_OK(gpu.st->memset_async(ws3.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dxh.view(), 0xFFu, xb));
            CHECK_OK(gpu.st->memset_async(dih.view(), 0xFFu, ib));
            CHECK_OK(launch_hc_norm_w32_x(*gpu.st, w, dh.view(), ws3.view(), T));
            CHECK_OK(launch_hc_read_from_hn(*gpu.st, w, dxh.view(), dih.view(), ws3.view(), T));
            sync();
            o.xh   = dl<uint16_t>(dxh.view(), size_t(T) * kH);
            o.injh = dl<float>(dih.view(), size_t(T) * kHC);
            o.dwsh = dl<float>(ws3.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        }
        return o;
    };
    const auto all_finite = [](const pt::DecOut& o) {
        for (const auto* v : {&o.dws, &o.dwsm, &o.dwsw_b, &o.dwsw_f, &o.dwsh, &o.inj, &o.injw_b, &o.injw_f, &o.injh}) {
            for (const float f : *v) {
                if (!std::isfinite(f)) return false;
            }
        }
        for (const auto* v : {&o.x, &o.xm, &o.xw_b, &o.xw_f, &o.xh}) {
            for (const uint16_t b : *v) {
                if ((b & 0x7F80u) == 0x7F80u) return false;
            }
        }
        return true;
    };

    pt::pin_decode();
    // The env-default P24 is live unless the env disables it or an opt-in legacy decode env knob is set (P24 then yields).
    const bool dflt_on = q4_mhc_dec_i8_p24_enabled() && !q4_hc_dec_w12_enabled() && !q4_hc_dec_w15_enabled() &&
                         !q4_hc_up_p18_enabled();

    // ------------------------------------------------------------------------------------------------ ROUTE + counters
    {
        bool       all_ok = true;
        const auto count  = [&](int p24, uint32_t T, uint64_t want, const char* what) {
            set_mhc_dec_i8_p24_override(p24);
            reset_mhc_dec_i8_p24_launches();
            const pt::DecOut o  = run_dec(hx, hpool, ybpool, yfpool, 0u, T);
            const uint64_t   dn = get_mhc_dec_i8_p24_down_launches();
            const uint64_t   up = get_mhc_dec_i8_p24_up_launches();
            const bool       ok = dn == want && up == want && all_finite(o);
            if (!ok) {
                std::fprintf(stderr, "  FAIL p24w1 route %s T=%u p24=%d: down %llu up %llu (want %llu) finite %d\n", what, T, p24,
                             static_cast<unsigned long long>(dn), static_cast<unsigned long long>(up),
                             static_cast<unsigned long long>(want), int(all_finite(o)));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        };
        for (const uint32_t T : {1u, 8u}) {
            count(1, T, 5u, "forced");
            count(0, T, 0u, "off");
            count(-1, T, dflt_on ? 5u : 0u, "default");
            set_mhc_dec_fast_p22_override(1);  // a legacy decode pin: the env default yields, the forced knob does not
            count(-1, T, 0u, "default + DEC_FAST_P22 pin");
            count(1, T, 5u, "forced + DEC_FAST_P22 pin");
            set_mhc_dec_fast_p22_override(-1);
            set_dec_mhc_p2p_p23_override(0);
            count(-1, T, 0u, "default + DEC_MHC_P2P_P23 pin");
            set_dec_mhc_p2p_p23_override(-1);
            qwen4_mhc_set_down_wmma_p20_override_for_test(1);  // an opted-in experimental path always wins
            count(1, T, 0u, "forced + DOWN_WMMA_P20 on");
            qwen4_mhc_set_down_wmma_p20_override_for_test(0);
        }
        count(1, 17u, 0u, "forced T=17");
        set_mhc_dec_i8_p24_override(-1);
        std::printf("  P24 routing / counters (forced / off / default / legacy-pin yield / P20 precedence / T = 17): %s\n",
                    all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ ROWS: rows_exact
    {
        bool all_ok = true;
        set_mhc_dec_i8_p24_override(1);
        struct Case {
            uint32_t T, r0;
        };
        // r0 chosen so the calls cover the zero (2), tiny (5), large (7), all-negative (11) and outlier (13) rows.
        const Case cases[] = {{2u, 13u}, {4u, 4u}, {5u, 9u}, {8u, 2u}, {15u, 1u}, {16u, 0u}};
        for (const Case& c : cases) {
            const pt::DecOut full = run_dec(hx, hpool, ybpool, yfpool, c.r0, c.T);
            CHECK(all_finite(full));
            // launch_hc_read == launch_hc_norm_w32_x + launch_hc_read_from_hn (same hn -> same P24 down / up)
            const bool rd_ok = pt::same_bytes(full.x, full.xh) && pt::same_bytes(full.inj, full.injh) &&
                               pt::same_bytes(full.dws, full.dwsh);
            if (!rd_ok) std::fprintf(stderr, "  FAIL p24w1 read != norm_w32_x + read_from_hn T=%u\n", c.T);
            CHECK(rd_ok);
            all_ok = all_ok && rd_ok;
            for (uint32_t r = 0u; r < c.T; ++r) {
                const pt::DecOut one = run_dec(hx, hpool, ybpool, yfpool, c.r0 + r, 1u);
                const bool       ok  = pt::same_dec_row(one, 0u, full, r);
                if (!ok) std::fprintf(stderr, "  FAIL p24w1 rows_exact T=%u row %u (pool row %u) != T=1 launch\n", c.T, r, c.r0 + r);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        set_mhc_dec_i8_p24_override(-1);
        std::printf("  rows_exact: every row of T = 2 / 4 / 5 / 8 / 15 / 16 (iu8 WMMA) == T = 1 (sdot4), all entry points: %s\n",
                    all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ PREC: vs FP32 SIMT
    {
        bool   all_ok  = true;
        double worst_g = 0.0, worst_u = 0.0;
        for (const uint32_t T : {1u, 2u, 4u, 5u, 8u, 15u, 16u}) {
            for (const bool well : {false, true}) {
                const HcWeights&             w   = well ? hxu : hx;
                const std::vector<uint16_t>& hp  = well ? upool : hpool;
                const std::vector<uint16_t>& ybp = well ? uybpool : ybpool;
                const std::vector<float>&    yfp = well ? uyfpool : yfpool;
                set_mhc_dec_i8_p24_override(1);
                const pt::DecOut on = run_dec(w, hp, ybp, yfp, 0u, T);
                set_mhc_dec_i8_p24_override(0);
                const pt::DecOut ref = run_dec(w, hp, ybp, yfp, 0u, T);
                // Bit-exact: the norm, the F32 W_inj arithmetic and the post-write residual never depend on P24.
                const bool exact = pt::same_bytes(on.hn, ref.hn) && pt::same_bytes(on.inj, ref.inj) &&
                                   pt::same_bytes(on.injw_b, ref.injw_b) && pt::same_bytes(on.injw_f, ref.injw_f) &&
                                   pt::same_bytes(on.injh, ref.injh) && pt::same_bytes(on.hw_b, ref.hw_b) &&
                                   pt::same_bytes(on.hw_f, ref.hw_f) && pt::same_bytes(on.hnw_b, ref.hnw_b) &&
                                   pt::same_bytes(on.hnw_f, ref.hnw_f);
                // The all-zero residual row (read / mixer / read_from_hn): hn = 0 -> dws = silu(0) = 0, x = bf16(0) on both paths.
                bool zero_ok = true;
                if (!well && T > pt::kZeroRow) {
                    const size_t z = pt::kZeroRow;
                    zero_ok = pt::same_rows(on.x, z, ref.x, z, 1u, kH) && pt::same_rows(on.xm, z, ref.xm, z, 1u, kH) &&
                              pt::same_rows(on.xh, z, ref.xh, z, 1u, kH) && pt::same_rows(on.dws, z, ref.dws, z, 1u, kLR) &&
                              pt::same_rows(on.dwsm, z, ref.dwsm, z, 1u, kLR) && pt::same_rows(on.dwsh, z, ref.dwsh, z, 1u, kLR);
                }
                const uint32_t skip = well ? T : pt::kOutlierRow;  // the outlier row is excluded from the Gaussian-pool rel_l2
                const pt::Diff dd[5] = {pt::diff_f32(on.dws, ref.dws, kLR, T, skip), pt::diff_f32(on.dwsm, ref.dwsm, kLR, T, skip),
                                        pt::diff_f32(on.dwsw_b, ref.dwsw_b, kLR, T, skip),
                                        pt::diff_f32(on.dwsw_f, ref.dwsw_f, kLR, T, skip),
                                        pt::diff_f32(on.dwsh, ref.dwsh, kLR, T, skip)};
                const pt::Diff dx[5] = {pt::diff_bf16(on.x, ref.x, kH, T, skip), pt::diff_bf16(on.xm, ref.xm, kH, T, skip),
                                        pt::diff_bf16(on.xw_b, ref.xw_b, kH, T, skip),
                                        pt::diff_bf16(on.xw_f, ref.xw_f, kH, T, skip), pt::diff_bf16(on.xh, ref.xh, kH, T, skip)};
                const double bound = well ? 6e-3 : 2e-2;
                bool         tol   = all_finite(on);
                double       worst = 0.0;
                for (int i = 0; i < 5; ++i) {
                    tol   = tol && dd[i].nonfinite == 0u && dx[i].nonfinite == 0u && dd[i].rel < bound && dx[i].rel < bound;
                    worst = std::max(worst, std::max(dd[i].rel, dx[i].rel));
                }
                (well ? worst_u : worst_g) = std::max(well ? worst_u : worst_g, worst);
                std::printf("    P24 vs FP32 %s T=%2u: rel_l2 dws read/mixer/wr_b/wr_f/from_hn = %.2e %.2e %.2e %.2e %.2e, "
                            "x = %.2e %.2e %.2e %.2e %.2e (bound %.0e)\n",
                            well ? "well-conditioned" : "gaussian+edges  ", T, dd[0].rel, dd[1].rel, dd[2].rel, dd[3].rel,
                            dd[4].rel, dx[0].rel, dx[1].rel, dx[2].rel, dx[3].rel, dx[4].rel, bound);
                if (!exact || !zero_ok || !tol) {
                    std::fprintf(stderr, "  FAIL p24w1 precision %s T=%u: exact %d zero-row %d tolerance/finite %d\n",
                                 well ? "well" : "gauss", T, int(exact), int(zero_ok), int(tol));
                }
                CHECK(exact);
                CHECK(zero_ok);
                CHECK(tol);
                all_ok = all_ok && exact && zero_ok && tol;
            }
        }
        set_mhc_dec_i8_p24_override(-1);
        std::printf("  P24 vs FP32 SIMT (hn / inj / h / zero row bit-exact; worst rel_l2 well-conditioned %.2e < 6e-3, "
                    "gaussian+edges %.2e < 2e-2): %s\n",
                    worst_u, worst_g, all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ GRAPH
    {
        bool all_ok = true;
        set_mhc_dec_i8_p24_override(1);
        for (const uint32_t T : {1u, 8u}) {
            const uint32_t   r0    = 1u;
            const pt::DecOut eager = run_dec(hx, hpool, ybpool, yfpool, r0, T);
            const auto       hrows = slice16(hpool, kN, r0, T);
            const auto       irows = slicef(injpool, kHC, r0, T);
            const auto       yrows = slicef(yfpool, kH, r0, T);
            const uint64_t   wsb   = hc_write_read_workspace_bytes(T);
            const uint64_t   xb = uint64_t(T) * kH * 2u, ib = uint64_t(T) * kHC * 4u;
            auto dh = dup(hrows), di = dup(irows), dy = dup(yrows), dx = dalloc(xb);
            auto dhm = dup(hrows), dxm = dalloc(xb), dhh = dup(hrows), dxh = dalloc(xb), dih = dalloc(ib);
            auto ws = dalloc(wsb), wsm = dalloc(wsb), ws2 = dalloc(wsb);
            reset_mhc_dec_i8_p24_launches();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hx, dhm.view(), dxm.view(), wsm.view(), T));
            CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hx, dhh.view(), ws2.view(), T));
            CHECK_OK(launch_hc_read_from_hn(*gpu.st, hx, dxh.view(), dih.view(), ws2.view(), T));
            CHECK_OK(gpu.st->end_capture(&exec));
            const bool cap_ok = get_mhc_dec_i8_p24_down_launches() == 3u && get_mhc_dec_i8_p24_up_launches() == 3u &&
                                exec != nullptr && exec->valid();
            CHECK(cap_ok);
            all_ok = all_ok && cap_ok;
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 3; ++rep) {
                    upload_bytes(dh.view(), hrows.data(), hrows.size() * 2u);
                    upload_bytes(di.view(), irows.data(), irows.size() * 4u);
                    for (const DeviceView& v : {ws.view(), wsm.view(), ws2.view()}) CHECK_OK(gpu.st->memset_async(v, 0xFFu, wsb));
                    for (const DeviceView& v : {dx.view(), dxm.view(), dxh.view()}) CHECK_OK(gpu.st->memset_async(v, 0xFFu, xb));
                    CHECK_OK(gpu.st->memset_async(dih.view(), 0xFFu, ib));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const bool ok = pt::same_bytes(dl<uint16_t>(dh.view(), size_t(T) * kN), eager.hw_f) &&
                                    pt::same_bytes(dl<uint16_t>(dx.view(), size_t(T) * kH), eager.xw_f) &&
                                    pt::same_bytes(dl<float>(di.view(), size_t(T) * kHC), eager.injw_f) &&
                                    pt::same_bytes(dl<uint16_t>(dxm.view(), size_t(T) * kH), eager.xm) &&
                                    pt::same_bytes(dl<uint16_t>(dxh.view(), size_t(T) * kH), eager.xh) &&
                                    pt::same_bytes(dl<float>(dih.view(), size_t(T) * kHC), eager.injh);
                    if (!ok) std::fprintf(stderr, "  FAIL p24w1 decode graph T=%u replay %d != eager\n", T, rep);
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
            const bool rep_ok = get_mhc_dec_i8_p24_down_launches() == 3u && get_mhc_dec_i8_p24_up_launches() == 3u;
            CHECK(rep_ok);  // replays never count
            all_ok = all_ok && rep_ok;
        }
        set_mhc_dec_i8_p24_override(-1);
        std::printf("  P24 HipGraph (write_read F32 y + mixer + norm + read_from_hn, T = 1 / 8, 3 replays) == eager: %s\n",
                    all_ok ? "PASS" : "FAIL");
    }
}

// ==================================================================================================================== PF128
[[maybe_unused]] void p24w1_pf_bm128_test(const HcWeights& hw, Rng& rg) {
    namespace pt = p24_w1_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    HipBlasLtContext&           bl    = gpu.dev->blaslt();
    constexpr uint32_t          kPfPool = 4096u;
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPfPool) * kN, 1.5);
    std::vector<float>          injpool(size_t(kPfPool) * kHC), yfpool(size_t(kPfPool) * kH);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPfPool) * kH, 0.75);

    struct Out {
        std::vector<uint16_t> h, x;
        std::vector<float>    inj, rinv, d;
    };
    struct Bufs {
        DeviceBuffer h, x, inj, y, ws;
    };
    // kind: 0 read_f (inj), 1 mixer_f, 2 write_read_f BF16 y, 3 write_read_f F32 y.
    const auto make = [&](uint32_t T, int kind) {
        Bufs           b;
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        b.h   = dalloc(uint64_t(T) * kN * 2u, false);
        b.x   = dalloc(uint64_t(T) * kH * 2u, false);
        b.inj = dalloc(uint64_t(T) * kHC * 4u, false);
        b.y   = dalloc(uint64_t(T) * kH * 4u, false);
        b.ws  = dalloc(wsb, false);
        CHECK_OK(gpu.st->memset_async(b.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xFFu, wsb));
        sync();
        upload_bytes(b.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
        upload_bytes(b.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
        if (kind == 2) upload_bytes(b.y.view(), ybpool.data(), uint64_t(T) * kH * 2u);
        if (kind == 3) upload_bytes(b.y.view(), yfpool.data(), uint64_t(T) * kH * 4u);
        return b;
    };
    const auto enqueue = [&](const Bufs& b, uint32_t T, int kind) {
        const DeviceView hv = b.h.view(0, uint64_t(T) * kN * 2u), xv = b.x.view(0, uint64_t(T) * kH * 2u);
        const DeviceView iv = b.inj.view(0, uint64_t(T) * kHC * 4u);
        if (kind == 0) {
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, hv, xv, iv, b.ws.view(), T, kQ4RmsEps));
        } else if (kind == 1) {
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, hv, xv, b.ws.view(), T, kQ4RmsEps));
        } else {
            const bool bf = kind == 2;
            CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, hv, b.y.view(0, uint64_t(T) * kH * (bf ? 2u : 4u)),
                                            bf ? Q4DType::BF16 : Q4DType::F32, iv, xv, b.ws.view(), T, kQ4RmsEps));
        }
    };
    const auto collect = [&](const Bufs& b, uint32_t T, int kind) {
        Out            o;
        const uint64_t rb = q4_align256(uint64_t(T) * 16u);
        o.h               = dl<uint16_t>(b.h.view(0, uint64_t(T) * kN * 2u), size_t(T) * kN);
        o.x               = dl<uint16_t>(b.x.view(0, uint64_t(T) * kH * 2u), size_t(T) * kH);
        if (kind != 1) o.inj = dl<float>(b.inj.view(0, uint64_t(T) * kHC * 4u), size_t(T) * kHC);
        o.rinv = dl<float>(b.ws.view(0, uint64_t(T) * 16u), size_t(T) * 4u);
        o.d    = dl<float>(b.ws.view(rb, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        return o;
    };
    const auto same_out = [](const Out& a, const Out& b) {
        if (!pt::same_bytes(a.h, b.h) || !pt::same_bytes(a.x, b.x) || !pt::same_bytes(a.rinv, b.rinv) ||
            !pt::same_bytes(a.d, b.d) || a.inj.size() != b.inj.size()) {
            return false;
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.inj.size(); ++i) {
            const float x = a.inj[i], y = b.inj[i];
            if (!std::isfinite(x) || !std::isfinite(y)) return false;
            if (std::fabs(x - y) > 1e-5f) return false;
            const double d = double(x) - double(y);
            num += d * d;
            den += double(y) * double(y);
        }
        return std::sqrt(num / std::max(den, 1e-30)) <= 1e-6;
    };
    struct Run {
        Out      out;
        uint64_t bm128 = 0, w16 = 0;
    };
    // One eager call with the given BM128 / P21 / P23 overrides; returns the outputs and the BM128 / W16-pair counter deltas.
    const auto run_pf = [&](uint32_t T, int kind, int bm128, int p21, int p23) {
        set_mhc_pf_bm128_p24_override(bm128);
        set_mhc_down_occ_p21_override(p21);
        set_pf_mhc_p23_override(p23);
        Bufs b = make(T, kind);
        reset_mhc_pf_bm128_p24_launches();
        qwen4_hc_reset_w16_launches_for_test();
        enqueue(b, T, kind);
        sync();
        Run r;
        r.bm128 = get_mhc_pf_bm128_p24_launches();
        r.w16   = qwen4_hc_prefill_i8_w16_launches_for_test();
        r.out   = collect(b, T, kind);
        return r;
    };

    pt::pin_prefill_w16();
    bool all_ok = true;
    // ------------------------------------------------------------------------------------------------ BM128 == P21 / bm64 / bm32
    for (const uint32_t T : {128u, 1024u, 2049u, 4096u}) {
        const uint64_t want = T >= 1024u ? 1u : 0u;
        for (const int kind : {0, 1, 2, 3}) {
            const Run on   = run_pf(T, kind, 1, -1, -1);  // BM = 128 (T >= 1024)
            const Run ref1 = run_pf(T, kind, 0, 1, -1);   // knob off, P21 forced: bm32 (< 2048) / P21 (2049) / bm64 (4096)
            const Run ref0 = run_pf(T, kind, 0, 0, -1);   // knob off, P21 off: bm32 (< 2048) / bm64_w16 (>= 2048)
            bool      ok   = on.bm128 == want && ref1.bm128 == 0u && ref0.bm128 == 0u && on.w16 == 1u && ref1.w16 == 1u &&
                      ref0.w16 == 1u && same_out(on.out, ref1.out) && same_out(on.out, ref0.out);
            if (T == 2049u) {  // the P23 kWPf twin of the P21 slot
                const Run ref23 = run_pf(T, kind, 0, 1, 1);
                ok              = ok && ref23.bm128 == 0u && same_out(on.out, ref23.out);
            }
            if (!ok) {
                std::fprintf(stderr, "  FAIL p24w1 BM128 T=%u kind=%d: counters bm128 %llu/%llu/%llu (want %llu) w16 %llu/%llu/%llu, "
                                     "bits vs P21-forced %d vs P21-off %d\n",
                             T, kind, static_cast<unsigned long long>(on.bm128), static_cast<unsigned long long>(ref1.bm128),
                             static_cast<unsigned long long>(ref0.bm128), static_cast<unsigned long long>(want),
                             static_cast<unsigned long long>(on.w16), static_cast<unsigned long long>(ref1.w16),
                             static_cast<unsigned long long>(ref0.w16), int(same_out(on.out, ref1.out)),
                             int(same_out(on.out, ref0.out)));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }
    std::printf("  BM128_P24 == P21 / bm64_w16 / bm32_w16 / P23 kWPf (read_f / mixer_f / write_read_f BF16 + F32 y, "
                "T = 128 / 1024 / 2049 / 4096) + counters: %s\n",
                all_ok ? "PASS" : "FAIL");

    // ------------------------------------------------------------------------------------------------ default routing (-1)
    {
        const bool dflt = q4_mhc_pf_bm128_p24_enabled();  // override is -1 inside run_pf for these calls
        set_mhc_pf_bm128_p24_override(-1);
        const bool dflt_known = q4_mhc_pf_bm128_p24_enabled();
        const Run  d0         = run_pf(1024u, 0, -1, -1, -1);
        const Run  d1         = run_pf(1024u, 0, -1, 1, -1);  // DOWN_OCC_P21 pinned: yield
        const Run  d2         = run_pf(1024u, 0, -1, -1, 0);  // PF_MHC_P23 pinned: yield
        const Run  d3         = run_pf(1024u, 0, 1, 1, 0);    // forced: wins over both pins
        const bool ok = d0.bm128 == (dflt_known ? 1u : 0u) && d1.bm128 == 0u && d2.bm128 == 0u && d3.bm128 == 1u &&
                        same_out(d0.out, d1.out) && same_out(d0.out, d2.out) && same_out(d0.out, d3.out);
        (void)dflt;
        if (!ok) {
            std::fprintf(stderr, "  FAIL p24w1 BM128 default routing: %llu %llu %llu %llu\n",
                         static_cast<unsigned long long>(d0.bm128), static_cast<unsigned long long>(d1.bm128),
                         static_cast<unsigned long long>(d2.bm128), static_cast<unsigned long long>(d3.bm128));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
        std::printf("  BM128_P24 default routing (env default %s, yields to P21 / P23 pins, forced wins): %s\n",
                    dflt_known ? "on" : "off", ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ SLICE (token-sliced Class F)
    {
        const uint32_t T   = 2049u;
        const Run      ref = run_pf(T, 0, 1, -1, -1);
        set_mhc_pf_bm128_p24_override(1);
        set_mhc_down_occ_p21_override(-1);
        set_pf_mhc_p23_override(-1);
        Bufs             b  = make(T, 0);
        const DeviceView hv = b.h.view(0, uint64_t(T) * kN * 2u), xv = b.x.view(0, uint64_t(T) * kH * 2u);
        const DeviceView iv = b.inj.view(0, uint64_t(T) * kHC * 4u);
        const uint32_t   cuts[4] = {0u, 700u, 1500u, T};
        bool             sup     = true;
        reset_mhc_pf_bm128_p24_launches();
        for (int si = 0; si < 3; ++si) {
            const uint32_t off = cuts[si], cnt = cuts[si + 1] - cuts[si];
            sup = sup && hc_read_f_tokens_p21_supported(hw, hv, xv, &iv, b.ws.view(), T, off, cnt);
            CHECK_OK(launch_hc_read_f_tokens_p21(*gpu.st, hw, hv, xv, &iv, b.ws.view(), T, off, cnt, kQ4RmsEps));
        }
        sync();
        const Out  got = collect(b, T, 0);
        const bool ok  = sup && get_mhc_pf_bm128_p24_launches() == 3u && same_out(got, ref.out);
        if (!ok) {
            std::fprintf(stderr, "  FAIL p24w1 BM128 slices: supported %d counter %llu bits %d\n", int(sup),
                         static_cast<unsigned long long>(get_mhc_pf_bm128_p24_launches()), int(same_out(got, ref.out)));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
        std::printf("  BM128_P24 token-sliced read_f (3 unaligned slices of T = 2049) == unsliced, +1 per slice: %s\n",
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ GRAPH
    {
        const uint32_t T     = 2049u;
        const Run      eager = run_pf(T, 3, 0, -1, -1);  // knob off (P21 slot) eager reference
        set_mhc_pf_bm128_p24_override(1);
        set_mhc_down_occ_p21_override(-1);
        set_pf_mhc_p23_override(-1);
        Bufs gb = make(T, 3);
        reset_mhc_pf_bm128_p24_launches();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(gb, T, 3);
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = get_mhc_pf_bm128_p24_launches() == 1u && exec != nullptr && exec->valid();
        CHECK(ok);
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                upload_bytes(gb.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
                upload_bytes(gb.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
                CHECK_OK(gpu.st->memset_async(gb.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->memset_async(gb.ws.view(), 0xFFu, hc_class_f_workspace_bytes(T)));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const bool rep_ok = same_out(collect(gb, T, 3), eager.out);
                if (!rep_ok) std::fprintf(stderr, "  FAIL p24w1 BM128 graph replay %d != eager\n", rep);
                CHECK(rep_ok);
                ok = ok && rep_ok;
            }
        }
        const bool cnt_ok = get_mhc_pf_bm128_p24_launches() == 1u;  // replays never count
        CHECK(cnt_ok);
        ok     = ok && cnt_ok;
        all_ok = all_ok && ok;
        std::printf("  BM128_P24 HipGraph (write_read_f F32 y, T = 2049, 2 replays) == eager BM128 = 0: %s\n", ok ? "PASS" : "FAIL");
    }
    set_mhc_pf_bm128_p24_override(-1);
    set_mhc_down_occ_p21_override(-1);
    set_pf_mhc_p23_override(-1);
    std::printf("  PF_BM128_P24 overall: %s\n", all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== entry point
[[maybe_unused]] void run_p24_w1_mhc_tests() {
    namespace pt = p24_w1_test;
    std::printf("[p24-w1] mHC DEC_I8_P24 (sdot4 T = 1 / iu8 WMMA T = 2..16) + PF_BM128_P24 (BM = 128 W16 Class F down)\n");
    pt::Guard guard;
    p24w1_knobs_test();
    Rng        rg(0x24A1C0DEULL);
    pt::HcBufs wg, wu;
    pt::make_weights(rg, /*unit_gain=*/false, wg);
    pt::make_weights(rg, /*unit_gain=*/true, wu);
    p24w1_decode_test(wg.hw, wu.hw, rg);
    p24w1_pf_bm128_test(wg.hw, rg);
}
