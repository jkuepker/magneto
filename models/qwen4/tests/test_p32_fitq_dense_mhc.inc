// models/qwen4/tests/test_p32_fitq_dense_mhc.inc -- [p32] Phase 32 Slice 3 `p32-fitq-dense-mhc` property tests (gfx1201):
//   * MAGNETO_FITQ_DENSE_DEC_SMALL_N_P32 (default 1; ONLY the exact string "0" disables): the zero-atomic LDS-reduction decode kernel
//     `k_fitq_p31_dense_dec` extended to every Plain8 decode shape that used to fall through to
//     `k_fitq_dense_a8_wmma_bm16_splitk_fused` (rot_out == 1: N >= 256; rot_out > 1: N >= 1024, N % 128 == 0),
//   * MAGNETO_Q4_MHC_DEC_OPT_P32 (default 1; ONLY the exact string "0" disables): `k_hc_down_x_i8_wide_p32<8 / 16>`, the P18 body with
//     next-token hn register prefetch, in the T = 5..8 (wide_p18) and T = 9..16 (wide_vec16<4u>) decode / verify down slots.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` AFTER `test_p31w1_fitq_dense.inc` and
// `test_p31w1_dflash_mhc.inc` (reuses `p31w1_dense_test::{Wt, Act, Cfg, Out, Path, make_p8, make_a, alloc_out, launch, fetch, compare,
// check_finite, params, env_default_on / _off, Guard}`, `p24_w1_test::{Guard, HcBufs, make_weights, pin_decode}`, `p30_test::same_vec`,
// and the harness helpers). It closes / reopens the anonymous namespace ONCE to include the pure C++20 headers at namespace scope.
//
// WIRING (coordinator, 2 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p31w1_dflash_mhc.inc"` (before the closing `} // namespace`):  #include "test_p32_fitq_dense_mhc.inc"
//   2. at the end of main(), after `CHECK(qwen4_p31w1_dflash_mhc_gpu_test());`:              CHECK(qwen4_p32_fitq_dense_mhc_gpu_test());
//
// Every check runs the P32 path and the reference(s) it replaces in ONE process on identical inputs and compares RAW BITS. Launch
// counters prove the P32 kernels really ran (a silent fallback would compare the reference with itself).
//   [p32-1] knobs: override round trips, env defaults / parse rules, the pruned Phase 31 defaults stay OFF (P8_PF_GEMM_W2_P31,
//           P8_BLASLT_PF_P31, HC_DOWN_DEC_P31W2), eligibility predicate truth table.
//   [p32-2] small-N decode: Plain8 N {256, 512, 1024, 2048, 3072, 4096, 6144} x rot_out {1, 128} x M 1..16 x {BF16, F32} (K 2048:
//           kKC 128 / KW 8; K 576: kKC 64 / KW 8; K 192: kKC 64 / KW 4), split2, out_stride, rot_out 32, vs bm16, fused Split-K and
//           SIMT; `rows_exact` (every row of the M-row launch == the M = 1 launch); lowered (M 4..7) + opt-in small-M SIMT drop-in;
//           gate OFF == P30W2 chain.
//   [p32-3] mHC decode down: T {5, 8, 9, 13, 16} x {inj, no inj}, knob 1 vs knob 0 (x, inj 0-bit-diff, counter +1 / +0).
//   [p32-4] HipGraph capture / replay == eager for both knobs (counters advance at capture only).
// Not covered here (needs tatooine): rocprofv3 timings, the ROCm ISA PRIV / VSP / SSP / VGPR / LDS / global_inv audit.

} // namespace
#include "../kernels/qwen4_mhc.hpp"
#include "fitq_launchers.hpp"
#include "fitq_p31_dense.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace p32_dm_test {

namespace fk = ::magneto::kernels;
namespace pd = p31w1_dense_test;

int g_msgs = 0;

void expect(bool ok, const std::string& what) {
    CHECK(ok);
    if (!ok && g_msgs++ < 48) std::fprintf(stderr, "[p32] FAIL %s\n", what.c_str());
}

void reset_all() {
    fk::fitq_p31_dense_set_dec_small_n_override_for_test(-1);
    fk::fitq_p31_dense_set_dec_w2_override_for_test(-1);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
    fk::fitq_p31_dense_set_dec_small_m_override_for_test(-1);
    qwen4_set_mhc_dec_opt_p32_override_for_test(-1);
    qwen4_set_hc_down_dec_p31w2_override_for_test(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

// ==================================================================================================================== K
bool knobs_test() {
    const int f0 = g_failures;
    Guard     guard;
    pd::Guard pguard;
    reset_all();
    fk::fitq_p31_dense_set_pf_w2_override_for_test(-1);
    fk::fitq_p31_dense_set_blaslt_pf_override_for_test(-1);
    // Override round trip: -1 = env default, 0 = off, 1 = on.
    for (const int mode : {0, 1}) {
        fk::fitq_p31_dense_set_dec_small_n_override_for_test(mode);
        expect(fk::fitq_p31_dense_dec_small_n_enabled() == (mode != 0), "small_n override " + std::to_string(mode));
        qwen4_set_mhc_dec_opt_p32_override_for_test(mode);
        expect(qwen4_get_mhc_dec_opt_p32_override_for_test() == mode, "mhc override getter " + std::to_string(mode));
        expect(qwen4_mhc_dec_opt_p32_enabled() == (mode != 0), "mhc override " + std::to_string(mode));
    }
    qwen4_set_mhc_dec_opt_p32_override_for_test(5);
    expect(qwen4_get_mhc_dec_opt_p32_override_for_test() == 1, "mhc override 5 -> 1");
    qwen4_set_mhc_dec_opt_p32_override_for_test(-7);
    expect(qwen4_get_mhc_dec_opt_p32_override_for_test() == -1, "mhc override -7 -> -1");
    reset_all();
    expect(fk::fitq_p31_dense_dec_small_n_enabled() == pd::env_default_on("MAGNETO_FITQ_DENSE_DEC_SMALL_N_P32"),
           "small_n env default (ON unless exactly 0)");
    {
        const char* e = std::getenv("MAGNETO_Q4_MHC_DEC_OPT_P32");
        expect(qwen4_mhc_dec_opt_p32_enabled() == (e != nullptr && e[0] == '1' && e[1] == '\0'),
               "mhc env default (opt-in OFF unless exact 1)");
    }
    CHECK(!qwen4_mhc_dec_opt_p32_parse(nullptr) && !qwen4_mhc_dec_opt_p32_parse("") && qwen4_mhc_dec_opt_p32_parse("1") &&
          !qwen4_mhc_dec_opt_p32_parse("0") && !qwen4_mhc_dec_opt_p32_parse("00") && !qwen4_mhc_dec_opt_p32_parse("11"));
    // The pruned Phase 31 opt-ins stay OFF by default (unless the environment explicitly turns them on).
    expect(fk::fitq_p31_dense_pf_w2_enabled() == pd::env_default_off("MAGNETO_FITQ_P8_PF_GEMM_W2_P31"),
           "P8_PF_GEMM_W2_P31 stays opt-in");
    expect(fk::fitq_p31_dense_blaslt_pf_enabled() == pd::env_default_off("MAGNETO_FITQ_P8_BLASLT_PF_P31"),
           "P8_BLASLT_PF_P31 stays opt-in");
    {
        const char* e = std::getenv("MAGNETO_Q4_HC_DOWN_DEC_P31W2");
        expect(qwen4_hc_down_dec_p31w2_enabled() == (e != nullptr && e[0] == '1' && e[1] == '\0'),
               "HC_DOWN_DEC_P31W2 stays opt-in");
    }
    qwen4_reset_mhc_dec_opt_p32_launches_for_test();
    CHECK(qwen4_mhc_dec_opt_p32_launches_for_test() == 0u);

    // Eligibility truth table (gate ON; W2 / W1 routing is independent of this predicate).
    fk::FitqDenseParams p{};
    p.kind = FitqStorageKind::Plain8; p.M = 8u; p.K = 2048u; p.N = 256u; p.rot_out = 1u;
    expect(fk::fitq_p31_dense_dec_small_n_eligible(p), "N 256 rot 1 eligible");
    p.N = 128u;
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "N 128 rot 1 not eligible");
    p.N = 512u; p.rot_out = 128u;
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "N 512 rot 128 not eligible");
    p.N = 1024u;
    expect(fk::fitq_p31_dense_dec_small_n_eligible(p), "N 1024 rot 128 eligible");
    p.N = 1088u;
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "N 1088 rot 128 (N % 128 != 0) not eligible");
    p.N = 1024u; p.M = 17u;
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "M 17 not eligible");
    p.M = 8u; p.K = 2080u;
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "K % 64 != 0 not eligible");
    p.K = 2048u; p.kind = FitqStorageKind::Packed;
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "Packed not eligible");
    p.kind = FitqStorageKind::Plain8;
    fk::fitq_p31_dense_set_dec_small_n_override_for_test(0);
    expect(!fk::fitq_p31_dense_dec_small_n_eligible(p), "gate OFF not eligible");
    reset_all();
    std::printf("  %s  p32 knobs\n", g_failures == f0 ? "ok  " : "FAIL");
    return g_failures == f0;
}

// ==================================================================================================================== S
inline uint64_t sn(const fk::FitqP31DenseCounters& a, const fk::FitqP31DenseCounters& b) { return b.dec_small_n - a.dec_small_n; }

// One (W, A, cfg) cell: P31 drop-ins with the small-N gate ON vs bm16 / fused Split-K / SIMT references.
void sn_case(const pd::Wt& W, const pd::Act& A, const pd::Cfg& c, DeviceBuffer& sk, bool rows_exact) {
    const uint32_t                  M = A.M, N = W.N;
    const fk::FitqDenseParams       p = pd::params(W, M, c);
    const bool                      el = fk::fitq_p31_dense_dec_small_n_eligible(p);
    const bool                      rot = c.rot_out > 1u;
    const std::string               base = "p32 sn " + pd::cfg_tag(W, M, c) + (el ? "" : " (fallback)");
    CHECK(!fk::fitq_p31_dense_dec_eligible(p)); // W1 pinned out (min-N override), W2 pinned OFF => the P32 kernel owns the shape
    const bool lower    = M >= fk::kFitqP31WmmaMinM && M < 8u && N <= fk::kFitqP31DecMaxN;
    const bool simt_ref = (c.ld == 0u) && (c.split_n == 0u || rot);

    pd::Out r_bm16 = pd::alloc_out(M, N, c), r_sk = pd::alloc_out(M, N, c), r_simt = pd::alloc_out(M, N, c);
    pd::launch(pd::Path::Wmma, W, A, r_bm16, nullptr);
    pd::launch(pd::Path::WmmaSk, W, A, r_sk, &sk);
    if (simt_ref) pd::launch(pd::Path::Simt, W, A, r_simt, nullptr);

    pd::Out                          g_w = pd::alloc_out(M, N, c), g_s = pd::alloc_out(M, N, c);
    const fk::FitqP31DenseCounters   c0  = fk::fitq_p31_dense_counters();
    pd::launch(pd::Path::P31Wmma, W, A, g_w, &sk);
    const fk::FitqP31DenseCounters   c1 = fk::fitq_p31_dense_counters();
    if (lower) pd::launch(pd::Path::P31Simt, W, A, g_s, &sk);
    const fk::FitqP31DenseCounters   c2 = fk::fitq_p31_dense_counters();
    sync();
    expect(sn(c0, c1) == (el ? 1u : 0u), base + " small_n counter (wmma drop-in)");
    expect(c1.dec - c0.dec == (el ? 1u : 0u), base + " dec counter (wmma drop-in)");
    expect(c1.dec_rot - c0.dec_rot == ((el && rot) ? 1u : 0u), base + " dec_rot counter");
    expect(c1.dec_w2 == c0.dec_w2 && c1.pf_w2 == c0.pf_w2 && c1.bl_pf == c0.bl_pf, base + " no W2 / prefill kernels");
    if (lower) {
        expect(sn(c1, c2) == (el ? 1u : 0u), base + " small_n counter (lowered simt drop-in)");
        expect(c2.lowered - c1.lowered == 1u, base + " lowered counter");
    }

    const pd::Host hb = pd::fetch(r_bm16), hk = pd::fetch(r_sk), hw = pd::fetch(g_w);
    pd::compare(base + " p31_wmma == bm16", hw, hb);
    pd::compare(base + " p31_wmma == splitk_fused", hw, hk);
    if (lower) pd::compare(base + " p31_simt(lowered) == bm16", pd::fetch(g_s), hb);
    if (simt_ref) pd::compare(base + " p31_wmma == simt", hw, pd::fetch(r_simt));
    pd::check_finite(base, hw, c.f32);

    // rows_exact: row m of the M-row launch == the M = 1 launch of row m.
    if (rows_exact && M > 1u) {
        pd::Out                        g1 = pd::alloc_out(M, N, c);
        const fk::FitqP31DenseCounters r0 = fk::fitq_p31_dense_counters();
        for (uint32_t m = 0; m < M; ++m) pd::launch(pd::Path::P31Wmma, W, A, g1, &sk, nullptr, m, 1u);
        const fk::FitqP31DenseCounters r1 = fk::fitq_p31_dense_counters();
        sync();
        expect(sn(r0, r1) == (el ? M : 0u), base + " rows_exact small_n counter");
        pd::compare(base + " rows_exact (M x [M=1])", pd::fetch(g1), hw);
    }
}

bool small_n_test() {
    const int f0 = g_failures;
    Guard     guard;
    pd::Guard pguard;
    reset_all();
    // References / fallbacks exactly as the P31 suite pins them; W2 decode OFF and the W1 min-N out of reach so the P32 kernels own
    // every shape (production defaults route N >= 2048 / 4096 to W2 / W1 first; those kernels are covered by [p31]).
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(0);
    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
    fk::fitq_p31_dense_set_dec_w2_override_for_test(0);
    fk::fitq_p31_dense_set_pf_w2_override_for_test(0);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(static_cast<int>(fk::kFitqP31DecMaxN));
    fk::fitq_p31_dense_set_dec_small_n_override_for_test(1);
    DeviceBuffer sk = dalloc(fk::kFitqDenseSplitkScratchBytes);
    fk::fitq_p31_dense_reset_counters_for_test();

    Rng      r(0x32D10000ULL);
    uint32_t cells = 0u;
    // (a) Full M sweep at K = 2048 (kKC 128, KW 8), every N x rot x {BF16 (rows_exact), F32}.
    for (const uint32_t N : {256u, 512u, 1024u, 2048u, 3072u, 4096u, 6144u}) {
        const pd::Wt W = pd::make_p8(r, N, 2048u);
        for (uint32_t M = 1u; M <= 16u; ++M) {
            const pd::Act A = pd::make_a(r, M, 2048u);
            for (const uint32_t rot : {1u, 128u}) {
                for (const bool f32 : {false, true}) {
                    pd::Cfg c{};
                    c.f32     = f32;
                    c.rot_out = rot;
                    sn_case(W, A, c, sk, /*rows_exact=*/!f32);
                    ++cells;
                }
            }
        }
    }
    // (b) K variants: 576 (kKC 64, 9 chunks -> KW 8), 192 (kKC 64, 3 chunks -> KW 4), 128 (kKC 128, 1 chunk -> KW 4).
    for (const uint32_t K : {576u, 192u, 128u}) {
        for (const uint32_t N : {256u, 1024u, 2048u, 3072u}) {
            const pd::Wt W = pd::make_p8(r, N, K);
            for (const uint32_t M : {1u, 4u, 7u, 16u}) {
                const pd::Act A = pd::make_a(r, M, K);
                for (const uint32_t rot : {1u, 128u}) {
                    pd::Cfg c{};
                    c.rot_out = rot;
                    sn_case(W, A, c, sk, /*rows_exact=*/true);
                    ++cells;
                }
            }
        }
    }
    // (c) split2 (BF16, rot 128), out_stride, rot_out 32 (BN 128 kernel, WHT group 32), ragged N (rot 1).
    {
        const pd::Wt W = pd::make_p8(r, 2048u, 2048u);
        for (const uint32_t M : {1u, 5u, 16u}) {
            const pd::Act A = pd::make_a(r, M, 2048u);
            pd::Cfg       ps{};
            ps.rot_out = 128u; ps.split_n = 1024u;
            sn_case(W, A, ps, sk, true);
            pd::Cfg ld{};
            ld.ld = 2048u + 64u;
            sn_case(W, A, ld, sk, true);
            pd::Cfg ldr{};
            ldr.rot_out = 128u; ldr.ld = 2048u + 64u; ldr.f32 = true;
            sn_case(W, A, ldr, sk, false);
            pd::Cfg r32{};
            r32.rot_out = 32u;
            sn_case(W, A, r32, sk, true);
            cells += 4u;
        }
        const pd::Wt Wr = pd::make_p8(r, 1100u, 2048u);
        for (const uint32_t M : {1u, 6u, 16u}) {
            sn_case(Wr, pd::make_a(r, M, 2048u), pd::Cfg{}, sk, true);
            ++cells;
        }
    }
    // (d) opt-in small-M SIMT drop-in routes M 1..3 to the P32 kernel too (counters: small_m + small_n).
    {
        fk::fitq_p31_dense_set_dec_small_m_override_for_test(1);
        const pd::Wt W = pd::make_p8(r, 1024u, 2048u);
        for (const uint32_t M : {1u, 3u}) {
            const pd::Act A = pd::make_a(r, M, 2048u);
            pd::Cfg       c{};
            pd::Out       ref = pd::alloc_out(M, W.N, c), got = pd::alloc_out(M, W.N, c);
            pd::launch(pd::Path::Wmma, W, A, ref, nullptr);
            const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
            pd::launch(pd::Path::P31Simt, W, A, got, &sk);
            const fk::FitqP31DenseCounters c1 = fk::fitq_p31_dense_counters();
            sync();
            expect(sn(c0, c1) == 1u && c1.dec_small_m - c0.dec_small_m == 1u, "p32 small-M simt counters M=" + std::to_string(M));
            pd::compare("p32 small-M simt M=" + std::to_string(M), pd::fetch(got), pd::fetch(ref));
        }
        fk::fitq_p31_dense_set_dec_small_m_override_for_test(-1);
    }
    // (e) gate OFF == the P30W2 chain (counter 0, same bits).
    {
        fk::fitq_p31_dense_set_dec_small_n_override_for_test(0);
        const pd::Wt W = pd::make_p8(r, 1024u, 2048u);
        for (const uint32_t rot : {1u, 128u}) {
            const pd::Act A = pd::make_a(r, 9u, 2048u);
            pd::Cfg       c{};
            c.rot_out = rot;
            pd::Out ref = pd::alloc_out(9u, W.N, c), got = pd::alloc_out(9u, W.N, c);
            pd::launch(pd::Path::Wmma, W, A, ref, nullptr);
            const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
            pd::launch(pd::Path::P31Wmma, W, A, got, &sk);
            const fk::FitqP31DenseCounters c1 = fk::fitq_p31_dense_counters();
            sync();
            expect(sn(c0, c1) == 0u && c1.dec == c0.dec, "p32 gate OFF counters rot=" + std::to_string(rot));
            pd::compare("p32 gate OFF rot=" + std::to_string(rot), pd::fetch(got), pd::fetch(ref));
        }
        fk::fitq_p31_dense_set_dec_small_n_override_for_test(1);
    }
    std::printf("  %s  p32 small-N decode: %u cells\n", g_failures == f0 ? "ok  " : "FAIL", cells);
    return g_failures == f0;
}

// ==================================================================================================================== D
struct XOut {
    std::vector<uint16_t> x;
    std::vector<float>    inj;
};

constexpr size_t kPH  = kQ4Hidden;   // 2048
constexpr size_t kPHC = kQ4HcCount;  // 4
constexpr size_t kPN  = kPHC * kPH;  // 8192

// Same pinning as the P31W2 mHC down test: the production legacy SIMT Class X decode / verify down slots (T = 5..8 = the P18 slot,
// T = 9..16 = the wide_vec16<4u> slot; the P22 override pinned 0 also zeroes the P29-W5 dispatch).
void pin_mhc() {
    hc_set_mt8_override_for_test(0);
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_mhc_dec_fast_p22_override(0);
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);
}

void unpin_mhc() {
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w15_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
}

bool mhc_test() {
    namespace pt = p24_w1_test;
    namespace p3 = p30_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();
    pin_mhc();

    Rng        rg(0x32D0D0ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16) * kPN, 1.5);
    uint32_t                    cases = 0u;
    for (const uint32_t T : {5u, 6u, 8u, 9u, 13u, 16u}) {
        for (const bool with_inj : {true, false}) {
            XOut     o[2];
            uint64_t launches[2] = {0u, 0u};
            for (int knob = 0; knob < 2; ++knob) {
                auto dh = dalloc(uint64_t(T) * kPN * 2u, false), dx = dalloc(uint64_t(T) * kPH * 2u, false);
                auto di = dalloc(uint64_t(T) * kPHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
                upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kPN * 2u);
                for (DeviceBuffer* b : {&dx, &di}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
                sync();
                qwen4_set_mhc_dec_opt_p32_override_for_test(knob);
                qwen4_reset_mhc_dec_opt_p32_launches_for_test();
                if (with_inj) {
                    CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
                } else {
                    CHECK_OK(launch_hc_mixer(*gpu.st, wb.hw, dh.view(), dx.view(), dws.view(), T, kQ4RmsEps));
                }
                sync();
                launches[knob] = qwen4_mhc_dec_opt_p32_launches_for_test();
                o[knob].x      = dl<uint16_t>(dx.view(), size_t(T) * kPH);
                if (with_inj) o[knob].inj = dl<float>(di.view(), size_t(T) * kPHC);
            }
            const std::string tg = "p32 mHC T=" + std::to_string(T) + (with_inj ? " inj" : " no_inj");
            expect(launches[0] == 0u && launches[1] == 1u, tg + " counters (off 0 / on 1)");
            p3::same_vec(tg + " x", o[1].x, o[0].x);
            p3::same_vec(tg + " inj", o[1].inj, o[0].inj);
            ++cases;
        }
    }
    // rows_exact: token t of a T = 16 launch == the same token launched alone (T = 1 never runs P32: legacy T == 1 kernel).
    {
        const uint32_t T = 16u;
        auto dh = dalloc(uint64_t(T) * kPN * 2u, false), dx = dalloc(uint64_t(T) * kPH * 2u, false);
        auto di = dalloc(uint64_t(T) * kPHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kPN * 2u);
        sync();
        qwen4_set_mhc_dec_opt_p32_override_for_test(1);
        CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
        sync();
        const std::vector<uint16_t> x16 = dl<uint16_t>(dx.view(), size_t(T) * kPH);
        const std::vector<float>    i16 = dl<float>(di.view(), size_t(T) * kPHC);
        qwen4_set_mhc_dec_opt_p32_override_for_test(0);
        for (const uint32_t T8 : {8u, 5u}) {
            auto dh8 = dalloc(uint64_t(T8) * kPN * 2u, false), dx8 = dalloc(uint64_t(T8) * kPH * 2u, false);
            auto di8 = dalloc(uint64_t(T8) * kPHC * 4u, false), dws8 = dalloc(hc_workspace_bytes(T8));
            upload_bytes(dh8.view(), hpool.data(), uint64_t(T8) * kPN * 2u);
            sync();
            qwen4_set_mhc_dec_opt_p32_override_for_test(1);
            CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh8.view(), dx8.view(), di8.view(), dws8.view(), T8, kQ4RmsEps));
            sync();
            const std::vector<uint16_t> x8 = dl<uint16_t>(dx8.view(), size_t(T8) * kPH);
            const std::vector<float>    i8 = dl<float>(di8.view(), size_t(T8) * kPHC);
            const std::vector<uint16_t> xr(x16.begin(), x16.begin() + static_cast<std::ptrdiff_t>(T8 * kPH));
            const std::vector<float>    ir(i16.begin(), i16.begin() + static_cast<std::ptrdiff_t>(T8 * kPHC));
            p3::same_vec("p32 mHC rows_exact x T=16 vs T=" + std::to_string(T8), x8, xr);
            p3::same_vec("p32 mHC rows_exact inj T=16 vs T=" + std::to_string(T8), i8, ir);
        }
    }
    unpin_mhc();
    reset_all();
    std::printf("  %s  p32 MHC_DEC_OPT_P32 0-bit-diff: %u (T, inj) cases\n", g_failures == f0 ? "ok  " : "FAIL", cases);
    return g_failures == f0;
}

// ==================================================================================================================== G
void fitq_graph_case(const pd::Wt& W, uint32_t M, const pd::Cfg& c, pd::Path path, DeviceBuffer& sk) {
    Rng r(0x32F70000ULL + M * 7919ULL + W.N + W.K + c.rot_out);
    const pd::Act A = pd::make_a(r, M, W.K);
    pd::Out       g = pd::alloc_out(M, W.N, c), e = pd::alloc_out(M, W.N, c);
    sync();
    const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
    std::unique_ptr<HipGraphExec>  exec;
    CHECK_OK(gpu.st->begin_capture());
    pd::launch(path, W, A, g, &sk);
    CHECK_OK(gpu.st->end_capture(&exec));
    const fk::FitqP31DenseCounters c1 = fk::fitq_p31_dense_counters();
    CHECK(sn(c0, c1) == 1u); // counted once, at capture
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    const std::string base = std::string("p32 graph ") + pd::path_name(path) + " " + pd::cfg_tag(W, M, c);
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<int8_t> a(size_t(M) * W.K);
        for (auto& v : a) v = static_cast<int8_t>(static_cast<int>(rand_u32(r) % 255u) - 127);
        upload_bytes(A.d_a.view(), a.data(), a.size());
        const fk::FitqP31DenseCounters c_pre = fk::fitq_p31_dense_counters();
        CHECK_OK(gpu.st->launch_graph(*exec));
        const fk::FitqP31DenseCounters c_post = fk::fitq_p31_dense_counters();
        CHECK(sn(c_pre, c_post) == 0u); // replay launches nothing on the host side
        pd::launch(path, W, A, e, &sk);
        sync();
        pd::compare(base + " replay " + std::to_string(rep) + " == eager", pd::fetch(g), pd::fetch(e));
    }
    std::printf("  ok   %s (2 replays == eager)\n", base.c_str());
}

// mHC: capture launch_hc_read once with the P32 knob ON (counted once), replay with fresh h; each replay == the eager knob-OFF result.
void mhc_graph_case(const p24_w1_test::HcBufs& wb, uint32_t T, const std::vector<uint16_t>& hpool) {
    auto dh = dalloc(uint64_t(T) * kPN * 2u, false), dx = dalloc(uint64_t(T) * kPH * 2u, false);
    auto di = dalloc(uint64_t(T) * kPHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
    upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kPN * 2u);
    sync();
    qwen4_set_mhc_dec_opt_p32_override_for_test(1);
    qwen4_reset_mhc_dec_opt_p32_launches_for_test();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(qwen4_mhc_dec_opt_p32_launches_for_test() == 1u); // counted once, at capture
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    const std::string tg = "p32 mHC graph T=" + std::to_string(T);
    for (int rep = 0; rep < 3; ++rep) {
        // Fresh h: rotate the pool by `rep + 1` rows (the captured graph reads the same fixed device address).
        std::vector<uint16_t> h(size_t(T) * kPN);
        for (size_t i = 0; i < h.size(); ++i) h[i] = hpool[(i + size_t(rep + 1) * kPN) % hpool.size()];
        upload_bytes(dh.view(), h.data(), h.size() * 2u);
        sync();
        for (DeviceBuffer* b : {&dx, &di}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        CHECK(qwen4_mhc_dec_opt_p32_launches_for_test() == 1u); // replays never count
        const std::vector<uint16_t> xg = dl<uint16_t>(dx.view(), size_t(T) * kPH);
        const std::vector<float>    ig = dl<float>(di.view(), size_t(T) * kPHC);
        qwen4_set_mhc_dec_opt_p32_override_for_test(0);
        CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
        sync();
        qwen4_set_mhc_dec_opt_p32_override_for_test(1);
        p30_test::same_vec(tg + " replay " + std::to_string(rep) + " x == eager legacy", xg, dl<uint16_t>(dx.view(), size_t(T) * kPH));
        p30_test::same_vec(tg + " replay " + std::to_string(rep) + " inj == eager legacy", ig,
                           dl<float>(di.view(), size_t(T) * kPHC));
    }
    std::printf("  ok   %s (3 replays == eager legacy)\n", tg.c_str());
}

bool graph_test() {
    namespace pt = p24_w1_test;
    const int f0 = g_failures;
    Guard     guard;
    pd::Guard pguard;
    pt::Guard ptguard;
    reset_all();
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(0);
    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
    fk::fitq_p31_dense_set_dec_w2_override_for_test(0);
    fk::fitq_p31_dense_set_pf_w2_override_for_test(0);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(static_cast<int>(fk::kFitqP31DecMaxN));
    fk::fitq_p31_dense_set_dec_small_n_override_for_test(1);
    DeviceBuffer sk = dalloc(fk::kFitqDenseSplitkScratchBytes);
    {
        Rng            r(0x32E30000ULL);
        const pd::Wt   W1 = pd::make_p8(r, 512u, 2048u);
        const pd::Wt   W2 = pd::make_p8(r, 3072u, 2048u);
        const pd::Wt   W3 = pd::make_p8(r, 1024u, 576u);
        pd::Cfg        dr{};
        dr.rot_out = 128u;
        fitq_graph_case(W1, 8u, pd::Cfg{}, pd::Path::P31Wmma, sk);
        fitq_graph_case(W2, 16u, dr, pd::Path::P31Wmma, sk);
        fitq_graph_case(W3, 3u + 2u, pd::Cfg{}, pd::Path::P31Simt, sk); // lowered SIMT drop-in
        fitq_graph_case(W3, 12u, dr, pd::Path::P31Wmma, sk);
    }
    {
        pt::pin_decode();
        pin_mhc();
        Rng        rg(0x32E0D0ULL);
        pt::HcBufs wb;
        pt::make_weights(rg, /*unit_gain=*/false, wb);
        const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16) * kPN, 1.5);
        mhc_graph_case(wb, 8u, hpool);
        mhc_graph_case(wb, 16u, hpool);
        unpin_mhc();
    }
    reset_all();
    return g_failures == f0;
}

} // namespace p32_dm_test

bool qwen4_p32_fitq_dense_mhc_gpu_test() {
    std::printf("[p32] FITQ_DENSE_DEC_SMALL_N_P32 / Q4_MHC_DEC_OPT_P32\n");
    const int            f0 = g_failures;
    p32_dm_test::Guard   guard;
    CHECK(p32_dm_test::knobs_test());
    CHECK(p32_dm_test::small_n_test());
    CHECK(p32_dm_test::mhc_test());
    CHECK(p32_dm_test::graph_test());
    std::printf("[p32] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
