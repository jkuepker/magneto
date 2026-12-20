// models/qwen4/tests/test_p33_fitq_moe_dec.inc -- [p33] Phase 33 `p33-fitq-moe-dec` property tests (gfx1201):
//   * MAGNETO_FITQ_MOE_COMB_P33 (default 1; ONLY the exact string "0" disables): `k_fitq_moe_scatter_combine_shared_bf16_p33`,
//     reached through `launch_fitq_moe_scatter_combine_bf16` for T <= 16, H == 2048, topk == 8, Is <= 256 (Is % 8 == 0).
//   * MAGNETO_FITQ_MOE_W13_DEC_P33 (default 1; ONLY the exact string "0" disables): `k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256_p33`,
//     hooked at the top of `launch_fitq_moe_w13_p31` for t4 / t6 decode layers (code_mask 0x10 / 0x40 / 0x50, I == 256).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` AFTER `test_p31w1_fitq_moe.inc`
// (reuses `p31w1_moe_test::{Fx, In, Ws, make_fx, make_in, alloc_ws, moe_params, sh_args, prep, quant, group, w13_legacy,
// w13_p31, w2_legacy, combine_legacy, cmp_mid, cmp_shared, bits, check_close, hex2, env_default_on, count_nonfinite,
// deterministic_prep, make_routing, rand_bf16, pin_legacy, set_all, kK}`). It closes / reopens the anonymous namespace ONCE.
//
// WIRING (coordinator, 2 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p32_fitq_dense_mhc.inc"` (before the closing `} // namespace`):  #include "test_p33_fitq_moe_dec.inc"
//   2. at the end of main(), after `CHECK(qwen4_p32_fitq_dense_mhc_gpu_test());`:              CHECK(qwen4_p33_fitq_moe_dec_gpu_test());
//
// Every check runs the P33 path and the legacy reference it replaces in ONE process on identical inputs and compares RAW BITS
// (both kernels are IEEE-strict integer-WMMA / FP32 with the legacy reduction order => 0-bit-diff; no BF16-WMMA bound needed).
// Counters prove the P33 kernels really ran (a silent fallback would compare the reference with itself).
//   [p33-1] knobs: override round trips + clamping + getters, parse truth table, default-ON env, counter reset, eligibility.
//   [p33-2] decode chain T {1, 4, 8, 16} x {t4, t6, t4/t6} x {concentrated (WMMA rows), random (SIMT rows)} x shared Is {256, 96}:
//           P33 w13 + P33 comb vs legacy w13 + w2 + combine (mid_bf16 / a8 / amax / suma / shared mid / sg / out), each knob alone,
//           BF16 and F32 shared output, run-to-run, gate OFF => counters 0 + same bits, ineligible shapes (all-code mask, Is 512).
//   [p33-3] rows_exact (T = 1 row == row 0 of T = 4, both knobs).
//   [p33-4] HipGraph capture / replay x2 == eager (counters bumped at capture only).

} // namespace
#include "fitq_p30w2_moe.hpp"
#include "fitq_p31_moe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
namespace {

namespace p33_moe_test {

namespace fk = magneto::kernels;
namespace pm = p31w1_moe_test;

int g_msgs = 0;

void expect(bool ok, const std::string& what) {
    CHECK(ok);
    if (!ok && g_msgs++ < 48) std::fprintf(stderr, "[p33] FAIL %s\n", what.c_str());
}

void reset_p33() {
    fk::fitq_p33_moe_set_comb_override_for_test(-1);
    fk::fitq_p33_moe_set_w13_dec_override_for_test(-1);
    fk::fitq_p33_moe_reset_counters_for_test();
}

struct Guard {
    pm::Guard g31;
    Guard() = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_p33(); }
};

inline void set_p33(int w13, int comb) {
    fk::fitq_p33_moe_set_w13_dec_override_for_test(w13);
    fk::fitq_p33_moe_set_comb_override_for_test(comb);
}

constexpr uint32_t kH = 2048u;
constexpr uint32_t kI = 256u;
constexpr uint32_t kE = 16u;

inline bool w13_mask_ok(uint32_t mask) {
    const uint32_t m = mask & 0x7Fu;
    return m == 0x10u || m == 0x40u || m == 0x50u;
}

// ==================================================================================================================== K
bool knobs_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_p33();
    for (const int mode : {0, 1}) {
        fk::fitq_p33_moe_set_comb_override_for_test(mode);
        fk::fitq_p33_moe_set_w13_dec_override_for_test(1 - mode);
        expect(fk::fitq_p33_moe_get_comb_override_for_test() == mode, "comb getter " + std::to_string(mode));
        expect(fk::fitq_p33_moe_get_w13_dec_override_for_test() == 1 - mode, "w13 getter " + std::to_string(1 - mode));
        expect(fk::fitq_p33_moe_comb_enabled() == (mode != 0), "comb override " + std::to_string(mode));
        expect(fk::fitq_p33_moe_w13_dec_enabled() == (mode == 0), "w13 override " + std::to_string(1 - mode));
    }
    fk::fitq_p33_moe_set_comb_override_for_test(7);
    fk::fitq_p33_moe_set_w13_dec_override_for_test(5);
    expect(fk::fitq_p33_moe_get_comb_override_for_test() == 1 && fk::fitq_p33_moe_get_w13_dec_override_for_test() == 1,
           "override > 1 clamps to 1");
    fk::fitq_p33_moe_set_comb_override_for_test(-9);
    fk::fitq_p33_moe_set_w13_dec_override_for_test(-3);
    expect(fk::fitq_p33_moe_get_comb_override_for_test() == -1 && fk::fitq_p33_moe_get_w13_dec_override_for_test() == -1,
           "override < -1 clamps to -1");
    reset_p33();
    const auto env_opt_in = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    };
    expect(fk::fitq_p33_moe_comb_enabled() == pm::env_default_on("MAGNETO_FITQ_MOE_COMB_P33"),
           "comb env default (ON unless exactly 0)");
    expect(fk::fitq_p33_moe_w13_dec_enabled() == env_opt_in("MAGNETO_FITQ_MOE_W13_DEC_P33"),
           "w13 env default (opt-in OFF unless exactly 1)");
    // Parse truth tables: comb only disabled by exact "0"; w13 only enabled by exact "1".
    expect(fk::fitq_p33_moe_env_parse(nullptr) && fk::fitq_p33_moe_env_parse("") && fk::fitq_p33_moe_env_parse("1") &&
               fk::fitq_p33_moe_env_parse("00") && fk::fitq_p33_moe_env_parse("01") && fk::fitq_p33_moe_env_parse("false") &&
               fk::fitq_p33_moe_env_parse("2") && !fk::fitq_p33_moe_env_parse("0"),
           "env parse truth table");
    expect(!fk::fitq_p33_moe_opt_in_parse(nullptr) && !fk::fitq_p33_moe_opt_in_parse("") &&
               fk::fitq_p33_moe_opt_in_parse("1") && !fk::fitq_p33_moe_opt_in_parse("0") &&
               !fk::fitq_p33_moe_opt_in_parse("00") && !fk::fitq_p33_moe_opt_in_parse("11") &&
               !fk::fitq_p33_moe_opt_in_parse("true"),
           "opt-in parse truth table");
    // Counter reset.
    {
        const fk::FitqP33MoeCounters z = fk::fitq_p33_moe_counters();
        expect(z.comb == 0u && z.w13_dec == 0u && z.w13_dec_shared == 0u, "counters zero after reset");
    }

    // Eligibility truth tables on a real fixture (shared-expert pointers must be valid for `fuse_eligible`).
    Rng              r(0x33A10000ULL);
    const pm::Fx     F  = pm::make_fx(r, kE, kH, kI, 256u, 0x50u, 0u);
    pm::In           in = pm::make_in(r, F, 4u, false);
    pm::Ws           w  = pm::alloc_ws(F, in);
    fk::FitqBf16SharedArgs sh = pm::sh_args(F, in, w);
    set_p33(1, 1);
    expect(fk::fitq_moe_comb_p33_eligible(&sh, 4u, kH, 8u), "comb eligible T 4");
    expect(fk::fitq_moe_comb_p33_eligible(&sh, 1u, kH, 8u) && fk::fitq_moe_comb_p33_eligible(&sh, 16u, kH, 8u),
           "comb eligible T 1 / 16");
    expect(!fk::fitq_moe_comb_p33_eligible(nullptr, 4u, kH, 8u), "comb needs shared");
    expect(!fk::fitq_moe_comb_p33_eligible(&sh, 17u, kH, 8u) && !fk::fitq_moe_comb_p33_eligible(&sh, 0u, kH, 8u),
           "comb T range");
    expect(!fk::fitq_moe_comb_p33_eligible(&sh, 4u, 1024u, 8u), "comb H != 2048");
    expect(!fk::fitq_moe_comb_p33_eligible(&sh, 4u, kH, 4u) && !fk::fitq_moe_comb_p33_eligible(&sh, 4u, kH, 16u),
           "comb topk != 8");
    {
        fk::FitqBf16SharedArgs s2 = sh;
        s2.Is                     = 512u;
        expect(!fk::fitq_moe_comb_p33_eligible(&s2, 4u, kH, 8u), "comb Is 512 > 256");
        s2.Is = 100u;
        expect(!fk::fitq_moe_comb_p33_eligible(&s2, 4u, kH, 8u), "comb Is % 8 != 0");
    }
    fk::fitq_p33_moe_set_comb_override_for_test(0);
    expect(!fk::fitq_moe_comb_p33_eligible(&sh, 4u, kH, 8u), "comb gate OFF");

    set_p33(1, 1);
    fk::FitqMoeParams mp = pm::moe_params(F, 4u, 0x50u, 128u);
    expect(fk::fitq_moe_w13_dec_p33_eligible(mp, 256u, 32u, 4u), "w13 eligible 0x50");
    for (const uint32_t m : {0x10u, 0x40u}) {
        fk::FitqMoeParams q = mp;
        q.code_mask         = m;
        expect(fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 eligible " + pm::hex2(m));
    }
    for (const uint32_t m : {0x7Fu, 0x14u, 0x00u, 0x20u}) {
        fk::FitqMoeParams q = mp;
        q.code_mask         = m;
        expect(!fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 mask " + pm::hex2(m) + " not eligible");
    }
    expect(fk::fitq_moe_w13_dec_p33_eligible(mp, 256u, 32u, 16u) && !fk::fitq_moe_w13_dec_p33_eligible(mp, 256u, 32u, 17u) &&
               !fk::fitq_moe_w13_dec_p33_eligible(mp, 256u, 32u, 0u) && !fk::fitq_moe_w13_dec_p33_eligible(mp, 256u, 0u, 4u),
           "w13 max_rows / total_pairs range");
    expect(!fk::fitq_moe_w13_dec_p33_eligible(mp, 128u, 32u, 4u), "w13 w2_rot_in != 256");
    {
        fk::FitqMoeParams q = mp;
        q.inter_size        = 128u;
        expect(!fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 I != 256");
        q = mp;
        q.hidden_size = 2000u;
        expect(!fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 H % 128 != 0");
        q = mp;
        q.rot_out = 0u;
        expect(!fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 rot_out 0");
        q = mp;
        q.rot_out = 256u;
        expect(!fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 rot_out 256");
        q = mp;
        q.topk = 0u;
        expect(!fk::fitq_moe_w13_dec_p33_eligible(q, 256u, 32u, 4u), "w13 topk 0");
    }
    fk::fitq_p33_moe_set_w13_dec_override_for_test(0);
    expect(!fk::fitq_moe_w13_dec_p33_eligible(mp, 256u, 32u, 4u), "w13 gate OFF");
    reset_p33();
    std::printf("  %s  p33 knobs\n", g_failures == f0 ? "ok  " : "FAIL");
    return g_failures == f0;
}

// ==================================================================================================================== D
// One decode cell: legacy chain (P33 OFF) vs P33 chain, each knob alone, BF16 / F32 shared out, gate-0 fallback.
void dec_case(const pm::Fx& F, uint32_t T, bool concentrated, uint64_t seed) {
    Rng        r(seed);
    pm::In     in = pm::make_in(r, F, T, concentrated);
    pm::Ws     ref = pm::alloc_ws(F, in), got = pm::alloc_ws(F, in), oth = pm::alloc_ws(F, in);
    const fk::FitqMoeParams mp13 = pm::moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams       mp2  = pm::moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles              = true;
    const bool el13 = w13_mask_ok(F.mask13);
    const bool elc  = F.Is <= 256u && (F.Is & 7u) == 0u;

    auto d_c2 = dalloc(size_t(T) * kH * 4u), d_c3 = dalloc(size_t(T) * kH * 4u);
    auto d_b0 = dalloc(size_t(T) * kH * 2u), d_b1 = dalloc(size_t(T) * kH * 2u);
    const fk::FitqBf16SharedArgs sh_ref = pm::sh_args(F, in, ref);
    const fk::FitqBf16SharedArgs sh_got = pm::sh_args(F, in, got);
    const fk::FitqBf16SharedArgs sh_oth = pm::sh_args(F, in, oth);
    fk::FitqBf16SharedArgs       sh_c2  = pm::sh_args(F, in, ref, d_c2.dev_ptr());
    fk::FitqBf16SharedArgs       sh_c3  = pm::sh_args(F, in, ref, d_c3.dev_ptr());
    fk::FitqBf16SharedArgs       sh_b0  = pm::sh_args(F, in, ref, d_b0.dev_ptr());
    fk::FitqBf16SharedArgs       sh_b1  = pm::sh_args(F, in, ref, d_b1.dev_ptr());
    sh_b0.sh_out_is_f32                 = false;
    sh_b1.sh_out_is_f32                 = false;

    // Reference: pure legacy (every P31 / P33 gate OFF).
    pm::pin_legacy();
    pm::set_all(0, 0, 0);
    set_p33(0, 0);
    pm::prep(F, in);
    pm::w13_legacy(F, in, ref, mp13, T, &sh_ref);
    pm::w2_legacy(F, in, ref, mp2, T);
    pm::combine_legacy(F, in, ref, &sh_ref);
    pm::combine_legacy(F, in, ref, &sh_b0); // legacy BF16 shared-out reference

    // P33 chain (both knobs ON).
    set_p33(1, 1);
    fk::fitq_p33_moe_reset_counters_for_test();
    pm::w13_p31(F, in, got, mp13, T, &sh_got);
    const fk::FitqP33MoeCounters c1 = fk::fitq_p33_moe_counters();
    pm::w2_legacy(F, in, got, mp2, T);
    pm::combine_legacy(F, in, got, &sh_got);
    const fk::FitqP33MoeCounters c2 = fk::fitq_p33_moe_counters();
    // comb alone on the legacy `mid` / y_pair: F32 twice (run-to-run) + BF16.
    set_p33(0, 1);
    pm::combine_legacy(F, in, ref, &sh_c2);
    pm::combine_legacy(F, in, ref, &sh_c3);
    pm::combine_legacy(F, in, ref, &sh_b1);
    const fk::FitqP33MoeCounters c3 = fk::fitq_p33_moe_counters();
    // w13 alone + legacy combine.
    set_p33(1, 0);
    pm::w13_p31(F, in, oth, mp13, T, &sh_oth);
    pm::w2_legacy(F, in, oth, mp2, T);
    pm::combine_legacy(F, in, oth, &sh_oth);
    const fk::FitqP33MoeCounters c4 = fk::fitq_p33_moe_counters();
    sync();

    const std::string tag = "p33 dec m13=" + pm::hex2(F.mask13) + " T=" + std::to_string(T) +
                            (concentrated ? " conc" : " rand") + " Is=" + std::to_string(F.Is);
    expect(c1.w13_dec == (el13 ? 1u : 0u) && c1.w13_dec_shared == (el13 ? 1u : 0u) && c1.comb == 0u, tag + " w13 counters");
    expect(c2.comb == (elc ? 1u : 0u) && c2.w13_dec == c1.w13_dec, tag + " comb counter");
    expect(c3.comb - c2.comb == (elc ? 3u : 0u) && c3.w13_dec == c2.w13_dec, tag + " comb-only counters");
    expect(c4.w13_dec - c3.w13_dec == (el13 ? 1u : 0u) && c4.comb == c3.comb, tag + " w13-only counters");

    pm::cmp_mid(tag, got, ref, in.P, F.I);
    pm::cmp_shared(tag, got, ref, T, F.Is);
    pm::cmp_mid(tag + " w13-only", oth, ref, in.P, F.I);
    pm::cmp_shared(tag + " w13-only", oth, ref, T, F.Is);
    const size_t ob = size_t(T) * kH * 4u;
    pm::bits(tag + " out == legacy", got.d_out, ref.d_out, ob);
    pm::bits(tag + " out (w13-only) == legacy", oth.d_out, ref.d_out, ob);
    pm::bits(tag + " comb(legacy mid) == legacy", d_c2, ref.d_out, ob);
    pm::bits(tag + " comb run-to-run", d_c3, d_c2, ob);
    pm::bits(tag + " comb BF16 out == legacy BF16", d_b1, d_b0, size_t(T) * kH * 2u);
    expect(pm::count_nonfinite(dl<float>(got.d_out.view(), size_t(T) * kH)) == 0u, tag + " finite");

    // Gate-0 fallback: nothing P33 launches, same bits.
    set_p33(0, 0);
    fk::fitq_p33_moe_reset_counters_for_test();
    pm::Ws fb = pm::alloc_ws(F, in);
    const fk::FitqBf16SharedArgs sh_fb = pm::sh_args(F, in, fb);
    pm::w13_p31(F, in, fb, mp13, T, &sh_fb);
    pm::w2_legacy(F, in, fb, mp2, T);
    pm::combine_legacy(F, in, fb, &sh_fb);
    sync();
    const fk::FitqP33MoeCounters c5 = fk::fitq_p33_moe_counters();
    expect(c5.comb == 0u && c5.w13_dec == 0u && c5.w13_dec_shared == 0u, tag + " gate OFF counters");
    pm::cmp_mid(tag + " gate OFF", fb, ref, in.P, F.I);
    pm::bits(tag + " gate OFF out", fb.d_out, ref.d_out, ob);
    set_p33(-1, -1);
    pm::set_all(-1, -1, -1);
    std::printf("  ok   %s\n", tag.c_str());
}

bool dec_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_p33();
    Rng      r(0x33D00000ULL);
    uint32_t cells = 0u;
    // t4 / t6 experts (all t4, all t6, interleaved) x shared Is {256, 96}: P33 eligible on both gates.
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u}) {
        for (const uint32_t Is : {256u, 96u}) {
            const pm::Fx F = pm::make_fx(r, kE, kH, kI, Is, layout, 0u);
            CHECK(F.mask13 == layout);
            for (const uint32_t T : {1u, 4u, 8u, 16u}) {
                for (const bool conc : {true, false}) {
                    dec_case(F, T, conc, 0x33C0000ULL + layout * 131ULL + Is * 17ULL + T * 3ULL + (conc ? 1ULL : 0ULL));
                    ++cells;
                }
            }
        }
    }
    // Ineligible shapes still bit-exact (fallback): all-code mask (w13 not P33), shared Is 512 (comb not P33).
    {
        const pm::Fx F = pm::make_fx(r, kE, kH, kI, 256u, 0u, 0u);
        CHECK(!w13_mask_ok(F.mask13));
        for (const uint32_t T : {1u, 8u}) dec_case(F, T, T == 8u, 0x33E0000ULL + T);
        cells += 2u;
        const pm::Fx F2 = pm::make_fx(r, kE, kH, kI, 512u, 0x50u, 0u);
        for (const uint32_t T : {4u, 16u}) dec_case(F2, T, false, 0x33E1000ULL + T);
        cells += 2u;
    }
    reset_p33();
    std::printf("  %s  p33 decode 0-bit-diff: %u cells\n", g_failures == f0 ? "ok  " : "FAIL", cells);
    return g_failures == f0;
}

// ==================================================================================================================== R
// rows_exact: the row of a T = 1 call == the same token's row inside a T = 4 call (P33 w13 + P33 comb, canonical slot order).
void rows_exact_case(const pm::Fx& F, uint64_t seed) {
    Rng    r(seed);
    pm::In in4 = pm::make_in(r, F, 4u, /*concentrated=*/true);
    pm::In in1 = pm::make_in(r, F, 1u, /*concentrated=*/false);
    {
        const auto ids = dl<int32_t>(in4.d_ids.view(), size_t(4u) * pm::kK);
        const auto wts = dl<float>(in4.d_wts.view(), size_t(4u) * pm::kK);
        const auto x   = dl<uint16_t>(in4.d_x.view(), size_t(F.H));
        upload_bytes(in1.d_ids.view(), ids.data(), size_t(pm::kK) * 4u);
        upload_bytes(in1.d_wts.view(), wts.data(), size_t(pm::kK) * 4u);
        upload_bytes(in1.d_x.view(), x.data(), size_t(F.H) * 2u);
    }
    pm::Ws w4 = pm::alloc_ws(F, in4), w1 = pm::alloc_ws(F, in1);
    pm::pin_legacy();
    pm::set_all(0, 0, 0);
    set_p33(1, 1);
    fk::fitq_p33_moe_reset_counters_for_test();
    for (int pass = 0; pass < 2; ++pass) {
        pm::In& in = (pass == 0) ? in4 : in1;
        pm::Ws& w  = (pass == 0) ? w4 : w1;
        const uint32_t T = in.T;
        const fk::FitqMoeParams mp13 = pm::moe_params(F, T, F.mask13, 128u);
        fk::FitqMoeParams       mp2  = pm::moe_params(F, T, F.mask2, 128u);
        mp2.reuse_tiles              = true;
        const fk::FitqBf16SharedArgs sh = pm::sh_args(F, in, w);
        pm::prep(F, in);
        pm::w13_p31(F, in, w, mp13, T, &sh);
        pm::w2_legacy(F, in, w, mp2, T);
        pm::combine_legacy(F, in, w, &sh);
    }
    sync();
    const fk::FitqP33MoeCounters c = fk::fitq_p33_moe_counters();
    expect(c.w13_dec == 2u && c.comb == 2u, "p33 rows_exact counters");
    const std::string tag = "p33 rows_exact T=1 == row 0 of T=4 m13=" + pm::hex2(F.mask13);
    check_bits(tag.c_str(), dl<uint8_t>(w1.d_out.view(), size_t(F.H) * 4u).data(),
               dl<uint8_t>(w4.d_out.view(), size_t(F.H) * 4u).data(), size_t(F.H) * 4u);
    // mid rows of token 0 too: its 8 pairs are the sorted rows of the T = 1 run only up to expert order, so compare the output only.
    set_p33(-1, -1);
    pm::set_all(-1, -1, -1);
    std::printf("  ok   %s\n", tag.c_str());
}

bool rows_exact_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_p33();
    Rng r(0x33B00000ULL);
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u}) {
        const pm::Fx F = pm::make_fx(r, kE, kH, kI, 256u, layout, 0u);
        rows_exact_case(F, 0x33B1000ULL + layout);
    }
    reset_p33();
    return g_failures == f0;
}

// ==================================================================================================================== G
inline bool same_c(const fk::FitqP33MoeCounters& a, const fk::FitqP33MoeCounters& b) {
    return a.comb == b.comb && a.w13_dec == b.w13_dec && a.w13_dec_shared == b.w13_dec_shared;
}

inline fk::FitqP33MoeCounters diff_c(const fk::FitqP33MoeCounters& a, const fk::FitqP33MoeCounters& b) {
    fk::FitqP33MoeCounters d{};
    d.comb = a.comb - b.comb; d.w13_dec = a.w13_dec - b.w13_dec; d.w13_dec_shared = a.w13_dec_shared - b.w13_dec_shared;
    return d;
}

// Graph-shaped chain (activations quantized outside the captured region).
inline void chain(const pm::Fx& F, pm::In& in, pm::Ws& w) {
    const uint32_t T = in.T;
    const fk::FitqMoeParams mp13 = pm::moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams       mp2  = pm::moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles              = true;
    const fk::FitqBf16SharedArgs sh = pm::sh_args(F, in, w);
    pm::group(F, in);
    pm::w13_p31(F, in, w, mp13, T, &sh);
    pm::w2_legacy(F, in, w, mp2, T);
    pm::combine_legacy(F, in, w, &sh);
}

void graph_case(const pm::Fx& F, uint32_t T, uint64_t seed) {
    Rng    r(seed);
    pm::In ing = pm::make_in(r, F, T, false);
    pm::In ine = pm::make_in(r, F, T, false);
    pm::Ws wg = pm::alloc_ws(F, ing), we = pm::alloc_ws(F, ine);
    pm::pin_legacy();
    pm::set_all(0, 0, 0);
    set_p33(1, 1);
    pm::quant(F, ing);
    pm::quant(F, ine);
    sync();
    fk::fitq_p33_moe_reset_counters_for_test();
    const fk::FitqP33MoeCounters c0 = fk::fitq_p33_moe_counters();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    chain(F, ing, wg);
    CHECK_OK(gpu.st->end_capture(&exec));
    const fk::FitqP33MoeCounters cap = diff_c(fk::fitq_p33_moe_counters(), c0);
    expect(cap.comb == 1u && cap.w13_dec == 1u && cap.w13_dec_shared == 1u, "p33 graph capture counters > 0 (once)");
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        const auto ids = pm::make_routing(r, T, F.E, rep == 1);
        const auto x   = pm::rand_bf16(r, size_t(T) * F.H, 0.3f);
        std::vector<float> wts(size_t(T) * pm::kK);
        for (auto& wv : wts) wv = 0.02f + 0.2f * static_cast<float>(r.uni());
        for (pm::In* p : {&ing, &ine}) {
            upload_bytes(p->d_ids.view(), ids.data(), ids.size() * 4u);
            upload_bytes(p->d_wts.view(), wts.data(), wts.size() * 4u);
            upload_bytes(p->d_x.view(), x.data(), x.size() * 2u);
            pm::quant(F, *p);
        }
        const fk::FitqP33MoeCounters before = fk::fitq_p33_moe_counters();
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        expect(same_c(fk::fitq_p33_moe_counters(), before), "p33 graph replay leaves host counters untouched");
        chain(F, ine, we);
        sync();
        expect(same_c(diff_c(fk::fitq_p33_moe_counters(), before), cap), "p33 graph eager adds exactly the capture delta");
        const std::string tag = "p33 graph m13=" + pm::hex2(F.mask13) + " T=" + std::to_string(T) + " replay " +
                                std::to_string(rep) + " == eager";
        pm::bits(tag + " exp_off", ing.d_off, ine.d_off, size_t(F.E + 1u) * 4u);
        if (pm::deterministic_prep(ing.P, F.E)) {
            pm::bits(tag + " out", wg.d_out, we.d_out, size_t(T) * F.H * 4u);
        } else {
            pm::check_close(tag + " out", dl<float>(wg.d_out.view(), size_t(T) * F.H),
                            dl<float>(we.d_out.view(), size_t(T) * F.H), 1e-6);
        }
    }
    set_p33(-1, -1);
    pm::set_all(-1, -1, -1);
    std::printf("  ok   p33 graph m13=%s T=%u (2 replays == eager, counters capture-only)\n", pm::hex2(F.mask13).c_str(), T);
}

bool graph_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_p33();
    Rng r(0x33F00000ULL);
    for (const uint32_t layout : {0x10u, 0x50u}) {
        const pm::Fx F = pm::make_fx(r, kE, kH, kI, 256u, layout, 0u);
        for (const uint32_t T : {4u, 16u}) graph_case(F, T, 0x33F1000ULL + layout + T);
    }
    reset_p33();
    return g_failures == f0;
}

} // namespace p33_moe_test

bool qwen4_p33_fitq_moe_dec_gpu_test() {
    std::printf("[p33] FITQ_MOE_COMB_P33 / FITQ_MOE_W13_DEC_P33\n");
    const int          f0 = g_failures;
    p33_moe_test::Guard guard;
    CHECK(p33_moe_test::knobs_test());
    CHECK(p33_moe_test::dec_test());
    CHECK(p33_moe_test::rows_exact_test());
    CHECK(p33_moe_test::graph_test());
    std::printf("[p33] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
