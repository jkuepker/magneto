// models/qwen4/tests/test_p27b_nonmoe_pf.inc -- [P27-B] non-MoE prefill kernels (gfx1201):
//   * MAGNETO_Q4_PF_MHC_P27 : k_hc_norm_down_wmma_i8_p27 (stream-phased pass 1 in the P21 slot; 0-bit vs P21)
//   * MAGNETO_Q4_PF_GDN_P27 : k_gdn_chunk_prep_p27 (21,504 B LDS twin of k_gdn_chunk_prep_w10<true>; 0-bit W / U / P, o, S)
//   * MAGNETO_Q4_PF_QSA_P27 : k_gqa_sparse_wmma_grouped_p23<.., kDenseOnly> + k_gqa_sparse_wmma_bq8_p27 (8-token union blocks for
//                             sparse chunks; exact-dense blocks bit-identical to P23)
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness helpers (gpu, sync,
// dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, uni_bf16, iota_i, make_batch, make_kv, KvDev, gdn_gen, gdn_upload, CHECK,
// CHECK_OK, check_bits) and AFTER `test_p24_w1_mhc.inc` (reuses p24_w1_test::make_weights / pin_prefill_w16). It briefly closes the
// anonymous namespace to include the kernel headers and forward-declare hooks no header declares (verbatim signatures), then reopens it.
//
// WIRING (coordinator, 3 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p27a_df_kern.inc"` (before the closing `} // namespace`):
//          #include "test_p27b_nonmoe_pf.inc"
//   2. in main(), next to the other startup pins (P27 defaults ON: legacy suites keep their pre-P27 kernels / counters / bits):
//          qwen4_gqa_set_pf_qsa_p27_override_for_test(0); qwen4_gdn_set_pf_p27_override_for_test(0); set_pf_mhc_p27_override(0);
//   3. at the end of main(), after `p27a_df_kern_gpu_test();`:
//          qwen4_gqa_set_pf_qsa_p27_override_for_test(-1); qwen4_gdn_set_pf_p27_override_for_test(-1); set_pf_mhc_p27_override(-1);
//          p27b_nonmoe_pf_gpu_test();
//
// Every helper lives in `p27b_test`; an RAII Guard restores EVERY override this suite touches to -1 (also on early exit / failed CHECKs).
//
// Asserts:
//   KNOBS. The three P27 overrides (-1 / 0 / 1 / 7 -> -1 / 0 / 1 / 1), env defaults (on unless exactly "0"), counter resets.
//   MHC.   Class F W16 prefill pins, P21 slot (T = 2049 / 2560 / 6145; tail tiles with 1 valid token included): read_f (inj), mixer_f,
//          write_read_f BF16 y and F32 y: P27 = 1 vs 0 (P21, and P21 + P23 kWPf at 2049) -> h / x / r_inv / d bit-identical, inj within
//          the P24 suite's 1e-5 inter-variant bound (exact-match count printed); counters P27 +1 / +0, P21 slot counter +1 both ways.
//          Default routing (-1): yields to a pinned DOWN_OCC_P21 / PF_MHC_P23 / BM128_P24 override; forced (1) wins.
//          Token-sliced read_f (3 unaligned slices of T = 2049) == unsliced (+1 P27 per slice). HipGraph: write_read_f F32 y,
//          T = 2049, captured once, 2 replays with fresh h / inj and 0xFF-poisoned x / workspace == eager P27 = 0.
//   GDN.   W17 prep slot pinned (W15 / W16 0, W17 1, P20 0, P22 0, P23 0, P19 1024-token slicing): TP = 1 (nk 16 / nv 32) and
//          TP = 2 (8 / 16), T = 64 / 65 / 1000 / 1100 / 2048, carried and fresh state, ragged 2-sequence batch {700, 333} (no slicing,
//          tail chunks n = 60 / 13): P27 = 1 vs 0 -> o, final S records and the WHOLE W / U / P workspace bit-identical; P27 counter ==
//          the number of prep launches (W17 prep counter unchanged). HipGraph (T = 2048, 2 slices + carry): capture once, 2 replays with
//          poisoned workspace / o / state-out == eager. Default routing (all GDN overrides -1, env unset): P27 engages iff its env
//          default is on.
//   QSA.   W15 slot pinned (7b / W12 / W15 = 1, P20 / P21 / BQ4_P24 = 0, P23 = 1): TP = 1 (16 / 2) and TP = 2 (8 / 1) BF16 paged KV
//          (dense T = 16 / 19 / 33 / 255 / 2051, dense pos 2003..2050, dense ramp + sparse tail T = 2100, 1 sparse row, straddle,
//          sparse S = 4096, ragged, special rows (pos -1 / empty list / 3-key list), page_tokens = 16, full 4K at TP = 2), FP8 and INT8
//          KV through Qwen4StatePool: P27 vs P23 -> every exact-dense 16-token block BIT-identical (host re-derivation of P23's s_dense
//          rule), whole output rel_l2 <= 2e-3 / max_abs <= 2e-2 / nonfinite 0, vs the serial reference rel_l2 <= 5e-3, exact-dense
//          (ctx <= 2051) whole output bit-identical to P23 and within max(5e-4, P23's) of dense attention; kW17 heaviest-first ==
//          ascending order bit for bit; counters (P27 +1, W15 slot +1, P23 +0); a pinned W15 slot with P27 = -1 yields (== P23 bits);
//          default dispatch (-1, env unset) engages P27; HipGraph capture + 2 replays == eager.
// Not covered here (needs tatooine): rocprofv3 timings, the ISA PRIV / VSP / SSP / VGPR / LDS audit of the new kernels, KL21 / T = 0.

} // namespace
#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_gqa_internal.hpp"
#include "../kernels/qwen4_mhc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// GQA hooks (defined in qwen4_gqa_wmma.hip; verbatim redeclarations).
void     qwen4_gqa_set_pf_qsa_p23_override_for_test(int mode);
uint64_t qwen4_gqa_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_set_splitd_p21_override_for_test(int mode);
void     qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode);
void     gqa_wmma_set_7b_opt_override_for_test(int mode);
void     gqa_wmma_set_w5_opt_override_for_test(int mode);
void     gqa_wmma_set_9c_sq_lds_override_for_test(int mode);
void     gqa_wmma_set_9d_qcache_override_for_test(int mode);
void     gqa_wmma_set_w12_override_for_test(int mode);
void     qwen4_gqa_set_w10_override_for_test(int mode);
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);
void     qwen4_gqa_set_w15_override_for_test(int mode);
uint64_t qwen4_gqa_w15_launches_for_test();
void     qwen4_gqa_reset_w15_launches_for_test();
void     qwen4_gqa_set_w16_override_for_test(int mode);
void     qwen4_gqa_set_w17_override_for_test(int mode);
uint64_t qwen4_gqa_w17_launches_for_test();
void     qwen4_gqa_reset_w17_launches_for_test();
// GDN hooks (defined in qwen4_gdn_wmma.hip).
void     gdn_set_w15_override_for_test(int mode);
void     gdn_set_w16_override_for_test(int mode);
void     gdn_set_w17_override_for_test(int mode);
uint64_t qwen4_gdn_w17_prep_launches_for_test();
void     qwen4_gdn_reset_w17_launches_for_test();
void     qwen4_gdn_set_prep_wmma_p20_override_for_test(int mode);
void     qwen4_gdn_set_scan_opt_p20_override_for_test(int mode);
void     qwen4_gdn_set_subchunk_p19_override_for_test(int mode);
// mHC hooks (defined in qwen4_mhc.hip).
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
namespace p27b_test {

struct Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
};

Diff diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    Diff         d;
    double       num = 0.0, den = 0.0;
    const size_t n   = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double x = double(b2f(got[i])), y = double(b2f(ref[i]));
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(x - y));
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

uint64_t fnv_bytes(const std::vector<uint8_t>& v) {
    uint64_t h = 1469598103934665603ull;
    for (const uint8_t b : v) {
        h ^= b;
        h *= 1099511628211ull;
    }
    return h;
}

bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

bool env_is_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

// ---- QSA dispatch pins (the P24 suite's set_dispatch + the P27 override) ----
void qsa_reset_overrides() {
    qwen4_gqa_set_pf_qsa_p27_override_for_test(-1);
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(-1);
    qwen4_gqa_set_pf_qsa_p23_override_for_test(-1);
    qwen4_gqa_set_splitd_p21_override_for_test(-1);
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(-1);
    qwen4_gqa_set_w17_override_for_test(-1);
    gqa_wmma_set_7b_opt_override_for_test(-1);
    gqa_wmma_set_w5_opt_override_for_test(-1);
    qwen4_gqa_set_w10_override_for_test(-1);
    gqa_wmma_set_9c_sq_lds_override_for_test(-1);
    gqa_wmma_set_9d_qcache_override_for_test(-1);
    gqa_wmma_set_w12_override_for_test(-1);
    gqa_wmma_set_qpack_w14_override_for_test(-1);
    qwen4_gqa_set_w16_override_for_test(-1);
    qwen4_gqa_set_w15_override_for_test(-1);
}

void qsa_reset_counters() {
    qwen4_gqa_reset_pf_qsa_p27_launches_for_test();
    qwen4_gqa_reset_pf_qsa_bq4_p24_launches_for_test();
    qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
    qwen4_gqa_reset_w15_launches_for_test();
    qwen4_gqa_reset_w17_launches_for_test();
}

// pin = true: the W15 slot with P20 / P21 / BQ4_P24 off and P23 on (only P27 / W17 decide). pin = false: everything at -1.
void qsa_set_dispatch(int p27, bool pin, int w17) {
    gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
    gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
    gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
    gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
    gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
    gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w16_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w15_override_for_test(pin ? 1 : -1);
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_splitd_p21_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_pf_qsa_p23_override_for_test(pin ? 1 : -1);
    qwen4_gqa_set_w17_override_for_test(w17);
    qwen4_gqa_set_pf_qsa_p27_override_for_test(p27);
}

// ---- GDN dispatch pins ----
void gdn_reset_overrides() {
    qwen4_gdn_set_pf_p27_override_for_test(-1);
    qwen4_gdn_set_pf_p23_override_for_test(-1);
    qwen4_gdn_set_scan_p22_override_for_test(-1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(-1);
    qwen4_gdn_set_scan_opt_p20_override_for_test(-1);
    gdn_set_w15_override_for_test(-1);
    gdn_set_w16_override_for_test(-1);
    gdn_set_w17_override_for_test(-1);
    qwen4_gdn_set_subchunk_p19_override_for_test(-1);
}

// The W17 prep slot (k_gdn_chunk_prep_w10<true> / P27), P19 1024-token slicing, no P20 / P22 / P23 kernels.
void gdn_pin_w17(int p27) {
    gdn_set_w15_override_for_test(0);
    gdn_set_w16_override_for_test(0);
    gdn_set_w17_override_for_test(1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(0);
    qwen4_gdn_set_scan_opt_p20_override_for_test(0);
    qwen4_gdn_set_scan_p22_override_for_test(0);
    qwen4_gdn_set_pf_p23_override_for_test(0);
    qwen4_gdn_set_subchunk_p19_override_for_test(1);
    qwen4_gdn_set_pf_p27_override_for_test(p27);
}

// ---- mHC Class F prefill pins (the P24 suite's Guard list) ----
void mhc_reset_overrides() {
    set_pf_mhc_p27_override(-1);
    set_mhc_pf_bm128_p24_override(-1);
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

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        qsa_reset_overrides();
        qsa_reset_counters();
        gdn_reset_overrides();
        qwen4_gdn_reset_pf_p27_launches_for_test();
        mhc_reset_overrides();
        reset_pf_mhc_p27_launches();
    }
};

} // namespace p27b_test

// ==================================================================================================================== KNOBS
[[maybe_unused]] void p27b_knobs_test() {
    namespace pt = p27b_test;
    bool ok = true;
    // QSA
    qwen4_gqa_set_pf_qsa_p27_override_for_test(0);
    ok = ok && qwen4_gqa_get_pf_qsa_p27_override_for_test() == 0;
    qwen4_gqa_set_pf_qsa_p27_override_for_test(7);
    ok = ok && qwen4_gqa_get_pf_qsa_p27_override_for_test() == 1;
    qwen4_gqa_set_pf_qsa_p27_override_for_test(-5);
    ok = ok && qwen4_gqa_get_pf_qsa_p27_override_for_test() == -1;
    ok = ok && qwen4_gqa_pf_qsa_p27_env_enabled_for_test() == pt::env_is_on("MAGNETO_Q4_PF_QSA_P27");
    qwen4_gqa_reset_pf_qsa_p27_launches_for_test();
    ok = ok && qwen4_gqa_pf_qsa_p27_launches_for_test() == 0u;
    // GDN
    qwen4_gdn_set_pf_p27_override_for_test(0);
    ok = ok && qwen4_gdn_get_pf_p27_override_for_test() == 0;
    qwen4_gdn_set_pf_p27_override_for_test(7);
    ok = ok && qwen4_gdn_get_pf_p27_override_for_test() == 1;
    qwen4_gdn_set_pf_p27_override_for_test(-5);
    ok = ok && qwen4_gdn_get_pf_p27_override_for_test() == -1;
    ok = ok && qwen4_gdn_pf_p27_env_enabled_for_test() == pt::env_is_on("MAGNETO_Q4_PF_GDN_P27");
    qwen4_gdn_reset_pf_p27_launches_for_test();
    ok = ok && qwen4_gdn_pf_p27_prep_launches_for_test() == 0u;
    // mHC
    set_pf_mhc_p27_override(0);
    ok = ok && get_pf_mhc_p27_override() == 0 && !q4_pf_mhc_p27_enabled();
    set_pf_mhc_p27_override(7);
    ok = ok && get_pf_mhc_p27_override() == 1 && q4_pf_mhc_p27_enabled();
    set_pf_mhc_p27_override(-5);
    ok = ok && get_pf_mhc_p27_override() == -1;
    ok = ok && q4_pf_mhc_p27_env_enabled() == pt::env_is_on("MAGNETO_Q4_PF_MHC_P27") &&
         q4_pf_mhc_p27_enabled() == q4_pf_mhc_p27_env_enabled();
    reset_pf_mhc_p27_launches();
    ok = ok && get_pf_mhc_p27_launches() == 0u;
    CHECK(ok);
    std::printf("  knobs PF_QSA_P27 / PF_GDN_P27 / PF_MHC_P27 (override -1 / 0 / 7, env defaults on, counter resets): %s\n",
                ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== MHC
[[maybe_unused]] void p27b_mhc_test() {
    namespace pt  = p27b_test;
    namespace p24 = p24_w1_test;
    using p24::kH;
    using p24::kHC;
    using p24::kLR;
    using p24::kN;
    std::printf("[p27b] mHC PF_MHC_P27 (stream-phased pass 1 in the P21 slot) vs P21 / P23\n");
    Rng         rg(0x27B3C0DEULL);
    p24::HcBufs wg;
    p24::make_weights(rg, /*unit_gain=*/false, wg);
    const HcWeights&  hw = wg.hw;
    HipBlasLtContext& bl = gpu.dev->blaslt();

    // Pools of kPool rows, tiled to T rows (row t = pool row t % kPool): every token's arithmetic is token-local.
    static constexpr uint32_t   kPool = 2560u;
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    std::vector<float>          injpool(size_t(kPool) * kHC), yfpool(size_t(kPool) * kH);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);
    const auto upload_tiled = [](const DeviceView& dst, const void* pool, size_t row_bytes, uint32_t T) {
        const auto* p = static_cast<const uint8_t*>(pool);
        for (uint32_t r0 = 0u; r0 < T; r0 += kPool) {
            const uint32_t n = std::min(kPool, T - r0);
            upload_bytes(dst.slice(uint64_t(r0) * row_bytes, uint64_t(n) * row_bytes), p, uint64_t(n) * row_bytes);
        }
    };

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
        upload_tiled(b.h.view(), hpool.data(), kN * 2u, T);
        upload_tiled(b.inj.view(), injpool.data(), kHC * 4u, T);
        if (kind == 2) upload_tiled(b.y.view(), ybpool.data(), kH * 2u, T);
        if (kind == 3) upload_tiled(b.y.view(), yfpool.data(), kH * 4u, T);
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
    // h / x / r_inv / d bitwise; inj within the P24 suite's inter-variant bound (sigmoid epilogue codegen may differ per kernel).
    const auto same_out = [](const Out& a, const Out& b) {
        if (!pt::same_bytes(a.h, b.h) || !pt::same_bytes(a.x, b.x) || !pt::same_bytes(a.rinv, b.rinv) ||
            !pt::same_bytes(a.d, b.d) || a.inj.size() != b.inj.size()) {
            return false;
        }
        for (size_t i = 0; i < a.inj.size(); ++i) {
            const float x = a.inj[i], y = b.inj[i];
            if (!std::isfinite(x) || !std::isfinite(y) || std::fabs(x - y) > 1e-5f) return false;
        }
        return true;
    };
    struct Run {
        Out      out;
        uint64_t p27 = 0, p21 = 0, w16 = 0;
    };
    const auto run_pf = [&](uint32_t T, int kind, int p27, int p21, int p23, int bm128) {
        set_pf_mhc_p27_override(p27);
        set_mhc_down_occ_p21_override(p21);
        set_pf_mhc_p23_override(p23);
        set_mhc_pf_bm128_p24_override(bm128);
        Bufs b = make(T, kind);
        reset_pf_mhc_p27_launches();
        reset_mhc_down_occ_p21_launches();
        qwen4_hc_reset_w16_launches_for_test();
        enqueue(b, T, kind);
        sync();
        Run r;
        r.p27 = get_pf_mhc_p27_launches();
        r.p21 = get_mhc_down_occ_p21_launches();
        r.w16 = qwen4_hc_prefill_i8_w16_launches_for_test();
        r.out = collect(b, T, kind);
        return r;
    };

    p24::pin_prefill_w16();
    bool all_ok = true;
    // ------------------------------------------------------------------------------------------------ P27 == P21 (+ P23 kWPf)
    for (const uint32_t T : {2049u, 2560u, 6145u}) {
        for (const int kind : {0, 1, 2, 3}) {
            const Run on  = run_pf(T, kind, 1, 1, 0, 0);  // P27 forced in the P21 slot
            const Run ref = run_pf(T, kind, 0, 1, 0, 0);  // P21
            bool      ok  = on.p27 == 1u && ref.p27 == 0u && on.p21 == 1u && ref.p21 == 1u && on.w16 == 1u && ref.w16 == 1u &&
                      same_out(on.out, ref.out);
            const bool inj_exact = pt::same_bytes(on.out.inj, ref.out.inj);
            if (T == 2049u) {
                const Run ref23 = run_pf(T, kind, 0, 1, 1, 0);  // P21 + P23 kWPf
                ok              = ok && ref23.p27 == 0u && same_out(on.out, ref23.out);
            }
            if (!ok) {
                std::fprintf(stderr, "  FAIL p27b mHC T=%u kind=%d: p27 %llu/%llu p21 %llu/%llu w16 %llu/%llu h %d x %d rinv %d d %d\n",
                             T, kind, static_cast<unsigned long long>(on.p27), static_cast<unsigned long long>(ref.p27),
                             static_cast<unsigned long long>(on.p21), static_cast<unsigned long long>(ref.p21),
                             static_cast<unsigned long long>(on.w16), static_cast<unsigned long long>(ref.w16),
                             int(pt::same_bytes(on.out.h, ref.out.h)), int(pt::same_bytes(on.out.x, ref.out.x)),
                             int(pt::same_bytes(on.out.rinv, ref.out.rinv)), int(pt::same_bytes(on.out.d, ref.out.d)));
            }
            std::printf("  %s p27b mHC T=%u kind=%d: h / x / r_inv / d bit-identical, inj %s\n", ok ? "ok  " : "FAIL", T, kind,
                        kind == 1 ? "n/a" : (inj_exact ? "bit-identical" : "within 1e-5"));
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // ------------------------------------------------------------------------------------------------ default routing (-1)
    {
        const bool dflt = q4_pf_mhc_p27_env_enabled();
        const Run  d0   = run_pf(2049u, 0, -1, -1, -1, 0);  // BM128 pinned 0: yields (an explicit BM128 override is a pin)
        const Run  d1   = run_pf(2049u, 0, -1, 1, -1, -1);  // DOWN_OCC_P21 pinned: yield
        const Run  d2   = run_pf(2049u, 0, -1, -1, 0, -1);  // PF_MHC_P23 pinned: yield
        const Run  d3   = run_pf(2049u, 0, 1, 1, 0, 0);     // forced: wins over every pin
        const Run  d4   = run_pf(2049u, 0, -1, -1, -1, -1); // production: P27 iff env on and the P21 slot is reached by default
        const bool p21_slot = q4_mhc_down_occ_p21_enabled() && !q4_mhc_pf_bm128_p24_enabled();
        const bool ok = d0.p27 == 0u && d1.p27 == 0u && d2.p27 == 0u && d3.p27 == 1u &&
                        d4.p27 == ((dflt && p21_slot) ? 1u : 0u) && same_out(d0.out, d3.out) && same_out(d1.out, d3.out) &&
                        same_out(d2.out, d3.out) && same_out(d4.out, d3.out);
        if (!ok) {
            std::fprintf(stderr, "  FAIL p27b mHC default routing: %llu %llu %llu %llu %llu\n",
                         static_cast<unsigned long long>(d0.p27), static_cast<unsigned long long>(d1.p27),
                         static_cast<unsigned long long>(d2.p27), static_cast<unsigned long long>(d3.p27),
                         static_cast<unsigned long long>(d4.p27));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
        std::printf("  PF_MHC_P27 default routing (env %s, yields to P21 / P23 / BM128 pins, forced wins): %s\n", dflt ? "on" : "off",
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ token-sliced Class F
    {
        const uint32_t T   = 2049u;
        const Run      ref = run_pf(T, 0, 0, 1, 0, 0);
        set_pf_mhc_p27_override(1);
        set_mhc_down_occ_p21_override(1);
        set_pf_mhc_p23_override(0);
        set_mhc_pf_bm128_p24_override(0);
        Bufs             b  = make(T, 0);
        const DeviceView hv = b.h.view(0, uint64_t(T) * kN * 2u), xv = b.x.view(0, uint64_t(T) * kH * 2u);
        const DeviceView iv = b.inj.view(0, uint64_t(T) * kHC * 4u);
        const uint32_t   cuts[4] = {0u, 700u, 1500u, T};
        bool             sup     = true;
        reset_pf_mhc_p27_launches();
        for (int si = 0; si < 3; ++si) {
            const uint32_t off = cuts[si], cnt = cuts[si + 1] - cuts[si];
            sup = sup && hc_read_f_tokens_p21_supported(hw, hv, xv, &iv, b.ws.view(), T, off, cnt);
            CHECK_OK(launch_hc_read_f_tokens_p21(*gpu.st, hw, hv, xv, &iv, b.ws.view(), T, off, cnt, kQ4RmsEps));
        }
        sync();
        const Out  got = collect(b, T, 0);
        const bool ok  = sup && get_pf_mhc_p27_launches() == 3u && same_out(got, ref.out);
        if (!ok) {
            std::fprintf(stderr, "  FAIL p27b mHC slices: supported %d counter %llu bits %d\n", int(sup),
                         static_cast<unsigned long long>(get_pf_mhc_p27_launches()), int(same_out(got, ref.out)));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
        std::printf("  PF_MHC_P27 token-sliced read_f (3 unaligned slices of T = 2049) == unsliced P21, +1 per slice: %s\n",
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ HipGraph
    {
        const uint32_t T     = 2049u;
        const Run      eager = run_pf(T, 3, 0, 1, 0, 0);  // P21 eager reference
        set_pf_mhc_p27_override(1);
        set_mhc_down_occ_p21_override(1);
        set_pf_mhc_p23_override(0);
        set_mhc_pf_bm128_p24_override(0);
        Bufs gb = make(T, 3);
        reset_pf_mhc_p27_launches();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(gb, T, 3);
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = get_pf_mhc_p27_launches() == 1u && exec != nullptr && exec->valid();
        CHECK(ok);
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                upload_tiled(gb.h.view(), hpool.data(), kN * 2u, T);
                upload_tiled(gb.inj.view(), injpool.data(), kHC * 4u, T);
                CHECK_OK(gpu.st->memset_async(gb.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->memset_async(gb.ws.view(), 0xFFu, hc_class_f_workspace_bytes(T)));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const bool rep_ok = same_out(collect(gb, T, 3), eager.out);
                if (!rep_ok) std::fprintf(stderr, "  FAIL p27b mHC graph replay %d != eager P21\n", rep);
                CHECK(rep_ok);
                ok = ok && rep_ok;
            }
        }
        const bool cnt_ok = get_pf_mhc_p27_launches() == 1u;  // replays never count
        CHECK(cnt_ok);
        ok     = ok && cnt_ok;
        all_ok = all_ok && ok;
        std::printf("  PF_MHC_P27 HipGraph (write_read_f F32 y, T = 2049, 2 replays) == eager P21: %s\n", ok ? "PASS" : "FAIL");
    }
    pt::mhc_reset_overrides();
    std::printf("  PF_MHC_P27 overall: %s\n", all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== GDN
[[maybe_unused]] void p27b_gdn_test() {
    namespace pt = p27b_test;
    std::printf("[p27b] GDN PF_GDN_P27 (21 KiB prep) vs k_gdn_chunk_prep_w10<true>\n");
    const char* const kEnv[] = {"MAGNETO_Q4_GDN_PREFILL_SUBCHUNK", "MAGNETO_Q4_GDN_FAST_PREFILL", "MAGNETO_Q4_GDN_FP16_WMMA",
                                "MAGNETO_Q4_GDN_FP16_RC",          "MAGNETO_Q4_GDN_PREP_OPT",     "MAGNETO_Q4_GDN_PREP_WMMA_LP",
                                "MAGNETO_Q4_GDN_PREP_WMMA_P",      "MAGNETO_Q4_GDN_PREP_WMMA3_P", "MAGNETO_Q4_GDN_W7_OPT",
                                "MAGNETO_Q4_GDN_W8_OPT",           "MAGNETO_Q4_GDN_W9_PREP",      "MAGNETO_Q4_GDN_W10_PREP",
                                "MAGNETO_Q4_GDN_PREP_W13",         "MAGNETO_Q4_GDN_SCAN_W12",     "MAGNETO_Q4_GDN_W15",
                                "MAGNETO_Q4_GDN_W16",              "MAGNETO_Q4_GDN_W17",          "MAGNETO_Q4_GDN_PREP_WMMA_P20",
                                "MAGNETO_Q4_GDN_SCAN_OPT_P20",     "MAGNETO_Q4_GDN_SCAN_P22",     "MAGNETO_Q4_GDN_SUBCHUNK_P19",
                                "MAGNETO_Q4_PF_GDN_P23",           "MAGNETO_Q4_PF_GDN_P27"};
    bool counts_ok = true;
    for (const char* e : kEnv) counts_ok = counts_ok && !pt::env_set(e);
    if (!counts_ok) std::printf("  note p27b: a GDN dispatch env var is set: launch-count / engagement checks skipped\n");

    // Prep launches of one launch_gdn_chunk64_prefill call: single sequence -> P19 1024-token slices (T > 1024), else 1.
    const auto expected_preps = [](size_t T, size_t num_seqs) -> uint64_t {
        if (num_seqs != 1u || T <= 512u) return 1u;
        return (T <= 1024u) ? 2u : (T + 1023u) / 1024u;
    };

    struct C {
        const char*          tag;
        uint32_t             nk, nv;
        std::vector<int32_t> lens;    // sequence lengths
        std::vector<int32_t> in_rec;  // per sequence (-1 = fresh)
    };
    const C cases[] = {
        {"TP=1 T=64 (one full chunk)", 16u, 32u, {64}, {0}},
        {"TP=1 T=65 (tail n=1)", 16u, 32u, {65}, {0}},
        {"TP=1 T=1000 fresh (tail n=40)", 16u, 32u, {1000}, {-1}},
        {"TP=1 T=1100 (2 slices)", 16u, 32u, {1100}, {0}},
        {"TP=1 T=2048 (2 slices + carry)", 16u, 32u, {2048}, {0}},
        {"TP=2 T=1100 fresh", 8u, 16u, {1100}, {-1}},
        {"TP=2 T=2048", 8u, 16u, {2048}, {0}},
        {"TP=2 ragged {700, 333}", 8u, 16u, {700, 333}, {0, -1}},
        {"TP=1 ragged {700, 333}", 16u, 32u, {700, 333}, {-1, 0}},
    };
    Rng  rng(0x27B6D1ULL);
    bool all_ok = true;
    for (const C& tc : cases) {
        GdnDims d;
        d.num_k_heads          = tc.nk;
        d.num_v_heads          = tc.nv;
        d.qk_repeated_by_ratio = true;
        const size_t ns = tc.lens.size();
        std::vector<int32_t> cu{0};
        for (const int32_t L : tc.lens) cu.push_back(cu.back() + L);
        const size_t   T  = size_t(cu.back());
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec = uint64_t(SZ) * 4u;
        const size_t   nrec = 1u + ns;  // record 0 = initial state, records 1.. = per-sequence final states
        auto           dstate = dalloc(nrec * rec, false);
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);
        const SlotStateView sv{dstate.view(), rec};
        const GdnIn         in  = gdn_gen(rng, T, d);
        GdnDev              dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[size_t(cu[s + 1]) - 1u] = int32_t(1u + s);
        auto           bt   = make_batch(cu, tc.in_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws   = dalloc(wsb, false);
        auto           o    = dalloc(T * orow, false);
        struct Res {
            std::vector<uint16_t> o;
            std::vector<float>    s;
            uint64_t              ws_hash = 0, p27 = 0, w17 = 0;
        };
        const auto enqueue = [&]() {
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                                dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                                o.view(), ws.view()));
        };
        const auto poison = [&]() {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(o.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view(rec, (nrec - 1u) * rec), 0xFF, (nrec - 1u) * rec));
        };
        const auto collect = [&]() {
            Res r;
            r.o       = dl<uint16_t>(o.view(), T * ROW);
            r.s       = dl<float>(dstate.view(rec, (nrec - 1u) * rec), (nrec - 1u) * SZ);
            r.ws_hash = pt::fnv_bytes(dl<uint8_t>(ws.view(), wsb));
            return r;
        };
        const auto run = [&](int p27) {
            poison();
            pt::gdn_pin_w17(p27);
            qwen4_gdn_reset_pf_p27_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            enqueue();
            sync();
            Res r   = collect();
            r.p27   = qwen4_gdn_pf_p27_prep_launches_for_test();
            r.w17   = qwen4_gdn_w17_prep_launches_for_test();
            pt::gdn_reset_overrides();
            return r;
        };
        const Res off = run(0);
        const Res on  = run(1);
        const uint64_t want = expected_preps(T, ns);
        bool ok = off.p27 == 0u && pt::same_bytes(on.o, off.o) && pt::same_bytes(on.s, off.s) && on.ws_hash == off.ws_hash;
        if (counts_ok) ok = ok && on.p27 == want && on.w17 == want && off.w17 == want;
        std::printf("  %s p27b gdn %s: o %s, S %s, W/U/P workspace %s, P27 preps %llu (want %llu)\n", ok ? "ok  " : "FAIL", tc.tag,
                    pt::same_bytes(on.o, off.o) ? "==" : "!=", pt::same_bytes(on.s, off.s) ? "==" : "!=",
                    on.ws_hash == off.ws_hash ? "==" : "!=", static_cast<unsigned long long>(on.p27),
                    static_cast<unsigned long long>(want));
        CHECK(ok);
        all_ok = all_ok && ok;

        // HipGraph (2048-token single-sequence cases: 2 slices + the S carry): capture once, 2 replays == eager P27 = 0.
        if (T == 2048u) {
            pt::gdn_pin_w17(1);
            qwen4_gdn_reset_pf_p27_launches_for_test();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            enqueue();
            CHECK_OK(gpu.st->end_capture(&exec));
            pt::gdn_reset_overrides();
            bool gok = exec != nullptr && exec->valid();
            if (counts_ok) gok = gok && qwen4_gdn_pf_p27_prep_launches_for_test() == want;
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    poison();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const Res  g      = collect();
                    const bool rep_ok = pt::same_bytes(g.o, off.o) && pt::same_bytes(g.s, off.s) && g.ws_hash == off.ws_hash;
                    if (!rep_ok) std::fprintf(stderr, "  FAIL p27b gdn graph replay %d (%s) != eager\n", rep, tc.tag);
                    gok = gok && rep_ok;
                }
            }
            if (counts_ok) gok = gok && qwen4_gdn_pf_p27_prep_launches_for_test() == want;  // replays never count
            CHECK(gok);
            all_ok = all_ok && gok;
            std::printf("  %s p27b gdn HipGraph %s (capture + 2 replays == eager)\n", gok ? "ok  " : "FAIL", tc.tag);
        }

        // Default routing on the first TP=1 multi-slice case: every GDN override at -1 (production dispatch).
        if (counts_ok && T == 1100u && tc.nk == 16u) {
            pt::gdn_reset_overrides();
            poison();
            qwen4_gdn_reset_pf_p27_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            enqueue();
            sync();
            const Res      dr       = collect();
            const uint64_t w17_dflt = qwen4_gdn_w17_prep_launches_for_test();
            const uint64_t p27_dflt = qwen4_gdn_pf_p27_prep_launches_for_test();
            // P27 engages exactly on the default W17 prep slot when its env default is on (and then bit-identically).
            const bool dok = (qwen4_gdn_pf_p27_env_enabled_for_test() ? p27_dflt == w17_dflt : p27_dflt == 0u) &&
                             (w17_dflt == 0u || (pt::same_bytes(dr.o, off.o) && pt::same_bytes(dr.s, off.s)));
            std::printf("  %s p27b gdn default routing (W17 slot preps %llu, P27 preps %llu)\n", dok ? "ok  " : "FAIL",
                        static_cast<unsigned long long>(w17_dflt), static_cast<unsigned long long>(p27_dflt));
            CHECK(dok);
            all_ok = all_ok && dok;
        }
    }
    pt::gdn_reset_overrides();
    std::printf("  PF_GDN_P27 0-bit o / S / W / U / P + counters + graph: %s\n", all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== QSA
[[maybe_unused]] void p27b_qsa_test() {
    namespace pt = p27b_test;
    std::printf("[p27b] QSA PF_QSA_P27 (P23 dense-only + bq8 union-reduced sparse) vs P23\n");
    Rng          rng(0x27B95AULL);
    const size_t HD     = 256u;
    const size_t stride = kSelStride;
    CHECK(stride >= 2051u);
    const char* const kEnvG[] = {"MAGNETO_Q4_PF_QSA_P27",    "MAGNETO_Q4_PF_QSA_BQ4_P24", "MAGNETO_Q4_PF_QSA_P23",
                                 "MAGNETO_Q4_GQA_SPLITD_P21", "MAGNETO_Q4_GQA_SPARSE_BQ32_P20", "MAGNETO_Q4_GQA_W15",
                                 "MAGNETO_Q4_GQA_W16",        "MAGNETO_Q4_GQA_W17",        "MAGNETO_Q4_GQA_QPACK_W14",
                                 "MAGNETO_Q4_GQA_W12",        "MAGNETO_Q4_GQA_W10",        "MAGNETO_Q4_GQA_W5_OPT",
                                 "MAGNETO_Q4_QSA_7B_OPT",     "MAGNETO_Q4_QSA_SQ_LDS",     "MAGNETO_Q4_QSA_Q_CACHE",
                                 "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnvG) env_unset = env_unset && !pt::env_set(e);

    struct Seq {
        int32_t len, pos0, slot;
    };
    struct GCase {
        std::vector<int32_t> cu, pos, slot, cnt, sel;
        size_t               T = 0;
    };
    const auto sparse_list = [](int32_t p, int32_t shift) {
        std::vector<int32_t> lst;
        for (int32_t base = shift; base + 128 <= p - 8; base += 128) {
            for (int32_t dd = 0; dd < 32; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 40; dd < 48; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 56; dd < 60; ++dd) lst.push_back(base + dd);
            lst.push_back(base + 70);
            lst.push_back(base + 93);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };
    const auto rand_list = [&rng](int32_t p) {
        std::vector<int32_t> lst;
        const double         dens = std::min(0.3, 1000.0 / double(std::max(1, p)));
        for (int32_t j = 0; j < p - 8; ++j) {
            if (rng.uni() < dens) lst.push_back(j);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };
    const auto build = [&](const std::vector<Seq>& seqs, bool special) {
        GCase c;
        c.cu.push_back(0);
        for (const auto& s : seqs) c.cu.push_back(c.cu.back() + s.len);
        c.T = size_t(c.cu.back());
        c.pos.resize(c.T);
        c.slot.resize(c.T);
        c.cnt.assign(c.T, 0);
        c.sel.assign(c.T * stride, 0x7FFFFFFF);
        size_t t = 0;
        for (const auto& s : seqs) {
            for (int32_t i = 0; i < s.len; ++i, ++t) {
                c.pos[t]  = s.pos0 + i;
                c.slot[t] = s.slot;
                if (special && s.len >= 20 && i == 3) {
                    c.pos[t]  = -1;
                    c.slot[t] = -1;
                    continue;
                }
                const int32_t        p = c.pos[t];
                std::vector<int32_t> lst;
                if (p <= 2050) {
                    lst.resize(size_t(p) + 1u);
                    std::iota(lst.begin(), lst.end(), 0);
                } else if (special && i == 4) {
                    // empty list
                } else if (special && i == 7) {
                    lst = {p - 2, p - 1, p};
                } else if ((t % 5u) == 3u) {
                    lst = rand_list(p);
                } else {
                    lst = sparse_list(p, ((t / 2u) % 2u) ? int32_t(t % 4u) * 32 : 0);
                }
                CHECK(lst.size() <= stride);
                std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                c.cnt[t] = int32_t(lst.size());
            }
        }
        return c;
    };
    // Host re-derivation of P23's s_dense rule per 16-token chunk: token t is in an exact-dense block iff its chunk is dense.
    const auto dense_tokens = [](const GCase& c) {
        std::vector<char> dense(c.T, 0);
        for (size_t s = 0; s + 1u < c.cu.size(); ++s) {
            const int32_t b0 = c.cu[s], b1 = c.cu[s + 1u];
            for (int32_t t0 = b0; t0 < b1; t0 += 16) {
                const int32_t nrows = std::min(16, b1 - t0);
                int32_t       slot  = -1;
                for (int32_t r = 0; r < nrows; ++r) {
                    if (slot < 0 && c.slot[size_t(t0 + r)] >= 0 && c.pos[size_t(t0 + r)] >= 0) slot = c.slot[size_t(t0 + r)];
                }
                bool    bad = false;
                int32_t mq  = -1;
                for (int32_t r = 0; r < nrows; ++r) {
                    const size_t  t    = size_t(t0 + r);
                    const bool    ok_q = slot >= 0 && c.slot[t] == slot && c.pos[t] >= 0;
                    const int32_t qp   = ok_q ? c.pos[t] : -1;
                    const int32_t cnt  = ok_q ? std::max(0, c.cnt[t]) : 0;
                    if (!(qp >= 0 && qp <= 2050 && cnt == qp + 1)) bad = true;
                    mq = std::max(mq, qp);
                }
                const bool d = slot >= 0 && mq >= 0 && !bad;
                for (int32_t r = 0; r < nrows; ++r) dense[size_t(t0 + r)] = d ? 1 : 0;
            }
        }
        return dense;
    };

    struct GOut {
        std::vector<uint16_t> out;
        uint64_t              p27 = 0, p23 = 0, w15 = 0, w17 = 0;
    };
    const auto run_gqa = [&](int p27, bool pin, int w17, const GqaDims& gd, size_t T, const Q4Batch& b, const PagedKvView& kv,
                             const DeviceView& q, const DeviceView& g, const DeviceView& sel, const DeviceView& cnt) {
        const uint64_t ob  = uint64_t(T) * gd.num_q_heads * HD * 2u;
        auto           out = dalloc(ob, false);
        auto           ws  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, ob));
        pt::qsa_set_dispatch(p27, pin, w17);
        pt::qsa_reset_counters();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(), false));
        sync();
        GOut o;
        o.p27 = qwen4_gqa_pf_qsa_p27_launches_for_test();
        o.p23 = qwen4_gqa_pf_qsa_p23_launches_for_test();
        o.w15 = qwen4_gqa_w15_launches_for_test();
        o.w17 = qwen4_gqa_w17_launches_for_test();
        pt::qsa_reset_overrides();
        o.out = dl<uint16_t>(out.view(), size_t(ob / 2u));
        return o;
    };

    bool all_ok = true;
    const auto verify = [&](const std::string& tag, const GqaDims& gd, const GCase& c, const Q4Batch& b, const PagedKvView& kv,
                            const DeviceView& q, const DeviceView& g, const DeviceView& sel, const DeviceView& cnt,
                            bool dense_only, bool graph, bool check_ref) {
        const size_t T   = c.T;
        const size_t nq  = gd.num_q_heads;
        const size_t row = nq * HD;
        const GOut   p23 = run_gqa(0, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const GOut   on  = run_gqa(1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const GOut   asc = run_gqa(1, true, 0, gd, T, b, kv, q, g, sel, cnt);
        // counters: P23 = the P23 kernel (+1 P23, +1 W15 slot, +0 P27); P27 = +1 P27, +1 W15 slot, +0 P23.
        const bool cnt_ok = p23.p27 == 0u && p23.p23 == 1u && p23.w15 == 1u && on.p27 == 1u && on.p23 == 0u && on.w15 == 1u &&
                            asc.p27 == 1u && asc.w17 == 0u;
        if (!cnt_ok) std::fprintf(stderr, "  FAIL p27b qsa counters (%s)\n", tag.c_str());
        CHECK(cnt_ok);
        bool ok = cnt_ok;
        // kW17 heaviest-first == ascending block order, bit for bit.
        check_bits(("p27b qsa w17 == asc (" + tag + ")").c_str(), on.out.data(), asc.out.data(), on.out.size() * 2u);
        ok = ok && pt::same_bytes(on.out, asc.out);
        // Pinned W15 slot with P27 = -1 yields: P23 bits.
        const GOut pin_neg = run_gqa(-1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const bool pin_ok  = pin_neg.p27 == 0u && pt::same_bytes(pin_neg.out, p23.out);
        CHECK(pin_ok);
        ok = ok && pin_ok;
        // Exact-dense 16-token blocks: bit-identical to P23.
        const std::vector<char> dense = dense_tokens(c);
        size_t                  ndense = 0u, dense_bad = 0u;
        for (size_t t = 0; t < T; ++t) {
            if (dense[t] == 0) continue;
            ++ndense;
            if (std::memcmp(&on.out[t * row], &p23.out[t * row], row * 2u) != 0) ++dense_bad;
        }
        const bool dbits_ok = dense_bad == 0u;
        if (!dbits_ok) std::fprintf(stderr, "  FAIL p27b qsa exact-dense rows != P23 (%s): %zu / %zu\n", tag.c_str(), dense_bad, ndense);
        CHECK(dbits_ok);
        ok = ok && dbits_ok;
        // Whole output vs P23 (the sparse blocks differ by FP32 rounding of the split online softmax only).
        const pt::Diff d   = pt::diff_bf16(on.out, p23.out);
        const bool aok = d.nonfinite == 0u && d.rel <= 3e-3 && d.max_abs <= 2e-2;
        if (!aok) {
            std::fprintf(stderr, "  FAIL p27b qsa vs P23 (%s): rel=%.3e max=%.3e nf=%zu\n", tag.c_str(), d.rel, d.max_abs, d.nonfinite);
        }
        CHECK(aok);
        ok = ok && aok;
        if (check_ref) {
            auto dref = dalloc(T * nq * HD * 2u);
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), dref.view()));
            sync();
            const auto ref = dl<uint16_t>(dref.view(), T * nq * HD);
            const pt::Diff r27 = pt::diff_bf16(on.out, ref);
            const pt::Diff r23 = pt::diff_bf16(p23.out, ref);
            const bool rok = r27.nonfinite == 0u && r27.rel <= std::max(5e-3, 1.5 * r23.rel);
            if (!rok) std::fprintf(stderr, "  FAIL p27b qsa vs serial ref (%s): P27 %.3e P23 %.3e\n", tag.c_str(), r27.rel, r23.rel);
            CHECK(rok);
            ok = ok && rok;
        }
        // QSA exact-dense gate (ctx <= 2051, full lists): the whole output is P23's (bit) and within tolerance of dense attention.
        if (dense_only) {
            const bool all_bits = pt::same_bytes(on.out, p23.out) && ndense == T;
            auto       ddense   = dalloc(T * nq * HD * 2u);
            auto       dws      = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b, gd, q, g, kv, ddense.view(), dws.view(), false));
            sync();
            const auto dr   = dl<uint16_t>(ddense.view(), T * nq * HD);
            const pt::Diff dd   = pt::diff_bf16(on.out, dr);
            const pt::Diff ddp  = pt::diff_bf16(p23.out, dr);
            const bool dok  = all_bits && dd.nonfinite == 0u && dd.rel <= std::max(5e-4, ddp.rel) && dd.max_abs <= 2e-2;
            std::printf("  %s p27b qsa exact-dense %s: P27 == P23 bits %d, vs dense rel=%.3e (P23 %.3e)\n", dok ? "ok  " : "FAIL",
                        tag.c_str(), int(all_bits), dd.rel, ddp.rel);
            CHECK(dok);
            ok = ok && dok;
        }
        // Production default dispatch (all overrides -1, env unset): follows env default (`PF_QSA_P27`).
        if (env_unset) {
            const bool want_p27 = qwen4_gqa_pf_qsa_p27_env_enabled_for_test();
            const GOut df       = run_gqa(-1, false, -1, gd, T, b, kv, q, g, sel, cnt);
            const bool dok = (df.p27 == (want_p27 ? 1u : 0u)) && pt::same_bytes(df.out, want_p27 ? on.out : p23.out);
            if (!dok) {
                std::fprintf(stderr, "  FAIL p27b qsa default dispatch (%s): p27=%llu same=%d\n", tag.c_str(),
                             static_cast<unsigned long long>(df.p27), int(pt::same_bytes(df.out, on.out)));
            }
            CHECK(dok);
            ok = ok && dok;
        }
        // HipGraph capture + 2 replays.
        if (graph) {
            const uint64_t                ob    = uint64_t(T) * nq * HD * 2u;
            auto                          out_g = dalloc(ob, false);
            auto                          ws_g  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            std::unique_ptr<HipGraphExec> exec;
            pt::qsa_set_dispatch(1, true, -1);
            pt::qsa_reset_counters();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out_g.view(), ws_g.view(),
                                                false));
            CHECK_OK(gpu.st->end_capture(&exec));
            pt::qsa_reset_overrides();
            bool gok = qwen4_gqa_pf_qsa_p27_launches_for_test() == 1u && exec != nullptr && exec->valid();
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto gr = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                    check_bits(("p27b qsa graph replay (" + tag + ")").c_str(), gr.data(), on.out.data(), on.out.size() * 2u);
                    gok = gok && pt::same_bytes(gr, on.out);
                }
            }
            gok = gok && qwen4_gqa_pf_qsa_p27_launches_for_test() == 1u;  // replays never count
            CHECK(gok);
            ok = ok && gok;
        }
        std::printf("  %s p27b qsa %s: dense rows %zu / %zu bit-identical, vs P23 rel=%.3e max=%.3e\n", ok ? "ok  " : "FAIL",
                    tag.c_str(), ndense - dense_bad, ndense, d.rel, d.max_abs);
        all_ok = all_ok && ok;
    };

    // ---- BF16 paged KV (kKvMode = 0), TP = 1 (16 / 2) and TP = 2 (8 / 1) ----
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp        = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";
        const uint32_t    max_pages = 17u;  // 17 * 256 = 4352 > 4096
        const size_t      kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto        kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
        KvDev             kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));
        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
            bool             special, dense_only, graph, check_ref;
        };
        std::vector<Named> cases = {
            {"T=16 dense @0", {{16, 0, 0}}, false, true, false, true},
            {"T=19 dense @0 (partial chunk)", {{19, 0, 0}}, false, true, false, true},
            {"T=33 dense @0", {{33, 0, 0}}, false, true, false, true},
            {"T=255 dense @0", {{255, 0, 0}}, false, true, false, false},
            {"T=2051 dense @0 (ctx 2051)", {{2051, 0, 0}}, false, true, false, false},
            {"T=48 dense pos 2003..2050", {{48, 2003, 0}}, false, true, tp1, true},
            {"T=2100 @0 (dense ramp + sparse tail)", {{2100, 0, 0}}, false, false, !tp1, false},
            {"T=17 pos 2035..2051 (1 sparse row)", {{17, 2035, 0}}, false, false, false, true},
            {"T=25 pos 4000..4024 (16 + 8 + 1 rows: empty-ish 2nd half)", {{25, 4000, 0}}, false, false, false, true},
            {"T=40 pos 2016..2055 (straddle)", {{40, 2016, 0}}, false, false, false, true},
            {"T=70 S=4096 (sparse tail)", {{70, 4096 - 70, 0}}, false, false, tp1, true},
            {"ragged {65,127,320}", {{65, 0, 0}, {127, 1900, 1}, {320, 2500, 0}}, false, false, !tp1, false},
            {"ragged odd {5,13,19,41}", {{5, 0, 0}, {13, 2044, 1}, {19, 3000, 0}, {41, 4050, 1}}, false, false, false, true},
            {"mixed special rows", {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}}, true, false, false, true},
        };
        if (!tp1) cases.push_back({"T=4096 @0 (full 4K sparse + dense)", {{4096, 0, 0}}, false, false, false, false});
        for (const auto& nc : cases) {
            const GCase  c  = build(nc.seqs, nc.special);
            const size_t T  = c.T;
            const auto   qh = rand_bf16(rng, T * nq * HD, 1.0), gh = rand_bf16(rng, T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify(nc.name + " " + tp, gd, c, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view(),
                   nc.dense_only && !nc.special, nc.graph, nc.check_ref);
        }
        // page_tokens = 16 (frequent page crossings inside merged tiles).
        {
            const uint32_t pgt  = 16u;
            const uint32_t mp   = 4096u / pgt + 1u;
            const size_t   kn16 = size_t(2) * mp * pgt * nkv * 256u;
            const auto     k16 = rand_bf16(rng, kn16, 1.0), v16 = rand_bf16(rng, kn16, 1.0);
            KvDev          kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pgt);
            const GCase    c    = build({{37, 2464, 0}, {40, 2016, 1}, {18, 100, 1}}, false);
            const auto     qh   = rand_bf16(rng, c.T * nq * HD, 1.0), gh = rand_bf16(rng, c.T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(c.T, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed " + tp, gd, c, bt.b, kv16.view, dq.view(), dg.view(), dsel.view(), dcnt.view(), false,
                   false, true);
        }
    }

    // ---- FP8 (kKvMode = 1) and INT8 (kKvMode = 2) paged KV through Qwen4StatePool ----
    for (int kv_mode = 1; kv_mode < 3; ++kv_mode) {
        constexpr uint32_t S = 4096u;
        GqaDims            gd{};
        gd.num_q_heads  = 8u;
        gd.num_kv_heads = 1u;
        const size_t     nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        Qwen4StateConfig sc;
        sc.tp                = 1;
        sc.num_slots         = 2;
        sc.max_model_len     = S;
        sc.page_tokens       = 16;
        sc.num_pages         = 2u * (S / 16u);
        sc.spec_rows         = 0;
        sc.enable_snapshots  = true;
        sc.num_linear_layers = 1;
        sc.gdn_nk_local      = 1;
        sc.gdn_nv_local      = 1;
        sc.num_ple_layers    = 1;
        sc.ple_channels      = 8;
        sc.num_full_layers   = 1;
        sc.num_mtp_layers    = 0;
        sc.nkv_local         = uint32_t(nkv);
        sc.qsa_enabled       = true;
        sc.kv_fp8            = (kv_mode == 1);
        sc.kv_q8             = (kv_mode == 2);
        HipDevice*                      devs[1] = {gpu.dev.get()};
        std::unique_ptr<Qwen4StatePool> pool;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &pool));
        if (!pool) continue;
        CHECK_OK(pool->allocate_slot(0));
        CHECK_OK(pool->ensure_capacity(0, S));
        CHECK_OK(pool->allocate_slot(1));
        CHECK_OK(pool->ensure_capacity(1, S));
        const PagedKvView kvp = pool->kv(0, 0);
        const auto qg = rand_bf16(rng, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(rng, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(rng, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(rng, HD, -0.4, 0.4), kw = uni_bf16(rng, HD, -0.4, 0.4);
        auto       dqg = dup(qg), dkk = dup(kr), dvv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t qrow_b = uint64_t(nq) * HD * 2u;
        auto           dqa = dalloc(S * qrow_b), dga = dalloc(S * qrow_b);
        for (int32_t sl = 0; sl < 2; ++sl) {
            auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, sl));
            CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dkk.view(), dvv.view(), dqw.view(), dkw.view(),
                                                  kvp, dqa.view(), dga.view()));
        }
        sync();
        const auto qall = dl<uint16_t>(dqa.view(), size_t(S) * nq * HD);
        const auto gall = dl<uint16_t>(dga.view(), size_t(S) * nq * HD);
        struct Sub {
            const char*      name;
            std::vector<Seq> seqs;
            bool             dense, graph;
        };
        const Sub subs[] = {
            {"dense T=23 @2028..2050", {{23, 2028, 0}}, true, false},
            {"straddle T=40 @2016..2055", {{40, 2016, 0}}, false, kv_mode == 1},
            {"sparse T=35 @S=4096", {{35, int32_t(S) - 35, 0}}, false, kv_mode == 2},
            {"ragged {19,27,33}", {{19, 100, 0}, {27, 2040, 1}, {33, int32_t(S) - 33, 0}}, false, false},
        };
        for (const Sub& sb : subs) {
            const GCase           c = build(sb.seqs, false);
            std::vector<uint16_t> qh(c.T * nq * HD), gh(c.T * nq * HD);
            for (size_t t = 0; t < c.T; ++t) {
                std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
            }
            auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            auto bt  = make_batch(c.cu, std::vector<int32_t>(sb.seqs.size(), -1), std::vector<int32_t>(c.T, -1), c.pos, c.slot);
            verify(std::string(kv_mode == 1 ? "kv_fp8 " : "kv_q8 ") + sb.name, gd, c, bt.b, kvp, dqt.view(), dgt.view(),
                   dsel.view(), dcnt.view(), sb.dense, sb.graph, true);
        }
    }
    pt::qsa_reset_overrides();
    std::printf("  PF_QSA_P27 (dense bits == P23, sparse vs P23 / serial ref, BF16 / FP8 / INT8 KV, TP=1 / TP=2, w17, graph, "
                "counters, routing): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== entry point
[[maybe_unused]] void p27b_nonmoe_pf_gpu_test() {
    namespace pt = p27b_test;
    std::printf("[p27b] non-MoE prefill: PF_QSA_P27 / PF_GDN_P27 / PF_MHC_P27\n");
    pt::Guard guard;
    p27b_knobs_test();
    p27b_mhc_test();
    p27b_gdn_test();
    p27b_qsa_test();
}
