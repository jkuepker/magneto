// models/qwen4/tests/test_p31w1_fitq_moe.inc — [p31w1] Phase 31 Wave 1 FITQ MoE property tests (gfx1201).
//
// NOT a standalone TU. `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (next to the other
// `test_p*.inc` lines, before `main`), AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`,
// `Rng`, `rand_u32`, `f2b`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`, `fitq_code_spec`, `q4_align256`,
// `moe_shared_workspace_bytes`). It closes / reopens that anonymous namespace ONCE to include the pure C++20 headers at
// namespace scope (`#pragma once` => order-independent) and keeps every helper in namespace `p31w1_moe_test`.
// Wire-up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p31w1_fitq_moe.inc"   // after the other P30 / P31 `.inc` lines, before the closing `} // namespace`
//     test_p31w1_fitq_moe();               // in main(), after the P30 tests
//
// Every override touched here is pinned per run and restored by an RAII guard; P31 launch counters prove the new kernels
// actually ran (a silent fallback would otherwise compare the reference with itself).
//   [p31w1-1] knobs: override round trips (default ON, exactly "0" disables), counter reset, eligibility predicates.
//   [p31w1-2] DEC_UNIFIED_P31 + W2_COMB_P31 (decode T in {1, 4, 16}, mixed t4 + t6 + other (0x7F) and t4 / t6 (0x50) buckets,
//             rot_out in {128, 1}, shared expert off / on (Is 256 / 512), concentrated (rows 3..16 => WMMA, T = 1 / 2 rows =>
//             SIMT) and random routing): unified `w13` (`mid_bf16/a8/amax/suma` + shared `mid` / `sg`) and the fused zero-atomic
//             `w2` + combine (+ shared down) BIT-EXACT vs legacy `w13` + `w2` + `scatter_combine` (canonical slot order
//             k = 0..7); comb on the legacy `mid` is bit-identical to the legacy chain and run-to-run; gate-0 fallbacks launch
//             nothing P31; `rows_exact` (T = 1 row == the same token's row of T = 4).
//   [p31w1-3] PF_ALL_P31 (prefill, E = 16, T = 80 (BM64 kernel) / 128 (count 64) / 512 (count 256) (BM128 / BK128), t4 + t6 +
//             other and t4 / t6): `y_pair` BIT-EXACT vs the legacy split; atomic variant `rel_l2 < 1e-4` vs legacy `w2` +
//             combine; one `w2` launch per call; gate-0 fallback.
//   [p31w1-4] HipGraph capture / replay: counters bumped at capture only (replays + eager add exactly the capture delta),
//             replays == eager for the decode chain (unified `w13` + comb + shared) and the prefill chain.

} // namespace
#include "fitq_p30w2_moe.hpp"
#include "fitq_p31_moe.hpp"
namespace {

namespace p31w1_moe_test {

namespace fk = magneto::kernels;

constexpr float kUnits[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kCodes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                    FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                    FitqCodeType::T6};
constexpr uint32_t kK = 8u;

// RAII: every override this file touches goes back to its default, even on an early return.
struct Guard {
    Guard() = default;
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        fk::fitq_p31_moe_set_dec_unified_override_for_test(-1);
        fk::fitq_p31_moe_set_w2_comb_override_for_test(-1);
        fk::fitq_p31_moe_set_pf_all_override_for_test(-1);
        fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(-1);
        fk::fitq_set_moe_dec_w13_p30w2_override_for_test(-1);
        fk::fitq_set_moe_pf_unified_p30w2_override_for_test(-1);
        fk::fitq_set_moe_pf_p30_override_for_test(-1);
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
        fk::fitq_set_shared_fuse_p24_override_for_test(-1);
        fk::fitq_set_t46_pf_p17_override_for_test(-1);
        fk::fitq_p31_moe_reset_counters_for_test();
        fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(-1);
        fk::fitq_p31_moe_w2_bm64_1pass_reset_counters_for_test();
    }
};

inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline std::string hex2(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "0x%02X", v);
    return std::string(b);
}

inline std::vector<uint16_t> rand_bf16(Rng& r, size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2b(static_cast<float>(r.gauss()) * scale);
    return v;
}

inline size_t count_nonfinite(const std::vector<float>& v) {
    size_t n = 0u;
    for (const float x : v) n += std::isfinite(x) ? 0u : 1u;
    return n;
}

inline double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

inline void check_close(const std::string& tag, const std::vector<float>& got, const std::vector<float>& ref,
                        double tol) {
    const double rl = rel_l2(got, ref);
    const size_t nf = count_nonfinite(got);
    CHECK(rl < tol);
    CHECK(nf == 0u);
    if (!(rl < tol) || nf != 0u) {
        std::fprintf(stderr, "FAIL [%s]: rel_l2 = %.3e (tol %.1e), %zu non-finite\n", tag.c_str(), rl, tol, nf);
    }
}

inline void bits(const std::string& tag, const DeviceBuffer& got, const DeviceBuffer& ref, size_t bytes) {
    check_bits(tag.c_str(), dl<uint8_t>(got.view(), bytes).data(), dl<uint8_t>(ref.view(), bytes).data(), bytes);
}

// ------------------------------------------------------------------------------------------------------------------
// Fixtures (same shapes / layouts as the P30W2 suite so the references are the very same legacy launchers).
// ------------------------------------------------------------------------------------------------------------------
// Code type of expert `e`: 0x10 = all t4, 0x40 = all t6, 0x50 = t4 / t6 interleaved, else all 7 (`e % 7`).
inline uint32_t ct_for(uint32_t layout, uint32_t e) {
    switch (layout) {
        case 0x10u: return 4u;
        case 0x40u: return 6u;
        case 0x50u: return (e & 1u) != 0u ? 6u : 4u;
        default:    return e % 7u;
    }
}

// Expected P31 `kCT` of a layer mask (-4 == "all code types").
inline int expect_kct(uint32_t mask) {
    const uint32_t m = mask & 0x7Fu;
    return m == 0x10u ? 4 : m == 0x40u ? 6 : m == 0x50u ? -3 : -4;
}

struct Fx {
    uint32_t E = 0u, H = 0u, I = 0u, Is = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2, d_sin13;
    DeviceBuffer d_sh_gw, d_sh_uw, d_sh_dw, d_sh_ginp;
};

inline Fx make_fx(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t Is, uint32_t layout13, uint32_t layout2) {
    Fx F;
    F.E = E; F.H = H; F.I = I; F.Is = Is;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = ct_for(layout13, e), c2 = ct_for(layout2, e + 1u);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kUnits[c13], c13};
        d2[e]  = {slab2.size(), kUnits[c2], c2};
        F.mask13 |= 1u << c13;
        F.mask2  |= 1u << c2;
        const size_t n13 = size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kCodes[c13])->W;
        const size_t n2  = size_t(H / 16u) * (I / 16u) * fitq_code_spec(kCodes[c2])->W;
        for (size_t i = 0; i < n13; ++i) slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < n2; ++i) slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)), os2(size_t(E) * (H / 32u));
    std::vector<uint32_t> sin13(H / 32u);
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);
    for (auto& w : sin13) w = rand_u32(r);
    F.d_s13 = dup(slab13); F.d_s2 = dup(slab2); F.d_d13 = dup(d13); F.d_d2 = dup(d2);
    F.d_sr13 = dup(sr13); F.d_sr2 = dup(sr2); F.d_os13 = dup(os13); F.d_os2 = dup(os2);
    F.d_sin2 = dup(sin2); F.d_sin13 = dup(sin13);
    F.d_sh_gw   = dup(rand_bf16(r, size_t(Is) * H, 0.15f));
    F.d_sh_uw   = dup(rand_bf16(r, size_t(Is) * H, 0.15f));
    F.d_sh_dw   = dup(rand_bf16(r, size_t(H) * Is, 0.15f));
    F.d_sh_ginp = dup(rand_bf16(r, H, 0.20f));
    return F;
}

// Routing: `concentrated` => expert 0 owns ALL T rows and the other slots spread over experts 1..E-1; else top-K distinct
// random experts per token. Slot order k = 0..7 of a token is the order of its `ids` entries.
inline std::vector<int32_t> make_routing(Rng& r, uint32_t T, uint32_t E, bool concentrated) {
    std::vector<int32_t> ids(size_t(T) * kK);
    std::vector<int32_t> perm(E);
    for (uint32_t t = 0; t < T; ++t) {
        if (concentrated) {
            ids[size_t(t) * kK] = 0;
            for (uint32_t k = 1; k < kK; ++k) ids[size_t(t) * kK + k] = static_cast<int32_t>(1u + ((t + k) % (E - 1u)));
            continue;
        }
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t k = 0; k < kK; ++k) { // partial Fisher-Yates
            const uint32_t j = k + static_cast<uint32_t>(r.below(E - k));
            std::swap(perm[k], perm[j]);
            ids[size_t(t) * kK + k] = perm[k];
        }
    }
    return ids;
}

struct In {
    uint32_t T = 0u, E = 0u, H = 0u, P = 0u;
    DeviceBuffer d_x, d_ids, d_wts, d_a8, d_amax, d_suma;
    DeviceBuffer d_cnt, d_off, d_pos, d_src;
};

inline In make_in(Rng& r, const Fx& F, uint32_t T, bool concentrated) {
    In in;
    in.T = T; in.E = F.E; in.H = F.H; in.P = T * kK;
    std::vector<float> wts(size_t(T) * kK);
    for (auto& w : wts) w = 0.02f + 0.2f * static_cast<float>(r.uni());
    in.d_x    = dup(rand_bf16(r, size_t(T) * F.H, 0.3f));
    in.d_ids  = dup(make_routing(r, T, F.E, concentrated));
    in.d_wts  = dup(wts);
    in.d_a8   = dalloc(size_t(T) * F.H);
    in.d_amax = dalloc(size_t(T) * 4u);
    in.d_suma = dalloc(size_t(T) * 4u);
    in.d_cnt  = dalloc(size_t(F.E) * 4u);
    in.d_off  = dalloc(size_t(F.E + 1u) * 4u);
    in.d_pos  = dalloc(size_t(in.P) * 4u);
    in.d_src  = dalloc(size_t(in.P) * 4u);
    return in;
}

inline void quant(const Fx& F, In& in) {
    fk::launch_fitq_rotate_quant_a8(gpu.st->native_handle(), in.d_x.dev_ptr(), F.d_sin13.dev_ptr(), in.d_a8.dev_ptr(),
                                    in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.T, F.H, 128u);
}

inline void group(const Fx& F, In& in) {
    fk::launch_fitq_moe_group_prep(gpu.st->native_handle(), in.d_ids.dev_ptr(), in.d_cnt.dev_ptr(), in.d_off.dev_ptr(),
                                   in.d_pos.dev_ptr(), in.d_src.dev_ptr(), in.T, F.E, kK);
}

inline void prep(const Fx& F, In& in) {
    quant(F, in);
    group(F, in);
}

struct Ws {
    DeviceBuffer d_asort, d_amaxs, d_sumas, d_wtss, d_tile;
    DeviceBuffer d_mid, d_m8, d_mmax, d_msum, d_y, d_sh_ws, d_out;
};

inline Ws alloc_ws(const Fx& F, const In& in) {
    Ws w;
    const uint32_t P = in.P;
    w.d_asort = dalloc(size_t(P) * F.H); w.d_amaxs = dalloc(size_t(P) * 4u);
    w.d_sumas = dalloc(size_t(P) * 4u);  w.d_wtss  = dalloc(size_t(P) * 4u);
    w.d_tile  = dalloc(fk::fitq_moe_tile_ws_bytes(P, F.E));
    w.d_mid   = dalloc(size_t(P) * F.I * 2u); w.d_m8 = dalloc(size_t(P) * F.I);
    w.d_mmax  = dalloc(size_t(P) * 4u);       w.d_msum = dalloc(size_t(P) * 4u);
    w.d_y     = dalloc(size_t(P) * F.H * 2u);
    w.d_sh_ws = dalloc(moe_shared_workspace_bytes(in.T, F.Is, F.H));
    w.d_out   = dalloc(size_t(in.T) * F.H * 4u);
    return w;
}

inline fk::FitqMoeParams moe_params(const Fx& F, uint32_t T, uint32_t mask, uint32_t rot_out) {
    fk::FitqMoeParams mp{};
    mp.num_rows = T; mp.num_experts = F.E; mp.topk = kK; mp.hidden_size = F.H; mp.inter_size = F.I;
    mp.rot_in = 128u; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp.code_mask = mask;
    return mp;
}

// BF16 shared expert args; `sh_out` = this workspace's F32 output unless overridden.
inline fk::FitqBf16SharedArgs sh_args(const Fx& F, const In& in, Ws& w, void* sh_out = nullptr) {
    fk::FitqBf16SharedArgs a{};
    a.x_bf16        = in.d_x.dev_ptr();
    a.gate_w        = F.d_sh_gw.dev_ptr();
    a.up_w          = F.d_sh_uw.dev_ptr();
    a.down_w        = F.d_sh_dw.dev_ptr();
    a.gate_inp      = F.d_sh_ginp.dev_ptr();
    a.mid_bf16      = w.d_sh_ws.dev_ptr();
    a.sg_f32        = static_cast<uint8_t*>(w.d_sh_ws.dev_ptr()) + q4_align256(uint64_t(in.T) * F.Is * 2u);
    a.sh_out        = (sh_out != nullptr) ? sh_out : w.d_out.dev_ptr();
    a.Is            = F.Is;
    a.sh_out_is_f32 = true;
    a.enable        = true;
    return a;
}

// ---- launch wrappers (identical argument lists; only the entry point differs) ----
inline void w13_legacy(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp13, uint32_t max_rows,
                       const fk::FitqBf16SharedArgs* sh) {
    fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
        gpu.st->native_handle(), in.d_a8.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(),
        in.d_src.dev_ptr(), w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(),
        in.d_off.dev_ptr(), F.d_s13.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr()),
        F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), F.I == 256u ? 256u : 128u, w.d_tile.dev_ptr(),
        w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.P, max_rows, mp13, nullptr, sh);
}

inline void w13_p31(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp13, uint32_t max_rows,
                    const fk::FitqBf16SharedArgs* sh) {
    fk::launch_fitq_moe_w13_p31(
        gpu.st->native_handle(), in.d_a8.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(),
        in.d_src.dev_ptr(), w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(),
        in.d_off.dev_ptr(), F.d_s13.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr()),
        F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), F.I == 256u ? 256u : 128u, w.d_tile.dev_ptr(),
        w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.P, max_rows, mp13, nullptr, sh);
}

inline void w13_p30w2(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp13, uint32_t max_rows) {
    fk::launch_fitq_moe_w13_p30w2(
        gpu.st->native_handle(), in.d_a8.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(),
        in.d_src.dev_ptr(), w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(),
        in.d_off.dev_ptr(), F.d_s13.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr()),
        F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), F.I == 256u ? 256u : 128u, w.d_tile.dev_ptr(),
        w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.P, max_rows, mp13, nullptr,
        nullptr);
}

// Legacy `w2` (BF16 `y_pair`, reusing the `w13` tile list) + the graph's F32 scatter combine (+ fused shared down).
inline void w2_legacy(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp2, uint32_t max_rows) {
    fk::launch_fitq_moe_w2_het_a8_wmma_tiled(
        gpu.st->native_handle(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.d_off.dev_ptr(),
        F.d_s2.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()), F.d_sr2.dev_ptr(),
        F.d_os2.dev_ptr(), w.d_tile.dev_ptr(), w.d_y.dev_ptr(), in.P, max_rows, mp2);
}

inline void combine_legacy(const Fx& F, const In& in, Ws& w, const fk::FitqBf16SharedArgs* sh, void* out = nullptr) {
    fk::launch_fitq_moe_scatter_combine_bf16(gpu.st->native_handle(), w.d_y.dev_ptr(), in.d_pos.dev_ptr(),
                                             out != nullptr ? out : w.d_out.dev_ptr(), in.T, kK, F.H,
                                             /*out_is_f32=*/true, sh);
}

inline bool comb_p31(const Fx& F, const In& in, const Ws& w, const fk::FitqMoeParams& mp2, void* out,
                     const fk::FitqBf16SharedArgs* sh) {
    return fk::launch_fitq_moe_w2_comb_p31(
        gpu.st->native_handle(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.d_ids.dev_ptr(),
        in.d_pos.dev_ptr(), F.d_s2.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()),
        F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(), out, /*out_is_f32=*/true, in.P, mp2, sh);
}

inline void w2_p31(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp2, uint32_t max_rows, void* y) {
    fk::launch_fitq_moe_w2_p31(gpu.st->native_handle(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(),
                               in.d_off.dev_ptr(), F.d_s2.dev_ptr(),
                               static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()), F.d_sr2.dev_ptr(),
                               F.d_os2.dev_ptr(), w.d_tile.dev_ptr(), y, in.P, max_rows, mp2);
}

inline bool w2_atomic_p31(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp2, uint32_t max_rows, void* dst) {
    return fk::launch_fitq_moe_w2_atomic_sh_p31(
        gpu.st->native_handle(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.d_off.dev_ptr(),
        F.d_s2.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()), F.d_sr2.dev_ptr(),
        F.d_os2.dev_ptr(), in.d_src.dev_ptr(), w.d_tile.dev_ptr(), dst, in.P, max_rows, mp2, nullptr, false);
}

inline void cmp_mid(const std::string& tag, const Ws& got, const Ws& ref, uint32_t P, uint32_t I) {
    bits(tag + " mid_bf16", got.d_mid, ref.d_mid, size_t(P) * I * 2u);
    bits(tag + " mid_a8", got.d_m8, ref.d_m8, size_t(P) * I);
    bits(tag + " mid_amax", got.d_mmax, ref.d_mmax, size_t(P) * 4u);
    bits(tag + " mid_suma", got.d_msum, ref.d_msum, size_t(P) * 4u);
}

inline void cmp_shared(const std::string& tag, const Ws& got, const Ws& ref, uint32_t T, uint32_t Is) {
    const size_t sg_o = q4_align256(uint64_t(T) * Is * 2u);
    const auto g = dl<uint8_t>(got.d_sh_ws.view(), sg_o + size_t(T) * 4u);
    const auto f = dl<uint8_t>(ref.d_sh_ws.view(), sg_o + size_t(T) * 4u);
    check_bits((tag + " shared mid").c_str(), g.data(), f.data(), size_t(T) * Is * 2u);
    check_bits((tag + " shared sg").c_str(), g.data() + sg_o, f.data() + sg_o, size_t(T) * 4u);
}

inline void set_all(int dec, int comb, int pf) {
    fk::fitq_p31_moe_set_dec_unified_override_for_test(dec);
    fk::fitq_p31_moe_set_w2_comb_override_for_test(comb);
    fk::fitq_p31_moe_set_pf_all_override_for_test(pf);
}

// Pins the legacy knobs the P31 paths interact with (BM128 / P30 Slice C off, P17 split + P24 shared fuse on, P30W2
// siblings off so every reference is the pure legacy launcher).
inline void pin_legacy() {
    fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
    fk::fitq_set_moe_pf_p30_override_for_test(0);
    fk::fitq_set_t46_pf_p17_override_for_test(1);
    fk::fitq_set_shared_fuse_p24_override_for_test(1);
    fk::fitq_set_moe_dec_w13_p30w2_override_for_test(0);
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(0);
    fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(1);
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w1-1] knobs + counters + eligibility.
// ------------------------------------------------------------------------------------------------------------------
inline void knob_cases() {
    struct Knob {
        const char* env;
        void (*set)(int);
        bool (*get)() noexcept;
    };
    const Knob knobs[] = {
        {"MAGNETO_FITQ_MOE_DEC_UNIFIED_P31", fk::fitq_p31_moe_set_dec_unified_override_for_test,
         fk::fitq_p31_moe_dec_unified_enabled},
        {"MAGNETO_FITQ_MOE_W2_COMB_P31", fk::fitq_p31_moe_set_w2_comb_override_for_test,
         fk::fitq_p31_moe_w2_comb_enabled},
        {"MAGNETO_FITQ_MOE_PF_ALL_P31", fk::fitq_p31_moe_set_pf_all_override_for_test,
         fk::fitq_p31_moe_pf_all_enabled},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.get());
        k.set(1);
        CHECK(k.get());
        k.set(-1);
        const char* ev = std::getenv(k.env);
        CHECK(k.get() == (ev != nullptr && ev[0] == '1' && ev[1] == '\0')); // [P31 pruned] opt-in default 0, "1" enables
    }

    fk::fitq_p31_moe_reset_counters_for_test();
    {
        const fk::FitqP31MoeCounters c = fk::fitq_p31_moe_counters();
        CHECK(c.dec_w13 == 0u && c.dec_w13_shared == 0u && c.dec_w13_all == 0u && c.w2_comb == 0u &&
              c.w2_comb_shared == 0u && c.pf_w2 == 0u && c.pf_w2_bm128 == 0u && c.pf_w2_bm64 == 0u &&
              c.pf_w2_atomic == 0u && c.pf_tiles_bm128 == 0u && c.pf_dst_init == 0u);
    }

    Fx F; // shape-only fixture
    F.E = 256u; F.H = 2048u; F.I = 256u;

    set_all(1, 1, 1);
    {   // (1) decode w13
        const fk::FitqMoeParams p = moe_params(F, 16u, 0x7Fu, 128u);
        CHECK(fk::fitq_moe_dec_unified_p31_eligible(p, 256u, 128u, 16u));
        CHECK(fk::fitq_moe_dec_unified_p31_eligible(p, 256u, 8u, 1u));
        CHECK(!fk::fitq_moe_dec_unified_p31_eligible(p, 128u, 128u, 16u));  // w2_rot_in != 256
        CHECK(!fk::fitq_moe_dec_unified_p31_eligible(p, 256u, 128u, 17u));  // BM64 territory
        CHECK(!fk::fitq_moe_dec_unified_p31_eligible(p, 256u, 0u, 16u));    // empty
        fk::FitqMoeParams q = p;
        q.inter_size = 512u;
        CHECK(!fk::fitq_moe_dec_unified_p31_eligible(q, 256u, 128u, 16u));  // TP = 1
        q = p; q.hidden_size = 2112u;
        CHECK(!fk::fitq_moe_dec_unified_p31_eligible(q, 256u, 128u, 16u));  // H % 128 != 0
        fk::fitq_p31_moe_set_dec_unified_override_for_test(0);
        CHECK(!fk::fitq_moe_dec_unified_p31_eligible(p, 256u, 128u, 16u));
        fk::fitq_p31_moe_set_dec_unified_override_for_test(1);
    }
    {   // (2) comb
        const fk::FitqMoeParams p = moe_params(F, 16u, 0x7Fu, 128u);
        CHECK(fk::fitq_moe_w2_comb_p31_eligible(p, 128u));
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(p, 0u));
        for (const uint32_t ro : {1u, 64u}) CHECK(fk::fitq_moe_w2_comb_p31_eligible(moe_params(F, 16u, 0x7Fu, ro), 128u));
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(moe_params(F, 16u, 0x7Fu, 96u), 128u));  // not a power of two
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(moe_params(F, 17u, 0x7Fu, 128u), 136u)); // T > 16
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(moe_params(F, 0u, 0x7Fu, 128u), 128u));
        fk::FitqMoeParams q = p;
        q.topk = 17u;
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(q, 128u));
        q = p; q.inter_size = 2048u; // topk * I = 16384 > 8 KiB staging
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(q, 128u));
        fk::fitq_p31_moe_set_w2_comb_override_for_test(0);
        CHECK(!fk::fitq_moe_w2_comb_p31_eligible(p, 128u));
        fk::fitq_p31_moe_set_w2_comb_override_for_test(1);
    }
    {   // (3) prefill (BM128 P17 / P30 Slice C pinned OFF)
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
        fk::fitq_set_moe_pf_p30_override_for_test(0);
        const uint32_t T = 4096u, P = T * kK;
        CHECK(fk::fitq_moe_pf_all_p31_eligible(moe_params(F, T, 0x7Fu, 128u), P, T));
        CHECK(fk::fitq_moe_pf_all_p31_eligible(moe_params(F, T, 0x50u, 128u), P, T));
        CHECK(!fk::fitq_moe_pf_all_p31_eligible(moe_params(F, 16u, 0x7Fu, 128u), 128u, 16u)); // decode (BM16)
        fk::FitqMoeParams q = moe_params(F, T, 0x7Fu, 128u);
        q.hidden_size = 2112u;
        CHECK(!fk::fitq_moe_pf_all_p31_eligible(q, P, T));
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(1); // legacy BM128 owns the layer
        CHECK(!fk::fitq_moe_pf_all_p31_eligible(moe_params(F, T, 0x7Fu, 128u), P, T));
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
        fk::fitq_p31_moe_set_pf_all_override_for_test(0);
        CHECK(!fk::fitq_moe_pf_all_p31_eligible(moe_params(F, T, 0x7Fu, 128u), P, T));
        fk::fitq_p31_moe_set_pf_all_override_for_test(1);
        // BM128 iff total_pairs >= 64 * E.
        CHECK(fk::fitq_moe_pf_all_p31_uses_bm128(moe_params(F, 2048u, 0x7Fu, 128u), 64u * 256u));
        CHECK(!fk::fitq_moe_pf_all_p31_uses_bm128(moe_params(F, 2048u, 0x7Fu, 128u), 64u * 256u - 1u));
    }
    set_all(-1, -1, -1);
    std::printf("  ok   p31w1 knobs + counters + eligibility predicates\n");
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w1-2] decode: unified w13 + fused comb (bit-exact) incl. shared expert, fallbacks, rows_exact.
// ------------------------------------------------------------------------------------------------------------------
inline void dec_case(const Fx& F, uint32_t T, uint32_t rot_out, bool with_shared, bool concentrated, uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, concentrated);
    Ws ref = alloc_ws(F, in), got = alloc_ws(F, in);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, rot_out);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, rot_out);
    mp2.reuse_tiles = true;
    auto d_c2 = dalloc(size_t(T) * F.H * 4u), d_c3 = dalloc(size_t(T) * F.H * 4u);
    const fk::FitqBf16SharedArgs sh_ref = sh_args(F, in, ref);
    const fk::FitqBf16SharedArgs sh_got = sh_args(F, in, got);
    const fk::FitqBf16SharedArgs sh_c2  = sh_args(F, in, ref, d_c2.dev_ptr()); // comb on the LEGACY mid / shared
    const fk::FitqBf16SharedArgs sh_c3  = sh_args(F, in, ref, d_c3.dev_ptr());
    const fk::FitqBf16SharedArgs* sp_ref = with_shared ? &sh_ref : nullptr;
    const fk::FitqBf16SharedArgs* sp_got = with_shared ? &sh_got : nullptr;

    // Reference: legacy w13 + legacy w2 + scatter combine (canonical k = 0..7 order).
    set_all(0, 0, 0);
    prep(F, in);
    w13_legacy(F, in, ref, mp13, T, sp_ref);
    w2_legacy(F, in, ref, mp2, T);
    combine_legacy(F, in, ref, sp_ref);

    // P31 chain on identical routing.
    set_all(1, 1, 1);
    fk::fitq_p31_moe_reset_counters_for_test();
    w13_p31(F, in, got, mp13, T, sp_got);
    const fk::FitqP31MoeCounters c1 = fk::fitq_p31_moe_counters();
    const bool ran = comb_p31(F, in, got, mp2, got.d_out.dev_ptr(), sp_got);
    const fk::FitqP31MoeCounters c2 = fk::fitq_p31_moe_counters();
    // Comb on the legacy `mid` into a second buffer, twice (run-to-run determinism; zero atomics).
    const bool ran2 = comb_p31(F, in, ref, mp2, d_c2.dev_ptr(), with_shared ? &sh_c2 : nullptr);
    const bool ran3 = comb_p31(F, in, ref, mp2, d_c3.dev_ptr(), with_shared ? &sh_c3 : nullptr);
    sync();

    const std::string tag = "p31w1 dec m13=" + hex2(F.mask13) + " m2=" + hex2(F.mask2) + " T=" + std::to_string(T) +
                            " rot_out=" + std::to_string(rot_out) + (concentrated ? " conc" : " rand") +
                            (with_shared ? " +shared Is=" + std::to_string(F.Is) : "");
    CHECK(ran && ran2 && ran3);
    CHECK(c1.dec_w13 == 1u && c1.dec_w13_shared == (with_shared ? 1u : 0u) &&
          c1.dec_w13_all == (expect_kct(F.mask13) == -4 ? 1u : 0u) && c1.w2_comb == 0u);
    CHECK(c2.w2_comb == 1u && c2.w2_comb_shared == (with_shared ? 1u : 0u));
    cmp_mid(tag, got, ref, in.P, F.I);
    if (with_shared) cmp_shared(tag, got, ref, T, F.Is);
    const size_t ob = size_t(T) * F.H * 4u;
    bits(tag + " out == legacy w2 + combine", got.d_out, ref.d_out, ob);
    bits(tag + " comb(legacy mid) == legacy", d_c2, ref.d_out, ob);
    bits(tag + " comb run-to-run", d_c3, d_c2, ob);
    CHECK(count_nonfinite(dl<float>(got.d_out.view(), size_t(T) * F.H)) == 0u);

    // Gate-0 fallbacks: nothing P31 launches; `w13` forwards to the legacy / P30W2 launcher, comb returns false.
    fk::fitq_p31_moe_reset_counters_for_test();
    fk::fitq_p31_moe_set_dec_unified_override_for_test(0);
    fk::fitq_p31_moe_set_w2_comb_override_for_test(0);
    Ws fb = alloc_ws(F, in);
    const fk::FitqBf16SharedArgs sh_fb = sh_args(F, in, fb);
    w13_p31(F, in, fb, mp13, T, with_shared ? &sh_fb : nullptr);
    CHECK(!comb_p31(F, in, fb, mp2, fb.d_out.dev_ptr(), with_shared ? &sh_fb : nullptr));
    sync();
    const fk::FitqP31MoeCounters c3 = fk::fitq_p31_moe_counters();
    CHECK(c3.dec_w13 == 0u && c3.w2_comb == 0u);
    cmp_mid(tag + " fallback", fb, ref, in.P, F.I);
    set_all(-1, -1, -1);
    std::printf("  ok   %s\n", tag.c_str());
}

// rows_exact: the row of a T = 1 call == the same token's row inside a T = 4 call (canonical slot order, no cross-token
// dependence).
inline void rows_exact_case(const Fx& F, bool with_shared, uint64_t seed) {
    Rng r(seed);
    In in4 = make_in(r, F, 4u, /*concentrated=*/true);
    In in1 = make_in(r, F, 1u, /*concentrated=*/false);
    {
        const auto ids = dl<int32_t>(in4.d_ids.view(), size_t(4u) * kK);
        const auto wts = dl<float>(in4.d_wts.view(), size_t(4u) * kK);
        const auto x   = dl<uint16_t>(in4.d_x.view(), size_t(F.H));
        upload_bytes(in1.d_ids.view(), ids.data(), size_t(kK) * 4u);
        upload_bytes(in1.d_wts.view(), wts.data(), size_t(kK) * 4u);
        upload_bytes(in1.d_x.view(), x.data(), size_t(F.H) * 2u);
    }
    Ws w4 = alloc_ws(F, in4), w1 = alloc_ws(F, in1);
    set_all(1, 1, 1);
    for (int pass = 0; pass < 2; ++pass) {
        In& in = (pass == 0) ? in4 : in1;
        Ws& w  = (pass == 0) ? w4 : w1;
        const uint32_t T = in.T;
        const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
        const fk::FitqMoeParams mp2  = moe_params(F, T, F.mask2, 128u);
        const fk::FitqBf16SharedArgs sh = sh_args(F, in, w);
        prep(F, in);
        w13_p31(F, in, w, mp13, T, with_shared ? &sh : nullptr);
        CHECK(comb_p31(F, in, w, mp2, w.d_out.dev_ptr(), with_shared ? &sh : nullptr));
    }
    sync();
    const std::string tag = std::string("p31w1 rows_exact T=1 == row 0 of T=4") + (with_shared ? " +shared" : "");
    check_bits(tag.c_str(), dl<uint8_t>(w1.d_out.view(), size_t(F.H) * 4u).data(),
               dl<uint8_t>(w4.d_out.view(), size_t(F.H) * 4u).data(), size_t(F.H) * 4u);
    set_all(-1, -1, -1);
    std::printf("  ok   %s\n", tag.c_str());
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w1-3] prefill: single-launch w2 (BM64 kernel / BM128-BK128), bit-exact y_pair, atomic variant.
// ------------------------------------------------------------------------------------------------------------------
inline void pf_case(const Fx& F, uint32_t T, bool expect_bm128, uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, /*concentrated=*/false);
    Ws ref = alloc_ws(F, in);
    auto d_y = dalloc(size_t(in.P) * F.H * 2u);
    auto d_at = dalloc(size_t(T) * F.H * 4u);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;

    set_all(0, 0, 0);
    prep(F, in);
    w13_legacy(F, in, ref, mp13, T, nullptr);
    w2_legacy(F, in, ref, mp2, T);
    combine_legacy(F, in, ref, nullptr);

    const std::string tag = "p31w1 pf m13=" + hex2(F.mask13) + " m2=" + hex2(F.mask2) + " I=" + std::to_string(F.I) +
                            " T=" + std::to_string(T) + " count~" + std::to_string(in.P / F.E) +
                            (expect_bm128 ? " BM128" : " BM64");
    CHECK(fk::fitq_moe_pf_all_p31_uses_bm128(mp2, in.P) == expect_bm128);

    // Gate OFF => verbatim `launch_fitq_moe_w2_p30w2` (the BM64 list from `w13` is still in `ref.d_tile`).
    fk::fitq_p31_moe_reset_counters_for_test();
    w2_p31(F, in, ref, mp2, T, d_y.dev_ptr());
    sync();
    CHECK(fk::fitq_p31_moe_counters().pf_w2 == 0u);
    bits(tag + " gate-0 fallback y_pair", d_y, ref.d_y, size_t(in.P) * F.H * 2u);

    // P31 `y_pair`: ONE launch, any code_mask.
    set_all(0, 0, 1);
    fk::fitq_p31_moe_reset_counters_for_test();
    auto d_y2 = dalloc(size_t(in.P) * F.H * 2u);
    w2_p31(F, in, ref, mp2, T, d_y2.dev_ptr());
    const fk::FitqP31MoeCounters c1 = fk::fitq_p31_moe_counters();
    sync();
    CHECK(c1.pf_w2 == 1u);
    CHECK(c1.pf_w2_bm128 == (expect_bm128 ? 1u : 0u) && c1.pf_w2_bm64 == (expect_bm128 ? 0u : 1u));
    CHECK(c1.pf_tiles_bm128 == (expect_bm128 ? 1u : 0u) && c1.pf_w2_atomic == 0u);
    bits(tag + " y_pair == legacy", d_y2, ref.d_y, size_t(in.P) * F.H * 2u);

    // Atomic variant (BF16-rounded terms): only the FP32 add order differs from `y_pair + combine`.
    std::vector<float> junk(size_t(T) * F.H, 12345.0f);
    upload_bytes(d_at.view(), junk.data(), junk.size() * 4u);
    fk::fitq_p31_moe_reset_counters_for_test();
    const bool ran = w2_atomic_p31(F, in, ref, mp2, T, d_at.dev_ptr());
    const fk::FitqP31MoeCounters c2 = fk::fitq_p31_moe_counters();
    sync();
    CHECK(ran);
    CHECK(c2.pf_w2 == 1u && c2.pf_w2_atomic == 1u && c2.pf_dst_init == 1u);
    check_close(tag + " atomic", dl<float>(d_at.view(), size_t(T) * F.H), dl<float>(ref.d_out.view(), size_t(T) * F.H),
                1e-4);
    set_all(-1, -1, -1);
    std::printf("  ok   %s\n", tag.c_str());
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w1-4] HipGraph capture / replay: counter invariance + replay == eager.
// ------------------------------------------------------------------------------------------------------------------
inline bool deterministic_prep(uint32_t P, uint32_t E) {
    return (E <= 128u && P <= 256u) || (E == 256u && P <= 512u);
}

inline bool same(const fk::FitqP31MoeCounters& a, const fk::FitqP31MoeCounters& b) {
    return a.dec_w13 == b.dec_w13 && a.dec_w13_shared == b.dec_w13_shared && a.dec_w13_all == b.dec_w13_all &&
           a.w2_comb == b.w2_comb && a.w2_comb_shared == b.w2_comb_shared && a.pf_w2 == b.pf_w2 &&
           a.pf_w2_bm128 == b.pf_w2_bm128 && a.pf_w2_bm64 == b.pf_w2_bm64 && a.pf_w2_atomic == b.pf_w2_atomic &&
           a.pf_tiles_bm128 == b.pf_tiles_bm128 && a.pf_dst_init == b.pf_dst_init;
}

inline fk::FitqP31MoeCounters diff(const fk::FitqP31MoeCounters& a, const fk::FitqP31MoeCounters& b) {
    fk::FitqP31MoeCounters d{};
    d.dec_w13 = a.dec_w13 - b.dec_w13; d.dec_w13_shared = a.dec_w13_shared - b.dec_w13_shared;
    d.dec_w13_all = a.dec_w13_all - b.dec_w13_all; d.w2_comb = a.w2_comb - b.w2_comb;
    d.w2_comb_shared = a.w2_comb_shared - b.w2_comb_shared; d.pf_w2 = a.pf_w2 - b.pf_w2;
    d.pf_w2_bm128 = a.pf_w2_bm128 - b.pf_w2_bm128; d.pf_w2_bm64 = a.pf_w2_bm64 - b.pf_w2_bm64;
    d.pf_w2_atomic = a.pf_w2_atomic - b.pf_w2_atomic; d.pf_tiles_bm128 = a.pf_tiles_bm128 - b.pf_tiles_bm128;
    d.pf_dst_init = a.pf_dst_init - b.pf_dst_init;
    return d;
}

// Graph-shaped chains (`max_rows = T` like the graph; the activations are quantized outside the captured region).
inline void chain(const Fx& F, In& in, Ws& w, bool decode, bool with_shared) {
    const uint32_t T = in.T;
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;
    const fk::FitqBf16SharedArgs sh = sh_args(F, in, w);
    group(F, in);
    if (decode) {
        w13_p31(F, in, w, mp13, T, with_shared ? &sh : nullptr);
        CHECK(comb_p31(F, in, w, mp2, w.d_out.dev_ptr(), with_shared ? &sh : nullptr));
    } else {
        w13_p30w2(F, in, w, mp13, T);
        w2_p31(F, in, w, mp2, T, w.d_y.dev_ptr());
        combine_legacy(F, in, w, nullptr);
    }
}

inline void graph_case(const Fx& F, uint32_t T, bool decode, bool with_shared, uint64_t seed) {
    Rng r(seed);
    In ing = make_in(r, F, T, /*concentrated=*/false);
    In ine = make_in(r, F, T, /*concentrated=*/false);
    Ws wg = alloc_ws(F, ing), we = alloc_ws(F, ine);
    set_all(1, 1, 1);
    quant(F, ing);
    quant(F, ine);
    sync();
    fk::fitq_p31_moe_reset_counters_for_test();
    const fk::FitqP31MoeCounters c0 = fk::fitq_p31_moe_counters();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    chain(F, ing, wg, decode, with_shared);
    CHECK_OK(gpu.st->end_capture(&exec));
    const fk::FitqP31MoeCounters cap = diff(fk::fitq_p31_moe_counters(), c0);
    if (decode) {
        CHECK(cap.dec_w13 == 1u && cap.w2_comb == 1u && cap.pf_w2 == 0u);
        CHECK(cap.dec_w13_shared == (with_shared ? 1u : 0u) && cap.w2_comb_shared == (with_shared ? 1u : 0u));
    } else {
        CHECK(cap.pf_w2 == 1u && cap.dec_w13 == 0u && cap.w2_comb == 0u);
    }
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        // New routing / activations on the DEVICE (identical for the graph and the eager inputs).
        const auto ids = make_routing(r, T, F.E, decode && rep == 1);
        const auto x   = rand_bf16(r, size_t(T) * F.H, 0.3f);
        std::vector<float> wts(size_t(T) * kK);
        for (auto& wv : wts) wv = 0.02f + 0.2f * static_cast<float>(r.uni());
        for (In* p : {&ing, &ine}) {
            upload_bytes(p->d_ids.view(), ids.data(), ids.size() * 4u);
            upload_bytes(p->d_wts.view(), wts.data(), wts.size() * 4u);
            upload_bytes(p->d_x.view(), x.data(), x.size() * 2u);
            quant(F, *p);
        }
        const fk::FitqP31MoeCounters before = fk::fitq_p31_moe_counters();
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        CHECK(same(fk::fitq_p31_moe_counters(), before)); // replays never touch the host counters
        chain(F, ine, we, decode, with_shared);
        sync();
        CHECK(same(diff(fk::fitq_p31_moe_counters(), before), cap)); // eager adds exactly the capture delta
        const std::string tag = std::string("p31w1 graph ") + (decode ? "dec" : "pf") + " T=" + std::to_string(T) +
                                (with_shared ? " +shared" : "") + " replay " + std::to_string(rep) + " == eager";
        bits(tag + " exp_off", ing.d_off, ine.d_off, size_t(F.E + 1u) * 4u);
        if (decode && deterministic_prep(ing.P, F.E)) {
            bits(tag + " out", wg.d_out, we.d_out, size_t(T) * F.H * 4u);
        } else {
            check_close(tag + " out", dl<float>(wg.d_out.view(), size_t(T) * F.H),
                        dl<float>(we.d_out.view(), size_t(T) * F.H), 1e-6);
        }
    }
    set_all(-1, -1, -1);
    std::printf("  ok   p31w1 graph %s T=%u%s (2 replays == eager, counters capture-only)\n", decode ? "dec" : "pf", T,
                with_shared ? " +shared" : "");
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w2-1] MAGNETO_FITQ_MOE_W2_BM64_1PASS_P31W2: ONE kCT = -1 BM64 `w2` launch through `launch_fitq_moe_w2_p30w2`.
// ------------------------------------------------------------------------------------------------------------------
inline void w2_1pass_case(const Fx& F, uint32_t T, bool p30w2_unified, bool expect_1pass, uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, /*concentrated=*/false);
    Ws w = alloc_ws(F, in);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;
    auto d_y1 = dalloc(size_t(in.P) * F.H * 2u);
    set_all(0, 0, 0);
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(p30w2_unified ? 1 : 0);
    prep(F, in);
    w13_legacy(F, in, w, mp13, T, nullptr); // leaves the BM64 list
    auto w2_p30w2 = [&](void* y) {
        fk::launch_fitq_moe_w2_p30w2(gpu.st->native_handle(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(),
                                     in.d_off.dev_ptr(), F.d_s2.dev_ptr(),
                                     static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()), F.d_sr2.dev_ptr(),
                                     F.d_os2.dev_ptr(), w.d_tile.dev_ptr(), y, in.P, T, mp2);
    };
    fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(0);
    fk::fitq_p31_moe_w2_bm64_1pass_reset_counters_for_test();
    w2_p30w2(w.d_y.dev_ptr()); // legacy -2 / -3 (or -2 / 4 / 6) split
    CHECK(fk::fitq_p31_moe_w2_bm64_1pass_counters().launches == 0u);
    fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(1);
    CHECK(fk::fitq_moe_w2_bm64_1pass_p31w2_eligible(mp2, in.P, T) == expect_1pass);
    w2_p30w2(d_y1.dev_ptr());
    const fk::FitqP31MoeW2OnePassCounters c = fk::fitq_p31_moe_w2_bm64_1pass_counters();
    sync();
    const std::string tag = "p31w2 w2 1-pass m2=" + hex2(F.mask2) + " T=" + std::to_string(T) +
                            (p30w2_unified ? " (vs P30W2 -2/-3)" : " (vs legacy split)");
    CHECK(c.launches == (expect_1pass ? 1u : 0u));
    CHECK(c.saved == (expect_1pass ? 2u : 0u)); // vs the 3-launch legacy t46 split (-2 / 4 / 6) of a 0x7F layer
    bits(tag + " y_pair", d_y1, w.d_y, size_t(in.P) * F.H * 2u);
    // Tile list untouched by the 1-pass launch (reuse rule): a second launch on it is still bit-identical.
    if (expect_1pass) {
        auto d_y2 = dalloc(size_t(in.P) * F.H * 2u);
        w2_p30w2(d_y2.dev_ptr());
        sync();
        bits(tag + " y_pair (reused list)", d_y2, w.d_y, size_t(in.P) * F.H * 2u);
    }
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(0);
    fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(-1);
    std::printf("  ok   %s\n", tag.c_str());
}

} // namespace p31w1_moe_test

[[maybe_unused]] void test_p31w1_fitq_moe() {
    std::printf("[p31w1] FITQ P31 Wave 1 MoE: unified decode w13, zero-atomic w2 + combine, single-launch prefill w2 "
                "(A/B, launch accounting, HipGraph)\n");
    namespace t = p31w1_moe_test;
    const t::Guard guard;
    t::pin_legacy();
    magneto::kernels::fitq_p31_moe_reset_counters_for_test();

    // [p31w1-1]
    t::knob_cases();
    t::pin_legacy(); // knob_cases flips several of the pins

    // [p31w1-2] decode: mixed t4 + t6 + other (0x7F) and t4 / t6 only (0x50).
    {
        uint64_t seed = 0x31B20000ULL;
        for (const uint32_t layout : {0x7Fu, 0x50u}) {
            Rng r(0x31B21000ULL + layout);
            const t::Fx F = t::make_fx(r, 32u, 2048u, 256u, 256u, layout, layout);
            for (const uint32_t T : {1u, 4u, 16u}) {
                for (const uint32_t rot_out : {128u, 1u}) {
                    t::dec_case(F, T, rot_out, /*with_shared=*/false, /*concentrated=*/true, ++seed);
                }
                t::dec_case(F, T, 128u, /*with_shared=*/true, /*concentrated=*/true, ++seed);
                t::dec_case(F, T, 128u, /*with_shared=*/true, /*concentrated=*/false, ++seed);
                t::dec_case(F, T, 128u, /*with_shared=*/false, /*concentrated=*/false, ++seed);
            }
            t::dec_case(F, 2u, 128u, /*with_shared=*/false, /*concentrated=*/true, ++seed); // rows == 2 SIMT tile
            t::rows_exact_case(F, /*with_shared=*/false, ++seed);
            t::rows_exact_case(F, /*with_shared=*/true, ++seed);
        }
        // Layers whose gate_up and down code masks differ (t4 only / t6 only / t4 + t6 vs all-7).
        Rng r(0x31B22000ULL);
        const t::Fx Fa = t::make_fx(r, 32u, 2048u, 256u, 256u, 0x10u, 0x7Fu);
        t::dec_case(Fa, 16u, 128u, /*with_shared=*/true, /*concentrated=*/true, ++seed);
        const t::Fx Fb = t::make_fx(r, 32u, 2048u, 256u, 256u, 0x7Fu, 0x40u);
        t::dec_case(Fb, 4u, 128u, /*with_shared=*/false, /*concentrated=*/true, ++seed);
        const t::Fx Fc = t::make_fx(r, 32u, 2048u, 256u, 512u, 0x50u, 0x50u); // Is = 512 shared expert
        t::dec_case(Fc, 16u, 128u, /*with_shared=*/true, /*concentrated=*/true, ++seed);
    }

    // [p31w1-3] prefill: E = 16 => T = 80 (count ~40, BM64), 128 (count 64) and 512 (count 256) (BM128 / BK128).
    {
        uint64_t seed = 0x31B30000ULL;
        for (const uint32_t layout : {0x7Fu, 0x50u}) {
            Rng r(0x31B31000ULL + layout);
            const t::Fx F = t::make_fx(r, 16u, 2048u, 256u, 256u, layout, layout);
            t::pf_case(F, 80u, /*expect_bm128=*/false, ++seed);
            t::pf_case(F, 128u, /*expect_bm128=*/true, ++seed);
            t::pf_case(F, 512u, /*expect_bm128=*/true, ++seed);
        }
        Rng r(0x31B32000ULL);
        const t::Fx F512 = t::make_fx(r, 16u, 2048u, 512u, 256u, 0x7Fu, 0x7Fu);
        t::pf_case(F512, 128u, /*expect_bm128=*/true, ++seed);
        const t::Fx Fm = t::make_fx(r, 16u, 2048u, 256u, 256u, 0x50u, 0x10u); // down = t4 only (kCT = 4)
        t::pf_case(Fm, 256u, /*expect_bm128=*/true, ++seed);
    }

    // [p31w2-1] single-launch BM64 `w2` (mixed t4 + t6 + other: saves 1 launch vs P30W2 unified, 2 vs the legacy split).
    {
        uint64_t seed = 0x31C10000ULL;
        Rng r(0x31C11000ULL);
        const t::Fx Fm = t::make_fx(r, 16u, 2048u, 256u, 256u, 0x7Fu, 0x7Fu);
        for (const uint32_t T : {80u, 512u}) {
            t::w2_1pass_case(Fm, T, /*p30w2_unified=*/true, /*expect_1pass=*/true, ++seed);
            t::w2_1pass_case(Fm, T, /*p30w2_unified=*/false, /*expect_1pass=*/true, ++seed);
        }
        const t::Fx Ft = t::make_fx(r, 16u, 2048u, 256u, 256u, 0x7Fu, 0x50u); // t4 + t6 only down: stays kCT = -3
        t::w2_1pass_case(Ft, 80u, /*p30w2_unified=*/true, /*expect_1pass=*/false, ++seed);
    }

    // [p31w1-4] HipGraph.
    {
        Rng r(0x31B40000ULL);
        const t::Fx Fd = t::make_fx(r, 32u, 2048u, 256u, 256u, 0x7Fu, 0x7Fu);
        t::graph_case(Fd, 16u, /*decode=*/true, /*with_shared=*/true, 0x31B41000ULL);
        t::graph_case(Fd, 4u, /*decode=*/true, /*with_shared=*/false, 0x31B42000ULL);
        t::graph_case(Fd, 1u, /*decode=*/true, /*with_shared=*/true, 0x31B43000ULL);
        const t::Fx Fp = t::make_fx(r, 16u, 2048u, 256u, 256u, 0x7Fu, 0x7Fu);
        t::graph_case(Fp, 128u, /*decode=*/false, /*with_shared=*/false, 0x31B44000ULL);
        t::graph_case(Fp, 512u, /*decode=*/false, /*with_shared=*/false, 0x31B45000ULL);
    }
    magneto::kernels::fitq_p31_moe_reset_counters_for_test();
}
