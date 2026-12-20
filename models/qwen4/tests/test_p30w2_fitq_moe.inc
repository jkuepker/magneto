// models/qwen4/tests/test_p30w2_fitq_moe.inc — [p30w2] Phase 30 Wave 2 FITQ MoE property tests (gfx1201).
//
// NOT a standalone TU. `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (next to the other
// `test_p*.inc` lines, before `main`), AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`,
// `Rng`, `rand_u32`, `f2b`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`, `fitq_code_spec`, `q4_align256`,
// `moe_shared_workspace_bytes`). It closes / reopens that anonymous namespace ONCE to include the pure C++20 headers
// `fitq_p30w2_moe.hpp` / `fitq_wmma_p30.hpp` at namespace scope (`#pragma once` => order-independent w.r.t. the other
// `.inc` files) and keeps every helper in namespace `p30w2t`.
// Wire-up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p30w2_fitq_moe.inc"   // after the other P30 `.inc` lines, before the closing `} // namespace`
//     test_p30w2_fitq_moe();               // in main(), after the P30 tests
//
// Every override touched here is pinned per run and restored by an RAII guard; P30W2 launch counters prove the new
// kernels actually ran (a silent fallback would otherwise compare the reference with itself).
//   [p30w2-1] knobs: override round trips (0 / 1 / -1 -> env default ON, exactly "0" disables), eligibility predicates.
//   [p30w2-2] `MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2`: atomic `w2` vs legacy `w2` + `scatter_combine` on IDENTICAL `w13`
//             outputs; BM16 decode (T in {1, 2, 4, 8, 16}, BF16 shared seed Is in {256, 512}, no shared + memset, caller
//             pre-seeded) and BM64 prefill (T in {128, 512}, PF_UNIFIED on / off). `rel_l2 < 1e-4`, `nonfinite == 0`.
//             Ineligible contracts (BF16 `sh_out`, `sh_out != dst`) launch NOTHING.
//   [p30w2-3] `MAGNETO_FITQ_MOE_DEC_W13_P30W2`: I = 256, w2_rot_in = 256, T in {2, 4, 8, 16}, mixed t4 / t6 and all-7,
//             rot_out in {1, 128}, shared co-dispatch off / on: `mid_bf16`, `mid_a8`, `mid_amax`, `mid_suma` (+ shared
//             `mid` / `sg`) BIT-EXACT vs the legacy `tiled_gather` `w13` + `k_fitq_rotate_quant_a8_expert_fast256`.
//   [p30w2-4] `MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2`: T in {128, 512}, I in {256, 512}, mixed t4 / t6 (0x50) and 0x7F:
//             `mid_*`, `y_pair` and the F32 combine BIT-EXACT vs the legacy P17 split; launch counts (1 or 2 passes).
//   [p30w2-5] HipGraph capture / replay (routing + activations changed on the device between replays) == eager for the
//             full decode chain (dec `w13` + shared + atomic `w2` + seed) and the prefill chain (unified + memset + atomic).

} // namespace
#include "fitq_p30w2_moe.hpp"
#include "fitq_p31_moe.hpp"
#include "fitq_wmma_p30.hpp"
namespace {

namespace p30w2t {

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
        fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(-1);
        fk::fitq_set_moe_dec_w13_p30w2_override_for_test(-1);
        fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(-1);
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(-1);
        fk::fitq_set_moe_pf_p30_override_for_test(-1);
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
        fk::fitq_set_shared_fuse_p24_override_for_test(-1);
        fk::fitq_set_t46_pf_p17_override_for_test(-1);
        fk::fitq_reset_p30w2_counters_for_test();
    }
};

// The P30W2 gates: default ON, exactly "0" disables.
inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}
inline bool env_default_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline std::string hex2(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "0x%02X", v);
    return std::string(b);
}

inline std::vector<int8_t> rand_i8(Rng& r, size_t n) {
    std::vector<int8_t> v(n);
    for (auto& x : v) x = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
    return v;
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

// `rel_l2 < tol` AND zero non-finite values in `got` (a NaN would make `rel_l2` NaN and fail the comparison anyway).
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

// ------------------------------------------------------------------------------------------------------------------
// Fixtures.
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

// Routing: `concentrated` => expert 0 owns ALL T rows (BM16 WMMA path for T >= 3, strip 1 for T > 8) and the other
// slots spread over experts 1..E-1 (mostly 1..2-row SIMT tiles); else top-K distinct random experts per token.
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

// Per-call inputs + the SHARED routing prep (`group_prep` result reused by every variant of a case, so sorted buffers
// compare bit-for-bit even when the multi-block prep orders pairs by atomic arrival).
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

// x -> rot128 A8 (the graph's `launch_fitq_rotate_quant_a8`), then `group_prep`.
inline void prep(const Fx& F, In& in) {
    void* st = gpu.st->native_handle();
    fk::launch_fitq_rotate_quant_a8(st, in.d_x.dev_ptr(), F.d_sin13.dev_ptr(), in.d_a8.dev_ptr(), in.d_amax.dev_ptr(),
                                    in.d_suma.dev_ptr(), in.T, F.H, 128u);
    fk::launch_fitq_moe_group_prep(st, in.d_ids.dev_ptr(), in.d_cnt.dev_ptr(), in.d_off.dev_ptr(), in.d_pos.dev_ptr(),
                                   in.d_src.dev_ptr(), in.T, F.E, kK);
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
inline fk::FitqBf16SharedArgs sh_args(const Fx& F, const In& in, Ws& w, bool out_is_f32, void* sh_out = nullptr) {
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
    a.sh_out_is_f32 = out_is_f32;
    a.enable        = true;
    return a;
}

// Legacy `w13` (`tiled_gather`, the launcher every P30W2 path falls back to).
inline void w13_legacy(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp13, uint32_t max_rows,
                       const fk::FitqBf16SharedArgs* sh) {
    void* st = gpu.st->native_handle();
    fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
        st, in.d_a8.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(), in.d_src.dev_ptr(),
        w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), in.d_off.dev_ptr(),
        F.d_s13.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr()), F.d_sr13.dev_ptr(),
        F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), F.I == 256u ? 256u : 128u, w.d_tile.dev_ptr(), w.d_mid.dev_ptr(),
        w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.P, max_rows, mp13, nullptr, sh);
}

inline void w13_p30w2(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp13, uint32_t max_rows,
                      const fk::FitqBf16SharedArgs* sh) {
    void* st = gpu.st->native_handle();
    fk::launch_fitq_moe_w13_p30w2(
        st, in.d_a8.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(), in.d_src.dev_ptr(),
        w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), in.d_off.dev_ptr(),
        F.d_s13.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr()), F.d_sr13.dev_ptr(),
        F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), F.I == 256u ? 256u : 128u, w.d_tile.dev_ptr(), w.d_mid.dev_ptr(),
        w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.P, max_rows, mp13, nullptr, sh);
}

// Legacy `w2` (BF16 `y_pair`, reusing the `w13` tile list) + the graph's F32 scatter combine (+ fused shared down).
inline void w2_legacy_combine(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp2, uint32_t max_rows,
                              const fk::FitqBf16SharedArgs* sh) {
    void* st = gpu.st->native_handle();
    fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(),
                                             in.d_off.dev_ptr(), F.d_s2.dev_ptr(),
                                             static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()),
                                             F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(), w.d_tile.dev_ptr(), w.d_y.dev_ptr(),
                                             in.P, max_rows, mp2);
    fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_y.dev_ptr(), in.d_pos.dev_ptr(), w.d_out.dev_ptr(), in.T, kK, F.H,
                                             /*out_is_f32=*/true, sh);
}

inline bool w2_atomic(const Fx& F, const In& in, Ws& w, const fk::FitqMoeParams& mp2, uint32_t max_rows,
                      void* dst, const fk::FitqBf16SharedArgs* sh, bool pre_seeded = false) {
    void* st = gpu.st->native_handle();
    return fk::launch_fitq_moe_w2_atomic_sh_p30w2(
        st, w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), in.d_off.dev_ptr(), F.d_s2.dev_ptr(),
        static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()), F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(),
        in.d_src.dev_ptr(), w.d_tile.dev_ptr(), dst, in.P, max_rows, mp2, sh, pre_seeded);
}

inline void cmp_mid(const std::string& tag, const Ws& got, const Ws& ref, uint32_t P, uint32_t I) {
    check_bits((tag + " mid_bf16").c_str(), dl<uint8_t>(got.d_mid.view(), size_t(P) * I * 2u).data(),
               dl<uint8_t>(ref.d_mid.view(), size_t(P) * I * 2u).data(), size_t(P) * I * 2u);
    check_bits((tag + " mid_a8").c_str(), dl<uint8_t>(got.d_m8.view(), size_t(P) * I).data(),
               dl<uint8_t>(ref.d_m8.view(), size_t(P) * I).data(), size_t(P) * I);
    check_bits((tag + " mid_amax").c_str(), dl<uint8_t>(got.d_mmax.view(), size_t(P) * 4u).data(),
               dl<uint8_t>(ref.d_mmax.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
    check_bits((tag + " mid_suma").c_str(), dl<uint8_t>(got.d_msum.view(), size_t(P) * 4u).data(),
               dl<uint8_t>(ref.d_msum.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
}

inline void cmp_shared(const std::string& tag, const Ws& got, const Ws& ref, uint32_t T, uint32_t Is) {
    const size_t mid_b = size_t(T) * Is * 2u;
    const size_t sg_o  = q4_align256(uint64_t(T) * Is * 2u);
    const auto g = dl<uint8_t>(got.d_sh_ws.view(), sg_o + size_t(T) * 4u);
    const auto f = dl<uint8_t>(ref.d_sh_ws.view(), sg_o + size_t(T) * 4u);
    check_bits((tag + " shared mid").c_str(), g.data(), f.data(), mid_b);
    check_bits((tag + " shared sg").c_str(), g.data() + sg_o, f.data() + sg_o, size_t(T) * 4u);
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-1] knobs + eligibility.
// ------------------------------------------------------------------------------------------------------------------
inline void knob_cases() {
    struct Knob {
        const char* env;
        void (*set)(int);
        bool (*get)() noexcept;
        bool def_on;
    };
    const Knob knobs[] = {
        {"MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2", fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test,
         fk::fitq_moe_w2_atomic_sh_p30w2_enabled, false},
        {"MAGNETO_FITQ_MOE_DEC_W13_P30W2", fk::fitq_set_moe_dec_w13_p30w2_override_for_test,
         fk::fitq_moe_dec_w13_p30w2_enabled, false},
        {"MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2", fk::fitq_set_moe_pf_unified_p30w2_override_for_test,
         fk::fitq_moe_pf_unified_p30w2_enabled, true},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.get());
        k.set(1);
        CHECK(k.get());
        k.set(-1);
        CHECK(k.get() == (k.def_on ? env_default_on(k.env) : env_default_off(k.env)));
    }

    // Counters: reset => all zero.
    fk::fitq_reset_p30w2_counters_for_test();
    {
        const fk::FitqP30W2Counters c = fk::fitq_p30w2_counters();
        CHECK(c.w2_atomic == 0u && c.w2_atomic_bm16 == 0u && c.w2_atomic_bm64 == 0u && c.shared_seed == 0u &&
              c.dst_memset == 0u && c.dec_w13 == 0u && c.dec_w13_shared == 0u && c.pf_w13 == 0u && c.pf_w2 == 0u);
    }

    Fx F; // shape-only fixture (no device buffers needed by the predicates)
    F.E = 256u; F.H = 2048u; F.I = 256u;

    // (2) decode `w13`.
    fk::fitq_set_moe_dec_w13_p30w2_override_for_test(1);
    {
        const fk::FitqMoeParams p = moe_params(F, 16u, 0x50u, 128u);
        CHECK(fk::fitq_moe_dec_w13_p30w2_eligible(p, 256u, 128u, 16u));
        CHECK(fk::fitq_moe_dec_w13_p30w2_eligible(p, 256u, 8u, 1u));
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(p, 128u, 128u, 16u));  // w2_rot_in != 256
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(p, 256u, 128u, 17u));  // BM64 territory
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(p, 256u, 0u, 16u));    // empty
        fk::FitqMoeParams p512 = p;
        p512.inter_size = 512u;
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(p512, 256u, 128u, 16u)); // TP = 1 (I = 512)
        fk::FitqMoeParams ph = p;
        ph.hidden_size = 2112u;
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(ph, 256u, 128u, 16u));   // H % 128 != 0
        ph.hidden_size = 4096u;
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(ph, 256u, 128u, 16u));   // H > SIMT A-row LDS cap
        fk::fitq_set_moe_dec_w13_p30w2_override_for_test(0);
        CHECK(!fk::fitq_moe_dec_w13_p30w2_eligible(p, 256u, 128u, 16u));
        fk::fitq_set_moe_dec_w13_p30w2_override_for_test(1);
    }

    // (3) unified prefill (BM128 / P30 Slice C pinned OFF, P17 split pinned ON).
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(1);
    fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
    fk::fitq_set_moe_pf_p30_override_for_test(0);
    fk::fitq_set_t46_pf_p17_override_for_test(1);
    {
        const uint32_t T = 4096u, P = T * kK;
        CHECK(fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, T, 0x50u, 128u), P, T));
        CHECK(fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, T, 0x7Fu, 128u), P, T)); // t4 + t6 + others
        for (const uint32_t m : {0x00u, 0x10u, 0x40u, 0x2Fu, 0x3Fu}) {
            CHECK(!fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, T, m, 128u), P, T));
        }
        CHECK(!fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, 16u, 0x50u, 128u), 128u, 16u)); // decode (BM16)
        fk::fitq_set_t46_pf_p17_override_for_test(0); // legacy is already ONE kCT = -1 launch
        CHECK(!fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, T, 0x50u, 128u), P, T));
        fk::fitq_set_t46_pf_p17_override_for_test(1);
        fk::fitq_set_moe_pf_p30_override_for_test(1); // the P30 Slice C opt-in claims t4 / t6-only layers
        CHECK(!fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, T, 0x50u, 128u), P, T));
        fk::fitq_set_moe_pf_p30_override_for_test(0);
        fk::fitq_set_moe_pf_unified_p30w2_override_for_test(0);
        CHECK(!fk::fitq_moe_pf_unified_p30w2_eligible(moe_params(F, T, 0x50u, 128u), P, T));
        fk::fitq_set_moe_pf_unified_p30w2_override_for_test(1);
    }

    // (1) atomic `w2` (pointers are never dereferenced by the predicate; 16-B aligned for the shared contract).
    fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(1);
    fk::fitq_set_shared_fuse_p24_override_for_test(1);
    {
        alignas(16) static uint8_t dummy[4][64];
        void* dst = dummy[0];
        void* src = dummy[1];
        void* tws = dummy[2];
        const fk::FitqMoeParams p = moe_params(F, 16u, 0x50u, 128u);
        CHECK(fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, tws, nullptr));
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, nullptr, src, tws, nullptr));
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, nullptr, tws, nullptr));
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, nullptr, nullptr));
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 0u, 16u, dst, src, tws, nullptr));
        fk::FitqBf16SharedArgs sh{};
        sh.x_bf16 = sh.gate_w = sh.up_w = sh.down_w = sh.gate_inp = dummy[3];
        sh.mid_bf16 = dummy[3];
        sh.sg_f32   = dummy[3];
        sh.sh_out   = dst;
        sh.Is       = 256u;
        sh.sh_out_is_f32 = true;
        sh.enable   = true;
        CHECK(fk::fitq_bf16_shared_fuse_eligible(&sh, 16u, 2048u));
        CHECK(fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, tws, &sh));
        sh.sh_out_is_f32 = false; // TP = 1 BF16 `y`: would need an extra F32 -> BF16 pass => not eligible
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, tws, &sh));
        sh.sh_out_is_f32 = true;
        sh.sh_out = dummy[3]; // shared output elsewhere: the seed would not land in `dst`
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, tws, &sh));
        sh.enable = false;    // caller did not ask for the fused shared expert => plain memset path
        CHECK(fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, tws, &sh));
        const uint32_t T = 4096u;
        CHECK(fk::fitq_moe_w2_atomic_sh_p30w2_eligible(moe_params(F, T, 0x50u, 128u), T * kK, T, dst, src, tws, nullptr));
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(1); // BM128 has no BF16-rounded atomic epilogue
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(moe_params(F, T, 0x50u, 128u), T * kK, T, dst, src, tws, nullptr));
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
        fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(0);
        CHECK(!fk::fitq_moe_w2_atomic_sh_p30w2_eligible(p, 128u, 16u, dst, src, tws, nullptr));
        fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(1);
    }
    std::printf("  ok   p30w2 knobs + counters + eligibility predicates\n");
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-2] atomic `w2` (decode BM16 + prefill BM64).
// ------------------------------------------------------------------------------------------------------------------
// Decode: ONE `w13` (legacy, shared co-dispatch when `with_shared`), then legacy `w2` + combine into `ref.d_out` and the
// atomic `w2` into `got_out` from the SAME `mid_*` / tile list.
inline void atomic_dec_case(const Fx& F, uint32_t T, bool with_shared, uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, /*concentrated=*/(T & 1u) == 0u);
    Ws ref = alloc_ws(F, in);
    auto d_got = dalloc(size_t(T) * F.H * 4u);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;
    const fk::FitqBf16SharedArgs sh_ref = sh_args(F, in, ref, true);
    const fk::FitqBf16SharedArgs sh_got = sh_args(F, in, ref, true, d_got.dev_ptr());
    const fk::FitqBf16SharedArgs* sp_ref = with_shared ? &sh_ref : nullptr;
    const fk::FitqBf16SharedArgs* sp_got = with_shared ? &sh_got : nullptr;

    fk::fitq_set_moe_dec_w13_p30w2_override_for_test(0);
    prep(F, in);
    w13_legacy(F, in, ref, mp13, T, sp_ref);
    w2_legacy_combine(F, in, ref, mp2, T, sp_ref);
    fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(1);
    const fk::FitqP30W2Counters c0 = fk::fitq_p30w2_counters();
    const bool ran = w2_atomic(F, in, ref, mp2, T, d_got.dev_ptr(), sp_got);
    const fk::FitqP30W2Counters c1 = fk::fitq_p30w2_counters();
    sync();

    const std::string tag = "p30w2 atomic dec m2=" + hex2(F.mask2) + " Is=" + std::to_string(F.Is) +
                            " T=" + std::to_string(T) + (with_shared ? " +shared" : "");
    CHECK(ran);
    CHECK(c1.w2_atomic_bm16 == c0.w2_atomic_bm16 + 1u && c1.w2_atomic_bm64 == c0.w2_atomic_bm64);
    CHECK(c1.shared_seed == c0.shared_seed + (with_shared ? 1u : 0u));
    CHECK(c1.dst_memset == c0.dst_memset + (with_shared ? 0u : 1u));
    check_close(tag, dl<float>(d_got.view(), size_t(T) * F.H), dl<float>(ref.d_out.view(), size_t(T) * F.H), 1e-4);

    // Caller pre-seeded `dst` (no shared): result == seed + routed.
    if (!with_shared) {
        std::vector<float> seed_v(size_t(T) * F.H);
        for (auto& v : seed_v) v = static_cast<float>(r.gauss()) * 0.5f;
        upload_bytes(d_got.view(), seed_v.data(), seed_v.size() * 4u);
        const fk::FitqP30W2Counters c2 = fk::fitq_p30w2_counters();
        CHECK(w2_atomic(F, in, ref, mp2, T, d_got.dev_ptr(), nullptr, /*pre_seeded=*/true));
        const fk::FitqP30W2Counters c3 = fk::fitq_p30w2_counters();
        sync();
        CHECK(c3.dst_memset == c2.dst_memset && c3.w2_atomic_bm16 == c2.w2_atomic_bm16 + 1u);
        std::vector<float> want = dl<float>(ref.d_out.view(), size_t(T) * F.H);
        for (size_t i = 0; i < want.size(); ++i) want[i] += seed_v[i];
        check_close(tag + " pre-seeded", dl<float>(d_got.view(), size_t(T) * F.H), want, 1e-4);
    } else {
        // Ineligible shared contracts launch NOTHING (the caller keeps its legacy sequence).
        fk::FitqBf16SharedArgs bad_bf16 = sh_got;
        bad_bf16.sh_out_is_f32 = false;
        fk::FitqBf16SharedArgs bad_dst = sh_got;
        bad_dst.sh_out = ref.d_out.dev_ptr();
        const fk::FitqP30W2Counters c2 = fk::fitq_p30w2_counters();
        CHECK(!w2_atomic(F, in, ref, mp2, T, d_got.dev_ptr(), &bad_bf16));
        CHECK(!w2_atomic(F, in, ref, mp2, T, d_got.dev_ptr(), &bad_dst));
        fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(0);
        CHECK(!w2_atomic(F, in, ref, mp2, T, d_got.dev_ptr(), sp_got));
        fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(1);
        const fk::FitqP30W2Counters c3 = fk::fitq_p30w2_counters();
        CHECK(c3.w2_atomic == c2.w2_atomic && c3.shared_seed == c2.shared_seed && c3.dst_memset == c2.dst_memset);
    }
    std::printf("  ok   %s\n", tag.c_str());
}

// Prefill: legacy `w13` + legacy `w2` + combine as the reference, then the atomic `w2` (memset path) with the unified
// t4 / t6 code-type passes ON and OFF.
inline void atomic_pf_case(const Fx& F, uint32_t T, uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, /*concentrated=*/false);
    Ws ref = alloc_ws(F, in);
    auto d_got = dalloc(size_t(T) * F.H * 4u);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;
    prep(F, in);
    w13_legacy(F, in, ref, mp13, T, nullptr);
    w2_legacy_combine(F, in, ref, mp2, T, nullptr);
    sync();
    const auto want = dl<float>(ref.d_out.view(), size_t(T) * F.H);
    const bool both = (F.mask2 & 0x50u) == 0x50u;
    const uint32_t other = ((F.mask2 & 0x2Fu) != 0u) ? 1u : 0u;
    for (const int uni : {0, 1}) {
        fk::fitq_set_moe_pf_unified_p30w2_override_for_test(uni);
        // Garbage in `dst`: the launcher's memset must clear it.
        std::vector<float> junk(size_t(T) * F.H, 12345.0f);
        upload_bytes(d_got.view(), junk.data(), junk.size() * 4u);
        const fk::FitqP30W2Counters c0 = fk::fitq_p30w2_counters();
        CHECK(w2_atomic(F, in, ref, mp2, T, d_got.dev_ptr(), nullptr));
        const fk::FitqP30W2Counters c1 = fk::fitq_p30w2_counters();
        sync();
        const uint64_t passes = (uni == 1 && both) ? (1u + other) : 1u;
        CHECK(c1.w2_atomic_bm64 == c0.w2_atomic_bm64 + passes && c1.w2_atomic_bm16 == c0.w2_atomic_bm16);
        CHECK(c1.dst_memset == c0.dst_memset + 1u && c1.shared_seed == c0.shared_seed);
        const std::string tag = "p30w2 atomic pf m2=" + hex2(F.mask2) + " I=" + std::to_string(F.I) +
                                " T=" + std::to_string(T) + " unified=" + std::to_string(uni);
        check_close(tag, dl<float>(d_got.view(), size_t(T) * F.H), want, 1e-4);
        std::printf("  ok   %s\n", tag.c_str());
    }
    fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(-1);
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-3] fused-q256 decode `w13` (bit-exact).
// ------------------------------------------------------------------------------------------------------------------
inline void dec_w13_case(const Fx& F, uint32_t T, uint32_t rot_out, bool with_shared, bool concentrated,
                         uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, concentrated);
    Ws ref = alloc_ws(F, in), got = alloc_ws(F, in);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, rot_out);
    const fk::FitqBf16SharedArgs sh_ref = sh_args(F, in, ref, true);
    const fk::FitqBf16SharedArgs sh_got = sh_args(F, in, got, true);
    prep(F, in);
    fk::fitq_set_moe_dec_w13_p30w2_override_for_test(0);
    const fk::FitqP30W2Counters c0 = fk::fitq_p30w2_counters();
    w13_legacy(F, in, ref, mp13, T, with_shared ? &sh_ref : nullptr);
    w13_p30w2(F, in, ref, mp13, T, with_shared ? &sh_ref : nullptr); // gate OFF => the same legacy launch again
    const fk::FitqP30W2Counters c1 = fk::fitq_p30w2_counters();
    fk::fitq_set_moe_dec_w13_p30w2_override_for_test(1);
    w13_p30w2(F, in, got, mp13, T, with_shared ? &sh_got : nullptr);
    const fk::FitqP30W2Counters c2 = fk::fitq_p30w2_counters();
    sync();

    const std::string tag = "p30w2 dec w13 m13=" + hex2(F.mask13) + " T=" + std::to_string(T) +
                            " rot_out=" + std::to_string(rot_out) + (concentrated ? " conc" : " rand") +
                            (with_shared ? " +shared Is=" + std::to_string(F.Is) : "");
    CHECK(c1.dec_w13 == c0.dec_w13);
    CHECK(c2.dec_w13 == c1.dec_w13 + 1u);
    CHECK(c2.dec_w13_shared == c1.dec_w13_shared + (with_shared ? 1u : 0u));
    cmp_mid(tag, got, ref, in.P, F.I);
    if (with_shared) cmp_shared(tag, got, ref, T, F.Is);
    std::printf("  ok   %s\n", tag.c_str());
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-4] unified t4 / t6 prefill `w13` + `w2` (bit-exact).
// ------------------------------------------------------------------------------------------------------------------
inline void pf_unified_case(const Fx& F, uint32_t T, uint64_t seed) {
    Rng r(seed);
    In in = make_in(r, F, T, /*concentrated=*/false);
    Ws ref = alloc_ws(F, in), got = alloc_ws(F, in);
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;
    void* st = gpu.st->native_handle();
    prep(F, in);

    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(0);
    w13_legacy(F, in, ref, mp13, T, nullptr);
    w2_legacy_combine(F, in, ref, mp2, T, nullptr);

    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(1);
    fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(0);  // assert legacy P30W2 pass count
    const fk::FitqP30W2Counters c0 = fk::fitq_p30w2_counters();
    w13_p30w2(F, in, got, mp13, T, nullptr);
    fk::launch_fitq_moe_w2_p30w2(st, got.d_m8.dev_ptr(), got.d_mmax.dev_ptr(), got.d_msum.dev_ptr(), in.d_off.dev_ptr(),
                                 F.d_s2.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr()),
                                 F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(), got.d_tile.dev_ptr(), got.d_y.dev_ptr(), in.P, T,
                                 mp2);
    fk::launch_fitq_moe_scatter_combine_bf16(st, got.d_y.dev_ptr(), in.d_pos.dev_ptr(), got.d_out.dev_ptr(), T, kK, F.H,
                                             /*out_is_f32=*/true, nullptr);
    const fk::FitqP30W2Counters c1 = fk::fitq_p30w2_counters();
    sync();

    const bool e13 = (F.mask13 & 0x50u) == 0x50u, e2 = (F.mask2 & 0x50u) == 0x50u;
    const uint64_t p13 = e13 ? (((F.mask13 & 0x2Fu) != 0u) ? 2u : 1u) : 0u;
    const uint64_t p2  = e2 ? (((F.mask2 & 0x2Fu) != 0u) ? 2u : 1u) : 0u;
    const std::string tag = "p30w2 pf unified m13=" + hex2(F.mask13) + " m2=" + hex2(F.mask2) +
                            " I=" + std::to_string(F.I) + " T=" + std::to_string(T);
    CHECK(c1.pf_w13 == c0.pf_w13 + p13);
    CHECK(c1.pf_w2 == c0.pf_w2 + p2);
    CHECK(c1.dec_w13 == c0.dec_w13);
    cmp_mid(tag, got, ref, in.P, F.I);
    check_bits((tag + " y_pair").c_str(), dl<uint8_t>(got.d_y.view(), size_t(in.P) * F.H * 2u).data(),
               dl<uint8_t>(ref.d_y.view(), size_t(in.P) * F.H * 2u).data(), size_t(in.P) * F.H * 2u);
    const auto gf = dl<float>(got.d_out.view(), size_t(T) * F.H);
    check_bits((tag + " combine f32").c_str(), gf.data(), dl<float>(ref.d_out.view(), size_t(T) * F.H).data(),
               size_t(T) * F.H * 4u);
    CHECK(count_nonfinite(gf) == 0u);
    std::printf("  ok   %s (w13 passes %llu, w2 passes %llu)\n", tag.c_str(), static_cast<unsigned long long>(p13),
                static_cast<unsigned long long>(p2));
    fk::fitq_p31_moe_set_w2_bm64_1pass_override_for_test(-1);
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-5] HipGraph capture / replay == eager.
// ------------------------------------------------------------------------------------------------------------------
// `launch_fitq_moe_group_prep` takes a single-block atomic-free path (=> deterministic pair order inside an expert) for
// `E <= 128 && P <= 256` (and `E == 256 && P <= 512`); the multi-block path orders pairs by atomic arrival.
inline bool deterministic_prep(uint32_t P, uint32_t E) {
    return (E <= 128u && P <= 256u) || (E == 256u && P <= 512u);
}

// Graph-shaped chain: group_prep -> P30W2 `w13` -> atomic `w2` (+ shared seed or memset). `max_rows = T` like the graph.
inline void run_chain(const Fx& F, In& in, Ws& w, bool with_shared) {
    void* st = gpu.st->native_handle();
    const uint32_t T = in.T;
    const fk::FitqMoeParams mp13 = moe_params(F, T, F.mask13, 128u);
    fk::FitqMoeParams mp2 = moe_params(F, T, F.mask2, 128u);
    mp2.reuse_tiles = true;
    const fk::FitqBf16SharedArgs sh = sh_args(F, in, w, true);
    fk::launch_fitq_moe_group_prep(st, in.d_ids.dev_ptr(), in.d_cnt.dev_ptr(), in.d_off.dev_ptr(), in.d_pos.dev_ptr(),
                                   in.d_src.dev_ptr(), T, F.E, kK);
    w13_p30w2(F, in, w, mp13, T, with_shared ? &sh : nullptr);
    const bool ran = w2_atomic(F, in, w, mp2, T, w.d_out.dev_ptr(), with_shared ? &sh : nullptr);
    CHECK(ran);
}

inline void graph_case(const Fx& F, uint32_t T, bool with_shared, uint64_t seed) {
    Rng r(seed);
    In ing = make_in(r, F, T, /*concentrated=*/false);
    In ine = make_in(r, F, T, /*concentrated=*/false);
    Ws wg = alloc_ws(F, ing), we = alloc_ws(F, ine);
    fk::fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(1);
    fk::fitq_set_moe_dec_w13_p30w2_override_for_test(1);
    fk::fitq_set_moe_pf_unified_p30w2_override_for_test(1);
    sync();
    const fk::FitqP30W2Counters c0 = fk::fitq_p30w2_counters();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    run_chain(F, ing, wg, with_shared);
    CHECK_OK(gpu.st->end_capture(&exec));
    const fk::FitqP30W2Counters c1 = fk::fitq_p30w2_counters();
    // One atomic `w2` launch: BM16 (decode), or ONE unified `kCT = -3` BM64 pass (t4 / t6-only `mask2`, prefill).
    CHECK((F.mask2 & 0x7Fu) == 0x50u);
    CHECK(c1.w2_atomic == c0.w2_atomic + 1u);
    CHECK(c1.shared_seed == c0.shared_seed + (with_shared ? 1u : 0u));
    CHECK(c1.dst_memset == c0.dst_memset + (with_shared ? 0u : 1u));
    if (T <= 16u && F.I == 256u) CHECK(c1.dec_w13 == c0.dec_w13 + 1u);
    if (T > 16u) CHECK(c1.pf_w13 == c0.pf_w13 + 1u);
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        // New routing / activations on the DEVICE (identical for the graph and the eager inputs).
        const auto ids = make_routing(r, T, F.E, rep == 1);
        const auto x   = rand_bf16(r, size_t(T) * F.H, 0.3f);
        std::vector<float> wts(size_t(T) * kK);
        for (auto& wv : wts) wv = 0.02f + 0.2f * static_cast<float>(r.uni());
        for (In* p : {&ing, &ine}) {
            upload_bytes(p->d_ids.view(), ids.data(), ids.size() * 4u);
            upload_bytes(p->d_wts.view(), wts.data(), wts.size() * 4u);
            upload_bytes(p->d_x.view(), x.data(), x.size() * 2u);
            fk::launch_fitq_rotate_quant_a8(gpu.st->native_handle(), p->d_x.dev_ptr(), F.d_sin13.dev_ptr(),
                                            p->d_a8.dev_ptr(), p->d_amax.dev_ptr(), p->d_suma.dev_ptr(), T, F.H, 128u);
        }
        CHECK_OK(gpu.st->launch_graph(*exec));
        run_chain(F, ine, we, with_shared);
        sync();
        const std::string tag = "p30w2 graph T=" + std::to_string(T) + " I=" + std::to_string(F.I) +
                                (with_shared ? " +shared" : "") + " replay " + std::to_string(rep) + " == eager";
        check_bits((tag + " exp_off").c_str(), dl<int32_t>(ing.d_off.view(), F.E + 1u).data(),
                   dl<int32_t>(ine.d_off.view(), F.E + 1u).data(), size_t(F.E + 1u) * 4u);
        if (deterministic_prep(ing.P, F.E)) {
            // Deterministic single-block prep => the sorted `mid_*` must match bit-for-bit as well.
            check_bits((tag + " mid_a8").c_str(), dl<uint8_t>(wg.d_m8.view(), size_t(ing.P) * F.I).data(),
                       dl<uint8_t>(we.d_m8.view(), size_t(ing.P) * F.I).data(), size_t(ing.P) * F.I);
        }
        if (with_shared) cmp_shared(tag, wg, we, T, F.Is);
        check_close(tag + " dst", dl<float>(wg.d_out.view(), size_t(T) * F.H), dl<float>(we.d_out.view(), size_t(T) * F.H),
                    1e-5);
    }
    std::printf("  ok   p30w2 graph T=%u I=%u%s (2 replays == eager)\n", T, F.I, with_shared ? " +shared" : "");
}

} // namespace p30w2t

[[maybe_unused]] void test_p30w2_fitq_moe() {
    std::printf("[p30w2] FITQ P30 Wave 2 MoE: atomic w2 + shared seed, fused-q256 decode w13, unified t4/t6 prefill "
                "(A/B, launch accounting, HipGraph)\n");
    namespace fk = magneto::kernels;
    const p30w2t::Guard guard;
    // Pin the knobs the P30W2 paths interact with: BM128 / P30 Slice C OFF, P17 split + P24 shared fuse ON.
    fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
    fk::fitq_set_moe_pf_p30_override_for_test(0);
    fk::fitq_set_t46_pf_p17_override_for_test(1);
    fk::fitq_set_shared_fuse_p24_override_for_test(1);
    fk::fitq_reset_p30w2_counters_for_test();

    // [p30w2-1]
    p30w2t::knob_cases();

    // [p30w2-2] atomic `w2`.
    {
        uint64_t seed = 0x30B20000ULL;
        for (const uint32_t Is : {256u, 512u}) {
            Rng r(0x30B21000ULL + Is);
            const p30w2t::Fx F = p30w2t::make_fx(r, 32u, 2048u, 256u, Is, 0x50u, 0x50u);
            for (const uint32_t T : {1u, 2u, 4u, 8u, 16u}) {
                p30w2t::atomic_dec_case(F, T, /*with_shared=*/true, ++seed);
                if (Is == 256u) p30w2t::atomic_dec_case(F, T, /*with_shared=*/false, ++seed);
            }
        }
        for (const uint32_t I : {256u, 512u}) {
            for (const uint32_t layout : {0x50u, 0x7Fu}) {
                Rng r(0x30B22000ULL + I + layout);
                const p30w2t::Fx F = p30w2t::make_fx(r, 16u, 2048u, I, 256u, layout, layout);
                for (const uint32_t T : {128u, 512u}) p30w2t::atomic_pf_case(F, T, ++seed);
            }
        }
    }

    // [p30w2-3] fused-q256 decode `w13` (I = 256, w2_rot_in = 256).
    {
        uint64_t seed = 0x30B30000ULL;
        for (const uint32_t layout : {0x50u, 0x7Fu}) {
            Rng r(0x30B31000ULL + layout);
            const p30w2t::Fx F = p30w2t::make_fx(r, 32u, 2048u, 256u, 256u, layout, layout);
            for (const uint32_t T : {2u, 4u, 8u, 16u}) {
                for (const uint32_t rot_out : {128u, 1u}) {
                    p30w2t::dec_w13_case(F, T, rot_out, /*with_shared=*/false, /*concentrated=*/true, ++seed);
                }
                p30w2t::dec_w13_case(F, T, 128u, /*with_shared=*/true, /*concentrated=*/true, ++seed);
                p30w2t::dec_w13_case(F, T, 128u, /*with_shared=*/false, /*concentrated=*/false, ++seed);
            }
        }
        Rng r(0x30B32000ULL);
        const p30w2t::Fx F512 = p30w2t::make_fx(r, 32u, 2048u, 256u, 512u, 0x50u, 0x50u); // Is = 512 shared
        p30w2t::dec_w13_case(F512, 16u, 128u, /*with_shared=*/true, /*concentrated=*/true, ++seed);
    }

    // [p30w2-4] unified t4 / t6 prefill.
    {
        uint64_t seed = 0x30B40000ULL;
        for (const uint32_t I : {256u, 512u}) {
            for (const uint32_t layout : {0x50u, 0x7Fu}) {
                Rng r(0x30B41000ULL + I + layout);
                const p30w2t::Fx F = p30w2t::make_fx(r, 16u, 2048u, I, 256u, layout, layout);
                for (const uint32_t T : {128u, 512u}) p30w2t::pf_unified_case(F, T, ++seed);
            }
            // Mixed: unified gate_up + legacy down (and vice versa) — `reuse_tiles` across P30W2 / legacy launchers.
            Rng r(0x30B42000ULL + I);
            const p30w2t::Fx Fa = p30w2t::make_fx(r, 16u, 2048u, I, 256u, 0x50u, 0x10u);
            p30w2t::pf_unified_case(Fa, 512u, ++seed);
            const p30w2t::Fx Fb = p30w2t::make_fx(r, 16u, 2048u, I, 256u, 0x40u, 0x50u);
            p30w2t::pf_unified_case(Fb, 512u, ++seed);
        }
    }

    // [p30w2-5] HipGraph.
    {
        Rng r(0x30B50000ULL);
        const p30w2t::Fx Fd = p30w2t::make_fx(r, 32u, 2048u, 256u, 256u, 0x50u, 0x50u);
        p30w2t::graph_case(Fd, 16u, /*with_shared=*/true, 0x30B51000ULL);
        p30w2t::graph_case(Fd, 8u, /*with_shared=*/false, 0x30B52000ULL);
        const p30w2t::Fx Fp = p30w2t::make_fx(r, 16u, 2048u, 256u, 256u, 0x50u, 0x50u);
        p30w2t::graph_case(Fp, 512u, /*with_shared=*/false, 0x30B53000ULL);
    }
    fk::fitq_reset_p30w2_counters_for_test();
}
