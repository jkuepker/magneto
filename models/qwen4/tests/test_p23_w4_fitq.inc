// models/qwen4/tests/test_p23_w4_fitq.inc — [p23w4] FITQ P23 W4 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU and it #includes nothing: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`
// (next to the other `test_p*_w*.inc` lines, before `main`). It reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`,
// `sync`, `upload_bytes`, `Rng`, `rand_u32`, `f2b`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`) and the
// headers it already includes (`fitq_launchers.hpp`, `fitq_wmma_tiles.hpp`, `fitq_head_screen.hpp`). Every helper is
// `p23w4_*` / `P23w4*` (self-contained, no dependency on other `.inc` files). The owner of that file must add:
//     #include "test_p23_w4_fitq.inc"        (after the last `test_p22_*.inc` include)
//     test_p23_w4_fitq();                    (in `main`, after the P22 tests)
//
// Every check runs the SAME launcher(s) in one process with the P23 gate forced OFF (reference = exact pre-P23 dispatch)
// and ON, and compares the raw output BITS. All overrides are restored to -1 (env default) by an RAII guard.
//   [p23w4-1] `MAGNETO_FITQ_DEC_P23`: BM = 16 tiled decode / verify het MoE `w13` (mid bf16 + A8 re-quant), `w2` (bf16 pair
//             rows) and `w2` FP32 atomic combine, `code_mask` layouts {0x10 (t4), 0x40 (t6), 0x50 (t4/t6 -> kCT = -3),
//             0x7F (all 7 -> kCT = -1)}, rows/expert {0,1,2,3,4,5,9,16} (inline SIMT rows <= 4 + WMMA rows > 4).
//             Variants: DEC ON with BM16_OPT ON / OFF and with the dedicated split-SIMT kernels ON.
//   [p23w4-2] `MAGNETO_FITQ_PF_P23`: `launch_fitq_moe_w13_het_a8_wmma_tiled_gather` (gather fused into the BM = 64 `w13`)
//             + `w2` + `topk == 8` scatter-combine (F32 and BF16 out) vs `gather_a8` + `w13_tiled` + `w2` + vec8 combine,
//             real `group_prep` routing (topk 8 of 16 experts), T in {8 (BM16 fallback), 64, 1024 (+BM128 fallback), 8192},
//             layouts {0x10, 0x40, 0x50, 0x7F}, t46 prefill split ON / OFF, BM64_OPT ON / OFF.
//   [p23w4-3] `MAGNETO_FITQ_PF_P23` scatter-combine alone: H in {64, 2304, 4096}, pairs dropped (`pos = -1`, EP), a token with
//             every pair dropped, F32 / BF16 outputs.
//   [p23w4-4] `MAGNETO_FITQ_HS_OPT_P23`: `launch_fitq_plain8_hs_top16_wmma` and `launch_fitq_plain8_hs_pipeline`
//             (WMMA screen for M >= 4) ids + value bits, V in {6144, 12301 (ragged tile)}, K in {1024, 2048}, M in {1,4,8,16}.
//   [p23w4-5] HipGraph capture / replay invariance with every P23 gate ON: routing + activations changed on the DEVICE
//             between replays (graph == eager), for prefill MoE (T = 1024, fused gather), decode MoE (T = 8, BM16 kCT = -3)
//             and the HeadScreen top-16 (M = 8).

namespace p23w4 {

namespace fk = magneto::kernels;

constexpr float kUnits[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kCodes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                    FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                    FitqCodeType::T6};

// RAII: every override this file touches goes back to -1 (env default), even on an early return.
struct OverrideGuard {
    OverrideGuard() = default;
    OverrideGuard(const OverrideGuard&) = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
    ~OverrideGuard() {
        fk::fitq_set_dec_p23_override_for_test(-1);
        fk::fitq_set_hs_opt_p23_override_for_test(-1);
        fk::fitq_set_pf_p23_override_for_test(-1);
        fk::fitq_set_t46_dec_p17_override_for_test(-1);
        fk::fitq_set_t46_pf_p17_override_for_test(-1);
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
        fk::fitq_set_bm16_split_simt_override_for_test(-1);
        for (int w = 0; w < 3; ++w) fk::fitq_set_wmma_opt_override_for_test(w, -1);
    }
};

// Code type of expert `e`: 0x10 = all t4, 0x40 = all t6, 0x50 = t4 / t6 interleaved, else all 7 (`e % 7`).
inline uint32_t ct_for(uint32_t layout, uint32_t e) {
    switch (layout) {
        case 0x10u: return 4u;
        case 0x40u: return 6u;
        case 0x50u: return (e & 1u) != 0u ? 6u : 4u;
        default:    return e % 7u;
    }
}

struct Experts {
    uint32_t E = 0u, H = 0u, I = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2;
};

inline Experts make_experts(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t layout) {
    Experts X;
    X.E = E; X.H = H; X.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = ct_for(layout, e), c2 = ct_for(layout, e + 1u);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kUnits[c13], c13};
        d2[e]  = {slab2.size(), kUnits[c2], c2};
        X.mask13 |= 1u << c13;
        X.mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kCodes[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(kCodes[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)), os2(size_t(E) * (H / 32u));
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);
    X.d_s13 = dup(slab13); X.d_s2 = dup(slab2); X.d_d13 = dup(d13); X.d_d2 = dup(d2);
    X.d_sr13 = dup(sr13); X.d_sr2 = dup(sr2); X.d_os13 = dup(os13); X.d_os2 = dup(os2); X.d_sin2 = dup(sin2);
    return X;
}

inline fk::FitqMoeParams moe_params(uint32_t num_rows, uint32_t E, uint32_t topk, uint32_t H, uint32_t I,
                                    uint32_t code_mask) {
    fk::FitqMoeParams mp{};
    mp.num_rows = num_rows; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = 128u; mp.rot_out = 128u; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp.code_mask = code_mask;
    return mp;
}

inline std::vector<int8_t> rand_i8(Rng& r, size_t n) {
    std::vector<int8_t> v(n);
    for (auto& x : v) x = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
    return v;
}

// ------------------------------------------------------------------------------------------------------------------
// [p23w4-1] DEC_P23: BM = 16 tiled decode / verify MoE.
// ------------------------------------------------------------------------------------------------------------------
struct DecOut {
    DeviceBuffer d_mid, d_m8, d_mmax, d_msum, d_y, d_yf;
};

inline void dec_case(uint32_t layout) {
    constexpr uint32_t E = 8u, H = 512u, I = 256u;
    const std::vector<uint32_t> counts = {1u, 2u, 3u, 4u, 5u, 9u, 16u, 0u};  // SIMT (<= 4) + WMMA (> 4) + empty
    Rng r(0x23D40000ULL + layout);
    Experts X = make_experts(r, E, H, I, layout);

    std::vector<int32_t> off(E + 1u, 0);
    uint32_t max_rows = 0u;
    for (uint32_t e = 0; e < E; ++e) {
        off[e + 1u] = off[e] + static_cast<int32_t>(counts[e]);
        max_rows    = std::max(max_rows, counts[e]);
    }
    const uint32_t P = static_cast<uint32_t>(off[E]);
    std::vector<float>   amax(P), wts(P), mamax(P);
    std::vector<int32_t> suma(P), msuma(P), src(P);
    for (uint32_t i = 0; i < P; ++i) {
        amax[i]  = 0.5f + 1.5f * static_cast<float>(r.uni());
        mamax[i] = 0.5f + 1.5f * static_cast<float>(r.uni());
        wts[i]   = 0.125f + 0.01f * static_cast<float>(i & 7u);
        suma[i]  = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
        msuma[i] = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
        src[i]   = static_cast<int32_t>(i);  // topk == 1: each pair owns output row `i` (one FP32 add onto 0)
    }
    auto d_off = dup(off), d_a = dup(rand_i8(r, size_t(P) * H)), d_amax = dup(amax), d_suma = dup(suma);
    auto d_wts = dup(wts), d_src = dup(src), d_m8in = dup(rand_i8(r, size_t(P) * I)), d_mmaxin = dup(mamax);
    auto d_msumin = dup(msuma);
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));

    const fk::FitqMoeParams mp13 = moe_params(P, E, 1u, H, I, X.mask13);
    const fk::FitqMoeParams mp2  = moe_params(P, E, 1u, H, I, X.mask2);
    void* st = gpu.st->native_handle();

    // Variant: {DEC_P23, BM16_OPT, split-SIMT}. 0 = reference (pre-P23 `kCT = -1`).
    struct Var { int dec, opt, split; };
    const Var vars[] = {{0, 1, 0}, {1, 1, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 1}};
    constexpr int kVars = static_cast<int>(sizeof(vars) / sizeof(vars[0]));
    std::vector<DecOut> out(kVars);
    fk::fitq_set_t46_dec_p17_override_for_test(0);  // the P17 3-pass split would bypass the P23 single launch
    for (int v = 0; v < kVars; ++v) {
        fk::fitq_set_dec_p23_override_for_test(vars[v].dec);
        fk::fitq_set_wmma_opt_override_for_test(2, vars[v].opt);
        fk::fitq_set_bm16_split_simt_override_for_test(vars[v].split);
        DecOut& o = out[size_t(v)];
        o.d_mid = dalloc(size_t(P) * I * 2u); o.d_m8 = dalloc(size_t(P) * I);
        o.d_mmax = dalloc(P * 4u); o.d_msum = dalloc(P * 4u);
        o.d_y = dalloc(size_t(P) * H * 2u); o.d_yf = dalloc(size_t(P) * H * 4u);
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(
            st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_wts.dev_ptr(), d_off.dev_ptr(), X.d_s13.dev_ptr(),
            static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr()), X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(),
            X.d_sin2.dev_ptr(), 256u, d_tile.dev_ptr(), o.d_mid.dev_ptr(), o.d_m8.dev_ptr(), o.d_mmax.dev_ptr(),
            o.d_msum.dev_ptr(), P, max_rows, mp13);
        const auto* p2 = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(
            st, d_m8in.dev_ptr(), d_mmaxin.dev_ptr(), d_msumin.dev_ptr(), d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
            X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), d_tile.dev_ptr(), o.d_y.dev_ptr(), P, max_rows, mp2);
        fk::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(
            st, d_m8in.dev_ptr(), d_mmaxin.dev_ptr(), d_msumin.dev_ptr(), d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
            X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), d_src.dev_ptr(), d_tile.dev_ptr(), o.d_yf.dev_ptr(), P, max_rows, mp2);
    }
    sync();
    for (int v = 1; v < kVars; ++v) {
        const std::string tag = "p23w4 dec code_mask=" + std::to_string(layout) + " dec=" + std::to_string(vars[v].dec) +
                                " opt=" + std::to_string(vars[v].opt) + " split=" + std::to_string(vars[v].split);
        const DecOut& g = out[size_t(v)];
        const DecOut& f = out[0];
        check_bits((tag + " w13 mid_bf16").c_str(), dl<uint16_t>(g.d_mid.view(), size_t(P) * I).data(),
                   dl<uint16_t>(f.d_mid.view(), size_t(P) * I).data(), size_t(P) * I * 2u);
        check_bits((tag + " w13 mid_a8").c_str(), dl<int8_t>(g.d_m8.view(), size_t(P) * I).data(),
                   dl<int8_t>(f.d_m8.view(), size_t(P) * I).data(), size_t(P) * I);
        check_bits((tag + " w13 mid_amax").c_str(), dl<float>(g.d_mmax.view(), P).data(),
                   dl<float>(f.d_mmax.view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " w13 mid_suma").c_str(), dl<int32_t>(g.d_msum.view(), P).data(),
                   dl<int32_t>(f.d_msum.view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " w2 y_pair").c_str(), dl<uint16_t>(g.d_y.view(), size_t(P) * H).data(),
                   dl<uint16_t>(f.d_y.view(), size_t(P) * H).data(), size_t(P) * H * 2u);
        check_bits((tag + " w2 atomic f32").c_str(), dl<float>(g.d_yf.view(), size_t(P) * H).data(),
                   dl<float>(f.d_yf.view(), size_t(P) * H).data(), size_t(P) * H * 4u);
    }
    std::printf("  ok   dec_p23 code_mask=0x%02X (%d variants, P=%u)\n", layout, kVars - 1, P);
}

// ------------------------------------------------------------------------------------------------------------------
// [p23w4-2] PF_P23: gather-fused BM = 64 `w13` + `w2` + scatter-combine, real routing.
// ------------------------------------------------------------------------------------------------------------------
struct PfIn {
    uint32_t T = 0u, E = 0u, K = 0u, H = 0u, P = 0u;
    DeviceBuffer d_ids, d_a, d_amax, d_suma, d_wts;
};

inline std::vector<int32_t> rand_routing(Rng& r, uint32_t T, uint32_t E, uint32_t K) {
    std::vector<int32_t> ids(size_t(T) * K);
    std::vector<int32_t> perm(E);
    for (uint32_t t = 0; t < T; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t k = 0; k < K; ++k) {  // partial Fisher-Yates: K distinct experts per token
            const uint32_t j = k + static_cast<uint32_t>(r.below(E - k));
            std::swap(perm[k], perm[j]);
            ids[size_t(t) * K + k] = perm[k];
        }
    }
    return ids;
}

inline PfIn make_pf_in(Rng& r, uint32_t T, uint32_t E, uint32_t K, uint32_t H) {
    PfIn in;
    in.T = T; in.E = E; in.K = K; in.H = H; in.P = T * K;
    std::vector<float>   amax(T), wts(size_t(T) * K);
    std::vector<int32_t> suma(T);
    for (uint32_t t = 0; t < T; ++t) {
        amax[t] = 0.5f + 1.5f * static_cast<float>(r.uni());
        suma[t] = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
    }
    for (auto& w : wts) w = 0.02f + 0.2f * static_cast<float>(r.uni());
    in.d_ids = dup(rand_routing(r, T, E, K));
    in.d_a = dup(rand_i8(r, size_t(T) * H)); in.d_amax = dup(amax); in.d_suma = dup(suma); in.d_wts = dup(wts);
    return in;
}

struct PfWs {
    DeviceBuffer d_cnt, d_off, d_pos, d_src, d_asort, d_amaxs, d_sumas, d_wtss, d_tile;
    DeviceBuffer d_mid, d_m8, d_mmax, d_msum, d_y, d_out_f32, d_out_bf16;
};

inline PfWs alloc_pf_ws(const PfIn& in, uint32_t I) {
    PfWs w;
    const uint32_t P = in.P;
    w.d_cnt = dalloc(in.E * 4u); w.d_off = dalloc((in.E + 1u) * 4u);
    w.d_pos = dalloc(P * 4u); w.d_src = dalloc(P * 4u);
    w.d_asort = dalloc(size_t(P) * in.H); w.d_amaxs = dalloc(P * 4u); w.d_sumas = dalloc(P * 4u); w.d_wtss = dalloc(P * 4u);
    w.d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, in.E));
    w.d_mid = dalloc(size_t(P) * I * 2u); w.d_m8 = dalloc(size_t(P) * I);
    w.d_mmax = dalloc(P * 4u); w.d_msum = dalloc(P * 4u);
    w.d_y = dalloc(size_t(P) * in.H * 2u);
    w.d_out_f32 = dalloc(size_t(in.T) * in.H * 4u); w.d_out_bf16 = dalloc(size_t(in.T) * in.H * 2u);
    return w;
}

// The graph's prefill MoE sequence (`qwen4_graph.cpp` `fitq_moe_dispatch`, tiled branch). `fused` selects the P23 launcher
// (which itself falls back to gather + tiled whenever its BM = 64 branch is not taken or the PF gate is OFF).
inline void run_pf(const Experts& X, const PfIn& in, PfWs& w, bool fused, bool do_prep = true,
                   const PfWs* prep_src = nullptr) {
    void* st = gpu.st->native_handle();
    const uint32_t T = in.T, E = in.E, K = in.K, P = in.P, H = in.H, I = X.I;
    fk::FitqMoeParams mp13 = moe_params(T, E, K, H, I, X.mask13);
    fk::FitqMoeParams mp2  = moe_params(T, E, K, H, I, X.mask2);
    mp2.reuse_tiles = true;
    const PfWs& prep = (prep_src != nullptr) ? *prep_src : w;
    if (do_prep) {
        fk::launch_fitq_moe_group_prep(st, in.d_ids.dev_ptr(), w.d_cnt.dev_ptr(), w.d_off.dev_ptr(), w.d_pos.dev_ptr(),
                                       w.d_src.dev_ptr(), T, E, K);
    }
    const void* d_off = prep.d_off.dev_ptr();
    const void* d_pos = prep.d_pos.dev_ptr();
    const void* d_src = prep.d_src.dev_ptr();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    if (fused) {
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
            st, in.d_a.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(), d_src,
            w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), d_off,
            X.d_s13.dev_ptr(), p13, X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(), 256u, w.d_tile.dev_ptr(),
            w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), P, T, mp13);
    } else {
        fk::launch_fitq_moe_gather_a8(st, in.d_a.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(),
                                      d_src, w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(),
                                      w.d_wtss.dev_ptr(), P, K, H);
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(
            st, w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), d_off,
            X.d_s13.dev_ptr(), p13, X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(), 256u, w.d_tile.dev_ptr(),
            w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), P, T, mp13);
    }
    fk::launch_fitq_moe_w2_het_a8_wmma_tiled(
        st, w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), d_off, X.d_s2.dev_ptr(),
        static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr()), X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), w.d_tile.dev_ptr(),
        w.d_y.dev_ptr(), P, T, mp2);
    fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_y.dev_ptr(), d_pos, w.d_out_f32.dev_ptr(), T, K, H,
                                             /*out_is_f32=*/true);
    fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_y.dev_ptr(), d_pos, w.d_out_bf16.dev_ptr(), T, K, H,
                                             /*out_is_f32=*/false);
}

inline void compare_pf(const std::string& tag, const PfWs& g, const PfWs& f, uint32_t P, uint32_t T, uint32_t H,
                       uint32_t I, bool check_sorted = true) {
    if (check_sorted) {
        check_bits((tag + " w13 mid_bf16").c_str(), dl<uint16_t>(g.d_mid.view(), size_t(P) * I).data(),
                   dl<uint16_t>(f.d_mid.view(), size_t(P) * I).data(), size_t(P) * I * 2u);
        check_bits((tag + " w13 mid_a8").c_str(), dl<int8_t>(g.d_m8.view(), size_t(P) * I).data(),
                   dl<int8_t>(f.d_m8.view(), size_t(P) * I).data(), size_t(P) * I);
        check_bits((tag + " w13 mid_amax").c_str(), dl<float>(g.d_mmax.view(), P).data(), dl<float>(f.d_mmax.view(), P).data(),
                   size_t(P) * 4u);
        check_bits((tag + " w13 mid_suma").c_str(), dl<int32_t>(g.d_msum.view(), P).data(),
                   dl<int32_t>(f.d_msum.view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " w2 y_pair").c_str(), dl<uint16_t>(g.d_y.view(), size_t(P) * H).data(),
                   dl<uint16_t>(f.d_y.view(), size_t(P) * H).data(), size_t(P) * H * 2u);
    }
    check_bits((tag + " combine f32").c_str(), dl<float>(g.d_out_f32.view(), size_t(T) * H).data(),
               dl<float>(f.d_out_f32.view(), size_t(T) * H).data(), size_t(T) * H * 4u);
    check_bits((tag + " combine bf16").c_str(), dl<uint16_t>(g.d_out_bf16.view(), size_t(T) * H).data(),
               dl<uint16_t>(f.d_out_bf16.view(), size_t(T) * H).data(), size_t(T) * H * 2u);
}

inline void pf_case(uint32_t layout, uint32_t T) {
    constexpr uint32_t E = 16u, K = 8u, H = 512u, I = 256u;
    Rng r(0x23F40000ULL + uint64_t(layout) * 65536u + T);
    Experts X = make_experts(r, E, H, I, layout);
    PfIn in = make_pf_in(r, T, E, K, H);

    // Variant: {PF_P23, t46 prefill split, BM64_OPT, BM128}. 0 = reference (pre-P23 two-launch gather + w13).
    struct Var { int pf, t46, opt, bm128; };
    std::vector<Var> vars = {{0, 1, 1, 0}, {1, 1, 1, 0}, {1, 0, 1, 0}, {1, 1, 0, 0}};
    if (T == 1024u) vars.push_back({1, 1, 1, 1});  // BM128 branch: the fused launcher must fall back (gather + BM128)
    std::vector<PfWs> ws;
    ws.reserve(vars.size());
    for (size_t v = 0; v < vars.size(); ++v) {
        ws.push_back(alloc_pf_ws(in, I));
        fk::fitq_set_pf_p23_override_for_test(vars[v].pf);
        fk::fitq_set_t46_pf_p17_override_for_test(vars[v].t46);
        fk::fitq_set_wmma_opt_override_for_test(0, vars[v].opt);
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(vars[v].bm128);
        run_pf(X, in, ws.back(), /*fused=*/vars[v].pf != 0, /*do_prep=*/v == 0u,
               v == 0u ? nullptr : &ws[0]);
    }
    sync();
    for (size_t v = 1; v < vars.size(); ++v) {
        const std::string tag = "p23w4 pf code_mask=" + std::to_string(layout) + " T=" + std::to_string(T) +
                                " t46=" + std::to_string(vars[v].t46) + " opt=" + std::to_string(vars[v].opt) +
                                " bm128=" + std::to_string(vars[v].bm128);
        compare_pf(tag, ws[v], ws[0], in.P, T, H, I);
    }
    std::printf("  ok   pf_p23 code_mask=0x%02X T=%-5u (%zu variants)\n", layout, T, vars.size() - 1u);
}

// ------------------------------------------------------------------------------------------------------------------
// [p23w4-3] PF_P23 scatter-combine (`topk == 8`) alone.
// ------------------------------------------------------------------------------------------------------------------
inline void scatter_case(uint32_t H) {
    constexpr uint32_t K = 8u;
    const uint32_t T = 37u, P = T * K;
    Rng r(0x23C40000ULL + H);
    std::vector<uint16_t> y(size_t(P) * H);
    for (auto& v : y) v = f2b(static_cast<float>(r.gauss()));
    std::vector<int32_t> pos(size_t(T) * K);
    std::vector<int32_t> perm(P);
    std::iota(perm.begin(), perm.end(), 0);
    for (uint32_t i = P; i > 1u; --i) std::swap(perm[i - 1u], perm[static_cast<uint32_t>(r.below(i))]);
    for (uint32_t i = 0; i < P; ++i) pos[i] = (r.below(5u) == 0u) ? -1 : perm[i];  // ~20% dropped (EP)
    for (uint32_t k = 0; k < K; ++k) pos[size_t(3u) * K + k] = -1;                 // token 3: every pair dropped
    pos[size_t(5u) * K + 0u] = -1;                                                 // token 5: slot 0 dropped only
    auto d_y = dup(y), d_pos = dup(pos);
    void* st = gpu.st->native_handle();
    for (const bool f32 : {false, true}) {
        const size_t eb = f32 ? 4u : 2u;
        auto d_ref = dalloc(size_t(T) * H * eb), d_got = dalloc(size_t(T) * H * eb);
        fk::fitq_set_pf_p23_override_for_test(0);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_y.dev_ptr(), d_pos.dev_ptr(), d_ref.dev_ptr(), T, K, H, f32);
        fk::fitq_set_pf_p23_override_for_test(1);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_y.dev_ptr(), d_pos.dev_ptr(), d_got.dev_ptr(), T, K, H, f32);
        sync();
        const std::string tag = "p23w4 scatter_combine k8 H=" + std::to_string(H) + (f32 ? " f32" : " bf16");
        check_bits(tag.c_str(), dl<uint8_t>(d_got.view(), size_t(T) * H * eb).data(),
                   dl<uint8_t>(d_ref.view(), size_t(T) * H * eb).data(), size_t(T) * H * eb);
    }
    fk::fitq_set_pf_p23_override_for_test(-1);
    std::printf("  ok   scatter_combine_k8 H=%u\n", H);
}

// ------------------------------------------------------------------------------------------------------------------
// [p23w4-4] HS_OPT_P23: HeadScreen WMMA screens (non-temporal table loads).
// ------------------------------------------------------------------------------------------------------------------
struct HsTable {
    uint32_t V = 0u, K = 0u;
    DeviceBuffer p8, sr, q4, gs, beta;
};

inline HsTable make_hs_table(Rng& r, uint32_t V, uint32_t K) {
    HsTable t;
    t.V = V; t.K = K;
    std::vector<uint8_t>  p8(size_t(V) * K);
    std::vector<uint16_t> sr(V);
    for (auto& b : p8) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
    for (auto& s : sr) s = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
    t.p8 = dup(p8); t.sr = dup(sr);
    const auto tsz = fk::fitq_plain8_hs_table_sizes(V, K);
    t.q4 = dalloc(tsz.q4_bytes); t.gs = dalloc(tsz.gscale_bytes); t.beta = dalloc(tsz.beta_bytes);
    fk::launch_fitq_plain8_hs_build(gpu.st->native_handle(), t.p8.dev_ptr(), t.sr.dev_ptr(), t.q4.dev_ptr(),
                                    t.gs.dev_ptr(), t.beta.dev_ptr(), V, K);
    return t;
}

struct HsAct {
    DeviceBuffer x, a, amax, suma;
};

inline HsAct make_hs_act(Rng& r, uint32_t M, uint32_t K) {
    HsAct h;
    std::vector<uint16_t> x(size_t(M) * K);
    for (auto& v : x) v = f2b(static_cast<float>(r.gauss()));
    h.x = dup(x);
    h.a = dalloc(size_t(M) * K); h.amax = dalloc(M * 4u); h.suma = dalloc(M * 4u);
    fk::launch_fitq_rotate_quant_a8(gpu.st->native_handle(), h.x.dev_ptr(), nullptr, h.a.dev_ptr(), h.amax.dev_ptr(),
                                    h.suma.dev_ptr(), M, K, 1u);
    return h;
}

inline void hs_case(uint32_t V, uint32_t K) {
    Rng r(0x23A40000ULL + uint64_t(V) * 4u + K);
    void* st = gpu.st->native_handle();
    HsTable t = make_hs_table(r, V, K);
    for (const uint32_t M : {1u, 4u, 8u, 16u}) {
        HsAct h = make_hs_act(r, M, K);
        // [0] = HS_OPT OFF (reference), [1] = ON. top-16 (ids + values) and the certified argmax pipeline (ids + values).
        DeviceBuffer t_ids[2], t_vals[2], p_ids[2], p_vals[2];
        for (int v = 0; v < 2; ++v) {
            fk::fitq_set_hs_opt_p23_override_for_test(v);
            auto ws = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
            if (fk::fitq_plain8_hs_top16_supported(M, V, K)) {
                t_ids[v] = dalloc(size_t(M) * 16u * 4u); t_vals[v] = dalloc(size_t(M) * 16u * 4u);
                fk::launch_fitq_plain8_hs_top16_wmma(st, h.a.dev_ptr(), h.amax.dev_ptr(), h.suma.dev_ptr(), t.p8.dev_ptr(),
                                                     t.sr.dev_ptr(), t.q4.dev_ptr(), t.gs.dev_ptr(), ws.dev_ptr(),
                                                     t_ids[v].dev_ptr(), t_vals[v].dev_ptr(), M, V, K);
            }
            auto ws2 = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
            p_ids[v] = dalloc(M * 4u); p_vals[v] = dalloc(M * 4u);
            fk::launch_fitq_plain8_hs_pipeline(st, h.a.dev_ptr(), h.amax.dev_ptr(), h.suma.dev_ptr(), t.p8.dev_ptr(),
                                               t.sr.dev_ptr(), t.q4.dev_ptr(), t.gs.dev_ptr(), t.beta.dev_ptr(),
                                               ws2.dev_ptr(), p_ids[v].dev_ptr(), p_vals[v].dev_ptr(), M, V, K);
            sync();  // `ws` / `ws2` go out of scope at the end of this iteration
        }
        const std::string tag = "p23w4 hs V=" + std::to_string(V) + " K=" + std::to_string(K) + " M=" + std::to_string(M);
        if (fk::fitq_plain8_hs_top16_supported(M, V, K)) {
            check_bits((tag + " top16 ids").c_str(), dl<int32_t>(t_ids[1].view(), size_t(M) * 16u).data(),
                       dl<int32_t>(t_ids[0].view(), size_t(M) * 16u).data(), size_t(M) * 16u * 4u);
            check_bits((tag + " top16 vals").c_str(), dl<uint32_t>(t_vals[1].view(), size_t(M) * 16u).data(),
                       dl<uint32_t>(t_vals[0].view(), size_t(M) * 16u).data(), size_t(M) * 16u * 4u);
        }
        check_bits((tag + " pipeline ids").c_str(), dl<int32_t>(p_ids[1].view(), M).data(),
                   dl<int32_t>(p_ids[0].view(), M).data(), size_t(M) * 4u);
        check_bits((tag + " pipeline vals").c_str(), dl<uint32_t>(p_vals[1].view(), M).data(),
                   dl<uint32_t>(p_vals[0].view(), M).data(), size_t(M) * 4u);
    }
    fk::fitq_set_hs_opt_p23_override_for_test(-1);
    std::printf("  ok   hs_opt_p23 V=%u K=%u (M = 1, 4, 8, 16)\n", V, K);
}

// ------------------------------------------------------------------------------------------------------------------
// [p23w4-5] HipGraph capture / replay invariance (every P23 gate ON).
// ------------------------------------------------------------------------------------------------------------------
inline void graph_moe_case(uint32_t T, uint32_t layout) {
    constexpr uint32_t E = 16u, K = 8u, H = 512u, I = 256u;
    Rng r(0x23E40000ULL + uint64_t(layout) * 65536u + T);
    Experts X = make_experts(r, E, H, I, layout);
    PfIn in = make_pf_in(r, T, E, K, H);
    PfWs wg = alloc_pf_ws(in, I), we = alloc_pf_ws(in, I);
    fk::fitq_set_pf_p23_override_for_test(1);
    fk::fitq_set_dec_p23_override_for_test(1);
    fk::fitq_set_t46_dec_p17_override_for_test(0);
    sync();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    run_pf(X, in, wg, /*fused=*/true);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        // New routing AND new activations on the device (same shapes): the captured topology must still be exact.
        const auto ids = rand_routing(r, T, E, K);
        const auto a   = rand_i8(r, size_t(T) * H);
        upload_bytes(in.d_ids.view(), ids.data(), ids.size() * 4u);
        upload_bytes(in.d_a.view(), a.data(), a.size());
        CHECK_OK(gpu.st->launch_graph(*exec));
        run_pf(X, in, we, /*fused=*/true);
        sync();
        // Multi-block `group_prep` (`P > 256`) uses atomic arrival order within each expert, so only check per-pair sorted
        // buffers when `P <= 256`; always verify `d_off` and canonical `(t, k)` `combine f32 / bf16`.
        check_bits(("p23w4 graph moe T=" + std::to_string(T) + " off").c_str(),
                   dl<int32_t>(wg.d_off.view(), E + 1u).data(), dl<int32_t>(we.d_off.view(), E + 1u).data(),
                   size_t(E + 1u) * 4u);
        compare_pf("p23w4 graph moe code_mask=" + std::to_string(layout) + " T=" + std::to_string(T) + " replay " +
                       std::to_string(rep) + " == eager",
                   wg, we, in.P, T, H, I, /*check_sorted=*/in.P <= 256u);
    }
    std::printf("  ok   graph moe code_mask=0x%02X T=%u (2 replays == eager)\n", layout, T);
}

inline void graph_hs_case() {
    constexpr uint32_t V = 6144u, K = 2048u, M = 8u;
    Rng r(0x23B40000ULL);
    void* st = gpu.st->native_handle();
    HsTable t = make_hs_table(r, V, K);
    HsAct h = make_hs_act(r, M, K);
    auto ws_g = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V)), ws_e = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
    auto ids_g = dalloc(M * 16u * 4u), vals_g = dalloc(M * 16u * 4u);
    auto ids_e = dalloc(M * 16u * 4u), vals_e = dalloc(M * 16u * 4u);
    fk::fitq_set_hs_opt_p23_override_for_test(1);
    sync();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    fk::launch_fitq_plain8_hs_top16_wmma(st, h.a.dev_ptr(), h.amax.dev_ptr(), h.suma.dev_ptr(), t.p8.dev_ptr(),
                                         t.sr.dev_ptr(), t.q4.dev_ptr(), t.gs.dev_ptr(), ws_g.dev_ptr(), ids_g.dev_ptr(),
                                         vals_g.dev_ptr(), M, V, K);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<uint16_t> x(size_t(M) * K);
        for (auto& v : x) v = f2b(static_cast<float>(r.gauss()));
        upload_bytes(h.x.view(), x.data(), x.size() * 2u);
        fk::launch_fitq_rotate_quant_a8(st, h.x.dev_ptr(), nullptr, h.a.dev_ptr(), h.amax.dev_ptr(), h.suma.dev_ptr(), M,
                                        K, 1u);
        CHECK_OK(gpu.st->launch_graph(*exec));
        fk::launch_fitq_plain8_hs_top16_wmma(st, h.a.dev_ptr(), h.amax.dev_ptr(), h.suma.dev_ptr(), t.p8.dev_ptr(),
                                             t.sr.dev_ptr(), t.q4.dev_ptr(), t.gs.dev_ptr(), ws_e.dev_ptr(),
                                             ids_e.dev_ptr(), vals_e.dev_ptr(), M, V, K);
        sync();
        const std::string tag = "p23w4 graph hs top16 replay " + std::to_string(rep) + " == eager";
        check_bits((tag + " ids").c_str(), dl<int32_t>(ids_g.view(), size_t(M) * 16u).data(),
                   dl<int32_t>(ids_e.view(), size_t(M) * 16u).data(), size_t(M) * 16u * 4u);
        check_bits((tag + " vals").c_str(), dl<uint32_t>(vals_g.view(), size_t(M) * 16u).data(),
                   dl<uint32_t>(vals_e.view(), size_t(M) * 16u).data(), size_t(M) * 16u * 4u);
    }
    std::printf("  ok   graph hs top16 M=%u V=%u (2 replays == eager)\n", M, V);
}

} // namespace p23w4

[[maybe_unused]] void test_p23_w4_fitq() {
    std::printf("[p23w4] FITQ P23 W4: DEC_P23 bm16 kCT, PF_P23 gather-fused w13 + k8 combine, HS_OPT_P23 NT screens, "
                "HipGraph (A/B 0-bit-diff)\n");
    const p23w4::OverrideGuard guard;  // restores EVERY override to -1 on exit
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u, 0x7Fu}) p23w4::dec_case(layout);
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u, 0x7Fu}) {
        for (const uint32_t T : {8u, 64u, 1024u}) p23w4::pf_case(layout, T);
    }
    p23w4::pf_case(0x50u, 8192u);
    for (const uint32_t H : {64u, 2304u, 4096u}) p23w4::scatter_case(H);
    for (const uint32_t V : {6144u, 12301u}) {
        for (const uint32_t K : {1024u, 2048u}) p23w4::hs_case(V, K);
    }
    p23w4::graph_moe_case(1024u, 0x50u);
    p23w4::graph_moe_case(8u, 0x50u);
    p23w4::graph_hs_case();
}
