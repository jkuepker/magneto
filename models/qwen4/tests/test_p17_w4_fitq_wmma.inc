// models/qwen4/tests/test_p17_w4_fitq_wmma.inc — [p17w4] FITQ WMMA P17 W4 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after
// `test_p17_w3_fitq_wmma.inc`, before `main`), so it reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`, `sync`,
// `Rng`, `rand_u32`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`). It is SELF-CONTAINED w.r.t. the w3 `.inc` (every helper
// is `p17w4_*`). The owner of that file must add:
//     #include "test_p17_w4_fitq_wmma.inc"          (next to `test_p17_w3_fitq_wmma.inc`)
//     test_p17_w4_fitq_wmma();                      (in `main`, after `test_p17_w3_fitq_wmma();`)
// and `fitq_launchers.hpp` must declare the three test-only setters implemented in `fitq_wmma.hip`:
//     void fitq_set_moe_bm16_simt_t46_p17_override_for_test(int mode);   // MAGNETO_FITQ_MOE_BM16_SIMT_T46_P17
//     void fitq_set_moe_bm128_pf_p17_override_for_test(int mode);        // MAGNETO_FITQ_MOE_BM128_PF_P17
//     void fitq_set_bm16_split_simt_override_for_test(int mode);         // MAGNETO_FITQ_BM16_SPLIT_SIMT (default OFF!)
// (the last one is needed because the dedicated split-SIMT kernels only launch when `MAGNETO_FITQ_BM16_SPLIT_SIMT` is on; a
// process-latched OFF default would otherwise make the `kMode` A/B compare two identical WMMA launches.)
//
// Every check runs the SAME launcher more than once in one process with the P17 W4 path forced OFF (reference) and ON and
// compares the raw output BITS:
//   [p17w4-1] BM = 128 tiled prefill MoE (`MAGNETO_FITQ_MOE_BM128_PF_P17`, forced `t46_pf = 1`): `w13` (mid bf16 + A8 re-quant
//             outputs), `w2` (bf16 pair scatter) and `w2` FP32-atomic combine, per-expert rows {0,1,127,128,129,300,1000,2500}
//             (total 4185 >= 4096: partial tiles, an empty expert, exact 128), `code_mask` layouts {0x10,0x40,0x50,0x7F}.
//             Variants: BM128 OFF (BM = 64 reference), BM128 ON (`w2` rebuilds its tiles), BM128 ON + `reuse_tiles` (`w2` reads
//             the 128-row tile list `w13` left in `tile_ws`). int32 accumulation order is identical => 0-bit-diff.
//   [p17w4-2] BM = 16 split-SIMT `t4 / t6` `kMode` kernels (`MAGNETO_FITQ_MOE_BM16_SIMT_T46_P17`, `MAGNETO_FITQ_BM16_SPLIT_SIMT`
//             forced ON): `w13` + `w2` (bf16 + FP32 atomic), rows/expert in {1,2,8}, same layouts. Variants: kMode OFF, kMode ON,
//             and the split-SIMT path OFF entirely (inline SIMT / WMMA).
//   [p17w4-3] `w13` `reuse_tiles` (BM = 16): the second `w13` launch skips `k_fitq_moe_build_tiles` (proved by zeroing the
//             tile list header: the launch then produces no output).
//   [p17w4-4] Dense `BM = 16` split output (`FitqDenseParams::y_out2` + `split_n`): `bm16` kernel, Split-K `p1 + p2`, fused
//             Split-K; bf16 (`[M, split_n]` + `[M, N - split_n]`) and the FP32 output (split ignored); Plain8 / T4.

constexpr float kP17w4Units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kP17w4Codes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                         FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                         FitqCodeType::T6};

// Code type of expert `e`: 0x10 = all t4, 0x40 = all t6, 0x50 = t4 / t6 interleaved, else all 7 code types (`e % 7`).
inline uint32_t p17w4_ct_for(uint32_t layout, uint32_t e) {
    switch (layout) {
        case 0x10u: return 4u;
        case 0x40u: return 6u;
        case 0x50u: return (e & 1u) != 0u ? 6u : 4u;
        default:    return e % 7u;
    }
}

struct P17w4Experts {
    uint32_t E = 0u, H = 0u, I = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2;
};

inline P17w4Experts p17w4_make_experts(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t layout) {
    namespace fk = magneto::kernels;
    P17w4Experts X;
    X.E = E; X.H = H; X.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = p17w4_ct_for(layout, e), c2 = p17w4_ct_for(layout, e + 1u);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kP17w4Units[c13], c13};
        d2[e]  = {slab2.size(), kP17w4Units[c2], c2};
        X.mask13 |= 1u << c13;
        X.mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kP17w4Codes[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(kP17w4Codes[c2])->W; ++i)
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

// Sorted-by-expert MoE inputs with `counts[e]` rows per expert.
struct P17w4Rows {
    uint32_t P = 0u, max_rows = 0u;
    std::vector<int32_t> off;
    DeviceBuffer d_off, d_a, d_amax, d_suma, d_wts, d_src;  // w13 inputs (sorted) + atomic `src_pair` (pair -> own token)
    DeviceBuffer d_mid8, d_midmax, d_midsum;                // random w2 inputs
};

inline P17w4Rows p17w4_make_rows(Rng& r, uint32_t H, uint32_t I, const std::vector<uint32_t>& counts) {
    P17w4Rows X;
    const uint32_t E = static_cast<uint32_t>(counts.size());
    X.off.assign(E + 1u, 0);
    for (uint32_t e = 0; e < E; ++e) {
        X.off[e + 1u] = X.off[e] + static_cast<int32_t>(counts[e]);
        X.max_rows    = std::max(X.max_rows, counts[e]);
    }
    X.P = static_cast<uint32_t>(X.off[E]);
    const uint32_t P = X.P;
    std::vector<int8_t>  a(size_t(P) * H), m8(size_t(P) * I);
    std::vector<float>   amax(P), wts(P), mamax(P);
    std::vector<int32_t> suma(P), msuma(P), src(P);
    for (auto& v : a) v = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
    for (auto& v : m8) v = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
    for (uint32_t i = 0; i < P; ++i) {
        amax[i]  = 0.5f + 1.5f * static_cast<float>(r.uni());
        mamax[i] = 0.5f + 1.5f * static_cast<float>(r.uni());
        wts[i]   = 0.125f + 0.01f * static_cast<float>(i & 7u);
        suma[i]  = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
        msuma[i] = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
        src[i]   = static_cast<int32_t>(i);  // topk == 1: each pair owns output row `i` => ONE add onto 0 per element
    }
    X.d_off = dup(X.off); X.d_a = dup(a); X.d_amax = dup(amax); X.d_suma = dup(suma); X.d_wts = dup(wts);
    X.d_src = dup(src); X.d_mid8 = dup(m8); X.d_midmax = dup(mamax); X.d_midsum = dup(msuma);
    return X;
}

// Everything one `w13` + `w2` (+ atomic `w2`) run produces.
struct P17w4MoeOut {
    DeviceBuffer d_mid, d_m8, d_mmax, d_msum, d_y, d_yf;
};

inline P17w4MoeOut p17w4_alloc_out(uint32_t P, uint32_t H, uint32_t I) {
    P17w4MoeOut o;
    o.d_mid  = dalloc(size_t(P) * I * 2u);
    o.d_m8   = dalloc(size_t(P) * I);
    o.d_mmax = dalloc(P * 4u);
    o.d_msum = dalloc(P * 4u);
    o.d_y    = dalloc(size_t(P) * H * 2u);
    o.d_yf   = dalloc(size_t(P) * H * 4u);  // zero-initialised FP32 atomic-combine target
    return o;
}

inline void p17w4_run_w13(const P17w4Experts& X, const P17w4Rows& W, const magneto::kernels::FitqMoeParams& mp13,
                          const DeviceBuffer& d_tile, P17w4MoeOut& o) {
    namespace fk = magneto::kernels;
    void* st = gpu.st->native_handle();
    fk::launch_fitq_moe_w13_het_a8_wmma_tiled(
        st, W.d_a.dev_ptr(), W.d_amax.dev_ptr(), W.d_suma.dev_ptr(), W.d_wts.dev_ptr(), W.d_off.dev_ptr(),
        X.d_s13.dev_ptr(), static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr()), X.d_sr13.dev_ptr(),
        X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(), 256u, d_tile.dev_ptr(), o.d_mid.dev_ptr(), o.d_m8.dev_ptr(),
        o.d_mmax.dev_ptr(), o.d_msum.dev_ptr(), W.P, W.max_rows, mp13);
}

inline void p17w4_run_w2(const P17w4Experts& X, const P17w4Rows& W, const magneto::kernels::FitqMoeParams& mp2,
                         const DeviceBuffer& d_tile, P17w4MoeOut& o, bool atomic) {
    namespace fk = magneto::kernels;
    void* st = gpu.st->native_handle();
    const auto* p2 = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());
    if (atomic) {
        fk::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(
            st, W.d_mid8.dev_ptr(), W.d_midmax.dev_ptr(), W.d_midsum.dev_ptr(), W.d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
            X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), W.d_src.dev_ptr(), d_tile.dev_ptr(), o.d_yf.dev_ptr(), W.P,
            W.max_rows, mp2);
    } else {
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(
            st, W.d_mid8.dev_ptr(), W.d_midmax.dev_ptr(), W.d_midsum.dev_ptr(), W.d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
            X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), d_tile.dev_ptr(), o.d_y.dev_ptr(), W.P, W.max_rows, mp2);
    }
}

// `*num_tiles_u32` header word of a `tile_ws` (call after `sync()`).
inline uint32_t p17w4_tile_count(const DeviceBuffer& d_tile) {
    return dl<uint32_t>(d_tile.view().slice(0, 4u), 1u)[0];
}

inline void p17w4_compare_moe(const std::string& tag, const P17w4MoeOut& got, const P17w4MoeOut& ref, uint32_t P,
                              uint32_t H, uint32_t I) {
    const auto r_mid = dl<uint16_t>(ref.d_mid.view(), size_t(P) * I);
    const auto r_m8  = dl<int8_t>(ref.d_m8.view(), size_t(P) * I);
    const auto r_mx  = dl<float>(ref.d_mmax.view(), P);
    const auto r_ms  = dl<int32_t>(ref.d_msum.view(), P);
    const auto r_y   = dl<uint16_t>(ref.d_y.view(), size_t(P) * H);
    const auto r_yf  = dl<float>(ref.d_yf.view(), size_t(P) * H);
    const auto g_mid = dl<uint16_t>(got.d_mid.view(), size_t(P) * I);
    const auto g_m8  = dl<int8_t>(got.d_m8.view(), size_t(P) * I);
    const auto g_mx  = dl<float>(got.d_mmax.view(), P);
    const auto g_ms  = dl<int32_t>(got.d_msum.view(), P);
    const auto g_y   = dl<uint16_t>(got.d_y.view(), size_t(P) * H);
    const auto g_yf  = dl<float>(got.d_yf.view(), size_t(P) * H);
    check_bits((tag + " w13 mid_bf16").c_str(), g_mid.data(), r_mid.data(), size_t(P) * I * 2u);
    check_bits((tag + " w13 mid_a8").c_str(), g_m8.data(), r_m8.data(), size_t(P) * I);
    check_bits((tag + " w13 mid_amax").c_str(), g_mx.data(), r_mx.data(), size_t(P) * 4u);
    check_bits((tag + " w13 mid_suma").c_str(), g_ms.data(), r_ms.data(), size_t(P) * 4u);
    check_bits((tag + " w2 y_pair").c_str(), g_y.data(), r_y.data(), size_t(P) * H * 2u);
    check_bits((tag + " w2 atomic f32").c_str(), g_yf.data(), r_yf.data(), size_t(P) * H * 4u);
}

// [p17w4-1] BM = 128 tiled prefill MoE vs the BM = 64 reference.
inline void p17w4_bm128_case(uint32_t layout) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 8u, H = 512u, I = 256u, rot_out = 128u;
    const std::vector<uint32_t> counts = {0u, 1u, 127u, 128u, 129u, 300u, 1000u, 2500u};
    Rng r(0x17E60000ULL + layout);
    P17w4Experts X = p17w4_make_experts(r, E, H, I, layout);
    P17w4Rows    W = p17w4_make_rows(r, H, I, counts);
    const uint32_t P = W.P;
    CHECK(P >= 4096u && W.max_rows >= 128u);
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));

    fk::FitqMoeParams mp13{};
    mp13.num_rows = P; mp13.num_experts = E; mp13.topk = 1u; mp13.hidden_size = H; mp13.inter_size = I;
    mp13.rot_in = 128u; mp13.rot_out = rot_out; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp13.code_mask = X.mask13;

    // Variant 0 = reference (BM128 off => BM64 t46 split); 1 = BM128 (`w2` rebuilds); 2 = BM128 + `w2` `reuse_tiles`.
    constexpr int kVariants = 3;
    const int     bm128_of[kVariants] = {0, 1, 1};
    const bool    reuse_of[kVariants] = {false, false, true};
    P17w4MoeOut   out[kVariants];
    fk::fitq_set_t46_pf_p17_override_for_test(1);
    for (int v = 0; v < kVariants; ++v) {
        out[v] = p17w4_alloc_out(P, H, I);
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(bm128_of[v]);
        fk::FitqMoeParams mp2 = mp13;
        mp2.code_mask   = X.mask2;
        mp2.reuse_tiles = reuse_of[v];
        // Proof that the intended tile height was really taken (a silent BM = 64 fallback would pass the bit compare):
        // `*num_tiles` = sum_e ceil(rows_e / BM) with BM = 128 (ON) / 64 (OFF).
        const uint32_t bm = (bm128_of[v] != 0) ? 128u : 64u;
        uint32_t expect_tiles = 0u;
        for (const uint32_t c : counts) expect_tiles += (c + bm - 1u) / bm;
        p17w4_run_w13(X, W, mp13, d_tile, out[v]);
        sync();
        CHECK(p17w4_tile_count(d_tile) == expect_tiles);
        p17w4_run_w2(X, W, mp2, d_tile, out[v], /*atomic=*/false);
        p17w4_run_w2(X, W, mp2, d_tile, out[v], /*atomic=*/true);  // tile list untouched by the BF16 `w2`
        sync();
        CHECK(p17w4_tile_count(d_tile) == expect_tiles);  // `w2` kept (reuse) or rebuilt the SAME-height list
    }
    fk::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
    fk::fitq_set_t46_pf_p17_override_for_test(-1);
    sync();
    for (int v = 1; v < kVariants; ++v) {
        p17w4_compare_moe("p17w4 bm128 code_mask=" + std::to_string(layout) + (reuse_of[v] ? " reuse" : " rebuild"),
                          out[v], out[0], P, H, I);
    }
}

// [p17w4-2] BM = 16 split-SIMT `kMode` (t4 / t6 specialized single launch) vs generic / vs no split-SIMT.
inline void p17w4_simt_case(uint32_t layout, uint32_t R) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 8u, H = 512u, I = 256u, rot_out = 128u;
    std::vector<uint32_t> counts(E);
    for (uint32_t e = 0; e < E; ++e) counts[e] = ((e & 1u) != 0u) ? 1u : R;  // SIMT (rows <= 2) and WMMA tiles mix
    Rng r(0x17E70000ULL + uint64_t(layout) * 64u + R);
    P17w4Experts X = p17w4_make_experts(r, E, H, I, layout);
    P17w4Rows    W = p17w4_make_rows(r, H, I, counts);
    const uint32_t P = W.P;
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));

    fk::FitqMoeParams mp13{};
    mp13.num_rows = P; mp13.num_experts = E; mp13.topk = 1u; mp13.hidden_size = H; mp13.inter_size = I;
    mp13.rot_in = 128u; mp13.rot_out = rot_out; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp13.code_mask = X.mask13;
    fk::FitqMoeParams mp2 = mp13;
    mp2.code_mask = X.mask2;

    // Variant 0 = reference (split-SIMT on, `kMode` off); 1 = split-SIMT on + `kMode` on; 2 = split-SIMT off.
    constexpr int kVariants = 3;
    const int     split_of[kVariants] = {1, 1, 0};
    const int     t46_of[kVariants]   = {0, 1, 0};
    P17w4MoeOut   out[kVariants];
    for (int v = 0; v < kVariants; ++v) {
        out[v] = p17w4_alloc_out(P, H, I);
        fk::fitq_set_bm16_split_simt_override_for_test(split_of[v]);
        fk::fitq_set_moe_bm16_simt_t46_p17_override_for_test(t46_of[v]);
        p17w4_run_w13(X, W, mp13, d_tile, out[v]);
        p17w4_run_w2(X, W, mp2, d_tile, out[v], /*atomic=*/false);
        p17w4_run_w2(X, W, mp2, d_tile, out[v], /*atomic=*/true);
    }
    fk::fitq_set_bm16_split_simt_override_for_test(-1);
    fk::fitq_set_moe_bm16_simt_t46_p17_override_for_test(-1);
    sync();
    for (int v = 1; v < kVariants; ++v) {
        p17w4_compare_moe("p17w4 simt code_mask=" + std::to_string(layout) + " R=" + std::to_string(R) +
                              " split=" + std::to_string(split_of[v]) + " t46=" + std::to_string(t46_of[v]),
                          out[v], out[0], P, H, I);
    }
}

// [p17w4-3] BM = 16 `w13` with `reuse_tiles`: skips the tile rebuild.
inline void p17w4_w13_reuse_case() {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 8u, H = 512u, I = 256u, R = 8u;
    std::vector<uint32_t> counts(E);
    for (uint32_t e = 0; e < E; ++e) counts[e] = ((e & 1u) != 0u) ? 1u : R;
    Rng r(0x17E80000ULL);
    P17w4Experts X = p17w4_make_experts(r, E, H, I, 0x7Fu);
    P17w4Rows    W = p17w4_make_rows(r, H, I, counts);
    const uint32_t P = W.P;
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));

    fk::FitqMoeParams mp{};
    mp.num_rows = P; mp.num_experts = E; mp.topk = 1u; mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = 128u; mp.rot_out = 128u; mp.activation = fk::FitqMoeActivation::SiluSwiglu;

    P17w4MoeOut a = p17w4_alloc_out(P, H, I), b = p17w4_alloc_out(P, H, I), c = p17w4_alloc_out(P, H, I);
    p17w4_run_w13(X, W, mp, d_tile, a);               // builds the tile list
    fk::FitqMoeParams mpr = mp;
    mpr.reuse_tiles = true;
    p17w4_run_w13(X, W, mpr, d_tile, b);              // reuses it
    // Proof of the skip: with the tile list header zeroed (`*num_tiles == 0`) a reusing launch does no work at all.
    CHECK_OK(gpu.st->memset_async(d_tile.view(), 0, fk::fitq_moe_tile_ws_bytes(P, E)));
    p17w4_run_w13(X, W, mpr, d_tile, c);
    sync();

    const auto ra = dl<uint16_t>(a.d_mid.view(), size_t(P) * I);
    const auto rb = dl<uint16_t>(b.d_mid.view(), size_t(P) * I);
    check_bits("p17w4 w13 reuse_tiles mid_bf16", rb.data(), ra.data(), size_t(P) * I * 2u);
    check_bits("p17w4 w13 reuse_tiles mid_a8", dl<int8_t>(b.d_m8.view(), size_t(P) * I).data(),
               dl<int8_t>(a.d_m8.view(), size_t(P) * I).data(), size_t(P) * I);
    const char* env = std::getenv("MAGNETO_FITQ_MOE_REUSE_TILES_P17");
    if (!(env != nullptr && env[0] == '0')) {
        const auto rc = dl<uint16_t>(c.d_mid.view(), size_t(P) * I);
        bool all_zero = true;
        for (const uint16_t v : rc) all_zero = all_zero && (v == 0u);
        CHECK(all_zero);  // the reusing launch did NOT rebuild the (zeroed) tile list
    }
}

// [p17w4-4] Dense BM = 16 split output.
inline void p17w4_dense_split_case(FitqStorageKind kind, FitqCodeType code, uint32_t M, int path) {
    namespace fk = magneto::kernels;
    constexpr uint32_t N = 3456u, K = 2304u, split_n = 3072u;  // gate_r -> gate (3072) + r (384)
    const bool     plain = (kind == FitqStorageKind::Plain8);
    const uint32_t ct    = static_cast<uint32_t>(code);
    Rng r(0x17E90000ULL + uint64_t(M) * 16u + (plain ? 7u : ct) + uint64_t(path));
    void* st = gpu.st->native_handle();

    DeviceBuffer d_w;
    if (plain) {
        std::vector<uint8_t> w(size_t(N) * K);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        d_w = dup(w);
    } else {
        std::vector<uint32_t> w(size_t(N / 16u) * (K / 16u) * fitq_code_spec(code)->W);
        for (auto& v : w) v = rand_u32(r);
        d_w = dup(w);
    }
    std::vector<uint16_t> sr(N);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& v : os) v = rand_u32(r);
    std::vector<int8_t>   a(size_t(M) * K);
    std::vector<float>    amax(M);
    std::vector<int32_t>  suma(M);
    for (auto& v : a) v = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
    for (uint32_t m = 0; m < M; ++m) {
        amax[m] = 0.5f + 1.5f * static_cast<float>(r.uni());
        suma[m] = static_cast<int32_t>(rand_u32(r) % 4001u) - 2000;
    }
    auto d_sr = dup(sr), d_os = dup(os), d_a = dup(a), d_amax = dup(amax), d_suma = dup(suma);
    auto d_ws = dalloc(fk::kFitqDenseSplitkScratchBytes);  // zeroed once: the fused path's counters self-reset

    // path 0: `bm16` kernel (no workspace); 1: Split-K p1 + p2 (workspace, no counters); 2: fused Split-K (counters).
    void* ws = (path == 0) ? nullptr : d_ws.dev_ptr();
    // Pin the fused-Split-K gate so the env cannot silently turn path 2 into path 1 (or vice versa).
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(path == 2 ? 1 : 0);
    for (const bool f32 : {false, true}) {
        const size_t ebytes = f32 ? 4u : 2u;
        auto d_ref = dalloc(size_t(M) * N * ebytes);
        fk::FitqDenseParams dp{};
        dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = 128u; dp.unit = 0.0209f;
        dp.kind = kind; dp.code = code; dp.out_is_f32 = f32; dp.splitk_has_counters = (path == 2);
        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_ref.dev_ptr(), dp, ws);

        auto d_y0 = dalloc(size_t(M) * N * ebytes);  // `[M, split_n]` (bf16) or the full `[M, N]` (f32: split ignored)
        auto d_y1 = dalloc(size_t(M) * (N - split_n) * ebytes);
        fk::FitqDenseParams ds = dp;
        ds.y_out2 = d_y1.dev_ptr();
        ds.split_n = split_n;
        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_y0.dev_ptr(), ds, ws);
        sync();

        const std::string tag = std::string("p17w4 dense y_out2 ") + (plain ? "p8" : ("t" + std::to_string(ct))) +
                                " M=" + std::to_string(M) + " path=" + std::to_string(path) + (f32 ? " f32" : " bf16");
        if (f32) {
            // FP32 output ignores the split: everything lands in `y_out`, `y_out2` stays untouched (zero).
            check_bits((tag + " y0").c_str(), dl<uint8_t>(d_y0.view(), size_t(M) * N * 4u).data(),
                       dl<uint8_t>(d_ref.view(), size_t(M) * N * 4u).data(), size_t(M) * N * 4u);
            const auto y1 = dl<uint8_t>(d_y1.view(), size_t(M) * (N - split_n) * 4u);
            bool all_zero = true;
            for (const uint8_t v : y1) all_zero = all_zero && (v == 0u);
            CHECK(all_zero);
        } else {
            const auto ref = dl<uint16_t>(d_ref.view(), size_t(M) * N);
            const auto y0  = dl<uint16_t>(d_y0.view(), size_t(M) * split_n);
            const auto y1  = dl<uint16_t>(d_y1.view(), size_t(M) * (N - split_n));
            std::vector<uint16_t> e0(size_t(M) * split_n), e1(size_t(M) * (N - split_n));
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t c = 0; c < split_n; ++c) e0[size_t(m) * split_n + c] = ref[size_t(m) * N + c];
                for (uint32_t c = split_n; c < N; ++c)
                    e1[size_t(m) * (N - split_n) + (c - split_n)] = ref[size_t(m) * N + c];
            }
            check_bits((tag + " y0").c_str(), y0.data(), e0.data(), e0.size() * 2u);
            check_bits((tag + " y1").c_str(), y1.data(), e1.data(), e1.size() * 2u);
        }
    }
}

[[maybe_unused]] void test_p17_w4_fitq_wmma() {
    namespace fk = magneto::kernels;
    std::printf("[p17w4] FITQ WMMA P17 W4: BM128 prefill MoE, bm16 split-SIMT t46 kMode, w13 reuse_tiles, dense bm16 y_out2 (A/B 0-bit-diff)\n");
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u, 0x7Fu}) p17w4_bm128_case(layout);
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u, 0x7Fu}) {
        for (const uint32_t R : {1u, 2u, 8u}) p17w4_simt_case(layout, R);
    }
    p17w4_w13_reuse_case();
    struct Fmt { FitqStorageKind kind; FitqCodeType code; };
    const Fmt fmts[2] = {{FitqStorageKind::Plain8, FitqCodeType::T3}, {FitqStorageKind::Packed, FitqCodeType::T4}};
    for (const Fmt& f : fmts) {
        for (const uint32_t M : {1u, 5u, 16u}) {
            for (const int path : {0, 1, 2}) p17w4_dense_split_case(f.kind, f.code, M, path);
        }
    }
    // Always leave every override at its env default for the tests that follow.
    fk::fitq_set_t46_pf_p17_override_for_test(-1);
    fk::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
    fk::fitq_set_moe_bm16_simt_t46_p17_override_for_test(-1);
    fk::fitq_set_bm16_split_simt_override_for_test(-1);
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(-1);
}
