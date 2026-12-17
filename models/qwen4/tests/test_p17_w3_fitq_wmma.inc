// models/qwen4/tests/test_p17_w3_fitq_wmma.inc — [p17w3] FITQ WMMA P17 W3 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after
// `test_p17_w2_fitq_p2p.inc`, before `main`), so it reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`, `sync`,
// `Rng`, `rand_bf16`, `rand_u32`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`). The owner of that file
// must add:
//     #include "test_p17_w3_fitq_wmma.inc"          (next to `test_p17_w2_fitq_p2p.inc`)
//     test_p17_w3_fitq_wmma();                      (in `main`, after the other FITQ property tests)
//
// Every check runs the SAME launcher more than once in one process, with the P17 path forced OFF (pre-P17 reference) and
// ON via the test-only overrides declared in `fitq_launchers.hpp` / `fitq_wmma_tiles.hpp`, and compares the raw output BITS:
//   [p17w3-1] `MAGNETO_FITQ_MOE_T46_DEC_P17` + `MAGNETO_FITQ_BM16_OPT` (w2 3-deep prefetch): BM = 16 tiled het MoE `w13`
//             (mid bf16 + A8 re-quant outputs) and `w2` (bf16 pair scatter AND the FP32-atomic combine), rows per expert
//             in {1,2,3,5,8,16} (`rows <= 2` = inline SIMT tile, `>= 3` = WMMA tile + prefetch ring; odd experts get 1 row
//             so SIMT and WMMA tiles mix in ONE launch), `code_mask` in {0x10, 0x40, 0x50, 0x7F}. Reference = {dec 0, opt 0};
//             variants {dec 1, opt 1}, {dec 0, opt 1}, {dec 1, opt 0}. (`w2` atomic is intentionally not split by code type
//             (like BM = 64); there every token receives exactly ONE add onto 0 (`topk = 1`) => deterministic bits.)
//   [p17w3-2] `MAGNETO_FITQ_MOE_REUSE_TILES_P17`: `w13` then `w2` with `reuse_tiles` false vs true for BM = 16 (rows 8),
//             BM = 64 (rows 40, `w13` also BM = 64) and the mismatch case (rows 24 => `w13` builds BM = 32 tiles, `w2` BM = 64:
//             `w2` MUST still rebuild even with the flag set).
//   [p17w3-3] `MAGNETO_FITQ_DENSE_BM16_FUSED_SK_P17`: fused single-launch Split-K vs `p1 + p2` for Plain8 / T4 / T6,
//             M in {1,4,8,16}, N in {512,2048,4096,8192}, K >= 2048, rot_out in {1,128}, bf16 / f32 output; 8 back-to-back
//             launches on ONE once-zeroed workspace (self-resetting tickets; counter tail == 0 after every launch) and
//             4x HipGraph capture + replay.

constexpr float kP17w3Units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kP17w3Codes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                         FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                         FitqCodeType::T6};

// Code type of expert `e` for a target `code_mask` layout: 0x10 = all t4, 0x40 = all t6, 0x50 = t4 / t6 interleaved,
// anything else (0x7F) = all 7 code types (`e % 7`).
inline uint32_t p17w3_ct_for(uint32_t layout, uint32_t e) {
    switch (layout) {
        case 0x10u: return 4u;
        case 0x40u: return 6u;
        case 0x50u: return (e & 1u) != 0u ? 6u : 4u;
        default:    return e % 7u;
    }
}

struct P17w3Experts {
    uint32_t E = 0u, H = 0u, I = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2;
};

inline P17w3Experts p17w3_make_experts(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t layout) {
    namespace fk = magneto::kernels;
    P17w3Experts X;
    X.E = E; X.H = H; X.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = p17w3_ct_for(layout, e), c2 = p17w3_ct_for(layout, e + 1u);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kP17w3Units[c13], c13};
        d2[e]  = {slab2.size(), kP17w3Units[c2], c2};
        X.mask13 |= 1u << c13;
        X.mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kP17w3Codes[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(kP17w3Codes[c2])->W; ++i)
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

// Sorted-by-expert MoE inputs with `rows_e = (e odd) ? 1 : R` rows per expert (`max_rows_per_expert == R`).
struct P17w3Rows {
    uint32_t P = 0u;
    std::vector<int32_t> off;
    DeviceBuffer d_off, d_a, d_amax, d_suma, d_wts, d_src;  // w13 inputs (sorted) + atomic `src_pair` (pair -> own token)
    DeviceBuffer d_mid8, d_midmax, d_midsum;                // random w2 inputs
};

inline P17w3Rows p17w3_make_rows(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t R) {
    P17w3Rows X;
    X.off.assign(E + 1u, 0);
    for (uint32_t e = 0; e < E; ++e) X.off[e + 1u] = X.off[e] + static_cast<int32_t>((e & 1u) != 0u ? 1u : R);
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
        src[i]   = static_cast<int32_t>(i);  // topk == 1: `sp / 1 == i` => each pair owns output row `i`
    }
    X.d_off = dup(X.off); X.d_a = dup(a); X.d_amax = dup(amax); X.d_suma = dup(suma); X.d_wts = dup(wts);
    X.d_src = dup(src); X.d_mid8 = dup(m8); X.d_midmax = dup(mamax); X.d_midsum = dup(msuma);
    return X;
}

// [p17w3-1] BM = 16 tiled het MoE: t46_dec (compile-time code type + inline SIMT tiles) and w2 kOpt prefetch, bitwise.
inline void p17w3_dec_case(uint32_t layout, uint32_t R) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 8u, H = 512u, I = 256u, w2_rot_in = 256u, rot_out = 128u;
    Rng r(0x17E30000ULL + uint64_t(layout) * 64u + R);
    P17w3Experts X = p17w3_make_experts(r, E, H, I, layout);
    P17w3Rows    W = p17w3_make_rows(r, E, H, I, R);
    const uint32_t P = W.P;
    void* st = gpu.st->native_handle();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));

    fk::FitqMoeParams mp13{};
    mp13.num_rows = P; mp13.num_experts = E; mp13.topk = 1u; mp13.hidden_size = H; mp13.inter_size = I;
    mp13.rot_in = 128u; mp13.rot_out = rot_out; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp13.code_mask = X.mask13;
    fk::FitqMoeParams mp2 = mp13;
    mp2.code_mask = X.mask2;

    // Variant 0 = reference {dec 0, opt 0}; 1 = {dec 1, opt 1}; 2 = {dec 0, opt 1}; 3 = {dec 1, opt 0}.
    constexpr int kVariants = 4;
    const int     dec_of[kVariants] = {0, 1, 0, 1};
    const int     opt_of[kVariants] = {0, 1, 1, 0};
    DeviceBuffer d_mid[kVariants], d_m8[kVariants], d_mmax[kVariants], d_msum[kVariants], d_y[kVariants], d_yf[kVariants];
    for (int v = 0; v < kVariants; ++v) {
        d_mid[v]  = dalloc(size_t(P) * I * 2u);
        d_m8[v]   = dalloc(size_t(P) * I);
        d_mmax[v] = dalloc(P * 4u);
        d_msum[v] = dalloc(P * 4u);
        d_y[v]    = dalloc(size_t(P) * H * 2u);
        d_yf[v]   = dalloc(size_t(P) * H * 4u);  // zero-initialised FP32 atomic-combine target
        fk::fitq_set_t46_dec_p17_override_for_test(dec_of[v]);
        fk::fitq_set_wmma_opt_override_for_test(2, opt_of[v]);
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, W.d_a.dev_ptr(), W.d_amax.dev_ptr(), W.d_suma.dev_ptr(),
                                                  W.d_wts.dev_ptr(), W.d_off.dev_ptr(), X.d_s13.dev_ptr(), p13,
                                                  X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(),
                                                  w2_rot_in, d_tile.dev_ptr(), d_mid[v].dev_ptr(), d_m8[v].dev_ptr(),
                                                  d_mmax[v].dev_ptr(), d_msum[v].dev_ptr(), P, R, mp13);
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, W.d_mid8.dev_ptr(), W.d_midmax.dev_ptr(), W.d_midsum.dev_ptr(),
                                                 W.d_off.dev_ptr(), X.d_s2.dev_ptr(), p2, X.d_sr2.dev_ptr(),
                                                 X.d_os2.dev_ptr(), d_tile.dev_ptr(), d_y[v].dev_ptr(), P, R, mp2);
        fk::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(st, W.d_mid8.dev_ptr(), W.d_midmax.dev_ptr(),
                                                        W.d_midsum.dev_ptr(), W.d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
                                                        X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), W.d_src.dev_ptr(),
                                                        d_tile.dev_ptr(), d_yf[v].dev_ptr(), P, R, mp2);
    }
    fk::fitq_set_t46_dec_p17_override_for_test(-1);
    fk::fitq_set_wmma_opt_override_for_test(2, -1);
    sync();

    const auto ref_mid = dl<uint16_t>(d_mid[0].view(), size_t(P) * I);
    const auto ref_m8  = dl<int8_t>(d_m8[0].view(), size_t(P) * I);
    const auto ref_mx  = dl<float>(d_mmax[0].view(), P);
    const auto ref_ms  = dl<int32_t>(d_msum[0].view(), P);
    const auto ref_y   = dl<uint16_t>(d_y[0].view(), size_t(P) * H);
    const auto ref_yf  = dl<float>(d_yf[0].view(), size_t(P) * H);
    for (int v = 1; v < kVariants; ++v) {
        const std::string tag = "p17w3 dec code_mask=" + std::to_string(layout) + " R=" + std::to_string(R) +
                                " dec=" + std::to_string(dec_of[v]) + " opt=" + std::to_string(opt_of[v]);
        const auto mid = dl<uint16_t>(d_mid[v].view(), size_t(P) * I);
        const auto m8  = dl<int8_t>(d_m8[v].view(), size_t(P) * I);
        const auto mx  = dl<float>(d_mmax[v].view(), P);
        const auto ms  = dl<int32_t>(d_msum[v].view(), P);
        const auto y   = dl<uint16_t>(d_y[v].view(), size_t(P) * H);
        const auto yf  = dl<float>(d_yf[v].view(), size_t(P) * H);
        check_bits((tag + " w13 mid_bf16").c_str(), mid.data(), ref_mid.data(), size_t(P) * I * 2u);
        check_bits((tag + " w13 mid_a8").c_str(), m8.data(), ref_m8.data(), size_t(P) * I);
        check_bits((tag + " w13 mid_amax").c_str(), mx.data(), ref_mx.data(), size_t(P) * 4u);
        check_bits((tag + " w13 mid_suma").c_str(), ms.data(), ref_ms.data(), size_t(P) * 4u);
        check_bits((tag + " w2 y_pair").c_str(), y.data(), ref_y.data(), size_t(P) * H * 2u);
        check_bits((tag + " w2 atomic f32").c_str(), yf.data(), ref_yf.data(), size_t(P) * H * 4u);
    }
}

// [p17w3-2] `reuse_tiles` (skip the `w2` tile rebuild) vs rebuild, bitwise.
inline void p17w3_reuse_case(uint32_t R) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 8u, H = 512u, I = 256u, w2_rot_in = 256u, rot_out = 128u;
    Rng r(0x17E40000ULL + R);
    P17w3Experts X = p17w3_make_experts(r, E, H, I, 0x7Fu);
    P17w3Rows    W = p17w3_make_rows(r, E, H, I, R);
    const uint32_t P = W.P;
    void* st = gpu.st->native_handle();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
    auto d_mid  = dalloc(size_t(P) * I * 2u);

    fk::FitqMoeParams mp{};
    mp.num_rows = P; mp.num_experts = E; mp.topk = 1u; mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = 128u; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;

    DeviceBuffer d_m8[2], d_mmax[2], d_msum[2], d_y[2];
    for (int v = 0; v < 2; ++v) {
        d_m8[v]   = dalloc(size_t(P) * I);
        d_mmax[v] = dalloc(P * 4u);
        d_msum[v] = dalloc(P * 4u);
        d_y[v]    = dalloc(size_t(P) * H * 2u);
        // `w13` leaves its tile list in `d_tile`; `w2` either rebuilds it (v == 0) or reuses it (v == 1).
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, W.d_a.dev_ptr(), W.d_amax.dev_ptr(), W.d_suma.dev_ptr(),
                                                  W.d_wts.dev_ptr(), W.d_off.dev_ptr(), X.d_s13.dev_ptr(), p13,
                                                  X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(),
                                                  w2_rot_in, d_tile.dev_ptr(), d_mid.dev_ptr(), d_m8[v].dev_ptr(),
                                                  d_mmax[v].dev_ptr(), d_msum[v].dev_ptr(), P, R, mp);
        fk::FitqMoeParams mp2 = mp;
        mp2.reuse_tiles = (v == 1);
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_m8[v].dev_ptr(), d_mmax[v].dev_ptr(), d_msum[v].dev_ptr(),
                                                 W.d_off.dev_ptr(), X.d_s2.dev_ptr(), p2, X.d_sr2.dev_ptr(),
                                                 X.d_os2.dev_ptr(), d_tile.dev_ptr(), d_y[v].dev_ptr(), P, R, mp2);
    }
    sync();
    const std::string tag = "p17w3 reuse_tiles R=" + std::to_string(R);
    check_bits((tag + " mid_a8").c_str(), dl<int8_t>(d_m8[1].view(), size_t(P) * I).data(),
               dl<int8_t>(d_m8[0].view(), size_t(P) * I).data(), size_t(P) * I);
    check_bits((tag + " y_pair").c_str(), dl<uint16_t>(d_y[1].view(), size_t(P) * H).data(),
               dl<uint16_t>(d_y[0].view(), size_t(P) * H).data(), size_t(P) * H * 2u);
}

// [p17w3-3] Fused single-launch Split-K vs `p1 + p2`.
inline bool p17w3_counters_zero(const DeviceBuffer& ws) {
    namespace fk = magneto::kernels;
    const auto c = dl<uint32_t>(ws.view().slice(fk::kFitqSplitkCounterOffset, 64u * sizeof(uint32_t)), 64u);
    for (const uint32_t v : c) {
        if (v != 0u) return false;
    }
    return true;
}

inline void p17w3_fused_sk_case(FitqStorageKind kind, FitqCodeType code, uint32_t N, uint32_t K) {
    namespace fk = magneto::kernels;
    const bool     plain = (kind == FitqStorageKind::Plain8);
    const uint32_t ct    = static_cast<uint32_t>(code);
    Rng r(0x17E50000ULL + uint64_t(N) * 8u + K + (plain ? 7u : ct));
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
    auto d_sr = dup(sr), d_os = dup(os);
    // The workspace is zeroed ONCE here (`dalloc` zero-fills) and never again: the fused kernel must leave its counters 0.
    auto d_ws = dalloc(fk::kFitqDenseSplitkScratchBytes);

    for (const uint32_t M : {1u, 4u, 8u, 16u}) {
        std::vector<int8_t> a(size_t(M) * K);
        std::vector<float>   amax(M);
        std::vector<int32_t> suma(M);
        for (auto& v : a) v = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
        for (uint32_t m = 0; m < M; ++m) {
            amax[m] = 0.5f + 1.5f * static_cast<float>(r.uni());
            suma[m] = static_cast<int32_t>(rand_u32(r) % 4001u) - 2000;
        }
        auto d_a = dup(a), d_amax = dup(amax), d_suma = dup(suma);

        for (const uint32_t rot_out : {1u, 128u}) {
            for (const bool f32 : {false, true}) {
                fk::FitqDenseParams dp{};
                dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = rot_out; dp.unit = 0.0209f;
                dp.kind = kind; dp.code = code; dp.out_is_f32 = f32; dp.splitk_has_counters = true;
                const size_t ybytes = size_t(M) * N * (f32 ? 4u : 2u);
                auto d_y = dalloc(ybytes);
                const auto launch = [&](int mode) {
                    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(mode);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0, ybytes));
                    fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                                  d_sr.dev_ptr(), d_os.dev_ptr(), d_y.dev_ptr(), dp, d_ws.dev_ptr());
                };
                const std::string fmt = plain ? std::string("p8") : ("t" + std::to_string(ct));
                const std::string tag = std::string("p17w3 fused_sk ") + fmt +
                                        " M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                        " rot=" + std::to_string(rot_out) + (f32 ? " f32" : " bf16");

                launch(0);  // reference: p1 + p2 (never touches the counter tail)
                sync();
                const auto ref = dl<uint8_t>(d_y.view(), ybytes);
                CHECK(p17w3_counters_zero(d_ws));

                for (int rep = 0; rep < 8; ++rep) {  // back-to-back fused launches without re-zeroing the workspace
                    launch(1);
                    sync();
                    const auto got = dl<uint8_t>(d_y.view(), ybytes);
                    check_bits((tag + " eager " + std::to_string(rep)).c_str(), got.data(), ref.data(), ybytes);
                    CHECK(p17w3_counters_zero(d_ws));
                }

                // HipGraph: capture ONE fused launch, replay 4x (counters must self-reset for every replay).
                if (M != 4u && M != 8u && (N == 2048u || N == 8192u) && rot_out == 128u && !f32) {
                    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
                    std::unique_ptr<HipGraphExec> exec;
                    CHECK_OK(gpu.st->begin_capture());
                    fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                                  d_sr.dev_ptr(), d_os.dev_ptr(), d_y.dev_ptr(), dp, d_ws.dev_ptr());
                    CHECK_OK(gpu.st->end_capture(&exec));
                    CHECK(exec != nullptr && exec->valid());
                    if (exec != nullptr && exec->valid()) {
                        for (int rep = 0; rep < 4; ++rep) {
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0, ybytes));
                            CHECK_OK(gpu.st->launch_graph(*exec));
                            sync();
                            const auto got = dl<uint8_t>(d_y.view(), ybytes);
                            check_bits((tag + " graph " + std::to_string(rep)).c_str(), got.data(), ref.data(), ybytes);
                            CHECK(p17w3_counters_zero(d_ws));
                        }
                    }
                }
                fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(-1);
            }
        }
    }
}

[[maybe_unused]] void test_p17_w3_fitq_wmma() {
    namespace fk = magneto::kernels;
    std::printf("[p17w3] FITQ WMMA P17 W3: bm16 t46 dec + w2 kOpt, reuse_tiles, fused dense Split-K (A/B 0-bit-diff)\n");
    for (const uint32_t layout : {0x10u, 0x40u, 0x50u, 0x7Fu}) {
        for (const uint32_t R : {1u, 2u, 3u, 5u, 8u, 16u}) p17w3_dec_case(layout, R);
    }
    for (const uint32_t R : {8u, 40u, 24u}) p17w3_reuse_case(R);
    struct Fmt { FitqStorageKind kind; FitqCodeType code; };
    const Fmt fmts[3] = {{FitqStorageKind::Plain8, FitqCodeType::T3}, {FitqStorageKind::Packed, FitqCodeType::T4},
                         {FitqStorageKind::Packed, FitqCodeType::T6}};
    struct Shape { uint32_t N, K; };
    const Shape shapes[4] = {{512u, 2048u}, {2048u, 4096u}, {4096u, 2112u}, {8192u, 2048u}};
    for (const Fmt& f : fmts) {
        for (const Shape& s : shapes) p17w3_fused_sk_case(f.kind, f.code, s.N, s.K);
    }
    // Always leave every override at its env default for the tests that follow.
    fk::fitq_set_t46_dec_p17_override_for_test(-1);
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(-1);
    fk::fitq_set_wmma_opt_override_for_test(2, -1);
}
