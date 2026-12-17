// models/qwen4/tests/test_p24_w4_fitq.inc — [p24w4] FITQ P24 W4 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU and #includes nothing: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`
// (after `test_p23_w4_fitq.inc`, before `main`). Reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`, `sync`,
// `upload_bytes`, `Rng`, `rand_u32`, `f2b`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`) and headers
// (`fitq_launchers.hpp`, `fitq_wmma_tiles.hpp`, `qwen4_kernels.hpp`). Every helper lives in `namespace p24w4`.
//
// Integration in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p24_w4_fitq.inc"        (after `#include "test_p23_w4_fitq.inc"`)
//     run_p24_w4_fitq_tests();               (in `main`, after `test_p23_w4_fitq();`)
//
// Coverage (ALL 0-bit-diff, RAII-restoring every override to -1 on exit):
//   [p24w4-1] `MAGNETO_FITQ_SHARED_FUSE_P24` (Lever 4A):
//             - `T in {1, 2, 4, 8, 16}`, `H = 2048`, `Is in {256, 512}`, `F32` (TP=2) and `BF16` (1x) outputs.
//             - SIMT (`w13_het_a8_simt` + `w2_het_a8_simt_combine`, both Split-K and `simt_all`) and WMMA BM=16 tiled
//               (`w13_het_a8_wmma_tiled_gather` + `w2_het_a8_wmma_tiled` + `scatter_combine_bf16`).
//             - Bitwise equality vs separate P23 routed MoE + `launch_moe_shared_combine(..., rows_exact=true)`.
//             - Strict `rows_exact` bitwise equality: `T = 1` (SIMT fused) == `T = 2, 4, 8, 16` (WMMA fused) per token.
//             - Launch counter verification (`w13` + `down` counters) and HipGraph capture/replay invariance (T=1, T=8).
//   [p24w4-2] `MAGNETO_FITQ_PF_1X8_P24` (Lever 4B):
//             - `M in {64, 65, 128, 256, 512, 1024, 2048}`, `IS_PLAIN8 = true/false` (Plain8 + Packed T2/T4/T5/T6),
//               `rot_out in {1, 128}`, `split_n in {0, 2048}`, F32 & BF16 outputs, full & partial K chunks (`K = 176, 512`).
//             - Bitwise equality vs P23 `k_fitq_dense_a8_wmma_1x8` (`MAGNETO_FITQ_PF_1X8_P24 = 0`) + counter check.

namespace p24w4 {

namespace fk = magneto::kernels;

constexpr float kUnits[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kCodes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                    FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                    FitqCodeType::T6};

struct OverrideGuard {
    OverrideGuard() = default;
    OverrideGuard(const OverrideGuard&) = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
    ~OverrideGuard() {
        fk::fitq_set_shared_fuse_p24_override_for_test(-1);
        fk::fitq_set_pf_1x8_p24_override_for_test(-1);
        fk::fitq_set_dec_p23_override_for_test(-1);
        fk::fitq_set_pf_p23_override_for_test(-1);
        fk::fitq_set_t46_dec_p17_override_for_test(-1);
        fk::fitq_set_bm16_split_simt_override_for_test(-1);
        fk::fitq_reset_p24_counters_for_test();
    }
};

inline std::vector<int8_t> rand_i8(Rng& r, size_t n) {
    std::vector<int8_t> v(n);
    for (auto& x : v) x = static_cast<int8_t>(static_cast<int32_t>(rand_u32(r) & 0xFFu) - 128);
    return v;
}

inline std::vector<uint16_t> rand_bf16(Rng& r, size_t n, float scale = 0.25f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2b(static_cast<float>(r.gauss()) * scale);
    return v;
}

inline std::vector<int32_t> rand_routing(Rng& r, uint32_t T, uint32_t E, uint32_t K) {
    std::vector<int32_t> ids(size_t(T) * K);
    std::vector<int32_t> perm(E);
    for (uint32_t t = 0; t < T; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t j = k + static_cast<uint32_t>(r.below(E - k));
            std::swap(perm[k], perm[j]);
            ids[size_t(t) * K + k] = perm[k];
        }
    }
    return ids;
}

struct MoeFixture {
    uint32_t E = 0u, H = 0u, I = 0u, Is = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2, d_sin13;
    DeviceBuffer d_sh_gw, d_sh_uw, d_sh_dw, d_sh_ginp;
};

inline MoeFixture make_moe_fixture(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t Is, bool mixed_all7) {
    MoeFixture F;
    F.E = E; F.H = H; F.I = I; F.Is = Is;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = mixed_all7 ? (e % 7u) : ((e & 1u) != 0u ? 6u : 4u);
        const uint32_t c2  = mixed_all7 ? ((e + 1u) % 7u) : ((e & 1u) != 0u ? 4u : 6u);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kUnits[c13], c13};
        d2[e]  = {slab2.size(), kUnits[c2], c2};
        F.mask13 |= 1u << c13;
        F.mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kCodes[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(kCodes[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2)  v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)), os2(size_t(E) * (H / 32u));
    std::vector<uint32_t> sin13(H / 32u);
    for (auto& w : os13)  w = rand_u32(r);
    for (auto& w : sin2)  w = rand_u32(r);
    for (auto& w : os2)   w = rand_u32(r);
    for (auto& w : sin13) w = rand_u32(r);

    F.d_s13   = dup(slab13); F.d_s2 = dup(slab2); F.d_d13 = dup(d13); F.d_d2 = dup(d2);
    F.d_sr13  = dup(sr13); F.d_sr2 = dup(sr2); F.d_os13 = dup(os13); F.d_os2 = dup(os2);
    F.d_sin2  = dup(sin2); F.d_sin13 = dup(sin13);
    F.d_sh_gw   = dup(rand_bf16(r, size_t(Is) * H, 0.15f));
    F.d_sh_uw   = dup(rand_bf16(r, size_t(Is) * H, 0.15f));
    F.d_sh_dw   = dup(rand_bf16(r, size_t(H) * Is, 0.15f));
    F.d_sh_ginp = dup(rand_bf16(r, H, 0.20f));
    return F;
}

struct MoeWs {
    DeviceBuffer d_a8, d_amax, d_suma;
    DeviceBuffer d_cnt, d_off, d_pos, d_src, d_asort, d_amaxs, d_sumas, d_wtss, d_tile, d_splitk;
    DeviceBuffer d_mid_bf16, d_mid_a8, d_mid_amax, d_mid_suma, d_ypair;
    DeviceBuffer d_rt_f32, d_sh_ws, d_out;
};

inline MoeWs alloc_moe_ws(uint32_t T, uint32_t E, uint32_t K, uint32_t H, uint32_t I, uint32_t Is, bool out_is_f32) {
    MoeWs w;
    const uint32_t P = T * K;
    w.d_a8       = dalloc(size_t(T) * H);
    w.d_amax     = dalloc(size_t(T) * 4u);
    w.d_suma     = dalloc(size_t(T) * 4u);
    w.d_cnt      = dalloc(size_t(E) * 4u);
    w.d_off      = dalloc(size_t(E + 1u) * 4u);
    w.d_pos      = dalloc(size_t(P) * 4u);
    w.d_src      = dalloc(size_t(P) * 4u);
    w.d_asort    = dalloc(size_t(P) * H);
    w.d_amaxs    = dalloc(size_t(P) * 4u);
    w.d_sumas    = dalloc(size_t(P) * 4u);
    w.d_wtss     = dalloc(size_t(P) * 4u);
    w.d_tile     = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
    w.d_splitk   = dalloc(std::max<uint64_t>(16ULL << 20, fk::fitq_moe_tile_ws_bytes(P, E)));
    w.d_mid_bf16 = dalloc(size_t(P) * I * 2u);
    w.d_mid_a8   = dalloc(size_t(P) * I);
    w.d_mid_amax = dalloc(size_t(P) * 4u);
    w.d_mid_suma = dalloc(size_t(P) * 4u);
    w.d_ypair    = dalloc(size_t(P) * H * 2u);
    w.d_rt_f32   = dalloc(size_t(T) * H * 4u);
    w.d_sh_ws    = dalloc(moe_shared_workspace_bytes(T, Is, H));
    w.d_out      = dalloc(size_t(T) * H * (out_is_f32 ? 4u : 2u));
    return w;
}

inline fk::FitqBf16SharedArgs make_sh_args(const MoeFixture& F, const DeviceView& x, MoeWs& w, uint32_t T,
                                           bool out_is_f32, bool enable) {
    fk::FitqBf16SharedArgs a{};
    a.x_bf16        = x.dev_ptr;
    a.gate_w        = F.d_sh_gw.dev_ptr();
    a.up_w          = F.d_sh_uw.dev_ptr();
    a.down_w        = F.d_sh_dw.dev_ptr();
    a.gate_inp      = F.d_sh_ginp.dev_ptr();
    a.mid_bf16      = w.d_sh_ws.dev_ptr();
    a.sg_f32        = static_cast<uint8_t*>(w.d_sh_ws.dev_ptr()) + q4_align256(uint64_t(T) * F.Is * 2u);
    a.sh_out        = w.d_out.dev_ptr();
    a.Is            = F.Is;
    a.sh_out_is_f32 = out_is_f32;
    a.enable        = enable;
    return a;
}

inline MoeSharedExpert make_legacy_shared(const MoeFixture& F) {
    MoeSharedExpert sh{};
    sh.gate_w   = F.d_sh_gw.view();
    sh.up_w     = F.d_sh_uw.view();
    sh.down_w   = F.d_sh_dw.view();
    sh.gate_inp = F.d_sh_ginp.view();
    sh.hidden   = F.H;
    sh.inter    = F.Is;
    return sh;
}

// Runs FITQ routed + BF16 shared expert either via SIMT (`use_simt`) or BM=16 WMMA tiled (`!use_simt`), with either
// fused P24 co-dispatch (`fused`) or legacy separate `launch_moe_shared_combine(..., rows_exact=true)`.
// `max_rows_override` (0 => use `T`) lets callers test conservative `max_rows_per_expert > 16` fallback safety.
// `alias_rt_out` tests TP=2 in-place `sh_out == rt` aliasing (valid when `out_is_f32 == true`).
inline void run_moe_shared_pipeline(const MoeFixture& F, const DeviceView& d_x, const DeviceView& d_ids,
                                    const DeviceView& d_wts, MoeWs& w, uint32_t T, uint32_t K, bool use_simt,
                                    bool out_is_f32, bool fused, bool simt_no_splitk = false,
                                    uint32_t max_rows_override = 0u, bool alias_rt_out = false,
                                    bool direct_tiled_shared = false) {
    void* st = gpu.st->native_handle();
    const uint32_t P = T * K;
    const uint32_t max_rows = (max_rows_override > 0u) ? max_rows_override : T;
    fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr, F.d_sin13.dev_ptr(), w.d_a8.dev_ptr(), w.d_amax.dev_ptr(),
                                    w.d_suma.dev_ptr(), T, F.H, 128u);

    fk::FitqMoeParams mp13{};
    mp13.num_rows = T; mp13.num_experts = F.E; mp13.topk = K; mp13.hidden_size = F.H; mp13.inter_size = F.I;
    mp13.rot_in = 128u; mp13.rot_out = 128u; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp13.code_mask = F.mask13;
    fk::FitqMoeParams mp2 = mp13;
    mp2.rot_in = 256u; mp2.rot_out = 128u; mp2.code_mask = F.mask2;

    const auto* d13 = static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr());
    const auto* d2  = static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr());
    fk::FitqBf16SharedArgs sh_args = make_sh_args(F, d_x, w, T, out_is_f32, fused);
    if (alias_rt_out && out_is_f32) sh_args.sh_out = w.d_rt_f32.dev_ptr();
    const bool sh_active = fk::fitq_bf16_shared_fuse_eligible(&sh_args, T, F.H);
    const fk::FitqBf16SharedArgs* sh_ptr = sh_active ? &sh_args : nullptr;

    if (use_simt) {
        fk::launch_fitq_moe_w13_het_a8_simt(
            st, w.d_a8.dev_ptr(), w.d_amax.dev_ptr(), w.d_suma.dev_ptr(), d_ids.dev_ptr, d_wts.dev_ptr,
            F.d_s13.dev_ptr(), d13, F.mask13, F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u,
            w.d_mid_bf16.dev_ptr(), w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(), w.d_mid_suma.dev_ptr(), mp13,
            simt_no_splitk ? nullptr : w.d_splitk.dev_ptr(), sh_ptr);
        fk::launch_fitq_moe_w2_het_a8_simt_combine(
            st, w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(), w.d_mid_suma.dev_ptr(), d_ids.dev_ptr,
            F.d_s2.dev_ptr(), d2, F.mask2, F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(), w.d_splitk.dev_ptr(),
            w.d_rt_f32.dev_ptr(), mp2, /*out_is_f32=*/true, sh_ptr);
    } else {
        fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr, w.d_cnt.dev_ptr(), w.d_off.dev_ptr(), w.d_pos.dev_ptr(),
                                       w.d_src.dev_ptr(), T, F.E, K);
        mp2.reuse_tiles = true;
        if (direct_tiled_shared) {
            fk::launch_fitq_moe_gather_a8(st, w.d_a8.dev_ptr(), w.d_amax.dev_ptr(), w.d_suma.dev_ptr(), d_wts.dev_ptr,
                                          w.d_src.dev_ptr(), w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(),
                                          w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), P, K, F.H);
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled_shared(
                st, w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), w.d_off.dev_ptr(),
                F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u,
                w.d_tile.dev_ptr(), w.d_mid_bf16.dev_ptr(), w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(),
                w.d_mid_suma.dev_ptr(), P, max_rows, mp13, sh_ptr);
        } else {
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                st, w.d_a8.dev_ptr(), w.d_amax.dev_ptr(), w.d_suma.dev_ptr(), d_wts.dev_ptr, w.d_src.dev_ptr(),
                w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), w.d_off.dev_ptr(),
                F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u,
                w.d_tile.dev_ptr(), w.d_mid_bf16.dev_ptr(), w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(),
                w.d_mid_suma.dev_ptr(), P, max_rows, mp13, nullptr, sh_ptr);
        }
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(
            st, w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(), w.d_mid_suma.dev_ptr(), w.d_off.dev_ptr(),
            F.d_s2.dev_ptr(), d2, F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(), w.d_tile.dev_ptr(), w.d_ypair.dev_ptr(),
            P, max_rows, mp2);
        fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_ypair.dev_ptr(), w.d_pos.dev_ptr(), w.d_rt_f32.dev_ptr(),
                                                 T, K, F.H, /*out_is_f32=*/true, sh_ptr);
    }
    if (!sh_active) {
        const MoeSharedExpert leg = make_legacy_shared(F);
        const DeviceView dst_v = (alias_rt_out && out_is_f32) ? w.d_rt_f32.view() : w.d_out.view();
        CHECK_OK(launch_moe_shared_combine(*gpu.st, d_x, leg, w.d_rt_f32.view(), dst_v,
                                           out_is_f32 ? Q4DType::F32 : Q4DType::BF16, w.d_sh_ws.view(), T,
                                           /*rows_exact=*/true));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// [p24w4-1] Lever 4A (`MAGNETO_FITQ_SHARED_FUSE_P24`): 0-bit-diff + T=1 == T=2..16 + counters + HipGraph.
// ------------------------------------------------------------------------------------------------------------------
inline void shared_fuse_case(uint32_t I, uint32_t Is, bool mixed_all7) {
    constexpr uint32_t E = 16u, K = 8u, H = 2048u, Tmax = 16u;
    Rng r(0x24A40000ULL + uint64_t(I) * 1024u + uint64_t(Is) * 4u + (mixed_all7 ? 1u : 0u));
    const MoeFixture F = make_moe_fixture(r, E, H, I, Is, mixed_all7);

    // Master batch of Tmax tokens so we can check BOTH fused==legacy AND T=1 (SIMT) == T=2..16 (WMMA) per token!
    const std::vector<uint16_t> h_x   = rand_bf16(r, size_t(Tmax) * H, 0.35f);
    const std::vector<int32_t>  h_ids = rand_routing(r, Tmax, E, K);
    std::vector<float>          h_wts(size_t(Tmax) * K);
    for (auto& wt : h_wts) wt = 0.05f + 0.15f * static_cast<float>(r.uni());

    // Precompute T=1 SIMT fused reference outputs per token (for both F32 and BF16) to assert T=1 == T=2..16!
    std::vector<uint8_t> t1_simt_f32(size_t(Tmax) * H * 4u);
    std::vector<uint8_t> t1_simt_bf16(size_t(Tmax) * H * 2u);
    {
        fk::fitq_set_shared_fuse_p24_override_for_test(1);
        for (const bool out_f32 : {true, false}) {
            const size_t row_bytes = size_t(H) * (out_f32 ? 4u : 2u);
            MoeWs w1 = alloc_moe_ws(1u, E, K, H, I, Is, out_f32);
            for (uint32_t t = 0u; t < Tmax; ++t) {
                std::vector<uint16_t> xt(h_x.begin() + ptrdiff_t(size_t(t) * H),
                                         h_x.begin() + ptrdiff_t(size_t(t + 1u) * H));
                std::vector<int32_t>  it(h_ids.begin() + ptrdiff_t(size_t(t) * K),
                                         h_ids.begin() + ptrdiff_t(size_t(t + 1u) * K));
                std::vector<float>    wt(h_wts.begin() + ptrdiff_t(size_t(t) * K),
                                         h_wts.begin() + ptrdiff_t(size_t(t + 1u) * K));
                auto d_xt = dup(xt), d_it = dup(it), d_wt = dup(wt);
                run_moe_shared_pipeline(F, d_xt.view(), d_it.view(), d_wt.view(), w1, 1u, K, /*use_simt=*/true,
                                        out_f32, /*fused=*/true);
                sync();
                const auto row = dl<uint8_t>(w1.d_out.view(), row_bytes);
                auto& dst = out_f32 ? t1_simt_f32 : t1_simt_bf16;
                std::memcpy(dst.data() + size_t(t) * row_bytes, row.data(), row_bytes);
            }
        }
    }

    for (const uint32_t T : {1u, 2u, 4u, 8u, 16u}) {
        std::vector<uint16_t> h_xt(h_x.begin(), h_x.begin() + ptrdiff_t(size_t(T) * H));
        std::vector<int32_t>  h_it(h_ids.begin(), h_ids.begin() + ptrdiff_t(size_t(T) * K));
        std::vector<float>    h_wt(h_wts.begin(), h_wts.begin() + ptrdiff_t(size_t(T) * K));
        auto d_x = dup(h_xt), d_ids = dup(h_it), d_wts = dup(h_wt);

        for (const bool out_f32 : {true, false}) {
            const size_t out_bytes = size_t(T) * H * (out_f32 ? 4u : 2u);
            const size_t mid_bytes = size_t(T) * Is * 2u;
            const size_t sg_off    = q4_align256(mid_bytes);

            // Legacy reference (MAGNETO_FITQ_SHARED_FUSE_P24 = 0)
            fk::fitq_reset_p24_counters_for_test();
            fk::fitq_set_shared_fuse_p24_override_for_test(0);
            MoeWs w_ref = alloc_moe_ws(T, E, K, H, I, Is, out_f32);
            const bool ref_simt = (T == 1u);
            run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_ref, T, K, ref_simt, out_f32,
                                    /*fused=*/true);
            sync();
            CHECK(fk::fitq_shared_fuse_p24_w13_launches() == 0u);
            CHECK(fk::fitq_shared_fuse_p24_down_launches() == 0u);
            const auto ref_out = dl<uint8_t>(w_ref.d_out.view(), out_bytes);
            const auto ref_mid = dl<uint16_t>(w_ref.d_sh_ws.view().slice(0, mid_bytes), size_t(T) * Is);
            const auto ref_sg  = dl<float>(w_ref.d_sh_ws.view().slice(sg_off, size_t(T) * 4u), T);

            // Test WMMA BM=16 tiled fused path for ALL T in {1, 2, 4, 8, 16}
            {
                fk::fitq_reset_p24_counters_for_test();
                fk::fitq_set_shared_fuse_p24_override_for_test(1);
                fk::fitq_set_t46_dec_p17_override_for_test(0);
                MoeWs w_wmma = alloc_moe_ws(T, E, K, H, I, Is, out_f32);
                run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_wmma, T, K, /*use_simt=*/false,
                                        out_f32, /*fused=*/true);
                sync();
                CHECK(fk::fitq_shared_fuse_p24_w13_launches() == 1u);
                CHECK(fk::fitq_shared_fuse_p24_down_launches() == 1u);
                const std::string tag = "p24w4 sh_fuse wmma I=" + std::to_string(I) + " Is=" + std::to_string(Is) +
                                        " T=" + std::to_string(T) + (out_f32 ? " f32" : " bf16");
                check_bits((tag + " mid").c_str(),
                           dl<uint16_t>(w_wmma.d_sh_ws.view().slice(0, mid_bytes), size_t(T) * Is).data(),
                           ref_mid.data(), mid_bytes);
                check_bits((tag + " sg").c_str(),
                           dl<float>(w_wmma.d_sh_ws.view().slice(sg_off, size_t(T) * 4u), T).data(),
                           ref_sg.data(), size_t(T) * 4u);
                const auto got_out = dl<uint8_t>(w_wmma.d_out.view(), out_bytes);
                check_bits((tag + " out vs legacy").c_str(), got_out.data(), ref_out.data(), out_bytes);
                const auto& t1_ref = out_f32 ? t1_simt_f32 : t1_simt_bf16;
                check_bits((tag + " out vs T=1 SIMT").c_str(), got_out.data(), t1_ref.data(), out_bytes);
            }

            // Test SIMT fused path for T in {1, 2, 4} (Split-K AND `simt_all` fallback at T <= 2)
            if (T <= 4u) {
                for (const bool no_sk : {false, true}) {
                    if (no_sk && T > 2u) continue;
                    fk::fitq_reset_p24_counters_for_test();
                    fk::fitq_set_shared_fuse_p24_override_for_test(1);
                    MoeWs w_simt = alloc_moe_ws(T, E, K, H, I, Is, out_f32);
                    run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_simt, T, K, /*use_simt=*/true,
                                            out_f32, /*fused=*/true, no_sk);
                    sync();
                    CHECK(fk::fitq_shared_fuse_p24_w13_launches() == 1u);
                    CHECK(fk::fitq_shared_fuse_p24_down_launches() == 1u);
                    const std::string tag = "p24w4 sh_fuse simt" + std::string(no_sk ? "(all)" : "(sk)") +
                                            " I=" + std::to_string(I) + " Is=" + std::to_string(Is) +
                                            " T=" + std::to_string(T) + (out_f32 ? " f32" : " bf16");
                    check_bits((tag + " mid").c_str(),
                               dl<uint16_t>(w_simt.d_sh_ws.view().slice(0, mid_bytes), size_t(T) * Is).data(),
                               ref_mid.data(), mid_bytes);
                    check_bits((tag + " sg").c_str(),
                               dl<float>(w_simt.d_sh_ws.view().slice(sg_off, size_t(T) * 4u), T).data(),
                               ref_sg.data(), size_t(T) * 4u);
                    const auto got_out = dl<uint8_t>(w_simt.d_out.view(), out_bytes);
                    check_bits((tag + " out vs legacy").c_str(), got_out.data(), ref_out.data(), out_bytes);
                    const auto& t1_ref = out_f32 ? t1_simt_f32 : t1_simt_bf16;
                    check_bits((tag + " out vs T=1 SIMT").c_str(), got_out.data(), t1_ref.data(), out_bytes);
                }
            }
        }
    }
    std::printf("  ok   shared_fuse_p24 H=%u I=%u Is=%u (mixed=%d, T=1/2/4/8/16, F32+BF16, T=1==T=2..16)\n",
                H, I, Is, mixed_all7 ? 1 : 0);
}

// Regression for review Blocker 3 & Note 7:
//   - `p.num_rows = 4, max_rows_per_expert = 32` (`> 16`, BM=32/64 fallback path must still populate `mid_bf16`/`sg_f32`
//     for BOTH `tiled_gather` and `tiled_shared`, 0-bit-diff vs legacy!).
//   - `T = 3, 5` SIMT fused, `t46_dec_p17 = 1` multi-pass BM=16, and `sh_out == rt` in-place TP=2 aliasing.
inline void shared_fuse_edge_cases() {
    constexpr uint32_t E = 16u, K = 8u, H = 2048u, I = 256u, Is = 256u;
    Rng r(0x24C40000ULL);
    const MoeFixture F = make_moe_fixture(r, E, H, I, Is, /*mixed_all7=*/true);

    // (a) Conservative `max_rows_per_expert = 32` (> 16) with `T = 4` (tiled_gather + tiled_shared, F32 + BF16)
    {
        constexpr uint32_t T = 4u, kMaxRows = 32u;
        auto d_x   = dup(rand_bf16(r, size_t(T) * H, 0.35f));
        auto d_ids = dup(rand_routing(r, T, E, K));
        std::vector<float> h_wts(size_t(T) * K);
        for (auto& wt : h_wts) wt = 0.05f + 0.15f * static_cast<float>(r.uni());
        auto d_wts = dup(h_wts);

        for (const bool out_f32 : {true, false}) {
            const size_t out_bytes = size_t(T) * H * (out_f32 ? 4u : 2u);
            fk::fitq_set_shared_fuse_p24_override_for_test(0);
            MoeWs w_ref = alloc_moe_ws(T, E, K, H, I, Is, out_f32);
            run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_ref, T, K, /*use_simt=*/false,
                                    out_f32, /*fused=*/true, false, kMaxRows);
            sync();
            const auto ref_out = dl<uint8_t>(w_ref.d_out.view(), out_bytes);

            for (const bool direct_tiled : {false, true}) {
                fk::fitq_reset_p24_counters_for_test();
                fk::fitq_set_shared_fuse_p24_override_for_test(1);
                MoeWs w_got = alloc_moe_ws(T, E, K, H, I, Is, out_f32);
                run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_got, T, K, /*use_simt=*/false,
                                        out_f32, /*fused=*/true, false, kMaxRows, /*alias_rt_out=*/false, direct_tiled);
                sync();
                CHECK(fk::fitq_shared_fuse_p24_w13_launches() == 1u);
                CHECK(fk::fitq_shared_fuse_p24_down_launches() == 1u);
                const std::string tag = std::string("p24w4 sh_fuse max_rows=32 ") +
                                        (direct_tiled ? "tiled_shared" : "tiled_gather") +
                                        (out_f32 ? " f32" : " bf16");
                check_bits(tag.c_str(), dl<uint8_t>(w_got.d_out.view(), out_bytes).data(), ref_out.data(), out_bytes);
            }
        }
    }

    // (b) `T = 3, 5` SIMT + `sh_out == rt` in-place TP=2 aliasing + `t46_dec_p17 = 1` multi-pass BM=16
    for (const uint32_t T : {3u, 5u}) {
        auto d_x   = dup(rand_bf16(r, size_t(T) * H, 0.35f));
        auto d_ids = dup(rand_routing(r, T, E, K));
        std::vector<float> h_wts(size_t(T) * K);
        for (auto& wt : h_wts) wt = 0.05f + 0.15f * static_cast<float>(r.uni());
        auto d_wts = dup(h_wts);
        const size_t out_bytes = size_t(T) * H * 4u;

        fk::fitq_set_shared_fuse_p24_override_for_test(0);
        MoeWs w_ref = alloc_moe_ws(T, E, K, H, I, Is, /*out_is_f32=*/true);
        run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_ref, T, K, /*use_simt=*/true,
                                /*out_is_f32=*/true, /*fused=*/true, false, 0u, /*alias_rt_out=*/true);
        sync();
        const auto ref_out = dl<uint8_t>(w_ref.d_rt_f32.view(), out_bytes);

        // SIMT fused with in-place `sh_out == rt`
        fk::fitq_reset_p24_counters_for_test();
        fk::fitq_set_shared_fuse_p24_override_for_test(1);
        MoeWs w_simt = alloc_moe_ws(T, E, K, H, I, Is, /*out_is_f32=*/true);
        run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_simt, T, K, /*use_simt=*/true,
                                /*out_is_f32=*/true, /*fused=*/true, false, 0u, /*alias_rt_out=*/true);
        sync();
        CHECK(fk::fitq_shared_fuse_p24_w13_launches() == 1u);
        CHECK(fk::fitq_shared_fuse_p24_down_launches() == 1u);
        check_bits(("p24w4 sh_fuse simt in-place T=" + std::to_string(T)).c_str(),
                   dl<uint8_t>(w_simt.d_rt_f32.view(), out_bytes).data(), ref_out.data(), out_bytes);

        // WMMA BM=16 with `t46_dec_p17 = 1` (multi-pass) + in-place `sh_out == rt`
        fk::fitq_reset_p24_counters_for_test();
        fk::fitq_set_shared_fuse_p24_override_for_test(1);
        fk::fitq_set_t46_dec_p17_override_for_test(1);
        MoeWs w_t46 = alloc_moe_ws(T, E, K, H, I, Is, /*out_is_f32=*/true);
        run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), w_t46, T, K, /*use_simt=*/false,
                                /*out_is_f32=*/true, /*fused=*/true, false, 0u, /*alias_rt_out=*/true);
        sync();
        fk::fitq_set_t46_dec_p17_override_for_test(-1);
        CHECK(fk::fitq_shared_fuse_p24_w13_launches() == 1u);
        CHECK(fk::fitq_shared_fuse_p24_down_launches() == 1u);
        check_bits(("p24w4 sh_fuse bm16 t46_dec in-place T=" + std::to_string(T)).c_str(),
                   dl<uint8_t>(w_t46.d_rt_f32.view(), out_bytes).data(), ref_out.data(), out_bytes);
    }
    std::printf("  ok   shared_fuse_p24 edge cases (T=4 max_rows=32 fallback, T=3/5 SIMT, t46 multi-pass, sh_out==rt)\n");
}

inline void shared_fuse_graph_case(uint32_t T, bool use_simt, bool out_is_f32) {
    constexpr uint32_t E = 16u, K = 8u, H = 2048u, I = 256u, Is = 256u;
    Rng r(0x24E40000ULL + uint64_t(T) * 16u + (use_simt ? 2u : 0u) + (out_is_f32 ? 1u : 0u));
    const MoeFixture F = make_moe_fixture(r, E, H, I, Is, /*mixed_all7=*/false);
    auto d_x   = dup(rand_bf16(r, size_t(T) * H, 0.35f));
    auto d_ids = dup(rand_routing(r, T, E, K));
    std::vector<float> h_wts(size_t(T) * K);
    for (auto& wt : h_wts) wt = 0.05f + 0.15f * static_cast<float>(r.uni());
    auto d_wts = dup(h_wts);

    MoeWs wg = alloc_moe_ws(T, E, K, H, I, Is, out_is_f32);
    MoeWs we = alloc_moe_ws(T, E, K, H, I, Is, out_is_f32);
    fk::fitq_set_shared_fuse_p24_override_for_test(1);
    fk::fitq_set_t46_dec_p17_override_for_test(0);
    sync();

    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), wg, T, K, use_simt, out_is_f32, /*fused=*/true);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;

    const size_t out_bytes = size_t(T) * H * (out_is_f32 ? 4u : 2u);
    for (int rep = 0; rep < 2; ++rep) {
        const auto nx   = rand_bf16(r, size_t(T) * H, 0.35f);
        const auto nids = rand_routing(r, T, E, K);
        upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
        upload_bytes(d_ids.view(), nids.data(), nids.size() * 4u);
        CHECK_OK(gpu.st->launch_graph(*exec));
        run_moe_shared_pipeline(F, d_x.view(), d_ids.view(), d_wts.view(), we, T, K, use_simt, out_is_f32,
                                /*fused=*/true);
        sync();
        const std::string tag = "p24w4 graph sh_fuse T=" + std::to_string(T) + (use_simt ? " simt" : " wmma") +
                                (out_is_f32 ? " f32" : " bf16") + " rep=" + std::to_string(rep);
        check_bits(tag.c_str(), dl<uint8_t>(wg.d_out.view(), out_bytes).data(),
                   dl<uint8_t>(we.d_out.view(), out_bytes).data(), out_bytes);
    }
    std::printf("  ok   graph shared_fuse_p24 T=%u (%s, %s, 2 replays == eager)\n",
                T, use_simt ? "simt" : "wmma", out_is_f32 ? "f32" : "bf16");
}

// ------------------------------------------------------------------------------------------------------------------
// [p24w4-2] Lever 4B (`MAGNETO_FITQ_PF_1X8_P24`): 0-bit-diff dense 1x8 WMMA (Plain8 + Packed, rot_out, split_n).
// ------------------------------------------------------------------------------------------------------------------
inline void pf_1x8_case(bool is_plain8, FitqCodeType code, uint32_t M, uint32_t N, uint32_t K, uint32_t rot_out,
                        uint32_t split_n, bool out_is_f32) {
    Rng r(0x24B40000ULL + (is_plain8 ? 0x1000000ULL : 0ULL) + uint64_t(static_cast<uint32_t>(code)) * 131072u +
          uint64_t(M) * 32u + uint64_t(rot_out) + uint64_t(split_n));
    void* st = gpu.st->native_handle();

    std::vector<float>   amax(M);
    std::vector<int32_t> suma(M);
    for (uint32_t m = 0u; m < M; ++m) {
        amax[m] = 0.5f + 1.5f * static_cast<float>(r.uni());
        suma[m] = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
    }
    auto d_a = dup(rand_i8(r, size_t(M) * K)), d_amax = dup(amax), d_suma = dup(suma);

    DeviceBuffer d_w;
    if (is_plain8) {
        std::vector<uint8_t> w8(size_t(N) * K);
        for (auto& b : w8) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
        d_w = dup(w8);
    } else {
        const size_t nw = size_t(N / 16u) * (K / 16u) * fitq_code_spec(code)->W;
        std::vector<uint32_t> wp(nw);
        for (auto& u : wp) u = rand_u32(r);
        d_w = dup(wp);
    }
    std::vector<uint16_t> sr(N);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& u : os) u = rand_u32(r);
    auto d_sr = dup(sr), d_os = dup(os);

    const bool use_split = (!out_is_f32 && split_n > 0u && split_n < N);
    const size_t eb      = out_is_f32 ? 4u : 2u;
    const size_t b0      = size_t(M) * (use_split ? split_n : N) * eb;
    const size_t b1      = use_split ? (size_t(M) * (N - split_n) * 2u) : 256u;

    auto d_y0_ref = dalloc(b0), d_y1_ref = dalloc(b1);
    auto d_y0_got = dalloc(b0), d_y1_got = dalloc(b1);

    fk::FitqDenseParams dp{};
    dp.M          = M;
    dp.N          = N;
    dp.K          = K;
    dp.rot_in     = 1u;
    dp.rot_out    = rot_out;
    dp.unit       = is_plain8 ? 1.0f : kUnits[static_cast<uint32_t>(code)];
    dp.kind       = is_plain8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
    dp.code       = code;
    dp.out_is_f32 = out_is_f32;
    dp.split_n    = use_split ? split_n : 0u;

    const void* os_ptr = (rot_out > 1u) ? d_os.dev_ptr() : nullptr;

    // Reference: MAGNETO_FITQ_PF_1X8_P24 = 0 (P23 k_fitq_dense_a8_wmma_1x8)
    fk::fitq_reset_p24_counters_for_test();
    fk::fitq_set_pf_1x8_p24_override_for_test(0);
    dp.y_out2 = use_split ? d_y1_ref.dev_ptr() : nullptr;
    fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                  d_sr.dev_ptr(), os_ptr, d_y0_ref.dev_ptr(), dp);
    CHECK(fk::fitq_pf_1x8_p24_launches() == 0u);

    // Candidate: MAGNETO_FITQ_PF_1X8_P24 = 1 (P24 k_fitq_dense_a8_wmma_1x8_p24 for M > 64)
    fk::fitq_reset_p24_counters_for_test();
    fk::fitq_set_pf_1x8_p24_override_for_test(1);
    dp.y_out2 = use_split ? d_y1_got.dev_ptr() : nullptr;
    fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                  d_sr.dev_ptr(), os_ptr, d_y0_got.dev_ptr(), dp);
    const uint64_t expected_launches = (M > 64u) ? 1u : 0u;
    CHECK(fk::fitq_pf_1x8_p24_launches() == expected_launches);
    sync();

    const std::string tag = std::string("p24w4 pf_1x8 ") + (is_plain8 ? "plain8" : ("packed" + std::to_string(uint32_t(code)))) +
                            " M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                            " rot=" + std::to_string(rot_out) + " split=" + std::to_string(split_n) +
                            (out_is_f32 ? " f32" : " bf16");
    check_bits((tag + " y0").c_str(), dl<uint8_t>(d_y0_got.view(), b0).data(), dl<uint8_t>(d_y0_ref.view(), b0).data(), b0);
    if (use_split) {
        check_bits((tag + " y1").c_str(), dl<uint8_t>(d_y1_got.view(), b1).data(), dl<uint8_t>(d_y1_ref.view(), b1).data(), b1);
    }
}

} // namespace p24w4

[[maybe_unused]] void run_p24_w4_fitq_tests() {
    std::printf("[p24w4] FITQ P24 W4: SHARED_FUSE_P24 (SIMT+WMMA co-dispatch & combine) + PF_1X8_P24 (swizzle+2x prefetch)\n");
    const p24w4::OverrideGuard guard;

    // Lever 4A: BF16 shared-expert co-dispatch & fused combine (H=2048, Is=256/512, T=1,2,4,8,16, F32+BF16, T=1==T=2..16)
    p24w4::shared_fuse_case(/*I=*/256u, /*Is=*/256u, /*mixed_all7=*/false);
    p24w4::shared_fuse_case(/*I=*/512u, /*Is=*/512u, /*mixed_all7=*/false);
    p24w4::shared_fuse_case(/*I=*/256u, /*Is=*/256u, /*mixed_all7=*/true);
    p24w4::shared_fuse_edge_cases();
    p24w4::shared_fuse_graph_case(/*T=*/1u, /*use_simt=*/true,  /*out_is_f32=*/true);
    p24w4::shared_fuse_graph_case(/*T=*/1u, /*use_simt=*/true,  /*out_is_f32=*/false);
    p24w4::shared_fuse_graph_case(/*T=*/8u, /*use_simt=*/false, /*out_is_f32=*/true);
    p24w4::shared_fuse_graph_case(/*T=*/8u, /*use_simt=*/false, /*out_is_f32=*/false);

    // Lever 4B: Dense 1x8 WMMA P24 (M=64..2048, IS_PLAIN8=true/false, rot_out=1/128, split_n=0/2048, F32+BF16, partial K)
    for (const uint32_t M : {64u, 65u, 128u, 256u, 512u, 1024u, 2048u}) {
        p24w4::pf_1x8_case(/*is_plain8=*/true,  FitqCodeType::T3, M, 2048u, 512u, 128u, 0u, false);
        p24w4::pf_1x8_case(/*is_plain8=*/false, FitqCodeType::T4, M, 2048u, 512u, 128u, 0u, false);
    }
    // rot_out = 1, F32 output, split_n = 2048, partial K chunks (K = 176 = 2 full + 3 tiles), and multiple packed codes
    p24w4::pf_1x8_case(/*is_plain8=*/true,  FitqCodeType::T3, 1024u, 2048u, 512u, 1u,   0u,    true);
    p24w4::pf_1x8_case(/*is_plain8=*/false, FitqCodeType::T6, 1024u, 2048u, 512u, 1u,   0u,    true);
    p24w4::pf_1x8_case(/*is_plain8=*/true,  FitqCodeType::T3, 512u,  3072u, 512u, 128u, 2048u, false);
    p24w4::pf_1x8_case(/*is_plain8=*/false, FitqCodeType::T5, 512u,  3072u, 512u, 128u, 2048u, false);
    p24w4::pf_1x8_case(/*is_plain8=*/true,  FitqCodeType::T3, 256u,  3072u, 176u,  1u,   2048u, false);
    p24w4::pf_1x8_case(/*is_plain8=*/false, FitqCodeType::T2, 256u,  3072u, 176u,  128u, 2048u, false);
    // Unaligned N / non-64-multiple K tails (Note 7)
    p24w4::pf_1x8_case(/*is_plain8=*/true,  FitqCodeType::T3, 256u,  2000u, 2064u, 1u,   0u,    false);
    p24w4::pf_1x8_case(/*is_plain8=*/false, FitqCodeType::T4, 256u,  2016u, 2064u, 1u,   0u,    false);
    std::printf("  ok   pf_1x8_p24 (M=64..2048, Plain8+Packed T2/T4/T5/T6, rot_out=1/128, split_n=0/2048, F32+BF16, tails)\n");
}

[[maybe_unused]] void test_p24_w4_fitq() {
    run_p24_w4_fitq_tests();
}
