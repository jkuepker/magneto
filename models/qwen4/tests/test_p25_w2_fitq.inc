// models/qwen4/tests/test_p25_w2_fitq.inc — [p25w2] FITQ P25 W2 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU and #includes nothing: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`
// (after `test_p24_w4_fitq.inc`, before `main`). Reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`, `sync`,
// `upload_bytes`, `Rng`, `rand_u32`, `f2b`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`,
// `fitq_code_spec`, `q4_align256`, `moe_shared_workspace_bytes`) and headers (`fitq_launchers.hpp`,
// `fitq_head_screen.hpp`, `fitq_wmma_tiles.hpp`). Every helper lives in `namespace p25w2`.
//
// Integration in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p25_w2_fitq.inc"        (after `#include "test_p24_w4_fitq.inc"`)
//     run_p25_w2_fitq_tests();               (in `main`, after `run_p24_w4_fitq_tests();`)
//
// Coverage (ALL 0-bit-diff vs knob=0, RAII-restoring every override to -1 on exit):
//   [p25w2-1] `MAGNETO_FITQ_BM16_GATHER_P25`:
//             - `T in {1, 2, 8, 15, 16}`, `H = 2048`, `I in {128, 256, 512}`, `t4+t6` & all-7, `split_simt in {0, 1}`,
//               `shared_fuse in {false, true}`, `w13_quant_p25 in {0, 1}`, HipGraph invariance (`T = 8`).
//   [p25w2-2] `MAGNETO_FITQ_BM16_W13_QUANT_P25`:
//             - `I = 256, w2_rot_in = 256`, `T in {1, 2, 4, 8, 15, 16}`, `t4+t6` & all-7, `rot_out in {1, 128}`,
//               `split_simt in {0, 1}`, `shared_fuse in {false, true}` (`Is = 512`), `gather_p25 in {0, 1}`,
//               `mid_bf16_tmp == nullptr` check, Strip 0+1 (`rows > 8`), HipGraph invariance (`T = 16`).
//   [p25w2-3] `MAGNETO_FITQ_DENSE_BM16_P25`:
//             - Dense Split-K (`N in {2048, 3456, 4096, 4288, 6144}`, `K in {2048, 3072}`, `M in {1, 2, 8, 15, 16}`,
//               `Plain8` & `Packed` T4/T6, `f32`/`bf16`, `rot_out in {1, 128}`, `split_n`, HipGraph 4x replay).
//             - MoE `w2` BN=256 + `k_fitq_moe_scatter_combine_shared_bf16_p25` (`T in {1, 2, 8, 15, 16}`, `H = 2048`,
//               `I = 256`, `Is in {256, 512}`, `t4+t6` & all-7, `rot_out in {1, 128}`, `out_is_f32 in {false, true}`,
//               `split_simt in {0, 1}`, `topk in {4, 8}`, `T=1 == T=8 == T=16` `rows_exact`, HipGraph `T=16`).
//   [p25w2-4] `MAGNETO_FITQ_HS_DEDUP_P25`:
//             - Plain8 HeadScreen WMMA Top-16 & Argmax Pipeline (`M in {4, 8, 15, 16}`, `V = 6144` & `V = 16512`,
//               `K = 2048`), plus cross-token deduplicated fallback (`M in {2, 8, 15, 16}` with planted tie cluster +
//               subset-only fallback forcing partial `r_mask`, both `kMaxNR = 8` and `kMaxNR = 16`), counters, HipGraph.

} // namespace

namespace magneto::kernels {
bool fitq_bm16_gather_p25_enabled() noexcept;
bool fitq_bm16_w13_quant_p25_enabled() noexcept;
bool fitq_dense_bm16_p25_enabled() noexcept;
bool fitq_hs_dedup_p25_enabled() noexcept;

void fitq_set_bm16_gather_p25_override_for_test(int mode);
void fitq_set_bm16_w13_quant_p25_override_for_test(int mode);
void fitq_set_dense_bm16_p25_override_for_test(int mode);
void fitq_set_hs_dedup_p25_override_for_test(int mode);

uint64_t fitq_bm16_gather_p25_launches() noexcept;
uint64_t fitq_bm16_w13_quant_p25_launches() noexcept;
uint64_t fitq_dense_bm16_p25_sk_launches() noexcept;
uint64_t fitq_dense_bm16_p25_w2_launches() noexcept;
uint64_t fitq_dense_bm16_p25_down_launches() noexcept;
uint64_t fitq_hs_dedup_p25_screen_launches() noexcept;
uint64_t fitq_hs_dedup_p25_fb_launches() noexcept;

void fitq_reset_p25_counters_for_test() noexcept;
void fitq_reset_hs_p25_counters_for_test() noexcept;
} // namespace magneto::kernels

namespace {

namespace p25w2 {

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
        fk::fitq_set_bm16_gather_p25_override_for_test(-1);
        fk::fitq_set_bm16_w13_quant_p25_override_for_test(-1);
        fk::fitq_set_dense_bm16_p25_override_for_test(-1);
        fk::fitq_set_hs_dedup_p25_override_for_test(-1);
        fk::fitq_set_bm16_split_simt_override_for_test(-1);
        fk::fitq_set_shared_fuse_p24_override_for_test(-1);
        fk::fitq_set_t46_dec_p17_override_for_test(-1);
        fk::fitq_set_dec_p23_override_for_test(-1);
        fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(-1);
        fk::fitq_set_hs_opt_p23_override_for_test(-1);
        fk::fitq_reset_p25_counters_for_test();
        fk::fitq_reset_hs_p25_counters_for_test();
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
    DeviceBuffer d_cnt, d_off, d_pos, d_src, d_asort, d_amaxs, d_sumas, d_wtss, d_tile;
    DeviceBuffer d_mid_bf16, d_mid_a8, d_mid_amax, d_mid_suma, d_ypair;
    DeviceBuffer d_sh_ws, d_out;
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
    w.d_mid_bf16 = dalloc(size_t(P) * I * 2u);
    w.d_mid_a8   = dalloc(size_t(P) * I);
    w.d_mid_amax = dalloc(size_t(P) * 4u);
    w.d_mid_suma = dalloc(size_t(P) * 4u);
    w.d_ypair    = dalloc(size_t(P) * H * 2u);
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

// ------------------------------------------------------------------------------------------------------------------
// [p25w2-1] `MAGNETO_FITQ_BM16_GATHER_P25` + [p25w2-2] `MAGNETO_FITQ_BM16_W13_QUANT_P25`
// ------------------------------------------------------------------------------------------------------------------
inline void test_bm16_gather_and_w13_quant() {
    std::printf("[p25w2-1/2] BM=16 direct-gather w13 + fused WHT-256/A8 epilogue (0-bit-diff)\n");
    OverrideGuard guard;
    void* st = gpu.st->native_handle();

    // Part A: `MAGNETO_FITQ_BM16_GATHER_P25` across I in {128, 256, 512}, t4+t6 & all-7, split_simt in {0, 1},
    // shared_fuse in {false, true}, quant_p25 in {0, 1}.
    for (const uint32_t I : {128u, 256u, 512u}) {
        for (const bool mixed_all7 : {false, true}) {
            constexpr uint32_t E = 14u, K = 8u, H = 2048u, Is = 512u, Tmax = 16u;
            Rng r(0x25A10000ULL + uint64_t(I) * 16u + (mixed_all7 ? 1u : 0u));
            const MoeFixture F = make_moe_fixture(r, E, H, I, Is, mixed_all7);
            auto d_x = dup(rand_bf16(r, size_t(Tmax) * H, 0.3f));

            // Make some experts accumulate up to 16 rows (tests WMMA > simt_max_rows) and some 1..2 rows (SIMT).
            std::vector<int32_t> h_ids(size_t(Tmax) * K);
            for (uint32_t t = 0; t < Tmax; ++t) {
                h_ids[size_t(t) * K + 0] = 0; // expert 0 gets all T rows
                for (uint32_t k = 1; k < K; ++k) h_ids[size_t(t) * K + k] = static_cast<int32_t>(1u + ((t + k) % (E - 1u)));
            }
            std::vector<float> h_wts(size_t(Tmax) * K);
            for (auto& v : h_wts) v = 0.05f + 0.2f * static_cast<float>(r.uni());
            auto d_ids = dup(h_ids), d_wts = dup(h_wts);

            for (const uint32_t T : {1u, 2u, 8u, 15u, 16u}) {
                const uint32_t P = T * K;
                const uint32_t w2_rot = (I == 256u) ? 256u : 128u;
                MoeWs w_ref = alloc_moe_ws(T, E, K, H, I, Is, true);
                MoeWs w_got = alloc_moe_ws(T, E, K, H, I, Is, true);

                fk::FitqMoeParams mp{};
                mp.num_rows = T; mp.num_experts = E; mp.topk = K; mp.hidden_size = H; mp.inter_size = I;
                mp.rot_in = 128u; mp.rot_out = (T == 8u) ? 1u : 128u; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
                mp.code_mask = F.mask13;
                const auto* d13 = static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr());

                for (const int split_simt : {0, 1}) {
                    for (const int q256_on : {0, 1}) {
                        if (q256_on == 1 && I != 256u) continue;
                        const bool use_sh = (T == 8u || T == 16u);
                        fk::FitqBf16SharedArgs sh_ref = make_sh_args(F, d_x.view(), w_ref, T, true, use_sh);
                        fk::FitqBf16SharedArgs sh_got = make_sh_args(F, d_x.view(), w_got, T, true, use_sh);
                        const fk::FitqBf16SharedArgs* sp_ref = use_sh ? &sh_ref : nullptr;
                        const fk::FitqBf16SharedArgs* sp_got = use_sh ? &sh_got : nullptr;

                        fk::fitq_set_bm16_split_simt_override_for_test(split_simt);
                        fk::fitq_set_shared_fuse_p24_override_for_test(use_sh ? 1 : 0);
                        fk::fitq_set_bm16_w13_quant_p25_override_for_test(q256_on);

                        // Reference: gather_p25 = 0
                        fk::fitq_reset_p25_counters_for_test();
                        fk::fitq_set_bm16_gather_p25_override_for_test(0);
                        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.d_sin13.dev_ptr(), w_ref.d_a8.dev_ptr(),
                                                        w_ref.d_amax.dev_ptr(), w_ref.d_suma.dev_ptr(), T, H, 128u);
                        fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), w_ref.d_cnt.dev_ptr(), w_ref.d_off.dev_ptr(),
                                                       w_ref.d_pos.dev_ptr(), w_ref.d_src.dev_ptr(), T, E, K);
                        fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                            st, w_ref.d_a8.dev_ptr(), w_ref.d_amax.dev_ptr(), w_ref.d_suma.dev_ptr(), d_wts.dev_ptr(),
                            w_ref.d_src.dev_ptr(), w_ref.d_asort.dev_ptr(), w_ref.d_amaxs.dev_ptr(),
                            w_ref.d_sumas.dev_ptr(), w_ref.d_wtss.dev_ptr(), w_ref.d_off.dev_ptr(), F.d_s13.dev_ptr(),
                            d13, F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), w2_rot,
                            w_ref.d_tile.dev_ptr(), w_ref.d_mid_bf16.dev_ptr(), w_ref.d_mid_a8.dev_ptr(),
                            w_ref.d_mid_amax.dev_ptr(), w_ref.d_mid_suma.dev_ptr(), P, T, mp, nullptr, sp_ref);
                        sync();
                        CHECK(fk::fitq_bm16_gather_p25_launches() == 0u);

                        // Test: gather_p25 = 1
                        fk::fitq_reset_p25_counters_for_test();
                        fk::fitq_set_bm16_gather_p25_override_for_test(1);
                        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.d_sin13.dev_ptr(), w_got.d_a8.dev_ptr(),
                                                        w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), T, H, 128u);
                        fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), w_got.d_cnt.dev_ptr(), w_got.d_off.dev_ptr(),
                                                       w_got.d_pos.dev_ptr(), w_got.d_src.dev_ptr(), T, E, K);
                        fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                            st, w_got.d_a8.dev_ptr(), w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), d_wts.dev_ptr(),
                            w_got.d_src.dev_ptr(), w_got.d_asort.dev_ptr(), w_got.d_amaxs.dev_ptr(),
                            w_got.d_sumas.dev_ptr(), w_got.d_wtss.dev_ptr(), w_got.d_off.dev_ptr(), F.d_s13.dev_ptr(),
                            d13, F.d_sr13.dev_ptr(), F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), w2_rot,
                            w_got.d_tile.dev_ptr(), w_got.d_mid_bf16.dev_ptr(), w_got.d_mid_a8.dev_ptr(),
                            w_got.d_mid_amax.dev_ptr(), w_got.d_mid_suma.dev_ptr(), P, T, mp, nullptr, sp_got);
                        sync();
                        CHECK(fk::fitq_bm16_gather_p25_launches() == 1u);
                        if (q256_on == 1) CHECK(fk::fitq_bm16_w13_quant_p25_launches() == 1u);

                        const std::string tag = "p25w2 gather I=" + std::to_string(I) + " T=" + std::to_string(T) +
                                                " all7=" + std::to_string(mixed_all7 ? 1 : 0) +
                                                " ssimt=" + std::to_string(split_simt) +
                                                " q256=" + std::to_string(q256_on);
                        check_bits((tag + " mid_bf16").c_str(),
                                   dl<uint8_t>(w_got.d_mid_bf16.view(), size_t(P) * I * 2u).data(),
                                   dl<uint8_t>(w_ref.d_mid_bf16.view(), size_t(P) * I * 2u).data(), size_t(P) * I * 2u);
                        check_bits((tag + " mid_a8").c_str(),
                                   dl<uint8_t>(w_got.d_mid_a8.view(), size_t(P) * I).data(),
                                   dl<uint8_t>(w_ref.d_mid_a8.view(), size_t(P) * I).data(), size_t(P) * I);
                        check_bits((tag + " mid_amax").c_str(),
                                   dl<uint8_t>(w_got.d_mid_amax.view(), size_t(P) * 4u).data(),
                                   dl<uint8_t>(w_ref.d_mid_amax.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
                        check_bits((tag + " mid_suma").c_str(),
                                   dl<uint8_t>(w_got.d_mid_suma.view(), size_t(P) * 4u).data(),
                                   dl<uint8_t>(w_ref.d_mid_suma.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
                        if (use_sh) {
                            check_bits((tag + " sh_mid").c_str(),
                                       dl<uint8_t>(w_got.d_sh_ws.view(), size_t(T) * Is * 2u).data(),
                                       dl<uint8_t>(w_ref.d_sh_ws.view(), size_t(T) * Is * 2u).data(),
                                       size_t(T) * Is * 2u);
                        }
                    }
                }
            }
        }
    }

    // Part B: Direct A/B of `MAGNETO_FITQ_BM16_W13_QUANT_P25` (0 vs 1) including `mid_bf16_tmp == nullptr` & HipGraph.
    {
        constexpr uint32_t E = 16u, K = 8u, H = 2048u, I = 256u, Is = 512u, T = 16u;
        constexpr uint32_t P = T * K;
        Rng r(0x25B20001ULL);
        const MoeFixture F = make_moe_fixture(r, E, H, I, Is, false);
        auto d_x = dup(rand_bf16(r, size_t(T) * H, 0.3f));
        // Concentrate tokens on expert 0 (16 rows => Strip 0 + Strip 1 in q256 WMMA) + spread across others.
        std::vector<int32_t> h_ids(P);
        for (uint32_t t = 0; t < T; ++t) {
            h_ids[size_t(t) * K + 0] = 0;
            h_ids[size_t(t) * K + 1] = 1;
            for (uint32_t k = 2; k < K; ++k) h_ids[size_t(t) * K + k] = static_cast<int32_t>(2u + ((t + k) % (E - 2u)));
        }
        std::vector<float> h_wts(P);
        for (auto& v : h_wts) v = 0.05f + 0.2f * static_cast<float>(r.uni());
        auto d_ids = dup(h_ids), d_wts = dup(h_wts);

        MoeWs w_ref = alloc_moe_ws(T, E, K, H, I, Is, true);
        MoeWs w_got = alloc_moe_ws(T, E, K, H, I, Is, true);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = K; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = 128u; mp.rot_out = 128u; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
        mp.code_mask = F.mask13;
        const auto* d13 = static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr());

        for (const int t46_dec : {0, 1}) {
            fk::fitq_set_t46_dec_p17_override_for_test(t46_dec);
            fk::fitq_set_bm16_split_simt_override_for_test(0);
            fk::fitq_set_bm16_gather_p25_override_for_test(1);
            fk::fitq_set_shared_fuse_p24_override_for_test(1);

            fk::FitqBf16SharedArgs sh_ref = make_sh_args(F, d_x.view(), w_ref, T, true, true);
            fk::FitqBf16SharedArgs sh_got = make_sh_args(F, d_x.view(), w_got, T, true, true);

            fk::fitq_reset_p25_counters_for_test();
            fk::fitq_set_bm16_w13_quant_p25_override_for_test(0);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.d_sin13.dev_ptr(), w_ref.d_a8.dev_ptr(),
                                            w_ref.d_amax.dev_ptr(), w_ref.d_suma.dev_ptr(), T, H, 128u);
            fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), w_ref.d_cnt.dev_ptr(), w_ref.d_off.dev_ptr(),
                                           w_ref.d_pos.dev_ptr(), w_ref.d_src.dev_ptr(), T, E, K);
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                st, w_ref.d_a8.dev_ptr(), w_ref.d_amax.dev_ptr(), w_ref.d_suma.dev_ptr(), d_wts.dev_ptr(),
                w_ref.d_src.dev_ptr(), w_ref.d_asort.dev_ptr(), w_ref.d_amaxs.dev_ptr(), w_ref.d_sumas.dev_ptr(),
                w_ref.d_wtss.dev_ptr(), w_ref.d_off.dev_ptr(), F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(),
                F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u, w_ref.d_tile.dev_ptr(), w_ref.d_mid_bf16.dev_ptr(),
                w_ref.d_mid_a8.dev_ptr(), w_ref.d_mid_amax.dev_ptr(), w_ref.d_mid_suma.dev_ptr(), P, T, mp, nullptr,
                &sh_ref);
            sync();
            CHECK(fk::fitq_bm16_w13_quant_p25_launches() == 0u);

            fk::fitq_reset_p25_counters_for_test();
            fk::fitq_set_bm16_w13_quant_p25_override_for_test(1);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.d_sin13.dev_ptr(), w_got.d_a8.dev_ptr(),
                                            w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), T, H, 128u);
            fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), w_got.d_cnt.dev_ptr(), w_got.d_off.dev_ptr(),
                                           w_got.d_pos.dev_ptr(), w_got.d_src.dev_ptr(), T, E, K);
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                st, w_got.d_a8.dev_ptr(), w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), d_wts.dev_ptr(),
                w_got.d_src.dev_ptr(), w_got.d_asort.dev_ptr(), w_got.d_amaxs.dev_ptr(), w_got.d_sumas.dev_ptr(),
                w_got.d_wtss.dev_ptr(), w_got.d_off.dev_ptr(), F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(),
                F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u, w_got.d_tile.dev_ptr(), w_got.d_mid_bf16.dev_ptr(),
                w_got.d_mid_a8.dev_ptr(), w_got.d_mid_amax.dev_ptr(), w_got.d_mid_suma.dev_ptr(), P, T, mp, nullptr,
                &sh_got);
            sync();
            CHECK(fk::fitq_bm16_w13_quant_p25_launches() == 1u);

            const std::string tag = "p25w2 q256 T=16 t46_dec=" + std::to_string(t46_dec);
            check_bits((tag + " mid_bf16").c_str(), dl<uint8_t>(w_got.d_mid_bf16.view(), size_t(P) * I * 2u).data(),
                       dl<uint8_t>(w_ref.d_mid_bf16.view(), size_t(P) * I * 2u).data(), size_t(P) * I * 2u);
            check_bits((tag + " mid_a8").c_str(), dl<uint8_t>(w_got.d_mid_a8.view(), size_t(P) * I).data(),
                       dl<uint8_t>(w_ref.d_mid_a8.view(), size_t(P) * I).data(), size_t(P) * I);
            check_bits((tag + " mid_amax").c_str(), dl<uint8_t>(w_got.d_mid_amax.view(), size_t(P) * 4u).data(),
                       dl<uint8_t>(w_ref.d_mid_amax.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
            check_bits((tag + " mid_suma").c_str(), dl<uint8_t>(w_got.d_mid_suma.view(), size_t(P) * 4u).data(),
                       dl<uint8_t>(w_ref.d_mid_suma.view(), size_t(P) * 4u).data(), size_t(P) * 4u);

            // Also verify `mid_bf16_tmp == nullptr` under q256=1.
            CHECK_OK(gpu.st->memset_async(w_got.d_mid_a8.view(), 0, size_t(P) * I));
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                st, w_got.d_a8.dev_ptr(), w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), d_wts.dev_ptr(),
                w_got.d_src.dev_ptr(), w_got.d_asort.dev_ptr(), w_got.d_amaxs.dev_ptr(), w_got.d_sumas.dev_ptr(),
                w_got.d_wtss.dev_ptr(), w_got.d_off.dev_ptr(), F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(),
                F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u, w_got.d_tile.dev_ptr(), nullptr,
                w_got.d_mid_a8.dev_ptr(), w_got.d_mid_amax.dev_ptr(), w_got.d_mid_suma.dev_ptr(), P, T, mp, nullptr,
                &sh_got);
            sync();
            check_bits((tag + " null_bf16 mid_a8").c_str(), dl<uint8_t>(w_got.d_mid_a8.view(), size_t(P) * I).data(),
                       dl<uint8_t>(w_ref.d_mid_a8.view(), size_t(P) * I).data(), size_t(P) * I);
        }

        // HipGraph capture/replay invariance (`T = 16`, gather=1, q256=1).
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.d_sin13.dev_ptr(), w_got.d_a8.dev_ptr(),
                                        w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), T, H, 128u);
        fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), w_got.d_cnt.dev_ptr(), w_got.d_off.dev_ptr(),
                                       w_got.d_pos.dev_ptr(), w_got.d_src.dev_ptr(), T, E, K);
        fk::FitqBf16SharedArgs sh_g = make_sh_args(F, d_x.view(), w_got, T, true, true);
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
            st, w_got.d_a8.dev_ptr(), w_got.d_amax.dev_ptr(), w_got.d_suma.dev_ptr(), d_wts.dev_ptr(),
            w_got.d_src.dev_ptr(), w_got.d_asort.dev_ptr(), w_got.d_amaxs.dev_ptr(), w_got.d_sumas.dev_ptr(),
            w_got.d_wtss.dev_ptr(), w_got.d_off.dev_ptr(), F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(),
            F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u, w_got.d_tile.dev_ptr(), w_got.d_mid_bf16.dev_ptr(),
            w_got.d_mid_a8.dev_ptr(), w_got.d_mid_amax.dev_ptr(), w_got.d_mid_suma.dev_ptr(), P, T, mp, nullptr,
            &sh_g);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                CHECK_OK(gpu.st->memset_async(w_got.d_mid_a8.view(), 0, size_t(P) * I));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                check_bits("p25w2 q256 graph a8", dl<uint8_t>(w_got.d_mid_a8.view(), size_t(P) * I).data(),
                           dl<uint8_t>(w_ref.d_mid_a8.view(), size_t(P) * I).data(), size_t(P) * I);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// [p25w2-3] `MAGNETO_FITQ_DENSE_BM16_P25`: Dense Split-K + MoE w2 BN=256 + scatter_combine_shared_bf16_p25
// ------------------------------------------------------------------------------------------------------------------
inline void test_dense_splitk_and_w2_combine() {
    std::printf("[p25w2-3] Dense BM=16 Split-K + w2 BN=256 + scatter_combine_shared_bf16_p25 (0-bit-diff)\n");
    OverrideGuard guard;
    void* st = gpu.st->native_handle();

    // Part A: Dense Split-K across N in {2048, 3456, 4096, 4288, 6144}, Plain8 & Packed (T4, T6).
    struct DenseShape {
        uint32_t N, K, split_n;
    };
    const DenseShape shapes[] = {
        {2048u, 2048u, 0u},
        {3456u, 2048u, 0u},
        {4096u, 2048u, 2048u},
        {4288u, 2048u, 0u},
        {6144u, 3072u, 0u},
    };
    auto d_ws = dalloc(fk::kFitqDenseSplitkScratchBytes);
    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0, fk::kFitqDenseSplitkScratchBytes));
    sync();

    for (const auto& sh : shapes) {
        Rng r(0x25C30000ULL + uint64_t(sh.N) * 32u + sh.K);
        const uint32_t Mmax = 16u;
        auto d_a    = dup(rand_i8(r, size_t(Mmax) * sh.K));
        std::vector<float> amax(Mmax);
        std::vector<int32_t> suma(Mmax);
        for (uint32_t m = 0; m < Mmax; ++m) {
            amax[m] = 0.5f + 2.0f * static_cast<float>(r.uni());
            suma[m] = static_cast<int32_t>(rand_u32(r) % 2001u) - 1000;
        }
        auto d_amax = dup(amax), d_suma = dup(suma);
        std::vector<uint16_t> sr(sh.N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.2f * static_cast<float>(r.uni()));
        std::vector<uint32_t> os(sh.N / 32u);
        for (auto& w : os) w = rand_u32(r);
        auto d_sr = dup(sr), d_os = dup(os);

        std::vector<uint8_t> w_p8(size_t(sh.N) * sh.K);
        for (auto& b : w_p8) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
        auto d_wp8 = dup(w_p8);

        for (const FitqCodeType ct : {FitqCodeType::T4, FitqCodeType::T6}) {
            std::vector<uint32_t> w_pk(size_t(sh.N / 16u) * (sh.K / 16u) * fitq_code_spec(ct)->W);
            for (auto& w : w_pk) w = rand_u32(r);
            auto d_wpk = dup(w_pk);

            for (const bool plain : {true, false}) {
                if (plain && ct != FitqCodeType::T4) continue; // test Plain8 once per shape
                for (const uint32_t M : {1u, 8u, 15u, 16u}) {
                    for (const bool out_f32 : {false, true}) {
                        const uint32_t rot_out = (M == 8u) ? 1u : 128u;
                        const bool use_s2 = (!out_f32 && sh.split_n > 0u);
                        const size_t ob = out_f32 ? 4u : 2u;
                        auto d_y_ref  = dalloc(size_t(M) * sh.N * ob);
                        auto d_y_got  = dalloc(size_t(M) * sh.N * ob);
                        auto d_y2_ref = use_s2 ? dalloc(size_t(M) * (sh.N - sh.split_n) * 2u) : DeviceBuffer{};
                        auto d_y2_got = use_s2 ? dalloc(size_t(M) * (sh.N - sh.split_n) * 2u) : DeviceBuffer{};

                        fk::FitqDenseParams dp{};
                        dp.M = M; dp.N = sh.N; dp.K = sh.K; dp.rot_in = 128u; dp.rot_out = rot_out;
                        dp.unit = plain ? 1.0f : kUnits[static_cast<int>(ct)];
                        dp.kind = plain ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
                        dp.code = ct;
                        dp.out_is_f32 = out_f32;
                        dp.split_n = use_s2 ? sh.split_n : 0u;
                        dp.splitk_has_counters = true;
                        const void* wptr = plain ? d_wp8.dev_ptr() : d_wpk.dev_ptr();

                        fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
                        fk::fitq_reset_p25_counters_for_test();
                        fk::fitq_set_dense_bm16_p25_override_for_test(0);
                        dp.y_out2 = use_s2 ? d_y2_ref.dev_ptr() : nullptr;
                        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_y_ref.dev_ptr(), dp,
                                                      d_ws.dev_ptr());
                        sync();
                        CHECK(fk::fitq_dense_bm16_p25_sk_launches() == 0u);

                        fk::fitq_reset_p25_counters_for_test();
                        fk::fitq_set_dense_bm16_p25_override_for_test(1);
                        dp.y_out2 = use_s2 ? d_y2_got.dev_ptr() : nullptr;
                        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_y_got.dev_ptr(), dp,
                                                      d_ws.dev_ptr());
                        sync();
                        CHECK(fk::fitq_dense_bm16_p25_sk_launches() == 1u);

                        const std::string tag = "p25w2 sk N=" + std::to_string(sh.N) +
                                                (plain ? " p8" : " pk") + " M=" + std::to_string(M);
                        check_bits((tag + " y").c_str(), dl<uint8_t>(d_y_got.view(), size_t(M) * sh.N * ob).data(),
                                   dl<uint8_t>(d_y_ref.view(), size_t(M) * sh.N * ob).data(), size_t(M) * sh.N * ob);
                        if (use_s2) {
                            const size_t y2b = size_t(M) * (sh.N - sh.split_n) * 2u;
                            check_bits((tag + " y2").c_str(), dl<uint8_t>(d_y2_got.view(), y2b).data(),
                                       dl<uint8_t>(d_y2_ref.view(), y2b).data(), y2b);
                        }
                    }
                }
            }
        }
    }

    // HipGraph 4x replay on Dense Split-K (`N = 2048, K = 2048, M = 16`, 8 splits).
    {
        constexpr uint32_t M = 16u, N = 2048u, K = 2048u;
        Rng r(0x25C3DEADULL);
        auto d_a = dup(rand_i8(r, size_t(M) * K));
        std::vector<float> amax(M, 1.25f);
        std::vector<int32_t> suma(M, 17);
        auto d_amax = dup(amax), d_suma = dup(suma);
        std::vector<uint16_t> sr(N, f2h_pos(0.125f));
        std::vector<uint32_t> os(N / 32u, 0xA5A55A5Au);
        std::vector<uint32_t> w_pk(size_t(N / 16u) * (K / 16u) * fitq_code_spec(FitqCodeType::T6)->W);
        for (auto& w : w_pk) w = rand_u32(r);
        auto d_sr = dup(sr), d_os = dup(os), d_wpk = dup(w_pk);
        auto d_y_ref = dalloc(size_t(M) * N * 2u), d_y_got = dalloc(size_t(M) * N * 2u);

        fk::FitqDenseParams dp{};
        dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = 128u;
        dp.unit = kUnits[6]; dp.kind = FitqStorageKind::Packed; dp.code = FitqCodeType::T6;
        dp.splitk_has_counters = true;
        fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
        fk::fitq_set_dense_bm16_p25_override_for_test(0);
        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_wpk.dev_ptr(),
                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_y_ref.dev_ptr(), dp, d_ws.dev_ptr());
        sync();

        fk::fitq_set_dense_bm16_p25_override_for_test(1);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_wpk.dev_ptr(),
                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_y_got.dev_ptr(), dp, d_ws.dev_ptr());
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 4; ++rep) {
                CHECK_OK(gpu.st->memset_async(d_y_got.view(), 0, size_t(M) * N * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                check_bits("p25w2 sk graph 4x", dl<uint8_t>(d_y_got.view(), size_t(M) * N * 2u).data(),
                           dl<uint8_t>(d_y_ref.view(), size_t(M) * N * 2u).data(), size_t(M) * N * 2u);
            }
        }
    }

    // Part B: MoE `w2` BN=256 + `k_fitq_moe_scatter_combine_shared_bf16_p25` end-to-end (`H=2048, I=256`).
    for (const uint32_t Is : {256u, 512u}) {
        for (const bool mixed_all7 : {false, true}) {
            constexpr uint32_t E = 16u, H = 2048u, I = 256u, Tmax = 16u;
            Rng r(0x25D40000ULL + uint64_t(Is) * 8u + (mixed_all7 ? 1u : 0u));
            const MoeFixture F = make_moe_fixture(r, E, H, I, Is, mixed_all7);
            auto d_x = dup(rand_bf16(r, size_t(Tmax) * H, 0.3f));

            std::vector<uint8_t> t1_f32_ref, t1_bf16_ref;
            for (const uint32_t K : {4u, 8u}) {
                const auto h_ids = rand_routing(r, Tmax, E, K);
                std::vector<float> h_wts(size_t(Tmax) * K);
                for (auto& v : h_wts) v = 0.05f + 0.2f * static_cast<float>(r.uni());
                auto d_ids = dup(h_ids), d_wts = dup(h_wts);

                for (const uint32_t T : {1u, 2u, 8u, 15u, 16u}) {
                    if (K == 4u && T != 8u) continue;
                    const uint32_t P = T * K;
                    for (const bool out_f32 : {false, true}) {
                        for (const int split_simt : {0, 1}) {
                            if (split_simt == 1 && (T != 8u || K != 8u)) continue;
                            MoeWs w_ref = alloc_moe_ws(T, E, K, H, I, Is, out_f32);
                            MoeWs w_got = alloc_moe_ws(T, E, K, H, I, Is, out_f32);

                            fk::FitqMoeParams mp13{};
                            mp13.num_rows = T; mp13.num_experts = E; mp13.topk = K; mp13.hidden_size = H; mp13.inter_size = I;
                            mp13.rot_in = 128u; mp13.rot_out = 128u; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
                            mp13.code_mask = F.mask13;
                            fk::FitqMoeParams mp2 = mp13;
                            mp2.rot_in = 256u; mp2.rot_out = (T == 15u) ? 1u : 128u; mp2.code_mask = F.mask2;
                            mp2.reuse_tiles = true;

                            const auto* d13 = static_cast<const fk::FitqExpertDesc*>(F.d_d13.dev_ptr());
                            const auto* d2  = static_cast<const fk::FitqExpertDesc*>(F.d_d2.dev_ptr());
                            fk::FitqBf16SharedArgs sh_ref = make_sh_args(F, d_x.view(), w_ref, T, out_f32, true);
                            fk::FitqBf16SharedArgs sh_got = make_sh_args(F, d_x.view(), w_got, T, out_f32, true);

                            fk::fitq_set_bm16_split_simt_override_for_test(split_simt);
                            fk::fitq_set_shared_fuse_p24_override_for_test(1);
                            fk::fitq_set_bm16_gather_p25_override_for_test(1);
                            fk::fitq_set_bm16_w13_quant_p25_override_for_test(1);

                            auto run_full = [&](MoeWs& w, const fk::FitqBf16SharedArgs& sh_a, int p25_mode) {
                                fk::fitq_reset_p25_counters_for_test();
                                fk::fitq_set_dense_bm16_p25_override_for_test(p25_mode);
                                fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.d_sin13.dev_ptr(), w.d_a8.dev_ptr(),
                                                                w.d_amax.dev_ptr(), w.d_suma.dev_ptr(), T, H, 128u);
                                fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), w.d_cnt.dev_ptr(), w.d_off.dev_ptr(),
                                                               w.d_pos.dev_ptr(), w.d_src.dev_ptr(), T, E, K);
                                fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
                                    st, w.d_a8.dev_ptr(), w.d_amax.dev_ptr(), w.d_suma.dev_ptr(), d_wts.dev_ptr(),
                                    w.d_src.dev_ptr(), w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(),
                                    w.d_wtss.dev_ptr(), w.d_off.dev_ptr(), F.d_s13.dev_ptr(), d13, F.d_sr13.dev_ptr(),
                                    F.d_os13.dev_ptr(), F.d_sin2.dev_ptr(), 256u, w.d_tile.dev_ptr(),
                                    w.d_mid_bf16.dev_ptr(), w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(),
                                    w.d_mid_suma.dev_ptr(), P, T, mp13, nullptr, &sh_a);
                                fk::launch_fitq_moe_w2_het_a8_wmma_tiled(
                                    st, w.d_mid_a8.dev_ptr(), w.d_mid_amax.dev_ptr(), w.d_mid_suma.dev_ptr(),
                                    w.d_off.dev_ptr(), F.d_s2.dev_ptr(), d2, F.d_sr2.dev_ptr(), F.d_os2.dev_ptr(),
                                    w.d_tile.dev_ptr(), w.d_ypair.dev_ptr(), P, T, mp2);
                                fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_ypair.dev_ptr(), w.d_pos.dev_ptr(),
                                                                         nullptr, T, K, H, out_f32, &sh_a);
                                sync();
                            };

                            run_full(w_ref, sh_ref, 0);
                            CHECK(fk::fitq_dense_bm16_p25_w2_launches() == 0u);
                            CHECK(fk::fitq_dense_bm16_p25_down_launches() == 0u);

                            run_full(w_got, sh_got, 1);
                            CHECK(fk::fitq_dense_bm16_p25_w2_launches() == 1u);
                            CHECK(fk::fitq_dense_bm16_p25_down_launches() == 1u);

                            const size_t ob = out_f32 ? 4u : 2u;
                            const std::string tag = "p25w2 moe Is=" + std::to_string(Is) + " K=" + std::to_string(K) +
                                                    " T=" + std::to_string(T) + (out_f32 ? " f32" : " bf16") +
                                                    " ssimt=" + std::to_string(split_simt);
                            check_bits((tag + " ypair").c_str(), dl<uint8_t>(w_got.d_ypair.view(), size_t(P) * H * 2u).data(),
                                       dl<uint8_t>(w_ref.d_ypair.view(), size_t(P) * H * 2u).data(), size_t(P) * H * 2u);
                            const auto out_got = dl<uint8_t>(w_got.d_out.view(), size_t(T) * H * ob);
                            const auto out_ref = dl<uint8_t>(w_ref.d_out.view(), size_t(T) * H * ob);
                            check_bits((tag + " out").c_str(), out_got.data(), out_ref.data(), size_t(T) * H * ob);

                            // Save T=1 row 0 to check `rows_exact` against T=8/16 (for K=8, split_simt=0, rot_out=128).
                            if (K == 8u && split_simt == 0 && mp2.rot_out == 128u) {
                                if (T == 1u) {
                                    if (out_f32) t1_f32_ref = out_got;
                                    else         t1_bf16_ref = out_got;
                                } else if (T == 8u || T == 16u) {
                                    const auto& t1 = out_f32 ? t1_f32_ref : t1_bf16_ref;
                                    check_bits((tag + " vs T=1 row0").c_str(), out_got.data(), t1.data(), size_t(H) * ob);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// [p25w2-4] `MAGNETO_FITQ_HS_DEDUP_P25`: Optimized Plain8 HeadScreen WMMA + Cross-Token Deduped Fallback
// ------------------------------------------------------------------------------------------------------------------
inline void test_head_screen_p25() {
    std::printf("[p25w2-4] FITQ Plain8 HeadScreen WMMA + cross-token dedup fallback (0-bit-diff)\n");
    OverrideGuard guard;
    void* st = gpu.st->native_handle();
    constexpr uint32_t K = 2048u;

    // Part A: WMMA Top-16 & Pipeline Screen (V = 6144, V = 16512 tail, V = 64512 ntiles=504, V = 130048 multi-pass).
    for (const uint32_t V : {6144u, 16512u, 64512u, 130048u}) {
        Rng r(0x25E50000ULL + V);
        constexpr uint32_t Mmax = 16u;
        std::vector<uint8_t>  p8(size_t(V) * K);
        std::vector<uint16_t> sr(V);
        for (auto& b : p8) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
        for (auto& h : sr) h = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
        auto d_p8 = dup(p8), d_sr = dup(sr);

        const auto tsz = fk::fitq_plain8_hs_table_sizes(V, K);
        auto d_q4   = dalloc(tsz.q4_bytes);
        auto d_gs   = dalloc(tsz.gscale_bytes);
        auto d_beta = dalloc(tsz.beta_bytes);
        auto d_ws   = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
        fk::launch_fitq_plain8_hs_build(st, d_p8.dev_ptr(), d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(),
                                        d_beta.dev_ptr(), V, K);

        std::vector<uint16_t> x(size_t(Mmax) * K);
        for (auto& v : x) v = f2b(static_cast<float>(r.gauss()));
        std::vector<uint32_t> sgn(K / 32u);
        for (auto& w : sgn) w = rand_u32(r);
        auto d_x = dup(x), d_sgn = dup(sgn);
        auto d_a = dalloc(size_t(Mmax) * K), d_amax = dalloc(Mmax * 4u), d_suma = dalloc(Mmax * 4u);
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sgn.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), Mmax, K, 128u);
        sync();

        for (const uint32_t M : {4u, 8u, 15u, 16u}) {
            if (V >= 64512u && M != 16u) continue;
            auto d_ids_ref = dalloc(size_t(M) * 4u), d_val_ref = dalloc(size_t(M) * 4u);
            auto d_ids_got = dalloc(size_t(M) * 4u), d_val_got = dalloc(size_t(M) * 4u);

            fk::fitq_set_hs_opt_p23_override_for_test(0);
            fk::fitq_reset_hs_p25_counters_for_test();
            fk::fitq_set_hs_dedup_p25_override_for_test(0);
            fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                               d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                               d_ws.dev_ptr(), d_ids_ref.dev_ptr(), d_val_ref.dev_ptr(), M, V, K);
            sync();
            CHECK(fk::fitq_hs_dedup_p25_screen_launches() == 0u);

            fk::fitq_reset_hs_p25_counters_for_test();
            fk::fitq_set_hs_dedup_p25_override_for_test(1);
            fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                               d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                               d_ws.dev_ptr(), d_ids_got.dev_ptr(), d_val_got.dev_ptr(), M, V, K);
            sync();
            CHECK(fk::fitq_hs_dedup_p25_screen_launches() == 1u);
            if (M >= 2u) CHECK(fk::fitq_hs_dedup_p25_fb_launches() == 1u);

            const std::string tag = "p25w2 hs pipe V=" + std::to_string(V) + " M=" + std::to_string(M);
            check_bits((tag + " ids").c_str(), dl<int32_t>(d_ids_got.view(), M).data(),
                       dl<int32_t>(d_ids_ref.view(), M).data(), size_t(M) * 4u);
            check_bits((tag + " vals").c_str(), dl<float>(d_val_got.view(), M).data(),
                       dl<float>(d_val_ref.view(), M).data(), size_t(M) * 4u);

            // Top-16 WMMA check (all M in {4, 8, 15, 16}).
            auto d_t_ids_ref = dalloc(size_t(M) * 16u * 4u), d_t_val_ref = dalloc(size_t(M) * 16u * 4u);
            auto d_t_ids_got = dalloc(size_t(M) * 16u * 4u), d_t_val_got = dalloc(size_t(M) * 16u * 4u);

            fk::fitq_reset_hs_p25_counters_for_test();
            fk::fitq_set_hs_dedup_p25_override_for_test(0);
            fk::launch_fitq_plain8_hs_top16_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                                 d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_ws.dev_ptr(),
                                                 d_t_ids_ref.dev_ptr(), d_t_val_ref.dev_ptr(), M, V, K);
            sync();
            CHECK(fk::fitq_hs_dedup_p25_screen_launches() == 0u);

            fk::fitq_reset_hs_p25_counters_for_test();
            fk::fitq_set_hs_dedup_p25_override_for_test(1);
            fk::launch_fitq_plain8_hs_top16_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                                 d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_ws.dev_ptr(),
                                                 d_t_ids_got.dev_ptr(), d_t_val_got.dev_ptr(), M, V, K);
            sync();
            CHECK(fk::fitq_hs_dedup_p25_screen_launches() == 1u);

            check_bits((tag + " top16 ids").c_str(), dl<int32_t>(d_t_ids_got.view(), size_t(M) * 16u).data(),
                       dl<int32_t>(d_t_ids_ref.view(), size_t(M) * 16u).data(), size_t(M) * 16u * 4u);
            check_bits((tag + " top16 vals").c_str(), dl<float>(d_t_val_got.view(), size_t(M) * 16u).data(),
                       dl<float>(d_t_val_ref.view(), size_t(M) * 16u).data(), size_t(M) * 16u * 4u);
        }
    }

    // Part B: Deduped Fallback stress test (`M in {2, 8, 15, 16}`, overflow tie cluster + exact fallback without q4).
    {
        constexpr uint32_t V = 9000u, Mmax = 16u;
        Rng r(0x25F61234ULL);
        std::vector<uint8_t>  p8(size_t(V) * K);
        std::vector<uint16_t> sr(V);
        for (auto& b : p8) b = static_cast<uint8_t>(128u + (rand_u32(r) % 32u) - 16u);
        for (auto& h : sr) h = f2h_pos(0.10f);

        // Plant 4100 identical high-logit rows (> kHsCandCap = 2048) so `late_fb == 1` fires and forces fallback scan!
        std::vector<uint8_t> tie_row(K);
        for (uint32_t k = 0; k < K; ++k) tie_row[k] = static_cast<uint8_t>(k & 1u ? 240u : 16u);
        for (uint32_t row = 1700u; row < 5800u; ++row) {
            std::memcpy(p8.data() + static_cast<size_t>(row) * K, tie_row.data(), K);
            sr[row] = f2h_pos(0.50f);
        }

        auto d_p8 = dup(p8), d_sr = dup(sr);
        const auto tsz = fk::fitq_plain8_hs_table_sizes(V, K);
        auto d_q4   = dalloc(tsz.q4_bytes);
        auto d_gs   = dalloc(tsz.gscale_bytes);
        auto d_beta = dalloc(tsz.beta_bytes);
        auto d_ws   = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
        fk::launch_fitq_plain8_hs_build(st, d_p8.dev_ptr(), d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(),
                                        d_beta.dev_ptr(), V, K);

        std::vector<int8_t>  a8(size_t(Mmax) * K);
        std::vector<float>   amax(Mmax);
        std::vector<int32_t> suma(Mmax);
        for (uint32_t m = 0; m < Mmax; ++m) {
            int32_t s = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const int8_t val = static_cast<int8_t>((k & 1u ? 1 : -1) * static_cast<int32_t>(10u + (m % 7u) * 3u));
                a8[size_t(m) * K + k] = val;
                s += val;
            }
            amax[m] = 1.0f + 0.1f * static_cast<float>(m);
            suma[m] = s;
        }
        auto d_a = dup(a8), d_amax = dup(amax), d_suma = dup(suma);
        auto d_arg_ws = dalloc(fk::fitq_plain8_argmax_workspace_bytes(V));

        for (const uint32_t M : {2u, 8u, 15u, 16u}) {
            auto d_ids_ref = dalloc(size_t(M) * 4u), d_val_ref = dalloc(size_t(M) * 4u);
            auto d_ids_got = dalloc(size_t(M) * 4u), d_val_got = dalloc(size_t(M) * 4u);

            // Test BOTH with screen (late_fb=1 pruned dedup) and without screen (`q4=nullptr`, unpruned full dedup).
            for (const bool with_screen : {true, false}) {
                const void* q4p = with_screen ? d_q4.dev_ptr() : nullptr;

                fk::fitq_reset_hs_p25_counters_for_test();
                fk::fitq_set_hs_dedup_p25_override_for_test(0);
                fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                                   d_sr.dev_ptr(), q4p, d_gs.dev_ptr(), d_beta.dev_ptr(), d_ws.dev_ptr(),
                                                   d_ids_ref.dev_ptr(), d_val_ref.dev_ptr(), M, V, K);
                sync();
                CHECK(fk::fitq_hs_dedup_p25_fb_launches() == 0u);

                fk::fitq_reset_hs_p25_counters_for_test();
                fk::fitq_set_hs_dedup_p25_override_for_test(1);
                fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                                   d_sr.dev_ptr(), q4p, d_gs.dev_ptr(), d_beta.dev_ptr(), d_ws.dev_ptr(),
                                                   d_ids_got.dev_ptr(), d_val_got.dev_ptr(), M, V, K);
                sync();
                CHECK(fk::fitq_hs_dedup_p25_fb_launches() == 1u);

                const std::string tag = "p25w2 hs fb scr=" + std::to_string(with_screen ? 1 : 0) +
                                        " M=" + std::to_string(M);
                check_bits((tag + " ids").c_str(), dl<int32_t>(d_ids_got.view(), M).data(),
                           dl<int32_t>(d_ids_ref.view(), M).data(), size_t(M) * 4u);
                check_bits((tag + " vals").c_str(), dl<float>(d_val_got.view(), M).data(),
                           dl<float>(d_val_ref.view(), M).data(), size_t(M) * 4u);

                // Verify tie-breaking matches exact argmax (lowest id in planted cluster = 1700).
                if (with_screen && M == 16u) {
                    auto d_ex_id = dalloc(4u), d_ex_val = dalloc(4u);
                    fk::launch_fitq_plain8_coalesced_argmax(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                                            d_p8.dev_ptr(), d_sr.dev_ptr(), d_arg_ws.dev_ptr(),
                                                            d_ex_id.dev_ptr(), d_ex_val.dev_ptr(), V, K);
                    sync();
                    const auto ex_id  = dl<int32_t>(d_ex_id.view(), 1u);
                    const auto got_id = dl<int32_t>(d_ids_got.view(), M);
                    CHECK(got_id[0] == ex_id[0]);
                }
            }
        }

        // HipGraph capture/replay invariance (`M = 16`, dedup fallback active).
        constexpr uint32_t Mg = 16u;
        auto d_ids_g = dalloc(size_t(Mg) * 4u), d_val_g = dalloc(size_t(Mg) * 4u);
        auto d_ids_r = dalloc(size_t(Mg) * 4u), d_val_r = dalloc(size_t(Mg) * 4u);
        fk::fitq_set_hs_dedup_p25_override_for_test(0);
        fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                           d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                           d_ws.dev_ptr(), d_ids_r.dev_ptr(), d_val_r.dev_ptr(), Mg, V, K);
        sync();
        fk::fitq_set_hs_dedup_p25_override_for_test(1);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                           d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                           d_ws.dev_ptr(), d_ids_g.dev_ptr(), d_val_g.dev_ptr(), Mg, V, K);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                CHECK_OK(gpu.st->memset_async(d_ids_g.view(), 0, size_t(Mg) * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                check_bits("p25w2 hs fb graph ids", dl<int32_t>(d_ids_g.view(), Mg).data(),
                           dl<int32_t>(d_ids_r.view(), Mg).data(), size_t(Mg) * 4u);
                check_bits("p25w2 hs fb graph vals", dl<float>(d_val_g.view(), Mg).data(),
                           dl<float>(d_val_r.view(), Mg).data(), size_t(Mg) * 4u);
            }
        }
    }
}

} // namespace p25w2

[[maybe_unused]] void run_p25_w2_fitq_tests() {
    p25w2::test_bm16_gather_and_w13_quant();
    p25w2::test_dense_splitk_and_w2_combine();
    p25w2::test_head_screen_p25();
}
