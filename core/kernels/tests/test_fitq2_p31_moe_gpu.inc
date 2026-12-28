// core/kernels/tests/test_fitq2_p31_moe_gpu.inc — GPU Property Tests for Phase 31 FITQ 2.0 Decode MoE + Shared Expert
//
// NOT a standalone TU. `#include`d inside the anonymous namespace of `core/kernels/tests/test_fitq2_kernels_gpu.cpp`
// right before the closing `} // namespace`, and invoked in `main()` via `if (g_failures == 0) test_fitq2_p31_moe(*dev);`.
// Closes/reopens the anonymous namespace once to include `fitq2_p31_moe.hpp` at namespace scope (`#pragma once`).
//
// Coverage (exact Qwen4 TP=2 hot shape `H=2048, I=256, Is=256, topk=8, E=16`):
//   1. Gate / threshold override round trips, counter accounting, and eligibility rejection checks.
//   2. 0-bit-diff `rows_exact`: `T=1` sequential == `T=2` == `T=4` == `T=8` batched across:
//        - hot-only routed codes (`fq2p5..fq5`, `kHotOnly=true`) AND cold+hot mix (`fq1, fq2, fq5p5, fq6`, `kHotOnly=false`),
//        - deliberate cross-token expert collisions exercising BOTH `rows == 1` SIMT AND `rows == 2..8` WMMA dedup,
//        - 1-launch unified (`w13_sk_max_t=0`, `w2_comb_min_t=1`, ZERO workspace) == 2-launch fast (`sk_max_t=8`, `comb_min_t=9`),
//        - routed-only (`shared=nullptr`), Packed `fq5`/`fq6` shared, and `Plain8` shared,
//        - both `out_is_f32=false` (BF16) and `out_is_f32=true` (F32).
//   3. Exact 0-bit-diff parity (routed-only) and tight parity (with FITQ2 shared MLP) vs existing
//      `launch_fitq2_moe_w13_het_a8_simt` + `launch_fitq2_moe_w2_het_a8_simt_combine` + `launch_fitq2_shared_mlp_add_simt`.

} // namespace
#include "fitq2_p31_moe.hpp"
namespace {

namespace fitq2_p31_moe_test {

struct OverrideGuard {
    OverrideGuard() = default;
    ~OverrideGuard() {
        fitq2_p31_moe_set_dec_override_for_test(-1);
        fitq2_p31_moe_set_w13_sk_max_t_override_for_test(-1);
        fitq2_p31_moe_set_w2_comb_min_t_override_for_test(-1);
    }
    OverrideGuard(const OverrideGuard&)            = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
};

std::vector<uint8_t> make_random_plain8(uint32_t N, uint32_t K, uint32_t& rng) {
    std::vector<uint8_t> out(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
    }
    return out;
}

} // namespace fitq2_p31_moe_test

void test_fitq2_p31_moe(HipDevice& dev) {
    fitq2_p31_moe_test::OverrideGuard guard;
    HipStream& st  = dev.compute_stream();
    uint32_t   rng = 0xF2310001u;

    // 1. Gate, threshold override, and eligibility checks
    {
        fitq2_p31_moe_reset_counters_for_test();
        fitq2_p31_moe_set_dec_override_for_test(0);
        CHECK(!fitq2_p31_moe_dec_enabled(), "P31 FITQ2 MoE gate override=0 should disable");
        Fitq2MoeParams p{};
        p.num_rows = 1u; p.num_experts = 16u; p.topk = 8u;
        p.hidden_size = 2048u; p.inter_size = 256u;
        p.rot_in = 128u; p.rot_out = 128u; p.a8_block_size = 128u;
        CHECK(!fitq2_moe_w13_dec_unified_eligible(p, 128u, nullptr), "w13 eligible should be false when gate=0");
        CHECK(!fitq2_moe_w2_comb_shared_dec_eligible(p, nullptr), "w2 eligible should be false when gate=0");

        fitq2_p31_moe_set_dec_override_for_test(1);
        CHECK(fitq2_p31_moe_dec_enabled(), "P31 FITQ2 MoE gate override=1 should enable");
        CHECK(fitq2_moe_w13_dec_unified_eligible(p, 128u, nullptr), "w13 eligible should be true for Qwen4 TP=2");
        CHECK(fitq2_moe_w2_comb_shared_dec_eligible(p, nullptr), "w2 eligible should be true for Qwen4 TP=2");

        // Ineligible shapes cleanly rejected
        Fitq2MoeParams bad = p;
        bad.num_rows = 9u;
        CHECK(!fitq2_moe_w13_dec_unified_eligible(bad, 128u, nullptr), "T=9 must be rejected");
        CHECK(!fitq2_moe_w2_comb_shared_dec_eligible(bad, nullptr), "w2 T=9 must be rejected");
        bad = p; bad.inter_size = 512u;
        CHECK(!fitq2_moe_w13_dec_unified_eligible(bad, 128u, nullptr), "I=512 must be rejected");
        CHECK(!fitq2_moe_w2_comb_shared_dec_eligible(bad, nullptr), "w2 I=512 must be rejected");
        CHECK(!fitq2_moe_w13_dec_unified_eligible(p, 256u, nullptr), "w2_rot_in=256 must be rejected");

        fitq2_p31_moe_set_w13_sk_max_t_override_for_test(0);
        CHECK(fitq2_p31_moe_w13_sk_max_t() == 0u, "w13_sk_max_t override=0 failed");
        fitq2_p31_moe_set_w2_comb_min_t_override_for_test(1);
        CHECK(fitq2_p31_moe_w2_comb_min_t() == 1u, "w2_comb_min_t override=1 failed");
    }

    // 2. Exact Qwen4 TP=2 shape: H=2048, I=256, Is=256, topk=8, E=16, T_max=8
    constexpr uint32_t H          = 2048u;
    constexpr uint32_t I          = 256u;
    constexpr uint32_t Is         = 256u;
    constexpr uint32_t E          = 16u;
    constexpr uint32_t topk       = 8u;
    constexpr uint32_t T_max      = 8u;
    constexpr uint32_t num_blks_h = H / 128u;
    constexpr uint32_t num_blks_i = I / 128u;
    constexpr uint32_t P_max      = T_max * topk;

    const auto h_x_bf16  = make_random_bf16(static_cast<size_t>(T_max) * H, 1.0f, rng);
    const auto h_sig_in  = make_random_signs(H, rng);
    const auto h_ginp    = make_random_bf16(H, 0.25f, rng);
    const auto h_sh_dsin = make_random_signs(Is, rng);
    const auto h_sh_osi  = make_random_signs(Is, rng);
    const auto h_sh_osh  = make_random_signs(H, rng);
    const auto h_sh_sri  = make_random_srow(Is, rng);
    const auto h_sh_srh  = make_random_srow(H, rng);

    // Build shared expert weights: Packed (fq5 gate/up, fq6 down) AND Plain8 (gate/up/down)
    const auto h_sh_wg_p5 = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, H, rng);
    const auto h_sh_wu_p5 = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, H, rng);
    const auto h_sh_wd_p6 = make_packed_matrix_input_major(Fitq2CodeType::FQ6, H, Is, rng);
    const auto h_sh_wg_p8 = fitq2_p31_moe_test::make_random_plain8(Is, H, rng);
    const auto h_sh_wu_p8 = fitq2_p31_moe_test::make_random_plain8(Is, H, rng);
    const auto h_sh_wd_p8 = fitq2_p31_moe_test::make_random_plain8(H, Is, rng);

    // Deliberate routing table with distinct experts per token AND rich cross-token collisions
    // (produces experts with rows == 1, 2, 3, 4, 6, 8 inside T=8 so BOTH SIMT and WMMA dedup paths execute!).
    std::vector<int32_t> h_eids(P_max);
    std::vector<float>   h_ewts(P_max);
    const int32_t fixed_routes[T_max][topk] = {
        { 0,  1,  2,  3,  4,  5,  6,  7}, // expert 0 hits all 8 tokens (rows=8); expert 1 hits 6; expert 7 hits 1!
        { 0,  1,  2,  8,  9, 10, 11, 12},
        { 0,  1,  2,  3,  8,  9, 13, 14},
        { 0,  1,  4,  5, 10, 11, 13, 15},
        { 0,  1,  2,  6,  8, 12, 14, 15},
        { 0,  1,  3,  4,  9, 10, 12, 15},
        { 0,  2,  5,  6,  8, 11, 13, 14},
        { 0,  3,  4,  5,  9, 11, 12, 14},
    };
    for (uint32_t t = 0u; t < T_max; ++t) {
        for (uint32_t k = 0u; k < topk; ++k) {
            h_eids[t * topk + k] = fixed_routes[t][k];
            h_ewts[t * topk + k] = 0.08f + 0.03f * static_cast<float>((t + k) & 7u);
        }
    }

    // Upload common inputs & shared expert weights
    DeviceBuffer d_x, d_sig_in, d_a8, d_sc, d_ws, d_eids, d_ewts;
    DeviceBuffer d_ginp, d_sh_dsin, d_sh_osi, d_sh_osh, d_sh_sri, d_sh_srh;
    DeviceBuffer d_sh_wg_p5, d_sh_wu_p5, d_sh_wd_p6, d_sh_wg_p8, d_sh_wu_p8, d_sh_wd_p8;
    DeviceBuffer d_moe_sk, d_dense_sk;
    CHECK_OK(dev.alloc_device(h_x_bf16.size() * 2u, &d_x));
    CHECK_OK(dev.alloc_device(h_sig_in.size() * 4u, &d_sig_in));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * H, &d_a8));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * num_blks_h * 4u, &d_sc));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_ws));
    CHECK_OK(dev.alloc_device(h_eids.size() * 4u, &d_eids));
    CHECK_OK(dev.alloc_device(h_ewts.size() * 4u, &d_ewts));
    CHECK_OK(dev.alloc_device(h_ginp.size() * 2u, &d_ginp));
    CHECK_OK(dev.alloc_device(h_sh_dsin.size() * 4u, &d_sh_dsin));
    CHECK_OK(dev.alloc_device(h_sh_osi.size() * 4u, &d_sh_osi));
    CHECK_OK(dev.alloc_device(h_sh_osh.size() * 4u, &d_sh_osh));
    CHECK_OK(dev.alloc_device(h_sh_sri.size() * 4u, &d_sh_sri));
    CHECK_OK(dev.alloc_device(h_sh_srh.size() * 4u, &d_sh_srh));
    CHECK_OK(dev.alloc_device(h_sh_wg_p5.size() * 4u, &d_sh_wg_p5));
    CHECK_OK(dev.alloc_device(h_sh_wu_p5.size() * 4u, &d_sh_wu_p5));
    CHECK_OK(dev.alloc_device(h_sh_wd_p6.size() * 4u, &d_sh_wd_p6));
    CHECK_OK(dev.alloc_device(h_sh_wg_p8.size(), &d_sh_wg_p8));
    CHECK_OK(dev.alloc_device(h_sh_wu_p8.size(), &d_sh_wu_p8));
    CHECK_OK(dev.alloc_device(h_sh_wd_p8.size(), &d_sh_wd_p8));
    CHECK_OK(dev.alloc_device(4ULL << 20, &d_moe_sk));
    CHECK_OK(dev.alloc_device(kFitqDenseSplitkScratchBytes, &d_dense_sk));
    CHECK_OK(st.memset_async(d_dense_sk.view(), 0, d_dense_sk.size()));

    CHECK_OK(st.upload_sync(h_x_bf16.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sig_in.data(), d_sig_in.view(), d_sig_in.size()));
    CHECK_OK(st.upload_sync(h_eids.data(), d_eids.view(), d_eids.size()));
    CHECK_OK(st.upload_sync(h_ewts.data(), d_ewts.view(), d_ewts.size()));
    CHECK_OK(st.upload_sync(h_ginp.data(), d_ginp.view(), d_ginp.size()));
    CHECK_OK(st.upload_sync(h_sh_dsin.data(), d_sh_dsin.view(), d_sh_dsin.size()));
    CHECK_OK(st.upload_sync(h_sh_osi.data(), d_sh_osi.view(), d_sh_osi.size()));
    CHECK_OK(st.upload_sync(h_sh_osh.data(), d_sh_osh.view(), d_sh_osh.size()));
    CHECK_OK(st.upload_sync(h_sh_sri.data(), d_sh_sri.view(), d_sh_sri.size()));
    CHECK_OK(st.upload_sync(h_sh_srh.data(), d_sh_srh.view(), d_sh_srh.size()));
    CHECK_OK(st.upload_sync(h_sh_wg_p5.data(), d_sh_wg_p5.view(), d_sh_wg_p5.size()));
    CHECK_OK(st.upload_sync(h_sh_wu_p5.data(), d_sh_wu_p5.view(), d_sh_wu_p5.size()));
    CHECK_OK(st.upload_sync(h_sh_wd_p6.data(), d_sh_wd_p6.view(), d_sh_wd_p6.size()));
    CHECK_OK(st.upload_sync(h_sh_wg_p8.data(), d_sh_wg_p8.view(), d_sh_wg_p8.size()));
    CHECK_OK(st.upload_sync(h_sh_wu_p8.data(), d_sh_wu_p8.view(), d_sh_wu_p8.size()));
    CHECK_OK(st.upload_sync(h_sh_wd_p8.data(), d_sh_wd_p8.view(), d_sh_wd_p8.size()));

    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sig_in.dev_ptr(),
                                      d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                      T_max, H, 128u, 128u);
    CHECK_OK(st.synchronize());

    // Two routed expert code suites:
    //   suite 0: hot-only Qwen4 3.75bpw codes (`fq2p5..fq5`, exercises `kHotOnly = true`)
    //   suite 1: mixed hot + cold codes (`fq1, fq2, fq5p5, fq6` included, exercises `kHotOnly = false`)
    const Fitq2CodeType suites_w13[2][E] = {
        {
            Fitq2CodeType::FQ3,   Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4,   Fitq2CodeType::FQ4P5,
            Fitq2CodeType::FQ5,   Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ4,   Fitq2CodeType::FQ3,
            Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ5,   Fitq2CodeType::FQ4,
            Fitq2CodeType::FQ3,   Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4,   Fitq2CodeType::FQ5,
        },
        {
            Fitq2CodeType::FQ3,   Fitq2CodeType::FQ6,   Fitq2CodeType::FQ4,   Fitq2CodeType::FQ1,
            Fitq2CodeType::FQ5,   Fitq2CodeType::FQ5P5, Fitq2CodeType::FQ2,   Fitq2CodeType::FQ0P5,
            Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ1P5, Fitq2CodeType::FQ2P5,
            Fitq2CodeType::FQ3,   Fitq2CodeType::FQ4,   Fitq2CodeType::FQ5,   Fitq2CodeType::FQ6,
        },
    };
    const Fitq2CodeType suites_w2[2][E] = {
        {
            Fitq2CodeType::FQ4,   Fitq2CodeType::FQ3,   Fitq2CodeType::FQ5,   Fitq2CodeType::FQ3P5,
            Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ4,   Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ5,
            Fitq2CodeType::FQ3,   Fitq2CodeType::FQ4,   Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5,
            Fitq2CodeType::FQ5,   Fitq2CodeType::FQ3,   Fitq2CodeType::FQ4,   Fitq2CodeType::FQ3P5,
        },
        {
            Fitq2CodeType::FQ4,   Fitq2CodeType::FQ5P5, Fitq2CodeType::FQ6,   Fitq2CodeType::FQ1P75,
            Fitq2CodeType::FQ3,   Fitq2CodeType::FQ2,   Fitq2CodeType::FQ0P75,Fitq2CodeType::FQ5,
            Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ1P25,Fitq2CodeType::FQ4,
            Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ3,   Fitq2CodeType::FQ5,   Fitq2CodeType::FQ6,
        },
    };

    DeviceBuffer d_mid_bf, d_mid_a8_ref, d_mid_sc_ref, d_mid_ws_ref;
    DeviceBuffer d_mid_a8_1, d_mid_sc_1, d_mid_ws_1;
    DeviceBuffer d_mid_a8_b, d_mid_sc_b, d_mid_ws_b;
    DeviceBuffer d_sh_mid_ref, d_sh_sg_ref, d_sh_mid_1, d_sh_sg_1, d_sh_mid_b, d_sh_sg_b;
    DeviceBuffer d_rt_ref, d_y_ref, d_y_t1_def, d_y_t1_1l, d_y_t2, d_y_t4, d_y_t8;
    CHECK_OK(dev.alloc_device(P_max * I * 2u, &d_mid_bf));
    CHECK_OK(dev.alloc_device(P_max * I, &d_mid_a8_ref));
    CHECK_OK(dev.alloc_device(P_max * num_blks_i * 4u, &d_mid_sc_ref));
    CHECK_OK(dev.alloc_device(P_max * 4u, &d_mid_ws_ref));
    CHECK_OK(dev.alloc_device(P_max * I, &d_mid_a8_1));
    CHECK_OK(dev.alloc_device(P_max * num_blks_i * 4u, &d_mid_sc_1));
    CHECK_OK(dev.alloc_device(P_max * 4u, &d_mid_ws_1));
    CHECK_OK(dev.alloc_device(P_max * I, &d_mid_a8_b));
    CHECK_OK(dev.alloc_device(P_max * num_blks_i * 4u, &d_mid_sc_b));
    CHECK_OK(dev.alloc_device(P_max * 4u, &d_mid_ws_b));
    CHECK_OK(dev.alloc_device(T_max * Is * 2u, &d_sh_mid_ref));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_sh_sg_ref));
    CHECK_OK(dev.alloc_device(T_max * Is * 2u, &d_sh_mid_1));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_sh_sg_1));
    CHECK_OK(dev.alloc_device(T_max * Is * 2u, &d_sh_mid_b));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_sh_sg_b));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_rt_ref));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_ref));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_t1_def));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_t1_1l));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_t2));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_t4));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_t8));

    const uint32_t os13_words = (2u * I + 31u) >> 5;
    const uint32_t os2_words  = (H + 31u) >> 5;
    const uint32_t sin2_words = (I + 31u) >> 5;
    const float    u_fq5      = fitq2_code_spec(Fitq2CodeType::FQ5)->default_unit;
    const float    u_fq6      = fitq2_code_spec(Fitq2CodeType::FQ6)->default_unit;

    for (int suite = 0; suite < 2; ++suite) {
        std::vector<uint32_t>        w13_slab, w2_slab;
        std::vector<Fitq2ExpertDesc> h_d13(E), h_d2(E);
        std::vector<float>           h_sr13(E * 2u * I), h_sr2(E * H);
        std::vector<uint32_t>        h_os13(E * os13_words), h_os2(E * os2_words), h_sin2(E * sin2_words);
        uint32_t mask13 = 0u, mask2 = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const auto c13 = suites_w13[suite][e];
            const auto c2  = suites_w2[suite][e];
            mask13 |= (1u << static_cast<uint8_t>(c13));
            mask2  |= (1u << static_cast<uint8_t>(c2));

            auto s13 = make_packed_matrix_input_major(c13, 2u * I, H, rng);
            h_d13[e].payload_offset_u32 = w13_slab.size();
            h_d13[e].unit               = fitq2_code_spec(c13)->default_unit;
            h_d13[e].code_type          = static_cast<uint8_t>(c13);
            w13_slab.insert(w13_slab.end(), s13.begin(), s13.end());

            auto s2 = make_packed_matrix_input_major(c2, H, I, rng);
            h_d2[e].payload_offset_u32 = w2_slab.size();
            h_d2[e].unit               = fitq2_code_spec(c2)->default_unit;
            h_d2[e].code_type          = static_cast<uint8_t>(c2);
            w2_slab.insert(w2_slab.end(), s2.begin(), s2.end());

            auto sr13 = make_random_srow(2u * I, rng);
            auto sr2  = make_random_srow(H, rng);
            std::memcpy(h_sr13.data() + e * 2u * I, sr13.data(), 2u * I * 4u);
            std::memcpy(h_sr2.data() + e * H, sr2.data(), H * 4u);

            auto o13 = make_random_signs(2u * I, rng);
            auto o2  = make_random_signs(H, rng);
            auto si2 = make_random_signs(I, rng);
            std::memcpy(h_os13.data() + e * os13_words, o13.data(), os13_words * 4u);
            std::memcpy(h_os2.data() + e * os2_words, o2.data(), os2_words * 4u);
            std::memcpy(h_sin2.data() + e * sin2_words, si2.data(), sin2_words * 4u);
        }

        DeviceBuffer d_w13_slab, d_w2_slab, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2;
        CHECK_OK(dev.alloc_device(w13_slab.size() * 4u, &d_w13_slab));
        CHECK_OK(dev.alloc_device(w2_slab.size() * 4u, &d_w2_slab));
        CHECK_OK(dev.alloc_device(h_d13.size() * sizeof(Fitq2ExpertDesc), &d_d13));
        CHECK_OK(dev.alloc_device(h_d2.size() * sizeof(Fitq2ExpertDesc), &d_d2));
        CHECK_OK(dev.alloc_device(h_sr13.size() * 4u, &d_sr13));
        CHECK_OK(dev.alloc_device(h_sr2.size() * 4u, &d_sr2));
        CHECK_OK(dev.alloc_device(h_os13.size() * 4u, &d_os13));
        CHECK_OK(dev.alloc_device(h_os2.size() * 4u, &d_os2));
        CHECK_OK(dev.alloc_device(h_sin2.size() * 4u, &d_sin2));
        CHECK_OK(st.upload_sync(w13_slab.data(), d_w13_slab.view(), d_w13_slab.size()));
        CHECK_OK(st.upload_sync(w2_slab.data(), d_w2_slab.view(), d_w2_slab.size()));
        CHECK_OK(st.upload_sync(h_d13.data(), d_d13.view(), d_d13.size()));
        CHECK_OK(st.upload_sync(h_d2.data(), d_d2.view(), d_d2.size()));
        CHECK_OK(st.upload_sync(h_sr13.data(), d_sr13.view(), d_sr13.size()));
        CHECK_OK(st.upload_sync(h_sr2.data(), d_sr2.view(), d_sr2.size()));
        CHECK_OK(st.upload_sync(h_os13.data(), d_os13.view(), d_os13.size()));
        CHECK_OK(st.upload_sync(h_os2.data(), d_os2.view(), d_os2.size()));
        CHECK_OK(st.upload_sync(h_sin2.data(), d_sin2.view(), d_sin2.size()));

        // Shared modes: 0 = none (routed-only), 1 = Packed fq5/fq6, 2 = Plain8
        const int num_sh_modes = (suite == 0) ? 3 : 2;
        for (int sh_mode = 0; sh_mode < num_sh_modes; ++sh_mode) {
            for (int f32_i = 0; f32_i < 2; ++f32_i) {
                const bool   out_is_f32 = (f32_i != 0);
                const size_t elem_sz    = out_is_f32 ? sizeof(float) : sizeof(uint16_t);

                auto make_sh = [&](uint32_t t0, void* mid_ptr, void* sg_ptr, const void* rt_ptr, void* out_ptr) {
                    Fitq2SharedMlpArgs sp{};
                    sp.x_bf16        = static_cast<const uint8_t*>(d_x.dev_ptr()) + size_t(t0) * H * 2u;
                    sp.a_i8          = static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(t0) * H;
                    sp.scale_blk_f32 = static_cast<const float*>(d_sc.dev_ptr()) + size_t(t0) * num_blks_h;
                    sp.wsuma_f32     = static_cast<const float*>(d_ws.dev_ptr()) + t0;
                    sp.gate_srow_f32 = d_sh_sri.dev_ptr();
                    sp.up_srow_f32   = d_sh_sri.dev_ptr();
                    sp.down_srow_f32 = d_sh_srh.dev_ptr();
                    sp.down_sign_in  = d_sh_dsin.dev_ptr();
                    sp.down_rot_in   = 128u;
                    sp.gate_inp_bf16 = d_ginp.dev_ptr();
                    sp.mid_bf16      = static_cast<uint8_t*>(mid_ptr) + size_t(t0) * Is * 2u;
                    sp.sg_f32        = static_cast<float*>(sg_ptr) + t0;
                    sp.splitk_ws     = d_dense_sk.dev_ptr();
                    sp.splitk_bytes  = d_dense_sk.size();
                    sp.rt_f32        = rt_ptr;
                    sp.out           = out_ptr;
                    sp.Is            = Is;
                    sp.a8_block_size = 128u;
                    sp.out_is_f32    = out_is_f32;
                    if (sh_mode == 1) { // Packed fq5 gate/up + fq6 down, rot_out=128
                        sp.gate_payload = d_sh_wg_p5.dev_ptr(); sp.gate_osigns = d_sh_osi.dev_ptr();
                        sp.gate_kind = FitqStorageKind::Packed; sp.gate_code = Fitq2CodeType::FQ5;
                        sp.gate_unit = u_fq5; sp.gate_rot_out = 128u;
                        sp.up_payload = d_sh_wu_p5.dev_ptr(); sp.up_osigns = d_sh_osi.dev_ptr();
                        sp.up_kind = FitqStorageKind::Packed; sp.up_code = Fitq2CodeType::FQ5;
                        sp.up_unit = u_fq5; sp.up_rot_out = 128u;
                        sp.down_payload = d_sh_wd_p6.dev_ptr(); sp.down_osigns = d_sh_osh.dev_ptr();
                        sp.down_kind = FitqStorageKind::Packed; sp.down_code = Fitq2CodeType::FQ6;
                        sp.down_unit = u_fq6; sp.down_rot_out = 128u;
                    } else { // Plain8 gate/up/down, rot_out=1 on down & 128 on gate/up
                        sp.gate_payload = d_sh_wg_p8.dev_ptr(); sp.gate_osigns = d_sh_osi.dev_ptr();
                        sp.gate_kind = FitqStorageKind::Plain8; sp.gate_code = Fitq2CodeType::FQ4;
                        sp.gate_unit = 1.0f; sp.gate_rot_out = 128u;
                        sp.up_payload = d_sh_wu_p8.dev_ptr(); sp.up_osigns = d_sh_osi.dev_ptr();
                        sp.up_kind = FitqStorageKind::Plain8; sp.up_code = Fitq2CodeType::FQ4;
                        sp.up_unit = 1.0f; sp.up_rot_out = 128u;
                        sp.down_payload = d_sh_wd_p8.dev_ptr(); sp.down_osigns = nullptr;
                        sp.down_kind = FitqStorageKind::Plain8; sp.down_code = Fitq2CodeType::FQ4;
                        sp.down_unit = 1.0f; sp.down_rot_out = 1u;
                    }
                    return sp;
                };

                Fitq2MoeParams p13{};
                p13.num_experts = E; p13.topk = topk; p13.hidden_size = H; p13.inter_size = I;
                p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
                p13.activation = FitqMoeActivation::SiluSwiglu;
                p13.code_mask  = mask13;
                Fitq2MoeParams p2 = p13;
                p2.code_mask = mask2;

                // --- Reference run (`T = 8`): existing `fitq2_simt.hip` kernels ---
                p13.num_rows = T_max;
                p2.num_rows  = T_max;
                launch_fitq2_moe_w13_het_a8_simt(
                    st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                    d_eids.dev_ptr(), d_ewts.dev_ptr(),
                    d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_d13.dev_ptr()),
                    d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u,
                    d_mid_bf.dev_ptr(), d_mid_a8_ref.dev_ptr(), d_mid_sc_ref.dev_ptr(), d_mid_ws_ref.dev_ptr(),
                    p13, d_moe_sk.dev_ptr(), d_moe_sk.size(), nullptr);
                launch_fitq2_moe_w2_het_a8_simt_combine(
                    st.native_handle(), d_mid_a8_ref.dev_ptr(), d_mid_sc_ref.dev_ptr(), d_mid_ws_ref.dev_ptr(),
                    d_eids.dev_ptr(), d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr()),
                    d_sr2.dev_ptr(), d_os2.dev_ptr(),
                    (sh_mode == 0) ? d_y_ref.dev_ptr() : d_rt_ref.dev_ptr(),
                    (sh_mode == 0) ? out_is_f32 : true,
                    p2, d_moe_sk.dev_ptr(), d_moe_sk.size(), nullptr);
                if (sh_mode != 0) {
                    Fitq2SharedMlpArgs sp_ref = make_sh(0u, d_sh_mid_ref.dev_ptr(), d_sh_sg_ref.dev_ptr(),
                                                        d_rt_ref.dev_ptr(), d_y_ref.dev_ptr());
                    CHECK(launch_fitq2_shared_mlp_add_simt(st.native_handle(), sp_ref, T_max, H),
                          "reference launch_fitq2_shared_mlp_add_simt failed");
                }

                // Helper to run our new P31 Stage 1 + Stage 2 for a contiguous slice `[t0, t0 + ct)`
                auto run_p31 = [&](uint32_t t0, uint32_t ct, void* ma8, void* msc, void* mws,
                                   void* sh_mid, void* sh_sg, void* y_dst, void* ws_ptr, uint64_t ws_sz) {
                    p13.num_rows = ct;
                    p2.num_rows  = ct;
                    Fitq2SharedMlpArgs sp{};
                    const Fitq2SharedMlpArgs* sp_ptr = nullptr;
                    if (sh_mode != 0) {
                        sp     = make_sh(t0, sh_mid, sh_sg, nullptr, nullptr);
                        sp_ptr = &sp;
                    }
                    const uint32_t p0 = t0 * topk;
                    const bool ok1 = launch_fitq2_moe_w13_dec_unified(
                        st.native_handle(),
                        static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(t0) * H,
                        static_cast<const float*>(d_sc.dev_ptr()) + size_t(t0) * num_blks_h,
                        static_cast<const float*>(d_ws.dev_ptr()) + t0,
                        static_cast<const int32_t*>(d_eids.dev_ptr()) + p0,
                        static_cast<const float*>(d_ewts.dev_ptr()) + p0,
                        d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_d13.dev_ptr()),
                        d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u,
                        nullptr,
                        static_cast<int8_t*>(ma8) + size_t(p0) * I,
                        static_cast<float*>(msc) + size_t(p0) * num_blks_i,
                        static_cast<float*>(mws) + p0,
                        p13, ws_ptr, ws_sz, sp_ptr);
                    CHECK(ok1, "launch_fitq2_moe_w13_dec_unified returned false (suite=%d sh=%d f32=%d ct=%u)",
                          suite, sh_mode, f32_i, ct);

                    const bool ok2 = launch_fitq2_moe_w2_comb_shared_dec(
                        st.native_handle(),
                        static_cast<const int8_t*>(ma8) + size_t(p0) * I,
                        static_cast<const float*>(msc) + size_t(p0) * num_blks_i,
                        static_cast<const float*>(mws) + p0,
                        static_cast<const int32_t*>(d_eids.dev_ptr()) + p0,
                        d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr()),
                        d_sr2.dev_ptr(), d_os2.dev_ptr(),
                        static_cast<uint8_t*>(y_dst) + size_t(t0) * H * elem_sz,
                        out_is_f32, p2, ws_ptr, ws_sz, sp_ptr);
                    CHECK(ok2, "launch_fitq2_moe_w2_comb_shared_dec returned false (suite=%d sh=%d f32=%d ct=%u)",
                          suite, sh_mode, f32_i, ct);
                };

                fitq2_p31_moe_reset_counters_for_test();
                fitq2_p31_moe_set_dec_override_for_test(1);

                // (a) `T = 1` sequential with default thresholds (`sk_max_t=2, comb_min_t=2` -> 64-CU 2-launch paths)
                fitq2_p31_moe_set_w13_sk_max_t_override_for_test(2);
                fitq2_p31_moe_set_w2_comb_min_t_override_for_test(2);
                for (uint32_t t = 0u; t < T_max; ++t) {
                    run_p31(t, 1u, d_mid_a8_1.dev_ptr(), d_mid_sc_1.dev_ptr(), d_mid_ws_1.dev_ptr(),
                            d_sh_mid_1.dev_ptr(), d_sh_sg_1.dev_ptr(), d_y_t1_def.dev_ptr(),
                            d_moe_sk.dev_ptr(), d_moe_sk.size());
                }
                const auto c_t1 = fitq2_p31_moe_counters();
                CHECK(c_t1.w13_sk_fast == T_max && c_t1.w2_p1p2_fast == T_max,
                      "Expected T=1 default to take 2-launch fast paths");

                // (b) `T = 1` sequential forced to 1-launch ZERO-workspace paths (`sk_max_t=0, comb_min_t=1`)
                fitq2_p31_moe_set_w13_sk_max_t_override_for_test(0);
                fitq2_p31_moe_set_w2_comb_min_t_override_for_test(1);
                for (uint32_t t = 0u; t < T_max; ++t) {
                    run_p31(t, 1u, d_mid_a8_b.dev_ptr(), d_mid_sc_b.dev_ptr(), d_mid_ws_b.dev_ptr(),
                            d_sh_mid_b.dev_ptr(), d_sh_sg_b.dev_ptr(), d_y_t1_1l.dev_ptr(), nullptr, 0u);
                }

                // (c) Batched `T = 2` (default thresholds: w13=2-launch, w2=1-launch comb)
                fitq2_p31_moe_set_w13_sk_max_t_override_for_test(2);
                fitq2_p31_moe_set_w2_comb_min_t_override_for_test(2);
                for (uint32_t t = 0u; t < T_max; t += 2u) {
                    run_p31(t, 2u, d_mid_a8_b.dev_ptr(), d_mid_sc_b.dev_ptr(), d_mid_ws_b.dev_ptr(),
                            d_sh_mid_b.dev_ptr(), d_sh_sg_b.dev_ptr(), d_y_t2.dev_ptr(),
                            d_moe_sk.dev_ptr(), d_moe_sk.size());
                }

                // (d) Batched `T = 4` (1-launch unified w13 + WMMA dedup + 1-launch zero-atomic w2 comb)
                for (uint32_t t = 0u; t < T_max; t += 4u) {
                    run_p31(t, 4u, d_mid_a8_b.dev_ptr(), d_mid_sc_b.dev_ptr(), d_mid_ws_b.dev_ptr(),
                            d_sh_mid_b.dev_ptr(), d_sh_sg_b.dev_ptr(), d_y_t4.dev_ptr(), nullptr, 0u);
                }

                // (e) Batched `T = 8` (1-launch unified w13 with up to 8-row WMMA dedup + 1-launch zero-atomic w2 comb)
                run_p31(0u, T_max, d_mid_a8_b.dev_ptr(), d_mid_sc_b.dev_ptr(), d_mid_ws_b.dev_ptr(),
                        d_sh_mid_b.dev_ptr(), d_sh_sg_b.dev_ptr(), d_y_t8.dev_ptr(), nullptr, 0u);

                const auto c_all = fitq2_p31_moe_counters();
                CHECK(c_all.w13_unified >= 3u && c_all.w2_comb >= 7u,
                      "Expected unified w13 & zero-atomic w2 comb counters to advance");
                if (sh_mode != 0) {
                    CHECK(c_all.w13_unified_shared >= 3u && c_all.w2_comb_shared >= 7u &&
                          c_all.w13_sk_fast_shared >= T_max && c_all.w2_p1p2_shared >= T_max,
                          "Expected shared counters to match launched shared calls");
                }
                CHECK_OK(st.synchronize());

                const size_t y_bytes = static_cast<size_t>(T_max) * H * elem_sz;
                std::vector<uint8_t> hy_ref(y_bytes), hy_1d(y_bytes), hy_1l(y_bytes);
                std::vector<uint8_t> hy_2(y_bytes), hy_4(y_bytes), hy_8(y_bytes);
                CHECK_OK(st.download_sync(d_y_ref.view(0, y_bytes), hy_ref.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_t1_def.view(0, y_bytes), hy_1d.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_t1_1l.view(0, y_bytes), hy_1l.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_t2.view(0, y_bytes), hy_2.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_t4.view(0, y_bytes), hy_4.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_t8.view(0, y_bytes), hy_8.data(), y_bytes));

                // 0-bit-diff `rows_exact`: ALL T = 1(2L) == 1(1L) == 2 == 4 == 8!
                CHECK(std::memcmp(hy_1d.data(), hy_1l.data(), y_bytes) == 0,
                      "P31 MoE 2-launch != 1-launch at T=1 (suite=%d sh=%d f32=%d)", suite, sh_mode, f32_i);
                CHECK(std::memcmp(hy_1d.data(), hy_2.data(), y_bytes) == 0,
                      "P31 MoE rows_exact T=1 != T=2 (suite=%d sh=%d f32=%d)", suite, sh_mode, f32_i);
                CHECK(std::memcmp(hy_1d.data(), hy_4.data(), y_bytes) == 0,
                      "P31 MoE rows_exact T=1 != T=4 (suite=%d sh=%d f32=%d)", suite, sh_mode, f32_i);
                CHECK(std::memcmp(hy_1d.data(), hy_8.data(), y_bytes) == 0,
                      "P31 MoE rows_exact T=1 != T=8 (suite=%d sh=%d f32=%d)", suite, sh_mode, f32_i);

                // Stage 1 intermediate `mid_a8 / mid_scale_blk / mid_wsuma` 0-bit-diff vs existing `w13_het_a8_simt`!
                std::vector<int8_t> hm_ref(P_max * I), hm_1(P_max * I), hm_8(P_max * I);
                std::vector<float>  hs_ref(P_max * num_blks_i), hs_8(P_max * num_blks_i);
                std::vector<float>  hw_ref(P_max), hw_8(P_max);
                CHECK_OK(st.download_sync(d_mid_a8_ref.view(), hm_ref.data(), hm_ref.size()));
                CHECK_OK(st.download_sync(d_mid_a8_1.view(), hm_1.data(), hm_1.size()));
                CHECK_OK(st.download_sync(d_mid_a8_b.view(), hm_8.data(), hm_8.size()));
                CHECK_OK(st.download_sync(d_mid_sc_ref.view(), hs_ref.data(), hs_ref.size() * 4u));
                CHECK_OK(st.download_sync(d_mid_sc_b.view(), hs_8.data(), hs_8.size() * 4u));
                CHECK_OK(st.download_sync(d_mid_ws_ref.view(), hw_ref.data(), hw_ref.size() * 4u));
                CHECK_OK(st.download_sync(d_mid_ws_b.view(), hw_8.data(), hw_8.size() * 4u));

                CHECK(hm_1 == hm_8, "P31 w13 mid_a8 T=1 != T=8 (suite=%d sh=%d)", suite, sh_mode);
                CHECK(hm_ref == hm_8, "P31 w13 mid_a8 != legacy w13_het_a8_simt (suite=%d sh=%d)", suite, sh_mode);
                CHECK(std::memcmp(hs_ref.data(), hs_8.data(), hs_ref.size() * 4u) == 0,
                      "P31 w13 mid_scale_blk != legacy (suite=%d sh=%d)", suite, sh_mode);
                CHECK(std::memcmp(hw_ref.data(), hw_8.data(), hw_ref.size() * 4u) == 0,
                      "P31 w13 mid_wsuma != legacy (suite=%d sh=%d)", suite, sh_mode);

                // Final `y_out` parity vs existing reference!
                if (sh_mode == 0) {
                    // Routed-only is 100% 0-bit-diff vs legacy `w13 + w2_combine`!
                    CHECK(std::memcmp(hy_ref.data(), hy_8.data(), y_bytes) == 0,
                          "P31 routed-only y_out != legacy 0-bit-diff (suite=%d f32=%d)", suite, f32_i);
                } else {
                    // Shared `sg_f32` is 0-bit-diff; `y_out` differs only by 4-split vs 16-split FP32 add order (~1e-6).
                    std::vector<float> hsg_ref(T_max), hsg_1(T_max), hsg_8(T_max);
                    CHECK_OK(st.download_sync(d_sh_sg_ref.view(), hsg_ref.data(), T_max * 4u));
                    CHECK_OK(st.download_sync(d_sh_sg_1.view(), hsg_1.data(), T_max * 4u));
                    CHECK_OK(st.download_sync(d_sh_sg_b.view(), hsg_8.data(), T_max * 4u));
                    CHECK(std::memcmp(hsg_ref.data(), hsg_1.data(), T_max * 4u) == 0 &&
                          std::memcmp(hsg_1.data(), hsg_8.data(), T_max * 4u) == 0,
                          "P31 shared sg_f32 mismatch (suite=%d sh=%d)", suite, sh_mode);

                    float max_abs = 0.0f;
                    float max_ref = 1e-6f;
                    for (size_t i = 0; i < static_cast<size_t>(T_max) * H; ++i) {
                        float rv = 0.0f, gv = 0.0f;
                        if (out_is_f32) {
                            std::memcpy(&rv, hy_ref.data() + i * 4u, 4u);
                            std::memcpy(&gv, hy_8.data() + i * 4u, 4u);
                        } else {
                            uint16_t rb = 0u, gb = 0u;
                            std::memcpy(&rb, hy_ref.data() + i * 2u, 2u);
                            std::memcpy(&gb, hy_8.data() + i * 2u, 2u);
                            rv = host_bf16_to_f32(rb);
                            gv = host_bf16_to_f32(gb);
                        }
                        CHECK(std::isfinite(gv), "P31 MoE non-finite output (suite=%d sh=%d f32=%d idx=%zu)",
                              suite, sh_mode, f32_i, i);
                        max_abs = std::max(max_abs, std::fabs(gv - rv));
                        max_ref = std::max(max_ref, std::fabs(rv));
                    }
                    const float tol = out_is_f32 ? (5e-5f * max_ref + 1e-5f) : (1e-2f * max_ref + 1e-3f);
                    CHECK(max_abs <= tol,
                          "P31 MoE+shared parity FAIL (suite=%d sh=%d f32=%d): max_abs=%.6g max_ref=%.6g tol=%.6g",
                          suite, sh_mode, f32_i, max_abs, max_ref, tol);
                }
            }
        }
    }

    std::printf("  [PASS] FITQ 2.0 P31 Decode MoE + Shared (H=2048, I=256, Is=256, topk=8, E=16, "
                "hot+cold, Packed+Plain8, F32+BF16, rows_exact 0-bit-diff T=1==2==4==8)\n");
}
