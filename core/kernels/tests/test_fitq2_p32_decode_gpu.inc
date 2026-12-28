// core/kernels/tests/test_fitq2_p32_decode_gpu.inc — GPU Property Tests for Phase 32 FITQ 2.0 Decode & P2P Fusion
//
// NOT a standalone TU. `#include`d inside the anonymous namespace of `core/kernels/tests/test_fitq2_kernels_gpu.cpp`
// right before the closing `} // namespace`, and invoked in `main()` via `if (g_failures == 0) test_fitq2_p32_decode(*dev);`.
// Closes/reopens the anonymous namespace once to include `fitq2_p32_decode.hpp` & `fitq2_p31_moe.hpp` at namespace scope.
//
// Coverage (exact Qwen4 TP=2 hot shapes `H=2048, I=256, Is=256, topk=8, E=16, hc=4`):
//   1. Env gates, test overrides, counter accounting, scratch layout, and eligibility rejections.
//   2. Lever B (`launch_fitq2_p32_moe_w13_t1_1launch`): 0-bit-diff vs `fitq2_p31_moe` across T=1,2, hot+cold codes,
//      routed-only / Packed / Plain8 shared, `rows_exact` T=1==T=2, and counter-tail self-reset == 0.
//   3. Lever A (`launch_fitq2_p32_moe_w2_dedup_dec`): 0-bit-diff vs `fitq2_p31_moe` across T=1,2,4,8 with heavy
//      cross-token expert collisions (rows=1..8 exercising SIMT + WMMA dedup + 1-read WMMA shared_down), hot+cold,
//      routed-only / Packed / Plain8 shared, F32+BF16 out, and `rows_exact` T=1==T=2==T=4==T=8.
//   4. Lever C1 (`launch_fitq2_p32_w2_p2p_hc_write_norm` & `launch_fitq2_p32_w2_p2p_hc_write`, loopback P2P):
//      0-bit-diff `h` and `hn` vs `w2_comb_shared_dec` + `launch_p2p_allreduce_hc_write{_norm}` across T=1,2,4,8
//      (G=2 and G=1), `round_bf16=false/true`, `wire_bf16=false/true`, routed+shared, `done_buf` zeroing, `l2_warm`,
//      and `rows_exact` T=1==T=4==T=8.
//   5. Lever C2 (`launch_fitq2_p32_dense_p2p_dec`, loopback P2P):
//      0-bit-diff `h` and `hn` vs `launch_fitq2_p31_dense_dec` + `launch_p2p_allreduce_hc_write_norm` across
//      Plain8 / FQ4 / FQ6 / cold FQ3, M=1,2,4,8 (SimtM1 / SimtSmallM / Wmma), `wire_bf16=false/true`, `done_buf`,
//      `l2_warm`, `norm_counter` self-reset == 0, `rows_exact` M=1==2==4==8, and live-state P2P interleaving!

} // namespace
#include "fitq2_p31_moe.hpp"
#include "fitq2_p32_decode.hpp"
namespace {

namespace fitq2_p32_test {

struct OverrideGuard {
    OverrideGuard() = default;
    ~OverrideGuard() {
        fitq2_p32_set_w2_dedup_override_for_test(-1);
        fitq2_p32_set_w13_t1_override_for_test(-1);
        fitq2_p32_set_w13_t1_max_t_override_for_test(-1);
        fitq2_p32_set_w2_p2p_override_for_test(-1);
        fitq2_p32_set_dense_p2p_override_for_test(-1);
        fitq2_p31_moe_set_dec_override_for_test(-1);
        fitq2_p31_dense_set_dec_override_for_test(-1);
    }
    OverrideGuard(const OverrideGuard&)            = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
};

std::vector<uint8_t> make_random_plain8_p32(uint32_t N, uint32_t K, uint32_t& rng) {
    std::vector<uint8_t> out(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
    }
    return out;
}

std::vector<float> make_random_f32_p32(size_t n, float scale, uint32_t& rng) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const float u = static_cast<float>(static_cast<int32_t>(xorshift32(rng) & 0xFFFFu) - 32768) / 32768.0f;
        out[i] = u * scale;
    }
    return out;
}

} // namespace fitq2_p32_test

void test_fitq2_p32_decode(HipDevice& dev) {
    fitq2_p32_test::OverrideGuard guard;
    HipStream& st  = dev.compute_stream();
    uint32_t   rng = 0xF2320001u;

    // ------------------------------------------------------------------------
    // 1. Gates, overrides, layout & eligibility checks
    // ------------------------------------------------------------------------
    {
        fitq2_p32_decode_reset_counters_for_test();
        fitq2_p32_set_w2_dedup_override_for_test(0);
        fitq2_p32_set_w13_t1_override_for_test(0);
        fitq2_p32_set_w2_p2p_override_for_test(0);
        fitq2_p32_set_dense_p2p_override_for_test(0);
        CHECK(!fitq2_p32_w2_dedup_enabled(), "P32 w2_dedup override=0 must disable");
        CHECK(!fitq2_p32_w13_t1_enabled(), "P32 w13_t1 override=0 must disable");
        CHECK(!fitq2_p32_w2_p2p_enabled(), "P32 w2_p2p override=0 must disable");
        CHECK(!fitq2_p32_dense_p2p_enabled(), "P32 dense_p2p override=0 must disable");

        Fitq2MoeParams mp{};
        mp.num_rows = 1u; mp.num_experts = 16u; mp.topk = 8u;
        mp.hidden_size = 2048u; mp.inter_size = 256u;
        mp.rot_in = 128u; mp.rot_out = 128u; mp.a8_block_size = 128u;
        CHECK(!fitq2_p32_moe_w13_t1_1launch_eligible(mp, 128u, nullptr), "w13_t1 must be false when gate=0");
        CHECK(!fitq2_p32_moe_w2_dedup_dec_eligible(mp, nullptr), "w2_dedup must be false when gate=0");

        fitq2_p32_set_w2_dedup_override_for_test(1);
        fitq2_p32_set_w13_t1_override_for_test(1);
        fitq2_p32_set_w13_t1_max_t_override_for_test(2);
        fitq2_p32_set_w2_p2p_override_for_test(1);
        fitq2_p32_set_dense_p2p_override_for_test(1);
        CHECK(fitq2_p32_w13_t1_max_t() == 2u, "w13_t1_max_t override=2 failed");
        CHECK(fitq2_p32_moe_w13_t1_1launch_eligible(mp, 128u, nullptr), "w13_t1 eligible at T=1");
        CHECK(fitq2_p32_moe_w2_dedup_dec_eligible(mp, nullptr), "w2_dedup eligible at T=1");

        Fitq2MoeParams bad = mp;
        bad.num_rows = 3u;
        CHECK(!fitq2_p32_moe_w13_t1_1launch_eligible(bad, 128u, nullptr), "w13_t1 must reject T=3");
        bad.num_rows = 9u;
        CHECK(!fitq2_p32_moe_w2_dedup_dec_eligible(bad, nullptr), "w2_dedup must reject T=9");

        const auto lo = fitq2_p32_w2_scratch_layout(8u, 8u, 2048u, true);
        CHECK(lo.y_pair_bytes == 64ULL * 2048ULL * 2ULL, "w2 scratch y_pair_bytes mismatch");
        CHECK(lo.sh_down_offset == lo.y_pair_bytes && lo.sh_down_bytes == 8ULL * 2048ULL * 4ULL,
              "w2 scratch sh_down layout mismatch");
    }

    // ------------------------------------------------------------------------
    // 2. Setup Common Qwen4 TP=2 Tensors + Loopback P2P State
    // ------------------------------------------------------------------------
    constexpr uint32_t H          = 2048u;
    constexpr uint32_t I          = 256u;
    constexpr uint32_t Is         = 256u;
    constexpr uint32_t E          = 16u;
    constexpr uint32_t topk       = 8u;
    constexpr uint32_t hc         = 4u;
    constexpr uint32_t T_max      = 8u;
    constexpr uint32_t num_blks_h = H / 128u;
    constexpr uint32_t num_blks_i = I / 128u;
    constexpr uint32_t P_max      = T_max * topk;
    constexpr float    kEps       = 1e-6f;

    k_p2p::P2PAllReduceState p2p{};
    CHECK_OK(k_p2p::p2p_allreduce_create(dev, /*rank=*/0, uint64_t(T_max) * H * 4u, /*num_blocks=*/1u, &p2p));
    CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(p2p));
    p2p.spin_limit = 2000000ULL;

    const auto h_x_bf16  = make_random_bf16(static_cast<size_t>(T_max) * H, 1.0f, rng);
    const auto h_sig_in  = make_random_signs(H, rng);
    const auto h_ginp    = make_random_bf16(H, 0.25f, rng);
    const auto h_sh_dsin = make_random_signs(Is, rng);
    const auto h_sh_osi  = make_random_signs(Is, rng);
    const auto h_sh_osh  = make_random_signs(H, rng);
    const auto h_sh_sri  = make_random_srow(Is, rng);
    const auto h_sh_srh  = make_random_srow(H, rng);
    const auto h_h_init  = make_random_bf16(static_cast<size_t>(T_max) * hc * H, 0.75f, rng);
    const auto h_inj     = fitq2_p32_test::make_random_f32_p32(static_cast<size_t>(T_max) * hc, 0.5f, rng);
    const auto h_norm_w  = make_random_bf16(static_cast<size_t>(hc) * H, 0.25f, rng);

    const auto h_sh_wg_p5 = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, H, rng);
    const auto h_sh_wu_p5 = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, H, rng);
    const auto h_sh_wd_p6 = make_packed_matrix_input_major(Fitq2CodeType::FQ6, H, Is, rng);
    const auto h_sh_wg_p8 = fitq2_p32_test::make_random_plain8_p32(Is, H, rng);
    const auto h_sh_wu_p8 = fitq2_p32_test::make_random_plain8_p32(Is, H, rng);
    const auto h_sh_wd_p8 = fitq2_p32_test::make_random_plain8_p32(H, Is, rng);

    // Rich collision routing table (rows = 1, 2, 3, 4, 6, 8 inside T=8!)
    std::vector<int32_t> h_eids(P_max);
    std::vector<float>   h_ewts(P_max);
    const int32_t fixed_routes[T_max][topk] = {
        { 0,  1,  2,  3,  4,  5,  6,  7},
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

    DeviceBuffer d_x, d_sig_in, d_a8, d_sc, d_ws, d_eids, d_ewts;
    DeviceBuffer d_ginp, d_sh_dsin, d_sh_osi, d_sh_osh, d_sh_sri, d_sh_srh;
    DeviceBuffer d_sh_wg_p5, d_sh_wu_p5, d_sh_wd_p6, d_sh_wg_p8, d_sh_wu_p8, d_sh_wd_p8;
    DeviceBuffer d_moe_sk, d_counter_ws, d_h_ref, d_h_p32, d_inj, d_norm_w, d_hn_ref, d_hn_p32, d_done, d_warm;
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
    CHECK_OK(dev.alloc_device(kFitqDenseSplitkScratchBytes, &d_counter_ws));
    CHECK_OK(dev.alloc_device(h_h_init.size() * 2u, &d_h_ref));
    CHECK_OK(dev.alloc_device(h_h_init.size() * 2u, &d_h_p32));
    CHECK_OK(dev.alloc_device(h_inj.size() * 4u, &d_inj));
    CHECK_OK(dev.alloc_device(h_norm_w.size() * 2u, &d_norm_w));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * hc * H * 4u, &d_hn_ref));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * hc * H * 4u, &d_hn_p32));
    CHECK_OK(dev.alloc_device(k_p2p::kP2PDoneBytes, &d_done));
    CHECK_OK(dev.alloc_device(64ULL << 10, &d_warm));

    CHECK_OK(st.memset_async(d_counter_ws.view(), 0u, d_counter_ws.size()));
    CHECK_OK(st.memset_async(d_warm.view(), 0x5Au, d_warm.size()));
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
    CHECK_OK(st.upload_sync(h_inj.data(), d_inj.view(), d_inj.size()));
    CHECK_OK(st.upload_sync(h_norm_w.data(), d_norm_w.view(), d_norm_w.size()));

    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sig_in.dev_ptr(),
                                      d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                      T_max, H, 128u, 128u);
    CHECK_OK(st.synchronize());

    // ------------------------------------------------------------------------
    // 3. Lever B (`w13_t1_1launch`) + Lever A (`w2_dedup_dec`) + Lever C1 (`w2_p2p`)
    // ------------------------------------------------------------------------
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

    DeviceBuffer d_ma8_ref, d_msc_ref, d_mws_ref, d_ma8_1, d_msc_1, d_mws_1, d_ma8_2, d_msc_2, d_mws_2;
    DeviceBuffer d_sh_mid_ref, d_sh_sg_ref, d_sh_mid_1, d_sh_sg_1, d_sh_mid_2, d_sh_sg_2;
    DeviceBuffer d_y_ref, d_y_1, d_y_2, d_y_4, d_y_8;
    CHECK_OK(dev.alloc_device(P_max * I, &d_ma8_ref));
    CHECK_OK(dev.alloc_device(P_max * num_blks_i * 4u, &d_msc_ref));
    CHECK_OK(dev.alloc_device(P_max * 4u, &d_mws_ref));
    CHECK_OK(dev.alloc_device(P_max * I, &d_ma8_1));
    CHECK_OK(dev.alloc_device(P_max * num_blks_i * 4u, &d_msc_1));
    CHECK_OK(dev.alloc_device(P_max * 4u, &d_mws_1));
    CHECK_OK(dev.alloc_device(P_max * I, &d_ma8_2));
    CHECK_OK(dev.alloc_device(P_max * num_blks_i * 4u, &d_msc_2));
    CHECK_OK(dev.alloc_device(P_max * 4u, &d_mws_2));
    CHECK_OK(dev.alloc_device(T_max * Is * 2u, &d_sh_mid_ref));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_sh_sg_ref));
    CHECK_OK(dev.alloc_device(T_max * Is * 2u, &d_sh_mid_1));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_sh_sg_1));
    CHECK_OK(dev.alloc_device(T_max * Is * 2u, &d_sh_mid_2));
    CHECK_OK(dev.alloc_device(T_max * 4u, &d_sh_sg_2));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_ref));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_1));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_2));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_4));
    CHECK_OK(dev.alloc_device(T_max * H * 4u, &d_y_8));

    const uint32_t os13_words = (2u * I + 31u) >> 5;
    const uint32_t os2_words  = (H + 31u) >> 5;
    const uint32_t sin2_words = (I + 31u) >> 5;
    const float    u_fq5      = fitq2_code_spec(Fitq2CodeType::FQ5)->default_unit;
    const float    u_fq6      = fitq2_code_spec(Fitq2CodeType::FQ6)->default_unit;

    fitq2_p31_moe_set_dec_override_for_test(1);
    fitq2_p32_decode_reset_counters_for_test();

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

        const int num_sh = (suite == 0) ? 3 : 2; // 0=none, 1=Packed fq5/fq6, 2=Plain8
        for (int sh_mode = 0; sh_mode < num_sh; ++sh_mode) {
            auto make_sh = [&](uint32_t t0, void* mid_ptr, void* sg_ptr) {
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
                sp.Is            = Is;
                sp.a8_block_size = 128u;
                if (sh_mode == 1) {
                    sp.gate_payload = d_sh_wg_p5.dev_ptr(); sp.gate_osigns = d_sh_osi.dev_ptr();
                    sp.gate_kind = FitqStorageKind::Packed; sp.gate_code = Fitq2CodeType::FQ5;
                    sp.gate_unit = u_fq5; sp.gate_rot_out = 128u;
                    sp.up_payload = d_sh_wu_p5.dev_ptr(); sp.up_osigns = d_sh_osi.dev_ptr();
                    sp.up_kind = FitqStorageKind::Packed; sp.up_code = Fitq2CodeType::FQ5;
                    sp.up_unit = u_fq5; sp.up_rot_out = 128u;
                    sp.down_payload = d_sh_wd_p6.dev_ptr(); sp.down_osigns = d_sh_osh.dev_ptr();
                    sp.down_kind = FitqStorageKind::Packed; sp.down_code = Fitq2CodeType::FQ6;
                    sp.down_unit = u_fq6; sp.down_rot_out = 128u;
                } else {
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

            // --- Reference Stage 1 (`fitq2_p31_moe` T=8) ---
            p13.num_rows = T_max;
            Fitq2SharedMlpArgs sp_ref{};
            const Fitq2SharedMlpArgs* sp_ref_ptr = nullptr;
            if (sh_mode != 0) {
                sp_ref     = make_sh(0u, d_sh_mid_ref.dev_ptr(), d_sh_sg_ref.dev_ptr());
                sp_ref_ptr = &sp_ref;
            }
            CHECK(launch_fitq2_moe_w13_dec_unified(
                      st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                      d_eids.dev_ptr(), d_ewts.dev_ptr(), d_w13_slab.dev_ptr(),
                      static_cast<const Fitq2ExpertDesc*>(d_d13.dev_ptr()),
                      d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u,
                      nullptr, d_ma8_ref.dev_ptr(), d_msc_ref.dev_ptr(), d_mws_ref.dev_ptr(),
                      p13, d_moe_sk.dev_ptr(), d_moe_sk.size(), sp_ref_ptr),
                  "P31 ref w13 failed");

            // --- Lever B: `launch_fitq2_p32_moe_w13_t1_1launch` at T=1 (8x) and T=2 (4x) ---
            for (uint32_t ct : {1u, 2u}) {
                void* ma8_dst = (ct == 1u) ? d_ma8_1.dev_ptr() : d_ma8_2.dev_ptr();
                void* msc_dst = (ct == 1u) ? d_msc_1.dev_ptr() : d_msc_2.dev_ptr();
                void* mws_dst = (ct == 1u) ? d_mws_1.dev_ptr() : d_mws_2.dev_ptr();
                void* shm_dst = (ct == 1u) ? d_sh_mid_1.dev_ptr() : d_sh_mid_2.dev_ptr();
                void* shs_dst = (ct == 1u) ? d_sh_sg_1.dev_ptr() : d_sh_sg_2.dev_ptr();
                for (uint32_t t0 = 0u; t0 < T_max; t0 += ct) {
                    p13.num_rows = ct;
                    Fitq2SharedMlpArgs sp_c{};
                    const Fitq2SharedMlpArgs* sp_c_ptr = nullptr;
                    if (sh_mode != 0) {
                        sp_c     = make_sh(t0, shm_dst, shs_dst);
                        sp_c_ptr = &sp_c;
                    }
                    const uint32_t pair0 = t0 * topk;
                    CHECK(launch_fitq2_p32_moe_w13_t1_1launch(
                              st.native_handle(),
                              static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(t0) * H,
                              static_cast<const float*>(d_sc.dev_ptr()) + size_t(t0) * num_blks_h,
                              static_cast<const float*>(d_ws.dev_ptr()) + t0,
                              static_cast<const int32_t*>(d_eids.dev_ptr()) + pair0,
                              static_cast<const float*>(d_ewts.dev_ptr()) + pair0,
                              d_w13_slab.dev_ptr(),
                              static_cast<const Fitq2ExpertDesc*>(d_d13.dev_ptr()),
                              d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u,
                              nullptr,
                              static_cast<int8_t*>(ma8_dst) + size_t(pair0) * I,
                              static_cast<float*>(msc_dst) + size_t(pair0) * num_blks_i,
                              static_cast<float*>(mws_dst) + pair0,
                              p13, d_counter_ws.dev_ptr(), d_counter_ws.size(), sp_c_ptr),
                          "Lever B w13_t1_1launch failed (suite=%d sh=%d ct=%u)", suite, sh_mode, ct);
                }
            }
            CHECK_OK(st.synchronize());

            // Verify 0-bit-diff Lever B vs P31 ref (and T=1 == T=2) + counter tail self-reset == 0!
            {
                std::vector<int8_t> hr(P_max * I), h1(P_max * I), h2(P_max * I);
                std::vector<float>  sr(P_max * num_blks_i), s1(P_max * num_blks_i), s2(P_max * num_blks_i);
                std::vector<float>  wr(P_max), w1(P_max), w2(P_max);
                CHECK_OK(st.download_sync(d_ma8_ref.view(), hr.data(), hr.size()));
                CHECK_OK(st.download_sync(d_ma8_1.view(), h1.data(), h1.size()));
                CHECK_OK(st.download_sync(d_ma8_2.view(), h2.data(), h2.size()));
                CHECK_OK(st.download_sync(d_msc_ref.view(), sr.data(), sr.size() * 4u));
                CHECK_OK(st.download_sync(d_msc_1.view(), s1.data(), s1.size() * 4u));
                CHECK_OK(st.download_sync(d_msc_2.view(), s2.data(), s2.size() * 4u));
                CHECK_OK(st.download_sync(d_mws_ref.view(), wr.data(), wr.size() * 4u));
                CHECK_OK(st.download_sync(d_mws_1.view(), w1.data(), w1.size() * 4u));
                CHECK_OK(st.download_sync(d_mws_2.view(), w2.data(), w2.size() * 4u));
                CHECK(hr == h1 && hr == h2, "Lever B w13 mid_a8 0-bit-diff FAIL (suite=%d sh=%d)", suite, sh_mode);
                CHECK(std::memcmp(sr.data(), s1.data(), sr.size() * 4u) == 0 &&
                      std::memcmp(sr.data(), s2.data(), sr.size() * 4u) == 0,
                      "Lever B w13 mid_scale_blk 0-bit-diff FAIL (suite=%d sh=%d)", suite, sh_mode);
                CHECK(std::memcmp(wr.data(), w1.data(), wr.size() * 4u) == 0 &&
                      std::memcmp(wr.data(), w2.data(), wr.size() * 4u) == 0,
                      "Lever B w13 mid_wsuma 0-bit-diff FAIL (suite=%d sh=%d)", suite, sh_mode);

                if (sh_mode != 0) {
                    std::vector<uint16_t> mr(T_max * Is), m1(T_max * Is), m2(T_max * Is);
                    std::vector<float>    gr(T_max), g1(T_max), g2(T_max);
                    CHECK_OK(st.download_sync(d_sh_mid_ref.view(), mr.data(), mr.size() * 2u));
                    CHECK_OK(st.download_sync(d_sh_mid_1.view(), m1.data(), m1.size() * 2u));
                    CHECK_OK(st.download_sync(d_sh_mid_2.view(), m2.data(), m2.size() * 2u));
                    CHECK_OK(st.download_sync(d_sh_sg_ref.view(), gr.data(), gr.size() * 4u));
                    CHECK_OK(st.download_sync(d_sh_sg_1.view(), g1.data(), g1.size() * 4u));
                    CHECK_OK(st.download_sync(d_sh_sg_2.view(), g2.data(), g2.size() * 4u));
                    CHECK(mr == m1 && mr == m2, "Lever B shared mid_bf16 0-bit-diff FAIL (suite=%d sh=%d)", suite, sh_mode);
                    CHECK(std::memcmp(gr.data(), g1.data(), gr.size() * 4u) == 0 &&
                          std::memcmp(gr.data(), g2.data(), gr.size() * 4u) == 0,
                          "Lever B shared sg_f32 0-bit-diff FAIL (suite=%d sh=%d)", suite, sh_mode);
                }

                std::vector<uint32_t> h_cnt(128u, 0xDEADu);
                CHECK_OK(st.download_sync(d_counter_ws.view(kFitqSplitkCounterOffset, 128u * 4u),
                                          h_cnt.data(), 128u * 4u));
                for (uint32_t i = 0u; i < 128u; ++i) {
                    CHECK(h_cnt[i] == 0u, "Lever B counter[%u]=%u not self-reset to 0!", i, h_cnt[i]);
                }
            }

            // --- Lever A: `launch_fitq2_p32_moe_w2_dedup_dec` (F32 & BF16, T=1,2,4,8) ---
            for (int f32_i = 0; f32_i < 2; ++f32_i) {
                const bool   out_is_f32 = (f32_i != 0);
                const size_t elem_sz    = out_is_f32 ? 4u : 2u;

                p2.num_rows = T_max;
                CHECK(launch_fitq2_moe_w2_comb_shared_dec(
                          st.native_handle(), d_ma8_ref.dev_ptr(), d_msc_ref.dev_ptr(), d_mws_ref.dev_ptr(),
                          d_eids.dev_ptr(), d_w2_slab.dev_ptr(),
                          static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr()),
                          d_sr2.dev_ptr(), d_os2.dev_ptr(), d_y_ref.dev_ptr(), out_is_f32, p2,
                          d_moe_sk.dev_ptr(), d_moe_sk.size(), sp_ref_ptr),
                      "P31 ref w2 failed");

                auto run_w2_dedup = [&](uint32_t ct, void* y_dst) {
                    for (uint32_t t0 = 0u; t0 < T_max; t0 += ct) {
                        p2.num_rows = ct;
                        Fitq2SharedMlpArgs sp_c{};
                        const Fitq2SharedMlpArgs* sp_c_ptr = nullptr;
                        if (sh_mode != 0) {
                            sp_c     = make_sh(t0, d_sh_mid_ref.dev_ptr(), d_sh_sg_ref.dev_ptr());
                            sp_c_ptr = &sp_c;
                        }
                        const uint32_t pair0 = t0 * topk;
                        CHECK(launch_fitq2_p32_moe_w2_dedup_dec(
                                  st.native_handle(),
                                  static_cast<const int8_t*>(d_ma8_ref.dev_ptr()) + size_t(pair0) * I,
                                  static_cast<const float*>(d_msc_ref.dev_ptr()) + size_t(pair0) * num_blks_i,
                                  static_cast<const float*>(d_mws_ref.dev_ptr()) + pair0,
                                  static_cast<const int32_t*>(d_eids.dev_ptr()) + pair0,
                                  d_w2_slab.dev_ptr(),
                                  static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr()),
                                  d_sr2.dev_ptr(), d_os2.dev_ptr(),
                                  static_cast<uint8_t*>(y_dst) + size_t(t0) * H * elem_sz,
                                  out_is_f32, p2, d_moe_sk.dev_ptr(), d_moe_sk.size(), sp_c_ptr,
                                  /*skip_p2_sum=*/false),
                              "Lever A w2_dedup failed (suite=%d sh=%d f32=%d ct=%u)", suite, sh_mode, f32_i, ct);
                    }
                };
                run_w2_dedup(1u, d_y_1.dev_ptr());
                run_w2_dedup(2u, d_y_2.dev_ptr());
                run_w2_dedup(4u, d_y_4.dev_ptr());
                run_w2_dedup(8u, d_y_8.dev_ptr());
                CHECK_OK(st.synchronize());

                const size_t y_bytes = static_cast<size_t>(T_max) * H * elem_sz;
                std::vector<uint8_t> hr(y_bytes), h1(y_bytes), h2(y_bytes), h4(y_bytes), h8(y_bytes);
                CHECK_OK(st.download_sync(d_y_ref.view(0, y_bytes), hr.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_1.view(0, y_bytes), h1.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_2.view(0, y_bytes), h2.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_4.view(0, y_bytes), h4.data(), y_bytes));
                CHECK_OK(st.download_sync(d_y_8.view(0, y_bytes), h8.data(), y_bytes));

                CHECK(hr == h1 && hr == h2 && hr == h4 && hr == h8,
                      "Lever A w2_dedup 0-bit-diff / rows_exact FAIL (suite=%d sh=%d f32=%d)", suite, sh_mode, f32_i);
            }

            // --- Lever C1: Fused `w2_p2_sum` + `P2P AllReduce + hc_write (+ RMSNorm)` (suite 0) ---
            if (suite == 0) {
                for (int wbf = 0; wbf < 2; ++wbf) {
                    const bool wire_bf16  = (wbf != 0);
                    const bool round_bf16 = true;
                    for (uint32_t ct : {1u, 4u, 8u}) {
                        // Reference: P31 w2 (F32 rt -> d_y_ref) + `launch_p2p_allreduce_hc_write_norm`
                        CHECK_OK(st.upload_sync(h_h_init.data(), d_h_ref.view(), d_h_ref.size()));
                        CHECK_OK(st.upload_sync(h_h_init.data(), d_h_p32.view(), d_h_p32.size()));
                        CHECK_OK(st.memset_async(d_done.view(), 0xEFu, d_done.size()));

                        p2.num_rows = ct;
                        Fitq2SharedMlpArgs sp_c{};
                        const Fitq2SharedMlpArgs* sp_c_ptr = nullptr;
                        if (sh_mode != 0) {
                            sp_c     = make_sh(0u, d_sh_mid_ref.dev_ptr(), d_sh_sg_ref.dev_ptr());
                            sp_c_ptr = &sp_c;
                        }
                        CHECK(launch_fitq2_moe_w2_comb_shared_dec(
                                  st.native_handle(), d_ma8_ref.dev_ptr(), d_msc_ref.dev_ptr(), d_mws_ref.dev_ptr(),
                                  d_eids.dev_ptr(), d_w2_slab.dev_ptr(),
                                  static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr()),
                                  d_sr2.dev_ptr(), d_os2.dev_ptr(), d_y_ref.dev_ptr(), /*out_is_f32=*/true, p2,
                                  d_moe_sk.dev_ptr(), d_moe_sk.size(), sp_c_ptr),
                              "Lever C1 ref w2 failed");

                        k_p2p::P2PHcWriteNormArgs na_ref{};
                        na_ref.input      = d_y_ref.view(0, uint64_t(ct) * H * 4u);
                        na_ref.h          = d_h_ref.view(0, uint64_t(ct) * hc * H * 2u);
                        na_ref.inj        = d_inj.view(0, uint64_t(ct) * hc * 4u);
                        na_ref.norm_w     = d_norm_w.view();
                        na_ref.hn         = d_hn_ref.view(0, uint64_t(ct) * hc * H * 4u);
                        na_ref.num_tokens = ct;
                        na_ref.hidden     = H;
                        na_ref.hc         = hc;
                        na_ref.eps        = kEps;
                        na_ref.round_bf16 = round_bf16;
                        na_ref.wire_bf16  = wire_bf16;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(st, p2p, na_ref));

                        // Fused: Lever A `skip_p2_sum=true` -> Lever C1 `launch_fitq2_p32_w2_p2p_hc_write_norm`
                        CHECK(launch_fitq2_p32_moe_w2_dedup_dec(
                                  st.native_handle(), d_ma8_ref.dev_ptr(), d_msc_ref.dev_ptr(), d_mws_ref.dev_ptr(),
                                  d_eids.dev_ptr(), d_w2_slab.dev_ptr(),
                                  static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr()),
                                  d_sr2.dev_ptr(), d_os2.dev_ptr(), nullptr, true, p2,
                                  d_moe_sk.dev_ptr(), d_moe_sk.size(), sp_c_ptr, /*skip_p2_sum=*/true),
                              "Lever C1 w2_dedup skip_p2 failed");

                        const auto lo = fitq2_p32_w2_scratch_layout(ct, topk, H, sh_mode != 0);
                        Fitq2P32W2P2PInput w2_in{};
                        w2_in.y_pair_bf16 = d_moe_sk.dev_ptr();
                        w2_in.sh_down_f32 = (sh_mode != 0)
                                          ? (static_cast<const uint8_t*>(d_moe_sk.dev_ptr()) + lo.sh_down_offset)
                                          : nullptr;
                        w2_in.sg_f32      = (sh_mode != 0) ? d_sh_sg_ref.dev_ptr() : nullptr;
                        w2_in.topk        = topk;

                        k_p2p::P2PHcWriteNormArgs na_p32 = na_ref;
                        na_p32.input         = DeviceView{};
                        na_p32.h             = d_h_p32.view(0, uint64_t(ct) * hc * H * 2u);
                        na_p32.hn            = d_hn_p32.view(0, uint64_t(ct) * hc * H * 4u);
                        na_p32.done_buf      = d_done.dev_ptr();
                        na_p32.l2_warm0      = d_warm.dev_ptr();
                        na_p32.l2_warm0_bytes = d_warm.size();
                        CHECK(launch_fitq2_p32_w2_p2p_hc_write_norm(st.native_handle(), p2p, na_p32, w2_in),
                              "Lever C1 w2_p2p_hc_write_norm returned false");
                        CHECK_OK(st.synchronize());

                        uint32_t err_w = 0xDEADu;
                        CHECK_OK(k_p2p::p2p_allreduce_read_error(st, p2p, &err_w));
                        CHECK(err_w == 0u, "Lever C1 P2P error word=%u", err_w);

                        const size_t hb  = static_cast<size_t>(ct) * hc * H * 2u;
                        const size_t hnb = static_cast<size_t>(ct) * hc * H * 4u;
                        std::vector<uint8_t> hr(hb), hp(hb), nr(hnb), np(hnb);
                        std::vector<uint32_t> h_done(64u, 1u);
                        CHECK_OK(st.download_sync(d_h_ref.view(0, hb), hr.data(), hb));
                        CHECK_OK(st.download_sync(d_h_p32.view(0, hb), hp.data(), hb));
                        CHECK_OK(st.download_sync(d_hn_ref.view(0, hnb), nr.data(), hnb));
                        CHECK_OK(st.download_sync(d_hn_p32.view(0, hnb), np.data(), hnb));
                        CHECK_OK(st.download_sync(d_done.view(), h_done.data(), k_p2p::kP2PDoneBytes));
                        CHECK(hr == hp, "Lever C1 h 0-bit-diff FAIL (sh=%d wbf=%d ct=%u)", sh_mode, wbf, ct);
                        CHECK(nr == np, "Lever C1 hn 0-bit-diff FAIL (sh=%d wbf=%d ct=%u)", sh_mode, wbf, ct);
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            CHECK(h_done[i] == 0u, "Lever C1 done_buf[%u]=%u not zeroed", i, h_done[i]);
                        }

                        // Final-layer `hc_write` (no norm) variant at ct == 4
                        if (ct == 4u) {
                            CHECK_OK(st.upload_sync(h_h_init.data(), d_h_ref.view(), d_h_ref.size()));
                            CHECK_OK(st.upload_sync(h_h_init.data(), d_h_p32.view(), d_h_p32.size()));
                            k_p2p::P2PAllReduceHcWriteArgs ha_ref{};
                            ha_ref.input      = d_y_ref.view(0, uint64_t(ct) * H * 4u);
                            ha_ref.h          = d_h_ref.view(0, hb);
                            ha_ref.inj        = d_inj.view(0, uint64_t(ct) * hc * 4u);
                            ha_ref.num_tokens = ct;
                            ha_ref.hidden     = H;
                            ha_ref.hc         = hc;
                            ha_ref.round_bf16 = round_bf16;
                            ha_ref.wire_bf16  = wire_bf16;
                            ha_ref.recurrent  = true;
                            CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(st, p2p, ha_ref));

                            k_p2p::P2PAllReduceHcWriteArgs ha_p32 = ha_ref;
                            ha_p32.input = DeviceView{};
                            ha_p32.h     = d_h_p32.view(0, hb);
                            CHECK(launch_fitq2_p32_w2_p2p_hc_write(st.native_handle(), p2p, ha_p32, w2_in),
                                  "Lever C1 w2_p2p_hc_write returned false");
                            CHECK_OK(st.synchronize());
                            CHECK_OK(st.download_sync(d_h_ref.view(0, hb), hr.data(), hb));
                            CHECK_OK(st.download_sync(d_h_p32.view(0, hb), hp.data(), hb));
                            CHECK(hr == hp, "Lever C1 hc_write-only h 0-bit-diff FAIL (sh=%d wbf=%d)", sh_mode, wbf);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4. Lever C2 (`launch_fitq2_p32_dense_p2p_dec`, `gdn_out` / `gqa_o_proj`)
    // ------------------------------------------------------------------------
    {
        fitq2_p31_dense_set_dec_override_for_test(1);
        const uint32_t K = 2048u;
        const auto h_os  = make_random_signs(H, rng);
        const auto h_sr  = make_random_srow(H, rng);
        DeviceBuffer d_os, d_sr, d_y_dense;
        CHECK_OK(dev.alloc_device(h_os.size() * 4u, &d_os));
        CHECK_OK(dev.alloc_device(h_sr.size() * 4u, &d_sr));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * H * 4u, &d_y_dense));
        CHECK_OK(st.upload_sync(h_os.data(), d_os.view(), d_os.size()));
        CHECK_OK(st.upload_sync(h_sr.data(), d_sr.view(), d_sr.size()));

        struct DenseCase {
            FitqStorageKind kind;
            Fitq2CodeType   code;
            uint32_t        rot_out;
            const char*     name;
        };
        const DenseCase dcases[] = {
            {FitqStorageKind::Plain8, Fitq2CodeType::FQ4, 128u, "Plain8_r128"},
            {FitqStorageKind::Packed, Fitq2CodeType::FQ4, 128u, "FQ4_r128"},
            {FitqStorageKind::Packed, Fitq2CodeType::FQ6, 128u, "FQ6_r128"},
            {FitqStorageKind::Packed, Fitq2CodeType::FQ3, 128u, "FQ3_rt_r128"},
            {FitqStorageKind::Packed, Fitq2CodeType::FQ5, 1u,   "FQ5_r1"},
        };

        for (const auto& dc : dcases) {
            DeviceBuffer d_w;
            if (dc.kind == FitqStorageKind::Plain8) {
                const auto hw = fitq2_p32_test::make_random_plain8_p32(H, K, rng);
                CHECK_OK(dev.alloc_device(hw.size(), &d_w));
                CHECK_OK(st.upload_sync(hw.data(), d_w.view(), d_w.size()));
            } else {
                const auto hw = make_packed_matrix_input_major(dc.code, H, K, rng);
                CHECK_OK(dev.alloc_device(hw.size() * 4u, &d_w));
                CHECK_OK(st.upload_sync(hw.data(), d_w.view(), d_w.size()));
            }

            Fitq2DenseParams dp{};
            dp.N             = H;
            dp.K             = K;
            dp.rot_in        = 128u;
            dp.rot_out       = dc.rot_out;
            dp.a8_block_size = 128u;
            dp.unit          = (dc.kind == FitqStorageKind::Plain8) ? 1.0f : fitq2_code_spec(dc.code)->default_unit;
            dp.kind          = dc.kind;
            dp.code          = dc.code;
            dp.out_is_f32    = true;

            for (int wbf = 0; wbf < 2; ++wbf) {
                const bool wire_bf16 = (wbf != 0);
                // Store M=1 sequential results to verify `rows_exact` M=1 == M=2 == M=4 == M=8!
                std::vector<uint8_t> h_seq(static_cast<size_t>(T_max) * hc * H * 2u);
                std::vector<uint8_t> hn_seq(static_cast<size_t>(T_max) * hc * H * 4u);

                for (uint32_t m_batch : {1u, 2u, 4u, 8u}) {
                    CHECK_OK(st.upload_sync(h_h_init.data(), d_h_ref.view(), d_h_ref.size()));
                    CHECK_OK(st.upload_sync(h_h_init.data(), d_h_p32.view(), d_h_p32.size()));
                    CHECK_OK(st.memset_async(d_done.view(), 0xCCu, d_done.size()));

                    for (uint32_t t0 = 0u; t0 < T_max; t0 += m_batch) {
                        dp.M = m_batch;
                        const size_t hb  = static_cast<size_t>(m_batch) * hc * H * 2u;
                        const size_t hnb = static_cast<size_t>(m_batch) * hc * H * 4u;

                        k_p2p::P2PHcWriteNormArgs na_p32{};
                        na_p32.h              = d_h_p32.view(static_cast<uint64_t>(t0) * hc * H * 2u, hb);
                        na_p32.inj            = d_inj.view(static_cast<uint64_t>(t0) * hc * 4u,
                                                           static_cast<uint64_t>(m_batch) * hc * 4u);
                        na_p32.norm_w         = d_norm_w.view();
                        na_p32.hn             = d_hn_p32.view(static_cast<uint64_t>(t0) * hc * H * 4u, hnb);
                        na_p32.num_tokens     = m_batch;
                        na_p32.hidden         = H;
                        na_p32.hc             = hc;
                        na_p32.eps            = kEps;
                        na_p32.round_bf16     = false;
                        na_p32.wire_bf16      = wire_bf16;
                        na_p32.done_buf       = (t0 == 0u) ? d_done.dev_ptr() : nullptr;
                        na_p32.l2_warm0       = d_warm.dev_ptr();
                        na_p32.l2_warm0_bytes = d_warm.size();

                        CHECK(launch_fitq2_p32_dense_p2p_dec(
                                  st.native_handle(),
                                  static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(t0) * K,
                                  static_cast<const float*>(d_sc.dev_ptr()) + size_t(t0) * num_blks_h,
                                  static_cast<const float*>(d_ws.dev_ptr()) + t0,
                                  d_w.dev_ptr(), d_sr.dev_ptr(),
                                  (dc.rot_out > 1u) ? d_os.dev_ptr() : nullptr,
                                  dp, p2p, na_p32, d_counter_ws.dev_ptr(), d_counter_ws.size()),
                              "Lever C2 dense_p2p returned false (%s M=%u wbf=%d)", dc.name, m_batch, wbf);
                    }

                    // Reference (only exact 0-bit-diff against P31 when rot_out > 1 since both use BN=128, KW=4)
                    if (dc.rot_out > 1u && m_batch == 8u) {
                        dp.M = T_max;
                        CHECK(launch_fitq2_p31_dense_dec(
                                  st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                  d_w.dev_ptr(), d_sr.dev_ptr(), d_os.dev_ptr(), d_y_dense.dev_ptr(), dp),
                              "Lever C2 ref P31 dense failed");
                        k_p2p::P2PHcWriteNormArgs na_ref{};
                        na_ref.input      = d_y_dense.view(0, uint64_t(T_max) * H * 4u);
                        na_ref.h          = d_h_ref.view();
                        na_ref.inj        = d_inj.view();
                        na_ref.norm_w     = d_norm_w.view();
                        na_ref.hn         = d_hn_ref.view();
                        na_ref.num_tokens = T_max;
                        na_ref.hidden     = H;
                        na_ref.hc         = hc;
                        na_ref.eps        = kEps;
                        na_ref.round_bf16 = false;
                        na_ref.wire_bf16  = wire_bf16;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(st, p2p, na_ref));
                    }
                    CHECK_OK(st.synchronize());

                    uint32_t err_w = 0xDEADu;
                    CHECK_OK(k_p2p::p2p_allreduce_read_error(st, p2p, &err_w));
                    CHECK(err_w == 0u, "Lever C2 P2P error word=%u", err_w);

                    uint32_t cnt_val = 0xDEADu;
                    CHECK_OK(st.download_sync(d_counter_ws.view(kFitqSplitkCounterOffset, 4u), &cnt_val, 4u));
                    CHECK(cnt_val == 0u, "Lever C2 norm_counter=%u not self-reset to 0!", cnt_val);

                    std::vector<uint32_t> h_done(64u, 1u);
                    CHECK_OK(st.download_sync(d_done.view(), h_done.data(), k_p2p::kP2PDoneBytes));
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        CHECK(h_done[i] == 0u, "Lever C2 done_buf[%u]=%u not zeroed", i, h_done[i]);
                    }

                    std::vector<uint8_t> hp(h_seq.size()), np(hn_seq.size());
                    CHECK_OK(st.download_sync(d_h_p32.view(), hp.data(), hp.size()));
                    CHECK_OK(st.download_sync(d_hn_p32.view(), np.data(), np.size()));

                    if (m_batch == 1u) {
                        h_seq  = hp;
                        hn_seq = np;
                    } else {
                        CHECK(hp == h_seq, "Lever C2 rows_exact h M=1 != M=%u (%s wbf=%d)", m_batch, dc.name, wbf);
                        CHECK(np == hn_seq, "Lever C2 rows_exact hn M=1 != M=%u (%s wbf=%d)", m_batch, dc.name, wbf);
                    }
                    if (dc.rot_out > 1u && m_batch == 8u) {
                        std::vector<uint8_t> hr(h_seq.size()), nr(hn_seq.size());
                        CHECK_OK(st.download_sync(d_h_ref.view(), hr.data(), hr.size()));
                        CHECK_OK(st.download_sync(d_hn_ref.view(), nr.data(), nr.size()));
                        CHECK(hp == hr, "Lever C2 h != ref P31+P2P 0-bit-diff (%s wbf=%d)", dc.name, wbf);
                        CHECK(np == nr, "Lever C2 hn != ref P31+P2P 0-bit-diff (%s wbf=%d)", dc.name, wbf);
                    }
                }
            }
        }
    }

    const auto c = fitq2_p32_decode_counters();
    CHECK(c.w13_t1_1launch > 0u && c.w13_t1_1launch_shared > 0u &&
          c.w2_dedup_p1 > 0u && c.w2_dedup_p1_shared > 0u && c.w2_dedup_p2 > 0u &&
          c.w2_p2p_hc_write_norm > 0u && c.w2_p2p_hc_write > 0u && c.dense_p2p_hc_write_norm > 0u,
          "Expected all P32 decode launch counters to be non-zero");

    std::printf("  [PASS] FITQ 2.0 P32 Decode & P2P Fusion (Lever B 1-launch w13, Lever A dedup w2, "
                "Lever C1 w2+P2P, Lever C2 dense+P2P: 0-bit-diff, rows_exact T=1==2==4==8, self-resetting counters)\n");
}
