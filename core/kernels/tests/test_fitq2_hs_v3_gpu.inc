// core/kernels/tests/test_fitq2_hs_v3_gpu.inc — GPU property test for `fitq2_head_screen_v3`.
//
// `#include` at FILE scope in `test_fitq2_kernels_gpu.cpp`, after `test_fitq2_hs_v2_gpu.inc` and before `main`
// (uses its CHECK macros and random-data helpers); call `test_fitq2_hs_v3(*dev)`.
//
//   * Lever A (4-bit), Lever B (2-bit, M = 1) and Lever C (unscreened): id + FP32 bits identical to the dense
//     `launch_fitq2_dense_a8_simt` argmax (ties -> lowest id), M = 1..64, full and short V_search.
//   * Screen soundness: `umax[m][tile] >= every exact logit of the tile`.
//   * Telemetry: surviving 16-row tiles, 4-bit vs 2-bit, on flat (random) and peaked (planted target) logits.
//     The TP = 2 P2P threshold exchange is NOT covered here (single device).

#include "fitq2_head_screen_v3.hpp"

void test_fitq2_hs_v3(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF17200A3u;

    constexpr uint32_t V = 12288u, K = 2048u, B = 128u, NB = K / B, MM = 64u;

    struct Case {
        FitqStorageKind kind;
        Fitq2CodeType   code;
        float           plant;  // 0: flat logits; > 0: hidden aligned with one row per token (Plain8 only)
    };
    const Case cases[] = {
        {FitqStorageKind::Packed, Fitq2CodeType::FQ6, 0.0f},
        {FitqStorageKind::Packed, Fitq2CodeType::FQ5, 0.0f},
        {FitqStorageKind::Packed, Fitq2CodeType::FQ3, 0.0f},
        {FitqStorageKind::Plain8, Fitq2CodeType::FQ6, 0.0f},
        {FitqStorageKind::Plain8, Fitq2CodeType::FQ6, 8.0f},
        {FitqStorageKind::Plain8, Fitq2CodeType::FQ6, 16.0f},
    };

    const uint64_t ws_bytes = fitq2_hs_v3_workspace_bytes(V);
    CHECK(ws_bytes <= fitq_plain8_hs_workspace_bytes(16u, V), "v3 workspace %llu exceeds the v1 slab",
          static_cast<unsigned long long>(ws_bytes));
    const Fitq2HsV3WsLayout L = fitq2_hs_v3_ws_layout(V);

    fitq2_hs_v3_set_gates_for_test(1, 1, 1);

    for (const Case& cs : cases) {
        const bool  p8   = cs.kind == FitqStorageKind::Plain8;
        const float unit = p8 ? 1.0f : 0.0625f;

        auto h_x    = make_random_bf16(size_t(MM) * K, 1.0f, rng);
        auto h_sin  = make_random_signs(K, rng);
        auto h_srow = make_random_srow(V, rng);
        const uint32_t rot_in = (cs.plant > 0.0f) ? 1u : 128u;

        DeviceBuffer d_w;
        if (p8) {
            std::vector<uint8_t> h_w(size_t(V) * K);
            for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            if (cs.plant > 0.0f) {
                for (auto& s : h_srow) s = 0.1f;
                // Token m is aligned with row t(m); row t(m) + 4096 is a bit-exact duplicate (tie -> lower id).
                for (uint32_t m = 0u; m < MM; ++m) {
                    const uint32_t t = (m * 61u + 5u) % 4000u;
                    std::memcpy(&h_w[size_t(t + 4096u) * K], &h_w[size_t(t) * K], K);
                    double nrm = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const double d = double(h_w[size_t(t) * K + k]) - 128.0;
                        nrm += d * d;
                    }
                    nrm = std::sqrt(nrm);
                    for (uint32_t k = 0u; k < K; ++k) {
                        const float noise = host_bf16_to_f32(h_x[size_t(m) * K + k]) * 1.732f;  // ~unit variance
                        const float dir   = static_cast<float>((double(h_w[size_t(t) * K + k]) - 128.0) / nrm);
                        h_x[size_t(m) * K + k] = host_f32_to_bf16_rne(noise + cs.plant * dir);
                    }
                }
            }
            CHECK_OK(dev.alloc_device(h_w.size(), &d_w));
            CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));
        } else {
            const auto h_w = make_packed_matrix_input_major(cs.code, V, K, rng);
            CHECK_OK(dev.alloc_device(h_w.size() * 4u, &d_w));
            CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));
        }

        DeviceBuffer d_x, d_sin, d_a8, d_sc, d_wsum, d_sr, d_ref, d_ws, d_ids, d_vals;
        CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
        CHECK_OK(dev.alloc_device(h_sin.size() * 4u, &d_sin));
        CHECK_OK(dev.alloc_device(size_t(MM) * K, &d_a8));
        CHECK_OK(dev.alloc_device(size_t(MM) * NB * 4u, &d_sc));
        CHECK_OK(dev.alloc_device(MM * 4u, &d_wsum));
        CHECK_OK(dev.alloc_device(size_t(V) * 4u, &d_sr));
        CHECK_OK(dev.alloc_device(size_t(16u) * V * 4u, &d_ref));
        CHECK_OK(dev.alloc_device(ws_bytes, &d_ws));
        CHECK_OK(dev.alloc_device(MM * 4u, &d_ids));
        CHECK_OK(dev.alloc_device(MM * 4u, &d_vals));
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));
        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(),
                                          rot_in > 1u ? d_sin.dev_ptr() : nullptr, d_a8.dev_ptr(), d_sc.dev_ptr(),
                                          d_wsum.dev_ptr(), MM, K, rot_in, B);

        // Reference: dense SIMT logits, 16 tokens per launch.
        std::vector<float> ref(size_t(MM) * V), chunk(size_t(16u) * V);
        Fitq2DenseParams p{};
        p.M = 16u; p.N = V; p.K = K; p.rot_in = rot_in; p.rot_out = 1u; p.a8_block_size = B;
        p.unit = unit; p.kind = cs.kind; p.code = cs.code; p.out_is_f32 = true;
        for (uint32_t m0 = 0u; m0 < MM; m0 += 16u) {
            launch_fitq2_dense_a8_simt(st.native_handle(), static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(m0) * K,
                                       static_cast<const float*>(d_sc.dev_ptr()) + size_t(m0) * NB,
                                       static_cast<const float*>(d_wsum.dev_ptr()) + m0, d_w.dev_ptr(), d_sr.dev_ptr(),
                                       nullptr, d_ref.dev_ptr(), p, nullptr, 0u);
            CHECK_OK(st.synchronize());
            CHECK_OK(st.download_sync(d_ref.view(), chunk.data(), d_ref.size()));
            std::copy(chunk.begin(), chunk.end(), ref.begin() + static_cast<ptrdiff_t>(size_t(m0) * V));
        }

        const auto sz  = fitq_plain8_hs_table_sizes(V, K);
        const auto sz2 = fitq_plain8_hs2_table_sizes(V, K);
        DeviceBuffer d_q4, d_gs, d_beta, d_q2, d_beta2;
        CHECK_OK(dev.alloc_device(sz.q4_bytes, &d_q4));
        CHECK_OK(dev.alloc_device(sz.gscale_bytes, &d_gs));
        CHECK_OK(dev.alloc_device(sz.beta_bytes, &d_beta));
        CHECK_OK(dev.alloc_device(sz2.q2_bytes, &d_q2));
        CHECK_OK(dev.alloc_device(sz2.beta_bytes, &d_beta2));
        launch_fitq2_hs_build(st.native_handle(), d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code, d_q4.dev_ptr(),
                              d_gs.dev_ptr(), d_beta.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr(), V, K);
        CHECK_OK(st.synchronize());

        std::vector<uint32_t> ids(MM);
        std::vector<float>    vals(MM), umax;
        const std::vector<uint32_t> poison(MM, 0xABABABABu);

        auto check_argmax = [&](const char* what, uint32_t M, uint32_t Vs) {
            CHECK_OK(st.synchronize());
            CHECK_OK(st.download_sync(d_ids.view(), ids.data(), d_ids.size()));
            CHECK_OK(st.download_sync(d_vals.view(), vals.data(), d_vals.size()));
            for (uint32_t m = 0u; m < M; ++m) {
                uint32_t best = 0u;
                for (uint32_t r = 1u; r < Vs; ++r) {
                    if (ref[size_t(m) * V + r] > ref[size_t(m) * V + best]) best = r;
                }
                CHECK(ids[m] == best && f32_bits(vals[m]) == f32_bits(ref[size_t(m) * V + best]),
                      "v3 %s p8=%d code=%d plant=%.0f M=%u Vs=%u m=%u: got (%u, %08x) ref (%u, %08x)", what, int(p8),
                      int(cs.code), double(cs.plant), M, Vs, m, ids[m], f32_bits(vals[m]), best,
                      f32_bits(ref[size_t(m) * V + best]));
            }
            for (uint32_t m = M; m < MM; ++m) {
                CHECK(ids[m] == 0xABABABABu, "v3 %s wrote past M=%u (row %u)", what, M, m);
            }
        };
        auto poison_out = [&]() { CHECK_OK(st.upload_sync(poison.data(), d_ids.view(), d_ids.size())); };
        auto check_sound = [&](const char* what, uint32_t M, uint32_t Vs, uint32_t* survivors) {
            const uint32_t nt = (Vs + 15u) / 16u;
            umax.assign(size_t(M) * nt, 0.0f);
            CHECK_OK(st.download_sync(d_ws.view().slice(L.umax, umax.size() * 4u), umax.data(), umax.size() * 4u));
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t r = 0u; r < Vs; ++r) {
                    CHECK(umax[size_t(m) * nt + r / 16u] >= ref[size_t(m) * V + r],
                          "v3 %s UNSOUND code=%d m=%u r=%u: umax=%.9g exact=%.9g", what, int(cs.code), m, r,
                          double(umax[size_t(m) * nt + r / 16u]), double(ref[size_t(m) * V + r]));
                }
            }
            CHECK_OK(st.download_sync(d_ws.view().slice(L.count + 4u, 4u), survivors, 4u));
        };

        for (const uint32_t M : {1u, 2u, 4u, 8u, 13u, 16u, 17u, 32u, 64u}) {
            for (const uint32_t Vs : {V, V - 37u}) {
                uint32_t surv4 = 0u, surv2 = 0u;

                poison_out();
                CHECK(launch_fitq2_hs_v3_screen_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(),
                                                     d_wsum.dev_ptr(), d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code,
                                                     unit, B, d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                                     d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, Vs, V, K),
                      "v3 wmma rejected M=%u", M);
                check_argmax("wmma", M, Vs);
                if (M <= 16u) check_sound("wmma", M, Vs, &surv4);

                poison_out();
                CHECK(launch_fitq2_hs_v3_fallback(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_wsum.dev_ptr(),
                                                  d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code, unit, B,
                                                  d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, Vs, V, K),
                      "v3 fallback rejected M=%u", M);
                check_argmax("fallback", M, Vs);

                if (M == 1u) {
                    poison_out();
                    CHECK(launch_fitq2_hs_v3_screen_2bit_m1(
                              st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_wsum.dev_ptr(), d_w.dev_ptr(),
                              d_sr.dev_ptr(), cs.kind, cs.code, unit, B, d_q2.dev_ptr(), d_gs.dev_ptr(),
                              d_beta2.dev_ptr(), d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, Vs, V, K),
                          "v3 2bit rejected");
                    check_argmax("2bit", M, Vs);
                    check_sound("2bit", M, Vs, &surv2);
                }
                if (Vs == V && (M == 1u || M == 8u || M == 16u)) {
                    std::printf("    [hs-v3] p8=%d code=%d plant=%.0f M=%u surviving tiles 4bit=%u 2bit=%s%u / %u\n",
                                int(p8), int(cs.code), double(cs.plant), M, surv4, M == 1u ? "" : "n/a:", surv2,
                                V / 16u);
                }
            }
        }
    }

    fitq2_hs_v3_set_gates_for_test(-1, -1, -1);
    std::printf("  [PASS] FITQ 2.0 HeadScreen v3 (0-bit-diff argmax M=1..64, tile bound soundness)\n");
}
