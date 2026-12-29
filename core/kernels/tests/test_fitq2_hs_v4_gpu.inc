// core/kernels/tests/test_fitq2_hs_v4_gpu.inc — GPU property test for `fitq2_hs_v4`.
//
// `#include` at FILE scope in `test_fitq2_kernels_gpu.cpp`, after `test_fitq2_hs_v3_gpu.inc` and before `main`
// (uses its CHECK macros and random-data helpers); call `test_fitq2_hs_v4(*dev)`.
//
// Reference for everything is the dense `launch_fitq2_dense_a8_simt` F32 matrix:
//   * v4 argmax: id + FP32 bits, M = 1..32, full and short V_search; `umax[m][tile] >= every exact logit`.
//   * v4 top-16: ids + FP32 bits of the exact top-16 (ties -> lowest id), M = 1..16, full / short / tiny V_search.
//   * WMMA lm_head: whole `[M, N]` matrix 0-bit-diff, M = 1, 2, 4, 7, 8, 16, and no writes past row M.
// The TP = 2 P2P threshold exchange is NOT covered (single device).

#include "fitq2_hs_v4.hpp"

void test_fitq2_hs_v4(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF17200A4u;

    constexpr uint32_t V = 12288u, K = 2048u, B = 128u, NB = K / B, MM = 32u;

    struct Case {
        FitqStorageKind kind;
        Fitq2CodeType   code;
        float           plant;  // > 0: hidden aligned with one row per token, duplicated (tie) at row + 4096
    };
    const Case cases[] = {
        {FitqStorageKind::Packed, Fitq2CodeType::FQ6, 0.0f},
        {FitqStorageKind::Packed, Fitq2CodeType::FQ5, 0.0f},
        {FitqStorageKind::Packed, Fitq2CodeType::FQ3, 0.0f},
        {FitqStorageKind::Plain8, Fitq2CodeType::FQ6, 0.0f},
        {FitqStorageKind::Plain8, Fitq2CodeType::FQ6, 12.0f},
    };

    for (const uint32_t v : {4096u, 8192u, V, 124160u}) {
        CHECK(fitq2_hs_v4_workspace_bytes(v) <= fitq_plain8_hs_workspace_bytes(16u, v),
              "v4 workspace %llu exceeds the v1 slab at V=%u",
              static_cast<unsigned long long>(fitq2_hs_v4_workspace_bytes(v)), v);
    }
    const uint64_t          ws_bytes = fitq2_hs_v4_workspace_bytes(V);
    const Fitq2HsV4WsLayout L        = fitq2_hs_v4_ws_layout(V);

    fitq2_hs_v4_set_gates_for_test(1, 1, 1);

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
                        const float noise = host_bf16_to_f32(h_x[size_t(m) * K + k]) * 1.732f;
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

        DeviceBuffer d_x, d_sin, d_a8, d_sc, d_wsum, d_sr, d_ref, d_out, d_ws, d_ids, d_vals;
        CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
        CHECK_OK(dev.alloc_device(h_sin.size() * 4u, &d_sin));
        CHECK_OK(dev.alloc_device(size_t(MM) * K, &d_a8));
        CHECK_OK(dev.alloc_device(size_t(MM) * NB * 4u, &d_sc));
        CHECK_OK(dev.alloc_device(MM * 4u, &d_wsum));
        CHECK_OK(dev.alloc_device(size_t(V) * 4u, &d_sr));
        CHECK_OK(dev.alloc_device(size_t(16u) * V * 4u, &d_ref));
        CHECK_OK(dev.alloc_device(size_t(16u) * V * 4u, &d_out));
        CHECK_OK(dev.alloc_device(ws_bytes, &d_ws));
        CHECK_OK(dev.alloc_device(size_t(MM) * 16u * 4u, &d_ids));
        CHECK_OK(dev.alloc_device(size_t(MM) * 16u * 4u, &d_vals));
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));
        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(),
                                          rot_in > 1u ? d_sin.dev_ptr() : nullptr, d_a8.dev_ptr(), d_sc.dev_ptr(),
                                          d_wsum.dev_ptr(), MM, K, rot_in, B);

        Fitq2DenseParams p{};
        p.M = 16u; p.N = V; p.K = K; p.rot_in = rot_in; p.rot_out = 1u; p.a8_block_size = B;
        p.unit = unit; p.kind = cs.kind; p.code = cs.code; p.out_is_f32 = true;

        std::vector<float> ref(size_t(MM) * V), chunk(size_t(16u) * V);
        for (uint32_t m0 = 0u; m0 < MM; m0 += 16u) {
            launch_fitq2_dense_a8_simt(st.native_handle(), static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(m0) * K,
                                       static_cast<const float*>(d_sc.dev_ptr()) + size_t(m0) * NB,
                                       static_cast<const float*>(d_wsum.dev_ptr()) + m0, d_w.dev_ptr(), d_sr.dev_ptr(),
                                       nullptr, d_ref.dev_ptr(), p, nullptr, 0u);
            CHECK_OK(st.synchronize());
            CHECK_OK(st.download_sync(d_ref.view(), chunk.data(), d_ref.size()));
            std::copy(chunk.begin(), chunk.end(), ref.begin() + static_cast<ptrdiff_t>(size_t(m0) * V));
        }

        const auto   sz = fitq_plain8_hs_table_sizes(V, K);
        DeviceBuffer d_q4, d_gs, d_beta;
        CHECK_OK(dev.alloc_device(sz.q4_bytes, &d_q4));
        CHECK_OK(dev.alloc_device(sz.gscale_bytes, &d_gs));
        CHECK_OK(dev.alloc_device(sz.beta_bytes, &d_beta));
        launch_fitq2_hs_build(st.native_handle(), d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code, d_q4.dev_ptr(),
                              d_gs.dev_ptr(), d_beta.dev_ptr(), nullptr, nullptr, V, K);
        CHECK_OK(st.synchronize());

        std::vector<uint32_t>       ids(size_t(MM) * 16u);
        std::vector<float>          vals(size_t(MM) * 16u), umax;
        const std::vector<uint32_t> poison(size_t(MM) * 16u, 0xABABABABu);
        auto poison_out = [&]() {
            CHECK_OK(st.upload_sync(poison.data(), d_ids.view(), d_ids.size()));
            CHECK_OK(st.upload_sync(poison.data(), d_vals.view(), d_vals.size()));
        };
        auto fetch_out = [&]() {
            CHECK_OK(st.synchronize());
            CHECK_OK(st.download_sync(d_ids.view(), ids.data(), d_ids.size()));
            CHECK_OK(st.download_sync(d_vals.view(), vals.data(), d_vals.size()));
        };
        auto better = [&](uint32_t m, uint32_t a, uint32_t b) {
            const float va = ref[size_t(m) * V + a], vb = ref[size_t(m) * V + b];
            return va > vb || (va == vb && a < b);
        };

        // ---- argmax ----------------------------------------------------------------------------------------------
        for (uint32_t M = 1u; M <= MM; ++M) {
            for (const uint32_t Vs : {V, V - 37u}) {
                poison_out();
                CHECK(launch_fitq2_hs_v4_screen(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_wsum.dev_ptr(),
                                                d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code, unit, B, d_q4.dev_ptr(),
                                                d_gs.dev_ptr(), d_beta.dev_ptr(), d_ws.dev_ptr(), d_ids.dev_ptr(),
                                                d_vals.dev_ptr(), M, Vs, V, K),
                      "v4 screen rejected M=%u", M);
                fetch_out();
                for (uint32_t m = 0u; m < M; ++m) {
                    uint32_t best = 0u;
                    for (uint32_t r = 1u; r < Vs; ++r) {
                        if (better(m, r, best)) best = r;
                    }
                    CHECK(ids[m] == best && f32_bits(vals[m]) == f32_bits(ref[size_t(m) * V + best]),
                          "v4 argmax p8=%d code=%d plant=%.0f M=%u Vs=%u m=%u: got (%u, %08x) ref (%u, %08x)", int(p8),
                          int(cs.code), double(cs.plant), M, Vs, m, ids[m], f32_bits(vals[m]), best,
                          f32_bits(ref[size_t(m) * V + best]));
                }
                CHECK(ids[M] == 0xABABABABu, "v4 argmax wrote past M=%u", M);
                if (M <= 16u) {  // the workspace holds the last chunk only
                    const uint32_t nt = (Vs + 15u) / 16u;
                    umax.assign(size_t(M) * nt, 0.0f);
                    CHECK_OK(st.download_sync(d_ws.view().slice(L.umax, umax.size() * 4u), umax.data(),
                                              umax.size() * 4u));
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t r = 0u; r < Vs; ++r) {
                            CHECK(umax[size_t(m) * nt + r / 16u] >= ref[size_t(m) * V + r],
                                  "v4 UNSOUND code=%d m=%u r=%u: umax=%.9g exact=%.9g", int(cs.code), m, r,
                                  double(umax[size_t(m) * nt + r / 16u]), double(ref[size_t(m) * V + r]));
                        }
                    }
                    if (Vs == V && (M == 1u || M == 8u || M == 16u)) {
                        uint32_t surv = 0u;
                        CHECK_OK(st.download_sync(d_ws.view().slice(L.count + 4u, 4u), &surv, 4u));
                        std::printf("    [hs-v4] p8=%d code=%d plant=%.0f argmax M=%u surviving tiles %u / %u\n",
                                    int(p8), int(cs.code), double(cs.plant), M, surv, V / 16u);
                    }
                }
            }
        }

        // ---- exact top-16 ----------------------------------------------------------------------------------------
        for (uint32_t M = 1u; M <= 16u; ++M) {
            for (const uint32_t Vs : {V, V - 37u, 40u}) {
                poison_out();
                CHECK(launch_fitq2_hs_v4_top16_pipeline(
                          st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_wsum.dev_ptr(), d_w.dev_ptr(),
                          d_sr.dev_ptr(), cs.kind, cs.code, unit, B, d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                          d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, Vs, V, K),
                      "v4 top16 rejected M=%u", M);
                fetch_out();
                std::vector<uint32_t> order(Vs);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t r = 0u; r < Vs; ++r) order[r] = r;
                    std::partial_sort(order.begin(), order.begin() + 16, order.end(),
                                      [&](uint32_t a, uint32_t b) { return better(m, a, b); });
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const size_t   o    = size_t(m) * 16u + i;
                        const uint32_t want = order[i];
                        CHECK(ids[o] == want && f32_bits(vals[o]) == f32_bits(ref[size_t(m) * V + want]),
                              "v4 top16 p8=%d code=%d plant=%.0f M=%u Vs=%u m=%u i=%u: got (%u, %08x) ref (%u, %08x)",
                              int(p8), int(cs.code), double(cs.plant), M, Vs, m, i, ids[o], f32_bits(vals[o]), want,
                              f32_bits(ref[size_t(m) * V + want]));
                    }
                }
                CHECK(ids[size_t(M) * 16u] == 0xABABABABu, "v4 top16 wrote past M=%u", M);
                if (Vs == V && (M == 1u || M == 8u || M == 16u)) {
                    uint32_t surv = 0u;
                    CHECK_OK(st.download_sync(d_ws.view().slice(L.count + 4u, 4u), &surv, 4u));
                    std::printf("    [hs-v4] p8=%d code=%d plant=%.0f top16  M=%u surviving tiles %u / %u\n", int(p8),
                                int(cs.code), double(cs.plant), M, surv, V / 16u);
                }
            }
        }

        // ---- single-pass WMMA lm_head (Plain8 also with N not a multiple of 16) -----------------------------------
        const uint32_t ns[2] = {V, p8 ? V - 5u : V - 16u};
        for (const uint32_t N : ns) {
            if (!p8 && N != V) continue;  // the packed tile layout is tied to the stored row count
            for (const uint32_t M : {1u, 2u, 4u, 7u, 8u, 16u}) {
                Fitq2DenseParams q = p;
                q.M                = M;
                q.N                = N;
                const size_t bytes = size_t(M) * N * 4u;
                launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_wsum.dev_ptr(),
                                           d_w.dev_ptr(), d_sr.dev_ptr(), nullptr, d_ref.dev_ptr(), q, nullptr, 0u);
                CHECK_OK(st.memset_async(d_out.view(), 0xAB, d_out.size()));
                CHECK(launch_fitq2_lm_head_f32_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(),
                                                    d_wsum.dev_ptr(), d_w.dev_ptr(), d_sr.dev_ptr(), d_out.dev_ptr(),
                                                    q),
                      "v4 lm_head rejected M=%u N=%u", M, N);
                CHECK_OK(st.synchronize());
                std::vector<uint32_t> want(size_t(M) * N), got(size_t(16u) * V);
                CHECK_OK(st.download_sync(d_ref.view().slice(0u, bytes), want.data(), bytes));
                CHECK_OK(st.download_sync(d_out.view(), got.data(), d_out.size()));
                size_t bad = 0u, first = 0u;
                for (size_t i = 0u; i < want.size(); ++i) {
                    if (want[i] != got[i] && bad++ == 0u) first = i;
                }
                CHECK(bad == 0u, "v4 lm_head p8=%d code=%d M=%u N=%u: %zu mismatches, first at m=%zu n=%zu", int(p8),
                      int(cs.code), M, N, bad, first / N, first % N);
                size_t past = 0u;
                for (size_t i = want.size(); i < got.size(); ++i) past += (got[i] != 0xABABABABu) ? 1u : 0u;
                CHECK(past == 0u, "v4 lm_head wrote %zu words past [M=%u, N=%u]", past, M, N);
            }
        }
    }

    fitq2_hs_v4_set_gates_for_test(0, 0, 0);
    Fitq2DenseParams off{};
    off.M = 8u; off.N = V; off.K = K; off.rot_out = 1u; off.out_is_f32 = true;
    CHECK(!launch_fitq2_lm_head_f32_wmma(st.native_handle(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, off),
          "v4 lm_head ignored its gate");
    fitq2_hs_v4_set_gates_for_test(-1, -1, -1);
    std::printf("  [PASS] FITQ 2.0 HeadScreen v4 (argmax, exact top-16, tile bound, WMMA lm_head 0-bit-diff)\n");
}
