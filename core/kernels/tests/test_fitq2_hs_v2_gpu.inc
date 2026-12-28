// core/kernels/tests/test_fitq2_hs_v2_gpu.inc — GPU property test for `fitq2_head_screen_v2`.
//
// `#include` at FILE scope in `test_fitq2_kernels_gpu.cpp`, after the anonymous namespace closes and before `main`
// (uses its CHECK macros and random-data helpers); call `test_fitq2_hs_v2(*dev)`.
//
//   A. Fallback: 0-bit-diff argmax (id + FP32 bits) vs `launch_fitq2_dense_a8_simt` (rot_out == 1, F32, no split-K),
//      with no pruning, tight pruning, short V_search and untouched inactive rows.
//   B. Screen: every upper bound `u[m][r] >= exact logit[m][r]` (the property exactness rests on) + valid seeds.

#include "fitq2_head_screen_v2.hpp"

void test_fitq2_hs_v2(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF1720056u;

    constexpr uint32_t V = 12288u, K = 2048u, B = 128u, NB = K / B, MM = 16u, G = K / 32u;
    constexpr uint32_t kFbStride = kFitq2HsV2FbStride;

    struct Case {
        FitqStorageKind kind;
        Fitq2CodeType   code;
    };
    const Case cases[] = {
        {FitqStorageKind::Packed, Fitq2CodeType::FQ6},
        {FitqStorageKind::Packed, Fitq2CodeType::FQ5},
        {FitqStorageKind::Packed, Fitq2CodeType::FQ3},
        {FitqStorageKind::Plain8, Fitq2CodeType::FQ6},
    };

    const auto h_x    = make_random_bf16(size_t(MM) * K, 1.0f, rng);
    const auto h_sin  = make_random_signs(K, rng);
    const auto h_srow = make_random_srow(V, rng);

    DeviceBuffer d_x, d_sin, d_a8, d_sc, d_ws, d_sr, d_ref, d_u, d_need, d_late, d_seed, d_fbb, d_fbu;
    CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
    CHECK_OK(dev.alloc_device(h_sin.size() * 4u, &d_sin));
    CHECK_OK(dev.alloc_device(size_t(MM) * K, &d_a8));
    CHECK_OK(dev.alloc_device(size_t(MM) * NB * 4u, &d_sc));
    CHECK_OK(dev.alloc_device(MM * 4u, &d_ws));
    CHECK_OK(dev.alloc_device(size_t(V) * 4u, &d_sr));
    CHECK_OK(dev.alloc_device(size_t(MM) * V * 4u, &d_ref));
    CHECK_OK(dev.alloc_device(size_t(MM) * V * 4u, &d_u));
    CHECK_OK(dev.alloc_device(MM * 4u, &d_need));
    CHECK_OK(dev.alloc_device(MM * 4u, &d_late));
    CHECK_OK(dev.alloc_device(32u * 4u, &d_seed));
    CHECK_OK(dev.alloc_device(size_t(MM) * kFbStride * 4u, &d_fbb));
    CHECK_OK(dev.alloc_device(size_t(MM) * kFbStride * 4u, &d_fbu));
    CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
    CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));

    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(), d_a8.dev_ptr(),
                                      d_sc.dev_ptr(), d_ws.dev_ptr(), MM, K, 128u, B);

    std::vector<int8_t> h_a8(size_t(MM) * K);
    std::vector<float>  h_sc(size_t(MM) * NB), h_ws(MM);
    CHECK_OK(st.synchronize());
    CHECK_OK(st.download_sync(d_a8.view(), h_a8.data(), d_a8.size()));
    CHECK_OK(st.download_sync(d_sc.view(), h_sc.data(), d_sc.size()));
    CHECK_OK(st.download_sync(d_ws.view(), h_ws.data(), d_ws.size()));

    for (const Case& cs : cases) {
        const bool  p8   = cs.kind == FitqStorageKind::Plain8;
        const float unit = p8 ? 1.0f : 0.0625f;

        DeviceBuffer d_w;
        if (p8) {
            std::vector<uint8_t> h_w(size_t(V) * K);
            for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            CHECK_OK(dev.alloc_device(h_w.size(), &d_w));
            CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));
        } else {
            const auto h_w = make_packed_matrix_input_major(cs.code, V, K, rng);
            CHECK_OK(dev.alloc_device(h_w.size() * 4u, &d_w));
            CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));
        }

        Fitq2DenseParams p{};
        p.M = MM; p.N = V; p.K = K; p.rot_in = 128u; p.rot_out = 1u; p.a8_block_size = B;
        p.unit = unit; p.kind = cs.kind; p.code = cs.code; p.out_is_f32 = true;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), d_w.dev_ptr(),
                                   d_sr.dev_ptr(), nullptr, d_ref.dev_ptr(), p, nullptr, 0u);
        std::vector<float> ref(size_t(MM) * V);
        CHECK_OK(st.synchronize());
        CHECK_OK(st.download_sync(d_ref.view(), ref.data(), d_ref.size()));

        // ---- A. fallback ----
        Fitq2HsV2FallbackWs fw{};
        fw.u_buf     = static_cast<const float*>(d_u.dev_ptr());
        fw.need_fb   = static_cast<const uint32_t*>(d_need.dev_ptr());
        fw.late_fb   = static_cast<const uint32_t*>(d_late.dev_ptr());
        fw.seed_bits = static_cast<const uint32_t*>(d_seed.dev_ptr());
        fw.fb_bits   = static_cast<uint32_t*>(d_fbb.dev_ptr());
        fw.fb_uid    = static_cast<uint32_t*>(d_fbu.dev_ptr());

        for (const uint32_t M : {1u, 4u, 7u, 8u, 13u, 16u}) {
            for (int variant = 0; variant < 3; ++variant) {  // 0: no prune, 1: tight prune, 2: prune + short V
                const uint32_t Vs = (variant == 2) ? (V - 37u) : V;
                std::vector<uint32_t> need(MM, 0u), late(MM, 0u), seed(32u, 0x7FC00000u);
                std::vector<uint32_t> fbb(size_t(MM) * kFbStride, 0xDEADBEEFu), fbu(fbb);
                for (uint32_t m = 0u; m < M; ++m) {
                    const bool inactive = (M >= 4u) && (m == 2u);
                    if (inactive) continue;
                    if (variant == 0) {
                        need[m] = 1u;
                    } else {
                        late[m] = 1u;
                        seed[m] = f32_bits(ref[size_t(m) * V + (m * 977u) % Vs]);  // a real logit: valid threshold
                    }
                }
                CHECK_OK(st.upload_sync(need.data(), d_need.view(), d_need.size()));
                CHECK_OK(st.upload_sync(late.data(), d_late.view(), d_late.size()));
                CHECK_OK(st.upload_sync(seed.data(), d_seed.view(), d_seed.size()));
                CHECK_OK(st.upload_sync(ref.data(), d_u.view(), d_u.size()));  // u == exact: tightest sound bound
                CHECK_OK(st.upload_sync(fbb.data(), d_fbb.view(), d_fbb.size()));
                CHECK_OK(st.upload_sync(fbu.data(), d_fbu.view(), d_fbu.size()));

                CHECK(launch_fitq2_hs_v2_fallback_p1(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                     d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code, unit, B, fw, M,
                                                     Vs, V, K, V, 0u),
                      "v2 fallback rejected M=%u", M);
                CHECK_OK(st.synchronize());
                CHECK_OK(st.download_sync(d_fbb.view(), fbb.data(), d_fbb.size()));
                CHECK_OK(st.download_sync(d_fbu.view(), fbu.data(), d_fbu.size()));

                const uint32_t blks = fitq2_hs_v2_fallback_blocks(M);
                for (uint32_t m = 0u; m < M; ++m) {
                    if (need[m] == 0u && late[m] == 0u) {
                        CHECK(fbu[m * kFbStride] == 0xDEADBEEFu, "v2 fallback touched inactive row %u", m);
                        continue;
                    }
                    uint32_t best = 0u;
                    for (uint32_t r = 1u; r < Vs; ++r) {
                        if (ref[size_t(m) * V + r] > ref[size_t(m) * V + best]) best = r;
                    }
                    uint32_t got = 0xFFFFFFFFu;
                    float    gv  = 0.0f;
                    for (uint32_t b = 0u; b < blks; ++b) {
                        const uint32_t id = fbu[m * kFbStride + b];
                        if (id == 0xFFFFFFFFu) continue;
                        float v = 0.0f;
                        std::memcpy(&v, &fbb[m * kFbStride + b], 4u);
                        if (got == 0xFFFFFFFFu || v > gv || (v == gv && id < got)) {
                            got = id;
                            gv  = v;
                        }
                    }
                    CHECK(got == best && f32_bits(gv) == f32_bits(ref[size_t(m) * V + best]),
                          "v2 fallback case=%d code=%d M=%u var=%d m=%u: got (%u, %08x) ref (%u, %08x)", int(p8),
                          int(cs.code), M, variant, m, got, f32_bits(gv), best, f32_bits(ref[size_t(m) * V + best]));
                }
            }
        }

        // ---- B. screen soundness ----
        const auto sz = fitq_plain8_hs_table_sizes(V, K);
        DeviceBuffer d_q4, d_gs, d_beta, d_gsum, d_seg, d_mscal, d_seeds;
        CHECK_OK(dev.alloc_device(sz.q4_bytes, &d_q4));
        CHECK_OK(dev.alloc_device(sz.gscale_bytes, &d_gs));
        CHECK_OK(dev.alloc_device(sz.beta_bytes, &d_beta));
        CHECK_OK(dev.alloc_device(size_t(MM) * 256u * 4u, &d_gsum));
        CHECK_OK(dev.alloc_device(size_t(MM) * 8u * 4u, &d_seg));
        CHECK_OK(dev.alloc_device(48u * 4u, &d_mscal));
        CHECK_OK(dev.alloc_device(size_t(MM) * kFitq2HsV2SeedCap * 4u, &d_seeds));
        launch_fitq2_hs_build(st.native_handle(), d_w.dev_ptr(), d_sr.dev_ptr(), cs.kind, cs.code, d_q4.dev_ptr(),
                              d_gs.dev_ptr(), d_beta.dev_ptr(), nullptr, nullptr, V, K);

        // Host mirror of `k_fitq2_hs_prep_a`.
        std::vector<float> gsum(size_t(MM) * 256u, 0.0f), seg(size_t(MM) * 8u, 0.0f), mscal(48u, 0.0f);
        for (uint32_t m = 0u; m < MM; ++m) {
            float l1_tot = 0.0f;
            for (uint32_t s = 0u; s < 8u; ++s) {
                double tot = 0.0;
                for (uint32_t g = s * (G / 8u); g < (s + 1u) * (G / 8u); ++g) {
                    const float sc = h_sc[size_t(m) * NB + g / (B / 32u)];
                    int32_t sum = 0, sq = 0, l1 = 0;
                    for (uint32_t k = g * 32u; k < g * 32u + 32u; ++k) {
                        const int32_t x = h_a8[size_t(m) * K + k];
                        sum += x;
                        sq += x * x;
                        l1 += std::abs(x);
                    }
                    gsum[size_t(m) * 256u + g] = sc * static_cast<float>(sum);
                    l1_tot += sc * static_cast<float>(l1);
                    tot += double(sc) * double(sc) * double(sq);
                }
                seg[size_t(m) * 8u + s] = static_cast<float>(std::sqrt(tot)) * 1.0002f;
            }
            mscal[m]       = 1.0f;
            mscal[16u + m] = h_ws[m];
            mscal[32u + m] = 4.0f * 0x1.0p-23f *
                             (static_cast<float>(G + 16u) * 255.0f * l1_tot + 600.0f * std::fabs(h_ws[m]));
        }
        CHECK_OK(st.upload_sync(gsum.data(), d_gsum.view(), d_gsum.size()));
        CHECK_OK(st.upload_sync(seg.data(), d_seg.view(), d_seg.size()));
        CHECK_OK(st.upload_sync(mscal.data(), d_mscal.view(), d_mscal.size()));

        Fitq2HsV2ScreenWs sw{};
        sw.a_gsum   = static_cast<const float*>(d_gsum.dev_ptr());
        sw.a_seg    = static_cast<const float*>(d_seg.dev_ptr());
        sw.m_scal   = static_cast<const float*>(d_mscal.dev_ptr());
        sw.seed_ids = static_cast<uint32_t*>(d_seeds.dev_ptr());
        sw.u_buf    = static_cast<float*>(d_u.dev_ptr());

        for (const uint32_t M : {1u, 5u, 8u, 16u}) {
            for (const uint32_t Vs : {V, V - 37u}) {
                const uint32_t nb = fitq2_hs_v2_screen_blocks(Vs);
                std::vector<float>    u(size_t(MM) * V, -3.0e38f);
                std::vector<uint32_t> seeds(size_t(MM) * kFitq2HsV2SeedCap, 0xFFFFFFFFu);
                CHECK_OK(st.upload_sync(u.data(), d_u.view(), d_u.size()));
                CHECK_OK(st.upload_sync(seeds.data(), d_seeds.view(), d_seeds.size()));
                CHECK(launch_fitq2_hs_v2_screen_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_q4.dev_ptr(),
                                                     d_gs.dev_ptr(), d_beta.dev_ptr(), d_sr.dev_ptr(), sw, cs.kind,
                                                     cs.code, unit, B, M, Vs, V, K, nb),
                      "v2 screen rejected M=%u", M);
                CHECK_OK(st.synchronize());
                CHECK_OK(st.download_sync(d_u.view(), u.data(), d_u.size()));
                CHECK_OK(st.download_sync(d_seeds.view(), seeds.data(), d_seeds.size()));
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t r = 0u; r < Vs; ++r) {
                        CHECK(u[size_t(m) * V + r] >= ref[size_t(m) * V + r],
                              "v2 screen unsound code=%d M=%u m=%u r=%u: u=%.9g exact=%.9g", int(cs.code), M, m, r,
                              double(u[size_t(m) * V + r]), double(ref[size_t(m) * V + r]));
                    }
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint32_t id = seeds[size_t(m) * kFitq2HsV2SeedCap + b];
                        CHECK(id == 0xFFFFFFFFu || id < Vs, "v2 screen bad seed m=%u b=%u id=%u", m, b, id);
                    }
                    CHECK(seeds[size_t(m) * kFitq2HsV2SeedCap] < Vs, "v2 screen missing seed m=%u", m);
                }
            }
        }
    }

    std::printf("  [PASS] FITQ 2.0 HeadScreen v2 (1-pass fallback 0-bit-diff, screen bound soundness)\n");
}
