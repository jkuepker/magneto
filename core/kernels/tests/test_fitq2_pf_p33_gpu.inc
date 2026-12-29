// core/kernels/tests/test_fitq2_pf_p33_gpu.inc — GPU property test for the P33 FITQ 2.0 MoE prefill and combine
//
// NOT a standalone TU. `#include`d inside the anonymous namespace of `core/kernels/tests/test_fitq2_kernels_gpu.cpp`
// (uses its `CHECK` / `CHECK_OK` / random helpers) and invoked from `main()` as `test_fitq2_pf_p33(*dev)`.
//
//   1. `w13` / `w2` INT8 v3 vs v2 on `H = 2048, I = 256, topk = 8, E = 16`, `T` in {300 (partial tiles), 512},
//      hot-only (`fq2p5..fq5`, hot kernel) and hot+cold (`fq0p5..fq6`, all-codes kernel): `rel_l2 < 1e-3`, finite.
//   2. Fused combine + shared scale-add: bit-identical to `launch_fitq_moe_scatter_combine_bf16` followed by the
//      `k_shared_scale_add` arithmetic `rt + sg[t] * shared` (evaluated on the host, product and sum rounded apart),
//      F32 and BF16 outputs, `topk` 8 and 4, with skipped (`pos < 0`) slots and an all-skipped row.

} // namespace
#include "fitq2_pf_p33_wmma.hpp"
namespace {

namespace fitq2_pf_p33_test {

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref, size_t* nonfinite) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++*nonfinite;
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

Status upload_new(HipDevice& dev, const void* src, size_t bytes, DeviceBuffer* b) {
    Status s = dev.alloc_device(bytes, b);
    if (!s.ok()) return s;
    return dev.compute_stream().upload_sync(src, b->view(), bytes);
}

}  // namespace fitq2_pf_p33_test

void test_fitq2_pf_p33_moe(HipDevice& dev) {
    using namespace fitq2_pf_p33_test;
    constexpr uint32_t kE = 16u, kTopk = 8u, kH = 2048u, kI = 256u;
    HipStream& st = dev.compute_stream();
    void*      h  = st.native_handle();
    uint32_t   rng = 0x9F33A001u;

    const uint32_t os13 = (2u * kI + 31u) >> 5;
    const uint32_t os2  = (kH + 31u) >> 5;
    const uint32_t sin2 = (kI + 31u) >> 5;
    const uint32_t nb_h = kH / 128u;
    const uint32_t nb_i = kI / 128u;

    for (uint32_t suite = 0u; suite < 2u; ++suite) {
        std::vector<uint32_t>        slab13, slab2;
        std::vector<Fitq2ExpertDesc> desc13(kE), desc2(kE);
        std::vector<float>           sr13(kE * 2u * kI), sr2(kE * kH);
        std::vector<uint32_t>        h_os13(kE * os13), h_os2(kE * os2), h_sin2(kE * sin2);
        uint32_t                     code_mask = 0u;
        for (uint32_t e = 0u; e < kE; ++e) {
            const uint32_t      ct = (suite == 0u) ? (7u + e % 6u) : (e % kFitq2NumCodeTypes);
            const Fitq2CodeType c  = static_cast<Fitq2CodeType>(ct);
            code_mask |= 1u << ct;
            const auto a = make_packed_matrix_input_major(c, 2u * kI, kH, rng);
            const auto b = make_packed_matrix_input_major(c, kH, kI, rng);
            desc13[e].payload_offset_u32 = slab13.size();
            desc2[e].payload_offset_u32  = slab2.size();
            desc13[e].unit = desc2[e].unit           = fitq2_code_spec(c)->default_unit;
            desc13[e].code_type = desc2[e].code_type = static_cast<uint8_t>(c);
            slab13.insert(slab13.end(), a.begin(), a.end());
            slab2.insert(slab2.end(), b.begin(), b.end());
            const auto s13 = make_random_srow(2u * kI, rng);
            const auto s2  = make_random_srow(kH, rng);
            std::copy(s13.begin(), s13.end(), sr13.begin() + static_cast<ptrdiff_t>(e) * 2 * kI);
            std::copy(s2.begin(), s2.end(), sr2.begin() + static_cast<ptrdiff_t>(e) * kH);
            const auto o13 = make_random_signs(2u * kI, rng);
            const auto o2  = make_random_signs(kH, rng);
            const auto i2  = make_random_signs(kI, rng);
            std::copy(o13.begin(), o13.end(), h_os13.begin() + static_cast<ptrdiff_t>(e) * os13);
            std::copy(o2.begin(), o2.end(), h_os2.begin() + static_cast<ptrdiff_t>(e) * os2);
            std::copy(i2.begin(), i2.end(), h_sin2.begin() + static_cast<ptrdiff_t>(e) * sin2);
        }
        const auto h_sig = make_random_signs(kH, rng);

        DeviceBuffer d_slab13, d_slab2, d_desc13, d_desc2, d_sr13, d_sr2, d_os13, d_os2, d_sin2, d_sig;
        CHECK_OK(upload_new(dev, slab13.data(), slab13.size() * 4u, &d_slab13));
        CHECK_OK(upload_new(dev, slab2.data(), slab2.size() * 4u, &d_slab2));
        CHECK_OK(upload_new(dev, desc13.data(), desc13.size() * sizeof(Fitq2ExpertDesc), &d_desc13));
        CHECK_OK(upload_new(dev, desc2.data(), desc2.size() * sizeof(Fitq2ExpertDesc), &d_desc2));
        CHECK_OK(upload_new(dev, sr13.data(), sr13.size() * 4u, &d_sr13));
        CHECK_OK(upload_new(dev, sr2.data(), sr2.size() * 4u, &d_sr2));
        CHECK_OK(upload_new(dev, h_os13.data(), h_os13.size() * 4u, &d_os13));
        CHECK_OK(upload_new(dev, h_os2.data(), h_os2.size() * 4u, &d_os2));
        CHECK_OK(upload_new(dev, h_sin2.data(), h_sin2.size() * 4u, &d_sin2));
        CHECK_OK(upload_new(dev, h_sig.data(), h_sig.size() * 4u, &d_sig));
        const auto* d13 = static_cast<const Fitq2ExpertDesc*>(d_desc13.dev_ptr());
        const auto* d2  = static_cast<const Fitq2ExpertDesc*>(d_desc2.dev_ptr());

        for (const uint32_t T : {300u, 512u}) {
            const uint32_t P = T * kTopk;
            const auto h_x = make_random_bf16(static_cast<size_t>(T) * kH, 1.0f, rng);
            std::vector<int32_t> eids(P);
            std::vector<float>   ewts(P);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t k = 0u; k < kTopk; ++k) {
                    eids[t * kTopk + k] = static_cast<int32_t>((t * 3u + k * 2u + (t >> 4)) % kE);
                    ewts[t * kTopk + k] = 0.05f + 0.03f * static_cast<float>(k);
                }
            }

            DeviceBuffer d_x, d_eids, d_wts, d_cnt, d_off, d_pos, d_src, d_tile, d_a8, d_sc, d_ws, d_part;
            DeviceBuffer d_mid_a8[2], d_mid_sc[2], d_mid_ws[2], d_yp, d_rt;
            CHECK_OK(upload_new(dev, h_x.data(), h_x.size() * 2u, &d_x));
            CHECK_OK(upload_new(dev, eids.data(), eids.size() * 4u, &d_eids));
            CHECK_OK(upload_new(dev, ewts.data(), ewts.size() * 4u, &d_wts));
            CHECK_OK(dev.alloc_device(kE * 4u, &d_cnt));
            CHECK_OK(dev.alloc_device((kE + 1u) * 4u, &d_off));
            CHECK_OK(dev.alloc_device(P * 4u, &d_pos));
            CHECK_OK(dev.alloc_device(P * 4u, &d_src));
            CHECK_OK(dev.alloc_device(fitq_moe_tile_ws_bytes(P, kE), &d_tile));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * kH, &d_a8));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * nb_h * 4u, &d_sc));
            CHECK_OK(dev.alloc_device(T * 4u, &d_ws));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * nb_i * 4u, &d_part));
            for (uint32_t i = 0u; i < 2u; ++i) {
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * kI, &d_mid_a8[i]));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * nb_i * 4u, &d_mid_sc[i]));
                CHECK_OK(dev.alloc_device(P * 4u, &d_mid_ws[i]));
            }
            CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * kH * 2u, &d_yp));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * kH * 4u, &d_rt));

            launch_fitq2_rotate_quant_a8_b128(h, d_x.dev_ptr(), d_sig.dev_ptr(), d_a8.dev_ptr(), d_sc.dev_ptr(),
                                              d_ws.dev_ptr(), T, kH, 128u, 128u);
            launch_fitq_moe_group_prep(h, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, kE, kTopk);

            Fitq2MoeParams p13{};
            p13.num_rows    = T;
            p13.num_experts = kE;
            p13.topk        = kTopk;
            p13.hidden_size = kH;
            p13.inter_size  = kI;
            p13.activation  = FitqMoeActivation::SiluSwiglu;
            p13.code_mask   = code_mask;
            const Fitq2MoeParams p2 = p13;

            auto run_w13 = [&](bool v3, bool reuse, uint32_t slot) -> bool {
                Fitq2MoeParams q = p13;
                q.reuse_tiles    = reuse;
                auto* fn         = v3 ? &launch_fitq2_moe_w13_i8_pf_v3 : &launch_fitq2_moe_w13_i8_pf_v2;
                return fn(h, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), d_wts.dev_ptr(), d_src.dev_ptr(),
                          d_off.dev_ptr(), d_slab13.dev_ptr(), d13, d_sr13.dev_ptr(), d_os13.dev_ptr(),
                          d_sin2.dev_ptr(), 128u, d_tile.dev_ptr(), d_part.dev_ptr(), d_mid_a8[slot].dev_ptr(),
                          d_mid_sc[slot].dev_ptr(), d_mid_ws[slot].dev_ptr(), P, T, q);
            };
            auto run_w2 = [&](bool v3, bool atomic, uint32_t slot) -> bool {
                Fitq2MoeParams q = p2;
                q.reuse_tiles    = true;
                auto* fn         = v3 ? &launch_fitq2_moe_w2_i8_pf_v3 : &launch_fitq2_moe_w2_i8_pf_v2;
                return fn(h, d_mid_a8[slot].dev_ptr(), d_mid_sc[slot].dev_ptr(), d_mid_ws[slot].dev_ptr(),
                          d_off.dev_ptr(), d_slab2.dev_ptr(), d2, d_sr2.dev_ptr(), d_os2.dev_ptr(), d_tile.dev_ptr(),
                          d_yp.dev_ptr(), atomic, d_src.dev_ptr(), d_rt.dev_ptr(), false, P, T, q);
            };
            // `[P, I]` activations reconstructed from A8 + per-block scale, and the per-pair `wsuma`.
            auto read_mid = [&](uint32_t slot, std::vector<float>* a, std::vector<float>* ws) -> Status {
                std::vector<int8_t> q(static_cast<size_t>(P) * kI);
                std::vector<float>  sc(static_cast<size_t>(P) * nb_i);
                ws->resize(P);
                Status s = st.synchronize();
                if (s.ok()) s = st.download_sync(d_mid_a8[slot].view(), q.data(), q.size());
                if (s.ok()) s = st.download_sync(d_mid_sc[slot].view(), sc.data(), sc.size() * 4u);
                if (s.ok()) s = st.download_sync(d_mid_ws[slot].view(), ws->data(), ws->size() * 4u);
                a->resize(q.size());
                for (size_t i = 0; i < q.size(); ++i) {
                    (*a)[i] = static_cast<float>(q[i]) * sc[(i / kI) * nb_i + (i % kI) / 128u];
                }
                return s;
            };
            auto combine_read = [&](std::vector<float>* out) -> Status {
                launch_fitq_moe_scatter_combine_bf16(h, d_yp.dev_ptr(), d_pos.dev_ptr(), d_rt.dev_ptr(), T, kTopk, kH,
                                                     true, nullptr);
                out->resize(static_cast<size_t>(T) * kH);
                Status s = st.synchronize();
                if (!s.ok()) return s;
                return st.download_sync(d_rt.view(), out->data(), out->size() * 4u);
            };
            auto read_yp = [&](std::vector<float>* out) -> Status {
                std::vector<uint16_t> y(static_cast<size_t>(P) * kH);
                Status s = st.synchronize();
                if (s.ok()) s = st.download_sync(d_yp.view(), y.data(), y.size() * 2u);
                *out = bf16_vec_to_f32(y);
                return s;
            };

            std::vector<float> a_ref, ws_ref, a_new, ws_new, y_ref, y_new, rt_ref, rt_new;
            CHECK(run_w13(false, false, 0u), "w13 v2 rejected");
            CHECK(run_w13(true, true, 1u), "w13 v3 (shared tile list) rejected");
            CHECK_OK(read_mid(0u, &a_ref, &ws_ref));
            CHECK_OK(read_mid(1u, &a_new, &ws_new));
            size_t       bad = 0;
            const double e_a = rel_l2(a_new, a_ref, &bad);
            const double e_w = rel_l2(ws_new, ws_ref, &bad);
            CHECK(bad == 0 && e_a < 1e-3 && e_w < 1e-3, "w13 v3 suite=%u T=%u rel_l2 mid=%.3g wsuma=%.3g nonfinite=%zu",
                  suite, T, e_a, e_w, bad);
            CHECK(run_w13(true, false, 1u), "w13 v3 (own tile list) rejected");
            CHECK_OK(read_mid(1u, &a_new, &ws_new));
            const double e_a2 = rel_l2(a_new, a_ref, &bad);
            CHECK(bad == 0 && e_a2 < 1e-3, "w13 v3 own tiles suite=%u T=%u rel_l2=%.3g", suite, T, e_a2);

            // `w2` alone: identical (v2) inputs.
            CHECK(run_w2(false, false, 0u), "w2 v2 rejected");
            CHECK_OK(read_yp(&y_ref));
            CHECK_OK(combine_read(&rt_ref));
            CHECK(run_w2(true, false, 0u), "w2 v3 rejected");
            CHECK_OK(read_yp(&y_new));
            const double e_y = rel_l2(y_new, y_ref, &bad);
            CHECK(bad == 0 && e_y < 1e-3, "w2 v3 suite=%u T=%u rel_l2=%.3g nonfinite=%zu", suite, T, e_y, bad);
            CHECK(run_w2(true, true, 0u), "w2 v3 atomic rejected");
            rt_new.resize(rt_ref.size());
            CHECK_OK(st.synchronize());
            CHECK_OK(st.download_sync(d_rt.view(), rt_new.data(), rt_new.size() * 4u));
            const double e_at = rel_l2(rt_new, rt_ref, &bad);
            CHECK(bad == 0 && e_at < 1e-3, "w2 v3 atomic suite=%u T=%u rel_l2=%.3g", suite, T, e_at);

            // End to end: v3 `w13` -> v3 `w2`.
            CHECK(run_w2(true, false, 1u), "w2 v3 (v3 mid) rejected");
            CHECK_OK(combine_read(&rt_new));
            const double e_e2e = rel_l2(rt_new, rt_ref, &bad);
            CHECK(bad == 0 && e_e2e < 1e-3, "v3 end-to-end suite=%u T=%u rel_l2=%.3g", suite, T, e_e2e);
            std::printf("    fitq2 p33 moe suite=%u T=%u rel_l2: mid=%.2g w2=%.2g e2e=%.2g\n", suite, T, e_a, e_y,
                        e_e2e);
        }
    }
}

void test_fitq2_pf_p33_combine(HipDevice& dev) {
    using namespace fitq2_pf_p33_test;
    HipStream& st = dev.compute_stream();
    void*      h  = st.native_handle();
    uint32_t   rng = 0x9F33C002u;

    for (const uint32_t topk : {8u, 4u}) {
        for (const uint32_t H : {512u, 2048u}) {
            for (const uint32_t T : {1u, 17u, 512u}) {
                const uint32_t P  = T * topk;
                const size_t   ne = static_cast<size_t>(T) * H;
                const auto h_yp   = make_random_bf16(static_cast<size_t>(P) * H, 1.0f, rng);
                std::vector<int32_t> pos(P);
                for (uint32_t i = 0u; i < P; ++i) pos[i] = static_cast<int32_t>(i);
                for (uint32_t i = P - 1u; i > 0u; --i) std::swap(pos[i], pos[xorshift32(rng) % (i + 1u)]);
                for (uint32_t i = 0u; i < P; i += 11u) pos[i] = -1;
                if (T > 1u) {
                    for (uint32_t k = 0u; k < topk; ++k) pos[topk + k] = -1;  // row 1: no valid pair
                }
                std::vector<float> dn(ne), sg(T);
                for (auto& v : dn) v = static_cast<float>(static_cast<int32_t>(xorshift32(rng) & 0xFFFFFu) - 0x80000) /
                                       131072.0f;
                for (auto& v : sg) v = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65536.0f;

                DeviceBuffer d_yp, d_pos, d_dn, d_sg, d_rt, d_out;
                CHECK_OK(upload_new(dev, h_yp.data(), h_yp.size() * 2u, &d_yp));
                CHECK_OK(upload_new(dev, pos.data(), pos.size() * 4u, &d_pos));
                CHECK_OK(upload_new(dev, dn.data(), dn.size() * 4u, &d_dn));
                CHECK_OK(upload_new(dev, sg.data(), sg.size() * 4u, &d_sg));
                CHECK_OK(dev.alloc_device(ne * 4u, &d_rt));
                CHECK_OK(dev.alloc_device(ne * 4u, &d_out));

                launch_fitq_moe_scatter_combine_bf16(h, d_yp.dev_ptr(), d_pos.dev_ptr(), d_rt.dev_ptr(), T, topk, H,
                                                     true, nullptr);
                std::vector<float> ref(ne);
                CHECK_OK(st.synchronize());
                CHECK_OK(st.download_sync(d_rt.view(), ref.data(), ne * 4u));
                for (size_t i = 0; i < ne; ++i) {
                    const volatile float prod = sg[i / H] * dn[i];  // rounded before the add, as in the kernel
                    ref[i]                    = ref[i] + prod;
                }

                CHECK(launch_fitq_moe_scatter_combine_shared_scale_add_p33(
                          h, d_yp.dev_ptr(), d_pos.dev_ptr(), d_dn.dev_ptr(), d_sg.dev_ptr(), d_out.dev_ptr(), T, topk,
                          H, true),
                      "p33 combine F32 rejected");
                std::vector<float> got(ne);
                CHECK_OK(st.synchronize());
                CHECK_OK(st.download_sync(d_out.view(), got.data(), ne * 4u));
                for (size_t i = 0; i < ne; ++i) {
                    CHECK(f32_bits(got[i]) == f32_bits(ref[i]),
                          "p33 combine F32 topk=%u H=%u T=%u i=%zu got=%.9g ref=%.9g", topk, H, T, i,
                          static_cast<double>(got[i]), static_cast<double>(ref[i]));
                }

                CHECK(launch_fitq_moe_scatter_combine_shared_scale_add_p33(
                          h, d_yp.dev_ptr(), d_pos.dev_ptr(), d_dn.dev_ptr(), d_sg.dev_ptr(), d_out.dev_ptr(), T, topk,
                          H, false),
                      "p33 combine BF16 rejected");
                std::vector<uint16_t> got_bf(ne);
                CHECK_OK(st.synchronize());
                CHECK_OK(st.download_sync(d_out.view(), got_bf.data(), ne * 2u));
                for (size_t i = 0; i < ne; ++i) {
                    CHECK(got_bf[i] == host_f32_to_bf16_rne(ref[i]), "p33 combine BF16 topk=%u H=%u T=%u i=%zu", topk, H,
                          T, i);
                }
            }
        }
    }
}

void test_fitq2_pf_p33(HipDevice& dev) {
    const int before = g_failures;
    if (fitq2_pf_comb_shared_p33_enabled()) test_fitq2_pf_p33_combine(dev);
    if (g_failures == before) test_fitq2_pf_p33_moe(dev);
    if (g_failures == before) std::printf("  [PASS] FITQ 2.0 P33 MoE prefill v3 + fused combine\n");
}
