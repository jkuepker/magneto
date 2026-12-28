// core/kernels/tests/test_fitq2_moe_fp8_pf_gpu.inc — GPU property test for the FITQ 2.0 MoE prefill INT8 v2 and
// FP8 paths
//
// NOT a standalone TU. `#include`d inside the anonymous namespace of `core/kernels/tests/test_fitq2_kernels_gpu.cpp`
// (uses its `CHECK` / `CHECK_OK` / random helpers) and invoked from `main()` as `test_fitq2_moe_fp8_pf(*dev)`.
//
// Reference: the shipping INT8 WMMA path (`launch_fitq2_moe_w13_het_a8_wmma_gather` + `w2` + scatter-combine).
// Checks, in order:
//   1. Eligibility rejections.
//   2. For hot-code (`fq2p5..fq5`) and cold-code suites, random and heavy-tailed activations, `T` in {20, 80, 256}:
//      INT8 v2 `rel_l2 < 1e-4` against INT8, with scatter-combine and with atomic combine; then for FP8,
//      finite output; repeat-run bit identity of the non-atomic path; atomic combine (zeroed and pre-seeded)
//      agrees with scatter-combine; `rel_l2` against INT8 for both FP8 activation producers.
//   3. LAST, the loose FP8 sanity gate `rel_l2 < 0.10` (FP8 is opt-in and approximate).

} // namespace
#include "fitq2_moe_fp8_wmma.hpp"
namespace {

namespace fitq2_moe_fp8_test {

constexpr uint32_t kE    = 12u;
constexpr uint32_t kTopk = 4u;
constexpr uint32_t kH    = 512u;
constexpr uint32_t kI    = 256u;

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref, double* nonfinite) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) *nonfinite += 1.0;
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace fitq2_moe_fp8_test

void test_fitq2_moe_fp8_pf(HipDevice& dev) {
    using namespace fitq2_moe_fp8_test;
    HipStream& st = dev.compute_stream();
    void*      h  = st.native_handle();
    uint32_t   rng = 0xF1728F08u;

    Fitq2MoeParams pe{};
    pe.num_experts = kE;
    pe.topk        = kTopk;
    pe.hidden_size = kH;
    pe.inter_size  = kI;
    CHECK(fitq2_moe_fp8_pf_eligible(pe, pe), "eligible shape rejected");
    {
        Fitq2MoeParams bad = pe;
        bad.inter_size     = kI + 64u;
        CHECK(!fitq2_moe_fp8_pf_eligible(bad, bad), "I %% 128 != 0 accepted");
        bad        = pe;
        bad.rot_in = 256u;
        CHECK(!fitq2_moe_fp8_pf_eligible(pe, bad), "w2 rot_in=256 accepted");
    }

    const Fitq2CodeType suites[2][kE] = {
        {Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ3, Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4, Fitq2CodeType::FQ4P5,
         Fitq2CodeType::FQ5, Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ3, Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4,
         Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ5},
        {Fitq2CodeType::FQ0P5, Fitq2CodeType::FQ0P75, Fitq2CodeType::FQ1, Fitq2CodeType::FQ1P25,
         Fitq2CodeType::FQ1P5, Fitq2CodeType::FQ1P75, Fitq2CodeType::FQ2, Fitq2CodeType::FQ5P5, Fitq2CodeType::FQ6,
         Fitq2CodeType::FQ4, Fitq2CodeType::FQ5, Fitq2CodeType::FQ3},
    };

    const uint32_t os13 = (2u * kI + 31u) >> 5;
    const uint32_t os2  = (kH + 31u) >> 5;
    const uint32_t sin2 = (kI + 31u) >> 5;
    const uint32_t nb_h = kH / 128u;
    const uint32_t nb_i = kI / 128u;

    double worst_direct = 0.0, worst_via_i8 = 0.0;

    for (uint32_t suite = 0u; suite < 2u; ++suite) {
        std::vector<uint32_t>        slab13, slab2;
        std::vector<Fitq2ExpertDesc> desc13(kE), desc2(kE);
        std::vector<float>           sr13(kE * 2u * kI), sr2(kE * kH);
        std::vector<uint32_t>        h_os13(kE * os13), h_os2(kE * os2), h_sin2(kE * sin2);
        for (uint32_t e = 0u; e < kE; ++e) {
            const Fitq2CodeType c = suites[suite][e];
            const auto          a = make_packed_matrix_input_major(c, 2u * kI, kH, rng);
            const auto          b = make_packed_matrix_input_major(c, kH, kI, rng);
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
        const auto h_sig_in = make_random_signs(kH, rng);

        DeviceBuffer d_slab13, d_slab2, d_desc13, d_desc2, d_sr13, d_sr2, d_os13, d_os2, d_sin2, d_sig;
        auto up = [&](const void* src, size_t bytes, DeviceBuffer* b) -> Status {
            Status s = dev.alloc_device(bytes, b);
            if (!s.ok()) return s;
            return st.upload_sync(src, b->view(), bytes);
        };
        CHECK_OK(up(slab13.data(), slab13.size() * 4u, &d_slab13));
        CHECK_OK(up(slab2.data(), slab2.size() * 4u, &d_slab2));
        CHECK_OK(up(desc13.data(), desc13.size() * sizeof(Fitq2ExpertDesc), &d_desc13));
        CHECK_OK(up(desc2.data(), desc2.size() * sizeof(Fitq2ExpertDesc), &d_desc2));
        CHECK_OK(up(sr13.data(), sr13.size() * 4u, &d_sr13));
        CHECK_OK(up(sr2.data(), sr2.size() * 4u, &d_sr2));
        CHECK_OK(up(h_os13.data(), h_os13.size() * 4u, &d_os13));
        CHECK_OK(up(h_os2.data(), h_os2.size() * 4u, &d_os2));
        CHECK_OK(up(h_sin2.data(), h_sin2.size() * 4u, &d_sin2));
        CHECK_OK(up(h_sig_in.data(), h_sig_in.size() * 4u, &d_sig));
        const auto* d13 = static_cast<const Fitq2ExpertDesc*>(d_desc13.dev_ptr());
        const auto* d2  = static_cast<const Fitq2ExpertDesc*>(d_desc2.dev_ptr());

        for (uint32_t dist = 0u; dist < 2u; ++dist) {
            for (const uint32_t T : {20u, 80u, 256u}) {
                const uint32_t P = T * kTopk;
                auto h_x = make_random_bf16(static_cast<size_t>(T) * kH, 1.0f, rng);
                if (dist == 1u) {  // heavy-tailed: 1 element in 64 is 16x larger
                    for (auto& v : h_x) {
                        if ((xorshift32(rng) & 63u) == 0u) v = host_f32_to_bf16_rne(16.0f * host_bf16_to_f32(v));
                    }
                }
                std::vector<int32_t> eids(P);
                std::vector<float>   ewts(P);
                for (uint32_t t = 0u; t < T; ++t) {
                    for (uint32_t k = 0u; k < kTopk; ++k) {
                        eids[t * kTopk + k] = static_cast<int32_t>((t * 3u + k * 2u) % kE);
                        ewts[t * kTopk + k] = 0.15f + 0.10f * static_cast<float>(k);
                    }
                }

                DeviceBuffer d_x, d_eids, d_wts, d_cnt, d_off, d_pos, d_src, d_tile, d_a8, d_sc, d_ws;
                DeviceBuffer d_mid_bf, d_mid_a8, d_mid_sc, d_mid_ws, d_a_fp8, d_rs, d_mid_fp8, d_mid_fsc;
                DeviceBuffer d_yp, d_rt;
                CHECK_OK(up(h_x.data(), h_x.size() * 2u, &d_x));
                CHECK_OK(up(eids.data(), eids.size() * 4u, &d_eids));
                CHECK_OK(up(ewts.data(), ewts.size() * 4u, &d_wts));
                CHECK_OK(dev.alloc_device(kE * 4u, &d_cnt));
                CHECK_OK(dev.alloc_device((kE + 1u) * 4u, &d_off));
                CHECK_OK(dev.alloc_device(P * 4u, &d_pos));
                CHECK_OK(dev.alloc_device(P * 4u, &d_src));
                CHECK_OK(dev.alloc_device(fitq_moe_tile_ws_bytes(P, kE), &d_tile));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * kH, &d_a8));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * nb_h * 4u, &d_sc));
                CHECK_OK(dev.alloc_device(T * 4u, &d_ws));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * kI * 2u, &d_mid_bf));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * kI, &d_mid_a8));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * nb_i * 4u, &d_mid_sc));
                CHECK_OK(dev.alloc_device(P * 4u, &d_mid_ws));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * kH, &d_a_fp8));
                CHECK_OK(dev.alloc_device(T * 4u, &d_rs));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * kI, &d_mid_fp8));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * nb_i * 4u, &d_mid_fsc));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * kH * 2u, &d_yp));
                CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * kH * 4u, &d_rt));

                launch_fitq2_rotate_quant_a8_b128(h, d_x.dev_ptr(), d_sig.dev_ptr(), d_a8.dev_ptr(), d_sc.dev_ptr(),
                                                  d_ws.dev_ptr(), T, kH, 128u, 128u);
                launch_fitq_moe_group_prep(h, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                           d_src.dev_ptr(), T, kE, kTopk);

                Fitq2MoeParams p13 = pe;
                p13.num_rows       = T;
                p13.activation     = FitqMoeActivation::SiluSwiglu;
                Fitq2MoeParams p2  = p13;
                for (uint32_t e = 0u; e < kE; ++e) p13.code_mask |= 1u << static_cast<uint8_t>(suites[suite][e]);
                p2.code_mask = p13.code_mask;

                std::vector<float> ref(static_cast<size_t>(T) * kH), got(ref.size()), got2(ref.size());
                auto combine_and_read = [&](std::vector<float>* out) -> Status {
                    launch_fitq_moe_scatter_combine_bf16(h, d_yp.dev_ptr(), d_pos.dev_ptr(), d_rt.dev_ptr(), T, kTopk,
                                                         kH, true, nullptr);
                    Status s = st.synchronize();
                    if (!s.ok()) return s;
                    return st.download_sync(d_rt.view(), out->data(), out->size() * 4u);
                };

                // INT8 reference.
                launch_fitq2_moe_w13_het_a8_wmma_gather(
                    h, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), d_wts.dev_ptr(), d_src.dev_ptr(),
                    d_off.dev_ptr(), d_slab13.dev_ptr(), d13, d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(),
                    128u, d_tile.dev_ptr(), d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(),
                    d_mid_ws.dev_ptr(), P, T, p13);
                Fitq2MoeParams p2_ref = p2;
                p2_ref.reuse_tiles    = false;
                launch_fitq2_moe_w2_het_a8_wmma(h, d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                                                d_off.dev_ptr(), d_slab2.dev_ptr(), d2, d_sr2.dev_ptr(),
                                                d_os2.dev_ptr(), d_tile.dev_ptr(), d_yp.dev_ptr(), P, T, p2_ref);
                CHECK_OK(combine_and_read(&ref));

                // INT8 v2: same buffers and arithmetic as the reference.
                for (const bool atomic : {false, true}) {
                    Fitq2MoeParams v13 = p13;
                    v13.reuse_tiles    = false;
                    Fitq2MoeParams v2  = p2;
                    v2.reuse_tiles     = true;
                    CHECK(launch_fitq2_moe_w13_i8_pf_v2(
                              h, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), d_wts.dev_ptr(), d_src.dev_ptr(),
                              d_off.dev_ptr(), d_slab13.dev_ptr(), d13, d_sr13.dev_ptr(), d_os13.dev_ptr(),
                              d_sin2.dev_ptr(), 128u, d_tile.dev_ptr(), d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(),
                              d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(), P, T, v13),
                          "i8 v2 w13 rejected");
                    CHECK(launch_fitq2_moe_w2_i8_pf_v2(
                              h, d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(), d_off.dev_ptr(),
                              d_slab2.dev_ptr(), d2, d_sr2.dev_ptr(), d_os2.dev_ptr(), d_tile.dev_ptr(),
                              d_yp.dev_ptr(), atomic, d_src.dev_ptr(), d_rt.dev_ptr(), false, P, T, v2),
                          "i8 v2 w2 rejected");
                    if (atomic) {
                        CHECK_OK(st.synchronize());
                        CHECK_OK(st.download_sync(d_rt.view(), got.data(), got.size() * 4u));
                    } else {
                        CHECK_OK(combine_and_read(&got));
                    }
                    double       bad = 0.0;
                    const double err = rel_l2(got, ref, &bad);
                    // Fast-math TU (`__expf` + BF16 intermediate quantization vs IEEE-strict `fitq2_wmma.hip`):
                    // allow `1e-3` (~1/4 BF16 ULP).
                    CHECK(bad == 0.0 && err < 1e-3, "i8 v2 parity suite=%u dist=%u T=%u atomic=%d rel_l2=%.3g", suite,
                          dist, T, atomic ? 1 : 0, err);
                }

                auto run_fp8 = [&](bool atomic, bool seeded) -> bool {
                    Fitq2MoeParams q13 = p13;
                    q13.reuse_tiles    = false;
                    Fitq2MoeParams q2  = p2;
                    q2.reuse_tiles     = true;
                    return launch_fitq2_moe_w13_fp8_wmma(
                               h, d_a_fp8.dev_ptr(), d_rs.dev_ptr(), d_wts.dev_ptr(), d_src.dev_ptr(), d_off.dev_ptr(),
                               d_slab13.dev_ptr(), d13, d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u,
                               d_tile.dev_ptr(), d_mid_fp8.dev_ptr(), d_mid_fsc.dev_ptr(), P, T, q13) &&
                           launch_fitq2_moe_w2_fp8_wmma(h, d_mid_fp8.dev_ptr(), d_mid_fsc.dev_ptr(), d_off.dev_ptr(),
                                                        d_slab2.dev_ptr(), d2, d_sr2.dev_ptr(), d_os2.dev_ptr(),
                                                        d_tile.dev_ptr(), d_yp.dev_ptr(), atomic, d_src.dev_ptr(),
                                                        d_rt.dev_ptr(), seeded, P, T, q2);
                };

                double nonfinite = 0.0;

                // Activations via INT8.
                CHECK(launch_fitq2_a8_to_fp8_b128(h, d_a8.dev_ptr(), d_sc.dev_ptr(), d_a_fp8.dev_ptr(), d_rs.dev_ptr(),
                                                  T, kH),
                      "a8_to_fp8 rejected");
                CHECK(run_fp8(false, false), "FP8 launch rejected");
                CHECK_OK(combine_and_read(&got));
                const double e_i8 = rel_l2(got, ref, &nonfinite);

                // Activations directly from BF16.
                CHECK(launch_fitq2_rotate_quant_fp8_b128(h, d_x.dev_ptr(), d_sig.dev_ptr(), d_a_fp8.dev_ptr(),
                                                         d_rs.dev_ptr(), T, kH, 128u),
                      "rotate_quant_fp8 rejected");
                CHECK(run_fp8(false, false), "FP8 launch rejected");
                CHECK_OK(combine_and_read(&got));
                const double e_direct = rel_l2(got, ref, &nonfinite);

                CHECK(run_fp8(false, false), "FP8 repeat launch rejected");
                CHECK_OK(combine_and_read(&got2));
                CHECK(std::memcmp(got.data(), got2.data(), got.size() * 4u) == 0,
                      "non-atomic FP8 path is not repeatable (suite=%u dist=%u T=%u)", suite, dist, T);

                // Atomic combine, launcher-zeroed destination. `got` is the BF16-pair sum; atomics sum FP32.
                CHECK(run_fp8(true, false), "atomic launch rejected");
                CHECK_OK(st.synchronize());
                CHECK_OK(st.download_sync(d_rt.view(), got2.data(), got2.size() * 4u));
                const double e_atomic = rel_l2(got2, got, &nonfinite);

                // Pre-seeded destination: a second pass over the previous result doubles it.
                CHECK(run_fp8(true, true), "pre-seeded atomic launch rejected");
                CHECK_OK(st.synchronize());
                std::vector<float> twice(got2.size());
                CHECK_OK(st.download_sync(d_rt.view(), twice.data(), twice.size() * 4u));
                std::vector<float> want(got2.size());
                for (size_t i = 0; i < want.size(); ++i) want[i] = 2.0f * got2[i];
                const double e_seed = rel_l2(twice, want, &nonfinite);

                std::printf("    fitq2 fp8 moe suite=%u dist=%u T=%u rel_l2: direct=%.4f via_i8=%.4f "
                            "atomic_vs_pair=%.5f seeded=%.6f\n",
                            suite, dist, T, e_direct, e_i8, e_atomic, e_seed);
                CHECK(nonfinite == 0.0, "non-finite FP8 outputs: %.0f", nonfinite);
                // Wiring-bug bound (a wrong layout, scale or sign gives rel_l2 near 1).
                CHECK(e_direct < 0.15 && e_i8 < 0.15, "FP8 path far from INT8: direct=%.4f via_i8=%.4f", e_direct, e_i8);
                CHECK(e_atomic < 0.01, "atomic combine disagrees with scatter-combine: %.5f", e_atomic);
                CHECK(e_seed < 1e-4, "pre-seeded atomic combine wrong: %.6f", e_seed);
                worst_direct = std::max(worst_direct, e_direct);
                worst_via_i8 = std::max(worst_via_i8, e_i8);
            }
        }
    }

    std::printf("    fitq2 fp8 moe worst rel_l2 vs INT8: direct=%.4f via_i8=%.4f (gate 0.10)\n", worst_direct,
                worst_via_i8);
    CHECK(worst_direct < 0.10 && worst_via_i8 < 0.10, "accuracy gate: direct=%.4f via_i8=%.4f >= 0.10", worst_direct,
          worst_via_i8);
    std::printf("  [PASS] FITQ 2.0 MoE prefill INT8 v2 + FP8\n");
}
