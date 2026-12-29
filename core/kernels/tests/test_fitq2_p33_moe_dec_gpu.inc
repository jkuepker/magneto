// core/kernels/tests/test_fitq2_p33_moe_dec_gpu.inc — GPU Property Tests for Phase 33 FITQ 2.0 MoE Decode
//
// NOT a standalone TU. `#include`d inside the anonymous namespace of `core/kernels/tests/test_fitq2_kernels_gpu.cpp`
// right before the closing `} // namespace`, and invoked in `main()` via `test_fitq2_p33_moe_dec(*dev);`.
//
// Coverage (`H=2048, I=256, topk=8, E=80`; hot-only `fq2p5..fq5` AND hot+cold `fq0p5..fq6` routed suites):
//   1. Eligibility rejections (`T=9` split2, mismatched shared kinds, `P > 128`).
//   2. `T=1,2,4,8`: `w13_split2` 0-bit-diff vs `launch_fitq2_moe_w13_dec_unified` (`mid_a8`, `mid_scale_blk`,
//      `mid_wsuma`, shared `mid_bf16`, `sg`), shared none / Plain8 / fq5 / fq6, `Is = 256 / 512`, colliding and unique
//      experts plus one `-1` (skipped) slot.
//   3. `T=8`: `c16_w13 + c16_w2` 0-bit-diff vs P31 `w13_dec_unified + w2_comb`.
//   4. `T=9,16`: `c16_w13 + c16_w2` vs legacy grouped `fitq2_wmma` path (`rel_l2 < 5e-4`, zero nonfinite).

} // namespace
#include "fitq2_p31_moe.hpp"
#include "fitq2_p33_moe_dec.hpp"
namespace {

namespace fitq2_p33_moe_test {

struct OverrideGuard {
    OverrideGuard() = default;
    ~OverrideGuard() {
        fitq2_p31_moe_set_dec_override_for_test(-1);
        fitq2_p31_moe_set_w13_sk_max_t_override_for_test(-1);
        fitq2_p31_moe_set_w2_comb_min_t_override_for_test(-1);
        fitq2_p33_set_w13_split2_override_for_test(-1);
        fitq2_p33_set_w13_split2_min_t_override_for_test(-1);
        fitq2_p33_set_moe_c16_override_for_test(-1);
        fitq2_p33_set_moe_c16_min_t_override_for_test(-1);
    }
    OverrideGuard(const OverrideGuard&)            = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
};

constexpr uint32_t kH    = 2048u;
constexpr uint32_t kI    = 256u;
constexpr uint32_t kE    = 80u;
constexpr uint32_t kTopk = 8u;
constexpr uint32_t kTMax = 16u;
constexpr uint32_t kPMax = kTMax * kTopk;

template <class T>
bool upload_new(HipDevice& dev, HipStream& st, const std::vector<T>& h, DeviceBuffer* d) {
    const size_t n = h.size() * sizeof(T);
    return dev.alloc_device(n, d).ok() && st.upload_sync(h.data(), d->view(), n).ok();
}

std::vector<uint8_t> download_bytes(HipStream& st, DeviceBuffer& d, size_t n, bool* ok) {
    std::vector<uint8_t> h(n);
    if (!st.download_sync(d.view(0, n), h.data(), n).ok()) *ok = false;
    return h;
}

} // namespace fitq2_p33_moe_test

void test_fitq2_p33_moe_dec(HipDevice& dev) {
    using namespace fitq2_p33_moe_test;
    OverrideGuard guard;
    HipStream&    st  = dev.compute_stream();
    void* const   s   = st.native_handle();
    uint32_t      rng = 0xF2330001u;

    fitq2_p31_moe_set_dec_override_for_test(1);
    fitq2_p31_moe_set_w13_sk_max_t_override_for_test(0); // reference = true 1-launch unified
    fitq2_p31_moe_set_w2_comb_min_t_override_for_test(1);
    fitq2_p33_set_w13_split2_override_for_test(1);
    fitq2_p33_set_w13_split2_min_t_override_for_test(1);
    fitq2_p33_set_moe_c16_override_for_test(1);
    fitq2_p33_set_moe_c16_min_t_override_for_test(1);

    // 1. Eligibility rejections
    {
        Fitq2MoeParams p{};
        p.num_rows = 16u; p.num_experts = kE; p.topk = kTopk; p.hidden_size = kH; p.inter_size = kI;
        p.rot_in = 128u; p.rot_out = 128u; p.a8_block_size = 128u;
        CHECK(fitq2_p33_moe_c16_eligible(p, p, 128u), "c16 T=16 must be eligible");
        CHECK(!fitq2_p33_moe_c16_eligible(p, p, 256u), "c16 w2_rot_in=256 must be rejected");
        Fitq2MoeParams bad = p; bad.num_rows = 17u;
        CHECK(!fitq2_p33_moe_c16_eligible(bad, bad, 128u), "c16 T=17 must be rejected");
        bad = p; bad.topk = 16u;
        CHECK(!fitq2_p33_moe_c16_eligible(bad, bad, 128u), "c16 P > 128 must be rejected");
        fitq2_p33_set_moe_c16_override_for_test(0);
        CHECK(!fitq2_p33_moe_c16_eligible(p, p, 128u), "c16 gate=0 must reject");
        fitq2_p33_set_moe_c16_override_for_test(1);
    }

    // Routing: k < 4 -> experts 0..3 shared by ALL tokens (rows = T, WMMA), k >= 4 -> unique experts (rows = 1).
    std::vector<int32_t> h_eids(kPMax);
    std::vector<float>   h_ewts(kPMax);
    for (uint32_t t = 0u; t < kTMax; ++t) {
        for (uint32_t k = 0u; k < kTopk; ++k) {
            h_eids[t * kTopk + k] = static_cast<int32_t>((k < 4u) ? k : (8u + t * 4u + (k - 4u)));
            h_ewts[t * kTopk + k] = 0.08f + 0.03f * static_cast<float>((t + k) & 7u);
        }
    }
    std::vector<int32_t> h_eids_skip = h_eids;
    h_eids_skip[0 * kTopk + 6] = -1;
    h_eids_skip[1 * kTopk + 1] = -1;

    const auto h_x     = make_random_bf16(static_cast<size_t>(kTMax) * kH, 1.0f, rng);
    const auto h_sig   = make_random_signs(kH, rng);
    const auto h_ginp  = make_random_bf16(kH, 0.25f, rng);
    const auto h_sh_os = make_random_signs(512u, rng);
    const auto h_sh_sr = make_random_srow(512u, rng);

    DeviceBuffer d_x, d_sig, d_a8, d_sc, d_ws, d_eids, d_eids_skip, d_ewts, d_ginp, d_sh_os, d_sh_sr;
    CHECK(upload_new(dev, st, h_x, &d_x) && upload_new(dev, st, h_sig, &d_sig) &&
          upload_new(dev, st, h_eids, &d_eids) && upload_new(dev, st, h_eids_skip, &d_eids_skip) &&
          upload_new(dev, st, h_ewts, &d_ewts) && upload_new(dev, st, h_ginp, &d_ginp) &&
          upload_new(dev, st, h_sh_os, &d_sh_os) && upload_new(dev, st, h_sh_sr, &d_sh_sr),
          "P33 common input upload failed");
    CHECK_OK(dev.alloc_device(static_cast<size_t>(kTMax) * kH, &d_a8));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(kTMax) * (kH / 128u) * 4u, &d_sc));
    CHECK_OK(dev.alloc_device(kTMax * 4u, &d_ws));
    launch_fitq2_rotate_quant_a8_b128(s, d_x.dev_ptr(), d_sig.dev_ptr(), d_a8.dev_ptr(), d_sc.dev_ptr(),
                                      d_ws.dev_ptr(), kTMax, kH, 128u, 128u);

    // Shared gate/up payloads: [Is = 256/512][mode = Plain8, fq5, fq6]
    DeviceBuffer d_shw[2][3];
    for (uint32_t ii = 0u; ii < 2u; ++ii) {
        const uint32_t Is = 256u << ii;
        std::vector<uint8_t> p8(static_cast<size_t>(Is) * kH);
        for (auto& v : p8) v = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        const auto p5 = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, kH, rng);
        const auto p6 = make_packed_matrix_input_major(Fitq2CodeType::FQ6, Is, kH, rng);
        CHECK(upload_new(dev, st, p8, &d_shw[ii][0]) && upload_new(dev, st, p5, &d_shw[ii][1]) &&
              upload_new(dev, st, p6, &d_shw[ii][2]), "P33 shared weight upload failed");
    }

    constexpr size_t kMidA8 = static_cast<size_t>(kPMax) * kI;
    constexpr size_t kMidSc = static_cast<size_t>(kPMax) * 2u * 4u;
    constexpr size_t kMidWs = static_cast<size_t>(kPMax) * 4u;
    constexpr size_t kShMid = static_cast<size_t>(kTMax) * 512u * 2u;
    constexpr size_t kShSg  = static_cast<size_t>(kTMax) * 4u;
    constexpr size_t kY     = static_cast<size_t>(kTMax) * kH * 4u;

    DeviceBuffer d_ma8, d_msc, d_mws, d_shmid, d_shsg, d_part, d_ypair, d_y, d_midbf, d_tiles, d_cnt, d_off, d_pos,
        d_src;
    CHECK_OK(dev.alloc_device(kMidA8, &d_ma8));
    CHECK_OK(dev.alloc_device(kMidSc, &d_msc));
    CHECK_OK(dev.alloc_device(kMidWs, &d_mws));
    CHECK_OK(dev.alloc_device(kShMid, &d_shmid));
    CHECK_OK(dev.alloc_device(kShSg, &d_shsg));
    CHECK_OK(dev.alloc_device(kPMax * 8u, &d_part));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(kPMax) * kH * 2u, &d_ypair));
    CHECK_OK(dev.alloc_device(kY, &d_y));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(kPMax) * kI * 2u, &d_midbf));
    CHECK_OK(dev.alloc_device(1u << 20, &d_tiles));
    CHECK_OK(dev.alloc_device(kE * 4u, &d_cnt));
    CHECK_OK(dev.alloc_device((kE + 1u) * 4u, &d_off));
    CHECK_OK(dev.alloc_device(kPMax * 4u, &d_pos));
    CHECK_OK(dev.alloc_device(kPMax * 4u, &d_src));

    const std::vector<uint8_t> h_zero(std::max({kMidA8, kShMid, kY}), 0u);
    auto zero_outputs = [&]() -> bool {
        return st.upload_sync(h_zero.data(), d_ma8.view(), kMidA8).ok() &&
               st.upload_sync(h_zero.data(), d_msc.view(), kMidSc).ok() &&
               st.upload_sync(h_zero.data(), d_mws.view(), kMidWs).ok() &&
               st.upload_sync(h_zero.data(), d_shmid.view(), kShMid).ok() &&
               st.upload_sync(h_zero.data(), d_shsg.view(), kShSg).ok() &&
               st.upload_sync(h_zero.data(), d_y.view(), kY).ok();
    };

    for (int suite = 0; suite < 2; ++suite) {
        std::vector<uint32_t>        w13_slab, w2_slab;
        std::vector<Fitq2ExpertDesc> h_d13(kE), h_d2(kE);
        std::vector<float>           h_sr13, h_sr2;
        std::vector<uint32_t>        h_os13, h_os2, h_sin2;
        uint32_t                     mask13 = 0u, mask2 = 0u;
        for (uint32_t e = 0u; e < kE; ++e) {
            const uint32_t ct13 = (suite == 0) ? (7u + (e % 6u)) : (e % 15u);
            const uint32_t ct2  = (suite == 0) ? (7u + ((e + 2u) % 6u)) : ((e + 4u) % 15u);
            const auto     c13  = static_cast<Fitq2CodeType>(ct13);
            const auto     c2   = static_cast<Fitq2CodeType>(ct2);
            mask13 |= 1u << ct13;
            mask2  |= 1u << ct2;
            const auto a = make_packed_matrix_input_major(c13, 2u * kI, kH, rng);
            h_d13[e].payload_offset_u32 = w13_slab.size();
            h_d13[e].unit               = fitq2_code_spec(c13)->default_unit;
            h_d13[e].code_type          = static_cast<uint8_t>(ct13);
            w13_slab.insert(w13_slab.end(), a.begin(), a.end());
            const auto b = make_packed_matrix_input_major(c2, kH, kI, rng);
            h_d2[e].payload_offset_u32 = w2_slab.size();
            h_d2[e].unit               = fitq2_code_spec(c2)->default_unit;
            h_d2[e].code_type          = static_cast<uint8_t>(ct2);
            w2_slab.insert(w2_slab.end(), b.begin(), b.end());
            const auto sr13 = make_random_srow(2u * kI, rng);
            const auto sr2  = make_random_srow(kH, rng);
            const auto os13 = make_random_signs(2u * kI, rng);
            const auto os2  = make_random_signs(kH, rng);
            const auto sin2 = make_random_signs(kI, rng);
            h_sr13.insert(h_sr13.end(), sr13.begin(), sr13.end());
            h_sr2.insert(h_sr2.end(), sr2.begin(), sr2.end());
            h_os13.insert(h_os13.end(), os13.begin(), os13.end());
            h_os2.insert(h_os2.end(), os2.begin(), os2.end());
            h_sin2.insert(h_sin2.end(), sin2.begin(), sin2.end());
        }
        DeviceBuffer d_w13, d_w2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2;
        CHECK(upload_new(dev, st, w13_slab, &d_w13) && upload_new(dev, st, w2_slab, &d_w2) &&
              upload_new(dev, st, h_d13, &d_d13) && upload_new(dev, st, h_d2, &d_d2) &&
              upload_new(dev, st, h_sr13, &d_sr13) && upload_new(dev, st, h_sr2, &d_sr2) &&
              upload_new(dev, st, h_os13, &d_os13) && upload_new(dev, st, h_os2, &d_os2) &&
              upload_new(dev, st, h_sin2, &d_sin2), "P33 routed weight upload failed (suite=%d)", suite);
        const auto* d13 = static_cast<const Fitq2ExpertDesc*>(d_d13.dev_ptr());
        const auto* d2  = static_cast<const Fitq2ExpertDesc*>(d_d2.dev_ptr());

        Fitq2MoeParams p13{};
        p13.num_experts = kE; p13.topk = kTopk; p13.hidden_size = kH; p13.inter_size = kI;
        p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
        p13.activation = FitqMoeActivation::SiluSwiglu;
        p13.code_mask  = mask13;
        Fitq2MoeParams p2 = p13;
        p2.code_mask = mask2;

        auto make_sh = [&](uint32_t ii, int mode) {
            Fitq2SharedMlpArgs sp{};
            const uint32_t m    = static_cast<uint32_t>(mode);
            const bool     p8   = (mode == 0);
            const auto     code = (mode == 2) ? Fitq2CodeType::FQ6 : Fitq2CodeType::FQ5;
            sp.x_bf16        = d_x.dev_ptr();
            sp.gate_inp_bf16 = d_ginp.dev_ptr();
            sp.gate_payload  = d_shw[ii][m].dev_ptr();
            sp.up_payload    = d_shw[ii][m].dev_ptr();
            sp.gate_srow_f32 = d_sh_sr.dev_ptr();
            sp.up_srow_f32   = d_sh_sr.dev_ptr();
            sp.gate_osigns   = d_sh_os.dev_ptr();
            sp.up_osigns     = d_sh_os.dev_ptr();
            sp.gate_kind     = p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
            sp.up_kind       = sp.gate_kind;
            sp.gate_code     = code;
            sp.up_code       = code;
            sp.gate_unit     = p8 ? 1.0f : fitq2_code_spec(code)->default_unit;
            sp.up_unit       = sp.gate_unit;
            sp.gate_rot_out  = 128u;
            sp.up_rot_out    = 128u;
            sp.mid_bf16      = d_shmid.dev_ptr();
            sp.sg_f32        = d_shsg.dev_ptr();
            sp.Is            = 256u << ii;
            return sp;
        };

        // w13 stage: 0 = P31 unified, 1 = P33 split2, 2 = P33 c16.
        auto run_w13 = [&](int which, uint32_t T, DeviceBuffer& eids, const Fitq2SharedMlpArgs* sp) -> bool {
            p13.num_rows = T;
            if (which == 0) {
                return launch_fitq2_moe_w13_dec_unified(
                    s, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), eids.dev_ptr(), d_ewts.dev_ptr(), d_w13.dev_ptr(),
                    d13, d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u, nullptr, d_ma8.dev_ptr(),
                    d_msc.dev_ptr(), d_mws.dev_ptr(), p13, nullptr, 0u, sp);
            }
            if (which == 1) {
                return launch_fitq2_p33_moe_w13_split2(
                    s, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), eids.dev_ptr(), d_ewts.dev_ptr(), d_w13.dev_ptr(),
                    d13, d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u, nullptr, d_ma8.dev_ptr(),
                    d_msc.dev_ptr(), d_mws.dev_ptr(), p13, d_part.dev_ptr(), d_part.size(), sp);
            }
            return launch_fitq2_p33_moe_c16_w13(
                s, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), eids.dev_ptr(), d_ewts.dev_ptr(), d_w13.dev_ptr(),
                d13, d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u, nullptr, d_ma8.dev_ptr(),
                d_msc.dev_ptr(), d_mws.dev_ptr(), p13, d_part.dev_ptr(), d_part.size());
        };
        auto snapshot_w13 = [&](bool* ok) {
            std::vector<uint8_t> out;
            auto append = [&](DeviceBuffer& d, size_t n) {
                const auto v = download_bytes(st, d, n, ok);
                out.insert(out.end(), v.begin(), v.end());
            };
            append(d_ma8, kMidA8);
            append(d_msc, kMidSc);
            append(d_mws, kMidWs);
            append(d_shmid, kShMid);
            append(d_shsg, kShSg);
            return out;
        };

        // 2. split2 vs unified, 0-bit-diff
        fitq2_p33_moe_reset_counters_for_test();
        for (const uint32_t T : {1u, 2u, 4u, 8u}) {
            for (int mode = -1; mode < 3; ++mode) {
                for (uint32_t ii = 0u; ii < ((mode < 0) ? 1u : 2u); ++ii) {
                    for (DeviceBuffer* eids : {&d_eids, &d_eids_skip}) {
                        Fitq2SharedMlpArgs sp{};
                        if (mode >= 0) sp = make_sh(ii, mode);
                        const Fitq2SharedMlpArgs* sp_ptr = (mode >= 0) ? &sp : nullptr;
                        bool ok = zero_outputs();
                        CHECK(ok && run_w13(0, T, *eids, sp_ptr), "unified reference not launched (T=%u)", T);
                        const auto ref = snapshot_w13(&ok);
                        ok = ok && zero_outputs();
                        CHECK(ok && run_w13(1, T, *eids, sp_ptr), "split2 not launched (T=%u mode=%d)", T, mode);
                        const auto got = snapshot_w13(&ok);
                        CHECK(ok, "download failed");
                        CHECK(ref == got, "split2 != unified (suite=%d T=%u mode=%d Is=%u skip=%d)", suite, T, mode,
                              256u << ii, eids == &d_eids_skip ? 1 : 0);
                    }
                }
            }
        }
        const auto c2 = fitq2_p33_moe_counters();
        CHECK(c2.w13_split2 == 4u * 14u && c2.w13_split2_shared == 4u * 12u, "split2 counters mismatch");
        {
            Fitq2SharedMlpArgs sp = make_sh(0u, 1);
            sp.up_code = Fitq2CodeType::FQ6; // mismatched gate/up codes
            CHECK(!run_w13(1, 4u, d_eids, &sp), "split2 must reject mismatched shared codes");
            CHECK(!run_w13(1, 9u, d_eids, nullptr), "split2 must reject T=9");
        }

        // 3. c16 w13 + w2 vs P31 unified + comb at T=8, 0-bit-diff
        for (DeviceBuffer* eids : {&d_eids, &d_eids_skip}) {
            p2.num_rows = 8u;
            bool ok = zero_outputs();
            CHECK(ok && run_w13(0, 8u, *eids, nullptr), "unified reference not launched");
            const auto ref_mid = snapshot_w13(&ok);
            CHECK(launch_fitq2_moe_w2_comb_shared_dec(
                      s, d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), eids->dev_ptr(), d_w2.dev_ptr(), d2,
                      d_sr2.dev_ptr(), d_os2.dev_ptr(), d_y.dev_ptr(), true, p2),
                  "P31 w2 comb not launched");
            const auto ref_y = download_bytes(st, d_y, 8u * kH * 4u, &ok);
            ok = ok && zero_outputs();
            CHECK(ok && run_w13(2, 8u, *eids, nullptr), "c16 w13 not launched");
            const auto got_mid = snapshot_w13(&ok);
            CHECK(launch_fitq2_p33_moe_c16_w2(
                      s, d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), eids->dev_ptr(), d_w2.dev_ptr(), d2,
                      d_sr2.dev_ptr(), d_os2.dev_ptr(), d_y.dev_ptr(), true, p2, d_ypair.dev_ptr(), d_ypair.size()),
                  "c16 w2 not launched");
            const auto got_y = download_bytes(st, d_y, 8u * kH * 4u, &ok);
            CHECK(ok, "download failed");
            CHECK(ref_mid == got_mid, "c16 w13 != unified at T=8 (suite=%d)", suite);
            CHECK(ref_y == got_y, "c16 w2 != P31 w2 comb at T=8 (suite=%d)", suite);
        }

        // 4. c16 vs legacy grouped WMMA at T = 9, 16
        for (const uint32_t T : {9u, 16u}) {
            const uint32_t P = T * kTopk;
            p13.num_rows = T;
            p2.num_rows  = T;
            p13.reuse_tiles = false;
            p2.reuse_tiles  = true;
            bool ok = zero_outputs();
            CHECK(ok, "zero upload failed");
            launch_fitq_moe_group_prep(s, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, kE, kTopk);
            launch_fitq2_moe_w13_het_a8_wmma_gather(
                s, d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), d_ewts.dev_ptr(), d_src.dev_ptr(), d_off.dev_ptr(),
                d_w13.dev_ptr(), d13, d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), 128u, d_tiles.dev_ptr(),
                d_midbf.dev_ptr(), d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), P, T, p13);
            launch_fitq2_moe_w2_het_a8_wmma(s, d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), d_off.dev_ptr(),
                                            d_w2.dev_ptr(), d2, d_sr2.dev_ptr(), d_os2.dev_ptr(), d_tiles.dev_ptr(),
                                            d_ypair.dev_ptr(), P, T, p2);
            launch_fitq_moe_scatter_combine_bf16(s, d_ypair.dev_ptr(), d_pos.dev_ptr(), d_y.dev_ptr(), T, kTopk, kH,
                                                 /*out_is_f32=*/true, nullptr);
            std::vector<float> ref(static_cast<size_t>(T) * kH), got(ref.size());
            CHECK_OK(st.download_sync(d_y.view(0, ref.size() * 4u), ref.data(), ref.size() * 4u));

            ok = zero_outputs();
            CHECK(ok && run_w13(2, T, d_eids, nullptr), "c16 w13 not launched (T=%u)", T);
            CHECK(launch_fitq2_p33_moe_c16_w2(
                      s, d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), d_eids.dev_ptr(), d_w2.dev_ptr(), d2,
                      d_sr2.dev_ptr(), d_os2.dev_ptr(), d_y.dev_ptr(), true, p2, d_ypair.dev_ptr(), d_ypair.size()),
                  "c16 w2 not launched (T=%u)", T);
            CHECK_OK(st.download_sync(d_y.view(0, got.size() * 4u), got.data(), got.size() * 4u));

            double num = 0.0, den = 0.0;
            size_t bad = 0u;
            for (size_t i = 0u; i < ref.size(); ++i) {
                if (!std::isfinite(got[i])) ++bad;
                const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                num += d * d;
                den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double rel = std::sqrt(num / (den > 0.0 ? den : 1.0));
            CHECK(bad == 0u && den > 0.0 && rel < 5e-4, "c16 vs legacy (suite=%d T=%u): rel_l2=%g nonfinite=%zu",
                  suite, T, rel, bad);
        }
        CHECK_OK(st.synchronize());
    }

    std::printf("  [PASS] P33 FITQ2 MoE: w13 split2 0-bit vs unified, c16 w13+w2 0-bit (T=8) & legacy parity (T=9,16)\n");
}
