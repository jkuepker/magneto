// models/qwen4/tests/test_q4_subframe_sp_gpu.inc — GPU oracle tests for SubFrame-inspired levers:
//   1. Single system-scope release P2P bulk push/reduce/unpack (MAGNETO_Q4_P2P_SINGLE_FLAG=1) loopback oracle
//      across 8 consecutive epochs (F32, BF16, INT8_G64) verifying exact output + clean counter reset.
//   2. Persistent planar SP2 mHC (MAGNETO_Q4_PF_SP2=1) GPU oracle on even (T=256) and odd (T=257) chunks vs
//      launch_hc_write_read_f reference, plus 1-row final handoff oracle.
//   3. 1-Term FP16 WMMA 64x256x32 + DPP Top-8 prefill router (MAGNETO_Q4_PF_ROUTER_WMMA=1) GPU oracle vs
//      exact BF16 router + fast top-k/softmax (both renorm=true and renorm=false, M=64, 129, 256).
}  // namespace
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"
#include "../kernels/qwen4_subframe_sp_plan.hpp"
namespace {
namespace subframe_sp_q4t {

namespace mq = ::magneto::qwen4;
namespace kp = ::magneto::k_p2p;

inline float sf_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct OverrideGuard {
    ~OverrideGuard() {
        kp::p2p_set_single_flag_override_for_test(-1);
        mq::qwen4_set_pf_sp2_override_for_test(-1);
        mq::qwen4_router_set_pf_wmma_override_for_test(-1);
        mq::q4_set_verify_key_canon_override_for_test(-1);
        mq::q4_set_pf_aux_queue_override_for_test(-1);
    }
};

inline void single_flag_p2p_oracle() {
    Rng                rg(0x5F1001ULL);
    constexpr uint32_t T  = 512u;
    constexpr uint32_t H  = 2048u;
    const uint64_t     ne = uint64_t(T) * H;

    // Negative check: with single-flag disabled at create time, sf_recv is NOT allocated (0 VRAM overhead)
    // and explicit single-flag push cleanly returns an error instead of aliasing main-channel `recv`.
    {
        kp::p2p_set_single_flag_override_for_test(0);
        kp::P2PAllReduceState st_off;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, ne * 4u, 8u, &st_off));
        CHECK_OK(kp::p2p_allreduce_connect_loopback(st_off));
        CHECK(!st_off.sf_connected && !st_off.sf_recv.valid());
        auto                      d_dummy = dalloc(ne * 4u);
        kp::P2PSingleFlagPushArgs pa{};
        pa.input     = d_dummy.view();
        pa.num_elems = ne;
        pa.wire      = kp::P2PSfWire::F32;
        CHECK(!kp::launch_p2p_sf_push_signal(*gpu.st, st_off, pa).ok());
    }

    // Opt-in before create so the physically disjoint `sf_recv[2][slot_bytes]` ring is allocated & connected.
    kp::p2p_set_single_flag_override_for_test(1);
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, ne * 4u, 8u, &st));
    st.spin_limit = 4000000u;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK(st.sf_connected && st.sf_recv.valid());
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));

    std::vector<float> xin(ne), xin2(ne);
    for (float& f : xin) f = static_cast<float>(rg.gauss() * 1.25);
    for (float& f : xin2) f = static_cast<float>(rg.gauss() * 0.85 + 0.25);
    auto din   = dup(xin);
    auto din2  = dup(xin2);
    auto dout  = dalloc(ne * 4u);
    auto dout2 = dalloc(ne * 4u);
    auto dref  = dalloc(ne * 4u);
    auto dref2 = dalloc(ne * 4u);
    auto doutb = dalloc(ne * 2u);

    // Reference loopback (x + x) via existing launch_p2p_allreduce.
    kp::P2PAllReduceArgs ref_a{};
    ref_a.input     = din.view();
    ref_a.output    = dref.view();
    ref_a.num_elems = ne;
    ref_a.in_dtype  = kp::P2PDType::F32;
    ref_a.out_dtype = kp::P2PDType::F32;
    CHECK_OK(kp::launch_p2p_allreduce(*gpu.st, st, ref_a));
    kp::P2PAllReduceArgs ref_b = ref_a;
    ref_b.input                = din2.view();
    ref_b.output               = dref2.view();
    CHECK_OK(kp::launch_p2p_allreduce(*gpu.st, st, ref_b));
    sync();
    const auto h_ref  = dl<float>(dref.view(), ne);
    const auto h_ref2 = dl<float>(dref2.view(), ne);

    // 8 consecutive single-flag epochs (testing parity alternation 0/1 & counter self-reset).
    kp::p2p_reset_single_flag_launches_for_test();
    for (uint32_t ep = 0u; ep < 8u; ++ep) {
        kp::P2PAllReduceArgs sf_a = ref_a;
        sf_a.output               = dout.view();
        CHECK_OK(kp::launch_p2p_single_flag_allreduce(*gpu.st, st, sf_a));
    }
    sync();
    uint32_t err = 0u;
    CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &err));
    CHECK(err == 0u);
    CHECK(kp::p2p_single_flag_launches_for_test() == 8u);
    const auto h_got = dl<float>(dout.view(), ne);
    const bool exact = (h_got.size() == h_ref.size()) &&
                       (std::memcmp(h_got.data(), h_ref.data(), h_ref.size() * sizeof(float)) == 0);
    CHECK(exact);
    std::printf("  subframe single-flag P2P 8-epoch loopback F32 0-bit: %s\n", exact ? "PASS" : "FAIL");

    // 16-step interleaved main-channel + single-flag loopback check (proves disjoint `sf_recv` never aliases `recv`).
    bool interleave_ok = true;
    for (uint32_t step = 0u; step < 16u; ++step) {
        kp::P2PAllReduceArgs sf_a = ref_a;
        sf_a.output               = dout.view();
        kp::P2PAllReduceArgs mn_b = ref_b;
        mn_b.output               = dout2.view();
        if ((step & 1u) == 0u) {
            CHECK_OK(kp::launch_p2p_single_flag_allreduce(*gpu.st, st, sf_a));
            CHECK_OK(kp::launch_p2p_allreduce(*gpu.st, st, mn_b));
        } else {
            CHECK_OK(kp::launch_p2p_allreduce(*gpu.st, st, mn_b));
            CHECK_OK(kp::launch_p2p_single_flag_allreduce(*gpu.st, st, sf_a));
        }
    }
    sync();
    CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &err));
    CHECK(err == 0u);
    const auto h_il1 = dl<float>(dout.view(), ne);
    const auto h_il2 = dl<float>(dout2.view(), ne);
    interleave_ok    = (std::memcmp(h_il1.data(), h_ref.data(), h_ref.size() * sizeof(float)) == 0) &&
                       (std::memcmp(h_il2.data(), h_ref2.data(), h_ref2.size() * sizeof(float)) == 0);
    CHECK(interleave_ok);
    std::printf("  subframe main+single-flag 16-step interleaved 0-bit: %s\n", interleave_ok ? "PASS" : "FAIL");

    // [C2R2] BF16 wire + F32 output (SP2 reduce-scatter of an unrounded partial): y = x + bf16(x), local half exact.
    // BF16 output keeps the symmetric rounding of both halves.
    {
        auto bf16_rne = [](float v) {
            uint32_t u = 0u;
            std::memcpy(&u, &v, sizeof(u));
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        for (const bool out_bf16 : {false, true}) {
            kp::P2PSingleFlagPushArgs pb{};
            pb.input     = din.view();
            pb.num_elems = ne;
            pb.wire      = kp::P2PSfWire::BF16;
            CHECK_OK(kp::launch_p2p_sf_push_signal(*gpu.st, st, pb));
            kp::P2PSingleFlagReduceArgs rb{};
            rb.local_in  = din.view();
            rb.output    = out_bf16 ? doutb.view() : dout.view();
            rb.num_elems = ne;
            rb.wire      = kp::P2PSfWire::BF16;
            rb.out_bf16  = out_bf16;
            CHECK_OK(kp::launch_p2p_sf_wait_reduce(*gpu.st, st, rb));
            sync();
            size_t diff = 0u;
            if (out_bf16) {
                const auto got = dl<uint16_t>(doutb.view(), ne);
                for (size_t i = 0u; i < ne; ++i) {
                    const float w = sf_bf16_to_f32(bf16_rne(xin[i]));
                    diff += got[i] != bf16_rne(w + w);
                }
            } else {
                const auto got = dl<float>(dout.view(), ne);
                for (size_t i = 0u; i < ne; ++i) diff += got[i] != xin[i] + sf_bf16_to_f32(bf16_rne(xin[i]));
            }
            CHECK(diff == 0u);
            std::printf("  subframe single-flag BF16 wire -> %s: %s\n", out_bf16 ? "BF16" : "F32 (exact local)",
                        diff == 0u ? "PASS" : "FAIL");
        }
        CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &err));
        CHECK(err == 0u);
    }

    // INT8_G64 push + wait_reduce loopback check.
    kp::P2PSingleFlagPushArgs pa{};
    pa.input     = din.view();
    pa.num_elems = ne;
    pa.wire      = kp::P2PSfWire::INT8_G64;
    CHECK_OK(kp::launch_p2p_sf_push_signal(*gpu.st, st, pa));
    kp::P2PSingleFlagReduceArgs ra{};
    ra.local_in  = din.view();
    ra.output    = doutb.view();
    ra.num_elems = ne;
    ra.wire      = kp::P2PSfWire::INT8_G64;
    ra.out_bf16  = true;
    CHECK_OK(kp::launch_p2p_sf_wait_reduce(*gpu.st, st, ra));
    sync();
    CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &err));
    CHECK(err == 0u);
    const auto h_i8 = dl<uint16_t>(doutb.view(), ne);
    double     rel  = 0.0, ref_n = 0.0;
    for (size_t i = 0u; i < ne; ++i) {
        const double d = double(sf_bf16_to_f32(h_i8[i])) - double(h_ref[i]);
        rel += d * d;
        ref_n += double(h_ref[i]) * double(h_ref[i]);
    }
    const double rel_l2 = std::sqrt(rel / std::max(ref_n, 1e-12));
    CHECK(rel_l2 < 0.02);
    std::printf("  subframe single-flag P2P INT8_G64 loopback rel_l2=%.4e: %s\n", rel_l2,
                rel_l2 < 0.02 ? "PASS" : "FAIL");
}

inline void sp2_planar_mhc_oracle() {
    using namespace ::magneto::qwen4;
    Rng          rg(0x5F2002ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    auto         dnw    = dup(uni_bf16(rg, N, -0.5, 1.0));
    auto         dwd    = dup(rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N))));
    auto         dwu    = dup(rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR))));
    auto         dwi    = dup(rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N))));
    auto         dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4u), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights   hw{dnw.view(),    dwd.view(),   dwu.view(),  dwi.view(),  dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(), uint32_t(H), uint32_t(HC), uint32_t(LR)};
    HipBlasLtContext& bl = gpu.dev->blaslt();

    for (const uint32_t T : {256u, 257u}) {
        const auto         h0   = rand_bf16(rg, size_t(T) * N, 1.2);
        std::vector<float> inj0(size_t(T) * HC);
        for (float& v : inj0) v = static_cast<float>(rg.uni() * 2.0);
        std::vector<float> y0(size_t(T) * H);
        for (float& v : y0) v = static_cast<float>(rg.gauss() * 0.5);

        const uint64_t wsb   = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           dh_r  = dup(h0);
        auto           di_r  = dup(inj0);
        auto           dy    = dup(y0);
        auto           dx_r  = dalloc(size_t(T) * H * 2u);
        auto           ws_r  = dalloc(wsb);
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh_r.view(), dy.view(), Q4DType::F32, di_r.view(), dx_r.view(),
                                        ws_r.view(), T, kQ4RmsEps));
        sync();
        const auto ref_x = dl<uint16_t>(dx_r.view(), size_t(T) * H);
        const auto ref_h = dl<uint16_t>(dh_r.view(), size_t(T) * N);

        // [C2R2] The fused write + norm + down path leaves r_inv F32 [T, 4] at the start of the workspace.
        const bool has_ref_rinv = hc_write_read_f_supported(hw, dh_r.view(), dy.view(), Q4DType::F32, di_r.view(),
                                                            dx_r.view(), ws_r.view(), T);
        CHECK(has_ref_rinv);
        const auto ref_rinv = dl<float>(ws_r.view(), size_t(T) * HC);
        size_t     rinv_bad = 0u;

        // Simulate 2-rank SP2 split on the same GPU.
        std::vector<uint16_t> got_x(size_t(T) * H, 0u);
        std::vector<uint16_t> got_h(size_t(T) * N, 0u);
        const Sp2Partition    p0 = make_sp2_partition(T, 2u, 0u, true);
        const Sp2Partition    p1 = make_sp2_partition(T, 2u, 1u, true);
        for (const Sp2Partition& p : {p0, p1}) {
            auto dh_in   = dup(std::vector<uint16_t>(h0.begin() + size_t(p.local_off) * N,
                                                     h0.begin() + size_t(p.local_off + p.local_rows) * N));
            auto dinj_l  = dup(std::vector<float>(inj0.begin() + size_t(p.local_off) * HC,
                                                  inj0.begin() + size_t(p.local_off + p.local_rows) * HC));
            auto dy_l    = dup(std::vector<float>(y0.begin() + size_t(p.local_off) * H,
                                                  y0.begin() + size_t(p.local_off + p.local_rows) * H));
            auto dplanar = dalloc(p.planar_total_bytes);
            auto drinv   = dalloc(uint64_t(p.half_cap) * HC * 4u);
            auto dx_l    = dalloc(uint64_t(p.local_rows) * H * 2u);
            auto dws     = dalloc(uint64_t(p.half_cap) * LR * 4u);
            auto dh_out  = dalloc(uint64_t(p.local_rows) * N * 2u);

            CHECK_OK(launch_hc_interleaved_to_planar_sp2(*gpu.st, dh_in.view(), dplanar.view(), drinv.view(),
                                                         p.local_rows, p.half_cap, kQ4RmsEps));
            const DeviceView yv   = dy_l.view();
            const DeviceView injv = dinj_l.view();
            CHECK_OK(launch_hc_planar_collapse_sp2(*gpu.st, hw, dplanar.view(), drinv.view(), &yv, Q4DType::F32, &injv,
                                                   &injv, dx_l.view(), dws.view(), 0u, p.local_rows, p.half_cap,
                                                   kQ4RmsEps));
            CHECK_OK(launch_hc_planar_to_interleaved_sp2(*gpu.st, dplanar.view(), dh_out.view(), p.local_rows,
                                                         p.half_cap));
            sync();
            const auto rl = dl<float>(drinv.view(), size_t(p.local_rows) * HC);
            if (std::memcmp(rl.data(), ref_rinv.data() + size_t(p.local_off) * HC, rl.size() * sizeof(float)) != 0) {
                ++rinv_bad;
            }
            // The interleaved -> planar producer must match the in-place inject producer on the same final `h`.
            CHECK_OK(launch_hc_interleaved_to_planar_sp2(*gpu.st, dh_out.view(), dplanar.view(), drinv.view(),
                                                         p.local_rows, p.half_cap, kQ4RmsEps));
            sync();
            const auto r2 = dl<float>(drinv.view(), size_t(p.local_rows) * HC);
            if (std::memcmp(r2.data(), rl.data(), rl.size() * sizeof(float)) != 0) ++rinv_bad;
            const auto xl = dl<uint16_t>(dx_l.view(), size_t(p.local_rows) * H);
            const auto hl = dl<uint16_t>(dh_out.view(), size_t(p.local_rows) * N);
            std::memcpy(got_x.data() + size_t(p.local_off) * H, xl.data(), xl.size() * sizeof(uint16_t));
            std::memcpy(got_h.data() + size_t(p.local_off) * N, hl.data(), hl.size() * sizeof(uint16_t));
        }

        const bool h_exact = (std::memcmp(got_h.data(), ref_h.data(), ref_h.size() * 2u) == 0);
        double     rel_x   = 0.0, ref_xn = 0.0;
        for (size_t i = 0u; i < ref_x.size(); ++i) {
            const double d = double(sf_bf16_to_f32(got_x[i])) - double(sf_bf16_to_f32(ref_x[i]));
            rel_x += d * d;
            ref_xn += double(sf_bf16_to_f32(ref_x[i])) * double(sf_bf16_to_f32(ref_x[i]));
        }
        const double l2_x = std::sqrt(rel_x / std::max(ref_xn, 1e-12));
        CHECK(rinv_bad == 0u);
        std::printf("  subframe SP2 r_inv T=%u 0-bit vs SP2=OFF: %s\n", T, rinv_bad == 0u ? "PASS" : "FAIL");
        CHECK(h_exact && l2_x < 5e-3);
        std::printf("  subframe SP2 planar mHC T=%u h_0bit=%d x_rel_l2=%.3e: %s\n", T, h_exact ? 1 : 0, l2_x,
                    (h_exact && l2_x < 5e-3) ? "PASS" : "FAIL");
    }
}

// Multi-layer oracle: 3 chained SP2 sublayers with carried planar `h` / `inj`, then both end-of-chunk handoffs
// (1-row final and full materialization), vs the interleaved read_f -> write_read_f -> write_read_f -> write chain.
// Kernel-level: the graph's 2-GPU orchestration is covered by the CPU mirror in test_qwen4_subframe_sp.cpp.
inline void sp2_planar_multilayer_oracle() {
    using namespace ::magneto::qwen4;
    Rng              rg(0x5F2003ULL);
    const size_t     H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    constexpr size_t L = 3u;
    struct Mats {
        std::vector<uint16_t> nw, wd, wu, wi;
    };
    std::vector<Mats> mats(L);
    for (Mats& m : mats) {
        m.nw = uni_bf16(rg, N, -0.5, 1.0);
        m.wd = rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
        m.wu = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
        m.wi = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    }
    HipBlasLtContext& bl = gpu.dev->blaslt();
    auto rel_bf16        = [](const uint16_t* a, const uint16_t* b, size_t n) {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double r = double(sf_bf16_to_f32(b[i])), d = double(sf_bf16_to_f32(a[i])) - r;
            d2 += d * d;
            r2 += r * r;
        }
        return std::sqrt(d2 / std::max(r2, 1e-12));
    };

    // Per-layer weights (kept alive for the whole chain).
    auto dnw0 = dup(mats[0].nw), dnw1 = dup(mats[1].nw), dnw2 = dup(mats[2].nw);
    auto dwd0 = dup(mats[0].wd), dwd1 = dup(mats[1].wd), dwd2 = dup(mats[2].wd);
    auto dwu0 = dup(mats[0].wu), dwu1 = dup(mats[1].wu), dwu2 = dup(mats[2].wu);
    auto dwi0 = dup(mats[0].wi), dwi1 = dup(mats[1].wi), dwi2 = dup(mats[2].wi);
    auto qd0 = dalloc(LR * N), qd1 = dalloc(LR * N), qd2 = dalloc(LR * N);
    auto ds0 = dalloc(LR * 4u), ds1 = dalloc(LR * 4u), ds2 = dalloc(LR * 4u);
    auto qu0 = dalloc(N * LR), qu1 = dalloc(N * LR), qu2 = dalloc(N * LR);
    auto us0 = dalloc(N * 4u), us1 = dalloc(N * 4u), us2 = dalloc(N * 4u);
    const HcWeights hw[L] = {
        {dnw0.view(), dwd0.view(), dwu0.view(), dwi0.view(), qd0.view(), ds0.view(), qu0.view(), us0.view(),
         uint32_t(H), uint32_t(HC), uint32_t(LR)},
        {dnw1.view(), dwd1.view(), dwu1.view(), dwi1.view(), qd1.view(), ds1.view(), qu1.view(), us1.view(),
         uint32_t(H), uint32_t(HC), uint32_t(LR)},
        {dnw2.view(), dwd2.view(), dwu2.view(), dwi2.view(), qd2.view(), ds2.view(), qu2.view(), us2.view(),
         uint32_t(H), uint32_t(HC), uint32_t(LR)}};
    for (const HcWeights& w : hw) {
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, w.w_down, w.w_down_i8, w.w_down_s, uint32_t(LR), uint32_t(N)));
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, w.w_up, w.w_up_i8, w.w_up_s, uint32_t(N), uint32_t(LR)));
    }
    sync();

    for (const uint32_t T : {256u, 257u}) {
        const auto                      h0 = rand_bf16(rg, size_t(T) * N, 1.2);
        std::vector<std::vector<float>> y(L, std::vector<float>(size_t(T) * H));
        for (auto& v : y) {
            for (float& f : v) f = static_cast<float>(rg.gauss() * 0.5);
        }
        // Reference: interleaved, one rank.
        auto dh_r = dup(h0);
        auto di_r = dalloc(size_t(T) * HC * 4u);
        auto dx_r = dalloc(size_t(T) * H * 2u);
        auto ws_r = dalloc(hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        std::vector<std::vector<uint16_t>> ref_x;
        for (size_t l = 0u; l < L; ++l) {
            if (l == 0u) {
                CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw[l], dh_r.view(), dx_r.view(), di_r.view(), ws_r.view(), T,
                                          kQ4RmsEps));
                sync();
            } else {
                auto dy = dup(y[l - 1u]);
                CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw[l], dh_r.view(), dy.view(), Q4DType::F32, di_r.view(),
                                                dx_r.view(), ws_r.view(), T, kQ4RmsEps));
                sync();
            }
            ref_x.push_back(dl<uint16_t>(dx_r.view(), size_t(T) * H));
        }
        {
            auto dy = dup(y[L - 1u]);
            CHECK_OK(launch_hc_write(*gpu.st, dh_r.view(), dy.view(), Q4DType::F32, di_r.view(), T, uint32_t(H),
                                     uint32_t(HC)));
            sync();
        }
        const auto ref_h = dl<uint16_t>(dh_r.view(), size_t(T) * N);

        double worst_x = 0.0, h_err = 0.0, row_err = 0.0;
        for (uint32_t r = 0u; r < 2u; ++r) {
            const Sp2Partition p = make_sp2_partition(T, 2u, r, true);
            auto local_y         = [&](size_t l) {
                return std::vector<float>(y[l].begin() + size_t(p.local_off) * H,
                                          y[l].begin() + size_t(p.local_off + p.local_rows) * H);
            };
            auto dh_in   = dup(std::vector<uint16_t>(h0.begin() + size_t(p.local_off) * N,
                                                     h0.begin() + size_t(p.local_off + p.local_rows) * N));
            auto dplanar = dalloc(p.planar_total_bytes);
            auto drinv   = dalloc(uint64_t(p.half_cap) * HC * 4u);
            auto dinj    = dalloc(uint64_t(p.half_cap) * HC * 4u);
            auto dx_l    = dalloc(uint64_t(p.local_rows) * H * 2u);
            auto dws     = dalloc(uint64_t(p.half_cap) * LR * 4u);
            auto dh_out  = dalloc(uint64_t(p.local_rows) * N * 2u);
            CHECK_OK(launch_hc_interleaved_to_planar_sp2(*gpu.st, dh_in.view(), dplanar.view(), drinv.view(),
                                                         p.local_rows, p.half_cap, kQ4RmsEps));
            const DeviceView injv = dinj.view();
            for (size_t l = 0u; l < L; ++l) {
                auto             dy = dup(local_y(l == 0u ? 0u : l - 1u));
                const DeviceView yv = dy.view();
                CHECK_OK(launch_hc_planar_collapse_sp2(*gpu.st, hw[l], dplanar.view(), drinv.view(),
                                                       l == 0u ? nullptr : &yv, Q4DType::F32,
                                                       l == 0u ? nullptr : &injv, &injv, dx_l.view(), dws.view(), 0u,
                                                       p.local_rows, p.half_cap, kQ4RmsEps));
                sync();
                const auto xl = dl<uint16_t>(dx_l.view(), size_t(p.local_rows) * H);
                worst_x = std::max(worst_x, rel_bf16(xl.data(), ref_x[l].data() + size_t(p.local_off) * H, xl.size()));
            }
            auto             dy = dup(local_y(L - 1u));
            const DeviceView yv = dy.view();
            if (r == 1u) {  // 1-row final handoff: reads the planar state BEFORE the full inject below
                const uint32_t   lr   = p.last_row_local;
                auto             drow = dalloc(N * 2u);
                const DeviceView y1   = yv.slice(uint64_t(lr) * H * 4u, H * 4u);
                const DeviceView i1   = injv.slice(uint64_t(lr) * HC * 4u, HC * 4u);
                CHECK_OK(launch_hc_planar_1row_final_sp2(*gpu.st, dplanar.view(), &y1, Q4DType::F32, &i1, drow.view(),
                                                         lr, p.half_cap));
                sync();
                const auto row = dl<uint16_t>(drow.view(), N);
                row_err        = rel_bf16(row.data(), ref_h.data() + size_t(T - 1u) * N, N);
            }
            CHECK_OK(launch_hc_planar_inject_rinv_sp2(*gpu.st, dplanar.view(), yv, Q4DType::F32, injv, drinv.view(), 0u,
                                                      p.local_rows, p.half_cap, kQ4RmsEps));
            CHECK_OK(launch_hc_planar_to_interleaved_sp2(*gpu.st, dplanar.view(), dh_out.view(), p.local_rows,
                                                         p.half_cap));
            sync();
            const auto hl = dl<uint16_t>(dh_out.view(), size_t(p.local_rows) * N);
            h_err         = std::max(h_err, rel_bf16(hl.data(), ref_h.data() + size_t(p.local_off) * N, hl.size()));
        }
        // `h` after the later writes depends on the earlier `inj_out`, which the single-layer oracle never reads.
        const bool ok = worst_x < 1e-2 && h_err < 1e-2 && row_err < 1e-2;
        CHECK(ok);
        std::printf("  subframe SP2 3-layer chain T=%u x_rel_l2=%.3e h_rel_l2=%.3e last_row_rel_l2=%.3e: %s\n", T,
                    worst_x, h_err, row_err, ok ? "PASS" : "FAIL");
    }
}

inline void pf_router_f16_wmma_oracle() {
    using namespace ::magneto::qwen4;
    Rng                rg(0x5F3003ULL);
    constexpr uint32_t E = 256u, K = 2048u, TK = 8u;
    auto               dw = dup(rand_bf16(rg, size_t(E) * K, 1.0 / std::sqrt(double(K))));

    for (const uint32_t M : {64u, 129u, 256u}) {
        auto dx     = dup(rand_bf16(rg, size_t(M) * K, 1.0));
        auto dlg    = dalloc(uint64_t(M) * E * 4u);
        auto did_r  = dalloc(uint64_t(M) * TK * 4u);
        auto dwt_r  = dalloc(uint64_t(M) * TK * 4u);
        auto did_w  = dalloc(uint64_t(M) * TK * 4u);
        auto dwt_w  = dalloc(uint64_t(M) * TK * 4u);

        for (const bool renorm : {true, false}) {
            CHECK_OK(gpu.dev->blaslt().gemm_bf16_to_f32(*gpu.st, dx.view(), dw.view(), dlg.view(), M, E, K, false, true));
            CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), did_r.view(), dwt_r.view(), M, E, TK, renorm));
            CHECK_OK(launch_q4_pf_router_f16_wmma(*gpu.st, dx.view(), dw.view(), did_w.view(), dwt_w.view(), M, E, K,
                                                  TK, renorm));
            sync();
            const auto id_r = dl<int32_t>(did_r.view(), size_t(M) * TK);
            const auto wt_r = dl<float>(dwt_r.view(), size_t(M) * TK);
            const auto id_w = dl<int32_t>(did_w.view(), size_t(M) * TK);
            const auto wt_w = dl<float>(dwt_w.view(), size_t(M) * TK);

            uint32_t match_top1  = 0u;
            uint32_t match_top8  = 0u;
            uint32_t wt_compared = 0u;
            double   max_wt_err  = 0.0;
            double   sum_wt_err  = 0.0;
            for (uint32_t r = 0u; r < M; ++r) {
                const size_t base = size_t(r) * TK;
                if (id_r[base] == id_w[base]) ++match_top1;
                for (uint32_t k = 0u; k < TK; ++k) {
                    const int32_t eid = id_r[base + k];
                    for (uint32_t j = 0u; j < TK; ++j) {
                        if (id_w[base + j] == eid) {
                            ++match_top8;
                            const double e = std::abs(double(wt_r[base + k]) - double(wt_w[base + j]));
                            max_wt_err     = std::max(max_wt_err, e);
                            sum_wt_err += e;
                            ++wt_compared;
                            break;
                        }
                    }
                }
            }
            const double top1_rate = double(match_top1) / double(M);
            const double top8_rate = double(match_top8) / double(size_t(M) * TK);
            const double mean_err  = wt_compared > 0u ? (sum_wt_err / double(wt_compared)) : 1.0;
            CHECK(top1_rate >= 0.95 && top8_rate >= 0.95 && max_wt_err < 2e-2 && mean_err < 5e-3);
            std::printf("  subframe PF FP16 WMMA router M=%u renorm=%d top1=%.1f%% top8=%.1f%% max_w=%.3e mean_w=%.3e: %s\n",
                        M, renorm ? 1 : 0, top1_rate * 100.0, top8_rate * 100.0, max_wt_err, mean_err,
                        (top1_rate >= 0.95 && top8_rate >= 0.95 && max_wt_err < 2e-2 && mean_err < 5e-3) ? "PASS"
                                                                                                         : "FAIL");
        }
    }
}

}  // namespace subframe_sp_q4t

[[maybe_unused]] bool qwen4_subframe_sp_gpu_test() {
    std::printf("[q4-subframe-sp] single-flag P2P / SP2 planar mHC / PF FP16 WMMA router\n");
    const int                     before = g_failures;
    subframe_sp_q4t::OverrideGuard guard;
    subframe_sp_q4t::single_flag_p2p_oracle();
    subframe_sp_q4t::sp2_planar_mhc_oracle();
    subframe_sp_q4t::sp2_planar_multilayer_oracle();
    subframe_sp_q4t::pf_router_f16_wmma_oracle();
    return g_failures == before;
}
