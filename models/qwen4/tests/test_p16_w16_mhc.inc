// models/qwen4/tests/test_p16_w16_mhc.inc -- [P16-W16] INT8 WMMA (v_wmma_i32_16x16x16_iu8) Class F mHC prefill tests.
//
// Included inside the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after test_p16_w14_mhc.inc / test_p16_w15_mhc.inc),
// exposing `void p16w16_mhc_test()`. Tests MAGNETO_Q4_HC_PREFILL_I8_W16 (default 1; "0" disables):
//   - Knob / override (-1 / 0 / 1) / default-on checks.
//   - Accuracy of k_hc_norm_down_wmma_i8_bm{32,64}_w16 + k_hc_up_mix_wmma_i8_bm64_w16 vs the FP16 WMMA prefill (override 0 =
//     W13 bm32 / W10 bm64 pair, with the same INT8-free BF16 weights): launch_hc_read_f (inj), launch_hc_mixer_f (no inj) and
//     launch_hc_write_read_f (BF16 and F32 y) at T in {65, 192, 513, 2048, 2049} (T < 2048 -> bm32 down, T >= 2048 -> bm64 down,
//     tail token blocks at every T): rel_l2 of x / h / d below the INT8 quantization bound, r_inv ~bit-equal, inj max_abs <= 1e-5
//     (it is the exact F32 w_inj dot over the unquantized hn), nonfinite == 0, deterministic repeats bit-identical.
//   - Host launch counters: +1 per W16 down + up pair; 0 for override 0, missing / undersized INT8 shadows and lowrank != 256
//     (those fall back to the FP16 kernels and stay bit-identical to override 0).
//   - HipGraph capture (+1 at capture, replays do not count) and multi-replay of read_f and write_read_f == eager W16, 0-bit-diff.
// Quantization error floor: INT8 weights (per row, 127 levels) and INT8 hn (per token per 128-chunk) each cost ~0.5 - 1 % relative
// error on the down pre-activation d; x is a sigmoid-gated mix of hn and sits well below that.

} // namespace
namespace magneto::qwen4 {
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
bool     q4_hc_prefill_i8_w16_enabled() noexcept;
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;
void     qwen4_hc_set_prefill_w8_override_for_test(int mode);
void     qwen4_hc_set_prefill_w10_override_for_test(int mode);
void     qwen4_hc_set_down_w12_override_for_test(int mode);
void     qwen4_hc_set_up_w13_override_for_test(int mode);
void     qwen4_hc_set_down_w13_override_for_test(int mode);
void     qwen4_hc_set_write_down_w14_override_for_test(int mode);
bool     hc_write_read_f_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                   const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                   uint32_t num_tokens) noexcept;
Status   launch_hc_write_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                const DeviceView& workspace, uint32_t num_tokens, float eps);
} // namespace magneto::qwen4
namespace {

struct P16W16Out {
    std::vector<uint16_t> h;  // post-write residual (write_read only; else the untouched input)
    std::vector<uint16_t> x;
    std::vector<float>    inj;
    std::vector<float>    rinv;
    std::vector<float>    dws;
};

[[maybe_unused]] void p16w16_mhc_test() {
    std::printf("[p16-w16] mHC Class F INT8 WMMA prefill (bm32 / bm64 down + bm64 up) vs FP16 WMMA W13 / W10: accuracy, counters, graph\n");
    struct OverrideGuard {
        ~OverrideGuard() {
            qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
            qwen4_hc_set_write_down_w14_override_for_test(-1);
            qwen4_hc_set_down_w13_override_for_test(-1);
            qwen4_hc_set_up_w13_override_for_test(-1);
            qwen4_hc_set_down_w12_override_for_test(-1);
            qwen4_hc_set_prefill_w10_override_for_test(-1);
            qwen4_hc_set_prefill_w8_override_for_test(-1);
            hc_set_prefill_w7_override_for_test(-1);
            hc_set_prefill_1pass_override_for_test(-1);
            hc_set_up_bm64_override_for_test(-1);
            hc_set_f16_wmma_override_for_test(-1);
        }
    } override_guard;

    // ---- 1. Knob overrides (-1 / 0 / 1) & default ----
    qwen4_hc_set_prefill_i8_w16_override_for_test(0);
    CHECK(!q4_hc_prefill_i8_w16_enabled());
    qwen4_hc_set_prefill_i8_w16_override_for_test(1);
    CHECK(q4_hc_prefill_i8_w16_enabled());
    qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_I8_W16") == nullptr) CHECK(q4_hc_prefill_i8_w16_enabled());

    Rng          rg(0x16C16ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    const auto nw_b = uni_bf16(rg, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    // Per-row symmetric INT8 shadows exactly as the weight loader builds them.
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4u), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights hw{dnw.view(),    dwd.view(),    dwu.view(),   dwi.view(),   dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(),  uint32_t(H),  uint32_t(HC), uint32_t(LR)};
    const HcWeights hw_noi8{dnw.view(), dwd.view(), dwu.view(), dwi.view(), DeviceView{}, DeviceView{}, DeviceView{},
                            DeviceView{}, uint32_t(H), uint32_t(HC), uint32_t(LR)};
    HcWeights       hw_short = hw;  // up shadow one 16 B short: fits() fails -> FP16 fallback
    hw_short.w_up_i8         = dwu_i8.view(0, uint64_t(N * LR) - 16u);
    HipBlasLtContext& bl     = gpu.dev->blaslt();

    const auto nf16 = [](const std::vector<uint16_t>& v) {
        size_t n = 0;
        for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
        return n;
    };
    const auto nf32 = [](const std::vector<float>& v) {
        size_t n = 0;
        for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
        return n;
    };
    const auto bf2f = [](const std::vector<uint16_t>& v) {
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = b2f(v[i]);
        return f;
    };
    const auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
        return m;
    };

    const auto pin = [](int w16) {
        hc_set_prefill_1pass_override_for_test(0);
        hc_set_up_bm64_override_for_test(1);
        hc_set_f16_wmma_override_for_test(1);
        hc_set_prefill_w7_override_for_test(1);
        qwen4_hc_set_prefill_w8_override_for_test(1);
        qwen4_hc_set_prefill_w10_override_for_test(1);
        qwen4_hc_set_up_w13_override_for_test(0);
        qwen4_hc_set_down_w12_override_for_test(0);
        qwen4_hc_set_down_w13_override_for_test(1);
        qwen4_hc_set_write_down_w14_override_for_test(1);
        qwen4_hc_set_prefill_i8_w16_override_for_test(w16);
    };
    const auto unpin = []() {
        qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
        qwen4_hc_set_write_down_w14_override_for_test(-1);
        qwen4_hc_set_down_w13_override_for_test(-1);
        qwen4_hc_set_up_w13_override_for_test(-1);
        qwen4_hc_set_down_w12_override_for_test(-1);
        qwen4_hc_set_prefill_w10_override_for_test(-1);
        qwen4_hc_set_prefill_w8_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_prefill_1pass_override_for_test(-1);
    };

    const auto make_inj = [&](uint32_t T) {
        std::vector<float> ij(size_t(T) * HC);
        for (float& v : ij) v = static_cast<float>(rg.uni() * 2.0);
        return ij;
    };
    const auto make_y_bf16 = [&](uint32_t T) { return rand_bf16(rg, size_t(T) * H, 0.75); };
    const auto make_y_f32  = [&](uint32_t T) {
        std::vector<float> yf(size_t(T) * H);
        for (float& v : yf) v = static_cast<float>(rg.gauss() * 0.75);
        return yf;
    };

    const auto collect = [&](const DeviceBuffer& dh, const DeviceBuffer& dx, const DeviceBuffer& dinj,
                             const DeviceBuffer& ws, const HcWeights& w, uint32_t T, bool with_inj) {
        P16W16Out      o;
        const uint32_t lr = w.lowrank;
        const uint64_t rb = q4_align256(uint64_t(T) * 4u * sizeof(float));
        o.h               = dl<uint16_t>(dh.view(), size_t(T) * N);
        o.x               = dl<uint16_t>(dx.view(), size_t(T) * H);
        if (with_inj) o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        o.dws  = dl<float>(ws.view(rb, uint64_t(T) * lr * 4u), size_t(T) * lr);
        return o;
    };

    // launch_hc_read_f (with_inj) / launch_hc_mixer_f (!with_inj) with the W16 override `w16` (0 = FP16 reference, 1 = INT8).
    const auto run_read = [&](const HcWeights& w, const std::vector<uint16_t>& h0, const std::vector<float>& inj0,
                              uint32_t T, bool with_inj, int w16, uint64_t expect_launches) {
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), w.lowrank);
        auto           dh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        qwen4_hc_reset_w16_launches_for_test();
        pin(w16);
        if (with_inj) {
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, w, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
        } else {
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, w, dh.view(), dx.view(), ws.view(), T, kQ4RmsEps));
        }
        sync();
        CHECK(qwen4_hc_prefill_i8_w16_launches_for_test() == expect_launches);
        unpin();
        return collect(dh, dx, dinj, ws, w, T, with_inj);
    };

    // launch_hc_write_read_f (fused hc_write + norm + down, then up + mix).
    const auto run_wr = [&](const HcWeights& w, const std::vector<uint16_t>& h0, const std::vector<float>& inj0,
                            const DeviceView& yv, Q4DType yt, uint32_t T, int w16, uint64_t expect_launches) {
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), w.lowrank);
        auto           dh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        qwen4_hc_reset_w16_launches_for_test();
        pin(w16);
        CHECK(hc_write_read_f_supported(w, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, w, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T,
                                        kQ4RmsEps));
        sync();
        CHECK(qwen4_hc_prefill_i8_w16_launches_for_test() == expect_launches);
        unpin();
        return collect(dh, dx, dinj, ws, w, T, true);
    };

    const auto finite_out = [&](const P16W16Out& a) {
        return nf16(a.h) == 0u && nf16(a.x) == 0u && nf32(a.inj) == 0u && nf32(a.rinv) == 0u && nf32(a.dws) == 0u;
    };
    const auto same_out = [&](const std::string& tag, const P16W16Out& a, const P16W16Out& b) {
        check_bits(("p16w16 h" + tag).c_str(), a.h.data(), b.h.data(), a.h.size() * 2u);
        check_bits(("p16w16 x" + tag).c_str(), a.x.data(), b.x.data(), a.x.size() * 2u);
        CHECK(a.inj.size() == b.inj.size());
        if (!a.inj.empty() && a.inj.size() == b.inj.size()) {
            check_bits(("p16w16 inj" + tag).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        }
        check_bits(("p16w16 r_inv" + tag).c_str(), a.rinv.data(), b.rinv.data(), a.rinv.size() * 4u);
        check_bits(("p16w16 dws" + tag).c_str(), a.dws.data(), b.dws.data(), a.dws.size() * 4u);
    };
    // INT8 vs FP16 accuracy gate. d (the down pre-activation path) carries both INT8 quantizers; x is the gated mix.
    constexpr double kRelX = 1.5e-2, kRelD = 1.5e-2, kRelExact = 1e-6, kInjAbs = 1e-5;
    const auto accuracy = [&](const std::string& tag, const P16W16Out& got, const P16W16Out& ref, bool with_inj) {
        CHECK(finite_out(got));
        const std::vector<float> gx = bf2f(got.x), rx = bf2f(ref.x), gh = bf2f(got.h), rh = bf2f(ref.h);
        const double             rel_x = rel_l2(gx.data(), rx.data(), gx.size());
        const double             rel_d = rel_l2(got.dws.data(), ref.dws.data(), got.dws.size());
        const double             rel_h = rel_l2(gh.data(), rh.data(), gh.size());
        const double             rel_r = rel_l2(got.rinv.data(), ref.rinv.data(), got.rinv.size());
        const double             inj_m = with_inj ? max_abs_diff(got.inj, ref.inj) : 0.0;
        std::printf("  p16w16%s: rel_l2 x=%.3e d=%.3e h=%.3e r_inv=%.3e inj max_abs=%.3e\n", tag.c_str(), rel_x, rel_d,
                    rel_h, rel_r, inj_m);
        CHECK(rel_x < kRelX);
        CHECK(rel_d < kRelD);
        CHECK(rel_h < kRelExact);   // h is the untouched input / the exact hc_write result: both kernels run the same arithmetic
        CHECK(rel_r < kRelExact);   // r_inv: the W10 pass-1 arithmetic verbatim
        if (with_inj) CHECK(inj_m <= kInjAbs);
    };

    // ---- 2. read_f (inj) / mixer_f (no inj): accuracy, counters, determinism, over bm32 (T < 2048) and bm64 (T >= 2048) ----
    for (const uint32_t T : {65u, 192u, 513u, 2048u, 2049u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto inj0 = make_inj(T);
        for (const bool with_inj : {true, false}) {
            const std::string tg  = std::string(with_inj ? " read_f" : " mixer_f") + " T=" + std::to_string(T);
            const P16W16Out   ref = run_read(hw, h0, inj0, T, with_inj, 0, 0u);
            const P16W16Out   got = run_read(hw, h0, inj0, T, with_inj, 1, 1u);
            const P16W16Out   det = run_read(hw, h0, inj0, T, with_inj, 1, 1u);
            accuracy(tg, got, ref, with_inj);
            same_out(" deterministic" + tg, got, det);
            // Missing / undersized INT8 shadows: FP16 fallback (no W16 launch), bit-identical to override 0.
            const P16W16Out fb_none  = run_read(hw_noi8, h0, inj0, T, with_inj, 1, 0u);
            same_out(" no-i8 fallback" + tg, fb_none, ref);
            if (T == 513u) {
                const P16W16Out fb_short = run_read(hw_short, h0, inj0, T, with_inj, 1, 0u);
                same_out(" short-i8 fallback" + tg, fb_short, ref);
            }
        }
    }

    // ---- 3. write_read_f (fused hc_write + norm + down): BF16 / F32 y, bm32 and bm64 ----
    for (const uint32_t T : {65u, 513u, 2048u, 2049u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto inj0 = make_inj(T);
        auto       dyb  = dup(make_y_bf16(T));
        auto       dyf  = dup(make_y_f32(T));
        for (const bool y_is_f32 : {true, false}) {
            const Q4DType     yt  = y_is_f32 ? Q4DType::F32 : Q4DType::BF16;
            const DeviceView  yv  = y_is_f32 ? dyf.view() : dyb.view();
            const std::string tg  = std::string(" write_read_f") + (y_is_f32 ? " y=F32" : " y=BF16") + " T=" + std::to_string(T);
            const P16W16Out   ref = run_wr(hw, h0, inj0, yv, yt, T, 0, 0u);
            const P16W16Out   got = run_wr(hw, h0, inj0, yv, yt, T, 1, 1u);
            const P16W16Out   det = run_wr(hw, h0, inj0, yv, yt, T, 1, 1u);
            accuracy(tg, got, ref, true);
            same_out(" deterministic" + tg, got, det);
            const P16W16Out fb = run_wr(hw_noi8, h0, inj0, yv, yt, T, 1, 0u);
            same_out(" no-i8 fallback" + tg, fb, ref);
        }
    }

    // ---- 4. lowrank = 128 keeps the FP16 kernels (W16 is lowrank == 256 only): no launch, finite ----
    {
        const uint32_t lr2  = 128u;
        const auto     wd2  = rand_bf16(rg, size_t(lr2) * N, 3.0 / std::sqrt(static_cast<double>(N)));
        const auto     wu2  = rand_bf16(rg, N * size_t(lr2), 3.0 / std::sqrt(static_cast<double>(lr2)));
        auto           dwd2 = dup(wd2), dwu2 = dup(wu2);
        const HcWeights hw2{dnw.view(), dwd2.view(), dwu2.view(), dwi.view(), dwd_i8.view(), dwd_s.view(), dwu_i8.view(),
                            dwu_s.view(), uint32_t(H), uint32_t(HC), lr2};
        const uint32_t  T    = 257u;
        const auto      h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto      inj0 = make_inj(T);
        const P16W16Out ref  = run_read(hw2, h0, inj0, T, true, 0, 0u);
        const P16W16Out got  = run_read(hw2, h0, inj0, T, true, 1, 0u);
        same_out(" lowrank=128 fallback", got, ref);
        CHECK(finite_out(got));
    }

    // ---- 5. production default (override -1, env unset): W16 on from the production minimum T >= 256 ----
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_I8_W16") == nullptr && std::getenv("MAGNETO_Q4_HC_PREFILL_W10") == nullptr &&
        std::getenv("MAGNETO_Q4_HC_F16_WMMA") == nullptr && std::getenv("MAGNETO_Q4_HC_PREFILL_1PASS") == nullptr &&
        std::getenv("MAGNETO_Q4_HC_PREFILL_W7") == nullptr && std::getenv("MAGNETO_Q4_HC_PREFILL_W8") == nullptr) {
        const uint32_t T    = 513u;
        const auto     h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto     inj0 = make_inj(T);
        const uint64_t wsb  = hc_class_f_workspace_bytes(T);
        auto           dh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
        qwen4_hc_reset_w16_launches_for_test();
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
        sync();
        CHECK(qwen4_hc_prefill_i8_w16_launches_for_test() == 1u);
        const auto x = dl<uint16_t>(dx.view(), size_t(T) * H);
        CHECK(nf16(x) == 0u);
    }

    // ---- 6. HipGraph capture + multi-replay == eager W16 (0-bit-diff); capture counts once, replays do not ----
    for (const uint32_t T : {513u, 2049u}) {
        const auto     h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto     inj0 = make_inj(T);
        auto           dyb  = dup(make_y_bf16(T));
        const uint64_t wsb  = hc_class_f_workspace_bytes(T);
        auto           dh = dalloc(size_t(T) * N * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto           dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
        const auto     reset_in = [&]() {
            upload_bytes(dh.view(), h0.data(), h0.size() * 2u);
            upload_bytes(dinj.view(), inj0.data(), inj0.size() * 4u);
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            sync();
        };
        for (const bool write_mode : {false, true}) {
            const std::string tg = std::string(write_mode ? " write_read_f" : " read_f") + " T=" + std::to_string(T);
            const P16W16Out   eager = write_mode ? run_wr(hw, h0, inj0, dyb.view(), Q4DType::BF16, T, 1, 1u)
                                                 : run_read(hw, h0, inj0, T, true, 1, 1u);
            const auto launch_it = [&]() {
                if (write_mode) {
                    CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh.view(), dyb.view(), Q4DType::BF16, dinj.view(),
                                                    dx.view(), ws.view(), T, kQ4RmsEps));
                } else {
                    CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T,
                                              kQ4RmsEps));
                }
            };
            std::unique_ptr<HipGraphExec> exec;
            qwen4_hc_reset_w16_launches_for_test();
            pin(1);
            CHECK_OK(gpu.st->begin_capture());
            launch_it();
            CHECK_OK(gpu.st->end_capture(&exec));
            unpin();
            CHECK(qwen4_hc_prefill_i8_w16_launches_for_test() == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 3; ++rep) {
                    reset_in();  // write_read mutates h in place: restore every replay
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const P16W16Out   rp  = collect(dh, dx, dinj, ws, hw, T, true);
                    const std::string tag = tg + " replay=" + std::to_string(rep);
                    same_out(" graph" + tag, rp, eager);
                }
                CHECK(qwen4_hc_prefill_i8_w16_launches_for_test() == 1u);
            }
        }
    }

    // ---- 7. final state: every override restored (also by the guard on any early exit) ----
    unpin();
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_I8_W16") == nullptr) CHECK(q4_hc_prefill_i8_w16_enabled());
}
