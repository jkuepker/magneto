// models/qwen4/tests/test_p16_w14_mhc.inc -- [P16-W14] Fused Class F hc_write + norm + down tests.
//
// Included inside the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, exposing `void p16w14_mhc_test()`.
// Tests MAGNETO_Q4_HC_WRITE_DOWN_W14 (default 1; "0" disables):
//   - Knob / override (-1 / 0 / 1) / default-on and launch counter checks.
//   - `hc_write_read_f_supported` negative / edge-case checks (W14=0, T<=16, T<256 prod default, bad shape/alignment, W12/1PASS/F16=0).
//   - T in {17, 33, 64, 65, 128, 257, 1024, 2048, 2049}, y_dtype in {F32, BF16}, exercising both `bm32_w13` (T < 2048)
//     and `bm64_w10` (T >= 2048, plus `down_w13 = 0` at T < 2048): 0-bit-diff on ALL 3 outputs (`h`, `x_out`, `inj`)
//     plus `r_inv` and `dws` vs `launch_hc_write` + `launch_hc_read_f`, exact launch counters, `W14=0` fallback, `W12=1`
//     fallback, prod defaults (-1), and `lowrank=128`.
//   - HipGraph capture + replay at T = 257 (`bm32_w13`) and T = 2049 (`bm64_w10`), F32 and BF16 `y`, bitwise == eager.

} // namespace
namespace magneto::qwen4 {
void     qwen4_hc_set_prefill_w8_override_for_test(int mode);
void     qwen4_hc_set_prefill_w10_override_for_test(int mode);
void     qwen4_hc_set_down_w12_override_for_test(int mode);
void     qwen4_hc_set_up_w13_override_for_test(int mode);
void     qwen4_hc_set_down_w13_override_for_test(int mode);
void     qwen4_hc_set_write_down_w14_override_for_test(int mode);
bool     q4_hc_write_down_w14_enabled() noexcept;
uint64_t qwen4_hc_write_down_w14_launches_for_test() noexcept;
void     qwen4_hc_reset_w14_launches_for_test() noexcept;
bool     hc_write_read_f_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                   const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                   uint32_t num_tokens) noexcept;
Status   launch_hc_write_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                const DeviceView& workspace, uint32_t num_tokens, float eps);
} // namespace magneto::qwen4
namespace {

struct P16W14Out {
    std::vector<uint16_t> h;
    std::vector<uint16_t> x;
    std::vector<float>    inj;
    std::vector<float>    rinv;
    std::vector<float>    dws;
};

[[maybe_unused]] void p16w14_mhc_test() {
    std::printf("[p16-w14] mHC fused Class F hc_write + norm + down (bm32_w13 / bm64_w10) vs unfused: 0-bit-diff\n");
    struct OverrideGuard {
        ~OverrideGuard() {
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

    // ---- 1. Knob overrides (-1 / 0 / 1) & defaults ----
    qwen4_hc_set_write_down_w14_override_for_test(0);
    CHECK(!q4_hc_write_down_w14_enabled());
    qwen4_hc_set_write_down_w14_override_for_test(1);
    CHECK(q4_hc_write_down_w14_enabled());
    qwen4_hc_set_write_down_w14_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_WRITE_DOWN_W14") == nullptr) CHECK(q4_hc_write_down_w14_enabled());

    Rng          rg(0x16C14ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    const auto nw_b = uni_bf16(rg, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(), DeviceView{}, DeviceView{}, DeviceView{},
                       DeviceView{}, uint32_t(H), uint32_t(HC), uint32_t(LR)};
    HipBlasLtContext& bl = gpu.dev->blaslt();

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

    const auto pin_prefill = [](int w14, int down_w13, int down_w12) {
        hc_set_prefill_1pass_override_for_test(0);
        hc_set_up_bm64_override_for_test(1);
        hc_set_f16_wmma_override_for_test(1);
        hc_set_prefill_w7_override_for_test(1);
        qwen4_hc_set_prefill_w8_override_for_test(1);
        qwen4_hc_set_prefill_w10_override_for_test(1);
        qwen4_hc_set_up_w13_override_for_test(0);
        qwen4_hc_set_down_w12_override_for_test(down_w12);
        qwen4_hc_set_down_w13_override_for_test(down_w13);
        qwen4_hc_set_write_down_w14_override_for_test(w14);
    };
    const auto unpin_prefill = []() {
        qwen4_hc_set_write_down_w14_override_for_test(-1);
        qwen4_hc_set_down_w13_override_for_test(-1);
        qwen4_hc_set_down_w12_override_for_test(-1);
        qwen4_hc_set_up_w13_override_for_test(-1);
        qwen4_hc_set_prefill_w10_override_for_test(-1);
        qwen4_hc_set_prefill_w8_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_prefill_1pass_override_for_test(-1);
    };
    const auto apply_mode = [&](int w14, int down_w13, int down_w12) {
        if (w14 < 0 && down_w13 < 0 && down_w12 < 0) {
            unpin_prefill();
        } else {
            pin_prefill(w14, down_w13, down_w12);
        }
    };

    const auto make_y_bf16 = [&](uint32_t T) { return rand_bf16(rg, size_t(T) * H, 0.75); };
    const auto make_y_f32  = [&](uint32_t T) {
        std::vector<float> yf(size_t(T) * H);
        for (float& v : yf) v = static_cast<float>(rg.gauss() * 0.75);
        return yf;
    };
    const auto make_inj = [&](uint32_t T) {
        std::vector<float> ij(size_t(T) * HC);
        for (float& v : ij) v = static_cast<float>(rg.uni() * 2.0);
        return ij;
    };

    const auto run_unfused = [&](const HcWeights& w, const std::vector<uint16_t>& h0, const std::vector<float>& inj0,
                                 const DeviceView& yv, Q4DType yt, uint32_t T, int down_w13, int down_w12) {
        P16W14Out      o;
        const uint32_t lr  = w.lowrank;
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        const uint64_t rb  = q4_align256(uint64_t(T) * 4u * sizeof(float));
        auto           dh  = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
        apply_mode(-1, down_w13, down_w12);
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_write(*gpu.st, dh.view(), yv, yt, dinj.view(), T, uint32_t(H), uint32_t(HC)));
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, w, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        sync();
        unpin_prefill();
        o.h    = dl<uint16_t>(dh.view(), size_t(T) * N);
        o.x    = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj  = dl<float>(dinj.view(), size_t(T) * HC);
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        o.dws  = dl<float>(ws.view(rb, uint64_t(T) * lr * 4u), size_t(T) * lr);
        return o;
    };

    const auto run_wr_f = [&](const HcWeights& w, const std::vector<uint16_t>& h0, const std::vector<float>& inj0,
                              const DeviceView& yv, Q4DType yt, uint32_t T, int w14, int down_w13, int down_w12,
                              bool expect_supported, uint64_t expect_launches) {
        P16W14Out      o;
        const uint32_t lr  = w.lowrank;
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        const uint64_t rb  = q4_align256(uint64_t(T) * 4u * sizeof(float));
        auto           dh  = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
        qwen4_hc_reset_w14_launches_for_test();
        apply_mode(w14, down_w13, down_w12);
        CHECK(hc_write_read_f_supported(w, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T) ==
              expect_supported);
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, w, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T,
                                        kQ4RmsEps));
        sync();
        CHECK(qwen4_hc_write_down_w14_launches_for_test() == expect_launches);
        unpin_prefill();
        o.h    = dl<uint16_t>(dh.view(), size_t(T) * N);
        o.x    = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj  = dl<float>(dinj.view(), size_t(T) * HC);
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        o.dws  = dl<float>(ws.view(rb, uint64_t(T) * lr * 4u), size_t(T) * lr);
        return o;
    };

    const auto same_out = [&](const std::string& tag, const P16W14Out& a, const P16W14Out& b) {
        check_bits(("p16w14 h" + tag).c_str(), a.h.data(), b.h.data(), a.h.size() * 2u);
        check_bits(("p16w14 x" + tag).c_str(), a.x.data(), b.x.data(), a.x.size() * 2u);
        check_bits(("p16w14 inj" + tag).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w14 r_inv" + tag).c_str(), a.rinv.data(), b.rinv.data(), a.rinv.size() * 4u);
        check_bits(("p16w14 dws" + tag).c_str(), a.dws.data(), b.dws.data(), a.dws.size() * 4u);
    };
    const auto finite_out = [&](const P16W14Out& a) {
        return nf16(a.h) == 0u && nf16(a.x) == 0u && nf32(a.inj) == 0u && nf32(a.rinv) == 0u && nf32(a.dws) == 0u;
    };

    // ---- 2. `hc_write_read_f_supported` negative / edge-case checks ----
    {
        const uint32_t T   = 257u;
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        auto           dh  = dalloc(size_t(T) * N * 2u + 16u);
        auto           dy  = dalloc(size_t(T) * H * 4u + 16u);
        auto           di  = dalloc(size_t(T) * HC * 4u + 16u);
        auto           dx  = dalloc(size_t(T) * H * 2u + 16u);
        auto           ws  = dalloc(wsb + 16u);
        pin_prefill(1, 1, 0);
        CHECK(hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                        Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                        dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), 0u));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(16u) * N * 2u), dy.view(0, size_t(16u) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(16u) * HC * 4u),
                                         dx.view(0, size_t(16u) * H * 2u),
                                         ws.view(0, hc_class_f_workspace_bytes(16u)), 16u));
        // Unaligned views
        CHECK(!hc_write_read_f_supported(hw, dh.view(4, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(4, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(4, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(4, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(4, wsb), T));
        // Undersized workspace and tensor views
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb - 256u), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u - 16u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u - 16u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u - 16u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u - 16u), ws.view(0, wsb), T));
        // Unsupported y_dtype & T > 65535
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         static_cast<Q4DType>(99), di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        CHECK(!hc_write_read_f_supported(hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(),
                                         65536u));
        // num_tokens == 0 no-op
        qwen4_hc_reset_w14_launches_for_test();
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(),
                                        ws.view(), 0u, kQ4RmsEps));
        CHECK(qwen4_hc_write_down_w14_launches_for_test() == 0u);
        // Unsupported shape variants
        HcWeights bad_hc = hw;
        bad_hc.hc        = 2u;
        CHECK(!hc_write_read_f_supported(bad_hc, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
        HcWeights bad_h = hw;
        bad_h.hidden    = 1024u;
        CHECK(!hc_write_read_f_supported(bad_h, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
        HcWeights bad_lr1 = hw;
        bad_lr1.lowrank   = 320u;
        CHECK(!hc_write_read_f_supported(bad_lr1, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
        HcWeights bad_lr2 = hw;
        bad_lr2.lowrank   = 24u;
        CHECK(!hc_write_read_f_supported(bad_lr2, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
        // W14 = 0, 1PASS = 1, F16_WMMA = 0, DOWN_W12 = 1
        qwen4_hc_set_write_down_w14_override_for_test(0);
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        qwen4_hc_set_write_down_w14_override_for_test(1);
        hc_set_prefill_1pass_override_for_test(1);
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        hc_set_prefill_1pass_override_for_test(0);
        hc_set_f16_wmma_override_for_test(0);
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        hc_set_f16_wmma_override_for_test(1);
        qwen4_hc_set_down_w13_override_for_test(0);
        qwen4_hc_set_down_w12_override_for_test(1);
        CHECK(!hc_write_read_f_supported(hw, dh.view(0, size_t(T) * N * 2u), dy.view(0, size_t(T) * H * 4u),
                                         Q4DType::F32, di.view(0, size_t(T) * HC * 4u),
                                         dx.view(0, size_t(T) * H * 2u), ws.view(0, wsb), T));
        unpin_prefill();
    }

    const bool env_unset = std::getenv("MAGNETO_Q4_HC_WRITE_DOWN_W14") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_DOWN_W13") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_DOWN_W12") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_PREFILL_W10") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_PREFILL_W8") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_PREFILL_W7") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_PREFILL_1PASS") == nullptr &&
                           std::getenv("MAGNETO_Q4_HC_F16_WMMA") == nullptr;

    // ---- 3. Full T & y_dtype matrix: bm32_w13 (T < 2048) & bm64_w10 (T >= 2048), plus W14=0 fallback ----
    for (const uint32_t T : {17u, 33u, 64u, 65u, 128u, 257u, 1024u, 2048u, 2049u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto inj0 = make_inj(T);
        const auto yb   = make_y_bf16(T);
        const auto yf   = make_y_f32(T);
        auto       dyb  = dup(yb);
        auto       dyf  = dup(yf);
        for (const bool y_is_f32 : {true, false}) {
            const Q4DType     yt  = y_is_f32 ? Q4DType::F32 : Q4DType::BF16;
            const DeviceView  yv  = y_is_f32 ? dyf.view() : dyb.view();
            const std::string tg  = " T=" + std::to_string(T) + (y_is_f32 ? " y=F32" : " y=BF16");
            const P16W14Out   ref = run_unfused(hw, h0, inj0, yv, yt, T, 1, 0);
            const P16W14Out   w14 = run_wr_f(hw, h0, inj0, yv, yt, T, 1, 1, 0, true, 1u);
            const P16W14Out   det = run_wr_f(hw, h0, inj0, yv, yt, T, 1, 1, 0, true, 1u);
            const P16W14Out   fb0 = run_wr_f(hw, h0, inj0, yv, yt, T, 0, 1, 0, false, 0u);
            same_out(" W14=1 vs unfused" + tg, w14, ref);
            same_out(" W14=1 deterministic" + tg, w14, det);
            same_out(" W14=0 fallback vs unfused" + tg, fb0, ref);
            CHECK(finite_out(w14));
            if (env_unset) {
                const bool prod_fused = (T >= 256u);
                const P16W14Out prod_ref = run_unfused(hw, h0, inj0, yv, yt, T, -1, -1);
                const P16W14Out prod_w14 =
                    run_wr_f(hw, h0, inj0, yv, yt, T, -1, -1, -1, prod_fused, prod_fused ? 1u : 0u);
                same_out(" prod(-1) vs unfused" + tg, prod_w14, prod_ref);
            }
        }
    }

    // ---- 4. Explicit bm64_w10 at T < 2048 (down_w13 = 0, down_w12 = 0) & W12 fallback ----
    for (const uint32_t T : {17u, 33u, 257u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto inj0 = make_inj(T);
        auto       dyb  = dup(make_y_bf16(T));
        auto       dyf  = dup(make_y_f32(T));
        for (const bool y_is_f32 : {true, false}) {
            const Q4DType     yt  = y_is_f32 ? Q4DType::F32 : Q4DType::BF16;
            const DeviceView  yv  = y_is_f32 ? dyf.view() : dyb.view();
            const std::string tg  = " bm64_w10 T=" + std::to_string(T) + (y_is_f32 ? " y=F32" : " y=BF16");
            const P16W14Out   ref = run_unfused(hw, h0, inj0, yv, yt, T, 0, 0);
            const P16W14Out   w14 = run_wr_f(hw, h0, inj0, yv, yt, T, 1, 0, 0, true, 1u);
            same_out(tg, w14, ref);
            CHECK(finite_out(w14));
        }
    }
    // W12=1 fallback at T = 257 (down_w13 = 0) and T = 2048 (down_w13 = -1)
    for (const uint32_t T : {257u, 2048u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto inj0 = make_inj(T);
        auto       dyf  = dup(make_y_f32(T));
        const int  d13  = (T < 2048u) ? 0 : -1;
        const P16W14Out ref = run_unfused(hw, h0, inj0, dyf.view(), Q4DType::F32, T, d13, 1);
        const P16W14Out w14 = run_wr_f(hw, h0, inj0, dyf.view(), Q4DType::F32, T, 1, d13, 1, false, 0u);
        same_out(" W12=1 fallback T=" + std::to_string(T), w14, ref);
    }

    // ---- 5. Lowrank = 128 coverage (T = 257 bm32_w13, T = 2049 bm64_w10) ----
    {
        const uint32_t lr2  = 128u;
        const auto     wd2  = rand_bf16(rg, size_t(lr2) * N, 3.0 / std::sqrt(static_cast<double>(N)));
        const auto     wu2  = rand_bf16(rg, N * size_t(lr2), 3.0 / std::sqrt(static_cast<double>(lr2)));
        auto           dwd2 = dup(wd2), dwu2 = dup(wu2);
        const HcWeights hw2{dnw.view(), dwd2.view(), dwu2.view(), dwi.view(), DeviceView{}, DeviceView{}, DeviceView{},
                            DeviceView{}, uint32_t(H), uint32_t(HC), lr2};
        for (const uint32_t T : {257u, 2049u}) {
            const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
            const auto inj0 = make_inj(T);
            auto       dyb  = dup(make_y_bf16(T));
            const P16W14Out ref = run_unfused(hw2, h0, inj0, dyb.view(), Q4DType::BF16, T, 1, 0);
            const P16W14Out w14 = run_wr_f(hw2, h0, inj0, dyb.view(), Q4DType::BF16, T, 1, 1, 0, true, 1u);
            same_out(" lowrank=128 T=" + std::to_string(T), w14, ref);
            CHECK(finite_out(w14));
        }
    }

    // ---- 6. HipGraph capture + replay at T = 257 (bm32_w13) & T = 2049 (bm64_w10), F32 & BF16 ----
    for (const uint32_t T : {257u, 2049u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto inj0 = make_inj(T);
        auto       dyb  = dup(make_y_bf16(T));
        auto       dyf  = dup(make_y_f32(T));
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        const uint64_t rb  = q4_align256(uint64_t(T) * 4u * sizeof(float));
        auto           dh = dalloc(size_t(T) * N * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto           dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);

        for (const bool y_is_f32 : {true, false}) {
            const Q4DType    yt = y_is_f32 ? Q4DType::F32 : Q4DType::BF16;
            const DeviceView yv = y_is_f32 ? dyf.view() : dyb.view();
            const P16W14Out  eager = run_wr_f(hw, h0, inj0, yv, yt, T, 1, 1, 0, true, 1u);

            const auto reset_in = [&]() {
                upload_bytes(dh.view(), h0.data(), h0.size() * 2u);
                upload_bytes(dinj.view(), inj0.data(), inj0.size() * 4u);
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
                sync();
            };

            std::unique_ptr<HipGraphExec> exec;
            pin_prefill(1, 1, 0);
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T,
                                            kQ4RmsEps));
            CHECK_OK(gpu.st->end_capture(&exec));
            unpin_prefill();
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    reset_in();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto        gh  = dl<uint16_t>(dh.view(), size_t(T) * N);
                    const auto        gx  = dl<uint16_t>(dx.view(), size_t(T) * H);
                    const auto        gi  = dl<float>(dinj.view(), size_t(T) * HC);
                    const auto        gr  = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
                    const auto        gd  = dl<float>(ws.view(rb, uint64_t(T) * LR * 4u), size_t(T) * LR);
                    const std::string tag = " T=" + std::to_string(T) + (y_is_f32 ? " y=F32" : " y=BF16") +
                                            " replay=" + std::to_string(rep);
                    check_bits(("p16w14 graph h" + tag).c_str(), gh.data(), eager.h.data(), eager.h.size() * 2u);
                    check_bits(("p16w14 graph x" + tag).c_str(), gx.data(), eager.x.data(), eager.x.size() * 2u);
                    check_bits(("p16w14 graph inj" + tag).c_str(), gi.data(), eager.inj.data(), eager.inj.size() * 4u);
                    check_bits(("p16w14 graph r_inv" + tag).c_str(), gr.data(), eager.rinv.data(),
                               eager.rinv.size() * 4u);
                    check_bits(("p16w14 graph dws" + tag).c_str(), gd.data(), eager.dws.data(), eager.dws.size() * 4u);
                }
            }
        }
        if (T == 257u) {
            const P16W14Out eager_fb = run_wr_f(hw, h0, inj0, dyf.view(), Q4DType::F32, T, 0, 1, 0, false, 0u);
            std::unique_ptr<HipGraphExec> exec_fb;
            qwen4_hc_reset_w14_launches_for_test();
            pin_prefill(0, 1, 0);
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh.view(), dyf.view(), Q4DType::F32, dinj.view(),
                                            dx.view(), ws.view(), T, kQ4RmsEps));
            CHECK_OK(gpu.st->end_capture(&exec_fb));
            unpin_prefill();
            CHECK(qwen4_hc_write_down_w14_launches_for_test() == 0u);
            CHECK(exec_fb != nullptr && exec_fb->valid());
            if (exec_fb != nullptr && exec_fb->valid()) {
                upload_bytes(dh.view(), h0.data(), h0.size() * 2u);
                upload_bytes(dinj.view(), inj0.data(), inj0.size() * 4u);
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec_fb));
                sync();
                const auto gh = dl<uint16_t>(dh.view(), size_t(T) * N);
                const auto gx = dl<uint16_t>(dx.view(), size_t(T) * H);
                const auto gi = dl<float>(dinj.view(), size_t(T) * HC);
                const auto gr = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
                const auto gd = dl<float>(ws.view(rb, uint64_t(T) * LR * 4u), size_t(T) * LR);
                check_bits("p16w14 graph W14=0 fallback h", gh.data(), eager_fb.h.data(), eager_fb.h.size() * 2u);
                check_bits("p16w14 graph W14=0 fallback x", gx.data(), eager_fb.x.data(), eager_fb.x.size() * 2u);
                check_bits("p16w14 graph W14=0 fallback inj", gi.data(), eager_fb.inj.data(), eager_fb.inj.size() * 4u);
                check_bits("p16w14 graph W14=0 fallback r_inv", gr.data(), eager_fb.rinv.data(),
                           eager_fb.rinv.size() * 4u);
                check_bits("p16w14 graph W14=0 fallback dws", gd.data(), eager_fb.dws.data(),
                           eager_fb.dws.size() * 4u);
            }
        }
    }
}
