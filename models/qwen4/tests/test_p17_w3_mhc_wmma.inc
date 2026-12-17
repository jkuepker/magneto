// models/qwen4/tests/test_p17_w3_mhc_wmma.inc -- [P17-W3] mHC INT8 WMMA decode (MAGNETO_Q4_HC_DEC_WMMA_P17) + Class F bm64 weight
// prefetch (MAGNETO_Q4_HC_PF_W3_P17) tests.
//
// Included inside the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after the other test_p1x_*.inc files), exposing
// `void test_p17_w3_mhc_wmma()` (the coordinator calls it from main).
//
// Part A: knob overrides (-1 / 0 / 1) and defaults (both ON, "0" disables).
// Part B: DEC_WMMA_P17 decode, T = 5..16 (down = k_hc_down_wmma_i8_bm16_p17 + k_hc_down_reduce_p17, up + mix =
//   k_hc_up_mix_wmma_i8_bm16_p17), through launch_hc_read + launch_hc_mixer (MT8 = 0: with and without inj),
//   launch_hc_norm_w32_x + launch_hc_read_from_hn, and launch_hc_write_read (BF16 and F32 y). Pins: du64 / mt_wmma / wmma_exact /
//   int8_direct off, per-row INT8 shadows, mode-0 SIMT dispatch for the P17 = 0 reference.
//     - exact host launch counters (P17 = 1: the kernels ran; P17 = 0: they did not);
//     - rows_exact: row t of the T-token launch == row t of the T = 16 launch, bit for bit (dws, inj, x, xm, h), T in
//       {5, 6, 8, 12, 16};
//     - row-permutation invariance at T = 5, 12, 16: output row r of the permuted launch == output row pi[r] of the unpermuted one;
//     - P17 = 1 vs P17 = 0: nothing non-finite, max_abs(dws, inj) < 2e-2, max_abs(x) < 2e-2 beyond one bf16 ulp; the write_read
//       post-write residual h is bit-identical (the write never depends on P17);
//     - HipGraph capture + 2 replays == eager (counters advance at capture only).
// Part C: PF_W3_P17 on vs off, bit for bit (prefetch only reorders loads): launch_hc_read_f / launch_hc_mixer_f /
//   launch_hc_write_read_f (BF16 and F32 y) at T = 64, 128, 257 (BM = 32 down: unchanged kernel) and T = 2048, 2049 (BM = 64 down:
//   the kPf instantiations; counters prove they ran).

} // namespace
namespace magneto::qwen4 {
void     q4_set_hc_dec_wmma_p17_override_for_test(int mode);
void     q4_set_hc_pf_w3_p17_override_for_test(int mode);
bool     q4_hc_dec_wmma_p17_enabled() noexcept;
bool     q4_hc_pf_w3_p17_enabled() noexcept;
uint64_t qwen4_hc_dec_wmma_p17_down_launches_for_test() noexcept;
uint64_t qwen4_hc_dec_wmma_p17_up_launches_for_test() noexcept;
uint64_t qwen4_hc_pf_w3_p17_launches_for_test() noexcept;
void     qwen4_hc_reset_p17w3_launches_for_test() noexcept;
void     qwen4_hc_set_du_64wg_p17_override_for_test(int mode);
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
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

struct P17W3Out {
    std::vector<uint16_t> x;    // launch_hc_read x (with inj) / write_read x
    std::vector<uint16_t> xm;   // launch_hc_mixer x (no inj) / write_read post-write residual h
    std::vector<float>    inj;
    std::vector<float>    dws;
};

struct P17W3PfOut {
    std::vector<uint16_t> h, x;
    std::vector<float>    inj, rinv, dws;
};

[[maybe_unused]] void test_p17_w3_mhc_wmma() {
    std::printf("[p17-w3] mHC INT8 WMMA decode (DEC_WMMA_P17: rows_exact / permutation / parity / graph) + bm64 prefetch "
                "(PF_W3_P17: bit-equal)\n");
    struct Reset {
        ~Reset() {
            q4_set_hc_dec_wmma_p17_override_for_test(-1);
            q4_set_hc_pf_w3_p17_override_for_test(-1);
            qwen4_hc_set_du_64wg_p17_override_for_test(-1);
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
            hc_set_mt_wide_override_for_test(-1);
            hc_set_mt_opt_override_for_test(-1);
            hc_set_mt8_override_for_test(-1);
            hc_set_mt_wmma_override_for_test(-1);
            hc_set_fuse_write_norm_override_for_test(-1);
            hc_set_wmma_exact_override_for_test(-1);
            hc_set_int8_direct_override_for_test(-1);
            hc_set_t1_vec16_override_for_test(-1);
            hc_set_x_mtile_override_for_test(-1);
            hc_set_norm_x_override_for_test(-1);
        }
    } reset_guard;

    // ======================================================================== Part A: knobs
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    CHECK(!q4_hc_dec_wmma_p17_enabled());
    q4_set_hc_dec_wmma_p17_override_for_test(1);
    CHECK(q4_hc_dec_wmma_p17_enabled());
    q4_set_hc_dec_wmma_p17_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_DEC_WMMA_P17") == nullptr) CHECK(!q4_hc_dec_wmma_p17_enabled());
    q4_set_hc_pf_w3_p17_override_for_test(0);
    CHECK(!q4_hc_pf_w3_p17_enabled());
    q4_set_hc_pf_w3_p17_override_for_test(1);
    CHECK(q4_hc_pf_w3_p17_enabled());
    q4_set_hc_pf_w3_p17_override_for_test(-1);
    CHECK(!q4_hc_pf_w3_p17_enabled());

    Rng          rg(0x17C3ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    // Down weights are scaled 1 / sqrt(N) (pre-activation std ~ 0.3) so the activation-INT8 error stays far inside the 2e-2 bound.
    const auto nw_b = uni_bf16(rg, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, LR * N, 1.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto       dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights hw{dnw.view(),    dwd.view(),   dwu.view(),    dwi.view(),  dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(), uint32_t(H),   uint32_t(HC), uint32_t(LR)};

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
    const auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
        return m;
    };
    // bf16 vectors: |a - b| beyond one bf16 ulp (2^-7 relative) of the larger magnitude (a RNE flip of the same F32 value).
    const auto max_excess_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            const double fa = b2f(a[i]), fb = b2f(b[i]);
            m = std::max(m, std::fabs(fa - fb) - 0.0078125 * std::max(std::fabs(fa), std::fabs(fb)));
        }
        return m;
    };

    // ======================================================================== Part B: decode
    // Pins: mode-0 SIMT vec16 dispatch on the per-row INT8 shadows; MT8 = 0 so launch_hc_read / launch_hc_mixer reach
    // launch_down_x_i8 (MT8 = 1 fuses norm + down and never does); DU_64WG / MT_WMMA / WMMA_EXACT / INT8_DIRECT off.
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(0);
    hc_set_mt_wide_override_for_test(1);
    hc_set_mt_wmma_override_for_test(0);

    const uint32_t Tmax  = 16u;
    const auto     hall  = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dhall = dup(hall);
    const auto     hv    = [&](uint32_t t0, uint32_t T) { return dhall.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    // launch_hc_read (inj) + launch_hc_mixer (no inj) on `hview` (read-only), 0xFF-poisoned workspace. Counters: 2 down + 2 up.
    const auto run_read = [&](const DeviceView& hview, uint32_t T, int p17) {
        P17W3Out o;
        auto     dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        q4_set_hc_dec_wmma_p17_override_for_test(p17);
        qwen4_hc_reset_p17w3_launches_for_test();
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.dws                   = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        sync();
        const uint64_t want = p17 != 0 ? 2u : 0u;
        if (qwen4_hc_dec_wmma_p17_down_launches_for_test() != want || qwen4_hc_dec_wmma_p17_up_launches_for_test() != want) {
            std::fprintf(stderr, "  FAIL p17w3 read launch counters T=%u P17=%d: down %llu up %llu (want %llu)\n", T, p17,
                         static_cast<unsigned long long>(qwen4_hc_dec_wmma_p17_down_launches_for_test()),
                         static_cast<unsigned long long>(qwen4_hc_dec_wmma_p17_up_launches_for_test()),
                         static_cast<unsigned long long>(want));
        }
        CHECK(qwen4_hc_dec_wmma_p17_down_launches_for_test() == want && qwen4_hc_dec_wmma_p17_up_launches_for_test() == want);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    // launch_hc_norm_w32_x + launch_hc_read_from_hn (inj always on). Counters: 1 down + 1 up.
    const auto run_rfh = [&](const DeviceView& hview, uint32_t T, int p17) {
        P17W3Out o;
        auto     dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        q4_set_hc_dec_wmma_p17_override_for_test(p17);
        qwen4_hc_reset_p17w3_launches_for_test();
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hview, ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t want = p17 != 0 ? 1u : 0u;
        CHECK(qwen4_hc_dec_wmma_p17_down_launches_for_test() == want && qwen4_hc_dec_wmma_p17_up_launches_for_test() == want);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x                     = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj                   = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws                   = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };
    // launch_hc_write_read on rows [0, T) of hall / y / inj (fresh uploads: in-place launch). xm = post-write residual h.
    const auto run_wr = [&](uint32_t T, bool ybf, int p17) {
        P17W3Out                    o;
        const std::vector<uint16_t> h0(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin(), yb_all.begin() + ptrdiff_t(size_t(T) * H));
        const std::vector<float>    yfs(yf_all.begin(), yf_all.begin() + ptrdiff_t(size_t(T) * H));
        const std::vector<float>    ijs(inj_all.begin(), inj_all.begin() + ptrdiff_t(size_t(T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const DeviceView yv = ybf ? dyb.view() : dyf.view();
        const Q4DType    yt = ybf ? Q4DType::BF16 : Q4DType::F32;
        CHECK(hc_write_read_supported(hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        q4_set_hc_dec_wmma_p17_override_for_test(p17);
        qwen4_hc_reset_p17w3_launches_for_test();
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        sync();
        const uint64_t want = p17 != 0 ? 1u : 0u;
        CHECK(qwen4_hc_dec_wmma_p17_down_launches_for_test() == want && qwen4_hc_dec_wmma_p17_up_launches_for_test() == want);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };

    // rows [0, rows) of `a` == rows [row0_b, row0_b + rows) of `b`, bit for bit (xm: H BF16 per row; wr: N BF16 per row).
    const auto same_read = [&](const std::string& tag, const P17W3Out& a, const P17W3Out& b, size_t rows, size_t row0_b) {
        check_bits(("p17w3 hc_read x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p17w3 hc_mixer x" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p17w3 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p17w3 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
    };
    const auto same_rfh = [&](const std::string& tag, const P17W3Out& a, const P17W3Out& b, size_t rows, size_t row0_b) {
        check_bits(("p17w3 read_from_hn x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p17w3 read_from_hn inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p17w3 read_from_hn dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
    };
    const auto same_wr = [&](const std::string& tag, const P17W3Out& a, const P17W3Out& b, size_t rows, size_t row0_b) {
        check_bits(("p17w3 write_read h" + tag).c_str(), a.xm.data(), &b.xm[row0_b * N], rows * N * 2u);
        check_bits(("p17w3 write_read x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p17w3 write_read inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
    };
    // P17 = 1 (a) vs P17 = 0 (b): finite + tight max_abs.
    const auto parity = [&](const std::string& tag, const P17W3Out& a, const P17W3Out& b) {
        CHECK(nf16(a.x) == 0u && nf32(a.inj) == 0u && nf32(a.dws) == 0u);
        CHECK(nf16(a.xm) == 0u);
        const double d_dws = max_abs_f32(a.dws, b.dws), d_inj = max_abs_f32(a.inj, b.inj);
        const double d_x = max_excess_bf16(a.x, b.x), d_xm = a.xm.size() == a.x.size() ? max_excess_bf16(a.xm, b.xm) : 0.0;
        std::printf("  p17w3 parity%s: max_abs dws=%.3e inj=%.3e x(excess over 1 bf16 ulp)=%.3e xm=%.3e\n", tag.c_str(), d_dws,
                    d_inj, d_x, d_xm);
        CHECK(d_dws < 2e-2 && d_inj < 2e-2 && d_x < 2e-2 && d_xm < 2e-2);
    };

    // ---- B1. read / mixer / read_from_hn: rows_exact vs the T = 16 launch + parity vs P17 = 0 ----
    const P17W3Out base_read = run_read(hv(0u, 16u), 16u, 1);
    const P17W3Out base_rfh  = run_rfh(hv(0u, 16u), 16u, 1);
    CHECK(nf16(base_read.x) == 0u && nf16(base_read.xm) == 0u && nf32(base_read.inj) == 0u && nf32(base_read.dws) == 0u);
    for (const uint32_t T : {5u, 6u, 8u, 12u, 16u}) {
        const std::string tg = " T=" + std::to_string(T);
        const P17W3Out    a  = run_read(hv(0u, T), T, 1);
        const P17W3Out    fa = run_rfh(hv(0u, T), T, 1);
        const P17W3Out    b  = run_read(hv(0u, T), T, 0);
        const P17W3Out    fb = run_rfh(hv(0u, T), T, 0);
        same_read(tg + " rows_exact vs T=16", a, base_read, T, 0u);
        same_rfh(tg + " rows_exact vs T=16", fa, base_rfh, T, 0u);
        parity(" read" + tg + " P17=1 vs 0", a, b);
        parity(" read_from_hn" + tg + " P17=1 vs 0", fa, fb);
        // read_from_hn runs the same norm + the same P17 kernels as launch_hc_read: identical rows.
        check_bits(("p17w3 read_from_hn x vs hc_read" + tg).c_str(), fa.x.data(), a.x.data(), a.x.size() * 2u);
        check_bits(("p17w3 read_from_hn inj vs hc_read" + tg).c_str(), fa.inj.data(), a.inj.data(), a.inj.size() * 4u);
    }

    // ---- B2. row-permutation invariance (output row r == unpermuted output row pi[r]) ----
    for (const uint32_t T : {5u, 12u, 16u}) {
        std::vector<uint32_t> pi(T);
        for (uint32_t r = 0u; r < T; ++r) pi[r] = (r * 7u + 3u) % T;  // 7 is coprime to 5, 12 and 16: a permutation
        std::vector<uint16_t> hperm(size_t(T) * N);
        for (uint32_t r = 0u; r < T; ++r) {
            std::memcpy(&hperm[size_t(r) * N], &hall[size_t(pi[r]) * N], N * 2u);
        }
        auto              dhp = dup(hperm);
        const std::string tg  = " T=" + std::to_string(T);
        const P17W3Out    base = run_read(hv(0u, T), T, 1);
        const P17W3Out    perm = run_read(dhp.view(), T, 1);
        const P17W3Out    fb   = run_rfh(hv(0u, T), T, 1);
        const P17W3Out    fp   = run_rfh(dhp.view(), T, 1);
        // Row r of a [rows, per] vector as its own vector.
        const auto row_of = [](const auto& v, size_t r, size_t per) {
            return std::decay_t<decltype(v)>(v.begin() + ptrdiff_t(r * per), v.begin() + ptrdiff_t((r + 1u) * per));
        };
        for (uint32_t r = 0u; r < T; ++r) {
            const std::string rt = tg + " row " + std::to_string(r) + "<-" + std::to_string(pi[r]);
            P17W3Out          pr, fr;
            pr.x   = row_of(perm.x, r, H);
            pr.xm  = row_of(perm.xm, r, H);
            pr.inj = row_of(perm.inj, r, HC);
            pr.dws = row_of(perm.dws, r, LR);
            fr.x   = row_of(fp.x, r, H);
            fr.inj = row_of(fp.inj, r, HC);
            fr.dws = row_of(fp.dws, r, LR);
            same_read(" permuted" + rt, pr, base, 1u, pi[r]);
            same_rfh(" permuted" + rt, fr, fb, 1u, pi[r]);
        }
    }

    // ---- B3. fused write + read (BF16 and F32 y): rows_exact vs T = 16, parity vs P17 = 0, h bit-identical ----
    for (const bool ybf : {true, false}) {
        const std::string yt   = ybf ? " y=BF16" : " y=F32";
        const P17W3Out    base = run_wr(16u, ybf, 1);
        CHECK(nf16(base.x) == 0u && nf16(base.xm) == 0u && nf32(base.inj) == 0u);
        for (const uint32_t T : {5u, 6u, 8u, 12u, 16u}) {
            const std::string tg = " T=" + std::to_string(T) + yt;
            const P17W3Out    a  = run_wr(T, ybf, 1);
            const P17W3Out    b  = run_wr(T, ybf, 0);
            same_wr(tg + " rows_exact vs T=16", a, base, T, 0u);
            check_bits(("p17w3 write_read h P17=1 vs 0" + tg).c_str(), a.xm.data(), b.xm.data(), a.xm.size() * 2u);
            CHECK(nf16(a.x) == 0u && nf32(a.inj) == 0u);
            const double d_inj = max_abs_f32(a.inj, b.inj), d_x = max_excess_bf16(a.x, b.x);
            std::printf("  p17w3 write_read parity%s: max_abs inj=%.3e x(excess over 1 bf16 ulp)=%.3e\n", tg.c_str(), d_inj, d_x);
            CHECK(d_inj < 2e-2 && d_x < 2e-2);
        }
    }

    // ---- B4. HipGraph capture + replay (launch_hc_read + launch_hc_mixer, T = 12) == eager; counters advance at capture only ----
    {
        const uint32_t T    = 12u;
        auto           dx   = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb  = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws   = dalloc(wsb);
        const auto     enqueue = [&]() {
            CHECK_OK(launch_hc_read(*gpu.st, hw, hv(0u, T), dx.view(), dinj.view(), ws.view(), T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, hv(0u, T), dxm.view(), ws.view(), T));
        };
        const auto grab = [&]() {
            P17W3Out o;
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
            o.inj = dl<float>(dinj.view(), size_t(T) * HC);
            o.dws = dl<float>(ws.view(q4_align256(uint64_t(T) * N * 4u), uint64_t(T) * LR * 4u), size_t(T) * LR);
            return o;
        };
        q4_set_hc_dec_wmma_p17_override_for_test(1);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        enqueue();
        sync();
        const P17W3Out eager = grab();
        std::unique_ptr<HipGraphExec> exec;
        qwen4_hc_reset_p17w3_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        enqueue();
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(qwen4_hc_dec_wmma_p17_down_launches_for_test() == 2u && qwen4_hc_dec_wmma_p17_up_launches_for_test() == 2u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));  // replays must not depend on workspace contents
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                same_read(" T=12 graph replay " + std::to_string(rep) + " vs eager", grab(), eager, T, 0u);
            }
        }
        CHECK(qwen4_hc_dec_wmma_p17_down_launches_for_test() == 2u && qwen4_hc_dec_wmma_p17_up_launches_for_test() == 2u);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
    }

    // ======================================================================== Part C: PF_W3_P17 (Class F INT8 down prefetch)
    qwen4_hc_set_du_64wg_p17_override_for_test(-1);
    HipBlasLtContext& bl = gpu.dev->blaslt();
    const auto        pin_pf = [](int pf) {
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
        qwen4_hc_set_prefill_i8_w16_override_for_test(1);
        q4_set_hc_pf_w3_p17_override_for_test(pf);
    };
    const auto unpin_pf = []() {
        q4_set_hc_pf_w3_p17_override_for_test(-1);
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
    // kind 0 = launch_hc_read_f (inj), 1 = launch_hc_mixer_f (no inj), 2 / 3 = launch_hc_write_read_f (BF16 / F32 y).
    const auto run_pf = [&](int kind, const std::vector<uint16_t>& h0, const std::vector<float>& inj0,
                            const std::vector<uint16_t>& yb, const std::vector<float>& yf, uint32_t T, int pf) {
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           dh = dup(h0), dinj = dup(inj0), dyb = dup(yb), dyf = dup(yf), dx = dalloc(size_t(T) * H * 2u);
        auto           ws = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        qwen4_hc_reset_w16_launches_for_test();
        qwen4_hc_reset_p17w3_launches_for_test();
        pin_pf(pf);
        if (kind == 0) {
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
        } else if (kind == 1) {
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dx.view(), ws.view(), T, kQ4RmsEps));
        } else {
            const bool       ybf = kind == 2;
            const DeviceView yv  = ybf ? dyb.view() : dyf.view();
            const Q4DType    yt  = ybf ? Q4DType::BF16 : Q4DType::F32;
            CHECK(hc_write_read_f_supported(hw, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
            CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T,
                                            kQ4RmsEps));
        }
        sync();
        CHECK(qwen4_hc_prefill_i8_w16_launches_for_test() == 1u);  // the W16 INT8 pair ran
        unpin_pf();
        P17W3PfOut o;
        const uint64_t rb = q4_align256(uint64_t(T) * 4u * sizeof(float));
        o.h    = dl<uint16_t>(dh.view(), size_t(T) * N);
        o.x    = dl<uint16_t>(dx.view(), size_t(T) * H);
        if (kind != 1) o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        o.dws  = dl<float>(ws.view(rb, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };

    const char* const kind_name[4] = {"read_f", "mixer_f", "write_read_f y=BF16", "write_read_f y=F32"};
    for (const uint32_t T : {64u, 128u, 257u, 2048u, 2049u}) {
        const auto               h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        const auto               yb   = rand_bf16(rg, size_t(T) * H, 0.75);
        std::vector<float>       yf(size_t(T) * H), ij(size_t(T) * HC);
        for (float& v : yf) v = static_cast<float>(rg.gauss() * 0.75);
        for (float& v : ij) v = static_cast<float>(rg.uni() * 2.0);
        for (int kind = 0; kind < 4; ++kind) {
            const std::string tg = std::string(" ") + kind_name[kind] + " T=" + std::to_string(T);
            const P17W3PfOut  on  = run_pf(kind, h0, ij, yb, yf, T, 1);
            const P17W3PfOut  off = run_pf(kind, h0, ij, yb, yf, T, 0);
            CHECK(nf16(on.h) == 0u && nf16(on.x) == 0u && nf32(on.inj) == 0u && nf32(on.rinv) == 0u && nf32(on.dws) == 0u);
            check_bits(("p17w3 pf h" + tg).c_str(), on.h.data(), off.h.data(), on.h.size() * 2u);
            check_bits(("p17w3 pf x" + tg).c_str(), on.x.data(), off.x.data(), on.x.size() * 2u);
            if (kind != 1) check_bits(("p17w3 pf inj" + tg).c_str(), on.inj.data(), off.inj.data(), on.inj.size() * 4u);
            check_bits(("p17w3 pf r_inv" + tg).c_str(), on.rinv.data(), off.rinv.data(), on.rinv.size() * 4u);
            check_bits(("p17w3 pf dws" + tg).c_str(), on.dws.data(), off.dws.data(), on.dws.size() * 4u);
        }
    }
}
