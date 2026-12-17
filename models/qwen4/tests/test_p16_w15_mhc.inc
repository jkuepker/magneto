// models/qwen4/tests/test_p16_w15_mhc.inc -- [P16-W15] decode mHC W15 kernels + TP=2 prefill P2P bulk INT8 y_out tests.
//
// Included inside the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after test_p15_w2.inc / test_p15_w3.inc /
// test_p16_w14_mhc.inc), exposing `void p16w15_mhc_test()`.
//
// Part A: MAGNETO_Q4_HC_DEC_W15 (default 1; "0" = the W12 / W10 dispatch): k_hc_down_x_i8_wide16_w15 (launch_down_x_i8, T = 2..16)
//   and k_hc_up_mix_x_i8_rd16_w15<kFull> (launch_up_mix_x_i8<4>, T = 2..16) vs DEC_W15 = 0 with DEC_W12 = 0 (the W10 dispatch:
//   k_hc_down_x_i8_wide_vec16<4u> [gy = 1 | 2] + k_hc_up_mix_x_i8_rd16_vec16_w10 at T = 5..16, opt_vec16 + rd4 at T = 2..4) and vs
//   DEC_W12 = 1 (the W12 kernels), with the W10 / W12 Part B pins (mode-0 SIMT vec16 mtile, per-row INT8 shadows, MT_OPT / MT_WIDE /
//   DEC_W10 on, WMMA_EXACT / MT_WMMA / INT8_DIRECT off):
//     - launch_hc_read + launch_hc_mixer (x, xm, inj, dws, hn), launch_hc_norm_w32_x + launch_hc_read_from_hn (x, inj, dws) and
//       launch_hc_write_read (h, x, inj; BF16 and F32 y) 0-bit-diff at T = 1, 2, 3, 4, 5, 7, 8, 9, 12, 16 under MT8 = 1 and 0;
//     - rows_exact: the T = 1 launch of row t == row t of the T-token launch (every row; write_read rows 0 and T - 1);
//     - exact host launch counters per entry point (read / mixer with MT8 = 1 fuse norm + down and never reach the W15 down);
//       T = 1 and T = 17 never reach W15;
//     - lowrank 128 (k_hc_up_mix_x_i8_rd16_w15<false>, 32 down WGs) and lowrank 8 (lowrank / 4 < hc: the read's down keeps the
//       old dispatch, the mixer's down takes W15 with 2 WGs; lowrank % 16 != 0 keeps up + mix off the vec16 kernels);
//     - HipGraph capture + replay at T = 12 and 16 (launch_hc_write_read + launch_hc_mixer) == eager W15 == eager W15 = 0;
//       counters advance at capture only.
// Part B: MAGNETO_Q4_P2P_DEFER_PREFILL_W15 / launch_p2p_allreduce_bulk_i8_out (loopback, ranks 0 / 1, T = 256 / 1024, BF16 and F32
//   y_out): h of `bulk_i8_out + launch_hc_write(y_out)` == h of the mode-3 launch_p2p_allreduce_hc_write (legacy and BULK_OPT
//   sequences, interleaved on one state), F32 y_out in place over the input == separate buffer, BF16 y_out == RNE(F32 y_out),
//   deterministic repeats, p2p_bulk_i8_out_supported negative cases (knob 0, T < 256, wire_bf16 false, hidden % 64, prefill modes
//   0 / 1 / 2, capturing), rejected launches enqueue nothing (the channel stays in sync), error word 0.

} // namespace
namespace magneto::qwen4 {
void     qwen4_hc_set_dec_w15_override_for_test(int mode);
bool     q4_hc_dec_w15_enabled() noexcept;
uint64_t qwen4_hc_dec_w15_launches_for_test() noexcept;
uint64_t qwen4_hc_dec_w15_down_launches_for_test() noexcept;
uint64_t qwen4_hc_dec_w15_up_launches_for_test() noexcept;
void     qwen4_hc_reset_dec_w15_launches_for_test() noexcept;
void     qwen4_hc_set_dec_w10_override_for_test(int mode);
bool     q4_hc_dec_w10_enabled() noexcept;
void     qwen4_hc_set_dec_w12_override_for_test(int mode);
bool     q4_hc_dec_w12_enabled() noexcept;
} // namespace magneto::qwen4
namespace {

struct P16W15Out {
    std::vector<uint16_t> x;
    std::vector<uint16_t> xm;  // mixer x (read path) / post-write residual h (write_read path)
    std::vector<float>    inj;
    std::vector<float>    dws;
    std::vector<float>    hn;
};

[[maybe_unused]] void p16w15_mhc_test() {
    std::printf("[p16-w15] mHC decode DEC_W15 (wide16 down + bf16-unpacked rd16 up) vs W10 / W12 (bit-equal); TP=2 prefill "
                "bulk INT8 y_out (defer) vs mode-3 hc_write (bit-equal)\n");
    struct Reset {
        ~Reset() {
            qwen4_hc_set_dec_w15_override_for_test(-1);
            qwen4_hc_set_dec_w12_override_for_test(-1);
            qwen4_hc_set_dec_w10_override_for_test(-1);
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
            k_p2p::p2p_set_defer_prefill_w15_override_for_test(-1);
            k_p2p::p2p_set_prefill_mode_override_for_test(-1);
            k_p2p::p2p_set_bulk_opt_override_for_test(-1);
        }
    } reset_guard;

    // ---- Knobs: override 0 / 1 / -1; HC_DEC_W15 default OFF (opt-in), P2P_DEFER_PREFILL_W15 default ON ----
    qwen4_hc_set_dec_w15_override_for_test(0);
    CHECK(!q4_hc_dec_w15_enabled());
    qwen4_hc_set_dec_w15_override_for_test(1);
    CHECK(q4_hc_dec_w15_enabled());
    qwen4_hc_set_dec_w15_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_DEC_W15") == nullptr) CHECK(!q4_hc_dec_w15_enabled());
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(0);
    CHECK(!k_p2p::p2p_defer_prefill_w15());
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(1);
    CHECK(k_p2p::p2p_defer_prefill_w15());
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_P2P_DEFER_PREFILL_W15") == nullptr) CHECK(k_p2p::p2p_defer_prefill_w15());

    Rng          rg(0x16C15ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    const auto nw_b = uni_bf16(rg, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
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

    // ======================================================================== Part A: DEC_W15 (decode / verify)
    // The W10 / W12 Part B pins: mode-0 SIMT vec16 mtile on the per-row INT8 shadows, MT_OPT / MT_WIDE / DEC_W10 on, MT_WMMA off.
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(1);
    hc_set_mt_wide_override_for_test(1);
    hc_set_mt_wmma_override_for_test(0);
    qwen4_hc_set_dec_w10_override_for_test(1);
    qwen4_hc_set_dec_w12_override_for_test(0);
    CHECK(hc_mt_opt_enabled() && q4_hc_mt_wide_enabled() && q4_hc_dec_w10_enabled() && !q4_hc_dec_w12_enabled());

    // w15 = 1: W15; w15 = 0, w12 = 0: the W10 dispatch; w15 = 0, w12 = 1: the W12 kernels.
    const auto set_dec = [](int w15, int w12) {
        qwen4_hc_set_dec_w15_override_for_test(w15);
        qwen4_hc_set_dec_w12_override_for_test(w12);
    };

    const uint32_t Tmax  = 17u;
    const auto     hall  = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dhall = dup(hall);
    const auto     hv    = [&](uint32_t t0, uint32_t T) { return dhall.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    // launch_hc_read + launch_hc_mixer on h rows (read-only), 0xFF-poisoned workspace.
    const auto run_read = [&](const HcWeights& w, const DeviceView& hview, uint32_t T) {
        P16W15Out      o;
        const uint32_t lr = w.lowrank;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_read(*gpu.st, w, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * lr * 4u), size_t(T) * lr);
        CHECK_OK(launch_hc_mixer(*gpu.st, w, hview, dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    // launch_hc_norm_w32_x + launch_hc_read_from_hn (production geometry only), 0xFF-poisoned workspace.
    const auto run_rfh = [&](const HcWeights& w, const DeviceView& hview, uint32_t T) {
        P16W15Out      o;
        const uint32_t lr = w.lowrank;
        auto           dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, w, hview, ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, w, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * lr * 4u), size_t(T) * lr);
        return o;
    };
    // launch_hc_write_read on rows [t0, t0 + T) of hall / y / inj (fresh uploads every call: in-place launch).
    const auto run_wr = [&](const HcWeights& w, uint32_t t0, uint32_t T, bool ybf) {
        P16W15Out                   o;
        const std::vector<uint16_t> h0(hall.begin() + ptrdiff_t(size_t(t0) * N), hall.begin() + ptrdiff_t(size_t(t0 + T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yb_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yf_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC),
                                        inj_all.begin() + ptrdiff_t(size_t(t0 + T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), w.lowrank));
        const DeviceView yv = ybf ? dyb.view() : dyf.view();
        const Q4DType    yt = ybf ? Q4DType::BF16 : Q4DType::F32;
        CHECK(hc_write_read_supported(w, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        CHECK_OK(launch_hc_write_read(*gpu.st, w, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        sync();
        o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);  // post-write residual h
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto same = [&](const std::string& tag, const P16W15Out& a, const P16W15Out& b, size_t rows, size_t row0_b,
                          size_t lr) {
        check_bits(("p16w15 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w15 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p16w15 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w15 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * lr], rows * lr * 4u);
        check_bits(("p16w15 hc hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };
    const auto same_rfh = [&](const std::string& tag, const P16W15Out& a, const P16W15Out& b, size_t lr) {
        check_bits(("p16w15 hc read_from_hn x" + tag).c_str(), a.x.data(), b.x.data(), a.x.size() * 2u);
        check_bits(("p16w15 hc read_from_hn inj" + tag).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w15 hc read_from_hn dws" + tag).c_str(), a.dws.data(), b.dws.data(), a.x.size() / H * lr * 4u);
    };
    const auto same_wr = [&](const std::string& tag, const P16W15Out& a, const P16W15Out& b, size_t rows, size_t row0_b) {
        check_bits(("p16w15 hc_write_read h" + tag).c_str(), a.xm.data(), &b.xm[row0_b * N], rows * N * 2u);
        check_bits(("p16w15 hc_write_read x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w15 hc_write_read inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
    };
    const auto finite_x = [&](const P16W15Out& a) {
        return nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.dws) == 0u && nf32(a.hn) == 0u;
    };
    // Host launch counters (down, up) after `fn` under the current pins.
    const auto counted = [&](auto&& fn, uint64_t want_down, uint64_t want_up, const std::string& tag) {
        qwen4_hc_reset_dec_w15_launches_for_test();
        auto           r  = fn();
        const uint64_t dn = qwen4_hc_dec_w15_down_launches_for_test();
        const uint64_t up = qwen4_hc_dec_w15_up_launches_for_test();
        if (dn != want_down || up != want_up) {
            std::fprintf(stderr, "  FAIL p16w15 launch counters%s: down %llu (want %llu), up %llu (want %llu)\n", tag.c_str(),
                         static_cast<unsigned long long>(dn), static_cast<unsigned long long>(want_down),
                         static_cast<unsigned long long>(up), static_cast<unsigned long long>(want_up));
        }
        CHECK(dn == want_down && up == want_up);
        CHECK(qwen4_hc_dec_w15_launches_for_test() == dn + up);
        return r;
    };

    // [P17-W1] Part A asserts W15 launch counters (`DEC_W15`); hold P17-W1 64wg off here and restore below.
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    // T = 1 reference rows (the T = 1 kernels never depend on DEC_W15 / W12).
    set_dec(1, 0);
    std::vector<P16W15Out> one(16u);
    for (uint32_t t = 0u; t < 16u; ++t) one[t] = counted([&] { return run_read(hw, hv(t, 1u), 1u); }, 0u, 0u, " T=1 read");

    for (const int mt8 : {1, 0}) {
        hc_set_mt8_override_for_test(mt8);
        for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 12u, 16u}) {
            const std::string tg  = " T=" + std::to_string(T) + " MT8=" + std::to_string(mt8);
            const bool        w15 = T >= 2u;
            // read (inj) + mixer: up always W15 at T >= 2; the down reaches launch_down_x_i8 only with MT8 = 0 (MT8 = 1 fuses
            // the norm into k_hc_norm_down_x_i8_mt_vec16).
            const uint64_t rd_down = (w15 && mt8 == 0) ? 2u : 0u, rd_up = w15 ? 2u : 0u;
            set_dec(1, 0);
            const P16W15Out a  = counted([&] { return run_read(hw, hv(0u, T), T); }, rd_down, rd_up, " read W15" + tg);
            const P16W15Out fa = counted([&] { return run_rfh(hw, hv(0u, T), T); }, w15 ? 1u : 0u, w15 ? 1u : 0u,
                                         " read_from_hn W15" + tg);
            set_dec(0, 0);
            const P16W15Out b  = counted([&] { return run_read(hw, hv(0u, T), T); }, 0u, 0u, " read W10" + tg);
            const P16W15Out fb = counted([&] { return run_rfh(hw, hv(0u, T), T); }, 0u, 0u, " read_from_hn W10" + tg);
            set_dec(0, 1);
            const P16W15Out c  = counted([&] { return run_read(hw, hv(0u, T), T); }, 0u, 0u, " read W12" + tg);
            const P16W15Out fc = counted([&] { return run_rfh(hw, hv(0u, T), T); }, 0u, 0u, " read_from_hn W12" + tg);
            same(tg + " DEC_W15=1 vs W10", a, b, T, 0u, LR);
            same(tg + " DEC_W15=1 vs W12", a, c, T, 0u, LR);
            same_rfh(tg + " DEC_W15=1 vs W10", fa, fb, LR);
            same_rfh(tg + " DEC_W15=1 vs W12", fa, fc, LR);
            CHECK(finite_x(a) && nf16(fa.x) == 0u && nf32(fa.inj) == 0u && nf32(fa.dws) == 0u);
            check_bits(("p16w15 hc read_from_hn x vs hc_read" + tg).c_str(), fa.x.data(), a.x.data(), a.x.size() * 2u);
            check_bits(("p16w15 hc read_from_hn inj vs hc_read" + tg).c_str(), fa.inj.data(), a.inj.data(),
                       a.inj.size() * 4u);

            // rows_exact under DEC_W15 = 1: T = 1 row t == row t of the T-token launch (every row).
            for (uint32_t t = 0u; t < T; ++t) {
                same(" T=1 row " + std::to_string(t) + " vs" + tg + " DEC_W15=1", one[t], a, 1u, t, LR);
            }

            // Fused write + read (write_norm_x -> launch_down_x_i8 -> launch_up_mix_x_i8), BF16 and F32 y.
            for (const bool ybf : {true, false}) {
                const std::string wt = tg + (ybf ? " y=BF16" : " y=F32");
                set_dec(1, 0);
                const P16W15Out wa = counted([&] { return run_wr(hw, 0u, T, ybf); }, w15 ? 1u : 0u, w15 ? 1u : 0u,
                                             " write_read W15" + wt);
                set_dec(0, 0);
                const P16W15Out wb = run_wr(hw, 0u, T, ybf);
                set_dec(0, 1);
                const P16W15Out wc = run_wr(hw, 0u, T, ybf);
                same_wr(wt + " DEC_W15=1 vs W10", wa, wb, T, 0u);
                same_wr(wt + " DEC_W15=1 vs W12", wa, wc, T, 0u);
                CHECK(nf16(wa.x) == 0u && nf16(wa.xm) == 0u && nf32(wa.inj) == 0u);
                if (mt8 == 1) {
                    set_dec(1, 0);
                    for (const uint32_t t : {0u, T - 1u}) {
                        const P16W15Out w1 = run_wr(hw, t, 1u, ybf);
                        same_wr(" T=1 row " + std::to_string(t) + " vs" + wt + " DEC_W15=1", w1, wa, 1u, t);
                    }
                }
            }
        }
    }
    hc_set_mt8_override_for_test(1);

    // T = 17 (read_from_hn accepts T <= 32): never W15 (down T <= 16 guard, up T <= kXTokens dispatch), identical to DEC_W15 = 0.
    {
        set_dec(1, 0);
        const P16W15Out a = counted([&] { return run_rfh(hw, hv(0u, 17u), 17u); }, 0u, 0u, " read_from_hn T=17 W15");
        set_dec(0, 0);
        const P16W15Out b = run_rfh(hw, hv(0u, 17u), 17u);
        same_rfh(" T=17 DEC_W15=1 vs 0", a, b, LR);
    }

    // Other low ranks: 128 (k_hc_up_mix_x_i8_rd16_w15<false>, 32 down WGs) and 8 (lowrank / 4 = 2 < hc: the read's down keeps the
    // W10 / opt dispatch, the mixer's down takes W15 with 2 WGs; lowrank % 16 != 0 keeps up + mix off the vec16 kernels and makes
    // write_read / read_from_hn unsupported). MT8 = 0 so every down goes through launch_down_x_i8.
    hc_set_mt8_override_for_test(0);
    for (const uint32_t lr : {128u, 8u}) {
        const auto wd2 = rand_bf16(rg, size_t(lr) * N, 3.0 / std::sqrt(static_cast<double>(N)));
        const auto wu2 = rand_bf16(rg, N * size_t(lr), 3.0 / std::sqrt(static_cast<double>(lr)));
        auto       dwd2 = dup(wd2), dwu2 = dup(wu2);
        auto dwd2_i8 = dalloc(size_t(lr) * N), dwd2_s = dalloc(size_t(lr) * 4u), dwu2_i8 = dalloc(N * size_t(lr)),
             dwu2_s = dalloc(N * 4u);
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd2.view(), dwd2_i8.view(), dwd2_s.view(), lr, uint32_t(N)));
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu2.view(), dwu2_i8.view(), dwu2_s.view(), uint32_t(N), lr));
        sync();
        const HcWeights hwl{dnw.view(),     dwd2.view(),    dwu2.view(),     dwi.view(),  dwd2_i8.view(), dwd2_s.view(),
                            dwu2_i8.view(), dwu2_s.view(), uint32_t(H),     uint32_t(HC), lr};
        const bool      full_geo = (lr % 16u) == 0u;
        set_dec(1, 0);
        std::vector<P16W15Out> one_l(16u);
        for (uint32_t t = 0u; t < 16u; ++t) one_l[t] = run_read(hwl, hv(t, 1u), 1u);
        for (const uint32_t T : {2u, 5u, 9u, 16u}) {
            const std::string tg = " lowrank=" + std::to_string(lr) + " T=" + std::to_string(T);
            set_dec(1, 0);
            // lowrank 128: read + mixer down both W15, up both W15; lowrank 8: only the mixer's down (inj == nullptr) is W15.
            const P16W15Out a = counted([&] { return run_read(hwl, hv(0u, T), T); }, full_geo ? 2u : 1u, full_geo ? 2u : 0u,
                                        " read W15" + tg);
            set_dec(0, 0);
            const P16W15Out b = run_read(hwl, hv(0u, T), T);
            same(tg + " DEC_W15=1 vs W10", a, b, T, 0u, lr);
            CHECK(finite_x(a));
            if (full_geo) {  // lowrank % 16 != 0 runs the generic (non-vec16) up + mix: not part of the rows_exact contract here
                for (uint32_t t = 0u; t < T; ++t) {
                    same(" T=1 row " + std::to_string(t) + " vs" + tg + " DEC_W15=1", one_l[t], a, 1u, t, lr);
                }
                set_dec(1, 0);
                const P16W15Out wa = counted([&] { return run_wr(hwl, 0u, T, true); }, 1u, 1u, " write_read W15" + tg);
                set_dec(0, 0);
                const P16W15Out wb = run_wr(hwl, 0u, T, true);
                same_wr(tg + " y=BF16 DEC_W15=1 vs W10", wa, wb, T, 0u);
            }
        }
    }
    hc_set_mt8_override_for_test(1);

    // HipGraph capture + replay (launch_hc_write_read + launch_hc_mixer, DEC_W15 = 1) == eager W15 == eager W10. write_read updates
    // h / inj in place, so both are re-uploaded before every run. Counters advance at capture only (write_read: down + up; mixer
    // with MT8 = 1: up only).
    for (const uint32_t T : {12u, 16u}) {
        const std::vector<uint16_t> h0(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin(), yb_all.begin() + ptrdiff_t(size_t(T) * H));
        const std::vector<float>    ijs(inj_all.begin(), inj_all.begin() + ptrdiff_t(size_t(T) * HC));
        auto dhh = dalloc(size_t(T) * N * 2u), dinj = dalloc(size_t(T) * HC * 4u), dyb = dup(ybs);
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u);
        auto wsw = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        auto wsm = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const auto reset_in = [&]() {
            upload_bytes(dhh.view(), h0.data(), h0.size() * 2u);
            upload_bytes(dinj.view(), ijs.data(), ijs.size() * 4u);
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
            sync();
        };
        const auto enqueue = [&]() {
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), dyb.view(), Q4DType::BF16, dinj.view(), dx.view(), wsw.view(),
                                          T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, hv(0u, T), dxm.view(), wsm.view(), T));
        };
        const auto grab = [&]() {
            P16W15Out o;
            o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.inj = dl<float>(dinj.view(), size_t(T) * HC);
            P16W15Out m;
            m.x = dl<uint16_t>(dxm.view(), size_t(T) * H);
            return std::make_pair(o, m);
        };
        set_dec(0, 0);
        reset_in();
        enqueue();
        sync();
        const auto ref = grab();
        set_dec(1, 0);
        reset_in();
        enqueue();
        sync();
        const auto eager = grab();
        const std::string tg = " T=" + std::to_string(T);
        same_wr(tg + " eager DEC_W15=1 vs W10", eager.first, ref.first, T, 0u);
        check_bits(("p16w15 mixer x eager DEC_W15=1 vs W10" + tg).c_str(), eager.second.x.data(), ref.second.x.data(),
                   size_t(T) * H * 2u);

        std::unique_ptr<HipGraphExec> exec;
        qwen4_hc_reset_dec_w15_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        enqueue();
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(qwen4_hc_dec_w15_down_launches_for_test() == 1u && qwen4_hc_dec_w15_up_launches_for_test() == 2u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                reset_in();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto        g  = grab();
                const std::string rt = tg + " replay " + std::to_string(rep);
                same_wr(rt + " graph DEC_W15=1 vs eager", g.first, eager.first, T, 0u);
                check_bits(("p16w15 mixer x graph vs eager" + rt).c_str(), g.second.x.data(), eager.second.x.data(),
                           size_t(T) * H * 2u);
            }
        }
        CHECK(qwen4_hc_dec_w15_down_launches_for_test() == 1u && qwen4_hc_dec_w15_up_launches_for_test() == 2u);
    }
    set_dec(-1, -1);
    qwen4_hc_set_du_64wg_p17_override_for_test(-1);

    // ======================================================================== Part B: bulk INT8 y_out (TP=2 prefill defer)
    // The bulk buffers are allocated by p2p_allreduce_create only while the requested prefill mode is >= 2: pin mode 3 first.
    k_p2p::p2p_set_prefill_mode_override_for_test(3);
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(1);
    const uint32_t PH = 2048u, PHC = 4u, PTmax = 1024u;
    for (const int rank : {0, 1}) {
        k_p2p::P2PAllReduceState st;
        CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, rank, uint64_t(PTmax) * PH * 4u, 8u, &st));
        st.spin_limit = 4000000u;
        CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
        CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
        CHECK(st.bulk_connected);
        const auto err_word = [&]() {
            uint32_t e = 0u;
            CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, st, &e));
            return e;
        };

        // ---- p2p_bulk_i8_out_supported: positive / negative cases (symmetric pure function of knobs + T + state) ----
        CHECK(k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, PH, true));
        CHECK(k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, PTmax, PH, true));
        CHECK(!k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 255u, PH, true));
        CHECK(!k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, PH, false));
        CHECK(!k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, 2048u + 32u, true));
        CHECK(!k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 4u * PTmax, PH, true));  // ne * 2 > slot_bytes (8 MiB)
        k_p2p::p2p_set_defer_prefill_w15_override_for_test(0);
        CHECK(!k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, PH, true));
        k_p2p::p2p_set_defer_prefill_w15_override_for_test(1);
        for (const int m : {0, 1, 2}) {
            k_p2p::p2p_set_prefill_mode_override_for_test(m);
            CHECK(!k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, PH, true));
        }
        for (const int m : {4, 5}) {  // bitwise-equal INT8 modes: routed through the mode-3 bulk protocol
            k_p2p::p2p_set_prefill_mode_override_for_test(m);
            CHECK(k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, PH, true));
        }
        k_p2p::p2p_set_prefill_mode_override_for_test(3);
        {
            // Under HipGraph capture the prefill modes resolve to 0: never supported. (The capture holds one memset node.)
            auto                          scratch = dalloc(256u);
            std::unique_ptr<HipGraphExec> gexec;
            CHECK_OK(gpu.st->begin_capture());
            const bool cap_ok = k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, 256u, PH, true);
            CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
            CHECK_OK(gpu.st->end_capture(&gexec));
            CHECK(!cap_ok);
        }

        for (const uint32_t T : {256u, 1024u}) {
            const size_t       n = size_t(T) * PH;
            std::vector<float> in_f32(n);
            for (auto& v : in_f32) v = static_cast<float>(rg.gauss() * 1.5);
            in_f32[0] = -0.0f;
            for (size_t i = 64; i < 128; ++i) in_f32[i] = 0.0f;              // an all-zero group (scale 0)
            in_f32[n / 2u] = std::numeric_limits<float>::quiet_NaN();        // a NaN group (scale NaN)
            in_f32[n - 1u] = 1e-40f;                                         // subnormal
            const auto         h_init = rand_bf16(rg, size_t(T) * PHC * PH, 1.0);
            std::vector<float> inj(size_t(T) * PHC);
            for (auto& v : inj) v = static_cast<float>(0.1 + 1.8 * rg.uni());
            auto din = dup(in_f32), dinj = dup(inj);

            std::vector<float> y_f32_prev;
            for (const bool rnd : {false, true}) {
                const std::string tg = " rank=" + std::to_string(rank) + " T=" + std::to_string(T) + (rnd ? " bf16" : " f32");
                std::vector<uint8_t> y_opt0;  // y_out bytes of the BULK_OPT = 0 sequence (== BULK_OPT = 1, bit for bit)
                for (const int opt : {0, 1}) {
                    // BULK_OPT pinned for the whole iteration: the reference mode-3 hc_write AND every bulk_i8_out call below
                    // take the legacy (opt = 0: pack, gate, copy, ready, reduce, ack) or the fused (opt = 1) sequence.
                    k_p2p::p2p_set_bulk_opt_override_for_test(opt);
                    CHECK(k_p2p::p2p_bulk_opt() == (opt != 0));
                    auto h_ref = dup(h_init);
                    k_p2p::P2PAllReduceHcWriteArgs fa;
                    fa.input      = din.view();
                    fa.h          = h_ref.view();
                    fa.inj        = dinj.view();
                    fa.num_tokens = T;
                    fa.hidden     = PH;
                    fa.hc         = PHC;
                    fa.round_bf16 = rnd;
                    fa.wire_bf16  = true;
                    CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, st, fa));

                    // Defer path (same BULK_OPT sequence): bulk_i8_out -> y_out, then the (deferred) plain hc_write of y_out.
                    auto h_def = dup(h_init);
                    auto dy    = dalloc(n * (rnd ? 2u : 4u));
                    CHECK_OK(gpu.st->memset_async(dy.view(), 0xFF, n * (rnd ? 2u : 4u)));
                    k_p2p::P2PAllReduceBulkOutArgs oa;
                    oa.input      = din.view();
                    oa.y_out      = dy.view();
                    oa.num_tokens = T;
                    oa.hidden     = PH;
                    oa.round_bf16 = rnd;
                    CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
                    CHECK_OK(launch_hc_write(*gpu.st, h_def.view(), dy.view(), rnd ? Q4DType::BF16 : Q4DType::F32,
                                             dinj.view(), T, PH, PHC));
                    sync();
                    CHECK(err_word() == 0u);
                    const auto hr = dl<uint16_t>(h_ref.view(), size_t(T) * PHC * PH);
                    const auto hd = dl<uint16_t>(h_def.view(), size_t(T) * PHC * PH);
                    check_bits(("p16w15 bulk_i8_out + hc_write h vs mode-3 hc_write" + tg + " opt=" + std::to_string(opt))
                                   .c_str(),
                               hd.data(), hr.data(), hd.size() * 2u);
                    // y_out of the legacy and the fused sequence: bit-identical.
                    {
                        const auto yb = dl<uint8_t>(dy.view(), n * (rnd ? 2u : 4u));
                        if (opt == 0) {
                            y_opt0 = yb;
                        } else {
                            CHECK(y_opt0.size() == yb.size());
                            if (y_opt0.size() == yb.size()) {
                                check_bits(("p16w15 bulk_i8_out y BULK_OPT=1 vs 0" + tg).c_str(), yb.data(), y_opt0.data(),
                                           yb.size());
                            }
                        }
                    }

                    if (opt == 0) {
                        // Deterministic repeat (same y bits).
                        auto dy2 = dalloc(n * (rnd ? 2u : 4u));
                        oa.y_out = dy2.view();
                        CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
                        sync();
                        CHECK(err_word() == 0u);
                        if (rnd) {
                            const auto y1 = dl<uint16_t>(dy.view(), n), y2 = dl<uint16_t>(dy2.view(), n);
                            check_bits(("p16w15 bulk_i8_out y repeat" + tg).c_str(), y2.data(), y1.data(), n * 2u);
                            // BF16 y_out == RNE(F32 y_out of the round_bf16 = false call) on every finite element.
                            CHECK(y_f32_prev.size() == n);
                            size_t bad = 0u;
                            for (size_t i = 0; i < n && i < y_f32_prev.size(); ++i) {
                                if (std::isfinite(y_f32_prev[i])) bad += (f2b(y_f32_prev[i]) != y1[i]) ? 1u : 0u;
                                else bad += std::isfinite(b2f(y1[i])) ? 1u : 0u;
                            }
                            if (bad != 0u) std::fprintf(stderr, "  FAIL p16w15 bf16 y != RNE(f32 y)%s: %zu elems\n", tg.c_str(), bad);
                            CHECK(bad == 0u);
                        } else {
                            const auto y1 = dl<float>(dy.view(), n), y2 = dl<float>(dy2.view(), n);
                            check_bits(("p16w15 bulk_i8_out y repeat" + tg).c_str(), y2.data(), y1.data(), n * 4u);
                            y_f32_prev = y1;
                            // In place over the input (F32): identical y bits; the input buffer is consumed by the pack first.
                            auto dio = dup(in_f32);
                            k_p2p::P2PAllReduceBulkOutArgs ia = oa;
                            ia.input = dio.view();
                            ia.y_out = dio.view();
                            CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, ia));
                            sync();
                            CHECK(err_word() == 0u);
                            const auto yi = dl<float>(dio.view(), n);
                            check_bits(("p16w15 bulk_i8_out y in-place" + tg).c_str(), yi.data(), y1.data(), n * 4u);
                        }
                    }
                    k_p2p::p2p_set_bulk_opt_override_for_test(-1);
                }
            }

            // Rejected calls enqueue nothing (no counter / epoch advance): knob off, partial overlap, T < 256. The next valid
            // call on the state must still match the reference (checked by the following T / rank iteration and below).
            {
                auto                           dy = dalloc(n * 4u);
                k_p2p::P2PAllReduceBulkOutArgs oa;
                oa.input      = din.view();
                oa.y_out      = dy.view();
                oa.num_tokens = T;
                oa.hidden     = PH;
                oa.round_bf16 = false;
                k_p2p::p2p_set_defer_prefill_w15_override_for_test(0);
                CHECK(!k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa).ok());
                k_p2p::p2p_set_defer_prefill_w15_override_for_test(1);
                k_p2p::P2PAllReduceBulkOutArgs po = oa;
                po.y_out = din.view(16u, n * 4u - 16u);  // starts inside `input`: partial overlap
                po.num_tokens = T - 1u;                  // keeps the size check satisfied
                CHECK(!k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, po).ok());
                k_p2p::P2PAllReduceBulkOutArgs so = oa;
                so.num_tokens = 255u;
                CHECK(!k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, so).ok());
                so.num_tokens = 0u;
                CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, so));  // symmetric no-op
                sync();
                CHECK(err_word() == 0u);
            }
        }

        // After all the interleaved calls: one more bulk_i8_out vs mode-3 pair at T = 256 (the channel is still in sync).
        {
            const uint32_t     T = 256u;
            const size_t       n = size_t(T) * PH;
            std::vector<float> in_f32(n);
            for (auto& v : in_f32) v = static_cast<float>(rg.gauss());
            const auto         h_init = rand_bf16(rg, size_t(T) * PHC * PH, 1.0);
            std::vector<float> inj(size_t(T) * PHC);
            for (auto& v : inj) v = static_cast<float>(0.1 + 1.8 * rg.uni());
            auto din = dup(in_f32), dinj = dup(inj), h_ref = dup(h_init), h_def = dup(h_init), dy = dalloc(n * 2u);
            k_p2p::P2PAllReduceHcWriteArgs fa;
            fa.input = din.view(); fa.h = h_ref.view(); fa.inj = dinj.view();
            fa.num_tokens = T; fa.hidden = PH; fa.hc = PHC; fa.round_bf16 = true; fa.wire_bf16 = true;
            k_p2p::P2PAllReduceBulkOutArgs oa;
            oa.input = din.view(); oa.y_out = dy.view(); oa.num_tokens = T; oa.hidden = PH; oa.round_bf16 = true;
            CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
            CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, st, fa));
            CHECK_OK(launch_hc_write(*gpu.st, h_def.view(), dy.view(), Q4DType::BF16, dinj.view(), T, PH, PHC));
            sync();
            CHECK(err_word() == 0u);
            const auto hr = dl<uint16_t>(h_ref.view(), size_t(T) * PHC * PH);
            const auto hd = dl<uint16_t>(h_def.view(), size_t(T) * PHC * PH);
            check_bits(("p16w15 bulk_i8_out final sync check rank=" + std::to_string(rank)).c_str(), hd.data(), hr.data(),
                       hd.size() * 2u);
        }
        CHECK(err_word() == 0u);
        CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    }
    k_p2p::p2p_set_prefill_mode_override_for_test(-1);
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(-1);
    k_p2p::p2p_set_bulk_opt_override_for_test(-1);
}
