// models/qwen4/tests/test_p17_w1_hc_p2p.inc -- [P17-W1] single-launch 64-WG fused decode HC (down + up), WHT6 wire + SDMA side-stream
// AllReduce + SP row exchange, and sequence-parallel prefill HC row slices.
//
// Included inside the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after test_p16_w16_dec_fuse.inc), exposing
// `void p17w1_hc_p2p_test()`; the .cpp (not owned by this wave) must `#include "test_p17_w1_hc_p2p.inc"` and call it from main()
// after p16w16_dec_fuse_test().
//
// Part A: MAGNETO_Q4_HC_DU_64WG_P17 -- launch_hc_read / launch_hc_mixer / launch_hc_write_read (BF16 + F32 y) /
//   launch_hc_norm_w32_x + launch_hc_read_from_hn at T = 1..17 with the fused launch ON vs OFF: x, xm, inj, dws, hn, h 0-bit-diff;
//   exact host launch counters; rows_exact (T = 1 row t == row t of the T-token launch); the self-resetting barrier word is 0 after
//   every launch; HipGraph capture + replay determinism with the workspace POISONED (0xFF) and a different-T launch plus a Class F
//   launch interleaved on the SAME workspace between replays (the case that catches a clobbered / non-idle barrier word).
// Part B: WHT6 primitives -- Walsh-basis round trip (orthonormality + 6-bit code layout), Gaussian accuracy with the per-group
//   error bound 4 * scale + relative rms, zero / NaN / Inf / subnormal groups, unpack_add commutativity, determinism.
// Part C: loopback launch_p2p_allreduce_wht6_out (SDMA side stream) == pack + unpack_add of the primitives (bit-exact, F32 and BF16,
//   in place over the input), interleaved with bulk_i8_out on the same bulk channel; launch_p2p_exchange_rows_bf16 loopback;
//   p2p_wht6_out_supported / p2p_rows_exchange_supported negative cases.
// Part D: sequence-parallel prefill HC -- launch_hc_read_f_rows_p17 / launch_hc_mixer (rows) / launch_hc_write_read_f_rows_p17 on the
//   two halves are 0-bit-diff vs the full-M launches (M = 1024 and M = 3072: the BM = 32 / 64 variant is keyed on the full M), rows
//   outside the slice stay untouched.

} // namespace
namespace magneto::qwen4 {
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
} // namespace magneto::qwen4
namespace {

struct P17Out {
    std::vector<uint16_t> x;
    std::vector<uint16_t> xm;   // mixer x (read path) / post-write residual h (write_read path)
    std::vector<float>    inj;
    std::vector<float>    dws;
    std::vector<float>    hn;
};

// fp16 bits -> float (host).
float p17_f16(uint16_t b) {
    const uint32_t s = (b >> 15) & 1u, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
    float          v = 0.0f;
    if (e == 0u) {
        v = std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31u) {
        v = m != 0u ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    }
    return s != 0u ? -v : v;
}

[[maybe_unused]] void p17w1_hc_p2p_test() {
    std::printf("[p17-w1] 64-WG fused decode HC (DU_64WG) vs separate launches (bit-equal) + graph replay; WHT6 wire + SDMA side "
                "stream + row exchange; SP-HC row slices (bit-equal)\n");
    struct Reset {
        ~Reset() {
            qwen4_hc_set_du_64wg_p17_override_for_test(-1);
            qwen4_set_pf_hc_sp_p17_override_for_test(-1);
            qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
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
            k_p2p::p2p_set_pf_sdma_wht6_override_for_test(-1);
            k_p2p::p2p_set_defer_prefill_w15_override_for_test(-1);
            k_p2p::p2p_set_prefill_mode_override_for_test(-1);
            k_p2p::p2p_set_bulk_opt_override_for_test(-1);
        }
    } reset_guard;

    // ---- Knobs: opt-in "1" (default 0 after Wave 1 pruning), override 0 / 1 / -1 ----
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    CHECK(!q4_hc_du_64wg_p17_enabled());
    qwen4_hc_set_du_64wg_p17_override_for_test(1);
    CHECK(q4_hc_du_64wg_p17_enabled());
    qwen4_hc_set_du_64wg_p17_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_DU_64WG_P17") == nullptr) CHECK(!q4_hc_du_64wg_p17_enabled());
    qwen4_set_pf_hc_sp_p17_override_for_test(0);
    CHECK(!q4_pf_hc_sp_p17_enabled());
    qwen4_set_pf_hc_sp_p17_override_for_test(1);
    CHECK(q4_pf_hc_sp_p17_enabled());
    qwen4_set_pf_hc_sp_p17_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_PF_HC_SP_P17") == nullptr) CHECK(!q4_pf_hc_sp_p17_enabled());
    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(0);
    CHECK(!k_p2p::p2p_pf_sdma_wht6_enabled());
    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(1);
    CHECK(k_p2p::p2p_pf_sdma_wht6_enabled());
    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_PF_SDMA_WHT6_P17") == nullptr) CHECK(!k_p2p::p2p_pf_sdma_wht6_enabled());

    Rng          rg(0x17A1ULL);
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

    // ======================================================================== Part A: DU_64WG
    // The default mode-0 SIMT vec16 mtile dispatch the fused kernel replays (per-row INT8 shadows; WMMA-exact / MT_WMMA / native w32 off).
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

    const uint32_t Tmax  = 17u;
    const auto     hall  = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dhall = dup(hall);
    const auto     hv    = [&](uint32_t t0, uint32_t T) { return dhall.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    // Host launch counter (fused enqueues) around `fn`; `want` = expected count.
    const auto counted = [&](auto&& fn, uint64_t want, const std::string& tag) {
        qwen4_hc_reset_du_64wg_p17_launches_for_test();
        auto           r   = fn();
        const uint64_t got = qwen4_hc_du_64wg_p17_launches_for_test();
        if (got != want) {
            std::fprintf(stderr, "  FAIL p17w1 launch counter%s: %llu (want %llu)\n", tag.c_str(),
                         static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        }
        CHECK(got == want);
        return r;
    };

    // The barrier word (last 8 B of the done slice) must idle at 0 after every fused launch.
    const auto bar_word = [&](const DeviceBuffer& ws, uint32_t T) {
        const uint64_t off = hc_wmma_done_offset_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)) + kQ4HcDoneBytes - 8u;
        return dl<uint64_t>(ws.view(off, 8u), 1u)[0];
    };

    // launch_hc_read + launch_hc_mixer on h rows (read-only), 0xFF-poisoned workspace.
    const auto run_read = [&](uint32_t t0, uint32_t T, bool* bar_idle) {
        P17Out         o;
        auto           dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_read(*gpu.st, hw, hv(t0, T), dx.view(), dinj.view(), ws.view(), T));
        sync();
        if (bar_idle != nullptr) *bar_idle = (bar_word(ws, T) == 0u);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hv(t0, T), dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    // launch_hc_norm_w32_x + launch_hc_read_from_hn, 0xFF-poisoned workspace.
    const auto run_rfh = [&](uint32_t T) {
        P17Out         o;
        auto           dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hv(0u, T), ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };
    // launch_hc_write_read on rows [t0, t0 + T) of hall / y / inj (fresh uploads every call: in-place launch).
    const auto run_wr = [&](uint32_t t0, uint32_t T, bool ybf) {
        P17Out                      o;
        const std::vector<uint16_t> h0(hall.begin() + ptrdiff_t(size_t(t0) * N), hall.begin() + ptrdiff_t(size_t(t0 + T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yb_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H), yf_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC),
                                        inj_all.begin() + ptrdiff_t(size_t(t0 + T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, ws.size()));
        const DeviceView yv = ybf ? dyb.view() : dyf.view();
        const Q4DType    yt = ybf ? Q4DType::BF16 : Q4DType::F32;
        CHECK(hc_write_read_supported(hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        sync();
        o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);  // post-write residual h
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    // `xm_w`: row width (elements) of o.xm: H (mixer x) or N (post-write h).
    const auto same = [&](const std::string& tag, const P17Out& a, const P17Out& b, size_t rows, size_t row0_b, size_t xm_w) {
        check_bits(("p17w1 x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p17w1 inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        if (!a.xm.empty()) check_bits(("p17w1 xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * xm_w], rows * xm_w * 2u);
        if (!a.dws.empty()) check_bits(("p17w1 dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
        if (!a.hn.empty()) check_bits(("p17w1 hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };

    // T = 1 reference rows, fused OFF.
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    std::vector<P17Out> one_ref(16u);
    for (uint32_t t = 0u; t < 16u; ++t) one_ref[t] = run_read(t, 1u, nullptr);

    bool any_fused = false;
    for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 12u, 16u, 17u}) {
        const std::string tg = " T=" + std::to_string(T);
        // Probe whether the fused launch can run here (knob + geometry + 64-WG residency); counters expect 0 otherwise.
        auto            pdx = dalloc(size_t(T) * H * 2u), pinj = dalloc(size_t(T) * HC * 4u);
        auto            pws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const DeviceView pinj_v = pinj.view();
        qwen4_hc_set_du_64wg_p17_override_for_test(1);
        const bool sup = hc_du_64wg_p17_supported(hw, hv(0u, T), nullptr, Q4DType::BF16, &pinj_v, pdx.view(), pws.view(), T);
        CHECK(sup == (T <= 16u));  // the fused launch exists exactly for T <= 16 (and a device that can hold 64 WGs)
        any_fused = any_fused || sup;

        // fused OFF (reference)
        qwen4_hc_set_du_64wg_p17_override_for_test(0);
        const P17Out ref  = run_read(0u, T, nullptr);
        const P17Out rrfh = (T >= 1u) ? run_rfh(T) : P17Out{};
        const P17Out rwb  = (T <= 16u) ? run_wr(0u, T, true) : P17Out{};
        const P17Out rwf  = (T <= 16u) ? run_wr(0u, T, false) : P17Out{};

        // fused ON: read + mixer = 2 launches, read_from_hn = 1, write_read = 1 each
        qwen4_hc_set_du_64wg_p17_override_for_test(1);
        bool         idle = false;
        const P17Out a    = counted([&] { return run_read(0u, T, &idle); }, sup ? 2u : 0u, " read" + tg);
        CHECK(!sup || idle);
        const P17Out fa  = counted([&] { return run_rfh(T); }, sup ? 1u : 0u, " read_from_hn" + tg);
        const P17Out wab = (T <= 16u) ? counted([&] { return run_wr(0u, T, true); }, sup ? 1u : 0u, " write_read bf16" + tg) : P17Out{};
        const P17Out waf = (T <= 16u) ? counted([&] { return run_wr(0u, T, false); }, sup ? 1u : 0u, " write_read f32" + tg) : P17Out{};

        same(tg + " DU=1 vs DU=0 read", a, ref, T, 0u, H);
        check_bits(("p17w1 read_from_hn x" + tg).c_str(), fa.x.data(), rrfh.x.data(), fa.x.size() * 2u);
        check_bits(("p17w1 read_from_hn inj" + tg).c_str(), fa.inj.data(), rrfh.inj.data(), fa.inj.size() * 4u);
        check_bits(("p17w1 read_from_hn dws" + tg).c_str(), fa.dws.data(), rrfh.dws.data(), fa.dws.size() * 4u);
        check_bits(("p17w1 read_from_hn x vs read" + tg).c_str(), fa.x.data(), a.x.data(), a.x.size() * 2u);
        check_bits(("p17w1 read_from_hn inj vs read" + tg).c_str(), fa.inj.data(), a.inj.data(), a.inj.size() * 4u);
        if (T <= 16u) {
            same(tg + " DU=1 vs DU=0 write_read bf16", wab, rwb, T, 0u, N);
            same(tg + " DU=1 vs DU=0 write_read f32", waf, rwf, T, 0u, N);
            CHECK(nf16(wab.x) == 0u && nf16(wab.xm) == 0u && nf32(wab.inj) == 0u);
            CHECK(nf16(waf.x) == 0u && nf16(waf.xm) == 0u && nf32(waf.inj) == 0u);
        }
        CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.dws) == 0u && nf32(a.hn) == 0u);

        // rows_exact under DU = 1: the T = 1 launch of row t (fused OFF reference) == row t of the T-token fused launch.
        if (T <= 16u) {
            for (uint32_t t = 0u; t < T; ++t) same(" T=1 row " + std::to_string(t) + " vs" + tg + " DU=1", one_ref[t], a, 1u, t, H);
            for (const bool ybf : {true, false}) {
                const P17Out& full = ybf ? wab : waf;
                for (const uint32_t t : {0u, T - 1u}) {
                    const P17Out w1 = run_wr(t, 1u, ybf);  // fused at T = 1
                    same(" T=1 write_read row " + std::to_string(t) + (ybf ? " bf16" : " f32") + " vs" + tg, w1, full, 1u, t, N);
                }
            }
        }
    }
    if (!any_fused) std::fprintf(stderr, "  NOTE p17w1: the 64-WG fused launch is unsupported on this device (counters expected 0)\n");

    // ---- HipGraph capture + replay determinism: poisoned workspace, a different-T launch and a Class F launch interleaved on the
    //      SAME workspace between replays, barrier word idle after every replay ----
    HipBlasLtContext& bl = gpu.dev->blaslt();
    const uint32_t    TF = 256u;
    const auto        hF = rand_bf16(rg, size_t(TF) * N, 1.5);
    const auto        injF = [&] {
        std::vector<float> v(size_t(TF) * HC);
        for (auto& g : v) g = static_cast<float>(rg.uni() * 2.0);
        return v;
    }();
    for (const uint32_t T : {12u, 16u}) {
        const std::vector<uint16_t> h0(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin(), yb_all.begin() + ptrdiff_t(size_t(T) * H));
        const std::vector<float>    ijs(inj_all.begin(), inj_all.begin() + ptrdiff_t(size_t(T) * HC));
        const uint64_t              wsx_bytes = std::max<uint64_t>(hc_class_f_workspace_bytes(TF),
                                                      hc_write_read_workspace_bytes(16u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        auto dhh = dalloc(size_t(T) * N * 2u), dinj = dalloc(size_t(T) * HC * 4u), dyb = dup(ybs);
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), wsx = dalloc(wsx_bytes);
        auto dhF = dup(hF), dinjF = dup(injF), dxF = dalloc(size_t(TF) * H * 2u);
        const auto reset_in = [&]() {
            upload_bytes(dhh.view(), h0.data(), h0.size() * 2u);
            upload_bytes(dinj.view(), ijs.data(), ijs.size() * 4u);
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(wsx.view(), 0xFF, wsx_bytes));  // poisoned workspace (the barrier word included)
            sync();
        };
        const auto enqueue = [&]() {
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), dyb.view(), Q4DType::BF16, dinj.view(), dx.view(), wsx.view(), T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, hv(0u, T), dxm.view(), wsx.view(), T));
        };
        const auto grab = [&]() {
            P17Out o;
            o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.inj = dl<float>(dinj.view(), size_t(T) * HC);
            P17Out m;
            m.x   = dl<uint16_t>(dxm.view(), size_t(T) * H);
            m.inj = o.inj;  // `same` compares inj: reuse
            return std::make_pair(o, m);
        };
        const std::string tg = " graph T=" + std::to_string(T);

        qwen4_hc_set_du_64wg_p17_override_for_test(0);
        reset_in();
        enqueue();
        sync();
        const auto ref = grab();
        qwen4_hc_set_du_64wg_p17_override_for_test(1);
        reset_in();
        enqueue();
        sync();
        const auto eager = grab();
        same(tg + " eager DU=1 vs DU=0 write_read", eager.first, ref.first, T, 0u, N);
        check_bits(("p17w1 mixer x eager DU=1 vs DU=0" + tg).c_str(), eager.second.x.data(), ref.second.x.data(), size_t(T) * H * 2u);

        std::unique_ptr<HipGraphExec> exec;
        qwen4_hc_reset_du_64wg_p17_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        enqueue();
        CHECK_OK(gpu.st->end_capture(&exec));
        const uint64_t captured = qwen4_hc_du_64wg_p17_launches_for_test();
        uint64_t expected = captured;
        CHECK(captured == 0u || captured == 2u);  // 2 when the fused launch is supported, counted once at capture
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 4; ++rep) {
                reset_in();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                CHECK(qwen4_hc_du_64wg_p17_launches_for_test() == expected);  // replays never count
                const auto        g  = grab();
                const std::string rt = tg + " replay " + std::to_string(rep);
                same(rt + " vs eager", g.first, eager.first, T, 0u, N);
                check_bits(("p17w1 mixer x" + rt).c_str(), g.second.x.data(), eager.second.x.data(), size_t(T) * H * 2u);
                if (captured != 0u) CHECK(bar_word(wsx, T) == 0u);
                // Interleave, on the SAME workspace, a launch with a different T and a Class F launch (they overwrite the done
                // slice / hn / dws regions with data), then replay again.
                if (rep == 0 || rep == 2) {
                    auto dxo = dalloc(size_t(7u) * H * 2u), dinjo = dalloc(size_t(7u) * HC * 4u);
                    CHECK_OK(launch_hc_read(*gpu.st, hw, hv(0u, 7u), dxo.view(), dinjo.view(), wsx.view(), 7u));
                    CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhF.view(), dxF.view(), dinjF.view(), wsx.view(), TF, kQ4RmsEps));
                    sync();
                    expected = qwen4_hc_du_64wg_p17_launches_for_test();
                }
            }
        }
        CHECK(qwen4_hc_du_64wg_p17_launches_for_test() == expected);
    }
    qwen4_hc_set_du_64wg_p17_override_for_test(-1);

    // ======================================================================== Part B: WHT6 primitives
    {
        const uint64_t ne   = 64ull * 2048ull;  // 2048 groups
        const uint64_t G    = ne / 64u;
        const uint64_t wire = k_p2p::p2p_wht6_wire_bytes(ne);
        CHECK(wire == G * 50u);

        // -- Walsh basis: x[n] = c * (-1)^popcount(k & n) -> y = 8 c e_k -> x_hat ~= x (orthonormal rotation), and the code layout --
        {
            const std::array<uint32_t, 6> ks = {0u, 1u, 5u, 33u, 63u, 7u};
            const std::array<float, 6>    cs = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -3.0f};
            const uint64_t                nw = 64u * ks.size();
            std::vector<float>            w(nw), z(nw, 0.0f);
            for (size_t gi = 0; gi < ks.size(); ++gi) {
                for (uint32_t n = 0; n < 64u; ++n) {
                    w[gi * 64u + n] = cs[gi] * ((__builtin_popcount(ks[gi] & n) & 1) ? -1.0f : 1.0f);
                }
            }
            auto dw = dup(w), dz = dup(z), dwb = dalloc(k_p2p::p2p_wht6_wire_bytes(nw)), dzb = dalloc(k_p2p::p2p_wht6_wire_bytes(nw));
            auto dy = dalloc(nw * 4u), dyb = dalloc(nw * 2u);
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, dw.view(), dwb.view(), nw));
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, dz.view(), dzb.view(), nw));
            CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dwb.view(), dzb.view(), dy.view(), nw, false));
            CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dwb.view(), dzb.view(), dyb.view(), nw, true));
            sync();
            const auto y   = dl<float>(dy.view(), nw);
            const auto yb  = dl<uint16_t>(dyb.view(), nw);
            const auto blob = dl<uint8_t>(dwb.view(), k_p2p::p2p_wht6_wire_bytes(nw));
            const auto zb   = dl<uint8_t>(dzb.view(), k_p2p::p2p_wht6_wire_bytes(nw));
            for (size_t gi = 0; gi < ks.size(); ++gi) {
                double worst = 0.0;
                for (uint32_t n = 0; n < 64u; ++n) {
                    worst = std::max(worst, std::fabs(static_cast<double>(y[gi * 64u + n]) - static_cast<double>(w[gi * 64u + n])));
                    CHECK(yb[gi * 64u + n] == f2b(y[gi * 64u + n]));  // BF16 out == RNE(F32 out)
                }
                const std::string tg = " walsh k=" + std::to_string(ks[gi]);
                if (worst > 0.0201 * std::fabs(cs[gi])) std::fprintf(stderr, "  FAIL p17w1%s round trip worst abs err %g\n", tg.c_str(), worst);
                CHECK(worst <= 0.0201 * std::fabs(cs[gi]));
                // scale = fp16(8 |c| / 31) rounded up
                const uint16_t sb = static_cast<uint16_t>(blob[ks.size() * 48u + 2u * gi] | (blob[ks.size() * 48u + 2u * gi + 1u] << 8));
                const float    sc = p17_f16(sb);
                const float    want = 8.0f * std::fabs(cs[gi]) / 31.0f;
                CHECK(sc >= want * 0.9999f && sc <= want * 1.002f);
                // code layout: element k carries the only non-zero code, |q| in {30, 31}, sign of 8 c (+ for c > 0), 4 codes / 3 B
                const uint8_t* gb = &blob[gi * 48u];
                const uint32_t bit = 6u * ks[gi];  // bit offset of code k in the 48 B payload (codes are contiguous 6-bit fields)
                uint32_t       q   = 0u;
                for (uint32_t b = 0; b < 6u; ++b) q |= ((gb[(bit + b) / 8u] >> ((bit + b) % 8u)) & 1u) << b;
                const int32_t qs = static_cast<int32_t>(q << 26) >> 26;
                CHECK(std::abs(qs) == 30 || std::abs(qs) == 31);
                CHECK((qs > 0) == (cs[gi] > 0.0f));
                uint32_t other = 0u;  // every OTHER code bit must be zero
                for (uint32_t i = 0; i < 48u; ++i) {
                    uint32_t v = gb[i];
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const uint32_t pos = i * 8u + b;
                        if (pos >= bit && pos < bit + 6u) continue;
                        other |= (v >> b) & 1u;
                    }
                }
                CHECK(other == 0u);
            }
            for (size_t i = 0; i < zb.size(); ++i) {
                if (i < ks.size() * 48u) CHECK(zb[i] == 0u);  // an all-zero input: all codes 0 (scale 0)
            }
        }

        // -- Gaussian accuracy: per element |err| <= 4 (sc_a + sc_b) (a worst-case bound of 64 half-steps / 8), relative rms <= 3.5 % --
        {
            std::vector<float> a(ne), b(ne);
            for (auto& v : a) v = static_cast<float>(rg.gauss() * 1.5);
            for (auto& v : b) v = static_cast<float>(rg.gauss() * 0.7);
            for (size_t i = 64; i < 128; ++i) a[i] = 0.0f;  // all-zero group in A
            for (size_t i = 0; i < 64; ++i) b[i] = 0.0f;    // all-zero group in B
            a[3 * 64 + 5] = 40.0f;                          // an outlier group
            auto da = dup(a), db = dup(b), dba = dalloc(wire), dbb = dalloc(wire), dba2 = dalloc(wire);
            auto dy = dalloc(ne * 4u), dy2 = dalloc(ne * 4u);
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, da.view(), dba.view(), ne));
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, db.view(), dbb.view(), ne));
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, da.view(), dba2.view(), ne));
            CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dba.view(), dbb.view(), dy.view(), ne, false));
            CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dbb.view(), dba.view(), dy2.view(), ne, false));  // swapped operands
            sync();
            const auto ba  = dl<uint8_t>(dba.view(), wire);
            const auto ba2 = dl<uint8_t>(dba2.view(), wire);
            const auto bb  = dl<uint8_t>(dbb.view(), wire);
            const auto y   = dl<float>(dy.view(), ne);
            const auto y2  = dl<float>(dy2.view(), ne);
            check_bits("p17w1 wht6 pack deterministic", ba.data(), ba2.data(), wire);
            check_bits("p17w1 wht6 unpack_add commutative (fp add)", y.data(), y2.data(), ne * 4u);
            double num = 0.0, den = 0.0;
            size_t viol = 0;
            for (uint64_t g = 0; g < G; ++g) {
                const float sca = p17_f16(static_cast<uint16_t>(ba[G * 48u + 2u * g] | (ba[G * 48u + 2u * g + 1u] << 8)));
                const float scb = p17_f16(static_cast<uint16_t>(bb[G * 48u + 2u * g] | (bb[G * 48u + 2u * g + 1u] << 8)));
                const double bound = 4.0 * (static_cast<double>(sca) + static_cast<double>(scb)) * 1.001 + 1e-6;
                for (uint32_t n = 0; n < 64u; ++n) {
                    const double ref = static_cast<double>(a[g * 64u + n]) + static_cast<double>(b[g * 64u + n]);
                    const double err = static_cast<double>(y[g * 64u + n]) - ref;
                    viol += (std::fabs(err) > bound) ? 1u : 0u;
                    num += err * err;
                    den += ref * ref;
                }
            }
            const double rel = std::sqrt(num / den);
            if (viol != 0u || rel > 0.035) std::fprintf(stderr, "  FAIL p17w1 wht6 accuracy: %zu bound violations, rel rms %g\n", viol, rel);
            CHECK(viol == 0u);
            CHECK(rel <= 0.035);
            for (uint32_t n = 0; n < 64u; ++n) CHECK(y[64u + n] == b[64u + n] || std::fabs(y[64u + n] - b[64u + n]) < 0.5);  // zero group of A
        }

        // -- special groups: zeros -> exactly 0, NaN / Inf -> the whole group NaN, subnormal / -0 finite --
        {
            const uint64_t     ns = 64u * 5u;
            std::vector<float> sp(ns, 0.0f), z(ns, 0.0f);
            sp[64 + 7] = std::numeric_limits<float>::quiet_NaN();
            sp[128 + 9] = std::numeric_limits<float>::infinity();
            sp[192 + 1] = 1e-40f;
            sp[256 + 0] = -0.0f;
            auto dsp = dup(sp), dz = dup(z), dsb = dalloc(k_p2p::p2p_wht6_wire_bytes(ns)), dzb = dalloc(k_p2p::p2p_wht6_wire_bytes(ns));
            auto dy = dalloc(ns * 4u);
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, dsp.view(), dsb.view(), ns));
            CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, dz.view(), dzb.view(), ns));
            CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dsb.view(), dzb.view(), dy.view(), ns, false));
            sync();
            const auto y = dl<float>(dy.view(), ns);
            for (uint32_t n = 0; n < 64u; ++n) {
                CHECK(y[n] == 0.0f);                        // zero group
                CHECK(std::isnan(y[64 + n]));               // NaN group
                CHECK(std::isnan(y[128 + n]));              // Inf group
                CHECK(std::isfinite(y[192 + n]));           // subnormal group
                CHECK(std::isfinite(y[256 + n]) && y[256 + n] == 0.0f);  // -0 group
            }
        }

        // -- argument validation: nothing enqueued --
        {
            auto dsmall = dalloc(256u);
            CHECK(!k_p2p::launch_p2p_wht6_pack(*gpu.st, dsmall.view(), dsmall.view(), 65u).ok());          // ne % 64 != 0
            CHECK(!k_p2p::launch_p2p_wht6_pack(*gpu.st, dsmall.view(), dsmall.view(), 64u).ok());          // in / blob overlap
            CHECK(!k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dsmall.view(), dsmall.view(), dsmall.view(), 64u, false).ok());  // y overlaps
        }
    }

    // ======================================================================== Part C: loopback SDMA side-stream AllReduce + row exchange
    k_p2p::p2p_set_prefill_mode_override_for_test(3);  // the bulk buffers are allocated only while the requested prefill mode >= 2
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(1);
    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(1);
    k_p2p::p2p_set_bulk_opt_override_for_test(0);
    {
        const uint32_t PH = 2048u, PTmax = 1024u;
        for (const int rank : {0, 1}) {
            k_p2p::P2PAllReduceState st;
            CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, rank, uint64_t(PTmax) * PH * 4u, 8u, &st));
            st.spin_limit = 4000000u;
            CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
            CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            const auto err_word = [&]() {
                uint32_t e = 0u;
                CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, st, &e));
                return e;
            };
            const std::string rk = " rank=" + std::to_string(rank);

            CHECK(k_p2p::p2p_wht6_out_supported(*gpu.st, st, 256u, PH));
            CHECK(k_p2p::p2p_wht6_out_supported(*gpu.st, st, PTmax, PH));
            CHECK(!k_p2p::p2p_wht6_out_supported(*gpu.st, st, 255u, PH));
            CHECK(!k_p2p::p2p_wht6_out_supported(*gpu.st, st, 256u, PH + 32u));
            CHECK(!k_p2p::p2p_wht6_out_supported(*gpu.st, st, 16u * PTmax, PH));  // blob > slot
            k_p2p::p2p_set_pf_sdma_wht6_override_for_test(0);
            CHECK(!k_p2p::p2p_wht6_out_supported(*gpu.st, st, 256u, PH));
            k_p2p::p2p_set_pf_sdma_wht6_override_for_test(1);
            {
                auto                          scratch = dalloc(256u);
                std::unique_ptr<HipGraphExec> gexec;
                CHECK_OK(gpu.st->begin_capture());
                const bool cap_ok = k_p2p::p2p_wht6_out_supported(*gpu.st, st, 256u, PH);
                CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
                CHECK_OK(gpu.st->end_capture(&gexec));
                CHECK(!cap_ok);  // never under capture
            }
            CHECK(k_p2p::p2p_rows_exchange_supported(*gpu.st, st, 1024u, 1024u));
            CHECK(!k_p2p::p2p_rows_exchange_supported(*gpu.st, st, 1000u, 1024u));  // % 16
            CHECK(!k_p2p::p2p_rows_exchange_supported(*gpu.st, st, 0u, 1024u));
            CHECK(!k_p2p::p2p_rows_exchange_supported(*gpu.st, st, st.slot_bytes + 16u, 1024u));

            for (const uint32_t T : {256u, 1024u}) {
                const size_t       n = size_t(T) * PH;
                std::vector<float> in_f32(n);
                for (auto& v : in_f32) v = static_cast<float>(rg.gauss() * 1.5);
                in_f32[64] = std::numeric_limits<float>::quiet_NaN();  // a NaN group
                for (size_t i = 128; i < 192; ++i) in_f32[i] = 0.0f;   // an all-zero group
                in_f32[n - 1u] = 1e-40f;
                auto din = dup(in_f32);
                const uint64_t wire = k_p2p::p2p_wht6_wire_bytes(n);

                // Reference: the standalone primitives (own blob + own blob: loopback peer == self).
                auto dblob = dalloc(wire);
                CHECK_OK(k_p2p::launch_p2p_wht6_pack(*gpu.st, din.view(), dblob.view(), n));
                auto dref32 = dalloc(n * 4u), dref16 = dalloc(n * 2u);
                CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dblob.view(), dblob.view(), dref32.view(), n, false));
                CHECK_OK(k_p2p::launch_p2p_wht6_unpack_add(*gpu.st, dblob.view(), dblob.view(), dref16.view(), n, true));
                sync();
                const auto r32 = dl<uint8_t>(dref32.view(), n * 4u);
                const auto r16 = dl<uint8_t>(dref16.view(), n * 2u);

                std::vector<uint8_t> prev_i8;
                for (int rep = 0; rep < 3; ++rep) {
                    for (const bool bf : {false, true}) {
                        const std::string tg = rk + " T=" + std::to_string(T) + (bf ? " bf16" : " f32") + " rep=" + std::to_string(rep);
                        auto dy = dalloc(n * (bf ? 2u : 4u));
                        CHECK_OK(gpu.st->memset_async(dy.view(), 0xFF, n * (bf ? 2u : 4u)));
                        k_p2p::P2PAllReduceBulkOutArgs oa;
                        oa.input      = din.view();
                        oa.y_out      = dy.view();
                        oa.num_tokens = T;
                        oa.hidden     = PH;
                        oa.round_bf16 = bf;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_wht6_out(*gpu.st, st, oa));
                        // interleave the INT8 bulk channel user (same flag words / counters / buffers)
                        auto dyi = dalloc(n * 4u);
                        k_p2p::P2PAllReduceBulkOutArgs ia;
                        ia.input      = din.view();
                        ia.y_out      = dyi.view();
                        ia.num_tokens = T;
                        ia.hidden     = PH;
                        ia.round_bf16 = false;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, ia));
                        sync();
                        CHECK(err_word() == 0u);
                        const auto y = dl<uint8_t>(dy.view(), n * (bf ? 2u : 4u));
                        check_bits(("p17w1 wht6_out vs primitives" + tg).c_str(), y.data(), bf ? r16.data() : r32.data(), y.size());
                        const auto yi = dl<uint8_t>(dyi.view(), n * 4u);
                        if (!prev_i8.empty()) check_bits(("p17w1 bulk_i8_out stable across wht6 calls" + tg).c_str(), yi.data(), prev_i8.data(), yi.size());
                        prev_i8 = yi;
                    }
                }
                // in place over the F32 input (y_out == input exactly)
                {
                    auto dio = dup(in_f32);
                    k_p2p::P2PAllReduceBulkOutArgs oa;
                    oa.input      = dio.view();
                    oa.y_out      = dio.view();
                    oa.num_tokens = T;
                    oa.hidden     = PH;
                    oa.round_bf16 = false;
                    CHECK_OK(k_p2p::launch_p2p_allreduce_wht6_out(*gpu.st, st, oa));
                    sync();
                    CHECK(err_word() == 0u);
                    const auto y = dl<uint8_t>(dio.view(), n * 4u);
                    check_bits((std::string("p17w1 wht6_out in place") + rk + " T=" + std::to_string(T)).c_str(), y.data(), r32.data(), y.size());
                }
                // rejected launches enqueue nothing (the channel stays in sync)
                {
                    k_p2p::P2PAllReduceBulkOutArgs bad_a;
                    bad_a.input      = din.view();
                    bad_a.y_out      = din.view().slice(64u, 4096u);  // partial overlap of input
                    bad_a.num_tokens = T;
                    bad_a.hidden     = PH;
                    CHECK(!k_p2p::launch_p2p_allreduce_wht6_out(*gpu.st, st, bad_a).ok());
                    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(0);
                    k_p2p::P2PAllReduceBulkOutArgs off_a;
                    auto dyo = dalloc(n * 4u);
                    off_a.input      = din.view();
                    off_a.y_out      = dyo.view();
                    off_a.num_tokens = T;
                    off_a.hidden     = PH;
                    CHECK(!k_p2p::launch_p2p_allreduce_wht6_out(*gpu.st, st, off_a).ok());
                    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(1);
                    sync();
                    CHECK(err_word() == 0u);
                }
            }

            // ---- row exchange (loopback: what we send is what we receive) interleaved with a wht6_out call ----
            for (const uint32_t rows : {300u, 256u, 1u}) {
                const uint64_t bytes = uint64_t(rows) * PH * 2u;
                const auto     src   = rand_bf16(rg, size_t(rows) * PH, 1.0);
                auto           dsrc = dup(src), ddst = dalloc(bytes);
                CHECK_OK(gpu.st->memset_async(ddst.view(), 0xFF, bytes));
                k_p2p::P2PRowExchangeArgs ra;
                ra.send       = dsrc.view();
                ra.recv_dst   = ddst.view();
                ra.send_bytes = bytes;
                ra.recv_bytes = bytes;
                CHECK_OK(k_p2p::launch_p2p_exchange_rows_bf16(*gpu.st, st, ra));
                {
                    const size_t       n2 = size_t(256u) * PH;
                    std::vector<float> in2(n2, 0.25f);
                    auto               din2 = dup(in2), dy2 = dalloc(n2 * 4u);
                    k_p2p::P2PAllReduceBulkOutArgs oa;
                    oa.input      = din2.view();
                    oa.y_out      = dy2.view();
                    oa.num_tokens = 256u;
                    oa.hidden     = PH;
                    oa.round_bf16 = false;
                    CHECK_OK(k_p2p::launch_p2p_allreduce_wht6_out(*gpu.st, st, oa));
                }
                CHECK_OK(k_p2p::launch_p2p_exchange_rows_bf16(*gpu.st, st, ra));  // second exchange after the wht6 call
                sync();
                CHECK(err_word() == 0u);
                const auto got = dl<uint16_t>(ddst.view(), size_t(rows) * PH);
                check_bits(("p17w1 exchange_rows loopback" + rk + " rows=" + std::to_string(rows)).c_str(), got.data(), src.data(), bytes);
            }
        }
    }
    k_p2p::p2p_set_prefill_mode_override_for_test(-1);
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(-1);
    k_p2p::p2p_set_pf_sdma_wht6_override_for_test(-1);
    k_p2p::p2p_set_bulk_opt_override_for_test(-1);

    // ======================================================================== Part D: SP prefill HC row slices (M / 2) == full-M launches
    qwen4_hc_set_prefill_i8_w16_override_for_test(1);
    qwen4_set_pf_hc_sp_p17_override_for_test(1);
    for (const uint32_t M : {1024u, 3072u}) {
        const auto               h0   = rand_bf16(rg, size_t(M) * N, 1.5);
        const auto               yb   = rand_bf16(rg, size_t(M) * H, 0.5);
        std::vector<float>       yf(size_t(M) * H), inj0(size_t(M) * HC);
        for (auto& v : yf) v = static_cast<float>(rg.gauss() * 0.5);
        for (auto& g : inj0) g = static_cast<float>(rg.uni() * 2.0);
        const uint64_t wsb_full = hc_class_f_workspace_bytes(M);

        // full-M references
        auto dh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(M) * H * 2u), dxm = dalloc(size_t(M) * H * 2u), ws = dalloc(wsb_full);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), M, kQ4RmsEps));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), M, kQ4RmsEps));
        auto dh_w = dup(h0), dinj_w = dup(inj0), dyb = dup(yb), dyf = dup(yf), dx_w = dalloc(size_t(M) * H * 2u);
        auto dh_wf = dup(h0), dinj_wf = dup(inj0), dx_wf = dalloc(size_t(M) * H * 2u);
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh_w.view(), dyb.view(), Q4DType::BF16, dinj_w.view(), dx_w.view(), ws.view(), M, kQ4RmsEps));
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dh_wf.view(), dyf.view(), Q4DType::F32, dinj_wf.view(), dx_wf.view(), ws.view(), M, kQ4RmsEps));
        sync();
        const auto x_full   = dl<uint16_t>(dx.view(), size_t(M) * H);
        const auto xm_full  = dl<uint16_t>(dxm.view(), size_t(M) * H);
        const auto inj_full = dl<float>(dinj.view(), size_t(M) * HC);
        const auto hw_full  = dl<uint16_t>(dh_w.view(), size_t(M) * N);
        const auto iw_full  = dl<float>(dinj_w.view(), size_t(M) * HC);
        const auto xw_full  = dl<uint16_t>(dx_w.view(), size_t(M) * H);
        const auto hwf_full = dl<uint16_t>(dh_wf.view(), size_t(M) * N);
        const auto iwf_full = dl<float>(dinj_wf.view(), size_t(M) * HC);
        const auto xwf_full = dl<uint16_t>(dx_wf.view(), size_t(M) * H);
        CHECK(nf16(x_full) == 0u && nf16(xw_full) == 0u && nf32(inj_full) == 0u);

        for (const uint32_t rank : {0u, 1u}) {
            uint32_t off = 0u, cnt = 0u;
            CHECK(q4_hc_sp_split(M, rank, &off, &cnt));
            CHECK(hc_sp_rows_supported_p17(hw, M, off, cnt));
            const std::string tg = " M=" + std::to_string(M) + " rank=" + std::to_string(rank);
            auto              ws_sp = dalloc(hc_class_f_workspace_bytes(cnt));
            const auto        rows_equal = [&](const char* what, const std::vector<uint8_t>& got, const void* full, size_t row_bytes) {
                const auto* f = static_cast<const uint8_t*>(full);
                CHECK(std::memcmp(got.data() + size_t(off) * row_bytes, f + size_t(off) * row_bytes, size_t(cnt) * row_bytes) == 0);
                size_t untouched = 0;  // everything outside the slice keeps its 0xFF poison
                for (size_t i = 0; i < got.size(); ++i) {
                    const bool inside = i >= size_t(off) * row_bytes && i < size_t(off + cnt) * row_bytes;
                    untouched += (!inside && got[i] != 0xFFu) ? 1u : 0u;
                }
                if (untouched != 0u) std::fprintf(stderr, "  FAIL p17w1 sp rows %s%s: %zu bytes outside the slice were written\n", what, tg.c_str(), untouched);
                CHECK(untouched == 0u);
            };

            // read (inj) + mixer
            auto dx_sp = dalloc(size_t(M) * H * 2u), dxm_sp = dalloc(size_t(M) * H * 2u), dinj_sp = dalloc(size_t(M) * HC * 4u);
            CHECK_OK(gpu.st->memset_async(dx_sp.view(), 0xFF, size_t(M) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dxm_sp.view(), 0xFF, size_t(M) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dinj_sp.view(), 0xFF, size_t(M) * HC * 4u));
            const DeviceView inj_v = dinj_sp.view();
            CHECK_OK(launch_hc_read_f_rows_p17(*gpu.st, bl, hw, dh.view(), dx_sp.view(), &inj_v, ws_sp.view(), M, off, cnt));
            CHECK_OK(launch_hc_read_f_rows_p17(*gpu.st, bl, hw, dh.view(), dxm_sp.view(), nullptr, ws_sp.view(), M, off, cnt));
            sync();
            rows_equal("read x", dl<uint8_t>(dx_sp.view(), size_t(M) * H * 2u), x_full.data(), H * 2u);
            rows_equal("read inj", dl<uint8_t>(dinj_sp.view(), size_t(M) * HC * 4u), inj_full.data(), HC * 4u);
            rows_equal("mixer x", dl<uint8_t>(dxm_sp.view(), size_t(M) * H * 2u), xm_full.data(), H * 2u);

            // write + read, BF16 and F32 y (in place on a fresh copy of h / inj; the rows outside the slice keep their input)
            for (const bool ybf : {true, false}) {
                auto dhs = dup(h0), dis = dup(inj0), dxs = dalloc(size_t(M) * H * 2u);
                CHECK_OK(gpu.st->memset_async(dxs.view(), 0xFF, size_t(M) * H * 2u));
                CHECK_OK(launch_hc_write_read_f_rows_p17(*gpu.st, bl, hw, dhs.view(), ybf ? dyb.view() : dyf.view(),
                                                         ybf ? Q4DType::BF16 : Q4DType::F32, dis.view(), dxs.view(), ws_sp.view(), M,
                                                         off, cnt));
                sync();
                const std::string wt = tg + (ybf ? " y=BF16" : " y=F32");
                const auto        hs = dl<uint16_t>(dhs.view(), size_t(M) * N);
                const auto        is = dl<float>(dis.view(), size_t(M) * HC);
                const auto        xs = dl<uint16_t>(dxs.view(), size_t(M) * H);
                check_bits(("p17w1 sp write_read h rows" + wt).c_str(), &hs[size_t(off) * N], &(ybf ? hw_full : hwf_full)[size_t(off) * N], size_t(cnt) * N * 2u);
                check_bits(("p17w1 sp write_read inj rows" + wt).c_str(), &is[size_t(off) * HC], &(ybf ? iw_full : iwf_full)[size_t(off) * HC], size_t(cnt) * HC * 4u);
                check_bits(("p17w1 sp write_read x rows" + wt).c_str(), &xs[size_t(off) * H], &(ybf ? xw_full : xwf_full)[size_t(off) * H], size_t(cnt) * H * 2u);
                // untouched rows: h / inj of the OTHER slice are still the inputs
                size_t changed = 0;
                for (size_t i = 0; i < size_t(M) * N; ++i) {
                    if (i >= size_t(off) * N && i < size_t(off + cnt) * N) continue;
                    changed += (hs[i] != h0[i]) ? 1u : 0u;
                }
                CHECK(changed == 0u);
            }
        }
        // unsupported slices are rejected without enqueuing
        CHECK(!hc_sp_rows_supported_p17(hw, M, 32u, 512u));    // row_off % 64
        CHECK(!hc_sp_rows_supported_p17(hw, M, 0u, 128u));     // row_cnt < kQ4HcSpMinRows
        CHECK(!hc_sp_rows_supported_p17(hw, M, 512u, M));      // beyond M
        qwen4_set_pf_hc_sp_p17_override_for_test(0);
        CHECK(!hc_sp_rows_supported_p17(hw, M, 0u, 512u));
        qwen4_set_pf_hc_sp_p17_override_for_test(1);
    }
    qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
    qwen4_set_pf_hc_sp_p17_override_for_test(-1);
}
