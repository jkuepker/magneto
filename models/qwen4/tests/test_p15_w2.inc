// models/qwen4/tests/test_p15_w2.inc — [P15-W2] exact-order high-CU router + fast top-k, mHC MT8 (fused norm + down for
// T = 2..16, 4-token down batches, 4 KiB up + mix stage), GDN fused conv + qk-norm + recurrent step for T <= 16.
//
// NOT a standalone TU: `#include "test_p15_w2.inc"` from test_qwen4_kernels_gpu.cpp INSIDE its anonymous namespace,
// AFTER the harness helpers it uses (`gpu`, `dalloc`, `dup`, `dl`, `upload_bytes`, `sync`, `CHECK`, `CHECK_OK`,
// `check_bits`, `Rng`, `rand_bf16`, `uni_bf16`, `make_batch`, `kernels::launch_dense_gemv_bf16`) and the
// `hc_set_{int8_direct,t1_vec16,x_mtile,fuse_write_norm,norm_x}_override_for_test` prototypes at the top of that file
// (next to `#include "test_p14_w2.inc"`); then call `test_p15_w2_mhc_router_gdn();` from `main` (the include and the
// call go in together: an included-but-uncalled function trips -Werror). Zero HIP headers.
//
// Asserts:
//   A. launch_q4_router_bf16_exact_fast: logits 0-bit-diff vs dense_gemv_bf16_p12_kernel (launch_dense_gemv_bf16, F32
//      out) for n in {256, 4, 36}, incl. +0 / -0 activation rows against all-negative / all-positive weight rows (the
//      dense chain turns the -0 products into +0) and a row with a +inf activation; M = 1..16 prefixes and rows alone
//      bit-identical (rows_exact); router_exact_fast + topk_fast ids AND weights == dense GEMV + launch_moe_topk_softmax;
//      HipGraph replay with new device-side x == eager; argument validation; MAGNETO_Q4_ROUTER_EXACT_FAST /
//      MAGNETO_Q4_TOPK_FAST knobs (default on) + overrides.
//   B. mHC MAGNETO_Q4_HC_MT8: launch_hc_read / launch_hc_mixer (x, xm, inj, d, hn) bit-identical MT8 = 1 vs 0 for
//      T = 1..16 and 33 (two 16-token groups: unfused mt8 down + 4 KiB up); T = 1 rows == T = 8 rows and T = 16 rows
//      (rows_exact, [hc_t1_6j] style); launch_hc_norm_down_x_i8_mt (with / without inj) hn == launch_hc_norm_w32_x, d /
//      inj == the unfused MT8 = 0 sequence, T = 1, 2, 8, 16; fused write + read (T = 4, 8) h / inj / x MT8 = 1 == 0;
//      hc_norm_down_mt_supported bounds; knob + override. B1..B4 run with MAGNETO_Q4_HC_MT_OPT pinned to 0.
//      B5 [P15-W2b] MAGNETO_Q4_HC_MT_OPT = 1 vs 0 (T = 1, 2, 3, 4, 8, 9, 16; MT8 = 1 and 0): launch_hc_read / launch_hc_mixer
//      (x, xm, inj, d, hn), launch_hc_norm_w32_x + launch_hc_read_from_hn (x, inj, d; == hc_read), launch_hc_write_read
//      with BF16 and F32 y (h, x, inj) all bit-identical; T = 1 rows == rows of T = 9 / 16 under MT_OPT = 1; knob +
//      override (reset to -1).
//   D. [P16-W2] launch_q4_router_topk_bf16_exact (fused exact router + top-k, ONE launch): logits / ids / weights 0-bit-diff vs
//      launch_q4_router_bf16_exact_fast + launch_q4_topk_softmax_fast (and ids / weights vs launch_moe_topk_softmax) at
//      T = 1, 3, 4, 8, 16 x topk {8 norm, 8 raw, 4 norm}, exact ties + a +inf activation row, poisoned outputs, back-to-back
//      launches with changing T (ticket reset), HipGraph replay, argument validation, MAGNETO_Q4_ROUTER_TOPK_FUSED knob.
//   E. [P16-W2] mHC: MAGNETO_Q4_HC_PREFILL_1PASS (single-pass down + BM64 direct-BF16 up) at T = 64, 131, 256, 1024 vs the legacy
//      f16 pair and FP64 ([6j-3] methodology), r_inv, determinism, vacuity; decode (T <= 16) hc_collapse regression guard
//      (determinism + rows_exact + FP64 sanity; no fused-decode kernel was added); knob + override.
//   F. [P16-W6] mHC decode / prefill: MAGNETO_Q4_HC_MT_WIDE (wide down + single-sweep up at T = 5..16) 0-bit-diff vs 0 and rows_exact;
//      MAGNETO_Q4_HC_WMMA_EXACT = 1 (HILO 1 / 0) rows_exact T = 1 == T = 16 with the 4-wave up + mix; E3: MAGNETO_Q4_HC_UP_BM64
//      (bm64 vs bm32 up behind the legacy f16 down) vs FP64 / bm32; knobs + overrides (every override restored to -1).
//   G. [P16-W7] mHC: MAGNETO_Q4_HC_PREFILL_W7 (bm32 down + up) at T = 65, 257, 1024, 4096 vs the Wave 6 pair and FP64 + determinism + HipGraph
//      replay; MAGNETO_Q4_HC_MT_WMMA (exact (hi, lo) BF16 WMMA decode, M = 5..16): M = 1..4 untouched, M = 5, 8, 12, 16 vs SIMT / FP64,
//      read_from_hn / write_read equivalences, rows_exact across M = 5, 8, 16, M = 17 fallback, HipGraph replay; knobs + overrides.
//      (p15w2_mhc / p16w2_hc E1 / E3 / p16w6_mhc F1 pin MT_WMMA = 0 / W7 = 0 where they assert SIMT / Wave 6 behavior.)
//   H. [P16-W8] mHC: MAGNETO_Q4_HC_PREFILL_W8 (late w_inj / h / norm_w loads in the W7 bm32 down + up) 0-bit-diff vs W8 = 0 at T = 64, 128,
//      129, 256, 512 + FP64; T < 64 / decode unaffected; knob + override (p16w8_mhc).
//   C. launch_gdn_fused_mt_step: conv records, recurrent records and o bit-identical vs launch_gdn_conv_qk_beta_g +
//      launch_gdn_recurrent_step for single sequences T = 1..16 and multi-sequence batches, zero-history and in-place
//      (seq_state_in == tok_state_out) records, ratio 2 (nv = 16 / 32) and 1; ratio 4 (unsupported) and knob-off take
//      the separate-launch fallback (also bit-identical); HipGraph replay with fresh inputs == eager; knob + override.

// ------------------------------------------------------------------------------------------------ A. router + top-k
void p15w2_router() {
    std::printf("[p15-w2] exact-order high-CU router (0-bit-diff vs dense_gemv_bf16_p12) + fast top-k\n");
    Rng            rg(0x15A2ULL);
    const uint32_t K = 2048u, Mmax = 16u;

    const auto run_dense = [&](const DeviceBuffer& dw, const DeviceView& xin, uint32_t m, uint32_t E) {
        auto                     dy = dalloc(size_t(m) * E * 4u);
        kernels::DenseGemvParams gp{};
        gp.num_rows = m;
        gp.out_rows = E;
        gp.in_cols  = K;
        gp.flags    = 2u | 4u;  // fresh allocations are 16-B aligned
        kernels::launch_dense_gemv_bf16(gpu.st->native_handle(), dw.view().dev_ptr, xin.dev_ptr, nullptr,
                                        dy.view().dev_ptr, true, gp);
        sync();
        return dl<float>(dy.view(), size_t(m) * E);
    };
    const auto run_exact = [&](const DeviceBuffer& dw, const DeviceView& xin, uint32_t m, uint32_t E) {
        auto dy = dalloc(size_t(m) * E * 4u);
        CHECK_OK(launch_q4_router_bf16_exact_fast(*gpu.st, xin, dw.view(), dy.view(), m, E, K));
        sync();
        return dl<float>(dy.view(), size_t(m) * E);
    };

    for (const uint32_t E : {256u, 4u, 36u}) {
        auto wv = rand_bf16(rg, size_t(E) * K, 0.02);
        // Rows [0, half): every weight negative; rows [half, 2 half): every weight positive (signed-zero products).
        const uint32_t half = std::min(4u, E / 2u);
        for (uint32_t e = 0; e < 2u * half; ++e) {
            for (uint32_t k = 0; k < K; ++k) {
                uint16_t& u = wv[size_t(e) * K + k];
                if ((u & 0x7FFFu) == 0u) u = 0x3F80u;  // no zero weights in these rows
                u = (e < half) ? uint16_t(u | 0x8000u) : uint16_t(u & 0x7FFFu);
            }
        }
        auto xv = rand_bf16(rg, size_t(Mmax) * K, 1.0);
        for (uint32_t k = 0; k < K; ++k) {
            xv[k]     = 0x0000u;  // row 0: +0 (x negative weights -> -0 products)
            xv[K + k] = 0x8000u;  // row 1: -0 (x positive weights -> -0 products)
        }
        xv[size_t(2) * K + 777u] = 0x7F80u;  // row 2: one +inf activation
        auto              dw = dup(wv), dx = dup(xv);
        const std::string et = " n=" + std::to_string(E);

        const auto y16 = run_exact(dw, dx.view(), Mmax, E);
        const auto yr  = run_dense(dw, dx.view(), Mmax, E);
        check_bits(("p15 router_exact M=16 vs dense_gemv_bf16_p12" + et).c_str(), y16.data(), yr.data(),
                   y16.size() * 4u);
        // The dense chain starts from 0.0f: the all -0 products of rows 0 / 1 must come out as +0.
        for (uint32_t t = 0; t < 2u; ++t) {
            for (uint32_t e = 0; e < 2u * half; ++e) {
                uint32_t u;
                std::memcpy(&u, &y16[size_t(t) * E + e], 4);
                CHECK(u == 0u);
            }
        }
        // The dense GEMV itself at other M (its own rows_exact) and the exact router at every M == the M = 16 run.
        for (uint32_t m = 1; m <= Mmax; ++m) {
            const auto ym = run_exact(dw, dx.view(0, uint64_t(m) * K * 2u), m, E);
            check_bits(("p15 router_exact" + et + " M=" + std::to_string(m) + " vs M=16 prefix").c_str(), ym.data(),
                       y16.data(), size_t(m) * E * 4u);
        }
        for (const uint32_t m : {1u, 4u, 8u}) {
            const auto ydm = run_dense(dw, dx.view(0, uint64_t(m) * K * 2u), m, E);
            check_bits(("p15 router_exact" + et + " M=16 prefix vs dense M=" + std::to_string(m)).c_str(), y16.data(),
                       ydm.data(), size_t(m) * E * 4u);
        }
        for (const uint32_t row : {0u, 2u, 7u, 15u}) {
            const auto y1 = run_exact(dw, dx.view(uint64_t(row) * K * 2u, uint64_t(K) * 2u), 1u, E);
            check_bits(("p15 router_exact" + et + " row " + std::to_string(row) + " alone vs M=16").c_str(), y1.data(),
                       &y16[size_t(row) * E], size_t(E) * 4u);
        }

        // router_exact_fast + topk_fast == dense GEMV + launch_moe_topk_softmax (ids AND weights).
        if (E == 256u) {
            auto dle = dup(y16), dlr = dup(yr);
            for (const uint32_t TK : {1u, 8u}) {
                for (const bool norm : {true, false}) {
                    auto ids_r = dalloc(size_t(Mmax) * TK * 4u), w_r = dalloc(size_t(Mmax) * TK * 4u);
                    auto ids_f = dalloc(size_t(Mmax) * TK * 4u), w_f = dalloc(size_t(Mmax) * TK * 4u);
                    CHECK_OK(launch_moe_topk_softmax(*gpu.st, dlr.view(), ids_r.view(), w_r.view(), Mmax, E, TK, norm));
                    CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, dle.view(), ids_f.view(), w_f.view(), Mmax, E, TK,
                                                         norm));
                    sync();
                    const std::string tg = " topk=" + std::to_string(TK) + (norm ? " norm" : " raw");
                    const auto ir = dl<int32_t>(ids_r.view(), size_t(Mmax) * TK);
                    const auto iff = dl<int32_t>(ids_f.view(), size_t(Mmax) * TK);
                    const auto wr = dl<float>(w_r.view(), size_t(Mmax) * TK);
                    const auto wf = dl<float>(w_f.view(), size_t(Mmax) * TK);
                    check_bits(("p15 router_exact+topk_fast ids vs dense+topk" + tg).c_str(), iff.data(), ir.data(),
                               ir.size() * 4u);
                    check_bits(("p15 router_exact+topk_fast weights vs dense+topk" + tg).c_str(), wf.data(), wr.data(),
                               wr.size() * 4u);
                }
            }

            // HipGraph: capture router (M = 4) + top-k once, replay with new device-side x == eager.
            auto                          gx = dup(rand_bf16(rg, size_t(4) * K, 1.0));
            auto                          gy = dalloc(size_t(4) * E * 4u), gi = dalloc(4u * 8u * 4u);
            auto                          gwt = dalloc(4u * 8u * 4u);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_q4_router_bf16_exact_fast(*gpu.st, gx.view(), dw.view(), gy.view(), 4u, E, K));
            CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, gy.view(), gi.view(), gwt.view(), 4u, E, 8u, true));
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    const auto nx = rand_bf16(rg, size_t(4) * K, 1.0);
                    upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto yg = dl<float>(gy.view(), size_t(4) * E);
                    const auto ig = dl<int32_t>(gi.view(), 32u);
                    const auto wg = dl<float>(gwt.view(), 32u);
                    auto       ex = dup(nx);
                    const auto ye = run_dense(dw, ex.view(), 4u, E);
                    auto       dye = dup(ye), ie = dalloc(32u * 4u), we = dalloc(32u * 4u);
                    CHECK_OK(launch_moe_topk_softmax(*gpu.st, dye.view(), ie.view(), we.view(), 4u, E, 8u, true));
                    sync();
                    const auto        ier = dl<int32_t>(ie.view(), 32u);
                    const auto        wer = dl<float>(we.view(), 32u);
                    const std::string rt  = " replay " + std::to_string(rep);
                    check_bits(("p15 router_exact graph logits vs eager dense" + rt).c_str(), yg.data(), ye.data(),
                               ye.size() * 4u);
                    check_bits(("p15 topk_fast graph ids vs eager" + rt).c_str(), ig.data(), ier.data(), 32u * 4u);
                    check_bits(("p15 topk_fast graph weights vs eager" + rt).c_str(), wg.data(), wer.data(), 32u * 4u);
                }
            }
        }
    }

    // Argument validation (no launch happens).
    {
        const uint32_t E  = 256u;
        auto           dw = dalloc(size_t(E) * K * 2u), dx = dalloc(size_t(Mmax) * K * 2u);
        auto           dy = dalloc(size_t(Mmax) * E * 4u);
        CHECK(!launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 0u, E, K).ok());
        CHECK(!launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 17u, E, K).ok());
        CHECK(!launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 4u, 6u, K).ok());
        CHECK(!launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 4u, E, 1024u).ok());
        CHECK(!launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), dy.view(0, 16u), 4u, E, K).ok());
        CHECK(!launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(2u, uint64_t(4u) * K * 2u), dw.view(), dy.view(), 4u, E,
                                                K)
                   .ok());
        sync();
    }

    // Knobs (default on) + overrides.
    q4_router_set_exact_fast_override_for_test(0);
    CHECK(!q4_router_exact_fast_enabled());
    q4_router_set_exact_fast_override_for_test(1);
    CHECK(q4_router_exact_fast_enabled());
    q4_router_set_exact_fast_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_ROUTER_EXACT_FAST") == nullptr) CHECK(q4_router_exact_fast_enabled());
    q4_topk_set_fast_override_for_test(0);
    CHECK(!q4_topk_fast_enabled());
    q4_topk_set_fast_override_for_test(1);
    CHECK(q4_topk_fast_enabled());
    q4_topk_set_fast_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_TOPK_FAST") == nullptr) CHECK(q4_topk_fast_enabled());
}

// ------------------------------------------------------------------------------------------------ B. mHC MT8
struct P15W2HcOut {
    std::vector<uint16_t> x, xm;
    std::vector<float>    inj, dws, hn;
};

void p15w2_mhc() {
    std::printf("[p15-w2] mHC MT8: fused norm + down (T=2..16), 4-token down batches, 4 KiB up stage == pre-P15\n");
    Rng          rg(0x15C3ULL);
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
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};

    // Pin every knob the dispatch depends on to the shipped default (mode-0 SIMT vec16 mtile, shadow path).
    // B1..B4 cover the stage-1 MT8 kernels, so they run with MAGNETO_Q4_HC_MT_OPT pinned to 0; B5 flips it.
    hc_set_wmma_exact_override_for_test(0);
    hc_set_mt_wmma_override_for_test(0);  // [P16-W7] these asserts are SIMT bit-identity (T = 5..16 would otherwise take MT_WMMA)
    hc_set_int8_direct_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_mt_opt_override_for_test(0);

    const uint32_t Tmax = 33u;
    const auto     hall = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dh   = dup(hall);
    const auto     hv   = [&](uint32_t t0, uint32_t T) { return dh.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };

    const auto run_read = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut o;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto same = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p15 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p15 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p15 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p15 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
        check_bits(("p15 hc hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };

    // ---- B1: MT8 = 1 (fused norm + down at T = 2..16, mt8 down / 4 KiB up at T >= 2) == MT8 = 0, every T ----
    for (uint32_t T = 1u; T <= Tmax; ++T) {
        if (T > 16u && T != Tmax) continue;
        hc_set_mt8_override_for_test(1);
        const P15W2HcOut a = run_read(hv(0u, T), T);
        hc_set_mt8_override_for_test(0);
        const P15W2HcOut b = run_read(hv(0u, T), T);
        same(" T=" + std::to_string(T) + " MT8=1 vs MT8=0", a, b, T, 0u);
    }

    // ---- B2: rows_exact under MT8 = 1: T = 1 rows (fused T == 1 kernels) == rows of T = 8 / 16 (fused mt kernels) ----
    hc_set_mt8_override_for_test(1);
    {
        const P15W2HcOut o8  = run_read(hv(0u, 8u), 8u);
        const P15W2HcOut o16 = run_read(hv(0u, 16u), 16u);
        same(" T=8 vs T=16 prefix", o8, o16, 8u, 0u);
        for (uint32_t t = 0u; t < 16u; ++t) {
            const P15W2HcOut o1 = run_read(hv(t, 1u), 1u);
            if (t < 8u) same(" T=1 row " + std::to_string(t) + " vs T=8", o1, o8, 1u, t);
            if (t == 0u || t == 9u || t == 15u) same(" T=1 row " + std::to_string(t) + " vs T=16", o1, o16, 1u, t);
        }
        // A 16-token window starting mid-stream (different block rows / token slots) == the T = 33 rows.
        const P15W2HcOut o33 = run_read(hv(0u, Tmax), Tmax);
        const P15W2HcOut o5  = run_read(hv(17u, 5u), 5u);
        same(" T=5 @17 vs T=33 rows", o5, o33, 5u, 17u);
    }

    // ---- B3: the exposed fused launcher vs the unfused norm and the unfused (MT8 = 0) down ----
    for (const uint32_t T : {1u, 2u, 8u, 16u}) {
        const std::string tg = " T=" + std::to_string(T);
        CHECK(hc_norm_down_mt_supported(hw, hv(0u, T), T));
        hc_set_mt8_override_for_test(0);
        const P15W2HcOut ref = run_read(hv(0u, T), T);
        const uint64_t   wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        const uint64_t   hnb = q4_align256(uint64_t(T) * N * 4u);
        auto             wsf = dalloc(wsb), wsm = dalloc(wsb), wsn = dalloc(wsb), dinj = dalloc(size_t(T) * HC * 4u);
        CHECK_OK(launch_hc_norm_down_x_i8_mt(*gpu.st, hw, hv(0u, T), dinj.view(), wsf.view(), T));
        CHECK_OK(launch_hc_norm_down_x_i8_mt(*gpu.st, hw, hv(0u, T), DeviceView{}, wsm.view(), T));  // mixer rows only
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hv(0u, T), wsn.view(), T));
        sync();
        const auto hn_f  = dl<float>(wsf.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        const auto hn_m  = dl<float>(wsm.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        const auto hn_n  = dl<float>(wsn.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        const auto d_f   = dl<float>(wsf.view(hnb, uint64_t(T) * LR * 4u), size_t(T) * LR);
        const auto d_m   = dl<float>(wsm.view(hnb, uint64_t(T) * LR * 4u), size_t(T) * LR);
        const auto inj_f = dl<float>(dinj.view(), size_t(T) * HC);
        check_bits(("p15 hc_norm_down_mt hn vs launch_hc_norm_w32_x" + tg).c_str(), hn_f.data(), hn_n.data(),
                   hn_n.size() * 4u);
        check_bits(("p15 hc_norm_down_mt (no inj) hn vs launch_hc_norm_w32_x" + tg).c_str(), hn_m.data(), hn_n.data(),
                   hn_n.size() * 4u);
        check_bits(("p15 hc_norm_down_mt d vs unfused" + tg).c_str(), d_f.data(), ref.dws.data(), d_f.size() * 4u);
        check_bits(("p15 hc_norm_down_mt (no inj) d vs unfused" + tg).c_str(), d_m.data(), ref.dws.data(),
                   d_m.size() * 4u);
        check_bits(("p15 hc_norm_down_mt inj vs unfused" + tg).c_str(), inj_f.data(), ref.inj.data(), inj_f.size() * 4u);
    }
    CHECK(!hc_norm_down_mt_supported(hw, hv(0u, 16u), 0u));
    CHECK(!hc_norm_down_mt_supported(hw, hv(0u, 17u), 17u));
    CHECK(!hc_norm_down_mt_supported(hw, dh.view(2u, uint64_t(4u) * N * 2u), 4u));  // h not 16 B aligned
    {
        auto ws = dalloc(hc_workspace_bytes(4u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK(!launch_hc_norm_down_x_i8_mt(*gpu.st, hw, hv(0u, 17u), DeviceView{}, ws.view(), 17u).ok());
        CHECK(!launch_hc_norm_down_x_i8_mt(*gpu.st, hw, hv(0u, 8u), DeviceView{}, ws.view(), 8u).ok());  // ws too small
        sync();
    }

    // ---- B4: fused write + read ([12-7] mode 1: write_norm -> mt8 down -> 4 KiB up) MT8 = 1 == MT8 = 0 ----
    for (const uint32_t T : {2u, 4u, 8u, 16u}) {
        const auto y    = rand_bf16(rg, size_t(T) * H, 0.5);
        std::vector<float> inj0(size_t(T) * HC);
        for (auto& g : inj0) g = static_cast<float>(rg.uni() * 2.0);
        auto dy = dup(y);
        std::vector<uint16_t> hres[2], xres[2];
        std::vector<float>    ires[2];
        for (const int mt8 : {1, 0}) {
            hc_set_mt8_override_for_test(mt8);
            std::vector<uint16_t> h0(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
            auto dhh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u);
            auto ws  = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), dy.view(), Q4DType::BF16, dinj.view(), dx.view(),
                                          ws.view(), T));
            sync();
            hres[mt8] = dl<uint16_t>(dhh.view(), size_t(T) * N);
            xres[mt8] = dl<uint16_t>(dx.view(), size_t(T) * H);
            ires[mt8] = dl<float>(dinj.view(), size_t(T) * HC);
        }
        const std::string tg = " T=" + std::to_string(T) + " MT8=1 vs MT8=0";
        check_bits(("p15 hc_write_read h" + tg).c_str(), hres[1].data(), hres[0].data(), hres[0].size() * 2u);
        check_bits(("p15 hc_write_read x" + tg).c_str(), xres[1].data(), xres[0].data(), xres[0].size() * 2u);
        check_bits(("p15 hc_write_read inj" + tg).c_str(), ires[1].data(), ires[0].data(), ires[0].size() * 4u);
    }

    // ---- B5 [P15-W2b]: MAGNETO_Q4_HC_MT_OPT = 1 (k_hc_down_x_i8_opt_vec16, k_hc_up_mix_x_i8_rd4_vec16, early-norm_w
    // k_hc_write_norm_x) == MT_OPT = 0 (stage-1), T = 1, 2, 3, 4, 8, 9, 16, under MT8 = 1 (plain read: fused norm + down,
    // opt up) and MT8 = 0 (plain read: norm + opt down + opt up), over launch_hc_read / launch_hc_mixer (x, xm, inj, d,
    // hn), launch_hc_norm_w32_x + launch_hc_read_from_hn (x, inj, d) and launch_hc_write_read with BF16 and F32 y (h, x,
    // inj). T = 9 has a 1-token remainder tile in both opt kernels. ----
    const auto run_rfh = [&](uint32_t T) {
        P15W2HcOut     o;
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
    const auto run_wr = [&](uint32_t T, bool y_bf16, const DeviceBuffer& dyb, const DeviceBuffer& dyf,
                            const std::vector<float>& inj0) {
        P15W2HcOut            o;
        std::vector<uint16_t> h0(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
        auto                  dhh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const DeviceView yv = y_bf16 ? dyb.view() : dyf.view();
        const Q4DType    yt = y_bf16 ? Q4DType::BF16 : Q4DType::F32;
        CHECK(hc_write_read_supported(hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        sync();
        o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);  // post-write residual h
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    hc_set_fuse_write_norm_override_for_test(1);  // the [12-7] split: write_norm_x -> down -> up + mix
    for (const int mt8 : {1, 0}) {
        hc_set_mt8_override_for_test(mt8);
        for (const uint32_t T : {1u, 2u, 3u, 4u, 8u, 9u, 16u}) {  // T = 3: odd tail (< one 4-token tile) in up + mix
            const std::string tg = " T=" + std::to_string(T) + " MT8=" + std::to_string(mt8) + " MT_OPT=1 vs 0";
            hc_set_mt_opt_override_for_test(1);
            const P15W2HcOut a  = run_read(hv(0u, T), T);
            const P15W2HcOut fa = run_rfh(T);
            hc_set_mt_opt_override_for_test(0);
            const P15W2HcOut b  = run_read(hv(0u, T), T);
            const P15W2HcOut fb = run_rfh(T);
            same(tg, a, b, T, 0u);
            check_bits(("p15b hc read_from_hn x" + tg).c_str(), fa.x.data(), fb.x.data(), fb.x.size() * 2u);
            check_bits(("p15b hc read_from_hn inj" + tg).c_str(), fa.inj.data(), fb.inj.data(), fb.inj.size() * 4u);
            check_bits(("p15b hc read_from_hn dws" + tg).c_str(), fa.dws.data(), fb.dws.data(), fb.dws.size() * 4u);
            // ... and the post-norm pairing == launch_hc_read under MT_OPT = 1.
            check_bits(("p15b hc read_from_hn x vs hc_read" + tg).c_str(), fa.x.data(), a.x.data(), a.x.size() * 2u);
            check_bits(("p15b hc read_from_hn inj vs hc_read" + tg).c_str(), fa.inj.data(), a.inj.data(),
                       a.inj.size() * 4u);

            // Fused write + read, BF16 and F32 y (both k_hc_write_norm_x instantiations).
            const auto         yb = rand_bf16(rg, size_t(T) * H, 0.5);
            std::vector<float> yf(size_t(T) * H), inj0(size_t(T) * HC);
            for (auto& v : yf) v = static_cast<float>(rg.gauss() * 0.5);
            for (auto& g : inj0) g = static_cast<float>(rg.uni() * 2.0);
            auto dyb = dup(yb), dyf = dup(yf);
            for (const bool ybf : {true, false}) {
                P15W2HcOut r[2];
                for (const int opt : {1, 0}) {
                    hc_set_mt_opt_override_for_test(opt);
                    r[opt] = run_wr(T, ybf, dyb, dyf, inj0);
                }
                const std::string wt = tg + (ybf ? " y=BF16" : " y=F32");
                check_bits(("p15b hc_write_read h" + wt).c_str(), r[1].xm.data(), r[0].xm.data(), r[0].xm.size() * 2u);
                check_bits(("p15b hc_write_read x" + wt).c_str(), r[1].x.data(), r[0].x.data(), r[0].x.size() * 2u);
                check_bits(("p15b hc_write_read inj" + wt).c_str(), r[1].inj.data(), r[0].inj.data(),
                           r[0].inj.size() * 4u);
            }
        }
    }
    // rows_exact under MT_OPT = 1 with the opt down on the plain read (MT8 = 0): T = 1 rows == rows of T = 9 / 16.
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(0);
    {
        const P15W2HcOut o9  = run_read(hv(0u, 9u), 9u);
        const P15W2HcOut o16 = run_read(hv(0u, 16u), 16u);
        same(" MT_OPT=1 T=9 vs T=16 prefix", o9, o16, 9u, 0u);
        for (const uint32_t t : {0u, 7u, 8u, 15u}) {
            const P15W2HcOut o1 = run_read(hv(t, 1u), 1u);
            if (t < 9u) same(" MT_OPT=1 T=1 row " + std::to_string(t) + " vs T=9", o1, o9, 1u, t);
            same(" MT_OPT=1 T=1 row " + std::to_string(t) + " vs T=16", o1, o16, 1u, t);
        }
    }
    hc_set_mt_opt_override_for_test(0);
    CHECK(!hc_mt_opt_enabled());
    hc_set_mt_opt_override_for_test(1);
    CHECK(hc_mt_opt_enabled());
    hc_set_mt_opt_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_MT_OPT") == nullptr) CHECK(hc_mt_opt_enabled());
    hc_set_fuse_write_norm_override_for_test(-1);

    // ---- knob + override; restore every pinned override ----
    hc_set_mt8_override_for_test(0);
    CHECK(!hc_mt8_enabled());
    hc_set_mt8_override_for_test(1);
    CHECK(hc_mt8_enabled());
    hc_set_mt8_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_MT8") == nullptr) CHECK(hc_mt8_enabled());
    hc_set_wmma_exact_override_for_test(-1);
    hc_set_mt_wmma_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------ C. GDN fused mt step
struct P15W2GdnOut {
    std::vector<uint16_t> conv, o;
    std::vector<float>    st;
};

void p15w2_gdn() {
    std::printf("[p15-w2] GDN: fused conv + qk-norm + recurrent step (T<=16) == separate launches, 0-bit-diff\n");
    Rng rg(0x15E5ULL);
    struct Cfg {
        std::vector<int32_t> lens;     // tokens per sequence
        bool                 inplace;  // seq_state_in == tok_state_out == the sequence's own record
    };
    std::vector<Cfg> full;
    for (int32_t T = 1; T <= 16; ++T) full.push_back({{T}, false});
    for (const auto& c : std::vector<Cfg>{{{1, 1}, false},
                                          {{1, 3, 4}, false},
                                          {{4, 4, 4, 4}, false},
                                          {{2, 5}, true},
                                          {{8}, true},
                                          {{16}, true},
                                          {{1, 1, 1, 1}, true}}) {
        full.push_back(c);
    }
    std::vector<Cfg> brief = {{{1}, false}, {{5}, false}, {{3, 13}, false}, {{16}, true}};

    struct Dims {
        uint32_t nk, nv;
        bool     sweep;
    };
    for (const Dims& dd : {Dims{8u, 16u, true}, Dims{16u, 32u, false}, Dims{16u, 16u, false}, Dims{4u, 16u, false}}) {
        GdnDims d;
        d.num_k_heads = dd.nk;
        d.num_v_heads = dd.nv;
        const uint32_t nv    = dd.nv;
        const uint32_t C     = d.conv_channels();
        const uint64_t rec_f = uint64_t(nv) * 128u * 128u;                         // F32 per recurrent record
        const uint64_t crec  = q4_align256(uint64_t(kQ4GdnConvHistory) * C * 2u);  // conv record bytes
        const auto     cw    = rand_bf16(rg, size_t(C) * kQ4GdnConvK, 0.5);
        const auto     A_log = uni_bf16(rg, nv, -1.0, 1.5);
        const auto     dtb   = uni_bf16(rg, nv, -1.0, 1.0);
        auto           dcw = dup(cw), dA = dup(A_log), ddt = dup(dtb);
        const bool     ratio_ok = (dd.nv / dd.nk) <= 2u;

        const std::vector<Cfg>& cfgs = dd.sweep ? full : brief;
        for (const auto& c : cfgs) {
            const uint32_t S = uint32_t(c.lens.size());
            std::vector<int32_t> cu(S + 1u, 0), sin(S);
            for (uint32_t s = 0; s < S; ++s) cu[s + 1u] = cu[s] + c.lens[s];
            const uint32_t       T = uint32_t(cu[S]), R = S + T;
            std::vector<int32_t> sout(T), pos(T), slot(T, 0);
            for (uint32_t s = 0; s < S; ++s) {
                sin[s] = (s == 0u && !c.inplace) ? -1 : int32_t(s);  // sequence 0 starts from zero history / state
                for (int32_t t = cu[s]; t < cu[s + 1u]; ++t) sout[uint32_t(t)] = c.inplace ? int32_t(s) : int32_t(S) + t;
            }
            for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(t);
            auto b = make_batch(cu, sin, sout, pos, slot);
            CHECK(gdn_fused_mt_step_supported(b.b, d) == ratio_ok);

            const auto         conv0 = rand_bf16(rg, size_t(R) * crec / 2u, 1.0);
            std::vector<float> st0(size_t(R) * rec_f, 0.0f);
            for (size_t i = 0; i < size_t(S) * rec_f; ++i) st0[i] = static_cast<float>(rg.gauss() * 0.1);

            // mode 0: launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step; 1: fused (knob on); 2: fused API, knob off.
            const auto run = [&](int mode, const DeviceBuffer& dqkv, const DeviceBuffer& da, const DeviceBuffer& db) {
                P15W2GdnOut o;
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                const SlotStateView csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                if (mode == 0) {
                    auto q = dalloc(size_t(T) * d.v_dim() * 4u), k = dalloc(size_t(T) * d.v_dim() * 4u);
                    auto v = dalloc(size_t(T) * d.v_dim() * 4u), be = dalloc(size_t(T) * nv * 4u);
                    auto g = dalloc(size_t(T) * nv * 4u);
                    CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                       dA.view(), ddt.view(), csv, q.view(), k.view(), v.view(),
                                                       be.view(), g.view(), ws.view()));
                    CHECK_OK(launch_gdn_recurrent_step(*gpu.st, b.b, d, q.view(), k.view(), v.view(), be.view(),
                                                       g.view(), ssv, oo.view()));
                    sync();  // q / k / v / beta / g die with this scope
                } else {
                    gdn_set_fuse_conv_mt_override_for_test(mode == 1 ? 1 : 0);
                    CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                      dA.view(), ddt.view(), csv, ssv, oo.view(), ws.view()));
                    gdn_set_fuse_conv_mt_override_for_test(-1);
                }
                sync();
                o.conv = dl<uint16_t>(cv.view(), conv0.size());
                o.st   = dl<float>(sv.view(), st0.size());
                o.o    = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                return o;
            };
            const auto same = [&](const std::string& tg, const P15W2GdnOut& a, const P15W2GdnOut& e) {
                check_bits(("p15 gdn conv records" + tg).c_str(), a.conv.data(), e.conv.data(), a.conv.size() * 2u);
                check_bits(("p15 gdn state records" + tg).c_str(), a.st.data(), e.st.data(), a.st.size() * 4u);
                check_bits(("p15 gdn o" + tg).c_str(), a.o.data(), e.o.data(), a.o.size() * 2u);
            };

            auto dqkv = dup(rand_bf16(rg, size_t(T) * C, 1.0));
            auto da   = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
            auto db   = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
            std::string tg = " nk=" + std::to_string(dd.nk) + " nv=" + std::to_string(nv) + " T=" + std::to_string(T) +
                             " seqs=" + std::to_string(S) + (c.inplace ? " in-place" : "");
            const P15W2GdnOut ref = run(0, dqkv, da, db);
            same(tg + (ratio_ok ? " fused_mt vs separate" : " fused_mt(fallback) vs separate"), run(1, dqkv, da, db), ref);
            same(tg + " fused_mt(knob off) vs separate", run(2, dqkv, da, db), ref);

            // HipGraph: capture the fused launch once, replay twice with fresh qkv / a / b and reset records.
            if (dd.sweep && S == 3u) {
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                auto gq = dup(rand_bf16(rg, size_t(T) * C, 1.0)), ga = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
                auto gb = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
                const SlotStateView           csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                std::unique_ptr<HipGraphExec> exec;
                gdn_set_fuse_conv_mt_override_for_test(1);
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b.b, d, gq.view(), ga.view(), gb.view(), dcw.view(), dA.view(),
                                                  ddt.view(), csv, ssv, oo.view(), ws.view()));
                CHECK_OK(gpu.st->end_capture(&exec));
                gdn_set_fuse_conv_mt_override_for_test(-1);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        const auto nq_ = rand_bf16(rg, size_t(T) * C, 1.0);
                        const auto na_ = rand_bf16(rg, size_t(T) * nv, 1.0), nb_ = rand_bf16(rg, size_t(T) * nv, 1.0);
                        upload_bytes(gq.view(), nq_.data(), nq_.size() * 2u);
                        upload_bytes(ga.view(), na_.data(), na_.size() * 2u);
                        upload_bytes(gb.view(), nb_.data(), nb_.size() * 2u);
                        upload_bytes(cv.view(), conv0.data(), conv0.size() * 2u);
                        upload_bytes(sv.view(), st0.data(), st0.size() * 4u);
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        P15W2GdnOut g;
                        g.conv = dl<uint16_t>(cv.view(), conv0.size());
                        g.st   = dl<float>(sv.view(), st0.size());
                        g.o    = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                        auto eq = dup(nq_), ea = dup(na_), eb = dup(nb_);
                        same(tg + " graph replay " + std::to_string(rep) + " vs eager separate", g, run(0, eq, ea, eb));
                    }
                }
            }
        }
    }

    // T > 16 is never fused (the call still works through the separate launches).
    {
        GdnDims d;
        auto    b17 = make_batch({0, 17}, {-1}, std::vector<int32_t>(17, -1), std::vector<int32_t>(17, 0),
                                 std::vector<int32_t>(17, 0));
        CHECK(!gdn_fused_mt_step_supported(b17.b, d));
    }

    // MAGNETO_Q4_GDN_FUSE_CONV_MT (default 1) + override.
    gdn_set_fuse_conv_mt_override_for_test(0);
    CHECK(!q4_gdn_fuse_conv_mt_enabled());
    gdn_set_fuse_conv_mt_override_for_test(1);
    CHECK(q4_gdn_fuse_conv_mt_enabled());
    gdn_set_fuse_conv_mt_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_FUSE_CONV_MT") == nullptr) CHECK(q4_gdn_fuse_conv_mt_enabled());
}

// ------------------------------------------------------------------------------------------------ D. [P16-W2] fused router
// launch_q4_router_topk_bf16_exact (ONE launch: exact logits + exact top-k / softmax via a last-block ticket) must be
// 0-bit-diff vs launch_q4_router_bf16_exact_fast + launch_q4_topk_softmax_fast (== launch_moe_topk_softmax): logits, ids AND
// weights, at T = 1, 3, 4, 8, 16, for topk 8 (norm / raw) and 4, incl. exact ties (lowest id first) and a +inf activation row.
// Outputs are poisoned (0x5A bytes) before every launch; back-to-back launches with changing T prove the ticket resets; a
// HipGraph replay with fresh x and re-poisoned outputs must equal the eager separate path.
void p16w2_router_topk_fused() {
    std::printf("[p16-w2] fused exact router + top-k (ONE launch) == router_exact_fast + topk_fast, 0-bit-diff\n");
    Rng            rg(0x16B1ULL);
    const uint32_t K = 2048u, E = 256u, Mmax = 16u;

    auto wv = rand_bf16(rg, size_t(E) * K, 0.02);
    for (uint32_t e : {5u, 77u, 200u}) {  // three identical, dominant experts for the all-ones tokens (tie order 5, 77, 200)
        for (uint32_t k = 0; k < K; ++k) wv[size_t(e) * K + k] = 0x3D00u;  // +0.03125
    }
    auto dw = dup(wv);

    const auto make_x = [&](uint32_t T) {
        auto xv = rand_bf16(rg, size_t(T) * K, 1.0);
        for (uint32_t t : {1u, 3u}) {  // all-ones rows: logits(5) == logits(77) == logits(200) == 64 >> every other expert
            if (t < T) {
                for (uint32_t k = 0; k < K; ++k) xv[size_t(t) * K + k] = 0x3F80u;
            }
        }
        if (T > 2u) xv[size_t(2) * K + 777u] = 0x7F80u;  // row 2: one +inf activation (inf / NaN logits)
        return xv;
    };
    const auto poison = [&](const DeviceBuffer& b, size_t bytes) {
        const std::vector<uint8_t> p(bytes, 0x5Au);
        upload_bytes(b.view(), p.data(), bytes);
    };

    const auto check_one = [&](uint32_t T, uint32_t TK, bool norm, const std::vector<uint16_t>& xv, const std::string& tag) {
        auto dx = dup(xv);
        // Reference: the two separate launches (+ launch_moe_topk_softmax on the same logits).
        auto yr = dalloc(size_t(T) * E * 4u), ir = dalloc(size_t(T) * TK * 4u), wr = dalloc(size_t(T) * TK * 4u);
        auto im = dalloc(size_t(T) * TK * 4u), wm = dalloc(size_t(T) * TK * 4u);
        CHECK_OK(launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), yr.view(), T, E, K));
        CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, yr.view(), ir.view(), wr.view(), T, E, TK, norm));
        CHECK_OK(launch_moe_topk_softmax(*gpu.st, yr.view(), im.view(), wm.view(), T, E, TK, norm));
        // Fused, outputs poisoned.
        auto yf = dalloc(size_t(T) * E * 4u), idf = dalloc(size_t(T) * TK * 4u), wf = dalloc(size_t(T) * TK * 4u);
        poison(yf, size_t(T) * E * 4u);
        poison(idf, size_t(T) * TK * 4u);
        poison(wf, size_t(T) * TK * 4u);
        CHECK_OK(launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), yf.view(), idf.view(), wf.view(), T, E,
                                                  K, TK, norm));
        sync();
        const auto yl = dl<float>(yr.view(), size_t(T) * E), ylf = dl<float>(yf.view(), size_t(T) * E);
        const auto i0 = dl<int32_t>(ir.view(), size_t(T) * TK), i1 = dl<int32_t>(idf.view(), size_t(T) * TK);
        const auto w0 = dl<float>(wr.view(), size_t(T) * TK), w1 = dl<float>(wf.view(), size_t(T) * TK);
        const auto im_ = dl<int32_t>(im.view(), size_t(T) * TK);
        const auto wm_ = dl<float>(wm.view(), size_t(T) * TK);
        check_bits(("p16 router_topk_fused logits" + tag).c_str(), ylf.data(), yl.data(), yl.size() * 4u);
        check_bits(("p16 router_topk_fused ids vs exact+topk_fast" + tag).c_str(), i1.data(), i0.data(), i0.size() * 4u);
        check_bits(("p16 router_topk_fused wts vs exact+topk_fast" + tag).c_str(), w1.data(), w0.data(), w0.size() * 4u);
        check_bits(("p16 router_topk_fused ids vs moe_topk" + tag).c_str(), i1.data(), im_.data(), im_.size() * 4u);
        check_bits(("p16 router_topk_fused wts vs moe_topk" + tag).c_str(), w1.data(), wm_.data(), wm_.size() * 4u);
        if (T > 3u && TK == 8u && norm) {  // the all-ones token 3: ties 5, 77, 200 first, in this order
            CHECK(i1[size_t(3) * TK + 0] == 5 && i1[size_t(3) * TK + 1] == 77 && i1[size_t(3) * TK + 2] == 200);
        }
    };

    // Shape x topk grid (T = 1, 3, 4, 8, 16), then back-to-back sequences with changing T (stale-ticket detector).
    for (const uint32_t T : {1u, 3u, 4u, 8u, 16u}) {
        const auto xv = make_x(T);
        check_one(T, 8u, true, xv, " T=" + std::to_string(T) + " topk=8 norm");
        check_one(T, 8u, false, xv, " T=" + std::to_string(T) + " topk=8 raw");
        check_one(T, 4u, true, xv, " T=" + std::to_string(T) + " topk=4 norm");
    }
    for (const uint32_t T : {16u, 1u, 16u, 3u, 8u, 4u, 4u, 1u, 16u}) {
        check_one(T, 8u, true, make_x(T), " seq T=" + std::to_string(T));
    }

    // HipGraph: capture the fused launch once (T = 4), replay twice with fresh x and re-poisoned outputs.
    {
        const uint32_t T  = 4u;
        auto           gx = dup(make_x(T));
        auto           gy = dalloc(size_t(T) * E * 4u), gi = dalloc(size_t(T) * 8u * 4u), gw = dalloc(size_t(T) * 8u * 4u);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_router_topk_bf16_exact(*gpu.st, gx.view(), dw.view(), gy.view(), gi.view(), gw.view(), T, E, K,
                                                  8u, true));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                const auto nx = make_x(T);
                upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                poison(gy, size_t(T) * E * 4u);
                poison(gi, size_t(T) * 8u * 4u);
                poison(gw, size_t(T) * 8u * 4u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                auto ex = dup(nx);
                auto ye = dalloc(size_t(T) * E * 4u), ie = dalloc(size_t(T) * 8u * 4u), we = dalloc(size_t(T) * 8u * 4u);
                CHECK_OK(launch_q4_router_bf16_exact_fast(*gpu.st, ex.view(), dw.view(), ye.view(), T, E, K));
                CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, ye.view(), ie.view(), we.view(), T, E, 8u, true));
                sync();
                const std::string rt = " replay " + std::to_string(rep);
                const auto        yg = dl<float>(gy.view(), size_t(T) * E), yE = dl<float>(ye.view(), size_t(T) * E);
                const auto        ig = dl<int32_t>(gi.view(), size_t(T) * 8u), iE = dl<int32_t>(ie.view(), size_t(T) * 8u);
                const auto        wg = dl<float>(gw.view(), size_t(T) * 8u), wE = dl<float>(we.view(), size_t(T) * 8u);
                check_bits(("p16 router_topk_fused graph logits" + rt).c_str(), yg.data(), yE.data(), yE.size() * 4u);
                check_bits(("p16 router_topk_fused graph ids" + rt).c_str(), ig.data(), iE.data(), iE.size() * 4u);
                check_bits(("p16 router_topk_fused graph wts" + rt).c_str(), wg.data(), wE.data(), wE.size() * 4u);
            }
        }
    }

    // Argument validation (no launch happens).
    {
        auto dx = dalloc(size_t(Mmax) * K * 2u), dy = dalloc(size_t(Mmax) * E * 4u);
        auto di = dalloc(size_t(Mmax) * 8u * 4u), dq = dalloc(size_t(Mmax) * 8u * 4u);
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(), 0u, E, K, 8u,
                                                true).ok());
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(), 17u, E, K, 8u,
                                                true).ok());
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(), 4u, 128u, K,
                                                8u, true).ok());
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(), 4u, E, 1024u,
                                                8u, true).ok());
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(), 4u, E, K, 0u,
                                                true).ok());
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(), 4u, E, K, 9u,
                                                true).ok());
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(0, 16u), di.view(), dq.view(), 4u, E,
                                                K, 8u, true).ok());  // logits too small
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(0, 16u), dq.view(), 4u, E,
                                                K, 8u, true).ok());  // ids too small
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), dy.view(), di.view(), dq.view(0, 16u), 4u, E,
                                                K, 8u, true).ok());  // weights too small
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(), dw.view(), DeviceView{}, di.view(), dq.view(), 4u, E, K,
                                                8u, true).ok());  // the logits buffer is required
        CHECK(!launch_q4_router_topk_bf16_exact(*gpu.st, dx.view(2u, uint64_t(4u) * K * 2u), dw.view(), dy.view(), di.view(),
                                                dq.view(), 4u, E, K, 8u, true).ok());  // x not 16 B aligned
        sync();
    }

    // MAGNETO_Q4_ROUTER_TOPK_FUSED (default 1) + override.
    q4_router_set_topk_fused_override_for_test(0);
    CHECK(!q4_router_topk_fused_enabled());
    q4_router_set_topk_fused_override_for_test(1);
    CHECK(q4_router_topk_fused_enabled());
    q4_router_set_topk_fused_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_ROUTER_TOPK_FUSED") == nullptr) CHECK(q4_router_topk_fused_enabled());
}

// ------------------------------------------------------------------------------------------------ E. [P16-W2] mHC
// E1: MAGNETO_Q4_HC_PREFILL_1PASS (single-pass RMSNorm-linearity down + BM = 64 direct-BF16 up) vs the legacy f16_bm64 + f16_bm32
// pair vs FP64, at T = 64, 131 (tail block of 3 tokens), 256, 1024 (launch_hc_read_f / launch_hc_mixer_f; the explicit
// override lowers the fused-WMMA minimum T to 64, see hc_collapse_f). Metric: the [6j-3] methodology (GPU BF16 x vs the FP64
// reference ROUNDED to BF16); r_inv (workspace + 0) vs legacy; determinism; vacuity (1PASS and legacy outputs must differ).
// E2: decode (T <= 16) hc_collapse regression guard on the shipped default dispatch (no fused-decode kernel was added: see
// the P16-W2 notes in qwen4_kernels.hpp / the report): determinism, rows_exact (T rows == the T = 16 rows), FP64 sanity.
struct P16W2HcF {
    std::vector<uint16_t> x, xm;
    std::vector<float>    inj, rinv;
};

void p16w2_hc() {
    std::printf("[p16-w2] mHC prefill single-pass (1PASS) vs legacy f16 / FP64; decode hc_collapse regression guard\n");
    Rng          rg(0x16C3ULL);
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
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto         nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);
    HipBlasLtContext& bl = gpu.dev->blaslt();

    // ---- E1 ----
    const auto run_f = [&](int one_pass, const DeviceBuffer& dh, uint32_t T) {
        P16W2HcF o;
        auto     dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto     ws = dalloc(hc_class_f_workspace_bytes(T));
        hc_set_prefill_1pass_override_for_test(one_pass);
        hc_set_up_bm64_override_for_test(0);  // [P16-W6] the "legacy f16 pair" of E1 stays f16_bm64 down + f16_bm32 up (E3 covers bm64)
        hc_set_prefill_w7_override_for_test(0);  // [P16-W7] pinned to the Wave 6 kernels (E1 / E3 compare against them; p16w7_mhc covers W7)
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        sync();
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);  // r_inv F32 [T, 4] at workspace + 0
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T));
        sync();
        hc_set_prefill_1pass_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto rel_x = [&](const std::vector<uint16_t>& g, const std::vector<double>& ref, size_t rows) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < rows * H; ++i) {
            const double rr = static_cast<double>(b2f(f2b(static_cast<float>(ref[i]))));
            const double gg = static_cast<double>(b2f(g[i]));
            num += (gg - rr) * (gg - rr);
            den += rr * rr;
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    const auto nonfinite = [&](const std::vector<uint16_t>& v) {
        size_t n = 0;
        for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
        return n;
    };

    for (const uint32_t T : {64u, 131u, 256u, 1024u}) {
        const std::string tg   = " T=" + std::to_string(T);
        const auto        hF   = rand_bf16(rg, size_t(T) * N, 1.5);
        auto              dh   = dup(hF);
        const size_t      rows = std::min<size_t>(T, 256u);  // FP64 reference rows (rows are independent)
        std::vector<uint16_t> hsub(hF.begin(), hF.begin() + ptrdiff_t(rows * N));
        std::vector<double>   xr, injr;
        hc_reference(rows, H, HC, LR, hsub, nwd, wdf, wuf, wif, xr, injr);

        const P16W2HcF a  = run_f(1, dh, T);   // single pass (default)
        const P16W2HcF a2 = run_f(1, dh, T);
        const P16W2HcF b  = run_f(0, dh, T);   // legacy f16_bm64 + f16_bm32
        check_bits(("p16 hc 1pass x deterministic" + tg).c_str(), a.x.data(), a2.x.data(), a.x.size() * 2u);
        check_bits(("p16 hc 1pass xm deterministic" + tg).c_str(), a.xm.data(), a2.xm.data(), a.xm.size() * 2u);
        check_bits(("p16 hc 1pass inj deterministic" + tg).c_str(), a.inj.data(), a2.inj.data(), a.inj.size() * 4u);
        CHECK(std::memcmp(a.x.data(), b.x.data(), a.x.size() * 2u) != 0);  // vacuity: the new kernels really ran

        std::vector<float> xa(a.x.size()), xb(b.x.size());
        for (size_t i = 0; i < xa.size(); ++i) {
            xa[i] = b2f(a.x[i]);
            xb[i] = b2f(b.x[i]);
        }
        const double r_rinv  = rel_l2(a.rinv.data(), b.rinv.data(), a.rinv.size());
        const double r_vs_lg = rel_l2(xa.data(), xb.data(), xa.size());
        const double rx1 = rel_x(a.x, xr, rows), rm1 = rel_x(a.xm, xr, rows);
        const double rx0 = rel_x(b.x, xr, rows), rm0 = rel_x(b.xm, xr, rows);
        double       ni = 0.0, di1 = 0.0, di0 = 0.0;
        for (size_t i = 0; i < rows * HC; ++i) {
            ni += injr[i] * injr[i];
            di1 += (static_cast<double>(a.inj[i]) - injr[i]) * (static_cast<double>(a.inj[i]) - injr[i]);
            di0 += (static_cast<double>(b.inj[i]) - injr[i]) * (static_cast<double>(b.inj[i]) - injr[i]);
        }
        const double ri1 = std::sqrt(di1 / ni), ri0 = std::sqrt(di0 / ni);
        std::printf("  hc 1pass%s: rel_l2 vs FP64(bf16-rounded): x=%.3e xm=%.3e inj=%.3e | legacy f16: x=%.3e xm=%.3e "
                    "inj=%.3e | 1pass vs legacy x=%.3e r_inv=%.3e%s\n",
                    tg.c_str(), rx1, rm1, ri1, rx0, rm0, ri0, r_vs_lg, r_rinv,
                    (rx1 > 1.0e-3 || rm1 > 1.0e-3) ? "  [NOTE: above the 1e-3 target, see report]" : "");
        CHECK(nonfinite(a.x) == 0u && nonfinite(a.xm) == 0u);
        // Same bar as [2] / [6j-3] (1.5e-3 at T >= 256, which now run the 1PASS default); looser (2e-3) below 256, where
        // those tests never reach the fused path.
        const double x_tol = (T >= 256u) ? 1.5e-3 : 2e-3;
        CHECK(rx1 <= x_tol && rm1 <= x_tol);
        CHECK(ri1 <= 1e-5);                 // inj stays FP32-exact (partial dot scaled by r_s)
        CHECK(r_rinv <= 1e-5);              // r_inv: same math, different summation order only
        CHECK(r_vs_lg <= 3e-3);
    }

    // ---- E2: decode regression guard (T <= 16) on the shipped default dispatch ----
    {
        const uint32_t Tmax = 16u;
        const auto     hall = rand_bf16(rg, size_t(Tmax) * N, 1.5);
        auto           dh   = dup(hall);
        const auto     run  = [&](uint32_t T) {
            P15W2HcOut o;
            auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
            auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(0, uint64_t(T) * N * 2u), dx.view(), dinj.view(), ws.view(), T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(0, uint64_t(T) * N * 2u), dxm.view(), ws.view(), T));
            sync();
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
            o.inj = dl<float>(dinj.view(), size_t(T) * HC);
            return o;
        };
        // [P16-W7] Shipped default dispatch (MAGNETO_Q4_HC_MT_WMMA=0): T = 1..16 run the SIMT paths (rows_exact vs T = 16).
        const P15W2HcOut o16 = run(Tmax);
        for (const uint32_t T : {1u, 3u, 4u, 5u, 8u, 12u, 16u}) {
            const std::string tg     = " T=" + std::to_string(T);
            const std::string rx_lbl = " rows_exact vs T=16";
            const P15W2HcOut& ref    = o16;
            const P15W2HcOut  a  = run(T);
            const P15W2HcOut  a2 = run(T);
            check_bits(("p16 hc decode x deterministic" + tg).c_str(), a.x.data(), a2.x.data(), a.x.size() * 2u);
            check_bits(("p16 hc decode xm deterministic" + tg).c_str(), a.xm.data(), a2.xm.data(), a.xm.size() * 2u);
            check_bits(("p16 hc decode inj deterministic" + tg).c_str(), a.inj.data(), a2.inj.data(), a.inj.size() * 4u);
            check_bits(("p16 hc decode x" + rx_lbl + tg).c_str(), a.x.data(), ref.x.data(), a.x.size() * 2u);
            check_bits(("p16 hc decode xm" + rx_lbl + tg).c_str(), a.xm.data(), ref.xm.data(), a.xm.size() * 2u);
            check_bits(("p16 hc decode inj" + rx_lbl + tg).c_str(), a.inj.data(), ref.inj.data(), a.inj.size() * 4u);
            std::vector<uint16_t> hsub(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
            std::vector<double>   xr, injr;
            hc_reference(T, H, HC, LR, hsub, nwd, wdf, wuf, wif, xr, injr);
            const double rx = rel_x(a.x, xr, T);
            std::printf("  ok   hc decode%s rel_l2 x vs FP64 = %.3e (int8-shadow weights)\n", tg.c_str(), rx);
            CHECK(rx <= 0.05 && nonfinite(a.x) == 0u);
        }
    }

    // ---- E3 [P16-W6]: MAGNETO_Q4_HC_UP_BM64 (default 1) = k_hc_up_mix_wmma_f16_bm64 vs k_hc_up_mix_wmma_f16_bm32 behind the legacy
    // f16 down (1PASS off, f16 WMMA forced), launch_hc_read_f / launch_hc_mixer_f at T = 256, 1024: determinism, vacuity
    // (the two up kernels do not agree bit for bit), no non-finite, rel_l2 vs FP64 (BF16-rounded x / xm) and vs bm32,
    // inj / r_inv unchanged (the down kernel is shared). ----
    hc_set_up_bm64_override_for_test(0);
    CHECK(!q4_hc_up_bm64_enabled());
    hc_set_up_bm64_override_for_test(1);
    CHECK(q4_hc_up_bm64_enabled());
    hc_set_up_bm64_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_UP_BM64") == nullptr) CHECK(q4_hc_up_bm64_enabled());
    for (const uint32_t T : {256u, 1024u}) {
        const std::string tg   = " T=" + std::to_string(T);
        const auto        hF   = rand_bf16(rg, size_t(T) * N, 1.5);
        auto              dh   = dup(hF);
        const size_t      rows = std::min<size_t>(T, 256u);
        std::vector<uint16_t> hsub(hF.begin(), hF.begin() + ptrdiff_t(rows * N));
        std::vector<double>   xr, injr;
        hc_reference(rows, H, HC, LR, hsub, nwd, wdf, wuf, wif, xr, injr);
        const auto run_up = [&](int bm64) {
            P16W2HcF o;
            auto     dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
            auto     ws = dalloc(hc_class_f_workspace_bytes(T));
            hc_set_prefill_1pass_override_for_test(0);  // legacy f16 down (explicit: also pins the bm64 / bm32 choice)
            hc_set_f16_wmma_override_for_test(1);
            hc_set_up_bm64_override_for_test(bm64);
            hc_set_prefill_w7_override_for_test(0);  // [P16-W7] pinned to the Wave 6 down + bm64 / bm32 up pair
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
            sync();
            o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T));
            sync();
            hc_set_prefill_w7_override_for_test(-1);
            hc_set_up_bm64_override_for_test(-1);
            hc_set_f16_wmma_override_for_test(-1);
            hc_set_prefill_1pass_override_for_test(-1);
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
            o.inj = dl<float>(dinj.view(), size_t(T) * HC);
            return o;
        };
        const P16W2HcF a  = run_up(1);  // bm64 (default)
        const P16W2HcF a2 = run_up(1);
        const P16W2HcF b  = run_up(0);  // bm32
        check_bits(("p16w6 hc up_bm64 x deterministic" + tg).c_str(), a.x.data(), a2.x.data(), a.x.size() * 2u);
        check_bits(("p16w6 hc up_bm64 xm deterministic" + tg).c_str(), a.xm.data(), a2.xm.data(), a.xm.size() * 2u);
        check_bits(("p16w6 hc up_bm64 inj deterministic" + tg).c_str(), a.inj.data(), a2.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w6 hc up_bm64 inj vs bm32" + tg).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w6 hc up_bm64 r_inv vs bm32" + tg).c_str(), a.rinv.data(), b.rinv.data(), a.rinv.size() * 4u);
        // Vacuity: bm64 really ran instead of bm32. Both scale the 64-wide d chunk identically, but bm32 folds the chunk's 4 K-steps
        // into one FP32 WMMA sum before ONE fmaf(c, sc, u), bm64 does one fmaf per 32-wide half => FP32 rounding-level differences
        // (a few BF16 flips among ~T * 2048 x / xm elements; x OR xm so a lucky all-equal x alone cannot fail the run).
        CHECK(std::memcmp(a.x.data(), b.x.data(), a.x.size() * 2u) != 0 ||
              std::memcmp(a.xm.data(), b.xm.data(), a.xm.size() * 2u) != 0);
        std::vector<float> xa(a.x.size()), xb(b.x.size());
        for (size_t i = 0; i < xa.size(); ++i) {
            xa[i] = b2f(a.x[i]);
            xb[i] = b2f(b.x[i]);
        }
        const double r_vs32 = rel_l2(xa.data(), xb.data(), xa.size());
        const double rx64 = rel_x(a.x, xr, rows), rm64 = rel_x(a.xm, xr, rows);
        const double rx32 = rel_x(b.x, xr, rows), rm32 = rel_x(b.xm, xr, rows);
        std::printf("  hc up_bm64%s: rel_l2 vs FP64(bf16-rounded): bm64 x=%.3e xm=%.3e | bm32 x=%.3e xm=%.3e | bm64 vs bm32 "
                    "x=%.3e\n",
                    tg.c_str(), rx64, rm64, rx32, rm32, r_vs32);
        CHECK(nonfinite(a.x) == 0u && nonfinite(a.xm) == 0u && nonfinite(b.x) == 0u && nonfinite(b.xm) == 0u);
        CHECK(rx64 < 1.5e-3 && rm64 < 1.5e-3);
        CHECK(r_vs32 < 1.5e-3);
    }

    // MAGNETO_Q4_HC_PREFILL_1PASS (default 0 = disabled; only "1" enables) + override.
    hc_set_prefill_1pass_override_for_test(0);
    CHECK(!q4_hc_prefill_1pass_enabled());
    hc_set_prefill_1pass_override_for_test(1);
    CHECK(q4_hc_prefill_1pass_enabled());
    hc_set_prefill_1pass_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_1PASS") == nullptr) CHECK(!q4_hc_prefill_1pass_enabled());
}

// ------------------------------------------------------------------------------------------------ F. [P16-W6] mHC decode
// F1: MAGNETO_Q4_HC_MT_WIDE (k_hc_down_x_i8_wide_vec16 for the down at T = 5..16 where the plain read does not fuse the norm
// into the down: MT8 = 0, launch_hc_read_from_hn, launch_hc_write_read; k_hc_up_mix_x_i8_rd16_vec16 for the up + mix at
// T = 5..16 everywhere): launch_hc_read / launch_hc_mixer (x, xm, inj, d, hn), launch_hc_norm_w32_x + launch_hc_read_from_hn and
// launch_hc_write_read (BF16 / F32 y) bit-identical MT_WIDE = 1 vs 0 for T = 1, 2, 5, 8, 12, 16 under MT8 = 1 and 0, and rows_exact
// (T = 1 row == row t of the T-token launch) under MT_WIDE = 1; knob + override.
// F2: MAGNETO_Q4_HC_WMMA_EXACT = 1 (optimized k_hc_down_x_i8_wmma_sk16_p1 / 4-wave k_hc_up_mix_x_i8_wmma_sk16), HILO = 1 and 0:
// rows_exact T = 1 == row t of T = 16 / 7 over launch_hc_read / launch_hc_mixer / launch_hc_read_from_hn / launch_hc_write_read
// (BF16 / F32 y), determinism, finite outputs.
void p16w6_mhc() {
    std::printf("[p16-w6] mHC decode: MT_WIDE (wide down + single-sweep up) and WMMA_EXACT = 1 rows_exact\n");
    Rng          rg(0x16A6ULL);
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
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};

    // Shipped-default dispatch for everything except the knob under test (mode-0 SIMT vec16 mtile, shadow path, MT_OPT on).
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(1);
    hc_set_mt_wide_override_for_test(1);
    hc_set_mt_wmma_override_for_test(0);  // [P16-W7] F1 compares the SIMT MT_WIDE kernels (T = 5..16 would otherwise take MT_WMMA)
    CHECK(hc_mt_opt_enabled());

    const uint32_t Tmax = 16u;
    const auto     hall = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dh   = dup(hall);
    const auto     hv   = [&](uint32_t t0, uint32_t T) { return dh.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    // Fused write + read operands (rows are sliced per launch so a T = 1 run sees exactly row t of the T = 16 run).
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    const auto run_read = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut o;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto run_rfh = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut     o;
        auto           dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hview, ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };
    // launch_hc_write_read on rows [t0, t0 + T) of hall / y / inj (h, inj and x are fresh uploads every call: in-place launch).
    const auto run_wr = [&](uint32_t t0, uint32_t T, bool ybf) {
        P15W2HcOut                  o;
        const std::vector<uint16_t> h0(hall.begin() + ptrdiff_t(size_t(t0) * N), hall.begin() + ptrdiff_t(size_t(t0 + T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yb_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yf_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC),
                                        inj_all.begin() + ptrdiff_t(size_t(t0 + T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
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
    const auto same = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w6 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w6 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p16w6 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w6 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
        check_bits(("p16w6 hc hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };
    const auto same_rfh = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w6 hc read_from_hn x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w6 hc read_from_hn inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w6 hc read_from_hn dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
    };
    // Fused write + read: h (post-write residual in .xm), x, inj.
    const auto same_wr = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w6 hc_write_read h" + tag).c_str(), a.xm.data(), &b.xm[row0_b * N], rows * N * 2u);
        check_bits(("p16w6 hc_write_read x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w6 hc_write_read inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
    };
    const auto nf16 = [&](const std::vector<uint16_t>& v) {
        size_t n = 0;
        for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
        return n;
    };
    const auto nf32 = [&](const std::vector<float>& v) {
        size_t n = 0;
        for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
        return n;
    };

    // ---- F1: MAGNETO_Q4_HC_MT_WIDE ----
    hc_set_mt_wide_override_for_test(0);
    CHECK(!q4_hc_mt_wide_enabled());
    hc_set_mt_wide_override_for_test(1);
    CHECK(q4_hc_mt_wide_enabled());
    hc_set_mt_wide_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_MT_WIDE") == nullptr) CHECK(q4_hc_mt_wide_enabled());

    // T = 1 reference rows (the T = 1 kernels do not depend on MT_WIDE / MT8).
    hc_set_mt_wide_override_for_test(1);
    std::vector<P15W2HcOut> one(Tmax);
    for (uint32_t t = 0u; t < Tmax; ++t) one[t] = run_read(hv(t, 1u), 1u);

    for (const int mt8 : {1, 0}) {
        hc_set_mt8_override_for_test(mt8);
        for (const uint32_t T : {1u, 2u, 5u, 8u, 12u, 16u}) {
            const std::string tg = " T=" + std::to_string(T) + " MT8=" + std::to_string(mt8) + " MT_WIDE=1 vs 0";
            hc_set_mt_wide_override_for_test(1);
            CHECK(q4_hc_mt_wide_enabled() && hc_mt_opt_enabled());
            const P15W2HcOut a  = run_read(hv(0u, T), T);
            const P15W2HcOut fa = run_rfh(hv(0u, T), T);
            hc_set_mt_wide_override_for_test(0);
            const P15W2HcOut b  = run_read(hv(0u, T), T);
            const P15W2HcOut fb = run_rfh(hv(0u, T), T);
            same(tg, a, b, T, 0u);
            same_rfh(tg, fa, fb, T, 0u);
            check_bits(("p16w6 hc read_from_hn x vs hc_read" + tg).c_str(), fa.x.data(), a.x.data(), a.x.size() * 2u);
            check_bits(("p16w6 hc read_from_hn inj vs hc_read" + tg).c_str(), fa.inj.data(), a.inj.data(),
                       a.inj.size() * 4u);

            // rows_exact under MT_WIDE = 1: T = 1 row t == row t of the T-token launch.
            for (const uint32_t t : {0u, T / 2u, T - 1u}) {
                same(" T=1 row " + std::to_string(t) + " vs T=" + std::to_string(T) + " MT8=" + std::to_string(mt8) +
                         " MT_WIDE=1",
                     one[t], a, 1u, t);
            }

            // Fused write + read (write_norm_x -> down -> up + mix), BF16 and F32 y.
            for (const bool ybf : {true, false}) {
                const std::string wt = tg + (ybf ? " y=BF16" : " y=F32");
                hc_set_mt_wide_override_for_test(1);
                const P15W2HcOut wa = run_wr(0u, T, ybf);
                hc_set_mt_wide_override_for_test(0);
                const P15W2HcOut wb = run_wr(0u, T, ybf);
                same_wr(wt, wa, wb, T, 0u);
                if (mt8 == 1) {
                    hc_set_mt_wide_override_for_test(1);
                    for (const uint32_t t : {0u, T - 1u}) {
                        const P15W2HcOut w1 = run_wr(t, 1u, ybf);
                        same_wr(" T=1 row " + std::to_string(t) + " vs T=" + std::to_string(T) + (ybf ? " y=BF16" : " y=F32") +
                                    " MT_WIDE=1",
                                w1, wa, 1u, t);
                    }
                }
            }
        }
    }
    hc_set_mt_wide_override_for_test(-1);
    hc_set_mt8_override_for_test(1);
    hc_set_mt_wmma_override_for_test(-1);  // [P16-W7] F1 done (F2's WMMA_EXACT = 1 takes precedence over MT_WMMA anyway)

    // ---- F2: MAGNETO_Q4_HC_WMMA_EXACT = 1, HILO = 1 and 0: rows_exact T = 1 == row t of T = 16 / 7 ----
    hc_set_wmma_exact_override_for_test(1);
    hc_set_int8_direct_override_for_test(0);
    for (const int hilo : {1, 0}) {
        hc_set_i8_wmma_hilo_override_for_test(hilo);
        const std::string ht = std::string(" WMMA_EXACT=1 HILO=") + std::to_string(hilo);
        {
            auto dxs = dalloc(size_t(Tmax) * H * 2u);
            CHECK(hc_wmma_exact_enabled());
            CHECK(hc_wmma_exact_supported(hw, hv(0u, Tmax), dxs.view(), Tmax, /*with_inj=*/true));
            CHECK(hc_wmma_exact_supported(hw, hv(0u, 1u), dxs.view(), 1u, /*with_inj=*/true));
        }
        const P15W2HcOut o16  = run_read(hv(0u, Tmax), Tmax);
        const P15W2HcOut o16b = run_read(hv(0u, Tmax), Tmax);
        const P15W2HcOut o7   = run_read(hv(0u, 7u), 7u);
        check_bits(("p16w6 hc x deterministic" + ht).c_str(), o16.x.data(), o16b.x.data(), o16.x.size() * 2u);
        check_bits(("p16w6 hc xm deterministic" + ht).c_str(), o16.xm.data(), o16b.xm.data(), o16.xm.size() * 2u);
        check_bits(("p16w6 hc inj deterministic" + ht).c_str(), o16.inj.data(), o16b.inj.data(), o16.inj.size() * 4u);
        CHECK(nf16(o16.x) == 0u && nf16(o16.xm) == 0u && nf32(o16.inj) == 0u && nf32(o16.dws) == 0u);
        same(" T=7 vs T=16 prefix" + ht, o7, o16, 7u, 0u);
        for (uint32_t t = 0u; t < Tmax; ++t) {
            const P15W2HcOut o1 = run_read(hv(t, 1u), 1u);
            CHECK(nf16(o1.x) == 0u && nf16(o1.xm) == 0u && nf32(o1.inj) == 0u);
            same(" T=1 row " + std::to_string(t) + " vs T=16" + ht, o1, o16, 1u, t);
            if (t < 7u) same(" T=1 row " + std::to_string(t) + " vs T=7" + ht, o1, o7, 1u, t);
        }
        const P15W2HcOut f16 = run_rfh(hv(0u, Tmax), Tmax);
        for (const uint32_t t : {0u, 7u, 15u}) {
            const P15W2HcOut f1 = run_rfh(hv(t, 1u), 1u);
            same_rfh(" T=1 row " + std::to_string(t) + " vs T=16" + ht, f1, f16, 1u, t);
        }
        same_rfh(" vs hc_read T=16" + ht, f16, o16, Tmax, 0u);
        for (const bool ybf : {true, false}) {
            const std::string wt = std::string(ybf ? " y=BF16" : " y=F32") + ht;
            const P15W2HcOut w16  = run_wr(0u, Tmax, ybf);
            const P15W2HcOut w16b = run_wr(0u, Tmax, ybf);
            same_wr(" deterministic" + wt, w16, w16b, Tmax, 0u);
            CHECK(nf16(w16.xm) == 0u && nf16(w16.x) == 0u && nf32(w16.inj) == 0u);
            for (const uint32_t t : {0u, 5u, 15u}) {
                const P15W2HcOut w1 = run_wr(t, 1u, ybf);
                same_wr(" T=1 row " + std::to_string(t) + " vs T=16" + wt, w1, w16, 1u, t);
            }
        }
    }
    hc_set_i8_wmma_hilo_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);

    // Restore every pinned override.
    hc_set_mt_wide_override_for_test(-1);
    hc_set_mt_opt_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------ G. [P16-W7] mHC
// Part A: MAGNETO_Q4_HC_PREFILL_W7 (k_hc_norm_down_wmma_f16_bm32_w7 + k_hc_up_mix_wmma_f16_bm32_w7) vs the Wave 6 f16_bm64 pair (1PASS = 0,
// UP_BM64 = 1, f16 WMMA forced) and FP64 at T = 65 (tail block of 1 token), 257, 1024, 4096: determinism (x, xm, inj, r_inv), x / xm
// rel_l2 < 2e-3 vs Wave 6 (max_abs printed), inj / r_inv rel_l2 < 1e-5, finite, FP64 rel_l2 < 1.5e-3 on min(T, 128) rows; HipGraph
// capture + replay at T = 257 == eager; knob + override.
// Part B: MAGNETO_Q4_HC_MT_WMMA (exact (hi, lo) BF16 WMMA decode collapse, M = 5..16): M = 1..4 0-bit-diff vs MT_WMMA = 0 (untouched SIMT
// path); M = 5, 8, 12, 16: dws rel_l2 / max_abs, inj 0-bit-diff, x / xm vs SIMT and vs FP64 (dequantized INT8 shadows), launch_hc_norm_w32_x
// + launch_hc_read_from_hn (0xFF-poisoned workspace) == launch_hc_read, launch_hc_write_read (BF16 / F32 y) == launch_hc_write +
// launch_hc_read; rows_exact across M = 5, 8, 16 (prefixes and mid-stream slices); M = 17 falls back (0-bit-diff vs MT_WMMA = 0); HipGraph
// capture + replay at M = 8 == eager; knob + override.
void p16w7_mhc() {
    std::printf("[p16-w7] mHC prefill W7 (bm32 down + up) and decode MT_WMMA (exact (hi, lo) BF16 WMMA, M = 5..16)\n");
    Rng          rg(0x16B7ULL);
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
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto         nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);
    // The INT8 shadows the decode kernels really read, dequantized (per-row scales): the exact weights of the FP64 decode reference.
    std::vector<float> wdq(LR * N), wuq(N * LR);
    {
        const auto qd = dl<int8_t>(dwd_i8.view(), LR * N);
        const auto sd = dl<float>(dwd_s.view(), LR);
        const auto qu = dl<int8_t>(dwu_i8.view(), N * LR);
        const auto su = dl<float>(dwu_s.view(), N);
        for (size_t r = 0; r < LR; ++r) {
            for (size_t k = 0; k < N; ++k) wdq[r * N + k] = static_cast<float>(qd[r * N + k]) * sd[r];
        }
        for (size_t r = 0; r < N; ++r) {
            for (size_t k = 0; k < LR; ++k) wuq[r * LR + k] = static_cast<float>(qu[r * LR + k]) * su[r];
        }
    }
    HipBlasLtContext& bl = gpu.dev->blaslt();

    const auto rel_x = [&](const std::vector<uint16_t>& g, const std::vector<double>& ref, size_t rows) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < rows * H; ++i) {
            const double rr = static_cast<double>(b2f(f2b(static_cast<float>(ref[i]))));
            const double gg = static_cast<double>(b2f(g[i]));
            num += (gg - rr) * (gg - rr);
            den += rr * rr;
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    const auto nf16 = [&](const std::vector<uint16_t>& v) {
        size_t n = 0;
        for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
        return n;
    };
    const auto nf32 = [&](const std::vector<float>& v) {
        size_t n = 0;
        for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
        return n;
    };
    const auto to_f = [&](const std::vector<uint16_t>& v) {
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = b2f(v[i]);
        return f;
    };
    const auto max_abs_diff = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };

    // ======================================================================== Part A: HC_PREFILL_W7
    hc_set_prefill_w7_override_for_test(0);
    CHECK(!q4_hc_prefill_w7_enabled());
    hc_set_prefill_w7_override_for_test(1);
    CHECK(q4_hc_prefill_w7_enabled());
    hc_set_prefill_w7_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_W7") == nullptr) CHECK(q4_hc_prefill_w7_enabled());

    // Pins every other prefill knob (1PASS = 0, UP_BM64 = 1, f16 WMMA forced) around ONE read + mixer pair; W7 = 0 is the Wave 6 pair.
    const auto pin_prefill = [&](int w7) {
        hc_set_prefill_1pass_override_for_test(0);
        hc_set_up_bm64_override_for_test(1);
        hc_set_f16_wmma_override_for_test(1);
        hc_set_prefill_w7_override_for_test(w7);
    };
    const auto unpin_prefill = [&]() {
        hc_set_prefill_w7_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_prefill_1pass_override_for_test(-1);
    };
    const auto run_f = [&](int w7, const DeviceBuffer& dh, uint32_t T) {
        P16W2HcF o;
        auto     dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto     ws = dalloc(hc_class_f_workspace_bytes(T));
        pin_prefill(w7);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        sync();
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);  // r_inv F32 [T, 4] at workspace + 0
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T));
        sync();
        unpin_prefill();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    for (const uint32_t T : {65u, 257u, 1024u, 4096u}) {
        const std::string tg   = " T=" + std::to_string(T);
        const auto        hF   = rand_bf16(rg, size_t(T) * N, 1.5);
        auto              dh   = dup(hF);
        const size_t      rows = std::min<size_t>(T, 128u);  // FP64 reference rows (rows are independent)
        std::vector<uint16_t> hsub(hF.begin(), hF.begin() + ptrdiff_t(rows * N));
        std::vector<double>   xr, injr;
        hc_reference(rows, H, HC, LR, hsub, nwd, wdf, wuf, wif, xr, injr);

        const P16W2HcF a  = run_f(1, dh, T);  // W7
        const P16W2HcF a2 = run_f(1, dh, T);
        const P16W2HcF b  = run_f(0, dh, T);  // Wave 6
        check_bits(("p16w7 prefill x deterministic" + tg).c_str(), a.x.data(), a2.x.data(), a.x.size() * 2u);
        check_bits(("p16w7 prefill xm deterministic" + tg).c_str(), a.xm.data(), a2.xm.data(), a.xm.size() * 2u);
        check_bits(("p16w7 prefill inj deterministic" + tg).c_str(), a.inj.data(), a2.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w7 prefill r_inv deterministic" + tg).c_str(), a.rinv.data(), a2.rinv.data(), a.rinv.size() * 4u);
        // Vacuity: the W7 kernels really ran (rsqrtf r_inv / permuted K / one fmaf per half => rounding-level differences somewhere).
        CHECK(std::memcmp(a.x.data(), b.x.data(), a.x.size() * 2u) != 0 ||
              std::memcmp(a.xm.data(), b.xm.data(), a.xm.size() * 2u) != 0 ||
              std::memcmp(a.rinv.data(), b.rinv.data(), a.rinv.size() * 4u) != 0 ||
              std::memcmp(a.inj.data(), b.inj.data(), a.inj.size() * 4u) != 0);

        const auto   xa = to_f(a.x), xb = to_f(b.x), xma = to_f(a.xm), xmb = to_f(b.xm);
        const double r_x    = rel_l2(xa.data(), xb.data(), xa.size());
        const double r_xm   = rel_l2(xma.data(), xmb.data(), xma.size());
        const double r_inj  = rel_l2(a.inj.data(), b.inj.data(), a.inj.size());
        const double r_rinv = rel_l2(a.rinv.data(), b.rinv.data(), a.rinv.size());
        const double rx7 = rel_x(a.x, xr, rows), rm7 = rel_x(a.xm, xr, rows);
        const double rx6 = rel_x(b.x, xr, rows);
        std::printf("  hc prefill W7%s: W7 vs Wave 6 x=%.3e (max_abs %.3e) xm=%.3e (max_abs %.3e) inj=%.3e r_inv=%.3e | vs FP64 "
                    "(bf16-rounded) W7 x=%.3e xm=%.3e, Wave 6 x=%.3e\n",
                    tg.c_str(), r_x, max_abs_diff(xa, xb), r_xm, max_abs_diff(xma, xmb), r_inj, r_rinv, rx7, rm7, rx6);
        CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.rinv) == 0u);
        CHECK(r_x < 2e-3 && r_xm < 2e-3);
        CHECK(r_inj < 1e-5);
        CHECK(r_rinv < 1e-5);
        CHECK(rx7 < 1.5e-3 && rm7 < 1.5e-3);
    }

    // HipGraph capture + replay at T = 257 (W7 = 1) == eager.
    {
        const uint32_t T  = 257u;
        const auto     hF = rand_bf16(rg, size_t(T) * N, 1.5);
        auto           dh = dup(hF);
        const P16W2HcF eager = run_f(1, dh, T);
        auto           dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto           ws = dalloc(hc_class_f_workspace_bytes(T));
        std::unique_ptr<HipGraphExec> exec;
        pin_prefill(1);
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        unpin_prefill();
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFF, uint64_t(T) * HC * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto        gx = dl<uint16_t>(dx.view(), size_t(T) * H), gxm = dl<uint16_t>(dxm.view(), size_t(T) * H);
                const auto        gi = dl<float>(dinj.view(), size_t(T) * HC);
                const std::string rt = " T=257 replay " + std::to_string(rep);
                check_bits(("p16w7 prefill graph x" + rt).c_str(), gx.data(), eager.x.data(), eager.x.size() * 2u);
                check_bits(("p16w7 prefill graph xm" + rt).c_str(), gxm.data(), eager.xm.data(), eager.xm.size() * 2u);
                check_bits(("p16w7 prefill graph inj" + rt).c_str(), gi.data(), eager.inj.data(), eager.inj.size() * 4u);
            }
        }
    }

    // ======================================================================== Part B: HC_MT_WMMA
    hc_set_mt_wmma_override_for_test(0);
    CHECK(!q4_hc_mt_wmma_enabled());
    hc_set_mt_wmma_override_for_test(1);
    CHECK(q4_hc_mt_wmma_enabled());
    hc_set_mt_wmma_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_MT_WMMA") == nullptr) CHECK(!q4_hc_mt_wmma_enabled());

    // Shipped-default SIMT dispatch for everything except the knob under test (mode-0, shadow path, MT_OPT / MT8 / MT_WIDE on).
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(1);
    hc_set_mt_wide_override_for_test(1);

    const uint32_t Tmax = 16u, Tfb = 17u;
    const auto     hall = rand_bf16(rg, size_t(Tfb) * N, 1.5);
    auto           dh   = dup(hall);
    const auto     hv   = [&](uint32_t t0, uint32_t T) { return dh.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    const auto run_read = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut o;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    // launch_hc_norm_w32_x + launch_hc_read_from_hn over a 0xFF-poisoned workspace (no done slice / scratch may be assumed).
    const auto run_rfh = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut     o;
        auto           dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hview, ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };
    // Rows [t0, t0 + T) of hall / y / inj: fused launch_hc_write_read (fused = true) or launch_hc_write + launch_hc_read (false).
    const auto run_wr = [&](uint32_t t0, uint32_t T, bool ybf, bool fused) {
        P15W2HcOut                  o;
        const std::vector<uint16_t> h0(hall.begin() + ptrdiff_t(size_t(t0) * N), hall.begin() + ptrdiff_t(size_t(t0 + T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yb_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yf_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC),
                                        inj_all.begin() + ptrdiff_t(size_t(t0 + T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const DeviceView yv = ybf ? dyb.view() : dyf.view();
        const Q4DType    yt = ybf ? Q4DType::BF16 : Q4DType::F32;
        if (fused) {
            CHECK(hc_write_read_supported(hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        } else {
            CHECK_OK(launch_hc_write(*gpu.st, dhh.view(), yv, yt, dinj.view(), T));
            CHECK_OK(launch_hc_read(*gpu.st, hw, dhh.view(), dx.view(), dinj.view(), ws.view(), T));
        }
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);  // post-write residual h
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };
    const auto same = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w7 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w7 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p16w7 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w7 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
        check_bits(("p16w7 hc hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };
    const auto same_rfh = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w7 hc read_from_hn x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w7 hc read_from_hn inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w7 hc read_from_hn dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
    };
    const auto same_wr = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows) {
        check_bits(("p16w7 hc_write_read h" + tag).c_str(), a.xm.data(), b.xm.data(), rows * N * 2u);
        check_bits(("p16w7 hc_write_read x" + tag).c_str(), a.x.data(), b.x.data(), rows * H * 2u);
        check_bits(("p16w7 hc_write_read inj" + tag).c_str(), a.inj.data(), b.inj.data(), rows * HC * 4u);
        check_bits(("p16w7 hc_write_read dws" + tag).c_str(), a.dws.data(), b.dws.data(), rows * LR * 4u);
    };

    // ---- B1: M = 1..4 are untouched (SIMT): MT_WMMA = 1 vs 0 0-bit-diff over read / mixer / read_from_hn / write_read (BF16, F32 y) ----
    for (const uint32_t T : {1u, 2u, 3u, 4u}) {
        const std::string tg = " M=" + std::to_string(T) + " MT_WMMA=1 vs 0";
        hc_set_mt_wmma_override_for_test(1);
        const P15W2HcOut a = run_read(hv(0u, T), T), fa = run_rfh(hv(0u, T), T);
        const P15W2HcOut wab = run_wr(0u, T, true, true), waf = run_wr(0u, T, false, true);
        hc_set_mt_wmma_override_for_test(0);
        const P15W2HcOut b = run_read(hv(0u, T), T), fb = run_rfh(hv(0u, T), T);
        const P15W2HcOut wbb = run_wr(0u, T, true, true), wbf = run_wr(0u, T, false, true);
        same(tg, a, b, T, 0u);
        same_rfh(tg, fa, fb, T, 0u);
        same_wr(tg + " y=BF16", wab, wbb, T);
        same_wr(tg + " y=F32", waf, wbf, T);
    }

    // ---- B2: M = 5, 8, 12, 16: MT_WMMA = 1 vs the SIMT path and FP64 ----
    for (const uint32_t T : {5u, 8u, 12u, 16u}) {
        const std::string tg = " M=" + std::to_string(T);
        hc_set_mt_wmma_override_for_test(1);
        const P15W2HcOut a  = run_read(hv(0u, T), T);
        const P15W2HcOut a2 = run_read(hv(0u, T), T);
        const P15W2HcOut fa = run_rfh(hv(0u, T), T);
        const P15W2HcOut wab = run_wr(0u, T, true, true), waf = run_wr(0u, T, false, true);   // fused write + read
        const P15W2HcOut uab = run_wr(0u, T, true, false), uaf = run_wr(0u, T, false, false);  // write + read
        hc_set_mt_wmma_override_for_test(0);
        const P15W2HcOut b = run_read(hv(0u, T), T);
        hc_set_mt_wmma_override_for_test(-1);

        same(tg + " MT_WMMA=1 deterministic", a, a2, T, 0u);
        // Vacuity: the WMMA sequence really ran (FP32 reassociation vs the SIMT order => dws differs somewhere).
        CHECK(std::memcmp(a.dws.data(), b.dws.data(), a.dws.size() * 4u) != 0);
        const double r_dws = rel_l2(a.dws.data(), b.dws.data(), a.dws.size());
        const double m_dws = max_abs_diff(a.dws, b.dws);
        const auto   xa = to_f(a.x), xb = to_f(b.x), xma = to_f(a.xm), xmb = to_f(b.xm);
        const double r_x = rel_l2(xa.data(), xb.data(), xa.size()), r_xm = rel_l2(xma.data(), xmb.data(), xma.size());
        std::vector<uint16_t> hsub(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N));
        std::vector<double>   xr, injr;
        hc_reference(T, H, HC, LR, hsub, nwd, wdq, wuq, wif, xr, injr);  // FP64 over the dequantized INT8 shadows
        Acc av0(("p16w7 hc x vs MT_WMMA=0" + tg).c_str()), avm0(("p16w7 hc xm vs MT_WMMA=0" + tg).c_str());
        Acc ar(("p16w7 hc x vs FP64" + tg).c_str()), arm(("p16w7 hc xm vs FP64" + tg).c_str());
        for (size_t i = 0; i < size_t(T) * H; ++i) {
            av0.bf(a.x[i], static_cast<double>(xb[i]), i, 2e-3, 1);
            avm0.bf(a.xm[i], static_cast<double>(xmb[i]), i, 2e-3, 1);
            ar.bf(a.x[i], xr[i], i, 2e-3, 2);
            arm.bf(a.xm[i], xr[i], i, 2e-3, 2);
        }
        av0.finish();
        avm0.finish();
        ar.finish();
        arm.finish();
        const double rx64 = rel_x(a.x, xr, T), rm64 = rel_x(a.xm, xr, T);
        std::printf("  hc MT_WMMA%s: dws rel_l2=%.3e max_abs=%.3e | x vs SIMT=%.3e xm=%.3e | vs FP64(i8-deq, bf16-rounded) x=%.3e "
                    "xm=%.3e\n",
                    tg.c_str(), r_dws, m_dws, r_x, r_xm, rx64, rm64);
        CHECK(r_dws < 5e-5 && m_dws < 1e-4);
        check_bits(("p16w7 hc inj vs MT_WMMA=0 (0-bit-diff)" + tg).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        CHECK(r_x < 2e-3 && r_xm < 2e-3);
        CHECK(rx64 < 2e-3 && rm64 < 2e-3);
        CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.dws) == 0u);
        // launch_hc_norm_w32_x + launch_hc_read_from_hn (poisoned workspace) == launch_hc_read.
        same_rfh(tg + " vs hc_read", fa, a, T, 0u);
        // Fused write + read == write + read (BF16 / F32 y): h, x, inj, dws.
        same_wr(tg + " y=BF16 fused vs unfused", wab, uab, T);
        same_wr(tg + " y=F32 fused vs unfused", waf, uaf, T);
        CHECK(nf16(wab.x) == 0u && nf16(waf.x) == 0u && nf32(wab.inj) == 0u && nf32(waf.inj) == 0u);
    }

    // ---- B3: rows_exact across M = 5, 8, 16 under MT_WMMA = 1: prefixes and mid-stream slices ----
    hc_set_mt_wmma_override_for_test(1);
    {
        const P15W2HcOut o5  = run_read(hv(0u, 5u), 5u);
        const P15W2HcOut o8  = run_read(hv(0u, 8u), 8u);
        const P15W2HcOut o16 = run_read(hv(0u, 16u), 16u);
        same(" M=5 vs M=16 prefix", o5, o16, 5u, 0u);
        same(" M=8 vs M=16 prefix", o8, o16, 8u, 0u);
        same(" M=5 vs M=8 prefix", o5, o8, 5u, 0u);
        const P15W2HcOut m5 = run_read(hv(3u, 5u), 5u);  // rows [3, 8) of the M = 16 launch
        const P15W2HcOut m8 = run_read(hv(8u, 8u), 8u);  // rows [8, 16)
        same(" M=5 @3 vs M=16 rows", m5, o16, 5u, 3u);
        same(" M=8 @8 vs M=16 rows", m8, o16, 8u, 8u);
    }

    // ---- B4: M = 17 falls back to the SIMT path: MT_WMMA = 1 vs 0 0-bit-diff ----
    {
        hc_set_mt_wmma_override_for_test(1);
        const P15W2HcOut a = run_read(hv(0u, Tfb), Tfb);
        hc_set_mt_wmma_override_for_test(0);
        const P15W2HcOut b = run_read(hv(0u, Tfb), Tfb);
        same(" M=17 MT_WMMA=1 vs 0 (fallback)", a, b, Tfb, 0u);
    }

    // ---- B5: HipGraph capture + replay at M = 8 (launch_hc_read + launch_hc_mixer) == eager ----
    {
        const uint32_t T = 8u;
        hc_set_mt_wmma_override_for_test(1);
        const P15W2HcOut eager = run_read(hv(0u, T), T);
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        const DeviceView hview = hv(0u, T);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFF, uint64_t(T) * HC * 4u));
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto        gx = dl<uint16_t>(dx.view(), size_t(T) * H), gxm = dl<uint16_t>(dxm.view(), size_t(T) * H);
                const auto        gi = dl<float>(dinj.view(), size_t(T) * HC);
                const std::string rt = " M=8 replay " + std::to_string(rep);
                check_bits(("p16w7 hc graph x" + rt).c_str(), gx.data(), eager.x.data(), eager.x.size() * 2u);
                check_bits(("p16w7 hc graph xm" + rt).c_str(), gxm.data(), eager.xm.data(), eager.xm.size() * 2u);
                check_bits(("p16w7 hc graph inj" + rt).c_str(), gi.data(), eager.inj.data(), eager.inj.size() * 4u);
            }
        }
    }

    // Restore every pinned override.
    hc_set_mt_wmma_override_for_test(-1);
    hc_set_prefill_w7_override_for_test(-1);
    hc_set_mt_wide_override_for_test(-1);
    hc_set_mt_opt_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------ H. [P16-W8] mHC
// MAGNETO_Q4_HC_PREFILL_W8 (default 1; the W8 bm32 down<true, true> / up<true> kernels issue w_inj / h / norm_w late, see qwen4_mhc.hip)
// vs =0 (the Wave 7 kernels): same arithmetic => x, xm, inj, r_inv 0-bit-diff at T = 64, 128, 129 (tail block of 1 token), 256, 512;
// finite; rel_l2 vs the Wave 7 result < 1e-5 (and max_abs < 1e-3, both trivially 0 when bit-equal); FP64 rel_l2 < 1.5e-3 on
// min(T, 128) rows; determinism; vacuity (the fused W7 / W8 result differs from the Wave 6 pair in at least one bit, i.e. the fused
// kernels really ran); T = 1, 8, 16 (decode launch_hc_read, [9c] rows_exact path) and T = 16, 63 (launch_hc_read_f below the
// fused minimum) unaffected (0-bit-diff W8 = 1 vs 0); MAGNETO_Q4_HC_MT_WMMA default 0; knob + override. W8 nests under W7: W7 = 0 with
// W8 = 1 is the Wave 6 pair (0-bit-diff vs W7 = 0, W8 = 0).
// This block sits inside the including TU's anonymous namespace, which the W8 hooks cannot be declared in (external functions of
// magneto::qwen4): close it, declare them, reopen it (same unnamed namespace).
} // namespace
namespace magneto::qwen4 {
void qwen4_hc_set_prefill_w8_override_for_test(int mode);  // qwen4_mhc.hip: MAGNETO_Q4_HC_PREFILL_W8 (-1 env / default, 0 off, else on)
bool q4_hc_prefill_w8_enabled() noexcept;                  // qwen4_mhc.hip
// [P16-W10] MAGNETO_Q4_HC_PREFILL_W10 / MAGNETO_Q4_HC_DEC_W10 (qwen4_mhc.hip; -1 env / default, 0 off, else on). An explicit prefill
// override (0 / 1) also lowers the fused minimum to 64 tokens; an explicit W8 = 0 override keeps the Wave 7 kernels reachable.
void qwen4_hc_set_prefill_w10_override_for_test(int mode);
bool q4_hc_prefill_w10_enabled() noexcept;
void qwen4_hc_set_dec_w10_override_for_test(int mode);
bool q4_hc_dec_w10_enabled() noexcept;
} // namespace magneto::qwen4
namespace {

void p16w8_mhc() {
    std::printf("[p16-w8] mHC prefill W8 (late w_inj / h / norm_w loads) vs W7 (bit-equal) / FP64; decode paths unaffected\n");
    Rng          rg(0x16B8ULL);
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
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto         nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);
    HipBlasLtContext& bl = gpu.dev->blaslt();

    // Knobs: W8 default on, override 0 / 1 / -1; MT_WMMA default off (rows_exact invariant of [9c]).
    qwen4_hc_set_prefill_w8_override_for_test(0);
    CHECK(!q4_hc_prefill_w8_enabled());
    qwen4_hc_set_prefill_w8_override_for_test(1);
    CHECK(q4_hc_prefill_w8_enabled());
    qwen4_hc_set_prefill_w8_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_W8") == nullptr) CHECK(q4_hc_prefill_w8_enabled());
    hc_set_mt_wmma_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_MT_WMMA") == nullptr) CHECK(!q4_hc_mt_wmma_enabled());

    const auto rel_x = [&](const std::vector<uint16_t>& g, const std::vector<double>& ref, size_t rows) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < rows * H; ++i) {
            const double rr = static_cast<double>(b2f(f2b(static_cast<float>(ref[i]))));
            const double gg = static_cast<double>(b2f(g[i]));
            num += (gg - rr) * (gg - rr);
            den += rr * rr;
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    const auto nf16 = [&](const std::vector<uint16_t>& v) {
        size_t n = 0;
        for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
        return n;
    };
    const auto nf32 = [&](const std::vector<float>& v) {
        size_t n = 0;
        for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
        return n;
    };
    const auto to_f = [&](const std::vector<uint16_t>& v) {
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = b2f(v[i]);
        return f;
    };
    const auto max_abs_diff = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };

    // ONE read + mixer pair with every other prefill knob pinned (1PASS = 0, UP_BM64 = 1, f16 WMMA forced) and the given W7 / W8 modes.
    const auto run_f = [&](int w7, int w8, const DeviceBuffer& dh, uint32_t T) {
        P16W2HcF o;
        auto     dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto     ws = dalloc(hc_class_f_workspace_bytes(T));
        hc_set_prefill_1pass_override_for_test(0);
        hc_set_up_bm64_override_for_test(1);
        hc_set_f16_wmma_override_for_test(1);
        hc_set_prefill_w7_override_for_test(w7);
        qwen4_hc_set_prefill_w8_override_for_test(w8);
        qwen4_hc_set_prefill_w10_override_for_test(0);  // [P16-W10] this section compares the bm32 W8 against the bm32 W7
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        sync();
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T));
        sync();
        qwen4_hc_set_prefill_w10_override_for_test(-1);
        qwen4_hc_set_prefill_w8_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_prefill_1pass_override_for_test(-1);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };

    for (const uint32_t T : {64u, 128u, 129u, 256u, 512u}) {
        const std::string tg   = " T=" + std::to_string(T);
        const auto        hF   = rand_bf16(rg, size_t(T) * N, 1.5);
        auto              dh   = dup(hF);
        const size_t      rows = std::min<size_t>(T, 128u);
        std::vector<uint16_t> hsub(hF.begin(), hF.begin() + ptrdiff_t(rows * N));
        std::vector<double>   xr, injr;
        hc_reference(rows, H, HC, LR, hsub, nwd, wdf, wuf, wif, xr, injr);

        const P16W2HcF a  = run_f(1, 1, dh, T);  // W7 + W8
        const P16W2HcF a2 = run_f(1, 1, dh, T);
        const P16W2HcF b  = run_f(1, 0, dh, T);  // W7 only
        const P16W2HcF c  = run_f(0, 1, dh, T);  // Wave 6 pair (W8 nests under W7)
        const P16W2HcF c0 = run_f(0, 0, dh, T);  // Wave 6 pair
        check_bits(("p16w8 prefill x deterministic" + tg).c_str(), a.x.data(), a2.x.data(), a.x.size() * 2u);
        check_bits(("p16w8 prefill xm deterministic" + tg).c_str(), a.xm.data(), a2.xm.data(), a.xm.size() * 2u);
        check_bits(("p16w8 prefill inj deterministic" + tg).c_str(), a.inj.data(), a2.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w8 prefill r_inv deterministic" + tg).c_str(), a.rinv.data(), a2.rinv.data(), a.rinv.size() * 4u);
        // W8 reorders loads only: 0-bit-diff against the Wave 7 kernels.
        check_bits(("p16w8 prefill x W8 vs W7" + tg).c_str(), a.x.data(), b.x.data(), a.x.size() * 2u);
        check_bits(("p16w8 prefill xm W8 vs W7" + tg).c_str(), a.xm.data(), b.xm.data(), a.xm.size() * 2u);
        check_bits(("p16w8 prefill inj W8 vs W7" + tg).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w8 prefill r_inv W8 vs W7" + tg).c_str(), a.rinv.data(), b.rinv.data(), a.rinv.size() * 4u);
        // W7 = 0 ignores W8: the Wave 6 pair either way.
        check_bits(("p16w8 prefill x W7=0 W8 ignored" + tg).c_str(), c.x.data(), c0.x.data(), c.x.size() * 2u);
        check_bits(("p16w8 prefill xm W7=0 W8 ignored" + tg).c_str(), c.xm.data(), c0.xm.data(), c.xm.size() * 2u);
        check_bits(("p16w8 prefill inj W7=0 W8 ignored" + tg).c_str(), c.inj.data(), c0.inj.data(), c.inj.size() * 4u);
        // Vacuity: the fused W7 / W8 kernels (rsqrtf r_inv, permuted K, one fmaf per half) differ from the Wave 6 pair somewhere.
        CHECK(std::memcmp(a.x.data(), c0.x.data(), a.x.size() * 2u) != 0 ||
              std::memcmp(a.xm.data(), c0.xm.data(), a.xm.size() * 2u) != 0 ||
              std::memcmp(a.rinv.data(), c0.rinv.data(), a.rinv.size() * 4u) != 0 ||
              std::memcmp(a.inj.data(), c0.inj.data(), a.inj.size() * 4u) != 0);

        const auto   xa = to_f(a.x), xb = to_f(b.x), xma = to_f(a.xm), xmb = to_f(b.xm);
        const double r_x = rel_l2(xa.data(), xb.data(), xa.size()), r_xm = rel_l2(xma.data(), xmb.data(), xma.size());
        const double r_inj = rel_l2(a.inj.data(), b.inj.data(), a.inj.size());
        const double r_rinv = rel_l2(a.rinv.data(), b.rinv.data(), a.rinv.size());
        const double rx8 = rel_x(a.x, xr, rows), rm8 = rel_x(a.xm, xr, rows);
        std::printf("  hc prefill W8%s: W8 vs W7 x=%.3e (max_abs %.3e) xm=%.3e (max_abs %.3e) inj=%.3e r_inv=%.3e | vs FP64 "
                    "(bf16-rounded) W8 x=%.3e xm=%.3e\n",
                    tg.c_str(), r_x, max_abs_diff(xa, xb), r_xm, max_abs_diff(xma, xmb), r_inj, r_rinv, rx8, rm8);
        CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.rinv) == 0u);
        CHECK(r_x < 1e-5 && r_xm < 1e-5 && r_inj < 1e-5 && r_rinv < 1e-5);
        CHECK(max_abs_diff(xa, xb) < 1e-3 && max_abs_diff(xma, xmb) < 1e-3);
        CHECK(rx8 < 1.5e-3 && rm8 < 1.5e-3);
    }

    // Below the fused minimum / decode: W8 = 1 vs 0 never reaches a W8 kernel (T < 64): 0-bit-diff on launch_hc_read_f (hipBLASLt
    // route for T >= 9, i.e. 16, 63) and on the decode launch_hc_read / launch_hc_mixer ([9c] rows_exact for T <= 16).
    for (const uint32_t T : {1u, 8u, 16u, 63u}) {
        const std::string tg = " T=" + std::to_string(T);
        const auto        hF = rand_bf16(rg, size_t(T) * N, 1.5);
        auto              dh = dup(hF);
        if (T >= 9u) {
            const P16W2HcF a = run_f(1, 1, dh, T);
            const P16W2HcF b = run_f(1, 0, dh, T);
            check_bits(("p16w8 T<64 read_f x W8 vs W7" + tg).c_str(), a.x.data(), b.x.data(), a.x.size() * 2u);
            check_bits(("p16w8 T<64 read_f xm W8 vs W7" + tg).c_str(), a.xm.data(), b.xm.data(), a.xm.size() * 2u);
            check_bits(("p16w8 T<64 read_f inj W8 vs W7" + tg).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        }
        if (T <= 16u) {
            const auto run_dec = [&](int w8) {
                P15W2HcOut o;
                auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
                auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
                qwen4_hc_set_prefill_w8_override_for_test(w8);
                CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
                sync();
                CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dxm.view(), ws.view(), T));
                sync();
                qwen4_hc_set_prefill_w8_override_for_test(-1);
                o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
                o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
                o.inj = dl<float>(dinj.view(), size_t(T) * HC);
                return o;
            };
            const P15W2HcOut da = run_dec(1);
            const P15W2HcOut db = run_dec(0);
            check_bits(("p16w8 decode x W8 vs W7" + tg).c_str(), da.x.data(), db.x.data(), da.x.size() * 2u);
            check_bits(("p16w8 decode xm W8 vs W7" + tg).c_str(), da.xm.data(), db.xm.data(), da.xm.size() * 2u);
            check_bits(("p16w8 decode inj W8 vs W7" + tg).c_str(), da.inj.data(), db.inj.data(), da.inj.size() * 4u);
        }
    }
    qwen4_hc_set_prefill_w8_override_for_test(-1);
    hc_set_prefill_w7_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------ I. [P16-W10] mHC
// Part A: MAGNETO_Q4_HC_PREFILL_W10 (k_hc_norm_down_wmma_f16_bm64_w10 + k_hc_up_mix_wmma_f16_bm64_w10, BM = 64) vs =0 (the W8 bm32 pair):
// the same arithmetic => x (launch_hc_read_f, w_inj), xm (launch_hc_mixer_f, no w_inj), inj and the workspace r_inv / dws of BOTH launches
// 0-bit-diff at T = 64, 95 (3-tile tail 31), 121 (4-tile tail 57), 128, 257 (1-token tail), 1024, and at T = 63 (below the fused minimum:
// never reaches W10); lowrank = 128 (one staged half) and 208 (partial 64-wide chunk) 0-bit-diff at T = 128, 257; finite; determinism;
// FP64 rel_l2 < 1.5e-3 on min(T, 128) rows; rel_l2 vs the Wave 6 pair < 2e-3 (vacuity: the fused kernels differ from it in >= 1 bit);
// HipGraph capture + replay at T = 257 == eager.
// Part B: MAGNETO_Q4_HC_DEC_W10 (down: wide_vec16<4u> at T <= 8; up + mix: rd16_vec16_w10) vs =0 (Wave 6 dispatch): launch_hc_read /
// launch_hc_mixer (x, xm, inj, d, hn), launch_hc_norm_w32_x + launch_hc_read_from_hn and launch_hc_write_read (BF16 / F32 y) 0-bit-diff at
// T = 1, 4, 5, 7, 8, 9, 12, 15, 16 under MT8 = 1 and 0; rows_exact (T = 1 row t == row t of the T-token launch); HipGraph capture + replay
// of launch_hc_write_read + launch_hc_mixer at T = 8 == eager.
struct P16W10F {
    std::vector<uint16_t> x, xm;
    std::vector<float>    inj, rinv, dws, rinv_m, dws_m;
};

void p16w10_mhc() {
    std::printf("[p16-w10] mHC prefill BM = 64 (W10) vs W8 bm32 (bit-equal) / FP64; decode DEC_W10 vs Wave 6 (bit-equal)\n");
    // Every override this section touches is back on env / default on ANY exit of the function.
    struct OverrideGuard {
        ~OverrideGuard() {
            qwen4_hc_set_prefill_w10_override_for_test(-1);
            qwen4_hc_set_dec_w10_override_for_test(-1);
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
    } override_guard;
    Rng          rg(0x16C10ULL);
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
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto         nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);
    HipBlasLtContext& bl = gpu.dev->blaslt();

    // Knobs: both default on, override 0 / 1 / -1.
    qwen4_hc_set_prefill_w10_override_for_test(0);
    CHECK(!q4_hc_prefill_w10_enabled());
    qwen4_hc_set_prefill_w10_override_for_test(1);
    CHECK(q4_hc_prefill_w10_enabled());
    qwen4_hc_set_prefill_w10_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_PREFILL_W10") == nullptr) CHECK(q4_hc_prefill_w10_enabled());
    qwen4_hc_set_dec_w10_override_for_test(0);
    CHECK(!q4_hc_dec_w10_enabled());
    qwen4_hc_set_dec_w10_override_for_test(1);
    CHECK(q4_hc_dec_w10_enabled());
    qwen4_hc_set_dec_w10_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_DEC_W10") == nullptr) CHECK(q4_hc_dec_w10_enabled());

    const auto rel_x = [&](const std::vector<uint16_t>& g, const std::vector<double>& ref, size_t rows) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < rows * H; ++i) {
            const double rr = static_cast<double>(b2f(f2b(static_cast<float>(ref[i]))));
            const double gg = static_cast<double>(b2f(g[i]));
            num += (gg - rr) * (gg - rr);
            den += rr * rr;
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    const auto nf16 = [&](const std::vector<uint16_t>& v) {
        size_t n = 0;
        for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
        return n;
    };
    const auto nf32 = [&](const std::vector<float>& v) {
        size_t n = 0;
        for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
        return n;
    };
    const auto to_f = [&](const std::vector<uint16_t>& v) {
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = b2f(v[i]);
        return f;
    };

    // ======================================================================== Part A: PREFILL_W10
    // ONE read + mixer pair (0xFF-poisoned workspace before each launch) with every other prefill knob pinned: 1PASS = 0, UP_BM64 = 1,
    // f16 WMMA forced, W8 = 1; w7 = 0 is the Wave 6 pair; w10 = 1 / 0 selects the bm64 W10 / the W8 bm32 pair.
    const auto pin_prefill = [&](int w7, int w10) {
        hc_set_prefill_1pass_override_for_test(0);
        hc_set_up_bm64_override_for_test(1);
        hc_set_f16_wmma_override_for_test(1);
        hc_set_prefill_w7_override_for_test(w7);
        qwen4_hc_set_prefill_w8_override_for_test(1);
        qwen4_hc_set_prefill_w10_override_for_test(w10);
    };
    const auto unpin_prefill = [&]() {
        qwen4_hc_set_prefill_w10_override_for_test(-1);
        qwen4_hc_set_prefill_w8_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_prefill_1pass_override_for_test(-1);
    };
    const auto run_f = [&](const HcWeights& w, uint32_t lr, int w7, int w10, const DeviceBuffer& dh, uint32_t T) {
        P16W10F        o;
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        const uint64_t rb  = q4_align256(uint64_t(T) * 4u * sizeof(float));
        auto           dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto           ws = dalloc(wsb);
        pin_prefill(w7, w10);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, w, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        sync();
        o.rinv = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        o.dws  = dl<float>(ws.view(rb, uint64_t(T) * lr * 4u), size_t(T) * lr);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, w, dh.view(), dxm.view(), ws.view(), T));
        sync();
        o.rinv_m = dl<float>(ws.view(0, uint64_t(T) * 4u * 4u), size_t(T) * 4u);
        o.dws_m  = dl<float>(ws.view(rb, uint64_t(T) * lr * 4u), size_t(T) * lr);
        unpin_prefill();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto same_f = [&](const std::string& tag, const P16W10F& a, const P16W10F& b) {
        check_bits(("p16w10 prefill x" + tag).c_str(), a.x.data(), b.x.data(), a.x.size() * 2u);
        check_bits(("p16w10 prefill xm" + tag).c_str(), a.xm.data(), b.xm.data(), a.xm.size() * 2u);
        check_bits(("p16w10 prefill inj" + tag).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
        check_bits(("p16w10 prefill r_inv" + tag).c_str(), a.rinv.data(), b.rinv.data(), a.rinv.size() * 4u);
        check_bits(("p16w10 prefill dws" + tag).c_str(), a.dws.data(), b.dws.data(), a.dws.size() * 4u);
        check_bits(("p16w10 prefill r_inv (mixer)" + tag).c_str(), a.rinv_m.data(), b.rinv_m.data(), a.rinv_m.size() * 4u);
        check_bits(("p16w10 prefill dws (mixer)" + tag).c_str(), a.dws_m.data(), b.dws_m.data(), a.dws_m.size() * 4u);
    };

    for (const uint32_t T : {64u, 95u, 121u, 128u, 257u, 1024u}) {
        const std::string tg   = " T=" + std::to_string(T);
        const auto        hF   = rand_bf16(rg, size_t(T) * N, 1.5);
        auto              dh   = dup(hF);
        const size_t      rows = std::min<size_t>(T, 128u);
        std::vector<uint16_t> hsub(hF.begin(), hF.begin() + ptrdiff_t(rows * N));
        std::vector<double>   xr, injr;
        hc_reference(rows, H, HC, LR, hsub, nwd, wdf, wuf, wif, xr, injr);

        const P16W10F a  = run_f(hw, uint32_t(LR), 1, 1, dh, T);  // W10 (bm64)
        const P16W10F a2 = run_f(hw, uint32_t(LR), 1, 1, dh, T);
        const P16W10F b  = run_f(hw, uint32_t(LR), 1, 0, dh, T);  // W8 (bm32)
        const P16W10F c  = run_f(hw, uint32_t(LR), 0, -1, dh, T);  // Wave 6 pair
        same_f(" W10 deterministic" + tg, a, a2);
        same_f(" W10 vs W8" + tg, a, b);
        CHECK(std::memcmp(a.x.data(), c.x.data(), a.x.size() * 2u) != 0 ||
              std::memcmp(a.xm.data(), c.xm.data(), a.xm.size() * 2u) != 0 ||
              std::memcmp(a.rinv.data(), c.rinv.data(), a.rinv.size() * 4u) != 0 ||
              std::memcmp(a.inj.data(), c.inj.data(), a.inj.size() * 4u) != 0);

        const auto   xa = to_f(a.x), xc = to_f(c.x), xma = to_f(a.xm), xmc = to_f(c.xm);
        const double r_x = rel_l2(xa.data(), xc.data(), xa.size()), r_xm = rel_l2(xma.data(), xmc.data(), xma.size());
        const double r_inj = rel_l2(a.inj.data(), c.inj.data(), a.inj.size());
        const double r_rinv = rel_l2(a.rinv.data(), c.rinv.data(), a.rinv.size());
        const double rx10 = rel_x(a.x, xr, rows), rm10 = rel_x(a.xm, xr, rows);
        std::printf("  hc prefill W10%s: vs Wave 6 x=%.3e xm=%.3e inj=%.3e r_inv=%.3e | vs FP64 (bf16-rounded) x=%.3e xm=%.3e\n",
                    tg.c_str(), r_x, r_xm, r_inj, r_rinv, rx10, rm10);
        CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.rinv) == 0u && nf32(a.dws) == 0u &&
              nf32(a.rinv_m) == 0u && nf32(a.dws_m) == 0u);
        CHECK(r_x < 2e-3 && r_xm < 2e-3 && r_inj < 1e-5 && r_rinv < 1e-5);
        CHECK(rx10 < 1.5e-3 && rm10 < 1.5e-3);
    }

    // T = 63: below the fused minimum even with an explicit override (64): W10 = 1 vs 0 never reaches a W10 kernel.
    {
        const uint32_t T  = 63u;
        const auto     hF = rand_bf16(rg, size_t(T) * N, 1.5);
        auto           dh = dup(hF);
        const P16W10F  a  = run_f(hw, uint32_t(LR), 1, 1, dh, T);
        const P16W10F  b  = run_f(hw, uint32_t(LR), 1, 0, dh, T);
        same_f(" W10 vs W8 fallback T=63", a, b);
        CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u);
    }

    // Other low ranks: 128 (only the first staged 128-column half) and 208 (a 64-wide chunk cut at 16 columns).
    for (const uint32_t lr : {128u, 208u}) {
        const auto wd2 = rand_bf16(rg, size_t(lr) * N, 3.0 / std::sqrt(static_cast<double>(N)));
        const auto wu2 = rand_bf16(rg, N * size_t(lr), 3.0 / std::sqrt(static_cast<double>(lr)));
        auto       dwd2 = dup(wd2), dwu2 = dup(wu2);
        const HcWeights hw2{dnw.view(), dwd2.view(), dwu2.view(), dwi.view(), DeviceView{}, DeviceView{}, DeviceView{},
                            DeviceView{}, uint32_t(H), uint32_t(HC), lr};
        for (const uint32_t T : {128u, 257u}) {
            const std::string tg = " lowrank=" + std::to_string(lr) + " T=" + std::to_string(T);
            const auto        hF = rand_bf16(rg, size_t(T) * N, 1.5);
            auto              dh = dup(hF);
            const P16W10F     a  = run_f(hw2, lr, 1, 1, dh, T);
            const P16W10F     b  = run_f(hw2, lr, 1, 0, dh, T);
            same_f(" W10 vs W8" + tg, a, b);
            CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.dws) == 0u && nf32(a.dws_m) == 0u);
        }
    }

    // HipGraph capture + replay at T = 257 (W10 = 1) == eager.
    {
        const uint32_t T  = 257u;
        const auto     hF = rand_bf16(rg, size_t(T) * N, 1.5);
        auto           dh = dup(hF);
        const P16W10F  eager = run_f(hw, uint32_t(LR), 1, 1, dh, T);
        auto           dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto           ws = dalloc(hc_class_f_workspace_bytes(T));
        std::unique_ptr<HipGraphExec> exec;
        pin_prefill(1, 1);
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        unpin_prefill();
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
                CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFF, uint64_t(T) * HC * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto        gx = dl<uint16_t>(dx.view(), size_t(T) * H), gxm = dl<uint16_t>(dxm.view(), size_t(T) * H);
                const auto        gi = dl<float>(dinj.view(), size_t(T) * HC);
                const std::string rt = " T=257 replay " + std::to_string(rep);
                check_bits(("p16w10 prefill graph x" + rt).c_str(), gx.data(), eager.x.data(), eager.x.size() * 2u);
                check_bits(("p16w10 prefill graph xm" + rt).c_str(), gxm.data(), eager.xm.data(), eager.xm.size() * 2u);
                check_bits(("p16w10 prefill graph inj" + rt).c_str(), gi.data(), eager.inj.data(), eager.inj.size() * 4u);
            }
        }
    }

    // ======================================================================== Part B: DEC_W10
    // Shipped-default dispatch for everything except the knob under test (mode-0 SIMT vec16 mtile, shadow path, MT_OPT / MT8 / MT_WIDE
    // on, MT_WMMA off so T = 5..16 take the SIMT MT_WIDE kernels).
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
    CHECK(hc_mt_opt_enabled());

    const uint32_t Tmax = 16u;
    const auto     hall = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dhall = dup(hall);
    const auto     hv   = [&](uint32_t t0, uint32_t T) { return dhall.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    const auto run_read = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut o;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto run_rfh = [&](const DeviceView& hview, uint32_t T) {
        P15W2HcOut     o;
        auto           dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hview, ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        return o;
    };
    // launch_hc_write_read on rows [t0, t0 + T) of hall / y / inj (h, inj and x are fresh uploads every call: in-place launch).
    const auto run_wr = [&](uint32_t t0, uint32_t T, bool ybf) {
        P15W2HcOut                  o;
        const std::vector<uint16_t> h0(hall.begin() + ptrdiff_t(size_t(t0) * N), hall.begin() + ptrdiff_t(size_t(t0 + T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yb_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H),
                                        yf_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC),
                                        inj_all.begin() + ptrdiff_t(size_t(t0 + T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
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
    const auto same = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w10 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w10 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p16w10 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w10 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
        check_bits(("p16w10 hc hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };
    const auto same_rfh = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w10 hc read_from_hn x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w10 hc read_from_hn inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p16w10 hc read_from_hn dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
    };
    const auto same_wr = [&](const std::string& tag, const P15W2HcOut& a, const P15W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p16w10 hc_write_read h" + tag).c_str(), a.xm.data(), &b.xm[row0_b * N], rows * N * 2u);
        check_bits(("p16w10 hc_write_read x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p16w10 hc_write_read inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
    };

    // T = 1 reference rows (the T = 1 kernels do not depend on DEC_W10).
    qwen4_hc_set_dec_w10_override_for_test(1);
    std::vector<P15W2HcOut> one(Tmax);
    for (uint32_t t = 0u; t < Tmax; ++t) one[t] = run_read(hv(t, 1u), 1u);

    for (const int mt8 : {1, 0}) {
        hc_set_mt8_override_for_test(mt8);
        for (const uint32_t T : {1u, 4u, 5u, 7u, 8u, 9u, 12u, 15u, 16u}) {
            const std::string tg = " T=" + std::to_string(T) + " MT8=" + std::to_string(mt8) + " DEC_W10=1 vs 0";
            qwen4_hc_set_dec_w10_override_for_test(1);
            CHECK(q4_hc_dec_w10_enabled() && q4_hc_mt_wide_enabled() && hc_mt_opt_enabled());
            const P15W2HcOut a  = run_read(hv(0u, T), T);
            const P15W2HcOut fa = run_rfh(hv(0u, T), T);
            qwen4_hc_set_dec_w10_override_for_test(0);
            const P15W2HcOut b  = run_read(hv(0u, T), T);
            const P15W2HcOut fb = run_rfh(hv(0u, T), T);
            same(tg, a, b, T, 0u);
            same_rfh(tg, fa, fb, T, 0u);
            CHECK(nf16(a.x) == 0u && nf16(a.xm) == 0u && nf32(a.inj) == 0u && nf32(a.dws) == 0u);
            check_bits(("p16w10 hc read_from_hn x vs hc_read" + tg).c_str(), fa.x.data(), a.x.data(), a.x.size() * 2u);
            check_bits(("p16w10 hc read_from_hn inj vs hc_read" + tg).c_str(), fa.inj.data(), a.inj.data(),
                       a.inj.size() * 4u);

            // rows_exact under DEC_W10 = 1: T = 1 row t == row t of the T-token launch.
            for (const uint32_t t : {0u, T / 2u, T - 1u}) {
                same(" T=1 row " + std::to_string(t) + " vs T=" + std::to_string(T) + " MT8=" + std::to_string(mt8) +
                         " DEC_W10=1",
                     one[t], a, 1u, t);
            }

            // Fused write + read (write_norm_x -> down -> up + mix), BF16 and F32 y.
            for (const bool ybf : {true, false}) {
                const std::string wt = tg + (ybf ? " y=BF16" : " y=F32");
                qwen4_hc_set_dec_w10_override_for_test(1);
                const P15W2HcOut wa = run_wr(0u, T, ybf);
                qwen4_hc_set_dec_w10_override_for_test(0);
                const P15W2HcOut wb = run_wr(0u, T, ybf);
                same_wr(wt, wa, wb, T, 0u);
                if (mt8 == 1) {
                    qwen4_hc_set_dec_w10_override_for_test(1);
                    for (const uint32_t t : {0u, T - 1u}) {
                        const P15W2HcOut w1 = run_wr(t, 1u, ybf);
                        same_wr(" T=1 row " + std::to_string(t) + " vs T=" + std::to_string(T) + (ybf ? " y=BF16" : " y=F32") +
                                    " DEC_W10=1",
                                w1, wa, 1u, t);
                    }
                }
            }
        }
    }
    hc_set_mt8_override_for_test(1);
    qwen4_hc_set_dec_w10_override_for_test(1);

    // HipGraph capture + replay at T = 8 (launch_hc_write_read + launch_hc_mixer, DEC_W10 = 1) == eager. write_read updates h / inj in
    // place, so both are re-uploaded before every run.
    {
        const uint32_t              T = 8u;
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
        const auto seq = [&]() {
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), dyb.view(), Q4DType::BF16, dinj.view(), dx.view(),
                                          wsw.view(), T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhh.view(), dxm.view(), wsm.view(), T));
        };
        reset_in();
        CHECK(hc_write_read_supported(hw, dhh.view(), dyb.view(), Q4DType::BF16, dinj.view(), dx.view(), wsw.view(), T));
        seq();
        sync();
        const auto ex = dl<uint16_t>(dx.view(), size_t(T) * H), exm = dl<uint16_t>(dxm.view(), size_t(T) * H);
        const auto ei = dl<float>(dinj.view(), size_t(T) * HC);
        const auto eh = dl<uint16_t>(dhh.view(), size_t(T) * N);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        seq();
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                reset_in();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto        gx = dl<uint16_t>(dx.view(), size_t(T) * H), gxm = dl<uint16_t>(dxm.view(), size_t(T) * H);
                const auto        gi = dl<float>(dinj.view(), size_t(T) * HC);
                const auto        gh = dl<uint16_t>(dhh.view(), size_t(T) * N);
                const std::string rt = " M=8 replay " + std::to_string(rep);
                check_bits(("p16w10 hc graph x" + rt).c_str(), gx.data(), ex.data(), ex.size() * 2u);
                check_bits(("p16w10 hc graph xm" + rt).c_str(), gxm.data(), exm.data(), exm.size() * 2u);
                check_bits(("p16w10 hc graph inj" + rt).c_str(), gi.data(), ei.data(), ei.size() * 4u);
                check_bits(("p16w10 hc graph h" + rt).c_str(), gh.data(), eh.data(), eh.size() * 2u);
            }
        }
    }
}

void test_p15_w2_mhc_router_gdn() {
    std::printf("[p15-w2] exact-order router + fast top-k, mHC MT8 (fused norm + down), GDN fused mt step\n");
    p15w2_router();
    p15w2_mhc();
    p15w2_gdn();
    // Every override the P15 sections touched is back on env / default BEFORE the [P16-W2] sections (which assert the shipped
    // default dispatch); the P16 overrides are reset again at the end.
    q4_router_set_exact_fast_override_for_test(-1);
    q4_topk_set_fast_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
    hc_set_mt_opt_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
    gdn_set_fuse_conv_mt_override_for_test(-1);

    // [P16-W2] sections run on the shipped defaults.
    p16w2_router_topk_fused();
    p16w2_hc();
    p16w6_mhc();
    p16w7_mhc();
    p16w8_mhc();
    p16w10_mhc();
    // [P16-W6] / [P16-W7] / [P16-W8] / [P16-W10] every override the sections above touched is back on env / default.
    q4_router_set_topk_fused_override_for_test(-1);
    hc_set_prefill_w7_override_for_test(-1);
    qwen4_hc_set_prefill_w8_override_for_test(-1);
    qwen4_hc_set_prefill_w10_override_for_test(-1);
    qwen4_hc_set_dec_w10_override_for_test(-1);
    hc_set_mt_wmma_override_for_test(-1);
    hc_set_prefill_1pass_override_for_test(-1);
    hc_set_up_bm64_override_for_test(-1);
    hc_set_mt_wide_override_for_test(-1);
    hc_set_f16_wmma_override_for_test(-1);
    hc_set_i8_wmma_hilo_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
    hc_set_mt_opt_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
}
