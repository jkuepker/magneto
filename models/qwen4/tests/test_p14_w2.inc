// models/qwen4/tests/test_p14_w2.inc — [P14-W2] fast SIMT router + fast top-k, mHC (WMMA-exact opt-in modes 1 / 2 with
// fused p2 + exact activations, k_hc_down_x_i8_t1_vec16; [P14b] default mode 0 with the 4-row mt down / prefetching mt
// up), GQA split-K small-context pipeline + single-split direct output, [P14b] GDN qk-norm fused into the recurrent
// step, [P14b] vectorized GQA q/k norm + RoPE (BF16 / FP8 / INT8 KV).
//
// NOT a standalone TU: `#include "test_p14_w2.inc"` from test_qwen4_kernels_gpu.cpp INSIDE its anonymous namespace,
// AFTER the harness helpers it uses (`gpu`, `dalloc`, `dup`, `dl`, `upload_bytes`, `sync`, `CHECK`, `CHECK_OK`,
// `check_bits`, `check_close`, `Acc`, `Rng`, `rand_bf16`, `uni_bf16`, `dec`, `b2f`, `rel_l2`, `silu`, `sigm`,
// `make_batch`, `make_kv`, `KvDev`, `kv_dense`, `attn_ref_gqa`, `run_gqa_attn`, `AttnMode`, `row_slice`,
// `kernels::launch_dense_gemv_bf16`) and the `hc_set_*_override_for_test` prototypes at the top of that file (e.g. next
// to `#include "test_p13_w4.inc"`); then call `test_p14_w2();` from `main`. Zero HIP headers: everything goes through
// the frozen HAL and models/qwen4/kernels/qwen4_kernels.hpp.
//
// Asserts:
//   A. launch_q4_router_bf16_fast: max_abs < 1e-5 vs dense_gemv_bf16_p12_kernel (launch_dense_gemv_bf16, F32 out) and
//      rel_l2 vs FP64 for n in {256, 4, 36}; M = 1..16 prefix and rows alone bit-identical (rows_exact); argument
//      validation; MAGNETO_Q4_ROUTER_FAST knob + override; HipGraph replay with new device-side x == eager.
//   B. launch_q4_topk_softmax_fast: ids AND weights bit-identical to launch_moe_topk_softmax (k_router_topk) for random
//      rows, ties (all / 4-way / 10-way), a NaN logit, +inf, all -inf, half -inf, underflowing spreads and 1-ulp
//      neighbours, topk in {1, 2, 7, 8}, norm on / off, T = 12 and T = 37; argument validation.
//   C. mHC: MAGNETO_Q4_HC_WMMA_EXACT modes ([P14b] default 0 = off, opt-in 1 = all T, opt-in 2 = T >= 2 only).
//      C0 (default 0): T = 16 vs FP64; prefixes T = 2..13, T = 33 groups and rows alone (T = 1 kernels) 0-bit-diff vs
//      the k_hc_down_x_i8_vec16_mt<4> / k_hc_up_mix_x_i8_mt_vec16 rows; fused write + read T = 4 / 8 == rows alone;
//      hc_read timing mode 0 vs 2 (info). Opt-in: T = 16 vs FP64; T >= 2
//      prefixes / 16-token groups bit-identical; T = 1 (SIMT, mode 2) vs FP64; mode 1 T = 1 rows == WMMA T = 16 rows;
//      repeated / interleaved T and HipGraph replays bit-identical (self-resetting last-split counters); Class F-i8 ==
//      Class X; k_hc_down_x_i8_t1_vec16 (fused write + read, T = 1) 0-bit-diff vs k_hc_down_x_i8_vec16 (T = 4 rows)
//      and vs the unfused T = 1 pair.
//   D. GQA split-K: contexts 1..1024 (single split <= 256 written directly, multi-split via combine) vs the serial ref
//      and FP64, sparse([0..pos]) == dense bit for bit, mixed batch rows == T = 1 runs, nkv = 2 (ratio 4: idle waves),
//      HipGraph replay with device-side positions crossing the single / multi split boundary == eager; ctx = 128
//      timing printed (informational).
//   E. [P14b] launch_gdn_conv_only + launch_gdn_recurrent_step_from_conv 0-bit-diff (conv_out, conv records, recurrent
//      state records, o) vs launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step (256-WG and legacy kernels) for
//      T = 1, 2, 4, 8, 16, nv = 16 / 32, multi-sequence batches (zero-history + carried-state sequences); HipGraph replay
//      with fresh inputs == eager; MAGNETO_Q4_GDN_FUSE_QKNORM knob + override.
//   F. [P14b] vectorized launch_gqa_split_q_gate_rope for BF16 / FP8 / INT8 KV: q / BF16 K vs an FP32-angle FP64
//      reference within 1 BF16 ulp, gate and BF16 V exact, q / gate identical across the 3 modes, FP8 / INT8 scales
//      bit-exact and INT8 codes exact vs a host re-quantization of the BF16 K / raw V (FP8 within E4M3 rounding),
//      T = 1, 3, 8, 17 (1-wave and 8-wave workgroups) rows == T = 1 runs incl. the KV caches, slot -1 rows untouched,
//      nkv = 1 / 2, 16 B alignment validation.

// ------------------------------------------------------------------------------------------------ A. router
void p14w2_router() {
    std::printf("[p14-w2] fast SIMT split-K router (exact FP32 fmaf) vs dense_gemv_bf16_p12 + rows_exact\n");
    Rng            rg(0x14A2ULL);
    const uint32_t K = 2048u, Mmax = 16u;
    for (const uint32_t E : {256u, 4u, 36u}) {
        const auto        wv = rand_bf16(rg, size_t(E) * K, 0.02);
        const auto        xv = rand_bf16(rg, size_t(Mmax) * K, 1.0);
        auto              dw = dup(wv), dx = dup(xv);
        const std::string et = " n=" + std::to_string(E);
        const auto run_fast = [&](const DeviceView& xin, uint32_t m) {
            auto dy = dalloc(size_t(m) * E * 4u);
            CHECK_OK(launch_q4_router_bf16_fast(*gpu.st, xin, dw.view(), dy.view(), m, E, K));
            sync();
            return dl<float>(dy.view(), size_t(m) * E);
        };
        const auto y16 = run_fast(dx.view(), Mmax);

        // Oracle 1: dense_gemv_bf16_p12_kernel (the IEEE-strict SIMT GEMV, F32 out).
        auto                     dyr = dalloc(size_t(Mmax) * E * 4u);
        kernels::DenseGemvParams gp{};
        gp.num_rows = Mmax;
        gp.out_rows = E;
        gp.in_cols  = K;
        gp.flags    = 2u | 4u;  // fresh allocations are 16-B aligned
        kernels::launch_dense_gemv_bf16(gpu.st->native_handle(), dw.view().dev_ptr, dx.view().dev_ptr, nullptr,
                                        dyr.view().dev_ptr, true, gp);
        sync();
        const auto yr      = dl<float>(dyr.view(), size_t(Mmax) * E);
        double     max_abs = 0.0;
        for (size_t i = 0; i < y16.size(); ++i) {
            const double d = std::fabs(static_cast<double>(y16[i]) - static_cast<double>(yr[i]));
            max_abs        = std::isfinite(d) ? std::max(max_abs, d) : 1e30;
        }
        CHECK(max_abs < 1e-5);
        std::printf("  ok?  p14 router%s max_abs vs dense_gemv_bf16_p12 = %.3e (< 1e-5)\n", et.c_str(), max_abs);

        // Oracle 2: FP64.
        std::vector<double> ref(size_t(Mmax) * E, 0.0);
        for (uint32_t m = 0; m < Mmax; ++m) {
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(b2f(xv[size_t(m) * K + k])) * static_cast<double>(b2f(wv[size_t(e) * K + k]));
                }
                ref[size_t(m) * E + e] = acc;
            }
        }
        {
            Acc a(("p14 router vs FP64" + et).c_str());
            for (size_t i = 0; i < y16.size(); ++i) a.f32(y16[i], ref[i], i, 1e-5, 2e-5);
            a.finish();
            const double rl2 = rel_l2(y16.data(), ref.data(), y16.size());
            CHECK(rl2 <= 1e-5);
            std::printf("  ok   p14 router%s rel_l2 vs FP64 = %.3e\n", et.c_str(), rl2);
        }
        // rows_exact: every M = 1..16 prefix and single rows computed alone are bit-identical to the M = 16 run.
        for (uint32_t m = 1; m <= Mmax; ++m) {
            const auto ym = run_fast(dx.view(0, uint64_t(m) * K * 2u), m);
            check_bits(("p14 router" + et + " M=" + std::to_string(m) + " vs M=16 prefix").c_str(), ym.data(), y16.data(),
                       size_t(m) * E * 4u);
        }
        for (const uint32_t row : {0u, 7u, 15u}) {
            const auto y1 = run_fast(dx.view(uint64_t(row) * K * 2u, uint64_t(K) * 2u), 1u);
            check_bits(("p14 router" + et + " row " + std::to_string(row) + " alone vs M=16").c_str(), y1.data(),
                       &y16[size_t(row) * E], size_t(E) * 4u);
        }
    }

    // Argument validation (no launch happens).
    {
        const uint32_t E = 256u;
        auto           dw = dalloc(size_t(E) * K * 2u), dx = dalloc(size_t(Mmax) * K * 2u), dy = dalloc(size_t(Mmax) * E * 4u);
        CHECK(!launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 0u, E, K).ok());
        CHECK(!launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 17u, E, K).ok());
        CHECK(!launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 4u, 6u, K).ok());
        CHECK(!launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dy.view(), 4u, E, 1024u).ok());
        CHECK(!launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dy.view(0, 16u), 4u, E, K).ok());
    }

    // MAGNETO_Q4_ROUTER_FAST knob (default 0; "1" enables) + override.
    q4_router_set_fast_override_for_test(1);
    CHECK(q4_router_fast_enabled());
    q4_router_set_fast_override_for_test(0);
    CHECK(!q4_router_fast_enabled());
    q4_router_set_fast_override_for_test(-1);
    {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_FAST");
        if (e == nullptr) CHECK(!q4_router_fast_enabled());
    }

    // HipGraph: capture M = 4 once, then change x on the device and replay -> == an eager launch on the new x.
    {
        const uint32_t E = 256u, M = 4u;
        auto           dw  = dup(rand_bf16(rg, size_t(E) * K, 0.02));
        auto           dx  = dup(rand_bf16(rg, size_t(M) * K, 1.0));
        auto           dyg = dalloc(size_t(M) * E * 4u), dye = dalloc(size_t(M) * E * 4u);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dyg.view(), M, E, K));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                const auto xn = rand_bf16(rg, size_t(M) * K, 1.0);
                upload_bytes(dx.view(), xn.data(), xn.size() * 2u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                CHECK_OK(launch_q4_router_bf16_fast(*gpu.st, dx.view(), dw.view(), dye.view(), M, E, K));
                sync();
                const auto yg = dl<float>(dyg.view(), size_t(M) * E), ye = dl<float>(dye.view(), size_t(M) * E);
                check_bits(("p14 router graph replay " + std::to_string(rep) + " == eager").c_str(), yg.data(), ye.data(),
                           yg.size() * 4u);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ B. top-k
void p14w2_topk() {
    std::printf("[p14-w2] fast top-k softmax (E=256, topk<=8) bit-identical to k_router_topk\n");
    Rng            rg(0x14B1ULL);
    const uint32_t E    = 256u;
    const float    kNaN = std::numeric_limits<float>::quiet_NaN();
    const float    kInf = std::numeric_limits<float>::infinity();

    std::vector<float> lg12(size_t(12) * E);
    const auto row = [&](size_t t) { return &lg12[t * E]; };
    for (size_t t = 0; t < 3; ++t)
        for (uint32_t e = 0; e < E; ++e) row(t)[e] = static_cast<float>(rg.gauss() * 2.0);
    for (uint32_t e = 0; e < E; ++e) row(3)[e] = 0.5f;  // all tie
    for (uint32_t e = 0; e < E; ++e) row(4)[e] = static_cast<float>(rg.gauss() * 0.5 - 3.0);
    for (const uint32_t e : {5u, 9u, 17u, 40u}) row(4)[e] = 2.0f;  // 4-way tie at the max
    for (uint32_t e = 0; e < E; ++e) row(5)[e] = static_cast<float>(rg.gauss() * 0.5 - 2.0);
    for (const uint32_t e : {3u, 7u, 11u, 13u, 20u, 31u, 32u, 34u, 55u, 62u}) row(5)[e] = 4.0f;  // 10-way tie > top-8
    for (uint32_t e = 0; e < E; ++e) row(6)[e] = static_cast<float>(rg.gauss());
    row(6)[77] = kNaN;  // one NaN logit (the reference turns the whole row NaN -> -1 ids, sentinel weights)
    for (uint32_t e = 0; e < E; ++e) row(7)[e] = static_cast<float>(rg.gauss());
    row(7)[200] = kInf;  // +inf logit
    for (uint32_t e = 0; e < E; ++e) row(8)[e] = -kInf;  // all -inf
    for (uint32_t e = 0; e < E; ++e) row(9)[e] = (e & 1u) ? -kInf : static_cast<float>(rg.gauss());  // half -inf
    for (uint32_t e = 0; e < E; ++e) row(10)[e] = static_cast<float>(rg.sym(80.0));  // underflowing spread (0-prob ties)
    for (uint32_t e = 0; e < E; ++e) {  // 1-ulp neighbours around 1.0f (near-ties that survive the softmax)
        uint32_t u = 0x3F800000u + (e % 5u);
        float    f;
        std::memcpy(&f, &u, 4);
        row(11)[e] = f;
    }
    std::vector<float> lg37(size_t(37) * E);
    for (auto& v : lg37) v = static_cast<float>(rg.gauss() * 1.5);

    for (const auto* set : {&lg12, &lg37}) {
        const uint32_t T  = static_cast<uint32_t>(set->size() / E);
        auto           dl_ = dup(*set);
        for (const uint32_t K : {1u, 2u, 7u, 8u}) {
            for (const bool norm : {true, false}) {
                auto ids_r = dalloc(size_t(T) * K * 4u), w_r = dalloc(size_t(T) * K * 4u);
                auto ids_f = dalloc(size_t(T) * K * 4u), w_f = dalloc(size_t(T) * K * 4u);
                CHECK_OK(launch_moe_topk_softmax(*gpu.st, dl_.view(), ids_r.view(), w_r.view(), T, E, K, norm));
                CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, dl_.view(), ids_f.view(), w_f.view(), T, E, K, norm));
                sync();
                const auto ir = dl<int32_t>(ids_r.view(), size_t(T) * K), iff = dl<int32_t>(ids_f.view(), size_t(T) * K);
                const auto wr = dl<float>(w_r.view(), size_t(T) * K), wf = dl<float>(w_f.view(), size_t(T) * K);
                const std::string tg = " T=" + std::to_string(T) + " topk=" + std::to_string(K) + (norm ? " norm" : " raw");
                check_bits(("p14 topk_fast ids" + tg).c_str(), iff.data(), ir.data(), ir.size() * 4u);
                check_bits(("p14 topk_fast weights" + tg).c_str(), wf.data(), wr.data(), wr.size() * 4u);
            }
        }
    }

    // Argument validation (no launch happens).
    {
        auto dlg = dalloc(size_t(4) * E * 4u), di = dalloc(4u * 8u * 4u), dw = dalloc(4u * 8u * 4u);
        CHECK(!launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), di.view(), dw.view(), 4u, 128u, 8u, true).ok());
        CHECK(!launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), di.view(), dw.view(), 4u, E, 0u, true).ok());
        CHECK(!launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), di.view(), dw.view(), 4u, E, 9u, true).ok());
        CHECK(launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), di.view(), dw.view(), 0u, E, 8u, true).ok());
        sync();
    }
}

// ------------------------------------------------------------------------------------------------ C. mHC
struct P14W2HcRef {
    std::vector<double> x, inj, dws;
};

// FP64 collapse over the dequantized per-row INT8 shadows (the weights the kernels read) and BF16 w_inj.
void p14w2_hc_ref(size_t T, size_t H, size_t HC, size_t LR, const std::vector<uint16_t>& h,
                  const std::vector<uint16_t>& nw_b, const std::vector<int8_t>& wd_q, const std::vector<float>& wd_s,
                  const std::vector<int8_t>& wu_q, const std::vector<float>& wu_s, const std::vector<uint16_t>& wi_b,
                  P14W2HcRef& out) {
    const size_t N = HC * H;
    out.x.assign(T * H, 0.0);
    out.inj.assign(T * HC, 0.0);
    out.dws.assign(T * LR, 0.0);
    std::vector<double> hn(N), d(LR), a(N);
    for (size_t t = 0; t < T; ++t) {
        for (size_t s = 0; s < HC; ++s) {
            double ss = 0.0;
            for (size_t c = 0; c < H; ++c) {
                const double v = static_cast<double>(b2f(h[t * N + s * H + c]));
                ss += v * v;
            }
            const double rinv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(kQ4RmsEps));
            for (size_t c = 0; c < H; ++c) {
                hn[s * H + c] = static_cast<double>(b2f(h[t * N + s * H + c])) * rinv *
                                (1.0 + static_cast<double>(b2f(nw_b[s * H + c])));
            }
        }
        for (size_t rr = 0; rr < LR; ++rr) {
            double acc = 0.0;
            for (size_t k = 0; k < N; ++k) acc += static_cast<double>(wd_q[rr * N + k]) * hn[k];
            d[rr]                = silu(acc * static_cast<double>(wd_s[rr]) / static_cast<double>(HC));
            out.dws[t * LR + rr] = d[rr];
        }
        for (size_t i = 0; i < N; ++i) {
            double u = 0.0;
            for (size_t rr = 0; rr < LR; ++rr) u += static_cast<double>(wu_q[i * LR + rr]) * d[rr];
            a[i] = sigm(u * static_cast<double>(wu_s[i]));
        }
        for (size_t c = 0; c < H; ++c) {
            double sum = 0.0;
            for (size_t s = 0; s < HC; ++s) sum += a[s * H + c] * hn[s * H + c];
            out.x[t * H + c] = sum / static_cast<double>(HC);
        }
        for (size_t s = 0; s < HC; ++s) {
            double acc = 0.0;
            for (size_t k = 0; k < N; ++k) acc += static_cast<double>(b2f(wi_b[s * N + k])) * hn[k];
            out.inj[t * HC + s] = 2.0 * sigm(acc / static_cast<double>(HC));
        }
    }
}

struct P14W2ReadOut {
    std::vector<uint16_t> x, xm;
    std::vector<float>    inj, dws;
};

void p14w2_mhc() {
    std::printf("[p14-w2] mHC: WMMA-exact default T>=2 (fused p2, exact silu/sigmoid), T=1 fused SIMT, t1_vec16 down\n");
    Rng          rg(0x14C3ULL);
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
    const auto wd_q = dl<int8_t>(dwd_i8.view(), LR * N);
    const auto wd_s = dl<float>(dwd_s.view(), LR);
    const auto wu_q = dl<int8_t>(dwu_i8.view(), N * LR);
    const auto wu_s = dl<float>(dwu_s.view(), N);

    // Every knob this section depends on is pinned explicitly (and restored to -1 at the end of the function).
    hc_set_wmma_exact_override_for_test(2);
    hc_set_int8_direct_override_for_test(0);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_i8_wmma_hilo_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);

    // ---- C1: mode semantics ----
    {
        auto dh = dalloc(16u * N * 2u), dx = dalloc(16u * H * 2u);
        hc_set_wmma_exact_override_for_test(2);
        CHECK(hc_wmma_exact_enabled());
        CHECK(!hc_wmma_exact_supported(hw, dh.view(), dx.view(), 1u, true));
        CHECK(!hc_wmma_exact_supported(hw, dh.view(), dx.view(), 1u, false));
        CHECK(hc_wmma_exact_supported(hw, dh.view(), dx.view(), 2u, true));
        CHECK(hc_wmma_exact_supported(hw, dh.view(), dx.view(), 16u, false));
        hc_set_wmma_exact_override_for_test(1);
        CHECK(hc_wmma_exact_supported(hw, dh.view(), dx.view(), 1u, true));
        hc_set_wmma_exact_override_for_test(0);
        CHECK(!hc_wmma_exact_enabled());
        CHECK(!hc_wmma_exact_supported(hw, dh.view(), dx.view(), 4u, true));
        hc_set_wmma_exact_override_for_test(-1);
        if (std::getenv("MAGNETO_Q4_HC_WMMA_EXACT") == nullptr) {  // [P14b] the shipped default is mode 0 (off)
            CHECK(!hc_wmma_exact_enabled());
            CHECK(!hc_wmma_exact_supported(hw, dh.view(), dx.view(), 1u, true));
            CHECK(!hc_wmma_exact_supported(hw, dh.view(), dx.view(), 4u, true));
            CHECK(!hc_wmma_exact_supported(hw, dh.view(), dx.view(), 16u, false));
        }
        hc_set_wmma_exact_override_for_test(2);
    }

    const auto run_read = [&](const DeviceView& hview, uint32_t T) {
        P14W2ReadOut o;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto same_out = [&](const std::string& tag, const P14W2ReadOut& a, const P14W2ReadOut& b, size_t rows,
                              size_t row0_b) {
        check_bits(("p14 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p14 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p14 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p14 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
    };
    const auto vs_fp64 = [&](const std::string& tag, const P14W2ReadOut& o, const P14W2HcRef& fp, size_t T) {
        Acc ax("p14 hc_read x vs FP64" + tag), am("p14 hc_mixer x vs FP64" + tag), ai("p14 hc_read inj vs FP64" + tag);
        for (size_t i = 0; i < T * H; ++i) {
            ax.bf(o.x[i], fp.x[i], i, 2e-3, 1);
            am.bf(o.xm[i], fp.x[i], i, 2e-3, 1);
        }
        for (size_t i = 0; i < T * HC; ++i) ai.f32(o.inj[i], fp.inj[i], i, 1e-4, 1e-6);
        ax.finish();
        am.finish();
        ai.finish();
        const double rl2 = rel_l2(o.dws.data(), fp.dws.data(), T * LR);
        CHECK(rl2 <= 2e-4);
        std::printf("  ok?  p14 hc dws%s rel_l2 vs FP64 = %.3e (<= 2e-4)\n", tag.c_str(), rl2);
    };

    const uint32_t T16  = 16u;
    const auto     h16  = rand_bf16(rg, size_t(T16) * N, 1.5);
    auto           dh16 = dup(h16);
    P14W2HcRef     fp16;
    p14w2_hc_ref(T16, H, HC, LR, h16, nw_b, wd_q, wd_s, wu_q, wu_s, wi_b, fp16);
    std::vector<uint16_t> h33 = h16;  // 33 rows: the 16 above + 17 more (two 16-token groups + a tail)
    {
        const auto ext = rand_bf16(rg, size_t(17) * N, 1.5);
        h33.insert(h33.end(), ext.begin(), ext.end());
    }
    auto dh33 = dup(h33);

    // ---- C0 [P14b]: DEFAULT mode 0 -- SIMT vec16 Class X: T == 1 fused norm + down (k_hc_norm_down_x_i8_t1_vec16) +
    // k_hc_up_mix_x_i8_t1_vec16; T >= 2 the optimized k_hc_down_x_i8_vec16_mt<4> (4 rows / WG) + prefetching
    // k_hc_up_mix_x_i8_mt_vec16. rows_exact across ALL T: every prefix, every 16-token group and every row computed alone
    // (T == 1 kernels) is 0-bit-diff vs the T = 16 / T = 33 runs (x, mixer x, inj, dws). ----
    {
        hc_set_wmma_exact_override_for_test(0);
        const P14W2ReadOut d16 = run_read(dh16.view(), T16);
        vs_fp64(" T=16 (mode 0, SIMT vec16 mt)", d16, fp16, T16);
        for (const uint32_t T : {2u, 3u, 4u, 5u, 7u, 8u, 9u, 13u}) {
            const P14W2ReadOut o = run_read(dh16.view(0, uint64_t(T) * N * 2u), T);
            same_out(" M=" + std::to_string(T) + " vs M=16 prefix (mode 0)", o, d16, T, 0);
        }
        for (const uint32_t row : {0u, 1u, 4u, 5u, 15u}) {
            const P14W2ReadOut o = run_read(dh16.view(uint64_t(row) * N * 2u, uint64_t(N) * 2u), 1u);
            same_out(" row " + std::to_string(row) + " alone T=1 (t1_vec16) vs T=16 (mt) (mode 0)", o, d16, 1u, row);
        }
        const P14W2ReadOut d33 = run_read(dh33.view(), 33u);
        same_out(" T=33 rows 0..15 vs T=16 (mode 0)", d33, d16, 16u, 0);
        for (const uint32_t row : {16u, 31u, 32u}) {
            const P14W2ReadOut o = run_read(dh33.view(uint64_t(row) * N * 2u, uint64_t(N) * 2u), 1u);
            same_out(" row " + std::to_string(row) + " alone T=1 vs T=33 (mode 0)", o, d33, 1u, row);
        }
        if (std::getenv("MAGNETO_Q4_HC_WMMA_EXACT") == nullptr) {  // env / default == mode 0
            hc_set_wmma_exact_override_for_test(-1);
            const P14W2ReadOut o = run_read(dh16.view(0, uint64_t(8) * N * 2u), 8u);
            same_out(" T=8 default (env unset) == mode 0", o, d16, 8u, 0);
        }

        // Informational timing of one launch_hc_read (norm + down + up/mix) at T = 8 / 16: mode 0 (default, [P14b] mt
        // kernels) vs opt-in mode 2 (WMMA). Target for mode 0: ~13-15 us (pre-P14b ~21 us).
        for (const uint32_t T : {8u, 16u}) {
            auto dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
            auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            const DeviceView hv = dh16.view(0, uint64_t(T) * N * 2u);
            for (const int mode : {0, 2}) {
                hc_set_wmma_exact_override_for_test(mode);
                std::unique_ptr<HipEvent> e0, e1;
                CHECK_OK(gpu.st->create_event(true, &e0));
                CHECK_OK(gpu.st->create_event(true, &e1));
                if (e0 == nullptr || e1 == nullptr) continue;
                constexpr int kIters = 100;
                for (int it = 0; it < 5; ++it) {
                    CHECK_OK(launch_hc_read(*gpu.st, hw, hv, dx.view(), dinj.view(), ws.view(), T));
                }
                CHECK_OK(gpu.st->record_event(*e0));
                for (int it = 0; it < kIters; ++it) {
                    CHECK_OK(launch_hc_read(*gpu.st, hw, hv, dx.view(), dinj.view(), ws.view(), T));
                }
                CHECK_OK(gpu.st->record_event(*e1));
                sync();
                float ms = 0.0f;
                CHECK_OK(HipEvent::elapsed_ms(*e0, *e1, &ms));
                std::printf("  info p14 hc_read T=%u mode %d: %.2f us / call (eager, %d calls)\n", T, mode,
                            1000.0 * static_cast<double>(ms) / kIters, kIters);
            }
        }

        // ---- C0b: fused write + read (MAGNETO_Q4_HC_FUSE_WRITE_NORM = 1) under mode 0: write_norm_x -> mt<4> down ->
        // mt up (T = 4, 8) vs write_norm_x -> k_hc_down_x_i8_t1_vec16 -> t1 up (each row alone): h, x, inj bitwise ----
        hc_set_wmma_exact_override_for_test(0);
        hc_set_fuse_write_norm_override_for_test(1);
        for (const uint32_t T : {4u, 8u}) {
            const auto         hT = std::vector<uint16_t>(h16.begin(), h16.begin() + std::ptrdiff_t(size_t(T) * N));
            const auto         yT = rand_bf16(rg, size_t(T) * H, 1.0);
            std::vector<float> iT(size_t(T) * HC);
            for (auto& v : iT) v = static_cast<float>(rg.sym(1.5));
            const auto run_wr = [&](const std::vector<uint16_t>& hh, const std::vector<uint16_t>& yy,
                                    const std::vector<float>& ii, uint32_t TT, std::vector<uint16_t>& h_o,
                                    std::vector<uint16_t>& x_o, std::vector<float>& i_o) {
                auto dh = dup(hh), dy = dup(yy), di = dup(ii), dx = dalloc(size_t(TT) * H * 2u);
                auto ws = dalloc(hc_write_read_workspace_bytes(TT, uint32_t(H), uint32_t(HC), uint32_t(LR)));
                CHECK(hc_write_read_supported(hw, dh.view(), dy.view(), Q4DType::BF16, di.view(), dx.view(), ws.view(),
                                              TT));
                CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), dy.view(), Q4DType::BF16, di.view(), dx.view(),
                                              ws.view(), TT));
                sync();
                h_o = dl<uint16_t>(dh.view(), size_t(TT) * N);
                x_o = dl<uint16_t>(dx.view(), size_t(TT) * H);
                i_o = dl<float>(di.view(), size_t(TT) * HC);
            };
            std::vector<uint16_t> hB, xB;
            std::vector<float>    iB;
            run_wr(hT, yT, iT, T, hB, xB, iB);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<uint16_t> h1, x1;
                std::vector<float>    i1;
                run_wr(std::vector<uint16_t>(hT.begin() + std::ptrdiff_t(size_t(t) * N),
                                             hT.begin() + std::ptrdiff_t(size_t(t + 1u) * N)),
                       std::vector<uint16_t>(yT.begin() + std::ptrdiff_t(size_t(t) * H),
                                             yT.begin() + std::ptrdiff_t(size_t(t + 1u) * H)),
                       std::vector<float>(iT.begin() + std::ptrdiff_t(size_t(t) * HC),
                                          iT.begin() + std::ptrdiff_t(size_t(t + 1u) * HC)),
                       1u, h1, x1, i1);
                const std::string tg = " row " + std::to_string(t) + " T=1 vs fused write_read T=" + std::to_string(T) +
                                       " (mode 0)";
                check_bits(("p14 hc wr h" + tg).c_str(), h1.data(), &hB[size_t(t) * N], N * 2u);
                check_bits(("p14 hc wr x" + tg).c_str(), x1.data(), &xB[size_t(t) * H], H * 2u);
                check_bits(("p14 hc wr inj" + tg).c_str(), i1.data(), &iB[size_t(t) * HC], HC * 4u);
            }
        }
        hc_set_fuse_write_norm_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(2);
    }

    // ---- C2: opt-in mode 2: WMMA for T >= 2 (rows_exact within T >= 2), fused SIMT at T == 1 ----
    hc_set_wmma_exact_override_for_test(2);
    const P14W2ReadOut ref16 = run_read(dh16.view(), T16);
    vs_fp64(" T=16 (WMMA, exact act)", ref16, fp16, T16);
    for (const uint32_t T : {2u, 4u, 8u}) {
        const P14W2ReadOut o = run_read(dh16.view(0, uint64_t(T) * N * 2u), T);
        same_out(" M=" + std::to_string(T) + " vs M=16 prefix (mode 2)", o, ref16, T, 0);
    }
    {
        const P14W2ReadOut o33 = run_read(dh33.view(), 33u);
        same_out(" T=33 rows 0..15 vs T=16 (mode 2)", o33, ref16, 16u, 0);
        const P14W2ReadOut o17 = run_read(dh33.view(0, uint64_t(17) * N * 2u), 17u);
        same_out(" T=17 vs T=33 prefix (mode 2)", o17, o33, 17u, 0);
        // Rows 16, 17 alone as a T = 2 launch (the 2nd 16-token group of a T = 33 run): bit-identical.
        const P14W2ReadOut o2 = run_read(dh33.view(uint64_t(16) * N * 2u, uint64_t(2) * N * 2u), 2u);
        same_out(" rows 16..17 as T=2 vs T=33 (mode 2)", o2, o33, 2u, 16u);
    }
    {
        // T == 1 keeps the fused SIMT vec16 path: accurate, but a different fixed order than the WMMA rows.
        for (const uint32_t row : {0u, 5u, 15u}) {
            const P14W2ReadOut o = run_read(dh16.view(uint64_t(row) * N * 2u, uint64_t(N) * 2u), 1u);
            P14W2HcRef         fr;
            p14w2_hc_ref(1u, H, HC, LR, std::vector<uint16_t>(h16.begin() + std::ptrdiff_t(row * N),
                                                              h16.begin() + std::ptrdiff_t((row + 1u) * N)),
                         nw_b, wd_q, wd_s, wu_q, wu_s, wi_b, fr);
            vs_fp64(" T=1 row " + std::to_string(row) + " (SIMT, mode 2)", o, fr, 1u);
            const bool same = std::memcmp(o.x.data(), &ref16.x[size_t(row) * H], H * 2u) == 0;
            std::printf("  info p14 hc T=1 row %u vs T=16 WMMA row: %s (mode 2 does not promise equality)\n", row,
                        same ? "bit-identical" : "differs");
        }
    }

    // ---- C2b: mode 1: T == 1 runs the WMMA kernels -> rows alone == the T = 16 rows (rows_exact across all T) ----
    hc_set_wmma_exact_override_for_test(1);
    {
        const P14W2ReadOut r16 = run_read(dh16.view(), T16);
        same_out(" T=16 mode 1 vs mode 2", r16, ref16, T16, 0);
        for (const uint32_t row : {0u, 1u, 8u, 15u}) {
            const P14W2ReadOut o = run_read(dh16.view(uint64_t(row) * N * 2u, uint64_t(N) * 2u), 1u);
            same_out(" row " + std::to_string(row) + " alone T=1 vs T=16 (mode 1)", o, ref16, 1u, row);
        }
    }
    hc_set_wmma_exact_override_for_test(2);

    // ---- C3: the self-resetting last-split counters: interleaved T and HipGraph replays stay bit-identical ----
    {
        const P14W2ReadOut a4 = run_read(dh16.view(0, uint64_t(4) * N * 2u), 4u);
        for (const uint32_t T : {16u, 4u, 2u, 16u, 4u}) {
            const P14W2ReadOut o = run_read(dh16.view(0, uint64_t(T) * N * 2u), T);
            same_out(" repeat T=" + std::to_string(T) + " vs first run", o, T == 4u ? a4 : ref16, T, 0);
        }
        const uint32_t T8 = 8u;
        auto dx = dalloc(size_t(T8) * H * 2u), dinj = dalloc(size_t(T8) * HC * 4u), dxm = dalloc(size_t(T8) * H * 2u);
        auto ws = dalloc(hc_workspace_bytes(T8, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const DeviceView hv = dh16.view(0, uint64_t(T8) * N * 2u);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_read(*gpu.st, hw, hv, dx.view(), dinj.view(), ws.view(), T8));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hv, dxm.view(), ws.view(), T8));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T8) * H * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto x  = dl<uint16_t>(dx.view(), size_t(T8) * H);
                const auto xm = dl<uint16_t>(dxm.view(), size_t(T8) * H);
                const auto ij = dl<float>(dinj.view(), size_t(T8) * HC);
                const std::string tg = " graph replay " + std::to_string(rep) + " T=8 vs eager T=16 prefix";
                check_bits(("p14 hc x" + tg).c_str(), x.data(), ref16.x.data(), size_t(T8) * H * 2u);
                check_bits(("p14 hc xm" + tg).c_str(), xm.data(), ref16.xm.data(), size_t(T8) * H * 2u);
                check_bits(("p14 hc inj" + tg).c_str(), ij.data(), ref16.inj.data(), size_t(T8) * HC * 4u);
            }
        }
    }

    // ---- C3b: the done counter slice lives in the caller's workspace (no device globals). Its offset depends on T, so
    // other launches overwrite it with data between uses: fill the whole workspace with 0xFF (what a larger-T / Class F
    // collapse leaves there) and require bit-identical results (the preceding norm launch zeroes the slice) and an
    // all-zero slice afterwards (the elected p1 blocks reset their entries). Class X (T = 8) and Class F-i8 (T = 12). ----
    {
        const auto xw_part = [](uint64_t T) {  // == xw_part_bytes + xw_part_inj_bytes of qwen4_mhc.hip
            return q4_align256(16u * T * 256u * 4u) + q4_align256(16u * T * 4u * 4u);
        };
        const auto done_zero = [&](const DeviceBuffer& ws, uint64_t off, const std::string& tg) {
            const auto d = dl<uint32_t>(ws.view(off, kQ4HcDoneBytes), size_t(kQ4HcDoneBytes / 4u));
            bool zero = true;
            for (const uint32_t v : d) zero = zero && v == 0u;
            CHECK(zero);
            std::printf("  %s   p14 hc done slice all-zero after launch%s\n", zero ? "ok" : "FAIL", tg.c_str());
        };
        {
            const uint32_t T8 = 8u;
            auto dx = dalloc(size_t(T8) * H * 2u), dinj = dalloc(size_t(T8) * HC * 4u);
            const uint64_t wsb = hc_workspace_bytes(T8, uint32_t(H), uint32_t(HC), uint32_t(LR));
            auto           ws  = dalloc(wsb);
            const uint64_t off = hc_w32_scratch_offset(T8, uint32_t(H), uint32_t(HC), uint32_t(LR)) + xw_part(T8);
            CHECK(off + kQ4HcDoneBytes <= wsb);
            for (int rep = 0; rep < 2; ++rep) {
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));  // test-only clobber, not a hot-path init
                CHECK_OK(launch_hc_read(*gpu.st, hw, dh16.view(0, uint64_t(T8) * N * 2u), dx.view(), dinj.view(),
                                        ws.view(), T8));
                sync();
                const std::string tg = " (Class X T=8, 0xFF workspace, rep " + std::to_string(rep) + ")";
                const auto        x  = dl<uint16_t>(dx.view(), size_t(T8) * H);
                const auto        ij = dl<float>(dinj.view(), size_t(T8) * HC);
                check_bits(("p14 hc x" + tg).c_str(), x.data(), ref16.x.data(), size_t(T8) * H * 2u);
                check_bits(("p14 hc inj" + tg).c_str(), ij.data(), ref16.inj.data(), size_t(T8) * HC * 4u);
                done_zero(ws, off, tg);
            }
        }
        {
            const uint32_t       T12 = 12u;
            HipBlasLtContext&    bl  = gpu.dev->blaslt();
            const HcClassFLayout L   = hc_class_f_layout(T12, uint32_t(H), uint32_t(HC), uint32_t(LR));
            auto dx = dalloc(size_t(T12) * H * 2u), dinj = dalloc(size_t(T12) * HC * 4u);
            auto ws = dalloc(L.total);
            const uint64_t off = L.u + xw_part(T12);
            CHECK(off + kQ4HcDoneBytes <= L.draw);
            const P14W2ReadOut ox = run_read(dh16.view(0, uint64_t(T12) * N * 2u), T12);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, L.total));
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh16.view(0, uint64_t(T12) * N * 2u), dx.view(), dinj.view(),
                                      ws.view(), T12));
            sync();
            const std::string tg = " (Class F-i8 T=12, 0xFF workspace) vs Class X";
            const auto        x  = dl<uint16_t>(dx.view(), size_t(T12) * H);
            const auto        ij = dl<float>(dinj.view(), size_t(T12) * HC);
            check_bits(("p14 hc_read_f x" + tg).c_str(), x.data(), ox.x.data(), size_t(T12) * H * 2u);
            check_bits(("p14 hc_read_f inj" + tg).c_str(), ij.data(), ox.inj.data(), size_t(T12) * HC * 4u);
            done_zero(ws, off, tg);
        }
    }

    // ---- C3c [P14]: launch_hc_read == launch_hc_norm_w32_x + launch_hc_read_from_hn (the pairing used with an external
    // write + norm launch), mode 0 (SIMT vec16 / mt) and mode 1 (WMMA-exact, done slice zeroed by the norm), 0xFF-filled
    // workspace so a missing done-slice zeroing shows up; T = 1, 2, 4, 9, 16 (+ the helper predicates). ----
    for (const int mode : {0, 1}) {
        hc_set_wmma_exact_override_for_test(mode);
        for (const uint32_t T : {1u, 2u, 4u, 9u, 16u}) {
            const DeviceView hv = dh16.view(0, uint64_t(T) * N * 2u);
            auto             dxr = dalloc(size_t(T) * H * 2u);
            CHECK(hc_p2p_write_norm_supported(hw, hv, dxr.view(), T));
            CHECK(hc_wmma_done_offset_bytes(T) + kQ4HcDoneBytes <= hc_workspace_bytes(T));
            const P14W2ReadOut ref = run_read(hv, T);  // x via hc_read (mixer x not needed here)
            auto dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
            const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
            auto           ws  = dalloc(wsb);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hv, ws.view(), T));
            CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
            sync();
            const auto        x  = dl<uint16_t>(dx.view(), size_t(T) * H);
            const auto        ij = dl<float>(dinj.view(), size_t(T) * HC);
            const uint64_t    hn_bytes = q4_align256(uint64_t(T) * N * 4u);
            const auto        dw = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
            const std::string tg = " T=" + std::to_string(T) + " mode " + std::to_string(mode) +
                                   " (norm_w32_x + read_from_hn vs hc_read)";
            check_bits(("p14 hc x" + tg).c_str(), x.data(), ref.x.data(), size_t(T) * H * 2u);
            check_bits(("p14 hc inj" + tg).c_str(), ij.data(), ref.inj.data(), size_t(T) * HC * 4u);
            check_bits(("p14 hc dws" + tg).c_str(), dw.data(), ref.dws.data(), size_t(T) * LR * 4u);
        }
    }
    {
        auto dx = dalloc(33u * H * 2u), dinj = dalloc(33u * HC * 4u), ws = dalloc(hc_workspace_bytes(33u));
        auto dh = dalloc(33u * N * 2u);
        CHECK(hc_p2p_write_norm_supported(hw, dh.view(), dx.view(), 32u));
        CHECK(!hc_p2p_write_norm_supported(hw, dh.view(), dx.view(), 33u));
        CHECK(!hc_p2p_write_norm_supported(hw, dh.view(), dx.view(), 0u));
        CHECK(!launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), 33u).ok());
    }
    hc_set_wmma_exact_override_for_test(2);

    // ---- C4: Class F-i8 == Class X (T = 9, 12, 16; since [P14-W2] both WMMA-exact paths take k_hc_norm_w32_x for hn,
    // whatever MAGNETO_Q4_HC_NORM_X says -- pinned to 0 here to prove the knob no longer splits them) ----
    {
        HipBlasLtContext& bl = gpu.dev->blaslt();
        hc_set_norm_x_override_for_test(0);
        for (const uint32_t T : {9u, 12u, 16u}) {
            const DeviceView   hv = dh16.view(0, uint64_t(T) * N * 2u);
            const P14W2ReadOut ox = run_read(hv, T);
            auto dxf = dalloc(size_t(T) * H * 2u), dxmf = dalloc(size_t(T) * H * 2u), dinjf = dalloc(size_t(T) * HC * 4u);
            auto wsf = dalloc(hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, hv, dxf.view(), dinjf.view(), wsf.view(), T));
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, hv, dxmf.view(), wsf.view(), T));
            sync();
            const auto        xf  = dl<uint16_t>(dxf.view(), size_t(T) * H);
            const auto        xmf = dl<uint16_t>(dxmf.view(), size_t(T) * H);
            const auto        inf = dl<float>(dinjf.view(), size_t(T) * HC);
            const std::string tg  = " T=" + std::to_string(T) + " (Class F-i8 vs Class X, mode 2)";
            check_bits(("p14 hc_read_f x" + tg).c_str(), xf.data(), ox.x.data(), size_t(T) * H * 2u);
            check_bits(("p14 hc_mixer_f x" + tg).c_str(), xmf.data(), ox.xm.data(), size_t(T) * H * 2u);
            check_bits(("p14 hc_read_f inj" + tg).c_str(), inf.data(), ox.inj.data(), size_t(T) * HC * 4u);
        }
        hc_set_norm_x_override_for_test(-1);
    }

    // ---- C5: k_hc_down_x_i8_t1_vec16 (fused write + read at T = 1) ----
    //   (a) dws / new inj / h of every row == the T = 4 unfused run whose down is k_hc_down_x_i8_vec16 (WMMA off,
    //       mtile off), bit for bit;
    //   (b) h / x / inj / dws == the unfused T = 1 pair (launch_hc_write + launch_hc_read -> fused norm + down kernel).
    {
        const uint32_t T4  = 4u;
        const auto     h4  = rand_bf16(rg, size_t(T4) * N, 1.5);
        const auto     y4  = rand_bf16(rg, size_t(T4) * H, 1.0);
        std::vector<float> inj4(size_t(T4) * HC);
        for (auto& v : inj4) v = static_cast<float>(rg.sym(1.5));
        const uint64_t hn4 = q4_align256(uint64_t(T4) * N * 4u), hn1 = q4_align256(uint64_t(N) * 4u);

        hc_set_wmma_exact_override_for_test(0);
        hc_set_x_mtile_override_for_test(0);
        auto dh = dup(h4), dy = dup(y4), dinj = dup(inj4), dx = dalloc(size_t(T4) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T4, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_write(*gpu.st, dh.view(), dy.view(), Q4DType::BF16, dinj.view(), T4));
        CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T4));
        sync();
        const auto hA   = dl<uint16_t>(dh.view(), size_t(T4) * N);
        const auto injA = dl<float>(dinj.view(), size_t(T4) * HC);
        const auto dwsA = dl<float>(ws.view(hn4, uint64_t(T4) * LR * 4u), size_t(T4) * LR);
        hc_set_x_mtile_override_for_test(-1);

        hc_set_wmma_exact_override_for_test(2);  // T == 1 is never WMMA in mode 2
        for (uint32_t t = 0; t < T4; ++t) {
            const std::vector<uint16_t> h1(h4.begin() + std::ptrdiff_t(size_t(t) * N),
                                           h4.begin() + std::ptrdiff_t(size_t(t + 1u) * N));
            const std::vector<uint16_t> y1(y4.begin() + std::ptrdiff_t(size_t(t) * H),
                                           y4.begin() + std::ptrdiff_t(size_t(t + 1u) * H));
            const std::vector<float>    i1(inj4.begin() + std::ptrdiff_t(size_t(t) * HC),
                                           inj4.begin() + std::ptrdiff_t(size_t(t + 1u) * HC));
            // B: fused write + read (mode 1 split): write_norm_x -> k_hc_down_x_i8_t1_vec16 -> up + mix.
            hc_set_fuse_write_norm_override_for_test(1);
            auto dhB = dup(h1), dyB = dup(y1), diB = dup(i1), dxB = dalloc(H * 2u);
            auto wsB = dalloc(hc_write_read_workspace_bytes(1u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            CHECK(hc_write_read_supported(hw, dhB.view(), dyB.view(), Q4DType::BF16, diB.view(), dxB.view(), wsB.view(), 1u));
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhB.view(), dyB.view(), Q4DType::BF16, diB.view(), dxB.view(),
                                          wsB.view(), 1u));
            sync();
            const auto hB   = dl<uint16_t>(dhB.view(), N);
            const auto xB   = dl<uint16_t>(dxB.view(), H);
            const auto injB = dl<float>(diB.view(), HC);
            const auto dwsB = dl<float>(wsB.view(hn1, uint64_t(LR) * 4u), LR);
            // C: unfused T = 1 pair.
            hc_set_fuse_write_norm_override_for_test(0);
            auto dhC = dup(h1), dyC = dup(y1), diC = dup(i1), dxC = dalloc(H * 2u);
            auto wsC = dalloc(hc_write_read_workspace_bytes(1u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            CHECK_OK(launch_hc_write(*gpu.st, dhC.view(), dyC.view(), Q4DType::BF16, diC.view(), 1u));
            CHECK_OK(launch_hc_read(*gpu.st, hw, dhC.view(), dxC.view(), diC.view(), wsC.view(), 1u));
            sync();
            const auto hC   = dl<uint16_t>(dhC.view(), N);
            const auto xC   = dl<uint16_t>(dxC.view(), H);
            const auto injC = dl<float>(diC.view(), HC);
            const auto dwsC = dl<float>(wsC.view(hn1, uint64_t(LR) * 4u), LR);

            const std::string ta = " row " + std::to_string(t) + " t1_vec16 (T=1 fused) vs vec16 (T=4)";
            check_bits(("p14 hc h" + ta).c_str(), hB.data(), &hA[size_t(t) * N], N * 2u);
            check_bits(("p14 hc dws" + ta).c_str(), dwsB.data(), &dwsA[size_t(t) * LR], LR * 4u);
            check_bits(("p14 hc inj" + ta).c_str(), injB.data(), &injA[size_t(t) * HC], HC * 4u);
            const std::string tb = " row " + std::to_string(t) + " fused write_read T=1 vs unfused T=1";
            check_bits(("p14 hc h" + tb).c_str(), hB.data(), hC.data(), N * 2u);
            check_bits(("p14 hc x" + tb).c_str(), xB.data(), xC.data(), H * 2u);
            check_bits(("p14 hc inj" + tb).c_str(), injB.data(), injC.data(), HC * 4u);
            check_bits(("p14 hc dws" + tb).c_str(), dwsB.data(), dwsC.data(), LR * 4u);
        }
        hc_set_fuse_write_norm_override_for_test(-1);
    }

    hc_set_wmma_exact_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_i8_wmma_hilo_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
}

// ------------------------------------------------------------------------------------------------ D. GQA split-K
void p14w2_gqa() {
    std::printf("[p14-w2] GQA split-K: register-prefetched tiles, single-split direct output, combine skip\n");
    Rng            rg(0x14D4ULL);
    const uint32_t max_pages = 4u;  // 1024 positions of slot 0
    const size_t   HD = 256;

    for (const uint32_t nkv : {1u, 2u}) {
        GqaDims gd;  // nq 8, head_dim 256, rotary 64
        gd.num_kv_heads = nkv;
        const size_t nq = gd.num_q_heads, row = nq * HD;
        const size_t kvn = size_t(max_pages) * 256u * nkv * 256u;
        const auto   kc = rand_bf16(rg, kvn, 1.0), vc = rand_bf16(rg, kvn, 1.0);
        KvDev        kv = make_kv(1u, max_pages, &kc, &vc, nkv);
        std::vector<std::vector<double>> kdv(nkv), vdv(nkv);
        for (uint32_t g = 0; g < nkv; ++g) kv_dense(kv, kc, vc, 1024u, kdv[g], vdv[g], g);
        const std::string kt = " nkv=" + std::to_string(nkv);

        // Mixed contexts in one batch: single split (<= 256: direct output) and 2 / 3 / 4 splits (combine).
        const std::vector<int32_t> pos = {0, 31, 32, 127, 199, 255, 256, 599, 1023};
        const size_t               T   = pos.size();
        const auto q = rand_bf16(rg, T * row, 1.0), gate = rand_bf16(rg, T * row, 1.5);
        const uint32_t             stride = 1024u;
        std::vector<int32_t>       sel(T * stride, 0), cnt(T);
        for (size_t t = 0; t < T; ++t) {
            cnt[t] = pos[t] + 1;
            for (int32_t j = 0; j <= pos[t]; ++j) sel[t * stride + size_t(j)] = j;
        }
        const std::vector<int32_t> cu = {0, int32_t(T)}, slot(T, 0);
        const auto od  = run_gqa_attn(AttnMode::SplitDense, kv, gd, cu, pos, slot, q, gate, sel, cnt, stride);
        const auto os  = run_gqa_attn(AttnMode::SplitSparse, kv, gd, cu, pos, slot, q, gate, sel, cnt, stride);
        const auto orf = run_gqa_attn(AttnMode::RefDense, kv, gd, cu, pos, slot, q, gate, sel, cnt, stride);
        check_bits(("p14 gqa split sparse([0..pos]) == split dense" + kt).c_str(), os.data(), od.data(), od.size() * 2u);
        check_close("p14 gqa split dense vs serial ref" + kt, od, orf, 5e-4, 2);
        {
            const auto qd_ = dec(q), gd_ = dec(gate);
            Acc        a("p14 gqa split dense vs FP64" + kt);
            std::vector<double> ref(row);
            for (size_t t = 0; t < T; ++t) {
                std::vector<int32_t> list(size_t(pos[t]) + 1u);
                std::iota(list.begin(), list.end(), 0);
                attn_ref_gqa(&qd_[t * row], &gd_[t * row], kdv, vdv, list, nq, ref.data());
                for (size_t i = 0; i < row; ++i) a.bf(od[t * row + i], ref[i], t * row + i, 3e-3);
            }
            a.finish();
        }
        // rows_exact: every row == its T = 1 run.
        for (size_t t = 0; t < T; ++t) {
            const auto o1 = run_gqa_attn(AttnMode::SplitDense, kv, gd, {0, 1}, {pos[t]}, {0}, row_slice(q, row, t),
                                         row_slice(gate, row, t), {}, {}, stride);
            check_bits(("p14 gqa row pos=" + std::to_string(pos[t]) + " T=1 vs mixed batch" + kt).c_str(), o1.data(),
                       &od[t * row], row * 2u);
        }
        // True sparse lists (the `selt` indirection of the register pipeline): every other position, count 100 (single
        // split -> direct output) and count 300 (2 splits -> combine), vs the serial sparse ref + rows_exact vs T = 1.
        {
            const std::vector<int32_t> pos_s = {199, 599};
            const size_t               TS    = pos_s.size();
            std::vector<int32_t>       sel_s(TS * stride, 0), cnt_s(TS);
            for (size_t t = 0; t < TS; ++t) {
                int32_t n = 0;
                for (int32_t j = pos_s[t] % 2; j <= pos_s[t]; j += 2) sel_s[t * stride + size_t(n++)] = j;
                cnt_s[t] = n;  // 100 and 300
            }
            const std::vector<int32_t> cu_s = {0, int32_t(TS)}, slot_s(TS, 0);
            const auto qs = std::vector<uint16_t>(q.begin(), q.begin() + std::ptrdiff_t(TS * row));
            const auto gs = std::vector<uint16_t>(gate.begin(), gate.begin() + std::ptrdiff_t(TS * row));
            const auto osp = run_gqa_attn(AttnMode::SplitSparse, kv, gd, cu_s, pos_s, slot_s, qs, gs, sel_s, cnt_s, stride);
            const auto orp = run_gqa_attn(AttnMode::RefSparse, kv, gd, cu_s, pos_s, slot_s, qs, gs, sel_s, cnt_s, stride);
            check_close("p14 gqa split sparse (every 2nd, count 100 / 300) vs serial ref" + kt, osp, orp, 5e-4, 2);
            for (size_t t = 0; t < TS; ++t) {
                const std::vector<int32_t> sel1(sel_s.begin() + std::ptrdiff_t(t * stride),
                                                sel_s.begin() + std::ptrdiff_t((t + 1u) * stride));
                const auto o1 = run_gqa_attn(AttnMode::SplitSparse, kv, gd, {0, 1}, {pos_s[t]}, {0}, row_slice(qs, row, t),
                                             row_slice(gs, row, t), sel1, {cnt_s[t]}, stride);
                check_bits(("p14 gqa sparse row count=" + std::to_string(cnt_s[t]) + " T=1 vs batch" + kt).c_str(),
                           o1.data(), &osp[t * row], row * 2u);
            }
        }
        // Dead rows (slot -1 / pos -1) next to live single- and multi-split rows: exact zeros, live rows unchanged.
        {
            const std::vector<int32_t> pos_d = {127, 127, -1, 599}, slot_d = {0, -1, 0, 0};
            std::vector<uint16_t>      qq, gg;
            for (const size_t src : {size_t(3), size_t(3), size_t(3), size_t(7)}) {
                const auto qs = row_slice(q, row, src), gs = row_slice(gate, row, src);
                qq.insert(qq.end(), qs.begin(), qs.end());
                gg.insert(gg.end(), gs.begin(), gs.end());
            }
            const auto dd = run_gqa_attn(AttnMode::SplitDense, kv, gd, {0, 4}, pos_d, slot_d, qq, gg, {}, {}, stride);
            bool       zeros = true;
            for (size_t i = 0; i < 2u * row; ++i) zeros = zeros && dd[row + i] == 0x0000u;
            CHECK(zeros);
            check_bits(("p14 gqa live single-split row next to dead rows" + kt).c_str(), dd.data(), &od[3 * row], row * 2u);
            check_bits(("p14 gqa live 3-split row next to dead rows" + kt).c_str(), &dd[3 * row], &od[7 * row], row * 2u);
        }

        // HipGraph: capture T = 2 once; the device-side positions then cross the single / multi split boundary
        // (127 / 255 -> 300 / 1023 -> 31 / 256) and every replay == an eager run at those positions.
        {
            const size_t T2 = 2;
            auto         b  = make_batch({0, int32_t(T2)}, {-1}, std::vector<int32_t>(T2, -1), {127, 255}, {0, 0});
            const auto   q2 = std::vector<uint16_t>(q.begin(), q.begin() + std::ptrdiff_t(T2 * row));
            const auto   g2 = std::vector<uint16_t>(gate.begin(), gate.begin() + std::ptrdiff_t(T2 * row));
            auto dq = dup(q2), dg = dup(g2), dout = dalloc(T2 * row * 2u);
            auto dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T2), gd));
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dout.view(), dws.view(),
                                                true));
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (const auto& pp : std::vector<std::vector<int32_t>>{{127, 255}, {300, 1023}, {31, 256}}) {
                    upload_bytes(b.pos.view(), pp.data(), pp.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(dout.view(), 0xFF, T2 * row * 2u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto og = dl<uint16_t>(dout.view(), T2 * row);
                    const auto oe = run_gqa_attn(AttnMode::SplitDense, kv, gd, {0, int32_t(T2)}, pp, {0, 0}, q2, g2, {},
                                                 {}, stride);
                    check_bits(("p14 gqa graph replay pos {" + std::to_string(pp[0]) + "," + std::to_string(pp[1]) +
                                "} == eager" + kt).c_str(),
                               og.data(), oe.data(), og.size() * 2u);
                }
            }
        }
    }

    // ctx = 128 decode timing (informational: split + combine, T = 1 and T = 8, nkv = 1; the pre-P14 kernel is not
    // available for an A/B here -- compare with the rocprofv3 baseline of k_gqa_attn_split).
    {
        GqaDims        gd;
        const size_t   nq = gd.num_q_heads, row = nq * HD;
        KvDev          kv = make_kv(1u, max_pages, nullptr, nullptr);
        for (const size_t T : {size_t(1), size_t(8)}) {
            auto b    = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), std::vector<int32_t>(T, 127),
                                   std::vector<int32_t>(T, 0));
            auto dq   = dup(rand_bf16(rg, T * row, 1.0)), dg = dup(rand_bf16(rg, T * row, 1.0));
            auto dout = dalloc(T * row * 2u), dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            std::unique_ptr<HipEvent> e0, e1;
            CHECK_OK(gpu.st->create_event(true, &e0));
            CHECK_OK(gpu.st->create_event(true, &e1));
            if (e0 == nullptr || e1 == nullptr) continue;
            constexpr int kIters = 200;
            for (int it = 0; it < 10; ++it) {
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dout.view(),
                                                    dws.view(), true));
            }
            CHECK_OK(gpu.st->record_event(*e0));
            for (int it = 0; it < kIters; ++it) {
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dout.view(),
                                                    dws.view(), true));
            }
            CHECK_OK(gpu.st->record_event(*e1));
            sync();
            float ms = 0.0f;
            CHECK_OK(HipEvent::elapsed_ms(*e0, *e1, &ms));
            std::printf("  info p14 gqa ctx=128 T=%zu split-K (split + combine) %.2f us / call (eager, %d calls)\n", T,
                        1000.0 * static_cast<double>(ms) / kIters, kIters);
        }
    }
}

// ------------------------------------------------------------------------------------------------ E. GDN fused qk-norm
// Uses `gdn_set_256wg_override_for_test` (prototype at the top of test_qwen4_kernels_gpu.cpp) and the [P14b] launchers
// declared in qwen4_kernels.hpp.
struct P14W2GdnOut {
    std::vector<uint16_t> conv_out, conv, o;
    std::vector<float>    st;
};

void p14w2_gdn() {
    std::printf("[p14-w2] GDN: k_gdn_qk_norm fused into k_gdn_recurrent_256wg (from conv_out) == unfused, 0-bit-diff\n");
    Rng rg(0x14E5ULL);
    struct Cfg {
        uint32_t             T;
        std::vector<int32_t> lens;  // tokens per sequence (sum == T)
    };
    const std::vector<Cfg> cfgs = {{1u, {1}},        {2u, {1, 1}},          {4u, {4}},
                                   {8u, {1, 3, 4}}, {16u, {4, 4, 4, 4}}, {16u, {16}}};

    for (const uint32_t nv : {16u, 32u}) {
        GdnDims d;
        d.num_k_heads = nv / 2u;
        d.num_v_heads = nv;
        const uint32_t C     = d.conv_channels();
        const uint64_t rec_f = uint64_t(nv) * 128u * 128u;                         // F32 per recurrent record
        const uint64_t crec  = q4_align256(uint64_t(kQ4GdnConvHistory) * C * 2u);  // conv record bytes
        const auto     cw    = rand_bf16(rg, size_t(C) * kQ4GdnConvK, 0.5);
        const auto     A_log = uni_bf16(rg, nv, -1.0, 1.5);
        const auto     dtb   = uni_bf16(rg, nv, -1.0, 1.0);
        auto           dcw = dup(cw), dA = dup(A_log), ddt = dup(dtb);

        for (const auto& c : cfgs) {
            const uint32_t       T = c.T, S = uint32_t(c.lens.size()), R = S + T;
            std::vector<int32_t> cu(S + 1u, 0), sin(S), sout(T), pos(T), slot(T, 0);
            for (uint32_t s = 0; s < S; ++s) {
                cu[s + 1u] = cu[s] + c.lens[s];
                sin[s]     = (s == 0u) ? -1 : int32_t(s);  // sequence 0 starts from zero history / state
            }
            for (uint32_t t = 0; t < T; ++t) {
                sout[t] = int32_t(S + t);  // every token writes its own record (spec-verify row versions)
                pos[t]  = int32_t(t);
            }
            auto b = make_batch(cu, sin, sout, pos, slot);

            // Initial records: conv history random for all R records; recurrent state random for the S input records.
            const auto         conv0 = rand_bf16(rg, size_t(R) * crec / 2u, 1.0);
            std::vector<float> st0(size_t(R) * rec_f, 0.0f);
            for (size_t i = 0; i < size_t(S) * rec_f; ++i) st0[i] = static_cast<float>(rg.gauss() * 0.1);

            const auto run = [&](bool fused, const DeviceBuffer& dqkv, const DeviceBuffer& da, const DeviceBuffer& db) {
                P14W2GdnOut o;
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                const SlotStateView csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                if (fused) {
                    CHECK_OK(launch_gdn_conv_only(*gpu.st, b.b, d, dqkv.view(), dcw.view(), csv, ws.view()));
                    CHECK_OK(launch_gdn_recurrent_step_from_conv(*gpu.st, b.b, d, ws.view(0, uint64_t(T) * C * 2u),
                                                                 da.view(), db.view(), dA.view(), ddt.view(), ssv,
                                                                 oo.view()));
                } else {
                    auto q = dalloc(size_t(T) * d.v_dim() * 4u), k = dalloc(size_t(T) * d.v_dim() * 4u);
                    auto v = dalloc(size_t(T) * d.v_dim() * 4u), be = dalloc(size_t(T) * nv * 4u);
                    auto g = dalloc(size_t(T) * nv * 4u);
                    CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                       dA.view(), ddt.view(), csv, q.view(), k.view(), v.view(),
                                                       be.view(), g.view(), ws.view()));
                    CHECK_OK(launch_gdn_recurrent_step(*gpu.st, b.b, d, q.view(), k.view(), v.view(), be.view(),
                                                       g.view(), ssv, oo.view()));
                    sync();  // q / k / v / beta / g die with this scope
                }
                sync();
                o.conv_out = dl<uint16_t>(ws.view(), size_t(T) * C);
                o.conv     = dl<uint16_t>(cv.view(), conv0.size());
                o.st       = dl<float>(sv.view(), st0.size());
                o.o        = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                return o;
            };
            const auto same = [&](const std::string& tg, const P14W2GdnOut& a, const P14W2GdnOut& e) {
                check_bits(("p14 gdn conv_out" + tg).c_str(), a.conv_out.data(), e.conv_out.data(), a.conv_out.size() * 2u);
                check_bits(("p14 gdn conv records" + tg).c_str(), a.conv.data(), e.conv.data(), a.conv.size() * 2u);
                check_bits(("p14 gdn state records" + tg).c_str(), a.st.data(), e.st.data(), a.st.size() * 4u);
                check_bits(("p14 gdn o" + tg).c_str(), a.o.data(), e.o.data(), a.o.size() * 2u);
            };

            auto dqkv = dup(rand_bf16(rg, size_t(T) * C, 1.0));
            auto da   = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
            auto db   = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
            const std::string tg = " nv=" + std::to_string(nv) + " T=" + std::to_string(T) + " seqs=" + std::to_string(S);
            const P14W2GdnOut fz = run(true, dqkv, da, db);
            for (const int wg : {1, 0}) {  // unfused reference through the 256-WG and the legacy recurrent kernel
                gdn_set_256wg_override_for_test(wg);
                const P14W2GdnOut un = run(false, dqkv, da, db);
                same(tg + (wg != 0 ? " fused vs unfused(256wg)" : " fused vs unfused(legacy)"), fz, un);
            }
            gdn_set_256wg_override_for_test(-1);

            // HipGraph: capture conv_only + from_conv once (nv = 16, T = 8, 3 sequences), then replay twice with fresh
            // qkv / a / b and reset records -> == the eager unfused sequence on the same inputs.
            if (nv == 16u && T == 8u) {
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                auto gq = dup(rand_bf16(rg, size_t(T) * C, 1.0)), ga = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
                auto gb = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
                const SlotStateView           csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gdn_conv_only(*gpu.st, b.b, d, gq.view(), dcw.view(), csv, ws.view()));
                CHECK_OK(launch_gdn_recurrent_step_from_conv(*gpu.st, b.b, d, ws.view(0, uint64_t(T) * C * 2u), ga.view(),
                                                             gb.view(), dA.view(), ddt.view(), ssv, oo.view()));
                CHECK_OK(gpu.st->end_capture(&exec));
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
                        P14W2GdnOut g;
                        g.conv_out = dl<uint16_t>(ws.view(), size_t(T) * C);
                        g.conv     = dl<uint16_t>(cv.view(), conv0.size());
                        g.st       = dl<float>(sv.view(), st0.size());
                        g.o        = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                        auto eq = dup(nq_), ea = dup(na_), eb = dup(nb_);
                        const P14W2GdnOut un = run(false, eq, ea, eb);
                        same(tg + " graph replay " + std::to_string(rep) + " vs eager unfused", g, un);
                    }
                }
            }
        }
    }

    // MAGNETO_Q4_GDN_FUSE_QKNORM (default 1) + override.
    gdn_set_fuse_qknorm_override_for_test(0);
    CHECK(!q4_gdn_fuse_qknorm_enabled());
    gdn_set_fuse_qknorm_override_for_test(1);
    CHECK(q4_gdn_fuse_qknorm_enabled());
    gdn_set_fuse_qknorm_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_FUSE_QKNORM") == nullptr) CHECK(q4_gdn_fuse_qknorm_enabled());
}

// ------------------------------------------------------------------------------------------------ F. GQA q/k norm + RoPE
struct P14W2Kv {
    DeviceBuffer         k, v, ks, vs, pt;
    PagedKvView          view;
    std::vector<int32_t> pt_h;
    uint64_t             stride = 0, sst = 0;
    uint32_t             nkv = 1, max_pages = 0, phys = 0;
};

// Paged KV for mode 0 (BF16), 1 (FP8 E4M3 + scales) or 2 (INT8 + scales); zero-filled; non-identity page table.
P14W2Kv p14w2_make_kv(uint32_t mode, uint32_t slots, uint32_t max_pages, uint32_t nkv) {
    P14W2Kv kv;
    kv.nkv       = nkv;
    kv.max_pages = max_pages;
    kv.phys      = slots * max_pages;
    kv.stride    = uint64_t(256u) * nkv * 256u * (mode == 0u ? 2u : 1u);
    kv.pt_h.resize(kv.phys);
    for (uint32_t i = 0; i < kv.phys; ++i) kv.pt_h[i] = int32_t(kv.phys - 1u - i);
    kv.k                      = dalloc(uint64_t(kv.phys) * kv.stride);
    kv.v                      = dalloc(uint64_t(kv.phys) * kv.stride);
    kv.pt                     = dup(kv.pt_h);
    kv.view.k                 = kv.k.view();
    kv.view.v                 = kv.v.view();
    kv.view.page_stride_bytes = kv.stride;
    kv.view.page_tokens       = 256u;
    kv.view.page_table        = kv.pt.view();
    kv.view.max_pages         = max_pages;
    if (mode != 0u) {
        kv.sst                          = q4_align256(uint64_t(256u) * nkv * 4u);
        kv.ks                           = dalloc(uint64_t(kv.phys) * kv.sst);
        kv.vs                           = dalloc(uint64_t(kv.phys) * kv.sst);
        kv.view.kv_fp8                  = (mode == 1u);
        kv.view.kv_q8                   = (mode == 2u);
        kv.view.k_scales                = kv.ks.view();
        kv.view.v_scales                = kv.vs.view();
        kv.view.scale_page_stride_bytes = kv.sst;
    }
    return kv;
}

struct P14W2Rope {
    std::vector<uint16_t> q, gate;
    std::vector<uint8_t>  k, v;
    std::vector<float>    ks, vs;
};

void p14w2_rope_launch(P14W2Kv& kv, const GqaDims& gd, const std::vector<uint16_t>& qg, const std::vector<uint16_t>& kr,
                       const std::vector<uint16_t>& vr, const std::vector<uint16_t>& qw,
                       const std::vector<uint16_t>& kw, const std::vector<int32_t>& pos,
                       const std::vector<int32_t>& slot, P14W2Rope& out) {
    const size_t T = pos.size(), row = size_t(gd.num_q_heads) * 256u;
    auto b   = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos, slot);
    auto dqg = dup(qg), dk = dup(kr), dv = dup(vr), dqw = dup(qw), dkw = dup(kw);
    auto dq = dalloc(T * row * 2u), dg = dalloc(T * row * 2u);
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                          kv.view, dq.view(), dg.view()));
    sync();
    out.q    = dl<uint16_t>(dq.view(), T * row);
    out.gate = dl<uint16_t>(dg.view(), T * row);
}

void p14w2_rope_caches(const P14W2Kv& kv, P14W2Rope& out) {
    out.k = dl<uint8_t>(kv.k.view(), size_t(kv.phys) * kv.stride);
    out.v = dl<uint8_t>(kv.v.view(), size_t(kv.phys) * kv.stride);
    if (kv.sst != 0u) {
        out.ks = dl<float>(kv.ks.view(), size_t(kv.phys) * kv.sst / 4u);
        out.vs = dl<float>(kv.vs.view(), size_t(kv.phys) * kv.sst / 4u);
    }
}

void p14w2_rope() {
    std::printf("[p14-w2] vectorized GQA q/k norm + RoPE-64 (16 B lanes, shfl_xor pairs) for BF16 / FP8 / INT8 KV\n");
    Rng            rg(0x14F6ULL);
    const uint32_t slots = 2u, max_pages = 4u;  // positions 0..1023 per slot
    const size_t   HD    = 256u;

    for (const uint32_t nkv : {1u, 2u}) {
        GqaDims gd;  // nq 8, head_dim 256, rotary 64
        gd.num_kv_heads = nkv;
        const size_t nq = gd.num_q_heads, row = nq * HD;
        const auto   qw = uni_bf16(rg, HD, -0.5, 0.5), kw = uni_bf16(rg, HD, -0.5, 0.5);

        // FP64 reference of one head (FP32 RoPE angle as the kernel computes it; cos / sin in FP64).
        const auto ref_head = [&](const uint16_t* src, const std::vector<uint16_t>& w, int32_t p, double* y) {
            double ss = 0.0;
            for (size_t i = 0; i < HD; ++i) ss += double(b2f(src[i])) * double(b2f(src[i]));
            const double r = 1.0 / std::sqrt(ss / double(HD) + double(kQ4RmsEps));
            for (size_t i = 0; i < HD; ++i) y[i] = rb(double(b2f(src[i])) * r * (1.0 + double(b2f(w[i]))));
            for (uint32_t i = 0; i < gd.rotary_dim / 2u; ++i) {
                const float  inv = 1.0f / powf(gd.rope_theta, float(2u * i) / float(gd.rotary_dim));
                const float  ang = float(p) * inv;
                const double c = std::cos(double(ang)), s = std::sin(double(ang));
                const double a = y[i], bb = y[i + gd.rotary_dim / 2u];
                y[i]                      = a * c - bb * s;
                y[i + gd.rotary_dim / 2u] = bb * c + a * s;
            }
        };

        for (const uint32_t T : {1u, 3u, 8u, 17u}) {
            std::vector<int32_t> pos(T), slot(T);
            for (uint32_t t = 0; t < T; ++t) {
                pos[t]  = int32_t((t * 97u + 13u) % 1024u);
                slot[t] = int32_t(t & 1u);
            }
            if (T >= 3u) slot[1] = -1;  // q / gate only, no KV write
            const auto        qg = rand_bf16(rg, T * row * 2u, 1.5);
            const auto        kr = rand_bf16(rg, T * nkv * HD, 1.5), vr = rand_bf16(rg, T * nkv * HD, 1.5);
            const std::string tg = " nkv=" + std::to_string(nkv) + " T=" + std::to_string(T);

            P14W2Rope out[3];
            for (uint32_t mode = 0u; mode < 3u; ++mode) {
                if (nkv == 2u && mode != 0u) continue;  // 1 B KV covered at nkv = 1
                P14W2Kv kv = p14w2_make_kv(mode, slots, max_pages, nkv);
                p14w2_rope_launch(kv, gd, qg, kr, vr, qw, kw, pos, slot, out[mode]);
                p14w2_rope_caches(kv, out[mode]);
                const std::string mt = tg + " mode " + std::to_string(mode);
                if (mode != 0u) {  // q / gate never depend on the KV format
                    check_bits(("p14 rope q vs BF16-KV run" + mt).c_str(), out[mode].q.data(), out[0].q.data(),
                               out[0].q.size() * 2u);
                    check_bits(("p14 rope gate vs BF16-KV run" + mt).c_str(), out[mode].gate.data(),
                               out[0].gate.data(), out[0].gate.size() * 2u);
                }
                // rows_exact: every row launched alone (T = 1, 1-wave WGs) into a fresh cache == the T-row launch,
                // including every byte of the caches and scales.
                if (T > 1u) {
                    P14W2Kv   kv1 = p14w2_make_kv(mode, slots, max_pages, nkv);
                    P14W2Rope o1;
                    for (uint32_t t = 0; t < T; ++t) {
                        P14W2Rope r1;
                        p14w2_rope_launch(kv1, gd,
                                          std::vector<uint16_t>(qg.begin() + std::ptrdiff_t(t * row * 2u),
                                                                qg.begin() + std::ptrdiff_t((t + 1u) * row * 2u)),
                                          std::vector<uint16_t>(kr.begin() + std::ptrdiff_t(t * nkv * HD),
                                                                kr.begin() + std::ptrdiff_t((t + 1u) * nkv * HD)),
                                          std::vector<uint16_t>(vr.begin() + std::ptrdiff_t(t * nkv * HD),
                                                                vr.begin() + std::ptrdiff_t((t + 1u) * nkv * HD)),
                                          qw, kw, {pos[t]}, {slot[t]}, r1);
                        const std::string rt = mt + " row " + std::to_string(t) + " T=1 vs batch";
                        check_bits(("p14 rope q" + rt).c_str(), r1.q.data(), &out[mode].q[size_t(t) * row], row * 2u);
                        check_bits(("p14 rope gate" + rt).c_str(), r1.gate.data(), &out[mode].gate[size_t(t) * row],
                                   row * 2u);
                    }
                    p14w2_rope_caches(kv1, o1);
                    check_bits(("p14 rope K cache rows alone vs batch" + mt).c_str(), o1.k.data(), out[mode].k.data(),
                               o1.k.size());
                    check_bits(("p14 rope V cache rows alone vs batch" + mt).c_str(), o1.v.data(), out[mode].v.data(),
                               o1.v.size());
                    if (mode != 0u) {
                        check_bits(("p14 rope K scales rows alone vs batch" + mt).c_str(), o1.ks.data(),
                                   out[mode].ks.data(), o1.ks.size() * 4u);
                        check_bits(("p14 rope V scales rows alone vs batch" + mt).c_str(), o1.vs.data(),
                                   out[mode].vs.data(), o1.vs.size() * 4u);
                    }
                }
            }

            // Element-wise checks against the references (P14W2Kv of the BF16 run gives the page table / layout).
            const P14W2Kv lay  = p14w2_make_kv(0u, slots, max_pages, nkv);
            const auto    kofs = [&](int32_t s, int32_t p, uint32_t h) {  // element offset of a K / V row
                const size_t ph = size_t(lay.pt_h[size_t(s) * max_pages + size_t(p) / 256u]);
                return ph * 256u * nkv * HD + (size_t(p % 256) * nkv + h) * HD;
            };
            Acc aq("p14 rope q vs FP64 (<= 1 BF16 ulp)" + tg), ak("p14 rope BF16 K vs FP64 (<= 1 BF16 ulp)" + tg);
            Acc a8("p14 rope FP8 K / V vs BF16 K / raw V (E4M3 rounding)" + tg);
            size_t gate_bad = 0, v_bad = 0, q8_bad = 0, sc_bad = 0;
            std::vector<double> y(HD);
            for (uint32_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < nq; ++h) {
                    const uint16_t* src = &qg[(size_t(t) * nq + h) * 2u * HD];
                    ref_head(src, qw, pos[t], y.data());
                    for (size_t i = 0; i < HD; ++i) {
                        const size_t o = (size_t(t) * nq + h) * HD + i;
                        aq.bf(out[0].q[o], y[i], o, 8e-3, 1);
                        gate_bad += (out[0].gate[o] != src[HD + i]);
                    }
                }
                if (slot[t] < 0) continue;
                for (uint32_t h = 0; h < nkv; ++h) {
                    const uint16_t* ks_ = &kr[(size_t(t) * nkv + h) * HD];
                    const uint16_t* vs_ = &vr[(size_t(t) * nkv + h) * HD];
                    ref_head(ks_, kw, pos[t], y.data());
                    const size_t e0 = kofs(slot[t], pos[t], h);
                    std::vector<float> kb(HD), vb(HD);
                    for (size_t i = 0; i < HD; ++i) {
                        uint16_t kbits = 0, vbits = 0;
                        std::memcpy(&kbits, &out[0].k[(e0 + i) * 2u], 2);
                        std::memcpy(&vbits, &out[0].v[(e0 + i) * 2u], 2);
                        ak.bf(kbits, y[i], e0 + i, 8e-3, 1);
                        v_bad += (vbits != vs_[i]);
                        kb[i] = b2f(kbits);
                        vb[i] = b2f(vs_[i]);
                    }
                    if (nkv != 1u) continue;
                    float kam = 0.0f, vam = 0.0f;
                    for (size_t i = 0; i < HD; ++i) {
                        kam = std::max(kam, std::isfinite(kb[i]) ? std::fabs(kb[i]) : 0.0f);
                        vam = std::max(vam, std::isfinite(vb[i]) ? std::fabs(vb[i]) : 0.0f);
                    }
                    const size_t sidx = size_t(lay.pt_h[size_t(slot[t]) * max_pages + size_t(pos[t]) / 256u]) *
                                            (q4_align256(256u * nkv * 4u) / 4u) +
                                        size_t(pos[t] % 256) * nkv + h;
                    // FP8: scale = max(amax / 448, 1e-12) bit-exact; decoded codes within E4M3 rounding.
                    {
                        const float ksc = std::max(kam / 448.0f, 1.0e-12f), vsc = std::max(vam / 448.0f, 1.0e-12f);
                        sc_bad += (out[1].ks[sidx] != ksc) + (out[1].vs[sidx] != vsc);
                        for (size_t i = 0; i < HD; ++i) {
                            const uint8_t kc = out[1].k[e0 + i], vc = out[1].v[e0 + i];
                            a8.ok((kc & 0x7Fu) != 0x7Fu &&
                                      std::fabs(fp8_dec(kc) * ksc - kb[i]) <= 0.0625 * std::fabs(kb[i]) + ksc * 0x1p-10,
                                  e0 + i, fp8_dec(kc) * ksc, kb[i]);
                            a8.ok((vc & 0x7Fu) != 0x7Fu &&
                                      std::fabs(fp8_dec(vc) * vsc - vb[i]) <= 0.0625 * std::fabs(vb[i]) + vsc * 0x1p-10,
                                  e0 + i, fp8_dec(vc) * vsc, vb[i]);
                        }
                    }
                    // INT8: scale = max(amax * (1 / 127), 1e-12), code = clamp(rne(x / scale), -127, 127): exact.
                    {
                        const float ksc = std::max(kam * (1.0f / 127.0f), 1.0e-12f);
                        const float vsc = std::max(vam * (1.0f / 127.0f), 1.0e-12f);
                        sc_bad += (out[2].ks[sidx] != ksc) + (out[2].vs[sidx] != vsc);
                        const auto code = [](float x, float sc) {
                            const float xf = std::isfinite(x) ? x : 0.0f;
                            const float r  = std::fmin(std::fmax(xf / sc, -127.0f), 127.0f);
                            return static_cast<uint8_t>(static_cast<int8_t>(std::nearbyint(r)));
                        };
                        for (size_t i = 0; i < HD; ++i) {
                            q8_bad += (out[2].k[e0 + i] != code(kb[i], ksc)) + (out[2].v[e0 + i] != code(vb[i], vsc));
                        }
                    }
                }
            }
            aq.finish();
            ak.finish();
            if (nkv == 1u) a8.finish();
            CHECK(gate_bad == 0u);
            CHECK(v_bad == 0u);
            CHECK(q8_bad == 0u);
            CHECK(sc_bad == 0u);
            std::printf("  %s   p14 rope gate / BF16 V exact, INT8 codes exact, FP8 / INT8 scales exact%s (bad %zu/%zu/%zu/%zu)\n",
                        (gate_bad | v_bad | q8_bad | sc_bad) == 0u ? "ok" : "FAIL", tg.c_str(), gate_bad, v_bad, q8_bad,
                        sc_bad);
        }

        // 16 B alignment is now part of the contract.
        {
            const uint32_t T  = 1u;
            auto           b  = make_batch({0, 1}, {-1}, {-1}, {5}, {0});
            auto           kv = p14w2_make_kv(0u, slots, max_pages, nkv);
            auto dqg = dalloc(T * row * 4u + 16u), dk = dalloc(T * nkv * HD * 2u), dv = dalloc(T * nkv * HD * 2u);
            auto dqw = dup(qw), dkw = dup(kw), dq = dalloc(T * row * 2u + 16u), dg = dalloc(T * row * 2u);
            CHECK(!launch_gqa_split_q_gate_rope(*gpu.st, b.b, gd, dqg.view(8u, T * row * 4u), dk.view(), dv.view(),
                                                dqw.view(), dkw.view(), kv.view, dq.view(), dg.view())
                       .ok());
            CHECK(!launch_gqa_split_q_gate_rope(*gpu.st, b.b, gd, dqg.view(0, T * row * 4u), dk.view(), dv.view(),
                                                dqw.view(), dkw.view(), kv.view, dq.view(8u, T * row * 2u), dg.view())
                       .ok());
        }
    }
}

void test_p14_w2() {
    std::printf("[p14-w2] fast router / top-k, mHC (default mode 0 + opt-in WMMA), GQA split-K, GDN fused qk-norm, "
                "vectorized GQA norm + RoPE\n");
    // MAGNETO_Q4_HC_WMMA_EXACT pinned explicitly to the shipped default (0) for the whole suite (p14w2_mhc re-pins per
    // section, covering 0 / 1 / 2) and restored to the env / default (-1) before returning. Workspaces come from dalloc
    // (zero-filled once by memset_async at allocation; the mHC done slice needs no further host init).
    hc_set_wmma_exact_override_for_test(0);
    p14w2_router();
    p14w2_topk();
    p14w2_mhc();
    p14w2_gqa();
    p14w2_gdn();
    p14w2_rope();
    hc_set_wmma_exact_override_for_test(-1);
}
