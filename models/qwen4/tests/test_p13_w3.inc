// models/qwen4/tests/test_p13_w3.inc — [P13-W3] rows_exact WMMA mHC (single-read split-K=16) + split-K BF16-WMMA router.
//
// Textually included by test_qwen4_kernels_gpu.cpp AFTER its helper section (it needs `gpu`, `dalloc`, `dup`, `dl`,
// `sync`, `CHECK`, `CHECK_OK`, `check_bits`, `Acc`, `Rng`, `rand_bf16`, `uni_bf16`, `b2f`, `f2b`, `rel_l2`, `silu`,
// `sigm`); the includer adds `test_p13_w3_mhc_router_wmma();` to its test list. Every device interaction goes through the
// frozen HAL like the rest of that file (zero HIP headers). All setters / launchers used here are declared in
// models/qwen4/kernels/qwen4_kernels.hpp.
//
// Asserts (see each section):
//   A. mHC (hc_wmma_exact_supported, MAGNETO_Q4_HC_WMMA_EXACT pinned ON, INT8 shadows):
//      A1  launch_hc_read / launch_hc_mixer: T = 16 vs FP64 (dequantized INT8 shadows + BF16 w_inj), and the SAME bits for
//          M = 1 == 4 == 8 == 16 (prefix rows) and for single rows r in {0, 1, 7, 8, 15} computed ALONE (T = 1); also
//          T = 17 / 33 (16-token groups): prefix and rows 16, 17, 32 alone.
//      A2  Class F-i8 (launch_hc_read_f / launch_hc_mixer_f, T = 9, 12, 16) == Class X, bit for bit.
//      A3  launch_hc_write_read (modes 1 and 2, BF16 / F32 y, T = 1, 4, 8, 16, two chained steps) == launch_hc_write +
//          launch_hc_read bit for bit, and its T-row prefix == the T = 16 run.
//   B. router (launch_q4_router_bf16_wmma): FP64 reference, M = 1..16 bit-identical to M = 16, rows alone, SK = 4 and 8,
//      argument validation, MAGNETO_Q4_ROUTER_WMMA helper + override.

struct P13W3HcRef {
    std::vector<double> x;    // [T, H]   mean_s(sigmoid(W_up d) * hn)
    std::vector<double> inj;  // [T, HC]  2 * sigmoid(W_inj hn / hc)
    std::vector<double> dws;  // [T, LR]  silu(W_down hn / hc)
};

// FP64 collapse over the dequantized per-row INT8 shadows (the weights the kernels actually read) and BF16 w_inj.
inline void p13w3_hc_ref(size_t T, size_t H, size_t HC, size_t LR, const std::vector<uint16_t>& h,
                         const std::vector<uint16_t>& nw_b, const std::vector<int8_t>& wd_q,
                         const std::vector<float>& wd_s, const std::vector<int8_t>& wu_q, const std::vector<float>& wu_s,
                         const std::vector<uint16_t>& wi_b, P13W3HcRef& out) {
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
            const int8_t* row = &wd_q[rr * N];
            for (size_t k = 0; k < N; ++k) acc += static_cast<double>(row[k]) * hn[k];
            d[rr]                  = silu(acc * static_cast<double>(wd_s[rr]) / static_cast<double>(HC));
            out.dws[t * LR + rr] = d[rr];
        }
        for (size_t i = 0; i < N; ++i) {
            double u = 0.0;
            const int8_t* row = &wu_q[i * LR];
            for (size_t rr = 0; rr < LR; ++rr) u += static_cast<double>(row[rr]) * d[rr];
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

struct P13W3ReadOut {
    std::vector<uint16_t> x, xm;
    std::vector<float>    inj, dws;
};

void test_p13_w3_mhc_router_wmma() {
    std::printf("[p13-w3] rows_exact WMMA mHC (split-K=16, T=1..16) + split-K BF16-WMMA router (M=1==4==8==16)\n");
    Rng          r(0x13A3ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    // ------------------------------------------------------------------------------------------------ A. mHC
    const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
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

    hc_set_wmma_exact_override_for_test(1);
    hc_set_int8_direct_override_for_test(0);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_i8_wmma_hilo_override_for_test(1);
    hc_set_norm_x_override_for_test(0);  // Class X and Class F share launch_zero_centered_rmsnorm => identical hn

    // One launch_hc_read + launch_hc_mixer over `hview` (T rows) with its own outputs / workspace.
    const auto run_read = [&](const DeviceView& hview, uint32_t T) {
        P13W3ReadOut o;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK(hc_wmma_exact_supported(hw, hview, dx.view(), T, true));
        CHECK(hc_wmma_exact_supported(hw, hview, dx.view(), T, false));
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

    // ---- A1: T = 16 accuracy vs FP64, then M = 1 == 4 == 8 == 16 and rows alone ----
    {
        const uint32_t T16 = 16u;
        const auto     h16 = rand_bf16(r, size_t(T16) * N, 1.5);
        auto           dh16 = dup(h16);
        const P13W3ReadOut ref16 = run_read(dh16.view(), T16);

        P13W3HcRef fp;
        p13w3_hc_ref(T16, H, HC, LR, h16, nw_b, wd_q, wd_s, wu_q, wu_s, wi_b, fp);
        {
            Acc ax("p13 hc_read x vs FP64"), am("p13 hc_mixer x vs FP64"), ai("p13 hc_read inj vs FP64");
            for (size_t i = 0; i < size_t(T16) * H; ++i) {
                ax.bf(ref16.x[i], fp.x[i], i, 2e-3, 1);
                am.bf(ref16.xm[i], fp.x[i], i, 2e-3, 1);
            }
            for (size_t i = 0; i < size_t(T16) * HC; ++i) ai.f32(ref16.inj[i], fp.inj[i], i, 1e-4, 1e-6);
            ax.finish();
            am.finish();
            ai.finish();
            const double rl2 = rel_l2(ref16.dws.data(), fp.dws.data(), fp.dws.size());
            CHECK(rl2 <= 2e-4);
            std::printf("  ok   p13 hc dws (silu(W_down hn / 4)) T=16 rel_l2 vs FP64 = %.3e\n", rl2);
        }

        for (const uint32_t T : {1u, 4u, 8u}) {
            const P13W3ReadOut o = run_read(dh16.view(0, uint64_t(T) * N * 2u), T);
            const std::string  tg = " M=" + std::to_string(T) + " vs M=16 prefix";
            check_bits(("p13 hc_read x" + tg).c_str(), o.x.data(), ref16.x.data(), size_t(T) * H * 2u);
            check_bits(("p13 hc_mixer x" + tg).c_str(), o.xm.data(), ref16.xm.data(), size_t(T) * H * 2u);
            check_bits(("p13 hc_read inj" + tg).c_str(), o.inj.data(), ref16.inj.data(), size_t(T) * HC * 4u);
            check_bits(("p13 hc_read dws" + tg).c_str(), o.dws.data(), ref16.dws.data(), size_t(T) * LR * 4u);
        }
        for (const uint32_t row : {0u, 1u, 7u, 8u, 15u}) {
            const P13W3ReadOut o  = run_read(dh16.view(uint64_t(row) * N * 2u, uint64_t(N) * 2u), 1u);
            const std::string  tg = " row " + std::to_string(row) + " alone (T=1) vs T=16";
            check_bits(("p13 hc_read x" + tg).c_str(), o.x.data(), &ref16.x[size_t(row) * H], H * 2u);
            check_bits(("p13 hc_mixer x" + tg).c_str(), o.xm.data(), &ref16.xm[size_t(row) * H], H * 2u);
            check_bits(("p13 hc_read inj" + tg).c_str(), o.inj.data(), &ref16.inj[size_t(row) * HC], HC * 4u);
            check_bits(("p13 hc_read dws" + tg).c_str(), o.dws.data(), &ref16.dws[size_t(row) * LR], LR * 4u);
        }

        // ---- T > 16 (16-token groups): the first 16 rows of a T = 33 launch == the T = 16 run, T = 17 == its prefix, and
        // rows of the later groups (16, 17, 32) computed alone are bit-identical (Class X: a row never depends on T) ----
        {
            std::vector<uint16_t> h33 = h16;
            const auto            ext = rand_bf16(r, size_t(17) * N, 1.5);
            h33.insert(h33.end(), ext.begin(), ext.end());
            auto dh33 = dup(h33);
            const P13W3ReadOut o33 = run_read(dh33.view(), 33u);
            check_bits("p13 hc_read x T=33 rows 0..15 vs T=16", o33.x.data(), ref16.x.data(), size_t(16) * H * 2u);
            check_bits("p13 hc_mixer x T=33 rows 0..15 vs T=16", o33.xm.data(), ref16.xm.data(), size_t(16) * H * 2u);
            check_bits("p13 hc_read inj T=33 rows 0..15 vs T=16", o33.inj.data(), ref16.inj.data(), size_t(16) * HC * 4u);
            check_bits("p13 hc_read dws T=33 rows 0..15 vs T=16", o33.dws.data(), ref16.dws.data(), size_t(16) * LR * 4u);
            const P13W3ReadOut o17 = run_read(dh33.view(0, uint64_t(17) * N * 2u), 17u);
            check_bits("p13 hc_read x T=17 vs T=33 prefix", o17.x.data(), o33.x.data(), size_t(17) * H * 2u);
            check_bits("p13 hc_mixer x T=17 vs T=33 prefix", o17.xm.data(), o33.xm.data(), size_t(17) * H * 2u);
            check_bits("p13 hc_read inj T=17 vs T=33 prefix", o17.inj.data(), o33.inj.data(), size_t(17) * HC * 4u);
            for (const uint32_t row : {16u, 17u, 32u}) {
                const P13W3ReadOut o  = run_read(dh33.view(uint64_t(row) * N * 2u, uint64_t(N) * 2u), 1u);
                const std::string  tg = " row " + std::to_string(row) + " alone (T=1) vs T=33";
                check_bits(("p13 hc_read x" + tg).c_str(), o.x.data(), &o33.x[size_t(row) * H], H * 2u);
                check_bits(("p13 hc_mixer x" + tg).c_str(), o.xm.data(), &o33.xm[size_t(row) * H], H * 2u);
                check_bits(("p13 hc_read inj" + tg).c_str(), o.inj.data(), &o33.inj[size_t(row) * HC], HC * 4u);
                check_bits(("p13 hc_read dws" + tg).c_str(), o.dws.data(), &o33.dws[size_t(row) * LR], LR * 4u);
            }
        }

        // ---- A2: Class F-i8 == Class X for the same rows (T = 9, 12, 16), with the shipping norm (k_hc_norm_w32_x) AND
        // the launch_zero_centered_rmsnorm one: the hn of both is 0-bit-diff, so the whole collapse must be ----
        HipBlasLtContext& bl = gpu.dev->blaslt();
        for (const int norm_x : {0, -1}) {
          hc_set_norm_x_override_for_test(norm_x);
          for (const uint32_t T : {9u, 12u, 16u}) {
            const P13W3ReadOut ox = run_read(dh16.view(0, uint64_t(T) * N * 2u), T);
            auto dxf = dalloc(size_t(T) * H * 2u), dxmf = dalloc(size_t(T) * H * 2u), dinjf = dalloc(size_t(T) * HC * 4u);
            auto wsf = dalloc(hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh16.view(0, uint64_t(T) * N * 2u), dxf.view(), dinjf.view(),
                                      wsf.view(), T));
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh16.view(0, uint64_t(T) * N * 2u), dxmf.view(), wsf.view(), T));
            sync();
            const auto xf  = dl<uint16_t>(dxf.view(), size_t(T) * H);
            const auto xmf = dl<uint16_t>(dxmf.view(), size_t(T) * H);
            const auto inf = dl<float>(dinjf.view(), size_t(T) * HC);
            const std::string tg = " T=" + std::to_string(T) + (norm_x == 0 ? " norm_x=0" : " norm_x=default") +
                                   " (Class F-i8 vs Class X)";
            check_bits(("p13 hc_read_f x" + tg).c_str(), xf.data(), ox.x.data(), size_t(T) * H * 2u);
            check_bits(("p13 hc_mixer_f x" + tg).c_str(), xmf.data(), ox.xm.data(), size_t(T) * H * 2u);
            check_bits(("p13 hc_read_f inj" + tg).c_str(), inf.data(), ox.inj.data(), size_t(T) * HC * 4u);
          }
        }
        hc_set_norm_x_override_for_test(0);
    }

    // ---- A3: fused write + read == unfused pair, T-row prefix == T = 16 run ----
    hc_set_norm_x_override_for_test(-1);
    for (const bool y_bf16 : {true, false}) {
        const Q4DType ydt = y_bf16 ? Q4DType::BF16 : Q4DType::F32;
        const size_t  Tm  = 16;
        const auto    h0  = rand_bf16(r, Tm * N, 1.5);
        std::vector<float> inj0(Tm * HC);
        for (auto& v : inj0) v = static_cast<float>(r.sym(1.5));
        // Two write operands: step 2's write consumes the gains (inj) and residual step 1's p2 / write left behind.
        std::vector<uint16_t> y_bf[2];
        std::vector<float>    y_f32[2];
        for (int step = 0; step < 2; ++step) {
            if (y_bf16) {
                y_bf[step] = rand_bf16(r, Tm * H, 1.0);
            } else {
                y_f32[step].resize(Tm * H);
                for (auto& v : y_f32[step]) v = static_cast<float>(r.gauss());
            }
        }
        const size_t ysz = y_bf16 ? 2u : 4u;

        struct FusedOut {
            std::vector<uint16_t> h[2], x[2];
            std::vector<float>    inj[2];
        };
        // fused == true: launch_hc_write_read under hc_fuse_write_norm override `mode`; false: explicit write + read.
        const auto run = [&](uint32_t T, bool fused, int mode) {
            FusedOut o;
            hc_set_fuse_write_norm_override_for_test(mode);
            std::vector<uint16_t> hT(h0.begin(), h0.begin() + std::ptrdiff_t(T * N));
            std::vector<float>    iT(inj0.begin(), inj0.begin() + std::ptrdiff_t(T * HC));
            auto dh = dup(hT), dinj = dup(iT);
            DeviceBuffer dy[2];
            for (int step = 0; step < 2; ++step) {
                if (y_bf16) {
                    dy[step] = dup(std::vector<uint16_t>(y_bf[step].begin(), y_bf[step].begin() + std::ptrdiff_t(T * H)));
                } else {
                    dy[step] = dup(std::vector<float>(y_f32[step].begin(), y_f32[step].begin() + std::ptrdiff_t(T * H)));
                }
            }
            auto dx = dalloc(size_t(T) * H * 2u);
            auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            for (int step = 0; step < 2; ++step) {
                const DeviceView yv = dy[step].view(0, uint64_t(T) * H * ysz);
                if (fused) {
                    CHECK(hc_write_read_supported(hw, dh.view(), yv, ydt, dinj.view(), dx.view(), ws.view(), T));
                    CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), yv, ydt, dinj.view(), dx.view(), ws.view(), T));
                } else {
                    CHECK_OK(launch_hc_write(*gpu.st, dh.view(), yv, ydt, dinj.view(), T));
                    CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
                }
                sync();
                o.h[step]   = dl<uint16_t>(dh.view(), size_t(T) * N);
                o.x[step]   = dl<uint16_t>(dx.view(), size_t(T) * H);
                o.inj[step] = dl<float>(dinj.view(), size_t(T) * HC);
            }
            return o;
        };

        const FusedOut full = run(16u, /*fused=*/true, 1);
        for (const uint32_t T : {1u, 4u, 8u, 16u}) {
            const FusedOut un = run(T, /*fused=*/false, 0);
            for (const int mode : {1, 2}) {
                const FusedOut fu = run(T, /*fused=*/true, mode);
                for (int step = 0; step < 2; ++step) {
                    const std::string tg = std::string(y_bf16 ? " BF16" : " F32") + " T=" + std::to_string(T) +
                                           " mode " + std::to_string(mode) + " step " + std::to_string(step + 1);
                    check_bits(("p13 write_read h vs unfused" + tg).c_str(), fu.h[step].data(), un.h[step].data(),
                               size_t(T) * N * 2u);
                    check_bits(("p13 write_read x vs unfused" + tg).c_str(), fu.x[step].data(), un.x[step].data(),
                               size_t(T) * H * 2u);
                    check_bits(("p13 write_read inj vs unfused" + tg).c_str(), fu.inj[step].data(),
                               un.inj[step].data(), size_t(T) * HC * 4u);
                }
            }
            const FusedOut f1 = run(T, /*fused=*/true, 1);
            for (int step = 0; step < 2; ++step) {
                const std::string tg = std::string(y_bf16 ? " BF16" : " F32") + " M=" + std::to_string(T) +
                                       " vs M=16 step " + std::to_string(step + 1);
                check_bits(("p13 write_read h" + tg).c_str(), f1.h[step].data(), full.h[step].data(),
                           size_t(T) * N * 2u);
                check_bits(("p13 write_read x" + tg).c_str(), f1.x[step].data(), full.x[step].data(),
                           size_t(T) * H * 2u);
                check_bits(("p13 write_read inj" + tg).c_str(), f1.inj[step].data(), full.inj[step].data(),
                           size_t(T) * HC * 4u);
            }
        }
    }
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_i8_wmma_hilo_override_for_test(-1);
    hc_set_int8_direct_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);

    // ------------------------------------------------------------------------------------------------ B. router
    {
        const uint32_t E = 256u, K = 2048u, Mmax = 16u;
        const auto     rw = rand_bf16(r, size_t(E) * K, 0.02);
        const auto     rx = rand_bf16(r, size_t(Mmax) * K, 1.0);
        auto           drw = dup(rw), drx = dup(rx);

        std::vector<double> ref(size_t(Mmax) * E, 0.0);
        for (uint32_t m = 0; m < Mmax; ++m) {
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(b2f(rx[size_t(m) * K + k])) * static_cast<double>(b2f(rw[size_t(e) * K + k]));
                }
                ref[size_t(m) * E + e] = acc;
            }
        }

        for (const uint32_t sk : {8u, 4u}) {
            const std::string skt = " SK=" + std::to_string(sk);
            const auto run_router = [&](const DeviceView& xv, uint32_t m) {
                auto dy = dalloc(size_t(m) * E * 4u);
                CHECK_OK(launch_q4_router_bf16_wmma(*gpu.st, xv, drw.view(), dy.view(), m, E, K, sk));
                sync();
                return dl<float>(dy.view(), size_t(m) * E);
            };
            const auto y16 = run_router(drx.view(), Mmax);
            {
                Acc a(("p13 router vs FP64" + skt).c_str());
                for (size_t i = 0; i < y16.size(); ++i) a.f32(y16[i], ref[i], i, 1e-5, 2e-5);
                a.finish();
                const double rl2 = rel_l2(y16.data(), ref.data(), y16.size());
                CHECK(rl2 <= 1e-5);
                std::printf("  ok   p13 router%s rel_l2 vs FP64 = %.3e\n", skt.c_str(), rl2);
            }
            for (uint32_t m = 1; m <= Mmax; ++m) {
                const auto ym = run_router(drx.view(0, uint64_t(m) * K * 2u), m);
                check_bits(("p13 router" + skt + " M=" + std::to_string(m) + " vs M=16 prefix").c_str(), ym.data(),
                           y16.data(), size_t(m) * E * 4u);
            }
            for (const uint32_t row : {0u, 5u, 15u}) {
                const auto y1 = run_router(drx.view(uint64_t(row) * K * 2u, uint64_t(K) * 2u), 1u);
                check_bits(("p13 router" + skt + " row " + std::to_string(row) + " alone vs M=16").c_str(), y1.data(),
                           &y16[size_t(row) * E], size_t(E) * 4u);
            }
        }

        // Argument validation (no launch happens).
        auto dy = dalloc(size_t(Mmax) * E * 4u);
        CHECK(!launch_q4_router_bf16_wmma(*gpu.st, drx.view(), drw.view(), dy.view(), 17u, E, K, 8u).ok());
        CHECK(!launch_q4_router_bf16_wmma(*gpu.st, drx.view(), drw.view(), dy.view(), 0u, E, K, 8u).ok());
        CHECK(!launch_q4_router_bf16_wmma(*gpu.st, drx.view(), drw.view(), dy.view(), 4u, E, K, 3u).ok());
        CHECK(!launch_q4_router_bf16_wmma(*gpu.st, drx.view(), drw.view(), dy.view(), 4u, E, 1024u, 8u).ok());
        CHECK(!launch_q4_router_bf16_wmma(*gpu.st, drx.view(), drw.view(), dy.view(), 4u, 250u, K, 8u).ok());

        q4_router_set_wmma_override_for_test(1);
        CHECK(q4_router_wmma_enabled());
        q4_router_set_wmma_override_for_test(0);
        CHECK(!q4_router_wmma_enabled());
        q4_router_set_wmma_override_for_test(-1);
    }
}
