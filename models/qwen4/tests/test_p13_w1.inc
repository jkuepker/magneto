// models/qwen4/tests/test_p13_w1.inc — Phase 13 [P13-W1] fused W4A8 `bm16` launches (0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG /
// `rand_*` helpers and the `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here). Defines:
//
//   void test_p13_w1_w4a8_fused_bm16();
//
// (A) dense: `k_exl3_w4a8_dense_bm16_fused` (`MAGNETO_EXL3_W4A8_BM16_FUSED` 0 / 1 / 2) x `MAGNETO_EXL3_W4A8_BM16_NOSK_N`
//     (default 4096 / off) x Split-K (heuristic / forced 4) x M = 1, 4, 8, 13, 16, K = 2048 / 4096, N = 2048 / 4096 /
//     8192 (+ K = 8192, N = 2048 / 8192: the `MAX_C = 8` instantiations), `mul24` (kb 4 / 6 / 8) + `mul1` (kb 4 / 6).
//     Reference = per-row `M = 1` SIMT (`gemv_m1_fused` for K <= 4096, `had_quant` + `gemv_simt` for K = 8192; fused
//     mode 0, `rows_exact`), anchored against the forced-SIMT M = 16 run. F32 bitwise for every combination, BF16 for
//     a subset. The fused-launch counter asserts the fused kernel REALLY ran wherever it must fit (K = 2048 any M;
//     K = 4096 M <= 8; K = 8192 M <= 4; forced SK = 4) and never ran where it is not routed (mode 0,
//     `M < wmma_min_m` in mode 1, PF = 1).
// (B) shared: `k_exl3_w4a8_shared_gu_fused` (`MAGNETO_EXL3_W4A8_SHARED_FUSED` 0 / 1 / 2) x M = 1, 4, 5, 8, 13, 16,
//     kb (gate / up) in {4, 6}, `mul24` + `mul1`, (K, I) = (2048, 512) production, (1536, 640) partial K-half 1,
//     (1024, 1280) empty K-half 1. Reference = per-row `M = 1` SIMT `shared_gu_sk` + `shared_gu_reduce` (fused mode 0).
//     `mid` BF16 bitwise; the sigmoid gate keeps the [10a-3] / [12-9b-2] tolerance (also reported bitwise).
// Every override touched here is reset to -1 at the end.

void test_p13_w1_w4a8_fused_bm16() {
    std::printf("[p13-w1] EXL3 W4A8 fused bm16: on-the-fly quant dense + NOSK + one-launch shared gate+up (0-bit-diff)...\n");
    Rng         r(13001);
    void* const st = gpu.st->native_handle();

    auto reset_hooks = []() {
        exl3_w4a8_set_bm16_fused_override_for_test(-1);
        exl3_w4a8_set_bm16_nosk_n_override_for_test(-1);
        exl3_w4a8_set_shared_fused_override_for_test(-1);
        exl3_w4a8_set_sk_override_for_test(-1);
        exl3_w4a8_set_bm16_pf_override_for_test(-1);
        exl3_w4a8_set_preq_override_for_test(-1);
        exl3_w4a8_set_atomic_sk_override_for_test(-1);
    };
    reset_hooks();
    // Tests below 0x5A-poison `d_ws` before each call, exercising mode 1 (upstream zeroing).
    exl3_w4a8_set_atomic_sk_override_for_test(1);

    // ------------------------------------------------------------------------------------------------------------
    // (A) Dense
    // ------------------------------------------------------------------------------------------------------------
    const struct {
        uint32_t kb;
        uint8_t  cb;
        bool     k8k; // also run the K = 8192 shapes (`MAX_C = 8` fused instantiations)
    } dcfgs[] = {
        {4u, kExl3CodebookMul24, true}, {6u, kExl3CodebookMul24, false}, {8u, kExl3CodebookMul24, false},
        {4u, kExl3CodebookMul1, true},  {6u, kExl3CodebookMul1, false},
    };
    const struct {
        uint32_t K, N;
        bool     k8k_only;
    } d_shapes[] = {
        {2048u, 2048u, false}, {2048u, 4096u, false}, {2048u, 8192u, false},
        {4096u, 2048u, false}, {4096u, 4096u, false}, {4096u, 8192u, false},
        {8192u, 2048u, true},  {8192u, 8192u, true},
    };

    for (const auto& cf : dcfgs) {
        for (const auto& shp : d_shapes) {
            if (shp.k8k_only && !cf.k8k) continue;
            const uint32_t K = shp.K, N = shp.N;
            {
                constexpr uint32_t M_max = 16u;
                const auto         tr    = rand_trellis(r, K, N, cf.kb);
                const auto         suh   = rand_f16_signs(r, K);
                const auto         svh   = rand_f16_scales(r, N, 0.04, 0.16);
                const auto         x     = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

                DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};

                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                DeviceBuffer   d_ws     = dalloc(ws_bytes);
                DeviceBuffer   d_ref    = dalloc(uint64_t(M_max) * N * 4u);
                DeviceBuffer   d_refb   = dalloc(uint64_t(M_max) * N * 2u);
                DeviceBuffer   d_simt   = dalloc(uint64_t(M_max) * N * 4u);
                DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);

                // Reference: per-row M = 1 fused SIMT GEMV (fusion off, heuristic SK, default PF), F32 and BF16.
                reset_hooks();
                exl3_w4a8_set_atomic_sk_override_for_test(1);
                exl3_w4a8_set_bm16_fused_override_for_test(0);
                exl3_w4a8_set_preq_override_for_test(0);
                for (uint32_t row = 0u; row < M_max; ++row) {
                    const void* xr = static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(row) * K * 2u;
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    launch_exl3_w4a8_dense(st, xr, wv, static_cast<uint8_t*>(d_ref.dev_ptr()) + uint64_t(row) * N * 4u,
                                           d_ws.dev_ptr(), 1u, true);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    launch_exl3_w4a8_dense(st, xr, wv, static_cast<uint8_t*>(d_refb.dev_ptr()) + uint64_t(row) * N * 2u,
                                           d_ws.dev_ptr(), 1u, false);
                }
                // Anchor: forced-SIMT M = 16 (`gemv_simt`, rows_exact) must equal the per-row M = 1 reference.
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_simt.dev_ptr(), d_ws.dev_ptr(), M_max, true, 4u,
                                       /*force_simt=*/true);
                sync();
                const auto ref  = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * N);
                const auto refb = dl<uint16_t>(d_refb.view(), static_cast<size_t>(M_max) * N);
                const auto simt = dl<float>(d_simt.view(), static_cast<size_t>(M_max) * N);
                size_t     nonfin = 0u, diff_anchor = 0u;
                for (size_t i = 0u; i < ref.size(); ++i) {
                    if (!std::isfinite(ref[i])) ++nonfin;
                    if (f32_bits(ref[i]) != f32_bits(simt[i])) ++diff_anchor;
                }
                CHECK(nonfin == 0u);
                CHECK(diff_anchor == 0u);

                size_t diff_f32 = 0u, diff_bf16 = 0u, fused_runs = 0u;
                for (int fmode : {0, 1, 2}) {
                    for (int nosk : {4096, 0}) {
                        for (int skf : {0, 4}) {
                            exl3_w4a8_set_bm16_fused_override_for_test(fmode);
                            exl3_w4a8_set_bm16_nosk_n_override_for_test(nosk);
                            exl3_w4a8_set_sk_override_for_test(skf);
                            for (uint32_t M : {1u, 4u, 8u, 13u, 16u}) {
                                // Fits the fused LDS cap for EVERY Split-K: K = 2048 any M (<= 33 KiB), K = 4096 M <= 8
                                // (<= 32.1 KiB), K = 8192 M <= 4 (<= 32.1 KiB); forced SK = 4 fits all of them.
                                const bool route     = (fmode == 2) || (fmode == 1 && M >= 4u);
                                const bool must_fuse = route && (K == 2048u || (K == 4096u && M <= 8u) ||
                                                                 (K == 8192u && M <= 4u) || skf >= 2);

                                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                                const uint64_t c0 = exl3_w4a8_fused_launch_count_for_test();
                                launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true, 4u,
                                                       /*force_simt=*/false);
                                const uint64_t dc = exl3_w4a8_fused_launch_count_for_test() - c0;
                                sync();
                                if (!route) CHECK(dc == 0u);
                                if (must_fuse) CHECK(dc == 1u);
                                fused_runs += static_cast<size_t>(dc);

                                const auto y = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
                                size_t     d = 0u;
                                for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                                    if (f32_bits(y[i]) != f32_bits(ref[i])) ++d;
                                }
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p13w1 dense kb=%u cb=%u K=%u N=%u fused=%d nosk=%d sk=%d M=%u "
                                                 "fused_launch=%llu diff=%zu\n",
                                                 cf.kb, cf.cb, K, N, fmode, nosk, skf, M,
                                                 static_cast<unsigned long long>(dc), d);
                                }
                                diff_f32 += d;

                                // BF16 output (heuristic SK only, M = 8 / 16).
                                if (skf == 0 && M >= 8u) {
                                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, false,
                                                           4u, /*force_simt=*/false);
                                    sync();
                                    const auto yb = dl<uint16_t>(d_y.view(), static_cast<size_t>(M) * N);
                                    size_t     db = 0u;
                                    for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                                        if (yb[i] != refb[i]) ++db;
                                    }
                                    if (db != 0u) {
                                        std::fprintf(stderr,
                                                     "  FAIL p13w1 dense bf16 kb=%u cb=%u K=%u N=%u fused=%d nosk=%d M=%u "
                                                     "diff=%zu\n",
                                                     cf.kb, cf.cb, K, N, fmode, nosk, M, db);
                                    }
                                    diff_bf16 += db;
                                }
                            }
                        }
                    }
                }
                CHECK(diff_f32 == 0u);
                CHECK(diff_bf16 == 0u);

                // `MAGNETO_EXL3_W4A8_BM16_PF=1` is the legacy anchor: no fused launch, still bit-identical.
                reset_hooks();
                exl3_w4a8_set_atomic_sk_override_for_test(1);
                exl3_w4a8_set_bm16_pf_override_for_test(1);
                exl3_w4a8_set_bm16_fused_override_for_test(2);
                size_t diff_pf1 = 0u;
                for (uint32_t M : {4u, 8u, 16u}) {
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    const uint64_t c0 = exl3_w4a8_fused_launch_count_for_test();
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true, 4u, false);
                    CHECK(exl3_w4a8_fused_launch_count_for_test() == c0);
                    sync();
                    const auto y = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
                    for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                        if (f32_bits(y[i]) != f32_bits(ref[i])) ++diff_pf1;
                    }
                }
                CHECK(diff_pf1 == 0u);
                reset_hooks();

                std::printf("  ok   p13w1 dense kb=%u cb=%u K=%u N=%u simt16_vs_m1=%zu (fused x nosk x sk x M) f32=%zu "
                            "bf16=%zu pf1=%zu fused_launches=%zu nonfinite=%zu\n",
                            cf.kb, cf.cb, K, N, diff_anchor, diff_f32, diff_bf16, diff_pf1, fused_runs, nonfin);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (B) Shared gate+up
    // ------------------------------------------------------------------------------------------------------------
    const struct {
        uint32_t kbg, kbu;
        uint8_t  cb;
    } scfgs[] = {
        {4u, 4u, kExl3CodebookMul24}, {6u, 6u, kExl3CodebookMul24}, {4u, 6u, kExl3CodebookMul24},
        {4u, 4u, kExl3CodebookMul1},  {6u, 6u, kExl3CodebookMul1},  {6u, 4u, kExl3CodebookMul1},
    };
    const std::pair<uint32_t, uint32_t> s_shapes[] = {{2048u, 512u}, {1536u, 640u}, {1024u, 1280u}};

    for (const auto& cf : scfgs) {
        for (const auto& sh : s_shapes) {
            constexpr uint32_t M_max = 16u;
            const uint32_t     K = sh.first, I = sh.second;
            const auto         tg = rand_trellis(r, K, I, cf.kbg), tu = rand_trellis(r, K, I, cf.kbu);
            const auto         gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K);
            const auto         gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
            const auto         x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
            const auto         gi = rand_bf16(r, K, 0.05);

            DeviceBuffer   d_tg = dup(tg), d_tu = dup(tu), d_gs = dup(gs), d_us = dup(us), d_gv = dup(gv), d_uv = dup(uv);
            DeviceBuffer   d_x = dup(x), d_gi = dup(gi);
            Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, cf.kbg, cf.cb};
            Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, cf.kbu, cf.cb};

            const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, I);
            DeviceBuffer   d_ws     = dalloc(ws_bytes);
            DeviceBuffer   d_mid1 = dalloc(uint64_t(M_max) * I * 2u), d_sg1 = dalloc(uint64_t(M_max) * 4u);
            DeviceBuffer   d_mid  = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);

            // Per-row M = 1 reference: SIMT `shared_gu_sk<.., 1>` + `shared_gu_reduce<.., false>` (fusion off).
            reset_hooks();
            exl3_w4a8_set_shared_fused_override_for_test(0);
            exl3_w4a8_set_atomic_sk_override_for_test(1);
            for (uint32_t m = 0u; m < M_max; ++m) {
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_shared_gate_up(st, static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u, gw,
                                                uw, d_gi.dev_ptr(),
                                                static_cast<uint8_t*>(d_mid1.dev_ptr()) + uint64_t(m) * I * 2u,
                                                static_cast<uint8_t*>(d_sg1.dev_ptr()) + uint64_t(m) * 4u,
                                                d_ws.dev_ptr(), 1u);
            }
            sync();
            const auto mid1 = dl<uint16_t>(d_mid1.view(), static_cast<size_t>(M_max) * I);
            const auto sg1  = dl<float>(d_sg1.view(), M_max);

            size_t diff = 0u, sg_bits = 0u, fused_runs = 0u;
            double max_sg = 0.0;
            auto   run_one = [&](int smode, uint32_t M, bool expect_fused, const char* tag) {
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                const uint64_t c0 = exl3_w4a8_fused_launch_count_for_test();
                launch_exl3_w4a8_shared_gate_up(st, d_x.dev_ptr(), gw, uw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                d_sg.dev_ptr(), d_ws.dev_ptr(), M);
                const uint64_t dc = exl3_w4a8_fused_launch_count_for_test() - c0;
                CHECK(dc == (expect_fused ? 1u : 0u));
                fused_runs += static_cast<size_t>(dc);
                sync();
                const auto mid = dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I);
                const auto sg  = dl<float>(d_sg.view(), M);
                size_t     d   = 0u;
                for (size_t i = 0u; i < static_cast<size_t>(M) * I; ++i) {
                    if (mid[i] != mid1[i]) ++d;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    max_sg = std::max<double>(max_sg, std::fabs(static_cast<double>(sg[m]) - sg1[m]));
                    if (f32_bits(sg[m]) != f32_bits(sg1[m])) ++sg_bits;
                }
                if (d != 0u) {
                    std::fprintf(stderr, "  FAIL p13w1 shared %s kb=%u/%u cb=%u K=%u I=%u mode=%d M=%u diff=%zu\n", tag,
                                 cf.kbg, cf.kbu, cf.cb, K, I, smode, M, d);
                }
                diff += d;
            };

            for (int smode : {0, 1, 2}) {
                exl3_w4a8_set_shared_fused_override_for_test(smode);
                for (uint32_t M : {1u, 4u, 5u, 8u, 13u, 16u}) {
                    const bool route = (smode == 2) || (smode == 1 && M > 4u);
                    run_one(smode, M, route, "fused");
                }
            }
            // PF = 1 (legacy anchor) bypasses the fusion even in mode 2.
            exl3_w4a8_set_bm16_pf_override_for_test(1);
            exl3_w4a8_set_shared_fused_override_for_test(2);
            for (uint32_t M : {4u, 8u, 16u}) run_one(2, M, /*expect_fused=*/false, "pf1");
            reset_hooks();
            exl3_w4a8_set_atomic_sk_override_for_test(1);

            CHECK(diff == 0u);
            CHECK(max_sg < 1e-6);
            std::printf("  ok   p13w1 shared kb=%u/%u cb=%u K=%u I=%u (mode x M) diff_vs_m1=%zu max_sg_diff=%.2e "
                        "sg_bitdiff=%zu fused_launches=%zu\n",
                        cf.kbg, cf.kbu, cf.cb, K, I, diff, max_sg, sg_bits, fused_runs);
        }
    }
    reset_hooks();
}
