// models/qwen4/tests/test_p14_w1.inc — Phase 14 [P14-W1] W4A8 atomic Split-K, multi-projection launches and the
// single-pass `int64` routed-MoE accumulator (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG /
// `rand_*` helpers and the `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here), e.g. right after
// `#include "test_p13_w1.inc"`; then call `test_p14_w1_w4a8_atomic_multi_i64();` from `main()`. Defines:
//
//   void test_p14_w1_w4a8_atomic_multi_i64();
//
// (A) dense atomic Split-K (`MAGNETO_EXL3_W4A8_ATOMIC_SK` 0 / 1 / 2) x Split-K (heuristic / forced 4) x M = 1, 2, 4, 8,
//     16, 24, 40 (+ forced-SIMT M = 8 / 16) x KB 4 / 6 x `mul24` / `mul1` x (K, N) = (2048, 2048), (2048, 512), (4096, 1024),
//     5 iterations on ONE workspace with ascending M and interleaved off / on runs (production reuse pattern).
//     Reference = ATOMIC_SK = 0 (separate `sk_reduce_had[_zs]`), F32 bitwise for every run, BF16 for M = 8.
//     Every mode-1 / mode-2 run must leave `done[256]` (first 1024 B of the workspace) all-zero; on odd iterations the
//     mode-1 runs first POISON `done` with 0xFF bytes (the quantizers must re-zero it, incl. the M = 1 route).
//     The pre-quantized API (`launch_exl3_w4a8_preq` + `launch_exl3_w4a8_dense_preq`, M = 1 / 4) is checked too.
// (B) shared gate+up (`bm16` chain, `MAGNETO_EXL3_W4A8_SHARED_FUSED = 0`) atomic on vs off, M = 5, 8, 16, Split-K
//     heuristic / forced 1 (SK == 1 in-kernel epilogue) / forced 4, `mid` BF16 bitwise, `done` zero after every call.
// (C) `launch_exl3_w4a8_dense_multi` vs `MAGNETO_EXL3_W4A8_MULTI = 0` (sequential `launch_exl3_w4a8_dense`): 2 / 3 / 4
//     targets of different N (one BF16 output), M = 1, 2 (SIMT -> must fall back), 4, 8, 16, 33, heuristic + forced SK,
//     the `nb_total >= 64` (SK = 1) shape, plus count = 1 and heterogeneous-codebook fallbacks. The multi launch counter
//     asserts exactly where the fused path ran.
// (D) routed MoE `MAGNETO_EXL3_W4A8_MOE_I64` 0 / 1 / 2, M = 1 (SIMT), 4, 8, 16 (dedup; PREQ 0 = SIMT dedup, 1 = WMMA
//     dedup), 128 (grouped WMMA, BM = 64 and BM = 128), 4 iterations each. Normal magnitude: mode 1 (on a POISONED
//     workspace) and mode 2 (fresh zeroed workspace per M, no memset between iterations) are bitwise equal to mode 0.
//     Large magnitude (the `int32` path overflows into its 65536-scale replay): mode 1 / 2 finite, bitwise stable over
//     the iterations, bitwise equal to each other, and within rounding tolerance of mode 0.
// (E) [P14b] fixed-offset MoE header: MOE_I64 = 2 on ONE workspace zeroed once, interleaved M = 34, 8, 1, 16, 4, 34,
//     then 80 (> 64: memset path), 16, 4 (MOE_I64 = 0 call), 1, 80, 34, 8 (x 2 rounds, K = 2048: grouped WMMA / dedup /
//     SIMT Split-K), NO test memsets between calls, x PREQ 0 / 1 x DEDUP_OPT 1 / 0 -> 0-bit-diff vs MOE_I64 = 1 on a
//     poisoned workspace.
// (F) [P14b] DEDUP_OPT parity: (opt, i64) in {(1,0), (1,1), (1,2), (0,2), (0,0)} vs (0,1), M = 1, 2, 3 (SIMT Split-K
//     `simt_w13_sk`: 4-deep stream, fused vs legacy `simt_w13_epi`), 4, 8, 16 (dedup: `dedup_w13` prefetch, PREQ 0;
//     preq + WMMA dedup, PREQ 1), both codebooks -> 0-bit-diff.
// (G) [P14b] ATOMIC_SK = 2 fused `shared_gu_sk` + `shared_gu_reduce` (M = 1..4, SK heuristic / 1 / 4) vs ATOMIC_SK = 0,
//     `mid` BF16 + sigmoid gate bitwise, `done[]` all-zero after every call on the once-zeroed workspace.
// Every override touched here is reset to -1 at the end.

[[maybe_unused]] void test_p14_w1_w4a8_atomic_multi_i64() {
    std::printf("[p14-w1] EXL3 W4A8 atomic Split-K + multi-projection + int64 MoE (0-bit-diff)...\n");
    Rng         r(14001);
    void* const st = gpu.st->native_handle();

    auto reset_hooks = []() {
        exl3_w4a8_set_atomic_sk_override_for_test(-1);
        exl3_w4a8_set_multi_override_for_test(-1);
        exl3_w4a8_moe_set_i64_override_for_test(-1);
        exl3_w4a8_set_sk_override_for_test(-1);
        exl3_w4a8_set_preq_override_for_test(-1);
        exl3_w4a8_set_bm16_fused_override_for_test(-1);
        exl3_w4a8_set_bm16_nosk_n_override_for_test(-1);
        exl3_w4a8_set_shared_fused_override_for_test(-1);
        exl3_w4a8_set_bm16_pf_override_for_test(-1);
        exl3_w4a8_moe_set_bm128_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_opt_override_for_test(-1);
        exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    };
    reset_hooks();

    // `done[256]` = the first 1024 B of a dense workspace: all-zero between launches.
    auto done_nonzero = [&](const DeviceBuffer& ws) -> size_t {
        sync();
        const auto d = dl<uint32_t>(ws.view(), 256u);
        size_t     n = 0u;
        for (uint32_t v : d) n += (v != 0u) ? 1u : 0u;
        return n;
    };
    auto poison_done = [&](const DeviceBuffer& ws) { CHECK_OK(gpu.st->memset_async(ws.view().slice(0, 1024u), 0xFF, 1024u)); };
    auto diff_f32 = [](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
        size_t d = 0u;
        for (size_t i = 0u; i < n; ++i) d += (f32_bits(a[i]) != f32_bits(b[i])) ? 1u : 0u;
        return d;
    };
    auto diff_u16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) {
        size_t d = 0u;
        for (size_t i = 0u; i < n; ++i) d += (a[i] != b[i]) ? 1u : 0u;
        return d;
    };

    // ------------------------------------------------------------------------------------------------------------
    // (A) Dense atomic Split-K
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } dcfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}, {4u, kExl3CodebookMul1}, {6u, kExl3CodebookMul1}};
        const std::pair<uint32_t, uint32_t> d_shapes[] = {{2048u, 2048u}, {2048u, 512u}, {4096u, 1024u}};
        // M = 24 / 40: the NM = 2 / NM = 4 (`kPf = 1`) `dense_bm16` instantiations (5+ reduce rows per wave).
        const uint32_t                      Ms[]       = {1u, 2u, 4u, 8u, 16u, 24u, 40u};
        constexpr uint32_t                  kNM        = 7u;
        constexpr uint32_t                  kIters     = 5u;

        for (const auto& cf : dcfgs) {
            for (const auto& shp : d_shapes) {
                constexpr uint32_t M_max = 40u;
                const uint32_t     K = shp.first, N = shp.second;
                const auto         tr  = rand_trellis(r, K, N, cf.kb);
                const auto         suh = rand_f16_signs(r, K);
                const auto         svh = rand_f16_scales(r, N, 0.04, 0.16);
                const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

                DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};

                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                DeviceBuffer   d_ws     = dalloc(ws_bytes);
                DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);

                reset_hooks();
                exl3_w4a8_set_bm16_fused_override_for_test(0); // exercise the `had_quant` + `dense_bm16` chain

                auto run = [&](uint32_t M, bool f32, bool simt) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, simt);
                    sync();
                };

                // References: ATOMIC_SK = 0 (separate reduce launches), heuristic SK.
                exl3_w4a8_set_atomic_sk_override_for_test(0);
                std::vector<std::vector<float>> ref(kNM);
                for (uint32_t mi = 0u; mi < kNM; ++mi) {
                    run(Ms[mi], true, false);
                    ref[mi] = dl<float>(d_y.view(), static_cast<size_t>(Ms[mi]) * N);
                }
                run(8u, false, false);
                const auto ref_b8 = dl<uint16_t>(d_y.view(), static_cast<size_t>(8u) * N);

                size_t d_on = 0u, d_off = 0u, d_simt = 0u, d_bf = 0u, dirty = 0u, runs = 0u;
                for (int skf : {0, 4}) {
                    exl3_w4a8_set_sk_override_for_test(skf);
                    for (int amode : {1, 2}) {
                        for (uint32_t it = 0u; it < kIters; ++it) {
                            for (uint32_t mi = 0u; mi < kNM; ++mi) {
                                const uint32_t M = Ms[mi];
                                const size_t   n = static_cast<size_t>(M) * N;
                                // Interleaved legacy run on the same workspace (dirties `part`, must stay exact).
                                exl3_w4a8_set_atomic_sk_override_for_test(0);
                                run(M, true, false);
                                d_off += diff_f32(dl<float>(d_y.view(), n), ref[mi], n);

                                exl3_w4a8_set_atomic_sk_override_for_test(amode);
                                if (amode == 1 && (it & 1u) != 0u) poison_done(d_ws);
                                run(M, true, false);
                                const size_t d = diff_f32(dl<float>(d_y.view(), n), ref[mi], n);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p14w1 atomic dense kb=%u cb=%u K=%u N=%u sk=%d mode=%d it=%u M=%u "
                                                 "diff=%zu\n",
                                                 cf.kb, cf.cb, K, N, skf, amode, it, M, d);
                                }
                                d_on += d;
                                dirty += done_nonzero(d_ws);
                                ++runs;
                            }
                            // Forced SIMT (`gemv_simt` MR = 8 / 16) and BF16 output.
                            for (uint32_t mi : {3u, 4u}) {
                                const size_t n = static_cast<size_t>(Ms[mi]) * N;
                                run(Ms[mi], true, true);
                                d_simt += diff_f32(dl<float>(d_y.view(), n), ref[mi], n);
                                dirty += done_nonzero(d_ws);
                            }
                            run(8u, false, false);
                            d_bf += diff_u16(dl<uint16_t>(d_y.view(), static_cast<size_t>(8u) * N), ref_b8,
                                             static_cast<size_t>(8u) * N);
                            dirty += done_nonzero(d_ws);
                        }
                    }
                }
                exl3_w4a8_set_sk_override_for_test(-1);

                // Pre-quantized API (M = 1 -> `gemv_m1_preq`, M = 4 -> `dense_bm16`), atomic 1 vs 0.
                size_t d_preq = 0u;
                for (uint32_t mi : {0u, 2u}) {
                    const uint32_t M = Ms[mi];
                    const size_t   n = static_cast<size_t>(M) * N;
                    for (int amode : {0, 1}) {
                        exl3_w4a8_set_atomic_sk_override_for_test(amode);
                        if (amode == 1) poison_done(d_ws);
                        launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, true);
                        launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true);
                        sync();
                        d_preq += diff_f32(dl<float>(d_y.view(), n), ref[mi], n);
                        dirty += done_nonzero(d_ws);
                    }
                }
                reset_hooks();

                CHECK(d_on == 0u);
                CHECK(d_off == 0u);
                CHECK(d_simt == 0u);
                CHECK(d_bf == 0u);
                CHECK(d_preq == 0u);
                CHECK(dirty == 0u);
                std::printf("  ok   p14w1 atomic dense kb=%u cb=%u K=%u N=%u runs=%zu on=%zu off=%zu simt=%zu bf16=%zu "
                            "preq=%zu done_dirty=%zu\n",
                            cf.kb, cf.cb, K, N, runs, d_on, d_off, d_simt, d_bf, d_preq, dirty);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (B) Shared gate+up (`bm16` chain) atomic Split-K
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kbg, kbu;
            uint8_t  cb;
        } scfgs[] = {{4u, 4u, kExl3CodebookMul24}, {6u, 4u, kExl3CodebookMul1}};
        const std::pair<uint32_t, uint32_t> s_shapes[] = {{2048u, 512u}, {1024u, 1280u}};
        const uint32_t                      Ms[]       = {5u, 8u, 16u};

        for (const auto& cf : scfgs) {
            for (const auto& sh : s_shapes) {
                constexpr uint32_t M_max = 16u;
                const uint32_t     K = sh.first, I = sh.second;
                const auto         tg = rand_trellis(r, K, I, cf.kbg), tu = rand_trellis(r, K, I, cf.kbu);
                const auto         gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K);
                const auto         gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
                const auto         x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                const auto         gi = rand_bf16(r, K, 0.05);

                DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_gs = dup(gs), d_us = dup(us), d_gv = dup(gv), d_uv = dup(uv);
                DeviceBuffer d_x = dup(x), d_gi = dup(gi);
                Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, cf.kbg, cf.cb};
                Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, cf.kbu, cf.cb};

                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, I);
                DeviceBuffer   d_ws     = dalloc(ws_bytes);
                DeviceBuffer   d_mid = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);

                auto run = [&](uint32_t M) {
                    CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                    launch_exl3_w4a8_shared_gate_up(st, d_x.dev_ptr(), gw, uw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                    d_sg.dev_ptr(), d_ws.dev_ptr(), M);
                    sync();
                    return dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I);
                };

                reset_hooks();
                exl3_w4a8_set_shared_fused_override_for_test(0);
                exl3_w4a8_set_atomic_sk_override_for_test(0);
                std::vector<std::vector<uint16_t>> ref;
                for (uint32_t M : Ms) ref.push_back(run(M));

                size_t d_on = 0u, dirty = 0u;
                for (int skf : {0, 1, 4}) {
                    exl3_w4a8_set_sk_override_for_test(skf);
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        for (uint32_t mi = 0u; mi < 3u; ++mi) {
                            const size_t n = static_cast<size_t>(Ms[mi]) * I;
                            exl3_w4a8_set_atomic_sk_override_for_test(0);
                            d_on += diff_u16(run(Ms[mi]), ref[mi], n);
                            exl3_w4a8_set_atomic_sk_override_for_test(1);
                            if ((it & 1u) != 0u) poison_done(d_ws);
                            const size_t d = diff_u16(run(Ms[mi]), ref[mi], n);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p14w1 atomic shared kb=%u/%u cb=%u K=%u I=%u sk=%d M=%u diff=%zu\n",
                                             cf.kbg, cf.kbu, cf.cb, K, I, skf, Ms[mi], d);
                            }
                            d_on += d;
                            dirty += done_nonzero(d_ws);
                        }
                    }
                }
                reset_hooks();
                CHECK(d_on == 0u);
                CHECK(dirty == 0u);
                std::printf("  ok   p14w1 atomic shared kb=%u/%u cb=%u K=%u I=%u (sk x iter x M) diff=%zu done_dirty=%zu\n",
                            cf.kbg, cf.kbu, cf.cb, K, I, d_on, dirty);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (C) Multi-projection launches vs sequential
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } mcfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul1}, {8u, kExl3CodebookMul24}};
        const std::vector<std::vector<uint32_t>> n_sets = {
            {2048u, 512u}, {1024u, 512u, 256u}, {2048u, 1024u, 512u, 512u}, {4096u, 4096u}};
        const uint32_t     Ms[] = {1u, 2u, 4u, 8u, 16u, 33u};
        constexpr uint32_t K    = 2048u;
        constexpr uint32_t M_max = 33u;

        for (const auto& cf : mcfgs) {
            for (const auto& ns : n_sets) {
                const uint32_t count = static_cast<uint32_t>(ns.size());
                uint32_t       max_n = 0u;
                for (uint32_t n : ns) max_n = std::max(max_n, n);
                const auto   x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                DeviceBuffer d_x = dup(x);

                std::vector<DeviceBuffer>        d_tr, d_suh, d_svh, d_y;
                std::vector<Exl3W4A8MultiTarget> tg(count);
                for (uint32_t t = 0u; t < count; ++t) {
                    d_tr.push_back(dup(rand_trellis(r, K, ns[t], cf.kb)));
                    d_suh.push_back(dup(rand_f16_signs(r, K)));
                    d_svh.push_back(dup(rand_f16_scales(r, ns[t], 0.04, 0.16)));
                    d_y.push_back(dalloc(uint64_t(M_max) * ns[t] * 4u));
                }
                for (uint32_t t = 0u; t < count; ++t) {
                    tg[t].w          = Exl3LinearView{d_tr[t].dev_ptr(), d_suh[t].dev_ptr(), d_svh[t].dev_ptr(), K, ns[t],
                                                      cf.kb, cf.cb};
                    tg[t].y_out      = d_y[t].dev_ptr();
                    tg[t].out_is_f32 = (t != 1u); // target 1 writes BF16
                }
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, max_n);
                DeviceBuffer   d_ws     = dalloc(ws_bytes);

                auto run_dl = [&](const std::vector<Exl3W4A8MultiTarget>& tv, uint32_t M) {
                    for (uint32_t t = 0u; t < tv.size(); ++t) {
                        CHECK_OK(gpu.st->memset_async(d_y[t].view(), 0xA5, uint64_t(M_max) * ns[t] * 4u));
                    }
                    launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tv.data(), static_cast<uint32_t>(tv.size()),
                                                 d_ws.dev_ptr(), M, 4u, false);
                    sync();
                    std::vector<std::vector<uint32_t>> out(tv.size());
                    for (uint32_t t = 0u; t < tv.size(); ++t) {
                        const size_t n = static_cast<size_t>(M) * ns[t];
                        if (tv[t].out_is_f32) {
                            out[t] = dl<uint32_t>(d_y[t].view(), n);
                        } else {
                            const auto b = dl<uint16_t>(d_y[t].view(), n);
                            out[t].assign(b.begin(), b.end());
                        }
                    }
                    return out;
                };
                auto diff_sets = [](const std::vector<std::vector<uint32_t>>& a,
                                    const std::vector<std::vector<uint32_t>>& b) {
                    size_t d = 0u;
                    for (size_t t = 0u; t < a.size(); ++t) {
                        for (size_t i = 0u; i < a[t].size(); ++i) d += (a[t][i] != b[t][i]) ? 1u : 0u;
                    }
                    return d;
                };

                reset_hooks();
                exl3_w4a8_set_bm16_fused_override_for_test(0);
                size_t d_multi = 0u, multi_runs = 0u, dirty = 0u, d_fb = 0u;
                for (int skf : {0, 4}) {
                    exl3_w4a8_set_sk_override_for_test(skf);
                    for (uint32_t M : Ms) {
                        exl3_w4a8_set_multi_override_for_test(0);
                        const auto seq = run_dl(tg, M);

                        exl3_w4a8_set_multi_override_for_test(1);
                        const uint64_t c0  = exl3_w4a8_multi_launch_count_for_test();
                        const auto     mul = run_dl(tg, M);
                        const uint64_t dc  = exl3_w4a8_multi_launch_count_for_test() - c0;
                        const bool     expect = (M != 2u); // M = 2 < wmma_min_m -> SIMT -> sequential fallback
                        CHECK(dc == (expect ? 1u : 0u));
                        multi_runs += static_cast<size_t>(dc);
                        const size_t d = diff_sets(mul, seq);
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL p14w1 multi kb=%u cb=%u count=%u n0=%u sk=%d M=%u diff=%zu\n",
                                         cf.kb, cf.cb, count, ns[0], skf, M, d);
                        }
                        d_multi += d;
                        dirty += done_nonzero(d_ws);
                    }
                }
                exl3_w4a8_set_sk_override_for_test(-1);

                // Fallbacks: count = 1 and a heterogeneous codebook (identical results, no multi launch).
                {
                    exl3_w4a8_set_multi_override_for_test(1);
                    const std::vector<Exl3W4A8MultiTarget> one(tg.begin(), tg.begin() + 1);
                    std::vector<Exl3W4A8MultiTarget>       het_m = tg;
                    het_m[count - 1u].w.codebook = (cf.cb == kExl3CodebookMul24) ? kExl3CodebookMul1 : kExl3CodebookMul24;
                    const std::vector<Exl3W4A8MultiTarget>& het = het_m;
                    for (uint32_t M : {1u, 8u}) {
                        for (const auto* tv : {&one, &het}) {
                            exl3_w4a8_set_multi_override_for_test(0);
                            const auto     seq = run_dl(*tv, M);
                            exl3_w4a8_set_multi_override_for_test(1);
                            const uint64_t c0  = exl3_w4a8_multi_launch_count_for_test();
                            const auto     mul = run_dl(*tv, M);
                            CHECK(exl3_w4a8_multi_launch_count_for_test() == c0);
                            d_fb += diff_sets(mul, seq);
                        }
                    }
                }
                reset_hooks();
                CHECK(d_multi == 0u);
                CHECK(d_fb == 0u);
                CHECK(dirty == 0u);
                std::printf("  ok   p14w1 multi kb=%u cb=%u count=%u N0=%u (sk x M) diff=%zu multi_launches=%zu "
                            "fallback_diff=%zu done_dirty=%zu\n",
                            cf.kb, cf.cb, count, ns[0], d_multi, multi_runs, d_fb, dirty);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (D) Routed MoE: single-pass `int64` accumulation
    // ------------------------------------------------------------------------------------------------------------
    auto run_moe_i64 = [&](uint8_t cb, uint32_t kb, double x_scale, double wt_scale, double dv_lo, double dv_hi,
                           bool large) {
        constexpr uint32_t E = 16u, topk = 4u, K = 512u, I = 512u, N = 512u, M_max = 128u;
        constexpr uint32_t kIters = 4u;
        const size_t       e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kb);
        const size_t       e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kb);

        std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_g), tdv(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            const auto a = rand_trellis(r, K, I, kb), b = rand_trellis(r, K, I, kb), c = rand_trellis(r, I, N, kb);
            std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
            std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
            const auto v2 = rand_f16_scales(r, N, dv_lo, dv_hi);
            std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, x_scale);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                ids[m * topk + k] = static_cast<int32_t>((m * 3u + k * 5u) % E);
                wts[m * topk + k] = static_cast<float>((1.0 / double(topk)) * wt_scale * (1.0 + 0.125 * double(k)));
            }
        }
        DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
        DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kb, cb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kb, cb};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kb, cb};
        const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
        DeviceBuffer     d_ws     = dalloc(ws_bytes);
        DeviceBuffer     d_y      = dalloc(uint64_t(M_max) * N * 4u);

        auto fwd = [&](void* ws, uint32_t M) {
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                         ws, M, topk, true, 4u);
            sync();
            return dl<float>(d_y.view(), static_cast<size_t>(M) * N);
        };

        size_t d1 = 0u, d2 = 0u, d12 = 0u, unstable = 0u, nonfin = 0u, ovf_rows = 0u, tol_fail = 0u;
        double max_abs_diff = 0.0;
        for (int preq : {0, 1}) {
            for (int bm128 : {-1, 64}) {
                reset_hooks();
                exl3_w4a8_set_preq_override_for_test(preq);
                exl3_w4a8_moe_set_bm128_override_for_test(bm128);
                for (uint32_t M : {1u, 4u, 8u, 16u, 128u}) {
                    const size_t n = static_cast<size_t>(M) * N;
                    exl3_w4a8_moe_set_i64_override_for_test(0);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    const auto ref = fwd(d_ws.dev_ptr(), M);
                    for (float v : ref) {
                        if (std::fabs(v) > 16384.0f) {
                            ++ovf_rows;
                            break;
                        }
                    }

                    // Mode 1: poisoned workspace every iteration (the per-call `acc_i64` memset must cover it).
                    std::vector<float> first1;
                    exl3_w4a8_moe_set_i64_override_for_test(1);
                    for (uint32_t it = 0u; it < kIters; ++it) {
                        CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                        const auto y = fwd(d_ws.dev_ptr(), M);
                        if (it == 0u) first1 = y;
                        else          unstable += diff_f32(y, first1, n);
                        for (float v : y) nonfin += std::isfinite(v) ? 0u : 1u;
                        if (!large) d1 += diff_f32(y, ref, n);
                    }

                    // Mode 2: fresh zeroed workspace, NO memset between iterations (self-zeroing finalize).
                    DeviceBuffer d_ws2 = dalloc(ws_bytes);
                    exl3_w4a8_moe_set_i64_override_for_test(2);
                    for (uint32_t it = 0u; it < kIters; ++it) {
                        const auto y = fwd(d_ws2.dev_ptr(), M);
                        d12 += diff_f32(y, first1, n);
                        if (!large) d2 += diff_f32(y, ref, n);
                    }

                    if (large) {
                        for (size_t i = 0u; i < n; ++i) {
                            const double a = first1[i], b = ref[i];
                            const double ad = std::fabs(a - b);
                            max_abs_diff    = std::max(max_abs_diff, ad);
                            if (!(ad <= 2.0e-3 + 1.0e-6 * std::fabs(b))) ++tol_fail;
                        }
                    }
                }
            }
        }
        reset_hooks();
        CHECK(nonfin == 0u);
        CHECK(unstable == 0u);
        CHECK(d12 == 0u);
        if (large) {
            // The `mul1` large case reproduces the existing `run_moe_case(.., expect_ovf = true)` magnitudes: the
            // int32 path really took its overflow replay there.
            if (cb == kExl3CodebookMul1) CHECK(ovf_rows > 0u);
            CHECK(tol_fail == 0u);
        } else {
            CHECK(d1 == 0u);
            CHECK(d2 == 0u);
        }
        std::printf("  ok   p14w1 moe_i64 cb=%u kb=%u %s (preq x bm128 x M x iter) on_vs_off=%zu/%zu mode1_vs_2=%zu "
                    "unstable=%zu ovf_calls=%zu max_abs_diff=%.3e tol_fail=%zu nonfinite=%zu\n",
                    cb, kb, large ? "LARGE" : "norm", d1, d2, d12, unstable, ovf_rows, max_abs_diff, tol_fail, nonfin);
    };
    run_moe_i64(kExl3CodebookMul1, 4u, 0.85, 1.0, 0.05, 0.18, false);
    run_moe_i64(kExl3CodebookMul24, 5u, 0.85, 1.0, 0.05, 0.18, false);
    run_moe_i64(kExl3CodebookMul1, 4u, 16.0, 8.0, 0.8, 1.5, true);
    run_moe_i64(kExl3CodebookMul24, 4u, 16.0, 8.0, 0.8, 1.5, true);

    // ------------------------------------------------------------------------------------------------------------
    // (E) [P14b] fixed-offset MoE header: mode 2, interleaved M on ONE workspace zeroed ONCE, NO memsets, vs mode 1
    // (F) [P14b] `MAGNETO_EXL3_W4A8_DEDUP_OPT` 1 vs 0 (`simt_w13_sk` 4-deep stream + fused epilogue, `dedup_w13`
    //     trellis prefetch) under MOE_I64 0 / 1 / 2
    // K = 2048 so M = 1..3 SIMT runs the Split-K `simt_w13_sk` (+ `simt_w13_epi` / fused epilogue); M = 34 -> grouped
    // WMMA (BM = 64); M = 4, 8, 16 -> dedup (PREQ 0: `dedup_w13` 4- / 8-pair tiles, PREQ 1: preq + WMMA dedup).
    // ------------------------------------------------------------------------------------------------------------
    {
        constexpr uint32_t E = 16u, topk = 4u, K = 2048u, I = 512u, N = 512u, M_max = 80u;
        const std::pair<uint8_t, uint32_t> mcfgs[] = {{kExl3CodebookMul1, 4u}, {kExl3CodebookMul24, 5u}};
        for (const auto& mc : mcfgs) {
            const uint8_t  cb     = mc.first;
            const uint32_t kb     = mc.second;
            const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kb);
            const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kb);

            std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_g), tdv(E * e_tr_d);
            std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
            for (uint32_t e = 0u; e < E; ++e) {
                const auto a = rand_trellis(r, K, I, kb), b = rand_trellis(r, K, I, kb), c = rand_trellis(r, I, N, kb);
                std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
                std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
                std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
                const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
                std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
                std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
                std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
                const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
                const auto v2 = rand_f16_scales(r, N, 0.05, 0.18);
                std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
                std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
                std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
            }
            const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
            std::vector<int32_t> ids(M_max * topk);
            std::vector<float>   wts(M_max * topk);
            for (uint32_t m = 0u; m < M_max; ++m) {
                for (uint32_t k = 0u; k < topk; ++k) {
                    ids[m * topk + k] = static_cast<int32_t>((m * 3u + k * 5u) % E);
                    wts[m * topk + k] = static_cast<float>(0.25 * (1.0 + 0.125 * double(k)));
                }
            }
            DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
            DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
            DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
            DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
            Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kb, cb};
            Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kb, cb};
            Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kb, cb};
            const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
            DeviceBuffer     d_wsr    = dalloc(ws_bytes); // references: poisoned before every call (modes 0 / 1)
            DeviceBuffer     d_ws2    = dalloc(ws_bytes); // mode 2: zeroed ONCE here, never memset again
            DeviceBuffer     d_y      = dalloc(uint64_t(M_max) * N * 4u);

            auto fwd = [&](void* ws, uint32_t M) {
                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                             d_y.dev_ptr(), ws, M, topk, true, 4u);
                sync();
                return dl<float>(d_y.view(), static_cast<size_t>(M) * N);
            };
            auto fwd_poisoned = [&](uint32_t M) {
                CHECK_OK(gpu.st->memset_async(d_wsr.view(), 0x5A, ws_bytes));
                return fwd(d_wsr.dev_ptr(), M);
            };

            // (E) the requested M = 34, 8, 1, 16, 4, 34 interleave, extended with the slot-growth transitions
            // (M = 80 > 64 -> memset path; back to M <= 64 relying on `finalize_i64` having zeroed rows 0 .. 79) and one
            // MOE_I64 = 0 call (legacy, must leave the header usable), x 2 rounds per (PREQ, DEDUP_OPT), all on `d_ws2`.
            const struct {
                uint32_t M;
                int      i64;
            } seq[] = {{34u, 2}, {8u, 2}, {1u, 2}, {16u, 2}, {4u, 2}, {34u, 2},
                       {80u, 2}, {16u, 2}, {4u, 0}, {1u, 2}, {80u, 2}, {34u, 2}, {8u, 2}};
            size_t d_e = 0u, runs_e = 0u;
            for (int preq : {0, 1}) {
                for (int opt : {1, 0}) {
                    reset_hooks();
                    exl3_w4a8_set_preq_override_for_test(preq);
                    exl3_w4a8_moe_set_dedup_opt_override_for_test(opt);
                    exl3_w4a8_moe_set_i64_override_for_test(1);
                    std::vector<std::vector<float>> ref;
                    for (const auto& sq : seq) ref.push_back(fwd_poisoned(sq.M));
                    for (uint32_t round = 0u; round < 2u; ++round) {
                        for (size_t si = 0u; si < std::size(seq); ++si) {
                            exl3_w4a8_moe_set_i64_override_for_test(seq[si].i64);
                            const size_t n = static_cast<size_t>(seq[si].M) * N;
                            const size_t d = diff_f32(fwd(d_ws2.dev_ptr(), seq[si].M), ref[si], n);
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p14b moe interleave cb=%u preq=%d opt=%d round=%u M=%u i64=%d diff=%zu\n",
                                             cb, preq, opt, round, seq[si].M, seq[si].i64, d);
                            }
                            d_e += d;
                            ++runs_e;
                        }
                    }
                }
            }

            // (F) DEDUP_OPT parity: reference = DEDUP_OPT 0, MOE_I64 1 (legacy `simt_w13_epi`, no prefetch).
            size_t d_f = 0u, runs_f = 0u;
            for (int preq : {0, 1}) {
                for (uint32_t M : {1u, 2u, 3u, 4u, 8u, 16u}) {
                    const size_t n = static_cast<size_t>(M) * N;
                    reset_hooks();
                    exl3_w4a8_set_preq_override_for_test(preq);
                    // M = 2 / 3: dedup off -> the SIMT Split-K `simt_w13_sk` path (P * I / 128 = 32 / 48 < 64).
                    if (M == 2u || M == 3u) exl3_w4a8_moe_set_dedup_override_for_test(0);
                    exl3_w4a8_moe_set_dedup_opt_override_for_test(0);
                    exl3_w4a8_moe_set_i64_override_for_test(1);
                    const auto ref = fwd_poisoned(M);
                    const struct {
                        int opt, i64;
                    } runs[] = {{1, 0}, {1, 1}, {1, 2}, {0, 2}, {0, 0}};
                    for (const auto& rc : runs) {
                        exl3_w4a8_moe_set_dedup_opt_override_for_test(rc.opt);
                        exl3_w4a8_moe_set_i64_override_for_test(rc.i64);
                        for (uint32_t it = 0u; it < 2u; ++it) {
                            const auto   y = (rc.i64 == 2) ? fwd(d_ws2.dev_ptr(), M) : fwd_poisoned(M);
                            const size_t d = diff_f32(y, ref, n);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p14b dedup_opt cb=%u preq=%d M=%u opt=%d i64=%d it=%u diff=%zu\n",
                                             cb, preq, M, rc.opt, rc.i64, it, d);
                            }
                            d_f += d;
                            ++runs_f;
                        }
                    }
                }
            }
            // (E2) [P14b] MOE_I64 = 3 hybrid parity vs MOE_I64 = 0: M = 1, 16 on zero-memset persistent `d_ws2`,
            //      and M = 80 on `0x5A`-poisoned `d_wsr` (must use `int32` + replay and ignore stale header bytes).
            size_t d_e2 = 0u, runs_e2 = 0u;
            reset_hooks();
            exl3_w4a8_moe_set_noatomic_override_for_test(0);
            for (int opt : {1, 0}) {
                exl3_w4a8_moe_set_dedup_opt_override_for_test(opt);
                for (uint32_t M : {1u, 16u, 80u}) {
                    exl3_w4a8_moe_set_i64_override_for_test(0);
                    const auto ref3 = fwd_poisoned(M);
                    exl3_w4a8_moe_set_i64_override_for_test(3);
                    const auto   got3 = (M > 64u) ? fwd_poisoned(M) : fwd(d_ws2.dev_ptr(), M);
                    const size_t d    = diff_f32(got3, ref3, static_cast<size_t>(M) * N);
                    if (d != 0u) {
                        std::fprintf(stderr, "  FAIL p14b moe mode3 cb=%u opt=%d M=%u diff=%zu\n", cb, opt, M, d);
                    }
                    d_e2 += d;
                    ++runs_e2;
                }
            }
            reset_hooks();
            CHECK(d_e == 0u);
            CHECK(d_e2 == 0u);
            CHECK(d_f == 0u);
            std::printf("  ok   p14b moe cb=%u kb=%u interleave(34,8,1,16,4,34 x2, mode 2, no memset) runs=%zu diff=%zu "
                        "mode3 runs=%zu diff=%zu dedup_opt runs=%zu diff=%zu\n",
                        cb, kb, runs_e, d_e, runs_e2, d_e2, runs_f, d_f);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (G) [P14b] `ATOMIC_SK = 2`: `shared_gu_reduce` fused into `shared_gu_sk` (M = 1..4), SK heuristic / 1 / 4, vs the
    //     ATOMIC_SK = 0 two-launch chain. The mode-2 workspace is zeroed once (mode 2 has no upstream re-zero) and must
    //     keep `done[]` all-zero after every call.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kbg, kbu;
            uint8_t  cb;
        } gcfgs[] = {{4u, 4u, kExl3CodebookMul24}, {6u, 4u, kExl3CodebookMul1}};
        const std::pair<uint32_t, uint32_t> g_shapes[] = {{2048u, 512u}, {1024u, 1280u}};
        for (const auto& cf : gcfgs) {
            for (const auto& sh : g_shapes) {
                constexpr uint32_t M_max = 4u;
                const uint32_t     K = sh.first, I = sh.second;
                const auto         tg = rand_trellis(r, K, I, cf.kbg), tu = rand_trellis(r, K, I, cf.kbu);
                const auto         gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K);
                const auto         gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
                const auto         x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                const auto         gi = rand_bf16(r, K, 0.05);
                DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_gs = dup(gs), d_us = dup(us), d_gv = dup(gv), d_uv = dup(uv);
                DeviceBuffer d_x = dup(x), d_gi = dup(gi);
                Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, cf.kbg, cf.cb};
                Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, cf.kbu, cf.cb};
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, I);
                DeviceBuffer   d_wsr = dalloc(ws_bytes), d_ws2 = dalloc(ws_bytes);
                DeviceBuffer   d_mid = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);

                auto run = [&](void* ws, uint32_t M) {
                    CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                    launch_exl3_w4a8_shared_gate_up(st, d_x.dev_ptr(), gw, uw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                    d_sg.dev_ptr(), ws, M);
                    sync();
                    return std::make_pair(dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I),
                                          dl<float>(d_sg.view(), M));
                };

                size_t d_mid_bits = 0u, d_sg_bits = 0u, dirty = 0u, runs = 0u;
                for (int skf : {0, 1, 4}) {
                    reset_hooks();
                    exl3_w4a8_set_shared_fused_override_for_test(0);
                    exl3_w4a8_set_sk_override_for_test(skf);
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        for (uint32_t M = 1u; M <= M_max; ++M) {
                            exl3_w4a8_set_atomic_sk_override_for_test(0);
                            CHECK_OK(gpu.st->memset_async(d_wsr.view(), 0x5A, ws_bytes));
                            const auto ref = run(d_wsr.dev_ptr(), M);
                            exl3_w4a8_set_atomic_sk_override_for_test(2);
                            const auto got = run(d_ws2.dev_ptr(), M);
                            const size_t d = diff_u16(got.first, ref.first, static_cast<size_t>(M) * I);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p14b shared_sk fused kb=%u/%u cb=%u K=%u I=%u sk=%d M=%u diff=%zu\n",
                                             cf.kbg, cf.kbu, cf.cb, K, I, skf, M, d);
                            }
                            d_mid_bits += d;
                            d_sg_bits += diff_f32(got.second, ref.second, M);
                            dirty += done_nonzero(d_ws2);
                            ++runs;
                        }
                    }
                }
                reset_hooks();
                CHECK(d_mid_bits == 0u);
                CHECK(d_sg_bits == 0u);
                CHECK(dirty == 0u);
                std::printf("  ok   p14b shared_sk fused kb=%u/%u cb=%u K=%u I=%u runs=%zu mid_diff=%zu sg_diff=%zu "
                            "done_dirty=%zu\n",
                            cf.kbg, cf.kbu, cf.cb, K, I, runs, d_mid_bits, d_sg_bits, dirty);
            }
        }
    }

    reset_hooks();
}
