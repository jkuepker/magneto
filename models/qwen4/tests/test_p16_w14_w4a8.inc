// models/qwen4/tests/test_p16_w14_w4a8.inc — Phase 16 [P16-W14] W4A8 (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers, the
// `CHECK` / `CHECK_OK` macros and `test_p15_w1.inc` (no includes, no `main`, no namespaces here); then call `p16w14_w4a8_test();` from
// `main()`. Defines (every other symbol is prefixed `p16w14_`):
//
//   void p16w14_w4a8_test();
//
//   (W14-1) `MAGNETO_EXL3_W4A8_DEDUP_PREP_W14` 1 vs 0 (`k_exl3_w4a8_moe_dedup_prep_w14` = `dedup_small` + `dedup_preq` in ONE launch) on
//           the pre-quantized dedup MoE (PREQ = 1): WMMA sub-route (M >= 4) and SIMT-preq sub-route (`DEDUP_WMMA_MIN_M = 17` / M = 2, 3),
//           `mul1` (needs `sum_a`) + `mul24`, K = 1024 / 2048, I = 256 / 512, several routing patterns (multi-tile experts, dropped
//           ids, single expert, all-dropped). Compared BITWISE: `y` AND the whole workspace (tile table, `sorted`, `counts`, quantized
//           rows / scales / sums). `kDedupPrepW14` +1 / +0 per forward, default route, HipGraph capture + replay.
//   (W14-2) `launch_exl3_w4a8_dense_multi_preq` (after `launch_exl3_w4a8_preq`) vs `launch_exl3_w4a8_dense_multi`: count 2 / 3 / 4,
//           M = 1 / 4 / 8 / 16 / 17 / 33 / 63 (true) and M = 2 / 3 / 64 / count 1 / `force_simt` (false, nothing launched, outputs
//           untouched), `mul24` + `mul1`, k_bits 4 / 6, Split-K `sk_mode` 0 / 1 / 3, mixed F32 / BF16 targets, the quantized workspace
//           prefix is left unmodified, `done` stays zero; `exl3_w4a8_dense_ws_a_offsets` layout; HipGraph capture + replay.
//   (W14-3) `MAGNETO_EXL3_W4A8_MOE_BM64_W14` 1 (BM = 64 8-wave `moe_wmma_w{13,2}_bm64_8w`) vs 0 (BM = 128 `bm128_8w`), M = 65 / 128 / 257 /
//           512, codebooks {3, 3} / {2, 2} / {3, 2}, k_bits (4,4,4) / (5,5,5) / (4,5,5) / (5,4,4), (K, I) = (2048, 256) / (2048, 512) /
//           (1024, 128: `rot_quant<4096>` + `num_kg == 1`) / (1024, 512), dropped ids, plus LARGE-magnitude `mul1` / `mul24` problems
//           (x scale 16, wts x 8, down `svh` 0.8 .. 1.5, as `test_p14_w1.inc`) whose MOE_I64 = 0 run takes the `int32` overflow replay
//           (`kOvfReplay` w2 kernels, BM = 128 vs BM = 64; asserted via output magnitude > 16384 like p14's `expect_ovf`),
//           MOE_I64 1 (poisoned ws) / 0 (`int32` atomic + replay) / 3 + NOATOMIC (`ypair` + combine, plain AND fused with the shared
//           expert): bitwise `y`, `nonfinite == 0`, `rows_exact` vs sequential `M = 1` (MOE_I64 1), exact launch-counter deltas, the
//           default-route gating (explicit `BM128_MIN_M` keeps `bm128_8w`; the default `M >= 1024` route takes BM = 64), HipGraph replay.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p16w14_reset_hooks() {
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
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt_override_for_test(-1);
    exl3_w4a8_set_multi_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_moe_set_moe_8w_override_for_test(-1);
    exl3_w4a8_moe_set_bk32_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    exl3_w4a8_moe_set_combine_fused_override_for_test(-1);
    exl3_w4a8_moe_set_combine_w12_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_prep_w14_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
}

struct P16w14HookGuard {
    ~P16w14HookGuard() { p16w14_reset_hooks(); }
};

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p16w14_dl_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p16w14_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p16w14_nonfinite(const std::vector<uint32_t>& v, bool f32) {
    size_t n = 0u;
    for (uint32_t w : v) {
        const bool nf = f32 ? ((w & 0x7F800000u) == 0x7F800000u) : ((w & 0x7F80u) == 0x7F80u);
        n += nf ? 1u : 0u;
    }
    return n;
}

inline bool p16w14_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

[[maybe_unused]] void p16w14_w4a8_test() {
    std::printf("[p16-w14] EXL3 W4A8: fused dedup prep, dense_multi_preq, BM = 64 8-wave grouped MoE (0-bit-diff)...\n");
    Rng         r(16014);
    void* const st = gpu.st->native_handle();

    const P16w14HookGuard hook_guard{};
    p16w14_reset_hooks();

    auto p15c = [](Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); };
    auto poison = [&](const DeviceBuffer& ws, uint64_t bytes) { CHECK_OK(gpu.st->memset_async(ws.view(), 0x5A, bytes)); };

    // Magnitudes of the random MoE problem below (defaults = the `test_p15_w1.inc` ones). The "LARGE" setting reproduces `test_p14_w1.inc`'s
    // `run_moe_i64(.., large = true)`: x scale 16, routing weights x 8, down `svh` 0.8 .. 1.5 -> `mul1` terms above the `int32` guard (16384).
    struct P16w14Scale {
        double x = 0.85, wt = 1.0, dlo = 0.05, dhi = 0.18;
    } sc_moe;

    // One random MoE problem (`cbg` gate / up codebook, `cbd` down codebook), handed to `body(gv, uv, dv, x, ids, wts, ws_bytes)`.
    // `pattern`: 0 = spread over the experts, 1 = every token the same `topk` experts (multi-tile buckets), 2 = rotating `topk`-expert window.
    // `drop`: ids `p % 11 == 10` are -1 and token 5 has ALL its pairs dropped.
    auto with_moe = [&](uint8_t cbg, uint8_t cbd, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t E, uint32_t topk, uint32_t K,
                        uint32_t I, uint32_t N, uint32_t M_max, bool drop, uint32_t pattern, auto&& body) {
        const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbg);
        const size_t e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbu);
        const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kbd);
        std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_u), tdv(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            const auto a = rand_trellis(r, K, I, kbg), b = rand_trellis(r, K, I, kbu);
            const auto c = rand_trellis(r, I, N, kbd);
            std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
            std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
            const auto v2 = rand_f16_scales(r, N, sc_moe.dlo, sc_moe.dhi);
            std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, sc_moe.x);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                const uint32_t p = m * topk + k;
                // Every pattern keeps the `topk` experts of one token DISTINCT (real router output; `topk <= E`).
                if (pattern == 1u)      ids[p] = static_cast<int32_t>(k % E);                     // every token picks experts 0 .. topk - 1
                else if (pattern == 2u) ids[p] = static_cast<int32_t>((m + k) % topk);            // rotating window over experts 0 .. topk - 1
                else                    ids[p] = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                if (drop && ((p % 11u) == 10u || m == 5u)) ids[p] = -1;
                wts[p] = static_cast<float>((1.0 / double(topk)) * sc_moe.wt * (1.0 + 0.125 * double(k)));
            }
        }
        DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
        DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kbg, cbg};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kbu, cbg};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kbd, cbd};
        body(gv, uv, dv, d_x, d_ids, d_wts, exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N), x, ids, wts);
    };

    // ------------------------------------------------------------------------------------------------------------
    // (W14-1) DEDUP_PREP_W14 1 vs 0 on the pre-quantized dedup MoE.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cbg, cbd;
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 5u, 6u}, {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 5u, 4u}};
        const struct {
            uint32_t K, I, N, E, topk;
        } shapes[] = {{2048u, 512u, 512u, 8u, 8u}, {1024u, 256u, 384u, 4u, 4u}};
        const uint32_t Ms[]    = {2u, 3u, 4u, 8u, 16u};
        constexpr uint32_t M_max = 16u;
        const bool         env_clean = p16w14_env_unset("MAGNETO_EXL3_W4A8_DEDUP_PREP_W14");
        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                for (uint32_t pattern = 0u; pattern < 3u; ++pattern) {
                    const bool drop = (pattern == 0u);
                    size_t     d_y = 0u, d_ws = 0u, nonfin = 0u, cnt_bad = 0u, n_prep = 0u;
                    with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, drop, pattern,
                             [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                 const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                                 uint64_t ws_bytes, const std::vector<uint16_t>&, const std::vector<int32_t>&,
                                 const std::vector<float>&) {
                        DeviceBuffer wsb = dalloc(ws_bytes);
                        DeviceBuffer yb  = dalloc(uint64_t(M_max) * sh.N * 4u);
                        auto fwd = [&](uint32_t M, int prep, int wmma_min, std::vector<uint32_t>& y, std::vector<uint32_t>& wsv) {
                            p16w14_reset_hooks();
                            exl3_w4a8_set_preq_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_override_for_test(16);
                            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                            exl3_w4a8_moe_set_i64_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(wmma_min);
                            exl3_w4a8_moe_set_dedup_prep_w14_override_for_test(prep);
                            poison(wsb, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * sh.N * 4u));
                            const uint64_t c0 = p15c(Exl3W4A8P15Kernel::kDedupPrepW14);
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         yb.dev_ptr(), wsb.dev_ptr(), M, sh.topk, true, 4u);
                            if (p15c(Exl3W4A8P15Kernel::kDedupPrepW14) - c0 != ((prep == 1) ? 1u : 0u)) ++cnt_bad;
                            if (prep == 1) ++n_prep;
                            y = p16w14_dl_bits(yb, static_cast<size_t>(M) * sh.N, true);
                            sync();
                            wsv = dl<uint32_t>(wsb.view(), static_cast<size_t>(ws_bytes / 4u));
                        };
                        for (uint32_t M : Ms) {
                            if (M * sh.topk > 128u) continue;
                            for (int wmma_min : {4, 17}) { // 4: WMMA route for M >= 4; 17: SIMT-preq route for every M
                                std::vector<uint32_t> yr, wr, yt, wt;
                                fwd(M, 0, wmma_min, yr, wr);
                                fwd(M, 1, wmma_min, yt, wt);
                                const size_t dy = p16w14_diff(yt, yr), dw = p16w14_diff(wt, wr);
                                if (dy != 0u || dw != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w14 dedup_prep cbg=%u kb=%u/%u/%u K=%u I=%u E=%u topk=%u pat=%u M=%u "
                                                 "wmma_min=%d y_diff=%zu ws_diff=%zu\n",
                                                 cf.cbg, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.E, sh.topk, pattern, M,
                                                 wmma_min, dy, dw);
                                }
                                d_y += dy;
                                d_ws += dw;
                                nonfin += p16w14_nonfinite(yt, true);
                            }
                        }
                        // Default route (hook -1, env unset): the fused prep runs; PREP_W14 = 0 never counts.
                        if (env_clean) {
                            p16w14_reset_hooks();
                            exl3_w4a8_set_preq_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_override_for_test(16);
                            exl3_w4a8_moe_set_i64_override_for_test(1);
                            poison(wsb, ws_bytes);
                            const uint64_t c0 = p15c(Exl3W4A8P15Kernel::kDedupPrepW14);
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         yb.dev_ptr(), wsb.dev_ptr(), 8u, sh.topk, true, 4u);
                            sync();
                            if (p15c(Exl3W4A8P15Kernel::kDedupPrepW14) - c0 != 1u) ++cnt_bad;
                        }
                        // HipGraph: capture the fused-prep forward (M = 8, WMMA route), replay twice with fresh x == eager.
                        if (sh.K == 2048u && pattern == 0u) {
                            p16w14_reset_hooks();
                            exl3_w4a8_set_preq_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_override_for_test(16);
                            exl3_w4a8_moe_set_i64_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_prep_w14_override_for_test(1);
                            std::unique_ptr<HipGraphExec> exec;
                            poison(wsb, ws_bytes);
                            CHECK_OK(gpu.st->begin_capture());
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         yb.dev_ptr(), wsb.dev_ptr(), 8u, sh.topk, true, 4u);
                            CHECK_OK(gpu.st->end_capture(&exec));
                            CHECK(exec != nullptr && exec->valid());
                            if (exec != nullptr && exec->valid()) {
                                for (int rep = 0; rep < 2; ++rep) {
                                    const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * sh.K, 0.85);
                                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                                    CHECK_OK(gpu.st->launch_graph(*exec));
                                    const auto yg = p16w14_dl_bits(yb, static_cast<size_t>(8u) * sh.N, true);
                                    std::vector<uint32_t> ye, we;
                                    fwd(8u, 0, 4, ye, we); // eager, unfused two-launch chain on the same x
                                    d_y += p16w14_diff(yg, ye);
                                }
                            }
                        }
                    });
                    p16w14_reset_hooks();
                    CHECK(d_y == 0u);
                    CHECK(d_ws == 0u);
                    CHECK(nonfin == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(n_prep > 0u);
                    std::printf("  ok   p16w14 dedup_prep cbg=%u kb=%u/%u/%u K=%u I=%u E=%u topk=%u pat=%u y_diff=%zu ws_diff=%zu "
                                "nonfinite=%zu prep_launches=%zu count_mismatch=%zu\n",
                                cf.cbg, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.E, sh.topk, pattern, d_y, d_ws, nonfin, n_prep,
                                cnt_bad);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (W14-2) launch_exl3_w4a8_dense_multi_preq vs launch_exl3_w4a8_dense_multi
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}, {4u, kExl3CodebookMul1}, {6u, kExl3CodebookMul1}};
        const std::vector<std::vector<uint32_t>> n_sets = {{2048u, 512u}, {1024u, 512u, 256u}, {2048u, 512u, 1024u, 256u}};
        const uint32_t                           Ms[]   = {1u, 2u, 3u, 4u, 8u, 16u, 17u, 33u, 63u};
        constexpr uint32_t                       K      = 2048u;
        constexpr uint32_t                       M_max  = 63u;
        for (const auto& cf : cfgs) {
            for (const auto& ns : n_sets) {
                const uint32_t count = static_cast<uint32_t>(ns.size());
                uint32_t       max_n = 0u;
                for (uint32_t n : ns) max_n = std::max(max_n, n);
                const auto                       x     = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                const auto                       suh   = rand_f16_signs(r, K);
                DeviceBuffer                     d_x   = dup(x);
                DeviceBuffer                     d_suh = dup(suh); // ONE shared `suh` (the preq contract)
                std::vector<DeviceBuffer>        d_tr, d_svh, d_yr, d_yt;
                std::vector<Exl3W4A8MultiTarget> tgr(count), tgt(count);
                for (uint32_t t = 0u; t < count; ++t) {
                    d_tr.push_back(dup(rand_trellis(r, K, ns[t], cf.kb)));
                    d_svh.push_back(dup(rand_f16_scales(r, ns[t], 0.04, 0.16)));
                    d_yr.push_back(dalloc(uint64_t(M_max) * ns[t] * 4u));
                    d_yt.push_back(dalloc(uint64_t(M_max) * ns[t] * 4u));
                }
                for (uint32_t t = 0u; t < count; ++t) {
                    const Exl3LinearView w{d_tr[t].dev_ptr(), d_suh.dev_ptr(), d_svh[t].dev_ptr(), K, ns[t], cf.kb, cf.cb};
                    tgr[t].w = w; tgr[t].y_out = d_yr[t].dev_ptr(); tgr[t].out_is_f32 = (t != 1u);
                    tgt[t].w = w; tgt[t].y_out = d_yt[t].dev_ptr(); tgt[t].out_is_f32 = (t != 1u);
                }
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, max_n);
                DeviceBuffer   d_wsr    = dalloc(ws_bytes); // reference workspace
                DeviceBuffer   d_wst    = dalloc(ws_bytes); // preq workspace
                const bool     need_sum = (cf.cb != kExl3CodebookMul24);

                size_t d_out = 0u, d_pre = 0u, d_done = 0u, cnt_bad = 0u, nonfin = 0u, n_true = 0u, n_false = 0u;
                for (uint32_t M : Ms) {
                    for (uint32_t sk_mode : {0u, 1u, 3u}) {
                        if (sk_mode != 0u && M != 8u && M != 1u && M != 33u) continue;
                        p16w14_reset_hooks();
                        exl3_w4a8_set_atomic_sk_override_for_test(2);
                        exl3_w4a8_set_multi_override_for_test(1);
                        // Reference: the fused / chained multi launch (per-target quantizers).
                        for (uint32_t t = 0u; t < count; ++t) CHECK_OK(gpu.st->memset_async(d_yr[t].view(), 0xA5, uint64_t(M_max) * ns[t] * 4u));
                        launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tgr.data(), count, d_wsr.dev_ptr(), M, 4u, false);
                        // preq: quantize ONCE (shared `suh`), then the multi launch over the shared slot.
                        for (uint32_t t = 0u; t < count; ++t) CHECK_OK(gpu.st->memset_async(d_yt[t].view(), 0xA5, uint64_t(M_max) * ns[t] * 4u));
                        launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_wst.dev_ptr(), M, K, need_sum);
                        sync();
                        const auto prefix_before = dl<uint32_t>(d_wst.view(), static_cast<size_t>(ws_bytes / 4u));
                        const uint64_t m0  = exl3_w4a8_multi_launch_count_for_test();
                        const bool     ok  = launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), count, d_wst.dev_ptr(), M, sk_mode, false);
                        sync();
                        const uint64_t dm  = exl3_w4a8_multi_launch_count_for_test() - m0;
                        const bool     exp = (M == 1u || M >= 4u);
                        if (ok != exp || dm != (exp ? 1u : 0u)) ++cnt_bad;
                        ok ? ++n_true : ++n_false;
                        for (uint32_t t = 0u; t < count; ++t) {
                            const bool   f32 = (t != 1u);
                            const size_t n   = static_cast<size_t>(M_max) * ns[t];
                            const auto   yr  = p16w14_dl_bits(d_yr[t], n, f32);
                            const auto   yt  = p16w14_dl_bits(d_yt[t], n, f32);
                            if (ok) {
                                const size_t d = p16w14_diff(yt, yr);
                                if (d != 0u) {
                                    std::fprintf(stderr, "  FAIL p16w14 multi_preq kb=%u cb=%u count=%u M=%u sk_mode=%u t=%u diff=%zu\n",
                                                 cf.kb, cf.cb, count, M, sk_mode, t, d);
                                }
                                d_out += d;
                                nonfin += p16w14_nonfinite(yt, f32);
                            } else {
                                // nothing launched: the output is still the 0xA5 poison
                                for (uint32_t w : yt) d_out += (w != (f32 ? 0xA5A5A5A5u : 0xA5A5u)) ? 1u : 0u;
                            }
                        }
                        // Workspace prefix (`done`, `a_i8`, `a_scale`, `sum_a`) must be unmodified, `done` zero.
                        sync();
                        const auto after = dl<uint32_t>(d_wst.view(), static_cast<size_t>(ws_bytes / 4u));
                        uint64_t   done_off = 0u, a_off = 0u, sc_off = 0u, done_bytes = 0u;
                        exl3_w4a8_dense_ws_a_offsets(M, K, &done_off, &a_off, &sc_off, &done_bytes);
                        const uint64_t a_bytes   = (static_cast<uint64_t>(M) * K + 255u) & ~255ULL;
                        const uint64_t sc_bytes  = (4ULL * M + 255u) & ~255ULL;
                        const uint64_t pre_end   = sc_off + 2u * sc_bytes; // through `sum_a`
                        if (done_off != 0u || done_bytes != 1024u || a_off != 1024u || sc_off != 1024u + a_bytes) ++cnt_bad;
                        for (uint64_t i = 0u; i < pre_end / 4u; ++i) d_pre += (after[i] != prefix_before[i]) ? 1u : 0u;
                        for (uint64_t i = 0u; i < done_bytes / 4u; ++i) d_done += (after[i] != 0u) ? 1u : 0u;
                        // `a_scale[0 .. M)` are the positive per-row scales `launch_exl3_w4a8_preq` published.
                        for (uint32_t m = 0u; m < M; ++m) {
                            const float sc = __builtin_bit_cast(float, after[sc_off / 4u + m]);
                            if (!(sc > 0.0f) || !((sc - sc) == 0.0f)) ++cnt_bad;
                        }
                    }
                }
                // Contract failures return false and launch nothing.
                {
                    p16w14_reset_hooks();
                    launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_wst.dev_ptr(), 8u, K, need_sum);
                    sync();
                    const uint64_t m0 = exl3_w4a8_multi_launch_count_for_test();
                    if (launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), 1u, d_wst.dev_ptr(), 8u, 0u, false)) ++cnt_bad;      // count 1
                    if (launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), count, d_wst.dev_ptr(), 8u, 0u, true)) ++cnt_bad;   // force_simt
                    if (launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), count, d_wst.dev_ptr(), 64u, 0u, false)) ++cnt_bad; // M > 63
                    if (launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), count, nullptr, 8u, 0u, false)) ++cnt_bad;          // no ws
                    exl3_w4a8_set_multi_override_for_test(0);
                    if (launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), count, d_wst.dev_ptr(), 8u, 0u, false)) ++cnt_bad;  // MULTI = 0
                    p16w14_reset_hooks();
                    if (exl3_w4a8_multi_launch_count_for_test() != m0) ++cnt_bad;
                }
                // HipGraph: capture quantizer + multi_preq (M = 8), replay twice with fresh x == the eager multi reference.
                if (count == 3u && cf.kb == 4u) {
                    constexpr uint32_t kM = 8u;
                    p16w14_reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(2);
                    exl3_w4a8_set_multi_override_for_test(1);
                    std::unique_ptr<HipGraphExec> exec;
                    CHECK_OK(gpu.st->begin_capture());
                    launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_wst.dev_ptr(), kM, K, need_sum);
                    const bool captured = launch_exl3_w4a8_dense_multi_preq(st, tgt.data(), count, d_wst.dev_ptr(), kM, 0u, false);
                    CHECK_OK(gpu.st->end_capture(&exec));
                    CHECK(captured);
                    CHECK(exec != nullptr && exec->valid());
                    if (exec != nullptr && exec->valid()) {
                        for (int rep = 0; rep < 2; ++rep) {
                            const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                            upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                            CHECK_OK(gpu.st->launch_graph(*exec));
                            sync();
                            launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tgr.data(), count, d_wsr.dev_ptr(), kM, 4u, false);
                            sync();
                            for (uint32_t t = 0u; t < count; ++t) {
                                const bool f32 = (t != 1u);
                                const size_t n = static_cast<size_t>(kM) * ns[t];
                                d_out += p16w14_diff(p16w14_dl_bits(d_yt[t], n, f32), p16w14_dl_bits(d_yr[t], n, f32));
                            }
                        }
                    }
                }
                p16w14_reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_pre == 0u);
                CHECK(d_done == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(nonfin == 0u);
                CHECK(n_true > 0u);
                CHECK(n_false > 0u);
                std::printf("  ok   p16w14 dense_multi_preq kb=%u cb=%u count=%u diff=%zu prefix_diff=%zu done_dirty=%zu nonfinite=%zu "
                            "launched=%zu declined=%zu count_mismatch=%zu\n",
                            cf.kb, cf.cb, count, d_out, d_pre, d_done, nonfin, n_true, n_false, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (W14-3) MOE_BM64_W14 1 (BM = 64 8-wave) vs 0 (BM = 128 8-wave) on the grouped prefill MoE
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cbg, cbd;
            uint32_t kbg, kbu, kbd;
            bool     large; // x scale 16, routing weights x 8, down `svh` 0.8 .. 1.5: `mul1` hits the `int32` overflow replay
        } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u, false}, {kExl3CodebookMul24, kExl3CodebookMul24, 5u, 5u, 5u, false},
                    {kExl3CodebookMul1, kExl3CodebookMul1, 4u, 5u, 5u, false},   {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 4u, 4u, false},
                    {kExl3CodebookMul24, kExl3CodebookMul1, 4u, 5u, 4u, false},
                    {kExl3CodebookMul1, kExl3CodebookMul1, 4u, 4u, 4u, true}, {kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u, true}};
        // K = 2048 (`rot_quant_2048`), K = 1024 (`rot_quant<4096>`); I = 128 = a single `kg` (`num_kg == 1`, no cross-`kg` prefetch).
        const struct {
            uint32_t K, I, E;
        } shapes[] = {{2048u, 256u, 4u}, {2048u, 512u, 6u}, {1024u, 128u, 4u}, {1024u, 512u, 6u}};
        const uint32_t     Mm[]  = {65u, 128u, 257u, 512u};
        constexpr uint32_t K     = 2048u, N = 1024u, topk = 4u, M_max = 512u; // K: default-route gating block below only
        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t K = sh.K; // shadows the constexpr above for this shape (K >= N keeps the non-atomic `ypair` route)
                size_t d_out = 0u, d_fused = 0u, d_rows = 0u, cnt_bad = 0u, nonfin = 0u, n_bm64 = 0u, d_graph = 0u, ovf_rows = 0u;
                sc_moe = cf.large ? P16w14Scale{16.0, 8.0, 0.8, 1.5} : P16w14Scale{};
                with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, topk, K, sh.I, N, M_max, true, 0u,
                         [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                             const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts, uint64_t ws_bytes,
                             const std::vector<uint16_t>& hx, const std::vector<int32_t>& hids, const std::vector<float>& hwts) {
                    DeviceBuffer d_ws = dalloc(ws_bytes);
                    DeviceBuffer d_y  = dalloc(uint64_t(M_max) * N * 4u);
                    // Shared expert inputs for the fused combine.
                    const auto   sh_f = [&]() {
                        std::vector<float> v(static_cast<size_t>(M_max) * N);
                        for (auto& e : v) e = static_cast<float>(r.gauss() * 0.3);
                        return v;
                    }();
                    std::vector<float> sg(M_max);
                    for (auto& e : sg) e = static_cast<float>(0.25 + 0.5 * r.uni());
                    DeviceBuffer d_sh = dup(sh_f), d_sg = dup(sg);

                    // mode 0: MOE_I64 = 1 (int64 atomic, poisoned ws); 1: MOE_I64 = 0 (int32 atomic + overflow replay);
                    // 2: MOE_I64 = 3 default + NOATOMIC (BF16 `ypair` + combine); 3: same, fused with the shared expert.
                    auto fwd = [&](uint32_t M, int bm64, uint32_t mode, std::vector<uint32_t>& out, bool count_check) {
                        p16w14_reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1); // the BM = 128 8-wave route (explicit threshold)
                        exl3_w4a8_moe_set_moe_8w_override_for_test(1);
                        exl3_w4a8_moe_set_bk32_override_for_test(1);
                        exl3_w4a8_moe_set_bm64_w14_override_for_test(bm64);
                        exl3_w4a8_moe_set_i64_override_for_test(mode == 0u ? 1 : (mode == 1u ? 0 : 3));
                        exl3_w4a8_moe_set_noatomic_override_for_test(mode >= 2u ? 1 : 0);
                        poison(d_ws, ws_bytes);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        const uint64_t a13 = p15c(Exl3W4A8P15Kernel::kMoeW13Bm64W14), a2 = p15c(Exl3W4A8P15Kernel::kMoeW2Bm64W14);
                        const uint64_t b13 = p15c(Exl3W4A8P15Kernel::kMoeW13Bm128_8w), b2 = p15c(Exl3W4A8P15Kernel::kMoeW2Bm128_8w);
                        const uint64_t bk  = p15c(Exl3W4A8P15Kernel::kMoeBk32), w9 = p15c(Exl3W4A8P15Kernel::kW13W9);
                        const uint64_t na  = p15c(Exl3W4A8P15Kernel::kMoeNoAtomic);
                        if (mode == 3u) {
                            const bool fused = launch_exl3_w4a8_moe_forward_fused(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                                                  d_sh.dev_ptr(), d_sg.dev_ptr(), false, d_y.dev_ptr(), true,
                                                                                  d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, 4u);
                            if (!fused) ++cnt_bad;
                        } else {
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                                         d_ws.dev_ptr(), M, topk, true, 4u);
                        }
                        out = p16w14_dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        if (count_check) {
                            const uint64_t d13 = p15c(Exl3W4A8P15Kernel::kMoeW13Bm64W14) - a13, d2 = p15c(Exl3W4A8P15Kernel::kMoeW2Bm64W14) - a2;
                            const uint64_t e13 = p15c(Exl3W4A8P15Kernel::kMoeW13Bm128_8w) - b13, e2 = p15c(Exl3W4A8P15Kernel::kMoeW2Bm128_8w) - b2;
                            if (d13 != ((bm64 == 1) ? 1u : 0u) || d2 != ((bm64 == 1) ? 1u : 0u)) ++cnt_bad;
                            if (e13 != ((bm64 == 1) ? 0u : 1u) || e2 != ((bm64 == 1) ? 0u : 1u)) ++cnt_bad; // exactly one of the two routes
                            if (bm64 == 1) { // the BM = 64 kernels count NOTHING of the BM = 128 route
                                if (p15c(Exl3W4A8P15Kernel::kMoeBk32) != bk || p15c(Exl3W4A8P15Kernel::kW13W9) != w9) ++cnt_bad;
                                ++n_bm64;
                            }
                            if ((p15c(Exl3W4A8P15Kernel::kMoeNoAtomic) - na) != ((mode >= 2u) ? 1u : 0u)) ++cnt_bad;
                        }
                    };
                    for (uint32_t M : Mm) {
                        for (uint32_t mode = 0u; mode < 4u; ++mode) {
                            std::vector<uint32_t> ref, y;
                            fwd(M, 0, mode, ref, true);  // BM = 128 8-wave
                            fwd(M, 1, mode, y, true);    // BM = 64 8-wave
                            if (mode == 1u) {
                                // `int32` atomic mode: an output beyond the 16384 guard means some `w2` term exceeded it, i.e. the
                                // `ovf_flag` was raised and the `kOvfReplay` kernels (BM = 128 and BM = 64) ran (as `test_p14_w1.inc`).
                                bool any = false;
                                for (uint32_t w : ref) any = any || (std::fabs(__builtin_bit_cast(float, w)) > 16384.0f);
                                ovf_rows += any ? 1u : 0u;
                            }
                            const size_t d = p16w14_diff(y, ref);
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p16w14 bm64 cbg=%u cbd=%u kb=%u/%u/%u I=%u E=%u M=%u mode=%u diff=%zu\n", cf.cbg, cf.cbd,
                                             cf.kbg, cf.kbu, cf.kbd, sh.I, sh.E, M, mode, d);
                            }
                            (mode == 3u ? d_fused : d_out) += d;
                            nonfin += p16w14_nonfinite(y, true);
                        }
                        // rows_exact: the BM = 64 batch rows == sequential M = 1 launches (int64 atomic mode: exact integer sums).
                        std::vector<uint32_t> yb;
                        fwd(M, 1, 0u, yb, false);
                        for (uint32_t m : {0u, 7u, M / 2u, M - 1u}) {
                            p16w14_reset_hooks();
                            exl3_w4a8_moe_set_i64_override_for_test(1);
                            DeviceBuffer d_x1 = dup(std::vector<uint16_t>(hx.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m) * K),
                                                                          hx.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m + 1u) * K)));
                            DeviceBuffer d_i1 = dup(std::vector<int32_t>(hids.begin() + static_cast<ptrdiff_t>(m * topk),
                                                                         hids.begin() + static_cast<ptrdiff_t>((m + 1u) * topk)));
                            DeviceBuffer d_w1 = dup(std::vector<float>(hwts.begin() + static_cast<ptrdiff_t>(m * topk),
                                                                       hwts.begin() + static_cast<ptrdiff_t>((m + 1u) * topk)));
                            DeviceBuffer d_y1 = dalloc(uint64_t(N) * 4u);
                            poison(d_ws, ws_bytes);
                            launch_exl3_w4a8_moe_forward(st, d_x1.dev_ptr(), d_i1.dev_ptr(), d_w1.dev_ptr(), gv, uv, dv, d_y1.dev_ptr(),
                                                         d_ws.dev_ptr(), 1u, topk, true, 4u);
                            const auto y1 = p16w14_dl_bits(d_y1, N, true);
                            const std::vector<uint32_t> row(yb.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m) * N),
                                                            yb.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m + 1u) * N));
                            d_rows += p16w14_diff(row, y1);
                        }
                    }
                    // HipGraph: capture the BM = 64 forward (M = 257, int64 mode) once, replay twice with fresh x == eager BM = 128.
                    {
                        constexpr uint32_t kM = 257u;
                        p16w14_reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1);
                        exl3_w4a8_moe_set_moe_8w_override_for_test(1);
                        exl3_w4a8_moe_set_bk32_override_for_test(1);
                        exl3_w4a8_moe_set_bm64_w14_override_for_test(1);
                        exl3_w4a8_moe_set_i64_override_for_test(1);
                        std::unique_ptr<HipGraphExec> exec;
                        CHECK_OK(gpu.st->begin_capture());
                        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                                     d_ws.dev_ptr(), kM, topk, true, 4u);
                        CHECK_OK(gpu.st->end_capture(&exec));
                        CHECK(exec != nullptr && exec->valid());
                        if (exec != nullptr && exec->valid()) {
                            for (int rep = 0; rep < 2; ++rep) {
                                const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                                upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                                CHECK_OK(gpu.st->launch_graph(*exec));
                                const auto yg = p16w14_dl_bits(d_y, static_cast<size_t>(kM) * N, true);
                                std::vector<uint32_t> ye;
                                fwd(kM, 0, 0u, ye, false); // eager BM = 128 on the same x
                                d_graph += p16w14_diff(yg, ye);
                            }
                        }
                    }
                });
                p16w14_reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_fused == 0u);
                CHECK(d_rows == 0u);
                CHECK(d_graph == 0u);
                CHECK(nonfin == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(n_bm64 > 0u);
                // The LARGE `mul1` problem must really take the `int32` overflow replay in mode 1 (as `test_p14_w1.inc`'s `expect_ovf` case).
                if (cf.large && cf.cbg == kExl3CodebookMul1) CHECK(ovf_rows > 0u);
                std::printf("  ok   p16w14 moe_bm64 %s cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u E=%u diff=%zu fused_diff=%zu rows_exact_diff=%zu "
                            "graph_diff=%zu nonfinite=%zu bm64_launches=%zu ovf_calls=%zu count_mismatch=%zu\n",
                            cf.large ? "LARGE" : "norm", cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.E, d_out, d_fused,
                            d_rows, d_graph, nonfin, n_bm64, ovf_rows, cnt_bad);
            }
        }

        // Default-route gating (env unset): `MOE_BM64_W14` is opt-in `0`, so default takes `bm128_8w`; an explicit
        // threshold keeps `bm128_8w` unless `MOE_BM64_W14` is explicitly forced on; `0` always keeps `bm128_8w`. All bitwise equal.
        if (p16w14_env_unset("MAGNETO_EXL3_W4A8_MOE_BM64_W14") && p16w14_env_unset("MAGNETO_EXL3_MOE_BM128_MIN_M") &&
            p16w14_env_unset("MAGNETO_EXL3_W4A8_MOE_8W") && p16w14_env_unset("MAGNETO_EXL3_W4A8_MOE_BK32")) {
            constexpr uint32_t kMd = 1024u, kMmax = 1024u, kE = 4u;
            size_t             d_def = 0u, cnt_bad = 0u;
            sc_moe = P16w14Scale{}; // normal magnitudes again (the last W14-3 config above was LARGE)
            with_moe(kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u, kE, topk, K, 256u, N, kMmax, false, 0u,
                     [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv, const DeviceBuffer& d_x,
                         const DeviceBuffer& d_ids, const DeviceBuffer& d_wts, uint64_t ws_bytes, const std::vector<uint16_t>&,
                         const std::vector<int32_t>&, const std::vector<float>&) {
                DeviceBuffer d_ws = dalloc(ws_bytes);
                DeviceBuffer d_y  = dalloc(uint64_t(kMmax) * N * 4u);
                // route: 0 = all defaults, 1 = BM64_W14 = 0, 2 = explicit BM128_MIN_M = 1 (W14 hook unset), 3 = explicit threshold + forced W14.
                auto run = [&](int route, uint64_t& d13, uint64_t& e13) {
                    p16w14_reset_hooks();
                    exl3_w4a8_moe_set_dedup_override_for_test(0);
                    if (route == 1) exl3_w4a8_moe_set_bm64_w14_override_for_test(0);
                    if (route == 2 || route == 3) exl3_w4a8_moe_set_bm128_override_for_test(1);
                    if (route == 3) exl3_w4a8_moe_set_bm64_w14_override_for_test(1);
                    poison(d_ws, ws_bytes);
                    const uint64_t a = p15c(Exl3W4A8P15Kernel::kMoeW13Bm64W14), b = p15c(Exl3W4A8P15Kernel::kMoeW13Bm128_8w);
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                                 d_ws.dev_ptr(), kMd, topk, true, 4u);
                    d13 = p15c(Exl3W4A8P15Kernel::kMoeW13Bm64W14) - a;
                    e13 = p15c(Exl3W4A8P15Kernel::kMoeW13Bm128_8w) - b;
                    return p16w14_dl_bits(d_y, static_cast<size_t>(kMd) * N, true);
                };
                uint64_t             d0 = 0u, e0 = 0u, d1 = 0u, e1 = 0u, d2 = 0u, e2 = 0u, d3 = 0u, e3 = 0u;
                const auto           y0 = run(0, d0, e0);
                const auto           y1 = run(1, d1, e1);
                const auto           y2 = run(2, d2, e2);
                const auto           y3 = run(3, d3, e3);
                if (d0 != 0u || e0 != 1u) ++cnt_bad; // default route (opt-in 0): bm128_8w
                if (d1 != 0u || e1 != 1u) ++cnt_bad; // `0`: bm128_8w
                if (d2 != 0u || e2 != 1u) ++cnt_bad; // explicit BM128 threshold: bm128_8w
                if (d3 != 1u || e3 != 0u) ++cnt_bad; // explicit threshold + forced W14: BM = 64
                d_def += p16w14_diff(y0, y1) + p16w14_diff(y2, y1) + p16w14_diff(y3, y1);
            });
            p16w14_reset_hooks();
            CHECK(d_def == 0u);
            CHECK(cnt_bad == 0u);
            std::printf("  ok   p16w14 moe_bm64 default-route gating M=%u diff=%zu count_mismatch=%zu\n", kMd, d_def, cnt_bad);
        }
    }

    p16w14_reset_hooks();
    std::printf("[p16-w14] done\n");
}
