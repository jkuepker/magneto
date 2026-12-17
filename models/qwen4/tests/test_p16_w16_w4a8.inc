// models/qwen4/tests/test_p16_w16_w4a8.inc — Phase 16 [P16-W16] W4A8 (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here); then call `p16w16_w4a8_test();` from `main()`. Defines (every
// other symbol is prefixed `p16w16_`):
//
//   void p16w16_w4a8_test();
//
//   (W16-1) `launch_exl3_w4a8_dense_recon` (reconstruct-once zero-trellis INT8 WMMA GEMM) vs `launch_exl3_w4a8_dense`, BITWISE (`memcmp`-style
//           word compare) for `mul24` `k_bits` 4 / 5 / 6 / 8, F32 + BF16 outputs, M = 512 / 600 (ragged tail) / 768 / 1024 / 2048, on 0xA5-poisoned
//           `y` and 0x5A-poisoned scratch; recon launch counter +1 exactly when the path is eligible and +0 for every fallback (M < min M,
//           `MIN_M` hook incl. its [64, 16384] clamp, `RECON_I8_W16 = 0`, `recon_scratch == nullptr`, `recon_scratch_bytes < K * 128`, `force_simt`,
//           `M < wmma_min_m`, `mul1` codebook) -- the fallbacks must equal `launch_exl3_w4a8_dense` too. N-chunked scratch (K * 128 = 4 chunks, K * 256
//           = 2 chunks, an odd byte count = chunks of 384 + 128 columns). 16 consecutive M = 1024 runs identical (determinism / LDS race stress),
//           HipGraph capture + replays with fresh activations.
//   (W16-2) `MAGNETO_EXL3_W4A8_MOE_PREPQ_W16` 1 vs 0 on the dedup MoE (`M` = 1, 2, 4, 8, 16, 17; `k_bits` (4, 5, 6) / (6, 6, 4); spread + dropped ids / every
//           token the same experts = multi-pair buckets): `y` bitwise equal; counter +1 exactly for `2 <= M <= 16` with `PREQ` unset and the knob on, +0
//           when off, for `M = 1`, `M = 17` and when `PREQ` is pinned explicitly (`PREQ = 0` keeps the legacy route, y still equal). HipGraph capture
//           (M = 8) + replays with mutated activations / expert ids / routing weights == the eager legacy route.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p16w16_reset_hooks() {
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    exl3_w4a8_set_swizzle_w15_override_for_test(-1);
}

struct P16w16HookGuard {
    ~P16w16HookGuard() { p16w16_reset_hooks(); }
};

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p16w16_dl_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p16w16_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p16w16_nonfinite(const std::vector<uint32_t>& v, bool f32) {
    size_t n = 0u;
    for (uint32_t w : v) {
        const bool nf = f32 ? ((w & 0x7F800000u) == 0x7F800000u) : ((w & 0x7F80u) == 0x7F80u);
        n += nf ? 1u : 0u;
    }
    return n;
}

inline bool p16w16_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

[[maybe_unused]] void p16w16_w4a8_test() {
    std::printf("[p16-w16] EXL3 W4A8: reconstruct-once INT8 dense prefill + pre-quantized dedup MoE (0-bit-diff)...\n");
    Rng         r(16016);
    void* const st = gpu.st->native_handle();

    const P16w16HookGuard hook_guard{};
    p16w16_reset_hooks();

    const bool recon_env_unset = p16w16_env_unset("MAGNETO_EXL3_W4A8_RECON_I8_W16") && p16w16_env_unset("MAGNETO_EXL3_W4A8_RECON_I8_MIN_M");
    const bool prepq_env_unset = p16w16_env_unset("MAGNETO_EXL3_W4A8_MOE_PREPQ_W16") && p16w16_env_unset("MAGNETO_EXL3_W4A8_PREQ");

    // ------------------------------------------------------------------------------------------------------------
    // (W16-1) launch_exl3_w4a8_dense_recon vs launch_exl3_w4a8_dense.
    // ------------------------------------------------------------------------------------------------------------
    {
        constexpr uint32_t M_max = 2048u;
        constexpr uint32_t K     = 512u;
        constexpr uint32_t N     = 1024u;
        for (uint32_t kb : {4u, 5u, 6u, 8u}) {
            const auto   x     = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
            DeviceBuffer d_x   = dup(x);
            DeviceBuffer d_suh = dup(rand_f16_signs(r, K));
            DeviceBuffer d_tr  = dup(rand_trellis(r, K, N, kb));
            DeviceBuffer d_svh = dup(rand_f16_scales(r, N, 0.04, 0.16));
            const Exl3LinearView w{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, kb, kExl3CodebookMul24};
            DeviceBuffer         d_ws      = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, N));
            DeviceBuffer         d_y       = dalloc(uint64_t(M_max) * N * 4u);
            const uint64_t       scr_bytes = uint64_t(K) * N;
            DeviceBuffer         d_scr     = dalloc(scr_bytes);
            size_t               d_out = 0u, d_det = 0u, d_graph = 0u, d_fb = 0u, nonfin = 0u, cnt_bad = 0u, n_rec = 0u;

            // `which`: 0 = launch_exl3_w4a8_dense (reference), 1 = launch_exl3_w4a8_dense_recon. Returns the recon counter delta.
            auto run = [&](int which, uint32_t M, bool f32, std::vector<uint32_t>& out, void* scr, uint64_t scr_b, uint32_t wmma_min_m,
                           bool simt, const Exl3LinearView& wv) {
                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M) * N * 4u));
                CHECK_OK(gpu.st->memset_async(d_scr.view(), 0x5A, scr_bytes));
                exl3_w4a8_reset_recon_i8_w16_launches_for_test();
                if (which == 0) {
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, wmma_min_m, simt);
                } else {
                    launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), scr, scr_b, M, f32, wmma_min_m, simt);
                }
                out = p16w16_dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                return exl3_w4a8_recon_i8_w16_launches_for_test();
            };

            // Main matrix: every eligible (M, dtype) is bit-identical and takes the reconstruct path.
            for (uint32_t M : {512u, 600u, 768u, 1024u, 2048u}) {
                for (bool f32 : {false, true}) {
                    p16w16_reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(1);
                    exl3_w4a8_set_recon_i8_w16_override_for_test(1);
                    exl3_w4a8_set_recon_i8_min_m_override_for_test(512);
                    std::vector<uint32_t> y0, y1;
                    run(0, M, f32, y0, d_scr.dev_ptr(), scr_bytes, 4u, false, w);
                    const uint64_t c = run(1, M, f32, y1, d_scr.dev_ptr(), scr_bytes, 4u, false, w);
                    const size_t   d = p16w16_diff(y1, y0);
                    if (d != 0u) std::fprintf(stderr, "  FAIL p16w16 recon kb=%u M=%u f32=%d diff=%zu\n", kb, M, f32 ? 1 : 0, d);
                    d_out += d;
                    nonfin += p16w16_nonfinite(y1, f32);
                    if (c != 1u) ++cnt_bad;
                    n_rec += static_cast<size_t>(c);
                }
            }

            // Fallbacks: no recon launch, output == launch_exl3_w4a8_dense.
            {
                struct Fb {
                    const char* name;
                    uint32_t    M;
                    int         recon_ov, min_m_ov;
                    bool        null_scr, small_scr, simt;
                    uint32_t    wmma_min_m;
                    uint64_t    expect;
                };
                const Fb fbs[] = {
                    {"M < min_m", 256u, 1, 512, false, false, false, 4u, 0u},
                    {"M == 64", 64u, 1, 512, false, false, false, 4u, 0u},
                    {"knob off", 1024u, 0, 512, false, false, false, 4u, 0u},
                    {"null scratch", 1024u, 1, 512, true, false, false, 4u, 0u},
                    {"scratch < K * 128", 1024u, 1, 512, false, true, false, 4u, 0u},
                    {"force_simt", 1024u, 1, 512, false, false, true, 4u, 0u},
                    {"M < wmma_min_m", 1024u, 1, 512, false, false, false, 2048u, 0u},
                    {"min_m hook 1024, M = 768", 768u, 1, 1024, false, false, false, 4u, 0u},
                    {"min_m hook 1024, M = 1024", 1024u, 1, 1024, false, false, false, 4u, 1u},
                    {"min_m hook 1 clamps to 64, M = 64", 64u, 1, 1, false, false, false, 4u, 0u}, // `> 0` hook = that value; 1 -> clamp 64; but 64 < M test below
                };
                for (const Fb& f : fbs) {
                    p16w16_reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(1);
                    exl3_w4a8_set_recon_i8_w16_override_for_test(f.recon_ov);
                    exl3_w4a8_set_recon_i8_min_m_override_for_test(f.min_m_ov);
                    uint64_t expect = f.expect;
                    // min_m hook value 1 clamps up to 64: M = 64 is then recon-eligible.
                    if (f.min_m_ov == 1 && f.M == 64u) expect = 1u;
                    std::vector<uint32_t> y0, y1;
                    run(0, f.M, true, y0, d_scr.dev_ptr(), scr_bytes, f.wmma_min_m, f.simt, w);
                    const uint64_t c = run(1, f.M, true, y1, f.null_scr ? nullptr : d_scr.dev_ptr(),
                                           f.small_scr ? (uint64_t(K) * 128u - 1u) : scr_bytes, f.wmma_min_m, f.simt, w);
                    const size_t d = p16w16_diff(y1, y0);
                    if (d != 0u || c != expect) {
                        std::fprintf(stderr, "  FAIL p16w16 fallback '%s' kb=%u diff=%zu counter=%llu (expected %llu)\n", f.name, kb, d,
                                     static_cast<unsigned long long>(c), static_cast<unsigned long long>(expect));
                    }
                    d_fb += d;
                    if (c != expect) ++cnt_bad;
                }
                // mul1 codebook: never reconstructs (decoded `mul24`-only), same bits as the dense path.
                p16w16_reset_hooks();
                exl3_w4a8_set_atomic_sk_override_for_test(1);
                exl3_w4a8_set_recon_i8_w16_override_for_test(1);
                const Exl3LinearView w1{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, kb, kExl3CodebookMul1};
                std::vector<uint32_t> y0, y1;
                run(0, 1024u, true, y0, d_scr.dev_ptr(), scr_bytes, 4u, false, w1);
                const uint64_t c = run(1, 1024u, true, y1, d_scr.dev_ptr(), scr_bytes, 4u, false, w1);
                d_fb += p16w16_diff(y1, y0);
                if (c != 0u) ++cnt_bad;
            }

            // Determinism / race stress: 16 consecutive M = 1024 runs, all identical to run 0 and to the dense path.
            {
                p16w16_reset_hooks();
                exl3_w4a8_set_atomic_sk_override_for_test(1);
                exl3_w4a8_set_recon_i8_w16_override_for_test(1);
                std::vector<uint32_t> ref, first;
                run(0, 1024u, true, ref, d_scr.dev_ptr(), scr_bytes, 4u, false, w);
                for (int rep = 0; rep < 16; ++rep) {
                    std::vector<uint32_t> y;
                    run(1, 1024u, true, y, d_scr.dev_ptr(), scr_bytes, 4u, false, w);
                    if (rep == 0) first = y;
                    d_det += p16w16_diff(y, first) + p16w16_diff(y, ref);
                }
            }

            // HipGraph: capture the recon launch once (M = 1024), replay with fresh activations == eager `launch_exl3_w4a8_dense`.
            {
                constexpr uint32_t kM = 1024u;
                p16w16_reset_hooks();
                exl3_w4a8_set_atomic_sk_override_for_test(1);
                exl3_w4a8_set_recon_i8_w16_override_for_test(1);
                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w, d_y.dev_ptr(), d_ws.dev_ptr(), d_scr.dev_ptr(), scr_bytes, kM, true, 4u, false);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 3; ++rep) {
                        const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                        upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kM) * N * 4u));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        const auto            yg = p16w16_dl_bits(d_y, static_cast<size_t>(kM) * N, true);
                        std::vector<uint32_t> ye;
                        run(0, kM, true, ye, d_scr.dev_ptr(), scr_bytes, 4u, false, w);
                        d_graph += p16w16_diff(yg, ye);
                    }
                }
            }
            p16w16_reset_hooks();
            CHECK(d_out == 0u);
            CHECK(d_fb == 0u);
            CHECK(d_det == 0u);
            CHECK(d_graph == 0u);
            CHECK(nonfin == 0u);
            if (recon_env_unset) {
                CHECK(cnt_bad == 0u);
                CHECK(n_rec > 0u);
            }
            std::printf("  ok   p16w16 recon dense kb=%u K=%u N=%u diff=%zu fallback_diff=%zu determinism_diff=%zu graph_diff=%zu nonfinite=%zu "
                        "recon_launches=%zu count_mismatch=%zu\n",
                        kb, K, N, d_out, d_fb, d_det, d_graph, nonfin, n_rec, cnt_bad);
        }

        // N-chunked scratch: K = 256, N = 512, `recon_scratch_bytes` < K * N -> several 128-multiple column chunks, full [M, N] bit-identical.
        {
            constexpr uint32_t Kc = 256u, Nc = 512u, Mc = 1024u;
            size_t             d_ch = 0u, cnt_bad = 0u;
            for (uint32_t kb : {4u, 6u}) {
                const auto   x     = rand_bf16(r, static_cast<size_t>(Mc) * Kc, 0.7);
                DeviceBuffer d_x   = dup(x);
                DeviceBuffer d_suh = dup(rand_f16_signs(r, Kc));
                DeviceBuffer d_tr  = dup(rand_trellis(r, Kc, Nc, kb));
                DeviceBuffer d_svh = dup(rand_f16_scales(r, Nc, 0.04, 0.16));
                const Exl3LinearView w{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), Kc, Nc, kb, kExl3CodebookMul24};
                DeviceBuffer         d_ws  = dalloc(exl3_w4a8_dense_ws_bytes(Mc, Kc, Nc));
                DeviceBuffer         d_y   = dalloc(uint64_t(Mc) * Nc * 4u);
                const uint64_t       full  = uint64_t(Kc) * Nc;
                DeviceBuffer         d_scr = dalloc(full);
                for (bool f32 : {true, false}) {
                    p16w16_reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(1);
                    exl3_w4a8_set_recon_i8_w16_override_for_test(1);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(Mc) * Nc * 4u));
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w, d_y.dev_ptr(), d_ws.dev_ptr(), Mc, f32, 4u, false);
                    const auto y0 = p16w16_dl_bits(d_y, static_cast<size_t>(Mc) * Nc, f32);
                    // 4 chunks (128 cols), 2 chunks (256), 128-col chunks from an odd byte count, 384 + 128 columns, one chunk.
                    for (uint64_t bytes : {uint64_t(Kc) * 128u, uint64_t(Kc) * 256u, uint64_t(Kc) * 200u, full - 1u, full}) {
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(Mc) * Nc * 4u));
                        CHECK_OK(gpu.st->memset_async(d_scr.view(), 0x5A, full));
                        exl3_w4a8_reset_recon_i8_w16_launches_for_test();
                        launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w, d_y.dev_ptr(), d_ws.dev_ptr(), d_scr.dev_ptr(), bytes, Mc, f32, 4u, false);
                        const auto y1 = p16w16_dl_bits(d_y, static_cast<size_t>(Mc) * Nc, f32);
                        const size_t d = p16w16_diff(y1, y0);
                        if (d != 0u) std::fprintf(stderr, "  FAIL p16w16 chunked kb=%u f32=%d bytes=%llu diff=%zu\n", kb, f32 ? 1 : 0,
                                                  static_cast<unsigned long long>(bytes), d);
                        d_ch += d;
                        if (exl3_w4a8_recon_i8_w16_launches_for_test() != 1u) ++cnt_bad;
                    }
                }
            }
            p16w16_reset_hooks();
            CHECK(d_ch == 0u);
            if (recon_env_unset) CHECK(cnt_bad == 0u);
            std::printf("  ok   p16w16 recon dense N-chunked scratch diff=%zu count_mismatch=%zu\n", d_ch, cnt_bad);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (W16-2) MOE_PREPQ_W16 1 vs 0 on the dedup MoE.
    // ------------------------------------------------------------------------------------------------------------
    {
        constexpr uint32_t E = 8u, topk = 4u, K = 1024u, I = 256u, N = 512u, M_max = 17u;
        const struct {
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{4u, 5u, 6u}, {6u, 6u, 4u}};
        for (const auto& cf : cfgs) {
            const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
            const size_t e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
            const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);
            std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_u), tdv(E * e_tr_d);
            std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
            for (uint32_t e = 0u; e < E; ++e) {
                const auto a = rand_trellis(r, K, I, cf.kbg), b = rand_trellis(r, K, I, cf.kbu);
                const auto c = rand_trellis(r, I, N, cf.kbd);
                std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
                std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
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
            DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
            DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
            DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
            Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, kExl3CodebookMul24};
            Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, kExl3CodebookMul24};
            Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, kExl3CodebookMul24};
            const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
            DeviceBuffer     wsb      = dalloc(ws_bytes);
            DeviceBuffer     yb       = dalloc(uint64_t(M_max) * N * 4u);

            size_t d_y = 0u, d_pin = 0u, d_graph = 0u, nonfin = 0u, cnt_bad = 0u, n_prep = 0u;
            for (uint32_t pattern = 0u; pattern < 2u; ++pattern) { // 0 = spread + dropped ids, 1 = every token the same experts
                const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                std::vector<int32_t> ids(M_max * topk);
                std::vector<float>   wts(M_max * topk);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint32_t p = m * topk + k;
                        ids[p]           = (pattern == 1u) ? static_cast<int32_t>(k % E) : static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                        if (pattern == 0u && ((p % 11u) == 10u || m == 5u)) ids[p] = -1;
                        wts[p] = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                    }
                }
                DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);

                // `mode`: -1 = hook default, 0 / 1 = PREPQ_W16 forced; `preq_pin` -1 = unset, else the explicit PREQ hook value.
                auto fwd = [&](uint32_t M, int mode, int preq_pin, std::vector<uint32_t>& y) {
                    p16w16_reset_hooks();
                    exl3_w4a8_moe_set_i64_override_for_test(1);
                    exl3_w4a8_moe_set_dedup_override_for_test(16);
                    exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
                    exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                    exl3_w4a8_set_moe_prepq_w16_override_for_test(mode);
                    exl3_w4a8_set_preq_override_for_test(preq_pin);
                    CHECK_OK(gpu.st->memset_async(wsb.view(), 0x5A, ws_bytes));
                    CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    exl3_w4a8_reset_moe_prepq_w16_launches_for_test();
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, yb.dev_ptr(), wsb.dev_ptr(), M,
                                                 topk, true, 4u);
                    y = p16w16_dl_bits(yb, static_cast<size_t>(M) * N, true);
                    return exl3_w4a8_moe_prepq_w16_launches_for_test();
                };
                for (uint32_t M : {1u, 2u, 4u, 8u, 16u, 17u}) {
                    std::vector<uint32_t> y_off, y_on, y_pin;
                    const uint64_t c_off = fwd(M, 0, -1, y_off);
                    const uint64_t c_on  = fwd(M, 1, -1, y_on);
                    const uint64_t c_pin = fwd(M, 1, 0, y_pin); // explicit PREQ = 0 keeps the legacy route
                    const size_t   d     = p16w16_diff(y_on, y_off);
                    const size_t   dp    = p16w16_diff(y_pin, y_off);
                    if (d != 0u || dp != 0u) {
                        std::fprintf(stderr, "  FAIL p16w16 prepq kbg=%u pat=%u M=%u diff=%zu pinned_diff=%zu\n", cf.kbg, pattern, M, d, dp);
                    }
                    d_y += d;
                    d_pin += dp;
                    nonfin += p16w16_nonfinite(y_on, true);
                    if (prepq_env_unset) {
                        const uint64_t want = (M >= 2u && M <= 16u) ? 1u : 0u;
                        if (c_off != 0u || c_on != want || c_pin != 0u) {
                            std::fprintf(stderr, "  FAIL p16w16 prepq counters M=%u off=%llu on=%llu (want %llu) pinned=%llu\n", M,
                                         static_cast<unsigned long long>(c_off), static_cast<unsigned long long>(c_on),
                                         static_cast<unsigned long long>(want), static_cast<unsigned long long>(c_pin));
                            ++cnt_bad;
                        }
                    }
                    n_prep += static_cast<size_t>(c_on);
                }

                // HipGraph: capture the PREPQ forward (M = 8) once; replay with mutated x / expert ids / routing weights in the SAME device
                // buffers == the eager legacy route on the same inputs.
                if (pattern == 0u) {
                    constexpr uint32_t kM = 8u;
                    p16w16_reset_hooks();
                    exl3_w4a8_moe_set_i64_override_for_test(1);
                    exl3_w4a8_moe_set_dedup_override_for_test(16);
                    exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
                    exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                    exl3_w4a8_set_moe_prepq_w16_override_for_test(1);
                    std::unique_ptr<HipGraphExec> exec;
                    CHECK_OK(gpu.st->begin_capture());
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, yb.dev_ptr(), wsb.dev_ptr(), kM,
                                                 topk, true, 4u);
                    CHECK_OK(gpu.st->end_capture(&exec));
                    CHECK(exec != nullptr && exec->valid());
                    if (exec != nullptr && exec->valid()) {
                        for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                            const auto           nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                            std::vector<int32_t> nids(M_max * topk);
                            std::vector<float>   nwts(M_max * topk);
                            for (uint32_t m = 0u; m < M_max; ++m) {
                                for (uint32_t k = 0u; k < topk; ++k) {
                                    nids[m * topk + k] = static_cast<int32_t>((m * (rep + 2u) + k * 3u + rep) % E); // k * 3 mod 8: distinct per token
                                    nwts[m * topk + k] = static_cast<float>((0.5 + 0.0625 * double(rep)) * (1.0 + 0.25 * double(k)) / double(topk));
                                }
                            }
                            upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                            upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                            upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                            CHECK_OK(gpu.st->memset_async(wsb.view(), 0x5A, ws_bytes));
                            CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            CHECK_OK(gpu.st->launch_graph(*exec));
                            const auto            yg = p16w16_dl_bits(yb, static_cast<size_t>(kM) * N, true);
                            std::vector<uint32_t> ye;
                            fwd(kM, 0, -1, ye);
                            d_graph += p16w16_diff(yg, ye);
                        }
                    }
                }
            }
            p16w16_reset_hooks();
            CHECK(d_y == 0u);
            CHECK(d_pin == 0u);
            CHECK(d_graph == 0u);
            CHECK(nonfin == 0u);
            if (prepq_env_unset) {
                CHECK(cnt_bad == 0u);
                CHECK(n_prep > 0u);
            }
            std::printf("  ok   p16w16 moe prepq kb=%u/%u/%u y_diff=%zu pinned_diff=%zu graph_diff=%zu nonfinite=%zu prepq_launches=%zu "
                        "count_mismatch=%zu\n",
                        cf.kbg, cf.kbu, cf.kbd, d_y, d_pin, d_graph, nonfin, n_prep, cnt_bad);
        }
    }

    p16w16_reset_hooks();
    std::printf("[p16-w16] done\n");
}
