// models/qwen4/tests/test_p18_w1_exl3.inc — Phase 18 [P18-W1] EXL3 W4A8 routed-MoE fused finalize (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here); then call `p18w1_exl3_test();` from `main()`. Every symbol is
// prefixed `p18w1_`:
//
//   void p18w1_exl3_test();
//
//   (P18-1) `MAGNETO_EXL3_W4A8_MOE_FIN_P18` 1 vs 0 on `launch_exl3_w4a8_moe_forward`, BITWISE (`y` words), F32 + BF16 outputs, on
//           * small shapes (E = 8, topk = 4, K = 1024, I = 256, N = 512 / 1024; `mul24` (4, 4, 4) / (4, 5, 6), `mul1` (6, 6, 4)):
//             M = 1 (`simt_w2` route), 2, 3, 4, 5, 8, 9, 16 (dedup `dedup_w2` route), 17 (grouped WMMA route, never fused);
//           * the PRODUCTION decode geometry (E = 16, topk = 8, K = 2048, I = 512, N = 2048, `mul24` (4, 4, 4)): M = 1 (K == 2048 ->
//             `simt_w13_sk` with its fused `done[]` epilogue runs right before the fused `simt_w2`: two self-resetting protocols back to back),
//             M = 5, 8 (also with 8-pair tiles, `DEDUP_TILE4 = 0` -> the `kTile = 8` fused instance), M = 16 (P = 128: the `w4_dedup_grid`
//             `++gy` padding row of the c = 16 shape), M = 17 (grouped route);
//           three routing patterns: spread + dropped expert ids, every token on the same experts (multi-pair tiles), EVERY id dropped
//           (`U == 0`: `y` must still be written as +0). `int64` mode 3 (the decode default, NO memset) on ONE persistent workspace per side,
//           zeroed once, M interleaved; after every fused run the fixed MoE header (`done[256]` | `counts` | `acc_i64[64][N]`) must be all-zero
//           again (self-reset contract). `int64` mode 1 (header memset per call) on a 0x5A-poisoned workspace. Counter `kMoeFinP18` +1
//           exactly when the route fuses.
//   (P18-2) Fallback routes keep the separate finalize and stay bitwise equal: `PREQ = 1` (WMMA preq sub-route for M >= 4),
//           `DEDUP_OPT2 = 1`, `DEDUP_W2_W15 = 1`, `MOE_I64 = 0` (`int32` + replay) -> counter +0 there, +1 for the routes that still fuse.
//   (P18-3) Sanitize: the `done[]` region poisoned with 0xFF between mode-3 calls -> still bitwise equal, header zero afterwards (M >= 2 only
//           at K == 2048: the pre-existing `simt_w13_sk` fused epilogue of M = 1 requires a zero `done[]` and does not sanitize).
//   (P18-4) Determinism / race stress (32 consecutive fused runs at M = 8 and M = 1) + HipGraph capture (M = 1 and M = 8, mode 3, fused)
//           replayed with mutated activations / expert ids / routing weights == the eager unfused route.
// Counter assertions only run when none of the env knobs that pick the routes is set (see `p18w1_env_clean`). Every override touched here is
// reset to -1 at the end (also on a failing CHECK: RAII guard), except `MOE_PREPQ_W16`, which is restored to the 0 that `main()` pins.

inline void p18w1_reset_hooks() {
    exl3_w4a8_moe_set_fin_p18_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(-1);
    exl3_w4a8_set_dedup_tile4_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(0); // `main()` pins it to 0 for the pre-W16 tests
}

struct P18w1HookGuard {
    ~P18w1HookGuard() { p18w1_reset_hooks(); }
};

inline bool p18w1_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

// The routes (and therefore the expected `kMoeFinP18` deltas) depend only on hooks this test pins, unless one of these is set in the env.
inline bool p18w1_env_clean() {
    const char* const names[] = {"MAGNETO_EXL3_W4A8_MOE_FIN_P18", "MAGNETO_EXL3_W4A8_DEDUP_W2_W11", "MAGNETO_EXL3_W4A8_DEDUP_W12",
                                 "MAGNETO_EXL3_W4A8_DEDUP_W2_W15", "MAGNETO_EXL3_W4A8_DEDUP_OPT2", "MAGNETO_EXL3_W4A8_DEDUP_TILE4",
                                 "MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M", "MAGNETO_EXL3_W4A8_DEDUP_W10", "MAGNETO_EXL3_W4A8_DEDUP_OPT",
                                 "MAGNETO_EXL3_W4A8_DEDUP_W13_W15"};
    for (const char* n : names) {
        if (!p18w1_env_unset(n)) return false;
    }
    return true;
}

inline uint64_t p18w1_align256(uint64_t v) { return (v + 255u) & ~uint64_t(255u); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p18w1_dl_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p18w1_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p18w1_nonzero(const std::vector<uint32_t>& v) {
    size_t n = 0u;
    for (uint32_t w : v) n += (w != 0u) ? 1u : 0u;
    return n;
}

inline uint64_t p18w1_fin_count() { return exl3_w4a8_p15_launch_count_for_test(Exl3W4A8P15Kernel::kMoeFinP18); }

// Routing variants of one fused / reference pair (all pin `PREQ`, OPT2, W2_W15 and the tile knob explicitly):
//   0 = default dedup route (`PREQ = 0`), 1 = `PREQ = 1` (WMMA preq sub-route for M >= 4), 2 = `DEDUP_OPT2 = 1`, 3 = `DEDUP_W2_W15 = 1`,
//   4 = `DEDUP_TILE4 = 0` (8-pair tiles for M = 5..8).
constexpr uint32_t kP18w1VarDefault = 1u << 0, kP18w1VarPreq = 1u << 1, kP18w1VarOpt2 = 1u << 2, kP18w1VarW15 = 1u << 3,
                   kP18w1VarTile8 = 1u << 4;

[[maybe_unused]] void p18w1_exl3_test() {
    std::printf("[p18-w1] EXL3 W4A8 routed MoE: finalize_i64 fused into the last w2 workgroup (0-bit-diff)...\n");
    Rng         r(18001);
    void* const st = gpu.st->native_handle();

    const P18w1HookGuard hook_guard{};
    p18w1_reset_hooks();
    const bool env_clean = p18w1_env_clean();

    constexpr uint32_t M_max = 17u;
    struct Cfg {
        uint32_t                E, topk, K, I, N, kbg, kbu, kbd;
        uint8_t                 cb;
        uint32_t                variants;
        std::vector<uint32_t>   Ms;
    };
    const std::vector<uint32_t> ms_small = {1u, 9u, 2u, 16u, 3u, 8u, 4u, 17u, 5u}; // interleaved on one persistent workspace
    const Cfg cfgs[] = {
        {8u, 4u, 1024u, 256u, 512u, 4u, 4u, 4u, kExl3CodebookMul24,
         kP18w1VarDefault | kP18w1VarPreq | kP18w1VarOpt2 | kP18w1VarW15, ms_small},
        {8u, 4u, 1024u, 256u, 1024u, 4u, 5u, 6u, kExl3CodebookMul24, kP18w1VarDefault | kP18w1VarPreq | kP18w1VarW15, ms_small},
        {8u, 4u, 1024u, 256u, 512u, 6u, 6u, 4u, kExl3CodebookMul1, kP18w1VarDefault, ms_small},
        // Production decode geometry (Qwen4-35B-A3B-EXL3-INT8 1x: H = 2048, moe I = 512, E (scaled down) = 16, topk = 8).
        {16u, 8u, 2048u, 512u, 2048u, 4u, 4u, 4u, kExl3CodebookMul24, kP18w1VarDefault | kP18w1VarTile8, {1u, 16u, 8u, 5u, 17u}},
    };

    for (const Cfg& cf : cfgs) {
        const uint32_t E = cf.E, topk = cf.topk, K = cf.K, I = cf.I, N = cf.N;
        const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
        const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
        const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);
        std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_u), tdv(E * e_tr_d);
        std::vector<uint16_t> gsuh(static_cast<size_t>(E) * K), usuh(static_cast<size_t>(E) * K), dsuh(static_cast<size_t>(E) * I);
        std::vector<uint16_t> gsvh(static_cast<size_t>(E) * I), usvh(static_cast<size_t>(E) * I), dsvh(static_cast<size_t>(E) * N);
        for (uint32_t e = 0u; e < E; ++e) {
            const auto a = rand_trellis(r, K, I, cf.kbg), b = rand_trellis(r, K, I, cf.kbu);
            const auto c = rand_trellis(r, I, N, cf.kbd);
            std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
            std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(e) * K));
            std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(e) * K));
            std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(e) * I));
            const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
            const auto v2 = rand_f16_scales(r, N, 0.05, 0.18);
            std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(e) * I));
            std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(e) * I));
            std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(e) * N));
        }
        DeviceBuffer     d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, cf.cb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, cf.cb};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, cf.cb};

        const uint64_t ws_bytes  = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
        // Fixed MoE header ([P14b]): done[256] (1 KiB) | counts[max(E, 2)] (256 B aligned) | acc_i64[64][N].
        const uint64_t hdr_bytes = 1024u + p18w1_align256(4u * std::max<uint32_t>(E, 2u)) + 8ull * 64u * N;
        CHECK(hdr_bytes <= ws_bytes);
        DeviceBuffer ws_on  = dalloc(ws_bytes); // persistent (mode 3) workspace of the fused side, zeroed once
        DeviceBuffer ws_off = dalloc(ws_bytes); // persistent (mode 3) workspace of the reference side, zeroed once
        DeviceBuffer ws_p   = dalloc(ws_bytes); // mode-1 workspace, 0x5A-poisoned before every call
        DeviceBuffer yb     = dalloc(uint64_t(M_max) * N * 4u);

        size_t d_y = 0u, d_fb = 0u, d_det = 0u, d_graph = 0u, hdr_bad = 0u, cnt_bad = 0u, n_fin = 0u, u0_nonzero = 0u;

        auto pin = [&](int variant, int fin, int i64_mode) {
            p18w1_reset_hooks();
            exl3_w4a8_moe_set_i64_override_for_test(i64_mode);
            exl3_w4a8_moe_set_dedup_override_for_test(16);
            exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
            exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(4);
            exl3_w4a8_set_preq_override_for_test(variant == 1 ? 1 : 0);
            exl3_w4a8_moe_set_dedup_opt2_override_for_test(variant == 2 ? 1 : 0);
            exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(variant == 3 ? 1 : 0);
            if (variant == 4) exl3_w4a8_set_dedup_tile4_override_for_test(0);
            exl3_w4a8_moe_set_fin_p18_override_for_test(fin);
        };
        // Expected `kMoeFinP18` delta of one fused-knob-on forward (`int64` modes). P = M * topk <= 128 for every dedup M used here.
        auto expect_fin = [&](uint32_t M, int variant) -> uint64_t {
            if (M == 1u) return 1u;                      // `simt_w2` (M < wmma_min_m = 4), whatever the dedup knobs say
            if (M > 16u) return 0u;                      // grouped WMMA route: separate finalize
            if (variant == 1) return (M < 4u) ? 1u : 0u; // PREQ = 1: SIMT preq route below the dedup WMMA min M, WMMA preq above
            if (variant == 2 || variant == 3) return 0u; // OPT2 / W2_W15 `w2` kernels keep the separate finalize
            return 1u;                                   // default (4-pair) and 8-pair legacy `dedup_w2`
        };
        auto hdr_zero = [&](const DeviceBuffer& w) {
            sync();
            return p18w1_nonzero(dl<uint32_t>(w.view(0, hdr_bytes), static_cast<size_t>(hdr_bytes / 4u)));
        };
        // One forward into `yb` (poisoned 0xA5 first); returns the `kMoeFinP18` delta.
        auto fwd = [&](DeviceBuffer& ws, const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts, uint32_t M, bool f32,
                       bool poison_ws, std::vector<uint32_t>& y) {
            if (poison_ws) CHECK_OK(gpu.st->memset_async(ws.view(), 0x5A, ws_bytes));
            CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * N * 4u));
            const uint64_t c0 = p18w1_fin_count();
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, yb.dev_ptr(), ws.dev_ptr(), M, topk,
                                         f32, 4u);
            y = p18w1_dl_bits(yb, static_cast<size_t>(M) * N, f32);
            return p18w1_fin_count() - c0;
        };

        for (uint32_t pattern = 0u; pattern < 3u; ++pattern) { // 0 = spread + dropped, 1 = same experts per token, 2 = every id dropped
            const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
            std::vector<int32_t> ids(M_max * topk);
            std::vector<float>   wts(M_max * topk);
            for (uint32_t m = 0u; m < M_max; ++m) {
                for (uint32_t k = 0u; k < topk; ++k) {
                    const uint32_t p = m * topk + k;
                    ids[p] = (pattern == 1u) ? static_cast<int32_t>(k % E) : static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                    if ((pattern == 0u && ((p % 11u) == 10u || m == 5u)) || pattern == 2u) ids[p] = -1;
                    wts[p] = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                }
            }
            DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);

            // (P18-1) + (P18-2): interleaved M on the persistent mode-3 workspaces, then mode 1 on a poisoned workspace.
            for (int variant = 0; variant < 5; ++variant) {
                if ((cf.variants & (1u << variant)) == 0u) continue;
                for (uint32_t M : cf.Ms) {
                    if (variant == 4 && (M < 5u || M > 8u)) continue; // the tile knob only decides M = 5..8
                    for (bool f32 : {true, false}) {
                        std::vector<uint32_t> y_off, y_on, y_p_off, y_p_on;
                        pin(variant, 0, 3);
                        const uint64_t c_off = fwd(ws_off, d_x, d_ids, d_wts, M, f32, false, y_off);
                        pin(variant, 1, 3);
                        const uint64_t c_on = fwd(ws_on, d_x, d_ids, d_wts, M, f32, false, y_on);
                        const size_t   hz   = hdr_zero(ws_on);
                        pin(variant, 0, 1);
                        fwd(ws_p, d_x, d_ids, d_wts, M, f32, true, y_p_off);
                        pin(variant, 1, 1);
                        const uint64_t c_p = fwd(ws_p, d_x, d_ids, d_wts, M, f32, true, y_p_on);
                        const size_t   d   = p18w1_diff(y_on, y_off);
                        const size_t   dp  = p18w1_diff(y_p_on, y_p_off) + p18w1_diff(y_p_off, y_off);
                        if (d != 0u || dp != 0u || hz != 0u) {
                            std::fprintf(stderr,
                                         "  FAIL p18w1 cb=%u kb=%u/%u/%u K=%u I=%u N=%u topk=%u pat=%u var=%d M=%u f32=%d diff=%zu mode1_diff=%zu "
                                         "hdr_nonzero=%zu\n",
                                         unsigned(cf.cb), cf.kbg, cf.kbu, cf.kbd, K, I, N, topk, pattern, variant, M, f32 ? 1 : 0, d, dp, hz);
                        }
                        if (variant == 0 || variant == 4) d_y += d + dp;
                        else                              d_fb += d + dp;
                        hdr_bad += hz;
                        if (pattern == 2u) u0_nonzero += p18w1_nonzero(y_on); // every id dropped: y == +0.0 everywhere
                        const uint64_t want = expect_fin(M, variant);
                        if (env_clean && (c_off != 0u || c_on != want || c_p != want)) {
                            std::fprintf(stderr, "  FAIL p18w1 counter var=%d M=%u off=%llu on=%llu mode1=%llu (want %llu)\n", variant, M,
                                         static_cast<unsigned long long>(c_off), static_cast<unsigned long long>(c_on),
                                         static_cast<unsigned long long>(c_p), static_cast<unsigned long long>(want));
                            ++cnt_bad;
                        }
                        n_fin += static_cast<size_t>(c_on);
                    }
                }
            }

            // (P18-2) `MOE_I64 = 0` (`int32` + replay): never fused, still equal.
            for (uint32_t M : {1u, 8u}) {
                std::vector<uint32_t> y_off, y_on;
                pin(0, 0, 0);
                fwd(ws_p, d_x, d_ids, d_wts, M, true, true, y_off);
                pin(0, 1, 0);
                const uint64_t c = fwd(ws_p, d_x, d_ids, d_wts, M, true, true, y_on);
                d_fb += p18w1_diff(y_on, y_off);
                if (env_clean && c != 0u) ++cnt_bad;
            }

            if (pattern != 0u) continue;

            // (P18-3) Sanitize: poison only `done[]` of the persistent fused workspace with 0xFF between mode-3 calls.
            for (uint32_t M : {8u, 1u, 16u}) {
                if (M == 1u && K == 2048u) continue; // `simt_w13_sk`'s fused epilogue (pre-P18) needs a zero `done[]`
                std::vector<uint32_t> y_off, y_on;
                pin(0, 0, 3);
                fwd(ws_off, d_x, d_ids, d_wts, M, true, false, y_off);
                // Sanitize the `done[]` words `kFin` uses (`done[0 .. N/128-1]` + `done[255]`) without corrupting
                // unused `done[N/128 .. 254]` words needed by `simt_w13_sk`'s pre-P18 fused epilogue on `ws_on`.
                CHECK_OK(gpu.st->memset_async(ws_on.view(0, static_cast<uint64_t>(N >> 7) * 4u), 0xFF,
                                              static_cast<uint64_t>(N >> 7) * 4u));
                CHECK_OK(gpu.st->memset_async(ws_on.view(255u * 4u, 4u), 0xFF, 4u));
                pin(0, 1, 3);
                fwd(ws_on, d_x, d_ids, d_wts, M, true, false, y_on);
                const size_t d  = p18w1_diff(y_on, y_off);
                const size_t hz = hdr_zero(ws_on);
                if (d != 0u || hz != 0u) std::fprintf(stderr, "  FAIL p18w1 sanitize K=%u M=%u diff=%zu hdr_nonzero=%zu\n", K, M, d, hz);
                d_y += d;
                hdr_bad += hz;
            }

            // (P18-4) Determinism / race stress: 32 consecutive fused runs (mode 3, persistent workspace) == the unfused reference.
            for (uint32_t M : {8u, 1u}) {
                std::vector<uint32_t> ref;
                pin(0, 0, 3);
                fwd(ws_off, d_x, d_ids, d_wts, M, true, false, ref);
                pin(0, 1, 3);
                for (int rep = 0; rep < 32; ++rep) {
                    std::vector<uint32_t> y;
                    fwd(ws_on, d_x, d_ids, d_wts, M, true, false, y);
                    d_det += p18w1_diff(y, ref);
                }
                hdr_bad += hdr_zero(ws_on);
            }

            // (P18-4) HipGraph: capture the fused forward (mode 3, no memset inside) once per M, replay with mutated x / ids / wts in the SAME
            // device buffers == the eager unfused forward on the same inputs; the persistent header must stay zero across replays.
            for (uint32_t kM : {1u, 8u}) {
                pin(0, 1, 3);
                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, yb.dev_ptr(), ws_on.dev_ptr(), kM,
                                             topk, true, 4u);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec == nullptr || !exec->valid()) continue;
                for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                    const auto           nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                    std::vector<int32_t> nids(M_max * topk);
                    std::vector<float>   nwts(M_max * topk);
                    for (uint32_t m = 0u; m < M_max; ++m) {
                        for (uint32_t k = 0u; k < topk; ++k) {
                            nids[m * topk + k] = static_cast<int32_t>((m * (rep + 2u) + k * 3u + rep) % E);
                            if (rep == 2u && k == 1u) nids[m * topk + k] = -1; // a dropped expert per token on one replay
                            nwts[m * topk + k] = static_cast<float>((0.5 + 0.0625 * double(rep)) * (1.0 + 0.25 * double(k)) / double(topk));
                        }
                    }
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p18w1_dl_bits(yb, static_cast<size_t>(kM) * N, true);
                    hdr_bad += hdr_zero(ws_on);
                    std::vector<uint32_t> ye;
                    pin(0, 0, 3);
                    fwd(ws_off, d_x, d_ids, d_wts, kM, true, false, ye);
                    pin(0, 1, 3);
                    d_graph += p18w1_diff(yg, ye);
                }
            }
        }
        p18w1_reset_hooks();
        CHECK(d_y == 0u);
        CHECK(d_fb == 0u);
        CHECK(d_det == 0u);
        CHECK(d_graph == 0u);
        CHECK(hdr_bad == 0u);
        CHECK(u0_nonzero == 0u);
        if (env_clean) {
            CHECK(cnt_bad == 0u);
            CHECK(n_fin > 0u);
        }
        std::printf("  ok   p18w1 moe fin cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u y_diff=%zu fallback_diff=%zu determinism_diff=%zu "
                    "graph_diff=%zu hdr_nonzero=%zu all_dropped_nonzero=%zu fused_forwards=%zu count_mismatch=%zu\n",
                    unsigned(cf.cb), cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, d_y, d_fb, d_det, d_graph, hdr_bad, u0_nonzero, n_fin, cnt_bad);
    }

    p18w1_reset_hooks();
    std::printf("[p18-w1] done\n");
}
