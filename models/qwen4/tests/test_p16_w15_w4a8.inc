// models/qwen4/tests/test_p16_w15_w4a8.inc — Phase 16 [P16-W15] W4A8 (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers, the
// `CHECK` / `CHECK_OK` macros and `test_p16_w14_w4a8.inc` (no includes, no `main`, no namespaces here); then call `p16w15_w4a8_test();`
// from `main()`. Defines (every other symbol is prefixed `p16w15_`):
//
//   void p16w15_w4a8_test();
//
//   (W15-1) `MAGNETO_EXL3_W4A8_DEDUP_W13_W15` + `MAGNETO_EXL3_W4A8_DEDUP_W2_W15` 1 vs 0 on the PREQ = 0 SIMT dedup MoE (W10 route, 4-pair
//           tiles): `mul24` / `mul1` / mixed codebooks, k_bits (4,5,6) / (5,5,4) / (4,4,5), (K, I, N) = (2048, 512, 2048) / (1024, 512, 1024)
//           [both W15 kernels] / (2048, 256, 1024) [w13 falls back to W10] / (1024, 128, 384) [w2 falls back: N % 256 != 0], M = 2, 3, 4, 5,
//           8, 9, 16, three routing patterns (spread + dropped ids + an all-dropped token / every token the same experts = full 4-pair
//           tiles split over several tiles / rotating window), `DEDUP_CNT1` 1 / 0, `MOE_I64` 1 (`int64`) / 0 (`int32` + replay), each
//           W15 knob alone, `DEDUP_OPT2 = 1` (w2_w15 replacing `dedup_w2<.., kOpt2>`), the PREQ = 1 SIMT route (M = 2, 3: w2_w15 after
//           `dedup_w13_preq`, `y` only). Compared BITWISE: `y` AND the whole poisoned
//           workspace (`mid` / `mid_sc` / `mid_sum` written by w13, accumulators, tile table). Exact launch-counter deltas
//           (`kDedupW13W15`, `kDedupW2W15`, `kDedupW10`). `rows_exact` vs sequential `M = 1`, HipGraph capture + replay.
//   (W15-2) precedence / modes: explicit `DEDUP_W2_W11 = 1` and `DEDUP_W12 = 1` keep their kernels (W15 counters +0), `DEDUP_W10 = 2`
//           keeps the forced W10 variant, w2_w15 test modes 2 / 3 (2 / 1 column blocks), the default route (hooks `-1`, env unset) runs
//           both W15 kernels; LARGE-magnitude `mul1` / `mul24` problems whose `MOE_I64 = 0` run takes the `int32` overflow replay
//           (`kOvfReplay` w2_w15 instance; asserted via output magnitude > 16384 like `test_p14_w1.inc`).
//   (W15-3) `MAGNETO_EXL3_W4A8_SWIZZLE_W15` 1 vs 0 on `launch_exl3_w4a8_dense`: M = 1, 4, 16 (no `dense_gemm`), 64 (BM = 64), 511 (BM = 128,
//           below the threshold), 512, 1000 (tail rows), 1024, 4096; (K, N) = (2048, 2048) / (1024, 4096) (grids padded by
//           `avoid_2048_wave_stall`) / (2048, 512) (threshold edge) / (1024, 384) (N < 512: never swizzled); `mul24` + `mul1`; routes default
//           (8-wave `kPp` + `kW11`), `DENSE_8W = 0` (512-thread BM = 128) and `DENSE_GEMM_W13 = 1`; F32 + BF16 outputs on 0xA5-poisoned `y`
//           (a skipped / duplicated tile cannot hide). `kDenseSwizzleW15` +1 exactly when `M >= 512 && N >= 512`. `rows_exact` vs `M = 1`,
//           HipGraph capture + replay.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p16w15_reset_hooks() {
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
    exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_cnt1_override_for_test(-1);
    exl3_w4a8_set_dedup_tile4_override_for_test(-1);
    exl3_w4a8_set_multi_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_moe_set_moe_8w_override_for_test(-1);
    exl3_w4a8_moe_set_bk32_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    exl3_w4a8_moe_set_combine_fused_override_for_test(-1);
    exl3_w4a8_moe_set_combine_w12_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w10_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_prep_w14_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
    exl3_w4a8_set_dense_8w_override_for_test(-1);
    exl3_w4a8_set_prefill_w8_override_for_test(-1);
    exl3_w4a8_set_prefill_w11_override_for_test(-1);
    exl3_w4a8_set_dense_gemm_w13_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(-1);
    exl3_w4a8_set_swizzle_w15_override_for_test(-1);
}

struct P16w15HookGuard {
    ~P16w15HookGuard() { p16w15_reset_hooks(); }
};

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p16w15_dl_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p16w15_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p16w15_nonfinite(const std::vector<uint32_t>& v, bool f32) {
    size_t n = 0u;
    for (uint32_t w : v) {
        const bool nf = f32 ? ((w & 0x7F800000u) == 0x7F800000u) : ((w & 0x7F80u) == 0x7F80u);
        n += nf ? 1u : 0u;
    }
    return n;
}

inline bool p16w15_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

// Launch counters observed by this file (index = position in `kP16w15Cnt`).
constexpr Exl3W4A8P15Kernel kP16w15Cnt[] = {Exl3W4A8P15Kernel::kDedupW13W15, Exl3W4A8P15Kernel::kDedupW2W15,
                                            Exl3W4A8P15Kernel::kDedupW10,    Exl3W4A8P15Kernel::kDedupW2W11,
                                            Exl3W4A8P15Kernel::kDedupW2W12,  Exl3W4A8P15Kernel::kDedupW13W12,
                                            Exl3W4A8P15Kernel::kDenseSwizzleW15};
constexpr size_t kP16w15NCnt = sizeof(kP16w15Cnt) / sizeof(kP16w15Cnt[0]);
enum : size_t { kP16w15C13 = 0u, kP16w15C2 = 1u, kP16w15C10 = 2u, kP16w15C11 = 3u, kP16w15C12 = 4u, kP16w15C13w12 = 5u, kP16w15CSw = 6u };
using P16w15Cnt = std::array<uint64_t, kP16w15NCnt>;

inline P16w15Cnt p16w15_snap() {
    P16w15Cnt c{};
    for (size_t i = 0u; i < kP16w15NCnt; ++i) c[i] = exl3_w4a8_p15_launch_count_for_test(kP16w15Cnt[i]);
    return c;
}

inline P16w15Cnt p16w15_since(const P16w15Cnt& a) {
    P16w15Cnt c = p16w15_snap();
    for (size_t i = 0u; i < kP16w15NCnt; ++i) c[i] -= a[i];
    return c;
}

// Dedup-MoE route knobs of one forward (`-1` = leave the hook at env / default).
struct P16w15Route {
    int w13 = 0, w2 = 0, cnt1 = 1, i64 = 1, opt2 = 0, w10 = 1, w11 = 0, w12 = 0;
};

[[maybe_unused]] void p16w15_w4a8_test() {
    std::printf("[p16-w15] EXL3 W4A8: dedup_w13_w15 / dedup_w2_w15 / dense_gemm L2 swizzle (0-bit-diff)...\n");
    Rng         r(16015);
    void* const st = gpu.st->native_handle();

    const P16w15HookGuard hook_guard{};
    p16w15_reset_hooks();

    auto poison = [&](const DeviceBuffer& ws, uint64_t bytes) { CHECK_OK(gpu.st->memset_async(ws.view(), 0x5A, bytes)); };
    const bool t4_env_unset = p16w15_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");

    // Magnitudes of the random MoE problem below (defaults = the `test_p15_w1.inc` ones). The "LARGE" setting reproduces `test_p14_w1.inc`'s
    // `run_moe_i64(.., large = true)`: x scale 16, routing weights x 8, down `svh` 0.8 .. 1.5 -> `w2` terms above the `int32` guard (16384).
    struct P16w15Scale {
        double x = 0.85, wt = 1.0, dlo = 0.05, dhi = 0.18;
    } sc_moe;

    // One random MoE problem (`cbg` gate / up codebook, `cbd` down codebook), handed to `body(gv, uv, dv, x, ids, wts, ws_bytes, hx, hids, hwts)`.
    // `pattern`: 0 = spread over the experts, 1 = every token the same `topk` experts (full 4-pair tiles, several tiles per expert),
    // 2 = rotating `topk`-expert window. `drop`: ids `p % 11 == 10` are -1 and token 5 has ALL its pairs dropped.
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
                if (pattern == 1u)      ids[p] = static_cast<int32_t>(k % E);
                else if (pattern == 2u) ids[p] = static_cast<int32_t>((m + k) % topk);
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

    // Pins the PREQ = 0 SIMT dedup route (W10 family, 4-pair tiles for M = 5..8 via `DEDUP_TILE4`) + the route knobs of `rt`.
    auto set_dedup_route = [&](const P16w15Route& rt) {
        p16w15_reset_hooks();
        exl3_w4a8_set_preq_override_for_test(0);
        exl3_w4a8_moe_set_dedup_override_for_test(16);
        exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
        exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
        exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
        exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
        exl3_w4a8_moe_set_dedup_opt2_override_for_test(rt.opt2);
        exl3_w4a8_set_dedup_tile4_override_for_test(1);
        exl3_w4a8_moe_set_dedup_cnt1_override_for_test(rt.cnt1);
        exl3_w4a8_moe_set_i64_override_for_test(rt.i64);
        exl3_w4a8_moe_set_dedup_w10_override_for_test(rt.w10);
        exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(rt.w11);
        exl3_w4a8_moe_set_dedup_w12_override_for_test(rt.w12);
        exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(rt.w13);
        exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(rt.w2);
    };

    // ------------------------------------------------------------------------------------------------------------
    // (W15-1) DEDUP_W13_W15 / DEDUP_W2_W15 1 vs 0 on the PREQ = 0 SIMT dedup MoE.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cbg, cbd;
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 5u, 6u},
                    {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 5u, 4u},
                    {kExl3CodebookMul24, kExl3CodebookMul1, 4u, 4u, 5u}};
        const struct {
            uint32_t K, I, N, E, topk;
        } shapes[] = {{2048u, 512u, 2048u, 16u, 8u},  // both W15 kernels
                      {1024u, 512u, 1024u, 8u, 4u},   // both W15 kernels, K = 1024
                      {2048u, 256u, 1024u, 8u, 8u},   // w13: I != 512 -> W10; w2: W15 (num_kg = 2)
                      {1024u, 128u, 384u, 8u, 4u}};   // w13: W10; w2: N % 256 != 0 -> legacy `dedup_w2` (num_kg = 1)
        const uint32_t     Ms[]  = {2u, 3u, 4u, 5u, 8u, 9u, 16u};
        constexpr uint32_t M_max = 16u;
        sc_moe                   = P16w15Scale{};
        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const bool w13_geom = sh.I == 512u && sh.K <= 2048u;
                const bool w2_geom  = (sh.I % 128u) == 0u && sh.I >= 128u && sh.I <= 512u && (sh.N % 256u) == 0u;
                for (uint32_t pattern = 0u; pattern < 3u; ++pattern) {
                    const bool drop = (pattern == 0u);
                    size_t     d_y = 0u, d_ws = 0u, d_rows = 0u, d_graph = 0u, nonfin = 0u, cnt_bad = 0u, n13 = 0u, n2 = 0u;
                    with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, drop, pattern,
                             [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                 const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts, uint64_t ws_bytes,
                                 const std::vector<uint16_t>& hx, const std::vector<int32_t>& hids, const std::vector<float>& hwts) {
                        DeviceBuffer wsb = dalloc(ws_bytes);
                        DeviceBuffer yb  = dalloc(uint64_t(M_max) * sh.N * 4u);
                        auto fwd = [&](uint32_t M, const P16w15Route& rt, std::vector<uint32_t>& y, std::vector<uint32_t>& wsv) {
                            set_dedup_route(rt);
                            poison(wsb, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * sh.N * 4u));
                            const P16w15Cnt c0 = p16w15_snap();
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         yb.dev_ptr(), wsb.dev_ptr(), M, sh.topk, true, 4u);
                            const P16w15Cnt dc = p16w15_since(c0);
                            y = p16w15_dl_bits(yb, static_cast<size_t>(M) * sh.N, true);
                            sync();
                            wsv = dl<uint32_t>(wsb.view(), static_cast<size_t>(ws_bytes / 4u));
                            return dc;
                        };
                        auto cmp = [&](const char* what, uint32_t M, const P16w15Route& rt, const std::vector<uint32_t>& yr,
                                       const std::vector<uint32_t>& wr, const std::vector<uint32_t>& yt,
                                       const std::vector<uint32_t>& wt) {
                            const size_t dy = p16w15_diff(yt, yr), dw = p16w15_diff(wt, wr);
                            if (dy != 0u || dw != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p16w15 %s cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u N=%u pat=%u M=%u w13=%d w2=%d "
                                             "cnt1=%d i64=%d opt2=%d y_diff=%zu ws_diff=%zu\n",
                                             what, cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.N, pattern, M, rt.w13, rt.w2,
                                             rt.cnt1, rt.i64, rt.opt2, dy, dw);
                            }
                            d_y += dy;
                            d_ws += dw;
                            nonfin += p16w15_nonfinite(yt, true);
                        };
                        for (uint32_t M : Ms) {
                            if (M * sh.topk > 128u) continue;
                            const bool count_ok = t4_env_unset; // an explicit TILE4_MAX_M may move M = 2..4 / 9..16 to 8-pair tiles
                            // (cnt1, i64) variants: always (1, 1); M = 2 / 8 / 16 additionally (0, 1) and (1, 0).
                            const int vs[3][2] = {{1, 1}, {0, 1}, {1, 0}};
                            const uint32_t nv  = (M == 2u || M == 8u || M == 16u) ? 3u : 1u;
                            for (uint32_t v = 0u; v < nv; ++v) {
                                P16w15Route ref_rt;
                                ref_rt.cnt1 = vs[v][0];
                                ref_rt.i64  = vs[v][1];
                                P16w15Route on_rt = ref_rt;
                                on_rt.w13 = 1;
                                on_rt.w2  = 1;
                                std::vector<uint32_t> yr, wr, yt, wt;
                                fwd(M, ref_rt, yr, wr);
                                const P16w15Cnt dc = fwd(M, on_rt, yt, wt);
                                cmp("w13+w2", M, on_rt, yr, wr, yt, wt);
                                if (count_ok) {
                                    if (dc[kP16w15C13] != (w13_geom ? 1u : 0u)) ++cnt_bad;
                                    if (dc[kP16w15C2] != (w2_geom ? 1u : 0u)) ++cnt_bad;
                                    if (dc[kP16w15C10] != 1u) ++cnt_bad; // the W10 route ran (W15 w13 also counts it)
                                }
                                n13 += static_cast<size_t>(dc[kP16w15C13]);
                                n2 += static_cast<size_t>(dc[kP16w15C2]);
                                if (v == 0u && M == 8u) {
                                    // each knob alone (vs the same reference): w13_w15 + legacy w2, W10 w13 + w2_w15
                                    for (int which = 0; which < 2; ++which) {
                                        P16w15Route one = ref_rt;
                                        (which == 0 ? one.w13 : one.w2) = 1;
                                        std::vector<uint32_t> y1, w1;
                                        const P16w15Cnt d1 = fwd(M, one, y1, w1);
                                        cmp(which == 0 ? "w13 only" : "w2 only", M, one, yr, wr, y1, w1);
                                        if (count_ok) {
                                            if (d1[kP16w15C13] != ((which == 0 && w13_geom) ? 1u : 0u)) ++cnt_bad;
                                            if (d1[kP16w15C2] != ((which == 1 && w2_geom) ? 1u : 0u)) ++cnt_bad;
                                        }
                                    }
                                }
                                if (v == 0u && (M == 2u || M == 8u)) {
                                    // DEDUP_OPT2 = 1: the w13 runs the OPT2 `dedup_w13` (no W10 / W15 w13); `dedup_w2<.., kOpt2>` vs w2_w15.
                                    P16w15Route o_ref = ref_rt;
                                    o_ref.opt2        = 1;
                                    P16w15Route o_on  = o_ref;
                                    o_on.w13          = 1;
                                    o_on.w2           = 1;
                                    std::vector<uint32_t> yo, wo, yo2, wo2;
                                    fwd(M, o_ref, yo, wo);
                                    const P16w15Cnt d2 = fwd(M, o_on, yo2, wo2);
                                    cmp("opt2", M, o_on, yo, wo, yo2, wo2);
                                    d_y += p16w15_diff(yo2, yr); // OPT2 is 0-bit-diff vs OPT2 = 0 (`y` only: tiles may differ)
                                    if (count_ok) {
                                        if (d2[kP16w15C13] != 0u || d2[kP16w15C10] != 0u) ++cnt_bad;
                                        if (d2[kP16w15C2] != (w2_geom ? 1u : 0u)) ++cnt_bad;
                                    }
                                }
                            }
                        }
                        // PREQ = 1 SIMT route (`dedup_w13_preq` + w2; `DEDUP_WMMA_MIN_M = 17`): w2_w15 vs the legacy `dedup_w2`.
                        for (uint32_t M : {2u, 3u}) {
                            for (int i64 : {1, 0}) {
                                std::vector<uint32_t> yq[2];
                                uint64_t              dq = 0u;
                                for (int w2 = 0; w2 < 2; ++w2) {
                                    P16w15Route rq;
                                    rq.w2  = w2;
                                    rq.i64 = i64;
                                    set_dedup_route(rq);
                                    exl3_w4a8_set_preq_override_for_test(1);
                                    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(17);
                                    poison(wsb, ws_bytes);
                                    CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * sh.N * 4u));
                                    const P16w15Cnt c0 = p16w15_snap();
                                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                                 yb.dev_ptr(), wsb.dev_ptr(), M, sh.topk, true, 4u);
                                    const P16w15Cnt dc = p16w15_since(c0);
                                    if (w2 == 1) dq = dc[kP16w15C2];
                                    yq[w2] = p16w15_dl_bits(yb, static_cast<size_t>(M) * sh.N, true);
                                }
                                const size_t dyq = p16w15_diff(yq[1], yq[0]);
                                if (dyq != 0u) {
                                    std::fprintf(stderr, "  FAIL p16w15 preq w2 cbg=%u K=%u I=%u N=%u pat=%u M=%u i64=%d y_diff=%zu\n",
                                                 cf.cbg, sh.K, sh.I, sh.N, pattern, M, i64, dyq);
                                }
                                d_y += dyq;
                                nonfin += p16w15_nonfinite(yq[1], true);
                                if (t4_env_unset && dq != (w2_geom ? 1u : 0u)) ++cnt_bad;
                            }
                        }
                        // rows_exact: the W15 batch (M = 8, `int64`) == sequential `M = 1` launches of each row.
                        if (pattern == 0u && sh.K == 2048u) {
                            P16w15Route on_rt;
                            on_rt.w13 = 1;
                            on_rt.w2  = 1;
                            std::vector<uint32_t> yb8, wb8;
                            fwd(8u, on_rt, yb8, wb8);
                            for (uint32_t m : {0u, 3u, 6u, 7u}) { // (row 5 = every pair dropped: covered by the bitwise W15 vs W10 compare)
                                p16w15_reset_hooks();
                                exl3_w4a8_moe_set_i64_override_for_test(1);
                                DeviceBuffer d_x1 = dup(std::vector<uint16_t>(hx.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m) * sh.K),
                                                                              hx.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m + 1u) * sh.K)));
                                DeviceBuffer d_i1 = dup(std::vector<int32_t>(hids.begin() + static_cast<ptrdiff_t>(m * sh.topk),
                                                                             hids.begin() + static_cast<ptrdiff_t>((m + 1u) * sh.topk)));
                                DeviceBuffer d_w1 = dup(std::vector<float>(hwts.begin() + static_cast<ptrdiff_t>(m * sh.topk),
                                                                           hwts.begin() + static_cast<ptrdiff_t>((m + 1u) * sh.topk)));
                                DeviceBuffer d_y1 = dalloc(uint64_t(sh.N) * 4u);
                                poison(wsb, ws_bytes);
                                launch_exl3_w4a8_moe_forward(st, d_x1.dev_ptr(), d_i1.dev_ptr(), d_w1.dev_ptr(), gv, uv, dv, d_y1.dev_ptr(),
                                                             wsb.dev_ptr(), 1u, sh.topk, true, 4u);
                                const auto y1 = p16w15_dl_bits(d_y1, sh.N, true);
                                const std::vector<uint32_t> row(yb8.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m) * sh.N),
                                                                yb8.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m + 1u) * sh.N));
                                d_rows += p16w15_diff(row, y1);
                            }
                        }
                        // HipGraph: capture the W15 forward (M = 8) once, replay twice with fresh x == eager W10 + `dedup_w2`.
                        if (pattern == 0u && sh.I == 512u) {
                            P16w15Route on_rt;
                            on_rt.w13 = 1;
                            on_rt.w2  = 1;
                            set_dedup_route(on_rt);
                            std::unique_ptr<HipGraphExec> exec;
                            poison(wsb, ws_bytes);
                            CHECK_OK(gpu.st->begin_capture());
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, yb.dev_ptr(),
                                                         wsb.dev_ptr(), 8u, sh.topk, true, 4u);
                            CHECK_OK(gpu.st->end_capture(&exec));
                            CHECK(exec != nullptr && exec->valid());
                            if (exec != nullptr && exec->valid()) {
                                for (int rep = 0; rep < 2; ++rep) {
                                    const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * sh.K, 0.85);
                                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                                    CHECK_OK(gpu.st->launch_graph(*exec));
                                    const auto            yg = p16w15_dl_bits(yb, static_cast<size_t>(8u) * sh.N, true);
                                    std::vector<uint32_t> ye, we;
                                    fwd(8u, P16w15Route{}, ye, we); // eager W10 + legacy `dedup_w2` on the same x
                                    d_graph += p16w15_diff(yg, ye);
                                }
                            }
                        }
                    });
                    p16w15_reset_hooks();
                    CHECK(d_y == 0u);
                    CHECK(d_ws == 0u);
                    CHECK(d_rows == 0u);
                    CHECK(d_graph == 0u);
                    CHECK(nonfin == 0u);
                    CHECK(cnt_bad == 0u);
                    if (w13_geom) CHECK(n13 > 0u);
                    if (w2_geom) CHECK(n2 > 0u);
                    std::printf("  ok   p16w15 dedup cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u N=%u pat=%u y_diff=%zu ws_diff=%zu rows_exact_diff=%zu "
                                "graph_diff=%zu nonfinite=%zu w13_w15=%zu w2_w15=%zu count_mismatch=%zu\n",
                                cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.N, pattern, d_y, d_ws, d_rows, d_graph, nonfin,
                                n13, n2, cnt_bad);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (W15-2) precedence, test modes, default route, LARGE-magnitude `int32` overflow replay.
    // ------------------------------------------------------------------------------------------------------------
    {
        constexpr uint32_t K = 2048u, I = 512u, N = 2048u, E = 16u, topk = 8u, M_max = 16u;
        const struct {
            uint8_t  cbg, cbd;
            uint32_t kbg, kbu, kbd;
            bool     large;
        } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u, false},
                    {kExl3CodebookMul1, kExl3CodebookMul1, 4u, 4u, 4u, true},
                    {kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u, true}};
        const bool env_default = p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W13_W15") &&
                                 p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W2_W15") && t4_env_unset;
        for (const auto& cf : cfgs) {
            sc_moe        = cf.large ? P16w15Scale{16.0, 8.0, 0.8, 1.5} : P16w15Scale{};
            size_t d_y = 0u, d_ws = 0u, nonfin = 0u, cnt_bad = 0u, ovf_rows = 0u;
            with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M_max, true, 0u,
                     [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv, const DeviceBuffer& d_x,
                         const DeviceBuffer& d_ids, const DeviceBuffer& d_wts, uint64_t ws_bytes, const std::vector<uint16_t>&,
                         const std::vector<int32_t>&, const std::vector<float>&) {
                DeviceBuffer wsb = dalloc(ws_bytes);
                DeviceBuffer yb  = dalloc(uint64_t(M_max) * N * 4u);
                // `rt == nullptr`: default route (every W10 / W11 / W12 / OPT2 / W15 hook at -1; only the dedup route itself pinned).
                auto fwd = [&](uint32_t M, const P16w15Route* rt, int i64, std::vector<uint32_t>& y, std::vector<uint32_t>& wsv) {
                    if (rt != nullptr) {
                        P16w15Route rr = *rt;
                        rr.i64         = i64;
                        set_dedup_route(rr);
                    } else {
                        p16w15_reset_hooks();
                        exl3_w4a8_set_preq_override_for_test(0);
                        exl3_w4a8_moe_set_dedup_override_for_test(16);
                        exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
                        exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                        exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                        exl3_w4a8_moe_set_i64_override_for_test(i64);
                    }
                    poison(wsb, ws_bytes);
                    CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    const P16w15Cnt c0 = p16w15_snap();
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, yb.dev_ptr(),
                                                 wsb.dev_ptr(), M, topk, true, 4u);
                    const P16w15Cnt dc = p16w15_since(c0);
                    y = p16w15_dl_bits(yb, static_cast<size_t>(M) * N, true);
                    sync();
                    wsv = dl<uint32_t>(wsb.view(), static_cast<size_t>(ws_bytes / 4u));
                    return dc;
                };
                for (uint32_t M : {4u, 8u, 16u}) {
                    for (int i64 : {1, 0}) {
                        const P16w15Route     ref_rt{}; // W10 + legacy `dedup_w2`
                        std::vector<uint32_t> yr, wr;
                        fwd(M, &ref_rt, i64, yr, wr);
                        if (i64 == 0) {
                            // an output beyond the 16384 guard means some `w2` term exceeded it -> `ovf_flag` + `kOvfReplay` ran
                            bool any = false;
                            for (uint32_t w : yr) any = any || (std::fabs(__builtin_bit_cast(float, w)) > 16384.0f);
                            ovf_rows += any ? 1u : 0u;
                        }
                        struct Case {
                            const char* name;
                            P16w15Route rt;
                            int         e13, e2, e10, e11, e12, e13w12; // expected counter deltas (-1 = not checked)
                        };
                        auto mk = [](int w13, int w2, int w10, int w11, int w12) {
                            P16w15Route x;
                            x.w13 = w13;
                            x.w2  = w2;
                            x.w10 = w10;
                            x.w11 = w11;
                            x.w12 = w12;
                            return x;
                        };
                        const Case cases[] = {
                            {"both", mk(1, 1, 1, 0, 0), 1, 1, 1, 0, 0, 0},
                            {"w2 mode 2", mk(1, 2, 1, 0, 0), 1, 1, 1, 0, 0, 0},
                            {"w2 mode 3 (1 col blk)", mk(1, 3, 1, 0, 0), 1, 1, 1, 0, 0, 0},
                            {"explicit W11", mk(1, 1, 1, 1, 0), 1, 0, 1, 1, 0, 0},
                            {"explicit W12", mk(1, 1, 1, 0, 1), 0, 0, 1, 0, 1, 1},
                            {"W10 forced 2", mk(1, 1, 2, 0, 0), 0, 1, 1, 0, 0, 0},
                            {"W10 forced 3", mk(1, 1, 3, 0, 0), 0, 1, 1, 0, 0, 0},
                        };
                        for (const Case& c : cases) {
                            std::vector<uint32_t> yt, wt;
                            const P16w15Cnt       dc = fwd(M, &c.rt, i64, yt, wt);
                            const size_t          dy = p16w15_diff(yt, yr), dw = p16w15_diff(wt, wr);
                            if (dy != 0u || dw != 0u) {
                                std::fprintf(stderr, "  FAIL p16w15 route '%s' cbg=%u large=%d M=%u i64=%d y_diff=%zu ws_diff=%zu\n", c.name,
                                             cf.cbg, cf.large ? 1 : 0, M, i64, dy, dw);
                            }
                            d_y += dy;
                            d_ws += dw;
                            nonfin += p16w15_nonfinite(yt, true);
                            if (t4_env_unset) {
                                const int want[6] = {c.e13, c.e2, c.e10, c.e11, c.e12, c.e13w12};
                                for (size_t i = 0u; i < 6u; ++i) {
                                    if (want[i] >= 0 && dc[i] != static_cast<uint64_t>(want[i])) {
                                        std::fprintf(stderr, "  FAIL p16w15 route '%s' M=%u i64=%d counter %zu = %llu (expected %d)\n", c.name, M,
                                                     i64, i, static_cast<unsigned long long>(dc[i]), want[i]);
                                        ++cnt_bad;
                                    }
                                }
                            }
                        }
                        // Default route (env unset): W13_W15 and W2_W15 are opt-in (0), so legacy W10/W2 run.
                        if (env_default) {
                            std::vector<uint32_t> yd, wd;
                            const P16w15Cnt       dc = fwd(M, nullptr, i64, yd, wd);
                            d_y += p16w15_diff(yd, yr);
                            if (p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W10") && p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W12") &&
                                p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_OPT") && p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_OPT2") &&
                                p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W2_W11") && p16w15_env_unset("MAGNETO_EXL3_W4A8_DEDUP_TILE4")) {
                                if (dc[kP16w15C13] != 0u || dc[kP16w15C2] != 0u || dc[kP16w15C10] != 1u) ++cnt_bad;
                            }
                        }
                    }
                }
            });
            p16w15_reset_hooks();
            CHECK(d_y == 0u);
            CHECK(d_ws == 0u);
            CHECK(nonfin == 0u);
            CHECK(cnt_bad == 0u);
            // The LARGE `mul1` problem must really take the `int32` overflow replay (as `test_p14_w1.inc`'s `expect_ovf` case).
            if (cf.large && cf.cbg == kExl3CodebookMul1) CHECK(ovf_rows > 0u);
            std::printf("  ok   p16w15 routes %s cbg=%u y_diff=%zu ws_diff=%zu nonfinite=%zu ovf_calls=%zu count_mismatch=%zu\n",
                        cf.large ? "LARGE" : "norm", cf.cbg, d_y, d_ws, nonfin, ovf_rows, cnt_bad);
        }
        sc_moe = P16w15Scale{};
    }

    // ------------------------------------------------------------------------------------------------------------
    // (W15-3) SWIZZLE_W15 1 vs 0 on the prefill `dense_gemm`.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul1}};
        const struct {
            uint32_t K, N;
        } shapes[] = {{2048u, 2048u}, {1024u, 4096u}, {2048u, 512u}, {1024u, 384u}};
        const uint32_t     Ms[]  = {1u, 4u, 16u, 64u, 511u, 512u, 1000u, 1024u, 4096u};
        constexpr uint32_t M_max = 4096u;
        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const auto   x     = rand_bf16(r, static_cast<size_t>(M_max) * sh.K, 0.7);
                DeviceBuffer d_x   = dup(x);
                DeviceBuffer d_suh = dup(rand_f16_signs(r, sh.K));
                DeviceBuffer d_tr  = dup(rand_trellis(r, sh.K, sh.N, cf.kb));
                DeviceBuffer d_svh = dup(rand_f16_scales(r, sh.N, 0.04, 0.16));
                const Exl3LinearView w{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), sh.K, sh.N, cf.kb, cf.cb};
                const uint64_t       ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, sh.K, sh.N);
                DeviceBuffer         d_ws     = dalloc(ws_bytes);
                DeviceBuffer         d_y      = dalloc(uint64_t(M_max) * sh.N * 4u);
                size_t d_out = 0u, d_rows = 0u, d_graph = 0u, nonfin = 0u, cnt_bad = 0u, n_sw = 0u;

                // route 0 = defaults (8-wave kPp / kW11), 1 = DENSE_8W = 0 (512-thread BM = 128), 2 = DENSE_GEMM_W13 = 1.
                auto run = [&](uint32_t M, int sw, int route, bool f32, std::vector<uint32_t>& out) {
                    p16w15_reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(1);
                    exl3_w4a8_set_swizzle_w15_override_for_test(sw);
                    if (route == 1) exl3_w4a8_set_dense_8w_override_for_test(0);
                    if (route == 2) exl3_w4a8_set_dense_gemm_w13_override_for_test(1);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M) * sh.N * 4u));
                    const P16w15Cnt c0 = p16w15_snap();
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                    const P16w15Cnt dc = p16w15_since(c0);
                    out                = p16w15_dl_bits(d_y, static_cast<size_t>(M) * sh.N, f32);
                    return dc[kP16w15CSw];
                };
                for (uint32_t M : Ms) {
                    const bool exp_sw = M >= 512u && sh.N >= 512u;
                    for (int route = 0; route < 3; ++route) {
                        if (route != 0 && M < 512u) continue;
                        for (bool f32 : {true, false}) {
                            if (!f32 && route != 0) continue;
                            std::vector<uint32_t> y0, y1;
                            const uint64_t        c_off = run(M, 0, route, f32, y0);
                            const uint64_t        c_on  = run(M, 1, route, f32, y1);
                            const size_t          d     = p16w15_diff(y1, y0);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p16w15 swizzle kb=%u cb=%u K=%u N=%u M=%u route=%d f32=%d diff=%zu\n", cf.kb,
                                             cf.cb, sh.K, sh.N, M, route, f32 ? 1 : 0, d);
                            }
                            d_out += d;
                            nonfin += p16w15_nonfinite(y1, f32);
                            if (c_off != 0u || c_on != (exp_sw ? 1u : 0u)) ++cnt_bad;
                            n_sw += static_cast<size_t>(c_on);
                        }
                    }
                }
                // rows_exact: the swizzled M = 1024 batch rows == sequential M = 1 launches (F32).
                if (sh.N >= 512u) {
                    constexpr uint32_t kM = 1024u;
                    std::vector<uint32_t> yb;
                    run(kM, 1, 0, true, yb);
                    for (uint32_t m : {0u, 129u, 513u, kM - 1u}) {
                        p16w15_reset_hooks();
                        exl3_w4a8_set_atomic_sk_override_for_test(1);
                        DeviceBuffer d_x1 = dup(std::vector<uint16_t>(x.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m) * sh.K),
                                                                      x.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m + 1u) * sh.K)));
                        DeviceBuffer d_y1 = dalloc(uint64_t(sh.N) * 4u);
                        DeviceBuffer d_w1 = dalloc(exl3_w4a8_dense_ws_bytes(1u, sh.K, sh.N));
                        launch_exl3_w4a8_dense(st, d_x1.dev_ptr(), w, d_y1.dev_ptr(), d_w1.dev_ptr(), 1u, true, 4u, false);
                        const auto                  y1 = p16w15_dl_bits(d_y1, sh.N, true);
                        const std::vector<uint32_t> row(yb.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m) * sh.N),
                                                        yb.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(m + 1u) * sh.N));
                        d_rows += p16w15_diff(row, y1);
                    }
                }
                // HipGraph: capture the swizzled M = 1024 dense launch once, replay twice with fresh x == eager unswizzled.
                if (sh.K == 2048u && sh.N == 2048u) {
                    constexpr uint32_t kM = 1024u;
                    p16w15_reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(1);
                    exl3_w4a8_set_swizzle_w15_override_for_test(1);
                    std::unique_ptr<HipGraphExec> exec;
                    CHECK_OK(gpu.st->begin_capture());
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w, d_y.dev_ptr(), d_ws.dev_ptr(), kM, true, 4u, false);
                    CHECK_OK(gpu.st->end_capture(&exec));
                    CHECK(exec != nullptr && exec->valid());
                    if (exec != nullptr && exec->valid()) {
                        for (int rep = 0; rep < 2; ++rep) {
                            const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * sh.K, 0.7);
                            upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kM) * sh.N * 4u));
                            CHECK_OK(gpu.st->launch_graph(*exec));
                            const auto            yg = p16w15_dl_bits(d_y, static_cast<size_t>(kM) * sh.N, true);
                            std::vector<uint32_t> ye;
                            run(kM, 0, 0, true, ye);
                            d_graph += p16w15_diff(yg, ye);
                        }
                    }
                }
                p16w15_reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_rows == 0u);
                CHECK(d_graph == 0u);
                CHECK(nonfin == 0u);
                CHECK(cnt_bad == 0u);
                if (sh.N >= 512u) CHECK(n_sw > 0u);
                std::printf("  ok   p16w15 dense_gemm swizzle kb=%u cb=%u K=%u N=%u diff=%zu rows_exact_diff=%zu graph_diff=%zu nonfinite=%zu "
                            "swizzled_launches=%zu count_mismatch=%zu\n",
                            cf.kb, cf.cb, sh.K, sh.N, d_out, d_rows, d_graph, nonfin, n_sw, cnt_bad);
            }
        }
    }

    p16w15_reset_hooks();
    std::printf("[p16-w15] done\n");
}
