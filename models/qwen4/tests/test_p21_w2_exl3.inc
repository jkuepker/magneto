// models/qwen4/tests/test_p21_w2_exl3.inc — Phase 21 [P21-W2] EXL3 W4A8 decode launch fusion + prefill occupancy / traffic (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here). Every symbol is prefixed `p21w2_` (no outer-namespace name such
// as `gpu`, `sync`, `dl`, `dup`, `dalloc`, `g_checks` is redeclared or shadowed). Entry points (both `[[maybe_unused]]`, either may be
// called):
//
//   void test_p21_w2_exl3_gpu();
//   void p21w2_exl3_test();        // alias (P20 naming style)
//
// Wiring (in `test_qwen4_exl3_gpu.cpp`, NOT done by this file):
//   1. `#include "test_p21_w2_exl3.inc"` right after `#include "test_p20_w2_exl3.inc"` (inside the anonymous namespace).
//   2. Pin the four P21 hooks to 0 at the top of `main()`, next to the P16-W16 / P18 / P19 / P20 pins (every pre-P21 test asserts pre-P21
//      launch sequences / counters, e.g. P19's `kHadqReg` on the single-target dense chain and P20's `kDenseI8GemmP19`-only GEMM route):
//          exl3_w4a8_set_multi_mixed_p21_override_for_test(0);
//          exl3_w4a8_set_dense_occ_p21_override_for_test(0);
//          exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(0);
//          exl3_hs_set_occ_p21_override_for_test(0);
//   3. After `p20w2_exl3_test();` reset the same four hooks to -1, then call `test_p21_w2_exl3_gpu();`.
//
//   (P21-1) `MAGNETO_EXL3_W4A8_MULTI_MIXED_P21`: `launch_exl3_w4a8_dense_multi` with MIXED `k_bits` ({4,6,6,4} = Qwen4 GQA Q/K/V/idx_qk,
//           {4,5,6,8}, 2 / 3 / 4 targets), distinct AND shared `suh`, mixed F32 / BF16 outputs, K = 2048 / 1024 / 4096, every M = 1..16
//           interleaved on ONE persistent workspace per side: 1 vs 0 BITWISE (0 = the sequential per-target `launch_exl3_w4a8_dense`
//           chains), `done[]` all-zero after every call, counters (`kMultiMixedP21` / `kMultiFused` / multi launches +1 on, +0 off;
//           M = 1 and `force_simt` never fused). `count` = 5 / 6 (groups of <= 4). Single-target `o_proj` (`k_bits` 6, also 4 / 5 / 8,
//           K = 4096 / N = 2048, K = 2048 / N = 4096, N = 384 tail column blocks) M = 1..16, heuristic AND forced SK = 1, BM16_W13 0 / 1:
//           bitwise vs the `had_quant_nosum_reg` + `dense_bm16` chain, `kDenseFusedP21` +1 / `kHadqReg` +0 (on) vs +0 / +1 (off).
//           Poisoned workspaces (0x5A whole, 0xFF `done[]`), 16-run determinism, HipGraph capture (multi + single) replayed with mutated
//           `x` == eager 0. (There is no bias operand in `Exl3LinearView`: "bias / no-bias" does not apply to this ABI.)
//   (P21-2) `MAGNETO_EXL3_HS_OCC_P21`: `launch_exl3_hs_pipeline` (4-bit WMMA bound screen) on V = 4096 / 65,664 (tail tiles), K = 2048 /
//           1024 / 384 / 128, `k_bits` 4 / 6, `mul1` + `mul24`, M = 4..16 (JM = 4 for M <= 4 with WMMA_TUNED, JM = 8 otherwise, plus
//           WMMA_TUNED = 0 -> JM = 8 at M = 4): ids, value bits AND the whole `u_buf` 1 vs 0 (V2) BITWISE; M = 1..3 never take the WMMA
//           screen (counter +0); counter +1 per pipeline call on; explicit W10 pin keeps W10; 8-run determinism; HipGraph replay == eager.
//   (P21-3) `MAGNETO_EXL3_W4A8_DENSE_OCC_P21`: `launch_exl3_w4a8_preq` + `launch_exl3_w4a8_dense_preq` (reconstruct-once in the Split-K
//           region, recon min M hooked to 64, `DENSE_PF_P19` = 1, P20 = 0) 1 vs 0 BITWISE, F32 + BF16, M = 64 / 65 / 100 / 128 / 129 / 256 /
//           512 / 513 (tail rows) and M = 17 / 33 (route not taken: counters +0, outputs equal), `k_bits` 4 / 5 / 6 / 8, single and
//           2-chunk shapes, N = 384 / 640 (non-power-of-two column blocks), K = 128 (2 K chunks); `launch_exl3_w4a8_dense_recon` with a
//           2-chunk scratch; P20 pin keeps P20 (`kDenseOccP21` +0); M = 8192 / K = N = 2048 (stall-padded, swizzled grid); determinism;
//           HipGraph. Counters `kDenseOccP21` +chunks (on) / +0 (off), `kDenseI8GemmP19` +chunks both.
//   (P21-4) `MAGNETO_EXL3_W4A8_ROTQ_TOK_P21`: grouped MoE (K = N = 2048, dedup off, `wmma_min_m` = 1 so every T reaches the grouped route)
//           T = 1 / 17 / 64 / 257 / 1024 / 4096, `top_k` = 1 / 2 / 4 / 8, routings: uniform random, skewed (hot experts), duplicate experts
//           inside one token's top-k, unselected experts, dropped ids (-1 / E): `y` 1 vs 0 BITWISE (F32 + BF16) under the default MoE route
//           mix (int64 M <= 64 / non-atomic `ypair` M > 64) AND `MOE_I64 = 1`; `mul1` gate (route not taken) and an explicit `ROTQ_W12` pin
//           (step aside) keep their kernels; determinism; HipGraph (mutated x / ids / wts -> new inverse map per replay) == eager 0.
//           Counters `kRotQTokP21` +1 / `kRotQOpt` +1 (on) vs +0 / +1 (off).
// Counter assertions only run when none of the route-picking env knobs listed in `p21w2_env_clean` is set. Every hook touched here is reset
// to -1 at the end (also on a failing CHECK: RAII guard).

inline void p21w2_reset_hooks() {
    // P21
    exl3_w4a8_set_multi_mixed_p21_override_for_test(-1);
    exl3_w4a8_set_dense_occ_p21_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(-1);
    exl3_hs_set_occ_p21_override_for_test(-1);
    // dense / multi route
    exl3_w4a8_set_multi_override_for_test(-1);
    exl3_w4a8_set_multi_fused_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_set_bm16_pf_override_for_test(-1);
    exl3_w4a8_set_bm16_fused_override_for_test(-1);
    exl3_w4a8_set_bm16_nosk_n_override_for_test(-1);
    exl3_w4a8_set_sk_override_for_test(-1);
    exl3_w4a8_set_bm16_w13_override_for_test(-1);
    exl3_w4a8_set_hadq_reg_override_for_test(-1);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    // dense reconstruct-once route
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(-1);
    exl3_w4a8_set_dense_pf_p19_override_for_test(-1);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(-1);
    // grouped MoE route
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_opt_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_w10_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_w12_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_cache_override_for_test(-1);
    // HeadScreen
    exl3_hs_set_wmma_v2_override_for_test(-1);
    exl3_hs_set_opt_override_for_test(-1);
    exl3_hs_set_screen_w10_override_for_test(-1);
    exl3_hs_set_wmma_tuned_override_for_test(-1);
    exl3_hs_set_mode_override_for_test(-1, -1);
}

struct P21w2HookGuard {
    P21w2HookGuard()                                 = default;
    P21w2HookGuard(const P21w2HookGuard&)            = delete;
    P21w2HookGuard& operator=(const P21w2HookGuard&) = delete;
    ~P21w2HookGuard() { p21w2_reset_hooks(); }
};

inline bool p21w2_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

// Routes depend only on the hooks pinned below, unless one of these (no hook, or read by a route predicate) is set in the environment.
inline bool p21w2_env_clean() {
    const char* const names[] = {
        "MAGNETO_EXL3_W4A8_MULTI_MIXED_P21", "MAGNETO_EXL3_W4A8_DENSE_OCC_P21",   "MAGNETO_EXL3_W4A8_ROTQ_TOK_P21",
        "MAGNETO_EXL3_HS_OCC_P21",           "MAGNETO_EXL3_W4A8_SK",              "MAGNETO_EXL3_W4A8_BM16_NOSK_N",
        "MAGNETO_EXL3_M1_SK2_8K",            "MAGNETO_EXL3_W4A8_SWIZZLE_W15",     "MAGNETO_EXL3_W4A8_RECON_I8_MIN_M",
        "MAGNETO_EXL3_HS_WMMA_DIRECT",       "MAGNETO_EXL3_HS_WMMA_MIN_M",        "MAGNETO_EXL3_HS_2BIT_MULTI",
        "MAGNETO_EXL3_HS_TOP16_2BIT",        "MAGNETO_EXL3_MOE_BM128_MIN_M",      "MAGNETO_EXL3_W4A8_MOE_BM64_W14",
        "MAGNETO_EXL3_W4A8_MOE_PF_MULTI_M_P20", "MAGNETO_EXL3_W4A8_MOE_NOATOMIC", "MAGNETO_EXL3_W4A8_MOE_8W",
        "MAGNETO_EXL3_W4A8_MOE_BK32",
    };
    for (const char* n : names) {
        if (!p21w2_env_unset(n)) return false;
    }
    return true;
}

inline uint64_t p21w2_count(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p21w2_bits(const DeviceBuffer& yb, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(yb.view(), n);
    const auto            h = dl<uint16_t>(yb.view(), n);
    std::vector<uint32_t> o(h.begin(), h.end());
    return o;
}

inline size_t p21w2_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// Non-zero words among `done[lo .. hi)` of a workspace (the 1 KiB `done[256]` header).
inline size_t p21w2_done_nonzero(const DeviceBuffer& ws, uint32_t lo, uint32_t hi) {
    sync();
    const auto d = dl<uint32_t>(ws.view(0, 1024u), 256u);
    size_t     n = 0u;
    for (uint32_t i = lo; i < hi && i < 256u; ++i) n += (d[i] != 0u) ? 1u : 0u;
    return n;
}

inline void p21w2_upload_x(const DeviceBuffer& dst, const std::vector<uint16_t>& v) {
    upload_bytes(dst.view(0, v.size() * 2u), v.data(), v.size() * 2u);
}

// Activations with the quantizer edge cases: row 3 all zero (amax 0 -> scale 0), row 6 one +Inf (amax inf -> scale 0), row 10 x 64.
inline std::vector<uint16_t> p21w2_edge_x(Rng& rng, uint32_t rows, uint32_t K, double scale) {
    auto xv = rand_bf16(rng, static_cast<size_t>(rows) * K, scale);
    if (rows > 3u) {
        std::fill(xv.begin() + static_cast<ptrdiff_t>(3u * K), xv.begin() + static_cast<ptrdiff_t>(4u * K), static_cast<uint16_t>(0u));
    }
    if (rows > 6u) xv[static_cast<size_t>(6u) * K + 17u] = 0x7F80u;
    if (rows > 10u) {
        for (uint32_t k = 0u; k < K; ++k) {
            const size_t i = static_cast<size_t>(10u) * K + k;
            xv[i]          = f2b(b2f(xv[i]) * 64.0f);
        }
    }
    return xv;
}

// ------------------------------------------------------------------------------------------------------------
// (P21-1) MULTI_MIXED_P21: mixed-`k_bits` multi + single-target fused dense
// ------------------------------------------------------------------------------------------------------------
struct P21w2Proj {
    DeviceBuffer   d_tr, d_suh, d_svh, d_y;
    Exl3LinearView w{};
    bool           f32 = false;
};

// `shared_suh != nullptr`: the projection reuses that `suh` buffer (bit-identical `suh` across targets).
inline void p21w2_make_proj(Rng& rng, P21w2Proj& p, uint32_t K, uint32_t N, uint32_t kb, bool f32, uint32_t rows,
                            const DeviceBuffer* shared_suh) {
    p.d_tr = dup(rand_trellis(rng, K, N, kb));
    if (shared_suh == nullptr) p.d_suh = dup(rand_f16_signs(rng, K));
    p.d_svh = dup(rand_f16_scales(rng, N, 0.04, 0.16));
    p.d_y   = dalloc(uint64_t(rows) * N * 4u);
    p.w     = Exl3LinearView{p.d_tr.dev_ptr(), (shared_suh != nullptr) ? shared_suh->dev_ptr() : p.d_suh.dev_ptr(), p.d_svh.dev_ptr(),
                         K, N, kb, kExl3CodebookMul24};
    p.f32   = f32;
}

inline void p21w2_multi(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t    K;
        uint32_t    count;
        uint32_t    kb[6];
        uint32_t    N[6];
        bool        shared_suh;
        const char* name;
    };
    const Cfg cfgs[] = {
        {2048u, 4u, {4u, 6u, 6u, 4u, 0u, 0u}, {1024u, 256u, 256u, 128u, 0u, 0u}, false, "gqa-q4k6v6i4"},
        {2048u, 4u, {4u, 5u, 6u, 8u, 0u, 0u}, {512u, 384u, 256u, 128u, 0u, 0u}, true, "kb4568-shared-suh"},
        {2048u, 3u, {6u, 4u, 6u, 0u, 0u, 0u}, {256u, 640u, 256u, 0u, 0u, 0u}, false, "3t-kb646"},
        {1024u, 2u, {8u, 5u, 0u, 0u, 0u, 0u}, {384u, 768u, 0u, 0u, 0u, 0u}, false, "2t-kb85-K1024"},
        {4096u, 3u, {4u, 6u, 5u, 0u, 0u, 0u}, {512u, 256u, 256u, 0u, 0u, 0u}, true, "3t-K4096"},
        {2048u, 5u, {4u, 6u, 6u, 4u, 5u, 0u}, {512u, 256u, 256u, 128u, 384u, 0u}, false, "5t-groups"},
        {2048u, 6u, {4u, 6u, 6u, 4u, 8u, 6u}, {512u, 256u, 256u, 128u, 256u, 128u}, false, "6t-groups"},
    };
    constexpr uint32_t kMmax = 16u;
    const uint32_t     Ms[]  = {5u, 16u, 2u, 9u, 1u, 12u, 3u, 8u, 15u, 4u, 6u, 13u, 7u, 10u, 11u, 14u};
    size_t diff_y = 0u, d_poison = 0u, d_det = 0u, d_graph = 0u, done_bad = 0u, cnt_bad = 0u, n_mixed = 0u;

    auto pin = [&](int p21, int w13) {
        p21w2_reset_hooks();
        exl3_w4a8_set_multi_override_for_test(1);
        exl3_w4a8_set_multi_fused_override_for_test(2);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_bm16_pf_override_for_test(4);
        exl3_w4a8_set_bm16_fused_override_for_test(0);
        exl3_w4a8_set_bm16_nosk_n_override_for_test(0);
        exl3_w4a8_set_hadq_reg_override_for_test(1);
        exl3_w4a8_set_dense_fuse_q_p19_override_for_test(0);
        exl3_w4a8_set_bm16_w13_override_for_test(w13);
        exl3_w4a8_set_multi_mixed_p21_override_for_test(p21);
    };

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, C = cf.count;
        DeviceBuffer   d_ssuh = dup(rand_f16_signs(rng, K));
        P21w2Proj      pj[6];
        uint32_t       max_n = 0u, nb_total = 0u;
        for (uint32_t t = 0u; t < C; ++t) {
            p21w2_make_proj(rng, pj[t], K, cf.N[t], cf.kb[t], (t & 1u) == 0u, kMmax, cf.shared_suh ? &d_ssuh : nullptr);
            max_n = std::max(max_n, cf.N[t]);
            nb_total += cf.N[t] / 128u;
        }
        const auto     xv       = p21w2_edge_x(rng, kMmax, K, 0.8);
        DeviceBuffer   d_x      = dup(xv);
        const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(kMmax, K, max_n);
        DeviceBuffer   ws_on    = dalloc(ws_bytes); // persistent, zeroed once (P21 side)
        DeviceBuffer   ws_off   = dalloc(ws_bytes); // persistent, zeroed once (reference side)
        DeviceBuffer   ws_p     = dalloc(ws_bytes); // poisoned per call
        std::vector<Exl3W4A8MultiTarget> tg(C);
        for (uint32_t t = 0u; t < C; ++t) tg[t] = Exl3W4A8MultiTarget{pj[t].w, pj[t].d_y.dev_ptr(), pj[t].f32};

        struct Out {
            std::vector<std::vector<uint32_t>> y;
            uint64_t                           mixed = 0u, multi = 0u, fused = 0u;
        };
        auto fwd = [&](DeviceBuffer& ws, uint32_t M, bool force_simt) {
            for (uint32_t t = 0u; t < C; ++t) CHECK_OK(gpu.st->memset_async(pj[t].d_y.view(), 0xA5, uint64_t(kMmax) * cf.N[t] * 4u));
            const uint64_t c0 = p21w2_count(Exl3W4A8P15Kernel::kMultiMixedP21);
            const uint64_t c1 = exl3_w4a8_multi_launch_count_for_test();
            const uint64_t c2 = p21w2_count(Exl3W4A8P15Kernel::kMultiFused);
            launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tg.data(), C, ws.dev_ptr(), M, 2u, force_simt);
            Out o;
            for (uint32_t t = 0u; t < C; ++t) o.y.push_back(p21w2_bits(pj[t].d_y, static_cast<size_t>(M) * cf.N[t], pj[t].f32));
            o.mixed = p21w2_count(Exl3W4A8P15Kernel::kMultiMixedP21) - c0;
            o.multi = exl3_w4a8_multi_launch_count_for_test() - c1;
            o.fused = p21w2_count(Exl3W4A8P15Kernel::kMultiFused) - c2;
            return o;
        };
        auto diff_out = [&](const Out& a, const Out& b) {
            size_t d = 0u;
            for (uint32_t t = 0u; t < C; ++t) d += p21w2_diff(a.y[t], b.y[t]);
            return d;
        };
        auto done_used = [&](const DeviceBuffer& ws) { return p21w2_done_nonzero(ws, 0u, nb_total < 256u ? nb_total : 256u); };

        // 1. bitwise 1 vs 0 for every M = 1..16 (interleaved, persistent workspaces), BM16_W13 0 / 1; counters; `done[]` hygiene.
        for (int w13 = 0; w13 < 2; ++w13) {
            for (uint32_t M : Ms) {
                pin(0, w13);
                const Out ref = fwd(ws_off, M, false);
                pin(1, w13);
                const Out    got = fwd(ws_on, M, false);
                const size_t d   = diff_out(got, ref);
                const size_t dn  = done_used(ws_on) + done_used(ws_off);
                if (d != 0u || dn != 0u) {
                    std::fprintf(stderr, "  FAIL p21w2 multi %s M=%u w13=%d diff=%zu done_nonzero=%zu\n", cf.name, M, w13, d, dn);
                }
                diff_y += d;
                done_bad += dn;
                // C <= 4: ONE mixed launch for M = 2..16 (every config has heterogeneous `k_bits`); C > 4: >= 1 mixed group.
                const bool fusable = M >= 2u;
                const bool ok_cnt  = (C <= 4u) ? (got.mixed == (fusable ? 1u : 0u) && got.multi == got.mixed && got.fused == got.mixed)
                                               : (got.mixed == (fusable ? 1u : 0u) || (fusable && got.mixed >= 1u));
                if (env_clean && (ref.mixed != 0u || !ok_cnt)) {
                    std::fprintf(stderr, "  FAIL p21w2 multi counters %s M=%u off=%llu on=%llu multi=%llu fused=%llu\n", cf.name, M,
                                 static_cast<unsigned long long>(ref.mixed), static_cast<unsigned long long>(got.mixed),
                                 static_cast<unsigned long long>(got.multi), static_cast<unsigned long long>(got.fused));
                    ++cnt_bad;
                }
                n_mixed += static_cast<size_t>(got.mixed);
            }
        }

        // `force_simt`: never fused (sequential SIMT), unchanged.
        {
            pin(0, 0);
            const Out ref = fwd(ws_off, 8u, true);
            pin(1, 0);
            const Out got = fwd(ws_on, 8u, true);
            diff_y += diff_out(got, ref);
            if (env_clean && got.mixed != 0u) ++cnt_bad;
        }

        // 2. poisoned workspaces: whole workspace 0x5A, then `done[]` only 0xFF (Split-K counters >= every limit -> sanitized).
        for (int pv = 0; pv < 2; ++pv) {
            for (uint32_t M : {16u, 2u, 7u}) {
                pin(0, 0);
                const Out ref = fwd(ws_off, M, false);
                pin(1, 0);
                if (pv == 0) CHECK_OK(gpu.st->memset_async(ws_p.view(), 0x5A, ws_bytes));
                else         CHECK_OK(gpu.st->memset_async(ws_p.view(0, 1024u), 0xFF, 1024u));
                const Out    got = fwd(ws_p, M, false);
                const size_t d   = diff_out(got, ref);
                if (d != 0u) std::fprintf(stderr, "  FAIL p21w2 multi poison=%d %s M=%u diff=%zu\n", pv, cf.name, M, d);
                d_poison += d;
            }
        }

        // 3. determinism: 16 consecutive P21 runs on the persistent workspace == the reference.
        for (uint32_t M : {16u, 4u}) {
            pin(0, 0);
            const Out ref = fwd(ws_off, M, false);
            pin(1, 0);
            for (int rep = 0; rep < 16; ++rep) d_det += diff_out(fwd(ws_on, M, false), ref);
            done_bad += done_used(ws_on);
        }

        // 4. HipGraph: the multi call captured once (persistent workspace, no memset inside), replayed with mutated `x`.
        for (uint32_t kM : {16u, 3u}) {
            pin(1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tg.data(), C, ws_on.dev_ptr(), kM, 2u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                p21w2_upload_x(d_x, rand_bf16(rng, static_cast<size_t>(kMmax) * K, 0.4 + 0.3 * double(rep)));
                for (uint32_t t = 0u; t < C; ++t) CHECK_OK(gpu.st->memset_async(pj[t].d_y.view(), 0xA5, uint64_t(kMmax) * cf.N[t] * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                Out g;
                for (uint32_t t = 0u; t < C; ++t) g.y.push_back(p21w2_bits(pj[t].d_y, static_cast<size_t>(kM) * cf.N[t], pj[t].f32));
                done_bad += done_used(ws_on);
                pin(0, 0);
                const Out ref = fwd(ws_off, kM, false);
                pin(1, 0);
                d_graph += diff_out(g, ref);
            }
            p21w2_upload_x(d_x, xv);
        }
    }
    p21w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_poison == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    CHECK(done_bad == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_mixed > 0u);
    }
    std::printf("  ok   p21w2 multi_mixed diff=%zu poison_diff=%zu determinism_diff=%zu graph_diff=%zu done_nonzero=%zu mixed_launches=%zu "
                "count_mismatch=%zu\n",
                diff_y, d_poison, d_det, d_graph, done_bad, n_mixed, cnt_bad);
}

// Single-target `launch_exl3_w4a8_dense` (`o_proj`-like) under `MULTI_MIXED_P21` (c).
inline void p21w2_single(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t K, N, kb;
    };
    const Cfg cfgs[] = {
        {4096u, 2048u, 6u}, // Qwen4 1x o_proj (nq * hd = 4096 -> H = 2048)
        {2048u, 4096u, 6u}, // N = 4096
        {2048u, 2048u, 4u},
        {4096u, 1024u, 5u}, // TP = 2 shard
        {1024u, 384u, 8u},  // 3 column blocks
    };
    constexpr uint32_t kMmax = 16u;
    const uint32_t     Ms[]  = {2u, 16u, 5u, 1u, 9u, 3u, 15u, 8u, 4u, 12u, 6u, 14u, 7u, 10u, 11u, 13u};
    size_t diff_y = 0u, d_poison = 0u, d_det = 0u, d_graph = 0u, done_bad = 0u, cnt_bad = 0u, n_fused = 0u;

    auto pin = [&](int p21, int sk1, int w13) {
        p21w2_reset_hooks();
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_bm16_pf_override_for_test(4);
        exl3_w4a8_set_bm16_fused_override_for_test(0);
        exl3_w4a8_set_bm16_nosk_n_override_for_test(0);
        exl3_w4a8_set_hadq_reg_override_for_test(1);
        exl3_w4a8_set_dense_fuse_q_p19_override_for_test(0);
        exl3_w4a8_set_sk_override_for_test(sk1 != 0 ? 1 : -1);
        exl3_w4a8_set_bm16_w13_override_for_test(w13);
        exl3_w4a8_set_multi_mixed_p21_override_for_test(p21);
    };

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        DeviceBuffer   d_tr = dup(rand_trellis(rng, K, N, cf.kb)), d_suh = dup(rand_f16_signs(rng, K));
        DeviceBuffer   d_svh = dup(rand_f16_scales(rng, N, 0.04, 0.16));
        const auto     xv    = p21w2_edge_x(rng, kMmax, K, 0.8);
        DeviceBuffer   d_x   = dup(xv);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, kExl3CodebookMul24};
        const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(kMmax, K, N);
        DeviceBuffer   ws_on    = dalloc(ws_bytes);
        DeviceBuffer   ws_off   = dalloc(ws_bytes);
        DeviceBuffer   ws_p     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(kMmax) * N * 4u);
        const uint32_t nbk      = N / 128u;

        struct Out {
            std::vector<uint32_t> y;
            uint64_t              f = 0u, h = 0u;
        };
        auto fwd = [&](DeviceBuffer& ws, uint32_t M, bool f32, bool force_simt) {
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kMmax) * N * 4u));
            const uint64_t f0 = p21w2_count(Exl3W4A8P15Kernel::kDenseFusedP21);
            const uint64_t h0 = p21w2_count(Exl3W4A8P15Kernel::kHadqReg);
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), ws.dev_ptr(), M, f32, 2u, force_simt);
            Out o;
            o.y = p21w2_bits(d_y, static_cast<size_t>(M) * N, f32);
            o.f = p21w2_count(Exl3W4A8P15Kernel::kDenseFusedP21) - f0;
            o.h = p21w2_count(Exl3W4A8P15Kernel::kHadqReg) - h0;
            return o;
        };

        // 1. bitwise vs the 2-launch chain, every M, F32 + BF16, heuristic / forced SK = 1, BM16_W13 0 / 1.
        for (int w13 = 0; w13 < 2; ++w13) {
            for (int sk1 = 0; sk1 < 2; ++sk1) {
                for (uint32_t M : Ms) {
                    for (bool f32 : {true, false}) {
                        pin(0, sk1, w13);
                        const Out ref = fwd(ws_off, M, f32, false);
                        pin(1, sk1, w13);
                        const Out    got = fwd(ws_on, M, f32, false);
                        const size_t d   = p21w2_diff(got.y, ref.y);
                        const size_t dn  = p21w2_done_nonzero(ws_on, 0u, nbk) + p21w2_done_nonzero(ws_off, 0u, nbk);
                        if (d != 0u || dn != 0u) {
                            std::fprintf(stderr, "  FAIL p21w2 single K=%u N=%u kb=%u M=%u f32=%d sk1=%d w13=%d diff=%zu done=%zu\n", K, N,
                                         cf.kb, M, f32 ? 1 : 0, sk1, w13, d, dn);
                        }
                        diff_y += d;
                        done_bad += dn;
                        // The compacted LDS rows of the one-launch route hold M x 16 x (odd ceil(K / 16 / SK)) bytes (<= 60 KiB): with
                        // SK = 1 and K = 4096 that is M <= 14 (else the chain runs; still bitwise equal).
                        // M = 1 is the fused SIMT GEMV on both sides (no register quantizer launch).
                        const bool     fits  = !(sk1 != 0 && K > 2048u && M > 14u);
                        const bool     fused = M >= 2u && fits;
                        const uint64_t h_off = (M >= 2u) ? 1u : 0u;
                        const uint64_t h_on  = (M >= 2u && !fused) ? 1u : 0u;
                        if (env_clean && (ref.f != 0u || ref.h != h_off || got.f != (fused ? 1u : 0u) || got.h != h_on)) {
                            std::fprintf(stderr, "  FAIL p21w2 single counters K=%u N=%u M=%u sk1=%d fused=%llu/%llu hadq=%llu/%llu\n", K, N,
                                         M, sk1, static_cast<unsigned long long>(ref.f), static_cast<unsigned long long>(got.f),
                                         static_cast<unsigned long long>(ref.h), static_cast<unsigned long long>(got.h));
                            ++cnt_bad;
                        }
                        n_fused += static_cast<size_t>(got.f);
                    }
                }
            }
        }

        // `force_simt`: never fused.
        {
            pin(0, 0, 0);
            const Out ref = fwd(ws_off, 8u, true, true);
            pin(1, 0, 0);
            const Out got = fwd(ws_on, 8u, true, true);
            diff_y += p21w2_diff(got.y, ref.y);
            if (env_clean && got.f != 0u) ++cnt_bad;
        }

        // 2. poisoned workspaces.
        for (int pv = 0; pv < 2; ++pv) {
            for (uint32_t M : {16u, 2u, 7u}) {
                pin(0, 0, 0);
                const Out ref = fwd(ws_off, M, true, false);
                pin(1, 0, 0);
                if (pv == 0) CHECK_OK(gpu.st->memset_async(ws_p.view(), 0x5A, ws_bytes));
                else         CHECK_OK(gpu.st->memset_async(ws_p.view(0, 1024u), 0xFF, 1024u));
                // (Only the Split-K counters this launch used are sanitized + reset; the rest of the poisoned `done[]` stays foreign.)
                const Out    got = fwd(ws_p, M, true, false);
                const size_t d   = p21w2_diff(got.y, ref.y);
                if (d != 0u) std::fprintf(stderr, "  FAIL p21w2 single poison=%d K=%u N=%u M=%u diff=%zu\n", pv, K, N, M, d);
                d_poison += d;
            }
        }

        // 3. determinism.
        for (uint32_t M : {16u, 4u}) {
            pin(0, 0, 0);
            const Out ref = fwd(ws_off, M, false, false);
            pin(1, 0, 0);
            for (int rep = 0; rep < 16; ++rep) d_det += p21w2_diff(fwd(ws_on, M, false, false).y, ref.y);
            done_bad += p21w2_done_nonzero(ws_on, 0u, nbk);
        }

        // 4. HipGraph (single fused launch) replayed with mutated `x` == eager 0.
        for (uint32_t kM : {16u, 5u}) {
            pin(1, 0, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), ws_on.dev_ptr(), kM, false, 2u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                p21w2_upload_x(d_x, rand_bf16(rng, static_cast<size_t>(kMmax) * K, 0.4 + 0.3 * double(rep)));
                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kMmax) * N * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto yg = p21w2_bits(d_y, static_cast<size_t>(kM) * N, false);
                done_bad += p21w2_done_nonzero(ws_on, 0u, nbk);
                pin(0, 0, 0);
                const Out ref = fwd(ws_off, kM, false, false);
                pin(1, 0, 0);
                d_graph += p21w2_diff(yg, ref.y);
            }
            p21w2_upload_x(d_x, xv);
        }
    }
    p21w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_poison == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    CHECK(done_bad == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_fused > 0u);
    }
    std::printf("  ok   p21w2 single_fused diff=%zu poison_diff=%zu determinism_diff=%zu graph_diff=%zu done_nonzero=%zu fused_launches=%zu "
                "count_mismatch=%zu\n",
                diff_y, d_poison, d_det, d_graph, done_bad, n_fused, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P21-2) HS_OCC_P21 (HeadScreen 4-bit WMMA bound screen)
// ------------------------------------------------------------------------------------------------------------
inline void p21w2_hs(Rng& rng, void* st, bool env_clean) {
    struct Case {
        uint32_t    V, K, k_bits;
        uint8_t     cb;
        const char* name;
    };
    const Case cases[] = {
        {4096u, 2048u, 4u, kExl3CodebookMul24, "V4096-K2048-kb4-mul24"},
        {65664u, 2048u, 6u, kExl3CodebookMul24, "V65664-K2048-kb6-mul24"},
        {4096u, 1024u, 6u, kExl3CodebookMul1, "V4096-K1024-kb6-mul1"},
        {65664u, 384u, 4u, kExl3CodebookMul1, "V65664-K384-kb4-mul1"},
        {65664u, 128u, 4u, kExl3CodebookMul24, "V65664-K128-kb4-mul24"},
    };
    constexpr uint32_t kRows = 16u;
    const uint32_t     Ms[]  = {4u, 5u, 7u, 8u, 9u, 12u, 16u, 1u, 2u, 3u};
    size_t diff = 0u, d_det = 0u, d_graph = 0u, cnt_bad = 0u, n_p21 = 0u;

    // `tuned` = WMMA_TUNED (1: JM = 4 for M <= 4), `w10` = SCREEN_W10 pin (step-aside check).
    auto pin = [&](int p21, int tuned, int w10) {
        p21w2_reset_hooks();
        exl3_hs_set_wmma_v2_override_for_test(1);
        exl3_hs_set_opt_override_for_test(0);
        exl3_hs_set_screen_w10_override_for_test(w10);
        exl3_hs_set_wmma_tuned_override_for_test(tuned);
        exl3_hs_set_mode_override_for_test(0, 0); // 4-bit screens only (no q2 tables passed anyway)
        exl3_hs_set_occ_p21_override_for_test(p21);
    };

    for (const Case& c : cases) {
        const uint32_t V = c.V, K = c.K;
        const auto     tr  = rand_trellis(rng, K, V, c.k_bits);
        const auto     suh = rand_f16_signs(rng, K);
        auto           svh = rand_f16_scales(rng, V, 0.04, 0.14);
        for (uint32_t i = 0u; i < 32u; ++i) svh[(i * 127u + 5u) % V] = f32_to_fp16_rne((i & 1u) ? 30.0f : -30.0f);
        auto x = rand_bf16(rng, static_cast<size_t>(kRows) * K, 0.7);
        for (uint32_t k = 0u; k < K; ++k) x[static_cast<size_t>(3u) * K + k] = x[k]; // identical rows (argmax ties across rows)
        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, c.k_bits, c.cb};
        CHECK(exl3_hs_view_supported(wv));

        const uint32_t chunk_n  = std::min<uint32_t>(V, 2048u);
        const auto     sz       = exl3_hs_table_sizes(V, K);
        const uint64_t ws_bytes = exl3_hs_workspace_bytes(kRows, V);
        DeviceBuffer   d_chunk  = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer   d_q4     = dalloc(sz.q4_bytes);
        DeviceBuffer   d_gs     = dalloc(sz.gscale_bytes);
        DeviceBuffer   d_beta   = dalloc(sz.beta_bytes);
        DeviceBuffer   d_srow   = dalloc(sz.srow_bytes);
        DeviceBuffer   d_wl2    = dalloc(sz.wl2_bytes);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_xrot   = dalloc(static_cast<uint64_t>(kRows) * K * 2u);
        DeviceBuffer   d_ids    = dalloc(static_cast<uint64_t>(kRows) * 4u);
        DeviceBuffer   d_vals   = dalloc(static_cast<uint64_t>(kRows) * 4u);
        launch_exl3_hs_build(st, wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(), d_srow.dev_ptr(),
                             d_wl2.dev_ptr(), nullptr, nullptr);
        sync();

        const uint64_t Vp = (static_cast<uint64_t>(V) + 3u) & ~3ULL;
        struct Out {
            std::vector<uint32_t> ids, vals, ubuf;
            uint64_t              c = 0u;
        };
        auto u_region = [&](uint32_t M, uint64_t& off, uint64_t& len) {
            len = (static_cast<uint64_t>(std::min<uint32_t>(M, kRows)) * Vp * 4u + 255u) & ~255ULL;
            off = exl3_hs_workspace_bytes(M, V) - len; // `u_buf` is the LAST workspace region
        };
        auto launch = [&](uint32_t M) {
            launch_exl3_hs_pipeline(st, d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(), d_srow.dev_ptr(),
                                    d_wl2.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, nullptr,
                                    nullptr);
        };
        auto collect = [&](uint32_t M, uint64_t off) {
            Out o;
            sync();
            o.ids  = dl<uint32_t>(d_ids.view(), M);
            o.vals = dl<uint32_t>(d_vals.view(), M);
            o.ubuf = dl<uint32_t>(d_ws.view(off, static_cast<uint64_t>(M) * Vp * 4u), static_cast<size_t>(M) * Vp);
            return o;
        };
        auto run = [&](uint32_t M) {
            uint64_t off = 0u, len = 0u;
            u_region(M, off, len);
            CHECK_OK(gpu.st->memset_async(d_ws.view(off, len), 0xA5, len));
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(kRows) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0xFF, static_cast<uint64_t>(kRows) * 4u));
            const uint64_t c0 = exl3_hs_occ_p21_launch_count_for_test();
            launch(M);
            Out o = collect(M, off);
            o.c   = exl3_hs_occ_p21_launch_count_for_test() - c0;
            return o;
        };
        auto diff_out = [&](const Out& a, const Out& b) {
            return p21w2_diff(a.ids, b.ids) + p21w2_diff(a.vals, b.vals) + p21w2_diff(a.ubuf, b.ubuf);
        };

        // 1. bitwise 1 vs 0 (V2) for every M, JM = 4 / 8 (tuned) and JM = 8 forced (tuned = 0); counters.
        for (int tuned = 1; tuned >= 0; --tuned) {
            for (uint32_t M : Ms) {
                if (tuned == 0 && M > 4u) continue; // tuned only changes JM for M <= 4
                pin(0, tuned, 0);
                const Out ref = run(M);
                pin(1, tuned, 0);
                const Out    got = run(M);
                const size_t d   = diff_out(got, ref);
                if (d != 0u) std::fprintf(stderr, "  FAIL p21w2 hs %s M=%u tuned=%d diff=%zu\n", c.name, M, tuned, d);
                diff += d;
                const uint64_t want = (M >= 4u) ? 1u : 0u; // `MAGNETO_EXL3_HS_WMMA_MIN_M` default 4
                if (env_clean && (ref.c != 0u || got.c != want)) {
                    std::fprintf(stderr, "  FAIL p21w2 hs counters %s M=%u off=%llu on=%llu (want %llu)\n", c.name, M,
                                 static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                 static_cast<unsigned long long>(want));
                    ++cnt_bad;
                }
                n_p21 += static_cast<size_t>(got.c);
            }
        }

        // 2. explicit SCREEN_W10 pin (Mact <= 8) keeps W10 (counter +0, outputs equal).
        for (uint32_t M : {4u, 8u}) {
            pin(0, 1, 0);
            const Out ref = run(M);
            pin(1, 1, 1);
            const Out got = run(M);
            diff += diff_out(got, ref);
            if (env_clean && got.c != 0u) ++cnt_bad;
        }

        // 3. determinism.
        for (uint32_t M : {16u, 4u}) {
            pin(0, 1, 0);
            const Out ref = run(M);
            pin(1, 1, 0);
            for (int rep = 0; rep < 8; ++rep) d_det += diff_out(run(M), ref);
        }

        // 4. HipGraph: the pipeline (P21 screen) captured once, replayed with mutated `x` == eager V2.
        for (uint32_t kM : {16u, 5u}) {
            pin(1, 1, 0);
            uint64_t off = 0u, len = 0u;
            u_region(kM, off, len);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch(kM);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                p21w2_upload_x(d_x, rand_bf16(rng, static_cast<size_t>(kRows) * K, 0.5 + 0.2 * double(rep)));
                CHECK_OK(gpu.st->memset_async(d_ws.view(off, len), 0xA5, len));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const Out g = collect(kM, off);
                pin(0, 1, 0);
                const Out ref = run(kM);
                pin(1, 1, 0);
                d_graph += diff_out(g, ref);
            }
            p21w2_upload_x(d_x, x);
        }
    }
    p21w2_reset_hooks();
    CHECK(diff == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p21 > 0u);
    }
    std::printf("  ok   p21w2 hs_occ diff=%zu determinism_diff=%zu graph_diff=%zu p21_launches=%zu count_mismatch=%zu\n", diff, d_det,
                d_graph, n_p21, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P21-3) DENSE_OCC_P21 (reconstruct-once INT8 GEMM, BM = 64)
// ------------------------------------------------------------------------------------------------------------
inline void p21w2_dense_occ(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t K, N, kb;
    };
    const Cfg cfgs[] = {
        {2048u, 2048u, 4u}, // one chunk (16 column blocks)
        {4096u, 1024u, 6u}, // one chunk
        {8192u, 256u, 8u},  // part = 1 MiB -> 128-column chunks: 2 chunks
        {2048u, 384u, 5u},  // 3 column blocks
        {1024u, 640u, 4u},  // 5 column blocks
        {128u, 256u, 6u},   // K = 128: 2 K chunks (the minimum)
    };
    const uint32_t     Ms[]  = {64u, 17u, 65u, 100u, 128u, 33u, 129u, 256u, 512u, 513u};
    constexpr uint32_t M_max = 513u;
    size_t diff_y = 0u, d_recon = 0u, d_det = 0u, d_graph = 0u, d_big = 0u, d_p20 = 0u, cnt_bad = 0u, n_p21 = 0u;

    auto pin = [&](int p21, int p20) {
        p21w2_reset_hooks();
        exl3_w4a8_set_recon_i8_w16_override_for_test(1);
        exl3_w4a8_set_recon_i8_min_m_override_for_test(64);
        exl3_w4a8_set_dense_pf_p19_override_for_test(1);
        exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(p20);
        exl3_w4a8_set_dense_occ_p21_override_for_test(p21);
    };

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        DeviceBuffer   d_tr = dup(rand_trellis(rng, K, N, cf.kb)), d_suh = dup(rand_f16_signs(rng, K));
        DeviceBuffer   d_svh = dup(rand_f16_scales(rng, N, 0.04, 0.16));
        auto           xv    = rand_bf16(rng, static_cast<size_t>(M_max) * K, 0.8);
        std::fill(xv.begin() + static_cast<ptrdiff_t>(130u * K), xv.begin() + static_cast<ptrdiff_t>(131u * K), static_cast<uint16_t>(0u));
        DeviceBuffer   d_x = dup(xv);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, kExl3CodebookMul24};
        const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);
        // Expected reconstruct chunks of the preq route: `part` = 4096 * min(N, 4096) bytes for M >= 64.
        const uint64_t part   = 4096ull * std::min<uint64_t>(N, 4096u);
        const uint64_t chunk  = std::min<uint64_t>(N, ((part / K) / 128u) * 128u);
        const uint64_t chunks = (N + chunk - 1u) / chunk;

        struct Out {
            std::vector<uint32_t> y;
            uint64_t              c = 0u, c19 = 0u, c20 = 0u;
        };
        auto run = [&](uint32_t M, bool f32) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, /*need_sum_a=*/false);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
            const uint64_t c0  = p21w2_count(Exl3W4A8P15Kernel::kDenseOccP21);
            const uint64_t c19 = p21w2_count(Exl3W4A8P15Kernel::kDenseI8GemmP19);
            const uint64_t c20 = p21w2_count(Exl3W4A8P15Kernel::kDensePfLdsBP20);
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
            Out o;
            o.y   = p21w2_bits(d_y, static_cast<size_t>(M) * N, f32);
            o.c   = p21w2_count(Exl3W4A8P15Kernel::kDenseOccP21) - c0;
            o.c19 = p21w2_count(Exl3W4A8P15Kernel::kDenseI8GemmP19) - c19;
            o.c20 = p21w2_count(Exl3W4A8P15Kernel::kDensePfLdsBP20) - c20;
            return o;
        };

        // 1. bitwise 1 vs 0 (P19), F32 + BF16, tail-row M, route-not-taken M (17, 33); counters.
        for (uint32_t M : Ms) {
            for (bool f32 : {true, false}) {
                pin(0, 0);
                const Out ref = run(M, f32);
                pin(1, 0);
                const Out    got = run(M, f32);
                const size_t d   = p21w2_diff(got.y, ref.y);
                if (d != 0u) std::fprintf(stderr, "  FAIL p21w2 dense_occ kb=%u K=%u N=%u M=%u f32=%d diff=%zu\n", cf.kb, K, N, M, f32 ? 1 : 0, d);
                diff_y += d;
                const uint64_t want = (M >= 64u) ? chunks : 0u;
                if (env_clean && (ref.c != 0u || got.c != want || ref.c19 != want || got.c19 != want)) {
                    std::fprintf(stderr, "  FAIL p21w2 dense_occ counters K=%u N=%u M=%u off=%llu on=%llu p19=%llu/%llu (want %llu)\n", K,
                                 N, M, static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                 static_cast<unsigned long long>(ref.c19), static_cast<unsigned long long>(got.c19),
                                 static_cast<unsigned long long>(want));
                    ++cnt_bad;
                }
                n_p21 += static_cast<size_t>(got.c);
            }
        }

        // 2. explicit P20 pin keeps `dense_i8_gemm_p20` (`kDenseOccP21` +0), bitwise equal.
        for (uint32_t M : {129u, 513u}) {
            pin(0, 0);
            const Out ref = run(M, true);
            pin(1, 1);
            const Out got = run(M, true);
            d_p20 += p21w2_diff(got.y, ref.y);
            if (env_clean && (got.c != 0u || got.c20 != chunks)) ++cnt_bad;
        }

        // 3. `launch_exl3_w4a8_dense_recon` with a 2-chunk scratch (where N allows): `dense_i8_gemm_p21` vs `dense_i8_gemm_p19`.
        {
            const uint64_t sbytes = uint64_t(K) * ((N >= 256u) ? (N / 2u - (N / 2u) % 128u) : N);
            if (sbytes >= uint64_t(K) * 128u) {
                DeviceBuffer d_sc = dalloc(sbytes);
                for (uint32_t M : {200u, 513u}) {
                    std::vector<uint32_t> yb[2];
                    for (int p21 = 0; p21 < 2; ++p21) {
                        pin(p21, 0);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), d_sc.dev_ptr(), sbytes, M, true,
                                                     4u, false);
                        yb[p21] = p21w2_bits(d_y, static_cast<size_t>(M) * N, true);
                    }
                    d_recon += p21w2_diff(yb[1], yb[0]);
                }
            }
        }

        // 4. determinism.
        {
            pin(0, 0);
            const Out ref = run(513u, false);
            pin(1, 0);
            for (int rep = 0; rep < 4; ++rep) d_det += p21w2_diff(run(513u, false).y, ref.y);
        }

        // 5. HipGraph: `preq` + `dense_preq` (P21 = 1) captured once, replayed with mutated activations == eager P21 = 0.
        if (K == 2048u) {
            constexpr uint32_t kM = 200u;
            pin(1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), kM, K, false);
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), kM, false, 4u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    p21w2_upload_x(d_x, rand_bf16(rng, static_cast<size_t>(M_max) * K, 0.5 + 0.25 * double(rep)));
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p21w2_bits(d_y, static_cast<size_t>(kM) * N, false);
                    pin(0, 0);
                    const Out ref = run(kM, false);
                    pin(1, 0);
                    d_graph += p21w2_diff(yg, ref.y);
                }
            }
            p21w2_upload_x(d_x, xv);
        }
    }

    // 6. M = 8192, K = N = 2048: 16 column blocks x 128 M-blocks x 8 waves = 8 x 2048 waves -> the P21 grid is padded off the stall
    //    band (and swizzled, M >= 512 && N >= 512): every tile still computed exactly once.
    {
        constexpr uint32_t kBigM = 8192u, kBigK = 2048u, kBigN = 2048u;
        DeviceBuffer       d_tr  = dup(rand_trellis(rng, kBigK, kBigN, 4u)), d_suh = dup(rand_f16_signs(rng, kBigK));
        DeviceBuffer       d_svh = dup(rand_f16_scales(rng, kBigN, 0.04, 0.16));
        DeviceBuffer       d_x   = dup(rand_bf16(rng, static_cast<size_t>(kBigM) * kBigK, 0.8));
        Exl3LinearView     wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), kBigK, kBigN, 4u, kExl3CodebookMul24};
        const uint64_t     ws_bytes = exl3_w4a8_dense_ws_bytes(kBigM, kBigK, kBigN);
        DeviceBuffer       d_ws     = dalloc(ws_bytes);
        DeviceBuffer       d_y      = dalloc(uint64_t(kBigM) * kBigN * 4u);
        std::vector<uint32_t> yb[2];
        for (int p21 = 0; p21 < 2; ++p21) {
            pin(p21, 0);
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), kBigM, kBigK, false);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kBigM) * kBigN * 4u));
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), kBigM, true, 4u, false);
            yb[p21] = p21w2_bits(d_y, static_cast<size_t>(kBigM) * kBigN, true);
        }
        d_big += p21w2_diff(yb[1], yb[0]);
    }

    p21w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_p20 == 0u);
    CHECK(d_recon == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    CHECK(d_big == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p21 > 0u);
    }
    std::printf("  ok   p21w2 dense_occ diff=%zu p20_pin_diff=%zu recon_diff=%zu determinism_diff=%zu graph_diff=%zu m8192_diff=%zu "
                "p21_launches=%zu count_mismatch=%zu\n",
                diff_y, d_p20, d_recon, d_det, d_graph, d_big, n_p21, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P21-4) ROTQ_TOK_P21 (grouped MoE `rot_quant`, K == 2048)
// ------------------------------------------------------------------------------------------------------------
struct P21w2Moe {
    DeviceBuffer     d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView gv{}, uv{}, dv{};
};

// Random per-expert trellis / `suh` / `svh` (gate / up share `cb13`, down `mul24`).
inline void p21w2_make_moe(Rng& rng, P21w2Moe& mo, uint32_t E, uint32_t K, uint32_t I, uint32_t N, uint32_t kbg, uint32_t kbu,
                           uint32_t kbd, uint8_t cb13) {
    const size_t          e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbg);
    const size_t          e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbu);
    const size_t          e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kbd);
    std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_u), tdv(E * e_tr_d);
    std::vector<uint16_t> gsuh(size_t(E) * K), usuh(size_t(E) * K), dsuh(size_t(E) * I);
    std::vector<uint16_t> gsvh(size_t(E) * I), usvh(size_t(E) * I), dsvh(size_t(E) * N);
    for (uint32_t e = 0u; e < E; ++e) {
        const auto a = rand_trellis(rng, K, I, kbg), b = rand_trellis(rng, K, I, kbu), c = rand_trellis(rng, I, N, kbd);
        std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
        std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
        std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
        const auto s0 = rand_f16_signs(rng, K), s1 = rand_f16_signs(rng, K), s2 = rand_f16_signs(rng, I);
        std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        const auto v0 = rand_f16_scales(rng, I, 0.05, 0.18), v1 = rand_f16_scales(rng, I, 0.05, 0.18);
        const auto v2 = rand_f16_scales(rng, N, 0.05, 0.18);
        std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * N));
    }
    mo.d_tg = dup(tgv);
    mo.d_tu = dup(tuv);
    mo.d_td = dup(tdv);
    mo.d_gs = dup(gsuh);
    mo.d_us = dup(usuh);
    mo.d_ds = dup(dsuh);
    mo.d_gv = dup(gsvh);
    mo.d_uv = dup(usvh);
    mo.d_dv = dup(dsvh);
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kbg, cb13};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kbu, cb13};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kbd, kExl3CodebookMul24};
}

// Routing kinds: 0 = uniform random (distinct per token), 1 = skewed (75% of choices from 4 hot experts, duplicates inside a token
// allowed), 2 = duplicates (every token picks expert `t % 3` twice), 3 = only even experts (odd experts unselected); every kind drops
// slots `p % 11 == 10` as -1 and `p % 13 == 12` as E.
inline std::vector<int32_t> p21w2_ids(Rng& rng, uint32_t T, uint32_t topk, uint32_t E, int kind) {
    std::vector<int32_t> ids(static_cast<size_t>(T) * topk);
    std::vector<int32_t> pool(E);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t e = 0u; e < E; ++e) pool[e] = static_cast<int32_t>(e);
        for (uint32_t k = 0u; k < topk; ++k) {
            const uint32_t p = t * topk + k;
            int32_t        e = 0;
            if (kind == 0) {
                const uint32_t j = k + rng.u32() % (E - k);
                std::swap(pool[k], pool[j]);
                e = pool[k];
            } else if (kind == 1) {
                e = (rng.u32() % 4u != 0u) ? static_cast<int32_t>(rng.u32() % 4u) : static_cast<int32_t>(rng.u32() % E);
            } else if (kind == 2) {
                e = (k < 2u) ? static_cast<int32_t>(t % 3u) : static_cast<int32_t>(rng.u32() % E);
            } else {
                e = static_cast<int32_t>((rng.u32() % (E / 2u)) * 2u);
            }
            ids[p] = e;
            if ((p % 11u) == 10u) ids[p] = -1;
            if ((p % 13u) == 12u) ids[p] = static_cast<int32_t>(E);
        }
    }
    return ids;
}

inline std::vector<float> p21w2_wts(Rng& rng, size_t n, uint32_t topk) {
    std::vector<float> w(n);
    for (auto& v : w) v = static_cast<float>((0.5 + rng.uni()) / double(topk));
    return w;
}

inline void p21w2_rotq(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t E, topk, I, kbg, kbu, kbd;
        uint8_t  cb13;
        int      kind;
        uint32_t T;
    };
    constexpr uint32_t K = 2048u, N = 2048u;
    const Cfg          cfgs[] = {
        {64u, 8u, 512u, 4u, 4u, 4u, kExl3CodebookMul24, 0, 1u},
        {64u, 8u, 512u, 4u, 5u, 6u, kExl3CodebookMul24, 1, 17u},
        {32u, 4u, 256u, 5u, 5u, 5u, kExl3CodebookMul24, 2, 64u},
        {64u, 2u, 256u, 6u, 6u, 4u, kExl3CodebookMul24, 3, 257u},
        {16u, 1u, 256u, 4u, 4u, 5u, kExl3CodebookMul24, 0, 1024u},
        {64u, 8u, 256u, 4u, 4u, 4u, kExl3CodebookMul24, 1, 4096u},
        {32u, 4u, 256u, 4u, 4u, 4u, kExl3CodebookMul1, 0, 257u}, // `mul1` gate / up: route not taken (`kSum` rot_quant)
    };
    size_t diff_y = 0u, d_w12 = 0u, d_det = 0u, d_graph = 0u, cnt_bad = 0u, n_p21 = 0u;

    // `i64`: -1 = default MoE route mix (int64 M <= 64, non-atomic `ypair` M > 64), 1 = `MOE_I64 = 1` (int64 every M).
    auto pin = [&](int p21, int i64, int w12) {
        p21w2_reset_hooks();
        exl3_w4a8_moe_set_dedup_override_for_test(0); // every T >= 1 takes the grouped route (with `wmma_min_m` = 1)
        exl3_w4a8_moe_set_i64_override_for_test(i64);
        exl3_w4a8_moe_set_rotq_opt_override_for_test(1);
        exl3_w4a8_moe_set_rotq_w10_override_for_test(0);
        exl3_w4a8_moe_set_rotq_w12_override_for_test(w12);
        exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(p21);
    };

    for (const Cfg& cf : cfgs) {
        const uint32_t E = cf.E, topk = cf.topk, T = cf.T;
        P21w2Moe       mo;
        p21w2_make_moe(rng, mo, E, K, cf.I, N, cf.kbg, cf.kbu, cf.kbd, cf.cb13);
        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(T, topk, E, K, cf.I, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(T) * N * 4u);
        const auto     xv       = p21w2_edge_x(rng, T, K, 0.85);
        const auto     idv      = p21w2_ids(rng, T, topk, E, cf.kind);
        const auto     wtv      = p21w2_wts(rng, idv.size(), topk);
        DeviceBuffer   d_x = dup(xv), d_ids = dup(idv), d_wts = dup(wtv);
        const bool     zs = (cf.cb13 == kExl3CodebookMul24);

        struct Out {
            std::vector<uint32_t> y;
            uint64_t              c = 0u, copt = 0u, c12 = 0u;
        };
        auto fwd = [&](bool f32) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(T) * N * 4u));
            const uint64_t c0 = p21w2_count(Exl3W4A8P15Kernel::kRotQTokP21);
            const uint64_t c1 = p21w2_count(Exl3W4A8P15Kernel::kRotQOpt);
            const uint64_t c2 = p21w2_count(Exl3W4A8P15Kernel::kRotQW12);
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                         d_ws.dev_ptr(), T, topk, f32, 1u);
            Out o;
            o.y    = p21w2_bits(d_y, static_cast<size_t>(T) * N, f32);
            o.c    = p21w2_count(Exl3W4A8P15Kernel::kRotQTokP21) - c0;
            o.copt = p21w2_count(Exl3W4A8P15Kernel::kRotQOpt) - c1;
            o.c12  = p21w2_count(Exl3W4A8P15Kernel::kRotQW12) - c2;
            return o;
        };

        // 1. bitwise 1 vs 0 for both MoE route mixes x output dtype; counters.
        for (int i64 : {-1, 1}) {
            for (bool f32 : {true, false}) {
                pin(0, i64, 0);
                const Out ref = fwd(f32);
                pin(1, i64, 0);
                const Out    got = fwd(f32);
                const size_t d   = p21w2_diff(got.y, ref.y);
                if (d != 0u) {
                    std::fprintf(stderr, "  FAIL p21w2 rotq E=%u topk=%u T=%u kind=%d cb=%u i64=%d f32=%d diff=%zu\n", E, topk, T, cf.kind,
                                 unsigned(cf.cb13), i64, f32 ? 1 : 0, d);
                }
                diff_y += d;
                const uint64_t want = zs ? 1u : 0u;
                if (env_clean && (ref.c != 0u || got.c != want || ref.copt != 1u || got.copt != 1u)) {
                    std::fprintf(stderr, "  FAIL p21w2 rotq counters T=%u topk=%u off=%llu on=%llu opt=%llu/%llu (want %llu)\n", T, topk,
                                 static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                 static_cast<unsigned long long>(ref.copt), static_cast<unsigned long long>(got.copt),
                                 static_cast<unsigned long long>(want));
                    ++cnt_bad;
                }
                n_p21 += static_cast<size_t>(got.c);
            }
        }
        if (!zs) continue;

        // 2. explicit ROTQ_W12 pin keeps W12 (P21 steps aside), bitwise equal.
        {
            pin(0, 1, 0);
            const Out ref = fwd(true);
            pin(1, 1, 1);
            const Out got = fwd(true);
            d_w12 += p21w2_diff(got.y, ref.y);
            if (env_clean && (got.c != 0u || got.c12 != 1u)) ++cnt_bad;
        }

        // 3. determinism (the slot order inside an expert is atomics-ordered; `y` must not depend on it).
        {
            pin(0, -1, 0);
            const Out ref = fwd(false);
            pin(1, -1, 0);
            for (int rep = 0; rep < 4; ++rep) d_det += p21w2_diff(fwd(false).y, ref.y);
        }

        // 4. HipGraph: the P21 forward captured once, replayed with mutated x / ids / wts (a new inverse map per replay) in the SAME
        //    buffers == eager 0.
        if (T >= 17u && T <= 1024u) {
            pin(1, -1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                         d_ws.dev_ptr(), T, topk, true, 1u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    const auto nx   = rand_bf16(rng, static_cast<size_t>(T) * K, 0.6 + 0.2 * double(rep));
                    const auto nids = p21w2_ids(rng, T, topk, E, static_cast<int>(rep % 4u));
                    const auto nwts = p21w2_wts(rng, nids.size(), topk);
                    p21w2_upload_x(d_x, nx);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(T) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p21w2_bits(d_y, static_cast<size_t>(T) * N, true);
                    pin(0, -1, 0);
                    const Out ref = fwd(true);
                    pin(1, -1, 0);
                    d_graph += p21w2_diff(yg, ref.y);
                }
            }
        }
    }
    p21w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_w12 == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p21 > 0u);
    }
    std::printf("  ok   p21w2 rotq_tok diff=%zu w12_pin_diff=%zu determinism_diff=%zu graph_diff=%zu p21_launches=%zu count_mismatch=%zu\n",
                diff_y, d_w12, d_det, d_graph, n_p21, cnt_bad);
}

// Toggle plumbing: getters follow the override, reset helpers zero the counters.
inline void p21w2_toggles(bool env_clean) {
    p21w2_reset_hooks();
    exl3_w4a8_set_multi_mixed_p21_override_for_test(0);
    exl3_w4a8_set_dense_occ_p21_override_for_test(0);
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(0);
    exl3_hs_set_occ_p21_override_for_test(0);
    CHECK(!exl3_w4a8_multi_mixed_p21_active());
    CHECK(!exl3_w4a8_dense_occ_p21_active());
    CHECK(!exl3_w4a8_moe_rotq_tok_p21_active());
    CHECK(!exl3_hs_occ_p21_active());
    exl3_w4a8_set_multi_mixed_p21_override_for_test(1);
    exl3_w4a8_set_dense_occ_p21_override_for_test(2); // any value > 0 = on
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(1);
    exl3_hs_set_occ_p21_override_for_test(1);
    CHECK(exl3_w4a8_multi_mixed_p21_active());
    CHECK(exl3_w4a8_dense_occ_p21_active());
    CHECK(exl3_w4a8_moe_rotq_tok_p21_active());
    CHECK(exl3_hs_occ_p21_active());
    p21w2_reset_hooks();
    if (env_clean) { // defaults: MULTI_MIXED_P21 ON, others pruned to OFF
        CHECK(exl3_w4a8_multi_mixed_p21_active());
        CHECK(!exl3_w4a8_dense_occ_p21_active());
        CHECK(!exl3_w4a8_moe_rotq_tok_p21_active());
        CHECK(!exl3_hs_occ_p21_active());
    }
    exl3_w4a8_reset_p21_launch_counts_for_test();
    exl3_hs_reset_occ_p21_launch_count_for_test();
    CHECK(p21w2_count(Exl3W4A8P15Kernel::kMultiMixedP21) == 0u);
    CHECK(p21w2_count(Exl3W4A8P15Kernel::kDenseFusedP21) == 0u);
    CHECK(p21w2_count(Exl3W4A8P15Kernel::kDenseOccP21) == 0u);
    CHECK(p21w2_count(Exl3W4A8P15Kernel::kRotQTokP21) == 0u);
    CHECK(exl3_hs_occ_p21_launch_count_for_test() == 0u);
}

[[maybe_unused]] void test_p21_w2_exl3_gpu() {
    std::printf("[p21-w2] EXL3 W4A8: mixed-k_bits multi + single fused dense, lean HeadScreen, BM = 64 i8 GEMM, token-major rot_quant "
                "(0-bit-diff)...\n");
    Rng         rng(21002);
    void* const st = gpu.st->native_handle();

    const P21w2HookGuard hook_guard{};
    p21w2_reset_hooks();
    const bool env_clean = p21w2_env_clean();

    p21w2_toggles(env_clean);
    p21w2_multi(rng, st, env_clean);
    p21w2_single(rng, st, env_clean);
    p21w2_hs(rng, st, env_clean);
    p21w2_dense_occ(rng, st, env_clean);
    p21w2_rotq(rng, st, env_clean);

    p21w2_reset_hooks();
    std::printf("[p21-w2] done\n");
}

[[maybe_unused]] inline void p21w2_exl3_test() { test_p21_w2_exl3_gpu(); }
