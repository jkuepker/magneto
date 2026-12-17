// models/qwen4/tests/test_p20_w2_exl3.inc — Phase 20 [P20-W2] EXL3 W4A8 decode / prefill squeeze (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here); then call `p20w2_exl3_test();` from `main()`. Every symbol is
// prefixed `p20w2_` (no outer-namespace name such as `gpu`, `sync`, `dl`, `dup`, `dalloc`, `g_checks` is redeclared or shadowed):
//
//   void p20w2_exl3_test();
//
// Wiring (in `test_qwen4_exl3_gpu.cpp`, NOT done by this file):
//   1. `#include "test_p20_w2_exl3.inc"` right after `#include "test_p19_w1_exl3.inc"` (inside the anonymous namespace).
//   2. Pin the four P20 hooks to 0 at the top of `main()`, next to the P16-W16 / P18 / P19 pins (the pre-P20 tests -- incl. P19's
//      `kMoeW2PfP19` / `kDenseI8GemmP19` / `kSharedMlp1Pass` / `kDedupW10` counter assertions and its `MOE_PF_P19` routes -- assert pre-P20
//      launch sequences):
//          exl3_w4a8_set_shared_2k_p20_override_for_test(0);
//          exl3_w4a8_moe_set_w13_256t_p20_override_for_test(0);
//          exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(0);
//          exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(0);
//   3. After `p19w1_exl3_test();` reset the same four hooks to -1, then call `p20w2_exl3_test();`.
//
//   (P20-1) `MAGNETO_EXL3_W4A8_SHARED_2K_P20`: `launch_exl3_w4a8_shared_mlp` (`mul24` gate / up / down) mode 1 (M = 5..16 replace
//           `shared_mlp_med_1p`) and test mode 2 (every M = 1..16) vs 0 (`shared_mlp_small` / `shared_mlp_med_1p`), BITWISE on `y` (F32 + BF16)
//           AND `sg_f32`, K = 2048 / 1024, I = 512 (1x) / 256 (TP = 2), N = 2048 / 1024, gate / up `k_bits` 4 / 5 / 6 / 8, down 4 / 5 / 6.
//           Every M = 1..16 interleaved on ONE persistent workspace per side (zeroed once): the P20 counters `done[0 .. 3]` / `done[4 ..
//           4 + N / 128)` are 0 after every call. `launch_exl3_w4a8_shared_mlp_acc` (in-place `y_acc += sg * y` AND the BF16 `y_out_bf16`
//           output). Poisoned workspaces (whole workspace 0x5A, `done[]` 0xFF), `rows_exact` (row r of every M = 1..16 == the M = 16 row r
//           == an M = 1 call on row r alone, also M = 1 == row 0 of M = 8 across modes 0 / 1 / 2), 16-run determinism, HipGraph capture
//           (mode 1, M = 16 / 5) replayed with mutated `x` == eager mode 0. Counter `kShared2kP20` +1 exactly when P20 ran.
//   (P20-2) `MAGNETO_EXL3_W4A8_MOE_W13_256T_P20`: dedup routed MoE (W10 route: PREQ = 0, DEDUP_W10 = 1, W12 / W15 off) M = 2..16, 1 vs 0
//           BITWISE (F32 + BF16), `int64` (`MOE_I64 = 1`) and `int32` + replay (`MOE_I64 = 0`) routes, I = 512 / 256, K = 2048 / 1024, gate /
//           up / down `k_bits` (4, 4, 4) / (5, 5, 6) / (4, 5, 5) / (6, 6, 4), tiles with 1 .. 4 pairs (hot experts span several tiles),
//           dropped ids (-1 and E). `rows_exact` (row r of M = 2..16 == the M = 16 row r == an M = 1 SIMT call on row r), poisoned
//           workspace (0x5A, `MOE_I64 = 1` re-zeroes its header), 8-run determinism, HipGraph (mutated x / ids / wts). Counters
//           `kMoeW13_256tP20` +1 (on) / +0 (off), `kDedupW10` +1 both.
//   (P20-3) `MAGNETO_EXL3_W4A8_MOE_PF_MULTI_M_P20`: grouped prefill MoE on the tuned BM = 128 8-wave route (BM = 128 hooked to M >= 33) 1 vs
//           0 BITWISE (F32 + BF16) for the non-atomic `ypair` + combine route, the `int32` atomic + replay route and the `int64` route, with
//           `MOE_PF_P19` 0 and 1, K = 1024 / 2048 (generic / `_2048_opt` rot_quant), I = 256 / 512. Expert row counts 0, 77 (1 partial
//           tile), 128 (1 full), 200 (full + partial pair), 256 (exact pair), 385 (pair + leftover), 513, 600 + dropped ids (-1 / E), and
//           random routing at M = 100 / 257 (only leftover tiles). HipGraph capture replayed with mutated x / ids / wts (new per-expert counts)
//           == eager 0; 4-run determinism. Counter `kMoePfMultiMP20` +2 (ypair / int64) / +3 (int32 + replay) per forward when on, 0 off.
//   (P20-4) `MAGNETO_EXL3_W4A8_DENSE_PF_LDS_B_P20`: `launch_exl3_w4a8_preq` + `launch_exl3_w4a8_dense_preq` (reconstruct-once in the Split-K
//           region, recon min M hooked to 64, `DENSE_PF_P19` = 1) 1 vs 0 BITWISE, F32 + BF16, M = 64 / 129 / 200 / 513 (tail rows), single
//           AND multi-chunk shapes (K = 8192 / N = 256 and N = 2048: 2 chunks), N = 384 (3 column blocks), `k_bits` 4 / 5 / 6 / 8, poisoned
//           (0x5A) workspaces; `launch_exl3_w4a8_dense_recon` with a 2-chunk scratch; one M = 8192 / K = N = 2048 call (8192 waves -> the
//           padded, swizzled grid); HipGraph (mutated activations) == eager 0. Counters `kDensePfLdsBP20` +chunks (on) / +0 (off),
//           `kDenseI8GemmP19` +chunks both.
// Counter assertions only run when none of the route-picking env knobs listed in `p20w2_env_clean` is set. Every hook touched here is
// reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p20w2_reset_hooks() {
    // P20
    exl3_w4a8_set_shared_2k_p20_override_for_test(-1);
    exl3_w4a8_moe_set_w13_256t_p20_override_for_test(-1);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(-1);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(-1);
    // shared MLP route
    exl3_w4a8_set_shared_mlp_fused_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_set_shared_w13_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_1pass_override_for_test(-1);
    exl3_w4a8_set_shared_acc_override_for_test(-1);
    exl3_w4a8_set_sk_override_for_test(-1);
    // dedup MoE route
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w10_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_prep_w14_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
    exl3_w4a8_set_dedup_tile4_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_cnt1_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(-1);
    exl3_w4a8_moe_set_fin_p18_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    // grouped prefill MoE route
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
    exl3_w4a8_moe_set_moe_8w_override_for_test(-1);
    exl3_w4a8_set_prefill_w8_override_for_test(-1);
    exl3_w4a8_moe_set_bk32_override_for_test(-1);
    exl3_w4a8_moe_set_w13_w9_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_moe_pf_p19_override_for_test(-1);
    // dense reconstruct-once route
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(-1);
    exl3_w4a8_set_dense_pf_p19_override_for_test(-1);
}

struct P20w2HookGuard {
    P20w2HookGuard()                                 = default;
    P20w2HookGuard(const P20w2HookGuard&)            = delete;
    P20w2HookGuard& operator=(const P20w2HookGuard&) = delete;
    ~P20w2HookGuard() { p20w2_reset_hooks(); }
};

inline bool p20w2_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

// Routes depend only on the hooks pinned below, unless one of these (no hook, or read by a route predicate) is set in the environment.
inline bool p20w2_env_clean() {
    const char* const names[] = {"MAGNETO_EXL3_W4A8_SHARED_2K_P20",   "MAGNETO_EXL3_W4A8_MOE_W13_256T_P20", "MAGNETO_EXL3_W4A8_MOE_PF_MULTI_M_P20",
                                 "MAGNETO_EXL3_W4A8_DENSE_PF_LDS_B_P20", "MAGNETO_EXL3_W4A8_DENSE_PF_P19",    "MAGNETO_EXL3_W4A8_MOE_PF_P19",
                                 "MAGNETO_EXL3_W4A8_SWIZZLE_W15",     "MAGNETO_EXL3_W4A8_DENSE_8W",         "MAGNETO_EXL3_W4A8_COMBINE_W12",
                                 "MAGNETO_EXL3_W4A8_ROTQ_W12",        "MAGNETO_EXL3_W4A8_ROTQ_W10",         "MAGNETO_EXL3_W4A8_ROTQ_OPT",
                                 "MAGNETO_EXL3_W4A8_DEDUP_TILE4",     "MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M", "MAGNETO_EXL3_W4A8_DEDUP_CNT1",
                                 "MAGNETO_EXL3_MOE_DEDUP_WMMA_MIN_M", "MAGNETO_EXL3_W4A8_DEDUP_PREP_W14",   "MAGNETO_EXL3_W4A8_MOE_FIN_P18",
                                 "MAGNETO_EXL3_W4A8_BM16_PF",         "MAGNETO_EXL3_W4A8_DEDUP_W2_W11",     "MAGNETO_EXL3_W4A8_DEDUP_W2_W15"};
    for (const char* n : names) {
        if (!p20w2_env_unset(n)) return false;
    }
    return true;
}

inline uint64_t p20w2_count(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Device pointer `off` bytes into `b` (row-shifted inputs for the `rows_exact` M = 1 calls).
inline void* p20w2_at(const DeviceBuffer& b, uint64_t off) { return static_cast<uint8_t*>(b.dev_ptr()) + off; }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p20w2_bits(const DeviceBuffer& yb, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(yb.view(), n);
    const auto            h = dl<uint16_t>(yb.view(), n);
    std::vector<uint32_t> o(h.begin(), h.end());
    return o;
}

inline size_t p20w2_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// Row `r` (`n` words) of `a` vs row `rb` of `b`.
inline size_t p20w2_row_diff(const std::vector<uint32_t>& a, size_t ra, const std::vector<uint32_t>& b, size_t rb, size_t n) {
    if ((ra + 1u) * n > a.size() || (rb + 1u) * n > b.size()) return n;
    size_t d = 0u;
    for (size_t i = 0u; i < n; ++i) d += (a[ra * n + i] != b[rb * n + i]) ? 1u : 0u;
    return d;
}

// Non-zero words among `done[lo .. hi)` of a workspace (the 1 KiB `done[256]` header).
inline size_t p20w2_done_nonzero(const DeviceBuffer& ws, uint32_t lo, uint32_t hi) {
    sync();
    const auto d = dl<uint32_t>(ws.view(0, 1024u), 256u);
    size_t     n = 0u;
    for (uint32_t i = lo; i < hi && i < 256u; ++i) n += (d[i] != 0u) ? 1u : 0u;
    return n;
}

inline void p20w2_upload_x(const DeviceBuffer& dst, const std::vector<uint16_t>& v) {
    upload_bytes(dst.view(0, v.size() * 2u), v.data(), v.size() * 2u);
}

// ------------------------------------------------------------------------------------------------------------
// (P20-1) SHARED_2K_P20
// ------------------------------------------------------------------------------------------------------------
inline void p20w2_shared(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t K, I, N, kb13, kbd;
    };
    const Cfg cfgs[] = {
        {2048u, 512u, 2048u, 4u, 4u}, // Qwen4 1x shared expert
        {2048u, 256u, 2048u, 5u, 6u}, // TP = 2 shard
        {2048u, 512u, 1024u, 8u, 5u}, // N = 1024 (8 down column blocks)
        {1024u, 256u, 2048u, 6u, 4u}, // K < 2048
    };
    constexpr uint32_t kMmax = 16u;
    // Every M = 1..16, interleaved on ONE persistent workspace per side.
    const uint32_t Ms[] = {5u, 16u, 8u, 1u, 12u, 2u, 9u, 4u, 15u, 6u, 3u, 13u, 7u, 10u, 11u, 14u};
    size_t diff_y = 0u, diff_sg = 0u, diff_acc = 0u, d_poison = 0u, d_rows = 0u, d_det = 0u, d_graph = 0u, done_bad = 0u;
    size_t cnt_bad = 0u, n_p20 = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, I = cf.I, N = cf.N;
        const uint32_t C    = N / 128u; // down column blocks: P20 counters `done[4 .. 4 + C)`
        const uint32_t n_st = I / 128u; // gate / up strips:   P20 counters `done[0 .. n_st)`
        DeviceBuffer   d_tg = dup(rand_trellis(rng, K, I, cf.kb13)), d_tu = dup(rand_trellis(rng, K, I, cf.kb13));
        DeviceBuffer   d_td = dup(rand_trellis(rng, I, N, cf.kbd));
        DeviceBuffer   d_gs = dup(rand_f16_signs(rng, K)), d_us = dup(rand_f16_signs(rng, K)), d_ds = dup(rand_f16_signs(rng, I));
        DeviceBuffer   d_gv = dup(rand_f16_scales(rng, I, 0.05, 0.18)), d_uv = dup(rand_f16_scales(rng, I, 0.05, 0.18));
        DeviceBuffer   d_dv = dup(rand_f16_scales(rng, N, 0.05, 0.18));
        DeviceBuffer   d_gi = dup(rand_bf16(rng, K, 0.05));
        Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, cf.kb13, kExl3CodebookMul24};
        Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, cf.kb13, kExl3CodebookMul24};
        Exl3LinearView dw{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), I, N, cf.kbd, kExl3CodebookMul24};

        auto xv = rand_bf16(rng, static_cast<size_t>(kMmax) * K, 0.8);
        // Row 3 all zero (amax 0 -> scale 0); row 10 scaled x 64 (large-magnitude row).
        std::fill(xv.begin() + static_cast<ptrdiff_t>(3u * K), xv.begin() + static_cast<ptrdiff_t>(4u * K), static_cast<uint16_t>(0u));
        for (uint32_t k = 0u; k < K; ++k) {
            const size_t i = static_cast<size_t>(10u) * K + k;
            xv[i]          = f2b(b2f(xv[i]) * 64.0f);
        }
        DeviceBuffer d_x = dup(xv);

        const uint64_t ws_bytes = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, I, N);
        DeviceBuffer   ws_on    = dalloc(ws_bytes); // persistent, zeroed once (P20 side)
        DeviceBuffer   ws_off   = dalloc(ws_bytes); // persistent, zeroed once (reference side)
        DeviceBuffer   ws_p     = dalloc(ws_bytes); // poisoned per call
        DeviceBuffer   d_y      = dalloc(uint64_t(kMmax) * N * 4u);
        DeviceBuffer   d_sg     = dalloc(uint64_t(kMmax) * 4u);
        DeviceBuffer   d_mid    = dalloc(uint64_t(kMmax) * I * 2u);
        DeviceBuffer   d_acc    = dalloc(uint64_t(kMmax) * N * 4u);
        DeviceBuffer   d_dnv    = dalloc(uint64_t(kMmax) * N * 4u);
        DeviceBuffer   d_ybf    = dalloc(uint64_t(kMmax) * N * 2u);
        std::vector<float> acc0(static_cast<size_t>(kMmax) * N);
        for (auto& a : acc0) a = static_cast<float>(rng.sym(2.0));

        auto pin = [&](int p20) {
            p20w2_reset_hooks();
            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
            exl3_w4a8_set_atomic_sk_override_for_test(2);
            exl3_w4a8_set_shared_w13_override_for_test(0);
            exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
            exl3_w4a8_set_shared_acc_override_for_test(1);
            exl3_w4a8_set_shared_2k_p20_override_for_test(p20);
        };
        struct Out {
            std::vector<uint32_t> y, sg;
            uint64_t              c = 0u;
        };
        // `launch_exl3_w4a8_shared_mlp` on `x + row0 * K` (`row0 > 0`: the `rows_exact` single-row calls).
        auto fwd = [&](DeviceBuffer& ws, uint32_t M, bool f32, uint32_t row0) {
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kMmax) * N * 4u));
            CHECK_OK(gpu.st->memset_async(d_sg.view(), 0xA5, uint64_t(kMmax) * 4u));
            const uint64_t c0 = p20w2_count(Exl3W4A8P15Kernel::kShared2kP20);
            launch_exl3_w4a8_shared_mlp(st, p20w2_at(d_x, uint64_t(row0) * K * 2u), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                        d_sg.dev_ptr(), d_y.dev_ptr(), f32, ws.dev_ptr(), M, 4u);
            Out o;
            o.y  = p20w2_bits(d_y, static_cast<size_t>(M) * N, f32);
            o.sg = dl<uint32_t>(d_sg.view(), M);
            o.c  = p20w2_count(Exl3W4A8P15Kernel::kShared2kP20) - c0;
            return o;
        };
        // Counters of a persistent (zeroed-once) workspace that every route of this test must leave 0: P20 gu / down, W12b tickets.
        auto done_used = [&](const DeviceBuffer& ws) {
            return p20w2_done_nonzero(ws, 0u, 4u) + p20w2_done_nonzero(ws, 4u, 4u + C) + p20w2_done_nonzero(ws, 253u, 256u);
        };

        // 1. bitwise vs mode 0, every M, F32 + BF16; counters; persistent-workspace hygiene.
        for (uint32_t M : Ms) {
            for (bool f32 : {true, false}) {
                pin(0);
                const Out ref = fwd(ws_off, M, f32, 0u);
                for (int mode = 1; mode <= 2; ++mode) {
                    pin(mode);
                    const Out    got = fwd(ws_on, M, f32, 0u);
                    const size_t d   = p20w2_diff(got.y, ref.y);
                    const size_t ds  = p20w2_diff(got.sg, ref.sg);
                    const size_t dn  = done_used(ws_on) + done_used(ws_off);
                    if (d != 0u || ds != 0u || dn != 0u) {
                        std::fprintf(stderr, "  FAIL p20w2 shared K=%u I=%u N=%u kb=%u/%u M=%u f32=%d mode=%d diff=%zu sg_diff=%zu done=%zu\n",
                                     K, I, N, cf.kb13, cf.kbd, M, f32 ? 1 : 0, mode, d, ds, dn);
                    }
                    diff_y += d;
                    diff_sg += ds;
                    done_bad += dn;
                    const uint64_t want = (mode == 2 || M >= 5u) ? 1u : 0u;
                    if (env_clean && (ref.c != 0u || got.c != want)) {
                        std::fprintf(stderr, "  FAIL p20w2 shared counter K=%u I=%u M=%u mode=%d off=%llu on=%llu (want %llu)\n", K, I, M,
                                     mode, static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                     static_cast<unsigned long long>(want));
                        ++cnt_bad;
                    }
                    n_p20 += static_cast<size_t>(got.c);
                }
            }
        }

        // 2. `launch_exl3_w4a8_shared_mlp_acc`: in-place `y_acc += sg * y` (F32) and the BF16 `y_out_bf16` output.
        for (uint32_t M : {16u, 5u, 1u}) {
            for (int bf16_out = 0; bf16_out < 2; ++bf16_out) {
                std::vector<uint32_t> res[2];
                bool                  ret[2] = {false, false};
                for (int side = 0; side < 2; ++side) {
                    pin(side == 0 ? 0 : 2);
                    upload_bytes(d_acc.view(0, acc0.size() * 4u), acc0.data(), acc0.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_ybf.view(), 0xA5, uint64_t(kMmax) * N * 2u));
                    ret[side] = launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                                d_sg.dev_ptr(), d_acc.dev_ptr(), d_dnv.dev_ptr(),
                                                                (side == 0 ? ws_off : ws_on).dev_ptr(), M, 4u, true,
                                                                bf16_out != 0 ? d_ybf.dev_ptr() : nullptr);
                    res[side] = (bf16_out != 0) ? p20w2_bits(d_ybf, static_cast<size_t>(M) * N, false)
                                                : p20w2_bits(d_acc, static_cast<size_t>(M) * N, true);
                    if (bf16_out != 0) { // `y_acc` must be untouched by the BF16 output
                        const auto acc_after = dl<float>(d_acc.view(), acc0.size());
                        diff_acc += (std::memcmp(acc_after.data(), acc0.data(), acc0.size() * 4u) == 0) ? 0u : 1u;
                    }
                }
                CHECK(ret[0] && ret[1]);
                diff_acc += p20w2_diff(res[1], res[0]);
            }
        }

        // 3. poisoned workspaces: the whole workspace 0x5A, then `done[]` only 0xFF (counters >= every limit -> sanitized).
        for (int pv = 0; pv < 2; ++pv) {
            for (uint32_t M : {16u, 5u, 9u}) {
                pin(0);
                const Out ref = fwd(ws_off, M, true, 0u);
                pin(1);
                if (pv == 0) CHECK_OK(gpu.st->memset_async(ws_p.view(), 0x5A, ws_bytes));
                else         CHECK_OK(gpu.st->memset_async(ws_p.view(0, 1024u), 0xFF, 1024u));
                const Out    got = fwd(ws_p, M, true, 0u);
                // Only the counters P20 owns are sanitized + reset (the rest of the poisoned `done[]` stays foreign).
                const size_t dn = p20w2_done_nonzero(ws_p, 0u, n_st) + p20w2_done_nonzero(ws_p, 4u, 4u + C);
                const size_t d   = p20w2_diff(got.y, ref.y) + p20w2_diff(got.sg, ref.sg);
                if (d != 0u || dn != 0u) {
                    std::fprintf(stderr, "  FAIL p20w2 shared poison=%d K=%u I=%u M=%u diff=%zu done_nonzero=%zu\n", pv, K, I, M, d, dn);
                }
                d_poison += d;
                done_bad += dn;
            }
        }

        // 4. rows_exact: every row r of every M = 1..16 (modes 1 / 2) == the M = 16 row r (mode 2) == an M = 1 call on row r alone
        //    (mode 2: P20; mode 0: `shared_mlp_small`); M = 1 == row 0 of M = 8 across modes 0 / 1 / 2.
        {
            pin(2);
            const Out full = fwd(ws_on, kMmax, true, 0u);
            for (uint32_t M = 1u; M <= kMmax; ++M) {
                pin((M & 1u) != 0u ? 1 : 2);
                const Out part = fwd(ws_on, M, true, 0u);
                for (uint32_t row = 0u; row < M; ++row) {
                    d_rows += p20w2_row_diff(part.y, row, full.y, row, N);
                    d_rows += (part.sg[row] != full.sg[row]) ? 1u : 0u;
                }
            }
            for (uint32_t row = 0u; row < kMmax; ++row) {
                for (int mode : {2, 0}) {
                    pin(mode);
                    const Out one = fwd(mode == 0 ? ws_off : ws_on, 1u, true, row);
                    d_rows += p20w2_row_diff(one.y, 0u, full.y, row, N);
                    d_rows += (one.sg[0] != full.sg[row]) ? 1u : 0u;
                }
            }
            std::vector<uint32_t> m8_row0[3], m1[3];
            for (int mode = 0; mode < 3; ++mode) {
                pin(mode);
                m8_row0[mode] = fwd(mode == 0 ? ws_off : ws_on, 8u, true, 0u).y;
                m1[mode]      = fwd(mode == 0 ? ws_off : ws_on, 1u, true, 0u).y;
            }
            for (int mode = 0; mode < 3; ++mode) {
                d_rows += p20w2_row_diff(m1[mode], 0u, m8_row0[0], 0u, N);
                d_rows += p20w2_row_diff(m8_row0[mode], 0u, m1[0], 0u, N);
            }
        }

        // 5. determinism: 16 consecutive P20 runs on the persistent workspace == the reference.
        for (uint32_t M : {16u, 6u}) {
            pin(0);
            const Out ref = fwd(ws_off, M, false, 0u);
            pin(1);
            for (int rep = 0; rep < 16; ++rep) {
                const Out got = fwd(ws_on, M, false, 0u);
                d_det += p20w2_diff(got.y, ref.y) + p20w2_diff(got.sg, ref.sg);
            }
            done_bad += done_used(ws_on);
        }

        // 6. HipGraph: the 3 P20 launches captured once (persistent workspace, no memset inside), replayed with mutated `x`.
        for (uint32_t kM : {16u, 5u}) {
            pin(1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_shared_mlp(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(), d_y.dev_ptr(),
                                        true, ws_on.dev_ptr(), kM, 4u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const auto nx = rand_bf16(rng, static_cast<size_t>(kMmax) * K, 0.4 + 0.3 * double(rep));
                p20w2_upload_x(d_x, nx);
                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kMmax) * N * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto yg  = p20w2_bits(d_y, static_cast<size_t>(kM) * N, true);
                const auto sgg = dl<uint32_t>(d_sg.view(), kM);
                done_bad += done_used(ws_on);
                pin(0);
                const Out ref = fwd(ws_off, kM, true, 0u);
                pin(1);
                d_graph += p20w2_diff(yg, ref.y) + p20w2_diff(sgg, ref.sg);
            }
            p20w2_upload_x(d_x, xv); // restore the edge-case rows for the next shape
        }
    }
    p20w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(diff_sg == 0u);
    CHECK(diff_acc == 0u);
    CHECK(d_poison == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    CHECK(done_bad == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p20 > 0u);
    }
    std::printf("  ok   p20w2 shared_2k diff=%zu sg_diff=%zu acc_diff=%zu poison_diff=%zu rows_exact_diff=%zu determinism_diff=%zu "
                "graph_diff=%zu done_nonzero=%zu p20_launches=%zu count_mismatch=%zu\n",
                diff_y, diff_sg, diff_acc, d_poison, d_rows, d_det, d_graph, done_bad, n_p20, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// MoE helpers
// ------------------------------------------------------------------------------------------------------------
struct P20w2Moe {
    DeviceBuffer     d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView gv{}, uv{}, dv{};
};

// Random per-expert trellis / `suh` / `svh` (`mul24` gate / up / down).
inline void p20w2_make_moe(Rng& rng, P20w2Moe& mo, uint32_t E, uint32_t K, uint32_t I, uint32_t N, uint32_t kbg, uint32_t kbu,
                           uint32_t kbd) {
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
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kbg, kExl3CodebookMul24};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kbu, kExl3CodebookMul24};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kbd, kExl3CodebookMul24};
}

// Decode-style routing: `topk` DISTINCT experts per token; even tokens draw from a hot pool of `topk + 3` experts (so an expert spans
// several 4-pair dedup tiles), odd tokens from all E; slots `p % 11 == 10` dropped as -1, `p % 13 == 12` as E (out of range).
inline std::vector<int32_t> p20w2_decode_ids(Rng& rng, uint32_t M, uint32_t topk, uint32_t E) {
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk);
    std::vector<int32_t> pool(E);
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t ps = ((m & 1u) == 0u) ? std::min(E, topk + 3u) : E;
        for (uint32_t e = 0u; e < E; ++e) pool[e] = static_cast<int32_t>(e);
        for (uint32_t k = 0u; k < topk; ++k) { // partial Fisher-Yates over the first `ps` entries
            const uint32_t j = k + rng.u32() % (ps - k);
            std::swap(pool[k], pool[j]);
            const uint32_t p = m * topk + k;
            ids[p]           = pool[k];
            if ((p % 11u) == 10u) ids[p] = -1;
            if ((p % 13u) == 12u) ids[p] = static_cast<int32_t>(E);
        }
    }
    return ids;
}

inline std::vector<float> p20w2_wts(Rng& rng, size_t n, uint32_t topk) {
    std::vector<float> w(n);
    for (auto& v : w) v = static_cast<float>((0.5 + rng.uni()) / double(topk));
    return w;
}

// ------------------------------------------------------------------------------------------------------------
// (P20-2) MOE_W13_256T_P20 (dedup MoE w13)
// ------------------------------------------------------------------------------------------------------------
inline void p20w2_dedup(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t E, topk, K, I, N, kbg, kbu, kbd;
    };
    const Cfg cfgs[] = {
        {32u, 8u, 2048u, 512u, 2048u, 4u, 4u, 4u}, // Qwen4 1x (I = 512 -> 4 column blocks)
        {24u, 8u, 2048u, 256u, 2048u, 5u, 5u, 6u}, // TP = 2 (I = 256 -> 2 column blocks)
        {16u, 4u, 1024u, 256u, 1024u, 4u, 5u, 5u}, // mixed gate / up bits, K = 1024
        {40u, 8u, 2048u, 512u, 2048u, 6u, 6u, 4u},
    };
    constexpr uint32_t kMmax = 16u;
    const uint32_t     Ms[]  = {16u, 2u, 9u, 5u, 3u, 12u, 8u, 4u, 15u, 6u, 7u, 10u, 11u, 13u, 14u};
    size_t diff_y = 0u, d_rows = 0u, d_poison = 0u, d_det = 0u, d_graph = 0u, cnt_bad = 0u, n_p20 = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t E = cf.E, topk = cf.topk, K = cf.K, N = cf.N;
        P20w2Moe       mo;
        p20w2_make_moe(rng, mo, E, K, cf.I, N, cf.kbg, cf.kbu, cf.kbd);
        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, cf.I, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(kMmax) * N * 4u);
        const auto     xv       = rand_bf16(rng, static_cast<size_t>(kMmax) * K, 0.85);
        const auto     idv      = p20w2_decode_ids(rng, kMmax, topk, E);
        const auto     wtv      = p20w2_wts(rng, idv.size(), topk);
        DeviceBuffer   d_x = dup(xv), d_ids = dup(idv), d_wts = dup(wtv);

        // `i64`: `MAGNETO_EXL3_W4A8_MOE_I64` mode (1 = `int64` single pass, 0 = `int32` + overflow replay).
        auto pin = [&](int p20, int i64) {
            p20w2_reset_hooks();
            exl3_w4a8_set_preq_override_for_test(0);
            exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w10_override_for_test(1);
            exl3_w4a8_moe_set_dedup_w12_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(0);
            exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
            exl3_w4a8_moe_set_dedup_opt2_override_for_test(0);
            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
            exl3_w4a8_moe_set_i64_override_for_test(i64);
            exl3_w4a8_moe_set_w13_256t_p20_override_for_test(p20);
        };
        struct Out {
            std::vector<uint32_t> y;
            uint64_t              c = 0u, c10 = 0u;
        };
        // Forward over rows `row0 .. row0 + M - 1` (x / ids / wts shifted); `poison`: workspace 0x5A instead of 0.
        auto fwd = [&](uint32_t M, bool f32, uint32_t row0, bool poison) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), poison ? 0x5A : 0x00, ws_bytes));
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kMmax) * N * 4u));
            const uint64_t c0  = p20w2_count(Exl3W4A8P15Kernel::kMoeW13_256tP20);
            const uint64_t c10 = p20w2_count(Exl3W4A8P15Kernel::kDedupW10);
            launch_exl3_w4a8_moe_forward(st, p20w2_at(d_x, uint64_t(row0) * K * 2u), p20w2_at(d_ids, uint64_t(row0) * topk * 4u),
                                         p20w2_at(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(), d_ws.dev_ptr(),
                                         M, topk, f32, 4u);
            Out o;
            o.y   = p20w2_bits(d_y, static_cast<size_t>(M) * N, f32);
            o.c   = p20w2_count(Exl3W4A8P15Kernel::kMoeW13_256tP20) - c0;
            o.c10 = p20w2_count(Exl3W4A8P15Kernel::kDedupW10) - c10;
            return o;
        };

        // 1. bitwise 1 vs 0, every dedup M = 2..16, F32 + BF16, `int64` and `int32` + replay.
        for (int i64 = 1; i64 >= 0; --i64) {
            for (uint32_t M : Ms) {
                for (bool f32 : {true, false}) {
                    pin(0, i64);
                    const Out ref = fwd(M, f32, 0u, false);
                    pin(1, i64);
                    const Out    got = fwd(M, f32, 0u, false);
                    const size_t d   = p20w2_diff(got.y, ref.y);
                    if (d != 0u) {
                        std::fprintf(stderr, "  FAIL p20w2 dedup E=%u K=%u I=%u kb=%u/%u/%u i64=%d M=%u f32=%d diff=%zu\n", E, K, cf.I,
                                     cf.kbg, cf.kbu, cf.kbd, i64, M, f32 ? 1 : 0, d);
                    }
                    diff_y += d;
                    if (env_clean && (ref.c != 0u || got.c != 1u || ref.c10 != 1u || got.c10 != 1u)) {
                        std::fprintf(stderr, "  FAIL p20w2 dedup counters M=%u off=%llu on=%llu w10=%llu/%llu\n", M,
                                     static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                     static_cast<unsigned long long>(ref.c10), static_cast<unsigned long long>(got.c10));
                        ++cnt_bad;
                    }
                    n_p20 += static_cast<size_t>(got.c);
                }
            }
        }

        // 2. rows_exact: row r of every M = 2..16 (P20) == the M = 16 row r == an M = 1 call (SIMT route) on row r alone.
        {
            pin(1, 1);
            const Out full = fwd(kMmax, true, 0u, false);
            for (uint32_t M = 2u; M <= kMmax; ++M) {
                const Out part = fwd(M, true, 0u, false);
                for (uint32_t row = 0u; row < M; ++row) d_rows += p20w2_row_diff(part.y, row, full.y, row, N);
            }
            for (uint32_t row = 0u; row < kMmax; ++row) {
                const Out one = fwd(1u, true, row, false);
                d_rows += p20w2_row_diff(one.y, 0u, full.y, row, N);
            }
        }

        // 3. poisoned workspace (0x5A; `MOE_I64 = 1` memsets its header itself) == the clean reference.
        for (uint32_t M : {16u, 3u, 9u}) {
            pin(0, 1);
            const Out ref = fwd(M, true, 0u, false);
            pin(1, 1);
            const Out got = fwd(M, true, 0u, true);
            d_poison += p20w2_diff(got.y, ref.y);
        }

        // 4. determinism.
        {
            pin(0, 1);
            const Out ref = fwd(kMmax, false, 0u, false);
            pin(1, 1);
            for (int rep = 0; rep < 8; ++rep) d_det += p20w2_diff(fwd(kMmax, false, 0u, false).y, ref.y);
        }

        // 5. HipGraph: P20 forward captured once (M = 16, `int64`), replayed with mutated x / ids / wts in the SAME buffers.
        {
            constexpr uint32_t kM = kMmax;
            pin(1, 1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                         d_ws.dev_ptr(), kM, topk, true, 4u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    const auto nx   = rand_bf16(rng, static_cast<size_t>(kMmax) * K, 0.6 + 0.2 * double(rep));
                    const auto nids = p20w2_decode_ids(rng, kMmax, topk, E);
                    const auto nwts = p20w2_wts(rng, nids.size(), topk);
                    p20w2_upload_x(d_x, nx);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kMmax) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p20w2_bits(d_y, static_cast<size_t>(kM) * N, true);
                    pin(0, 1);
                    const Out ref = fwd(kM, true, 0u, false);
                    pin(1, 1);
                    d_graph += p20w2_diff(yg, ref.y);
                }
            }
        }
    }
    p20w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_poison == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p20 > 0u);
    }
    std::printf("  ok   p20w2 dedup_w13_256t diff=%zu rows_exact_diff=%zu poison_diff=%zu determinism_diff=%zu graph_diff=%zu "
                "p20_launches=%zu count_mismatch=%zu\n",
                diff_y, d_rows, d_poison, d_det, d_graph, n_p20, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P20-3) MOE_PF_MULTI_M_P20 (grouped prefill MoE, BM = 256)
// ------------------------------------------------------------------------------------------------------------
// Edge routing for `topk == 2`, E = 8: expert row counts 0, 77, 128, 200, 256, 385, 513 and the rest for expert 7, 20 slots of -1 and
// 21 of E (dropped), shuffled over the M * topk slots (`M * topk >= 1600`).
inline std::vector<int32_t> p20w2_edge_ids(Rng& rng, uint32_t M, uint32_t topk, uint32_t E) {
    const uint32_t       P        = M * topk;
    const uint32_t       counts[] = {0u, 77u, 128u, 200u, 256u, 385u, 513u};
    std::vector<int32_t> lab;
    lab.reserve(P);
    for (uint32_t e = 0u; e < 7u && e < E; ++e) {
        for (uint32_t i = 0u; i < counts[e]; ++i) lab.push_back(static_cast<int32_t>(e));
    }
    for (uint32_t i = 0u; i < 20u; ++i) lab.push_back(-1);
    for (uint32_t i = 0u; i < 21u; ++i) lab.push_back(static_cast<int32_t>(E));
    while (lab.size() < P) lab.push_back(static_cast<int32_t>(E - 1u));
    lab.resize(P);
    for (uint32_t i = P - 1u; i > 0u; --i) std::swap(lab[i], lab[rng.u32() % (i + 1u)]);
    return lab;
}

inline std::vector<int32_t> p20w2_rand_ids(Rng& rng, uint32_t M, uint32_t topk, uint32_t E) {
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk);
    for (size_t p = 0u; p < ids.size(); ++p) {
        ids[p] = static_cast<int32_t>(rng.u32() % E);
        if ((p % 17u) == 16u) ids[p] = -1;
    }
    return ids;
}

inline void p20w2_moe_pf(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t E, topk, K, I, N, kbg, kbu, kbd, M;
        bool     edge;
    };
    const Cfg cfgs[] = {
        {8u, 2u, 1024u, 256u, 1024u, 4u, 4u, 4u, 1100u, true},  // edge counts, generic `rot_quant`, 2 `kg` groups
        {8u, 2u, 2048u, 512u, 2048u, 4u, 5u, 6u, 1100u, true},  // edge counts, `rot_quant_2048_opt`, 4 `kg` groups
        {16u, 4u, 2048u, 256u, 2048u, 5u, 5u, 5u, 257u, false}, // random routing: every expert <= 128 rows (leftover tiles only)
        {16u, 4u, 1024u, 512u, 1024u, 6u, 6u, 4u, 100u, false},
    };
    size_t diff_y = 0u, d_graph = 0u, d_det = 0u, cnt_bad = 0u, n_p20 = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t E = cf.E, topk = cf.topk, K = cf.K, N = cf.N, Mx = cf.M;
        P20w2Moe       mo;
        p20w2_make_moe(rng, mo, E, K, cf.I, N, cf.kbg, cf.kbu, cf.kbd);
        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(Mx, topk, E, K, cf.I, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(Mx) * N * 4u);
        const auto     xv       = rand_bf16(rng, static_cast<size_t>(Mx) * K, 0.85);
        const auto     idv      = cf.edge ? p20w2_edge_ids(rng, Mx, topk, E) : p20w2_rand_ids(rng, Mx, topk, E);
        const auto     wtv      = p20w2_wts(rng, idv.size(), topk);
        DeviceBuffer   d_x = dup(xv), d_ids = dup(idv), d_wts = dup(wtv);

        // route: 0 = non-atomic `ypair` + combine (K >= N), 1 = `MOE_NOATOMIC = 0` (`int32` atomic + replay), 2 = `MOE_I64 = 1`.
        auto pin = [&](int p20, int p19, int route) {
            p20w2_reset_hooks();
            exl3_w4a8_moe_set_bm128_override_for_test(33);
            exl3_w4a8_moe_set_bm64_w14_override_for_test(0);
            exl3_w4a8_moe_set_moe_8w_override_for_test(1);
            exl3_w4a8_set_prefill_w8_override_for_test(1);
            exl3_w4a8_moe_set_bk32_override_for_test(1);
            exl3_w4a8_moe_set_w13_w9_override_for_test(1);
            exl3_w4a8_moe_set_noatomic_override_for_test(route == 1 ? 0 : 1);
            exl3_w4a8_moe_set_i64_override_for_test(route == 2 ? 1 : 3);
            exl3_w4a8_moe_set_moe_pf_p19_override_for_test(p19);
            exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(p20);
        };
        struct Out {
            std::vector<uint32_t> y;
            uint64_t              c = 0u, c8w = 0u;
        };
        auto fwd = [&](bool f32) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(Mx) * N * 4u));
            const uint64_t c0 = p20w2_count(Exl3W4A8P15Kernel::kMoePfMultiMP20);
            const uint64_t c1 = p20w2_count(Exl3W4A8P15Kernel::kMoeW2Bm128_8w);
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                         d_ws.dev_ptr(), Mx, topk, f32, 4u);
            Out o;
            o.y   = p20w2_bits(d_y, static_cast<size_t>(Mx) * N, f32);
            o.c   = p20w2_count(Exl3W4A8P15Kernel::kMoePfMultiMP20) - c0;
            o.c8w = p20w2_count(Exl3W4A8P15Kernel::kMoeW2Bm128_8w) - c1;
            return o;
        };

        // 1. bitwise 1 vs 0 for every route x `MOE_PF_P19` x output dtype.
        for (int route = 0; route < 3; ++route) {
            for (int p19 = 0; p19 < 2; ++p19) {
                for (bool f32 : {true, false}) {
                    pin(0, p19, route);
                    const Out ref = fwd(f32);
                    pin(1, p19, route);
                    const Out    got = fwd(f32);
                    const size_t d   = p20w2_diff(got.y, ref.y);
                    if (d != 0u) {
                        std::fprintf(stderr, "  FAIL p20w2 moe_pf E=%u K=%u I=%u M=%u route=%d p19=%d f32=%d diff=%zu\n", E, K, cf.I, Mx,
                                     route, p19, f32 ? 1 : 0, d);
                    }
                    diff_y += d;
                    const uint64_t want = (route == 1) ? 3u : 2u; // w13 + w2 (+ the `int32` replay pass)
                    if (env_clean && (ref.c != 0u || got.c != want || ref.c8w != 1u || got.c8w != 1u)) {
                        std::fprintf(stderr, "  FAIL p20w2 moe_pf counters route=%d off=%llu on=%llu (want %llu) w2_8w=%llu/%llu\n", route,
                                     static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                     static_cast<unsigned long long>(want), static_cast<unsigned long long>(ref.c8w),
                                     static_cast<unsigned long long>(got.c8w));
                        ++cnt_bad;
                    }
                    n_p20 += static_cast<size_t>(got.c);
                }
            }
        }

        // 2. determinism (default route).
        {
            pin(0, 1, 0);
            const Out ref = fwd(true);
            pin(1, 1, 0);
            for (int rep = 0; rep < 4; ++rep) d_det += p20w2_diff(fwd(true).y, ref.y);
        }

        // 3. HipGraph (default route, P20 = 1): one capture, replays with mutated x / ids / wts (new per-expert counts -> different BM = 256
        //    tiles behind the same fixed upper-bound grid) in the SAME buffers == eager P20 = 0.
        {
            pin(1, 1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                         d_ws.dev_ptr(), Mx, topk, true, 4u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    const auto nx   = rand_bf16(rng, static_cast<size_t>(Mx) * K, 0.6 + 0.1 * double(rep));
                    const auto nids = (cf.edge && rep != 1u) ? p20w2_edge_ids(rng, Mx, topk, E) : p20w2_rand_ids(rng, Mx, topk, E);
                    const auto nwts = p20w2_wts(rng, nids.size(), topk);
                    p20w2_upload_x(d_x, nx);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(Mx) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p20w2_bits(d_y, static_cast<size_t>(Mx) * N, true);
                    pin(0, 1, 0);
                    const Out ref = fwd(true);
                    pin(1, 1, 0);
                    d_graph += p20w2_diff(yg, ref.y);
                }
            }
        }
    }
    p20w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p20 > 0u);
    }
    std::printf("  ok   p20w2 moe_pf_multi_m diff=%zu determinism_diff=%zu graph_diff=%zu p20_launches=%zu count_mismatch=%zu\n", diff_y,
                d_det, d_graph, n_p20, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P20-4) DENSE_PF_LDS_B_P20
// ------------------------------------------------------------------------------------------------------------
inline void p20w2_dense_lds_b(Rng& rng, void* st, bool env_clean) {
    struct Cfg {
        uint32_t K, N, kb;
    };
    const Cfg cfgs[] = {
        {2048u, 2048u, 4u}, // one chunk (16 column blocks)
        {4096u, 1024u, 6u}, // one chunk
        {8192u, 256u, 8u},  // part = 1 MiB -> 128-column chunks: 2 chunks
        {8192u, 2048u, 4u}, // part = 8 MiB -> 1024-column chunks: 2 chunks
        {2048u, 384u, 5u},  // 3 column blocks (N not a power of two)
    };
    const uint32_t     Ms[]  = {64u, 129u, 200u, 513u};
    constexpr uint32_t M_max = 513u;
    size_t diff_y = 0u, d_recon = 0u, d_det = 0u, d_graph = 0u, d_big = 0u, cnt_bad = 0u, n_p20 = 0u;

    auto pin = [&](int p20) {
        p20w2_reset_hooks();
        exl3_w4a8_set_recon_i8_w16_override_for_test(1);
        exl3_w4a8_set_recon_i8_min_m_override_for_test(64);
        exl3_w4a8_set_dense_pf_p19_override_for_test(1);
        exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(p20);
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
            uint64_t              c = 0u, c19 = 0u;
        };
        // `preq` (workspace poisoned 0x5A first) + `dense_preq` into `d_y` (poisoned 0xA5).
        auto run = [&](uint32_t M, bool f32) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, /*need_sum_a=*/false);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
            const uint64_t c0  = p20w2_count(Exl3W4A8P15Kernel::kDensePfLdsBP20);
            const uint64_t c19 = p20w2_count(Exl3W4A8P15Kernel::kDenseI8GemmP19);
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
            Out o;
            o.y   = p20w2_bits(d_y, static_cast<size_t>(M) * N, f32);
            o.c   = p20w2_count(Exl3W4A8P15Kernel::kDensePfLdsBP20) - c0;
            o.c19 = p20w2_count(Exl3W4A8P15Kernel::kDenseI8GemmP19) - c19;
            return o;
        };

        // 1. bitwise 1 vs 0, F32 + BF16, tail-row M; counters.
        for (uint32_t M : Ms) {
            for (bool f32 : {true, false}) {
                pin(0);
                const Out ref = run(M, f32);
                pin(1);
                const Out    got = run(M, f32);
                const size_t d   = p20w2_diff(got.y, ref.y);
                if (d != 0u) {
                    std::fprintf(stderr, "  FAIL p20w2 dense_lds_b kb=%u K=%u N=%u M=%u f32=%d diff=%zu\n", cf.kb, K, N, M, f32 ? 1 : 0, d);
                }
                diff_y += d;
                if (env_clean && (ref.c != 0u || got.c != chunks || ref.c19 != chunks || got.c19 != chunks)) {
                    std::fprintf(stderr, "  FAIL p20w2 dense_lds_b counters K=%u N=%u M=%u off=%llu on=%llu p19=%llu/%llu (want %llu)\n", K,
                                 N, M, static_cast<unsigned long long>(ref.c), static_cast<unsigned long long>(got.c),
                                 static_cast<unsigned long long>(ref.c19), static_cast<unsigned long long>(got.c19),
                                 static_cast<unsigned long long>(chunks));
                    ++cnt_bad;
                }
                n_p20 += static_cast<size_t>(got.c);
            }
        }

        // 2. `launch_exl3_w4a8_dense_recon` with a 2-chunk scratch (where N allows): `dense_i8_gemm_p20` vs `dense_i8_gemm_p19`.
        {
            const uint64_t sbytes = uint64_t(K) * ((N >= 256u) ? (N / 2u - (N / 2u) % 128u) : N);
            if (sbytes >= uint64_t(K) * 128u) {
                DeviceBuffer d_sc = dalloc(sbytes);
                for (uint32_t M : {200u, 513u}) {
                    std::vector<uint32_t> yb[2];
                    for (int p20 = 0; p20 < 2; ++p20) {
                        pin(p20);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), d_sc.dev_ptr(), sbytes, M, true,
                                                     4u, false);
                        yb[p20] = p20w2_bits(d_y, static_cast<size_t>(M) * N, true);
                    }
                    d_recon += p20w2_diff(yb[1], yb[0]);
                }
            }
        }

        // 3. determinism.
        {
            pin(0);
            const Out ref = run(513u, false);
            pin(1);
            for (int rep = 0; rep < 4; ++rep) d_det += p20w2_diff(run(513u, false).y, ref.y);
        }

        // 4. HipGraph: `preq` + `dense_preq` (P20 = 1) captured once, replayed with mutated activations == eager P20 = 0.
        if (K == 2048u) {
            constexpr uint32_t kM = 200u;
            pin(1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), kM, K, false);
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), kM, false, 4u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    const auto nx = rand_bf16(rng, static_cast<size_t>(M_max) * K, 0.5 + 0.25 * double(rep));
                    p20w2_upload_x(d_x, nx);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p20w2_bits(d_y, static_cast<size_t>(kM) * N, false);
                    pin(0);
                    const Out ref = run(kM, false);
                    pin(1);
                    d_graph += p20w2_diff(yg, ref.y);
                }
            }
        }
    }

    // 5. M = 8192, K = N = 2048: 16 column blocks x 64 M-blocks x 8 waves = 4 x 2048 waves -> the P20 grid is padded off the stall band
    //    (and swizzled, M >= 512 && N >= 512): every tile still computed exactly once.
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
        for (int p20 = 0; p20 < 2; ++p20) {
            pin(p20);
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), kBigM, kBigK, false);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(kBigM) * kBigN * 4u));
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), kBigM, true, 4u, false);
            yb[p20] = p20w2_bits(d_y, static_cast<size_t>(kBigM) * kBigN, true);
        }
        d_big += p20w2_diff(yb[1], yb[0]);
    }

    p20w2_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_recon == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    CHECK(d_big == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p20 > 0u);
    }
    std::printf("  ok   p20w2 dense_lds_b diff=%zu recon_diff=%zu determinism_diff=%zu graph_diff=%zu m8192_diff=%zu p20_launches=%zu "
                "count_mismatch=%zu\n",
                diff_y, d_recon, d_det, d_graph, d_big, n_p20, cnt_bad);
}

[[maybe_unused]] void p20w2_exl3_test() {
    std::printf("[p20-w2] EXL3 W4A8: pre-quantized zero-spin shared MLP, 256-thread dedup w13, BM = 256 prefill MoE, LDS-B i8 GEMM "
                "(0-bit-diff)...\n");
    Rng         rng(20002);
    void* const st = gpu.st->native_handle();

    const P20w2HookGuard hook_guard{};
    p20w2_reset_hooks();
    const bool env_clean = p20w2_env_clean();

    p20w2_shared(rng, st, env_clean);
    p20w2_dedup(rng, st, env_clean);
    p20w2_moe_pf(rng, st, env_clean);
    p20w2_dense_lds_b(rng, st, env_clean);

    p20w2_reset_hooks();
    std::printf("[p20-w2] done\n");
}
