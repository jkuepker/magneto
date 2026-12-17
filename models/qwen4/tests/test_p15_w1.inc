// models/qwen4/tests/test_p15_w1.inc — Phase 15 [P15-W1] W4A8 megakernels (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG /
// `rand_*` helpers and the `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here), e.g. right after
// `#include "test_p14_w1.inc"`; then call `test_p15_w1_megakernels();` from `main()`. Defines:
//
//   void test_p15_w1_megakernels();
//
// Codebooks: `kExl3CodebookMul24` (cb 3) and `kExl3CodebookMul1` (cb 2; the "cb=0 / mul1" case of the plan -- codebook
// 0 is a silent no-op for every W4A8 launcher), k_bits 4 / 5 / 6, M = 1..16. Every reference is the pre-[P15-W1]
// unfused chain (`ATOMIC_SK = 0`, `BM16_FUSED = 0`, `SHARED_FUSED = 0`, `SHARED_MLP_FUSED = 0`, `DEDUP_FUSED = 0`).
// Workspaces: "persistent" = zeroed ONCE at allocation and never memset again (the `ATOMIC_SK = 2` / `MOE_I64 = 2 / 3`
// contract; `done[256]` / the MoE header must be all-zero after every call), "poisoned" = 0x5A-filled before EVERY
// call (the sanitized `ATOMIC_SK = 2` counters, and `ATOMIC_SK = 1` / `MOE_I64 = 1`).
// (A) `dense_bm16_fused` (+ in-kernel atomic Split-K under ATOMIC_SK = 2) for BM16_FUSED 1 / 2, Split-K heuristic /
//     1 / 4, F32 + BF16 outputs; `dense_bm16_multi_fused` (`launch_exl3_w4a8_dense_multi`, wmma_min_m = 2, M = 2..16)
//     vs the sequential unfused projections. Launch counters assert where the P15 kernels ran.
// (B) `launch_exl3_w4a8_shared_mlp` (`shared_mlp_small`, M <= 4; fallback chain M = 5..16) vs
//     `launch_exl3_w4a8_shared_gate_up` + `launch_exl3_w4a8_dense(mid, down)`: `y` F32 / BF16 + sigmoid gate bitwise,
//     I = 256 / 512, Split-K heuristic / 1 / 4.
// (C) `moe_dedup_w13_w2` (MOE_I64 1 poisoned, 2 / 3 persistent) vs the unfused dedup chain (MOE_I64 1, poisoned):
//     K = 1024 (one K-half) / 2048 (two), I = 256 / 512, few experts (multi-tile experts) + dropped (-1) ids, P <= 128.
// [P15-W1b]:
//   - Defaults: DEDUP_FUSED / BM16_FUSED default 0 (the fused kernels above are forced on via their overrides), the
//     new MULTI_FUSED (default 1) drives (A)-multi; default-route checks (env unset only) at the end of (A) / (C).
//   - (B) now expects the single launch for EVERY M <= 16 (`shared_mlp_med` for M = 5..16).
// [P15-W1c]: MULTI_FUSED 1 (default) = fused multi only for M <= 4, 2 = M <= 16 (checked in (A)-multi); (D) Ms = 1, 4, 5, 6,
//   7, 8, 9, 11, 16 and the BF16 `y_out_bf16` TP = 1 path (D2b): `ybf == f2bf_rne(y_acc0 + sg * y_ref)` bitwise, `y_acc` /
//   `dnv` untouched, rows >= M of `ybf` untouched, fallback (SHARED_ACC = 0) returns false without writing `ybf`.
//   - (D) `shared_mlp_med` + `launch_exl3_w4a8_shared_mlp_acc`: M = 1, 4, 5, 8, 9, 16, k_bits 4 / 5 / 6, codebooks 2 / 3,
//     I = 512 / 256 / 128: plain shared MLP (persistent / poisoned, Split-K heuristic / 1 / 3), acc TRUE path
//     (`y_acc = y_acc0 + sg * y_ref`, host reference with a `volatile` product = no FMA contraction) and the FALSE
//     fallback paths (SHARED_ACC = 0, `accum_scaled_y = false`, ATOMIC_SK = 1, SHARED_MLP_FUSED = 0): `dnv == y_ref`,
//     `y_acc` untouched. SHARED_FUSED is pinned to 0 so every fallback sigmoid is the bitwise `shared_prep_gu` one.
// [P16-W5]: (F1) `MAGNETO_EXL3_W4A8_DENSE_8W` (BM = 128 `dense_gemm`, 256 threads), (F2) `MAGNETO_EXL3_W4A8_MOE_8W` (grouped
//   `moe_wmma_w13_bm128` / `w2_bm128`, 256 threads; zero-`sum_a` w2 for `mul24`), (F3) `MAGNETO_EXL3_W4A8_DEDUP_OPT2` (SIMT dedup
//   w13 / w2 twins): every variant vs its legacy (flag = 0) kernel, bitwise on `y`, with launch-counter deltas asserted per run.
// [P16-W7]: MULTI_FUSED now defaults to 2 (the default-route check in (A)-multi expects the fused kernel for every M <= 16;
//   the explicit `MULTI_FUSED = 1` check keeps M <= 4); (F3) pins `DEDUP_WMMA_FUSED = 0` (it would bypass the SIMT chain for
//   `mul24`, M >= 5); (G1) zero-`sum_a` `rot_quant_2048_opt<false>` + swizzled `w13_bm128_8w` (bitwise vs legacy), (G2)
//   `MOE_NOATOMIC` 1 vs 0 (`rel_l2 < 1e-2`, dropped ids, fallbacks bitwise), (G3) `DEDUP_WMMA_FUSED` 1 vs 0 (bitwise).
// [P16-W8]: `DEDUP_WMMA_FUSED` now defaults to 0 ((G3) keeps testing explicit 1 vs 0 and asserts the default route never counts
//   `kDedupWmmaFused` and equals the explicit 0 run); (H1) `DEDUP_TILE4` 1 vs 0 (M = 5..8, incl. one expert split into several
//   <= 4-pair tiles, all `cnt == 1`, mixed `cnt` 1 / 2..4 / 5..8) + `DEDUP_CNT1` 1 vs 0 (both tile sizes, OPT2 0 / 1), (H2)
//   `ROTQ_CACHE` 1 vs 0 (multi-pair block slices, expert transitions, dropped ids), (H3) `PREFILL_W8` 1 vs 0 on the BM = 128
//   `dense_gemm<.., k8W>`, (H4) on `moe_wmma_w2_bm128_8w` (atomic / int64 / non-atomic `ypair` modes). All bitwise, with the
//   launch counters asserting that the intended kernels ran.
// [P16-W9]: (I1) `W13_W9` 1 vs 0 (swizzled `x` staging + ping-pong epilogue of `moe_wmma_w13_bm128_8w`) combined with `PREFILL_W8`
// 1 vs 0 (unpadded swizzled `[4]` weight staging of `moe_wmma_w2_bm128_8w`; the `dense_gemm` twin is covered by (H3)), `mul24` +
// `mul1`, M = 40 / 128 / 256 / 300, (I2) `HADQ_REG` 1 vs 0 single-target `launch_exl3_w4a8_dense` (K = 512 .. 4096, M = 1 / 8 / 17 /
// 128, zero / NaN / Inf rows, all-zero batch, `done` sentinel, whole-workspace compare), (I3) `HADQ_REG` multi-target
// `launch_exl3_w4a8_dense_multi` (count 2 / 3 / 4). All bitwise; launch counters `kHadqReg` / `kW13W9` asserted.
// [P16-W10]: (J1) `MOE_COMBINE_FUSED` 1 vs 0 (`launch_exl3_w4a8_moe_forward_fused`, F32 / BF16 out, F32 / BF16 shared, in-place TP = 2,
//   fallbacks), (J2) `ROTQ_W10` 1 vs 0 at M = 4096, (J3) `DEDUP_W10` 1 / 2 / 3 vs 0 at M = 1 / 4 / 8 / 16. All bitwise; `kMoeCombineFused`
//   / `kRotQW10` / `kDedupW10` counter deltas asserted.
// [P16-W11]: (K1) `PREFILL_W11` 1 / default vs 0 (`dense_gemm` 32-row ping-pong epilogue; M = 100 / 129 / 200 / 383, 16 x M = 1024
//   determinism), `ROTQ_W10` default 0, (K2) `DEDUP_W2_W11` 1 / 2 / 3 / default vs 0 (M = 1..8, I = 512 / 384, N = 2048 / 1024 / 384,
//   MOE_I64 1 / 3 / 0) + `rows_exact` vs sequential R = 1. All bitwise; `kPrefillW11` / `kDedupW2W11` counter deltas asserted.
// [P16-W12]: (J3) / (K2) now pin `DEDUP_W12 = 0` (W12 would take precedence over `dedup_w13_w10` / the legacy `dedup_w2` reference).
//   (L1) `DEDUP_W12` 1 / default vs 0 (`dedup_w13_w12` + `dedup_w2_w12`; M = 1..16, I = 512 / 384 / 640, N = 2048 / 1024 / 384 / 256,
//   4 routing patterns, DEDUP_CNT1 0 / 1, MOE_I64 1 / 3 / 0) + `rows_exact` vs sequential R = 1, (L2) `ROTQ_W12` x `COMBINE_W12`
//   {1, default, mixed} vs (0, 0) on the grouped non-atomic prefill route (M = 64 fallback / 70 / 128 / 256 / 383 / 1024, topk 8 / 6 / 3,
//   N = 1024 / 2048 / 384 / 128, ROTQ_CACHE 0 / 1, `-1` / `>= E` / whole-row-dropped ids, plain + fused forward with F32 / BF16 out and
//   F32 / BF16 shared, 16 x M = 1024 determinism). All bitwise; `kDedupW13W12` / `kDedupW2W12` / `kRotQW12` / `kCombineW12` asserted.
// [P16-W13]: (M1) `BM16_W13` 1 vs 0 (128-workgroup Split-K + rolling refill; single + multi-target bm16, fused / unfused, persistent /
//   poisoned, `rows_exact` vs M = 1), (M2) `SHARED_W13` 1 vs 0 (2-kernel gu -> down shared MLP, K = 2048, I = 256 / 512 / 1024, N = 1024 /
//   2048, M = 1..16, cb 2 / 3, plain / BF16 / `y_acc`, W12b <-> W13 alternation on one persistent workspace, `done[]` stays zero),
//   (M3) `DENSE_GEMM_W13` 1 / default vs 0 (BM = 128 8-wave GEMM, ragged M, 16 x M = 1024). All bitwise; `kBm16W13` / `kSharedW13` /
//   `kDenseGemmW13` counter deltas asserted. The (D) `med_1p` group pins `SHARED_W13 = 0` (it asserts the W12b kernels' counters).
// Every override touched here is reset to -1 at the end.

[[maybe_unused]] void test_p15_w1_megakernels() {
    std::printf("[p15-w1] EXL3 W4A8 megakernels: bm16 fused / multi fused, shared MLP, dedup w13+w2 (0-bit-diff)...\n");
    Rng         r(15001);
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
        exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_opt_override_for_test(-1);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
        exl3_w4a8_set_multi_fused_override_for_test(-1);
        exl3_w4a8_set_shared_acc_override_for_test(-1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(-1); // [P16-W1]
        exl3_w4a8_moe_set_rotq_opt_override_for_test(-1);     // [P16-W1]
        exl3_w4a8_moe_set_bk32_override_for_test(-1);         // [P16-W1]
        exl3_w4a8_set_dense_8w_override_for_test(-1);         // [P16-W5]
        exl3_w4a8_moe_set_moe_8w_override_for_test(-1);       // [P16-W5]
        exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1);   // [P16-W5]
        exl3_w4a8_moe_set_noatomic_override_for_test(-1);     // [P16-W7]
        exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1); // [P16-W7]
        exl3_w4a8_set_dedup_tile4_override_for_test(-1);          // [P16-W8]
        exl3_w4a8_moe_set_dedup_cnt1_override_for_test(-1);       // [P16-W8]
        exl3_w4a8_moe_set_rotq_cache_override_for_test(-1);       // [P16-W8]
        exl3_w4a8_set_prefill_w8_override_for_test(-1);           // [P16-W8]
        exl3_w4a8_set_hadq_reg_override_for_test(-1);             // [P16-W9]
        exl3_w4a8_moe_set_w13_w9_override_for_test(-1);           // [P16-W9]
        exl3_w4a8_moe_set_combine_fused_override_for_test(-1);    // [P16-W10]
        exl3_w4a8_moe_set_rotq_w10_override_for_test(-1);         // [P16-W10]
        exl3_w4a8_moe_set_dedup_w10_override_for_test(-1);        // [P16-W10]
        exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(-1);     // [P16-W11]
        exl3_w4a8_set_prefill_w11_override_for_test(-1);          // [P16-W11]
        exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);        // [P16-W12]
        exl3_w4a8_moe_set_rotq_w12_override_for_test(-1);         // [P16-W12]
        exl3_w4a8_moe_set_combine_w12_override_for_test(-1);      // [P16-W12]
        exl3_w4a8_set_bm16_w13_override_for_test(-1);             // [P16-W13]
        exl3_w4a8_set_shared_w13_override_for_test(-1);           // [P16-W13]
        exl3_w4a8_set_dense_gemm_w13_override_for_test(-1);       // [P16-W13]
    };
    // [P16-W1] RAII: every exit path (including a failing CHECK that returns / throws) restores the env / default routes.
    struct HookGuard {
        void (*fn)();
        ~HookGuard() { fn(); }
    };
    static void (*const s_reset_all)() = []() {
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
        exl3_w4a8_set_shared_mlp_fused_override_for_test(-1);
        exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
        exl3_w4a8_set_multi_fused_override_for_test(-1);
        exl3_w4a8_set_shared_acc_override_for_test(-1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(-1);
        exl3_w4a8_moe_set_rotq_opt_override_for_test(-1);
        exl3_w4a8_moe_set_bk32_override_for_test(-1);
        exl3_w4a8_set_dense_8w_override_for_test(-1);       // [P16-W5]
        exl3_w4a8_moe_set_moe_8w_override_for_test(-1);     // [P16-W5]
        exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1); // [P16-W5]
        exl3_w4a8_moe_set_noatomic_override_for_test(-1);   // [P16-W7]
        exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1); // [P16-W7]
        exl3_w4a8_set_dedup_tile4_override_for_test(-1);          // [P16-W8]
        exl3_w4a8_moe_set_dedup_cnt1_override_for_test(-1);       // [P16-W8]
        exl3_w4a8_moe_set_rotq_cache_override_for_test(-1);       // [P16-W8]
        exl3_w4a8_set_prefill_w8_override_for_test(-1);           // [P16-W8]
        exl3_w4a8_set_hadq_reg_override_for_test(-1);             // [P16-W9]
        exl3_w4a8_moe_set_w13_w9_override_for_test(-1);           // [P16-W9]
        exl3_w4a8_moe_set_combine_fused_override_for_test(-1);    // [P16-W10]
        exl3_w4a8_moe_set_rotq_w10_override_for_test(-1);         // [P16-W10]
        exl3_w4a8_moe_set_dedup_w10_override_for_test(-1);        // [P16-W10]
        exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(-1);     // [P16-W11]
        exl3_w4a8_set_prefill_w11_override_for_test(-1);          // [P16-W11]
        exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);        // [P16-W12]
        exl3_w4a8_moe_set_rotq_w12_override_for_test(-1);         // [P16-W12]
        exl3_w4a8_moe_set_combine_w12_override_for_test(-1);      // [P16-W12]
        exl3_w4a8_set_bm16_w13_override_for_test(-1);             // [P16-W13]
        exl3_w4a8_set_shared_w13_override_for_test(-1);           // [P16-W13]
        exl3_w4a8_set_dense_gemm_w13_override_for_test(-1);       // [P16-W13]
    };
    const HookGuard hook_guard{s_reset_all};
    reset_hooks();
    // [P15-W1b] default-route assertions only when the knob (and the ATOMIC_SK / BM16_PF it depends on) is not set.
    auto env_unset = [](const char* name) {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0';
    };
    const bool defaults_clean = env_unset("MAGNETO_EXL3_W4A8_ATOMIC_SK") && env_unset("MAGNETO_EXL3_W4A8_BM16_PF") &&
                                env_unset("MAGNETO_EXL3_W4A8_SK") && env_unset("MAGNETO_EXL3_W4A8_MULTI");

    auto p15_count = [](Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); };
    // `done[256]` = the first 1024 B of a dense / shared workspace: all-zero between launches on a persistent workspace.
    auto done_nonzero = [&](const DeviceBuffer& ws) -> size_t {
        sync();
        const auto d = dl<uint32_t>(ws.view(), 256u);
        size_t     n = 0u;
        for (uint32_t v : d) n += (v != 0u) ? 1u : 0u;
        return n;
    };
    auto poison = [&](const DeviceBuffer& ws, uint64_t bytes) { CHECK_OK(gpu.st->memset_async(ws.view(), 0x5A, bytes)); };
    auto diff_u32 = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        size_t d = (a.size() == b.size()) ? 0u : 1u;
        for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
        return d;
    };
    // Output download as raw bits (F32 words or BF16 halves widened).
    auto dl_bits = [&](const DeviceBuffer& y, size_t n, bool f32) {
        sync();
        if (f32) return dl<uint32_t>(y.view(), n);
        const auto           b = dl<uint16_t>(y.view(), n);
        std::vector<uint32_t> o(b.begin(), b.end());
        return o;
    };

    // ------------------------------------------------------------------------------------------------------------
    // (A) Fused dense `bm16` (single + multi-target)
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24},
                    {4u, kExl3CodebookMul1},  {5u, kExl3CodebookMul1},  {6u, kExl3CodebookMul1}};
        // Heuristic SK: (2048, 2048) -> 4, (2048, 512) -> 16, (1024, 1280) -> 7 (all > 1).
        const std::pair<uint32_t, uint32_t> shapes[] = {{2048u, 2048u}, {2048u, 512u}, {1024u, 1280u}};
        constexpr uint32_t                  M_max    = 16u;
        enum Variant { kPersist2, kPoison2, kPoison1 };

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t K = sh.first, N = sh.second;
                const auto     tr  = rand_trellis(r, K, N, cf.kb);
                const auto     suh = rand_f16_signs(r, K);
                const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                const auto     x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

                DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                DeviceBuffer   d_wsp = dalloc(ws_bytes); // persistent: zeroed once here
                DeviceBuffer   d_wsr = dalloc(ws_bytes); // poisoned before every call
                DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);

                auto run = [&](const DeviceBuffer& ws, uint32_t M, bool f32) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), ws.dev_ptr(), M, f32, 4u, false);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                };

                // Reference: unfused `had_quant` + SIMT / `dense_bm16` + separate `sk_reduce`, heuristic SK.
                reset_hooks();
                exl3_w4a8_set_atomic_sk_override_for_test(0);
                exl3_w4a8_set_bm16_fused_override_for_test(0);
                std::vector<std::vector<uint32_t>> ref(M_max + 1u);
                for (uint32_t M = 1u; M <= M_max; ++M) {
                    poison(d_wsr, ws_bytes);
                    ref[M] = run(d_wsr, M, true);
                }
                poison(d_wsr, ws_bytes);
                const auto ref_b8 = run(d_wsr, 8u, false);

                size_t d_out = 0u, d_bf = 0u, dirty = 0u, cnt_bad = 0u, atomic_runs = 0u;
                for (int skf : {0, 1, 4}) {
                    for (int fmode : {1, 2}) {
                        for (Variant v : {kPersist2, kPoison2, kPoison1}) {
                            reset_hooks();
                            exl3_w4a8_set_sk_override_for_test(skf);
                            exl3_w4a8_set_bm16_fused_override_for_test(fmode);
                            exl3_w4a8_set_atomic_sk_override_for_test(v == kPoison1 ? 1 : 2);
                            const DeviceBuffer& ws = (v == kPersist2) ? d_wsp : d_wsr;
                            for (uint32_t M = 1u; M <= M_max; ++M) {
                                if (v != kPersist2) poison(d_wsr, ws_bytes);
                                const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kBm16FusedAtomic);
                                const auto     y  = run(ws, M, true);
                                const uint64_t dc = p15_count(Exl3W4A8P15Kernel::kBm16FusedAtomic) - c0;
                                // Fused route: BM16_FUSED 2 = every M, 1 = M >= wmma_min_m (4); in-kernel atomic
                                // reduce iff ATOMIC_SK = 2 and SK > 1 (forced 1 -> SK = 1, every heuristic SK > 1).
                                const bool route  = (fmode == 2) || (M >= 4u);
                                const bool expect = route && skf != 1 && v != kPoison1;
                                if (dc != (expect ? 1u : 0u)) ++cnt_bad;
                                atomic_runs += static_cast<size_t>(dc);
                                const size_t d = diff_u32(y, ref[M]);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p15w1 bm16_fused kb=%u cb=%u K=%u N=%u sk=%d fmode=%d var=%d M=%u "
                                                 "diff=%zu\n",
                                                 cf.kb, cf.cb, K, N, skf, fmode, static_cast<int>(v), M, d);
                                }
                                d_out += d;
                                if (v == kPersist2) dirty += done_nonzero(d_wsp);
                            }
                            if (v != kPersist2) poison(d_wsr, ws_bytes);
                            d_bf += diff_u32(run(ws, 8u, false), ref_b8);
                            if (v == kPersist2) dirty += done_nonzero(d_wsp);
                        }
                    }
                }
                reset_hooks();
                // [P15-W1b] default route (BM16_FUSED unset -> 0): `had_quant` + `dense_bm16`, no fused launch.
                if (defaults_clean && env_unset("MAGNETO_EXL3_W4A8_BM16_FUSED")) {
                    poison(d_wsr, ws_bytes);
                    const uint64_t f0 = exl3_w4a8_fused_launch_count_for_test();
                    const uint64_t a0 = p15_count(Exl3W4A8P15Kernel::kBm16FusedAtomic);
                    const auto     y8 = run(d_wsr, 8u, true);
                    CHECK(exl3_w4a8_fused_launch_count_for_test() == f0);
                    CHECK(p15_count(Exl3W4A8P15Kernel::kBm16FusedAtomic) == a0);
                    CHECK(diff_u32(y8, ref[8]) == 0u);
                }
                CHECK(d_out == 0u);
                CHECK(d_bf == 0u);
                CHECK(dirty == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(atomic_runs > 0u);
                std::printf("  ok   p15w1 bm16_fused kb=%u cb=%u K=%u N=%u diff=%zu bf16=%zu done_dirty=%zu "
                            "atomic_launches=%zu count_mismatch=%zu\n",
                            cf.kb, cf.cb, K, N, d_out, d_bf, dirty, atomic_runs, cnt_bad);
            }
        }

        // Multi-target: 2 / 3 projections of different N (target 1 writes BF16), K = 2048, M = 2..16 (wmma_min_m = 2).
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } mcfgs[] = {{4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul1}, {6u, kExl3CodebookMul24}, {6u, kExl3CodebookMul1}};
        const std::vector<std::vector<uint32_t>> n_sets = {{2048u, 512u}, {1024u, 512u, 256u}};
        constexpr uint32_t                       Km     = 2048u;
        for (const auto& cf : mcfgs) {
            for (const auto& ns : n_sets) {
                const uint32_t count = static_cast<uint32_t>(ns.size());
                uint32_t       max_n = 0u;
                for (uint32_t n : ns) max_n = std::max(max_n, n);
                const auto   x   = rand_bf16(r, static_cast<size_t>(M_max) * Km, 0.7);
                DeviceBuffer d_x = dup(x);
                std::vector<DeviceBuffer>        d_tr, d_suh, d_svh, d_y;
                std::vector<Exl3W4A8MultiTarget> tg(count);
                for (uint32_t t = 0u; t < count; ++t) {
                    d_tr.push_back(dup(rand_trellis(r, Km, ns[t], cf.kb)));
                    d_suh.push_back(dup(rand_f16_signs(r, Km)));
                    d_svh.push_back(dup(rand_f16_scales(r, ns[t], 0.04, 0.16)));
                    d_y.push_back(dalloc(uint64_t(M_max) * ns[t] * 4u));
                }
                for (uint32_t t = 0u; t < count; ++t) {
                    tg[t].w = Exl3LinearView{d_tr[t].dev_ptr(), d_suh[t].dev_ptr(), d_svh[t].dev_ptr(), Km, ns[t], cf.kb,
                                             cf.cb};
                    tg[t].y_out      = d_y[t].dev_ptr();
                    tg[t].out_is_f32 = (t != 1u);
                }
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, Km, max_n);
                DeviceBuffer   d_wsp    = dalloc(ws_bytes);
                DeviceBuffer   d_wsr    = dalloc(ws_bytes);

                auto run = [&](const DeviceBuffer& ws, uint32_t M) {
                    for (uint32_t t = 0u; t < count; ++t) {
                        CHECK_OK(gpu.st->memset_async(d_y[t].view(), 0xA5, uint64_t(M_max) * ns[t] * 4u));
                    }
                    launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tg.data(), count, ws.dev_ptr(), M, 2u, false);
                    std::vector<uint32_t> all;
                    for (uint32_t t = 0u; t < count; ++t) {
                        const auto o = dl_bits(d_y[t], static_cast<size_t>(M) * ns[t], tg[t].out_is_f32);
                        all.insert(all.end(), o.begin(), o.end());
                    }
                    return all;
                };

                reset_hooks();
                exl3_w4a8_set_multi_override_for_test(0);
                exl3_w4a8_set_atomic_sk_override_for_test(0);
                exl3_w4a8_set_bm16_fused_override_for_test(0);
                std::vector<std::vector<uint32_t>> ref(M_max + 1u);
                for (uint32_t M = 2u; M <= M_max; ++M) {
                    poison(d_wsr, ws_bytes);
                    ref[M] = run(d_wsr, M);
                }

                size_t d_out = 0u, dirty = 0u, cnt_bad = 0u, fused_runs = 0u;
                for (int skf : {0, 1, 4}) {
                    for (Variant v : {kPersist2, kPoison2, kPoison1}) {
                        reset_hooks();
                        exl3_w4a8_set_sk_override_for_test(skf);
                        exl3_w4a8_set_multi_override_for_test(1);
                        // [P15-W1b/c] the multi fused kernel follows MULTI_FUSED only (BM16_FUSED pinned off); mode 2
                        // = every M <= 16 (mode 1, the default, is M <= 4: checked below).
                        exl3_w4a8_set_multi_fused_override_for_test(2);
                        exl3_w4a8_set_bm16_fused_override_for_test(0);
                        exl3_w4a8_set_atomic_sk_override_for_test(v == kPoison1 ? 1 : 2);
                        const DeviceBuffer& ws = (v == kPersist2) ? d_wsp : d_wsr;
                        for (uint32_t M = 2u; M <= M_max; ++M) {
                            if (v != kPersist2) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kMultiFused);
                            const auto     y  = run(ws, M);
                            const uint64_t dc = p15_count(Exl3W4A8P15Kernel::kMultiFused) - c0;
                            // SK > 1 (heuristic 4 / 5, forced 4) needs ATOMIC_SK = 2; SK = 1 fuses in every mode.
                            const bool expect = (v != kPoison1) || (skf == 1);
                            if (dc != (expect ? 1u : 0u)) ++cnt_bad;
                            fused_runs += static_cast<size_t>(dc);
                            const size_t d = diff_u32(y, ref[M]);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p15w1 multi_fused kb=%u cb=%u count=%u sk=%d var=%d M=%u diff=%zu\n",
                                             cf.kb, cf.cb, count, skf, static_cast<int>(v), M, d);
                            }
                            d_out += d;
                            if (v == kPersist2) dirty += done_nonzero(d_wsp);
                        }
                    }
                }
                // [P15-W1b] MULTI_FUSED = 0 (BM16_FUSED = 1 must NOT re-enable it): the 2-launch multi chain. ATOMIC_SK
                // = 2 (sanitized counters on the poisoned ws) so the heuristic SK > 1 would otherwise take the fused kernel.
                reset_hooks();
                exl3_w4a8_set_multi_fused_override_for_test(0);
                exl3_w4a8_set_bm16_fused_override_for_test(1);
                exl3_w4a8_set_atomic_sk_override_for_test(2);
                for (uint32_t M : {2u, 8u, 16u}) {
                    poison(d_wsr, ws_bytes);
                    const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kMultiFused);
                    const auto     y  = run(d_wsr, M);
                    if (p15_count(Exl3W4A8P15Kernel::kMultiFused) != c0) ++cnt_bad;
                    d_out += diff_u32(y, ref[M]);
                }
                // [P15-W1c] MULTI_FUSED = 1 (the default value): the fused kernel only for M <= 4; M >= 5 runs the
                // 2-launch chain (no fused count), every M 0-bit-diff.
                reset_hooks();
                exl3_w4a8_set_multi_fused_override_for_test(1);
                exl3_w4a8_set_bm16_fused_override_for_test(0);
                exl3_w4a8_set_atomic_sk_override_for_test(2);
                for (uint32_t M : {2u, 3u, 4u, 5u, 8u, 16u}) {
                    poison(d_wsr, ws_bytes);
                    const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kMultiFused);
                    const auto     y  = run(d_wsr, M);
                    if (p15_count(Exl3W4A8P15Kernel::kMultiFused) - c0 != ((M <= 4u) ? 1u : 0u)) ++cnt_bad;
                    d_out += diff_u32(y, ref[M]);
                }
                // [P15-W1b/c] default route (MULTI_FUSED / BM16_FUSED unset): [P16-W7] MULTI_FUSED defaults to 2 -> fused for
                // EVERY M <= 16 (was M <= 4 only), persistent ws.
                reset_hooks();
                if (defaults_clean && env_unset("MAGNETO_EXL3_W4A8_MULTI_FUSED")) {
                    for (uint32_t M : {2u, 4u, 5u, 8u, 16u}) {
                        const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kMultiFused);
                        const auto     y  = run(d_wsp, M);
                        if (p15_count(Exl3W4A8P15Kernel::kMultiFused) - c0 != 1u) ++cnt_bad;
                        d_out += diff_u32(y, ref[M]);
                        dirty += done_nonzero(d_wsp);
                    }
                }
                CHECK(d_out == 0u);
                CHECK(dirty == 0u);
                CHECK(cnt_bad == 0u);
                std::printf("  ok   p15w1 multi_fused kb=%u cb=%u count=%u diff=%zu done_dirty=%zu fused_launches=%zu "
                            "count_mismatch=%zu\n",
                            cf.kb, cf.cb, count, d_out, dirty, fused_runs, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (B) Single-launch shared expert MLP
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb13, kbd;
            uint8_t  cb;
        } cfgs[] = {{4u, 4u, kExl3CodebookMul24}, {5u, 6u, kExl3CodebookMul24}, {6u, 4u, kExl3CodebookMul24},
                    {4u, 5u, kExl3CodebookMul1},  {5u, 5u, kExl3CodebookMul1},  {6u, 6u, kExl3CodebookMul1}};
        const struct {
            uint32_t K, I, N;
        } shapes[] = {{2048u, 512u, 2048u}, {2048u, 256u, 1024u}, {1024u, 512u, 512u}};
        constexpr uint32_t M_max = 16u;
        enum Variant { kPersist2, kPoison2, kPoison1, kPersistOff };

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t K = sh.K, I = sh.I, N = sh.N;
                const auto     tg = rand_trellis(r, K, I, cf.kb13), tu = rand_trellis(r, K, I, cf.kb13);
                const auto     td = rand_trellis(r, I, N, cf.kbd);
                const auto     gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K), ds = rand_f16_signs(r, I);
                const auto     gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
                const auto     dv = rand_f16_scales(r, N, 0.04, 0.16);
                const auto     x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                const auto     gi = rand_bf16(r, K, 0.05);

                DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td), d_gs = dup(gs), d_us = dup(us),
                             d_ds = dup(ds), d_gv = dup(gv), d_uv = dup(uv), d_dv = dup(dv), d_x = dup(x),
                             d_gi = dup(gi);
                Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, cf.kb13, cf.cb};
                Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, cf.kb13, cf.cb};
                Exl3LinearView dw{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), I, N, cf.kbd, cf.cb};

                const uint64_t ws_bytes = exl3_w4a8_shared_mlp_ws_bytes(M_max, K, I, N);
                DeviceBuffer   d_wsp = dalloc(ws_bytes), d_wsr = dalloc(ws_bytes);
                DeviceBuffer   d_mid = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);
                DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);

                auto run = [&](const DeviceBuffer& ws, uint32_t M, bool f32) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    CHECK_OK(gpu.st->memset_async(d_sg.view(), 0xA5, uint64_t(M_max) * 4u));
                    CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                    launch_exl3_w4a8_shared_mlp(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                d_sg.dev_ptr(), d_y.dev_ptr(), f32, ws.dev_ptr(), M, 4u);
                    auto out = dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                    const auto sg = dl<uint32_t>(d_sg.view(), M);
                    out.insert(out.end(), sg.begin(), sg.end());
                    return out;
                };

                // Reference: the fully unfused chain (SK heuristic; the fused results must not depend on SK).
                reset_hooks();
                exl3_w4a8_set_shared_mlp_fused_override_for_test(0);
                exl3_w4a8_set_atomic_sk_override_for_test(0);
                exl3_w4a8_set_shared_fused_override_for_test(0);
                exl3_w4a8_set_bm16_fused_override_for_test(0);
                std::vector<std::vector<uint32_t>> ref(M_max + 1u);
                for (uint32_t M = 1u; M <= M_max; ++M) {
                    poison(d_wsr, ws_bytes);
                    ref[M] = run(d_wsr, M, true);
                }
                poison(d_wsr, ws_bytes);
                const auto ref_b3 = run(d_wsr, 3u, false);

                size_t d_out = 0u, d_bf = 0u, dirty = 0u, cnt_bad = 0u, fused_runs = 0u;
                for (int skf : {0, 1, 4}) {
                    for (Variant v : {kPersist2, kPoison2, kPoison1, kPersistOff}) {
                        reset_hooks();
                        exl3_w4a8_set_sk_override_for_test(skf);
                        exl3_w4a8_set_atomic_sk_override_for_test(v == kPoison1 ? 1 : 2);
                        exl3_w4a8_set_shared_mlp_fused_override_for_test(v == kPersistOff ? 0 : 1);
                        // The M = 5..16 fallback's sigmoid gate then comes from the reference's own `shared_prep_gu`
                        // (the `shared_gu_fused` sigmoid is only tolerance-checked against it in [P13-W1]); the fused
                        // sigmoid (textually the `shared_gu_sk` / `shared_prep_gu` dot) is compared bitwise.
                        exl3_w4a8_set_shared_fused_override_for_test(0);
                        const bool          persist = (v == kPersist2 || v == kPersistOff);
                        const DeviceBuffer& ws      = persist ? d_wsp : d_wsr;
                        for (uint32_t M = 1u; M <= M_max; ++M) {
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedMlpFused);
                            const uint64_t c1 = p15_count(Exl3W4A8P15Kernel::kSharedMlpMed);
                            const auto     y  = run(ws, M, true);
                            const uint64_t dc = p15_count(Exl3W4A8P15Kernel::kSharedMlpFused) - c0;
                            const uint64_t dm = p15_count(Exl3W4A8P15Kernel::kSharedMlpMed) - c1;
                            // [P15-W1b] single launch for every M <= 16 (`shared_mlp_med` for M = 5..16).
                            const bool     expect = (v == kPersist2 || v == kPoison2);
                            if (dc != (expect ? 1u : 0u)) ++cnt_bad;
                            if (dm != ((expect && M > 4u) ? 1u : 0u)) ++cnt_bad;
                            fused_runs += static_cast<size_t>(dc);
                            const size_t d = diff_u32(y, ref[M]);
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p15w1 shared_mlp kb=%u/%u cb=%u K=%u I=%u N=%u sk=%d var=%d M=%u "
                                             "diff=%zu\n",
                                             cf.kb13, cf.kbd, cf.cb, K, I, N, skf, static_cast<int>(v), M, d);
                            }
                            d_out += d;
                            if (persist) dirty += done_nonzero(d_wsp);
                        }
                        if (!persist) poison(d_wsr, ws_bytes);
                        d_bf += diff_u32(run(ws, 3u, false), ref_b3);
                        if (persist) dirty += done_nonzero(d_wsp);
                    }
                }
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_bf == 0u);
                CHECK(dirty == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(fused_runs > 0u);
                std::printf("  ok   p15w1 shared_mlp kb=%u/%u cb=%u K=%u I=%u N=%u diff=%zu bf16=%zu done_dirty=%zu "
                            "fused_launches=%zu count_mismatch=%zu\n",
                            cf.kb13, cf.kbd, cf.cb, K, I, N, d_out, d_bf, dirty, fused_runs, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (C) Single-launch dedup routed MoE (w13 + w2)
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cb;
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{kExl3CodebookMul1, 4u, 4u, 4u},  {kExl3CodebookMul1, 5u, 6u, 4u}, {kExl3CodebookMul1, 6u, 6u, 5u},
                    {kExl3CodebookMul24, 6u, 6u, 6u}, {kExl3CodebookMul24, 4u, 5u, 6u}, {kExl3CodebookMul24, 5u, 5u, 5u}};
        const struct {
            uint32_t E, topk, K, I, N;
        } shapes[] = {
            {16u, 4u, 2048u, 512u, 512u}, // two K-halves, I = 512 (4 strips)
            {6u, 4u, 1024u, 256u, 1024u}, // one K-half, few experts -> experts split into several 4-pair tiles
            {32u, 8u, 2048u, 256u, 768u}, // P = 128 at M = 16, odd column-block count (6) for the NS = 2 split
        };
        constexpr uint32_t M_max = 16u;

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t E = sh.E, topk = sh.topk, K = sh.K, I = sh.I, N = sh.N;
                const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
                const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
                const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);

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
                const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                std::vector<int32_t> ids(M_max * topk);
                std::vector<float>   wts(M_max * topk);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint32_t p = m * topk + k;
                        ids[p]           = ((p % 11u) == 10u) ? -1 : static_cast<int32_t>((m * 3u + k * 5u) % E);
                        wts[p]           = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                    }
                }
                DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
                DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
                DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
                DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
                Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, cf.cb};
                Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, cf.cb};
                Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, cf.cb};
                const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
                DeviceBuffer     d_wsp    = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 2 / 3)
                DeviceBuffer     d_wsr    = dalloc(ws_bytes); // poisoned before every call
                DeviceBuffer     d_y      = dalloc(uint64_t(M_max) * N * 4u);
                // [P14b] fixed header: done[256] | counts[max(E, 2)] (256 B aligned) | acc_i64[64][N].
                const uint64_t hdr_bytes = 1024u + ((4ull * std::max(E, 2u) + 255ull) & ~255ull) + 8ull * 64u * N;

                auto fwd = [&](const DeviceBuffer& ws, uint32_t M) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                 d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                };
                auto hdr_nonzero = [&]() -> size_t {
                    sync();
                    const auto h = dl<uint32_t>(d_wsp.view(), static_cast<size_t>(hdr_bytes / 4u));
                    size_t     n = 0u;
                    for (uint32_t v : h) n += (v != 0u) ? 1u : 0u;
                    return n;
                };

                // Reference: unfused dedup chain (PREQ 0 SIMT tiles; M = 1 -> SIMT path), MOE_I64 = 1, poisoned.
                reset_hooks();
                exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                exl3_w4a8_set_preq_override_for_test(0);
                exl3_w4a8_moe_set_i64_override_for_test(1);
                std::vector<std::vector<uint32_t>> ref(M_max + 1u);
                for (uint32_t M = 1u; M <= M_max; ++M) {
                    poison(d_wsr, ws_bytes);
                    ref[M] = fwd(d_wsr, M);
                }
                // Cross-check the reference against the preq + WMMA dedup chain (all unfused chains are 0-bit-diff).
                size_t d_xref = 0u;
                exl3_w4a8_set_preq_override_for_test(1);
                for (uint32_t M : {4u, 16u}) {
                    poison(d_wsr, ws_bytes);
                    d_xref += diff_u32(fwd(d_wsr, M), ref[M]);
                }

                size_t d_out = 0u, dirty = 0u, cnt_bad = 0u, fused_runs = 0u;
                const struct {
                    int  i64;
                    bool persist;
                } runs[] = {{1, false}, {2, true}, {3, true}, {0, false}};
                for (uint32_t round = 0u; round < 2u; ++round) {
                    for (const auto& rc : runs) {
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_fused_override_for_test(1); // [P15-W1b] opt-in (default 0)
                        exl3_w4a8_moe_set_i64_override_for_test(rc.i64);
                        for (uint32_t M = 1u; M <= M_max; ++M) {
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kDedupW13W2);
                            const auto     y  = fwd(rc.persist ? d_wsp : d_wsr, M);
                            const uint64_t dc = p15_count(Exl3W4A8P15Kernel::kDedupW13W2) - c0;
                            const bool     expect = M >= 2u && rc.i64 != 0; // dedup range, `int64` accumulation
                            if (dc != (expect ? 1u : 0u)) ++cnt_bad;
                            fused_runs += static_cast<size_t>(dc);
                            const size_t d = diff_u32(y, ref[M]);
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p15w1 dedup_w13_w2 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u i64=%d "
                                             "round=%u M=%u diff=%zu\n",
                                             cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, rc.i64, round, M, d);
                            }
                            d_out += d;
                            if (rc.persist) dirty += hdr_nonzero();
                        }
                    }
                }
                reset_hooks();
                // [P15-W1b] default route (DEDUP_FUSED unset -> 0): the unfused dedup chain, no `dedup_w13_w2` launch.
                if (env_unset("MAGNETO_EXL3_W4A8_DEDUP_FUSED")) {
                    exl3_w4a8_moe_set_i64_override_for_test(1); // poisoned workspace -> explicit header memset
                    for (uint32_t M : {2u, 8u, 16u}) {
                        poison(d_wsr, ws_bytes);
                        const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kDedupW13W2);
                        const auto     y  = fwd(d_wsr, M);
                        if (p15_count(Exl3W4A8P15Kernel::kDedupW13W2) != c0) ++cnt_bad;
                        d_out += diff_u32(y, ref[M]);
                    }
                    reset_hooks();
                }
                CHECK(d_xref == 0u);
                CHECK(d_out == 0u);
                CHECK(dirty == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(fused_runs > 0u);
                std::printf("  ok   p15w1 dedup_w13_w2 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u diff=%zu xref=%zu "
                            "hdr_dirty=%zu fused_launches=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, d_out, d_xref, dirty, fused_runs, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (D) [P15-W1b] `shared_mlp_med` (M = 5..16) + `launch_exl3_w4a8_shared_mlp_acc` (true / false-fallback paths)
    // ------------------------------------------------------------------------------------------------------------
    {
        const uint8_t  cbs[] = {kExl3CodebookMul1, kExl3CodebookMul24};
        const uint32_t kbs[] = {4u, 5u, 6u};
        const struct {
            uint32_t K, I, N;
        } shapes[] = {{2048u, 512u, 2048u}, {1024u, 256u, 1536u}, {512u, 128u, 1024u}};
        const uint32_t     Ms[]        = {1u, 4u, 5u, 6u, 7u, 8u, 9u, 11u, 16u};
        constexpr uint32_t M_max       = 16u;
        constexpr uint32_t kPoisonWord = 0xA5A5A5A5u;
        constexpr uint32_t kPoisonHalf = 0xA5A5u;

        for (uint8_t cb : cbs) {
            for (uint32_t kb : kbs) {
                for (const auto& sh : shapes) {
                    const uint32_t K = sh.K, I = sh.I, N = sh.N;
                    const uint32_t kbd = (kb == 6u) ? 4u : (kb + 1u); // down k_bits differs from gate / up
                    const auto     tg  = rand_trellis(r, K, I, kb), tu = rand_trellis(r, K, I, kb);
                    const auto     td  = rand_trellis(r, I, N, kbd);
                    const auto     gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K), ds = rand_f16_signs(r, I);
                    const auto     gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
                    const auto     dv = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto     x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                    const auto     gi = rand_bf16(r, K, 0.05);
                    std::vector<float>    acc0(static_cast<size_t>(M_max) * N);
                    std::vector<uint32_t> acc0_bits(acc0.size());
                    for (size_t i = 0u; i < acc0.size(); ++i) {
                        acc0[i]      = static_cast<float>(r.uni() * 4.0 - 2.0);
                        acc0_bits[i] = f32_bits(acc0[i]);
                    }

                    DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td), d_gs = dup(gs), d_us = dup(us),
                                 d_ds = dup(ds), d_gv = dup(gv), d_uv = dup(uv), d_dv = dup(dv), d_x = dup(x),
                                 d_gi = dup(gi);
                    Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, kb, cb};
                    Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, kb, cb};
                    Exl3LinearView dw{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), I, N, kbd, cb};

                    const uint64_t ws_bytes = exl3_w4a8_shared_mlp_ws_bytes(M_max, K, I, N);
                    const uint64_t yb       = uint64_t(M_max) * N * 4u;
                    DeviceBuffer   d_wsp = dalloc(ws_bytes), d_wsr = dalloc(ws_bytes); // persistent / poisoned
                    DeviceBuffer   d_mid = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);
                    DeviceBuffer   d_y = dalloc(yb), d_acc = dalloc(yb), d_dnv = dalloc(yb);
                    const uint64_t ybf16    = uint64_t(M_max) * N * 2u;
                    DeviceBuffer   d_ybf    = dalloc(ybf16); // [P15-W1c] BF16 TP = 1 output

                    // Every run: y / dnv / sg / mid / ybf poisoned (0xA5), y_acc re-uploaded from `acc0`.
                    auto prep = [&]() {
                        CHECK_OK(gpu.st->memset_async(d_ybf.view(), 0xA5, ybf16));
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_dnv.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_sg.view(), 0xA5, uint64_t(M_max) * 4u));
                        CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                        upload_bytes(d_acc.view(), acc0.data(), yb);
                    };
                    // `y[M * N]` F32 bits followed by `sg[M]`.
                    auto run_mlp = [&](const DeviceBuffer& ws, uint32_t M) {
                        prep();
                        launch_exl3_w4a8_shared_mlp(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                    d_sg.dev_ptr(), d_y.dev_ptr(), true, ws.dev_ptr(), M, 4u);
                        auto       out = dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        const auto sg  = dl<uint32_t>(d_sg.view(), M);
                        out.insert(out.end(), sg.begin(), sg.end());
                        return out;
                    };
                    struct AccOut {
                        bool                  ret = false;
                        std::vector<uint32_t> acc, dnv, sg, ybf; // `ybf`: the whole `[M_max, N]` BF16 buffer (halves)
                    };
                    auto run_acc = [&](const DeviceBuffer& ws, uint32_t M, bool scaled, bool bf16_out = false) {
                        prep();
                        AccOut o;
                        o.ret = launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(),
                                                                d_mid.dev_ptr(), d_sg.dev_ptr(), d_acc.dev_ptr(),
                                                                d_dnv.dev_ptr(), ws.dev_ptr(), M, 4u, scaled,
                                                                bf16_out ? d_ybf.dev_ptr() : nullptr);
                        o.acc = dl_bits(d_acc, static_cast<size_t>(M) * N, true);
                        o.dnv = dl_bits(d_dnv, static_cast<size_t>(M) * N, true);
                        o.sg  = dl<uint32_t>(d_sg.view(), M);
                        o.ybf = dl_bits(d_ybf, static_cast<size_t>(M_max) * N, false);
                        return o;
                    };

                    // Reference: the fully unfused chain (`shared_prep_gu` / `shared_gu_sk` sigmoid), poisoned ws.
                    reset_hooks();
                    exl3_w4a8_set_shared_mlp_fused_override_for_test(0);
                    exl3_w4a8_set_atomic_sk_override_for_test(0);
                    exl3_w4a8_set_shared_fused_override_for_test(0);
                    exl3_w4a8_set_bm16_fused_override_for_test(0);
                    std::vector<std::vector<uint32_t>> ref(M_max + 1u);
                    for (uint32_t M : Ms) {
                        poison(d_wsr, ws_bytes);
                        ref[M] = run_mlp(d_wsr, M);
                    }

                    size_t d_mlp = 0u, d_acc_t = 0u, d_acc_f = 0u, d_acc_b = 0u, dirty = 0u, cnt_bad = 0u,
                           med_runs = 0u, acc_runs = 0u;
                    for (uint32_t M : Ms) {
                        const size_t   MN  = static_cast<size_t>(M) * N;
                        const auto     mid = ref[M].begin() + static_cast<ptrdiff_t>(MN);
                        const std::vector<uint32_t> yr(ref[M].begin(), mid);       // unscaled F32 shared output
                        const std::vector<uint32_t> sr(mid, ref[M].end());         // sigmoid gate bits
                        const std::vector<uint32_t> a0(acc0_bits.begin(), acc0_bits.begin() + static_cast<ptrdiff_t>(MN));
                        const std::vector<uint32_t> untouched(MN, kPoisonWord);
                        // `k_shared_scale_add`: `r + sgate * shared` (IEEE-strict TU, contraction off). The `volatile`
                        // product forbids host FMA contraction across the two statements.
                        // [P15-W1c] `be`: the BF16 TP = 1 expectation `f2bf_rne(routed + sg * shared)` (host RNE `f2b`,
                        // the `common.cuh` `f2bf_rne` expression) over the rows written; the rest of the `[M_max, N]`
                        // buffer must keep its poison.
                        std::vector<uint32_t> ae(MN);
                        std::vector<uint32_t> be(static_cast<size_t>(M_max) * N, kPoisonHalf);
                        for (uint32_t m = 0u; m < M; ++m) {
                            const float s = bits_f32(sr[m]);
                            for (uint32_t n = 0u; n < N; ++n) {
                                const size_t   i    = static_cast<size_t>(m) * N + n;
                                volatile float prod = s * bits_f32(yr[i]);
                                const float    v    = acc0[i] + prod;
                                ae[i]               = f32_bits(v);
                                be[i]               = static_cast<uint32_t>(f2b(v));
                            }
                        }
                        const bool med = M > 4u;

                        // (D1) plain single-launch shared MLP: persistent / SK heuristic, poisoned / SK 1, poisoned / SK 3.
                        for (int variant = 0; variant < 3; ++variant) {
                            reset_hooks();
                            exl3_w4a8_set_shared_fused_override_for_test(0);
                            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
                            exl3_w4a8_set_atomic_sk_override_for_test(2);
                            exl3_w4a8_set_sk_override_for_test(variant == 0 ? 0 : (variant == 1 ? 1 : 3));
                            const bool persist = (variant == 0);
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedMlpFused);
                            const uint64_t c1 = p15_count(Exl3W4A8P15Kernel::kSharedMlpMed);
                            const auto     y  = run_mlp(persist ? d_wsp : d_wsr, M);
                            const uint64_t dm = p15_count(Exl3W4A8P15Kernel::kSharedMlpMed) - c1;
                            if (p15_count(Exl3W4A8P15Kernel::kSharedMlpFused) - c0 != 1u) ++cnt_bad;
                            if (dm != (med ? 1u : 0u)) ++cnt_bad;
                            med_runs += static_cast<size_t>(dm);
                            const size_t d = diff_u32(y, ref[M]);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p15w1b shared_mlp cb=%u kb=%u/%u K=%u I=%u N=%u var=%d M=%u diff=%zu\n",
                                             cb, kb, kbd, K, I, N, variant, M, d);
                            }
                            d_mlp += d;
                            if (persist) dirty += done_nonzero(d_wsp);
                        }

                        // (D2) acc TRUE path: persistent / SK heuristic, poisoned / SK 1.
                        for (int variant = 0; variant < 2; ++variant) {
                            reset_hooks();
                            exl3_w4a8_set_shared_fused_override_for_test(0);
                            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
                            exl3_w4a8_set_shared_acc_override_for_test(1);
                            exl3_w4a8_set_atomic_sk_override_for_test(2);
                            exl3_w4a8_set_sk_override_for_test(variant == 0 ? 0 : 1);
                            const bool persist = (variant == 0);
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc);
                            const AccOut   o  = run_acc(persist ? d_wsp : d_wsr, M, true);
                            if (!o.ret) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc) - c0 != 1u) ++cnt_bad;
                            acc_runs += o.ret ? 1u : 0u;
                            const size_t d = diff_u32(o.acc, ae) + diff_u32(o.sg, sr) + diff_u32(o.dnv, untouched);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p15w1b shared_acc(true) cb=%u kb=%u/%u K=%u I=%u N=%u var=%d M=%u diff=%zu\n",
                                             cb, kb, kbd, K, I, N, variant, M, d);
                            }
                            d_acc_t += d;
                            if (persist) dirty += done_nonzero(d_wsp);
                        }

                        // (D2b) [P15-W1c] acc TRUE path with `y_out_bf16 != nullptr`: `ybf = f2bf_rne(y_acc0 + sg * y_ref)`
                        // (0-bit-diff vs the unfused `launch_exl3_w4a8_shared_mlp` reference + host RNE), `y_acc` and
                        // `dnv` untouched; persistent / SK heuristic, poisoned / SK 1. The fallback with a BF16 pointer
                        // (SHARED_ACC = 0) returns false, leaves `ybf` poisoned and fills `dnv` as before.
                        for (int variant = 0; variant < 3; ++variant) {
                            reset_hooks();
                            exl3_w4a8_set_shared_fused_override_for_test(0);
                            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
                            exl3_w4a8_set_shared_acc_override_for_test(variant == 2 ? 0 : 1);
                            exl3_w4a8_set_atomic_sk_override_for_test(2);
                            exl3_w4a8_set_sk_override_for_test(variant == 1 ? 1 : 0);
                            const bool persist = (variant != 1);
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc);
                            const AccOut   o  = run_acc(persist ? d_wsp : d_wsr, M, true, /*bf16_out=*/true);
                            size_t         d  = 0u;
                            if (variant != 2) {
                                if (!o.ret) ++cnt_bad;
                                if (p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc) - c0 != 1u) ++cnt_bad;
                                acc_runs += o.ret ? 1u : 0u;
                                d = diff_u32(o.ybf, be) + diff_u32(o.acc, a0) + diff_u32(o.sg, sr) +
                                    diff_u32(o.dnv, untouched);
                            } else {
                                if (o.ret) ++cnt_bad;
                                if (p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc) != c0) ++cnt_bad;
                                d = diff_u32(o.ybf, std::vector<uint32_t>(static_cast<size_t>(M_max) * N, kPoisonHalf)) +
                                    diff_u32(o.dnv, yr) + diff_u32(o.sg, sr) + diff_u32(o.acc, a0);
                            }
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p15w1c shared_acc(bf16) cb=%u kb=%u/%u K=%u I=%u N=%u var=%d M=%u diff=%zu\n",
                                             cb, kb, kbd, K, I, N, variant, M, d);
                            }
                            d_acc_b += d;
                            if (persist) dirty += done_nonzero(d_wsp);
                        }

                        // (D3) acc FALSE fallback paths -> `dnv` = the unscaled F32 shared output, `y_acc` untouched:
                        //   0 = SHARED_ACC 0 (persistent; the plain single launch writes dnv),
                        //   1 = accum_scaled_y false (poisoned; plain single launch),
                        //   2 = ATOMIC_SK 1 (poisoned; fused predicates fail -> unfused chain),
                        //   3 = SHARED_MLP_FUSED 0 (persistent, ATOMIC_SK 2; unfused chain).
                        for (int cause = 0; cause < 4; ++cause) {
                            reset_hooks();
                            exl3_w4a8_set_shared_fused_override_for_test(0);
                            exl3_w4a8_set_atomic_sk_override_for_test(cause == 2 ? 1 : 2);
                            exl3_w4a8_set_shared_acc_override_for_test(cause == 0 ? 0 : 1);
                            exl3_w4a8_set_shared_mlp_fused_override_for_test(cause == 3 ? 0 : 1);
                            const bool persist = (cause == 0 || cause == 3);
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc);
                            const uint64_t c1 = p15_count(Exl3W4A8P15Kernel::kSharedMlpFused);
                            const AccOut   o  = run_acc(persist ? d_wsp : d_wsr, M, cause != 1);
                            const bool     single = (cause == 0 || cause == 1);
                            if (o.ret) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc) != c0) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kSharedMlpFused) - c1 != (single ? 1u : 0u)) ++cnt_bad;
                            const size_t d = diff_u32(o.dnv, yr) + diff_u32(o.sg, sr) + diff_u32(o.acc, a0);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p15w1b shared_acc(false) cb=%u kb=%u/%u K=%u I=%u N=%u cause=%d M=%u diff=%zu\n",
                                             cb, kb, kbd, K, I, N, cause, M, d);
                            }
                            d_acc_f += d;
                            if (persist) dirty += done_nonzero(d_wsp);
                        }

                        // Default route (SHARED_MLP_FUSED / SHARED_ACC unset): the acc TRUE path on the persistent ws.
                        if (defaults_clean && env_unset("MAGNETO_EXL3_W4A8_SHARED_MLP_FUSED") &&
                            env_unset("MAGNETO_EXL3_W4A8_SHARED_ACC")) {
                            reset_hooks();
                            const AccOut o = run_acc(d_wsp, M, true);
                            if (!o.ret) ++cnt_bad;
                            d_acc_t += diff_u32(o.acc, ae) + diff_u32(o.sg, sr) + diff_u32(o.dnv, untouched);
                            dirty += done_nonzero(d_wsp);
                            const AccOut ob = run_acc(d_wsp, M, true, /*bf16_out=*/true); // [P15-W1c] default BF16 route
                            if (!ob.ret) ++cnt_bad;
                            d_acc_b += diff_u32(ob.ybf, be) + diff_u32(ob.acc, a0) + diff_u32(ob.sg, sr) +
                                       diff_u32(ob.dnv, untouched);
                            dirty += done_nonzero(d_wsp);
                        }
                    }
                    reset_hooks();
                    CHECK(d_mlp == 0u);
                    CHECK(d_acc_t == 0u);
                    CHECK(d_acc_f == 0u);
                    CHECK(d_acc_b == 0u);
                    CHECK(dirty == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(med_runs > 0u);
                    CHECK(acc_runs > 0u);
                    std::printf("  ok   p15w1b shared_mlp_med/acc cb=%u kb=%u/%u K=%u I=%u N=%u diff=%zu acc_true=%zu "
                                "acc_false=%zu acc_bf16=%zu done_dirty=%zu med_launches=%zu acc_launches=%zu "
                                "count_mismatch=%zu\n",
                                cb, kb, kbd, K, I, N, d_mlp, d_acc_t, d_acc_f, d_acc_b, dirty, med_runs, acc_runs,
                                cnt_bad);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (E1) [P16-W1] `MAGNETO_EXL3_W4A8_SHARED_MLP_1PASS`: M = 5..16 ([P16-W6]: M = 5, 8, 9, 12, 16) single-pass
    //      `shared_mlp_med_1p` (weights read ONCE, WMMA producer + WMMA consumer) vs the 4-row-pass kernel (1PASS = 0),
    //      bitwise: plain F32 + BF16 `y`, `_acc` F32 (`y_out_bf16 == nullptr`) and `_acc` BF16 (`y_out_bf16 != nullptr`),
    //      sigmoid gate, untouched buffers. Persistent / poisoned ws, Split-K heuristic / 3 (single pass) and forced 1 (the
    //      producer predicate `SKp >= 2` fails -> 4-row passes; counter must NOT move).
    //      [P16-W6] rows_exact: row `m` of EVERY variant is bit-identical to the M = 1 launch on row `m`'s slice of `x`
    //      (`x + m * K`, `acc0 + m * N`), for all four output modes and the sigmoid gate.
    // ------------------------------------------------------------------------------------------------------------
    {
        const uint8_t  cbs[] = {kExl3CodebookMul1, kExl3CodebookMul24};
        const uint32_t kbs[] = {4u, 5u, 6u};
        const struct {
            uint32_t K, I, N;
        } shapes[] = {{2048u, 512u, 2048u}, {1024u, 256u, 1536u}};
        constexpr uint32_t M_max = 16u;
        const uint32_t     e1_ms[] = {5u, 8u, 9u, 12u, 16u};
        const struct {
            int  onepass;
            int  sk; // 0 = heuristic
            bool persist;
            bool expect; // single-pass kernel expected to run
        } vars[] = {{0, 0, true, false}, {1, 0, true, true}, {1, 3, true, true}, {1, 0, false, true}, {1, 1, true, false}};

        for (uint8_t cb : cbs) {
            for (uint32_t kb : kbs) {
                for (const auto& sh : shapes) {
                    const uint32_t K = sh.K, I = sh.I, N = sh.N;
                    const uint32_t kbd = (kb == 6u) ? 4u : (kb + 1u);
                    const auto     tg  = rand_trellis(r, K, I, kb), tu = rand_trellis(r, K, I, kb);
                    const auto     td  = rand_trellis(r, I, N, kbd);
                    const auto     gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K), ds = rand_f16_signs(r, I);
                    const auto     gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
                    const auto     dv = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto     x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                    const auto     gi = rand_bf16(r, K, 0.05);
                    std::vector<float>    acc0(static_cast<size_t>(M_max) * N);
                    std::vector<uint32_t> acc0_bits(acc0.size());
                    for (size_t i = 0u; i < acc0.size(); ++i) {
                        acc0[i]      = static_cast<float>(r.uni() * 4.0 - 2.0);
                        acc0_bits[i] = f32_bits(acc0[i]);
                    }
                    DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td), d_gs = dup(gs), d_us = dup(us),
                                 d_ds = dup(ds), d_gv = dup(gv), d_uv = dup(uv), d_dv = dup(dv), d_x = dup(x),
                                 d_gi = dup(gi);
                    Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, kb, cb};
                    Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, kb, cb};
                    Exl3LinearView dw{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), I, N, kbd, cb};

                    const uint64_t ws_bytes = exl3_w4a8_shared_mlp_ws_bytes(M_max, K, I, N);
                    const uint64_t yb       = uint64_t(M_max) * N * 4u;
                    const uint64_t ybf16    = uint64_t(M_max) * N * 2u;
                    DeviceBuffer   d_wsp = dalloc(ws_bytes), d_wsr = dalloc(ws_bytes); // persistent / poisoned
                    DeviceBuffer   d_mid = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);
                    DeviceBuffer   d_y = dalloc(yb), d_acc = dalloc(yb), d_dnv = dalloc(yb), d_ybf = dalloc(ybf16);

                    auto prep = [&]() {
                        CHECK_OK(gpu.st->memset_async(d_ybf.view(), 0xA5, ybf16));
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_dnv.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_sg.view(), 0xA5, uint64_t(M_max) * 4u));
                        CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                        upload_bytes(d_acc.view(), acc0.data(), yb); // the in-place F32 mode mutates `y_acc`: re-upload
                    };
                    // One set of 4 fused launches (plain F32, plain BF16, acc F32, acc BF16); every output as raw bits.
                    struct Outs {
                        std::vector<uint32_t> y32, ybf, sgp, acc, sga, accbf, acc_untouched, dnv;
                        bool                  ret_ok = true;
                    };
                    auto run_set = [&](const DeviceBuffer& ws, uint32_t M) {
                        Outs   o;
                        size_t MN = static_cast<size_t>(M) * N;
                        prep();
                        launch_exl3_w4a8_shared_mlp(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                    d_sg.dev_ptr(), d_y.dev_ptr(), true, ws.dev_ptr(), M, 4u);
                        o.y32 = dl_bits(d_y, MN, true);
                        o.sgp = dl<uint32_t>(d_sg.view(), M);
                        prep();
                        launch_exl3_w4a8_shared_mlp(st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                    d_sg.dev_ptr(), d_ybf.dev_ptr(), false, ws.dev_ptr(), M, 4u);
                        o.ybf = dl_bits(d_ybf, MN, false);
                        prep();
                        o.ret_ok = o.ret_ok && launch_exl3_w4a8_shared_mlp_acc(
                                                   st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                   d_sg.dev_ptr(), d_acc.dev_ptr(), d_dnv.dev_ptr(), ws.dev_ptr(), M, 4u,
                                                   true, nullptr);
                        o.acc = dl_bits(d_acc, MN, true);
                        o.sga = dl<uint32_t>(d_sg.view(), M);
                        prep();
                        o.ret_ok = o.ret_ok && launch_exl3_w4a8_shared_mlp_acc(
                                                   st, d_x.dev_ptr(), gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                   d_sg.dev_ptr(), d_acc.dev_ptr(), d_dnv.dev_ptr(), ws.dev_ptr(), M, 4u,
                                                   true, d_ybf.dev_ptr());
                        o.accbf         = dl_bits(d_ybf, static_cast<size_t>(M_max) * N, false); // whole buffer
                        o.acc_untouched = dl_bits(d_acc, MN, true);
                        o.dnv           = dl_bits(d_dnv, MN, true);
                        return o;
                    };
                    auto diff_outs = [&](const Outs& a, const Outs& b) {
                        return diff_u32(a.y32, b.y32) + diff_u32(a.ybf, b.ybf) + diff_u32(a.sgp, b.sgp) +
                               diff_u32(a.acc, b.acc) + diff_u32(a.sga, b.sga) + diff_u32(a.accbf, b.accbf) +
                               diff_u32(a.acc_untouched, b.acc_untouched) + diff_u32(a.dnv, b.dnv);
                    };

                    // [P16-W6] rows_exact references: the M = 1 launch on every row's slice (`x + m * K`, `acc0 + m * N`).
                    struct Row1 {
                        std::vector<uint32_t> y32, ybf, acc, accbf;
                        uint32_t              sg = 0u;
                    };
                    std::vector<Row1> row1(M_max);
                    {
                        reset_hooks();
                        exl3_w4a8_set_shared_fused_override_for_test(0);
                        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
                        exl3_w4a8_set_shared_acc_override_for_test(1);
                        exl3_w4a8_set_atomic_sk_override_for_test(2);
                        bool       ret1 = true;
                        const auto xb   = static_cast<uint8_t*>(d_x.dev_ptr());
                        for (uint32_t m = 0u; m < M_max; ++m) {
                            Row1       q;
                            const void* xm = xb + static_cast<size_t>(m) * K * 2u;
                            prep();
                            launch_exl3_w4a8_shared_mlp(st, xm, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(),
                                                        d_y.dev_ptr(), true, d_wsp.dev_ptr(), 1u, 4u);
                            q.y32 = dl_bits(d_y, N, true);
                            q.sg  = dl<uint32_t>(d_sg.view(), 1u)[0];
                            prep();
                            launch_exl3_w4a8_shared_mlp(st, xm, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(),
                                                        d_ybf.dev_ptr(), false, d_wsp.dev_ptr(), 1u, 4u);
                            q.ybf = dl_bits(d_ybf, N, false);
                            prep();
                            upload_bytes(d_acc.view(), acc0.data() + static_cast<size_t>(m) * N, uint64_t(N) * 4u);
                            ret1 = ret1 && launch_exl3_w4a8_shared_mlp_acc(st, xm, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                                           d_sg.dev_ptr(), d_acc.dev_ptr(), d_dnv.dev_ptr(),
                                                                           d_wsp.dev_ptr(), 1u, 4u, true, nullptr);
                            q.acc = dl_bits(d_acc, N, true);
                            prep();
                            upload_bytes(d_acc.view(), acc0.data() + static_cast<size_t>(m) * N, uint64_t(N) * 4u);
                            ret1 = ret1 && launch_exl3_w4a8_shared_mlp_acc(st, xm, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                                           d_sg.dev_ptr(), d_acc.dev_ptr(), d_dnv.dev_ptr(),
                                                                           d_wsp.dev_ptr(), 1u, 4u, true, d_ybf.dev_ptr());
                            q.accbf = dl_bits(d_ybf, N, false);
                            row1[m] = std::move(q);
                        }
                        reset_hooks();
                        CHECK(ret1);
                    }
                    auto rows_diff = [&](const Outs& o, uint32_t M) {
                        size_t d = 0u;
                        for (uint32_t m = 0u; m < M; ++m) {
                            const Row1&  q = row1[m];
                            const size_t b = static_cast<size_t>(m) * N;
                            for (size_t i = 0u; i < N; ++i) {
                                d += (o.y32[b + i] != q.y32[i]) ? 1u : 0u;
                                d += (o.ybf[b + i] != q.ybf[i]) ? 1u : 0u;
                                d += (o.acc[b + i] != q.acc[i]) ? 1u : 0u;
                                d += (o.accbf[b + i] != q.accbf[i]) ? 1u : 0u;
                            }
                            d += (o.sgp[m] != q.sg) ? 1u : 0u;
                            d += (o.sga[m] != q.sg) ? 1u : 0u;
                        }
                        return d;
                    };

                    size_t d_all = 0u, dirty = 0u, cnt_bad = 0u, onepass_runs = 0u, untouched_bad = 0u, rows_bad = 0u;
                    for (uint32_t M : e1_ms) {
                        Outs ref;
                        for (size_t vi = 0u; vi < sizeof(vars) / sizeof(vars[0]); ++vi) {
                            const auto& v = vars[vi];
                            reset_hooks();
                            exl3_w4a8_set_shared_fused_override_for_test(0);
                            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
                            exl3_w4a8_set_shared_acc_override_for_test(1);
                            exl3_w4a8_set_atomic_sk_override_for_test(2);
                            exl3_w4a8_set_sk_override_for_test(v.sk);
                            exl3_w4a8_set_shared_mlp_1pass_override_for_test(v.onepass);
                            exl3_w4a8_set_shared_w13_override_for_test(0); // [P16-W13] this group tests the W12b `med_1p` / `med` kernels
                            if (!v.persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedMlp1Pass);
                            const uint64_t c1 = p15_count(Exl3W4A8P15Kernel::kSharedMlpMed);
                            const Outs     o  = run_set(v.persist ? d_wsp : d_wsr, M);
                            const uint64_t d1 = p15_count(Exl3W4A8P15Kernel::kSharedMlp1Pass) - c0;
                            if (p15_count(Exl3W4A8P15Kernel::kSharedMlpMed) - c1 != 4u) ++cnt_bad; // always the med kernel
                            if (d1 != (v.expect ? 4u : 0u)) ++cnt_bad; // path coverage: no silent predicate fallback
                            if (!o.ret_ok) ++cnt_bad;
                            onepass_runs += static_cast<size_t>(d1);
                            {
                                // rows_exact: row m == the M = 1 launch on row m (every variant, every output mode).
                                const size_t rd = rows_diff(o, M);
                                if (rd != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w6 shared_mlp_1pass rows_exact cb=%u kb=%u/%u K=%u I=%u N=%u M=%u "
                                                 "var=%zu diff=%zu\n",
                                                 cb, kb, kbd, K, I, N, M, vi, rd);
                                }
                                rows_bad += rd;
                            }
                            if (vi == 0u) {
                                ref = o;
                                // The reference itself must equal the host expectation of the acc modes.
                                const size_t MN = static_cast<size_t>(M) * N;
                                const std::vector<uint32_t> a0(acc0_bits.begin(), acc0_bits.begin() + static_cast<ptrdiff_t>(MN));
                                untouched_bad += diff_u32(o.acc_untouched, a0); // BF16 mode leaves `y_acc` untouched
                            } else {
                                const size_t d = diff_outs(o, ref);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w1 shared_mlp_1pass cb=%u kb=%u/%u K=%u I=%u N=%u M=%u var=%zu diff=%zu\n",
                                                 cb, kb, kbd, K, I, N, M, vi, d);
                                }
                                d_all += d;
                            }
                            if (v.persist) dirty += done_nonzero(d_wsp);
                        }
                    }
                    reset_hooks();
                    CHECK(d_all == 0u);
                    CHECK(untouched_bad == 0u);
                    CHECK(dirty == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(rows_bad == 0u);
                    CHECK(onepass_runs > 0u);
                    std::printf("  ok   p16w1 shared_mlp_1pass cb=%u kb=%u/%u K=%u I=%u N=%u diff=%zu rows_exact_diff=%zu "
                                "done_dirty=%zu onepass_launches=%zu count_mismatch=%zu\n",
                                cb, kb, kbd, K, I, N, d_all, rows_bad, dirty, onepass_runs, cnt_bad);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (E2) [P16-W1] grouped routed MoE (`M > 32`, BM = 128, dedup off): `MAGNETO_EXL3_W4A8_ROTQ_OPT` (K == 2048) and
    //      `MAGNETO_EXL3_W4A8_MOE_BK32` (`moe_wmma_w13_bm128` BK = 32; `w2_bm128` is unchanged) vs the legacy
    //      ROTQ_OPT = 0 / MOE_BK32 = 0 kernels, bitwise on `y`; partial tiles (rows % 16 != 0), dropped (-1) ids, MOE_I64
    //      0 / 1 / 3 (persistent), both codebooks. A NaN / Inf activation row pair is checked in MOE_I64 = 1 only.
    //      [P16-W6] `rot_quant_2048_opt` (packed look-ahead registers, contiguous per-block pair slices): additionally a
    //      shape with P = 2080 / 4400 > 2048 pairs (multi-pair slices, expert changes inside a slice) and a single-valid-pair
    //      run (`total == 1`: every other block's slice is empty), all bitwise vs the legacy kernel.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cb;
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{kExl3CodebookMul1, 4u, 5u, 5u}, {kExl3CodebookMul24, 6u, 6u, 4u}, {kExl3CodebookMul24, 5u, 4u, 6u}};
        const struct {
            uint32_t E, topk, K, I, N, M_a, M_b;
        } shapes[] = {
            {4u, 4u, 2048u, 256u, 512u, 33u, 150u}, // K == 2048 -> `rot_quant_2048[_opt]`; 128 + 22-row tiles
            {3u, 2u, 1024u, 256u, 384u, 40u, 100u}, // K != 2048 -> generic `rot_quant`; odd column-block count (3)
            // [P16-W6] P = 2080 / 4400 > 2048 blocks: `rot_quant_2048_opt` blocks own CONTIGUOUS multi-pair slices (1..3
            // pairs, uneven `total * b / grid` boundaries, experts changing mid-slice, parked `sum_a` carried across pairs).
            {3u, 4u, 2048u, 256u, 384u, 520u, 1100u},
        };
        const struct {
            int  rotq, bk32, i64;
            bool persist;
        } vars[] = {{0, 0, 1, false}, {1, 0, 1, false}, {0, 1, 1, false}, {1, 1, 1, false}, {1, 1, 3, true}, {1, 1, 0, false}};

        for (const auto& cf : cfgs) {
            for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
                const auto&    sh = shapes[si];
                const uint32_t E = sh.E, topk = sh.topk, K = sh.K, I = sh.I, N = sh.N, M_max = sh.M_b;
                const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
                const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
                const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);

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
                const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                std::vector<int32_t> ids(M_max * topk);
                std::vector<float>   wts(M_max * topk);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint32_t p = m * topk + k;
                        ids[p]           = ((p % 11u) == 10u) ? -1 : static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                        wts[p]           = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                    }
                }
                // NaN / Inf activation elements in two rows (finite everywhere else).
                std::vector<uint16_t> xn = x;
                xn[static_cast<size_t>(3u) * K + 5u]   = 0x7FC0u; // quiet NaN
                xn[static_cast<size_t>(7u) * K + 100u] = 0x7F80u; // +Inf
                DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
                DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
                DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
                DeviceBuffer d_x = dup(x), d_xn = dup(xn), d_ids = dup(ids), d_wts = dup(wts);
                Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, cf.cb};
                Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, cf.cb};
                Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, cf.cb};
                const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
                DeviceBuffer     d_wsp    = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 3)
                DeviceBuffer     d_wsr    = dalloc(ws_bytes); // poisoned before every call
                DeviceBuffer     d_y      = dalloc(uint64_t(M_max) * N * 4u);

                auto fwd = [&](const DeviceBuffer& ws, const DeviceBuffer& dx, uint32_t M,
                               const DeviceBuffer* dids = nullptr) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_moe_forward(st, dx.dev_ptr(), (dids != nullptr ? *dids : d_ids).dev_ptr(),
                                                 d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                };
                // Grouped route: dedup off, BM = 128 for every M > 32 (`kBM = M <= 32 ? 16 : 128`).
                auto set_route = [&](int rotq, int bk32, int i64) {
                    reset_hooks();
                    exl3_w4a8_moe_set_dedup_override_for_test(0);
                    exl3_w4a8_moe_set_bm128_override_for_test(1);
                    exl3_w4a8_moe_set_rotq_opt_override_for_test(rotq);
                    exl3_w4a8_moe_set_bk32_override_for_test(bk32);
                    exl3_w4a8_moe_set_i64_override_for_test(i64);
                };

                size_t d_out = 0u, d_nan = 0u, cnt_bad = 0u, rotq_runs = 0u, bk32_runs = 0u;
                for (uint32_t M : {sh.M_a, sh.M_b}) {
                    for (const auto& v : vars) {
                        // Legacy reference with the SAME MOE_I64 mode and workspace kind as the variant, so the pair
                        // differs only in the flags under test (the int32 / int64 accumulation modes are not compared).
                        set_route(0, 0, v.i64);
                        if (!v.persist) poison(d_wsr, ws_bytes);
                        const uint64_t r0 = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                        const uint64_t b0 = p15_count(Exl3W4A8P15Kernel::kMoeBk32);
                        const auto     ref = fwd(v.persist ? d_wsp : d_wsr, d_x, M);
                        if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) != r0 || p15_count(Exl3W4A8P15Kernel::kMoeBk32) != b0) ++cnt_bad;
                        set_route(v.rotq, v.bk32, v.i64);
                        if (!v.persist) poison(d_wsr, ws_bytes);
                        const uint64_t rc0 = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                        const uint64_t bc0 = p15_count(Exl3W4A8P15Kernel::kMoeBk32);
                        const auto     y   = fwd(v.persist ? d_wsp : d_wsr, d_x, M);
                        const uint64_t dr  = p15_count(Exl3W4A8P15Kernel::kRotQOpt) - rc0;
                        const uint64_t db  = p15_count(Exl3W4A8P15Kernel::kMoeBk32) - bc0;
                        if (dr != ((v.rotq != 0 && K == 2048u) ? 1u : 0u)) ++cnt_bad; // route coverage (no silent fallback)
                        if (db != (v.bk32 != 0 ? 1u : 0u)) ++cnt_bad;
                        rotq_runs += static_cast<size_t>(dr);
                        bk32_runs += static_cast<size_t>(db);
                        const size_t d = diff_u32(y, ref);
                        if (d != 0u) {
                            std::fprintf(stderr,
                                         "  FAIL p16w1 moe rotq/bk32 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u M=%u "
                                         "rotq=%d bk32=%d i64=%d diff=%zu\n",
                                         cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M, v.rotq, v.bk32, v.i64, d);
                        }
                        d_out += d;
                    }
                }
                // NaN / Inf rows: legacy vs both optimizations on, identical MOE_I64 = 1 route, poisoned ws.
                {
                    const uint32_t M = sh.M_b;
                    set_route(0, 0, 1);
                    poison(d_wsr, ws_bytes);
                    const auto ref_n = fwd(d_wsr, d_xn, M);
                    set_route(1, 1, 1);
                    poison(d_wsr, ws_bytes);
                    const auto y_n = fwd(d_wsr, d_xn, M);
                    d_nan += diff_u32(y_n, ref_n);
                }
                // [P16-W6] a single valid pair (`total == 1`, every other id dropped): all but one `rot_quant_2048_opt` block get
                // an EMPTY slice (`s_begin == s_end`: no iteration, no barrier, no store) and the owner is the last block.
                size_t d_one = 0u;
                {
                    std::vector<int32_t> one(static_cast<size_t>(M_max) * topk, -1);
                    one[static_cast<size_t>(topk) + 1u] = static_cast<int32_t>(E - 1u);
                    DeviceBuffer   d_one_ids = dup(one);
                    const uint32_t M         = sh.M_b;
                    set_route(0, 0, 1);
                    poison(d_wsr, ws_bytes);
                    const auto ref_o = fwd(d_wsr, d_x, M, &d_one_ids);
                    set_route(1, 1, 1);
                    poison(d_wsr, ws_bytes);
                    const auto y_o = fwd(d_wsr, d_x, M, &d_one_ids);
                    d_one += diff_u32(y_o, ref_o);
                }
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_nan == 0u);
                CHECK(d_one == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(bk32_runs > 0u);
                CHECK((K != 2048u) || rotq_runs > 0u);
                std::printf("  ok   p16w1 moe rotq_opt/bk32 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u diff=%zu nan_diff=%zu "
                            "one_pair_diff=%zu rotq_launches=%zu bk32_launches=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, d_out, d_nan, d_one, rotq_runs, bk32_runs,
                            cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (F1) [P16-W5] `MAGNETO_EXL3_W4A8_DENSE_8W`: the BM = 128 prefill GEMM (256 threads, 2 x 4 wave grid, `acc[4][2]`) vs the
    //      512-thread legacy kernel, bitwise on `y` (F32 + BF16). BM = 128 needs `M > 256` (or `M >= 128` with
    //      `ceil(M / 128) * N / 128 >= 64`): M = 257 (1-row tail tile), 300 (44-row tail: only M-wave 0 active in the last
    //      tile), 383 (127-row tail) take the 8-wave kernel (counter delta asserted); M = 100 (BM = 64 route) must NOT.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}, {8u, kExl3CodebookMul24},
                    {4u, kExl3CodebookMul1},  {5u, kExl3CodebookMul1},  {6u, kExl3CodebookMul1},  {8u, kExl3CodebookMul1}};
        const std::pair<uint32_t, uint32_t> shapes[] = {{1024u, 1280u}, {512u, 256u}};
        constexpr uint32_t                  M_max    = 383u;
        const uint32_t                      Ms[]     = {257u, 300u, 383u, 100u};

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t K = sh.first, N = sh.second;
                const auto     tr  = rand_trellis(r, K, N, cf.kb);
                const auto     suh = rand_f16_signs(r, K);
                const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                const auto     x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

                DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                DeviceBuffer   d_ws     = dalloc(ws_bytes);
                DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);

                auto run = [&](uint32_t M, bool f32) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                };

                size_t d_out = 0u, cnt_bad = 0u, runs8 = 0u;
                for (uint32_t M : Ms) {
                    for (bool f32 : {true, false}) {
                        reset_hooks();
                        exl3_w4a8_set_dense_8w_override_for_test(0);
                        const uint64_t r0  = p15_count(Exl3W4A8P15Kernel::kDense8w);
                        const auto     ref = run(M, f32);
                        if (p15_count(Exl3W4A8P15Kernel::kDense8w) != r0) ++cnt_bad; // legacy never counts
                        exl3_w4a8_set_dense_8w_override_for_test(1);
                        const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kDense8w);
                        const auto     y  = run(M, f32);
                        const uint64_t dc = p15_count(Exl3W4A8P15Kernel::kDense8w) - c0;
                        if (dc != ((M > 256u) ? 1u : 0u)) ++cnt_bad; // route coverage: BM = 128 only
                        runs8 += static_cast<size_t>(dc);
                        const size_t d = diff_u32(y, ref);
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL p16w5 dense_8w cb=%u kb=%u K=%u N=%u M=%u f32=%d diff=%zu\n", cf.cb,
                                         cf.kb, K, N, M, f32 ? 1 : 0, d);
                        }
                        d_out += d;
                    }
                }
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(runs8 > 0u);
                std::printf("  ok   p16w5 dense_8w cb=%u kb=%u K=%u N=%u diff=%zu launches8w=%zu count_mismatch=%zu\n", cf.cb,
                            cf.kb, K, N, d_out, runs8, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (F2) [P16-W5] `MAGNETO_EXL3_W4A8_MOE_8W`: grouped routed MoE (dedup off, BM = 128, M > 32) `moe_wmma_w13_bm128` (BK = 32
    //      only) + `moe_wmma_w2_bm128` (zero-`sum_a` for `mul24`) 256-thread kernels vs the 512-thread legacy kernels, bitwise
    //      on `y`: partial tiles, dropped (-1) ids, NaN / Inf activation rows, MOE_I64 0 / 1 / 3 (persistent). `mul1`
    //      cases cover the offset-binary w2, `mul24` the zero-`sum_a` one. A `bk32 = 0` + 8W run must keep the 512-thread
    //      w13 (counter delta 0) while the w2 still runs 8-wave.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cb;
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{kExl3CodebookMul1, 4u, 5u, 5u}, {kExl3CodebookMul24, 6u, 6u, 4u}, {kExl3CodebookMul24, 5u, 4u, 6u},
                    {kExl3CodebookMul1, 6u, 6u, 6u}};
        const struct {
            uint32_t E, topk, K, I, N, M_a, M_b;
        } shapes[] = {
            {4u, 4u, 2048u, 256u, 512u, 33u, 150u}, // 128 + 22-row tiles, K == 2048
            {3u, 2u, 1024u, 256u, 384u, 40u, 100u}, // odd column-block count (3), K != 2048
        };
        const struct {
            int  moe8w, bk32, i64;
            bool persist;
        } vars[] = {{1, 1, 1, false}, {1, 0, 1, false}, {1, 1, 3, true}, {1, 1, 0, false}, {1, 0, 0, false}};

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t E = sh.E, topk = sh.topk, K = sh.K, I = sh.I, N = sh.N, M_max = sh.M_b;
                const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
                const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
                const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);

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
                const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                std::vector<int32_t> ids(M_max * topk);
                std::vector<float>   wts(M_max * topk);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint32_t p = m * topk + k;
                        ids[p]           = ((p % 11u) == 10u) ? -1 : static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                        wts[p]           = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                    }
                }
                std::vector<uint16_t> xn = x;
                xn[static_cast<size_t>(3u) * K + 5u]   = 0x7FC0u; // quiet NaN
                xn[static_cast<size_t>(7u) * K + 100u] = 0x7F80u; // +Inf
                DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
                DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
                DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
                DeviceBuffer d_x = dup(x), d_xn = dup(xn), d_ids = dup(ids), d_wts = dup(wts);
                Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, cf.cb};
                Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, cf.cb};
                Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, cf.cb};
                const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
                DeviceBuffer     d_wsp    = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 3)
                DeviceBuffer     d_wsr    = dalloc(ws_bytes); // poisoned before every call
                DeviceBuffer     d_y      = dalloc(uint64_t(M_max) * N * 4u);

                auto fwd = [&](const DeviceBuffer& ws, const DeviceBuffer& dx, uint32_t M) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_moe_forward(st, dx.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                 d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                };
                // Grouped route: dedup off, BM = 128 for every M > 32.
                auto set_route = [&](int moe8w, int bk32, int i64) {
                    reset_hooks();
                    exl3_w4a8_moe_set_dedup_override_for_test(0);
                    exl3_w4a8_moe_set_bm128_override_for_test(1);
                    exl3_w4a8_moe_set_moe_8w_override_for_test(moe8w);
                    exl3_w4a8_moe_set_bk32_override_for_test(bk32);
                    exl3_w4a8_moe_set_i64_override_for_test(i64);
                };
                const auto k13 = Exl3W4A8P15Kernel::kMoeW13Bm128_8w;
                const auto k2  = Exl3W4A8P15Kernel::kMoeW2Bm128_8w;

                size_t d_out = 0u, d_nan = 0u, cnt_bad = 0u, w13_runs = 0u, w2_runs = 0u;
                for (uint32_t M : {sh.M_a, sh.M_b}) {
                    for (const auto& v : vars) {
                        // Legacy reference: SAME bk32 / MOE_I64 / workspace kind, MOE_8W = 0 (differs only in the flag under test).
                        set_route(0, v.bk32, v.i64);
                        if (!v.persist) poison(d_wsr, ws_bytes);
                        const uint64_t a13 = p15_count(k13), a2 = p15_count(k2);
                        const auto     ref = fwd(v.persist ? d_wsp : d_wsr, d_x, M);
                        if (p15_count(k13) != a13 || p15_count(k2) != a2) ++cnt_bad; // legacy never counts
                        set_route(v.moe8w, v.bk32, v.i64);
                        if (!v.persist) poison(d_wsr, ws_bytes);
                        const uint64_t b13 = p15_count(k13), b2 = p15_count(k2);
                        const auto     y   = fwd(v.persist ? d_wsp : d_wsr, d_x, M);
                        const uint64_t d13 = p15_count(k13) - b13, d2 = p15_count(k2) - b2;
                        if (d13 != ((v.moe8w != 0 && v.bk32 != 0) ? 1u : 0u)) ++cnt_bad; // w13 8-wave only with BK = 32
                        if (d2 != (v.moe8w != 0 ? 1u : 0u)) ++cnt_bad;                     // w2 8-wave whenever enabled
                        w13_runs += static_cast<size_t>(d13);
                        w2_runs += static_cast<size_t>(d2);
                        const size_t d = diff_u32(y, ref);
                        if (d != 0u) {
                            std::fprintf(stderr,
                                         "  FAIL p16w5 moe_8w cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u M=%u "
                                         "moe8w=%d bk32=%d i64=%d diff=%zu\n",
                                         cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M, v.moe8w, v.bk32, v.i64, d);
                        }
                        d_out += d;
                    }
                }
                // NaN / Inf rows: legacy vs 8-wave, identical MOE_I64 = 1 route, poisoned ws.
                {
                    const uint32_t M = sh.M_b;
                    set_route(0, 1, 1);
                    poison(d_wsr, ws_bytes);
                    const auto ref_n = fwd(d_wsr, d_xn, M);
                    set_route(1, 1, 1);
                    poison(d_wsr, ws_bytes);
                    const auto y_n = fwd(d_wsr, d_xn, M);
                    d_nan += diff_u32(y_n, ref_n);
                }
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_nan == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(w13_runs > 0u);
                CHECK(w2_runs > 0u);
                std::printf("  ok   p16w5 moe_8w cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u diff=%zu nan_diff=%zu "
                            "w13_8w_launches=%zu w2_8w_launches=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, d_out, d_nan, w13_runs, w2_runs, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (F3) [P16-W5] `MAGNETO_EXL3_W4A8_DEDUP_OPT2`: SIMT dedup MoE (PREQ = 0, DEDUP_FUSED = 0, M = 1 .. 16; M = 1 takes the
    //      non-dedup SIMT path and must not count) `dedup_w13` (batched quantizer / dedicated epilogue `sm` for 4-pair
    //      tiles) + `dedup_w2` (next-`kg` trellis + scale words in flight) vs the [P14b] OPT = 1 kernels (OPT2 = 0), bitwise
    //      on `y`. 4- and 8-pair tiles (`TILE4_MAX_M` 16 / 0 / default 7), K = 1024 (one K-half) / 2048 (two), I with
    //      several 128-strips, both codebooks, few experts (cnt up to 8 per expert, multi-tile experts), dropped (-1) ids,
    //      MOE_I64 0 / 1 / 3 (persistent).
    //      [P16-W6] OPT2 is OPT-IN (default 0): with no override (`-1`) and `MAGNETO_EXL3_W4A8_DEDUP_OPT2` unset the default
    //      launch must NOT count `kDedupOpt2` and equals the explicit OPT2 = 0 run; override 1 vs 0 stay bitwise.
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint8_t  cb;
            uint32_t kbg, kbu, kbd;
        } cfgs[] = {{kExl3CodebookMul1, 4u, 4u, 4u},  {kExl3CodebookMul1, 5u, 6u, 4u}, {kExl3CodebookMul24, 6u, 6u, 6u},
                    {kExl3CodebookMul24, 4u, 5u, 6u}, {kExl3CodebookMul24, 5u, 5u, 5u}};
        const struct {
            uint32_t E, topk, K, I, N;
        } shapes[] = {
            {16u, 4u, 2048u, 512u, 512u}, // two K-halves, I = 512 (4 strips)
            {6u, 4u, 1024u, 256u, 1024u}, // one K-half, few experts -> experts split into several tiles
            {32u, 8u, 2048u, 256u, 768u}, // P = 128 at M = 16, odd column-block count (6)
        };
        constexpr uint32_t M_max = 16u;
        const int          tile4_routes[] = {-1, 16, 0}; // default (7), all 4-pair tiles, all 8-pair tiles
        const struct {
            int  i64;
            bool persist;
        } runs[] = {{1, false}, {3, true}, {0, false}};

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t E = sh.E, topk = sh.topk, K = sh.K, I = sh.I, N = sh.N;
                const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
                const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
                const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);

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
                const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
                std::vector<int32_t> ids(M_max * topk);
                std::vector<float>   wts(M_max * topk);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint32_t p = m * topk + k;
                        ids[p]           = ((p % 11u) == 10u) ? -1 : static_cast<int32_t>((m * 3u + k * 5u) % E);
                        wts[p]           = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                    }
                }
                DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
                DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
                DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
                DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
                Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, cf.cb};
                Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, cf.cb};
                Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, cf.cb};
                const uint64_t   ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
                DeviceBuffer     d_wsp    = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 3)
                DeviceBuffer     d_wsr    = dalloc(ws_bytes); // poisoned before every call
                DeviceBuffer     d_y      = dalloc(uint64_t(M_max) * N * 4u);

                auto fwd = [&](const DeviceBuffer& ws, uint32_t M) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                 d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                };
                auto set_route = [&](int opt2, int tile4, int i64) {
                    reset_hooks();
                    exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                    // [P16-W7] the fused WMMA dedup w13 (opt-in since [P16-W8]; `mul24`, M >= 5) would bypass the SIMT chain under test.
                    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                    exl3_w4a8_set_preq_override_for_test(0);
                    exl3_w4a8_moe_set_dedup_opt_override_for_test(1); // the [P14b] baseline = the legacy side
                    exl3_w4a8_moe_set_dedup_opt2_override_for_test(opt2);
                    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(tile4);
                    exl3_w4a8_moe_set_i64_override_for_test(i64);
                };
                const auto k_o2 = Exl3W4A8P15Kernel::kDedupOpt2;

                size_t d_out = 0u, cnt_bad = 0u, opt2_runs = 0u;
                for (int tile4 : tile4_routes) {
                    for (const auto& rc : runs) {
                        for (uint32_t M = 1u; M <= M_max; ++M) {
                            set_route(0, tile4, rc.i64);
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t a0  = p15_count(k_o2);
                            const auto     ref = fwd(rc.persist ? d_wsp : d_wsr, M);
                            if (p15_count(k_o2) != a0) ++cnt_bad; // OPT2 = 0 never counts
                            set_route(1, tile4, rc.i64);
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t b0 = p15_count(k_o2);
                            const auto     y  = fwd(rc.persist ? d_wsp : d_wsr, M);
                            const uint64_t dc = p15_count(k_o2) - b0;
                            if (dc != ((M >= 2u) ? 1u : 0u)) ++cnt_bad; // dedup range only (M = 1: plain SIMT path)
                            opt2_runs += static_cast<size_t>(dc);
                            const size_t d = diff_u32(y, ref);
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p16w5 dedup_opt2 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u M=%u "
                                             "tile4=%d i64=%d diff=%zu\n",
                                             cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M, tile4, rc.i64, d);
                            }
                            d_out += d;
                        }
                    }
                }
                // Default route: OPT2 is opt-in (default 0) -> with no override and the env knob unset the default launch
                // must NOT take the OPT2 chain (`kDedupOpt2` never moves) and must equal the explicit OPT2 = 0 run.
                // An explicit `MAGNETO_EXL3_W4A8_DEDUP_OPT2` in the environment (manual A/B runs) skips the assertion.
                if (env_unset("MAGNETO_EXL3_W4A8_DEDUP_OPT2")) {
                    for (uint32_t M : {2u, 5u, M_max}) {
                        set_route(0, -1, 1);
                        poison(d_wsr, ws_bytes);
                        const auto ref = fwd(d_wsr, M);
                        set_route(-1, -1, 1);
                        poison(d_wsr, ws_bytes);
                        const uint64_t e0 = p15_count(k_o2);
                        const auto     y  = fwd(d_wsr, M);
                        if (p15_count(k_o2) != e0) ++cnt_bad;
                        d_out += diff_u32(y, ref);
                    }
                }
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(opt2_runs > 0u);
                std::printf("  ok   p16w5 dedup_opt2 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u diff=%zu "
                            "opt2_launches=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, d_out, opt2_runs, cnt_bad);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (G) [P16-W7]
    //   (G1) zero-`sum_a` grouped MoE prefill: `rot_quant_2048_opt<false>` (`mul24`: no `sum_a` fold / stores; the `xg_sum` /
    //        `xu_sum` slots keep their 0x5A poison) + `w13_bm128_8w` (swizzled, conflict-free BK = 32 LDS weight staging,
    //        signed-weight WMMA) vs the legacy route (`rot_quant_2048`, BK = 16 unswizzled `w13_bm128`, 512 threads), bitwise
    //        on `y`, MOE_I64 1 (poisoned) / 3 (M > 64 -> int32 route, persistent), M = 80 (128 + partial tiles), 128. `mul1`
    //        covers the swizzled offset-binary staging + the `<true>` quantizer.
    //   (G2) `MAGNETO_EXL3_W4A8_MOE_NOATOMIC` 1 vs 0: K = 2048, N = 2048, M = 80 / 256, F32 + BF16 outputs, dropped (-1) ids (a
    //        token with ALL pairs dropped), BM = 128 (8-wave / 512-thread) and BM = 64 routes, poisoned workspace (the `ypair`
    //        rows of dropped pairs are never written): the counter moves exactly once, `rel_l2 < 1e-2`, no non-finite value;
    //        K = 1024 < N = 2048 and the `int64` accumulation modes fall back (counter does NOT move, 0-bit-diff).
    //   (G3) `MAGNETO_EXL3_W4A8_DEDUP_WMMA_FUSED` 1 vs 0: `mul24` gate / up dedup MoE M = 5, 8, 12, 16 (`kDedupWmmaFused`
    //        moves once) vs the SIMT `dedup_w13` + `dedup_w2` chain (PREQ = 0), bitwise on `y`; M = 4 and `mul1` stay on the
    //        old chains (no count, still bitwise). K = 1024 / 2048, I = 256 / 512, N = 512 / 768 / 2048, multi-tile experts,
    //        dropped ids, MOE_I64 1 / 3 (persistent) / 0.
    // ------------------------------------------------------------------------------------------------------------
    {
        // One random MoE problem (`cbg` gate / up codebook, `cbd` down codebook), handed to `body(gv, uv, dv, x, ids, wts, ws_bytes)`.
        // `drop`: ids `p % 11 == 10` are -1 and token 5 has ALL its pairs dropped.
        auto with_moe = [&](uint8_t cbg, uint8_t cbd, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t E, uint32_t topk,
                            uint32_t K, uint32_t I, uint32_t N, uint32_t M_max, bool drop, auto&& body) {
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
                    const uint32_t p = m * topk + k;
                    ids[p]           = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                    if (drop && ((p % 11u) == 10u || m == 5u)) ids[p] = -1;
                    wts[p] = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                }
            }
            DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
            DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
            DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
            DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
            Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kbg, cbg};
            Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kbu, cbg};
            Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kbd, cbd};
            body(gv, uv, dv, d_x, d_ids, d_wts, exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        };
        // Output bits -> doubles (F32 words, or BF16 halves widened by `dl_bits`).
        auto to_f = [](const std::vector<uint32_t>& bits, bool f32) {
            std::vector<double> o(bits.size());
            for (size_t i = 0u; i < bits.size(); ++i) {
                const uint32_t w = f32 ? bits[i] : (bits[i] << 16);
                o[i]             = static_cast<double>(__builtin_bit_cast(float, w));
            }
            return o;
        };
        auto finite = [](double v) { return (v - v) == 0.0; };
        auto rel_l2 = [&](const std::vector<double>& a, const std::vector<double>& b, size_t& nonfinite) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0u; i < a.size() && i < b.size(); ++i) {
                if (!finite(a[i])) ++nonfinite;
                if (!finite(b[i])) ++nonfinite;
                const double d = a[i] - b[i];
                num += d * d;
                den += b[i] * b[i];
            }
            return __builtin_sqrt(num / (den > 0.0 ? den : 1.0));
        };

        // ---- (G1) zero-`sum_a` rot_quant_opt + swizzled w13_bm128_8w --------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul24, 6u, 5u, 6u}, {kExl3CodebookMul24, 5u, 6u, 4u},
                        {kExl3CodebookMul1, 5u, 4u, 6u},  {kExl3CodebookMul1, 4u, 4u, 5u}};
            constexpr uint32_t E = 4u, topk = 4u, K = 2048u, I = 256u, N = 512u, M_max = 128u;
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}};
            for (const auto& cf : cfgs) {
                size_t d_out = 0u, nonfinite = 0u, cnt_bad = 0u, n_runs = 0u;
                with_moe(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M_max, true,
                         [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                             const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                             uint64_t ws_bytes) {
                    DeviceBuffer d_wsp = dalloc(ws_bytes); // persistent: zeroed once
                    DeviceBuffer d_wsr = dalloc(ws_bytes); // poisoned before every call (`xg_sum` / `xu_sum` = 0x5A5A5A5A)
                    DeviceBuffer d_y   = dalloc(uint64_t(M_max) * N * 4u);
                    auto fwd = [&](const DeviceBuffer& ws, uint32_t M) {
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                     d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                        return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                    };
                    auto set_route = [&](int opt, int i64) { // opt = rotq_opt = bk32 = moe_8w; noatomic pinned OFF
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1);
                        exl3_w4a8_moe_set_rotq_opt_override_for_test(opt);
                        exl3_w4a8_moe_set_bk32_override_for_test(opt);
                        exl3_w4a8_moe_set_moe_8w_override_for_test(opt);
                        exl3_w4a8_moe_set_noatomic_override_for_test(0);
                        exl3_w4a8_moe_set_i64_override_for_test(i64);
                    };
                    for (uint32_t M : {80u, 128u}) {
                        for (const auto& rc : runs) {
                            const DeviceBuffer& ws = rc.persist ? d_wsp : d_wsr;
                            set_route(0, rc.i64);
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t a_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                            const uint64_t a_8 = p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w);
                            const auto     ref = fwd(ws, M);
                            if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) != a_r ||
                                p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w) != a_8) ++cnt_bad; // legacy never counts
                            set_route(1, rc.i64);
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t b_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                            const uint64_t b_8 = p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w);
                            const uint64_t b_n = p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic);
                            const auto     y   = fwd(ws, M);
                            if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) - b_r != 1u) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w) - b_8 != 1u) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic) != b_n) ++cnt_bad; // NOATOMIC pinned off
                            ++n_runs;
                            const size_t d = diff_u32(y, ref);
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p16w7 zero_sum_a cb=%u kb=%u/%u/%u M=%u i64=%d diff=%zu\n", cf.cb,
                                             cf.kbg, cf.kbu, cf.kbd, M, rc.i64, d);
                            }
                            d_out += d;
                            for (uint32_t w : y) nonfinite += finite(static_cast<double>(__builtin_bit_cast(float, w))) ? 0u : 1u;
                        }
                    }
                });
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(nonfinite == 0u);
                CHECK(cnt_bad == 0u);
                std::printf("  ok   p16w7 zero_sum_a rotq_opt<false> + swizzled w13_bm128_8w cb=%u kb=%u/%u/%u runs=%zu diff=%zu "
                            "nonfinite=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, n_runs, d_out, nonfinite, cnt_bad);
            }
        }

        // ---- (G2) MOE_NOATOMIC 1 vs 0 -----------------------------------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul24, 5u, 6u, 5u}, {kExl3CodebookMul1, 5u, 5u, 6u}};
            const struct {
                int bm128, moe8w; // bm128 override: 1 = BM = 128 for every M > 32, 0 = BM = 64
            } routes[] = {{1, 1}, {1, 0}, {0, 1}};
            constexpr uint32_t E = 4u, topk = 4u, I = 256u;
            for (const auto& cf : cfgs) {
                size_t d_fb = 0u, nonfinite = 0u, cnt_bad = 0u, na_runs = 0u;
                double worst = 0.0;
                // K = 2048 >= N = 2048: the non-atomic route.
                with_moe(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, 2048u, I, 2048u, 256u, true,
                         [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                             const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                             uint64_t ws_bytes) {
                    constexpr uint32_t N = 2048u, M_max = 256u;
                    DeviceBuffer d_wsr = dalloc(ws_bytes);
                    DeviceBuffer d_y   = dalloc(uint64_t(M_max) * N * 4u);
                    auto fwd = [&](uint32_t M, bool f32) {
                        poison(d_wsr, ws_bytes); // dropped pairs' `ypair` rows stay 0x5A5A (garbage) -> must be skipped
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                     d_y.dev_ptr(), d_wsr.dev_ptr(), M, topk, f32, 4u);
                        return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                    };
                    auto set_route = [&](int bm128, int moe8w, int noatomic, int i64) {
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(bm128);
                        exl3_w4a8_moe_set_moe_8w_override_for_test(moe8w);
                        exl3_w4a8_moe_set_noatomic_override_for_test(noatomic);
                        exl3_w4a8_moe_set_i64_override_for_test(i64);
                    };
                    const auto k_na = Exl3W4A8P15Kernel::kMoeNoAtomic;
                    for (uint32_t M : {80u, 256u}) {
                        for (bool f32 : {true, false}) {
                            for (const auto& rt : routes) {
                                set_route(rt.bm128, rt.moe8w, 0, 3); // M > 64 -> int32 accumulation
                                const uint64_t a0  = p15_count(k_na);
                                const auto     ref = fwd(M, f32);
                                if (p15_count(k_na) != a0) ++cnt_bad; // NOATOMIC = 0 never counts
                                set_route(rt.bm128, rt.moe8w, 1, 3);
                                const uint64_t b0 = p15_count(k_na);
                                const auto     y  = fwd(M, f32);
                                const uint64_t dc = p15_count(k_na) - b0;
                                if (dc != 1u) ++cnt_bad;
                                na_runs += static_cast<size_t>(dc);
                                size_t     nf  = 0u;
                                const auto yf  = to_f(y, f32), rf = to_f(ref, f32);
                                const double e = rel_l2(yf, rf, nf);
                                if (e >= 1e-2 || nf != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w7 noatomic cb=%u kb=%u/%u/%u M=%u f32=%d bm128=%d moe8w=%d rel_l2=%g "
                                                 "nonfinite=%zu\n",
                                                 cf.cb, cf.kbg, cf.kbu, cf.kbd, M, f32 ? 1 : 0, rt.bm128, rt.moe8w, e, nf);
                                    ++cnt_bad;
                                }
                                worst = (e > worst) ? e : worst;
                                nonfinite += nf;
                            }
                        }
                    }
                    // Explicit legacy/int64 modes (MOE_I64 = 0, 1, 2) never take the non-atomic route.
                    for (int i64 : {0, 1, 2}) {
                        set_route(1, 1, 0, i64);
                        const auto ref = fwd(80u, true);
                        set_route(1, 1, 1, i64);
                        const uint64_t b0 = p15_count(k_na);
                        const auto     y  = fwd(80u, true);
                        if (p15_count(k_na) != b0) ++cnt_bad;
                        d_fb += diff_u32(y, ref);
                    }
                });
                // K = 1024 < N = 2048: the non-atomic route is off (`ypair` would not fit in the activation region).
                with_moe(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, 1024u, I, 2048u, 80u, true,
                         [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                             const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                             uint64_t ws_bytes) {
                    constexpr uint32_t N = 2048u, M = 80u;
                    DeviceBuffer d_wsr = dalloc(ws_bytes);
                    DeviceBuffer d_y   = dalloc(uint64_t(M) * N * 4u);
                    auto fwd = [&](bool f32) {
                        poison(d_wsr, ws_bytes);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M) * N * 4u));
                        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                     d_y.dev_ptr(), d_wsr.dev_ptr(), M, topk, f32, 4u);
                        return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                    };
                    for (bool f32 : {true, false}) {
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1);
                        exl3_w4a8_moe_set_noatomic_override_for_test(0);
                        const auto ref = fwd(f32);
                        exl3_w4a8_moe_set_noatomic_override_for_test(1);
                        const uint64_t b0 = p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic);
                        const auto     y  = fwd(f32);
                        if (p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic) != b0) ++cnt_bad;
                        d_fb += diff_u32(y, ref);
                    }
                });
                reset_hooks();
                CHECK(cnt_bad == 0u);
                CHECK(nonfinite == 0u);
                CHECK(d_fb == 0u);
                CHECK(na_runs > 0u);
                std::printf("  ok   p16w7 moe_noatomic cb=%u kb=%u/%u/%u launches=%zu worst_rel_l2=%g fallback_diff=%zu "
                            "nonfinite=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, na_runs, worst, d_fb, nonfinite, cnt_bad);
            }
        }

        // ---- (G3) DEDUP_WMMA_FUSED 1 vs 0 ---------------------------------------------------------------------------
        {
            const struct {
                uint8_t  cbg, cbd;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u},
                        {kExl3CodebookMul24, kExl3CodebookMul24, 6u, 5u, 6u},
                        {kExl3CodebookMul24, kExl3CodebookMul1, 5u, 6u, 4u}, // mul1 down: offset-binary `dedup_w2_wmma`
                        {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 5u, 5u}};  // mul1 gate / up: old chains (no count)
            const struct {
                uint32_t E, topk, K, I, N;
            } shapes[] = {
                {16u, 4u, 2048u, 512u, 512u},  // two K-halves, I = 512 (4 strips)
                {3u, 4u, 2048u, 256u, 768u},   // few experts: > 16 rows per expert -> multi-tile experts, odd column-block count
                {6u, 8u, 1024u, 256u, 2048u},  // one K-half, P = 128 at M = 16
                {8u, 2u, 1024u, 512u, 512u},   // K = 1024, I = 512
            };
            constexpr uint32_t M_max = 16u;
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}, {0, false}};
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, cnt_bad = 0u, fused_runs = 0u;
                    with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, true,
                             [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                 const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                                 uint64_t ws_bytes) {
                        const uint32_t N = sh.N, topk = sh.topk;
                        DeviceBuffer   d_wsp = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 3)
                        DeviceBuffer   d_wsr = dalloc(ws_bytes); // poisoned before every call
                        DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);
                        auto fwd = [&](const DeviceBuffer& ws, uint32_t M) {
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        auto set_route = [&](int fused, int i64) {
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                            exl3_w4a8_set_preq_override_for_test(0); // the SIMT `dedup_w13` + `dedup_w2` reference chain
                            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(fused);
                            exl3_w4a8_moe_set_i64_override_for_test(i64);
                        };
                        const auto k_f = Exl3W4A8P15Kernel::kDedupWmmaFused;
                        for (uint32_t M : {4u, 5u, 8u, 12u, 16u}) {
                            for (const auto& rc : runs) {
                                const DeviceBuffer& ws = rc.persist ? d_wsp : d_wsr;
                                set_route(0, rc.i64);
                                if (!rc.persist) poison(d_wsr, ws_bytes);
                                const uint64_t a0  = p15_count(k_f);
                                const auto     ref = fwd(ws, M);
                                if (p15_count(k_f) != a0) ++cnt_bad; // FUSED = 0 never counts
                                set_route(1, rc.i64);
                                if (!rc.persist) poison(d_wsr, ws_bytes);
                                const uint64_t b0 = p15_count(k_f);
                                const auto     y  = fwd(ws, M);
                                const uint64_t dc = p15_count(k_f) - b0;
                                if (dc != ((cf.cbg == kExl3CodebookMul24 && M >= 5u) ? 1u : 0u)) ++cnt_bad;
                                fused_runs += static_cast<size_t>(dc);
                                const size_t d = diff_u32(y, ref);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w7 dedup_wmma_fused cbg=%u cbd=%u kb=%u/%u/%u E=%u topk=%u K=%u "
                                                 "I=%u N=%u M=%u i64=%d diff=%zu\n",
                                                 cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M,
                                                 rc.i64, d);
                                }
                                d_out += d;
                            }
                        }
                        // [P16-W8] The default is now 0 (opt-in): with the env knob unset the default route (no override) must
                        // take the SIMT chain (`kDedupWmmaFused` never moves) and equal the explicit 0 run bitwise.
                        if (env_unset("MAGNETO_EXL3_W4A8_DEDUP_WMMA_FUSED")) {
                            for (uint32_t M : {5u, 12u}) {
                                set_route(0, 1);
                                poison(d_wsr, ws_bytes);
                                const auto ref = fwd(d_wsr, M);
                                set_route(-1, 1);
                                poison(d_wsr, ws_bytes);
                                const uint64_t e0 = p15_count(k_f);
                                const auto     y  = fwd(d_wsr, M);
                                if (p15_count(k_f) != e0) ++cnt_bad; // default = SIMT chain
                                d_out += diff_u32(y, ref);
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK((cf.cbg != kExl3CodebookMul24) || fused_runs > 0u);
                    std::printf("  ok   p16w7 dedup_wmma_fused cbg=%u cbd=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u diff=%zu "
                                "fused_launches=%zu count_mismatch=%zu\n",
                                cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, d_out, fused_runs,
                                cnt_bad);
                }
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        // (H) [P16-W8]
        //   (H1) SIMT dedup MoE (PREQ = 0, DEDUP_FUSED = 0, DEDUP_WMMA_FUSED = 0), M = 5..9: `DEDUP_TILE4` 1 vs 0 (M = 5..8 run
        //        4- vs 8-pair tiles; M = 9 keeps the `TILE4_MAX_M` rule -> counter delta 0) and `DEDUP_CNT1` 1 vs 0 under BOTH
        //        tile sizes, OPT2 0 / 1 (OPT2 covers `kBatchQ` / `kSepSm`, whose body also folds for `cnt == 1`). Id patterns:
        //        (0) every token routes ONE pair to expert 7 (`cnt = M` = 5..9 -> split into <= 4-pair tiles, incl. a 1-pair
        //        remainder), (1) every pair a distinct expert (all `cnt == 1`), (2) mixed `cnt` = 6 / 2 / 3 / 1 ..., (3) the
        //        regular `with_moe` spread. Bitwise on `y`, MOE_I64 1 (poisoned) / 3 (persistent); the counters assert both
        //        sides ran the SIMT chain (`kDedupWmmaFused` unmoved) with the intended tile / fast-path knobs.
        //   (H2) `ROTQ_CACHE` 1 vs 0 (K = 2048 grouped prefill; P = 5600 / 8192 pairs over 2048 blocks -> 2..4 expert-sorted pairs
        //        per block, expert transitions every 175 / 256 pairs, dropped ids), `mul24` (`<false>`) + `mul1` (`<true>`).
        //   (H3) `PREFILL_W8` 1 vs 0: BM = 128 8-wave `dense_gemm` (ping-pong epilogue), M = 257 / 300 / 383 (odd + partial strips).
        //   (H4) `PREFILL_W8` 1 vs 0: `moe_wmma_w2_bm128_8w` (cross-`kg` trellis prefetch, I = 512 = 4 `kg`, + ping-pong epilogue),
        //        int32 + replay / int64 / non-atomic `ypair` modes, partial tiles.
        // ------------------------------------------------------------------------------------------------------------
        // ---- (H1) DEDUP_TILE4 / DEDUP_CNT1 ----------------------------------------------------------------------------
        {
            const struct {
                uint8_t  cbg, cbd;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u},
                        {kExl3CodebookMul24, kExl3CodebookMul24, 6u, 5u, 6u},
                        {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 5u, 5u}};
            const struct {
                uint32_t E, topk, K, I, N;
            } shapes[] = {
                {32u, 4u, 2048u, 256u, 512u}, // two K-halves; E >= P so every pair can sit on its own expert
                {32u, 4u, 1024u, 512u, 768u}, // one K-half, 4 `kg`, odd column-block count (6)
            };
            constexpr uint32_t M_lo = 5u, M_hi = 9u, M_max = 9u;
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}};
            const struct {
                int ta, ca, tb, cc; // side A / side B (DEDUP_TILE4, DEDUP_CNT1)
            } prs[] = {{0, 0, 1, 1}, {0, 1, 1, 1}, {0, 0, 0, 1}, {1, 0, 1, 1}};
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, cnt_bad = 0u, t4_runs = 0u, c1_runs = 0u, o2_runs = 0u, n_cmp = 0u;
                    with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, false,
                             [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                 const DeviceBuffer& d_x, const DeviceBuffer& /*d_ids*/, const DeviceBuffer& d_wts,
                                 uint64_t ws_bytes) {
                        const uint32_t E = sh.E, N = sh.N, topk = sh.topk;
                        DeviceBuffer   d_wsp = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 3)
                        DeviceBuffer   d_wsr = dalloc(ws_bytes); // poisoned before every call
                        DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);
                        auto fwd = [&](const DeviceBuffer& ids_buf, const DeviceBuffer& ws, uint32_t M) {
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), ids_buf.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        auto make_ids = [&](int pat) {
                            std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
                            for (uint32_t p = 0u; p < M_max * topk; ++p) {
                                const uint32_t m = p / topk, k = p % topk;
                                int32_t        v = 0;
                                if (pat == 0)      v = (k == 0u) ? 7 : -1;
                                else if (pat == 1) v = static_cast<int32_t>(p % E);
                                else if (pat == 2) v = (p < 6u) ? 0 : ((p < 8u) ? 1 : ((p < 11u) ? 2 : static_cast<int32_t>(3u + (p - 11u) % (E - 3u))));
                                else               v = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                                ids[p] = v;
                            }
                            return ids;
                        };
                        auto set_route = [&](int t4, int c1, int opt2, int i64) {
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0); // would bypass the SIMT chain under test
                            exl3_w4a8_set_preq_override_for_test(0);                 // fused `dedup_w13` (+ `dedup_w2`)
                            exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_opt2_override_for_test(opt2);
                            exl3_w4a8_set_dedup_tile4_override_for_test(t4);
                            exl3_w4a8_moe_set_dedup_cnt1_override_for_test(c1);
                            exl3_w4a8_moe_set_i64_override_for_test(i64);
                        };
                        // One launch under (t4, c1, opt2, i64): output bits + counter-delta assertions.
                        auto side = [&](const DeviceBuffer& ids_buf, bool persist, uint32_t M, int i64, int opt2, int t4,
                                        int c1) {
                            const DeviceBuffer& ws = persist ? d_wsp : d_wsr;
                            set_route(t4, c1, opt2, i64);
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t a_t4 = p15_count(Exl3W4A8P15Kernel::kDedupTile4);
                            const uint64_t a_c1 = p15_count(Exl3W4A8P15Kernel::kDedupCnt1);
                            const uint64_t a_o2 = p15_count(Exl3W4A8P15Kernel::kDedupOpt2);
                            const uint64_t a_wf = p15_count(Exl3W4A8P15Kernel::kDedupWmmaFused);
                            auto           y    = fwd(ids_buf, ws, M);
                            const uint64_t d_t4 = p15_count(Exl3W4A8P15Kernel::kDedupTile4) - a_t4;
                            const uint64_t d_c1 = p15_count(Exl3W4A8P15Kernel::kDedupCnt1) - a_c1;
                            const uint64_t d_o2 = p15_count(Exl3W4A8P15Kernel::kDedupOpt2) - a_o2;
                            const uint64_t d_wf = p15_count(Exl3W4A8P15Kernel::kDedupWmmaFused) - a_wf;
                            if (d_t4 != ((t4 == 1 && M <= 8u) ? 1u : 0u)) ++cnt_bad;
                            if (d_c1 != ((c1 == 1) ? 1u : 0u)) ++cnt_bad;
                            if (d_o2 != ((opt2 == 1) ? 1u : 0u)) ++cnt_bad;
                            if (d_wf != 0u) ++cnt_bad;
                            t4_runs += static_cast<size_t>(d_t4);
                            c1_runs += static_cast<size_t>(d_c1);
                            o2_runs += static_cast<size_t>(d_o2);
                            return y;
                        };
                        for (int pat = 0; pat < 4; ++pat) {
                            const DeviceBuffer d_ids2 = dup(make_ids(pat));
                            for (int opt2 : {0, 1}) {
                                for (uint32_t M = M_lo; M <= M_hi; ++M) {
                                    for (const auto& rc : runs) {
                                        for (const auto& pr : prs) {
                                            const auto   ref = side(d_ids2, rc.persist, M, rc.i64, opt2, pr.ta, pr.ca);
                                            const auto   y   = side(d_ids2, rc.persist, M, rc.i64, opt2, pr.tb, pr.cc);
                                            const size_t d   = diff_u32(y, ref);
                                            ++n_cmp;
                                            if (d != 0u) {
                                                std::fprintf(stderr,
                                                             "  FAIL p16w8 dedup_tile4_cnt1 cbg=%u cbd=%u kb=%u/%u/%u E=%u topk=%u K=%u "
                                                             "I=%u N=%u pat=%d opt2=%d M=%u i64=%d A=(%d,%d) B=(%d,%d) diff=%zu\n",
                                                             cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I,
                                                             sh.N, pat, opt2, M, rc.i64, pr.ta, pr.ca, pr.tb, pr.cc, d);
                                            }
                                            d_out += d;
                                        }
                                    }
                                }
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(t4_runs > 0u);
                    CHECK(c1_runs > 0u);
                    CHECK(o2_runs > 0u);
                    std::printf("  ok   p16w8 dedup_tile4_cnt1 cbg=%u cbd=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u cmp=%zu diff=%zu "
                                "tile4_launches=%zu cnt1_launches=%zu opt2_launches=%zu count_mismatch=%zu\n",
                                cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, n_cmp, d_out, t4_runs,
                                c1_runs, o2_runs, cnt_bad);
                }
            }
        }

        // ---- (H2) ROTQ_CACHE 1 vs 0 ----------------------------------------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            constexpr uint32_t E = 32u, topk = 8u, K = 2048u, I = 256u, N = 512u, M_max = 1024u;
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}};
            for (const auto& cf : cfgs) {
                size_t d_out = 0u, nonfinite = 0u, cnt_bad = 0u, n_runs = 0u;
                with_moe(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M_max, true,
                         [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                             const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                             uint64_t ws_bytes) {
                    DeviceBuffer d_wsp = dalloc(ws_bytes); // persistent: zeroed once
                    DeviceBuffer d_wsr = dalloc(ws_bytes); // poisoned before every call
                    DeviceBuffer d_y   = dalloc(uint64_t(M_max) * N * 4u);
                    auto fwd = [&](const DeviceBuffer& ws, uint32_t M) {
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                     d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                        return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                    };
                    auto set_route = [&](int cache, int i64) { // grouped BM = 128 prefill route, noatomic pinned OFF
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1);
                        exl3_w4a8_moe_set_noatomic_override_for_test(0);
                        exl3_w4a8_moe_set_rotq_cache_override_for_test(cache);
                        exl3_w4a8_moe_set_i64_override_for_test(i64);
                    };
                    for (uint32_t M : {1024u, 700u}) {
                        for (const auto& rc : runs) {
                            const DeviceBuffer& ws = rc.persist ? d_wsp : d_wsr;
                            set_route(0, rc.i64);
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t a_c = p15_count(Exl3W4A8P15Kernel::kRotQCache);
                            const uint64_t a_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                            const auto     ref = fwd(ws, M);
                            if (p15_count(Exl3W4A8P15Kernel::kRotQCache) != a_c) ++cnt_bad; // CACHE = 0 never counts
                            if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) - a_r != 1u) ++cnt_bad; // same pipelined kernel
                            set_route(1, rc.i64);
                            if (!rc.persist) poison(d_wsr, ws_bytes);
                            const uint64_t b_c = p15_count(Exl3W4A8P15Kernel::kRotQCache);
                            const uint64_t b_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                            const auto     y   = fwd(ws, M);
                            if (p15_count(Exl3W4A8P15Kernel::kRotQCache) - b_c != 1u) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) - b_r != 1u) ++cnt_bad;
                            ++n_runs;
                            const size_t d = diff_u32(y, ref);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p16w8 rotq_cache cb=%u kb=%u/%u/%u M=%u i64=%d diff=%zu\n", cf.cb,
                                             cf.kbg, cf.kbu, cf.kbd, M, rc.i64, d);
                            }
                            d_out += d;
                            for (uint32_t w : y) nonfinite += finite(static_cast<double>(__builtin_bit_cast(float, w))) ? 0u : 1u;
                        }
                    }
                });
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(nonfinite == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(n_runs > 0u);
                std::printf("  ok   p16w8 rotq_cache cb=%u kb=%u/%u/%u runs=%zu diff=%zu nonfinite=%zu count_mismatch=%zu\n", cf.cb,
                            cf.kbg, cf.kbu, cf.kbd, n_runs, d_out, nonfinite, cnt_bad);
            }
        }

        // ---- (H3) PREFILL_W8 1 vs 0: BM = 128 8-wave dense_gemm --------------------------------------------------------
        {
            const struct {
                uint32_t kb;
                uint8_t  cb;
            } cfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}, {5u, kExl3CodebookMul1}, {8u, kExl3CodebookMul1}};
            const std::pair<uint32_t, uint32_t> shapes[] = {{1024u, 1280u}, {512u, 256u}};
            constexpr uint32_t                  M_max    = 383u;
            const uint32_t                      Ms[]     = {257u, 300u, 383u, 100u}; // 100: the BM = 64 route (never counts)
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    const uint32_t K = sh.first, N = sh.second;
                    const auto     tr  = rand_trellis(r, K, N, cf.kb);
                    const auto     suh = rand_f16_signs(r, K);
                    const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto     x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

                    DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                    const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                    DeviceBuffer   d_ws     = dalloc(ws_bytes);
                    DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);
                    auto run = [&](uint32_t M, bool f32) {
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                        return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                    };
                    size_t d_out = 0u, cnt_bad = 0u, runs_pp = 0u;
                    for (uint32_t M : Ms) {
                        for (bool f32 : {true, false}) {
                            reset_hooks();
                            exl3_w4a8_set_dense_8w_override_for_test(1);
                            exl3_w4a8_set_prefill_w8_override_for_test(0);
                            const uint64_t r8 = p15_count(Exl3W4A8P15Kernel::kDense8w), rp = p15_count(Exl3W4A8P15Kernel::kPrefillW8);
                            const auto     ref = run(M, f32);
                            if (p15_count(Exl3W4A8P15Kernel::kDense8w) - r8 != ((M > 256u) ? 1u : 0u)) ++cnt_bad; // still 8-wave
                            if (p15_count(Exl3W4A8P15Kernel::kPrefillW8) != rp) ++cnt_bad;                       // W8 = 0 never counts
                            exl3_w4a8_set_prefill_w8_override_for_test(1);
                            const uint64_t c8 = p15_count(Exl3W4A8P15Kernel::kDense8w), cp = p15_count(Exl3W4A8P15Kernel::kPrefillW8);
                            const auto     y  = run(M, f32);
                            const uint64_t dp = p15_count(Exl3W4A8P15Kernel::kPrefillW8) - cp;
                            if (p15_count(Exl3W4A8P15Kernel::kDense8w) - c8 != ((M > 256u) ? 1u : 0u)) ++cnt_bad;
                            if (dp != ((M > 256u) ? 1u : 0u)) ++cnt_bad; // the tuned kernel ran exactly on the BM = 128 route
                            runs_pp += static_cast<size_t>(dp);
                            const size_t d = diff_u32(y, ref);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p16w8 prefill_w8_dense cb=%u kb=%u K=%u N=%u M=%u f32=%d diff=%zu\n",
                                             cf.cb, cf.kb, K, N, M, f32 ? 1 : 0, d);
                            }
                            d_out += d;
                        }
                    }
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(runs_pp > 0u);
                    std::printf("  ok   p16w8 prefill_w8_dense cb=%u kb=%u K=%u N=%u diff=%zu tuned_launches=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kb, K, N, d_out, runs_pp, cnt_bad);
                }
            }
        }

        // ---- (H3-stress) [P16-W9] M = 1024 production prefill determinism & 0-bit-diff stress test --------------------
        {
            const struct {
                uint32_t kb;
                uint8_t  cb;
            } cfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}};
            const std::pair<uint32_t, uint32_t> shapes[] = {{2048u, 6144u}, {2048u, 2048u}};
            constexpr uint32_t                  M        = 1024u;
            constexpr uint32_t                  kReps    = 16u;
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    const uint32_t K = sh.first, N = sh.second;
                    const auto     tr  = rand_trellis(r, K, N, cf.kb);
                    const auto     suh = rand_f16_signs(r, K);
                    const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto     x   = rand_bf16(r, static_cast<size_t>(M) * K, 0.7);

                    DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                    const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M, K, N);
                    DeviceBuffer   d_ws     = dalloc(ws_bytes);
                    DeviceBuffer   d_y      = dalloc(uint64_t(M) * N * 2u);
                    auto run = [&]() {
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M) * N * 2u));
                        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, false, 4u, false);
                        return dl_bits(d_y, static_cast<size_t>(M) * N, false);
                    };

                    reset_hooks();
                    exl3_w4a8_set_dense_8w_override_for_test(1);
                    exl3_w4a8_set_prefill_w8_override_for_test(0);
                    const auto ref = run();

                    size_t d_total = 0u, bad_cnt = 0u;
                    exl3_w4a8_set_prefill_w8_override_for_test(1);
                    for (uint32_t rep = 0u; rep < kReps; ++rep) {
                        const uint64_t c8 = p15_count(Exl3W4A8P15Kernel::kDense8w);
                        const uint64_t cp = p15_count(Exl3W4A8P15Kernel::kPrefillW8);
                        const auto     y  = run();
                        if (p15_count(Exl3W4A8P15Kernel::kDense8w) - c8 != 1u) ++bad_cnt;
                        if (p15_count(Exl3W4A8P15Kernel::kPrefillW8) - cp != 1u) ++bad_cnt;
                        const size_t d = diff_u32(y, ref);
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL p16w9 prefill_w8_dense_stress cb=%u kb=%u K=%u N=%u M=%u rep=%u diff=%zu\n",
                                         cf.cb, cf.kb, K, N, M, rep, d);
                        }
                        d_total += d;
                    }
                    reset_hooks();
                    CHECK(d_total == 0u);
                    CHECK(bad_cnt == 0u);
                    std::printf("  ok   p16w9 prefill_w8_dense_stress cb=%u kb=%u K=%u N=%u M=%u reps=%u diff=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kb, K, N, M, kReps, d_total, bad_cnt);
                }
            }
        }

        // ---- (H4) PREFILL_W8 1 vs 0: moe_wmma_w2_bm128_8w ----------------------------------------------------------------
        {
            const struct {
                uint8_t  cbg, cbd;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u},
                        {kExl3CodebookMul24, kExl3CodebookMul24, 6u, 5u, 6u},
                        {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 4u, 6u}};
            const struct {
                uint32_t K, I, N;
                int      noatomic; // 1: K >= N -> the non-atomic `ypair` route (`kYpair`)
            } shapes[] = {{1024u, 512u, 512u, 0}, {2048u, 512u, 2048u, 1}};
            constexpr uint32_t E = 4u, topk = 4u, M_max = 300u;
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}, {0, false}};
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, cnt_bad = 0u, n_pp = 0u;
                    with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, E, topk, sh.K, sh.I, sh.N, M_max, true,
                             [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                 const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                                 uint64_t ws_bytes) {
                        const uint32_t N = sh.N;
                        DeviceBuffer   d_wsp = dalloc(ws_bytes);
                        DeviceBuffer   d_wsr = dalloc(ws_bytes);
                        DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);
                        auto fwd = [&](const DeviceBuffer& ws, uint32_t M) {
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        auto set_route = [&](int w8, int i64) { // BM = 128, 8-wave kernels, grouped (non-dedup) route
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(0);
                            exl3_w4a8_moe_set_bm128_override_for_test(1);
                            exl3_w4a8_moe_set_moe_8w_override_for_test(1);
                            exl3_w4a8_moe_set_bk32_override_for_test(1);
                            exl3_w4a8_moe_set_noatomic_override_for_test(sh.noatomic);
                            exl3_w4a8_moe_set_i64_override_for_test(i64);
                            exl3_w4a8_set_prefill_w8_override_for_test(w8);
                        };
                        for (uint32_t M : {80u, 300u}) {
                            for (const auto& rc : runs) {
                                if (sh.noatomic != 0 && rc.i64 != 3) continue; // the non-atomic route needs the int32 modes
                                const bool          persist = rc.persist && sh.noatomic == 0;
                                const DeviceBuffer& ws      = persist ? d_wsp : d_wsr;
                                // [kPrefillW8, kMoeW2Bm128_8w, kMoeW13Bm128_8w, kMoeNoAtomic] deltas of one launch
                                auto one = [&](int w8, std::vector<uint32_t>& out) {
                                    set_route(w8, rc.i64);
                                    if (!persist) poison(d_wsr, ws_bytes);
                                    const uint64_t a_p = p15_count(Exl3W4A8P15Kernel::kPrefillW8);
                                    const uint64_t a_2 = p15_count(Exl3W4A8P15Kernel::kMoeW2Bm128_8w);
                                    const uint64_t a_1 = p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w);
                                    const uint64_t a_n = p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic);
                                    out                = fwd(ws, M);
                                    if (p15_count(Exl3W4A8P15Kernel::kPrefillW8) - a_p != ((w8 == 1) ? 1u : 0u)) ++cnt_bad;
                                    if (p15_count(Exl3W4A8P15Kernel::kMoeW2Bm128_8w) - a_2 != 1u) ++cnt_bad; // 8-wave in both
                                    if (p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w) - a_1 != 1u) ++cnt_bad;
                                    if (p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic) - a_n != ((sh.noatomic != 0) ? 1u : 0u)) ++cnt_bad;
                                    if (w8 == 1) ++n_pp;
                                };
                                std::vector<uint32_t> ref, y;
                                one(0, ref);
                                one(1, y);
                                const size_t d = diff_u32(y, ref);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w8 prefill_w8_moe_w2 cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u N=%u M=%u "
                                                 "i64=%d noatomic=%d diff=%zu\n",
                                                 cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.N, M, rc.i64,
                                                 sh.noatomic, d);
                                }
                                d_out += d;
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(n_pp > 0u);
                    std::printf("  ok   p16w8 prefill_w8_moe_w2 cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u N=%u noatomic=%d diff=%zu "
                                "tuned_launches=%zu count_mismatch=%zu\n",
                                cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.N, sh.noatomic, d_out, n_pp, cnt_bad);
                }
            }
        }

        // ---- (I1) [P16-W9] W13_W9 1 vs 0 (+ PREFILL_W8 1 vs 0 on the `[4]`-swizzled w2) ---------------------------------
        // Grouped routed MoE (dedup off, BM = 128, 8-wave kernels, BK = 32): `moe_wmma_w13_bm128_8w<.., kW9>` (swizzled `x` staging
        // + ping-pong epilogue) and `moe_wmma_w2_bm128_8w<.., kPp>` (unpadded swizzled `[4]` weight staging) vs the legacy kernels
        // (W13_W9 = 0, PREFILL_W8 = 0), bitwise on `y`. M tokens x topk 4 over 4 experts -> ~M rows per expert: M = 40 (one partial
        // tile, 3 strips = odd strip count), 128 / 256 (full tiles), 300 (tail tile). `mul24` (zero-`sum_a`, `cb = 3`) and `mul1`
        // (offset-binary + `sum` fixup, `cb = 2`), dropped (-1) ids, MOE_I64 1 (poisoned ws). Counter deltas asserted.
        {
            const struct {
                uint8_t  cbg, cbd;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, kExl3CodebookMul24, 6u, 6u, 4u},
                        {kExl3CodebookMul24, kExl3CodebookMul24, 4u, 5u, 6u},
                        {kExl3CodebookMul1, kExl3CodebookMul1, 5u, 4u, 6u},
                        {kExl3CodebookMul1, kExl3CodebookMul1, 6u, 6u, 6u}};
            const struct {
                uint32_t K, I, N;
            } shapes[] = {{2048u, 512u, 512u}, {1024u, 256u, 384u}};
            constexpr uint32_t E = 4u, topk = 4u, M_max = 300u;
            const uint32_t     Mw9[] = {40u, 128u, 256u, 300u};
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, cnt_bad = 0u, n_w9 = 0u, n_pp = 0u;
                    with_moe(cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, E, topk, sh.K, sh.I, sh.N, M_max, true,
                             [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                 const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                                 uint64_t ws_bytes) {
                        const uint32_t N   = sh.N;
                        DeviceBuffer   d_ws = dalloc(ws_bytes);
                        DeviceBuffer   d_y  = dalloc(uint64_t(M_max) * N * 4u);
                        auto fwd = [&](uint32_t M, int w9, int w8, std::vector<uint32_t>& out) {
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(0);
                            exl3_w4a8_moe_set_bm128_override_for_test(1);
                            exl3_w4a8_moe_set_moe_8w_override_for_test(1);
                            exl3_w4a8_moe_set_bk32_override_for_test(1);
                            exl3_w4a8_moe_set_noatomic_override_for_test(0);
                            exl3_w4a8_moe_set_i64_override_for_test(1);
                            exl3_w4a8_moe_set_w13_w9_override_for_test(w9);
                            exl3_w4a8_set_prefill_w8_override_for_test(w8);
                            poison(d_ws, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            const uint64_t a9 = p15_count(Exl3W4A8P15Kernel::kW13W9);
                            const uint64_t a8 = p15_count(Exl3W4A8P15Kernel::kPrefillW8);
                            const uint64_t a1 = p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w);
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 4u);
                            out = dl_bits(d_y, static_cast<size_t>(M) * N, true);
                            if (p15_count(Exl3W4A8P15Kernel::kW13W9) - a9 != ((w9 == 1) ? 1u : 0u)) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kPrefillW8) - a8 != ((w8 == 1) ? 1u : 0u)) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kMoeW13Bm128_8w) - a1 != 1u) ++cnt_bad; // 8-wave w13 in every variant
                            if (w9 == 1) ++n_w9;
                            if (w8 == 1) ++n_pp;
                        };
                        for (uint32_t M : Mw9) {
                            std::vector<uint32_t> ref;
                            fwd(M, 0, 0, ref); // legacy: padded `[6]` w2 weights, 2-barrier epilogues, unswizzled w13 `x`
                            for (const auto& v : {std::pair<int, int>{1, 0}, std::pair<int, int>{0, 1}, std::pair<int, int>{1, 1}}) {
                                std::vector<uint32_t> y;
                                fwd(M, v.first, v.second, y);
                                const size_t d = diff_u32(y, ref);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w9 w13_w9 cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u N=%u M=%u w9=%d w8=%d diff=%zu\n",
                                                 cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.N, M, v.first, v.second, d);
                                }
                                d_out += d;
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(n_w9 > 0u);
                    CHECK(n_pp > 0u);
                    std::printf("  ok   p16w9 w13_w9+w2_pp cbg=%u cbd=%u kb=%u/%u/%u K=%u I=%u N=%u diff=%zu w9_launches=%zu "
                                "pp_launches=%zu count_mismatch=%zu\n",
                                cf.cbg, cf.cbd, cf.kbg, cf.kbu, cf.kbd, sh.K, sh.I, sh.N, d_out, n_w9, n_pp, cnt_bad);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (I) [P16-W9] `MAGNETO_EXL3_W4A8_HADQ_REG` 1 vs 0: register-only zero-`sum_a` quantizers (`K <= 4096`), bitwise on the WHOLE
    //     quantizer-visible workspace prefix (`done`, `a_i8`, `a_scale`, untouched `sum_a` poison) and on `y`.
    //   (I2) single target `launch_exl3_w4a8_dense` (BM16_FUSED = 0 -> unfused `had_quant[_nosum]` chain, SK = 1): K = 512 / 1024 /
    //        2048 (`kMaxIt = 2`, partial + full lane chunks) / 4096 (`kMaxIt = 4`), M = 1 (`had_quant_m1` / fused GEMV: never
    //        reaches the quantizer under test), 8 (SIMT), 17 (WMMA `bm16`), 128 (GEMM; BM = 64 route). Inputs: random, mixed (zero rows,
    //        NaN / Inf rows) and an all-zero batch. `kHadqReg` moves exactly once for `mul24` M >= 2 (never for `mul1`, which needs
    //        `sum_a`, nor with HADQ_REG = 0). Workspace `done` starts as a non-zero sentinel (0x5A..): quantizer block 0 must zero it.
    //        `launch_exl3_w4a8_preq` (M >= 2, `mul24`): `need_sum_a = true` keeps `had_quant`; `false` runs the nosum / register
    //        quantizer (kHadqReg +1 with HADQ_REG = 1). Both: whole workspace + `launch_exl3_w4a8_dense_preq` output identical.
    //   (I3) multi target `launch_exl3_w4a8_dense_multi` (count 2 / 3 / 4, MULTI = 1, MULTI_FUSED = 0 -> the 2-launch chain for
    //        M = 2..63; M = 128 falls back to sequential `dense`): same K / M grid, mixed targets (target 1 writes BF16).
    // ------------------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}, {5u, kExl3CodebookMul1}};
        const uint32_t     Ks[]  = {512u, 1024u, 2048u, 4096u};
        const uint32_t     Ms[]  = {1u, 8u, 17u, 128u};
        constexpr uint32_t M_max = 128u;
        auto dl_ws = [&](const DeviceBuffer& ws, uint64_t bytes) {
            sync();
            return dl<uint32_t>(ws.view(), static_cast<size_t>(bytes / 4u));
        };
        auto align256 = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
        // Mixed batch: zero rows 0 / 3 / 8 / 17 (present for M = 1 / 8 / 17 / 128), NaN in row 1, +Inf in row 2.
        auto make_mix = [&](std::vector<uint16_t> x, uint32_t K) {
            for (uint32_t row : {0u, 3u, 8u, 17u}) {
                std::fill(x.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(row) * K),
                          x.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(row + 1u) * K), static_cast<uint16_t>(0u));
            }
            x[static_cast<size_t>(1u) * K + 7u]   = 0x7FC0u; // quiet NaN
            x[static_cast<size_t>(2u) * K + 100u] = 0x7F80u; // +Inf
            return x;
        };

        // ---- (I2) single target ----
        {
            constexpr uint32_t N = 256u;
            size_t             d_out = 0u, done_bad = 0u, cnt_bad = 0u, reg_runs = 0u, preq_diff = 0u;
            for (const auto& cf : cfgs) {
                for (uint32_t K : Ks) {
                    const auto tr  = rand_trellis(r, K, N, cf.kb);
                    const auto suh = rand_f16_signs(r, K);
                    const auto svh = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto xr  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                    std::vector<DeviceBuffer> d_xs;
                    d_xs.push_back(dup(xr));
                    d_xs.push_back(dup(make_mix(xr, K)));
                    d_xs.push_back(dup(std::vector<uint16_t>(static_cast<size_t>(M_max) * K, 0u)));
                    DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh);
                    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                    const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                    DeviceBuffer   d_ws     = dalloc(ws_bytes);
                    DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);
                    const bool     zs       = (cf.cb == kExl3CodebookMul24);

                    auto run = [&](const DeviceBuffer& dx, uint32_t M, bool f32, int hadq, std::vector<uint32_t>& wsw,
                                   uint64_t& dc) {
                        reset_hooks();
                        exl3_w4a8_set_bm16_fused_override_for_test(0); // unfused quantizer + consumer chain
                        exl3_w4a8_set_sk_override_for_test(1);         // SK = 1: consumers never touch `done`
                        exl3_w4a8_set_hadq_reg_override_for_test(hadq);
                        poison(d_ws, ws_bytes); // `done` = non-zero sentinel 0x5A5A5A5A
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                        const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kHadqReg);
                        launch_exl3_w4a8_dense(st, dx.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                        wsw = dl_ws(d_ws, ws_bytes);
                        dc  = p15_count(Exl3W4A8P15Kernel::kHadqReg) - c0;
                        return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                    };

                    for (size_t xi = 0u; xi < d_xs.size(); ++xi) {
                        for (uint32_t M : Ms) {
                            for (bool f32 : {true, false}) {
                                std::vector<uint32_t> ws0, ws1;
                                uint64_t              dc0 = 0u, dc1 = 0u;
                                const auto            ref = run(d_xs[xi], M, f32, 0, ws0, dc0);
                                const auto            y   = run(d_xs[xi], M, f32, 1, ws1, dc1);
                                if (dc0 != 0u) ++cnt_bad;                                     // legacy never counts
                                if (dc1 != ((zs && M >= 2u) ? 1u : 0u)) ++cnt_bad;            // `mul24` quantizer chain only
                                reg_runs += static_cast<size_t>(dc1);
                                const size_t d = diff_u32(y, ref) + diff_u32(ws1, ws0);
                                if (d != 0u) {
                                    std::fprintf(stderr, "  FAIL p16w9 hadq_reg dense cb=%u kb=%u K=%u M=%u x=%zu f32=%d diff=%zu\n",
                                                 cf.cb, cf.kb, K, M, xi, f32 ? 1 : 0, d);
                                }
                                d_out += d;
                                if (M >= 2u) { // the quantizer's block 0 zeroed the sentinel (the quantizer is the only writer)
                                    for (size_t i = 0u; i < 256u; ++i) {
                                        done_bad += (ws0[i] != 0u) ? 1u : 0u;
                                        done_bad += (ws1[i] != 0u) ? 1u : 0u;
                                    }
                                }
                            }
                        }
                    }
                    // `launch_exl3_w4a8_preq` (M >= 2), `mul24` consumers only (`dense_preq` never reads `sum_a` for `mul24`):
                    //   need_sum_a = true : legacy `had_quant` (+ `sum_a`), never the nosum / register kernels -> kHadqReg stays 0.
                    //   need_sum_a = false: `w4_launch_had_quant_nosum` -> kHadqReg moves exactly once under HADQ_REG = 1 (K <= 4096),
                    //                       never with HADQ_REG = 0; `sum_a` stays at the poison (0x5A..) in both.
                    // Whole workspace (`done`, `a_i8`, `a_scale`, `sum_a`) and the `dense_preq` output must be 0-bit-diff.
                    if (zs) {
                        for (bool need_sum : {true, false}) {
                            for (uint32_t M : {8u, 17u, 128u}) {
                                for (bool f32 : {true, false}) {
                                    std::vector<uint32_t> w_a, w_b;
                                    uint64_t              pc[2] = {0u, 0u};
                                    std::vector<uint32_t> yb[2];
                                    for (int hadq = 0; hadq < 2; ++hadq) {
                                        reset_hooks();
                                        exl3_w4a8_set_sk_override_for_test(1); // SK = 1: consumers never touch `done`
                                        exl3_w4a8_set_hadq_reg_override_for_test(hadq);
                                        poison(d_ws, ws_bytes);
                                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                                        const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kHadqReg);
                                        launch_exl3_w4a8_preq(st, d_xs[1].dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K,
                                                              need_sum);
                                        launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                                        (hadq == 0 ? w_a : w_b) = dl_ws(d_ws, ws_bytes);
                                        pc[hadq]                = p15_count(Exl3W4A8P15Kernel::kHadqReg) - c0;
                                        yb[hadq]                = dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                                    }
                                    const size_t d = diff_u32(w_a, w_b) + diff_u32(yb[0], yb[1]);
                                    if (d != 0u) {
                                        std::fprintf(stderr,
                                                     "  FAIL p16w9 hadq_reg preq cb=%u kb=%u K=%u M=%u need_sum=%d f32=%d diff=%zu\n",
                                                     cf.cb, cf.kb, K, M, need_sum ? 1 : 0, f32 ? 1 : 0, d);
                                    }
                                    preq_diff += d;
                                    if (pc[0] != 0u) ++cnt_bad;
                                    if (pc[1] != (need_sum ? 0u : 1u)) ++cnt_bad;
                                    if (!need_sum) reg_runs += static_cast<size_t>(pc[1]);
                                    for (size_t i = 0u; i < 256u; ++i) done_bad += (w_a[i] != 0u || w_b[i] != 0u) ? 1u : 0u;
                                }
                            }
                        }
                    }
                }
            }
            reset_hooks();
            CHECK(d_out == 0u);
            CHECK(done_bad == 0u);
            CHECK(cnt_bad == 0u);
            CHECK(preq_diff == 0u);
            CHECK(reg_runs > 0u);
            std::printf("  ok   p16w9 hadq_reg dense diff=%zu done_nonzero=%zu reg_launches=%zu preq_diff=%zu count_mismatch=%zu\n",
                        d_out, done_bad, reg_runs, preq_diff, cnt_bad);
        }

        // ---- (I3) multi target ----
        {
            const uint32_t     n_all[4] = {2048u, 512u, 384u, 256u};
            constexpr uint32_t max_n    = 2048u;
            size_t             d_out = 0u, done_bad = 0u, cnt_bad = 0u, reg_runs = 0u;
            for (const auto& cf : cfgs) {
                for (uint32_t K : Ks) {
                    std::vector<DeviceBuffer> d_tr, d_suh, d_svh, d_y;
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        d_tr.push_back(dup(rand_trellis(r, K, n_all[t], cf.kb)));
                        d_suh.push_back(dup(rand_f16_signs(r, K)));
                        d_svh.push_back(dup(rand_f16_scales(r, n_all[t], 0.04, 0.16)));
                        d_y.push_back(dalloc(uint64_t(M_max) * n_all[t] * 4u));
                    }
                    const auto                xr = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                    std::vector<DeviceBuffer> d_xs;
                    d_xs.push_back(dup(xr));
                    d_xs.push_back(dup(make_mix(xr, K)));
                    const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, max_n);
                    DeviceBuffer   d_ws     = dalloc(ws_bytes);
                    const bool     zs       = (cf.cb == kExl3CodebookMul24);

                    for (uint32_t count : {2u, 3u, 4u}) {
                        std::vector<Exl3W4A8MultiTarget> tg(count);
                        for (uint32_t t = 0u; t < count; ++t) {
                            tg[t].w = Exl3LinearView{d_tr[t].dev_ptr(), d_suh[t].dev_ptr(), d_svh[t].dev_ptr(), K, n_all[t],
                                                     cf.kb, cf.cb};
                            tg[t].y_out      = d_y[t].dev_ptr();
                            tg[t].out_is_f32 = (t != 1u);
                        }
                        auto run = [&](const DeviceBuffer& dx, uint32_t M, int hadq, std::vector<uint32_t>& wsw, uint64_t& dc) {
                            reset_hooks();
                            exl3_w4a8_set_multi_override_for_test(1);
                            exl3_w4a8_set_atomic_sk_override_for_test(2);
                            exl3_w4a8_set_multi_fused_override_for_test(0); // 2-launch `had_quant_multi` + `dense_bm16_multi` chain
                            exl3_w4a8_set_bm16_fused_override_for_test(0);
                            exl3_w4a8_set_sk_override_for_test(1);
                            exl3_w4a8_set_hadq_reg_override_for_test(hadq);
                            poison(d_ws, ws_bytes);
                            for (uint32_t t = 0u; t < count; ++t) {
                                CHECK_OK(gpu.st->memset_async(d_y[t].view(), 0xA5, uint64_t(M_max) * n_all[t] * 4u));
                            }
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kHadqReg);
                            launch_exl3_w4a8_dense_multi(st, dx.dev_ptr(), tg.data(), count, d_ws.dev_ptr(), M, 2u, false);
                            dc = p15_count(Exl3W4A8P15Kernel::kHadqReg) - c0;
                            // Quantizer-visible prefix: `done` + `count` activation slots + scales / sums (generous bound).
                            const uint64_t pre = std::min<uint64_t>(
                                ws_bytes, 1024u + uint64_t(count) * (align256(uint64_t(M) * K) + 2u * align256(uint64_t(M) * 4u)) +
                                              4096u);
                            wsw = dl_ws(d_ws, pre);
                            std::vector<uint32_t> all;
                            for (uint32_t t = 0u; t < count; ++t) {
                                const auto o = dl_bits(d_y[t], static_cast<size_t>(M) * n_all[t], tg[t].out_is_f32);
                                all.insert(all.end(), o.begin(), o.end());
                            }
                            return all;
                        };
                        for (size_t xi = 0u; xi < d_xs.size(); ++xi) {
                            for (uint32_t M : Ms) {
                                std::vector<uint32_t> ws0, ws1;
                                uint64_t              dc0 = 0u, dc1 = 0u;
                                const auto            ref = run(d_xs[xi], M, 0, ws0, dc0);
                                const auto            y   = run(d_xs[xi], M, 1, ws1, dc1);
                                if (dc0 != 0u) ++cnt_bad;
                                // `mul24`, M >= 2: the multi quantizer (1 launch) or, for M >= 64, `count` sequential `dense` quantizers.
                                if (zs && M >= 2u ? (dc1 < 1u) : (dc1 != 0u)) ++cnt_bad;
                                reg_runs += static_cast<size_t>(dc1);
                                const size_t d = diff_u32(y, ref) + diff_u32(ws1, ws0);
                                if (d != 0u) {
                                    std::fprintf(stderr,
                                                 "  FAIL p16w9 hadq_reg multi cb=%u kb=%u K=%u count=%u M=%u x=%zu diff=%zu\n",
                                                 cf.cb, cf.kb, K, count, M, xi, d);
                                }
                                d_out += d;
                                if (M >= 2u) {
                                    for (size_t i = 0u; i < 256u && i < ws0.size() && i < ws1.size(); ++i) {
                                        done_bad += (ws0[i] != 0u) ? 1u : 0u;
                                        done_bad += (ws1[i] != 0u) ? 1u : 0u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            reset_hooks();
            CHECK(d_out == 0u);
            CHECK(done_bad == 0u);
            CHECK(cnt_bad == 0u);
            CHECK(reg_runs > 0u);
            std::printf("  ok   p16w9 hadq_reg multi diff=%zu done_nonzero=%zu reg_launches=%zu count_mismatch=%zu\n", d_out,
                        done_bad, reg_runs, cnt_bad);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (J) [P16-W10] (all bitwise, launch counters asserted)
    //   (J1) `MAGNETO_EXL3_W4A8_MOE_COMBINE_FUSED` 1 vs 0: `launch_exl3_w4a8_moe_forward_fused` (non-atomic prefill combine folding
    //        `y = routed + sg * shared`) vs the unfused chain (routed F32 + host `r + sg * sh`, `volatile` product = no FMA contraction,
    //        host RNE for BF16): M = 80 / 256 / 512, F32 / BF16 output, F32 / BF16 shared input, in-place `y_out == routed_fallback`
    //        (TP = 2), dropped ids; M = 16 and `NOATOMIC = 0` fall back (false, `y_out` untouched, routed bitwise == plain forward).
    //   (J2) `MAGNETO_EXL3_W4A8_ROTQ_W10` 1 vs 0: grouped MoE prefill at M = 4096, topk = 4 (P = 16384), ROTQ_CACHE 0 / 1, `mul24` /
    //        `mul1`, zero row, (MOE_I64 = 1 only) NaN / Inf rows; `kRotQW10` moves exactly with the knob.
    //   (J3) `MAGNETO_EXL3_W4A8_DEDUP_W10` 1 / 2 / 3 vs 0: SIMT dedup MoE (PREQ = 0, OPT2 = 0) at M = 1 / 4 / 8 / 16, two shapes (one with
    //        an odd column-block count), several routing patterns, DEDUP_CNT1 0 / 1, MOE_I64 1 / 3 / 0; `kDedupW10` moves once per
    //        forward that ran it (never at M = 1 or with the knob off).
    // ------------------------------------------------------------------------------------------------------------
    {
        // One random MoE problem handed to `body(gv, uv, dv, x, ids, wts, ws_bytes)`. `drop`: ids `p % 11 == 10` are -1 and token 5 has
        // ALL its pairs dropped. `special` >= 1: row 3 of `x` is all zero; `special` >= 2: row 9 / 11 carry a quiet NaN / an Inf.
        auto with_moe_j = [&](uint8_t cbg, uint8_t cbd, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t E, uint32_t topk,
                              uint32_t K, uint32_t I, uint32_t N, uint32_t M_max, bool drop, uint32_t special, auto&& body) {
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
                const auto v2 = rand_f16_scales(r, N, 0.05, 0.18);
                std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
                std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
                std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
            }
            auto x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
            if (special >= 1u) {
                for (uint32_t k = 0u; k < K; ++k) x[static_cast<size_t>(3u) * K + k] = 0u;
            }
            if (special >= 2u) {
                x[static_cast<size_t>(9u) * K + 7u]  = 0x7FC0u; // quiet NaN
                x[static_cast<size_t>(11u) * K + 13u] = 0x7F80u; // +Inf
            }
            std::vector<int32_t> ids(M_max * topk);
            std::vector<float>   wts(M_max * topk);
            for (uint32_t m = 0u; m < M_max; ++m) {
                for (uint32_t k = 0u; k < topk; ++k) {
                    const uint32_t p = m * topk + k;
                    ids[p]           = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                    if (drop && ((p % 11u) == 10u || m == 5u)) ids[p] = -1;
                    wts[p] = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
                }
            }
            DeviceBuffer d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
            DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
            DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
            DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
            Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kbg, cbg};
            Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kbu, cbg};
            Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kbd, cbd};
            body(gv, uv, dv, d_x, d_ids, d_wts, exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        };
        auto finite_j = [](uint32_t w) {
            const float f = __builtin_bit_cast(float, w);
            return (f - f) == 0.0f;
        };
        auto count_eq = [](const std::vector<uint32_t>& v, uint32_t word) {
            size_t n = 0u;
            for (uint32_t w : v) n += (w == word) ? 1u : 0u;
            return n;
        };

        // ---- (J1) MOE_COMBINE_FUSED 1 vs 0 ------------------------------------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 5u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            constexpr uint32_t E = 16u, topk = 4u, K = 2048u, I = 512u, N = 2048u, M_max = 512u;
            for (const auto& cf : cfgs) {
                size_t d_out = 0u, d_fb = 0u, cnt_bad = 0u, fused_runs = 0u, untouched_bad = 0u;
                with_moe_j(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, I, N, M_max, true, 0u,
                           [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                               const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                               uint64_t ws_bytes) {
                    const auto            sh_b = rand_bf16(r, static_cast<size_t>(M_max) * N, 1.0);
                    const auto            sg_b = rand_bf16(r, M_max, 1.0);
                    std::vector<float>    sh_f(sh_b.size()), sg_f(sg_b.size());
                    for (size_t i = 0u; i < sh_b.size(); ++i) sh_f[i] = b2f(sh_b[i]);
                    for (size_t i = 0u; i < sg_b.size(); ++i) sg_f[i] = b2f(sg_b[i]);
                    DeviceBuffer d_sh_b = dup(sh_b), d_sh_f = dup(sh_f), d_sg = dup(sg_f);
                    DeviceBuffer d_ws   = dalloc(ws_bytes);
                    const uint64_t yb   = uint64_t(M_max) * N * 4u;
                    DeviceBuffer d_y = dalloc(yb), d_rt = dalloc(yb), d_plain = dalloc(yb);
                    auto set_route = [&](int fused, int noatomic, int i64) {
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1);
                        exl3_w4a8_moe_set_moe_8w_override_for_test(1);
                        exl3_w4a8_moe_set_noatomic_override_for_test(noatomic);
                        exl3_w4a8_moe_set_i64_override_for_test(i64);
                        exl3_w4a8_moe_set_combine_fused_override_for_test(fused);
                    };
                    auto fresh = [&]() { // poisoned workspace + sentinel-filled outputs
                        poison(d_ws, ws_bytes);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_rt.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_plain.view(), 0xA5, yb));
                    };
                    auto launch = [&](uint32_t M, bool sbf, void* y_out, bool f32, void* routed) {
                        return launch_exl3_w4a8_moe_forward_fused(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                                  sbf ? d_sh_b.dev_ptr() : d_sh_f.dev_ptr(), d_sg.dev_ptr(), sbf,
                                                                  y_out, f32, routed, d_ws.dev_ptr(), M, topk, 4u);
                    };
                    const auto k_cf = Exl3W4A8P15Kernel::kMoeCombineFused;
                    const auto k_na = Exl3W4A8P15Kernel::kMoeNoAtomic;
                    for (uint32_t M : {80u, 256u, 512u}) {
                        const size_t MN = static_cast<size_t>(M) * N;
                        for (bool f32 : {true, false}) {
                            for (bool sbf : {false, true}) {
                                // (0) unfused: routed F32 into `d_rt` (`y_out` untouched), folded on the host.
                                set_route(0, 1, 3);
                                fresh();
                                const uint64_t a_cf = p15_count(k_cf), a_na = p15_count(k_na);
                                const bool     ret0 = launch(M, sbf, d_y.dev_ptr(), f32, d_rt.dev_ptr());
                                if (ret0 || p15_count(k_cf) != a_cf || p15_count(k_na) - a_na != 1u) ++cnt_bad;
                                const auto routed = dl_bits(d_rt, MN, true);
                                const auto y_unt  = dl_bits(d_y, MN, f32);
                                if (count_eq(y_unt, f32 ? 0xA5A5A5A5u : 0xA5A5u) != MN) ++untouched_bad;
                                std::vector<uint32_t> expect(MN);
                                for (uint32_t m = 0u; m < M; ++m) {
                                    const float s = sg_f[m];
                                    for (uint32_t n = 0u; n < N; ++n) {
                                        const size_t   i    = static_cast<size_t>(m) * N + n;
                                        volatile float prod = s * sh_f[i];
                                        const float    v    = bits_f32(routed[i]) + prod;
                                        expect[i]           = f32 ? f32_bits(v) : static_cast<uint32_t>(f2b(v));
                                    }
                                }
                                // (1) fused: ONE combine launch writes `y_out`; the F32 routed fallback stays untouched.
                                set_route(1, 1, 3);
                                fresh();
                                const uint64_t b_cf = p15_count(k_cf), b_na = p15_count(k_na);
                                const bool     ret1 = launch(M, sbf, d_y.dev_ptr(), f32, d_rt.dev_ptr());
                                if (!ret1 || p15_count(k_cf) - b_cf != 1u || p15_count(k_na) - b_na != 1u) ++cnt_bad;
                                fused_runs += static_cast<size_t>(p15_count(k_cf) - b_cf);
                                const auto y   = dl_bits(d_y, MN, f32);
                                const auto rt1 = dl_bits(d_rt, MN, true);
                                if (count_eq(rt1, 0xA5A5A5A5u) != MN) ++untouched_bad;
                                const size_t d = diff_u32(y, expect);
                                if (d != 0u) {
                                    std::fprintf(stderr, "  FAIL p16w10 combine_fused cb=%u M=%u f32=%d sbf=%d diff=%zu\n", cf.cb, M,
                                                 f32 ? 1 : 0, sbf ? 1 : 0, d);
                                }
                                d_out += d;
                                // (2) TP = 2 in-place: `y_out == routed_fallback_f32` (F32 only).
                                if (f32) {
                                    set_route(1, 1, 3);
                                    fresh();
                                    const uint64_t c_cf = p15_count(k_cf);
                                    const bool     ret2 = launch(M, sbf, d_rt.dev_ptr(), true, d_rt.dev_ptr());
                                    if (!ret2 || p15_count(k_cf) - c_cf != 1u) ++cnt_bad;
                                    const size_t d2 = diff_u32(dl_bits(d_rt, MN, true), expect);
                                    if (d2 != 0u) {
                                        std::fprintf(stderr, "  FAIL p16w10 combine_fused in-place cb=%u M=%u sbf=%d diff=%zu\n", cf.cb,
                                                     M, sbf ? 1 : 0, d2);
                                    }
                                    d_out += d2;
                                }
                            }
                        }
                    }
                    // Fallbacks: no non-atomic prefill (M <= 64, or NOATOMIC = 0) -> false, `y_out` untouched, routed == plain forward.
                    const struct {
                        uint32_t M;
                        int      noatomic, i64;
                    } fbs[] = {{16u, 1, 1}, {80u, 0, 3}};
                    for (const auto& fb : fbs) {
                        const size_t MN = static_cast<size_t>(fb.M) * N;
                        for (bool f32 : {true, false}) {
                            set_route(1, fb.noatomic, fb.i64);
                            fresh();
                            const uint64_t a_cf = p15_count(k_cf);
                            const bool     ret  = launch(fb.M, false, d_y.dev_ptr(), f32, d_rt.dev_ptr());
                            if (ret || p15_count(k_cf) != a_cf) ++cnt_bad;
                            const auto routed = dl_bits(d_rt, MN, true);
                            if (count_eq(dl_bits(d_y, MN, f32), f32 ? 0xA5A5A5A5u : 0xA5A5u) != MN) ++untouched_bad;
                            fresh();
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_plain.dev_ptr(), d_ws.dev_ptr(), fb.M, topk, true, 4u);
                            d_fb += diff_u32(routed, dl_bits(d_plain, MN, true));
                        }
                    }
                });
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(d_fb == 0u);
                CHECK(untouched_bad == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(fused_runs > 0u);
                std::printf("  ok   p16w10 combine_fused cb=%u kb=%u/%u/%u fused_launches=%zu diff=%zu fallback_diff=%zu "
                            "untouched_bad=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kbg, cf.kbu, cf.kbd, fused_runs, d_out, d_fb, untouched_bad, cnt_bad);
            }
        }

        // ---- (J2) ROTQ_W10 1 vs 0 at M = 4096, topk = 4 -----------------------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            const struct {
                uint32_t I, N;
                int      noatomic, i64;
                uint32_t special; // 1: zero row; 2: + NaN / Inf rows (MOE_I64 = 1 only)
            } shapes[] = {{256u, 512u, 0, 1, 1u}, {256u, 512u, 0, 1, 2u}, {256u, 2048u, 1, 3, 1u}};
            constexpr uint32_t E = 32u, topk = 4u, K = 2048u, M = 4096u;
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, nonfinite = 0u, cnt_bad = 0u, w10_runs = 0u;
                    with_moe_j(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, E, topk, K, sh.I, sh.N, M, true, sh.special,
                               [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                   const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts,
                                   uint64_t ws_bytes) {
                        const uint32_t N   = sh.N;
                        const uint64_t yb  = uint64_t(M) * N * 4u;
                        DeviceBuffer   d_ws = dalloc(ws_bytes), d_y = dalloc(yb);
                        auto fwd = [&]() {
                            poison(d_ws, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 4u);
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        auto set_route = [&](int w10, int cache) { // grouped BM = 128 prefill route
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(0);
                            exl3_w4a8_moe_set_bm128_override_for_test(1);
                            exl3_w4a8_moe_set_rotq_opt_override_for_test(1);
                            exl3_w4a8_moe_set_rotq_cache_override_for_test(cache);
                            exl3_w4a8_moe_set_noatomic_override_for_test(sh.noatomic);
                            exl3_w4a8_moe_set_i64_override_for_test(sh.i64);
                            exl3_w4a8_moe_set_rotq_w10_override_for_test(w10);
                        };
                        for (int cache : {0, 1}) {
                            set_route(0, cache);
                            const uint64_t a_w = p15_count(Exl3W4A8P15Kernel::kRotQW10);
                            const uint64_t a_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                            const auto     ref = fwd();
                            if (p15_count(Exl3W4A8P15Kernel::kRotQW10) != a_w) ++cnt_bad;              // knob off never counts
                            if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) - a_r != 1u) ++cnt_bad;        // legacy `_opt` ran
                            set_route(1, cache);
                            const uint64_t b_w = p15_count(Exl3W4A8P15Kernel::kRotQW10);
                            const uint64_t b_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                            const uint64_t b_c = p15_count(Exl3W4A8P15Kernel::kRotQCache);
                            const uint64_t b_n = p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic);
                            const auto     y   = fwd();
                            const uint64_t dw  = p15_count(Exl3W4A8P15Kernel::kRotQW10) - b_w;
                            if (dw != 1u) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) - b_r != 1u) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kRotQCache) - b_c != (cache != 0 ? 1u : 0u)) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kMoeNoAtomic) - b_n != (sh.noatomic != 0 ? 1u : 0u)) ++cnt_bad;
                            w10_runs += static_cast<size_t>(dw);
                            const size_t d = diff_u32(y, ref);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p16w10 rotq_w10 cb=%u I=%u N=%u special=%u cache=%d diff=%zu\n", cf.cb,
                                             sh.I, sh.N, sh.special, cache, d);
                            }
                            d_out += d;
                            if (sh.special < 2u) {
                                for (uint32_t w : y) nonfinite += finite_j(w) ? 0u : 1u;
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(nonfinite == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(w10_runs > 0u);
                    std::printf("  ok   p16w10 rotq_w10 cb=%u kb=%u/%u/%u I=%u N=%u noatomic=%d i64=%d special=%u w10_launches=%zu "
                                "diff=%zu nonfinite=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.I, sh.N, sh.noatomic, sh.i64, sh.special, w10_runs, d_out,
                                nonfinite, cnt_bad);
                }
            }
        }

        // ---- (J3) DEDUP_W10 1 / 2 / 3 vs 0 at M = 1 / 4 / 8 / 16 -----------------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 5u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            const struct {
                uint32_t E, topk, K, I, N;
            } shapes[] = {
                {32u, 8u, 2048u, 512u, 512u}, // two K-halves; I / 128 = 4 -> kNbCols = 1 at M = 4, 2 at M = 8 / 16 (heuristic)
                {32u, 4u, 1024u, 384u, 256u}, // single K-half, odd column-block count (3): tail block of the 2-column workgroup
            };
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}, {0, false}};
            constexpr uint32_t M_max = 16u;
            const bool         t4_env_unset = env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, cnt_bad = 0u, w10_runs = 0u, n_cmp = 0u;
                    with_moe_j(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, false, 0u,
                               [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                   const DeviceBuffer& d_x, const DeviceBuffer& /*d_ids*/, const DeviceBuffer& d_wts,
                                   uint64_t ws_bytes) {
                        const uint32_t E = sh.E, N = sh.N, topk = sh.topk;
                        DeviceBuffer   d_wsp = dalloc(ws_bytes); // persistent: zeroed once (MOE_I64 = 3)
                        DeviceBuffer   d_wsr = dalloc(ws_bytes); // poisoned before every call
                        DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);
                        auto make_ids = [&](int pat) {
                            std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
                            for (uint32_t p = 0u; p < M_max * topk; ++p) {
                                const uint32_t m = p / topk, k = p % topk;
                                int32_t        v = 0;
                                if (pat == 0)      v = static_cast<int32_t>((p * 7u) % E);                        // distinct while P <= E
                                else if (pat == 1) v = (p < 6u) ? 0 : ((p < 8u) ? 1 : ((p < 11u) ? 2 : static_cast<int32_t>(3u + (p - 11u) % (E - 3u))));
                                else if (pat == 2) v = (p % 5u == 0u) ? static_cast<int32_t>(p % E) : 7;          // hot expert split over tiles
                                else {
                                    v = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                                    if ((p % 11u) == 10u || m == 5u) v = -1;                                      // dropped ids
                                }
                                ids[p] = v;
                            }
                            return ids;
                        };
                        auto set_route = [&](int w10, int c1, int i64) {
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(16);
                            exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
                            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                            exl3_w4a8_set_preq_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_opt2_override_for_test(0);
                            exl3_w4a8_set_dedup_tile4_override_for_test(1); // M = 5..8: 4-pair tiles (the only ones `dedup_w13_w10` runs)
                            exl3_w4a8_moe_set_dedup_cnt1_override_for_test(c1);
                            exl3_w4a8_moe_set_i64_override_for_test(i64);
                            exl3_w4a8_moe_set_dedup_w10_override_for_test(w10);
                            exl3_w4a8_moe_set_dedup_w12_override_for_test(0); // [P16-W12] keep `dedup_w13_w10` (W12 takes precedence)
                        };
                        auto side = [&](const DeviceBuffer& ids_buf, bool persist, uint32_t M, int i64, int c1, int w10) {
                            const DeviceBuffer& ws = persist ? d_wsp : d_wsr;
                            set_route(w10, c1, i64);
                            if (!persist) poison(d_wsr, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            const uint64_t a_w = p15_count(Exl3W4A8P15Kernel::kDedupW10);
                            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), ids_buf.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                         d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                            const uint64_t dw = p15_count(Exl3W4A8P15Kernel::kDedupW10) - a_w;
                            // An explicit `TILE4_MAX_M` (env) keeps 8-pair tiles at M = 9..16 -> `dedup_w13_w10` does not run there.
                            if ((t4_env_unset || M <= 8u) && dw != ((M >= 2u && w10 >= 1) ? 1u : 0u)) ++cnt_bad;
                            w10_runs += static_cast<size_t>(dw);
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        for (int pat = 0; pat < 4; ++pat) {
                            const DeviceBuffer d_ids2 = dup(make_ids(pat));
                            for (uint32_t M : {1u, 4u, 8u, 16u}) {
                                for (const auto& rc : runs) {
                                    for (int c1 : {0, 1}) {
                                        const auto ref = side(d_ids2, rc.persist, M, rc.i64, c1, 0);
                                        for (int w10 : {1, 2, 3}) {
                                            const auto   y = side(d_ids2, rc.persist, M, rc.i64, c1, w10);
                                            const size_t d = diff_u32(y, ref);
                                            ++n_cmp;
                                            if (d != 0u) {
                                                std::fprintf(stderr,
                                                             "  FAIL p16w10 dedup_w10 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u "
                                                             "pat=%d M=%u i64=%d cnt1=%d w10=%d diff=%zu\n",
                                                             cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, pat, M,
                                                             rc.i64, c1, w10, d);
                                            }
                                            d_out += d;
                                        }
                                    }
                                }
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(w10_runs > 0u);
                    std::printf("  ok   p16w10 dedup_w10 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u cmp=%zu diff=%zu "
                                "w10_launches=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, n_cmp, d_out, w10_runs, cnt_bad);
                }
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        // (K) [P16-W11] (all bitwise, launch counters asserted)
        //   (K1) `MAGNETO_EXL3_W4A8_PREFILL_W11` 1 / default vs 0 on the BM = 128 8-wave `dense_gemm<.., kPp>` route: partial 32-row
        //        batches (M = 129 / 200 / 383), BM = 64 route (M = 100, never counts), `mul24` + `mul1`, F32 + BF16 output, 16
        //        consecutive M = 1024 repetitions (every one bitwise == the W11 = 0 reference); `ROTQ_W10` default is now 0.
        //   (K2) `MAGNETO_EXL3_W4A8_DEDUP_W2_W11` 1 / 2 / 3 / default vs 0: SIMT dedup MoE at I = 512 / N = 2048 (1x), N = 1024 (TP = 2),
        //        I = 384 / N = 384 (odd `kg` count, odd column-block count = 2-column tail), M = 1..8, 4 routing patterns, MOE_I64
        //        1 / 3 / 0; `kDedupW2W11` moves exactly when it ran (never at M = 1, with OPT2 = 1 or with 8-pair tiles); `rows_exact`:
        //        the batched W11 forward == each row alone (sequential R = 1) in the `int64` modes.
        // ------------------------------------------------------------------------------------------------------------
        // ---- (K1) PREFILL_W11 + ROTQ_W10 default --------------------------------------------------------------------------
        {
            const struct {
                uint32_t kb;
                uint8_t  cb;
            } cfgs[] = {{4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul1}};
            const struct {
                uint32_t K, N, M, reps;
            } kruns[] = {{512u, 4096u, 129u, 1u}, {512u, 4096u, 200u, 1u}, {512u, 4096u, 100u, 1u}, {1024u, 1280u, 383u, 1u},
                         {2048u, 2048u, 1024u, 16u}};
            auto bm128 = [](uint32_t M, uint32_t N) {
                return M >= 128u && (M > 256u || ((M + 127u) >> 7) * (N >> 7) >= 64u);
            };
            const bool w11_env_unset = env_unset("MAGNETO_EXL3_W4A8_PREFILL_W11");
            for (const auto& cf : cfgs) {
                for (const auto& rn : kruns) {
                    const uint32_t K = rn.K, N = rn.N, M = rn.M;
                    const auto     tr  = rand_trellis(r, K, N, cf.kb);
                    const auto     suh = rand_f16_signs(r, K);
                    const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto     x   = rand_bf16(r, static_cast<size_t>(M) * K, 0.7);
                    DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                    const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M, K, N);
                    const uint64_t yb       = uint64_t(M) * N * 4u;
                    DeviceBuffer   d_ws = dalloc(ws_bytes), d_y = dalloc(yb);
                    const bool     on128 = bm128(M, N);
                    size_t         d_out = 0u, cnt_bad = 0u, w11_runs = 0u, nonfinite = 0u, n_cmp = 0u;
                    auto run = [&](int w11, bool f32) {
                        reset_hooks();
                        exl3_w4a8_set_dense_8w_override_for_test(1);
                        exl3_w4a8_set_prefill_w8_override_for_test(1);
                        exl3_w4a8_set_prefill_w11_override_for_test(w11);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                        const uint64_t a_w = p15_count(Exl3W4A8P15Kernel::kPrefillW11);
                        const uint64_t a_p = p15_count(Exl3W4A8P15Kernel::kPrefillW8);
                        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                        auto           y  = dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                        const uint64_t dw = p15_count(Exl3W4A8P15Kernel::kPrefillW11) - a_w;
                        if (w11 >= 0 || w11_env_unset) {
                            const bool want = on128 && (w11 > 0 || w11 < 0); // default (env unset) = 1
                            if (dw != (want ? 1u : 0u)) ++cnt_bad;
                        }
                        if (p15_count(Exl3W4A8P15Kernel::kPrefillW8) - a_p != (on128 ? 1u : 0u)) ++cnt_bad;
                        w11_runs += static_cast<size_t>(dw);
                        return y;
                    };
                    for (bool f32 : {true, false}) {
                        const auto ref = run(0, f32);
                        if (f32) {
                            for (uint32_t w : ref) nonfinite += finite_j(w) ? 0u : 1u;
                        }
                        for (uint32_t rep = 0u; rep < rn.reps; ++rep) {
                            const size_t d = diff_u32(run(1, f32), ref);
                            ++n_cmp;
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p16w11 prefill_w11 cb=%u kb=%u K=%u N=%u M=%u f32=%d rep=%u diff=%zu\n",
                                             cf.cb, cf.kb, K, N, M, f32 ? 1 : 0, rep, d);
                            }
                            d_out += d;
                        }
                        const size_t dd = diff_u32(run(-1, f32), ref); // default route (== 1 unless the env pins it)
                        ++n_cmp;
                        if (dd != 0u) {
                            std::fprintf(stderr, "  FAIL p16w11 prefill_w11 default cb=%u K=%u N=%u M=%u f32=%d diff=%zu\n", cf.cb,
                                         K, N, M, f32 ? 1 : 0, dd);
                        }
                        d_out += dd;
                    }
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(nonfinite == 0u);
                    CHECK(!on128 || w11_runs > 0u);
                    std::printf("  ok   p16w11 prefill_w11 cb=%u kb=%u K=%u N=%u M=%u reps=%u cmp=%zu diff=%zu w11_launches=%zu "
                                "nonfinite=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kb, K, N, M, rn.reps, n_cmp, d_out, w11_runs, nonfinite, cnt_bad);
                }
            }

            // ROTQ_W10 default flipped to 0 ([P16-W11]): the default route runs `rot_quant_2048_opt` (no `kRotQW10`), bitwise == 0 == 1.
            {
                constexpr uint32_t E = 16u, topk = 4u, K = 2048u, I = 256u, N = 512u, M = 256u;
                const bool         rq_env_unset = env_unset("MAGNETO_EXL3_W4A8_ROTQ_W10");
                size_t             d_out = 0u, cnt_bad = 0u;
                with_moe_j(kExl3CodebookMul24, kExl3CodebookMul24, 4u, 4u, 4u, E, topk, K, I, N, M, false, 0u,
                           [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                               const DeviceBuffer& d_x, const DeviceBuffer& d_ids, const DeviceBuffer& d_wts, uint64_t ws_bytes) {
                    const uint64_t yb   = uint64_t(M) * N * 4u;
                    DeviceBuffer   d_ws = dalloc(ws_bytes), d_y = dalloc(yb);
                    auto fwd = [&](int w10) {
                        reset_hooks();
                        exl3_w4a8_moe_set_dedup_override_for_test(0);
                        exl3_w4a8_moe_set_bm128_override_for_test(1);
                        exl3_w4a8_moe_set_rotq_opt_override_for_test(1);
                        exl3_w4a8_moe_set_rotq_w10_override_for_test(w10);
                        poison(d_ws, ws_bytes);
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                        const uint64_t a_w = p15_count(Exl3W4A8P15Kernel::kRotQW10);
                        const uint64_t a_r = p15_count(Exl3W4A8P15Kernel::kRotQOpt);
                        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                                     d_ws.dev_ptr(), M, topk, true, 4u);
                        const uint64_t dw = p15_count(Exl3W4A8P15Kernel::kRotQW10) - a_w;
                        if ((w10 >= 0 || rq_env_unset) && dw != ((w10 > 0) ? 1u : 0u)) ++cnt_bad; // default: 0 -> never counts
                        if (p15_count(Exl3W4A8P15Kernel::kRotQOpt) - a_r != 1u) ++cnt_bad;
                        return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                    };
                    const auto y0 = fwd(0);
                    d_out += diff_u32(fwd(-1), y0);
                    d_out += diff_u32(fwd(1), y0);
                });
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(cnt_bad == 0u);
                std::printf("  ok   p16w11 rotq_w10 default=0 diff=%zu count_mismatch=%zu\n", d_out, cnt_bad);
            }
        }

        // ---- (K2) DEDUP_W2_W11 1 / 2 / 3 / default vs 0 at M = 1..8 + rows_exact ---------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            const struct {
                uint32_t E, topk, K, I, N;
            } shapes[] = {
                {32u, 8u, 2048u, 512u, 2048u}, // 1x decode down projection: I / 128 = 4, N / 128 = 16
                {32u, 8u, 2048u, 512u, 1024u}, // TP = 2
                {32u, 4u, 1024u, 384u, 384u},  // odd `kg` count (3: wave g = 1 owns one `kg`) + 3 column blocks (2-column tail)
            };
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}, {0, false}};
            constexpr uint32_t M_max        = 8u;
            const bool         w2_env_unset = env_unset("MAGNETO_EXL3_W4A8_DEDUP_W2_W11");
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, d_rx = 0u, cnt_bad = 0u, w11_runs = 0u, n_cmp = 0u, n_rx = 0u;
                    with_moe_j(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, false, 0u,
                               [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                   const DeviceBuffer& d_x, const DeviceBuffer& /*d_ids*/, const DeviceBuffer& d_wts,
                                   uint64_t ws_bytes) {
                        const uint32_t E = sh.E, N = sh.N, topk = sh.topk, K = sh.K;
                        DeviceBuffer   d_wsp = dalloc(ws_bytes); // persistent (MOE_I64 = 3)
                        DeviceBuffer   d_wsr = dalloc(ws_bytes); // poisoned before every call
                        DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);
                        auto make_ids = [&](int pat) {
                            std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
                            for (uint32_t p = 0u; p < M_max * topk; ++p) {
                                const uint32_t m = p / topk, k = p % topk;
                                int32_t        v = 0;
                                if (pat == 0)      v = static_cast<int32_t>((p * 7u) % E);
                                else if (pat == 1) v = (p < 6u) ? 0 : ((p < 8u) ? 1 : ((p < 11u) ? 2 : static_cast<int32_t>(3u + (p - 11u) % (E - 3u))));
                                else if (pat == 2) v = (p % 5u == 0u) ? static_cast<int32_t>(p % E) : 7;
                                else {
                                    v = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                                    if ((p % 11u) == 10u || m == 5u) v = -1;
                                }
                                ids[p] = v;
                            }
                            return ids;
                        };
                        // `w11` < 0 = env / default; `tile4` = DEDUP_TILE4 (M = 5..8: 1 -> 4-pair, 0 -> 8-pair tiles).
                        auto side = [&](const void* xp, const void* idp, const void* wtp, bool persist, uint32_t M, int i64, int w11,
                                        int opt2, int tile4, uint64_t& dw) {
                            const DeviceBuffer& ws = persist ? d_wsp : d_wsr;
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(16);
                            exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
                            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                            exl3_w4a8_set_preq_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_opt2_override_for_test(opt2);
                            exl3_w4a8_set_dedup_tile4_override_for_test(tile4);
                            exl3_w4a8_moe_set_i64_override_for_test(i64);
                            exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(w11);
                            exl3_w4a8_moe_set_dedup_w12_override_for_test(0); // [P16-W12] legacy `dedup_w2` reference ((L1) covers W12)
                            if (!persist) poison(d_wsr, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            const uint64_t a_w = p15_count(Exl3W4A8P15Kernel::kDedupW2W11);
                            launch_exl3_w4a8_moe_forward(st, xp, idp, wtp, gv, uv, dv, d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                            dw = p15_count(Exl3W4A8P15Kernel::kDedupW2W11) - a_w;
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        for (int pat = 0; pat < 4; ++pat) {
                            const DeviceBuffer d_ids2 = dup(make_ids(pat));
                            const char* const  xb     = static_cast<const char*>(d_x.dev_ptr());
                            const char* const  ib     = static_cast<const char*>(d_ids2.dev_ptr());
                            const char* const  wb     = static_cast<const char*>(d_wts.dev_ptr());
                            for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 8u}) {
                                for (const auto& rc : runs) {
                                    uint64_t   dw  = 0u;
                                    const auto ref = side(xb, ib, wb, rc.persist, M, rc.i64, 0, 0, 1, dw);
                                    if (dw != 0u) ++cnt_bad; // knob off never counts
                                    std::vector<uint32_t> y_w11;
                                    for (int w11 : {1, 2, 3, -1}) {
                                        const auto y = side(xb, ib, wb, rc.persist, M, rc.i64, w11, 0, 1, dw);
                                        if (w11 > 0) {
                                            if (dw != ((M >= 2u) ? 1u : 0u)) ++cnt_bad; // SIMT dedup chain (M >= 2), 4-pair tiles
                                        } else if (w2_env_unset) {
                                            if (dw != 0u) ++cnt_bad; // default is 0 since [P16-W11b]
                                        }
                                        w11_runs += static_cast<size_t>(dw);
                                        const size_t d = diff_u32(y, ref);
                                        ++n_cmp;
                                        if (d != 0u) {
                                            std::fprintf(stderr,
                                                         "  FAIL p16w11 dedup_w2_w11 cb=%u E=%u topk=%u I=%u N=%u pat=%d M=%u i64=%d "
                                                         "w11=%d diff=%zu\n",
                                                         cf.cb, sh.E, sh.topk, sh.I, sh.N, pat, M, rc.i64, w11, d);
                                        }
                                        d_out += d;
                                        if (w11 == 1) y_w11 = y;
                                    }
                                    // OPT2 = 1 (legacy pipelined `dedup_w2`) and 8-pair tiles never run `dedup_w2_w11`.
                                    (void)side(xb, ib, wb, rc.persist, M, rc.i64, 1, 1, 1, dw);
                                    if (dw != 0u) ++cnt_bad;
                                    if (M >= 5u) {
                                        (void)side(xb, ib, wb, rc.persist, M, rc.i64, 1, 0, 0, dw);
                                        if (dw != 0u) ++cnt_bad;
                                    }
                                    // rows_exact (`int64` modes): the batched W11 forward == every row alone (sequential R = 1).
                                    if (rc.i64 != 0 && M >= 2u) {
                                        for (uint32_t m = 0u; m < M; ++m) {
                                            const auto y1 = side(xb + static_cast<size_t>(m) * K * 2u,
                                                                 ib + static_cast<size_t>(m) * topk * 4u,
                                                                 wb + static_cast<size_t>(m) * topk * 4u, rc.persist, 1u, rc.i64, 1,
                                                                 0, 1, dw);
                                            size_t dr = 0u;
                                            for (uint32_t c = 0u; c < N; ++c) {
                                                dr += (y1[c] != y_w11[static_cast<size_t>(m) * N + c]) ? 1u : 0u;
                                            }
                                            ++n_rx;
                                            if (dr != 0u) {
                                                std::fprintf(stderr,
                                                             "  FAIL p16w11 dedup_w2_w11 rows_exact cb=%u I=%u N=%u pat=%d M=%u m=%u "
                                                             "i64=%d diff=%zu\n",
                                                             cf.cb, sh.I, sh.N, pat, M, m, rc.i64, dr);
                                            }
                                            d_rx += dr;
                                        }
                                    }
                                }
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(d_rx == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(w11_runs > 0u);
                    std::printf("  ok   p16w11 dedup_w2_w11 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u cmp=%zu diff=%zu "
                                "rows_exact=%zu/%zu w11_launches=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, n_cmp, d_out, n_rx, d_rx,
                                w11_runs, cnt_bad);
                }
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        // (L) [P16-W12] (all bitwise, launch counters asserted)
        //   (L1) `MAGNETO_EXL3_W4A8_DEDUP_W12` 1 / default vs 0 on the SIMT dedup MoE (PREQ = 0, OPT = 1, OPT2 = 0, W10 = 1, W2_W11 = 0,
        //        TILE4 = 1): I = 512 / N = 2048 (1x), N = 1024 (TP = 2), I = 384 / N = 384 (3 `kg`, 3 column blocks), I = 640 / N = 256
        //        (5 `kg`: `dedup_w2_w12` does not apply), M = 1..16, 4 routing patterns, DEDUP_CNT1 0 / 1, MOE_I64 1 / 3 / 0.
        //        `kDedupW13W12` (+ `kDedupW2W12` when I / 128 <= 4) moves once per forward with the knob on and M >= 2, never otherwise;
        //        `kDedupW10` keeps moving either way. `rows_exact`: the batched W12 forward == every row alone (sequential R = 1).
        //   (L2) `MAGNETO_EXL3_W4A8_ROTQ_W12` x `MAGNETO_EXL3_W4A8_COMBINE_W12`: (1, 1), (default, default), (1, 0), (0, 1) vs (0, 0) on the
        //        grouped BM = 128 route (MOE_I64 = 3, NOATOMIC = 1): plain forward (F32 out with ROTQ_CACHE 0 / 1, BF16 out) and the fused
        //        forward (F32 / BF16 out x F32 / BF16 shared). M = 64 (atomic fallback: `rot_quant` only, no combine) / 70 / 128 / 256 / 383
        //        / 1024, topk 8 (shift `tok`) / 6 / 3 (division), N = 1024 / 2048 / 384 / 128 (2 / 1 / 4 / 4 combine rows per block,
        //        partially active waves), hot expert, `-1` / `>= E` / whole-row-dropped ids, zero row (+ NaN / Inf rows on one shape),
        //        16 x M = 1024 determinism.
        // ------------------------------------------------------------------------------------------------------------
        // ---- (L1) DEDUP_W12 1 / default vs 0 at M = 1..16 + rows_exact -----------------------------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            const struct {
                uint32_t E, topk, K, I, N;
            } shapes[] = {
                {32u, 8u, 2048u, 512u, 2048u}, // 1x: I / 128 = 4, N / 128 = 16
                {32u, 8u, 2048u, 512u, 1024u}, // TP = 2
                {32u, 4u, 1024u, 384u, 384u},  // 3 `kg`, 3 column blocks
                {16u, 4u, 1024u, 640u, 256u},  // 5 `kg`: `dedup_w13_w12` only (w2 keeps the legacy kernel)
            };
            const struct {
                int  i64;
                bool persist;
            } runs[] = {{1, false}, {3, true}, {0, false}};
            constexpr uint32_t M_max         = 16u;
            const bool         w12_env_unset = env_unset("MAGNETO_EXL3_W4A8_DEDUP_W12");
            const bool         t4_env_unset  = env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    const bool w2_geom = (sh.I % 128u) == 0u && sh.I >= 128u && sh.I <= 512u && (sh.N % 128u) == 0u;
                    size_t     d_out = 0u, d_rx = 0u, cnt_bad = 0u, w13_runs = 0u, w2_runs = 0u, n_cmp = 0u, n_rx = 0u;
                    with_moe_j(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, M_max, false, 0u,
                               [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                   const DeviceBuffer& d_x, const DeviceBuffer& /*d_ids*/, const DeviceBuffer& d_wts,
                                   uint64_t ws_bytes) {
                        const uint32_t E = sh.E, N = sh.N, topk = sh.topk, K = sh.K;
                        DeviceBuffer   d_wsp = dalloc(ws_bytes); // persistent (MOE_I64 = 3)
                        DeviceBuffer   d_wsr = dalloc(ws_bytes); // poisoned before every call
                        DeviceBuffer   d_y   = dalloc(uint64_t(M_max) * N * 4u);
                        auto make_ids = [&](int pat) {
                            std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
                            for (uint32_t p = 0u; p < M_max * topk; ++p) {
                                const uint32_t m = p / topk, k = p % topk;
                                int32_t        v = 0;
                                if (pat == 0)      v = static_cast<int32_t>((p * 7u) % E);
                                else if (pat == 1) v = (p < 6u) ? 0 : ((p < 8u) ? 1 : ((p < 11u) ? 2 : static_cast<int32_t>(3u + (p - 11u) % (E - 3u))));
                                else if (pat == 2) v = (p % 5u == 0u) ? static_cast<int32_t>(p % E) : 7;
                                else {
                                    v = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                                    if ((p % 11u) == 10u || m == 5u) v = -1;
                                }
                                ids[p] = v;
                            }
                            return ids;
                        };
                        struct Deltas {
                            uint64_t w13, w2, w10;
                        };
                        // `w12` < 0 = env / default.
                        auto side = [&](const void* xp, const void* idp, const void* wtp, bool persist, uint32_t M, int i64, int w12,
                                        int c1, Deltas& dd) {
                            const DeviceBuffer& ws = persist ? d_wsp : d_wsr;
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(16);
                            exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
                            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
                            exl3_w4a8_set_preq_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_opt2_override_for_test(0);
                            exl3_w4a8_set_dedup_tile4_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_w10_override_for_test(1);
                            exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(0);
                            exl3_w4a8_moe_set_dedup_cnt1_override_for_test(c1);
                            exl3_w4a8_moe_set_i64_override_for_test(i64);
                            exl3_w4a8_moe_set_dedup_w12_override_for_test(w12);
                            if (!persist) poison(d_wsr, ws_bytes);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                            const uint64_t a13 = p15_count(Exl3W4A8P15Kernel::kDedupW13W12);
                            const uint64_t a2  = p15_count(Exl3W4A8P15Kernel::kDedupW2W12);
                            const uint64_t a10 = p15_count(Exl3W4A8P15Kernel::kDedupW10);
                            launch_exl3_w4a8_moe_forward(st, xp, idp, wtp, gv, uv, dv, d_y.dev_ptr(), ws.dev_ptr(), M, topk, true, 4u);
                            dd.w13 = p15_count(Exl3W4A8P15Kernel::kDedupW13W12) - a13;
                            dd.w2  = p15_count(Exl3W4A8P15Kernel::kDedupW2W12) - a2;
                            dd.w10 = p15_count(Exl3W4A8P15Kernel::kDedupW10) - a10;
                            return dl_bits(d_y, static_cast<size_t>(M) * N, true);
                        };
                        // Expected deltas: the 4-pair SIMT dedup chain runs for M >= 2 (an explicit `TILE4_MAX_M` env keeps 8-pair
                        // tiles at M = 9..16 -> unchecked there, as in (J3)).
                        auto check = [&](const Deltas& dd, uint32_t M, int w12) {
                            if (!t4_env_unset && M > 8u) return;
                            const uint64_t chain = (M >= 2u) ? 1u : 0u;
                            if (dd.w10 != chain) ++cnt_bad;
                            if (w12 < 0 && !w12_env_unset) return; // env pins the default route
                            const uint64_t on = (w12 > 0) ? chain : 0u;
                            if (dd.w13 != on) ++cnt_bad;
                            if (dd.w2 != (w2_geom ? on : 0u)) ++cnt_bad;
                        };
                        for (int pat = 0; pat < 4; ++pat) {
                            const DeviceBuffer d_ids2 = dup(make_ids(pat));
                            const char* const  xb     = static_cast<const char*>(d_x.dev_ptr());
                            const char* const  ib     = static_cast<const char*>(d_ids2.dev_ptr());
                            const char* const  wb     = static_cast<const char*>(d_wts.dev_ptr());
                            for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 8u, 16u}) {
                                if (static_cast<uint64_t>(M) * topk > 128u) continue; // dedup `P <= 128`
                                for (const auto& rc : runs) {
                                    for (int c1 : {0, 1}) {
                                        Deltas     dd{0u, 0u, 0u};
                                        const auto ref = side(xb, ib, wb, rc.persist, M, rc.i64, 0, c1, dd);
                                        check(dd, M, 0);
                                        std::vector<uint32_t> y_w12;
                                        for (int w12 : {1, -1}) {
                                            const auto y = side(xb, ib, wb, rc.persist, M, rc.i64, w12, c1, dd);
                                            check(dd, M, w12);
                                            w13_runs += static_cast<size_t>(dd.w13);
                                            w2_runs += static_cast<size_t>(dd.w2);
                                            const size_t d = diff_u32(y, ref);
                                            ++n_cmp;
                                            if (d != 0u) {
                                                std::fprintf(stderr,
                                                             "  FAIL p16w12 dedup_w12 cb=%u E=%u topk=%u K=%u I=%u N=%u pat=%d M=%u "
                                                             "i64=%d cnt1=%d w12=%d diff=%zu\n",
                                                             cf.cb, sh.E, sh.topk, sh.K, sh.I, sh.N, pat, M, rc.i64, c1, w12, d);
                                            }
                                            d_out += d;
                                            if (w12 == 1) y_w12 = y;
                                        }
                                        // rows_exact (`int64` modes): the batched W12 forward == every row alone (sequential R = 1).
                                        if (rc.i64 != 0 && M >= 2u && c1 == 1) {
                                            for (uint32_t m = 0u; m < M; ++m) {
                                                const auto y1 = side(xb + static_cast<size_t>(m) * K * 2u,
                                                                     ib + static_cast<size_t>(m) * topk * 4u,
                                                                     wb + static_cast<size_t>(m) * topk * 4u, rc.persist, 1u, rc.i64, 1,
                                                                     c1, dd);
                                                size_t dr = 0u;
                                                for (uint32_t c = 0u; c < N; ++c) {
                                                    dr += (y1[c] != y_w12[static_cast<size_t>(m) * N + c]) ? 1u : 0u;
                                                }
                                                ++n_rx;
                                                if (dr != 0u) {
                                                    std::fprintf(stderr,
                                                                 "  FAIL p16w12 dedup_w12 rows_exact cb=%u I=%u N=%u pat=%d M=%u m=%u "
                                                                 "i64=%d diff=%zu\n",
                                                                 cf.cb, sh.I, sh.N, pat, M, m, rc.i64, dr);
                                                }
                                                d_rx += dr;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(d_rx == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(w13_runs > 0u);
                    CHECK(!w2_geom || w2_runs > 0u);
                    std::printf("  ok   p16w12 dedup_w12 cb=%u kb=%u/%u/%u E=%u topk=%u K=%u I=%u N=%u cmp=%zu diff=%zu "
                                "rows_exact=%zu/%zu w13_launches=%zu w2_launches=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.K, sh.I, sh.N, n_cmp, d_out, n_rx, d_rx,
                                w13_runs, w2_runs, cnt_bad);
                }
            }
        }

        // ---- (L2) ROTQ_W12 x COMBINE_W12 vs (0, 0) on the grouped non-atomic prefill route ----------------------------------
        {
            const struct {
                uint8_t  cb;
                uint32_t kbg, kbu, kbd;
            } cfgs[] = {{kExl3CodebookMul24, 4u, 4u, 4u}, {kExl3CodebookMul1, 5u, 4u, 6u}};
            const struct {
                uint32_t E, topk, N, special; // special: 1 = zero row 3; 2 = + NaN / Inf rows 9 / 11
            } shapes[] = {
                {32u, 8u, 1024u, 1u}, // TP = 2: 2 combine rows / block
                {32u, 8u, 2048u, 2u}, // 1x: 1 combine row / block
                {16u, 6u, 384u, 1u},  // topk 6 (division `tok`), 4 rows / block, 48 of 64 lanes per row active
                {16u, 3u, 128u, 1u},  // topk 3, N = 128: 16 active lanes per row (half-active waves)
            };
            const struct {
                int rq, cb;
            } combos[] = {{1, 1}, {-1, -1}, {1, 0}, {0, 1}};
            constexpr uint32_t K = 2048u, I = 256u, M_max = 1024u, kReps = 16u;
            const bool         rq_env_unset = env_unset("MAGNETO_EXL3_W4A8_ROTQ_W12");
            const bool         cb_env_unset = env_unset("MAGNETO_EXL3_W4A8_COMBINE_W12");
            for (const auto& cf : cfgs) {
                for (const auto& sh : shapes) {
                    size_t d_out = 0u, nonfinite = 0u, cnt_bad = 0u, untouched_bad = 0u, rq_runs = 0u, cb_runs = 0u, n_cmp = 0u;
                    with_moe_j(cf.cb, cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, K, I, sh.N, M_max, false, sh.special,
                               [&](const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                   const DeviceBuffer& d_x, const DeviceBuffer& /*d_ids*/, const DeviceBuffer& d_wts,
                                   uint64_t ws_bytes) {
                        const uint32_t E = sh.E, N = sh.N, topk = sh.topk;
                        // Ragged routing: expert 0 hot (long expert-sorted runs), `-1`, `>= E`, rows 5 / 66 / 700 fully dropped.
                        std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
                        for (uint32_t p = 0u; p < M_max * topk; ++p) {
                            const uint32_t m = p / topk, k = p % topk;
                            int32_t        v = static_cast<int32_t>((m * 3u + k * 5u + m / 7u) % E);
                            if ((m & 3u) == 0u && k == 0u) v = 0;
                            if ((p % 11u) == 10u) v = -1;
                            if ((p % 17u) == 3u) v = static_cast<int32_t>(E + (p % 3u));
                            if (m == 5u || m == 66u || m == 700u) v = -1;
                            ids[p] = v;
                        }
                        const DeviceBuffer d_ids2 = dup(ids);
                        const auto         sh_b   = rand_bf16(r, static_cast<size_t>(M_max) * N, 1.0);
                        const auto         sg_b   = rand_bf16(r, M_max, 1.0);
                        std::vector<float> sh_f(sh_b.size()), sg_f(sg_b.size());
                        for (size_t i = 0u; i < sh_b.size(); ++i) sh_f[i] = b2f(sh_b[i]);
                        for (size_t i = 0u; i < sg_b.size(); ++i) sg_f[i] = b2f(sg_b[i]);
                        DeviceBuffer   d_sh_b = dup(sh_b), d_sh_f = dup(sh_f), d_sg = dup(sg_f);
                        const uint64_t yb     = uint64_t(M_max) * N * 4u;
                        DeviceBuffer   d_ws = dalloc(ws_bytes), d_y = dalloc(yb), d_rt = dalloc(yb);
                        auto knob_on = [](int v, bool /*unset*/) { return v > 0; };
                        // `fused` == false: plain forward (`f32` out); true: fused forward (`f32` out, `sbf` = BF16 shared).
                        auto fwd = [&](uint32_t M, int rq, int cbw, int cache, bool fused, bool f32, bool sbf) {
                            reset_hooks();
                            exl3_w4a8_moe_set_dedup_override_for_test(0);
                            exl3_w4a8_moe_set_bm128_override_for_test(1);
                            exl3_w4a8_moe_set_rotq_opt_override_for_test(1);
                            exl3_w4a8_moe_set_rotq_w10_override_for_test(0);
                            exl3_w4a8_moe_set_rotq_cache_override_for_test(cache);
                            exl3_w4a8_moe_set_noatomic_override_for_test(1);
                            exl3_w4a8_moe_set_i64_override_for_test(3);
                            exl3_w4a8_moe_set_combine_fused_override_for_test(1);
                            exl3_w4a8_moe_set_rotq_w12_override_for_test(rq);
                            exl3_w4a8_moe_set_combine_w12_override_for_test(cbw);
                            if (M > 64u) poison(d_ws, ws_bytes);
                            else CHECK_OK(gpu.st->memset_async(d_ws.view(), 0, ws_bytes));
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                            CHECK_OK(gpu.st->memset_async(d_rt.view(), 0xA5, yb));
                            const auto     k_rq = Exl3W4A8P15Kernel::kRotQW12, k_ro = Exl3W4A8P15Kernel::kRotQOpt;
                            const auto     k_rc = Exl3W4A8P15Kernel::kRotQCache, k_cb = Exl3W4A8P15Kernel::kCombineW12;
                            const auto     k_na = Exl3W4A8P15Kernel::kMoeNoAtomic, k_cf = Exl3W4A8P15Kernel::kMoeCombineFused;
                            const uint64_t a_rq = p15_count(k_rq), a_ro = p15_count(k_ro), a_rc = p15_count(k_rc);
                            const uint64_t a_cb = p15_count(k_cb), a_na = p15_count(k_na), a_cf = p15_count(k_cf);
                            bool           ret  = false;
                            if (fused) {
                                ret = launch_exl3_w4a8_moe_forward_fused(st, d_x.dev_ptr(), d_ids2.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                                         sbf ? d_sh_b.dev_ptr() : d_sh_f.dev_ptr(), d_sg.dev_ptr(), sbf,
                                                                         d_y.dev_ptr(), f32, d_rt.dev_ptr(), d_ws.dev_ptr(), M, topk, 4u);
                            } else {
                                launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids2.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv,
                                                             d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, f32, 4u);
                            }
                            const size_t   MN  = static_cast<size_t>(M) * N;
                            auto           y   = dl_bits(d_y, MN, f32);
                            const uint64_t dq  = p15_count(k_rq) - a_rq;
                            const uint64_t dc  = p15_count(k_cb) - a_cb;
                            const uint64_t na  = (M > 64u) ? 1u : 0u; // non-atomic combine only past the `int64` rows (M > 64)
                            if (p15_count(k_ro) - a_ro != 1u) ++cnt_bad;
                            if (p15_count(k_rc) - a_rc != (cache != 0 ? 1u : 0u)) ++cnt_bad;
                            if (p15_count(k_na) - a_na != na) ++cnt_bad;
                            if (p15_count(k_cf) - a_cf != (fused ? na : 0u)) ++cnt_bad;
                            if (rq >= 0 || rq_env_unset) {
                                if (dq != (knob_on(rq, rq_env_unset) ? 1u : 0u)) ++cnt_bad;
                            }
                            if (cbw >= 0 || cb_env_unset) {
                                if (dc != (knob_on(cbw, cb_env_unset) ? na : 0u)) ++cnt_bad;
                            }
                            if (fused) {
                                if (ret != (na != 0u)) ++cnt_bad;
                                if (count_eq(dl_bits(d_rt, MN, true), 0xA5A5A5A5u) != MN) ++untouched_bad; // routed fallback unused
                            }
                            rq_runs += static_cast<size_t>(dq);
                            cb_runs += static_cast<size_t>(dc);
                            return y;
                        };
                        auto cmp = [&](const std::vector<uint32_t>& y, const std::vector<uint32_t>& ref, const char* what, uint32_t M,
                                       int rq, int cbw, int cache, bool f32, bool sbf) {
                            const size_t d = diff_u32(y, ref);
                            ++n_cmp;
                            if (d != 0u) {
                                std::fprintf(stderr,
                                             "  FAIL p16w12 %s cb=%u topk=%u N=%u M=%u rotq_w12=%d combine_w12=%d cache=%d f32=%d sbf=%d "
                                             "diff=%zu\n",
                                             what, cf.cb, topk, N, M, rq, cbw, cache, f32 ? 1 : 0, sbf ? 1 : 0, d);
                            }
                            d_out += d;
                        };
                        for (uint32_t M : {64u, 70u, 128u, 256u, 383u, 1024u}) {
                            const bool big = (M == 70u || M == 383u || M == 1024u); // BF16-out + fused coverage
                            // plain forward, F32 out, ROTQ_CACHE 0 / 1
                            for (int cache : {0, 1}) {
                                const auto ref = fwd(M, 0, 0, cache, false, true, false);
                                if (sh.special < 2u) {
                                    for (uint32_t w : ref) nonfinite += finite_j(w) ? 0u : 1u;
                                }
                                for (const auto& co : combos) {
                                    cmp(fwd(M, co.rq, co.cb, cache, false, true, false), ref, "plain", M, co.rq, co.cb, cache, true, false);
                                }
                            }
                            if (!big) continue;
                            // plain forward, BF16 out
                            {
                                const auto ref = fwd(M, 0, 0, 1, false, false, false);
                                for (const auto& co : combos) {
                                    cmp(fwd(M, co.rq, co.cb, 1, false, false, false), ref, "plain_bf16", M, co.rq, co.cb, 1, false, false);
                                }
                            }
                            // fused forward: F32 / BF16 out x F32 / BF16 shared
                            for (bool f32 : {true, false}) {
                                for (bool sbf : {false, true}) {
                                    const auto ref = fwd(M, 0, 0, 1, true, f32, sbf);
                                    for (const auto& co : combos) {
                                        cmp(fwd(M, co.rq, co.cb, 1, true, f32, sbf), ref, "fused", M, co.rq, co.cb, 1, f32, sbf);
                                    }
                                }
                            }
                        }
                        // 16 x M = 1024 determinism: every (1, 1) repetition bitwise == the (0, 0) reference.
                        {
                            const auto ref = fwd(M_max, 0, 0, 1, false, true, false);
                            for (uint32_t rep = 0u; rep < kReps; ++rep) {
                                cmp(fwd(M_max, 1, 1, 1, false, true, false), ref, "determinism", M_max, 1, 1, 1, true, false);
                            }
                        }
                    });
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(nonfinite == 0u);
                    CHECK(untouched_bad == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(rq_runs > 0u);
                    CHECK(cb_runs > 0u);
                    std::printf("  ok   p16w12 rotq_combine_w12 cb=%u kb=%u/%u/%u E=%u topk=%u N=%u special=%u cmp=%zu diff=%zu "
                                "rotq_w12_launches=%zu combine_w12_launches=%zu nonfinite=%zu untouched_bad=%zu count_mismatch=%zu\n",
                                cf.cb, cf.kbg, cf.kbu, cf.kbd, sh.E, sh.topk, sh.N, sh.special, n_cmp, d_out, rq_runs, cb_runs,
                                nonfinite, untouched_bad, cnt_bad);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // (M) [P16-W13] (all bitwise, launch counters asserted; every override is reset at the end of each group and by `hook_guard`)
    //   (M1) `MAGNETO_EXL3_W4A8_BM16_W13` 1 vs 0: Split-K 128-workgroup target (N = 2048: SK 4 -> 8) + rolling trellis refill on the
    //        `2 <= M <= 16` bm16 routes (unfused chain, fused `BM16_FUSED = 2`, persistent / poisoned workspaces, `ATOMIC_SK` 2 / 0),
    //        `rows_exact` vs the `M = 1` launch of each row, `launch_exl3_w4a8_dense_multi` (fused + chained).
    //   (M2) `MAGNETO_EXL3_W4A8_SHARED_W13` 1 vs 0: `launch_exl3_w4a8_shared_mlp` / `_acc` (F32 / BF16 / `y_acc`) over K = 2048,
    //        I = 256 / 512 (W13 route) / 1024 (unfused route: must NOT count `kSharedW13`), N = 1024 / 2048, M = 1..16, cb 2 / 3;
    //        persistent + poisoned workspaces, forced Split-K, W12b <-> W13 alternation on ONE persistent workspace (`done[]` must
    //        stay all-zero: the W13 kernels never leave `done[kW4MlpPDone]` / ticket residue), `rows_exact` vs the `M = 1` launch.
    //   (M3) `MAGNETO_EXL3_W4A8_DENSE_GEMM_W13` 1 / default vs 0 on the BM = 128 8-wave `dense_gemm` (k_bits 4 / 5 / 6 / 8 = the dense
    //        `k_bits`, cb 2 / 3, ragged M incl. last blocks with an idle M-wave, 16 x M = 1024 determinism).
    // ------------------------------------------------------------------------------------------------------------
    // ---- (M1) BM16_W13 ------------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {6u, kExl3CodebookMul1}};
        const std::pair<uint32_t, uint32_t> shapes[] = {{2048u, 2048u}, {1024u, 1280u}, {2048u, 512u}};
        const uint32_t                      Ms[]     = {2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u};
        constexpr uint32_t                  M_max    = 16u;
        const bool                          w13_env_unset = env_unset("MAGNETO_EXL3_W4A8_BM16_W13");
        // Host mirror of the Split-K choice (`w4_gemv_sk` heuristic / its W13 128-workgroup target), `sk_forced == 0`.
        auto host_sk = [](uint32_t K, uint32_t N, uint32_t target) {
            const uint32_t nb = N >> 7;
            if (nb == 0u || nb >= 64u || N > 4096u) return 1u;
            uint32_t sk = (target + nb - 1u) / nb;
            if (((K >> 4) / 4u) < sk) sk = (K >> 4) / 4u;
            if (sk > 16u) sk = 16u;
            const uint32_t pn  = (N < 4096u) ? N : 4096u;
            const uint32_t cap = (16u * pn) / N;
            if (target > 64u && cap < sk) sk = cap;
            return sk < 1u ? 1u : sk;
        };

        for (const auto& cf : cfgs) {
            for (const auto& sh : shapes) {
                const uint32_t K = sh.first, N = sh.second;
                const auto     tr  = rand_trellis(r, K, N, cf.kb);
                const auto     suh = rand_f16_signs(r, K);
                const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                const auto     x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
                DeviceBuffer   d_wsp = dalloc(ws_bytes), d_wsr = dalloc(ws_bytes);
                DeviceBuffer   d_y = dalloc(uint64_t(M_max) * N * 4u);
                const uint32_t sk0 = host_sk(K, N, 64u), sk1 = host_sk(K, N, 128u);

                auto run = [&](const DeviceBuffer& ws, uint32_t M, bool f32, const void* xp) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_dense(st, xp, wv, d_y.dev_ptr(), ws.dev_ptr(), M, f32, 2u, false);
                    return dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                };
                // `rows_exact` reference: the M = 1 launch (`gemv_m1`, no bm16) on every row.
                std::vector<std::vector<uint32_t>> row1(M_max);
                reset_hooks();
                for (uint32_t m = 0u; m < M_max; ++m) { // persistent workspace: the `M = 1` GEMV obeys the `ATOMIC_SK = 2` contract
                    row1[m] = run(d_wsp, 1u, true, static_cast<const uint8_t*>(d_x.dev_ptr()) + static_cast<size_t>(m) * K * 2u);
                }

                size_t d_out = 0u, rows_bad = 0u, cnt_bad = 0u, dirty = 0u, w13_runs = 0u, sk_bad = 0u;
                for (uint32_t M : Ms) {
                    reset_hooks();
                    exl3_w4a8_set_atomic_sk_override_for_test(0);
                    exl3_w4a8_set_bm16_fused_override_for_test(0);
                    exl3_w4a8_set_bm16_w13_override_for_test(0);
                    poison(d_wsr, ws_bytes);
                    const uint64_t b0 = p15_count(Exl3W4A8P15Kernel::kBm16W13);
                    const auto     ref = run(d_wsr, M, true, d_x.dev_ptr());
                    if (p15_count(Exl3W4A8P15Kernel::kBm16W13) != b0) ++cnt_bad; // W13 = 0 never counts
                    // variant: 0 persistent ATOMIC_SK 2, 1 poisoned ATOMIC_SK 2, 2 poisoned ATOMIC_SK 0 (separate reduce),
                    //          3 poisoned BM16_FUSED = 2 (fused quantize + bm16, in-kernel atomic Split-K)
                    for (int variant = 0; variant < 4; ++variant) {
                        reset_hooks();
                        exl3_w4a8_set_atomic_sk_override_for_test(variant == 2 ? 0 : 2);
                        exl3_w4a8_set_bm16_fused_override_for_test(variant == 3 ? 2 : 0);
                        exl3_w4a8_set_bm16_w13_override_for_test(1);
                        const bool persist = (variant == 0);
                        if (!persist) poison(d_wsr, ws_bytes);
                        const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kBm16W13);
                        const auto     y  = run(persist ? d_wsp : d_wsr, M, true, d_x.dev_ptr());
                        const uint64_t dc = p15_count(Exl3W4A8P15Kernel::kBm16W13) - c0;
                        if (dc != 1u) ++cnt_bad;
                        w13_runs += static_cast<size_t>(dc);
                        if (exl3_w4a8_bm16_w13_last_sk_for_test() != sk1) ++sk_bad; // N = 2048: 8 (vs the W12b 4)
                        const size_t d = diff_u32(y, ref);
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL p16w13 bm16_w13 cb=%u kb=%u K=%u N=%u M=%u var=%d diff=%zu\n", cf.cb,
                                         cf.kb, K, N, M, variant, d);
                        }
                        d_out += d;
                        for (uint32_t m = 0u; m < M; ++m) { // rows_exact
                            for (uint32_t n = 0u; n < N; ++n) {
                                rows_bad += (y[static_cast<size_t>(m) * N + n] != row1[m][n]) ? 1u : 0u;
                            }
                        }
                        if (persist) dirty += done_nonzero(d_wsp);
                    }
                    // BF16 output + default route (env unset): bitwise too.
                    reset_hooks();
                    poison(d_wsr, ws_bytes);
                    exl3_w4a8_set_bm16_w13_override_for_test(0);
                    const auto refb = run(d_wsr, M, false, d_x.dev_ptr());
                    reset_hooks();
                    poison(d_wsr, ws_bytes);
                    const uint64_t c1 = p15_count(Exl3W4A8P15Kernel::kBm16W13);
                    const auto     yb = run(d_wsr, M, false, d_x.dev_ptr()); // default: W13 = 0 unless the env pins it
                    if (w13_env_unset && defaults_clean && p15_count(Exl3W4A8P15Kernel::kBm16W13) - c1 != 0u) ++cnt_bad;
                    d_out += diff_u32(yb, refb);
                }
                if (K == 2048u && N == 2048u) { // the headline case: 64 -> 128 workgroups
                    CHECK(sk0 == 4u);
                    CHECK(sk1 == 8u);
                }
                CHECK(sk1 >= sk0);
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(rows_bad == 0u);
                CHECK(dirty == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(sk_bad == 0u);
                CHECK(w13_runs > 0u);
                std::printf("  ok   p16w13 bm16_w13 cb=%u kb=%u K=%u N=%u sk=%u->%u diff=%zu rows_exact_diff=%zu done_dirty=%zu "
                            "w13_launches=%zu sk_mismatch=%zu count_mismatch=%zu\n",
                            cf.cb, cf.kb, K, N, sk0, sk1, d_out, rows_bad, dirty, w13_runs, sk_bad, cnt_bad);
            }
        }

        // Multi-projection (3 targets share x; concatenated column blocks `nb_total = 16` -> W12b SK 4, W13 up to 8 = 128 workgroups).
        // The `part` / slot capacity loop of `w4_try_dense_multi` lowers the SK until the partials fit (asserted: 4 < SK <= 8).
        for (const auto& cf : cfgs) {
            constexpr uint32_t K = 2048u, count = 3u;
            const uint32_t     ns[count] = {1024u, 512u, 512u};
            const auto         suh = rand_f16_signs(r, K);
            const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
            DeviceBuffer       d_x = dup(x);
            std::vector<DeviceBuffer>        d_tr(count), d_suh(count), d_svh(count), d_y(count);
            std::vector<Exl3W4A8MultiTarget> tg(count);
            for (uint32_t t = 0u; t < count; ++t) {
                d_tr[t]  = dup(rand_trellis(r, K, ns[t], cf.kb));
                d_suh[t] = dup(suh);
                d_svh[t] = dup(rand_f16_scales(r, ns[t], 0.04, 0.16));
                d_y[t]   = dalloc(uint64_t(M_max) * ns[t] * 4u);
                tg[t].w          = Exl3LinearView{d_tr[t].dev_ptr(), d_suh[t].dev_ptr(), d_svh[t].dev_ptr(), K, ns[t], cf.kb, cf.cb};
                tg[t].y_out      = d_y[t].dev_ptr();
                tg[t].out_is_f32 = (t != 1u);
            }
            const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, 1024u);
            DeviceBuffer   d_wsp = dalloc(ws_bytes), d_wsr = dalloc(ws_bytes);
            auto run = [&](const DeviceBuffer& ws, uint32_t M) {
                for (uint32_t t = 0u; t < count; ++t) CHECK_OK(gpu.st->memset_async(d_y[t].view(), 0xA5, uint64_t(M_max) * ns[t] * 4u));
                launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tg.data(), count, ws.dev_ptr(), M, 2u, false);
                std::vector<uint32_t> all;
                for (uint32_t t = 0u; t < count; ++t) {
                    const auto o = dl_bits(d_y[t], static_cast<size_t>(M) * ns[t], tg[t].out_is_f32);
                    all.insert(all.end(), o.begin(), o.end());
                }
                return all;
            };
            size_t d_out = 0u, cnt_bad = 0u, dirty = 0u, w13_runs = 0u, sk_bad = 0u;
            for (uint32_t M : {2u, 4u, 9u, 16u}) {
                reset_hooks();
                exl3_w4a8_set_bm16_w13_override_for_test(0);
                poison(d_wsr, ws_bytes);
                const uint64_t b0  = p15_count(Exl3W4A8P15Kernel::kBm16W13);
                const auto     ref = run(d_wsr, M);
                if (p15_count(Exl3W4A8P15Kernel::kBm16W13) != b0) ++cnt_bad;
                for (int variant = 0; variant < 3; ++variant) { // persistent fused / poisoned fused / poisoned chained (MULTI_FUSED 0)
                    reset_hooks();
                    exl3_w4a8_set_bm16_w13_override_for_test(1);
                    exl3_w4a8_set_multi_fused_override_for_test(variant == 2 ? 0 : 2);
                    const bool persist = (variant == 0);
                    if (!persist) poison(d_wsr, ws_bytes);
                    const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kBm16W13);
                    const uint64_t f0 = p15_count(Exl3W4A8P15Kernel::kMultiFused);
                    const auto     y  = run(persist ? d_wsp : d_wsr, M);
                    if (p15_count(Exl3W4A8P15Kernel::kBm16W13) - c0 != 1u) ++cnt_bad;
                    if (p15_count(Exl3W4A8P15Kernel::kMultiFused) - f0 != ((variant == 2) ? 0u : 1u)) ++cnt_bad;
                    w13_runs += 1u;
                    // W12b picks 4 here; W13 targets 8 (128 workgroups) but `w4_try_dense_multi`'s `part` + slot capacity loop (the
                    // widest-target `exl3_w4a8_dense_ws_bytes`) lowers it, so the invariant is `4 < SK <= 8`, never an OOB SK.
                    const uint32_t sk = exl3_w4a8_bm16_w13_last_sk_for_test();
                    if (sk <= 4u || sk > 8u) ++sk_bad;
                    const size_t d = diff_u32(y, ref);
                    if (d != 0u) {
                        std::fprintf(stderr, "  FAIL p16w13 bm16_w13 multi cb=%u kb=%u M=%u var=%d sk=%u diff=%zu\n", cf.cb, cf.kb, M,
                                     variant, sk, d);
                    }
                    d_out += d;
                    if (persist) dirty += done_nonzero(d_wsp);
                }
            }
            reset_hooks();
            CHECK(d_out == 0u);
            CHECK(dirty == 0u);
            CHECK(cnt_bad == 0u);
            CHECK(sk_bad == 0u);
            CHECK(w13_runs > 0u);
            std::printf("  ok   p16w13 bm16_w13 multi cb=%u kb=%u diff=%zu done_dirty=%zu w13_launches=%zu sk_mismatch=%zu "
                        "count_mismatch=%zu\n",
                        cf.cb, cf.kb, d_out, dirty, w13_runs, sk_bad, cnt_bad);
        }
    }

    // ---- (M2) SHARED_W13 ----------------------------------------------------------------------------------------------
    {
        const uint8_t  cbs[] = {kExl3CodebookMul1, kExl3CodebookMul24};
        const uint32_t Is[]  = {256u, 512u, 1024u};
        const uint32_t Ns[]  = {1024u, 2048u};
        constexpr uint32_t K = 2048u, M_max = 16u, kb = 4u, kbd = 5u;
        const bool         w13_env_unset = env_unset("MAGNETO_EXL3_W4A8_SHARED_W13");

        for (uint8_t cb : cbs) {
            for (uint32_t I : Is) {
                for (uint32_t N : Ns) {
                    const bool     fusable = (I <= 512u); // W13 route (same predicates as the W12b single launch)
                    const auto     tg  = rand_trellis(r, K, I, kb), tu = rand_trellis(r, K, I, kb);
                    const auto     td  = rand_trellis(r, I, N, kbd);
                    const auto     gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K), ds = rand_f16_signs(r, I);
                    const auto     gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
                    const auto     dv = rand_f16_scales(r, N, 0.04, 0.16);
                    const auto     x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
                    const auto     gi = rand_bf16(r, K, 0.05);
                    std::vector<float> acc0(static_cast<size_t>(M_max) * N);
                    for (size_t i = 0u; i < acc0.size(); ++i) acc0[i] = static_cast<float>(r.uni() * 4.0 - 2.0);
                    DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td), d_gs = dup(gs), d_us = dup(us),
                                 d_ds = dup(ds), d_gv = dup(gv), d_uv = dup(uv), d_dv = dup(dv), d_x = dup(x), d_gi = dup(gi);
                    Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, kb, cb};
                    Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, kb, cb};
                    Exl3LinearView dw{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), I, N, kbd, cb};
                    const uint64_t ws_bytes = exl3_w4a8_shared_mlp_ws_bytes(M_max, K, I, N);
                    const uint64_t yb       = uint64_t(M_max) * N * 4u;
                    DeviceBuffer   d_wsp = dalloc(ws_bytes), d_wsr = dalloc(ws_bytes); // persistent / poisoned
                    DeviceBuffer   d_mid = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);
                    DeviceBuffer   d_y = dalloc(yb), d_acc = dalloc(yb), d_dnv = dalloc(yb), d_ybf = dalloc(uint64_t(M_max) * N * 2u);
                    auto prep = [&]() {
                        CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_dnv.view(), 0xA5, yb));
                        CHECK_OK(gpu.st->memset_async(d_ybf.view(), 0xA5, uint64_t(M_max) * N * 2u));
                        CHECK_OK(gpu.st->memset_async(d_sg.view(), 0xA5, uint64_t(M_max) * 4u));
                        CHECK_OK(gpu.st->memset_async(d_mid.view(), 0xA5, uint64_t(M_max) * I * 2u));
                        upload_bytes(d_acc.view(), acc0.data(), yb);
                    };
                    struct Out {
                        std::vector<uint32_t> y, sg, ybf, acc, accbf, dnv;
                        bool                  ret = false;
                    };
                    // One full output set of a launch at (`ws`, `M`, x pointer `xp`): plain F32 + BF16, acc TRUE F32 + BF16 `y_out_bf16`.
                    auto run_set = [&](const DeviceBuffer& ws, uint32_t M, const void* xp) {
                        Out          o;
                        const size_t MN = static_cast<size_t>(M) * N;
                        prep();
                        launch_exl3_w4a8_shared_mlp(st, xp, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(),
                                                    d_y.dev_ptr(), true, ws.dev_ptr(), M, 4u);
                        o.y  = dl_bits(d_y, MN, true);
                        o.sg = dl<uint32_t>(d_sg.view(), M);
                        prep();
                        launch_exl3_w4a8_shared_mlp(st, xp, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(),
                                                    d_ybf.dev_ptr(), false, ws.dev_ptr(), M, 4u);
                        o.ybf = dl_bits(d_ybf, MN, false);
                        prep();
                        o.ret = launch_exl3_w4a8_shared_mlp_acc(st, xp, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(),
                                                                d_acc.dev_ptr(), d_dnv.dev_ptr(), ws.dev_ptr(), M, 4u, true, nullptr);
                        o.acc = dl_bits(d_acc, MN, true);
                        o.dnv = dl_bits(d_dnv, MN, true);
                        prep();
                        // Both `_acc` launches ALWAYS execute (no `&&` short-circuit: the unfused I = 1024 route returns false from the first).
                        const bool ret_bf = launch_exl3_w4a8_shared_mlp_acc(st, xp, gw, uw, dw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                                            d_sg.dev_ptr(), d_acc.dev_ptr(), d_dnv.dev_ptr(),
                                                                            ws.dev_ptr(), M, 4u, true, d_ybf.dev_ptr());
                        o.ret   = o.ret && ret_bf;
                        o.accbf = dl_bits(d_ybf, MN, false);
                        return o;
                    };
                    auto diff_out = [&](const Out& a, const Out& b) {
                        return diff_u32(a.y, b.y) + diff_u32(a.sg, b.sg) + diff_u32(a.ybf, b.ybf) + diff_u32(a.acc, b.acc) +
                               diff_u32(a.accbf, b.accbf) + diff_u32(a.dnv, b.dnv) + ((a.ret != b.ret) ? 1u : 0u);
                    };
                    auto pin = [&](int w13, int sk) {
                        reset_hooks();
                        exl3_w4a8_set_shared_fused_override_for_test(0);
                        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
                        exl3_w4a8_set_shared_acc_override_for_test(1);
                        exl3_w4a8_set_atomic_sk_override_for_test(2);
                        exl3_w4a8_set_shared_w13_override_for_test(w13);
                        exl3_w4a8_set_sk_override_for_test(sk);
                    };

                    // `rows_exact` reference: the M = 1 launch (W13) on each row.
                    std::vector<Out> row1(M_max);
                    pin(1, 0);
                    for (uint32_t m = 0u; m < M_max; ++m) {
                        row1[m] = run_set(d_wsp, 1u, static_cast<const uint8_t*>(d_x.dev_ptr()) + static_cast<size_t>(m) * K * 2u);
                    }

                    size_t d_out = 0u, rows_bad = 0u, cnt_bad = 0u, dirty = 0u, w13_runs = 0u;
                    for (uint32_t M = 1u; M <= M_max; ++M) {
                        // Reference: W12b (W13 = 0) on the persistent workspace.
                        pin(0, 0);
                        const uint64_t z0  = p15_count(Exl3W4A8P15Kernel::kSharedW13);
                        const Out      ref = run_set(d_wsp, M, d_x.dev_ptr());
                        if (p15_count(Exl3W4A8P15Kernel::kSharedW13) != z0) ++cnt_bad; // W13 = 0 never counts
                        dirty += done_nonzero(d_wsp);
                        // var: 0 persistent heuristic SK, 1 poisoned, 2 persistent forced SK 3, 3 poisoned forced SK 5.
                        for (int var = 0; var < 4; ++var) {
                            pin(1, var == 2 ? 3 : (var == 3 ? 5 : 0));
                            const bool persist = (var == 0 || var == 2);
                            if (!persist) poison(d_wsr, ws_bytes);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedW13);
                            const uint64_t c1 = p15_count(Exl3W4A8P15Kernel::kSharedMlp1Pass);
                            const uint64_t c2 = p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc);
                            const uint64_t c3 = p15_count(Exl3W4A8P15Kernel::kSharedMlpFused);
                            const Out      o  = run_set(persist ? d_wsp : d_wsr, M, d_x.dev_ptr());
                            const uint64_t d13 = p15_count(Exl3W4A8P15Kernel::kSharedW13) - c0;
                            // One `run_set` = plain F32 + plain BF16 + acc F32 + acc BF16 launches -> 4 W13 launches (2 with `y_acc`).
                            if (d13 != (fusable ? 4u : 0u)) ++cnt_bad;
                            if (p15_count(Exl3W4A8P15Kernel::kSharedMlp1Pass) != c1) ++cnt_bad; // never the W12b 1-pass kernel
                            if (fusable) {
                                if (p15_count(Exl3W4A8P15Kernel::kSharedMlpAcc) - c2 != 2u) ++cnt_bad;
                                if (p15_count(Exl3W4A8P15Kernel::kSharedMlpFused) - c3 != 4u) ++cnt_bad;
                            }
                            w13_runs += static_cast<size_t>(d13);
                            const size_t d = diff_out(o, ref);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p16w13 shared_w13 cb=%u I=%u N=%u M=%u var=%d diff=%zu\n", cb, I, N, M, var, d);
                            }
                            d_out += d;
                            const Out& q = row1[M - 1u]; // rows_exact: row M - 1 of this batch == the M = 1 launch on that row
                            for (size_t i = 0u; i < N; ++i) {
                                rows_bad += (o.y[static_cast<size_t>(M - 1u) * N + i] != q.y[i]) ? 1u : 0u;
                                rows_bad += (o.ybf[static_cast<size_t>(M - 1u) * N + i] != q.ybf[i]) ? 1u : 0u;
                            }
                            rows_bad += (o.sg[M - 1u] != q.sg[0]) ? 1u : 0u;
                            if (persist) dirty += done_nonzero(d_wsp);
                        }
                        // W13 -> W12b alternation on the SAME persistent workspace must still reproduce the reference (no done residue).
                        pin(0, 0);
                        d_out += diff_out(run_set(d_wsp, M, d_x.dev_ptr()), ref);
                        dirty += done_nonzero(d_wsp);
                        // Default route (env unset): bitwise too.
                        if (w13_env_unset && defaults_clean && env_unset("MAGNETO_EXL3_W4A8_SHARED_MLP_FUSED") &&
                            env_unset("MAGNETO_EXL3_W4A8_SHARED_ACC") && env_unset("MAGNETO_EXL3_W4A8_SHARED_FUSED")) {
                            pin(-1, 0);
                            exl3_w4a8_set_shared_fused_override_for_test(0);
                            const uint64_t c0 = p15_count(Exl3W4A8P15Kernel::kSharedW13);
                            d_out += diff_out(run_set(d_wsp, M, d_x.dev_ptr()), ref);
                            if (p15_count(Exl3W4A8P15Kernel::kSharedW13) - c0 != 0u) ++cnt_bad;
                            dirty += done_nonzero(d_wsp);
                        }
                    }
                    reset_hooks();
                    CHECK(d_out == 0u);
                    CHECK(rows_bad == 0u);
                    CHECK(dirty == 0u);
                    CHECK(cnt_bad == 0u);
                    CHECK(!fusable || w13_runs > 0u);
                    std::printf("  ok   p16w13 shared_w13 cb=%u K=%u I=%u N=%u route=%s diff=%zu rows_exact_diff=%zu done_dirty=%zu "
                                "w13_launches=%zu count_mismatch=%zu\n",
                                cb, K, I, N, fusable ? "w13" : "unfused", d_out, rows_bad, dirty, w13_runs, cnt_bad);
                }
            }
        }
    }

    // ---- (M3) DENSE_GEMM_W13 ------------------------------------------------------------------------------------------
    {
        const struct {
            uint32_t kb;
            uint8_t  cb;
        } cfgs[] = {{4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul1}, {6u, kExl3CodebookMul24}, {8u, kExl3CodebookMul1}};
        // N = 4096: BM = 128 for M = 129 .. 256 (>= 64 workgroups) and M > 256; M = 65 / 128 stay on the BM = 64 kernel (never counts).
        // M = 257 / 320: the last row block holds 1 / 64 rows -> the second M-wave is idle (still stores its weight tile + rows).
        const struct {
            uint32_t K, N, M, reps;
        } kruns[] = {{512u, 4096u, 65u, 1u},   {512u, 4096u, 128u, 1u},  {512u, 4096u, 129u, 1u}, {512u, 4096u, 200u, 1u},
                     {512u, 4096u, 257u, 1u},  {1024u, 4096u, 300u, 1u}, {512u, 4096u, 320u, 1u}, {1024u, 1280u, 512u, 1u},
                     {2048u, 2048u, 1024u, 16u}};
        auto bm128 = [](uint32_t M, uint32_t N) { return M >= 128u && (M > 256u || ((M + 127u) >> 7) * (N >> 7) >= 64u); };
        const bool w13_env_unset = env_unset("MAGNETO_EXL3_W4A8_DENSE_GEMM_W13");
        for (const auto& cf : cfgs) {
            for (const auto& rn : kruns) {
                if (rn.reps > 1u && cf.kb != 4u && cf.kb != 5u) continue; // keep the 16 x 1024 runs to two configs
                const uint32_t K = rn.K, N = rn.N, M = rn.M;
                const auto     tr  = rand_trellis(r, K, N, cf.kb);
                const auto     suh = rand_f16_signs(r, K);
                const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
                const auto     x   = rand_bf16(r, static_cast<size_t>(M) * K, 0.7);
                DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
                Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
                const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M, K, N);
                const uint64_t yb       = uint64_t(M) * N * 4u;
                DeviceBuffer   d_ws = dalloc(ws_bytes), d_y = dalloc(yb);
                const bool     on128 = bm128(M, N);
                size_t         d_out = 0u, cnt_bad = 0u, w13_runs = 0u, n_cmp = 0u;
                auto run = [&](int w13, bool f32) {
                    reset_hooks();
                    exl3_w4a8_set_dense_8w_override_for_test(1);
                    exl3_w4a8_set_prefill_w8_override_for_test(1);
                    exl3_w4a8_set_prefill_w11_override_for_test(1);
                    exl3_w4a8_set_dense_gemm_w13_override_for_test(w13);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, yb));
                    const uint64_t a_g = p15_count(Exl3W4A8P15Kernel::kDenseGemmW13);
                    const uint64_t a_w = p15_count(Exl3W4A8P15Kernel::kPrefillW11);
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                    auto           y  = dl_bits(d_y, static_cast<size_t>(M) * N, f32);
                    const uint64_t dg = p15_count(Exl3W4A8P15Kernel::kDenseGemmW13) - a_g;
                    if (p15_count(Exl3W4A8P15Kernel::kPrefillW11) - a_w != (on128 ? 1u : 0u)) ++cnt_bad; // still the kW11 kernel
                    if (w13 >= 0 || w13_env_unset) {
                        const bool want = on128 && (w13 > 0); // default (env unset) = 0
                        if (dg != (want ? 1u : 0u)) ++cnt_bad;
                    }
                    w13_runs += static_cast<size_t>(dg);
                    return y;
                };
                for (bool f32 : {true, false}) {
                    const auto ref = run(0, f32);
                    for (uint32_t rep = 0u; rep < rn.reps; ++rep) {
                        const size_t d = diff_u32(run(1, f32), ref);
                        ++n_cmp;
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL p16w13 dense_gemm_w13 cb=%u kb=%u K=%u N=%u M=%u f32=%d rep=%u diff=%zu\n",
                                         cf.cb, cf.kb, K, N, M, f32 ? 1 : 0, rep, d);
                        }
                        d_out += d;
                    }
                    const size_t dd = diff_u32(run(-1, f32), ref); // default route
                    ++n_cmp;
                    d_out += dd;
                }
                reset_hooks();
                CHECK(d_out == 0u);
                CHECK(cnt_bad == 0u);
                CHECK(!on128 || w13_runs > 0u);
                std::printf("  ok   p16w13 dense_gemm_w13 cb=%u kb=%u K=%u N=%u M=%u reps=%u cmp=%zu diff=%zu w13_launches=%zu "
                            "count_mismatch=%zu\n",
                            cf.cb, cf.kb, K, N, M, rn.reps, n_cmp, d_out, w13_runs, cnt_bad);
            }
        }
    }

    reset_hooks();
}
