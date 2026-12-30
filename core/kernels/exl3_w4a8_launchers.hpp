#pragma once

// kernels/exl3_w4a8_launchers.hpp — Pure-C++20 Host ABI for Native EXL3 `W4A8` INT8 WMMA (`383 TOPS`) +
// Exact `sdot4` SIMT + Deterministic `int32` Atomic MoE Kernels (`gfx1201`).
//
// ZERO `<hip/...>` headers. Streams and device pointers travel as `void*`.
// Every kernel in `core/kernels/exl3_w4a8_wmma.hip` is compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`)
// and runs exact integer dots (`v_dot4_i32_i8` / `v_wmma_i32_16x16x16_iu8`) over `int8` trellis weights
// (`q_i8 = ((byte_sum(w16 * 0x83DCD12D) + 3) >> 2) - 128`) and symmetric `int8` activations (`x_rot -> i8`).
// Result: M = 1 == every row of M = 2..8192 (`rows_exact` 0-bit-diff across plain decode, MTP, DFlash2, C16, prefill).
//
// Codebooks / bit-rates (`Exl3LinearView::codebook`, `Exl3MoeGroupView::codebook`, see `exl3_mul1_launchers.hpp`):
//   - `codebook == 2` (default): ExLlamaV3 `mul1` (`0x83DCD12D`), dequant `a_scale * (alpha * dot_i8 + beta * sum_a)`.
//   - `codebook == 3`: EXL3-INT8 `mul24` (`0x00DCD12D`), `alpha = kMul24Alpha`, `beta = kMul24Beta = 0` (no `sum_a` term).
//   - Dense / shared gate+up `k_bits` in {4, 5, 6, 8}; routed-MoE experts `k_bits` in {4, 5, 6}.
//   - gate+up (shared and MoE w13) must share ONE codebook; MoE `down` carries its own.
//   - The codebook ALSO fixes the 16x16 tile ELEMENT MAP (state j = 0..7 of wave32 lane l; the bit stream is shared):
//       `codebook == 2` (`mul1`):  k = (l & 3) * 2 + {0, 1, 8, 9}[j & 3],  n = (l >> 2) + 8 * (j >> 2)
//       `codebook == 3` (`mul24`): k = 8 * (l >> 4) + j,                   n = l & 15   (WMMA B-fragment layout:
//         the decoded lane IS its `v_wmma_i32_16x16x16_iu8` B fragment, zero cross-lane shuffles / LDS transposes).
//     Nothing in this ABI changes with the map: same views, same workspaces, same launch counts.
//   Every launcher below is a silent no-op (returns `void`, launches nothing) for an unsupported `k_bits` / `codebook`
//   / shape combination, so callers must gate on the same predicates BEFORE calling.

#include "exl3_compact_plan.hpp"
#include "exl3_mul1_launchers.hpp"
#include <cstdint>

namespace magneto::kernels {

// Workspace required by `launch_exl3_w4a8_dense` (activation i8/scale/sum + optional Split-K i32 partials).
//   = 1024                                      [P14-W1] `uint32_t done[256]` atomic Split-K counters (offset 0)
//   + 256B-align(max_m * max_k)                 activations a_i8
//   + 2 * 256B-align(4 * max_m)                 a_scale F32 + sum_a I32
//   + 256B-align(16 * min(max_m, 64) * min(max_n, 4096) * 4)   Split-K i32 partials (M <= 64 only; unused for M > 64)
// e.g. max_m = 8192, K = 2048, N = 6144: 16 MiB + 64 KiB + 16 MiB = ~32.06 MiB (fits the 64 MiB `exl3_w_f16` scratch);
// K = 4096 -> ~48 MiB; K = 8192 -> ~80 MiB (callers must size-guard, as `Qwen4Graph::linear_exl3` does).
uint64_t exl3_w4a8_dense_ws_bytes(uint32_t max_m, uint32_t max_k, uint32_t max_n) noexcept;

// Activation quantizer (standalone, per-row independent):
//   x_bf16[M, K] -> H128(x * suh) -> a_i8[M, K], a_scale[M] F32, sum_a[M] I32 inside `ws`.
// Note: `launch_exl3_w4a8_dense` handles quantization internally (or fused for M=1).

// Unified EXL3 W4A8 dense projection:
//   - M == 1 && !force_no_fused: single-launch fused `H128(x*suh) -> i8` + `sdot4` + Split-K + `H128_N * svh`
//   - M < wmma_min_m: `sdot4` SIMT (`rows_exact`, deterministic Split-K)
//   - wmma_min_m <= M <= 63: `wmma_i32_16x16x16_iu8` `bm16` (0 weight LDS, deterministic Split-K for N < 4096;
//     M <= 16: fused on-the-fly quantizer, see Phase 13 [P13-W1] below)
//   - M >= 64 (up to 8192): `BN=128, BK=32` `wmma_i32_16x16x16_iu8` GEMM with cooperative LDS weight decode (each
//     trellis tile is loaded + decoded ONCE per workgroup and shared by all M-waves; ZERO HBM weight reconstruct):
//       `BM=128` (512 threads) when `M >= 128 && (M > 256 || ceil(M/128) * N/128 >= 64)`, else `BM=64` (256 threads).
//     Any non-multiple-of-BM `M` is handled by zero-filled / masked tail rows.
void launch_exl3_w4a8_dense(void* stream,
                            const void* x_bf16,
                            const Exl3LinearView& w,
                            void* y_out,
                            void* dense_ws,
                            uint32_t M,
                            bool out_is_f32,
                            uint32_t wmma_min_m = 4u,
                            bool force_simt = false);

// ---------------------------------------------------------------------------------------------------------------
// Phase 12 [12-2]: pre-quantized (`preq`) shared-input projections (NEW; nothing above changed signature).
// ---------------------------------------------------------------------------------------------------------------
// `H128(x * suh) -> i8` depends ONLY on `(x, suh, K)`. When several projections read the SAME `x_bf16[M, K]` AND carry
// a bit-identical `suh_f16[K]` (same device handle, or deduplicated contents), quantize once and reuse:
//
//     if (exl3_w4a8_preq_enabled()) {
//         launch_exl3_w4a8_preq(st, x, w0.suh_f16, ws, M, K, need_sum_a);   // 1 launch, M blocks
//         launch_exl3_w4a8_dense_preq(st, w0, y0, ws, M, f32);              // no FWHT / quantize
//         launch_exl3_w4a8_dense_preq(st, w1, y1, ws, M, f32);              // reuses the same activation
//     } else { launch_exl3_w4a8_dense(st, x, w0, y0, ws, M, f32); ... }
//
// Workspace: the SAME `dense_ws` (>= `exl3_w4a8_dense_ws_bytes(M, K, max N over the consumers)`). The quantized
// activation lives in its `(M, K)`-only prefix (`a_i8`, `a_scale` F32 per row, `sum_a` I32 per row), which the
// consumers never write (they only use the Split-K `part` tail), so it stays valid until the next
// `launch_exl3_w4a8_preq` / `launch_exl3_w4a8_dense` / `launch_exl3_w4a8_shared_gate_up` on that workspace.
// No allocation, no host sync: HipGraph-capturable like every other launcher here.
//
// `launch_exl3_w4a8_preq`:
//   - M == 1 && K <= 4096: `k_exl3_w4a8_had_quant_m1` (1 block) writes the pre-packed word layout consumed by
//     `k_exl3_w4a8_gemv_m1_preq`. `need_sum_a == false` skips the `sum_a` reduction (1 barrier instead of 2) and is
//     valid ONLY if every consumer has `codebook == 3` (`mul24`, `beta == 0`); pass `true` if any is `mul1`.
//     The word layout is codebook-AGNOSTIC (this launcher has no codebook argument): `mul1` and `mul24` consumers may
//     share one pre-quantized activation; each reads it through its own tile element map.
//   - otherwise (M >= 2, or K in (4096, 8192]): plain `a_i8` via `k_exl3_w4a8_had_quant` (always with `sum_a`).
//   Silent no-op for `M == 0`, null pointers, `K % 128 != 0` or `K > 8192`.
// `launch_exl3_w4a8_dense_preq`: same dispatch / defaults / no-op predicates as `launch_exl3_w4a8_dense`, minus the
//   quantizer. `(M, w.K)` MUST equal the `(M, K)` of the preceding `launch_exl3_w4a8_preq` on `dense_ws`.
//   - M == 1 && K <= 4096: `k_exl3_w4a8_gemv_m1_preq` — wave-private `sdot4` over the pre-quantized words: 0 barriers
//     with Split-K (N <= 4096, + the 32-thread reduce), exactly 1 LDS-only barrier for SK == 1.
//   - M >= 2: the regular SIMT / `bm16` / GEMM kernels over the pre-quantized rows.
// Results are 0-bit-diff vs `launch_exl3_w4a8_dense` for every `M`, `k_bits`, codebook and output dtype.
void launch_exl3_w4a8_preq(void* stream,
                           const void* x_bf16,
                           const void* suh_f16,
                           void* dense_ws,
                           uint32_t M,
                           uint32_t K,
                           bool need_sum_a = true);

void launch_exl3_w4a8_dense_preq(void* stream,
                                 const Exl3LinearView& w,
                                 void* y_out,
                                 void* dense_ws,
                                 uint32_t M,
                                 bool out_is_f32,
                                 uint32_t wmma_min_m = 4u,
                                 bool force_simt = false);

// `MAGNETO_EXL3_W4A8_PREQ` (read once; default 0): 0 = off, 1 = pre-quantized dedup MoE + this explicit API,
// 2 = additionally route the single-projection `launch_exl3_w4a8_dense(M == 1, K <= 4096)` through
// `had_quant_m1` + `gemv_m1_preq` (A/B knob; one extra launch vs the fused kernel).
// `exl3_w4a8_preq_enabled()` == (mode >= 1). The two launchers above work regardless of the mode; callers gate on it.
bool exl3_w4a8_preq_enabled() noexcept;

// Test hook: `-1` = env / default, `0` / `1` / `2` = force that `MAGNETO_EXL3_W4A8_PREQ` mode.
void exl3_w4a8_set_preq_override_for_test(int mode) noexcept;

// Zero-`sum_a` note (`codebook == 3`): the `mul24` WMMA dense paths (`M >= wmma_min_m`, `bm16` and BM=64/128 GEMM) and
// `gemv_m1_preq` decode two's-complement weights and multiply signed x signed, so `sum_a` is neither computed
// (`k_exl3_w4a8_had_quant_nosum` / `had_quant_m1<false>`) nor read. Outputs stay 0-bit-diff vs the SIMT reference.

// Shared-expert gate+up+sigmoid_gate+SiLU fusion for M == 1..16 (`K <= 2048`):
//   M == 1..4: fused quantize + `sdot4` Split-K; M == 5..16: `prep` quantize + `bm16` WMMA (weights read ONCE for all rows);
//   [P13-W1] default: M == 5..16 run ONE fused launch (`MAGNETO_EXL3_W4A8_SHARED_FUSED`, see below).
// Computes:
//   mid[M, I] BF16 = silu(W_gate(x)) * W_up(x)
//   sg_f32[M]  F32  = sigmoid(x @ gate_inp_bf16)  (`sg_bf16` is [K] BF16 vector)
// `shared_ws` needs >= `exl3_w4a8_dense_ws_bytes(M, max_k, max_i)` (no extra bytes for M == 5..16).
void launch_exl3_w4a8_shared_gate_up(void* stream,
                                     const void* x_bf16,
                                     const Exl3LinearView& gate_w,
                                     const Exl3LinearView& up_w,
                                     const void* gate_inp_bf16,
                                     void* mid_bf16,
                                     void* sg_f32,
                                     void* shared_ws,
                                     uint32_t M);

// Unified EXL3 W4A8 routed MoE (`M >= 1`, `topk <= 8`, `E <= 256`, `I % 128 == 0`, `N % 128 == 0`):
//   [P14-W1] the workspace additionally holds a 256B-align(8 * max(max_m, 64) * N) `int64` accumulator + a 1 KiB `done`
//   header ([P14b]) (see
//   `MAGNETO_EXL3_W4A8_MOE_I64` below); every `w2` path then runs ONE single-pass `int64` atomic launch.
//   - 2 <= M <= dedup max M (`MAGNETO_EXL3_MOE_DEDUP_MAX_M`, default 16) && M * topk <= dedup max P
//     (`MAGNETO_EXL3_MOE_DEDUP_P_MAX`, default 128, clamped to 128) && K <= 2048 (checked first): 1-WG expert-dedup
//     single-read -> 0-bit-diff vs SIMT. Phase 12 [12-2] sub-paths (same workspace, same signature):
//       * `MAGNETO_EXL3_W4A8_PREQ >= 1` (default): every grouped `(expert, token)` row is quantized ONCE for gate + up
//         (`k_exl3_w4a8_moe_dedup_preq`) instead of once per `I / 128` block, then
//           M >= `MAGNETO_EXL3_MOE_DEDUP_WMMA_MIN_M` (default 4) && I <= 4096: `v_wmma_i32_16x16x16_iu8` over ONE
//             16-row tile per unique expert (`dedup_w13_wmma` + `dedup_w2_wmma`), each expert's weights read once;
//           else: SIMT `sdot4` tiles of <= 4 pairs (M <= 7) / <= 8 pairs (`dedup_w13_preq` + `dedup_w2`).
//       * `MAGNETO_EXL3_W4A8_PREQ=0`: the Phase 10A / 11 fused per-block quantize + SIMT tiles.
//     NOTE: this dedup threshold is independent of the `wmma_min_m` argument below (which only selects between the
//     non-dedup fused SIMT and the grouped WMMA paths).
//   - M < wmma_min_m: fused `M=1..3` SIMT `sdot4` w13 (reads BF16 x, quantizes in LDS) + `w2` (`int32` atomic +
//     int64 overflow replay) -> 0-bit-diff vs WMMA!
//   - M >= wmma_min_m: graph-safe 2-pass bucketing + `wmma_i32_16x16x16_iu8` w13 (`kBM=16` for M<=32, `64` for M>32)
//     + `w2` (`int32` atomic into `acc_i32` + finalize + `int64` overflow replay). Zero `ypair` HBM traffic!
uint64_t exl3_w4a8_moe_ws_bytes(uint32_t max_m, uint32_t topk, uint32_t E, uint32_t K, uint32_t I, uint32_t N) noexcept;

void launch_exl3_w4a8_moe_forward(void* stream,
                                  const void* x_bf16,
                                  const void* expert_ids_i32,
                                  const void* expert_wts_f32,
                                  const Exl3MoeGroupView& gate_w,
                                  const Exl3MoeGroupView& up_w,
                                  const Exl3MoeGroupView& down_w,
                                  void* y_out,
                                  void* ws,
                                  uint32_t M,
                                  uint32_t topk,
                                  bool out_is_f32,
                                  uint32_t wmma_min_m = 4u);

// ---------------------------------------------------------------------------------------------------------------
// Compact 3-bucket verify MoE (`MAGNETO_EXL3_MOE_VERIFY_COMPACT=1`, default 0, latched once; `exl3_compact_plan.hpp`).
// ---------------------------------------------------------------------------------------------------------------
// When enabled, every `launch_exl3_w4a8_moe_*` call with `exl3_compact_shape_ok(M, topk, E, K, I)` (2 <= M <= 64,
// K <= 2048) runs, instead of the dedup / SIMT / grouped routes:
//   `moe_compact_plan` (one zero-atomic bucketing launch) -> `dedup_preq` -> `moe_compact_w13` (Split-K 4 / 2 / 1,
//   XOR-swizzled LDS activations) -> `moe_compact_epi` -> `dedup_w2_wmma` -> finalize.
// Same integer dots and FP32 epilogue expressions as the dedup WMMA chain. It takes precedence over the default
// `MOE_GUDN_P28` route (not over an explicit GUDN launcher call) and does not co-dispatch the P22 / P23 shared
// expert: `*out_shared_done` stays false and the caller runs the shared expert itself.
// `exl3_w4a8_moe_ws_bytes` grows by `exl3_compact_ws_layout(..).total` while enabled.
// Test override: `exl3_moe_verify_compact_override()` (set before sizing). Counter: compact forwards issued.
uint64_t exl3_w4a8_moe_compact_launch_count_for_test() noexcept;

// Test hook (`-1` = use env/default, `0` = disable BM=128, `>0` = force BM=128 for M >= min_m).
void exl3_w4a8_moe_set_bm128_override_for_test(int min_m) noexcept;

// Test hook for the 1-WG expert-dedup single-read MoE (`M = 2..max_m`, `M * topk <= 128`, `K <= 2048`; no extra
// workspace beyond `exl3_w4a8_moe_ws_bytes`): `-1` = use env `MAGNETO_EXL3_MOE_DEDUP_MAX_M` (default `16`), `0` = off,
// `>0` = dedup max M (clamped to 16).
void exl3_w4a8_moe_set_dedup_override_for_test(int max_m) noexcept;

// Phase 12 [12-2] test hooks (`-1` = use env / default):
//   - dedup max P: `MAGNETO_EXL3_MOE_DEDUP_P_MAX` (default 128; `0` = dedup off, values > 128 clamp to 128).
//   - dedup WMMA min M: `MAGNETO_EXL3_MOE_DEDUP_WMMA_MIN_M` (default 4; `>= 17` keeps every dedup M on SIMT `sdot4`,
//     `<= 2` sends every dedup M through WMMA).
void exl3_w4a8_moe_set_dedup_p_max_override_for_test(int p_max) noexcept;
void exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(int min_m) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 12 [12-9B]: W4A8 squeeze (no signature / workspace changes; every knob below is 0-bit-diff by construction,
// because all dots are exact `int32` and every FP32 epilogue expression is unchanged).
// ---------------------------------------------------------------------------------------------------------------
// * Zero-`sum_a` everywhere for `codebook == 3` (`mul24`): besides the WMMA paths of [12-2], the SIMT paths
//   (`gemv_m1_fused`, `gemv_simt`, shared gate+up `M = 5..16`, SIMT dedup MoE `dedup_w13` / `dedup_w13_preq` /
//   `dedup_w2`) now decode two's-complement weights and run signed x signed `v_dot4`, so `launch_exl3_w4a8_dense`
//   always uses `k_exl3_w4a8_had_quant_nosum` for `mul24` (`sum_a` is neither computed nor read; garbage in its
//   workspace slot is harmless). `launch_exl3_w4a8_preq(M >= 2)` still writes `sum_a` (it has no codebook argument).
// * `MAGNETO_EXL3_W4A8_BM16_PF` (default 4; 1 / 2 / 4): trellis pipeline depth of the 16-row WMMA strips
//   (`dense_bm16`, `shared_gu_bm16`). 1 = the pre-[12-9B] loop (one HBM trellis load in flight per wave); 2 / 4 keep
//   that many tiles in flight and request the A fragments one tile ahead. `dense_bm16`: M <= 16 uses the value,
//   M = 17..32 min(value, 2), M = 33..63 always 1. `shared_gu_bm16`: 1 -> 1, >= 2 -> 4.
// * `MAGNETO_EXL3_W4A8_SK` (default 0 = heuristic): forces the dense / shared Split-K factor to 1..16 (clamped to
//   the Split-K workspace capacity `16 * min(N, 4096) / N` and to `K / 16`). A/B only.
// * `MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M` (default 7): SIMT dedup MoE uses <= 4-pair tiles for `M <= value`, <= 8-pair
//   tiles above (`>= 16`: always 4-pair tiles, `0`: always 8-pair tiles).
// * The fused SIMT dedup w13 (`MAGNETO_EXL3_W4A8_PREQ=0`, the default) streams K in two halves through LDS:
//   ~16.7 KiB (8-pair tiles, was ~40.3 KiB = one 512-thread workgroup per 64 KiB CU) / ~8.4 KiB (4-pair, was ~20.2).
//
// Test hooks (`-1` = env / default):
//   - bm16 pipeline depth: 1, 2 or 4 (other values round down to the nearest of those).
//   - Split-K: 0 = heuristic, 1..16 = forced (same clamps as the env knob).
//   - dedup 4-pair-tile max M: any `>= 0` value (see `MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M`).
void exl3_w4a8_set_bm16_pf_override_for_test(int depth) noexcept;
void exl3_w4a8_set_sk_override_for_test(int sk) noexcept;
void exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(int max_m) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 13 [P13-W1]: fused W4A8 `bm16` launches (no signature / workspace changes; 0-bit-diff by construction: exact
// `int32` dots, the `had_quant` quantizer sequence and every FP32 epilogue expression unchanged).
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_BM16_FUSED` (default 0 since [P15-W1b]; opt-in): `launch_exl3_w4a8_dense` runs `k_exl3_w4a8_dense_bm16_fused` for the
//   `bm16` rows `wmma_min_m <= M <= 16`: `H128(x * suh) -> i8` is computed on the fly by every workgroup into LDS
//   (only its own Split-K k-tiles, compacted), so the separate `had_quant[_nosum]` launch disappears. Shapes whose LDS
//   rows exceed ~60 KiB (K = 4096 / SK = 1 / M >= 15, K = 8192 / SK = 1 / M >= 8) silently keep the unfused chain.
//   0 = off; 2 = additionally every non-`force_simt` M = 1..16 (incl. M = 1 and M < `wmma_min_m`; A/B + tests).
// * `MAGNETO_EXL3_W4A8_BM16_NOSK_N` (default 0 = off; e.g. 4096): `bm16` strips (fused or not,
//   `launch_exl3_w4a8_dense` and `launch_exl3_w4a8_dense_preq`) run SK = 1 for `N >= value`: single pass with the in-kernel `H128_N * svh`
//   epilogue, no `sk_reduce_had[_zs]`. A forced `MAGNETO_EXL3_W4A8_SK` takes precedence.
// * `MAGNETO_EXL3_W4A8_SHARED_FUSED` (default 1 iff ATOMIC_SK >= 1, [P15-W1]): `launch_exl3_w4a8_shared_gate_up` runs ONE
//   `k_exl3_w4a8_shared_gu_fused` launch (quantize gate + up in-block, gate/up `bm16` strips with SK = 1, SwiGLU +
//   sigmoid-gate epilogue) instead of `shared_prep_gu` + `shared_gu_bm16` + `shared_gu_reduce` for M = 5..16.
//   0 = off; 2 = every M = 1..16 (also replaces the M <= 4 `shared_gu_sk` + `shared_gu_reduce`). `shared_ws` unused.
// * `MAGNETO_EXL3_W4A8_BM16_PF=1` (the legacy-loop A/B anchor) disables BOTH fusions (pre-[P13-W1] chains).
//
// Test hooks (`-1` = env / default): fused modes 0 / 1 / 2; NOSK threshold (`0` = off). The counter returns the
// number of fused dense / shared launches issued so far (host-side, monotonically increasing; coverage assertions).
void     exl3_w4a8_set_bm16_fused_override_for_test(int mode) noexcept;
void     exl3_w4a8_set_bm16_nosk_n_override_for_test(int n) noexcept;
void     exl3_w4a8_set_shared_fused_override_for_test(int mode) noexcept;
uint64_t exl3_w4a8_fused_launch_count_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 14 [P14-W1]: atomic Split-K, multi-projection launches, single-pass `int64` MoE (0-bit-diff by construction:
// exact `int32` / `int64` integer sums, every FP32 epilogue expression textually unchanged).
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_ATOMIC_SK` (default 2 since [P14b]). The dense workspace starts with a 1024 B `uint32_t done[256]` region
//   (one counter per 128-column block; `exl3_w4a8_dense_ws_bytes` includes it, every other region moved up 1024 B).
//   With Split-K, each workgroup stores its `int32` partials, fences, and arrives on `done[nb]`; the LAST one
//   (`atomicAdd == SK - 1`) reduces the SK partials (s ascending) + dequant + `H128_N` + `svh` in-kernel and resets
//   `done[nb] = 0` -> no `sk_reduce_had[_zs]` / `shared_gu_reduce` launch. Kernels: `gemv_m1_preq`, `gemv_simt`,
//   `dense_bm16`, `shared_gu_bm16` (SwiGLU epilogue; also SK == 1), `gemv_m1_fused` (mode 2 only). `done` is
//   re-zeroed by block 0 of every quantizer that precedes those kernels (`had_quant[_nosum]`, `had_quant_m1`,
//   `shared_prep_gu`, the multi quantizers), so a workspace whose first 1024 B were overwritten by another user between
//   calls (e.g. `Qwen4Graph`'s aliased `exl3_w_f16` scratch) stays correct.
//     0 = off (separate reduce launches, pre-[P14-W1] chains);
//     1 = on; the `M == 1` fused GEMV with SK > 1 is routed through `had_quant_m1` + atomic `gemv_m1_preq` (same 2
//         launches as fused + `sk_reduce_had`, 0-bit-diff);
//     2 = additionally the in-kernel reduce of `gemv_m1_fused` itself (1 launch for M == 1). NOTHING upstream
//         re-zeroes `done` on that path: only valid if no other kernel writes the first 1024 B of `dense_ws` between
//         W4A8 calls (NOT true for `Qwen4Graph::linear_exl3`'s aliased scratch). A/B only.
//   Shapes with N > 32768 (> 256 column blocks) keep the separate reduce launch.
//
// * `launch_exl3_w4a8_dense_multi` (`MAGNETO_EXL3_W4A8_MULTI`, default 1): 2..4 projections reading the SAME
//   `x_bf16[M, K]` with identical K / `k_bits` / codebook (own `suh` / trellis / `svh` / N / output / dtype each) in
//   TWO launches total:
//     M == 1 (K <= 4096): `had_quant_m1_multi` (1 block per target) + `gemv_m1_preq_multi` over all column blocks;
//     2 <= M <= 63, `!force_simt && M >= wmma_min_m`: `had_quant[_nosum]_multi` + `dense_bm16_multi`.
//   Split-K over the concatenated column blocks (SK = 1 once they reach 64), atomic Split-K reduce in-kernel.
//   Falls back to `count` sequential `launch_exl3_w4a8_dense` calls (identical results) when
//   `MAGNETO_EXL3_W4A8_MULTI == 0` or `MAGNETO_EXL3_W4A8_ATOMIC_SK == 0`, `count < 2` or `> 4`, `M > 63`, the targets
//   are heterogeneous, the SIMT side is selected (`force_simt` / `M < wmma_min_m` for M >= 2), the column blocks
//   exceed 256, or the per-target activation slots (+ SK partials; SK is lowered first) do not fit
//   `exl3_w4a8_dense_ws_bytes(M, K, max N)`, i.e. the size callers already allocate for the widest target.
//   Every output is 0-bit-diff vs `launch_exl3_w4a8_dense` on that target alone.
//
// * `MAGNETO_EXL3_W4A8_MOE_I64` (default 1): routed-MoE `w2` kernels add `llrintf(v * 8192)` (|.| clamped to 2^53,
//   non-finite -> 0) as `int64` atomics into `acc_i64` in ONE pass (no overflow check, no `ovf_zero_i64` + replay
//   launches); `k_exl3_w4a8_moe_finalize_i64` outputs `float(acc) / 8192` and stores the slice back as 0. Identical
//   bits to the `int32` path whenever that path does not overflow (same round-half-even term, exact integer sums).
//   Above the `int32` guard (|term| > 16384) the `int32` path switches the WHOLE call to its 65536-scale replay, so
//   on / off then differ by rounding only (the `int64` result is the better-conditioned one).
//     0 = `int32` + replay (memset of `acc_i32` + flag);  1 = `int64`, one memset of the fixed header per call;
//     2 = `int64`, NO memset for M <= 64 ([P14b] fixed-offset header, see the Phase 14b block below: any
//         interleaving of M is valid on a workspace that was zero at first use and is written by nothing else).
//
// Test hooks (`-1` = env / default): atomic Split-K mode 0 / 1 / 2, multi 0 / 1, MoE `int64` mode 0 / 1 / 2. The
// counter returns the number of fused multi launches issued so far (host-side, monotonically increasing).
struct Exl3W4A8MultiTarget {
    Exl3LinearView w;
    void*          y_out      = nullptr;
    bool           out_is_f32 = false;
};

void launch_exl3_w4a8_dense_multi(void* stream,
                                  const void* x_bf16,
                                  const Exl3W4A8MultiTarget* targets,
                                  uint32_t count,
                                  void* dense_ws,
                                  uint32_t M,
                                  uint32_t wmma_min_m = 4u,
                                  bool force_simt = false);

void     exl3_w4a8_set_atomic_sk_override_for_test(int mode) noexcept;
void     exl3_w4a8_set_multi_override_for_test(int mode) noexcept;
void     exl3_w4a8_moe_set_i64_override_for_test(int mode) noexcept;
uint64_t exl3_w4a8_multi_launch_count_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 14b [P14b]
// ---------------------------------------------------------------------------------------------------------------
// * MoE workspace: it now starts with a FIXED header whose offsets depend on `E` only: `done[256]` (1 KiB) |
//   `counts[max(E, 2)]` | `acc_i64[max(M, 64)][N]`, then the M / topk dependent slices. Every call leaves the header
//   zero (`finalize_i64` re-zeroes rows 0 .. M - 1 -- the only rows `w2` writes --, block (0, 0) of every finalize
//   re-zeroes `counts`, the fused `simt_w13_sk` epilogue resets `done`), so `MAGNETO_EXL3_W4A8_MOE_I64=2` runs with
//   NO memset (not even `counts`) for M <= 64, for ANY interleaving of M on one workspace, provided the workspace was
//   zero at first use and NOTHING else writes it. M > 64 and mode 1 issue ONE memset of `[0, header + 8 M N)`.
//   `exl3_w4a8_moe_ws_bytes` includes the header and the 64-row minimum `acc_i64` slot. Callers that fill the
//   workspace with garbage between calls (some unit tests do) must use mode 1.
//   The DEFAULT STAYS 1: `Qwen4Graph::carve_workspace` places `exl3_moe_ws` in the phase-union scratch, which the
//   PLE / GDN / attention phases of every layer overwrite. Mode 2 becomes safe there once `exl3_moe_ws` (or its first
//   `1024 + 256B-align(4 * max(E, 2)) + 8 * 64 * N` bytes) is carved from the persistent EXL3 scratch instead.
// * `MAGNETO_EXL3_W4A8_ATOMIC_SK=2` additionally fuses `shared_gu_reduce` into `shared_gu_sk` (M <= 4 shared
//   gate+up). Default stays 1 (see the mode-2 caveat above: no upstream re-zero of `done`).
// * `MAGNETO_EXL3_W4A8_DEDUP_OPT` (default 1): routed-MoE w13 squeeze, 0-bit-diff vs 0:
//     `simt_w13_sk` (M < wmma_min_m, K == 2048 Split-K): first 4 trellis tiles requested before the quantizer, 4-deep
//       trellis stream; in the `int64` modes (where `done` is zero at entry) `simt_w13_epi` is fused into the last
//       Split-K workgroup of each (pair, 128-column block) -> one launch less.
//     `dedup_w13` (PREQ = 0 dedup MoE): each wave's first trellis tiles of K-half 0 / 1 are requested before the
//       quantizer loop / the K-half switch, then streamed 4 (4-pair tiles) / 2 (8-pair tiles) deep. LDS unchanged.
//   Test hook: `-1` = env / default, `0` / `1`.
void exl3_w4a8_moe_set_dedup_opt_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 15 [P15-W1]: W4A8 megakernels (0-bit-diff by construction: exact int32 / int64 integer sums, every FP32
// epilogue / quantizer expression textually unchanged; no signature change to anything above).
// ---------------------------------------------------------------------------------------------------------------
// * Defaults: `MAGNETO_EXL3_W4A8_SHARED_FUSED` is 1 when unset and `MAGNETO_EXL3_W4A8_ATOMIC_SK >= 1` (0 when
//   `ATOMIC_SK == 0`), derived at call time (env value / test override win). (`MAGNETO_EXL3_W4A8_BM16_FUSED` had the
//   same derived default here; [P15-W1b] makes it 0.) `MAGNETO_EXL3_W4A8_ATOMIC_SK` itself defaults to 2.
// * `dense_bm16_fused` with SK > 1 under `ATOMIC_SK=2`: atomic Split-K reduce IN-KERNEL (last-arriving workgroup, own
//   LDS scales) -> ONE launch instead of fused + `sk_reduce_had[_zs]`; modes 0 / 1 keep the separate reduce.
//   Arrival counters are SANITIZED at kernel entry: a counter value >= its arrival limit can only be foreign (0x5A /
//   0xFF poisoned or aliased workspace) and is CAS-ed to 0 before the first arrival, so poisoned workspaces stay exact.
// * `launch_exl3_w4a8_dense_multi`, 2 <= M <= 4 with `MAGNETO_EXL3_W4A8_MULTI_FUSED` = 1 ([P15-W1b] was tied to
//   BM16_FUSED, [P15-W1c] M <= 4 only), or 2 <= M <= 16 with `MULTI_FUSED` = 2 ([P16-W7] default): ONE `dense_bm16_multi_fused`
//   launch (each workgroup quantizes x with its own target's `suh` on the fly; no `had_quant[_nosum]_multi`). 0 = off
//   (M >= 5 under mode 1 also runs the [P14-W1] 2-launch chain). SK > 1 only under `ATOMIC_SK=2`
//   (else the [P14-W1] 2-launch chain). Counts as a multi launch AND as `Exl3W4A8P15Kernel::kMultiFused`.
// * Dedup routed MoE (2 <= M <= 16, the dedup predicates above) with `MAGNETO_EXL3_W4A8_DEDUP_FUSED` = 1 (opt-in; default 0
//   since [P15-W1b], the unfused `dedup_w13` + `dedup_w2` chain runs),
//   `int64` accumulation (`MAGNETO_EXL3_W4A8_MOE_I64` 1 / 2, or 3 with M <= 64), I <= 512, gate / up / down sharing ONE
//   codebook: `dedup_small` (4-pair tiles) -> ONE `k_exl3_w4a8_moe_dedup_w13_w2` (x quantized once per tile into LDS,
//   all I / 128 gate+up strips with a 4-deep trellis stream, quantized mid kept in LDS, w2 into `acc_i64`, grid
//   `(P, 2)`) -> `finalize_i64`. Workspace unchanged (`exl3_w4a8_moe_ws_bytes`). `int32` modes keep the unfused chain.
// * `launch_exl3_w4a8_shared_mlp`: shared expert gate+up (+ sigmoid gate) + down in ONE launch
//   (`MAGNETO_EXL3_W4A8_SHARED_MLP_FUSED`, default 1 = every 1 <= M <= 16; [P15-W1] was M <= 4), K <= 2048, I <= 512, N <= 8192,
//   `gate.k_bits == up.k_bits`, one codebook for gate / up / down, under `ATOMIC_SK=2`. Computes
//     y[M, N] = W_down(silu(W_gate(x)) * W_up(x))   (BF16-rounded `mid`, exactly the unfused chain),
//     sg_f32[M] = sigmoid(x @ gate_inp)
//   bit-identical to `launch_exl3_w4a8_shared_gate_up(.., mid_bf16, sg_f32, ws, M)` +
//   `launch_exl3_w4a8_dense(.., mid_bf16, down_w, y_out, ws, M, out_is_f32, wmma_min_m)`, which is also what it runs
//   when the fused predicates fail (`mid_bf16` = caller scratch `[M, I]` BF16, only touched by that fallback; with
//   `mid_bf16 == nullptr` the fallback is skipped). Single launch = ordered-ticket producers (gate+up strips) /
//   consumers (down column blocks) with an agent-scope spin; its counters live in `done[253..255]` of `ws` and are
//   self-zeroing + sanitized. Requires the `ATOMIC_SK=2` contract: pass a persistent workspace that nothing else
//   writes with small values in its first 1024 B between calls (e.g. `Qwen4Graph`'s `exl3_w4a8_ws`, NOT the aliased
//   `exl3_w_f16` scratch). `ws` >= `exl3_w4a8_shared_mlp_ws_bytes(max_m, K, I, N)`.
// * Test hooks (`-1` = env / default): shared MLP fused 0 / 1, dedup fused 0 / 1. The counters return the number of
//   launches of each P15 kernel issued so far (host-side, monotonically increasing; coverage assertions).
//
// ---------------------------------------------------------------------------------------------------------------
// Phase 15 [P15-W1b] (rocprof follow-up; still 0-bit-diff by construction, no signature change to anything above)
// ---------------------------------------------------------------------------------------------------------------
// * Defaults: `MAGNETO_EXL3_W4A8_DEDUP_FUSED` = 0 and `MAGNETO_EXL3_W4A8_BM16_FUSED` = 0 when unset (both stay opt-in
//   and tested; rocprof: `dedup_w13_w2` lost 24-48 tok/s). `MAGNETO_EXL3_W4A8_MULTI_FUSED` (NEW; [P16-W7] default 2) governs
//   `dense_bm16_multi_fused` inside `launch_exl3_w4a8_dense_multi` (previously tied to BM16_FUSED): 1 = M <= 4 only
//   ([P15-W1c] default), 2 = M <= 16 ([P16-W7] default), 0 = the [P14-W1] `had_quant[_nosum]_multi` + `dense_bm16_multi` chain.
//   `MAGNETO_EXL3_W4A8_BM16_PF=1` still disables it.
// * `launch_exl3_w4a8_shared_mlp`, M = 5..16: `MAGNETO_EXL3_W4A8_SHARED_MLP_FUSED` (0 = unfused, 1 = every M <= 16)
//   now also runs ONE launch, `k_exl3_w4a8_shared_mlp_med` (same predicates as above: K <= 2048, I <= 512,
//   N <= 8192, gate.k_bits == up.k_bits, one codebook, ATOMIC_SK = 2): the `shared_mlp_small` body in 4-row passes
//   with producer Split-K SKp = ceil(32 / (I / 128)) <= 8 (or the forced `MAGNETO_EXL3_W4A8_SK`, clamped to 8 and
//   K / 16), i.e. >= 32 producer workgroups at I = 512 + N / 128 down consumers, same ordered-ticket / poison-bit
//   `done[253..255]` handshake on the persistent workspace. Same workspace (`exl3_w4a8_shared_mlp_ws_bytes`).
//   0-bit-diff vs `launch_exl3_w4a8_shared_gate_up` (with `SHARED_FUSED=0`: `shared_prep_gu` sigmoid / quantizer)
//   + `launch_exl3_w4a8_dense`. When the predicates fail the unfused chain runs (`shared_gu_fused` gate+up under the
//   default `MAGNETO_EXL3_W4A8_SHARED_FUSED`, whose sigmoid gate is NOT bitwise vs `shared_prep_gu`).
// * `launch_exl3_w4a8_shared_mlp_acc` (`MAGNETO_EXL3_W4A8_SHARED_ACC`, default 1): when enabled, `accum_scaled_y`,
//   `y_accum_f32 != nullptr` and the single-launch kernel applies (the predicates above, M <= 16), the down epilogue
//   computes the exact F32 shared output `vf` and does
//       y_accum_f32[m * N + n] = y_accum_f32[m * N + n] + (sg_f32[m] * vf)
//   (textually `k_shared_scale_add`'s `routed + sgate * shared`, contraction off) -> returns true; `mid_bf16` and
//   `dnv_fallback_f32` are not touched, `sg_f32` is written as usual. 0-bit-diff vs
//   `launch_exl3_w4a8_shared_mlp(.., dnv, out_is_f32 = true, ..)` + `launch_moe_shared_scale_add(y_accum, dnv, sg,
//   y_accum, F32)`. Otherwise it runs exactly `launch_exl3_w4a8_shared_mlp(.., dnv_fallback_f32, out_is_f32 = true,
//   ws, M, wmma_min_m)` (unscaled F32 shared output; skipped when `dnv_fallback_f32 == nullptr`) and returns false, so
//   the caller runs `launch_moe_shared_scale_add`. Returns false WITHOUT launching anything on invalid arguments
//   (`ws == nullptr`, shapes / k_bits / codebooks outside the `launch_exl3_w4a8_shared_mlp` contract), or when the
//   fallback is needed but `mid_bf16 == nullptr` and the single-launch kernel does not apply. `ws` must be the
//   persistent workspace of at least `exl3_w4a8_shared_mlp_ws_bytes(M, K, I, N)` bytes (the caller's size check).
//   [P15-W1c] Trailing `void* y_out_bf16 = nullptr` (TP = 1 BF16 output): when `accum_scaled_y && y_accum_f32 != nullptr`
//   and the single-launch kernel applies, with `y_out_bf16 != nullptr` the down epilogue reads `r = y_accum_f32[idx]`,
//   forms `v = r + sg_f32[m] * vf` (contraction off, no fma: bitwise `k_shared_scale_add<true>`'s
//   `routed + sgate * shared`), and stores `((uint16_t*)y_out_bf16)[idx] = f2bf_rne(v)` (exact RNE, quiet-NaN
//   passthrough; `[M, N]` BF16, 2-byte aligned) -> returns true. `y_accum_f32` is left UNTOUCHED (read only).
//   `y_out_bf16 == nullptr` keeps the in-place `y_accum_f32[idx] = v` behavior. Same kernel instances (the choice is a
//   uniform runtime pointer branch at the final store). When the kernel does not apply the call returns false and
//   `y_out_bf16` is NOT written (the fallback only fills `dnv_fallback_f32`; the caller runs `launch_moe_shared_scale_add`
//   with a BF16 output itself).
// * Test hooks (`-1` = env / default): multi fused 0 / 1 / 2 ([P15-W1c]), shared acc 0 / 1. New counters: `kSharedMlpMed` (the
//   M = 5..16 kernel; also counted as `kSharedMlpFused`), `kSharedMlpAcc` (a fused launch with the acc epilogue).
enum class Exl3W4A8P15Kernel : uint32_t {
    kBm16FusedAtomic = 0u, // `dense_bm16_fused` with the in-kernel atomic Split-K reduce (ATOMIC_SK = 2, SK > 1)
    kMultiFused      = 1u, // `dense_bm16_multi_fused`
    kSharedMlpFused  = 2u, // any single-launch shared MLP (`shared_mlp_small` M <= 4, `shared_mlp_med` M = 5..16)
    kDedupW13W2      = 3u, // `moe_dedup_w13_w2`
    kSharedMlpMed    = 4u, // [P15-W1b] `shared_mlp_med` (M = 5..16)
    kSharedMlpAcc    = 5u, // [P15-W1b] single-launch shared MLP with the `y_accum += sg * y` epilogue
    kSharedMlp1Pass  = 6u, // [P16-W1] `shared_mlp_med_1p` single-pass M = 5..16 (weights read once; also counted as kSharedMlpMed)
    kRotQOpt         = 7u, // [P16-W1] `moe_rot_quant_2048_opt` (grouped MoE, K == 2048)
    kMoeBk32         = 8u, // [P16-W1] `moe_wmma_w13_bm128<.., kBk32>` (BK = 32: 2 K-tiles per LDS barrier)
    kDense8w         = 9u,  // [P16-W5] `dense_gemm<.., 128, k8W>` (256 threads, 2 x 4 wave grid, 64 x 32 per wave)
    kMoeW13Bm128_8w  = 10u, // [P16-W5] `moe_wmma_w13_bm128<.., kBk32, k8W>` (256 threads, BK = 32)
    kMoeW2Bm128_8w   = 11u, // [P16-W5] `moe_wmma_w2_bm128<.., k8W>` (256 threads; zero-`sum_a` for `mul24`)
    kDedupOpt2       = 12u, // [P16-W5] OPT2 `moe_dedup_w13<.., kOpt2>` + `moe_dedup_w2<.., kOpt2>` chain (once per dedup MoE forward)
    kMoeNoAtomic     = 13u, // [P16-W7] non-atomic prefill `moe_wmma_w2<.., kYpair>` + `moe_combine_bf16` (once per MoE forward)
    kDedupWmmaFused  = 14u, // [P16-W7] `moe_dedup_w13_wmma_fused` + `moe_dedup_w2_wmma` chain (once per dedup MoE forward)
    kDedupTile4      = 15u, // [P16-W8] SIMT dedup MoE chain that ran 4-pair tiles for M = 5..8 because `DEDUP_TILE4 = 1`
    kDedupCnt1       = 16u, // [P16-W8] SIMT dedup MoE chain launched with the block-uniform `cnt == 1` fast path enabled
    kRotQCache       = 17u, // [P16-W8] `moe_rot_quant_2048_opt` launched with the per-expert `gsuh` / `usuh` register cache
    kPrefillW8       = 18u, // [P16-W8] tuned (`PREFILL_W8 = 1`) `dense_gemm<.., k8W>` / `moe_wmma_w2_bm128_8w` launch
    kHadqReg         = 19u, // [P16-W9] register-only zero-`sum_a` quantizer (`had_quant_nosum_reg` / `had_quant_multi_reg`) launch
    kW13W9           = 20u, // [P16-W9] `moe_wmma_w13_bm128_8w<.., kW9>` launch (once per grouped MoE forward that ran it)
    kMoeCombineFused = 21u, // [P16-W10] `moe_combine_bf16<kFuseShared>`: routed combine + `shared_scale_add` in ONE launch (also counts kMoeNoAtomic)
    kRotQW10         = 22u, // [P16-W10] `moe_rot_quant_2048_w10` (2-pair batched pipeline; also counts kRotQOpt / kRotQCache as before)
    kDedupW10        = 23u, // [P16-W10] `moe_dedup_w13_w10` (full-K single-pass SIMT dedup w13; once per dedup MoE forward that ran it)
    kDedupW2W11      = 24u, // [P16-W11] `moe_dedup_w2_w11` (single-barrier SIMT dedup w2; once per dedup MoE forward that ran it)
    kPrefillW11      = 25u, // [P16-W11] `dense_gemm<.., kPp, kW11>` launch (32-row ping-pong epilogue; also counts kPrefillW8 / kDense8w)
    kDedupW13W12     = 26u, // [P16-W12] W12 SIMT dedup MoE `dedup_w13` (once per dedup MoE forward that ran it)
    kDedupW2W12      = 27u, // [P16-W12] W12 SIMT dedup MoE `dedup_w2` (once per dedup MoE forward that ran it)
    kRotQW12         = 28u, // [P16-W12] W12 grouped-MoE `K == 2048` `rot_quant` launch
    kCombineW12      = 29u, // [P16-W12] W12 `moe_combine_bf16` launch (once per non-atomic MoE forward that ran it)
    kBm16W13         = 30u, // [P16-W13] one `2 <= M <= 16` bm16 dense / multi launch under `BM16_W13` (128-WG Split-K + rolling refill)
    kSharedW13       = 31u, // [P16-W13] 2-kernel `shared_gu_w13` + `shared_down_w13` shared MLP (also counts kSharedMlpFused / Med / Acc)
    kDenseGemmW13    = 32u, // [P16-W13] `dense_gemm<.., kPp, kW11, kW13>` launch (also counts kPrefillW11 / kPrefillW8 / kDense8w)
    kDedupPrepW14    = 33u, // [P16-W14] ONE `moe_dedup_prep_w14` launch (`dedup_small` + `dedup_preq` fused; once per dedup MoE forward that ran it)
    kMoeW13Bm64W14   = 34u, // [P16-W14] `moe_wmma_w13_bm64_8w` launch (BM = 64, 8 waves; once per grouped MoE forward that ran it)
    kMoeW2Bm64W14    = 35u, // [P16-W14] `moe_wmma_w2_bm64_8w` launch (BM = 64, 8 waves; once per grouped MoE forward that ran it)
    kDedupW13W15     = 36u, // [P16-W15] `moe_dedup_w13_w15` (1 workgroup per tile, I == 512; also counts kDedupW10; once per forward)
    kDedupW2W15      = 37u, // [P16-W15] `moe_dedup_w2_w15` (single-barrier + CNT1 SIMT dedup w2; once per dedup MoE forward that ran it)
    kDenseSwizzleW15 = 38u, // [P16-W15] `dense_gemm` launch with the grouped L2 tile order (`swizzle_gm != 0`)
    kMoeFinP18       = 39u, // [P18-W1] routed-MoE forward whose `finalize_i64` ran inside `simt_w2` / `dedup_w2` (no finalize launch)
    kDensePreqReconP19 = 40u, // [P19-W1] `launch_exl3_w4a8_dense_preq` call that ran reconstruct-once in the `dense_ws` Split-K region
    kDenseI8GemmP19    = 41u, // [P19-W1] `dense_i8_gemm_p19` launch (2-chunk-deep A / B register prefetch; one per recon chunk)
    kDenseFuseQP19     = 42u, // [P19-W1] `dense_bm16_fq_p19` launch (quantizer fused into `dense_bm16`, no `had_quant` launch)
    kMoeW2PfP19        = 43u, // [P19-W1] `moe_wmma_w2_bm128_8w<.., kPp, kP19>` launch (next-`kg` mid rows prefetched into registers)
    kShared2kP20       = 44u, // [P20-W2] pre-quantized zero-spin shared MLP (`had_quant_multi_reg` + `shared_gu_p20` + `shared_down_w13`)
    kMoeW13_256tP20    = 45u, // [P20-W2] `moe_dedup_w13_p20` launch (256-thread dual-n-tile dedup w13; also counts kDedupW10)
    kMoePfMultiMP20    = 46u, // [P20-W2] 512-thread BM = 256 multi-M `moe_wmma_w13_bm256_p20` / `moe_wmma_w2_bm256_p20` launch (+1 each)
    kDensePfLdsBP20    = 47u, // [P20-W2] `dense_i8_gemm_p20` launch (LDS-shared B chunks; also counts kDenseI8GemmP19)
    kMultiMixedP21     = 48u, // [P21-W2] `dense_bm16_multi_fused_mixed` launch (mixed-`k_bits` multi; also counts kMultiFused)
    kDenseFusedP21     = 49u, // [P21-W2] single-target `launch_exl3_w4a8_dense` run as ONE `dense_bm16_multi_fused` (count 1) launch
    kDenseOccP21       = 50u, // [P21-W2] `dense_i8_gemm_p21` launch (BM = 64, <= 128 VGPRs; also counts kDenseI8GemmP19)
    kRotQTokP21        = 51u, // [P21-W2] `moe_rot_quant_2048_tok_p21` launch (token-major `x` reuse; also counts kRotQOpt)
    kMoeReconP22       = 52u, // [P22-W1] grouped MoE forward that took the `MOE_RECON_P22` hot / cold split (once per forward)
    kMoeReconW13P22    = 53u, // [P22-W1] `moe_w13_recon_p22` launch (one per hot-expert batch)
    kMoeReconW2P22     = 54u, // [P22-W1] `moe_w2_recon_p22` launch (one per hot-expert batch)
    kSharedFuseP22     = 55u, // [P22-W1] `launch_exl3_w4a8_moe_p22` call that ran the shared expert (`*out_shared_done = true`)
    kDedupPrecompP22   = 56u, // [P22-W1] dedup MoE forward that skipped its bucketing (`dedup_precomputed = true` honored)
    kSharedFuseDedupP23 = 57u, // [P23-W1] `PREQ = 0` dedup forward whose `dedup_w13_w10` co-dispatched the shared MLP (also kSharedFuseP22)
    kPfDenseP23         = 58u, // [P23-W1] `dense_i8_gemm_p23` launch (BM = 256 16-wave reconstruct-once GEMM; also counts kDenseI8GemmP19)
    kPfMoeP23           = 59u, // [P23-W1] grouped prefill MoE forward that ran >= 1 `PF_MOE_P23` sub-route (once per forward)
    kRotQP23            = 60u, // [P23-W1] `moe_rot_quant_2048_p23` launch (wave-per-pair; also counts kRotQOpt [+ kRotQCache])
    kCombineP23         = 61u, // [P23-W1] `moe_combine_bf16_p23` launch (also counts kMoeNoAtomic [+ kMoeCombineFused])
    kMoeOrderP23        = 62u, // [P23-W1] grouped forward whose `w13_bm128_8w` and / or `w2_bm128_8w` ran tile-major (once per forward)
    kDedupW2P24         = 63u, // [P24-W3] `moe_dedup_w2_p24` launch (256-thread single-barrier dedup w2, `kFin` capable; once per forward)
    kDedupW13Nb4P24     = 64u, // [P24-W3] dedup w13 W10 body run with 4 column blocks per workgroup (standalone or P23 co-dispatch; also kDedupW10)
    kPfDenseU4P24       = 65u, // [P24-W3] `dense_i8_gemm_u4_p24` launch (interleaved `uint4` B layout; also counts kDenseI8GemmP19; one per chunk)
    kDenseBm16P24       = 66u, // [P24-W3] paired-column-block `dense_bm16_multi_fused[_mixed]_p24` launch (also counts the P21 / P15 counters)
    kPfDenseBn256P27    = 67u, // [P27-B] `dense_i8_gemm_bn256_p27` launch (BN = 256 U4 GEMM; also counts kPfDenseU4P24 + kDenseI8GemmP19; per chunk)
    kPfDensePadP27      = 68u, // [P27-B] stall-padded `dense_i8_gemm_u4_p24` launch under DENSE_PF_P27 (also kPfDenseU4P24 + kDenseI8GemmP19)
    kPfMoeP27           = 69u, // [P27-B] grouped prefill MoE forward that ran >= 1 `MOE_PF_P27` sub-route (once per forward)
    kMoeEpiP27          = 70u, // [P27-B] `moe_wmma_w13_bm128_8w<.., kP27>` / `moe_wmma_w2_bm128_8w<.., kP27>` call (+1 for w13, +1 for w2)
    kRotQP27            = 71u, // [P27-B] `moe_rot_quant_2048_p27` launch (also counts kRotQP23 + kRotQOpt [+ kRotQCache])
    kCombineP27         = 72u, // [P27-B] `moe_combine_bf16_p27` launch (also counts kCombineP23 + kMoeNoAtomic [+ kMoeCombineFused])
    kDedupW13PreqP29    = 73u, // [P29] `dedup_w13_preq_p29` routed w13 (standalone or P22 co-dispatch slice; once per dedup forward)
    kDedupW13PreqNb2P29 = 74u, // [P29] ... in the 2-column-block form (mode 2, I == 256; also counts kDedupW13PreqP29)
    kDedupTile4M16P29   = 75u, // [P29] dedup forward (M = 9..16) that ran 4-pair tiles because of DEDUP_TILE4_M16_P29 (legacy rule: 8)
    kDedupW13W10P29W2    = 76u, // [P29-W2] `dedup_w13_w10_p29w2` routed w13 (standalone or P23 co-dispatch slice; once per dedup forward)
    kDedupW13W10Nb2P29W2 = 77u, // [P29-W2] ... in the 2-column-block form (kNbCols == 2; also counts kDedupW13W10P29W2)
    kGdnOutFuseP29W3     = 78u, // [P29-W3] `dense_bm16_gdn_out_fq_p29w3` launch (gated RMSNorm + suh + WHT-128 + i8 quant + bm16 o_proj)
    kMultiFqP29W3        = 79u, // [P29-W3] `dense_bm16_multi_fq_p29w3[_mixed]` launch (ordered-ticket dedup-suh multi; once per call)
    kMultiFqMixedP29W3   = 80u, // [P29-W3] ... the mixed-`k_bits` instance (also counts kMultiFqP29W3)
    kSingleFqP29W5       = 81u, // [P29-W5] single-target `launch_exl3_w4a8_dense` as ONE `dense_bm16_multi_fq_p29w3` (count 1) launch
    kW13NoInvP29W6       = 82u, // [P29-W6] P23 co-dispatch `p23_dedup_w13_w10_shared_p29w2<.., kNoInv = true>` launch (also counts kDedupW13W10P29W2)
    kW2NoInvP29W6        = 83u, // [P29-W6] fused-finalize `dedup_w2_p24<.., kFin = true, kNoInv = true>` launch (also counts kDedupW2P24)
};
constexpr uint32_t kExl3W4A8P15KernelCount = 84u;

uint64_t exl3_w4a8_shared_mlp_ws_bytes(uint32_t max_m, uint32_t K, uint32_t I, uint32_t N) noexcept;

void launch_exl3_w4a8_shared_mlp(void* stream,
                                 const void* x_bf16,
                                 const Exl3LinearView& gate_w,
                                 const Exl3LinearView& up_w,
                                 const Exl3LinearView& down_w,
                                 const void* gate_inp_bf16,
                                 void* mid_bf16,
                                 void* sg_f32,
                                 void* y_out,
                                 bool out_is_f32,
                                 void* ws,
                                 uint32_t M,
                                 uint32_t wmma_min_m = 4u);

bool launch_exl3_w4a8_shared_mlp_acc(void* stream,
                                     const void* x_bf16,
                                     const Exl3LinearView& gate_w,
                                     const Exl3LinearView& up_w,
                                     const Exl3LinearView& down_w,
                                     const void* gate_inp_bf16,
                                     void* mid_bf16,
                                     void* sg_f32,
                                     void* y_accum_f32,
                                     void* dnv_fallback_f32,
                                     void* ws,
                                     uint32_t M,
                                     uint32_t wmma_min_m = 4u,
                                     bool accum_scaled_y = true,
                                     void* y_out_bf16 = nullptr); // [P15-W1c] see the `y_out_bf16` note above

void     exl3_w4a8_set_shared_mlp_fused_override_for_test(int mode) noexcept;
void     exl3_w4a8_moe_set_dedup_fused_override_for_test(int mode) noexcept;
void     exl3_w4a8_set_multi_fused_override_for_test(int mode) noexcept; // [P15-W1b]
void     exl3_w4a8_set_shared_acc_override_for_test(int mode) noexcept;  // [P15-W1b]
// [P16-W1] Test hooks (`-1` = env / default; 0 / 1 force). `MAGNETO_EXL3_W4A8_SHARED_MLP_1PASS` (default 1: M = 5..16 single-pass
// fused shared MLP, WMMA producer + WMMA down, 0 = 4-row passes), `MAGNETO_EXL3_W4A8_ROTQ_OPT` (default 1: pipelined `moe_rot_quant_2048`, 0 = legacy),
// `MAGNETO_EXL3_W4A8_MOE_BK32` (default 1: `moe_wmma_w13_bm128` BK = 32, 0 = BK = 16). All three are 0-bit-diff vs their legacy path.
void     exl3_w4a8_set_shared_mlp_1pass_override_for_test(int mode) noexcept;
void     exl3_w4a8_moe_set_rotq_opt_override_for_test(int mode) noexcept;
void     exl3_w4a8_moe_set_bk32_override_for_test(int mode) noexcept;
uint64_t exl3_w4a8_p15_launch_count_for_test(Exl3W4A8P15Kernel k) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W5] 8-wave (256-thread, 2 workgroups / WGP) prefill GEMM / grouped-MoE kernels + dedup MoE squeeze.
// Exact int32 dots with unchanged FP32 epilogues -> 0-bit-diff vs the legacy (`0`) kernels.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_DENSE_8W` (default 1): the BM = 128 prefill GEMM of `launch_exl3_w4a8_dense` (M >= 64, BM = 128 route)
//   runs 256 threads = 8 waves (2 M-waves x 4 N-waves, 64 x 32 outputs = `acc[4][2]` per wave, 2 workgroups / WGP, same
//   BM = 128 / BN = 128 / BK = 32 and <= 32 KiB LDS) instead of the 512-thread 4 x 4 wave grid. 0 = legacy. Counted as
//   `Exl3W4A8P15Kernel::kDense8w`.
// * `MAGNETO_EXL3_W4A8_MOE_8W` (default 1): grouped routed MoE, BM = 128 route: `moe_wmma_w13_bm128` (only with the BK = 32
//   staging, i.e. `MAGNETO_EXL3_W4A8_MOE_BK32` != 0 and K % 32 == 0; it keeps counting `kMoeBk32`, plus `kMoeW13Bm128_8w`) and
//   `moe_wmma_w2_bm128` (`kMoeW2Bm128_8w`) run 256 threads (acc[4][2] per wave; w13: gate + up). The `mul24` w2 additionally
//   runs zero-`sum_a` (signed-weight dots, `mid_sum` never read; `dot_u8 - (sum << 7) == dot_i8` exactly in int32).
// * `MAGNETO_EXL3_W4A8_DEDUP_OPT2` (default 0, opt-in): SIMT dedup MoE `dedup_w13` (PREQ = 0: batched quantizer amax barrier for 4-pair
//   `mul24` tiles with the `suh` words loaded once, dedicated epilogue `sm` for 4-pair tiles = one barrier less) and
//   `dedup_w2` (the next `kg`'s trellis tiles and the `mid_sc` / `mid_sum` words are in flight across the `kg` barrier +
//   epilogue). The `dedup_w13` part builds on the [P14b] trellis prefetch, so it only runs when `MAGNETO_EXL3_W4A8_DEDUP_OPT`
//   != 0 (`DEDUP_OPT = 0` keeps meaning "the pre-[P14b] w13"); `dedup_w2` was never governed by DEDUP_OPT and follows OPT2
//   alone. Scope: 4-pair tiles get both w13 changes (the batched quantizer is `mul24` only), 8-pair tiles only the `dedup_w2`
//   change. `simt_w13_sk` stays governed by DEDUP_OPT. `kDedupOpt2` counts once per dedup MoE forward that ran the OPT2
//   `dedup_w13` / `dedup_w2` chain (SIMT tiles, `PREQ = 0` or `1`; not the WMMA preq route). 0 = the [P14b] kernels.
void exl3_w4a8_set_dense_8w_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_moe_8w_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_dedup_opt2_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W7] prefill MoE zero-`sum_a` / bank-conflict-free staging / non-atomic `w2`, decode speedups.
// ---------------------------------------------------------------------------------------------------------------
// * Zero-`sum_a` prefill MoE (`codebook == 3`, always on): `moe_wmma_w13` (BM = 16 / 64), `moe_wmma_w13_bm128` and
//   `moe_wmma_w13_bm128_8w` decode two's-complement weights and run signed x signed WMMA / `sdot4`, so `xg_sum` / `xu_sum` are
//   never read and `k_exl3_w4a8_moe_rot_quant_2048_opt<false>` (K == 2048, `ROTQ_OPT`) neither computes nor stores them.
//   The BK = 32 LDS weight staging `w[..][16 cols][4 words]` of `w13_bm128` / `_8w` is XOR-swizzled on its word-pair index
//   (`(kh ^ (col >> 3)) * 2`), so wave32 `ds_read_b64` / `ds_write_b64` fragment accesses are bank-conflict free. 0-bit-diff.
// * `MAGNETO_EXL3_W4A8_MOE_NOATOMIC` (default 1; `0` = off): grouped prefill MoE (`int32` accumulation modes, i.e. NOT the
//   `int64` single-pass modes, `M > 64`, `M >= wmma_min_m`, `K >= N` and `xg .. xg_sc >= 2 * M * topk * N` bytes -- always true
//   for `K >= N`) runs `w2` WITHOUT atomics: each pair writes `bf16(H128_N(acc) * svd)` into a BF16 `ypair[P][N]` scratch
//   (aliasing the dead `xg` / `xu` activations), then ONE `k_exl3_w4a8_moe_combine_bf16` launch computes
//   `y[m] = sum_k wts * ypair` in ascending `k` order (dropped experts `eid < 0 || eid >= E` are skipped; their rows are never
//   written). No `acc_i32` memset, no `ovf_zero_i64` / replay pass, no `finalize` (the combine kernel re-zeroes `counts[]`).
//   Deterministic, but NOT bit-identical to the fixed-point atomic path (BF16 intermediate): `rel_l2 < 1e-2`. Counted once
//   per forward as `Exl3W4A8P15Kernel::kMoeNoAtomic`.
// * `MAGNETO_EXL3_W4A8_MULTI_FUSED` default 2 (was 1): `launch_exl3_w4a8_dense_multi` runs the one-launch
//   `dense_bm16_multi_fused` for every `2 <= M <= 16` (1 = `M <= 4` only, 0 = the 2-launch chain).
// * `MAGNETO_EXL3_W4A8_DEDUP_WMMA_FUSED` (default 0 since [P16-W8], opt-in; `1` = on): dedup routed MoE (`2 <= M <= 16`, dedup predicates above) with
//   `M >= 5`, `codebook == 3` gate / up and `I <= 4096`: `dedup_small` (16-row tiles) -> ONE `k_exl3_w4a8_moe_dedup_w13_wmma_fused`
//   (quantize + gate + up `iu8` WMMA + epilogue per expert tile, 17,024 B LDS) -> `dedup_w2_wmma` -> `finalize`, whatever
//   `MAGNETO_EXL3_W4A8_PREQ` says. `M = 2..4` keep the SIMT / preq chains. 0-bit-diff vs the SIMT `dedup_w13` + `dedup_w2` chain.
//   Counted once per forward as `Exl3W4A8P15Kernel::kDedupWmmaFused`. [P16-W8] Default flipped to 0: with it off, M = 5..16
//   keeps the SIMT `dedup_w13` + `dedup_w2` chain (the faster decode route together with the W8 knobs below).
// Test hooks (`-1` = env / default, `0` / `1` force):
void exl3_w4a8_moe_set_noatomic_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W8] decode dedup MoE (M = 5..8), prefill `rot_quant` and BM = 128 8-wave tuning. Every knob is 0-bit-diff
// vs its `0` path (exact int32 dots, unchanged FP32 epilogue expression order); each has a test hook (`-1` = env / default).
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_DEDUP_TILE4` (default 1; `0` = off): SIMT dedup MoE (`dedup_small` + `dedup_w13` + `dedup_w2`) for
//   `M = 5..8` uses <= 4-pair tiles (half the LDS, twice the trellis prefetch depth, fewer VGPRs) instead of <= 8-pair
//   tiles. For `M` in 5..8 this knob alone decides (1 -> 4-pair, 0 -> 8-pair tiles; `MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M` is
//   ignored there); every other `M` keeps the `TILE4_MAX_M` rule. An expert with more than 4 pairs is split into several
//   <= 4-pair tiles by `dedup_small` (never more than `U <= P <= 128` tiles, the same bound as every tile size).
//   `kDedupTile4` counts the launches it applied to.
// * `MAGNETO_EXL3_W4A8_DEDUP_CNT1` (default 1; `0` = off): `dedup_w13` / `dedup_w2` (both tile sizes) run their post-prefetch body
//   with the tile's pair count as a compile-time `1` when the (block-uniform) tile holds a single pair, so the `j < cnt`
//   loops / `pk_hi` selects / accumulator rows beyond row 0 constant-fold away. `kDedupCnt1` counts the launches.
// * `MAGNETO_EXL3_W4A8_ROTQ_CACHE` (default 1; `0` = off): `moe_rot_quant_2048_opt` keeps the packed `gsuh` / `usuh` registers of
//   the previous pair and skips their loads when the next (expert-sorted) pair has the same expert. `kRotQCache` counts it.
// * `MAGNETO_EXL3_W4A8_PREFILL_W8` (default 1; `0` = the W7 kernels): the BM = 128 8-wave `dense_gemm<.., k8W>` and
//   `moe_wmma_w2_bm128_8w` epilogues use ping-pong `ep` strips (ONE barrier per 16-row strip instead of two), and
//   `moe_wmma_w2_bm128_8w` additionally prefetches the next `kg`'s first two trellis chunks during the last two chunks of the
//   current one. (`moe_wmma_w13_bm128_8w` is at the 32 KiB LDS limit; [P16-W9] tunes it separately via `W13_W9` below.)
//   `kPrefillW8` counts the launches. [P16-W9] The tuned (`kPp`) kernels additionally stage their weight tiles UNPADDED
//   (`[16 cols][4 words]`, 4 KiB less LDS) with the `(kh ^ (fr >> 3)) * 2` XOR word-pair swizzle (same bytes -> 0-bit-diff).
void exl3_w4a8_set_dedup_tile4_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_dedup_cnt1_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_rotq_cache_override_for_test(int mode) noexcept;
void exl3_w4a8_set_prefill_w8_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W9] register-only quantizers + `moe_wmma_w13_bm128_8w` tuning. Both knobs are 0-bit-diff vs their `0` path
// (exact int32 dots, identical FP32 / quantizer expression sequences) and are read from the environment ONCE (`HipGraph`-invariant).
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_HADQ_REG` (default 1; `0` = off): the zero-`sum_a` (`mul24`) quantizers of `launch_exl3_w4a8_dense`
//   (`k_exl3_w4a8_had_quant_nosum`) and `launch_exl3_w4a8_dense_multi` (`k_exl3_w4a8_had_quant_multi<false>`, M = 2..63) keep
//   `H128(x * suh)` in registers when `K <= 4096` and `K % 128 == 0` (no `K`-float LDS row: 32 B / 64 B of LDS, ONE barrier per
//   row / target instead of two). The multi variant quantizes ALL targets in ONE block per row, loading `x` once (grid
//   `(M, 1)` instead of `(M, count)`). Bit-identical `a_i8`, `a_scale` and `done` (block 0 still zeroes `done` before the
//   `m >= M` exit). `K > 4096`, `mul1` (needs `sum_a`) and `launch_exl3_w4a8_preq` (M >= 2 always writes `sum_a`: its SIMT
//   `rows_exact` consumer reads it even for `mul24`) keep the legacy kernels. Counted as `Exl3W4A8P15Kernel::kHadqReg`.
//   `exl3_w4a8_set_hadq_reg_override_for_test`: `mode < 0` resets to env `MAGNETO_EXL3_W4A8_HADQ_REG` (default 1, `"0"` disables).
// * `MAGNETO_EXL3_W4A8_W13_W9` (default 1; `0` = off, only with `MOE_8W` + BK = 32): `moe_wmma_w13_bm128_8w` swaps the two 8-byte
//   halves of every activation staging row `r` with `(r >> 3) & 1` (bank-conflict-free `ds_read_b64`, readers take half
//   `kh ^ (fr >> 3)`) and ping-pongs its epilogue strips between two UNPADDED `[gate / up][16][128]` int32 buffers (32 KiB: the
//   staging union size): ONE barrier per 16-row strip + one up front (<= 9 instead of <= 16). Counted as `Exl3W4A8P15Kernel::kW13W9`.
//   `exl3_w4a8_moe_set_w13_w9_override_for_test`: `mode < 0` resets to env `MAGNETO_EXL3_W4A8_W13_W9` (default 1, `"0"` disables).
void exl3_w4a8_set_hadq_reg_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_w13_w9_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W10] fused MoE combine + `shared_scale_add`, 2-pair `rot_quant`, full-K `dedup_w13`. Every knob is 0-bit-diff vs
// its `0` path (exact int32 dots, identical FP32 expression sequences, contraction off), read from the environment ONCE
// (`HipGraph`-invariant); test hooks: `-1` = env / default, `0` / `1` force.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_MOE_COMBINE_FUSED` (default 1; `0` = off): see `launch_exl3_w4a8_moe_forward_fused`. The non-atomic prefill
//   `moe_combine_bf16` (now 8 columns / thread, `uint4` loads) additionally folds the shared expert
//   `v = acc + sg[m] * shared[m, c]` (`acc` = the exact F32 ascending-`k` fold, i.e. the F32 `rt` the unfused chain hands to
//   `k_shared_scale_add`) and stores F32 (`out_is_f32`) or `f2bf_rne(v)` straight into `y_out`.
// * `MAGNETO_EXL3_W4A8_ROTQ_W10` (default 0 since [P16-W11]; opt-in `1`; needs `ROTQ_OPT`): grouped-MoE `K == 2048` `rot_quant` runs
//   `moe_rot_quant_2048_w10` (<= 512 blocks of ~P / 512 consecutive expert-sorted pairs, 2 pairs per iteration under ONE barrier,
//   unpacked `gsuh` / `usuh` cached across same-expert pairs). Counts `kRotQW10` (+ `kRotQOpt` / `kRotQCache` as before).
// * `MAGNETO_EXL3_W4A8_DEDUP_W10` (default 1; `0` = off): SIMT dedup MoE `dedup_w13` (PREQ = 0, `DEDUP_OPT` = 1, `DEDUP_OPT2` = 0,
//   4-pair tiles, K <= 2048) runs `moe_dedup_w13_w10`: the activations of the tile are quantized ONCE per workgroup (batched
//   `mul24` amax barrier) into a FULL-K LDS row (no K-half switch / drain), and a workgroup covers 2 column blocks
//   (`kNbCols` = 2 when `P * ceil((I / 128) / 2) >= 80`, else 1) reading the same LDS rows, with a parallel 2-column epilogue.
//   With the knob on (and `MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M` neither overridden nor set) M = 9..16 also use 4-pair tiles.
//   Test values `2` / `3` additionally force `kNbCols` = 2 / 1. Counts `kDedupW10` once per forward that ran it.
void exl3_w4a8_moe_set_combine_fused_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_rotq_w10_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_dedup_w10_override_for_test(int mode) noexcept;

// [P16-W11] * `MAGNETO_EXL3_W4A8_DEDUP_W2_W11` (default 0 since [P16-W11b]; opt-in "1"): the SIMT dedup MoE `dedup_w2` (4-pair tiles, `DEDUP_OPT2` = 0,
//   `I % 128 == 0`, `1 <= I / 128 <= 4`, `N % 128 == 0`; any other case keeps the legacy kernel) runs `moe_dedup_w2_w11`: each wave owns
//   whole `kg` groups (one shuffle reduce per `kg`, no cross-wave combine), ONE 8-tile-deep trellis pipeline, ONE LDS-only barrier,
//   epilogue scalars requested before the dots, `kNbCols` = 2 column blocks per workgroup when `P * ceil((N / 128) / 2) >= 256`.
//   Exact int32 dots + the textually identical ascending-`kg` FP32 epilogue -> 0-bit-diff (all `MOE_I64` modes). Test values `2` / `3`
//   force `kNbCols` = 2 / 1; `-1` = env / default. Counts `kDedupW2W11` once per forward that ran it.
void exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(int mode) noexcept;

// [P16-W11] * `MAGNETO_EXL3_W4A8_PREFILL_W11` (default 1; `"0"` = the W8 `kPp` epilogue; only on the `PREFILL_W8` BM = 128 8-wave route):
//   `launch_exl3_w4a8_dense`'s `dense_gemm<.., kPp>` writes two 16-row strips (32 rows) per epilogue barrier into two UNPADDED ping-pong
//   `[32][128]` int32 buffers (32 KiB = the LDS union), 1 + ceil(n_strips / 2) <= 5 barriers instead of <= 9. Mainloop unchanged (padded
//   `[6]` weight staging). Same per-row expressions -> 0-bit-diff. Counts `kPrefillW11`; `-1` = env / default.
void exl3_w4a8_set_prefill_w11_override_for_test(int mode) noexcept;

// [P16-W12] host knobs (env read ONCE -> `HipGraph`-invariant; test hooks `-1` = env / default):
// * `MAGNETO_EXL3_W4A8_DEDUP_W12` (default 0; `1` = on): SIMT dedup MoE `dedup_w13` / `dedup_w2` W12 kernels. Test-only override values
//   `2` / `3` are accepted (env values clamp to 0 / 1) and currently behave like `1`. Counts `kDedupW13W12` / `kDedupW2W12`.
//   - w13: whenever the `DEDUP_W10` route applies (4-pair tiles, PREQ = 0, `DEDUP_OPT` on, `DEDUP_OPT2` off, K <= 2048) it runs
//     `moe_dedup_w13_w12` instead of `dedup_w13_w10` (also still counted as `kDedupW10`): 256 threads (8 waves, each owning 16 columns
//     of gate AND up), one column block per workgroup. For `mul24`, each `x_bf16` chunk is loaded once for gate + up and both amax
//     reductions share one barrier. Per-row scales stay in registers, the 4 KiB `sm` is not aliased onto `s_ap`, and the kernel uses
//     20800 B of LDS with `__launch_bounds__(256, 3)`. 0-bit-diff vs `dedup_w13_w10` / `dedup_w13`.
//   - w2: 4-pair tiles, `DEDUP_OPT2` off, `DEDUP_W2_W11` == 0 and `w4_dedup_w2_w11_geom_ok` (`1 <= I / 128 <= 4`, `N % 128 == 0`) ->
//     `moe_dedup_w2_w12` (`DEDUP_W2_W11 >= 1` still selects `dedup_w2_w11`). 256 threads, each wave runs all `8 * I / 128` k-tiles of its
//     16 columns in one `kPf = 4` trellis stream, so each `kg`'s int32 dot is complete in registers. The dots go to disjoint
//     `sm[kg][row][128]` slots (8192 B LDS) behind a single barrier, then the same ascending-`kg` FP32 fold as `dedup_w2`.
//     `__launch_bounds__(256, 4)`, `DEDUP_CNT1` supported (still counts `kDedupCnt1`). 0-bit-diff vs `dedup_w2`.
// * `MAGNETO_EXL3_W4A8_ROTQ_W12` (default 0; `1` = on; needs `ROTQ_OPT`, and `ROTQ_W10` == 0 since W10 takes precedence): the
//   grouped-MoE `K == 2048` `rot_quant` runs `moe_rot_quant_2048_w12`. It keeps `_opt`'s 1 pair per barrier with a 1-pair lookahead and
//   adds an UNPACKED `gsuh` / `usuh` cache (f16 -> f32 only on an expert change; new-expert words requested one pair ahead), a 2-deep
//   `sorted -> ids` meta pipeline, `tok = pair >> log2(topk)` for a power-of-two `topk`, and host-checked 8 B aligned `uint2` loads.
//   It launches <= 1024 blocks (vs 2048) with `__launch_bounds__(256, 4)`. 0-bit-diff vs `_opt` (`kSum` on / off, `ROTQ_CACHE` 0 / 1).
//   Counts `kRotQW12` (+ `kRotQOpt`, + `kRotQCache` when `ROTQ_CACHE` is on, as before).
// * `MAGNETO_EXL3_W4A8_COMBINE_W12` (default 0; `1` = on): the non-atomic prefill MoE combine (`MOE_NOATOMIC`, fused or not)
//   runs `moe_combine_bf16_w12`. Each 256-thread block covers `kRows` = 4 / 2 / 1 rows (`N <= 512` / `<= 1024` / else) with
//   `256 / kRows` threads x 8 columns per row, so TP = 2 `N = 1024` keeps every thread busy. Per row, lanes `k < topk` (<= 32) load
//   `ids` / `wts` once per wave; `__ballot` gives the kept-`k` mask and `__shfl` broadcasts `wts` (no LDS, no barrier). Kept `k`s are
//   walked ascending in batches of 4, with all 4 `uint4` `ypair` loads issued before the adds. `topk > 32` uses the legacy loop.
//   Same ascending-`k` FP32 fold, shared fold and stores -> 0-bit-diff vs `combine_bf16`. `__launch_bounds__(256, 4)`.
//   Counts `kCombineW12` (+ `kMoeNoAtomic`, + `kMoeCombineFused` when fused, as before).
void exl3_w4a8_moe_set_dedup_w12_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_rotq_w12_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_combine_w12_override_for_test(int mode) noexcept;

// [P16-W13] host knobs (all default 1; `"0"` restores the exact W12b launches; env read ONCE -> `HipGraph`-invariant; test hooks:
// `-1` = env / default, `0` / `1` force). Every knob is 0-bit-diff vs its `0` path: Split-K partials and every WMMA / `sdot4` dot are
// exact `int32` (integer addition is associative, so no Split-K factor changes any bit), and the FP32 epilogues are textually the
// W12b ones.
// * `MAGNETO_EXL3_W4A8_BM16_W13`: (1) `2 <= M <= 16` bm16 routes (`launch_exl3_w4a8_dense` / `_preq` WMMA bm16 + fused, and
//   `launch_exl3_w4a8_dense_multi`, fused or chained) raise the Split-K target from ~64 to ~128 workgroups: `ceil(128 / (N / 128))`
//   instead of `ceil(64 / ..)`, still >= 4 k-tiles per slice, <= 16, within the `part` capacity (multi: the existing `total <= cap`
//   loop) and only where the W12b heuristic already split (`N / 128 < 64`, `N <= 4096`, not forced by `MAGNETO_EXL3_W4A8_SK`,
//   not removed by `BM16_NOSK_N`), e.g. N = 2048: SK 4 -> 8. (2) the `dense_bm16[_multi]` / `dense_bm16_multi_fused` trellis
//   stream (`w4_bm16_strips_pf` / `w4_bm16_run1`, `kPf = 4`) refills slot `j` with tile `i + 4` right after decoding it (rolling
//   1-for-1) instead of a burst of 4 loads per 4 decodes (no `n0` / `n1` shadow registers). Counts `kBm16W13` once per such launch;
//   `exl3_w4a8_bm16_w13_last_sk_for_test` returns the Split-K of the last counted launch.
// * `MAGNETO_EXL3_W4A8_SHARED_W13`: `launch_exl3_w4a8_shared_mlp[_acc]` (same predicates as the W12b single launch: `SHARED_MLP_FUSED`,
//   `ATOMIC_SK = 2` persistent workspace, I <= 512, N <= 8192, one gate / up `k_bits` + codebook, M <= 16) runs TWO 256-thread
//   non-spinning kernels instead of the 512-thread persistent ticket / spin kernel: `shared_gu_w13` (grid `(I / 128) * SKp`,
//   SKp ~ ceil(128 / (I / 128)), one workgroup = strip x Split-K slice, gate then up through the WMMA strip loop, last arriver = the
//   unchanged `shared_gu_reduce` / SwiGLU / `H128(mid * dsuh)` / amax epilogue into `hr` / `am`, sigmoid by slice (0, 0)) and
//   `shared_down_w13` (grid `(N / 128) * SKd`, each workgroup quantizes `mid_q`, streams its k-tile slice, last arriver = the unchanged
//   down epilogue incl. `y_acc` / BF16 `y_out_bf16`). Stream order replaces the spin. Counters used: `done[0 .. 3]` (gu strips),
//   `done[4 .. 67]` (down column blocks); `done[253 .. 255]` stay untouched and every launch leaves `done[]` all-zero. Partials
//   live in the workspace's dense `a_i8 / part` region (derived from `exl3_w4a8_shared_mlp_ws_bytes`); infeasible shapes (SKp < 2,
//   gu LDS > 32 KiB, ...) fall back to the W12b kernels. Counts `kSharedW13` + `kSharedMlpFused` (+ `kSharedMlpMed` for M >= 5,
//   + `kSharedMlpAcc` with `y_acc`), NOT `kSharedMlp1Pass`.
// * `MAGNETO_EXL3_W4A8_DENSE_GEMM_W13` (needs `PREFILL_W11` / `PREFILL_W8` / `DENSE_8W`, i.e. the BM = 128 8-wave kernel):
//   `dense_gemm<.., kPp, kW11, kW13>` stores chunk ck + 1's weight tiles and activations into the other LDS stage buffer INSIDE chunk
//   ck's WMMA loop (same buffers, padded `[6]` weight staging, same barrier count). Counts `kDenseGemmW13` (+ `kPrefillW11` ...).
void exl3_w4a8_set_bm16_w13_override_for_test(int mode) noexcept;
void exl3_w4a8_set_shared_w13_override_for_test(int mode) noexcept;
void exl3_w4a8_set_dense_gemm_w13_override_for_test(int mode) noexcept;
uint32_t exl3_w4a8_bm16_w13_last_sk_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W14]: fused dedup-MoE prep, pre-quantized multi-projection dense, BM = 64 8-wave grouped-MoE kernels.
// Exact int32 dots / unchanged FP32 epilogues -> 0-bit-diff vs the `0` / unfused routes. Env read ONCE (`HipGraph`-invariant);
// test hooks: `-1` = env / default.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_DEDUP_PREP_W14` (default 1; `"0"` disables): the pre-quantized dedup MoE (`MAGNETO_EXL3_W4A8_PREQ >= 1`, both the
//   WMMA and the SIMT-preq sub-routes) runs `k_exl3_w4a8_moe_dedup_prep_w14` = `dedup_small` + `dedup_preq` in ONE `(1 + P)`-workgroup
//   launch instead of two. Block 0 is exactly `dedup_small` (tile table / `sorted` / `counts[0..1]`); block `1 + t` quantizes pair `t`
//   (gate + up, exactly the `dedup_preq` body) into its grouped row `pos(t)`, which it derives itself from `ids`
//   (`pos = #{valid ids < eid} + #{earlier pairs of the same expert}` -- the `dedup_small` rule), so no workgroup waits for another.
//   Same bytes in `sorted` / `off` / `toff` / `counts` / `xg` / `xu` / `x{g,u}_{sc,sum}` as the two-launch chain. `kDedupPrepW14` counts it.
// * `MAGNETO_EXL3_W4A8_MOE_BM64_W14` (default 1; `"0"` disables; unset / empty = default; any other non-empty value, numeric or not, e.g. `"1"` / `"abc"` = forced on): grouped prefill MoE
//   (`launch_exl3_w4a8_moe_forward`) on the BM = 128 8-wave route (`M >= MAGNETO_EXL3_MOE_BM128_MIN_M`, default 1024, `MOE_8W`, BK = 32)
//   with `65 <= M <= 8192` runs BM = 64 8-wave BK = 32 `moe_wmma_w13_bm64_8w` + `moe_wmma_w2_bm64_8w` instead of the `bm128_8w`
//   pair (2 M-waves x 32 rows x 4 N-waves x 32 columns, half of the activation LDS (w13 32 KiB incl. the epilogue strips / w2 ~17 KiB), no
//   ~33% tail padding of BM = 128 expert buckets; the
//   bucketing prefix scan / `tiles` use BM = 64). Same swizzled / ping-pong structure as `bm128_8w<.., kW9>` / `<.., kPp>` and the same
//   `int32` atomic / `int64` / non-atomic `ypair` epilogues. Default-on applies ONLY when the BM = 128 route was reached by its default
//   threshold: an explicit `MAGNETO_EXL3_MOE_BM128_MIN_M` (env or test hook) keeps the exact `bm128_8w` kernels unless
//   `MOE_BM64_W14` is itself explicitly set to 1 (hook value `1` or env `MAGNETO_EXL3_W4A8_MOE_BM64_W14=1`). `0` always = `bm128_8w`.
//   Counts `kMoeW13Bm64W14` / `kMoeW2Bm64W14` (and NOT `kMoeBk32` / `kMoeW13Bm128_8w` / `kW13W9` / `kPrefillW8` / `kMoeW2Bm128_8w`).
void exl3_w4a8_moe_set_dedup_prep_w14_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_bm64_w14_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W15]: decode dedup MoE `w13` / `w2` restructuring + prefill `dense_gemm` L2 tile swizzle. Code defaults (after the P16-W15
// A/B, see STATE.md): `MAGNETO_EXL3_W4A8_DEDUP_W13_W15` = 0 and `MAGNETO_EXL3_W4A8_DEDUP_W2_W15` = 0 (opt-in "1"), `MAGNETO_EXL3_W4A8_SWIZZLE_W15`
// = 1 (`"0"` disables). All three are read from the environment ONCE (`HipGraph`-invariant) and are 0-bit-diff
// vs their `0` path (exact int32 dots, textually identical FP32 quantizer / epilogue expressions). Test hooks: `-1` = env / default.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_DEDUP_W13_W15`: whenever the `DEDUP_W10` route runs (PREQ = 0, `DEDUP_OPT` on, `DEDUP_OPT2` off, 4-pair tiles,
//   K <= 2048) with `DEDUP_W10 == 1` (the test-only values 2 / 3 keep forcing the W10 column-block variants), `DEDUP_W12` off and
//   `I == 512` (`(I >> 7) == 4`), `moe_dedup_w13_w15` replaces `moe_dedup_w13_w10`: ONE 512-thread workgroup per tile (grid
//   `(1 [+ stall bump], P [+ 1])`, `__launch_bounds__(512, 2)`) covers all 4 column blocks, so the activation quantizer and its `x_bf16` /
//   `gsuh` / `usuh` loads run once per tile (W10: once per 1 | 2 column blocks). `s_ap[2][4][512]` (16 KiB) stays alive across the 4
//   blocks; blocks 0 / 1 store their dots to a separate 8 KiB `s_sm01`, blocks 2 / 3 alias the dead `s_ap` -> 24960 B static LDS; ONE
//   continuous `kPf = 4` trellis stream over the 4 blocks; one 16-wave epilogue. `DEDUP_CNT1` supported. Counts `kDedupW13W15` AND
//   (as before) `kDedupW10`. 0-bit-diff vs `dedup_w13_w10` / `dedup_w13`.
// * `MAGNETO_EXL3_W4A8_DEDUP_W2_W15`: SIMT dedup `w2` with 4-pair tiles, `1 <= I / 128 <= 4` and `N % 256 == 0` runs `moe_dedup_w2_w15`
//   (= `moe_dedup_w2_w11`: one LDS barrier instead of one per `kg`, whole-`kg` wave ownership, 8-tile continuous trellis prefetch across
//   `(column block, kg)`, 2 column blocks per workgroup, + the `DEDUP_CNT1` single-pair constant fold) for EVERY `DEDUP_OPT2` value (it
//   replaces `dedup_w2<.., kOpt2>` for both 0 and 1). An explicit `DEDUP_W2_W11 >= 1` or `DEDUP_W12 >= 1` (OPT2 off) keeps those kernels.
//   All `MOE_I64` modes (`int64` single pass; `int32` + `ovf_zero_i64` + 65536-scale replay). Test-only override values 2 / 3 force 2 / 1
//   column blocks per workgroup. Counts `kDedupW2W15`. 0-bit-diff vs `dedup_w2`.
// * `MAGNETO_EXL3_W4A8_SWIZZLE_W15`: the prefill `dense_gemm` (every BM = 64 / 128 variant of `launch_exl3_w4a8_dense[_preq]`, M >= 64)
//   gets a runtime workgroup-uniform `swizzle_gm` argument (no new template instance, no LDS, scalar index math only): for
//   `M >= 512 && N >= 512` it is 8 and the launched grid, linearized in dispatch order, is remapped so consecutive workgroups sweep 8
//   M-blocks per weight column block (grouped L2 tile order); trailing padding blocks of `avoid_2048_wave_stall` exit. Same grid, every
//   tile computed once by the unchanged body. Counts `kDenseSwizzleW15` per swizzled launch.
void exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(int mode) noexcept;
void exl3_w4a8_set_swizzle_w15_override_for_test(int mode) noexcept;

// * `launch_exl3_w4a8_dense_multi_preq`: the pre-quantized twin of `launch_exl3_w4a8_dense_multi` for 2..4 projections that share ONE
//   pre-quantized activation (bit-identical `suh_f16` contents; the caller already ran `launch_exl3_w4a8_preq(.., w0.suh_f16, dense_ws,
//   M, K = targets[0].w.K, need_sum_a)` on `dense_ws`, `need_sum_a = true` iff the (common) codebook is `mul1`). The activation is read
//   from the `(M, K)` prefix of the `exl3_w4a8_dense_ws_bytes` layout (offsets: `exl3_w4a8_dense_ws_a_offsets`, `sum_a` at `a_scale_off +
//   256B-align(4 * M)`), and the `done[256]` header must be all-zero (the quantizer zeroes it; every launch here leaves it zero).
//   It runs the SAME second launch as the [P14-W1] chain -- `dense_bm16_multi` (2 <= M <= 63, `M >= 4`) / `gemv_m1_preq_multi`
//   (M == 1, K <= 4096) -- with all targets pointing at the single shared slot (no quantizer, no `dense_bm16_multi_fused`), atomic
//   Split-K over the concatenated column blocks. Returns true iff it launched; returns false and launches NOTHING when
//   `MAGNETO_EXL3_W4A8_MULTI == 0` / `ATOMIC_SK == 0`, `count` is not 2..4, `M > 63` / `M == 0`, `force_simt` / `2 <= M < 4`, the targets are
//   heterogeneous (K / `k_bits` / codebook), column blocks exceed 256, a pointer is null, or the Split-K partials do not fit
//   `exl3_w4a8_dense_ws_bytes(M, K, max N)` (SK is lowered first). Callers then run `launch_exl3_w4a8_dense_preq` per target.
//   `sk_mode`: 0 = the dense Split-K heuristic (and `MAGNETO_EXL3_W4A8_SK`), `1..16` = force that Split-K (same clamps; ignored once
//   the concatenated column blocks reach 64). Outputs are 0-bit-diff vs `launch_exl3_w4a8_dense_multi` on the same targets / `x`.
//   The workspace prefix `(done, a_i8, a_scale, sum_a)` is NOT modified.
bool launch_exl3_w4a8_dense_multi_preq(void* hip_stream,
                                       const Exl3W4A8MultiTarget* targets,
                                       uint32_t count,
                                       void* dense_ws,
                                       uint32_t M,
                                       uint32_t sk_mode = 0u,
                                       bool force_simt = false);

// ---------------------------------------------------------------------------------------------------------------
// Phase 16 [P16-W16]: reconstruct-once zero-trellis INT8 WMMA dense prefill + pre-quantized dedup-MoE prep.
// Both knobs are read from the environment ONCE (`HipGraph`-invariant); test hooks: `-1` = env / default.
// ---------------------------------------------------------------------------------------------------------------
// * `launch_exl3_w4a8_dense_recon`: `launch_exl3_w4a8_dense` for the prefill `dense_gemm` route (`codebook == 3`, `k_bits` in {4, 5, 6, 8}) without
//   the `ceil(M / 128)`-fold redundant trellis decode: the activations are quantized ONCE (`had_quant_nosum`, same launch as the dense path),
//   then for each chunk of `chunk_n = min(N, ((recon_scratch_bytes / K) / 128) * 128)` columns (a multiple of 128 -> `H128_N` exact) the
//   trellis tiles are decoded ONCE into `recon_scratch` as pre-swizzled `int8` WMMA B fragments (`K * chunk_n` bytes) and a 256-thread
//   BM = 128 / BN = 128 / BK = 64 `v_wmma_i32_16x16x16_iu8` GEMM (18 KiB LDS: activations only, 2 workgroups / WGP) streams them straight into
//   registers (no decode in the K loop). Exact `int32` dots + the unchanged `svh` / `H128_N` / `a_scale` epilogue -> 0-bit-diff vs
//   `launch_exl3_w4a8_dense` (BF16 and F32 outputs, any `M`).
//   `recon_scratch` (>= 16 B aligned, device memory) is written / read only by this call and MUST NOT alias `dense_ws` or `x_bf16` / `y_out`
//   (e.g. `Qwen4Graph`'s `exl3_w_f16` scratch when `dense_ws` is the persistent W4A8 workspace). `dense_ws` needs the usual
//   `exl3_w4a8_dense_ws_bytes(M, K, N)`. Launches: 1 quantizer + 2 per chunk (`reconstruct`, GEMM); the host never syncs / allocates.
//   Falls back to EXACTLY `launch_exl3_w4a8_dense(stream, x_bf16, w, y_out, dense_ws, M, out_is_f32, wmma_min_m, force_simt)` when:
//   `MAGNETO_EXL3_W4A8_RECON_I8_W16 == 0` (default 1), `force_simt`, `M < MAGNETO_EXL3_W4A8_RECON_I8_MIN_M` (default 512, clamped to
//   [64, 16384]), `M < wmma_min_m`, `recon_scratch == nullptr` / misaligned, `recon_scratch_bytes < K * 128`, `codebook != 3`, unsupported
//   `k_bits`, `K` / `N` not multiples of 128, `K > 8192` (the dense path's own limit), `dense_ws == nullptr` or `M == 0`.
// * Hooks: recon enable `0` / `1` force; min M `> 0` forces that value (same clamp), `<= 0` = env / default. The counter returns the number
//   of calls that took the reconstruct path (host-side, monotonically increasing).
// * `MAGNETO_EXL3_W4A8_MOE_PREPQ_W16` (default 1; `"0"` disables): the dedup routed MoE (`2 <= M <= 16`, the dedup predicates above, `K <= 2048`,
//   `MAGNETO_EXL3_W4A8_PREQ` UNSET -- an explicit `PREQ = 0` (env or `exl3_w4a8_set_preq_override_for_test(0)`) keeps the legacy
//   inline-quantizing route; `PREQ >= 1` keeps its own routes) quantizes every `(expert, token)` pair ONCE in ONE `dedup_prep` launch (bucketing + `H128` + quantize,
//   `dedup_small` + `dedup_preq` fused) and runs the SIMT `dedup_w13_preq` + `dedup_w2` + finalize behind it, instead of re-quantizing the
//   tile rows inside every column block of `dedup_w13`. Same workspace, fixed grids, 0-bit-diff vs `0`. The counter returns the number of
//   dedup MoE forwards that took the route (`M == 1` never takes the dedup path).
void     exl3_w4a8_set_recon_i8_w16_override_for_test(int mode) noexcept;
void     exl3_w4a8_set_recon_i8_min_m_override_for_test(int min_m) noexcept;
void     exl3_w4a8_set_moe_prepq_w16_override_for_test(int mode) noexcept;
uint64_t exl3_w4a8_recon_i8_w16_launches_for_test() noexcept;
void     exl3_w4a8_reset_recon_i8_w16_launches_for_test() noexcept;
uint64_t exl3_w4a8_moe_prepq_w16_launches_for_test() noexcept;
void     exl3_w4a8_reset_moe_prepq_w16_launches_for_test() noexcept;

void launch_exl3_w4a8_dense_recon(void* stream,
                                  const void* x_bf16,
                                  const Exl3LinearView& w,
                                  void* y_out,
                                  void* dense_ws,
                                  void* recon_scratch,
                                  uint64_t recon_scratch_bytes,
                                  uint32_t M,
                                  bool out_is_f32,
                                  uint32_t wmma_min_m = 4u,
                                  bool force_simt = false);

// Exact byte offsets inside the `dense_ws` of `exl3_w4a8_dense_ws_bytes` (N independent): `done` (`uint32_t[256]`, offset 0), the `int8` row-major
// `a_i8[max_m][max_k]` (for `M == 1 && K <= 4096` the packed words of `launch_exl3_w4a8_preq`), the `float a_scale[max_m]`, and `done_bytes`
// (= 1024). Null output pointers are skipped; `max_m == 0` / `max_k < 128` clamp like `exl3_w4a8_dense_ws_bytes`.
void exl3_w4a8_dense_ws_a_offsets(uint32_t max_m,
                                  uint32_t max_k,
                                  uint64_t* done_off,
                                  uint64_t* a_i8_off,
                                  uint64_t* a_scale_off,
                                  uint64_t* done_bytes) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 18 [P18-W1]: decode routed-MoE launch elimination (no signature change to anything above; no call-site wiring needed).
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_MOE_FIN_P18` (default 1; `"0"` = the separate `k_exl3_w4a8_moe_finalize_i64` launch; env read ONCE -> `HipGraph`-
//   invariant): in the `int64` single-pass modes (`MAGNETO_EXL3_W4A8_MOE_I64` 1 / 2, or 3 with M <= 64 -- the decode / verify default) the
//   routed-MoE `finalize_i64` runs INSIDE the last-arriving `w2` workgroup instead of as its own launch, for
//     - `M < wmma_min_m` (plain decode M = 1): `k_exl3_w4a8_moe_simt_w2<.., kI64, kFin>` (dropped expert ids arrive without work),
//     - the dedup MoE (`2 <= M <= 16`) whenever it reaches the legacy SIMT `k_exl3_w4a8_moe_dedup_w2` with `DEDUP_OPT2 = 0` (the default
//       route: `DEDUP_W2_W11` / `W12` / `W15` off). The WMMA preq / `DEDUP_FUSED` / `DEDUP_WMMA_FUSED` / OPT2 sub-routes keep `finalize`.
//   Protocol: each workgroup of column block `nb` arrives on `done[nb]` of the MoE workspace header (release fence + LDS-only barrier +
//   one atomic; acquire fence on the last arriver only); the last one stores rows 0 .. M - 1 of that block exactly like `finalize_i64`
//   (`float(acc_i64) * (1 / 8192)` -> F32 / BF16 `y_out`, `acc_i64` re-zeroed), then arrives on `done[255]`; the last column block
//   re-zeroes `counts[0 .. max(E, 2) - 1]`. Counters are sanitized + self-resetting (the header stays all-zero between calls, the existing
//   `int64`-mode contract). Same expressions -> 0-bit-diff vs `0`; one launch less per routed MoE forward (1 per MoE layer per step).
//   Requires `1 <= N / 128 <= 255` (else the separate launch runs). `Exl3W4A8P15Kernel::kMoeFinP18` counts every forward that fused it.
// * Test hook: `-1` = env / default, `0` / `1` force.
void exl3_w4a8_moe_set_fin_p18_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 19 [P19-W1]: EXL3 W4A8 prefill / decode squeeze (no signature change to anything above; no call-site wiring needed).
// Every knob: default 1, `"0"` disables, env read ONCE (`HipGraph`-invariant); test hooks are `std::atomic<int>` overrides
// (`-1` = env / default, `0` / `1` force). Every route is 0-bit-diff vs its `0` path (exact `int32` dots, textually identical
// quantizer / FP32 epilogue expressions).
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_DENSE_PF_P19`:
//   (a) `launch_exl3_w4a8_dense_preq` with `codebook == 3`, `M >= MAGNETO_EXL3_W4A8_RECON_I8_MIN_M` (default 512), `M >= wmma_min_m`,
//       `!force_simt` and `MAGNETO_EXL3_W4A8_RECON_I8_W16` on runs the reconstruct-once path of `launch_exl3_w4a8_dense_recon` over the
//       ALREADY quantized activation (no quantizer). Its INT8 B-fragment scratch is the `dense_ws` Split-K `part` region, which the
//       prefill GEMM never uses for `M >= 64` (`exl3_w4a8_dense_ws_bytes(M, K, N)` reserves `4096 * min(N, 4096)` bytes there);
//       chunks of `((part bytes / K) / 128) * 128` columns. Shapes where that region holds less than `K * 128` bytes, or a
//       misaligned workspace, keep the trellis-decoding `dense_gemm`. This is the prefill GDN `out_proj` route of
//       `Qwen4Graph` (`launch_gated_rmsnorm_had_quant_w14` + `launch_exl3_w4a8_dense_preq`), which previously never reached the
//       reconstruct-once GEMM. Counts `kDensePreqReconP19` per call.
//   (b) every reconstruct-once GEMM launch (`launch_exl3_w4a8_dense_recon` and (a)) runs `k_exl3_w4a8_dense_i8_gemm_p19`: the
//       `dense_i8_gemm_w16` body with the global -> register streams of the B fragments AND the activations running TWO 64-wide
//       K chunks ahead instead of one (same LDS layout, same single barrier per chunk, same WMMA order / epilogue). Counts
//       `kDenseI8GemmP19` per launch.
// * `MAGNETO_EXL3_W4A8_DENSE_FUSE_Q_P19`: `launch_exl3_w4a8_dense` for `codebook == 3`, `max(2, wmma_min_m) <= M <= 16`, `!force_simt`,
//   `K <= 4096`, `N / 128 <= 248`, `MAGNETO_EXL3_W4A8_BM16_FUSED == 0`, `MAGNETO_EXL3_W4A8_HADQ_REG` on, `MAGNETO_EXL3_W4A8_BM16_PF >= 4` and
//   `MAGNETO_EXL3_W4A8_ATOMIC_SK == 2` runs ONE `k_exl3_w4a8_dense_bm16_fq_p19` launch instead of `had_quant_nosum_reg` + `dense_bm16`.
//   Ordered tickets (`done[248]`, drawn at entry): tickets `0 .. min(G, M) - 1` quantize rows `t, t + G, ..` with the
//   `had_quant_nosum_reg` body into `a_i8` / `a_scale` (ticket 0 also zeroes `done[]` like the quantizer's block 0, minus the
//   three live handshake words), release-fence and arrive on `done[249]`; every workgroup then spins (thread 0, relaxed agent-scope
//   loads, bounded hang guard with a poison bit) until all producers arrived, departs on `done[250]` (the last departer resets
//   `done[249]`), and runs the unchanged `dense_bm16` body (same Split-K factor, incl. `MAGNETO_EXL3_W4A8_BM16_W13`) reading the
//   activations through agent-scope loads; its atomic Split-K arrival is release-fence + relaxed atomics (no acquire fence:
//   `global_inv = 0`). Every handshake word is sanitized at entry and self-resetting, so `done[]` is all-zero after every call
//   (the `ATOMIC_SK = 2` persistent-workspace contract). The workspace prefix (`done`, `a_i8`, `a_scale`) ends bit-identical to the
//   unfused chain; `sum_a` is not written (as with `had_quant_nosum_reg`). Counts `kDenseFuseQP19` AND (its producers run the
//   `had_quant_nosum_reg` body in-kernel) `kHadqReg`, + `kBm16W13` when that knob is on.
//   Forward progress: consumers only wait for smaller tickets (already running); producers also wait for the other <= 15 producers,
//   which relies on <= 16 workgroups being co-resident (always true on a 64-CU part). Robustness: the handshake words are only
//   sanitized for values >= their limits; a foreign SMALL value in `done[248 .. 250]` is undetectable (the same contract as every
//   `ATOMIC_SK = 2` counter), so this route belongs on a persistent workspace (`Qwen4Graph`'s `exl3_w4a8_ws` covers every M <= 64
//   dense shape), whereas the replaced chain re-zeroed `done[]` on every call.
// * `MAGNETO_EXL3_W4A8_MOE_PF_P19`: grouped prefill MoE on the `moe_wmma_w2_bm128_8w<.., kPp>` route (`MAGNETO_EXL3_W4A8_MOE_8W` +
//   `MAGNETO_EXL3_W4A8_PREFILL_W8`) requests the NEXT `kg`'s 128 mid rows (+ `mid_sc` / `mid_sum`) into registers right after staging
//   the current ones, so their latency hides behind the current `kg`'s four K chunks instead of stalling every `kg`. Same LDS bytes,
//   barriers, WMMAs and epilogue. Counts `kMoeW2PfP19` per launch.
void exl3_w4a8_set_dense_pf_p19_override_for_test(int mode) noexcept;
void exl3_w4a8_set_dense_fuse_q_p19_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_moe_pf_p19_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 20 [P20-W2]: EXL3 W4A8 decode / prefill squeeze (no signature / workspace change to anything above; no call-site wiring).
// Every knob: default 1, `"0"` disables, env read ONCE (`HipGraph`-invariant); test hooks are `std::atomic<int>` overrides (`-1` = env /
// default, `0` = force off, `1` = force on; values above the documented maximum clamp to it). Every route is 0-bit-diff vs its `0` path
// (exact `int32` dots, textually identical quantizer / FP32 epilogue expressions) and keeps the pre-P20 kernels (and their launch
// counters) byte-for-byte when the knob is `0`.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_SHARED_2K_P20` (`exl3_w4a8_set_shared_2k_p20_override_for_test`): `launch_exl3_w4a8_shared_mlp[_acc]`, wherever the
//   W12b single launch would run the spin-waiting persistent `k_exl3_w4a8_shared_mlp_med_1p` (M = 5..16, `MAGNETO_EXL3_W4A8_SHARED_MLP_1PASS`
//   on, `SHARED_W13` off, the fused predicates above) with a `mul24` (`codebook == 3`) gate / up / down, runs THREE stream-ordered,
//   non-spinning launches instead:
//     1. `k_exl3_w4a8_had_quant_multi_reg<2>` (grid `M`): `H128(x * gsuh)` / `H128(x * usuh)` -> `int8` + row scale, ONCE per row (the
//        persistent kernel re-quantized `x` in every one of its `SKp * I / 128` producer workgroups);
//     2. `k_exl3_w4a8_shared_gu_p20` (grid `(I / 128) * SKp`, ~64 workgroups of 256 threads): copies its Split-K slice's pre-quantized
//        k-tiles into compacted LDS rows, streams gate then up through the iu8 WMMA strip loop, last arriver = the unchanged
//        `w4_mlp_producer_epilogue` (SwiGLU, BF16 `mid`, `H128(mid * dsuh)`, chunk amax); slice (0, 0) also writes `sg_f32`;
//     3. `k_exl3_w4a8_shared_down_w13` (grid `(N / 128) * SKd`, ~64 workgroups): the unchanged [P16-W13] down kernel (incl. `y_acc` /
//        BF16 `y_out_bf16`).
//   Workspace: the pre-quantized rows (`2 * 256B-align(M * K)` + 512 B scales) and the Split-K partials live in the unused
//   `[1024, hr)` region of `exl3_w4a8_shared_mlp_ws_bytes` (SKp / SKd are lowered to fit, < 2 -> the W12b kernel runs); counters
//   `done[0 .. 3]` / `done[4 .. 67]` (sanitized + self-resetting, `done[253 .. 255]` untouched) -> the same `ATOMIC_SK = 2` persistent-workspace
//   contract as the replaced kernel. Test-only override value `2` = every M = 1..16 (also M <= 4, which otherwise keeps
//   `shared_mlp_small`). Counts `kShared2kP20` (+ `kSharedMlpFused`, + `kSharedMlpMed` for M >= 5, + `kSharedMlpAcc` with `y_acc`;
//   NOT `kSharedMlp1Pass`).
// * `MAGNETO_EXL3_W4A8_MOE_W13_256T_P20` (`exl3_w4a8_moe_set_w13_256t_p20_override_for_test`): dedup routed MoE (2 <= M <= 16) on the W10
//   route (`DEDUP_W10 == 1`, PREQ = 0, `DEDUP_OPT` on, `DEDUP_OPT2` off, 4-pair tiles, K <= 2048) with `DEDUP_W12` off, the W15 route not
//   taken and a `mul24` gate / up: `k_exl3_w4a8_moe_dedup_w13_p20` replaces `dedup_w13_w10`: ONE 256-thread workgroup per (tile, 128-column
//   block), grid `(I / 128 [+ stall bump], P [+ 1])` with the `u >= counts[0]` early exit (HipGraph-safe). Gate + up rows quantized once per
//   workgroup with one amax barrier (`x_bf16` chunk loaded once for both), waves 0..3 = gate, 4..7 = up, each wave streams TWO n-tiles
//   interleaved (two independent 4-deep trellis streams sharing every activation load). 20,800 B LDS, `__launch_bounds__(256, 2)`.
//   Counts `kMoeW13_256tP20` AND (as before) `kDedupW10`.
// * `MAGNETO_EXL3_W4A8_MOE_PF_MULTI_M_P20` (`exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test`): grouped prefill MoE on the BM = 128 8-wave
//   route with every tuned variant on (`MOE_8W`, BK = 32, `W13_W9`, `PREFILL_W8`; not `MOE_BM64_W14`) buckets at BM = 256 and runs
//   `k_exl3_w4a8_moe_wmma_w13_bm256_p20` + `k_exl3_w4a8_moe_wmma_w2_bm256_p20` (512 threads = 16 waves, 4 M-waves x 4 N-waves, every wave the
//   exact 64 x 32 accumulator footprint of the 8-wave kernels): each decoded trellis tile is shared by up to 256 rows (2 BM = 128 M-tiles)
//   instead of 128. An expert's leftover / tail rows (<= 128) run with the second M-half idle. All `w2` modes (`int32` atomic + replay,
//   `int64`, non-atomic `ypair`) and the `MOE_PF_P19` mid prefetch are supported. Counts `kMoePfMultiMP20` +1 per launched P20 kernel
//   (w13, w2, and the `int32` replay pass), plus the unchanged route counters (`kMoeBk32`, `kMoeW13Bm128_8w`, `kW13W9`, `kMoeW2Bm128_8w`,
//   `kPrefillW8`, `kMoeW2PfP19`).
// * `MAGNETO_EXL3_W4A8_DENSE_PF_LDS_B_P20` (`exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test`): every reconstruct-once GEMM launch that would
//   run `k_exl3_w4a8_dense_i8_gemm_p19` (`MAGNETO_EXL3_W4A8_DENSE_PF_P19` on) runs `k_exl3_w4a8_dense_i8_gemm_p20`: the workgroup's 8 KiB
//   `int8` B chunk (4 k-tiles x 8 n-tiles) is loaded ONCE cooperatively (2 x 16 B per thread, fully coalesced) into LDS and shared by both
//   M-waves (the P19 kernel streamed it per wave: 2x redundant L2 reads). LDS = `x[2][128][64]` (unpadded, 8-byte-unit XOR swizzle) +
//   `b[2][8 KiB]` = exactly 32 KiB (`static_assert`), ONE `lds_barrier()` per 64-wide K chunk, 2-chunk-deep global -> register prefetch.
//   Grid padded off the `2048 * k +- 64` wave band. Counts `kDensePfLdsBP20` AND `kDenseI8GemmP19` per launch.
void exl3_w4a8_set_shared_2k_p20_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_w13_256t_p20_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(int mode) noexcept;
void exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(int mode) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 21 [P21-W2]: EXL3 W4A8 decode launch fusion + prefill occupancy / traffic (no signature / workspace change to anything
// above; no call-site wiring needed). Every knob: default 1, `"0"` disables (unset / empty / non-numeric = default), env read ONCE
// (`static const`, `HipGraph`-invariant); test hooks are `std::atomic<int>` overrides (`-1` = env / default, `0` = force off,
// `> 0` = force on). Every route is 0-bit-diff vs its `0` path (exact `int32` dots, textually identical quantizer / FP32 epilogue
// expressions) and leaves the pre-P21 kernels (and their launch counters) byte-for-byte when the knob is `0`.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_MULTI_MIXED_P21` (`exl3_w4a8_set_multi_mixed_p21_override_for_test`):
//   (a) `launch_exl3_w4a8_dense_multi`, 2 <= M <= 16, `codebook == 3` on every target, `k_bits` in {4, 5, 6, 8} NOT uniform (e.g. the
//       Qwen4 GQA Q 4b / K 6b / V 6b / idx_qk 4b that used to fall back to `count` x (`had_quant_nosum_reg` + `dense_bm16`)): ONE
//       `k_exl3_w4a8_dense_bm16_multi_fused_mixed` launch. Each workgroup resolves its target `t` from its concatenated column block
//       (block-uniform), quantizes `H128(x * suh_t)` on the fly with its OWN target's `suh` (distinct or shared `suh` both fine), and
//       runs the unchanged `dense_bm16_fused` body instantiated for `KB = k_bits_t` (block-uniform `switch`: no per-element branch).
//       Same predicates as the uniform `dense_bm16_multi_fused` route (`MAGNETO_EXL3_W4A8_MULTI` / `ATOMIC_SK` != 0, `MULTI_FUSED` >= 1
//       (`1`: M <= 4), `BM16_PF >= 2`, column blocks <= 256, dynamic LDS rows fit, SK > 1 only under `ATOMIC_SK = 2`); otherwise the
//       sequential per-target fallback runs exactly as before. Uniform `k_bits` keep the pre-P21 routes. Counts `kMultiMixedP21` AND
//       `kMultiFused` (+ `exl3_w4a8_multi_launch_count_for_test`, + `kBm16W13` when that knob is on).
//   (b) `count > 4`: the targets are processed in groups of <= 4 (each group = one multi launch when eligible, else sequential).
//   (c) single-target `launch_exl3_w4a8_dense` (e.g. `o_proj`, `k_bits` 6, N = 2048 / 4096): `codebook == 3`, `max(2, wmma_min_m) <= M <= 16`,
//       `!force_simt`, `MAGNETO_EXL3_W4A8_BM16_FUSED == 0`, `MAGNETO_EXL3_W4A8_DENSE_FUSE_Q_P19` not taken (it is "pruned default 0" in code,
//       which is why `o_proj` ran `had_quant_nosum_reg` + `dense_bm16`), `BM16_PF >= 2`, K <= 8192, LDS rows fit, SK > 1 only under
//       `ATOMIC_SK = 2`: ONE `dense_bm16_multi_fused` (count 1) launch instead of the 2-launch chain. No spin / ticket handshake; Split-K
//       counters `done[0 .. N / 128)` are sanitized + self-resetting (the `ATOMIC_SK = 2` persistent-workspace contract). The workspace
//       `a_i8` / `a_scale` prefix is NOT written (like `BM16_FUSED`). Counts `kDenseFusedP21` (and NOT `kHadqReg`).
// * `MAGNETO_EXL3_W4A8_DENSE_OCC_P21` (`exl3_w4a8_set_dense_occ_p21_override_for_test`): every reconstruct-once GEMM launch that would run
//   `k_exl3_w4a8_dense_i8_gemm_p19` (`MAGNETO_EXL3_W4A8_DENSE_PF_P19` on, `MAGNETO_EXL3_W4A8_DENSE_PF_LDS_B_P20` off -- an explicit P20 pin
//   keeps P20) runs `k_exl3_w4a8_dense_i8_gemm_p21`: BM = 64 x BN = 128 x BK = 64, 8 waves (2 M-waves x 4 N-waves, 32 x 32 outputs =
//   `acc[2][2]` = 32 accumulator VGPRs per wave), activations AND the workgroup's 8 KiB B chunk staged in LDS (B shared by both M-waves:
//   the same per-row-block L2 traffic as P19), 1-deep global -> register prefetch, ONE `lds_barrier()` per 64-wide K chunk, the P19 epilogue
//   verbatim. Static LDS 24 KiB (`static_assert <= 28 KiB`), `__launch_bounds__(256, 4)` (= `amdgpu-waves-per-eu` 4 = 2 workgroups / WGP).
//   Grid `(cur_nb [+ stall padding], ceil(M / 64))`, L2 swizzle with BM = 64. Counts `kDenseOccP21` AND `kDenseI8GemmP19` per launch.
// * `MAGNETO_EXL3_W4A8_ROTQ_TOK_P21` (`exl3_w4a8_moe_set_rotq_tok_p21_override_for_test`): grouped-MoE `K == 2048` `rot_quant` with a `mul24`
//   gate / up (zero-`sum_a`, the Qwen4 route) where `moe_rot_quant_2048_opt` would run (`ROTQ_OPT` on, `ROTQ_W10` / `ROTQ_W12` off): the
//   bucketing scatter additionally writes the inverse map `inv[pair] = slot` (`0xFFFFFFFF` = dropped) into the `xg_sum` slice (P words; never
//   read by the zero-`sum_a` `w13` kernels -> zero extra VRAM, zero extra launches), and `k_exl3_w4a8_moe_rot_quant_2048_tok_p21` walks the
//   pairs TOKEN-major (contiguous `(token, k)` slices of <= 1024 blocks): `x_bf16[t]` is loaded ONCE per token and reused for its `top_k`
//   pairs (`gsuh[e]` / `usuh[e]` are per expert and applied BEFORE the WHT-128, so the two Hadamards per pair are recomputed), writing
//   `xg` / `xu` / `xg_sc` / `xu_sc` at `slot = inv[pair]` with the `_opt<false>` expression sequence. 0-bit-diff on `xg` / `xu` / scales
//   (hence on `y`). Counts `kRotQTokP21` AND `kRotQOpt` (not `kRotQCache`).
// Getters return the effective state (override, else env / default); `exl3_w4a8_reset_p21_launch_counts_for_test` zeroes the four P21
// counters above.
void exl3_w4a8_set_multi_mixed_p21_override_for_test(int mode) noexcept;
void exl3_w4a8_set_dense_occ_p21_override_for_test(int mode) noexcept;
void exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(int mode) noexcept;
bool exl3_w4a8_multi_mixed_p21_active() noexcept;
bool exl3_w4a8_dense_occ_p21_active() noexcept;
bool exl3_w4a8_moe_rotq_tok_p21_active() noexcept;
void exl3_w4a8_reset_p21_launch_counts_for_test() noexcept;

// [P16-W10] `launch_exl3_w4a8_moe_forward` + the shared-expert accumulate in ONE combine launch.
//   When `MOE_COMBINE_FUSED >= 1`, `shared_in != nullptr`, `sg_f32 != nullptr`, `y_out != nullptr` AND the non-atomic prefill path
//   applies (`MOE_NOATOMIC`, `M > 64`, ... exactly the `launch_exl3_w4a8_moe_forward` predicate): runs the routed MoE, then
//   `y_out[m, c] = (ascending-k routed fold) + sg_f32[m] * shared[m, c]` (F32 when `out_is_f32`, else `f2bf_rne`), counts
//   `kMoeNoAtomic` AND `kMoeCombineFused`, returns true (`routed_fallback_f32` is not touched unless it aliases `y_out`).
//   `shared_in` is F32 `[M, N]` (`shared_is_bf16 == false`) or BF16 `[M, N]`. 0-bit-diff vs
//   `launch_exl3_w4a8_moe_forward(.., routed_fallback_f32, .., out_is_f32 = true)` + `k_shared_scale_add(routed, shared, sg, y_out)`.
//   Otherwise: if `routed_fallback_f32 == nullptr` returns false launching nothing; else runs the plain routed MoE writing the F32
//   routed output into `routed_fallback_f32` (exactly `launch_exl3_w4a8_moe_forward(.., routed_fallback_f32, .., true)`) and
//   returns false (`y_out` untouched) -> the caller runs `launch_moe_shared_scale_add`. Pre-condition of the fused path:
//   `y_out` must not alias `shared_in` (it may alias `routed_fallback_f32`).
bool launch_exl3_w4a8_moe_forward_fused(void* stream,
                                        const void* x_bf16,
                                        const void* expert_ids_i32,
                                        const void* expert_wts_f32,
                                        const Exl3MoeGroupView& gate_w,
                                        const Exl3MoeGroupView& up_w,
                                        const Exl3MoeGroupView& down_w,
                                        const void* shared_in,
                                        const void* sg_f32,
                                        bool shared_is_bf16,
                                        void* y_out,
                                        bool out_is_f32,
                                        void* routed_fallback_f32,
                                        void* ws,
                                        uint32_t M,
                                        uint32_t topk,
                                        uint32_t wmma_min_m = 4u);

// ---------------------------------------------------------------------------------------------------------------
// Phase 22 [P22-W1]: reconstruct-once hot-expert prefill MoE + decode shared-expert / router-dedup hand-off.
// NEW entry points only: `launch_exl3_w4a8_moe_forward` / `_forward_fused` (and every pre-P22 kernel / counter) are unchanged, so
// both default-on P22 knobs only act through the functions below. Knob convention (as P19 / P20 / P21): env read ONCE (`static const`,
// `HipGraph`-invariant), default 1, `"0"` disables (unset / empty / non-numeric = default); test hooks are `std::atomic<int>`
// overrides (`-1` = env / default, `0` = force off, `> 0` = force on); getters return the effective state.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_MOE_RECON_P22` (`exl3_w4a8_moe_set_recon_p22_override_for_test`): grouped prefill MoE (the route
//   `launch_exl3_w4a8_moe_forward` takes for `M > 16`, `M >= wmma_min_m`: bucketing -> `rot_quant` -> w13 -> w2 -> combine / finalize)
//   with `M >= MAGNETO_EXL3_W4A8_MOE_RECON_MIN_M_P22` (default 512 tokens; `M` = tokens, `P = M * topk` = token-expert pairs), a `mul24`
//   (`codebook == 3`) gate, up AND down, `E <= 256`, `P >= MAGNETO_EXL3_W4A8_MOE_RECON_MIN_TOKENS_P22` (default 256), and an
//   order-independent `w2` accumulation mode (the default non-atomic `ypair` + combine prefill route, or the `int64` modes; the `int32`
//   atomic + overflow-replay mode keeps the baseline). Hot experts (`counts[e] >= MIN_TOKENS`) are decided ON THE DEVICE by one 256-thread
//   `moe_recon_plan_p22` launch that REWRITES (never accumulates) a small table in the head of `recon_scratch`:
//       n_hot | hot_e[n_hot] (ascending expert id) | hot_tpref[n_hot + 1] (BM = 128 tile prefix) | toff_cold[E + 1]
//   `toff_cold` is the baseline tile prefix with every hot expert given ZERO tiles; the UNCHANGED baseline w13 / w2 kernels (whatever
//   BM = 64 / 128 / 256 variant the knobs select) then run on a by-value copy of the workspace view whose `toff` points at it, so they
//   compute exactly the cold experts' tiles. Hot experts run in batches of `S = (recon_bytes - 4096) / slot_bytes` experts
//   (w13: `slot_bytes = 2 K I`, gate then up; w2: `I N`): `moe_recon_w_p22` decodes each expert's trellis ONCE into pre-swizzled
//   `int8` WMMA B fragments (`launch_exl3_w4a8_dense_recon`'s layout), then `moe_w13_recon_p22` / `moe_w2_recon_p22` run BM = 128 x
//   BN = 128 trellis-free `v_wmma_i32_16x16x16_iu8` GEMMs over every M-tile of the batch. The host launches a FIXED number of batches
//   (`ceil(min(E, P / MIN_TOKENS) / S)`, empty batches exit in their first instruction): no D2H sync, no host-side inspection, no memset,
//   no atomic counters -> capture-legal and replay-invariant (the table is fully rewritten by every call).
//   0-bit-diff vs `0`: every dot is an exact `int32` sum of the same `int8 x int8` products (order-free), `w2` keeps the per-`kg`
//   `int32` dot + ascending-`kg` FP32 `acc_f += w4_dequant(..)` fold, and every FP32 epilogue expression (SwiGLU + `H128(mid * dsuh)`
//   quantizer, `H128_N * svd` + `ypair` / `int64` store) is textually the baseline's. `w13` (all experts) completes before any `w2`
//   (the `ypair` scratch aliases `xg` / `xu`), as in the baseline.
//   Falls back to EXACTLY the baseline launches when: knob off, `recon_scratch == nullptr`, not 256 B aligned, or smaller than
//   `exl3_w4a8_moe_recon_p22_scratch_bytes(K, I, N, 1)`, any predicate above fails, or the route is not the grouped one (decode).
//   `recon_scratch` must not alias `ws`, `x_bf16`, `y_out`, the id / weight arrays or the combine operands (e.g. `Qwen4Graph`'s
//   persistent `exl3_c_f16` scratch next to the union `exl3_moe_ws`). Counts `kMoeReconP22` (once per forward) + `kMoeReconW13P22` /
//   `kMoeReconW2P22` (per hot batch launch).
// * `MAGNETO_EXL3_W4A8_SHARED_FUSE_P22` (`exl3_w4a8_set_shared_fuse_p22_override_for_test`): `launch_exl3_w4a8_moe_p22` with `shared !=
//   nullptr` CO-DISPATCHES the shared-expert MLP with the routed `w13` in ONE launch, removing the standalone shared launch (one per MoE
//   layer per decode step) and running the shared MLP in the `w13` tail:
//     - the persistent 512-thread shared kernel the standalone `launch_exl3_w4a8_shared_mlp_acc` would run (`shared_mlp_small` M <= 4 /
//       `shared_mlp_med_1p` M = 5..16; ordered-ticket roles, so its G workgroups are position independent) is appended to the routed
//       512-thread `w13` grid (`dedup_w13_preq`, the 2 <= M <= 16 decode default; `simt_w13_sk`, M = 1 with K == 2048), whose original
//       2-D / 3-D grid is linearized onto the first blocks (bodies unchanged, shared from the original kernels);
//     - the shared body stores its plain F32 output into the routed workspace's `acc_i32` slice (unused by the `int64` decode modes:
//       zero new VRAM) and `sg` into `shared->sg_f32`;
//     - the routed `w2` with the P18 in-kernel finalize (`dedup_w2` / `simt_w2`) then writes `y_out = r` and `shared->y_out_bf16 =
//       bf16(r + sg * s)` (TP = 1) or `y_out = r + sg * s` (TP = 2) -- textually the shared kernel's `y_acc` epilogue on the same F32
//       operands -> 0-bit-diff vs the pre-P22 `launch_exl3_w4a8_moe_forward` + `launch_exl3_w4a8_shared_mlp_acc` pair, `rows_exact`
//       exactly as that pair. No new counters (the shared ones self-reset in `shared->ws` as before), no memset, no spin added.
//   Applies when: knob on, `out_is_f32`, the shared args satisfy the `launch_exl3_w4a8_shared_mlp_acc` fused contract (M <= 16, K <= 2048,
//   I <= 512, N <= 8192, `ATOMIC_SK = 2`, `SHARED_MLP_FUSED` / `SHARED_ACC` on, `SHARED_W13` / `SHARED_2K_P20` / non-1-pass `med` not
//   selected), `mul24` + `k_bits` 4 for the routed gate / up and the shared gate / up / down (the instantiated co-dispatch kernels: the
//   Qwen4 EXL3-INT8 configuration), and the routed route is `dedup_w13_preq` -> legacy `dedup_w2` + P18 finalize, or `simt_w13_sk` ->
//   `simt_w2` + P18 finalize (`int64` modes). Contract: `*out_shared_done` is false at entry and true ONLY when the co-dispatch ran;
//   otherwise NOTHING shared was launched and the caller runs its standalone shared MLP (no double accumulation). Shared counters live
//   in `shared->ws` (`done[0 .. I / 128)`, `done[253 .. 255]`), never in the routed workspace `ws`. Counts `kSharedFuseP22`.
//   The routed `x` quantization is NOT shared with the shared expert: the routed rows are `H128(x * suh_e)` with each routed expert's
//   own `suh`, the shared rows use the shared `suh` (different bytes), so the shared body keeps its own quantizer.
//   LDS: the co-dispatch kernels have NO static LDS; routed and shared workgroups alias ONE dynamic region sized max(routed body,
//   shared body) -- `dedup_w13_preq` 4 / 8 KiB, `simt_w13_sk` ~4.1 KiB, `shared_mlp_small` ~16.4 KiB, `shared_mlp_med_1p` 2320 B + its
//   rows (M = 16, I = 512: ~27 KiB total) -- host-guarded <= 64 KiB. Routed workgroups still carry that max (vs 4 / 8 KiB in their
//   own launch), which can lower the routed `w13` occupancy: A/B with `MAGNETO_EXL3_W4A8_SHARED_FUSE_P22=0`.
// * `dedup_precomputed = true` (any knob state): the dedup decode route (2 <= M <= dedup max M, P <= dedup max P, K <= 2048) does NOT run
//   its bucketing: `dedup_small` is skipped, and the fused `dedup_prep_w14` (block 0 = bucketing) is replaced by the byte-identical
//   `dedup_preq` launch, which reads `counts[1]` / `sorted`. Valid ONLY if `counts[0..1]`, `off`, `toff` and `sorted` of `ws` were written
//   for THIS call's `ids` with tile size `exl3_w4a8_moe_dedup_tile_p22(M, topk, gate_w, up_w, down_w)` (the exact `dedup_small` rule; e.g.
//   by `launch_exl3_w4a8_moe_dedup_tables_p22` or the P22 router fusion). If that helper returns 0 for the call (not the dedup route) the
//   flag is ignored except that `counts[0 .. max(E, 2) - 1]` are re-zeroed first (one capture-safe memset) so a stale table cannot corrupt
//   the grouped bucketing. Counts `kDedupPrecompP22`. P22 uses NO `done[]` word of the routed MoE workspace (the existing users:
//   `done[0 .. N / 128 - 1]` + `done[255]` = `MOE_FIN_P18`, `simt_w13_sk`'s fused epilogue for M < wmma_min_m).
struct W4SharedFusedArgs {
    const void*    x_bf16        = nullptr; // [M, K] BF16 shared-expert input; nullptr = the routed MoE's `x_bf16`
    Exl3LinearView gate_w{};                // [K -> I]
    Exl3LinearView up_w{};                  // [K -> I]
    Exl3LinearView down_w{};                // [I -> N], N == routed `down_w.N`
    const void*    gate_inp_bf16 = nullptr; // [K] BF16 shared-expert sigmoid gate vector
    void*          sg_f32        = nullptr; // [M] F32 sigmoid gate (written)
    void*          y_out_bf16    = nullptr; // [M, N] BF16 `bf16(routed + sg * shared)` (TP = 1); nullptr = `y_out += sg * shared` (F32, TP = 2)
    void*          ws            = nullptr; // persistent shared-MLP workspace (`Qwen4Graph::exl3_w4a8_ws`), ATOMIC_SK = 2 contract
    uint64_t       ws_bytes      = 0u;      // 0 = caller-checked; else must be >= `exl3_w4a8_shared_mlp_ws_bytes(M, K, I, N)`
};

// Bytes of `recon_scratch` for `experts_per_batch` hot experts per batch (4096 B plan table + `experts_per_batch * max(2 K I, I N)`);
// `experts_per_batch = 1` is the minimum the recon route accepts. Qwen4 1x (K = N = 2048, I = 512): 4096 + 2 MiB per expert.
uint64_t exl3_w4a8_moe_recon_p22_scratch_bytes(uint32_t K, uint32_t I, uint32_t N, uint32_t experts_per_batch) noexcept;

// Unified P22 routed MoE: `launch_exl3_w4a8_moe_forward(stream, .., y_out, ws, M, topk, out_is_f32, wmma_min_m)` (identical routes,
// workspaces and outputs) plus the three optional P22 hooks above. `out_shared_done` may be nullptr. Backward compatible: with every
// trailing argument at its default this IS `launch_exl3_w4a8_moe_forward`.
void launch_exl3_w4a8_moe_p22(void* stream,
                              const void* x_bf16,
                              const void* expert_ids_i32,
                              const void* expert_wts_f32,
                              const Exl3MoeGroupView& gate_w,
                              const Exl3MoeGroupView& up_w,
                              const Exl3MoeGroupView& down_w,
                              void* y_out,
                              void* ws,
                              uint32_t M,
                              uint32_t topk,
                              bool out_is_f32,
                              uint32_t wmma_min_m = 4u,
                              void* recon_scratch = nullptr,
                              uint64_t recon_bytes = 0u,
                              bool dedup_precomputed = false,
                              const W4SharedFusedArgs* shared = nullptr,
                              bool* out_shared_done = nullptr);

// Prefill: `launch_exl3_w4a8_moe_p22` with only the reconstruct-once hook (what `Qwen4Graph` wires for `T > 64`).
void launch_exl3_w4a8_moe_recon_p22(void* stream,
                                    const void* x_bf16,
                                    const void* expert_ids_i32,
                                    const void* expert_wts_f32,
                                    const Exl3MoeGroupView& gate_w,
                                    const Exl3MoeGroupView& up_w,
                                    const Exl3MoeGroupView& down_w,
                                    void* y_out,
                                    void* ws,
                                    void* recon_scratch,
                                    uint64_t recon_bytes,
                                    uint32_t M,
                                    uint32_t topk,
                                    bool out_is_f32,
                                    uint32_t wmma_min_m = 4u);

// Prefill + the [P16-W10] fused combine: exactly `launch_exl3_w4a8_moe_forward_fused` (same arguments, same return contract) with the
// reconstruct-once hook, so switching the prefill call site to recon keeps the `routed + sg * shared` combine fusion.
bool launch_exl3_w4a8_moe_fused_p22(void* stream,
                                    const void* x_bf16,
                                    const void* expert_ids_i32,
                                    const void* expert_wts_f32,
                                    const Exl3MoeGroupView& gate_w,
                                    const Exl3MoeGroupView& up_w,
                                    const Exl3MoeGroupView& down_w,
                                    const void* shared_in,
                                    const void* sg_f32,
                                    bool shared_is_bf16,
                                    void* y_out,
                                    bool out_is_f32,
                                    void* routed_fallback_f32,
                                    void* ws,
                                    uint32_t M,
                                    uint32_t topk,
                                    uint32_t wmma_min_m = 4u,
                                    void* recon_scratch = nullptr,
                                    uint64_t recon_bytes = 0u);

// Router-dedup hand-off (`MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22`): the tile size (4, 8 or 16 pairs) the dedup decode route of
// `launch_exl3_w4a8_moe_p22` / `_forward` will use for this call under the CURRENT knobs, or 0 when the call does not take the dedup
// route (M outside 2..dedup max M, P > dedup max P, K > 2048, invalid shapes). A precomputed table must use exactly this tile.
uint32_t exl3_w4a8_moe_dedup_tile_p22(uint32_t M, uint32_t topk, const Exl3MoeGroupView& gate_w, const Exl3MoeGroupView& up_w,
                                      const Exl3MoeGroupView& down_w) noexcept;

// Byte offsets (from `ws`) of the dedup tables the call `(M, topk, E, K, I, N)` binds: `done[256]` (always 0), `counts[max(E, 2)]`
// (always 1024; `counts[0] = U` tiles, `counts[1] = n_valid`), `off` / `toff` (tile table: `off[u] = eid`, `toff[u] = start | cnt << 16`),
// `sorted[P]` (grouped position -> pair). Null pointers are skipped. Unchanged by P22 (the `exl3_w4a8_moe_ws_bytes` layout).
void exl3_w4a8_moe_ws_dedup_offsets(uint32_t M,
                                    uint32_t topk,
                                    uint32_t E,
                                    uint32_t K,
                                    uint32_t I,
                                    uint32_t N,
                                    uint64_t* done_off,
                                    uint64_t* counts_off,
                                    uint64_t* off_off,
                                    uint64_t* toff_off,
                                    uint64_t* sorted_off) noexcept;

// Writes the dedup tables for `ids` into `ws` with ONE `dedup_small` launch (tile = `exl3_w4a8_moe_dedup_tile_p22(..)`), i.e. exactly
// what a later `launch_exl3_w4a8_moe_p22(.., dedup_precomputed = true, ..)` with the same `(ids, M, topk, views, ws)` expects. Returns
// the tile used, or 0 (nothing launched) when the call would not take the dedup route. Capture-safe (fixed 1-block grid).
uint32_t launch_exl3_w4a8_moe_dedup_tables_p22(void* stream,
                                               const void* expert_ids_i32,
                                               void* ws,
                                               uint32_t M,
                                               uint32_t topk,
                                               const Exl3MoeGroupView& gate_w,
                                               const Exl3MoeGroupView& up_w,
                                               const Exl3MoeGroupView& down_w);

// Test hooks / getters. Recon min M: `> 0` forces that token count (clamped to [64, 65536]), `<= 0` = env / default 512. Recon min
// tokens per hot expert: `> 0` forces that pair count (clamped to [1, 65536]), `<= 0` = env / default 256.
void     exl3_w4a8_moe_set_recon_p22_override_for_test(int mode) noexcept;
void     exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(int min_m) noexcept;
void     exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(int min_tokens) noexcept;
void     exl3_w4a8_set_shared_fuse_p22_override_for_test(int mode) noexcept;
bool     exl3_w4a8_moe_recon_p22_active() noexcept;
uint32_t exl3_w4a8_moe_recon_min_m_p22() noexcept;
uint32_t exl3_w4a8_moe_recon_min_tokens_p22() noexcept;
bool     exl3_w4a8_shared_fuse_p22_active() noexcept;
// Zeroes the five P22 counters (`kMoeReconP22` .. `kDedupPrecompP22`).
void     exl3_w4a8_reset_p22_launch_counts_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 23 [P23-W1]: decode shared-expert co-dispatch on the `PREQ = 0` dedup route (no signature / workspace change; no call-site wiring:
// `Qwen4Graph::exl3_moe_compute` already passes `W4SharedFusedArgs` to `launch_exl3_w4a8_moe_p22`).
// ---------------------------------------------------------------------------------------------------------------
// * Root cause: `SHARED_FUSE_P22` only co-dispatched into `dedup_w13_preq` (`preq == true`). With `MAGNETO_EXL3_W4A8_PREQ` unset and
//   `MAGNETO_EXL3_W4A8_MOE_PREPQ_W16` at its pruned code default 0 (the header text of [P16-W16] above predates that prune), every
//   production M = 2..16 dedup forward runs `dedup_small` -> `dedup_w13_w10` -> `dedup_w2` (+ P18 finalize), so the co-dispatch never fired
//   there (only M = 1 `simt_w13_sk` did) and `shared_mlp_med_1p` / `shared_mlp_small` kept their standalone launch per MoE layer per step.
// * `MAGNETO_EXL3_W4A8_SHARED_FUSE_DEDUP_P23` (`exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test`; default 1, `"0"` disables, env read
//   ONCE -> `HipGraph`-invariant; hook `-1` = env / default, `0` / `> 0` force): `launch_exl3_w4a8_moe_p22` with `shared != nullptr` and
//   `SHARED_FUSE_P22` on (it prepares the shared operands; P23 never acts with P22 off) co-dispatches the shared MLP into the routed
//   `dedup_w13_w10<4, 4, mul24, kNbCols>` launch wherever `launch_exl3_w4a8_moe_forward` would run that kernel (PREQ = 0, 4-pair tiles,
//   `DEDUP_W10` on, `DEDUP_OPT` on, `DEDUP_OPT2` / `DEDUP_W12` off, neither the `DEDUP_W13_W15` nor the `MOE_W13_256T_P20` twin taken;
//   `kNbCols` = `DEDUP_W10`'s own 1 | 2 column-block rule) and the `w2` is the legacy `dedup_w2` with the P18 finalize (`DEDUP_W2_W11` /
//   `W12` / `W15` off, `int64` mode). Kernel `k_exl3_w4a8_p23_dedup_w13_w10_shared<kNbCols, kind>`: blocks `[0, n_routed)` = the unchanged
//   W10 body on the linearized routed grid, the rest = the unchanged persistent shared body (`shared_mlp_small` M <= 4 / `shared_mlp_med_1p`
//   M = 5..16, `mul24`, every shared `k_bits` 4: the P22 operand contract). Shared output -> routed `acc_i32` slice, folded by the P18
//   finalize as `y = r`, `y_bf16 = bf16(r + sg * s)` (TP = 1) / `y = r + sg * s` (TP = 2) -> 0-bit-diff vs `launch_exl3_w4a8_moe_forward` +
//   `launch_exl3_w4a8_shared_mlp_acc`, `rows_exact` exactly as that pair. Sets `*out_shared_done = true`; counts `kSharedFuseDedupP23` AND
//   (as every co-dispatch) `kSharedFuseP22`. The `MOE_W13_256T_P20` route (256-thread workgroups) is NOT co-dispatched (block-size mismatch
//   with the 512-thread persistent shared body; pruned default 0 anyway).
//   LDS: zero static, ONE dynamic region max(`dedup_w13_w10` 16,768 B, shared struct [+ `med_1p` rows], <= 27,664 B at M = 16, I = 512).
//   `__launch_bounds__(512)` (P22 convention): if the shared body needs > 96 VGPRs the routed blocks run 1 instead of 2 workgroups / CU vs
//   the standalone `__launch_bounds__(512, 2)` W10 kernel -> compare VGPRs / A/B with the knob at `0`.
// * Pre-P23 prefill selection: `dense_i8_gemm_p19` / `moe_wmma_w{13,2}_bm128_8w` / `rot_quant_2048_opt` / `combine_bf16` are what the CODE
//   DEFAULTS select: `MAGNETO_EXL3_W4A8_DENSE_PF_LDS_B_P20`, `MAGNETO_EXL3_W4A8_DENSE_OCC_P21`, `MAGNETO_EXL3_W4A8_MOE_PF_MULTI_M_P20`,
//   `MAGNETO_EXL3_W4A8_MOE_BM64_W14`, `MAGNETO_EXL3_W4A8_MOE_RECON_P22`, `MAGNETO_EXL3_W4A8_ROTQ_TOK_P21`, `MAGNETO_EXL3_W4A8_COMBINE_W12` and
//   `MAGNETO_EXL3_W4A8_MOE_W13_256T_P20` are all A/B-pruned to 0 in code (the "default 1" text of their sections above predates the prunes).
//
// * `MAGNETO_EXL3_W4A8_PF_DENSE_P23` (`exl3_w4a8_set_pf_dense_p23_override_for_test`; default 1, `"0"` = P19 exactly): every reconstruct-once
//   GEMM launch that would run `k_exl3_w4a8_dense_i8_gemm_p19` (`DENSE_PF_P19` on; explicit `DENSE_PF_LDS_B_P20` / `DENSE_OCC_P21` opt-ins keep
//   precedence) with `M >= 1024` AND a BM = 256 grid of >= 64 workgroups (`(chunk N / 128) * ceil(M / 256) >= 64`, else P19) runs
//   `k_exl3_w4a8_dense_i8_gemm_p23`: BM = 256 x BN = 128 x BK = 64, 512 threads = 4 M-waves x 4 N-waves, every wave EXACTLY P19's 64 x 32
//   footprint / B stream / 2-chunk prefetch / WMMA order; activations staged unpadded with P20's 8-byte XOR swizzle (32 KiB LDS incl. the
//   aliased P19 epilogue strips), ONE `lds_barrier()` per chunk, `__launch_bounds__(512, 1)`. Hypothesis (code-derived, UNMEASURED): P19 is
//   L2-traffic / latency bound (~16 KiB of unique L2 bytes per 1 M MACs); P23 cuts the unique L2 bytes per MAC by 25 % (each B fragment
//   feeds 4 M-waves instead of 2) with half as many, twice as large workgroups. P20 (B via LDS: the duplicate B read was already an L0 hit)
//   and P21 (BM = 64: more B bytes per MAC) did not reduce unique L2 bytes per MAC, which would explain their A/B losses (STATE.md records
//   no reason). 0-bit-diff (exact int32, textually identical epilogue). Counts `kPfDenseP23` AND `kDenseI8GemmP19` per launch (one per chunk).
// * `MAGNETO_EXL3_W4A8_PF_MOE_P23` (`exl3_w4a8_set_pf_moe_p23_override_for_test`; default 1, `"0"` = the pre-P23 launches exactly): grouped prefill
//   MoE (`launch_exl3_w4a8_moe_forward[_fused]`, `_p22`, `_recon_p22`, `_fused_p22`; the M > 16 route):
//     - `rot_quant` (K == 2048, `mul24` gate / up, where `_opt<false>` would run: `ROTQ_OPT` on, `ROTQ_W10` / `ROTQ_W12` / `ROTQ_TOK_P21` off):
//       `k_exl3_w4a8_moe_rot_quant_2048_p23` -- ONE WAVE per pair (no LDS, no barrier; 8 independent pairs per block, grid min(ceil(P / 8),
//       2048) blocks, contiguous expert-sorted slices per wave beyond that) instead of one pair per block per barrier. Counts `kRotQP23` (+ the unchanged `kRotQOpt` / `kRotQCache` coverage).
//     - w13 / w2 (the default BM = 128 8-wave `w13 <.., kW9>` / `w2 <.., kPp, kP19>` route, not BM = 256 P20): TILE-MAJOR 1-D dispatch
//       (`nb`-fastest), so the column blocks of an M-tile share its activation / `mid` rows through L2 instead of re-reading them from DRAM /
//       MALL ~`tiles` workgroups later (~1 GiB -> ~256 MiB of w13 activation traffic per layer at M = 8192). Counts `kMoeOrderP23`.
//     - non-atomic combine (`MOE_NOATOMIC` route, `topk <= 8`, `COMBINE_W12` off): `k_exl3_w4a8_moe_combine_bf16_p23` (all `topk` ids, then all
//       kept `wts` / `ypair` loads issued back to back, then the unchanged ascending-`k` fold; fused shared `routed + sg * shared` epilogue
//       unchanged). Counts `kCombineP23` (+ `kMoeNoAtomic`, + `kMoeCombineFused` when fused).
//   Every sub-route is 0-bit-diff vs its pre-P23 kernel (same expressions; only scheduling / load order changes). `kPfMoeP23` once per forward
//   that ran >= 1 of them. Mode values (env clamped to 4, hook `> 4` -> 4): 0 = off, 1 = all three (default), 2 = rot_quant only,
//   3 = tile-major only, 4 = combine only -- so a regressing sub-route can be A/B'd / pruned on its own.
//   The traffic / latency figures above are code-derived estimates, not measurements.
void exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(int mode) noexcept;
bool exl3_w4a8_shared_fuse_dedup_p23_active() noexcept;
void exl3_w4a8_set_pf_dense_p23_override_for_test(int mode) noexcept;
void exl3_w4a8_set_pf_moe_p23_override_for_test(int mode) noexcept;
bool exl3_w4a8_pf_dense_p23_active() noexcept;
bool exl3_w4a8_pf_moe_p23_active() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 24 [P24-W3]: EXL3 W4A8 dedup MoE + prefill / decode dense squeeze (no signature / workspace change to anything above; no
// call-site wiring needed). Knob convention (as P19 .. P23): env read ONCE (`static const`, `HipGraph`-invariant), `"0"` disables (unset
// / empty / non-numeric = default), `std::atomic<int>` test overrides (`-1` = env / default, `0` = off, `> 0` = that mode, clamped to the
// documented maximum); getters return the effective state. Every route is 0-bit-diff vs its `0` path (exact `int32` dots, textually
// identical quantizer / FP32 epilogue expressions in the same order) and every pre-P24 launch counter keeps counting the work it covers.
// ---------------------------------------------------------------------------------------------------------------
// * `MAGNETO_EXL3_W4A8_DEDUP_W2_P24` (modes: 0 = off, 1 = default = 2 column blocks per workgroup, 2 = 1 column block per workgroup):
//   the dedup routed MoE (2 <= M <= 16) `w2` that would run the legacy SIMT `k_exl3_w4a8_moe_dedup_w2` (4-pair tiles, `DEDUP_OPT2` off,
//   `DEDUP_W2_W11` / `W12` / `W15` not taken, `int64` single pass, `1 <= I / 128 <= 4`) runs `k_exl3_w4a8_moe_dedup_w2_p24<KB, mul,
//   kNbCols, kFin>` instead: 256 threads, wave `wn` owns n-tile `nb * 8 + wn` (16 columns) of EVERY `kg` in ONE continuous `kPf = 4`
//   trellis stream (no gate / g split, ZERO barriers inside the `kg` loop), the per-`kg` int32 dots land in disjoint LDS slots, ONE
//   LDS-only barrier per column block, then the textually `dedup_w2` ascending-`kg` FP32 `h_in` fold + `had128_sg` + `(h * sv) * wt` +
//   `int64` atomic epilogue. `kFin` (P18 in-kernel finalize, incl. the P22 / P23 shared-expert fold of `W4MoeFin`) uses the legacy
//   protocol verbatim: arrival limit `counts[0]`, `u >= counts[0]` blocks exit without arriving, `counts[0] == 0` -> block `(nb, 0)`
//   finalizes alone. `kNbCols = 2` (only when `N / 128` is even, else 1): each workgroup loops over 2 column blocks (half the grid, half
//   the tile-metadata loads). `SHARED_FUSE_P22` / `SHARED_FUSE_DEDUP_P23` co-dispatch stays eligible (same `w2` route predicate).
//   Explicit opt-ins of `DEDUP_OPT2` / `DEDUP_W2_W11` / `DEDUP_W12` / `DEDUP_W2_W15` keep their kernels; `int32` replay modes and 8-pair
//   tiles keep the legacy kernel. Counts `kDedupW2P24` (+ `kMoeFinP18` when the finalize was fused, as before).
// * `MAGNETO_EXL3_W4A8_DEDUP_W13_NB4_P24` (modes: 0 = off, 1 = default, 2 = every eligible M): the W10 dedup `w13` (`DEDUP_W10 == 1`, i.e.
//   NOT the test modes 2 / 3 that force 2 / 1 column blocks; W12 / W15 / P20 not taken) with `(I / 128) % 4 == 0` covers FOUR column blocks
//   per 512-thread workgroup (`w4_moe_dedup_w13_w10_body<.., 4>`): the gate / up rows are quantized ONCE per tile for 4 column blocks (the
//   `kNbCols = 2` workgroups quantize them twice per 4), `s_ap` (16 KiB) stays alive across the 4 blocks, blocks 0 / 1 store their dots to a
//   separate 8 KiB `s_sm01`, blocks 2 / 3 alias the dead `s_ap`, ONE continuous `kPf = 4` trellis stream (block `c + 1`'s first tiles are
//   requested before block `c`'s shuffle reduce), one 16-wave epilogue (`W4DedupW13W10Nb4Lds` = 24,960 B). Mode 1 engages where `DEDUP_W10`'s
//   own rule picks 2 column blocks (`P * ceil((I / 128) / 2) >= 80`: the grid stays >= 40 tiles); mode 2 for every P. Both the standalone
//   `dedup_w13_w10` launch and the `SHARED_FUSE_DEDUP_P23` co-dispatch (`k_exl3_w4a8_p23_dedup_w13_w10_shared<4, kind>`, dynamic LDS
//   max(24,960 B, shared body) <= 27,664 B) use it. Counts `kDedupW13Nb4P24` (+ `kDedupW10`, + `kSharedFuseDedupP23` / `kSharedFuseP22` when
//   co-dispatched, as before).
// * `MAGNETO_EXL3_W4A8_PF_DENSE_U4_P24` (default 1): every reconstruct-once GEMM chunk that runs `k_exl3_w4a8_dense_i8_gemm_p19` (P19 on,
//   no explicit `DENSE_PF_LDS_B_P20` / `DENSE_OCC_P21` / `PF_DENSE_P23` route taken for the chunk) reconstructs into an INTERLEAVED layout
//   (`k_exl3_w4a8_reconstruct_i8_u4_p24<KB>`: the two n-tiles `{2 w, 2 w + 1}` of N-wave `w` stored as ONE 16 B `uint4` per (k-tile, N-wave,
//   lane), each 512 B per wave contiguous) and runs `k_exl3_w4a8_dense_i8_gemm_u4_p24` (P19 body verbatim, 4 x `global_load_b128` per
//   64-wide K chunk and wave instead of 8 x `b64`). Same scratch bytes (`K * chunk_n`), same 16 B alignment requirement, same chunking.
//   Counts `kPfDenseU4P24` AND `kDenseI8GemmP19` per chunk.
// * `MAGNETO_EXL3_W4A8_DENSE_BM16_P24` (modes: 0 = off, 1 = default = always pair, 2 = pair only when the paired grid still holds >= 64
//   workgroups): the `2 <= M <= 16` fused bm16 routes `launch_exl3_w4a8_dense_multi` (uniform `dense_bm16_multi_fused` and mixed-`k_bits`
//   `_mixed`) and the single-target P21 (c) route of `launch_exl3_w4a8_dense` run `k_exl3_w4a8_dense_bm16_multi_fused[_mixed]_p24`: each
//   workgroup owns TWO column blocks of the SAME target (an odd tail block runs alone) at the SAME Split-K slice, quantizes `x` ONCE for both,
//   and streams both n-tiles per wave with one shared A fragment per k-tile (two independent `kPf = 4` trellis streams). Same Split-K factor
//   (so `exl3_w4a8_bm16_w13_last_sk_for_test` is unchanged), same per-column-block `part` rows and `done[gnb]` counters (sanitized +
//   self-resetting), same dynamic LDS (the SK = 1 epilogue strips alias the activation rows one column block at a time). The opt-in
//   `MAGNETO_EXL3_W4A8_BM16_FUSED` route is unchanged. Counts `kDenseBm16P24` + every counter the replaced launch counts.
void     exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(int mode) noexcept;
void     exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(int mode) noexcept;
void     exl3_w4a8_set_pf_dense_u4_p24_override_for_test(int mode) noexcept;
void     exl3_w4a8_set_dense_bm16_p24_override_for_test(int mode) noexcept;
uint32_t exl3_w4a8_moe_dedup_w2_p24_mode() noexcept;      // effective mode 0 / 1 / 2
uint32_t exl3_w4a8_moe_dedup_w13_nb4_p24_mode() noexcept; // effective mode 0 / 1 / 2
uint32_t exl3_w4a8_dense_bm16_p24_mode() noexcept;        // effective mode 0 / 1 / 2
bool     exl3_w4a8_moe_dedup_w2_p24_active() noexcept;
bool     exl3_w4a8_moe_dedup_w13_nb4_p24_active() noexcept;
bool     exl3_w4a8_pf_dense_u4_p24_active() noexcept;
bool     exl3_w4a8_dense_bm16_p24_active() noexcept;
// Zeroes the four P24 counters (`kDedupW2P24` .. `kDenseBm16P24`).
void     exl3_w4a8_reset_p24_launch_counts_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 27 [P27-B]: EXL3 W4A8 prefill squeeze (dense reconstruct-once GEMM + grouped prefill MoE). No signature / workspace change to anything
// above; no call-site wiring needed. Knob convention (as P19 .. P24): env read ONCE (`static const`, `HipGraph`-invariant), unset / empty /
// non-numeric = default, `std::atomic<int>` test overrides (`-1` = env / default, `>= 0` = that mode clamped to the knob's maximum). Every
// route is 0-bit-diff vs the route it replaces (exact `int32` dots, identical FP32 expressions in the same order; the cross-lane exchanges
// only change HOW values move between lanes) and engages ONLY under that route's exact predicate, so every pre-P27 launch counter keeps
// counting the work it covers and every explicit older opt-in (P20 / P21 / P23-dense / multi-M / BM64 / P22 hot batches / W12) keeps
// precedence. Setting both P27 knobs to `0` restores the P24 launches exactly (incl. grids).
// ---------------------------------------------------------------------------------------------------------------
// * Profile ground truth (`EXL3-INT8-3.4bpw-moe`, 1x 8K prefill, rocprofv3): EXL3 W4A8 dense + MoE = 352.96 ms / 41.62 % of 848.10 ms busy.
// * `MAGNETO_EXL3_W4A8_DENSE_PF_P27` (modes: 0 = off, 1 = default, 2 = padding only): every reconstruct-once GEMM chunk on the P24 U4 route
//   (`dense_i8_gemm_u4_p24`: `launch_exl3_w4a8_dense_recon` and the `launch_exl3_w4a8_dense_preq` P19 (a) route; 113.56 ms / 251 calls =
//   452 us at 1x8K, ~40 % of the INT8 WMMA roofline by MAC count):
//     - mode 1, chunks with an EVEN `N / 128` and >= 128 BN = 256 workgroups (`(N / 256) * ceil(M / 128) >= 128`, e.g. M = 8192 any N,
//       M = 2048 N >= 2048, M = 1024 N >= 4096): `k_exl3_w4a8_dense_i8_gemm_bn256_p27` -- BM = 128 x BN = 256 x BK = 64, 256 threads (2 M-waves
//       x 4 N-waves of 64 x 64 = `acc[4][4]`), the SAME u4 B layout (reconstruct launch unchanged): -25 % unique L2 bytes per MAC, half the A
//       LDS reads and half the barriers per MAC, rolling one-chunk-ahead B refill (2 x `global_load_b128` per k-tile per lane), P19 activation
//       staging / 2-deep prefetch, `ep[2][16][256]` XOR-swizzled ping-pong epilogue (32 KiB LDS = 2 workgroups / WGP), VALU `H128_N`.
//     - every other U4 chunk (mode 1) and every U4 chunk (mode 2): the P24 kernel on a grid padded off the `2048 * k +- 64` wave band (the
//       P24 grid `(N / 128) x ceil(M / 128)` x 8 waves is an exact multiple of 2048 waves for M = 2048 j and N % 512 == 0).
//   Counts `kPfDenseBn256P27` / `kPfDensePadP27` AND (unchanged) `kPfDenseU4P24` + `kDenseI8GemmP19` per chunk; the launch counter below counts
//   every P27 GEMM launch. `k_bits` 3 dense projections never take the reconstruct-once route (unchanged `w4_kb_dense_ok`), so P27 does not
//   touch them.
// * `MAGNETO_EXL3_W4A8_MOE_PF_P27` (bitmask, clamped to 15; default 1): odd = every sub-route, otherwise bit 2 = w13 / w2, bit 4 = rot_quant,
//   bit 8 = combine, 0 = off (so a regressing sub-route can be A/B'd / pruned alone, e.g. `=12` = rot_quant + combine only). Grouped prefill
//   MoE only (`launch_exl3_w4a8_moe_forward[_fused]`, `_p22`, `_recon_p22`, `_fused_p22`; the M > 16 route, BOTH `k_bits` 3 and 4..6, TP = 1 / 2):
//     - bit 4: where `moe_rot_quant_2048_p23` runs (K == 2048, `mul24`, `PF_MOE_P23` rot_quant on, no W10 / W12 / TOK_P21 pin):
//       `k_exl3_w4a8_moe_rot_quant_2048_p27` -- per-wave expert `gsuh` / `usuh` register cache across the expert-sorted slice (P23 re-read
//       8 KiB of `suh` per pair = 512 MiB / layer at P = 65,536), both rows requested together with `x`, VALU Hadamards / amax, ~8 pairs per
//       wave (<= 1024 blocks, >= min(ceil(P / 8), 256), stall-padded). Counts `kRotQP27` (+ the unchanged `kRotQP23` / `kRotQOpt` / `kRotQCache`).
//     - bit 2: the P23 tile-major `moe_wmma_w13_bm128_8w<.., kW9, kP23>` / `moe_wmma_w2_bm128_8w<.., kPp, kP19, kP23>` launches with a `mul24`
//       gate / up / down run their `kP27` twins: epilogue row scalars (`sorted`, `xg_sc`, `xu_sc` / `wts`) prefetched by lanes 0..15 before
//       the first epilogue barrier + `v_readlane` broadcast, VALU `H128` / amax / sum butterflies (the legacy epilogue is a 4 x 5-stage
//       `ds_bpermute` chain per row behind 8 strip barriers). Mainloops untouched. Counts `kMoeEpiP27` (+1 per w13 / w2 call).
//     - bit 8: where `moe_combine_bf16_p23` runs (`MOE_NOATOMIC`, `topk <= 8`, `COMBINE_W12` off): `k_exl3_w4a8_moe_combine_bf16_p27<.., kRows>`
//       -- 4 / 2 / 1 rows per block for N <= 512 / <= 1024 / else (TP = 2 `N = 1024` keeps every thread busy) + non-temporal `ypair` loads.
//       The TP = 1 combine is at the DRAM floor (~600 GB/s), so expect gains only for TP = 2. Counts `kCombineP27` (+ `kCombineP23`, ...).
//   `kPfMoeP27` once per forward that ran >= 1 sub-route. `MAGNETO_EXL3_W4A8_MOE_RECON_P22` stays pruned: its hot-expert reconstruct writes and
//   re-reads ~3 MiB of int8 B fragments per expert and matrix (2.35x the trellis bytes) for only ~2 BM = 128 M-tiles per expert at 1x8K, so
//   it trades decode VALU for DRAM traffic; P27 keeps the in-register trellis decode.
// * Test hooks: `exl3_w4a8_set_dense_pf_p27_override_for_test` / `exl3_w4a8_moe_set_moe_pf_p27_override_for_test` (`-1` = env), the matching
//   `get_*_override_for_test` (raw override value, `-1` when unset), `*_mode()` (effective mode), `get_*_launches_for_test` / `reset_*` (P27 kernel
//   launches, host-side, monotonically increasing) and `exl3_w4a8_reset_p27_launch_counts_for_test` (the six P27 enum counters + both launch
//   counters). `exl3_w4a8_moe_pf_p27_sub_active(bit)` = the effective state of sub-route `bit` (2 / 4 / 8).
void     exl3_w4a8_set_dense_pf_p27_override_for_test(int mode) noexcept;
int      exl3_w4a8_get_dense_pf_p27_override_for_test() noexcept;
void     exl3_w4a8_reset_dense_pf_p27_launches_for_test() noexcept;
uint64_t exl3_w4a8_get_dense_pf_p27_launches_for_test() noexcept;
uint32_t exl3_w4a8_dense_pf_p27_mode() noexcept;                // effective mode 0 / 1 / 2
void     exl3_w4a8_moe_set_moe_pf_p27_override_for_test(int mode) noexcept;
int      exl3_w4a8_moe_get_moe_pf_p27_override_for_test() noexcept;
void     exl3_w4a8_moe_reset_moe_pf_p27_launches_for_test() noexcept;
uint64_t exl3_w4a8_moe_get_moe_pf_p27_launches_for_test() noexcept;
uint32_t exl3_w4a8_moe_pf_p27_mode() noexcept;                  // effective bitmask 0 .. 15
bool     exl3_w4a8_moe_pf_p27_sub_active(uint32_t bit) noexcept; // bit 2 / 4 / 8
void     exl3_w4a8_reset_p27_launch_counts_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 28 [P28-W1]: `MAGNETO_EXL3_W4A8_MOE_GUDN_P28` -- single-launch decode routed MoE ("GUDN": gate + up + SiLU + WHT + i8 quant + down).
// ---------------------------------------------------------------------------------------------------------------
// Knob convention (as P19 .. P27): env read ONCE (`static const`, `HipGraph`-invariant), unset / empty / non-numeric = default 1, `"0"`
// disables; `std::atomic<int>` test override (`-1` = env / default, `0` / `1` / `2` force, larger values clamp to 2). Modes:
//   0 = off (the P22 / P23 / P24 / P27-C routes exactly);
//   1 = default: `launch_exl3_w4a8_moe_p22` runs GUDN for EVERY supported call M = 1..8: a prepared shared co-dispatch is folded into the
//       GUDN launch (`shared_mlp_small` for M <= 4, `shared_mlp_med_1p` for M = 5..8 -- whichever `W4SharedFusedArgs` prepares;
//       `*out_shared_done = true`, `kSharedFuseP22` + 1), and `dedup_precomputed == true` is accepted (GUDN indexes the pairs straight
//       from `ids` / `wts`; the router-dedup table slices are simply not read, and `counts[]` is re-zeroed by the GUDN finalize);
//   2 = conservative A/B arm: shared folded at M == 1 only, `dedup_precomputed` calls and M = 2..8 shared calls keep the P22 / P23
//       dedup / co-dispatch routes (and their `kSharedFuseP22` / `kSharedFuseDedupP23` / `kDedupPrecompP22` contracts).
// Kernel `k_exl3_w4a8_moe_gudn_p28<KB13, KBD, kShared>`: ONE 512-thread launch with ordered-ticket roles (no co-residency assumption):
//   * PRODUCER (pair, 128-row chunk of I, Split-K slice; Split-K 2 iff P * I / 128 <= 64, e.g. M = 1 / 2 at I = 512, else 1): the
//     `simt_w13_sk` body (register `had128(x * suh_e)` int8 quantizer per row, 4-deep trellis stream, exact `sdot4`), then the textual
//     `simt_w13_epi`: `silu(H128(g) * svg) * (H128(u) * svu) * dsuh -> H128 -> per-128 i8 quant` into the pair's 128 B `mid` slice +
//     `mid_sc` / `mid_sum` of the MoE workspace (the SAME per-128-group scale granularity as every other W4A8 MoE route; L2 resident,
//     <= 34 KiB for P = 64, never re-read through DRAM in practice), release fence, per-pair ready counter bump;
//   * CONSUMER (pair, 128-column block of N): spins on the pair's ready counter, stages `mid` (I bytes + I / 128 scales) into LDS through
//     agent-scope atomic loads (no acquire fence / `global_inv`), runs the textual `simt_w2` body (ascending-`kg` FP32 fold, `H128_N`,
//     `* svd * wt`) and adds `llrintf(v * 8192)` as `int64` atomics into `acc_i64[m][N]`; the LAST arriver of each 128-column block runs
//     the P18 finalize (F32 / BF16 `y_out`, `acc_i64` re-zeroed) [+ the P22 shared fold], the global last arriver re-zeroes `counts[]`
//     and the ready counters.
//   Deterministic: exact `int32` dots and an order-free `int64` fixed-point sum -> BITWISE == mode 0 (== `launch_exl3_w4a8_moe_forward`)
//   for every M, and `rows_exact` (row m of any M == the M = 1 call on row m). Single launch: no `mid` launch boundary, no separate w2 /
//   finalize launch (M = 1: 2 -> 1 launch, M = 2..8 dedup: 3 -> 1).
//   Shared expert (kind 0 = `shared_mlp_small`, M <= 4; kind 2 = `shared_mlp_med_1p`, M = 5..8): its persistent workgroups are appended to
//   the grid, run as `global_inv = 0` body instances (release fences + relaxed agent-scope atomics, no `__threadfence` / acquire; the P22 /
//   P23 co-dispatch kernels keep their unchanged bodies) (P22 convention, own tickets /
//   counters in `shared->ws`, plain F32 output into the routed `acc_i32` slice); each shared consumer arrives on the routed column-block
//   counter (limit P + 1), so the finalize folds `y = r`, `y_bf16 = bf16(r + sg * s)` (TP = 1) / `y = r + sg * s` (TP = 2) in-kernel ->
//   bitwise == `launch_exl3_w4a8_moe_forward` + `launch_exl3_w4a8_shared_mlp_acc`; `*out_shared_done = true` (and, through
//   `launch_exl3_w4a8_moe_p22`, `kSharedFuseP22` + 1). Every GUDN forward also counts `kMoeFinP18` (its finalize runs in-kernel).
// Supported (`exl3_w4a8_moe_gudn_p28_supported`): M = 1..8, topk = 1..8 (P <= 64), K == 2048, I in {128, 256, 384, 512} (Qwen4: 512 at
//   TP = 1, 256 per rank at TP = 2 / EP shards), N % 128 == 0 with N / 128 <= 64, E <= 256, gate / up / down `mul24` with
//   (kb_gate, kb_up, kb_down) in {(3, 3, 3), (3, 3, 4), (4, 4, 4)}; plus (call side) F32 or BF16 output, an `int64` single-pass
//   `MAGNETO_EXL3_W4A8_MOE_I64` mode (1, 2, or 3 with M <= 64: the default) and no fused prefill combine (`dedup_precomputed` is accepted
//   in mode 1, declined in mode 2). Anything else: the pre-P28 route, unchanged.
// Workspace: `ws` as for `launch_exl3_w4a8_moe_p22` (>= `exl3_w4a8_moe_ws_bytes(M, topk, E, K, I, N)`, no extra bytes). Counters live in
//   the fixed `done[256]` header (`[0, N / 128)` finalize, `[64, 128)` Split-K, `[128, 128 + P)` pair ready, 252 ticket, 255 global) and
//   are all zero again when the launch completes, i.e. the SAME header contract as the `int64` decode routes: zero at entry (the persistent
//   `Qwen4Graph::exl3_w4a8_moe_ws`, or the per-call header memset of `MOE_I64 = 1`). Every counter is sanitized before its first bump, so
//   out-of-range garbage in the `done[]` header (e.g. 0xA5A5A5A5) self-heals in-launch and the header is all-zero afterwards; garbage in
//   `acc_i64` needs `MOE_I64 = 1` (as every other `int64` route). The Split-K / ready / finalize hand-offs use release fences + agent-scope
//   atomic loads only (no `__threadfence` / `__syncthreads`, `global_inv = 0` on the routed instances). No allocation, no host sync, fixed
//   grids: HipGraph-capturable and replay-invariant.
// Grid: `P * (I / 128) * SK + P * (N / 128)` (+ shared G) workgroups of 512 threads, padded off the `2048 k +- 64` wave band (M = 1, I =
//   N = 512 / 2048: 64 + 128 = 192 workgroups; M = 8: 256 + 1024 = 1280 -> padded). LDS: ZERO static, one dynamic region: ~9.9 KiB routed
//   (`max` with the 16.8 KiB `shared_mlp_small` struct when shared). `__launch_bounds__(512)`; the producer / consumer bodies are the
//   `simt_w13_sk` / `simt_w2` live sets (+ 4 prefetched trellis tile pairs), constant private-array indices only.
//
// `launch_exl3_w4a8_moe_gudn_p28`: the explicit entry point (ignores the knob; shared co-dispatch for any M = 1..8 when `shared` passes the
//   P22 co-dispatch contract -- `MAGNETO_EXL3_W4A8_SHARED_FUSE_P22` on, see `W4SharedFusedArgs`). Returns true iff the GUDN kernel was
//   launched; returns false having launched NOTHING when the call is not supported (callers then run `launch_exl3_w4a8_moe_p22`).
//   `*out_shared_done` (may be nullptr) is false at entry and true ONLY when the shared expert was folded in (else the caller runs its
//   standalone `launch_exl3_w4a8_shared_mlp_acc`, exactly as after `launch_exl3_w4a8_moe_p22`).
bool launch_exl3_w4a8_moe_gudn_p28(void* stream,
                                   const void* x_bf16,
                                   const void* expert_ids_i32,
                                   const void* expert_wts_f32,
                                   const Exl3MoeGroupView& gate_w,
                                   const Exl3MoeGroupView& up_w,
                                   const Exl3MoeGroupView& down_w,
                                   void* y_out,
                                   void* ws,
                                   uint32_t M,
                                   uint32_t topk,
                                   bool out_is_f32,
                                   const W4SharedFusedArgs* shared = nullptr,
                                   bool* out_shared_done = nullptr);

// Shape / k_bits / codebook predicate of the GUDN kernel (host-only, no device access; the call-side predicates above are not included).
bool     exl3_w4a8_moe_gudn_p28_supported(uint32_t M, uint32_t topk, const Exl3MoeGroupView& gate_w, const Exl3MoeGroupView& up_w,
                                          const Exl3MoeGroupView& down_w) noexcept;
uint32_t exl3_w4a8_moe_gudn_p28_mode() noexcept;    // effective mode 0 / 1 / 2
bool     exl3_w4a8_moe_gudn_p28_enabled() noexcept; // mode != 0
void     exl3_w4a8_moe_set_gudn_p28_override_for_test(int mode) noexcept;
int      exl3_w4a8_moe_get_gudn_p28_override_for_test() noexcept; // raw override (-1 when unset)
uint64_t exl3_w4a8_moe_get_gudn_p28_launches_for_test() noexcept; // GUDN kernel launches (host-side, monotonically increasing)
void     exl3_w4a8_moe_reset_gudn_p28_launches_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 28 [P28-W2]: `MAGNETO_EXL3_W4A8_WIDE_PF_P28` -- k_bits 3 / 4 / 5 / 6 dense prefill on the WIDE (BM = 128 x BN = 256)
// reconstruct-once GEMM.
// ---------------------------------------------------------------------------------------------------------------
// Knob: default 1, `"0"` disables (env read once; hook `-1` = env, `0` / `1` force). No signature change: `launch_exl3_w4a8_dense_recon`
// and `launch_exl3_w4a8_dense_preq` route a `mul24` k_bits 3 / 4 / 5 / 6 projection with `M >= exl3_w4a8_wide_pf_p28_min_m()` (512; any M
// tail, e.g. 533) through it (k_bits 3 pre-P28 fell back to the BM = 64 / 128 `dense_gemm`, which re-decodes every trellis tile once per
// 128-row tile; k_bits 4..6 took the P19 / P20 / P21 / P23 / P24 / P27 cascade, which now governs only M < 512 and `WIDE_PF_P28 = 0`):
//   * every trellis tile is decoded ONCE per call into the P24 interleaved `uint4` int8 B layout (`k_exl3_w4a8_reconstruct_i8_u4_p24<KB>`),
//     in chunks of whole 128-column blocks that fit the scratch (`launch_exl3_w4a8_dense_recon`: `recon_scratch`, 16 B aligned,
//     >= K * 128 bytes; `launch_exl3_w4a8_dense_preq`: the `dense_ws` Split-K region, exactly the P19 carve);
//   * then `k_exl3_w4a8_dense_i8_gemm_bn256_p27` -- BM = 128 x BN = 256 x BK = 64, 256 threads (2 M-waves x 4 N-waves, 64 x 64 per wave =
//     16 `v_wmma_i32_16x16x16_iu8` C tiles = 128 accumulator VGPRs, ~205 VGPRs, `__launch_bounds__(256, 2)`), 32 KiB LDS (activation
//     staging aliased with the `(row & 8) << 1` XOR-swizzled `ep[2][16][256]` int32 epilogue strips, 16 B `uint4` reads / stores) ->
//     2 workgroups / WGP -- on chunks with an even `N / 128` and >= 128 BN = 256 workgroups, else the BM = BN = 128
//     `k_exl3_w4a8_dense_i8_gemm_u4_p24` on a `2048 k +- 64` stall-padded grid.
//   0-bit-diff vs the fallback (exact int32 dots, same activation bytes, textually identical `a_scale` / `H128_N` / `svh` epilogue).
//   For k_bits 4 / 5 / 6 these are the P27-B mode-1 kernels, taken under the P28 knob ahead of the older A/B knobs; P28 chunks count ONLY
//   the P28 launch counter (one per GEMM chunk; the P19 / P24 / P27 counters do not move for them).
//   Epilogue: the existing BN = 256 XOR-swizzled `int4` LDS staging is kept (a 64-row exact-int32 pass at BN = 256 needs 64 KiB > 32 KiB).
//   The shared expert's prefill projections are `linear_exl3` -> `launch_exl3_w4a8_dense_recon` calls, so they take this route. The grouped
//   routed-MoE prefill (M > 16) is NOT changed by P28: its w13 / w2 run the BM = 128 8-wave in-register-decode kernels for k_bits 3 and 4
//   (P25 / P27-B / P27-C); a reconstruct-once MoE variant (`MAGNETO_EXL3_W4A8_MOE_RECON_P22`) stays pruned (P27-B: ~2 BM = 128 M-tiles
//   per expert at 1x8K, so reconstructing ~3 MiB of int8 fragments per expert costs more DRAM than the in-register decode saves).
uint32_t exl3_w4a8_wide_pf_p28_mode() noexcept;    // effective mode 0 / 1
bool     exl3_w4a8_wide_pf_p28_enabled() noexcept; // mode != 0
uint32_t exl3_w4a8_wide_pf_p28_min_m() noexcept;   // 512
void     exl3_w4a8_set_wide_pf_p28_override_for_test(int mode) noexcept;
int      exl3_w4a8_get_wide_pf_p28_override_for_test() noexcept;  // raw override (-1 when unset)
uint64_t exl3_w4a8_get_wide_pf_p28_launches_for_test() noexcept; // P28 GEMM launches (one per chunk; host-side, monotonic)
void     exl3_w4a8_reset_wide_pf_p28_launches_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 29 [P29]: pipelined pre-quantized SIMT dedup w13 + 4-pair tiles for M = 9..16. No signature / workspace change anywhere above;
// every P29 route is 0-bit-diff vs its `0` path. Knob convention (as P24 .. P28): env read ONCE (`static const`, `HipGraph`-invariant),
// unset / empty / non-numeric = default, values clamped to the knob's maximum; test hooks are atomic overrides (`-1` = env / default,
// `0` = off, `> 0` = that mode, clamped) that take precedence.
// * `MAGNETO_EXL3_W4A8_DEDUP_W13_P29` (modes: 0 = legacy `w4_moe_dedup_w13_preq_body`, 1 = default, 2): wherever the pre-quantized SIMT
//   dedup w13 runs (`PREQ >= 1` below the dedup WMMA min M, or `MOE_PREPQ_W16 = 1`; standalone `dedup_w13_preq` AND the P22
//   `SHARED_FUSE_P22` co-dispatch's routed slice) on 4-pair tiles with `mul24` gate / up of EQUAL k_bits 3 or 4 and `K <= 2048`, the
//   routed workgroups run `k_exl3_w4a8_moe_dedup_w13_preq_p29<KB, kNbCols>` / the co-dispatch's `w4_moe_dedup_w13_preq_p29_body`:
//   the tile's `cnt` gate / up rows staged ONCE per workgroup into LDS (`uint4` global loads) in a k-half-split layout read back as two
//   `ds_read_b128` per row per 4 k-tiles (register-buffered `sdot4` operands), a 4-deep trellis stream, a block-uniform `cnt == 1`
//   instantiation, and the textually identical `w4_moe_epi128` + `w4_moe_quant_mid128` epilogue. Mode 2 additionally fuses both column
//   blocks of an `I == 256` (TP = 2) layer into ONE workgroup per tile (rows staged + read once per expert tile; grid `(1 [+ bump], P [+
//   1])`); `I != 256` runs mode 1. LDS 20,736 B (1 column block) / 24,832 B (2) -- the co-dispatch's aliased dynamic region becomes
//   max(that, shared body) <= 27,664 B. 8-pair tiles, `mul1`, mixed / other k_bits and the `PREQ = 0` W10 route are unchanged.
//   Counts `kDedupW13PreqP29` once per forward that ran it (+ `kDedupW13PreqNb2P29` in the fused-column-block form; the P22 co-dispatch
//   still counts `kSharedFuseP22` as before).
// * `MAGNETO_EXL3_W4A8_DEDUP_TILE4_M16_P29` (0 = legacy, 1 = default): off the dedup WMMA route, M = 9..16 keep 4-pair tiles on every
//   SIMT dedup route (the P16-W10 `t4_w10` rule extended to preq / `MOE_PREPQ_W16` / OPT = 0 / OPT2), so `dedup_w2_p24` and
//   `dedup_w13_preq_p29` (both 4-pair only) cover M = 9..16; applied identically by `exl3_w4a8_moe_dedup_tile_p22` (precomputed tables
//   stay consistent). An explicitly pinned `MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M` (env or `exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test`)
//   keeps its own rule. Counts `kDedupTile4M16P29` once per dedup forward whose tile it changed from 8 to 4.
void     exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(int mode) noexcept;       // -1 = env / default, 0 / 1 / 2 (clamped)
void     exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(int mode) noexcept; // -1 = env / default, 0 / 1 (clamped)
int      exl3_w4a8_moe_get_dedup_w13_p29_override_for_test() noexcept;               // raw override (-1 when unset)
int      exl3_w4a8_moe_get_dedup_tile4_m16_p29_override_for_test() noexcept;         // raw override (-1 when unset)
uint32_t exl3_w4a8_moe_dedup_w13_p29_mode() noexcept;                                // effective mode 0 / 1 / 2
uint32_t exl3_w4a8_moe_dedup_tile4_m16_p29_mode() noexcept;                          // effective mode 0 / 1
bool     exl3_w4a8_moe_dedup_w13_p29_active() noexcept;                              // mode != 0
bool     exl3_w4a8_moe_dedup_tile4_m16_p29_active() noexcept;                        // mode != 0
// Zeroes the three P29 counters (`kDedupW13PreqP29`, `kDedupW13PreqNb2P29`, `kDedupTile4M16P29`).
void     exl3_w4a8_reset_p29_launch_counts_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Phase 29 Wave 2 [P29-W2]: 4-deep trellis-pipelined `dedup_w13_w10` + `I == 256` 2-column-block fusion on the `PREQ = 0` W10 route
// (standalone `dedup_w13_w10` AND the P23 `SHARED_FUSE_DEDUP_P23` co-dispatch's routed slice). No signature / workspace change anywhere
// above; 0-bit-diff vs mode 0. Knob convention as P24 .. P29 (env read ONCE, `HipGraph`-invariant; unset / empty / non-numeric = default,
// clamped to 2; the atomic test hook takes precedence: `-1` = env / default, `0` = off, `> 0` = that mode, clamped).
// * `MAGNETO_EXL3_W4A8_W10_P29W2` (0 = legacy `w4_moe_dedup_w13_w10_body`; 1 = default = `dedup_w13_w10_p29w2` with the `w4_dedup_w10_nbcols`
//   column-block rule; 2 = 1 + both column blocks of an `I == 256` (TP = 2) layer in ONE workgroup unless `DEDUP_W10` test mode 3
//   pins 1): wherever the W10 route launches `dedup_w13_w10` (4-pair tiles, `PREQ = 0`, W12 / W15 / P20 / NB4_P24 not taken) for `mul24`
//   gate / up of EQUAL k_bits 3 or 4 and `K <= 2048`, the routed workgroups run `k_exl3_w4a8_moe_dedup_w13_w10_p29w2<KB, kNbCols>` (or the
//   co-dispatch's `w4_moe_dedup_w13_w10_p29w2_body`): the tile's `cnt` rows are WHT-128-quantized ONCE per workgroup into a k-half-split
//   LDS layout (two `ds_read_b128` per row per 4 k-tiles, both column blocks' `sdot4`s off the SAME activation registers), the first 4
//   trellis tiles of every owned column block are requested BEFORE the quantizer, a 4-deep trellis stream, `cnt` 1 / 2 / 4-row
//   instantiations, and the textually identical `w4_moe_epi128` + `w4_moe_quant_mid128` epilogue. LDS 16,672 B (<= the legacy W10 struct
//   16,768 B -> the co-dispatch's aliased dynamic region never grows). Mixed / other k_bits, `mul1`, 8-pair tiles and the NB4_P24 route
//   are unchanged. Counts `kDedupW13W10P29W2` once per forward that ran it (+ `kDedupW13W10Nb2P29W2` in the 2-column-block form); the
//   existing `kDedupW10` / `kSharedFuseDedupP23` / `kSharedFuseP22` / `kDedupCnt1` counters move exactly as before.
void     exl3_w4a8_moe_set_w10_p29w2_override_for_test(int mode) noexcept; // -1 = env / default, 0 / 1 / 2 (clamped)
int      exl3_w4a8_moe_get_w10_p29w2_override_for_test() noexcept;         // raw override (-1 when unset)
uint32_t exl3_w4a8_moe_w10_p29w2_mode() noexcept;                          // effective mode 0 / 1 / 2 (default 2)
bool     exl3_w4a8_moe_w10_p29w2_active() noexcept;                        // mode != 0
void     exl3_w4a8_reset_p29w2_launch_counts_for_test() noexcept;          // zeroes kDedupW13W10P29W2 + kDedupW13W10Nb2P29W2

// ---------------------------------------------------------------------------------------------------------------
// Phase 29 Wave 3 [P29-W3]: ordered-ticket producer / consumer W4A8 launches (the `dense_bm16_fq_p19` protocol). No signature / workspace
// change anywhere above; every route 0-bit-diff vs the chain it replaces. Knob convention as P24 .. P29-W2 (env read ONCE, `HipGraph`-
// invariant; unset / empty / non-numeric = default 1, exactly `"0"` disables; the atomic test hook takes precedence: `-1` = env / default,
// `0` = off, `> 0` = on (clamped to 1); the getter returns the raw override).
// Both kernels share the `fq_p19` handshake (`done[248 .. 250]` = ticket / ready / depart of the persistent workspace header): thread 0 of
// every workgroup sanitizes the three words (a value >= its limit is foreign -> 0), draws `t = atomicInc(ticket, G - 1)` (self-zeroing);
// tickets `t < P` are PRODUCERS (never wait): they quantize their rows into the workspace, ticket 0 also zeroes `done[0 .. 247]` and
// `done[251 .. 255]`, then agent RELEASE fence + LDS-only barrier + one relaxed arrival on `ready`. Every workgroup spins (relaxed agent
// loads + `s_sleep`, bounded by a hang guard that poisons bit 31) until `ready == P`, departs (the last departer resets `ready` / `depart`),
// and runs `w4_dense_bm16_body<KB, true, 1, 4, kRoll, kCoh = true>` (activations through agent-scope relaxed loads: NO acquire fence, NO
// `global_inv`; atomic Split-K with the release-fence + relaxed-atomic hand-off on `done[gnb]`). Every well-formed launch leaves the 1 KiB
// header all-zero. Requires the `ATOMIC_SK = 2` persistent-workspace contract (nothing else writes small values into `ws[0 .. 1024)`
// between calls; poisoned / 0xA5 / 0xFF headers are sanitized).
//
// * 1A `MAGNETO_EXL3_W4A8_GDN_OUT_FUSE_P29W3` (default 1): `launch_exl3_w4a8_gdn_out_fused_p29w3` = the GDN `o_proj` input chain
//     `launch_gated_rmsnorm_had_quant_w14(o, z, norm_w, w.suh, ws, M, nv, eps, a_i8_off, a_scale_off, 0, 1024)` (qwen4)
//     + `launch_exl3_w4a8_dense_preq(stream, w, y, ws, M, out_is_f32, wmma_min_m, force_simt)`
//   in ONE `k_exl3_w4a8_dense_bm16_gdn_out_fq_p29w3<KB, kNv, kRoll>` launch: the `P = min(G, M)` producers run
//   `k_gated_rmsnorm_had_quant_w14<nv / 8, false>`'s row body VERBATIM (per 128-wide head: RMSNorm `fmaf` chain + `wave32_sum`,
//   `1 / sqrtf(ss / 128 + eps)`, `((x * r) * w) * sigmoid(z)` -> BF16 RNE, wave transpose, `* suh`, `had128_sg`, amax (non-finite -> inf),
//   `127 / amax`, `rintf`, clamp +-127, plain row-major `a_i8` words, `a_scale[m]`) into the `exl3_w4a8_dense_ws_bytes(M, K, N)` layout
//   (`exl3_w4a8_dense_ws_a_offsets(M, K)`: `done` at 0, 1024 B). `y`, `a_i8`, `a_scale` and the (all-zero) `done` header are BITWISE the
//   2-launch chain's. Shapes: `o_bf16` / `z_bf16` `[M, nv * 128]` BF16, `norm_w_bf16` `[128]` BF16, `y` `[M, w.N]` F32 / BF16.
//   Returns true iff it launched; returns false and launches NOTHING (caller runs the 2-launch chain) unless: knob on, `!force_simt`,
//   every pointer non-null (`o`, `z`, `norm_w`, `y`, `ws`, `w.trellis_i16`, `w.suh_f16`, `w.svh_f16`), `2 <= M <= 16`, `M >= wmma_min_m`,
//   `w.codebook == 3`, `w.k_bits` in 3..6, `nv` in {16, 32}, `w.K == nv * 128`, `w.N >= 128`, `w.N % 128 == 0`, `w.N / 128 <= 248`, and
//   `MAGNETO_EXL3_W4A8_ATOMIC_SK == 2`. `ws` must hold `exl3_w4a8_dense_ws_bytes(M, w.K, w.N)` bytes (caller contract: no size argument).
//   Counts `kGdnOutFuseP29W3` per launch (+ `kBm16W13` under `MAGNETO_EXL3_W4A8_BM16_W13`, like `fq_p19`; both 1A and 1B).
// * 1B `MAGNETO_EXL3_W4A8_MULTI_FQ_P29W3` (default 1): inside `launch_exl3_w4a8_dense_multi` (2 <= count <= 4) ahead of every older route:
//   `suh` handles are deduplicated BY DEVICE POINTER into `U <= count` activation slots; ONE `k_exl3_w4a8_dense_bm16_multi_fq_p29w3<KB,
//   kMaxIt, kRoll>` (uniform `k_bits`) or `_mixed<kMaxIt, kRoll>` (per-target `k_bits`) launch: `P = min(G, U * M)` producers quantize each
//   `(slot, row)` ONCE with `w4_had128_quant_reg_packed_256<kMaxIt, false, false>` (the `had_quant_nosum_reg` body) into
//   `w4_multi_layout(U, M, K, SK, nb_total)` (`done` 1 KiB | U x 256B-align(M K) `a_i8` | U x 256B-align(4 M) `a_scale` | U x 256B-align(4 M)
//   (unused `sum_a`) | SK > 1: 256B-align(4 SK M nb_total 128) `int32` partials), every workgroup then runs the `bm16` body of its column
//   block's target over its slot. Applies when: knob on, `MAGNETO_EXL3_W4A8_MULTI != 0`, `ATOMIC_SK == 2`, `MAGNETO_EXL3_W4A8_BM16_PF >= 4`,
//   `!force_simt`, `2 <= M <= 16`, `M >= wmma_min_m`, every target `mul24` with `k_bits` in {3, 4, 5, 6, 8} (mixed allowed), the same K
//   with `128 <= K <= 4096`, `K % 128 == 0`, `N >= 128`, `N % 128 == 0`, non-null pointers, total column blocks <= 248, and the layout above
//   fits `exl3_w4a8_dense_ws_bytes(M, K, max N)` (the caller's existing contract; SK is lowered first). Otherwise the pre-P29W3 routes run
//   unchanged. Every output 0-bit-diff vs `launch_exl3_w4a8_dense` on that target alone. Counts a multi launch
//   (`exl3_w4a8_multi_launch_count_for_test`) + `kMultiFqP29W3` (+ `kMultiFqMixedP29W3` for mixed `k_bits`), NOT `kMultiFused` (suites that
//   assert pre-P29W3 multi counters pin `exl3_w4a8_set_multi_fq_p29w3_override_for_test(0)`).
using Exl3TensorView = Exl3LinearView; // [P29-W3] spelling used by the gdn_out launcher contract (same struct)

bool launch_exl3_w4a8_gdn_out_fused_p29w3(void* hip_stream,
                                          const Exl3TensorView& w,
                                          const void* o_bf16,
                                          const void* z_bf16,
                                          const void* norm_w_bf16,
                                          void* y,
                                          void* ws,
                                          uint32_t M,
                                          uint32_t nv,
                                          float eps,
                                          bool out_is_f32,
                                          uint32_t wmma_min_m,
                                          bool force_simt);

void     exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(int mode) noexcept; // -1 = env / default, 0 / 1 (clamped)
int      exl3_w4a8_get_gdn_out_fuse_p29w3_override_for_test() noexcept;         // raw override (-1 when unset)
bool     exl3_w4a8_gdn_out_fuse_p29w3_active() noexcept;                        // effective mode != 0 (default on)
void     exl3_w4a8_set_multi_fq_p29w3_override_for_test(int mode) noexcept;     // -1 = env / default, 0 / 1 (clamped)
int      exl3_w4a8_get_multi_fq_p29w3_override_for_test() noexcept;             // raw override (-1 when unset)
bool     exl3_w4a8_multi_fq_p29w3_active() noexcept;                            // effective mode != 0 (default on)
void     exl3_w4a8_reset_p29w3_launch_counts_for_test() noexcept; // zeroes kGdnOutFuseP29W3 + kMultiFqP29W3 + kMultiFqMixedP29W3

// ---------------------------------------------------------------------------------------------------------------
// Phase 29 Wave 5 [P29-W5]: two host-side route knobs over EXISTING kernel instantiations (no new kernel, no signature / workspace change).
// Knob convention as P24 .. P29-W3 (env read ONCE, `HipGraph`-invariant; unset / empty / non-numeric = default, clamped; the atomic test
// hook takes precedence: `-1` = env / default, `0` = off / mode 0, `> 0` = that mode, clamped; the getter returns the raw override).
//
// * `MAGNETO_EXL3_W4A8_SINGLE_FQ_P29W5` (0 / 1, default 1): single-target `launch_exl3_w4a8_dense` (M = 2..16 WMMA side, `BM16_FUSED`
//   off, after the opt-in `DENSE_FUSE_Q_P19` route, before the P21 `dense_bm16_multi_fused` count-1 route) runs the 1B P29W3 ordered-ticket
//   `k_exl3_w4a8_dense_bm16_multi_fq_p29w3<KB, kMaxIt, kRoll>` with `count == 1` (U = 1 activation slot): the `min(G, M)` producer
//   workgroups quantize each row ONCE (the `had_quant_nosum_reg` body), every workgroup then runs the `bm16` body of its column block.
//   Same predicates as 1B (knob 1B on, `MULTI != 0`, `ATOMIC_SK == 2`, `BM16_PF >= 4`, `mul24`, k_bits 3 / 4 / 5 / 6 / 8, `2 <= M <= 16`,
//   `M >= wmma_min_m`, 128 <= K <= 4096, N / 128 <= 248, layout fits `exl3_w4a8_dense_ws_bytes(M, K, N)`); otherwise the pre-P29W5 routes
//   run unchanged. 0-bit-diff vs `0`. Counts `kSingleFqP29W5` (+ `kBm16W13` under `BM16_W13`), NOT `kDenseFusedP21` / `kMultiFqP29W3` /
//   the multi-launch counter (suites asserting `kDenseFusedP21` on single targets pin `exl3_w4a8_set_single_fq_p29w5_override_for_test(0)`).
// * `MAGNETO_EXL3_W4A8_W13_T16_P29W5` (0 / 1 / 2, default 1): column blocks per routed `dedup_w13_w10_p29w2` workgroup (standalone W10
//   route and the P23 co-dispatch's routed slice, wherever `MAGNETO_EXL3_W4A8_W10_P29W2 != 0` runs it): 0 = the P29W2 rule
//   (`w4_dedup_w10_nbcols` P rule + the `W10_P29W2 = 2` `I == 256` fusion), 1 = one column block for every eligible layer (2x the routed
//   workgroups, half the per-workgroup trellis stream), 2 = two column blocks whenever `I / 128 >= 2`. Explicit `DEDUP_W10` 2 / 3 test pins
//   keep precedence. 0-bit-diff vs `0` (per-(pair, column block) results do not depend on the grouping). `kDedupW13W10Nb2P29W2` follows
//   the effective column count.
void     exl3_w4a8_set_single_fq_p29w5_override_for_test(int mode) noexcept; // -1 = env / default, 0 / 1 (clamped)
int      exl3_w4a8_get_single_fq_p29w5_override_for_test() noexcept;         // raw override (-1 when unset)
bool     exl3_w4a8_single_fq_p29w5_enabled() noexcept;                       // effective mode != 0 (default on)
void     exl3_w4a8_set_w13_t16_p29w5_override_for_test(int mode) noexcept;   // -1 = env / default, 0 / 1 / 2 (clamped)
int      exl3_w4a8_get_w13_t16_p29w5_override_for_test() noexcept;           // raw override (-1 when unset)
uint32_t exl3_w4a8_w13_t16_p29w5_mode() noexcept;                            // effective mode 0 / 1 / 2 (default 1)
void     exl3_w4a8_reset_p29w5_launch_counts_for_test() noexcept;            // zeroes kSingleFqP29W5

// ---------------------------------------------------------------------------------------------------------------
// Phase 29 Wave 6 [P29-W6]: `global_inv`-free instances of two hot decode MoE kernels (no route / grid / signature / workspace change).
// Knob convention as P29-W3 / P29-W5 (env read ONCE, `HipGraph`-invariant; unset / empty / non-numeric = default 1, exactly `"0"` disables;
// the atomic test hook takes precedence: `-1` = env / default, `0` = off, `> 0` = on (clamped to 1); the getter returns the raw override).
// Both are 0-bit-diff vs `0` (only fences / load flavours change), so pre-P29W6 suites need no pin.
//
// * `MAGNETO_EXL3_W4A8_W13_NOINV_P29W6` (0 / 1, default 1): wherever the P23 co-dispatch runs the P29-W2 routed slice
//   (`k_exl3_w4a8_p23_dedup_w13_w10_shared_p29w2<KBR, kNbCols, kKind, kNoInv>`, `SHARED_FUSE_DEDUP_P23` + `W10_P29W2 != 0`), it launches
//   `kNoInv = true`: the shared-expert slice runs `w4_p22_shared_part<kKind, true>` (the `MOE_GUDN_P28` bodies: release-only Split-K arrival,
//   release-only strip-ready bump, relaxed spin, cross-workgroup partials / `hr_ws` / `am_ws` / `sg` through relaxed agent-scope loads; no
//   `__threadfence`, no acquire). The routed slice is unchanged (LDS-only barriers already). Counts `kW13NoInvP29W6` (on top of
//   `kDedupW13W10P29W2` / `kSharedFuseDedupP23`).
// * `MAGNETO_EXL3_W4A8_W2_NOINV_P29W6` (0 / 1, default 1): the fused-finalize `k_exl3_w4a8_moe_dedup_w2_p24<KB, kMul24, kNbCols, true,
//   kNoInv>` (`DEDUP_W2_P24` + `MOE_FIN_P18`, with or without the P22 / P23 fold) launches `kNoInv = true`: the last arriver of a column
//   block reads the fold operands `sg` / `shd` through relaxed agent-scope loads (as `acc_i64` already was). The `kFin = false` instance is
//   untouched. Counts `kW2NoInvP29W6` (on top of `kDedupW2P24`).
void     exl3_w4a8_set_w13_noinv_p29w6_override_for_test(int mode) noexcept; // -1 = env / default, 0 / 1 (clamped)
int      exl3_w4a8_get_w13_noinv_p29w6_override_for_test() noexcept;         // raw override (-1 when unset)
bool     exl3_w4a8_w13_noinv_p29w6_enabled() noexcept;                       // effective mode != 0 (default on)
void     exl3_w4a8_set_w2_noinv_p29w6_override_for_test(int mode) noexcept;  // -1 = env / default, 0 / 1 (clamped)
int      exl3_w4a8_get_w2_noinv_p29w6_override_for_test() noexcept;          // raw override (-1 when unset)
bool     exl3_w4a8_w2_noinv_p29w6_enabled() noexcept;                        // effective mode != 0 (default on)
void     exl3_w4a8_reset_p29w6_launch_counts_for_test() noexcept;            // zeroes kW13NoInvP29W6 + kW2NoInvP29W6

} // namespace magneto::kernels
