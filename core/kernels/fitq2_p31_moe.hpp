#pragma once

// core/kernels/fitq2_p31_moe.hpp — Pure-C++20 Host-Callable Phase 31 FITQ 2.0 Decode MoE + Shared Expert Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Implemented in `core/kernels/fitq2_p31_moe.hip` (dedicated IEEE-strict TU: `-O3 -fno-fast-math -ffp-contract=off`,
// LDS-only barriers `g_inv=0`, ZERO global atomics, `PRIV=0, VSP=0, SSP=0`, HipGraph-safe).
//
// Target hot path: Qwen4-35B-A3B-FITQ2 TP=2 decode & DFlash verify (`T <= 8`, `H % 128 == 0`, `I == 256`,
// `Is in {256, 512}`, `topk in [1..16]`, `rot_out in {1..128}`, `w2_rot_in == 128`, `a8_b == 128`, `SiluSwiglu`),
// supporting ALL 15 FITQ 2.0 codes (`fq0p5..fq6`) with compile-time hot specialization for Qwen4 MoE codes
// (`ct = 7..12`: `fq2p5..fq5`) + compact cold runtime fallback, AND `Plain8` or `Packed` FITQ 2.0 shared experts.
//
// Two fused stages (each returns `true` iff launched; `false` => nothing launched, caller keeps fallback):
//   1. `launch_fitq2_moe_w13_dec_unified`:
//      - `T > w13_sk_max_t` (or `splitk_ws == nullptr`): ONE launch, ZERO global Split-K scratch, ZERO `p2_q128`,
//        ZERO separate `shared_gu`. In-WG wave32 `__ballot` expert deduplication (`P <= 64`) reads each unique expert's
//        weights ONCE (`rows == 1`: 1-row SIMT `v_dot4`; `rows >= 2`: `v_wmma_i32_16x16x16_iu8`), canonical 4-group
//        block-128 FP32 reduction (`((s0+s1)+s2)+s3`), fused `R_out^{-1}` + SwiGLU + `w2_sign_in` + WHT-128 + A8 quant,
//        plus co-dispatched FITQ2 `shared_gate + shared_up + silu -> shared->mid_bf16` (weights read ONCE for all T
//        tokens!) and `sg = sigmoid(gate_inp . x) -> shared->sg_f32`.
//      - `T <= w13_sk_max_t` (default `2`, env `MAGNETO_FITQ2_MOE_W13_SK_MAX_T`, requires `splitk_ws`): 64-CU-filling
//        2-launch fast Split-K (`4` splits, hot-code `7..12` + 2-deep NT prefetch, co-dispatched shared `p1` + `sg`,
//        then fused `p2_q128` + shared `p2_act`). Uses the EXACT same 4-group reduction order => 0-bit-diff vs 1-launch
//        AND 0-bit-diff `rows_exact` across `T = 1, 2, 4, 8` AND 0-bit-diff vs `launch_fitq2_moe_w13_het_a8_simt`!
//   2. `launch_fitq2_moe_w2_comb_shared_dec`:
//      - `T >= w2_comb_min_t` (default `2`, env `MAGNETO_FITQ2_MOE_W2_COMB_MIN_T`, or `scratch_ws == nullptr`): ONE
//        launch, ZERO atomics, ZERO `y_pair` global round-trip, ZERO `p2_sum`, ZERO separate `shared_down`. Grid
//        `(H/128, T)`, 512T (`NW=8 x KW=2`), stages `mid_a8[t, 0..topk-1]` + in-WG quantized `shared->mid_bf16[t]`
//        in LDS, runs 2-deep NT routed `w2` + L2-cached `shared_down`, parallel wave WHT-128 (`k=0..7` + shared),
//        per-slot BF16 rounding, canonical `k=0..topk-1` sum + `sg[t] * shared_down` LAST -> `y_out`.
//      - `T < w2_comb_min_t` (default `T == 1`, requires `scratch_ws`): 144-WG 64-CU-filling fast `p1_bf16` (with
//        co-dispatched `shared_down` in the SAME launch!) + tiny L2-resident `p2_sum`. 0-bit-diff vs 1-launch AND
//        0-bit-diff `rows_exact` across `T = 1, 2, 4, 8`!

#include "fitq2_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// ---- Gates & env-tunable thresholds (cached once on host, HipGraph-safe) ----
bool     fitq2_p31_moe_dec_enabled() noexcept;   // MAGNETO_FITQ2_MOE_DEC_P31 (default ON; exact "0" disables)
uint32_t fitq2_p31_moe_w13_sk_max_t() noexcept;  // MAGNETO_FITQ2_MOE_W13_SK_MAX_T (default 2; clamped 0..8)
uint32_t fitq2_p31_moe_w2_comb_min_t() noexcept; // MAGNETO_FITQ2_MOE_W2_COMB_MIN_T (default 2; clamped 1..9)

// Test overrides (-1 = cached env; tests MUST restore -1).
void fitq2_p31_moe_set_dec_override_for_test(int mode);            // -1 / 0 / 1
void fitq2_p31_moe_set_w13_sk_max_t_override_for_test(int max_t);  // -1 / 0..8
void fitq2_p31_moe_set_w2_comb_min_t_override_for_test(int min_t); // -1 / 1..9

// Host-side launch counters (capture-time only under HipGraph).
struct Fitq2P31MoeCounters {
    uint64_t w13_unified        = 0u;
    uint64_t w13_unified_shared = 0u;
    uint64_t w13_sk_fast        = 0u;
    uint64_t w13_sk_fast_shared = 0u;
    uint64_t w2_comb            = 0u;
    uint64_t w2_comb_shared     = 0u;
    uint64_t w2_p1p2_fast       = 0u;
    uint64_t w2_p1p2_shared     = 0u;
};
Fitq2P31MoeCounters fitq2_p31_moe_counters() noexcept;
void                fitq2_p31_moe_reset_counters_for_test() noexcept;

// ---- Eligibility predicates (gate + shape + optional FITQ2 shared-expert contract) ----
bool fitq2_moe_w13_dec_unified_eligible(const Fitq2MoeParams& p,
                                        uint32_t w2_rot_in,
                                        const Fitq2SharedMlpArgs* shared = nullptr) noexcept;

bool fitq2_moe_w2_comb_shared_dec_eligible(const Fitq2MoeParams& p,
                                           const Fitq2SharedMlpArgs* shared = nullptr) noexcept;

// ---- Stage 1: Unified Decode/Verify `w13 + SwiGLU + WHT-128 + A8 Quant` (+ Co-Dispatched FITQ2 `shared_gu + sg`) ----
// Returns `true` iff launched; `false` => nothing launched (caller falls back cleanly).
// `mid_bf16_tmp` is optional (pass `nullptr` to skip writing BF16 intermediates).
// When `shared != nullptr`, reads `shared->x_bf16`, `shared->gate_*`, `shared->up_*`, `shared->gate_inp_bf16`,
// consumes `a_i8 / scale_blk_f32 / weighted_suma_f32` directly, and writes `shared->mid_bf16` + `shared->sg_f32`.
bool launch_fitq2_moe_w13_dec_unified(void* stream,
                                      const void* a_i8,                // [T, H] int8
                                      const void* scale_blk_f32,       // [T, H / 128] fp32
                                      const void* weighted_suma_f32,   // [T] fp32
                                      const void* expert_ids_i32,      // [T, topk] int32
                                      const void* expert_wts_f32,      // [T, topk] fp32
                                      const void* w13_streams,         // slab base u32
                                      const Fitq2ExpertDesc* w13_desc, // [E]
                                      const void* w13_srow_f32,        // [E, 2*I] fp32
                                      const void* w13_osigns_u32,      // [E, ceil(2*I/32)] or nullptr
                                      const void* w2_sign_in_u32,      // [E, ceil(I/32)] u32
                                      uint32_t w2_rot_in,              // must be 128
                                      void* mid_bf16_tmp,              // [T*topk, I] bf16 or nullptr
                                      void* mid_a8_out,                // [T*topk, I] int8
                                      void* mid_scale_blk_out,         // [T*topk, I / 128] fp32
                                      void* mid_wsuma_out,             // [T*topk] fp32
                                      const Fitq2MoeParams& p,
                                      void* splitk_ws = nullptr,
                                      uint64_t splitk_ws_bytes = 0u,
                                      const Fitq2SharedMlpArgs* shared = nullptr);

// ---- Stage 2: ZERO-Atomic Fused `w2 + Canonical Scatter-Combine` (+ FITQ2 `shared_down_add`) ----
// Returns `true` iff launched; `false` => nothing launched (caller falls back cleanly).
// Always writes final `[T, H]` output to `y_out` (FP32 if `out_is_f32`, else BF16-RNE).
// When `shared != nullptr`, reads `shared->mid_bf16`, `shared->sg_f32`, `shared->down_*`, quantizes `mid_bf16`
// in-WG (`down_rot_in == 128`), and adds `sg[t] * shared_down[t, n]` LAST (`rt + sg * shared_down`).
bool launch_fitq2_moe_w2_comb_shared_dec(void* stream,
                                         const void* mid_a8,             // [T*topk, I] int8
                                         const void* mid_scale_blk_f32,  // [T*topk, I / 128] fp32
                                         const void* mid_wsuma_f32,      // [T*topk] fp32
                                         const void* expert_ids_i32,     // [T, topk] int32
                                         const void* w2_streams,         // slab base u32
                                         const Fitq2ExpertDesc* w2_desc, // [E]
                                         const void* w2_srow_f32,        // [E, H] fp32
                                         const void* w2_osigns_u32,      // [E, ceil(H/32)] or nullptr
                                         void* y_out,                    // [T, H] fp32 or bf16
                                         bool out_is_f32,
                                         const Fitq2MoeParams& p,
                                         void* scratch_ws = nullptr,
                                         uint64_t scratch_ws_bytes = 0u,
                                         const Fitq2SharedMlpArgs* shared = nullptr,
                                         bool skip_p2_sum = false,
                                         bool* out_skipped_p2 = nullptr);

} // namespace magneto::kernels
