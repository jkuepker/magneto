#pragma once

// core/kernels/fitq2_head_screen.hpp — Pure-C++20 Host-Callable ABI for Exact 0-Bit-Diff FITQ 2.0 HeadScreen
// (Packed `fq0p5..fq6` AND Plain8 `lm_head`, block-128 dynamic A8, FP32 `s_row`, `rot_out == 1`)
// + 4-bit WMMA Top-16 Screen + TP=2 Cross-Rank P2P Seed Exchange (`gfx1201`).
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Implemented in `core/kernels/fitq2_head_screen.hip` (IEEE-strict, `PRIV=0, VSP=0, SSP=0`, LDS-only compute barriers).
//
// Exact reference (`k_fitq2_dense_a8_simt` with `rot_out == 1`, `out_is_f32 == true`, `N > 8192`):
//     acc_f32 = 0.0f
//     for b in 0 .. K/b_a8 - 1:
//         tot_b = sum_{k in blk b} int32(a_i8[m, k]) * int32(q[r, k])   (exact int32)
//         acc_f32 += scale_blk[m, b] * float(tot_b)                     (sequential FP32)
//     logit = (s_row_f32[r] * eff_unit) * (acc_f32 - centre * wsuma[m])
//
// Reuses `FitqPlain8HsTableSizes`, `FitqPlain8Hs2TableSizes`, `FitqHsP2PSeed`, `fitq_plain8_hs_table_sizes`,
// `fitq_plain8_hs2_table_sizes`, `fitq_plain8_hs_workspace_bytes`, `fitq_plain8_hs_argmax_supported`,
// `fitq_plain8_hs_top16_supported`, `fitq_hs_p2p_seed_p30_active`, and `fitq_df_argmax_p31_scope_active` from
// `core/kernels/fitq_head_screen.hpp` so `Qwen4Graph` shares the exact same table & workspace allocations!

#include "fitq_head_screen.hpp"
#include "magneto/fitq2.hpp"

#include <cstdint>

namespace magneto::kernels {

// Build 4-bit asymmetric group-32 screening table (`q4_out [V, K/2]`, `gscale_u8_out [V, K/32, 2]`,
// `beta_f16_out [V, 8]`) directly from a FITQ 2.0 `lm_head` (`Packed` `input_major [K/16, V/16, W]` or `Plain8 [V, K]`).
// If `q2_out != nullptr && beta2_f16_out != nullptr`, also builds the 2-bit group-32 table sharing `gscale_u8_out`.
void launch_fitq2_hs_build(void* stream,
                           const void* w_payload,
                           const void* s_row_f32,
                           FitqStorageKind kind,
                           Fitq2CodeType code,
                           void* q4_out,
                           void* gscale_u8_out,
                           void* beta_f16_out,
                           void* q2_out,
                           void* beta2_f16_out,
                           uint32_t V,
                           uint32_t K);

// Exact 0-bit-diff FITQ 2.0 HeadScreen pipeline (`M` token rows, searching rows `[0, V_search)` inside a weight
// matrix of `V_stride` rows — pass `V_search == V_stride == V` for full-shard search, or `V_search = v_limit <= V_stride`
// for rank-0 short-vocab DFlash2 head!). Writes `[M]` local I32 ids in `[0, V_search)` and `[M]` exact F32 logits.
// Supports optional 2-bit screen (`q2_data != nullptr && beta2_f16 != nullptr`, typically `M == 1`) and optional
// `TP=2` cross-rank P2P seed exchange (`p2p_seed != nullptr` when P30 or `FitqDfArgmaxP31Scope` is active).
// 100% HipGraph capture/replay safe (zero host syncs, fixed grids, device-side pruned fallback).
void launch_fitq2_hs_pipeline(void* stream,
                              const void* a_i8,              // [M, K] int8
                              const void* scale_blk_f32,     // [M, K / b_a8] fp32
                              const void* wsuma_f32,         // [M] fp32
                              const void* w_payload,         // input_major u32 (Packed) or [V_stride, K] u8 (Plain8)
                              const void* s_row_f32,         // [V_stride] fp32
                              FitqStorageKind kind,
                              Fitq2CodeType code,
                              float unit,
                              uint32_t a8_block_size,
                              const void* q4_data,
                              const void* gscale_u8,
                              const void* beta_f16,
                              void* ws_dev,
                              void* out_ids_i32,
                              void* out_vals_f32,
                              uint32_t M,
                              uint32_t V_search,
                              uint32_t V_stride,
                              uint32_t K,
                              const void* q2_data = nullptr,
                              const void* beta2_f16 = nullptr,
                              const FitqHsP2PSeed* p2p_seed = nullptr);

// 4-bit Top-16 approximate screen + exact FITQ 2.0 rescore of top-64 candidates into `[M, 16]` descending exact logits
// (ties -> lowest id). Supported for `1 <= M <= 16`, `K <= 2048`, `K % 128 == 0`, `16 <= V_search <= V_stride`.
void launch_fitq2_hs_top16_wmma(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* wsuma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                FitqStorageKind kind,
                                Fitq2CodeType code,
                                float unit,
                                uint32_t a8_block_size,
                                const void* q4_data,
                                const void* gscale_u8,
                                void* ws_dev,
                                void* out_ids_i32,
                                void* out_vals_f32,
                                uint32_t M,
                                uint32_t V_search,
                                uint32_t V_stride,
                                uint32_t K);

} // namespace magneto::kernels
