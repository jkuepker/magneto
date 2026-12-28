#pragma once

// core/kernels/fitq2_moe_fp8_wmma.hpp — FITQ 2.0 routed-MoE prefill. Pure C++20: ZERO `<hip/hip_runtime.h>`.
//
// Two independent paths:
//   - INT8 v2 (`*_i8_*`, default on): the arithmetic of `fitq2_wmma.hip`, restructured for speed.
//   - FP8 (`*_fp8_*`, opt-in): `v_wmma_f32_16x16x16_fp8_fp8`, FP32 accumulate. Described below.
//
// The FP8 path is APPROXIMATE relative to `fitq2_wmma.hip` (INT8 WMMA):
//   - E4M3 keeps 4 significant bits. Activations are rounded once (direct BF16 -> FP8) or twice (via INT8).
//   - Decoded centred weights `q - centre` are rounded too: centres are half-integers (up to 120), so only
//     `|q - centre| < 8` is exact.
// Callers must A/B it (throughput and KL21) and must not use it for batch sizes that have to match SIMT decode
// (`T = 0` greedy parity): wire it for large prefill chunks only.
//
// Data layout:
//   - `a_fp8 [T, H]` E4M3 bytes + `row_scale [T]` fp32: `a_rot[t, k] = row_scale[t] * e4m3(a_fp8[t, k])`.
//     E4M3 is a floating format, so one scale per row is enough; there is no per-block accumulator flush in `w13`.
//   - `mid_fp8 [P, I]` + `mid_scale_blk [P, I / 128]`: one scale per 128 columns (the `w13` epilogue works
//     on one 128-column block at a time).
//   - `P = T * topk` sorted pairs from `launch_fitq_moe_group_prep` (`exp_off`, `src_pair`).
//
// Shape requirements: `H % 128 == 0`, `I % 128 == 0`, `I <= 4096`, `rot_in(w2) in {1, 128}`,
// `rot_out in {1, 2, .., 128}`. Launchers return `false` (nothing launched) when a requirement is not met.

#include "fitq2_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// `MAGNETO_FITQ2_MOE_FP8_PF` (default off; "1" enables). Read once per process.
bool fitq2_moe_fp8_pf_enabled();
// `MAGNETO_FITQ2_MOE_FP8_W2_ATOMIC` (default off; "1" enables). Read once per process. Atomic FP32 accumulation
// order is not deterministic across runs.
bool fitq2_moe_fp8_w2_atomic_enabled();

// Shape check for the whole `w13` + `w2` pair (no environment gate).
bool fitq2_moe_fp8_pf_eligible(const Fitq2MoeParams& w13, const Fitq2MoeParams& w2);

// Direct BF16 -> FP8: `sign_in` + block-128 WHT (`rot_in == 128`) or identity (`rot_in == 1`), then one E4M3
// rounding per element. Non-finite inputs are zeroed. `K % 128 == 0`, `K <= 4096`.
bool launch_fitq2_rotate_quant_fp8_b128(void* stream,
                                        const void* x_bf16,        // [M, K]
                                        const void* sign_in_u32,   // [ceil(K / 32)], nullptr if rot_in == 1
                                        void* a_fp8_out,           // [M, K] u8
                                        void* row_scale_f32_out,   // [M]
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t rot_in);

// Converts already rotated block-128 INT8 activations (shared with the SIMT / shared-expert paths) to FP8.
// `K % 128 == 0`, `K <= 4096`; `scale_blk_f32` must use a block width of exactly 128.
bool launch_fitq2_a8_to_fp8_b128(void* stream,
                                 const void* a_i8,           // [M, K]
                                 const void* scale_blk_f32,  // [M, K / 128]
                                 void* a_fp8_out,            // [M, K] u8
                                 void* row_scale_f32_out,    // [M]
                                 uint32_t M,
                                 uint32_t K);

// `gate` + `up` -> `R_out^-1` -> activation (weights baked in) -> `w2` `R_in` -> `mid_fp8` + `mid_scale_blk`.
// Gathers activations through `src_pair`. Builds the `BM = 64` tile list in `tile_ws` unless `p.reuse_tiles`.
// `tile_ws` needs `fitq_moe_tile_ws_bytes(P, E)` bytes. `p.a8_block_size` is not used.
bool launch_fitq2_moe_w13_fp8_wmma(void* stream,
                                   const void* a_fp8,                // [T, H] u8, unsorted
                                   const void* row_scale_f32,        // [T]
                                   const void* wts_f32,              // [P] unsorted pair weights
                                   const void* src_pair_i32,         // [P] sorted slot -> pair
                                   const void* exp_off_i32,          // [E + 1]
                                   const void* w13_streams,          // slab base u32
                                   const Fitq2ExpertDesc* w13_desc,  // [E]
                                   const void* w13_srow_f32,         // [E, 2 * I]
                                   const void* w13_osigns_u32,       // [E, ceil(2 * I / 32)] or nullptr
                                   const void* w2_sign_in_u32,       // [E, I / 32] or nullptr (rot_in == 1)
                                   uint32_t w2_rot_in,
                                   void* tile_ws,
                                   void* mid_fp8_out,                // [P, I] u8
                                   void* mid_scale_blk_out,          // [P, I / 128] fp32
                                   uint32_t P,
                                   uint32_t T,
                                   const Fitq2MoeParams& p);

// `w2` -> `R_out^-1`, with one of two outputs:
//   - `atomic_combine == false`: writes `y_pair_bf16 [P, H]`; follow with `launch_fitq_moe_scatter_combine_bf16`.
//   - `atomic_combine == true`: adds each pair's FP32 row into `rt_f32 [T, H]` (`y_pair_bf16` unused). Requires
//     `src_pair_i32`, `rt_f32` and `p.topk != 0`. With `dst_pre_seeded == false` the launcher zeroes `rt_f32` first.
// `p.reuse_tiles` must be true only when `tile_ws` still holds the list built by `launch_fitq2_moe_w13_fp8_wmma`
// for the same `P`, `exp_off` and `E`.
bool launch_fitq2_moe_w2_fp8_wmma(void* stream,
                                  const void* mid_fp8,              // [P, I] u8
                                  const void* mid_scale_blk_f32,    // [P, I / 128]
                                  const void* exp_off_i32,          // [E + 1]
                                  const void* w2_streams,           // slab base u32
                                  const Fitq2ExpertDesc* w2_desc,   // [E]
                                  const void* w2_srow_f32,          // [E, H]
                                  const void* w2_osigns_u32,        // [E, ceil(H / 32)] or nullptr
                                  void* tile_ws,
                                  void* y_pair_bf16_out,
                                  bool atomic_combine,
                                  const void* src_pair_i32,
                                  void* rt_f32,
                                  bool dst_pre_seeded,
                                  uint32_t P,
                                  uint32_t T,
                                  const Fitq2MoeParams& p);

// ----------------------------------------------------------------------------------------------------------
// INT8 v2. Buffers and layouts are those of `launch_fitq2_moe_w13_het_a8_wmma_gather` / `..._w2_het_a8_wmma`.
// Requirements: `a8_block_size == 128`, `H` and `I` multiples of 128 and at most 2048, `rot_in(w2) == 128`,
// `rot_out in {1, 2, .., 128}`. Launchers return `false` (nothing launched) otherwise.
// ----------------------------------------------------------------------------------------------------------

// `MAGNETO_FITQ2_MOE_I8_PF_V2` (default on; "0" disables). Read once per process.
bool fitq2_moe_i8_pf_v2_enabled();
// `MAGNETO_FITQ2_MOE_I8_W2_ATOMIC` (default off; "1" enables). Read once per process.
bool fitq2_moe_i8_w2_atomic_enabled();
bool fitq2_moe_i8_pf_v2_eligible(const Fitq2MoeParams& w13, const Fitq2MoeParams& w2);

// Same arguments as `launch_fitq2_moe_w13_het_a8_wmma_gather`. `mid_bf16_tmp` only holds `[P, I / 128]` fp32
// partial sums (unused when `I == 128`). Builds a `BM = 64` tile list unless `p.reuse_tiles`.
bool launch_fitq2_moe_w13_i8_pf_v2(void* stream,
                                   const void* a_i8,                 // [T, H] unsorted
                                   const void* scale_blk_f32,        // [T, H / 128]
                                   const void* wsuma_f32,            // [T]
                                   const void* wts_f32,              // [P] unsorted
                                   const void* src_pair_i32,         // [P] sorted slot -> pair
                                   const void* exp_off_i32,          // [E + 1]
                                   const void* w13_streams,
                                   const Fitq2ExpertDesc* w13_desc,  // [E]
                                   const void* w13_srow_f32,         // [E, 2 * I]
                                   const void* w13_osigns_u32,       // [E, ceil(2 * I / 32)] or nullptr
                                   const void* w2_sign_in_u32,       // [E, I / 32]
                                   uint32_t w2_rot_in,
                                   void* tile_ws,
                                   void* mid_bf16_tmp,
                                   void* mid_a8_out,                 // [P, I]
                                   void* mid_scale_blk_out,          // [P, I / 128]
                                   void* mid_wsuma_out,              // [P]
                                   uint32_t P,
                                   uint32_t T,
                                   const Fitq2MoeParams& p);

// Output modes and `p.reuse_tiles` as for `launch_fitq2_moe_w2_fp8_wmma`. Atomic mode adds the same
// BF16-rounded rows that `scatter_combine` sums, in a run-dependent order.
bool launch_fitq2_moe_w2_i8_pf_v2(void* stream,
                                  const void* mid_a8,               // [P, I]
                                  const void* mid_scale_blk_f32,    // [P, I / 128]
                                  const void* mid_wsuma_f32,        // [P]
                                  const void* exp_off_i32,          // [E + 1]
                                  const void* w2_streams,
                                  const Fitq2ExpertDesc* w2_desc,   // [E]
                                  const void* w2_srow_f32,          // [E, H]
                                  const void* w2_osigns_u32,        // [E, ceil(H / 32)] or nullptr
                                  void* tile_ws,
                                  void* y_pair_bf16_out,            // [P, H]
                                  bool atomic_combine,
                                  const void* src_pair_i32,
                                  void* rt_f32,                     // [T, H]
                                  bool dst_pre_seeded,
                                  uint32_t P,
                                  uint32_t T,
                                  const Fitq2MoeParams& p);

}  // namespace magneto::kernels
