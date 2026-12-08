#pragma once

// kernels/fitq_wmma_tiles.hpp — Pure-C++20 Host-Callable Tile-Indexed Single-Launch Heterogeneous FITQ MoE WMMA
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Implemented in `kernels/fitq_wmma.hip`.
//
// Instead of launching a `(gx, gy, num_experts)` grid in which every empty (expert, row-tile) block still
// has to be dispatched, a single-block `k_fitq_moe_build_tiles` kernel compacts the non-empty (expert, row-tile)
// pairs from `off_i32 [E + 1]` into `tile_ws`, and the GEMM kernels launch a dense `(gx, max_tiles)` grid in which
// only the (at most a handful of) padding blocks early-exit on `blockIdx.y >= num_tiles`.
//
// Tile descriptor encoding: `td = (expert << 16) | row_offset_in_expert` (`expert < 65536`,
// `row_offset_in_expert < 65536`). A token selects each expert at most once (distinct top-k), so any single
// expert receives at most `T <= max_batched_tokens (<= 16384)` rows and the encoding is lossless.
//
// `tile_ws` is a device scratch of `fitq_moe_tile_ws_bytes(total_pairs, num_experts)` bytes (256-byte aligned base):
//   - [0 .. 256):                                        uint32_t num_tiles (at offset 0)
//   - [256 .. 256 + 4 * (total_pairs + num_experts)):    uint32_t tile_desc[]
// Both launchers are stream-ordered and rebuild the tile table themselves (~1.5 us single-block scan), so the
// SAME `tile_ws` buffer may be passed to `w13_tiled` and `w2_tiled` back-to-back on one stream.

#include "fitq_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// Test hook for the Phase 7B opt gates (read on the host at launch => HipGraph safe). `which`: 0 = BM64 tiled MoE
// 2-stage weight prefetch (`MAGNETO_FITQ_BM64_OPT`), 1 = dense 1x8 K-loop prefetch (`MAGNETO_FITQ_1X8_OPT`),
// 2 = bm16 tiled w13 WMMA K-loop prefetch (`MAGNETO_FITQ_BM16_OPT`). `mode`: -1 = env (default ON), 0 = baseline, 1 = opt.
void fitq_set_wmma_opt_override_for_test(int which, int mode);

// Workspace byte size for the tile-indexed single-launch heterogeneous FITQ MoE WMMA path.
uint64_t fitq_moe_tile_ws_bytes(uint32_t total_pairs, uint32_t num_experts);

void launch_fitq_moe_w13_het_a8_wmma_tiled(void* stream,
                                           const void* a_sorted_i8,
                                           const void* amax_sorted_f32,
                                           const void* suma_sorted_i32,
                                           const void* wts_sorted_f32,
                                           const void* off_i32,
                                           const void* w13_slab_u32,
                                           const FitqExpertDesc* w13_descs_dev,
                                           const void* w13_srow_f16,
                                           const void* w13_osigns_u32,
                                           const void* w2_sign_in_u32,
                                           uint32_t w2_rot_in,
                                           void* tile_ws,
                                           void* mid_bf16_tmp,
                                           void* mid_a8_out,
                                           void* mid_amax_out,
                                           void* mid_suma_out,
                                           uint32_t total_pairs,
                                           uint32_t max_rows_per_expert,
                                           const FitqMoeParams& p);

void launch_fitq_moe_w2_het_a8_wmma_tiled(void* stream,
                                          const void* mid_a8,
                                          const void* mid_amax,
                                          const void* mid_suma,
                                          const void* off_i32,
                                          const void* w2_slab_u32,
                                          const FitqExpertDesc* w2_descs_dev,
                                          const void* w2_srow_f16,
                                          const void* w2_osigns_u32,
                                          void* tile_ws,
                                          void* y_pair_bf16_out,
                                          uint32_t total_pairs,
                                          uint32_t max_rows_per_expert,
                                          const FitqMoeParams& p);

// Direct-atomic FP32 variant of `w2` (`out_f32 [T, H]` must be zeroed by caller; skips `ypair` + scatter_combine).
void launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(void* stream,
                                                 const void* mid_a8,
                                                 const void* mid_amax,
                                                 const void* mid_suma,
                                                 const void* off_i32,
                                                 const void* w2_slab_u32,
                                                 const FitqExpertDesc* w2_descs_dev,
                                                 const void* w2_srow_f16,
                                                 const void* w2_osigns_u32,
                                                 const void* src_pair_i32,
                                                 void* tile_ws,
                                                 void* out_f32,
                                                 uint32_t total_pairs,
                                                 uint32_t max_rows_per_expert,
                                                 const FitqMoeParams& p);

} // namespace magneto::kernels
