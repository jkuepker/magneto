#pragma once

// core/kernels/fitq2_hs_v4.hpp — Pure-C++20 ABI for FITQ 2.0 HeadScreen v4 (argmax + exact top-16) and the
// single-pass INT8 WMMA `lm_head` (`gfx1201`). Implemented in `core/kernels/fitq2_hs_v4.hip` (IEEE-strict).
// ZERO `<hip/hip_runtime.h>` leakage.
//
// All results are bit-identical to the dense `launch_fitq2_dense_a8_simt` path (`rot_out == 1`, F32 output):
//   - argmax: ties -> lowest id.
//   - top-16: the EXACT 16 largest logits, descending, ties -> lowest id (v1 `top16_wmma` is approximate). Empty
//     slots (V_search < 16) are written as id 0 / -3.0e38f.
//   - lm_head: the full F32 `[M, N]` matrix.
//
// Every launcher returns false WITHOUT launching anything when its env gate is off or the shape is unsupported; the
// caller then runs the existing path. Gates are read once per process, so the launch sequence is HipGraph-invariant:
//   MAGNETO_FITQ2_HS_V4_SCREEN   default on  ("0" disables)
//   MAGNETO_FITQ2_HS_V4_TOP16    default on  ("0" disables)
//   MAGNETO_FITQ2_LM_HEAD_WMMA   default on  ("0" disables)
// All ranks of a TP = 2 run MUST use the same gate values.

#include "fitq2_head_screen.hpp"
#include "fitq2_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitq2HsV4MaxRows      = 16u;    // token rows per internal chunk
inline constexpr uint32_t kFitq2HsV4MaxK         = 2048u;  // screen: K must also be a multiple of 256
inline constexpr uint32_t kFitq2HsV4MaxBlocks    = 16u;    // screen: K / b_a8 (b_a8 a multiple of 128)
inline constexpr uint32_t kFitq2HsV4SeedCap      = 512u;   // max screen workgroups
inline constexpr uint32_t kFitq2HsV4SeedTiles    = 4u;     // argmax: exact seed tiles per token
inline constexpr uint32_t kFitq2HsV4TopSeedTiles = 8u;     // top-16: exact seed tiles per token
inline constexpr uint32_t kFitq2HsV4ResStride    = 128u;   // max exact-scan workgroups

// Byte offsets inside `ws_dev` (also used by tests). `nt = ceil(V_stride / 16)`.
struct Fitq2HsV4WsLayout {
    uint64_t a_gsum;      // i32 [16][64]   unscaled activation group sums
    uint64_t a_seg;       // f32 [16][8]
    uint64_t m_scal;      // f32 [3][16]
    uint64_t seed_list;   // u32 [16 * 8]
    uint64_t count;       // u32 [2]: [0] = seed list length, [1] = surviving tiles of the LAST chunk
    uint64_t res_bits;    // u32 [16][128]
    uint64_t res_uid;     // u32 [16][128]
    uint64_t seed_bits;   // u32 [16]
    uint64_t seed_uid;    // u32 [16]
    uint64_t thr_bits;    // u32 [16] pruning threshold (NaN = keep everything)
    uint64_t seed_exact;  // f32 [16][2048] top-16 seed logits
    uint64_t list;        // u32 [nt] surviving tiles
    uint64_t umax;        // f32 [16 * nt] (m * nt_search + tile)      -- overlaid by `exact` after compaction
    uint64_t blk_val;     // u32 [16][512]                             -- overlaid by `exact`
    uint64_t blk_id;      // u32 [16][512]                             -- overlaid by `exact`
    uint64_t exact;       // f32 [16][nt * 16] top-16 survivor logits  (same offset as `umax`)
    uint64_t total;
};

Fitq2HsV4WsLayout fitq2_hs_v4_ws_layout(uint32_t V_stride) noexcept;

// <= `fitq_plain8_hs_workspace_bytes(16, V_stride)` for V_stride >= 4096, so the v1 slab is reused.
uint64_t fitq2_hs_v4_workspace_bytes(uint32_t V_stride) noexcept;

bool fitq2_hs_v4_supported(uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K, uint32_t a8_block_size,
                           FitqStorageKind kind, Fitq2CodeType code) noexcept;

// -1 = env/default, 0 = off, 1 = on. Host-side only, between launches.
void fitq2_hs_v4_set_gates_for_test(int screen, int top16, int lm_head) noexcept;

// Screened exact argmax, any M >= 1. Writes `[M]` I32 ids in `[0, V_search)` and `[M]` exact F32 logits.
bool launch_fitq2_hs_v4_screen(void* stream,
                               const void* a_i8,            // [M, K] int8
                               const void* scale_blk_f32,   // [M, K / b_a8]
                               const void* wsuma_f32,       // [M]
                               const void* w_payload,       // Packed input_major or Plain8 [V_stride, K]
                               const void* s_row_f32,       // [V_stride]
                               FitqStorageKind kind,
                               Fitq2CodeType code,
                               float unit,
                               uint32_t a8_block_size,
                               const void* q4_data,         // from `launch_fitq2_hs_build`
                               const void* gscale_u8,
                               const void* beta_f16,
                               void* ws_dev,
                               void* out_ids_i32,
                               void* out_vals_f32,
                               uint32_t M,
                               uint32_t V_search,
                               uint32_t V_stride,
                               uint32_t K,
                               const FitqHsP2PSeed* p2p_seed = nullptr);

// Drop-in for `launch_fitq2_hs_v3_pipeline`'s argument list: M == 1 returns false (v1's 2-bit screen keeps it).
bool launch_fitq2_hs_v4_pipeline(void* stream,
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

// Exact top-16, 1 <= M <= 16. Argument list of `launch_fitq2_hs_top16_wmma` PLUS `beta_f16` (needed by the bound).
bool launch_fitq2_hs_v4_top16_pipeline(void* stream,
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
                                       const void* beta_f16,
                                       void* ws_dev,
                                       void* out_ids_i32,   // [M, 16]
                                       void* out_vals_f32,  // [M, 16]
                                       uint32_t M,
                                       uint32_t V_search,
                                       uint32_t V_stride,
                                       uint32_t K);

// Single-pass `[M, N]` F32 lm_head, 1 <= M <= 16. Requires `out_is_f32`, `rot_out == 1`, no split output,
// `N > 8192` (below that the SIMT reference may use Split-K, which has a different reduction order),
// `K <= 2048`, `K % 32 == 0`, Packed (`N % 16 == 0`) or Plain8.
bool launch_fitq2_lm_head_f32_wmma(void* stream,
                                   const void* a_i8,
                                   const void* scale_blk_f32,
                                   const void* weighted_suma_f32,
                                   const void* w_payload,
                                   const void* s_row_f32,
                                   void* y_out,
                                   const Fitq2DenseParams& p);

} // namespace magneto::kernels
