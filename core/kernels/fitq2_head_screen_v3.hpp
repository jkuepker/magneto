#pragma once

// core/kernels/fitq2_head_screen_v3.hpp — Pure-C++20 ABI for the FITQ 2.0 HeadScreen v3 (`gfx1201`).
// Implemented in `core/kernels/fitq2_head_screen_v3.hip` (IEEE-strict). ZERO `<hip/hip_runtime.h>` leakage.
//
// Exact 0-bit-diff per-row argmax (ties -> lowest id) of the FITQ 2.0 `lm_head` (`rot_out == 1`, F32), as a drop-in
// for `launch_fitq2_hs_pipeline` (same tables from `launch_fitq2_hs_build`, same workspace slab, same P2P seed
// protocol). Differences from v1, all in HBM traffic:
//   1. Seeds: v1 rescored one seed per screen block (~485 exact rows per token, each reading a 16-row weight tile,
//      ~24 KB at fq6 / K = 2048, i.e. ~93 MB at M = 8). v3 rescores 4 seed tiles per token.
//   2. Candidates: v1 kept per-row ids (cap 4096, overflow -> full fallback) and rescored each id by re-reading its
//      tile. v3 keeps one upper bound per (token, 16-row tile) and scores every surviving tile ONCE for all M tokens.
//      There is no candidate cap and no fallback launch.
//
// Every launcher returns false WITHOUT launching anything when its env gate is off or the shape is unsupported; the
// caller then runs v1. Gates are read once per process, so the launch sequence is HipGraph-invariant:
//   MAGNETO_FITQ2_HS_V3_WMMA     default on  ("0" disables)
//   MAGNETO_FITQ2_HS_V3_2BIT_M1  default off ("1" enables)
//   MAGNETO_FITQ2_HS_V3_FB       default on  ("0" disables the standalone exact scan)
// All ranks of a TP = 2 run MUST use the same gate values.

#include "fitq2_head_screen.hpp"

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitq2HsV3MaxRows   = 16u;    // token rows per internal chunk (any M is chunked)
inline constexpr uint32_t kFitq2HsV3MaxK      = 2048u;  // K must also be a multiple of 256
inline constexpr uint32_t kFitq2HsV3SeedCap   = 512u;   // max screen blocks
inline constexpr uint32_t kFitq2HsV3SeedTiles = 4u;     // exact seed tiles per token
inline constexpr uint32_t kFitq2HsV3ResStride = 128u;   // max exact-scan blocks

// Byte offsets inside `ws_dev` (also used by tests / telemetry). `nt = ceil(V_search / 16)`.
struct Fitq2HsV3WsLayout {
    uint64_t a_gsum;     // f32 [16][64]
    uint64_t a_seg;      // f32 [16][8]
    uint64_t m_scal;     // f32 [3][16]
    uint64_t umax;       // f32 [16 * nt], indexed m * nt + tile : upper bound of the tile's max logit
    uint64_t blk_val;    // u32 [16][512] screen block best approximate logit bits
    uint64_t blk_id;     // u32 [16][512]
    uint64_t seed_list;  // u32 [16 * 4] seed tile ids
    uint64_t list;       // u32 [nt] surviving tiles
    uint64_t count;      // u32 [2]: [0] = seed list length, [1] = surviving tile count of the LAST chunk
    uint64_t res_bits;   // u32 [16][128]
    uint64_t res_uid;    // u32 [16][128]
    uint64_t seed_bits;  // u32 [16] local exact seed
    uint64_t seed_uid;   // u32 [16]
    uint64_t thr_bits;   // u32 [16] pruning threshold (NaN = do not prune)
    uint64_t total;
};

Fitq2HsV3WsLayout fitq2_hs_v3_ws_layout(uint32_t V_stride) noexcept;

// Always <= `fitq_plain8_hs_workspace_bytes(16, V_stride)` for V_stride >= 4096, so the v1 slab is reused.
uint64_t fitq2_hs_v3_workspace_bytes(uint32_t V_stride) noexcept;

// Shape predicate shared by all launchers (independent of env gates).
bool fitq2_hs_v3_supported(uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K, uint32_t a8_block_size,
                           FitqStorageKind kind, Fitq2CodeType code) noexcept;

// -1 = env/default, 0 = off, 1 = on. Host-side only, between launches.
void fitq2_hs_v3_set_gates_for_test(int wmma, int twobit_m1, int fb) noexcept;

// Lever A: 4-bit WMMA screen + tile-pruned exact argmax. Writes `[M]` ids in `[0, V_search)` and `[M]` F32 logits.
bool launch_fitq2_hs_v3_screen_wmma(void* stream,
                                    const void* a_i8,            // [M, K] int8
                                    const void* scale_blk_f32,   // [M, K / b_a8]
                                    const void* wsuma_f32,       // [M]
                                    const void* w_payload,       // Packed input_major or Plain8 [V_stride, K]
                                    const void* s_row_f32,       // [V_stride]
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
                                    const FitqHsP2PSeed* p2p_seed = nullptr);

// Lever B: same pipeline over the 2-bit table (`q2` / `beta2` from `launch_fitq2_hs_build`), M == 1 only.
// The bound is SOUND but, on synthetic data, too loose to prune: see the integration brief before enabling.
bool launch_fitq2_hs_v3_screen_2bit_m1(void* stream,
                                       const void* a_i8,
                                       const void* scale_blk_f32,
                                       const void* wsuma_f32,
                                       const void* w_payload,
                                       const void* s_row_f32,
                                       FitqStorageKind kind,
                                       Fitq2CodeType code,
                                       float unit,
                                       uint32_t a8_block_size,
                                       const void* q2_data,
                                       const void* gscale_u8,
                                       const void* beta2_f16,
                                       void* ws_dev,
                                       void* out_ids_i32,
                                       void* out_vals_f32,
                                       uint32_t M,
                                       uint32_t V_search,
                                       uint32_t V_stride,
                                       uint32_t K,
                                       const FitqHsP2PSeed* p2p_seed = nullptr);

// Lever C: unscreened exact argmax (one pass over every 16-row tile, shared by up to 16 tokens).
bool launch_fitq2_hs_v3_fallback(void* stream,
                                 const void* a_i8,
                                 const void* scale_blk_f32,
                                 const void* wsuma_f32,
                                 const void* w_payload,
                                 const void* s_row_f32,
                                 FitqStorageKind kind,
                                 Fitq2CodeType code,
                                 float unit,
                                 uint32_t a8_block_size,
                                 void* ws_dev,
                                 void* out_ids_i32,
                                 void* out_vals_f32,
                                 uint32_t M,
                                 uint32_t V_search,
                                 uint32_t V_stride,
                                 uint32_t K);

// One-call wiring with the argument list of `launch_fitq2_hs_pipeline`: M == 1 with 2-bit tables and the 2-bit gate
// on -> Lever B; else M >= 2 -> Lever A; else (M == 1, or gated off / unsupported) returns false.
bool launch_fitq2_hs_v3_pipeline(void* stream,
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

} // namespace magneto::kernels
