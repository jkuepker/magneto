#pragma once

// kernels/fitq_head_screen.hpp — Pure-C++20 Host-Callable ABI for Exact 0-Bit-Diff FITQ Plain8 HeadScreen
// & Fused Plain8 Coalesced Argmax (`gfx1201`).
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
//
// Contract (all launchers are 100% HipGraph-safe: ZERO host syncs, fixed grids, device-side fallback):
//   * `launch_fitq_plain8_hs_build` quantizes a Plain8 `[V, K]` unembed (`p8_u8`, `s_row_f16`) into a 4-bit
//     group-32 screening table (`q4_data`, `gscale_u8`) + rigorous per-row error bound `beta_f32`.
//   * `launch_fitq_plain8_hs_pipeline` returns the argmax of the EXACT Plain8 logits
//     (`k_fitq_plain8_coalesced<true>` formula, lowest-id tie-break, NaN never wins) for `M` rows
//     bit-for-bit: rows that cannot be certified by the screen are resolved by an exact on-device fallback.
//   * `launch_fitq_plain8_coalesced_argmax` is the exact fused `M == 1` Plain8 GEMV + argmax (no screen table).

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitqPlain8HsMaxRows = 16u;
inline constexpr uint32_t kFitqPlain8HsTopK    = 64u;
// Largest `K` handled by the screen path (larger `K` runs the exact fallback over the full vocabulary).
inline constexpr uint32_t kFitqPlain8HsMaxK    = 8192u;

struct FitqPlain8HsTableSizes {
    uint64_t q4_bytes     = 0; // V * (K / 2), 256 B aligned
    uint64_t gscale_bytes = 0; // V * (K / 32), 256 B aligned
    uint64_t beta_bytes   = 0; // V * sizeof(float), 256 B aligned
    uint64_t total_bytes  = 0; // sum of 256-B-aligned slices if packed into one slab
};

FitqPlain8HsTableSizes fitq_plain8_hs_table_sizes(uint32_t V, uint32_t K) noexcept;
uint64_t fitq_plain8_hs_table_bytes(uint32_t V, uint32_t K) noexcept;
// Fixed upper bound valid for ALL `M in [1..16]`, any `V`, and `K <= kFitqPlain8HsMaxK` (arguments ignored).
uint64_t fitq_plain8_hs_workspace_bytes(uint32_t M = kFitqPlain8HsMaxRows, uint32_t V = 0u) noexcept;
// Fixed workspace of the fused argmax (argument ignored); always `<= fitq_plain8_hs_workspace_bytes()`.
uint64_t fitq_plain8_argmax_workspace_bytes(uint32_t N = 0u) noexcept;

void launch_fitq_plain8_hs_build(void* stream,
                                 const void* p8_u8,
                                 const void* s_row_f16,
                                 void* q4_out,
                                 void* gscale_u8_out,
                                 void* beta_f32_out,
                                 uint32_t V,
                                 uint32_t K);

void launch_fitq_plain8_hs_pipeline(void* stream,
                                    const void* a_i8,
                                    const void* amax_f32,
                                    const void* sum_a_i32,
                                    const void* p8_u8,
                                    const void* s_row_f16,
                                    const void* q4_data,
                                    const void* gscale_u8,
                                    const void* beta_f32,
                                    void* ws_dev,
                                    void* out_ids_i32,
                                    void* out_vals_f32,
                                    uint32_t M,
                                    uint32_t V,
                                    uint32_t K);

void launch_fitq_plain8_coalesced_argmax(void* stream,
                                         const void* a_i8,
                                         const void* amax_f32,
                                         const void* sum_a_i32,
                                         const void* p8_u8,
                                         const void* s_row_f16,
                                         void* ws_dev,
                                         void* out_id_i32,
                                         void* out_val_f32,
                                         uint32_t N,
                                         uint32_t K);

} // namespace magneto::kernels
