#pragma once

// kernels/fitq_head_screen.hpp — Pure-C++20 Host-Callable ABI for Exact 0-Bit-Diff FITQ Plain8 HeadScreen v2
// & Fused Plain8 Coalesced Argmax (`gfx1201`). Implemented in `core/kernels/fitq_head_screen.hip`.
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
//
// HeadScreen v2 = 2-pass top-1-seeded streaming exact screen (no LDS sort, no top-64 merge):
//   build   : asymmetric 4-bit group-32 table  (per group `[lo, span]` u8 pair, 8 per-row segment error norms, FP16)
//   prep_a  : per token row group sums, 8 segment L2 norms (rounded up), L1, rounding slack
//   pass 1  : stream the table ONCE, per row r and token m compute a rigorous upper bound `u_r >= exact_logit_r`
//             (Cauchy-Schwarz per segment + FP32 rounding slop) and the best approximate row (seed) per block
//   seeds   : the per-block seeds are rescored EXACTLY -> `seed_best` (a true lower bound of the row maximum)
//   pass 2  : every row with `!(u_r < seed_best)` becomes a candidate (cap 2048), rescored EXACTLY
//   fallback: rows whose candidate list overflows (or with invalid `amax`) take an exact device-side vocabulary
//             argmax; every kernel early-exits when no row needs it (zero host syncs, HipGraph-safe).
//             [P17-W1] On overflow the fallback is PRUNED with the screen's own bounds: rows with `u_r < seed_best`
//             (the very filter predicate, so still exact / 0-bit-diff) are skipped without reading their Plain8 row;
//             only a row with no valid seed (invalid `amax`, no screen table) scans the whole vocabulary. A shard whose
//             maximum sits in the bulk of the logit distribution (TP=2 rank 1) overflows the 2048 candidate cap on
//             most calls; it now costs one `u` scan + the surviving rows instead of the full shard.
//
// Contract (all launchers are 100% HipGraph-safe: ZERO host syncs, fixed grids, device-side fallback):
//   * `launch_fitq_plain8_hs_build` quantizes a Plain8 `[V, K]` unembed (`p8_u8`) into the 4-bit group-32
//     screening table: `q4_data` (`V * K/2` B, interleaved nibbles), `gscale_u8` (`V * K/32` x 2 B `[lo, span]`) and
//     `beta_f16` (`V * 8` x FP16 segment error norms, rounded up). `s_row_f16` is accepted for ABI stability.
//   * `launch_fitq_plain8_hs_pipeline` returns the argmax of the EXACT Plain8 logits
//     (`k_fitq_plain8_coalesced<true>` formula, lowest-id tie-break, NaN never wins) for `M` rows
//     bit-for-bit: rows that cannot be certified by the screen are resolved by an exact on-device fallback.
//     Unsupported shapes (`K % 32 != 0`, `K > kFitqPlain8HsMaxK`, missing table) run the exact fallback directly.
//   * `launch_fitq_plain8_coalesced_argmax` is the exact fused `M == 1` Plain8 GEMV + argmax (no screen table).

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitqPlain8HsMaxRows = 16u;
inline constexpr uint32_t kFitqPlain8HsTopK    = 64u;
// Largest `K` handled by the screen path (larger `K` runs the exact fallback over the full vocabulary).
inline constexpr uint32_t kFitqPlain8HsMaxK    = 8192u;

struct FitqPlain8HsTableSizes {
    uint64_t q4_bytes     = 0; // V * (K / 2), 256 B aligned
    uint64_t gscale_bytes = 0; // V * (K / 32) * 2 (`[lo, span]` u8 pair per group), 256 B aligned
    uint64_t beta_bytes   = 0; // V * 8 * sizeof(uint16_t) (8 FP16 segment error norms per row), 256 B aligned
    uint64_t total_bytes  = 0; // sum of 256-B-aligned slices if packed into one slab
};

struct FitqPlain8Hs2TableSizes {
    uint64_t q2_bytes    = 0; // V * (K / 4), 256 B aligned (shares `gscale_u8` from 4-bit build)
    uint64_t beta_bytes  = 0; // V * 8 * sizeof(uint16_t), 256 B aligned
    uint64_t total_bytes = 0;
};

FitqPlain8HsTableSizes fitq_plain8_hs_table_sizes(uint32_t V, uint32_t K) noexcept;
FitqPlain8Hs2TableSizes fitq_plain8_hs2_table_sizes(uint32_t V, uint32_t K) noexcept;
uint64_t fitq_plain8_hs_table_bytes(uint32_t V, uint32_t K) noexcept;
// Pipeline workspace for up to `M` token rows per chunk (`M` is clamped to `[1, kFitqPlain8HsMaxRows]`; larger `M`
// runs in chunks of 16 rows that reuse the same workspace) and vocabulary size `V` (`V == 0` -> 262144).
// The caller MUST pass the same `V` (and an `M` >= its largest chunk) to `launch_fitq_plain8_hs_pipeline`.
uint64_t fitq_plain8_hs_workspace_bytes(uint32_t M = kFitqPlain8HsMaxRows, uint32_t V = 0u) noexcept;
// Fixed workspace of the fused argmax (argument ignored); always `<= fitq_plain8_hs_workspace_bytes()`.
uint64_t fitq_plain8_argmax_workspace_bytes(uint32_t N = 0u) noexcept;

void launch_fitq_plain8_hs_build(void* stream,
                                 const void* p8_u8,
                                 const void* s_row_f16,
                                 void* q4_out,
                                 void* gscale_u8_out,
                                 void* beta_f16_out,
                                 uint32_t V,
                                 uint32_t K);

// Build 2-bit group-32 table sharing `gscale_u8` (`[lo, span]` per group) with the 4-bit table.
void launch_fitq_plain8_hs2_build(void* stream,
                                  const void* p8_u8,
                                  const void* gscale_u8,
                                  void* q2_out,
                                  void* beta2_f16_out,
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
                                    const void* beta_f16,
                                    void* ws_dev,
                                    void* out_ids_i32,
                                    void* out_vals_f32,
                                    uint32_t M,
                                    uint32_t V,
                                    uint32_t K,
                                    const void* q2_data = nullptr,
                                    const void* beta2_f16 = nullptr);

// 4-bit WMMA Top-16 approximate screen + exact Plain8 rescore of top-64 candidates into `[M, 16]`
// descending exact logits (ties -> lowest id). Supported for `1 <= M <= 16`, `K <= 2048`, `K % 128 == 0`, `V >= 16`.
bool fitq_plain8_hs_top16_supported(uint32_t M, uint32_t V, uint32_t K) noexcept;
void launch_fitq_plain8_hs_top16_wmma(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* p8_u8,
                                      const void* s_row_f16,
                                      const void* q4_data,
                                      const void* gscale_u8,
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
