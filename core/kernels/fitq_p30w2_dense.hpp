#pragma once

// kernels/fitq_p30w2_dense.hpp — Pure-C++20 Host-Callable Phase 30 Wave 2 Plain8 Dense FITQ Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU. Implemented in
// `kernels/fitq_p30w2_dense.hip` (its own TU, IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`: the file name does not
// match the `(attn_prefill|_wmma|wmma_)` fast-math rule of `cmake/HipR9700.cmake`). Exact int32
// `v_wmma_i32_16x16x16_iu8` mainloops, LDS-only `s_wait_dscnt 0; s_barrier` barriers, ZERO global atomics / fences
// (=> `global_inv = 0`), zero runtime allocations, zero scratch => HipGraph capture / replay safe.
//
// Both launchers are DROP-IN replacements (identical argument lists) that self-dispatch: when a gate is OFF or the shape /
// pointers are not eligible they call the launcher they replace verbatim, so a call site can be swapped unconditionally.
// Gates are read ONCE from the environment on the host (test overrides aside) and only select which kernel / grid is
// launched. Outputs are 0-bit-diff vs `launch_fitq_dense_a8_wmma` / `launch_fitq_dense_a8_simt` (Plain8): the int32 dot
// products are exact (wrapping int32 sums are order-free, the WMMA K-permutation is applied identically to A and B) and
// the FP32 epilogue is the verbatim IEEE expression sequence
//     tok_s = (amax / 127.0f) * 1.0f * (1.0f / 256.0f);  bias = float(128 * 256) * float(suma)
//     v     = (256.0f * float(acc) - bias) * tok_s * s_row        -> R_out^{-1} (wave32 WHT, 1 / sqrtf(rot_out))
//           -> * out_sign (rot_out > 1) -> F32 or BF16-RNE (`out_stride`, `split2` = `y_out2` + `split_n`).
// Every output row depends only on its own token => `rows_exact` (M = 1 == M = 2..16).
//
// 1. `MAGNETO_FITQ_P8_DEC_NOSK_P30W2` (default ON, `"0"` = off): Plain8 decode / verify (`1 <= M <= 16`) WITHOUT
//    Split-K. One workgroup owns BN output columns and the WHOLE K range: its waves split K (interleaved 64-byte K chunks)
//    and the int32 partials are reduced in LDS (`ds_add_u32`, 16 x BN x 4 B), then the fused epilogue runs from LDS.
//    No `partial_i32` VRAM round trip, no ticket counters, no release fences, a single launch.
//      - `rot_out == 1`: BN = 32 (2 N-tiles per wave), 8 K-waves, 256 threads, 2.25 KiB LDS.
//      - `rot_out  > 1`: BN = 128 (the WHT spans the 128-column group), 4 N-waves x 4 K-waves = 512 threads, 8.25 KiB LDS;
//        eligible only when `ceil(N / 128) >= fitq_p8_dec_nosk_p30w2_rot_min_groups()` (default 32; fewer column groups =>
//        the fused Split-K keeps more CUs busy).
//    A rows `>= M` are never loaded (no 16-row padding traffic), only rows `< M` are reduced / written.
//    Eligible iff (`fitq_p8_dec_nosk_p30w2_eligible`): gate ON, Plain8, `1 <= M <= 16`, `K % 64 == 0`, `64 <= K`,
//    `1 <= N <= kFitqP30w2DecMaxN`, `rot_out` a power of two in [1, 128] (+ the group threshold above). The launchers
//    additionally require 16-byte aligned `a_i8` / `w_payload` and `out_signs != nullptr` when `rot_out > 1`.
// 2. `MAGNETO_FITQ_P8_PF_GEMM_P30W2` (default ON, `"0"` = off): Plain8 prefill (`M >= 65`) INT8 WMMA GEMM.
//    BM in {64, 128} (host-selected for CU fill) x BN = 128 x BK = 64, 256 threads as a 2 (M) x 4 (N) wave grid: every wave
//    owns a (BM / 2) x 32 sub-tile (BM = 128: 4 x 2 accumulator tiles = 64 VGPRs), so each LDS A fragment feeds 2 WMMAs and
//    each register B fragment feeds BM / 32 WMMAs (`k_fitq_dense_a8_wmma_1x8_p24`: 1 WMMA per A fragment => 2x the A-LDS
//    traffic). Double-buffered A tiles in LDS (stride 80 B, conflict-free), 2-chunk-deep `uint4` B register ring (zero
//    weight LDS), 1-chunk-ahead A register prefetch, one LDS barrier per BK chunk, L2-swizzled 1D grid padded by
//    `avoid_2048_wave_stall`. Epilogue: 4 (BM = 128) / 2 (BM = 64) LDS-staged 32-row strips => full 128-column rows
//    (`rot_out` 1..128 WHT in registers, out signs, `split2`, `out_stride`, 256-byte BF16 / 512-byte F32 row stores).
//    Eligible iff (`fitq_p8_pf_gemm_p30w2_eligible`): gate ON, Plain8, `M >= 65`, `K % 64 == 0`, `64 <= K`, `N >= 1`,
//    `rot_out` a power of two in [1, 128]. Launchers additionally require 16-byte aligned `a_i8` / `w_payload` and
//    `out_signs != nullptr` when `rot_out > 1`.
//
// Fallback chain of `launch_fitq_dense_p8_p30w2`: P30W2 decode -> P30W2 prefill -> `launch_fitq_dense_p8_r128_pf_p30`
// (itself a drop-in that ends in `launch_fitq_dense_a8_wmma`). `launch_fitq_dense_a8_simt_p30w2`: P30W2 decode ->
// `launch_fitq_dense_a8_simt`.

#include "fitq_launchers.hpp"
#include "fitq_wmma_p30.hpp"

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitqP30w2DecMaxM          = 16u;
inline constexpr uint32_t kFitqP30w2DecMaxN          = 16384u; // larger N (lm_head vocab slices) keeps its own GEMV
// rot_out > 1 needs >= this many 128-column groups (= WGs); below it the fused Split-K (more WGs) keeps the CUs busy.
// Default 32 (N >= 4096); `MAGNETO_FITQ_P8_DEC_NOSK_P30W2_ROT_MIN_GROUPS` (decimal, 0 / unparsable = default).
inline constexpr uint32_t kFitqP30w2DecRotMinGroupsDefault = 32u;
inline constexpr uint32_t kFitqP30w2PfMinM                 = 65u;

// ---- gates (`*_enabled()` = test override if >= 0, else the cached env value; env exactly "0" disables) ----
bool fitq_p8_dec_nosk_p30w2_enabled() noexcept; // MAGNETO_FITQ_P8_DEC_NOSK_P30W2 (default ON)
bool fitq_p8_pf_gemm_p30w2_enabled() noexcept;  // MAGNETO_FITQ_P8_PF_GEMM_P30W2  (default ON)

// Test overrides: -1 = cached env, 0 = force OFF, 1 = force ON (tests MUST restore -1).
void fitq_set_p8_dec_nosk_p30w2_override_for_test(int mode);
void fitq_set_p8_pf_gemm_p30w2_override_for_test(int mode);
// Prefill BM override: 0 = automatic (default), 64 or 128 = force that tile height (any other value = automatic).
void fitq_set_p8_pf_gemm_p30w2_bm_override_for_test(int bm);
// Effective decode `rot_out > 1` column-group threshold (test override if > 0, else the cached env / default value).
uint32_t fitq_p8_dec_nosk_p30w2_rot_min_groups() noexcept;
// Test override: <= 0 = cached env / default, > 0 = that threshold (tests MUST restore 0).
void fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(int groups);

// Host shape / gate predicates (pointer alignment and `out_signs` are checked by the launchers).
bool fitq_p8_dec_nosk_p30w2_eligible(const FitqDenseParams& p) noexcept;
bool fitq_p8_pf_gemm_p30w2_eligible(const FitqDenseParams& p) noexcept;

// Host-side launch counters (incremented once per P30W2 kernel launch at enqueue / capture time; fallbacks never count).
struct FitqP30w2Counters {
    uint64_t dec     = 0u; // decode no-Split-K launches (both variants)
    uint64_t dec_rot = 0u; //   ... of which the BN = 128 `rot_out > 1` variant
    uint64_t pf      = 0u; // prefill GEMM launches (both tile heights)
    uint64_t pf_bm64 = 0u; //   ... of which BM = 64
};
FitqP30w2Counters fitq_p30w2_dense_counters() noexcept;
void fitq_reset_p30w2_dense_counters_for_test() noexcept;

// Drop-in for `launch_fitq_dense_a8_wmma` / `launch_fitq_dense_p8_r128_pf_p30` (identical arguments; `splitk_ws` is only
// forwarded to the fallback). Use at the `!simt` call site of `Qwen4Graph::linear_fitq`.
void launch_fitq_dense_p8_p30w2(void* stream,
                                const void* a_i8,
                                const void* amax_f32,
                                const void* sum_a_i32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_out,
                                const FitqDenseParams& p,
                                void* splitk_ws = nullptr);

// Drop-in for `launch_fitq_dense_a8_simt` (identical arguments; `splitk_f32_scratch` is only forwarded to the fallback).
// Use at the SIMT (`m < fitq_wmma_min_m()` / rows_exact chunk) call site of `Qwen4Graph::linear_fitq`.
void launch_fitq_dense_a8_simt_p30w2(void* stream,
                                     const void* a_i8,
                                     const void* amax_f32,
                                     const void* sum_a_i32,
                                     const void* w_payload,
                                     const void* s_row_f16,
                                     const void* out_signs_u32,
                                     void* y_out,
                                     const FitqDenseParams& p,
                                     void* splitk_f32_scratch = nullptr);

} // namespace magneto::kernels
