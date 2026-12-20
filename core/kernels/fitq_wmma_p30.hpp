#pragma once

// kernels/fitq_wmma_p30.hpp — Pure-C++20 Host-Callable Phase 30 Slice C FITQ Prefill Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU. Implemented in `kernels/fitq_wmma.hip`
// (IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`, exact int32 `v_wmma_i32_16x16x16_iu8` mainloops, `g_inv=0`).
//
// Every launcher below is a DROP-IN replacement for an existing launcher (identical argument list) that self-dispatches:
// when its gate is OFF or the shape is not eligible it calls the existing launcher verbatim, so a call site can be swapped
// unconditionally. All gates are read ONCE from the environment on the host (test overrides aside) and only select which
// kernel instantiation / grid is launched => HipGraph-capture safe. Zero runtime allocations, zero extra scratch.
//
// 1. `MAGNETO_FITQ_MOE_PF_P30` (default ON, `"0"` = off): t4/t6-only FITQ MoE prefill.
//    Eligible iff (`fitq_moe_pf_p30_eligible`): gate ON, `p.code_mask & 0x7F` is a NON-EMPTY subset of
//    `(1 << FitqCodeType::T4) | (1 << FitqCodeType::T6)` (= 0x50), `max_rows_per_expert > 16`, `(H | I) % 128 == 0`, `rot_out <= 128`,
//    and the existing tiled `w13` launcher would take its BM = 64 branch (`fitq_moe_w13_uses_bm64 && !fitq_moe_w13_uses_bm128`).
//    The last condition makes the `tile_ws` tile list produced by the P30 `w13` BYTE-IDENTICAL to the one the existing
//    BM = 64 `w13` produces, so `FitqMoeParams::reuse_tiles` keeps working across any P30 / non-P30 mix of `w13` and `w2`
//    (e.g. a layer whose gate_up is t4/t6-only but whose down projection is not).
//      - `w13` (`launch_fitq_moe_w13_t46_pf_p30`, drop-in for `launch_fitq_moe_w13_het_a8_wmma_tiled_gather`): 512 threads =
//        16 waves, ONE 16-column N-tile per wave (waves 0..7 gate, 8..15 up => BN = 128 intermediate columns), BM = 64
//        (4 M-tiles, 32 acc VGPRs / wave), zero weight LDS (register-decoded trellis tiles), 4-slot rolling register ring per
//        wave (tiles t+1..t+3 in flight while tile t is unpacked), gather fused into the A-tile loads (token row resolved once
//        per thread), ONE launch for a mixed t4/t6 layer (block-uniform 2-way compile-time-specialized switch), fused
//        R_out^{-1} + SwiGLU / SiTU epilogue, 11 KiB LDS. Then the existing per-expert `R_in` + A8 quantizer.
//        `MAGNETO_FITQ_MOE_PF_P30_Q256` (default ON, `"0"` = off): when `I == 256 && w2_rot_in == 256 && w2_sign_in`, a
//        second instantiation (16 waves x {gate, up} tile pair => BN = 256 = the whole row) fuses the SwiGLU + `R_in` WHT-256
//        + A8 quantize epilogue (`mid_a8` / `mid_amax` / `mid_suma` written directly, `mid_bf16_tmp` NOT written).
//      - `w2` (`launch_fitq_moe_w2_t46_pf_p30`, drop-in for `launch_fitq_moe_w2_het_a8_wmma_tiled`): 256 threads, 1 x 8 wave
//        layout (BN = 128), BM = 64, 4-slot rolling register ring, ONE launch for mixed t4/t6, fused `R_out^{-1}` (rot_out
//        <= 128) + BF16 `y_pair` epilogue, `fitq_avoid_2048_stall_gz` grid, 10.5 KiB LDS, `__launch_bounds__(256, 3)`.
//    Outputs are 0-bit-diff vs the existing launchers (same int32 accumulators, verbatim float epilogue expressions).
//
// 2. `MAGNETO_FITQ_P8_PF_P30` (default ON, `"0"` = off): Plain8 `rot_out == 1` trunk prefill GEMM.
//    `launch_fitq_dense_p8_r128_pf_p30` (drop-in for `launch_fitq_dense_a8_wmma`). Eligible iff (`fitq_p8_pf_p30_eligible`):
//    gate ON, `kind == Plain8`, `rot_out == 1`, `M >= 64`, `N >= 128`, `K >= 64`, `K % 64 == 0`, no split output
//    (`y_out2 == nullptr || split_n == 0`). Built for the Qwen4 plain8 GDN / GQA trunk (`rot_in = 128` is applied by the
//    activation quantizer, the GEMM itself is `rot_in`-agnostic; K in {1024, 2048, 3072, 4096}). 1 x 8 wave layout,
//    BM in {64, 128} (host-selected for CU fill), BN = 128, BK = 64, double-buffered LDS A tiles + 2-chunk-deep A register
//    prefetch + 4-slot Plain8 B register ring (zero weight LDS), L2-swizzled 1D grid padded by `avoid_2048_wave_stall`, and
//    a register-direct epilogue (no LDS staging, no Hadamard, no epilogue barriers). 0-bit-diff vs `launch_fitq_dense_a8_wmma`.

#include "fitq_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// ---- gates (`*_enabled()` = test override if >= 0, else the cached env value) ----
bool fitq_moe_pf_p30_enabled() noexcept;      // MAGNETO_FITQ_MOE_PF_P30       (default ON)
bool fitq_moe_pf_p30_q256_enabled() noexcept; // MAGNETO_FITQ_MOE_PF_P30_Q256  (default ON)
bool fitq_p8_pf_p30_enabled() noexcept;       // MAGNETO_FITQ_P8_PF_P30        (default ON)

// Test overrides: -1 = cached env, 0 = force OFF, 1 = force ON (tests MUST restore -1).
void fitq_set_moe_pf_p30_override_for_test(int mode);
void fitq_set_moe_pf_p30_q256_override_for_test(int mode);
void fitq_set_p8_pf_p30_override_for_test(int mode);
// Dense BM selection override: 0 = automatic (default), 64 or 128 = force that tile height (any other value = automatic).
void fitq_set_p8_pf_p30_bm_override_for_test(int bm);

// Host eligibility predicates (exactly the conditions under which the P30 kernels are launched).
bool fitq_moe_pf_p30_eligible(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert) noexcept;
bool fitq_p8_pf_p30_eligible(const FitqDenseParams& p) noexcept;

// Launch counters (host-side, incremented once per P30 kernel launch; never touched by the fallback paths).
struct FitqP30Counters {
    uint64_t w13      = 0u; // P30 `w13` kernel launches (both instantiations)
    uint64_t w13_q256 = 0u; //   ... of which the fused SwiGLU + WHT-256 + A8 quantize instantiation
    uint64_t w2       = 0u; // P30 `w2` kernel launches
    uint64_t p8       = 0u; // P30 Plain8 dense launches (both tile heights)
    uint64_t p8_bm64  = 0u; //   ... of which BM = 64
};
FitqP30Counters fitq_p30_counters() noexcept;
void fitq_reset_p30_counters_for_test() noexcept;

// Drop-in for `launch_fitq_moe_w13_het_a8_wmma_tiled_gather` (identical arguments and output contract). On the P30 path the
// `*_sorted` fallback scratch is NOT written, and on the fused-Q256 path `mid_bf16_tmp` is NOT written either (nothing
// downstream of `w13` reads them). Requires `sorted_src_pair_i32 != nullptr` and `active_pairs_i32 == nullptr` (else fallback).
void launch_fitq_moe_w13_t46_pf_p30(void* stream,
                                    const void* a_i8,                // [T, H] int8 (unsorted)
                                    const void* amax_f32,            // [T]
                                    const void* suma_i32,            // [T]
                                    const void* expert_wts_f32,      // [T * topk]
                                    const void* sorted_src_pair_i32, // [total_pairs] sorted slot -> pair
                                    void* a_sorted_i8,               // fallback scratch [total_pairs, H]
                                    void* amax_sorted_f32,           // fallback scratch [total_pairs]
                                    void* suma_sorted_i32,           // fallback scratch [total_pairs]
                                    void* wts_sorted_f32,            // fallback scratch [total_pairs]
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
                                    const FitqMoeParams& p,
                                    const void* active_pairs_i32 = nullptr,
                                    const FitqBf16SharedArgs* shared = nullptr);

// Drop-in for `launch_fitq_moe_w2_het_a8_wmma_tiled` (BF16 `y_pair` output; the FP32 atomic variant keeps using
// `launch_fitq_moe_w2_het_a8_wmma_atomic_tiled`).
void launch_fitq_moe_w2_t46_pf_p30(void* stream,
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

// Drop-in for `launch_fitq_dense_a8_wmma` (identical arguments; `splitk_ws` is forwarded to the fallback only).
void launch_fitq_dense_p8_r128_pf_p30(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* w_payload,
                                      const void* s_row_f16,
                                      const void* out_signs_u32,
                                      void* y_out,
                                      const FitqDenseParams& p,
                                      void* splitk_ws = nullptr);

} // namespace magneto::kernels
