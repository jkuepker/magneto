#pragma once

// core/kernels/fitq2_p31_dense.hpp — Pure-C++20 Host-Callable Zero-Atomic LDS K-Wave FITQ 2.0 Dense Decode Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Implemented in `core/kernels/fitq2_p31_dense.hip` (its own IEEE-strict TU, `-O3 -fno-fast-math -ffp-contract=off`:
// the filename does not match the `(attn_prefill|_wmma|wmma_)` fast-math regex in `cmake/HipR9700.cmake`).
//
// Design & Exactness Contract:
//   - Zero global Split-K scratch, ZERO global atomics, ZERO global fences (`g_inv = 0`), `PRIV=0, VSP=0, SSP=0`,
//     HipGraph capture/replay invariant (env gates are cached once on host and only select kernel/grid).
//   - Covers ALL 15 unified FITQ 2.0 Packed trellis codes (`fq0p5..fq6`, CT=0..14) AND `Plain8`, for BOTH single
//     (`launch_fitq2_p31_dense_dec`) and fused 1-launch multi-projection (`launch_fitq2_p31_dense_multi_dec`, 1..4
//     targets sharing `a_i8`, `scale_blk_f32`, `wsuma_f32`, `K`, `rot_out`, `a8_block_size`, `kind`, `code`).
//   - Mathematical `0-bit-diff rows_exact` invariant (`M = 1` sequential == `M = 2..3` SIMT == `M = 4..8` WMMA ==
//     `M = 9..16` WMMA, AND single == multi!):
//       1. Every `b_a8`-element K-block (typically 128) produces an exact wrapping `int32` dot product `acc_blk`
//          (associative/commutative => `v_dot4_i32_iu8` SIMT and `v_wmma_i32_16x16x16_iu8` WMMA produce the
//          BIT-IDENTICAL `int32` `acc_blk`).
//       2. Both SIMT (`M < wmma_min_m`) and WMMA (`M >= wmma_min_m`) use the EXACT SAME `kKW` K-waves (`kKW = 4` for
//          `rot_out > 1` with `<NW=4, KW=4, TPW=2, BN=128>`, `kKW = 8` for `rot_out == 1` with `<NW=1, KW=8, TPW=1,
//          BN=16>`), the EXACT SAME interleaved block partition `for (b = kw; b < num_blks; b += kKW)`, the EXACT SAME
//          IEEE-strict accumulation `acc_f32 += scale_blk[m, b] * float(acc_blk)`, ONE `lds_barrier()`, canonical
//          `s = 0..kKW-1` LDS sum, `(s_row * eff_unit) * (sum - kCentre * wsuma[m])`, strict register WHT
//          (`p31_hadamard_regs_strict`, bit-identical to `wave32_hadamard_lds_128_strict`), `out_signs`, and BF16-RNE /
//          F32 store (`out_stride`, `y_out2` / `split_n`).
//   - Env gates (cached once on host):
//       * `MAGNETO_FITQ2_DENSE_DEC_P31`            (default ON; exact `"0"` disables)
//       * `MAGNETO_FITQ2_DENSE_DEC_P31_WMMA_MIN_M` (default `4`; `M >= min_m` uses WMMA, `M < min_m` uses SIMT)
//       * `MAGNETO_FITQ2_DENSE_DEC_P31_MAX_M`      (default `16`; upper M cap for A/B gating `M = 9..16`)

#include "fitq2_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitq2P31DecMaxM          = 16u;
inline constexpr uint32_t kFitq2P31DecMaxN          = 16384u; // vocab-scale lm_head stays on HeadScreen / GEMV
inline constexpr uint32_t kFitq2P31WmmaMinMDefault  = 4u;     // M=1..3 SIMT, M=4..16 WMMA (0-bit-diff rows_exact!)

// ---- Host Gates & Tunables (cached once from env; HipGraph-safe) ----
bool     fitq2_p31_dense_dec_enabled() noexcept;        // MAGNETO_FITQ2_DENSE_DEC_P31 (default ON, "0" disables)
uint32_t fitq2_p31_dense_dec_wmma_min_m() noexcept;     // MAGNETO_FITQ2_DENSE_DEC_P31_WMMA_MIN_M (default 4, [1..17])
uint32_t fitq2_p31_dense_dec_max_m() noexcept;          // MAGNETO_FITQ2_DENSE_DEC_P31_MAX_M (default 16, [1..16])

// Test overrides: mode (-1 = env, 0 = off, 1 = on); numeric (<= 0 = env/default, > 0 = value). Tests MUST restore!
void fitq2_p31_dense_set_dec_override_for_test(int mode);
void fitq2_p31_dense_set_wmma_min_m_override_for_test(int min_m);
void fitq2_p31_dense_set_max_m_override_for_test(int max_m);

// ---- Eligibility Predicates ----
bool fitq2_p31_dense_dec_eligible(const Fitq2DenseParams& p) noexcept;
bool fitq2_p31_dense_multi_dec_eligible(const Fitq2DenseMultiTarget* targets,
                                        uint32_t num_targets,
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t rot_out,
                                        uint32_t a8_block_size,
                                        FitqStorageKind kind,
                                        Fitq2CodeType code) noexcept;

// ---- Host Launch Counters (enqueue / capture time; zero overhead on HipGraph replay) ----
struct Fitq2P31DenseCounters {
    uint64_t dec_simt_m1   = 0u; // single-target M==1 SIMT launches
    uint64_t dec_simt_sm   = 0u; // single-target small-M SIMT launches
    uint64_t dec_wmma      = 0u; // single-target INT8 WMMA launches
    uint64_t multi_simt_m1 = 0u; // multi-target M==1 SIMT launches
    uint64_t multi_simt_sm = 0u; // multi-target small-M SIMT launches
    uint64_t multi_wmma    = 0u; // multi-target INT8 WMMA launches
    uint64_t dec_rot       = 0u; // launches using BN=128 (rot_out > 1)
    uint64_t dec_plain8    = 0u; // Plain8 launches
    uint64_t dec_packed    = 0u; // Packed (fq0p5..fq6) launches
};
Fitq2P31DenseCounters fitq2_p31_dense_counters() noexcept;
void                  fitq2_p31_dense_reset_counters_for_test() noexcept;

// ---- Primary Launchers ----
// Returns true iff launched by the zero-atomic LDS K-wave path; false => caller falls back to existing launcher.
bool launch_fitq2_p31_dense_dec(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* wsuma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                const void* out_signs_u32,
                                void* y_out,
                                const Fitq2DenseParams& p);

bool launch_fitq2_p31_dense_multi_dec(void* stream,
                                      const void* a_i8,
                                      const void* scale_blk_f32,
                                      const void* wsuma_f32,
                                      const Fitq2DenseMultiTarget* targets,
                                      uint32_t num_targets,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t rot_out,
                                      uint32_t a8_block_size,
                                      FitqStorageKind kind,
                                      Fitq2CodeType code);

} // namespace magneto::kernels
