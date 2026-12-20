#pragma once

// models/nemochonk/kernels/nemochonk_gdp_wmma.hpp -- NemoChonk GDP (Gated Delta Product) chunked WY prefill on BF16 WMMA
// (gfx1201 wave32). The kernel lives in nemochonk_gdp_wmma.hip, a `*_wmma*` TU => fast-math (-ffast-math
// -ffp-contract=fast, cmake/HipR9700.cmake).
//
// PURE C++20 (AGENTS.md rule 3): zero HIP / ROCm headers, zero device code. HipGraph-capturable: no host reads of device
// data, no allocations, no synchronization, fixed grid.
//
// Math (identical contract to launch_gdp_householder_step, nemochonk_wide_gdp.hpp §4):
//   A rank-H_r Householder GDP token is H_r rank-1 gated-delta (GDN) sub-steps: sub-step j = H_r * t + r uses k[t, h, r],
//   v[t, h, r], beta_j = sigmoid(beta[t, h, r]) and the log gate g_j = (r == 0 ? log_decay[t, h] : 0); the token output is
//   read after its last sub-step j = H_r * t + H_r - 1. A chunk of C_tok <= 16 tokens is M = 16 * H_r (<= 48) sub-steps.
//   Per (seq, head) and chunk, all in FP32 except the WMMA operands:
//     G_j  = inclusive prefix sum of g over the chunk (log_decay clamped to >= -1e4 so every G stays finite)
//     L_ij = beta_i * exp(min(G_i - G_j, 0)) * (k_i . k_j)               (i > j; k = L2-normalized k)
//     A    = (I + L)^{-1}                                                 (exact FP32 forward substitution, 48 x 48)
//     U    = A (beta v),  W = A (beta e^G k)
//     V'   = U - W S^T                                                    (S = FP32 state [dv = 64, dk = 128])
//     o_t  = e^{G_jt} (S q_t) + sum_{i <= jt} e^{G_jt - G_i} (q_t . k_i) V'_i      (q = L2-normalized q / sqrt(dk))
//     S    = e^{G_last} S + sum_i e^{G_last - G_i} V'_i k_i^T
//   Every matmul runs on `v_wmma_f32_16x16x16_bf16` with FP32 accumulation: raw BF16 q / k / v are EXACT WMMA operands
//   (the L2 norms, beta and gate factors are applied in FP32 outside the products); FP32 operands (A, W, S, V', P) are split
//   into (hi, lo) BF16 pairs (hi = RNE(x), lo = RNE(x - hi)) and multiplied as hi*hi + hi*lo + lo*hi (~2^-16 relative).
//   Results are NOT bit-identical to launch_gdp_householder_step (different summation order); they match it within the
//   G0 prefill gates (max_abs_diff <= 2e-2, rel_l2 <= 2e-3, nonfinite == 0).
//
// Ragged-batch state contract: same as launch_gdp_householder_step (cu_seqlens / seq_state_in / tok_state_out, records =
// F32 [nh, dv, dk]). Mid-chunk `tok_state_out` is handled EXACTLY with no workspace: a chunk always ends at the first token
// whose tok_state_out >= 0 (or after 16 tokens, or at the end of the sequence), so every requested record is a chunk-end
// state. Each wave reads / writes only its own 16 state rows, so in-place records (seq_state_in[s] == tok_state_out[t]) are
// safe. Cost note: a tok_state_out pattern that marks many tokens degrades to short chunks (still exact); prefill normally
// marks only the last token of each sequence (plus an occasional prefix-cache boundary).
//
// Mapping: one 128-thread block (4 waves) per (seq, head). Wave w owns the state rows v in [16 w, 16 w + 16) as eight
// 16 x 16 S^T accumulator tiles (FP32, registers; the accumulator lane layout IS the WMMA B-operand layout, so W S^T and
// Q S^T read S straight from registers). LDS (H_r = 3): raw BF16 K [48][136] + Q [16][136], FP32 L | A^T [48][49],
// -W [48][132], P [16][52], gates -> 56.6 KiB. Barriers are LDS-only (s_wait_dscnt 0; s_barrier, no global_inv).

#include "nemochonk_wide_gdp.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcGdpWmmaChunkTokens = 16u;  // C_tok: tokens per WY chunk (M = 16 * H_r sub-steps)
inline constexpr uint32_t kNcGdpWmmaThreads     = 128u; // 4 wave32 per (seq, head)

// True iff launch_gdp_householder_prefill_wmma supports this geometry (otherwise use launch_gdp_householder_step).
inline constexpr bool gdp_householder_prefill_wmma_supported(uint32_t num_householder, uint32_t dk, uint32_t dv) noexcept {
    return dk == 128u && dv == 64u && num_householder >= 1u && num_householder <= 3u;
}

// The kernel needs no global workspace (mid-chunk tok_state_out is exact via chunk truncation).
inline constexpr uint64_t gdp_householder_prefill_wmma_workspace_bytes(uint32_t /*num_tokens*/, uint32_t /*num_heads*/,
                                                                       uint32_t /*num_householder*/) noexcept {
    return 0u;
}

// Drop-in replacement for launch_gdp_householder_step (identical parameters, layouts and validation):
//   q BF16 [T, nh, dk], k BF16 [T, nh, hr, dk], v BF16 [T, nh, hr, dv], decay BF16 [T, nh], beta BF16 [T, nh, hr],
//   a_log / dt_bias F32 [nh], out BF16 [T, nh, dv]; ssm_state records F32 [nh, dv, dk] (stride multiple of 16 B).
// Requires dk == 128, dv == 64, 1 <= num_householder <= 3, 1 <= num_heads <= 4096, num_seqs <= 65535, l2_eps > 0,
// 16 B aligned q / k / state. num_tokens == 0 is a no-op.
Status launch_gdp_householder_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                           DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                           DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                           DeviceView seq_state_in_i32, DeviceView tok_state_out_i32,
                                           DeviceView out_bf16, uint32_t num_tokens, uint32_t num_seqs,
                                           uint32_t num_heads, uint32_t num_householder, uint32_t dk, uint32_t dv,
                                           float l2_eps);

} // namespace magneto::nemochonk
