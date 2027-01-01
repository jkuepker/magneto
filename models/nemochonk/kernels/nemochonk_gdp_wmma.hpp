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
                                           float l2_eps, uint32_t decay_row_stride = 0u,
                                           uint32_t beta_row_stride = 0u);

// =====================================================================================================================
// [NC-W5] 2-pass chunk-parallel WY prefill (H_r = 3, dk = 128, dv = 64)
// =====================================================================================================================
// The 1-pass kernel above serializes every chunk of a (seq, head) in one block, so a single-sequence prefill only fills
// num_heads blocks. W5 moves everything that does not depend on S into a chunk-parallel pass:
//
//   pass 1  k_nc_gdp_wy_prep : grid (chunk slots [+ stall padding], nh), 128 threads, one (chunk, head) per block
//   pass 2  k_nc_gdp_wy_scan : grid (nh * 4 [+ stall padding], num_seqs), 128 threads, one (seq, head, 16 v rows) per block
//
// Chunks are 16 tokens (M = 48 sub-steps), aligned to the start of each sequence; only the last one may be short. With G,
// L and A = (I + L)^{-1} as above, B = diag(beta), D = diag(e^G rk) and P the q x k output coupling:
//   R  = V_raw - D (K_raw S^T)                       (subtract BEFORE the solve, like the recurrent step's v - S k)
//   V' = (A B) R        O = diag(e^{G_jt} rq / sqrt(dk)) (Q_raw S^T) + (P A B) R
//   S^T <- e^{G_last} S^T + K_raw^T diag(e^{G_last - G_i} rk_i) V'
// Pass 1 therefore stores only the stacked [A B ; P A B] (64 x 48: 9 non-zero 16 x 16 F32 tiles) plus G [16], rk [48] and
// rq [16]: kNcGdpW5RecordBytes per (chunk, head). There is no W, U or scaled-K buffer (F32 W + U + P alone would be 39,936 B);
// pass 2 rereads raw BF16 k / q / v.
//
// Precision: an FP32 operand x is split as x = hi + mi + lo with three BF16 parts, which is exact for normal floats (8 bits
// each). Products with raw BF16 k / q are then exact, and F32 x F32 products keep the 6 leading terms (~2^-26 relative), so
// the FP32 accumulation is the dominant rounding error. The 1-pass kernel keeps ~16 operand bits (hi, lo).
//
// tok_state_out: chunk boundaries never move. V' is causal (row i depends only on sub-steps <= i), so the state after token
// t of a chunk is the same update truncated to sub-steps i <= 3 t + 2 with G_last replaced by G_t. Every marked token costs
// one extra state update in pass 2. In-place records (seq_state_in[s] == tok_state_out[t]) are safe: each wave reads its
// own state elements before it writes them. seq_state_in < 0 starts from zero.

inline constexpr uint32_t kNcGdpW5ChunkTokens = 16u;    // tokens per chunk (48 sub-steps)
inline constexpr uint32_t kNcGdpW5VSplits     = 4u;     // pass-2 blocks per (seq, head), 16 state rows each
inline constexpr uint32_t kNcGdpW10VSplits    = 8u;     // [NC-W10] 8-V-row split (nh*8 = 96 WGs on 64 CUs)
inline constexpr uint64_t kNcGdpW5RecordBytes = 9600u;  // per (chunk slot, head): 9 x 1024 B tiles + 320 B gates, 64 B aligned

inline constexpr bool nc_gdp_wmma_w5_supported(uint32_t num_householder, uint32_t dk, uint32_t dv) noexcept {
    return dk == 128u && dv == 64u && num_householder == 3u;
}

// Upper bound of sum_s ceil(len_s / 16) over any split of num_tokens tokens into num_seqs sequences.
inline constexpr uint64_t nc_gdp_wy_w5_chunk_slots(uint32_t num_tokens, uint32_t num_seqs) noexcept {
    return (uint64_t(num_tokens) + uint64_t(kNcGdpW5ChunkTokens - 1u) * num_seqs) / kNcGdpW5ChunkTokens;
}

// Device workspace for any launch with num_tokens <= max_tokens, num_heads <= max_nh and num_seqs <= max_seqs. Contents are
// scratch (no initialization needed, nothing survives a launch), so one buffer per device can serve every GDP layer.
//   (2048, 12, 1) = 14,745,600 B (14.06 MiB)      (2048, 24, 1) = 29,491,200 B (28.13 MiB)
inline constexpr uint64_t nc_gdp_wy_w5_workspace_bytes(uint32_t max_tokens, uint32_t max_nh, uint32_t max_seqs) noexcept {
    return nc_gdp_wy_w5_chunk_slots(max_tokens, max_seqs) * max_nh * kNcGdpW5RecordBytes;
}
static_assert(nc_gdp_wy_w5_workspace_bytes(2048u, 12u, 1u) == 14745600u);
static_assert(nc_gdp_wy_w5_workspace_bytes(2048u, 24u, 1u) == 29491200u);

// MAGNETO_NC_GDP_WMMA_W5 (default 1; exactly "0" = off, read once). Off: launch_nc_gdp_prefill_wmma_w5 returns Unsupported
// before enqueuing anything, so callers fall back to launch_gdp_householder_step.
bool nc_gdp_wmma_w5_enabled() noexcept;
// Test override: < 0 = environment / default, 0 = off, > 0 = on.
void nc_set_gdp_wmma_w5_override_for_test(int mode) noexcept;

// [NC-W10] 96-WG 8-V-row split + 2-WG/CU occupancy + B1..B2 `rec` prefetch for k_nc_gdp_wy_scan (0-bit identical).
// Default ON; MAGNETO_NO_NC_W10_GDP_VSPLIT=1 rolls back to the original 48-WG k_nc_gdp_wy_scan.
bool nc_w10_gdp_vsplit_enabled() noexcept;
void nc_set_w10_gdp_vsplit_override_for_test(int mode) noexcept;
// Selects 4 or 8 V-splits when W10 V-split is enabled (8 when nh * 4 * num_seqs < 64, else 4; MAGNETO_NC_W10_GDP_VSPLITS=4|8 overrides).
uint32_t nc_w10_gdp_vsplits(uint32_t num_heads, uint32_t num_seqs) noexcept;

// Same tensors, layouts and state contract as launch_gdp_householder_step, plus a 16 B aligned workspace of at least
// nc_gdp_wy_w5_workspace_bytes(num_tokens, num_heads, num_seqs) bytes that overlaps no other argument. Enqueues both passes
// on `stream`; HipGraph-capturable (fixed grids, no host reads). Unsupported: knob off or geometry; InvalidArgument: small /
// unaligned views. Neither enqueues any work. num_tokens == 0 is a no-op.
Status launch_nc_gdp_prefill_wmma_w5(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                     DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                     DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                     DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, DeviceView out_bf16,
                                     DeviceView workspace, uint32_t num_tokens, uint32_t num_seqs, uint32_t num_heads,
                                     uint32_t num_householder, uint32_t dk, uint32_t dv, float l2_eps,
                                     uint32_t decay_row_stride = 0u, uint32_t beta_row_stride = 0u);

} // namespace magneto::nemochonk
