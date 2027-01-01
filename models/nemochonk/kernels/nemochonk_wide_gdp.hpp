#pragma once

// models/nemochonk/kernels/nemochonk_wide_gdp.hpp — Host-callable launchers for the NemoChonk 3-stream wide residual,
// trunk norms (RMSNorm / LayerNorm), TP vocab-sharded embedding gather and the GDP (Gated Delta Product) mixer
// kernels (gfx1201 wave32). Spec: docs/plans/2026-12-18-nemochonk-architecture.md §2.
//
// PURE C++20 (zero HIP headers, zero device code). Every tensor is a `DeviceView`; every launcher enqueues on `stream`
// and returns a `Status` (argument validation -> InvalidArgument, `hipGetLastError` -> BackendError). Launchers never
// synchronize, allocate or read device memory on the host, so all of them are HipGraph-capturable.
//
// Conventions:
//   - BF16 tensors are raw `uint16_t` bit patterns; FP32 / I32 tensors are native. Row-major everywhere; "[T, ...]"
//     tensors are indexed by the token row t in [0, num_tokens).
//   - All norm / sigmoid / softplus / exp / L2-norm / recurrent-state math is FP32 (IEEE-strict TU: -fno-fast-math,
//     -ffp-contract=off); BF16 outputs are rounded once (RNE).
//   - rows_exact: token row t uses the same instruction and reduction order for every num_tokens / num_seqs, so a
//     row computed in an R-row launch is bit-identical to the same row computed alone. Results never depend on T or
//     num_seqs (thread-count / reduction choices depend only on the feature dims; the conv's T >= 64 chunk-parallel
//     path is bit-identical to its serial path).
//   - num_tokens == 0 is a no-op (Status::Ok()).
//
// Ragged-batch state contract (conv + GDP kernels; same as qwen4 `Q4Batch`):
//   - Tokens of one sequence are contiguous rows [cu_seqlens[s], cu_seqlens[s+1]) in ascending position.
//   - `seq_state_in[s]`  : record read before the sequence's first token (-1 => zero history / zero state).
//   - `tok_state_out[t]` : record written with the state AFTER token t (-1 => not written).
//   - Every input record of a (sequence, channel / state element) is read before any output record of it is written by
//     the same thread, so in-place (`seq_state_in[s] == tok_state_out[t]`) is safe. Different sequences of one launch
//     must not share output records.

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// A family of fixed-size per-slot state records: record `i` lives at `base + i * stride_bytes`.
struct SlotStateView {
    DeviceView base;
    uint64_t   stride_bytes = 0;
};

// ============================================================================
// 1. 3-stream wide residual
// ============================================================================
// Fused wide-residual write + reads (one block per token, ONE pass over the streams):
//   optional write : streams = bf16(streams * r[s] + (update [+ extra]) * w[s])  (== launch_wide_residual_write)
//   then 0..2 reads: out_i = read_rmsnorm(streams, read_i.read_logit, read_i.norm_w)  (on the written BF16 streams)
// Each read is bit-identical to launch_wide_residual_read_rmsnorm (both use the same vectorized element -> thread
// mapping when hidden % 8 == 0, hidden <= 4096 and every pointer is 16 B aligned; otherwise this falls back to the
// standalone kernels in sequence). Typical uses: the two block-start reads (mixer + shortcut MoE) of the PRE-mixer
// streams in one launch; mixer write + FFN read; FFN write + next block's reads (or the head readout).
struct NcWideWrite {
    DeviceView update;          // BF16 [T, D]
    DeviceView extra;           // optional BF16 [T, D] (invalid = none)
    DeviceView write_logit;     // F32 [S]
    DeviceView retention_logit; // F32 [S]
    float      max_forget = 0.1f;
};
struct NcWideRead {
    DeviceView read_logit;      // F32 [S] (unused when chain_prev)
    DeviceView norm_w;          // BF16 [D]
    DeviceView out;             // BF16 [T, D] (must not overlap streams)
    // Second read only: out = bf16( (y * 1/sqrtf(mean(y^2) + eps)) * norm_w ) with y = the FIRST read's BF16 output
    // (a chained RMSNorm, e.g. the MTP input mtp_norm_h(final_norm(readout))), computed in the same pass.
    bool       chain_prev = false;
    // [NC-W10] First read only (optional): emit per-row OCP E4M3FN `fp8_q [T, D]` (16 B aligned) + `fp8_scale [T]` F32
    // (4 B aligned) directly from the BF16 `out` in registers (0-bit identical to launch_nc_fp8_quantize_rows, zero
    // extra BF16 read/write). Requires vectorized path (`D % 16 == 0 && D <= 4096`, all pointers 16 B aligned).
    DeviceView fp8_q{};
    DeviceView fp8_scale{};
};
inline constexpr uint32_t kNcWideMaxReads = 2u;
Status launch_wide_residual_fused(HipStream& stream, DeviceView streams_bf16, const NcWideWrite* write,
                                  const NcWideRead* reads, uint32_t num_reads, uint32_t num_tokens, uint32_t num_streams,
                                  uint32_t hidden_size, float eps);

// [NC-W10] Fused wide-residual + FP8 row quantization rollback knob (default ON; MAGNETO_NO_NC_W10_WIDE_FP8=1 disables).
bool nc_w10_wide_fp8_enabled() noexcept;
void nc_set_w10_wide_fp8_override_for_test(int mode) noexcept;

// Replicate embed[T, D] BF16 -> streams[T, S, D] BF16 (streams[t, s, d] = embed[t, d]). Bit-exact copy.
Status launch_wide_residual_init(HipStream& stream, DeviceView embed_bf16, DeviceView streams_bf16, uint32_t num_tokens,
                                 uint32_t num_streams, uint32_t hidden_size);

// mix[t,d] = sum_s sigmoid(read_logit_f32[s]) * bf16_to_f32(streams[t,s,d])  (FP32, s ascending, fmaf chain);
// out[t,d] = bf16( (mix * 1/sqrtf(mean_d(mix^2) + eps)) * norm_w[d] ).
// read_logit F32 [S], norm_w BF16 [D], out BF16 [T, D]. num_streams in [1, 8]. One 256-thread block per token.
Status launch_wide_residual_read_rmsnorm(HipStream& stream, DeviceView streams_bf16, DeviceView read_logit_f32,
                                         DeviceView norm_w_bf16, DeviceView out_bf16, uint32_t num_tokens,
                                         uint32_t num_streams, uint32_t hidden_size, float eps);

// streams[t,s,d] = bf16( streams[t,s,d] * r[s] + (update[t,d] + extra_update[t,d]) * w[s] )   (FP32, no contraction)
//   r[s] = 1 - max_forget * sigmoid(-retention_logit[s]),  w[s] = 2 * sigmoid(write_logit[s]).
// Pass an empty DeviceView{} (dev_ptr == nullptr) for extra_update when unused. update / extra BF16 [T, D];
// write / retention logits F32 [S]; num_streams in [1, 8]; max_forget finite in [0, 1]. In place on `streams`.
Status launch_wide_residual_write(HipStream& stream, DeviceView streams_bf16, DeviceView update_bf16,
                                  DeviceView extra_update_bf16, DeviceView write_logit_f32,
                                  DeviceView retention_logit_f32, float max_forget, uint32_t num_tokens,
                                  uint32_t num_streams, uint32_t hidden_size);

// ============================================================================
// 2. Trunk norms
// ============================================================================
// out[t,d] = bf16( (x * 1/sqrtf(mean_d(x^2) + eps)) * weight[d] )  (plain weight, NOT zero-centered).
// x / out BF16 [T, dim] (out may alias x), weight BF16 [dim]. One wave per row for dim <= 256, else one 256-thread
// block per row.
Status launch_rmsnorm_bf16(HipStream& stream, DeviceView x_bf16, DeviceView weight_bf16, DeviceView out_bf16,
                           uint32_t num_tokens, uint32_t dim, float eps);

// Full LayerNorm (DSA indexer q_input_norm [3072], k_norm [128]):
//   mean = sum(x)/dim; var = sum((x - mean)^2)/dim (biased, two-pass);
//   out = bf16( ((x - mean) * 1/sqrtf(var + eps)) * weight[d] + bias[d] ).
// x / out BF16 [T, dim] (out may alias x), weight / bias BF16 [dim]. Same row mapping as launch_rmsnorm_bf16.
Status launch_layernorm_bf16(HipStream& stream, DeviceView x_bf16, DeviceView weight_bf16, DeviceView bias_bf16,
                             DeviceView out_bf16, uint32_t num_tokens, uint32_t dim, float eps);

// ============================================================================
// 3. TP vocab-sharded embedding gather
// ============================================================================
// out[t,d] = (vocab_begin <= tok_ids[t] < vocab_end) ? embed[(tok_ids[t] - vocab_begin) * D + d] : 0.
// tok_ids I32 [T]; embed BF16 [vocab_end - vocab_begin, D] (the local shard); out BF16 [T, D]. Summing the per-card
// outputs (P2P AllReduce) yields the full embedding row.
Status launch_embed_gather_tp(HipStream& stream, DeviceView tok_ids_i32, DeviceView embed_bf16, DeviceView out_bf16,
                              uint32_t num_tokens, uint32_t hidden_size, uint32_t vocab_begin, uint32_t vocab_end);

// ============================================================================
// 4. GDP (Gated Delta Product) mixer
// ============================================================================
// Depthwise causal Conv1D (kernel_size = conv_k = 4, no bias) + SiLU over packed [T, C] rows, C = q_dim + k_dim + v_dim:
//   channel c < q_dim uses w_q[c, 0..3]; c < q_dim + k_dim uses w_k[c - q_dim, 0..3]; else w_v[c - q_dim - k_dim, 0..3].
//   out[t,c] = bf16( silu( w[0]*x[t-3] + w[1]*x[t-2] + w[2]*x[t-1] + w[3]*x[t] ) )   (FP32, fmaf chain, oldest first)
// conv_state: SlotStateView, record = BF16 [K-1 = 3, C] = the last three raw inputs, oldest first. cu_seqlens I32
// [num_seqs + 1], seq_state_in I32 [num_seqs], tok_state_out I32 [T]. out_qkv must not overlap in_qkv.
// num_seqs <= 65535. T >= 64 uses a chunk-parallel output pass (read-only on conv_state) followed by a per-(seq,
// channel) state pass; outputs and records are bit-identical to the serial kernel for any tok_state_out pattern.
Status launch_gdp_conv1d_silu(HipStream& stream, DeviceView in_qkv_bf16, DeviceView w_q_bf16, DeviceView w_k_bf16,
                              DeviceView w_v_bf16, DeviceView out_qkv_bf16, SlotStateView conv_state,
                              DeviceView cu_seqlens_i32, DeviceView seq_state_in_i32, DeviceView tok_state_out_i32,
                              uint32_t num_tokens, uint32_t num_seqs, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
                              uint32_t conv_k);

// Same conv, but the output is written straight into dense q [T, q_dim], k [T, k_dim], v [T, v_dim] (the
// launch_gdp_householder_step layouts) instead of a packed [T, C] row: bit-identical values to launch_gdp_conv1d_silu
// + launch_split_qkv_bf16, one launch and zero copies. Outputs must not overlap the input or each other.
// [R3] `in_row_stride` (BF16 elements between consecutive input rows; 0 => C = q_dim + k_dim + v_dim) allows reading
// `[q|k|v]` directly from a wider concatenated `[q|k|v|gate]` projection output with zero copy.
Status launch_gdp_conv1d_silu_split(HipStream& stream, DeviceView in_qkv_bf16, DeviceView w_q_bf16, DeviceView w_k_bf16,
                                    DeviceView w_v_bf16, DeviceView out_q_bf16, DeviceView out_k_bf16,
                                    DeviceView out_v_bf16, SlotStateView conv_state, DeviceView cu_seqlens_i32,
                                    DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, uint32_t num_tokens,
                                    uint32_t num_seqs, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t conv_k,
                                    uint32_t in_row_stride = 0u);

// Packs dense q [T, q_dim] | k [T, k_dim] | v [T, v_dim] (BF16) into one [T, q_dim + k_dim + v_dim] row per token (the
// launch_gdp_conv1d_silu input layout). Bit-exact copy; out must not overlap any input. One 256-thread block per token,
// uint4 path when every dim % 8 == 0 and every pointer is 16 B aligned. No LDS, no barriers.
Status launch_pack_qkv_bf16(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                            DeviceView out_qkv_bf16, uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim,
                            uint32_t v_dim);

// Inverse of launch_pack_qkv_bf16: splits a packed [T, q_dim + k_dim + v_dim] BF16 tensor (e.g. the conv output) into
// dense q [T, q_dim], k [T, k_dim], v [T, v_dim] (the launch_gdp_householder_step layouts). Bit-exact copy; outputs must
// not overlap the input or each other.
Status launch_split_qkv_bf16(HipStream& stream, DeviceView in_qkv_bf16, DeviceView q_bf16, DeviceView k_bf16,
                             DeviceView v_bf16, uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim);

// [C2R1] Splits packed [T, d0 + d1 + d2 + d3] BF16 rows into four dense [T, d_i] tensors (bit-exact copy). d3 == 0 is a
// three-way split (out3 ignored); d0..d2 must be non-zero. Outputs must not overlap the input or each other.
Status launch_split_cols4_bf16(HipStream& stream, DeviceView in_bf16, DeviceView out0, DeviceView out1, DeviceView out2,
                               DeviceView out3, uint32_t num_tokens, uint32_t d0, uint32_t d1, uint32_t d2,
                               uint32_t d3);

// Rank-H_r Householder Gated Delta Product recurrence on FP32 state S[num_heads, dv = 64, dk = 128] (row v, column k):
//   Layouts (head-major, then Householder index r):
//     q     BF16 [T, nh, dk]          k    BF16 [T, nh, hr, dk]     v BF16 [T, nh, hr, dv]
//     decay BF16 [T, nh]              beta BF16 [T, nh, hr]         a_log / dt_bias F32 [nh]     out BF16 [T, nh, dv]
//   (dense rows; a packed conv output [T, q|k|v] must be split by the caller.)
//   Per token, FP32:
//     log_decay = -expf(A_log[h]) * softplus(decay + dt_bias[h])   (softplus(x) = x < 20 ? log1pf(expf(x)) : x)
//     q_n = (q * 1/sqrtf(sum(q^2) + eps)) * (1/sqrt(dk));  k_r = k_r * 1/sqrtf(sum(k_r^2) + eps)
//     r = 0:      S *= expf(log_decay); vp = S @ k_0; S += outer(sigmoid(beta_0) * (v_0 - vp), k_0)
//     r = 1..hr-1:                       vp = S @ k_r; S += outer(sigmoid(beta_r) * (v_r - vp), k_r)
//     out = S @ q_n   (after the last r)
//   ssm_state: SlotStateView, record = F32 [nh, dv, dk] (stride multiple of 16 B). Loaded from seq_state_in[seq]
//   (-1 => zero), stored to tok_state_out[t] when >= 0. Eight 32-thread blocks per (seq, head), each owning 8 of the
//   64 independent state rows (a 4-lane quad per row, S register-resident: 32 floats / thread), zero LDS, zero
//   barriers; per-row arithmetic is independent of the row grouping. Requires dk == 128, dv == 64, 1 <= num_householder <= 3,
//   num_seqs <= 65535, 16 B aligned q / k / state, l2_eps > 0.
Status launch_gdp_householder_step(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                   DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                   DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                   DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, DeviceView out_bf16,
                                   uint32_t num_tokens, uint32_t num_seqs, uint32_t num_heads,
                                   uint32_t num_householder, uint32_t dk, uint32_t dv, float l2_eps,
                                   uint32_t decay_row_stride = 0u, uint32_t beta_row_stride = 0u);

// Gated RMSNorm, norm_before_gate = False (mamba-style RMSNormGated, group = one head):
//   g = x * silu(gate);  out = bf16( (g * 1/sqrtf(mean_head(g^2) + eps)) * weight[...] )   (FP32)
// x / gate / out BF16 [T, nh, head_dim] (out may alias x). weight BF16 is per-channel [nh * head_dim] when
// weight.size >= nh * head_dim * 2 bytes, otherwise shared across heads [head_dim]. One wave per (token, head).
// [R3] `gate_row_stride` (BF16 elements between consecutive gate token rows; 0 => num_heads * head_dim) allows
// reading `gate` directly from a wider concatenated `[q|k|v|gate]` projection output with zero copy.
Status launch_gdp_gated_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView gate_bf16, DeviceView weight_bf16,
                                DeviceView out_bf16, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                                float eps, uint32_t gate_row_stride = 0u);

} // namespace magneto::nemochonk
