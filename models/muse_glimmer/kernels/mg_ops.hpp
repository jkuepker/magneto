#pragma once

// models/muse_glimmer/kernels/mg_ops.hpp — Pure-C++20 host launcher declarations for
// Muse-Glimmer-1.5-30B-NVFP4 AMD RDNA 4 (gfx1201, wave32) IEEE-strict HIP kernels.
// Zero `<hip/hip_runtime.h>` leakage; implementations live in `mg_ops.hip`.

#include "magneto/hip_ctx.hpp"

#include "mg_w7_plan.hpp"
#include "p2p_allreduce.hpp"

#include <cstdint>
#include <span>

namespace magneto::muse_glimmer {

inline constexpr uint32_t kMgAttnMaxSplits    = 16u;
inline constexpr uint32_t kMgAttnSplitStrideF = 130u; // 128 O dims + m + l

// Weightless RMSNorm on BF16 rows: out[r, i] = bf16((x[r, i] / sqrt(mean(x^2) + eps)) * scale).
Status launch_mg_rmsnorm_noscale(HipStream& stream, DeviceView x_bf16, DeviceView out_bf16,
                                 uint32_t rows, uint32_t cols, float eps, float scale);

// Centered RMSNorm on BF16 rows: out[r, i] = bf16((x[r, i] / sqrt(mean(x^2) + eps)) * (1.0f + w[i])).
// Pass eps=1e-5 for input/pre-FFN norm, eps=1e-8 for post-attn/post-FFN norm.
Status launch_mg_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps);

// Residual add + Centered RMSNorm (fused FP32 add before BF16 RNE store):
// h[r, i] = bf16(f32(h[r, i]) + (f32(x[r, i]) / sqrt(mean(x^2) + eps)) * (1.0f + f32(w[i]))).
Status launch_mg_residual_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                           DeviceView h_bf16, uint32_t rows, uint32_t cols, float eps);

// Standard RMSNorm on BF16 rows: out[r, i] = bf16((x[r, i] / sqrt(mean(x^2) + eps)) * w[i]) (final norm).
Status launch_mg_standard_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps);

// Fused weightless QK RMSNorm (with optional qk_scale_factor on Q) + conditional NeoX RoPE (SWA layers only).
// When `d_tree_depth` is valid, row `r` uses `d_tree_depth[r]` as its RoPE position (tree verify).
// Otherwise when `d_pos0` is valid, reads `*d_pos0` on the device (HipGraph-invariant); else uses host `pos0`.
Status launch_mg_qk_norm_rope(HipStream& stream, DeviceView x_bf16, uint32_t rows, uint32_t num_heads,
                              uint32_t head_dim, uint32_t pos0, float eps, float qk_scale,
                              float rope_theta, bool apply_rope, DeviceView d_pos0 = {},
                              DeviceView d_tree_depth = {});

// Gated attention output: out[i] = bf16(f32(attn[i]) * sigmoid(f32(gate[i]))).
Status launch_mg_gated_sigmoid_mul(HipStream& stream, DeviceView attn_bf16, DeviceView gate_bf16,
                                   DeviceView out_bf16, uint32_t count);

// SwiGLU activation: out[i] = bf16(silu(f32(gate[i])) * f32(up[i])).
Status launch_mg_swiglu(HipStream& stream, DeviceView gate_bf16, DeviceView up_bf16,
                        DeviceView out_bf16, uint32_t count);

// Final logit scaling + softcap on F32 logits: out[i] = softcap * tanh(logits[i] * output_multiplier / softcap).
Status launch_mg_logit_softcap(HipStream& stream, DeviceView logits_f32, DeviceView out_f32,
                               uint32_t count, float output_multiplier, float softcap);

// Direct-multiplier ModelOpt NVFP4_G16 decode GEMV (BF16 activation x[M, K], U8 weight[N, K/2],
// F8_E4M3FN block_scale[N, K/16], F32 scalar weight_scale_2 -> BF16 or F32 output[M, N]).
// NOTE: `weight_scale_2` is multiplied directly (no `/ 2688` divisor!).
Status launch_mg_nvfp4_gemv(HipStream& stream, DeviceView x_bf16, DeviceView weight_u8,
                            DeviceView block_scale_f8, float weight_scale_2, DeviceView out_buf,
                            uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32);

// NVFP4 embedding lookup: for each row r in [0, rows), looks up `token_ids[r]` in row-sharded
// `embed_tokens` covering `[vocab_begin, vocab_begin + vocab_local)`. Out-of-shard tokens write 0
// (so TP=2 can sum shards). When `apply_embed_norm` is true (target model), applies weightless
// RMSNorm(eps) to each row; when false (DFlash-2 drafter), writes raw dequantized BF16 embeddings.
Status launch_mg_embed_nvfp4(HipStream& stream, DeviceView token_ids_i32, DeviceView weight_u8,
                             DeviceView block_scale_f8, float weight_scale_2, DeviceView out_bf16,
                             uint32_t rows, uint32_t hidden_size, uint32_t vocab_begin,
                             uint32_t vocab_local, bool apply_embed_norm, float rms_eps);

// Dequantizes row slice `[row_begin, row_begin + nrows)` of NVFP4 weight[total_N, K] into dense
// BF16 `out_bf16[nrows, K]` using direct ModelOpt `weight_scale_2` multiplication (for hipBLASLt GEMM).
Status launch_mg_dequant_nvfp4_to_bf16(HipStream& stream, DeviceView weight_u8,
                                       DeviceView block_scale_f8, float weight_scale_2,
                                       DeviceView out_bf16, uint32_t row_begin, uint32_t nrows,
                                       uint32_t in_k);

// Writes `rows` K & V rows `[rows, num_kv_heads, head_dim]` into cache starting at logical position `pos0`.
// When `is_ring` is true (SWA layers), writes at slot `(pos0 + r) % cache_cap`; else linear `pos0 + r`.
// When `d_pos0` is valid, reads `*d_pos0` on the device (HipGraph-invariant).
Status launch_mg_kv_write(HipStream& stream, DeviceView k_step_bf16, DeviceView v_step_bf16,
                          DeviceView k_cache_bf16, DeviceView v_cache_bf16, uint32_t rows,
                          uint32_t num_kv_heads, uint32_t head_dim, uint32_t pos0,
                          uint32_t cache_cap, bool is_ring, DeviceView d_pos0 = {});

// Commits accepted (potentially non-contiguous) verify K/V rows indexed by device `d_path`
// (`[count, base_pos, path[0..count-1]]`) into `k_cache/v_cache` starting at `base_pos`.
// Launches fixed upper-bound `max_rows` grid with 1-instruction early exit (`r >= count`) for HipGraph invariance.
Status launch_mg_kv_commit_path(HipStream& stream, DeviceView k_step_bf16, DeviceView v_step_bf16,
                                DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                                DeviceView d_path_u32, uint32_t max_rows, uint32_t num_kv_heads,
                                uint32_t head_dim, uint32_t cache_cap, bool is_ring);

// Causal (or tree-masked) GQA attention + fused `sigmoid(gate)` output over historical KV cache + current step KV.
// For row `r` (logical position `pos = d_tree_depth ? d_tree_depth[r] : pos0 + r`):
//   - Historical keys `kp < pos0` are read from `k_cache/v_cache` (indexed `kp % cache_cap` if `!is_full`, else `kp`).
//   - Current-step keys `pos0 <= kp <= pos` are read from `k_step/v_step[step_row]` where `step_row = kp - pos0`
//     for linear chains or the `(kp - pos0)`-th set bit of `d_tree_ancestors[r]` for draft trees.
//   - Window: `[0, pos]` when `is_full`; `[max(0, pos + 1 - sliding_window), pos]` when `!is_full`.
Status launch_mg_gqa_attn(HipStream& stream, DeviceView q_bf16, DeviceView gate_bf16,
                          DeviceView k_step_bf16, DeviceView v_step_bf16,
                          DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                          DeviceView out_bf16, uint32_t rows, uint32_t num_heads,
                          uint32_t num_kv_heads, uint32_t head_dim, uint32_t pos0,
                          uint32_t cache_cap, uint32_t sliding_window, bool is_full,
                          DeviceView d_tree_depth = {}, DeviceView d_tree_ancestors = {});

// IEEE-strict Split-KV Wave32 GQA decode/verify attention + fused `sigmoid(gate)` (`head_dim == 128`).
// Zero LDS barriers in KV loop, 4 Q-heads per block sharing L0 KV loads, fixed upper-bound `kMgAttnMaxSplits`
// grid with 1-instruction early exit (HipGraph-invariant via `d_pos0` / `d_tree_depth` / `d_tree_ancestors`).
// Split boundaries depend ONLY on `(start_kp, q_pos)` -> 100% 0-bit-diff rows-exact between `R=1` decode and
// `R=2..16` linear OR branching-tree speculative verify!
// `split_partial_f32` must hold `rows * num_heads * kMgAttnMaxSplits * kMgAttnSplitStrideF` floats.
Status launch_mg_gqa_attn_splitk(HipStream& stream, DeviceView q_bf16, DeviceView gate_bf16,
                                 DeviceView k_step_bf16, DeviceView v_step_bf16,
                                 DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                                 DeviceView split_partial_f32, DeviceView out_bf16,
                                 uint32_t rows, uint32_t num_heads, uint32_t num_kv_heads,
                                 uint32_t head_dim, uint32_t pos0, uint32_t cache_cap,
                                 uint32_t sliding_window, bool is_full, DeviceView d_pos0 = {},
                                 DeviceView d_tree_depth = {}, DeviceView d_tree_ancestors = {});

// Deterministic greedy argmax per row over F32 logits `[rows, vocab_local]` (NaN -> -inf, ties prefer lowest ID).
// Writes global token ID `vocab_offset + best_col` into `out_ids_i32[rows]` and value into `out_vals_f32[rows]`.
Status launch_mg_argmax_f32(HipStream& stream, DeviceView logits_f32, DeviceView out_ids_i32,
                            DeviceView out_vals_f32, uint32_t rows, uint32_t vocab_local,
                            uint32_t vocab_offset);

// Elementwise BF16 add: dst[i] = bf16(f32(dst[i]) + f32(src[i])).
Status launch_mg_bf16_add_inplace(HipStream& stream, DeviceView dst_bf16, DeviceView src_bf16,
                                  uint32_t count);

// ---- Wave 7 decode fusion ------------------------------------------------------------------------------------

inline constexpr uint32_t kMgW7MaxGemvTargets = 4u;

struct MgGemvTarget {
    DeviceView weight_u8;
    DeviceView block_scale_f8;
    float      weight_scale_2 = 0.0f;
    DeviceView out_bf16;       // [rows, out_n]; unused (may be empty) for the gate / up inputs of the SwiGLU kernel
    uint32_t   out_n = 0u;
};

// Up to 4 NVFP4 GEMVs over one activation in one dispatch per tile variant (BF16 outputs). Each output is 0-bit
// identical to `launch_mg_nvfp4_gemv` with the same weight.
Status launch_mg_nvfp4_gemv_multi(HipStream& stream, DeviceView x_bf16, std::span<const MgGemvTarget> targets,
                                  uint32_t rows_m, uint32_t in_k);

// out = bf16(silu(bf16(gate @ x)) * bf16(up @ x)), 0-bit identical to two GEMVs + `launch_mg_swiglu`.
// Only for shapes using the BN=64 tile (`!mg_w7_gemv_uses_splitk(out_n, in_k)`).
Status launch_mg_nvfp4_gate_up_swiglu(HipStream& stream, DeviceView x_bf16, const MgGemvTarget& gate,
                                      const MgGemvTarget& up, DeviceView out_bf16, uint32_t rows_m, uint32_t in_k);

// Bytes per token row inside a parity slot of the fused AllReduce state.
constexpr uint64_t mg_w7_ar_row_stride(uint32_t cols) noexcept {
    return (static_cast<uint64_t>(cols) * sizeof(uint16_t) + 255ULL) & ~255ULL;
}

struct MgArNormArgs {
    DeviceView proj;     // BF16 [rows, cols]: this rank's partial (with AR) or the full projection (without)
    DeviceView sum_out;  // BF16 [rows, cols]: AllReduce result (with AR only)
    DeviceView w_post;   // post-attention / post-FFN RMSNorm weight
    DeviceView h;        // residual stream, updated in place
    DeviceView w_next;   // next RMSNorm weight (empty: skip)
    DeviceView next_out; // next RMSNorm output (empty: skip; may alias sum_out)
    uint32_t   rows     = 0u;
    uint32_t   cols     = 0u;
    float      post_eps = 0.0f;
    float      next_eps = 0.0f;
};

// [P2P AllReduce ->] h = bf16(h + centered_rmsnorm(sum, w_post)) [-> next_out = centered_rmsnorm(h, w_next)].
// `ar` must be a state used ONLY by this kernel (nullptr = single rank); at most 16 rows.
Status launch_mg_ar_norm(HipStream& stream, const k_p2p::P2PAllReduceState* ar, const MgArNormArgs& args);

} // namespace magneto::muse_glimmer
