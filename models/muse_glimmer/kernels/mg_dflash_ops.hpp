#pragma once

// models/muse_glimmer/kernels/mg_dflash_ops.hpp — Pure-C++20 host launcher declarations for
// Muse-Glimmer-1.5 DFlash-2 assistant AMD RDNA 4 (gfx1201, wave32) IEEE-strict HIP kernels.
// Zero `<hip/hip_runtime.h>` leakage; implementations live in `mg_dflash_ops.hip`.

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::muse_glimmer {

inline constexpr uint32_t kMgDfTopK          = 16u;
inline constexpr uint32_t kMgDfTopChunks     = 64u;
inline constexpr uint32_t kMgDfMaxRank       = 512u;
inline constexpr uint32_t kMgDfAttnMaxSplits = 8u;
inline constexpr uint32_t kMgDfSplitStrideF  = 130u; // 128 O dims + m + l

// Copies post-layer residual `h_bf16[rows, hidden]` into interleaved `taps_bf16[rows, num_taps * hidden]`
// at tap column `tap_idx`.
Status launch_mg_df_capture_tap(HipStream& stream, DeviceView h_bf16, DeviceView taps_bf16,
                                uint32_t rows, uint32_t hidden, uint32_t tap_idx, uint32_t num_taps);

// Gathers non-contiguous accepted rows from `taps_in[>=16, row_elems]` indexed by device `d_path_u32`
// (`[count, base_pos, path[0..count-1]]`) into contiguous `taps_out[max_rows, row_elems]`.
Status launch_mg_df_gather_taps(HipStream& stream, DeviceView taps_in_bf16, DeviceView d_path_u32,
                                DeviceView taps_out_bf16, uint32_t max_rows, uint32_t row_elems);

// Grouped dynamic conv (`conv_k` in {1, 2}, `conv_g = 16`, `side` in {0, 1}).
// When `add_to_res` is false: writes `out_bf16[rows, hidden]`.
// When `add_to_res` is true:  `out_bf16[i] = bf16(f32(out_bf16[i]) + f32(bf16(y)))`.
Status launch_mg_df_dyn_conv(HipStream& stream, DeviceView x_bf16, DeviceView kp_bf16,
                             DeviceView base_bf16, DeviceView out_bf16, uint32_t rows,
                             uint32_t hidden, uint32_t conv_k, uint32_t conv_g, uint32_t side,
                             bool add_to_res);

// Weighted Q/K Standard RMSNorm + NeoX RoPE + KV ring write.
// When `q_heads == 0` (context ingest), only K/V are normed/rotated and written to the ring.
// When `d_pos0` is valid, reads `*d_pos0` on the device (HipGraph-invariant).
Status launch_mg_df_qk_norm_rope_ring(HipStream& stream, DeviceView q_in_bf16, DeviceView k_in_bf16,
                                      DeviceView v_in_bf16, DeviceView q_norm_bf16,
                                      DeviceView k_norm_bf16, DeviceView q_out_bf16,
                                      DeviceView k_ring_bf16, DeviceView v_ring_bf16,
                                      uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                                      uint32_t head_dim, uint32_t pos0, uint32_t ring_cap,
                                      float eps, float rope_theta, DeviceView d_pos0 = {});

// Non-causal (or causal) sliding-window block attention over drafter KV ring `[ctx_lo .. pos0 + rows)`.
Status launch_mg_df_block_attn(HipStream& stream, DeviceView q_bf16, DeviceView k_ring_bf16,
                               DeviceView v_ring_bf16, DeviceView out_bf16, uint32_t rows,
                               uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                               uint32_t pos0, uint32_t ring_cap, uint32_t window, bool is_causal);

// IEEE-strict Split-KV Wave32 sliding-window block attention (`head_dim == 128`, HipGraph-invariant via `d_pos0`).
// `split_partial_f32` must hold `rows * q_heads * kMgDfAttnMaxSplits * kMgDfSplitStrideF` floats.
Status launch_mg_df_block_attn_splitk(HipStream& stream, DeviceView q_bf16, DeviceView k_ring_bf16,
                                      DeviceView v_ring_bf16, DeviceView split_partial_f32,
                                      DeviceView out_bf16, uint32_t rows, uint32_t q_heads,
                                      uint32_t kv_heads, uint32_t head_dim, uint32_t pos0,
                                      uint32_t ring_cap, uint32_t window, bool is_causal,
                                      DeviceView d_pos0 = {});

// Exact BF16 linear `x[rows, in_k] @ w[out_n, in_k]^T -> out[rows, out_n]` (BF16 or F32).
Status launch_mg_df_bf16_linear(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                DeviceView out_buf, uint32_t rows, uint32_t out_n, uint32_t in_k,
                                bool out_is_f32);

// Two-stage deterministic Top-16 `(id, val)` extraction over `logits_f32[rows, vocab_local]`
// (ties prefer lower global ID; NaN -> -inf). Writes `[rows, 16]` into `out_ids_i32` / `out_vals_f32`.
// `scratch_ids` must hold `kMgDfTopChunks * rows * 16` i32s; `scratch_vals` same count of f32s.
Status launch_mg_df_top16(HipStream& stream, DeviceView logits_f32, DeviceView scratch_ids,
                          DeviceView scratch_vals, DeviceView out_ids_i32, DeviceView out_vals_f32,
                          uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset);

// Packs rank-local Top-16 `(ids, vals)` `[rows, 16]` into half `rank` (`0` or `1`) of `p2p_f32`
// (`4 * rows * 16` floats: `[rank0_vals, rank0_ids_f32, rank1_vals, rank1_ids_f32]`), zeroing the other half
// so a single P2P F32 AllReduce synchronizes both ranks inside a paired HipGraph. Exact for `vocab <= 2^24`.
Status launch_mg_df_top16_pack_p2p(HipStream& stream, DeviceView ids_i32, DeviceView vals_f32,
                                   DeviceView p2p_f32, uint32_t rows, uint32_t rank);

// Merges the all-reduced `p2p_f32` (`4 * rows * 16` floats) into global sorted Top-16 `(out_ids, out_vals)`.
Status launch_mg_df_top16_merge_tp2(HipStream& stream, DeviceView p2p_f32, DeviceView out_ids_i32,
                                    DeviceView out_vals_f32, uint32_t rows);

// Sequential DFlash-2 candidate selector over `draft_k` rows (1..15).
// `hp_f32`: [draft_k, rank], `pcb_bf16`/`scb_bf16`: [>= vocab_size, rank],
// `cand_ids_i32`/`cand_vals_f32`: [draft_k, 16].
// When `d_anchor_token` is valid, reads `d_anchor_token[0]` on device (HipGraph-invariant).
// Output `out_pack_i32` (33 ints): [0] = nk, [1..16] = selected token IDs, [17..32] = float-bits probs.
Status launch_mg_df_selector(HipStream& stream, DeviceView hp_f32, DeviceView pcb_bf16,
                             DeviceView scb_bf16, DeviceView cand_ids_i32, DeviceView cand_vals_f32,
                             int32_t anchor_token, uint32_t draft_k, uint32_t vocab_size,
                             uint32_t rank, float output_multiplier, float softcap,
                             DeviceView out_pack_i32, DeviceView d_anchor_token = {});

// Full DFlash-2 candidate transition lattice over `draft_k` depths (1..15) for 16-node draft tree construction.
// Writes `out_scores_f32[draft_k, 16, 16]` where entry `[s, pred_col, j]` is the selector logit for
// transitioning from predecessor `anchor` (at `s == 0, pred_col == 0`) or `cand_ids[s - 1, pred_col]`
// (at `s >= 1`) to candidate `cand_ids[s, j]`.
Status launch_mg_df_lattice(HipStream& stream, DeviceView hp_f32, DeviceView pcb_bf16,
                            DeviceView scb_bf16, DeviceView cand_ids_i32, DeviceView cand_vals_f32,
                            int32_t anchor_token, uint32_t draft_k, uint32_t vocab_size,
                            uint32_t rank, float output_multiplier, float softcap,
                            DeviceView out_scores_f32, DeviceView d_anchor_token = {});

} // namespace magneto::muse_glimmer
