#pragma once

// models/nemochonk/kernels/nemochonk_mqa_wmma.hpp -- NemoChonk DSA MQA (NoPE, 1 KV head) prefill on BF16 WMMA
// (gfx1201 wave32). The kernels live in nemochonk_mqa_wmma.hip, a `*_wmma*` TU => fast-math (-ffast-math
// -ffp-contract=fast, cmake/HipR9700.cmake).
//
// PURE C++20 (AGENTS.md rule 3): zero HIP / ROCm headers, zero device code. HipGraph-capturable: no host reads of device
// data, no allocations; fixed upper-bound grids whose surplus blocks / tokens exit on device.
//
// Contract: identical to launch_dsa_sparse_mqa (nemochonk_dsa_moe.hpp) -- same parameters, layouts, paged-KV rules and
// per-token dense / sparse selection:
//   token t is DENSE iff topk_pos is invalid OR tok_pos[t] + 1 <= topk (all j in [0, tok_pos[t]]), else SPARSE (the valid
//   j = topk_pos[t, i], 0 <= j <= tok_pos[t], duplicates counted as listed); padding tokens (tok_pos < 0, tok_slot < 0
//   or outside the page table) and rows without a valid position are written as zeros.
// Numerics: attention is BF16 WMMA ONLY (`v_wmma_f32_16x16x16_bf16`, FP32 accumulation); never FP8 WMMA. Scores
// s = attn_scale * (q . k) and the online softmax (running max / sum, rescale) are FP32. Q and K are exact BF16 WMMA
// operands; P enters P V as an exact-ish (hi, lo) BF16 split (2 WMMAs, ~2^-16 relative). FP8 E4M3FN KV slabs are
// dequantized in registers: every E4M3 byte is decoded EXACTLY to BF16 (E4M3 is a subset of BF16) and the per-row F32
// scale is applied in FP32 -- k_scale[j] to the FP32 score column j, v_scale[j] to P[:, j] before its (hi, lo) split --
// which equals dequantize-then-dot without an extra BF16 rounding of x * scale. Results are NOT bit-identical to
// launch_dsa_sparse_mqa (different summation order); they match it within max_abs_diff <= 2e-2, rel_l2 <= 2e-3.
//
// Kernels (both launched when topk_pos is valid; each handles only its own tokens, decided on device):
//   dense : one 256-thread block (8 waves = 8 local Q heads) per (16 consecutive token rows, 8-head group). Every 32-key
//           K / V^T tile is staged ONCE in LDS and shared by 16 tokens x 8 heads (16x KV bandwidth reduction vs per-token
//           SIMT). Tokens of different slots inside one 16-row tile are processed slot group by slot group (rows of
//           other slots fully masked); keys run to the group's max position with a per-row causal mask.
//           S^T = K Q^T (accumulator lane = query column) is directly the B operand of O^T += V^T P^T, so P never leaves
//           registers. LDS 21.3 KiB (K tile and V^T tile share one union).
//   sparse: one 256-thread block per (sparse token, 8-head group): the 8 heads are rows 0..7 of a 16-row WMMA tile
//           (rows 8..15 zero), 32 gathered keys per tile from topk_pos[t, :]; S^T split over (key half, 64-dim slice)
//           waves and reduced in LDS in a fixed order, O^T split over d (32 dims / wave). LDS 42.3 KiB.
// Barriers are LDS-only (s_wait_dscnt 0; s_barrier, no global_inv).

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcMqaWmmaHeadDim   = 256u; // kv_head_dim
inline constexpr uint32_t kNcMqaWmmaHeadGroup = 8u;   // Q heads per block (H_local = 8 on NemoChonk)
inline constexpr uint32_t kNcMqaWmmaBQ        = 16u;  // dense: query tokens per block
inline constexpr uint32_t kNcMqaWmmaBK        = 32u;  // keys per K / V tile

// True iff launch_dsa_mqa_prefill_wmma supports this geometry (otherwise use launch_dsa_sparse_mqa).
inline constexpr bool dsa_mqa_prefill_wmma_supported(uint32_t num_q_heads_local, uint32_t kv_head_dim) noexcept {
    return kv_head_dim == kNcMqaWmmaHeadDim && num_q_heads_local >= kNcMqaWmmaHeadGroup &&
           num_q_heads_local % kNcMqaWmmaHeadGroup == 0u && num_q_heads_local / kNcMqaWmmaHeadGroup <= 65535u;
}

// [NC-W10] Grouped union-merge sparse MQA rollback knob (default ON; MAGNETO_NO_NC_W10_MQA_GROUPED=1 disables).
bool nc_w10_mqa_grouped_enabled() noexcept;
void nc_set_w10_mqa_grouped_override_for_test(int mode) noexcept;

// [NC-W10] BF16 WMMA DSA indexer scoring rollback knob (default ON; MAGNETO_NO_NC_W10_IDX_WMMA=1 disables).
bool nc_w10_idx_wmma_enabled() noexcept;
void nc_set_w10_idx_wmma_override_for_test(int mode) noexcept;

// [R3] Sparse MQA kHG=16 + indexer Q-hoist rollback knob (default ON; MAGNETO_NO_NC_R3_MQA_HG16=1 disables).
bool nc_r3_mqa_hg16_enabled() noexcept;
void nc_set_r3_mqa_hg16_override_for_test(int mode) noexcept;

// True iff launch_dsa_indexer_scores_wmma supports this indexer geometry (1 <= H <= 8, D % 16 == 0, 16 <= D <= 128).
inline constexpr bool dsa_indexer_scores_wmma_supported(uint32_t idx_n_heads, uint32_t idx_head_dim) noexcept {
    return idx_n_heads >= 1u && idx_n_heads <= 8u && idx_head_dim >= 16u && idx_head_dim <= 128u &&
           (idx_head_dim % 16u) == 0u;
}

// Drop-in replacement for launch_dsa_sparse_mqa (same parameters and semantics; see above). q BF16
// [T, num_q_heads_local * 256], out BF16 [T, num_q_heads_local * 256]; k_slab / v_slab [num_pages][page_tokens][256] BF16,
// or U8 E4M3FN when k_scale_f32 / v_scale_f32 (F32 [num_pages * page_tokens]) are valid. Requires
// dsa_mqa_prefill_wmma_supported(...) (else Unsupported), q / out / BF16 slabs 16 B aligned, FP8 slabs 8 B aligned.
// When `topk_sorted_unique` is true (always true for `launch_dsa_indexer_topk` output) and `nc_w10_mqa_grouped_enabled()`,
// dispatches the [NC-W10] 16-query union-merged grouped sparse kernel (`k_nc_mqa_sparse_wmma_grouped`).
Status launch_dsa_mqa_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                                   DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                                   DeviceView topk_pos_i32, DeviceView out_bf16, uint32_t num_tokens,
                                   uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                                   uint32_t kv_head_dim, uint32_t topk, float attn_scale, DeviceView k_scale_f32 = {},
                                   DeviceView v_scale_f32 = {}, bool topk_sorted_unique = false);

// [NC-W10] Tiled BF16 WMMA Lightning Indexer scoring (Pass A only; follow with `launch_dsa_indexer_select`):
//   score(t, j) = sum_{h=0..H-1} (w_idx[t, h] * weights_scale) * max(0, q_idx[t, h] . ik_slab[slot_t, j])
// for every live sparse token (L = min(tok_pos[t] + 1, scores_stride) > topk) and 0 <= j < L (-inf on unmapped pages).
// Stages K [64][D] once per 32-query x 64-key block (32x less IK traffic) and runs native BF16 WMMA (`16x16x16`) with
// FP32 accumulation. Requires `dsa_indexer_scores_wmma_supported(idx_n_heads, idx_head_dim)`, q_idx 16 B aligned,
// idx_k_slab 16 B (BF16) / 8 B (FP8) aligned. HipGraph-capturable.
Status launch_dsa_indexer_scores_wmma(HipStream& stream, DeviceView q_idx_bf16, DeviceView w_idx_bf16,
                                      DeviceView idx_k_slab, DeviceView page_table_i32, DeviceView tok_slot_i32,
                                      DeviceView tok_pos_i32, DeviceView scores_scratch_f32, uint32_t scores_stride,
                                      uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                      uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk, float weights_scale,
                                      DeviceView idx_k_scale_f32 = {});

} // namespace magneto::nemochonk
