#pragma once

// models/nemochonk/kernels/nemochonk_dsa_moe.hpp -- NemoChonk (`nemochonk`) DSA sparse-MQA, lightning indexer,
// Clamped ReLU^2, sigmoid top-K router and OCP MXFP4 (E2M1 + UE8M0 block-32) Shortcut Latent MoE kernels.
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header. The kernels live in nemochonk_dsa_moe.hip, which is NOT named
// `*_wmma*` and therefore compiles IEEE-strict (`-fno-fast-math -ffp-contract=off`, cmake/HipR9700.cmake).
//
// Conventions (all launchers):
//   * BF16 tensors are raw uint16 bit patterns (RNE on store, NaN -> quiet NaN). F32 / I32 are native.
//   * Every launcher validates shapes / view sizes / alignment and returns Status::Err(InvalidArgument | Unsupported)
//     instead of aborting. `num_tokens == 0` (or `num_elems == 0`) is a no-op returning Ok (no zero-size launch).
//   * HipGraph-safe: no host reads of device data; grids are sized from host-known upper bounds and the kernels
//     early-exit on device (`tok_pos`, `tok_slot`, page-table entries). No allocations.
//   * Determinism: every output element has a fixed FP32 summation order (no float atomics); T <= 16 and T > 16 paths
//     of the MoE produce bit-identical results (they differ only in rows-per-wave tiling).
//   * Attention is BF16 x BF16 -> FP32 accumulation only (never FP8).
//   * Paged KV: `tok_slot[t] < 0` or `tok_pos[t] < 0` marks a padding token (skipped / zero output); page-table entries
//     outside [0, num_pages) are skipped. `num_pages` is derived from the slab view sizes, `num_slots` from the
//     page-table view size (`page_table.size / (4 * max_pages_per_slot)`).

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// ---- Limits enforced by the launchers ---------------------------------------------------------------------------
inline constexpr uint32_t kNcRouterMaxExperts        = 512u;  // router: one wave per token, E / 32 keys per lane
inline constexpr uint32_t kNcRouterMaxTopk           = 32u;   // router: winner k is held by lane k
inline constexpr uint32_t kNcMoeDecodeMaxTokens      = 16u;   // T <= 16: decode tiling; T > 16: prefill tiling
inline constexpr uint32_t kNcMoeMaxDim               = 4096u; // k_in, n_inter_local (F32 LDS staging of one input row)
inline constexpr uint32_t kNcIdxMaxHeads             = 8u;    // indexer idx_n_heads
inline constexpr uint32_t kNcIdxMaxHeadDim           = 256u;  // indexer idx_head_dim (multiple of 8)
inline constexpr uint32_t kNcMqaSplitkMaxTokens      = 16u;   // [NC-W5] Split-K DSA decode MQA token cap
inline constexpr uint32_t kNcMqaSplitkSplits         = 16u;   // [NC-W5] fixed split count across T=1..16 (rows_exact)
inline constexpr uint32_t kNcMoeSmallDedupMinTokens  = 2u;    // [NC-W5] small-M deduplicated MXFP4 MoE min tokens
inline constexpr uint32_t kNcMoeSmallDedupMaxTokens  = 32u;   // [NC-W5] small-M deduplicated MXFP4 MoE max tokens
inline constexpr uint32_t kNcMoeSmallDedupTileM      = 4u;    // [NC-W5] pairs processed per weight-reuse register tile
inline constexpr uint32_t kNcMoeSmallDedupMaxPairs   = 1024u; // [NC-W5] T * topk cap for 1-block LDS bucketing

// Exact workspace the SIMT MoE needs: the F32 stage-1 intermediate `inter[T * topk, n_inter_local]` followed by the
// F32 unweighted stage-2 partials `part[T * topk, k_in]` (reduced over k in a fixed order). `k_in` defaults to the
// kNcMoeMaxDim upper bound for callers that size the scratch before knowing the latent width.
inline constexpr uint64_t mxfp4_moe_workspace_bytes(uint32_t num_tokens, uint32_t topk, uint32_t n_inter_local,
                                                    uint32_t k_in = kNcMoeMaxDim) noexcept {
    return uint64_t(num_tokens) * uint64_t(topk) * (uint64_t(n_inter_local) + uint64_t(k_in)) * 4u;
}

// Grouped (expert-sorted) WMMA MoE prefill tile height (rows of sorted (token, k) pairs per tile).
inline constexpr uint32_t kNcMoeTileM = 32u;

// Upper bound on the number of (expert, 32-pair) tiles of P pairs over E experts: sum_e ceil(c_e / 32) <=
// floor(P / 32) + min(E, P).
inline constexpr uint64_t mxfp4_moe_grouped_max_tiles(uint64_t pairs, uint32_t num_experts) noexcept {
    return pairs / kNcMoeTileM + (pairs < num_experts ? pairs : uint64_t(num_experts));
}

// Exact workspace of `launch_mxfp4_moe_forward_grouped`, every region 256 B aligned:
//   inter F32 [P, n_inter] | part F32 [P, k_in] | sorted U32 [P] | pair_pos U32 [P] | cnt U32 [E] | offs U32 [E + 1] |
//   scal U32 [4] | tiles uint2 [max_tiles]
inline constexpr uint64_t nc_moe_align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }
inline constexpr uint64_t mxfp4_moe_grouped_workspace_bytes(uint32_t num_tokens, uint32_t topk, uint32_t n_inter_local,
                                                            uint32_t k_in, uint32_t num_experts) noexcept {
    const uint64_t P = uint64_t(num_tokens) * topk;
    return nc_moe_align256(P * n_inter_local * 4u) + nc_moe_align256(P * k_in * 4u) + 2u * nc_moe_align256(P * 4u) +
           nc_moe_align256(uint64_t(num_experts) * 4u) + nc_moe_align256((uint64_t(num_experts) + 1u) * 4u) +
           nc_moe_align256(16u) + nc_moe_align256(mxfp4_moe_grouped_max_tiles(P, num_experts) * 8u);
}

// Exact workspace of `launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter`, every region 256 B aligned:
//   inter_q U8 [P, n_inter] | inter_s F32 [P, n_inter / 32] | part F32 [P, k_in] | sorted U32 [P] |
//   pair_pos U32 [P] | cnt U32 [E] | offs U32 [E + 1] | scal U32 [4] | tiles uint2 [max_tiles]
// Cutting F32 `inter` (4 B/elem) to E4M3 + per-32 F32 scale (1.125 B/elem) shrinks `inter` ~3.56x, fitting a full
// 4096-row MoE pass (P=40960, I_local=2048, latent=768 -> 210.33 MiB) inside the existing 224 MiB MoE workspace.
inline constexpr uint64_t mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(uint32_t num_tokens, uint32_t topk,
                                                                     uint32_t n_inter_local, uint32_t k_in,
                                                                     uint32_t num_experts) noexcept {
    const uint64_t P = uint64_t(num_tokens) * topk;
    return nc_moe_align256(P * n_inter_local) + nc_moe_align256(P * (n_inter_local / 32u) * 4u) +
           nc_moe_align256(P * k_in * 4u) + 2u * nc_moe_align256(P * 4u) +
           nc_moe_align256(uint64_t(num_experts) * 4u) + nc_moe_align256((uint64_t(num_experts) + 1u) * 4u) +
           nc_moe_align256(16u) + nc_moe_align256(mxfp4_moe_grouped_max_tiles(P, num_experts) * 8u);
}

// Exact workspace bytes required for a single MoE chunk of `num_tokens` rows:
//   * e4m3_inter == true : `mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(...)`
//   * e4m3_inter == false: max(SIMT `mxfp4_moe_workspace_bytes`, grouped `mxfp4_moe_grouped_workspace_bytes` if grouped)
inline constexpr uint64_t mxfp4_moe_chunk_workspace_bytes(uint32_t num_tokens, uint32_t topk, uint32_t n_inter_local,
                                                          uint32_t k_in, uint32_t num_experts, bool grouped,
                                                          bool e4m3_inter) noexcept {
    if (e4m3_inter) {
        return mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(num_tokens, topk, n_inter_local, k_in, num_experts);
    }
    const uint64_t simt = mxfp4_moe_workspace_bytes(num_tokens, topk, n_inter_local, k_in);
    const uint64_t grp =
        grouped ? mxfp4_moe_grouped_workspace_bytes(num_tokens, topk, n_inter_local, k_in, num_experts) : 0u;
    return simt > grp ? simt : grp;
}

// Exact maximum MoE chunk row count `r` (either `cap = max(16, max_tokens)` when `cap` fits outright, or the largest
// multiple of 16 in `[16, cap]`) such that `mxfp4_moe_chunk_workspace_bytes(r, ...) <= budget_bytes` (floor 16).
// Monotone binary search avoids the `budget / bytes(1)` fixed-overhead overcharge that under-planned 4096 rows to 3968.
inline constexpr uint32_t mxfp4_moe_plan_chunk_rows(uint32_t max_tokens, uint64_t budget_bytes, uint32_t topk,
                                                    uint32_t n_inter_local, uint32_t k_in, uint32_t num_experts,
                                                    bool grouped, bool e4m3_inter) noexcept {
    const uint32_t cap = max_tokens > 16u ? max_tokens : 16u;
    if (mxfp4_moe_chunk_workspace_bytes(cap, topk, n_inter_local, k_in, num_experts, grouped, e4m3_inter) <=
        budget_bytes) {
        return cap;
    }
    uint32_t lo = 1u;
    uint32_t hi = cap / 16u;
    if (hi < 1u) hi = 1u;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo + 1u) / 2u;
        if (mxfp4_moe_chunk_workspace_bytes(mid * 16u, topk, n_inter_local, k_in, num_experts, grouped, e4m3_inter) <=
            budget_bytes) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo * 16u;
}

// [NC-W10] Stage-1 E4M3 + per-32 F32 scale `inter` rollback knob (default ON; MAGNETO_NO_NC_W10_MOE_E4M3_INTER=1 disables).
bool nc_w10_moe_e4m3_inter_enabled() noexcept;
void nc_set_w10_moe_e4m3_inter_override_for_test(int mode) noexcept;

// [R3] Grouped FP8 MoE optimizations (multi-CTA bucket + ReLU^2 zero-subblock skip + float4 reduce) rollback knob
// (default ON; MAGNETO_NO_NC_R3_MOE_OPT=1 disables).
bool nc_r3_moe_opt_enabled() noexcept;
void nc_set_r3_moe_opt_override_for_test(int mode) noexcept;

// [NC-W5] Exact scratch bytes for Split-K DSA decode MQA (`launch_dsa_sparse_mqa_splitk`), every region 256 B aligned:
//   partial_o F32 [T, Hq, S, hd] | partial_m F32 [T, Hq, S] | partial_l F32 [T, Hq, S]   (S = kNcMqaSplitkSplits = 16)
// For T=16, Hq=8, S=16, hd=256: 2,097,152 + 8,192 + 8,192 = 2,113,536 B (~2.02 MiB).
inline constexpr uint64_t nc_dsa_mqa_splitk_scratch_bytes(uint32_t max_tokens, uint32_t hq_local,
                                                          uint32_t hd) noexcept {
    const uint64_t slots = uint64_t(max_tokens) * uint64_t(hq_local) * uint64_t(kNcMqaSplitkSplits);
    return nc_moe_align256(slots * uint64_t(hd) * 4u) + 2u * nc_moe_align256(slots * 4u);
}

// [NC-W5] True iff small-M (`2 <= T <= 32`) expert-deduplicated MXFP4 MoE supports this routing geometry.
inline constexpr bool mxfp4_moe_small_dedup_supported(uint32_t num_tokens, uint32_t num_experts,
                                                      uint32_t topk) noexcept {
    return num_tokens >= kNcMoeSmallDedupMinTokens && num_tokens <= kNcMoeSmallDedupMaxTokens && num_experts >= 1u &&
           num_experts <= kNcRouterMaxExperts && topk >= 1u && topk <= kNcRouterMaxTopk &&
           uint64_t(num_tokens) * uint64_t(topk) <= kNcMoeSmallDedupMaxPairs;
}

// [NC-W5] Exact metadata scratch bytes for small-M (`2 <= T <= 32`) expert-deduplicated MXFP4 MoE
// (`launch_mxfp4_moe_small_dedup`), 256 B aligned regions (separate from workspace_f32 which holds inter + part):
//   unique_eid U32 [P] | bucket_off U32 [P] | bucket_cnt U32 [P] | pair_list U32 [P] | d_u_count U32 [4]
// For T=32, topk=10 (P=320): 4 * 1,280 + 256 = 5,376 B (5.25 KiB).
inline constexpr uint64_t nc_mxfp4_moe_small_dedup_scratch_bytes(uint32_t max_tokens, uint32_t topk) noexcept {
    const uint64_t P = uint64_t(max_tokens) * uint64_t(topk);
    return 4u * nc_moe_align256(P * 4u) + nc_moe_align256(16u);
}

// [NC-W5] Env knobs (read once and cached; test override wins: -1 = env/default, 0 = off, other = on):
//   MAGNETO_NC_MQA_SPLITK_W5    (default 1; "0" falls back to launch_dsa_sparse_mqa)
//   MAGNETO_NC_MOE_DEDUP_W5     (default 1; "0" falls back to launch_mxfp4_moe_forward)
//   MAGNETO_NC_DSA_CUTOFF_1PASS (default 1; "0" forces legacy 4-pass radix k_nc_idx_select)
bool nc_mqa_splitk_w5_enabled() noexcept;
void nc_set_mqa_splitk_w5_override_for_test(int mode) noexcept;
bool nc_moe_dedup_w5_enabled() noexcept;
void nc_set_moe_dedup_w5_override_for_test(int mode) noexcept;
bool nc_dsa_cutoff_1pass_enabled() noexcept;
void nc_set_dsa_cutoff_1pass_override_for_test(int mode) noexcept;
//   MAGNETO_NC_SPARSE_W2        exact (0-bit-diff) ReLU^2 activation-sparse Stage-2 W2: 0 = dense, 1 = skip all-zero 32-wide
//                               chunks (default), 2 = 1 + skip all-zero 4-wide groups. 2 is opt-in until an A/B on the
//                               real checkpoint: a wave only saves the ALU work that all 32 lanes skip together, and no
//                               weight reads. Test override: -1 = env / default, else the mode.
uint32_t nc_sparse_w2_mode() noexcept;
bool nc_sparse_w2_enabled() noexcept;
void nc_set_sparse_w2_override_for_test(int mode) noexcept;

// out[i] = bf16(pow(max(0.0f, clamp_scale * tanhf(f32(in[i]) / clamp_scale)), 2))   (clamp_scale > 0)
Status launch_clamped_relu2_bf16(HipStream& stream, DeviceView in_bf16, DeviceView out_bf16, uint64_t num_elems,
                                 float clamp_scale);

// Router top-K (NemoChonk: E=512, topk=10, routed_scale=3.16f, bias_on_logits=false).
// scores = sigmoid(logits_f32[t, e]); keys = bias_on_logits ? logits + bias : scores + bias; NaN keys -> +inf;
// order key desc, expert id asc (lower id wins ties); weights = scores[ids] / sum_k(scores[ids]) * routed_scale with the
// sum taken sequentially in k order (k = selection order). Requires 1 <= E <= 512, 1 <= topk <= min(32, E).
Status launch_moe_router_topk(HipStream& stream, DeviceView logits_f32, DeviceView biases_f32, DeviceView topk_ids_i32,
                              DeviceView topk_weights_f32, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                              float routed_scale, bool bias_on_logits);

// OCP MXFP4 E2M1 + UE8M0 block-32 dequant -> F32 [rows, packed_cols * 2]. Low nibble = col 2j, high nibble = col 2j+1.
// LUT {0,0.5,1,1.5,2,3,4,6,-0,-0.5,-1,-1.5,-2,-3,-4,-6}; scale = bit_cast<float>(uint32_t(scales_u8[row, blk]) << 23)
// (taken literally: u8 = 0 -> 0.0f, u8 = 255 -> +inf, so a 0-nibble in a 255-scaled block yields NaN).
// Requires packed_cols % 16 == 0 (whole 32-element blocks per row), packed 4 B and out 16 B aligned.
Status launch_mxfp4_dequant_to_f32(HipStream& stream, DeviceView packed_u8, DeviceView scales_ue8m0_u8, DeviceView out_f32,
                                   uint64_t rows, uint64_t packed_cols);

// Shortcut Latent MoE on MXFP4 experts. x_bf16 [T, k_in] (k_in = 768); w1_packed [E, n_inter_local, k_in/2] U8,
// w1_scale [E, n_inter_local, k_in/32]; w2_packed [E, k_in, n_inter_local/2], w2_scale [E, k_in, n_inter_local/32];
// workspace_f32 >= mxfp4_moe_workspace_bytes(T, topk, n_inter_local, k_in) bytes (16 B aligned).
// Stage1: inter[t,k,:] = clamped_relu2(x[t] @ W1[eid]^T, clamp_scale) (kept in F32).
// Stage2: part[t,k,:] = inter[t,k,:] @ W2[eid]^T (F32, T * topk * row_tiles workgroups);
// Reduce: out[t,:] = bf16(sum_k topk_weights[t,k] * part[t,k,:]) (k summed in ascending order).
// Pairs whose expert id is outside [0, E) contribute nothing. Requires k_in, n_inter_local multiples of 32 and
// <= kNcMoeMaxDim; packed weights 16 B aligned (one uint4 = one 32-element MXFP4 block per load).
// SIMT path, any T (the tiling depends only on k_in / n_inter_local, so every T gives bit-identical rows).
Status launch_mxfp4_moe_forward(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8, DeviceView w1_scale_u8,
                                DeviceView w2_packed_u8, DeviceView w2_scale_u8, DeviceView topk_ids_i32,
                                DeviceView topk_weights_f32, DeviceView workspace_f32, DeviceView out_bf16,
                                uint32_t num_tokens, uint32_t num_experts, uint32_t topk, uint32_t k_in,
                                uint32_t n_inter_local, float clamp_scale);

// [NC-W5] Small-M (`2 <= T <= 32`) expert-deduplicated MXFP4 decode MoE: 0-bit-diff vs `launch_mxfp4_moe_forward`.
// A 1-block GPU bucketing kernel groups duplicate expert ids into compact buckets of up to kNcMoeSmallDedupTileM (4)
// pairs in `dedup_scratch_u8` (sized by `nc_mxfp4_moe_small_dedup_scratch_bytes(T, topk)`, 16 B aligned). Stage 1 and
// stage 2 launch fixed upper-bound grids with a 1-instruction early exit (`u >= *d_u_count`), read each bucket's MXFP4
// weights and UE8M0 scales ONCE across up to 4 pairs using the exact `nc_mx_row_dot` K-order, and reduce via the same
// fixed-order `k_nc_moe_reduce`. HipGraph-capturable (zero host sync). Falls back cleanly to `launch_mxfp4_moe_forward`
// when `MAGNETO_NC_MOE_DEDUP_W5=0`, `T < 2`, `T > 32`, `E > 512`, `T * topk > 1024`, or `!dedup_scratch_u8.valid()`.
Status launch_mxfp4_moe_small_dedup(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                    DeviceView w1_scale_u8, DeviceView w2_packed_u8, DeviceView w2_scale_u8,
                                    DeviceView topk_ids_i32, DeviceView topk_weights_f32, DeviceView workspace_f32,
                                    DeviceView dedup_scratch_u8, DeviceView out_bf16, uint32_t num_tokens,
                                    uint32_t num_experts, uint32_t topk, uint32_t k_in, uint32_t n_inter_local,
                                    float clamp_scale);

// Grouped-expert prefill MoE (same contract / inputs / output as launch_mxfp4_moe_forward, different summation order:
// rows are NOT bit-identical to the SIMT path, |diff| ~ FP32 rounding). Zero host sync: one 512-thread bucketing
// kernel counts pairs per expert, scans and scatters pair ids into expert order and writes the (expert, m0) tile table
// on device; stage 1 / stage 2 are grouped BF16 WMMA (`v_wmma_f32_16x16x16_bf16`, FP32 accumulate) over 32-pair tiles
// with the MXFP4 weights (scale folded, exact) dequantized in registers ONCE per tile instead of once per pair; the F32
// stage-1 intermediate enters stage 2 as an exact hi + lo BF16 split (two WMMAs, ~16 mantissa bits); the F32 partials
// are combined in ascending k by the same reduce kernel as the SIMT path. Fixed upper-bound grids (graph capturable).
// workspace_u8 >= mxfp4_moe_grouped_workspace_bytes(T, topk, n_inter_local, k_in, E) (256 B aligned). Requires
// E <= kNcRouterMaxExperts, k_in % 128 == 0, n_inter_local % 128 == 0.
Status launch_mxfp4_moe_forward_grouped(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                        DeviceView w1_scale_u8, DeviceView w2_packed_u8, DeviceView w2_scale_u8,
                                        DeviceView topk_ids_i32, DeviceView topk_weights_f32, DeviceView workspace_u8,
                                        DeviceView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                        uint32_t k_in, uint32_t n_inter_local, float clamp_scale);

// FP8-WMMA grouped prefill MoE: same contract, inputs, output, workspace (mxfp4_moe_grouped_workspace_bytes, identical
// carve) and geometry predicate (mxfp4_moe_grouped_supported) as launch_mxfp4_moe_forward_grouped, which stays the
// BF16 fallback. Implemented in the fast-math TU nemochonk_moe_wmma.hip (on-device bucketing + k-ascending reduce as in
// the BF16 path). Both stages run native RDNA 4 `v_wmma_f32_16x16x16_fp8_fp8` (383 TF): the MXFP4 E2M1 nibbles become
// EXACT E4M3FN bytes (v_perm_b32, UE8M0 scale not folded); the activations (stage 1: BF16 x; stage 2: the F32
// clamped_relu2 intermediate) are quantized per (row, 32-element K block) to E4M3FN with scale = amax / 448 (RNE,
// clamped to +-448) while staging into LDS; each block's two WMMAs accumulate into a fresh FP32 tile that is added as
// acc += blk * (sc_w * sc_x). UE8M0 0 / 255 keep the SIMT literal semantics (0.0f / +inf); NaN / inf activations
// propagate through the FP32 block scale (no E4M3FN NaN byte is ever produced). Expected error vs the F32 SIMT path is
// dominated by the two E4M3 activation roundings (~2-4% relative L2 on Gaussian activations), NOT bit-comparable.
Status launch_mxfp4_moe_forward_grouped_fp8(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                            DeviceView w1_scale_u8, DeviceView w2_packed_u8, DeviceView w2_scale_u8,
                                            DeviceView topk_ids_i32, DeviceView topk_weights_f32,
                                            DeviceView workspace_u8, DeviceView out_bf16, uint32_t num_tokens,
                                            uint32_t num_experts, uint32_t topk, uint32_t k_in, uint32_t n_inter_local,
                                            float clamp_scale);

// [NC-W10] FP8-WMMA grouped prefill MoE with E4M3 + per-32 F32 scale `inter` written directly in the Stage-1 epilogue
// (in the exact `{0, 2, 4, 6, 1, 3, 5, 7}` fragment K order and IEEE amax/448 block scale that Stage 2's quantizer
// computed -> 0-bit identical output & Stage-2 `part` vs `launch_mxfp4_moe_forward_grouped_fp8`, while cutting `inter`
// VRAM & traffic ~3.56x and removing Stage-2 activation quantization). Requires `workspace_u8 >=
// mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(T, topk, n_inter_local, k_in, E)` (256 B aligned).
Status launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                                       DeviceView w1_scale_u8, DeviceView w2_packed_u8,
                                                       DeviceView w2_scale_u8, DeviceView topk_ids_i32,
                                                       DeviceView topk_weights_f32, DeviceView workspace_u8,
                                                       DeviceView out_bf16, uint32_t num_tokens, uint32_t num_experts,
                                                       uint32_t topk, uint32_t k_in, uint32_t n_inter_local,
                                                       float clamp_scale);

// True iff launch_mxfp4_moe_forward_grouped (and launch_mxfp4_moe_forward_grouped_fp8) supports this geometry.
inline constexpr bool mxfp4_moe_grouped_supported(uint32_t num_experts, uint32_t k_in, uint32_t n_inter_local) noexcept {
    return num_experts >= 1u && num_experts <= kNcRouterMaxExperts && k_in % 128u == 0u && n_inter_local % 128u == 0u &&
           k_in <= kNcMoeMaxDim && n_inter_local <= kNcMoeMaxDim && k_in > 0u && n_inter_local > 0u;
}

// Paged DSA KV + indexer K write. k_slab / v_slab [num_pages][page_tokens][kv_head_dim] BF16 (1 kv head);
// idx_k_slab [num_pages][page_tokens][idx_head_dim] BF16; page_table I32 [num_slots][max_pages_per_slot].
// Row for token t: page_table[tok_slot[t], tok_pos[t] / page_tokens], offset tok_pos[t] % page_tokens.
// FP8 E4M3FN KV (all three scale views valid): the slabs are U8 [num_pages][page_tokens][dim] and every cached row r
// gets an F32 scale scale[r] = amax(row) / 448 (row index r = page * page_tokens + offset); stored byte =
// e4m3(clamp(x * 448 / amax, +-448)) (RNE). Dims must be multiples of 8. STORAGE ONLY: every consumer dequantizes
// (byte -> F32 * scale) before any dot product / softmax / PV accumulation, which stay FP32.
Status launch_dsa_kv_cache_write(HipStream& stream, DeviceView k_bf16, DeviceView v_bf16, DeviceView idx_k_bf16,
                                 DeviceView k_slab, DeviceView v_slab, DeviceView idx_k_slab, DeviceView page_table_i32,
                                 DeviceView tok_slot_i32, DeviceView tok_pos_i32, uint32_t num_tokens,
                                 uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t kv_head_dim,
                                 uint32_t idx_head_dim, DeviceView k_scale_f32 = {}, DeviceView v_scale_f32 = {},
                                 DeviceView idx_k_scale_f32 = {});

// Lightning indexer over causal positions [0, tok_pos[t]]. q_idx [T, idx_n_heads, idx_head_dim] BF16;
// w_idx [T, idx_n_heads] BF16. score(t,j) = sum_h (w_idx[t,h] * weights_scale) * max(0, dot(q_idx[t,h], k_cache[slot,j]))
// (FP32, h summed in ascending order). Let L = min(tok_pos[t] + 1, scores_stride) (0 for padding tokens):
//   * L <= topk: out[t, i] = (i < L ? i : -1).
//   * else: the `topk` highest-scoring positions (score desc, position asc on ties), written in ASCENDING position
//     order (so "all selected" reproduces the dense order exactly). NaN scores rank below every other score, -0 == +0,
//     positions whose page-table entry is invalid score -inf.
// scores_scratch_f32 [num_tokens, scores_stride] F32 (caller sizes scores_stride >= max_model_len; no allocs while
// serving). Requires 1 <= idx_n_heads <= 8, idx_head_dim % 8 == 0 and <= 256, idx_k_slab 16 B aligned.
Status launch_dsa_indexer_topk(HipStream& stream, DeviceView q_idx_bf16, DeviceView w_idx_bf16, DeviceView idx_k_slab,
                               DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                               DeviceView scores_scratch_f32, uint32_t scores_stride, DeviceView out_topk_pos_i32,
                               uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                               uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk, float weights_scale,
                               DeviceView idx_k_scale_f32 = {});   // valid => FP8 E4M3FN idx_k_slab (see kv write)

// Select-only stage of the lightning indexer on pre-populated `scores_scratch_f32 [num_tokens, scores_stride]` F32.
// Exact 0-bit-diff semantics as `launch_dsa_indexer_topk`: L = min(tok_pos[t] + 1, scores_stride) (0 if padding or
// tok_slot[t] outside [0, num_slots)); L <= topk -> 0..L-1 then -1; else topk highest-scoring positions (score desc,
// position asc on ties) emitted in strictly ascending position order. `use_1pass = true` dispatches the 1-pass sampled
// block-cutoff kernel (`k_nc_idx_select_sampled`); `false` dispatches the legacy 4-pass radix kernel (`k_nc_idx_select`).
Status launch_dsa_indexer_select(HipStream& stream, DeviceView scores_scratch_f32, DeviceView tok_slot_i32,
                                 DeviceView tok_pos_i32, DeviceView out_topk_pos_i32, uint32_t num_tokens,
                                 uint32_t scores_stride, uint32_t topk, uint32_t num_slots, bool use_1pass);

// Sparse / dense BF16 MQA (NoPE). q [T, num_q_heads_local * kv_head_dim] BF16. If topk_pos_i32 is invalid (null / empty
// view) OR tok_pos[t] + 1 <= topk: dense over all j in [0, tok_pos[t]]. Else gather the valid j (0 <= j <= tok_pos[t])
// from topk_pos_i32[t, 0..topk-1]. Scores scaled by attn_scale (0.0625f), exact online softmax in FP32 (split-KV over
// the waves of one workgroup, merged in fixed wave order), output BF16 [T, num_q_heads_local * kv_head_dim]; rows with no
// valid position are written as zeros. Requires kv_head_dim in {128, 256}; q / k_slab / v_slab 16 B aligned.
// If optional `splitk_scratch_f32` is valid, `1 <= T <= kNcMqaSplitkMaxTokens`, and `nc_mqa_splitk_w5_enabled()`,
// dispatches to `launch_dsa_sparse_mqa_splitk`.
Status launch_dsa_sparse_mqa(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                             DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                             DeviceView topk_pos_i32, DeviceView out_bf16, uint32_t num_tokens,
                             uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                             uint32_t kv_head_dim, uint32_t topk, float attn_scale, DeviceView k_scale_f32 = {},
                             DeviceView v_scale_f32 = {}, DeviceView splitk_scratch_f32 = {});

// [NC-W5] Split-K DSA decode MQA for `1 <= T <= 16` (both BF16 and FP8 E4M3FN KV, both dense and sparse).
// Splits each token's `[0, n_item)` range across a fixed `kNcMqaSplitkSplits = 16` splits (independent of `T` ->
// 0-bit-diff `rows_exact` across all `T = 1..16`; HipGraph-safe, grid determined purely from host-known `T` and `Hq`).
// Pass 1 (`k_nc_mqa_splitk`) writes per-split FP32 `(o[hd], m, l)` into `scratch_f32` (sized by
// `nc_dsa_mqa_splitk_scratch_bytes(T, num_q_heads_local, kv_head_dim)`, 16 B aligned; empty splits write `m=-inf, l=0,
// o=0`); Pass 2 (`k_nc_mqa_splitk_reduce`) merges splits in fixed ascending `s = 0..15` order in FP32 -> BF16 `out`.
// Falls back cleanly to `launch_dsa_sparse_mqa` when `MAGNETO_NC_MQA_SPLITK_W5=0`, `T > 16`, or `!scratch_f32.valid()`.
Status launch_dsa_sparse_mqa_splitk(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                                    DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                                    DeviceView topk_pos_i32, DeviceView scratch_f32, DeviceView out_bf16,
                                    uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                    uint32_t num_q_heads_local, uint32_t kv_head_dim, uint32_t topk, float attn_scale,
                                    DeviceView k_scale_f32 = {}, DeviceView v_scale_f32 = {});

} // namespace magneto::nemochonk
