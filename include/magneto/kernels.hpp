#pragma once

// include/magneto/kernels.hpp — Frozen ROCm/HIP (`gfx1201`) Kernel Dispatch Contracts
//
// Pure C++20 header (ZERO HIP runtime headers). All GPU buffers are `DeviceView`.
// Implemented across `core/kernels/*.{hip,cpp}` (arch-agnostic: attention, sampler, KV ops, GEMV/GEMM)
// and the inkling2 model module's kernels (loop ops, MoE NVFP4/MXFP8/EXL3/FITQ, DFlash2).
// The shapes in the comments below are the inkling2 (`inkling2_loop`) instantiation migrated from
// inkling-2-mini-magneto v0.5.0; this header depends ONLY on arch-neutral `core` contracts.
//
// CRITICAL `gfx1201` HARDWARE & NUMERICS RULES:
//   1. Strict SIMT vs WMMA split: `R = 1..8` decode/verify uses wave32 SIMT GEMVs (`exact_rows = true`,
//      0-bit-diff vs R=1); prefill (`T >= 17`) & large batches (`M >= 16`) use `hipBLASLt` / BF16 WMMA
//      (`v_wmma_f32_16x16x16_bf16`) or FP8 WMMA MoE (`v_wmma_f32_16x16x16_fp8_fp8`).
//   2. NEVER use FP8 WMMA for Attention! Prefill FlashAttention MUST stay BF16 WMMA + FP32 accumulation.
//   3. NVFP4 global scale MUST preserve exact converter ULP order: `(amax * 2688.0f / denom) / 2688.0f`.
//   4. Sampled (`T > 0`) decode/verify MUST apply the arch's final-logit softcap (inkling2:
//      `30.0f * tanh(x / 30.0f)`) BEFORE temperature/top-p!
//   5. Under HIP Graph capture, MoE verify launches a fixed upper-bound grid `U_max = min(128, R * 8)`
//      with 1-instruction early exit `if (blockIdx.x >= *d_u_count) return;` (no indirect dispatch).

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto {

// Dispatch-struct defaults. Deliberately NOT named like the per-arch constants so they can never
// collide with an arch constants header in the same namespace.
inline constexpr float    kDefaultNvfp4OuterDenom   = 2688.0f;                 // 6 * 448
inline constexpr float    kDefaultFinalLogitSoftcap = 30.0f;                   // inkling2 final_logit_softcap
inline constexpr float    kNoLogitSoftcap           = 0.0f;                    // softcap <= 0 => disabled
inline constexpr uint32_t kDefaultDraftMaxK         = kMaxSpecEmitTokens - 1u; // 7 drafts + 1 bonus

// Quantized weight handle in discrete VRAM (wraps BF16, P12, FP8_PerRow, NVFP4, MXFP8, EXL3).
struct QuantWeightView {
    DeviceView data;         // Main weight payload (BF16, P12_CODES, FP8_E4M3, FP4_E2M1_PACKED, or EXL3)
    DeviceView scales;       // Block scales (FP8_E4M3 g16, UE8M0 g32, F32 per-row, P12_AUX, or EXL3 suh)
    DeviceView amax;         // Per-expert / per-subtensor F32 amax (NVFP4) or EXL3 svh
    QuantKind  quant_kind    = QuantKind::None;
    uint32_t   rows          = 0;
    uint32_t   cols          = 0;
    uint16_t   group_size    = 0;
    float      outer_denom   = kDefaultNvfp4OuterDenom; // 2688.0f for NVFP4
};

// ============================================================================
// 1. Dense Projections (`in_proj`, `wo_ud`) & Unembed / Exact FP8 HeadScreen
// ============================================================================
struct InProjDispatch {
    DeviceView      x_q;          // [T, 2304] BF16 (on local p==0, x_q == x_k == x_v)
    DeviceView      x_k;          // [T, 2304] BF16
    DeviceView      x_v;          // [T, 2304] BF16
    QuantWeightView w_unified;    // Native / P12: stacked [8600|8664, 2304] (q|r|gate|sink|k|v[|k_taps|v_taps])
    // Tier 2a/2b/EXL3 split sensitive tensors (when split_sensitive == true):
    QuantWeightView w_main;       // [8192, 2304] (q|gate|k|v)
    QuantWeightView w_r;          // [384, 2304]
    QuantWeightView w_sink;       // [24, 2304]
    QuantWeightView w_kv_taps;    // [64, 2304] (full layers only)
    DeviceView      out_q;        // [T, 3072] BF16
    DeviceView      out_r;        // [T, 384]  BF16
    DeviceView      out_gate;     // [T, 3072] BF16
    DeviceView      out_sink;     // [T, 24]   BF16 (or F32)
    DeviceView      out_k;        // [T, 1024] BF16
    DeviceView      out_v;        // [T, 1024] BF16
    DeviceView      out_k_taps;   // [T, 32]   BF16 (full layers only)
    DeviceView      out_v_taps;   // [T, 32]   BF16 (full layers only)
    DeviceView      scratch_deq;  // Optional prefill dequant BF16 scratch for hipBLASLt
    uint32_t        num_rows        = 1;
    bool            is_full_layer   = false;
    bool            split_sensitive = false;
    bool            exact_rows      = true; // True for R=1..8 SIMT; False allows hipBLASLt (T>=17)
};

struct WoProjDispatch {
    DeviceView      attn_out;     // [T, 3072] BF16 (already gated or fused w/ sigmoid(gate))
    DeviceView      gate;         // Optional [T, 3072] BF16 if fuse_gate == true
    QuantWeightView w_o;          // [2304, 3072] BF16 | P12 | FP8_PerRow | NVFP4
    DeviceView      out_proj;     // [T, 2304] BF16
    DeviceView      scratch_deq;  // Optional prefill dequant BF16 scratch for hipBLASLt
    uint32_t        num_rows    = 1;
    bool            fuse_gate   = false;
    bool            exact_rows  = true;
};

struct HeadScreenDispatch {
    // Exact greedy 1-row FP8 Cauchy-Schwarz + Higham Lemma 3.1 screening + exact BF16/P12 rescoring.
    // MUST ONLY be invoked on greedy 1-row steps (R == 1, T == 0).
    DeviceView      hidden;          // [1, 2304] BF16 (post final norm)
    DeviceView      screen_fp8;      // [200058, 2304] FP8_E4M3
    DeviceView      screen_scale;    // [200058] F32
    DeviceView      screen_err_l2;   // [200058] F32 rigorous FP64-computed beta[n] bound
    QuantWeightView unembed_exact;   // [200058, 2304] BF16 | P12
    DeviceView      scratch_cands;   // cand[C_cap=64] + cnt[1] (INT32_MAX triggers full exact fallback)
    DeviceView      out_token_id;    // [1] I32 exact greedy argmax (lowest-id tie-break)
    DeviceView      out_max_logit;   // [1] F32
    uint32_t        max_candidates = 64;
};

struct LmHeadFullDispatch {
    DeviceView      hidden;          // [R, 2304] BF16
    QuantWeightView unembed;         // [200058, 2304] BF16 | P12 | FP8_PerRow | NVFP4
    DeviceView      out_logits;      // [R, 200058] F32 (pre-softcap raw logits!)
    DeviceView      scratch_deq;     // Optional prefill dequant scratch for hipBLASLt F32 output
    uint32_t        num_rows    = 1;
    bool            exact_rows  = true;
};

// ============================================================================
// 2. Attention, Short Convolutions & Asymmetric WHT-128 KV Ops
// ============================================================================
struct AttnDecodeFusedDispatch {
    // Wave32 GQA-3 Split-K decode/verify attention (`R = 1..16`):
    //   - `exact_rows = true`: bitwise identical to sequential R=1 decode.
    //   - `exact_rows = false`: Phase 3 KV-sharing `3*R` GQA Split-K (loads each KV tile once).
    //   - Supports open-verify non-mutating write (`open_verify = true`) and tree masks.
    //   - Optional `step_params` device pointer for HIP Graph-invariant `pos0`/`seq_len`.
    DeviceView q_raw, r_raw, gate, sink, k_raw, v_raw;
    DeviceView k_taps, v_taps;           // Full visits only
    DeviceView q_l2_scale, rel_l2_scale; // [24,128], [24,16] BF16
    DeviceView rel_proj_t;               // [1024, 16] BF16 (pre-transposed)
    DeviceView k_sconv_w, v_sconv_w;     // [4, 1024] BF16 lag-major (lag 0 = current)
    DeviceView conv_ring_k, conv_ring_v; // Per-visit conv history rings in VRAM
    DeviceView kv_cache_k, kv_cache_v;   // SWA ring OR full paged block slab in VRAM
    DeviceView kv_scales_k, kv_scales_v; // Non-null when kv_dtype != BF16
    DeviceView kv_hot_bf16;              // [0..4) anchor + hot-64 BF16 tail when kv_dtype != BF16
    DeviceView page_table;               // I32 block IDs in VRAM for full visits (empty for SWA)
    DeviceView out_gated;                // [R, 3072] BF16 (ready for wo_ud)
    DeviceView scratch_split_kv;         // Split-KV partial reductions for long full contexts
    DeviceView step_params;              // Optional fixed-address device StepParams for HIP Graph replay
    uint32_t   visit_idx     = 0;        // 0..47
    uint32_t   pos0          = 0;        // Base committed token position of lane 0 (used if step_params empty)
    uint32_t   num_rows      = 1;        // 1..16
    uint32_t   ring_capacity = 1040;     // 1024 + kRingMargin(16)
    uint32_t   page_tokens   = 256;
    uint32_t   ancestor_mask[16] = {};   // Bitmask of visible lanes among 0..R-1 (0 = default causal chain)
    uint32_t   pos_lane[16]      = {};   // Per-lane absolute position (0 => pos0 + lane)
    KVDtype    kv_dtype      = KVDtype::BF16;
    bool       is_full_visit = false;
    bool       open_verify   = false;
    bool       exact_rows    = true;
};

struct AttnPrefillDispatch {
    // Chunked prefill (T = 17..2048): short-conv + Q/K/V/R postproc + KV write + FlashAttention
    // with on-the-fly rank-16 rel-pos bias (rel_mode=1, avoids 4.72 GB scratch), per-token sink,
    // log-pos tau(pos), and sigmoid output gate.
    // STRICTLY BF16 WMMA (`v_wmma_f32_16x16x16_bf16`) + FP32 acc — NEVER FP8 attention on gfx1201!
    DeviceView q_raw, r_raw, gate, sink, k_raw, v_raw;
    DeviceView k_taps, v_taps;
    DeviceView q_l2_scale, rel_l2_scale, rel_proj_t;
    DeviceView k_sconv_w, v_sconv_w;
    DeviceView conv_ring_k, conv_ring_v;
    DeviceView kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v, kv_hot_bf16, page_table;
    DeviceView out_gated;                // [T, 3072] BF16
    DeviceView scratch;                  // Workspace for transformed Q/K/V/R + FlashAttn tile scratch
    uint32_t   visit_idx     = 0;
    uint32_t   pos0          = 0;
    uint32_t   num_tokens    = 0;        // T <= 2048
    uint32_t   ring_capacity = 1040;
    uint32_t   page_tokens   = 256;
    KVDtype    kv_dtype      = KVDtype::BF16;
    bool       is_full_visit = false;
    bool       use_wmma_bf16 = true;     // Phase 2 fallback: false (reference SIMT BF16); Phase 3: true (BF16 WMMA)
    bool       rel_on_the_fly = true;    // Avoid materializing [H, T, 1024] bias table
};

// ============================================================================
// 2b. Macro-Fused Visit Dispatches (Phase 3 launch-reduction path)
// ============================================================================
struct VisitPrepInProjDispatch {
    DeviceView      blocks;          // [num_blocks, R, 2304] BF16
    DeviceView      partial;         // [R, 2304] BF16
    DeviceView      attn_q;          // [1|3, 2304] F32 (pre-scaled)
    DeviceView      msgs_qkv;        // [3, R, 2304] F32 (valid if looped_pass)
    QuantWeightView ctrl_down[3];
    QuantWeightView ctrl_gain[3];
    QuantWeightView ctrl_forget[3];
    DeviceView      norm_w[3];       // 1 on local p==0, 3 on full/looped
    InProjDispatch  in_proj;
    DeviceView      out_tap;         // Optional [R, 2304] BF16 for visits {5, 23, 41}
    uint32_t        visit_idx      = 0;
    uint32_t        num_blocks     = 0;
    bool            is_layer0      = false;
    bool            looped_pass    = false;
    bool            export_tap     = false;
};

struct WoPostNormRouteDispatch {
    WoProjDispatch  wo;
    DeviceView      attn_sconv_w;
    DeviceView      attn_conv_ring;
    DeviceView      blocks;
    DeviceView      partial;
    DeviceView      mlp_query;
    DeviceView      msg_mlp;
    QuantWeightView ctrl_down, ctrl_gain, ctrl_forget;
    DeviceView      mlp_norm_w;
    DeviceView      router_w;
    DeviceView      router_bias;
    DeviceView      out_attn_conv;
    DeviceView      out_mlp_in;
    DeviceView      out_expert_ids;      // [R, 8] I32
    DeviceView      out_expert_wts;      // [R, 8] F32
    DeviceView      out_union_table;     // Unique (expert_id, row_mask) pairs
    DeviceView      out_u_count;         // [1] U32 unique active expert count (for graph-safe early exit)
    DeviceView      scratch_wg_counter;  // Atomic last-WG barrier counter (reset in-kernel)
    DeviceView      step_params;         // Optional fixed-address device StepParams
    uint32_t        num_blocks     = 0;
    uint32_t        pos0           = 0;
    bool            is_block_first = false;
    bool            looped_pass    = false;
    bool            open_verify    = false;
};

struct MoeFusedTailDispatch {
    DeviceView      mlp_in;
    DeviceView      expert_ids;
    DeviceView      expert_wts;
    DeviceView      union_table;
    DeviceView      d_u_count;           // [1] U32 active experts; fixed U_max grid early-exits when bx >= *d_u_count
    QuantWeightView w13;                 // Pre-deinterleaved gate[0..1152) | up[1152..2304)
    QuantWeightView w2;
    DeviceView      scratch_mid;         // [R, 8, 1152] BF16 SiTU activations
    DeviceView      mlp_sconv_w;         // [4, 2304] BF16 lag-major (TAIL=1)
    DeviceView      mlp_conv_ring;       // Per-visit conv ring (TAIL=1)
    DeviceView      attn_out;            // [R, 2304] BF16 (TAIL=1)
    DeviceView      blocks;              // Updated in-place if is_block_first
    DeviceView      partial;             // Updated in-place: bf((partial + attn_out) + mc)
    DeviceView      step_params;         // Optional fixed-address device StepParams
    uint32_t        num_blocks     = 0;
    uint32_t        num_rows       = 1;
    uint32_t        pos0           = 0;
    bool            is_block_first = false;
    bool            open_verify    = false;
    bool            fuse_tail      = true;
};

// ============================================================================
// 3. Modular AttnRes, Loop Controllers, Short-Conv & MoE Router
// ============================================================================
struct LoopMsgPreDispatch {
    // Computes all 12x4 = 48 cross-pass message mixes at pass 1 / pass 2 restart in ONE launch!
    DeviceView bank0;           // [T, 2304] BF16 (P(L6..11) from pass p-1)
    DeviceView bank1;           // [T, 2304] BF16 (P(L12..17) from pass p-1)
    DeviceView loop_msg_q;      // [12, 4, 2304] F32 (pre-scaled by D^(-0.5))
    DeviceView out_msgs;        // [12, 4, T, 2304] F32
    uint32_t   num_rows = 1;
};

struct MixRouteFusedDispatch {
    DeviceView      attn_proj;      // [T, 2304] BF16
    DeviceView      attn_sconv_w;   // [4, 2304] BF16 lag-major
    DeviceView      attn_conv_ring; // Per-visit conv history in VRAM
    DeviceView      blocks;         // [num_blocks, T, 2304] BF16
    DeviceView      partial;        // [T, 2304] BF16
    DeviceView      mlp_query;      // [2304] F32 (pre-scaled)
    DeviceView      msg_mlp;        // [T, 2304] F32 (valid if looped_pass)
    QuantWeightView ctrl_down;      // [64, 4608] (valid if looped_pass)
    QuantWeightView ctrl_gain;      // [2304, 64]
    QuantWeightView ctrl_forget;    // [2304, 64]
    DeviceView      mlp_norm_w;     // [2304] BF16
    DeviceView      router_w;       // [128, 2304] BF16
    DeviceView      router_bias;    // [128] F32 (selection-only!)
    DeviceView      out_attn_conv;  // [T, 2304] BF16
    DeviceView      out_mlp_in;     // [T, 2304] BF16
    DeviceView      out_expert_ids; // [T, 8] I32 (ties -> lower id)
    DeviceView      out_expert_wts; // [T, 8] F32 (gamma_k = 8.0 * sig / sum_sig)
    DeviceView      step_params;    // Optional fixed-address device StepParams
    uint32_t        num_blocks     = 0;
    uint32_t        num_rows       = 1;
    uint32_t        pos0           = 0;
    bool            is_block_first = false;
    bool            looped_pass    = false;
    bool            open_verify    = false;
    bool            exact_rows     = true;
};

struct ConvNextMixFusedDispatch {
    DeviceView      moe_out;        // [T, 2304] BF16
    DeviceView      mlp_sconv_w;    // [4, 2304] BF16 lag-major
    DeviceView      mlp_conv_ring;  // Per-visit conv history in VRAM
    DeviceView      attn_out;       // [T, 2304] BF16
    DeviceView      blocks;         // [max_blocks, T, 2304] BF16 (updated in-place if is_block_first)
    DeviceView      partial;        // [T, 2304] BF16 (updated in-place)
    DeviceView      next_attn_q;    // [1|3, 2304] F32 (or output_query on final visit v47)
    DeviceView      next_msgs_qkv;  // [3, T, 2304] F32 (if next_looped)
    QuantWeightView ctrl_down[3];   // attn, k, v controllers (if next_looped)
    QuantWeightView ctrl_gain[3];
    QuantWeightView ctrl_forget[3];
    DeviceView      next_norm_w[3]; // 1 on local p==0; 3 on full or looped
    DeviceView      out_x_q;        // [T, 2304] BF16 (or final normed h on visit 47)
    DeviceView      out_x_k;        // [T, 2304] BF16
    DeviceView      out_x_v;        // [T, 2304] BF16
    DeviceView      out_tap;        // Optional [T, 2304] BF16 when visit writes drafter tap {5,23,41,48}
    DeviceView      step_params;    // Optional fixed-address device StepParams
    uint32_t        num_blocks     = 0;
    uint32_t        num_rows       = 1;
    uint32_t        pos0           = 0;
    bool            is_block_first = false;
    bool            next_is_full   = false;
    bool            next_is_looped = false;
    bool            is_final_visit = false;
    bool            export_tap     = false;
    bool            open_verify    = false;
    bool            exact_rows     = true;
};

// ============================================================================
// 4. MoE Experts: Wave32 SIMT Decode/Verify Union & WMMA/hipBLASLt Prefill
// ============================================================================
struct MoeExpertDispatch {
    DeviceView      mlp_in;          // [T, 2304] BF16
    DeviceView      expert_ids;      // [T, 8] I32
    DeviceView      expert_wts;      // [T, 8] F32 (multiplies SiTU BEFORE w2!)
    QuantWeightView w13;             // [128, 2304, ...] pre-deinterleaved gate[0..1152) | up[1152..2304)
    QuantWeightView w2;              // [128, 2304, ...]
    DeviceView      scratch_union;   // Unique (expert_id, row_mask) table + d_u_count + prefill bucket indices
    DeviceView      scratch_mid;     // [T, 8, 1152] BF16 intermediate SiTU activations
    DeviceView      scratch_deq;     // Optional BF16/FP8 scratch for prefill grouped GEMM
    DeviceView      out_moe;         // [T, 2304] BF16 (f32 sum over 8 experts -> single bf16 round)
    uint32_t        num_rows      = 1;
    bool            exact_rows    = true;  // R=1..16 wave32 SIMT; False allows T>=17 WMMA / hipBLASLt
    bool            use_wmma_bf16 = false; // Phase 3 lossless custom BF16 WMMA grouped MoE prefill
    bool            use_wmma_fp8  = false; // Phase 3 opt-in v_perm e2m1->e4m3 FP8 WMMA MoE prefill
};

// ============================================================================
// 5. Discrete-VRAM KV Ring Unroll/Reroll & Tree Compaction Ops
// ============================================================================
struct KvRingSnapshotDispatch {
    DeviceView swa_kv_rings;     // [40, ...] per-slot VRAM SWA rings
    DeviceView conv_rings;       // [48, 19, 6656] BF16 VRAM conv rings
    DeviceView full_hot_bf16;    // [8, 68, 2, 8, 128] BF16 VRAM hot tail
    DeviceView dflash_kv_rings;  // Optional [5, ...] DFlash2 VRAM rings
    DeviceView flat_snapshot;    // Contiguous unrolled VRAM buffer (D2H/H2D target)
    uint32_t   prompt_len    = 0;
    uint32_t   ring_capacity = 1040;
    KVDtype    kv_dtype      = KVDtype::BF16;
    bool       include_dflash = false;
};

struct KvTreeCompactDispatch {
    DeviceView swa_kv_rings;
    DeviceView conv_rings;
    DeviceView full_kv_slab_k;
    DeviceView full_kv_slab_v;
    DeviceView page_table;
    DeviceView win_lanes;        // [win_len] U32 winning tree lane indices in VRAM
    uint32_t   pos0          = 0;
    uint32_t   win_len       = 0;
    uint32_t   ring_capacity = 1040;
    uint32_t   page_tokens   = 256;
    KVDtype    kv_dtype      = KVDtype::BF16;
};

// ============================================================================
// 6. QAT DFlash2 Block-Diffusion Drafter & GPU Sampler / Rejection / Logprobs
// ============================================================================
struct DFlashIngestDispatch {
    DeviceView tap_bufs[4];      // [N_new, 2304] BF16 from visits {5, 23, 41, 48}
    DeviceView dflash_kv_rings;  // [5, 2, 2048, 8, 128] BF16 per-slot VRAM rings
    uint32_t   slot_idx   = 0;
    uint32_t   pos0       = 0;
    uint32_t   num_commit = 1;
};

struct DFlashDraftDispatch {
    DeviceView      anchor_embed;     // [1, 2304] BF16 (embed_norm(embed[anchor]))
    DeviceView      mask_embed;       // [2304] BF16
    DeviceView      dflash_kv_rings;  // [5, ...] per-slot VRAM rings
    QuantWeightView draft_unembed;    // Target unembed or shortlist lm_head
    DeviceView      shortlist_ids;    // Optional [32768] U32 (`df2-vocab-32k.u32`)
    DeviceView      out_draft_ids;    // [max_k] I32 proposed draft token IDs
    DeviceView      out_draft_probs;  // [max_k] F32 top-1 / sampled probs
    DeviceView      out_draft_k;      // [1] U32 actual draft count
    DeviceView      out_cand_ids;     // Optional [max_k, top_k] I32 for Mode B / Tree verify
    DeviceView      out_cand_probs;   // Optional [max_k, top_k] F32 for Mode B / Tree verify
    DeviceView      step_params;      // Optional fixed-address device StepParams
    uint32_t        slot_idx    = 0;
    uint32_t        anchor_pos  = 0;
    int32_t         anchor_tok  = 0;
    uint32_t        max_k       = kDefaultDraftMaxK; // 7 (DFlash2 block size 8 = anchor + 7 masks)
    float           temperature = 0.0f;
    uint64_t        rng_seed    = 0;
    bool            ignore_eos  = false;
    bool            tree_mode   = false;
};

struct SamplerDispatch {
    DeviceView logits;               // [R, V] F32 pre-softcap logits (inkling2 V = 200058)
    DeviceView logit_bias_ids;       // Optional [M] I32
    DeviceView logit_bias_vals;      // Optional [M] F32
    DeviceView grammar_mask;         // Optional [ceil(V/32)] U32 allowed token bitset
    DeviceView draft_ids;            // Optional [R-1] I32 for verify accept/reject
    DeviceView draft_probs;          // Optional [R-1] F32 for T>0 rejection
    DeviceView cand_ids;             // Optional [R-1, cand_stride] I32 for Mode B Plackett-Luce
    DeviceView cand_probs;           // Optional [R-1, cand_stride] F32 for Mode B Plackett-Luce
    DeviceView step_params;          // Optional fixed-address device StepParams
    DeviceView out_feedback_dev;     // Device-side TokenFeedbackSlot (followed by async D2H to pinned ring)
    uint32_t   num_rows          = 1;
    uint32_t   bias_count        = 0;
    uint32_t   cand_stride       = 0;
    uint32_t   pos0              = 0;
    float      temperature       = 0.0f; // 0 = exact greedy argmax (lowest-id tie-break)
    float      top_p             = 1.0f;
    int32_t    top_k             = 0;
    float      min_p             = 0.0f;
    float      softcap           = kDefaultFinalLogitSoftcap; // inkling2 MUST apply 30*tanh(x/30) before T>0; <=0 disables
    uint64_t   philox_seed       = 0;
    bool       ignore_eos        = false;
    bool       is_verify_step    = false;
    bool       use_mode_b        = false; // Zero-bias norm(max(0, p - q)) rejection sampling
    uint32_t   vocab_size        = 0;     // V: REQUIRED, set by the model module (inkling2: 200058); core never assumes one
    uint32_t   logits_stride     = 0;     // Row stride in elements (0 => vocab_size)
};

struct PromptLogprobsTopKDispatch {
    DeviceView logits;               // [T, V] F32 pre-softcap
    DeviceView prompt_ids;           // [T] I32 (so actual prompt[j] logprob is always included!)
    DeviceView out_topk_ids;         // [T, K+1] I32
    DeviceView out_topk_logprobs;    // [T, K+1] F32 (raw temperature-1.0 log-softmax after the arch softcap!)
    DeviceView out_topk_ranks;       // [T, K+1] I32
    uint32_t   num_tokens = 0;
    uint32_t   top_k      = 20;
    float      softcap    = kDefaultFinalLogitSoftcap; // <=0 disables
    uint32_t   vocab_size = 0;       // V: REQUIRED, set by the model module (inkling2: 200058)
    uint32_t   logits_stride = 0;    // Row stride in elements (0 => vocab_size)
};

// Unified kernel registry implemented across `core/kernels/` and the inkling2 kernel module.
class KernelRegistry {
public:
    virtual ~KernelRegistry() = default;

    virtual Status init(HipDevice& device) = 0;

    // Dense projections, MoE experts, unembed & HeadScreen
    virtual void launch_in_proj(HipStream& s, const InProjDispatch& p) = 0;
    virtual void launch_wo_proj(HipStream& s, const WoProjDispatch& p) = 0;
    virtual void launch_moe(HipStream& s, const MoeExpertDispatch& p) = 0;
    virtual void launch_moe_fused_tail(HipStream& s, const MoeFusedTailDispatch& p) = 0;
    virtual void launch_head_screen_greedy(HipStream& s, const HeadScreenDispatch& p) = 0;
    virtual void launch_lm_head_full(HipStream& s, const LmHeadFullDispatch& p) = 0;

    // Attention, short-conv, AttnRes, loop controllers & router
    virtual void launch_visit_prep_inproj(HipStream& s, const VisitPrepInProjDispatch& p) = 0;
    virtual void launch_attn_decode_fused(HipStream& s, const AttnDecodeFusedDispatch& p) = 0;
    virtual void launch_attn_prefill(HipStream& s, const AttnPrefillDispatch& p) = 0;
    virtual void launch_wo_postnorm_route(HipStream& s, const WoPostNormRouteDispatch& p) = 0;
    virtual void launch_loop_msg_pre(HipStream& s, const LoopMsgPreDispatch& p) = 0;
    virtual void launch_mix_route_fused(HipStream& s, const MixRouteFusedDispatch& p) = 0;
    virtual void launch_conv_next_mix_fused(HipStream& s, const ConvNextMixFusedDispatch& p) = 0;

    // Discrete-VRAM KV ring snapshot & tree compaction ops
    virtual void launch_kv_ring_unroll(HipStream& s, const KvRingSnapshotDispatch& p) = 0;
    virtual void launch_kv_ring_reroll(HipStream& s, const KvRingSnapshotDispatch& p) = 0;
    virtual void launch_kv_tree_compact(HipStream& s, const KvTreeCompactDispatch& p) = 0;

    // QAT DFlash2 drafter & GPU sampler / rejection / prompt logprobs
    virtual void launch_dflash_ingest(HipStream& s, const DFlashIngestDispatch& p) = 0;
    virtual void launch_dflash_draft(HipStream& s, const DFlashDraftDispatch& p) = 0;
    virtual void launch_sample_or_verify(HipStream& s, const SamplerDispatch& p) = 0;
    virtual void launch_prompt_logprobs(HipStream& s, const PromptLogprobsTopKDispatch& p) = 0;
};

} // namespace magneto
