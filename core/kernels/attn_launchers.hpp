#pragma once

// kernels/attn_launchers.hpp — Pure-C++20 Internal Launch Declarations Bridging
// `src/kernels/attn_dispatch.cpp` (CXX) and `kernels/{loop_ops,attn_decode,attn_prefill,kv_ops,sampler}.hip` (HIP).
// ZERO <hip/hip_runtime.h> inclusion so CXX translation units stay clean of `-x hip`!

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::k_attn {

// ============================================================================
// 0. Inkling-2-Mini default geometry & numerics for the arch-agnostic attention / KV / sampler kernels.
// These are the v0.5.0 compile-time values (kept under their original names so the kernel bodies are
// byte-identical to the migrated source). They live here, NOT in `include/magneto/types.hpp`, and are
// private to `core/kernels/` (`namespace magneto::k_attn`); other arches must not rely on them.
// ============================================================================
inline constexpr uint32_t kHiddenSize         = 2304u;
inline constexpr uint32_t kNumVisits          = 48u;   // 6 prelude + 12*3 core + 6 coda
inline constexpr uint32_t kNumFullVisits      = 8u;    // {5, 11, 17, 23, 29, 35, 41, 47}
inline constexpr uint32_t kNumLocalVisits     = 40u;
inline constexpr uint32_t kNumQHeads          = 24u;
inline constexpr uint32_t kNumKVHeads         = 8u;
inline constexpr uint32_t kGqaRatio           = 3u;
inline constexpr uint32_t kHeadDim            = 128u;
inline constexpr uint32_t kQDim               = kNumQHeads * kHeadDim;   // 3072
inline constexpr uint32_t kKVDim              = kNumKVHeads * kHeadDim;  // 1024
inline constexpr uint32_t kDRel               = 16u;
inline constexpr uint32_t kRelExtent          = 1024u;
inline constexpr uint32_t kSlidingWindow      = 1024u;
inline constexpr uint32_t kSConvKernel        = 4u;
inline constexpr uint32_t kSConvHistory       = kSConvKernel - 1u;       // 3
inline constexpr uint32_t kInProjMainRows     = 8192u; // q(3072) | gate(3072) | k(1024) | v(1024)
inline constexpr uint32_t kGateRank           = 64u;
inline constexpr uint32_t kVocabSizeReal      = 200058u;
inline constexpr float    kRmsNormEps         = 1e-6f;
inline constexpr float    kSrcEps             = 1e-6f; // AttnRes, controller pair-RMS, L2-clip denominator
inline constexpr float    kQkL2Clip           = 22.627416997969522f; // 16 * sqrt(2)
inline constexpr float    kRelL2Clip          = 8.0f;
inline constexpr uint32_t kLogScalingNFloor   = 8192u;
inline constexpr float    kLogScalingAlpha    = 0.1f;
inline constexpr float    kFinalLogitSoftcap  = kDefaultFinalLogitSoftcap; // 30.0f
inline constexpr float    kNvfp4OuterDenom    = kDefaultNvfp4OuterDenom;   // 2688.0f
inline constexpr uint32_t kDFlashNumLayers    = 5u;
inline constexpr uint32_t kDFlashMaxDraft     = kMaxSpecEmitTokens - 1u;   // 7 (TokenFeedbackSlot holds 8)
inline constexpr uint32_t kDFlashSlidingWindow = 2048u;
inline constexpr int32_t  kTokEos             = 200006; // <|content_model_end_sampling|>

// Pure-C++ mirror of `QuantWeightDev` (binary-identical POD layout, zero HIP headers).
struct QuantWeightArgs {
    const void* data        = nullptr;
    const void* scales      = nullptr;
    const void* amax        = nullptr;
    uint32_t    quant_kind  = 0u;
    uint32_t    rows        = 0u;
    uint32_t    cols        = 0u;
    float       outer_denom = kNvfp4OuterDenom;
    uint32_t    amax_count  = 0u;
};

inline QuantWeightArgs to_qw_args(const QuantWeightView& w) noexcept {
    QuantWeightArgs a{};
    a.data        = w.data.dev_ptr;
    a.scales      = w.scales.dev_ptr;
    a.amax        = w.amax.dev_ptr;
    a.quant_kind  = static_cast<uint32_t>(w.quant_kind);
    a.rows        = w.rows;
    a.cols        = w.cols;
    a.outer_denom = w.outer_denom;
    a.amax_count  = (w.amax.valid()) ? static_cast<uint32_t>(w.amax.size / sizeof(float)) : 0u;
    return a;
}

// ============================================================================
// 1. kernels/loop_ops.hip
// ============================================================================
void hip_launch_embed_norm(void* hip_stream,
                           const void* token_ids,
                           const void* embed_w,
                           const void* embed_norm_w,
                           void* out_x0,
                           const void* step_params,
                           uint32_t num_tokens,
                           uint32_t vocab_size,
                           uint32_t hidden_size,
                           float eps);

void hip_launch_rmsnorm(void* hip_stream,
                        const void* x_bf16,
                        const void* norm_w,
                        void* out_bf16,
                        uint32_t num_rows,
                        uint32_t hidden_size,
                        float eps);

void hip_launch_loop_msg_pre(void* hip_stream,
                             const void* bank0,
                             const void* bank1,
                             const void* loop_msg_q,
                             void* out_msgs,
                             uint32_t num_rows,
                             uint32_t hidden_size,
                             float src_eps);

void hip_launch_attnres_mix(void* hip_stream,
                            const void* blocks,
                            const void* last,
                            const void* addend,
                            const void* queries,
                            const void* norm_w0,
                            const void* norm_w1,
                            const void* norm_w2,
                            void* out_x0,
                            void* out_x1,
                            void* out_x2,
                            void* out_f32,
                            void* out_tap,
                            uint32_t num_rows,
                            uint32_t hidden_size,
                            uint32_t num_blocks,
                            uint32_t Q,
                            uint32_t flags, // bit0=has_addend, bit1=has_norm, bit2=is_block_first, bit3=is_layer0, bit4=export_tap
                            float eps,
                            float src_eps);

// Fused AttnResMix + LoopBlend Pair RMSNorm (eliminates separate `k_loop_blend_pair` launches).
void hip_launch_attnres_mix_pair(void* hip_stream,
                                 const void* blocks,
                                 const void* last,
                                 const void* addend,
                                 const void* queries,
                                 const void* msgs_f32,
                                 void* out_f32,
                                 void* out_pair_bf16,
                                 void* out_tap,
                                 uint32_t num_rows,
                                 uint32_t hidden_size,
                                 uint32_t num_blocks,
                                 uint32_t Q,
                                 uint32_t S_pair,
                                 uint32_t flags,
                                 float src_eps);

// Batched multi-stream (S=1 or S=3) LoopBlend POD: down [64, 4608] + coalesced gain/forget + RMSNorm.
struct LoopBlendBatchArgs {
    const void*     dest_f32       = nullptr; // [Sd, T, D] F32
    const void*     msgs_f32       = nullptr; // [S, T, D] F32
    const void*     pair_bf16      = nullptr; // [S, T, 2*D] BF16 (DEST half first, MSG half second)
    void*           h_bf16         = nullptr; // [S, T, gate_rank] BF16
    void*           y_f32          = nullptr; // [S, T, D] F32
    void*           part_ss_f32    = nullptr; // [S, T, 64] F32
    QuantWeightArgs ctrl_down[3];
    QuantWeightArgs ctrl_gain[3];
    QuantWeightArgs ctrl_forget[3];
    const void*     norm_w[3]      = {};
    void*           out_x[3]       = {};
    uint32_t        num_rows       = 1u;
    uint32_t        hidden_size    = kHiddenSize;
    uint32_t        gate_rank      = kGateRank;
    uint32_t        S              = 1u; // 1 or 3
    uint32_t        Sd             = 1u; // 1 or 3
    float           eps            = kRmsNormEps;
};

void hip_launch_loop_blend_batched(void* hip_stream, const LoopBlendBatchArgs& a);

void hip_launch_loop_blend_pair(void* hip_stream,
                                const void* dest_f32,
                                const void* msg_f32,
                                void* out_pair_bf16,
                                uint32_t num_rows,
                                uint32_t hidden_size,
                                uint32_t S,
                                uint32_t Sd,
                                float src_eps);

void hip_launch_loop_blend_down(void* hip_stream,
                                const void* pair_bf16,
                                const QuantWeightArgs& w_down,
                                void* out_h_bf16,
                                uint32_t num_rows,
                                uint32_t hidden_size,
                                uint32_t gate_rank,
                                uint32_t stream_idx);

void hip_launch_loop_blend_gf_norm(void* hip_stream,
                                   const void* dest_f32,
                                   const void* msg_f32,
                                   const void* h_bf16,
                                   const QuantWeightArgs& w_gain,
                                   const QuantWeightArgs& w_forget,
                                   const void* norm_w,
                                   void* out_x_bf16,
                                   uint32_t num_rows,
                                   uint32_t hidden_size,
                                   uint32_t gate_rank,
                                   uint32_t stream_idx,
                                   uint32_t Sd,
                                   float eps);

void hip_launch_loop_blend_apply_f32_gf_norm(void* hip_stream,
                                             const void* dest_f32,
                                             const void* msg_f32,
                                             const void* gn_f32,
                                             const void* fg_f32,
                                             const void* norm_w,
                                             void* out_x_bf16,
                                             uint32_t num_rows,
                                             uint32_t hidden_size,
                                             uint32_t stream_idx,
                                             uint32_t Sd,
                                             float eps);

// Phase 6 Prefill Fused BF16-WMMA LoopBlend (`h @ W_gain^T`, `h @ W_forget^T`, blend + RMSNorm in 1 launch!).
void hip_launch_loop_blend_gf_wmma_norm(void* hip_stream,
                                        const void* dest_f32,
                                        const void* msg_f32,
                                        const void* h_bf16,
                                        const void* w_gain_bf16,
                                        const void* w_forget_bf16,
                                        const void* norm_w,
                                        void* y_scratch_f32,
                                        void* out_x_bf16,
                                        uint32_t num_rows,
                                        uint32_t hidden_size,
                                        uint32_t stream_idx,
                                        uint32_t Sd,
                                        float eps);

// Binary-identical POD mirror of `magneto::BatchSlotDesc` (96 B) for HIP kernels (zero HIP headers).
struct alignas(16) BatchSlotDescDev {
    uint64_t swa_k_ptr          = 0ULL;
    uint64_t swa_v_ptr          = 0ULL;
    uint64_t conv_k_ptr         = 0ULL;
    uint64_t conv_v_ptr         = 0ULL;
    uint64_t hot_ptr            = 0ULL;
    uint64_t scales_k_ptr       = 0ULL;
    uint64_t scales_v_ptr       = 0ULL;
    uint64_t page_table_ptr     = 0ULL;
    uint64_t attn_conv_ring_ptr = 0ULL;
    uint64_t mlp_conv_ring_ptr  = 0ULL;
    uint32_t pos                = 0u;
    uint32_t ring_cap           = 1040u;
    uint32_t page_tokens        = 256u;
    uint32_t pad                = 0u;
};
static_assert(sizeof(BatchSlotDescDev) == 96u, "BatchSlotDescDev ABI must be 96 B");

struct SconvTreeParent {
    uint32_t pk[4]  = {};
    bool     active = false;
};

// Phase 6 Zero-`global_inv` 1-WG-per-Row Vertical Fusion A:
// Fuses `k_sconv_static_vec8` (+ optional residual update) + `k_attnres_mix_d2304` (+ norm or pair_bf16)!
struct SconvAttnResLaunchArgs {
    // SConv inputs/outputs
    const void*       sconv_x          = nullptr; // [T, D] BF16 (attn_proj or moe_out)
    const void*       sconv_w          = nullptr; // [4, D] BF16
    void*             sconv_ring       = nullptr; // [Rr, D] BF16
    void*             sconv_out        = nullptr; // Optional [T, D] BF16 (out_attn_conv for attn_sconv)
    const void*       attn_out         = nullptr; // [T, D] BF16 (used when update_residual)
    const void*       step_params      = nullptr;
    SconvTreeParent   tree_parent      = {};
    uint32_t          Rr               = 19u;
    uint32_t          pos0             = 0u;
    uint32_t          sconv_flags      = 0u; // bit0=write_ring_in_kernel, bit2=res_first, bit3=res_non_first
    float             cscale           = 0.44721359549995793f;
    // AttnResMix inputs/outputs
    void*             blocks           = nullptr; // [N, T, D] BF16 (read + optional write at num_blocks if res_first)
    void*             partial          = nullptr; // [T, D] BF16 (read + optional write if res_first|res_non_first)
    const void*       queries          = nullptr; // [Q, D] F32
    const void*       norm_w0          = nullptr;
    const void*       norm_w1          = nullptr;
    const void*       norm_w2          = nullptr;
    const void*       msgs_f32         = nullptr; // [S_pair, T, D] F32
    void*             out_x0           = nullptr;
    void*             out_x1           = nullptr;
    void*             out_x2           = nullptr;
    void*             out_f32          = nullptr;
    void*             out_pair_bf16    = nullptr;
    void*             out_tap          = nullptr;
    uint32_t          num_rows         = 0u;
    uint32_t          hidden_size      = kHiddenSize;
    uint32_t          num_blocks       = 0u; // Pre-update num_blocks (if res_first, AttnRes sees num_blocks + 1!)
    uint32_t          Q                = 1u;
    uint32_t          S_pair           = 0u;
    uint32_t          mix_flags        = 0u; // bit0=has_addend, bit1=has_norm, bit2=is_block_first, bit4=export_tap, bit5=mirror_q1_to_kv
    float             eps              = kRmsNormEps;
    float             src_eps          = kSrcEps;
};

void hip_launch_sconv_attnres_mix(void* hip_stream, const SconvAttnResLaunchArgs& a);

struct SconvBatchSlotDev {
    uint64_t ring_ptr = 0ULL;
    uint32_t pos      = 0u;
    uint32_t pad      = 0u;
};

struct SconvBatchLaunchArgs {
    const void*       x_bf16                   = nullptr;
    const void*       w_bf16                   = nullptr;
    void*             out_bf16                 = nullptr;
    const void*       attn_out_bf16            = nullptr;
    void*             blocks_bf16              = nullptr;
    void*             partial_bf16             = nullptr;
    const void*       slots_dev                = nullptr; // Optional device BatchSlotDescDev[B]
    SconvBatchSlotDev inline_slots[16]         = {};      // Used when slots_dev == nullptr (256 B kernarg)
    uint32_t          batch_size               = 0u;
    uint32_t          rows_per_slot            = 1u;
    uint32_t          C                        = kHiddenSize;
    uint32_t          Rr                       = 19u;
    uint32_t          num_blocks               = 0u;
    uint64_t          blocks_slot_stride_elems = 0ULL;
    uint32_t          flags                    = 0u; // bit0=write_ring, bit2=res_first, bit3=res_non_first, bit4=use_mlp_ring
    float             cscale                   = 0.44721359549995793f;
    bool              open_verify              = false;
};

void hip_launch_sconv_static(void* hip_stream,
                             const void* x_bf16,
                             const void* w_bf16,
                             void* ring_bf16,
                             void* out_bf16,
                             const void* attn_out_bf16,
                             void* blocks_bf16,
                             void* partial_bf16,
                             const void* step_params,
                             uint32_t num_rows,
                             uint32_t C,
                             uint32_t Rr,
                             uint32_t pos0,
                             uint32_t num_blocks,
                             uint32_t flags, // bit0=write_ring_in_kernel, bit2=res_first, bit3=res_non_first
                             float cscale,
                             const SconvTreeParent* tree_parent = nullptr);

void hip_launch_sconv_static_batch(void* hip_stream, const SconvBatchLaunchArgs& a);

void hip_launch_sconv_ring_write(void* hip_stream,
                                 const void* x_bf16,
                                 void* ring_bf16,
                                 const void* step_params,
                                 uint32_t num_rows,
                                 uint32_t C,
                                 uint32_t Rr,
                                 uint32_t pos0);

void hip_launch_router_top8(void* hip_stream,
                            const void* x_bf16,
                            const void* router_w_bf16,
                            const void* router_bias_f32,
                            void* out_expert_ids,
                            void* out_expert_wts,
                            uint32_t num_rows,
                            uint32_t hidden_size,
                            uint32_t num_experts,
                            uint32_t top_k,
                            float route_scale);

// 64-CU parallel router dot + fused Top-8 selection + optional Option A UnionTable builder.
void hip_launch_router_top8_fast(void* hip_stream,
                                 const void* x_bf16,
                                 const void* router_w_bf16,
                                 const void* router_bias_f32,
                                 void* scratch_logits_f32,
                                 void* out_expert_ids,
                                 void* out_expert_wts,
                                 void* out_union_table,
                                 void* out_u_count,
                                 uint32_t num_rows,
                                 uint32_t hidden_size,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 float route_scale);

void hip_launch_router_select_only(void* hip_stream,
                                   const void* logits_f32,
                                   const void* router_bias_f32,
                                   void* out_expert_ids,
                                   void* out_expert_wts,
                                   uint32_t num_rows,
                                   uint32_t num_experts,
                                   uint32_t top_k,
                                   float route_scale);

void hip_launch_build_expert_union(void* hip_stream,
                                   const void* expert_ids,
                                   void* out_union_table,
                                   void* out_u_count,
                                   uint32_t num_rows,
                                   uint32_t num_experts,
                                   uint32_t top_k);

void hip_launch_in_proj_simt(void* hip_stream,
                             const void* x_q,
                             const void* x_k,
                             const void* x_v,
                             const QuantWeightArgs& w_unified,
                             const QuantWeightArgs& w_main,
                             const QuantWeightArgs& w_r,
                             const QuantWeightArgs& w_sink,
                             const QuantWeightArgs& w_kv_taps,
                             void* out_q,
                             void* out_r,
                             void* out_gate,
                             void* out_sink,
                             void* out_k,
                             void* out_v,
                             void* out_k_taps,
                             void* out_v_taps,
                             uint32_t num_rows,
                             uint32_t hidden_size,
                             bool is_full_layer,
                             bool split_sensitive);

void hip_launch_wo_proj_simt(void* hip_stream,
                             const void* attn_out,
                             const void* gate,
                             const QuantWeightArgs& w_o,
                             void* out_proj,
                             uint32_t num_rows,
                             uint32_t out_dim,
                             uint32_t in_dim,
                             bool fuse_gate);

void hip_launch_dequant_weight_bf16(void* hip_stream,
                                    const QuantWeightArgs& w,
                                    void* out_bf16,
                                    uint32_t row_start,
                                    uint32_t num_rows_slice);

void hip_launch_apply_sigmoid_gate_bf16(void* hip_stream,
                                        const void* x_bf16,
                                        const void* gate_bf16,
                                        void* out_bf16,
                                        uint64_t num_elems);

void hip_launch_copy_bf16(void* hip_stream,
                          const void* src_bf16,
                          void* dst_bf16,
                          uint64_t num_elems);

// ============================================================================
// 2. kernels/attn_decode.hip
// ============================================================================
struct AttnDecodeLaunchArgs {
    const void* q_raw          = nullptr;
    const void* r_raw          = nullptr;
    const void* gate           = nullptr;
    const void* sink           = nullptr;
    const void* k_raw          = nullptr;
    const void* v_raw          = nullptr;
    const void* k_taps         = nullptr;
    const void* v_taps         = nullptr;
    const void* q_l2_scale     = nullptr;
    const void* rel_l2_scale   = nullptr;
    const void* rel_proj_t     = nullptr;
    const void* k_sconv_w      = nullptr;
    const void* v_sconv_w      = nullptr;
    void*       conv_ring_k    = nullptr;
    void*       conv_ring_v    = nullptr;
    void*       kv_cache_k     = nullptr;
    void*       kv_cache_v     = nullptr;
    void*       kv_scales_k    = nullptr;
    void*       kv_scales_v    = nullptr;
    void*       kv_hot_bf16    = nullptr;
    const void* page_table     = nullptr;
    void*       out_gated      = nullptr;
    void*       scratch_q      = nullptr; // [R, 24, 128] BF16
    void*       scratch_qwht   = nullptr; // [R, 24, 128] F32
    void*       scratch_k_proc = nullptr; // [R, 8, 128] BF16
    void*       scratch_v_proc = nullptr; // [R, 8, 128] BF16
    void*       scratch_rel    = nullptr; // [R, 24, 1024] BF16
    void*       scratch_ml     = nullptr; // [R, 24, max_splits] float2
    void*       scratch_acc    = nullptr; // [R, 24, max_splits, 128] F32
    const void* step_params    = nullptr;
    uint32_t    pos0           = 0u;
    uint32_t    num_rows       = 1u;
    uint32_t    ring_capacity  = 1040u;
    uint32_t    page_tokens    = 256u;
    uint32_t    kv_dtype       = 0u;
    uint32_t    num_splits     = 1u;
    uint32_t    ancestor_mask[16] = {};
    uint32_t    pos_lane[16]      = {};
    bool        is_full_visit  = false;
    bool        open_verify    = false;
    bool        exact_rows     = true;
    bool        has_hot_bf16   = false;
    uint32_t    shared_rb      = 0u; // 0=exact_s1, 1/2/4=lean 1-head/wave GQA-shared (3/6/12 waves)
};

void hip_launch_attn_decode_fused(void* hip_stream, const AttnDecodeLaunchArgs& a);

struct AttnDecodeBatchLaunchArgs {
    const void*      q_raw          = nullptr;
    const void*      r_raw          = nullptr;
    const void*      gate           = nullptr;
    const void*      sink           = nullptr;
    const void*      k_raw          = nullptr;
    const void*      v_raw          = nullptr;
    const void*      k_taps         = nullptr;
    const void*      v_taps         = nullptr;
    const void*      q_l2_scale     = nullptr;
    const void*      rel_l2_scale   = nullptr;
    const void*      rel_proj_t     = nullptr;
    const void*      k_sconv_w      = nullptr;
    const void*      v_sconv_w      = nullptr;
    void*            out_gated      = nullptr;
    void*            scratch_q      = nullptr; // [B, 24, 128] BF16
    void*            scratch_qwht   = nullptr; // [B, 24, 128] F32
    void*            scratch_k_proc = nullptr; // [B, 8, 128] BF16
    void*            scratch_v_proc = nullptr; // [B, 8, 128] BF16
    void*            scratch_rel    = nullptr; // [B, 24, 1024] BF16
    void*            scratch_ml     = nullptr; // [B, 24, num_splits] float2
    void*            scratch_acc    = nullptr; // [B, 24, num_splits, 128] F32
    const void*      slots_dev      = nullptr; // Optional device BatchSlotDescDev[B]
    BatchSlotDescDev inline_slots[16] = {};    // Used when slots_dev == nullptr
    uint32_t         batch_size     = 0u;
    uint32_t         kv_dtype       = 0u;
    uint32_t         num_splits     = 1u;
    bool             is_full_visit  = false;
    bool             exact_rows     = true;
    uint32_t         rows_per_slot  = 1u;
    bool             open_verify    = false;
    bool             use_gqa_shared = false; // R_s==1: lean 3-wave GQA-shared (1.0x KV reads, 0 % div)
};

void hip_launch_attn_decode_batch(void* hip_stream, const AttnDecodeBatchLaunchArgs& a);

// ============================================================================
// 3. kernels/attn_prefill.hip
// ============================================================================
struct AttnPrefillLaunchArgs {
    const void* q_raw         = nullptr;
    const void* r_raw         = nullptr;
    const void* gate          = nullptr;
    const void* sink          = nullptr;
    const void* k_raw         = nullptr;
    const void* v_raw         = nullptr;
    const void* k_taps        = nullptr;
    const void* v_taps        = nullptr;
    const void* q_l2_scale    = nullptr;
    const void* rel_l2_scale  = nullptr;
    const void* rel_proj_t    = nullptr;
    const void* k_sconv_w     = nullptr;
    const void* v_sconv_w     = nullptr;
    void*       conv_ring_k   = nullptr;
    void*       conv_ring_v   = nullptr;
    void*       kv_cache_k    = nullptr;
    void*       kv_cache_v    = nullptr;
    void*       kv_scales_k   = nullptr;
    void*       kv_scales_v   = nullptr;
    void*       kv_hot_bf16   = nullptr;
    const void* page_table    = nullptr;
    void*       out_gated     = nullptr;
    void*       scratch_q     = nullptr; // [24, T_pad, 128] BF16
    void*       scratch_r     = nullptr; // [24, T_pad, 16] BF16
    void*       scratch_k     = nullptr; // [8, T_pad, 128] BF16
    void*       scratch_v     = nullptr; // [8, T_pad, 128] BF16
    void*       scratch_rel   = nullptr; // Optional [T, 24, 1024] BF16 when !rel_on_the_fly
    uint32_t    pos0          = 0u;
    uint32_t    num_tokens    = 0u;
    uint32_t    ring_capacity = 1040u;
    uint32_t    page_tokens   = 256u;
    uint32_t    kv_dtype      = 0u;
    bool        is_full_visit = false;
    bool        use_wmma_bf16 = true;
    bool        rel_on_the_fly = true;
    bool        has_hot_bf16  = false;
};

void hip_launch_attn_prefill(void* hip_stream, const AttnPrefillLaunchArgs& a);

// Binary-identical POD mirror of `magneto::PackedPrefillSeqDesc` (96 B) for packed multi-request prefill.
struct alignas(16) PackedPrefillSeqDescDev {
    uint64_t conv_ring_k_ptr = 0ULL;
    uint64_t conv_ring_v_ptr = 0ULL;
    uint64_t kv_cache_k_ptr  = 0ULL;
    uint64_t kv_cache_v_ptr  = 0ULL;
    uint64_t kv_scales_k_ptr = 0ULL;
    uint64_t kv_scales_v_ptr = 0ULL;
    uint64_t kv_hot_bf16_ptr = 0ULL;
    uint64_t page_table_ptr  = 0ULL;
    uint32_t tok_offset      = 0u;
    uint32_t tok_len         = 0u;
    uint32_t pos0            = 0u;
    uint32_t ring_capacity   = 1040u;
    uint32_t page_tokens     = 256u;
    uint32_t pad[3]          = {};
};
static_assert(sizeof(PackedPrefillSeqDescDev) == 96u, "PackedPrefillSeqDescDev ABI must be 96 B");

struct AttnPrefillPackedLaunchArgs {
    static constexpr uint32_t kMaxPackedSeqs  = 16u;
    static constexpr uint32_t kMaxPackedTiles = 192u; // Covers up to 6144 padded tokens (T <= 4224 across 16 seqs!)

    // Packed [total_tokens, ...] BF16 inputs/outputs:
    const void* q_raw          = nullptr;
    const void* r_raw          = nullptr;
    const void* gate           = nullptr;
    const void* sink           = nullptr;
    const void* k_raw          = nullptr;
    const void* v_raw          = nullptr;
    const void* k_taps         = nullptr;
    const void* v_taps         = nullptr;
    // Shared visit weights:
    const void* q_l2_scale     = nullptr;
    const void* rel_l2_scale   = nullptr;
    const void* rel_proj_t     = nullptr;
    const void* k_sconv_w      = nullptr;
    const void* v_sconv_w      = nullptr;
    // Packed output + scratch ([H, total_t_pad, Dh], [H, total_t_pad, 16], [Hk, total_t_pad, Dh]):
    void*       out_gated      = nullptr;
    void*       scratch_q      = nullptr;
    void*       scratch_r      = nullptr;
    void*       scratch_k      = nullptr;
    void*       scratch_v      = nullptr;
    void*       scratch_rel    = nullptr; // Optional [total_tokens, 24, 1024] BF16 when !rel_on_the_fly
    // Per-sequence descriptors & precomputed 32-token Q-tile dispatch map:
    PackedPrefillSeqDescDev seqs[kMaxPackedSeqs]    = {};
    uint32_t    pad_off[kMaxPackedSeqs]             = {}; // Token offset in head-major scratch [H, total_t_pad, ...]
    uint8_t     tile_seq[kMaxPackedTiles]           = {}; // Sequence index for Q-tile i
    uint8_t     tile_qb[kMaxPackedTiles]            = {}; // Sequence-local 32-token Q-block index for Q-tile i
    uint32_t    num_seqs       = 0u;
    uint32_t    num_tiles      = 0u;
    uint32_t    total_t_pad    = 0u;
    uint32_t    kv_dtype       = 0u;
    bool        is_full_visit  = false;
    bool        use_wmma_bf16  = true;
    bool        rel_on_the_fly = true;
};

void hip_launch_attn_prefill_packed(void* hip_stream, const AttnPrefillPackedLaunchArgs& a);

// ============================================================================
// 4. kernels/kv_ops.hip
// ============================================================================
void hip_launch_kv_ring_unroll(void* hip_stream,
                               const void* swa_kv_rings,
                               const void* conv_rings,
                               const void* full_hot_bf16,
                               const void* dflash_kv_rings,
                               void* flat_snapshot,
                               uint32_t prompt_len,
                               uint32_t ring_capacity,
                               uint32_t kv_dtype,
                               bool include_dflash);

void hip_launch_kv_ring_reroll(void* hip_stream,
                               void* swa_kv_rings,
                               void* conv_rings,
                               void* full_hot_bf16,
                               void* dflash_kv_rings,
                               const void* flat_snapshot,
                               uint32_t prompt_len,
                               uint32_t resume_len,
                               uint32_t ring_capacity,
                               uint32_t kv_dtype,
                               bool include_dflash);

void hip_launch_kv_tree_compact(void* hip_stream,
                                void* swa_kv_rings,
                                void* conv_rings,
                                void* full_kv_slab_k,
                                void* full_kv_slab_v,
                                const void* page_table,
                                const void* win_lanes,
                                uint32_t pos0,
                                uint32_t win_len,
                                uint32_t ring_capacity,
                                uint32_t page_tokens,
                                uint32_t kv_dtype,
                                uint32_t num_full_pages_per_visit);

void hip_launch_wht128(void* hip_stream,
                       const void* in_f32,
                       void* out_f32,
                       uint32_t num_vecs);

// ============================================================================
// 5. kernels/sampler.hip
// ============================================================================
struct SamplerLaunchArgs {
    const void* logits           = nullptr; // [R, V] F32 pre-softcap
    const void* logit_bias_ids   = nullptr;
    const void* logit_bias_vals  = nullptr;
    const void* grammar_mask     = nullptr;
    const void* draft_ids        = nullptr;
    const void* draft_probs      = nullptr;
    const void* cand_ids         = nullptr;
    const void* cand_probs       = nullptr;
    const void* step_params      = nullptr;
    void*       out_feedback_dev = nullptr; // TokenFeedbackSlot
    // Internal pre-allocated scratch views
    void*       work_logits      = nullptr; // [R, V] F32
    void*       part_max         = nullptr; // [R, 64] F32
    void*       part_sum         = nullptr; // [R, 64] F32
    void*       row_max          = nullptr; // [R] F32
    void*       row_sum          = nullptr; // [R] F32
    void*       part_vals        = nullptr; // [R, 64] F32
    void*       part_ids         = nullptr; // [R, 64] I32
    void*       sampled_ids      = nullptr; // [R] I32
    uint32_t    num_rows         = 1u;
    uint32_t    vocab_size       = kVocabSizeReal;
    uint32_t    bias_count       = 0u;
    uint32_t    cand_stride      = 0u;
    uint32_t    pos0             = 0u;
    float       temperature      = 0.0f;
    float       top_p            = 1.0f;
    int32_t     top_k            = 0;
    float       min_p            = 0.0f;
    float       softcap          = kFinalLogitSoftcap;
    uint64_t    philox_seed      = 0ULL;
    bool        ignore_eos       = false;
    bool        is_verify_step   = false;
    bool        use_mode_b       = false;
};

void hip_launch_sample_or_verify(void* hip_stream, const SamplerLaunchArgs& a);

struct SampleBatchGreedyLaunchArgs {
    const void* logits             = nullptr; // [B, V] F32
    void*       out_feedback_slots = nullptr; // TokenFeedbackSlot[B]
    void*       part_vals          = nullptr; // [B, 64] F32 scratch
    void*       part_ids           = nullptr; // [B, 64] I32 scratch
    uint32_t    batch_size         = 0u;      // 1..16
    uint32_t    vocab_size         = kVocabSizeReal;
    uint32_t    ignore_eos_bits    = 0u;
    uint32_t    num_chunks         = 32u;     // <= 64, stall-safe
};

void hip_launch_sample_batch_greedy(void* hip_stream, const SampleBatchGreedyLaunchArgs& a);

struct VerifyFromArgmaxLaunchArgs {
    const void* argmax_ids       = nullptr; // [R] I32
    const void* draft_ids        = nullptr; // Optional [R-1] I32 (falls back to step_params->draft_ids)
    const void* step_params      = nullptr; // Optional fixed-address StepParams (HipGraph-safe)
    void*       out_feedback_dev = nullptr; // TokenFeedbackSlot
    uint32_t    num_rows         = 1u;
    bool        ignore_eos       = false;
    int32_t     eos_token_id     = -1;      // < 0 -> kTokEos
};

void hip_launch_verify_from_argmax_ids(void* hip_stream, const VerifyFromArgmaxLaunchArgs& a);

struct PromptLogprobsLaunchArgs {
    const void* logits            = nullptr; // [T, V] F32 pre-softcap
    const void* prompt_ids        = nullptr; // [T] I32
    void*       out_topk_ids      = nullptr; // [T, K+1] I32
    void*       out_topk_logprobs = nullptr; // [T, K+1] F32
    void*       out_topk_ranks    = nullptr; // [T, K+1] I32
    // Internal pre-allocated scratch
    void*       s1_ids            = nullptr; // [T, 64 * 64] I32
    void*       s1_vals           = nullptr; // [T, 64 * 64] F32
    void*       s1_max            = nullptr; // [T, 64] F32
    void*       s1_sum            = nullptr; // [T, 64] F32
    void*       s1_better         = nullptr; // [T, 64] U32
    uint32_t    num_tokens        = 0u;
    uint32_t    vocab_size        = kVocabSizeReal;
    uint32_t    top_k             = 20u;
    float       softcap           = kFinalLogitSoftcap;
};

void hip_launch_prompt_logprobs(void* hip_stream, const PromptLogprobsLaunchArgs& a);

} // namespace magneto::k_attn
