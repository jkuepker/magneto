#pragma once

// models/inkling2/src/attn_dispatch.hpp — Pure-C++20 Host Dispatch Layer for Module 2b:
//   - Embedding lookup + RMSNorm (`launch_embed_norm`, `launch_rmsnorm`)
//   - Cross-pass Loop Message Pre-Mix, AttnResMix, LoopBlend, Static Short-Conv & MoE Router + GPU Expert Union
//   - Wave32 GQA-3 Split-K Decode/Verify Attention (`exact_rows` 0-bit-diff & KV-sharing GQA)
//   - Chunked Prefill FlashAttention (BF16 WMMA / SIMT + FP32 acc, on-the-fly rank-16 rel-pos bias; NEVER FP8)
//   - Discrete-VRAM KV Ring Unroll/Reroll, Tree Compaction & Wave32 WHT-128 Butterfly
//   - GPU Sampler / Rejection Verification (Mandatory Softcap-30, Mode A Philox, Mode B norm(max(0,p-q))) & Prompt Logprobs
//
// ZERO <hip/hip_runtime.h> inclusion! All GPU buffers are `DeviceView` / `DeviceBuffer`.
// Pre-allocates all internal scratch once in `init()` — zero runtime allocations during serving.

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"

#include <cstdint>
#include <type_traits>

namespace magneto {
using namespace magneto::inkling2;

// ============================================================================
// Batched Multi-Slot Decode Descriptor & Dispatch Structs (`B = 1..16`)
// ============================================================================
struct alignas(16) BatchSlotDesc {
    uint64_t swa_k_ptr          = 0ULL; // SWA kv_cache_k OR Full kv_cache_k device ptr
    uint64_t swa_v_ptr          = 0ULL; // SWA kv_cache_v OR Full kv_cache_v device ptr
    uint64_t conv_k_ptr         = 0ULL; // Per-visit K short-conv ring [19, 1024] BF16
    uint64_t conv_v_ptr         = 0ULL; // Per-visit V short-conv ring [19, 1024] BF16
    uint64_t hot_ptr            = 0ULL; // Full only: hot BF16 [68, 2, 8, 128] (0 if unused)
    uint64_t scales_k_ptr       = 0ULL; // Quantized KV scales_k (0 for BF16)
    uint64_t scales_v_ptr       = 0ULL; // Quantized KV scales_v (0 for BF16)
    uint64_t page_table_ptr     = 0ULL; // Full only: I32[max_pages] page table (0 for SWA)
    uint64_t attn_conv_ring_ptr = 0ULL; // Per-visit attn_sconv ring [19, 2304] BF16
    uint64_t mlp_conv_ring_ptr  = 0ULL; // Per-visit mlp_sconv ring [19, 2304] BF16
    uint32_t pos                = 0u;   // Current token position of slot b
    uint32_t ring_cap           = 1040u;
    uint32_t page_tokens        = 256u;
    uint32_t pad                = 0u;
};
static_assert(sizeof(BatchSlotDesc) == 96u, "BatchSlotDesc ABI must be 96 B");
static_assert(std::is_trivially_copyable_v<BatchSlotDesc>, "BatchSlotDesc must be trivially copyable");

struct AttnDecodeBatchArgs {
    // Stacked [B, ...] BF16 inputs/outputs across all B active decode slots (B in [1..16]):
    DeviceView           q_raw;            // [B, 3072] BF16
    DeviceView           r_raw;            // [B, 384]  BF16
    DeviceView           gate;             // [B, 3072] BF16
    DeviceView           sink;             // [B, 24]   BF16
    DeviceView           k_raw;            // [B, 1024] BF16
    DeviceView           v_raw;            // [B, 1024] BF16
    DeviceView           k_taps;           // [B, 32]   BF16 (Full visits only)
    DeviceView           v_taps;           // [B, 32]   BF16 (Full visits only)
    // Shared visit weights:
    DeviceView           q_l2_scale;       // [24, 128] BF16
    DeviceView           rel_l2_scale;     // [24, 16]  BF16
    DeviceView           rel_proj_t;       // [1024, 16] BF16
    DeviceView           k_sconv_w;        // [4, 1024] BF16
    DeviceView           v_sconv_w;        // [4, 1024] BF16
    // Stacked output + optional split-KV scratch (falls back to pre-allocated decode_buf_):
    DeviceView           out_gated;        // [B, 3072] BF16
    DeviceView           scratch_split_kv;
    // Per-slot descriptors: pass EITHER `slots_dev` in VRAM OR `slots_host` on CPU (passed by value):
    DeviceView           slots_dev;        // Optional DeviceView of BatchSlotDesc[B]
    const BatchSlotDesc* slots_host    = nullptr;
    uint32_t             batch_size    = 0u;
    uint32_t             max_pos       = 0u; // Optional upper bound on pos[b] when slots_dev is used
    KVDtype              kv_dtype      = KVDtype::BF16;
    bool                 is_full_visit = false;
    bool                 exact_rows    = true;
    uint32_t             rows_per_slot = 1u;    // 1..8 (stacked [B * rows_per_slot, ...], causal within each slot)
    bool                 open_verify   = false; // Non-mutating open verify into KV ring margin / paged tail
};

struct SconvStaticBatchArgs {
    DeviceView           x_bf16;                     // [B, C] BF16 (attn_proj or moe_out)
    DeviceView           sconv_w;                    // [4, C] BF16 lag-major
    DeviceView           out_bf16;                   // Optional [B, C] BF16
    DeviceView           attn_out_bf16;              // Optional [B, C] BF16 (for fused residual update)
    DeviceView           blocks_bf16;                // Optional blocks buffer (when update_residual && is_block_first)
    DeviceView           partial_bf16;               // Optional [B, C] BF16 (updated in-place when update_residual)
    DeviceView           slots_dev;                  // Optional DeviceView of BatchSlotDesc[B]
    const BatchSlotDesc* slots_host               = nullptr;
    uint32_t             batch_size               = 0u;
    uint32_t             channels                 = kHiddenSize;
    uint32_t             ring_rows                = kSConvHistory + kRingMargin; // 19
    uint32_t             num_blocks               = 0u;
    uint64_t             blocks_slot_stride_elems = 0ULL; // 0 => [max_blocks, B, C]; >0 => [B, max_blocks, C] with stride
    bool                 use_mlp_ring             = false; // false => attn_conv_ring_ptr, true => mlp_conv_ring_ptr
    bool                 write_ring               = true;
    bool                 update_residual          = false;
    bool                 is_block_first           = false;
    float                cscale                   = 0.44721359549995793f; // 5^-0.5
    uint32_t             rows_per_slot            = 1u;    // 1..8 (stacked [B * rows_per_slot, C])
    bool                 open_verify              = false; // Non-mutating open verify write into conv ring margin
};

// ============================================================================
// Packed Multi-Request Prefill Descriptor & Dispatch Struct (Up to 16 Seqs, T <= 2048)
// ============================================================================
struct alignas(16) PackedPrefillSeqDesc {
    uint64_t conv_ring_k_ptr = 0ULL; // Per-visit K short-conv ring [19, 1024] BF16
    uint64_t conv_ring_v_ptr = 0ULL; // Per-visit V short-conv ring [19, 1024] BF16
    uint64_t kv_cache_k_ptr  = 0ULL; // SWA kv_cache_k OR Full kv_cache_k device ptr
    uint64_t kv_cache_v_ptr  = 0ULL; // SWA kv_cache_v OR Full kv_cache_v device ptr
    uint64_t kv_scales_k_ptr = 0ULL; // Quantized KV scales_k (0 for BF16)
    uint64_t kv_scales_v_ptr = 0ULL; // Quantized KV scales_v (0 for BF16)
    uint64_t kv_hot_bf16_ptr = 0ULL; // Full only: hot BF16 [68, 2, 8, 128] (0 if unused)
    uint64_t page_table_ptr  = 0ULL; // Full only: I32[max_pages] page table (0 for SWA)
    uint32_t tok_offset      = 0u;   // Start token offset in packed [total_tokens, ...] tensors
    uint32_t tok_len         = 0u;   // Number of tokens for this sequence in this packed batch
    uint32_t pos0            = 0u;   // Starting sequence position (supports chunked prefill pos0 > 0)
    uint32_t ring_capacity   = 1040u;
    uint32_t page_tokens     = 256u;
    uint32_t pad[3]          = {};
};
static_assert(sizeof(PackedPrefillSeqDesc) == 96u, "PackedPrefillSeqDesc ABI must be 96 B");
static_assert(std::is_trivially_copyable_v<PackedPrefillSeqDesc>, "PackedPrefillSeqDesc must be trivially copyable");

struct AttnPrefillPackedArgs {
    static constexpr uint32_t kMaxPackedSeqs = 16u;

    // Concatenated [total_tokens, ...] BF16 inputs/outputs across all `num_seqs` packed requests:
    DeviceView                  q_raw;            // [total_tokens, 3072] BF16
    DeviceView                  r_raw;            // [total_tokens, 384]  BF16
    DeviceView                  gate;             // [total_tokens, 3072] BF16
    DeviceView                  sink;             // [total_tokens, 24]   BF16
    DeviceView                  k_raw;            // [total_tokens, 1024] BF16
    DeviceView                  v_raw;            // [total_tokens, 1024] BF16
    DeviceView                  k_taps;           // [total_tokens, 32]   BF16 (Full visits only)
    DeviceView                  v_taps;           // [total_tokens, 32]   BF16 (Full visits only)
    // Shared visit weights:
    DeviceView                  q_l2_scale;       // [24, 128] BF16
    DeviceView                  rel_l2_scale;     // [24, 16]  BF16
    DeviceView                  rel_proj_t;       // [1024, 16] BF16
    DeviceView                  k_sconv_w;        // [4, 1024] BF16
    DeviceView                  v_sconv_w;        // [4, 1024] BF16
    // Concatenated output + optional scratch (falls back to pre-allocated work_buf_):
    DeviceView                  out_gated;        // [total_tokens, 3072] BF16
    DeviceView                  scratch;
    // Per-sequence descriptors on host (up to 16 sequences packed into ONE launch):
    const PackedPrefillSeqDesc* seqs           = nullptr;
    uint32_t                    num_seqs       = 0u;
    uint32_t                    total_tokens   = 0u; // Sum (or upper bound) of packed tokens
    KVDtype                     kv_dtype       = KVDtype::BF16;
    bool                        is_full_visit  = false;
    bool                        use_wmma_bf16  = true;
    bool                        rel_on_the_fly = true;
};

// ============================================================================
// Standalone Dispatch Structs for Embed+Norm, RMSNorm, and WHT-128
// ============================================================================
struct EmbedNormDispatch {
    DeviceView token_ids;    // [T] I32 in VRAM (ignored when step_params.valid())
    DeviceView embed_w;      // [vocab_size, hidden_size] BF16
    DeviceView embed_norm_w; // [hidden_size] BF16
    DeviceView out_x0;       // [T, hidden_size] BF16
    DeviceView step_params;  // Optional fixed-address device StepParams (HIP Graph-invariant token_ids)
    uint32_t   num_tokens  = 1;
    uint32_t   vocab_size  = kVocabSizeReal;
    uint32_t   hidden_size = kHiddenSize;
    float      eps         = kRmsNormEps;
};

struct RmsNormDispatch {
    DeviceView x_bf16;       // [T, hidden_size] BF16
    DeviceView norm_w;       // [hidden_size] BF16
    DeviceView out_bf16;     // [T, hidden_size] BF16
    uint32_t   num_rows    = 1;
    uint32_t   hidden_size = kHiddenSize;
    float      eps         = kRmsNormEps;
};

struct Wht128Dispatch {
    DeviceView in_f32;       // [num_vecs, 128] F32
    DeviceView out_f32;      // [num_vecs, 128] F32 (may alias in_f32)
    uint32_t   num_vecs = 0;
};

// Locked Option A GPU Expert Union Table ABI (`WoPostNormRouteDispatch.out_union_table` -> `MoeFusedTailDispatch`):
//   Offset 0..15:  ExpertUnionHeader (16 B)
//   Offset 16..:   ExpertUnionEntry[128] (24 B each, sorted ascending expert_id; 0xFF for unused row slots)
struct alignas(16) ExpertUnionHeader {
    uint32_t u_count;
    uint32_t num_rows;
    uint32_t pad[2];
};
static_assert(sizeof(ExpertUnionHeader) == 16, "ExpertUnionHeader ABI frozen at 16 B");

struct ExpertUnionEntry {
    uint32_t expert_id;
    uint32_t row_mask;
    uint8_t  slot_for_row[16];
};
static_assert(sizeof(ExpertUnionEntry) == 24, "ExpertUnionEntry ABI frozen at 24 B");

inline constexpr uint64_t kExpertUnionTableBytes =
    sizeof(ExpertUnionHeader) + static_cast<uint64_t>(kNumExperts) * sizeof(ExpertUnionEntry); // 3088 B

// ============================================================================
// AttnDispatcher — Owns Pre-Allocated Device Scratch & Dispatches Module 2b Kernels
// ============================================================================
class AttnDispatcher {
public:
    static constexpr uint32_t kDefaultMaxRows       = 2048;
    static constexpr uint32_t kDefaultMaxVerifyRows = 16;
    static constexpr uint32_t kDefaultMaxPlpChunk   = 256;
    static constexpr uint32_t kMaxDecodeRows        = 16;
    static constexpr uint32_t kMaxDecodeSplits      = 60; // Avoids 2048-wave stall (32*60=1920, 96*60=5760)

    AttnDispatcher() noexcept = default;
    ~AttnDispatcher() = default;

    AttnDispatcher(const AttnDispatcher&) = delete;
    AttnDispatcher& operator=(const AttnDispatcher&) = delete;
    AttnDispatcher(AttnDispatcher&&) noexcept = default;
    AttnDispatcher& operator=(AttnDispatcher&&) noexcept = default;

    // Pre-allocates all internal VRAM scratch buffers once at startup.
    Status init(HipDevice& device,
                uint32_t max_rows        = kDefaultMaxRows,
                uint32_t max_verify_rows = kDefaultMaxVerifyRows,
                uint32_t max_plp_chunk   = kDefaultMaxPlpChunk);

    bool     initialized() const noexcept { return device_ != nullptr; }
    uint32_t max_rows() const noexcept { return max_rows_; }
    uint32_t max_verify_rows() const noexcept { return max_verify_rows_; }
    uint32_t max_plp_chunk() const noexcept { return max_plp_chunk_; }
    uint32_t max_decode_splits() const noexcept { return kMaxDecodeSplits; }

    // Optional speculative tree conv topology for `k_sconv_static` (`R = 2..16`, `--spec dflash-tree`).
    void set_tree_topology(const int8_t parent[16], uint32_t num_rows);
    void clear_tree_topology() noexcept;

    // 1. Embedding, RMSNorm, Loop/AttnRes, Short-Conv, Router & Dense Visit Projections
    void launch_embed_norm(HipStream& s, const EmbedNormDispatch& p);
    void launch_rmsnorm(HipStream& s, const RmsNormDispatch& p);
    void launch_loop_msg_pre(HipStream& s, const LoopMsgPreDispatch& p);
    void launch_mix_route_fused(HipStream& s, const MixRouteFusedDispatch& p);
    void launch_conv_next_mix_fused(HipStream& s, const ConvNextMixFusedDispatch& p);
    void launch_visit_prep_inproj(HipStream& s, const VisitPrepInProjDispatch& p);
    void launch_wo_postnorm_route(HipStream& s, const WoPostNormRouteDispatch& p);
    void launch_in_proj(HipStream& s, const InProjDispatch& p);
    void launch_wo_proj(HipStream& s, const WoProjDispatch& p);
    void launch_sconv_static_batch(HipStream& s, const SconvStaticBatchArgs& p);

    // 2. Attention Decode/Verify, Batched Multi-Slot Decode & Chunked/Packed Prefill (BF16 WMMA / SIMT + FP32 acc)
    void launch_attn_decode_fused(HipStream& s, const AttnDecodeFusedDispatch& p);
    void launch_attn_decode_batch(HipStream& s, const AttnDecodeBatchArgs& p);
    void launch_attn_prefill(HipStream& s, const AttnPrefillDispatch& p);
    void launch_attn_prefill_packed(HipStream& s, const AttnPrefillPackedArgs& p);

    // 3. Discrete-VRAM KV Ring Unroll/Reroll, Tree Compaction & Orthogonal WHT-128
    void launch_kv_ring_unroll(HipStream& s, const KvRingSnapshotDispatch& p);
    void launch_kv_ring_reroll(HipStream& s, const KvRingSnapshotDispatch& p, uint32_t resume_len = 0);
    void launch_kv_tree_compact(HipStream& s, const KvTreeCompactDispatch& p);
    void launch_wht128(HipStream& s, const Wht128Dispatch& p);

    // 4. GPU Sampler / Rejection Verification & Exact Prompt Logprobs Top-K
    void launch_sample_or_verify(HipStream& s, const SamplerDispatch& p);
    void launch_sample_batch_greedy(HipStream& s,
                                    const DeviceView& logits,
                                    const DeviceView& out_feedback_slots,
                                    uint32_t batch_size,
                                    uint32_t vocab_size,
                                    uint32_t ignore_eos_bits = 0u);
    void launch_verify_from_argmax_ids(HipStream& s,
                                       const DeviceView& argmax_ids,
                                       const DeviceView& draft_ids,
                                       const DeviceView& step_params,
                                       const DeviceView& out_feedback_dev,
                                       uint32_t num_rows,
                                       bool ignore_eos = false,
                                       int32_t eos_token_id = -1);
    void launch_prompt_logprobs(HipStream& s, const PromptLogprobsTopKDispatch& p);

    // Exact buffer-sizing helpers for callers allocating their own workspaces / snapshot buffers.
    static uint64_t compute_ring_snapshot_bytes(uint32_t prompt_len,
                                                uint32_t ring_capacity,
                                                KVDtype kv_dtype,
                                                bool include_dflash) noexcept;
    static uint64_t compute_prefill_scratch_bytes(uint32_t num_tokens,
                                                  bool rel_on_the_fly = true) noexcept;
    static uint64_t compute_decode_scratch_bytes(uint32_t max_rows = kMaxDecodeRows,
                                                 uint32_t max_splits = kMaxDecodeSplits) noexcept;

private:
    // Internal helpers for LoopBlend and hipBLASLt prefill projection paths.
    void run_loop_blend(HipStream& s,
                        const DeviceView& dest_f32,
                        const DeviceView& msgs_f32,
                        const QuantWeightView* ctrl_down,
                        const QuantWeightView* ctrl_gain,
                        const QuantWeightView* ctrl_forget,
                        const DeviceView* norm_w,
                        const DeviceView* out_x,
                        uint32_t num_rows,
                        uint32_t S,
                        uint32_t Sd,
                        bool exact_rows,
                        bool pair_already_built,
                        const DeviceView& pair_ws,
                        const DeviceView& h_ws,
                        const DeviceView& gn_ws,
                        const DeviceView& fg_ws,
                        const DeviceView& part_ss_ws,
                        const DeviceView& deq_ws);

    bool run_dense_gemm_bf16(HipStream& s,
                             const DeviceView& x_bf16,
                             const QuantWeightView& w,
                             uint32_t row_start,
                             uint32_t out_rows,
                             uint32_t in_cols,
                             const DeviceView& out_bf16,
                             uint32_t num_rows,
                             const DeviceView& deq_ws);

    bool run_dense_gemm_f32(HipStream& s,
                            const DeviceView& x_bf16,
                            const QuantWeightView& w,
                            uint32_t out_rows,
                            uint32_t in_cols,
                            const DeviceView& out_f32,
                            uint32_t num_rows,
                            const DeviceView& deq_ws);

    HipDevice*   device_          = nullptr;
    uint32_t     max_rows_        = 0;
    uint32_t     max_verify_rows_ = 0;
    uint32_t     max_plp_chunk_   = 0;

    bool         tree_active_       = false;
    uint32_t     tree_rows_         = 0u;
    uint32_t     tree_parent_pk_[4] = {};

    // Pre-allocated discrete-VRAM scratch buffers (zero runtime allocations in serving).
    DeviceBuffer work_buf_;    // Shared transient workspace for loop_ops / in_proj / wo_proj / attn_prefill
    DeviceBuffer decode_buf_;  // Pre-allocated attn_decode scratch (R<=16, splits<=60)
    DeviceBuffer sampler_buf_; // Pre-allocated sampler work_logits & reduction buffers
    DeviceBuffer plp_buf_;     // Pre-allocated prompt_logprobs stage-1 top-K & stats buffers
};

} // namespace magneto
