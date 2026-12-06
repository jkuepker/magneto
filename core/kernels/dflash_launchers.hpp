#pragma once

// kernels/dflash_launchers.hpp — Pure-C++20 Internal Launch Declarations Bridging
// `src/model/dflash_drafter.cpp` (CXX) and `kernels/dflash_ops.hip` (HIP).
// ZERO <hip/hip_runtime.h> inclusion so host CXX translation units stay clean of `-x hip`!

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <type_traits>

namespace magneto::k_dflash {
// Arch-neutral launch-arg defaults. Callers (per-model drafters) MUST set `rank`, `eos_token_id`,
// `vocab_cb` and `softcap` explicitly from their own config. `softcap <= 0` disables the final-logit
// softcap; `vocab_cb == 0` disables the candidate-ID range check.
inline constexpr uint32_t kDFlashDefaultSelectorRank = 256u;
inline constexpr int32_t  kDFlashNoEosToken          = -1;

inline constexpr uint32_t kDFlashTopK       = 16u;
inline constexpr uint32_t kDFlashTopChunks  = 64u;
inline constexpr uint32_t kDFlashMaxBlock   = 128u;
inline constexpr uint32_t kDFlashMaxTree    = 16u;
inline constexpr uint32_t kDFlashMaxBatch   = 16u;

// Fixed-address device POD updated via 1 async 64 B H2D copy before `hipGraphLaunch` so
// all ~85 DFlash2 drafter kernels replay in 1 graph launch with 0-bit-diff vs eager!
struct alignas(64) DFlashStepParamsDev {
    uint32_t anchor_pos   = 0u;
    uint32_t valid_pos_lo = 0u;
    int32_t  anchor_tok   = 0;
    uint32_t seed_lo      = 0u;
    uint32_t seed_hi      = 0u;
    float    temperature  = 0.0f;
    float    step_tau     = 0.65f;
    float    cum_cut      = 0.32f;
    uint32_t min_draft_k  = 1u;
    uint32_t ignore_eos   = 0u;
    uint32_t pad[6]       = {};
};
static_assert(sizeof(DFlashStepParamsDev) == 64u, "DFlashStepParamsDev fits in one 64 B cacheline");
static_assert(std::is_trivially_copyable_v<DFlashStepParamsDev>, "DFlashStepParamsDev must be trivially copyable");

// Deterministic 3-bucket Split-K selector shared by both eager and HipGraph DFlash2 paths:
//   <= 256  ->  8 splits ( 64 WGs/layer = 100% 64-CU saturation at ctx=128!)
//   <= 1024 -> 12 splits ( 96 WGs/layer for GSM8K & 1K!)
//   >  1024 -> 16 splits (128 WGs/layer = 2 WGs/CU at 2K SWA!)
// Keeps at most 3 tiny HipGraph cache entries (zero mid-decode recaptures) with 0-bit-diff vs eager!
inline uint32_t dflash_choose_attn_splits(uint32_t tot_k,
                                          uint32_t T,
                                          uint32_t num_kv_heads) noexcept {
    if (T == 0u || num_kv_heads == 0u) return 1u;
    uint32_t eff_splits = (tot_k <= 256u) ? 8u : ((tot_k <= 1024u) ? 12u : 16u);
    const uint32_t r_tiles = (T + 7u) / 8u;
    auto hits_stall = [](uint32_t waves) noexcept -> bool {
        if (waves < 1984u) return false;
        const uint32_t rem = waves & 2047u;
        return (rem <= 64u) || (rem >= 1984u);
    };
    while (eff_splits > 1u && hits_stall(num_kv_heads * eff_splits * r_tiles * 8u)) {
        --eff_splits;
    }
    return eff_splits;
}

// Pure-C++ POD matching GPU `DFlashTreeOutput` (100% trivially copyable for explicit D2H).
struct DFlashTreeOutputDev {
    int32_t  token_ids[16];
    int32_t  parent[16];
    uint32_t depth[16];
    uint32_t ancestor_mask[16];
    float    node_probs[16];
    uint32_t R;
    uint32_t is_tree;
    uint32_t child_count[16];
    int32_t  children[16 * 16];
};

// Pure-C++ POD for Target LM Head QuantWeightView (zero HIP headers).
struct DFlashHeadWeightArgs {
    const void* data        = nullptr;
    const void* scales      = nullptr;
    const void* amax        = nullptr;
    uint32_t    quant_kind  = 0u;
    uint32_t    rows        = 0u;
    uint32_t    cols        = 0u;
    float       outer_denom = kDefaultNvfp4OuterDenom;
    uint32_t    amax_count  = 0u;
};

inline DFlashHeadWeightArgs to_head_args(const QuantWeightView& w) noexcept {
    DFlashHeadWeightArgs a{};
    a.data        = w.data.dev_ptr;
    a.scales      = w.scales.dev_ptr;
    a.amax        = w.amax.dev_ptr;
    a.quant_kind  = static_cast<uint32_t>(w.quant_kind);
    a.rows        = w.rows;
    a.cols        = w.cols;
    a.outer_denom = w.outer_denom;
    a.amax_count  = w.amax.valid() ? static_cast<uint32_t>(w.amax.size / sizeof(float)) : 0u;
    return a;
}

struct DFlashSelectorLaunchArgs {
    const void* cand_ids       = nullptr; // [B * K_draft, 16] I32 (global token IDs)
    const void* cand_base      = nullptr; // [B * K_draft, 16] F32 (raw pre-softcap logits)
    const void* hidden_proj    = nullptr; // [B * K_draft, rank] F32
    const void* pred_cb        = nullptr; // [vocab_cb, rank] BF16
    const void* succ_cb        = nullptr; // [vocab_cb, rank] BF16
    const void* anchor_ids     = nullptr; // [B] I32
    void*       out_ids        = nullptr; // [B, out_stride] I32
    void*       out_probs      = nullptr; // [B, out_stride] F32
    void*       out_k          = nullptr; // [B] U32
    void*       out_cand_probs = nullptr; // Optional [B * K_draft, 16] F32
    uint32_t    K_draft        = 7u;
    uint32_t    top_k          = kDFlashTopK;
    uint32_t    rank           = kDFlashDefaultSelectorRank;
    uint32_t    batch_count    = 1u;
    uint32_t    out_stride     = 7u;
    int32_t     eos_token_id   = kDFlashNoEosToken;
    uint32_t    ignore_eos_mask = 0u;
    uint32_t    min_draft_k    = 1u;
    uint32_t    vocab_cb       = 0u;
    float       softcap        = 0.0f; // <= 0: no softcap
    float       step_tau       = 0.65f;
    float       cum_cut        = 0.32f;
    uint32_t    anchor_pos[16] = {};
    float       stream_temp[16]= {};
    uint32_t    seed_lo[16]    = {};
    uint32_t    seed_hi[16]    = {};
    const void* d_step_params  = nullptr; // Optional fixed-address device DFlashStepParamsDev (HipGraph)
};

struct DFlashTreeBuildLaunchArgs {
    const void* cand_ids         = nullptr; // [K_draft, 16] I32
    const void* cand_base        = nullptr; // [K_draft, 16] F32
    const void* hidden_proj      = nullptr; // [K_draft, rank] F32
    const void* pred_cb          = nullptr; // [vocab_cb, rank] BF16
    const void* succ_cb          = nullptr; // [vocab_cb, rank] BF16
    const void* anchor_id        = nullptr; // [1] I32
    void*       out_ids          = nullptr; // [K_draft] I32 (trunk)
    void*       out_probs        = nullptr; // [K_draft] F32 (trunk)
    void*       out_k            = nullptr; // [1] U32 (trunk K)
    void*       out_tree         = nullptr; // [1] DFlashTreeOutputDev
    void*       out_cand_ids     = nullptr; // [16, 16] I32 per-node cands
    void*       out_cand_probs   = nullptr; // [16, 16] F32 per-node probs
    uint32_t    K_draft          = 7u;
    uint32_t    max_tree_rows    = 8u;
    uint32_t    top_k            = kDFlashTopK;
    uint32_t    rank             = kDFlashDefaultSelectorRank;
    uint32_t    anchor_pos       = 0u;
    uint32_t    seed_lo          = 0u;
    uint32_t    seed_hi          = 0u;
    int32_t     eos_token_id     = kDFlashNoEosToken;
    uint32_t    ignore_eos       = 0u;
    uint32_t    tree_enabled     = 1u;
    uint32_t    vocab_cb         = 0u;
    uint32_t    min_draft_k      = 1u;
    float       softcap          = 0.0f; // <= 0: no softcap
    float       temperature      = 0.0f;
    float       step_tau         = 0.65f;
    float       cum_cut          = 0.32f;
    float       tau_branch_top1  = 0.75f;
    float       tau_alt          = 0.18f;
    float       tau_alt3         = 0.22f;
    float       tau_branch_path  = 0.14f;
    float       tau_branch_path3 = 0.14f;
    float       tau_ext_step     = 0.45f;
    float       tau_ext_path     = 0.08f;
    uint32_t    max_branch_s     = 3u;
    uint32_t    max_branch_depth = 2u;
    const void* d_step_params    = nullptr; // Optional fixed-address device DFlashStepParamsDev (HipGraph)
};

// Per-layer multi-slot descriptor passed by value in kernargs for single-pass batched
// `ingest_batch` & `draft_batch` (B = 1..16, zero extra H2D/VRAM slot table needed!).
struct DFlashBatchLayerSlots {
    void*    kv_k[kDFlashMaxBatch]         = {};
    void*    kv_v[kDFlashMaxBatch]         = {};
    uint32_t pos0[kDFlashMaxBatch]         = {};
    uint32_t valid_pos_lo[kDFlashMaxBatch] = {};
    uint32_t ring_cap[kDFlashMaxBatch]     = {};
    uint32_t src_row_off[kDFlashMaxBatch]  = {};
    uint32_t dst_row_off[kDFlashMaxBatch]  = {};
    uint32_t num_rows[kDFlashMaxBatch]     = {};
    uint32_t batch_size                    = 0u;
};
static_assert(std::is_trivially_copyable_v<DFlashBatchLayerSlots>,
              "DFlashBatchLayerSlots must be trivially copyable");

// ============================================================================
// Pure-C++ Launch Declarations Implemented in `kernels/dflash_ops.hip`
// ============================================================================
void hip_launch_dflash_lookup_embed(void* hip_stream,
                                    const void* token_ids,
                                    const void* embed_table,
                                    void* out_embeds,
                                    uint32_t num_tokens,
                                    uint32_t hidden_size,
                                    uint32_t vocab_size);

void hip_launch_dflash_concat_taps(void* hip_stream,
                                   const void* tap0,
                                   const void* tap1,
                                   const void* tap2,
                                   const void* tap3,
                                   void* out_cat,
                                   uint32_t num_rows,
                                   uint32_t hidden_size);

void hip_launch_dflash_concat_taps_batch(void* hip_stream,
                                         const void* tap0,
                                         const void* tap1,
                                         const void* tap2,
                                         const void* tap3,
                                         void* out_cat,
                                         const DFlashBatchLayerSlots& slots,
                                         uint32_t max_rows_per_slot,
                                         uint32_t hidden_size);

void hip_launch_dflash_build_block_and_norm(void* hip_stream,
                                            const void* anchor_embeds,
                                            const void* mask_embed,
                                            const void* ln1_w,
                                            void* out_x0,
                                            void* out_norm,
                                            uint32_t total_rows,
                                            uint32_t seq_len,
                                            uint32_t hidden_size,
                                            float eps);

void hip_launch_dflash_rmsnorm(void* hip_stream,
                               const void* src_bf16,
                               const void* norm_w,
                               void* dst_bf16,
                               uint32_t num_rows,
                               uint32_t dim,
                               uint32_t src_row_offset,
                               uint32_t seq_stride,
                               uint32_t pack_k,
                               float eps);

// ModelOpt NVFP4_G16 linear (`w [N_tot, K/2] U8`, `sc [N_tot, K/16] FP8 E4M3`, 3-segment `sc2`).
void hip_launch_dflash_linear_nvfp4(void* hip_stream,
                                    const void* x_bf16,
                                    const void* w_u8,
                                    const void* sc_fp8,
                                    void* out_raw,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t row_offset_w,
                                    uint32_t seg0_n,
                                    uint32_t seg1_n,
                                    float sc2_0,
                                    float sc2_1,
                                    float sc2_2,
                                    bool out_f32);

// Native BF16 linear (`w [N_tot, K] BF16`).
void hip_launch_dflash_linear_bf16(void* hip_stream,
                                   const void* x_bf16,
                                   const void* w_bf16,
                                   void* out_raw,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t row_offset_w,
                                   bool out_f32);

// ModelOpt NVFP4_G16 fused SwiGLU (`w_gu [2*I, H/2]`, `sc_gu [2*I, H/16]` -> `out_mid [M, I]` BF16).
void hip_launch_dflash_swiglu_nvfp4(void* hip_stream,
                                    const void* x_bf16,
                                    const void* w_gu_u8,
                                    const void* sc_gu_fp8,
                                    void* out_mid_bf16,
                                    uint32_t M,
                                    uint32_t I,
                                    uint32_t H,
                                    float sc2_gate,
                                    float sc2_up);

// Native BF16 fused SwiGLU (`w_gu [2*I, H]`).
void hip_launch_dflash_swiglu_bf16(void* hip_stream,
                                   const void* x_bf16,
                                   const void* w_gu_bf16,
                                   void* out_mid_bf16,
                                   uint32_t M,
                                   uint32_t I,
                                   uint32_t H);

// Grouped dynamic causal convolution (branch 0, no residual).
void hip_launch_dflash_dyn_conv(void* hip_stream,
                                const void* x_bf16,
                                const void* dyn_kp_bf16,
                                const void* base_k_bf16,
                                void* out_bf16,
                                uint32_t T,
                                uint32_t H,
                                uint32_t G,
                                uint32_t K_conv,
                                uint32_t branch_idx,
                                uint32_t seq_len);

// Fused grouped dynamic causal convolution (branch 1) + residual add + RMSNorm (+ optional pack_k).
void hip_launch_dflash_dyn_conv_res_norm(void* hip_stream,
                                         const void* x_bf16,
                                         const void* dyn_kp_bf16,
                                         const void* base_k_bf16,
                                         const void* residual_bf16,
                                         const void* norm_w_bf16,
                                         void* out_res_bf16,
                                         void* out_norm_bf16,
                                         uint32_t T,
                                         uint32_t H,
                                         uint32_t G,
                                         uint32_t K_conv,
                                         uint32_t branch_idx,
                                         uint32_t seq_len,
                                         uint32_t pack_k,
                                         float eps);

// QK-RMSNorm + NeoX half-split RoPE + ring KV append (supports both ingest `has_q=false` and draft `has_q=true`).
void hip_launch_dflash_qk_rope_write_ring(void* hip_stream,
                                          const void* qkv_in_bf16,
                                          const void* q_norm_w,
                                          const void* k_norm_w,
                                          void* q_out_bf16,
                                          void* kv_k_ring,
                                          void* kv_v_ring,
                                          uint32_t M,
                                          uint32_t pos0,
                                          uint32_t num_q_heads,
                                          uint32_t num_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t ring_cap,
                                          bool has_q,
                                          float eps,
                                          float rope_theta,
                                          const void* d_step_params = nullptr);

// GQA-4 Split-K non-causal sliding-window-2048 block attention + ascending split combine.
void hip_launch_dflash_block_attn(void* hip_stream,
                                  const void* q_rot_bf16,
                                  const void* kv_k_ring,
                                  const void* kv_v_ring,
                                  void* scratch_ml,
                                  void* scratch_acc,
                                  void* out_attn_bf16,
                                  uint32_t T,
                                  uint32_t pos0,
                                  uint32_t valid_pos_lo,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t ring_cap,
                                  uint32_t window,
                                  uint32_t num_splits,
                                  const void* d_step_params = nullptr,
                                  bool is_causal = false);

// Multi-slot batched QK-RMSNorm + NeoX RoPE + per-slot ring KV write (ingest_batch & draft_batch).
void hip_launch_dflash_qk_rope_write_ring_batch(void* hip_stream,
                                                const void* qkv_in_bf16,
                                                const void* q_norm_w,
                                                const void* k_norm_w,
                                                void* q_out_bf16,
                                                const DFlashBatchLayerSlots& slots,
                                                uint32_t max_rows_per_slot,
                                                uint32_t num_q_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                bool has_q,
                                                float eps,
                                                float rope_theta);

// Multi-slot batched GQA-4 Split-K non-causal SWA-2048 block attention across B = 1..16 slots.
void hip_launch_dflash_block_attn_batch(void* hip_stream,
                                        const void* q_rot_bf16,
                                        const DFlashBatchLayerSlots& slots,
                                        void* scratch_ml,
                                        void* scratch_acc,
                                        void* out_attn_bf16,
                                        uint32_t seq_len,
                                        uint32_t num_q_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t window,
                                        uint32_t num_splits,
                                        bool is_causal = false);

// 32K shortlist (or full 200K) LM head projection supporting BF16, P12, FP8_PerRow & NVFP4 target heads.
void hip_launch_dflash_lm_head(void* hip_stream,
                               const void* h_final_bf16,
                               const DFlashHeadWeightArgs& w_head,
                               const void* shortlist_ids_u32, // Optional [out_vocab] U32; nullptr => direct rows
                               void* out_logits_f32,          // [M, out_vocab] F32 pre-softcap
                               uint32_t M,
                               uint32_t out_vocab,
                               uint32_t H,
                               bool gather_by_shortlist);

// Deterministic 2-stage Top-16 extraction + optional inline shortlist remap -> global token IDs.
void hip_launch_dflash_top16(void* hip_stream,
                             const void* logits_f32,
                             const void* shortlist_ids_u32, // Optional remap LUT
                             void* scratch_s1_ids,          // [M, num_chunks * 16] I32
                             void* scratch_s1_vals,         // [M, num_chunks * 16] F32
                             void* out_cand_ids,            // [M, 16] I32
                             void* out_cand_vals,           // [M, 16] F32
                             uint32_t M,
                             uint32_t vocab_size,
                             uint32_t num_chunks,
                             uint32_t shortlist_vocab);

// Pairwise `CandidateSelector` (`after_correction` softcap-30, greedy & Philox T>0, Mode B probs).
void hip_launch_dflash_cand_select(void* hip_stream, const DFlashSelectorLaunchArgs& a);

// Adaptive multi-branch tree builder (`DFlashTreeOutputDev` + per-node Mode B probs).
void hip_launch_dflash_tree_build(void* hip_stream, const DFlashTreeBuildLaunchArgs& a);

// Hazard-free compaction of all 4 DFlash2 tap buffers along winning tree lanes.
void hip_launch_dflash_compact_taps(void* hip_stream,
                                    void* tap0,
                                    void* tap1,
                                    void* tap2,
                                    void* tap3,
                                    const uint32_t win_lanes[16],
                                    uint32_t win_len,
                                    uint32_t H);

} // namespace magneto::k_dflash
