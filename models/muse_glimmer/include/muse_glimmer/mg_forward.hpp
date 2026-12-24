#pragma once

// models/muse_glimmer/include/muse_glimmer/mg_forward.hpp — Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2)
// pure-C++20 IEEE-FP32 reference math & contract helpers (docs/plans/2026-12-18-muse-glimmer-15-contract.md §3, §5).

#include "magneto/types.hpp"
#include "muse_glimmer/config.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace magneto::muse_glimmer {

// ============================================================================
// 1. DFlash-2 Assistant Contract Constants (Contract §5)
// ============================================================================
inline constexpr uint32_t kDflashNumLayers      = 5u;
inline constexpr uint32_t kDflashNumHeads       = 32u;
inline constexpr uint32_t kDflashNumKvHeads     = 8u;
inline constexpr uint32_t kDflashHeadDim        = 128u;
inline constexpr uint32_t kDflashBlockSize      = 16u;
inline constexpr uint32_t kDflashMaxDraftK      = 15u;
inline constexpr int32_t  kDflashMaskTokenId    = 201818;
inline constexpr uint32_t kDflashConvKernelSize = 2u;
inline constexpr uint32_t kDflashConvGroupSize  = 16u;
inline constexpr uint32_t kDflashSelectorRank   = 256u;
inline constexpr uint32_t kDflashSelectorTopK   = 16u;
inline constexpr std::array<uint32_t, 5> kDflashTapLayers = {1u, 13u, 25u, 37u, 49u};

constexpr bool is_dflash_tap_layer(uint32_t layer) noexcept {
    for (uint32_t tap : kDflashTapLayers) {
        if (tap == layer) return true;
    }
    return false;
}

// Validates a proposed DFlash-2 draft block (block_size=16, 1 anchor + k<=15 mask slots,
// and target embed_norm vs raw un-normed drafter embedding contract).
Status validate_dflash_draft_block(uint32_t draft_k, std::span<const int32_t> block_tokens,
                                   bool target_uses_embed_norm, bool drafter_uses_embed_norm);

// ============================================================================
// 2. Primitive IEEE-FP32 Target Math Operators (Contract §3)
// ============================================================================

// Weightless RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps).
// Used for target `embed_norm` (eps=1e-5) and QK norm (eps=1e-5; Q is additionally scaled by qk_scale_factor).
void mg_rmsnorm_noscale(std::span<const float> x, float eps, float scale, std::span<float> out) noexcept;

// Centered RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * (1.0f + w[i]).
// `input_layernorm` / `pre_feedforward_layernorm` use eps=1e-5;
// `post_attention_layernorm` / `post_feedforward_layernorm` use eps=1e-8 (NOT 1e-5!).
void mg_centered_rmsnorm(std::span<const float> x, std::span<const float> w, float eps,
                         std::span<float> out) noexcept;

// Standard RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * w[i] (NOT 1 + w!).
// Used for final `model.language_model.norm` (eps=1e-5).
void mg_standard_rmsnorm(std::span<const float> x, std::span<const float> w, float eps,
                         std::span<float> out) noexcept;

// NeoX rotate_half RoPE applied in-place across `num_heads` contiguous heads of `head_dim` (even).
// Called ONLY on SWA layers (`!cfg.is_full(layer)`); full layers are NoPE.
void mg_apply_rope_neox(std::span<float> x, uint32_t num_heads, uint32_t head_dim, uint32_t pos,
                        float rope_theta) noexcept;

// Single-step GQA causal attention over cached K/V (`seq_len` positions [0..pos], pos == seq_len - 1),
// honoring sliding window `[max(0, pos - (window - 1)), pos]` when `!is_full`, or full `[0, pos]` when `is_full`,
// followed by gated output `attn_out[i] *= sigmoid(gate[i])`.
// Shapes: q [num_heads * head_dim], gate [num_heads * head_dim],
//         k_cache / v_cache [seq_len * num_kv_heads * head_dim], out [num_heads * head_dim].
Status mg_gqa_gated_attention_step(std::span<const float> q, std::span<const float> gate,
                                   std::span<const float> k_cache, std::span<const float> v_cache,
                                   uint32_t seq_len, uint32_t num_heads, uint32_t num_kv_heads,
                                   uint32_t head_dim, uint32_t sliding_window, bool is_full,
                                   std::span<float> out);

// SwiGLU activation: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].
void mg_swiglu(std::span<const float> gate, std::span<const float> up, std::span<float> out) noexcept;

// Final logit scaling + softcap: out[i] = softcap * tanh(logits[i] * output_multiplier / softcap).
void mg_final_logits_softcap(std::span<const float> logits, float output_multiplier, float softcap,
                             std::span<float> out) noexcept;

// ============================================================================
// 3. Full Reference Layer & Multi-Layer Forward Pass (CPU Verification Oracle)
// ============================================================================
struct MgRefLayerWeights {
    std::vector<float> input_ln;          // [H]
    std::vector<float> post_attn_ln;      // [H]
    std::vector<float> pre_ffn_ln;        // [H]
    std::vector<float> post_ffn_ln;       // [H]
    std::vector<float> q_proj;            // [Hq*Dh, H]
    std::vector<float> gate_proj_attn;    // [Hq*Dh, H]
    std::vector<float> k_proj;            // [Hkv*Dh, H]
    std::vector<float> v_proj;            // [Hkv*Dh, H]
    std::vector<float> o_proj;            // [H, Hq*Dh]
    std::vector<float> mlp_gate_proj;     // [I, H]
    std::vector<float> mlp_up_proj;       // [I, H]
    std::vector<float> mlp_down_proj;     // [H, I]
};

struct MgRefModelWeights {
    MuseGlimmerConfig              cfg;
    std::vector<float>             embed_tokens; // [V, H]
    std::vector<MgRefLayerWeights> layers;       // [L]
    std::vector<float>             final_norm;   // [H]
    std::vector<float>             lm_head;      // [V, H]
};

struct MgRefKvCache {
    // Per-layer contiguous [seq_len, Hkv * Dh] buffers.
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;
    uint32_t                        seq_len = 0;

    void init(uint32_t num_layers) {
        k.assign(num_layers, {});
        v.assign(num_layers, {});
        seq_len = 0;
    }
};

// Executes one full target decode step at `token_id`, appending K/V into `cache`, optionally recording
// post-layer residual taps for DFlash-2 (`out_taps`), and writing softcapped logits `[V]` into `out_logits`.
Status mg_ref_forward_step(const MgRefModelWeights& model, uint32_t token_id, MgRefKvCache* cache,
                           std::vector<float>* out_logits,
                           std::vector<std::vector<float>>* out_taps = nullptr);

// Reference row-major matrix-vector multiply y[N] = W[N, K] * x[K] (FP32 exact accumulate).
void mg_matvec_f32(std::span<const float> w, std::span<const float> x, uint32_t n, uint32_t k,
                   std::span<float> y) noexcept;

} // namespace magneto::muse_glimmer
