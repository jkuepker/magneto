#pragma once

// models/nemochonk/include/nemochonk/config.hpp — Mistral `params.json` (NemoChonk / Mistral5 hybrid) ->
// NemoChonkConfig, plus the constexpr `hybrid_layer_pattern` -> block mapping (`blocks_of_sublayers`).
//
// Pattern grammar (one char per sublayer, docs/plans/2026-12-18-nemochonk-architecture.md §2):
//   'M' GDP mixer / '*' DSA mixer  -> starts a new block (block_idx = number of mixers before it)
//   '-' dense FFN                  -> attaches to the preceding mixer's block; its weights live under its OWN
//                                     safetensors index `layers.{ffn_sublayer}.*`
//   'E' shortcut latent MoE        -> attaches to the preceding mixer's block; its weights live under the
//                                     MIXER's safetensors index `layers.{mixer_sublayer}.*`
//   A block has at most one FFN; a mixer followed directly by another mixer has none (`ffn_sublayer == -1`).
//
// Every dimension is read from params.json (nothing is defaulted to the 95B values), so a synthetic
// `nemochonk-tiny` parses as well as the real checkpoint.

#include "magneto/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::nemochonk {

struct NemoChonkBlockSpec {
    uint32_t block_idx      = 0;
    uint32_t mixer_sublayer = 0;     // position of the block's 'M' / '*'
    int32_t  ffn_sublayer   = -1;    // position of the block's '-' / 'E' (-1 = block has no FFN)
    bool     is_dsa         = false; // mixer is '*' (else GDP 'M')
    bool     is_moe         = false; // FFN is 'E'
    bool     is_dense       = false; // FFN is '-'

    constexpr bool is_gdp() const noexcept { return !is_dsa; }
    constexpr bool has_ffn() const noexcept { return ffn_sublayer >= 0; }
    // safetensors `layers.{i}` index that holds this block's FFN weights: dense -> its own `ffn_sublayer`,
    // MoE -> `mixer_sublayer`, no FFN -> -1.
    constexpr int32_t ffn_weight_sublayer() const noexcept {
        if (is_dense) return ffn_sublayer;
        if (is_moe) return int32_t(mixer_sublayer);
        return -1;
    }
    constexpr bool operator==(const NemoChonkBlockSpec&) const noexcept = default;
};

enum class NemoChonkPatternError : uint8_t {
    Ok         = 0,
    Empty      = 1, // no sublayers
    BadChar    = 2, // character outside {M, *, -, E}
    LeadingFfn = 3, // '-' / 'E' with no preceding mixer
    DoubleFfn  = 4, // two FFN sublayers attached to the same mixer
};

constexpr std::string_view nc_pattern_error_name(NemoChonkPatternError e) noexcept {
    switch (e) {
        case NemoChonkPatternError::Ok:         return "ok";
        case NemoChonkPatternError::Empty:      return "empty pattern";
        case NemoChonkPatternError::BadChar:    return "character outside {M,*,-,E}";
        case NemoChonkPatternError::LeadingFfn: return "FFN sublayer ('-'/'E') before any mixer";
        case NemoChonkPatternError::DoubleFfn:  return "two FFN sublayers attached to one mixer";
    }
    return "unknown";
}

constexpr bool nc_is_mixer_char(char c) noexcept { return c == 'M' || c == '*'; }
constexpr bool nc_is_ffn_char(char c) noexcept { return c == '-' || c == 'E'; }

// Validates the pattern grammar. Returns the first error and (optionally) its sublayer position.
constexpr NemoChonkPatternError nc_check_pattern(std::string_view p, uint32_t* err_pos = nullptr) noexcept {
    if (p.empty()) return NemoChonkPatternError::Empty;
    bool have_mixer = false, block_has_ffn = false;
    for (uint32_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        NemoChonkPatternError e = NemoChonkPatternError::Ok;
        if (nc_is_mixer_char(c)) {
            have_mixer = true;
            block_has_ffn = false;
        } else if (nc_is_ffn_char(c)) {
            if (!have_mixer) e = NemoChonkPatternError::LeadingFfn;
            else if (block_has_ffn) e = NemoChonkPatternError::DoubleFfn;
            block_has_ffn = true;
        } else {
            e = NemoChonkPatternError::BadChar;
        }
        if (e != NemoChonkPatternError::Ok) {
            if (err_pos != nullptr) *err_pos = i;
            return e;
        }
    }
    return NemoChonkPatternError::Ok;
}

// Number of blocks (= mixers). Grammar is not checked.
constexpr uint32_t nc_count_blocks(std::string_view p) noexcept {
    uint32_t n = 0;
    for (char c : p) n += nc_is_mixer_char(c) ? 1u : 0u;
    return n;
}

// Counts sublayers equal to `c`.
constexpr uint32_t nc_count_char(std::string_view p, char c) noexcept {
    uint32_t n = 0;
    for (char x : p) n += (x == c) ? 1u : 0u;
    return n;
}

// Block owning sublayer `s` (mixer or attached FFN). -1 for an invalid pattern or `s` out of range.
constexpr int32_t nc_block_of_sublayer(std::string_view p, uint32_t s) noexcept {
    if (nc_check_pattern(p) != NemoChonkPatternError::Ok || s >= p.size()) return -1;
    int32_t b = -1;
    for (uint32_t i = 0; i <= s; ++i) b += nc_is_mixer_char(p[i]) ? 1 : 0;
    return b;
}

// Spec of block `block` (0-based). Invalid pattern / out-of-range block -> `mixer_sublayer == UINT32_MAX`.
constexpr NemoChonkBlockSpec nc_block_spec(std::string_view p, uint32_t block) noexcept {
    NemoChonkBlockSpec s;
    s.block_idx      = block;
    s.mixer_sublayer = UINT32_MAX;
    if (nc_check_pattern(p) != NemoChonkPatternError::Ok) return s;
    uint32_t seen = 0;
    for (uint32_t i = 0; i < p.size(); ++i) {
        if (!nc_is_mixer_char(p[i])) continue;
        if (seen++ != block) continue;
        s.mixer_sublayer = i;
        s.is_dsa         = p[i] == '*';
        if (i + 1 < p.size() && nc_is_ffn_char(p[i + 1])) {
            s.ffn_sublayer = int32_t(i + 1);
            s.is_moe       = p[i + 1] == 'E';
            s.is_dense     = p[i + 1] == '-';
        }
        return s;
    }
    return s;
}

// Runtime form: `blocks[b]` for every block, `sublayer_to_block[s]` for every sublayer (both optional).
Status parse_blocks_of_sublayers(std::string_view pattern, std::vector<NemoChonkBlockSpec>* blocks,
                                 std::vector<uint32_t>* sublayer_to_block = nullptr);

// ---------------------------------------------------------------------------------------------------------
struct NemoChonkGdpConfig {
    uint32_t n_qk_heads       = 0;
    uint32_t n_v_heads        = 0;
    uint32_t qk_head_dim      = 0;
    uint32_t v_head_dim       = 0;
    uint32_t conv_kernel_size = 0;
    uint32_t num_householder  = 0; // H_r (rank of the Householder product)

    uint32_t qk_dim() const noexcept { return n_qk_heads * qk_head_dim; }
    uint32_t v_dim() const noexcept { return n_v_heads * v_head_dim; }
};

// Real params.json: attention dims are TOP-LEVEL (`n_heads`, `n_kv_heads`, `head_dim`); the `dsa` section holds
// the INDEXER (`dsa.{n_heads, head_dim, topk, norm_eps}` -> `index_*` / `indexer_norm_eps`).
struct NemoChonkDsaConfig {
    uint32_t n_heads          = 0; // top-level n_heads
    uint32_t n_kv_heads       = 0; // top-level n_kv_heads
    uint32_t head_dim         = 0; // top-level head_dim
    uint32_t index_n_heads    = 0; // dsa.n_heads | dsa.index_n_heads
    uint32_t index_head_dim   = 0; // dsa.head_dim | dsa.index_head_dim
    uint32_t index_topk       = 0; // dsa.topk | dsa.index_topk
    double   indexer_norm_eps = 1e-6; // dsa.norm_eps | dsa.indexer_norm_eps
};

struct NemoChonkMoeConfig {
    uint32_t    num_experts                 = 0;
    uint32_t    topk                        = 0; // moe.num_experts_per_tok | moe.topk
    double      routed_scale                = 1.0;
    uint32_t    expert_hidden_dim           = 0; // routed expert intermediate (sharded by tp)
    uint32_t    expert_latent_dim           = 0; // shortcut latent width (`routed_expert_down_proj` output)
    double      activation_tanh_clamp_scale = 0.0; // top-level squared_relu_tanh_clamp_scale (or moe.*)
    bool        shortcut_moe_pos1           = false; // moe.shortcut_moe_pos1 (bool, or number != 0)
    std::string router_bias_space;                   // moe.router_bias_space (verbatim string; "" if absent)
};

struct NemoChonkConfig {
    std::string model_type = "nemochonk";

    uint32_t    dim        = 0;
    uint32_t    vocab_size = 0;
    uint32_t    n_layers   = 0;   // sublayers (pattern length)
    std::string hybrid_layer_pattern;
    double      rms_norm_eps         = 1e-5;
    bool        unemb_logits_in_fp32 = false;
    uint32_t    hidden_dim           = 0;  // dense FFN hidden (required iff the pattern has '-')
    uint64_t    max_seq_len          = 0;  // optional (`max_position_embeddings` / `max_seq_len`)
    uint32_t    head_dim             = 0;  // top-level head_dim (DSA attention head dim; mirrored in dsa.head_dim)
    double      squared_relu_tanh_clamp_scale = 0.0; // clamped_relu2 scale (dense FFN + MoE; mirrored in moe.*)

    // Wide residual (`residual.wide_residual` | `wide_residual` | top-level; retention.{init,max_forget}).
    uint32_t num_residuals                  = 0;
    double   wide_residual_write_init_scale = 0.0; // training-init only
    double   wide_residual_retention_init   = 0.0; // training-init only
    double   wide_residual_max_forget       = 0.0;
    bool     wide_embedding                 = false;

    NemoChonkGdpConfig gdp;
    NemoChonkMoeConfig moe;
    NemoChonkDsaConfig dsa;
    uint32_t           mtp_depth    = 0; // mtp.depth | mtp_depth
    uint32_t           mtp_n_layers = 0; // mtp.n_layers (section-only: top-level n_layers is the trunk)

    // ---- derived (filled by `parse`) ----
    std::vector<NemoChonkBlockSpec> blocks;
    std::vector<uint32_t>           sublayer_to_block;

    uint32_t num_blocks() const noexcept { return uint32_t(blocks.size()); }
    uint32_t num_gdp_blocks() const noexcept { return nc_count_char(hybrid_layer_pattern, 'M'); }
    uint32_t num_dsa_blocks() const noexcept { return nc_count_char(hybrid_layer_pattern, '*'); }
    uint32_t num_moe_blocks() const noexcept { return nc_count_char(hybrid_layer_pattern, 'E'); }
    uint32_t num_dense_ffn() const noexcept { return nc_count_char(hybrid_layer_pattern, '-'); }

    // Parses params.json text. Required: dim, vocab_size, n_layers, hybrid_layer_pattern (length == n_layers),
    // num_residuals (+ max_forget when > 1), and every gdp / dsa / moe / hidden_dim field the pattern uses
    // (DSA: top-level n_heads / n_kv_heads / head_dim + dsa.{n_heads, head_dim, topk}; any FFN:
    // squared_relu_tanh_clamp_scale). Aliases: norm_eps|rms_norm_eps, num_experts_per_tok|topk,
    // max_position_embeddings|max_seq_len, flat wide_residual_* keys, legacy dsa.index_* keys.
    static Status parse(std::string_view json, NemoChonkConfig* out);
    // `path` = params.json file, or a directory containing it.
    static Status load_file(const std::string& path, NemoChonkConfig* out);

    // TP divisibility: vocab, GDP heads, DSA heads, dense hidden, routed-expert hidden (MXFP4 32-blocks per rank).
    Status validate_tp(uint32_t tp) const;
};

} // namespace magneto::nemochonk
