#pragma once

// models/qwen4/include/qwen4/config.hpp — HF `config.json` (`qwen4_moe` / `qwen4_moe_text`) -> Qwen4Config.
// Every dimension is read dynamically so both `qwen4-tiny` and `Qwen4-35B-A3B-FP8` parse.

#include "magneto/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::qwen4 {

enum class Qwen4LayerType : uint8_t {
    LinearAttention = 0, // Gated DeltaNet
    FullAttention   = 1, // GQA (+ QSA indexer when `indexer_n_heads > 0`); also "indexed_attention"
};

struct Qwen4Config {
    std::string model_type; // "qwen4_moe" (top) or "qwen4_moe_text"

    uint32_t hidden_size       = 0;
    uint32_t vocab_size        = 0;
    uint32_t num_hidden_layers = 0;
    std::vector<Qwen4LayerType> layer_types;
    uint64_t max_position_embeddings = 0;
    double   rms_norm_eps            = 1e-6;

    uint32_t hc_count   = 4;
    uint32_t hc_lowrank = 256;

    // PLE (per-layer n-gram embedding). `ple_layer_ids` is 1-indexed in config.json; stored 0-indexed here.
    std::vector<uint32_t> ple_layer_ids;
    uint32_t ngram_size           = 3;
    uint32_t heads_per_ngram      = 8;
    uint32_t ple_embed_dim        = 2048; // total concat width (num heads * row dim)
    uint32_t ple_conv_kernel_size = 4;
    uint32_t split_ngram_parts    = 0;

    // Gated DeltaNet
    uint32_t linear_conv_kernel_dim = 4;
    uint32_t linear_num_key_heads   = 0;
    uint32_t linear_key_head_dim    = 0;
    uint32_t linear_num_value_heads = 0;
    uint32_t linear_value_head_dim  = 0;

    // Full attention
    uint32_t num_attention_heads   = 0;
    uint32_t num_key_value_heads   = 0;
    uint32_t head_dim              = 0;
    double   partial_rotary_factor = 0.25;
    double   rope_theta            = 1e7;

    // QSA indexer (replicated). indexer_n_heads == 0 -> no indexer tensors expected.
    uint32_t indexer_n_heads        = 0;
    uint32_t indexer_kv_heads       = 0;
    uint32_t indexer_head_dim       = 0;
    uint32_t indexer_compress_ratio = 0;
    uint32_t indexer_budget         = 0;

    // MoE
    uint32_t num_experts                     = 0;
    uint32_t num_experts_per_tok             = 0;
    bool     norm_topk_prob                  = true; // renormalize top-k router weights (HF default)
    uint32_t moe_intermediate_size           = 0;
    uint32_t shared_expert_intermediate_size = 0;

    uint32_t mtp_num_hidden_layers = 0;
    std::vector<int32_t> eos_token_ids; // config.json `eos_token_id` (int or array); [0] drives PLE reset

    // Quantization: 0 = none, else the (square) FP8 block edge (128).
    uint32_t fp8_block = 0;

    // True when parsed from a FITQ v1.0 checkpoint (`load_fitq` / `parse_fitq_header`): weights are
    // `.fitq` records (exact / plain8 / packed / int8row), never FP8 (`fp8_block` is forced to 0).
    bool is_fitq = false;

    // ---- derived ----
    uint32_t ple_num_heads() const noexcept { return (ngram_size > 1 ? ngram_size - 1 : 0) * heads_per_ngram; }
    uint32_t ple_row_dim() const noexcept { return ple_num_heads() ? ple_embed_dim / ple_num_heads() : 0; }
    uint32_t linear_key_dim() const noexcept { return linear_num_key_heads * linear_key_head_dim; }
    uint32_t linear_value_dim() const noexcept { return linear_num_value_heads * linear_value_head_dim; }
    int32_t  ple_eos() const noexcept { return eos_token_ids.empty() ? 248044 : eos_token_ids.front(); }
    bool     is_ple_layer(uint32_t l) const noexcept {
        for (uint32_t x : ple_layer_ids) {
            if (x == l) return true;
        }
        return false;
    }

    // Parses config.json text. Accepts a top-level object with `text_config`, or a bare text config.
    static Status parse(std::string_view json, Qwen4Config* out);
    static Status load_file(const std::string& path, Qwen4Config* out);

    // FITQ v1.0: `header_json` is the canonical JSON header text of a `.fitq`; the HF config is
    // `meta.model.config` (top-level object with `text_config`). Sets `is_fitq`, forces `fp8_block = 0`.
    static Status parse_fitq_header(std::string_view header_json, Qwen4Config* out);
    // `path` = `.fitq` file or a directory holding exactly one `*.fitq`. Reads `meta.model.config` from the
    // header (16 B prefix + H bytes via pread, no payload hashing); falls back to sibling `config.json`.
    static Status load_fitq(const std::string& path, Qwen4Config* out);

    // TP divisibility (phase-2 plan §1 + FP8 128-block rule + vocab-parallel lm_head).
    Status validate_tp(uint32_t tp) const;
};

// Resolved FITQ checkpoint location. `dir` is the tokenizer directory (sibling `tiktoken.model`,
// `tokenizer_config.json`, `config.json`).
struct Qwen4FitqPaths {
    std::string fitq_file; // the single `*.fitq`
    std::string dir;       // its parent directory (or the directory passed in)
};

// `.fitq` file path -> {file, parent dir}; directory with exactly one `*.fitq` -> {that file, directory}.
Status resolve_qwen4_fitq_paths(const std::string& path, Qwen4FitqPaths* out);

} // namespace magneto::qwen4
