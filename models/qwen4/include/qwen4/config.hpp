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

    // True when parsed from a FITQ 2.0 checkpoint (`load_fitq2`): weights are sharded safetensors +
    // `fitq_manifest.json` (`version = 2`, `tile_order = "input_major"`), never FP8 (`fp8_block = 0`).
    // `fitq2_a8_block_size` is read from `meta.a8_block_size` (default 128; 0 => whole-token A8).
    bool     is_fitq2            = false;
    uint32_t fitq2_a8_block_size = 128u;

    // True for EXL3 (`quantization_config.quant_method == "exl3"`): trellis-coded weights, never FP8
    // (`fp8_block` is forced to 0). `exl3_codebook` is "mul1"; `exl3_bits` is the nominal average bpw (0 = unset).
    bool        is_exl3 = false;
    std::string exl3_codebook;
    double      exl3_bits = 0.0;

    // EXL3-INT8 (`quant_method == "exl3_int8"`, or a `mul24` codebook): `mul24` trellis codebook (scalar `.mul1`
    // tensor == 0x00DCD12D) plus group-32 int8 tensors (`*.int8_w32` + `*.int8_w32_scales`) for `embed_tokens` and
    // the upper-layer mHC mixes. NOMINAL trellis K (bits per weight) per module class; 0 = not stated. The loader
    // never trusts these: the real K of every linear comes from its `.trellis` shape, the real codebook from the
    // `.mul1` scalar (so `exl3_codebook == "mul1"` with 0x00DCD12D tensors still decodes as `mul24`).
    //   exl3_k_trunk    : GDN, MoE (routed + shared), MTP fc, QSA `q_proj` / indexer   (EXL3-INT8 default 4)
    //   exl3_k_attn_kvo : QSA `k_proj` / `v_proj` / `o_proj`                           (EXL3-INT8 default 6)
    //   exl3_k_head     : `lm_head`                                                    (EXL3-INT8 default 6)
    bool     exl3_int8       = false;
    uint32_t exl3_k_trunk    = 0;
    uint32_t exl3_k_attn_kvo = 0;
    uint32_t exl3_k_head     = 0;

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
    // `load_file` also merges a sibling `quantization_config.json` (same directory as `path`) when one exists.
    static Status load_file(const std::string& path, Qwen4Config* out);

    // Merges an exllamav3-style `quantization_config.json` text into this config: the root object is the
    // quantization config itself (`quant_method`, `codebook`, `bits`, `head_bits`, `tensor_storage`), or holds it
    // under `"quantization_config"`. Only `quant_method` "exl3" / "exl3_int8" is acted on (anything else is a
    // no-op); `exl3_int8` is sticky, and per-module `tensor_storage.<prefix>.bits_per_weight` refines `exl3_k_*`.
    Status apply_quantization_config(std::string_view json);

    // Nominal trellis K of the EXL3 linear `<prefix>` (module name; a trailing `.weight` / `.trellis` is ignored):
    // `lm_head` -> `exl3_k_head`, `*.self_attn.{k,v,o}_proj` -> `exl3_k_attn_kvo`, anything else -> `exl3_k_trunk`.
    uint32_t exl3_nominal_k_bits(std::string_view prefix) const noexcept;

    // FITQ v1.0: `header_json` is the canonical JSON header text of a `.fitq`; the HF config is
    // `meta.model.config` (top-level object with `text_config`). Sets `is_fitq`, forces `fp8_block = 0`.
    static Status parse_fitq_header(std::string_view header_json, Qwen4Config* out);
    // `path` = `.fitq` file or a directory holding exactly one `*.fitq`. Reads `meta.model.config` from the
    // header (16 B prefix + H bytes via pread, no payload hashing); falls back to sibling `config.json`.
    static Status load_fitq(const std::string& path, Qwen4Config* out);

    // FITQ 2.0: `path` = directory containing `fitq_manifest.json` or direct path to `fitq_manifest.json`.
    // Reads `meta.model.config` from `fitq_manifest.json` or falls back to sibling `config.json`; sets
    // `is_fitq2 = true`, `is_fitq = false`, `fp8_block = 0`, and reads `meta.a8_block_size` (default 128).
    static Status load_fitq2(const std::string& path, Qwen4Config* out);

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

// Resolved FITQ 2.0 checkpoint location (`fitq_manifest.json` + sharded `*.safetensors` directory).
struct Qwen4Fitq2Paths {
    std::string manifest_file; // `<dir>/fitq_manifest.json`
    std::string dir;           // checkpoint directory (holds config.json, tokenizer, shards)
};

// Directory containing `fitq_manifest.json`, or direct path to `fitq_manifest.json`.
Status resolve_qwen4_fitq2_paths(const std::string& path, Qwen4Fitq2Paths* out);

} // namespace magneto::qwen4
