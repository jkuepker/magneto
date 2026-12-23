#pragma once

// models/muse_glimmer/include/muse_glimmer/config.hpp — HF `config.json` -> validated MuseGlimmerConfig.

#include "magneto/types.hpp"

#include "muse_glimmer/constants.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::muse_glimmer {

struct MuseGlimmerConfig {
    // Geometry: required in config.json (never defaulted).
    uint32_t vocab_size        = 0;
    uint32_t hidden_size       = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers        = 0;
    uint32_t num_heads         = 0;
    uint32_t num_kv_heads      = 0;
    uint32_t head_dim          = 0;

    // Scalars: contract value when absent (HF may omit class defaults); such keys are listed in `defaulted`.
    uint32_t sliding_window          = kSlidingWindow;
    uint32_t max_position_embeddings = kMaxPositionEmbeddings;
    float    rope_theta              = kRopeTheta;
    float    rms_norm_eps            = kRmsNormEps;
    float    post_norm_eps           = kPostNormEps;
    float    qk_scale_factor         = kQkScaleFactor;
    float    output_multiplier       = kOutputMultiplier;
    float    final_softcap           = kFinalSoftcap;

    std::vector<uint8_t>     full_attention; // [num_layers]; 1 = causal full + NoPE, 0 = sliding window + RoPE
    std::vector<std::string> defaulted;

    bool     is_full(uint32_t layer) const noexcept { return full_attention[layer] != 0; }
    uint64_t q_dim() const noexcept { return uint64_t(num_heads) * head_dim; }
    uint64_t kv_dim() const noexcept { return uint64_t(num_kv_heads) * head_dim; }

    // Fields are read from `text_config` first, then from the top level. JSON null counts as absent.
    // `*out` is only written on success.
    static Status parse(std::string_view json, MuseGlimmerConfig* out);
    // `path`: config.json, or the checkpoint directory holding it.
    static Status load_file(const std::string& path, MuseGlimmerConfig* out);

    // Internal consistency (non-zero dims, GQA ratio, NVFP4 K divisibility, finite positive scalars).
    Status validate() const;
    // Exact match with the published Muse-Glimmer-1.5-30B contract (section 1).
    Status validate_contract() const;
    // tp must be 1 or 2, and every sharded extent must split evenly (K splits stay on NVFP4 block boundaries).
    Status validate_tp(uint32_t tp) const;
};

} // namespace magneto::muse_glimmer
