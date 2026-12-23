#pragma once

// models/muse_glimmer/include/muse_glimmer/constants.hpp — Muse-Glimmer-1.5-30B-NVFP4 text-only geometry.
// Source: docs/plans/2026-12-18-muse-glimmer-15-contract.md, sections 1 and 2.

#include <cstdint>
#include <string_view>

namespace magneto::muse_glimmer {

inline constexpr uint32_t kNumLayers             = 52;
inline constexpr uint32_t kHiddenSize            = 6656;
inline constexpr uint32_t kIntermediateSize      = 19968;
inline constexpr uint32_t kNumHeads              = 32;
inline constexpr uint32_t kNumKvHeads            = 2;
inline constexpr uint32_t kHeadDim               = 128;
inline constexpr uint32_t kVocabSize             = 202048;
inline constexpr uint32_t kSlidingWindow         = 2048;
inline constexpr uint32_t kMaxPositionEmbeddings = 1048576;
inline constexpr uint32_t kLayerPeriod           = 4; // [SWA, SWA, SWA, Full]

inline constexpr float kRopeTheta        = 500000.0f;            // SWA layers only; full layers are NoPE
inline constexpr float kRmsNormEps       = 1e-5f;                // embed / input / pre-FFN / QK / final norm
inline constexpr float kPostNormEps      = 1e-8f;                // post-attention / post-FFN norm (NOT 1e-5)
inline constexpr float kQkScaleFactor    = 3.87f;                // on Q, after the weightless QK RMSNorm
inline constexpr float kOutputMultiplier = 0.19611613513818404f; // 1 / sqrt(6656 / 256), before the softcap
inline constexpr float kFinalSoftcap     = 20.0f;

constexpr bool is_full_attention_layer(uint32_t layer) noexcept { return layer % kLayerPeriod == kLayerPeriod - 1; }

inline constexpr std::string_view kLanguagePrefix = "model.language_model.";
inline constexpr std::string_view kVisionPrefixes[] = {"model.vision_tower.", "model.vision_adapter.",
                                                       "model.vision_projection."};

} // namespace magneto::muse_glimmer
