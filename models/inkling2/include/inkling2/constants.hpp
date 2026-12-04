#pragma once

// models/inkling2/include/inkling2/constants.hpp — Exact Inkling-2-Mini (`inkling2_loop`) architectural
// constants, QAT DFlash2 / legacy DSpark drafter shapes, special token ids and the 48-visit schedule
// helpers. Migrated verbatim (values + helper bodies) from inkling-2-mini-magneto v0.5.0
// `include/magneto/types.hpp` into `namespace magneto::inkling2`.
//
// Pure C++20 header: zero HIP runtime headers; compiles cleanly in host .cpp and device .hip TUs.
// Owned by the inkling2 model module. `core/` MUST NEVER include this header (it reads dimensions from
// `IModelGraph::dims()` / `StateLayout`). Model TUs use it via:
//
//     #include "inkling2/constants.hpp"
//     using namespace magneto::inkling2;

#include <array>
#include <cstddef>
#include <cstdint>

namespace magneto::inkling2 {

// ============================================================================
// Exact Inkling-2-Mini (`inkling2_loop`) Architectural Constants
// ============================================================================
inline constexpr uint32_t kHiddenSize          = 2304;
inline constexpr uint32_t kNumLayers           = 24;
inline constexpr uint32_t kCoreStart           = 6;
inline constexpr uint32_t kCoreEnd             = 18;   // exclusive: layers 6..17
inline constexpr uint32_t kNumCoreLayers       = 12;
inline constexpr uint32_t kNumPasses           = 3;
inline constexpr uint32_t kNumVisits           = 48;   // 6 prelude + 12*3 core + 6 coda
inline constexpr uint32_t kNumFullLayers       = 4;    // {5, 11, 17, 23}
inline constexpr uint32_t kNumFullVisits       = 8;    // {5, 11, 17, 23, 29, 35, 41, 47}
inline constexpr uint32_t kNumLocalVisits      = 40;
inline constexpr uint32_t kNumLoopedVisits     = 24;   // visits 18..41 (passes 1 & 2)

inline constexpr uint32_t kNumQHeads           = 24;
inline constexpr uint32_t kNumKVHeads          = 8;
inline constexpr uint32_t kGqaRatio            = 3;
inline constexpr uint32_t kHeadDim             = 128;
inline constexpr uint32_t kQDim                = kNumQHeads * kHeadDim;   // 3072
inline constexpr uint32_t kKVDim               = kNumKVHeads * kHeadDim;  // 1024

inline constexpr uint32_t kDRel                = 16;
inline constexpr uint32_t kRDim                = kNumQHeads * kDRel;      // 384
inline constexpr uint32_t kRelExtent           = 1024;
inline constexpr uint32_t kSlidingWindow       = 1024;
inline constexpr uint32_t kSConvKernel         = 4;
inline constexpr uint32_t kSConvHistory        = kSConvKernel - 1;        // 3
inline constexpr uint32_t kDynTapDim           = kNumKVHeads * kSConvKernel; // 32

// Canonical stacked `in_proj` row counts (vLLM / dynamo slice order):
//   Local  [8600] = q(3072) | r(384) | gate(3072) | sink(24) | k(1024) | v(1024)
//   Global [8664] = local + k_taps(32) | v_taps(32)
inline constexpr uint32_t kInProjLocalRows     = 8600;
inline constexpr uint32_t kInProjGlobalRows    = 8664;
inline constexpr uint32_t kInProjMainRows      = 8192; // q(3072) | gate(3072) | k(1024) | v(1024) (Tier 2a/2b split)

inline constexpr uint32_t kGateRank            = 64;
inline constexpr uint32_t kAttnResBlockLayers  = 6;
inline constexpr uint32_t kMaxAttnResSources   = 5;    // up to 4 blocks + running partial

inline constexpr uint32_t kNumExperts          = 128;
inline constexpr uint32_t kTopKExperts         = 8;
inline constexpr uint32_t kIntermediateSize    = 1152;
inline constexpr uint32_t kW13Rows             = 2 * kIntermediateSize;   // 2304 (de-interleaved: gate[0..1152), up[1152..2304))

inline constexpr uint32_t kVocabSizePadded     = 201024;
inline constexpr uint32_t kVocabSizeReal       = 200058;

// Exact numeric constants (MUST NOT be altered for lossless / G2 fidelity)
inline constexpr float    kRmsNormEps          = 1e-6f;
inline constexpr float    kSrcEps              = 1e-6f;  // AttnRes, controller pair-RMS, L2-clip denominator
inline constexpr float    kQkL2Clip            = 22.627416997969522f; // 16 * sqrt(2)
inline constexpr float    kRelL2Clip           = 8.0f;
inline constexpr uint32_t kLogScalingNFloor    = 8192;
inline constexpr float    kLogScalingAlpha     = 0.1f;
inline constexpr float    kMlpGateSoftcap      = 4.0f;
inline constexpr float    kMlpUpSoftcap        = 25.0f;
inline constexpr float    kRouteScale          = 8.0f;
inline constexpr float    kFinalLogitSoftcap   = 30.0f;
inline constexpr float    kNvfp4OuterDenom     = 2688.0f; // 6 * 448

// Bitmasks over 24 physical layers
inline constexpr uint32_t kFullLayerMask       = (1u << 5) | (1u << 11) | (1u << 17) | (1u << 23);
inline constexpr uint32_t kLocalLayerMask      = ((1u << kNumLayers) - 1u) & ~kFullLayerMask;
inline constexpr uint32_t kNvfp4LayerMask      = (1u << 20) - 1u;         // layers 0..19
inline constexpr uint32_t kMxfp8LayerMask      = 0x00F00000u;             // layers 20..23

// ============================================================================
// QAT DFlash2 Block-Diffusion Drafter Constants (Primary Stage-1 Drafter)
// ============================================================================
inline constexpr uint32_t kDFlashNumLayers      = 5;
inline constexpr uint32_t kDFlashNumQHeads      = 32;
inline constexpr uint32_t kDFlashNumKVHeads     = 8;
inline constexpr uint32_t kDFlashHeadDim        = 128;
inline constexpr uint32_t kDFlashIntermediate   = 6912;
inline constexpr uint32_t kDFlashBlockSize      = 8;    // [anchor, mask_1..mask_7]
inline constexpr uint32_t kDFlashMaxDraft       = 7;
inline constexpr uint32_t kDFlashConvGroupSize  = 16;
inline constexpr uint32_t kDFlashConvKernelSize = 2;
inline constexpr uint32_t kDFlashSlidingWindow  = 2048;
inline constexpr int32_t  kDFlashMaskTokenId    = 200056;
inline constexpr uint32_t kDFlashSelectorRank   = 256;
inline constexpr uint32_t kDFlashSelectorTopK   = 16;
inline constexpr uint32_t kDFlashShortlistSize  = 32768;
inline constexpr float    kDFlashRopeTheta      = 10000.0f;
inline constexpr std::array<uint32_t, 4> kDFlashTapVisits = {5, 23, 41, 48};

// ============================================================================
// Legacy DSpark MTP7 Constants (retained for `.dynamo` v1 header compatibility)
// ============================================================================
inline constexpr uint32_t kDsparkNumLayers     = 3;
inline constexpr uint32_t kDsparkIntermediate  = 9216;
inline constexpr uint32_t kDsparkBlockSize     = 8;
inline constexpr uint32_t kDsparkMaxDraft      = 7;
inline constexpr uint32_t kDsparkMarkovRank    = 256;
inline constexpr uint32_t kDsparkMarkovTopK    = 64;
inline constexpr float    kDsparkRopeTheta     = 1000000.0f;
inline constexpr uint32_t kDsparkLocalWindow   = 1024;
inline constexpr uint32_t kDsparkLocalMask     = (1u << 0) | (1u << 2);
inline constexpr uint32_t kDsparkFRnnRingLen   = 64;
inline constexpr std::array<uint32_t, 4> kDsparkTapVisits = {5, 23, 41, 48};

// ============================================================================
// Inkling-2-Mini Special Token IDs (0..199997 BPE, 199998..200057 specials)
// ============================================================================
inline constexpr int32_t kTokPad                  = 199999; // <|endoftext|>
inline constexpr int32_t kTokMsgUser              = 200000; // <|message_user|>
inline constexpr int32_t kTokMsgModel             = 200001; // <|message_model|>
inline constexpr int32_t kTokMsgSystem            = 200002; // <|message_system|>
inline constexpr int32_t kTokMsgTool              = 200003; // <|message_tool|>
inline constexpr int32_t kTokContentText          = 200004; // <|content_text|>
inline constexpr int32_t kTokContentImage         = 200005; // <|content_image|>
inline constexpr int32_t kTokEos                  = 200006; // <|content_model_end_sampling|> (ONLY stop token)
inline constexpr int32_t kTokContentThinking      = 200008; // <|content_thinking|>
inline constexpr int32_t kTokEndMessage           = 200010; // <|end_message|> (block delimiter, NOT stop!)
inline constexpr int32_t kTokContentToolError     = 200022; // <|content_tool_error|>
inline constexpr int32_t kTokContentXml           = 200024; // <|content_xml|>
inline constexpr int32_t kTokBeginOfText          = 200028; // <|begin_of_text|> (unused)
inline constexpr int32_t kTokInvokeToolJson       = 200049; // <|content_invoke_tool_json|>
inline constexpr int32_t kTokImagePlaceholder     = 200054; // <|unused_200054|>
inline constexpr int32_t kTokDFlashMask           = 200056; // DFlash2 block-diffusion mask token
inline constexpr int32_t kTokInvokeToolText       = 200057; // <|content_invoke_tool_text|>

// ============================================================================
// Visit Schedule Helpers (48 Visits = 6 prelude + 12x3 core + 6 coda)
// ============================================================================
constexpr uint32_t visit_layer(uint32_t v) noexcept {
    if (v < 6) return v;
    if (v < 42) return 6u + ((v - 6u) % 12u);
    return 18u + (v - 42u);
}

constexpr uint32_t visit_pass(uint32_t v) noexcept {
    if (v < 6 || v >= 42) return 0u;
    return (v - 6u) / 12u;
}

constexpr bool is_full_layer(uint32_t layer) noexcept {
    return (layer < kNumLayers) && (((kFullLayerMask >> layer) & 1u) != 0u);
}

constexpr bool is_full_visit(uint32_t v) noexcept {
    return is_full_layer(visit_layer(v));
}

constexpr bool is_core_layer(uint32_t layer) noexcept {
    return layer >= kCoreStart && layer < kCoreEnd;
}

constexpr bool is_looped_visit(uint32_t v) noexcept {
    return v >= 18u && v < 42u; // passes 1 and 2 of layers 6..17
}

// Returns 0..7 for full visits {5, 11, 17, 23, 29, 35, 41, 47}, or UINT32_MAX if SWA.
constexpr uint32_t full_visit_index(uint32_t v) noexcept {
    if (!is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (is_full_visit(i)) ++idx;
    }
    return idx;
}

// Returns 0..39 for SWA visits, or UINT32_MAX if full.
constexpr uint32_t local_visit_index(uint32_t v) noexcept {
    if (is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (!is_full_visit(i)) ++idx;
    }
    return idx;
}

// Compile-time schedule sanity (mirrors v0.5.0 invariants).
static_assert(kNumCoreLayers == kCoreEnd - kCoreStart);
static_assert(kNumVisits == kCoreStart + kNumCoreLayers * kNumPasses + (kNumLayers - kCoreEnd));
static_assert(kNumFullVisits + kNumLocalVisits == kNumVisits);
static_assert(full_visit_index(47) == kNumFullVisits - 1u);
static_assert(local_visit_index(46) == kNumLocalVisits - 1u);

} // namespace magneto::inkling2
