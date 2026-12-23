#pragma once

// models/muse_glimmer/include/muse_glimmer/weights_muse_glimmer.hpp — Muse-Glimmer NVFP4 checkpoint load plan.
//
// Pure CPU loader scaffold: validates a HF safetensors checkpoint against the contract's exact tensor schema and
// describes what a device loader has to stream. It allocates no VRAM and uploads nothing; the pread -> pinned -> VRAM
// stage (`SafetensorsIndex::stream_tensor_*`) is still to be written.

#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "muse_glimmer/config.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace magneto::muse_glimmer {

enum class MuseGlimmerSlot : uint8_t {
    EmbedTokens, LmHead, FinalNorm,                                        // global (layer == -1)
    InputNorm, PostAttentionNorm, PreFeedforwardNorm, PostFeedforwardNorm, // BF16 [H]
    AttnQ, AttnGate, AttnK, AttnV, AttnO, MlpGate, MlpUp, MlpDown,         // NVFP4
};

enum class MuseGlimmerShard : uint8_t { Replicate, RowSplit, ColSplit };

struct MuseGlimmerPlanEntry {
    std::string      name; // HF module name without the ".weight" suffix
    MuseGlimmerSlot  slot  = MuseGlimmerSlot::EmbedTokens;
    int32_t          layer = -1;
    MuseGlimmerShard shard = MuseGlimmerShard::Replicate;
    bool             nvfp4 = false;
    uint64_t         rows  = 0; // logical N (norms: 1)
    uint64_t         cols  = 0; // logical K (norms: H)

    SafetensorsTensorInfo weight;              // U8 [N, K/2] or BF16 [H]
    SafetensorsTensorInfo block_scale;         // F8_E4M3 [N, K/16] (NVFP4 only)
    float                 tensor_scale = 0.0f; // `weight_scale_2` (NVFP4 only)
    std::optional<float>  input_scale;         // MLP linears only, optional (W4A4)
};

struct MuseGlimmerLoadPlan {
    uint32_t                          tp = 1;
    std::vector<MuseGlimmerPlanEntry> entries; // embed, layers 0..L-1, final norm, lm_head
    uint64_t                          vision_skipped = 0;
    uint64_t                          text_bytes     = 0; // payload of `entries` (weights + block scales)

    const MuseGlimmerPlanEntry* find(MuseGlimmerSlot slot, int32_t layer = -1) const noexcept;
};

// Logical [row, col] window of `entry` owned by `rank`. Column bounds are multiples of 16, so the packed byte windows
// are col / 2 (weight) and col / 16 (block_scale). Out-of-range ranks yield an empty window.
struct MuseGlimmerWindow {
    uint64_t row_begin = 0, row_count = 0, col_begin = 0, col_count = 0;
    bool     operator==(const MuseGlimmerWindow&) const noexcept = default;
};
MuseGlimmerWindow shard_window(const MuseGlimmerPlanEntry& entry, uint32_t tp, uint32_t rank) noexcept;

// Every schema tensor must exist with the exact dtype and shape, and every non-vision tensor must belong to the schema.
// Scalars (`weight_scale_2`, `input_scale`; shape [] or [1]) are read from disk and must be finite and > 0.
// `*out` is only written on success.
Status build_muse_glimmer_load_plan(const MuseGlimmerConfig& cfg, const SafetensorsIndex& index, uint32_t tp,
                                    MuseGlimmerLoadPlan* out);

struct Nvfp4Stats {
    uint64_t count   = 0;
    double   mean    = 0.0;
    double   stddev  = 0.0;
    float    abs_max = 0.0f;
};

// Decodes up to `max_rows` evenly spaced rows of one NVFP4 entry.
Status sample_nvfp4_stats(const SafetensorsIndex& index, const MuseGlimmerPlanEntry& entry, uint32_t max_rows,
                          Nvfp4Stats* out);

// Contract section 2 magnitude check: a wrong scale convention decodes to a stddev of 100+ or ~1e-5 instead of
// ~0.01..0.05. The accepted band is deliberately wide; it detects convention errors, not calibration quality.
inline constexpr double kMinDecodedStddev = 1e-4;
inline constexpr double kMaxDecodedStddev = 10.0;
Status verify_nvfp4_dequant(const SafetensorsIndex& index, const MuseGlimmerLoadPlan& plan, uint32_t max_rows = 32);

struct MuseGlimmerCheckpoint {
    MuseGlimmerConfig   config;
    SafetensorsIndex    index;
    MuseGlimmerLoadPlan plan;
};

struct MuseGlimmerOpenOptions {
    uint32_t tp               = 1;
    bool     require_contract = true; // reject any geometry other than Muse-Glimmer-1.5-30B (tests use tiny ones)
};

// config.json -> safetensors index -> load plan. `*out` is only written on success.
Status open_muse_glimmer_checkpoint(const std::string& dir, const MuseGlimmerOpenOptions& opts,
                                    MuseGlimmerCheckpoint* out);

} // namespace magneto::muse_glimmer
