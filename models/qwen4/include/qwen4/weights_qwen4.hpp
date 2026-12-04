#pragma once

// models/qwen4/include/qwen4/weights_qwen4.hpp — TP=1/2 streaming safetensors loader for Qwen4.
//
// Two stages:
//   1. `build_qwen4_load_plan` (pure CPU): derives every expected tensor (name, dtype, shape, sharding rule)
//      from `Qwen4Config`, validates it against the `SafetensorsIndex` headers, and requires that EVERY
//      non-`model.visual.*` tensor in the checkpoint is claimed exactly once (nothing missing, nothing extra).
//      `model.visual.*` tensors are counted and skipped; PLE host tables are claimed for `PleHostTables`.
//   2. `load_qwen4_weights`: executes the plan, one thread + one HipStream + one pinned staging slice per
//      rank, `pread -> pinned -> upload_async` (no mmap). Total staging must fit the 512 MiB PinnedPool cap.
//
// Sharding (rank r of tp):
//   GDN `in_proj_qkv` / `conv1d`: rows packed as [Q_r | K_r | V_r]. Contiguous per-rank head blocks are
//     correct ONLY because q/k are `repeat_interleave`d to the V head count (V head v uses K head v / ratio),
//     so rank r's V heads [r*Nv/tp, (r+1)*Nv/tp) map exactly onto its K heads [r*Nk/tp, (r+1)*Nk/tp).
//   GQA `q_proj` rows are per-head `[q | gate]` blocks, so a head-parallel split is a contiguous row range.
//   Row-parallel (output-dim) split: rows [r*R/tp, (r+1)*R/tp). Column split: `stream_tensor_2d_cols_to_device`.
//   Routed experts: gate/up row-split, down col-split, FP8 `weight_scale_inv` windows split on 128-blocks.
//   `lm_head`: vocab-parallel row split. Everything else (embeddings, mHC, PLE GPU path, routers, indexer): replicated.

#include "magneto/hip_ctx.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto::qwen4 {

enum class Qwen4Shard : uint8_t {
    Replicate = 0, // full tensor on every rank
    RowSplit  = 1, // dim0 / tp contiguous rows
    ColSplit  = 2, // 2D: dim1 / tp column window
    QkvPack   = 3, // concatenation of per-segment row windows (see `segments`)
};

struct Qwen4PlanEntry {
    std::string      name;                 // HF tensor name in the checkpoint
    std::string      dest;                 // key in `Qwen4DeviceWeights::tensors` (== name unless packed)
    uint32_t         dest_index = 0;       // slot within a packed destination (routed experts)
    uint32_t         dest_count = 1;       // number of slots in the destination
    Qwen4Shard       mode       = Qwen4Shard::Replicate;
    SafetensorsDType dtype      = SafetensorsDType::Unknown;
    std::vector<uint64_t> shape;           // full checkpoint shape
    // QkvPack: (first_row, rows) of each FULL-model segment; each is divided by tp for the rank window.
    std::vector<std::pair<uint64_t, uint64_t>> segments;

    uint64_t row_bytes() const noexcept;
    std::vector<uint64_t> local_shape(uint32_t tp) const;
    uint64_t local_bytes(uint32_t tp) const;
};

struct Qwen4LoadPlan {
    uint32_t                    tp = 1;
    std::vector<Qwen4PlanEntry> entries;
    std::vector<std::string>    host_ple_tensors; // consumed by `PleHostTables`, never uploaded
    uint64_t                    visual_skipped = 0;
    uint64_t                    checkpoint_tensors = 0; // total tensors in the index
};

// Pure CPU: validates `index` against `cfg` for `tp` ∈ {1,2}. Error message lists missing / unclaimed names.
Status build_qwen4_load_plan(const Qwen4Config& cfg, const SafetensorsIndex& index, uint32_t tp, Qwen4LoadPlan* out);

struct Qwen4Tensor {
    DeviceBuffer          buf;
    SafetensorsDType      dtype = SafetensorsDType::Unknown;
    std::vector<uint64_t> shape; // LOCAL (per-rank) shape; packed destinations have a leading [dest_count]
};

// Per-rank resident weights, keyed by the full HF tensor name (routed experts packed under
// `...mlp.experts.{gate_proj,up_proj,down_proj}.weight` / `.weight_scale_inv` with shape [E, ...]).
struct Qwen4DeviceWeights {
    uint32_t rank = 0;
    uint32_t tp   = 1;
    std::unordered_map<std::string, Qwen4Tensor> tensors;

    const Qwen4Tensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const Qwen4Tensor* embed_tokens() const { return find("model.language_model.embed_tokens.weight"); }
    const Qwen4Tensor* lm_head() const { return find("lm_head.weight"); }
    // `layer_key(5, "linear_attn.out_proj.weight")` -> "model.language_model.layers.5.linear_attn.out_proj.weight"
    static std::string layer_key(uint32_t layer, const std::string& suffix) {
        return "model.language_model.layers." + std::to_string(layer) + "." + suffix;
    }
};

struct Qwen4RankTarget {
    HipDevice* device  = nullptr; // `set_current()` + `alloc_device` target
    HipStream* stream  = nullptr; // this rank's own stream
    PinnedView staging;           // from the device's PinnedPool; `stream_*` double-buffers inside it
};

struct Qwen4LoadStats {
    uint64_t checkpoint_tensors = 0;
    uint64_t visual_skipped     = 0;
    uint64_t host_ple_tensors   = 0;
    std::vector<uint64_t> rank_tensors_loaded; // per rank: entries streamed
    std::vector<uint64_t> rank_vram_bytes;     // per rank: bytes allocated on device
};

// Streams all ranks in parallel (one thread each). `ranks.size()` must equal `plan.tp`; the summed staging
// sizes must not exceed `kDefaultPinnedCapBytes`.
Status load_qwen4_weights(const Qwen4Config& cfg, const SafetensorsIndex& index, const Qwen4LoadPlan& plan,
                          std::span<Qwen4RankTarget> ranks, std::vector<Qwen4DeviceWeights>* out,
                          Qwen4LoadStats* stats = nullptr);

} // namespace magneto::qwen4
