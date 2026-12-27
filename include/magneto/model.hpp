#pragma once

// include/magneto/model.hpp — Frozen pure-C++20 `IModelGraph`, checkpoint auto-detection & `ModelRegistry`
// (spec §2.3.1). Zero HIP types: GPU memory crosses this boundary only as `DeviceView`.
//
// Model selection is data-driven: `probe_model()` inspects the checkpoint and the registry maps the
// detected `ModelArch` to a factory. `core/` never hard-codes an arch and never includes model-module
// headers. Registration is EXPLICIT: the apps call `magneto::inkling2::register_model(reg)` /
// `magneto::qwen4::register_model(reg)` (declared by each model module). Static-initializer
// self-registration is forbidden (the linker drops unreferenced objects from static libraries).

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/spec.hpp"
#include "magneto/state_pool.hpp"
#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace magneto {

enum class ModelArch : uint8_t { Inkling2 = 0, Qwen4 = 1, NemoChonk = 2, MuseGlimmer = 3 };
inline constexpr uint32_t kNumModelArchs = 4;

enum class CheckpointKind : uint8_t { Dynamo = 0, Fitq = 1, HfSafetensors = 2, Fitq2 = 3 };

// Stable lower-case names (Prometheus `magneto_model_arch{arch=...}`, `/server_info`, CLI `--arch`).
constexpr std::string_view model_arch_name(ModelArch arch) noexcept {
    switch (arch) {
        case ModelArch::Inkling2:    return "inkling2";
        case ModelArch::Qwen4:       return "qwen4";
        case ModelArch::NemoChonk:   return "nemochonk";
        case ModelArch::MuseGlimmer: return "muse_glimmer";
    }
    return "unknown";
}

constexpr bool parse_model_arch(std::string_view name, ModelArch* out) noexcept {
    if (name == "inkling2")  { *out = ModelArch::Inkling2;  return true; }
    if (name == "qwen4")     { *out = ModelArch::Qwen4;     return true; }
    if (name == "nemochonk") { *out = ModelArch::NemoChonk; return true; }
    if (name == "muse_glimmer") { *out = ModelArch::MuseGlimmer; return true; }
    return false;
}

constexpr std::string_view checkpoint_kind_name(CheckpointKind kind) noexcept {
    switch (kind) {
        case CheckpointKind::Dynamo:        return "dynamo";
        case CheckpointKind::Fitq:          return "fitq";
        case CheckpointKind::HfSafetensors: return "safetensors";
        case CheckpointKind::Fitq2:         return "fitq2";
    }
    return "unknown";
}

struct ModelProbe {
    ModelArch      arch = ModelArch::Inkling2;
    CheckpointKind kind = CheckpointKind::Dynamo;
    std::string    model_type;   // "inkling2_loop" | "qwen4_moe" | "qwen4_moe_text" | "muse_glimmer" | ...
    std::string    root;         // file (.dynamo/.fitq) or directory (config.json + *.safetensors)
};

// Detection order (implemented in `core/runtime/`):
//   1. Regular file with magic "DYNAMO01"                     -> {Inkling2, Dynamo}
//   2. Regular file with prefix "FITQ" (or dir w/ one *.fitq)  -> header JSON model_type
//   3. Directory with config.json                              -> model_type ("qwen4_moe" | "qwen4_moe_text"
//                                                                 -> Qwen4, "inkling2_loop" -> Inkling2,
//                                                                 "muse_glimmer" | "muse_glimmer_text" -> MuseGlimmer);
//                                                                 for multimodal configs read text_config.model_type
//   Anything else -> ErrorCode::Unsupported (never guess).
Status probe_model(const std::string& path, ModelProbe* out);

struct ModelDims {
    uint32_t hidden_size             = 0;
    uint32_t vocab_size              = 0;   // Real vocab (logit columns that may be sampled)
    uint32_t vocab_size_padded       = 0;   // Logits row stride (>= vocab_size)
    uint32_t num_layers              = 0;
    uint32_t max_position_embeddings = 0;
    uint32_t num_paged_kv_layers     = 0;   // Layers backed by IStatePool pages
    uint32_t kv_heads                = 0;
    uint32_t head_dim                = 0;
};

enum class ForwardMode : uint8_t { Prefill, Decode, VerifyChain, VerifyTree, BatchedDecode, DraftNative };

struct ForwardBatch {
    ForwardMode       mode       = ForwardMode::Decode;
    uint32_t          num_rows   = 1;        // T (prefill) or R/B (decode/verify)
    const SlotHandle* slots      = nullptr;  // One per sequence in the batch
    uint32_t          num_slots  = 0;
    DeviceView        step_params;           // Fixed-address StepParams (HipGraph-invariant)
    bool              exact_rows = true;     // SIMT rows_exact path (R=1..8)
    bool              want_logits = true;    // False for non-final prefill chunks
    bool              want_drafter_taps = false; // Export DFlash2 taps / MTP hc_hidden_states

    std::span<const SlotHandle> slot_span() const noexcept { return {slots, num_slots}; }
};

struct ForwardOutputs {
    DeviceView logits;               // [rows, vocab_size_padded] F32 (or vocab-parallel shard under EP=2)
    DeviceView argmax;               // Optional [rows] I32 greedy fast path
    DeviceView drafter_taps;         // DFlash2 taps (inkling2) / hc_hidden_states [rows, 8192] (qwen4 MTP)
    uint32_t   rows              = 0;
    uint32_t   vocab_shard_begin = 0; // EP=2 vocab-parallel: this device's [begin, end) logit columns
    uint32_t   vocab_shard_end   = 0;
};

class IModelGraph {
public:
    virtual ~IModelGraph() = default;

    virtual ModelArch        arch() const noexcept = 0;
    virtual const ModelDims& dims() const noexcept = 0;

    // Feeds `IStatePool::create()` sizing (paged KV geometry + per-slot regions).
    virtual StateLayout state_layout(const EngineConfig& cfg) const = 0;

    // Streams weights into VRAM on `devices` (1x: one device; EP=2: two). Startup-only.
    virtual Status load(const ModelProbe& probe, const EngineConfig& cfg,
                        std::span<HipDevice* const> devices) = 0;

    virtual Status forward(const ForwardBatch& batch, IStatePool& pool, ForwardOutputs* out) = 0;

    // Captures all serving HipGraphs at startup -> 100.0% HipGraph hit rate from token 1.
    virtual Status prewarm_graphs(IStatePool& pool) = 0;

    // DFlash2 (inkling2) / MTP (qwen4) / nullptr when the arch has no native drafter or spec is off.
    virtual std::unique_ptr<ISpecDrafter> make_native_drafter(const EngineConfig& cfg) = 0;

    virtual std::unique_ptr<ITokenizer>   make_tokenizer(const EngineConfig& cfg) const = 0;
};

using ModelFactory  = std::unique_ptr<IModelGraph> (*)();
using EngineFactory = Status (*)(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

// Arch -> factory table. Populated explicitly at startup (single-threaded), read-only afterwards.
class ModelRegistry {
public:
    // Process-wide registry used by `Engine::create()` (apps register into it before creating engines).
    static ModelRegistry& global() noexcept {
        static ModelRegistry instance;
        return instance;
    }

    void add_graph(ModelArch arch, ModelFactory f) noexcept {
        if (in_range(arch)) graphs_[index(arch)] = f;
    }

    // Optional arch-specific engine (e.g. the migrated inkling2 v0.5.0 engine during Phase 1).
    // When present, `Engine::create()` prefers it over the generic `IModelGraph` runtime.
    void add_engine(ModelArch arch, EngineFactory f) noexcept {
        if (in_range(arch)) engines_[index(arch)] = f;
    }

    bool has_graph(ModelArch arch) const noexcept { return in_range(arch) && graphs_[index(arch)] != nullptr; }
    bool has_engine(ModelArch arch) const noexcept { return in_range(arch) && engines_[index(arch)] != nullptr; }

    Status create_graph(const ModelProbe& probe, std::unique_ptr<IModelGraph>* out) const {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "ModelRegistry::create_graph: null out");
        const ModelFactory f = in_range(probe.arch) ? graphs_[index(probe.arch)] : nullptr;
        if (f == nullptr) {
            return Status::Err(ErrorCode::Unsupported,
                               "ModelRegistry: no IModelGraph registered for arch '" +
                                   std::string(model_arch_name(probe.arch)) + "'");
        }
        *out = f();
        if (!*out) return Status::Err(ErrorCode::OutOfMemory, "ModelRegistry: graph factory returned null");
        return Status::Ok();
    }

    Status create_engine(const ModelProbe& probe, const EngineConfig& cfg, std::unique_ptr<Engine>* out) const {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "ModelRegistry::create_engine: null out");
        const EngineFactory f = in_range(probe.arch) ? engines_[index(probe.arch)] : nullptr;
        if (f == nullptr) {
            return Status::Err(ErrorCode::Unsupported,
                               "ModelRegistry: no engine registered for arch '" +
                                   std::string(model_arch_name(probe.arch)) + "'");
        }
        return f(cfg, out);
    }

private:
    static constexpr bool   in_range(ModelArch arch) noexcept { return static_cast<uint32_t>(arch) < kNumModelArchs; }
    static constexpr size_t index(ModelArch arch) noexcept { return static_cast<size_t>(arch); }

    std::array<ModelFactory, kNumModelArchs>  graphs_{};
    std::array<EngineFactory, kNumModelArchs> engines_{};
};

} // namespace magneto
