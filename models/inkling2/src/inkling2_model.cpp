// models/inkling2/src/inkling2_model.cpp — inkling2 (`thinkingmachines/Inkling-2-Mini`, `inkling2_loop`)
// adapters onto the frozen multi-arch contracts + explicit module registration.
//
//   - `Inkling2ModelGraph final : IModelGraph`  wraps `DynamoWeightsVram` (+ the `InklingGraph` geometry)
//   - `DFlash2SpecDrafter final : ISpecDrafter` wraps the QAT `DFlash2Drafter`
//   - `magneto::inkling2::register_model()`     registers both the graph factory and the migrated
//                                               v0.5.0 engine factory (`create_inkling2_engine`, engine.cpp)
//
// Phase 1 (migration) contract: `Engine::create()` prefers the arch-specific engine factory, so every
// inkling2 serving / bench path runs through the migrated v0.5.0 `InklingEngine` (zero-regression
// baseline). The `IModelGraph` adapter is fully functional for metadata (`dims()`, `state_layout()`),
// weight streaming (`load()`), the tokenizer and native-drafter construction; the generic-runtime entry
// points that need the per-step `InklingGraph` plumbing (`forward()`, `prewarm_graphs()`, drafter
// `ingest()` / `propose()`) return `ErrorCode::Unsupported` until the generic runtime is wired to inkling2.

#include "inkling2/constants.hpp"
#include "inkling2/register_model.hpp"

#include "dflash_drafter.hpp"
#include "model_config.hpp"
#include "weights_vram.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/model.hpp"
#include "magneto/spec.hpp"
#include "magneto/state_pool.hpp"
#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"

#include "../../../core/cache/cache_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace magneto::inkling2 {

namespace {

constexpr const char* kPhase1GraphMsg =
    "inkling2: generic IModelGraph::forward/prewarm_graphs are not wired in Phase 1; inkling2 is served by "
    "the migrated engine registered via ModelRegistry::add_engine (create_inkling2_engine)";

constexpr const char* kPhase1DrafterMsg =
    "inkling2: DFlash2SpecDrafter ingest/propose through the generic ISpecDrafter driver are not wired in "
    "Phase 1; DFlash2 runs inside the migrated inkling2 engine (create_inkling2_engine)";

// Static Inkling-2-Mini dims (refined from the checkpoint header in `Inkling2ModelGraph::load()`).
ModelDims make_inkling2_dims() noexcept {
    ModelDims d{};
    d.hidden_size             = kHiddenSize;
    d.vocab_size              = kVocabSizeReal;
    d.vocab_size_padded       = kVocabSizePadded;
    d.num_layers              = kNumLayers;
    d.max_position_embeddings = 0u;              // No architectural cap (log-pos tau); set to max_model_len on load
    d.num_paged_kv_layers     = kNumFullVisits;  // 8 full-attention visits {5, 11, 17, 23, 29, 35, 41, 47}
    d.kv_heads                = kNumKVHeads;
    d.head_dim                = kHeadDim;
    return d;
}

bool spec_mode_uses_dflash(SpecMode mode) noexcept {
    return mode == SpecMode::DFlash2 || mode == SpecMode::DFlash2Tree || mode == SpecMode::Cascade;
}

// Same per-slot drafter-state policy as the v0.5.0 `KVCacheManager` (core/cache/kv_pool.cpp).
bool pool_wants_dflash(const EngineConfig& cfg) noexcept {
    return !cfg.dflash_model_dir.empty() ||
           cfg.spec.mode == SpecMode::DFlash2 ||
           cfg.spec.mode == SpecMode::DFlash2Tree;
}

bool pool_wants_dspark(const EngineConfig& cfg) noexcept {
    return !cfg.skip_unused_mtp && !pool_wants_dflash(cfg) &&
           (cfg.spec.mode == SpecMode::DSpark || cfg.spec.mode == SpecMode::Cascade);
}

// Tokenizer directory: explicit `tokenizer_dir`, else the checkpoint directory (or the bundle's parent).
std::string resolve_tokenizer_dir(const EngineConfig& cfg) {
    if (!cfg.tokenizer_dir.empty()) return cfg.tokenizer_dir;
    if (cfg.model_path.empty()) return {};
    std::error_code ec;
    const std::filesystem::path p(cfg.model_path);
    if (std::filesystem::is_directory(p, ec)) return p.string();
    return p.parent_path().string();
}

SlotRegionDesc make_region(const char* name, uint64_t bytes_per_slot, bool snapshot) {
    SlotRegionDesc r{};
    r.name           = name;
    r.bytes_per_slot = bytes_per_slot;
    r.device_index   = 0u;
    r.alignment      = static_cast<uint32_t>(kDeviceArenaAlign);
    r.snapshot       = snapshot;
    r.spec_versioned = false; // inkling2 rings roll back by cursor truncation within kRingMargin (no row copies)
    return r;
}

// ============================================================================
// DFlash2SpecDrafter — `ISpecDrafter` over the QAT DFlash2 block-diffusion drafter
// ============================================================================
class DFlash2SpecDrafter final : public ISpecDrafter {
public:
    DFlash2SpecDrafter(std::unique_ptr<DFlash2Drafter> drafter, uint32_t max_k) noexcept
        : drafter_(std::move(drafter)), max_k_(max_k) {}

    DrafterKind kind() const noexcept override { return DrafterKind::DFlash2; }
    uint32_t    max_draft() const noexcept override { return max_k_; }

    // The per-slot DFlash2 KV rings (5 x SWA-2048) are part of the inkling2 base `StateLayout`
    // (`KvCacheManagerRegion::DFlashKvRings`), so the drafter appends no extra regions.

    Status ingest(HipStream& /*stream*/, const DrafterIngest& /*in*/) override {
        return Status::Err(ErrorCode::Unsupported, kPhase1DrafterMsg);
    }

    Status propose(HipStream& /*stream*/, const DraftRequest& /*req*/, DraftProposal* out) override {
        if (out != nullptr) *out = DraftProposal{};
        return Status::Err(ErrorCode::Unsupported, kPhase1DrafterMsg);
    }

    void on_verify(SlotHandle /*slot*/, uint32_t proposed, uint32_t accepted) override {
        proposed_total_ += proposed;
        accepted_total_ += accepted;
    }

    void reset_slot(SlotHandle slot) override {
        if (drafter_ && slot.valid()) drafter_->reset_slot(slot.slot_index);
    }

    // DFlash2Drafter captures its ~85-kernel draft graph inside `draft_linear` (fixed-address step params).
    Status prewarm_graphs(IStatePool& /*pool*/) override { return Status::Ok(); }

    DFlash2Drafter& drafter() noexcept { return *drafter_; }
    uint64_t        proposed_total() const noexcept { return proposed_total_; }
    uint64_t        accepted_total() const noexcept { return accepted_total_; }

private:
    std::unique_ptr<DFlash2Drafter> drafter_;
    uint32_t                        max_k_          = kDFlashMaxDraft;
    uint64_t                        proposed_total_ = 0;
    uint64_t                        accepted_total_ = 0;
};

// ============================================================================
// Inkling2ModelGraph — `IModelGraph` over `DynamoWeightsVram` (+ `InklingGraph` geometry)
// ============================================================================
class Inkling2ModelGraph final : public IModelGraph {
public:
    Inkling2ModelGraph() noexcept : dims_(make_inkling2_dims()) {}

    ModelArch        arch() const noexcept override { return ModelArch::Inkling2; }
    const ModelDims& dims() const noexcept override { return dims_; }

    // Paged KV: 8 full visits x 8 KV heads x 128. Fixed per-slot regions in `KvCacheManagerRegion` order,
    // sized with the exact v0.5.0 `KVPoolGeometry` (identical to what `KVCacheManager` allocates).
    StateLayout state_layout(const EngineConfig& cfg) const override {
        StateLayout layout{};
        layout.kv_layers             = kNumFullVisits;
        layout.kv_heads              = kNumKVHeads;
        layout.head_dim              = kHeadDim;
        layout.page_tokens           = (cfg.kv_page_tokens > 0u) ? cfg.kv_page_tokens : kDefaultGlobalPageTokens;
        layout.kv_dtype              = cfg.kv_dtype;
        layout.kv_device_index       = 0u;
        layout.extra_bytes_per_token = 0u;
        layout.max_spec_rows         = 1u; // Rings/conv state are not spec-versioned (O(1) cursor rollback)
        layout.snapshot_every_pages  = 0u; // Prompt-boundary Leaf Ring Snapshots only

        const cache::KVPoolGeometry g = cache::KVPoolGeometry::compute(cfg.kv_dtype, layout.page_tokens);
        const bool with_dflash = pool_wants_dflash(cfg);
        const bool with_dspark = pool_wants_dspark(cfg);

        layout.regions.reserve(static_cast<size_t>(KvCacheManagerRegion::Count));
        layout.regions.push_back(make_region("full_hot_bf16", g.full_hot_bf16_bytes, true));          // FullHotBf16
        layout.regions.push_back(make_region("swa_kv_rings", g.swa_rings_bytes, true));               // SwaKvRings
        layout.regions.push_back(make_region("swa_ring_snapshot", 0u, false));                        // SwaRingSnapshot (pool-shared staging)
        layout.regions.push_back(make_region("conv_rings", g.conv_rings_bytes, true));                // ConvRings
        layout.regions.push_back(make_region("dflash_kv_rings",
                                             with_dflash ? g.dflash_kv_rings_bytes : 0u, true));      // DFlashKvRings
        layout.regions.push_back(make_region("dspark_kv_rings",
                                             with_dspark ? g.dspark_kv_rings_bytes : 0u, true));      // DsparkKvRings
        layout.regions.push_back(make_region("dspark_f_rnn_ring",
                                             with_dspark ? g.dspark_f_rnn_bytes : 0u, true));         // DsparkFRnnRing

        static_assert(static_cast<uint32_t>(KvCacheManagerRegion::Count) == 7u,
                      "inkling2 StateLayout regions must mirror KvCacheManagerRegion");
        return layout;
    }

    // Streams `.dynamo` v1 / FITQ weights into VRAM (pread -> 64 MiB pinned staging -> hipMemcpyAsync),
    // with the exact `WeightLoadOptions` the migrated engine uses. EP=2 stays on the migrated engine path.
    Status load(const ModelProbe& probe, const EngineConfig& cfg,
                std::span<HipDevice* const> devices) override {
        if (probe.arch != ModelArch::Inkling2) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2: load() called with a non-inkling2 probe");
        }
        if (devices.empty() || devices[0] == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2: load() requires one HipDevice");
        }
        if (cfg.ep_size >= 2u || devices.size() > 1u) {
            return Status::Err(ErrorCode::Unsupported,
                               "inkling2: EP=2 is served by the migrated engine (create_inkling2_engine) in Phase 1");
        }

        WeightLoadOptions wopts{};
        wopts.require_exact_inkling2_dims = true;
        wopts.verify_xxh64_checksums      = false;
        wopts.require_nonzero_blake3      = false;
        wopts.require_complete_graph      = true;
        wopts.skip_unused_mtp             = cfg.skip_unused_mtp && (cfg.spec.mode != SpecMode::DSpark);
        wopts.unpack_ctrl_bf16            = cfg.unpack_ctrl_bf16;
        wopts.staging_bytes               = 64ULL << 20;

        const std::string& path = probe.root.empty() ? cfg.model_path : probe.root;
        std::unique_ptr<DynamoWeightsVram> weights;
        Status st = DynamoWeightsVram::load(path, devices[0], wopts, &weights);
        if (!st.ok()) return st;
        if (!weights) return Status::Err(ErrorCode::FormatError, "inkling2: weight loader returned no weights");

        const ModelConfig& mcfg = weights->config();
        dims_.hidden_size             = mcfg.dims.hidden_size;
        dims_.vocab_size              = mcfg.dims.vocab_size_real;
        dims_.vocab_size_padded       = mcfg.dims.vocab_size_padded;
        dims_.num_layers              = mcfg.dims.num_layers;
        dims_.max_position_embeddings = cfg.max_model_len;

        device_  = devices[0];
        weights_ = std::move(weights);
        return Status::Ok();
    }

    Status forward(const ForwardBatch& /*batch*/, IStatePool& /*pool*/, ForwardOutputs* out) override {
        if (out != nullptr) *out = ForwardOutputs{};
        return Status::Err(ErrorCode::Unsupported, kPhase1GraphMsg);
    }

    Status prewarm_graphs(IStatePool& /*pool*/) override {
        return Status::Err(ErrorCode::Unsupported, kPhase1GraphMsg);
    }

    // Loads the QAT DFlash2 drafter and binds the target LM head exactly like the migrated engine
    // (FITQ: cached FP8 view of `plain8` unembed; `.dynamo`: FP8 HeadScreen if present, else unembed).
    std::unique_ptr<ISpecDrafter> make_native_drafter(const EngineConfig& cfg) override {
        if (!spec_mode_uses_dflash(cfg.spec.mode) || cfg.dflash_model_dir.empty()) return nullptr;
        if (!weights_ || device_ == nullptr) return nullptr;

        auto df = std::make_unique<DFlash2Drafter>();
        Status st = df->load_and_init(cfg.dflash_model_dir, *device_, std::max<uint32_t>(cfg.max_num_seqs, 16u));
        if (!st.ok()) return nullptr;

        const GlobalWeights& gw   = weights_->globals();
        const ModelConfig&   mcfg = weights_->config();
        if (weights_->is_fitq()) {
            QuantWeightView fp8_head{};
            st = weights_->build_fitq_dflash_fp8_head(*device_, device_->compute_stream(), &fp8_head);
            if (!st.ok()) return nullptr;
            df->bind_target_head(fp8_head);
        } else if (gw.has_head_screen && gw.screen_fp8.valid() && gw.screen_scale.valid()) {
            QuantWeightView fp8_head{};
            fp8_head.data       = gw.screen_fp8;
            fp8_head.scales     = gw.screen_scale;
            fp8_head.quant_kind = QuantKind::FP8_PerRow;
            fp8_head.rows       = mcfg.dims.vocab_size_real;
            fp8_head.cols       = mcfg.dims.hidden_size;
            df->bind_target_head(fp8_head);
        } else {
            df->bind_target_head(gw.unembed);
        }
        if (!df->supports_head_kind(df->target_head().quant_kind)) return nullptr;
        df->set_use_hip_graphs(cfg.use_hip_graphs);

        const uint32_t max_k = std::clamp<uint32_t>(cfg.spec.max_draft_k, 1u, kDFlashMaxDraft);
        return std::make_unique<DFlash2SpecDrafter>(std::move(df), max_k);
    }

    std::unique_ptr<ITokenizer> make_tokenizer(const EngineConfig& cfg) const override {
        const std::string dir = resolve_tokenizer_dir(cfg);
        if (dir.empty()) return nullptr;
        std::unique_ptr<Tokenizer> tok;
        if (!Tokenizer::load(dir, &tok).ok() || !tok) return nullptr;
        return tok;
    }

    const DynamoWeightsVram* weights() const noexcept { return weights_.get(); }

private:
    ModelDims                          dims_;
    HipDevice*                         device_ = nullptr;
    std::unique_ptr<DynamoWeightsVram> weights_;
};

std::unique_ptr<IModelGraph> make_inkling2_graph() {
    return std::make_unique<Inkling2ModelGraph>();
}

} // namespace

void register_model(ModelRegistry& reg) {
    reg.add_graph(ModelArch::Inkling2, &make_inkling2_graph);
    reg.add_engine(ModelArch::Inkling2, &create_inkling2_engine);
}

} // namespace magneto::inkling2
