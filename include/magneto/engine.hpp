#pragma once

// include/magneto/engine.hpp — Frozen Inference Engine facade, Spec Cascade & `localeval` Contract
//
// Connects `core/runtime/` (scheduler, `IModelGraph`, `ISpecDrafter`), `core/server/` and the apps
// (`magneto-serve`, `magneto-bench`). Arch-agnostic: the model is auto-detected from
// `EngineConfig::model_path` (`probe_model()` / `ModelRegistry`, see `model.hpp`).
// Exposes 100% of fields required by `localeval` (`speed`, `quality`, `suite`, `accuracy`, `agent`):
//   - Streaming token deltas with explicit `cached_tokens`, `prompt_tokens`, `completion_tokens`, `timings`
//   - Teacher-forced `/v1/completions` `prompt_logprobs` (KL21 accuracy gate)
//   - Prometheus gauges & conditional spec counters (`vllm:*` compatible + `magneto_*` telemetry)
//   - `/slots` status & `/server_info` redacted launch metadata
//   - Stage-0 Suffix Automaton + Stage-1 native drafter (DFlash2 / MTP) adaptive confidence controller

#include "magneto/types.hpp"

#include "armature/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace magneto {

// Shared CPU request/stream value types come from `armature` (identical field layouts).
//   GenerationRequest::json_schema non-empty enables the constrained JSON grammar mask.
//   TokenStreamEvent::token_ids carries 1..16 newly accepted tokens; `metrics` is set on the final event.
//   PromptLogprobsResult::rows has length prompt_token_ids.size(); index 0 is empty (JSON `null`); index j >= 1
//   holds top-K entries PLUS the actual prompt_token_ids[j] entry if outside top-K (teacher-forced KL21 gate).
using GenerationRequest    = armature::GenerationRequest;
using TokenStreamEvent     = armature::TokenStreamEvent;
using TokenCallback        = armature::TokenCallback;
using LogprobEntry         = armature::LogprobEntry;
using PromptLogprobsResult = armature::PromptLogprobsResult;

// Snapshot serialized verbatim by `GET /metrics` (`core/server/metrics.cpp`).
// NOTE: When `spec_enabled == false`, server MUST OMIT `vllm:spec_decode_*` lines so `localeval`'s
// `ENGINES["vllm"]` (`absent_is_off: True`) classifies the lane as `plain` and claims `lane-counters`!
struct PrometheusSnapshot {
    // vLLM-compatible gauges & counters read by localeval client.py / protocol.py / agent.py:
    uint64_t requests_running         = 0; // vllm:num_requests_running
    uint64_t requests_waiting         = 0; // vllm:num_requests_waiting
    uint64_t prompt_tokens_total      = 0; // vllm:prompt_tokens_total
    uint64_t generation_tokens_total  = 0; // vllm:generation_tokens_total
    uint64_t prefix_cache_hits_total  = 0; // vllm:prefix_cache_hits_total
    uint64_t prefix_cache_queries_tot = 0; // vllm:prefix_cache_queries_total

    // Speculative decoding counters (emit vllm:spec_decode_* ONLY when spec_enabled == true):
    bool     spec_enabled             = false;
    uint64_t spec_draft_tokens_total  = 0; // vllm:spec_decode_num_draft_tokens_total
    uint64_t spec_accepted_total      = 0; // vllm:spec_decode_num_accepted_tokens_total
    uint64_t spec_drafts_total        = 0; // vllm:spec_decode_num_drafts_total (verify passes)

    // Magneto-specific internal telemetry (`magneto_*` prefix — never collides with localeval ENGINES):
    uint64_t suffix_draft_tokens_tot  = 0; // magneto_suffix_draft_tokens_total
    uint64_t suffix_accepted_tot      = 0; // magneto_suffix_accepted_tokens_total
    uint64_t ssd_cache_hits_total     = 0; // magneto_ssd_cache_hits_total
    uint64_t ssd_cache_read_bytes_tot = 0; // magneto_ssd_cache_read_bytes_total
    double   ssd_cache_read_secs_tot  = 0.0; // magneto_ssd_cache_read_seconds_total
    uint64_t kv_pages_used            = 0; // magneto_kv_pages_used
    uint64_t kv_pages_total           = 0; // magneto_kv_pages_total
    uint64_t vram_used_bytes          = 0; // magneto_vram_used_bytes
    uint64_t vram_total_bytes         = 0; // magneto_vram_total_bytes
    uint64_t hip_graph_hits_total     = 0; // magneto_hip_graph_hits_total
    uint64_t hip_graph_misses_total   = 0; // magneto_hip_graph_misses_total
    uint64_t hip_graph_eager_ineligible_total = 0; // magneto_hip_graph_eager_ineligible_total
    uint64_t mtp_graph_eager_ineligible_total = 0; // magneto_mtp_graph_eager_ineligible_total
    double   gpu_step_seconds_sum     = 0.0; // magneto_gpu_step_seconds_sum
    uint64_t gpu_step_count           = 0; // magneto_gpu_step_seconds_count
    std::string model_arch;                // magneto_model_arch{arch="inkling2"|"qwen4"} 1
    uint32_t ep_size                  = 1; // magneto_ep_size
    uint32_t dp_size                  = 1; // magneto_dp_size
    uint32_t tp_size                  = 1; // magneto_tp_size
};

// Per-slot snapshot serialized by `GET /slots` (llama.cpp-compatible idle check backup).
using SlotStatus = armature::SlotStatus;

// Redacted server metadata for `GET /server_info`, `GET /v1/models`, and `system_fingerprint`.
struct ServerInfo {
    std::string model_id;
    std::string model_root;
    std::string system_fingerprint;
    std::string git_sha;
    std::string device_name;        // e.g. "AMD Radeon AI PRO R9700"
    std::string gcn_arch;           // e.g. "gfx1201"
    std::string weight_tier;
    std::string draft_tier;
    std::string kv_dtype;
    std::string spec_mode;
    std::string dflash_model;
    std::string dflash_prec;
    uint32_t    max_model_len      = 65536;
    uint32_t    max_num_seqs       = 16;
    uint32_t    prefill_chunk      = 2048;
    uint32_t    busy_chunk         = 2048;
    uint32_t    spec_max_k         = 7;
    int32_t     device_id          = 0;
    bool        hip_graphs_enabled = true;
    bool        ssd_cache_on       = false;
    std::string model_arch;         // "inkling2" | "qwen4" (model_arch_name(), see model.hpp)
    std::string model_type;         // checkpoint model_type, e.g. "inkling2_loop" | "qwen4_moe"
    uint32_t    ep_size            = 1;
    uint32_t    dp_size            = 1;
    uint32_t    tp_size            = 1;
    std::string auto_tune_json;     // `/server_info` "auto_tune" object (raw JSON); empty => omitted
};

// Stage-0 <5 us CPU Suffix-Automaton / Context-Copy Prompt-Lookup Drafter.
// Implemented by `armature::cache` (`SuffixAutomaton::create(min_ngram, confident_match, max_copy_k, cooldown)`).
using SuffixAutomaton = armature::SuffixAutomaton;

// Online adaptive confidence cutoff controller (`cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)`).
// State + `update()` are `armature::AdaptiveSpecState`; only `recommended_cut()` is re-exposed over magneto's
// `SpecConfig` (whose `SpecMode` / `DraftWeightTier` differ from armature's) and delegates to the armature math.
struct AdaptiveSpecState : armature::AdaptiveSpecState {
    float recommended_cut(const SpecConfig& cfg) const noexcept {
        armature::SpecConfig a;
        a.adaptive_cut = cfg.adaptive_cut;
        a.fixed_cut    = cfg.fixed_cut;
        return armature::AdaptiveSpecState::recommended_cut(a);
    }
};

// Top-level inference engine facade called by `magneto-serve` HTTP server and `magneto-bench` CLI.
class Engine {
public:
    virtual ~Engine() = default;

    // Probes `cfg.model_path` and builds the engine through `ModelRegistry::global()`
    // (arch-specific engine factory if registered, else the generic `IModelGraph` runtime).
    static Status create(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

    // Start / stop background GPU scheduler thread.
    virtual Status start() = 0;
    virtual void   stop() = 0;
    virtual bool   is_ready() const noexcept = 0;

    // Submit async streaming chat/completion generation request.
    virtual Status submit(GenerationRequest req, TokenCallback on_event) = 0;

    // Teacher-forced `prompt_logprobs` evaluation for `POST /v1/completions` (KL21 gate).
    virtual Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                        uint32_t top_k,
                                        PromptLogprobsResult* out) = 0;

    // Direct synchronous runtime flag toggle for `magneto-bench` paired ABBA benchmarks.
    virtual Status set_runtime_ab_flags(bool spec_enabled,
                                        bool head_screen_enabled,
                                        float cut_override) = 0;

    virtual PrometheusSnapshot      metrics_snapshot() const = 0;
    virtual std::vector<SlotStatus> slots_status() const = 0;
    virtual ServerInfo              server_info() const = 0;

    // Current A/B flags, restored by `POST /v1/debug/verify-parity` through `set_runtime_ab_flags()`.
    // Backends with a head screen or cut override must report their live values here.
    virtual armature::RuntimeAbFlags runtime_ab_flags() const {
        armature::RuntimeAbFlags f;
        f.spec_enabled = metrics_snapshot().spec_enabled;
        return f;
    }

    // `/v1/corpus/*` draft corpus and `/v1/cache/*` named handles. nullptr => the backend has none.
    virtual armature::cache::MorphSessionCorpus*  morph_corpus() noexcept { return nullptr; }
    virtual armature::cache::CacheHandleRegistry* cache_handles() noexcept { return nullptr; }
};

} // namespace magneto
