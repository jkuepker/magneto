#pragma once

// core/runtime/dp_router_engine.hpp — Multi-Card Data-Parallel (`DP=N`) Engine Router
//
// Thin adapter: `magneto::Engine` facade over `armature::DpRouterEngine` (third_party/armature), which owns
// the load-aware, prefix-sticky routing policy, per-request in-flight accounting, exact-replica
// `cancel(req_id)`, parallel `start()` / `stop()` and replica-strided `/slots` ids. Magneto keeps only what is
// arch/HAL specific: bridging `magneto::Engine` replicas to `armature::Engine`, the per-card config split
// (`pinned_staging_mb`, RAM/SSD cache, `dp<i>` SSD sub-directory), `magneto_*` metric aggregation
// (VRAM, HipGraph, arch/topology labels), `/server_info` merge, and the process-wide `magneto_dp_size` gauge.
// Pure C++20: zero `<hip/hip_runtime.h>` leakage, zero UMA assumptions.

#include "magneto/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace armature {
class DpRouterEngine;
} // namespace armature

namespace magneto::server {

// Process-wide Prometheus `magneto_dp_size` gauge accessors. DEFINED in `core/runtime/dp_router_engine.cpp`
// (so `magneto_core_runtime` never depends on the server library); `core/server/metrics.cpp` reads the
// value through `get_prometheus_dp_size()` and must NOT define these symbols itself.
void     set_prometheus_dp_size(uint32_t dp_size) noexcept;
uint32_t get_prometheus_dp_size() noexcept;

} // namespace magneto::server

namespace magneto {

// Aggregate health & resource snapshot across all DP replicas.
struct DpHealthSnapshot {
    bool     ready            = false;
    size_t   dp_size          = 0;
    uint64_t vram_used_bytes  = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t active_requests  = 0;
    uint64_t waiting_requests = 0;
};

class DpRouterEngine final : public Engine {
public:
    static constexpr uint32_t kSlotReplicaStride   = 1000u;
    static constexpr size_t   kDefaultPrefixTokens = 256u;

    using ReplicaFactory = std::function<Status(const EngineConfig&, std::unique_ptr<Engine>*)>;

    explicit DpRouterEngine(std::vector<std::unique_ptr<Engine>> replicas,
                            std::vector<int32_t> device_ids = {},
                            uint32_t max_prefix_skew = 0u);
    ~DpRouterEngine() override;

    DpRouterEngine(const DpRouterEngine&) = delete;
    DpRouterEngine& operator=(const DpRouterEngine&) = delete;

    // Parallel initialization of `device_ids.size()` independent `Engine` replicas via `Engine::create`.
    static Status create(const EngineConfig& base_cfg,
                         const std::vector<int32_t>& device_ids,
                         std::unique_ptr<DpRouterEngine>* out);

    static Status create(const EngineConfig& base_cfg,
                         const std::vector<int32_t>& device_ids,
                         std::unique_ptr<Engine>* out);

    // Parallel initialization with injectable replica factory (enables CPU-only unit tests).
    static Status create_with_factory(const EngineConfig& base_cfg,
                                      const std::vector<int32_t>& device_ids,
                                      ReplicaFactory factory,
                                      std::unique_ptr<DpRouterEngine>* out);

    // Wrap pre-constructed replicas cleanly (validates non-empty & non-null).
    static Status create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                       std::unique_ptr<DpRouterEngine>* out,
                                       std::vector<int32_t> device_ids = {},
                                       uint32_t max_prefix_skew = 0u);

    // Deterministic 64-bit FNV-1a + SplitMix64 hash over the first `min(len, max_prefix_tokens)` tokens
    // (`armature::DpRouterEngine::hash_prompt_prefix`).
    static uint64_t hash_prompt_prefix(const std::vector<int32_t>& prompt_tokens,
                                       size_t max_prefix_tokens = kDefaultPrefixTokens) noexcept;

    // Engine interface overrides
    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override;

    Status submit(GenerationRequest req, TokenCallback on_event) override;

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override;

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override;
    armature::RuntimeAbFlags runtime_ab_flags() const override; // replica 0

    // Forwarded only when `dp_size() == 1`: with several replicas a corpus / handle write would reach just one.
    armature::cache::MorphSessionCorpus*  morph_corpus() noexcept override;
    armature::cache::CacheHandleRegistry* cache_handles() noexcept override;

    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // DP routing, cancellation & observability helpers
    bool                  cancel(uint64_t request_id);
    std::optional<size_t> replica_for_request(uint64_t request_id) const;
    DpHealthSnapshot      health() const;
    uint32_t              max_model_len() const;

    size_t                      dp_size() const noexcept;
    const std::vector<int32_t>& device_ids() const noexcept;
    uint32_t                    active_requests(size_t replica_idx) const noexcept;
    uint64_t                    total_active_requests() const noexcept;
    uint64_t                    routed_count(size_t replica_idx) const noexcept;
    ServerInfo                  replica_server_info(size_t replica_idx) const;
    PrometheusSnapshot          replica_metrics_snapshot(size_t replica_idx) const;

private:
    struct Impl;

    // Adopts an already-built armature router; `replicas` are non-owning views of its bridged replicas.
    DpRouterEngine(std::unique_ptr<armature::DpRouterEngine> router,
                   std::vector<Engine*> replicas,
                   std::vector<int32_t> device_ids);

    void install_dp_size_gauge() noexcept;

    std::unique_ptr<Impl> impl_;
};

// Free factory helper matching `create_dp_engine(base_cfg, device_ids, &out)`.
Status create_dp_engine(const EngineConfig& base_cfg,
                        const std::vector<int32_t>& device_ids,
                        std::unique_ptr<Engine>* out);

} // namespace magneto
