#pragma once

// core/runtime/dp_router_engine.hpp — Multi-Card Data-Parallel (`DP=N`) Engine Router
//
// Pure C++20 facade implementing `magneto::Engine` over N independent discrete-VRAM Engine
// replicas (one per GPU, e.g. 2x AMD Radeon AI PRO R9700 via `--devices 0,1` / `--dp 2`).
// Zero `<hip/hip_runtime.h>` leakage, zero UMA assumptions.
//
// Features:
//   - Parallel multi-card replica initialization on dedicated `std::thread`s (~2x faster cold load)
//     with leak-free rollback if any card fails to initialize.
//   - Prefix-sticky + least-loaded request routing: 64-bit FNV-1a + SplitMix64 hash over the first
//     `min(prompt_tokens.size(), 256)` tokens preserves per-replica KV radix cache locality while
//     guaranteeing exact balanced distribution (`c=4 -> 2+2`, `c=16 -> 8+8`) under concurrent load.
//   - Per-request active route tracking (`req_id -> replica_idx`) for exact-replica `cancel(req_id)`
//     with idempotent, race-free `active_requests` decrement on terminal event or cancellation.
//   - Aggregated `/health`, `/slots` (replica-strided IDs), `/metrics` (`vllm:*` + conditional
//     `vllm:spec_decode_*` + `magneto_*` + `magneto_dp_size`), `/server_info`, and parallel `stop()`.

#include "magneto/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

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

    // Deterministic 64-bit FNV-1a + SplitMix64 hash over the first `min(len, max_prefix_tokens)` tokens.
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
    struct InFlightEntry;
    struct SharedRouterState;

    size_t select_replica_locked(size_t preferred_idx) const noexcept;
    size_t select_least_loaded_locked(size_t tie_start_idx) const noexcept;

    std::vector<std::unique_ptr<Engine>> replicas_;
    std::vector<int32_t>                 device_ids_;
    uint32_t                             max_prefix_skew_ = 0u;
    std::shared_ptr<SharedRouterState>   state_;
    std::atomic<uint64_t>                next_internal_req_id_{1ULL << 56};
    std::atomic<uint64_t>                plp_tie_cursor_{0};
    std::atomic<bool>                    stopped_{false};
    uint32_t                             prev_dp_size_ = 1u;
};

// Free factory helper matching `create_dp_engine(base_cfg, device_ids, &out)`.
Status create_dp_engine(const EngineConfig& base_cfg,
                        const std::vector<int32_t>& device_ids,
                        std::unique_ptr<Engine>* out);

} // namespace magneto
