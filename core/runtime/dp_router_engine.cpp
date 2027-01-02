// core/runtime/dp_router_engine.cpp — Multi-Card Data-Parallel (`DP=N`) Engine Router
//
// Thin adapter over `armature::DpRouterEngine` (routing policy, in-flight accounting, cancel, parallel
// start/stop, slot-id striding). Pure C++20 — zero `<hip/hip_runtime.h>`, zero UMA assumptions.

#include "dp_router_engine.hpp"

#include "armature/dp_router.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

namespace magneto::server {

namespace {
std::atomic<uint32_t> g_prometheus_dp_size{1u};
} // namespace

void set_prometheus_dp_size(uint32_t dp_size) noexcept {
    g_prometheus_dp_size.store(dp_size > 0u ? dp_size : 1u, std::memory_order_relaxed);
}

uint32_t get_prometheus_dp_size() noexcept {
    return g_prometheus_dp_size.load(std::memory_order_relaxed);
}

} // namespace magneto::server

namespace magneto {

namespace {

double safe_finite_add(double acc, double val) noexcept {
    return std::isfinite(val) ? (acc + val) : acc;
}

// Minimal armature view of a magneto `ServerInfo` (the armature router only reads `max_num_seqs`).
armature::ServerInfo to_armature_info(const ServerInfo& s) {
    armature::ServerInfo a;
    a.model_id           = s.model_id;
    a.model_root         = s.model_root;
    a.system_fingerprint = s.system_fingerprint;
    a.git_sha            = s.git_sha;
    a.weight_tier        = s.weight_tier;
    a.draft_tier         = s.draft_tier;
    a.kv_dtype           = s.kv_dtype;
    a.spec_mode          = s.spec_mode;
    a.model_family       = s.model_arch;
    a.max_model_len      = s.max_model_len;
    a.max_num_seqs       = s.max_num_seqs;
    a.prefill_chunk      = s.prefill_chunk;
    a.busy_chunk         = s.busy_chunk;
    a.spec_max_k         = s.spec_max_k;
    a.tp_size            = s.tp_size;
    a.dp_size            = s.dp_size;
    a.ep_size            = s.ep_size;
    a.ssd_cache_on       = s.ssd_cache_on;
    return a;
}

armature::PrometheusSnapshot to_armature_metrics(const PrometheusSnapshot& s) {
    armature::PrometheusSnapshot a;
    a.metric_prefix            = "magneto";
    a.requests_running         = s.requests_running;
    a.requests_waiting         = s.requests_waiting;
    a.prompt_tokens_total      = s.prompt_tokens_total;
    a.generation_tokens_total  = s.generation_tokens_total;
    a.prefix_cache_hits_total  = s.prefix_cache_hits_total;
    a.prefix_cache_queries_tot = s.prefix_cache_queries_tot;
    a.spec_enabled             = s.spec_enabled;
    a.spec_draft_tokens_total  = s.spec_draft_tokens_total;
    a.spec_accepted_total      = s.spec_accepted_total;
    a.spec_drafts_total        = s.spec_drafts_total;
    a.suffix_draft_tokens_tot  = s.suffix_draft_tokens_tot;
    a.suffix_accepted_tot      = s.suffix_accepted_tot;
    a.ssd_cache_hits_total     = s.ssd_cache_hits_total;
    a.ssd_cache_read_bytes_tot = s.ssd_cache_read_bytes_tot;
    a.ssd_cache_read_secs_tot  = s.ssd_cache_read_secs_tot;
    a.kv_pages_used            = s.kv_pages_used;
    a.kv_pages_total           = s.kv_pages_total;
    a.gpu_step_seconds_sum     = s.gpu_step_seconds_sum;
    a.gpu_step_count           = s.gpu_step_count;
    return a;
}

// Subset of `EngineConfig` the armature router validates / splits (tp_size, RAM/SSD budgets, device id).
armature::EngineConfig to_armature_cfg(const EngineConfig& c, size_t dp) {
    armature::EngineConfig a;
    a.model_path          = c.model_path;
    a.tokenizer_dir       = c.tokenizer_dir;
    a.served_model_name   = c.served_model_name;
    a.ssd_cache_dir       = c.ssd_cache_dir;
    a.ssd_cache_max_bytes = c.ssd_cache_max_bytes;
    a.ram_cache_max_bytes = c.ram_cache_max_bytes;
    a.max_model_len       = c.max_model_len;
    a.max_num_seqs        = c.max_num_seqs;
    a.prefill_chunk       = c.prefill_chunk;
    a.busy_chunk          = c.busy_chunk;
    a.kv_page_tokens      = c.kv_page_tokens;
    a.ssd_io_threads      = c.ssd_io_threads;
    a.enable_prefix_cache = c.enable_prefix_cache;
    a.enable_ring_snapshots = c.enable_ring_snapshots;
    a.strict_rows_exact   = c.strict_rows_exact;
    a.device_id           = c.device_id;
    a.tp_size             = c.tp_size;
    a.ep_size             = c.ep_size;
    a.dp_size             = static_cast<uint32_t>(dp);
    return a;
}

// Owns one `magneto::Engine` replica and presents it as an `armature::Engine`.
class ReplicaBridge final : public armature::Engine {
public:
    explicit ReplicaBridge(std::unique_ptr<magneto::Engine> eng) : eng_(std::move(eng)) {}

    std::string family() const override { return eng_->server_info().model_arch; }
    Status      start() override { return eng_->start(); }
    void        stop() override { eng_->stop(); }
    bool        is_ready() const noexcept override { return eng_->is_ready(); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        return eng_->submit(std::move(req), std::move(on_event));
    }

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override {
        return eng_->eval_prompt_logprobs(prompt_tokens, top_k, out);
    }

    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override {
        return eng_->set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
    }

    armature::PrometheusSnapshot metrics_snapshot() const override {
        return to_armature_metrics(eng_->metrics_snapshot());
    }
    std::vector<SlotStatus> slots_status() const override { return eng_->slots_status(); }
    armature::ServerInfo    server_info() const override { return to_armature_info(eng_->server_info()); }

private:
    std::unique_ptr<magneto::Engine> eng_;
};

} // namespace

struct DpRouterEngine::Impl {
    std::unique_ptr<armature::DpRouterEngine> router;
    std::vector<Engine*>                      replicas; // non-owning (owned by `router` via bridges)
    std::vector<int32_t>                      device_ids;
    uint32_t                                  prev_dp_size = 1u;
};

// ============================================================================
// Construction, Destruction & Parallel Multi-Card Factory
// ============================================================================

DpRouterEngine::DpRouterEngine(std::vector<std::unique_ptr<Engine>> replicas,
                               std::vector<int32_t> device_ids,
                               uint32_t max_prefix_skew)
    : impl_(std::make_unique<Impl>()) {
    const bool populate_device_ids = (device_ids.size() != replicas.size());
    if (populate_device_ids) {
        device_ids.clear();
        device_ids.reserve(replicas.size());
    }
    std::vector<std::unique_ptr<armature::Engine>> bridges;
    bridges.reserve(replicas.size());
    impl_->replicas.reserve(replicas.size());
    for (size_t i = 0; i < replicas.size(); ++i) {
        if (replicas[i]) {
            if (populate_device_ids) {
                device_ids.push_back(replicas[i]->server_info().device_id);
            }
            impl_->replicas.push_back(replicas[i].get());
            bridges.push_back(std::make_unique<ReplicaBridge>(std::move(replicas[i])));
        } else {
            if (populate_device_ids) {
                device_ids.push_back(static_cast<int32_t>(i));
            }
            impl_->replicas.push_back(nullptr);
            bridges.push_back(nullptr);
        }
    }
    impl_->device_ids = device_ids;
    impl_->router     = std::make_unique<armature::DpRouterEngine>(
        std::move(bridges), std::move(device_ids), max_prefix_skew);
    install_dp_size_gauge();
}

DpRouterEngine::DpRouterEngine(std::unique_ptr<armature::DpRouterEngine> router,
                               std::vector<Engine*> replicas,
                               std::vector<int32_t> device_ids)
    : impl_(std::make_unique<Impl>()) {
    impl_->router     = std::move(router);
    impl_->replicas   = std::move(replicas);
    impl_->device_ids = std::move(device_ids);
    install_dp_size_gauge();
}

void DpRouterEngine::install_dp_size_gauge() noexcept {
    impl_->prev_dp_size = server::get_prometheus_dp_size();
    server::set_prometheus_dp_size(static_cast<uint32_t>(std::max<size_t>(1u, impl_->replicas.size())));
}

DpRouterEngine::~DpRouterEngine() {
    stop();
    server::set_prometheus_dp_size(impl_->prev_dp_size);
}

Status DpRouterEngine::create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                            std::unique_ptr<DpRouterEngine>* out,
                                            std::vector<int32_t> device_ids,
                                            uint32_t max_prefix_skew) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create_from_replicas: null out pointer");
    }
    out->reset();
    if (replicas.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create_from_replicas: replicas must not be empty");
    }
    for (size_t i = 0; i < replicas.size(); ++i) {
        if (!replicas[i]) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create_from_replicas: replica " +
                                   std::to_string(i) + " is null");
        }
    }
    *out = std::make_unique<DpRouterEngine>(
        std::move(replicas), std::move(device_ids), max_prefix_skew);
    return Status::Ok();
}

Status DpRouterEngine::create_with_factory(const EngineConfig& base_cfg,
                                           const std::vector<int32_t>& device_ids,
                                           ReplicaFactory factory,
                                           std::unique_ptr<DpRouterEngine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: null out pointer");
    }
    out->reset();
    if (!factory) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: null replica factory");
    }

    // Each EP replica claims a peer GPU (default: device + 1), which is another replica's own card.
    if (device_ids.size() > 1u && base_cfg.ep_size > 1u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: data parallelism (dp > 1) cannot be combined with expert "
                           "parallelism (ep_size > 1)");
    }

    // Raw views of the replicas, filled by the bridging factory (one distinct slot per replica thread).
    auto raw = std::make_shared<std::vector<Engine*>>(device_ids.size(), nullptr);

    // Armature owns validation (empty / negative / duplicate ids, DP x TP=2), parallel construction,
    // and leak-free rollback. Magneto recomputes the per-card config from `base_cfg` so the
    // `pinned_staging_mb` split and `dp<i>` SSD sub-directory stay identical to the pre-adoption behavior.
    const size_t n = device_ids.size();
    armature::DpRouterEngine::ReplicaFactory bridging_factory =
        [base_cfg, device_ids, n, raw, factory = std::move(factory)](
            const armature::EngineConfig& acfg, std::unique_ptr<armature::Engine>* eng_out) -> Status {
        size_t idx = 0;
        for (; idx < n; ++idx) {
            if (device_ids[idx] == acfg.device_id) break;
        }
        if (idx >= n) {
            return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create: unknown replica device id");
        }

        EngineConfig cfg_i = base_cfg;
        cfg_i.device_id    = device_ids[idx];
        if (n > 1u) {
            // Keep process-wide pinned staging and host RAM/SSD caches bounded across N cards.
            if (cfg_i.pinned_staging_mb > 0u) {
                cfg_i.pinned_staging_mb = std::max<uint32_t>(
                    64u, cfg_i.pinned_staging_mb / static_cast<uint32_t>(n));
            }
            if (cfg_i.ram_cache_max_bytes > 0u) {
                cfg_i.ram_cache_max_bytes = std::max<uint64_t>(
                    256ULL << 20, cfg_i.ram_cache_max_bytes / static_cast<uint64_t>(n));
            }
            if (!cfg_i.ssd_cache_dir.empty()) {
                cfg_i.ssd_cache_dir =
                    (std::filesystem::path(cfg_i.ssd_cache_dir) / ("dp" + std::to_string(idx))).string();
                cfg_i.ssd_cache_max_bytes = cfg_i.ssd_cache_max_bytes / static_cast<uint64_t>(n);
            }
        }

        std::unique_ptr<Engine> eng;
        Status st = factory(cfg_i, &eng);
        if (!st.ok()) return st;
        if (!eng) return Status::Ok(); // armature reports "factory returned null engine"
        (*raw)[idx] = eng.get();
        *eng_out    = std::make_unique<ReplicaBridge>(std::move(eng));
        return Status::Ok();
    };

    std::unique_ptr<armature::DpRouterEngine> router;
    Status st = armature::DpRouterEngine::create_with_factory(
        to_armature_cfg(base_cfg, n), device_ids, std::move(bridging_factory), &router);
    if (!st.ok()) {
        return st;
    }
    out->reset(new DpRouterEngine(std::move(router), std::move(*raw), device_ids));
    return Status::Ok();
}

Status DpRouterEngine::create(const EngineConfig& base_cfg,
                              const std::vector<int32_t>& device_ids,
                              std::unique_ptr<DpRouterEngine>* out) {
    return create_with_factory(
        base_cfg,
        device_ids,
        [](const EngineConfig& cfg, std::unique_ptr<Engine>* eng_out) -> Status {
            return Engine::create(cfg, eng_out);
        },
        out);
}

Status DpRouterEngine::create(const EngineConfig& base_cfg,
                              const std::vector<int32_t>& device_ids,
                              std::unique_ptr<Engine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: null out pointer");
    }
    out->reset();
    std::unique_ptr<DpRouterEngine> dp;
    Status st = create(base_cfg, device_ids, &dp);
    if (!st.ok()) {
        return st;
    }
    *out = std::move(dp);
    return Status::Ok();
}

Status create_dp_engine(const EngineConfig& base_cfg,
                        const std::vector<int32_t>& device_ids,
                        std::unique_ptr<Engine>* out) {
    return DpRouterEngine::create(base_cfg, device_ids, out);
}

uint64_t DpRouterEngine::hash_prompt_prefix(const std::vector<int32_t>& prompt_tokens,
                                            size_t max_prefix_tokens) noexcept {
    return armature::DpRouterEngine::hash_prompt_prefix(prompt_tokens, max_prefix_tokens);
}

// ============================================================================
// Engine Lifecycle & Request Routing (delegated to armature)
// ============================================================================

Status DpRouterEngine::start() {
    return impl_->router->start();
}

void DpRouterEngine::stop() {
    impl_->router->stop();
}

bool DpRouterEngine::is_ready() const noexcept {
    return impl_->router->is_ready();
}

Status DpRouterEngine::submit(GenerationRequest req, TokenCallback on_event) {
    if (impl_->replicas.empty()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine has no replicas");
    }
    if (!is_ready()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine not ready");
    }
    return impl_->router->submit(std::move(req), std::move(on_event));
}

bool DpRouterEngine::cancel(uint64_t request_id) {
    return impl_->router->cancel(request_id);
}

std::optional<size_t> DpRouterEngine::replica_for_request(uint64_t request_id) const {
    return impl_->router->replica_for_request(request_id);
}

Status DpRouterEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                            uint32_t top_k,
                                            PromptLogprobsResult* out) {
    if (impl_->replicas.empty()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine has no replicas");
    }
    if (!is_ready()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine not ready");
    }
    return impl_->router->eval_prompt_logprobs(prompt_tokens, top_k, out);
}

Status DpRouterEngine::set_runtime_ab_flags(bool spec_enabled,
                                            bool head_screen_enabled,
                                            float cut_override) {
    return impl_->router->set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
}

armature::RuntimeAbFlags DpRouterEngine::runtime_ab_flags() const {
    for (const Engine* r : impl_->replicas) {
        if (r != nullptr) return r->runtime_ab_flags();
    }
    return {};
}

armature::cache::MorphSessionCorpus* DpRouterEngine::morph_corpus() noexcept {
    if (impl_->replicas.size() != 1u || impl_->replicas[0] == nullptr) return nullptr;
    return impl_->replicas[0]->morph_corpus();
}

armature::cache::CacheHandleRegistry* DpRouterEngine::cache_handles() noexcept {
    if (impl_->replicas.size() != 1u || impl_->replicas[0] == nullptr) return nullptr;
    return impl_->replicas[0]->cache_handles();
}

// ============================================================================
// Aggregated Observability (`magneto_*` fields live on the native replicas)
// ============================================================================

PrometheusSnapshot DpRouterEngine::metrics_snapshot() const {
    PrometheusSnapshot agg{};
    bool first = true;
    for (const Engine* r : impl_->replicas) {
        if (r == nullptr) continue;
        const PrometheusSnapshot s = r->metrics_snapshot();
        agg.requests_running         += s.requests_running;
        agg.requests_waiting         += s.requests_waiting;
        agg.prompt_tokens_total      += s.prompt_tokens_total;
        agg.generation_tokens_total  += s.generation_tokens_total;
        agg.prefix_cache_hits_total  += s.prefix_cache_hits_total;
        agg.prefix_cache_queries_tot += s.prefix_cache_queries_tot;

        agg.spec_enabled             = agg.spec_enabled || s.spec_enabled;
        agg.spec_draft_tokens_total  += s.spec_draft_tokens_total;
        agg.spec_accepted_total      += s.spec_accepted_total;
        agg.spec_drafts_total        += s.spec_drafts_total;

        agg.suffix_draft_tokens_tot  += s.suffix_draft_tokens_tot;
        agg.suffix_accepted_tot      += s.suffix_accepted_tot;
        agg.ssd_cache_hits_total     += s.ssd_cache_hits_total;
        agg.ssd_cache_read_bytes_tot += s.ssd_cache_read_bytes_tot;
        agg.ssd_cache_read_secs_tot   = safe_finite_add(agg.ssd_cache_read_secs_tot, s.ssd_cache_read_secs_tot);
        agg.kv_pages_used            += s.kv_pages_used;
        agg.kv_pages_total           += s.kv_pages_total;
        agg.vram_used_bytes          += s.vram_used_bytes;
        agg.vram_total_bytes         += s.vram_total_bytes;
        agg.hip_graph_hits_total     += s.hip_graph_hits_total;
        agg.hip_graph_misses_total   += s.hip_graph_misses_total;
        agg.hip_graph_eager_ineligible_total += s.hip_graph_eager_ineligible_total;
        agg.mtp_graph_eager_ineligible_total += s.mtp_graph_eager_ineligible_total;
        agg.gpu_step_seconds_sum      = safe_finite_add(agg.gpu_step_seconds_sum, s.gpu_step_seconds_sum);
        agg.gpu_step_count           += s.gpu_step_count;

        // Arch / topology labels are identical across replicas: take them from the first live replica.
        if (first) {
            agg.model_arch = s.model_arch;
            agg.ep_size    = s.ep_size;
            agg.tp_size    = s.tp_size;
            first          = false;
        }
    }
    agg.dp_size = static_cast<uint32_t>(std::max<size_t>(1u, impl_->replicas.size()));
    return agg;
}

std::vector<SlotStatus> DpRouterEngine::slots_status() const {
    return impl_->router->slots_status();
}

ServerInfo DpRouterEngine::server_info() const {
    ServerInfo info{};
    bool     first          = true;
    uint32_t total_max_seqs = 0;
    uint32_t min_model_len  = 0;
    bool     all_hip_graphs = true;
    bool     any_ssd_cache  = false;

    for (const Engine* r : impl_->replicas) {
        if (r == nullptr) continue;
        const ServerInfo ri = r->server_info();
        if (first) {
            info           = ri;
            min_model_len  = ri.max_model_len;
            first          = false;
        } else if (ri.max_model_len > 0u) {
            min_model_len = (min_model_len == 0u) ? ri.max_model_len
                                                  : std::min(min_model_len, ri.max_model_len);
        }
        total_max_seqs += ri.max_num_seqs;
        all_hip_graphs  = all_hip_graphs && ri.hip_graphs_enabled;
        any_ssd_cache   = any_ssd_cache || ri.ssd_cache_on;
    }
    if (first) {
        return {};
    }

    info.max_num_seqs       = total_max_seqs;
    info.max_model_len      = min_model_len;
    info.hip_graphs_enabled = all_hip_graphs;
    info.ssd_cache_on       = any_ssd_cache;
    info.dp_size            = static_cast<uint32_t>(impl_->replicas.size());
    return info;
}

DpHealthSnapshot DpRouterEngine::health() const {
    DpHealthSnapshot h{};
    h.ready   = is_ready();
    h.dp_size = impl_->replicas.size();
    const PrometheusSnapshot snap = metrics_snapshot();
    h.vram_used_bytes  = snap.vram_used_bytes;
    h.vram_total_bytes = snap.vram_total_bytes;
    h.active_requests  = std::max<uint64_t>(total_active_requests(), snap.requests_running);
    h.waiting_requests = snap.requests_waiting;
    return h;
}

uint32_t DpRouterEngine::max_model_len() const {
    return server_info().max_model_len;
}

size_t DpRouterEngine::dp_size() const noexcept {
    return impl_->replicas.size();
}

const std::vector<int32_t>& DpRouterEngine::device_ids() const noexcept {
    return impl_->device_ids;
}

uint32_t DpRouterEngine::active_requests(size_t replica_idx) const noexcept {
    return impl_->router->active_requests(replica_idx);
}

uint64_t DpRouterEngine::total_active_requests() const noexcept {
    return impl_->router->total_active_requests();
}

uint64_t DpRouterEngine::routed_count(size_t replica_idx) const noexcept {
    return impl_->router->routed_count(replica_idx);
}

ServerInfo DpRouterEngine::replica_server_info(size_t replica_idx) const {
    if (replica_idx >= impl_->replicas.size() || impl_->replicas[replica_idx] == nullptr) {
        return {};
    }
    return impl_->replicas[replica_idx]->server_info();
}

PrometheusSnapshot DpRouterEngine::replica_metrics_snapshot(size_t replica_idx) const {
    if (replica_idx >= impl_->replicas.size() || impl_->replicas[replica_idx] == nullptr) {
        return {};
    }
    return impl_->replicas[replica_idx]->metrics_snapshot();
}

} // namespace magneto
