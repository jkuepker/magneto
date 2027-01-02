// core/runtime/scheduler.cpp — Continuous Batching Scheduler adapter over
// `armature::cache::ContinuousBatchScheduler` (`SchedulerHooks::packed_deferred()` policy).
//
// Magneto owns only the discrete-VRAM glue: `SchedulerKVBackend` over `KVCacheManager` + `HipStream`, and the
// translation of armature's logical `seq_id` tasks into magneto `PrefillTask` / `DecodeTask` that carry
// `SequenceKVState*` for the GPU engines.

#include "scheduler.hpp"

#include "armature/cache.hpp"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace magneto::cache {

std::atomic<uint32_t>& global_inflight_burst_submits() noexcept {
    return armature::cache::global_inflight_burst_submits();
}

std::atomic<uint32_t>& global_inflight_tokenizing() noexcept {
    return armature::cache::global_inflight_tokenizing();
}

std::atomic<uint64_t>& global_burst_coalesce_waits() noexcept {
    return armature::cache::global_burst_coalesce_waits();
}

namespace {

// `SchedulerKVBackend` over magneto's `KVCacheManager`: maps armature's logical `seq_id` to the live
// discrete-VRAM `SequenceKVState` and mirrors the scheduler-owned sequence length into it.
class KvBackend final : public armature::cache::SchedulerKVBackend {
public:
    KvBackend(KVCacheManager& kv, HipStream& stream) : kv_(kv), stream_(stream) {}

    Status acquire_slot(uint32_t seq_id) override {
        SequenceKVState* slot = nullptr;
        Status st = kv_.acquire_slot(seq_id, &slot);
        if (!st.ok()) return st;
        std::lock_guard<std::mutex> lk(mu_);
        slots_[seq_id] = slot;
        return Status::Ok();
    }

    void release_slot(uint32_t seq_id) override {
        kv_.release_slot(seq_id);
        std::lock_guard<std::mutex> lk(mu_);
        slots_.erase(seq_id);
    }

    Status lookup_and_restore(uint32_t seq_id,
                              const int32_t* token_ids,
                              uint32_t num_tokens,
                              armature::cache::SchedulerPrefixMatch* out) override {
        SequenceKVState* slot = find(seq_id);
        if (slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: unknown seq_id");
        }
        PrefixMatch match{};
        Status st = kv_.lookup_and_restore(*slot, stream_, token_ids, num_tokens, &match);
        if (!st.ok()) return st;
        out->matched_tokens  = match.matched_tokens;
        out->has_draft_state = match.has_draft_state;
        out->ssd_load_ms     = match.ssd_load_ms;
        out->ssd_read_bytes  = match.ssd_read_bytes;
        return Status::Ok();
    }

    Status ensure_capacity(uint32_t seq_id, uint32_t target_len) override {
        SequenceKVState* slot = find(seq_id);
        if (slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "ensure_capacity: unknown seq_id");
        }
        return kv_.ensure_capacity(*slot, stream_, target_len);
    }

    void set_seq_len(uint32_t seq_id, uint32_t len) override {
        if (SequenceKVState* slot = find(seq_id)) slot->seq_len = len;
    }

    // Guard against snapshotting uninitialized/stale `dflash_kv_rings` (e.g., when spec=off, desynced, or
    // resumed from a non-DFlash prefix): temporarily mask `dflash_kv_rings` so `capture_leaf_ring_snapshot`
    // skips the 41 MiB DFlash2 copy and leaves `kDraftStateDFlash2` unset.
    Status capture_prompt_snapshot(uint32_t seq_id,
                                   const int32_t* token_ids,
                                   uint32_t prompt_len,
                                   bool draft_state_valid) override {
        SequenceKVState* slot = find(seq_id);
        if (slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "capture_prompt_snapshot: unknown seq_id");
        }
        const DeviceView saved_df = slot->dflash_kv_rings;
        if (!draft_state_valid) {
            slot->dflash_kv_rings = DeviceView{};
        }
        Status st = kv_.capture_prompt_snapshot(*slot, stream_, token_ids, prompt_len);
        if (!draft_state_valid) {
            slot->dflash_kv_rings = saved_df;
        }
        return st;
    }

    uint32_t pages_used() const noexcept override { return kv_.pages_used(); }
    uint32_t pages_total() const noexcept override { return kv_.pages_total(); }
    // Not yet virtual in the pinned armature; becomes `override` with the next submodule bump.
    uint32_t pages_free() const noexcept { return kv_.pages_free(); }
    uint64_t ssd_hits_total() const noexcept override { return kv_.ssd_hits_total(); }
    uint64_t ssd_read_bytes_total() const noexcept override { return kv_.ssd_read_bytes_total(); }
    double   ssd_read_seconds_total() const noexcept override { return kv_.ssd_read_seconds_total(); }

    SequenceKVState* find(uint32_t seq_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(seq_id);
        return (it == slots_.end()) ? nullptr : it->second;
    }

private:
    KVCacheManager& kv_;
    HipStream&      stream_;

    mutable std::mutex                             mu_;
    std::unordered_map<uint32_t, SequenceKVState*> slots_;
};

// Subset of magneto's `EngineConfig` the logical scheduler consumes.
armature::EngineConfig to_armature_cfg(const EngineConfig& c) {
    armature::EngineConfig a;
    a.model_path          = c.model_path;
    a.served_model_name   = c.served_model_name;
    a.max_model_len       = c.max_model_len;
    a.max_num_seqs        = c.max_num_seqs;
    a.prefill_chunk       = c.prefill_chunk;
    a.busy_chunk          = c.busy_chunk;
    a.kv_page_tokens      = c.kv_page_tokens;
    a.enable_prefix_cache = c.enable_prefix_cache;
    a.enable_ring_snapshots = c.enable_ring_snapshots;
    a.strict_rows_exact   = c.strict_rows_exact;
    a.device_id           = c.device_id;
    // The scheduler only distinguishes "spec on" (Prometheus `spec_enabled`) from "spec off".
    a.spec.mode = (c.spec.mode == SpecMode::Off) ? armature::SpecMode::Off : armature::SpecMode::SuffixOnly;
    return a;
}

// Magneto's `min_tokens = N` contract (what the samplers enforce by masking EOS while `generated < N`): the first N
// tokens are never stop tokens. armature tests the count that INCLUDES the candidate (`count < min_tokens`), which would
// let a custom stop id end the request as token N, so the logical scheduler is handed N + 1 and tasks get N back.
uint32_t to_sched_min_tokens(uint32_t n) noexcept { return (n > 0u && n < UINT32_MAX) ? n + 1u : n; }
uint32_t from_sched_min_tokens(uint32_t n) noexcept { return (n > 0u && n < UINT32_MAX) ? n - 1u : n; }

armature::cache::SchedulerHooks make_hooks(const EngineConfig& c) {
    // Packed profile + `kMinPrefillPassRows = 17` non-final-remainder guard, absolute grid of 1.
    armature::cache::SchedulerHooks h =
        armature::cache::SchedulerHooks::packed_deferred({}, kMinPrefillPassRows, 1u);
    h.ring_margin = kRingMargin;
    // Max rows a decode/verify step may write past the prompt (deferred prompt-snapshot trigger).
    h.next_verify_rows = (c.spec.mode == SpecMode::DFlash2Tree)
                             ? std::clamp<uint32_t>(c.spec.max_tree_rows, 8u, 16u)
                             : ((c.spec.mode == SpecMode::Off) ? 1u : 8u);
    return h;
}

} // namespace

struct ContinuousBatchScheduler::Impl {
    KvBackend                                 backend;
    armature::cache::ContinuousBatchScheduler sched;

    Impl(const EngineConfig& cfg, KVCacheManager& kv, HipStream& stream)
        : backend(kv, stream), sched(to_armature_cfg(cfg), backend, make_hooks(cfg)) {}
};

ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg,
                                                   KVCacheManager& kv_mgr,
                                                   HipStream& stream)
    : impl_(std::make_unique<Impl>(cfg, kv_mgr, stream)) {}

ContinuousBatchScheduler::~ContinuousBatchScheduler() = default;

void ContinuousBatchScheduler::set_eos_token_ids(std::vector<int32_t> ids) {
    impl_->sched.set_eos_token_ids(std::move(ids));
}

void ContinuousBatchScheduler::set_max_chunk_rows(uint32_t max_chunk_rows) noexcept {
    impl_->sched.set_max_chunk_rows(max_chunk_rows);
}

uint32_t ContinuousBatchScheduler::max_chunk_rows() const noexcept {
    return impl_->sched.max_chunk_rows();
}

Status ContinuousBatchScheduler::enqueue(GenerationRequest req, TokenCallback on_event) {
    req.sampling.min_tokens = to_sched_min_tokens(req.sampling.min_tokens);
    return impl_->sched.enqueue(std::move(req), std::move(on_event));
}

Status ContinuousBatchScheduler::schedule_next_step(SchedulerStepPlan* out_plan) {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "schedule_next_step: out_plan is null");
    }
    out_plan->prefill_tasks.clear();
    out_plan->decode_tasks.clear();

    armature::cache::SchedulerStepPlan plan;
    Status st = impl_->sched.schedule_next_step(&plan);
    if (!st.ok()) return st;

    out_plan->prefill_tasks.reserve(plan.prefill_tasks.size());
    for (const auto& a : plan.prefill_tasks) {
        PrefillTask pt{};
        pt.slot_id                   = a.slot_id;
        pt.seq_id                    = a.seq_id;
        pt.request_id                = a.request_id;
        pt.kv_slot                   = impl_->backend.find(a.seq_id);
        pt.token_ids                 = a.token_ids;
        pt.prompt_len                = a.prompt_len;
        pt.chunk_start               = a.chunk_start;
        pt.chunk_tokens              = a.chunk_tokens;
        pt.is_final_chunk            = a.is_final_chunk;
        pt.has_restored_dflash_state = a.has_restored_draft_state;
        out_plan->prefill_tasks.push_back(pt);
    }
    out_plan->decode_tasks.reserve(plan.decode_tasks.size());
    for (auto& a : plan.decode_tasks) {
        DecodeTask dt{};
        dt.slot_id    = a.slot_id;
        dt.seq_id     = a.seq_id;
        dt.request_id = a.request_id;
        dt.kv_slot    = impl_->backend.find(a.seq_id);
        dt.last_token = a.last_token;
        // The engines (`commit_open` / `truncate` / graph steps) own the live per-slot length; it equals the
        // scheduler's committed-row mirror (`a.pos0`) and is what the decode kernels must start from.
        dt.pos0       = (dt.kv_slot != nullptr) ? dt.kv_slot->seq_len : a.pos0;
        dt.sampling   = std::move(a.sampling);
        dt.sampling.min_tokens = from_sched_min_tokens(dt.sampling.min_tokens);
        out_plan->decode_tasks.push_back(std::move(dt));
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::complete_prefill_chunk(uint32_t slot_id,
                                                        uint32_t chunk_tokens,
                                                        int32_t first_sampled_token,
                                                        bool dflash_state_valid) {
    return impl_->sched.complete_prefill_chunk(slot_id, chunk_tokens, first_sampled_token, dflash_state_valid);
}

Status ContinuousBatchScheduler::commit_decode_tokens(uint32_t slot_id,
                                                      const int32_t* accepted_tokens,
                                                      uint32_t num_tokens,
                                                      uint32_t spec_proposed,
                                                      uint32_t spec_accepted,
                                                      bool from_suffix_automaton,
                                                      uint32_t ring_rows_written) {
    return impl_->sched.commit_decode_tokens(slot_id, accepted_tokens, num_tokens, spec_proposed,
                                             spec_accepted, from_suffix_automaton, ring_rows_written);
}

void ContinuousBatchScheduler::record_gpu_step_time(double step_seconds) noexcept {
    impl_->sched.record_gpu_step_time(step_seconds);
}

PrometheusSnapshot ContinuousBatchScheduler::metrics_snapshot() const {
    const armature::PrometheusSnapshot a = impl_->sched.metrics_snapshot();
    PrometheusSnapshot snap{};
    snap.requests_running         = a.requests_running;
    snap.requests_waiting         = a.requests_waiting;
    snap.prompt_tokens_total      = a.prompt_tokens_total;
    snap.generation_tokens_total  = a.generation_tokens_total;
    snap.prefix_cache_hits_total  = a.prefix_cache_hits_total;
    snap.prefix_cache_queries_tot = a.prefix_cache_queries_tot;
    snap.spec_enabled             = a.spec_enabled;
    snap.spec_draft_tokens_total  = a.spec_draft_tokens_total;
    snap.spec_accepted_total      = a.spec_accepted_total;
    snap.spec_drafts_total        = a.spec_drafts_total;
    snap.suffix_draft_tokens_tot  = a.suffix_draft_tokens_tot;
    snap.suffix_accepted_tot      = a.suffix_accepted_tot;
    snap.ssd_cache_hits_total     = a.ssd_cache_hits_total;
    snap.ssd_cache_read_bytes_tot = a.ssd_cache_read_bytes_tot;
    snap.ssd_cache_read_secs_tot  = a.ssd_cache_read_secs_tot;
    snap.kv_pages_used            = a.kv_pages_used;
    snap.kv_pages_total           = a.kv_pages_total;
    snap.gpu_step_seconds_sum     = a.gpu_step_seconds_sum;
    snap.gpu_step_count           = a.gpu_step_count;
    return snap;
}

std::vector<SlotStatus> ContinuousBatchScheduler::slots_status() const {
    return impl_->sched.slots_status();
}

uint32_t ContinuousBatchScheduler::num_running() const noexcept {
    return impl_->sched.num_running();
}

uint32_t ContinuousBatchScheduler::num_waiting() const noexcept {
    return impl_->sched.num_waiting();
}

bool ContinuousBatchScheduler::has_work() const noexcept {
    return impl_->sched.has_work();
}

} // namespace magneto::cache
