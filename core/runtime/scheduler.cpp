// core/runtime/scheduler.cpp — Continuous Batching Scheduler (`max_batch=16`, `busy_chunk=2048`),
// Request Lifecycle, Prefix Match & Async SSD Prefetch Scheduling, and Prometheus / Slots Telemetry.

#include "scheduler.hpp"

#include <algorithm>
#include <mutex>
#include <utility>

namespace magneto::cache {

namespace {

// Guard against snapshotting uninitialized/stale `dflash_kv_rings` (e.g., when spec=off,
// desynced, or resumed from a non-DFlash prefix): temporarily masks `dflash_kv_rings` so
// `capture_leaf_ring_snapshot` skips the 41 MiB DFlash2 copy and leaves `kDraftStateDFlash2` unset.
Status capture_prompt_snapshot_guarded(KVCacheManager& kv_mgr,
                                       SequenceKVState& slot,
                                       HipStream& stream,
                                       const int32_t* token_ids,
                                       uint32_t prompt_len,
                                       bool dflash_state_valid) {
    const DeviceView saved_df = slot.dflash_kv_rings;
    if (!dflash_state_valid) {
        slot.dflash_kv_rings = DeviceView{};
    }
    Status st = kv_mgr.capture_prompt_snapshot(slot, stream, token_ids, prompt_len);
    if (!dflash_state_valid) {
        slot.dflash_kv_rings = saved_df;
    }
    return st;
}

} // namespace

std::atomic<uint32_t>& global_inflight_burst_submits() noexcept {
    static std::atomic<uint32_t> counter{0u};
    return counter;
}

std::atomic<uint32_t>& global_inflight_tokenizing() noexcept {
    static std::atomic<uint32_t> counter{0u};
    return counter;
}

std::atomic<uint64_t>& global_burst_coalesce_waits() noexcept {
    static std::atomic<uint64_t> counter{0u};
    return counter;
}

void ContinuousBatchScheduler::set_eos_token_ids(std::vector<int32_t> ids) {
    std::lock_guard<std::mutex> lock(mu_);
    eos_token_ids_ = std::move(ids);
}

ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg,
                                                   KVCacheManager& kv_mgr,
                                                   HipStream& stream)
    : cfg_(cfg), kv_mgr_(kv_mgr), stream_(stream) {
    uint32_t max_seqs = std::max<uint32_t>(1u, cfg_.max_num_seqs);
    slots_.resize(max_seqs);
    prefill_order_.reserve(max_seqs);
    for (uint32_t i = 0; i < max_seqs; ++i) {
        slots_[i].slot_id = i;
    }
}

void ContinuousBatchScheduler::set_max_chunk_rows(uint32_t max_chunk_rows) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    max_chunk_rows_override_ = max_chunk_rows;
}

uint32_t ContinuousBatchScheduler::max_chunk_rows() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return (max_chunk_rows_override_ > 0u) ? max_chunk_rows_override_ : cfg_.prefill_chunk;
}

Status ContinuousBatchScheduler::enqueue(GenerationRequest req, TokenCallback on_event) {
    if (req.prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "enqueue: prompt_tokens cannot be empty");
    }
    if (req.prompt_tokens.size() > cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "enqueue: prompt_tokens exceeds max_model_len");
    }

    std::lock_guard<std::mutex> lock(mu_);
    waiting_queue_.push_back(WaitingEntry{std::move(req), std::move(on_event)});
    return Status::Ok();
}

Status ContinuousBatchScheduler::schedule_next_step(SchedulerStepPlan* out_plan) {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "schedule_next_step: out_plan is null");
    }
    out_plan->prefill_tasks.clear();
    out_plan->decode_tasks.clear();

    struct PendingCallback {
        TokenCallback    cb;
        TokenStreamEvent ev;
    };
    std::vector<PendingCallback> callbacks_to_fire;

    {
        std::lock_guard<std::mutex> lock(mu_);

        // 1. Check active slots for external cancellation
        for (auto& s : slots_) {
            if (!s.occupied) continue;
            if (s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_relaxed)) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Cancelled);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Cancelled;
                    ev.metrics       = m;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
            }
        }

        // 2. Admit waiting requests into free slots
        for (auto& s : slots_) {
            if (s.occupied) continue;
            while (!waiting_queue_.empty()) {
                WaitingEntry we = std::move(waiting_queue_.front());
                waiting_queue_.pop_front();

                if (we.req.cancel_flag && we.req.cancel_flag->load(std::memory_order_relaxed)) {
                    if (we.on_event) {
                        TokenStreamEvent ev{};
                        ev.finish_reason = FinishReason::Cancelled;
                        callbacks_to_fire.push_back(PendingCallback{std::move(we.on_event), std::move(ev)});
                    }
                    continue;
                }

                uint32_t seq_id = next_seq_id_++;
                SequenceKVState* kv_slot = nullptr;
                Status st = kv_mgr_.acquire_slot(seq_id, &kv_slot);
                if (!st.ok()) {
                    waiting_queue_.push_front(std::move(we));
                    break;
                }

                uint32_t prompt_len = static_cast<uint32_t>(we.req.prompt_tokens.size());
                PrefixMatch match{};
                if (cfg_.enable_prefix_cache) {
                    prefix_cache_queries_tot_.fetch_add(1, std::memory_order_relaxed);
                    Status lst = kv_mgr_.lookup_and_restore(
                        *kv_slot, stream_, we.req.prompt_tokens.data(), prompt_len, &match);
                    if (lst.ok() && match.matched_tokens > 0) {
                        prefix_cache_hits_total_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        match = PrefixMatch{};
                        kv_slot->seq_len = 0;
                    }
                }

                s.occupied       = true;
                s.phase          = SeqPhase::Prefilling;
                s.seq_id         = seq_id;
                s.req            = std::move(we.req);
                s.on_event       = std::move(we.on_event);
                s.kv_slot                    = kv_slot;
                s.prefill_cursor             = match.matched_tokens;
                s.last_token                 = s.req.prompt_tokens.back();
                s.has_restored_dflash_state  = match.has_draft_state;
                s.dflash_state_valid         = false;
                s.pending_snapshot           = false;
                s.decode_steps_since_prefill = 0u;
                s.max_ring_offset            = 0u;
                s.prefill_skips              = 0u;
                s.generated_tokens.clear();
                s.metrics                   = RequestMetrics{};
                s.metrics.prompt_tokens     = prompt_len;
                s.metrics.cached_tokens     = match.matched_tokens;
                s.metrics.ssd_load_ms       = match.ssd_load_ms;
                s.metrics.ssd_read_bytes    = match.ssd_read_bytes;
                s.t_admit                   = std::chrono::steady_clock::now();
                s.t_prefill_done            = s.t_admit;

                prompt_tokens_total_.fetch_add(prompt_len, std::memory_order_relaxed);
                break;
            }
        }

        // 3. Schedule active decode tasks
        for (auto& s : slots_) {
            if (!s.occupied || s.phase != SeqPhase::Decoding) continue;

            if (s.req.sampling.max_tokens == 0) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Length);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Length;
                    ev.metrics       = m;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
                continue;
            }

            Status cap_st = kv_mgr_.ensure_capacity(*s.kv_slot, stream_, s.kv_slot->seq_len + 1u);
            if (!cap_st.ok()) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Error, cap_st.message);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Error;
                    ev.metrics       = m;
                    ev.error_message = cap_st.message;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
                continue;
            }

            DecodeTask dt{};
            dt.slot_id    = s.slot_id;
            dt.seq_id     = s.seq_id;
            dt.request_id = s.req.request_id;
            dt.kv_slot    = s.kv_slot;
            dt.last_token = s.last_token;
            dt.pos0       = s.kv_slot->seq_len;
            dt.sampling   = s.req.sampling;
            out_plan->decode_tasks.push_back(dt);
        }

        // 4. Schedule chunked prefill tasks (with small-tail absorption & balanced even splitting).
        // Under `--strict-rows-exact`, keep chunk sizes invariant to peer decode state so concurrent
        // parity checks never split the same prompt differently between `plain` and `spec` passes.
        const bool     is_busy = !out_plan->decode_tasks.empty() && !cfg_.strict_rows_exact;
        const uint32_t eff_prefill_chunk =
            std::max<uint32_t>(1u, (max_chunk_rows_override_ > 0u) ? max_chunk_rows_override_ : cfg_.prefill_chunk);
        const uint32_t eff_busy_chunk =
            std::max<uint32_t>(1u, std::min<uint32_t>(cfg_.busy_chunk, eff_prefill_chunk));

        uint32_t waiting_prefills         = 0u;
        uint64_t total_remaining_prefill  = 0ULL;
        uint32_t first_waiting_prompt_len = 0u;
        for (const auto& s : slots_) {
            if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;
            const uint32_t plen = static_cast<uint32_t>(s.req.prompt_tokens.size());
            const uint32_t rem  = (plen > s.prefill_cursor) ? (plen - s.prefill_cursor) : 0u;
            if (rem > 0u) {
                if (waiting_prefills == 0u) first_waiting_prompt_len = plen;
                ++waiting_prefills;
                total_remaining_prefill += rem;
            }
        }

        // Phase 6 Fix A (eliminates `busy_chunk=2048` fracturing on `c=4`/`c=16` bursts):
        //   - When `waiting_prefills >= 2` (packed burst!) OR `total_remaining_prefill <= eff_prefill_chunk`
        //     (fits in one full pass), keep full `eff_prefill_chunk` (`4224`) and pack WHOLE prompts
        //     greedily without splintering any prompt across chunks just to fill remaining budget.
        //     `16 x 1035` always runs in 4 clean passes of `4 x 1035 = 4140` (`DP=2`: 2 passes of `4140`)!
        //   - Throttle down to `eff_busy_chunk` ONLY when a single giant prompt (`prompt_len > eff_prefill_chunk`
        //     and `rem > eff_busy_chunk`) arrives alongside interactive decodes, and balance chunks evenly
        //     so zero tiny `<256`-tok tails occur!
        const bool single_giant_busy =
            is_busy && (waiting_prefills == 1u) &&
            (first_waiting_prompt_len > eff_prefill_chunk) &&
            (total_remaining_prefill > eff_busy_chunk);
        const uint32_t max_chunk_per_slot = single_giant_busy ? eff_busy_chunk : eff_prefill_chunk;
        const bool     enforce_budget     = is_busy;
        uint32_t       remaining_budget   = enforce_budget ? max_chunk_per_slot : UINT32_MAX;

        // Anti-starvation aging: a prompt skipped `kMaxPrefillSkips` times by whole-prompt packing goes
        // FIRST in this pass (oldest admit wins), so it can never starve behind a stream of small arrivals.
        prefill_order_.clear();
        int32_t aged_idx = -1;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& s = slots_[i];
            if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;
            if (s.prefill_skips >= kMaxPrefillSkips &&
                (aged_idx < 0 || s.t_admit < slots_[static_cast<size_t>(aged_idx)].t_admit)) {
                aged_idx = static_cast<int32_t>(i);
            }
        }
        if (aged_idx >= 0) prefill_order_.push_back(static_cast<uint32_t>(aged_idx));
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (static_cast<int32_t>(i) != aged_idx) prefill_order_.push_back(static_cast<uint32_t>(i));
        }

        for (const uint32_t si : prefill_order_) {
            auto& s = slots_[si];
            if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;
            if (enforce_budget && remaining_budget == 0u) {
                const uint32_t plen_skip = static_cast<uint32_t>(s.req.prompt_tokens.size());
                if (plen_skip > s.prefill_cursor) ++s.prefill_skips;
                continue;
            }

            uint32_t prompt_len = static_cast<uint32_t>(s.req.prompt_tokens.size());
            uint32_t rem = (prompt_len > s.prefill_cursor) ? (prompt_len - s.prefill_cursor) : 0u;
            if (rem == 0) continue;

            // Never splinter a prompt across two chunks just to top off remaining step budget once
            // at least one prefill task is already packed into this step!
            if (enforce_budget && !out_plan->prefill_tasks.empty() && rem > remaining_budget) {
                ++s.prefill_skips;
                continue;
            }
            s.prefill_skips = 0u;

            const uint32_t cap = std::min<uint32_t>(max_chunk_per_slot, remaining_budget);
            uint32_t chunk = rem;
            if (rem > cap) {
                if (cap >= 256u) {
                    // Evenly balance multi-chunk prefills across the minimal number of passes
                    // (e.g., 16426 @ 4224 -> 4107/4107/4106/4106; 5000 @ busy 2048 -> 1667/1667/1666;
                    // zero tiny `<256`-tok tail cliff!).
                    const uint32_t n_chunks = (rem + cap - 1u) / cap;
                    chunk = (rem + n_chunks - 1u) / n_chunks;
                } else {
                    chunk = cap;
                }
            }
            // Ensure we don't leave a remainder in [1, kMinPrefillPassRows - 1] on non-final chunk
            if (rem > chunk && (rem - chunk) < kMinPrefillPassRows) {
                if (chunk > kMinPrefillPassRows) {
                    uint32_t adjust = kMinPrefillPassRows - (rem - chunk);
                    if (chunk > adjust) chunk -= adjust;
                }
            }

            Status cap_st = kv_mgr_.ensure_capacity(*s.kv_slot, stream_, s.prefill_cursor + chunk);
            if (!cap_st.ok()) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Error, cap_st.message);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Error;
                    ev.metrics       = m;
                    ev.error_message = cap_st.message;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
                continue;
            }

            PrefillTask pt{};
            pt.slot_id                   = s.slot_id;
            pt.seq_id                    = s.seq_id;
            pt.request_id                = s.req.request_id;
            pt.kv_slot                   = s.kv_slot;
            pt.token_ids                 = s.req.prompt_tokens.data();
            pt.prompt_len                = prompt_len;
            pt.chunk_start               = s.prefill_cursor;
            pt.chunk_tokens              = chunk;
            pt.is_final_chunk            = ((s.prefill_cursor + chunk) == prompt_len);
            pt.has_restored_dflash_state = s.has_restored_dflash_state;
            out_plan->prefill_tasks.push_back(pt);

            if (enforce_budget) {
                remaining_budget = (remaining_budget >= chunk)
                                       ? (remaining_budget - chunk)
                                       : 0u;
            }
        }
    }

    for (auto& pc : callbacks_to_fire) {
        pc.cb(pc.ev);
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::complete_prefill_chunk(uint32_t slot_id,
                                                        uint32_t chunk_tokens,
                                                        int32_t first_sampled_token,
                                                        bool dflash_state_valid) {
    bool finished_prefill = false;
    TokenCallback zero_max_cb;
    TokenStreamEvent zero_max_ev{};

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (slot_id >= slots_.size() || !slots_[slot_id].occupied ||
            slots_[slot_id].phase != SeqPhase::Prefilling) {
            return Status::Err(ErrorCode::InvalidArgument, "complete_prefill_chunk: slot not prefilling");
        }

        ActiveSlot& s = slots_[slot_id];
        uint32_t prompt_len = static_cast<uint32_t>(s.req.prompt_tokens.size());
        s.prefill_cursor = std::min(prompt_len, s.prefill_cursor + chunk_tokens);
        s.kv_slot->seq_len = s.prefill_cursor;

        if (s.prefill_cursor >= prompt_len) {
            s.t_prefill_done = std::chrono::steady_clock::now();
            s.metrics.prompt_ms = std::chrono::duration<double, std::milli>(
                s.t_prefill_done - s.t_admit).count();

            // Defer prompt-boundary Ring Snapshot past Decode Step 1+ (removing +21..31 ms from
            // chat TTFT while `kRingMargin = 16` keeps `[prompt_len - 1024 .. prompt_len)` intact;
            // short `max_tokens <= 2` / early-EOS requests still capture before `release_slot`!).
            s.dflash_state_valid         = dflash_state_valid;
            s.pending_snapshot           = cfg_.enable_prefix_cache;
            s.decode_steps_since_prefill = 0u;
            s.max_ring_offset            = 0u;

            s.phase = SeqPhase::Decoding;
            finished_prefill = true;

            if (s.req.sampling.max_tokens == 0) {
                zero_max_cb = std::move(s.on_event);
                zero_max_ev.finish_reason = FinishReason::Length;
                zero_max_ev.metrics = s.metrics;
                finish_slot_locked(s, FinishReason::Length);
            }
        }
    }

    if (zero_max_cb) {
        zero_max_cb(zero_max_ev);
        return Status::Ok();
    }

    if (finished_prefill && first_sampled_token >= 0) {
        return commit_decode_tokens(slot_id, &first_sampled_token, 1);
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::commit_decode_tokens(uint32_t slot_id,
                                                      const int32_t* accepted_tokens,
                                                      uint32_t num_tokens,
                                                      uint32_t spec_proposed,
                                                      uint32_t spec_accepted,
                                                      bool from_suffix_automaton,
                                                      uint32_t ring_rows_written) {
    if (accepted_tokens == nullptr || num_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "commit_decode_tokens: empty token burst");
    }

    TokenCallback cb_to_call;
    TokenStreamEvent ev{};
    SequenceKVState* deferred_snap_slot         = nullptr;
    const int32_t*   deferred_snap_tokens       = nullptr;
    uint32_t         deferred_snap_len          = 0u;
    bool             deferred_snap_dflash_valid = false;

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (slot_id >= slots_.size() || !slots_[slot_id].occupied ||
            slots_[slot_id].phase != SeqPhase::Decoding) {
            return Status::Err(ErrorCode::InvalidArgument, "commit_decode_tokens: slot not decoding");
        }

        ActiveSlot& s = slots_[slot_id];
        const uint32_t prev_completion_tokens = s.metrics.completion_tokens;

        if (spec_proposed > 0) {
            s.metrics.spec_proposed += spec_proposed;
            s.metrics.spec_accepted += spec_accepted;
            s.metrics.spec_steps    += 1;

            spec_draft_tokens_total_.fetch_add(spec_proposed, std::memory_order_relaxed);
            spec_accepted_total_.fetch_add(spec_accepted, std::memory_order_relaxed);
            spec_drafts_total_.fetch_add(1, std::memory_order_relaxed);
            if (from_suffix_automaton) {
                suffix_draft_tokens_tot_.fetch_add(spec_proposed, std::memory_order_relaxed);
                suffix_accepted_tot_.fetch_add(spec_accepted, std::memory_order_relaxed);
            }
        }

        FinishReason finish = FinishReason::None;
        for (uint32_t i = 0; i < num_tokens; ++i) {
            int32_t tok = accepted_tokens[i];
            uint32_t next_gen_len = s.metrics.completion_tokens + 1u;

            if (is_stop_token(s.req.sampling, tok, next_gen_len)) {
                s.generated_tokens.push_back(tok);
                s.last_token = tok;
                s.metrics.completion_tokens = next_gen_len;
                ev.token_ids.push_back(tok);
                generation_tokens_total_.fetch_add(1, std::memory_order_relaxed);
                finish = FinishReason::Stop;
                break;
            }

            s.generated_tokens.push_back(tok);
            s.last_token = tok;
            s.metrics.completion_tokens = next_gen_len;
            ev.token_ids.push_back(tok);
            generation_tokens_total_.fetch_add(1, std::memory_order_relaxed);

            if (s.metrics.completion_tokens >= s.req.sampling.max_tokens) {
                finish = FinishReason::Length;
                break;
            }
            if ((s.metrics.prompt_tokens + s.metrics.completion_tokens) >= cfg_.max_model_len) {
                finish = FinishReason::Length;
                break;
            }
        }

        // Track KV ring margin consumption across decode/verify steps so deferred prompt snapshot
        // ALWAYS runs strictly within `kRingMargin = 16` after visible tokens are emitted.
        if (prev_completion_tokens >= 1u) {
            const uint32_t prev_kv_len = s.metrics.prompt_tokens + (prev_completion_tokens - 1u);
            s.decode_steps_since_prefill += 1u;
            uint32_t step_ring_rows = num_tokens;
            if (ring_rows_written > 0u) {
                step_ring_rows = std::max<uint32_t>(ring_rows_written, num_tokens);
            } else if (spec_proposed > 0u) {
                step_ring_rows = spec_proposed + 1u;
            }
            const uint32_t prev_off =
                (prev_kv_len >= s.metrics.prompt_tokens) ? (prev_kv_len - s.metrics.prompt_tokens) : 0u;
            s.max_ring_offset = std::max<uint32_t>(s.max_ring_offset, prev_off + step_ring_rows);
        }

        // The most recently sampled completion token (`s.last_token`) has been emitted to the
        // client but NOT forwarded into KV yet; tokens `[0 .. P + completion_tokens - 2]` are in KV.
        uint32_t expected_kv_len = s.metrics.prompt_tokens +
            ((s.metrics.completion_tokens > 0u) ? (s.metrics.completion_tokens - 1u) : 0u);
        if (s.kv_slot != nullptr && s.kv_slot->seq_len < expected_kv_len) {
            s.kv_slot->seq_len = expected_kv_len;
        }

        auto now = std::chrono::steady_clock::now();
        s.metrics.decode_ms = std::chrono::duration<double, std::milli>(
            now - s.t_prefill_done).count();

        ev.finish_reason = finish;
        cb_to_call       = s.on_event;

        if (finish != FinishReason::None) {
            ev.metrics = s.metrics;
            cb_to_call = std::move(s.on_event);
            finish_slot_locked(s, finish);
        } else if (s.pending_snapshot && prev_completion_tokens >= 1u &&
                   s.kv_slot != nullptr && !s.req.prompt_tokens.empty()) {
            const uint32_t committed_after_prompt =
                (expected_kv_len > s.metrics.prompt_tokens)
                    ? (expected_kv_len - s.metrics.prompt_tokens)
                    : 0u;
            const uint32_t next_max_r =
                (cfg_.spec.mode == SpecMode::DFlash2Tree)
                    ? std::clamp<uint32_t>(cfg_.spec.max_tree_rows, 8u, 16u)
                    : ((cfg_.spec.mode == SpecMode::Off) ? 1u : 8u);
            const bool trigger_deferred =
                (s.decode_steps_since_prefill >= 3u) ||
                (s.max_ring_offset >= 8u) ||
                ((committed_after_prompt + next_max_r) > kRingMargin);
            if (trigger_deferred) {
                s.pending_snapshot = false;
                if (s.max_ring_offset <= kRingMargin) {
                    deferred_snap_slot         = s.kv_slot;
                    deferred_snap_tokens       = s.req.prompt_tokens.data();
                    deferred_snap_len          = s.metrics.prompt_tokens;
                    deferred_snap_dflash_valid = s.dflash_state_valid;
                }
            }
        }
    }

    // Deliver tokens to client FIRST (zero snapshot stall on TTFT!), then run deferred capture.
    if (cb_to_call) {
        cb_to_call(ev);
    }
    if (deferred_snap_slot != nullptr && deferred_snap_tokens != nullptr && deferred_snap_len > 0u) {
        (void)capture_prompt_snapshot_guarded(
            kv_mgr_, *deferred_snap_slot, stream_, deferred_snap_tokens, deferred_snap_len,
            deferred_snap_dflash_valid);
    }
    return Status::Ok();
}

void ContinuousBatchScheduler::record_gpu_step_time(double step_seconds) noexcept {
    if (step_seconds > 0.0) {
        uint64_t ns = static_cast<uint64_t>(step_seconds * 1e9);
        gpu_step_ns_sum_.fetch_add(ns, std::memory_order_relaxed);
    }
    gpu_step_count_.fetch_add(1, std::memory_order_relaxed);
}

PrometheusSnapshot ContinuousBatchScheduler::metrics_snapshot() const {
    PrometheusSnapshot snap{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        uint64_t running = 0;
        for (const auto& s : slots_) {
            if (s.occupied) ++running;
        }
        snap.requests_running = running;
        snap.requests_waiting = static_cast<uint64_t>(waiting_queue_.size());
    }

    snap.prompt_tokens_total      = prompt_tokens_total_.load(std::memory_order_relaxed);
    snap.generation_tokens_total  = generation_tokens_total_.load(std::memory_order_relaxed);
    snap.prefix_cache_hits_total  = prefix_cache_hits_total_.load(std::memory_order_relaxed);
    snap.prefix_cache_queries_tot = prefix_cache_queries_tot_.load(std::memory_order_relaxed);

    snap.spec_enabled             = (cfg_.spec.mode != SpecMode::Off);
    snap.spec_draft_tokens_total  = spec_draft_tokens_total_.load(std::memory_order_relaxed);
    snap.spec_accepted_total      = spec_accepted_total_.load(std::memory_order_relaxed);
    snap.spec_drafts_total        = spec_drafts_total_.load(std::memory_order_relaxed);

    snap.suffix_draft_tokens_tot  = suffix_draft_tokens_tot_.load(std::memory_order_relaxed);
    snap.suffix_accepted_tot      = suffix_accepted_tot_.load(std::memory_order_relaxed);

    snap.ssd_cache_hits_total     = kv_mgr_.ssd_hits_total();
    snap.ssd_cache_read_bytes_tot = kv_mgr_.ssd_read_bytes_total();
    snap.ssd_cache_read_secs_tot  = kv_mgr_.ssd_read_seconds_total();
    snap.kv_pages_used            = kv_mgr_.pages_used();
    snap.kv_pages_total           = kv_mgr_.pages_total();
    snap.gpu_step_seconds_sum     = static_cast<double>(gpu_step_ns_sum_.load(std::memory_order_relaxed)) * 1e-9;
    snap.gpu_step_count           = gpu_step_count_.load(std::memory_order_relaxed);
    return snap;
}

std::vector<SlotStatus> ContinuousBatchScheduler::slots_status() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<SlotStatus> out;
    out.reserve(slots_.size());
    for (const auto& s : slots_) {
        SlotStatus st{};
        st.id             = s.slot_id;
        st.is_processing  = s.occupied;
        st.n_ctx          = cfg_.max_model_len;
        st.prompt_tokens  = s.occupied ? s.metrics.prompt_tokens : 0u;
        st.cached_tokens  = s.occupied ? s.metrics.cached_tokens : 0u;
        st.decoded_tokens = s.occupied ? s.metrics.completion_tokens : 0u;
        out.push_back(st);
    }
    return out;
}

uint32_t ContinuousBatchScheduler::num_running() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t cnt = 0;
    for (const auto& s : slots_) {
        if (s.occupied) ++cnt;
    }
    return cnt;
}

uint32_t ContinuousBatchScheduler::num_waiting() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(waiting_queue_.size());
}

bool ContinuousBatchScheduler::has_work() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!waiting_queue_.empty()) return true;
    for (const auto& s : slots_) {
        if (s.occupied) return true;
    }
    return false;
}

bool ContinuousBatchScheduler::is_stop_token(const SamplingParams& sp,
                                             int32_t tok,
                                             uint32_t cur_gen_len) const noexcept {
    if (sp.ignore_eos || cur_gen_len < sp.min_tokens) {
        return false;
    }
    for (int32_t eos : eos_token_ids_) {
        if (tok == eos) return true;
    }
    for (int32_t stop_id : sp.stop_token_ids) {
        if (tok == stop_id) return true;
    }
    return false;
}

void ContinuousBatchScheduler::finish_slot_locked(ActiveSlot& s,
                                                  FinishReason reason,
                                                  const std::string& err_msg) {
    (void)err_msg;
    // Preserve 100% prefix-cache integrity on short requests (`max_tokens = 0..2`, early EOS):
    // capture deferred prompt snapshot BEFORE releasing the KV slot!
    if (s.pending_snapshot &&
        reason != FinishReason::Cancelled &&
        reason != FinishReason::Error &&
        s.kv_slot != nullptr &&
        !s.req.prompt_tokens.empty() &&
        s.max_ring_offset <= kRingMargin) {
        (void)capture_prompt_snapshot_guarded(
            kv_mgr_, *s.kv_slot, stream_, s.req.prompt_tokens.data(),
            static_cast<uint32_t>(s.req.prompt_tokens.size()),
            s.dflash_state_valid);
    }
    if (s.seq_id != 0) {
        kv_mgr_.release_slot(s.seq_id);
    }
    s.occupied                   = false;
    s.phase                      = SeqPhase::Idle;
    s.seq_id                     = 0;
    s.kv_slot                    = nullptr;
    s.prefill_cursor             = 0;
    s.last_token                 = 0;
    s.has_restored_dflash_state  = false;
    s.dflash_state_valid         = false;
    s.pending_snapshot           = false;
    s.decode_steps_since_prefill = 0u;
    s.max_ring_offset            = 0u;
    s.generated_tokens.clear();
    s.on_event                   = nullptr;
}

} // namespace magneto::cache
