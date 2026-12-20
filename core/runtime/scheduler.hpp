#pragma once

// core/runtime/scheduler.hpp — Continuous Batching Scheduler (`max_batch=16`, `busy_chunk=2048`),
// Request Lifecycle State Machine, Prefix Match & Async SSD Prefetch Scheduling,
// and Live Prometheus / Slot Telemetry for `magneto-serve`.
//
// Thin adapter over `armature::cache::ContinuousBatchScheduler` (`SchedulerHooks::packed_deferred()` policy:
// whole-prompt packing + anti-starvation aging + balanced chunks + deferred prompt-boundary snapshot). The
// scheduling policy and request lifecycle live in third_party/armature; magneto only keeps the discrete-VRAM
// glue: a `SchedulerKVBackend` over `KVCacheManager` + `HipStream` (seq_id -> `SequenceKVState*`), and the
// magneto-typed `PrefillTask` / `DecodeTask` that carry `kv_slot` pointers for the GPU engines.

#include "magneto/engine.hpp"
#include "magneto/kv_cache.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace magneto::cache {

// Process-local atomic counters coordinating zero-solo-penalty burst coalescing between
// HTTP handlers (`openai_api.cpp`) / batch submitters and `InklingEngine::worker_loop`.
// Both counters are 0 on solo c=1 requests -> 0.00 ms added latency. (Forwarded to `armature::cache`.)
std::atomic<uint32_t>& global_inflight_burst_submits() noexcept;
std::atomic<uint32_t>& global_inflight_tokenizing() noexcept;
// Telemetry: number of HTTP submits that entered the burst-coalescing wait path (0 for solo c=1).
std::atomic<uint64_t>& global_burst_coalesce_waits() noexcept;

enum class SeqPhase : uint8_t {
    Idle       = 0,
    Waiting    = 1,
    Prefilling = 2,
    Decoding   = 3,
    Finished   = 4,
};

// Describes one prefill chunk scheduled for the current GPU step.
struct PrefillTask {
    uint32_t         slot_id        = 0;
    uint32_t         seq_id         = 0;
    uint64_t         request_id     = 0;
    SequenceKVState* kv_slot        = nullptr;
    const int32_t*   token_ids      = nullptr; // Full prompt token array
    uint32_t         prompt_len     = 0;
    uint32_t         chunk_start    = 0;       // Start token position (pos0)
    uint32_t         chunk_tokens   = 0;       // Number of tokens in this chunk (<= prefill_chunk / busy_chunk)
    bool             is_final_chunk = false;   // True when chunk_start + chunk_tokens == prompt_len
    bool             has_restored_dflash_state = false; // True when prefix cache restored DFlash2 KV rings
};

// Describes one active sequence scheduled for decode (or speculative verify) in the current GPU step.
struct DecodeTask {
    uint32_t         slot_id     = 0;
    uint32_t         seq_id      = 0;
    uint64_t         request_id  = 0;
    SequenceKVState* kv_slot     = nullptr;
    int32_t          last_token  = 0;
    uint32_t         pos0        = 0;
    SamplingParams   sampling{};
};

// Batch plan produced by `ContinuousBatchScheduler::schedule_next_step`.
struct SchedulerStepPlan {
    std::vector<PrefillTask> prefill_tasks;
    std::vector<DecodeTask>  decode_tasks;

    bool empty() const noexcept {
        return prefill_tasks.empty() && decode_tasks.empty();
    }
};

class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(const EngineConfig& cfg,
                             KVCacheManager& kv_mgr,
                             HipStream& stream);
    ~ContinuousBatchScheduler();

    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

    // End-of-sequence token ids for this architecture (`ITokenizer::eos_token_ids()`); core never assumes
    // any. Call once at startup, before `enqueue()`.
    void set_eos_token_ids(std::vector<int32_t> ids);

    // Override effective max prefill chunk rows (e.g., 4224 or VRAM-aware 2304 fallback from InklingGraph).
    void set_max_chunk_rows(uint32_t max_chunk_rows) noexcept;
    uint32_t max_chunk_rows() const noexcept;

    // Submit a new generation request into the waiting queue.
    Status enqueue(GenerationRequest req, TokenCallback on_event);

    // Admit waiting requests into free slots (running prefix cache lookup & SSD restore),
    // handle cancellations, and build the next continuous-batching step plan.
    Status schedule_next_step(SchedulerStepPlan* out_plan);

    // Record completion of a prefill chunk (`chunk_tokens` processed).
    // When `chunk_start + chunk_tokens == prompt_len`, schedules deferred prompt-boundary Ring Snapshot
    // (`dflash_state_valid` indicates whether `slot.dflash_kv_rings` holds a valid `[P-2048..P)` window).
    // If `first_sampled_token >= 0`, immediately emits token 1 and transitions to Decoding.
    Status complete_prefill_chunk(uint32_t slot_id,
                                  uint32_t chunk_tokens,
                                  int32_t first_sampled_token = -1,
                                  bool dflash_state_valid = true);

    // Record newly accepted decode/verify tokens (1..16 tokens) for `slot_id`,
    // streaming SSE events and releasing the slot when EOS/stop/max_tokens is reached.
    // `ring_rows_written` optionally supplies exact GPU ring rows written (`R_exec` / `plan.R` / `R_s`).
    Status commit_decode_tokens(uint32_t slot_id,
                                const int32_t* accepted_tokens,
                                uint32_t num_tokens,
                                uint32_t spec_proposed = 0,
                                uint32_t spec_accepted = 0,
                                bool from_suffix_automaton = false,
                                uint32_t ring_rows_written = 0);

    // Record GPU step execution time for Prometheus telemetry.
    void record_gpu_step_time(double step_seconds) noexcept;

    // Live snapshots for `GET /metrics` and `GET /slots`.
    PrometheusSnapshot      metrics_snapshot() const;
    std::vector<SlotStatus> slots_status() const;

    uint32_t num_running() const noexcept;
    uint32_t num_waiting() const noexcept;
    bool     has_work() const noexcept;

    // A waiting prompt skipped this many times by whole-prompt packing is scheduled first next pass.
    static constexpr uint32_t kMaxPrefillSkips = 2u;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace magneto::cache
