// models/inkling2/src/engine.cpp — Top-level `InklingEngine` and `Engine::create` connecting
// `HipDevice`, `DynamoWeightsVram`, `DeviceArena`, `KVCacheManager`, `KernelRegistry`,
// `InklingGraph`, `ContinuousBatchScheduler`, `SuffixAutomaton`, optional `JsonSchemaGrammar`,
// and live `PrometheusSnapshot` / `SlotStatus` / `ServerInfo` telemetry.

#include "dflash_drafter.hpp"
#include "inkling_graph.hpp"
#include "inkling_lifecycle.hpp"
#include "inkling_safety_helpers.hpp"
#include "magneto/engine.hpp"
#include "magneto/tokenizer.hpp"
#include "inkling2/constants.hpp"
#include "inkling2/register_model.hpp"

#include "../../../core/cache/cache_internal.hpp"
#include "../../../core/runtime/scheduler.hpp"
#include "../../../core/runtime/suffix_automaton.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto {
using namespace magneto::inkling2;

// ============================================================================
// Phase 6 Adaptive Batched DFlash2 Break-Even Gate (`B >= 2`)
// ============================================================================
float BatchDFlashGate::break_even_threshold(uint32_t batch_size) noexcept {
    if (const char* env = std::getenv("MAGNETO_BATCH_DFLASH_MIN_ACCEPT");
        env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const float v = std::strtof(env, &endp);
        if (endp != env && *endp == '\0' && std::isfinite(v) && v >= 1.0f && v <= 8.0f) {
            return v;
        }
    }
    if (batch_size <= 4u) return 1.45f;
    if (batch_size <= 8u) return 1.70f;
    return 1.95f;
}

bool BatchDFlashGate::resolve_auto_enabled(uint32_t batch_dflash_max_b) noexcept {
    if (batch_dflash_max_b <= 1u) return false;
    if (const char* env = std::getenv("MAGNETO_BATCH_DFLASH_AUTO");
        env != nullptr && env[0] != '\0') {
        return env[0] != '0';
    }
    return true;
}

bool BatchDFlashGate::should_draft(uint32_t batch_size) noexcept {
    if (batch_size <= 1u) return true;
    if (last_batch_size != 0u &&
        ((last_batch_size <= 4u) != (batch_size <= 4u) ||
         (last_batch_size <= 8u) != (batch_size <= 8u))) {
        reset();
    }
    last_batch_size = batch_size;
    if (cooldown_rem > 0u) {
        --cooldown_rem;
        if (cooldown_rem == 0u) {
            probe_rem = kProbeSteps;
        }
        return false;
    }
    return true;
}

void BatchDFlashGate::record_step(uint32_t batch_size, float mean_emitted_per_slot) noexcept {
    if (batch_size <= 1u || !std::isfinite(mean_emitted_per_slot) || mean_emitted_per_slot < 1.0f) {
        return;
    }
    constexpr float kAlpha = 0.40f; // ~4-step EMA window
    if (active_steps == 0u) {
        ema_accept_len = mean_emitted_per_slot;
    } else if (probe_rem > 0u) {
        ema_accept_len = 0.40f * ema_accept_len + 0.60f * mean_emitted_per_slot;
    } else {
        ema_accept_len = (1.0f - kAlpha) * ema_accept_len + kAlpha * mean_emitted_per_slot;
    }
    ++active_steps;
    if (probe_rem > 0u) {
        --probe_rem;
        if (probe_rem == 0u && ema_accept_len < break_even_threshold(batch_size)) {
            cooldown_rem = kCooldownSteps;
        }
        return;
    }
    if (active_steps >= kMinWarmupSteps && ema_accept_len < break_even_threshold(batch_size)) {
        cooldown_rem = kCooldownSteps;
    }
}

void BatchDFlashGate::reset() noexcept {
    ema_accept_len  = 2.5f;
    active_steps    = 0u;
    cooldown_rem    = 0u;
    probe_rem       = 0u;
    last_batch_size = 0u;
}

// ============================================================================
// InklingEngine Implementation
// ============================================================================
namespace {

bool is_valid_dflash_dir(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    if (p.empty()) return false;
    if (std::filesystem::is_regular_file(p, ec)) {
        return p.extension() == ".fitq";
    }
    if (std::filesystem::exists(p / "config.json", ec) &&
        std::filesystem::exists(p / "model.safetensors", ec)) {
        return true;
    }
    if (std::filesystem::is_directory(p, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".fitq") {
                return true;
            }
        }
    }
    return false;
}

std::string resolve_dflash_model_dir(const EngineConfig& cfg) {
    if (!cfg.dflash_model_dir.empty()) {
        return cfg.dflash_model_dir;
    }
    const bool wants_dflash =
        (cfg.spec.mode == SpecMode::DFlash2 ||
         cfg.spec.mode == SpecMode::DFlash2Tree ||
         cfg.spec.mode == SpecMode::Cascade);
    if (!wants_dflash) {
        return {};
    }
    if (const char* env = std::getenv("MAGNETO_DFLASH_DIR"); env != nullptr && env[0] != '\0') {
        if (is_valid_dflash_dir(env)) return std::string(env);
    }
    if (!cfg.model_path.empty()) {
        const auto sib = std::filesystem::path(cfg.model_path).parent_path() / "dflash2-nvfp4-qat";
        if (is_valid_dflash_dir(sib)) return sib.string();
    }
    static constexpr const char* kDefaults[] = {
        "/models/magneto/weights/dflash2-nvfp4-qat",
        "/data/models/magneto/weights/dflash2-nvfp4-qat",
        "weights/dflash2-nvfp4-qat",
    };
    for (const char* c : kDefaults) {
        if (is_valid_dflash_dir(c)) return std::string(c);
    }
    return {};
}

class InklingEngine final : public Engine {
public:
    struct OwnedDeps {
        std::unique_ptr<HipDevice>         device;
        std::unique_ptr<DeviceArena>       arena;
        std::unique_ptr<DynamoWeightsVram> weights;
        std::unique_ptr<KVCacheManager>    kv_mgr;
        std::unique_ptr<KernelRegistry>    kernels;
        std::unique_ptr<DFlash2Drafter>    dflash;
        std::unique_ptr<Ep2PeerContext>    ep2_peer;
        std::unique_ptr<Tokenizer>         tokenizer;
    };

    InklingEngine(EngineConfig cfg, OwnedDeps deps)
        : cfg_(std::move(cfg)),
          deps_(std::move(deps)),
          runtime_spec_enabled_(cfg_.spec.mode != SpecMode::Off) {}

    ~InklingEngine() override {
        stop();
    }

    Status init() {
        // Wire discrete-VRAM GPU ring snapshot unroll/reroll hooks into KVCacheManager.
        wire_kv_ring_transfer_hooks(*deps_.kv_mgr, *deps_.kernels);

        graph_ = std::make_unique<InklingGraph>(
            cfg_, *deps_.weights, *deps_.device,
            deps_.device->compute_stream(), *deps_.kernels,
            *deps_.kv_mgr, *deps_.arena);
        Status st = graph_->init();
        if (!st.ok()) return st;

        if (deps_.ep2_peer) {
            graph_->attach_ep2_peer(deps_.ep2_peer.get());
        }

        if (deps_.dflash && deps_.dflash->is_ready()) {
            st = graph_->attach_dflash(deps_.dflash.get());
            if (!st.ok()) return st;
            graph_->set_dflash_ingest_enabled(runtime_spec_enabled_.load(std::memory_order_relaxed));
        }

        scheduler_ = std::make_unique<cache::ContinuousBatchScheduler>(
            cfg_, *deps_.kv_mgr, deps_.device->compute_stream());
        scheduler_->set_max_chunk_rows(graph_->max_chunk_rows());
        scheduler_->set_eos_token_ids({kTokEos});
        batch_dflash_max_b_ = InklingGraph::resolve_batch_dflash_max_b();
        batch_dflash_auto_  = BatchDFlashGate::resolve_auto_enabled(batch_dflash_max_b_);

        // Pre-reserve reusable hot-path worker vectors (zero runtime heap churn in serving!).
        packed_items_.reserve(InklingGraph::kMaxBatchDecode);
        valid_deferred_df_.reserve(InklingGraph::kMaxBatchDecode);
        dflash_batch_items_.reserve(InklingGraph::kMaxBatchDecode);
        batch_decode_items_.reserve(InklingGraph::kMaxBatchDecode);
        batch_decode_indices_.reserve(InklingGraph::kMaxBatchDecode);

        // Pre-warm HipGraphCache for slot 0 (`Decode` R=1 + `VerifyChain` R=2..8 across Split-K
        // buckets) so c=1 DFlash2 achieves >= 96-100% HipGraph hit rate from Token 1 with 0 cold
        // capture stalls! Captures do not execute kernels; temp slot 0 is cleanly released after.
        if (cfg_.use_hip_graphs && graph_->hip_graphs_enabled()) {
            constexpr uint32_t kPrewarmSeqId = 0x7FFFFFFEu;
            SequenceKVState* pre_slot = nullptr;
            if (deps_.kv_mgr->acquire_slot(kPrewarmSeqId, &pre_slot).ok() && pre_slot != nullptr) {
                if (deps_.kv_mgr->ensure_capacity(*pre_slot, deps_.device->compute_stream(), 1u).ok()) {
                    const bool want_verify =
                        runtime_spec_enabled_.load(std::memory_order_relaxed) &&
                        deps_.dflash != nullptr && deps_.dflash->is_ready() &&
                        (cfg_.spec.mode == SpecMode::DFlash2 ||
                         cfg_.spec.mode == SpecMode::DFlash2Tree ||
                         cfg_.spec.mode == SpecMode::Cascade);
                    (void)graph_->prewarm_decode_graphs(*pre_slot, want_verify);
                }
                deps_.kv_mgr->release_slot(kPrewarmSeqId);
            }
        }

        const uint32_t max_seqs = std::max<uint32_t>(1u, cfg_.max_num_seqs);
        sidecars_.resize(max_seqs);
        const size_t grammar_words = (kVocabSizeReal + 31u) / 32u;
        const std::array<int32_t, 1> eos_stop_ids{kTokEos};
        for (auto& sc : sidecars_) {
            sc.suffix = create_suffix_automaton_with_stop(
                cfg_.spec.suffix_min_ngram,
                cfg_.spec.suffix_confident_match,
                cfg_.spec.suffix_max_k,
                cfg_.spec.suffix_cooldown_steps,
                eos_stop_ids);
            sc.grammar_bitset.assign(grammar_words, 0xFFFFFFFFu);
        }

        // Populate redacted ServerInfo metadata
        const auto& caps = deps_.device->caps();
        const auto& mcfg = deps_.weights->config();
        server_info_.model_id           = cfg_.served_model_name;
        server_info_.model_root         = std::filesystem::path(cfg_.model_path).parent_path().string();
        server_info_.git_sha            = "magneto-dev";
        server_info_.system_fingerprint = build_system_fingerprint(mcfg, cfg_, server_info_.git_sha);
        server_info_.device_name        = caps.name;
        server_info_.gcn_arch           = caps.gcn_arch_name;
        server_info_.weight_tier        = weight_tier_name(mcfg.weight_tier);
        server_info_.draft_tier         = draft_tier_name(mcfg.draft_tier);
        server_info_.kv_dtype           = kv_dtype_name(cfg_.kv_dtype);
        server_info_.spec_mode          = spec_mode_name(cfg_.spec.mode);
        server_info_.dflash_model       = cfg_.dflash_model_dir;
        server_info_.dflash_prec        = (deps_.dflash && deps_.dflash->is_ready())
                                              ? (deps_.dflash->loaded_fitq()
                                                     ? "fitq_t6"
                                                     : (deps_.dflash->loaded_nvfp4_qat() ? "nvfp4_qat" : "bf16"))
                                              : "";
        server_info_.max_model_len      = cfg_.max_model_len;
        server_info_.max_num_seqs       = cfg_.max_num_seqs;
        server_info_.prefill_chunk      = graph_->max_chunk_rows();
        server_info_.busy_chunk         = cfg_.busy_chunk;
        server_info_.spec_max_k         = cfg_.spec.max_draft_k;
        server_info_.device_id          = caps.device_id;
        server_info_.hip_graphs_enabled = cfg_.use_hip_graphs;
        server_info_.ssd_cache_on       = !cfg_.ssd_cache_dir.empty();
        server_info_.model_arch         = "inkling2";
        server_info_.model_type         = "inkling2_loop";
        server_info_.ep_size            = (cfg_.ep_size >= 2u) ? 2u : 1u;
        server_info_.dp_size            = 1u;

        ready_.store(true, std::memory_order_release);
        return Status::Ok();
    }

    Status start() override {
        std::lock_guard<std::mutex> lk(life_mu_);
        if (running_.load(std::memory_order_acquire)) {
            return Status::Ok();
        }
        stop_requested_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&InklingEngine::worker_loop, this);
        submit_gate_.open();
        ready_.store(true, std::memory_order_release);
        return Status::Ok();
    }

    // Every request accepted by submit() has received its terminal event when this returns. Callbacks run on this thread
    // and must not call start() / stop().
    void stop() override {
        std::lock_guard<std::mutex> lk(life_mu_);
        if (!running_.load(std::memory_order_acquire)) {
            return;
        }
        ready_.store(false, std::memory_order_release);
        submit_gate_.close();   // no admission is in progress or can start from here on
        stop_requested_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            wake_pending_ = true;
        }
        wake_cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        running_.store(false, std::memory_order_release);

        // Fail any unserved synchronous prompt_logprobs jobs cleanly
        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            while (!plp_jobs_.empty()) {
                auto job = std::move(plp_jobs_.front());
                plp_jobs_.pop_front();
                job->done.set_value(Status::Err(ErrorCode::Cancelled, "Engine stopped"));
            }
        }

        cancel_outstanding_requests();

        if (deps_.kv_mgr) {
            cache::flush_kv_cache_async_writes(*deps_.kv_mgr);
        }
    }

    bool is_ready() const noexcept override {
        return ready_.load(std::memory_order_acquire);
    }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        if (!ready_.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::Busy, "Engine not ready");
        }
        // Strictly < max_model_len: generation needs at least one free token slot.
        if (Status vst = inkling_validate_prompt_tokens(req.prompt_tokens,
                                                        deps_.weights->config().dims.vocab_size_real,
                                                        cfg_.max_model_len,
                                                        /*allow_exact_max_len=*/false,
                                                        "InklingEngine::submit");
            !vst.ok()) {
            return vst;
        }
        if (req.sampling.logit_bias.size() > kInklingMaxLogitBias) {
            return Status::Err(ErrorCode::InvalidArgument, "InklingEngine::submit: too many logit_bias entries");
        }
        // Compiled here, off the GPU worker, so an unusable schema is an error instead of unconstrained output.
        RequestMeta meta{};
        if (Status gst = compile_request_grammar(deps_.tokenizer.get(), req.json_schema, &meta.grammar, &meta.reasoning);
            !gst.ok()) {
            return gst;
        }
        if (req.request_id == 0) {
            req.request_id = next_internal_req_id_.fetch_add(1, std::memory_order_relaxed);
        }
        if (!req.cancel_flag) {
            req.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        }

        const uint64_t rid = req.request_id;
        auto cancel_flag         = req.cancel_flag;
        auto delivered_terminal  = std::make_shared<std::atomic<bool>>(false);
        auto early_tok0_emitted  = std::make_shared<std::atomic<bool>>(false);
        auto deferred_prefill_us = std::make_shared<std::atomic<uint64_t>>(0);

        meta.sampling            = req.sampling;
        meta.cancel_flag         = cancel_flag;
        meta.delivered_terminal  = delivered_terminal;
        meta.early_tok0_emitted  = early_tok0_emitted;
        meta.deferred_prefill_us = deferred_prefill_us;
        meta.raw_callback        = on_event;

        TokenCallback wrapped_cb = [this, rid, delivered_terminal, early_tok0_emitted,
                                    deferred_prefill_us, cb = std::move(on_event)](
                                       const TokenStreamEvent& ev) {
            const bool dedup_tok0 = !ev.token_ids.empty() &&
                                    early_tok0_emitted->exchange(false, std::memory_order_acq_rel);
            const bool is_terminal = (ev.finish_reason != FinishReason::None);
            if (is_terminal) {
                if (delivered_terminal->exchange(true, std::memory_order_acq_rel)) {
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(meta_mu_);
                    request_meta_.erase(rid);
                }
            }
            if (!cb) return;

            if (!dedup_tok0 && !is_terminal) {
                cb(ev);
                return;
            }

            TokenStreamEvent out_ev = ev;
            if (dedup_tok0 && !out_ev.token_ids.empty()) {
                out_ev.token_ids.erase(out_ev.token_ids.begin());
            }
            if (out_ev.token_ids.empty() && !is_terminal) {
                return;
            }
            if (is_terminal) {
                const double def_ms =
                    static_cast<double>(deferred_prefill_us->load(std::memory_order_acquire)) * 1e-3;
                if (def_ms > 0.0 && out_ev.metrics.prompt_ms > def_ms) {
                    out_ev.metrics.prompt_ms -= def_ms;
                }
            }
            cb(out_ev);
        };

        Status st = submit_gate_.admit([&]() -> Status {
            {
                std::lock_guard<std::mutex> lk(meta_mu_);
                request_meta_[rid] = std::move(meta);
            }
            Status est = scheduler_->enqueue(std::move(req), std::move(wrapped_cb));
            if (!est.ok()) {
                std::lock_guard<std::mutex> lk(meta_mu_);
                request_meta_.erase(rid);
            }
            return est;
        });
        if (!st.ok()) return st;

        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            wake_pending_ = true;
        }
        wake_cv_.notify_one();
        return Status::Ok();
    }

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override {
        if (!ready_.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::Busy, "Engine not ready");
        }
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: invalid args");
        }
        if (Status vst = inkling_validate_prompt_tokens(prompt_tokens,
                                                        deps_.weights->config().dims.vocab_size_real,
                                                        cfg_.max_model_len,
                                                        /*allow_exact_max_len=*/true,
                                                        "InklingEngine::eval_prompt_logprobs");
            !vst.ok()) {
            return vst;
        }

        // If worker thread is active, route through it to serialize GPU stream & DeviceArena cleanly.
        if (running_.load(std::memory_order_acquire)) {
            auto job = std::make_shared<PromptLogprobsJob>();
            job->prompt_tokens = &prompt_tokens;
            job->top_k         = top_k;
            job->out           = out;
            auto fut = job->done.get_future();
            {
                std::lock_guard<std::mutex> lk(wake_mu_);
                if (stop_requested_.load(std::memory_order_acquire)) {   // stop() may already have drained plp_jobs_
                    return Status::Err(ErrorCode::Cancelled, "Engine stopped");
                }
                plp_jobs_.push_back(job);
                wake_pending_ = true;
            }
            wake_cv_.notify_one();
            return fut.get();
        }

        std::lock_guard<std::mutex> glk(gpu_mu_);
        return execute_prompt_logprobs_locked(prompt_tokens, top_k, out);
    }

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override {
        runtime_spec_enabled_.store(spec_enabled, std::memory_order_relaxed);
        runtime_cut_override_.store(cut_override, std::memory_order_relaxed);
        if (graph_) {
            graph_->set_head_screen_enabled(head_screen_enabled);
            graph_->set_dflash_ingest_enabled(spec_enabled);
        }
        return Status::Ok();
    }

    armature::RuntimeAbFlags runtime_ab_flags() const override {
        armature::RuntimeAbFlags f;
        f.spec_enabled        = runtime_spec_enabled_.load(std::memory_order_relaxed);
        f.head_screen_enabled = graph_ ? graph_->head_screen_enabled() : true;
        f.cut_override        = runtime_cut_override_.load(std::memory_order_relaxed);
        return f;
    }

    PrometheusSnapshot metrics_snapshot() const override {
        PrometheusSnapshot snap = scheduler_->metrics_snapshot();
        snap.spec_enabled = runtime_spec_enabled_.load(std::memory_order_relaxed);
        snap.model_arch   = "inkling2";
        snap.ep_size      = (cfg_.ep_size >= 2u) ? 2u : 1u;
        snap.dp_size      = 1u;
        HipMemInfo mi{};
        if (deps_.device && deps_.device->mem_info(&mi).ok()) {
            snap.vram_used_bytes = (mi.total_bytes >= mi.free_bytes)
                                       ? (mi.total_bytes - mi.free_bytes)
                                       : mi.allocated_by_engine_bytes;
            snap.vram_total_bytes = mi.total_bytes;
        }
        if (graph_) {
            snap.hip_graph_hits_total   = graph_->graph_cache_hits();
            snap.hip_graph_misses_total = graph_->graph_cache_misses();
        }
        return snap;
    }

    std::vector<SlotStatus> slots_status() const override {
        return scheduler_->slots_status();
    }

    ServerInfo server_info() const override {
        return server_info_;
    }

private:
    struct RequestMeta {
        SamplingParams                         sampling{};
        std::shared_ptr<JsonSchemaGrammar>     grammar;     // null = unconstrained; owned by this request alone
        std::shared_ptr<ReasoningStreamParser> reasoning;
        std::shared_ptr<std::atomic<bool>>     cancel_flag;
        std::shared_ptr<std::atomic<bool>>     delivered_terminal;
        std::shared_ptr<std::atomic<bool>>     early_tok0_emitted;
        std::shared_ptr<std::atomic<uint64_t>> deferred_prefill_us;
        TokenCallback                          raw_callback;
    };

    static void early_emit_first_token(const RequestMeta& meta, int32_t tok) {
        if (tok < 0 || meta.sampling.max_tokens == 0u || !meta.raw_callback ||
            !meta.early_tok0_emitted) {
            return;
        }
        if (meta.cancel_flag && meta.cancel_flag->load(std::memory_order_acquire)) {
            return;
        }
        if (meta.delivered_terminal && meta.delivered_terminal->load(std::memory_order_acquire)) {
            return;
        }
        meta.early_tok0_emitted->store(true, std::memory_order_release);
        TokenStreamEvent ev{};
        ev.token_ids.push_back(tok);
        ev.finish_reason = FinishReason::None;
        meta.raw_callback(ev);
    }

    struct SlotSidecar {
        uint32_t                               bound_seq_id     = 0;
        uint32_t                               generated_tokens = 0;
        bool                                   prompt_ingested  = false;
        bool                                   dflash_desynced  = false;
        std::unique_ptr<SuffixAutomaton>       suffix;
        std::shared_ptr<JsonSchemaGrammar>     grammar;
        std::shared_ptr<ReasoningStreamParser> reasoning;
        std::vector<uint32_t>                  grammar_bitset;
        bool                                   has_grammar      = false;
    };

    struct PromptLogprobsJob {
        const std::vector<int32_t>* prompt_tokens = nullptr;
        uint32_t                    top_k         = 20;
        PromptLogprobsResult*       out           = nullptr;
        std::promise<Status>        done;
    };

    void ensure_sidecar_bound(SlotSidecar& sc, uint32_t seq_id, const RequestMeta& meta) {
        if (sc.bound_seq_id == seq_id) return;
        sc.bound_seq_id     = seq_id;
        sc.generated_tokens = 0;
        sc.prompt_ingested  = false;
        sc.dflash_desynced  = false;
        sc.grammar          = meta.grammar;
        sc.reasoning        = meta.reasoning;
        sc.has_grammar      = (sc.grammar != nullptr);
        if (sc.suffix) sc.suffix->reset();
    }

    void advance_sidecar_tokens(SlotSidecar& sc, const int32_t* toks, uint32_t count) {
        if (toks == nullptr || count == 0) return;
        sc.generated_tokens += count;
        if (sc.suffix) {
            sc.suffix->ingest(toks, count);
        }
        if (sc.has_grammar && sc.grammar && sc.reasoning) {
            std::vector<ParsedStreamDelta> deltas;
            for (uint32_t i = 0; i < count; ++i) {
                deltas.clear();
                sc.reasoning->feed(toks[i], &deltas);
                bool is_content = false;
                for (const auto& d : deltas) {
                    if (d.channel == DeltaChannel::Content) {
                        is_content = true;
                        break;
                    }
                }
                if (is_content && !sc.grammar->is_terminated()) {
                    sc.grammar->advance(toks[i]);
                }
            }
        }
    }

    bool lookup_meta(uint64_t request_id, RequestMeta* out) const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        auto it = request_meta_.find(request_id);
        if (it == request_meta_.end()) return false;
        *out = it->second;
        return true;
    }

    // Shutdown (worker joined, submit gate closed): every request still owned by the scheduler gets exactly one
    // FinishReason::Cancelled event and releases its KV slot.
    void cancel_outstanding_requests() {
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            for (auto& [rid, meta] : request_meta_) {
                if (meta.cancel_flag) meta.cancel_flag->store(true, std::memory_order_release);
            }
        }
        (void)drain_cancelled_requests(*scheduler_);

        // Requests the scheduler did not report (none expected) must not leave their caller waiting either.
        std::vector<uint64_t> left;
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            for (const auto& [rid, meta] : request_meta_) left.push_back(rid);
        }
        for (uint64_t rid : left) {
            fail_request(rid, Status::Err(ErrorCode::Cancelled, "Engine stopped"));
        }
    }

    void fail_request(uint64_t request_id, const Status& err) {
        RequestMeta meta{};
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            auto it = request_meta_.find(request_id);
            if (it == request_meta_.end()) return;
            meta = std::move(it->second);
            request_meta_.erase(it);
        }
        if (meta.cancel_flag) {
            meta.cancel_flag->store(true, std::memory_order_release);
        }
        if (meta.delivered_terminal &&
            !meta.delivered_terminal->exchange(true, std::memory_order_acq_rel) &&
            meta.raw_callback) {
            TokenStreamEvent ev{};
            ev.finish_reason = (err.code == ErrorCode::Cancelled) ? FinishReason::Cancelled : FinishReason::Error;
            ev.error_message = err.message;
            meta.raw_callback(ev);
        }
    }

    Status execute_prompt_logprobs_locked(const std::vector<int32_t>& prompt_tokens,
                                          uint32_t top_k,
                                          PromptLogprobsResult* out) {
        const uint32_t tmp_seq_id = next_plp_seq_id_.fetch_add(1, std::memory_order_relaxed);
        SequenceKVState* slot = nullptr;
        Status st = deps_.kv_mgr->acquire_slot(tmp_seq_id, &slot);
        if (!st.ok() || slot == nullptr) {
            return st.ok() ? Status::Err(ErrorCode::Busy, "No free KV slot for prompt_logprobs") : st;
        }
        st = graph_->eval_prompt_logprobs(*slot, prompt_tokens, top_k, out);
        deps_.kv_mgr->release_slot(tmp_seq_id);
        return st;
    }

    void worker_loop() {
        (void)deps_.device->set_current();
        cache::SchedulerStepPlan plan;

        while (!stop_requested_.load(std::memory_order_acquire)) {
            // 1. Drain any pending synchronous `eval_prompt_logprobs` jobs first
            std::shared_ptr<PromptLogprobsJob> plp_job;
            {
                std::lock_guard<std::mutex> lk(wake_mu_);
                if (!plp_jobs_.empty()) {
                    plp_job = std::move(plp_jobs_.front());
                    plp_jobs_.pop_front();
                }
            }
            if (plp_job) {
                std::lock_guard<std::mutex> glk(gpu_mu_);
                Status st = execute_prompt_logprobs_locked(
                    *plp_job->prompt_tokens, plp_job->top_k, plp_job->out);
                plp_job->done.set_value(std::move(st));
                continue;
            }

            // 2. Zero-solo-penalty burst drain before scheduling:
            //    When requests are waiting AND another thread is actively mid-batch-submit
            //    (`global_inflight_burst_submits > 0`) or (while idle) actively tokenizing a sibling
            //    HTTP request (`global_inflight_tokenizing > 0`), briefly yield (<= 2.5 ms) so c=4/c=16
            //    bursts pack into ONE Step-0 `4 x 1035` prefill pass. Solo c=1 sees both == 0 -> 0.00 ms!
            if (scheduler_->num_waiting() > 0u) {
                uint32_t in_sub = cache::global_inflight_burst_submits().load(std::memory_order_acquire);
                uint32_t in_tok = (scheduler_->num_running() == 0u)
                                      ? cache::global_inflight_tokenizing().load(std::memory_order_acquire)
                                      : 0u;
                if (in_sub > 0u || in_tok > 0u) {
                    const auto wait_deadline = std::chrono::steady_clock::now() +
                                               std::chrono::microseconds(2500);
                    uint32_t spins = 0u;
                    while (!stop_requested_.load(std::memory_order_acquire) &&
                           std::chrono::steady_clock::now() < wait_deadline) {
                        in_sub = cache::global_inflight_burst_submits().load(std::memory_order_acquire);
                        in_tok = (scheduler_->num_running() == 0u)
                                     ? cache::global_inflight_tokenizing().load(std::memory_order_acquire)
                                     : 0u;
                        if (in_sub == 0u && in_tok == 0u) break;
                        if (in_sub > 0u && spins < 64u) {
                            ++spins;
                            std::this_thread::yield();
                        } else {
                            std::this_thread::sleep_for(std::chrono::microseconds(75));
                        }
                    }
                }
            }

            // Schedule next continuous-batching GPU step
            Status st = scheduler_->schedule_next_step(&plan);
            if (!st.ok() || plan.empty()) {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait_for(lk, std::chrono::milliseconds(1), [this]() {
                    return wake_pending_ ||
                           stop_requested_.load(std::memory_order_acquire) ||
                           !plp_jobs_.empty() ||
                           scheduler_->has_work();
                });
                wake_pending_ = false;
                continue;
            }

            std::lock_guard<std::mutex> glk(gpu_mu_);
            const auto t_step0 = std::chrono::steady_clock::now();

            // 3. Execute scheduled prefill chunks (packed multi-request prefill when >= 2 requests
            //    are queued, sharing all 48 visits of dense/MoE weights in ONE pass, plus early
            //    token-0 emission BEFORE deferred DFlash2 prompt ingest & prefix-cache snapshots!).
            if (!plan.prefill_tasks.empty()) {
                struct PreparedPrefill {
                    cache::PrefillTask pt{};
                    RequestMeta        meta{};
                    const uint32_t*    gmask_ptr   = nullptr;
                    size_t             gmask_words = 0u;
                };
                std::vector<PreparedPrefill> prepared;
                prepared.reserve(plan.prefill_tasks.size());

                for (const auto& pt : plan.prefill_tasks) {
                    if (pt.kv_slot == nullptr || pt.slot_id >= sidecars_.size()) continue;
                    RequestMeta meta{};
                    if (!lookup_meta(pt.request_id, &meta)) continue;

                    auto& sc = sidecars_[pt.slot_id];
                    const bool newly_bound = (sc.bound_seq_id != pt.seq_id);
                    ensure_sidecar_bound(sc, pt.seq_id, meta);

                    if (newly_bound && deps_.dflash && deps_.dflash->is_ready()) {
                        const uint32_t win = deps_.dflash->config().sliding_window;
                        uint32_t df_lo = (pt.prompt_len > win) ? (pt.prompt_len - win) : 0u;
                        if (pt.chunk_start > 0u && !pt.has_restored_dflash_state) {
                            df_lo = pt.chunk_start;
                        }
                        deps_.dflash->reset_slot(pt.kv_slot->slot_index, df_lo);
                    }

                    const uint32_t* gmask_ptr = nullptr;
                    size_t gmask_words = 0u;
                    if (pt.is_final_chunk && sc.has_grammar && sc.grammar && !sc.grammar->is_terminated()) {
                        sc.grammar->compute_allowed_mask(sc.grammar_bitset.data(), sc.grammar_bitset.size());
                        gmask_ptr   = sc.grammar_bitset.data();
                        gmask_words = sc.grammar_bitset.size();
                    }

                    prepared.push_back(PreparedPrefill{pt, std::move(meta), gmask_ptr, gmask_words});
                }

                auto is_dflash_prompt_state_valid = [&](const SequenceKVState* kv_slot,
                                                        const SlotSidecar& sc,
                                                        uint32_t prompt_len) noexcept -> bool {
                    if (kv_slot == nullptr || !kv_slot->dflash_kv_rings.valid()) return false;
                    if (!deps_.dflash || !deps_.dflash->is_ready()) return false;
                    if (!graph_->dflash_ingest_enabled() || sc.dflash_desynced) return false;
                    const uint32_t win    = deps_.dflash->config().sliding_window;
                    const uint32_t req_lo = (prompt_len > win) ? (prompt_len - win) : 0u;
                    const DFlashSlotCursor cur = deps_.dflash->cursor(kv_slot->slot_index);
                    return (cur.valid_pos_lo <= req_lo) && (cur.committed_len >= prompt_len);
                };

                const uint32_t pack_budget = graph_->max_chunk_rows();
                size_t idx = 0u;
                while (idx < prepared.size()) {
                    size_t end = idx;
                    uint32_t sum_tokens = 0u;
                    while (end < prepared.size() &&
                           (end - idx) < InklingGraph::kMaxBatchDecode) {
                        const uint32_t ct = prepared[end].pt.chunk_tokens;
                        if (end > idx && (sum_tokens + ct) > pack_budget) break;
                        if (end == idx && ct > pack_budget) break;
                        sum_tokens += ct;
                        ++end;
                    }

                    const size_t group_n = end - idx;
                    if (group_n >= 2u && !cfg_.strict_rows_exact) {
                        packed_items_.clear();
                        for (size_t k = idx; k < end; ++k) {
                            const auto& p = prepared[k];
                            PackedPrefillItem it{};
                            it.slot               = p.pt.kv_slot;
                            it.all_tokens         = p.pt.token_ids;
                            it.total_len          = p.pt.prompt_len;
                            it.pos                = p.pt.chunk_start;
                            it.chunk_len          = p.pt.chunk_tokens;
                            it.is_final_chunk     = p.pt.is_final_chunk;
                            it.sampling           = p.meta.sampling;
                            it.grammar_mask_host  = p.gmask_ptr;
                            it.grammar_mask_words = p.gmask_words;
                            it.generated_so_far   = 0u;
                            packed_items_.push_back(it);
                        }

                        // When a packed burst exceeds `batch_dflash_max_b_` (and won't capture a DFlash2
                        // ring snapshot: `kv_pool` skips ring snapshots for `active_slots >= 4`), skip BOTH
                        // the 4x19 MiB tap D2D copies inside `run_prefill_packed` AND DFlash2 prompt ingest!
                        const bool skip_packed_dflash_burst =
                            (group_n >= 2u) &&
                            (group_n > static_cast<size_t>(batch_dflash_max_b_)) &&
                            (!cfg_.enable_prefix_cache || group_n >= 4u);

                        PackedPrefillOutcome pout{};
                        Status pst = graph_->run_prefill_packed(
                            packed_items_, &pout, /*out_trace=*/nullptr,
                            /*defer_dflash_ingest=*/true,
                            /*skip_dflash_taps=*/skip_packed_dflash_burst);
                        if (!pst.ok()) {
                            for (size_t k = idx; k < end; ++k) {
                                fail_request(prepared[k].pt.request_id, pst);
                            }
                            idx = end;
                            continue;
                        }

                        // Emit token 0 immediately to all finishing clients BEFORE deferred
                        // DFlash2 prompt ingest, SuffixAutomaton ingest & prefix-cache snapshots!
                        for (size_t gi = 0u; gi < group_n; ++gi) {
                            const auto& p = prepared[idx + gi];
                            if (p.pt.is_final_chunk && pout.first_tokens[gi] >= 0) {
                                early_emit_first_token(p.meta, pout.first_tokens[gi]);
                            }
                        }
                        const auto t_post0 = std::chrono::steady_clock::now();

                        if (skip_packed_dflash_burst) {
                            for (size_t gi = 0u; gi < group_n; ++gi) {
                                sidecars_[prepared[idx + gi].pt.slot_id].dflash_desynced = true;
                            }
                        } else if (!pout.deferred_dflash.empty()) {
                            // Phase 6: Run ONE batched `ingest_dflash_taps_batch` across all packed
                            // prompts instead of N sequential prompt ingests (eliminates +305 ms max_ttft!).
                            valid_deferred_df_.clear();
                            for (const auto& df : pout.deferred_dflash) {
                                if (df.slot == nullptr || df.num_commit == 0u) continue;
                                bool skip_dead = false;
                                if (!cfg_.enable_prefix_cache) {
                                    for (size_t gi = 0u; gi < group_n; ++gi) {
                                        const auto& p = prepared[idx + gi];
                                        if (p.pt.kv_slot == df.slot && p.pt.is_final_chunk &&
                                            (p.meta.sampling.max_tokens <= 1u || pout.eos_hits[gi])) {
                                            skip_dead = true;
                                            break;
                                        }
                                    }
                                }
                                if (!skip_dead) {
                                    valid_deferred_df_.push_back(df);
                                }
                            }
                            if (!valid_deferred_df_.empty()) {
                                Status dst = graph_->ingest_dflash_taps_batch(valid_deferred_df_);
                                if (!dst.ok()) {
                                    for (const auto& df : valid_deferred_df_) {
                                        for (size_t gi = 0u; gi < group_n; ++gi) {
                                            if (prepared[idx + gi].pt.kv_slot == df.slot) {
                                                sidecars_[prepared[idx + gi].pt.slot_id].dflash_desynced = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        for (size_t gi = 0u; gi < group_n; ++gi) {
                            const auto& p = prepared[idx + gi];
                            auto& sc = sidecars_[p.pt.slot_id];
                            const int32_t first_tok = p.pt.is_final_chunk ? pout.first_tokens[gi] : -1;
                            if (p.pt.is_final_chunk) {
                                if (sc.suffix && !sc.prompt_ingested &&
                                    p.pt.token_ids != nullptr && p.pt.prompt_len > 0) {
                                    sc.suffix->ingest(p.pt.token_ids, p.pt.prompt_len);
                                    sc.prompt_ingested = true;
                                }
                                if (first_tok >= 0) {
                                    advance_sidecar_tokens(sc, &first_tok, 1u);
                                }
                                if (p.meta.deferred_prefill_us) {
                                    const uint64_t def_us = static_cast<uint64_t>(std::max<int64_t>(
                                        0, std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now() - t_post0).count()));
                                    p.meta.deferred_prefill_us->fetch_add(def_us, std::memory_order_relaxed);
                                }
                            }
                            const bool df_valid = p.pt.is_final_chunk
                                                      ? is_dflash_prompt_state_valid(p.pt.kv_slot, sc, p.pt.prompt_len)
                                                      : false;
                            (void)scheduler_->complete_prefill_chunk(
                                p.pt.slot_id, p.pt.chunk_tokens, first_tok, df_valid);
                        }
                        idx = end;
                    } else {
                        const auto& p = prepared[idx];
                        auto& sc = sidecars_[p.pt.slot_id];
                        int32_t first_tok = -1;
                        bool    first_eos = false;
                        PendingDFlashIngest pend_df{};
                        Status pst = graph_->run_prefill_step(
                            *p.pt.kv_slot,
                            p.pt.token_ids,
                            p.pt.prompt_len,
                            p.pt.chunk_start,
                            p.pt.chunk_tokens,
                            p.meta.sampling,
                            p.gmask_ptr,
                            p.gmask_words,
                            /*generated_so_far=*/0u,
                            /*export_taps=*/false,
                            p.pt.is_final_chunk ? &first_tok : nullptr,
                            p.pt.is_final_chunk ? &first_eos : nullptr,
                            /*out_trace=*/nullptr,
                            /*defer_dflash_ingest=*/true,
                            &pend_df);
                        if (!pst.ok()) {
                            fail_request(p.pt.request_id, pst);
                            ++idx;
                            continue;
                        }

                        // Emit token 0 immediately BEFORE deferred DFlash2 prompt ingest,
                        // SuffixAutomaton prompt ingest, and synchronous `capture_prompt_snapshot`!
                        if (p.pt.is_final_chunk && first_tok >= 0) {
                            early_emit_first_token(p.meta, first_tok);
                        }
                        const auto t_post0 = std::chrono::steady_clock::now();

                        if (pend_df.slot != nullptr && pend_df.num_commit > 0u) {
                            const bool skip_dead = !cfg_.enable_prefix_cache &&
                                                   p.pt.is_final_chunk &&
                                                   (p.meta.sampling.max_tokens <= 1u || first_eos);
                            if (!skip_dead) {
                                Status dst = graph_->ingest_dflash_taps(
                                    *pend_df.slot, pend_df.pos0, pend_df.num_commit, pend_df.tap_row_offset);
                                if (!dst.ok()) {
                                    sc.dflash_desynced = true;
                                }
                            }
                        }

                        if (p.pt.is_final_chunk) {
                            if (sc.suffix && !sc.prompt_ingested &&
                                p.pt.token_ids != nullptr && p.pt.prompt_len > 0) {
                                sc.suffix->ingest(p.pt.token_ids, p.pt.prompt_len);
                                sc.prompt_ingested = true;
                            }
                            if (first_tok >= 0) {
                                advance_sidecar_tokens(sc, &first_tok, 1u);
                            }
                            if (p.meta.deferred_prefill_us) {
                                const uint64_t def_us = static_cast<uint64_t>(std::max<int64_t>(
                                    0, std::chrono::duration_cast<std::chrono::microseconds>(
                                           std::chrono::steady_clock::now() - t_post0).count()));
                                p.meta.deferred_prefill_us->fetch_add(def_us, std::memory_order_relaxed);
                            }
                        }
                        const bool df_valid = p.pt.is_final_chunk
                                                  ? is_dflash_prompt_state_valid(p.pt.kv_slot, sc, p.pt.prompt_len)
                                                  : false;
                        (void)scheduler_->complete_prefill_chunk(
                            p.pt.slot_id, p.pt.chunk_tokens, p.pt.is_final_chunk ? first_tok : -1, df_valid);
                        ++idx;
                    }
                }
            }

            // 4. Execute scheduled decode / speculative verify tasks
            const bool spec_on = runtime_spec_enabled_.load(std::memory_order_relaxed);
            const bool dflash_ready = (deps_.dflash != nullptr && deps_.dflash->is_ready());
            const bool allow_dflash =
                spec_on && dflash_ready &&
                (cfg_.spec.mode == SpecMode::DFlash2 ||
                 cfg_.spec.mode == SpecMode::DFlash2Tree ||
                 cfg_.spec.mode == SpecMode::Cascade);
            const bool allow_suffix =
                spec_on &&
                (cfg_.spec.mode == SpecMode::SuffixOnly ||
                 cfg_.spec.mode == SpecMode::Cascade);

            if (plan.decode_tasks.size() >= 2u) {
                // Phase 5 Multi-Slot Batched DFlash2 (`B = 2..16`) + Continuous Batched Decode:
                // Partition active decode slots into DFlash2-eligible vs plain-only so grammar /
                // logit_bias / final-token / desynced slots NEVER disable batched DFlash2 for peers!
                struct PreparedDecode {
                    size_t          plan_idx    = 0;
                    const uint32_t* gmask_ptr   = nullptr;
                    size_t          gmask_words = 0;
                    uint32_t        gen_rem     = 1;
                    bool            df_eligible = false;
                };
                std::vector<PreparedDecode> df_slots;
                std::vector<PreparedDecode> plain_slots;
                df_slots.reserve(plan.decode_tasks.size());
                plain_slots.reserve(plan.decode_tasks.size());

                for (size_t idx = 0u; idx < plan.decode_tasks.size(); ++idx) {
                    const auto& dt = plan.decode_tasks[idx];
                    if (dt.kv_slot == nullptr || dt.slot_id >= sidecars_.size()) continue;
                    RequestMeta meta{};
                    if (!lookup_meta(dt.request_id, &meta)) continue;

                    auto& sc = sidecars_[dt.slot_id];
                    ensure_sidecar_bound(sc, dt.seq_id, meta);

                    const uint32_t* gmask_ptr = nullptr;
                    size_t gmask_words = 0u;
                    if (sc.has_grammar && sc.grammar && !sc.grammar->is_terminated()) {
                        sc.grammar->compute_allowed_mask(sc.grammar_bitset.data(), sc.grammar_bitset.size());
                        gmask_ptr   = sc.grammar_bitset.data();
                        gmask_words = sc.grammar_bitset.size();
                    }

                    const uint32_t gen_rem = (dt.sampling.max_tokens > sc.generated_tokens)
                                                 ? (dt.sampling.max_tokens - sc.generated_tokens)
                                                 : 1u;
                    // Avoid straddling `min_tokens` mid-verify-step so EOS suppression matches
                    // the exact per-token rule (straddling steps run in plain_slots
                    // with `capture_taps = true` to keep DFlash2 synced).
                    const bool no_min_tok_straddle =
                        dt.sampling.ignore_eos ||
                        !inkling_min_tokens_straddles(sc.generated_tokens, kDFlashMaxDraft + 1u,
                                                      dt.sampling.min_tokens);
                    const bool df_ok =
                        allow_dflash &&
                        !sc.dflash_desynced &&
                        dt.kv_slot->dflash_kv_rings.valid() &&
                        !sc.has_grammar &&
                        dt.sampling.logit_bias.empty() &&
                        (dt.sampling.temperature == 0.0f || cfg_.spec.sampled_spec) &&
                        no_min_tok_straddle &&
                        (gen_rem > 1u) &&
                        (dt.pos0 + 2u < cfg_.max_model_len);

                    PreparedDecode pd{idx, gmask_ptr, gmask_words, gen_rem, df_ok};
                    if (df_ok) df_slots.push_back(pd);
                    else       plain_slots.push_back(pd);
                }

                // Wave 5d + Phase 6 Smart Batched DFlash2 Routing (`MAGNETO_BATCH_DFLASH_MAX_B`, default 1):
                // Default 1 routes all B >= 2 through ONE HipGraph `run_decode_batch` pass (`capture_taps = false`);
                // opt-in `4|8|16` runs batched DFlash2 with optional adaptive EMA break-even gating
                // (`MAGNETO_BATCH_DFLASH_AUTO`, default on when `MAX_B > 1`; skips drafting cleanly for
                // `kCooldownSteps` plain steps while keeping taps synced, then probes again!).
                const size_t active_decode_b = df_slots.size() + plain_slots.size();
                const bool high_concurrency_plain =
                    (active_decode_b >= 2u) &&
                    ((batch_dflash_max_b_ <= 1u) ||
                     (active_decode_b > static_cast<size_t>(batch_dflash_max_b_)));
                bool adaptive_cooldown_plain = false;
                if (!high_concurrency_plain && batch_dflash_auto_ && df_slots.size() >= 2u) {
                    if (!batch_dflash_gate_.should_draft(static_cast<uint32_t>(df_slots.size()))) {
                        adaptive_cooldown_plain = true;
                    }
                }
                if ((high_concurrency_plain || adaptive_cooldown_plain) && !df_slots.empty()) {
                    for (const auto& pd : df_slots) {
                        plain_slots.push_back(pd);
                    }
                    df_slots.clear();
                    std::sort(plain_slots.begin(), plain_slots.end(),
                              [](const PreparedDecode& a, const PreparedDecode& b) {
                                  return a.plan_idx < b.plan_idx;
                              });
                }

                // 4a. Execute batched multi-slot DFlash2 (`B = 2..batch_dflash_max_b_`)
                if (!df_slots.empty()) {
                    const float cut_ov  = runtime_cut_override_.load(std::memory_order_relaxed);
                    const float eff_cut = (cut_ov >= 0.0f) ? cut_ov : adaptive_spec_.recommended_cut(cfg_.spec);
                    const bool use_tree = (cfg_.spec.mode == SpecMode::DFlash2Tree);

                    for (size_t base = 0u; base < df_slots.size(); base += InklingGraph::kMaxBatchDecode) {
                        const size_t end = std::min<size_t>(df_slots.size(), base + InklingGraph::kMaxBatchDecode);
                        const size_t grp = end - base;

                        if (grp == 1u) {
                            const auto& pd = df_slots[base];
                            const auto& dt = plan.decode_tasks[pd.plan_idx];
                            auto& sc = sidecars_[dt.slot_id];
                            const uint32_t room = std::min<uint32_t>(
                                {cfg_.spec.max_draft_k, kDFlashMaxDraft,
                                 cfg_.max_model_len - dt.pos0 - 1u,
                                 pd.gen_rem - 1u});
                            SpecStepOutcome outcome{};
                            Status dst = graph_->run_dflash_step(
                                *dt.kv_slot, dt.last_token, dt.pos0, room, use_tree,
                                cfg_.spec.per_step_tau, eff_cut, dt.sampling,
                                pd.gmask_ptr, pd.gmask_words, sc.generated_tokens, &outcome);
                            if (!dst.ok()) {
                                fail_request(dt.request_id, dst);
                                continue;
                            }
                            adaptive_spec_.update(outcome.draft_proposed + 1u, outcome.step_ms);
                            advance_sidecar_tokens(sc, outcome.emitted_tokens.data(),
                                                   static_cast<uint32_t>(outcome.emitted_tokens.size()));
                            (void)scheduler_->commit_decode_tokens(
                                dt.slot_id, outcome.emitted_tokens.data(),
                                static_cast<uint32_t>(outcome.emitted_tokens.size()),
                                outcome.draft_proposed, outcome.draft_accepted,
                                /*from_suffix_automaton=*/false,
                                outcome.ring_rows_written);
                            continue;
                        }

                        dflash_batch_items_.clear();
                        uint32_t max_k_cap = std::min<uint32_t>(cfg_.spec.max_draft_k, kDFlashMaxDraft);
                        for (size_t gi = base; gi < end; ++gi) {
                            const auto& pd = df_slots[gi];
                            const auto& dt = plan.decode_tasks[pd.plan_idx];
                            const auto& sc = sidecars_[dt.slot_id];
                            const uint32_t slot_room = std::min<uint32_t>(
                                {cfg_.spec.max_draft_k, kDFlashMaxDraft,
                                 cfg_.max_model_len - dt.pos0 - 1u});
                            max_k_cap = std::min<uint32_t>(max_k_cap, slot_room);

                            DFlashBatchItem item{};
                            item.slot               = dt.kv_slot;
                            item.anchor_token       = dt.last_token;
                            item.pos0               = dt.pos0;
                            item.sampling           = dt.sampling;
                            item.grammar_mask_host  = pd.gmask_ptr;
                            item.grammar_mask_words = pd.gmask_words;
                            item.generated_so_far   = sc.generated_tokens;
                            dflash_batch_items_.push_back(item);
                        }

                        DFlashBatchOutcome df_out{};
                        Status dst = graph_->run_dflash_batch(
                            dflash_batch_items_, max_k_cap, cfg_.spec.per_step_tau, eff_cut, &df_out);
                        if (!dst.ok()) {
                            for (size_t gi = base; gi < end; ++gi) {
                                fail_request(plan.decode_tasks[df_slots[gi].plan_idx].request_id, dst);
                            }
                            continue;
                        }
                        adaptive_spec_.update(df_out.uniform_draft_k + 1u, df_out.step_ms);
                        uint32_t sum_emitted = 0u;
                        for (size_t bi = 0u; bi < grp; ++bi) {
                            const auto& dt = plan.decode_tasks[df_slots[base + bi].plan_idx];
                            auto& sc = sidecars_[dt.slot_id];
                            const auto& toks = df_out.emitted_tokens[bi];
                            if (toks.empty()) continue;
                            sum_emitted += static_cast<uint32_t>(toks.size());
                            advance_sidecar_tokens(sc, toks.data(), static_cast<uint32_t>(toks.size()));
                            (void)scheduler_->commit_decode_tokens(
                                dt.slot_id, toks.data(), static_cast<uint32_t>(toks.size()),
                                df_out.draft_proposed[bi], df_out.draft_accepted[bi],
                                /*from_suffix_automaton=*/false,
                                df_out.ring_rows_written);
                        }
                        if (batch_dflash_auto_ && grp >= 2u && df_out.uniform_draft_k > 0u) {
                            const float mean_emitted =
                                static_cast<float>(sum_emitted) / static_cast<float>(grp);
                            batch_dflash_gate_.record_step(static_cast<uint32_t>(grp), mean_emitted);
                        }
                    }
                }

                // 4b. Execute remaining plain-only slots via batched decode (preserving DFlash2 KV sync on mixed/cooldown slots!)
                for (size_t base = 0u; base < plain_slots.size(); base += InklingGraph::kMaxBatchDecode) {
                    const size_t end = std::min<size_t>(plain_slots.size(), base + InklingGraph::kMaxBatchDecode);
                    batch_decode_items_.clear();
                    batch_decode_indices_.clear();

                    for (size_t gi = base; gi < end; ++gi) {
                        const auto& pd = plain_slots[gi];
                        const auto& dt = plan.decode_tasks[pd.plan_idx];
                        auto& sc = sidecars_[dt.slot_id];

                        DecodeBatchItem item{};
                        item.slot               = dt.kv_slot;
                        item.input_token        = dt.last_token;
                        item.pos                = dt.pos0;
                        item.sampling           = dt.sampling;
                        item.grammar_mask_host  = pd.gmask_ptr;
                        item.grammar_mask_words = pd.gmask_words;
                        item.generated_so_far   = sc.generated_tokens;
                        // When `high_concurrency_plain` is active (`B > batch_dflash_max_b_` or `max_b <= 1`),
                        // skip tap capture so `run_decode_batch` stays on 1-launch HipGraph and mark ONLY slots
                        // that ran plain steps as `dflash_desynced` so dropping back to `c=1` stays clean.
                        // Otherwise (mixed plain slots OR adaptive cooldown steps!) keep DFlash2 KV synced via
                        // batched tap ingest so probing/resuming batched DFlash2 stays 100% bit-exact!
                        if (high_concurrency_plain) {
                            item.capture_taps = false;
                            if (allow_dflash) {
                                sc.dflash_desynced = true;
                            }
                        } else {
                            item.capture_taps = allow_dflash && !sc.dflash_desynced &&
                                                dt.kv_slot->dflash_kv_rings.valid() && (pd.gen_rem > 1u);
                        }
                        batch_decode_items_.push_back(item);
                        batch_decode_indices_.push_back(pd.plan_idx);
                    }

                    if (batch_decode_items_.empty()) continue;

                    DecodeBatchOutcome bout{};
                    Status bst = graph_->run_decode_batch(batch_decode_items_, &bout);
                    if (!bst.ok()) {
                        for (size_t idx : batch_decode_indices_) {
                            fail_request(plan.decode_tasks[idx].request_id, bst);
                        }
                        continue;
                    }
                    for (size_t bi = 0u; bi < batch_decode_indices_.size(); ++bi) {
                        const auto& dt = plan.decode_tasks[batch_decode_indices_[bi]];
                        auto& sc = sidecars_[dt.slot_id];
                        const int32_t next_tok = bout.next_tokens[bi];
                        advance_sidecar_tokens(sc, &next_tok, 1u);
                        (void)scheduler_->commit_decode_tokens(dt.slot_id, &next_tok, 1u);
                    }
                }
            } else {
                for (const auto& dt : plan.decode_tasks) {
                    if (dt.kv_slot == nullptr || dt.slot_id >= sidecars_.size()) continue;
                    RequestMeta meta{};
                    if (!lookup_meta(dt.request_id, &meta)) continue;

                    auto& sc = sidecars_[dt.slot_id];
                    ensure_sidecar_bound(sc, dt.seq_id, meta);

                    const uint32_t* gmask_ptr = nullptr;
                    size_t gmask_words = 0;
                    if (sc.has_grammar && sc.grammar && !sc.grammar->is_terminated()) {
                        sc.grammar->compute_allowed_mask(sc.grammar_bitset.data(), sc.grammar_bitset.size());
                        gmask_ptr   = sc.grammar_bitset.data();
                        gmask_words = sc.grammar_bitset.size();
                    }

                    const uint32_t gen_rem = (dt.sampling.max_tokens > sc.generated_tokens)
                                                 ? (dt.sampling.max_tokens - sc.generated_tokens)
                                                 : 1u;

                    // Draft depth cap that keeps one verify step on one side of `min_tokens` (one EOS mask per step).
                    const auto min_tok_room = [&](uint32_t room) {
                        return inkling_min_tokens_draft_room(sc.generated_tokens, room, dt.sampling.min_tokens,
                                                             dt.sampling.ignore_eos);
                    };

                    // Stage-0 CPU Suffix-Automaton (<5 us prompt-lookup speculation)
                    uint32_t suffix_k = 0;
                    int32_t  suffix_draft[16]{};
                    if (allow_suffix && sc.suffix && !sc.has_grammar &&
                        (dt.sampling.temperature == 0.0f || cfg_.spec.sampled_spec) &&
                        gen_rem > 1u &&
                        dt.pos0 + 2u < cfg_.max_model_len) {
                        const uint32_t room = min_tok_room(std::min<uint32_t>(
                            {cfg_.spec.suffix_max_k, 15u,
                             cfg_.max_model_len - dt.pos0 - 1u,
                             gen_rem - 1u}));
                        if (room >= 1u) {
                            suffix_k = sc.suffix->propose(suffix_draft, room);
                        }
                    }

                    if (suffix_k >= 1u) {
                        SpecStepOutcome outcome{};
                        Status vst = graph_->run_spec_verify_step(
                            *dt.kv_slot,
                            dt.last_token,
                            dt.pos0,
                            suffix_draft,
                            /*draft_probs=*/nullptr,
                            suffix_k,
                            dt.sampling,
                            gmask_ptr,
                            gmask_words,
                            sc.generated_tokens,
                            &outcome,
                            /*out_trace=*/nullptr,
                            /*capture_taps=*/allow_dflash && !sc.dflash_desynced);
                        if (!vst.ok()) {
                            fail_request(dt.request_id, vst);
                            continue;
                        }
                        sc.suffix->record_outcome(outcome.draft_proposed, outcome.draft_accepted);
                        adaptive_spec_.update(suffix_k + 1u, outcome.step_ms);
                        advance_sidecar_tokens(sc, outcome.emitted_tokens.data(),
                                               static_cast<uint32_t>(outcome.emitted_tokens.size()));
                        (void)scheduler_->commit_decode_tokens(
                            dt.slot_id,
                            outcome.emitted_tokens.data(),
                            static_cast<uint32_t>(outcome.emitted_tokens.size()),
                            outcome.draft_proposed,
                            outcome.draft_accepted,
                            /*from_suffix_automaton=*/true,
                            outcome.ring_rows_written);
                    } else if (allow_dflash && !sc.dflash_desynced && !sc.has_grammar && dt.sampling.logit_bias.empty() &&
                               (dt.sampling.temperature == 0.0f || cfg_.spec.sampled_spec) &&
                               gen_rem > 1u && min_tok_room(1u) > 0u &&
                               dt.pos0 + 2u < cfg_.max_model_len) {
                        // Stage-1 QAT DFlash2 block-diffusion linear / tree speculative decode
                        const uint32_t room = min_tok_room(std::min<uint32_t>(
                            {cfg_.spec.max_draft_k, kDFlashMaxDraft,
                             cfg_.max_model_len - dt.pos0 - 1u,
                             gen_rem - 1u}));
                        const float cut_ov  = runtime_cut_override_.load(std::memory_order_relaxed);
                        const float eff_cut = (cut_ov >= 0.0f) ? cut_ov : adaptive_spec_.recommended_cut(cfg_.spec);
                        const bool use_tree = (cfg_.spec.mode == SpecMode::DFlash2Tree);

                        SpecStepOutcome outcome{};
                        Status dst = graph_->run_dflash_step(
                            *dt.kv_slot,
                            dt.last_token,
                            dt.pos0,
                            room,
                            use_tree,
                            cfg_.spec.per_step_tau,
                            eff_cut,
                            dt.sampling,
                            gmask_ptr,
                            gmask_words,
                            sc.generated_tokens,
                            &outcome);
                        if (!dst.ok()) {
                            fail_request(dt.request_id, dst);
                            continue;
                        }
                        adaptive_spec_.update(outcome.draft_proposed + 1u, outcome.step_ms);
                        advance_sidecar_tokens(sc, outcome.emitted_tokens.data(),
                                               static_cast<uint32_t>(outcome.emitted_tokens.size()));
                        (void)scheduler_->commit_decode_tokens(
                            dt.slot_id,
                            outcome.emitted_tokens.data(),
                            static_cast<uint32_t>(outcome.emitted_tokens.size()),
                            outcome.draft_proposed,
                            outcome.draft_accepted,
                            /*from_suffix_automaton=*/false,
                            outcome.ring_rows_written);
                    } else {
                        const auto t_dec0 = std::chrono::steady_clock::now();
                        int32_t next_tok = 0;
                        bool    eos_hit  = false;
                        Status dst = graph_->run_decode_step(
                            *dt.kv_slot,
                            dt.last_token,
                            dt.pos0,
                            dt.sampling,
                            gmask_ptr,
                            gmask_words,
                            sc.generated_tokens,
                            &next_tok,
                            &eos_hit,
                            /*out_trace=*/nullptr,
                            /*capture_taps=*/allow_dflash && !sc.dflash_desynced);
                        if (!dst.ok()) {
                            fail_request(dt.request_id, dst);
                            continue;
                        }
                        const double dec_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_dec0).count();
                        adaptive_spec_.update(1u, dec_ms);
                        advance_sidecar_tokens(sc, &next_tok, 1u);
                        (void)scheduler_->commit_decode_tokens(dt.slot_id, &next_tok, 1u);
                    }
                }
            }

            const double step_sec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_step0).count();
            scheduler_->record_gpu_step_time(step_sec);
        }
    }

    EngineConfig                                       cfg_;
    OwnedDeps                                          deps_;
    std::unique_ptr<InklingGraph>                      graph_;
    std::unique_ptr<cache::ContinuousBatchScheduler>   scheduler_;
    std::vector<SlotSidecar>                           sidecars_;
    ServerInfo                                         server_info_{};
    AdaptiveSpecState                                  adaptive_spec_{};
    BatchDFlashGate                                    batch_dflash_gate_{};
    uint32_t                                           batch_dflash_max_b_{InklingGraph::kDefaultBatchDFlashMaxB};
    bool                                               batch_dflash_auto_{false};
    std::vector<PackedPrefillItem>                     packed_items_;
    std::vector<PendingDFlashIngest>                   valid_deferred_df_;
    std::vector<DFlashBatchItem>                       dflash_batch_items_;
    std::vector<DecodeBatchItem>                       batch_decode_items_;
    std::vector<size_t>                                batch_decode_indices_;

    std::atomic<bool>     ready_{false};
    std::atomic<bool>     running_{false};
    std::atomic<bool>     stop_requested_{false};
    std::atomic<bool>     runtime_spec_enabled_{false};
    std::atomic<float>    runtime_cut_override_{-1.0f};
    std::atomic<uint64_t> next_internal_req_id_{1ULL << 48};
    std::atomic<uint32_t> next_plp_seq_id_{0x70000000u};

    mutable std::mutex                         meta_mu_;
    std::unordered_map<uint64_t, RequestMeta>  request_meta_;

    SubmitGate                                  submit_gate_;
    std::mutex                                  life_mu_;
    std::mutex                                  gpu_mu_;
    std::mutex                                  wake_mu_;
    std::condition_variable                     wake_cv_;
    bool                                        wake_pending_{false};
    std::deque<std::shared_ptr<PromptLogprobsJob>> plp_jobs_;
    std::thread                                 worker_;
};

} // namespace

// ============================================================================
// inkling2::create_inkling2_engine — Full Discrete-VRAM ROCm/HIP Stack Bootstrap
// ============================================================================
namespace inkling2 {

Status create_inkling2_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "inkling2::create_inkling2_engine: null out pointer");
    }
    if (cfg.model_path.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "inkling2::create_inkling2_engine: model_path is empty");
    }
    if (cfg.tp_size > 1u) {
        return Status::Err(ErrorCode::Unsupported,
                           "inkling2::create_inkling2_engine: tensor parallelism (tp_size > 1) is not supported "
                           "for inkling2; use --ep 2 (expert parallel) or --dp 2");
    }

    // Resolve QAT DFlash2 directory BEFORE KVCacheManager::create so per-slot `dflash_kv_rings`
    // (41.3 MiB/slot) are pre-allocated cleanly in VRAM when DFlash2 / DFlash2Tree / Cascade is active.
    EngineConfig cfg_eff = cfg;
    cfg_eff.dflash_model_dir = resolve_dflash_model_dir(cfg);
    const bool wants_dflash =
        (cfg_eff.spec.mode == SpecMode::DFlash2 ||
         cfg_eff.spec.mode == SpecMode::DFlash2Tree ||
         cfg_eff.spec.mode == SpecMode::Cascade);
    const bool require_dflash =
        (cfg_eff.spec.mode == SpecMode::DFlash2 || cfg_eff.spec.mode == SpecMode::DFlash2Tree);
    if (require_dflash && cfg_eff.dflash_model_dir.empty()) {
        return Status::Err(ErrorCode::IoError,
                           "inkling2::create_inkling2_engine: DFlash2 spec mode requested but dflash2-nvfp4-qat directory "
                           "was not found (pass --dflash-model-dir or set MAGNETO_DFLASH_DIR)");
    }

    InklingEngine::OwnedDeps deps{};

    const uint64_t pinned_cap = (cfg_eff.pinned_staging_mb > 0u)
                                    ? (static_cast<uint64_t>(cfg_eff.pinned_staging_mb) << 20)
                                    : kDefaultPinnedCapBytes;
    Status st = HipDevice::create(cfg_eff.device_id, pinned_cap, &deps.device);
    if (!st.ok()) return st;

    // 1. Stream weights into discrete VRAM (never mmap-resident in host RAM).
    const bool wants_ep2 = (cfg_eff.ep_size >= 2u);
    WeightLoadOptions wopts{};
    wopts.require_exact_inkling2_dims = true;
    wopts.verify_xxh64_checksums      = false;
    wopts.require_nonzero_blake3      = false;
    wopts.require_complete_graph      = true;
    wopts.skip_unused_mtp             = cfg_eff.skip_unused_mtp && (cfg_eff.spec.mode != SpecMode::DSpark);
    wopts.unpack_ctrl_bf16            = cfg_eff.unpack_ctrl_bf16;
    wopts.staging_bytes               = 64ULL << 20;
    if (wants_ep2) {
        wopts.ep_rank  = 0u;
        wopts.ep_world = 2u;
    }
    st = DynamoWeightsVram::load(cfg_eff.model_path, deps.device.get(), wopts, &deps.weights);
    if (!st.ok()) return st;

    if (wants_ep2 && !deps.weights->is_fitq()) {
        return Status::Err(ErrorCode::Unsupported,
                           "inkling2::create_inkling2_engine: --ep 2 currently requires a FITQ model checkpoint");
    }

    // 1b. Optional Dual-R9700 PCIe Gen5 P2P EP=2 Peer Bootstrap (GPU 1 holds experts [64..127] + vocab [V0..V))
    if (wants_ep2) {
        const int32_t peer_dev_id = (cfg_eff.ep_peer_device_id >= 0)
                                        ? cfg_eff.ep_peer_device_id
                                        : (cfg_eff.device_id + 1);
        auto peer = std::make_unique<Ep2PeerContext>();
        st = HipDevice::create(peer_dev_id, std::min<uint64_t>(pinned_cap, 128ULL << 20), &peer->device);
        if (!st.ok()) return st;

        st = deps.device->enable_peer_access(peer_dev_id);
        if (!st.ok()) return st;
        st = peer->device->enable_peer_access(cfg_eff.device_id);
        if (!st.ok()) return st;

        WeightLoadOptions peer_wopts = wopts;
        peer_wopts.ep_rank      = 1u;
        peer_wopts.ep_world     = 2u;
        peer_wopts.ep_peer_only = true;
        st = DynamoWeightsVram::load(cfg_eff.model_path, peer->device.get(), peer_wopts, &peer->weights);
        if (!st.ok()) return st;

        st = deps.device->set_current();
        if (!st.ok()) return st;
        st = HipEvent::create(/*enable_timing=*/false, &peer->ev0_ready);
        if (!st.ok()) return st;

        st = peer->device->set_current();
        if (!st.ok()) return st;
        st = HipEvent::create(/*enable_timing=*/false, &peer->ev1_done);
        if (!st.ok()) return st;

        st = deps.device->set_current();
        if (!st.ok()) return st;
        peer->graph_cache = HipGraphCache::create();
        deps.ep2_peer = std::move(peer);
    }

    // 2. Resolve VRAM-aware max prefill chunk rows (4224 default; falls back to 2304 if < 4 GiB
    //    would remain for the full-attention KV page pool) and pre-allocate static `DeviceArena`.
    //    Account accurately for all fixed VRAM consumers allocated after weights:
    //      - `max_num_seqs` per-slot SWA/conv/hot/(optional DFlash2) rings
    //      - GPU ring-snapshot scratch buffer (`ring_snap_dev_buf_`)
    //      - `KVCacheManager` auto-size headroom (`1.5 GiB`)
    //      - `MoeDispatcher` scratch (`288 MiB`: `264 MiB` `deq_scratch_buf_` + aux)
    //      - Optional QAT `DFlash2Drafter` weights + scratch (`448 MiB`)
    HipMemInfo mem_after_weights{};
    (void)deps.device->mem_info(&mem_after_weights);
    const cache::KVPoolGeometry kv_geom =
        cache::KVPoolGeometry::compute(cfg_eff.kv_dtype, cfg_eff.kv_page_tokens);
    const uint64_t per_slot_fixed =
        kv_geom.swa_rings_bytes + kv_geom.conv_rings_bytes + kv_geom.full_hot_bf16_bytes +
        (wants_dflash ? kv_geom.dflash_kv_rings_bytes : 0ULL) + (2ULL << 20);
    const uint64_t slots_fixed_total =
        static_cast<uint64_t>(std::max<uint32_t>(1u, cfg_eff.max_num_seqs)) * per_slot_fixed;
    const uint64_t ring_snap_est =
        (cfg_eff.enable_prefix_cache && cfg_eff.enable_ring_snapshots)
            ? (kv_geom.swa_rings_bytes + kv_geom.conv_rings_bytes + kv_geom.full_hot_bf16_bytes +
               (wants_dflash ? kv_geom.dflash_kv_rings_bytes : 0ULL))
            : 0ULL;
    const uint64_t kv_auto_headroom = 1536ULL << 20; // Matches `kAutoSizeHeadroomBytes` (1.5 GiB)
    const uint64_t moe_disp_est     = 288ULL << 20;  // `deq_scratch_buf_` (264 MiB) + aux
    const bool want_nvfp4_hs = cfg_eff.spec.enable_head_screen && []() {
        const char* env = std::getenv("MAGNETO_NVFP4_HEAD_SCREEN");
        return (env != nullptr && env[0] == '1' && env[1] == '\0');
    }();
    const uint64_t nvfp4_hs_est     = want_nvfp4_hs ? (260ULL << 20) : 0ULL;
    const uint64_t dflash_est       = wants_dflash
                                          ? ((deps.weights->is_fitq() ? 920ULL : 448ULL) << 20)
                                          : 0ULL;
    const uint64_t reserved_extra   =
        slots_fixed_total + ring_snap_est + kv_auto_headroom + moe_disp_est + nvfp4_hs_est + dflash_est;
    const uint32_t eff_chunk_rows = InklingGraph::resolve_max_chunk_rows_for_vram(
        deps.weights->config(), cfg_eff, mem_after_weights.free_bytes, reserved_extra);
    cfg_eff.prefill_chunk = eff_chunk_rows;

    const uint64_t arena_bytes = InklingGraph::required_arena_bytes(
        deps.weights->config(), cfg_eff, eff_chunk_rows);
    st = DeviceArena::create(*deps.device, arena_bytes, &deps.arena);
    if (!st.ok()) return st;

    // 2b. Allocate compact MoE scratch arena on EP=2 peer GPU 1 (~240 MiB at T=4224; zero KV/attn!).
    if (deps.ep2_peer) {
        const DynamoModelDims& md = deps.weights->config().dims;
        const uint64_t T = eff_chunk_rows;
        const uint64_t D = md.hidden_size;
        const uint64_t I = md.intermediate_size;
        const uint64_t Ktop = md.top_k_experts;
        auto a256 = [](uint64_t b) { return (b + kDeviceArenaAlign - 1ULL) & ~(kDeviceArenaAlign - 1ULL); };
        const uint64_t peer_arena_bytes =
            a256(T * D) +
            a256(T * sizeof(float)) +
            a256(T * sizeof(int32_t)) +
            a256(T * Ktop * sizeof(int32_t)) +
            a256(T * Ktop * sizeof(float)) +
            a256(4ULL << 20) +
            a256(2ULL << 20) +
            a256(2ULL * T * Ktop * I * sizeof(uint16_t)) +
            a256(T * Ktop * D * sizeof(uint16_t)) +
            a256(T * D * sizeof(uint16_t)) +
            (4ULL << 20);
        st = DeviceArena::create(*deps.ep2_peer->device, peer_arena_bytes, &deps.ep2_peer->arena);
        if (!st.ok()) return st;
        auto palloc = [&](uint64_t bytes, DeviceView* dv) {
            return deps.ep2_peer->arena->alloc(bytes, kDeviceArenaAlign, dv);
        };
        if (!(st = palloc(T * D, &deps.ep2_peer->a8)).ok()) return st;
        if (!(st = palloc(T * sizeof(float), &deps.ep2_peer->amax)).ok()) return st;
        if (!(st = palloc(T * sizeof(int32_t), &deps.ep2_peer->suma)).ok()) return st;
        if (!(st = palloc(T * Ktop * sizeof(int32_t), &deps.ep2_peer->expert_ids)).ok()) return st;
        if (!(st = palloc(T * Ktop * sizeof(float), &deps.ep2_peer->expert_wts)).ok()) return st;
        if (!(st = palloc(4ULL << 20, &deps.ep2_peer->scratch_deq)).ok()) return st;
        if (!(st = palloc(2ULL << 20, &deps.ep2_peer->moe_meta)).ok()) return st;
        if (!(st = palloc(2ULL * T * Ktop * I * sizeof(uint16_t), &deps.ep2_peer->moe_mid)).ok()) return st;
        if (!(st = palloc(T * Ktop * D * sizeof(uint16_t), &deps.ep2_peer->moe_ypair)).ok()) return st;
        if (!(st = palloc(T * D * sizeof(uint16_t), &deps.ep2_peer->moe_out_bf16)).ok()) return st;
        if (!(st = palloc(256ULL, &deps.ep2_peer->flags_local)).ok()) return st;
        st = deps.ep2_peer->device->set_current();
        if (!st.ok()) return st;
        st = deps.ep2_peer->device->compute_stream().memset_async(deps.ep2_peer->flags_local, 0u, 256ULL);
        if (!st.ok()) return st;
        st = deps.ep2_peer->device->compute_stream().synchronize();
        if (!st.ok()) return st;
        st = deps.device->set_current();
        if (!st.ok()) return st;
    }

    // 3. Initialize HIP KernelRegistry (sizing AttnDispatcher for `eff_chunk_rows`) BEFORE KV auto-sizing.
    st = create_kernel_registry(*deps.device, eff_chunk_rows, &deps.kernels);
    if (!st.ok()) return st;

    // 4. Optional QAT DFlash2 block-diffusion drafter load & target LM head binding (BEFORE KV auto-sizing!).
    if (wants_dflash && !cfg_eff.dflash_model_dir.empty()) {
        auto df = std::make_unique<DFlash2Drafter>();
        st = df->load_and_init(cfg_eff.dflash_model_dir, *deps.device,
                               std::max<uint32_t>(cfg_eff.max_num_seqs, 16u));
        if (!st.ok()) {
            if (require_dflash) return st;
        } else {
            const GlobalWeights& gw = deps.weights->globals();
            const ModelConfig& mcfg = deps.weights->config();
            if (deps.weights->is_fitq()) {
                QuantWeightView fp8_head{};
                Status hst = deps.weights->build_fitq_dflash_fp8_head(
                    *deps.device, deps.device->compute_stream(), &fp8_head,
                    deps.ep2_peer ? deps.ep2_peer->weights.get() : nullptr,
                    deps.ep2_peer ? deps.ep2_peer->device.get() : nullptr);
                if (!hst.ok()) {
                    if (require_dflash) return hst;
                } else {
                    df->bind_target_head(fp8_head);
                }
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
            if (!df->supports_head_kind(df->target_head().quant_kind)) {
                if (require_dflash) {
                    return Status::Err(ErrorCode::Unsupported,
                                       "inkling2::create_inkling2_engine: target LM head QuantKind unsupported by DFlash2Drafter");
                }
            } else {
                deps.dflash = std::move(df);
            }
        }
    }

    // 5. Allocate discrete-VRAM KV slabs (auto-sizes from exact remaining free VRAM after weights/arena/kernels/dflash).
    const Hash256 build_fp = compute_build_fingerprint(deps.weights->config(), cfg_eff);
    st = KVCacheManager::create(*deps.device, cfg_eff, build_fp, &deps.kv_mgr);
    if (!st.ok()) return st;

    // 6. Optional tokenizer load for constrained JSON-Schema grammar compilation.
    if (!cfg_eff.tokenizer_dir.empty() && std::filesystem::exists(cfg_eff.tokenizer_dir)) {
        (void)Tokenizer::load(cfg_eff.tokenizer_dir, &deps.tokenizer);
    }

    auto eng = std::make_unique<InklingEngine>(cfg_eff, std::move(deps));
    st = eng->init();
    if (!st.ok()) return st;

    *out = std::move(eng);
    return Status::Ok();
}

} // namespace inkling2

} // namespace magneto
