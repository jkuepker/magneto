// models/muse_glimmer/src/mg_engine.cpp — MuseGlimmerEngine: `magneto::Engine` facade for
// Muse-Glimmer-1.5-30B-NVFP4 (+ optional DFlash-2 assistant) on AMD RDNA 4 (gfx1201, ROCm/HIP).
// Pure C++20 host TU (zero HIP headers).

#include "mg_device_weights.hpp"
#include "mg_draft_tree.hpp"
#include "mg_graph.hpp"
#include "mg_safety_helpers.hpp"

#include "muse_glimmer/constants.hpp"
#include "muse_glimmer/mg_forward.hpp"
#include "muse_glimmer/muse_glimmer_tokenizer.hpp"
#include "muse_glimmer/weights_muse_glimmer.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define MGE_TRY(expr)                        \
    do {                                     \
        ::magneto::Status _mge_st = (expr);  \
        if (!_mge_st.ok()) return _mge_st;   \
    } while (0)

namespace magneto::muse_glimmer {

Status create_muse_glimmer_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

// Unified request seed resolution for Muse-Glimmer (exported for CPU unit & property tests).
uint64_t resolve_mg_request_seed(const SamplingParams& sp, uint64_t request_id,
                                 uint64_t process_entropy) noexcept {
    return armature::resolve_request_seed(sp, request_id, process_entropy);
}

uint64_t resolve_mg_request_seed(const SamplingParams& sp, uint64_t request_id) noexcept {
    return armature::resolve_request_seed(sp, request_id);
}

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool env_flag_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

int32_t sample_logits(std::span<const float> logits, const SamplingParams& sp, std::mt19937_64& rng) {
    return mg_sample_logits(logits, sp, rng);
}

class MuseGlimmerEngine final : public Engine {
public:
    MuseGlimmerEngine(EngineConfig cfg, std::unique_ptr<HipDevice> dev0,
                      std::unique_ptr<HipDevice> dev1,
                      std::unique_ptr<MuseGlimmerGraph> graph, std::vector<int32_t> eos_ids)
        : cfg_(std::move(cfg)),
          dev_(std::move(dev0)),
          dev1_(std::move(dev1)),
          graph_(std::move(graph)),
          eos_ids_(std::move(eos_ids)),
          spec_enabled_(cfg_.spec.mode == SpecMode::DFlash2 && graph_->has_dflash()) {}

    ~MuseGlimmerEngine() override { stop(); }

    Status start() override {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        if (running_) return Status::Ok();
        stop_requested_.store(false, std::memory_order_release);
        running_ = true;
        worker_  = std::thread([this]() { worker_loop(); });
        ready_.store(true, std::memory_order_release);
        return Status::Ok();
    }

    void stop() override {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            stop_requested_.store(true, std::memory_order_release);
            ready_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();

        std::deque<PendingJob> orphaned;
        {
            std::lock_guard<std::mutex> lk(mu_);
            running_ = false;
            orphaned.swap(queue_);
            waiting_.store(0, std::memory_order_relaxed);
        }
        for (auto& job : orphaned) {
            if (job.cb) {
                TokenStreamEvent ev;
                ev.finish_reason = FinishReason::Cancelled;
                job.cb(ev);
            }
        }
    }

    bool is_ready() const noexcept override { return ready_.load(std::memory_order_acquire); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        MGE_TRY(mg_validate_prompt_tokens(req.prompt_tokens, graph_->config().vocab_size, graph_->max_model_len(),
                                          /*allow_exact_max_len=*/false, "MuseGlimmerEngine"));
        MGE_TRY(mg_validate_json_schema(req.json_schema));
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_ || stop_requested_.load(std::memory_order_acquire)) {
                return Status::Err(ErrorCode::Busy, "MuseGlimmerEngine: not accepting requests");
            }
            if (req.request_id == 0u) {
                req.request_id = next_id_.fetch_add(1u, std::memory_order_relaxed);
            }
            queue_.push_back(PendingJob{std::move(req), std::move(on_event)});
            waiting_.store(queue_.size(), std::memory_order_relaxed);
        }
        cv_.notify_one();
        return Status::Ok();
    }

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override {
        if (!out) return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: null out");
        MGE_TRY(mg_validate_prompt_tokens(prompt_tokens, graph_->config().vocab_size, graph_->max_model_len(),
                                          /*allow_exact_max_len=*/true, "eval_prompt_logprobs"));

        const EvalTicket            ticket(*this); // stops admissions; the worker drops `gpu_mu_` once its slots drain
        std::lock_guard<std::mutex> gpu_lk(gpu_mu_);
        const auto t0 = Clock::now();
        const uint32_t V = graph_->config().vocab_size;
        const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());

        out->prompt_token_ids = prompt_tokens;
        out->rows.assign(P, {});

        graph_->reset_slot(0u);
        uint32_t pos = 0;
        const uint32_t step_rows = std::min<uint32_t>(16u, graph_->prefill_chunk());
        while (pos < P) {
            const uint32_t n = std::min<uint32_t>(step_rows, P - pos);
            MgStepOutput step_out;
            MGE_TRY(graph_->forward_rows(
                0u, std::span<const int32_t>(prompt_tokens.data() + pos, n), pos,
                /*commit_kv=*/true, /*want_logits_all=*/true, /*want_logits_last=*/false,
                /*want_argmax_all=*/false, /*want_taps=*/false, &step_out));

            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t target_idx = pos + r + 1u;
                if (target_idx >= P) break;
                const float* row_logits = step_out.logits_f32.data() + static_cast<size_t>(r) * V;
                mg_compute_prompt_logprobs_row(std::span<const float>(row_logits, V), top_k,
                                               prompt_tokens[target_idx], &out->rows[target_idx]);
            }
            pos += n;
        }
        out->eval_ms = ms_since(t0);
        return Status::Ok();
    }

    Status set_runtime_ab_flags(bool spec_enabled, bool /*head_screen_enabled*/, float /*cut_override*/) override {
        spec_enabled_.store(spec_enabled && graph_->has_dflash(), std::memory_order_relaxed);
        return Status::Ok();
    }

    // No head screen or cut override here (both ignored above), so those keep their defaults.
    armature::RuntimeAbFlags runtime_ab_flags() const override {
        armature::RuntimeAbFlags f;
        f.spec_enabled = spec_enabled_.load(std::memory_order_relaxed);
        return f;
    }

    PrometheusSnapshot metrics_snapshot() const override {
        PrometheusSnapshot snap;
        snap.requests_running         = running_reqs_.load(std::memory_order_relaxed);
        snap.requests_waiting         = waiting_.load(std::memory_order_relaxed);
        snap.prompt_tokens_total      = prompt_tokens_total_.load(std::memory_order_relaxed);
        snap.generation_tokens_total  = gen_tokens_total_.load(std::memory_order_relaxed);
        snap.spec_enabled             = spec_enabled_.load(std::memory_order_relaxed);
        snap.spec_draft_tokens_total  = spec_draft_tokens_.load(std::memory_order_relaxed);
        snap.spec_accepted_total      = spec_accepted_tokens_.load(std::memory_order_relaxed);
        snap.spec_drafts_total        = spec_drafts_.load(std::memory_order_relaxed);
        snap.vram_used_bytes          = graph_->vram_bytes();
        snap.vram_total_bytes         = dev_->caps().total_global_mem_bytes +
                                        (dev1_ ? dev1_->caps().total_global_mem_bytes : 0ULL);
        snap.model_arch               = "muse_glimmer";
        snap.tp_size                  = cfg_.tp_size;
        return snap;
    }

    std::vector<SlotStatus> slots_status() const override {
        std::vector<SlotStatus> out(graph_->max_slots());
        for (uint32_t i = 0; i < out.size(); ++i) {
            out[i].id            = i;
            out[i].is_processing = slot_busy_[i].load(std::memory_order_relaxed);
            out[i].n_ctx         = graph_->max_model_len();
        }
        return out;
    }

    ServerInfo server_info() const override {
        ServerInfo info;
        info.model_id           = cfg_.served_model_name;
        info.model_root         = cfg_.model_path;
        info.device_name        = dev_->caps().name;
        info.gcn_arch           = dev_->caps().gcn_arch_name;
        info.weight_tier        = "nvfp4";
        info.draft_tier         = graph_->has_dflash() ? "nvfp4" : "none";
        info.kv_dtype           = "bf16";
        info.spec_mode          = spec_enabled_.load(std::memory_order_relaxed) ? "dflash2" : "off";
        info.dflash_model       = cfg_.dflash_model_dir;
        info.dflash_prec        = graph_->has_dflash() ? "nvfp4" : "";
        info.max_model_len      = graph_->max_model_len();
        info.max_num_seqs       = graph_->max_slots();
        info.prefill_chunk      = graph_->prefill_chunk();
        info.busy_chunk         = graph_->prefill_chunk();
        info.spec_max_k         = std::min<uint32_t>(cfg_.spec.max_draft_k, kDflashMaxDraftK);
        info.device_id          = cfg_.device_id;
        info.hip_graphs_enabled = graph_->hip_graphs_enabled();
        info.model_arch         = "muse_glimmer";
        info.model_type         = "muse_glimmer";
        info.tp_size            = cfg_.tp_size;
        return info;
    }

private:
    struct PendingJob {
        GenerationRequest req;
        TokenCallback     cb;
    };

    // Registers a prompt-logprob evaluation with the worker for its lifetime.
    class EvalTicket {
    public:
        explicit EvalTicket(MuseGlimmerEngine& e) : e_(e) {
            std::lock_guard<std::mutex> lk(e_.mu_);
            ++e_.eval_waiting_;
        }
        ~EvalTicket() {
            {
                std::lock_guard<std::mutex> lk(e_.mu_);
                --e_.eval_waiting_;
                ++e_.evals_done_;
            }
            e_.cv_.notify_one();
        }
        EvalTicket(const EvalTicket&)            = delete;
        EvalTicket& operator=(const EvalTicket&) = delete;

    private:
        MuseGlimmerEngine& e_;
    };

    bool is_stop_token(int32_t tok, const SamplingParams& sp) const noexcept {
        if (!sp.ignore_eos) {
            for (int32_t e : eos_ids_) {
                if (tok == e) return true;
            }
        }
        for (int32_t s : sp.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    }

    // One admitted request. The worker thread owns it from admission until its final event.
    struct ActiveRequest {
        PendingJob job;
        uint32_t   slot  = 0;
        uint64_t   order = 0;       // admission order

        // Fixed at admission.
        uint32_t P                    = 0;
        uint32_t spec_k               = 0;
        uint32_t max_new              = 0;
        bool     finite_pos_temp      = false;
        bool     need_logits          = false;
        bool     tree_enabled         = false;
        bool     context_copy_enabled = false;
        bool     short_vocab_enabled  = false;
        bool     use_spec             = false;
        bool     tap_clip             = false;
        bool     prof_on              = false;

        // Progress.
        uint32_t          pos       = 0;    // rows committed to the slot's KV cache
        uint32_t          generated = 0;
        int32_t           next_tok  = 0;
        bool              done      = false;
        std::mt19937_64   rng;
        MgContextCopy     ctx_copy;
        MgRareTokenEma    rare_ema;
        RequestMetrics    metrics;
        Clock::time_point t_prefill_start;
        Clock::time_point t_decode_start;
        double            prof_prop_ms = 0.0, prof_ver_ms = 0.0, prof_com_ms = 0.0, prof_ing_ms = 0.0;
        std::vector<uint32_t> prof_acc;

        bool prefilling() const noexcept { return pos < P; }
    };

    bool can_speculate(const ActiveRequest& a) const noexcept {
        return a.use_spec && a.max_new - a.generated >= 2u && a.pos + 2u <= graph_->max_model_len();
    }

    // Serves up to `max_slots()` requests at once. `gpu_mu_` is held from the first admission until every slot is free
    // again, so `eval_prompt_logprobs` (which uses slot 0) never meets a live request. A waiting eval stops further
    // admissions; evals and request bursts then alternate, so neither side starves.
    void worker_loop() {
        const uint32_t                              S = graph_->max_slots();
        std::unique_lock<std::mutex>                gpu_lk(gpu_mu_, std::defer_lock);
        std::vector<std::unique_ptr<ActiveRequest>> act(S);
        std::vector<MgSlotView>                     views(S);
        uint32_t n_active         = 0u;
        uint32_t last_slot        = S - 1u;
        uint64_t next_order       = 0u;
        uint64_t evals_seen       = 0u;
        bool     last_was_prefill = false;

        while (true) {
            std::vector<PendingJob> admitted;
            {
                std::unique_lock<std::mutex> lk(mu_);
                const bool idle     = (n_active == 0u);
                auto       stopping = [&]() { return stop_requested_.load(std::memory_order_acquire); };
                auto       can_admit = [&]() {
                    return !queue_.empty() && (eval_waiting_ == 0u || (idle && evals_done_ != evals_seen));
                };
                if (idle) {
                    cv_.wait(lk, [&]() { return stopping() || can_admit(); });
                    if (stopping()) break;
                }
                while (!stopping() && n_active + admitted.size() < S && can_admit()) {
                    admitted.push_back(std::move(queue_.front()));
                    queue_.pop_front();
                }
                if (idle) evals_seen = evals_done_;
                waiting_.store(queue_.size(), std::memory_order_relaxed);
                running_reqs_.fetch_add(admitted.size(), std::memory_order_relaxed);
            }
            if (!gpu_lk.owns_lock()) gpu_lk.lock();

            for (auto& job : admitted) {
                const uint32_t slot = static_cast<uint32_t>(
                    std::find(act.begin(), act.end(), nullptr) - act.begin()); // free slots >= admitted jobs
                act[slot] = begin_request(std::move(job), slot, next_order++);
                slot_busy_[slot].store(true, std::memory_order_relaxed);
                ++n_active;
            }

            for (auto& a : act) {
                if (a && is_cancelled(*a)) finish_cancelled(*a);
            }
            for (uint32_t i = 0; i < S; ++i) {
                const ActiveRequest* a = act[i].get();
                views[i] = (a && !a->done)
                               ? MgSlotView{true, a->prefilling(), a->order, a->generated, can_speculate(*a)}
                               : MgSlotView{};
            }
            const MgStepPlan plan =
                mg_c2r2_plan_step(views, last_was_prefill, last_slot, graph_->batch_decode_supported());
            switch (plan.kind) {
                case MgStepKind::Idle: break;
                case MgStepKind::Prefill: step_prefill(*act[plan.slot]); break;
                case MgStepKind::Solo:
                    last_slot = plan.slot;
                    step_solo(*act[plan.slot]);
                    break;
                case MgStepKind::Batch: step_batch(act); break;
            }
            last_was_prefill = (plan.kind == MgStepKind::Prefill);

            for (uint32_t i = 0; i < S; ++i) {
                if (!act[i] || !act[i]->done) continue;
                act[i].reset();
                slot_busy_[i].store(false, std::memory_order_relaxed);
                running_reqs_.fetch_sub(1, std::memory_order_relaxed);
                --n_active;
            }
            if (n_active == 0u) gpu_lk.unlock();
        }
    }

    bool is_cancelled(const ActiveRequest& a) const noexcept {
        const auto& req = a.job.req;
        return (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) ||
               stop_requested_.load(std::memory_order_acquire);
    }

    void finish_error(ActiveRequest& a, const std::string& msg) {
        a.done = true;
        TokenStreamEvent ev;
        ev.finish_reason = FinishReason::Error;
        ev.error_message = msg;
        if (a.job.cb) a.job.cb(ev);
    }

    void finish_cancelled(ActiveRequest& a) {
        if (a.generated > 0u) {
            emit_tokens(a, {}, FinishReason::Cancelled);
            return;
        }
        a.done = true;
        TokenStreamEvent ev;
        ev.finish_reason = FinishReason::Cancelled;
        if (a.job.cb) a.job.cb(ev);
    }

    // Sends `toks`; any reason other than None ends the request.
    void emit_tokens(ActiveRequest& a, const std::vector<int32_t>& toks, FinishReason fr) {
        TokenStreamEvent ev;
        ev.token_ids     = toks;
        ev.finish_reason = fr;
        if (fr != FinishReason::None) {
            a.done                      = true;
            a.metrics.completion_tokens = a.generated;
            a.metrics.decode_ms         = ms_since(a.t_decode_start);
            ev.metrics                  = a.metrics;
            if (a.prof_on && a.metrics.spec_steps > 0u) print_profile(a);
        }
        if (a.job.cb) a.job.cb(ev);
    }

    static void print_profile(const ActiveRequest& a) {
        const auto& m = a.metrics;
        std::fprintf(stderr,
                     "[mg_prof] steps=%u prop=%u acc=%u | propose=%.1fms (%.2f/step) verify=%.1fms (%.2f/step) "
                     "commit=%.1fms ingest=%.1fms | acc_seq=[",
                     m.spec_steps, m.spec_proposed, m.spec_accepted,
                     a.prof_prop_ms, a.prof_prop_ms / m.spec_steps, a.prof_ver_ms, a.prof_ver_ms / m.spec_steps,
                     a.prof_com_ms, a.prof_ing_ms);
        for (size_t i = 0; i < a.prof_acc.size(); ++i) {
            std::fprintf(stderr, "%s%u", i ? "," : "", a.prof_acc[i]);
        }
        std::fprintf(stderr, "]\n");
    }

    // Records one generated token; returns the reason the request ends with it, or None.
    FinishReason take_token(ActiveRequest& a, int32_t tok) {
        const auto& sp = a.job.req.sampling;
        a.next_tok = tok;
        const bool stop_ok = mg_stop_allowed(a.generated, sp.min_tokens);
        ++a.generated;
        gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);
        a.rare_ema.observe(tok);
        if (a.use_spec && a.context_copy_enabled) a.ctx_copy.push(tok);
        if (stop_ok && is_stop_token(tok, sp)) return FinishReason::Stop;
        if (a.generated >= a.max_new) return FinishReason::Length;
        return FinishReason::None;
    }

    std::unique_ptr<ActiveRequest> begin_request(PendingJob job, uint32_t slot, uint64_t order) {
        auto a   = std::make_unique<ActiveRequest>();
        a->job   = std::move(job);
        a->slot  = slot;
        a->order = order;
        const auto& req = a->job.req;
        const auto& sp  = req.sampling;
        a->t_prefill_start = Clock::now();

        a->P = static_cast<uint32_t>(req.prompt_tokens.size());
        const uint32_t max_df_k = graph_->dflash_max_draft_k();
        // MAGNETO_MG_DRAFT_TREE: 0 = off, 1 (default) = 16-node tree at T > 0 (+43.9% measured) + linear k=15 at T == 0
        // (preserves 180.6 tok/s edit / 99.4 tok/s code), 2/always = 16-node tree at both T == 0 and T > 0.
        const uint32_t tree_mode = []() -> uint32_t {
            const char* v = std::getenv("MAGNETO_MG_DRAFT_TREE");
            if (!v || v[0] == '\0') return 1u;
            if (std::string_view(v) == "always") return 2u;
            if (v[0] == '0' && v[1] == '\0') return 0u;
            if (v[0] == '2' && v[1] == '\0') return 2u;
            return 1u;
        }();
        a->finite_pos_temp      = (sp.temperature > 0.0f) && std::isfinite(sp.temperature);
        a->need_logits          = a->finite_pos_temp || !sp.logit_bias.empty();
        a->tree_enabled         = (tree_mode >= 2u) || (tree_mode == 1u && a->finite_pos_temp);
        a->context_copy_enabled = env_flag_default_on("MAGNETO_MG_CONTEXT_COPY");
        // Opt-in (=0 default): Muse-Glimmer's o200k-style vocab places code/indent merges >= 98304 (-9.9% T=0 code).
        a->short_vocab_enabled = []() -> bool {
            const char* v = std::getenv("MAGNETO_MG_DF_SHORT_VOCAB");
            return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
        }();
        const bool allow_temp = (!a->finite_pos_temp) || a->tree_enabled;
        a->use_spec = spec_enabled_.load(std::memory_order_relaxed) && max_df_k > 0u &&
                      allow_temp && sp.logit_bias.empty();
        a->spec_k   = a->use_spec ? std::clamp(cfg_.spec.max_draft_k, 1u, max_df_k) : 0u;
        // [C2R1] DFlash-2 never reads prompt rows older than its sliding window: skip tapping / ingesting them.
        a->tap_clip = mg_c2r1_enabled("MAGNETO_NO_MG_C2R1_TAP_CLIP");
        a->max_new  = std::min<uint32_t>(sp.max_tokens, graph_->max_model_len() - a->P);
        const char* prof_env = std::getenv("MAGNETO_MG_PROFILE");
        a->prof_on = prof_env && prof_env[0] != '\0' && !(prof_env[0] == '0' && prof_env[1] == '\0');

        graph_->reset_slot(slot);
        a->rng.seed(resolve_mg_request_seed(sp, req.request_id));
        if (a->use_spec && a->context_copy_enabled) a->ctx_copy.reset(req.prompt_tokens);
        return a;
    }

    // Runs the next prompt chunk. Chunks depend only on the prompt, never on other slots. The last one emits a token.
    void step_prefill(ActiveRequest& a) {
        const auto&    req     = a.job.req;
        const uint32_t n       = std::min<uint32_t>(graph_->prefill_chunk(), a.P - a.pos);
        const bool     is_last = (a.pos + n == a.P);
        const MgTapClip clip   = mg_c2r1_tap_clip(a.P, graph_->dflash_window(), a.pos, n, a.tap_clip);
        const bool      taps   = a.use_spec && clip.count > 0u;
        MgStepOutput    last_prefill;
        Status st = graph_->forward_rows(
            a.slot, std::span<const int32_t>(req.prompt_tokens.data() + a.pos, n), a.pos,
            /*commit_kv=*/true, /*want_logits_all=*/false, /*want_logits_last=*/is_last && a.need_logits,
            /*want_argmax_all=*/false, /*want_taps=*/taps, is_last ? &last_prefill : nullptr,
            /*tree_depths=*/{}, /*tree_ancestors=*/{}, /*tap_row_begin=*/taps ? clip.skip : 0u);
        if (st.ok() && taps) st = graph_->dflash_ingest(a.slot, a.pos + clip.skip, clip.count);
        if (!st.ok()) {
            finish_error(a, st.message);
            return;
        }
        a.pos += n;
        if (!is_last) return;

        a.metrics.prompt_tokens = a.P;
        a.metrics.prompt_ms     = ms_since(a.t_prefill_start);
        prompt_tokens_total_.fetch_add(a.P, std::memory_order_relaxed);
        a.t_decode_start = Clock::now();
        if (a.max_new == 0u) {
            emit_tokens(a, {}, FinishReason::Length);
            return;
        }
        const int32_t tok = a.need_logits ? sample_logits(last_prefill.logits_f32, req.sampling, a.rng)
                                          : last_prefill.argmax_ids[0];
        emit_tokens(a, {tok}, take_token(a, tok));
    }

    // One decode step of a single request: DFlash-2 16-node tree / ContextCopy speculative verify when it applies, else a
    // plain R=1 row. 100% bitwise exact at T=0 and zero-bias exact at any T > 0.
    void step_solo(ActiveRequest& a) {
        if (can_speculate(a)) {
            bool         stepped = false;
            const Status st      = step_speculative(a, &stepped);
            if (!st.ok()) finish_error(a, st.message);
            if (!st.ok() || stepped) return;
        }
        MgStepOutput step_out;
        Status st = graph_->forward_rows(
            a.slot, std::span<const int32_t>(&a.next_tok, 1u), a.pos,
            /*commit_kv=*/true, /*want_logits_all=*/false, /*want_logits_last=*/a.need_logits,
            /*want_argmax_all=*/false, /*want_taps=*/a.use_spec, &step_out);
        if (st.ok() && a.use_spec) st = graph_->dflash_ingest(a.slot, a.pos, 1u);
        if (!st.ok()) {
            finish_error(a, st.message);
            return;
        }
        ++a.pos;
        const int32_t tok = a.need_logits ? sample_logits(step_out.logits_f32, a.job.req.sampling, a.rng)
                                          : step_out.argmax_ids[0];
        emit_tokens(a, {tok}, take_token(a, tok));
    }

    // One plain row for every decoding request. Each row has the same bits as a solo plain step. Drafter rings are kept
    // up to date, so a request can go back to speculating when its neighbours finish.
    void step_batch(std::vector<std::unique_ptr<ActiveRequest>>& act) {
        std::array<ActiveRequest*, kMgMaxSlots> reqs{};
        std::array<uint32_t, kMgMaxSlots>       slots{}, positions{};
        std::array<int32_t, kMgMaxSlots>        tokens{};
        uint32_t m           = 0u;
        bool     want_logits = false, want_taps = false;
        for (auto& p : act) { // ascending slots
            if (!p || p->done || p->prefilling()) continue;
            reqs[m]      = p.get();
            slots[m]     = p->slot;
            tokens[m]    = p->next_tok;
            positions[m] = p->pos;
            want_logits |= p->need_logits;
            want_taps   |= p->use_spec;
            ++m;
        }
        const std::span<const uint32_t> slot_v(slots.data(), m), pos_v(positions.data(), m);
        MgStepOutput step_out;
        Status st = graph_->forward_batch(slot_v, std::span<const int32_t>(tokens.data(), m), pos_v, want_logits,
                                          want_taps, &step_out);
        if (st.ok() && want_taps) st = graph_->dflash_ingest_batch(slot_v, pos_v);
        const uint32_t V = graph_->config().vocab_size;
        for (uint32_t r = 0; r < m; ++r) {
            ActiveRequest& a = *reqs[r];
            if (!st.ok()) {
                finish_error(a, st.message);
                continue;
            }
            ++a.pos;
            const int32_t tok =
                a.need_logits ? sample_logits(std::span<const float>(step_out.logits_f32.data() + size_t{r} * V, V),
                                              a.job.req.sampling, a.rng)
                              : step_out.argmax_ids[r];
            emit_tokens(a, {tok}, take_token(a, tok));
        }
    }

    // Draft + verify + commit. `*stepped` stays false when the drafter has nothing to propose (take a plain step then).
    Status step_speculative(ActiveRequest& a, bool* stepped) {
        const auto&    sp         = a.job.req.sampling;
        const uint32_t V          = graph_->config().vocab_size;
        const bool     is_sampled = a.finite_pos_temp;
        const uint32_t max_nodes  = std::min<uint32_t>(
            {1u + a.spec_k, a.max_new - a.generated, graph_->max_model_len() - a.pos});
        const uint32_t k_req = max_nodes - 1u;

        MgDFlashTree tree;
        bool used_copy = false;
        bool use_tree_verify = false;
        const auto t_p0 = Clock::now();

        std::vector<int32_t> copied_ids;
        if (a.context_copy_enabled && a.ctx_copy.propose(k_req, &copied_ids)) {
            used_copy = true;
            tree = MgDFlashTree::from_linear(a.next_tok, copied_ids, a.pos);
        } else {
            const bool use_full_vocab = (!a.short_vocab_enabled) || a.rare_ema.needs_full_vocab();
            if (a.tree_enabled && (max_nodes == MgDFlashTree::kMaxNodes || is_sampled)) {
                MgDFlashLattice lattice;
                MGE_TRY(graph_->dflash_propose_lattice(a.slot, a.pos, a.next_tok, k_req, use_full_vocab, &lattice));
                tree = MgDFlashTree::build(a.next_tok, lattice, max_nodes, a.pos);
                use_tree_verify = true;
            } else {
                MgDFlashDraft draft;
                MGE_TRY(graph_->dflash_propose(a.slot, a.pos, a.next_tok, k_req, &draft, use_full_vocab));
                if (draft.k > 0u) tree = MgDFlashTree::from_linear(a.next_tok, draft.ids, a.pos);
            }
        }
        if (a.prof_on) a.prof_prop_ms += ms_since(t_p0);
        if (tree.size() <= 1u) return Status::Ok();

        MgStepOutput ver_out;
        const auto t_v0 = Clock::now();
        const std::span<const uint32_t> td =
            use_tree_verify ? std::span<const uint32_t>(tree.depths) : std::span<const uint32_t>{};
        const std::span<const uint32_t> ta =
            use_tree_verify ? std::span<const uint32_t>(tree.ancestors) : std::span<const uint32_t>{};
        MGE_TRY(graph_->forward_rows(
            a.slot, tree.ids, a.pos,
            /*commit_kv=*/false, /*want_logits_all=*/is_sampled, /*want_logits_last=*/false,
            /*want_argmax_all=*/!is_sampled, /*want_taps=*/true, &ver_out, td, ta));
        if (a.prof_on) a.prof_ver_ms += ms_since(t_v0);

        // Exact tree/chain walk: argmax at T=0, exact target sample_logits at T>0.
        const MgTreeFollowResult follow_res = tree.follow([&](uint32_t row) -> int32_t {
            if (!is_sampled) return ver_out.argmax_ids[row];
            const float* row_logits = ver_out.logits_f32.data() + static_cast<size_t>(row) * V;
            return sample_logits(std::span<const float>(row_logits, V), sp, a.rng);
        });

        const uint32_t n_commit = static_cast<uint32_t>(follow_res.path.size());
        const uint32_t accepted = n_commit - 1u;
        const uint32_t proposed = tree.size() - 1u;
        if (used_copy) a.ctx_copy.observe(accepted);

        const auto t_c0 = Clock::now();
        MGE_TRY(graph_->commit_verify_path_kv(a.slot, a.pos, follow_res.path));
        if (a.prof_on) a.prof_com_ms += ms_since(t_c0);
        const auto t_i0 = Clock::now();
        MGE_TRY(graph_->dflash_ingest_path(a.slot, a.pos, follow_res.path));
        if (a.prof_on) {
            a.prof_ing_ms += ms_since(t_i0);
            a.prof_acc.push_back(accepted);
        }
        a.pos += n_commit;
        *stepped = true;

        a.metrics.spec_steps += 1;
        a.metrics.spec_proposed += proposed;
        a.metrics.spec_accepted += accepted;
        spec_drafts_.fetch_add(1, std::memory_order_relaxed);
        spec_draft_tokens_.fetch_add(proposed, std::memory_order_relaxed);
        spec_accepted_tokens_.fetch_add(accepted, std::memory_order_relaxed);

        std::vector<int32_t> emitted;
        emitted.reserve(n_commit);
        FinishReason fr = FinishReason::None;
        for (uint32_t i = 0; i < n_commit && fr == FinishReason::None; ++i) {
            emitted.push_back((i + 1u < n_commit) ? tree.ids[follow_res.path[i + 1u]] : follow_res.next_id);
            fr = take_token(a, emitted.back());
        }
        emit_tokens(a, emitted, fr);
        return Status::Ok();
    }

    EngineConfig                      cfg_;
    std::unique_ptr<HipDevice>        dev_;
    std::unique_ptr<HipDevice>        dev1_;
    std::unique_ptr<MuseGlimmerGraph> graph_;
    std::vector<int32_t>              eos_ids_;

    std::atomic<bool>     ready_{false};
    std::atomic<bool>     spec_enabled_{false};
    std::atomic<uint64_t> next_id_{1};
    std::atomic<uint64_t> running_reqs_{0};
    std::atomic<uint64_t> waiting_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> gen_tokens_total_{0};
    std::atomic<uint64_t> spec_drafts_{0};
    std::atomic<uint64_t> spec_draft_tokens_{0};
    std::atomic<uint64_t> spec_accepted_tokens_{0};

    std::mutex              lifecycle_mu_;
    std::mutex              mu_;
    std::mutex              gpu_mu_;
    std::condition_variable cv_;
    std::deque<PendingJob>  queue_;
    uint64_t                eval_waiting_ = 0; // guarded by mu_
    uint64_t                evals_done_   = 0; // guarded by mu_
    std::array<std::atomic<bool>, kMgMaxSlots> slot_busy_{};
    bool                    running_ = false;
    std::atomic<bool>       stop_requested_{false};
    std::thread             worker_;
};

} // namespace

Status create_muse_glimmer_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "create_muse_glimmer_engine: null out");
    if (cfg.tp_size != 1u && cfg.tp_size != 2u) {
        return Status::Err(ErrorCode::Unsupported, "MuseGlimmerEngine: supports tp_size=1 or tp_size=2");
    }

    MuseGlimmerOpenOptions open_opts;
    open_opts.tp               = cfg.tp_size;
    open_opts.require_contract = false; // allows tiny test checkpoints as well as full 30B contract
    MuseGlimmerCheckpoint ckpt;
    MGE_TRY(open_muse_glimmer_checkpoint(cfg.model_path, open_opts, &ckpt));

    std::unique_ptr<HipDevice> dev0;
    MGE_TRY(HipDevice::create(cfg.device_id, uint64_t(cfg.pinned_staging_mb) << 20, &dev0));

    MgGraphOptions gopts;
    gopts.max_slots       = mg_effective_max_slots(
        cfg.max_num_seqs,
        /*multi_slot_active=*/cfg.tp_size == 2u && ckpt.config.head_dim == 128u && mg_c2r2_flags_from_env().multislot);
    gopts.max_model_len   = std::max(cfg.max_model_len, ckpt.config.sliding_window);
    // [C2R1] 4096-row prefill chunks (MAGNETO_NO_MG_C2R1_CHUNK4K=1: cap 1024); the graph VRAM-guards the final value.
    gopts.prefill_chunk   = mg_c2r1_engine_prefill_chunk(cfg.prefill_chunk, EngineConfig{}.prefill_chunk,
                                                         mg_c2r1_enabled("MAGNETO_NO_MG_C2R1_CHUNK4K"));
    gopts.max_verify_rows = 16u;

    std::unique_ptr<HipDevice>        dev1;
    std::unique_ptr<MuseGlimmerGraph> graph;

    if (cfg.tp_size == 1u) {
        MgDeviceTargetWeights dev_w;
        MGE_TRY(upload_muse_glimmer_weights(ckpt, /*rank=*/0u, *dev0, &dev_w));

        std::unique_ptr<MgDFlashDeviceWeights> df_w;
        if (!cfg.dflash_model_dir.empty()) {
            MGE_TRY(dev0->set_current());
            df_w = std::make_unique<MgDFlashDeviceWeights>();
            MGE_TRY(load_muse_glimmer_dflash_weights(cfg.dflash_model_dir, *dev0, df_w.get()));
        }
        MGE_TRY(MuseGlimmerGraph::create(*dev0, std::move(dev_w), std::move(df_w), gopts, &graph));
    } else {
        const int32_t peer_id = (cfg.tp_peer_device_id >= 0) ? cfg.tp_peer_device_id : (cfg.device_id + 1);
        if (peer_id == cfg.device_id) {
            return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerEngine: tp=2 peer device matches primary");
        }
        MGE_TRY(HipDevice::create(peer_id, uint64_t(cfg.pinned_staging_mb) << 20, &dev1));
        MGE_TRY(dev0->enable_peer_access(peer_id));
        MGE_TRY(dev1->enable_peer_access(cfg.device_id));

        MgDeviceTargetWeights w0, w1;
        auto f0 = std::async(std::launch::async, [&]() { return upload_muse_glimmer_weights(ckpt, 0u, *dev0, &w0); });
        auto f1 = std::async(std::launch::async, [&]() { return upload_muse_glimmer_weights(ckpt, 1u, *dev1, &w1); });
        Status s0 = f0.get();
        Status s1 = f1.get();
        if (!s0.ok()) return s0;
        if (!s1.ok()) return s1;

        std::unique_ptr<MgDFlashDeviceWeights> df_w;
        if (!cfg.dflash_model_dir.empty()) {
            MGE_TRY(dev0->set_current());
            df_w = std::make_unique<MgDFlashDeviceWeights>();
            MGE_TRY(load_muse_glimmer_dflash_weights(cfg.dflash_model_dir, *dev0, df_w.get()));
        }
        MGE_TRY(MuseGlimmerGraph::create_tp2(*dev0, *dev1, std::move(w0), std::move(w1),
                                             std::move(df_w), gopts, &graph));
    }

    std::vector<int32_t> eos_ids = {200001, 200008}; // <|end_of_text|>, <|eot|>
    *out = std::make_unique<MuseGlimmerEngine>(cfg, std::move(dev0), std::move(dev1),
                                               std::move(graph), std::move(eos_ids));
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
