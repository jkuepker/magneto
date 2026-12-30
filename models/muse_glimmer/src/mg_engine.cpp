// models/muse_glimmer/src/mg_engine.cpp — MuseGlimmerEngine: `magneto::Engine` facade for
// Muse-Glimmer-1.5-30B-NVFP4 (+ optional DFlash-2 assistant) on AMD RDNA 4 (gfx1201, ROCm/HIP).
// Pure C++20 host TU (zero HIP headers).

#include "mg_device_weights.hpp"
#include "mg_draft_tree.hpp"
#include "mg_graph.hpp"

#include "muse_glimmer/constants.hpp"
#include "muse_glimmer/mg_forward.hpp"
#include "muse_glimmer/muse_glimmer_tokenizer.hpp"
#include "muse_glimmer/weights_muse_glimmer.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <algorithm>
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
    const uint32_t V = static_cast<uint32_t>(logits.size());
    if (V == 0u) return 0;

    // Apply optional logit bias into a local copy only when needed.
    std::vector<float> adj;
    const float* vals = logits.data();
    if (!sp.logit_bias.empty()) {
        adj.assign(logits.begin(), logits.end());
        for (const auto& [tid, bias] : sp.logit_bias) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) adj[static_cast<uint32_t>(tid)] += bias;
        }
        vals = adj.data();
    }

    if (sp.temperature <= 0.0f) {
        float   best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = 0;
        for (uint32_t i = 0; i < V; ++i) {
            float v = vals[i];
            if (std::isnan(v)) v = -std::numeric_limits<float>::infinity();
            if (v > best_v) {
                best_v = v;
                best_i = static_cast<int32_t>(i);
            }
        }
        return best_i;
    }

    const float inv_t = 1.0f / sp.temperature;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(V);
    float max_v = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < V; ++i) {
        float v = vals[i];
        if (!std::isfinite(v)) continue;
        v *= inv_t;
        if (v > max_v) max_v = v;
        cand.emplace_back(v, static_cast<int32_t>(i));
    }
    if (cand.empty()) return 0;

    const size_t k_lim = (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < cand.size())
                             ? static_cast<size_t>(sp.top_k)
                             : cand.size();
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k_lim), cand.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                      });
    cand.resize(k_lim);

    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - max_v));
        sum += probs[i];
    }
    if (sum <= 0.0) return cand[0].second;
    for (double& p : probs) p /= sum;

    // Apply min_p and top_p truncation.
    const double p0 = probs[0];
    size_t keep = cand.size();
    double cum  = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        if (i > 0 && sp.min_p > 0.0f && probs[i] < static_cast<double>(sp.min_p) * p0) {
            keep = i;
            break;
        }
        cum += probs[i];
        if (sp.top_p < 1.0f && cum >= static_cast<double>(sp.top_p)) {
            keep = i + 1;
            break;
        }
    }
    keep = std::max<size_t>(1, keep);
    double keep_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];

    std::uniform_real_distribution<double> uni(0.0, keep_sum);
    double r = uni(rng);
    for (size_t i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) return cand[i].second;
    }
    return cand[keep - 1].second;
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
        if (req.prompt_tokens.empty()) {
            return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerEngine: empty prompt");
        }
        if (req.prompt_tokens.size() >= graph_->max_model_len()) {
            return Status::Err(ErrorCode::ContextOverflow, "MuseGlimmerEngine: prompt exceeds max_model_len");
        }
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
        if (prompt_tokens.empty()) {
            return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: empty prompt");
        }
        if (prompt_tokens.size() > graph_->max_model_len()) {
            return Status::Err(ErrorCode::ContextOverflow, "eval_prompt_logprobs: exceeds max_model_len");
        }

        std::lock_guard<std::mutex> gpu_lk(gpu_mu_);
        const auto t0 = Clock::now();
        const uint32_t V = graph_->config().vocab_size;
        const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
        const uint32_t K = std::min<uint32_t>(top_k == 0u ? 1u : top_k, V);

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
                float max_v = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0; v < V; ++v) max_v = std::max(max_v, row_logits[v]);
                double sum_exp = 0.0;
                for (uint32_t v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(row_logits[v] - max_v));
                const double lse = static_cast<double>(max_v) + std::log(sum_exp);

                std::vector<std::pair<float, int32_t>> top(V);
                for (uint32_t v = 0; v < V; ++v) top[v] = {row_logits[v], static_cast<int32_t>(v)};
                std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(K), top.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                                  });

                auto& dst = out->rows[target_idx];
                dst.reserve(K + 1u);
                const int32_t actual = prompt_tokens[target_idx];
                bool seen_actual = false;
                for (uint32_t i = 0; i < K; ++i) {
                    dst.push_back(LogprobEntry{top[i].second, static_cast<float>(top[i].first - lse),
                                               static_cast<int32_t>(i + 1u)});
                    if (top[i].second == actual) seen_actual = true;
                }
                if (!seen_actual && actual >= 0 && static_cast<uint32_t>(actual) < V) {
                    const float av = row_logits[static_cast<uint32_t>(actual)];
                    int32_t rank = 1;
                    for (uint32_t v = 0; v < V; ++v) {
                        if (row_logits[v] > av || (row_logits[v] == av && static_cast<int32_t>(v) < actual)) ++rank;
                    }
                    dst.push_back(LogprobEntry{actual, static_cast<float>(av - lse), rank});
                }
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
        SlotStatus s;
        s.id            = 0;
        s.is_processing = running_reqs_.load(std::memory_order_relaxed) > 0;
        s.n_ctx         = graph_->max_model_len();
        return {s};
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

    void worker_loop() {
        while (true) {
            PendingJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_requested_.load(std::memory_order_acquire) || !queue_.empty(); });
                if (stop_requested_.load(std::memory_order_acquire)) break;
                job = std::move(queue_.front());
                queue_.pop_front();
                waiting_.store(queue_.size(), std::memory_order_relaxed);
            }
            running_reqs_.fetch_add(1, std::memory_order_relaxed);
            run_job(job);
            running_reqs_.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void run_job(const PendingJob& job) {
        std::lock_guard<std::mutex> gpu_lk(gpu_mu_);
        const auto& req = job.req;
        const auto& sp  = req.sampling;
        const auto  t_prefill_start = Clock::now();

        auto emit_error = [&](const std::string& msg) {
            TokenStreamEvent ev;
            ev.finish_reason = FinishReason::Error;
            ev.error_message = msg;
            if (job.cb) job.cb(ev);
        };

        auto is_cancelled = [&]() {
            return (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) ||
                   stop_requested_.load(std::memory_order_acquire);
        };

        const uint32_t P = static_cast<uint32_t>(req.prompt_tokens.size());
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
        const bool tree_enabled         = (tree_mode >= 2u) || (tree_mode == 1u && sp.temperature > 0.0f);
        const bool context_copy_enabled = env_flag_default_on("MAGNETO_MG_CONTEXT_COPY");
        // Opt-in (=0 default): Muse-Glimmer's o200k-style vocab places code/indent merges >= 98304 (-9.9% T=0 code).
        const bool short_vocab_enabled  = []() -> bool {
            const char* v = std::getenv("MAGNETO_MG_DF_SHORT_VOCAB");
            return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
        }();
        const bool allow_temp           = (sp.temperature <= 0.0f) || tree_enabled;
        const bool use_spec = spec_enabled_.load(std::memory_order_relaxed) && max_df_k > 0u &&
                              allow_temp && sp.logit_bias.empty() && req.json_schema.empty();
        const uint32_t spec_k = use_spec ? std::clamp(cfg_.spec.max_draft_k, 1u, max_df_k) : 0u;

        graph_->reset_slot(0u);
        const uint64_t resolved_seed = resolve_mg_request_seed(sp, req.request_id);
        std::mt19937_64 rng(resolved_seed);
        MgContextCopy ctx_copy;
        if (use_spec && context_copy_enabled) {
            ctx_copy.reset(req.prompt_tokens);
        }
        MgRareTokenEma rare_ema;

        // 1. Chunked Prefill.
        MgStepOutput last_prefill;
        uint32_t pos = 0;
        const uint32_t chunk_sz = graph_->prefill_chunk();
        while (pos < P) {
            if (is_cancelled()) {
                TokenStreamEvent ev;
                ev.finish_reason = FinishReason::Cancelled;
                if (job.cb) job.cb(ev);
                return;
            }
            const uint32_t n       = std::min<uint32_t>(chunk_sz, P - pos);
            const bool     is_last = (pos + n == P);
            const bool     need_logits = is_last && (sp.temperature > 0.0f || !sp.logit_bias.empty());
            Status st = graph_->forward_rows(
                0u, std::span<const int32_t>(req.prompt_tokens.data() + pos, n), pos,
                /*commit_kv=*/true, /*want_logits_all=*/false, /*want_logits_last=*/need_logits,
                /*want_argmax_all=*/false, /*want_taps=*/use_spec, is_last ? &last_prefill : nullptr);
            if (!st.ok()) {
                emit_error(st.message);
                return;
            }
            if (use_spec) {
                st = graph_->dflash_ingest(0u, pos, n);
                if (!st.ok()) {
                    emit_error(st.message);
                    return;
                }
            }
            pos += n;
        }

        RequestMetrics metrics;
        metrics.prompt_tokens = P;
        metrics.prompt_ms     = ms_since(t_prefill_start);
        prompt_tokens_total_.fetch_add(P, std::memory_order_relaxed);

        const auto t_decode_start = Clock::now();
        int32_t next_tok = (sp.temperature <= 0.0f && sp.logit_bias.empty())
                               ? last_prefill.argmax_ids[0]
                               : sample_logits(last_prefill.logits_f32, sp, rng);

        const uint32_t max_new = std::min<uint32_t>(sp.max_tokens, graph_->max_model_len() - P);
        uint32_t generated = 0;

        const char* prof_env = std::getenv("MAGNETO_MG_PROFILE");
        const bool  prof_on  = prof_env && prof_env[0] != '\0' && !(prof_env[0] == '0' && prof_env[1] == '\0');
        double      prof_prop_ms = 0.0, prof_ver_ms = 0.0, prof_com_ms = 0.0, prof_ing_ms = 0.0;
        std::vector<uint32_t> prof_acc;

        auto emit_tokens = [&](const std::vector<int32_t>& toks, FinishReason fr) {
            TokenStreamEvent ev;
            ev.token_ids     = toks;
            ev.finish_reason = fr;
            if (fr != FinishReason::None) {
                metrics.completion_tokens = generated;
                metrics.decode_ms         = ms_since(t_decode_start);
                ev.metrics                = metrics;
                if (prof_on && metrics.spec_steps > 0u) {
                    std::fprintf(stderr,
                                 "[mg_prof] steps=%u prop=%u acc=%u | propose=%.1fms (%.2f/step) verify=%.1fms (%.2f/step) "
                                 "commit=%.1fms ingest=%.1fms | acc_seq=[",
                                 metrics.spec_steps, metrics.spec_proposed, metrics.spec_accepted,
                                 prof_prop_ms, prof_prop_ms / metrics.spec_steps,
                                 prof_ver_ms, prof_ver_ms / metrics.spec_steps,
                                 prof_com_ms, prof_ing_ms);
                    for (size_t i = 0; i < prof_acc.size(); ++i) {
                        std::fprintf(stderr, "%s%u", i ? "," : "", prof_acc[i]);
                    }
                    std::fprintf(stderr, "]\n");
                }
            }
            if (job.cb) job.cb(ev);
        };

        // Emit first token from prefill.
        if (max_new == 0u) {
            emit_tokens({}, FinishReason::Length);
            return;
        }
        ++generated;
        gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);
        rare_ema.observe(next_tok);
        if (use_spec && context_copy_enabled) ctx_copy.push(next_tok);
        if (generated >= sp.min_tokens && is_stop_token(next_tok, sp)) {
            emit_tokens({next_tok}, FinishReason::Stop);
            return;
        }
        if (generated >= max_new) {
            emit_tokens({next_tok}, FinishReason::Length);
            return;
        }
        emit_tokens({next_tok}, FinishReason::None);

        const uint32_t V = graph_->config().vocab_size;
        const bool     is_sampled = (sp.temperature > 0.0f);

        // 2. Decode loop (plain R=1 OR DFlash-2 16-node tree / ContextCopy speculative verify:
        //    100% bitwise exact at T=0 and zero-bias exact at any T > 0!).
        while (generated < max_new) {
            if (is_cancelled()) {
                emit_tokens({}, FinishReason::Cancelled);
                return;
            }
            const uint32_t rem = max_new - generated;

            if (use_spec && rem >= 2u && pos + 2u <= graph_->max_model_len()) {
                const uint32_t max_nodes = std::min<uint32_t>(
                    {1u + spec_k, rem, graph_->max_model_len() - pos});
                const uint32_t k_req = max_nodes - 1u;

                MgDFlashTree tree;
                bool used_copy = false;
                bool use_tree_verify = false;
                const auto t_p0 = Clock::now();

                std::vector<int32_t> copied_ids;
                if (context_copy_enabled && ctx_copy.propose(k_req, &copied_ids)) {
                    used_copy = true;
                    tree = MgDFlashTree::from_linear(next_tok, copied_ids, pos);
                } else {
                    const bool use_full_vocab = (!short_vocab_enabled) || rare_ema.needs_full_vocab();
                    if (tree_enabled && (max_nodes == MgDFlashTree::kMaxNodes || is_sampled)) {
                        MgDFlashLattice lattice;
                        Status st = graph_->dflash_propose_lattice(
                            0u, pos, next_tok, k_req, use_full_vocab, &lattice);
                        if (!st.ok()) {
                            emit_error(st.message);
                            return;
                        }
                        tree = MgDFlashTree::build(next_tok, lattice, max_nodes, pos);
                        use_tree_verify = true;
                    } else {
                        MgDFlashDraft draft;
                        Status st = graph_->dflash_propose(
                            0u, pos, next_tok, k_req, &draft, use_full_vocab);
                        if (!st.ok()) {
                            emit_error(st.message);
                            return;
                        }
                        if (draft.k > 0u) {
                            tree = MgDFlashTree::from_linear(next_tok, draft.ids, pos);
                        }
                    }
                }
                if (prof_on) prof_prop_ms += ms_since(t_p0);

                if (tree.size() > 1u) {
                    MgStepOutput ver_out;
                    const auto t_v0 = Clock::now();
                    const std::span<const uint32_t> td =
                        use_tree_verify ? std::span<const uint32_t>(tree.depths) : std::span<const uint32_t>{};
                    const std::span<const uint32_t> ta =
                        use_tree_verify ? std::span<const uint32_t>(tree.ancestors) : std::span<const uint32_t>{};
                    Status st = graph_->forward_rows(
                        0u, tree.ids, pos,
                        /*commit_kv=*/false, /*want_logits_all=*/is_sampled, /*want_logits_last=*/false,
                        /*want_argmax_all=*/!is_sampled, /*want_taps=*/true, &ver_out, td, ta);
                    if (!st.ok()) {
                        emit_error(st.message);
                        return;
                    }
                    if (prof_on) prof_ver_ms += ms_since(t_v0);

                    // Exact tree/chain walk: argmax at T=0, exact target sample_logits at T>0.
                    MgTreeFollowResult follow_res = tree.follow([&](uint32_t row) -> int32_t {
                        if (!is_sampled) {
                            return ver_out.argmax_ids[row];
                        }
                        const float* row_logits = ver_out.logits_f32.data() + static_cast<size_t>(row) * V;
                        return sample_logits(std::span<const float>(row_logits, V), sp, rng);
                    });

                    const uint32_t n_commit = static_cast<uint32_t>(follow_res.path.size());
                    const uint32_t accepted = n_commit - 1u;
                    const uint32_t proposed = tree.size() - 1u;
                    if (used_copy) ctx_copy.observe(accepted);

                    const auto t_c0 = Clock::now();
                    st = graph_->commit_verify_path_kv(0u, pos, follow_res.path);
                    if (!st.ok()) {
                        emit_error(st.message);
                        return;
                    }
                    if (prof_on) prof_com_ms += ms_since(t_c0);
                    const auto t_i0 = Clock::now();
                    st = graph_->dflash_ingest_path(0u, pos, follow_res.path);
                    if (!st.ok()) {
                        emit_error(st.message);
                        return;
                    }
                    if (prof_on) {
                        prof_ing_ms += ms_since(t_i0);
                        prof_acc.push_back(accepted);
                    }
                    pos += n_commit;

                    metrics.spec_steps += 1;
                    metrics.spec_proposed += proposed;
                    metrics.spec_accepted += accepted;
                    spec_drafts_.fetch_add(1, std::memory_order_relaxed);
                    spec_draft_tokens_.fetch_add(proposed, std::memory_order_relaxed);
                    spec_accepted_tokens_.fetch_add(accepted, std::memory_order_relaxed);

                    std::vector<int32_t> emitted;
                    emitted.reserve(n_commit);
                    FinishReason fr = FinishReason::None;
                    for (uint32_t i = 0; i < n_commit; ++i) {
                        const int32_t tok = (i + 1u < n_commit)
                                                ? tree.ids[follow_res.path[i + 1u]]
                                                : follow_res.next_id;
                        emitted.push_back(tok);
                        ++generated;
                        gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);
                        rare_ema.observe(tok);
                        if (context_copy_enabled) ctx_copy.push(tok);
                        next_tok = tok;
                        if (generated >= sp.min_tokens && is_stop_token(tok, sp)) {
                            fr = FinishReason::Stop;
                            break;
                        }
                        if (generated >= max_new) {
                            fr = FinishReason::Length;
                            break;
                        }
                    }
                    emit_tokens(emitted, fr);
                    if (fr != FinishReason::None) return;
                    continue;
                }
            }

            // Plain 1-token decode step.
            const int32_t cur_tok = next_tok;
            const bool need_logits = (sp.temperature > 0.0f || !sp.logit_bias.empty());
            MgStepOutput step_out;
            Status st = graph_->forward_rows(
                0u, std::span<const int32_t>(&cur_tok, 1u), pos,
                /*commit_kv=*/true, /*want_logits_all=*/false, /*want_logits_last=*/need_logits,
                /*want_argmax_all=*/false, /*want_taps=*/use_spec, &step_out);
            if (!st.ok()) {
                emit_error(st.message);
                return;
            }
            if (use_spec) {
                st = graph_->dflash_ingest(0u, pos, 1u);
                if (!st.ok()) {
                    emit_error(st.message);
                    return;
                }
            }
            ++pos;

            next_tok = need_logits ? sample_logits(step_out.logits_f32, sp, rng) : step_out.argmax_ids[0];
            ++generated;
            gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);
            rare_ema.observe(next_tok);
            if (use_spec && context_copy_enabled) ctx_copy.push(next_tok);
            if (generated >= sp.min_tokens && is_stop_token(next_tok, sp)) {
                emit_tokens({next_tok}, FinishReason::Stop);
                return;
            }
            if (generated >= max_new) {
                emit_tokens({next_tok}, FinishReason::Length);
                return;
            }
            emit_tokens({next_tok}, FinishReason::None);
        }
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
    gopts.max_slots       = std::max(1u, std::min(cfg.max_num_seqs, 4u));
    gopts.max_model_len   = std::max(cfg.max_model_len, ckpt.config.sliding_window);
    gopts.prefill_chunk   = std::clamp(cfg.prefill_chunk, 16u, 1024u);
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
