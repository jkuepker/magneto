// models/nemochonk/src/nemochonk_engine.cpp — NemoChonkEngine: the `magneto::Engine` facade for NemoChonk-Nano
// (TP = 1 / TP = 2) on top of `NemoChonkGraph`.
//
// One worker thread owns the GPU. Every step runs (1) ONE rows-exact decode / verify forward over every decoding slot
// (1 token, or with `--spec mtp` 1 + K draft tokens per greedy slot) and then (2) at most one chunked-prefill forward
// (the oldest admitted prompt, bounded by `max_tokens`). Keeping decode rows out of prefill forwards makes every
// generated token's logits independent of scheduling (rows-exact kernels), which is what makes `--spec mtp`
// bit-identical to `--spec off` at T = 0. Sampling is host-side over the merged vocab shards (greedy: lowest id on
// ties, reduced on device when every row is greedy; T > 0: temperature / top-k / top-p / min-p / logit_bias with a
// per-request splitmix64 stream). `/v1/completions` prompt_logprobs is a teacher-forced prefill with all-row logits on
// a scratch slot. `/v1/chat/completions` arrives as already-rendered prompt tokens (the engine is chat-agnostic).
//
// `--spec mtp` (built-in MTP, depth K = --spec-k, 1..3): greedy slots verify [anchor, d_0 .. d_{K-1}] in one forward
// (recurrent state of row j kept in a private record, accepted prefix committed in O(1)), accept a = 1 + #matching
// drafts and emit the trunk's greedy tokens g_0 .. g_{a-1}; then ONE MTP forward catches the MTP KV up on the accepted
// rows (tokens g_0 .. g_{a-1} paired with the verify rows' hidden states) and drafts d'_0, and K - 1 chained one-row
// MTP steps draft d'_1 .. d'_{K-1} ([nc-w4-mtp-chain], MAGNETO_NC_MTP_CHAIN_W4=1 default: when every job drafts and stays
// inside max_model_len, the catch-up + chained drafts run as ONE device-chained `mtp_forward_chain` call; mixed /
// boundary steps keep the per-depth loop). Sampled (T > 0) slots decode one token per step. Prefill chunks also run the MTP
// catch-up (tokens shifted by one, the last one being the first sampled token). `metrics_snapshot().spec_enabled` is
// true only with `--spec mtp` (the server then emits `vllm:spec_decode_*`).
//
// Prefix cache (`NemoChonkPrefixCache`, host RAM + optional SSD): looked up when a request starts prefilling (only the
// suffix is then prefilled); captured at the prompt boundary (after the first token is delivered) and at the end of a
// generation (after the terminal event), both only under low load because capture blocks the worker.
//
// `MAGNETO_NC_TOKEN_RECYCLER=1` (research, default off, needs `--spec mtp`): when ContextCopy misses, the train-free
// `armature::cache::HybridRecyclerDrafter` (copy + token-transition graph) may replace the MTP draft. Drafts are verified
// like any other, so T = 0 output is unchanged.
//
// `thinking_budget` (`MAGNETO_NC_THINK_GUARD=0` disables): `[/THINK]` is biased along armature's soft-landing schedule;
// no drafting while the bias is active (`NcThinkGuard`).
//
// Pure C++20 host TU (zero HIP headers).

#include "nemochonk_graph.hpp"
#include "nemochonk_prefix_cache.hpp"
#include "nemochonk_spec_helpers.hpp"
#include "nemochonk_r1_helpers.hpp"
#include "nemochonk_r2_helpers.hpp"
#include "nemochonk_r4_helpers.hpp"
#include "nemochonk_r5_helpers.hpp"
#include "nemochonk_deliver_helpers.hpp"
#include "nemochonk_kv_admission.hpp"
#include "nemochonk_w12_helpers.hpp"

#include "blake3.hpp"

#include "nemochonk/constants.hpp"
#include "nemochonk/nemochonk_tokenizer.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include "armature/cache.hpp"
#include "armature/morph_spec.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <system_error>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define NCE_TRY(expr)                              \
    do {                                           \
        ::magneto::Status _nce_st = (expr);        \
        if (!_nce_st.ok()) return _nce_st;         \
    } while (0)

namespace magneto::nemochonk {

// Engine factory registered by `register_model()` (declared for the registry in the module's register_model TU).
Status create_nemochonk_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

namespace {

// Identity of everything that determines cached state: model files (name, size, mtime), geometry and state dtypes.
Hash256 prefix_build_fp(const std::string& root, const NemoChonkGraph& g, const std::string& weight_tier) {
    namespace fs = std::filesystem;
    cache::Blake3Hasher h;
    auto str = [&h](const std::string& v) {
        h.update_u32(uint32_t(v.size()));
        h.update(v.data(), v.size());
    };
    str("NCPC_V1");
    str(root);
    str(weight_tier);
    std::vector<std::string> files;
    std::error_code          ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string ext = it->path().extension().string();
        if (ext != ".safetensors" && ext != ".json") continue;
        std::error_code fec;
        const uint64_t  size  = it->file_size(fec);
        const auto      mtime = it->last_write_time(fec).time_since_epoch().count();
        files.push_back(it->path().filename().string() + ":" + std::to_string(uint64_t(size)) + ":" +
                        std::to_string(int64_t(mtime)));
    }
    std::sort(files.begin(), files.end());
    for (const std::string& f : files) str(f);
    const NemoChonkStateConfig& c = g.state_pool().config();
    for (uint32_t v : {c.tp, g.vocab_size(), c.num_gdp_layers, c.gdp_heads_local, c.gdp_conv_channels,
                       c.gdp_conv_kernel, c.num_dsa_layers, c.dsa_kv_heads, c.dsa_head_dim, c.index_head_dim,
                       uint32_t(c.kv_fp8), uint32_t(g.mtp_enabled())}) {
        h.update_u32(v);
    }
    return h.finalize();
}

using Clock = std::chrono::steady_clock;

// Recycled transitions must be this many observations strong before they replace an MTP draft.
constexpr uint32_t kRecyclerMinEdgeWeight = 3u;

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "nemochonk_engine: " + m); }
Status unsupported(const std::string& m) { return Status::Err(ErrorCode::Unsupported, "nemochonk_engine: " + m); }

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// EOS ids: MAGNETO_NC_EOS="id[,id...]" overrides; else the checkpoint's `tekken.json` (TekkenTokenizer::eos_token_ids)
// when present and loadable; else the Tekken v15 `</s>` id (kTokEos = 2).
std::vector<int32_t> default_eos_ids(const std::string& root, const TekkenTokenizer* tok) {
    std::vector<int32_t> ids;
    if (const char* e = std::getenv("MAGNETO_NC_EOS"); e != nullptr && e[0] != '\0') {
        std::string s(e);
        size_t      p = 0;
        while (p < s.size()) {
            const size_t q = s.find(',', p);
            const std::string tok = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
            if (!tok.empty()) ids.push_back(int32_t(std::strtol(tok.c_str(), nullptr, 10)));
            if (q == std::string::npos) break;
            p = q + 1;
        }
    }
    if (ids.empty() && tok != nullptr) {
        for (int32_t id : tok->eos_token_ids()) {
            if (id >= 0) ids.push_back(id);
        }
    }
    if (ids.empty()) ids.push_back(kTokEos);
    return ids;
}

// The checkpoint's `tekken.json` tokenizer (EOS + think control ids); null when absent or not loadable.
std::unique_ptr<TekkenTokenizer> load_tekken(const std::string& root) {
    std::unique_ptr<TekkenTokenizer> tok;
    std::error_code                  ec;
    if (std::filesystem::is_regular_file(std::filesystem::path(root) / "tekken.json", ec)) {
        if (const Status s = TekkenTokenizer::load(root, &tok); !s.ok()) {
            std::fprintf(stderr, "nemochonk_engine: tekken.json not loadable (%s); EOS falls back to </s>=%d\n",
                         s.message.c_str(), kTokEos);
            tok.reset();
        }
    }
    return tok;
}

// Boolean env knob: unset / empty -> `def`; "0" / "false" / "off" / "no" -> false; anything else -> true.
bool env_on(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return def;
    const std::string v(e);
    return !(v == "0" || v == "false" || v == "off" || v == "no" || v == "FALSE" || v == "OFF" || v == "NO");
}

uint64_t splitmix_seed(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Top-K log-softmax entries (+ the actual token when outside top-K), ties -> lower id, NaN treated as -inf.
void append_logprob_entries(std::span<const float> lg, uint32_t top_k, int32_t target, std::vector<LogprobEntry>* out) {
    nc_append_logprob_entries(lg, top_k, target, out);
}

struct PendingRequest {
    GenerationRequest req;
    TokenCallback     cb;
};

struct PlpJob {
    const std::vector<int32_t>* tokens = nullptr;
    uint32_t                    top_k  = 20;
    PromptLogprobsResult*       out    = nullptr;
    std::promise<Status>        done;
};

struct Seq {
    bool              active      = false;
    uint32_t          slot        = 0;
    uint64_t          order       = 0;
    GenerationRequest req;
    TokenCallback     cb;
    bool              prefilling  = true;
    uint32_t          prefill_pos = 0;
    uint32_t          completion  = 0;
    int32_t           anchor      = 0;   // last sampled token, not yet fed to the model
    // --spec mtp: anchor + K pending drafts (verify input; ndraft == 0 => plain one-token decode).
    std::array<int32_t, kNcVerifyMaxRows> vin{};
    uint32_t          ndraft          = 0;
    bool              draft_from_copy     = false;
    bool              draft_from_recycler = false;
    bool              draft_from_morph    = false;
    bool              window_armed        = false;
    uint32_t          plan_k              = 0;   // neural draft depth planned for the next step
    uint32_t          depth_gated         = 0;   // [R1] consecutive steps planned at depth 0 (probe counter)
    armature::cache::MtpAcceptanceEma        neural_ema;   // [R1] like mtp_ema, MTP drafts only
    NcLazyMtpState                           lazy;         // [R1] trunk hidden rows waiting for their MTP KV rows
    NcDeferredCapture                        deferred;     // [R1] prompt-boundary snapshot to export at the end
    armature::cache::MtpAcceptanceEma        mtp_ema;   // drafts proposed / accepted of this request (any drafter)
    std::array<NcSparseDist, kNcTrainFreeMaxDepth> draft_dists{};
    NcNeuralDepth     neural_depth;                       // [R2] depth neural_ema was measured at
    NcStepProbEma     copy_p{kNcR2CopyPrior};             // [R2] per-step acceptance of ContextCopy ...
    NcStepProbEma     recycler_p{kNcR2RecyclerPrior};     // ... and of the recycler
    std::optional<NcContextCopy>             context_copy;
    std::unique_ptr<armature::cache::HybridRecyclerDrafter> recycler;
    NcThinkGuard                             think;
    std::optional<NcSampledWindow>           sampled_window;
    uint64_t          rng             = 0;
    uint64_t          draft_rng       = 0;
    bool              first_done      = false;
    RequestMetrics    m;
    Clock::time_point t_admit;
    Clock::time_point t_first;
    Clock::time_point t_round_start;
    // Prefix cache: prompt + every accepted sampled token (the first seq_len of these built the slot state), the
    // number of leading MTP KV rows safe to export (filled or zeroed on restore), and whether the start-of-request
    // lookup ran. `system_end`: Tekken v15 system-message checkpoint boundary (>= 1024 and < prompt_len - 1, else 0).
    std::vector<int32_t> hist;
    uint32_t             mtp_len    = 0;
    bool                 looked_up  = false;
    uint32_t             system_end = 0;
};

class NemoChonkEngine final : public Engine {
public:
    explicit NemoChonkEngine(const EngineConfig& cfg) : cfg_(cfg) {}
    ~NemoChonkEngine() override { stop(); }

    Status init(const ModelProbe& probe) {
        probe_ = probe;
        if (cfg_.spec.mode != SpecMode::Off && cfg_.spec.mode != SpecMode::SuffixOnly &&
            cfg_.spec.mode != SpecMode::Mtp) {
            return unsupported("nemochonk supports --spec off | mtp");
        }
        NemoChonkGraphOptions o = NemoChonkGraphOptions::from_engine(cfg_);
        NCE_TRY(NemoChonkGraph::create_from_checkpoint(probe.root, o, &graph_));
        if (cfg_.spec.mode == SpecMode::Mtp && !graph_->mtp_enabled()) {
            return unsupported("--spec mtp: the checkpoint has no loadable MTP module (mtp_layers.0.* / mtp_linear)");
        }
        spec_k_ = graph_->mtp_enabled() ? graph_->dims().mtp_depth : 0u;
        runtime_spec_.store(spec_k_ > 0u, std::memory_order_relaxed);
        mtp_chain_w4_         = env_on("MAGNETO_NC_MTP_CHAIN_W4", true);
        context_copy_on_      = env_on("MAGNETO_NC_CONTEXT_COPY", true);
        sampled_mtp_on_       = env_on("MAGNETO_NC_SAMPLED_MTP", true);
        system_checkpoint_on_ = env_on("MAGNETO_NC_SYSTEM_CHECKPOINT", true);
        min_cache_tokens_     = nc_min_cache_tokens_from_env();
        depth_planner_        = NcMtpDepthPlanner(nc_adaptive_mtp_enabled());
        recycler_on_          = env_on("MAGNETO_NC_TOKEN_RECYCLER", false);
        morph_spec_on_        = nc_w9_morph_spec_enabled();
        ragged_graph_on_      = nc_w12_ragged_graph_enabled();
        packed_prefill_on_    = nc_w12_packed_prefill_enabled();
        pack_fit_on_          = nc_c2r2_pack_fit_enabled();
        kv_only_mtp_on_       = nc_r1_kv_only_mtp_enabled();
        lazy_mtp_on_          = nc_r1_lazy_mtp_enabled();
        defer_capture_on_     = nc_r1_defer_capture_enabled();
        ragged_depth_on_      = nc_r1_ragged_c4_enabled() && ragged_graph_on_ && depth_planner_.adaptive();
        cal_gate_on_          = nc_r2_cal_gate_enabled() && lazy_mtp_on_ && ragged_depth_on_;
        deep_chain_on_        = nc_r2_deep_morph_enabled() && cal_gate_on_ && spec_k_ > 0u &&
                                graph_->logits_rows_capacity() >= kNcVerifyMaxRows;
        catchup_price_r3_     = nc_r3_catchup_price_enabled();
        busy_chunk_           = nc_r1_busy_chunk_rows();
        {
            const uint32_t mt   = graph_->max_tokens();
            const uint32_t base = graph_->options().prefill_base_tokens;
            prefill_base_       = base > 0u ? std::min(base, mt) : mt;
            prefill_absorb_     = mt - prefill_base_;
        }
        {
            const std::unique_ptr<TekkenTokenizer> tok = load_tekken(probe.root);
            eos_ = default_eos_ids(probe.root, tok.get());
            if (tok && env_on("MAGNETO_NC_THINK_GUARD", true)) {
                think_open_id_  = tok->special_id("[THINK]");
                think_close_id_ = tok->special_id("[/THINK]");
            }
            if (morph_spec_on_ && spec_k_ > 0u) {
                if (tok) {
                    morph_vocab_ = armature::cache::MorphVocabTable::from_tokenizer(tok->armature_tokenizer(), eos_);
                }
                morph_corpus_ = std::make_shared<armature::cache::MorphSessionCorpus>(
                    armature::cache::MorphSpecConfig::default_preset(), morph_vocab_);
            }
        }
        seqs_.resize(graph_->options().max_slots);
        slot_view_.resize(seqs_.size());
        plan_slots_.reserve(seqs_.size());
        plan_in_.reserve(seqs_.size());
        plan_scratch_.reserve(seqs_.size(), kNcR2MaxStepRows);
        plan_out_.slots.reserve(seqs_.size());
        if (morph_spec_on_ && spec_k_ > 0u) {
            morph_slots_.resize(seqs_.size());
            const armature::cache::MorphSpecConfig mcfg = armature::cache::MorphSpecConfig::compact_slot_preset();
            for (auto& slot_drafter : morph_slots_) {
                slot_drafter = std::make_unique<armature::cache::MorphSpecDrafter>(
                    mcfg, eos_, morph_vocab_, morph_corpus_);
            }
        }
        logits_buf_.resize(graph_->vocab_size());

        const NemoChonkStateMetrics sm = graph_->state_pool().metrics();
        kv_pages_total_.store(sm.num_pages, std::memory_order_relaxed);
        kv_pages_free_.store(sm.free_pages, std::memory_order_relaxed);

        server_info_.model_id           = cfg_.served_model_name;
        server_info_.model_root         = probe.root;
        server_info_.system_fingerprint = "magneto-nemochonk-tp" + std::to_string(graph_->tp());
        server_info_.device_name        = graph_->device(0).caps().name;
        server_info_.gcn_arch           = graph_->device(0).caps().gcn_arch_name;
        const NemoChonkGraphMetrics gm0 = graph_->metrics();
        server_info_.weight_tier        = gm0.trunk_fp8 ? (gm0.lm_head_fp8 ? "fp8+mxfp4" : "fp8+mxfp4 (bf16 lm_head)")
                                                        : "bf16+mxfp4";
        server_info_.draft_tier         = "none";
        server_info_.kv_dtype           = graph_->state_pool().config().kv_fp8 ? "fp8_e4m3" : "bf16";
        server_info_.spec_mode          = spec_k_ > 0u ? "mtp" : "off";
        server_info_.draft_tier         = spec_k_ > 0u ? (gm0.trunk_fp8 ? "mtp(fp8)" : "mtp(bf16)") : "none";
        server_info_.max_model_len      = cfg_.max_model_len;
        server_info_.max_num_seqs       = graph_->options().max_slots;
        server_info_.prefill_chunk      = prefill_base_;
        server_info_.busy_chunk         = busy_chunk_ > 0u ? std::min(busy_chunk_, prefill_base_) : prefill_base_;
        server_info_.spec_max_k         = spec_k_;
        server_info_.device_id          = cfg_.device_id;
        server_info_.hip_graphs_enabled = gm0.hip_graphs_enabled;
        server_info_.ssd_cache_on       = false;
        server_info_.model_arch         = std::string(model_arch_name(ModelArch::NemoChonk));
        server_info_.model_type         = probe.model_type;
        server_info_.tp_size            = graph_->tp();
        NCE_TRY(init_prefix_cache());
        publish_slots();
        ready_.store(true, std::memory_order_release);
        return Status::Ok();
    }

    // ------------------------------------------------------------------------------------------------
    Status start() override {
        std::lock_guard<std::mutex> life(life_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (running_) return Status::Ok();
            stop_req_ = false;
            running_  = true;
        }
        worker_ = std::thread(&NemoChonkEngine::worker_loop, this);
        return Status::Ok();
    }

    void stop() override {
        std::lock_guard<std::mutex> life(life_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            stop_req_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::deque<PendingRequest>          queued;
        std::deque<std::shared_ptr<PlpJob>> jobs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queued.swap(queue_);
            jobs.swap(plp_);
            running_ = false;
        }
        {
            std::lock_guard<std::mutex> g(gpu_mu_);
            for (Seq& s : seqs_) {
                s.deferred = NcDeferredCapture{};   // no exports while shutting down
                if (s.active) finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "engine stopped");
            }
            publish_slots();
        }
        for (PendingRequest& p : queued) fire_terminal(p.cb, FinishReason::Cancelled, p.req, "engine stopped");
        for (auto& j : jobs) j->done.set_value(Status::Err(ErrorCode::Cancelled, "Engine stopped"));
    }

    bool is_ready() const noexcept override { return ready_.load(std::memory_order_acquire); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        if (!ready_.load(std::memory_order_acquire)) return Status::Err(ErrorCode::Busy, "Engine not ready");
        NCE_TRY(nc_validate_prompt_tokens(req.prompt_tokens, graph_->vocab_size(), cfg_.max_model_len,
                                          /*allow_exact_max_len=*/false, "nemochonk_engine"));
        if (!req.json_schema.empty()) return unsupported("json_schema constrained decoding is not implemented for nemochonk");
        if (req.request_id == 0) req.request_id = next_id_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(PendingRequest{std::move(req), std::move(on_event)});
        }
        cv_.notify_one();
        return Status::Ok();
    }

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override {
        if (!ready_.load(std::memory_order_acquire)) return Status::Err(ErrorCode::Busy, "Engine not ready");
        if (out == nullptr) return bad("eval_prompt_logprobs: invalid args");
        NCE_TRY(nc_validate_prompt_tokens(prompt_tokens, graph_->vocab_size(), cfg_.max_model_len,
                                          /*allow_exact_max_len=*/true, "nemochonk_engine"));
        std::shared_ptr<PlpJob> job;
        std::future<Status>     fut;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (running_ && !stop_req_) {
                job         = std::make_shared<PlpJob>();
                job->tokens = &prompt_tokens;
                job->top_k  = top_k;
                job->out    = out;
                fut         = job->done.get_future();
                plp_.push_back(job);
            }
        }
        if (job) {
            cv_.notify_one();
            return fut.get();
        }
        std::lock_guard<std::mutex> g(gpu_mu_);
        return run_plp(prompt_tokens, top_k, out);
    }

    // magneto-bench A/B (qwen4 semantics): spec_enabled=false runs plain one-token decoding (no drafts, no MTP
    // catch-up); true re-enables MTP only if the engine was created with --spec mtp. No head screen / cut for nemochonk.
    Status set_runtime_ab_flags(bool spec_enabled, bool /*head_screen_enabled*/, float /*cut_override*/) override {
        runtime_spec_.store(spec_enabled && spec_k_ > 0u, std::memory_order_relaxed);
        return Status::Ok();
    }

    // No head screen or cut override here (both ignored above), so those keep their defaults.
    armature::RuntimeAbFlags runtime_ab_flags() const override {
        armature::RuntimeAbFlags f;
        f.spec_enabled = runtime_spec_.load(std::memory_order_relaxed);
        return f;
    }

    // nullptr unless the engine runs with MAGNETO_NC_W9_MORPH_SPEC and MTP drafting.
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override { return morph_corpus_.get(); }

    PrometheusSnapshot metrics_snapshot() const override {
        PrometheusSnapshot s;
        s.requests_running = active_.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.requests_waiting = queue_.size();
        }
        s.prompt_tokens_total     = prompt_tokens_total_.load(std::memory_order_relaxed);
        s.generation_tokens_total = generation_tokens_total_.load(std::memory_order_relaxed);
        s.spec_enabled            = runtime_spec_.load(std::memory_order_relaxed);
        if (s.spec_enabled) {
            s.spec_draft_tokens_total = spec_draft_tokens_.load(std::memory_order_relaxed);
            s.spec_accepted_total     = spec_accepted_.load(std::memory_order_relaxed);
            s.spec_drafts_total       = spec_drafts_.load(std::memory_order_relaxed);
        }
        const uint64_t total      = kv_pages_total_.load(std::memory_order_relaxed);
        const uint64_t freep      = kv_pages_free_.load(std::memory_order_relaxed);
        s.kv_pages_total          = total;
        s.kv_pages_used           = total >= freep ? total - freep : 0u;
        s.prefix_cache_hits_total  = prefix_hits_.load(std::memory_order_relaxed);
        s.prefix_cache_queries_tot = prefix_queries_.load(std::memory_order_relaxed);
        s.ssd_cache_hits_total     = ssd_hits_.load(std::memory_order_relaxed);
        s.ssd_cache_read_bytes_tot = ssd_read_bytes_.load(std::memory_order_relaxed);
        s.ssd_cache_read_secs_tot  = double(ssd_read_us_.load(std::memory_order_relaxed)) * 1e-6;
        s.gpu_step_seconds_sum    = double(gpu_step_ns_.load(std::memory_order_relaxed)) * 1e-9;
        s.gpu_step_count          = gpu_steps_.load(std::memory_order_relaxed);
        s.model_arch              = std::string(model_arch_name(ModelArch::NemoChonk));
        s.tp_size                 = graph_ ? graph_->tp() : 1u;
        s.hip_graph_hits_total    = graph_hits_.load(std::memory_order_relaxed);
        s.hip_graph_misses_total  = graph_misses_.load(std::memory_order_relaxed);
        s.hip_graph_eager_ineligible_total = graph_eager_ineligible_.load(std::memory_order_relaxed);
        s.mtp_graph_eager_ineligible_total = mtp_eager_ineligible_.load(std::memory_order_relaxed);
        if (graph_) {
            HipMemInfo mi{};
            if (graph_->device(0).mem_info(&mi).ok()) {
                s.vram_total_bytes = mi.total_bytes;
                s.vram_used_bytes  = mi.total_bytes >= mi.free_bytes ? mi.total_bytes - mi.free_bytes
                                                                     : mi.allocated_by_engine_bytes;
            }
        }
        return s;
    }

    std::vector<SlotStatus> slots_status() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return slot_view_;
    }

    ServerInfo server_info() const override { return server_info_; }

private:
    // ------------------------------------------------------------------------------------------------
    Status init_prefix_cache() {
        if (!cfg_.enable_prefix_cache || !cfg_.enable_ring_snapshots ||
            (cfg_.ram_cache_max_bytes == 0u && cfg_.ssd_cache_dir.empty())) {
            return Status::Ok();
        }
        const NemoChonkStateConfig& sc = graph_->state_pool().config();
        NcPrefixCacheConfig         pc;
        pc.ram_max_bytes = std::min<uint64_t>(8ULL << 30, cfg_.ram_cache_max_bytes);
        pc.ssd_dir       = cfg_.ssd_cache_dir;
        pc.ssd_max_bytes = cfg_.ssd_cache_max_bytes;
        pc.build_fp      = prefix_build_fp(probe_.root, *graph_, server_info_.weight_tier);
        pc.tp                  = graph_->tp();
        pc.kv_fp8              = sc.kv_fp8;
        pc.mtp_layer           = graph_->mtp_enabled() ? sc.num_dsa_layers - 1u : UINT32_MAX;
        pc.min_unpinned_tokens = min_cache_tokens_;
        pc.pool_payloads       = defer_capture_on_;
        std::vector<HipDevice*> devs;
        for (uint32_t r = 0; r < graph_->tp(); ++r) devs.push_back(&graph_->device(r));
        NCE_TRY(NemoChonkPrefixCache::create(pc, devs, &prefix_cache_));
        server_info_.ssd_cache_on = prefix_cache_->ssd_cache_on();
        return Status::Ok();
    }

    void restore_prefix(Seq& s) {
        s.looked_up = true;
        if (!prefix_cache_ || s.req.prompt_tokens.size() < 2u) return;
        prefix_queries_.fetch_add(1u, std::memory_order_relaxed);
        NcPrefixMatch m;
        const Status  st = prefix_cache_->lookup_and_restore(s.slot, s.req.prompt_tokens, graph_->state_pool(), &m);
        if (!st.ok()) {
            std::fprintf(stderr, "[nemochonk_engine] prefix restore failed: %s\n", st.message.c_str());
            return;
        }
        if (m.matched_tokens == 0u) return;
        s.prefill_pos     = m.matched_tokens;
        // Import already zeroed [m.mtp_rows, matched_tokens), so all rows < matched_tokens are safe to export and
        // note_mtp_rows() keeps advancing on subsequent turns instead of stalling at m.mtp_rows.
        s.mtp_len         = m.matched_tokens;
        s.m.cached_tokens = m.matched_tokens;
        if (m.from_ssd) {
            s.m.ssd_read_bytes = m.ssd_bytes;
            s.m.ssd_load_ms    = std::max(0.0, m.ssd_secs) * 1e3;
        }
        prefix_hits_.fetch_add(1u, std::memory_order_relaxed);
        if (m.from_ssd) {
            ssd_hits_.fetch_add(1u, std::memory_order_relaxed);
            ssd_read_bytes_.fetch_add(m.ssd_bytes, std::memory_order_relaxed);
            ssd_read_us_.fetch_add(uint64_t(std::max(0.0, m.ssd_secs) * 1e6), std::memory_order_relaxed);
        }
    }

    // Checkpoints the slot's current state. Unpinned captures skip under load (copy + SSD write block the worker) and
    // below `min_cache_tokens_` (`MAGNETO_NC_MIN_CACHE_TOKENS`, default 512); pinned system-message checkpoints ALWAYS
    // capture regardless of length so concurrent chats sharing the system prompt immediately hit.
    void capture_prefix(Seq& s, bool pinned = false) {
        if (!prefix_cache_) return;
        if (!pinned && active_.load(std::memory_order_relaxed) > 2u) return;
        if (!pinned) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!queue_.empty()) return;
        }
        NemoChonkStatePool& pool = graph_->state_pool();
        const uint32_t      n    = pool.seq_len(s.slot);
        if (n == 0u || n > s.hist.size()) return;
        const std::span<const int32_t> toks(s.hist.data(), n);
        if (!pinned && min_cache_tokens_ > 0u && n < min_cache_tokens_ && !prefix_cache_->is_pinned(toks)) {
            (void)prefix_cache_->capture(s.slot, toks, pool, s.mtp_len, /*pinned=*/false);
            return;
        }
        if (prefix_cache_->contains(toks, std::min(s.mtp_len, n))) {
            if (pinned) prefix_cache_->pin(toks);
            return;
        }
        if (const Status st = prefix_cache_->capture(s.slot, toks, pool, s.mtp_len, pinned); !st.ok()) {
            std::fprintf(stderr, "[nemochonk_engine] prefix capture failed: %s\n", st.message.c_str());
        }
    }

    // [R1] Prompt boundary reached: instead of exporting 50-125 MB between the first two tokens, snapshot the recurrent
    // record on device (entries preallocated by the state pool; the DSA KV rows are append-only) and export at the end of
    // the request. Same gates as an immediate capture, which stays the fallback when no snapshot can be taken.
    void defer_prompt_capture(Seq& s) {
        if (!prefix_cache_) return;
        NemoChonkStatePool& pool = graph_->state_pool();
        const uint32_t      n    = pool.seq_len(s.slot);
        if (!defer_capture_on_ || n == 0u || n > s.hist.size() ||
            (min_cache_tokens_ > 0u && n < min_cache_tokens_)) {
            capture_prefix(s);   // short prompts only update the skip counter
            return;
        }
        if (active_.load(std::memory_order_relaxed) > 2u) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!queue_.empty()) return;
        }
        if (prefix_cache_->contains(std::span<const int32_t>(s.hist.data(), n), std::min(s.mtp_len, n))) return;
        if (!pool.snapshot_recurrent(s.slot).ok()) {
            capture_prefix(s);
            return;
        }
        s.deferred.len = n;
    }

    // Post-terminal captures of a finished request (its slot is still reserved).
    void capture_finished(Seq& s, const NcFinishCapture& c) {
        if (c.end_state) capture_prefix(s);
        if (!c.prompt) return;
        NemoChonkStatePool& pool = graph_->state_pool();
        if (!pool.has_snapshot(s.slot) || pool.snapshot_len(s.slot) != s.deferred.len) return;
        if (const Status st = pool.restore_recurrent(s.slot); !st.ok()) {
            std::fprintf(stderr, "[nemochonk_engine] prompt-boundary restore failed: %s\n", st.message.c_str());
            return;
        }
        capture_prefix(s);   // seq_len is the prompt length again
    }

    static void fire_terminal(const TokenCallback& cb, FinishReason r, const GenerationRequest& req,
                              const std::string& err) {
        if (!cb) return;
        TokenStreamEvent ev;
        ev.finish_reason         = r;
        ev.error_message         = err;
        ev.metrics.prompt_tokens = uint32_t(req.prompt_tokens.size());
        cb(ev);
    }

    void finish_seq(Seq& s, FinishReason r, const int32_t* toks, uint32_t n, const std::string& err) {
        TokenStreamEvent ev;
        if (toks != nullptr) ev.token_ids.assign(toks, toks + n);
        ev.finish_reason      = r;
        ev.error_message      = err;
        s.m.completion_tokens = s.completion;
        if (s.first_done) s.m.decode_ms = ms_since(s.t_first);
        else s.m.prompt_ms = ms_since(s.t_admit);
        ev.metrics = s.m;
        TokenCallback cb = std::move(s.cb);
        const bool            end_ok = (r == FinishReason::Stop || r == FinishReason::Length) && s.completion >= 16u;
        const NcFinishCapture cap    = nc_r1_finish_capture(s.deferred, r != FinishReason::Error, end_ok,
                                                            graph_->state_pool().seq_len(s.slot), min_cache_tokens_);
        nc_finish_seq_with_post_capture(
            [&] {
                s.active = false;
                s.req    = GenerationRequest{};
                active_.fetch_sub(1u, std::memory_order_release);
                publish_slots();
            },
            [&] {
                if (cb) cb(ev);
            },
            cap.end_state || cap.prompt,
            [&] { capture_finished(s, cap); },
            [&] {
                if (morph_spec_on_ && morph_corpus_ &&
                    (r == FinishReason::Stop || r == FinishReason::Length) && s.hist.size() >= 16u) {
                    morph_corpus_->publish_sequence(s.hist);
                }
                graph_->state_pool().free_slot(s.slot);
            });
    }

    void publish_slots() {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0; i < seqs_.size(); ++i) {
            const Seq&  s = seqs_[i];
            SlotStatus& v = slot_view_[i];
            v.id             = i;
            v.is_processing  = s.active;
            v.n_ctx          = cfg_.max_model_len;
            v.prompt_tokens  = s.active ? s.m.prompt_tokens : 0u;
            v.cached_tokens  = s.active ? s.m.cached_tokens : 0u;
            v.decoded_tokens = s.active ? s.completion : 0u;
        }
        const NemoChonkStateMetrics sm = graph_->state_pool().metrics();
        kv_pages_free_.store(sm.free_pages, std::memory_order_relaxed);
    }

    bool cancelled(const Seq& s) const {
        return s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_relaxed);
    }

    bool is_stop_token(const Seq& s, int32_t t) const {
        return nc_is_stop_token(s.req.sampling, eos_, s.completion, t);
    }

    // Accept one sampled token for `s`: emits it (or finishes the request). `committed_len` = the slot length after
    // the token's input row was committed (defaults to the pool's length; a verify step passes base + j + 1 for its
    // j-th emitted token so the Length checks match one-token decoding exactly).
    void accept_token(Seq& s, int32_t tok, uint32_t committed_len = ~0u) {
        if (!s.first_done) {
            s.first_done  = true;
            s.t_first     = Clock::now();
            s.m.prompt_ms = std::chrono::duration<double, std::milli>(s.t_first - s.t_admit).count();
        }
        if (is_stop_token(s, tok)) {
            finish_seq(s, FinishReason::Stop, nullptr, 0u, "");
            return;
        }
        ++s.completion;
        generation_tokens_total_.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t ctx_len = committed_len != ~0u ? committed_len : graph_->state_pool().seq_len(s.slot);
        if (s.completion >= s.req.sampling.max_tokens) {
            finish_seq(s, FinishReason::Length, &tok, 1u, "");
            return;
        }
        if (ctx_len + 1u >= cfg_.max_model_len) {
            finish_seq(s, FinishReason::Length, &tok, 1u, "");
            return;
        }
        s.anchor = tok;
        if (s.cb) {
            TokenStreamEvent ev;
            ev.token_ids.push_back(tok);
            s.cb(ev);
        }
    }

    bool kv_headroom_for(const GenerationRequest& next) const {
        const NemoChonkStatePool& pool = graph_->state_pool();
        const uint32_t            active = active_.load(std::memory_order_relaxed);
        if (active == 0u) return true;
        const NemoChonkStateMetrics sm = pool.metrics();
        uint64_t                    owed = 0u;
        for (const Seq& s : seqs_) {
            if (s.active && s.prefilling) {
                owed += nc_pages_owed(s.m.prompt_tokens, pool.seq_len(s.slot), sm.page_tokens);
            }
        }
        return nc_admit_fits(active, sm.free_pages, owed, uint32_t(next.prompt_tokens.size()), next.sampling.max_tokens,
                             sm.page_tokens);
    }

    // Fails one slot and returns its draft lease; the rest of the batch carries on.
    void fail_slot(Seq& s, const Status& st) {
        clear_drafts(s);
        graph_->state_pool().release_spec(s.slot);
        finish_seq(s, FinishReason::Error, nullptr, 0u, st.message);
    }

    // The MTP head writes up to `spec_k_` rows past the committed length: a slot without those pages skips drafting.
    bool mtp_rows_fit(const Seq& s, uint32_t committed_len) {
        const uint32_t target = std::min<uint32_t>(committed_len + spec_k_, cfg_.max_model_len);
        return graph_->state_pool().ensure_capacity(s.slot, target).ok();
    }

    void admit_locked(std::deque<PendingRequest>* admitted) {
        NemoChonkStatePool& pool = graph_->state_pool();
        while (!queue_.empty()) {
            if (!kv_headroom_for(queue_.front().req)) break;  // FIFO: the head waits for pages, nothing overtakes it
            uint32_t slot = 0;
            if (!pool.acquire_any_slot(&slot).ok()) break;
            admitted->push_back(std::move(queue_.front()));
            queue_.pop_front();
            Seq& s        = seqs_[slot];
            s             = Seq{};
            s.active      = true;
            s.slot        = slot;
            s.order       = order_++;
            s.req         = std::move(admitted->back().req);
            s.hist        = s.req.prompt_tokens;
            s.cb          = std::move(admitted->back().cb);
            s.t_admit     = Clock::now();
            s.m.prompt_tokens = uint32_t(s.req.prompt_tokens.size());
            const uint64_t raw_seed = armature::resolve_request_seed(s.req.sampling, s.req.request_id);
            s.rng                   = splitmix_seed(raw_seed);
            s.draft_rng             = splitmix_seed(raw_seed ^ 0x85EBCA6BULL);
            if (morph_spec_on_ && spec_k_ > 0u && slot < morph_slots_.size() && morph_slots_[slot]) {
                auto& ms = *morph_slots_[slot];
                ms.reset();
                std::vector<int32_t> stops;
                if (!s.req.sampling.ignore_eos) stops.insert(stops.end(), eos_.begin(), eos_.end());
                stops.insert(stops.end(), s.req.sampling.stop_token_ids.begin(), s.req.sampling.stop_token_ids.end());
                ms.set_stop_ids(stops);
                ms.ingest_prompt(s.req.prompt_tokens);
            }
            if (!morph_spec_on_ || lazy_mtp_on_) {   // [R1] also the fallback when MorphSpec declines
                if (context_copy_on_ && spec_k_ > 0u) {
                    s.context_copy.emplace(s.req.prompt_tokens, std::min<uint32_t>(spec_k_, NcContextCopy::kShortest));
                }
                if (recycler_on_ && spec_k_ > 0u) {
                    armature::cache::HybridRecyclerConfig rc;
                    rc.recycler.min_edge_weight = kRecyclerMinEdgeWeight;
                    s.recycler = std::make_unique<armature::cache::HybridRecyclerDrafter>(rc, eos_);
                    s.recycler->ingest(s.req.prompt_tokens.data(), s.req.prompt_tokens.size());
                }
            }
            if (sampled_mtp_on_ && spec_k_ > 0u && s.req.sampling.temperature > 0.0f &&
                s.req.sampling.logit_bias.empty()) {
                s.sampled_window.emplace(spec_k_);
            }
            if (s.req.sampling.has_thinking_budget) {
                s.think.start(think_open_id_, think_close_id_, s.req.sampling.thinking_budget,
                              s.req.sampling.max_tokens, s.req.prompt_tokens);
            }
            if (system_checkpoint_on_) {
                const uint32_t se = detect_tekken_system_end(s.req.prompt_tokens);
                const uint32_t L  = uint32_t(s.req.prompt_tokens.size());
                if (se >= kSystemCheckpointMinTokens && L > 1u && se < L - 1u) s.system_end = se;
            }
            active_.fetch_add(1u, std::memory_order_relaxed);
            prompt_tokens_total_.fetch_add(s.req.prompt_tokens.size(), std::memory_order_relaxed);
            admitted->pop_back();
        }
    }

    // MTP drafting applies to greedy requests (T = 0, exact argmax) and, when MAGNETO_NC_SAMPLED_MTP=1,
    // sampled requests (T > 0, no logit_bias, exact speculative rejection sampling with NcSampledWindow).
    bool spec_greedy(const Seq& s) const noexcept {
        return spec_k_ > 0u && runtime_spec_.load(std::memory_order_relaxed) && !(s.req.sampling.temperature > 0.0f) &&
               s.req.sampling.logit_bias.empty();
    }
    bool spec_sampled(const Seq& s) const noexcept {
        return spec_k_ > 0u && runtime_spec_.load(std::memory_order_relaxed) && sampled_mtp_on_ &&
               (s.req.sampling.temperature > 0.0f) && s.req.sampling.logit_bias.empty();
    }
    bool spec_active(const Seq& s) const noexcept { return spec_greedy(s) || spec_sampled(s); }

    // Attempts ContextCopy proposals for `s`. On hit, populates s.vin[1..k] (and deterministic q(d)=1.0 when T > 0),
    // sets s.draft_from_copy = true, and returns true so run_mtp runs KV catch-up only (`want = false`).
    bool try_context_copy(Seq& s, uint32_t depth) {
        if (!context_copy_on_ || !s.context_copy || !spec_active(s)) return false;
        const uint32_t cur_len = graph_->state_pool().seq_len(s.slot);
        if (cur_len + 1u >= cfg_.max_model_len) return false;
        const uint32_t max_k = std::min<uint32_t>(depth, cfg_.max_model_len - cur_len - 1u);
        if (max_k == 0u) return false;
        const std::vector<int32_t> copied = s.context_copy->propose(max_k);
        if (copied.empty()) return false;
        const uint32_t k = uint32_t(copied.size());
        for (uint32_t j = 0; j < k; ++j) {
            s.vin[1u + j] = copied[j];
            if (spec_sampled(s)) s.draft_dists[j] = NcSparseDist::deterministic(copied[j]);
        }
        s.ndraft          = k;
        s.draft_from_copy = true;
        s.window_armed    = false;
        return true;
    }

    // Opt-in train-free drafter; same contract as `try_context_copy`.
    bool try_recycler(Seq& s, uint32_t depth) {
        if (!s.recycler || !spec_active(s)) return false;
        const uint32_t cur_len = graph_->state_pool().seq_len(s.slot);
        if (cur_len + 1u >= cfg_.max_model_len) return false;
        const uint32_t max_k = std::min<uint32_t>(depth, cfg_.max_model_len - cur_len - 1u);
        std::array<int32_t, kNcMtpMaxDepth> out{};
        const uint32_t k = s.recycler->propose(out.data(), std::min<uint32_t>(max_k, kNcMtpMaxDepth));
        if (k == 0u) return false;
        for (uint32_t j = 0; j < k; ++j) {
            s.vin[1u + j] = out[j];
            if (spec_sampled(s)) s.draft_dists[j] = NcSparseDist::deterministic(out[j]);
        }
        s.ndraft              = k;
        s.draft_from_recycler = true;
        s.window_armed        = false;
        return true;
    }

    // Opt-in Wave 9 MorphSpec drafter (`MAGNETO_NC_W9_MORPH_SPEC=1`): bypasses 3-step GPU MTP forward when
    // confident `k >= 2` tokens are proposed; verified by the exact same rows-exact trunk path (0-bit T=0 parity).
    // [R1] `neural_k` = MTP drafts the slot would get instead; the chain must beat them (nc_morph_beats_neural).
    bool try_morph_spec(Seq& s, uint32_t depth, uint32_t neural_k) {
        if (!morph_spec_on_ || s.slot >= morph_slots_.size() || !morph_slots_[s.slot] || !spec_active(s)) return false;
        const uint32_t cur_len = graph_->state_pool().seq_len(s.slot);
        if (cur_len + 1u >= cfg_.max_model_len) return false;
        const uint32_t max_k = std::min<uint32_t>({depth, cfg_.max_model_len - cur_len - 1u, kNcMtpMaxDepth});
        if (max_k < 2u) return false;
        std::array<int32_t, kNcMtpMaxDepth> out{};
        double                              expected_acc = 0.0;
        const uint32_t k = morph_slots_[s.slot]->propose_chain(std::span<int32_t>(out.data(), max_k), &expected_acc);
        if (k < 2u) return false;
        if (lazy_mtp_on_ && !nc_morph_beats_neural(expected_acc, k, neural_k, s.neural_ema.value(), decoding_seqs())) {
            return false;
        }
        const uint32_t vocab = graph_->vocab_size();
        for (uint32_t j = 0; j < k; ++j) {
            if (out[j] < 0 || uint32_t(out[j]) >= vocab) return false;
        }
        for (uint32_t j = 0; j < k; ++j) {
            s.vin[1u + j] = out[j];
            if (spec_sampled(s)) s.draft_dists[j] = NcSparseDist::deterministic(out[j]);
        }
        s.ndraft           = k;
        s.draft_from_morph = true;
        s.window_armed     = false;
        return true;
    }

    // One MTP catch-up (+ first draft) job: MTP rows at positions pos0 .. pos0 + toks.size() - 1 pairing toks[j] (the
    // token at trunk position pos0 + j + 1) with the last trunk forward's hidden row h_row + j.
    struct MtpJob {
        Seq*                 s       = nullptr;
        uint32_t             pos0    = 0;
        std::vector<int32_t> toks;
        int32_t              h_row   = 0;
        bool                 want    = true;
        bool                 sampled = false;
        uint32_t             stash_rows = 0;   // [R1] leading rows whose hidden states sit in the slot's stash
        uint32_t             stash_off  = 0;   // [R4] starting row offset in the slot's stash
    };

    // True when the next draft must come from MTP. No drafts at all while the think guard is biasing (such a step
    // samples one biased token) or when no speculative records are free; otherwise MorphSpec, ContextCopy and the
    // recycler may supply them (rollback MAGNETO_NO_NC_R1_LAZY_MTP=1: MorphSpec alone when it is on). The records are
    // leased BEFORE drafting, so a draft that exists can always be verified. `depth` = MTP drafts of this slot's next
    // step, `free_depth` >= depth = limit of the train-free drafters.
    bool needs_mtp_draft(Seq& s, uint32_t depth, uint32_t free_depth) {
        s.plan_k = depth;
        if (free_depth == 0u || s.think.bias() > 0.0f) return false;
        if (!graph_->state_pool().acquire_spec(s.slot)) return false;
        if (morph_spec_on_) {
            if (try_morph_spec(s, free_depth, depth)) return false;
            if (!lazy_mtp_on_) return depth > 0u;
        }
        return !try_context_copy(s, free_depth) && !try_recycler(s, free_depth) && depth > 0u;
    }

    // [R2/R3] The best train-free chain of `s` with per-step acceptance probabilities: MorphSpec reports its own
    // via zero-alloc `propose_chain_with_probs`, ContextCopy and the recycler use what this request measured so far.
    enum class ChainSource : uint8_t { None, Morph, Copy, Recycler };
    struct PlanSlot {
        size_t           job = 0;
        ChainSource      src = ChainSource::None;
        NcTrainFreeChain chain;
    };
    ChainSource best_chain(Seq& s, uint32_t max_k, NcTrainFreeChain* out) {
        ChainSource    src   = ChainSource::None;
        double         best  = 0.0;
        const uint32_t vocab = graph_->vocab_size();
        *out                 = NcTrainFreeChain{};
        if (max_k == 0u) return src;
        const auto offer = [&](const NcTrainFreeChain& c, ChainSource from) {
            const double e = c.expected();
            if (e > best) best = e, src = from, *out = c;
        };
        if (morph_spec_on_ && s.slot < morph_slots_.size() && morph_slots_[s.slot]) {
            std::array<int32_t, kNcTrainFreeMaxDepth> tbuf{};
            std::array<float, kNcTrainFreeMaxDepth>   pbuf{};
            const uint32_t cap = std::min<uint32_t>(max_k, kNcTrainFreeMaxDepth);
            const uint32_t k   = morph_slots_[s.slot]->propose_chain_with_probs(
                std::span<int32_t>(tbuf.data(), cap), std::span<float>(pbuf.data(), cap));
            NcTrainFreeChain c;
            for (uint32_t j = 0; j < k && c.push(tbuf[j], pbuf[j], vocab); ++j) {}
            offer(c, ChainSource::Morph);
        }
        if (context_copy_on_ && s.context_copy) {
            NcTrainFreeChain c;
            for (int32_t t : s.context_copy->propose(max_k)) {
                if (!c.push(t, s.copy_p.p, vocab)) break;
            }
            offer(c, ChainSource::Copy);
        }
        if (s.recycler) {
            std::array<int32_t, kNcTrainFreeMaxDepth> t{};
            const uint32_t   k = s.recycler->propose(t.data(), std::min<uint32_t>(max_k, uint32_t(t.size())));
            NcTrainFreeChain c;
            for (uint32_t j = 0; j < k && c.push(t[j], s.recycler_p.p, vocab); ++j) {}
            offer(c, ChainSource::Recycler);
        }
        return src;
    }

    // [R2/R3] One plan for the whole next step: every slot's source (train-free chain, MTP, nothing) and depth
    // maximize the expected tokens per ms under the measured verify / MTP / KV-catchup cost. Zero steady-state heap
    // allocations via persistent `plan_slots_`, `plan_in_`, `plan_scratch_`, and `plan_out_`.
    uint32_t plan_drafts_calibrated(std::vector<MtpJob>& jobs, const std::vector<uint8_t>& may_draft) {
        const uint32_t B = decoding_seqs();
        for (MtpJob& j : jobs) j.want = false, j.s->plan_k = 0u;
        if (!depth_planner_.batch_allows_spec(B)) return 0u;
        plan_slots_.clear();
        const uint32_t free_k = nc_r2_train_free_depth(B, spec_k_, deep_chain_on_);
        for (size_t i = 0; i < jobs.size(); ++i) {
            Seq& s = *jobs[i].s;
            if (may_draft[i] == 0u || s.think.bias() > 0.0f || !graph_->state_pool().acquire_spec(s.slot)) continue;
            PlanSlot       x;
            const uint32_t len = graph_->state_pool().seq_len(s.slot);
            x.job              = i;
            x.src = best_chain(s, std::min(free_k, cfg_.max_model_len > len + 1u ? cfg_.max_model_len - len - 1u : 0u), &x.chain);
            plan_slots_.push_back(x);
        }
        if (plan_slots_.empty()) return 0u;
        // Decoding sequences that get no new draft here still verify their rows in the same step.
        plan_in_.assign(std::max<size_t>(plan_slots_.size(), B), armature::cache::DraftSlotInput{});
        uint32_t rows = kNcR2MaxStepRows;
        for (size_t i = 0; i < plan_slots_.size(); ++i) {
            const Seq& s                = *jobs[plan_slots_[i].job].s;
            plan_in_[i].p_chain         = plan_slots_[i].chain.p_chain();
            plan_in_[i].neural_ema      = s.neural_depth.step_prob(s.neural_ema.value());
            plan_in_[i].neural_max_depth = spec_k_;
        }
        for (const Seq& s : seqs_) {
            if (s.active && !s.prefilling) rows -= std::min(rows, s.ndraft);
        }
        armature::cache::plan_batched_draft_depths_into(
            plan_in_, cost_.verify,
            cost_.planner(rows, std::max(free_k, spec_k_), lazy_mtp_on_ && catchup_price_r3_),
            &plan_scratch_, &plan_out_);
        uint32_t max_k = 0u;
        for (size_t i = 0; i < plan_slots_.size() && i < plan_out_.slots.size(); ++i) {
            const armature::cache::DraftSourceDecision& d = plan_out_.slots[i];
            MtpJob&                                     j = jobs[plan_slots_[i].job];
            Seq&                                        s = *j.s;
            if (d.source == armature::cache::DraftSource::Neural) {
                s.plan_k = std::min(d.depth, spec_k_);
                j.want   = s.plan_k > 0u;
                max_k    = std::max(max_k, s.plan_k);
            } else if (d.source == armature::cache::DraftSource::TrainFree) {
                const uint32_t k = std::min({d.depth, plan_slots_[i].chain.length, graph_->state_pool().extend_spec(s.slot, d.depth)});
                for (uint32_t t = 0; t < k; ++t) {
                    s.vin[1u + t] = plan_slots_[i].chain.tokens[t];
                    if (spec_sampled(s)) s.draft_dists[t] = NcSparseDist::deterministic(plan_slots_[i].chain.tokens[t]);
                }
                s.ndraft              = k;
                s.draft_from_morph    = plan_slots_[i].src == ChainSource::Morph;
                s.draft_from_copy     = plan_slots_[i].src == ChainSource::Copy;
                s.draft_from_recycler = plan_slots_[i].src == ChainSource::Recycler;
                s.window_armed        = false;
            }
        }
        return max_k;
    }

    // [R2] Acceptance bookkeeping of one decode step (proposed == 0: plain step). Drafters that did not run drift back to
    // their priors.
    void observe_sources(Seq& s, uint32_t proposed, uint32_t accepted) const {
        const bool neural = proposed > 0u && !train_free_draft(s);
        if (neural) {
            s.neural_ema.observe(proposed, accepted);
            s.neural_depth.observe(proposed);
        } else if (cal_gate_on_) {
            nc_r2_decay(&s.neural_ema.ema, kNcR2NeuralPrior);
        }
        if (proposed > 0u && s.draft_from_copy) s.copy_p.observe(proposed, accepted);
        else s.copy_p.decay();
        if (proposed > 0u && s.draft_from_recycler) s.recycler_p.observe(proposed, accepted);
        else s.recycler_p.decay();
    }
    // A fully accepted chain that the planner cut below ContextCopy's shortest match is a hit, not a miss.
    static uint32_t copy_outcome(uint32_t proposed, uint32_t accepted) noexcept {
        return accepted == proposed ? std::max(accepted, NcContextCopy::kShortest) : accepted;
    }

    // [R1] Per-slot form of plan_depth + needs_mtp_draft: fills want / plan_k of every job and returns the largest MTP
    // depth any of them needs. Without ragged depths every slot gets the batch-wide plan_depth().
    uint32_t plan_drafts(std::vector<MtpJob>& jobs, const std::vector<uint8_t>& may_draft) {
        if (cal_gate_on_) return plan_drafts_calibrated(jobs, may_draft);
        const uint32_t B    = decoding_seqs();
        uint32_t       uni  = 0u;
        if (!ragged_depth_on_ && std::any_of(may_draft.begin(), may_draft.end(), [](uint8_t v) { return v != 0u; })) {
            uni = plan_depth();
        }
        uint32_t max_k = 0u;
        for (size_t i = 0; i < jobs.size(); ++i) {
            MtpJob& j = jobs[i];
            j.want    = false;
            if (may_draft[i] == 0u) continue;
            uint32_t k = uni, free_k = uni;
            if (ragged_depth_on_) {
                k      = nc_r1_slot_depth(j.s->neural_ema.value(), B, spec_k_, &j.s->depth_gated);
                free_k = depth_planner_.batch_allows_spec(B) ? spec_k_ : 0u;
            }
            j.want = needs_mtp_draft(*j.s, k, free_k);
            if (j.want) max_k = std::max(max_k, k);
        }
        return max_k;
    }

    uint32_t decoding_seqs() const noexcept {
        uint32_t n = 0;
        for (const Seq& s : seqs_) n += s.active && !s.prefilling ? 1u : 0u;
        return n;
    }

    // Batch-wide draft depth of the next step (MAGNETO_NO_NC_R1_RAGGED_C4=1 or no ragged graphs; see plan_drafts).
    uint32_t plan_depth() {
        std::array<float, kNcMaxBatchSeqs>   ema{};
        std::array<uint8_t, kNcMaxBatchSeqs> on{};
        const size_t                         n = std::min<size_t>(seqs_.size(), ema.size());
        for (size_t i = 0; i < n; ++i) {
            ema[i] = seqs_[i].mtp_ema.value();
            on[i]  = seqs_[i].active && !seqs_[i].prefilling ? 1u : 0u;
        }
        return depth_planner_.plan(std::span<const float>(ema.data(), n), std::span<const uint8_t>(on.data(), n), spec_k_);
    }

    static bool train_free_draft(const Seq& s) noexcept {
        return s.draft_from_copy || s.draft_from_recycler || s.draft_from_morph;
    }

    static void clear_drafts(Seq& s) noexcept {
        s.ndraft              = 0u;
        s.draft_from_copy     = false;
        s.draft_from_recycler = false;
        s.draft_from_morph    = false;
        s.window_armed        = false;
    }

    // `s.req.sampling`, plus the think-guard bias when active (built into `scratch`).
    static const SamplingParams& row_sampling(const Seq& s, SamplingParams* scratch) {
        const float bias = s.think.bias();
        if (!(bias > 0.0f)) return s.req.sampling;
        *scratch = s.req.sampling;
        scratch->logit_bias.emplace_back(s.think.close_id, bias);
        return *scratch;
    }

    void sync_graph_metrics() noexcept {
        if (!graph_) return;
        const NemoChonkGraphMetrics gm = graph_->metrics();
        graph_hits_.store(gm.hip_graph_hits, std::memory_order_relaxed);
        graph_misses_.store(gm.hip_graph_misses, std::memory_order_relaxed);
        graph_settling_ = gm.hip_graph_misses + gm.hip_graph_captures;
        graph_eager_ineligible_.store(gm.steps_eager_ineligible, std::memory_order_relaxed);
        mtp_eager_ineligible_.store(gm.mtp_eager_ineligible, std::memory_order_relaxed);
    }

    // One graph forward + bookkeeping. On success, greedy_only rows are in greedy_ids_; on failure every sequence of the
    // step is finished with the error.
    Status run_forward(const std::vector<NcSeqInput>& in, const std::vector<Seq*>& who, bool* greedy_only_out) {
        // Every row greedy (T == 0, no logit_bias: sample_row would add it before its argmax) -> the graph reduces
        // the rows on device and downloads 8 B / row / rank instead of the F32 vocab shard.
        bool greedy_only = true;
        for (uint32_t i = 0; i < in.size() && greedy_only; ++i) {
            if (!in[i].want_logits && !in[i].all_logits) continue;
            const SamplingParams& sp = who[i]->req.sampling;
            greedy_only = (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) && sp.logit_bias.empty() &&
                          !(who[i]->think.bias() > 0.0f);
        }
        const auto       t0 = Clock::now();
        NcForwardRequest req;
        req.seqs        = std::span<const NcSeqInput>(in.data(), in.size());
        req.greedy_only = greedy_only;
        NcForwardResult res;
        Status          st = graph_->forward(req, &res);
        gpu_step_ns_.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                               std::memory_order_relaxed);
        gpu_steps_.fetch_add(1u, std::memory_order_relaxed);
        sync_graph_metrics();
        if (st.ok() && greedy_only && res.num_logit_rows > 0u) {
            greedy_ids_.resize(res.num_logit_rows);
            st = graph_->greedy(greedy_ids_);
        }
        if (!st.ok()) {
            for (Seq* s : who) {
                if (s->active) {
                    clear_drafts(*s);
                    graph_->state_pool().release_spec(s->slot);
                    finish_seq(*s, FinishReason::Error, nullptr, 0u, st.message);
                    ++step_errors_terminated_;
                }
            }
            return st;
        }
        *greedy_only_out = greedy_only;
        return Status::Ok();
    }

    // Token of logits row `row` for `s` (device argmax when greedy_only, else host sampling).
    bool pick(Seq& s, uint32_t row, bool greedy_only, int32_t* tok) {
        if (greedy_only) {
            *tok = greedy_ids_[row];
            return true;
        }
        SamplingParams biased;
        if (Status ss = graph_->sample_row(row, row_sampling(s, &biased), &s.rng, tok); !ss.ok()) {
            finish_seq(s, FinishReason::Error, nullptr, 0u, ss.message);
            return false;
        }
        return true;
    }

    // [nc-w4-mtp-chain / Wave 12] The whole catch-up + K - 1 chained drafts can run as ONE graph_->mtp_forward_chain
    // call when at least one job wants greedy MTP drafts and every job is non-sampled and stays inside max_model_len.
    // Under Wave 12 (`ragged_graph_on_`, default ON), slots that already have Morph/ContextCopy/Recycler drafts
    // (`want == false`) ride along for their MTP KV catch-up while their unused chain outputs are masked out.
    bool chain_eligible(const std::vector<MtpJob>& jobs, uint32_t depth_k) const {
        std::array<NcMtpJobDesc, kNcMaxBatchSeqs> desc{};
        if (jobs.size() > desc.size()) return false;
        for (size_t i = 0; i < jobs.size(); ++i) {
            desc[i].pos0     = jobs[i].pos0;
            desc[i].n_tokens = uint32_t(jobs[i].toks.size());
            desc[i].h_row    = jobs[i].h_row;
            desc[i].want     = jobs[i].want;
            desc[i].sampled  = jobs[i].sampled;
        }
        return nc_w12_mtp_chain_eligible(std::span<const NcMtpJobDesc>(desc.data(), jobs.size()), depth_k,
                                         cfg_.max_model_len, mtp_chain_w4_, ragged_graph_on_);
    }

    // Runs the catch-up forward and, for want-draft jobs, K - 1 chained one-row draft steps; stores the drafts in
    // s.vin[1 ..] / s.ndraft (and s.draft_dists for T > 0). Must directly follow the trunk forward the jobs' h rows
    // come from. `depth_k` (<= spec_k_) = drafts per want-draft job. Leases of sequences left without a draft are returned.
    Status run_mtp(std::vector<MtpJob>& jobs, uint32_t depth_k, bool kv_only = false) {
        const Status st = run_mtp_jobs(jobs, depth_k, kv_only);
        sync_graph_metrics();
        for (const MtpJob& j : jobs) {
            if (st.ok()) {
                note_mtp_rows(j);
                if (j.s->ndraft == 0u) graph_->state_pool().release_spec(j.s->slot);
            } else {
                clear_drafts(*j.s);
                graph_->state_pool().release_spec(j.s->slot);
            }
        }
        return st;
    }

    // [R1] Decode-step catch-up: slots without a neural draft only park their hidden rows (no MTP forward at all when no
    // slot wants one); the parked rows are caught up in one KV-only forward right before they are needed.
    Status run_mtp_lazy(std::vector<MtpJob>& jobs, uint32_t depth_k) {
        std::vector<NcMtpStash> stash;
        std::vector<MtpJob>     kv, draft;
        for (const MtpJob& j : jobs) {
            const NcLazyMtpPlan p = nc_lazy_mtp_plan(&j.s->lazy, j.pos0, uint32_t(j.toks.size()), j.want);
            if (p.stash_n > 0u) stash.push_back({j.s->slot, uint32_t(j.h_row), p.stash_n, p.stash_dst});
            const auto add = [&](const NcLazyMtpRun& run, bool want, std::vector<MtpJob>* out) {
                if (run.rows == 0u) return;
                MtpJob m;
                m.s          = j.s;
                m.pos0       = run.pos0;
                m.h_row      = j.h_row + int32_t(run.h_off);
                m.want       = want;
                m.sampled    = j.sampled;
                m.stash_rows = run.stash_rows;
                // MTP row p pairs hidden state p with token p + 1; hist already holds this step's accepted tokens.
                const auto t0 = j.s->hist.begin() + std::ptrdiff_t(run.pos0) + 1;
                m.toks.assign(t0, t0 + std::ptrdiff_t(run.rows));
                out->push_back(std::move(m));
            };
            add(p.kv, false, &kv);
            add(p.draft, true, &draft);
        }
        Status st = stash.empty() ? Status::Ok() : graph_->mtp_stash(stash);
        if (st.ok() && !kv.empty()) {
            // [R4] Slice KV-only flushes (`kv_only = true, nd = 0`) into sub-batches of <= min(16, max_tokens) rows
            // so >32-row stash flushes never hit "step exceeds max_tokens" and stay inside T <= 16 KV-only HipGraphs.
            const uint32_t kv_cap = std::max<uint32_t>(1u, std::min<uint32_t>(kNcGemvMaxRows, graph_->max_tokens()));
            std::vector<NcLazyMtpKvJobDesc> kv_desc;
            kv_desc.reserve(kv.size());
            for (uint32_t i = 0; i < uint32_t(kv.size()); ++i) {
                kv_desc.push_back(NcLazyMtpKvJobDesc{
                    i, kv[i].pos0, uint32_t(kv[i].toks.size()), kv[i].stash_off, kv[i].stash_rows, kv[i].h_row});
            }
            const auto batches = nc_plan_lazy_mtp_kv_subbatches(kv_desc, kv_cap);
            std::vector<MtpJob> sub_kv;
            for (const auto& batch : batches) {
                sub_kv.clear();
                sub_kv.reserve(batch.size());
                for (const NcLazyMtpKvSlice& sl : batch) {
                    const MtpJob& src = kv[sl.job_idx];
                    MtpJob        m;
                    m.s          = src.s;
                    m.pos0       = sl.pos0;
                    m.h_row      = sl.h_row;
                    m.want       = false;
                    m.sampled    = src.sampled;
                    m.stash_rows = sl.stash_rows;
                    m.stash_off  = sl.stash_off;
                    m.toks.assign(src.toks.begin() + std::ptrdiff_t(sl.tok_off),
                                  src.toks.begin() + std::ptrdiff_t(sl.tok_off + sl.rows));
                    sub_kv.push_back(std::move(m));
                }
                st = run_mtp_jobs(sub_kv, 0u, /*kv_only=*/true);
                if (!st.ok()) break;
                for (const MtpJob& j : sub_kv) note_mtp_rows(j);
            }
        }
        if (st.ok()) {
            st = run_mtp_jobs(draft, depth_k);
        }
        if (st.ok()) {
            for (const MtpJob& j : draft) note_mtp_rows(j);
        }
        sync_graph_metrics();
        for (const MtpJob& j : jobs) {
            if (!st.ok()) {
                clear_drafts(*j.s);
                graph_->state_pool().release_spec(j.s->slot);
            } else if (j.s->ndraft == 0u) {
                graph_->state_pool().release_spec(j.s->slot);
            }
        }
        return st;
    }

    // Terminates all active sequences participating in failed MTP jobs so no waiter hangs and no slot/spec lease leaks.
    void fail_mtp_jobs(const std::vector<MtpJob>& jobs, const Status& err) {
        std::vector<Seq*> affected;
        affected.reserve(jobs.size());
        for (const MtpJob& j : jobs) affected.push_back(j.s);
        step_errors_terminated_ += nc_fail_affected_seqs(
            affected, err,
            [](const Seq& s) { return s.active; },
            [&](Seq& s) {
                clear_drafts(s);
                graph_->state_pool().release_spec(s.slot);
            },
            [&](Seq& s, const Status& st) {
                finish_seq(s, FinishReason::Error, nullptr, 0u, st.message);
            });
    }

    // [R2/R3] run_mtp_jobs + the cost of one drafting chain or decode-sized KV-only catch-up.
    Status run_mtp_jobs(std::vector<MtpJob>& jobs, uint32_t depth_k, bool kv_only = false) {
        if (jobs.empty()) return Status::Ok();
        const bool drafting = depth_k > 0u && !kv_only && std::all_of(jobs.begin(), jobs.end(), [](const MtpJob& j) {
            return j.toks.size() <= kNcExactMaxRows;
        });
        uint32_t kv_rows = 0u;
        if (kv_only) {
            for (const MtpJob& j : jobs) kv_rows += uint32_t(j.toks.size());
        }
        const bool catchup_timing = kv_only && kv_rows > 0u && kv_rows <= (kNcR1MtpStashRows + kNcVerifyMaxRows) * jobs.size();
        sync_graph_metrics();
        const uint64_t settling = graph_settling_;
        const auto     t0       = Clock::now();
        const Status   st       = run_mtp_jobs_impl(jobs, depth_k, kv_only);
        const double   ms       = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        sync_graph_metrics();
        if (st.ok()) {
            const bool clean = graph_settling_ == settling;
            if (drafting) cost_.observe_mtp(depth_k, ms, clean);
            else if (catchup_timing) cost_.observe_kv_catchup(kv_rows, ms, clean);
        }
        return st;
    }

    Status run_mtp_jobs_impl(std::vector<MtpJob>& jobs, uint32_t depth_k, bool kv_only) {
        const auto            t_mtp_start = Clock::now();
        bool                  any_sampled_want = false;
        std::vector<NcMtpSeq> q(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            q[i].slot       = jobs[i].s->slot;
            q[i].pos0       = jobs[i].pos0;
            q[i].tokens     = std::span<const int32_t>(jobs[i].toks.data(), jobs[i].toks.size());
            q[i].h_row      = jobs[i].h_row;
            q[i].want_draft = jobs[i].want;
            q[i].stash_rows = jobs[i].stash_rows;
            q[i].stash_off  = jobs[i].stash_off;
            any_sampled_want = any_sampled_want || (jobs[i].want && jobs[i].sampled);
        }
        NcMtpRequest req;
        req.seqs        = std::span<const NcMtpSeq>(q.data(), q.size());
        req.want_logits = any_sampled_want;
        req.kv_only     = kv_only;
        // MAGNETO_NC_MTP_CHAIN_W4 (default 1): one device-chained call instead of K host round trips (greedy only).
        if (!any_sampled_want && chain_eligible(jobs, depth_k)) {
            const size_t          S = jobs.size();
            std::vector<NcMtpSeq> chain_q = q;
            std::vector<uint8_t>  want_mask(S, 0u);
            for (size_t i = 0; i < S; ++i) {
                chain_q[i].want_draft = true;
                want_mask[i]          = jobs[i].want ? 1u : 0u;
            }
            NcMtpRequest chain_req;
            chain_req.seqs        = std::span<const NcMtpSeq>(chain_q.data(), S);
            chain_req.want_logits = false;
            chain_req.kv_only     = kv_only;
            std::vector<int32_t> out(size_t(depth_k) * S, 0);
            const Status         cs = graph_->mtp_forward_chain(chain_req, depth_k, out);
            if (cs.ok()) {
                nc_w12_apply_mtp_chain_outputs(
                    std::span<const uint8_t>(want_mask.data(), S), std::span<const int32_t>(out.data(), out.size()),
                    depth_k, [&](size_t i, std::span<const int32_t> drafts) {
                        Seq& s = *jobs[i].s;
                        s.ndraft = std::min(uint32_t(drafts.size()), s.plan_k);   // the chain runs to the deepest slot
                        for (uint32_t depth = 0; depth < s.ndraft; ++depth) s.vin[1u + depth] = drafts[depth];
                    });
                return Status::Ok();
            }
            // Unsupported (a shape the chain does not handle, e.g. long prefill catch-up or embed_host) is returned
            // before any state is touched: this call takes the multi-call loop; later eligible steps still try chain.
            if (cs.code != ErrorCode::Unsupported) return cs;
            if (!mtp_chain_unsupported_logged_) {
                mtp_chain_unsupported_logged_ = true;
                std::fprintf(stderr, "[nemochonk_engine] MTP chain unsupported for this step (%s); per-depth fallback\n",
                             cs.message.c_str());
            }
        }
        std::vector<int32_t> d(jobs.size(), 0);
        NCE_TRY(graph_->mtp_forward(req, d));
        // Chain: only want-draft jobs continue (compacted in order; prev_seq = index in the previous call).
        std::vector<Seq*>     live;
        std::vector<uint32_t> prev, pos;
        std::vector<bool>     live_sampled;
        uint32_t              k = 0;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (!jobs[i].want) continue;
            Seq&           s        = *jobs[i].s;
            const uint32_t draft_row = k++;
            const uint32_t last_pos = jobs[i].pos0 + uint32_t(jobs[i].toks.size()) - 1u;
            if (!jobs[i].sampled) {
                s.vin[1] = d[draft_row];
                s.ndraft = 1u;
                live.push_back(&s);
                prev.push_back(uint32_t(i));
                pos.push_back(last_pos);
                live_sampled.push_back(false);
            } else {
                NCE_TRY(graph_->logits_row(draft_row, logits_buf_));
                if (!s.sampled_window) s.sampled_window.emplace(spec_k_);
                s.sampled_window->start();
                s.window_armed  = true;
                s.t_round_start = t_mtp_start;
                const double p_max = nc_untempered_max_prob(logits_buf_);
                if (s.sampled_window->draw(p_max)) {
                    NcSparseDist q_dist = nc_build_draft_nucleus(logits_buf_, s.req.sampling);
                    const int32_t tok   = nc_sample_dist(q_dist, &s.draft_rng);
                    s.vin[1]            = tok;
                    s.draft_dists[0]    = std::move(q_dist);
                    s.ndraft            = 1u;
                    live.push_back(&s);
                    prev.push_back(uint32_t(i));
                    pos.push_back(last_pos);
                    live_sampled.push_back(true);
                } else {
                    s.ndraft = 0u;
                }
            }
        }
        std::vector<int32_t> one(live.size());
        for (uint32_t depth = 1; depth < depth_k && !live.empty(); ++depth) {
            std::vector<NcMtpSeq> c;
            std::vector<Seq*>     next_live;
            std::vector<uint32_t> next_pos;
            std::vector<bool>     next_sampled;
            bool                  any_c_sampled = false;
            for (size_t i = 0; i < live.size(); ++i) {
                if (depth >= live[i]->plan_k) continue;
                const uint32_t p = pos[i] + 1u;
                // The verify of the next step needs positions up to (committed + ndraft) < max_model_len.
                if (p + 2u >= cfg_.max_model_len) continue;
                one[i] = live[i]->vin[depth];
                NcMtpSeq m;
                m.slot       = live[i]->slot;
                m.pos0       = p;
                m.tokens     = std::span<const int32_t>(&one[i], 1u);
                m.h_row      = -1;
                m.prev_seq   = prev[i];
                m.want_draft = true;
                c.push_back(m);
                next_live.push_back(live[i]);
                next_pos.push_back(p);
                next_sampled.push_back(live_sampled[i]);
                any_c_sampled = any_c_sampled || live_sampled[i];
            }
            if (c.empty()) break;
            std::vector<int32_t> dd(c.size(), 0);
            req.seqs        = std::span<const NcMtpSeq>(c.data(), c.size());
            req.want_logits = any_c_sampled;
            req.kv_only     = false;
            NCE_TRY(graph_->mtp_forward(req, dd));
            std::vector<Seq*>     cont_live;
            std::vector<uint32_t> cont_prev, cont_pos;
            std::vector<bool>     cont_sampled;
            for (size_t i = 0; i < next_live.size(); ++i) {
                Seq& s = *next_live[i];
                if (!next_sampled[i]) {
                    s.vin[1u + depth] = dd[i];
                    s.ndraft          = depth + 1u;
                    cont_live.push_back(&s);
                    cont_prev.push_back(uint32_t(i));
                    cont_pos.push_back(next_pos[i]);
                    cont_sampled.push_back(false);
                } else {
                    NCE_TRY(graph_->logits_row(uint32_t(i), logits_buf_));
                    const double p_max = nc_untempered_max_prob(logits_buf_);
                    if (s.sampled_window->draw(p_max)) {
                        NcSparseDist q_dist = nc_build_draft_nucleus(logits_buf_, s.req.sampling);
                        const int32_t tok   = nc_sample_dist(q_dist, &s.draft_rng);
                        s.vin[1u + depth]    = tok;
                        s.draft_dists[depth] = std::move(q_dist);
                        s.ndraft             = depth + 1u;
                        cont_live.push_back(&s);
                        cont_prev.push_back(uint32_t(i));
                        cont_pos.push_back(next_pos[i]);
                        cont_sampled.push_back(true);
                    }
                }
            }
            std::vector<int32_t> next_one(cont_live.size());
            live         = std::move(cont_live);
            prev         = std::move(cont_prev);
            pos          = std::move(cont_pos);
            live_sampled = std::move(cont_sampled);
            one          = std::move(next_one);
        }
        return Status::Ok();
    }

    // One engine step: (1) ONE rows-exact decode / verify forward over every decoding slot, accept + MTP drafts;
    // (2) at most one prefill chunk (its own forward) of the oldest prefilling slot (+ its MTP catch-up).
    Status step() {
        step_errors_terminated_ = 0u;
        const uint32_t budget  = graph_->max_tokens();
        const uint32_t row_cap = graph_->logits_rows_capacity();
        for (Seq& s : seqs_) {
            if (s.active && cancelled(s)) finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "");
            if (s.active && s.req.sampling.max_tokens == 0u) finish_seq(s, FinishReason::Length, nullptr, 0u, "");
        }

        // ---- 1. decode / verify ----
        {
            std::vector<NcSeqInput> in;
            std::vector<Seq*>       who;
            std::vector<uint32_t>   base;
            in.reserve(seqs_.size());
            who.reserve(seqs_.size());
            uint32_t used = 0, rows = 0;
            // A sequence that finished its prefill after the others drafted can push the batch over the limit.
            const bool drop_drafts = !depth_planner_.batch_allows_spec(decoding_seqs());
            for (Seq& s : seqs_) {
                if (!s.active || s.prefilling) continue;
                if (drop_drafts) {
                    clear_drafts(s);
                    graph_->state_pool().release_spec(s.slot);
                }
                const uint32_t len = graph_->state_pool().seq_len(s.slot);
                uint32_t       R   = 1u + (spec_active(s) ? s.ndraft : 0u);
                R                  = std::min<uint32_t>(R, cfg_.max_model_len > len ? cfg_.max_model_len - len : 1u);
                R                  = nc_clamp_verify_rows(R, s.completion, s.req.sampling.max_tokens);
                if (used + R > budget || rows + R > row_cap) continue;
                Status         why;
                const uint32_t granted = nc_reserve_rows(graph_->state_pool(), s.slot, len, R, &why);
                if (granted == 0u) {
                    fail_slot(s, why);
                    continue;
                }
                if (granted < R) {
                    clear_drafts(s);
                    graph_->state_pool().release_spec(s.slot);
                    R = granted;
                }
                s.vin[0] = s.anchor;
                NcSeqInput q;
                q.slot        = s.slot;
                q.tokens      = std::span<const int32_t>(s.vin.data(), R);
                q.verify      = R > 1u;
                q.all_logits  = R > 1u;
                q.want_logits = true;
                in.push_back(q);
                who.push_back(&s);
                base.push_back(len);
                used += R;
                rows += R;
            }
            if (!in.empty()) {
                bool           greedy_only = false;
                const uint64_t settling    = graph_settling_;
                const auto     t_verify    = Clock::now();
                NCE_TRY(run_forward(in, who, &greedy_only));
                const auto          t_verify_end = Clock::now();
                cost_.observe_verify(uint32_t(in.size()), rows,
                                     std::chrono::duration<double, std::milli>(t_verify_end - t_verify).count(),
                                     graph_settling_ == settling);
                std::vector<MtpJob> jobs;
                uint32_t            row = 0, h_row = 0;
                for (uint32_t i = 0; i < in.size(); ++i) {
                    Seq&           s = *who[i];
                    const uint32_t R = uint32_t(in[i].tokens.size());
                    std::array<int32_t, kNcVerifyMaxRows> g{};
                    bool           ok = true;
                    uint32_t       a  = 1u;
                    const uint32_t row0 = row;
                    row += R;
                    const int32_t hr = int32_t(h_row);
                    h_row += R;
                    // Everything below commits `a` tokens: only what the client receives, never tokens verified past the
                    // one that ends the request. `verified` keeps the drafters' acceptance statistics unbiased.
                    uint32_t   verified = 1u;
                    const auto clamp_to_deliverable = [&] {
                        verified = a;
                        a = nc_deliverable_count(s.req.sampling, eos_, s.completion, base[i], cfg_.max_model_len,
                                                 std::span<const int32_t>(g.data(), a));
                    };

                    if (in[i].verify && spec_sampled(s)) {
                        // Exact T > 0 speculative rejection sampling (supports both NcSampledWindow and ContextCopy).
                        const uint32_t K        = R - 1u;
                        uint32_t       accepted = 0u;
                        for (uint32_t j = 0; j < K; ++j) {
                            if (s.think.cut(g.data(), j + 1u) <= j) { // row j needs the think bias: resample it next step
                                a = j;
                                break;
                            }
                            if (Status ls = graph_->logits_row(row0 + j, logits_buf_); !ls.ok()) {
                                finish_seq(s, FinishReason::Error, nullptr, 0u, ls.message);
                                ok = false;
                                break;
                            }
                            const NcSparseDist p       = nc_build_target_dist(logits_buf_, s.req.sampling);
                            const int32_t      d_tok   = s.vin[1u + j];
                            int32_t            out_tok = 0;
                            if (nc_spec_reject_step(p, s.draft_dists[j], d_tok, &s.rng, &out_tok)) {
                                g[j] = d_tok;
                                ++accepted;
                            } else {
                                g[j] = out_tok;
                                a    = j + 1u;
                                break;
                            }
                        }
                        if (ok && accepted == K && s.think.cut(g.data(), K + 1u) <= K) {
                            a = K;
                        } else if (ok && accepted == K) {
                            if (Status ls = graph_->logits_row(row0 + K, logits_buf_); !ls.ok()) {
                                finish_seq(s, FinishReason::Error, nullptr, 0u, ls.message);
                                ok = false;
                            } else {
                                const NcSparseDist p_bonus = nc_build_target_dist(logits_buf_, s.req.sampling);
                                g[K]                       = nc_sample_dist(p_bonus, &s.rng);
                                a                          = K + 1u;
                            }
                        }
                        if (!ok) continue;
                        clamp_to_deliverable();
                        if (Status as = graph_->accept(s.slot, base[i] + a, a); !as.ok()) {
                            finish_seq(s, FinishReason::Error, nullptr, 0u, as.message);
                            continue;
                        }
                        spec_drafts_.fetch_add(1u, std::memory_order_relaxed);
                        spec_draft_tokens_.fetch_add(K, std::memory_order_relaxed);
                        spec_accepted_.fetch_add(a - 1u, std::memory_order_relaxed);
                        s.m.spec_steps += 1u;
                        s.m.spec_proposed += K;
                        s.m.spec_accepted += a - 1u;
                        s.mtp_ema.observe(K, verified - 1u);
                        observe_sources(s, K, verified - 1u);
                        if (s.draft_from_morph && s.slot < morph_slots_.size() && morph_slots_[s.slot]) {
                            morph_slots_[s.slot]->record_outcome(K, verified - 1u);
                        } else if (s.draft_from_copy && s.context_copy) {
                            s.context_copy->observe(copy_outcome(K, verified - 1u));
                        } else if (s.draft_from_recycler && s.recycler) {
                            s.recycler->record_outcome(K, verified - 1u);
                        } else if (s.window_armed && s.sampled_window) {
                            const double elapsed_s = std::chrono::duration<double>(t_verify_end - s.t_round_start).count();
                            s.sampled_window->observe(verified - 1u, elapsed_s);
                        }
                    } else {
                        for (uint32_t j = 0; j < R && ok; ++j) ok = pick(s, row0 + j, greedy_only, &g[j]);
                        if (!ok) continue;
                        if (in[i].verify) {
                            while (a < R && s.vin[a] == g[a - 1u]) ++a;
                            a = s.think.cut(g.data(), a);
                            clamp_to_deliverable();
                            if (Status as = graph_->accept(s.slot, base[i] + a, a); !as.ok()) {
                                finish_seq(s, FinishReason::Error, nullptr, 0u, as.message);
                                continue;
                            }
                            spec_drafts_.fetch_add(1u, std::memory_order_relaxed);
                            spec_draft_tokens_.fetch_add(R - 1u, std::memory_order_relaxed);
                            spec_accepted_.fetch_add(a - 1u, std::memory_order_relaxed);
                            s.m.spec_steps += 1u;
                            s.m.spec_proposed += R - 1u;
                            s.m.spec_accepted += a - 1u;
                            s.mtp_ema.observe(R - 1u, verified - 1u);
                            observe_sources(s, R - 1u, verified - 1u);
                            if (morph_spec_on_ && s.slot < morph_slots_.size() && morph_slots_[s.slot]) {
                                // Early-reject lm_head only activates when S == 1 and may skip rows >= a; rows past the
                                // end of the request must not reach the shared corpus.
                                const uint64_t valid_mask =
                                    (in.size() == 1u || a < verified) ? ((1ULL << a) - 1ULL) : ((1ULL << R) - 1ULL);
                                morph_slots_[s.slot]->observe_verify_greedy(
                                    std::span<const int32_t>(s.vin.data() + 1u, R - 1u),
                                    std::span<const int32_t>(g.data(), R), a - 1u, valid_mask);
                                if (s.draft_from_morph) morph_slots_[s.slot]->record_outcome(R - 1u, verified - 1u);
                            }
                            if (s.draft_from_copy && s.context_copy) s.context_copy->observe(copy_outcome(R - 1u, verified - 1u));
                            if (s.draft_from_recycler && s.recycler) s.recycler->record_outcome(R - 1u, verified - 1u);
                        } else {
                            observe_sources(s, 0u, 0u);
                            if (morph_spec_on_ && spec_greedy(s) && s.slot < morph_slots_.size() &&
                                morph_slots_[s.slot]) {
                                morph_slots_[s.slot]->observe_verify_greedy(
                                    {}, std::span<const int32_t>(g.data(), 1u), 0u, 1ULL);
                            }
                            if (s.window_armed && s.sampled_window) {
                                const double elapsed_s =
                                    std::chrono::duration<double>(t_verify_end - s.t_round_start).count();
                                s.sampled_window->observe(0u, elapsed_s);
                            }
                        }
                    }
                    clear_drafts(s);
                    s.hist.insert(s.hist.end(), g.begin(), g.begin() + a);
                    if (morph_spec_on_ && s.slot < morph_slots_.size() && morph_slots_[s.slot]) {
                        morph_slots_[s.slot]->ingest_committed(std::span<const int32_t>(g.data(), a));
                    }
                    if (s.context_copy) {
                        for (uint32_t j = 0; j < a; ++j) s.context_copy->push(g[j]);
                    }
                    if (s.recycler) s.recycler->ingest(g.data(), a);
                    for (uint32_t j = 0; j < a; ++j) s.think.observe(g[j]);
                    for (uint32_t j = 0; j < a && s.active; ++j) accept_token(s, g[j], base[i] + j + 1u);
                    if (s.active && spec_active(s) && mtp_rows_fit(s, base[i] + a)) {
                        MtpJob job;
                        job.s       = &s;
                        job.pos0    = base[i];
                        job.toks.assign(g.begin(), g.begin() + a);
                        job.h_row   = hr;
                        job.sampled = spec_sampled(s);
                        jobs.push_back(std::move(job));
                    }
                }
                // Batch too large for speculation: no MTP forward at all (the KV rows it skips only cost later drafts some
                // accuracy, never output tokens). Depth 0 because of poor acceptance keeps the KV catch-up, otherwise the
                // planner's probes would draft from a cache with holes and never see acceptance recover.
                if (depth_planner_.batch_allows_spec(decoding_seqs())) {
                    const uint32_t depth_k = plan_drafts(jobs, std::vector<uint8_t>(jobs.size(), 1u));
                    const Status   mst     = lazy_mtp_on_ ? run_mtp_lazy(jobs, depth_k) : run_mtp(jobs, depth_k);
                    if (!mst.ok()) {
                        fail_mtp_jobs(jobs, mst);
                        return mst;
                    }
                }
            }
        }

        // ---- 2. prefill forward (own forward: prompt rows never share a forward with decode rows, so decode stays
        //         rows-exact / scheduling-independent). One prefilling slot: the oldest only. Default ON
        //         (MAGNETO_NO_NC_W12_PACKED_PREFILL=1 rolls back): when the two oldest fit together, pack into one
        //         <= 4096-token forward in deterministic (order, slot) TP=2 lockstep order. ----
        std::vector<Seq*> waiting_pf;
        waiting_pf.reserve(seqs_.size());
        for (Seq& s : seqs_) {
            if (s.active && s.prefilling) waiting_pf.push_back(&s);
        }
        if (waiting_pf.empty()) return Status::Ok();
        std::sort(waiting_pf.begin(), waiting_pf.end(), [](const Seq* a, const Seq* b) {
            return a->order < b->order || (a->order == b->order && a->slot < b->slot);
        });

        auto candidate_of = [](const Seq& s) {
            NcPrefillCandidate c;
            c.slot        = s.slot;
            c.order       = s.order;
            c.prompt_len  = uint32_t(s.req.prompt_tokens.size());
            c.prefill_pos = s.prefill_pos;
            c.system_end  = s.system_end;
            return c;
        };
        // [C2R2] Pack only when the two oldest sequences both fit; otherwise the oldest runs alone and keeps its tail
        // absorb. The second prefix lookup happens only when the oldest leaves room, as the packed scan below does.
        bool     pack_now  = nc_w12_pack_this_step(packed_prefill_on_, waiting_pf.size());
        uint32_t pf_budget = prefill_base_;
        {
            Seq& s = *waiting_pf.front();   // the sequence an unpacked step prefills
            if (!s.looked_up) restore_prefix(s);
            const NcPrefillCandidate c0  = candidate_of(s);
            const uint32_t           seg = nc_w12_prefill_segment(c0);
            const bool               dec = decoding_seqs() > 0u;
            if (pack_now && pack_fit_on_) {
                const uint32_t packed_budget = std::min<uint32_t>(
                    nc_r1_prefill_budget(prefill_base_, 0u, seg, dec, busy_chunk_), kNcW12PackedPrefillMaxTokens);
                pack_now = seg < packed_budget;
                if (pack_now) {
                    Seq& nx = *waiting_pf[1];
                    if (!nx.looked_up) restore_prefix(nx);
                    pack_now = nc_w12_pack_fits(c0, candidate_of(nx), packed_budget, row_cap);
                }
            }
            pf_budget = nc_r1_prefill_budget(prefill_base_, pack_now ? 0u : prefill_absorb_, seg, dec, busy_chunk_);
        }
        const uint32_t eff_budget =
            pack_now ? std::min<uint32_t>(pf_budget, kNcW12PackedPrefillMaxTokens) : pf_budget;
        std::vector<NcPrefillCandidate> cands;
        cands.reserve(pack_now ? waiting_pf.size() : 1u);
        uint32_t rem_scan_budget = eff_budget;
        for (Seq* s : waiting_pf) {
            if (rem_scan_budget == 0u) break;
            if (!s->looked_up) restore_prefix(*s);
            const uint32_t L = uint32_t(s->req.prompt_tokens.size());
            if (s->prefill_pos >= L) continue;
            const NcPrefillCandidate c = candidate_of(*s);
            cands.push_back(c);
            uint32_t take = std::min<uint32_t>(L - s->prefill_pos, rem_scan_budget);
            if (s->system_end > 0u && s->prefill_pos < s->system_end && s->prefill_pos + take > s->system_end) {
                take = s->system_end - s->prefill_pos;
            }
            rem_scan_budget -= take;
            if (!pack_now) break;
        }
        const std::vector<NcPrefillSlice> slices =
            nc_plan_packed_prefill(cands, pf_budget, row_cap, kNcMaxBatchSeqs, pack_now);
        if (slices.empty()) return Status::Ok();
        bool dropped = false;
        for (const NcPrefillSlice& sl : slices) {
            Status why;
            if (nc_reserve_rows(graph_->state_pool(), sl.slot, sl.pos + sl.n - 1u, 1u, &why) == 0u) {
                fail_slot(seqs_[sl.slot], why);
                dropped = true;
            }
        }
        if (dropped) return Status::Ok();

        std::vector<NcSeqInput> in(slices.size());
        std::vector<Seq*>       who(slices.size(), nullptr);
        for (size_t i = 0; i < slices.size(); ++i) {
            const NcPrefillSlice& sl = slices[i];
            Seq*                  pf = &seqs_[sl.slot];
            who[i]                   = pf;
            in[i].slot               = pf->slot;
            in[i].tokens             = std::span<const int32_t>(pf->req.prompt_tokens.data() + sl.pos, sl.n);
            in[i].want_logits        = sl.last;
        }
        bool greedy_only = false;
        NCE_TRY(run_forward(in, who, &greedy_only));

        std::vector<int32_t> first_toks(slices.size(), 0);
        for (size_t i = 0; i < slices.size(); ++i) {
            const NcPrefillSlice& sl = slices[i];
            Seq*                  pf = who[i];
            pf->prefill_pos += sl.n;
            if (sl.last) {
                pf->prefilling = false;
                if (!pick(*pf, sl.logit_row, greedy_only, &first_toks[i])) continue;
                const int32_t first = first_toks[i];
                pf->hist.push_back(first);
                if (morph_spec_on_ && pf->slot < morph_slots_.size() && morph_slots_[pf->slot]) {
                    const int32_t tok_arr[1] = {first};
                    morph_slots_[pf->slot]->ingest_committed(tok_arr);
                }
                if (pf->context_copy) pf->context_copy->push(first);
                if (pf->recycler) pf->recycler->ingest(&first, 1u);
                pf->think.observe(first);
                accept_token(*pf, first);
            }
        }
        // MTP catch-up over all packed chunks: row j pairs hidden state at (sl.h_row + j) with token (sl.pos + j + 1);
        // finishing sequences (`sl.last`) also draft (unless Morph / ContextCopy / Recycler hits).
        {
            std::vector<MtpJob>  jobs;
            std::vector<uint8_t> may_draft;
            bool                 long_rows = false;
            jobs.reserve(slices.size());
            for (size_t i = 0; i < slices.size(); ++i) {
                const NcPrefillSlice& sl = slices[i];
                Seq*                  pf = who[i];
                if (!pf->active || !spec_active(*pf) || !mtp_rows_fit(*pf, sl.pos + sl.n)) continue;
                const uint32_t L = uint32_t(pf->req.prompt_tokens.size());
                MtpJob         job;
                job.s       = pf;
                job.pos0    = sl.pos;
                job.h_row   = int32_t(sl.h_row);
                job.sampled = spec_sampled(*pf);
                job.toks.resize(sl.n);
                for (uint32_t j = 0; j < sl.n; ++j) {
                    job.toks[j] = (sl.pos + j + 1u < L) ? pf->req.prompt_tokens[sl.pos + j + 1u] : first_toks[i];
                }
                jobs.push_back(std::move(job));
                may_draft.push_back(sl.last ? 1u : 0u);
                long_rows = long_rows || sl.n > kNcExactMaxRows;
            }
            if (!jobs.empty()) {
                // [R1] Rows before a drafting one only ever serve as MTP KV: skip their attention / MoE / head.
                const uint32_t depth_k = plan_drafts(jobs, may_draft);
                const Status   mst     = run_mtp(jobs, depth_k, kv_only_mtp_on_ && long_rows);
                if (!mst.ok()) {
                    fail_mtp_jobs(jobs, mst);
                    return mst;
                }
            }
        }
        // Pinned system-message checkpoints or prompt-boundary checkpoints (first tokens are already delivered).
        for (size_t i = 0; i < slices.size(); ++i) {
            const NcPrefillSlice& sl = slices[i];
            Seq*                  pf = who[i];
            if (!pf->active) continue;
            if (pf->system_end > 0u && pf->prefill_pos == pf->system_end) {
                capture_prefix(*pf, /*pinned=*/true);
            } else if (sl.last) {
                defer_prompt_capture(*pf);
            }
        }
        return Status::Ok();
    }

    // Extends the slot's contiguous filled-MTP-rows count by a job that just ran.
    static void note_mtp_rows(const MtpJob& j) {
        if (j.pos0 <= j.s->mtp_len) j.s->mtp_len = std::max(j.s->mtp_len, j.pos0 + uint32_t(j.toks.size()));
    }

    Status run_plp(const std::vector<int32_t>& toks, uint32_t top_k, PromptLogprobsResult* out) {
        const auto t0 = Clock::now();
        NCE_TRY(nc_validate_prompt_tokens(toks, graph_->vocab_size(), cfg_.max_model_len,
                                          /*allow_exact_max_len=*/true, "nemochonk_engine"));
        NemoChonkStatePool& pool = graph_->state_pool();
        uint32_t            slot = 0;
        if (Status s = pool.acquire_any_slot(&slot); !s.ok()) {
            return Status::Err(ErrorCode::Busy, "nemochonk_engine: no free slot for prompt_logprobs");
        }
        out->prompt_token_ids = toks;
        out->rows.assign(toks.size(), {});
        const uint32_t chunk = std::max<uint32_t>(1u, std::min(graph_->max_tokens(), graph_->logits_rows_capacity()));
        Status         st;
        for (uint32_t pos = 0; pos < toks.size() && st.ok();) {
            const uint32_t n = std::min<uint32_t>(chunk, uint32_t(toks.size()) - pos);
            NcSeqInput     q;
            q.slot       = slot;
            q.tokens     = std::span<const int32_t>(toks.data() + pos, n);
            q.all_logits = true;
            NcForwardRequest req;
            req.seqs = std::span<const NcSeqInput>(&q, 1u);
            NcForwardResult res;
            st = graph_->forward(req, &res);
            if (!st.ok()) break;
            // Row j (token pos + j) predicts token pos + j + 1.
            for (uint32_t j = 0; j < n && pos + j + 1u < toks.size() && st.ok(); ++j) {
                st = graph_->logits_row(j, logits_buf_);
                if (st.ok()) append_logprob_entries(logits_buf_, top_k, toks[pos + j + 1u], &out->rows[pos + j + 1u]);
            }
            pos += n;
        }
        pool.free_slot(slot);
        out->eval_ms = ms_since(t0);
        prompt_tokens_total_.fetch_add(toks.size(), std::memory_order_relaxed);
        return st;
    }

    void worker_loop() {
        for (;;) {
            std::deque<std::shared_ptr<PlpJob>> jobs;
            bool                                have_queued = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    if (stop_req_ || !plp_.empty()) return true;
                    if (!queue_.empty()) return true;
                    return active_.load(std::memory_order_relaxed) > 0u;
                });
                if (stop_req_) return;
                jobs.swap(plp_);
                have_queued = !queue_.empty();
            }
            // [R4] Zero-solo-penalty burst drain before admitting: when packed prefill is enabled (or idle with
            // queued requests) and sibling threads are mid-burst-submit or tokenizing, briefly yield/wait (<= 2 ms;
            // 0 ms when both counters are 0) so concurrent bursts pack deterministically.
            if (jobs.empty() && have_queued &&
                (packed_prefill_on_ || active_.load(std::memory_order_relaxed) == 0u)) {
                (void)nc_burst_wait_for_packed_prefill(
                    armature::cache::global_inflight_burst_submits(), armature::cache::global_inflight_tokenizing(),
                    [&] {
                        std::lock_guard<std::mutex> lk(mu_);
                        return stop_req_;
                    },
                    std::chrono::microseconds(2000));
            }
            std::lock_guard<std::mutex> g(gpu_mu_);
            for (auto& j : jobs) j->done.set_value(run_plp(*j->tokens, j->top_k, j->out));
            {
                std::deque<PendingRequest> admitted;
                std::lock_guard<std::mutex> lk(mu_);
                admit_locked(&admitted);
            }
            const Status st = step();
            if (!st.ok()) {
                std::fprintf(stderr, "[nemochonk_engine] step failed: %s\n", st.message.c_str());
                (void)nc_recover_step_error(
                    st, step_errors_terminated_, seqs_,
                    [](const Seq& s) { return s.active; },
                    [&](Seq& s) {
                        clear_drafts(s);
                        graph_->state_pool().release_spec(s.slot);
                    },
                    [&](Seq& s, const Status& err) {
                        finish_seq(s, FinishReason::Error, nullptr, 0u, err.message);
                    });
            }
            publish_slots();
        }
    }

    EngineConfig                    cfg_;
    ModelProbe                      probe_;
    std::unique_ptr<NemoChonkGraph> graph_;
    std::unique_ptr<NemoChonkPrefixCache> prefix_cache_;   // worker / gpu_mu_ only
    std::atomic<uint64_t>           prefix_queries_{0}, prefix_hits_{0};
    std::atomic<uint64_t>           ssd_hits_{0}, ssd_read_bytes_{0}, ssd_read_us_{0};
    std::vector<int32_t>            eos_;
    std::vector<Seq>                seqs_;
    std::vector<float>              logits_buf_;
    std::vector<int32_t>            greedy_ids_;
    std::atomic<uint64_t>           graph_hits_{0}, graph_misses_{0};
    std::atomic<uint64_t>           graph_eager_ineligible_{0}, mtp_eager_ineligible_{0};
    NcMtpDepthPlanner               depth_planner_;   // MAGNETO_NO_NC_ADAPTIVE_MTP=1 = always spec_k_
    uint32_t                        spec_k_ = 0;   // MTP drafts per verify (0 = --spec off)
    std::atomic<bool>               runtime_spec_{false};   // spec_k_ > 0 && not disabled by set_runtime_ab_flags
    bool                            mtp_chain_w4_         = true; // MAGNETO_NC_MTP_CHAIN_W4 (read once in init)
    bool                            context_copy_on_      = true; // MAGNETO_NC_CONTEXT_COPY (default 1)
    bool                            recycler_on_          = false; // MAGNETO_NC_TOKEN_RECYCLER (default 0)
    bool                            morph_spec_on_        = false; // MAGNETO_NC_W9_MORPH_SPEC (default 0)
    bool                            ragged_graph_on_      = true;  // !MAGNETO_NO_NC_W12_RAGGED_GRAPH (default 1)
    bool                            packed_prefill_on_    = true;  // !MAGNETO_NO_NC_W12_PACKED_PREFILL (default 1)
    bool                            pack_fit_on_          = true;  // !MAGNETO_NO_NC_C2R2_PACK_FIT (default 1)
    bool                            kv_only_mtp_on_       = true;  // !MAGNETO_NO_NC_R1_KV_ONLY_MTP_PF
    bool                            lazy_mtp_on_          = true;  // !MAGNETO_NO_NC_R1_LAZY_MTP
    bool                            defer_capture_on_     = true;  // !MAGNETO_NO_NC_R1_DEFER_CAPTURE
    bool                            ragged_depth_on_      = true;  // !MAGNETO_NO_NC_R1_RAGGED_C4 (needs ragged graphs)
    bool                            cal_gate_on_          = true;  // !MAGNETO_NO_NC_R2_CAL_GATE (needs lazy MTP + ragged depths)
    bool                            deep_chain_on_        = true;  // !MAGNETO_NO_NC_R2_DEEP_MORPH (needs the calibrated gate)
    bool                            catchup_price_r3_     = false; // MAGNETO_NC_R3_CATCHUP_PRICE (opt-in default OFF)
    NcStepCostModel                 cost_;                         // [R2/R3] online verify / MTP / catch-up cost; worker only
    std::vector<PlanSlot>                        plan_slots_;      // [R3] persistent zero-alloc planner buffers
    std::vector<armature::cache::DraftSlotInput> plan_in_;
    armature::cache::DraftPlannerScratch         plan_scratch_;
    armature::cache::BatchedDraftPlan            plan_out_;
    uint64_t                        graph_settling_       = 0;     // HipGraph warm-up runs + captures so far
    uint32_t                        busy_chunk_           = 0;     // MAGNETO_NC_R1_BUSY_CHUNK (default 0 = no cap)
    uint32_t                        prefill_base_ = 0, prefill_absorb_ = 0;   // regular chunk + tail rows on top of it
    std::shared_ptr<const armature::cache::MorphVocabTable>          morph_vocab_;
    std::shared_ptr<armature::cache::MorphSessionCorpus>             morph_corpus_;
    std::vector<std::unique_ptr<armature::cache::MorphSpecDrafter>>  morph_slots_;
    int32_t                         think_open_id_        = -1;    // [THINK]; -1 = think guard off
    int32_t                         think_close_id_       = -1;    // [/THINK]
    bool                            sampled_mtp_on_       = true; // MAGNETO_NC_SAMPLED_MTP (default 1)
    bool                            system_checkpoint_on_ = true; // MAGNETO_NC_SYSTEM_CHECKPOINT (default 1)
    uint32_t                        min_cache_tokens_     = kNcDefaultMinCacheTokens; // MAGNETO_NC_MIN_CACHE_TOKENS (default 512)
    bool                            mtp_chain_unsupported_logged_ = false;   // worker thread only
    std::atomic<uint64_t>           spec_draft_tokens_{0}, spec_accepted_{0}, spec_drafts_{0};
    ServerInfo                      server_info_;
    uint64_t                        order_ = 0;
    uint32_t                        step_errors_terminated_ = 0;

    mutable std::mutex                  mu_;       // queue_, plp_, slot_view_, running_ / stop_req_
    std::mutex                          gpu_mu_;   // graph + seqs_
    std::mutex                          life_mu_;  // start / stop
    std::condition_variable             cv_;
    std::deque<PendingRequest>          queue_;
    std::deque<std::shared_ptr<PlpJob>> plp_;
    std::vector<SlotStatus>             slot_view_;
    std::thread                         worker_;
    bool                                running_  = false;
    bool                                stop_req_ = false;

    std::atomic<bool>     ready_{false};
    std::atomic<uint64_t> next_id_{1};
    std::atomic<uint64_t> active_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> generation_tokens_total_{0};
    std::atomic<uint64_t> kv_pages_total_{0};
    std::atomic<uint64_t> kv_pages_free_{0};
    std::atomic<uint64_t> gpu_step_ns_{0};
    std::atomic<uint64_t> gpu_steps_{0};
};

} // namespace

Status create_nemochonk_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "create_nemochonk_engine: null out");
    out->reset();
    ModelProbe probe;
    NCE_TRY(probe_model(cfg.model_path, &probe));
    if (probe.arch != ModelArch::NemoChonk) {
        return unsupported("checkpoint '" + cfg.model_path + "' is not a nemochonk model");
    }
    if (cfg.ep_size > 1u) return unsupported("nemochonk uses tensor parallelism (tp_size=2); ep_size must be 1");
    if (cfg.tp_size != 1u && cfg.tp_size != 2u) return bad("tp_size must be 1 or 2");
    auto eng = std::make_unique<NemoChonkEngine>(cfg);
    NCE_TRY(eng->init(probe));
    *out = std::move(eng);
    return Status::Ok();
}

} // namespace magneto::nemochonk

#undef NCE_TRY
