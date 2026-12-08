// models/qwen4/src/qwen4_engine.cpp — `Qwen4Engine` (TP=1 / TP=2) behind `Engine::create()`.
//
// Pure C++20 (ZERO <hip/...>): everything GPU-side goes through `Qwen4Graph`, `Qwen4MtpDrafter` and the
// `HipDevice` abstraction.
//
// Threading: one worker thread owns the graph, the state pool and the drafters. Public methods only touch
// `mu_`-guarded queues, atomics and the (mutex-guarded) slot snapshot. User callbacks are invoked from the
// worker thread with NO engine lock held.
//
// Request lifecycle (per pool slot): admit -> chunked prefill (chunk boundaries are a function of the prompt
// length only) -> first token sampled from the last prompt row -> decode steps. A "decode step" feeds the last
// sampled-but-unprocessed token (the ANCHOR, at position L = seq_len(slot)).
//
// Speculative decoding (greedy only, T == 0):
//   drafts d_0..d_{m-1} (suffix automaton and/or MTP) are verified in the same forward as the anchor:
//   tokens = [anchor, d_0, .., d_{m-1}], `verify = true`, `all_logits = true`. Row i's argmax is the token the
//   plain decode would have produced after tokens[0..i]. Accept d_i while argmax_i == d_i; the emitted tokens are
//   d_0..d_{a-1} plus the bonus argmax_a; `commit_verify(slot, a + 1)` keeps exactly the accepted rows (recurrent
//   record, seq_len, PLE context, QSA pending ring). Zero drafts => the plain non-verify 1-row decode path (spec on
//   with no draft is literally the spec-off code path). T > 0 requests, requests under `min_tokens` and requests
//   near `max_tokens` / `max_model_len` never draft.
//   MTP bookkeeping: after every step (verify or plain) `ingest_rows` is fed the processed rows
//   [anchor, d_0..d_{a-1}] and their hidden states, so the MTP KV layer is complete and the next anchor (the
//   bonus token) finds its pending hidden state at anchor_pos - 1.
//
// Order of operations per step (the MTP head reuses `Qwen4Graph::logits_shard`): forward -> host-sample ALL rows ->
// commit_verify -> ingest_rows -> (next step) propose -> forward.

#include "qwen4/config.hpp"
#include "qwen4/constants.hpp"
#include "qwen4/qwen4_tokenizer.hpp"
#include "qwen4/register_model.hpp"

#include "qwen4_dflash.hpp"
#include "qwen4_graph.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_verify_util.hpp"

#include "blake3.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"

#include "../../../core/runtime/scheduler.hpp"
#include "../../../core/runtime/suffix_automaton.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace magneto::qwen4 {

// Engine factory registered by register_model.cpp (no public header).
Status create_qwen4_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "qwen4_engine: " + m); }
Status unsupported(const std::string& m) { return Status::Err(ErrorCode::Unsupported, "qwen4_engine: " + m); }

#define Q4E_TRY(expr)                           \
    do {                                        \
        ::magneto::Status q4e_s_ = (expr);      \
        if (!q4e_s_.ok()) return q4e_s_;        \
    } while (0)

// Spec decoding is only profitable at small batch (each verify forward must stay a single captured step).
constexpr uint32_t kMtpMaxBatch            = 4;    // max batch fitting one 16-row verify HipGraph at k=3
constexpr uint32_t kDFlashMaxBatch         = 2;    // serial DFlash2 wins at c=1..2; c>=3 uses unsplit plain decode
constexpr uint32_t kMinPrefixCaptureTokens = 256;  // skip capture overhead on tiny short prompts
// MTP / cascade chain depth (verify window <= 4 rows). DFlash2 may go up to kQ4MaxSpecRows (block_size - 1).
constexpr uint32_t kQ4MtpMaxK = 3;
// DFlash2 verifies at most this many sequences per forward (B * (1 + m) <= kQ4GraphMaxRows still leaves m >= 3).
constexpr uint32_t kDFlashGroupMax = 4;

// Size of the drafter `.fitq` (file, or the largest `*.fitq` of a directory): VRAM reserve estimate only.
uint64_t fitq_path_bytes(const std::string& path) noexcept {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) return uint64_t(fs::file_size(path, ec));
    uint64_t best = 0;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() == ".fitq") {
            std::error_code e2;
            best = std::max<uint64_t>(best, uint64_t(fs::file_size(it->path(), e2)));
        }
    }
    return best;
}
constexpr float    kMaskBias     = -1.0e30f;

const char* spec_mode_str(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::Off:         return "off";
        case SpecMode::SuffixOnly:  return "suffix";
        case SpecMode::DSpark:      return "dspark";
        case SpecMode::Cascade:     return "cascade";
        case SpecMode::DFlash2:     return "dflash2";
        case SpecMode::DFlash2Tree: return "dflash2_tree";
        case SpecMode::Mtp:         return "mtp";
    }
    return "unknown";
}

bool is_plain_greedy(const SamplingParams& p) noexcept { return !(p.temperature > 0.0f) && p.logit_bias.empty(); }

float sane(float x) noexcept { return std::isfinite(x) ? x : kMaskBias; }

// Exact temperature-1 log-softmax row + top-K (ties -> lowest id) + the actual target token entry (no softcap).
void fill_logprob_row(std::span<const float> lg, int32_t target, uint32_t top_k, std::vector<LogprobEntry>* out) {
    const size_t V = lg.size();
    float        mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < V; ++i) mx = std::max(mx, sane(lg[i]));
    double sum = 0.0;
    for (size_t i = 0; i < V; ++i) sum += std::exp(double(sane(lg[i]) - mx));
    const double lse = double(mx) + std::log(sum);

    const size_t K = std::min<size_t>(top_k, V);
    std::vector<std::pair<float, int32_t>> best;  // sorted desc by value, ascending id among equals
    best.reserve(K + 1u);
    if (K > 0u) {
        for (size_t i = 0; i < V; ++i) {
            const float v = sane(lg[i]);
            if (best.size() >= K && !(v > best.back().first)) continue;
            size_t pos = best.size();
            while (pos > 0u && best[pos - 1u].first < v) --pos;
            best.insert(best.begin() + std::ptrdiff_t(pos), {v, int32_t(i)});
            if (best.size() > K) best.pop_back();
        }
    }
    out->clear();
    out->reserve(best.size() + 1u);
    bool have_target = false;
    for (size_t r = 0; r < best.size(); ++r) {
        LogprobEntry e;
        e.token_id = best[r].second;
        e.logprob  = float(double(best[r].first) - lse);
        e.rank     = int32_t(r + 1u);
        out->push_back(e);
        have_target = have_target || best[r].second == target;
    }
    if (!have_target && target >= 0 && size_t(target) < V) {
        const float vt   = sane(lg[size_t(target)]);
        int32_t     rank = 1;
        for (size_t i = 0; i < V; ++i) {
            const float v = sane(lg[i]);
            if (v > vt || (v == vt && int32_t(i) < target)) ++rank;
        }
        LogprobEntry e;
        e.token_id = target;
        e.logprob  = float(double(vt) - lse);
        e.rank     = rank;
        out->push_back(e);
    }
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
    enum class Phase : uint8_t { Prefill, Decode };

    bool              active      = false;
    uint32_t          slot        = 0;
    uint64_t          order       = 0;   // admission order (prefill FIFO)
    GenerationRequest req;
    TokenCallback     cb;
    Phase             phase       = Phase::Prefill;
    uint32_t          prefill_pos = 0;
    uint32_t          completion  = 0;
    int32_t           anchor      = 0;   // last sampled token, not yet processed by the model
    uint64_t          rng         = 0;
    bool              use_mtp     = false;
    bool              use_dflash  = false;   // DFlash2 draft KV is complete (every processed row ingested)
    bool              use_suffix  = false;
    bool              first_done  = false;
    std::vector<int32_t> gen_tokens;
    RequestMetrics    m;
    Clock::time_point t_admit;
    Clock::time_point t_first;
};

class Qwen4Engine final : public Engine {
public:
    explicit Qwen4Engine(const EngineConfig& cfg) : cfg_(cfg) {}

    ~Qwen4Engine() override { stop(); }

    // ------------------------------------------------------------------------------------------------
    Status init(const ModelProbe& probe) {
        probe_ = probe;

        // ---- tokenizer + chat encoder (best effort unless the user pointed at a directory explicitly) ----
        {
            const bool        explicit_dir = !cfg_.tokenizer_dir.empty();
            std::string       dir          = explicit_dir ? cfg_.tokenizer_dir : probe.root;
            if (!explicit_dir) {  // FITQ: probe.root is the .fitq file; tokenizer files live in its directory
                Qwen4FitqPaths fp;
                if (resolve_qwen4_fitq_paths(probe.root, &fp).ok()) dir = fp.dir;
            }
            Status            st           = Qwen4Tokenizer::load(dir, &tokenizer_);
            if (!st.ok()) {
                tokenizer_.reset();
                if (explicit_dir) return st;
            }
        }

        // ---- speculation plan ----
        const SpecMode mode = cfg_.spec.mode;
        if (mode == SpecMode::DSpark) {
            return unsupported("spec mode 'dspark' is an inkling2 drafter; use off|suffix|mtp|cascade|dflash");
        }
        if (mode == SpecMode::DFlash2Tree) {
            return unsupported("spec mode 'dflash2_tree' (tree verification) is not implemented for qwen4; use --spec dflash (chain)");
        }
        bool       want_mtp    = mode == SpecMode::Mtp || mode == SpecMode::Cascade;
        const bool want_dflash = mode == SpecMode::DFlash2;
        if (const char* sg = std::getenv("MAGNETO_Q4_SPEC_GATE"); sg != nullptr && sg[0] == '0' && sg[1] == '\0') {
            spec_gate_enabled_ = false;
        }
        if (const char* hs = std::getenv("MAGNETO_Q4_HYBRID_SUFFIX"); hs != nullptr && hs[0] == '0' && hs[1] == '\0') {
            hybrid_suffix_enabled_ = false;
        }

        // DFlash2: the drafter `.fitq` header is parsed BEFORE the graph exists (tap layers / count). Works for FITQ
        // targets (no MTP head) and BF16 / FP8 targets alike.
        Qwen4DFlashConfig df_cfg{};
        std::string       df_path;
        if (want_dflash) {
            df_path = cfg_.dflash_model_dir;
            if (df_path.empty()) {
                if (const char* env = std::getenv("MAGNETO_DFLASH_DIR"); env != nullptr && env[0] != '\0') df_path = env;
            }
            if (df_path.empty()) {
                return bad("spec mode 'dflash' needs --dflash-model <file.fitq | dir with one *.fitq> (or MAGNETO_DFLASH_DIR)");
            }
            Q4E_TRY(parse_fitq_dflash_config(df_path, &df_cfg));
            if (df_cfg.num_taps == 0u || df_cfg.block_size < 2u) return bad("dflash drafter has no taps / block_size < 2");
        }
        const bool want_suffix = mode == SpecMode::SuffixOnly || mode == SpecMode::Cascade ||
                                 (hybrid_suffix_enabled_ && (want_mtp || want_dflash));
        if (mode == SpecMode::Off) {
            spec_k_ = 0u;
        } else if (want_dflash) {
            const uint32_t cap = std::min<uint32_t>(kQ4MaxSpecRows, df_cfg.block_size - 1u);
            const uint32_t req = cfg_.spec.max_draft_k == 0u ? 7u : cfg_.spec.max_draft_k;
            spec_k_            = std::clamp<uint32_t>(std::min(req, cap), 1u, cap);
        } else if (want_mtp) {
            spec_k_ = std::clamp<uint32_t>(cfg_.spec.max_draft_k, 1u, kQ4MtpMaxK);  // mtp / cascade: neural window <= 4 rows
        } else {
            spec_k_ = std::clamp<uint32_t>(cfg_.spec.max_draft_k, 1u, kQ4MaxSpecRows);
        }

        // ---- graph options (from_engine only sizes spec rows for Mtp; suffix / cascade / dflash / hybrid need them too) ----
        const bool        use_hybrid = hybrid_suffix_enabled_ && (want_mtp || want_dflash);
        Qwen4GraphOptions qopts      = Qwen4GraphOptions::from_engine(cfg_);
        qopts.model_dir              = probe.root;
        qopts.spec_rows              = use_hybrid ? kQ4MaxSpecRows : spec_k_;
        qopts.logits_rows            = std::max<uint32_t>(64u, std::max<uint32_t>(qopts.max_seqs_per_step, 1u + qopts.spec_rows));
        if (want_mtp) {
            // Single-pass 2048-row MTP ingest allocates ~32 MiB of hbuf/ebuf scratch after graph creation:
            // reserve headroom before KV auto-sizing.
            qopts.vram_reserve_bytes += (64ULL << 20);
        }
        if (want_dflash) {
            qopts.dflash_num_taps   = df_cfg.num_taps;
            qopts.dflash_tap_layers = df_cfg.target_layer_ids;
            // The drafter (weights, codebooks, KV rings, scratch) loads onto rank 0 AFTER the graph sized the KV pool
            // from free VRAM: leave room for it.
            qopts.vram_reserve_bytes += fitq_path_bytes(df_path) + (768ULL << 20);
        }

        // ---- devices (rank 0 = device_id, rank 1 = tp peer); the graph enables P2P itself ----
        const uint32_t tp  = qopts.tp;
        const uint64_t cap = (uint64_t(cfg_.pinned_staging_mb) << 20) / tp;
        std::vector<HipDevice*> dev_ptrs;
        for (uint32_t r = 0; r < tp; ++r) {
            std::unique_ptr<HipDevice> d;
            Q4E_TRY(HipDevice::create(qopts.device_ids[r], cap, &d));
            dev_ptrs.push_back(d.get());
            devices_.push_back(std::move(d));
        }
        Q4E_TRY(Qwen4Graph::create(qopts, std::span<HipDevice* const>(dev_ptrs.data(), dev_ptrs.size()), &graph_));

        // ---- drafters ----
        if (want_mtp) {
            if (!graph_->has_mtp()) {
                if (mode == SpecMode::Mtp) return unsupported("spec mode 'mtp' requested but the checkpoint has no MTP head");
                want_mtp = false;  // cascade degrades to suffix-only
            } else {
                Qwen4MtpOptions mo;
                mo.max_k        = spec_k_;
                mo.scratch_rows = std::min<uint32_t>(2048u, graph_->max_tokens());
                Q4E_TRY(Qwen4MtpDrafter::create(*graph_, mo, &mtp_));
            }
        }
        const uint32_t num_slots = graph_->state_pool().num_slots();
        if (want_mtp) {
            // Single-pass 2048-row MTP ingest allocates ~32 MiB of hbuf/ebuf scratch after graph creation:
            // reserve headroom before KV auto-sizing.
            qopts.vram_reserve_bytes += (64ULL << 20);
        }
        if (want_dflash) {
            Qwen4DFlashOptions dopt;
            dopt.fitq_path = df_path;
            dopt.num_slots = num_slots;
            dopt.max_k     = spec_k_;
            Q4E_TRY(Qwen4DFlashDrafter::create(*graph_, dopt, &dflash_));
            df_path_ = df_path;
        }
        if (want_suffix) {
            const uint32_t suf_k = use_hybrid ? kQ4MaxSpecRows : std::min<uint32_t>(cfg_.spec.suffix_max_k, spec_k_);
            suffix_.resize(num_slots);
            for (auto& s : suffix_) {
                s = create_suffix_automaton_with_stop(cfg_.spec.suffix_min_ngram, cfg_.spec.suffix_confident_match,
                                                      suf_k, cfg_.spec.suffix_cooldown_steps,
                                                      std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()));
            }
        }
        spec_possible_ = (mtp_ != nullptr) || (dflash_ != nullptr) || !suffix_.empty();
        runtime_spec_.store(spec_possible_, std::memory_order_relaxed);

        // Capture the decode / verify HipGraph shapes now (dummy rows, StatePool untouched), so the first served step of
        // every shape is a replay. A failed prewarm is non-fatal unless it poisoned the graph (shapes capture lazily).
        if (cfg_.use_hip_graphs) {
            const Status pw = graph_->prewarm_graphs();
            if (!pw.ok() && graph_->poisoned()) return pw;
            if (mtp_) {  // batched MTP draft-step graphs (dummy rows; after the main graph so warmup order is stable)
                const Status mw = mtp_->prewarm_draft_graphs();
                if (!mw.ok() && graph_->poisoned()) return mw;
            }
        }
        mtp_req_.reserve(num_slots);
        mtp_req_item_.reserve(num_slots);
        mtp_out_.reserve(num_slots);
        ing_items_.reserve(num_slots);
        ing_seq_.reserve(num_slots);
        ing_failed_.reserve(num_slots);

        seqs_.resize(num_slots);
        items_.reserve(num_slots);
        inputs_.reserve(num_slots);
        prefill_cands_.reserve(num_slots);
        prefill_plan_.reserve(num_slots);
        prefill_pos0_.reserve(num_slots);
        prefill_last_.reserve(num_slots);
        prefill_first_.reserve(num_slots);
        rowspec_.reserve(std::max<size_t>(64u, size_t(num_slots) * (1u + spec_k_)));
        sampled_.reserve(rowspec_.capacity());
        slot_view_.resize(num_slots);
        for (uint32_t i = 0; i < num_slots; ++i) slot_view_[i].id = i;

        const Qwen4StateMetrics sm = graph_->state_pool().metrics();
        kv_pages_total_.store(sm.num_pages, std::memory_order_relaxed);
        kv_pages_free_.store(sm.free_pages, std::memory_order_relaxed);

        // ---- server info ----
        const auto& caps = graph_->device(0).caps();
        server_info_.model_id           = cfg_.served_model_name;
        server_info_.model_root         = cfg_.model_path;
        server_info_.git_sha            = "magneto-dev";
        server_info_.system_fingerprint = "magneto-dev-qwen4-" + graph_->config().model_type + "-tp" + std::to_string(tp);
        server_info_.device_name        = caps.name;
        server_info_.gcn_arch           = caps.gcn_arch_name;
        server_info_.weight_tier        = graph_->config().is_fitq ? "fitq" : (graph_->config().fp8_block != 0u ? "fp8" : "bf16");
        server_info_.draft_tier         = mtp_ ? "bf16" : (dflash_ ? "fitq" : "");
        server_info_.dflash_model       = df_path_;
        server_info_.kv_dtype           = "bf16";
        server_info_.spec_mode          = spec_mode_str(mode);
        server_info_.max_model_len      = cfg_.max_model_len;
        server_info_.max_num_seqs       = cfg_.max_num_seqs;
        server_info_.prefill_chunk      = prefill_chunk();
        server_info_.busy_chunk         = cfg_.busy_chunk;
        server_info_.spec_max_k         = spec_k_;
        server_info_.device_id          = cfg_.device_id;
        server_info_.hip_graphs_enabled = cfg_.use_hip_graphs;
        server_info_.ssd_cache_on       = false;
        server_info_.model_arch         = "qwen4";
        server_info_.model_type         = graph_->config().model_type.empty() ? probe.model_type : graph_->config().model_type;
        server_info_.ep_size            = 1u;
        server_info_.dp_size            = 1u;
        server_info_.tp_size            = tp;

        // ---- hybrid recurrent-state prefix cache (L1 RAM + optional L2 O_DIRECT SSD) ----
        if (cfg_.enable_prefix_cache && cfg_.enable_ring_snapshots &&
            (cfg_.ram_cache_max_bytes > 0u || !cfg_.ssd_cache_dir.empty())) {
            cache::Blake3Hasher bh;
            static constexpr char kSalt[] = "Q4PC_V2";
            bh.update(kSalt, sizeof(kSalt) - 1u);
            bh.update(probe.root.data(), probe.root.size());
            bh.update(server_info_.weight_tier.data(), server_info_.weight_tier.size());
            bh.update_u32(tp);
            bh.update_u32(graph_->config().num_hidden_layers);
            bh.update_u32(graph_->state_pool().config().num_kv_layers());
            bh.update_u32(graph_->state_pool().config().qsa_enabled ? 1u : 0u);
            bh.update_u32(graph_->state_pool().config().page_tokens);
            bh.update_u32(mtp_ != nullptr ? 1u : 0u);
            bh.update_u32(dflash_ != nullptr ? 1u : 0u);
            bh.update(df_path_.data(), df_path_.size());
            bh.update_u32(static_cast<uint32_t>(graph_->config().ple_eos()));

            Q4PrefixCacheConfig pcfg;
            pcfg.ram_max_bytes    = std::min<uint64_t>(8ULL << 30, cfg_.ram_cache_max_bytes);
            pcfg.ssd_dir          = cfg_.ssd_cache_dir;
            pcfg.ssd_max_bytes    = cfg_.ssd_cache_max_bytes;
            pcfg.stage_bytes      = 8ULL << 20;
            pcfg.build_fp         = bh.finalize();
            pcfg.tp               = tp;
            std::vector<HipDevice*> pdevs;
            pdevs.reserve(tp);
            for (uint32_t r = 0; r < tp; ++r) pdevs.push_back(devices_[r].get());
            Q4E_TRY(Qwen4PrefixCache::create(pcfg, std::span<HipDevice* const>(pdevs.data(), pdevs.size()),
                                             &prefix_cache_));
            server_info_.ssd_cache_on = prefix_cache_->ssd_enabled();
        }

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
        worker_ = std::thread(&Qwen4Engine::worker_loop, this);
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

        // The worker exited: cancel everything still in flight (no engine lock held while callbacks run).
        std::deque<PendingRequest>        queued;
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
                if (s.active) finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "");
            }
            publish_slots();
        }
        for (PendingRequest& p : queued) fire_terminal(p.cb, FinishReason::Cancelled, p.req, "engine stopped");
        for (auto& j : jobs) j->done.set_value(Status::Err(ErrorCode::Cancelled, "Engine stopped"));
    }

    bool is_ready() const noexcept override { return ready_.load(std::memory_order_acquire); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        if (!ready_.load(std::memory_order_acquire)) return Status::Err(ErrorCode::Busy, "Engine not ready");
        if (req.prompt_tokens.empty()) return bad("submit: prompt_tokens cannot be empty");
        if (req.prompt_tokens.size() > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "qwen4_engine: prompt exceeds max_model_len");
        }
        const uint32_t vocab = graph_->config().vocab_size;
        for (int32_t t : req.prompt_tokens) {
            if (t < 0 || uint32_t(t) >= vocab) return bad("submit: prompt token id out of range");
        }
        if (!req.json_schema.empty()) return unsupported("json_schema constrained decoding is not implemented for qwen4");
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
        if (out == nullptr || prompt_tokens.empty()) return bad("eval_prompt_logprobs: invalid args");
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

    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override {
        graph_->set_head_screen_enabled(head_screen_enabled);
        const bool want_spec = spec_enabled && spec_possible_;
        const bool prev_spec = runtime_spec_.exchange(want_spec, std::memory_order_relaxed);
        if (want_spec != prev_spec) {
            gate_reset_pending_.store(true, std::memory_order_release);
        }
        cut_override_.store(cut_override, std::memory_order_relaxed);
        return Status::Ok();
    }

    PrometheusSnapshot metrics_snapshot() const override {
        PrometheusSnapshot s;
        s.requests_running        = active_.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.requests_waiting = queue_.size();
        }
        s.prompt_tokens_total     = prompt_tokens_total_.load(std::memory_order_relaxed);
        s.generation_tokens_total = generation_tokens_total_.load(std::memory_order_relaxed);
        s.spec_enabled            = runtime_spec_.load(std::memory_order_relaxed);
        s.spec_draft_tokens_total = spec_proposed_total_.load(std::memory_order_relaxed);
        s.spec_accepted_total     = spec_accepted_total_.load(std::memory_order_relaxed);
        s.spec_drafts_total       = spec_steps_total_.load(std::memory_order_relaxed);
        s.suffix_draft_tokens_tot = suffix_proposed_total_.load(std::memory_order_relaxed);
        s.suffix_accepted_tot     = suffix_accepted_total_.load(std::memory_order_relaxed);
        const uint64_t total      = kv_pages_total_.load(std::memory_order_relaxed);
        const uint64_t freep      = kv_pages_free_.load(std::memory_order_relaxed);
        s.kv_pages_total          = total;
        s.kv_pages_used           = total >= freep ? total - freep : 0u;
        s.hip_graph_hits_total    = graph_hits_.load(std::memory_order_relaxed);
        s.hip_graph_misses_total  = graph_misses_.load(std::memory_order_relaxed);
        s.gpu_step_seconds_sum    = double(gpu_step_ns_.load(std::memory_order_relaxed)) * 1e-9;
        s.gpu_step_count          = gpu_steps_.load(std::memory_order_relaxed);
        s.prefix_cache_hits_total = prefix_cache_hits_total_.load(std::memory_order_relaxed);
        s.prefix_cache_queries_tot = prefix_cache_queries_tot_.load(std::memory_order_relaxed);
        s.ssd_cache_hits_total    = ssd_cache_hits_total_.load(std::memory_order_relaxed);
        s.ssd_cache_read_bytes_tot = ssd_cache_read_bytes_tot_.load(std::memory_order_relaxed);
        s.ssd_cache_read_secs_tot = double(ssd_cache_read_us_tot_.load(std::memory_order_relaxed)) * 1e-6;
        s.model_arch              = "qwen4";
        s.ep_size                 = 1u;
        s.dp_size                 = 1u;
        s.tp_size                 = graph_ ? graph_->tp() : 1u;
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
    struct Item {
        Seq*                                       s = nullptr;
        std::array<int32_t, kQ4MaxVerifyRows>      tok{};   // [anchor, d_0 .. d_{m-1}]
        uint32_t                                   m = 0;   // drafts
        uint32_t                                   hybrid_cap = 0;
        bool                                       from_suffix = false;
        uint32_t                                   dflash_m = 0;   // drafts DFlash2 itself proposed (<= m)
        uint32_t                                   dflash_ok = 0;  // leading drafts identical to DFlash2's own draft
        uint32_t                                   L = 0;  // anchor position (== seq_len before the step)
        uint32_t                                   tok_off = 0;  // first token row inside the forward
        uint32_t                                   row0 = std::numeric_limits<uint32_t>::max();
        std::optional<SamplingParams>              eff;     // min_tokens stop-token mask
    };
    struct RowSpec {
        const SamplingParams* p;
        uint64_t*             rng;
    };

    uint32_t prefill_chunk() const noexcept {
        if (cfg_.prefill_chunk == 2048u) return std::max<uint32_t>(1u, graph_->max_tokens());
        return std::max<uint32_t>(1u, std::min<uint32_t>(cfg_.prefill_chunk, graph_->max_tokens()));
    }

    static bool is_eos(int32_t t) noexcept { return t == kTokImEnd || t == kTokEndOfText; }

    // ---------------------------------------------------------------- callbacks / finishing
    static void fire_terminal(const TokenCallback& cb, FinishReason r, const GenerationRequest& req,
                              const std::string& err) {
        if (!cb) return;
        TokenStreamEvent ev;
        ev.finish_reason            = r;
        ev.error_message            = err;
        ev.metrics.prompt_tokens    = uint32_t(req.prompt_tokens.size());
        cb(ev);
    }

        uint32_t spec_max_batch() const noexcept {
            return (dflash_ != nullptr && mtp_ == nullptr) ? kDFlashMaxBatch : kMtpMaxBatch;
        }

        bool low_load_for_capture() const noexcept {
            if (active_.load(std::memory_order_relaxed) > 2u) return false;
            std::lock_guard<std::mutex> lk(mu_);
            return queue_.empty();
        }

        // Releases the slot and delivers the terminal event (optionally carrying the last tokens).
    void finish_seq(Seq& s, FinishReason r, const int32_t* toks, uint32_t n, const std::string& err) {
        TokenStreamEvent ev;
        if (toks != nullptr) ev.token_ids.assign(toks, toks + n);
        ev.finish_reason = r;
        ev.error_message = err;
        s.m.completion_tokens = s.completion;
        if (s.first_done) {
            s.m.decode_ms = ms_since(s.t_first);
        } else {
            s.m.prompt_ms = ms_since(s.t_admit);
        }
        ev.metrics = s.m;
        const uint32_t slot     = s.slot;
        TokenCallback  cb       = std::move(s.cb);
        const bool     want_cap = prefix_cache_ && (r == FinishReason::Stop || r == FinishReason::Length) &&
                                  s.completion >= 16u && low_load_for_capture();
        const bool     cap_mtp  = s.use_mtp;
        const bool     cap_df   = s.use_dflash;
        std::vector<int32_t> full;
        if (want_cap) {
            full.reserve(s.req.prompt_tokens.size() + s.gen_tokens.size());
            full.insert(full.end(), s.req.prompt_tokens.begin(), s.req.prompt_tokens.end());
            full.insert(full.end(), s.gen_tokens.begin(), s.gen_tokens.end());
        }
        s = Seq{};
        active_.fetch_sub(1u, std::memory_order_relaxed);
        // Deliver terminal SSE / [DONE] BEFORE prefix capture so client sees 0.0 ms capture tail latency;
        // worker still holds gpu_mu_, so any immediate Turn-2 request will see the captured prefix on admit().
        if (cb) {
            cb(ev);
            cb = nullptr;
        }
        if (want_cap) {
            auto&          pool   = graph_->state_pool();
            const uint32_t slen   = pool.seq_len(slot);
            const size_t   cap_len = std::min<size_t>(full.size(), slen);
            if (cap_len >= kMinPrefixCaptureTokens) {
                const std::span<const int32_t> sp(full.data(), cap_len);
                if (!prefix_cache_->contains(sp)) {
                    const Status cst = prefix_cache_->capture(slot, sp, pool, cap_mtp ? mtp_.get() : nullptr,
                                                              cap_df ? dflash_.get() : nullptr);
                    if (!cst.ok()) {
                        std::fprintf(stderr, "[qwen4_prefix_cache] finish capture failed: %s\n", cst.message.c_str());
                    }
                }
            }
        }
        graph_->state_pool().free_slot(slot);
        if (mtp_) mtp_->rollback_slot(slot, 0u);
        if (dflash_) dflash_->reset_slot_index(slot);
    }

    void fail_seq(Seq& s, const Status& st) { finish_seq(s, FinishReason::Error, nullptr, 0u, st.message); }

    // Applies stop / length rules to freshly sampled tokens, streams them, and ingests them into the suffix
    // automaton. Returns true when the request finished (slot released, terminal event delivered).
    bool deliver(Seq& s, const int32_t* toks, uint32_t n) {
        const SamplingParams& sp = s.req.sampling;
        std::vector<int32_t>  used;
        used.reserve(n);
        FinishReason fin = FinishReason::None;
        for (uint32_t i = 0; i < n && fin == FinishReason::None; ++i) {
            const int32_t  t   = toks[i];
            const uint32_t gen = ++s.completion;
            used.push_back(t);
            s.gen_tokens.push_back(t);
            s.anchor = t;
            bool stop = false;
            if (!sp.ignore_eos && gen >= sp.min_tokens) {
                stop = is_eos(t) || std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end();
            }
            if (stop) {
                fin = FinishReason::Stop;
            } else if (gen >= sp.max_tokens || s.m.prompt_tokens + gen >= cfg_.max_model_len) {
                fin = FinishReason::Length;
            }
        }
        generation_tokens_total_.fetch_add(used.size(), std::memory_order_relaxed);
        if (!s.first_done) {
            s.first_done   = true;
            s.t_first      = Clock::now();
            s.m.prompt_ms  = ms_since(s.t_admit);
        }
        if (s.use_suffix && fin == FinishReason::None) suffix_[s.slot]->ingest(used.data(), used.size());
        if (fin != FinishReason::None) {
            finish_seq(s, fin, used.data(), uint32_t(used.size()), "");
            return true;
        }
        if (s.cb) {
            TokenStreamEvent ev;
            ev.token_ids = std::move(used);
            s.cb(ev);
        }
        return false;
    }

    // ---------------------------------------------------------------- worker
    void worker_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (!stop_req_ && queue_.empty() && plp_.empty() && active_.load(std::memory_order_relaxed) == 0u) {
                    cv_.wait(lk, [&] { return stop_req_ || !queue_.empty() || !plp_.empty(); });
                }
                if (stop_req_) break;
            }
            // Zero-solo-penalty burst drain before admitting / stepping: when a sibling thread is mid-burst-submit
            // (`global_inflight_burst_submits > 0`) or (while idle) tokenizing a concurrent HTTP request
            // (`global_inflight_tokenizing > 0`), wait <= 2.5 ms so all B requests enter admission together.
            {
                uint32_t in_sub = cache::global_inflight_burst_submits().load(std::memory_order_acquire);
                uint32_t in_tok = (active_.load(std::memory_order_relaxed) == 0u)
                                      ? cache::global_inflight_tokenizing().load(std::memory_order_acquire)
                                      : 0u;
                if (in_sub > 0u || in_tok > 0u) {
                    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(2500);
                    uint32_t spins = 0u;
                    while (!stop_req_ && std::chrono::steady_clock::now() < wait_deadline) {
                        in_sub = cache::global_inflight_burst_submits().load(std::memory_order_acquire);
                        in_tok = (active_.load(std::memory_order_relaxed) == 0u)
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
            std::lock_guard<std::mutex> g(gpu_mu_);
            iteration();
        }
    }

    void iteration() {
        if (graph_->poisoned()) {
            fail_everything("qwen4 graph poisoned (a TP step failed); engine must be recreated");
            return;
        }
        run_plp_jobs();
        admit();
        check_cancel();
        run_prefill_chunk();
        run_decode_step();
        refresh_gauges();
        publish_slots();
    }

    void fail_everything(const std::string& why) {
        ready_.store(false, std::memory_order_release);
        for (Seq& s : seqs_) {
            if (s.active) finish_seq(s, FinishReason::Error, nullptr, 0u, why);
        }
        std::deque<PendingRequest>          queued;
        std::deque<std::shared_ptr<PlpJob>> jobs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queued.swap(queue_);
            jobs.swap(plp_);
        }
        for (PendingRequest& p : queued) fire_terminal(p.cb, FinishReason::Error, p.req, why);
        for (auto& j : jobs) j->done.set_value(Status::Err(ErrorCode::HipError, why));
        publish_slots();
    }

    void refresh_gauges() {
        const Qwen4GraphMetrics gm = graph_->metrics();
        graph_hits_.store(gm.steps_graph, std::memory_order_relaxed);
        graph_misses_.store(gm.steps_eager, std::memory_order_relaxed);
        kv_pages_free_.store(gm.state.free_pages, std::memory_order_relaxed);
        kv_pages_total_.store(gm.state.num_pages, std::memory_order_relaxed);
    }

    void publish_slots() {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0; i < seqs_.size(); ++i) {
            const Seq&  s  = seqs_[i];
            SlotStatus& v  = slot_view_[i];
            v.id           = i;
            v.is_processing = s.active;
            v.n_ctx        = cfg_.max_model_len;
            v.prompt_tokens = s.active ? s.m.prompt_tokens : 0u;
            v.cached_tokens = s.active ? s.m.cached_tokens : 0u;
            v.decoded_tokens = s.active ? s.completion : 0u;
        }
    }

    void record_step(Clock::time_point t0) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
        gpu_step_ns_.fetch_add(uint64_t(ns), std::memory_order_relaxed);
        gpu_steps_.fetch_add(1u, std::memory_order_relaxed);
    }

    // ---------------------------------------------------------------- admission
    void admit() {
        auto& pool = graph_->state_pool();
        uint64_t reserved_unalloc = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            admit_demand_ = active_.load(std::memory_order_relaxed) + uint32_t(queue_.size());  // load seen by this round
            // Sum unallocated prompt pages already committed to active prefill sequences (begin_request allocates 0 pages).
            for (const Seq& s : seqs_) {
                if (!s.active || s.phase != Seq::Phase::Prefill) continue;
                const uint64_t need_s = (s.req.prompt_tokens.size() + 1u + cfg_.kv_page_tokens - 1u) /
                                        cfg_.kv_page_tokens;
                const uint64_t have_s = (s.prefill_pos + cfg_.kv_page_tokens - 1u) / cfg_.kv_page_tokens;
                if (need_s > have_s) reserved_unalloc += (need_s - have_s);
            }
        }
        for (;;) {
            if (active_.load(std::memory_order_relaxed) >= seqs_.size()) break;
            PendingRequest p;
            uint64_t       need = 0u;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (queue_.empty()) break;
                need = (queue_.front().req.prompt_tokens.size() + 1u + cfg_.kv_page_tokens - 1u) /
                       cfg_.kv_page_tokens;
                if (active_.load(std::memory_order_relaxed) > 0u) {
                    if (need + reserved_unalloc > pool.free_pages()) break;  // wait for running requests to release KV pages
                }
                p = std::move(queue_.front());
                queue_.pop_front();
                reserved_unalloc += need;
            }
            begin_request(std::move(p));
        }
    }

    void begin_request(PendingRequest p) {
        auto&          pool = graph_->state_pool();
        const uint32_t P    = uint32_t(p.req.prompt_tokens.size());
        if (p.req.cancel_flag && p.req.cancel_flag->load(std::memory_order_acquire)) {
            fire_terminal(p.cb, FinishReason::Cancelled, p.req, "");
            return;
        }
        if (p.req.sampling.max_tokens == 0u) {
            fire_terminal(p.cb, FinishReason::Length, p.req, "");
            return;
        }
        uint32_t slot = 0;
        if (Status st = pool.acquire_any_slot(&slot); !st.ok()) {
            fire_terminal(p.cb, FinishReason::Error, p.req, st.message);
            return;
        }
        Seq& s = seqs_[slot];
        s      = Seq{};
        s.active          = true;
        s.slot            = slot;
        s.order           = next_order_++;
        s.req             = std::move(p.req);
        s.cb              = std::move(p.cb);
        s.phase           = Seq::Phase::Prefill;
        s.m.prompt_tokens = P;
        s.t_admit         = Clock::now();
        s.rng             = s.req.sampling.has_seed ? s.req.sampling.seed ^ 0x9E3779B97F4A7C15ULL
                                                    : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
        const bool     spec   = runtime_spec_.load(std::memory_order_relaxed);
        const bool     greedy = !(s.req.sampling.temperature > 0.0f);
        const uint32_t smax   = spec_max_batch();
        s.use_mtp             = qwen4_request_spec_allowed(spec, mtp_ != nullptr, greedy, admit_demand_, smax);
        s.use_suffix          = qwen4_request_spec_allowed(spec, !suffix_.empty(), greedy, admit_demand_, smax);
        // DFlash2 only drafts for greedy requests at low load (spec batches are <= spec_max_batch() sequences): above
        // that the draft KV would have to be ingested for nothing, and a missed ingest cannot be recovered.
        s.use_dflash          = qwen4_request_spec_allowed(spec, dflash_ != nullptr, greedy, admit_demand_, smax);
        if (mtp_) mtp_->rollback_slot(slot, 0u);
        if (dflash_) dflash_->reset_slot_index(slot);
        if (prefix_cache_ && P >= 64u) {
            prefix_cache_queries_tot_.fetch_add(1u, std::memory_order_relaxed);
            Q4PrefixMatch match{};
            const Status  rst = prefix_cache_->lookup_and_restore(
                slot, s.req.prompt_tokens, pool, s.use_mtp ? mtp_.get() : nullptr,
                s.use_dflash ? dflash_.get() : nullptr, &match);
            if (rst.ok() && match.matched_tokens > 0u && match.matched_tokens < P) {
                s.prefill_pos     = match.matched_tokens;
                s.m.cached_tokens = match.matched_tokens;
                prefix_cache_hits_total_.fetch_add(1u, std::memory_order_relaxed);
                if (match.from_ssd) {
                    ssd_cache_hits_total_.fetch_add(1u, std::memory_order_relaxed);
                    ssd_cache_read_bytes_tot_.fetch_add(match.ssd_bytes, std::memory_order_relaxed);
                    const uint64_t us = static_cast<uint64_t>(std::max(0.0, match.ssd_secs) * 1e6);
                    ssd_cache_read_us_tot_.fetch_add(us, std::memory_order_relaxed);
                }
                if (s.use_mtp && !match.has_mtp_state) mtp_failed(s);
                if (s.use_dflash && !match.has_dflash_state) dflash_failed(s);
            }
        }
        if (s.use_suffix) {
            suffix_[slot]->reset();
            suffix_[slot]->ingest(s.req.prompt_tokens.data(), s.req.prompt_tokens.size());
        }
        active_.fetch_add(1u, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(P, std::memory_order_relaxed);
    }

    void check_cancel() {
        for (Seq& s : seqs_) {
            if (s.active && s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_acquire)) {
                finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "");
            }
        }
    }

    // ---------------------------------------------------------------- sampling
    // Builds the effective sampling params of the NEXT token (min_tokens masks stop tokens).
    static void effective_params(const Seq& s, std::optional<SamplingParams>* eff) {
        const SamplingParams& sp = s.req.sampling;
        eff->reset();
        if (sp.ignore_eos || s.completion + 1u >= sp.min_tokens) return;
        SamplingParams e = sp;
        e.logit_bias.push_back({kTokImEnd, kMaskBias});
        e.logit_bias.push_back({kTokEndOfText, kMaskBias});
        for (int32_t id : sp.stop_token_ids) e.logit_bias.push_back({id, kMaskBias});
        *eff = std::move(e);
    }

    // Samples every row of the last forward (`rowspec_[r]` describes row r) into `sampled_`.
    Status sample_all() {
        const size_t n = rowspec_.size();
        sampled_.assign(n, 0);
        bool any_plain = false;
        for (const RowSpec& r : rowspec_) any_plain = any_plain || is_plain_greedy(*r.p);
        if (any_plain) Q4E_TRY(graph_->greedy(std::span<int32_t>(sampled_.data(), n)));
        for (size_t r = 0; r < n; ++r) {
            if (is_plain_greedy(*rowspec_[r].p)) continue;
            Q4E_TRY(graph_->sample_row(uint32_t(r), *rowspec_[r].p, rowspec_[r].rng, &sampled_[r]));
        }
        return Status::Ok();
    }

    std::array<DeviceView, kQ4MaxTpRanks> hc_taps() const {
        std::array<DeviceView, kQ4MaxTpRanks> t{};
        for (uint32_t r = 0; r < graph_->tp(); ++r) t[r] = graph_->hc_states(r);
        return t;
    }

    // Non-fatal MTP failure: stop using MTP for this request (a poisoned graph is handled at the next iteration).
    void mtp_failed(Seq& s) {
        s.use_mtp = false;
        if (mtp_) mtp_->rollback_slot(s.slot, 0u);
    }

    // Non-fatal DFlash2 failure (or a missed ingest = hole in the draft KV): stop drafting for this request.
    void dflash_failed(Seq& s) {
        s.use_dflash = false;
        if (dflash_) dflash_->reset_slot_index(s.slot);
    }

    // ---------------------------------------------------------------- prefill
    void run_prefill_chunk() {
        prefill_cands_.clear();
        for (uint32_t i = 0; i < uint32_t(seqs_.size()); ++i) {
            const Seq& c = seqs_[i];
            if (!c.active || c.phase != Seq::Phase::Prefill) continue;
            const uint32_t P = uint32_t(c.req.prompt_tokens.size());
            if (c.prefill_pos < P) {
                prefill_cands_.push_back(Qwen4PackedPrefillCand{i, c.order, P - c.prefill_pos});
            }
        }
        qwen4_plan_packed_prefill(prefill_cands_, prefill_chunk(), graph_->options().max_seqs_per_step, &prefill_plan_);
        if (prefill_plan_.empty()) return;

        inputs_.clear();
        prefill_pos0_.clear();
        prefill_last_.clear();
        bool any_mtp         = false;
        bool any_last        = false;
        bool all_last_greedy = true;
        for (const Qwen4PackedPrefillItem& pi : prefill_plan_) {
            const Seq&     s    = seqs_[pi.seq_idx];
            const uint32_t P    = uint32_t(s.req.prompt_tokens.size());
            const uint32_t pos  = s.prefill_pos;
            const bool     last = (pos + pi.count == P);
            Qwen4SeqInput  si;
            si.slot        = s.slot;
            si.tokens      = std::span<const int32_t>(s.req.prompt_tokens.data() + pos, pi.count);
            si.pos0        = pos;
            si.want_logits = last;
            inputs_.push_back(si);
            prefill_pos0_.push_back(pos);
            prefill_last_.push_back(last ? 1u : 0u);
            any_mtp = any_mtp || s.use_mtp;
            if (last) {
                any_last = true;
                std::optional<SamplingParams> eff_pre;
                effective_params(s, &eff_pre);
                all_last_greedy = all_last_greedy && is_plain_greedy(eff_pre ? *eff_pre : s.req.sampling);
            }
        }

        Qwen4ForwardRequest fr;
        fr.seqs           = std::span<const Qwen4SeqInput>(inputs_.data(), inputs_.size());
        fr.want_hc_states = any_mtp;
        fr.greedy_only    = any_last && all_last_greedy;
        Qwen4ForwardResult res;
        const auto         t0 = Clock::now();
        Status             st = graph_->forward_tokens(fr, &res);
        record_step(t0);
        if (!st.ok()) {
            for (const Qwen4PackedPrefillItem& pi : prefill_plan_) {
                Seq& s = seqs_[pi.seq_idx];
                if (s.active) fail_seq(s, st);
            }
            return;
        }
        for (size_t i = 0; i < prefill_plan_.size(); ++i) {
            const Qwen4PackedPrefillItem& pi  = prefill_plan_[i];
            Seq&                          s   = seqs_[pi.seq_idx];
            const uint32_t                pos = prefill_pos0_[i];
            s.prefill_pos = pos + pi.count;
            // DFlash2: the rank-0 tap buffer holds this forward's rows (packed <= max_tokens == 1 sub-batch);
            // ingest each segment from its tap offset before any other forward overwrites it.
            if (s.use_dflash) {
                if (res.sub_batches != 1u || !dflash_->ingest_rows(s.slot, pos, pi.count, pi.tok_off).ok()) {
                    dflash_failed(s);
                }
            }
        }

        prefill_first_.assign(prefill_plan_.size(), 0);
        if (res.num_logit_rows > 0u) {
            items_.resize(prefill_plan_.size());
            rowspec_.clear();
            for (uint32_t r = 0; r < res.num_logit_rows; ++r) {
                const uint32_t pi = res.rows[r].seq;
                Seq&           s  = seqs_[prefill_plan_[pi].seq_idx];
                effective_params(s, &items_[pi].eff);
                rowspec_.push_back(RowSpec{items_[pi].eff ? &*items_[pi].eff : &s.req.sampling, &s.rng});
            }
            st = sample_all();
            if (!st.ok()) {
                for (const Qwen4PackedPrefillItem& pi : prefill_plan_) {
                    Seq& s = seqs_[pi.seq_idx];
                    if (s.active) fail_seq(s, st);
                }
                return;
            }
            for (uint32_t r = 0; r < res.num_logit_rows; ++r) {
                prefill_first_[res.rows[r].seq] = sampled_[r];
            }
        }

        const auto taps = hc_taps();
        for (size_t i = 0; i < prefill_plan_.size(); ++i) {
            const Qwen4PackedPrefillItem& pi   = prefill_plan_[i];
            Seq&                          s    = seqs_[pi.seq_idx];
            const uint32_t                pos  = prefill_pos0_[i];
            const std::span<const int32_t> toks(s.req.prompt_tokens.data() + pos, pi.count);
            if (s.use_mtp) {
                if (res.sub_batches != 1u || !mtp_->ingest_rows(s.slot, toks, pos, pi.count, taps, pi.tok_off).ok()) {
                    mtp_failed(s);
                }
            }
            if (!prefill_last_[i]) continue;
            const uint32_t P        = uint32_t(s.req.prompt_tokens.size());
            s.phase                 = Seq::Phase::Decode;
            const bool     finished = deliver(s, &prefill_first_[i], 1u);
            if (!finished && prefix_cache_ && P >= kMinPrefixCaptureTokens && low_load_for_capture()) {
                const auto& pool = graph_->state_pool();
                if (pool.seq_len(s.slot) == P && !prefix_cache_->contains(s.req.prompt_tokens)) {
                    const Status cst = prefix_cache_->capture(s.slot, s.req.prompt_tokens, pool,
                                                              s.use_mtp ? mtp_.get() : nullptr,
                                                              s.use_dflash ? dflash_.get() : nullptr);
                    if (!cst.ok()) {
                        std::fprintf(stderr, "[qwen4_prefix_cache] prefill capture failed: %s\n", cst.message.c_str());
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- decode
    void draft(Item& it) {
        Seq&                  s  = *it.s;
        const SamplingParams& sp = s.req.sampling;
        if (!(s.use_mtp || s.use_suffix || s.use_dflash)) return;
        if (sp.temperature > 0.0f) return;                  // greedy only (exact T=0 parity)
        if (!sp.ignore_eos && s.completion + 1u < sp.min_tokens) return;  // stop-token masking active
        const uint32_t remaining = sp.max_tokens > s.completion ? sp.max_tokens - s.completion : 0u;
        const uint32_t room      = cfg_.max_model_len > it.L + 1u ? cfg_.max_model_len - it.L - 1u : 0u;
        const uint32_t max_rem   = std::min<uint32_t>(remaining > 0u ? remaining - 1u : 0u, room);
        const uint32_t m_cap     = std::min(spec_k_, max_rem);
        const uint32_t h_cap     = std::min<uint32_t>(hybrid_suffix_enabled_ ? kQ4MaxSpecRows : spec_k_, max_rem);
        if (h_cap == 0u) return;
        it.hybrid_cap = h_cap;

        std::array<int32_t, kMaxDraftTokens> buf{};
        std::array<int32_t, kMaxDraftTokens> sbuf{};
        uint32_t                             n = 0;
        bool                                 suffix = false;
        if (s.use_dflash) {
            // Synchronous per-slot block proposal (greedy; requests with T > 0 never get use_dflash). Needs every
            // position < L ingested (no hole), which dflash_failed() guarantees by dropping the request otherwise.
            const uint32_t k = std::min(m_cap, mtp_m_sel_);
            if (dflash_->kv_len(s.slot) < it.L) {
                dflash_failed(s);
                return;
            }
            if (k > 0u) {
                float cut = cfg_.spec.fixed_cut;
                if (cfg_.spec.adaptive_cut) {
                    // 0.05-step rounding keeps the DFlash2 full-proposal graph keys bounded ({0.00, 0.25, 0.50}).
                    cut = qwen4_dflash_adaptive_cut(k, dflash_acc_ema_);
                    cut = float(std::lround(std::clamp(cut, 0.0f, 1.0f) * 20.0f)) * 0.05f;
                }
                if (const float o = cut_override_.load(std::memory_order_relaxed); o >= 0.0f) cut = o;
                Qwen4DFlashDraft d;
                uint64_t         rng = s.rng;  // unused at T == 0; a copy so the request's sampling stream is never touched
                if (Status ps = dflash_->propose_tokens(s.slot, s.anchor, it.L, k, 0.0f, &rng, cut, &d, sp.ignore_eos);
                    !ps.ok()) {
                    dflash_failed(s);
                    return;
                }
                n = std::min<uint32_t>(d.num_draft, k);
                for (uint32_t i = 0; i < n; ++i) buf[i] = d.ids[i];
            }
            if (hybrid_suffix_enabled_ && s.use_suffix) {
                const uint32_t ns = suffix_[s.slot]->propose(sbuf.data(), h_cap);
                const auto     mr = qwen4_hybrid_merge_drafts(buf.data(), n, sbuf.data(), ns, h_cap);
                set_draft(it, mr.ids.data(), mr.count, h_cap, mr.from_suffix);
            } else if (k > 0u) {
                set_draft(it, buf.data(), n, k, false);
            }
            // Attribute the verify outcome to DFlash2 exactly even when a hybrid suffix draft replaced / extended it:
            // `dflash_m` = tokens DFlash2 proposed (kept in the item), `dflash_ok` = length of the prefix of the final
            // draft that equals DFlash2's own draft (the suffix may diverge from it after token 0).
            it.dflash_m  = std::min<uint32_t>(n, it.m);
            it.dflash_ok = 0u;
            while (it.dflash_ok < it.dflash_m && buf[it.dflash_ok] == it.tok[1u + it.dflash_ok]) ++it.dflash_ok;
            return;
        }
        if (s.use_mtp && it.L >= 1u && mtp_m_sel_ > 0u && mtp_->has_pending(s.slot)) {
            if (!hybrid_suffix_enabled_ && s.use_suffix) {
                // Legacy Cascade priority: suffix first, MTP only on suffix miss.
                n      = suffix_[s.slot]->propose(buf.data(), m_cap);
                suffix = n > 0u;
                if (suffix) {
                    set_draft(it, buf.data(), n, m_cap, true);
                    return;
                }
            }
            if (m_cap > 0u) {
                // Greedy MTP proposal: deferred so every slot of the group drafts in lockstep (finish_mtp_drafts).
                float cut = cfg_.spec.adaptive_cut ? 0.0f : cfg_.spec.fixed_cut;
                if (const float o = cut_override_.load(std::memory_order_relaxed); o >= 0.0f) cut = o;
                Qwen4MtpBatchItem bi;
                bi.slot           = s.slot;
                bi.anchor         = s.anchor;
                bi.anchor_pos     = it.L;
                bi.k              = std::min(m_cap, mtp_m_sel_);
                bi.confidence_cut = cut;
                mtp_req_.push_back(bi);
                mtp_req_item_.push_back(uint32_t(&it - items_.data()));
                return;
            }
        }
        if (s.use_suffix) {
            n = suffix_[s.slot]->propose(buf.data(), h_cap);
            if (hybrid_suffix_enabled_ && (s.use_mtp || s.use_dflash)) {
                const auto mr = qwen4_hybrid_merge_drafts(nullptr, 0u, buf.data(), n, h_cap);
                set_draft(it, mr.ids.data(), mr.count, h_cap, mr.from_suffix);
                return;
            }
            suffix = n > 0u;
        }
        set_draft(it, buf.data(), n, m_cap, suffix);
    }

    // Stores `n` (<= m_cap) draft ids into the item (never feeds an out-of-range id to the embedding gather).
    void set_draft(Item& it, const int32_t* buf, uint32_t n, uint32_t m_cap, bool suffix) {
        const uint32_t vocab = graph_->config().vocab_size;
        n = std::min<uint32_t>(n, m_cap);
        for (uint32_t i = 0; i < n; ++i) {
            if (buf[i] < 0 || uint32_t(buf[i]) >= vocab) {
                n = i;
                break;
            }
        }
        it.m           = n;
        it.from_suffix = suffix && n > 0u;
        for (uint32_t i = 0; i < n; ++i) it.tok[1u + i] = buf[i];
    }

    // Runs the deferred greedy MTP proposals of the group as ONE batched draft (<= 8 rows per lockstep step),
    // then merges with online suffix prompt-lookup when hybrid drafting is active.
    void finish_mtp_drafts() {
        if (mtp_req_.empty()) return;
        mtp_out_.assign(mtp_req_.size(), Qwen4MtpDraft{});
        const Status st = mtp_->propose_batch(mtp_req_, mtp_out_);
        for (size_t i = 0; i < mtp_req_.size(); ++i) {
            Item& it = items_[mtp_req_item_[i]];
            std::array<int32_t, kMaxDraftTokens> buf{};
            std::array<int32_t, kMaxDraftTokens> sbuf{};
            uint32_t                             n = 0;
            if (!st.ok() || mtp_out_[i].invalid) {
                mtp_failed(*it.s);  // drop MTP for this request (same as a failed propose_tokens)
            } else {
                n = std::min<uint32_t>(mtp_out_[i].num_draft, mtp_req_[i].k);
                for (uint32_t j = 0; j < n; ++j) buf[j] = mtp_out_[i].ids[j];
            }
            if (hybrid_suffix_enabled_ && it.s->use_suffix && it.hybrid_cap > 0u) {
                const uint32_t ns = suffix_[it.s->slot]->propose(sbuf.data(), it.hybrid_cap);
                const auto     mr = qwen4_hybrid_merge_drafts(buf.data(), n, sbuf.data(), ns, it.hybrid_cap);
                set_draft(it, mr.ids.data(), mr.count, it.hybrid_cap, mr.from_suffix);
            } else {
                set_draft(it, buf.data(), n, mtp_req_[i].k, false);
            }
        }
        mtp_req_.clear();
        mtp_req_item_.clear();
    }

    // ---- (B, m) profit gate ----------------------------------------------------------------------------------------
    // A speculative step commits E[accepted + 1] tokens per sequence in t_ver(B, m); a plain step commits 1 in t_dec(B).
    // MTP drafting stays on while EMA(acc) * t_dec(B) > 1.05 * t_ver(B, m) for the best measured m. Unmeasured cells are
    // explored first; while gated off, every kGateProbeEvery steps the best cell is re-probed for kGateProbeLen steps, and
    // while on, t_dec is refreshed every kGateRefreshEvery steps (kGateRefreshLen plain steps), so neither state is sticky.
    // The MTP policy (cold-start robust record + choose) lives in qwen4_mtp.hpp (qwen4_gate_*, unit-tested on the CPU); the
    // DFlash2 branches below keep the legacy EMA policy.
    static constexpr uint32_t kGateRefreshEvery = kQ4GateRefreshEvery, kGateRefreshLen = kQ4GateRefreshLen,
                              kGateProbeLen = kQ4GateProbeLen;

    using GateCell   = Qwen4GateCell;
    using GateBucket = Qwen4GateBucket;
    struct GroupOutcome {
        bool     valid = false;
        uint32_t seqs = 0, commits = 0;
    };

    // Largest draft depth reachable at group size B: B * (1 + m) <= rows cap (and <= spec_k_). MTP groups are sized so
    // that spec_k_ is always reachable; DFlash2 groups (<= kDFlashGroupMax) trade depth for fewer forwards.
    uint32_t gate_m_max(uint32_t B) const noexcept {
        const uint32_t cap_rows = std::min<uint32_t>(graph_->max_tokens(), kQ4GraphMaxRows);
        const uint32_t per      = B > 0u ? cap_rows / B : cap_rows;
        return std::min<uint32_t>(spec_k_, per > 1u ? per - 1u : 0u);
    }

    // DFlash2 candidate depths {min(3, m_max), min(7, m_max), m_max}, deduplicated, ascending (m_max >= 1). Returns the count.
    static uint32_t gate_dflash_cands(uint32_t m_max, std::array<uint32_t, 3>* cand) noexcept {
        const std::array<uint32_t, 3> raw = {std::min<uint32_t>(3u, m_max), std::min<uint32_t>(7u, m_max), m_max};
        uint32_t                      nc  = 0;
        for (uint32_t m : raw) {
            if (nc == 0u || m > (*cand)[nc - 1u]) (*cand)[nc++] = m;
        }
        return nc;
    }

    uint32_t gate_best_m(const GateBucket& g, uint32_t m_max) const noexcept {
        if (dflash_ != nullptr) {
            std::array<uint32_t, 3> cand{};
            const uint32_t          nc   = gate_dflash_cands(m_max, &cand);
            uint32_t                best = cand[0];
            double                  rate = -1.0;
            for (uint32_t ci = 0; ci < nc; ++ci) {
                const uint32_t  m = cand[ci];
                const GateCell& c = g.cell[m];
                if (c.n == 0u || c.ms <= 0.0) continue;
                if (const double r = c.acc / c.ms; r > rate) {
                    rate = r;
                    best = m;
                }
            }
            return best;
        }
        return qwen4_gate_best_m(g, m_max);
    }

    uint32_t gate_choose(uint32_t B) {
        GateBucket&    g     = gate_[std::min<uint32_t>(B, kQ4GraphMaxRows)];
        const uint32_t m_max = gate_m_max(B);
        if (m_max == 0u) return 0u;
        if (dflash_ == nullptr) return qwen4_gate_choose(g, m_max);  // MTP policy (unit-tested helper)
        if (g.refresh_left > 0u) {
            --g.refresh_left;
            return 0u;
        }
        if (g.probe_left > 0u) {
            --g.probe_left;
            return gate_best_m(g, m_max);
        }
        // DFlash2 runs the full block_size drafter pass regardless of m; compare {3, 7, m_max} vs plain decode (0).
        std::array<uint32_t, 3> cand{};
        const uint32_t          nc = gate_dflash_cands(m_max, &cand);
        if (g.cell[cand[0]].n < 6u) return cand[0];
        for (uint32_t ci = 1; ci < nc; ++ci) {
            if (g.cell[cand[ci]].n < 4u) return cand[ci];
        }
        if (g.cell[0].n < 2u) return 0u;
        const uint32_t  best        = gate_best_m(g, m_max);
        const GateCell& c           = g.cell[best];
        const double    margin      = 1.02;
        const uint32_t  probe_every = 32u;
        if (qwen4_gate_profitable(c, g.cell[0].ms, margin)) {
            g.off_steps = 0;
            if (++g.on_steps >= kGateRefreshEvery) {
                g.on_steps      = 0;
                g.refresh_left = kGateRefreshLen;
            }
            return best;
        }
        g.on_steps = 0;
        if (++g.off_steps >= probe_every) {
            g.off_steps  = 0;
            g.probe_left = kGateProbeLen;
        }
        return 0u;
    }

    void gate_record(uint32_t B, uint32_t m, double ms, double acc) {
        GateCell& c = gate_[std::min<uint32_t>(B, kQ4GraphMaxRows)].cell[std::min<uint32_t>(m, kQ4MaxSpecRows)];
        if (dflash_ != nullptr) qwen4_gate_record_ema(c, ms, acc);
        else qwen4_gate_record(c, std::min<uint32_t>(m, kQ4MaxSpecRows), ms, acc);
    }

    void run_decode_step() {
        std::vector<Seq*> dec;
        dec.reserve(seqs_.size());
        for (Seq& s : seqs_) {
            if (s.active && s.phase == Seq::Phase::Decode) dec.push_back(&s);
        }
        if (dec.empty()) return;
        const bool     spec_batch = qwen4_spec_batch_allowed(active_.load(std::memory_order_relaxed), spec_max_batch(), spec_k_);
        const uint32_t cap_rows   = std::min<uint32_t>(graph_->max_tokens(), kQ4GraphMaxRows);
        const uint32_t rows_max   = 1u + (spec_batch ? spec_k_ : 0u);
        uint32_t       per_group  = std::max<uint32_t>(1u, std::min<uint32_t>(graph_->options().max_seqs_per_step, cap_rows / rows_max));
        if (!spec_batch) {
            // Above spec_max_batch() nothing drafts any more: drop speculative drafters cleanly so high-concurrency
            // batches (c=4/8/16) run unsplit B-row plain decode HipGraphs with zero draft KV ingest overhead.
            for (Seq* s : dec) {
                if (s->use_dflash) dflash_failed(*s);
                if (s->use_mtp) mtp_failed(*s);
            }
        } else if (dflash_ != nullptr) {
            per_group = std::max<uint32_t>(1u, std::min<uint32_t>({graph_->options().max_seqs_per_step, cap_rows, kDFlashGroupMax}));
        }
        if (spec_batch && graph_->state_pool().max_verify_slots() > 0u) {
            per_group = std::max<uint32_t>(1u, std::min<uint32_t>(per_group, graph_->state_pool().max_verify_slots()));
        }
        for (size_t i = 0; i < dec.size(); i += per_group) {
            if (graph_->poisoned()) return;
            const size_t cnt = std::min<size_t>(per_group, dec.size() - i);
            run_decode_group(std::span<Seq* const>(dec.data() + i, cnt), spec_batch);
        }
    }

    // Times the whole group step and feeds the (B, m) profit gate (MTP / DFlash2 builds only; B <= kSpecMaxBatch groups).
    void run_decode_group(std::span<Seq* const> grp, bool spec_batch) {
        if (gate_reset_pending_.exchange(false, std::memory_order_acquire)) {
            for (GateBucket& gb : gate_) gb = GateBucket{};
            dflash_acc_ema_ = 0.50;
        }
        bool any_spec = false;
        for (const Seq* sp : grp) {
            if (sp->use_mtp || sp->use_dflash) {
                any_spec = true;
                break;
            }
        }
        const bool     spec_on = runtime_spec_.load(std::memory_order_relaxed) && any_spec && spec_batch && spec_k_ > 0u;
        const bool     gated   = spec_gate_enabled_ && (mtp_ != nullptr || dflash_ != nullptr) && spec_on;
        const uint32_t B       = uint32_t(grp.size());
        mtp_m_sel_             = gated ? gate_choose(B) : (dflash_ != nullptr ? gate_m_max(B) : spec_k_);
        const uint32_t m_sel   = mtp_m_sel_;
        const auto     t0      = Clock::now();
        GroupOutcome   oc;
        run_decode_group_impl(grp, spec_batch, &oc);
        bool hybrid_ext = false;
        for (const Item& it : items_) hybrid_ext = hybrid_ext || (it.from_suffix && it.m > m_sel);
        if (gated && !hybrid_ext && oc.valid && oc.seqs == B && B > 0u) {
            gate_record(B, m_sel, ms_since(t0), double(oc.commits) / double(B));
        }
    }

    void run_decode_group_impl(std::span<Seq* const> grp, bool spec_batch, GroupOutcome* oc) {
        items_.clear();
        mtp_req_.clear();
        mtp_req_item_.clear();
        for (Seq* sp : grp) {
            items_.emplace_back();
            Item& it  = items_.back();
            it.s      = sp;
            it.L      = graph_->state_pool().seq_len(sp->slot);
            it.tok[0] = sp->anchor;
            if (spec_batch) draft(it);
        }
        finish_mtp_drafts();  // one batched greedy MTP draft for every deferred slot
        for (size_t i = 0; i < items_.size();) {
            Item& it = items_[i];
            Seq*  sp = it.s;
            // Reserve KV pages per slot so one slot running out of pages cannot fail the whole group.
            auto& pool = graph_->state_pool();
            Status cap = pool.ensure_capacity(sp->slot, it.L + 1u + it.m);
            if (!cap.ok() && it.m > 0u) {
                it.m = 0u;
                it.from_suffix = false;
                cap = pool.ensure_capacity(sp->slot, it.L + 1u);
            }
            if (!cap.ok()) {
                items_.erase(items_.begin() + std::ptrdiff_t(i));
                fail_seq(*sp, cap);
            } else {
                ++i;
            }
        }
        if (items_.empty()) return;
        {
            // Verify budget of ONE forward: at most `free_scratch_records()` draft tokens across all items
            // (so `begin_verify` never returns Busy and poisons the graph) and `sum(1 + m) <= min(max_tokens, kQ4GraphMaxRows)`.
            // Surplus drafts truncate/fall back cleanly to smaller or 1-row plain decode.
            const uint32_t cap_rows     = std::min<uint32_t>(graph_->max_tokens(), kQ4GraphMaxRows);
            uint32_t       budget       = cap_rows > items_.size() ? cap_rows - uint32_t(items_.size()) : 0u;
            uint32_t       scratch_left = graph_->state_pool().free_scratch_records();
            for (Item& it : items_) {
                if (it.m == 0u) continue;
                it.m = std::min({it.m, budget, scratch_left});
                if (it.m == 0u) {
                    it.from_suffix = false;
                    continue;
                }
                scratch_left -= it.m;
                budget -= it.m;
            }
        }
        // `items_` is complete: stable addresses for the token spans.
        inputs_.clear();
        uint32_t row_off = 0;
        bool     want_hc = false;
        for (Item& it : items_) {
            Qwen4SeqInput si;
            si.slot        = it.s->slot;
            si.tokens      = std::span<const int32_t>(it.tok.data(), 1u + it.m);
            si.pos0        = it.L;
            si.want_logits = true;
            si.all_logits  = it.m > 0u;
            si.verify      = it.m > 0u;
            inputs_.push_back(si);
            it.tok_off = row_off;
            row_off += 1u + it.m;
            want_hc = want_hc || it.s->use_mtp;
            effective_params(*it.s, &it.eff);
        }
        Qwen4ForwardRequest fr;
        fr.seqs           = std::span<const Qwen4SeqInput>(inputs_.data(), inputs_.size());
        fr.want_hc_states = want_hc;
        {  // every row is sampled by sample_all(): all rows plain greedy => exact HeadScreen / device argmax (no logits)
            bool all_greedy = true;
            for (const Item& it : items_) all_greedy = all_greedy && is_plain_greedy(it.eff ? *it.eff : it.s->req.sampling);
            fr.greedy_only = all_greedy;
        }
        Qwen4ForwardResult res;
        const auto         t0 = Clock::now();
        Status             st = graph_->forward_tokens(fr, &res);
        record_step(t0);
        if (!st.ok()) {
            for (Item& it : items_) {
                // A verify window may be open if the forward failed mid-way; the graph is poisoned then.
                if (it.s->active) fail_seq(*it.s, st);
            }
            return;
        }
        if (want_hc && res.sub_batches != 1u) {
            for (Item& it : items_) mtp_failed(*it.s);  // hidden-state taps only hold the last sub-batch
        }
        if (dflash_ != nullptr && res.sub_batches != 1u) {
            for (Item& it : items_) {
                if (it.s->use_dflash) dflash_failed(*it.s);  // DFlash taps (like hc states) only hold the last sub-batch
            }
        }

        // ---- sample every logits row ----
        rowspec_.clear();
        for (uint32_t r = 0; r < res.num_logit_rows; ++r) {
            Item& it = items_[res.rows[r].seq];
            if (it.row0 == std::numeric_limits<uint32_t>::max()) it.row0 = r;
            rowspec_.push_back(RowSpec{it.eff ? &*it.eff : &it.s->req.sampling, &it.s->rng});
        }
        st = sample_all();
        if (!st.ok()) {
            for (Item& it : items_) {
                if (it.m > 0u) (void)graph_->state_pool().commit_verify(it.s->slot, 1u);
                fail_seq(*it.s, st);
            }
            return;
        }

        // ---- accept / commit / emit / ingest ----
        const auto taps = hc_taps();
        uint32_t   commits = 0;
        ing_items_.clear();
        ing_seq_.clear();
        for (Item& it : items_) {
            Seq&           s = *it.s;
            uint32_t       a = 0;
            std::array<int32_t, kQ4MaxVerifyRows> out{};
            uint32_t       n_out = 0;
            if (it.m > 0u) {
                while (a < it.m && sampled_[it.row0 + a] == it.tok[1u + a]) ++a;
                for (uint32_t i = 0; i < a; ++i) out[n_out++] = it.tok[1u + i];
                out[n_out++] = sampled_[it.row0 + a];
                const uint32_t n_emit = count_deliverable_tokens(
                    out.data(), n_out, s.completion, s.m.prompt_tokens, cfg_.max_model_len, s.req.sampling);
                const uint32_t rows_kept = verify_commit_rows(a, n_emit);
                if (Status cs = graph_->state_pool().commit_verify(s.slot, rows_kept); !cs.ok()) {
                    fail_seq(s, cs);
                    continue;
                }
                s.m.spec_proposed += it.m;
                s.m.spec_accepted += a;
                s.m.spec_steps += 1u;
                spec_proposed_total_.fetch_add(it.m, std::memory_order_relaxed);
                spec_accepted_total_.fetch_add(a, std::memory_order_relaxed);
                spec_steps_total_.fetch_add(1u, std::memory_order_relaxed);
                if (it.from_suffix) {
                    suffix_proposed_total_.fetch_add(it.m, std::memory_order_relaxed);
                    suffix_accepted_total_.fetch_add(a, std::memory_order_relaxed);
                    suffix_[s.slot]->record_outcome(it.m, a);
                }
                if (mtp_ && s.use_mtp) mtp_->note_verify(s.slot, it.m, a);
                if (dflash_ && s.use_dflash) {
                    dflash_->note_verify(s.slot, it.m, a);
                    // Adaptive-cut EMA: acceptance rate of the DFlash2-proposed portion only (suffix tokens excluded).
                    const uint32_t df_prop = std::min(it.dflash_m, it.m);
                    if (df_prop > 0u) {
                        const uint32_t df_acc = std::min({a, it.dflash_ok, df_prop});
                        const double   rate   = double(df_acc) / double(df_prop);
                        dflash_acc_ema_ = std::clamp(dflash_acc_ema_ + kQ4GateAlpha * (rate - dflash_acc_ema_), 0.0, 1.0);
                    }
                }
            } else {
                out[n_out++] = sampled_[it.row0];
            }
            commits += n_out;
            const bool use_mtp = s.use_mtp;
            const bool use_df  = s.use_dflash;
            if (deliver(s, out.data(), n_out)) continue;  // finished: slot released (finish_seq reset the draft KV)
            if (use_df && s.use_dflash) {
                // Processed rows [anchor, d_0 .. d_{a-1}] at positions L ..; their target taps sit at rows tok_off ..
                // of THIS forward's (single) sub-batch. The bonus token is the next anchor (not processed yet).
                // Must run before the next forward overwrites the tap buffer.
                if (!dflash_->ingest_rows(s.slot, it.L, a + 1u, it.tok_off).ok()) dflash_failed(s);
            }
            if (use_mtp && s.use_mtp) {
                // processed rows: [anchor, d_0 .. d_{a-1}] at positions L ..; hidden states at tap rows tok_off..
                Qwen4MtpIngestItem ii;
                ii.slot           = s.slot;
                ii.tokens         = std::span<const int32_t>(it.tok.data(), a + 1u);
                ii.pos0           = it.L;
                ii.num_rows       = a + 1u;
                ii.tap_row_offset = it.tok_off;
                ing_items_.push_back(ii);
                ing_seq_.push_back(&s);
            }
        }
        // One batched catch-up + pending store for every MTP slot of the group.
        if (!ing_items_.empty()) {
            ing_failed_.assign(ing_items_.size(), uint8_t{0});
            const Status ist = mtp_->ingest_batch(ing_items_, taps, ing_failed_);
            for (size_t i = 0; i < ing_items_.size(); ++i) {
                if (!ist.ok() || ing_failed_[i] != 0u) mtp_failed(*ing_seq_[i]);
            }
            ing_items_.clear();
            ing_seq_.clear();
        }
        oc->valid   = true;
        oc->seqs    = uint32_t(items_.size());
        oc->commits = commits;
    }

    // ---------------------------------------------------------------- prompt logprobs
    void run_plp_jobs() {
        for (;;) {
            if (active_.load(std::memory_order_relaxed) >= seqs_.size()) return;  // no free slot: defer
            std::shared_ptr<PlpJob> job;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (plp_.empty()) return;
                job = std::move(plp_.front());
                plp_.pop_front();
            }
            job->done.set_value(run_plp(*job->tokens, job->top_k, job->out));
        }
    }

    Status run_plp(const std::vector<int32_t>& toks, uint32_t top_k, PromptLogprobsResult* out) {
        const uint32_t N = uint32_t(toks.size());
        if (N > cfg_.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4_engine: prompt exceeds max_model_len");
        const uint32_t vocab = graph_->config().vocab_size;
        for (int32_t t : toks) {
            if (t < 0 || uint32_t(t) >= vocab) return bad("eval_prompt_logprobs: token id out of range");
        }
        auto&    pool = graph_->state_pool();
        uint32_t slot = 0;
        Q4E_TRY(pool.acquire_any_slot(&slot));
        const auto t0 = Clock::now();
        out->prompt_token_ids = toks;
        out->rows.assign(N, {});
        Status         st    = Status::Ok();
        const uint32_t chunk = prefill_chunk();
        for (uint32_t pos0 = 0; pos0 < N && st.ok(); pos0 += chunk) {
            const uint32_t n = std::min(chunk, N - pos0);
            Qwen4SeqInput  si;
            si.slot        = slot;
            si.tokens      = std::span<const int32_t>(toks.data() + pos0, n);
            si.pos0        = pos0;
            si.want_logits = false;
            si.all_logits  = true;
            Qwen4ForwardRequest fr;
            fr.seqs        = std::span<const Qwen4SeqInput>(&si, 1);
            fr.host_logits = [&](const Qwen4LogitRow& row, std::span<const float> lg) -> Status {
                const uint32_t j = pos0 + row.token;  // logits after token j predict token j + 1
                if (j + 1u < N) fill_logprob_row(lg, toks[j + 1u], top_k, &out->rows[j + 1u]);
                return Status::Ok();
            };
            Qwen4ForwardResult res;
            st = graph_->forward_tokens(fr, &res);
        }
        pool.free_slot(slot);
        if (st.ok()) out->eval_ms = ms_since(t0);
        return st;
    }

    // ---------------------------------------------------------------- members
    EngineConfig cfg_;
    ModelProbe   probe_;

    // Declaration order == reverse destruction order: devices outlive the graph, the graph outlives the drafter.
    std::vector<std::unique_ptr<HipDevice>>       devices_;
    std::unique_ptr<Qwen4Tokenizer>               tokenizer_;
    std::unique_ptr<Qwen4Graph>                   graph_;
    std::unique_ptr<Qwen4MtpDrafter>              mtp_;
    std::unique_ptr<Qwen4DFlashDrafter>           dflash_;   // declared after graph_: destroyed first
    std::unique_ptr<Qwen4PrefixCache>             prefix_cache_;
    std::string                                   df_path_;
    std::vector<std::unique_ptr<SuffixAutomaton>> suffix_;   // per slot (empty when no suffix drafting)

    uint32_t spec_k_               = 0;
    bool     spec_possible_        = false;
    bool     spec_gate_enabled_    = true;
    bool     hybrid_suffix_enabled_ = true;
    ServerInfo server_info_;

    // worker-owned state
    std::vector<Seq>                    seqs_;
    std::vector<Item>                   items_;
    std::vector<Qwen4SeqInput>          inputs_;
    std::vector<Qwen4PackedPrefillCand> prefill_cands_;
    std::vector<Qwen4PackedPrefillItem> prefill_plan_;
    std::vector<uint32_t>               prefill_pos0_;
    std::vector<uint8_t>                prefill_last_;
    std::vector<int32_t>                prefill_first_;
    std::vector<RowSpec>      rowspec_;
    std::vector<int32_t>      sampled_;
    uint64_t                  next_order_ = 1;

    // batched MTP drafting / ingest (worker-owned scratch, reserved in init())
    std::vector<Qwen4MtpBatchItem>  mtp_req_;       // deferred greedy proposals of the current decode group
    std::vector<uint32_t>           mtp_req_item_;  // items_ index of mtp_req_[i]
    std::vector<Qwen4MtpDraft>      mtp_out_;
    std::vector<Qwen4MtpIngestItem> ing_items_;
    std::vector<Seq*>               ing_seq_;
    std::vector<uint8_t>            ing_failed_;

    // (B, m) profit gate state (types declared above gate_best_m).
    GateBucket gate_[kQ4GraphMaxRows + 1];
    uint32_t   mtp_m_sel_ = 0;  // draft cap chosen for the current group (0 = MTP / DFlash2 drafting gated off)
    double     dflash_acc_ema_ = 0.50;  // EMA of DFlash2 accepted / proposed (worker-owned; drives the adaptive cut)
    uint32_t   admit_demand_ = 0;  // active + queued requests seen by the current admit() round

    // shared state
    mutable std::mutex                  mu_;
    std::condition_variable             cv_;
    std::deque<PendingRequest>          queue_;
    std::deque<std::shared_ptr<PlpJob>> plp_;
    std::vector<SlotStatus>             slot_view_;
    bool                                running_  = false;
    bool                                stop_req_ = false;
    std::mutex                          life_mu_;
    std::mutex                          gpu_mu_;
    std::thread                         worker_;

    std::atomic<bool>     ready_{false};
    std::atomic<bool>     runtime_spec_{false};
    std::atomic<bool>     gate_reset_pending_{false};
    std::atomic<float>    cut_override_{-1.0f};
    std::atomic<uint64_t> next_id_{1};
    std::atomic<uint32_t> active_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0}, generation_tokens_total_{0};
    std::atomic<uint64_t> spec_proposed_total_{0}, spec_accepted_total_{0}, spec_steps_total_{0};
    std::atomic<uint64_t> suffix_proposed_total_{0}, suffix_accepted_total_{0};
    std::atomic<uint64_t> kv_pages_total_{0}, kv_pages_free_{0};
    std::atomic<uint64_t> graph_hits_{0}, graph_misses_{0};
    std::atomic<uint64_t> gpu_step_ns_{0}, gpu_steps_{0};
    std::atomic<uint64_t> prefix_cache_queries_tot_{0}, prefix_cache_hits_total_{0};
    std::atomic<uint64_t> ssd_cache_hits_total_{0}, ssd_cache_read_bytes_tot_{0}, ssd_cache_read_us_tot_{0};
};

} // namespace

Status create_qwen4_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "create_qwen4_engine: null out");
    out->reset();
    ModelProbe probe;
    Q4E_TRY(probe_model(cfg.model_path, &probe));
    if (probe.arch != ModelArch::Qwen4) return unsupported("checkpoint '" + cfg.model_path + "' is not a qwen4 model");
    if (probe.kind != CheckpointKind::HfSafetensors && probe.kind != CheckpointKind::Fitq) {
        return unsupported("qwen4 loads HF safetensors or FITQ checkpoints (got " +
                           std::string(checkpoint_kind_name(probe.kind)) + ")");
    }
    if (cfg.ep_size > 1u) return unsupported("qwen4 uses tensor parallelism (tp_size=2); ep_size must be 1");
    if (cfg.tp_size != 1u && cfg.tp_size != 2u) return bad("tp_size must be 1 or 2");
    auto eng = std::make_unique<Qwen4Engine>(cfg);
    Q4E_TRY(eng->init(probe));
    *out = std::move(eng);
    return Status::Ok();
}

} // namespace magneto::qwen4

#undef Q4E_TRY
