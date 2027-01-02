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
//
// DFlash2 prompt-lookup bypass (Phase 12 [12-4]; [P15-W3] `MAGNETO_Q4_DFLASH_PL_BYPASS`, default 0 = off; 2 = adaptive): before
// a GPU DFlash2 block proposal the slot's accepted history [prompt, generated] is scanned backwards for an earlier
// occurrence of its exact suffix (mode 1: 4 tokens, `qwen4_pl4_lookup`; mode 2: >= 6 tokens, `qwen4_pl6_lookup`, draft
// capped at min(spec_k_, match_len), per-slot cooldown after a bypass that accepted < 2 tokens); on a hit the tokens
// that followed it become the draft and the GPU proposal of that step is skipped (zero GPU draft cost). Verify /
// commit / ingest are unchanged, so T=0 parity and the draft KV are unaffected (audit in `draft()` and at
// `Qwen4DFlashDrafter::note_propose_bypassed`).
//
// [P15-W3] Host <-> device sync audit of the DFlash2 verify -> commit -> ingest -> draft cycle (per decode step, B = 1):
//   * verify forward + greedy sampling (`Qwen4Graph::forward_tokens` / `greedy`): synchronous by contract (outside this
//     file); the host needs the target argmax to accept / emit -> KEPT.
//   * post-verify ingest (`Qwen4DFlashDrafter::ingest_rows`, graphed): ONE pinned H2D + one graph launch, no sync. It
//     now also stages the NEXT proposal's step block (anchor = bonus token, anchor_pos = new seq_len) in the SAME H2D,
//     so `run_block` skips its own step H2D on an exact match (2 H2D per step -> 1).
//   * proposal (`propose_tokens`): ONE `download_sync` of the packed draft ids (the host must know the drafts to build
//     the verify forward) -> KEPT. TP = 2 host-merge path: per-rank cand downloads are now async into per-rank pinned
//     staging with ONE synchronize per rank (4 syncs -> 2, the two ranks overlap).
//   * prompt-lookup bypassed steps: no proposal, no H2D, no sync at all.
//   * host allocations: the per-step decode-candidate vector is a reused member (`dec_`).
//
// [P18-W3] Inter-step gap audit (verify -> sample -> commit -> deliver -> ingest -> draft -> verify):
//   * `MAGNETO_Q4_DF_EARLY_ING_P18`: the DFlash2 ingest (one pinned H2D + one graph launch) used to be queued AFTER `deliver()`
//     (user callback, suffix ingest, token bookkeeping) while the GPU sat idle behind the verify's sampling sync. It is now
//     queued right after `commit_verify` for every step that keeps going, so that host work overlaps the ingest (and the staged
//     next-proposal step block). `will_finish` shares `finish_reason_of` with `deliver`: a finishing request is untouched.
//   * `MAGNETO_Q4_DF_TRIM_P18` (B == 1 only): acceptance-aware verify depth (`qwen4_dflash_trim_depth`): low-acceptance slots
//     verify {2, 3, 5} drafts instead of the full block, dropping the dead tail rows' MoE expert traffic. T = 0 parity is
//     structural (only target argmax tokens are emitted), the drafter graphs / keys are untouched (the trim is applied after
//     the proposal). Side effect: spec_proposed / note_verify / the acceptance EMA now count the VERIFIED (trimmed) depth.
//     Gate interaction (review #684): the trim is skipped while the (B = 1) gate is calibrating (`qwen4_dflash_gate_exploring`,
//     evaluated before `gate_choose`) and never runs under the legacy gate; a trimmed step does not feed the step-time cells
//     (`raw` / `ms`) and its observations are censoring-aware (`Qwen4DFlashGateObs::trimmed`).
//   * `MAGNETO_Q4_DF_B1_DEFER_P18` / `MAGNETO_Q4_DF_TP2_DEFER_P18`: the two-phase proposal (enqueue ... collect) also serves a
//     single-sequence group and TP = 2 (paired P2P graphs). Between the enqueue and the ONE collect the host does the work that
//     does not depend on the draft (`effective_params`, `ensure_capacity(L + 1)`), overlapping the GPU drafter.
//   * `MAGNETO_Q4_DF_P2P_RELAX_P18`: `k_dflash_p2p_wait_flag` polls relaxed + one system acquire after the loop (kernel argument).
//   * SUSPECTED, NOT MEASURED, and outside this file (not chased; confirm with a per-rank rocprofv3 trace and by reading
//     `Qwen4Graph::forward_tokens`): the host PLE n-gram gather + StepParams H2D + per-rank graph launches between the
//     proposal's D2H sync and the verify graph; and, for the TP = 2 `k_dflash_p2p_wait_flag` average, rank 1's wait-hidden
//     spin, which by design covers rank 0's whole 5-layer drafter body (idle time on rank 1, not a critical-path stall).
//
// [P27-A] Confidence-adaptive verify (B == 1, T == 0, pure synchronous DFlash2 proposals; notes in qwen4_verify_util.hpp):
//   * MAGNETO_Q4_DF_ADAPT_K_P27 (default 1): verify depth = rows whose cumulative top-16 confidence stays >= tau_trim (`apply_p27`),
//     replacing the P18 history trim on such steps; every trimmed R is a prewarmed linear verify shape.
//   * MAGNETO_Q4_DF_CHAIN2_P27 (default 1, drafter side): the P23 split chain on TP = 1 AND TP = 2 with a host-table Round-2 decision
//     (no probe launch) and Round 2's table rows fetched, so the same trim bounds the 9..15-row chained window.
//   * MAGNETO_Q4_DF_TREE_P27 (default 1): a compact tree of exactly MAGNETO_Q4_DF_TREE_NODES_P27 nodes (the single prewarmed tree
//     shape) only on early-fork steps whose expected tokens per verify-cost unit beat the linear window.
//   All of P27 is inert while the P25 tree is on (MAGNETO_Q4_DF_TREE_P25=1 / `--spec dflash-tree`): that arm stays the P25 baseline.
//   The proposal's top-16 table rides the existing single synchronize (two extra async D2H). T = 0 parity is structural.
//   [P29-W4] MAGNETO_Q4_DF_BUCKET_P29W4 (default 1): 0 = the legacy trim above; 1 = bucket-aware depth (`qwen4_p29w4_adapt_depth`:
//   only m <= 3 is cheaper than the R = 8 kernel, so the depth is a fast bucket {2, 3} or >= 7, never 4 .. 6) whenever ADAPT_K is on;
//   2 = mode 1 + ADAPT_K and CHAIN2 default ON (chain2 tau 0.80 unless set) unless explicitly set to 0 (resolved in the knob getters,
//   so the drafter and the spec-row sizing agree). The tree (TREE_P27) stays opt-in.
//
// [P28] Lone-stream agreeing prompt-copy + tail hybrid (MAGNETO_Q4_DF_COPY_HYB_P28, default 1; "0" disables; B == 1 greedy DFlash2
// groups only, notes + pure helpers in qwen4_verify_util.hpp [P28]):
//   * whole-window copy (`p28_window`): when the >= 8-token suffix match of the history at the anchor continues with DFlash2's own
//     first draft (c[0] == d[0], |c| >= 8 or |c| > n), the window is the copy, min(15, h_cap, |c|) rows, past the 3 / 7 / 15 ramp;
//   * copy tail: otherwise a DFlash2 draft shorter than min(15, h_cap) is extended by the copy continuing hist ++ d;
//   * copy_hold (`Seq::p28_hold`): after a clean (no miss) copy step with >= 6 accepted (>= 4 to keep) the next step verifies the
//     copy directly and skips the GPU proposal (`note_propose_bypassed`, like the P15 bypass); any miss / lookup miss drops it.
//   Copy steps never feed the (B, m) gate nor (whole copies) the single-block EMAs. The DFlash2 draft KV stays exact: kv_len == L
//   before every step and the post-verify ingest_rows(L, a + 1) always comes from the target taps (any a <= 15).
//   MAGNETO_Q4_DF_SPIN_SYNC_P28 (default 1, drafter side): the proposal's small D2H synchronize polls `hipStreamQuery` for up to
//   2 ms (`HipStream::synchronize_spin`) before blocking. The engine's own greedy-sample download sync lives in Qwen4Graph.

#include "qwen4/config.hpp"
#include "qwen4/constants.hpp"
#include "qwen4/qwen4_tokenizer.hpp"
#include "qwen4/register_model.hpp"

#include "qwen4_dflash.hpp"
#include "qwen4_graph.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_sample_helpers.hpp"
#include "qwen4_verify_util.hpp"

#include "blake3.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"

#include "../../../core/runtime/scheduler.hpp"
#include "qwen4_sampled_window.hpp"
#include "../../../core/runtime/suffix_automaton.hpp"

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

int dflash_adaptive_cut_mode() noexcept {  // 0 = fixed cut, 1 = adaptive v1, 2 = adaptive v2 (A/B)
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_ADAPTIVE_CUT");
        if (e == nullptr) return 0;
        const std::string_view v(e);
        return v == "1" ? 1 : (v == "2" ? 2 : 0);
    }();
    return mode;
}
bool dflash_adaptive_cut_enabled() noexcept { return dflash_adaptive_cut_mode() != 0; }

// MAGNETO_Q4_DFLASH_CONF_CUT in [0, 1): Paiton-style confidence cutoff for the DFlash2 selector (default 0.30 when
// adaptive_cut is active). Quantized to 0.05 steps (bounded graph keys); returns < 0 when unset/invalid.
float dflash_conf_cut_env() noexcept {
    static const float v = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_CONF_CUT");
        if (e == nullptr || e[0] == '\0') return -1.0f;
        char*       end = nullptr;
        const float f   = std::strtof(e, &end);
        if (end == e || !(f >= 0.0f) || !(f < 1.0f)) return -1.0f;
        return float(std::lround(f * 20.0f)) * 0.05f;
    }();
    return v;
}

// [P18-W3] Read ONCE (HipGraph invariance). Pruned to default 0 after P18 A/B ("1" opts in):
//   MAGNETO_Q4_DF_TRIM_P18 (default 0, "1" on): per-slot acceptance-aware verify-depth trim (`qwen4_dflash_trim_depth`).
//   MAGNETO_Q4_DF_TRIM_HEADROOM_P18 (default 1): rows kept above the expected acceptance, [0, 4].
//   MAGNETO_Q4_DF_EARLY_ING_P18 (default 0, "1" on): launch the post-verify DFlash2 ingest BEFORE `deliver()`.
bool df_trim_enabled_p18() noexcept {
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_DF_TRIM_P18"));
    return v;
}
uint32_t df_trim_headroom_p18() noexcept {
    static const uint32_t v = qwen4_dflash_trim_parse_headroom(std::getenv("MAGNETO_Q4_DF_TRIM_HEADROOM_P18"));
    return v;
}
bool df_early_ingest_p18() noexcept {
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_DF_EARLY_ING_P18"));
    return v;
}

#define Q4E_TRY(expr)                           \
    do {                                        \
        ::magneto::Status q4e_s_ = (expr);      \
        if (!q4e_s_.ok()) return q4e_s_;        \
    } while (0)

// Spec decoding is only profitable at small batch (each verify forward must stay a single captured step).
constexpr uint32_t kMtpMaxBatch            = 4;    // max batch fitting one 16-row verify HipGraph at k=3
constexpr uint32_t kDFlashMaxBatch         = 2;    // serial DFlash2 wins at c=1..2; c>=3 uses unsplit plain decode
constexpr uint32_t kMinPrefixCaptureTokens = 256;  // skip capture overhead on tiny short prompts
// MTP / cascade chain depth (max verify window <= 8 rows @ B=1; capped at 3 @ B=4 so total <= 16 rows).
// Default when `--spec-k` is omitted stays 3u. DFlash2 may go up to kQ4MaxSpecRows (block_size - 1).
constexpr uint32_t kQ4MtpMaxK     = 7;
constexpr uint32_t kQ4MtpDefaultK = 3;
// DFlash2 verifies at most this many sequences per forward (B * (1 + m) <= kQ4GraphMaxRows still leaves m >= 3).
constexpr uint32_t kDFlashGroupMax = 4;
static_assert(kQ4MaxSpecRows <= kQ4DfGateMaxM, "the DFlash2 depth gate has a cell for every verify depth");

// MAGNETO_Q4_DFLASH_GATE = deep (default, Slot A-3 proved +15% on code / +3.5% on edit) | v2 | legacy | always (never
// gated off: every group step drafts at m_max):
// DFlash2 (B, m) draft-depth gate policy. MAGNETO_Q4_SPEC_GATE=0 still disables gating altogether.
Qwen4DFlashGateMode dflash_gate_mode_env() noexcept {
    const char* e = std::getenv("MAGNETO_Q4_DFLASH_GATE");
    if (e == nullptr || e[0] == '\0') return Qwen4DFlashGateMode::Deep;
    return qwen4_dflash_parse_gate_mode(std::string_view(e));
}

// MAGNETO_Q4_DFLASH_PL_BYPASS ([P15-W3], default 0 = off): prompt-lookup bypass in front of the GPU DFlash2 proposal.
// 0 = off, 1 = legacy strict 4-gram (`qwen4_pl4_lookup`), 2 = adaptive 6-gram + match-length draft cap + per-slot
// cooldown (`qwen4_pl6_lookup` / `Qwen4PlHyst`). See `Qwen4Engine::draft` and `qwen4_pl_bypass_parse_mode`.
Qwen4PlBypassMode dflash_pl_bypass_env() noexcept {
    return qwen4_pl_bypass_env_mode(std::getenv("MAGNETO_Q4_DFLASH_PL_BYPASS"));  // unset -> Off
}

// MAGNETO_Q4_DFLASH_PL_WINDOW (default 4096): bound the PL backwards scan to the last N tokens; 0 = unlimited.
size_t dflash_pl_window_env() noexcept {
    static const size_t w = [] {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_PL_WINDOW");
        if (e == nullptr || *e == '\0') return size_t{4096};
        char*                    end = nullptr;
        const unsigned long long v   = std::strtoull(e, &end, 10);
        return (end == e) ? size_t{4096} : size_t(v);
    }();
    return w;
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
    uint64_t          seq_seed    = 0;   // immutable resolved request seed (for keyed Gumbel-Max)
    uint64_t          rng         = 0;
    bool              use_mtp     = false;
    bool              use_dflash  = false;   // DFlash2 draft KV is complete (every processed row ingested)
    bool              use_suffix  = false;
    bool              first_done  = false;
    bool              pl_on       = false;   // prompt-lookup bypass history is being maintained for this request
    std::vector<int32_t> gen_tokens;
    // Prompt-lookup bypass only (`pl_on`): the slot's accepted token history [prompt .., generated ..] as ONE
    // contiguous array (index == position; back() == anchor), reserved once at admission.
    std::vector<int32_t> pl_hist;
    Qwen4PlHyst       pl_hyst{};         // [P15-W3] adaptive-bypass cooldown (mode 2 only; reset with the request)
    Qwen4DfTrim       df_trim{};         // [P18-W3] per-slot acceptance EMA for the verify-depth trim (reset with the request)
    Qwen4P23SlotConf  p23_conf{};        // [P23-W3] per-slot "Round 1 accepted in full" EMA (gated Round 2 / tail extension)
    Qwen4P23Hyst      p23_hyst{};        // [P23-W3] high-precision bypass cooldown
    Qwen4P28Hold      p28_hold{};        // [P28] copy_hold hysteresis (reset with the request)
    Qwen4P29SlotAcc   p29_acc{};         // [P29] per-slot acceptance EMA (MAGNETO_Q4_DF_ADAPT_CUT_P29)
    Qwen4P29CopyCool  p29_cool{};        // [P29] >7-row copy cooldown (MAGNETO_Q4_DF_COPY_HYB_P29)
    Qwen4RareTokenEma  rare_ema{};       // short-vocab DFlash-2 head EMA (COMMON_IDS = 98304, fallback > 0.03)
    Qwen4SampledWindow sampled_win{};    // T > 0 SampledWindow causal draft-length controller
    uint64_t           draft_rng = 0;    // independent RNG for T > 0 draft draws (never touches target `rng`)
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
            if (!explicit_dir) {  // FITQ / FITQ 2.0: resolve checkpoint root dir for tokenizer files
                Qwen4Fitq2Paths fp2;
                Qwen4FitqPaths  fp;
                if (resolve_qwen4_fitq2_paths(probe.root, &fp2).ok()) dir = fp2.dir;
                else if (resolve_qwen4_fitq_paths(probe.root, &fp).ok()) dir = fp.dir;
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
        bool       want_mtp    = mode == SpecMode::Mtp || mode == SpecMode::Cascade;
        // [P25] `--spec dflash-tree` is DFlash2 with the tree verify forced on; plain `--spec dflash` uses it too unless
        // MAGNETO_Q4_DF_TREE_P25=0 (read once).
        const bool want_dflash = mode == SpecMode::DFlash2 || mode == SpecMode::DFlash2Tree;
        tree_on_               = want_dflash && (mode == SpecMode::DFlash2Tree || qwen4_df_tree_p25());
        tree_nodes_            = qwen4_df_tree_nodes_p25();
        // [P27-A] confidence-adaptive verify depth (+ the gated chain2, drafter side) and the compact conditional tree. ALL of P27 is
        // inert while the P25 tree owns the tree verify (explicit MAGNETO_Q4_DF_TREE_P25=1 / `--spec dflash-tree`), so that arm
        // reproduces the P25 baseline (the engine never widens into the P27 chain then either: see p23_r2_ below).
        p27_adapt_      = want_dflash && !tree_on_ && qwen4_df_adapt_k_p27();
        p27_tree_       = want_dflash && !tree_on_ && qwen4_df_tree_p27();
        p27_nodes_      = qwen4_df_tree_nodes_p27();
        p27_tau_trim_   = qwen4_df_adapt_tau_p27();
        p27_tau_split_  = qwen4_df_tree_split_p27();
        p27_tau_alt_    = qwen4_df_tree_alt_p27();
        // [P29-W4] bucket-aware depth (mode >= 1). Mode 2's ADAPT_K / CHAIN2 default-on is already folded into the getters above.
        p29w4_bucket_   = qwen4_df_bucket_p29w4_mode();
        p29w4_tau_low_  = qwen4_df_bucket_tau_low_p29w4();
        p29w4_tau_r2_   = qwen4_df_bucket_tau_r2_p29w4();
        if (const char* sg = std::getenv("MAGNETO_Q4_SPEC_GATE"); sg != nullptr && sg[0] == '0' && sg[1] == '\0') {
            spec_gate_enabled_ = false;
        }
        if (const char* hs = std::getenv("MAGNETO_Q4_HYBRID_SUFFIX"); hs != nullptr && hs[0] == '0' && hs[1] == '\0') {
            hybrid_suffix_enabled_ = false;
        }

        // DFlash2: the drafter `.fitq` header is parsed BEFORE the graph exists (tap layers / count). Works for FITQ
        // targets (no MTP head), EXL3 targets (the drafter is FITQ 6.00bpw / BF16 DFlash2; it only consumes the rank-0
        // BF16 taps + `embed_tokens_rank0` + `project_lm_head_f32`, all format-agnostic) and BF16 / FP8 targets alike.
        // `--spec mtp` on EXL3 uses the checkpoint's built-in `mtp.*` head (graph_->has_mtp()).
        // The drafter source is auto-detected (Phase 12 [12-4]): a `.fitq`, or -- when the draft directory has
        // `*.safetensors` and no `.fitq` -- the BF16 HF checkpoint (`model.safetensors` + `config.json`).
        Qwen4DFlashConfig df_cfg{};
        Qwen4DFlashSource df_src{};
        std::string       df_path;
        if (want_dflash) {
            df_path = cfg_.dflash_model_dir;
            if (df_path.empty()) {
                if (const char* env = std::getenv("MAGNETO_DFLASH_DIR"); env != nullptr && env[0] != '\0') df_path = env;
            }
            if (df_path.empty()) {
                return bad("spec mode 'dflash' needs --dflash-model <file.fitq | dir with one *.fitq | dir with "
                           "model.safetensors + config.json> (or MAGNETO_DFLASH_DIR)");
            }
            Q4E_TRY(parse_qwen4_dflash_config(df_path, &df_cfg, &df_src));
            if (df_cfg.num_taps == 0u || df_cfg.block_size < 2u) return bad("dflash drafter has no taps / block_size < 2");
            pl_mode_           = dflash_pl_bypass_env();
            pl_bypass_enabled_ = pl_mode_ != Qwen4PlBypassMode::Off;
            df_gate_mode_      = dflash_gate_mode_env();
            // [P17-W2] batched DFlash2 cap (c = 2..8) + verify -> ingest -> draft host-trim knob (both A/B opt-outs).
            df_spec_max_batch_ = qwen4_dflash_resolve_spec_max_batch(std::getenv("MAGNETO_Q4_BATCH_DFLASH_P17"),
                                                                     std::getenv("MAGNETO_BATCH_DFLASH_MAX_B"));
            df_w2_opt_         = qwen4_env_flag_default_on(std::getenv("MAGNETO_Q4_DFLASH_W2_OPT"));
            std::fprintf(stderr, "[qwen4_engine] dflash2 spec_max_batch=%u (MAGNETO_Q4_BATCH_DFLASH_P17=0 -> %u) w2_opt=%d\n",
                         df_spec_max_batch_, kDFlashMaxBatch, df_w2_opt_ ? 1 : 0);
        }
        const bool want_suffix = mode == SpecMode::SuffixOnly || mode == SpecMode::Cascade ||
                                 (hybrid_suffix_enabled_ && (want_mtp || want_dflash));
        if (mode == SpecMode::Off) {
            spec_k_ = 0u;
        } else if (want_dflash) {
            // [P19-W4] `qwen4_p19_dflash_spec_k` == the legacy `clamp(min(req, min(15, block_size - 1)), 1, cap)` while chain2 is off
            // (pinned by test_p19_w4_engine.inc). [P19-WIRE] Coordinator: once `p19-dflash-r16` lands the R=16 `chain2` drafter,
            // build with -DMAGNETO_P19_HAVE_CHAIN2 (and -DMAGNETO_P19_CHAIN2_CAP=<its max chained draft depth>, default 15): the
            // verify window then grows past one drafter block (`block_size - 1`) up to min(cap, 15) drafts, behind
            // MAGNETO_Q4_DF_CHAIN2_P19 (default 1, "0" = single block). `qopts.spec_rows` below is already kQ4MaxSpecRows when hybrid.
            const bool     chain2_on  = (Qwen4GraphOptions::from_engine(cfg_).tp == 1u) &&
                                         Qwen4DFlashDrafter::chain2_enabled_p19();
            const uint32_t chain2_cap = chain2_on ? Qwen4DFlashDrafter::effective_max_k(df_cfg.block_size) : 0u;
            spec_k_ = qwen4_p19_dflash_spec_k(cfg_.spec.max_draft_k, df_cfg.block_size, chain2_on, chain2_cap);
        } else if (want_mtp) {
            const uint32_t req = cfg_.spec.max_draft_k == 0u ? kQ4MtpDefaultK : cfg_.spec.max_draft_k;
            spec_k_            = std::clamp<uint32_t>(req, 1u, kQ4MtpMaxK);
        } else {
            spec_k_ = std::clamp<uint32_t>(cfg_.spec.max_draft_k, 1u, kQ4MaxSpecRows);
        }

        // ---- graph options (from_engine only sizes spec rows for Mtp; suffix / cascade / dflash / hybrid need them too) ----
        const bool        use_hybrid = hybrid_suffix_enabled_ && (want_mtp || want_dflash);
        Qwen4GraphOptions qopts      = Qwen4GraphOptions::from_engine(cfg_);
        qopts.model_dir              = probe.root;
        qopts.spec_rows              = use_hybrid ? kQ4MaxSpecRows : spec_k_;
        // [P23-W3] The gated chain keeps spec_k_ (the gate's depth range) at one block and only WIDENS a synchronous proposal past
        // it; its verify window (1 + up to 2 (B - 1) drafts, <= 16 rows) must still fit the graph's spec rows.
        // [P27-A] the P27 chain drives the same gated drafter path: size for whichever chain may run.
        const uint32_t    p23_cap    = want_dflash ? std::max<uint32_t>(Qwen4DFlashDrafter::p23_chained_cap(df_cfg.block_size),
                                                                        Qwen4DFlashDrafter::p27_chained_cap(df_cfg.block_size))
                                                   : 0u;
        qopts.spec_rows              = std::max<uint32_t>(qopts.spec_rows, std::min<uint32_t>(p23_cap, kQ4MaxSpecRows));
        // [P25] a tree verify window holds up to tree_nodes_ rows (<= 16): size the verify records / logits rows for it.
        if (tree_on_) {
            qopts.spec_rows          = std::max<uint32_t>(qopts.spec_rows, std::min<uint32_t>(tree_nodes_ - 1u, kQ4MaxSpecRows));
            qopts.tree_prewarm_nodes = cfg_.use_hip_graphs ? std::min<uint32_t>(tree_nodes_, kQ4GraphMaxRows) : 0u;
        } else if (p27_tree_) {
            // [P27-A] the compact tree ALWAYS has exactly p27_nodes_ nodes: that single shape is the one prewarm_graphs captures, so
            // every P27 tree step replays a warmed graph (a window that cannot be filled to p27_nodes_ verifies linearly instead).
            qopts.spec_rows          = qwen4_p27_spec_rows(qopts.spec_rows, 0u, p27_nodes_);
            qopts.tree_prewarm_nodes = cfg_.use_hip_graphs ? std::min<uint32_t>(p27_nodes_, kQ4GraphMaxRows) : 0u;
        }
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
            // from free VRAM: leave room for it (on-disk weight size ~= VRAM size for both FITQ and BF16 safetensors).
            qopts.vram_reserve_bytes += df_src.weights_bytes + (768ULL << 20);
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
            dopt.max_k     = std::max<uint32_t>(spec_k_, p23_cap);  // [P23-W3] the drafter must accept widened proposals
            Q4E_TRY(Qwen4DFlashDrafter::create(*graph_, dopt, &dflash_));
            df_path_ = df_path;
            // [P25] top-16 table rides the proposal's single synchronize. [P27-A] it is also P27's confidence source (adaptive
            // depth, compact tree, the host Round-2 decision of the P27 chain): two small async D2H, no extra synchronize.
            p27_tab_ = p27_adapt_ || p27_tree_ || (dflash_->chain2_p27_active() && !tree_on_);
            dflash_->set_tree_table_p25(tree_on_ || p27_tab_);
            std::fprintf(stderr, "[qwen4_engine] p25 dflash-tree=%d nodes=%u (MAGNETO_Q4_DF_TREE_P25 / _NODES_P25)\n",
                         tree_on_ ? 1 : 0, tree_nodes_);
            std::fprintf(stderr,
                         "[qwen4_engine] p27 adapt_k=%d (tau_trim=%.2f min=%u) chain2=%d (tau=%.2f, tp=%u) tree=%d (nodes=%u "
                         "split=%.2f alt=%.2f prewarm=%u) (MAGNETO_Q4_DF_ADAPT_K_P27 / _CHAIN2_P27 / _TREE_P27)\n",
                         p27_adapt_ ? 1 : 0, static_cast<double>(p27_tau_trim_), kQ4P27MinDepth,
                         (dflash_->chain2_p27_active() && !tree_on_) ? 1 : 0, static_cast<double>(qwen4_df_chain2_tau_p27()), tp,
                         p27_tree_ ? 1 : 0, p27_nodes_, static_cast<double>(p27_tau_split_),
                         static_cast<double>(p27_tau_alt_), qopts.tree_prewarm_nodes);
            std::fprintf(stderr,
                         "[qwen4_engine] p29w4 bucket=%d (%s; tau_low=%.2f tau_r2=%.2f fast<=%u base=%u) -> adapt_k=%d chain2=%d "
                         "(MAGNETO_Q4_DF_BUCKET_P29W4 / _TAU_LOW_P29W4 / _TAU_R2_P29W4; bucket=2 defaults ADAPT_K/CHAIN2_P27 on "
                         "and CHAIN2_TAU_P27 to 0.80, an explicit MAGNETO_Q4_DF_ADAPT_K_P27=0 / CHAIN2_P27=0 wins)\n",
                         p29w4_bucket_,
                         p29w4_bucket_ >= 1 ? "bucket depth, tau_trim unused" : "legacy trim",
                         static_cast<double>(p29w4_tau_low_), static_cast<double>(p29w4_tau_r2_), kQ4P29W4FastBucketMax,
                         kQ4P29W4BaseBucket, p27_adapt_ ? 1 : 0, (dflash_->chain2_p27_active() && !tree_on_) ? 1 : 0);
            // [P23-W3] resolved once (the drafter decided TP / output_multiplier eligibility at create).
            // [P27-A] a P27-driven chain is never widened into while the P25 tree is on (that arm stays the P25 baseline).
            p23_r2_       = dflash_->chain2_p23_active() && !(tree_on_ && dflash_->chain2_p27_active());
            p23_k1_       = dflash_->single_round_depth();
            p23_r2_cap_   = dflash_->chained_max_k();
            p23_min_full_ = qwen4_spec_chain2_minfull_p23();
            p23_bypass_   = qwen4_spec_hyb_p23() && !pl_bypass_enabled_;
            p23_tail_     = qwen4_spec_hyb_p23();
            std::fprintf(stderr,
                         "[qwen4_engine] p23 spec boost=%d chain2_conf=%d (k1=%u cap=%u tau=%.2f min_full=%.2f) hyb=%d "
                         "(bypass=%d tail=%d min_match=%u)\n",
                         qwen4_spec_boost_p23() ? 1 : 0, p23_r2_ ? 1 : 0, p23_k1_, p23_r2_cap_,
                         static_cast<double>(qwen4_spec_chain2_tau_p23()), static_cast<double>(p23_min_full_),
                         qwen4_spec_hyb_p23() ? 1 : 0, p23_bypass_ ? 1 : 0, p23_tail_ ? 1 : 0, kQ4P23MinMatch);
            // [P32] audit line: the tree / bucket / TP == 2 sharded-body state of this drafter tier (FITQ Q4_0 / Q8_0, EXL3, BF16).
            // Nothing in the P25 / P27 tree or the P29W4 bucket path is tier-specific (they read only the drafter top-16 table and
            // graph_->tree_verify_supported, which is layer-layout based), so T = 0 parity is by construction: the target verifies
            // every draft; the F32-AR drafter body only changes WHICH drafts are proposed.
            std::fprintf(stderr,
                         "[qwen4_engine] p32 draft tier=%s tp=%u tp2_body=%d f32_ar=%d (MAGNETO_Q4_DF_TP2_F32_AR_P32) tree_p27=%d "
                         "tree_p25=%d bucket=%d\n",
                         dflash_->weights_tier(), tp, dflash_->tp2_body_ready() ? 1 : 0, dflash_->tp2_f32_ar_p32() ? 1 : 0,
                         p27_tree_ ? 1 : 0, tree_on_ ? 1 : 0, p29w4_bucket_);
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
        if (p27_tree_ && !graph_->tree_verify_supported(0u, p27_nodes_)) {
            std::fprintf(stderr, "[qwen4_engine] p27 tree: the graph cannot run %u-node tree verifies (needs all-GQA+QSA full "
                                 "layers and spec_rows >= %u): every step stays linear\n",
                         p27_nodes_, p27_nodes_ - 1u);
        }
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
        // [P19-W4] Tail suffix extension of a neural draft (DFlash2 / MTP). Pruned opt-in (0 default, "1" enables).
        hybrid_ext_p19_ = (mtp_ != nullptr || dflash_ != nullptr) && qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_HYBRID_EXT_P19"));
        // [P23-W3] the explicit P19 opt-in keeps its ungated behaviour; the P23 gate only applies when it is off.
        p23_tail_ = p23_tail_ && dflash_ != nullptr && !hybrid_ext_p19_;
        // [P28] agreeing prompt-copy + tail hybrid / copy_hold (B == 1 DFlash2 groups only; needs the per-slot history).
        p28_copy_   = dflash_ != nullptr && mtp_ == nullptr && qwen4_df_copy_hyb_p28_enabled();
        p28_window_ = qwen4_df_copy_window_p28();
        p29_gate_      = dflash_ != nullptr && qwen4_df_gate_p29_enabled();
        p29_adapt_cut_ = qwen4_df_adapt_cut_p29_mode();
        p29_copy_hyb_  = qwen4_df_copy_hyb_p29_mode();
        p29_pipe_      = dflash_ != nullptr ? qwen4_df_pipe_p29_mode() : 0;
        if (dflash_ != nullptr) {
            std::fprintf(stderr,
                         "[qwen4_engine] p28 copy_hyb=%d (min_match=%u window=%zu hold engage=%u keep=%u) spin_sync_us=%u "
                         "| p29 gate=%d adapt_cut=%d copy_hyb=%d pipe=%d\n",
                         p28_copy_ ? 1 : 0, kQ4P28MinMatch, p28_window_, kQ4P28HoldEngage, kQ4P28HoldKeep,
                         qwen4_df_spin_sync_us_p28(), p29_gate_ ? 1 : 0, p29_adapt_cut_, p29_copy_hyb_, p29_pipe_);
        }
        if (hybrid_ext_p19_ || p23_bypass_ || p23_tail_ || p28_copy_) {
            // Per-slot history reserved ONCE here (prompt + generation <= max_model_len + the anchor), so admission never allocates.
            for (Seq& sq : seqs_) sq.pl_hist.reserve(size_t(cfg_.max_model_len) + 1u);
        }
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
        server_info_.weight_tier        = graph_->config().is_exl3    ? "exl3"
                                          : graph_->config().is_fitq2 ? "fitq2"
                                          : graph_->config().is_fitq  ? "fitq"
                                                                      : (graph_->config().fp8_block != 0u ? "fp8" : "bf16");
        server_info_.draft_tier         = mtp_ ? (graph_->config().is_exl3 ? "exl3" : "bf16")
                                               : (dflash_ ? dflash_->weights_tier() : "");  // "fitq" | "bf16" (safetensors)
        server_info_.dflash_model       = df_path_;
        server_info_.kv_dtype           = graph_->state_pool().config().kv_wht_q4 ? "wht_q4"
                                          : graph_->state_pool().config().kv_q8   ? "q8"
                                          : graph_->state_pool().config().kv_fp8  ? "fp8_e4m3"
                                                                                  : "bf16";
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
            bh.update(server_info_.kv_dtype.data(), server_info_.kv_dtype.size());
            bh.update_u32(graph_->state_pool().config().page_tokens);
            bh.update_u32(mtp_ != nullptr ? 1u : 0u);
            bh.update_u32(dflash_ != nullptr ? 1u : 0u);
            bh.update(df_path_.data(), df_path_.size());
            // A BF16 safetensors drafter produces a different draft KV than a FITQ one at the same path (a directory
            // whose `.fitq` was removed). FITQ fingerprints stay byte-identical to before (nothing extra is hashed).
            if (dflash_ && dflash_->weights_bf16()) {
                static constexpr char kDfBf16[] = "DF_BF16_ST";
                bh.update(kDfBf16, sizeof(kDfBf16) - 1u);
                // Load-time Q8_0 g32 quantization changes the draft KV again (MAGNETO_Q4_DFLASH_Q8=0 keeps BF16).
                if (dflash_->weights_q8()) {
                    static constexpr char kDfQ8[] = "DF_Q8_0G32";
                    bh.update(kDfQ8, sizeof(kDfQ8) - 1u);
                }
            } else if (dflash_ && dflash_->weights_q8()) {
                // Requantized `.fitq` drafter (MAGNETO_Q4_DFLASH_FITQ_Q4=1/2); mode=0 stays byte-identical.
                if (dflash_->weights_q4()) {
                    static constexpr char kDfFitqQ4[] = "DF_FITQ_Q4_0G32";
                    bh.update(kDfFitqQ4, sizeof(kDfFitqQ4) - 1u);
                } else {
                    static constexpr char kDfFitqQ8[] = "DF_FITQ_Q8_0G32";
                    bh.update(kDfFitqQ8, sizeof(kDfFitqQ8) - 1u);
                }
            }
            bh.update_u32(static_cast<uint32_t>(graph_->config().ple_eos()));

            Q4PrefixCacheConfig pcfg;
            pcfg.ram_max_bytes    = std::min<uint64_t>(8ULL << 30, cfg_.ram_cache_max_bytes);
            pcfg.ssd_dir          = cfg_.ssd_cache_dir;
            pcfg.ssd_max_bytes    = cfg_.ssd_cache_max_bytes;
            pcfg.stage_bytes      = 8ULL << 20;
            pcfg.build_fp         = bh.finalize();
            pcfg.tp               = tp;
            // MAGNETO_Q4_MIN_CACHE_TOKENS (default 512, 0 = off): short chats re-prefill faster than they snapshot.
            // `kMinPrefixCaptureTokens` remains the engine's floor below that.
            pcfg.min_unpinned_tokens = q4_parse_min_cache_tokens(std::getenv("MAGNETO_Q4_MIN_CACHE_TOKENS"));
            std::vector<HipDevice*> pdevs;
            pdevs.reserve(tp);
            for (uint32_t r = 0; r < tp; ++r) pdevs.push_back(devices_[r].get());
            Q4E_TRY(Qwen4PrefixCache::create(pcfg, std::span<HipDevice* const>(pdevs.data(), pdevs.size()),
                                             &prefix_cache_));
            server_info_.ssd_cache_on = prefix_cache_->ssd_enabled();
        }

        {
            const uint32_t init_v = graph_->config().vocab_size;
            sampled_logits_buf_.reserve(init_v);
            target_dist_scratch_.reserve(init_v);
            target_dist_out_.entries.reserve(init_v);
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

        // Opt-in diagnostics (`MAGNETO_Q4_GRAPH_STATS=1`): why were sub-batches eager, and how the DFlash2 drafter ran.
        if (const char* gs = std::getenv("MAGNETO_Q4_GRAPH_STATS"); gs != nullptr && gs[0] == '1' && graph_) {
            const Qwen4GraphMetrics gm = graph_->metrics();
            std::fprintf(stderr,
                         "[qwen4_graph_stats] target: graph=%llu eager=%llu (ineligible=%llu warmup=%llu disabled=%llu) "
                         "captures=%llu capture_failures=%llu\n",
                         (unsigned long long)gm.steps_graph, (unsigned long long)gm.steps_eager,
                         (unsigned long long)gm.steps_eager_ineligible, (unsigned long long)gm.steps_eager_warmup,
                         (unsigned long long)gm.steps_eager_disabled, (unsigned long long)gm.graph_captures,
                         (unsigned long long)gm.graph_capture_failures);
            if (dflash_) {
                const Qwen4DFlashStats& ds = dflash_->stats();
                std::fprintf(stderr,
                             "[qwen4_graph_stats] dflash: proposals=%llu block_graph=%llu block_eager=%llu captures=%llu "
                             "capture_failures=%llu ingests=%llu ingest_graph=%llu ingest_eager=%llu ingest_captures=%llu\n",
                             (unsigned long long)ds.proposals, (unsigned long long)ds.block_graph_launches,
                             (unsigned long long)ds.block_eager_runs, (unsigned long long)ds.block_graph_captures,
                             (unsigned long long)ds.block_graph_capture_failures, (unsigned long long)ds.ingests,
                             (unsigned long long)ds.ingest_graph_launches, (unsigned long long)ds.ingest_eager_runs,
                             (unsigned long long)ds.ingest_graph_captures);
                std::fprintf(stderr,
                             "[qwen4_graph_stats] dflash: weights=%s pl_bypass=%s pl_skipped_proposals=%llu pl_tokens=%llu "
                             "pl_accepted=%llu pl_cooldowns=%llu step_h2d_folded=%llu\n",
                             dflash_->weights_tier(), qwen4_pl_bypass_mode_name(pl_mode_),
                             (unsigned long long)ds.pl_bypass_proposals, (unsigned long long)ds.pl_bypass_tokens,
                             (unsigned long long)ds.pl_bypass_accepted, (unsigned long long)pl_cooldowns_,
                             (unsigned long long)ds.step_uploads_folded);
                std::fprintf(stderr,
                             "[qwen4_graph_stats] dflash p23: chain2_conf=%d widened=%llu r2_attempts=%llu r2_runs=%llu "
                             "r2_tokens=%llu skip_short=%llu skip_lowconf=%llu skip_prep=%llu r2_drafts=%llu r2_proposed=%llu "
                             "r2_accepted=%llu | bypass=%d hits=%llu cooldowns=%llu | tail=%d\n",
                             p23_r2_ ? 1 : 0, (unsigned long long)p23_widened_, (unsigned long long)ds.p23_r2_attempts,
                             (unsigned long long)ds.p23_r2_runs, (unsigned long long)ds.p23_r2_tokens,
                             (unsigned long long)ds.p23_r2_skip_short, (unsigned long long)ds.p23_r2_skip_lowconf,
                             (unsigned long long)ds.p23_r2_skip_prep, (unsigned long long)p23_r2_drafts_,
                             (unsigned long long)p23_r2_proposed_, (unsigned long long)p23_r2_accepted_, p23_bypass_ ? 1 : 0,
                             (unsigned long long)p23_bypass_hits_, (unsigned long long)p23_cooldowns_, p23_tail_ ? 1 : 0);
                const Qwen4GraphMetrics gm = graph_->metrics();
                std::fprintf(stderr,
                             "[qwen4_graph_stats] dflash p25: tree=%d nodes=%u steps=%llu accepted=%llu branch_wins=%llu "
                             "graph_tree_steps=%llu commits=%llu compactions=%llu\n",
                             tree_on_ ? 1 : 0, tree_nodes_, (unsigned long long)tree_steps_,
                             (unsigned long long)tree_accepted_, (unsigned long long)tree_branch_wins_,
                             (unsigned long long)gm.tree_steps, (unsigned long long)gm.tree_commits,
                             (unsigned long long)gm.tree_compactions);
                std::fprintf(stderr,
                             "[qwen4_graph_stats] dflash p27: adapt=%d trim_steps=%llu rows_saved=%llu | chain2=%d host_decisions=%llu "
                             "skip_notable=%llu r2_tab_rows=%llu | tree=%d nodes=%u steps=%llu alts=%llu accepted=%llu "
                             "branch_wins=%llu\n",
                             p27_adapt_ ? 1 : 0, (unsigned long long)p27_trim_steps_, (unsigned long long)p27_rows_saved_,
                             (dflash_->chain2_p27_active() && p23_r2_) ? 1 : 0, (unsigned long long)ds.p27_r2_host,
                             (unsigned long long)ds.p27_r2_skip_notable, (unsigned long long)ds.p27_r2_tab_rows,
                             p27_tree_ ? 1 : 0, p27_nodes_, (unsigned long long)p27_tree_steps_,
                             (unsigned long long)p27_tree_alts_, (unsigned long long)p27_tree_accepted_,
                             (unsigned long long)p27_tree_branch_wins_);
                std::fprintf(stderr,
                             "[qwen4_graph_stats] dflash p28: copy_hyb=%d whole=%llu hold=%llu tail=%llu rows=%llu "
                             "accepted=%llu hold_drops=%llu\n",
                             p28_copy_ ? 1 : 0, (unsigned long long)p28_whole_steps_, (unsigned long long)p28_hold_steps_,
                             (unsigned long long)p28_tail_steps_, (unsigned long long)p28_rows_,
                             (unsigned long long)p28_accepted_, (unsigned long long)p28_hold_drops_);
                print_dflash_gate_stats();
            }
        }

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
        Q4E_TRY(qwen4_validate_prompt_tokens(req.prompt_tokens, graph_->config().vocab_size, cfg_.max_model_len,
                                             /*allow_exact_max_len=*/false, "qwen4_engine"));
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
        if (out == nullptr) return bad("eval_prompt_logprobs: invalid args");
        Q4E_TRY(qwen4_validate_prompt_tokens(prompt_tokens, graph_->config().vocab_size, cfg_.max_model_len,
                                             /*allow_exact_max_len=*/true, "qwen4_engine"));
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

    armature::RuntimeAbFlags runtime_ab_flags() const override {
        armature::RuntimeAbFlags f;
        f.spec_enabled        = runtime_spec_.load(std::memory_order_relaxed);
        f.head_screen_enabled = graph_ ? graph_->head_screen_enabled() : true;
        f.cut_override        = cut_override_.load(std::memory_order_relaxed);
        return f;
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
        bool                                       pl_bypass = false;  // GPU proposal skipped: strict 4-gram lookup hit
        uint32_t                                   pl_ok = 0;      // leading drafts identical to the lookup's own draft
        uint32_t                                   pl_n = 0;       // [P15-W3] tokens the lookup itself proposed
        bool                                       tail_ext = false;  // [P19-W4] draft = neural prefix + tail prompt-lookup extension
        uint32_t                                   tail_from = 0;  // [P19-W4] draft tokens [0, tail_from) are neural; the rest is extension
        // Extension tokens that survive any later truncation of `m` (verify budget / KV capacity cut the END of the draft).
        uint32_t tail_tokens() const noexcept { return tail_ext && m > tail_from ? m - tail_from : 0u; }
        bool                                       trimmed = false;  // [P18-W3] verify depth trimmed below the proposed depth
        bool                                       r2_ext = false;   // [P23-W3] DFlash2 draft deeper than the gate depth (Round 2 ran)
        bool                                       p23_bypass = false;  // [P23-W3] the pl_bypass came from the P23 high-precision gate
        bool                                       df_full = false;  // [P23-W3] the drafter returned every requested token (n == k)
        bool                                       eff_ready = false;  // [P18-W3] `eff` already computed (deferred-proposal overlap)
        // [P25] tree verify: tok[0 .. 1 + m) are the tree nodes (anchor, chain d_0 .. d_{chain_m - 1}, alternatives); m = nodes - 1.
        bool                                       tree = false;
        uint32_t                                   chain_m = 0;    // chain drafts inside the tree (the DFlash2 proposal depth)
        Qwen4TreeSpec                              tree_spec{};
        // [P27-A] the window was shaped by P27: a confidence-trimmed linear chain / a compact conditional tree (p27_tree stays set
        // if a budget truncation later turns the tree back into its linear chain).
        bool                                       p27_trim = false;
        bool                                       p27_tree = false;
        // [P28] the window is a prompt copy: Whole (agreeing copy replaced DFlash2's draft), Hold (copy_hold bypass, no GPU
        // proposal) or Tail (DFlash2's draft + copy rows from `tail_from`). `p28_anchor_miss`: the copy lookup at the anchor
        // already missed this step (the whole-copy check reuses that verdict instead of rescanning).
        Qwen4P28Kind                               p28 = Qwen4P28Kind::None;
        bool                                       p28_anchor_miss = false;
        uint32_t                                   acc = 0;        // drafts accepted by the verify of this step (<= m)
        uint32_t                                   acc_chain = 0;  // [P27-A] ... of them on the drafter's chain (== acc but on a P27 branch win)
        uint32_t                                   L = 0;  // anchor position (== seq_len before the step)
        uint32_t                                   tok_off = 0;  // first token row inside the forward
        uint32_t                                   row0 = std::numeric_limits<uint32_t>::max();
        std::optional<SamplingParams>              eff;     // min_tokens stop-token mask
        bool                                       sampled_spec  = false;  // T > 0 SampledWindow speculative verify
        bool                                       sampled_keyed = false;  // coupled keyed Gumbel-Max (COMPARE-ONLY, NEVER spec_reject_step!)
        std::array<Qwen4SparseDist16, kQ4MaxVerifyRows> sampled_q{};      // sharpened draft distributions q_0..q_{m-1}
        Clock::time_point                          sampled_t0{};          // step timing start for SampledWindow cost EMA
    };
    struct RowSpec {
        const SamplingParams* p;
        uint64_t*             rng;
        bool                  skip     = false;  // sampled_spec rows verified via rejection or keyed Gumbel-Max
        uint64_t              seq_seed = 0;      // resolved request seed for keyed Gumbel-Max sampling
        uint64_t              pos      = 0;      // logical token position for keyed Gumbel-Max sampling
    };

    uint32_t prefill_chunk() const noexcept {
        if (cfg_.prefill_chunk == 2048u) return std::max<uint32_t>(1u, graph_->max_tokens());
        return std::max<uint32_t>(1u, std::min<uint32_t>(cfg_.prefill_chunk, graph_->max_tokens()));
    }

    static bool is_eos(int32_t t) noexcept { return t == kTokImEnd || t == kTokEndOfText; }

    // `s = Seq{}` that keeps the slot's `pl_hist` allocation ([P19-W4]: reserved once in init(), so admission / the tail extension
    // never allocate while serving). The history is emptied; every other field is value-initialized as before.
    static void reset_seq_keep_hist(Seq& s) {
        std::vector<int32_t> hist = std::move(s.pl_hist);
        s                         = Seq{};
        hist.clear();
        s.pl_hist = std::move(hist);
    }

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

        // [P17-W2] DFlash2 speculates up to `df_spec_max_batch_` concurrent requests (default 8; MAGNETO_Q4_BATCH_DFLASH_P17=0
        // restores the pre-P17 cap kDFlashMaxBatch). Verify groups stay <= kDFlashGroupMax (4) sequences, so every verify
        // forward keeps `qwen4_dense_rows_exact` (num_seqs <= 4) == the plain decode numerics: T = 0 parity at c = 1..8.
        uint32_t spec_max_batch() const noexcept {
            return (dflash_ != nullptr && mtp_ == nullptr) ? df_spec_max_batch_ : kMtpMaxBatch;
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
        reset_seq_keep_hist(s);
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
        if (p29_pf_meta_.valid && p29_pf_meta_.slot == slot) drain_p29_prefetch();
        if (dflash_) dflash_->reset_slot_index(slot);
    }

    void fail_seq(Seq& s, const Status& st) { finish_seq(s, FinishReason::Error, nullptr, 0u, st.message); }

    // Stop / length rule for the `gen`-th generated token `t` (1-based). The ONE definition shared by `deliver` and the
    // [P18-W3] early-ingest prediction `will_finish`, so the two can never disagree.
    FinishReason finish_reason_of(const Seq& s, int32_t t, uint32_t gen) const {
        const SamplingParams& sp   = s.req.sampling;
        bool                  stop = false;
        if (!sp.ignore_eos && qwen4_stop_allowed(gen, sp.min_tokens)) {
            stop = is_eos(t) || std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end();
        }
        if (stop) return FinishReason::Stop;
        if (gen >= sp.max_tokens || s.m.prompt_tokens + gen >= cfg_.max_model_len) return FinishReason::Length;
        return FinishReason::None;
    }

    // True iff `deliver(s, toks, n)` would finish the request (pure: no state touched).
    bool will_finish(const Seq& s, const int32_t* toks, uint32_t n) const {
        for (uint32_t i = 0; i < n; ++i) {
            if (finish_reason_of(s, toks[i], s.completion + 1u + i) != FinishReason::None) return true;
        }
        return false;
    }

    // Applies stop / length rules to freshly sampled tokens, streams them, and ingests them into the suffix
    // automaton. Returns true when the request finished (slot released, terminal event delivered).
    bool deliver(Seq& s, const int32_t* toks, uint32_t n) {
        std::vector<int32_t> used;
        used.reserve(n);
        FinishReason fin = FinishReason::None;
        for (uint32_t i = 0; i < n && fin == FinishReason::None; ++i) {
            const int32_t  t   = toks[i];
            const uint32_t gen = ++s.completion;
            used.push_back(t);
            s.gen_tokens.push_back(t);
            s.rare_ema.observe(t);
            if (s.pl_on) s.pl_hist.push_back(t);  // capacity reserved at admission (no reallocation while serving)
            s.anchor = t;
            fin = finish_reason_of(s, t, gen);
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
        for (auto& j : jobs) j->done.set_value(Status::Err(ErrorCode::BackendError, why));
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
        reset_seq_keep_hist(s);
        s.active          = true;
        s.slot            = slot;
        s.order           = next_order_++;
        s.req             = std::move(p.req);
        s.cb              = std::move(p.cb);
        s.phase           = Seq::Phase::Prefill;
        s.m.prompt_tokens = P;
        s.t_admit         = Clock::now();
        s.seq_seed        = armature::resolve_request_seed(s.req.sampling, s.req.request_id);
        s.rng             = s.seq_seed;
        const bool     spec   = runtime_spec_.load(std::memory_order_relaxed);
        const bool     greedy = !(s.req.sampling.temperature > 0.0f);
        const uint32_t smax   = spec_max_batch();
        s.draft_rng           = armature::splitmix64_mix(s.seq_seed ^ 0x85EBCA6BULL);
        s.rare_ema.reset();
        s.sampled_win.reset();
        s.use_mtp             = qwen4_request_spec_allowed(spec, mtp_ != nullptr, greedy, admit_demand_, smax);
        s.use_suffix          = qwen4_request_spec_allowed(spec, !suffix_.empty(), greedy, admit_demand_, smax);
        // DFlash2 drafts for greedy requests at low load, AND for T > 0 requests when SampledWindow is enabled.
        const bool     df_temp_ok = greedy || (qwen4_sampled_window_enabled() && s.req.sampling.logit_bias.empty());
        s.use_dflash          = qwen4_request_spec_allowed(spec, dflash_ != nullptr, df_temp_ok, admit_demand_, smax);
        if (mtp_) mtp_->rollback_slot(slot, 0u);
        if (p29_pf_meta_.valid && p29_pf_meta_.slot == slot) drain_p29_prefetch();
        if (dflash_) dflash_->reset_slot_index(slot);
        if (s.use_dflash && qwen4_dflash_gate_p29_applies(p29_gate_, 1u, df_gate_mode_)) {
            qwen4_dflash_gate_on_new_request(df_gate_[1]);
        }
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
        // [P19-W4] the same accepted-token history also feeds the tail extension of a neural draft (DFlash2 or MTP); the strict-4-gram /
        // adaptive bypass lookups themselves stay gated on `pl_bypass_enabled_` (draft()).
        // [P23-W3] ... and the high-precision bypass / gated tail extension of DFlash2 requests.
        // [P28] ... and the agreeing prompt-copy / copy tail / copy_hold of DFlash2 requests.
        if (((pl_bypass_enabled_ && s.use_dflash) || (hybrid_ext_p19_ && (s.use_dflash || s.use_mtp)) ||
             ((p23_bypass_ || p23_tail_ || p28_copy_) && s.use_dflash)) &&
            P > 0u) {
            // History of the strict 4-gram prompt-lookup bypass: the prompt now, every delivered token in deliver().
            // deliver() never emits more than min(max_tokens, max_model_len - P) tokens, so this reserve is final.
            const uint64_t room = cfg_.max_model_len > P ? uint64_t(cfg_.max_model_len) - P : 0u;
            s.pl_hist.reserve(size_t(P) + size_t(std::min<uint64_t>(s.req.sampling.max_tokens, room)) + 1u);
            s.pl_hist.assign(s.req.prompt_tokens.begin(), s.req.prompt_tokens.end());
            s.pl_on = true;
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
        if (sp.ignore_eos || qwen4_stop_allowed(s.completion + 1u, sp.min_tokens)) return;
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
        for (const RowSpec& r : rowspec_) any_plain = any_plain || (!r.skip && is_plain_greedy(*r.p));
        if (any_plain) Q4E_TRY(graph_->greedy(std::span<int32_t>(sampled_.data(), n)));
        const bool     keyed = qwen4_spec_gumbel_keyed_enabled();
        const uint32_t V     = graph_->config().vocab_size;
        for (size_t r = 0; r < n; ++r) {
            if (rowspec_[r].skip || is_plain_greedy(*rowspec_[r].p)) continue;
            if (keyed && rowspec_[r].p->temperature > 0.0f) {
                if (sampled_logits_buf_.size() != V) sampled_logits_buf_.resize(V);
                Q4E_TRY(graph_->logits_row(uint32_t(r), sampled_logits_buf_));
                sampled_[r] = qwen4_sample_row_keyed(sampled_logits_buf_, *rowspec_[r].p, rowspec_[r].seq_seed,
                                                     rowspec_[r].pos, target_dist_scratch_, target_dist_out_);
            } else {
                Q4E_TRY(graph_->sample_row(uint32_t(r), *rowspec_[r].p, rowspec_[r].rng, &sampled_[r]));
            }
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

    // Drains any pending P29 prefetched DFlash2 proposal so the drafter queue stays clean before slot reset / new enqueue.
    void drain_p29_prefetch() {
        if (!p29_pf_meta_.valid || !dflash_) {
            p29_pf_meta_.clear();
            return;
        }
        Qwen4DFlashDraft dummy{};
        (void)dflash_->propose_collect(std::span<const Qwen4DFlashDrafter::ProposeTicket>(&p29_pf_tk_, 1u),
                                       std::span<Qwen4DFlashDraft>(&dummy, 1u));
        p29_pf_meta_.clear();
        p29_pf_tk_ = {};
    }

    float compute_dflash_cut(const Seq& s, uint32_t k) const noexcept {
        float cut = cfg_.spec.fixed_cut;
        if (cfg_.spec.adaptive_cut && dflash_adaptive_cut_enabled()) {
            // 0.05-step rounding keeps the DFlash2 full-proposal graph keys bounded ({0.00, 0.10, 0.15, 0.20, 0.30}).
            if (dflash_adaptive_cut_mode() == 2) {
                cut = qwen4_dflash_adaptive_cut_v2(k, dflash_acc_ema_);
            } else {
                const double ema = qwen4_p29_adapt_ema(p29_adapt_cut_, dflash_acc_ema_, s.p29_acc);
                cut = qwen4_dflash_adaptive_cut_p29(k, ema, p29_adapt_cut_);
            }
            cut = float(std::lround(std::clamp(cut, 0.0f, 1.0f) * 20.0f)) * 0.05f;
        } else if (cfg_.spec.adaptive_cut) {
            cut = 0.30f;
        }
        if (const float c = dflash_conf_cut_env(); c >= 0.0f) cut = c;
        if (const float o = cut_override_.load(std::memory_order_relaxed); o >= 0.0f) cut = o;
        return cut;
    }

    // Non-fatal DFlash2 failure (or a missed ingest = hole in the draft KV): stop drafting for this request.
    void dflash_failed(Seq& s) {
        s.use_dflash = false;
        if (p29_pf_meta_.valid && p29_pf_meta_.slot == s.slot) drain_p29_prefetch();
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
                rowspec_.push_back(RowSpec{items_[pi].eff ? &*items_[pi].eff : &s.req.sampling, &s.rng, false,
                                           s.seq_seed, static_cast<uint64_t>(s.req.prompt_tokens.size())});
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
        if (!sp.ignore_eos && !qwen4_stop_allowed(s.completion + 1u, sp.min_tokens)) return;  // stop-token masking active
        const uint32_t remaining = sp.max_tokens > s.completion ? sp.max_tokens - s.completion : 0u;
        const uint32_t room      = cfg_.max_model_len > it.L + 1u ? cfg_.max_model_len - it.L - 1u : 0u;
        const uint32_t max_rem   = std::min<uint32_t>(remaining > 0u ? remaining - 1u : 0u, room);
        const uint32_t m_cap     = std::min(spec_k_, max_rem);
        const uint32_t h_cap     = std::min<uint32_t>(hybrid_suffix_enabled_ ? kQ4MaxSpecRows : spec_k_, max_rem);
        if (h_cap == 0u) return;
        it.hybrid_cap = h_cap;

        // T > 0 SampledWindow speculative drafting via DFlash-2 (keyed Gumbel-Max when MAGNETO_SPEC_GUMBEL_KEYED=1,
        // else exact rejection verification in step_decode).
        if (sp.temperature > 0.0f) {
            if (!(s.use_dflash && qwen4_sampled_window_enabled() && sp.logit_bias.empty() && m_cap > 0u)) return;
            if (dflash_->kv_len(s.slot) < it.L) {
                dflash_failed(s);
                return;
            }
            drain_p29_prefetch();
            dflash_->set_short_vocab(!s.rare_ema.needs_full_vocab());
            it.sampled_t0 = Clock::now();
            const uint32_t k_req = std::min<uint32_t>(m_cap, dflash_->config().block_size - 1u);
            const uint32_t vocab = graph_->config().vocab_size;

            if (qwen4_spec_gumbel_keyed_enabled()) {
                Qwen4DFlashDraft draft{};
                if (!dflash_->propose_gumbel_keyed(s.slot, s.anchor, it.L, k_req, sp.temperature, s.seq_seed,
                                                   sp.ignore_eos, &draft)
                         .ok()) {
                    dflash_failed(s);
                    return;
                }
                s.sampled_win.start(draft.num_draft);
                uint32_t n_sw = 0u;
                for (uint32_t j = 0u; j < draft.num_draft; ++j) {
                    const int32_t tok = draft.ids[j];
                    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) break;
                    if (!s.sampled_win.draw(draft.probs[j])) break;
                    it.tok[1u + n_sw] = tok;
                    ++n_sw;
                }
                it.m             = n_sw;
                it.dflash_m      = n_sw;
                it.dflash_ok     = n_sw;
                it.sampled_spec  = true;
                it.sampled_keyed = true;
                return;
            }

            Qwen4DFlashDraft cands{};
            if (!dflash_->propose_sampled_cands(s.slot, s.anchor, it.L, k_req, &cands).ok()) {
                dflash_failed(s);
                return;
            }
            const float sc = dflash_->config().softcap > 0.0f ? dflash_->config().softcap : 0.0f;
            s.sampled_win.start(cands.cand_rows);
            uint32_t n_sw = 0u;
            for (uint32_t j = 0u; j < cands.cand_rows; ++j) {
                const int32_t* row_ids = cands.cand_ids.data() + size_t(j) * Qwen4SparseDist16::kCap;
                const float*   row_lgs = cands.cand_logits.data() + size_t(j) * Qwen4SparseDist16::kCap;
                const float    p_max   = qwen4_untempered_max_prob(row_ids, row_lgs, Qwen4SparseDist16::kCap, sc, vocab);
                if (!s.sampled_win.draw(p_max)) break;
                const Qwen4SparseDist16 q = qwen4_build_sharpened_nucleus(
                    row_ids, row_lgs, Qwen4SparseDist16::kCap, sp.temperature, sp.top_p, sp.top_k, sp.min_p, sc, vocab);
                if (q.count == 0u) break;
                const int32_t tok = q.sample(&s.draft_rng);
                if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) break;
                it.tok[1u + n_sw]   = tok;
                it.sampled_q[n_sw]  = q;
                ++n_sw;
            }
            it.m             = n_sw;
            it.dflash_m      = n_sw;
            it.dflash_ok     = n_sw;
            it.sampled_spec  = true;
            it.sampled_keyed = false;
            return;
        }

        std::array<int32_t, kMaxDraftTokens> buf{};
        uint32_t                             n = 0;
        bool                                 suffix = false;
        if (s.use_dflash) {
            dflash_->set_short_vocab(!s.rare_ema.needs_full_vocab());
            // Synchronous per-slot block proposal (greedy; requests with T > 0 never get use_dflash). Needs every
            // position < L ingested (no hole), which dflash_failed() guarantees by dropping the request otherwise.
            const uint32_t k      = std::min(m_cap, mtp_m_sel_);
            uint32_t       df_cap = k;  // draft cap of the non-hybrid path (a mode-2 lookup may exceed the gate's k)
            df_tab_valid_         = false;  // [P25] only THIS item's synchronous proposal may hand a top-16 table to the tail
            if (dflash_->kv_len(s.slot) < it.L) {
                dflash_failed(s);
                return;
            }
            // [P28] copy_hold: the previous step verified a whole-window prompt copy (or a held copy) with no miss and enough
            // accepted tokens. While the >= 8-token suffix still matches, its continuation is this step's window (<= min(15, h_cap)
            // rows, past the gate's 3 / 7 / 15 ramp) and the GPU proposal is skipped. Same drafter-side audit / parity argument as
            // the P15 bypass below (`note_propose_bypassed`: kv_len == L stays exact, the post-verify ingest_rows(L, a + 1) is
            // driven by the target taps). A lookup miss drops the hold and the step proposes normally (k == 0 steps stay plain).
            if (qwen4_p28_hold_try(s.p28_hold, p28_scope(it), k)) {
                const uint32_t nc = p28_lookup(s, std::span<const int32_t>(), h_cap, buf.data());
                if (nc > 0u && dflash_->note_propose_bypassed(s.slot, it.L, nc)) {
                    n            = nc;
                    it.pl_bypass = true;
                    it.pl_n      = nc;
                    it.p28       = Qwen4P28Kind::Hold;
                    df_cap       = std::max(k, nc);
                } else {
                    it.p28_anchor_miss = nc == 0u;  // the whole-copy check below would rescan the same suffix
                    s.p28_hold.on      = false;
                    ++p28_hold_drops_;
                }
            }
            if (p29_pf_meta_.valid && (k == 0u || it.pl_bypass)) drain_p29_prefetch();
            if (k > 0u && !it.pl_bypass && pl_bypass_enabled_ && s.pl_on) {
                // Strict 4-gram prompt-lookup bypass (MAGNETO_Q4_DFLASH_PL_BYPASS=1): when the last 4 accepted tokens
                // occurred earlier in this slot's history, draft the tokens that followed them and SKIP the GPU block
                // proposal of this step. It only ever replaces a proposal that was about to run (same k <= spec_k_,
                // after the kv_len hole check above), so gating, budgets and the verify shapes are unchanged.
                //
                // Why skipping is safe (drafter-side audit at `Qwen4DFlashDrafter::note_propose_bypassed`):
                //  * Parity: the draft is verified exactly like a DFlash2 draft (accept while target argmax == draft,
                //    emit target tokens only), so T=0 output is independent of where the draft came from.
                //  * Draft KV / anchor positions: the drafter's only per-slot state is kv_len, which a proposal leaves
                //    at anchor_pos == L and so does the bypass. The post-verify `ingest_rows(L, a + 1)` below is driven
                //    by the TARGET taps of the verify forward and runs for bypassed steps too, so the draft KV stays
                //    hole-free and the next GPU proposal (anchor at L + a + 1) sees exactly the context it would have.
                //  * Engine state: the request RNG is untouched (as before), the DFlash2 acceptance EMA / adaptive cut
                //    only see GPU-drafted steps (dflash_m stays 0), and the (B, m) gate times the step it actually ran.
                //  * No new state transition: a step without a GPU proposal on a slot that keeps ingesting already
                //    happens whenever the gate picks k == 0 (gated off / t_dec refresh) and drafting resumes later.
                //
                // [P15-W3] Mode 2 (adaptive, default): only a >= 6-token suffix match triggers, the draft may run up to
                // min(m_cap, match_len) (m_cap = min(spec_k_, remaining budget)) -- the lookup costs no GPU draft time,
                // so it is not limited to the gate's k -- and a bypass that accepted < 2 lookup tokens cools the lookup
                // down for kQ4PlCooldownSteps draft opportunities (`qwen4_pl_hyst_try` ticks exactly once per
                // opportunity, here). The gate still owns k == 0 steps (plain t_dec refresh / gated off): no lookup then.
                if (pl_mode_ == Qwen4PlBypassMode::Legacy4) {
                    n = pl_bypass_lookup(s, it.L, k, buf.data());
                } else if (qwen4_pl_hyst_try(s.pl_hyst)) {
                    n = pl_bypass_lookup6(s, it.L, m_cap, buf.data());
                }
                if (n > 0u && !dflash_->note_propose_bypassed(s.slot, it.L, n)) n = 0u;  // KV hole: propose (and fail) below
                it.pl_bypass = n > 0u;
                it.pl_n      = n;
                if (it.pl_bypass) df_cap = std::max(k, n);  // n <= m_cap (mode 2) / <= k (mode 1)
            } else if (k > 0u && !it.pl_bypass && p23_bypass_ && s.pl_on && qwen4_p23_hyst_try(s.p23_hyst)) {
                // [P23-W3] High-precision bypass (MAGNETO_Q4_SPEC_HYB_P23 with MAGNETO_Q4_DFLASH_PL_BYPASS unset / 0): the adaptive
                // 6-gram lookup only replaces the GPU proposal when its longest match is >= kQ4P23MinMatch (8) tokens AND it drafts at
                // least as deep as the proposal would (n >= k); a bypass verifying < kQ4P23MinAccept lookup tokens cools the lookup
                // down for kQ4P23CooldownSteps opportunities (`qwen4_p23_hyst_try` ticks once per opportunity, here). Same drafter-side
                // audit / parity argument as the P15 bypass above (note_propose_bypassed). A miss leaves `buf` unused (n stays 0).
                if (s.pl_hist.size() == size_t(it.L) + 1u && s.pl_hist.back() == s.anchor) {
                    const Qwen4PlMatch pm = qwen4_pl6_lookup(std::span<const int32_t>(s.pl_hist.data(), s.pl_hist.size()), m_cap,
                                                             std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()),
                                                             buf.data(), dflash_pl_window_env());
                    if (qwen4_p23_bypass_ok(pm.match_len, pm.n, k, kQ4P23MinMatch)) n = pm.n;
                }
                if (n > 0u && !dflash_->note_propose_bypassed(s.slot, it.L, n)) n = 0u;  // KV hole: propose (and fail) below
                it.pl_bypass  = n > 0u;
                it.p23_bypass = it.pl_bypass;
                it.pl_n       = n;
                if (it.pl_bypass) {
                    df_cap = std::max(k, n);  // k <= n <= m_cap
                    ++p23_bypass_hits_;
                }
            }
            if (k > 0u && !it.pl_bypass) {
                const float cut = compute_dflash_cut(s, k);
                // [P17-W2] Group step (B >= 2, `df_defer_`): only ENQUEUE the proposal here; `finish_dflash_drafts` collects
                // all of the group's proposals behind ONE host synchronize and runs the tail below per item. Everything the
                // tail reads (`buf`, `n`, `k`, `df_cap`, `h_cap`) is either computed from the drafter's output or fixed now.
                if (df_defer_ && df_pend_n_ < Qwen4DFlashDrafter::kMaxPendingProposals && dflash_->propose_deferrable_k(k)) {
                    Qwen4DFlashDrafter::ProposeTicket tk;
                    if (p29_pf_meta_.take(s.slot, s.anchor, it.L, k, cut, sp.ignore_eos)) {
                        tk = p29_pf_tk_;
                        p29_pf_tk_ = {};
                    } else {
                        drain_p29_prefetch();
                        if (Status ps = dflash_->propose_enqueue(s.slot, s.anchor, it.L, k, cut, sp.ignore_eos, &tk); !ps.ok()) {
                            dflash_failed(s);
                            return;
                        }
                    }
                    df_pend_[df_pend_n_++] = DfPending{uint32_t(&it - items_.data()), tk, k, df_cap, h_cap};
                    return;
                }
                // [P23-W3] Confidence-gated Round 2: a SYNCHRONOUS proposal whose gate already drafts the full block (k >= k1) in a
                // slot that is in an easy span asks for up to 2 k1 drafts; the drafter runs Round 2 only when Round 1 is confident
                // (else it returns the plain k1 draft at the cost of one tiny selector launch). The gate's own depth range and its
                // timing cells stay single-block: a deeper draft is flagged `r2_ext` and excluded from the gate's timing like a
                // tail extension. The verify window <= 1 + 15 rows (graph spec_rows sized in init()). Single-sequence groups only
                // (`df_trim_b1_`): ONE verify forward holds sum(1 + m) <= 16 rows, so a widened item in a B >= 2 group would starve
                // the others through the verify budget below.
                const uint32_t kq = qwen4_p23_widen_k(k, p23_k1_, p23_r2_cap_, max_rem,
                                                      p23_r2_ && df_trim_b1_ && qwen4_p23_easy_span(s.p23_conf, p23_min_full_));
                if (kq > k) ++p23_widened_;
                Qwen4DFlashDraft d;
                uint64_t         rng = s.rng;  // unused at T == 0; a copy so the request's sampling stream is never touched
                if (kq == k && p29_pf_meta_.take(s.slot, s.anchor, it.L, kq, cut, sp.ignore_eos)) {
                    Status ps = dflash_->propose_collect(
                        std::span<const Qwen4DFlashDrafter::ProposeTicket>(&p29_pf_tk_, 1u),
                        std::span<Qwen4DFlashDraft>(&d, 1u));
                    p29_pf_tk_ = {};
                    if (!ps.ok()) {
                        dflash_failed(s);
                        return;
                    }
                } else {
                    drain_p29_prefetch();
                    if (Status ps = dflash_->propose_tokens(s.slot, s.anchor, it.L, kq, 0.0f, &rng, cut, &d, sp.ignore_eos);
                        !ps.ok()) {
                        dflash_failed(s);
                        return;
                    }
                }
                n = std::min<uint32_t>(d.num_draft, kq);
                for (uint32_t i = 0; i < n; ++i) buf[i] = d.ids[i];
                // [P25] consumed by maybe_build_tree_p25 in the tail below. [P27-A] also by apply_p27 (adaptive depth / compact tree).
                if ((tree_on_ || p27_tab_) && d.cand_rows > 0u) {
                    df_tab_       = d;
                    df_tab_valid_ = true;
                }
                // The drafter returned at least the gate's depth (a widened proposal whose Round 2 was skipped returns the plain k1
                // draft: still "full"); Round-2 drafts are excluded from the tail extension by `r2_ext` instead.
                it.df_full = n >= k;
                if (n > k) {
                    it.r2_ext = true;
                    df_cap    = n;  // k < n <= kq <= max_rem
                    ++p23_r2_drafts_;
                }
            }
            dflash_draft_tail(it, buf.data(), n, k, df_cap, h_cap);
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

    // Post-verify DFlash2 ingest of one item: rows [anchor, d_0 .. d_{a-1}] at positions L .. (target taps at rows tok_off ..
    // of THIS forward's single sub-batch; must run before the next forward overwrites the tap buffer). The bonus token is the
    // next anchor (not processed yet).
    // [P15-W3] The ingest's H2D also stages the NEXT proposal's step block (anchor = the bonus token `next_anchor`, anchor_pos =
    // the committed seq_len); `run_block` reuses it only on an exact match.
    // [P17-W2] A hint rewrites the device step block d_step_[0, 128), which the NEXT proposal only folds when it is the very last
    // one staged. The next step drafts this group's items in order, so only the FIRST ingesting item's hint can ever match; later
    // items' hints would just overwrite it (and cost a larger copy). With W2_OPT only that first ingest stages a hint (B = 1 is
    // unchanged); later ingests take the 64 B path that leaves d_step_[0, 128) and the staged mirror untouched. Either way
    // run_block re-uploads on a mismatch.
    void df_ingest_step(Seq& s, const Item& it, uint32_t a, int32_t next_anchor, bool& hint_staged) {
        const Qwen4DFlashStepHint next{next_anchor, graph_->state_pool().seq_len(s.slot)};
        const bool                give_hint = !df_w2_opt_ || !hint_staged;
        hint_staged                         = true;
        const Qwen4DFlashSlotAdvance adv = qwen4_dflash_slot_advance(it.L, it.m, a);  // a <= m: (L, a + 1)
        if (!dflash_->ingest_rows(s.slot, adv.ingest_pos0, adv.ingest_rows, it.tok_off, give_hint ? &next : nullptr).ok()) {
            dflash_failed(s);
        }
    }

    // Tail of the DFlash2 draft of one item (hybrid suffix merge / set_draft / verify-outcome attribution). Shared by the
    // synchronous path and the deferred group path so both run the very same code on the same inputs.
    // `buf[0..n)` = the DFlash2 ids (n == 0 for a bypassed / k == 0 step).
    void dflash_draft_tail(Item& it, const int32_t* buf, uint32_t n, uint32_t k, uint32_t df_cap, uint32_t h_cap) {
        Seq&                                 s = *it.s;
        std::array<int32_t, kMaxDraftTokens> sbuf{};
        if (it.p28 == Qwen4P28Kind::Hold) {
            set_draft(it, buf, n, h_cap, false);  // [P28] copy_hold: the held copy IS the window (no suffix merge)
        } else if (hybrid_suffix_enabled_ && s.use_suffix) {
            const uint32_t ns = suffix_[s.slot]->propose(sbuf.data(), h_cap);
            const auto     mr = qwen4_hybrid_merge_drafts(buf, n, sbuf.data(), ns, h_cap);
            set_draft(it, mr.ids.data(), mr.count, h_cap, mr.from_suffix);
        } else if (k > 0u) {
            set_draft(it, buf, n, df_cap, false);
        }
        // [P28] agreeing whole-window copy / copy tail on top of this step's own GPU proposal d = buf[0..n).
        if (!it.pl_bypass && k > 0u && n > 0u) p28_window(it, buf, n, h_cap);
        // Attribute the verify outcome to DFlash2 exactly even when a hybrid suffix draft replaced / extended it:
        // `dflash_m` = tokens DFlash2 proposed (kept in the item), `dflash_ok` = length of the prefix of the final
        // draft that equals DFlash2's own draft (the suffix may diverge from it after token 0).
        // A bypassed step attributes the same way to the lookup instead (`pl_ok`), leaving dflash_m / dflash_ok at 0.
        const uint32_t own_m  = std::min<uint32_t>(n, it.m);
        uint32_t       own_ok = 0u;
        while (own_ok < own_m && buf[own_ok] == it.tok[1u + own_ok]) ++own_ok;
        if (it.pl_bypass) {
            it.pl_ok = own_ok;
        } else {
            it.dflash_m  = own_m;
            it.dflash_ok = own_ok;
            if (it.p28 != Qwen4P28Kind::None) {
                // [P28] a copy window is verified exactly as built: no P27 / P18 trim, no P19 / P23 tail extension, no tree.
                df_tab_valid_ = false;
                return;
            }
            // [P18-W3] Verify only the prefix the slot's recent acceptance can use (see `qwen4_dflash_trim_depth`). Pure DFlash2
            // drafts only: a suffix-extended / hybrid / lookup draft keeps its own policy. `it.tok` past `it.m` is never read
            // (inputs_ spans 1 + it.m), and the drafter's own state (kv_len, graph keys, pack_k_) does not depend on it.m.
            // B == 1 only (c = 1): the verify HipGraph key holds the token count, the sequence count AND the per-row logits mask, so
            // per-slot depths in a B >= 2 group would multiply the key space; B = 1 adds at most the T in {3, 4, 6} keys.
            // [P23-W3] never on a Round-2 draft: the drafter only ran Round 2 because Round 1 was confident.
            // [P27-A] A step P27 may shape (`qwen4_p27_plan`: greedy, B == 1, gate not calibrating, the window is exactly this
            // item's own synchronous proposal with its top-16 table) uses the per-step confidence instead of the P18 history.
            const Qwen4P27Plan p27 = qwen4_p27_plan(
                is_plain_greedy(s.req.sampling), df_trim_b1_ && items_.size() == 1u, df_trim_gate_ok_,
                df_tab_valid_ && own_m > 0u && it.m == own_m && own_ok == own_m && !it.from_suffix && !s.use_mtp, it.m,
                df_tab_valid_ ? df_tab_.cand_rows : 0u, it.r2_ext, p27_adapt_, p27_tree_);
            if (p27.adapt || p27.tree) {
                apply_p27(it, p27);
            } else if (df_trim_enabled_p18() && df_trim_b1_ && df_trim_gate_ok_ && own_m > 1u && it.m == own_m &&
                       !it.from_suffix && !it.r2_ext) {
                const uint32_t depth = qwen4_dflash_trim_depth(s.df_trim, it.m, df_trim_headroom_p18());
                if (depth < it.m) {
                    df_trim_rows_saved_ += it.m - depth;
                    it.m       = depth;
                    it.trimmed = true;
                }
            }
            extend_tail_p19(it, h_cap);  // [P19-W4] after the trim decision (a trimmed step is not extended)
            if (!it.tree) maybe_build_tree_p25(it);  // [P25] last: only an untouched pure DFlash2 chain becomes a tree
        }
        df_tab_valid_ = false;
    }

    // [P27-A] Confidence-shaped verify window of a pure DFlash2 step (see the [P27-A] notes in qwen4_verify_util.hpp). Reads the
    // proposal's top-16 table (`df_tab_`), never the device. Either
    //   * a compact tree of EXACTLY p27_nodes_ nodes (the prewarmed tree shape) when an early fork exists and the tree's expected
    //     tokens per verify-cost unit beat the linear window's, or
    //   * the linear chain trimmed to the confidence depth (any 1 + m' <= 1 + spec_rows rows: a prewarmed verify shape).
    // A trim marks `trimmed` when the chain lost rows; a tree ALWAYS does (its R = N cost never matches a chain-depth cell), so the
    // (B, m) gate takes no timing sample from either and treats the observation as censoring-aware.
    void apply_p27(Item& it, const Qwen4P27Plan& plan) {
        Qwen4P27Conf   conf;
        const float    sc    = dflash_->config().softcap > 0.0f ? dflash_->config().softcap : 0.0f;
        const uint32_t vocab = graph_->config().vocab_size;
        if (!qwen4_p27_row_conf(it.tok.data() + 1u, it.m, df_tab_.cand_ids.data(), df_tab_.cand_logits.data(),
                                df_tab_.cand_rows, sc, vocab, &conf)) {
            return;
        }
        const uint32_t m0    = it.m;
        // [P29-W4] mode 0 == the legacy P27 trim bit for bit; mode >= 1 == the bucket-aware depth (never 4 .. 6 rows when m0 >= 7).
        const uint32_t m_lin = plan.adapt ? qwen4_p29w4_verify_depth(p29w4_bucket_, conf, m0, kQ4P27MinDepth, p27_tau_trim_,
                                                                     p29w4_tau_low_, p29w4_tau_r2_)
                                          : m0;
        if (plan.tree && graph_->tree_verify_supported(it.L, p27_nodes_)) {
            Qwen4P27Tree tr;
            if (qwen4_p27_build_tree(it.tok[0], it.tok.data() + 1u, m0, conf, m_lin, p27_nodes_, p27_tau_split_, p27_tau_alt_,
                                     kQ4P27FixedRows, &tr)) {
                Qwen4TreeSpec spec{};
                spec.num_nodes = tr.num_nodes;
                for (uint32_t i = 0; i < tr.num_nodes; ++i) spec.parent[i] = tr.parent[i];
                if (qwen4_tree_finalize(&spec)) {
                    for (uint32_t i = 0; i < tr.num_nodes; ++i) it.tok[i] = tr.tok[i];
                    it.tree_spec = spec;
                    it.chain_m   = tr.chain_len;
                    it.m         = tr.num_nodes - 1u;
                    it.tree      = true;
                    it.p27_tree  = true;
                    // ALWAYS `trimmed`: an N-row tree never costs what its chain-depth cell costs (a short chain + runner-ups would
                    // otherwise record an R = N verify time into the m_sel = 3 cell), so the gate takes no timing sample from it.
                    it.trimmed   = true;
                    ++p27_tree_steps_;
                    p27_tree_alts_ += tr.alts;
                    return;
                }
            }
        }
        if (m_lin < m0) {
            ++p27_trim_steps_;
            p27_rows_saved_ += m0 - m_lin;
            it.m        = m_lin;
            it.trimmed  = true;
            it.p27_trim = true;
        }
    }

    // [P25] Turns the item's verify window into a token tree (`qwen4_dflash_build_tree_p25`): the DFlash2 greedy chain
    // it.tok[1 .. 1 + m) (kept as nodes 1 .. m, so the linear chain is a strict subset) plus the best alternative children of
    // the chain nodes from the proposal's top-16 table. Only a c = 1 (single-sequence group), greedy, untrimmed, un-extended,
    // non-lookup, non-suffix step whose verified draft is EXACTLY the drafter's own chain qualifies, and only when the graph
    // runs the tree kernels at this length. Anything else keeps the Phase 24 linear verify (it.tree stays false).
    void maybe_build_tree_p25(Item& it) {
        it.tree = false;
        if (!tree_on_ || !df_tab_valid_ || !df_trim_b1_ || items_.size() != 1u) return;
        if (it.pl_bypass || it.from_suffix || it.tail_tokens() > 0u || it.trimmed || it.m == 0u) return;
        // MTP ingests it.tok[0 .. a] with UNcompacted hidden-state taps: never combine it with a tree window.
        if (it.s == nullptr || it.s->use_mtp) return;
        if (it.dflash_m != it.m || it.dflash_ok != it.m) return;
        const float      sc = dflash_->config().softcap > 0.0f ? dflash_->config().softcap : 0.0f;
        Qwen4DfTreeBuild tb;
        if (!qwen4_dflash_build_tree_p25(it.tok[0], it.tok.data() + 1u, it.m, df_tab_.cand_ids.data(),
                                         df_tab_.cand_logits.data(), df_tab_.cand_rows, tree_nodes_, sc,
                                         graph_->config().vocab_size, &tb)) {
            return;
        }
        if (tb.alts == 0u || tb.chain_len != it.m || !graph_->tree_verify_supported(it.L, tb.spec.num_nodes)) return;
        for (uint32_t i = 0; i < tb.spec.num_nodes; ++i) it.tok[i] = tb.tok[i];
        it.tree_spec = tb.spec;
        it.chain_m   = it.m;
        it.m         = tb.spec.num_nodes - 1u;
        it.tree      = true;
    }

    // [P17-W2] Collects every proposal `draft()` enqueued for this group: ONE synchronize instead of one per slot, then the
    // per-item tail in item order (same order as the synchronous path). A failed collect drops DFlash2 for every pending
    // request (like a failed propose_tokens does for its own).
    void finish_dflash_drafts() {
        const uint32_t cnt = df_pend_n_;
        if (cnt == 0u) return;
        df_pend_n_ = 0u;
        std::array<Qwen4DFlashDrafter::ProposeTicket, Qwen4DFlashDrafter::kMaxPendingProposals> tks{};
        std::array<Qwen4DFlashDraft, Qwen4DFlashDrafter::kMaxPendingProposals>                  outs{};
        for (uint32_t i = 0; i < cnt; ++i) tks[i] = df_pend_[i].tk;
        const Status st = dflash_->propose_collect(std::span<const Qwen4DFlashDrafter::ProposeTicket>(tks.data(), cnt),
                                                   std::span<Qwen4DFlashDraft>(outs.data(), cnt));
        for (uint32_t i = 0; i < cnt; ++i) {
            const DfPending& p  = df_pend_[i];
            Item&            it = items_[p.item];
            if (!st.ok()) {
                dflash_failed(*it.s);
                continue;
            }
            std::array<int32_t, kMaxDraftTokens> buf{};
            const uint32_t                       n = std::min<uint32_t>(outs[i].num_draft, p.k);
            for (uint32_t j = 0; j < n; ++j) buf[j] = outs[i].ids[j];
            it.df_full = p.k > 0u && n >= p.k;  // [P23-W3] (deferred proposals are never widened)
            dflash_draft_tail(it, buf.data(), n, p.k, p.df_cap, p.h_cap);
        }
    }

    // Strict 4-gram prompt lookup over the slot's accepted history (`qwen4_pl4_lookup`; never drafts an EOS token and
    // never matches across one). Writes <= k (<= kMaxDraftTokens) drafts to `out` and returns their count; 0 on a miss
    // or when the history is not exactly positions [0, L] ending in the anchor (then the GPU drafter runs as usual).
    uint32_t pl_bypass_lookup(const Seq& s, uint32_t L, uint32_t k, int32_t* out) const noexcept {
        if (s.pl_hist.size() != size_t(L) + 1u || s.pl_hist.back() != s.anchor) return 0u;
        return qwen4_pl4_lookup(std::span<const int32_t>(s.pl_hist.data(), s.pl_hist.size()), k,
                                std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()), out, nullptr,
                                dflash_pl_window_env());
    }

    // [P15-W3] Adaptive 6-gram lookup (`qwen4_pl6_lookup`, same history precondition): <= min(cap, match_len) drafts.
    uint32_t pl_bypass_lookup6(const Seq& s, uint32_t L, uint32_t cap, int32_t* out) const noexcept {
        if (s.pl_hist.size() != size_t(L) + 1u || s.pl_hist.back() != s.anchor) return 0u;
        return qwen4_pl6_lookup(std::span<const int32_t>(s.pl_hist.data(), s.pl_hist.size()), cap,
                                std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()), out,
                                dflash_pl_window_env())
            .n;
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

    // [P28] Lone-stream scope of this item's step: P28 on, a single-sequence DFlash2 group (df_trim_b1_, set before any item
    // drafts: `items_` is still being built inside draft()), plain greedy, and the history exactly [0, L] ending at the anchor.
    bool p28_scope(const Item& it) const noexcept {
        const Seq& s = *it.s;
        return qwen4_p28_step_allowed(p28_copy_, is_plain_greedy(s.req.sampling), df_trim_b1_,
                                      dflash_ != nullptr && mtp_ == nullptr) &&
               s.use_dflash && s.pl_on && s.pl_hist.size() == size_t(it.L) + 1u && s.pl_hist.back() == s.anchor;
    }

    // [P28/P29] Copy continuing the slot's history ++ `tail` (`qwen4_p29_copy_lookup`: >= min_match token match,
    // bounded window, stop / vocab guards): <= min(cap, 15) ids into `out` (a kMaxDraftTokens stack buffer), 0 on a miss.
    uint32_t p28_lookup(const Seq& s, std::span<const int32_t> tail, uint32_t cap, int32_t* out,
                        uint32_t min_match = kQ4P28MinMatch, uint32_t* out_match_len = nullptr) const noexcept {
        const Qwen4P28Copy r = qwen4_p29_copy_lookup(
            std::span<const int32_t>(s.pl_hist.data(), s.pl_hist.size()), tail, cap, graph_->config().vocab_size,
            std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()), p28_window_, out, min_match);
        if (out_match_len != nullptr) *out_match_len = r.match_len;
        return r.n;
    }

    // [P28/P29] Agreeing whole-window copy (`Whole`: c[0] == d[0] and (|c| >= 8 or |c| > n)) or guarded copy tail (`Tail`).
    void p28_window(Item& it, const int32_t* d, uint32_t n, uint32_t h_cap) {
        if (!p28_scope(it)) return;
        const Seq&                           s    = *it.s;
        const uint32_t                       cap  = std::min<uint32_t>(h_cap, kQ4MaxSpecRows);
        const bool                           cool = p29_copy_hyb_ >= 1 && s.p29_cool.is_cooling();
        std::array<int32_t, kMaxDraftTokens> c{};
        std::array<int32_t, kMaxDraftTokens> t{};
        std::array<int32_t, kMaxDraftTokens> c6{};
        const uint32_t nc    = it.p28_anchor_miss ? 0u : p28_lookup(s, std::span<const int32_t>(), cap, c.data());
        const bool     ag8   = qwen4_p28_copy_agrees(d, n, c.data(), nc);
        const uint32_t tcap  = qwen4_p29_tail_lookup_cap(p29_copy_hyb_, cool, n, cap);
        uint32_t       nt    = 0u, tmlen = 0u, nc6 = 0u;
        if (!ag8 && tcap > 0u) {
            nt = p28_lookup(s, std::span<const int32_t>(d, n), tcap, t.data(), kQ4P28MinMatch, &tmlen);
        }
        if (qwen4_p29_six_gram_wanted(p29_copy_hyb_, ag8, n)) {
            nc6 = p28_lookup(s, std::span<const int32_t>(), cap, c6.data(), kQ4P29MinMatch6, nullptr);
        }
        const Qwen4P29Merge mg = qwen4_p29_copy_merge(p29_copy_hyb_, cool, d, n, c.data(), nc, t.data(), nt, tmlen,
                                                      c6.data(), nc6, cap);
        if (mg.kind == Qwen4P28Kind::None) return;
        if (mg.kind == Qwen4P28Kind::Tail) {
            // Extend only DFlash2's own window (never a suffix-automaton replacement or a vocab-truncated draft).
            if (it.from_suffix || it.m != n || !std::equal(d, d + n, it.tok.data() + 1)) return;
        }
        set_draft(it, mg.ids.data(), mg.count, cap, false);
        it.p28 = mg.kind;
        if (mg.kind == Qwen4P28Kind::Tail) {
            it.tail_ext  = true;  // tail_tokens(): gate-timing exclusion / drafter statistics see the neural prefix only
            it.tail_from = mg.tail_from;
        }
    }

    // [P28/P29] Post-verify bookkeeping of EVERY decode step of a slot: copy_hold + >7-row cooldown + diagnostics.
    void p28_record(Seq& s, const Item& it, uint32_t a) {
        const Qwen4P28Kind kind = it.m > 0u ? it.p28 : Qwen4P28Kind::None;
        if (kind != Qwen4P28Kind::None) {
            const uint32_t from = kind == Qwen4P28Kind::Tail ? std::min(it.tail_from, it.m) : 0u;
            const uint32_t acc  = std::min(a, it.m);
            p28_rows_ += it.m - from;
            p28_accepted_ += acc > from ? acc - from : 0u;
            if (kind == Qwen4P28Kind::Whole) ++p28_whole_steps_;
            if (kind == Qwen4P28Kind::Hold) ++p28_hold_steps_;
            if (kind == Qwen4P28Kind::Tail) ++p28_tail_steps_;
        }
        const bool was = s.p28_hold.on;
        qwen4_p28_hold_record(s.p28_hold, kind, it.m, a);
        if (was && !s.p28_hold.on) ++p28_hold_drops_;
        if (p29_copy_hyb_ >= 1) s.p29_cool.observe(kind, it.m, a);
    }

    // [P19-W4] Tail suffix extension (MAGNETO_Q4_HYBRID_EXT_P19): appends to a non-empty NEURAL draft `it.tok[1 .. 1 + m)` the tokens
    // that followed the most recent earlier occurrence of the tail [.., anchor, d_0 .. d_{m-1}] in the slot's accepted history
    // (`qwen4_p19_tail_ext`, stack buffer only, window = MAGNETO_Q4_DFLASH_PL_WINDOW). The extension only matters when the target accepts
    // the whole neural prefix; every token is verified like any draft (accept while target argmax == draft, emit target tokens only), so
    // the T = 0 output is independent of it. Skipped for lookup / suffix-automaton drafts and trimmed (low-acceptance) steps. The history
    // must be exactly positions [0, L] ending in the anchor (same precondition as the bypass lookups); a miss leaves the draft untouched.
    // [P23-W3] With MAGNETO_Q4_HYBRID_EXT_P19 unset and MAGNETO_Q4_SPEC_HYB_P23 on (`p23_tail_`), the same extension runs GATED
    // (`qwen4_p23_tail_ok`): only a FULL neural DFlash2 draft (never a Round-2 one) of a slot in an easy span, and only when the tail
    // match is >= kQ4P23MinMatch tokens long.
    void extend_tail_p19(Item& it, uint32_t h_cap) {
        const bool p23 = !hybrid_ext_p19_ && p23_tail_;
        if (!(hybrid_ext_p19_ || p23) || it.pl_bypass || it.from_suffix || it.trimmed || it.tree) return;  // [P27-A] never a tree
        const Seq& s    = *it.s;
        const bool easy = qwen4_p23_easy_span(s.p23_conf, p23_min_full_);
        if (p23 && !qwen4_p23_tail_ok(kQ4P23MinMatch, it.df_full, it.r2_ext, easy, kQ4P23MinMatch)) return;  // cheap pre-check
        const uint32_t room = qwen4_p19_tail_room(it.m, std::min<uint32_t>(h_cap, kQ4MaxSpecRows));
        if (room == 0u) return;
        if (!s.pl_on || s.pl_hist.size() != size_t(it.L) + 1u || s.pl_hist.back() != s.anchor) return;
        std::array<int32_t, kQ4P19TailMaxOut> ext{};
        uint32_t       match_len = 0u;
        const uint32_t n = qwen4_p19_tail_ext(std::span<const int32_t>(s.pl_hist.data(), s.pl_hist.size()),
                                              std::span<const int32_t>(it.tok.data() + 1u, it.m), room,
                                              std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()), ext.data(),
                                              dflash_pl_window_env(), &match_len);
        if (n == 0u) return;
        if (p23 && !qwen4_p23_tail_ok(match_len, it.df_full, it.r2_ext, easy, kQ4P23MinMatch)) return;
        const uint32_t vocab = graph_->config().vocab_size;
        const uint32_t m0    = it.m;
        uint32_t       k     = 0;
        for (; k < n; ++k) {
            if (ext[k] < 0 || uint32_t(ext[k]) >= vocab) break;  // never feed an out-of-range id to the embedding gather
            it.tok[1u + m0 + k] = ext[k];
        }
        if (k == 0u) return;
        it.tail_ext  = true;
        it.tail_from = m0;
        it.m         = m0 + k;
        tail_ext_proposed_ += k;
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
            extend_tail_p19(it, it.hybrid_cap);  // [P19-W4]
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
        const uint32_t bi    = std::min<uint32_t>(B, kQ4GraphMaxRows);
        GateBucket&    g     = gate_[bi];
        const uint32_t m_max = gate_m_max(B);
        if (m_max == 0u) return 0u;
        if (dflash_ == nullptr) return qwen4_gate_choose(g, m_max);  // MTP policy (unit-tested helper)
        // DFlash2 v2 / deep gate ([12-6], unit-tested helper): no shallow-depth lock-in, cold samples discarded.
        if (df_gate_mode_ != Qwen4DFlashGateMode::Legacy) {
            const bool p29_g = qwen4_dflash_gate_p29_applies(p29_gate_, B, df_gate_mode_);
            return qwen4_dflash_gate_choose(df_gate_[bi], m_max, df_gate_mode_, p29_g);
        }
        // ---- legacy EMA gate (MAGNETO_Q4_DFLASH_GATE=legacy, A/B only) ----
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
        std::vector<Seq*>& dec = dec_;  // [P15-W3] reused member (no per-step host allocation)
        dec.clear();
        for (Seq& s : seqs_) {
            if (s.active && s.phase == Seq::Phase::Decode) dec.push_back(&s);
        }
        if (dec.empty()) return;
        const bool     spec_batch = qwen4_spec_batch_allowed(active_.load(std::memory_order_relaxed), spec_max_batch(), spec_k_);
        const uint32_t cap_rows   = std::min<uint32_t>(graph_->max_tokens(), kQ4GraphMaxRows);
        const uint32_t rows_max   = 1u + (spec_batch ? spec_k_ : 0u);
        uint32_t       per_group  = std::max<uint32_t>(1u, std::min<uint32_t>(graph_->options().max_seqs_per_step, cap_rows / rows_max));
        if (!spec_batch) {
            drain_p29_prefetch();
            // Above spec_max_batch() nothing drafts any more: drop speculative drafters cleanly so high-concurrency
            // batches (c=4/8/16) run unsplit B-row plain decode HipGraphs with zero draft KV ingest overhead.
            for (Seq* s : dec) {
                if (s->use_dflash) dflash_failed(*s);
                if (s->use_mtp) mtp_failed(*s);
            }
        } else if (dflash_ != nullptr) {
            per_group = std::max<uint32_t>(1u, std::min<uint32_t>({graph_->options().max_seqs_per_step, cap_rows, kDFlashGroupMax}));
        } else if (mtp_ != nullptr) {
            per_group = std::max<uint32_t>(1u, std::min<uint32_t>({graph_->options().max_seqs_per_step, cap_rows, kMtpMaxBatch}));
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
            for (Qwen4DFlashGate& dg : df_gate_) dg = Qwen4DFlashGate{};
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
        // [P18-W3] The verify-depth trim must not touch a step the gate is still calibrating with (evaluated BEFORE `gate_choose`,
        // which consumes probe / exploration state): a trimmed step is cheaper than its depth's cell, so its timing would corrupt
        // t_ver. The legacy EMA gate has no such notion and times every step, so it never trims.
        df_trim_gate_ok_ = !gated || (dflash_ != nullptr && df_gate_mode_ != Qwen4DFlashGateMode::Legacy &&
                                      !qwen4_dflash_gate_exploring(df_gate_[std::min<uint32_t>(B, kQ4GraphMaxRows)],
                                                                   gate_m_max(B), df_gate_mode_));
        mtp_m_sel_             = gated ? gate_choose(B) : gate_m_max(B);
        const uint32_t m_sel   = mtp_m_sel_;
        const auto     t0      = Clock::now();
        GroupOutcome   oc;
        run_decode_group_impl(grp, spec_batch, &oc);
        bool hybrid_ext = false;
        // [P15-W3] a prompt-lookup draft deeper than m_sel (adaptive mode) would mis-time the (B, m_sel) cell as well.
        // [P19-W4] a tail-extended draft (m > m_sel by construction) is excluded for the same reason.
        // [P23-W3] a step whose DFlash2 draft ran the gated Round 2 is not a sample of the single-block (B, m_sel) cell either.
        // [P28] a copy window (whole / held / tail) never trains the DFlash2 gate: neither its timing nor its acceptance is a
        // sample of the drafter's (B, m_sel) cell.
        for (const Item& it : items_) {
            hybrid_ext = hybrid_ext || it.r2_ext || it.p28 != Qwen4P28Kind::None ||
                         ((it.from_suffix || it.pl_bypass || it.tail_tokens() > 0u) && it.m > m_sel);
        }
        if (dflash_ != nullptr && spec_on) ++df_depth_steps_[std::min<uint32_t>(m_sel, kQ4MaxSpecRows)];
        if (gated && !hybrid_ext && oc.valid && oc.seqs == B && B > 0u) {
            const double ms = ms_since(t0);
            if (dflash_ != nullptr && df_gate_mode_ != Qwen4DFlashGateMode::Legacy) {
                // Per-sequence outcome (drafts verified / accepted): the v2 gate derives the exact acceptance of every
                // depth <= m_sel from it and detects fully accepted (censored) steps.
                std::array<Qwen4DFlashGateObs, kQ4GraphMaxRows> obs{};
                uint32_t                                        n = 0;
                bool                                            any_trimmed = false;  // [P18-W3] cheaper step: no timing sample
                for (const Item& it : items_) {
                    // [P25] a tree step is a sample of its chain depth (accepted clamped to it: censored when the tree went deeper).
                    if (n < obs.size()) {
                        // [P27-A] acc_chain == acc except on a P27 branch win (the chain was rejected at the runner-up's row).
                        obs[n++] = it.tree ? Qwen4DFlashGateObs{it.chain_m, std::min(it.acc_chain, it.chain_m), it.trimmed}
                                           : Qwen4DFlashGateObs{it.m, it.acc, it.trimmed};
                    }
                    any_trimmed = any_trimmed || it.trimmed || (it.tree && it.m != m_sel);
                }
                qwen4_dflash_gate_record(df_gate_[std::min<uint32_t>(B, kQ4GraphMaxRows)], m_sel, gate_m_max(B),
                                         df_gate_mode_, ms, std::span<const Qwen4DFlashGateObs>(obs.data(), n), any_trimmed);
            } else {
                gate_record(B, m_sel, ms, double(oc.commits) / double(B));
            }
        }
    }

    // MAGNETO_Q4_GRAPH_STATS=1: which depths the DFlash2 gate actually ran, and what it believes about each of them
    // (B = 1 bucket). `m3` dominating a run whose accept_len sits just below 4.0 is the shallow lock-in signature.
    void print_dflash_gate_stats() const {
        const char* mode = df_gate_mode_ == Qwen4DFlashGateMode::Legacy ? "legacy"
                           : df_gate_mode_ == Qwen4DFlashGateMode::Deep ? "deep"
                           : df_gate_mode_ == Qwen4DFlashGateMode::Always ? "always"
                                                                        : "v2";
        std::string line = std::string("[qwen4_graph_stats] dflash gate: mode=") + mode +
                           (spec_gate_enabled_ ? "" : " (MAGNETO_Q4_SPEC_GATE=0: fixed depth)") + " steps_by_depth";
        for (uint32_t m = 0; m <= kQ4MaxSpecRows; ++m) {
            if (df_depth_steps_[m] != 0u) line += " m" + std::to_string(m) + "=" + std::to_string(df_depth_steps_[m]);
        }
        line += " | B=1 cells";
        char buf[200];
        if (df_gate_mode_ == Qwen4DFlashGateMode::Legacy) {
            for (uint32_t m = 0; m <= kQ4MaxSpecRows; ++m) {
                const GateCell& c = gate_[1].cell[m];
                if (c.n == 0u) continue;
                std::snprintf(buf, sizeof(buf), " m%u{tok=%.2f ms=%.2f n=%u}", m, c.acc, c.ms, c.n);
                line += buf;
            }
        } else {
            const Qwen4DFlashGate&  g = df_gate_[1];
            std::array<uint32_t, 3> cand{};
            const uint32_t          nc = qwen4_dflash_gate_cands(gate_m_max(1u), df_gate_mode_, &cand);
            std::snprintf(buf, sizeof(buf), " m0{ms=%.2f run=%u}", g.cell[0].ms, g.cell[0].raw);
            line += buf;
            for (uint32_t ci = 0; ci < nc; ++ci) {
                const Qwen4DFlashGateCell& c = g.cell[cand[ci]];
                std::snprintf(buf, sizeof(buf), " m%u{tok=%.2f ms=%.2f run=%u p_sat=%.2f gain=%.2f n_gain=%u}", cand[ci],
                              qwen4_dflash_gate_tok(g, cand, ci), c.ms, c.raw, c.p_sat, c.gain, c.n_gain);
                line += buf;
            }
            std::snprintf(buf, sizeof(buf), " | up_probes=%llu stale_probes=%llu", (unsigned long long)g.up_probes,
                          (unsigned long long)g.stale_probes);
            line += buf;
        }
        std::snprintf(buf, sizeof(buf), " | trim_p18=%s headroom=%u rows_saved=%llu", df_trim_enabled_p18() ? "on" : "off",
                      df_trim_headroom_p18(), (unsigned long long)df_trim_rows_saved_);
        line += buf;
        std::snprintf(buf, sizeof(buf), " | tail_ext_p19=%s proposed=%llu accepted=%llu", hybrid_ext_p19_ ? "on" : "off",
                      (unsigned long long)tail_ext_proposed_, (unsigned long long)tail_ext_accepted_);
        line += buf;
        std::fprintf(stderr, "%s\n", line.c_str());
    }

    void run_decode_group_impl(std::span<Seq* const> grp, bool spec_batch, GroupOutcome* oc) {
        items_.clear();
        mtp_req_.clear();
        mtp_req_item_.clear();
        // [P17-W2] B >= 2 DFlash2 group: enqueue every slot's proposal back-to-back and collect them behind ONE synchronize.
        df_pend_n_ = 0u;
        df_trim_b1_ = grp.size() == 1u;  // [P18-W3] the verify-depth trim only runs for single-sequence steps (bounded graph keys)
        if (!df_trim_b1_ && p29_pf_meta_.valid) drain_p29_prefetch();
        // [P18-W3] A single-sequence group defers too (MAGNETO_Q4_DF_B1_DEFER_P18): enqueue, run the host prep that does not depend
        // on the draft while the GPU drafts, then ONE collect. TP = 2 groups defer when the drafter's P2P head allows it.
        const bool defer_group = grp.size() >= 2u || (grp.size() == 1u && qwen4_df_b1_defer_p18());
        df_defer_  = df_w2_opt_ && spec_batch && dflash_ != nullptr && defer_group && dflash_->propose_deferrable();
        for (Seq* sp : grp) {
            items_.emplace_back();
            Item& it  = items_.back();
            it.s      = sp;
            it.L      = graph_->state_pool().seq_len(sp->slot);
            it.tok[0] = sp->anchor;
            if (spec_batch) draft(it);
        }
        if (df_defer_) {
            if (df_pend_n_ > 0u) {
                // Draft-independent host work, overlapped with the GPU drafter: the min_tokens stop-mask params (a function of the
                // request only) and the page for the anchor row. The draft-dependent `ensure_capacity(L + 1 + m)` below is a
                // superset, so this is a best-effort warm-up (its status is deliberately ignored: the real call decides).
                for (Item& it : items_) {
                    effective_params(*it.s, &it.eff);
                    it.eff_ready = true;
                    (void)graph_->state_pool().ensure_capacity(it.s->slot, it.L + 1u);
                }
            }
            finish_dflash_drafts();
            df_defer_ = false;
        }
        finish_mtp_drafts();  // one batched greedy MTP draft for every deferred slot
        for (size_t i = 0; i < items_.size();) {
            Item& it = items_[i];
            Seq*  sp = it.s;
            // Reserve KV pages per slot so one slot running out of pages cannot fail the whole group.
            auto& pool = graph_->state_pool();
            // [P25] a tree's m covers every node: its physical KV slots L .. L + m are exactly the linear window's.
            Status cap = pool.ensure_capacity(sp->slot, it.L + 1u + it.m);
            if (!cap.ok() && it.m > 0u) {
                it.m = 0u;
                it.from_suffix = false;
                it.tree        = false;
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
                if (it.tree) {
                    // [P25] a node prefix of a topological tree is a tree; alternatives (after the chain) go first. With no
                    // alternative left the window is a chain prefix: back to the linear verify.
                    // [P27-A] a P27 tree exists only at its prewarmed node count: a truncated one verifies its chain linearly.
                    if (it.m <= it.chain_m) {
                        it.tree = false;
                    } else if (it.p27_tree && it.m < it.tree_spec.num_nodes - 1u) {
                        it.tree = false;
                        it.m    = it.chain_m;
                    } else {
                        it.tree_spec = qwen4_tree_truncate(it.tree_spec, 1u + it.m);
                    }
                }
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
            si.tree        = (it.tree && it.m > 0u && items_.size() == 1u) ? &it.tree_spec : nullptr;  // [P25]
            if (si.tree == nullptr) it.tree = false;
            inputs_.push_back(si);
            it.tok_off = row_off;
            row_off += 1u + it.m;
            want_hc = want_hc || it.s->use_mtp;
            if (!it.eff_ready) effective_params(*it.s, &it.eff);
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
            rowspec_.push_back(RowSpec{it.eff ? &*it.eff : &it.s->req.sampling, &it.s->rng, it.sampled_spec && it.m > 0u,
                                       it.s->seq_seed, static_cast<uint64_t>(it.L) + 1u + static_cast<uint64_t>(res.rows[r].token)});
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
        bool       hint_staged = false;  // [P17-W2] the first DFlash2 ingest of this group already staged the next step block
        ing_items_.clear();
        ing_seq_.clear();
        for (Item& it : items_) {
            Seq&           s = *it.s;
            uint32_t       a = 0;
            std::array<int32_t, kQ4MaxVerifyRows> out{};
            uint32_t       n_out = 0;
            if (it.m > 0u) {
                Qwen4TreeWalk tw{};
                if (it.sampled_spec) {
                    const SamplingParams& sp = it.eff ? *it.eff : s.req.sampling;
                    const uint32_t        V  = graph_->config().vocab_size;
                    if (sampled_logits_buf_.size() != V) sampled_logits_buf_.resize(V);
                    const Qwen4SampledVerifyMode vmode = qwen4_sampled_verify_mode_for_step(it.sampled_keyed);
                    Qwen4SampledVerifyOut        vout{};
                    Status vs = qwen4_verify_sampled_rows(
                        vmode, it.m, it.tok.data() + 1u, it.sampled_q.data(), sp, s.seq_seed,
                        static_cast<uint64_t>(it.L) + 1u, &s.rng, sampled_logits_buf_, target_dist_scratch_,
                        target_dist_out_, rej_lg_work_, rej_tids_, rej_tprobs_, out.data(),
                        static_cast<uint32_t>(out.size()),
                        [&](uint32_t j, std::vector<float>& buf) { return graph_->logits_row(it.row0 + j, buf); },
                        &vout);
                    if (!vs.ok()) {
                        (void)graph_->state_pool().commit_verify(s.slot, 1u);
                        fail_seq(s, vs);
                        continue;
                    }
                    a     = vout.accepted;
                    n_out = vout.emitted;
                    s.sampled_win.record_outcome(a, ms_since(it.sampled_t0));
                } else if (it.tree) {
                    // [P25] greedy tree walk: accept the child matching the target's argmax after the current node, emit the
                    // target's own tokens only (accepted path tokens == target argmaxes, then the bonus) => T = 0 parity.
                    tw = qwen4_tree_greedy_walk(it.tree_spec, it.tok.data(), sampled_.data() + it.row0);
                    a  = tw.len - 1u;
                    for (uint32_t j = 1; j < tw.len; ++j) out[n_out++] = it.tok[tw.win[j]];
                    out[n_out++] = tw.bonus;
                    ++tree_steps_;
                    if (!qwen4_tree_win_contiguous(tw.win.data(), tw.len)) ++tree_branch_wins_;
                    tree_accepted_ += a;
                    if (it.p27_tree) {
                        // [P27-A] runner-ups are leaves numbered after the chain (nodes 1 .. chain_m): the path ended on a runner-up
                        // iff its last node is > chain_m (NOT "non-contiguous": a runner-up child of the last chain node is node
                        // chain_m + 1), and then it accepted the chain prefix [0, a - 1) plus that runner-up.
                        const bool on_alt = tw.len > 1u && tw.win[tw.len - 1u] > it.chain_m;
                        it.acc_chain      = qwen4_p27_chain_accepted(a, on_alt);
                        p27_tree_accepted_ += a;
                        if (on_alt) ++p27_tree_branch_wins_;
                    }
                } else {
                    while (a < it.m && sampled_[it.row0 + a] == it.tok[1u + a]) ++a;
                    for (uint32_t i = 0; i < a; ++i) out[n_out++] = it.tok[1u + i];
                    out[n_out++] = sampled_[it.row0 + a];
                }
                it.acc = a;
                if (!(it.tree && it.p27_tree)) it.acc_chain = a;  // [P27-A] drafts accepted ON the drafter's chain
                if (it.tail_tokens() > 0u && a > it.tail_from) tail_ext_accepted_ += a - it.tail_from;  // [P19-W4] diagnostics
                const uint32_t n_emit = count_deliverable_tokens(
                    out.data(), n_out, s.completion, s.m.prompt_tokens, cfg_.max_model_len, s.req.sampling);
                const uint32_t rows_kept = verify_commit_rows(a, n_emit);
                // [P25] a tree commits node win[rows_kept - 1]'s record + compacts the winners' KV / QSA / taps rows.
                const Status cs = it.tree ? graph_->commit_tree_verify(s.slot, std::span<const uint32_t>(tw.win.data(), tw.len),
                                                                       rows_kept)
                                          : graph_->state_pool().commit_verify(s.slot, rows_kept);
                if (!cs.ok()) {
                    fail_seq(s, cs);
                    continue;
                }
                // [P25] the drafter's proposal depth of a tree step is its chain (the alternatives are verify-side only).
                const uint32_t prop_m = it.tree ? it.chain_m : it.m;
                s.m.spec_proposed += prop_m;
                s.m.spec_accepted += a;
                s.m.spec_steps += 1u;
                spec_proposed_total_.fetch_add(prop_m, std::memory_order_relaxed);
                spec_accepted_total_.fetch_add(a, std::memory_order_relaxed);
                spec_steps_total_.fetch_add(1u, std::memory_order_relaxed);
                if (it.from_suffix) {
                    suffix_proposed_total_.fetch_add(it.m, std::memory_order_relaxed);
                    suffix_accepted_total_.fetch_add(a, std::memory_order_relaxed);
                    suffix_[s.slot]->record_outcome(it.m, a);
                }
                // [P19-W4] drafter statistics see the NEURAL prefix only (a tail extension is not the drafter's proposal).
                const uint32_t nm = it.tree ? it.chain_m : it.m - it.tail_tokens();  // [P25] tree: the drafter's chain
                const uint32_t na = std::min(it.acc_chain, nm);  // [P27-A] acc_chain == a except on a P27 tree branch win
                if (mtp_ && s.use_mtp) mtp_->note_verify(s.slot, nm, na);
                if (dflash_ && s.use_dflash && it.pl_bypass) {
                    // Prompt-lookup step: its own counters only (GPU-drafter stats and the acceptance EMA untouched).
                    const uint32_t pl_acc = std::min(a, it.pl_ok);
                    dflash_->note_bypass_verify(pl_acc);
                    uint32_t known_acc = 0u;
                    // [P28] a copy_hold step is not a P15 lookup: it never arms the P15 cooldown.
                    if (pl_mode_ == Qwen4PlBypassMode::Adaptive6 && it.p28 != Qwen4P28Kind::Hold &&
                        qwen4_pl_lookup_outcome(it.pl_n, it.pl_ok, a, &known_acc)) {
                        // [P15-W3] hysteresis: < kQ4PlMinAccept lookup tokens accepted => cool down the lookup. Only a
                        // KNOWN outcome counts (a hybrid-merged / truncated draft may leave the lookup's next token
                        // unverified).
                        if (known_acc < kQ4PlMinAccept) ++pl_cooldowns_;
                        qwen4_pl_hyst_record(s.pl_hyst, known_acc);
                    }
                    // [P23-W3] high-precision bypass cooldown, from a KNOWN outcome only (same rule as above).
                    if (it.p23_bypass && qwen4_pl_lookup_outcome(it.pl_n, it.pl_ok, a, &known_acc)) {
                        if (known_acc < kQ4P23MinAccept) ++p23_cooldowns_;
                        qwen4_p23_hyst_record(s.p23_hyst, known_acc);
                    }
                } else if (dflash_ && s.use_dflash) {
                    dflash_->note_verify(s.slot, nm, na);
                    // [P23-W3] a Round-2 draft feeds the single-block policies (trim EMA, adaptive cut) with its Round-1 part only, so
                    // their semantics stay "one block"; the Round-2 part is counted separately (diagnostics).
                    const uint32_t r1_cap = it.r2_ext && !it.from_suffix ? p23_k1_ : kQ4MaxVerifyRows;
                    // [P25] a tree step feeds the single-block policies with its chain (the drafter's proposal), accepted
                    // clamped to it (censored when the accepted path went through an alternative deeper than the chain).
                    const uint32_t vm     = it.tree ? it.chain_m : it.m;
                    const uint32_t m1     = std::min(vm, r1_cap);
                    const uint32_t a1     = std::min(std::min(it.acc_chain, vm), r1_cap);
                    if (it.r2_ext && !it.from_suffix) {
                        const uint32_t df_m = std::min(it.dflash_m, it.m), df_a = std::min({a, it.dflash_ok, df_m});
                        p23_r2_proposed_ += df_m > p23_k1_ ? df_m - p23_k1_ : 0u;
                        p23_r2_accepted_ += df_a > p23_k1_ ? df_a - p23_k1_ : 0u;
                    }
                    // [P28] a whole-window copy replaced DFlash2's draft: drafts past the first copy / DFlash2 divergence were never
                    // verified, so the single-block policies (easy-span EMA, trim EMA, adaptive cut) take no sample from it (a copy
                    // TAIL keeps DFlash2's own prefix verbatim: exact like a P19 tail extension, recorded as before).
                    const bool p28_whole = it.p28 == Qwen4P28Kind::Whole;
                    // [P23-W3] per-slot easy-span EMA (gated Round 2 / tail extension): pure, untrimmed DFlash2 steps only.
                    if ((p23_r2_ || p23_tail_) && !it.from_suffix && !it.trimmed && !it.p27_tree && !p28_whole) {
                        qwen4_p23_full_record(s.p23_conf, std::min(it.dflash_m, it.m), std::min(a, it.dflash_ok), p23_k1_);
                    } else if ((p23_r2_ || p23_tail_) && !it.from_suffix && (it.p27_trim || it.p27_tree)) {
                        // [P27-A] a shortened chain only yields an exact "Round 1 not full" sample (rejected inside the verified
                        // chain); without it the easy-span EMA would only ever see the confident (untrimmed) steps.
                        qwen4_p27_full_record_partial(s.p23_conf, vm, std::min(it.acc_chain, vm), p23_k1_);
                    }
                    // [P18-W3] feed the trim EMA with pure DFlash2 steps (it.m is the VERIFIED depth; a == it.m is censored).
                    if (!it.from_suffix && !p28_whole && it.dflash_m >= vm) qwen4_dflash_trim_record(s.df_trim, m1, a1);
                    // Adaptive-cut EMA: acceptance rate of the DFlash2-proposed portion only (suffix tokens excluded).
                    const uint32_t df_prop = std::min({it.dflash_m, vm, r1_cap});
                    if (df_prop > 0u && !p28_whole) {
                        const uint32_t df_acc = std::min({it.acc_chain, it.dflash_ok, df_prop});
                        const double   rate   = double(df_acc) / double(df_prop);
                        s.p29_acc.record(df_prop, df_acc, dflash_acc_ema_);
                        dflash_acc_ema_ = std::clamp(dflash_acc_ema_ + kQ4GateAlpha * (rate - dflash_acc_ema_), 0.0, 1.0);
                    }
                }
            } else {
                out[n_out++] = sampled_[it.row0];
            }
            if (p28_copy_) p28_record(s, it, a);  // [P28] copy_hold hysteresis (every step; a finishing request resets anyway)
            commits += n_out;
            const bool use_mtp = s.use_mtp;
            const bool use_df  = s.use_dflash;
            // [P18-W3 / P29] Early DFlash2 ingest (+ mode-2 async proposal prefetch): queued BEFORE `deliver()` so
            // ingest and the next step's proposal overlap the SSE write / suffix ingest / bookkeeping.
            bool df_ingested = false;
            const bool wf = n_out == 0u || will_finish(s, out.data(), n_out);
            if (use_df && s.use_dflash && qwen4_p29_early_ingest(p29_pipe_, df_early_ingest_p18(), wf)) {
                df_ingested = true;
                df_ingest_step(s, it, a, out[n_out - 1u], hint_staged);
                if (use_df && s.use_dflash && !p29_pf_meta_.valid && items_.size() == 1u) {
                    const uint32_t next_comp = s.completion + n_out;
                    const uint32_t next_L    = it.L + 1u + a;
                    const uint32_t rem_next  = s.req.sampling.max_tokens > next_comp ? s.req.sampling.max_tokens - next_comp : 0u;
                    const uint32_t room_next = cfg_.max_model_len > next_L + 1u ? cfg_.max_model_len - next_L - 1u : 0u;
                    const uint32_t m_cap_nxt = std::min(spec_k_, std::min(rem_next > 0u ? rem_next - 1u : 0u, room_next));
                    const uint32_t k_guess   = std::min(m_cap_nxt, gate_m_max(1u));
                    const bool     defer_ok  = dflash_->propose_deferrable() && dflash_->propose_deferrable_k(k_guess);
                    if (qwen4_p29_prefetch_eligible(p29_pipe_, items_.size() == 1u, is_plain_greedy(s.req.sampling), wf,
                                                    s.p28_hold.on, k_guess > 0u && defer_ok) &&
                        (s.req.sampling.ignore_eos || qwen4_stop_allowed(next_comp + 1u, s.req.sampling.min_tokens))) {
                        const int32_t next_anchor = out[n_out - 1u];
                        const float   cut_guess   = compute_dflash_cut(s, k_guess);
                        if (Status pfs = dflash_->propose_enqueue(s.slot, next_anchor, next_L, k_guess, cut_guess,
                                                                  s.req.sampling.ignore_eos, &p29_pf_tk_);
                            pfs.ok()) {
                            p29_pf_meta_.arm(s.slot, next_anchor, next_L, k_guess, cut_guess, s.req.sampling.ignore_eos);
                        }
                    }
                }
            }
            if (deliver(s, out.data(), n_out)) continue;  // finished: slot released (finish_seq reset the draft KV)
            if (use_df && s.use_dflash && !df_ingested) df_ingest_step(s, it, a, s.anchor, hint_staged);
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
        Q4E_TRY(qwen4_validate_prompt_tokens(toks, graph_->config().vocab_size, cfg_.max_model_len,
                                             /*allow_exact_max_len=*/true, "qwen4_engine"));
        const uint32_t N = uint32_t(toks.size());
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
    bool     pl_bypass_enabled_     = false;  // MAGNETO_Q4_DFLASH_PL_BYPASS != 0 and spec mode dflash
    // [P19-W4] MAGNETO_Q4_HYBRID_EXT_P19 (default 1, "0" off): tail prompt-lookup extension of a neural (DFlash2 / MTP) draft. Needs
    // the per-slot accepted history (`Seq::pl_hist`), maintained whenever this is on (bypass or not).
    bool     hybrid_ext_p19_        = false;
    uint64_t tail_ext_proposed_     = 0;      // [P19-W4] extension tokens proposed (diagnostics, worker-owned)
    uint64_t tail_ext_accepted_     = 0;      // [P19-W4] ... of which the target accepted
    Qwen4PlBypassMode pl_mode_      = Qwen4PlBypassMode::Off;  // [P15-W3] resolved bypass mode (Off unless dflash)
    uint64_t pl_cooldowns_          = 0;      // [P15-W3] adaptive-bypass cooldowns armed (diagnostics, worker-owned)
    // [P23-W3] MAGNETO_Q4_SPEC_BOOST_P23 engine half (resolved once in init(); see qwen4_verify_util.hpp (A) / (B) / (C)).
    bool     p23_r2_          = false;  // the drafter runs the confidence-gated chain (MAGNETO_Q4_SPEC_CHAIN2_CONF_P23)
    bool     p23_bypass_      = false;  // high-precision prompt-lookup bypass (MAGNETO_Q4_SPEC_HYB_P23, PL_BYPASS unset / 0)
    bool     p23_tail_        = false;  // gated tail extension (MAGNETO_Q4_SPEC_HYB_P23, MAGNETO_Q4_HYBRID_EXT_P19 unset)
    uint32_t p23_k1_          = 0;      // drafter single-block depth (block_size - 1)
    uint32_t p23_r2_cap_      = 0;      // deepest gated proposal (drafter chained_max_k)
    float    p23_min_full_    = kQ4P23DefMinFull;
    uint64_t p23_widened_     = 0;      // proposals asked for k > k1 (diagnostics, worker-owned)
    uint64_t p23_r2_drafts_   = 0;      // ... that came back deeper than the gate depth (Round 2 ran)
    uint64_t p23_r2_proposed_ = 0;      // Round-2 draft tokens verified
    uint64_t p23_r2_accepted_ = 0;      // ... of which the target accepted
    // [P25] dflash-tree (resolved once in init(); see qwen4_dflash.hpp [P25]).
    bool             tree_on_          = false;
    uint32_t         tree_nodes_       = kQ4DfTreeDefNodesP25;
    Qwen4DFlashDraft df_tab_{};                 // the current item's synchronous proposal (its top-16 table)
    bool             df_tab_valid_     = false;
    uint64_t         tree_steps_       = 0;     // verify steps run as a tree
    uint64_t         tree_accepted_    = 0;     // drafts accepted on tree steps
    uint64_t         tree_branch_wins_ = 0;     // tree steps whose accepted path left the linear chain
    // [P27-A] confidence-adaptive verify (resolved once in init(); see qwen4_verify_util.hpp [P27-A]). Counters are worker-owned.
    bool     p27_adapt_            = false;  // MAGNETO_Q4_DF_ADAPT_K_P27
    bool     p27_tree_             = false;  // MAGNETO_Q4_DF_TREE_P27 && !tree_on_
    bool     p27_tab_              = false;  // the proposal's top-16 table is fetched for P27
    uint32_t p27_nodes_            = kQ4P27TreeDefNodes;
    float    p27_tau_trim_         = kQ4P27DefTauTrim;
    float    p27_tau_split_        = kQ4P27DefTauSplit;
    float    p27_tau_alt_          = kQ4P27DefTauAlt;
    int      p29w4_bucket_         = 1;                    // [P29-W4] MAGNETO_Q4_DF_BUCKET_P29W4 (0 legacy trim, 1 / 2 bucket depth)
    float    p29w4_tau_low_        = kQ4P29W4DefTauLow;   // ... fast-bucket threshold
    float    p29w4_tau_r2_         = kQ4P29W4DefTauR2;    // ... R = 8 bucket tail threshold
    uint64_t p27_trim_steps_       = 0;  // linear steps verified below the proposed depth
    uint64_t p27_rows_saved_       = 0;  // verify rows dropped by those trims
    uint64_t p27_tree_steps_       = 0;  // compact trees built
    uint64_t p27_tree_alts_        = 0;  // runner-up nodes in them
    uint64_t p27_tree_accepted_    = 0;  // drafts accepted on P27 tree steps
    uint64_t p27_tree_branch_wins_ = 0;  // ... whose accepted path ended on a runner-up
    uint64_t p23_bypass_hits_ = 0;      // P23 lookup bypasses taken
    uint64_t p23_cooldowns_   = 0;      // P23 bypass cooldowns armed
    // [P28] lone-stream agreeing prompt-copy + tail hybrid (resolved once in init(); see qwen4_verify_util.hpp [P28]).
    bool     p28_copy_          = false;  // MAGNETO_Q4_DF_COPY_HYB_P28 && DFlash2 drafter && no MTP
    size_t   p28_window_        = kQ4P28DefWindow;
    uint64_t p28_whole_steps_   = 0;  // agreeing whole-window copy steps (worker-owned diagnostics)
    uint64_t p28_hold_steps_    = 0;  // copy_hold steps (GPU proposal bypassed)
    uint64_t p28_tail_steps_    = 0;  // DFlash2 drafts extended by the copy tail
    uint64_t p28_rows_          = 0;  // copy rows verified (whole / hold: every row; tail: the extension rows)
    uint64_t p28_accepted_      = 0;  // ... of which the target accepted
    uint64_t p28_hold_drops_    = 0;  // copy_hold dropped (miss / < 4 accepted / lookup miss / non-copy step)
    // [P29] gate / per-slot adapt cut / guarded copy hybrid / ingest+prefetch pipeline (resolved once in init()).
    bool                              p29_gate_      = false;
    int                               p29_adapt_cut_ = 1;
    int                               p29_copy_hyb_  = 1;
    int                               p29_pipe_      = 1;
    Qwen4P29PrefetchTicket            p29_pf_meta_{};
    Qwen4DFlashDrafter::ProposeTicket p29_pf_tk_{};
    ServerInfo server_info_;

    // worker-owned state
    std::vector<Seq>                    seqs_;
    std::vector<Seq*>                   dec_;   // decode candidates of the current step (capacity grows once)
    std::vector<Item>                   items_;
    std::vector<Qwen4SeqInput>          inputs_;
    std::vector<Qwen4PackedPrefillCand> prefill_cands_;
    std::vector<Qwen4PackedPrefillItem> prefill_plan_;
    std::vector<uint32_t>               prefill_pos0_;
    std::vector<uint8_t>                prefill_last_;
    std::vector<int32_t>                prefill_first_;
    std::vector<RowSpec>      rowspec_;
    std::vector<int32_t>      sampled_;
    // Reusable steady-state scratch for T > 0 target sampling & verify (eliminates per-row vocab heap allocations).
    std::vector<float>                 sampled_logits_buf_;
    armature::cache::TargetDistScratch target_dist_scratch_;
    armature::cache::SparseDist        target_dist_out_;
    std::vector<float>                 rej_lg_work_;
    std::vector<int32_t>               rej_tids_;
    std::vector<double>                rej_tprobs_;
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
    // DFlash2 v2 depth gate ([12-6]; one bucket per group size B) + how many group steps ran at each depth (diagnostics).
    Qwen4DFlashGate     df_gate_[kQ4GraphMaxRows + 1];
    Qwen4DFlashGateMode df_gate_mode_ = Qwen4DFlashGateMode::V2;
    uint64_t            df_depth_steps_[kQ4MaxSpecRows + 1] = {};
    uint64_t            df_trim_rows_saved_ = 0;  // [P18-W3] verify rows skipped by the acceptance-aware trim (diagnostics)
    uint32_t   df_spec_max_batch_ = kDFlashMaxBatch;  // [P17-W2] max concurrent DFlash2-speculating requests
    bool       df_w2_opt_         = true;             // [P17-W2] MAGNETO_Q4_DFLASH_W2_OPT (host trims; false = pre-W2 path)
    // [P17-W2] deferred (enqueue / collect) DFlash2 proposals of the current group step
    struct DfPending {
        uint32_t                          item = 0;  // index into items_
        Qwen4DFlashDrafter::ProposeTicket tk{};
        uint32_t                          k = 0, df_cap = 0, h_cap = 0;
    };
    std::array<DfPending, Qwen4DFlashDrafter::kMaxPendingProposals> df_pend_{};
    uint32_t                                                        df_pend_n_ = 0;
    bool                                                            df_defer_  = false;
    bool                                                            df_trim_b1_ = false;  // [P18-W3] current group has exactly 1 sequence
    bool                                                            df_trim_gate_ok_ = true;  // [P18-W3] gate is not calibrating this step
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
    if (probe.kind != CheckpointKind::HfSafetensors && probe.kind != CheckpointKind::Fitq &&
        probe.kind != CheckpointKind::Fitq2) {
        return unsupported("qwen4 loads HF safetensors, FITQ, or FITQ 2.0 checkpoints (got " +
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
