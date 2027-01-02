#pragma once

// models/qwen4/src/qwen4_verify_util.hpp — Pure C++20 speculative-verify commit sizing helpers.
// Keeps `Qwen4StatePool::commit_verify(slot, rows_kept)` bounded so an early EOS / stop / length
// truncation inside `deliver()` never commits post-terminal tokens or exceeds `prompt + gen_tokens`
// when `finish_seq()` captures into `Qwen4PrefixCache`.

#include "qwen4/constants.hpp"
#include "qwen4_state.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace magneto::qwen4 {

struct Qwen4PackedPrefillCand {
    uint32_t seq_idx   = 0;
    uint64_t order     = 0;
    uint32_t remaining = 0;
};

struct Qwen4PackedPrefillItem {
    uint32_t seq_idx = 0;
    uint32_t count   = 0;
    uint32_t tok_off = 0;
};

// Packs waiting prefill sequences in FIFO `order` up to `chunk_budget` total tokens and `max_seqs` segments.
// The final packed candidate is truncated cleanly to fit the remaining token budget.
inline void qwen4_plan_packed_prefill(std::vector<Qwen4PackedPrefillCand>& cands,
                                      uint32_t chunk_budget,
                                      uint32_t max_seqs,
                                      std::vector<Qwen4PackedPrefillItem>* out) {
    out->clear();
    if (chunk_budget == 0u || max_seqs == 0u || cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Qwen4PackedPrefillCand& a, const Qwen4PackedPrefillCand& b) {
        return a.order < b.order;
    });
    uint32_t budget  = chunk_budget;
    uint32_t tok_off = 0u;
    for (const Qwen4PackedPrefillCand& c : cands) {
        if (out->size() >= max_seqs || budget == 0u) break;
        if (c.remaining == 0u) continue;
        const uint32_t n = std::min(c.remaining, budget);
        out->push_back(Qwen4PackedPrefillItem{c.seq_idx, n, tok_off});
        tok_off += n;
        budget -= n;
    }
}

// `min_tokens = N`: the first N generated tokens are never stop tokens. `gen` is the 1-based index of the token under
// test. The ONE definition shared by the stop rule, the stop-token mask and the speculation gates.
constexpr bool qwen4_stop_allowed(uint32_t gen, uint32_t min_tokens) noexcept { return gen > min_tokens; }

// Returns how many leading tokens of `toks[0..n)` `deliver()` will consume before stopping on EOS,
// `stop_token_ids`, `max_tokens`, or `max_model_len` (mirrors `Qwen4Engine::deliver()` exactly).
inline uint32_t count_deliverable_tokens(const int32_t* toks,
                                         uint32_t       n,
                                         uint32_t       cur_completion,
                                         uint32_t       prompt_tokens,
                                         uint32_t       max_model_len,
                                         const SamplingParams& sp) noexcept {
    uint32_t gen  = cur_completion;
    uint32_t used = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t t = toks[i];
        ++gen;
        ++used;
        bool stop = false;
        if (!sp.ignore_eos && qwen4_stop_allowed(gen, sp.min_tokens)) {
            stop = (t == kTokImEnd || t == kTokEndOfText) ||
                   std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end();
        }
        if (stop || gen >= sp.max_tokens || prompt_tokens + gen >= max_model_len) break;
    }
    return used;
}

// Rows to retain via `commit_verify(slot, rows_kept)`: row 0 is the anchor already counted in
// `s.gen_tokens` from the previous step, rows 1..accepted are draft tokens `d_0..d_{accepted-1}`.
// Clamping to `n_emit + 1` ensures `pool.seq_len = L + rows_kept <= L + 1 + n_emit = full.size()`
// while never exceeding `accepted + 1` (the verified rows whose KV/state succeeded).
constexpr uint32_t verify_commit_rows(uint32_t accepted, uint32_t n_emit) noexcept {
    const uint32_t verified = accepted + 1u;
    const uint32_t emitted  = n_emit + 1u;
    return verified < emitted ? verified : emitted;
}

// Per-request speculative admission gate: even `suffix` stays off under burst concurrency (`admit_demand >
// spec_max_batch`) so high-concurrency requests never speculate during tail drain.
constexpr bool qwen4_request_spec_allowed(bool     spec_enabled,
                                          bool     has_drafter,
                                          bool     greedy,
                                          uint32_t admit_demand,
                                          uint32_t spec_max_batch) noexcept {
    return spec_enabled && has_drafter && greedy && admit_demand <= spec_max_batch;
}

// Per-step decode-group gate keyed by total active slots (not just `dec.size()`) so staggered prefill completion
// inside a high-concurrency burst never treats an early-finishing slot as a solo `c <= 2` speculative step.
constexpr bool qwen4_spec_batch_allowed(uint32_t active_seqs,
                                        uint32_t spec_max_batch,
                                        uint32_t spec_k) noexcept {
    return active_seqs <= spec_max_batch && spec_k > 0u;
}

struct Qwen4HybridMergeResult {
    std::array<int32_t, kQ4MaxSpecRows> ids{};
    uint32_t                            count       = 0;
    bool                                from_suffix = false;
};

// Combines Stage-1 neural drafts (`neural_ids[0..nd)`) with Stage-0 online suffix prompt-lookup drafts
// (`suffix_ids[0..ns)`), capping output length at `min(cap, kQ4MaxSpecRows)`:
//  1. Agreement (`nd > 0 && ns > 0 && suffix_ids[0] == neural_ids[0]`):
//     when `ns > nd`, extend using `suffix_ids[0..min(ns, cap))` (`from_suffix = true`);
//     otherwise keep the neural drafts (`from_suffix = false`).
//  2. Neural-only (`nd > 0` without first-token agreement): keep neural drafts (never override with unconfirmed copy).
//  3. Neural abstained (`nd == 0`) with strong suffix match (`ns >= confident_fallback_len`): use suffix drafts.
//  4. Otherwise: empty draft (`count = 0`).
inline Qwen4HybridMergeResult qwen4_hybrid_merge_drafts(const int32_t* neural_ids,
                                                        uint32_t       nd,
                                                        const int32_t* suffix_ids,
                                                        uint32_t       ns,
                                                        uint32_t       cap,
                                                        uint32_t       confident_fallback_len = 4u) noexcept {
    Qwen4HybridMergeResult res;
    cap = std::min<uint32_t>(cap, kQ4MaxSpecRows);
    if (cap == 0u) return res;
    if (nd > 0u && ns > 0u && suffix_ids[0] == neural_ids[0]) {
        if (ns > nd) {
            res.count       = std::min(ns, cap);
            res.from_suffix = true;
            for (uint32_t i = 0u; i < res.count; ++i) res.ids[i] = suffix_ids[i];
        } else {
            res.count       = std::min(nd, cap);
            res.from_suffix = false;
            for (uint32_t i = 0u; i < res.count; ++i) res.ids[i] = neural_ids[i];
        }
        return res;
    }
    if (nd > 0u) {
        res.count       = std::min(nd, cap);
        res.from_suffix = false;
        for (uint32_t i = 0u; i < res.count; ++i) res.ids[i] = neural_ids[i];
        return res;
    }
    if (ns >= confident_fallback_len) {
        res.count       = std::min(ns, cap);
        res.from_suffix = true;
        for (uint32_t i = 0u; i < res.count; ++i) res.ids[i] = suffix_ids[i];
    }
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// [P19-W3] Hybrid TAIL extension (`MAGNETO_Q4_HYBRID_EXT_P19`, default ON, "0" disables; read once per process).
//
// A neural draft that stopped early (`0 < nd < cap`: confidence cut / EOS-free selector stop / a short block) leaves verify rows
// unused. The caller queries its online suffix / prompt-lookup index with the last 1..kQ4HybridExtMaxKey tokens of the
// candidate sequence [anchor, neural_ids[0..nd)] (i.e. the context ENDING at the last neural draft) and passes the
// continuation it found as `ext_ids[0..n_ext)`. This helper appends that continuation after the neural draft:
//   out = [neural_ids[0..nd), ext_ids[0..m)],  m = min(n_ext, cap' - nd),  cap' = min(cap, kQ4MaxSpecRows).
// Exact bounds (all pinned by the CPU tests):
//   * the output always starts with neural_ids[0..min(nd, cap')) verbatim; nothing neural is ever replaced or reordered;
//   * count <= cap' (<= 15); ext tokens appear only after ALL nd neural tokens (never interleaved / never when nd >= cap');
//   * nd == 0 (the drafter abstained: use `qwen4_hybrid_merge_drafts`' fallback instead), nd >= cap', !enabled,
//     ext_ids == nullptr or n_ext == 0  => out == the neural draft clipped to cap' (extended == 0);
//   * `from_suffix` is never set here (the leading token is neural); `extended` = m.
// T = 0 parity: extension only adds draft rows; the target verifies every row and emits only its own tokens.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4HybridExtMaxKey = 4u;  // longest tail key (in tokens) the caller matches the context on

struct Qwen4HybridExtResult {
    std::array<int32_t, kQ4MaxSpecRows> ids{};
    uint32_t                            count    = 0;  // nd' + extended
    uint32_t                            extended = 0;  // ext tokens appended
};

constexpr Qwen4HybridExtResult qwen4_hybrid_extend_tail(const int32_t* neural_ids, uint32_t nd, const int32_t* ext_ids,
                                                        uint32_t n_ext, uint32_t cap, bool enabled = true) noexcept {
    Qwen4HybridExtResult res{};
    cap = std::min<uint32_t>(cap, kQ4MaxSpecRows);
    if (neural_ids == nullptr) nd = 0u;
    const uint32_t keep = std::min(nd, cap);
    for (uint32_t i = 0u; i < keep; ++i) res.ids[i] = neural_ids[i];
    res.count = keep;
    if (!enabled || nd == 0u || nd >= cap || ext_ids == nullptr || n_ext == 0u) return res;
    const uint32_t m = std::min(n_ext, cap - nd);
    for (uint32_t i = 0u; i < m; ++i) res.ids[nd + i] = ext_ids[i];
    res.count    = nd + m;
    res.extended = m;
    return res;
}

// Tail key for the caller's index query: the last `want` (clamped to [1, kQ4HybridExtMaxKey]) tokens of
// [anchor, neural_ids[0..nd)], written oldest first to `key`. Returns the key length (<= 1 + nd).
constexpr uint32_t qwen4_hybrid_ext_tail_key(int32_t anchor, const int32_t* neural_ids, uint32_t nd, uint32_t want,
                                             int32_t* key) noexcept {
    if (key == nullptr) return 0u;
    if (neural_ids == nullptr) nd = 0u;
    want             = std::clamp<uint32_t>(want, 1u, kQ4HybridExtMaxKey);
    const uint32_t n = std::min<uint32_t>(want, nd + 1u);  // sequence length is nd + 1 (anchor first)
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t s = nd + 1u - n + i;  // index into [anchor, neural_ids..]
        key[i]           = s == 0u ? anchor : neural_ids[s - 1u];
    }
    return n;
}

// Opt-in env parse ("1" enables; pruned default OFF), local to this header so it does not pull in the drafter / graph headers.
constexpr bool qwen4_hybrid_ext_parse_env(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
inline bool qwen4_hybrid_ext_p19() noexcept {
    static const bool v = qwen4_hybrid_ext_parse_env(std::getenv("MAGNETO_Q4_HYBRID_EXT_P19"));
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// [P23-W3] Speculation boost: ENGINE-side host policy (`MAGNETO_Q4_SPEC_BOOST_P23` and its sub-flags are declared in
// qwen4_dflash.hpp next to the drafter half). Everything below is pure, allocation-free and CPU-tested
// (`models/qwen4/tests/test_p23_w3_spec.inc`). T = 0 parity never depends on any of it: these helpers only choose WHICH
// draft tokens get verified; the target accepts a draft row only when it equals its own argmax and emits target tokens.
//
// (A) Confidence-gated Round 2 (`MAGNETO_Q4_SPEC_CHAIN2_CONF_P23`). The drafter decides per proposal ON THE HOST, after Round
//     1's download, whether a second DFlash2 block runs (see the drafter notes). The engine additionally keeps, per slot, an
//     EMA of "Round 1 was accepted in full" (`Qwen4P23SlotConf`). Break-even at the Step-0 T_verify(M) curve (1x: M = 8 ->
//     14.3 ms, M = 15 ~= 20.7 ms, + ~1.2 ms Round-2 drafter, ~3.4 ms per token) needs >= ~2.2 extra accepted tokens per
//     triggered step, and Round-2 tokens only count when all k1 Round-1 tokens were accepted: so the slot must be in an
//     "easy span" (full-accept EMA >= `min_full`) AND the gate must already be drafting the full single-block depth.
//     No history (ema < 0) => allowed (the drafter's own confidence probe still gates the step).
// (B) High-precision prompt-lookup bypass (`MAGNETO_Q4_SPEC_HYB_P23`, only when MAGNETO_Q4_DFLASH_PL_BYPASS is unset / 0):
//     the adaptive 6-gram lookup triggers only with match_len >= kQ4P23MinMatch (8) AND a draft at least as deep as the GPU
//     proposal it replaces; a bypass that verified < kQ4P23MinAccept (3) lookup tokens cools the lookup down for
//     kQ4P23CooldownSteps (8) draft opportunities (stricter than the P15 adaptive mode that dipped `lru`).
// (C) Gated tail extension (same sub-flag, only when MAGNETO_Q4_HYBRID_EXT_P19 is unset): a neural draft is extended only when
//     it is FULL (the drafter never stopped early), the tail match is >= kQ4P23MinMatch long, it is not a Round-2 draft, and
//     the slot is in an easy span (same EMA as (A)): the P19 extension helped `code` but hurt `edit` when the suffix diverged.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4P23MinMatch      = 8u;     // (B) / (C): minimum longest-match length
inline constexpr uint32_t kQ4P23MinAccept     = 3u;     // (B): a bypass verifying fewer lookup tokens arms the cooldown
inline constexpr uint32_t kQ4P23CooldownSteps = 8u;     // (B): draft opportunities skipped after a bad bypass
inline constexpr float    kQ4P23FullAlpha     = 0.25f;  // (A) / (C): EMA weight of one full-accept sample
inline constexpr float    kQ4P23DefMinFull    = 0.60f;  // (A) / (C): default easy-span threshold
inline constexpr float    kQ4P23DefTau        = 0.85f;  // (A): default cumulative-confidence threshold of the Round-1 probe

// Decimal unit-interval parse ("0.85", ".9", "1", "0"): unset / empty / malformed / out of [0, 1] => `def`. Pure (constexpr).
constexpr float qwen4_p23_parse_unit(const char* s, float def) noexcept {
    if (s == nullptr || s[0] == '\0') return def;
    double   v     = 0.0;
    double   scale = 1.0;
    bool     frac  = false;
    uint32_t digits = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p == '.') {
            if (frac) return def;
            frac = true;
            continue;
        }
        if (*p < '0' || *p > '9') return def;
        if (++digits > 9u) return def;
        if (frac) {
            scale *= 0.1;
            v += double(*p - '0') * scale;
        } else {
            v = v * 10.0 + double(*p - '0');
        }
    }
    if (digits == 0u || v > 1.0) return def;
    return float(v);
}

// (A) / (C): per-slot "the drafter's Round 1 was accepted in full" EMA (value-initialized with the request).
struct Qwen4P23SlotConf {
    float full_ema = -1.0f;  // < 0: no observation yet
};

// One verified pure-DFlash2 step: `df_m` = tokens the drafter proposed (Round 1 + Round 2), `df_ok_acc` = leading drafter
// tokens the target accepted (min(accepted, dflash_ok)), `k1` = single-block depth. Round 1 is "full" when every one of its
// min(df_m, k1) tokens was accepted. No-op for df_m == 0 / k1 == 0 (nothing drafted / bad config).
constexpr void qwen4_p23_full_record(Qwen4P23SlotConf& c, uint32_t df_m, uint32_t df_ok_acc, uint32_t k1) noexcept {
    if (df_m == 0u || k1 == 0u) return;
    const uint32_t need   = df_m < k1 ? df_m : k1;
    const float    sample = df_ok_acc >= need ? 1.0f : 0.0f;
    c.full_ema            = c.full_ema < 0.0f ? sample : c.full_ema + kQ4P23FullAlpha * (sample - c.full_ema);
}

// Easy span? No history => true (optimistic; the drafter's confidence probe still gates every Round 2).
constexpr bool qwen4_p23_easy_span(const Qwen4P23SlotConf& c, float min_full) noexcept {
    return !(c.full_ema >= 0.0f) || c.full_ema >= min_full;
}

// (A) Depth requested from the drafter. `gate_k` = the (B, m) gate's depth for this step (already <= the remaining budget),
// `k1` = single-block depth, `r2_cap` = the drafter's chained cap (2 k1 capped at 15), `max_rem` = remaining verify budget
// (tokens still allowed after the anchor), `allowed` = drafter can chain && slot is in an easy span && synchronous proposal.
// Widens to min(r2_cap, max_rem, kQ4MaxSpecRows) only when the gate already drafts the full block (gate_k >= k1) and that is
// strictly deeper; otherwise returns gate_k unchanged.
constexpr uint32_t qwen4_p23_widen_k(uint32_t gate_k, uint32_t k1, uint32_t r2_cap, uint32_t max_rem, bool allowed) noexcept {
    if (!allowed || k1 == 0u || gate_k < k1) return gate_k;
    uint32_t w = r2_cap < max_rem ? r2_cap : max_rem;
    if (w > kQ4MaxSpecRows) w = kQ4MaxSpecRows;
    return w > gate_k ? w : gate_k;
}

// (B) High-precision bypass trigger: a lookup hit of `n` tokens with common-suffix length `match_len` replaces a GPU proposal
// of depth `k` only when match_len >= min_match and n >= k (never a shallower draft than the drafter would have produced).
constexpr bool qwen4_p23_bypass_ok(uint32_t match_len, uint32_t n, uint32_t k, uint32_t min_match) noexcept {
    return k > 0u && n > 0u && match_len >= min_match && n >= k;
}

// (B) Per-slot cooldown of the P23 bypass (lives in the engine's per-request state; value-initialized per request).
struct Qwen4P23Hyst {
    uint32_t cool = 0;
};
// Called EXACTLY ONCE per draft opportunity that would try the lookup. true => try it now.
constexpr bool qwen4_p23_hyst_try(Qwen4P23Hyst& h) noexcept {
    if (h.cool > 0u) {
        --h.cool;
        return false;
    }
    return true;
}
// Known verify outcome of a bypassed step (`accepted` lookup tokens).
constexpr void qwen4_p23_hyst_record(Qwen4P23Hyst& h, uint32_t accepted) noexcept {
    if (accepted < kQ4P23MinAccept) h.cool = kQ4P23CooldownSteps;
}

// (C) Gated tail extension of a neural draft: `neural_full` = the drafter returned every requested token (n == k),
// `r2_draft` = the draft already holds Round-2 tokens, `easy` = qwen4_p23_easy_span, `match_len` = the tail lookup's match.
constexpr bool qwen4_p23_tail_ok(uint32_t match_len, bool neural_full, bool r2_draft, bool easy, uint32_t min_match) noexcept {
    return neural_full && !r2_draft && easy && match_len >= min_match;
}

// =====================================================================================================================
// [P27-A] Confidence-adaptive DFlash2 speculation (pure host, allocation-free; CPU-tested in `test_p27a_spec.inc`).
//
// Motivation (tatooine EXL3-INT8-3.4bpw-moe, TP = 2, Phase 26 baseline #19595): a fixed k = 7 (R = 8) verify costs ~10.6 ms of
// the ~11.8 ms step, and the unconditional P25 tree (R = 10 / 12 / 16 on EVERY step) raised accept_len yet LOST tok/s because
// it crossed the M = 8 verify tile even when positions 0..2 were already certain (nothing to branch on) or hopeless (nothing
// worth verifying deep). P27 decides per step, from the proposal's own top-16 table (`Qwen4DFlashDraft::cand_ids /
// cand_logits`, already fetched behind the proposal's single synchronize; greedy `probs[]` are all 1.0 and carry no signal):
//
// (A) MAGNETO_Q4_DF_ADAPT_K_P27 (default 1; "0" disables): per-position confidence p_r = softmax(softcap(top-16 logits of row
//     r))[d_r], i.e. the TARGET-HEAD (`cand_base`) probability of the selector's pick d_r (absent from its row => the row
//     minimum, as the P25 builder does), and the cumulative c_r = prod_{j <= r} p_j (the probability that draft r is accepted if
//     the rows were calibrated). Verify depth m' = #{r : c_r >= tau_trim} clamped to [min(m, kQ4P27MinDepth), m]
//     (`qwen4_p27_adapt_depth`): monotone in tau and in every p_r, never deeper than the proposal, never 0 for a non-empty
//     draft. Rows past the table are never trimmed unless a known row already failed. NOTE: the selector stops drafting where
//     ITS cumulative confidence drops below the proposal cut (0.30 by default). Its scores are cand_base PLUS the low-rank
//     hidden-projection / codebook term, so its confidence is NOT the table softmax in production; only with that term zero
//     (the GPU test's degenerate case) is "tau_trim <= cut => no-op" exact. tau_trim (default 0.40) is meant as the stricter,
//     verify-side threshold. Every tau default and kQ4P27FixedRows are UNCALIBRATED starting points for the tatooine sweep.
//     Graph keys: every linear verify R = 1 + m' with 2 <= R <= 1 + spec_rows is already captured by `prewarm_graphs` (B = 1,
//     `qwen4_p27_linear_rows_prewarmed`), so a trim never lands on an unwarmed shape.
//     Sub-knob MAGNETO_Q4_DF_CHAIN2_P27 (default 1, effective only with (A) on): the confidence-gated 2-block chain. The drafter
//     runs the P23 split chain (Round 1 = the plain k1 proposal graph, Round 2 = its own graph; TP = 1 AND TP = 2 with the P2P
//     head: each paired graph holds exactly one P2P exchange, so `p2p_replay_recover` stays exact) but decides Round 2 on the
//     HOST from Round 1's table (`qwen4_p27_r2_decide`: c_{k1-1} >= tau_chain2) instead of the extra probe selector launch,
//     and also downloads Round 2's table, so (A) trims the chained window by the same cumulative confidence (R in [3, 15]).
// (B) MAGNETO_Q4_DF_TREE_P27 (default 1; inert while MAGNETO_Q4_DF_TREE_P25=1 / `--spec dflash-tree` own the tree): a compact
//     conditional tree. Fires only when an early position r <= kQ4P27SplitMaxPos is a genuine fork (p_r < tau_split AND the
//     runner-up has p >= tau_alt). Nodes are the best-first (score = path probability) selection of the drafter chain and the
//     fork rows' runner-ups under a FIXED node budget N (MAGNETO_Q4_DF_TREE_NODES_P27, default 8, [4, 12]): exactly one tree
//     shape exists, it is the one `prewarm_graphs` captures (`tree_prewarm_nodes` = N). Runner-ups are leaves (they displace
//     the least likely chain tail), and the tree is used only when its expected committed tokens per verify-cost unit beat the
//     (trimmed) linear window's: (1 + E_tree) / (F + N) > (1 + E_lin) / (F + 1 + m') with F = kQ4P27FixedRows.
//
// T = 0 parity is structural: P27 only chooses WHICH draft rows are verified; the target accepts a node only when it equals
// its own argmax after the node's root path (`qwen4_tree_greedy_walk`, no duplicate siblings) and emits only target tokens.
// T > 0 / min_tokens / B >= 2 / prompt-lookup / suffix / tail-extended steps never reach P27 (`qwen4_p27_plan`).
// =====================================================================================================================
inline constexpr uint32_t kQ4P27TopK          = 16u;                // == kQ4DfTreeTopK (static_assert in qwen4_dflash.hpp)
inline constexpr uint32_t kQ4P27MaxRows       = kQ4MaxVerifyRows;   // table rows per proposal (== kMaxDraftTokens)
inline constexpr uint32_t kQ4P27MinDepth      = 2u;                 // (A) never trims a draft below 2 rows (or its own depth)
inline constexpr uint32_t kQ4P27SplitMaxPos   = 3u;                 // (B) forks only at draft positions 0 .. 3
inline constexpr uint32_t kQ4P27MaxAltsPerRow = 3u;                 // (B) runner-ups kept per fork row
inline constexpr uint32_t kQ4P27TreeDefNodes  = 8u;                 // (B) R = 8: the untrimmed k = 7 window's tile class
inline constexpr uint32_t kQ4P27TreeMinNodes  = 4u;
inline constexpr uint32_t kQ4P27TreeMaxNodes  = 12u;                // (B) R <= 12
inline constexpr uint32_t kQ4P27NoFork        = 0xFFFFFFFFu;
inline constexpr float    kQ4P27DefTauTrim    = 0.40f;              // (A) > the default selector cut 0.30
inline constexpr float    kQ4P27DefTauChain2  = 0.90f;              // (A) chain2: stricter than P23's (pruned) 0.85
inline constexpr float    kQ4P27DefTauSplit   = 0.60f;              // (B) fork: chain token below this
inline constexpr float    kQ4P27DefTauAlt     = 0.15f;              // (B) runner-up at least this
// (B) per-step fixed cost in verify-row units (drafter ~1.1 ms + the target's row-independent work vs ~0.7-0.9 ms per extra
// MoE verify row, from the R = 8 -> 10.6 ms verify of #19595). Estimate: retune with the R sweep on tatooine.
inline constexpr float    kQ4P27FixedRows     = 8.0f;
static_assert(kQ4P27TreeMaxNodes <= kQ4MaxVerifyRows && kQ4P27TreeDefNodes >= kQ4P27TreeMinNodes &&
                  kQ4P27TreeDefNodes <= kQ4P27TreeMaxNodes,
              "P27: the compact tree fits one verify window");

// ---- knobs (each read ONCE per process => HipGraph keys are process-invariant; test overrides win) ----------------------
namespace detail_p27 {
inline std::atomic<int>& adapt_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& chain2_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& tree_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
constexpr int norm_override(int mode) noexcept { return mode < 0 ? -1 : (mode != 0 ? 1 : 0); }
}  // namespace detail_p27

// Default-ON flag rule: unset / empty / anything not starting with '0' => ON.
constexpr bool qwen4_p27_flag_on(const char* s) noexcept { return s == nullptr || s[0] == '\0' || s[0] != '0'; }
// Opt-in flag rule (pruned Gate 1A defaults): non-empty and not starting with '0' => ON (unset / empty => OFF).
constexpr bool qwen4_p27_opt_in_on(const char* s) noexcept { return s != nullptr && s[0] != '\0' && s[0] != '0'; }
// MAGNETO_Q4_DF_TREE_NODES_P27: decimal node budget; unset / empty / non-digit => default; clamped to [4, 12].
constexpr uint32_t qwen4_p27_parse_nodes(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return kQ4P27TreeDefNodes;
    uint32_t v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kQ4P27TreeDefNodes;
        v = v * 10u + uint32_t(*p - '0');
        if (v > 1000u) v = 1000u;
    }
    return v < kQ4P27TreeMinNodes ? kQ4P27TreeMinNodes : (v > kQ4P27TreeMaxNodes ? kQ4P27TreeMaxNodes : v);
}
// Tri-state env flag: unset / empty => -1 (not set: the caller's default applies), starts with '0' => 0, anything else => 1.
constexpr int qwen4_p29w4_env_tri(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return -1;
    return s[0] != '0' ? 1 : 0;
}

// ---- [P29-W4] bucket-aware adaptive verify depth: knobs (the depth function itself follows `qwen4_p27_adapt_depth`) ---------------
// MAGNETO_Q4_DF_BUCKET_P29W4 in {0, 1, 2} (default 1; anything else => 1; read once per process, test override wins):
//   0  legacy P27 trim (`qwen4_p27_adapt_depth`, tau = MAGNETO_Q4_DF_ADAPT_TAU_P27).
//   1  bucket-aware depth (`qwen4_p29w4_adapt_depth`) whenever (A) MAGNETO_Q4_DF_ADAPT_K_P27 is on (it stays opt-in).
//   2  mode 1 + (A) and its chain2 sub-knob default ON (chain2 tau default kQ4P29W4DefTauChain2 = 0.80 unless
//      MAGNETO_Q4_DF_CHAIN2_TAU_P27 is set). An EXPLICIT MAGNETO_Q4_DF_ADAPT_K_P27=0 / MAGNETO_Q4_DF_CHAIN2_P27=0 still wins.
//      Folded into `qwen4_df_adapt_k_p27` / `qwen4_df_chain2_p27` / `qwen4_df_chain2_tau_p27` below so the drafter (chain2 at create),
//      the graph spec-row sizing (`p27_chained_cap`) and the engine all see one consistent decision.
// MAGNETO_Q4_DF_BUCKET_TAU_LOW_P29W4 (default 0.15) / MAGNETO_Q4_DF_BUCKET_TAU_R2_P29W4 (default 0.25): decimal, clamped to [0, 1];
// unset / empty / malformed => default. All UNCALIBRATED (tatooine sweep).
inline constexpr float    kQ4P29W4DefTauLow     = 0.15f;  // fast bucket: cumulative confidence below this => R <= 4 verify
inline constexpr float    kQ4P29W4DefTauR2      = 0.25f;  // R = 8 bucket: tail rows (index >= 7) kept while cum >= this
inline constexpr float    kQ4P29W4DefTauChain2  = 0.80f;  // mode 2: chain2 tau default (MAGNETO_Q4_DF_CHAIN2_TAU_P27 unset)
inline constexpr uint32_t kQ4P29W4FastBucketMax = 3u;     // m <= 3 (R <= 4) is the only depth class cheaper than R = 8
inline constexpr uint32_t kQ4P29W4BaseBucket    = 7u;     // m = 4 .. 7 (R = 5 .. 8) all run the full R = 8 kernel
inline constexpr int      kQ4P29W4MaxMode       = 2;

// "0" / "1" / "2" => that mode, anything else => 1.
constexpr int qwen4_p29w4_parse_mode(const char* s) noexcept {
    if (s != nullptr && s[0] >= '0' && s[0] <= '2' && s[1] == '\0') return int(s[0] - '0');
    return 1;
}
// Decimal "d[.d*]" / ".d+" (<= 9 digits) clamped to [0, 1]; unset / empty / malformed => def.
constexpr float qwen4_p29w4_parse_tau(const char* s, float def) noexcept {
    if (s == nullptr || s[0] == '\0') return def;
    double   v      = 0.0;
    double   scale  = 1.0;
    bool     frac   = false;
    uint32_t digits = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p == '.') {
            if (frac) return def;
            frac = true;
            continue;
        }
        if (*p < '0' || *p > '9') return def;
        if (++digits > 9u) return def;
        if (frac) {
            scale *= 0.1;
            v += double(*p - '0') * scale;
        } else {
            v = v * 10.0 + double(*p - '0');
        }
    }
    if (digits == 0u) return def;
    return v > 1.0 ? 1.0f : float(v);
}

namespace detail_p29w4 {
inline std::atomic<int>& bucket_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
// 0 / 1 / 2 pass through, everything else => -1 (env / default).
constexpr int norm_mode_override(int mode) noexcept { return (mode < 0 || mode > kQ4P29W4MaxMode) ? -1 : mode; }
}  // namespace detail_p29w4

inline void qwen4_set_df_bucket_p29w4_override_for_test(int mode) noexcept {
    detail_p29w4::bucket_override().store(detail_p29w4::norm_mode_override(mode), std::memory_order_relaxed);
}
inline int qwen4_df_bucket_p29w4_mode() noexcept {
    const int ov = detail_p29w4::bucket_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int v = qwen4_p29w4_parse_mode(std::getenv("MAGNETO_Q4_DF_BUCKET_P29W4"));
    return v;
}
inline float qwen4_df_bucket_tau_low_p29w4() noexcept {
    static const float v = qwen4_p29w4_parse_tau(std::getenv("MAGNETO_Q4_DF_BUCKET_TAU_LOW_P29W4"), kQ4P29W4DefTauLow);
    return v;
}
inline float qwen4_df_bucket_tau_r2_p29w4() noexcept {
    static const float v = qwen4_p29w4_parse_tau(std::getenv("MAGNETO_Q4_DF_BUCKET_TAU_R2_P29W4"), kQ4P29W4DefTauR2);
    return v;
}

// Test overrides (host only; -1 = env / default, 0 = off, else on). Drafter-side flags take effect for drafters created AFTERWARDS.
inline void qwen4_set_df_adapt_k_p27_override_for_test(int mode) noexcept {
    detail_p27::adapt_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
inline void qwen4_set_df_chain2_p27_override_for_test(int mode) noexcept {
    detail_p27::chain2_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
inline void qwen4_set_df_tree_p27_override_for_test(int mode) noexcept {
    detail_p27::tree_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
// Opt-in (unset / empty => OFF) except under MAGNETO_Q4_DF_BUCKET_P29W4=2, where unset / empty => ON; an explicit "0..." always wins.
inline bool qwen4_df_adapt_k_p27() noexcept {
    const int ov = detail_p27::adapt_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int v = qwen4_p29w4_env_tri(std::getenv("MAGNETO_Q4_DF_ADAPT_K_P27"));
    return v >= 0 ? v != 0 : qwen4_df_bucket_p29w4_mode() >= 2;
}
// The chain2 sub-knob is only effective while (A) is on. Same [P29-W4] mode-2 default rule as (A).
inline bool qwen4_df_chain2_p27() noexcept {
    if (!qwen4_df_adapt_k_p27()) return false;
    const int ov = detail_p27::chain2_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int v = qwen4_p29w4_env_tri(std::getenv("MAGNETO_Q4_DF_CHAIN2_P27"));
    return v >= 0 ? v != 0 : qwen4_df_bucket_p29w4_mode() >= 2;
}
// The engine additionally keeps (B) off while the P25 tree is on (MAGNETO_Q4_DF_TREE_P25=1 or `--spec dflash-tree`).
inline bool qwen4_df_tree_p27() noexcept {
    const int ov = detail_p27::tree_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_p27_opt_in_on(std::getenv("MAGNETO_Q4_DF_TREE_P27"));
    return v;
}
inline float qwen4_df_adapt_tau_p27() noexcept {  // MAGNETO_Q4_DF_ADAPT_TAU_P27 in [0, 1] (0 => never trims)
    static const float v = qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_DF_ADAPT_TAU_P27"), kQ4P27DefTauTrim);
    return v;
}
// MAGNETO_Q4_DF_CHAIN2_TAU_P27 in [0, 1]; unset / invalid => 0.90, or kQ4P29W4DefTauChain2 (0.80) under MAGNETO_Q4_DF_BUCKET_P29W4=2.
inline float qwen4_df_chain2_tau_p27() noexcept {
    static const float v = qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_DF_CHAIN2_TAU_P27"), -1.0f);  // -1 => unset / invalid
    if (v >= 0.0f) return v;
    return qwen4_df_bucket_p29w4_mode() >= 2 ? kQ4P29W4DefTauChain2 : kQ4P27DefTauChain2;
}
inline float qwen4_df_tree_split_p27() noexcept {  // MAGNETO_Q4_DF_TREE_SPLIT_P27 in [0, 1]
    static const float v = qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_DF_TREE_SPLIT_P27"), kQ4P27DefTauSplit);
    return v;
}
inline float qwen4_df_tree_alt_p27() noexcept {  // MAGNETO_Q4_DF_TREE_ALT_P27 in [0, 1]
    static const float v = qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_DF_TREE_ALT_P27"), kQ4P27DefTauAlt);
    return v;
}
inline uint32_t qwen4_df_tree_nodes_p27() noexcept {
    static const uint32_t v = qwen4_p27_parse_nodes(std::getenv("MAGNETO_Q4_DF_TREE_NODES_P27"));
    return v;
}

// ---- per-position confidence of a proposal ----------------------------------------------------------------------------
struct Qwen4P27Conf {
    uint32_t                                                    rows = 0;  // rows with statistics (0 = none)
    std::array<float, kQ4P27MaxRows>                            p_chain{}; // probability of the chain token d_r in row r
    std::array<float, kQ4P27MaxRows>                            cum{};     // prod_{j <= r} p_chain[j] (non-increasing)
    std::array<uint32_t, kQ4P27MaxRows>                         n_alt{};   // runner-ups kept in row r (<= kQ4P27MaxAltsPerRow)
    std::array<int32_t, kQ4P27MaxRows * kQ4P27MaxAltsPerRow>    alt_id{};  // row-major [row][j], probability descending
    std::array<float, kQ4P27MaxRows * kQ4P27MaxAltsPerRow>      alt_p{};
};

// `chain` [n_chain] = the drafted ids, `cand_ids` / `cand_logits` = the top-16 table [cand_rows, 16] (row r = the distribution of
// draft r). Per row: softmax in double over the (softcapped, non-finite => -1e30) 16 logits; the first occurrence of an id owns
// its probability (duplicates skipped, like the P25 builder). The chain token absent from its row (or out of vocab) gets the
// row's lowest probability. Runner-ups: the best distinct in-vocab non-chain ids (prob desc, then rank asc).
// Returns false (out->rows == 0) on missing inputs; rows = min(n_chain, cand_rows, 16).
inline bool qwen4_p27_row_conf(const int32_t* chain, uint32_t n_chain, const int32_t* cand_ids, const float* cand_logits,
                               uint32_t cand_rows, float softcap, uint32_t vocab, Qwen4P27Conf* out) noexcept {
    if (out == nullptr) return false;
    *out = Qwen4P27Conf{};
    if (chain == nullptr || cand_ids == nullptr || cand_logits == nullptr || n_chain == 0u || cand_rows == 0u) return false;
    const uint32_t rows = std::min<uint32_t>(std::min<uint32_t>(n_chain, cand_rows), kQ4P27MaxRows);
    const bool     cap  = std::isfinite(softcap) && softcap > 0.0f;
    double         run  = 1.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        const int32_t* const ids = cand_ids + size_t(r) * kQ4P27TopK;
        const float* const   lg  = cand_logits + size_t(r) * kQ4P27TopK;
        std::array<double, kQ4P27TopK> e{};
        double                         mx = -1.0e300;
        for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
            double x = double(lg[j]);
            if (!std::isfinite(x)) x = -1.0e30;
            if (cap) x = double(softcap) * std::tanh(x / double(softcap));
            e[j] = x;
            mx   = std::max(mx, x);
        }
        double s = 0.0;
        for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
            e[j] = std::exp(e[j] - mx);
            s += e[j];
        }
        // s >= 1 (the maximum contributes exp(0)), so every probability below is finite and in [0, 1].
        const int32_t d       = chain[r];
        const bool    d_valid = d >= 0 && uint32_t(d) < vocab;
        double        pc      = -1.0;
        double        lo      = 2.0;
        uint32_t      na      = 0u;
        std::array<int32_t, kQ4P27MaxAltsPerRow> aid{};
        std::array<double, kQ4P27MaxAltsPerRow>  ap{};
        for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
            const int32_t id  = ids[j];
            bool          dup = false;
            for (uint32_t q = 0u; q < j && !dup; ++q) dup = ids[q] == id;
            const double p = e[j] / s;
            lo             = std::min(lo, p);
            if (dup) continue;
            if (d_valid && id == d) {
                pc = p;
                continue;
            }
            if (id < 0 || uint32_t(id) >= vocab) continue;
            // insert into the row's top-kQ4P27MaxAltsPerRow (strict > keeps the lower rank first on ties)
            uint32_t pos = na;
            while (pos > 0u && p > ap[pos - 1u]) --pos;
            if (pos >= kQ4P27MaxAltsPerRow) continue;
            const uint32_t last = na < kQ4P27MaxAltsPerRow ? na : kQ4P27MaxAltsPerRow - 1u;
            for (uint32_t q = last; q > pos; --q) {
                aid[q] = aid[q - 1u];
                ap[q]  = ap[q - 1u];
            }
            aid[pos] = id;
            ap[pos]  = p;
            if (na < kQ4P27MaxAltsPerRow) ++na;
        }
        if (pc < 0.0) pc = lo;  // chain token absent from its row (or invalid): the row's lowest probability
        run *= pc;
        out->p_chain[r] = float(pc);
        out->cum[r]     = float(run);
        out->n_alt[r]   = na;
        for (uint32_t q = 0u; q < na; ++q) {
            out->alt_id[size_t(r) * kQ4P27MaxAltsPerRow + q] = aid[q];
            out->alt_p[size_t(r) * kQ4P27MaxAltsPerRow + q]  = float(ap[q]);
        }
    }
    out->rows = rows;
    return true;
}

// (A) Verify depth for an `m`-row draft. Keeps the leading rows whose cumulative confidence stays >= tau; rows beyond the
// table are kept only while every known row passed. Result in [min(max(m_min, 1), m), m]; m == 0 => 0; tau <= 0 / NaN or no
// table => m (no trim).
constexpr uint32_t qwen4_p27_adapt_depth(const Qwen4P27Conf& c, uint32_t m, uint32_t m_min, float tau) noexcept {
    if (m == 0u) return 0u;
    const uint32_t lo = std::min<uint32_t>(m_min > 1u ? m_min : 1u, m);
    if (c.rows == 0u || !(tau > 0.0f)) return m;
    const uint32_t known = std::min<uint32_t>(c.rows, m);
    uint32_t       keep  = 0u;
    while (keep < known && c.cum[keep] >= tau) ++keep;
    if (keep == known) keep = m;  // every known row passed: nothing says the unknown tail is worse
    return keep < lo ? lo : (keep > m ? m : keep);
}

// [P29-W4] (A) bucket-aware verify depth. Verify cost is a step function of R = 1 + m: m = 4 .. 7 (R = 5 .. 8) all run the full R = 8
// kernel, only m <= kQ4P29W4FastBucketMax (R <= 4) is cheaper. Trimming into 4 .. 6 therefore only loses acceptance; the result is a
// fast bucket {lo .. 3} or (when m >= 7) >= kQ4P29W4BaseBucket, never 4, 5 or 6.
//   * fast:  lo <= 2, rows >= 2 and cum[1] < tau_low => 2; else lo <= 3, m >= 3, rows >= 3 and cum[2] < tau_low => 3.
//   * else (the R = 8 bucket): m <= 7 => m; m > 7 => the first tail row r in [7, min(m, rows)) with cum[r] < tau_r2 caps the depth at
//     r (>= 7); every known tail row passing keeps m (as `qwen4_p27_adapt_depth`: nothing says the unknown tail is worse).
// Result in [min(max(m_min, 1), m), m]; m == 0 => 0; no table => m; NaN / <= 0 taus never trim. Monotone non-increasing in each tau,
// non-decreasing in every p_r (cum = prefix products).
constexpr uint32_t qwen4_p29w4_adapt_depth(const Qwen4P27Conf& c, uint32_t m, uint32_t m_min, float tau_low,
                                           float tau_r2) noexcept {
    if (m == 0u) return 0u;
    const uint32_t lo    = std::min<uint32_t>(m_min > 1u ? m_min : 1u, m);
    const auto     clamp = [&](uint32_t r) constexpr noexcept { return r < lo ? lo : (r > m ? m : r); };
    if (c.rows == 0u) return m;
    static_assert(kQ4P29W4FastBucketMax == 3u, "fast-bucket candidates below are depths 2 and 3");
    if (lo <= 2u && m >= 2u && c.rows >= 2u && c.cum[1] < tau_low) return clamp(2u);
    if (lo <= kQ4P29W4FastBucketMax && m >= kQ4P29W4FastBucketMax && c.rows >= kQ4P29W4FastBucketMax &&
        c.cum[kQ4P29W4FastBucketMax - 1u] < tau_low) {
        return clamp(kQ4P29W4FastBucketMax);
    }
    if (m <= kQ4P29W4BaseBucket) return m;
    const uint32_t known = std::min<uint32_t>(std::min<uint32_t>(c.rows, m), kQ4P27MaxRows);
    for (uint32_t r = kQ4P29W4BaseBucket; r < known; ++r) {
        if (c.cum[r] < tau_r2) return clamp(r);
    }
    return m;
}

// [P29-W4] Engine dispatch: `mode` = qwen4_df_bucket_p29w4_mode(); mode <= 0 => the legacy P27 trim (bit for bit).
constexpr uint32_t qwen4_p29w4_verify_depth(int mode, const Qwen4P27Conf& c, uint32_t m, uint32_t m_min, float tau_trim,
                                            float tau_low, float tau_r2) noexcept {
    return mode <= 0 ? qwen4_p27_adapt_depth(c, m, m_min, tau_trim) : qwen4_p29w4_adapt_depth(c, m, m_min, tau_low, tau_r2);
}

// (A) chain2: host Round-2 decision from Round 1's table (replaces the P23 probe selector launch). `nk1` = Round 1's raw nk,
// `k1` = block_size - 1, `prep_ok` = qwen4_dflash_chain2_prep_ref(..).run_r2 on Round 1's ids, `conf` = qwen4_p27_row_conf over
// Round 1's ids. Run iff Round 1 is full, the table covers all k1 rows, c_{k1-1} >= tau and the prep predicate holds.
// It is NOT the P23 probe in production: the probe thresholds the selector's own confidence (cand_base + the hidden-projection /
// codebook term), this the target-head softmax of the selected ids. They coincide (for k1 >= 2) only when that term is zero,
// which is the case the GPU test pins; stricter for k1 == 1 either way (the probe's step 0 always drafts).
enum class Qwen4P27R2Why : uint8_t { Run = 0, Short, NoTable, LowConf, Prep };
constexpr Qwen4P27R2Why qwen4_p27_r2_decide(uint32_t nk1, uint32_t k1, bool prep_ok, const Qwen4P27Conf& conf,
                                            float tau) noexcept {
    if (k1 == 0u || nk1 != k1) return Qwen4P27R2Why::Short;
    if (conf.rows < k1 || k1 > kQ4P27MaxRows) return Qwen4P27R2Why::NoTable;
    if (!(conf.cum[k1 - 1u] >= tau)) return Qwen4P27R2Why::LowConf;
    if (!prep_ok) return Qwen4P27R2Why::Prep;
    return Qwen4P27R2Why::Run;
}

// (B) Compact conditional tree. tok[0] = anchor (parent -1); tok[1 .. chain_len] = the chain prefix (parent i - 1); then `alts`
// runner-up leaves in selection order (parent = node r of their fork row r, i.e. the anchor for r = 0). num_nodes == n_nodes.
struct Qwen4P27Tree {
    uint32_t                               num_nodes = 0;  // 0 = no tree
    uint32_t                               chain_len = 0;
    uint32_t                               alts      = 0;
    uint32_t                               fork_row  = kQ4P27NoFork;  // first fork row found (diagnostics)
    float                                  e_tree    = 0.0f;          // expected accepted drafts of the tree
    float                                  e_lin     = 0.0f;          // ... of the linear window [0, m_lin)
    std::array<int32_t, kQ4MaxVerifyRows>  tok{};
    std::array<int32_t, kQ4MaxVerifyRows>  parent{};
};

// Is row r (< c.rows) a fork? p_chain < tau_split and the best runner-up >= tau_alt.
constexpr bool qwen4_p27_is_fork(const Qwen4P27Conf& c, uint32_t r, float tau_split, float tau_alt) noexcept {
    return r < c.rows && r <= kQ4P27SplitMaxPos && c.n_alt[r] > 0u && c.p_chain[r] < tau_split &&
           c.alt_p[size_t(r) * kQ4P27MaxAltsPerRow] >= tau_alt;
}

// Builds the tree and decides whether to use it. `chain` [n_chain] = the drafter's chain (c.rows must cover it), `m_lin` = the
// linear depth the step would verify otherwise (clamped to [1, n_chain]), `n_nodes` in [3, 16] = the fixed (prewarmed) node
// count. Returns true only when a fork exists, exactly n_nodes nodes with >= 1 runner-up were selected, and the value test
// passes; `out` keeps the diagnostics (e_tree / e_lin / fork_row) either way.
inline bool qwen4_p27_build_tree(int32_t anchor, const int32_t* chain, uint32_t n_chain, const Qwen4P27Conf& c, uint32_t m_lin,
                                 uint32_t n_nodes, float tau_split, float tau_alt, float fixed_rows,
                                 Qwen4P27Tree* out) noexcept {
    if (out == nullptr) return false;
    *out = Qwen4P27Tree{};
    if (chain == nullptr || n_chain == 0u || n_chain > kQ4P27MaxRows || c.rows < n_chain || n_nodes < 3u ||
        n_nodes > kQ4MaxVerifyRows) {
        return false;
    }
    m_lin = m_lin < 1u ? 1u : (m_lin > n_chain ? n_chain : m_lin);
    const uint32_t fork_end = std::min<uint32_t>(n_chain, kQ4P27SplitMaxPos + 1u);
    for (uint32_t r = 0u; r < fork_end && out->fork_row == kQ4P27NoFork; ++r) {
        if (qwen4_p27_is_fork(c, r, tau_split, tau_alt)) out->fork_row = r;
    }
    double e_lin = 0.0;
    for (uint32_t r = 0u; r < m_lin; ++r) e_lin += double(c.cum[r]);
    out->e_lin = float(e_lin);
    if (out->fork_row == kQ4P27NoFork) return false;

    struct Cand {
        float    score;
        uint32_t depth, kind, row, rank;  // kind 0 = chain node, 1 = runner-up leaf
        int32_t  id;
    };
    constexpr uint32_t kMaxCand = kQ4P27MaxRows + (kQ4P27SplitMaxPos + 1u) * kQ4P27MaxAltsPerRow;
    std::array<Cand, kMaxCand> cand{};
    uint32_t                   nc = 0u;
    for (uint32_t r = 0u; r < n_chain; ++r) cand[nc++] = Cand{c.cum[r], r + 1u, 0u, r, 0u, chain[r]};
    for (uint32_t r = 0u; r < fork_end; ++r) {
        if (!qwen4_p27_is_fork(c, r, tau_split, tau_alt)) continue;
        const float base = r == 0u ? 1.0f : c.cum[r - 1u];
        for (uint32_t j = 0u; j < c.n_alt[r]; ++j) {
            const float p = c.alt_p[size_t(r) * kQ4P27MaxAltsPerRow + j];
            if (!(p >= tau_alt)) break;  // descending
            cand[nc++] = Cand{base * p, r + 1u, 1u, r, j, c.alt_id[size_t(r) * kQ4P27MaxAltsPerRow + j]};
        }
    }
    const uint32_t need = n_nodes - 1u;
    if (nc < need) return false;
    // Deterministic total order: score desc, depth asc, chain before runner-up, row asc, rank asc (insertion sort, <= 28 items).
    const auto before = [](const Cand& a, const Cand& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        if (a.depth != b.depth) return a.depth < b.depth;
        if (a.kind != b.kind) return a.kind < b.kind;
        if (a.row != b.row) return a.row < b.row;
        return a.rank < b.rank;
    };
    for (uint32_t i = 1u; i < nc; ++i) {
        const Cand x = cand[i];
        uint32_t   j = i;
        while (j > 0u && before(x, cand[j - 1u])) {
            cand[j] = cand[j - 1u];
            --j;
        }
        cand[j] = x;
    }
    // The selected chain nodes must be the prefix [0, chain_len) and every runner-up's parent (node `row`) must be kept.
    uint32_t chain_len = 0u;
    for (uint32_t i = 0u; i < need; ++i) chain_len += cand[i].kind == 0u ? 1u : 0u;
    double e_tree = 0.0;
    for (uint32_t i = 0u; i < need; ++i) {
        const Cand& x = cand[i];
        if (x.kind == 0u ? x.row >= chain_len : x.row > chain_len) return false;  // defensive (cannot happen: parent score >=)
        e_tree += double(x.score);
    }
    out->e_tree = float(e_tree);
    const uint32_t alts = need - chain_len;
    if (alts == 0u) return false;  // the budget is better spent on the chain itself: linear verify
    const double f = fixed_rows >= 0.0f ? double(fixed_rows) : 0.0;
    if (!((1.0 + e_tree) * (f + 1.0 + double(m_lin)) > (1.0 + e_lin) * (f + double(n_nodes)))) return false;
    out->tok[0]    = anchor;
    out->parent[0] = -1;
    for (uint32_t i = 0u; i < chain_len; ++i) {
        out->tok[1u + i]    = chain[i];
        out->parent[1u + i] = int32_t(i);
    }
    uint32_t n = 1u + chain_len;
    for (uint32_t i = 0u; i < need; ++i) {
        if (cand[i].kind != 1u) continue;
        out->tok[n]    = cand[i].id;
        out->parent[n] = int32_t(cand[i].row);
        ++n;
    }
    for (uint32_t i = n; i < kQ4MaxVerifyRows; ++i) out->parent[i] = -1;
    out->num_nodes = n_nodes;
    out->chain_len = chain_len;
    out->alts      = alts;
    return true;
}

// Which P27 behaviours may run on this step (engine-side gate; everything false => the pre-P27 path, bit for bit).
// `greedy` = T == 0 plain greedy request, `single_seq` = B == 1 group, `gate_ok` = the (B, m) gate is not calibrating,
// `pure_neural` = the verify window is exactly the drafter's own synchronous proposal (no suffix / lookup / tail / hybrid),
// `table_rows` = rows of the proposal's top-16 table, `round2` = the draft holds Round-2 tokens (tree never; trim yes).
struct Qwen4P27Plan {
    bool adapt = false;
    bool tree  = false;
};
constexpr Qwen4P27Plan qwen4_p27_plan(bool greedy, bool single_seq, bool gate_ok, bool pure_neural, uint32_t m,
                                      uint32_t table_rows, bool round2, bool adapt_on, bool tree_on) noexcept {
    Qwen4P27Plan p{};
    if (!greedy || !single_seq || !gate_ok || !pure_neural || m == 0u || table_rows == 0u) return p;
    p.adapt = adapt_on && m > 1u;
    p.tree  = tree_on && !round2 && table_rows >= m;
    return p;
}

// Easy-span EMA feed for steps whose verified chain was shortened by P27 (trim or tree). Only EXACT outcomes are recorded:
// >= k1 chain rows accepted => Round 1 was full (1); rejected inside the verified chain before row k1 => not full (0).
// Censored (every verified chain row accepted, fewer than k1 verified) => no sample, so neither the confident nor the
// hopeless steps bias the EMA.
constexpr void qwen4_p27_full_record_partial(Qwen4P23SlotConf& c, uint32_t chain_verified, uint32_t chain_accepted,
                                             uint32_t k1) noexcept {
    if (k1 == 0u || chain_verified == 0u) return;
    if (chain_accepted > chain_verified) chain_accepted = chain_verified;
    if (chain_accepted >= k1) {
        qwen4_p23_full_record(c, k1, k1, k1);
    } else if (chain_accepted < chain_verified) {
        qwen4_p23_full_record(c, k1, chain_accepted, k1);
    }
}

// Accepted CHAIN drafts of a verified P27 tree step: runner-ups are leaves, so a path that ended on a runner-up is the chain
// prefix [0, a - 1) plus that runner-up. `ended_on_runner_up` = the walk's last node index > chain_len (runner-ups follow the
// chain; contiguity is NOT the test: a runner-up child of the last chain node is node chain_len + 1).
constexpr uint32_t qwen4_p27_chain_accepted(uint32_t accepted, bool ended_on_runner_up) noexcept {
    return ended_on_runner_up && accepted > 0u ? accepted - 1u : accepted;
}

// HipGraph coverage mirrors of `Qwen4Graph::prewarm_graphs` (B = 1): plain decode R = 1, linear verify 2 <= R <= min(graph_max_rows,
// 1 + spec_rows) (spec_rows > 0), and exactly ONE tree shape R == tree_prewarm_nodes (>= 2).
constexpr bool qwen4_p27_linear_rows_prewarmed(uint32_t R, uint32_t spec_rows,
                                               uint32_t graph_max_rows = kQ4MaxVerifyRows) noexcept {
    if (R == 1u) return true;
    const uint32_t hi = spec_rows + 1u < graph_max_rows ? spec_rows + 1u : graph_max_rows;
    return spec_rows > 0u && R >= 2u && R <= hi;
}
constexpr bool qwen4_p27_tree_nodes_prewarmed(uint32_t num_nodes, uint32_t tree_prewarm_nodes) noexcept {
    return tree_prewarm_nodes >= 2u && num_nodes == tree_prewarm_nodes;
}
// Engine sizing: graph spec rows covering the chained proposal (`chained_cap` drafts) and a `tree_nodes`-node tree (0 = none).
constexpr uint32_t qwen4_p27_spec_rows(uint32_t spec_rows, uint32_t chained_cap, uint32_t tree_nodes) noexcept {
    uint32_t r = spec_rows;
    const uint32_t c2 = chained_cap < kQ4MaxSpecRows ? chained_cap : kQ4MaxSpecRows;
    if (c2 > r) r = c2;
    if (tree_nodes >= 2u) {
        const uint32_t t = tree_nodes - 1u < kQ4MaxSpecRows ? tree_nodes - 1u : kQ4MaxSpecRows;
        if (t > r) r = t;
    }
    return r;
}

// =====================================================================================================================
// [P28] Lone-stream agreeing prompt-copy + tail hybrid (MAGNETO_Q4_DF_COPY_HYB_P28, default 1; "0" disables) and the
// spin-bounded small-D2H synchronize (MAGNETO_Q4_DF_SPIN_SYNC_P28, default 0 opt-in after A/B pruning). Pure host, allocation-free,
// CPU-tested in `test_p28_copy_hyb.inc`.
//
// Scope: a single-sequence (B == 1) greedy DFlash2 decode group whose slot keeps the accepted history `Seq::pl_hist`
// (positions [0, L], back() == the anchor). Everything else (B >= 2, T > 0, MTP, min_tokens masking) never reaches P28.
//
//  * Copy lookup (`qwen4_p28_copy_lookup`): the virtual sequence V = hist ++ tail (tail = {} at the anchor, or DFlash2's
//    draft d[0..n) for the tail mode) is matched backwards for its most recent earlier occurrence of >= kQ4P28MinMatch (8)
//    tokens ending inside the last `window` tokens of hist; the copy is the REAL history that followed it, up to
//    min(cap, 15) tokens, cut before the first stop token or out-of-vocab id. A suffix holding a stop never matches.
//  * Agreeing whole-window copy (`kind = Whole`): the copy c at the anchor replaces DFlash2's draft d when c[0] == d[0] and
//    (|c| >= 8 or |c| > |d|): the verify window becomes c[0 .. min(15, h_cap, |c|)) regardless of the gate's 3 / 7 / 15 ramp.
//  * Copy tail (`kind = Tail`): no whole copy, 0 < |d| < min(15, h_cap): rows |d| .. min(15, h_cap) - 1 are filled with the
//    copy continuing hist ++ d (an >= 8-token match that may span the anchor and d).
//  * copy_hold (`Qwen4P28Hold`, `kind = Hold`): after a Whole / Hold step verified with NO miss (accepted == verified) and
//    accepted >= 6 (engage) / >= 4 (keep), the next step skips the GPU proposal and verifies the copy at the anchor directly
//    (`Qwen4DFlashDrafter::note_propose_bypassed`). Any miss, < 4 accepted, a non-copy step, a lookup miss or a new request drops it.
// T = 0 parity is structural: P28 only chooses WHICH draft rows are verified; the target accepts a row only when it equals
// its own argmax and emits only its own tokens. DFlash2 state: the drafter's only per-slot host state is kv_len; the
// post-verify `ingest_rows(L, a + 1)` is driven by the TARGET taps of the verify forward whatever drafted the rows (and for any
// a <= 15), so kv_len == L + a + 1 == the committed length after expanded (K > n) and bypassed (hold) steps alike.
// =====================================================================================================================
inline constexpr uint32_t kQ4P28MinMatch    = 8u;       // minimum suffix match (tokens)
inline constexpr uint32_t kQ4P28MaxMatchLen = 64u;      // backwards extension bound of `match_len` (diagnostics)
inline constexpr uint32_t kQ4P28HoldEngage  = 6u;       // copy_hold engages after >= 6 accepted copy tokens (no miss)
inline constexpr uint32_t kQ4P28HoldKeep    = 4u;       // ... and is kept while >= 4 are accepted (no miss)
inline constexpr size_t   kQ4P28DefWindow   = 16384u;   // MAGNETO_Q4_DFLASH_PL_WINDOW unset => 16 K tokens for P28
inline constexpr size_t   kQ4P28MaxWindow   = 32768u;   // "0" / larger => 32 K (bounded host scan per step)
inline constexpr uint32_t kQ4P28DefSpinUs   = 2000u;    // MAGNETO_Q4_DF_SPIN_SYNC_P28 "1" => 2 ms spin budget
inline constexpr uint32_t kQ4P28MaxSpinUs   = 100000u;  // explicit spin budgets are clamped to 100 ms

// MAGNETO_Q4_DFLASH_PL_WINDOW as P28 reads it (the P15 / P19 / P23 lookups keep their own 4096 default): unset / empty /
// non-decimal => kQ4P28DefWindow; "0" or anything above kQ4P28MaxWindow => kQ4P28MaxWindow. Never 0.
constexpr size_t qwen4_p28_parse_window(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return kQ4P28DefWindow;
    size_t v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kQ4P28DefWindow;
        v = v * 10u + size_t(*p - '0');
        if (v > kQ4P28MaxWindow) v = kQ4P28MaxWindow + 1u;  // saturate
    }
    return (v == 0u || v > kQ4P28MaxWindow) ? kQ4P28MaxWindow : v;
}

// MAGNETO_Q4_DF_SPIN_SYNC_P28 (default 0 opt-in): unset / empty / starts with '0' => 0 (plain synchronize);
// "1" or any non-decimal value => kQ4P28DefSpinUs; a decimal value >= 2 => that many microseconds, clamped to kQ4P28MaxSpinUs.
constexpr uint32_t qwen4_p28_parse_spin_us(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return 0u;
    if (s[0] == '0') return 0u;
    uint32_t v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kQ4P28DefSpinUs;
        v = v * 10u + uint32_t(*p - '0');
        if (v > kQ4P28MaxSpinUs) v = kQ4P28MaxSpinUs;  // saturate
    }
    return v <= 1u ? kQ4P28DefSpinUs : v;
}

namespace detail_p28 {
inline std::atomic<int>& copy_hyb_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
}  // namespace detail_p28

// Test override (host only; -1 = env / default, 0 = off, else on). The engine reads the flag once at init().
inline void qwen4_set_df_copy_hyb_p28_override_for_test(int mode) noexcept {
    detail_p28::copy_hyb_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
// MAGNETO_Q4_DF_COPY_HYB_P28 (default ON: unset / empty / not starting with '0').
inline bool qwen4_df_copy_hyb_p28_enabled() noexcept {
    const int ov = detail_p28::copy_hyb_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_p27_flag_on(std::getenv("MAGNETO_Q4_DF_COPY_HYB_P28"));
    return v;
}
inline size_t qwen4_df_copy_window_p28() noexcept {
    static const size_t v = qwen4_p28_parse_window(std::getenv("MAGNETO_Q4_DFLASH_PL_WINDOW"));
    return v;
}
// Spin budget (us) of the drafter's small D2H synchronizes; 0 => plain `HipStream::synchronize()`. Read once.
inline uint32_t qwen4_df_spin_sync_us_p28() noexcept {
    static const uint32_t v = qwen4_p28_parse_spin_us(std::getenv("MAGNETO_Q4_DF_SPIN_SYNC_P28"));
    return v;
}

// Engine-side scope gate: P28 enabled, plain greedy request, single-sequence group of a DFlash2-only engine (no MTP).
constexpr bool qwen4_p28_step_allowed(bool enabled, bool greedy, bool single_seq, bool dflash_only) noexcept {
    return enabled && greedy && single_seq && dflash_only;
}

struct Qwen4P28Copy {
    uint32_t n         = 0;  // copy tokens written to `out` (0 = miss)
    uint32_t match_end = 0;  // index (in hist) of the last token of the matched earlier occurrence (valid when match_len > 0)
    uint32_t match_len = 0;  // common-suffix length, kQ4P28MinMatch .. kQ4P28MaxMatchLen; 0 = no >= 8-token match
};

// `hist` = the slot's accepted history whose LAST token is the anchor, `tail` = draft tokens after it ({} at the anchor).
// Scans occurrence ends e in [max(7, |hist| - 1 - window), |hist| - 2] (window 0 = unlimited), most recent first; the
// first e whose 8 tokens equal the last 8 of V = hist ++ tail decides. Copy = hist[e + 1 ..], at most min(cap, 15,
// |hist| - 1 - e) tokens, cut before the first stop / out-of-vocab id (n == 0 => miss). Reads only hist / tail in bounds.
// [P29] The body is parameterised on the minimum match length (`min_match`, clamped to [2, kQ4P28MaxMatchLen]); P28 calls it with
// kQ4P28MinMatch (8) through `qwen4_p28_copy_lookup` below (bit-identical to the pre-P29 function), the P29 6-gram Whole copy with 6.
inline Qwen4P28Copy qwen4_p29_copy_lookup(std::span<const int32_t> hist, std::span<const int32_t> tail, uint32_t cap,
                                          uint32_t vocab, std::span<const int32_t> stop_ids, size_t window, int32_t* out,
                                          size_t min_match) noexcept {
    Qwen4P28Copy     r{};
    const size_t     G  = std::clamp<size_t>(min_match, 2u, kQ4P28MaxMatchLen);
    const size_t     N0 = hist.size();
    const size_t     N  = N0 + tail.size();
    cap                 = std::min<uint32_t>(cap, kQ4MaxSpecRows);
    if (out == nullptr || cap == 0u || vocab == 0u || N0 < G + 1u) return r;
    const int32_t* const h  = hist.data();
    const auto           at = [&](size_t i) noexcept -> int32_t { return i < N0 ? h[i] : tail[i - N0]; };
    const auto is_stop = [&](int32_t t) noexcept {
        for (const int32_t s : stop_ids) {
            if (s == t) return true;
        }
        return false;
    };
    for (size_t i = N - G; i < N; ++i) {
        if (is_stop(at(i))) return r;
    }
    // N0 >= G + 1 => N0 - 2 >= G - 1, and window >= 1 => N0 - 1 - window <= N0 - 2: the loop below never underflows.
    size_t e_min = G - 1u;
    if (window != 0u && N0 > window + 1u) e_min = std::max<size_t>(e_min, N0 - 1u - window);
    const int32_t last = at(N - 1u);
    for (size_t e = N0 - 2u;; --e) {
        if (h[e] == last) {
            size_t j = 1u;
            while (j < G && h[e - j] == at(N - 1u - j)) ++j;
            if (j == G) {
                // Backwards extension (diagnostics): h[e - L] == V[N - 1 - L], e - L >= 0, never across a stop.
                size_t L = G;
                while (L < kQ4P28MaxMatchLen && L <= e && h[e - L] == at(N - 1u - L) && !is_stop(h[e - L])) ++L;
                const size_t   avail = N0 - 1u - e;  // >= 1 real continuation tokens
                const uint32_t n     = uint32_t(std::min<size_t>(size_t(cap), avail));
                uint32_t       w     = 0u;
                for (; w < n; ++w) {
                    const int32_t t = h[e + 1u + w];
                    if (is_stop(t) || t < 0 || uint32_t(t) >= vocab) break;
                    out[w] = t;
                }
                r.n         = w;
                r.match_end = uint32_t(e);
                r.match_len = uint32_t(L);
                return r;  // the most recent occurrence decides (n == 0 => miss)
            }
        }
        if (e == e_min) break;
    }
    return r;
}

inline Qwen4P28Copy qwen4_p28_copy_lookup(std::span<const int32_t> hist, std::span<const int32_t> tail, uint32_t cap,
                                          uint32_t vocab, std::span<const int32_t> stop_ids, size_t window,
                                          int32_t* out) noexcept {
    return qwen4_p29_copy_lookup(hist, tail, cap, vocab, stop_ids, window, out, kQ4P28MinMatch);
}

enum class Qwen4P28Kind : uint8_t { None = 0, Whole = 1, Hold = 2, Tail = 3 };

struct Qwen4P28Merge {
    std::array<int32_t, kQ4MaxSpecRows> ids{};
    uint32_t                            count     = 0;
    uint32_t                            tail_from = 0;  // Tail: ids[0, tail_from) are DFlash2's own, the rest copy
    Qwen4P28Kind                        kind      = Qwen4P28Kind::None;
};

// Whole-window agreement: c[0] == d[0] and (|c| >= 8 or c extends strictly past DFlash2's n).
constexpr bool qwen4_p28_copy_agrees(const int32_t* d, uint32_t nd, const int32_t* c, uint32_t nc) noexcept {
    return d != nullptr && c != nullptr && nd > 0u && nc > 0u && c[0] == d[0] && (nc >= kQ4P28MinMatch || nc > nd);
}

// `d` [nd] = DFlash2's draft, `c` [nc] = the copy at the anchor (`qwen4_p28_copy_lookup`, tail = {}), `t` [nt] = the copy
// continuing hist ++ d (tail = d). cap' = min(cap, 15). Whole => ids = c[0 .. min(nc, cap')); else Tail when
// 0 < nd < cap' and nt > 0 => ids = d ++ t[0 .. min(nt, cap' - nd)); else None => ids = d clipped to cap'.
constexpr Qwen4P28Merge qwen4_p28_agree_copy_merge(const int32_t* d, uint32_t nd, const int32_t* c, uint32_t nc,
                                                   const int32_t* t, uint32_t nt, uint32_t cap) noexcept {
    Qwen4P28Merge r{};
    cap = std::min<uint32_t>(cap, kQ4MaxSpecRows);
    if (d == nullptr) nd = 0u;
    if (c == nullptr) nc = 0u;
    if (t == nullptr) nt = 0u;
    if (cap == 0u) return r;
    if (qwen4_p28_copy_agrees(d, nd, c, nc)) {
        r.count = std::min(nc, cap);
        for (uint32_t i = 0u; i < r.count; ++i) r.ids[i] = c[i];
        r.kind = Qwen4P28Kind::Whole;
        return r;
    }
    const uint32_t keep = std::min(nd, cap);
    for (uint32_t i = 0u; i < keep; ++i) r.ids[i] = d[i];
    r.count = keep;
    if (nd > 0u && nd < cap && nt > 0u) {
        const uint32_t m = std::min(nt, cap - nd);
        for (uint32_t i = 0u; i < m; ++i) r.ids[nd + i] = t[i];
        r.count     = nd + m;
        r.tail_from = nd;
        r.kind      = Qwen4P28Kind::Tail;
    }
    return r;
}

// Per-slot copy_hold hysteresis (value-initialized with the request: `Seq{}` resets it).
struct Qwen4P28Hold {
    bool on = false;
};

// Try the hold bypass this step? `allowed` = qwen4_p28_step_allowed(..) and the history is exactly [0, L]; `k` = the gate's depth
// (k == 0 steps stay plain decodes owned by the gate).
constexpr bool qwen4_p28_hold_try(const Qwen4P28Hold& h, bool allowed, uint32_t k) noexcept { return allowed && h.on && k > 0u; }

// Verify outcome of EVERY decode step of the slot: `kind` = the step's P28 window, `verified` = drafts verified (after every
// budget truncation), `accepted` = drafts accepted. Holds iff a Whole / Hold copy step had no miss (accepted == verified) and
// accepted >= kQ4P28HoldKeep while holding / >= kQ4P28HoldEngage to engage; anything else drops the hold.
constexpr void qwen4_p28_hold_record(Qwen4P28Hold& h, Qwen4P28Kind kind, uint32_t verified, uint32_t accepted) noexcept {
    const bool copy  = kind == Qwen4P28Kind::Whole || kind == Qwen4P28Kind::Hold;
    const bool clean = verified > 0u && accepted >= verified;
    h.on             = copy && clean && accepted >= (h.on ? kQ4P28HoldKeep : kQ4P28HoldEngage);
}

// =====================================================================================================================
// [P29] Guarded copy hybrid (MAGNETO_Q4_DF_COPY_HYB_P29; the P29 gate / adaptive-cut / pipeline knobs live in qwen4_dflash.hpp).
// Pure host, allocation-free, CPU-tested in `test_p29_spec_policy.inc`. Only chooses WHICH draft rows get verified, so T = 0
// parity is structural exactly as for P28 (the target accepts a row only when it equals its own argmax and emits its own tokens).
//
//   MAGNETO_Q4_DF_COPY_HYB_P29 (default 2 since P29-W4; "0" / "1" / "2", anything else => 2; read once per process, test override wins):
//     0  exact P28 behaviour (`qwen4_p29_copy_merge` == `qwen4_p28_agree_copy_merge` bit for bit; the cooldown is not consulted).
//     1  guarded Tail + per-slot cooldown:
//          * Tail: the TOTAL window (DFlash2's own rows + copy rows) is capped at kQ4P29TailCap (11 drafts = a 12-row verify tile)
//            unless the tail lookup's match is >= kQ4P29TailLongMatch (12) tokens long. The cap never clips DFlash2's own draft: a
//            draft that already fills the cap simply gets no extension (kind None, d verbatim).
//          * Cooldown (`Qwen4P29CopyCool`, per slot): a Whole / Tail step that verified m > 7 rows and accepted < 7 of them blocks
//            every > 7-row copy window for the next kQ4P29CoolSteps (4) decode steps: a Whole copy is clipped to 7 rows (and not used at
//            all when that would shrink a longer DFlash2 draft), a Tail extension stops at 7 total rows. <= 7-row Whole windows and
//            the copy_hold bypass (`Hold`) stay active.
//     2  mode 1 + a 6-gram Whole copy (`qwen4_p29_copy_lookup(.., kQ4P29MinMatch6)`): when no >= 8-token Whole copy agrees, a copy found
//        with min_match = 6 replaces DFlash2's draft iff its first TWO tokens agree (c6[0] == d[0] && c6[1] == d[1]) and it extends
//        strictly past DFlash2's own draft (nc6 > nd; a 6-gram that is not longer than the draft adds nothing to verify).
// =====================================================================================================================
inline constexpr uint32_t kQ4P29TailCap       = 11u;  // guarded Tail: total draft rows unless the match is long
inline constexpr uint32_t kQ4P29TailLongMatch = 12u;  // ... tail_match_len at / above which the full cap applies
inline constexpr uint32_t kQ4P29CoolRows      = 7u;   // cooldown: copy windows are bounded to this many rows
inline constexpr uint32_t kQ4P29CoolSteps     = 4u;   // cooldown length in decode steps of the slot
inline constexpr uint32_t kQ4P29MinMatch6     = 6u;   // mode 2: 6-gram Whole copy
inline constexpr int      kQ4P29MaxMode       = 2;

// "0" / "1" / "2" => that mode, anything else (unset, empty, "3", "01", "on", "-1") => `def`. Shared by every 3-valued P29 knob
// (COPY_HYB passes 2, ADAPT_CUT 0, PIPE 0; `def` itself stays 1). Pure (constexpr).
constexpr int qwen4_p29_parse_mode(const char* s, int def = 1) noexcept {
    if (s != nullptr && s[0] >= '0' && s[0] <= '2' && s[1] == '\0') return int(s[0] - '0');
    return def;
}

namespace detail_p29 {
inline std::atomic<int>& copy_hyb_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
// Test-override normalisation: 0 / 1 / 2 pass through, everything else (negative = "unset", > 2 = invalid) => -1 (env / default).
constexpr int norm_mode_override(int mode) noexcept { return (mode < 0 || mode > kQ4P29MaxMode) ? -1 : mode; }
}  // namespace detail_p29

inline void qwen4_set_df_copy_hyb_p29_override_for_test(int mode) noexcept {
    detail_p29::copy_hyb_override().store(detail_p29::norm_mode_override(mode), std::memory_order_relaxed);
}
// MAGNETO_Q4_DF_COPY_HYB_P29 mode in {0, 1, 2}; default 2 (P29-W4: the 6-gram Whole copy is on). Env read once per process (graph keys stay process-invariant).
inline int qwen4_df_copy_hyb_p29_mode() noexcept {
    const int ov = detail_p29::copy_hyb_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int v = qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_COPY_HYB_P29"), 2);
    return v;
}

// Per-slot cooldown of the > 7-row copy windows (lives in the engine's per-request state; value-initialized per request, like
// `Qwen4P28Hold`). Call `observe` EXACTLY ONCE per decode step of the slot (also plain / m == 0 steps: they tick the counter), AFTER the
// step's merge consulted `is_cooling()`. A step that starts cooling with `left == n` is the n-th (n = 4 .. 1) cooled merge; the 5th
// following step is uncapped again.
struct Qwen4P29CopyCool {
    uint32_t left = 0;  // decode steps still under cooldown (0 = not cooling)

    constexpr bool is_cooling() const noexcept { return left > 0u; }
    constexpr void reset() noexcept { left = 0u; }
    // `kind` = the step's P28 window kind, `verified` = drafts verified (after every budget truncation), `accepted` = drafts accepted.
    constexpr void observe(Qwen4P28Kind kind, uint32_t verified, uint32_t accepted) noexcept {
        if (left > 0u) --left;
        if ((kind == Qwen4P28Kind::Whole || kind == Qwen4P28Kind::Tail) && verified > kQ4P29CoolRows &&
            accepted < kQ4P29CoolRows) {
            left = kQ4P29CoolSteps;
        }
    }
};

struct Qwen4P29Merge {
    std::array<int32_t, kQ4MaxSpecRows> ids{};
    uint32_t                            count       = 0;
    uint32_t                            tail_from   = 0;      // Tail: ids[0, tail_from) are DFlash2's own, the rest copy
    Qwen4P28Kind                        kind        = Qwen4P28Kind::None;  // None / Whole / Tail (Hold is built by the engine)
    bool                                six_gram    = false;  // the Whole window came from the 6-gram copy (mode 2)
    bool                                tail_capped = false;  // the guarded Tail cap (11) shortened / blocked the extension
    bool                                cool_capped = false;  // the cooldown (7 rows) shortened / blocked a copy window
};

// Longest copy continuation worth asking the tail lookup for (`qwen4_p29_copy_lookup(.., tail = d)` cap argument): the match length
// is unknown before the lookup, so only the cooldown bound is applied here (the 11-row guard is applied by `qwen4_p29_copy_merge`
// once `tail_match_len` is known). 0 => skip the lookup (no DFlash2 draft, or it already fills the window).
constexpr uint32_t qwen4_p29_tail_lookup_cap(int mode, bool cooling, uint32_t nd, uint32_t cap) noexcept {
    cap = std::min<uint32_t>(cap, kQ4MaxSpecRows);
    if (mode >= 1 && cooling) cap = std::min<uint32_t>(cap, kQ4P29CoolRows);
    return (nd > 0u && nd < cap) ? cap - nd : 0u;
}

// Whether the 6-gram Whole lookup is worth running this step (mode 2, the >= 8 whole copy did not agree, DFlash2 drafted >= 2 rows).
constexpr bool qwen4_p29_six_gram_wanted(int mode, bool agrees8, uint32_t nd) noexcept { return mode >= 2 && !agrees8 && nd >= 2u; }

// P29 counterpart of `qwen4_p28_agree_copy_merge`. `d` [nd] = DFlash2's draft, `c` [nc] = the >= 8-token copy at the anchor, `t` [nt] =
// the copy continuing hist ++ d with `tail_match_len` = that lookup's `Qwen4P28Copy::match_len`, `c6` [nc6] = the min_match = 6 copy at
// the anchor (mode 2 only; nullptr / 0 otherwise), `cooling` = `Qwen4P29CopyCool::is_cooling()` (ignored by mode 0), cap' = min(cap, 15).
// Order: Whole (>= 8-token agreement) -> Whole (6-gram, mode 2) -> guarded Tail -> None (d verbatim, clipped to cap').
// mode <= 0 => exactly `qwen4_p28_agree_copy_merge`; mode >= 2 enables the 6-gram path.
constexpr Qwen4P29Merge qwen4_p29_copy_merge(int mode, bool cooling, const int32_t* d, uint32_t nd, const int32_t* c, uint32_t nc,
                                             const int32_t* t, uint32_t nt, uint32_t tail_match_len, const int32_t* c6,
                                             uint32_t nc6, uint32_t cap) noexcept {
    Qwen4P29Merge r{};
    if (mode <= 0) {
        const Qwen4P28Merge m = qwen4_p28_agree_copy_merge(d, nd, c, nc, t, nt, cap);
        r.ids                 = m.ids;
        r.count               = m.count;
        r.tail_from           = m.tail_from;
        r.kind                = m.kind;
        return r;
    }
    cap = std::min<uint32_t>(cap, kQ4MaxSpecRows);
    if (d == nullptr) nd = 0u;
    if (c == nullptr) nc = 0u;
    if (t == nullptr) nt = 0u;
    if (c6 == nullptr) nc6 = 0u;
    if (cap == 0u) return r;

    // Whole copies: `src` [n_src] replaces DFlash2's draft. Under cooldown the window is bounded to 7 rows; a bounded window that would
    // be shorter than DFlash2's own (longer) draft is not used (the cap blocks expansion, it must not shrink the neural draft).
    const auto whole = [&](const int32_t* src, uint32_t n_src, bool six) constexpr noexcept -> bool {
        uint32_t cnt = std::min(n_src, cap);
        if (cooling && cnt > kQ4P29CoolRows) {
            cnt = kQ4P29CoolRows;
            if (cnt < nd) {
                r.cool_capped = true;
                return false;
            }
            r.cool_capped = true;
        }
        r.count = cnt;
        for (uint32_t i = 0u; i < cnt; ++i) r.ids[i] = src[i];
        r.kind     = Qwen4P28Kind::Whole;
        r.six_gram = six;
        return true;
    };
    const bool agrees8 = qwen4_p28_copy_agrees(d, nd, c, nc);
    if (agrees8 && whole(c, nc, false)) return r;
    if (qwen4_p29_six_gram_wanted(mode, agrees8, nd) && nc6 >= 2u && nc6 > nd && c6[0] == d[0] && c6[1] == d[1] &&
        whole(c6, nc6, true)) {
        return r;
    }

    const uint32_t keep = std::min(nd, cap);
    for (uint32_t i = 0u; i < keep; ++i) r.ids[i] = d[i];
    r.count = keep;
    if (nd > 0u && nd < cap && nt > 0u) {
        const uint32_t want = nd + std::min(nt, cap - nd);                                // what P28 would verify
        const uint32_t gcap = tail_match_len >= kQ4P29TailLongMatch ? cap : std::min(cap, kQ4P29TailCap);
        const uint32_t ccap = cooling ? std::min(gcap, kQ4P29CoolRows) : gcap;           // the final total bound
        r.tail_capped       = gcap < want;
        r.cool_capped       = r.cool_capped || (ccap < gcap && ccap < want);
        if (nd < ccap) {
            const uint32_t m = std::min(nt, ccap - nd);
            for (uint32_t i = 0u; i < m; ++i) r.ids[nd + i] = t[i];
            r.count     = nd + m;
            r.tail_from = nd;
            r.kind      = Qwen4P28Kind::Tail;
        }
    }
    return r;
}

} // namespace magneto::qwen4
