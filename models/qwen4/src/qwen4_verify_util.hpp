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
#include <cstdint>
#include <cstdlib>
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
        if (!sp.ignore_eos && gen >= sp.min_tokens) {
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

} // namespace magneto::qwen4
