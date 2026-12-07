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

} // namespace magneto::qwen4
