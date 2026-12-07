#pragma once

// models/qwen4/src/qwen4_verify_util.hpp — Pure C++20 speculative-verify commit sizing helpers.
// Keeps `Qwen4StatePool::commit_verify(slot, rows_kept)` bounded so an early EOS / stop / length
// truncation inside `deliver()` never commits post-terminal tokens or exceeds `prompt + gen_tokens`
// when `finish_seq()` captures into `Qwen4PrefixCache`.

#include "qwen4/constants.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <cstdint>

namespace magneto::qwen4 {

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

} // namespace magneto::qwen4
