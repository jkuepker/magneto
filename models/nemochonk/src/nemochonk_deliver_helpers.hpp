#pragma once

// models/nemochonk/src/nemochonk_deliver_helpers.hpp — Pure C++20 end-of-request rules for NemoChonkEngine (zero HIP
// headers): which verified tokens of a multi-token step the client actually receives. The engine commits exactly those to
// the KV state, the token history, the drafters, the shared MorphSessionCorpus, the prefix cache and `spec_accepted`.

#include "magneto/types.hpp"

#include <algorithm>
#include <cstdint>
#include <span>

namespace magneto::nemochonk {

// True when `tok`, sampled after `completion` generated tokens, ends the request. `min_tokens` guards EOS and the
// caller's stop_token_ids alike; `ignore_eos` only disables EOS.
inline bool nc_is_stop_token(const SamplingParams& sp, std::span<const int32_t> eos, uint32_t completion,
                             int32_t tok) noexcept {
    if (completion < sp.min_tokens) return false;
    if (!sp.ignore_eos && std::find(eos.begin(), eos.end(), tok) != eos.end()) return true;
    return std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), tok) != sp.stop_token_ids.end();
}

// Rows a verify step may use: a step of R rows emits up to R tokens, so R never exceeds the remaining `max_tokens`.
inline uint32_t nc_clamp_verify_rows(uint32_t rows, uint32_t completion, uint32_t max_tokens) noexcept {
    const uint32_t left = max_tokens > completion ? max_tokens - completion : 1u;
    return std::max<uint32_t>(1u, std::min(rows, left));
}

// Number of leading tokens of `toks` (the tokens verified by one step) to commit: everything up to and including the one
// that ends the request (stop token, `max_tokens`, or the context limit), i.e. what one-token decoding would have
// committed. `base_len` = committed slot length before the step. Mirrors NemoChonkEngine::accept_token.
inline uint32_t nc_deliverable_count(const SamplingParams& sp, std::span<const int32_t> eos, uint32_t completion,
                                     uint32_t base_len, uint32_t max_model_len, std::span<const int32_t> toks) noexcept {
    const uint32_t n = uint32_t(toks.size());
    for (uint32_t j = 0; j < n; ++j) {
        if (nc_is_stop_token(sp, eos, completion + j, toks[j])) return j + 1u;
        if (completion + j + 1u >= sp.max_tokens) return j + 1u;
        if (base_len + j + 2u >= max_model_len) return j + 1u;
    }
    return n;
}

} // namespace magneto::nemochonk
