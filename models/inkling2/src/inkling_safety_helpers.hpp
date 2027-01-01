#pragma once

// models/inkling2/src/inkling_safety_helpers.hpp — Pure C++20 Round 5 input & bounds validation
// helpers for InklingEngine / InklingGraph (zero HIP headers):
//   - Validates every token ID lies in [0, vocab_size_real) -> ErrorCode::InvalidArgument.
//   - Validates prompt_tokens is non-empty and within max_model_len -> ErrorCode::ContextOverflow.

#include "magneto/types.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace magneto::inkling2 {

// Validates every token ID in `tokens` lies in [0, vocab_size).
// Returns ErrorCode::InvalidArgument on any negative or >= vocab_size token ID (or vocab_size == 0).
inline Status inkling_validate_token_ids(std::span<const int32_t> tokens,
                                         uint32_t                 vocab_size,
                                         const char*              context = "inkling2") {
    if (vocab_size == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(context) + ": invalid vocab_size 0");
    }
    for (int32_t t : tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument,
                               std::string(context) + ": prompt token id out of range");
        }
    }
    return Status::Ok();
}

// Validates prompt tokens for `InklingEngine::submit` (allow_exact_max_len == false: strictly < max_model_len, which
// reserves >= 1 token slot for generation) and `InklingEngine`/`InklingGraph::eval_prompt_logprobs`
// (allow_exact_max_len == true: <= max_model_len, prompt-only scoring needs no decode slot):
//   - Empty prompt_tokens -> ErrorCode::InvalidArgument.
//   - Length overflow (> max_model_len when allow_exact_max_len == true; >= max_model_len otherwise)
//     -> ErrorCode::ContextOverflow.
//   - Any token ID outside [0, vocab_size) -> ErrorCode::InvalidArgument.
inline Status inkling_validate_prompt_tokens(std::span<const int32_t> prompt_tokens,
                                             uint32_t                 vocab_size,
                                             uint32_t                 max_model_len,
                                             bool                     allow_exact_max_len = true,
                                             const char*              context = "inkling2") {
    if (prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string(context) + ": prompt_tokens cannot be empty");
    }
    const bool overflow = allow_exact_max_len ? (prompt_tokens.size() > max_model_len)
                                              : (prompt_tokens.size() >= max_model_len);
    if (overflow) {
        return Status::Err(ErrorCode::ContextOverflow,
                           std::string(context) + ": prompt_tokens exceeds max_model_len");
    }
    return inkling_validate_token_ids(prompt_tokens, vocab_size, context);
}

} // namespace magneto::inkling2
