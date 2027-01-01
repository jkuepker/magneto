// models/inkling2/tests/test_inkling_r5_safety_cpu.cpp — Round 5 targeted regression + deterministic-seed
// randomized property tests for InklingEngine / InklingGraph prompt-token vocab & max_model_len validation
// (pure C++20 CPU, zero HIP headers).

#include "inkling_safety_helpers.hpp"
#include "inkling2/constants.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::inkling2;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

void test_targeted_inkling_bounds() {
    constexpr uint32_t V = kVocabSizeReal; // 200058
    constexpr uint32_t M = 128u;

    // Empty prompt -> InvalidArgument.
    {
        std::vector<int32_t> empty;
        for (const bool allow_exact : {false, true}) {
            CHECK(inkling_validate_prompt_tokens(empty, V, M, allow_exact, "test").code == ErrorCode::InvalidArgument);
        }
    }

    // Valid boundary tokens: 0 and V - 1.
    {
        std::vector<int32_t> ok = {0, 1, static_cast<int32_t>(V - 1u)};
        for (const bool allow_exact : {false, true}) {
            CHECK(inkling_validate_prompt_tokens(ok, V, M, allow_exact, "test").ok());
        }
        CHECK(inkling_validate_token_ids(ok, V, "test").ok());
    }

    // submit (allow_exact_max_len == false): M - 1 fits, M leaves no decode slot -> ContextOverflow.
    {
        const std::vector<int32_t> below(M - 1u, 42), exact(M, 42), over(M + 1u, 42);
        CHECK(inkling_validate_prompt_tokens(below, V, M, /*allow_exact_max_len=*/false, "submit").ok());
        CHECK(inkling_validate_prompt_tokens(exact, V, M, /*allow_exact_max_len=*/false, "submit").code ==
              ErrorCode::ContextOverflow);
        CHECK(inkling_validate_prompt_tokens(over, V, M, /*allow_exact_max_len=*/false, "submit").code ==
              ErrorCode::ContextOverflow);
    }

    // eval_prompt_logprobs (allow_exact_max_len == true): M fits (no decode slot needed), M + 1 -> ContextOverflow.
    {
        const std::vector<int32_t> exact(M, 42), over(M + 1u, 42);
        CHECK(inkling_validate_prompt_tokens(exact, V, M, /*allow_exact_max_len=*/true, "eval_prompt_logprobs").ok());
        CHECK(inkling_validate_prompt_tokens(over, V, M, /*allow_exact_max_len=*/true, "eval_prompt_logprobs").code ==
              ErrorCode::ContextOverflow);
    }

    // OOB token IDs: -1, INT32_MIN, V, V + 1, INT32_MAX -> InvalidArgument (prevents GPU OOB gather).
    for (int32_t bad_tok : {-1, std::numeric_limits<int32_t>::min(), static_cast<int32_t>(V),
                            static_cast<int32_t>(V + 1u), std::numeric_limits<int32_t>::max()}) {
        std::vector<int32_t> toks = {10, 20, bad_tok, 30};
        for (const bool allow_exact : {false, true}) {
            CHECK(inkling_validate_prompt_tokens(toks, V, M, allow_exact, "test").code == ErrorCode::InvalidArgument);
        }
        CHECK(inkling_validate_token_ids(toks, V, "launch_forward_48_visits").code == ErrorCode::InvalidArgument);
    }

    // Zero vocab_size rejected cleanly.
    {
        std::vector<int32_t> toks = {0};
        CHECK(inkling_validate_token_ids(toks, 0u, "zero_v").code == ErrorCode::InvalidArgument);
    }
}

void test_property_inkling_prompt_and_vocab_1000_trials() {
    constexpr uint32_t V = kVocabSizeReal;
    constexpr uint32_t M = 256u;
    std::mt19937       rng(0x494E4B35u);

    auto gen_tok = [&](uint32_t mode) -> int32_t {
        switch (mode) {
            case 0u: return static_cast<int32_t>(rng() % V);
            case 1u: return -1 - static_cast<int32_t>(rng() % 1000u);
            case 2u: return static_cast<int32_t>(V + (rng() % 1000u));
            case 3u: return std::numeric_limits<int32_t>::min();
            case 4u: return std::numeric_limits<int32_t>::max();
            case 5u: return (rng() % 2u) ? 0 : static_cast<int32_t>(V - 1u);
            default: return static_cast<int32_t>(rng());
        }
    };

    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t len = (t == 0u) ? 0u
                           : (t == 1u) ? M
                           : (t == 2u) ? (M + 1u)
                           : (t == 3u) ? (M - 1u)
                           : (rng() % (M + 65u)); // [0, M + 64]
        std::vector<int32_t> toks(len);
        // Trials 0..3 pin the length boundaries with in-vocab tokens only.
        const bool inject_oob = (t > 3u) && (len > 0u) && ((rng() % 2u) == 0u);
        for (uint32_t i = 0; i < len; ++i) {
            toks[i] = gen_tok((rng() % 5u == 0u) ? 5u : 0u);
        }
        if (inject_oob) {
            const uint32_t pos = rng() % len;
            toks[pos]          = gen_tok(1u + (rng() % 6u));
        }

        bool has_oob = false;
        for (int32_t x : toks) {
            if (x < 0 || static_cast<uint32_t>(x) >= V) has_oob = true;
        }

        // Token-only validation (defense-in-depth in launch_forward_48_visits).
        const Status tid_st = inkling_validate_token_ids(toks, V, "prop_tid");
        CHECK(tid_st.ok() == !has_oob);
        if (has_oob) CHECK(tid_st.code == ErrorCode::InvalidArgument);

        // eval_prompt_logprobs: allow_exact_max_len == true (len == M is Ok, len > M overflows).
        const Status st_plp = inkling_validate_prompt_tokens(toks, V, M, /*allow_exact_max_len=*/true, "prop_plp");
        if (len == 0u) {
            CHECK(st_plp.code == ErrorCode::InvalidArgument);
        } else if (len > M) {
            CHECK(st_plp.code == ErrorCode::ContextOverflow);
        } else if (has_oob) {
            CHECK(st_plp.code == ErrorCode::InvalidArgument);
        } else {
            CHECK(st_plp.ok());
        }

        // submit: allow_exact_max_len == false (len == M - 1 is Ok, len >= M overflows).
        const Status st_submit = inkling_validate_prompt_tokens(toks, V, M, /*allow_exact_max_len=*/false, "prop_submit");
        if (len == 0u) {
            CHECK(st_submit.code == ErrorCode::InvalidArgument);
        } else if (len >= M) {
            CHECK(st_submit.code == ErrorCode::ContextOverflow);
        } else if (has_oob) {
            CHECK(st_submit.code == ErrorCode::InvalidArgument);
        } else {
            CHECK(st_submit.ok());
        }
    }
}

} // namespace

int main() {
    test_targeted_inkling_bounds();
    test_property_inkling_prompt_and_vocab_1000_trials();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_inkling_r5_safety_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_inkling_r5_safety_cpu: PASS\n");
    return 0;
}
