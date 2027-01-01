// models/muse_glimmer/tests/test_mg_r4_safety_cpu.cpp — Round 4 targeted regression + deterministic-seed
// randomized property tests for Muse-Glimmer (pure C++20 CPU):
//   1. Prompt & vocab bounds validation (`submit` < max_model_len, `eval_prompt_logprobs` <= max_model_len).
//   2. `max_slots` clamping (`1u` unless multi-slot serving is active, default `MgGraphOptions::max_slots == 1u`).
//   3. `mg_compute_prompt_logprobs_row` NaN/+Inf/-Inf sanitization before `std::partial_sort` and `mx`/`lse`
//      (targeted + 1,000 random adversarial float vectors).
//   4. `mg_sample_logits` NaN/+Inf temperature & NaN/+Inf logit sanitization (targeted + 1,000 random vectors).

#include "check.hpp"
#include "mg_graph.hpp"
#include "mg_safety_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::muse_glimmer;

void test_vocab_and_context_bounds() {
    constexpr uint32_t kVocab  = 200064u;
    constexpr uint32_t kMaxLen = 64u;

    // Empty prompt rejected for both submit and eval_prompt_logprobs.
    CHECK(mg_validate_prompt_tokens({}, kVocab, kMaxLen, false).code == ErrorCode::InvalidArgument);
    CHECK(mg_validate_prompt_tokens({}, kVocab, kMaxLen, true).code == ErrorCode::InvalidArgument);

    // Exact max_model_len: rejected for submit (< max_model_len), allowed for eval_prompt_logprobs (<= max_model_len).
    std::vector<int32_t> exact(kMaxLen, 7);
    CHECK(mg_validate_prompt_tokens(exact, kVocab, kMaxLen, false).code == ErrorCode::ContextOverflow);
    CHECK(mg_validate_prompt_tokens(exact, kVocab, kMaxLen, true).ok());

    // max_model_len + 1 rejected for both.
    std::vector<int32_t> over(kMaxLen + 1u, 7);
    CHECK(mg_validate_prompt_tokens(over, kVocab, kMaxLen, false).code == ErrorCode::ContextOverflow);
    CHECK(mg_validate_prompt_tokens(over, kVocab, kMaxLen, true).code == ErrorCode::ContextOverflow);

    // Negative and >= vocab_size token IDs rejected for both.
    std::vector<int32_t> neg = {1, 2, -1, 3};
    CHECK(mg_validate_prompt_tokens(neg, kVocab, kMaxLen, false).code == ErrorCode::InvalidArgument);
    CHECK(mg_validate_prompt_tokens(neg, kVocab, kMaxLen, true).code == ErrorCode::InvalidArgument);

    std::vector<int32_t> oob = {1, static_cast<int32_t>(kVocab), 3};
    CHECK(mg_validate_prompt_tokens(oob, kVocab, kMaxLen, false).code == ErrorCode::InvalidArgument);
    CHECK(mg_validate_prompt_tokens(oob, kVocab, kMaxLen, true).code == ErrorCode::InvalidArgument);

    // Boundary valid tokens (0 and vocab_size - 1) accepted.
    std::vector<int32_t> valid = {0, static_cast<int32_t>(kVocab - 1u)};
    CHECK(mg_validate_prompt_tokens(valid, kVocab, kMaxLen, false).ok());
    CHECK(mg_validate_prompt_tokens(valid, kVocab, kMaxLen, true).ok());

    // Seeded randomized property test (500 trials).
    std::mt19937 rng(0x4D475642u);
    for (uint32_t t = 0; t < 500u; ++t) {
        const uint32_t V   = 16u + (rng() % 512u);
        const uint32_t ML  = 8u + (rng() % 64u);
        const uint32_t len = rng() % (ML + 8u);
        const bool     plp = (t & 1u) != 0u;

        std::vector<int32_t> toks(len);
        bool                 has_bad_tok = false;
        for (uint32_t i = 0; i < len; ++i) {
            const uint32_t kind = rng() % 10u;
            if (kind == 0u) {
                toks[i]     = -1 - static_cast<int32_t>(rng() % 100u);
                has_bad_tok = true;
            } else if (kind == 1u) {
                toks[i]     = static_cast<int32_t>(V + (rng() % 100u));
                has_bad_tok = true;
            } else {
                toks[i] = static_cast<int32_t>(rng() % V);
            }
        }
        const Status st = mg_validate_prompt_tokens(toks, V, ML, plp);
        if (len == 0u) {
            CHECK(st.code == ErrorCode::InvalidArgument);
        } else if (plp ? (len > ML) : (len >= ML)) {
            CHECK(st.code == ErrorCode::ContextOverflow);
        } else if (has_bad_tok) {
            CHECK(st.code == ErrorCode::InvalidArgument);
        } else {
            CHECK(st.ok());
        }
    }
}

void test_max_slots_clamp() {
    MgGraphOptions def_opts{};
    CHECK(def_opts.max_slots == 1u);
    // Serialized slot-0 engine clamps any max_num_seqs to 1u.
    for (uint32_t req : {0u, 1u, 2u, 4u, 16u, 64u}) {
        CHECK(mg_effective_max_slots(req, false) == 1u);
    }
    // Multi-slot opt-in clamps to [1, 4].
    CHECK(mg_effective_max_slots(0u, true) == 1u);
    CHECK(mg_effective_max_slots(1u, true) == 1u);
    CHECK(mg_effective_max_slots(3u, true) == 3u);
    CHECK(mg_effective_max_slots(16u, true) == 4u);
}

std::vector<float> make_adversarial_logits(std::mt19937& rng, uint32_t V) {
    const float        qnan = std::numeric_limits<float>::quiet_NaN();
    const float        pinf = std::numeric_limits<float>::infinity();
    const float        ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> v(V);
    const uint32_t     mode = rng() % 6u;
    for (uint32_t i = 0; i < V; ++i) {
        if (mode == 0u) {
            v[i] = qnan;
        } else if (mode == 1u) {
            v[i] = (rng() % 3u == 0u) ? qnan : ((rng() % 2u == 0u) ? ninf : pinf);
        } else if (mode == 2u) {
            const uint32_t k = rng() % 5u;
            v[i]             = (k == 0u) ? qnan : (k == 1u) ? pinf : (k == 2u) ? ninf : (float(int32_t(rng() % 200) - 100) * 0.25f);
        } else if (mode == 3u) {
            v[i] = (i == V - 1u) ? -1000.0f : ((rng() % 4u == 0u) ? qnan : float(int32_t(rng() % 40) - 20));
        } else if (mode == 4u) {
            v[i] = (rng() % 2u == 0u) ? qnan : (1e30f * (rng() % 2u ? 1.0f : -1.0f));
        } else {
            v[i] = float(int32_t(rng() % 1000) - 500) * 0.05f;
        }
    }
    return v;
}

void test_logprobs_nan_inf_property() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // Targeted regression: NaNs mixed into logits must never crash partial_sort or produce NaN logprobs.
    {
        std::vector<float> lg = {qnan, 2.0f, qnan, 5.0f, ninf, 5.0f, qnan, -1.0f};
        std::vector<LogprobEntry> out;
        mg_compute_prompt_logprobs_row(lg, 4u, 7, &out);
        CHECK(out.size() == 4u); // finite entries are 3(5.0), 5(5.0), 1(2.0), 7(-1.0) -> actual(7) is rank 4
        CHECK(out[0].token_id == 3 && out[0].rank == 1); // tie at 5.0 -> lower id 3 wins
        CHECK(out[1].token_id == 5 && out[1].rank == 2);
        CHECK(out[2].token_id == 1 && out[2].rank == 3);
        CHECK(out[3].token_id == 7 && out[3].rank == 4);
    }
    {
        std::vector<float> lg = {qnan, 2.0f, qnan, 5.0f, ninf, 5.0f, 1.0f, -1.0f};
        std::vector<LogprobEntry> out;
        mg_compute_prompt_logprobs_row(lg, 3u, 7, &out);
        CHECK(out.size() == 4u); // top-3 (3, 5, 1) + actual(7) at rank 5 (after 6)
        CHECK(out[0].token_id == 3 && out[0].rank == 1);
        CHECK(out[1].token_id == 5 && out[1].rank == 2);
        CHECK(out[2].token_id == 1 && out[2].rank == 3);
        CHECK(out[3].token_id == 7 && out[3].rank == 5);
        for (const auto& e : out) {
            CHECK(!std::isnan(e.logprob));
            CHECK(e.logprob <= 1e-5f);
        }
    }
    // Targeted regression: +Inf logits produce finite -log(count) for +Inf entries and -inf elsewhere (never NaN).
    {
        std::vector<float> lg = {qnan, pinf, 3.0f, pinf, ninf};
        std::vector<LogprobEntry> out;
        mg_compute_prompt_logprobs_row(lg, 3u, 2, &out);
        CHECK(out[0].token_id == 1 && out[1].token_id == 3);
        CHECK(std::fabs(out[0].logprob - float(-std::log(2.0))) < 1e-5f);
        CHECK(std::fabs(out[1].logprob - float(-std::log(2.0))) < 1e-5f);
        for (const auto& e : out) CHECK(!std::isnan(e.logprob));
    }

    // 1,000-trial seeded property test over adversarial float vectors.
    std::mt19937 rng(0x4D474C50u);
    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t     V      = 4u + (rng() % 128u);
        const uint32_t     K      = 1u + (rng() % std::min<uint32_t>(V, 20u));
        const int32_t      actual = static_cast<int32_t>(rng() % V);
        std::vector<float> lg     = make_adversarial_logits(rng, V);

        std::vector<LogprobEntry> out;
        mg_compute_prompt_logprobs_row(lg, K, actual, &out);
        CHECK(out.size() >= K && out.size() <= K + 1u);
        bool found_actual = false;
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(out[i].token_id >= 0 && static_cast<uint32_t>(out[i].token_id) < V);
            CHECK(!std::isnan(out[i].logprob));
            CHECK(out[i].logprob <= 1e-4f);
            if (out[i].token_id == actual) found_actual = true;
            if (i > 0u && i < K) {
                CHECK(out[i].rank == static_cast<int32_t>(i + 1u));
                CHECK(out[i - 1u].logprob >= out[i].logprob - 1e-5f);
            }
        }
        CHECK(found_actual);
    }
}

void test_sample_logits_nan_inf_property() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // Targeted regression: +Inf and NaN temperature must fall back to greedy valid argmax (never last token).
    {
        std::vector<float> lg = {qnan, pinf, 1.0f, 9.0f, -5.0f, ninf};
        std::mt19937_64    rng(12345ULL);
        for (float bad_t : {pinf, ninf, qnan, 0.0f, -1.0f, std::numeric_limits<float>::denorm_min()}) {
            SamplingParams sp{};
            sp.temperature = bad_t;
            const int32_t tok = mg_sample_logits(lg, sp, rng);
            CHECK(tok == 3); // highest finite logit is index 3 (9.0f), NOT pinf (1) and NOT last (5)
        }
    }

    // 1,000-trial seeded property test across adversarial logits & temperatures.
    std::mt19937    rng(0x4D47534Du);
    std::mt19937_64 srng(0x9E3779B97F4A7C15ULL);
    const float     temps[] = {0.0f, -0.5f, 0.7f, 1.5f, 1e-38f, std::numeric_limits<float>::denorm_min(), pinf, ninf, qnan};
    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t     V  = 4u + (rng() % 96u);
        std::vector<float> lg = make_adversarial_logits(rng, V);
        SamplingParams     sp{};
        sp.temperature = temps[rng() % (sizeof(temps) / sizeof(temps[0]))];
        sp.top_k       = (rng() % 3u == 0u) ? 0 : static_cast<int32_t>(1u + (rng() % V));
        sp.top_p       = (rng() % 3u == 0u) ? 1.0f : (0.1f + 0.85f * float(rng() % 100u) / 100.0f);
        sp.min_p       = (rng() % 3u == 0u) ? 0.0f : (0.05f * float(rng() % 10u));
        if (rng() % 4u == 0u) {
            sp.logit_bias.emplace_back(static_cast<int32_t>(rng() % V), (rng() % 2u) ? qnan : pinf);
        }

        const int32_t tok = mg_sample_logits(lg, sp, srng);
        CHECK(tok >= 0 && static_cast<uint32_t>(tok) < V);

        // Compute effective logits after bias to verify we NEVER return a NaN/masked token when finite ones exist.
        std::vector<float> eff = lg;
        for (const auto& [tid, b] : sp.logit_bias) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) eff[static_cast<uint32_t>(tid)] += b;
        }
        bool any_finite = false;
        for (float x : eff) any_finite = any_finite || std::isfinite(x);
        if (any_finite) {
            CHECK(std::isfinite(eff[static_cast<uint32_t>(tok)]));
            if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) {
                CHECK(tok == mg_greedy_valid_argmax(eff));
            }
        }
    }
}

} // namespace

int main() {
    test_vocab_and_context_bounds();
    test_max_slots_clamp();
    test_logprobs_nan_inf_property();
    test_sample_logits_nan_inf_property();
    return finish("test_mg_r4_safety_cpu");
}
