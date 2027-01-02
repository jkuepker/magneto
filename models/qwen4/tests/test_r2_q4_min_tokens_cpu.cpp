// R2 regression: Qwen4 `min_tokens = N` means the first N generated tokens never stop the request.

#include "../src/qwen4_verify_util.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using namespace magneto;
    using namespace magneto::qwen4;
    int failures = 0;

    std::mt19937 rng(0x414Eu);
    for (int trial = 0; trial < 5000; ++trial) {
        SamplingParams sp;
        sp.min_tokens     = rng() % 24u;
        sp.max_tokens     = 1u + rng() % 48u;
        sp.stop_token_ids = {7};
        const int32_t        stop = rng() % 2u == 0u ? 7 : kTokImEnd;
        std::vector<int32_t> toks(64, stop);  // a stop token at every position
        const uint32_t done = rng() % (sp.max_tokens);
        const uint32_t n    = count_deliverable_tokens(toks.data(), 64u, done, 0u, 100000u, sp);
        // The request ends on token number min(N + 1, max_tokens).
        const uint32_t end  = std::min(std::max(sp.min_tokens + 1u, done + 1u), sp.max_tokens);
        if (done + n != end) {
            std::fprintf(stderr, "trial %d: min=%u max=%u done=%u n=%u\n", trial, sp.min_tokens, sp.max_tokens, done, n);
            ++failures;
        }
    }
    for (uint32_t n = 0; n < 16u; ++n) {
        if (n > 0u && qwen4_stop_allowed(n, n)) ++failures;
        if (!qwen4_stop_allowed(n + 1u, n)) ++failures;
    }

    if (failures != 0) {
        std::fprintf(stderr, "test_r2_q4_min_tokens_cpu: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_r2_q4_min_tokens_cpu: OK\n");
    return 0;
}
