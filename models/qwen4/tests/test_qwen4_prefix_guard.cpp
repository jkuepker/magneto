// models/qwen4/tests/test_qwen4_prefix_guard.cpp — short-chat snapshot guard policy (header-only: links without HIP,
// unlike `test_qwen4_cpu`; the cache-level behaviour is covered there).

#include "qwen4_prefix_cache.hpp"

#include <cstdio>
#include <random>
#include <string>

namespace {
int g_fail = 0;
#define CHECK(c)                                                               \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)
} // namespace

int main() {
    using magneto::qwen4::q4_parse_min_cache_tokens;
    using magneto::qwen4::q4_skip_short_snapshot;

    CHECK(q4_parse_min_cache_tokens(nullptr) == 512u);
    for (const char* bad : {"", " ", "-1", "abc", "12x", "4294967296", "99999999999999999999"}) {
        CHECK(q4_parse_min_cache_tokens(bad) == 512u);
    }
    CHECK(q4_parse_min_cache_tokens("0") == 0u);
    CHECK(q4_parse_min_cache_tokens(" 256 ") == 256u);
    CHECK(q4_parse_min_cache_tokens("4294967295") == 4294967295u);

    std::mt19937 rng(0x51407u);
    for (int i = 0; i < 2000; ++i) {
        const uint32_t n      = rng() % 2048u;
        const uint32_t floor  = (i % 7 == 0) ? 0u : rng() % 1024u;
        const bool     pinned = (rng() & 1u) != 0u;
        const bool     skip   = q4_skip_short_snapshot(n, floor, pinned);
        CHECK(skip == (!pinned && floor != 0u && n < floor));
        CHECK(q4_parse_min_cache_tokens(std::to_string(floor).c_str()) == floor);
    }
    if (g_fail != 0) return 1;
    std::puts("test_qwen4_prefix_guard: all checks passed");
    return 0;
}
