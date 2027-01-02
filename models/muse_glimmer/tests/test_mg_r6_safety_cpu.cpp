// models/muse_glimmer/tests/test_mg_r6_safety_cpu.cpp — json_schema fail-closed + min_tokens contract (pure CPU).

#include "mg_safety_helpers.hpp"

#include <cstdint>
#include <cstdio>
#include <random>

namespace {

using namespace magneto;
using namespace magneto::muse_glimmer;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

} // namespace

int main() {
    CHECK(mg_validate_json_schema("").ok());
    CHECK(mg_validate_json_schema("{}").code == ErrorCode::Unsupported);
    CHECK(mg_validate_json_schema(R"({"type":"object"})").code == ErrorCode::Unsupported);

    // A model that only ever emits stop tokens delivers exactly min_tokens + 1 of them.
    std::mt19937 rng(0x6D67u);
    for (int t = 0; t < 1000; ++t) {
        const uint32_t n = t < 4 ? uint32_t(t) : rng() % 200u;
        uint32_t       generated = 0;
        bool           stopped   = false;
        while (!stopped) {
            stopped = mg_stop_allowed(generated, n);
            ++generated;
        }
        CHECK(generated == n + 1u);
    }
    if (g_fail != 0) return 1;
    std::puts("test_mg_r6_safety_cpu: OK");
    return 0;
}
