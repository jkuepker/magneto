// models/nemochonk/tests/test_nemochonk_c2r1_cpu.cpp — C2R1 concatenated DSA projection planner: unit + seeded property
// tests. Zero HIP headers. Plain `main`; exits non-zero on any failure.

#include "../src/nemochonk_c2r1_helpers.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace magneto::nemochonk;

namespace {
int g_fail = 0;
}

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)

int main() {
    // NemoChonk-95B TP=2 geometry: 8 local DSA heads x 256, MQA 1 x 256, indexer head 128.
    constexpr NcDsaConcatPlan prod{2048u, 256u, 256u, 128u};
    static_assert(prod.ok() && prod.cols() == 2688u && prod.kv_cols() == 640u);
    static_assert(prod.off_k() == 2048u && prod.off_v() == 2304u && prod.off_ik() == 2560u);
    CHECK(nc_dsa_concat_bytes(4096u, prod.cols()) == 4096ull * 2688ull * 2ull);
    CHECK(!NcDsaConcatPlan{}.ok());

    std::mt19937 rng(0xC2A10002u);
    for (int it = 0; it < 20000; ++it) {
        auto            seg = [&] { return (rng() & 7u) == 0u ? uint32_t(rng() % 600u) : 128u * uint32_t(rng() % 20u); };
        NcDsaConcatPlan p{seg(), seg(), seg(), seg()};
        const bool      want = p.q && p.k && p.v && p.ik && p.q % 128u == 0u && p.k % 128u == 0u && p.v % 128u == 0u &&
                          p.ik % 128u == 0u;
        CHECK(p.ok() == want);
        // Segments tile [0, cols) contiguously; the KV-only weight is exactly the suffix starting at off_k.
        CHECK(p.off_q() + p.q == p.off_k() && p.off_k() + p.k == p.off_v() && p.off_v() + p.v == p.off_ik());
        CHECK(p.off_ik() + p.ik == p.cols() && p.off_k() + p.kv_cols() == p.cols());
        if (want) CHECK(p.off_k() % 128u == 0u && p.off_v() % 128u == 0u && p.off_ik() % 128u == 0u);
    }

    unsetenv("MAGNETO_NC_C2R1_DSA_CONCAT");
    unsetenv("MAGNETO_NO_NC_C2R1_DSA_CONCAT");
    CHECK(!nc_c2r1_dsa_concat_enabled());
    setenv("MAGNETO_NC_C2R1_DSA_CONCAT", "1", 1);
    CHECK(nc_c2r1_dsa_concat_enabled());
    setenv("MAGNETO_NO_NC_C2R1_DSA_CONCAT", "1", 1);
    CHECK(!nc_c2r1_dsa_concat_enabled());
    unsetenv("MAGNETO_NO_NC_C2R1_DSA_CONCAT");
    setenv("MAGNETO_NC_C2R1_DSA_CONCAT", "0", 1);
    CHECK(!nc_c2r1_dsa_concat_enabled());

    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_c2r1_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_c2r1_cpu: ALL PASS\n");
    return 0;
}
