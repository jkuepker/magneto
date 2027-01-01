// models/muse_glimmer/tests/test_mg_r3_safety_cpu.cpp — prefill-chunk VRAM fit at extreme sizes, and the P2P error-word
// to Status mapping.

#include "check.hpp"
#include "mg_c2r1_plan.hpp"
#include "mg_graph.hpp"
#include "mg_p2p_status.hpp"

#include <algorithm>
#include <cstdint>
#include <random>

using namespace magneto;
using namespace magneto::muse_glimmer;

namespace {

using u128 = unsigned __int128;

uint64_t random_u64(std::mt19937_64& rng) {
    switch (rng() % 4u) {
        case 0: return UINT64_MAX - rng() % 5000u;
        case 1: return (uint64_t{1} << (rng() % 64u)) + rng() % 3u - 1u;
        case 2: return rng() % (uint64_t{1} << 36);
        default: return rng();
    }
}

// The same search in 128-bit arithmetic.
uint32_t oracle_fit(uint32_t requested, uint64_t free_b, uint64_t per_row, uint64_t reserve) {
    const uint32_t lo     = std::min(requested, 1024u);
    const uint64_t usable = free_b > reserve ? free_b - reserve : 0u;
    uint32_t       p      = requested;
    while (p > lo && u128{p} * per_row > usable) p = std::max(lo, p / 2u);
    return p;
}

void test_fit_prefill_chunk() {
    // 4096 * 2^52 wraps to 0, which used to look like "fits".
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 1ull << 34, 1ull << 52, 0) == 1024u);
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 1ull << 34, UINT64_MAX, 0) == 1024u);
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 0, 0, 0) == 4096u);
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 4096, 1, 0) == 4096u);
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 4095, 1, 0) == 2048u);

    std::mt19937_64 rng(0xA3F201u);
    for (int i = 0; i < 200000; ++i) {
        const uint32_t req    = (rng() & 1u) ? 4096u : 1u + static_cast<uint32_t>(rng() % 100000u);
        const uint64_t free_b = random_u64(rng), reserve = (rng() & 1u) ? 0u : random_u64(rng);
        const uint64_t a = random_u64(rng), b = random_u64(rng);
        const uint32_t lo_cost = mg_c2r1_fit_prefill_chunk(req, free_b, std::min(a, b), reserve);
        const uint32_t hi_cost = mg_c2r1_fit_prefill_chunk(req, free_b, std::max(a, b), reserve);
        CHECK(lo_cost == oracle_fit(req, free_b, std::min(a, b), reserve));
        CHECK(hi_cost == oracle_fit(req, free_b, std::max(a, b), reserve));
        CHECK(hi_cost <= lo_cost); // a larger row never yields a larger chunk
    }
}

void test_p2p_status() {
    CHECK(MgGraphOptions{}.p2p_spin_limit == 0u); // production spins without a bound
    CHECK_OK(mg_p2p_error_status("main", 0u, 0u));
    CHECK_STATUS(mg_p2p_error_status("prefill", 1u, k_p2p::kP2PErrSpinTimeout), ErrorCode::BackendError,
                 "spin timeout on channel 'prefill', rank 1");
    std::mt19937 rng(0xA3F202u);
    for (int i = 0; i < 2000; ++i) {
        const uint32_t err = static_cast<uint32_t>(rng()) >> (rng() % 32u);
        const Status   st  = mg_p2p_error_status("main", 0u, err);
        CHECK(st.ok() == (err == 0u));
        CHECK((st.message.find("spin timeout") != std::string::npos) == ((err & k_p2p::kP2PErrSpinTimeout) != 0u));
    }
}

} // namespace

int main() {
    test_fit_prefill_chunk();
    test_p2p_status();
    return finish("test_mg_r3_safety_cpu");
}
