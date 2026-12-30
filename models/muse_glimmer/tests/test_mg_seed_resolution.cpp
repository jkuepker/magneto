// models/muse_glimmer/tests/test_mg_seed_resolution.cpp — Unit & deterministic property tests for the
// Muse-Glimmer constant-seed bugfix and unified `armature::resolve_request_seed` contract across engines.

#include "check.hpp"

#include "armature/types.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <unordered_set>
#include <vector>

namespace magneto::muse_glimmer {
uint64_t resolve_mg_request_seed(const SamplingParams& sp, uint64_t request_id,
                                 uint64_t process_entropy) noexcept;
uint64_t resolve_mg_request_seed(const SamplingParams& sp, uint64_t request_id) noexcept;
} // namespace magneto::muse_glimmer

namespace {

using magneto::SamplingParams;
using magneto::muse_glimmer::resolve_mg_request_seed;

void test_explicit_seed_verbatim() {
    const uint64_t explicit_seeds[] = {
        0ULL,
        1ULL,
        42ULL,
        0x9E3779B97F4A7C15ULL,
        0xFFFFFFFFFFFFFFFFULL,
        0x123456789ABCDEF0ULL,
    };
    const uint64_t entropies[] = {
        0ULL,
        1ULL,
        0xDEADBEEFCAFEBABEULL,
        0xA5A5A5A55A5A5A5AULL,
    };

    for (uint64_t seed : explicit_seeds) {
        SamplingParams sp{};
        sp.has_seed    = true;
        sp.seed        = seed;
        sp.temperature = 0.7f;

        for (uint64_t ent : entropies) {
            for (uint64_t req_id = 0u; req_id < 64u; ++req_id) {
                CHECK(resolve_mg_request_seed(sp, req_id, ent) == seed);
                CHECK(armature::resolve_request_seed(sp, req_id, ent) == seed);
            }
        }
        // Default process-entropy overload must also preserve explicit seed verbatim (including 0).
        CHECK(resolve_mg_request_seed(sp, 0ULL) == seed);
        CHECK(resolve_mg_request_seed(sp, 99999ULL) == seed);
    }
}

void test_unseeded_never_collapses_across_10k_requests() {
    constexpr uint64_t kNumRequests = 10000u;
    constexpr uint64_t kOldConstBug = 0x9E3779B97F4A7C15ULL;

    SamplingParams unseeded{};
    unseeded.has_seed    = false;
    unseeded.seed        = 0ULL;
    unseeded.temperature = 0.7f;

    // 1. Live process entropy: 10,000 sequential request IDs must produce 10,000 distinct seeds
    //    and NEVER collapse to the historical constant-seed bug.
    std::unordered_set<uint64_t> seen_live;
    seen_live.reserve(kNumRequests);
    uint64_t old_const_hits = 0u;
    for (uint64_t req_id = 1u; req_id <= kNumRequests; ++req_id) {
        const uint64_t s = resolve_mg_request_seed(unseeded, req_id);
        CHECK(s == armature::resolve_request_seed(unseeded, req_id));
        if (s == kOldConstBug) ++old_const_hits;
        seen_live.insert(s);
    }
    CHECK(seen_live.size() == kNumRequests);
    CHECK(old_const_hits == 0u);

    // 2. Deterministic distinct process entropies: same request_id across distinct process entropies
    //    must produce distinct seeds (no cross-restart repetition), and each entropy yields 10,000
    //    unique seeds across request_id = 0..9999.
    const uint64_t entropies[] = {
        0x0123456789ABCDEFULL,
        0xFEDCBA9876543210ULL,
        0x9E3779B97F4A7C15ULL,
        0xD1B54A32D192ED03ULL,
    };
    std::vector<std::vector<uint64_t>> per_ent(4);
    for (size_t e = 0; e < 4; ++e) {
        per_ent[e].reserve(kNumRequests);
        std::unordered_set<uint64_t> seen;
        seen.reserve(kNumRequests);
        for (uint64_t req_id = 0u; req_id < kNumRequests; ++req_id) {
            const uint64_t s = resolve_mg_request_seed(unseeded, req_id, entropies[e]);
            CHECK(s == armature::resolve_request_seed(unseeded, req_id, entropies[e]));
            seen.insert(s);
            per_ent[e].push_back(s);
        }
        CHECK(seen.size() == kNumRequests);
    }

    // Cross-entropy independence: for every request_id, all 4 entropies yield distinct seeds.
    for (uint64_t req_id = 0u; req_id < kNumRequests; ++req_id) {
        for (size_t a = 0; a < 4; ++a) {
            for (size_t b = a + 1; b < 4; ++b) {
                CHECK(per_ent[a][req_id] != per_ent[b][req_id]);
            }
        }
    }
}

void test_process_entropy_nonzero_and_stable() {
    const uint64_t e0 = armature::process_seed_entropy();
    const uint64_t e1 = armature::process_seed_entropy();
    CHECK(e0 != 0ULL);
    CHECK(e0 == e1);
}

} // namespace

int main() {
    test_explicit_seed_verbatim();
    test_unseeded_never_collapses_across_10k_requests();
    test_process_entropy_nonzero_and_stable();
    return finish("test_mg_seed_resolution");
}
