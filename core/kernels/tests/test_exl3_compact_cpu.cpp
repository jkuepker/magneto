// CPU unit + deterministic randomized property tests for `exl3_compact_plan.hpp` (compact 3-bucket verify MoE planner,
// adaptive Split-K, XOR-swizzled LDS staging, opt-in flag latch). No GPU, no `/dev/kfd`.

#include "exl3_compact_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

using namespace magneto::kernels;

namespace {

int g_fail = 0;

#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

enum class Routing { kUniform, kSkewedOne, kHotFew, kWithInvalid };

std::vector<int32_t> make_ids(std::mt19937& rng, uint32_t M, uint32_t topk, uint32_t E, Routing r) {
    std::vector<int32_t>                  ids(static_cast<size_t>(M) * topk);
    std::uniform_int_distribution<uint32_t> any(0u, E - 1u);
    const uint32_t                        one = any(rng);
    for (size_t q = 0; q < ids.size(); ++q) {
        uint32_t e = any(rng);
        if (r == Routing::kSkewedOne) e = one;
        if (r == Routing::kHotFew && (rng() & 3u) != 0u) e = (one + (rng() % 3u)) % E;
        ids[q] = static_cast<int32_t>(e);
        if (r == Routing::kWithInvalid && (rng() % 5u) == 0u) ids[q] = (rng() & 1u) ? -1 : static_cast<int32_t>(E);
    }
    return ids;
}

// Checks every worklist invariant for one routing draw.
void check_plan(const std::vector<int32_t>& ids, uint32_t M, uint32_t topk, uint32_t E, const Exl3CompactPlanConfig& cfg) {
    const uint32_t P = M * topk;
    std::vector<Exl3CompactWorkItem> items(kExl3CompactMaxPairs + kExl3CompactMaxM, Exl3CompactWorkItem{~0u, ~0u, 0u, 0u});
    std::vector<uint32_t>            members(P, ~0u);
    Exl3CompactPlan                  plan;
    CHECK(exl3_compact_build_plan(ids.data(), M, topk, E, cfg, items.data(), members.data(), plan));

    const uint32_t n_sh = cfg.include_shared ? exl3_compact_chunks(M, cfg.chunk) : 0u;
    CHECK(plan.n_shared == n_sh);
    CHECK(plan.n_items >= n_sh);
    const uint32_t n_routed = plan.n_items - n_sh;
    CHECK(n_routed <= exl3_compact_max_items(P, E, cfg.chunk));

    // Buckets tile [n_shared, n_items) contiguously, in large / medium / small order.
    uint32_t next = n_sh;
    for (uint32_t b = 0u; b < kExl3CompactBuckets; ++b) {
        CHECK(plan.buckets[b].begin == next);
        next += plan.buckets[b].count;
    }
    CHECK(next == plan.n_items);

    // Shared items: reserved leading slots, cover tokens [0, M) exactly once, never overlap routed slots.
    std::vector<uint32_t> tok_seen(M, 0u);
    for (uint32_t u = 0u; u < n_sh; ++u) {
        CHECK(items[u].is_shared == 1u && items[u].expert == E);
        CHECK(items[u].rows >= 1u && items[u].rows <= cfg.chunk);
        for (uint32_t j = 0u; j < items[u].rows && items[u].start + j < M; ++j) ++tok_seen[items[u].start + j];
    }
    if (cfg.include_shared) CHECK(std::all_of(tok_seen.begin(), tok_seen.end(), [](uint32_t c) { return c == 1u; }));

    std::vector<uint32_t> pair_seen(P, 0u);
    std::vector<uint32_t> pos_seen(plan.n_valid, 0u);
    for (uint32_t u = n_sh; u < plan.n_items; ++u) {
        const Exl3CompactWorkItem& it = items[u];
        CHECK(it.is_shared == 0u && it.expert < E);
        CHECK(it.rows >= 1u && it.rows <= cfg.chunk);
        const uint32_t b = exl3_compact_bucket_of(it.rows, cfg);
        CHECK(u >= plan.buckets[b].begin && u < plan.buckets[b].begin + plan.buckets[b].count);
        for (uint32_t j = 0u; j < it.rows; ++j) {
            const uint32_t pos = it.start + j;
            CHECK(pos < plan.n_valid);
            if (pos >= plan.n_valid) return;
            ++pos_seen[pos];
            const uint32_t q = members[pos];
            CHECK(q < P);
            if (q >= P) return;
            CHECK(ids[q] == static_cast<int32_t>(it.expert));
            ++pair_seen[q];
        }
    }
    uint32_t n_valid = 0u;
    for (uint32_t q = 0u; q < P; ++q) {
        const bool valid = ids[q] >= 0 && static_cast<uint32_t>(ids[q]) < E;
        n_valid += valid ? 1u : 0u;
        CHECK(pair_seen[q] == (valid ? 1u : 0u)); // zero drops, zero duplicates
    }
    CHECK(plan.n_valid == n_valid);
    CHECK(std::all_of(pos_seen.begin(), pos_seen.end(), [](uint32_t c) { return c == 1u; }));
}

void test_worklist_property() {
    std::mt19937 rng(0x5EED0C0Du);
    for (uint32_t trial = 0u; trial < 10000u && g_fail == 0; ++trial) {
        const uint32_t M    = 1u + (trial % 64u);
        const uint32_t topk = 1u + (rng() % 8u);
        const uint32_t E    = (trial % 3u == 0u) ? 256u : 1u + (rng() % 256u);
        const Routing  r    = static_cast<Routing>((trial / 64u) % 4u);
        Exl3CompactPlanConfig cfg{};
        cfg.include_shared = (trial >> 1) & 1u;
        if (trial % 7u == 0u) {
            cfg.chunk           = 1u + (rng() % 16u);
            cfg.large_min_rows  = 2u + (rng() % 15u);
            cfg.medium_min_rows = 1u + (rng() % cfg.large_min_rows);
        }
        check_plan(make_ids(rng, M, topk, E, r), M, topk, E, cfg);
    }
    // Every token -> one expert, at the shape limit (512 pairs -> 32 full items).
    check_plan(std::vector<int32_t>(kExl3CompactMaxPairs, 7), 64u, 8u, 256u, Exl3CompactPlanConfig{});
}

void test_plan_rejects_bad_shapes() {
    std::vector<int32_t>             ids(16, 0);
    std::vector<Exl3CompactWorkItem> items(64);
    std::vector<uint32_t>            members(16);
    Exl3CompactPlan                  plan;
    const Exl3CompactPlanConfig      cfg{};
    CHECK(!exl3_compact_build_plan(nullptr, 2u, 8u, 4u, cfg, items.data(), members.data(), plan));
    CHECK(!exl3_compact_build_plan(ids.data(), 0u, 8u, 4u, cfg, items.data(), members.data(), plan));
    CHECK(!exl3_compact_build_plan(ids.data(), 65u, 8u, 4u, cfg, items.data(), members.data(), plan));
    CHECK(!exl3_compact_build_plan(ids.data(), 2u, 9u, 4u, cfg, items.data(), members.data(), plan));
    CHECK(!exl3_compact_build_plan(ids.data(), 2u, 8u, 257u, cfg, items.data(), members.data(), plan));
    Exl3CompactPlanConfig wide{};
    wide.chunk = 17u;
    CHECK(!exl3_compact_build_plan(ids.data(), 2u, 8u, 4u, wide, items.data(), members.data(), plan));

    CHECK(exl3_compact_shape_ok(2u, 8u, 256u, 2048u, 512u));
    CHECK(exl3_compact_shape_ok(64u, 8u, 256u, 2048u, 512u));
    CHECK(!exl3_compact_shape_ok(1u, 8u, 256u, 2048u, 512u));
    CHECK(!exl3_compact_shape_ok(65u, 8u, 256u, 2048u, 512u));
    CHECK(!exl3_compact_shape_ok(8u, 8u, 256u, 4096u, 512u));
    CHECK(!exl3_compact_shape_ok(8u, 8u, 256u, 2048u, 500u));
}

void test_split_k() {
    const Exl3CompactPlanConfig cfg{};
    for (const uint32_t K : {128u, 256u, 384u, 512u, 1024u, 1536u, 2048u}) {
        uint32_t prev = 4u;
        for (uint32_t items = 0u; items <= 600u; ++items) {
            const uint32_t sk = exl3_compact_split_k(items, K, cfg);
            CHECK(sk == 1u || sk == 2u || sk == 4u);
            CHECK(sk <= prev);
            CHECK(K % (128u * sk) == 0u);
            prev = sk;
        }
    }
    CHECK(exl3_compact_split_k(16u, 2048u, cfg) == 4u);
    CHECK(exl3_compact_split_k(64u, 2048u, cfg) == 2u); // c=1, M=8, top-8
    CHECK(exl3_compact_split_k(288u, 2048u, cfg) == 1u); // c=8, M=64, E=256

    // Partial-sum capacity covers every smaller call (few experts included) and is monotone in P and M.
    for (const uint32_t E : {1u, 2u, 8u, 16u, 64u, 256u}) {
        uint64_t prev_rows = 0u;
        for (uint32_t P = 1u; P <= kExl3CompactMaxPairs; ++P) {
            const uint64_t rows = exl3_compact_part_rows(P, E, cfg);
            const uint32_t sk   = exl3_compact_split_k(exl3_compact_max_items(P, E, 16u), 2048u, cfg);
            CHECK(2ULL * sk * P <= rows);
            CHECK(rows >= prev_rows);
            prev_rows = rows;
        }
        uint64_t prev = 0u;
        for (uint32_t M = 2u; M <= 64u; ++M) {
            const Exl3CompactWsLayout L = exl3_compact_ws_layout(M, 8u, E, 512u, cfg);
            CHECK(L.total >= prev && L.toff >= L.off && L.part >= L.toff && L.total > L.part);
            CHECK(L.part + 4u * exl3_compact_part_rows(M * 8u, E, cfg) * 512u <= L.total);
            CHECK((L.toff % 256u) == 0u && (L.part % 256u) == 0u && (L.total % 256u) == 0u);
            prev = L.total;
        }
        CHECK(exl3_compact_ws_layout(8192u, 8u, E, 512u, cfg).total == prev);
    }
    CHECK(exl3_compact_part_rows(512u, 1u, cfg) == 2048u); // 33 items, SK = 2
    CHECK(exl3_compact_part_rows(512u, 256u, cfg) == 1024u);
    CHECK(exl3_compact_ws_layout(1u, 8u, 256u, 512u, cfg).total == 0u);
}

// Slot `s` is 8 bytes = banks `(2 s) % 32` and `(2 s + 1) % 32`.
void test_xor_swizzle() {
    static_assert(exl3_lds_xor_swizzle(0u, 0u) == 0u);
    static_assert(exl3_lds_xor_swizzle(1u, 0u) == 17u);
    for (uint32_t MT = 1u; MT <= 4u; ++MT) {
        std::set<uint32_t> all;
        for (uint32_t row = 0u; row < MT * 16u; ++row) {
            std::set<uint32_t> in_row;
            for (uint32_t v = 0u; v < kExl3LdsVecsPerRow; ++v) {
                const uint32_t s = exl3_lds_xor_swizzle(row, v);
                CHECK(s / kExl3LdsVecsPerRow == row); // stays in its row
                in_row.insert(s);
                all.insert(s);
            }
            CHECK(in_row.size() == kExl3LdsVecsPerRow);
        }
        CHECK(all.size() == static_cast<size_t>(MT) * 16u * kExl3LdsVecsPerRow); // bijection over the tile block

        for (uint32_t tile = 0u; tile < MT; ++tile) {
            // WMMA A-fragment read at k-step `j`: lane (fr, kh) reads vector `2 j + kh` of row `tile * 16 + fr`.
            for (uint32_t j = 0u; j < 8u; ++j) {
                std::array<uint32_t, 32> hits{};
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    std::set<uint32_t> banks; // the 16 lanes of one k-half
                    for (uint32_t fr = 0u; fr < 16u; ++fr) {
                        const uint32_t s = exl3_lds_xor_swizzle(tile * 16u + fr, j * 2u + kh);
                        for (uint32_t d = 0u; d < 2u; ++d) {
                            banks.insert((2u * s + d) % 32u);
                            ++hits[(2u * s + d) % 32u];
                        }
                    }
                    CHECK(banks.size() == 32u); // conflict-free
                }
                // 32 lanes x 8 B = 64 dwords: exactly two per bank, the minimum for a 256 B access.
                CHECK(std::all_of(hits.begin(), hits.end(), [](uint32_t h) { return h == 2u; }));
            }
        }
        // Staging write: 32 lanes store 32 consecutive (row, vec) vectors = two full rows -> two dwords per bank.
        for (uint32_t first = 0u; first < MT * 16u; first += 2u) {
            std::array<uint32_t, 32> hits{};
            for (uint32_t t = 0u; t < 32u; ++t) {
                const uint32_t s = exl3_lds_xor_swizzle(first + (t >> 4), t & 15u);
                for (uint32_t d = 0u; d < 2u; ++d) ++hits[(2u * s + d) % 32u];
            }
            CHECK(std::all_of(hits.begin(), hits.end(), [](uint32_t h) { return h == 2u; }));
        }
    }
}

void test_flag_latch() {
    CHECK(!exl3_compact_parse_flag(nullptr));
    CHECK(!exl3_compact_parse_flag(""));
    CHECK(!exl3_compact_parse_flag("0"));
    CHECK(!exl3_compact_parse_flag("10"));
    CHECK(!exl3_compact_parse_flag("true"));
    CHECK(exl3_compact_parse_flag("1"));

    unsetenv("MAGNETO_EXL3_MOE_VERIFY_COMPACT");
    CHECK(!exl3_moe_verify_compact_enabled()); // default OFF
    setenv("MAGNETO_EXL3_MOE_VERIFY_COMPACT", "1", 1);
    CHECK(!exl3_moe_verify_compact_enabled()); // latched: a later env change is ignored
    exl3_moe_verify_compact_override().store(1);
    CHECK(exl3_moe_verify_compact_enabled());
    exl3_moe_verify_compact_override().store(-1);
    CHECK(!exl3_moe_verify_compact_enabled());
}

} // namespace

int main() {
    test_flag_latch();
    test_worklist_property();
    test_plan_rejects_bad_shapes();
    test_split_k();
    test_xor_swizzle();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_exl3_compact_cpu: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::puts("test_exl3_compact_cpu: PASS");
    return 0;
}
