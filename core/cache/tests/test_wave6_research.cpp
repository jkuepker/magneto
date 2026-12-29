// core/cache/tests/test_wave6_research.cpp — deterministic property tests of the armature Wave 6 research primitives as
// pinned by magneto: `CertHeadIndex`, `spec_early_reject_rows`, `TokenRecyclerDrafter` / `HybridRecyclerDrafter` and
// `WhtQjlSketch`.

#include "armature/cert_head.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

namespace ac = armature::cache;

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

std::vector<float> gaussian(std::mt19937& rng, size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float>              v(n);
    for (float& x : v) x = d(rng);
    return v;
}

float dot(const float* a, const float* b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Certified argmax == brute force, including exact ties (duplicate rows) and near ties.
void test_cert_head() {
    std::mt19937 rng(0xCE47u);
    for (int trial = 0; trial < 60; ++trial) {
        const uint32_t     D = (trial % 2) ? 256u : 192u, V = 32u + rng() % 480u;
        std::vector<float> w = gaussian(rng, size_t(V) * D);
        std::copy_n(w.begin(), D, w.begin() + size_t(V - 1u) * D);               // exact tie with row 0
        std::copy_n(w.begin(), D, w.begin() + size_t(V / 2u) * D);
        w[size_t(V / 2u) * D] = std::nextafter(w[size_t(V / 2u) * D], 1e9f);     // near tie
        ac::CertHeadIndex idx;
        CHECK(idx.build_f32(w, V, D).ok());
        for (int q = 0; q < 8; ++q) {
            std::vector<float> x = gaussian(rng, D);
            if (q == 0) std::copy_n(w.begin(), D, x.begin()); // make the tied rows win
            const int32_t     want = ac::CertHeadIndex::brute_force_argmax_f32(x, w, V, D);
            ac::CertHeadStats st;
            CHECK(idx.certified_argmax_f32(x, w, {}, &st) == want);
            CHECK(st.total_exact_dots + st.pruned_rows == V);
        }
    }
}

// Every skipped verify row is unreachable: an earlier draft differs from that row's true argmax.
void test_spec_early_reject() {
    std::mt19937 rng(0x5EEDu);
    uint64_t     skipped = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const uint32_t     D = 16u, V = 24u, R = 2u + rng() % 4u;
        std::vector<float> w = gaussian(rng, size_t(V) * D), h = gaussian(rng, size_t(R) * D);
        auto score  = [&](uint32_t row, int32_t v) { return dot(&h[size_t(row) * D], &w[size_t(v) * D], D); };
        auto argmax = [&](uint32_t row) {
            int32_t best = 0;
            for (int32_t v = 1; v < int32_t(V); ++v) {
                if (score(row, v) > score(row, best)) best = v;
            }
            return best;
        };
        std::vector<int32_t> drafts(R - 1u), seeds;
        for (uint32_t j = 0; j + 1u < R; ++j) drafts[j] = (rng() % 3u) ? argmax(j) : int32_t(rng() % V);
        for (int i = 0; i < 4; ++i) seeds.push_back(int32_t(rng() % V));
        const uint32_t active = ac::spec_early_reject_rows(R, drafts, seeds, score);
        CHECK(active >= 1u && active <= R);
        uint32_t accepted = 1u; // rows the greedy verify actually consumes
        while (accepted < R && drafts[accepted - 1u] == argmax(accepted - 1u)) ++accepted;
        CHECK(active >= accepted);
        skipped += R - active;
    }
    CHECK(skipped > 0u);
}

void test_token_recycler() {
    ac::TokenRecyclerConfig cfg;
    cfg.min_edge_weight = 3u;
    const std::vector<int32_t> stops{99};
    ac::TokenRecyclerDrafter   d(cfg, stops);
    const std::vector<int32_t> cycle{10, 11, 12, 99, 10};
    int32_t                    out[7];
    d.ingest(cycle.data(), cycle.size());
    CHECK(d.propose(out, 7u) == 0u); // seen once: below the confidence floor
    for (int i = 0; i < 3; ++i) d.ingest(cycle.data(), cycle.size());
    const uint32_t k = d.propose(out, 7u);
    CHECK(k == 2u && out[0] == 11 && out[1] == 12); // never proposes a stop id

    // Random streams: bounded, deterministic, stop-free, and the trees are topologically ordered.
    std::mt19937 rng(0x70CEu);
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<int32_t> s(16u + rng() % 200u);
        for (int32_t& t : s) t = int32_t(rng() % 12u) + ((rng() % 17u) == 0u ? 99 - 5 : 0);
        ac::HybridRecyclerDrafter a({}, stops), b({}, stops);
        a.ingest(s.data(), s.size());
        for (int32_t t : s) b.ingest(&t, 1u);
        int32_t        x[3], y[3];
        const uint32_t ka = a.propose(x, 3u), kb = b.propose(y, 3u);
        CHECK(ka <= 3u && ka == kb && std::equal(x, x + ka, y));
        for (uint32_t i = 0; i < ka; ++i) CHECK(x[i] != 99);
        ac::DraftTreeNode tree[8];
        const uint32_t    n = a.propose_tree(tree, 8u, 4u);
        CHECK(n <= 8u);
        for (uint32_t i = 0; i < n; ++i) {
            CHECK(tree[i].parent_idx < int32_t(i) && tree[i].depth >= 1u && tree[i].depth <= 4u && tree[i].token_id != 99);
        }
    }
}

void test_wht_qjl() {
    std::mt19937       rng(0x9B1Eu);
    const uint32_t     N = 512u, D = 256u, K = 16u;
    std::vector<float> keys = gaussian(rng, size_t(N) * D);
    for (uint8_t bits : {uint8_t(1), uint8_t(2)}) {
        ac::WhtQjlSketch sk;
        ac::WhtQjlConfig cfg;
        cfg.bits_per_dim = bits;
        CHECK(sk.encode(keys, N, D, cfg).ok());
        CHECK(sk.num_keys() == N && sk.bytes_per_key() == size_t(D) * bits / 8u + 4u);
        double recall = 0.0;
        for (uint32_t q = 0; q < 16u; ++q) {
            std::vector<float> query = gaussian(rng, D);
            for (uint32_t i = 0; i < D; ++i) query[i] = 0.3f * query[i] + keys[size_t(q * 31u) * D + i];
            auto       exact  = [&](int32_t i) { return dot(query.data(), &keys[size_t(i) * D], D); };
            const auto oracle = ac::exact_topk_indices(N, K, exact);
            const auto all    = sk.prefilter_topk(query, N, K, exact);
            CHECK(ac::compute_recall_at_k(all, oracle) == 1.0); // unfiltered = exact
            recall += ac::compute_recall_at_k(sk.prefilter_topk(query, N / 4u, K, exact), oracle);
        }
        CHECK(recall / 16.0 > 0.6); // far above the 0.25 of a random quarter
    }
}

} // namespace

int main() {
    test_cert_head();
    test_spec_early_reject();
    test_token_recycler();
    test_wht_qjl();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_wave6_research: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::puts("test_wave6_research: all checks passed");
    return 0;
}
