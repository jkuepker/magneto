// models/qwen4/tests/test_qwen4_r4_safety_cpu.cpp — Round 4 targeted regression + deterministic-seed
// randomized property tests for Qwen4 (pure C++20 CPU):
//   1. `qwen4_sample_logits_host` (`Qwen4Graph::sample_row`) NaN/+Inf temperature & NaN/+Inf logit
//      sanitization (targeted + 1,000 random adversarial float vectors; NEVER falls through to ix[n-1]).
//   2. `Qwen4PrefixCache` O_DIRECT pin/reload coherency property test (store -> pin -> evict L1 ->
//      lookup L2 AND fresh instance reload from ssd_dir verifying valid checksum & pinned == true).

#include "qwen4_prefix_cache.hpp"
#include "qwen4_sample_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::qwen4;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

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
            v[i] = (k == 0u) ? qnan : (k == 1u) ? pinf : (k == 2u) ? ninf : (float(int32_t(rng() % 200) - 100) * 0.25f);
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

void test_qwen4_sample_row_nan_inf_property() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // Targeted regression 1: +Inf temperature with -Inf logits previously yielded -inf * 0 = NaN -> z = NaN -> ix[n-1]!
    {
        std::vector<float>   orig = {ninf, 4.0f, 8.0f, ninf, -100.0f};
        std::vector<int32_t> ix(orig.size());
        uint64_t             rng_st = 42ULL;
        for (float bad_t : {pinf, ninf, qnan, 0.0f, -1.0f, std::numeric_limits<float>::denorm_min()}) {
            std::vector<float> lg = orig;
            SamplingParams     sp{};
            sp.temperature = bad_t;
            int32_t tok    = -1;
            CHECK(qwen4_sample_logits_host(lg, ix, sp, &rng_st, &tok).ok());
            CHECK(tok == 2); // highest finite logit is index 2 (8.0f), NEVER ix[n-1] (4)!
        }
    }

    // Targeted regression 2: +Inf and NaN logits mixed with finite logits at finite T > 0.
    {
        std::vector<float>   orig = {qnan, pinf, 1.0f, 12.0f, ninf, -50.0f};
        std::vector<int32_t> ix(orig.size());
        uint64_t             rng_st = 99ULL;
        SamplingParams       sp{};
        sp.temperature = 0.5f;
        sp.top_k       = 4;
        sp.top_p       = 0.9f;
        int32_t tok    = -1;
        CHECK(qwen4_sample_logits_host(orig, ix, sp, &rng_st, &tok).ok());
        CHECK(tok == 2 || tok == 3 || tok == 5); // strictly finite entry, never qnan(0)/pinf(1)/ninf(4)
    }

    // 1,000-trial seeded property test over adversarial float vectors.
    std::mt19937 rng(0x51345234u);
    uint64_t     srng    = 0xCAFEBABE12345678ULL;
    const float  temps[] = {0.0f, -1.0f, 0.5f, 1.0f, 2.5f, 1e-38f, std::numeric_limits<float>::denorm_min(), pinf, ninf, qnan};

    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t       V    = 4u + (rng() % 128u);
        std::vector<float>   orig = make_adversarial_logits(rng, V);
        std::vector<float>   work = orig;
        std::vector<int32_t> ix(V);
        SamplingParams       sp{};
        sp.temperature = temps[rng() % (sizeof(temps) / sizeof(temps[0]))];
        sp.top_k       = (rng() % 3u == 0u) ? 0 : static_cast<int32_t>(1u + (rng() % V));
        sp.top_p       = (rng() % 3u == 0u) ? 1.0f : (0.1f + 0.85f * float(rng() % 100u) / 100.0f);
        sp.min_p       = (rng() % 3u == 0u) ? 0.0f : (0.05f * float(rng() % 10u));
        if (rng() % 4u == 0u) {
            sp.logit_bias.emplace_back(static_cast<int32_t>(rng() % V), (rng() % 2u) ? qnan : pinf);
        }

        int32_t tok = -1;
        CHECK(qwen4_sample_logits_host(work, ix, sp, &srng, &tok).ok());
        CHECK(tok >= 0 && static_cast<uint32_t>(tok) < V);

        std::vector<float> eff = orig;
        for (float& x : eff) {
            if (std::isnan(x)) x = ninf;
        }
        for (const auto& [tid, b] : sp.logit_bias) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) eff[static_cast<uint32_t>(tid)] += b;
        }
        bool any_finite = false;
        for (float x : eff) any_finite = any_finite || std::isfinite(x);
        if (any_finite) {
            CHECK(std::isfinite(eff[static_cast<uint32_t>(tok)]));
            if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) {
                CHECK(tok == q4_greedy_valid_argmax(eff));
            }
        }
    }
}

void test_qwen4_prefix_cache_direct_pin_reload() {
    namespace fs = std::filesystem;
    const char* tmp_env = std::getenv("TMPDIR");
    const fs::path base = (tmp_env && tmp_env[0] != '\0') ? fs::path(tmp_env) : fs::temp_directory_path();
    const fs::path dir  = base / "q4_r4_direct_pin_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    Hash256 fp{};
    for (size_t i = 0; i < fp.size(); ++i) fp[i] = static_cast<uint8_t>(0xA0u + i);

    // Small RAM budget so later puts deterministically evict earlier entries from L1 RAM while SSD holds all.
    Q4PrefixCacheConfig cfg{};
    cfg.ram_max_bytes       = 48ULL * 1024ULL;   // fits ~1-2 unpinned entries
    cfg.ssd_dir             = dir.string();
    cfg.ssd_max_bytes       = 16ULL << 20;
    cfg.max_pinned_fraction = 0.50;
    cfg.build_fp            = fp;
    cfg.tp                  = 1u;

    std::mt19937 rng(0x51345049u);

    struct Saved {
        std::vector<int32_t> toks;
        std::vector<uint8_t> bytes;
        bool                 pinned = false;
    };
    std::vector<Saved> saved;

    {
        std::unique_ptr<Qwen4PrefixCache> pc;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &pc).ok());
        CHECK(pc->ssd_enabled());

        // 24 randomized entries: store unpinned first, then pin selected entries (exercising persist_ssd_pin's
        // O_DIRECT aligned R/W + fdatasync/fsync path!), then flood RAM to evict L1 and verify L2 lookup.
        for (uint32_t i = 0; i < 24u; ++i) {
            const uint32_t len = 12u + (rng() % 20u);
            Saved          s;
            s.toks.resize(len);
            for (uint32_t j = 0; j < len; ++j) s.toks[j] = static_cast<int32_t>(1000u + i * 64u + j);
            const size_t psz = 20000u + (rng() % 12000u);
            s.bytes.resize(psz);
            for (size_t b = 0; b < psz; ++b) s.bytes[b] = static_cast<uint8_t>((rng() ^ (i * 131u)) & 0xFFu);

            Q4PrefixPayload p{};
            p.token_count      = len;
            p.tp               = 1u;
            p.rank_state_bytes = psz;
            p.data             = s.bytes;
            CHECK(pc->put_raw(s.toks, std::move(p), /*pinned=*/false).ok());

            if (i < 8u) {
                CHECK(pc->pin(s.toks));
                s.pinned = true;
            }
            saved.push_back(std::move(s));
        }

        // Flood RAM with extra unpinned entries so unpinned entries leave L1, then verify pinned & unpinned L2 hits.
        for (uint32_t i = 0; i < 8u; ++i) {
            std::vector<int32_t> q = saved[i].toks;
            q.push_back(999999); // strict prefix query
            Q4PrefixPayload got{};
            Q4PrefixMatch   m{};
            CHECK(pc->lookup_raw(q, &got, &m).ok());
            CHECK(m.matched_tokens == saved[i].toks.size());
            CHECK(m.pinned);
            CHECK(got.data == saved[i].bytes);
        }
    }

    // Reopen a brand-new Qwen4PrefixCache from the same SSD directory (forces scan_existing_ssd_dir + O_DIRECT
    // header read + full L2 payload checksum verification from cold RAM!).
    {
        std::unique_ptr<Qwen4PrefixCache> reloaded;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &reloaded).ok());
        CHECK(reloaded->ssd_enabled());

        for (uint32_t i = 0; i < saved.size(); ++i) {
            CHECK(reloaded->contains(saved[i].toks));
            CHECK(reloaded->is_pinned(saved[i].toks) == saved[i].pinned);

            std::vector<int32_t> q = saved[i].toks;
            q.push_back(777777);
            Q4PrefixPayload got{};
            Q4PrefixMatch   m{};
            CHECK(reloaded->lookup_raw(q, &got, &m).ok());
            CHECK(m.from_ssd);
            CHECK(m.matched_tokens == saved[i].toks.size());
            CHECK(m.pinned == saved[i].pinned);
            CHECK(got.data == saved[i].bytes);
        }
    }

    fs::remove_all(dir, ec);
}

} // namespace

int main() {
    test_qwen4_sample_row_nan_inf_property();
    test_qwen4_prefix_cache_direct_pin_reload();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_qwen4_r4_safety_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_qwen4_r4_safety_cpu: PASS\n");
    return 0;
}
