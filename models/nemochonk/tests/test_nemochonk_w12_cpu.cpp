// models/nemochonk/tests/test_nemochonk_w12_cpu.cpp — Pure C++20 Wave 12 CPU unit & randomized property tests:
//   1. Async bounded SSD prefix-cache writer (immediate RAM insert, bounded job/byte backpressure, stale write
//      cancellation on overwrite/eviction, RAM==SSD byte-exact restore, restart restore, 600-op randomized property
//      test + multi-threaded concurrent stress, and MAGNETO_NO_NC_W12_ASYNC_SSD=1 rollback).
//   2. Ragged HipGraph key canonicalization (trunk verify, MTP forward, MTP chain), strict bounded LRU graph cache
//      eviction (<= 64 entries), mixed Morph/ContextCopy + MTP chain eligibility & draft masking (zero cross-slot
//      corruption), and MAGNETO_NO_NC_W12_RAGGED_GRAPH=1 rollback.
//   3. Opt-in multi-sequence packed prefill planner (default ON, MAGNETO_NO_NC_W12_PACKED_PREFILL=1): chunk budget
//      <= 4096, deterministic TP=2 rank-0/rank-1 agreement, system_end boundary clamping, and zero token
//      loss/reordering across 1,000 randomized arrival queues.
//
// Zero HIP headers. Plain `main`; exits non-zero on any failure.

#include "../src/nemochonk_prefix_cache.hpp"
#include "../src/nemochonk_w12_helpers.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace magneto;
using namespace magneto::nemochonk;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

#define CHECK_OK(st)                                                                                       \
    do {                                                                                                   \
        const Status st__ = (st);                                                                          \
        if (!st__.ok()) {                                                                                  \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s\n", __FILE__, __LINE__, st__.message.c_str()); \
            ++g_fail;                                                                                      \
        }                                                                                                  \
    } while (0)

struct ScopedEnv {
    std::string name;
    bool        had = false;
    std::string old_val;

    ScopedEnv(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n); cur != nullptr) {
            had     = true;
            old_val = cur;
        }
        if (val != nullptr) ::setenv(n, val, 1);
        else ::unsetenv(n);
    }
    ~ScopedEnv() {
        if (had) ::setenv(name.c_str(), old_val.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next_u64() noexcept {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t next_u32() noexcept { return uint32_t(next_u64()); }
};

std::vector<int32_t> make_tokens(uint32_t len, int32_t base) {
    std::vector<int32_t> v(len);
    for (uint32_t i = 0; i < len; ++i) v[i] = base + int32_t(i);
    return v;
}

std::vector<uint8_t> make_payload(size_t bytes, uint8_t tag, uint8_t salt) {
    std::vector<uint8_t> p(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        p[i] = uint8_t((tag * 31u + salt * 17u + i * 7u) & 0xFFu);
    }
    return p;
}

// =========================================================================================================
// 1. Async Bounded SSD Prefix-Cache Tests
// =========================================================================================================
void test_w12_async_ssd_basic_and_rollback(const fs::path& root) {
    // Default ON + rollback opt-out.
    {
        ScopedEnv e("MAGNETO_NO_NC_W12_ASYNC_SSD", nullptr);
        CHECK(nc_w12_async_ssd_enabled());
    }
    {
        ScopedEnv e("MAGNETO_NO_NC_W12_ASYNC_SSD", "1");
        CHECK(!nc_w12_async_ssd_enabled());
    }

    // Immediate RAM visibility while async SSD runs + byte-exact RAM==SSD restore after restart.
    {
        ScopedEnv           e("MAGNETO_NO_NC_W12_ASYNC_SSD", nullptr);
        NcPrefixCacheConfig cfg;
        cfg.ram_max_bytes = 256ULL << 10;
        cfg.ssd_dir       = (root / "async_basic").string();
        cfg.ssd_max_bytes = 4ULL << 20;
        cfg.tp            = 1u;
        cfg.mtp_layer     = 0u;
        cfg.build_fp[0]   = 0x12u;

        std::unique_ptr<NemoChonkPrefixCache> pc;
        CHECK_OK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc));
        CHECK(pc != nullptr && pc->ssd_cache_on() && pc->async_ssd_on());
        if (!pc) return;

        const auto toks = make_tokens(64u, 100);
        const auto pay  = make_payload(24576u, 0x3Au, 0x05u);
        CHECK_OK(pc->put_raw_for_test(toks, pay, 32u, /*pinned=*/true));

        // Immediately visible in RAM BEFORE flush().
        CHECK(pc->in_ram(toks));
        CHECK(pc->contains(toks, 32u));
        CHECK(pc->is_pinned(toks));
        std::vector<int32_t> q = toks;
        q.push_back(9999);
        NcPrefixMatch        m_ram{};
        std::vector<uint8_t> out_ram;
        CHECK_OK(pc->lookup_raw_for_test(q, &m_ram, &out_ram));
        CHECK(m_ram.matched_tokens == 64u && m_ram.from_ram && !m_ram.from_ssd && m_ram.pinned);
        CHECK(out_ram == pay);

        // Overwrite same key with newer payload & larger mtp_rows; old SSD job cancels/coalesces cleanly.
        const auto pay2 = make_payload(24576u, 0x7Bu, 0x09u);
        CHECK_OK(pc->put_raw_for_test(toks, pay2, 64u, /*pinned=*/false));   // must preserve pin!
        CHECK(pc->contains(toks, 64u) && pc->is_pinned(toks));
        pc->flush();
        CHECK(pc->stats().ssd_queue_depth == 0u);
        CHECK(pc->stats().ssd_writes >= 1u);

        // Cold restart: SSD MUST return `pay2` (byte-exact), mtp_rows == 64, pinned == true!
        pc.reset();
        std::unique_ptr<NemoChonkPrefixCache> reopened;
        CHECK_OK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &reopened));
        CHECK(reopened != nullptr && reopened->ssd_cache_on());
        if (!reopened) return;
        CHECK(!reopened->in_ram(toks) && reopened->is_pinned(toks));
        NcPrefixMatch        m_ssd{};
        std::vector<uint8_t> out_ssd;
        CHECK_OK(reopened->lookup_raw_for_test(q, &m_ssd, &out_ssd));
        CHECK(m_ssd.matched_tokens == 64u && m_ssd.mtp_rows == 64u && m_ssd.from_ssd && m_ssd.pinned);
        CHECK(out_ssd == pay2);
    }

    // Opt-out rollback (`MAGNETO_NO_NC_W12_ASYNC_SSD=1`): synchronous write completes immediately without flush().
    {
        ScopedEnv           e("MAGNETO_NO_NC_W12_ASYNC_SSD", "1");
        NcPrefixCacheConfig cfg;
        cfg.ram_max_bytes = 64ULL << 10;
        cfg.ssd_dir       = (root / "sync_rollback").string();
        cfg.ssd_max_bytes = 1ULL << 20;
        cfg.tp            = 1u;
        cfg.build_fp[0]   = 0x13u;

        std::unique_ptr<NemoChonkPrefixCache> pc;
        CHECK_OK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc));
        CHECK(pc != nullptr && pc->ssd_cache_on() && !pc->async_ssd_on());
        if (!pc) return;
        const auto toks = make_tokens(32u, 200);
        const auto pay  = make_payload(4096u, 0x4Cu, 0x01u);
        CHECK_OK(pc->put_raw_for_test(toks, pay, 0u, false));
        CHECK(pc->stats().ssd_writes == 1u);
    }
}

void test_w12_async_ssd_backpressure(const fs::path& root) {
    ScopedEnv           e("MAGNETO_NO_NC_W12_ASYNC_SSD", nullptr);
    NcPrefixCacheConfig cfg;
    cfg.ram_max_bytes       = 2ULL << 20;
    cfg.ssd_dir             = (root / "async_backpressure").string();
    cfg.ssd_max_bytes       = 4ULL << 20;
    cfg.tp                  = 1u;
    cfg.async_ssd_max_jobs  = 2u;
    cfg.async_ssd_max_bytes = 4096u;
    cfg.build_fp[0]         = 0x14u;

    std::unique_ptr<NemoChonkPrefixCache> pc;
    CHECK_OK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc));
    CHECK(pc != nullptr && pc->async_ssd_on());
    if (!pc) return;

    // 1. Single payload exceeding async_ssd_max_bytes (8192 > 4096): MUST succeed in RAM immediately and drop SSD write.
    const auto big_toks = make_tokens(40u, 5000);
    const auto big_pay  = make_payload(8192u, 0x99u, 0x02u);
    CHECK_OK(pc->put_raw_for_test(big_toks, big_pay, 0u, false));
    CHECK(pc->in_ram(big_toks));
    CHECK(pc->stats().ssd_write_drops >= 1u);

    // 2. Burst of 40 inserts of 2048 B each: queue stays bounded (never blocks or OOMs), RAM stays exact.
    for (int i = 0; i < 40; ++i) {
        const auto toks = make_tokens(20u + uint32_t(i % 7), 10000 + i * 100);
        const auto pay  = make_payload(2048u, uint8_t(i), 0x11u);
        CHECK_OK(pc->put_raw_for_test(toks, pay, 0u, /*pinned=*/(i % 10 == 0)));
        CHECK(pc->in_ram(toks));
        const NcPrefixCacheStats st = pc->stats();
        CHECK(st.ssd_queue_depth <= cfg.async_ssd_max_jobs + 4u);   // payload jobs <= 2 (+ any tiny pin_only jobs)
        CHECK(st.ram_bytes <= cfg.ram_max_bytes);
        CHECK(st.ssd_bytes <= cfg.ssd_max_bytes);
    }
    pc->flush();
    CHECK(pc->stats().ssd_queue_depth == 0u);
    CHECK(pc->stats().ssd_bytes <= cfg.ssd_max_bytes);
}

void test_w12_async_ssd_randomized_property(const fs::path& root) {
    ScopedEnv           e("MAGNETO_NO_NC_W12_ASYNC_SSD", nullptr);
    NcPrefixCacheConfig cfg;
    cfg.ram_max_bytes       = 16ULL * 1024u;     // small RAM to force frequent L1 evictions + stale write cancels
    cfg.ssd_dir             = (root / "async_prop").string();
    cfg.ssd_max_bytes       = 512ULL * 1024u;    // 16 SSD entries of 32 KiB
    cfg.tp                  = 1u;
    cfg.mtp_layer           = 0u;
    cfg.max_pinned_fraction = 0.50;
    cfg.async_ssd_max_jobs  = 4u;
    cfg.async_ssd_max_bytes = 32ULL * 1024u;
    cfg.build_fp[0]         = 0x15u;

    std::unique_ptr<NemoChonkPrefixCache> pc;
    CHECK_OK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc));
    CHECK(pc != nullptr && pc->async_ssd_on());
    if (!pc) return;

    // Pre-build 24 distinct token keys of varying lengths.
    constexpr uint32_t                kNumKeys = 24u;
    std::vector<std::vector<int32_t>> keys(kNumKeys);
    for (uint32_t i = 0; i < kNumKeys; ++i) {
        keys[i] = make_tokens(16u + (i * 5u), int32_t(1000 * (i + 1u)));
    }
    // Oracle tracks the latest payload & mtp_rows inserted per key.
    struct OracleEntry {
        std::vector<uint8_t> payload;
        uint32_t             mtp_rows = 0;
        bool                 ever_inserted = false;
    };
    std::vector<OracleEntry> oracle(kNumKeys);

    XorShift64 rng(0x5731325353445052ULL);
    uint64_t   verified_hits = 0;
    for (uint32_t op = 0; op < 600u; ++op) {
        const uint32_t idx  = rng.next_u32() % kNumKeys;
        const uint32_t kind = rng.next_u32() % 10u;
        if (kind < 5u) {
            // Insert or overwrite (512..4096 B, random pin & mtp_rows).
            const size_t   sz     = 512u + size_t(rng.next_u32() % 7u) * 512u;
            const uint32_t mtp_r  = rng.next_u32() % uint32_t(keys[idx].size() + 1u);
            const bool     pinned = (rng.next_u32() % 5u) == 0u;
            auto           pay    = make_payload(sz, uint8_t(idx), uint8_t(op & 0xFFu));
            CHECK_OK(pc->put_raw_for_test(keys[idx], pay, mtp_r, pinned));
            oracle[idx].payload       = std::move(pay);
            oracle[idx].mtp_rows      = mtp_r;
            oracle[idx].ever_inserted = true;
            // Must be immediately in RAM!
            CHECK(pc->in_ram(keys[idx]));
        } else if (kind < 8u) {
            // Lookup strict prefix: if it hits (RAM or SSD), payload MUST be 100% byte-exact vs latest oracle!
            std::vector<int32_t> q = keys[idx];
            q.push_back(777777);
            NcPrefixMatch        m{};
            std::vector<uint8_t> got;
            CHECK_OK(pc->lookup_raw_for_test(q, &m, &got));
            if (m.matched_tokens > 0u) {
                CHECK(m.matched_tokens == keys[idx].size());
                CHECK(oracle[idx].ever_inserted);
                CHECK(got == oracle[idx].payload);
                CHECK(m.mtp_rows == oracle[idx].mtp_rows);
                ++verified_hits;
            }
        } else if (kind == 8u) {
            pc->pin(keys[idx]);
        } else {
            pc->flush();
        }
        const NcPrefixCacheStats st = pc->stats();
        CHECK(st.ram_bytes <= cfg.ram_max_bytes);
        CHECK(st.ssd_bytes <= cfg.ssd_max_bytes);
        CHECK(st.ram_pinned_bytes <= cfg.ram_max_bytes / 2u);
        CHECK(st.ssd_pinned_bytes <= cfg.ssd_max_bytes / 2u);
    }
    CHECK(verified_hits > 50u);

    // Concurrent multi-thread hammer (2 reader threads + 1 writer thread + background SSD thread).
    std::atomic<bool> stop_readers{false};
    std::atomic<int>  reader_errs{0};
    auto reader_fn = [&](uint64_t seed) {
        XorShift64 r(seed);
        while (!stop_readers.load(std::memory_order_acquire)) {
            const uint32_t       idx = r.next_u32() % kNumKeys;
            std::vector<int32_t> q   = keys[idx];
            q.push_back(888888);
            NcPrefixMatch        m{};
            std::vector<uint8_t> got;
            if (!pc->lookup_raw_for_test(q, &m, &got).ok()) reader_errs.fetch_add(1);
            (void)pc->contains(keys[idx]);
            (void)pc->in_ram(keys[idx]);
            (void)pc->is_pinned(keys[idx]);
            const NcPrefixCacheStats st = pc->stats();
            if (st.ram_bytes > cfg.ram_max_bytes || st.ssd_bytes > cfg.ssd_max_bytes) reader_errs.fetch_add(1);
        }
    };
    std::thread r0(reader_fn, 0xA1ULL);
    std::thread r1(reader_fn, 0xB2ULL);
    for (uint32_t op = 0; op < 120u; ++op) {
        const uint32_t idx = rng.next_u32() % kNumKeys;
        const size_t   sz  = 1024u + size_t(rng.next_u32() % 4u) * 512u;
        auto           pay = make_payload(sz, uint8_t(idx), uint8_t(0x80u + (op & 0x7Fu)));
        CHECK_OK(pc->put_raw_for_test(keys[idx], pay, 8u, (op % 7u) == 0u));
        oracle[idx].payload       = std::move(pay);
        oracle[idx].mtp_rows      = 8u;
        oracle[idx].ever_inserted = true;
        if ((op % 13u) == 0u) pc->pin(keys[idx]);
    }
    stop_readers.store(true, std::memory_order_release);
    r0.join();
    r1.join();
    CHECK(reader_errs.load() == 0);

    // Clean destructor drain + cold restart restore verification!
    pc.reset();
    std::unique_ptr<NemoChonkPrefixCache> reopened;
    CHECK_OK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &reopened));
    CHECK(reopened != nullptr && reopened->ssd_cache_on());
    if (!reopened) return;
    uint32_t ssd_restored = 0;
    for (uint32_t i = 0; i < kNumKeys; ++i) {
        if (!oracle[i].ever_inserted) continue;
        std::vector<int32_t> q = keys[i];
        q.push_back(999999);
        NcPrefixMatch        m{};
        std::vector<uint8_t> got;
        CHECK_OK(reopened->lookup_raw_for_test(q, &m, &got));
        if (m.matched_tokens > 0u) {
            CHECK(m.matched_tokens == keys[i].size() && m.from_ssd);
            CHECK(got == oracle[i].payload);
            CHECK(m.mtp_rows == oracle[i].mtp_rows);
            ++ssd_restored;
        }
    }
    CHECK(ssd_restored > 0u);
}

// =========================================================================================================
// 2. Ragged HipGraph Keys, Bounded LRU Cache & Mixed Morph+MTP Chain Masking Tests
// =========================================================================================================
void test_w12_ragged_graph_keys_and_cache() {
    {
        ScopedEnv e("MAGNETO_NO_NC_W12_RAGGED_GRAPH", nullptr);
        CHECK(nc_w12_ragged_graph_enabled());
    }
    {
        ScopedEnv e("MAGNETO_NO_NC_W12_RAGGED_GRAPH", "1");
        CHECK(!nc_w12_ragged_graph_enabled());
    }

    // 2a. Canonicalization & collision-freedom property test (500 randomized trials).
    XorShift64 rng(0x5731324752415048ULL);
    for (uint32_t trial = 0; trial < 500u; ++trial) {
        const uint32_t S = 2u + (rng.next_u32() % 7u);
        std::vector<uint32_t> lens(S);
        uint32_t              T = 0u, mn = UINT32_MAX, mx = 0u;
        for (uint32_t i = 0; i < S; ++i) {
            lens[i] = 1u + (rng.next_u32() % 4u);
            T += lens[i];
            mn = std::min(mn, lens[i]);
            mx = std::max(mx, lens[i]);
        }
        std::vector<uint32_t> perm = lens;
        // Reverse / rotate permutation MUST produce the exact same canonical key!
        std::rotate(perm.begin(), perm.begin() + std::ptrdiff_t(trial % S), perm.end());
        std::reverse(perm.begin(), perm.end());

        const uint32_t stride = 64u << (rng.next_u32() % 8u);
        const bool     sparse = stride > 2048u;
        const bool     use_hs = (rng.next_u32() & 1u) != 0u;
        const bool     use_er = false;

        const NcTrunkGraphKey tk1 = nc_make_trunk_graph_key(lens, stride, sparse, use_hs, use_er);
        const NcTrunkGraphKey tk2 = nc_make_trunk_graph_key(perm, stride, sparse, use_hs, use_er);
        CHECK(tk1 == tk2);
        CHECK(NcTrunkGraphKeyHash{}(tk1) == NcTrunkGraphKeyHash{}(tk2));
        CHECK(tk1.T == T && tk1.S == S && tk1.ragged == (mn != mx));

        const uint32_t      nd  = rng.next_u32() % (S + 1u);
        const bool          wl  = (rng.next_u32() & 1u) != 0u;
        const NcMtpGraphKey mk1 = nc_make_mtp_graph_key(lens, nd, stride, sparse, wl);
        const NcMtpGraphKey mk2 = nc_make_mtp_graph_key(perm, nd, stride, sparse, wl);
        CHECK(mk1 == mk2);
        CHECK(NcMtpGraphKeyHash{}(mk1) == NcMtpGraphKeyHash{}(mk2));
        CHECK(mk1.head_direct == (!mk1.ragged && T == S && nd == S));

        const uint32_t              K  = 1u + (rng.next_u32() % 3u);
        std::array<bool, 3>         sp = {sparse, sparse, sparse};
        std::array<uint32_t, 3>     st = {stride, stride, stride};
        const NcMtpChainGraphKey    c1 = nc_make_mtp_chain_graph_key(lens, K, sp, st);
        const NcMtpChainGraphKey    c2 = nc_make_mtp_chain_graph_key(perm, K, sp, st);
        CHECK(c1 == c2);
        CHECK(NcMtpChainGraphKeyHash{}(c1) == NcMtpChainGraphKeyHash{}(c2));
        CHECK(c1.T == T && c1.S == S && c1.K == K && c1.ragged == (mn != mx));
    }

    // Uniform [2,2] vs Ragged [3,1] vs Single [4] MUST NOT collide!
    {
        const std::array<uint32_t, 2> u22 = {2u, 2u};
        const std::array<uint32_t, 2> r31 = {3u, 1u};
        const std::array<uint32_t, 2> r13 = {1u, 3u};
        const std::array<uint32_t, 1> s4  = {4u};
        const auto ku22 = nc_make_trunk_graph_key(u22, 2048u, false, false, false);
        const auto kr31 = nc_make_trunk_graph_key(r31, 2048u, false, false, false);
        const auto kr13 = nc_make_trunk_graph_key(r13, 2048u, false, false, false);
        const auto ks4  = nc_make_trunk_graph_key(s4, 2048u, false, false, false);
        CHECK(!ku22.ragged && kr31.ragged && kr13.ragged && !ks4.ragged);
        CHECK(kr31 == kr13);       // ragged canonicalization!
        CHECK(!(ku22 == kr31));    // uniform != ragged
        CHECK(!(ku22 == ks4));     // S=2 != S=1
        CHECK(!(kr31 == ks4));     // S=2 != S=1
    }

    // 2b. Bounded LRU Graph Cache Eviction Property Test (cap=8 & cap=64, 1000+ ops).
    {
        NcBoundedGraphCache<NcTrunkGraphKey, uint32_t, NcTrunkGraphKeyHash> cache(8u);
        std::vector<NcTrunkGraphKey>                                        hot_keys;
        for (uint32_t i = 0; i < 4u; ++i) {
            const std::array<uint32_t, 2> a = {1u + (i % 3u), 4u};
            hot_keys.push_back(nc_make_trunk_graph_key(a, 1024u << i, false, false, false));
            bool   hit = false, ev = false;
            auto*  v   = cache.get_or_create(hot_keys.back(), &hit, &ev);
            *v         = 100u + i;
            CHECK(!hit && !ev);
        }
        // Touch hot_keys while flooding 120 distinct cold keys -> size NEVER exceeds 8, hot_keys survive!
        for (uint32_t i = 0; i < 120u; ++i) {
            for (const auto& hk : hot_keys) {
                bool hit = false;
                (void)cache.get_or_create(hk, &hit);
                CHECK(hit);
            }
            const std::array<uint32_t, 2> cold = {1u, 2u};
            const NcTrunkGraphKey         ck   = nc_make_trunk_graph_key(cold, 4096u + i * 64u, true, false, false);
            bool                          hit = false, ev = false;
            auto*                         v   = cache.get_or_create(ck, &hit, &ev);
            *v                                = i;
            CHECK(cache.size() <= 8u);
        }
        CHECK(cache.size() == 8u);
        CHECK(cache.evictions() == 116u);   // 4 hot + 120 cold = 124 unique keys in cap=8 -> 116 evictions!
        for (uint32_t i = 0; i < 4u; ++i) CHECK(cache.contains(hot_keys[i]));
    }
    {
        NcBoundedGraphCache<NcMtpChainGraphKey, uint32_t, NcMtpChainGraphKeyHash> cache(kNcW12MaxGraphCacheEntries);
        for (uint32_t i = 0; i < 1000u; ++i) {
            const uint32_t                S = 1u + (rng.next_u32() % 8u);
            std::vector<uint32_t>         lens(S);
            for (uint32_t j = 0; j < S; ++j) lens[j] = 1u + (rng.next_u32() % 4u);
            const uint32_t                K  = 1u + (rng.next_u32() % 3u);
            const uint32_t                st = 64u << (rng.next_u32() % 10u);
            std::array<bool, 3>           sp = {st > 2048u, st > 2048u, st > 2048u};
            std::array<uint32_t, 3>       sd = {st, st, st};
            const NcMtpChainGraphKey      k  = nc_make_mtp_chain_graph_key(lens, K, sp, sd);
            auto*                         v  = cache.get_or_create(k);
            *v += 1u;
            CHECK(cache.size() <= kNcW12MaxGraphCacheEntries);
        }
        CHECK(cache.size() == kNcW12MaxGraphCacheEntries);
        CHECK(cache.evictions() > 0u);
    }

    // 2c. Mixed Morph/ContextCopy + MTP Chain Eligibility & Draft Masking Property Test (500 trials).
    for (uint32_t trial = 0; trial < 500u; ++trial) {
        const uint32_t            S     = 1u + (rng.next_u32() % 8u);
        const uint32_t            K     = 2u + (rng.next_u32() % 2u);   // 2 or 3
        const uint32_t            max_l = 4096u;
        std::vector<NcMtpJobDesc> jobs(S);
        std::vector<uint8_t>      want_mask(S, 0u);
        bool                      any_want = false, all_want = true;
        bool                      any_sampled = false, any_overflow = false;
        for (uint32_t i = 0; i < S; ++i) {
            jobs[i].n_tokens = 1u + (rng.next_u32() % 4u);
            jobs[i].h_row    = int32_t(i * 4u);
            jobs[i].want     = (rng.next_u32() & 1u) != 0u;
            jobs[i].sampled  = (rng.next_u32() % 11u) == 0u;
            jobs[i].pos0     = (rng.next_u32() % 17u == 0u) ? (max_l - K - 1u) : (rng.next_u32() % 2048u);
            want_mask[i]     = jobs[i].want ? 1u : 0u;
            any_want         = any_want || jobs[i].want;
            all_want         = all_want && jobs[i].want;
            any_sampled      = any_sampled || jobs[i].sampled;
            if (uint64_t(jobs[i].pos0) + jobs[i].n_tokens - 1u + K + 1u >= max_l) any_overflow = true;
        }
        const bool elig_w12 = nc_w12_mtp_chain_eligible(jobs, K, max_l, true, /*allow_mixed_want=*/true);
        const bool elig_old = nc_w12_mtp_chain_eligible(jobs, K, max_l, true, /*allow_mixed_want=*/false);
        CHECK(elig_w12 == (any_want && !any_sampled && !any_overflow));
        CHECK(elig_old == (all_want && !any_sampled && !any_overflow));

        // Verify masked output scatter: Morph/copy slots (`want == 0`) MUST keep their exact drafts untouched!
        struct SlotDrafts {
            std::array<int32_t, 4> vin{};
            uint32_t               ndraft = 0;
        };
        std::vector<SlotDrafts> slots(S);
        std::vector<SlotDrafts> before(S);
        for (uint32_t i = 0; i < S; ++i) {
            slots[i].vin[0] = int32_t(10000 + i);   // anchor
            if (!jobs[i].want) {
                slots[i].ndraft = 1u + (rng.next_u32() % 3u);
                for (uint32_t d = 0; d < slots[i].ndraft; ++d) {
                    slots[i].vin[1u + d] = int32_t(50000 + i * 10u + d);
                }
            }
            before[i] = slots[i];
        }
        std::vector<int32_t> chain_out(size_t(K) * S, 0);
        for (uint32_t d = 0; d < K; ++d) {
            for (uint32_t i = 0; i < S; ++i) chain_out[size_t(d) * S + i] = int32_t(90000 + d * 100u + i);
        }
        nc_w12_apply_mtp_chain_outputs(want_mask, chain_out, K, [&](size_t i, std::span<const int32_t> drafts) {
            for (size_t d = 0; d < drafts.size(); ++d) slots[i].vin[1u + d] = drafts[d];
            slots[i].ndraft = uint32_t(drafts.size());
        });
        for (uint32_t i = 0; i < S; ++i) {
            CHECK(slots[i].vin[0] == before[i].vin[0]);   // anchor untouched
            if (!jobs[i].want) {
                // Morph/copy drafts 100% preserved!
                CHECK(slots[i].ndraft == before[i].ndraft);
                CHECK(slots[i].vin == before[i].vin);
            } else {
                CHECK(slots[i].ndraft == K);
                for (uint32_t d = 0; d < K; ++d) CHECK(slots[i].vin[1u + d] == chain_out[size_t(d) * S + i]);
            }
        }
    }
}

// =========================================================================================================
// 3. Multi-Sequence Packed Prefill Planner Tests
// =========================================================================================================
void test_w12_packed_prefill_planner() {
    // [C2R1] Default ON; MAGNETO_NO_NC_W12_PACKED_PREFILL=1 rolls back (and wins), =0 on the positive knob too.
    {
        const char* const pos_vals[] = {nullptr, "", "1", "0", "false", "off"};
        const char* const no_vals[]  = {nullptr, "", "0", "1"};
        for (const char* pos : pos_vals) {
            for (const char* no : no_vals) {
                ScopedEnv  e1("MAGNETO_NC_W12_PACKED_PREFILL", pos);
                ScopedEnv  e2("MAGNETO_NO_NC_W12_PACKED_PREFILL", no);
                const bool pos_off = pos != nullptr && (std::string_view(pos) == "0" || std::string_view(pos) == "false" ||
                                                        std::string_view(pos) == "off");
                const bool no_on = no != nullptr && std::string_view(no) == "1";
                CHECK(nc_w12_packed_prefill_enabled() == (!pos_off && !no_on));
            }
        }
    }
    // A lone prefilling sequence keeps the unpacked path (tail absorb); two or more pack.
    CHECK(!nc_w12_pack_this_step(true, 0u) && !nc_w12_pack_this_step(true, 1u) && nc_w12_pack_this_step(true, 2u));
    CHECK(!nc_w12_pack_this_step(false, 2u) && !nc_w12_pack_this_step(false, 16u));

    // Unit test: c=4 x 1024-token prompts -> packed=false takes 1 seq, packed=true packs all 4 into 1 x 4096 step!
    {
        std::vector<NcPrefillCandidate> c4 = {
            {3u, 30u, 1024u, 0u, 0u},
            {1u, 10u, 1024u, 0u, 0u},
            {2u, 20u, 1024u, 0u, 0u},
            {0u, 40u, 1024u, 0u, 0u},
        };
        const auto s_off = nc_plan_packed_prefill(c4, 4096u, 64u, 16u, /*packed_enabled=*/false);
        CHECK(s_off.size() == 1u);
        CHECK(s_off[0].slot == 1u && s_off[0].order == 10u && s_off[0].n == 1024u && s_off[0].last);

        const auto s_on = nc_plan_packed_prefill(c4, 4096u, 64u, 16u, /*packed_enabled=*/true);
        CHECK(s_on.size() == 4u);
        const std::array<uint32_t, 4> exp_slots = {1u, 2u, 3u, 0u};
        for (uint32_t i = 0; i < 4u; ++i) {
            CHECK(s_on[i].slot == exp_slots[i]);
            CHECK(s_on[i].pos == 0u && s_on[i].n == 1024u);
            CHECK(s_on[i].h_row == i * 1024u);
            CHECK(s_on[i].logit_row == i && s_on[i].last);
        }
    }

    // Unit test: system_end clamping + logits_row_cap deferral.
    {
        std::vector<NcPrefillCandidate> c = {
            {0u, 1u, 3000u, 0u, 1200u},   // clamps at system_end = 1200 (not last)
            {1u, 2u, 1000u, 0u, 0u},      // last = true (logit_row 0)
            {2u, 3u, 1000u, 0u, 0u},      // would need logit_row 1 -> deferred when logits_row_cap == 1
        };
        const auto s = nc_plan_packed_prefill(c, 4096u, /*logits_row_cap=*/1u, 16u, true);
        CHECK(s.size() == 2u);
        CHECK(s[0].slot == 0u && s[0].n == 1200u && !s[0].last && s[0].logit_row == UINT32_MAX);
        CHECK(s[1].slot == 1u && s[1].n == 1000u && s[1].last && s[1].h_row == 1200u && s[1].logit_row == 0u);
    }

    // 1,000 randomized arrival queues property test:
    //   - Chunk budget ALWAYS <= 4096 (and <= token_budget)
    //   - TP rank-0 and rank-1 (receiving arbitrarily permuted candidate lists) ALWAYS agree bit-for-bit
    //   - Zero token loss, zero duplication, zero reordering when drained to completion!
    XorShift64 rng(0x5731325041434B50ULL);
    for (uint32_t trial = 0; trial < 1000u; ++trial) {
        const uint32_t num_seqs       = 1u + (rng.next_u32() % 12u);
        const uint32_t token_budget   = 256u + (rng.next_u32() % 6000u);   // intentionally tests > 4096 budgets too!
        const uint32_t logits_row_cap = 1u + (rng.next_u32() % 16u);
        const uint32_t max_seqs       = 1u + (rng.next_u32() % 16u);

        struct SimSeq {
            uint32_t             slot       = 0;
            uint64_t             order      = 0;
            uint32_t             system_end = 0;
            uint32_t             prefill_pos = 0;
            std::vector<int32_t> prompt;
            std::vector<int32_t> consumed;
        };
        std::vector<SimSeq> seqs(num_seqs);
        for (uint32_t i = 0; i < num_seqs; ++i) {
            seqs[i].slot       = i;
            seqs[i].order      = (rng.next_u32() % 5u == 0u) ? (i / 2u) : uint64_t(rng.next_u32() % 100u);
            const uint32_t len = 1u + (rng.next_u32() % 6500u);
            seqs[i].prompt     = make_tokens(len, int32_t(100000 * (i + 1u)));
            if (len > 1050u && (rng.next_u32() % 3u) == 0u) {
                seqs[i].system_end = 1024u + (rng.next_u32() % (len - 1025u));
            }
            // Simulate partial prefix-cache hit on some sequences.
            if (len > 16u && (rng.next_u32() % 4u) == 0u) {
                const uint32_t hit = rng.next_u32() % (len - 1u);
                seqs[i].prefill_pos = hit;
                seqs[i].consumed.assign(seqs[i].prompt.begin(), seqs[i].prompt.begin() + std::ptrdiff_t(hit));
            }
        }

        uint32_t guard_steps = 0;
        for (;;) {
            std::vector<NcPrefillCandidate> r0_cands, r1_cands;
            for (const SimSeq& s : seqs) {
                if (s.prefill_pos < s.prompt.size()) {
                    r0_cands.push_back(
                        NcPrefillCandidate{s.slot, s.order, uint32_t(s.prompt.size()), s.prefill_pos, s.system_end});
                }
            }
            if (r0_cands.empty()) break;
            r1_cands = r0_cands;
            // Independently scramble rank-0 and rank-1 input orders to prove deterministic TP=2 lockstep!
            std::mt19937 g0(rng.next_u32()), g1(rng.next_u32());
            std::shuffle(r0_cands.begin(), r0_cands.end(), g0);
            std::shuffle(r1_cands.begin(), r1_cands.end(), g1);

            const auto plan0 = nc_plan_packed_prefill(r0_cands, token_budget, logits_row_cap, max_seqs, true);
            const auto plan1 = nc_plan_packed_prefill(r1_cands, token_budget, logits_row_cap, max_seqs, true);

            // TP=2 exact agreement.
            CHECK(plan0.size() == plan1.size());
            CHECK(!plan0.empty());
            CHECK(plan0.size() <= max_seqs);

            uint32_t step_tokens = 0u, step_logits = 0u;
            for (size_t i = 0; i < plan0.size(); ++i) {
                const auto& a = plan0[i];
                const auto& b = plan1[i];
                CHECK(a.slot == b.slot && a.order == b.order && a.pos == b.pos && a.n == b.n &&
                      a.h_row == b.h_row && a.logit_row == b.logit_row && a.last == b.last);
                CHECK(a.h_row == step_tokens);
                if (a.last) {
                    CHECK(a.logit_row == step_logits);
                    ++step_logits;
                } else {
                    CHECK(a.logit_row == UINT32_MAX);
                }
                step_tokens += a.n;

                SimSeq& s = seqs[a.slot];
                CHECK(a.pos == s.prefill_pos);
                CHECK(a.pos + a.n <= s.prompt.size());
                if (s.system_end > 0u && a.pos < s.system_end) {
                    CHECK(a.pos + a.n <= s.system_end);
                }
                s.consumed.insert(s.consumed.end(), s.prompt.begin() + std::ptrdiff_t(a.pos),
                                  s.prompt.begin() + std::ptrdiff_t(a.pos + a.n));
                s.prefill_pos += a.n;
                CHECK(a.last == (s.prefill_pos == s.prompt.size()));
            }
            CHECK(step_tokens > 0u);
            CHECK(step_tokens <= token_budget);
            CHECK(step_tokens <= kNcW12PackedPrefillMaxTokens);
            CHECK(step_logits <= logits_row_cap);
            CHECK(++guard_steps < 5000u);
        }
        // Zero token loss, zero duplication, zero reordering!
        for (const SimSeq& s : seqs) {
            CHECK(s.prefill_pos == s.prompt.size());
            CHECK(s.consumed == s.prompt);
        }
    }
}

// =========================================================================================================
// 4. [C2R2] Pack only when the two oldest candidates fit
// =========================================================================================================
void test_c2r2_pack_fit() {
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "1"}) {
        ScopedEnv e("MAGNETO_NO_NC_C2R2_PACK_FIT", v);
        CHECK(nc_c2r2_pack_fit_enabled() == !(v != nullptr && std::string_view(v) == "1"));
    }
    auto cand = [](uint32_t slot, uint32_t len, uint32_t pos = 0u, uint32_t sys = 0u) {
        return NcPrefillCandidate{slot, uint64_t(slot), len, pos, sys};
    };
    CHECK(nc_w12_pack_fits(cand(0, 1024), cand(1, 1024), 4096u, 16u));
    CHECK(nc_w12_pack_fits(cand(0, 2048), cand(1, 2048), 4096u, 16u));
    CHECK(!nc_w12_pack_fits(cand(0, 2048), cand(1, 2049), 4096u, 16u));
    CHECK(!nc_w12_pack_fits(cand(0, 2048), cand(1, 2049), 8192u, 16u));    // 4096 hard cap
    CHECK(!nc_w12_pack_fits(cand(0, 1024), cand(1, 1024), 1024u, 16u));    // busy chunk
    CHECK(!nc_w12_pack_fits(cand(0, 1024), cand(1, 1024), 4096u, 1u));     // one logits row
    CHECK(!nc_w12_pack_fits(cand(0, 10, 10), cand(1, 10), 4096u, 16u));    // nothing left to prefill
    CHECK(nc_w12_pack_fits(cand(0, 9000, 8900), cand(1, 9000, 8000), 4096u, 16u));   // warm tails
    CHECK(nc_w12_pack_fits(cand(0, 9000, 0, 1200), cand(1, 1000), 4096u, 1u));       // system segment: no logits row
    CHECK(!nc_w12_pack_fits(cand(0, UINT32_MAX), cand(1, UINT32_MAX), UINT32_MAX, 16u));   // no 32-bit wrap
    for (uint32_t L = 4097u; L <= 4224u; ++L) CHECK(!nc_w12_pack_fits(cand(0, L), cand(1, L), 4096u, 16u));

    // Property: the predicate is true exactly when the packed planner completes both oldest segments in one step.
    XorShift64 rng(0xC2A2F17ULL);
    uint32_t   yes = 0u, no = 0u;
    for (uint32_t trial = 0; trial < 20000u; ++trial) {
        NcPrefillCandidate c[2];
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t len = 1u + rng.next_u32() % 5000u;
            const uint32_t pos = (rng.next_u32() % 3u == 0u) ? rng.next_u32() % len : 0u;
            const uint32_t sys = (rng.next_u32() % 3u == 0u) ? rng.next_u32() % len : 0u;
            c[i]               = cand(i, len, pos, sys);
        }
        const uint32_t budget = 1u + rng.next_u32() % 6000u;
        const uint32_t rows   = 1u + rng.next_u32() % 3u;
        const bool     fits   = nc_w12_pack_fits(c[0], c[1], budget, rows);
        const auto     plan   = nc_plan_packed_prefill(c, budget, rows, 16u, true);
        const bool     both   = plan.size() == 2u && plan[0].n == nc_w12_prefill_segment(c[0]) &&
                          plan[1].n == nc_w12_prefill_segment(c[1]);
        CHECK(fits == both);
        (fits ? yes : no) += 1u;
    }
    CHECK(yes > 1000u && no > 1000u);
}

} // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("nemochonk_w12_cpu_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    test_w12_async_ssd_basic_and_rollback(root);
    test_w12_async_ssd_backpressure(root);
    test_w12_async_ssd_randomized_property(root);
    test_w12_ragged_graph_keys_and_cache();
    test_w12_packed_prefill_planner();
    test_c2r2_pack_fit();

    fs::remove_all(root, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_w12_cpu: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_w12_cpu: all checks passed\n");
    return 0;
}
