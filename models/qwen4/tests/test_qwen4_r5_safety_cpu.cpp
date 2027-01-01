// models/qwen4/tests/test_qwen4_r5_safety_cpu.cpp — Round 5 targeted regression + deterministic-seed
// randomized property tests for Qwen4 (pure C++20 CPU, zero HIP headers):
//   1. `qwen4_validate_prompt_tokens` (`submit` off-by-one `>= max_model_len` + `eval_prompt_logprobs`
//      `<= max_model_len` + vocab bounds) across 1,000 seeded vectors in [INT32_MIN, INT32_MAX].
//   2. `Qwen4PrefixCache` write-before-evict SSD quota enforcement (oversized entry & pinned-full
//      rejection BEFORE touching disk, zero transient quota overrun) AND multi-threaded concurrent
//      `put_raw` / `lookup_raw` / `pin` stress & quota invariant test (zero data-race UB).

#include "qwen4_prefix_cache.hpp"
#include "qwen4_sample_helpers.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::qwen4;

std::atomic<int> g_fail{0};

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_fail.fetch_add(1, std::memory_order_relaxed);                              \
        }                                                                                \
    } while (0)

uint64_t measure_dir_bytes(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    std::error_code ec;
    uint64_t        total = 0;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (it->is_regular_file(fec) && !fec) {
            const uint64_t sz = it->file_size(fec);
            if (!fec) total += sz;
        }
    }
    return total;
}

Q4PrefixPayload make_payload(uint32_t tok_cnt, uint8_t tag, uint32_t payload_bytes) {
    Q4PrefixPayload p{};
    p.token_count      = tok_cnt;
    p.tp               = 1u;
    p.flags            = kQ4PrefixFlagQsa;
    p.ple              = PleContext{int64_t(tok_cnt) + 1, int64_t(tok_cnt)};
    p.rank_state_bytes = payload_bytes;
    p.data.resize(payload_bytes);
    for (uint32_t i = 0; i < payload_bytes; ++i) {
        p.data[i] = static_cast<uint8_t>((tag + i * 29u) & 0xFFu);
    }
    return p;
}

// ============================================================================
// 1. Qwen4Engine prompt-token & max_model_len boundary tests
// ============================================================================
void test_qwen4_prompt_validation_property() {
    constexpr uint32_t V = 151936u;
    constexpr uint32_t M = 256u;

    // Targeted off-by-one regression: submit MUST reject size == max_model_len (ContextOverflow),
    // accept size == max_model_len - 1; eval_prompt_logprobs MUST accept size == max_model_len and
    // reject size == max_model_len + 1 (ContextOverflow).
    {
        std::vector<int32_t> p_m_minus_1(M - 1u, 7);
        std::vector<int32_t> p_m(M, 7);
        std::vector<int32_t> p_m_plus_1(M + 1u, 7);

        CHECK(qwen4_validate_prompt_tokens(p_m_minus_1, V, M, /*allow_exact_max_len=*/false).ok());
        CHECK(qwen4_validate_prompt_tokens(p_m, V, M, /*allow_exact_max_len=*/false).code ==
              ErrorCode::ContextOverflow);
        CHECK(qwen4_validate_prompt_tokens(p_m, V, M, /*allow_exact_max_len=*/true).ok());
        CHECK(qwen4_validate_prompt_tokens(p_m_plus_1, V, M, /*allow_exact_max_len=*/true).code ==
              ErrorCode::ContextOverflow);
    }

    // Targeted OOB token IDs for both submit and eval_prompt_logprobs.
    for (int32_t bad : {-1, std::numeric_limits<int32_t>::min(), static_cast<int32_t>(V),
                        static_cast<int32_t>(V + 100u), std::numeric_limits<int32_t>::max()}) {
        std::vector<int32_t> toks = {0, 1, bad, static_cast<int32_t>(V - 1u)};
        CHECK(qwen4_validate_prompt_tokens(toks, V, M, false).code == ErrorCode::InvalidArgument);
        CHECK(qwen4_validate_prompt_tokens(toks, V, M, true).code == ErrorCode::InvalidArgument);
    }

    // 1,000-trial deterministic-seed property test across [INT32_MIN, INT32_MAX] and [0, M + 64].
    std::mt19937 rng(0x51345235u);
    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t len = (t == 0u) ? 0u
                           : (t == 1u) ? (M - 1u)
                           : (t == 2u) ? M
                           : (t == 3u) ? (M + 1u)
                           : (rng() % (M + 65u));
        std::vector<int32_t> toks(len);
        for (uint32_t i = 0; i < len; ++i) {
            toks[i] = static_cast<int32_t>(rng() % V);
        }
        if (len > 0u && (rng() % 2u) == 0u) {
            const uint32_t pos = rng() % len;
            const uint32_t k   = rng() % 5u;
            toks[pos] = (k == 0u) ? -1
                      : (k == 1u) ? std::numeric_limits<int32_t>::min()
                      : (k == 2u) ? static_cast<int32_t>(V)
                      : (k == 3u) ? std::numeric_limits<int32_t>::max()
                      : static_cast<int32_t>(rng());
        }

        bool has_oob = false;
        for (int32_t x : toks) {
            if (x < 0 || static_cast<uint32_t>(x) >= V) has_oob = true;
        }

        const Status sub_st = qwen4_validate_prompt_tokens(toks, V, M, /*allow_exact_max_len=*/false);
        if (len == 0u) {
            CHECK(sub_st.code == ErrorCode::InvalidArgument);
        } else if (len >= M) {
            CHECK(sub_st.code == ErrorCode::ContextOverflow);
        } else if (has_oob) {
            CHECK(sub_st.code == ErrorCode::InvalidArgument);
        } else {
            CHECK(sub_st.ok());
        }

        const Status plp_st = qwen4_validate_prompt_tokens(toks, V, M, /*allow_exact_max_len=*/true);
        if (len == 0u) {
            CHECK(plp_st.code == ErrorCode::InvalidArgument);
        } else if (len > M) {
            CHECK(plp_st.code == ErrorCode::ContextOverflow);
        } else if (has_oob) {
            CHECK(plp_st.code == ErrorCode::InvalidArgument);
        } else {
            CHECK(plp_st.ok());
        }
    }
}

// ============================================================================
// 2. Qwen4PrefixCache SSD quota pre-eviction & multi-threaded race/quota stress
// ============================================================================
void test_qwen4_prefix_cache_quota_and_mt_stress() {
    namespace fs = std::filesystem;
    const char*    tmp_env = std::getenv("TMPDIR");
    const fs::path base    = (tmp_env && tmp_env[0] != '\0') ? fs::path(tmp_env) : fs::temp_directory_path();
    const fs::path root    = base / "q4_r5_ssd_quota_mt_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    Hash256 fp{};
    for (size_t i = 0; i < fp.size(); ++i) fp[i] = static_cast<uint8_t>(0x50u + i);

    // --- Targeted Regression A: Oversized entry rejected BEFORE disk write (0 opens, 0 disk bytes) ---
    {
        const fs::path dir = root / "oversized";
        Q4PrefixCacheConfig cfg{};
        cfg.ram_max_bytes       = 0u;
        cfg.ssd_dir             = dir.string();
        cfg.ssd_max_bytes       = 64ULL << 10; // 64 KiB
        cfg.max_pinned_fraction = 0.50;
        cfg.build_fp            = fp;
        cfg.tp                  = 1u;

        std::unique_ptr<Qwen4PrefixCache> pc;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &pc).ok());
        CHECK(pc->ssd_enabled());

        const uint64_t opens_before = pc->ssd_direct_opens() + pc->ssd_buffered_opens();
        std::vector<int32_t> big_toks(32, 100);
        // 16 KiB header + 60 KiB payload -> 80 KiB aligned > 64 KiB quota -> must skip write_ssd_entry!
        CHECK(pc->put_raw(big_toks, make_payload(32u, 1u, 60u * 1024u), /*pinned=*/false).ok());
        const uint64_t opens_after = pc->ssd_direct_opens() + pc->ssd_buffered_opens();
        CHECK(opens_after == opens_before);
        CHECK(pc->ssd_used_bytes() == 0u);
        CHECK(measure_dir_bytes(dir) == 0u);
    }

    // --- Targeted Regression B: Pinned entries leave insufficient room -> unpinned write rejected BEFORE disk I/O ---
    {
        const fs::path dir = root / "pinned_full";
        Q4PrefixCacheConfig cfg{};
        cfg.ram_max_bytes       = 0u;
        cfg.ssd_dir             = dir.string();
        cfg.ssd_max_bytes       = 128ULL << 10; // 4 x 32 KiB
        cfg.max_pinned_fraction = 1.0;          // allow pinned entries up to 100%
        cfg.build_fp            = fp;
        cfg.tp                  = 1u;

        std::unique_ptr<Qwen4PrefixCache> pc;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &pc).ok());

        // Fill 96 KiB (3 x 32 KiB) with pinned entries.
        std::vector<int32_t> p1(20, 11), p2(21, 12), p3(22, 13);
        CHECK(pc->put_raw(p1, make_payload(20u, 1u, 4096u), /*pinned=*/true).ok());
        CHECK(pc->put_raw(p2, make_payload(21u, 2u, 4096u), /*pinned=*/true).ok());
        CHECK(pc->put_raw(p3, make_payload(22u, 3u, 4096u), /*pinned=*/true).ok());
        CHECK(pc->ssd_pinned_bytes() == (96ULL << 10));
        CHECK(measure_dir_bytes(dir) == (96ULL << 10));

        // Attempt to insert an unpinned 64 KiB file (16 KiB header + 40 KiB payload -> 64 KiB aligned).
        // Only 32 KiB remains unpinned: must NOT evict pinned entries and must NOT perform disk write!
        const uint64_t opens_before = pc->ssd_direct_opens() + pc->ssd_buffered_opens();
        std::vector<int32_t> u_big(25, 99);
        CHECK(pc->put_raw(u_big, make_payload(25u, 9u, 40u * 1024u), /*pinned=*/false).ok());
        const uint64_t opens_after = pc->ssd_direct_opens() + pc->ssd_buffered_opens();
        CHECK(opens_after == opens_before);
        CHECK(pc->is_pinned(p1) && pc->is_pinned(p2) && pc->is_pinned(p3));
        CHECK(!pc->contains(u_big));
        CHECK(pc->ssd_used_bytes() <= cfg.ssd_max_bytes);
        CHECK(measure_dir_bytes(dir) <= cfg.ssd_max_bytes);
    }

    // --- Sequential randomized SSD quota property test: live_bytes <= ssd_max_bytes at EVERY step ---
    {
        const fs::path dir = root / "seq_prop";
        Q4PrefixCacheConfig cfg{};
        cfg.ram_max_bytes       = 64ULL << 10;
        cfg.ssd_dir             = dir.string();
        cfg.ssd_max_bytes       = 192ULL << 10; // 192 KiB
        cfg.max_pinned_fraction = 0.50;         // 96 KiB pinned cap
        cfg.build_fp            = fp;
        cfg.tp                  = 1u;

        std::unique_ptr<Qwen4PrefixCache> pc;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &pc).ok());

        std::mt19937 rng(0x51345353u);
        for (uint32_t step = 0; step < 120u; ++step) {
            const uint32_t len = 10u + (rng() % 40u);
            std::vector<int32_t> toks(len);
            for (uint32_t j = 0; j < len; ++j) toks[j] = static_cast<int32_t>(100u + (step % 30u) * 50u + j);
            // Sizes span 4 KiB..192 KiB (file sizes 32 KiB..208 KiB, including > ssd_max_bytes).
            const uint32_t psz    = 4096u + (rng() % (192u * 1024u));
            const bool     pinned = (rng() % 4u) == 0u;
            CHECK(pc->put_raw(toks, make_payload(len, static_cast<uint8_t>(step), psz), pinned).ok());
            CHECK(pc->ssd_used_bytes() <= cfg.ssd_max_bytes);
            CHECK(pc->ssd_pinned_bytes() <= (cfg.ssd_max_bytes / 2u));
            CHECK(pc->ssd_reserved_bytes() == 0u);
            CHECK(measure_dir_bytes(dir) <= cfg.ssd_max_bytes);
        }
    }

    // --- Multi-threaded concurrent put_raw / lookup_raw / pin stress & SSD-quota property test ---
    {
        const fs::path dir = root / "mt_stress";
        Q4PrefixCacheConfig cfg{};
        cfg.ram_max_bytes       = 64ULL << 10;
        cfg.ssd_dir             = dir.string();
        cfg.ssd_max_bytes       = 256ULL << 10; // 256 KiB tight quota to force constant eviction & contention
        cfg.max_pinned_fraction = 0.50;         // 128 KiB pinned cap
        cfg.build_fp            = fp;
        cfg.tp                  = 1u;

        std::unique_ptr<Qwen4PrefixCache> pc;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &pc).ok());

        // Pre-generate 24 shared token keys so threads contend heavily on overlapping & distinct keys.
        std::vector<std::vector<int32_t>> keys(24);
        for (uint32_t k = 0; k < 24u; ++k) {
            const uint32_t len = 16u + (k % 12u);
            keys[k].resize(len);
            for (uint32_t j = 0; j < len; ++j) keys[k][j] = static_cast<int32_t>(10000u + k * 64u + j);
        }

        std::atomic<bool> stop_watchdog{false};
        std::thread watchdog([&] {
            while (!stop_watchdog.load(std::memory_order_acquire)) {
                const uint64_t used = pc->ssd_used_bytes();
                const uint64_t pinb = pc->ssd_pinned_bytes();
                CHECK(used <= cfg.ssd_max_bytes);
                CHECK(pinb <= (cfg.ssd_max_bytes / 2u));
                // Physical disk bytes (including in-flight .tmp files!) must never exceed ssd_max_bytes.
                const uint64_t disk_b = measure_dir_bytes(dir);
                CHECK(disk_b <= cfg.ssd_max_bytes);
                std::this_thread::yield();
            }
        });

        constexpr uint32_t kNumThreads = 6u;
        std::vector<std::thread> workers;
        workers.reserve(kNumThreads);
        for (uint32_t tid = 0; tid < kNumThreads; ++tid) {
            workers.emplace_back([&, tid] {
                std::mt19937 rng(0x51344D54u + tid * 7919u);
                for (uint32_t iter = 0; iter < 120u; ++iter) {
                    const uint32_t k  = rng() % static_cast<uint32_t>(keys.size());
                    const uint32_t op = rng() % 10u;
                    if (op < 5u) {
                        // Mix small (32 KiB file), medium (64 KiB file), and oversized (300 KiB) payloads.
                        const uint32_t psz = (rng() % 10u == 0u) ? (300u * 1024u)
                                           : (rng() % 2u == 0u)  ? (8u * 1024u)
                                                                 : (40u * 1024u);
                        const bool pin_flag = (rng() % 4u) == 0u;
                        CHECK(pc->put_raw(keys[k],
                                          make_payload(static_cast<uint32_t>(keys[k].size()),
                                                       static_cast<uint8_t>((tid * 31u + iter) & 0xFFu), psz),
                                          pin_flag)
                                  .ok());
                    } else if (op < 8u) {
                        std::vector<int32_t> q = keys[k];
                        q.push_back(999999);
                        Q4PrefixPayload got{};
                        Q4PrefixMatch   m{};
                        CHECK(pc->lookup_raw(q, &got, &m).ok());
                        if (m.matched_tokens > 0u) {
                            CHECK(m.matched_tokens == keys[k].size());
                            CHECK(got.token_count == keys[k].size());
                            CHECK(!got.data.empty());
                        }
                    } else {
                        (void)pc->pin(keys[k]);
                        (void)pc->contains(keys[k]);
                        (void)pc->ssd_direct_opens();
                        (void)pc->ssd_buffered_opens();
                    }
                }
            });
        }

        for (auto& th : workers) th.join();
        stop_watchdog.store(true, std::memory_order_release);
        watchdog.join();

        CHECK(pc->ssd_reserved_bytes() == 0u);
        CHECK(pc->ssd_used_bytes() <= cfg.ssd_max_bytes);
        CHECK(pc->ssd_pinned_bytes() <= (cfg.ssd_max_bytes / 2u));
        CHECK(measure_dir_bytes(dir) <= cfg.ssd_max_bytes);
        CHECK((pc->ssd_direct_opens() + pc->ssd_buffered_opens()) > 0u);

        // Cold reload from the stressed directory must succeed with valid quota bounds.
        pc.reset();
        std::unique_ptr<Qwen4PrefixCache> reloaded;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &reloaded).ok());
        CHECK(reloaded->ssd_used_bytes() <= cfg.ssd_max_bytes);
        CHECK(reloaded->ssd_pinned_bytes() <= (cfg.ssd_max_bytes / 2u));
    }

    fs::remove_all(root, ec);
}

} // namespace

int main() {
    test_qwen4_prompt_validation_property();
    test_qwen4_prefix_cache_quota_and_mt_stress();
    const int fails = g_fail.load(std::memory_order_relaxed);
    if (fails != 0) {
        std::fprintf(stderr, "test_qwen4_r5_safety_cpu: %d failures\n", fails);
        return 1;
    }
    std::printf("test_qwen4_r5_safety_cpu: PASS\n");
    return 0;
}
