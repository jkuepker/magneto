// R2 regression: SSD page writeback keeps its logical radix pin until the write lands, and pages_free() equals the
// number of pages an allocation can really obtain.

#include "../cache_internal.hpp"
#include "fake_hip.hpp"

#include <unistd.h>

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::testing;

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

constexpr uint32_t kPageTokens = 16;

EngineConfig make_cfg() {
    EngineConfig cfg;
    cfg.max_num_seqs          = 4;
    cfg.max_model_len         = 256;
    cfg.kv_page_tokens        = kPageTokens;
    cfg.kv_dtype              = KVDtype::WHT_KQ8B16_VQ4B32;
    cfg.kv_budget_mb          = 2;  // 9 pages
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false;
    cfg.skip_unused_mtp       = true;
    cfg.spec.mode             = SpecMode::Off;
    return cfg;
}

std::vector<int32_t> make_prompt(int32_t key, uint32_t pages) {
    std::vector<int32_t> t;
    for (uint32_t i = 0; i < pages * kPageTokens + 20u; ++i) t.push_back(key * 1000 + static_cast<int32_t>(i));
    return t;
}

// Allocating exactly pages_free() pages must succeed and one more must fail.
void probe_pages_free(KVCacheManager& mgr, HipStream& stream) {
    const uint32_t n = mgr.pages_free();
    SequenceKVState* probe = nullptr;
    CHECK(mgr.acquire_slot(900, &probe).ok());
    if (n > 0) CHECK(mgr.ensure_capacity(*probe, stream, n * kPageTokens).ok());
    CHECK(mgr.pages_free() == 0u);
    CHECK(!mgr.ensure_capacity(*probe, stream, (n + 1u) * kPageTokens).ok());
    mgr.release_slot(900);
    std::string why;
    CHECK(cache::check_kv_cache_invariants(mgr, &why));
}

void test_pin_held_across_ssd_write() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("magneto_r2_reclaim_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    FakeHipDevice dev;
    EngineConfig  cfg  = make_cfg();
    cfg.ssd_cache_dir  = dir.string();
    cfg.ssd_io_threads = 1;
    std::unique_ptr<KVCacheManager> mgr;
    CHECK(KVCacheManager::create(dev, cfg, Hash256{}, &mgr).ok());
    const uint32_t total = mgr->pages_total();
    CHECK(mgr->pages_free() == total);

    // Park the single SSD writer so the page writes stay queued.
    std::mutex              m;
    std::condition_variable cv;
    bool                    open = false;
    cache::kv_cache_ssd_store(*mgr).enqueue_async_write([&] {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return open; });
    });

    const auto       prompt = make_prompt(1, 3);
    SequenceKVState* a      = nullptr;
    CHECK(mgr->acquire_slot(1, &a).ok());
    CHECK(mgr->ensure_capacity(*a, dev.compute_stream(), 3u * kPageTokens).ok());
    a->seq_len = 3u * kPageTokens;
    CHECK(mgr->capture_prompt_snapshot(*a, dev.compute_stream(), prompt.data(), 3u * kPageTokens).ok());
    mgr->release_slot(1);

    // No slot holds them, but the pending writes do: not reclaimable yet.
    CHECK(mgr->pages_used() == 3u);
    CHECK(mgr->pages_free() == total - 3u);

    {
        std::lock_guard<std::mutex> lk(m);
        open = true;
    }
    cv.notify_all();
    cache::flush_kv_cache_async_writes(*mgr);
    CHECK(mgr->pages_free() == total);
    probe_pages_free(*mgr, dev.compute_stream());

    // The probe evicted the RAM copies; the prefix must still be restorable from SSD.
    SequenceKVState* b = nullptr;
    CHECK(mgr->acquire_slot(2, &b).ok());
    PrefixMatch match{};
    CHECK(mgr->lookup_and_restore(*b, dev.compute_stream(), prompt.data(),
                                  static_cast<uint32_t>(prompt.size()), &match).ok());
    CHECK(match.matched_tokens == 3u * kPageTokens);
    CHECK(match.from_ssd);
    mgr->release_slot(2);

    mgr.reset();
    fs::remove_all(dir, ec);
}

void test_pages_free_property() {
    for (uint32_t seed = 1; seed <= 200; ++seed) {
        std::mt19937  rng(seed);
        FakeHipDevice dev;
        EngineConfig  cfg = make_cfg();
        std::unique_ptr<KVCacheManager> mgr;
        CHECK(KVCacheManager::create(dev, cfg, Hash256{}, &mgr).ok());

        SequenceKVState* live[3] = {nullptr, nullptr, nullptr};
        for (int step = 0; step < 24; ++step) {
            const uint32_t s   = static_cast<uint32_t>(rng() % 3u);
            const uint32_t seq = 1u + s;
            if (live[s] == nullptr) {
                CHECK(mgr->acquire_slot(seq, &live[s]).ok());
                const uint32_t pages = 1u + static_cast<uint32_t>(rng() % 3u);
                if (mgr->ensure_capacity(*live[s], dev.compute_stream(), pages * kPageTokens).ok()) {
                    live[s]->seq_len = pages * kPageTokens;
                    if (rng() % 2u == 0u) {
                        const auto p = make_prompt(1 + static_cast<int32_t>(rng() % 5u), pages);
                        CHECK(mgr->capture_prompt_snapshot(*live[s], dev.compute_stream(), p.data(),
                                                           pages * kPageTokens).ok());
                    }
                }
            } else {
                mgr->release_slot(seq);
                live[s] = nullptr;
            }
        }
        probe_pages_free(*mgr, dev.compute_stream());
    }
}

}  // namespace

int main() {
    test_pin_held_across_ssd_write();
    test_pages_free_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_r2_page_reclaim: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_r2_page_reclaim: OK\n");
    return 0;
}
