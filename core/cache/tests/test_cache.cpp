// core/cache/tests/test_cache.cpp — CPU-only checks for core/cache (no GPU, no model headers).
// NOTE: partial port. The full v0.5.0 suite (radix tree, SSD store, quant codec, KVCacheManager)
// depends on kv_pool.cpp / radix_tree.cpp / ssd_store.cpp / ring_snapshot.cpp being ported first.

#include "../cache_internal.hpp"
#include "magneto/state_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

using namespace magneto;

void test_ssd_headers() {
    static_assert(sizeof(SsdGlobalPageHeader) == kSsdFileAlign);
    static_assert(sizeof(SsdLeafTailHeader) == kSsdFileAlign);
    CHECK(kSsdGlobalPageMagic[0] == 'I' && kSsdGlobalPageMagic[1] == 'D' &&
          kSsdGlobalPageMagic[2] == 'K' && kSsdGlobalPageMagic[3] == 'P');
    CHECK(kSsdLeafTailMagic[3] == 'T');
}

void test_blake3() {
    const Hash256 h = cache::blake3_hash("", 0);
    CHECK(cache::hash_to_hex(h) == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
    Hash256 back{};
    CHECK(cache::hex_to_hash(cache::hash_to_hex(h), &back));
    CHECK(back == h);
    // Streaming == one-shot across the 1 KiB chunk boundary.
    std::vector<uint8_t> buf(5000);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i * 31u);
    cache::Blake3Hasher s;
    s.update(buf.data(), 777);
    s.update(buf.data() + 777, buf.size() - 777);
    CHECK(s.finalize() == cache::blake3_hash(buf.data(), buf.size()));
}

void test_resume_alignment() {
    CHECK(align_resume_len_bitwise(10, 5, 0) == 0);             // prompt <= 17
    CHECK(align_resume_len_bitwise(100, 0, 0) == 0);            // no candidate
    CHECK(align_resume_len_bitwise(100, 50, 0) == 50);          // rem >= 17
    CHECK(align_resume_len_bitwise(100, 90, 0) == 83);          // rem 10 -> back off 7
    CHECK(align_resume_len_bitwise(100, 100, 0) == 83);         // clamp to prompt_len - 1 then back off
    CHECK(align_resume_len_bitwise(100, 50, 20) == 0);          // outside ring margin of snapshot
}

void test_geometry_bytes() {
    static_assert(cache::geom::kKVDim == 1024);
    static_assert(cache::kDFlashKvRingCap == 2112);
    CHECK(cache::align_up(1, 16384) == 16384);
    CHECK(cache::align_up(16384, 16384) == 16384);
    CHECK(cache::is_inkling_turn_boundary_token(cache::geom::kTokEos));
    CHECK(!cache::is_inkling_turn_boundary_token(0));
}

void test_state_layout_defaults() {
    StateLayout l;
    CHECK(l.max_spec_rows == 1);
    CHECK(l.page_tokens == 256);
    CHECK(l.ssd_page_magic[0] == 'I' && l.ssd_snapshot_magic[3] == 'T');
    SlotHandle h;
    CHECK(!h.valid());
}

void test_generic_pool_gpu_optional() {
    std::unique_ptr<HipDevice> dev;
    if (!HipDevice::create(0, kDefaultPinnedCapBytes, &dev).ok() || !dev) {
        std::printf("test_cache: no GPU, skipping IStatePool section\n");
        return;
    }
    StateLayout l;
    l.kv_layers = 2;
    l.kv_heads  = 2;
    l.head_dim  = 64;
    SlotRegionDesc r;
    r.name            = "state";
    r.bytes_per_slot  = 1000;
    r.spec_versioned  = true;
    l.regions.push_back(r);
    l.max_spec_rows = 3;

    EngineConfig cfg;
    cfg.max_num_seqs  = 2;
    cfg.max_model_len = 1024;

    HipDevice* devs[] = {dev.get()};
    std::unique_ptr<IStatePool> pool;
    CHECK(IStatePool::create(devs, l, cfg, &pool).ok());
    if (!pool) return;
    CHECK(pool->find_region("state") == 0);
    CHECK(pool->find_region("nope") == kInvalidRegionId);
    SlotHandle h;
    CHECK(pool->acquire_slot(7, &h).ok());
    CHECK(pool->region(h, 0, 2).valid());
    CHECK(!pool->region(h, 0, 3).valid());
    CHECK(pool->open_verify(h, 3).ok());
    pool->commit_open(h, 3);
    CHECK(pool->seq_len(h) == 3);
    pool->truncate(h, 1);
    CHECK(pool->seq_len(h) == 1);
    pool->release_slot(h);
}

} // namespace

int main() {
    test_ssd_headers();
    test_blake3();
    test_resume_alignment();
    test_geometry_bytes();
    test_state_layout_defaults();
    test_generic_pool_gpu_optional();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_cache: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_cache: OK\n");
    return 0;
}
