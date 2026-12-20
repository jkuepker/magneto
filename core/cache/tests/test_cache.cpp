// core/cache/tests/test_cache.cpp — CPU-only checks for core/cache (no GPU, no model headers).
// NOTE: partial port. The full v0.5.0 suite (radix tree, SSD store, quant codec, KVCacheManager)
// depends on kv_pool.cpp / radix_tree.cpp / ssd_store.cpp / ring_snapshot.cpp being ported first.

#include "../cache_internal.hpp"
#include "magneto/state_pool.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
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

// armature-backed adapters: SSD write -> close -> reopen (warm-restart tail discovery), field/payload round trip,
// and a RadixPrefixTree lookup that must find the persisted tail through the snapshot's OWN entry hash.
void test_ssd_roundtrip_warm_restart_and_tree() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("magneto_test_cache_ssd_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    Hash256 fp{};
    fp[0] = 0x42;
    std::vector<int32_t> toks(400);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(1000 + i);
    constexpr uint32_t kPrompt = 300;
    const Hash256 eh = cache::compute_leaf_tail_hash(toks.data(), kPrompt, fp);

    std::vector<Hash256> page_hashes;
    uint64_t payload_pattern_bytes = 0;
    {
        cache::SsdStore ssd;
        CHECK(ssd.init(dir.string(), fp, 1ULL << 30, 2, 256, KVDtype::BF16).ok());
        CHECK(ssd.is_enabled());

        cache::LeafRingSnapshotData snap;
        snap.entry_hash      = eh;
        snap.build_fp        = fp;
        snap.prompt_len      = kPrompt;
        snap.swa_rows        = 300;
        snap.draft_ctx_rows  = 7;
        snap.kv_dtype        = KVDtype::BF16;
        snap.has_draft_state = cache::kDraftStateDFlash2;
        snap.swa_bytes       = 20000;
        snap.conv_bytes      = 5000;
        snap.draft_bytes     = 0;
        snap.hot_bf16_bytes  = 100;
        payload_pattern_bytes = snap.total_payload_bytes();
        CHECK(cache::AlignedBuffer::allocate(payload_pattern_bytes, &snap.payload).ok());
        for (uint64_t i = 0; i < payload_pattern_bytes; ++i) snap.payload.ptr[i] = static_cast<uint8_t>(i * 7u + 3u);
        CHECK(ssd.write_leaf_tail(snap).ok());
        CHECK(ssd.has_leaf_tail(eh));

        // Global page: payload is not a 16 KiB multiple -> adapter bounce path on write AND read.
        cache::RadixPrefixTree tree(fp, 256, 1ULL << 20);
        tree.insert_pages(toks.data(), 1, nullptr, /*on_ssd=*/true, &page_hashes);
        CHECK(page_hashes.size() == 1);
        constexpr uint64_t kPageBytes = 20000;
        cache::AlignedBuffer pg;
        CHECK(cache::AlignedBuffer::allocate(kPageBytes, &pg).ok());
        for (uint64_t i = 0; i < kPageBytes; ++i) pg.ptr[i] = static_cast<uint8_t>(i * 5u + 1u);
        CHECK(ssd.write_global_page(page_hashes[0], 256, KVDtype::BF16, pg.ptr, kPageBytes).ok());
        CHECK(ssd.has_global_page(page_hashes[0]));
        CHECK(!ssd.write_global_page(page_hashes[0], 64, KVDtype::BF16, pg.ptr, kPageBytes).ok()); // geometry fixed

        cache::AlignedBuffer pg_back;
        CHECK(cache::AlignedBuffer::allocate(kPageBytes, &pg_back).ok());
        uint64_t pg_read = 0;
        CHECK(ssd.read_global_page(page_hashes[0], 256, KVDtype::BF16, pg_back.ptr, kPageBytes, &pg_read, nullptr).ok());
        CHECK(std::memcmp(pg.ptr, pg_back.ptr, kPageBytes) == 0);
        CHECK(pg_read == kSsdFileAlign + 2 * kSsdFileAlign);
        ssd.flush_pending();
    } // ~SsdStore drains + closes

    {
        // Warm restart: a fresh store over the same directory must rediscover the validated tail.
        cache::SsdStore ssd;
        CHECK(ssd.init(dir.string(), fp, 1ULL << 30, 2, 256, KVDtype::BF16).ok());
        const std::vector<uint32_t> lens = ssd.tail_prompt_lengths();
        CHECK(lens.size() == 1 && lens[0] == kPrompt);
        CHECK(ssd.has_leaf_tail(eh));
        CHECK(!ssd.try_claim_async_write(eh)); // already persisted

        cache::LeafRingSnapshotData out;
        uint64_t bytes_read = 0;
        double   ms         = 0.0;
        CHECK(ssd.read_leaf_tail(eh, KVDtype::BF16, &out, &bytes_read, &ms).ok());
        CHECK(out.prompt_len == kPrompt);
        CHECK(out.swa_rows == 300u && out.draft_ctx_rows == 7u);
        CHECK(out.kv_dtype == KVDtype::BF16 && out.has_draft_state == cache::kDraftStateDFlash2);
        CHECK(out.swa_bytes == 20000u && out.conv_bytes == 5000u && out.draft_bytes == 0u && out.hot_bf16_bytes == 100u);
        CHECK(out.payload.valid() && out.payload.size == 2 * kSsdFileAlign);
        bool same = out.payload.valid();
        for (uint64_t i = 0; same && i < payload_pattern_bytes; ++i) {
            same = (out.payload.ptr[i] == static_cast<uint8_t>(i * 7u + 3u));
        }
        CHECK(same);
        CHECK(bytes_read == kSsdFileAlign + out.payload.size);
        // dtype mismatch is rejected like the v0.5.0 header check.
        cache::LeafRingSnapshotData wrong;
        CHECK(!ssd.read_leaf_tail(eh, KVDtype::Q8_B32, &wrong).ok());

        // Tree lookup must resolve the tail through the same entry hash that names the .idt file.
        cache::RadixPrefixTree tree(fp, 256, 1ULL << 20);
        tree.insert_pages(toks.data(), 1, nullptr, /*on_ssd=*/true);
        const cache::RadixLookupResult r = tree.lookup(toks.data(), 400, &ssd, /*require_ring_snapshot=*/true);
        CHECK(r.matched_full_pages == 1);
        CHECK(r.has_leaf_snapshot && r.leaf_on_ssd && !r.leaf_in_ram);
        CHECK(r.snapshot_len == kPrompt && r.effective_resume == kPrompt);
        CHECK(r.leaf_entry_hash == eh);
    }
    fs::remove_all(dir, ec);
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
    test_ssd_roundtrip_warm_restart_and_tree();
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
