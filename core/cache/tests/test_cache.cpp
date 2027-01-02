// core/cache/tests/test_cache.cpp — CPU-only checks for core/cache (no GPU, no model headers).
// NOTE: partial port. The full v0.5.0 suite (radix tree, SSD store, quant codec, KVCacheManager)
// depends on kv_pool.cpp / radix_tree.cpp / ssd_store.cpp / ring_snapshot.cpp being ported first.

#include "../cache_internal.hpp"
#include "fake_hip.hpp"
#include "magneto/state_pool.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <unordered_map>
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
using namespace magneto::testing;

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

#define CHECK_KV_INVARIANTS(mgr_ref)                                                                   \
    do {                                                                                               \
        std::string _why;                                                                              \
        if (!cache::check_kv_cache_invariants((mgr_ref), &_why)) {                                     \
            std::fprintf(stderr, "KV invariant failed %s:%d: %s\n", __FILE__, __LINE__, _why.c_str()); \
            ++g_failures;                                                                              \
        }                                                                                              \
    } while (0)

void test_kv_pool_bugs_and_randomized_properties() {
    namespace fs = std::filesystem;
    const fs::path ssd_dir =
        fs::temp_directory_path() / ("magneto_test_kv_pool_prop_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(ssd_dir, ec);

    Hash256 fp{};
    fp[0] = 0xA5;
    fp[1] = 0x5A;

    EngineConfig cfg;
    cfg.max_num_seqs          = 4;
    cfg.max_model_len         = 256;
    cfg.kv_page_tokens        = 16;
    cfg.kv_dtype              = KVDtype::WHT_KQ8B16_VQ4B32;
    cfg.kv_budget_mb          = 2; // 2 MiB / 221,184 B = 9 physical pages
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false;
    cfg.skip_unused_mtp       = true;
    cfg.spec.mode             = SpecMode::Off;
    cfg.ssd_cache_dir         = ssd_dir.string();
    cfg.ssd_cache_max_bytes   = 128ULL << 20;
    cfg.ssd_io_threads        = 2;

    FakeHipDevice dev;
    std::unique_ptr<KVCacheManager> mgr;
    CHECK(KVCacheManager::create(dev, cfg, fp, &mgr).ok());
    if (!mgr) return;
    const uint32_t total_pages = mgr->pages_total();
    CHECK(total_pages == 9u);
    CHECK(mgr->pages_used() == 0u);
    CHECK_KV_INVARIANTS(*mgr);

    auto make_block_prompt = [](const std::vector<int>& blocks, int tail_salt = 7) {
        std::vector<int32_t> toks;
        toks.reserve(blocks.size() * 16u + 20u);
        for (int b : blocks) {
            for (int j = 0; j < 16; ++j) {
                toks.push_back(1000 + b * 32 + j);
            }
        }
        // Append 20 suffix tokens (> kMinPrefillPassRows = 17) so lookup_and_restore resumes cleanly at page boundary.
        for (int j = 0; j < 20; ++j) {
            toks.push_back(50000 + tail_salt * 64 + j);
        }
        return toks;
    };

    // -------------------------------------------------------------------------
    // 1. Bug 1 Regression: evicting resident radix pages must NEVER double-count pages_used()
    // -------------------------------------------------------------------------
    for (int p = 0; p < static_cast<int>(total_pages); ++p) {
        SequenceKVState* s = nullptr;
        CHECK(mgr->acquire_slot(100 + static_cast<uint32_t>(p), &s).ok());
        const auto prompt = make_block_prompt({p});
        // Ensure capacity for 1 full page (16 tokens) and publish to radix.
        CHECK(mgr->ensure_capacity(*s, dev.compute_stream(), 16u).ok());
        s->seq_len = 16u;
        CHECK(mgr->capture_prompt_snapshot(*s, dev.compute_stream(), prompt.data(), 16u).ok());
        mgr->release_slot(100 + static_cast<uint32_t>(p));
        CHECK_KV_INVARIANTS(*mgr);
    }
    cache::flush_kv_cache_async_writes(*mgr);
    CHECK(mgr->pages_used() == total_pages);
    CHECK_KV_INVARIANTS(*mgr);

    // Evict all 9 cached radix pages into 3 uncached sequences, then release all 3 -> pages_used() MUST return to 0!
    for (uint32_t sid = 1; sid <= 3; ++sid) {
        SequenceKVState* s = nullptr;
        CHECK(mgr->acquire_slot(sid, &s).ok());
        CHECK(mgr->ensure_capacity(*s, dev.compute_stream(), 48u).ok()); // 3 pages each = 9 total
        CHECK(mgr->pages_used() == total_pages);
        CHECK_KV_INVARIANTS(*mgr);
    }
    for (uint32_t sid = 1; sid <= 3; ++sid) {
        mgr->release_slot(sid);
        CHECK_KV_INVARIANTS(*mgr);
    }
    CHECK(mgr->pages_used() == 0u);

    // -------------------------------------------------------------------------
    // 2. Bug 2 & Bug 4 Regression: colliding-prefix concurrent publish (RAM + async SSD pin guard)
    // -------------------------------------------------------------------------
    {
        const auto shared_prompt = make_block_prompt({20, 21, 22}); // 3 full pages + 20 suffix = 68 tokens
        SequenceKVState* s1 = nullptr;
        SequenceKVState* s2 = nullptr;
        CHECK(mgr->acquire_slot(201, &s1).ok());
        CHECK(mgr->acquire_slot(202, &s2).ok());
        CHECK(mgr->ensure_capacity(*s1, dev.compute_stream(), 48u).ok());
        CHECK(mgr->ensure_capacity(*s2, dev.compute_stream(), 48u).ok());
        s1->seq_len = 48u;
        s2->seq_len = 48u;
        CHECK(mgr->pages_used() == 6u);

        // Both slots publish the IDENTICAL 3-page prefix: first writer wins, second writer's 3 pages stay private!
        CHECK(mgr->capture_prompt_snapshot(*s1, dev.compute_stream(), shared_prompt.data(), 48u).ok());
        CHECK(mgr->capture_prompt_snapshot(*s2, dev.compute_stream(), shared_prompt.data(), 48u).ok());
        cache::flush_kv_cache_async_writes(*mgr);
        CHECK_KV_INVARIANTS(*mgr);

        mgr->release_slot(202);
        CHECK_KV_INVARIANTS(*mgr);
        // Slot 2's 3 duplicate pages MUST be freed immediately; only Slot 1's 3 canonical radix pages remain!
        CHECK(mgr->pages_used() == 3u);

        mgr->release_slot(201);
        CHECK_KV_INVARIANTS(*mgr);
        CHECK(mgr->pages_used() == 3u); // 3 resident evictable radix pages
    }

    // Evict all 3 resident pages from RAM so `{20, 21, 22}` lives ONLY on SSD (`on_ssd = true, in_ram = false`).
    {
        SequenceKVState* sweep = nullptr;
        CHECK(mgr->acquire_slot(299, &sweep).ok());
        CHECK(mgr->ensure_capacity(*sweep, dev.compute_stream(), total_pages * 16u).ok());
        mgr->release_slot(299);
        CHECK(mgr->pages_used() == 0u);
        CHECK_KV_INVARIANTS(*mgr);
    }

    // -------------------------------------------------------------------------
    // 3. Bug 3 Regression: lookup_and_restore error-exit rollbacks (OOM mid-restore & DMA upload failures)
    // -------------------------------------------------------------------------
    {
        const auto ssd_prompt = make_block_prompt({20, 21, 22}); // 3 pages on SSD, 68 tokens total
        // Put page 0 (`{20}`) back into RAM so `ssd_prompt` has page 0 in RAM and pages 1,2 on SSD!
        {
            SequenceKVState* s0 = nullptr;
            CHECK(mgr->acquire_slot(300, &s0).ok());
            PrefixMatch pm0{};
            const auto p1 = make_block_prompt({20}); // 1 page + 20 suffix = 36 tokens
            CHECK(mgr->lookup_and_restore(*s0, dev.compute_stream(), p1.data(),
                                          static_cast<uint32_t>(p1.size()), &pm0).ok());
            CHECK(pm0.from_ssd && pm0.matched_tokens == 16u);
            mgr->release_slot(300);
            CHECK(mgr->pages_used() == 1u); // page {20} resident in RAM
            CHECK_KV_INVARIANTS(*mgr);
        }

        // Pin 7 pages in a background slot so only 1 free page remains (page {20} in RAM + 7 pinned = 8/9 used).
        SequenceKVState* blocker = nullptr;
        CHECK(mgr->acquire_slot(301, &blocker).ok());
        CHECK(mgr->ensure_capacity(*blocker, dev.compute_stream(), 7u * 16u).ok());
        CHECK(mgr->pages_used() == 8u);

        // Now restore `ssd_prompt` (needs page 0 from RAM + 2 new pages for SSD pages 1 & 2, but only 1 page free
        // because page 0 gets pinned first!). Must fail with OutOfMemory AND roll back both the RAM pin and page 1!
        SequenceKVState* victim = nullptr;
        CHECK(mgr->acquire_slot(302, &victim).ok());
        PrefixMatch pm_oom{};
        Status oom_st = mgr->lookup_and_restore(*victim, dev.compute_stream(), ssd_prompt.data(),
                                                static_cast<uint32_t>(ssd_prompt.size()), &pm_oom);
        CHECK(oom_st.code == ErrorCode::OutOfMemory);
        CHECK(victim->full_page_ids.empty());
        CHECK(mgr->pages_used() == 8u);
        CHECK_KV_INVARIANTS(*mgr);

        mgr->release_slot(301);
        CHECK(mgr->pages_used() == 1u);

        // Inject upload failure during `scatter_host_to_physical_page` on SSD restore:
        dev.fake_compute_stream().fail_upload_after = 0;
        PrefixMatch pm_up_err{};
        Status up_err = mgr->lookup_and_restore(*victim, dev.compute_stream(), ssd_prompt.data(),
                                                static_cast<uint32_t>(ssd_prompt.size()), &pm_up_err);
        CHECK(!up_err.ok());
        CHECK(victim->full_page_ids.empty());
        CHECK(mgr->pages_used() == 1u);
        CHECK_KV_INVARIANTS(*mgr);

        // Now let SSD restore succeed so all 3 pages `{20, 21, 22}` are resident in RAM:
        PrefixMatch pm_ok{};
        CHECK(mgr->lookup_and_restore(*victim, dev.compute_stream(), ssd_prompt.data(),
                                      static_cast<uint32_t>(ssd_prompt.size()), &pm_ok).ok());
        CHECK(pm_ok.matched_tokens == 48u);
        CHECK_KV_INVARIANTS(*mgr);
        mgr->release_slot(302);
        CHECK(mgr->pages_used() == 3u);
        CHECK_KV_INVARIANTS(*mgr);

        // Inject upload failure during `ensure_capacity`'s page-table sync on pure RAM hit (`:919`):
        CHECK(mgr->acquire_slot(303, &victim).ok());
        dev.fake_compute_stream().fail_upload_after = 0;
        PrefixMatch pm_cap_err{};
        Status cap_err = mgr->lookup_and_restore(*victim, dev.compute_stream(), ssd_prompt.data(),
                                                 static_cast<uint32_t>(ssd_prompt.size()), &pm_cap_err);
        CHECK(!cap_err.ok());
        CHECK(victim->full_page_ids.empty());
        CHECK(mgr->pages_used() == 3u);
        CHECK_KV_INVARIANTS(*mgr);
        mgr->release_slot(303);
        CHECK_KV_INVARIANTS(*mgr);
    }

    // -------------------------------------------------------------------------
    // 4. Deterministic 800-step Multi-Slot Randomized Property Test
    //    Exercises colliding prefixes, SSD & RAM hits, radix evictions, COW writes,
    //    open_verify/commit_open, truncate, OOMs, and injected stream errors.
    // -------------------------------------------------------------------------
    {
        std::mt19937_64 rng(0x5EED20261228ULL);
        struct LiveSlot {
            bool                 active = false;
            uint32_t             seq_id = 0;
            SequenceKVState*     state  = nullptr;
            std::vector<int32_t> prompt;
        };
        std::array<LiveSlot, 4> live{};
        uint32_t next_seq_id = 1000;

        constexpr int kSteps = 800;
        for (int step = 0; step < kSteps; ++step) {
            const int slot_idx = static_cast<int>(rng() % live.size());
            LiveSlot& ls       = live[static_cast<size_t>(slot_idx)];
            const int op       = static_cast<int>(rng() % 100);

            if (!ls.active) {
                ls.seq_id = next_seq_id++;
                CHECK(mgr->acquire_slot(ls.seq_id, &ls.state).ok());
                ls.active = true;

                // Pick 1..4 blocks from a small alphabet [0..5] so prefixes collide frequently!
                const int n_blocks = 1 + static_cast<int>(rng() % 4);
                std::vector<int> blks(static_cast<size_t>(n_blocks));
                for (int i = 0; i < n_blocks; ++i) {
                    blks[static_cast<size_t>(i)] = static_cast<int>(rng() % 6);
                }
                ls.prompt = make_block_prompt(blks, static_cast<int>(rng() % 8));

                // 10% chance of injected DMA upload error during lookup_and_restore
                if ((rng() % 10) == 0) {
                    dev.fake_compute_stream().fail_upload_after = static_cast<int>(rng() % 2);
                }
                PrefixMatch pm{};
                Status st = mgr->lookup_and_restore(*ls.state, dev.compute_stream(), ls.prompt.data(),
                                                    static_cast<uint32_t>(ls.prompt.size()), &pm);
                dev.fake_compute_stream().fail_upload_after = -1;
                if (!st.ok()) {
                    CHECK(ls.state->full_page_ids.empty());
                }
            } else if (op < 22) {
                // Release slot
                mgr->release_slot(ls.seq_id);
                ls = LiveSlot{};
            } else if (op < 55) {
                // Prefill / grow capacity (triggers COW on shared radix pages and radix evictions)
                const uint32_t target = std::min<uint32_t>(
                    static_cast<uint32_t>(ls.prompt.size()),
                    std::max<uint32_t>(ls.state->seq_len + 16u, 16u * (1u + static_cast<uint32_t>(rng() % 4))));
                Status st = mgr->ensure_capacity(*ls.state, dev.compute_stream(), target);
                if (st.ok()) {
                    ls.state->seq_len = target;
                }
            } else if (op < 75) {
                // Publish prompt snapshot (colliding and non-colliding prefixes -> RAM + SSD)
                if (ls.state->seq_len >= 16u) {
                    const uint32_t snap_len = std::min<uint32_t>(ls.state->seq_len,
                                                                 static_cast<uint32_t>(ls.prompt.size()));
                    (void)mgr->capture_prompt_snapshot(*ls.state, dev.compute_stream(), ls.prompt.data(), snap_len);
                }
            } else if (op < 88) {
                // Speculative open_verify + commit_open
                const uint32_t cand = 1u + static_cast<uint32_t>(rng() % 8);
                if (ls.state->seq_len + cand <= cfg.max_model_len) {
                    if (mgr->open_verify(*ls.state, cand).ok()) {
                        const uint32_t acc = 1u + static_cast<uint32_t>(rng() % cand);
                        mgr->commit_open(*ls.state, acc);
                    }
                }
            } else if (op < 96) {
                // Truncate rollback
                if (ls.state->seq_len > 0) {
                    const uint32_t new_len = static_cast<uint32_t>(rng() % (ls.state->seq_len + 1u));
                    mgr->truncate(*ls.state, new_len);
                }
            } else {
                // Flush async SSD writes mid-stream
                cache::flush_kv_cache_async_writes(*mgr);
            }

            CHECK_KV_INVARIANTS(*mgr);
        }

        for (auto& ls : live) {
            if (ls.active) {
                mgr->release_slot(ls.seq_id);
                ls = LiveSlot{};
                CHECK_KV_INVARIANTS(*mgr);
            }
        }
        cache::flush_kv_cache_async_writes(*mgr);
        CHECK_KV_INVARIANTS(*mgr);

        // Final full-pool sweep: evict every cached radix page and release -> pages_used() MUST be 0!
        SequenceKVState* sweep = nullptr;
        CHECK(mgr->acquire_slot(99999, &sweep).ok());
        CHECK(mgr->ensure_capacity(*sweep, dev.compute_stream(), total_pages * 16u).ok());
        CHECK(mgr->pages_used() == total_pages);
        CHECK_KV_INVARIANTS(*mgr);
        mgr->release_slot(99999);
        CHECK(mgr->pages_used() == 0u);
        CHECK_KV_INVARIANTS(*mgr);
    }

    mgr.reset();
    fs::remove_all(ssd_dir, ec);
}

// A page published in the radix tree is immutable: a slot that writes into it again must get a private copy even when it
// is the page's only holder, and must give its radix pin back.
struct RadixRig {
    FakeHipDevice                   dev;
    EngineConfig                    cfg;
    std::unique_ptr<KVCacheManager> mgr;

    explicit RadixRig(uint32_t slots = 4) {
        cfg.max_num_seqs          = slots;
        cfg.max_model_len         = 256;
        cfg.kv_page_tokens        = 16;
        cfg.kv_dtype              = KVDtype::WHT_KQ8B16_VQ4B32;
        cfg.kv_budget_mb          = 2;   // 9 pages
        cfg.enable_prefix_cache   = true;
        cfg.enable_ring_snapshots = false;
        cfg.skip_unused_mtp       = true;
        cfg.spec.mode             = SpecMode::Off;
        CHECK(KVCacheManager::create(dev, cfg, Hash256{}, &mgr).ok());
    }
    HipStream&       stream() { return dev.compute_stream(); }
    SequenceKVState* slot(uint32_t seq) {
        SequenceKVState* s = nullptr;
        CHECK(mgr->acquire_slot(seq, &s).ok());
        return s;
    }
};

void test_radix_page_cow_and_pins() {
    std::vector<int32_t> prompt(64);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 500 + static_cast<int32_t>(i);

    // Sole holder (ref_count == 1, in_radix): truncate into a published page, then write.
    {
        RadixRig         rig;
        SequenceKVState* a = rig.slot(1);
        CHECK(rig.mgr->ensure_capacity(*a, rig.stream(), 32u).ok());
        a->seq_len = 32u;
        CHECK(rig.mgr->capture_prompt_snapshot(*a, rig.stream(), prompt.data(), 32u).ok());
        const std::vector<int32_t> published = a->full_page_ids;
        rig.mgr->truncate(*a, 20u);
        CHECK(a->full_page_ids == published);
        CHECK(rig.mgr->ensure_capacity(*a, rig.stream(), 24u).ok());
        CHECK(a->full_page_ids.size() == 2u && a->full_page_ids[0] == published[0] && a->full_page_ids[1] != published[1]);
        CHECK_KV_INVARIANTS(*rig.mgr);

        SequenceKVState* b = rig.slot(2);
        PrefixMatch      m{};
        CHECK(rig.mgr->lookup_and_restore(*b, rig.stream(), prompt.data(), 64u, &m).ok());
        CHECK(m.matched_tokens == 32u && b->full_page_ids == published);
        CHECK_KV_INVARIANTS(*rig.mgr);
        rig.mgr->release_slot(2);

        // Neither the COW nor a truncate may leave a pin behind: with slot 1 still alive, the whole pool is reclaimable.
        rig.mgr->truncate(*a, 0u);
        CHECK(a->full_page_ids.empty());
        CHECK_KV_INVARIANTS(*rig.mgr);
        SequenceKVState* all = rig.slot(3);
        CHECK(rig.mgr->ensure_capacity(*all, rig.stream(), rig.mgr->pages_total() * 16u).ok());
        CHECK_KV_INVARIANTS(*rig.mgr);
    }
    // No free page for the copy: the sole holder withdraws the page from the tree instead of failing.
    {
        RadixRig         rig;
        SequenceKVState* a = rig.slot(1);
        CHECK(rig.mgr->ensure_capacity(*a, rig.stream(), 16u).ok());
        a->seq_len = 16u;
        CHECK(rig.mgr->capture_prompt_snapshot(*a, rig.stream(), prompt.data(), 16u).ok());
        SequenceKVState* hog = rig.slot(2);
        CHECK(rig.mgr->ensure_capacity(*hog, rig.stream(), (rig.mgr->pages_total() - 1u) * 16u).ok());
        rig.mgr->truncate(*a, 8u);
        CHECK(rig.mgr->ensure_capacity(*a, rig.stream(), 12u).ok());
        CHECK_KV_INVARIANTS(*rig.mgr);
        SequenceKVState* b = rig.slot(3);
        PrefixMatch      m{};
        CHECK(rig.mgr->lookup_and_restore(*b, rig.stream(), prompt.data(), 64u, &m).ok());
        CHECK(m.matched_tokens == 0u);
        CHECK_KV_INVARIANTS(*rig.mgr);
    }
}

// Randomized: models the token every physical KV row was computed from. Whatever a RAM prefix hit maps must hold exactly
// the prompt's tokens, no matter which slots published, truncated, diverged and rewrote those pages before.
void test_radix_page_content_property() {
    RadixRig                                                 rig;
    std::mt19937_64                                          rng(0xC0A11FADULL);
    std::unordered_map<int32_t, std::array<int32_t, 16>>     rows;
    struct Live {
        SequenceKVState*     s   = nullptr;
        uint32_t             seq = 0;
        std::vector<int32_t> toks;   // tokens of rows [0, seq_len)
    };
    std::array<Live, 3> live{};
    uint32_t            next_seq = 1, hits = 0, cows = 0;

    auto append = [&](Live& l, const std::vector<int32_t>& more) {
        const std::vector<int32_t> before = l.s->full_page_ids;
        const uint32_t             len    = l.s->seq_len;
        const uint32_t             target = len + static_cast<uint32_t>(more.size());
        const bool                 ok     = rig.mgr->ensure_capacity(*l.s, rig.stream(), target).ok();
        for (size_t i = 0; i < before.size() && i < l.s->full_page_ids.size(); ++i) {
            if (l.s->full_page_ids[i] != before[i]) {
                rows[l.s->full_page_ids[i]] = rows[before[i]];
                ++cows;
            }
        }
        if (!ok) return;
        for (uint32_t p = len; p < target; ++p) {
            rows[l.s->full_page_ids[p / 16u]][p % 16u] = more[p - len];
            l.toks.push_back(more[p - len]);
        }
        l.s->seq_len = target;
    };
    for (int step = 0; step < 6000; ++step) {
        Live&      l  = live[rng() % live.size()];
        const auto op = rng() % 10u;
        if (l.s == nullptr) {
            l.seq = next_seq++;
            l.s   = rig.slot(l.seq);
            l.toks.clear();
            // Binary alphabet per page: prefixes collide often. The random tail makes the resume point land mid-page.
            std::vector<int32_t> prompt;
            const uint32_t       n = 17u + static_cast<uint32_t>(rng() % 40u);
            int32_t              v = 0;
            for (uint32_t i = 0; i < n; ++i) {
                if (i % 16u == 0u) v = static_cast<int32_t>(rng() % 2u);
                prompt.push_back(100 * v + static_cast<int32_t>(i));
            }
            PrefixMatch m{};
            CHECK(rig.mgr->lookup_and_restore(*l.s, rig.stream(), prompt.data(), n, &m).ok());
            CHECK(l.s->seq_len == m.matched_tokens);
            if (m.matched_tokens > 0u) ++hits;
            for (uint32_t p = 0; p < m.matched_tokens; ++p) {
                // A mid-page resume may already have been given its private copy by lookup_and_restore.
                const int32_t pid = l.s->full_page_ids[p / 16u];
                if (p / 16u == m.matched_tokens / 16u) rows[pid][p % 16u] = prompt[p];
                CHECK(rows[pid][p % 16u] == prompt[p]);
            }
            l.toks.assign(prompt.begin(), prompt.begin() + m.matched_tokens);
            append(l, std::vector<int32_t>(prompt.begin() + m.matched_tokens, prompt.end()));
        } else if (op < 3u) {
            (void)rig.mgr->capture_prompt_snapshot(*l.s, rig.stream(), l.toks.data(), static_cast<uint32_t>(l.toks.size()));
        } else if (op < 6u && l.s->seq_len > 1u) {
            const uint32_t keep = static_cast<uint32_t>(rng() % l.s->seq_len);
            rig.mgr->truncate(*l.s, keep);
            l.toks.resize(keep);
        } else if (op < 9u && l.s->seq_len < 60u) {
            std::vector<int32_t> more(1u + rng() % 6u);
            for (auto& t : more) t = 9000 + static_cast<int32_t>(rng() % 1000u);
            append(l, more);
        } else {
            rig.mgr->release_slot(l.seq);
            l.s = nullptr;
        }
        for (const Live& x : live) {
            if (x.s == nullptr) continue;
            for (uint32_t p = 0; p < x.s->seq_len; ++p) {
                if (rows[x.s->full_page_ids[p / 16u]][p % 16u] != x.toks[p]) {
                    CHECK(!"a live slot's KV row was overwritten by another slot");
                    return;
                }
            }
        }
        CHECK_KV_INVARIANTS(*rig.mgr);
        if (g_failures != 0) return;
    }
    CHECK(hits > 100u && cows > 50u);
}

// Scales that do not fit binary16, and WHT inputs whose FP32 butterflies overflow, must still round-trip to finite values.
void test_kv_codec_scale_overflow() {
    std::mt19937                          rng(0xF16C0DEu);
    std::uniform_real_distribution<float> mant(-1.0f, 1.0f);
    std::vector<float>                    in(cache::geom::kKVDim), out(cache::geom::kKVDim);
    std::vector<uint8_t>                  packed(4096);
    auto finite = [&] { return std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }); };

    for (int trial = 0; trial < 1000; ++trial) {
        const int   exp10 = static_cast<int>(rng() % 43u) - 4;   // 1e-4 .. 1e38
        const float amp   = std::pow(10.0f, static_cast<float>(exp10));
        for (float& v : in) v = amp * mant(rng);
        if (trial % 7 == 0) std::fill(in.begin(), in.end(), 3.0e38f);   // coherent: sums of 128 overflow FP32
        if (trial % 11 == 0) in[rng() % in.size()] = std::numeric_limits<float>::infinity();
        for (KVDtype dt : {KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
            for (bool is_key : {false, true}) {
                cache::quant::quantize_kv_row(in.data(), dt, is_key, packed.data());
                cache::quant::dequantize_kv_row(packed.data(), dt, is_key, out.data());
                if (!finite()) {
                    CHECK(!"non-finite KV value after quantize / dequantize");
                    return;
                }
                if (exp10 >= 0 && exp10 <= 4 && trial % 7 != 0 && trial % 11 != 0) {   // in range: unaffected by the clamp
                    for (size_t i = 0; i < in.size(); ++i) CHECK(std::fabs(out[i] - in[i]) <= 0.15f * amp);
                }
            }
        }
    }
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
    test_kv_pool_bugs_and_randomized_properties();
    test_radix_page_cow_and_pins();
    test_radix_page_content_property();
    test_kv_codec_scale_overflow();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_cache: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_cache: OK\n");
    return 0;
}
