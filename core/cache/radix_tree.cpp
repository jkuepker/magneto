// core/cache/radix_tree.cpp — magneto's inkling2 prefix tree: a thin adapter over `armature::cache::RadixPrefixTree`.
//
// armature owns the content-addressed BLAKE3 page chain (seeded by `build_fp`), ref-counting, LRU RAM-snapshot
// budget eviction, the two-tier RAM/SSD lookup and bitwise-safe resume alignment. This file supplies only the
// inkling2 policy and the `LeafRingSnapshotData` typing:
//   - `ResumePolicy{granularity 1, max_backoff kRingMargin, min_pass_rows kMinPrefillPassRows}`;
//   - snapshot boundaries = `kTokEndMessage` / `kTokEos` (== `find_inkling_turn_boundaries`);
//   - RAM charge of a snapshot = pooled capacity when the snapshot buffer pool is enabled (`snapshot_ram_charge`).
// Leaf keys are `armature::cache::hash_leaf_entry` (re-exported as `compute_leaf_tail_hash` by blake3.hpp), which
// is also what names `.idt` files, so tree entries and SSD tails always agree.

#include "cache_internal.hpp"

#include "armature/cache.hpp"

#include <algorithm>

namespace magneto::cache {

namespace {

inline uint64_t snapshot_ram_charge(const std::shared_ptr<LeafRingSnapshotData>& snap) noexcept {
    if (snap == nullptr || !snap->payload.valid()) return 0ULL;
    if (snap_pool_opt_enabled() && snap->payload.capacity >= AlignedBuffer::kPoolMinBytes) {
        return std::max(snap->payload.size, snap->payload.capacity);
    }
    return snap->payload.size;
}

} // namespace

struct RadixPrefixTree::Impl {
    armature::cache::RadixPrefixTree tree;
    armature::cache::ResumePolicy    policy;

    Impl(const Hash256& build_fp, uint32_t page_tokens, uint64_t max_ram_snapshot_bytes)
        : tree(build_fp, page_tokens, max_ram_snapshot_bytes) {
        policy.granularity   = 1;
        policy.max_backoff   = kRingMargin;
        policy.min_pass_rows = kMinPrefillPassRows;
        policy.is_boundary   = [](int32_t tok) noexcept { return tok == kTokEndMessage || tok == kTokEos; };
    }
};

RadixPrefixTree::RadixPrefixTree(const Hash256& build_fp,
                                 uint32_t page_tokens,
                                 uint64_t max_ram_snapshot_bytes)
    : impl_(std::make_unique<Impl>(build_fp, page_tokens, max_ram_snapshot_bytes)) {}

RadixPrefixTree::~RadixPrefixTree() = default;

void RadixPrefixTree::insert_pages(const int32_t* token_ids,
                                   uint32_t num_pages,
                                   const int32_t* physical_page_ids,
                                   bool on_ssd,
                                   std::vector<Hash256>* out_page_hashes) {
    impl_->tree.insert_pages(token_ids, num_pages, physical_page_ids, on_ssd, out_page_hashes);
}

void RadixPrefixTree::evict_ram_snapshots_for_incoming(uint64_t incoming_bytes) {
    impl_->tree.evict_ram_snapshots_for_incoming(incoming_bytes);
}

void RadixPrefixTree::insert_leaf_snapshot(const int32_t* token_ids,
                                           uint32_t prompt_len,
                                           std::shared_ptr<LeafRingSnapshotData> ram_snap,
                                           bool on_ssd) {
    const uint64_t ram_bytes = snapshot_ram_charge(ram_snap);
    impl_->tree.insert_leaf_snapshot(token_ids, prompt_len, std::shared_ptr<void>(std::move(ram_snap)),
                                     ram_bytes, on_ssd);
}

std::shared_ptr<LeafRingSnapshotData> RadixPrefixTree::get_ram_leaf_snapshot(const Hash256& entry_hash) {
    return impl_->tree.get_ram_leaf_snapshot_as<LeafRingSnapshotData>(entry_hash);
}

void RadixPrefixTree::mark_page_evicted_from_ram(const Hash256& page_hash) {
    impl_->tree.mark_page_evicted_from_ram(page_hash);
}

void RadixPrefixTree::mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id) {
    impl_->tree.mark_page_in_ram(page_hash, physical_page_id);
}

void RadixPrefixTree::mark_page_on_ssd(const Hash256& page_hash) {
    impl_->tree.mark_page_on_ssd(page_hash);
}

void RadixPrefixTree::mark_leaf_on_ssd(const Hash256& entry_hash) {
    impl_->tree.mark_leaf_on_ssd(entry_hash);
}

void RadixPrefixTree::add_page_ref(const Hash256& page_hash) {
    impl_->tree.add_page_ref(page_hash);
}

void RadixPrefixTree::release_page_ref(const Hash256& page_hash) {
    impl_->tree.release_page_ref(page_hash);
}

bool RadixPrefixTree::select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id) {
    return impl_->tree.select_evictable_ram_page(out_page_hash, out_physical_page_id);
}

RadixLookupResult RadixPrefixTree::lookup(const int32_t* token_ids,
                                          uint32_t num_tokens,
                                          const SsdStore* ssd,
                                          bool require_ring_snapshot) const {
    const armature::cache::SsdStore* backend = (ssd != nullptr) ? ssd->backend() : nullptr;
    armature::cache::RadixLookupResult r =
        impl_->tree.lookup(token_ids, num_tokens, backend, require_ring_snapshot, impl_->policy);

    RadixLookupResult res{};
    res.matched_full_pages = r.matched_full_pages;
    res.raw_matched_tokens = r.raw_matched_tokens;
    res.effective_resume   = r.effective_resume;
    res.snapshot_len       = r.snapshot_len;
    res.all_pages_in_ram   = r.all_pages_in_ram;
    res.any_from_ram       = r.any_from_ram;
    res.any_from_ssd       = r.any_from_ssd;
    res.has_leaf_snapshot  = r.has_leaf_snapshot;
    res.leaf_in_ram        = r.leaf_in_ram;
    res.leaf_on_ssd        = r.leaf_on_ssd;
    res.leaf_entry_hash    = r.leaf_entry_hash;
    res.page_hashes        = std::move(r.page_hashes);
    res.ram_page_ids       = std::move(r.ram_page_ids);
    return res;
}

uint64_t RadixPrefixTree::ram_snapshot_bytes_used() const noexcept {
    return impl_->tree.ram_snapshot_bytes_used();
}

uint32_t RadixPrefixTree::cached_ram_pages_count() const noexcept {
    return impl_->tree.cached_ram_pages_count();
}

uint64_t RadixPrefixTree::hits_total() const noexcept { return impl_->tree.hits_total(); }
uint64_t RadixPrefixTree::queries_total() const noexcept { return impl_->tree.queries_total(); }

} // namespace magneto::cache
