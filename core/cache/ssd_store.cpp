// core/cache/ssd_store.cpp — magneto's inkling2 SSD tier: a thin adapter over `armature::cache::SsdStore`.
//
// armature owns the mechanics (16 KiB-aligned direct I/O with buffered fallback, atomic temp+rename writes, LRU
// quota eviction, validated warm-restart `.idt` tail index, striped multi-threaded tail pread, bounded async
// writeback + priority-read pools, `SsdChecksumMode::Strided16K` payload checksums). This file only maps
// magneto's call surface onto it:
//   - `LeafRingSnapshotData` <-> `RecurrentStateSnapshot` (4 tagged sections swa|conv|draft|hot + `RingSnapshotMeta`),
//     zero-copy in BOTH directions (borrowed write view, `read_leaf_snapshot_into` straight into a magneto buffer);
//   - fixed page geometry (`page_tokens`, `kv_dtype`) captured at `init()` and re-checked on every page call;
//   - unaligned page payload bounce buffers, legacy claim semantics, `0 == unbounded` pending-write cap.
// Files live flat under `<cache_dir>/<fp16>/{<hex>.ips,<hex>.idt}` (armature's on-disk V2 headers).

#include "cache_internal.hpp"

#include "armature/cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>

namespace magneto::cache {

namespace {

// Persisted in every `.idt` header and validated by `armature::cache::SsdStore` at open() and on every read:
// the family string and layout version MUST be identical on the write and the validate side.
inline constexpr uint16_t kSnapshotLayoutVersion = 1;
inline constexpr uint64_t kMaxLeafTailBytes      = 2ULL * 1024 * 1024 * 1024; // armature's safety cap

const uint32_t kTagSwa   = armature::snapshot_tag('S', 'W', 'A', 'K');
const uint32_t kTagConv  = armature::snapshot_tag('C', 'O', 'N', 'V');
const uint32_t kTagDraft = armature::snapshot_tag('D', 'R', 'F', 'T');
const uint32_t kTagHot   = armature::snapshot_tag('H', 'O', 'T', 'B');

bool is_16k_aligned_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) % kSsdFileAlign) == 0;
}

double elapsed_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Non-owning view of a magneto `AlignedBuffer` inside an armature snapshot. Declared AFTER the snapshot so it is
// destroyed FIRST and nulls the borrowed pointer: armature's pool must never free (or pool) magneto memory.
struct BorrowedPayload {
    armature::cache::AlignedBuffer* buf;
    explicit BorrowedPayload(armature::cache::AlignedBuffer* b, uint8_t* ptr, uint64_t bytes) noexcept : buf(b) {
        buf->ptr      = ptr;
        buf->size     = bytes;
        buf->capacity = bytes;
    }
    ~BorrowedPayload() {
        buf->ptr      = nullptr;
        buf->size     = 0;
        buf->capacity = 0;
    }
    BorrowedPayload(const BorrowedPayload&) = delete;
    BorrowedPayload& operator=(const BorrowedPayload&) = delete;
};

} // namespace

struct SsdStore::Impl {
    armature::cache::SsdStore store;

    // Written by init()/shutdown() only (never concurrently with I/O, as before).
    std::atomic<bool> enabled{false};
    std::string       dir; // `<cache_dir>/<fp16>`
    uint64_t          max_bytes   = 0;
    uint32_t          io_threads  = 4;
    uint32_t          page_tokens = kDefaultGlobalPageTokens;
    KVDtype           kv_dtype    = KVDtype::BF16;
    Hash256           build_fp{};

    std::string path_for(const Hash256& h, const char* ext) const {
        return dir + "/" + hash_to_hex(h) + ext;
    }

    bool geometry_matches(uint32_t pt, KVDtype dt) const noexcept {
        return pt == page_tokens && dt == kv_dtype;
    }
};

SsdStore::SsdStore() : impl_(std::make_unique<Impl>()) {}

SsdStore::~SsdStore() {
    shutdown();
}

Status SsdStore::init(const std::string& cache_dir,
                      const Hash256& build_fp,
                      uint64_t max_bytes,
                      uint32_t io_threads,
                      uint32_t page_tokens,
                      KVDtype kv_dtype) {
    shutdown();
    if (cache_dir.empty() || max_bytes == 0) {
        return Status::Ok(); // disabled (RAM-only), exactly as before
    }

    Impl& m       = *impl_;
    m.build_fp    = build_fp;
    m.max_bytes   = max_bytes;
    m.io_threads  = std::clamp<uint32_t>(io_threads > 0 ? io_threads : 4u, 1u, 16u);
    m.page_tokens = page_tokens > 0 ? page_tokens : kDefaultGlobalPageTokens;
    m.kv_dtype    = kv_dtype;
    m.dir         = cache_dir + "/" + hash_to_hex(build_fp).substr(0, 16);

    armature::KVPoolGeometry geom{};
    geom.spec.num_full_layers = kNumFullVisits;
    geom.spec.num_kv_heads    = kNumKVHeads;
    geom.spec.head_dim        = kHeadDim;
    geom.kv_dtype             = static_cast<armature::KVDtype>(static_cast<uint8_t>(kv_dtype));
    geom.page_tokens          = m.page_tokens;

    armature::cache::SsdStoreIdentity identity;
    identity.model_family  = std::string(armature::families::kInkling2);
    identity.layout_version = kSnapshotLayoutVersion;

    // open() scans `m.dir`, validates every `.idt` header (build_fp / family / layout / sizes) and indexes only the
    // valid tails: warm-restart `tail_prompt_lengths()` discovery.
    Status st = m.store.open(m.dir, m.max_bytes, build_fp, geom, identity, m.io_threads);
    if (!st.ok()) return st;

    // Multi-100 MB ring snapshots: strided BLAKE3 (first 256 B of every 16 KiB page + length), same coverage as the
    // pre-armature `blake3_ssd_payload_checksum`. Readers always verify with the mode stored on disk.
    m.store.set_checksum_mode(armature::cache::SsdChecksumMode::Strided16K);
    m.enabled.store(true, std::memory_order_release);
    return Status::Ok();
}

void SsdStore::shutdown() {
    // close() drains queued async writes / priority reads BEFORE we flip `enabled`, so in-flight writeback jobs
    // (which call back into this adapter) still see an enabled store and complete.
    impl_->store.close();
    impl_->enabled.store(false, std::memory_order_release);
}

bool SsdStore::is_enabled() const noexcept {
    return impl_->enabled.load(std::memory_order_acquire);
}

void SsdStore::set_force_buffered_io(bool force) noexcept {
    impl_->store.set_force_buffered_io(force);
}

const armature::cache::SsdStore* SsdStore::backend() const noexcept {
    return is_enabled() ? &impl_->store : nullptr;
}

std::string SsdStore::page_path(const Hash256& page_hash) const {
    return is_enabled() ? impl_->path_for(page_hash, ".ips") : std::string();
}

std::string SsdStore::tail_path(const Hash256& entry_hash) const {
    return is_enabled() ? impl_->path_for(entry_hash, ".idt") : std::string();
}

// ----------------------------------------------------------------------------------------------------------------
// Async writeback / claims / priority reads
// ----------------------------------------------------------------------------------------------------------------

bool SsdStore::try_claim_async_write(const Hash256& key) {
    if (!is_enabled()) return false;
    // A key that is already persisted never needs another writer (armature only de-duplicates concurrent claims).
    if (impl_->store.has_page(key) || impl_->store.has_leaf_snapshot(key)) return false;
    return impl_->store.try_claim_async_write(key);
}

void SsdStore::release_async_write_claim(const Hash256& key) {
    if (!is_enabled()) return;
    impl_->store.release_async_write_claim(key);
}

bool SsdStore::try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job) {
    if (!is_enabled() || !job) return false;
    return impl_->store.try_enqueue_async_write(payload_bytes, std::move(job));
}

void SsdStore::enqueue_async_write(std::function<void()> job) {
    (void)try_enqueue_async_write(0ULL, std::move(job));
}

void SsdStore::set_max_pending_write_bytes(uint64_t max_bytes) noexcept {
    // magneto semantics: 0 == unbounded (armature treats the cap literally).
    impl_->store.set_max_pending_write_bytes(max_bytes == 0 ? std::numeric_limits<uint64_t>::max() : max_bytes);
}

uint64_t SsdStore::max_pending_write_bytes() const noexcept {
    const uint64_t cap = impl_->store.max_pending_write_bytes();
    return cap == std::numeric_limits<uint64_t>::max() ? 0ULL : cap;
}

uint64_t SsdStore::pending_write_bytes() const noexcept {
    return impl_->store.pending_write_bytes();
}

uint64_t SsdStore::dropped_writes_total() const noexcept {
    return impl_->store.dropped_writes_total();
}

void SsdStore::enqueue_priority_read(std::function<void()> job) {
    if (!is_enabled() || !job) return;
    impl_->store.enqueue_priority_read(std::move(job));
}

void SsdStore::flush_pending() {
    if (!is_enabled()) return;
    impl_->store.flush_pending();
}

// ----------------------------------------------------------------------------------------------------------------
// Telemetry
// ----------------------------------------------------------------------------------------------------------------

uint64_t SsdStore::current_disk_bytes() const noexcept { return impl_->store.stats().disk_bytes; }
uint64_t SsdStore::max_disk_bytes() const noexcept { return is_enabled() ? impl_->max_bytes : 0ULL; }
uint64_t SsdStore::hits_total() const noexcept { return impl_->store.stats().hits; }
uint64_t SsdStore::read_bytes_total() const noexcept { return impl_->store.stats().read_bytes; }
double   SsdStore::read_seconds_total() const noexcept { return impl_->store.stats().read_secs; }
uint64_t SsdStore::writes_total() const noexcept { return impl_->store.stats().writes_total; }
uint64_t SsdStore::evictions_total() const noexcept { return impl_->store.stats().evictions_total; }
uint64_t SsdStore::direct_io_opens_total() const noexcept { return impl_->store.stats().direct_io_opens; }
uint64_t SsdStore::buffered_fallback_opens_total() const noexcept {
    return impl_->store.stats().buffered_fallback_opens;
}

// ----------------------------------------------------------------------------------------------------------------
// Global pages (.ips)
// ----------------------------------------------------------------------------------------------------------------

bool SsdStore::has_global_page(const Hash256& page_hash) const {
    return is_enabled() && impl_->store.has_page(page_hash);
}

Status SsdStore::write_global_page(const Hash256& page_hash,
                                   uint32_t page_tokens,
                                   KVDtype kv_dtype,
                                   const void* payload_16k_aligned,
                                   uint64_t payload_bytes) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (payload_16k_aligned == nullptr || payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: empty payload");
    }
    if (!impl_->geometry_matches(page_tokens, kv_dtype)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "write_global_page: page geometry differs from SsdStore::init()");
    }

    const uint64_t aligned_payload_bytes = align_up(payload_bytes, kSsdFileAlign);
    const void*    write_ptr             = payload_16k_aligned;
    AlignedBuffer  bounce;
    if (!is_16k_aligned_ptr(payload_16k_aligned) || aligned_payload_bytes != payload_bytes) {
        Status st = AlignedBuffer::allocate(aligned_payload_bytes, &bounce);
        if (!st.ok()) return st;
        std::memcpy(bounce.ptr, payload_16k_aligned, static_cast<size_t>(payload_bytes));
        if (aligned_payload_bytes > payload_bytes) {
            std::memset(bounce.ptr + payload_bytes, 0, static_cast<size_t>(aligned_payload_bytes - payload_bytes));
        }
        write_ptr = bounce.ptr;
    }

    Status st = impl_->store.write_page(page_hash, write_ptr, aligned_payload_bytes);
    // The pre-armature store dropped the async-write claim when the file was recorded; armature keeps it until
    // released, which would block re-writing a page that quota eviction later removed.
    if (st.ok()) impl_->store.release_async_write_claim(page_hash);
    return st;
}

Status SsdStore::read_global_page(const Hash256& page_hash,
                                  uint32_t expected_page_tokens,
                                  KVDtype expected_dtype,
                                  void* dst_16k_aligned,
                                  uint64_t expected_payload_bytes,
                                  uint64_t* out_bytes_read,
                                  double* out_elapsed_ms) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (dst_16k_aligned == nullptr || expected_payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_page: invalid destination");
    }
    if (!impl_->geometry_matches(expected_page_tokens, expected_dtype)) {
        return Status::Err(ErrorCode::FormatError, "SsdGlobalPageHeader validation failed (geometry mismatch)");
    }

    const auto     t0              = std::chrono::steady_clock::now();
    const uint64_t aligned_expected = align_up(expected_payload_bytes, kSsdFileAlign);

    void*         read_target = dst_16k_aligned;
    AlignedBuffer bounce;
    if (!is_16k_aligned_ptr(dst_16k_aligned) || aligned_expected != expected_payload_bytes) {
        Status st = AlignedBuffer::allocate(aligned_expected, &bounce);
        if (!st.ok()) return st;
        read_target = bounce.ptr;
    }

    Status st = impl_->store.read_page(page_hash, read_target, aligned_expected);
    if (!st.ok()) return st;
    if (read_target != dst_16k_aligned) {
        std::memcpy(dst_16k_aligned, read_target, static_cast<size_t>(expected_payload_bytes));
    }

    if (out_bytes_read != nullptr) *out_bytes_read = kSsdFileAlign + aligned_expected;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = elapsed_ms_since(t0);
    return Status::Ok();
}

Status SsdStore::read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                         uint32_t expected_page_tokens,
                                         KVDtype expected_dtype,
                                         const std::vector<void*>& dst_ptrs_16k_aligned,
                                         uint64_t expected_page_bytes,
                                         uint64_t* out_total_bytes_read,
                                         double* out_elapsed_ms) {
    if (out_total_bytes_read != nullptr) *out_total_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (page_hashes.size() != dst_ptrs_16k_aligned.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: size mismatch");
    }
    if (page_hashes.empty()) return Status::Ok();
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (expected_page_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: invalid page size");
    }
    if (!impl_->geometry_matches(expected_page_tokens, expected_dtype)) {
        return Status::Err(ErrorCode::FormatError, "SsdGlobalPageHeader validation failed (geometry mismatch)");
    }

    // Fast path: exact 16 KiB multiples into aligned destinations -> armature's parallel batch reader.
    bool direct = (align_up(expected_page_bytes, kSsdFileAlign) == expected_page_bytes);
    for (void* d : dst_ptrs_16k_aligned) {
        if (d == nullptr || !is_16k_aligned_ptr(d)) {
            direct = false;
            break;
        }
    }
    if (direct) {
        return impl_->store.read_pages_batch(page_hashes, dst_ptrs_16k_aligned, expected_page_bytes,
                                             out_total_bytes_read, out_elapsed_ms);
    }

    // Bounce path (padded geometries): per-page reads fanned out over up to `io_threads` threads.
    const auto   t0 = std::chrono::steady_clock::now();
    const size_t n  = page_hashes.size();
    std::atomic<size_t>   next{0};
    std::atomic<uint64_t> bytes_acc{0};
    std::mutex            err_mu;
    Status                first_err = Status::Ok();

    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            uint64_t b  = 0;
            Status   st = read_global_page(page_hashes[i], expected_page_tokens, expected_dtype,
                                           dst_ptrs_16k_aligned[i], expected_page_bytes, &b, nullptr);
            if (st.ok()) {
                bytes_acc.fetch_add(b, std::memory_order_relaxed);
            } else {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = std::move(st);
            }
        }
    };
    const size_t spawn = std::min<size_t>(impl_->io_threads, n);
    std::vector<std::thread> threads;
    threads.reserve(spawn > 0 ? spawn - 1 : 0);
    for (size_t i = 1; i < spawn; ++i) threads.emplace_back(worker);
    worker();
    for (auto& t : threads) t.join();

    if (!first_err.ok()) return first_err;
    if (out_total_bytes_read != nullptr) *out_total_bytes_read = bytes_acc.load(std::memory_order_relaxed);
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = elapsed_ms_since(t0);
    return Status::Ok();
}

// ----------------------------------------------------------------------------------------------------------------
// Leaf tails (.idt)
// ----------------------------------------------------------------------------------------------------------------

bool SsdStore::has_leaf_tail(const Hash256& entry_hash) const {
    return is_enabled() && impl_->store.has_leaf_snapshot(entry_hash);
}

std::vector<uint32_t> SsdStore::tail_prompt_lengths() const {
    if (!is_enabled()) return {};
    return impl_->store.tail_prompt_lengths();
}

Status SsdStore::write_leaf_tail(const LeafRingSnapshotData& snap) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (!snap.payload.valid() || snap.prompt_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: invalid snapshot");
    }
    const uint64_t raw_payload_bytes     = snap.total_payload_bytes();
    const uint64_t aligned_payload_bytes = align_up(raw_payload_bytes, kSsdFileAlign);
    if (raw_payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: empty payload");
    }
    if (snap.payload.size < aligned_payload_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: payload buffer smaller than aligned size");
    }

    armature::cache::RecurrentStateSnapshot rs;
    BorrowedPayload view(&rs.payload, snap.payload.ptr, aligned_payload_bytes); // zero-copy; declared after `rs`

    rs.entry_hash     = snap.entry_hash;
    rs.build_fp       = impl_->build_fp;
    rs.prompt_len     = snap.prompt_len;
    rs.model_family   = std::string(armature::families::kInkling2);
    rs.layout_version = kSnapshotLayoutVersion;
    rs.num_sections   = 4;

    // Payload layout (unchanged from v0.5.0): swa | conv | draft | hot-bf16, each as a tagged section.
    const uint32_t tags[4]  = {kTagSwa, kTagConv, kTagDraft, kTagHot};
    const uint64_t bytes[4] = {snap.swa_bytes, snap.conv_bytes, snap.draft_bytes, snap.hot_bf16_bytes};
    uint64_t       off      = 0;
    for (size_t i = 0; i < 4; ++i) {
        armature::SnapshotSectionDesc d{};
        d.tag    = tags[i];
        d.flags  = 0;
        d.offset = off;
        d.bytes  = bytes[i];
        rs.sections[i] = d;
        off += bytes[i];
    }

    rs.ring.swa_rows        = snap.swa_rows;
    rs.ring.draft_ctx_rows  = snap.draft_ctx_rows;
    rs.ring.kv_dtype        = static_cast<uint8_t>(snap.kv_dtype);
    rs.ring.has_draft_state = snap.has_draft_state;

    Status st = impl_->store.write_leaf_snapshot(rs);
    // See write_global_page(): armature does not auto-release async-write claims.
    if (st.ok()) impl_->store.release_async_write_claim(snap.entry_hash);
    return st;
}

Status SsdStore::read_leaf_tail(const Hash256& entry_hash,
                                KVDtype expected_dtype,
                                LeafRingSnapshotData* out_snap,
                                uint64_t* out_bytes_read,
                                double* out_elapsed_ms) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (out_snap == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "read_leaf_tail: out_snap is null");
    }

    const auto        t0   = std::chrono::steady_clock::now();
    const std::string path = tail_path(entry_hash);

    // The payload size is only known from the file: stat it, allocate a magneto (pooled, pre-faulted) buffer of
    // exactly that size and let armature pread (striped across its read pool) + verify straight into it.
    // A concurrent rewrite of the same key can change the size between stat and read: retry once.
    AlignedBuffer                           payload;
    armature::cache::RecurrentStateSnapshot meta;
    uint64_t                                payload_bytes = 0;
    Status                                  st = Status::Ok();
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::error_code ec;
        const uintmax_t fsize = std::filesystem::file_size(path, ec);
        if (ec) {
            return Status::Err(ErrorCode::IoError, "Leaf tail .idt file not found");
        }
        if (fsize <= kSsdFileAlign || ((fsize - kSsdFileAlign) % kSsdFileAlign) != 0 ||
            (fsize - kSsdFileAlign) > kMaxLeafTailBytes) {
            return Status::Err(ErrorCode::FormatError, "SsdLeafTail file size invalid");
        }
        const uint64_t expect_payload = static_cast<uint64_t>(fsize) - kSsdFileAlign;
        st = AlignedBuffer::allocate(expect_payload, &payload);
        if (!st.ok()) return st;

        payload_bytes = 0;
        st = impl_->store.read_leaf_snapshot_into(entry_hash, payload.ptr, payload.size, &meta, &payload_bytes);
        if (st.ok()) break;
        payload.reset();
        if (st.code != ErrorCode::InvalidArgument) return st; // genuine miss / corruption: no retry
    }
    if (!st.ok()) return st;

    if (meta.ring.kv_dtype != static_cast<uint8_t>(expected_dtype)) {
        payload.reset();
        return Status::Err(ErrorCode::FormatError, "SsdLeafTailHeader validation failed (kv_dtype mismatch)");
    }

    uint64_t swa = 0, conv = 0, draft = 0, hot = 0;
    bool     sections_ok = (meta.num_sections <= armature::kMaxSnapshotSections);
    for (uint32_t i = 0; sections_ok && i < meta.num_sections; ++i) {
        const armature::SnapshotSectionDesc& d = meta.sections[i];
        if (d.bytes > payload_bytes) {
            sections_ok = false;
            break;
        }
        if (d.tag == kTagSwa) swa = d.bytes;
        else if (d.tag == kTagConv) conv = d.bytes;
        else if (d.tag == kTagDraft) draft = d.bytes;
        else if (d.tag == kTagHot) hot = d.bytes;
    }
    if (!sections_ok || align_up(swa + conv + draft + hot, kSsdFileAlign) != payload_bytes) {
        payload.reset();
        return Status::Err(ErrorCode::FormatError, "SsdLeafTail section table inconsistent with payload size");
    }

    out_snap->entry_hash      = entry_hash;
    out_snap->build_fp        = impl_->build_fp;
    out_snap->prompt_len      = meta.prompt_len;
    out_snap->swa_rows        = meta.ring.swa_rows;
    out_snap->draft_ctx_rows  = meta.ring.draft_ctx_rows;
    out_snap->kv_dtype        = expected_dtype;
    out_snap->has_draft_state = meta.ring.has_draft_state;
    out_snap->swa_bytes       = swa;
    out_snap->conv_bytes      = conv;
    out_snap->draft_bytes     = draft;
    out_snap->hot_bf16_bytes  = hot;
    out_snap->payload         = std::move(payload);

    if (out_bytes_read != nullptr) *out_bytes_read = kSsdFileAlign + payload_bytes;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = elapsed_ms_since(t0);
    return Status::Ok();
}

} // namespace magneto::cache
