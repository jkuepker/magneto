#pragma once

// core/cache/cache_internal.hpp — Internal structures & interfaces connecting
// kv_pool.cpp, ring_snapshot.cpp, radix_tree.cpp, and ssd_store.cpp.
// Discrete-VRAM clean: zero host_ptr on GPU slabs, Linux O_DIRECT NVMe SSD store.
//
// `core/` is arch-neutral: the Inkling-2-Mini default geometry that `KVCacheManager` (the migrated
// v0.5.0 hybrid pool) was built for lives HERE as `magneto::cache::geom`, not in `types.hpp`.

#include "blake3.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace armature::cache {
class SsdStore; // wrapped by `magneto::cache::SsdStore`; defined in <armature/cache.hpp> (included by the adapters)
} // namespace armature::cache

namespace magneto::cache {

// ============================================================================
// Inkling-2-Mini default geometry (values identical to inkling-2-mini-magneto v0.5.0 `types.hpp`)
// ============================================================================
namespace geom {

inline constexpr uint32_t kHiddenSize     = 2304;
inline constexpr uint32_t kNumVisits      = 48;  // 6 prelude + 12*3 core + 6 coda
inline constexpr uint32_t kNumFullVisits  = 8;   // {5, 11, 17, 23, 29, 35, 41, 47}
inline constexpr uint32_t kNumLocalVisits = 40;
inline constexpr uint32_t kNumKVHeads     = 8;
inline constexpr uint32_t kHeadDim        = 128;
inline constexpr uint32_t kKVDim          = kNumKVHeads * kHeadDim; // 1024
inline constexpr uint32_t kSlidingWindow  = 1024;
inline constexpr uint32_t kSConvKernel    = 4;
inline constexpr uint32_t kSConvHistory   = kSConvKernel - 1;       // 3

// QAT DFlash2 drafter state.
inline constexpr uint32_t kDFlashNumLayers     = 5;
inline constexpr uint32_t kDFlashNumKVHeads    = 8;
inline constexpr uint32_t kDFlashHeadDim       = 128;
inline constexpr uint32_t kDFlashSlidingWindow = 2048;

// Legacy DSpark drafter state.
inline constexpr uint32_t kDsparkNumLayers   = 3;
inline constexpr uint32_t kDsparkFRnnRingLen = 64;

// Turn / message boundary token ids (Inkling-2-Mini vocabulary) used for prompt-boundary snapshots.
inline constexpr int32_t kTokMsgUser    = 200000;
inline constexpr int32_t kTokMsgModel   = 200001;
inline constexpr int32_t kTokMsgSystem  = 200002;
inline constexpr int32_t kTokMsgTool    = 200003;
inline constexpr int32_t kTokEos        = 200006;
inline constexpr int32_t kTokEndMessage = 200010;

// Inkling-2-Mini 48-visit schedule helpers (used by KVCacheManager::get_visit_kv_views).
inline constexpr uint32_t kNumLayers     = 24;
inline constexpr uint32_t kFullLayerMask = (1u << 5) | (1u << 11) | (1u << 17) | (1u << 23);

constexpr uint32_t visit_layer(uint32_t v) noexcept {
    if (v < 6) return v;
    if (v < 42) return 6u + ((v - 6u) % 12u);
    return 18u + (v - 42u);
}

constexpr bool is_full_layer(uint32_t layer) noexcept {
    return (layer < kNumLayers) && (((kFullLayerMask >> layer) & 1u) != 0u);
}

constexpr bool is_full_visit(uint32_t v) noexcept {
    return is_full_layer(visit_layer(v));
}

constexpr uint32_t full_visit_index(uint32_t v) noexcept {
    if (!is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (is_full_visit(i)) ++idx;
    }
    return idx;
}

constexpr uint32_t local_visit_index(uint32_t v) noexcept {
    if (is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (!is_full_visit(i)) ++idx;
    }
    return idx;
}

} // namespace geom

// Unqualified use of the geometry names below and in the sibling .cpp files of this directory.
using namespace geom;

// Round `n` up to a multiple of `align` (power of 2).
constexpr uint64_t align_up(uint64_t n, uint64_t align) noexcept {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

// Draft state bitflags matching `SsdLeafTailHeader::has_draft_state`.
inline constexpr uint8_t kDraftStateNone    = 0u;
inline constexpr uint8_t kDraftStateDSpark  = 1u << 0;
inline constexpr uint8_t kDraftStateDFlash2 = 1u << 1;

// DFlash2 ring capacity: sliding window (2048) + max block rows (64) = 2112 (~41.25 MiB/slot).
inline constexpr uint32_t kDFlashKvRingCap = kDFlashSlidingWindow + 64u;

// Hash functor for Hash256 in std::unordered_map.
struct Hash256Hasher {
    size_t operator()(const Hash256& h) const noexcept {
        size_t out = 0;
        std::memcpy(&out, h.data(), sizeof(out));
        return out;
    }
};

// Optional escape hatch to disable the pre-faulted host slab pool for snapshot buffers.
inline bool snap_pool_opt_enabled() noexcept {
    static const bool kDisabled = []() -> bool {
        const char* e = std::getenv("MAGNETO_NO_SNAP_POOL_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return !kDisabled;
}

// RAII 16 KiB-aligned host memory buffer (`posix_memalign(16384, ...)`).
// Satisfies Linux 4 KiB `O_DIRECT` alignment as well as `kSsdFileAlign = 16384`.
// Pools pre-faulted large buffers (>= 1 MiB) so SSD pread & host ring snapshots avoid
// repeated kernel page-fault storms.
struct AlignedBuffer {
    uint8_t* ptr      = nullptr;
    uint64_t size     = 0; // Logical aligned size for current request (multiple of kSsdFileAlign = 16384)
    uint64_t capacity = 0; // Actual posix_memalign allocated capacity (>= size)

    AlignedBuffer() noexcept = default;

    static constexpr uint64_t kPoolMinBytes   = 1ULL * 1024 * 1024;
    static constexpr uint64_t kPoolMaxTotal   = 3072ULL * 1024 * 1024;
    static constexpr size_t   kPoolMaxEntries = 128;

    struct PoolState {
        std::mutex mu;
        std::vector<std::pair<uint8_t*, uint64_t>> free_bufs;
        uint64_t total_bytes = 0;

        ~PoolState() {
            for (auto& kv : free_bufs) {
                std::free(kv.first);
            }
            free_bufs.clear();
            total_bytes = 0;
        }
    };

    static PoolState& pool() noexcept {
        static PoolState s_pool;
        return s_pool;
    }

    static uint64_t bucket_capacity(uint64_t bytes) noexcept {
        if (bytes == 0) return 0;
        const uint64_t aligned = align_up(bytes, kSsdFileAlign);
        if (!snap_pool_opt_enabled()) {
            if (aligned > (16ULL * 1024 * 1024)) {
                return std::max<uint64_t>(align_up(aligned, 64ULL * 1024 * 1024),
                                          256ULL * 1024 * 1024);
            }
            return aligned;
        }
        // Keep <= 8 MiB exact (2 MiB / 3.54 MiB / 8 MiB SSD global pages).
        if (aligned <= (8ULL * 1024 * 1024)) return aligned;
        if (aligned <= (64ULL * 1024 * 1024)) return 64ULL * 1024 * 1024;
        if (aligned <= (192ULL * 1024 * 1024)) return 192ULL * 1024 * 1024;
        return align_up(aligned, 64ULL * 1024 * 1024);
    }

    static Status allocate(uint64_t bytes, AlignedBuffer* out) noexcept {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "AlignedBuffer::allocate null out");
        }
        out->reset();
        if (bytes == 0) return Status::Ok();
        const uint64_t aligned   = align_up(bytes, kSsdFileAlign);
        const uint64_t alloc_cap = bucket_capacity(bytes);
        const bool     snap_opt  = snap_pool_opt_enabled();

        if (aligned >= kPoolMinBytes) {
            PoolState& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t   best_idx = SIZE_MAX;
            uint64_t best_sz  = UINT64_MAX;
            for (size_t ri = p.free_bufs.size(); ri > 0; --ri) {
                const size_t   i  = ri - 1u;
                const uint64_t sz = p.free_bufs[i].second;
                if (sz >= aligned && sz <= alloc_cap + (64ULL * 1024 * 1024) && sz < best_sz) {
                    best_sz  = sz;
                    best_idx = i;
                    if (sz == alloc_cap || sz == aligned) break;
                }
            }
            if (best_idx == SIZE_MAX && snap_opt && aligned > (8ULL * 1024 * 1024)) {
                for (size_t ri = p.free_bufs.size(); ri > 0; --ri) {
                    const size_t   i  = ri - 1u;
                    const uint64_t sz = p.free_bufs[i].second;
                    if (sz >= aligned && sz < best_sz) {
                        best_sz  = sz;
                        best_idx = i;
                    }
                }
            }
            if (best_idx != SIZE_MAX) {
                uint8_t* reused = p.free_bufs[best_idx].first;
                p.total_bytes -= best_sz;
                p.free_bufs[best_idx] = p.free_bufs.back();
                p.free_bufs.pop_back();
                if (aligned > bytes) {
                    std::memset(reused + bytes, 0, static_cast<size_t>(aligned - bytes));
                }
                out->ptr      = reused;
                out->size     = aligned;
                out->capacity = best_sz;
                return Status::Ok();
            }
        }

        void* raw = nullptr;
        int rc = ::posix_memalign(&raw, static_cast<size_t>(kSsdFileAlign), static_cast<size_t>(alloc_cap));
        if (rc != 0 || raw == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "posix_memalign(16384) failed");
        }
        if (aligned > bytes) {
            std::memset(static_cast<uint8_t*>(raw) + bytes, 0, static_cast<size_t>(aligned - bytes));
        }
        out->ptr      = static_cast<uint8_t*>(raw);
        out->size     = aligned;
        out->capacity = alloc_cap;
        return Status::Ok();
    }

    static void prewarm(uint64_t bytes, uint32_t count) noexcept {
        if (bytes == 0 || count == 0) return;
        const bool snap_opt = snap_pool_opt_enabled();
        std::vector<AlignedBuffer> tmp(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (allocate(bytes, &tmp[i]).ok() && tmp[i].ptr != nullptr) {
                const uint64_t touch_bytes = snap_opt ? tmp[i].capacity : tmp[i].size;
                auto* vp = reinterpret_cast<volatile uint8_t*>(tmp[i].ptr);
                const uint8_t mark = snap_opt ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
                for (uint64_t off = 0; off < touch_bytes; off += kSsdFileAlign) {
                    vp[off] = mark;
                }
            }
        }
    }

    static size_t pooled_entry_count() noexcept {
        PoolState& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.free_bufs.size();
    }

    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(other.ptr), size(other.size), capacity(other.capacity) {
        other.ptr      = nullptr;
        other.size     = 0;
        other.capacity = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr            = other.ptr;
            size           = other.size;
            capacity       = other.capacity;
            other.ptr      = nullptr;
            other.size     = 0;
            other.capacity = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            uint64_t cap = (capacity >= size) ? capacity : size;
            if (cap >= kPoolMinBytes) {
                PoolState& p = pool();
                std::lock_guard<std::mutex> lk(p.mu);
                if (p.free_bufs.size() < kPoolMaxEntries && (p.total_bytes + cap) <= kPoolMaxTotal) {
                    p.free_bufs.emplace_back(ptr, cap);
                    p.total_bytes += cap;
                    ptr      = nullptr;
                    size     = 0;
                    capacity = 0;
                    return;
                }
            }
            std::free(ptr);
            ptr      = nullptr;
            size     = 0;
            capacity = 0;
        }
    }

    bool valid() const noexcept { return ptr != nullptr && size > 0; }
};

// ============================================================================
// Exact KV Geometry & Byte Sizing Across All 4 KVDtypes
// ============================================================================
struct KVPoolGeometry {
    KVDtype  kv_dtype         = KVDtype::BF16;
    uint32_t page_tokens      = kDefaultGlobalPageTokens; // 64 or 256
    uint32_t swa_ring_cap     = kSlidingWindow + kRingMargin; // 1040
    uint32_t conv_ring_rows   = kSConvHistory + kRingMargin;  // 19
    uint32_t conv_row_elems   = kKVDim + kKVDim + kHiddenSize + kHiddenSize; // 6656
    uint32_t dflash_ring_cap  = kDFlashKvRingCap;             // 2112

    // Per-token per-visit plane sizes (8 KV heads x 128 head_dim = 1024 elems)
    uint64_t k_data_tok_bytes       = 0;
    uint64_t v_data_tok_bytes       = 0;
    uint64_t k_scale_tok_bytes      = 0;
    uint64_t v_scale_tok_bytes      = 0;

    // Per-token per-visit K+V bytes (including scales when quantized)
    uint64_t visit_token_bytes      = 0;
    // Per-token bytes across all 8 full-attention visits
    uint64_t full_token_bytes       = 0;
    // Exact byte size of one Global Page (8 full visits x page_tokens)
    uint64_t global_page_bytes      = 0;
    uint64_t global_page_disk_bytes = 0; // Padded to kSsdFileAlign (16384)

    // Per-sequence-slot ring sizes in discrete VRAM
    uint32_t dspark_l1_init_cap     = 4096 + kRingMargin; // Growable up to max_model_len + kRingMargin
    uint64_t swa_rings_bytes        = 0; // 40 visits x 1040 rows (162.5 MiB BF16)
    uint64_t conv_rings_bytes       = 0; // 48 visits x 19 rows x 6656 x 2 B (11.58 MiB)
    uint64_t dflash_kv_rings_bytes  = 0; // 5 layers x 2 (K,V) x 2112 x 1024 x 2 B (41.25 MiB)
    uint64_t dspark_kv_rings_bytes  = 0; // L0,L2 (2 x 1040 rows) + L1 (linear dspark_l1_init_cap rows) x 4096 B
    uint64_t dspark_f_rnn_bytes     = 0; // 64 rows x 2304 x 2 B
    uint64_t full_hot_bf16_bytes    = 0; // 8 visits x (4 + 64) rows x 4096 B
    uint64_t max_snapshot_bytes     = 0; // Total prompt-boundary Leaf Ring Snapshot capacity

    static KVPoolGeometry compute(KVDtype dtype, uint32_t page_toks) noexcept;

    uint64_t per_slot_fixed_vram_bytes(bool with_dflash, bool with_dspark,
                                       uint32_t max_pages_per_seq) const noexcept {
        uint64_t pt = align_up(static_cast<uint64_t>(max_pages_per_seq) * sizeof(int32_t), kDeviceArenaAlign);
        uint64_t total = pt + full_hot_bf16_bytes + swa_rings_bytes + conv_rings_bytes;
        if (with_dflash) total += dflash_kv_rings_bytes;
        if (with_dspark) total += dspark_kv_rings_bytes + dspark_f_rnn_bytes;
        return total;
    }
};

// ============================================================================
// Asymmetric WHT-128 & Block-Quantized KV Codec (Portable CPU Reference)
// ============================================================================
namespace quant {

// Fast in-place normalized 128-point Walsh-Hadamard Transform: y = (1/sqrt(128)) * H_128 * x.
void wht128_inplace(float x[128]) noexcept;

// BF16 <-> FP32 conversion helpers (round-to-nearest-even).
uint16_t fp32_to_bf16(float f) noexcept;
float    bf16_to_fp32(uint16_t b) noexcept;

// True IEEE-754 binary16 <-> FP32 conversion helpers for block scales (portable on x86_64 & ARM64).
uint16_t fp32_to_fp16(float f) noexcept;
float    fp16_to_fp32(uint16_t h) noexcept;

// Quantize / dequantize one 1024-dim (8 heads x 128 dim) K or V vector according to KVDtype.
void quantize_kv_row(const float in_f32[kKVDim],
                     KVDtype dtype,
                     bool is_key,
                     uint8_t* out_packed) noexcept;

void dequantize_kv_row(const uint8_t* in_packed,
                       KVDtype dtype,
                       bool is_key,
                       float out_f32[kKVDim]) noexcept;

} // namespace quant

// ============================================================================
// Canonicalized Prompt-Boundary Leaf Ring Snapshot (ring_snapshot.cpp)
// ============================================================================
struct LeafRingSnapshotData {
    Hash256       entry_hash{};
    Hash256       build_fp{};
    uint32_t      prompt_len      = 0;
    uint32_t      swa_rows        = 0; // min(prompt_len, 1040) unrolled rows
    uint32_t      draft_ctx_rows  = 0; // min(prompt_len, 2112) DFlash2 or DSpark L1 rows
    KVDtype       kv_dtype        = KVDtype::BF16;
    uint8_t       has_draft_state = kDraftStateNone; // bit0=DSpark, bit1=DFlash2
    uint64_t      swa_bytes       = 0;
    uint64_t      conv_bytes      = 0;
    uint64_t      draft_bytes     = 0;
    uint64_t      hot_bf16_bytes  = 0;
    AlignedBuffer payload;             // 16 KiB-aligned host payload for RAM & O_DIRECT SSD

    uint64_t total_payload_bytes() const noexcept {
        return swa_bytes + conv_bytes + draft_bytes + hot_bf16_bytes;
    }
};

// Optional GPU unroll/reroll kernel hooks wired by the engine from its `KernelRegistry`
// (`core/cache` never calls kernel launchers directly).
// When omitted, `ring_snapshot.cpp` uses its default discrete-VRAM 2-segment `download_async`/
// `upload_async` implementation through bounded `PinnedView` staging (ZERO host_ptr derefs!).
struct RingTransferHooks {
    std::function<void(HipStream&, const KvRingSnapshotDispatch&)> unroll_gpu;
    std::function<void(HipStream&, const KvRingSnapshotDispatch&)> reroll_gpu;

    bool has_unroll() const noexcept { return static_cast<bool>(unroll_gpu); }
    bool has_reroll() const noexcept { return static_cast<bool>(reroll_gpu); }
};

// Compute exact unaligned payload bytes required for `capture_leaf_ring_snapshot` at `prompt_len`.
uint64_t compute_leaf_ring_snapshot_bytes(const SequenceKVState& slot,
                                          const KVPoolGeometry& geom,
                                          uint32_t prompt_len) noexcept;

// Prepare canonicalized Leaf Ring Snapshot metadata + GPU unroll dispatch descriptor WITHOUT
// allocating host payload or performing any D2H transfer (zero compute-stream stall).
Status prepare_leaf_ring_snapshot_unroll(const SequenceKVState& slot,
                                         const KVPoolGeometry& geom,
                                         const int32_t* token_ids,
                                         uint32_t prompt_len,
                                         const Hash256& build_fp,
                                         LeafRingSnapshotData* out_snap,
                                         KvRingSnapshotDispatch* out_disp,
                                         bool* out_can_gpu_unroll);

// Download a GPU-unrolled flat ring snapshot from VRAM to host memory on `stream` (e.g., async
// `transfer_stream()`) through bounded double-buffered pinned staging. Optional pre-created
// `ev0`/`ev1` avoid per-snapshot driver event creation/destruction.
Status download_flat_snapshot_to_host(HipStream& stream,
                                      const PinnedView& staging,
                                      const DeviceView& flat_dev,
                                      uint8_t* host_dst,
                                      uint64_t total_bytes,
                                      HipEvent* ev0 = nullptr,
                                      HipEvent* ev1 = nullptr);

// Capture canonical unrolled state from discrete-VRAM `slot` at `prompt_len` into host `out_snap`.
Status capture_leaf_ring_snapshot(const SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  HipStream& stream,
                                  const PinnedView& staging,
                                  const int32_t* token_ids,
                                  uint32_t prompt_len,
                                  const Hash256& build_fp,
                                  LeafRingSnapshotData* out_snap,
                                  const RingTransferHooks* hooks = nullptr);

// Restore canonical unrolled state from host `snap` into discrete-VRAM `slot` at `resume_len`.
Status restore_leaf_ring_snapshot(SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  HipStream& stream,
                                  const PinnedView& staging,
                                  const LeafRingSnapshotData& snap,
                                  uint32_t resume_len,
                                  const RingTransferHooks* hooks = nullptr);

// Returns true if `token_id` is an Inkling turn/message boundary delimiter.
constexpr bool is_inkling_turn_boundary_token(int32_t token_id) noexcept {
    return token_id == kTokEndMessage || token_id == kTokEos ||
           token_id == kTokMsgUser || token_id == kTokMsgModel ||
           token_id == kTokMsgSystem || token_id == kTokMsgTool;
}

// Find all turn-aligned prefix lengths in `token_ids[0..num_tokens)`.
std::vector<uint32_t> find_inkling_turn_boundaries(const int32_t* token_ids, uint32_t num_tokens);

// ============================================================================
// Persistent Linux NVMe SSD `O_DIRECT | O_CLOEXEC` Store (ssd_store.cpp)
// ============================================================================
// Thin adapter over `armature::cache::SsdStore` (third_party/armature): 16 KiB-aligned direct-I/O (`O_DIRECT` /
// buffered `posix_fadvise` fallback), atomic temp+rename writes, LRU quota eviction, striped multi-threaded
// tail reads, bounded async writeback and the validated warm-restart tail index all live in armature. The
// adapter keeps magneto's inkling2 call surface (`LeafRingSnapshotData`, per-call page geometry checks, claim
// semantics) and persists with `SsdChecksumMode::Strided16K`. Files live flat under `<cache_dir>/<fp16>/`.
class SsdStore {
public:
    SsdStore();
    ~SsdStore();

    SsdStore(const SsdStore&) = delete;
    SsdStore& operator=(const SsdStore&) = delete;

    // `page_tokens` / `kv_dtype` fix the global-page geometry persisted in every `.ips` header; later
    // `write_global_page` / `read_global_page*` calls must use the same values.
    Status init(const std::string& cache_dir,
                const Hash256& build_fp,
                uint64_t max_bytes,
                uint32_t io_threads,
                uint32_t page_tokens = kDefaultGlobalPageTokens,
                KVDtype kv_dtype = KVDtype::BF16);

    void shutdown();

    bool is_enabled() const noexcept;

    // For unit testing: force buffered + posix_fadvise(POSIX_FADV_DONTNEED) fallback path (applies to the
    // next `init`).
    void set_force_buffered_io(bool force) noexcept;

    // The wrapped armature store (nullptr when disabled); consumed by `RadixPrefixTree::lookup`.
    const armature::cache::SsdStore* backend() const noexcept;

    // Synchronous or thread-pool batched 16 KiB-aligned O_DIRECT pread of Global Pages (.ips).
    bool has_global_page(const Hash256& page_hash) const;
    Status write_global_page(const Hash256& page_hash,
                             uint32_t page_tokens,
                             KVDtype kv_dtype,
                             const void* payload_16k_aligned,
                             uint64_t payload_bytes);
    Status read_global_page(const Hash256& page_hash,
                            uint32_t expected_page_tokens,
                            KVDtype expected_dtype,
                            void* dst_16k_aligned,
                            uint64_t expected_payload_bytes,
                            uint64_t* out_bytes_read = nullptr,
                            double* out_elapsed_ms = nullptr);

    // Parallel multi-threaded batch load of multiple Global Pages using the worker pool.
    Status read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                   uint32_t expected_page_tokens,
                                   KVDtype expected_dtype,
                                   const std::vector<void*>& dst_ptrs_16k_aligned,
                                   uint64_t expected_page_bytes,
                                   uint64_t* out_total_bytes_read,
                                   double* out_elapsed_ms);

    // 16 KiB-aligned O_DIRECT read/write of canonicalized Leaf Tail Snapshots (.idt).
    bool has_leaf_tail(const Hash256& entry_hash) const;
    std::vector<uint32_t> tail_prompt_lengths() const;
    bool try_claim_async_write(const Hash256& key);
    void release_async_write_claim(const Hash256& key);
    Status write_leaf_tail(const LeafRingSnapshotData& snap);
    Status read_leaf_tail(const Hash256& entry_hash,
                          KVDtype expected_dtype,
                          LeafRingSnapshotData* out_snap,
                          uint64_t* out_bytes_read = nullptr,
                          double* out_elapsed_ms = nullptr);

    // Enqueue asynchronous background writeback job on the bounded writer pool (2 GiB memory cap).
    static constexpr uint64_t kDefaultMaxPendingWriteBytes = 2ULL * 1024 * 1024 * 1024;
    bool try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job);
    void enqueue_async_write(std::function<void()> job);
    // 0 means "unbounded" (the pre-armature semantics).
    void set_max_pending_write_bytes(uint64_t max_bytes) noexcept;
    uint64_t max_pending_write_bytes() const noexcept;
    uint64_t pending_write_bytes() const noexcept;
    uint64_t dropped_writes_total() const noexcept;

    // Enqueue high-priority read helper job at the front of the read I/O worker queue.
    void enqueue_priority_read(std::function<void()> job);
    // Drain and wait for all pending background writes to complete. MUST NOT be called from inside an SSD
    // pool job (`try_enqueue_async_write` / `enqueue_priority_read` bodies).
    void flush_pending();
    void flush_async_writes() { flush_pending(); }

    // Quota & Telemetry (all sourced from `armature::cache::SsdStore::stats()`)
    uint64_t current_disk_bytes() const noexcept;
    uint64_t max_disk_bytes() const noexcept;
    uint64_t hits_total() const noexcept;
    uint64_t read_bytes_total() const noexcept;
    double   read_seconds_total() const noexcept;
    uint64_t writes_total() const noexcept;
    uint64_t evictions_total() const noexcept;
    uint64_t direct_io_opens_total() const noexcept;
    uint64_t buffered_fallback_opens_total() const noexcept;

    // `<cache_dir>/<fp16>/<hex>.ips` / `.idt` (empty when disabled).
    std::string page_path(const Hash256& page_hash) const;
    std::string tail_path(const Hash256& entry_hash) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Content-Addressed BLAKE3 Radix Prefix Tree (radix_tree.cpp)
// ============================================================================
struct RadixLookupResult {
    uint32_t             matched_full_pages = 0;
    uint32_t             raw_matched_tokens = 0;
    uint32_t             effective_resume   = 0;
    uint32_t             snapshot_len       = 0;
    bool                 all_pages_in_ram   = false;
    bool                 any_from_ram       = false;
    bool                 any_from_ssd       = false;
    bool                 has_leaf_snapshot  = false;
    bool                 leaf_in_ram        = false;
    bool                 leaf_on_ssd        = false;
    Hash256              leaf_entry_hash{};
    std::vector<Hash256> page_hashes;
    std::vector<int32_t> ram_page_ids;
};

// Thin adapter over `armature::cache::RadixPrefixTree` (BLAKE3-chained pages seeded by `build_fp`, LRU RAM
// snapshot budget, two-tier RAM/SSD lookup). magneto supplies the inkling2 `ResumePolicy` (turn boundaries =
// `kTokEndMessage` / `kTokEos`, `kMinPrefillPassRows`, `kRingMargin`) and the `LeafRingSnapshotData` RAM charge.
class RadixPrefixTree {
public:
    RadixPrefixTree(const Hash256& build_fp, uint32_t page_tokens, uint64_t max_ram_snapshot_bytes);
    ~RadixPrefixTree();

    RadixPrefixTree(const RadixPrefixTree&) = delete;
    RadixPrefixTree& operator=(const RadixPrefixTree&) = delete;

    void insert_pages(const int32_t* token_ids,
                      uint32_t num_pages,
                      const int32_t* physical_page_ids,
                      bool on_ssd,
                      std::vector<Hash256>* out_page_hashes = nullptr);

    void insert_leaf_snapshot(const int32_t* token_ids,
                              uint32_t prompt_len,
                              std::shared_ptr<LeafRingSnapshotData> ram_snap,
                              bool on_ssd);

    void evict_ram_snapshots_for_incoming(uint64_t incoming_bytes);

    std::shared_ptr<LeafRingSnapshotData> get_ram_leaf_snapshot(const Hash256& entry_hash);

    void mark_page_evicted_from_ram(const Hash256& page_hash);
    void mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id);
    void mark_page_on_ssd(const Hash256& page_hash);
    void mark_leaf_on_ssd(const Hash256& entry_hash);

    void add_page_ref(const Hash256& page_hash);
    void release_page_ref(const Hash256& page_hash);

    bool select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id);

    RadixLookupResult lookup(const int32_t* token_ids,
                             uint32_t num_tokens,
                             const SsdStore* ssd,
                             bool require_ring_snapshot) const;

    uint64_t ram_snapshot_bytes_used() const noexcept;
    uint32_t cached_ram_pages_count() const noexcept;
    uint64_t hits_total() const noexcept;
    uint64_t queries_total() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Test hook: the manager's SSD store (lets tests park the writer thread behind a blocking job).
SsdStore& kv_cache_ssd_store(KVCacheManager& mgr);

// Flush any pending async background SSD writeback jobs queued by KVCacheManager.
void flush_kv_cache_async_writes(KVCacheManager& mgr);

// Wire optional GPU ring unroll/reroll kernel hooks into KVCacheManager (engine integration).
void set_kv_cache_ring_transfer_hooks(KVCacheManager& mgr, RingTransferHooks hooks);

// Audit all internal KVCacheManager page-accounting & radix-ownership invariants (for unit/property tests).
bool check_kv_cache_invariants(const KVCacheManager& mgr, std::string* out_reason = nullptr);

} // namespace magneto::cache
