#pragma once

// include/magneto/kv_cache.hpp — Frozen inkling2 Discrete-VRAM Hybrid KV Pool, GPU Ring Snapshots
// & Linux O_DIRECT NVMe SSD Radix Prefix Cache (migrated verbatim from inkling-2-mini-magneto v0.5.0)
//
// `KVCacheManager` is the inkling2 instantiation of the generic `IStatePool` contract
// (`state_pool.hpp`, adapter: `wrap_kv_cache_manager()`). Its on-disk SSD headers stay BYTE-IDENTICAL.
// This header is self-contained: it depends only on arch-neutral `types.hpp` / `hip_ctx.hpp`.
//
// Implemented in `core/cache/` + `core/kernels/kv_ops.hip` (inkling2 geometry supplied by the model module):
//   - 8 Full-Attention Visits `{5, 11, 17, 23, 29, 35, 41, 47}`:
//       Paged 256-token Global Pages in discrete VRAM (BF16 = 8.39 MB/page; WHT-128 K-Q8b16+V-Q4b32 = 3.54 MB/page)
//       with `[0..4)` BF16 sink-anchor + `hot-64` BF16 tail protection before quantized slab flush.
//   - 40 SWA-1024 Visits + 48x4-stream Short-Conv Rings + DFlash2 (5-layer SWA-2048) KV:
//       Canonicalized prompt-boundary Leaf Tail / Ring Snapshots via GPU unroll/reroll kernels
//       (`hip_ring_unroll`/`hip_ring_reroll`) + async D2H/H2D through `PinnedPool` (zero host_ptr derefs!).
//   - Rollback margin `kRingMargin = 16` + bitwise prefill alignment guard `kMinPrefillPassRows = 17`.
//   - NVMe SSD tier uses Linux `O_DIRECT | O_CLOEXEC` (with buffered + `posix_fadvise(POSIX_FADV_DONTNEED)`
//     fallback if tmpfs/FS rejects `O_DIRECT`). 16 KiB `kSsdFileAlign` satisfies 4 KiB Linux `O_DIRECT` alignment.

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace magneto {

inline constexpr uint32_t kDefaultGlobalPageTokens = 256;
inline constexpr uint32_t kRingMargin              = 16;    // Spec rollback + min-pass backoff slack
inline constexpr uint32_t kMinPrefillPassRows      = 17;    // Back off within kRingMargin so suffix uses prefill kernels
inline constexpr uint32_t kSinkAnchorTokens        = 4;     // [0..4) kept BF16 when KV quant is enabled
inline constexpr uint32_t kHotTailTokens           = 64;    // Recent 64 tokens kept BF16 before slab flush
inline constexpr uint64_t kSsdFileAlign            = 16384; // 16 KiB alignment (satisfies 4 KiB Linux O_DIRECT)

inline constexpr char kSsdGlobalPageMagic[4] = {'I', 'D', 'K', 'P'}; // Global 256-tok page (.ips)
inline constexpr char kSsdLeafTailMagic[4]   = {'I', 'D', 'K', 'T'}; // Prompt-boundary Leaf Tail (.idt)

using Hash256 = armature::Hash256; // BLAKE3 content-addressed key (std::array<uint8_t, 32>)

#pragma pack(push, 1)

// On-disk 16 KiB-aligned header for shared content-addressed 256-token Global Pages (<dir>/<fp>/pages/<hex>.ips).
struct SsdGlobalPageHeader {
    char     magic[4];           // "IDKP"
    uint32_t format_version;     // 1
    uint32_t page_tokens;        // 256
    uint8_t  kv_dtype;           // KVDtype
    uint8_t  num_full_visits;    // 8
    uint16_t reserved_u16;
    uint32_t kv_heads;           // 8
    uint32_t head_dim;           // 128
    uint64_t payload_bytes;      // Padded to kSsdFileAlign (16 KiB) multiple
    uint8_t  build_fp[32];       // Salts model_fp + weight_tier + kv_dtype + prefill_chunk
    uint8_t  prefix_hash[32];    // BLAKE3(parent_hash || page_tokens[0..255] || build_fp)
    uint8_t  padding[kSsdFileAlign - (4 + 4 + 4 + 1 + 1 + 2 + 4 + 4 + 8 + 32 + 32)];
};
static_assert(sizeof(SsdGlobalPageHeader) == kSsdFileAlign, "SsdGlobalPageHeader frozen at 16384 B");

// On-disk 16 KiB-aligned header for canonicalized Leaf Turn/Boundary Tail Snapshots (<dir>/<fp>/tails/<hex>.idt).
// Stores UNROLLED state (never raw ring cursors!) so multi-turn chat resumes bitwise identically.
struct SsdLeafTailHeader {
    char     magic[4];           // "IDKT"
    uint32_t format_version;     // 1
    uint32_t prompt_len;         // Exact token position N where snapshot was captured
    uint32_t swa_rows;           // min(N, 1024)
    uint32_t draft_ctx_rows;     // min(N, 2048) for DFlash2 (or min(N - 1, 1023) for legacy DSpark)
    uint8_t  kv_dtype;           // KVDtype
    uint8_t  has_draft_state;    // bit0 = DSpark state, bit1 = DFlash2 state
    uint16_t reserved_u16;
    uint64_t swa_bytes;          // 40 SWA visits x swa_rows
    uint64_t conv_bytes;         // 48 visits x 3 history rows x (1024+1024+2304+2304) BF16
    uint64_t draft_bytes;        // Persistent drafter KV/state bytes
    uint64_t hot_bf16_bytes;     // [0..4) anchor + tail < page_tokens BF16 remainder of 8 full visits
    uint8_t  build_fp[32];
    uint8_t  entry_hash[32];     // BLAKE3(full prompt token_ids[0..N) || build_fp)
    uint8_t  padding[kSsdFileAlign - (4 + 4 + 4 + 4 + 4 + 1 + 1 + 2 + 8*4 + 32 + 32)];
};
static_assert(sizeof(SsdLeafTailHeader) == kSsdFileAlign, "SsdLeafTailHeader frozen at 16384 B");

#pragma pack(pop)

// Per-sequence live discrete-VRAM KV + conv + drafter state bound to one scheduler slot.
// Every GPU tensor is a `DeviceView` (ZERO `host_ptr`).
struct SequenceKVState {
    uint32_t seq_id           = 0;
    uint32_t slot_index       = 0;
    uint32_t seq_len          = 0; // Committed tokens in cache
    uint32_t snapshot_len     = 0; // Prompt-boundary Ring Snapshot length (0 if none)
    KVDtype  kv_dtype         = KVDtype::BF16;

    // 8 Full-attention visits: dynamic list of allocated physical page IDs (each holds kv_page_tokens)
    std::vector<int32_t> full_page_ids;
    DeviceView           full_page_table_gpu; // I32[max_pages] in VRAM (updated via upload_async)
    DeviceView           full_hot_bf16;       // [8, kSinkAnchorTokens + kHotTailTokens, 2, 8, 128] BF16

    // 40 SWA-1024 visits: fixed per-slot ring buffers in VRAM (capacity = 1024 + kRingMargin = 1040)
    DeviceView swa_kv_rings;     // 40 visits K+V (+ scales if quantized)
    DeviceView swa_ring_snapshot;// Optional VRAM staging/snapshot buffer for GPU unroll/reroll

    // 48 Short-conv rings in VRAM: [48, 3 + kRingMargin, 6656] BF16 (k 1024 | v 1024 | attn 2304 | mlp 2304)
    DeviceView conv_rings;

    // QAT DFlash2 persistent state in VRAM: 5 layers x 2048-window KV (41.3 MiB/slot)
    DeviceView dflash_kv_rings;

    // Optional legacy DSpark persistent state in VRAM (empty when skip_unused_mtp == true)
    DeviceView dspark_kv_rings;
    DeviceView dspark_f_rnn_ring;
};

// Shared by `KVCacheManager` and `IStatePool::lookup_and_restore()`.
struct PrefixMatch {
    uint32_t matched_tokens    = 0; // Effective resume cursor AFTER kMinPrefillPassRows backoff
    uint32_t raw_matched       = 0;
    bool     from_ram          = false;
    bool     from_ssd          = false;
    bool     has_leaf_snapshot = false;
    bool     has_draft_state   = false;
    double   ssd_load_ms       = 0.0;
    uint64_t ssd_read_bytes    = 0;
    std::vector<int32_t> matched_full_page_ids;
};

// Computes exact bitwise-safe resume length enforcing kMinPrefillPassRows = 17 within kRingMargin = 16.
// If the remaining uncached suffix `rem = prompt_len - candidate_resume` is in [1, 16], backs off
// by `17 - rem` so the suffix executes through fast prefill kernels identically to a cold pass.
inline uint32_t align_resume_len_bitwise(uint32_t prompt_len,
                                         uint32_t candidate_resume,
                                         uint32_t snapshot_len) noexcept {
    if (candidate_resume == 0 || prompt_len <= kMinPrefillPassRows) return 0;
    uint32_t resume = candidate_resume;
    if (resume >= prompt_len) {
        resume = prompt_len - 1;
    }
    uint32_t rem = prompt_len - resume;
    if (rem < kMinPrefillPassRows) {
        uint32_t needed_backoff = kMinPrefillPassRows - rem;
        if (resume <= needed_backoff) return 0;
        resume -= needed_backoff;
    }
    if (snapshot_len > 0) {
        if (resume > snapshot_len || (snapshot_len - resume) > kRingMargin) {
            return 0; // Outside ring margin: fall back cleanly to cold prefill
        }
    }
    return resume;
}

class KVCacheManager {
public:
    virtual ~KVCacheManager() = default;

    static Status create(HipDevice& device,
                         const EngineConfig& cfg,
                         const Hash256& build_fp,
                         std::unique_ptr<KVCacheManager>* out);

    // Allocate / release one of `max_num_seqs` sequence slots.
    virtual Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) = 0;
    virtual void   release_slot(uint32_t seq_id) = 0;

    // Lookup longest cached prefix across RAM radix tree + NVMe SSD (`O_DIRECT` pread),
    // upload matched Global Pages & Leaf Tail into VRAM `slot`, and apply bitwise backoff guard.
    virtual Status lookup_and_restore(SequenceKVState& slot,
                                      HipStream& stream,
                                      const int32_t* token_ids,
                                      uint32_t num_tokens,
                                      PrefixMatch* out_match) = 0;

    // Ensure `slot` has enough allocated physical full-attention pages for `target_len` tokens
    // and mirrors updated page table to `slot.full_page_table_gpu`.
    virtual Status ensure_capacity(SequenceKVState& slot, HipStream& stream, uint32_t target_len) = 0;

    // Capture prompt-boundary Ring Snapshot (GPU unroll -> async D2H via PinnedPool -> RAM/SSD).
    virtual Status capture_prompt_snapshot(SequenceKVState& slot,
                                           HipStream& stream,
                                           const int32_t* token_ids,
                                           uint32_t prompt_len) = 0;

    // Non-mutating open-verify cursor (`commitOpen` pattern):
    //   open_verify() reserves transient [seq_len .. seq_len + candidate_rows) within kRingMargin=16
    //   without advancing committed cursors; commit_open(accepted_plus_bonus) advances in O(1).
    virtual Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) = 0;
    virtual void   commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept = 0;

    // O(1) speculative rollback by length truncation (zero copies within kRingMargin = 16).
    virtual void truncate(SequenceKVState& slot, uint32_t new_len) noexcept = 0;

    // Direct access to the global full-attention KV pool slabs (for visit dispatch views).
    virtual DeviceView full_kv_slab_k() const noexcept = 0;
    virtual DeviceView full_kv_slab_v() const noexcept = 0;
    virtual DeviceView full_kv_scales_k() const noexcept = 0;
    virtual DeviceView full_kv_scales_v() const noexcept = 0;

    // Pool & SSD telemetry for Prometheus /metrics.
    virtual uint32_t pages_used() const noexcept = 0;
    virtual uint32_t pages_total() const noexcept = 0;
    // Pages an allocation can obtain now: free-list pages plus unpinned radix-only (reclaimable) pages.
    virtual uint32_t pages_free() const noexcept = 0;
    virtual uint64_t ssd_hits_total() const noexcept = 0;
    virtual uint64_t ssd_read_bytes_total() const noexcept = 0;
    virtual double   ssd_read_seconds_total() const noexcept = 0;
};

} // namespace magneto
