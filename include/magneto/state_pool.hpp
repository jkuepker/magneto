#pragma once

// include/magneto/state_pool.hpp — Frozen pure-C++20 `IStatePool` contract (spec §2.3.2)
//
// One pool per device set serves every architecture. It owns two kinds of per-sequence state:
//
//   1. Paged KV slabs: 256-token pages, BF16 or WHT-Q4 (`KVDtype`), shared across slots through a
//      page table. O(1) speculative rollback by length truncation.
//        inkling2: 8 full visits x 8 KV heads x 128     qwen4: 10 GQA layers (+1 MTP) x 2 KV heads x 256
//   2. Fixed per-slot regions (`SlotRegionDesc`): rings / recurrent / conv state, optionally
//      snapshot-able (prefix cache) and spec-versioned (per-draft-row copies for verify rollback).
//        inkling2: 40 SWA-1024 rings, 48x4 short-conv rings, DFlash2 5x2048 KV
//        qwen4:    GDN S (30 x [32,128,128] F32), GDN conv, PLE dilated-conv state, 2x I64 n-gram ctx
//
// `IModelGraph::state_layout()` describes the state an arch needs; `IStatePool::create()` sizes and
// allocates everything at startup (zero runtime allocations while serving). Every GPU region is a
// `DeviceView` (ZERO host_ptr). Implemented in `core/cache/`.
//
// The legacy inkling2 `KVCacheManager` (`kv_cache.hpp`) plugs in through `wrap_kv_cache_manager()`
// during the Phase 1 migration; its SSD headers (`IDKP` / `IDKT`) stay byte-identical.

#include "magneto/hip_ctx.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace magneto {

inline constexpr uint32_t kInvalidSlotIndex  = UINT32_MAX;
inline constexpr uint32_t kInvalidRegionId   = UINT32_MAX;

// Opaque, trivially-copyable handle to one acquired sequence slot.
struct SlotHandle {
    uint32_t seq_id     = 0;
    uint32_t slot_index = kInvalidSlotIndex; // 0..max_num_seqs-1 while acquired

    bool valid() const noexcept { return slot_index != kInvalidSlotIndex; }
    bool operator==(const SlotHandle&) const noexcept = default;
};

// One fixed-size per-slot state region.
struct SlotRegionDesc {
    std::string name;                  // "gdn_state", "gdn_conv", "ple_conv", "ngram_ctx", "swa_ring", ...
    uint64_t    bytes_per_slot  = 0;
    uint32_t    device_index    = 0;   // Index into the pool's device span (qwen4 EP=2: all on device 0)
    uint32_t    alignment       = 256; // Byte alignment of each slot's region (>= kDeviceArenaAlign)
    bool        snapshot        = false; // Captured at prompt boundaries / radix nodes
    bool        spec_versioned  = false; // Needs per-draft-row copies for verify rollback (recurrent state)
};

// Everything the pool needs to size itself for one arch.
struct StateLayout {
    // Paged KV (layers backed by IStatePool pages). kv_layers == 0 => no paged KV.
    uint32_t kv_layers          = 0;
    uint32_t kv_heads           = 0;
    uint32_t head_dim           = 0;
    uint32_t page_tokens        = 256;
    KVDtype  kv_dtype           = KVDtype::BF16;
    uint32_t kv_device_index    = 0;   // Device that owns the KV slabs
    uint32_t extra_bytes_per_token = 0; // Arch side-car bytes per KV token per layer set (e.g. QSA index keys)

    // Fixed per-slot regions.
    std::vector<SlotRegionDesc> regions;

    // Speculation: number of row versions kept for `spec_versioned` regions (K_max + 1).
    uint32_t max_spec_rows      = 1;

    // Prefix cache policy for recurrent arches: snapshot every N KV pages (0 = prompt boundaries only).
    uint32_t snapshot_every_pages = 0;

    // Magic for SSD page / snapshot files (inkling2 "IDKP"/"IDKT"; qwen4 "QWKP"/"QWRS").
    char     ssd_page_magic[4]     = {'I', 'D', 'K', 'P'};
    char     ssd_snapshot_magic[4] = {'I', 'D', 'K', 'T'};
};

// K/V (+ quant scales, + hot BF16 tail) slabs for one paged-KV layer.
struct KvLayerSlabs {
    DeviceView k;
    DeviceView v;
    DeviceView scales_k;    // Empty when kv_dtype == BF16
    DeviceView scales_v;    // Empty when kv_dtype == BF16
    DeviceView hot_bf16;    // [0..4) anchor + hot-64 tail when kv_dtype != BF16 (may be per-slot; see region)
    uint32_t   layer        = 0;
    uint32_t   kv_heads     = 0;
    uint32_t   head_dim     = 0;
    uint32_t   page_tokens  = 256;
    uint64_t   page_stride_bytes = 0; // Bytes between consecutive physical pages within `k` / `v`
    KVDtype    kv_dtype     = KVDtype::BF16;
};

// Pool & SSD telemetry for Prometheus /metrics (`magneto_kv_pages_*`, `magneto_ssd_cache_*`).
struct PoolTelemetry {
    uint32_t pages_used              = 0;
    uint32_t pages_total             = 0;
    uint32_t slots_used              = 0;
    uint32_t slots_total             = 0;
    uint64_t region_bytes_total      = 0; // VRAM bytes held by fixed per-slot regions
    uint64_t ram_cache_bytes         = 0;
    uint64_t ssd_hits_total          = 0;
    uint64_t ssd_read_bytes_total    = 0;
    double   ssd_read_seconds_total  = 0.0;
    uint64_t snapshots_captured_total = 0;
};

class IStatePool {
public:
    virtual ~IStatePool() = default;

    // Allocates the generic pool (core/cache) on `devices` per `layout`. Startup-only.
    static Status create(std::span<HipDevice* const> devices,
                         const StateLayout& layout,
                         const EngineConfig& cfg,
                         std::unique_ptr<IStatePool>* out);

    virtual const StateLayout& layout() const noexcept = 0;

    // Slot lifecycle.
    virtual Status acquire_slot(uint32_t seq_id, SlotHandle* out) = 0;
    virtual void   release_slot(SlotHandle slot) = 0;
    virtual Status ensure_capacity(SlotHandle slot, HipStream& stream, uint32_t target_len) = 0;
    virtual uint32_t seq_len(SlotHandle slot) const noexcept = 0;

    // Region access. `region_id` indexes `layout().regions`; `spec_row` selects a row version for
    // `spec_versioned` regions (0 = committed state).
    virtual DeviceView region(SlotHandle slot, uint32_t region_id, uint32_t spec_row = 0) const = 0;
    virtual DeviceView page_table(SlotHandle slot) const = 0;   // I32[max_pages] in VRAM
    virtual KvLayerSlabs kv_layer(uint32_t layer) const = 0;

    // Returns kInvalidRegionId if no region has that name.
    uint32_t find_region(std::string_view name) const noexcept {
        const auto& regs = layout().regions;
        for (uint32_t i = 0; i < static_cast<uint32_t>(regs.size()); ++i) {
            if (regs[i].name == name) return i;
        }
        return kInvalidRegionId;
    }

    // Speculation: KV rollback is O(1) truncation; recurrent regions keep (K_max + 1) row versions
    // written during verify, and commit_open() selects the accepted row (no recompute).
    virtual Status open_verify(SlotHandle slot, uint32_t candidate_rows) = 0;
    virtual void   commit_open(SlotHandle slot, uint32_t accepted_plus_bonus) noexcept = 0;
    virtual void   truncate(SlotHandle slot, uint32_t new_len) noexcept = 0;

    // Prefix reuse: RadixTree (RAM) + SsdStore (O_DIRECT). Recurrent arches can only resume at a
    // boundary where a full region snapshot exists (no reconstruction from KV pages).
    virtual Status lookup_and_restore(SlotHandle slot, HipStream& stream,
                                      std::span<const int32_t> tokens,
                                      PrefixMatch* out) = 0;
    virtual Status capture_snapshot(SlotHandle slot, HipStream& stream,
                                    std::span<const int32_t> tokens) = 0;

    virtual PoolTelemetry telemetry() const noexcept = 0;

    // Phase 1 migration escape hatches (inkling2 only). Generic pools return nullptr.
    virtual KVCacheManager*  legacy_kv_cache_manager() noexcept { return nullptr; }
    virtual SequenceKVState* legacy_slot_state(SlotHandle /*slot*/) noexcept { return nullptr; }
};

// Region order exposed by the `KVCacheManager` adapter (ids are indices into `layout().regions`).
enum class KvCacheManagerRegion : uint32_t {
    FullHotBf16     = 0, // SequenceKVState::full_hot_bf16
    SwaKvRings      = 1, // SequenceKVState::swa_kv_rings
    SwaRingSnapshot = 2, // SequenceKVState::swa_ring_snapshot
    ConvRings       = 3, // SequenceKVState::conv_rings
    DFlashKvRings   = 4, // SequenceKVState::dflash_kv_rings
    DsparkKvRings   = 5, // SequenceKVState::dspark_kv_rings
    DsparkFRnnRing  = 6, // SequenceKVState::dspark_f_rnn_ring
    Count           = 7,
};

// Adapts an inkling2 `KVCacheManager` to `IStatePool`. NON-OWNING: `mgr` must outlive the adapter.
// `layout` supplies the paged-KV geometry (the manager itself is geometry-agnostic at this level);
// its `regions` are replaced by the `KvCacheManagerRegion` set. Implemented in `core/cache/`.
std::unique_ptr<IStatePool> wrap_kv_cache_manager(KVCacheManager& mgr, const StateLayout& layout);

// Owning variant: the adapter takes ownership of `mgr`.
std::unique_ptr<IStatePool> adopt_kv_cache_manager(std::unique_ptr<KVCacheManager> mgr,
                                                   const StateLayout& layout);

} // namespace magneto
