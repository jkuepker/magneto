#pragma once

// models/nemochonk/src/nemochonk_state.hpp — NemoChonk per-slot / per-rank persistent state.
//
// Everything is allocated ONCE in `NemoChonkStatePool::create()` (zero runtime allocations while serving).
// PURE C++20: zero HIP headers. All GPU state is `DeviceBuffer` / `DeviceView`; host <-> device traffic is
// explicit through each rank's `HipDevice::compute_stream()` (the stream `NemoChonkGraph` runs on, so every
// pool copy is stream-ordered with the forward pass).
//
// Per rank r (TP=1: one rank; TP=2: two ranks with identical layouts and identical page ids):
//
//   GDP recurrent "records" (one record = the state of ONE sequence version across ALL 32 GDP layers):
//     record ids 0 .. total_records-1: [0,S) committed (slot s starts on record s), then the device snapshot entries
//     (`snap_dev_entries()`, an LRU over slots), `scratch_records` rollback scratch records, and the speculative-verify
//     records shared by at most `spec_leases()` sequences at a time.
//       gdp_state : [records][num_gdp_layers][n_heads_local][64 dv][128 dk] F32
//       gdp_conv  : [records][num_gdp_layers][conv_kernel-1 = 3][conv_channels_local] BF16
//                   conv_channels_local = q_dim + k_dim + v_dim (TP-local, packed q | k | v order)
//     Layer `i` of record `rec` lives at `base + rec * record_bytes + i * layer_bytes`, so a whole record is
//     contiguous => snapshot / restore / rollback is ONE d2d copy per kind and rank.
//
//   DSA paged BF16 KV (8 layers, MQA n_kv = 1 => REPLICATED on every rank, identical page ids):
//     k, v  : [dsa_layer][num_pages][page_tokens][n_kv][head_dim]      BF16
//     ik    : [dsa_layer][num_pages][page_tokens][index_head_dim]      BF16 (indexer keys, post k_norm)
//     page_table: I32 [num_slots][max_pages] (replicated; host mirror kept here)
//   KV rollback is O(1) length truncation (rows beyond seq_len are simply overwritten later).
//
// Record lifecycle used by the graph / engine:
//   - prefill on a fresh slot reads record -1 (= zero state) and writes `current_record(slot)`;
//   - decode reads and writes `current_record(slot)` in place;
//   - `snapshot_recurrent` / `restore_recurrent`: prompt-boundary snapshot (one per slot). The most recently used ones
//     stay on the device, the others live byte-exact (F32 state, never re-quantized) in a pinned host slab;
//   - `acquire_spec` / `accept_spec`: a verify step borrows `spec_records_per_slot` records until it is accepted;
//   - `checkpoint` / `rollback` / `release_checkpoint`: verify-style rollback through a scratch record
//     (copy current -> scratch before a speculative step, copy back on reject).
//
// Thread-safety: none (driven by the single engine / graph thread).

#include "nemochonk_vram_pools.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcMaxTpRanks   = 2;
inline constexpr uint32_t kNcGdpDv        = 64;    // GDP value head dim (state rows)
inline constexpr uint32_t kNcGdpDk        = 128;   // GDP key head dim (state cols)

constexpr uint64_t nc_align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

struct NemoChonkStateConfig {
    // ---- topology / capacity ----
    uint32_t tp                 = 1;
    uint32_t num_slots          = 16;
    uint32_t max_model_len      = 65536;
    uint32_t page_tokens        = 256;
    uint32_t num_pages          = 0;          // > 0: explicit physical KV pages per rank
    uint64_t kv_budget_bytes    = 0;          // > 0 (and num_pages == 0): KV slab budget per rank
    uint64_t vram_reserve_bytes = 384ULL << 20; // auto-size margin left free on every rank
    uint32_t scratch_records    = 0;          // rollback / verify scratch records (flat shared pool)
    bool     enable_snapshots   = true;       // one snapshot per slot (prompt boundary)
    uint32_t dev_snapshots      = 4;          // snapshots kept on the device (LRU; 0 = snapshots off, >= num_slots = all)

    // ---- geometry (TP-local) ----
    uint32_t num_gdp_layers      = 0;
    uint32_t gdp_heads_local     = 0;         // n_v_heads / tp (== n_qk_heads / tp)
    uint32_t gdp_conv_channels   = 0;         // TP-local q_dim + k_dim + v_dim
    uint32_t gdp_conv_kernel     = 4;         // history rows kept = conv_kernel - 1
    uint32_t num_dsa_layers      = 0;
    uint32_t dsa_kv_heads        = 1;         // replicated (MQA)
    uint32_t dsa_head_dim        = 256;
    uint32_t index_head_dim      = 128;

    Status validate() const;

    uint32_t max_pages_per_slot() const noexcept { return (max_model_len + page_tokens - 1u) / page_tokens; }
    uint32_t conv_history() const noexcept { return gdp_conv_kernel > 0u ? gdp_conv_kernel - 1u : 0u; }

    uint32_t snap_dev_entries() const noexcept { return enable_snapshots ? std::min(dev_snapshots, num_slots) : 0u; }
    uint32_t snap_host_entries() const noexcept { return snap_dev_entries() > 0u ? num_slots - snap_dev_entries() : 0u; }
    uint32_t snap_base() const noexcept { return num_slots; }
    uint32_t scratch_base() const noexcept { return snap_base() + snap_dev_entries(); }
    // Speculative-verify records: a sequence leases `spec_records_per_slot` records from a pool shared by all slots. A
    // verify of R <= spec_records_per_slot + 1 rows writes row 0's state in place (the anchor is always accepted) and row
    // j >= 1's into leased record j - 1; accepting `a` rows swaps the slot's current record with leased record a - 2
    // (O(1), no copy) and returns the lease.
    uint32_t spec_records_per_slot = 0;
    // [R2] Records one sequence may hold for a deeper verify (0 = spec_records_per_slot). Borrowed from the same pool: does not
    // change total_records().
    uint32_t spec_records_deep     = 0;
    uint32_t max_spec_seqs         = 0;   // sequences that can speculate at the same time (0 = every slot)
    uint32_t spec_leases() const noexcept {
        if (spec_records_per_slot == 0u) return 0u;
        return max_spec_seqs == 0u ? num_slots : std::min(max_spec_seqs, num_slots);
    }
    uint32_t spec_records_limit() const noexcept {
        if (spec_records_per_slot == 0u) return 0u;
        return std::max(spec_records_per_slot, std::min(spec_records_deep, spec_leases() * spec_records_per_slot));
    }
    uint32_t spec_base() const noexcept { return scratch_base() + scratch_records; }
    uint32_t total_records() const noexcept { return spec_base() + spec_leases() * spec_records_per_slot; }

    uint64_t gdp_state_layer_bytes() const noexcept {
        return nc_align256(uint64_t(gdp_heads_local) * kNcGdpDv * kNcGdpDk * 4u);
    }
    uint64_t gdp_conv_layer_bytes() const noexcept {
        return nc_align256(uint64_t(conv_history()) * gdp_conv_channels * 2u);
    }
    uint64_t gdp_state_record_bytes() const noexcept { return gdp_state_layer_bytes() * num_gdp_layers; }
    uint64_t gdp_conv_record_bytes() const noexcept { return gdp_conv_layer_bytes() * num_gdp_layers; }
    // Pinned host slab of the snapshots that do not fit on the device, per rank.
    uint64_t snap_host_bytes() const noexcept {
        return uint64_t(snap_host_entries()) * (gdp_state_record_bytes() + gdp_conv_record_bytes());
    }
    // Device bytes of one rank besides the KV slab: recurrent records + page table.
    uint64_t non_kv_bytes() const noexcept {
        return uint64_t(total_records()) * (gdp_state_record_bytes() + gdp_conv_record_bytes()) +
               nc_align256(uint64_t(num_slots) * max_pages_per_slot() * 4u);
    }

    // FP8 E4M3FN KV + indexer-K storage (1 B / element + one F32 scale per cached row and kind); attention math stays
    // BF16 / FP32 (the kernels dequantize on load). false = exact BF16 KV.
    bool kv_fp8 = false;
    uint64_t kv_elem_bytes() const noexcept { return kv_fp8 ? 1u : 2u; }
    // One page of one DSA layer: K (or V) data, and the indexer-key page.
    uint64_t kv_page_layer_bytes() const noexcept {
        return uint64_t(page_tokens) * dsa_kv_heads * dsa_head_dim * kv_elem_bytes();
    }
    uint64_t ik_page_layer_bytes() const noexcept { return uint64_t(page_tokens) * index_head_dim * kv_elem_bytes(); }
    // FP8 only: per-row F32 scales of one page of one layer and kind (K, V or IK).
    uint64_t kv_scale_page_layer_bytes() const noexcept { return kv_fp8 ? uint64_t(page_tokens) * 4u : 0u; }
    // K + V + IK (+ their FP8 scales) of ONE physical page across ALL DSA layers (single source of truth for the page
    // budget).
    uint64_t page_bytes_all_layers() const noexcept {
        return (2u * kv_page_layer_bytes() + ik_page_layer_bytes() + 3u * kv_scale_page_layer_bytes()) * num_dsa_layers;
    }
};

// Kernel-facing view of a recurrent kind (GDP state / conv) for ONE layer: the kernel addresses record `rec`
// at `layer0 + rec * record_stride` (rec < 0 => zero state / no write).
struct NcRecordView {
    DeviceView layer0;              // base of record 0, this layer
    uint64_t   record_stride = 0;   // bytes between consecutive records
};

// Paged DSA cache view for one layer.
struct NcDsaCacheView {
    DeviceView k;                   // [num_pages][page_tokens][n_kv][head_dim] BF16
    DeviceView v;
    DeviceView ik;                  // [num_pages][page_tokens][index_head_dim] BF16 (U8 E4M3FN when fp8)
    DeviceView ks, vs, iks;         // fp8 only: F32 [num_pages * page_tokens] per-row scales of K / V / IK
    bool       fp8 = false;
    DeviceView page_table;          // I32 [num_slots][max_pages]
    uint32_t   page_tokens        = 256;
    uint32_t   max_pages_per_slot = 0;
    uint32_t   num_pages          = 0;
};

struct NemoChonkStateMetrics {
    uint32_t tp                   = 1;
    uint32_t num_slots            = 0;
    uint32_t slots_active         = 0;
    uint32_t total_records        = 0;
    uint32_t scratch_records      = 0;
    uint32_t scratch_free         = 0;
    uint32_t spec_leases          = 0;   // sequences that can speculate at the same time
    uint32_t spec_leases_free     = 0;
    uint32_t snap_dev_entries     = 0;
    uint32_t snap_host_entries    = 0;
    uint64_t snap_host_bytes      = 0;   // pinned host RAM per rank
    uint64_t snap_evictions       = 0;   // device -> host
    uint64_t snap_host_restores   = 0;
    uint64_t gdp_state_bytes      = 0;
    uint64_t gdp_conv_bytes       = 0;
    uint64_t kv_bytes             = 0;
    uint64_t page_table_bytes     = 0;
    uint64_t total_bytes_per_rank = 0;
    uint32_t page_tokens          = 0;
    uint32_t num_pages            = 0;
    uint32_t free_pages           = 0;
    uint64_t kv_capacity_tokens   = 0;
};

class NemoChonkStatePool {
public:
    ~NemoChonkStatePool();
    NemoChonkStatePool(const NemoChonkStatePool&) = delete;
    NemoChonkStatePool& operator=(const NemoChonkStatePool&) = delete;

    // `devices.size()` must equal `cfg.tp`; device r hosts rank r. Allocates and zero-fills everything.
    // `host_snap` (tests only): one caller-allocated buffer of >= cfg.snap_host_bytes() per rank, moved from; by default
    // every rank allocates its slab from a dedicated PinnedPool capped at exactly that size.
    static Status create(const NemoChonkStateConfig& cfg, std::span<HipDevice* const> devices,
                         std::unique_ptr<NemoChonkStatePool>* out, std::span<PinnedBuffer> host_snap = {});

    const NemoChonkStateConfig& config() const noexcept { return cfg_; }
    uint32_t                    tp() const noexcept { return cfg_.tp; }
    uint32_t                    num_slots() const noexcept { return cfg_.num_slots; }

    // ---------------- slot lifecycle ----------------
    Status   allocate_slot(uint32_t slot);           // marks `slot` active + fresh (Busy if active)
    Status   acquire_any_slot(uint32_t* out_slot);   // lowest free slot (Busy if none)
    void     free_slot(uint32_t slot) noexcept;      // releases pages + checkpoint, deactivates
    Status   reset_slot(uint32_t slot);              // keeps the slot active, drops all state (len 0)
    bool     slot_active(uint32_t slot) const noexcept;
    uint32_t seq_len(uint32_t slot) const noexcept;
    bool     state_valid(uint32_t slot) const noexcept;
    uint32_t active_slots() const noexcept;

    // ---------------- KV pages ----------------
    // Grows the slot's page list to cover `target_len` tokens and uploads the new page-table entries to every
    // rank (synchronous upload; call between forward steps).
    Status   ensure_capacity(uint32_t slot, uint32_t target_len);
    uint32_t free_pages() const noexcept { return uint32_t(free_pages_.size()); }
    uint32_t num_pages() const noexcept { return cfg_.num_pages; }

    // ---------------- recurrent records ----------------
    // Record read by the next step (-1 when !state_valid) and written (always the current record).
    int32_t state_in_record(uint32_t slot) const noexcept;
    int32_t current_record(uint32_t slot) const noexcept;
    // A non-speculative step committed `new_len` tokens: recurrent state is now valid in the current record.
    void    commit_tokens(uint32_t slot, uint32_t new_len) noexcept;
    // KV-only truncation (DSA pages are length-addressed; recurrent state must be rolled back separately).
    void    truncate(uint32_t slot, uint32_t new_len) noexcept;
    // Speculative verify (see NemoChonkStateConfig::spec_records_per_slot). `acquire_spec` leases the slot's records
    // (idempotent; false = every lease is in use, decode without drafts). The lease ends with accept_spec, commit_tokens,
    // release_spec or when the slot is reset / freed.
    bool    acquire_spec(uint32_t slot) noexcept;
    // [R2] Grows a held lease towards `records` (best effort); returns the records held (0 without a lease).
    uint32_t extend_spec(uint32_t slot, uint32_t records) noexcept { return spec_pool_.extend(slot, records); }
    void    release_spec(uint32_t slot) noexcept { spec_pool_.release(slot); }
    bool    holds_spec(uint32_t slot) const noexcept { return spec_pool_.held(slot); }
    // Record written after verify row j + 1 (-1 without a lease).
    int32_t spec_record(uint32_t slot, uint32_t j) const noexcept;
    // A verify step accepted `rows` (>= 1) rows: commits `new_len` and makes the state after row `rows - 1` current.
    void    accept_spec(uint32_t slot, uint32_t new_len, uint32_t rows) noexcept;

    // ---------------- rollback records (verify / speculative steps) ----------------
    // Copies the current record into a scratch record and remembers seq_len (Busy if the pool is exhausted).
    Status   checkpoint(uint32_t slot);
    // Restores the checkpointed record + seq_len and releases the scratch record.
    Status   rollback(uint32_t slot);
    // Keeps the current state and returns the scratch record to the pool.
    void     release_checkpoint(uint32_t slot) noexcept;
    bool     has_checkpoint(uint32_t slot) const noexcept;
    uint32_t free_scratch_records() const noexcept { return uint32_t(free_scratch_.size()); }

    // ---------------- snapshots (one per slot) ----------------
    // Copies the current record (GDP state + conv) and seq_len into the slot's snapshot; restore copies them
    // back and truncates KV to the snapshot length. Unsupported when `enable_snapshots == false`.
    Status   snapshot_recurrent(uint32_t slot);
    Status   restore_recurrent(uint32_t slot);
    bool     has_snapshot(uint32_t slot) const noexcept;
    bool     snapshot_on_host(uint32_t slot) const noexcept { return snap_tier_.on_host(slot); }
    uint32_t snapshot_len(uint32_t slot) const noexcept;

    // ---------------- prefix export / import (host RAM / SSD prefix cache) ----------------
    // Canonical payload of a slot at length N (independent of page ids / page_tokens):
    //   [rank r: gdp_state record | gdp_conv record] for r < tp,
    //   then per DSA layer: K[N] V[N] IK[N] (+ FP8: ks[N] vs[N] iks[N]) -- ONE copy, read from rank 0 (the DSA KV is
    //   replicated) and uploaded to every rank on import.
    uint64_t prefix_payload_bytes(uint32_t len) const noexcept;
    // `stage[r]` is a caller-owned PinnedBuffer of rank r (any size > 0; larger copies are split). `out.size()` must be
    // prefix_payload_bytes(seq_len(slot)). Rows >= `partial_rows` of DSA layer `partial_layer` are written as zeros
    // (the MTP layer may lag behind the trunk; its unfilled rows hold another sequence's data).
    Status export_slot_prefix(uint32_t slot, std::span<PinnedBuffer> stage, std::span<uint8_t> out,
                              uint32_t partial_layer = UINT32_MAX, uint32_t partial_rows = 0);
    // Restores a payload into an active slot: allocates pages, uploads all state and sets seq_len = len. On failure the
    // slot is left empty (seq_len 0, no recurrent state).
    Status import_slot_prefix(uint32_t slot, uint32_t len, std::span<PinnedBuffer> stage,
                              std::span<const uint8_t> data);

    // ---------------- kernel views (rank r) ----------------
    NcRecordView   gdp_state(uint32_t rank, uint32_t gdp_ordinal) const noexcept;
    NcRecordView   gdp_conv(uint32_t rank, uint32_t gdp_ordinal) const noexcept;
    NcDsaCacheView dsa_cache(uint32_t rank, uint32_t dsa_ordinal) const noexcept;
    DeviceView     page_table(uint32_t rank) const noexcept;

    NemoChonkStateMetrics metrics() const noexcept;

private:
    struct RankBuffers {
        DeviceBuffer gdp_state;
        DeviceBuffer gdp_conv;
        DeviceBuffer kv;           // K slabs | V slabs | IK slabs (each [dsa_layer][num_pages][page])
        DeviceBuffer page_table;
        std::unique_ptr<PinnedPool> snap_pool;   // declared before (= destroyed after) the buffer it accounts for
        PinnedBuffer                snap_host;   // [snap_host_entries][gdp_state record | gdp_conv record]
    };
    struct SlotHost {
        bool                 active      = false;
        bool                 state_valid = false;
        uint32_t             seq_len     = 0;
        uint32_t             cur         = 0;   // committed record id (init = slot)
        std::vector<int32_t> pages;             // physical page ids (capacity reserved at create)

        int32_t              ckpt_rec    = -1;  // scratch record holding the checkpoint (-1 = none)
        uint32_t             ckpt_len    = 0;
        bool                 ckpt_valid  = false;

        bool                 snap_valid       = false;
        bool                 snap_state_valid = false;
        uint32_t             snap_len         = 0;
    };

    NemoChonkStatePool() = default;

    Status check_slot(uint32_t slot, const char* what) const;
    Status copy_record(uint32_t src_rec, uint32_t dst_rec);
    Status copy_snapshot(NcSnapCopy kind, uint32_t src, uint32_t dst);
    void   release_pages(SlotHost& s) noexcept;
    void   release_ckpt(SlotHost& s) noexcept;
    void   clear_slot(uint32_t slot) noexcept;

    uint64_t k_slab_offset(uint32_t dsa_layer) const noexcept;
    uint64_t v_slab_offset(uint32_t dsa_layer) const noexcept;
    uint64_t ik_slab_offset(uint32_t dsa_layer) const noexcept;
    uint64_t scale_slab_offset(uint32_t kind, uint32_t dsa_layer) const noexcept;

    NemoChonkStateConfig     cfg_;
    std::vector<HipDevice*>  devices_;
    std::vector<RankBuffers> ranks_;
    std::vector<SlotHost>    slots_;
    std::vector<int32_t>     free_pages_;    // LIFO stack of free physical page ids
    std::vector<int32_t>     pt_host_;       // host mirror [num_slots][max_pages]
    std::vector<int32_t>     free_scratch_;  // LIFO stack of free scratch record ids
    NcSpecLeasePool          spec_pool_;
    NcSnapshotTier           snap_tier_;
    uint64_t                 bytes_per_rank_ = 0;
};

} // namespace magneto::nemochonk
