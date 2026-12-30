#pragma once

// models/qwen4/src/qwen4_state.hpp — Qwen4 per-slot / per-rank persistent state (Slice D1).
//
// Everything is allocated ONCE in `Qwen4StatePool::create()` (zero runtime allocations while serving).
// PURE C++20: zero HIP headers. All GPU state is `DeviceBuffer` / `DeviceView`; host <-> device traffic is
// explicit through each rank's `HipDevice::compute_stream()` (the same stream `Qwen4Graph` runs on, so pool
// copies are stream-ordered with the forward pass).
//
// Per rank r (TP=1: one rank; TP=2: two ranks with identical layouts and identical page ids):
//
//   Recurrent "records" (one record = the state of ONE sequence version across ALL layers of a kind):
//     record ids are contiguous 0 .. total_records-1: [0,S) committed (slot s starts on s), then `snap_dev_entries()` snapshot
//     records (an LRU over slots, default 4; MAGNETO_Q4_DEV_SNAP_LRU), then a flat shared pool of `actual_spec_scratch_records()` scratch records
//     (auto-sized when spec_rows > 0: up to 16 on TP=1, 24 on TP=2, enough for 1x15-draft verify or multi-slot verify).
//     gdn_state : [records][num_linear_layers][nv_local][128 k][128 v] F32   (30 MiB / record on TP=2)
//     gdn_conv  : [records][num_linear_layers][3][conv_channels_local] BF16   (0.70 MiB / record on TP=2)
//     ple_conv  : [records][num_ple_layers][9][hc * H] BF16                   (144 KiB / record)
//   Layer `i` of a kind is addressed by the kernels as `SlotStateView{base + i * layer_bytes, record_bytes}`,
//   so a whole record (all layers) is contiguous => snapshot / restore is ONE d2d copy per kind.
//
//   Paged BF16 KV for the `num_full_layers` GQA layers + `num_mtp_layers` MTP layers ("kv layers"):
//     k, v      : [kv_layer][num_pages][page_tokens][nkv_local][head_dim] BF16 (10 KiB/token/card + 1 KiB MTP)
//     page_table: I32 [num_slots][max_pages] (replicated, identical physical page ids on every rank)
//   Opt-in FP8 KV (`kv_fp8`, default off => the BF16 layout above, bit-identical): k, v become OCP E4M3 bytes
//     [kv_layer][num_pages][page_tokens][nkv_local][head_dim] U8 and each (page, token row, kv head) gets ONE F32
//     scale (K and V separately). Everything lives in the same per-rank `kv` buffer, data slabs first, then the scale
//     slabs (all 256 B aligned):
//       data   : K(l) at 2l * num_pages * kv_page_layer_bytes, V(l) at (2l + 1) * ...        (1 B / element)
//       scales : K(l) at 2L * data_slab + 2l * num_pages * kv_scale_page_layer_bytes, V(l) at ... + (2l + 1) * ...
//                F32 [num_pages][align256(page_tokens * nkv_local * 4) / 4]; entry (row * nkv_local + kvh) of page p
//     => ~1.97x the physical pages for the same VRAM budget (nkv_local = 1: 66,560 B vs 131,072 B per page / layer / K|V).
//   Opt-in symmetric INT8 KV (`kv_q8`, mutually exclusive with `kv_fp8`): byte-for-byte the SAME layout / sizes / prefix
//     export format as `kv_fp8` (1 B codes in [-127, 127] + F32 per-(page, row, kvh) scales); only the codec differs.
//   QSA (replicated, per kv layer, per slot; record index = slot):
//     ik_groups : [slot][kv_layer][max_groups][128] BF16  (max_groups = max_model_len / 4)
//     ik_pending: [slot][kv_layer][16][128] BF16          (ring indexed pos & 15)
//
// Speculative verify (R = rows <= kQ4MaxVerifyRows = 16):
//   row 0 (the last committed-but-unprocessed token, always accepted) writes the CURRENT committed record in
//   place; rows 1..R-1 take R - 1 records from the shared flat scratch pool. `commit_verify(slot, kept)` with
//   kept >= 2 SWAPS the committed record id with scratch record kept-2 and returns all R - 1 records to the
//   flat pool. KV / ik_groups roll back by length truncation. The QSA pending ring (16 entries, index pos & 15)
//   is NOT truncation-safe: a rejected row at position q overwrites ring entry q & 15, which may still hold a
//   committed position p = q - 16 of the current incomplete group. A window of <= 16 rows never aliases two
//   of its own rows, so accepted rows' entries are always intact. `begin_verify` backs the ring up and, when
//   new_len / 4 == old_len / 4 && old_len % 4 != 0, `repair_qsa_pending` restores [4*(old_len/4), old_len).
//
// Thread-safety: none (driven by the single engine / graph thread).

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"
#include "qwen4/constants.hpp"
#include "qwen4/ple_host.hpp"

#include "qwen4_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace magneto::qwen4 {

inline constexpr uint32_t kQ4MaxTpRanks      = 2;
inline constexpr uint32_t kQ4MaxVerifyRows   = 16;  // verify window <= 16 rows (K <= 15 drafts + the anchor row)
inline constexpr uint32_t kQ4MaxSpecRows     = kQ4MaxVerifyRows - 1; // K <= 15 extra recurrent versions
// QSA pending ring entries per (slot, kv layer), indexed pos & 15. MUST equal `kRing` in qwen4_gqa_qsa.hip.
inline constexpr uint32_t kQ4QsaPendingSlots = 4u * kQ4QsaCompress;
inline constexpr uint32_t kQ4DefaultDevSnapshots = 4u;   // device recurrent snapshot records (LRU)
static_assert(kQ4QsaPendingSlots >= kQ4MaxVerifyRows && (kQ4QsaPendingSlots & (kQ4QsaPendingSlots - 1u)) == 0u &&
                  kQ4QsaPendingSlots % kQ4QsaCompress == 0u,
              "pending ring must cover a verify window, be a power of two and hold whole compress groups");

struct Qwen4StateConfig {
    // ---- topology / capacity ----
    uint32_t tp                 = 1;
    uint32_t num_slots          = 16;
    uint32_t max_model_len      = 65536;
    uint32_t page_tokens        = 256;
    uint32_t num_pages          = 0;              // > 0: explicit physical KV pages (per rank, all kv layers)
    uint64_t kv_budget_bytes    = 0;              // > 0 (and num_pages == 0): KV slab budget per rank
    uint64_t vram_reserve_bytes = 1ULL << 30;     // auto-size margin left free on every rank
    uint32_t spec_rows             = 0;           // K extra recurrent versions per verifying slot (0 = spec off, <= 15)
    uint32_t spec_scratch_records  = 0;           // > 0: explicit flat scratch pool size; 0: auto-size (16 TP=1 / 24 TP=2)
    bool     enable_snapshots      = true;        // one snapshot record per slot (prefix cache / rollback)

    // ---- geometry (TP-local) ----
    uint32_t num_linear_layers  = 0;
    uint32_t gdn_nk_local       = 0;
    uint32_t gdn_nv_local       = 0;
    uint32_t gdn_head_dim       = kQ4GdnHeadDim;
    uint32_t num_ple_layers     = 0;
    uint32_t ple_channels       = 0;              // hc * H
    uint32_t num_full_layers    = 0;
    uint32_t num_mtp_layers     = 0;
    uint32_t nkv_local          = 0;
    uint32_t head_dim           = kQ4GqaHeadDim;
    bool     qsa_enabled        = false;
    uint32_t qsa_head_dim       = kQ4QsaHeadDim;
    uint32_t qsa_compress       = kQ4QsaCompress;
    int32_t  ple_eos            = kPadTokenId;    // PleContext pad / segment-reset token (248044)

    // ---- KV storage format (appended last: existing positional initializers stay valid) ----
    bool     kv_fp8             = false;          // OCP E4M3 K / V (1 B) + per-(page, row, kvh) F32 scales; false => BF16
    bool     kv_q8              = false;          // symmetric INT8 K / V (1 B, same layout + F32 scales as kv_fp8); excl. kv_fp8
    // Device snapshot records (LRU over slots; MAGNETO_Q4_DEV_SNAP_LRU). 0 = none, >= num_slots = one per slot.
    uint32_t dev_snapshots      = kQ4DefaultDevSnapshots;
    // Opt-in WHT-128 K8/V4 (`--kv-dtype wht-q4`, KVDtype::WHT_KQ8B16_VQ4B32; excl. kv_fp8 / kv_q8):
    // K = WHT-128 + INT8 b16 + FP16 scales (288 B/tok/kvh), V = INT4 b32 + FP16 scales (144 B/tok/kvh) => 432 B/tok/kvh (~2.37x vs BF16).
    bool     kv_wht_q4          = false;

    // True for both 1 B / element KV formats (kv_fp8 / kv_q8): they share the data + F32 scale slab layout.
    bool kv_is_1byte() const noexcept { return kv_fp8 || kv_q8; }

    // Fills the geometry from the HF config for `tp` (capacity fields are left untouched).
    static Status from_model(const Qwen4Config& cfg, uint32_t tp, Qwen4StateConfig* inout);
    Status validate() const;

    uint32_t num_kv_layers() const noexcept { return num_full_layers + num_mtp_layers; }
    uint32_t max_pages_per_slot() const noexcept { return (max_model_len + page_tokens - 1u) / page_tokens; }
    uint32_t qsa_max_groups() const noexcept {
        return qsa_compress ? (max_model_len + qsa_compress - 1u) / qsa_compress : 0u;
    }
    uint32_t working_records() const noexcept { return 1u + spec_rows; }   // max rows of one verify window
    // Flat shared verify scratch pool size: when `spec_rows == 0`, 0; otherwise auto-sized cleanly
    // (`16` records on 1x / `24` records on TP=2) or explicit `spec_scratch_records`.
    uint32_t actual_spec_scratch_records() const noexcept {
        if (spec_rows == 0u) return 0u;
        if (spec_scratch_records > 0u) return spec_scratch_records;
        const uint64_t want     = uint64_t(num_slots) * spec_rows;
        const uint32_t auto_cap = (tp == 1u) ? 16u : 24u;
        return std::max<uint32_t>(spec_rows, uint32_t(std::min<uint64_t>(want, auto_cap)));
    }
    uint32_t spec_pool_slots() const noexcept {
        const uint32_t sr = actual_spec_scratch_records();
        return sr > 0u ? std::min<uint32_t>(num_slots, sr) : 0u;
    }
    // Record id layout (contiguous 0 .. total_records - 1):
    //   [0, S)                      committed records (slot s starts on record s; ids are permuted by verify commits)
    //   [S, scratch_base)           `snap_dev_entries()` snapshot records, an LRU over slots (Qwen4SnapshotLru)
    //   [scratch_base, total)       flat shared scratch records
    uint32_t snap_dev_entries() const noexcept {
        return enable_snapshots ? std::min<uint32_t>(dev_snapshots, num_slots) : 0u;
    }
    uint32_t snapshot_entry_record(uint32_t entry) const noexcept { return num_slots + entry; }
    uint32_t scratch_base() const noexcept { return num_slots + snap_dev_entries(); }
    uint32_t total_records() const noexcept { return scratch_base() + actual_spec_scratch_records(); }
    uint32_t gdn_conv_channels() const noexcept { return (2u * gdn_nk_local + gdn_nv_local) * gdn_head_dim; }

    // Per-layer record sizes (256 B rounded) and full-record sizes (all layers of the kind).
    uint64_t gdn_state_layer_bytes() const noexcept {
        return q4_align256(uint64_t(gdn_nv_local) * gdn_head_dim * gdn_head_dim * 4u);
    }
    uint64_t gdn_conv_layer_bytes() const noexcept {
        return q4_align256(uint64_t(kQ4GdnConvHistory) * gdn_conv_channels() * 2u);
    }
    uint64_t ple_conv_layer_bytes() const noexcept {
        return q4_align256(uint64_t(kQ4PleConvHistory) * ple_channels * 2u);
    }
    uint64_t gdn_state_record_bytes() const noexcept { return gdn_state_layer_bytes() * num_linear_layers; }
    uint64_t gdn_conv_record_bytes() const noexcept { return gdn_conv_layer_bytes() * num_linear_layers; }
    uint64_t ple_conv_record_bytes() const noexcept { return ple_conv_layer_bytes() * num_ple_layers; }

    // KV bytes for one token row in one kv layer, and per physical page across ALL kv layers.
    //   - BF16     : K = 512 B, V = 512 B -> 1024 B/tok/kvh (scales = 0)
    //   - FP8 / Q8 : K = 256 B + 4 B, V = 256 B + 4 B -> 520 B/tok/kvh (~1.97x vs BF16)
    //   - WHT-Q4   : K = 256 B + 32 B (16 F16), V = 128 B + 16 B (8 F16) -> 432 B/tok/kvh (~2.37x vs BF16, ~1.20x vs Q8/FP8)
    // `kv_page_layer_bytes` = K data page stride, `kv_v_page_layer_bytes` = V data page stride,
    // `kv_scale_page_layer_bytes` = K scale page stride, `kv_v_scale_page_layer_bytes` = V scale page stride.
    uint32_t kv_elem_bytes() const noexcept { return (kv_is_1byte() || kv_wht_q4) ? 1u : 2u; }
    uint64_t kv_token_layer_bytes() const noexcept {
        if (kv_wht_q4) {
            return uint64_t(nkv_local) *
                   (uint64_t(head_dim) + uint64_t(head_dim / 2u) + uint64_t(head_dim / 16u) * 2u +
                    uint64_t(head_dim / 32u) * 2u);
        }
        return 2ull * nkv_local * head_dim * kv_elem_bytes() + (kv_is_1byte() ? 2ull * nkv_local * 4u : 0ull);
    }
    uint64_t kv_page_layer_bytes() const noexcept {
        return uint64_t(page_tokens) * nkv_local * head_dim * kv_elem_bytes();
    }
    uint64_t kv_v_page_layer_bytes() const noexcept {
        return kv_wht_q4 ? uint64_t(page_tokens) * nkv_local * (head_dim / 2u) : kv_page_layer_bytes();
    }
    uint64_t kv_scale_page_layer_bytes() const noexcept {
        if (kv_wht_q4) return q4_align256(uint64_t(page_tokens) * nkv_local * (head_dim / 16u) * 2u);
        return kv_is_1byte() ? q4_align256(uint64_t(page_tokens) * nkv_local * 4u) : 0ull;
    }
    uint64_t kv_v_scale_page_layer_bytes() const noexcept {
        if (kv_wht_q4) return q4_align256(uint64_t(page_tokens) * nkv_local * (head_dim / 32u) * 2u);
        return kv_scale_page_layer_bytes();
    }
    uint64_t kv_page_bytes_all_layers() const noexcept {
        return (kv_page_layer_bytes() + kv_v_page_layer_bytes() + kv_scale_page_layer_bytes() +
                kv_v_scale_page_layer_bytes()) *
               num_kv_layers();
    }

    uint64_t qsa_groups_layer_bytes() const noexcept { return uint64_t(qsa_max_groups()) * qsa_head_dim * 2u; }
    uint64_t qsa_pending_layer_bytes() const noexcept { return uint64_t(kQ4QsaPendingSlots) * qsa_head_dim * 2u; }
};

// Exact per-rank VRAM footprint (bytes) + KV capacity. Identical on every rank.
struct Qwen4StateMetrics {
    uint32_t tp                     = 1;
    uint32_t num_slots              = 0;
    uint32_t total_records          = 0;   // committed + snapshot + shared verify scratch
    uint32_t spec_pool_slots        = 0;   // max slots that may concurrently hold >= 1 scratch record
    uint32_t spec_rows              = 0;
    uint32_t verify_lanes_free      = 0;   // alias of spec_scratch_free (remaining flat scratch records)
    uint32_t spec_scratch_records   = 0;
    uint32_t spec_scratch_free      = 0;
    uint64_t gdn_state_bytes        = 0;
    uint64_t gdn_conv_bytes         = 0;
    uint64_t ple_conv_bytes         = 0;
    uint64_t kv_bytes               = 0;
    uint64_t page_table_bytes       = 0;
    uint64_t qsa_groups_bytes       = 0;
    uint64_t qsa_pending_bytes      = 0;   // live ring + verify backup + snapshot copies
    uint64_t total_bytes_per_rank   = 0;
    uint64_t recurrent_bytes_per_slot = 0; // (gdn_state + gdn_conv + ple_conv over ALL records) / num_slots
    uint64_t kv_bytes_per_token     = 0;   // paged K+V over all kv layers (GQA + MTP)
    uint64_t qsa_bytes_per_token    = 0;   // amortized ik_groups bytes per token over all kv layers
    uint32_t page_tokens            = 0;
    uint32_t num_pages              = 0;
    uint32_t free_pages             = 0;
    uint64_t kv_capacity_tokens     = 0;
    uint32_t slots_active           = 0;
    uint32_t snap_dev_entries       = 0;   // device snapshot records
    uint64_t snap_evictions         = 0;   // snapshots dropped to make room for another slot's
};

// MAGNETO_Q4_DEV_SNAP_LRU: a plain decimal entry count; unset / anything else keeps `fallback`.
uint32_t qwen4_dev_snapshots_from_env(const char* value, uint32_t fallback) noexcept;

// Host bookkeeping of the device snapshot records: which slot owns which of the `entries` records, in LRU order.
// Holds no payload. A pinned owner is never evicted.
class Qwen4SnapshotLru {
public:
    void init(uint32_t num_slots, uint32_t entries);

    // The slot's entry (-1 = it holds none).
    int32_t entry_of(uint32_t slot) const noexcept { return entry_of_[slot]; }
    // The entry `slot` writes its snapshot into: its own, else a free one, else the least recently used unpinned
    // one (whose owner is returned in `*evicted`, -1 = nobody lost a snapshot). Marks it most recently used.
    // -1 when there is no entry or every entry is pinned by another slot.
    int32_t acquire(uint32_t slot, int32_t* evicted) noexcept;
    void    touch(uint32_t slot) noexcept;    // marks the slot's entry most recently used
    void    release(uint32_t slot) noexcept;  // frees the slot's entry and its pin
    bool    pin(uint32_t slot) noexcept;      // false when the slot holds no entry
    void    unpin(uint32_t slot) noexcept;
    bool    pinned(uint32_t slot) const noexcept;
    uint64_t evictions() const noexcept { return evictions_; }

private:
    struct Entry {
        int32_t  owner  = -1;
        uint64_t used   = 0;
        bool     pinned = false;
    };
    std::vector<Entry>   entries_;
    std::vector<int32_t> entry_of_;
    uint64_t             clock_     = 0;
    uint64_t             evictions_ = 0;
};

class Qwen4StatePool {
public:
    ~Qwen4StatePool();
    Qwen4StatePool(const Qwen4StatePool&) = delete;
    Qwen4StatePool& operator=(const Qwen4StatePool&) = delete;

    // `devices.size()` must equal `cfg.tp`; device r hosts rank r. Allocates and zero-fills everything.
    static Status create(const Qwen4StateConfig& cfg, std::span<HipDevice* const> devices,
                         std::unique_ptr<Qwen4StatePool>* out);

    const Qwen4StateConfig& config() const noexcept { return cfg_; }
    uint32_t                tp() const noexcept { return cfg_.tp; }
    uint32_t                num_slots() const noexcept { return cfg_.num_slots; }
    HipDevice&              device(uint32_t rank) const noexcept { return *devices_[rank]; }

    // ---------------- slot lifecycle ----------------
    Status   allocate_slot(uint32_t slot);         // marks `slot` active + fresh (InvalidArgument if busy)
    Status   acquire_any_slot(uint32_t* out_slot); // lowest free slot (Busy if none)
    void     free_slot(uint32_t slot) noexcept;    // releases pages, deactivates
    Status   reset_slot(uint32_t slot);            // keeps the slot active, drops all state (len 0)
    bool     slot_active(uint32_t slot) const noexcept;
    uint32_t seq_len(uint32_t slot) const noexcept;
    // false => no recurrent history yet (the kernels get record -1 = zero state).
    bool     state_valid(uint32_t slot) const noexcept;

    // ---------------- KV pages ----------------
    // Grows the slot's page list to cover `target_len` tokens and uploads the new page-table entries to
    // every rank (synchronous; call only while the ranks' streams are idle, i.e. between forward steps).
    Status   ensure_capacity(uint32_t slot, uint32_t target_len);
    uint32_t free_pages() const noexcept { return uint32_t(free_pages_.size()); }

    // ---------------- recurrent records ----------------
    // Max slots that may hold an open multi-row (rows >= 2) verify window at once (1+ scratch records available).
    uint32_t max_verify_slots() const noexcept { return cfg_.spec_pool_slots(); }
    uint32_t free_scratch_records() const noexcept { return uint32_t(free_scratch_.size()); }
    uint32_t total_scratch_records() const noexcept { return cfg_.actual_spec_scratch_records(); }
    // Record the next step reads (-1 when !state_valid) and writes (always the current working record).
    int32_t state_in_record(uint32_t slot) const noexcept;
    int32_t current_record(uint32_t slot) const noexcept;

    const PleContext& ple_context(uint32_t slot) const noexcept { return slots_[slot].ple; }

    // Non-verify step committed `new_len` tokens (prefill chunk / decode): recurrent state is now valid in the
    // current record, the PLE context advanced to `ple`.
    void commit_tokens(uint32_t slot, uint32_t new_len, const PleContext& ple) noexcept;

    // ---------------- speculative verify ----------------
    // Opens a verify window of `rows` (1..min(16, 1 + spec_rows)) starting at seq_len(slot). Writes the
    // per-row OUTPUT record ids into `out_row_records[0..rows)` (row 0 = current record, in place; rows 1.. =
    // scratch records taken from the flat shared pool when rows >= 2) and backs up the QSA pending ring on
    // every rank (stream-ordered d2d). Requires state_valid(slot). Busy if fewer than `rows - 1` scratch records are free.
    Status begin_verify(uint32_t slot, uint32_t rows, std::span<int32_t> out_row_records);
    // Post-row PLE contexts recorded by the graph for the open window (row r = context after row r).
    void   set_verify_ple(uint32_t slot, uint32_t row, const PleContext& ctx) noexcept;
    bool   verify_open(uint32_t slot) const noexcept { return slots_[slot].verify_open; }
    uint32_t verify_rows(uint32_t slot) const noexcept { return slots_[slot].verify_rows; }
    // Keeps rows [0, rows_kept) (accepted drafts + the always-valid row 0): re-points the current record,
    // sets seq_len = base + rows_kept, restores the PLE context, repairs the QSA pending ring.
    Status commit_verify(uint32_t slot, uint32_t rows_kept);

    // Generic QSA pending-ring protection for ANY speculative write (verify rows, MTP draft chains):
    // back up before the speculative step, repair after deciding the committed length.
    Status backup_qsa_pending(uint32_t slot);
    Status repair_qsa_pending(uint32_t slot, uint32_t old_len, uint32_t new_len);

    // ---------------- snapshots (one per slot, `snap_dev_entries()` of them resident) ----------------
    // Copies the current record (GDN S + GDN conv + PLE conv), the QSA pending ring, the PLE context and
    // seq_len into the slot's snapshot. Restore copies them back (KV pages beyond the snapshot length are kept
    // as capacity and overwritten later). Unsupported when there is no device snapshot record. The records are a
    // bounded LRU: a snapshot may evict another slot's (its has_snapshot() turns false); it is never approximated.
    // `pin_snapshot` protects a slot's snapshot until unpin / reset / free; Busy when every record is pinned.
    Status snapshot_recurrent(uint32_t slot);
    Status restore_recurrent(uint32_t slot);
    bool   has_snapshot(uint32_t slot) const noexcept { return slots_[slot].snap_valid; }
    Status pin_snapshot(uint32_t slot);
    void   unpin_snapshot(uint32_t slot) noexcept;
    uint32_t snapshot_len(uint32_t slot) const noexcept { return slots_[slot].snap_len; }

    // ---------------- prefix cache export / import (per-rank, pinned staging) ----------------
    // Exact payload bytes exported for `token_count` committed tokens on one TP rank.
    uint64_t prefix_rank_bytes(uint32_t token_count) const noexcept;
    // Appends the committed recurrent records, KV pages, QSA groups, and QSA pending ring for `slot`
    // on `rank` into `out` via `stage`. Zero `host_ptr` derefs on device buffers.
    Status   export_slot_prefix_append(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                       std::vector<uint8_t>* out) const;
    // Clears `out` and delegates to `export_slot_prefix_append`.
    Status   export_slot_prefix(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                std::vector<uint8_t>* out) const;
    // Uploads a prefix snapshot produced by `export_slot_prefix` into `slot` on `rank`, committing
    // `token_count` tokens and `ple` (requires `ensure_capacity(slot, token_count)` beforehand).
    Status   import_slot_prefix(uint32_t slot, uint32_t rank, uint32_t token_count, const PleContext& ple,
                                const PinnedBuffer& stage, std::span<const uint8_t> bytes);

    // ---------------- QSA helpers ----------------
    // Complete compressed groups for a context of `len` tokens, and whether the sparse path is exact-dense.
    uint32_t qsa_valid_groups(uint32_t len) const noexcept { return cfg_.qsa_compress ? len / cfg_.qsa_compress : 0u; }
    static bool qsa_exact_dense(uint32_t len) noexcept { return len <= kQ4QsaMaxSelected; }

    // ---------------- kernel views (rank r) ----------------
    SlotStateView gdn_state(uint32_t rank, uint32_t linear_ordinal) const noexcept;
    SlotStateView gdn_conv(uint32_t rank, uint32_t linear_ordinal) const noexcept;
    SlotStateView ple_conv(uint32_t rank, uint32_t ple_ordinal) const noexcept;
    PagedKvView   kv(uint32_t rank, uint32_t kv_layer) const noexcept;
    QsaBuffers    qsa(uint32_t rank, uint32_t kv_layer) const noexcept;
    DeviceView    page_table(uint32_t rank) const noexcept { return ranks_[rank].page_table.view(); }

    Qwen4StateMetrics metrics() const noexcept;

private:
    struct RankBuffers {
        DeviceBuffer gdn_state;
        DeviceBuffer gdn_conv;
        DeviceBuffer ple_conv;
        DeviceBuffer kv;
        DeviceBuffer page_table;
        DeviceBuffer qsa_groups;
        DeviceBuffer qsa_pending;
        DeviceBuffer qsa_pending_backup;
        DeviceBuffer qsa_pending_snap;
    };
    struct SlotHost {
        bool       active      = false;
        bool       state_valid = false;
        uint32_t   seq_len     = 0;
        uint32_t   cur         = 0;     // current committed record id (permuted by verify commits; init = slot)
        PleContext ple;
        std::vector<int32_t> pages;     // physical page ids (capacity reserved at create)

        bool       verify_open       = false;
        uint32_t   verify_rows       = 0;
        uint32_t   verify_base       = 0;
        uint32_t   verify_rec_count  = 0; // scratch records borrowed from free_scratch_ (rows - 1)
        std::array<int32_t, kQ4MaxSpecRows> verify_recs{};
        std::array<PleContext, kQ4MaxVerifyRows> verify_ple{};

        bool       snap_valid       = false;
        bool       snap_state_valid = false;
        uint32_t   snap_len         = 0;
        PleContext snap_ple;
    };

    Qwen4StatePool() = default;

    Status check_slot(uint32_t slot, const char* what) const;
    Status copy_record(uint32_t src_rec, uint32_t dst_rec);
    void   release_lane(SlotHost& s) noexcept;
    Status copy_qsa_pending(uint32_t slot, const DeviceBuffer RankBuffers::*src, const DeviceBuffer RankBuffers::*dst,
                            uint32_t first_entry, uint32_t num_entries);
    void   release_pages(SlotHost& s) noexcept;
    void   clear_slot(SlotHost& s) noexcept;
    void   drop_snapshot(uint32_t slot) noexcept;

    Qwen4StateConfig        cfg_;
    std::vector<HipDevice*> devices_;
    std::vector<RankBuffers> ranks_;
    std::vector<SlotHost>   slots_;
    Qwen4SnapshotLru        snap_lru_;
    std::vector<int32_t>    free_pages_;   // LIFO stack of free physical page ids
    std::vector<int32_t>    pt_host_;      // host mirror of the page table [num_slots][max_pages]
    std::vector<int32_t>    free_scratch_; // LIFO stack of free shared verify scratch record ids
    uint64_t                bytes_per_rank_ = 0;
};

} // namespace magneto::qwen4
