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
//     record id = slot * records_per_slot + j,   j in [0, working_records)  working versions
//                                                j == working_records       snapshot (if enabled)
//     working_records = 1 + spec_rows (spec_rows = K <= 3 extra verify versions; 0 when spec is off).
//     gdn_state : [records][num_linear_layers][nv_local][128 k][128 v] F32   (30 MiB / record on TP=2)
//     gdn_conv  : [records][num_linear_layers][3][conv_channels_local] BF16   (0.70 MiB / record on TP=2)
//     ple_conv  : [records][num_ple_layers][9][hc * H] BF16                   (144 KiB / record)
//   Layer `i` of a kind is addressed by the kernels as `SlotStateView{base + i * layer_bytes, record_bytes}`,
//   so a whole record (all layers) is contiguous => snapshot / restore is ONE d2d copy per kind.
//
//   Paged BF16 KV for the `num_full_layers` GQA layers + `num_mtp_layers` MTP layers ("kv layers"):
//     k, v      : [kv_layer][num_pages][page_tokens][nkv_local][head_dim] BF16 (10 KiB/token/card + 1 KiB MTP)
//     page_table: I32 [num_slots][max_pages] (replicated, identical physical page ids on every rank)
//   QSA (replicated, per kv layer, per slot; record index = slot):
//     ik_groups : [slot][kv_layer][max_groups][128] BF16  (max_groups = max_model_len / 4)
//     ik_pending: [slot][kv_layer][4][128] BF16           (ring indexed pos % 4)
//
// Speculative verify (R = rows <= kQ4MaxVerifyRows = 4):
//   row 0 (the last committed-but-unprocessed token, always accepted) writes the CURRENT working record in
//   place; rows 1..R-1 write the other working records. `commit_verify(slot, kept)` re-points the current
//   record at row `kept - 1` (no copies). KV / ik_groups roll back by length truncation. The QSA pending ring is
//   NOT truncation-safe (a rejected row at position p overwrites ring entry p % 4, which may still hold a
//   committed position of the current group). Verify stashes EVERY row with pos % 4 != 3 into the ring (a row
//   is skipped only if a later row of the batch with the same pos % 4 overwrites it), so `begin_verify` backs
//   the ring up and, when new_len / 4 == old_len / 4 && old_len % 4 != 0, `commit_verify` + `repair_qsa_pending`
//   restore entries [0, old_len % 4) (the committed positions of the current group). R <= 4 guarantees that a
//   rejected row can never clobber the ring entry of an accepted row of the same verify step.
//
// Thread-safety: none (driven by the single engine / graph thread).

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"
#include "qwen4/constants.hpp"
#include "qwen4/ple_host.hpp"

#include "qwen4_kernels.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace magneto::qwen4 {

inline constexpr uint32_t kQ4MaxTpRanks      = 2;
inline constexpr uint32_t kQ4MaxVerifyRows   = 4;   // QSA pending-ring rollback invariant (see header)
inline constexpr uint32_t kQ4MaxSpecRows     = kQ4MaxVerifyRows - 1; // K <= 3 extra recurrent versions
inline constexpr uint32_t kQ4QsaPendingSlots = kQ4QsaCompress;      // ring entries per (slot, kv layer)

struct Qwen4StateConfig {
    // ---- topology / capacity ----
    uint32_t tp                 = 1;
    uint32_t num_slots          = 16;
    uint32_t max_model_len      = 65536;
    uint32_t page_tokens        = 256;
    uint32_t num_pages          = 0;              // > 0: explicit physical KV pages (per rank, all kv layers)
    uint64_t kv_budget_bytes    = 0;              // > 0 (and num_pages == 0): KV slab budget per rank
    uint64_t vram_reserve_bytes = 1ULL << 30;     // auto-size margin left free on every rank
    uint32_t spec_rows          = 0;              // K extra recurrent versions per slot (0 = spec off, <= 3)
    bool     enable_snapshots   = true;           // one snapshot record per slot (prefix cache / rollback)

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

    // Fills the geometry from the HF config for `tp` (capacity fields are left untouched).
    static Status from_model(const Qwen4Config& cfg, uint32_t tp, Qwen4StateConfig* inout);
    Status validate() const;

    uint32_t num_kv_layers() const noexcept { return num_full_layers + num_mtp_layers; }
    uint32_t max_pages_per_slot() const noexcept { return (max_model_len + page_tokens - 1u) / page_tokens; }
    uint32_t qsa_max_groups() const noexcept {
        return qsa_compress ? (max_model_len + qsa_compress - 1u) / qsa_compress : 0u;
    }
    uint32_t working_records() const noexcept { return 1u + spec_rows; }
    uint32_t records_per_slot() const noexcept { return working_records() + (enable_snapshots ? 1u : 0u); }
    uint32_t snapshot_record_j() const noexcept { return working_records(); }
    uint32_t total_records() const noexcept { return num_slots * records_per_slot(); }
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

    // KV bytes for one token row in one kv layer (K + V), one physical page across ALL kv layers.
    uint64_t kv_token_layer_bytes() const noexcept { return 2ull * nkv_local * head_dim * 2u; }
    uint64_t kv_page_layer_bytes() const noexcept { return uint64_t(page_tokens) * nkv_local * head_dim * 2u; }
    uint64_t kv_page_bytes_all_layers() const noexcept { return 2ull * kv_page_layer_bytes() * num_kv_layers(); }

    uint64_t qsa_groups_layer_bytes() const noexcept { return uint64_t(qsa_max_groups()) * qsa_head_dim * 2u; }
    uint64_t qsa_pending_layer_bytes() const noexcept { return uint64_t(kQ4QsaPendingSlots) * qsa_head_dim * 2u; }
};

// Exact per-rank VRAM footprint (bytes) + KV capacity. Identical on every rank.
struct Qwen4StateMetrics {
    uint32_t tp                     = 1;
    uint32_t num_slots              = 0;
    uint32_t records_per_slot       = 0;
    uint64_t gdn_state_bytes        = 0;
    uint64_t gdn_conv_bytes         = 0;
    uint64_t ple_conv_bytes         = 0;
    uint64_t kv_bytes               = 0;
    uint64_t page_table_bytes       = 0;
    uint64_t qsa_groups_bytes       = 0;
    uint64_t qsa_pending_bytes      = 0;   // live ring + verify backup + snapshot copies
    uint64_t total_bytes_per_rank   = 0;
    uint64_t recurrent_bytes_per_slot = 0; // gdn_state + gdn_conv + ple_conv over all records of a slot
    uint64_t kv_bytes_per_token     = 0;   // paged K+V over all kv layers (GQA + MTP)
    uint64_t qsa_bytes_per_token    = 0;   // amortized ik_groups bytes per token over all kv layers
    uint32_t page_tokens            = 0;
    uint32_t num_pages              = 0;
    uint32_t free_pages             = 0;
    uint64_t kv_capacity_tokens     = 0;
    uint32_t slots_active           = 0;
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
    // Global record index for working version j of `slot` / the slot's current committed record.
    int32_t record_index(uint32_t slot, uint32_t j) const noexcept {
        return int32_t(slot * cfg_.records_per_slot() + j);
    }
    // Record the next step reads (-1 when !state_valid) and writes (always the current working record).
    int32_t state_in_record(uint32_t slot) const noexcept;
    int32_t current_record(uint32_t slot) const noexcept;

    const PleContext& ple_context(uint32_t slot) const noexcept { return slots_[slot].ple; }

    // Non-verify step committed `new_len` tokens (prefill chunk / decode): recurrent state is now valid in the
    // current record, the PLE context advanced to `ple`.
    void commit_tokens(uint32_t slot, uint32_t new_len, const PleContext& ple) noexcept;

    // ---------------- speculative verify ----------------
    // Opens a verify window of `rows` (1..min(4, 1 + spec_rows)) starting at seq_len(slot). Writes the
    // per-row OUTPUT record ids into `out_row_records[0..rows)` (row 0 = current record, in place) and
    // backs up the QSA pending ring on every rank (stream-ordered d2d). Requires state_valid(slot).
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

    // ---------------- snapshots (one per slot) ----------------
    // Copies the current record (GDN S + GDN conv + PLE conv), the QSA pending ring, the PLE context and
    // seq_len into the slot's snapshot. Restore copies them back (KV pages beyond the snapshot length are kept
    // as capacity and overwritten later). Unsupported when `enable_snapshots == false`.
    Status snapshot_recurrent(uint32_t slot);
    Status restore_recurrent(uint32_t slot);
    bool   has_snapshot(uint32_t slot) const noexcept { return slots_[slot].snap_valid; }
    uint32_t snapshot_len(uint32_t slot) const noexcept { return slots_[slot].snap_len; }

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
        uint32_t   cur         = 0;     // current working record j
        PleContext ple;
        std::vector<int32_t> pages;     // physical page ids (capacity reserved at create)

        bool       verify_open = false;
        uint32_t   verify_rows = 0;
        uint32_t   verify_base = 0;
        std::array<uint32_t, kQ4MaxVerifyRows>   verify_j{};
        std::array<PleContext, kQ4MaxVerifyRows> verify_ple{};

        bool       snap_valid       = false;
        bool       snap_state_valid = false;
        uint32_t   snap_len         = 0;
        PleContext snap_ple;
    };

    Qwen4StatePool() = default;

    Status check_slot(uint32_t slot, const char* what) const;
    Status copy_record(uint32_t slot, uint32_t src_j, uint32_t dst_j);
    Status copy_qsa_pending(uint32_t slot, const DeviceBuffer RankBuffers::*src, const DeviceBuffer RankBuffers::*dst,
                            uint32_t first_entry, uint32_t num_entries);
    void   release_pages(SlotHost& s) noexcept;
    void   clear_slot(SlotHost& s) noexcept;

    Qwen4StateConfig        cfg_;
    std::vector<HipDevice*> devices_;
    std::vector<RankBuffers> ranks_;
    std::vector<SlotHost>   slots_;
    std::vector<int32_t>    free_pages_;  // LIFO stack of free physical page ids
    std::vector<int32_t>    pt_host_;     // host mirror of the page table [num_slots][max_pages]
    uint64_t                bytes_per_rank_ = 0;
};

} // namespace magneto::qwen4
