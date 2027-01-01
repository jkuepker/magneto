#pragma once

// models/nemochonk/src/nemochonk_vram_pools.hpp — [NC-W7] pure host bookkeeping behind the zero-loss VRAM overhaul (zero
// HIP headers, no I/O: every class is property-tested on the CPU):
//   1. `NcSpecLeasePool`: bounded pool of speculative GDP records leased per speculating sequence.
//   2. `NcSnapshotTier`: device LRU + host tier placement of the per-slot recurrent snapshots (exact F32 copies).
//   3. `nc_auto_kv_pages`: KV page budget of one rank.
//   4. `NcMtpDepthPlanner`: batch-wide MTP depth from decode concurrency + rolling acceptance.

#include "magneto/types.hpp"

#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace magneto::nemochonk {

// =========================================================================================================
// 1. Speculative record leases
// =========================================================================================================
// `leases * per_lease` record ids starting at `base`. A lease starts with `per_lease` records or not at all, so a verify step
// can never run out of records halfway. [R2] `extend` adds free records to a lease for one deeper verify, up to
// `max_per_slot`; they come out of the same pool, so deep verifies cost no VRAM but use up leases other slots could take.
// Accepting drafts swaps a leased id with the slot's committed id: ids migrate between slots and the pool, but the set
// {committed ids} + {leased ids} + {free ids} is invariant.
class NcSpecLeasePool {
public:
    void init(uint32_t num_slots, uint32_t leases, uint32_t per_lease, uint32_t base, uint32_t max_per_slot = 0) {
        per_lease_ = per_lease;
        leases_    = per_lease > 0u ? leases : 0u;
        stride_    = std::max(per_lease, per_lease > 0u ? std::min(max_per_slot, leases_ * per_lease) : 0u);
        held_.assign(num_slots, 0u);
        ids_.assign(size_t(num_slots) * stride_, -1);
        free_.clear();
        free_.reserve(size_t(leases_) * per_lease);
        for (uint32_t i = leases_ * per_lease; i-- > 0u;) free_.push_back(int32_t(base + i));
    }

    // Idempotent. False (and no change) when fewer than `per_lease` records are free.
    bool acquire(uint32_t slot) noexcept {
        if (slot >= held_.size() || per_lease_ == 0u) return false;
        if (held_[slot] != 0u) return true;
        if (free_.size() < per_lease_) return false;
        take(slot, per_lease_);
        return true;
    }

    // Grows a held lease towards `want` records as far as the free records allow; never shrinks it. Returns the records held.
    uint32_t extend(uint32_t slot, uint32_t want) noexcept {
        if (!held(slot)) return 0u;
        want = std::min(want, stride_);
        if (want > held_[slot]) take(slot, std::min<uint32_t>(want, held_[slot] + uint32_t(free_.size())));
        return held_[slot];
    }

    void release(uint32_t slot) noexcept {
        if (!held(slot)) return;
        for (uint32_t j = held_[slot]; j-- > 0u;) {
            free_.push_back(ids_[index(slot, j)]);   // capacity reserved in init()
            ids_[index(slot, j)] = -1;
        }
        held_[slot] = 0u;
    }

    bool     held(uint32_t slot) const noexcept { return slot < held_.size() && held_[slot] != 0u; }
    uint32_t held_records(uint32_t slot) const noexcept { return slot < held_.size() ? held_[slot] : 0u; }
    uint32_t max_per_slot() const noexcept { return stride_; }
    int32_t  record(uint32_t slot, uint32_t j) const noexcept {
        return j < held_records(slot) ? ids_[index(slot, j)] : -1;
    }
    // Makes leased record j the committed one; the old committed id takes its place in the lease.
    bool swap_committed(uint32_t slot, uint32_t j, uint32_t* committed) noexcept {
        if (j >= held_records(slot)) return false;
        const int32_t r      = ids_[index(slot, j)];
        ids_[index(slot, j)] = int32_t(*committed);
        *committed           = uint32_t(r);
        return true;
    }

    uint32_t leases() const noexcept { return leases_; }
    uint32_t free_leases() const noexcept { return per_lease_ > 0u ? uint32_t(free_.size()) / per_lease_ : 0u; }

private:
    size_t index(uint32_t slot, uint32_t j) const noexcept { return size_t(slot) * stride_ + j; }
    void   take(uint32_t slot, uint32_t until) noexcept {
        for (uint32_t j = held_[slot]; j < until; ++j) {
            ids_[index(slot, j)] = free_.back();
            free_.pop_back();
        }
        held_[slot] = until;
    }

    uint32_t              per_lease_ = 0;
    uint32_t              leases_    = 0;
    uint32_t              stride_    = 0;   // most records one slot can hold
    std::vector<uint32_t> held_;            // [slot] records held
    std::vector<int32_t>  ids_;             // [slot][stride]
    std::vector<int32_t>  free_;            // LIFO
};

// =========================================================================================================
// 2. Recurrent snapshot placement (one snapshot per slot)
// =========================================================================================================
enum class NcSnapCopy : uint8_t {
    CommittedToDevice,   // committed record  -> device entry
    DeviceToHost,        // device entry      -> host entry (eviction)
    DeviceToCommitted,   // device entry      -> committed record
    HostToCommitted,     // host entry        -> committed record
};

// The `dev_entries` most recently used snapshots stay on the device, older ones move to `host_entries`. The caller's
// `copy(NcSnapCopy, src, dst) -> Status` must run copies in call order (one in-order stream is enough: an evicted entry
// is overwritten only by a later copy), and must copy bytes verbatim. With dev + host >= slots an eviction always
// finds a host entry: the snapshotting slot gives up its own stale host entry first.
class NcSnapshotTier {
public:
    void init(uint32_t num_slots, uint32_t dev_entries, uint32_t host_entries) {
        loc_.assign(num_slots, Loc{});
        dev_owner_.assign(dev_entries, -1);
        dev_tick_.assign(dev_entries, 0u);
        host_free_.clear();
        host_free_.reserve(host_entries);
        for (uint32_t i = host_entries; i-- > 0u;) host_free_.push_back(int32_t(i));
        tick_ = evictions_ = host_restores_ = 0u;
    }

    template <class CopyFn>
    Status snapshot(uint32_t slot, uint32_t committed, CopyFn&& copy) {
        if (slot >= loc_.size() || dev_owner_.empty()) {
            return Status::Err(ErrorCode::Unsupported, "nemochonk snapshot tier: disabled");
        }
        int32_t entry = loc_[slot].dev;
        if (entry < 0) {
            drop(slot);   // stale host copy
            uint32_t lru = 0;
            for (uint32_t e = 0; e < dev_owner_.size() && entry < 0; ++e) {
                if (dev_owner_[e] < 0) entry = int32_t(e);
                else if (dev_tick_[e] < dev_tick_[lru]) lru = e;
            }
            if (entry < 0) {
                if (host_free_.empty()) return Status::Err(ErrorCode::Busy, "nemochonk snapshot tier: host tier full");
                const int32_t h = host_free_.back();
                if (Status s = copy(NcSnapCopy::DeviceToHost, lru, uint32_t(h)); !s.ok()) return s;
                host_free_.pop_back();
                loc_[size_t(dev_owner_[lru])] = Loc{-1, h};
                dev_owner_[lru]               = -1;
                entry                         = int32_t(lru);
                ++evictions_;
            }
        }
        if (Status s = copy(NcSnapCopy::CommittedToDevice, committed, uint32_t(entry)); !s.ok()) {
            drop(slot);
            return s;
        }
        loc_[slot]                = Loc{entry, -1};
        dev_owner_[size_t(entry)] = int32_t(slot);
        dev_tick_[size_t(entry)]  = ++tick_;
        return Status::Ok();
    }

    // Restoring never moves an entry: a host snapshot is uploaded straight into the committed record.
    template <class CopyFn>
    Status restore(uint32_t slot, uint32_t committed, CopyFn&& copy) {
        if (!has(slot)) return Status::Err(ErrorCode::InvalidArgument, "nemochonk snapshot tier: no snapshot");
        const Loc l = loc_[slot];
        if (l.dev >= 0) {
            dev_tick_[size_t(l.dev)] = ++tick_;
            return copy(NcSnapCopy::DeviceToCommitted, uint32_t(l.dev), committed);
        }
        ++host_restores_;
        return copy(NcSnapCopy::HostToCommitted, uint32_t(l.host), committed);
    }

    void drop(uint32_t slot) noexcept {
        if (slot >= loc_.size()) return;
        Loc& l = loc_[slot];
        if (l.dev >= 0) dev_owner_[size_t(l.dev)] = -1;
        if (l.host >= 0) host_free_.push_back(l.host);   // capacity reserved in init()
        l = Loc{};
    }

    bool     has(uint32_t slot) const noexcept { return on_device(slot) || on_host(slot); }
    bool     on_device(uint32_t slot) const noexcept { return slot < loc_.size() && loc_[slot].dev >= 0; }
    bool     on_host(uint32_t slot) const noexcept { return slot < loc_.size() && loc_[slot].host >= 0; }
    uint32_t free_host_entries() const noexcept { return uint32_t(host_free_.size()); }
    uint64_t evictions() const noexcept { return evictions_; }
    uint64_t host_restores() const noexcept { return host_restores_; }

private:
    struct Loc {
        int32_t dev  = -1;
        int32_t host = -1;
    };
    std::vector<Loc>      loc_;         // [slot]
    std::vector<int32_t>  dev_owner_;   // [entry] slot, -1 = free
    std::vector<uint64_t> dev_tick_;    // [entry] last use
    std::vector<int32_t>  host_free_;   // LIFO
    uint64_t              tick_ = 0, evictions_ = 0, host_restores_ = 0;
};

// =========================================================================================================
// 3. KV page budget
// =========================================================================================================
constexpr uint64_t nc_auto_kv_pages(uint64_t free_bytes, uint64_t non_kv_bytes, uint64_t reserve_bytes,
                                    uint64_t page_bytes, uint64_t max_useful_pages) noexcept {
    if (page_bytes == 0u) return max_useful_pages;
    const uint64_t need  = non_kv_bytes + reserve_bytes;
    const uint64_t avail = free_bytes > need ? free_bytes - need : 0u;
    return std::min(max_useful_pages, avail / page_bytes);
}

// =========================================================================================================
// 4. Batch-wide MTP depth
// =========================================================================================================
inline constexpr uint32_t kNcMaxSpecBatch = 4u;   // more decoding sequences than this: no speculation at all

// B = decoding sequences. B <= 1: `base_k`. B > kNcMaxSpecBatch: 0. In between: armature's acceptance-EMA rule. When the
// EMAs alone say 0, every `kProbePeriod`-th step still drafts one token, otherwise the EMAs could never recover.
class NcMtpDepthPlanner {
public:
    static constexpr uint32_t kProbePeriod = 64u;

    explicit NcMtpDepthPlanner(bool adaptive = true) noexcept : adaptive_(adaptive) {}

    bool adaptive() const noexcept { return adaptive_; }
    bool batch_allows_spec(uint32_t decoding) const noexcept { return !adaptive_ || decoding <= kNcMaxSpecBatch; }

    uint32_t plan(std::span<const float> emas, std::span<const uint8_t> decoding, uint32_t base_k) noexcept {
        if (!adaptive_ || base_k == 0u) return base_k;
        const uint32_t B = uint32_t(std::count_if(decoding.begin(), decoding.end(), [](uint8_t v) { return v != 0u; }));
        if (B <= 1u) return base_k;
        if (!batch_allows_spec(B)) return 0u;
        armature::cache::BatchedMtpConfig cfg;
        cfg.disable_above_batch = kNcMaxSpecBatch;
        const uint32_t k = armature::cache::choose_batched_mtp_k(emas, decoding, base_k, base_k, cfg);
        if (k > 0u) {
            gated_ = 0u;
            return k;
        }
        if (++gated_ < kProbePeriod) return 0u;
        gated_ = 0u;
        return 1u;
    }

private:
    bool     adaptive_ = true;
    uint32_t gated_    = 0;
};

} // namespace magneto::nemochonk
