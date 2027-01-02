// models/nemochonk/src/nemochonk_state.cpp — NemoChonkStatePool. See nemochonk_state.hpp for the layout contract.
// Pure C++20 host TU: zero HIP headers.

#include "nemochonk_state.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <utility>

namespace magneto::nemochonk {

namespace {

Status bad(const std::string& what) { return Status::Err(ErrorCode::InvalidArgument, "nemochonk_state: " + what); }

Status alloc_zeroed(HipDevice& dev, uint64_t bytes, DeviceBuffer* out) {
    out->reset();
    if (bytes == 0) return Status::Ok();
    if (Status s = dev.alloc_device(bytes, out); !s.ok()) return s;
    return dev.compute_stream().memset_async(out->view(), 0u, bytes);
}

} // namespace

// ============================================================================
// NemoChonkStateConfig
// ============================================================================
Status NemoChonkStateConfig::validate() const {
    if (tp != 1u && tp != 2u) return bad("tp must be 1 or 2");
    if (num_slots == 0u || num_slots > 65535u) return bad("num_slots must be in [1, 65535]");
    if (max_model_len == 0u) return bad("max_model_len must be > 0");
    if (page_tokens == 0u) return bad("page_tokens must be > 0");
    if (num_gdp_layers > 0u) {
        if (gdp_heads_local == 0u) return bad("gdp_heads_local must be > 0");
        if (gdp_conv_channels == 0u) return bad("gdp_conv_channels must be > 0");
        if (gdp_conv_kernel < 2u) return bad("gdp_conv_kernel must be >= 2");
    }
    if (num_dsa_layers > 0u) {
        if (dsa_kv_heads == 0u || dsa_head_dim == 0u || index_head_dim == 0u) return bad("DSA geometry invalid");
    }
    return Status::Ok();
}

// ============================================================================
// Creation
// ============================================================================
NemoChonkStatePool::~NemoChonkStatePool() = default;

Status NemoChonkStatePool::create(const NemoChonkStateConfig& cfg, std::span<HipDevice* const> devices,
                                  std::unique_ptr<NemoChonkStatePool>* out, std::span<PinnedBuffer> host_snap) {
    if (out == nullptr) return bad("create: null out");
    out->reset();
    if (Status s = cfg.validate(); !s.ok()) return s;
    if (devices.size() != cfg.tp) return bad("devices.size() must equal tp");
    for (HipDevice* d : devices) {
        if (d == nullptr) return bad("null device");
    }
    if (!host_snap.empty() && host_snap.size() != cfg.tp) return bad("host_snap needs one buffer per rank");

    std::unique_ptr<NemoChonkStatePool> p(new NemoChonkStatePool());
    p->cfg_ = cfg;
    p->devices_.assign(devices.begin(), devices.end());

    const uint64_t R         = cfg.total_records();
    const uint64_t S         = cfg.num_slots;
    const uint64_t max_pages = cfg.max_pages_per_slot();

    const uint64_t st_bytes   = R * cfg.gdp_state_record_bytes();
    const uint64_t cv_bytes   = R * cfg.gdp_conv_record_bytes();
    const uint64_t pt_bytes   = nc_align256(S * max_pages * 4u);
    const uint64_t non_kv     = cfg.non_kv_bytes();
    const uint64_t page_all   = cfg.page_bytes_all_layers();
    const uint64_t full_need  = S * max_pages;

    uint64_t num_pages = cfg.num_pages;
    if (num_pages == 0u) {
        if (page_all == 0u) {
            num_pages = full_need;
        } else if (cfg.kv_budget_bytes > 0u) {
            num_pages = std::min<uint64_t>(full_need, cfg.kv_budget_bytes / page_all);
        } else {
            uint64_t best = full_need;
            for (HipDevice* d : devices) {
                HipMemInfo mi;
                if (Status s = d->mem_info(&mi); !s.ok()) return s;
                best = nc_auto_kv_pages(mi.free_bytes, non_kv, cfg.vram_reserve_bytes, page_all, best);
            }
            num_pages = best;
        }
    }
    if (num_pages == 0u) return Status::Err(ErrorCode::OutOfMemory, "nemochonk_state: no VRAM left for a KV page");
    if (num_pages > uint64_t(INT32_MAX)) return bad("num_pages too large");
    p->cfg_.num_pages = uint32_t(num_pages);

    const uint64_t kv_bytes = num_pages * page_all;
    p->bytes_per_rank_      = non_kv + kv_bytes;

    p->ranks_.resize(cfg.tp);
    for (uint32_t r = 0; r < cfg.tp; ++r) {
        HipDevice&   dev = *devices[r];
        RankBuffers& rb  = p->ranks_[r];
        if (Status s = dev.set_current(); !s.ok()) return s;
        if (Status s = alloc_zeroed(dev, st_bytes, &rb.gdp_state); !s.ok()) return s;
        if (Status s = alloc_zeroed(dev, cv_bytes, &rb.gdp_conv); !s.ok()) return s;
        if (Status s = alloc_zeroed(dev, kv_bytes, &rb.kv); !s.ok()) return s;
        if (Status s = alloc_zeroed(dev, pt_bytes, &rb.page_table); !s.ok()) return s;
        if (const uint64_t hb = cfg.snap_host_bytes(); hb > 0u) {
            if (!host_snap.empty()) {
                if (host_snap[r].size() < hb) return bad("host_snap buffer too small");
                rb.snap_host = std::move(host_snap[r]);
            } else {
                // Not the device's staging pool: a long-lived slab there would starve the loaders / prefix cache.
                if (Status s = PinnedPool::create(hb, &rb.snap_pool); !s.ok()) return s;
                if (Status s = rb.snap_pool->alloc(hb, &rb.snap_host); !s.ok()) return s;
            }
        }
        if (Status s = dev.compute_stream().synchronize(); !s.ok()) return s;
    }

    p->spec_pool_.init(cfg.num_slots, cfg.spec_leases(), cfg.spec_records_per_slot, cfg.spec_base(),
                       cfg.spec_records_limit());
    p->snap_tier_.init(cfg.num_slots, cfg.snap_dev_entries(), cfg.snap_host_entries());
    p->slots_.resize(cfg.num_slots);
    for (uint32_t i = 0; i < cfg.num_slots; ++i) {
        p->slots_[i].pages.reserve(max_pages);
        p->slots_[i].cur = i;
        p->clear_slot(i);
    }
    p->free_scratch_.reserve(cfg.scratch_records);
    for (uint32_t i = cfg.scratch_records; i-- > 0;) p->free_scratch_.push_back(int32_t(cfg.scratch_base() + i));
    p->free_pages_.reserve(num_pages);
    for (uint64_t i = num_pages; i-- > 0;) p->free_pages_.push_back(int32_t(i));
    p->pt_host_.assign(S * max_pages, 0);

    *out = std::move(p);
    return Status::Ok();
}

// ============================================================================
// Slot lifecycle
// ============================================================================
Status NemoChonkStatePool::check_slot(uint32_t slot, const char* what) const {
    if (slot >= cfg_.num_slots) return bad(std::string(what) + ": slot out of range");
    if (!slots_[slot].active) return bad(std::string(what) + ": slot not allocated");
    return Status::Ok();
}

void NemoChonkStatePool::release_pages(SlotHost& s) noexcept {
    for (auto it = s.pages.rbegin(); it != s.pages.rend(); ++it) free_pages_.push_back(*it);
    s.pages.clear();
}

void NemoChonkStatePool::release_ckpt(SlotHost& s) noexcept {
    if (s.ckpt_rec >= 0) free_scratch_.push_back(s.ckpt_rec);  // capacity reserved at create
    s.ckpt_rec   = -1;
    s.ckpt_len   = 0;
    s.ckpt_valid = false;
}

void NemoChonkStatePool::clear_slot(uint32_t slot) noexcept {
    SlotHost& s = slots_[slot];
    release_ckpt(s);
    spec_pool_.release(slot);
    snap_tier_.drop(slot);
    s.state_valid      = false;
    s.seq_len          = 0;
    s.snap_valid       = false;
    s.snap_state_valid = false;
    s.snap_len         = 0;
}

Status NemoChonkStatePool::allocate_slot(uint32_t slot) {
    if (slot >= cfg_.num_slots) return bad("allocate_slot: slot out of range");
    SlotHost& s = slots_[slot];
    if (s.active) return Status::Err(ErrorCode::Busy, "nemochonk_state: slot already allocated");
    release_pages(s);
    clear_slot(slot);
    s.active = true;
    return Status::Ok();
}

Status NemoChonkStatePool::acquire_any_slot(uint32_t* out_slot) {
    if (out_slot == nullptr) return bad("acquire_any_slot: null out");
    for (uint32_t i = 0; i < cfg_.num_slots; ++i) {
        if (!slots_[i].active) {
            *out_slot = i;
            return allocate_slot(i);
        }
    }
    return Status::Err(ErrorCode::Busy, "nemochonk_state: no free slot");
}

void NemoChonkStatePool::free_slot(uint32_t slot) noexcept {
    if (slot >= cfg_.num_slots) return;
    SlotHost& s = slots_[slot];
    release_pages(s);
    clear_slot(slot);
    s.active = false;
}

Status NemoChonkStatePool::reset_slot(uint32_t slot) {
    if (Status st = check_slot(slot, "reset_slot"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    release_pages(s);
    clear_slot(slot);
    return Status::Ok();
}

bool NemoChonkStatePool::slot_active(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].active;
}

uint32_t NemoChonkStatePool::seq_len(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots ? slots_[slot].seq_len : 0u;
}

bool NemoChonkStatePool::state_valid(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].state_valid;
}

uint32_t NemoChonkStatePool::active_slots() const noexcept {
    uint32_t n = 0;
    for (const SlotHost& s : slots_) n += s.active ? 1u : 0u;
    return n;
}

// ============================================================================
// KV pages
// ============================================================================
Status NemoChonkStatePool::ensure_capacity(uint32_t slot, uint32_t target_len) {
    if (Status st = check_slot(slot, "ensure_capacity"); !st.ok()) return st;
    if (target_len > cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "nemochonk_state: target_len exceeds max_model_len");
    }
    SlotHost&      s    = slots_[slot];
    const uint32_t need = (target_len + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    const uint32_t have = uint32_t(s.pages.size());
    if (need <= have) return Status::Ok();
    if (need - have > free_pages_.size()) return Status::Err(ErrorCode::OutOfMemory, "nemochonk_state: out of KV pages");
    const uint64_t row = uint64_t(slot) * cfg_.max_pages_per_slot();
    for (uint32_t i = have; i < need; ++i) {
        const int32_t pid = free_pages_.back();
        free_pages_.pop_back();
        s.pages.push_back(pid);
        pt_host_[row + i] = pid;
    }
    const uint64_t off   = (row + have) * 4u;
    const uint64_t bytes = uint64_t(need - have) * 4u;
    const auto     upload_all_ranks = [&]() -> Status {
        for (uint32_t r = 0; r < cfg_.tp; ++r) {
            if (Status st = devices_[r]->set_current(); !st.ok()) return st;
            const DeviceView dst = ranks_[r].page_table.view(off, bytes);
            if (Status st = devices_[r]->compute_stream().upload_sync(&pt_host_[row + have], dst, bytes); !st.ok()) {
                return st;
            }
        }
        return Status::Ok();
    };
    Status up = upload_all_ranks();
    if (!up.ok()) {
        // Some rank never got the new entries: unmap the pages again (same free-list order) so that a retry re-uploads
        // instead of seeing `need <= have` and running on a stale device page table.
        for (uint32_t i = need; i-- > have;) {
            free_pages_.push_back(s.pages.back());
            s.pages.pop_back();
            pt_host_[row + i] = 0;
        }
    }
    return up;
}

// ============================================================================
// Records
// ============================================================================
int32_t NemoChonkStatePool::state_in_record(uint32_t slot) const noexcept {
    const SlotHost& s = slots_[slot];
    return s.state_valid ? int32_t(s.cur) : -1;
}

int32_t NemoChonkStatePool::current_record(uint32_t slot) const noexcept { return int32_t(slots_[slot].cur); }

void NemoChonkStatePool::commit_tokens(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= cfg_.num_slots) return;
    SlotHost& s   = slots_[slot];
    s.seq_len     = new_len;
    s.state_valid = s.state_valid || new_len > 0u;
    spec_pool_.release(slot);
}

bool NemoChonkStatePool::acquire_spec(uint32_t slot) noexcept {
    return slot_active(slot) && spec_pool_.acquire(slot);
}

int32_t NemoChonkStatePool::spec_record(uint32_t slot, uint32_t j) const noexcept {
    return spec_pool_.record(slot, j);
}

void NemoChonkStatePool::accept_spec(uint32_t slot, uint32_t new_len, uint32_t rows) noexcept {
    if (slot >= cfg_.num_slots || rows == 0u) return;
    SlotHost& s = slots_[slot];
    if (rows >= 2u) (void)spec_pool_.swap_committed(slot, rows - 2u, &s.cur);
    s.seq_len     = new_len;
    s.state_valid = true;
    // Later forwards are queued behind the verify on the same stream: the records can be reused right away.
    spec_pool_.release(slot);
}

void NemoChonkStatePool::truncate(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= cfg_.num_slots) return;
    SlotHost& s = slots_[slot];
    if (new_len < s.seq_len) s.seq_len = new_len;
}

Status NemoChonkStatePool::copy_record(uint32_t src_rec, uint32_t dst_rec) {
    struct Kind {
        const DeviceBuffer RankBuffers::* buf;
        uint64_t                          rec_bytes;
    };
    const Kind kinds[2] = {
        {&RankBuffers::gdp_state, cfg_.gdp_state_record_bytes()},
        {&RankBuffers::gdp_conv, cfg_.gdp_conv_record_bytes()},
    };
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        HipStream& st = devices_[r]->compute_stream();
        for (const Kind& k : kinds) {
            if (k.rec_bytes == 0u) continue;
            const DeviceBuffer& b = ranks_[r].*(k.buf);
            const DeviceView    src = b.view(uint64_t(src_rec) * k.rec_bytes, k.rec_bytes);
            const DeviceView    dst = b.view(uint64_t(dst_rec) * k.rec_bytes, k.rec_bytes);
            if (Status s = st.copy_d2d_async(src, dst, k.rec_bytes); !s.ok()) return s;
        }
    }
    return Status::Ok();
}

// Host entry layout: gdp_state record, then gdp_conv record. Everything runs on the compute stream, so a copy sees the
// result of every forward before it and an evicted device entry is overwritten only after its download.
Status NemoChonkStatePool::copy_snapshot(NcSnapCopy kind, uint32_t src, uint32_t dst) {
    if (kind == NcSnapCopy::CommittedToDevice) return copy_record(src, cfg_.snap_base() + dst);
    if (kind == NcSnapCopy::DeviceToCommitted) return copy_record(cfg_.snap_base() + src, dst);
    const uint64_t st_b    = cfg_.gdp_state_record_bytes(), cv_b = cfg_.gdp_conv_record_bytes();
    const bool     to_host = kind == NcSnapCopy::DeviceToHost;
    const uint64_t rec     = to_host ? uint64_t(cfg_.snap_base()) + src : dst;
    const uint64_t host    = uint64_t(to_host ? dst : src) * (st_b + cv_b);
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        HipStream& st = devices_[r]->compute_stream();
        auto       xfer = [&](const DeviceBuffer& b, uint64_t bytes, uint64_t host_off) {
            if (bytes == 0u) return Status::Ok();
            const DeviceView d = b.view(rec * bytes, bytes);
            const PinnedView h = ranks_[r].snap_host.view(host_off, bytes);
            return to_host ? st.download_async(d, h, bytes) : st.upload_async(h, d, bytes);
        };
        if (Status s = xfer(ranks_[r].gdp_state, st_b, host); !s.ok()) return s;
        if (Status s = xfer(ranks_[r].gdp_conv, cv_b, host + st_b); !s.ok()) return s;
    }
    return Status::Ok();
}

// ============================================================================
// Rollback records
// ============================================================================
Status NemoChonkStatePool::checkpoint(uint32_t slot) {
    if (Status st = check_slot(slot, "checkpoint"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    if (s.ckpt_rec < 0) {
        if (free_scratch_.empty()) return Status::Err(ErrorCode::Busy, "nemochonk_state: no free scratch record");
        s.ckpt_rec = free_scratch_.back();
        free_scratch_.pop_back();
    }
    if (s.state_valid) {
        if (Status st = copy_record(s.cur, uint32_t(s.ckpt_rec)); !st.ok()) return st;
    }
    s.ckpt_len   = s.seq_len;
    s.ckpt_valid = s.state_valid;
    return Status::Ok();
}

Status NemoChonkStatePool::rollback(uint32_t slot) {
    if (Status st = check_slot(slot, "rollback"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    if (s.ckpt_rec < 0) return bad("rollback: no checkpoint");
    if (s.ckpt_valid) {
        if (Status st = copy_record(uint32_t(s.ckpt_rec), s.cur); !st.ok()) return st;
    }
    s.seq_len     = s.ckpt_len;
    s.state_valid = s.ckpt_valid;
    release_ckpt(s);
    return Status::Ok();
}

void NemoChonkStatePool::release_checkpoint(uint32_t slot) noexcept {
    if (slot >= cfg_.num_slots) return;
    release_ckpt(slots_[slot]);
}

bool NemoChonkStatePool::has_checkpoint(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].ckpt_rec >= 0;
}

// ============================================================================
// Snapshots
// ============================================================================
Status NemoChonkStatePool::snapshot_recurrent(uint32_t slot) {
    if (Status st = check_slot(slot, "snapshot_recurrent"); !st.ok()) return st;
    if (cfg_.snap_dev_entries() == 0u) return Status::Err(ErrorCode::Unsupported, "nemochonk_state: snapshots disabled");
    SlotHost& s  = slots_[slot];
    s.snap_valid = false;
    if (s.state_valid) {
        const auto copy = [this](NcSnapCopy k, uint32_t a, uint32_t b) { return copy_snapshot(k, a, b); };
        if (Status st = snap_tier_.snapshot(slot, s.cur, copy); !st.ok()) return st;
    } else {
        snap_tier_.drop(slot);
    }
    s.snap_valid       = true;
    s.snap_state_valid = s.state_valid;
    s.snap_len         = s.seq_len;
    return Status::Ok();
}

Status NemoChonkStatePool::restore_recurrent(uint32_t slot) {
    if (Status st = check_slot(slot, "restore_recurrent"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    if (!s.snap_valid) return bad("restore_recurrent: no snapshot");
    if (s.snap_state_valid) {
        const auto copy = [this](NcSnapCopy k, uint32_t a, uint32_t b) { return copy_snapshot(k, a, b); };
        if (Status st = snap_tier_.restore(slot, s.cur, copy); !st.ok()) return st;
    }
    s.state_valid = s.snap_state_valid;
    s.seq_len     = s.snap_len;   // KV beyond snap_len is kept as capacity and overwritten later
    return Status::Ok();
}

bool NemoChonkStatePool::has_snapshot(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].snap_valid;
}

uint32_t NemoChonkStatePool::snapshot_len(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots ? slots_[slot].snap_len : 0u;
}

// ============================================================================
// Prefix export / import
// ============================================================================
namespace {

// Streams device <-> host copies of one rank through its pinned staging buffer: copies are queued back to back on the
// stream and drained (synchronize + memcpy) whenever the buffer fills up and at finish().
class StagedCopy {
public:
    StagedCopy(HipStream& st, PinnedBuffer& stage) : st_(st), stage_(stage) {}

    Status download(DeviceView src, uint8_t* dst, uint64_t bytes) {
        while (bytes > 0u) {
            if (used_ == stage_.size() || n_ == kMaxPending) {
                if (Status s = finish(); !s.ok()) return s;
            }
            const uint64_t n = std::min<uint64_t>(bytes, stage_.size() - used_);
            if (Status s = st_.download_async(src.slice(0, n), stage_.view(used_, n), n); !s.ok()) return s;
            pend_[n_++] = Pending{dst, used_, n};
            used_ += n;
            src = src.slice(n, src.size - n);
            dst += n;
            bytes -= n;
        }
        return Status::Ok();
    }

    Status upload(const uint8_t* src, DeviceView dst, uint64_t bytes) {
        while (bytes > 0u) {
            if (used_ == stage_.size()) {
                if (Status s = finish(); !s.ok()) return s;
            }
            const uint64_t   n  = std::min<uint64_t>(bytes, stage_.size() - used_);
            const PinnedView pv = stage_.view(used_, n);
            std::memcpy(pv.host_ptr, src, n);
            if (Status s = st_.upload_async(pv, dst.slice(0, n), n); !s.ok()) return s;
            used_ += n;
            src += n;
            dst = dst.slice(n, dst.size - n);
            bytes -= n;
        }
        return Status::Ok();
    }

    Status finish() {
        if (Status s = st_.synchronize(); !s.ok()) return s;
        for (uint32_t i = 0; i < n_; ++i) std::memcpy(pend_[i].dst, stage_.view(pend_[i].off).host_ptr, pend_[i].bytes);
        n_    = 0;
        used_ = 0;
        return Status::Ok();
    }

private:
    struct Pending {
        uint8_t* dst   = nullptr;
        uint64_t off   = 0;
        uint64_t bytes = 0;
    };
    static constexpr uint32_t kMaxPending = 64;
    HipStream&                       st_;
    PinnedBuffer&                    stage_;
    std::array<Pending, kMaxPending> pend_{};
    uint32_t                         n_    = 0;
    uint64_t                         used_ = 0;
};

// One per-row KV array of a DSA layer: slab offset inside `RankBuffers::kv` and bytes per cached row.
struct KvKind {
    uint64_t slab      = 0;
    uint64_t row_bytes = 0;
};

} // namespace

uint64_t NemoChonkStatePool::prefix_payload_bytes(uint32_t len) const noexcept {
    const uint64_t row = 2ull * cfg_.dsa_kv_heads * cfg_.dsa_head_dim * cfg_.kv_elem_bytes() +
                         uint64_t(cfg_.index_head_dim) * cfg_.kv_elem_bytes() + (cfg_.kv_fp8 ? 12u : 0u);
    return cfg_.tp * (cfg_.gdp_state_record_bytes() + cfg_.gdp_conv_record_bytes()) +
           uint64_t(len) * row * cfg_.num_dsa_layers;
}

Status NemoChonkStatePool::export_slot_prefix(uint32_t slot, std::span<PinnedBuffer> stage, std::span<uint8_t> out,
                                              uint32_t partial_layer, uint32_t partial_rows) {
    if (Status st = check_slot(slot, "export_slot_prefix"); !st.ok()) return st;
    const SlotHost& s   = slots_[slot];
    const uint32_t  len = s.seq_len;
    if (len == 0u || !s.state_valid) return bad("export_slot_prefix: empty slot");
    if (uint64_t(s.pages.size()) * cfg_.page_tokens < len) return bad("export_slot_prefix: seq_len beyond pages");
    if (stage.size() != cfg_.tp) return bad("export_slot_prefix: one staging buffer per rank");
    for (const PinnedBuffer& b : stage) {
        if (!b.valid()) return bad("export_slot_prefix: invalid staging buffer");
    }
    if (out.size() != prefix_payload_bytes(len)) return bad("export_slot_prefix: output size mismatch");

    const uint64_t st_b = cfg_.gdp_state_record_bytes(), cv_b = cfg_.gdp_conv_record_bytes();
    uint8_t*       dst  = out.data();
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        if (Status st = devices_[r]->set_current(); !st.ok()) return st;
        StagedCopy c(devices_[r]->compute_stream(), stage[r]);
        if (st_b > 0u) {
            if (Status st = c.download(ranks_[r].gdp_state.view(s.cur * st_b, st_b), dst, st_b); !st.ok()) return st;
        }
        if (cv_b > 0u) {
            if (Status st = c.download(ranks_[r].gdp_conv.view(s.cur * cv_b, cv_b), dst + st_b, cv_b); !st.ok()) {
                return st;
            }
        }
        if (Status st = c.finish(); !st.ok()) return st;
        dst += st_b + cv_b;
    }

    if (Status st = devices_[0]->set_current(); !st.ok()) return st;
    StagedCopy     c(devices_[0]->compute_stream(), stage[0]);
    const uint64_t krow  = uint64_t(cfg_.dsa_kv_heads) * cfg_.dsa_head_dim * cfg_.kv_elem_bytes();
    const uint64_t ikrow = uint64_t(cfg_.index_head_dim) * cfg_.kv_elem_bytes();
    for (uint32_t l = 0; l < cfg_.num_dsa_layers; ++l) {
        const KvKind   kinds[6] = {{k_slab_offset(l), krow},          {v_slab_offset(l), krow},
                                   {ik_slab_offset(l), ikrow},        {scale_slab_offset(0u, l), 4u},
                                   {scale_slab_offset(1u, l), 4u},    {scale_slab_offset(2u, l), 4u}};
        const uint32_t nkind    = cfg_.kv_fp8 ? 6u : 3u;
        const uint32_t valid    = l == partial_layer ? std::min(partial_rows, len) : len;
        for (uint32_t k = 0; k < nkind; ++k) {
            const uint64_t rb = kinds[k].row_bytes;
            for (uint32_t row = 0; row < len; row += cfg_.page_tokens) {
                const uint32_t rows = std::min(cfg_.page_tokens, len - row);
                const uint32_t good = valid > row ? std::min(rows, valid - row) : 0u;
                const uint64_t page = uint64_t(s.pages[row / cfg_.page_tokens]) * cfg_.page_tokens * rb;
                if (good > 0u) {
                    if (Status st = c.download(ranks_[0].kv.view(kinds[k].slab + page, good * rb), dst, good * rb);
                        !st.ok()) {
                        return st;
                    }
                }
                if (good < rows) std::memset(dst + good * rb, 0, uint64_t(rows - good) * rb);
                dst += uint64_t(rows) * rb;
            }
        }
    }
    return c.finish();
}

Status NemoChonkStatePool::import_slot_prefix(uint32_t slot, uint32_t len, std::span<PinnedBuffer> stage,
                                              std::span<const uint8_t> data) {
    if (Status st = check_slot(slot, "import_slot_prefix"); !st.ok()) return st;
    if (len == 0u) return bad("import_slot_prefix: len must be > 0");
    if (stage.size() != cfg_.tp) return bad("import_slot_prefix: one staging buffer per rank");
    for (const PinnedBuffer& b : stage) {
        if (!b.valid()) return bad("import_slot_prefix: invalid staging buffer");
    }
    if (data.size() != prefix_payload_bytes(len)) return bad("import_slot_prefix: payload size mismatch");
    if (Status st = ensure_capacity(slot, len); !st.ok()) return st;

    SlotHost& s   = slots_[slot];
    s.seq_len     = 0;
    s.state_valid = false;

    const uint64_t st_b = cfg_.gdp_state_record_bytes(), cv_b = cfg_.gdp_conv_record_bytes();
    const uint64_t krow  = uint64_t(cfg_.dsa_kv_heads) * cfg_.dsa_head_dim * cfg_.kv_elem_bytes();
    const uint64_t ikrow = uint64_t(cfg_.index_head_dim) * cfg_.kv_elem_bytes();
    const uint8_t* kv    = data.data() + cfg_.tp * (st_b + cv_b);
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        if (Status st = devices_[r]->set_current(); !st.ok()) return st;
        StagedCopy     c(devices_[r]->compute_stream(), stage[r]);
        const uint8_t* src = data.data() + r * (st_b + cv_b);
        if (st_b > 0u) {
            if (Status st = c.upload(src, ranks_[r].gdp_state.view(s.cur * st_b, st_b), st_b); !st.ok()) return st;
        }
        if (cv_b > 0u) {
            if (Status st = c.upload(src + st_b, ranks_[r].gdp_conv.view(s.cur * cv_b, cv_b), cv_b); !st.ok()) return st;
        }
        src = kv;
        for (uint32_t l = 0; l < cfg_.num_dsa_layers; ++l) {
            const KvKind   kinds[6] = {{k_slab_offset(l), krow},       {v_slab_offset(l), krow},
                                       {ik_slab_offset(l), ikrow},     {scale_slab_offset(0u, l), 4u},
                                       {scale_slab_offset(1u, l), 4u}, {scale_slab_offset(2u, l), 4u}};
            const uint32_t nkind    = cfg_.kv_fp8 ? 6u : 3u;
            for (uint32_t k = 0; k < nkind; ++k) {
                const uint64_t rb = kinds[k].row_bytes;
                for (uint32_t row = 0; row < len; row += cfg_.page_tokens) {
                    const uint64_t bytes = uint64_t(std::min(cfg_.page_tokens, len - row)) * rb;
                    const uint64_t page  = uint64_t(s.pages[row / cfg_.page_tokens]) * cfg_.page_tokens * rb;
                    if (Status st = c.upload(src, ranks_[r].kv.view(kinds[k].slab + page, bytes), bytes); !st.ok()) {
                        return st;
                    }
                    src += bytes;
                }
            }
        }
        if (Status st = c.finish(); !st.ok()) return st;
    }
    s.seq_len     = len;
    s.state_valid = true;
    return Status::Ok();
}

// ============================================================================
// Kernel views
// ============================================================================
uint64_t NemoChonkStatePool::k_slab_offset(uint32_t l) const noexcept {
    return uint64_t(l) * cfg_.num_pages * cfg_.kv_page_layer_bytes();
}
uint64_t NemoChonkStatePool::v_slab_offset(uint32_t l) const noexcept {
    return uint64_t(cfg_.num_dsa_layers + l) * cfg_.num_pages * cfg_.kv_page_layer_bytes();
}
uint64_t NemoChonkStatePool::ik_slab_offset(uint32_t l) const noexcept {
    return 2ull * cfg_.num_dsa_layers * cfg_.num_pages * cfg_.kv_page_layer_bytes() +
           uint64_t(l) * cfg_.num_pages * cfg_.ik_page_layer_bytes();
}
// FP8 KV only: per-row F32 scale slabs after the three data slabs, kinds in K, V, IK order (kind = 0 / 1 / 2).
uint64_t NemoChonkStatePool::scale_slab_offset(uint32_t kind, uint32_t l) const noexcept {
    const uint64_t L = cfg_.num_dsa_layers, np = cfg_.num_pages;
    return 2ull * L * np * cfg_.kv_page_layer_bytes() + L * np * cfg_.ik_page_layer_bytes() +
           (uint64_t(kind) * L + l) * np * cfg_.kv_scale_page_layer_bytes();
}

NcRecordView NemoChonkStatePool::gdp_state(uint32_t rank, uint32_t i) const noexcept {
    NcRecordView v;
    if (rank >= ranks_.size() || i >= cfg_.num_gdp_layers) return v;
    const uint64_t lb = cfg_.gdp_state_layer_bytes();
    v.layer0          = ranks_[rank].gdp_state.view(uint64_t(i) * lb);
    v.record_stride   = cfg_.gdp_state_record_bytes();
    return v;
}

NcRecordView NemoChonkStatePool::gdp_conv(uint32_t rank, uint32_t i) const noexcept {
    NcRecordView v;
    if (rank >= ranks_.size() || i >= cfg_.num_gdp_layers) return v;
    const uint64_t lb = cfg_.gdp_conv_layer_bytes();
    v.layer0          = ranks_[rank].gdp_conv.view(uint64_t(i) * lb);
    v.record_stride   = cfg_.gdp_conv_record_bytes();
    return v;
}

NcDsaCacheView NemoChonkStatePool::dsa_cache(uint32_t rank, uint32_t l) const noexcept {
    NcDsaCacheView v;
    if (rank >= ranks_.size() || l >= cfg_.num_dsa_layers) return v;
    const uint64_t kvb   = uint64_t(cfg_.num_pages) * cfg_.kv_page_layer_bytes();
    const uint64_t ikb   = uint64_t(cfg_.num_pages) * cfg_.ik_page_layer_bytes();
    const DeviceBuffer& b = ranks_[rank].kv;
    v.k                  = b.view(k_slab_offset(l), kvb);
    v.v                  = b.view(v_slab_offset(l), kvb);
    v.ik                 = b.view(ik_slab_offset(l), ikb);
    if (cfg_.kv_fp8) {
        const uint64_t sb = uint64_t(cfg_.num_pages) * cfg_.kv_scale_page_layer_bytes();
        v.ks              = b.view(scale_slab_offset(0u, l), sb);
        v.vs              = b.view(scale_slab_offset(1u, l), sb);
        v.iks             = b.view(scale_slab_offset(2u, l), sb);
        v.fp8             = true;
    }
    v.page_table         = ranks_[rank].page_table.view();
    v.page_tokens        = cfg_.page_tokens;
    v.max_pages_per_slot = cfg_.max_pages_per_slot();
    v.num_pages          = cfg_.num_pages;
    return v;
}

DeviceView NemoChonkStatePool::page_table(uint32_t rank) const noexcept {
    return rank < ranks_.size() ? ranks_[rank].page_table.view() : DeviceView{};
}

NemoChonkStateMetrics NemoChonkStatePool::metrics() const noexcept {
    NemoChonkStateMetrics m;
    m.tp                   = cfg_.tp;
    m.num_slots            = cfg_.num_slots;
    m.slots_active         = active_slots();
    m.total_records        = cfg_.total_records();
    m.scratch_records      = cfg_.scratch_records;
    m.scratch_free         = uint32_t(free_scratch_.size());
    m.spec_leases          = spec_pool_.leases();
    m.spec_leases_free     = spec_pool_.free_leases();
    m.snap_dev_entries     = cfg_.snap_dev_entries();
    m.snap_host_entries    = cfg_.snap_host_entries();
    m.snap_host_bytes      = cfg_.snap_host_bytes();
    m.snap_evictions       = snap_tier_.evictions();
    m.snap_host_restores   = snap_tier_.host_restores();
    m.gdp_state_bytes      = uint64_t(cfg_.total_records()) * cfg_.gdp_state_record_bytes();
    m.gdp_conv_bytes       = uint64_t(cfg_.total_records()) * cfg_.gdp_conv_record_bytes();
    m.kv_bytes             = uint64_t(cfg_.num_pages) * cfg_.page_bytes_all_layers();
    m.page_table_bytes     = nc_align256(uint64_t(cfg_.num_slots) * cfg_.max_pages_per_slot() * 4u);
    m.total_bytes_per_rank = bytes_per_rank_;
    m.page_tokens          = cfg_.page_tokens;
    m.num_pages            = cfg_.num_pages;
    m.free_pages           = uint32_t(free_pages_.size());
    m.kv_capacity_tokens   = uint64_t(cfg_.num_pages) * cfg_.page_tokens;
    return m;
}

} // namespace magneto::nemochonk
