// models/nemochonk/src/nemochonk_state.cpp — NemoChonkStatePool. See nemochonk_state.hpp for the layout contract.
// Pure C++20 host TU: zero HIP headers.

#include "nemochonk_state.hpp"

#include <algorithm>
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
                                  std::unique_ptr<NemoChonkStatePool>* out) {
    if (out == nullptr) return bad("create: null out");
    out->reset();
    if (Status s = cfg.validate(); !s.ok()) return s;
    if (devices.size() != cfg.tp) return bad("devices.size() must equal tp");
    for (HipDevice* d : devices) {
        if (d == nullptr) return bad("null device");
    }

    std::unique_ptr<NemoChonkStatePool> p(new NemoChonkStatePool());
    p->cfg_ = cfg;
    p->devices_.assign(devices.begin(), devices.end());

    const uint64_t R         = cfg.total_records();
    const uint64_t S         = cfg.num_slots;
    const uint64_t max_pages = cfg.max_pages_per_slot();

    const uint64_t st_bytes   = R * cfg.gdp_state_record_bytes();
    const uint64_t cv_bytes   = R * cfg.gdp_conv_record_bytes();
    const uint64_t pt_bytes   = nc_align256(S * max_pages * 4u);
    const uint64_t non_kv     = st_bytes + cv_bytes + pt_bytes;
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
                const uint64_t need  = non_kv + cfg.vram_reserve_bytes;
                const uint64_t avail = mi.free_bytes > need ? mi.free_bytes - need : 0u;
                best = std::min<uint64_t>(best, avail / page_all);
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
        if (Status s = dev.compute_stream().synchronize(); !s.ok()) return s;
    }

    p->slots_.resize(cfg.num_slots);
    uint32_t idx = 0;
    for (SlotHost& sh : p->slots_) {
        sh.pages.reserve(max_pages);
        for (uint32_t j = 0; j < cfg.spec_records_per_slot; ++j) {
            sh.spec.push_back(int32_t(cfg.spec_base() + idx * cfg.spec_records_per_slot + j));
        }
        sh.cur = idx++;
        p->clear_slot(sh);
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

void NemoChonkStatePool::clear_slot(SlotHost& s) noexcept {
    release_ckpt(s);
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
    clear_slot(s);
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
    clear_slot(s);
    s.active = false;
}

Status NemoChonkStatePool::reset_slot(uint32_t slot) {
    if (Status st = check_slot(slot, "reset_slot"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    release_pages(s);
    clear_slot(s);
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
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        if (Status st = devices_[r]->set_current(); !st.ok()) return st;
        const DeviceView dst = ranks_[r].page_table.view(off, bytes);
        if (Status st = devices_[r]->compute_stream().upload_sync(&pt_host_[row + have], dst, bytes); !st.ok()) return st;
    }
    return Status::Ok();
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
}

int32_t NemoChonkStatePool::spec_record(uint32_t slot, uint32_t j) const noexcept {
    if (slot >= cfg_.num_slots || j >= slots_[slot].spec.size()) return -1;
    return slots_[slot].spec[j];
}

void NemoChonkStatePool::accept_spec(uint32_t slot, uint32_t new_len, uint32_t rows) noexcept {
    if (slot >= cfg_.num_slots || rows == 0u) return;
    SlotHost& s = slots_[slot];
    if (rows >= 2u && rows - 2u < s.spec.size()) {
        const int32_t r = s.spec[rows - 2u];
        s.spec[rows - 2u] = int32_t(s.cur);
        s.cur             = uint32_t(r);
    }
    s.seq_len     = new_len;
    s.state_valid = true;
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
    if (!cfg_.enable_snapshots) return Status::Err(ErrorCode::Unsupported, "nemochonk_state: snapshots disabled");
    SlotHost& s = slots_[slot];
    if (s.state_valid) {
        if (Status st = copy_record(s.cur, cfg_.snapshot_record(slot)); !st.ok()) return st;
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
        if (Status st = copy_record(cfg_.snapshot_record(slot), s.cur); !st.ok()) return st;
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
