// models/qwen4/src/qwen4_state.cpp — Qwen4StatePool (Slice D1). See qwen4_state.hpp for the layout contract.
// Pure C++20 host TU: zero HIP headers.

#include "qwen4_state.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

namespace magneto::qwen4 {

namespace {

Status bad(const std::string& what) { return Status::Err(ErrorCode::InvalidArgument, "qwen4_state: " + what); }

Status alloc_zeroed(HipDevice& dev, uint64_t bytes, DeviceBuffer* out) {
    out->reset();
    if (bytes == 0) return Status::Ok();
    Status s = dev.alloc_device(bytes, out);
    if (!s.ok()) return s;
    return dev.compute_stream().memset_async(out->view(), 0u, bytes);
}

} // namespace

// ============================================================================
// Qwen4StateConfig
// ============================================================================
Status Qwen4StateConfig::from_model(const Qwen4Config& cfg, uint32_t tp_size, Qwen4StateConfig* inout) {
    if (inout == nullptr) return bad("from_model: null out");
    if (tp_size != 1u && tp_size != 2u) return bad("tp must be 1 or 2");
    if (Status s = cfg.validate_tp(tp_size); !s.ok()) return s;
    if (cfg.layer_types.size() != cfg.num_hidden_layers) return bad("layer_types / num_hidden_layers mismatch");

    Qwen4StateConfig& c = *inout;
    c.tp = tp_size;
    c.num_linear_layers = 0;
    c.num_full_layers   = 0;
    for (Qwen4LayerType t : cfg.layer_types) {
        if (t == Qwen4LayerType::LinearAttention) ++c.num_linear_layers;
        else ++c.num_full_layers;
    }
    c.gdn_nk_local   = cfg.linear_num_key_heads / tp_size;
    c.gdn_nv_local   = cfg.linear_num_value_heads / tp_size;
    c.gdn_head_dim   = cfg.linear_key_head_dim;
    if (c.num_linear_layers > 0 && cfg.linear_value_head_dim != cfg.linear_key_head_dim) {
        return bad("GDN key/value head dims must match");
    }
    c.num_ple_layers = uint32_t(cfg.ple_layer_ids.size());
    c.ple_channels   = cfg.hc_count * cfg.hidden_size;
    c.num_mtp_layers = cfg.mtp_num_hidden_layers;
    c.nkv_local      = cfg.num_key_value_heads / tp_size;
    c.head_dim       = cfg.head_dim;
    c.qsa_enabled    = cfg.indexer_n_heads > 0;
    c.qsa_head_dim   = c.qsa_enabled ? cfg.indexer_head_dim : kQ4QsaHeadDim;
    c.qsa_compress   = c.qsa_enabled ? cfg.indexer_compress_ratio : kQ4QsaCompress;
    c.ple_eos        = cfg.ple_eos();
    return Status::Ok();
}

Status Qwen4StateConfig::validate() const {
    if (tp != 1u && tp != 2u) return bad("tp must be 1 or 2");
    if (num_slots == 0u || num_slots > 65535u) return bad("num_slots must be in [1, 65535]");
    if (max_model_len == 0u) return bad("max_model_len must be > 0");
    if (page_tokens == 0u) return bad("page_tokens must be > 0");
    if (spec_rows > kQ4MaxSpecRows) return bad("spec_rows must be <= 15 (verify window <= 16 rows / QSA pending ring)");
    if ((kv_fp8 ? 1 : 0) + (kv_q8 ? 1 : 0) + (kv_wht_q4 ? 1 : 0) > 1) {
        return bad("kv_fp8, kv_q8, and kv_wht_q4 are mutually exclusive");
    }
    if (num_linear_layers > 0u) {
        if (gdn_head_dim != kQ4GdnHeadDim) return bad("GDN head_dim must be 128");
        if (gdn_nk_local == 0u || gdn_nv_local == 0u || gdn_nv_local % gdn_nk_local != 0u) {
            return bad("GDN local head counts invalid");
        }
    }
    if (num_ple_layers > 0u && ple_channels == 0u) return bad("ple_channels must be > 0");
    if (num_kv_layers() > 0u) {
        if (head_dim != kQ4GqaHeadDim) return bad("GQA head_dim must be 256");
        if (nkv_local == 0u) return bad("nkv_local must be > 0");
    }
    if (qsa_enabled) {
        if (qsa_head_dim != kQ4QsaHeadDim) return bad("QSA head_dim must be 128");
        if (qsa_compress != kQ4QsaCompress) return bad("QSA compress_ratio must be 4");
    }
    return Status::Ok();
}

// ============================================================================
// Device snapshot records
// ============================================================================
uint32_t qwen4_dev_snapshots_from_env(const char* value, uint32_t fallback) noexcept {
    if (value == nullptr || *value == '\0') return fallback;
    uint32_t v = 0;
    for (const char* c = value; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9') return fallback;
        v = v * 10u + uint32_t(*c - '0');
        if (v > 65535u) return fallback;
    }
    return v;
}

void Qwen4SnapshotLru::init(uint32_t num_slots, uint32_t entries) {
    entries_.assign(entries, Entry{});
    entry_of_.assign(num_slots, -1);
    clock_     = 0;
    evictions_ = 0;
}

int32_t Qwen4SnapshotLru::acquire(uint32_t slot, int32_t* evicted) noexcept {
    *evicted  = -1;
    int32_t e = entry_of_[slot];
    for (uint32_t i = 0; e < 0 && i < entries_.size(); ++i) {
        if (entries_[i].owner < 0) e = int32_t(i);
    }
    if (e < 0) {
        for (uint32_t i = 0; i < entries_.size(); ++i) {
            if (!entries_[i].pinned && (e < 0 || entries_[i].used < entries_[uint32_t(e)].used)) e = int32_t(i);
        }
        if (e < 0) return -1;
        *evicted                  = entries_[uint32_t(e)].owner;
        entry_of_[uint32_t(*evicted)] = -1;
        ++evictions_;
    }
    Entry& en       = entries_[uint32_t(e)];
    en.owner        = int32_t(slot);
    en.used         = ++clock_;
    entry_of_[slot] = e;
    return e;
}

void Qwen4SnapshotLru::touch(uint32_t slot) noexcept {
    if (const int32_t e = entry_of_[slot]; e >= 0) entries_[uint32_t(e)].used = ++clock_;
}

void Qwen4SnapshotLru::release(uint32_t slot) noexcept {
    if (const int32_t e = entry_of_[slot]; e >= 0) entries_[uint32_t(e)] = Entry{};
    entry_of_[slot] = -1;
}

bool Qwen4SnapshotLru::pin(uint32_t slot) noexcept {
    const int32_t e = entry_of_[slot];
    if (e < 0) return false;
    entries_[uint32_t(e)].pinned = true;
    return true;
}

void Qwen4SnapshotLru::unpin(uint32_t slot) noexcept {
    if (const int32_t e = entry_of_[slot]; e >= 0) entries_[uint32_t(e)].pinned = false;
}

bool Qwen4SnapshotLru::pinned(uint32_t slot) const noexcept {
    const int32_t e = entry_of_[slot];
    return e >= 0 && entries_[uint32_t(e)].pinned;
}

// ============================================================================
// Qwen4StatePool: creation
// ============================================================================
Qwen4StatePool::~Qwen4StatePool() = default;

Status Qwen4StatePool::create(const Qwen4StateConfig& cfg, std::span<HipDevice* const> devices,
                              std::unique_ptr<Qwen4StatePool>* out) {
    if (out == nullptr) return bad("create: null out");
    out->reset();
    if (Status s = cfg.validate(); !s.ok()) return s;
    if (devices.size() != cfg.tp) return bad("devices.size() must equal tp");
    for (HipDevice* d : devices) {
        if (d == nullptr) return bad("null device");
    }

    std::unique_ptr<Qwen4StatePool> p(new Qwen4StatePool());
    p->cfg_ = cfg;
    p->devices_.assign(devices.begin(), devices.end());

    const uint64_t R         = cfg.total_records();
    const uint64_t L         = cfg.num_kv_layers();
    const uint64_t S         = cfg.num_slots;
    const uint64_t max_pages = cfg.max_pages_per_slot();

    const uint64_t gdn_state_bytes = R * cfg.gdn_state_record_bytes();
    const uint64_t gdn_conv_bytes  = R * cfg.gdn_conv_record_bytes();
    const uint64_t ple_conv_bytes  = R * cfg.ple_conv_record_bytes();
    const uint64_t pt_bytes        = q4_align256(S * max_pages * 4u);
    const uint64_t qsa_g_bytes     = cfg.qsa_enabled ? S * L * cfg.qsa_groups_layer_bytes() : 0u;
    const uint64_t qsa_p_bytes     = cfg.qsa_enabled ? S * L * cfg.qsa_pending_layer_bytes() : 0u;
    const uint64_t qsa_p_total     = qsa_p_bytes * (2u + (cfg.snap_dev_entries() > 0u ? 1u : 0u));
    const uint64_t non_kv_bytes    = gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + pt_bytes + qsa_g_bytes + qsa_p_total;

    // ---- KV page count ----
    const uint64_t page_all  = cfg.kv_page_bytes_all_layers();
    const uint64_t full_need = S * max_pages;
    uint64_t       num_pages = cfg.num_pages;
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
                const uint64_t need = non_kv_bytes + cfg.vram_reserve_bytes;
                const uint64_t avail = mi.free_bytes > need ? mi.free_bytes - need : 0u;
                best = std::min<uint64_t>(best, avail / page_all);
            }
            num_pages = best;
        }
    }
    if (num_pages == 0u) {
        return Status::Err(ErrorCode::OutOfMemory, "qwen4_state: no VRAM left for a single KV page");
    }
    if (num_pages > uint64_t(INT32_MAX)) return bad("num_pages too large");
    // 1 B KV (FP8 / INT8): the attention kernels address one scale slab (per layer, K or V) with a 32-bit float index.
    if (cfg.kv_is_1byte() && num_pages * (cfg.kv_scale_page_layer_bytes() / 4u) > 0xFFFFFFFFull) {
        return bad(cfg.kv_q8 ? "kv_q8: scale slab exceeds 2^32 floats per layer"
                             : "kv_fp8: scale slab exceeds 2^32 floats per layer");
    }
    if (cfg.kv_wht_q4 && (num_pages * (cfg.kv_scale_page_layer_bytes() / 2u) > 0xFFFFFFFFull ||
                          num_pages * (cfg.kv_v_scale_page_layer_bytes() / 2u) > 0xFFFFFFFFull)) {
        return bad("kv_wht_q4: FP16 scale slab exceeds 2^32 entries per layer");
    }
    p->cfg_.num_pages = uint32_t(num_pages);

    const uint64_t kv_bytes = num_pages * page_all;
    p->bytes_per_rank_ = non_kv_bytes + kv_bytes;

    // ---- per-rank allocation (zero-filled) ----
    p->ranks_.resize(cfg.tp);
    for (uint32_t r = 0; r < cfg.tp; ++r) {
        HipDevice&   dev = *devices[r];
        RankBuffers& rb  = p->ranks_[r];
        if (Status s = dev.set_current(); !s.ok()) return s;
        Status s;
        if (s = alloc_zeroed(dev, gdn_state_bytes, &rb.gdn_state); !s.ok()) return s;
        if (s = alloc_zeroed(dev, gdn_conv_bytes, &rb.gdn_conv); !s.ok()) return s;
        if (s = alloc_zeroed(dev, ple_conv_bytes, &rb.ple_conv); !s.ok()) return s;
        if (s = alloc_zeroed(dev, kv_bytes, &rb.kv); !s.ok()) return s;
        if (s = alloc_zeroed(dev, pt_bytes, &rb.page_table); !s.ok()) return s;
        if (s = alloc_zeroed(dev, qsa_g_bytes, &rb.qsa_groups); !s.ok()) return s;
        if (s = alloc_zeroed(dev, qsa_p_bytes, &rb.qsa_pending); !s.ok()) return s;
        if (s = alloc_zeroed(dev, qsa_p_bytes, &rb.qsa_pending_backup); !s.ok()) return s;
        if (cfg.snap_dev_entries() > 0u) {
            if (s = alloc_zeroed(dev, qsa_p_bytes, &rb.qsa_pending_snap); !s.ok()) return s;
        }
        if (s = dev.compute_stream().synchronize(); !s.ok()) return s;
    }

    // ---- host bookkeeping (all capacity reserved here) ----
    p->slots_.resize(cfg.num_slots);
    p->snap_lru_.init(cfg.num_slots, cfg.snap_dev_entries());
    uint32_t slot_i = 0;
    for (SlotHost& sh : p->slots_) {
        sh.pages.reserve(max_pages);
        sh.cur = slot_i++;   // committed record id (clear_slot never resets it: ids are permuted by commits)
        p->clear_slot(sh);
    }
    const uint32_t scratch_cnt = cfg.actual_spec_scratch_records();
    p->free_scratch_.reserve(scratch_cnt);
    for (uint32_t i = scratch_cnt; i-- > 0;) p->free_scratch_.push_back(int32_t(cfg.scratch_base() + i));
    p->free_pages_.reserve(num_pages);
    for (uint64_t i = num_pages; i-- > 0;) p->free_pages_.push_back(int32_t(i));
    p->pt_host_.assign(S * max_pages, 0);

    *out = std::move(p);
    return Status::Ok();
}

// ============================================================================
// Slot lifecycle
// ============================================================================
Status Qwen4StatePool::check_slot(uint32_t slot, const char* what) const {
    if (slot >= cfg_.num_slots) return bad(std::string(what) + ": slot out of range");
    if (!slots_[slot].active) return bad(std::string(what) + ": slot not allocated");
    return Status::Ok();
}

void Qwen4StatePool::release_pages(SlotHost& s) noexcept {
    for (auto it = s.pages.rbegin(); it != s.pages.rend(); ++it) free_pages_.push_back(*it);
    s.pages.clear();
}

void Qwen4StatePool::release_lane(SlotHost& s) noexcept {
    while (s.verify_rec_count > 0u) {
        free_scratch_.push_back(s.verify_recs[--s.verify_rec_count]);  // capacity reserved at create
    }
}

void Qwen4StatePool::clear_slot(SlotHost& s) noexcept {
    release_lane(s);
    s.state_valid      = false;
    s.seq_len          = 0;
    // s.cur is deliberately kept: any record id is valid while !state_valid (kernels read -1 = zero state).
    s.ple              = PleContext::initial(cfg_.ple_eos);
    s.verify_open      = false;
    s.verify_rows      = 0;
    s.verify_base      = 0;
    drop_snapshot(uint32_t(&s - slots_.data()));
}

void Qwen4StatePool::drop_snapshot(uint32_t slot) noexcept {
    SlotHost& s = slots_[slot];
    snap_lru_.release(slot);
    s.snap_valid       = false;
    s.snap_state_valid = false;
    s.snap_len         = 0;
    s.snap_ple         = PleContext::initial(cfg_.ple_eos);
}

Status Qwen4StatePool::pin_snapshot(uint32_t slot) {
    if (Status st = check_slot(slot, "pin_snapshot"); !st.ok()) return st;
    if (!slots_[slot].snap_valid) return bad("pin_snapshot: no snapshot");
    (void)snap_lru_.pin(slot);  // false only for a state-less snapshot, which holds no record to evict
    return Status::Ok();
}

void Qwen4StatePool::unpin_snapshot(uint32_t slot) noexcept {
    if (slot < cfg_.num_slots) snap_lru_.unpin(slot);
}

Status Qwen4StatePool::allocate_slot(uint32_t slot) {
    if (slot >= cfg_.num_slots) return bad("allocate_slot: slot out of range");
    SlotHost& s = slots_[slot];
    if (s.active) return Status::Err(ErrorCode::Busy, "qwen4_state: slot already allocated");
    release_pages(s);
    clear_slot(s);
    s.active = true;
    return Status::Ok();
}

Status Qwen4StatePool::acquire_any_slot(uint32_t* out_slot) {
    if (out_slot == nullptr) return bad("acquire_any_slot: null out");
    for (uint32_t i = 0; i < cfg_.num_slots; ++i) {
        if (!slots_[i].active) {
            *out_slot = i;
            return allocate_slot(i);
        }
    }
    return Status::Err(ErrorCode::Busy, "qwen4_state: no free slot");
}

void Qwen4StatePool::free_slot(uint32_t slot) noexcept {
    if (slot >= cfg_.num_slots) return;
    SlotHost& s = slots_[slot];
    release_pages(s);
    clear_slot(s);
    s.active = false;
}

Status Qwen4StatePool::reset_slot(uint32_t slot) {
    if (Status st = check_slot(slot, "reset_slot"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    release_pages(s);
    clear_slot(s);
    return Status::Ok();
}

bool Qwen4StatePool::slot_active(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].active;
}

uint32_t Qwen4StatePool::seq_len(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots ? slots_[slot].seq_len : 0u;
}

bool Qwen4StatePool::state_valid(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].state_valid;
}

// ============================================================================
// KV pages
// ============================================================================
Status Qwen4StatePool::ensure_capacity(uint32_t slot, uint32_t target_len) {
    if (Status st = check_slot(slot, "ensure_capacity"); !st.ok()) return st;
    if (target_len > cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "qwen4_state: target_len exceeds max_model_len");
    }
    SlotHost&      s    = slots_[slot];
    const uint32_t need = (target_len + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    const uint32_t have = uint32_t(s.pages.size());
    if (need <= have) return Status::Ok();
    if (need - have > free_pages_.size()) {
        return Status::Err(ErrorCode::OutOfMemory, "qwen4_state: out of KV pages");
    }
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
int32_t Qwen4StatePool::state_in_record(uint32_t slot) const noexcept {
    const SlotHost& s = slots_[slot];
    return s.state_valid ? int32_t(s.cur) : -1;
}

int32_t Qwen4StatePool::current_record(uint32_t slot) const noexcept {
    return int32_t(slots_[slot].cur);
}

void Qwen4StatePool::commit_tokens(uint32_t slot, uint32_t new_len, const PleContext& ple) noexcept {
    SlotHost& s   = slots_[slot];
    s.seq_len     = new_len;
    s.ple         = ple;
    s.state_valid = s.state_valid || new_len > 0u;
}

Status Qwen4StatePool::copy_record(uint32_t src_rec, uint32_t dst_rec) {
    const uint64_t src = src_rec;
    const uint64_t dst = dst_rec;
    struct Kind {
        const DeviceBuffer RankBuffers::* buf;
        uint64_t                          rec_bytes;
    };
    const Kind kinds[3] = {
        {&RankBuffers::gdn_state, cfg_.gdn_state_record_bytes()},
        {&RankBuffers::gdn_conv, cfg_.gdn_conv_record_bytes()},
        {&RankBuffers::ple_conv, cfg_.ple_conv_record_bytes()},
    };
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        HipStream& st = devices_[r]->compute_stream();
        for (const Kind& k : kinds) {
            if (k.rec_bytes == 0u) continue;
            const DeviceBuffer& b = ranks_[r].*(k.buf);
            if (Status s = st.copy_d2d_async(b.view(src * k.rec_bytes, k.rec_bytes), b.view(dst * k.rec_bytes, k.rec_bytes),
                                             k.rec_bytes);
                !s.ok()) {
                return s;
            }
        }
    }
    return Status::Ok();
}

Status Qwen4StatePool::copy_qsa_pending(uint32_t slot, const DeviceBuffer RankBuffers::*src,
                                        const DeviceBuffer RankBuffers::*dst, uint32_t first_entry,
                                        uint32_t num_entries) {
    if (!cfg_.qsa_enabled || cfg_.num_kv_layers() == 0u || num_entries == 0u) return Status::Ok();
    const uint64_t L         = cfg_.num_kv_layers();
    const uint64_t layer_b   = cfg_.qsa_pending_layer_bytes();
    const uint64_t entry_b   = uint64_t(cfg_.qsa_head_dim) * 2u;
    const uint64_t slot_base = uint64_t(slot) * L * layer_b;
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        HipStream&          st = devices_[r]->compute_stream();
        const DeviceBuffer& sb = ranks_[r].*src;
        const DeviceBuffer& db = ranks_[r].*dst;
        if (first_entry == 0u && num_entries == kQ4QsaPendingSlots) {
            const uint64_t n = L * layer_b; // whole slot region in one copy
            if (Status s = st.copy_d2d_async(sb.view(slot_base, n), db.view(slot_base, n), n); !s.ok()) return s;
            continue;
        }
        const uint64_t n = uint64_t(num_entries) * entry_b;
        for (uint64_t l = 0; l < L; ++l) {
            const uint64_t off = slot_base + l * layer_b + uint64_t(first_entry) * entry_b;
            if (Status s = st.copy_d2d_async(sb.view(off, n), db.view(off, n), n); !s.ok()) return s;
        }
    }
    return Status::Ok();
}

// ============================================================================
// Speculative verify
// ============================================================================
Status Qwen4StatePool::backup_qsa_pending(uint32_t slot) {
    if (Status st = check_slot(slot, "backup_qsa_pending"); !st.ok()) return st;
    return copy_qsa_pending(slot, &RankBuffers::qsa_pending, &RankBuffers::qsa_pending_backup, 0u, kQ4QsaPendingSlots);
}

Status Qwen4StatePool::repair_qsa_pending(uint32_t slot, uint32_t old_len, uint32_t new_len) {
    if (Status st = check_slot(slot, "repair_qsa_pending"); !st.ok()) return st;
    const uint32_t c = cfg_.qsa_compress ? cfg_.qsa_compress : kQ4QsaCompress;
    // Only the committed entries of positions [c * (old_len / c), old_len) of a still-incomplete group can be
    // stale (a rejected window row q = p + 8 aliases ring entry p & 7). Accepted rows' entries are intact because
    // a <= 8-row window never aliases itself. c divides the ring size, so the range never wraps.
    if (new_len / c != old_len / c || old_len % c == 0u) return Status::Ok();
    const uint32_t first = (c * (old_len / c)) & (kQ4QsaPendingSlots - 1u);
    return copy_qsa_pending(slot, &RankBuffers::qsa_pending_backup, &RankBuffers::qsa_pending, first, old_len % c);
}

Status Qwen4StatePool::begin_verify(uint32_t slot, uint32_t rows, std::span<int32_t> out_row_records) {
    if (Status st = check_slot(slot, "begin_verify"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    if (!s.state_valid) return bad("begin_verify: slot has no committed state (prefill first)");
    const uint32_t max_rows = std::min<uint32_t>(kQ4MaxVerifyRows, cfg_.working_records());
    if (rows == 0u || rows > max_rows) {
        return bad("begin_verify: rows must be in [1, " + std::to_string(max_rows) + "] (spec_rows = " +
                   std::to_string(cfg_.spec_rows) + ")");
    }
    if (out_row_records.size() < rows) return bad("begin_verify: out_row_records too small");
    if (s.verify_open) return bad("begin_verify: a verify window is already open on the slot");
    if (rows >= 2u) {
        const uint32_t need = rows - 1u;
        if (free_scratch_.size() < need) {
            return Status::Err(ErrorCode::Busy, "qwen4_state: insufficient free scratch records (need " +
                                                    std::to_string(need) + ", free " +
                                                    std::to_string(free_scratch_.size()) + ")");
        }
        s.verify_rec_count = need;
        for (uint32_t r = 0u; r < need; ++r) {
            const int32_t rec = free_scratch_.back();
            free_scratch_.pop_back();
            s.verify_recs[r] = rec;
        }
    } else {
        s.verify_rec_count = 0u;
    }
    out_row_records[0] = int32_t(s.cur);
    s.verify_ple[0]    = s.ple;
    for (uint32_t r = 1; r < rows; ++r) {
        out_row_records[r] = s.verify_recs[r - 1u];
        s.verify_ple[r]    = s.ple;
    }
    s.verify_open = true;
    s.verify_rows = rows;
    s.verify_base = s.seq_len;
    return copy_qsa_pending(slot, &RankBuffers::qsa_pending, &RankBuffers::qsa_pending_backup, 0u, kQ4QsaPendingSlots);
}

void Qwen4StatePool::set_verify_ple(uint32_t slot, uint32_t row, const PleContext& ctx) noexcept {
    if (slot < cfg_.num_slots && row < kQ4MaxVerifyRows) slots_[slot].verify_ple[row] = ctx;
}

Status Qwen4StatePool::commit_verify(uint32_t slot, uint32_t rows_kept) {
    if (Status st = check_slot(slot, "commit_verify"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    if (!s.verify_open) return bad("commit_verify: no open verify window");
    if (rows_kept == 0u || rows_kept > s.verify_rows) return bad("commit_verify: rows_kept out of range");
    const uint32_t old_len = s.verify_base;
    const uint32_t new_len = old_len + rows_kept;
    if (rows_kept >= 2u) {   // O(1) swap: the accepted scratch record becomes committed, the old one joins free_scratch_
        int32_t& rec = s.verify_recs[rows_kept - 2u];
        const int32_t old_cur = int32_t(s.cur);
        s.cur = uint32_t(rec);
        rec   = old_cur;
    }
    release_lane(s);
    s.ple         = s.verify_ple[rows_kept - 1u];
    s.seq_len     = new_len;
    s.verify_open = false;
    s.verify_rows = 0;
    return repair_qsa_pending(slot, old_len, new_len);
}

// ============================================================================
// Snapshots
// ============================================================================
Status Qwen4StatePool::snapshot_recurrent(uint32_t slot) {
    if (Status st = check_slot(slot, "snapshot_recurrent"); !st.ok()) return st;
    if (cfg_.snap_dev_entries() == 0u) return Status::Err(ErrorCode::Unsupported, "qwen4_state: snapshots disabled");
    SlotHost& s = slots_[slot];
    if (s.verify_open) return bad("snapshot_recurrent: verify window open");
    if (s.state_valid) {
        int32_t       evicted = -1;
        const int32_t entry   = snap_lru_.acquire(slot, &evicted);
        if (entry < 0) return Status::Err(ErrorCode::Busy, "qwen4_state: every snapshot record is pinned");
        if (evicted >= 0) drop_snapshot(uint32_t(evicted));  // before the copy overwrites its record
        s.snap_valid = false;                                // until every copy below is enqueued
        if (Status st = copy_record(s.cur, cfg_.snapshot_entry_record(uint32_t(entry))); !st.ok()) {
            drop_snapshot(slot);
            return st;
        }
    } else {
        snap_lru_.release(slot);  // a zero-state snapshot holds no record
    }
    if (Status st = copy_qsa_pending(slot, &RankBuffers::qsa_pending, &RankBuffers::qsa_pending_snap, 0u,
                                     kQ4QsaPendingSlots);
        !st.ok()) {
        drop_snapshot(slot);
        return st;
    }
    s.snap_valid       = true;
    s.snap_state_valid = s.state_valid;
    s.snap_len         = s.seq_len;
    s.snap_ple         = s.ple;
    return Status::Ok();
}

Status Qwen4StatePool::restore_recurrent(uint32_t slot) {
    if (Status st = check_slot(slot, "restore_recurrent"); !st.ok()) return st;
    if (cfg_.snap_dev_entries() == 0u) return Status::Err(ErrorCode::Unsupported, "qwen4_state: snapshots disabled");
    SlotHost& s = slots_[slot];
    if (!s.snap_valid) return bad("restore_recurrent: no snapshot");
    if (s.snap_state_valid) {
        const int32_t entry = snap_lru_.entry_of(slot);
        if (entry < 0) return bad("restore_recurrent: no snapshot record");
        if (Status st = copy_record(cfg_.snapshot_entry_record(uint32_t(entry)), s.cur); !st.ok()) return st;
        snap_lru_.touch(slot);
    }
    if (Status st = copy_qsa_pending(slot, &RankBuffers::qsa_pending_snap, &RankBuffers::qsa_pending, 0u,
                                     kQ4QsaPendingSlots);
        !st.ok()) {
        return st;
    }
    s.state_valid = s.snap_state_valid;
    s.seq_len     = s.snap_len;
    s.ple         = s.snap_ple;
    release_lane(s);
    s.verify_open = false;
    s.verify_rows = 0;
    return Status::Ok();
}

// ============================================================================
// Kernel views
// ============================================================================
SlotStateView Qwen4StatePool::gdn_state(uint32_t rank, uint32_t i) const noexcept {
    SlotStateView v;
    v.base         = ranks_[rank].gdn_state.view(uint64_t(i) * cfg_.gdn_state_layer_bytes());
    v.stride_bytes = cfg_.gdn_state_record_bytes();
    return v;
}

SlotStateView Qwen4StatePool::gdn_conv(uint32_t rank, uint32_t i) const noexcept {
    SlotStateView v;
    v.base         = ranks_[rank].gdn_conv.view(uint64_t(i) * cfg_.gdn_conv_layer_bytes());
    v.stride_bytes = cfg_.gdn_conv_record_bytes();
    return v;
}

SlotStateView Qwen4StatePool::ple_conv(uint32_t rank, uint32_t i) const noexcept {
    SlotStateView v;
    v.base         = ranks_[rank].ple_conv.view(uint64_t(i) * cfg_.ple_conv_layer_bytes());
    v.stride_bytes = cfg_.ple_conv_record_bytes();
    return v;
}

PagedKvView Qwen4StatePool::kv(uint32_t rank, uint32_t kv_layer) const noexcept {
    const uint64_t L = cfg_.num_kv_layers();
    PagedKvView    v;
    v.page_tokens = cfg_.page_tokens;
    v.page_table  = ranks_[rank].page_table.view();
    v.max_pages   = cfg_.max_pages_per_slot();
    if (cfg_.kv_wht_q4) {
        const uint64_t k_slab  = uint64_t(cfg_.num_pages) * cfg_.kv_page_layer_bytes();
        const uint64_t v_slab  = uint64_t(cfg_.num_pages) * cfg_.kv_v_page_layer_bytes();
        const uint64_t ks_slab = uint64_t(cfg_.num_pages) * cfg_.kv_scale_page_layer_bytes();
        const uint64_t vs_slab = uint64_t(cfg_.num_pages) * cfg_.kv_v_scale_page_layer_bytes();
        const uint64_t v_base  = L * k_slab;
        const uint64_t ks_base = v_base + L * v_slab;
        const uint64_t vs_base = ks_base + L * ks_slab;
        v.k                         = ranks_[rank].kv.view(kv_layer * k_slab, k_slab);
        v.v                         = ranks_[rank].kv.view(v_base + kv_layer * v_slab, v_slab);
        v.page_stride_bytes         = cfg_.kv_page_layer_bytes();
        v.v_page_stride_bytes       = cfg_.kv_v_page_layer_bytes();
        v.k_scales                  = ranks_[rank].kv.view(ks_base + kv_layer * ks_slab, ks_slab);
        v.v_scales                  = ranks_[rank].kv.view(vs_base + kv_layer * vs_slab, vs_slab);
        v.scale_page_stride_bytes   = cfg_.kv_scale_page_layer_bytes();
        v.v_scale_page_stride_bytes = cfg_.kv_v_scale_page_layer_bytes();
        v.kv_wht_q4                 = true;
        return v;
    }
    const uint64_t slab = uint64_t(cfg_.num_pages) * cfg_.kv_page_layer_bytes();
    v.k                 = ranks_[rank].kv.view(2u * kv_layer * slab, slab);
    v.v                 = ranks_[rank].kv.view((2u * kv_layer + 1u) * slab, slab);
    v.page_stride_bytes = cfg_.kv_page_layer_bytes();
    if (cfg_.kv_is_1byte()) {
        // Scale slabs follow ALL data slabs inside the same per-rank buffer (see the layout in qwen4_state.hpp).
        // kv_fp8 and kv_q8 share this layout exactly (validate() rejects both being set).
        const uint64_t sslab  = uint64_t(cfg_.num_pages) * cfg_.kv_scale_page_layer_bytes();
        const uint64_t sbase  = 2u * L * slab;
        v.kv_fp8                 = cfg_.kv_fp8;
        v.kv_q8                  = cfg_.kv_q8;
        v.k_scales               = ranks_[rank].kv.view(sbase + 2u * kv_layer * sslab, sslab);
        v.v_scales               = ranks_[rank].kv.view(sbase + (2u * kv_layer + 1u) * sslab, sslab);
        v.scale_page_stride_bytes = cfg_.kv_scale_page_layer_bytes();
    }
    return v;
}

QsaBuffers Qwen4StatePool::qsa(uint32_t rank, uint32_t kv_layer) const noexcept {
    QsaBuffers b;
    if (!cfg_.qsa_enabled) return b;
    const uint64_t L  = cfg_.num_kv_layers();
    const uint64_t gb = cfg_.qsa_groups_layer_bytes();
    const uint64_t pb = cfg_.qsa_pending_layer_bytes();
    b.ik_groups.base          = ranks_[rank].qsa_groups.view(uint64_t(kv_layer) * gb);
    b.ik_groups.stride_bytes  = L * gb;
    b.ik_pending.base         = ranks_[rank].qsa_pending.view(uint64_t(kv_layer) * pb);
    b.ik_pending.stride_bytes = L * pb;
    b.max_groups              = cfg_.qsa_max_groups();
    return b;
}

// ============================================================================
// Metrics
// ============================================================================
Qwen4StateMetrics Qwen4StatePool::metrics() const noexcept {
    Qwen4StateMetrics m;
    const uint64_t    R = cfg_.total_records();
    const uint64_t    S = cfg_.num_slots;
    const uint64_t    L = cfg_.num_kv_layers();
    m.tp                = cfg_.tp;
    m.num_slots         = cfg_.num_slots;
    m.total_records     = cfg_.total_records();
    m.spec_pool_slots      = cfg_.spec_pool_slots();
    m.spec_rows            = cfg_.spec_rows;
    m.verify_lanes_free    = uint32_t(free_scratch_.size());
    m.spec_scratch_records = cfg_.actual_spec_scratch_records();
    m.spec_scratch_free    = uint32_t(free_scratch_.size());
    m.gdn_state_bytes   = R * cfg_.gdn_state_record_bytes();
    m.gdn_conv_bytes    = R * cfg_.gdn_conv_record_bytes();
    m.ple_conv_bytes    = R * cfg_.ple_conv_record_bytes();
    m.kv_bytes          = uint64_t(cfg_.num_pages) * cfg_.kv_page_bytes_all_layers();
    m.page_table_bytes  = q4_align256(S * cfg_.max_pages_per_slot() * 4u);
    m.qsa_groups_bytes  = cfg_.qsa_enabled ? S * L * cfg_.qsa_groups_layer_bytes() : 0u;
    m.qsa_pending_bytes = cfg_.qsa_enabled
                              ? S * L * cfg_.qsa_pending_layer_bytes() * (2u + (cfg_.snap_dev_entries() > 0u ? 1u : 0u))
                              : 0u;
    m.total_bytes_per_rank = bytes_per_rank_;
    m.recurrent_bytes_per_slot =
        (R * (cfg_.gdn_state_record_bytes() + cfg_.gdn_conv_record_bytes() + cfg_.ple_conv_record_bytes())) / S;
    m.kv_bytes_per_token  = cfg_.kv_token_layer_bytes() * L;
    m.qsa_bytes_per_token = cfg_.qsa_enabled ? (uint64_t(cfg_.qsa_head_dim) * 2u * L) / cfg_.qsa_compress : 0u;
    m.snap_dev_entries    = cfg_.snap_dev_entries();
    m.snap_evictions      = snap_lru_.evictions();
    m.page_tokens         = cfg_.page_tokens;
    m.num_pages           = cfg_.num_pages;
    m.free_pages          = uint32_t(free_pages_.size());
    m.kv_capacity_tokens  = uint64_t(cfg_.num_pages) * cfg_.page_tokens;
    for (const SlotHost& s : slots_) m.slots_active += s.active ? 1u : 0u;
    return m;
}

// ============================================================================
// Prefix cache export / import
// ============================================================================
namespace {

// Batches all device -> host transfers for one rank into a single contiguous staging buffer,
// synchronizing only when `stage` fills or at `finish()` instead of once per tensor/page slice.
struct PinnedDownloadBatch {
    HipStream&            st;
    const PinnedBuffer&   stage;
    std::vector<uint8_t>* out;
    uint64_t              write_off = 0;
    uint64_t              used      = 0;

    PinnedDownloadBatch(HipStream& stream, const PinnedBuffer& staging,
                        std::vector<uint8_t>* dst, uint64_t initial_off) noexcept
        : st(stream), stage(staging), out(dst), write_off(initial_off) {}

    ~PinnedDownloadBatch() {
        if (used > 0u) (void)st.synchronize();
    }

    Status flush() noexcept {
        if (used == 0u) return Status::Ok();
        if (Status s = st.synchronize(); !s.ok()) {
            used = 0u;
            return s;
        }
        std::memcpy(out->data() + write_off, stage.host_ptr(), used);
        write_off += used;
        used = 0u;
        return Status::Ok();
    }

    Status enqueue(const DeviceView& src, uint64_t bytes) noexcept {
        if (bytes == 0u) return Status::Ok();
        if (!stage.valid() || stage.size() == 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4_state: invalid pinned stage");
        }
        uint64_t off = 0;
        while (off < bytes) {
            if (used == stage.size()) {
                if (Status s = flush(); !s.ok()) return s;
            }
            const uint64_t n = std::min<uint64_t>(stage.size() - used, bytes - off);
            if (Status s = st.download_async(src.slice(off, n), stage.view(used, n), n); !s.ok()) {
                (void)st.synchronize();
                used = 0u;
                return s;
            }
            off += n;
            used += n;
        }
        return Status::Ok();
    }

    Status finish() noexcept { return flush(); }
};

// Batches all host -> device transfers into a single contiguous staging buffer,
// synchronizing only when `stage` fills or at `finish()`.
struct PinnedUploadBatch {
    HipStream&               st;
    const PinnedBuffer&      stage;
    std::span<const uint8_t> src;
    uint64_t                 src_off = 0;
    uint64_t                 used    = 0;

    PinnedUploadBatch(HipStream& stream, const PinnedBuffer& staging,
                      std::span<const uint8_t> bytes) noexcept
        : st(stream), stage(staging), src(bytes) {}

    ~PinnedUploadBatch() {
        if (used > 0u) (void)st.synchronize();
    }

    Status flush() noexcept {
        if (used == 0u) return Status::Ok();
        const Status s = st.synchronize();
        used = 0u;
        return s;
    }

    Status enqueue(const DeviceView& dst, uint64_t bytes) noexcept {
        if (bytes == 0u) return Status::Ok();
        if (!stage.valid() || stage.size() == 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4_state: invalid pinned stage");
        }
        if (src_off + bytes > src.size()) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4_state: truncated prefix snapshot");
        }
        uint64_t off = 0;
        while (off < bytes) {
            if (used == stage.size()) {
                if (Status s = flush(); !s.ok()) return s;
            }
            const uint64_t n = std::min<uint64_t>(stage.size() - used, bytes - off);
            std::memcpy(static_cast<uint8_t*>(stage.host_ptr()) + used, src.data() + src_off, n);
            if (Status s = st.upload_async(stage.view(used, n), dst.slice(off, n), n); !s.ok()) {
                (void)st.synchronize();
                used = 0u;
                return s;
            }
            off += n;
            src_off += n;
            used += n;
        }
        return Status::Ok();
    }

    Status finish() noexcept { return flush(); }
};

} // namespace

uint64_t Qwen4StatePool::prefix_rank_bytes(uint32_t token_count) const noexcept {
    if (token_count == 0u) return 0u;
    const uint64_t pages = (uint64_t(token_count) + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    const uint64_t L     = cfg_.num_kv_layers();
    uint64_t total = cfg_.gdn_state_record_bytes() + cfg_.gdn_conv_record_bytes() + cfg_.ple_conv_record_bytes() +
                     pages * cfg_.kv_page_bytes_all_layers();
    if (cfg_.qsa_enabled && L > 0u) {
        const uint64_t valid_groups = qsa_valid_groups(token_count);
        total += L * (valid_groups * cfg_.qsa_head_dim * 2u + uint64_t(kQ4QsaPendingSlots) * cfg_.qsa_head_dim * 2u);
    }
    return total;
}

Status Qwen4StatePool::export_slot_prefix(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                          std::vector<uint8_t>* out) const {
    if (out == nullptr) return bad("export_slot_prefix: null out");
    out->clear();
    return export_slot_prefix_append(slot, rank, stage, out);
}

Status Qwen4StatePool::export_slot_prefix_append(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                                 std::vector<uint8_t>* out) const {
    if (out == nullptr) return bad("export_slot_prefix_append: null out");
    if (rank >= cfg_.tp) return bad("export_slot_prefix_append: rank out of range");
    if (Status st = check_slot(slot, "export_slot_prefix_append"); !st.ok()) return st;
    const SlotHost& s = slots_[slot];
    if (!s.state_valid || s.seq_len == 0u) return bad("export_slot_prefix_append: slot has no valid state");
    if (s.verify_open) return bad("export_slot_prefix_append: verify window open");

    const uint32_t pages = (s.seq_len + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    if (s.pages.size() < pages) return bad("export_slot_prefix_append: insufficient KV pages allocated");

    const uint64_t base_off = out->size();
    const uint64_t expect   = prefix_rank_bytes(s.seq_len);
    out->resize(base_off + expect);

    if (Status d = devices_[rank]->set_current(); !d.ok()) {
        out->resize(base_off);
        return d;
    }
    HipStream&         st  = devices_[rank]->compute_stream();
    const RankBuffers& rb  = ranks_[rank];
    const uint64_t     rec = s.cur;

    PinnedDownloadBatch batch(st, stage, out, base_off);
    auto                fail_restore = [&](Status err) {
        out->resize(base_off);
        return err;
    };

    if (const uint64_t b = cfg_.gdn_state_record_bytes(); b > 0u) {
        if (Status e = batch.enqueue(rb.gdn_state.view(rec * b, b), b); !e.ok()) return fail_restore(e);
    }
    if (const uint64_t b = cfg_.gdn_conv_record_bytes(); b > 0u) {
        if (Status e = batch.enqueue(rb.gdn_conv.view(rec * b, b), b); !e.ok()) return fail_restore(e);
    }
    if (const uint64_t b = cfg_.ple_conv_record_bytes(); b > 0u) {
        if (Status e = batch.enqueue(rb.ple_conv.view(rec * b, b), b); !e.ok()) return fail_restore(e);
    }

    const uint64_t L     = cfg_.num_kv_layers();
    const uint64_t k_plb = cfg_.kv_page_layer_bytes();
    const uint64_t v_plb = cfg_.kv_v_page_layer_bytes();
    const uint64_t k_sb  = cfg_.kv_scale_page_layer_bytes();
    const uint64_t v_sb  = cfg_.kv_v_scale_page_layer_bytes();
    for (uint32_t pi = 0; pi < pages; ++pi) {
        const uint64_t pid = uint64_t(s.pages[pi]);
        for (uint64_t l = 0; l < L; ++l) {
            const PagedKvView view = kv(rank, uint32_t(l));
            if (Status e = batch.enqueue(view.k.slice(pid * k_plb, k_plb), k_plb); !e.ok()) return fail_restore(e);
            if (Status e = batch.enqueue(view.v.slice(pid * v_plb, v_plb), v_plb); !e.ok()) return fail_restore(e);
            if (k_sb > 0u) {
                if (Status e = batch.enqueue(view.k_scales.slice(pid * k_sb, k_sb), k_sb); !e.ok()) return fail_restore(e);
            }
            if (v_sb > 0u) {
                if (Status e = batch.enqueue(view.v_scales.slice(pid * v_sb, v_sb), v_sb); !e.ok()) return fail_restore(e);
            }
        }
    }

    if (cfg_.qsa_enabled && L > 0u) {
        const uint64_t gb     = cfg_.qsa_groups_layer_bytes();
        const uint64_t gbytes = uint64_t(qsa_valid_groups(s.seq_len)) * cfg_.qsa_head_dim * 2u;
        if (gbytes > 0u) {
            const uint64_t slot_gbase = uint64_t(slot) * L * gb;
            for (uint64_t l = 0; l < L; ++l) {
                if (Status e = batch.enqueue(rb.qsa_groups.view(slot_gbase + l * gb, gbytes), gbytes); !e.ok()) {
                    return fail_restore(e);
                }
            }
        }
        const uint64_t pb = L * cfg_.qsa_pending_layer_bytes();
        if (Status e = batch.enqueue(rb.qsa_pending.view(uint64_t(slot) * pb, pb), pb); !e.ok()) {
            return fail_restore(e);
        }
    }

    if (Status e = batch.finish(); !e.ok()) return fail_restore(e);
    if (batch.write_off != base_off + expect) {
        out->resize(base_off);
        return bad("export_slot_prefix_append: internal byte count mismatch");
    }
    return Status::Ok();
}

Status Qwen4StatePool::import_slot_prefix(uint32_t slot, uint32_t rank, uint32_t token_count, const PleContext& ple,
                                          const PinnedBuffer& stage, std::span<const uint8_t> bytes) {
    if (rank >= cfg_.tp) return bad("import_slot_prefix: rank out of range");
    if (token_count == 0u || token_count > cfg_.max_model_len) return bad("import_slot_prefix: invalid token_count");
    if (Status st = check_slot(slot, "import_slot_prefix"); !st.ok()) return st;
    SlotHost& s = slots_[slot];
    if (s.verify_open) return bad("import_slot_prefix: verify window open");

    const uint32_t pages = (token_count + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    if (s.pages.size() < pages) return bad("import_slot_prefix: ensure_capacity must be called first");
    if (bytes.size() != prefix_rank_bytes(token_count)) return bad("import_slot_prefix: payload size mismatch");

    if (Status d = devices_[rank]->set_current(); !d.ok()) return d;
    HipStream&         st  = devices_[rank]->compute_stream();
    const RankBuffers& rb  = ranks_[rank];
    const uint64_t     rec = s.cur;

    PinnedUploadBatch batch(st, stage, bytes);

    if (const uint64_t b = cfg_.gdn_state_record_bytes(); b > 0u) {
        if (Status e = batch.enqueue(rb.gdn_state.view(rec * b, b), b); !e.ok()) return e;
    }
    if (const uint64_t b = cfg_.gdn_conv_record_bytes(); b > 0u) {
        if (Status e = batch.enqueue(rb.gdn_conv.view(rec * b, b), b); !e.ok()) return e;
    }
    if (const uint64_t b = cfg_.ple_conv_record_bytes(); b > 0u) {
        if (Status e = batch.enqueue(rb.ple_conv.view(rec * b, b), b); !e.ok()) return e;
    }

    const uint64_t L     = cfg_.num_kv_layers();
    const uint64_t k_plb = cfg_.kv_page_layer_bytes();
    const uint64_t v_plb = cfg_.kv_v_page_layer_bytes();
    const uint64_t k_sb  = cfg_.kv_scale_page_layer_bytes();
    const uint64_t v_sb  = cfg_.kv_v_scale_page_layer_bytes();
    for (uint32_t pi = 0; pi < pages; ++pi) {
        const uint64_t pid = uint64_t(s.pages[pi]);
        for (uint64_t l = 0; l < L; ++l) {
            const PagedKvView view = kv(rank, uint32_t(l));
            if (Status e = batch.enqueue(view.k.slice(pid * k_plb, k_plb), k_plb); !e.ok()) return e;
            if (Status e = batch.enqueue(view.v.slice(pid * v_plb, v_plb), v_plb); !e.ok()) return e;
            if (k_sb > 0u) {
                if (Status e = batch.enqueue(view.k_scales.slice(pid * k_sb, k_sb), k_sb); !e.ok()) return e;
            }
            if (v_sb > 0u) {
                if (Status e = batch.enqueue(view.v_scales.slice(pid * v_sb, v_sb), v_sb); !e.ok()) return e;
            }
        }
    }

    if (cfg_.qsa_enabled && L > 0u) {
        const uint64_t gb     = cfg_.qsa_groups_layer_bytes();
        const uint64_t gbytes = uint64_t(qsa_valid_groups(token_count)) * cfg_.qsa_head_dim * 2u;
        if (gbytes > 0u) {
            const uint64_t slot_gbase = uint64_t(slot) * L * gb;
            for (uint64_t l = 0; l < L; ++l) {
                if (Status e = batch.enqueue(rb.qsa_groups.view(slot_gbase + l * gb, gbytes), gbytes); !e.ok()) {
                    return e;
                }
            }
        }
        const uint64_t pb = L * cfg_.qsa_pending_layer_bytes();
        if (Status e = batch.enqueue(rb.qsa_pending.view(uint64_t(slot) * pb, pb), pb); !e.ok()) return e;
    }

    if (Status e = batch.finish(); !e.ok()) return e;
    if (batch.src_off != bytes.size()) return bad("import_slot_prefix: internal byte count mismatch");
    if (rank + 1u == cfg_.tp) {
        s.state_valid = true;
        s.seq_len     = token_count;
        s.ple         = ple;
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
