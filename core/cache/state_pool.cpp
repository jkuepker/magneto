// core/cache/state_pool.cpp — `IStatePool` implementations (spec §2.3.2):
//   1. `IStatePool::create()`          baseline generic pool (BF16 paged KV + fixed per-slot regions)
//   2. `wrap_kv_cache_manager()`       non-owning adapter over a legacy `KVCacheManager`
//   3. `adopt_kv_cache_manager()`      owning variant of the adapter
//
// Every GPU region is a `DeviceView` (ZERO host_ptr). All allocation happens at startup.

#include "magneto/state_pool.hpp"

#include "cache_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto {

namespace {

// ============================================================================
// 1. Baseline generic pool
// ============================================================================
// Scope: BF16 paged KV (one K slab + one V slab covering every layer) and fixed per-slot regions
// (`spec_versioned` regions keep `max_spec_rows` row versions). No prefix reuse yet:
// `lookup_and_restore()` reports zero matched tokens and `capture_snapshot()` is a no-op.
// Sequence length advances through `commit_open()` / is rewound through `truncate()`.
class GenericStatePool final : public IStatePool {
public:
    GenericStatePool(std::vector<HipDevice*> devices, const StateLayout& layout, const EngineConfig& cfg)
        : devices_(std::move(devices)), layout_(layout), cfg_(cfg) {}

    Status init() {
        if (devices_.empty()) {
            return Status::Err(ErrorCode::InvalidArgument, "IStatePool::create: no devices");
        }
        for (HipDevice* d : devices_) {
            if (d == nullptr) return Status::Err(ErrorCode::InvalidArgument, "IStatePool::create: null device");
        }
        if (layout_.page_tokens == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "IStatePool::create: page_tokens == 0");
        }
        if (layout_.kv_device_index >= devices_.size()) {
            return Status::Err(ErrorCode::InvalidArgument, "IStatePool::create: kv_device_index out of range");
        }
        if (layout_.max_spec_rows == 0) layout_.max_spec_rows = 1;

        num_slots_ = std::max<uint32_t>(1u, cfg_.max_num_seqs);
        slots_.assign(num_slots_, Slot{});

        // ---- paged KV ----
        if (layout_.kv_layers > 0) {
            if (layout_.kv_dtype != KVDtype::BF16) {
                return Status::Err(ErrorCode::Unsupported,
                                   "IStatePool::create: generic pool supports BF16 paged KV only");
            }
            if (layout_.kv_heads == 0 || layout_.head_dim == 0) {
                return Status::Err(ErrorCode::InvalidArgument, "IStatePool::create: kv_heads/head_dim == 0");
            }
            max_pages_per_seq_ = (cfg_.max_model_len + layout_.page_tokens - 1u) / layout_.page_tokens;
            page_stride_bytes_ = static_cast<uint64_t>(layout_.page_tokens) * layout_.kv_heads *
                                 layout_.head_dim * sizeof(uint16_t);
            const uint64_t pool_page_bytes = 2ULL * layout_.kv_layers * page_stride_bytes_;
            if (cfg_.kv_budget_mb > 0) {
                total_pages_ = static_cast<uint32_t>(std::min<uint64_t>(
                    (static_cast<uint64_t>(cfg_.kv_budget_mb) << 20) / pool_page_bytes, UINT32_MAX));
            } else {
                total_pages_ = num_slots_ * max_pages_per_seq_;
            }
            if (total_pages_ == 0) total_pages_ = 1;

            HipDevice& dev = *devices_[layout_.kv_device_index];
            const uint64_t slab_bytes = static_cast<uint64_t>(layout_.kv_layers) * total_pages_ * page_stride_bytes_;
            Status st = dev.alloc_device(slab_bytes, &kv_k_);
            if (!st.ok()) return st;
            st = dev.alloc_device(slab_bytes, &kv_v_);
            if (!st.ok()) return st;

            page_table_stride_bytes_ = cache::align_up(static_cast<uint64_t>(max_pages_per_seq_) * sizeof(int32_t),
                                                       kDeviceArenaAlign);
            st = dev.alloc_device(page_table_stride_bytes_ * num_slots_, &page_table_buf_);
            if (!st.ok()) return st;

            free_pages_.reserve(total_pages_);
            for (uint32_t i = 0; i < total_pages_; ++i) {
                free_pages_.push_back(static_cast<int32_t>(total_pages_ - 1u - i));
            }
            for (auto& s : slots_) s.pages.reserve(max_pages_per_seq_);
        }

        // ---- fixed per-slot regions ----
        regions_.resize(layout_.regions.size());
        for (size_t i = 0; i < layout_.regions.size(); ++i) {
            const SlotRegionDesc& d = layout_.regions[i];
            if (d.device_index >= devices_.size()) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "IStatePool::create: region '" + d.name + "' device_index out of range");
            }
            Region& r  = regions_[i];
            r.copies   = d.spec_versioned ? layout_.max_spec_rows : 1u;
            r.stride   = cache::align_up(d.bytes_per_slot, std::max<uint64_t>(d.alignment, kDeviceArenaAlign));
            const uint64_t total = r.stride * r.copies * num_slots_;
            if (total == 0) continue;
            Status st = devices_[d.device_index]->alloc_device(total, &r.buf);
            if (!st.ok()) return st;
            st = devices_[d.device_index]->compute_stream().memset_async(r.buf.view(), 0, total);
            if (!st.ok()) return st;
            region_bytes_total_ += total;
        }
        for (HipDevice* d : devices_) {
            Status st = d->compute_stream().synchronize();
            if (!st.ok()) return st;
        }
        return Status::Ok();
    }

    const StateLayout& layout() const noexcept override { return layout_; }

    Status acquire_slot(uint32_t seq_id, SlotHandle* out) override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "acquire_slot: null out");
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].in_use && slots_[i].seq_id == seq_id) {
                *out = SlotHandle{seq_id, i};
                return Status::Ok();
            }
        }
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].in_use) {
                reset_slot_locked(slots_[i]);
                slots_[i].in_use = true;
                slots_[i].seq_id = seq_id;
                *out = SlotHandle{seq_id, i};
                return Status::Ok();
            }
        }
        return Status::Err(ErrorCode::Busy, "acquire_slot: no free sequence slots");
    }

    void release_slot(SlotHandle slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        Slot* s = find_locked(slot);
        if (s == nullptr) return;
        reset_slot_locked(*s);
        s->in_use = false;
        s->seq_id = 0;
    }

    Status ensure_capacity(SlotHandle slot, HipStream& stream, uint32_t target_len) override {
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "ensure_capacity: target_len exceeds max_model_len");
        }
        std::lock_guard<std::mutex> lk(mu_);
        Slot* s = find_locked(slot);
        if (s == nullptr) return Status::Err(ErrorCode::InvalidArgument, "ensure_capacity: invalid slot");
        if (layout_.kv_layers == 0) return Status::Ok();

        const uint32_t needed = (target_len + layout_.page_tokens - 1u) / layout_.page_tokens;
        bool changed = false;
        while (s->pages.size() < needed) {
            if (free_pages_.empty()) {
                return Status::Err(ErrorCode::OutOfMemory, "ensure_capacity: KV page pool exhausted");
            }
            s->pages.push_back(free_pages_.back());
            free_pages_.pop_back();
            changed = true;
        }
        if (!changed) return Status::Ok();

        std::vector<int32_t> row(max_pages_per_seq_, -1);
        std::copy(s->pages.begin(), s->pages.end(), row.begin());
        const uint64_t bytes = static_cast<uint64_t>(row.size()) * sizeof(int32_t);
        return stream.upload_sync(row.data(), page_table_view_locked(slot.slot_index, bytes), bytes);
    }

    uint32_t seq_len(SlotHandle slot) const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        const Slot* s = find_locked(slot);
        return s != nullptr ? s->seq_len : 0u;
    }

    DeviceView region(SlotHandle slot, uint32_t region_id, uint32_t spec_row = 0) const override {
        if (!slot.valid() || slot.slot_index >= num_slots_ || region_id >= regions_.size()) return DeviceView{};
        const Region& r = regions_[region_id];
        if (!r.buf.valid() || spec_row >= r.copies) return DeviceView{};
        const uint64_t idx = static_cast<uint64_t>(slot.slot_index) * r.copies + spec_row;
        return r.buf.view(idx * r.stride, layout_.regions[region_id].bytes_per_slot);
    }

    DeviceView page_table(SlotHandle slot) const override {
        if (!slot.valid() || slot.slot_index >= num_slots_ || !page_table_buf_.valid()) return DeviceView{};
        return page_table_buf_.view(static_cast<uint64_t>(slot.slot_index) * page_table_stride_bytes_,
                                    static_cast<uint64_t>(max_pages_per_seq_) * sizeof(int32_t));
    }

    KvLayerSlabs kv_layer(uint32_t layer) const override {
        KvLayerSlabs out{};
        if (layer >= layout_.kv_layers || !kv_k_.valid()) return out;
        const uint64_t layer_bytes = static_cast<uint64_t>(total_pages_) * page_stride_bytes_;
        out.k                = kv_k_.view(layer * layer_bytes, layer_bytes);
        out.v                = kv_v_.view(layer * layer_bytes, layer_bytes);
        out.layer            = layer;
        out.kv_heads         = layout_.kv_heads;
        out.head_dim         = layout_.head_dim;
        out.page_tokens      = layout_.page_tokens;
        out.page_stride_bytes = page_stride_bytes_;
        out.kv_dtype         = layout_.kv_dtype;
        return out;
    }

    Status open_verify(SlotHandle slot, uint32_t candidate_rows) override {
        std::lock_guard<std::mutex> lk(mu_);
        Slot* s = find_locked(slot);
        if (s == nullptr) return Status::Err(ErrorCode::InvalidArgument, "open_verify: invalid slot");
        if (candidate_rows > layout_.max_spec_rows) {
            return Status::Err(ErrorCode::InvalidArgument, "open_verify: candidate_rows exceeds max_spec_rows");
        }
        if (static_cast<uint64_t>(s->seq_len) + candidate_rows > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "open_verify: exceeds max_model_len");
        }
        s->open_rows = candidate_rows;
        return Status::Ok();
    }

    void commit_open(SlotHandle slot, uint32_t accepted_plus_bonus) noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        Slot* s = find_locked(slot);
        if (s == nullptr) return;
        const uint64_t n = static_cast<uint64_t>(s->seq_len) + accepted_plus_bonus;
        s->seq_len   = static_cast<uint32_t>(std::min<uint64_t>(n, cfg_.max_model_len));
        s->open_rows = 0;
    }

    void truncate(SlotHandle slot, uint32_t new_len) noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        Slot* s = find_locked(slot);
        if (s == nullptr) return;
        if (new_len < s->seq_len) s->seq_len = new_len;
        s->open_rows = 0;
    }

    Status lookup_and_restore(SlotHandle, HipStream&, std::span<const int32_t>, PrefixMatch* out) override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: null out");
        *out = PrefixMatch{};
        return Status::Ok();
    }

    Status capture_snapshot(SlotHandle, HipStream&, std::span<const int32_t>) override { return Status::Ok(); }

    PoolTelemetry telemetry() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        PoolTelemetry t{};
        t.pages_total        = total_pages_;
        t.pages_used         = total_pages_ - static_cast<uint32_t>(free_pages_.size());
        t.slots_total        = num_slots_;
        for (const Slot& s : slots_) t.slots_used += s.in_use ? 1u : 0u;
        t.region_bytes_total = region_bytes_total_;
        return t;
    }

private:
    struct Slot {
        bool                 in_use   = false;
        uint32_t             seq_id   = 0;
        uint32_t             seq_len  = 0;
        uint32_t             open_rows = 0;
        std::vector<int32_t> pages;
    };

    struct Region {
        DeviceBuffer buf;
        uint64_t     stride = 0;
        uint32_t     copies = 1;
    };

    Slot* find_locked(SlotHandle h) noexcept {
        if (!h.valid() || h.slot_index >= slots_.size()) return nullptr;
        Slot& s = slots_[h.slot_index];
        return (s.in_use && s.seq_id == h.seq_id) ? &s : nullptr;
    }
    const Slot* find_locked(SlotHandle h) const noexcept {
        if (!h.valid() || h.slot_index >= slots_.size()) return nullptr;
        const Slot& s = slots_[h.slot_index];
        return (s.in_use && s.seq_id == h.seq_id) ? &s : nullptr;
    }

    void reset_slot_locked(Slot& s) {
        for (int32_t p : s.pages) free_pages_.push_back(p);
        s.pages.clear();
        s.seq_len   = 0;
        s.open_rows = 0;
    }

    DeviceView page_table_view_locked(uint32_t slot_index, uint64_t bytes) const noexcept {
        return page_table_buf_.view(static_cast<uint64_t>(slot_index) * page_table_stride_bytes_, bytes);
    }

    std::vector<HipDevice*> devices_;
    StateLayout             layout_;
    EngineConfig            cfg_;

    mutable std::mutex mu_;
    std::vector<Slot>  slots_;
    uint32_t           num_slots_ = 0;

    DeviceBuffer         kv_k_;
    DeviceBuffer         kv_v_;
    DeviceBuffer         page_table_buf_;
    uint64_t             page_stride_bytes_       = 0;
    uint64_t             page_table_stride_bytes_ = 0;
    uint32_t             max_pages_per_seq_       = 0;
    uint32_t             total_pages_             = 0;
    std::vector<int32_t> free_pages_;

    std::vector<Region> regions_;
    uint64_t            region_bytes_total_ = 0;
};

// ============================================================================
// 2. `KVCacheManager` adapter (inkling2 legacy pool)
// ============================================================================
class KvManagerPool final : public IStatePool {
public:
    KvManagerPool(KVCacheManager* mgr, std::unique_ptr<KVCacheManager> owned, const StateLayout& layout)
        : mgr_(mgr), owned_(std::move(owned)), layout_(layout) {
        static constexpr const char* kNames[static_cast<size_t>(KvCacheManagerRegion::Count)] = {
            "full_hot_bf16", "swa_kv_rings", "swa_ring_snapshot", "conv_rings",
            "dflash_kv_rings", "dspark_kv_rings", "dspark_f_rnn_ring",
        };
        layout_.regions.clear();
        for (const char* n : kNames) {
            SlotRegionDesc d{};
            d.name     = n;
            d.snapshot = true;
            layout_.regions.push_back(std::move(d));
        }
    }

    const StateLayout& layout() const noexcept override { return layout_; }

    Status acquire_slot(uint32_t seq_id, SlotHandle* out) override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "acquire_slot: null out");
        SequenceKVState* st = nullptr;
        Status s = mgr_->acquire_slot(seq_id, &st);
        if (!s.ok()) return s;
        std::lock_guard<std::mutex> lk(mu_);
        slots_[st->slot_index] = st;
        *out = SlotHandle{seq_id, st->slot_index};
        return Status::Ok();
    }

    void release_slot(SlotHandle slot) override {
        mgr_->release_slot(slot.seq_id);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(slot.slot_index);
        if (it != slots_.end() && it->second != nullptr && it->second->seq_id == slot.seq_id) {
            slots_.erase(it);
        }
    }

    Status ensure_capacity(SlotHandle slot, HipStream& stream, uint32_t target_len) override {
        SequenceKVState* st = state(slot);
        if (st == nullptr) return Status::Err(ErrorCode::InvalidArgument, "ensure_capacity: invalid slot");
        return mgr_->ensure_capacity(*st, stream, target_len);
    }

    uint32_t seq_len(SlotHandle slot) const noexcept override {
        const SequenceKVState* st = state(slot);
        return st != nullptr ? st->seq_len : 0u;
    }

    DeviceView region(SlotHandle slot, uint32_t region_id, uint32_t spec_row = 0) const override {
        const SequenceKVState* st = state(slot);
        if (st == nullptr || spec_row != 0) return DeviceView{};
        switch (static_cast<KvCacheManagerRegion>(region_id)) {
            case KvCacheManagerRegion::FullHotBf16:     return st->full_hot_bf16;
            case KvCacheManagerRegion::SwaKvRings:      return st->swa_kv_rings;
            case KvCacheManagerRegion::SwaRingSnapshot: return st->swa_ring_snapshot;
            case KvCacheManagerRegion::ConvRings:       return st->conv_rings;
            case KvCacheManagerRegion::DFlashKvRings:   return st->dflash_kv_rings;
            case KvCacheManagerRegion::DsparkKvRings:   return st->dspark_kv_rings;
            case KvCacheManagerRegion::DsparkFRnnRing:  return st->dspark_f_rnn_ring;
            case KvCacheManagerRegion::Count:           break;
        }
        return DeviceView{};
    }

    DeviceView page_table(SlotHandle slot) const override {
        const SequenceKVState* st = state(slot);
        return st != nullptr ? st->full_page_table_gpu : DeviceView{};
    }

    // Slab layout owned by the manager: [layers, pages_total, page_stride] (layer-major).
    KvLayerSlabs kv_layer(uint32_t layer) const override {
        KvLayerSlabs out{};
        const uint32_t layers = layout_.kv_layers;
        const uint32_t pages  = mgr_->pages_total();
        if (layers == 0 || layer >= layers || pages == 0) return out;
        const DeviceView k = mgr_->full_kv_slab_k();
        const DeviceView v = mgr_->full_kv_slab_v();
        if (!k.valid() || !v.valid()) return out;
        const uint64_t k_layer = k.size / layers;
        const uint64_t v_layer = v.size / layers;
        out.k = k.slice(layer * k_layer, k_layer);
        out.v = v.slice(layer * v_layer, v_layer);
        const DeviceView sk = mgr_->full_kv_scales_k();
        const DeviceView sv = mgr_->full_kv_scales_v();
        if (sk.valid()) out.scales_k = sk.slice(layer * (sk.size / layers), sk.size / layers);
        if (sv.valid()) out.scales_v = sv.slice(layer * (sv.size / layers), sv.size / layers);
        out.layer             = layer;
        out.kv_heads          = layout_.kv_heads;
        out.head_dim          = layout_.head_dim;
        out.page_tokens       = layout_.page_tokens;
        out.page_stride_bytes = k_layer / pages;
        out.kv_dtype          = layout_.kv_dtype;
        return out;
    }

    Status open_verify(SlotHandle slot, uint32_t candidate_rows) override {
        SequenceKVState* st = state(slot);
        if (st == nullptr) return Status::Err(ErrorCode::InvalidArgument, "open_verify: invalid slot");
        return mgr_->open_verify(*st, candidate_rows);
    }

    void commit_open(SlotHandle slot, uint32_t accepted_plus_bonus) noexcept override {
        if (SequenceKVState* st = state(slot)) mgr_->commit_open(*st, accepted_plus_bonus);
    }

    void truncate(SlotHandle slot, uint32_t new_len) noexcept override {
        if (SequenceKVState* st = state(slot)) mgr_->truncate(*st, new_len);
    }

    Status lookup_and_restore(SlotHandle slot, HipStream& stream, std::span<const int32_t> tokens,
                              PrefixMatch* out) override {
        SequenceKVState* st = state(slot);
        if (st == nullptr) return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: invalid slot");
        return mgr_->lookup_and_restore(*st, stream, tokens.data(), static_cast<uint32_t>(tokens.size()), out);
    }

    Status capture_snapshot(SlotHandle slot, HipStream& stream, std::span<const int32_t> tokens) override {
        SequenceKVState* st = state(slot);
        if (st == nullptr) return Status::Err(ErrorCode::InvalidArgument, "capture_snapshot: invalid slot");
        return mgr_->capture_prompt_snapshot(*st, stream, tokens.data(), static_cast<uint32_t>(tokens.size()));
    }

    PoolTelemetry telemetry() const noexcept override {
        PoolTelemetry t{};
        t.pages_used              = mgr_->pages_used();
        t.pages_total             = mgr_->pages_total();
        t.ssd_hits_total          = mgr_->ssd_hits_total();
        t.ssd_read_bytes_total    = mgr_->ssd_read_bytes_total();
        t.ssd_read_seconds_total  = mgr_->ssd_read_seconds_total();
        std::lock_guard<std::mutex> lk(mu_);
        t.slots_used = static_cast<uint32_t>(slots_.size());
        t.slots_total = t.slots_used; // The manager does not expose its slot capacity.
        return t;
    }

    KVCacheManager*  legacy_kv_cache_manager() noexcept override { return mgr_; }
    SequenceKVState* legacy_slot_state(SlotHandle slot) noexcept override { return state(slot); }

private:
    SequenceKVState* state(SlotHandle h) const noexcept {
        if (!h.valid()) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(h.slot_index);
        if (it == slots_.end() || it->second == nullptr || it->second->seq_id != h.seq_id) {
            return nullptr;
        }
        return it->second;
    }

    KVCacheManager*                     mgr_;
    std::unique_ptr<KVCacheManager>     owned_;
    StateLayout                         layout_;
    mutable std::mutex                  mu_;
    std::unordered_map<uint32_t, SequenceKVState*> slots_;
};

} // namespace

Status IStatePool::create(std::span<HipDevice* const> devices,
                          const StateLayout& layout,
                          const EngineConfig& cfg,
                          std::unique_ptr<IStatePool>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "IStatePool::create: null out");
    auto pool = std::make_unique<GenericStatePool>(std::vector<HipDevice*>(devices.begin(), devices.end()),
                                                   layout, cfg);
    Status st = pool->init();
    if (!st.ok()) return st;
    *out = std::move(pool);
    return Status::Ok();
}

std::unique_ptr<IStatePool> wrap_kv_cache_manager(KVCacheManager& mgr, const StateLayout& layout) {
    return std::make_unique<KvManagerPool>(&mgr, nullptr, layout);
}

std::unique_ptr<IStatePool> adopt_kv_cache_manager(std::unique_ptr<KVCacheManager> mgr,
                                                   const StateLayout& layout) {
    if (!mgr) return nullptr;
    KVCacheManager* raw = mgr.get();
    return std::make_unique<KvManagerPool>(raw, std::move(mgr), layout);
}

} // namespace magneto
