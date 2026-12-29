// models/qwen4/tests/test_qwen4_snapshot_lru.cpp — CPU property tests of the bounded device snapshot LRU.
// The real Qwen4StatePool runs on a fake device whose stream DEFERS every copy until it is synchronized, so an
// eviction that overwrote a record before an earlier restore consumed it would be caught. No GPU, no model files.

#include "../src/qwen4_state.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

using namespace magneto;
using namespace magneto::qwen4;

static int g_fail = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

namespace {

class FakeStream final : public HipStream {
public:
    void*   native_handle() const noexcept override { return nullptr; }
    int32_t device_id() const noexcept override { return -1; }
    Status  upload_sync(const void* src, const DeviceView& dst, uint64_t n) override {
        (void)synchronize();
        std::memcpy(dst.dev_ptr, src, n);
        return Status::Ok();
    }
    Status upload_async(const PinnedView& src, const DeviceView& dst, uint64_t n) override {
        return copy(src.host_ptr, dst.dev_ptr, n);
    }
    Status download_sync(const DeviceView& src, void* dst, uint64_t n) override {
        (void)synchronize();
        std::memcpy(dst, src.dev_ptr, n);
        return Status::Ok();
    }
    Status download_async(const DeviceView& src, const PinnedView& dst, uint64_t n) override {
        return copy(src.dev_ptr, dst.host_ptr, n);
    }
    Status copy_d2d_async(const DeviceView& src, const DeviceView& dst, uint64_t n) override {
        CHECK(n <= src.size && n <= dst.size);
        return copy(src.dev_ptr, dst.dev_ptr, n);
    }
    Status memset_async(const DeviceView& dst, uint8_t v, uint64_t n) override {
        ops_.push_back([p = dst.dev_ptr, v, n] { std::memset(p, v, n); });
        return Status::Ok();
    }
    Status record_event(const HipEvent&) override { return Status::Ok(); }
    Status wait_event(const HipEvent&) override { return Status::Ok(); }
    Status synchronize() override {
        for (auto& op : ops_) op();
        ops_.clear();
        return Status::Ok();
    }
    Status begin_capture() override { return Status::Err(ErrorCode::Unsupported, "fake"); }
    Status end_capture(std::unique_ptr<HipGraphExec>*) override { return Status::Err(ErrorCode::Unsupported, "fake"); }
    bool   is_capturing() const noexcept override { return false; }
    Status launch_graph(const HipGraphExec&) override { return Status::Err(ErrorCode::Unsupported, "fake"); }

private:
    Status copy(const void* src, void* dst, uint64_t n) {
        CHECK(src != nullptr && dst != nullptr);
        ops_.push_back([src, dst, n] { std::memcpy(dst, src, n); });
        return Status::Ok();
    }
    std::vector<std::function<void()>> ops_;
};

class FakeDevice final : public HipDevice {
public:
    const HipDeviceCapabilities& caps() const noexcept override { return caps_; }
    Status mem_info(HipMemInfo* out) const override {
        out->free_bytes = 0;
        return Status::Ok();
    }
    Status set_current() const override { return Status::Ok(); }
    Status alloc_device(uint64_t bytes, DeviceBuffer* out) override {
        mem_.push_back(std::make_unique<uint8_t[]>(bytes));
        *out = DeviceBuffer::adopt(mem_.back().get(), bytes, -1);
        return Status::Ok();
    }
    Status alloc_pinned(uint64_t, PinnedBuffer*) override { return Status::Err(ErrorCode::Unsupported, "fake"); }
    PinnedPool&       pinned_pool() noexcept override { std::abort(); }
    HipStream&        compute_stream() noexcept override { return stream; }
    HipStream&        transfer_stream() noexcept override { std::abort(); }
    HipBlasLtContext& blaslt() noexcept override { std::abort(); }
    Status            synchronize_device() override { return stream.synchronize(); }

    FakeStream stream;

private:
    HipDeviceCapabilities                   caps_{};
    std::vector<std::unique_ptr<uint8_t[]>> mem_;
};

Qwen4StateConfig tiny(uint32_t tp, uint32_t slots, uint32_t dev_snapshots) {
    Qwen4StateConfig c;
    c.tp = tp, c.num_slots = slots, c.max_model_len = 64, c.page_tokens = 16, c.num_pages = slots * 4u;
    c.num_linear_layers = 2, c.gdn_nk_local = 1, c.gdn_nv_local = 1;
    c.num_ple_layers = 1, c.ple_channels = 16;
    c.num_full_layers = 1, c.nkv_local = 1, c.qsa_enabled = true;
    c.dev_snapshots = dev_snapshots;
    return c;
}

struct Rig {
    std::vector<std::unique_ptr<FakeDevice>> devs;
    std::unique_ptr<Qwen4StatePool>          pool;

    explicit Rig(const Qwen4StateConfig& c) {
        std::vector<HipDevice*> dp;
        for (uint32_t r = 0; r < c.tp; ++r) {
            devs.push_back(std::make_unique<FakeDevice>());
            dp.push_back(devs.back().get());
        }
        const Status s = Qwen4StatePool::create(c, dp, &pool);
        if (!s.ok()) std::fprintf(stderr, "create: %s\n", s.message.c_str());
        CHECK(s.ok() && pool != nullptr);
    }
    void sync() {
        for (auto& d : devs) (void)d->stream.synchronize();
    }

    // Visits every 32-bit word of the slot's live recurrent record (GDN S, GDN conv, PLE conv) and QSA pending ring.
    template <class Fn>
    void each_word(uint32_t slot, Fn fn) {
        sync();  // a forward step (the host write here) runs after everything queued before it
        const Qwen4StateConfig& c   = pool->config();
        const uint64_t          rec = uint64_t(pool->current_record(slot));
        uint64_t                i   = 0;
        const auto walk = [&](const DeviceView& base, uint64_t off, uint64_t bytes) {
            uint32_t* w = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(base.dev_ptr) + off);
            for (uint64_t k = 0; k < bytes / 4u; ++k) fn(w[k], i++);
        };
        for (uint32_t r = 0; r < c.tp; ++r) {
            for (uint32_t l = 0; l < c.num_linear_layers; ++l) {
                const SlotStateView s = pool->gdn_state(r, l), v = pool->gdn_conv(r, l);
                walk(s.base, rec * s.stride_bytes, c.gdn_state_layer_bytes());
                walk(v.base, rec * v.stride_bytes, c.gdn_conv_layer_bytes());
            }
            const SlotStateView p = pool->ple_conv(r, 0);
            walk(p.base, rec * p.stride_bytes, c.ple_conv_layer_bytes());
            const QsaBuffers q = pool->qsa(r, 0);
            walk(q.ik_pending.base, slot * q.ik_pending.stride_bytes, c.qsa_pending_layer_bytes());
        }
    }
    // Raw bit patterns (NaN payloads, denormals, -0.0f included): any lossy step changes bytes.
    static uint32_t pattern(uint64_t tag, uint64_t i) {
        uint64_t x = (tag * 0x9E3779B97F4A7C15ULL) ^ i;
        x ^= x >> 30, x *= 0xBF58476D1CE4E5B9ULL, x ^= x >> 27, x *= 0x94D049BB133111EBULL;
        return uint32_t(x >> 32);
    }
    void write(uint32_t slot, uint64_t tag) {
        each_word(slot, [&](uint32_t& w, uint64_t i) { w = pattern(tag, i); });
    }
    bool holds(uint32_t slot, uint64_t tag) {
        bool ok = true;
        each_word(slot, [&](uint32_t& w, uint64_t i) { ok = ok && w == pattern(tag, i); });
        return ok;
    }
};

void test_layout_and_env() {
    for (uint32_t tp : {1u, 2u}) {
        Qwen4StateConfig c = tiny(tp, 16, kQ4DefaultDevSnapshots);
        c.spec_rows        = 4;
        const uint32_t scratch = c.actual_spec_scratch_records();
        CHECK(c.snap_dev_entries() == 4u && c.scratch_base() == 20u && c.total_records() == 20u + scratch);
        c.dev_snapshots = 16;  // rollback: the pre-LRU record count (one snapshot per slot)
        CHECK(c.snap_dev_entries() == 16u && c.total_records() == 32u + scratch);
        c.dev_snapshots = 100;
        CHECK(c.snap_dev_entries() == 16u);
        c.dev_snapshots = 0;
        CHECK(c.snap_dev_entries() == 0u && c.scratch_base() == 16u);
        c.dev_snapshots = 4, c.enable_snapshots = false;
        CHECK(c.snap_dev_entries() == 0u && c.scratch_base() == 16u);
    }
    CHECK(qwen4_dev_snapshots_from_env(nullptr, 4u) == 4u);
    CHECK(qwen4_dev_snapshots_from_env("", 4u) == 4u);
    CHECK(qwen4_dev_snapshots_from_env("16", 4u) == 16u);
    CHECK(qwen4_dev_snapshots_from_env("0", 4u) == 0u);
    for (const char* bad : {"-1", "4x", " 4", "99999999999"}) CHECK(qwen4_dev_snapshots_from_env(bad, 4u) == 4u);

    // With no device snapshot record there is no snapshot copy of the QSA pending ring either.
    Rig off(tiny(1, 4, 0)), on(tiny(1, 4, 1));
    const uint64_t pending_off = off.pool->metrics().qsa_pending_bytes, pending_on = on.pool->metrics().qsa_pending_bytes;
    CHECK(pending_off > 0u && pending_on * 2u == pending_off * 3u);
    CHECK(on.pool->metrics().total_bytes_per_rank > off.pool->metrics().total_bytes_per_rank);

    CHECK(off.pool->allocate_slot(0).ok());
    CHECK(off.pool->snapshot_recurrent(0).code == ErrorCode::Unsupported);
    CHECK(off.pool->restore_recurrent(0).code == ErrorCode::Unsupported);
}

// A restore enqueued BEFORE an eviction reuses its record must still deliver the old bytes (stream order).
void test_restore_then_evict() {
    Rig rig(tiny(2, 4, 1));
    for (uint32_t s = 0; s < 2u; ++s) CHECK(rig.pool->allocate_slot(s).ok());
    rig.write(0, 10), rig.write(1, 20);
    rig.pool->commit_tokens(0, 3, PleContext::initial(0));
    rig.pool->commit_tokens(1, 5, PleContext::initial(0));
    CHECK(rig.pool->snapshot_recurrent(0).ok());
    rig.write(0, 11);
    CHECK(rig.pool->restore_recurrent(0).ok());
    CHECK(rig.pool->snapshot_recurrent(1).ok());  // evicts slot 0 while its restore is still queued
    CHECK(!rig.pool->has_snapshot(0) && rig.pool->has_snapshot(1));
    CHECK(rig.holds(0, 10));
    CHECK(!rig.pool->restore_recurrent(0).ok());
    CHECK(rig.pool->metrics().snap_evictions == 1u);
}

void test_random(uint32_t tp, uint32_t slots, uint32_t entries, uint32_t seed) {
    Rig          rig(tiny(tp, slots, entries));
    std::mt19937 rng(seed);
    struct Slot {
        uint64_t live = 0, snap = 0;
        uint32_t len = 0, snap_len = 0;
        bool     valid = false, has = false, snap_valid = false, pinned = false;
    };
    std::vector<Slot>     ref(slots);
    std::vector<uint32_t> lru;  // slots holding a device record, least recently used first
    const auto lru_drop = [&](uint32_t s) { lru.erase(std::remove(lru.begin(), lru.end(), s), lru.end()); };
    const auto lru_has  = [&](uint32_t s) { return std::find(lru.begin(), lru.end(), s) != lru.end(); };
    uint64_t next_tag = 1, evictions = 0;
    uint32_t busy = 0, restores = 0;
    for (uint32_t s = 0; s < slots; ++s) CHECK(rig.pool->allocate_slot(s).ok());

    for (uint32_t step = 0; step < 1500u; ++step) {
        const uint32_t s = rng() % slots;
        Slot&          m = ref[s];
        switch (rng() % 8u) {
        case 0:  // forward step
            m.live = next_tag++, m.len = 1u + rng() % 60u, m.valid = true;
            rig.write(s, m.live);
            rig.pool->commit_tokens(s, m.len, PleContext::initial(int32_t(m.len)));
            break;
        case 1:
        case 2: {  // snapshot
            const Status st = rig.pool->snapshot_recurrent(s);
            if (m.valid && !lru_has(s) && lru.size() == entries) {
                const auto victim = std::find_if(lru.begin(), lru.end(), [&](uint32_t o) { return !ref[o].pinned; });
                if (victim == lru.end()) {
                    CHECK(st.code == ErrorCode::Busy);
                    ++busy;
                    break;
                }
                ref[*victim].has = false;
                lru.erase(victim);
                ++evictions;
            }
            CHECK(st.ok());
            lru_drop(s);
            if (m.valid) lru.push_back(s);
            else m.pinned = false;
            // A state-less snapshot only saves the pending ring; `live` is then whatever the record holds.
            m.has = true, m.snap = m.live, m.snap_len = m.len, m.snap_valid = m.valid;
            break;
        }
        case 3: {  // restore
            const Status st = rig.pool->restore_recurrent(s);
            CHECK(st.ok() == m.has);
            if (!m.has) break;
            ++restores;
            CHECK(rig.pool->seq_len(s) == m.snap_len);
            CHECK(rig.pool->state_valid(s) == m.snap_valid);
            m.len = m.snap_len, m.valid = m.snap_valid;
            if (m.snap_valid) {
                m.live = m.snap;
                CHECK(rig.holds(s, m.live));
                lru_drop(s);
                lru.push_back(s);
            } else {
                m.live = next_tag++;
                rig.write(s, m.live);  // record + ring are only partly restored: overwrite
            }
            break;
        }
        case 4:
            CHECK(rig.pool->pin_snapshot(s).ok() == m.has);
            if (m.has && lru_has(s)) m.pinned = true;
            break;
        case 5:
            rig.pool->unpin_snapshot(s);
            m.pinned = false;
            break;
        case 6:
            if (rng() % 3u != 0u) break;
            if (rng() % 2u == 0u) {
                CHECK(rig.pool->reset_slot(s).ok());
            } else {
                rig.pool->free_slot(s);
                CHECK(rig.pool->allocate_slot(s).ok());
            }
            lru_drop(s);
            m.len = 0, m.valid = false, m.has = false, m.pinned = false;
            break;
        default:  // the live record is never disturbed by other slots' snapshots / evictions
            if (m.valid) CHECK(rig.holds(s, m.live));
            break;
        }
        CHECK(rig.pool->has_snapshot(s) == m.has);
        for (uint32_t o = 0; o < slots; ++o) CHECK(rig.pool->has_snapshot(o) == ref[o].has);
        CHECK(lru.size() <= entries);
        if (g_fail != 0) {
            std::fprintf(stderr, "stopping at tp=%u entries=%u seed=%u step=%u\n", tp, entries, seed, step);
            return;
        }
    }
    CHECK(rig.pool->metrics().snap_evictions == evictions);
    CHECK(restores > 0u);
    if (entries < slots) CHECK(evictions > 0u);
    if (entries == 1u) CHECK(busy > 0u);
}

} // namespace

int main() {
    test_layout_and_env();
    test_restore_then_evict();
    for (uint32_t tp : {1u, 2u}) {
        for (uint32_t entries : {1u, 3u, 6u}) test_random(tp, 6, entries, 0x5A0u + tp * 10u + entries);
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "test_qwen4_snapshot_lru: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_qwen4_snapshot_lru: OK\n");
    return 0;
}
