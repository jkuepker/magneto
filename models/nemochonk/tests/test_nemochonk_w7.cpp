// models/nemochonk/tests/test_nemochonk_w7.cpp — Wave 7 CPU property tests: speculative record leases, the exact F32
// device-LRU / host snapshot tier, KV page accounting, batch-adaptive MTP depth and 4-wide Sparse-W2 parity.
// The real NemoChonkStatePool runs on a fake device whose stream DEFERS every copy until it is synchronized, so a copy
// that relied on an earlier one having finished on the host would be caught. No GPU, no model files.

#include "../src/nemochonk_state.hpp"
#include "../src/nemochonk_vram_pools.hpp"
#include "../kernels/nemochonk_dsa_moe.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace magneto;
using namespace magneto::nemochonk;

static int g_fail = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

namespace {

// =========================================================================================================
// Fake device: "VRAM" is host memory, async copies run at the next synchronization, in order.
// =========================================================================================================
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
        ++h2d;
        return copy(src.host_ptr, src.size, dst.dev_ptr, dst.size, n);
    }
    Status download_sync(const DeviceView& src, void* dst, uint64_t n) override {
        (void)synchronize();
        std::memcpy(dst, src.dev_ptr, n);
        return Status::Ok();
    }
    Status download_async(const DeviceView& src, const PinnedView& dst, uint64_t n) override {
        ++d2h;
        return copy(src.dev_ptr, src.size, dst.host_ptr, dst.size, n);
    }
    Status copy_d2d_async(const DeviceView& src, const DeviceView& dst, uint64_t n) override {
        return copy(src.dev_ptr, src.size, dst.dev_ptr, dst.size, n);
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

    uint64_t h2d = 0, d2h = 0;

private:
    Status copy(const void* src, uint64_t src_n, void* dst, uint64_t dst_n, uint64_t n) {
        CHECK(src != nullptr && dst != nullptr && n <= src_n && n <= dst_n);
        ops_.push_back([src, dst, n] { std::memcpy(dst, src, n); });
        return Status::Ok();
    }
    std::vector<std::function<void()>> ops_;
};

class FakeDevice final : public HipDevice {
public:
    explicit FakeDevice(uint64_t free_bytes) : free_(free_bytes) {}
    const HipDeviceCapabilities& caps() const noexcept override { return caps_; }
    Status mem_info(HipMemInfo* out) const override {
        out->free_bytes = free_;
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
    uint64_t                                free_;
    std::vector<std::unique_ptr<uint8_t[]>> mem_;
};

struct PoolRig {
    std::vector<std::unique_ptr<FakeDevice>> devs;
    std::vector<std::vector<uint8_t>>        host;
    std::unique_ptr<NemoChonkStatePool>      pool;

    PoolRig(const NemoChonkStateConfig& c, uint64_t free_bytes = 0) {
        std::vector<HipDevice*>   dp;
        std::vector<PinnedBuffer> hb;
        host.reserve(c.tp);
        for (uint32_t r = 0; r < c.tp; ++r) {
            devs.push_back(std::make_unique<FakeDevice>(free_bytes));
            dp.push_back(devs.back().get());
            host.emplace_back(c.snap_host_bytes() + 1u, uint8_t(0xEE));
            hb.push_back(PinnedBuffer::adopt(host.back().data(), host.back().size(), nullptr));
        }
        const Status s = NemoChonkStatePool::create(c, dp, &pool, hb);
        if (!s.ok()) std::fprintf(stderr, "create: %s\n", s.message.c_str());
        CHECK(s.ok() && pool != nullptr);
    }
};

NemoChonkStateConfig tiny(uint32_t tp, uint32_t slots) {
    NemoChonkStateConfig c;
    c.tp = tp, c.num_slots = slots, c.max_model_len = 64, c.page_tokens = 16, c.num_pages = slots * 4u;
    c.num_gdp_layers = 2, c.gdp_heads_local = 1, c.gdp_conv_channels = 40;
    c.num_dsa_layers = 1, c.dsa_head_dim = 8, c.index_head_dim = 8;
    return c;
}

// Record contents: a deterministic stream of raw 32-bit patterns (NaN payloads, denormals, -0.0f included), so any
// lossy step (BF16, flush-to-zero, NaN quieting) changes bytes.
uint32_t pattern(uint64_t tag, uint32_t rank, uint32_t kind, uint64_t i) {
    uint64_t x = tag * 0x9E3779B97F4A7C15ULL ^ (uint64_t(rank) << 57) ^ (uint64_t(kind) << 61) ^ i;
    x ^= x >> 30, x *= 0xBF58476D1CE4E5B9ULL, x ^= x >> 27, x *= 0x94D049BB133111EBULL;
    return uint32_t(x >> 32);
}

template <class Fn>
void each_record_word(PoolRig& rig, uint32_t rec, Fn fn) {
    const NemoChonkStateConfig& c = rig.pool->config();
    for (uint32_t r = 0; r < c.tp; ++r) {
        for (uint32_t kind = 0; kind < 2u; ++kind) {
            const NcRecordView v     = kind == 0u ? rig.pool->gdp_state(r, 0) : rig.pool->gdp_conv(r, 0);
            uint32_t* const    words = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(v.layer0.dev_ptr) +
                                                                rec * v.record_stride);
            for (uint64_t i = 0; i < v.record_stride / 4u; ++i) fn(words[i], r, kind, i);
        }
    }
}

void write_record(PoolRig& rig, uint32_t rec, uint64_t tag) {
    for (auto& d : rig.devs) (void)d->stream.synchronize();   // a forward runs after everything queued before it
    each_record_word(rig, rec, [&](uint32_t& w, uint32_t r, uint32_t k, uint64_t i) { w = pattern(tag, r, k, i); });
}

bool record_is(PoolRig& rig, uint32_t rec, uint64_t tag) {
    for (auto& d : rig.devs) (void)d->stream.synchronize();
    bool ok = true;
    each_record_word(rig, rec, [&](uint32_t& w, uint32_t r, uint32_t k, uint64_t i) { ok = ok && w == pattern(tag, r, k, i); });
    return ok;
}

// =========================================================================================================
// 1. Lease pool: 500 random steps of 16 slots over 4 leases x 3 records
// =========================================================================================================
void test_spec_leases() {
    constexpr uint32_t S = 16, L = 4, K = 3, kBase = 20;
    NcSpecLeasePool    p;
    p.init(S, L, K, kBase);
    std::array<uint32_t, S> cur{};
    for (uint32_t s = 0; s < S; ++s) cur[s] = s;
    std::mt19937 rng(0x5EC);
    uint32_t     refused = 0, granted = 0;

    const auto check = [&] {
        std::set<int32_t> seen;
        uint32_t          held = 0;
        for (uint32_t s = 0; s < S; ++s) {
            CHECK(seen.insert(int32_t(cur[s])).second);
            held += p.held(s) ? 1u : 0u;
            for (uint32_t j = 0; j < K; ++j) {
                if (p.held(s)) CHECK(p.record(s, j) >= 0 && seen.insert(p.record(s, j)).second);
                else CHECK(p.record(s, j) == -1);
            }
        }
        CHECK(held <= L);
        CHECK(p.free_leases() == L - held);   // nothing leaked, nothing duplicated
        CHECK(p.record(0, K) == -1 && p.record(S, 0) == -1);
    };
    for (uint32_t step = 0; step < 500u; ++step) {
        const uint32_t s = rng() % S;
        if (!p.held(s)) {
            const bool room = p.free_leases() > 0u;
            CHECK(p.acquire(s) == room);   // refused only when every lease is in use
            (room ? granted : refused) += 1u;
            } else if (rng() % 2u == 0u) {
            const int32_t before = p.record(s, 0);
            CHECK(p.acquire(s) && p.record(s, 0) == before);   // idempotent
        } else {
            const uint32_t rows = 1u + rng() % (K + 1u);
            if (rows >= 2u) {
                const int32_t want = p.record(s, rows - 2u);
                CHECK(p.swap_committed(s, rows - 2u, &cur[s]) && int32_t(cur[s]) == want);
            }
            p.release(s);
            p.release(s);   // double release is a no-op
        }
        check();
    }
    CHECK(granted > 50u && refused > 50u);
    for (uint32_t s = 0; s < S; ++s) p.release(s);
    CHECK(p.free_leases() == L);
    // Bounded wait: 16 contenders retrying in turn, each lease returned after one verify -> all served in S / L rounds.
    std::vector<uint32_t> waiting(S);
    for (uint32_t s = 0; s < S; ++s) waiting[s] = s;
    uint32_t rounds = 0;
    for (; !waiting.empty() && rounds < S; ++rounds) {
        std::vector<uint32_t> got, still;
        for (uint32_t s : waiting) (p.acquire(s) ? got : still).push_back(s);
        CHECK(got.size() == std::min<size_t>(L, waiting.size()));
        for (uint32_t s : got) p.release(s);
        waiting = still;
    }
    CHECK(rounds == S / L);
    uint32_t c0 = cur[0];
    CHECK(!p.swap_committed(0, 0, &c0) && c0 == cur[0]);   // no lease: no swap
    CHECK(!p.acquire(S));
    p.init(S, L, 0u, kBase);   // --spec off
    CHECK(!p.acquire(0) && p.free_leases() == 0u && p.leases() == 0u);
}

// The same through NemoChonkStatePool: accepted states are the written ones, a refused slot keeps decoding.
void test_pool_spec_accept() {
    for (uint32_t tp : {1u, 2u}) {
        NemoChonkStateConfig c = tiny(tp, 6);
        c.enable_snapshots     = false;
        c.spec_records_per_slot = 3, c.max_spec_seqs = 2;
        CHECK(c.total_records() == 6u + 2u * 3u);
        PoolRig                 rig(c);
        NemoChonkStatePool&     p = *rig.pool;
        std::array<uint64_t, 6> tag{};
        std::array<uint32_t, 6> len{};
        uint64_t                next = 1;
        std::mt19937            rng(77u + tp);
        for (uint32_t s = 0; s < 6u; ++s) CHECK(p.allocate_slot(s).ok());
        uint32_t plain = 0, spec = 0;
        for (uint32_t step = 0; step < 500u; ++step) {
            const uint32_t s = rng() % 6u;
            if (len[s] > 0u && rng() % 3u != 0u && p.acquire_spec(s)) {
                if (rng() % 2u == 0u) continue;   // drafted, verified in a later step
                const uint32_t R = 2u + rng() % 3u, a = 1u + rng() % R;
                std::array<uint64_t, 4> t{};
                for (uint32_t j = 0; j < R; ++j) {
                    t[j] = next++;
                    write_record(rig, uint32_t(j == 0u ? p.current_record(s) : p.spec_record(s, j - 1u)), t[j]);
                }
                p.accept_spec(s, len[s] += a, a);
                tag[s] = t[a - 1u];
                ++spec;
            } else {
                write_record(rig, uint32_t(p.current_record(s)), tag[s] = next++);
                p.commit_tokens(s, ++len[s]);
                ++plain;
            }
            CHECK(!p.holds_spec(s));
            CHECK(p.seq_len(s) == len[s]);
            for (uint32_t o = 0; o < 6u; ++o) CHECK(len[o] == 0u || record_is(rig, uint32_t(p.current_record(o)), tag[o]));
        }
        CHECK(plain > 50u && spec > 50u);
        for (uint32_t s = 0; s < 6u; ++s) p.free_slot(s);
        CHECK(p.metrics().spec_leases == 2u && p.metrics().spec_leases_free == 2u);
        CHECK(!p.acquire_spec(0));   // inactive slot
    }
}

// =========================================================================================================
// 2. Snapshot tier: exact bytes through any mix of evictions and restores
// =========================================================================================================
void test_snapshot_tier() {
    for (uint32_t tp : {1u, 2u}) {
        for (uint32_t lru : {1u, 4u, 8u}) {
            constexpr uint32_t   S = 8;
            NemoChonkStateConfig c = tiny(tp, S);
            c.dev_snapshots        = lru;
            CHECK(c.total_records() == S + lru);
            CHECK(c.snap_host_entries() == S - lru);
            PoolRig             rig(c);
            NemoChonkStatePool& p = *rig.pool;
            std::array<uint64_t, S> cur{}, snap{};
            std::array<uint32_t, S> snap_len{}, len{};
            std::vector<uint32_t>   recent;   // device LRU model, most recent last
            std::mt19937            rng(1000u * tp + lru);
            uint64_t                next = 1;
            const auto touch = [&](uint32_t s) {
                std::erase(recent, s);
                recent.push_back(s);
                if (recent.size() > lru) recent.erase(recent.begin());
            };
            for (uint32_t s = 0; s < S; ++s) CHECK(p.allocate_slot(s).ok());
            for (uint32_t step = 0; step < 500u; ++step) {
                const uint32_t s = rng() % S;
                switch (rng() % 8u) {
                    case 0: case 1: case 2:
                        write_record(rig, uint32_t(p.current_record(s)), cur[s] = next++);
                        len[s] = 1u + len[s] % 60u;
                        p.commit_tokens(s, len[s]);
                        break;
                    case 3: case 4:
                        if (cur[s] == 0u) break;
                        CHECK(p.snapshot_recurrent(s).ok());
                        snap[s] = cur[s], snap_len[s] = len[s];
                        touch(s);
                        break;
                    case 5: case 6:
                        if (snap[s] == 0u) {
                            CHECK(!p.restore_recurrent(s).ok());
                            break;
                        }
                        if (!p.snapshot_on_host(s)) touch(s);
                        CHECK(p.restore_recurrent(s).ok());
                        cur[s] = snap[s], len[s] = snap_len[s];
                        CHECK(p.seq_len(s) == len[s]);
                        break;
                    default:
                        if (rng() % 4u != 0u) break;
                        p.free_slot(s);
                        CHECK(p.allocate_slot(s).ok());
                        cur[s] = snap[s] = 0u, len[s] = 0u;
                        std::erase(recent, s);
                        break;
                }
                for (uint32_t o = 0; o < S; ++o) {
                    CHECK(p.has_snapshot(o) == (snap[o] != 0u));
                    if (snap[o] != 0u) {
                        const bool dev = std::find(recent.begin(), recent.end(), o) != recent.end();
                        CHECK(p.snapshot_on_host(o) == !dev);
                    }
                    if (cur[o] != 0u) CHECK(record_is(rig, uint32_t(p.current_record(o)), cur[o]));
                }
            }
            const NemoChonkStateMetrics m = p.metrics();
            if (lru < S) CHECK(m.snap_evictions > 20u && m.snap_host_restores > 5u);
            else CHECK(m.snap_evictions == 0u && rig.devs[0]->stream.h2d == 0u && rig.devs[0]->stream.d2h == 0u);
            for (const auto& h : rig.host) CHECK(h.back() == 0xEE);   // slab not overrun
            CHECK(m.snap_host_bytes == c.snap_host_bytes());
        }
    }
    NemoChonkStateConfig off = tiny(1, 4);
    off.dev_snapshots        = 0;
    CHECK(off.total_records() == 4u && off.snap_host_bytes() == 0u);
    PoolRig rig(off);
    CHECK(rig.pool->allocate_slot(0).ok());
    CHECK(rig.pool->snapshot_recurrent(0).code == ErrorCode::Unsupported);

    // A failed copy never leaves a slot pointing at a half-written snapshot.
    NcSnapshotTier t;
    t.init(3, 1, 2);
    const auto ok   = [](NcSnapCopy, uint32_t, uint32_t) { return Status::Ok(); };
    const auto fail = [](NcSnapCopy, uint32_t, uint32_t) { return Status::Err(ErrorCode::BackendError, "x"); };
    CHECK(t.snapshot(0, 0, ok).ok());
    CHECK(!t.snapshot(1, 1, fail).ok() && t.on_device(0) && !t.has(1));    // eviction failed: victim untouched
    CHECK(!t.snapshot(0, 0, fail).ok() && !t.has(0));
    CHECK(t.snapshot(1, 1, ok).ok() && t.on_device(1) && t.free_host_entries() == 2u);
}

// =========================================================================================================
// 3. KV page accounting with the NemoChonk-95B TP = 2 geometry
// =========================================================================================================
void test_page_accounting() {
    NemoChonkStateConfig w7;
    w7.tp = 2, w7.num_slots = 16, w7.max_model_len = 65536, w7.page_tokens = 256;
    w7.num_gdp_layers = 32, w7.gdp_heads_local = 12, w7.gdp_conv_channels = 3840;
    w7.num_dsa_layers = 9;   // 8 + MTP
    w7.kv_fp8 = true, w7.spec_records_per_slot = 3, w7.max_spec_seqs = 4;
    CHECK(w7.vram_reserve_bytes == 384ULL << 20 && w7.dev_snapshots == 4u);
    NemoChonkStateConfig w6 = w7;   // rollback knobs
    w6.max_spec_seqs = 0, w6.dev_snapshots = 16, w6.vram_reserve_bytes = 1ULL << 30;

    const uint64_t rec = w7.gdp_state_record_bytes() + w7.gdp_conv_record_bytes();
    CHECK(rec == 32ull * (12ull * 64u * 128u * 4u + 3ull * 3840u * 2u));
    CHECK(w7.page_bytes_all_layers() == 9ull * (2u * 65536u + 32768u + 3u * 1024u));
    CHECK(w6.total_records() == 80u && w6.snap_host_bytes() == 0u);      // 16 + 16 + 48
    CHECK(w7.total_records() == 32u && w7.snap_host_bytes() == 12u * rec);   // 16 + 4 + 12
    CHECK(w6.non_kv_bytes() - w7.non_kv_bytes() == 48u * rec);

    const auto pages = [](const NemoChonkStateConfig& c, uint64_t free_b) {
        return nc_auto_kv_pages(free_b, c.non_kv_bytes(), c.vram_reserve_bytes, c.page_bytes_all_layers(),
                                uint64_t(c.num_slots) * c.max_pages_per_slot());
    };
    // Free VRAM that gave the measured 1,968 pages before.
    const uint64_t free_b = w6.non_kv_bytes() + w6.vram_reserve_bytes + 1968u * w6.page_bytes_all_layers();
    CHECK(pages(w6, free_b) == 1968u);
    const uint64_t gained = 48u * rec + (640ull << 20);
    CHECK(pages(w7, free_b) == 1968u + gained / w7.page_bytes_all_layers());
    std::printf("  95B TP=2 budget model: %llu -> %llu KV pages (%.1f MiB / rank freed, %.1f MiB / rank pinned)\n",
                static_cast<unsigned long long>(pages(w6, free_b)), static_cast<unsigned long long>(pages(w7, free_b)),
                double(gained) / 1048576.0, double(w7.snap_host_bytes()) / 1048576.0);
    CHECK(pages(w7, 0) == 0u);
    CHECK(pages(w7, 1ull << 40) == 16u * 256u);   // never more than every slot can use

    // The pool allocates exactly what the budget assumed: pages fit, one more would not.
    std::mt19937_64 rng(5);
    for (uint32_t trial = 0; trial < 50u; ++trial) {
        NemoChonkStateConfig c  = tiny(1u + trial % 2u, 8);
        c.num_pages             = 0;
        c.max_model_len         = 4096;
        c.dev_snapshots         = uint32_t(rng() % 10u);
        c.spec_records_per_slot = uint32_t(rng() % 4u);
        c.max_spec_seqs         = uint32_t(rng() % 10u);
        c.vram_reserve_bytes    = rng() % (1u << 20);
        const uint64_t want     = 1u + rng() % 200u;
        const uint64_t fb       = c.non_kv_bytes() + c.vram_reserve_bytes + want * c.page_bytes_all_layers() +
                            rng() % c.page_bytes_all_layers();
        PoolRig                     rig(c, fb);
        const NemoChonkStateMetrics m = rig.pool->metrics();
        CHECK(m.num_pages == want && m.free_pages == want);
        CHECK(m.total_bytes_per_rank == m.gdp_state_bytes + m.gdp_conv_bytes + m.kv_bytes + m.page_table_bytes);
        CHECK(m.total_bytes_per_rank + c.vram_reserve_bytes <= fb);
        CHECK(m.total_bytes_per_rank + c.vram_reserve_bytes + c.page_bytes_all_layers() > fb);
    }
}

// =========================================================================================================
// 4. MTP depth: B = 1, 2, 4, 16
// =========================================================================================================
void test_mtp_depth() {
    const auto plan = [](NcMtpDepthPlanner& p, uint32_t B, float ema, uint32_t base = 3u) {
        std::array<float, 16>   e{};
        std::array<uint8_t, 16> on{};
        for (uint32_t i = 0; i < B; ++i) on[15u - i] = 1u, e[15u - i] = ema;   // idle slots carry EMA 0
        return p.plan(e, on, base);
    };
    NcMtpDepthPlanner p;
    for (float ema : {0.0f, 0.3f, 1.0f}) CHECK(plan(p, 1, ema) == 3u);   // single stream: always full depth
    for (uint32_t B : {2u, 3u, 4u}) {
        CHECK(plan(p, B, 0.95f) == 3u);
        uint32_t last = 0;
        for (float ema : {0.0f, 0.35f, 0.60f, 0.95f}) {   // monotonic in acceptance
            const uint32_t k = plan(p, B, ema);
            CHECK(k >= last && k <= 3u);
            last = k;
        }
        CHECK(plan(p, B, 0.95f, 1u) == 1u);   // never above --spec-k
        CHECK(plan(p, B, 0.95f, 0u) == 0u);
    }
    CHECK(plan(p, 2, 0.60f) == 2u);
    CHECK(plan(p, 2, 0.35f) == 1u);
    for (uint32_t B = 5; B <= 16u; ++B) {
        for (uint32_t i = 0; i < 3u * NcMtpDepthPlanner::kProbePeriod; ++i) CHECK(plan(p, B, 1.0f) == 0u);   // no probes
        CHECK(!p.batch_allows_spec(B));
    }
    // EMA-gated batch: exactly one 1-token probe per period, and good probes re-enable drafting.
    NcMtpDepthPlanner q;
    uint32_t          probes = 0;
    for (uint32_t i = 0; i < 4u * NcMtpDepthPlanner::kProbePeriod; ++i) probes += plan(q, 4, 0.0f);
    CHECK(probes == 4u);
    armature::cache::MtpAcceptanceEma ema;
    while (plan(q, 4, ema.value()) != 0u) ema.observe(3u, 0u);
    uint32_t steps = 0;
    for (; steps < 1000u && plan(q, 4, ema.value()) < 2u; ++steps) {
        if (steps % NcMtpDepthPlanner::kProbePeriod == 0u) ema.observe(1u, 1u);
    }
    CHECK(steps < 1000u);

    NcMtpDepthPlanner legacy(false);   // MAGNETO_NO_NC_ADAPTIVE_MTP=1
    for (uint32_t B : {1u, 2u, 4u, 16u}) CHECK(plan(legacy, B, 0.0f) == 3u && legacy.batch_allows_spec(B));
}

// =========================================================================================================
// 5. 4-wide Sparse-W2: same skip rule as nc_fma8_sparse4 (nemochonk_dsa_moe.hip)
// =========================================================================================================
float e2m1(uint32_t nib) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (nib & 8u) != 0u ? -kMag[nib & 7u] : kMag[nib & 7u];
}

float dot32(const std::array<uint32_t, 4>& w, const std::array<float, 32>& x, bool sparse, uint64_t* skipped) {
    float s = 0.0f;
    for (uint32_t g = 0; g < 8u; ++g) {
        const uint32_t nibs = (w[g / 2u] >> (16u * (g & 1u))) & 0xFFFFu;
        uint32_t       nz   = 0;
        for (uint32_t j = 0; j < 4u; ++j) nz |= std::bit_cast<uint32_t>(x[4u * g + j]);
        if (sparse && nz == 0u) {
            s = s + ((nibs & 0x8888u) == 0x8888u ? -0.0f : 0.0f);
            ++*skipped;
            continue;
        }
        for (uint32_t j = 0; j < 4u; ++j) s = std::fmaf(e2m1((nibs >> (4u * j)) & 15u), x[4u * g + j], s);
    }
    return s;
}

void test_sparse_w2_group4() {
    nc_set_sparse_w2_override_for_test(-1);
    if (std::getenv("MAGNETO_NC_SPARSE_W2") == nullptr) CHECK(nc_sparse_w2_mode() == 1u);
    for (int m : {0, 1, 2}) {
        nc_set_sparse_w2_override_for_test(m);
        CHECK(nc_sparse_w2_mode() == uint32_t(m) && nc_sparse_w2_enabled() == (m != 0));
    }
    nc_set_sparse_w2_override_for_test(-1);

    std::mt19937_64 rng(0x53503457);
    uint64_t        skipped = 0, neg_zero = 0;
    const auto same = [](float a, float b) {
        return (std::isnan(a) && std::isnan(b)) || std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
    };
    for (uint32_t trial = 0; trial < 200000u; ++trial) {
        std::array<uint32_t, 4> w{};
        std::array<float, 32>   x{};
        for (uint32_t& v : w) v = uint32_t(rng()) | (rng() % 2u == 0u ? 0x88888888u : 0u);
        for (uint32_t g = 0; g < 8u; ++g) {
            if (rng() % 3u != 0u) continue;
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint64_t r = rng();
                uint32_t       b = 0;
                switch (trial % 4u) {
                    case 0: b = std::bit_cast<uint32_t>(float(r % 1000u) * 0.01f); break;   // ReLU^2 like
                    case 1: b = uint32_t(r % 3u); break;                                     // underflow -> s == -0.0f
                    case 2: b = uint32_t(r & 1u) << 31 | uint32_t((r >> 8) & 1u); break;     // -0.0f, denormals
                    default: b = uint32_t(r); break;                                         // any bits: NaN, inf
                }
                x[4u * g + j] = std::bit_cast<float>(b);
            }
        }
        const float dense = dot32(w, x, false, &skipped), sparse = dot32(w, x, true, &skipped);
        CHECK(same(dense, sparse));
        neg_zero += std::bit_cast<uint32_t>(dense) == 0x80000000u ? 1u : 0u;
        // The scale is applied after the chunk: UE8M0 = 255 (+inf) must still turn a zero dot into NaN.
        for (float sc : {1.0f, 0.0f, std::numeric_limits<float>::infinity()}) {
            for (float acc : {0.0f, -0.0f, 1.5f}) CHECK(same(std::fmaf(dense, sc, acc), std::fmaf(sparse, sc, acc)));
        }
    }
    CHECK(skipped > 100000u);
    CHECK(neg_zero > 100u);   // the sign rule was exercised
}

} // namespace

int main() {
    test_spec_leases();
    test_pool_spec_accept();
    test_snapshot_tier();
    test_page_accounting();
    test_mtp_depth();
    test_sparse_w2_group4();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_w7: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_w7: all checks passed\n");
    return 0;
}
