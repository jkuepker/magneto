// models/qwen4/tests/test_qwen4_r6_safety_cpu.cpp — Qwen4PrefixCache::pin() without self-eviction and Qwen4StatePool
// page-table rollback on upload errors (deterministic seeds, pure CPU).

#include "../../../core/cache/tests/fake_hip.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_state.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::qwen4;
using magneto::testing::FakeHipDevice;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

std::vector<int32_t> key_tokens(uint32_t id) { return std::vector<int32_t>(4u + id, int32_t(100u + id)); }

// Pinning a resident entry adds no RAM bytes: at 60-95 % occupancy it must never drop the entry itself or any unpinned
// one, and it may rotate out older pins only when the pinned cap requires it.
void test_pin_never_evicts_residents() {
    std::mt19937 rng(0x9124u);
    uint32_t     rotations = 0;
    for (uint32_t occupancy = 60u; occupancy <= 95u; ++occupancy) {
        std::vector<uint64_t> sz(14);
        uint64_t              sum = 0;
        for (uint64_t& v : sz) sum += v = 1000u + rng() % 60000u;
        Q4PrefixCacheConfig cfg{};
        cfg.ram_max_bytes = sum * 100u / occupancy;
        std::unique_ptr<Qwen4PrefixCache> pc;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &pc).ok());
        if (!pc) return;
        for (uint32_t id = 0; id < sz.size(); ++id) {
            Q4PrefixPayload p{};
            p.token_count      = uint32_t(key_tokens(id).size());
            p.rank_state_bytes = sz[id];
            p.data.assign(sz[id], uint8_t(id));
            CHECK(pc->put_raw(key_tokens(id), std::move(p), false).ok());
        }
        CHECK(pc->ram_used_bytes() == sum);
        const auto cap = uint64_t(double(cfg.ram_max_bytes) * cfg.max_pinned_fraction);
        for (uint32_t id = 0; id < sz.size(); ++id) {   // LRU order: the worst case for self-eviction
            const uint64_t used = pc->ram_used_bytes(), pinned = pc->ram_pinned_bytes();
            CHECK(pc->pin(key_tokens(id)));
            CHECK(pc->is_pinned(key_tokens(id)));
            for (uint32_t q = id; q < sz.size(); ++q) CHECK(pc->contains(key_tokens(q)));
            CHECK(pc->ram_pinned_bytes() <= cap);
            if (pinned + sz[id] <= cap) {
                CHECK(pc->ram_used_bytes() == used && pc->ram_pinned_bytes() == pinned + sz[id]);
            } else {
                ++rotations;
            }
        }
    }
    CHECK(rotations > 0u);
}

// Device page tables must equal the host's view after any mix of failed and successful ensure_capacity calls.
void test_state_pool_upload_rollback() {
    for (uint32_t tp : {1u, 2u}) {
        Qwen4StateConfig c;
        c.tp = tp, c.num_slots = 4, c.max_model_len = 128, c.page_tokens = 16, c.num_pages = 20;
        c.num_full_layers = 1, c.nkv_local = 1;
        c.enable_snapshots = false;
        std::vector<std::unique_ptr<FakeHipDevice>> devs;
        std::vector<HipDevice*>                     dp;
        std::vector<std::map<uint64_t, int32_t>>    table(tp);   // device address -> uploaded entry
        for (uint32_t r = 0; r < tp; ++r) {
            devs.push_back(std::make_unique<FakeHipDevice>());
            devs[r]->fake_compute_stream().on_upload_sync = [&table, r](const void* src, const DeviceView& dst, uint64_t n) {
                for (uint64_t i = 0; i < n / 4u; ++i) {
                    table[r][reinterpret_cast<uintptr_t>(dst.dev_ptr) + 4u * i] = static_cast<const int32_t*>(src)[i];
                }
            };
            dp.push_back(devs[r].get());
        }
        std::unique_ptr<Qwen4StatePool> pool;
        CHECK(Qwen4StatePool::create(c, dp, &pool).ok());
        if (!pool) return;

        std::mt19937          rng(0x7AB1Eu + tp);
        std::vector<uint32_t> mapped(c.num_slots, 0u);
        uint32_t              failures = 0;
        for (uint32_t s = 0; s < c.num_slots; ++s) CHECK(pool->allocate_slot(s).ok());
        for (int step = 0; step < 4000; ++step) {
            const uint32_t s = rng() % c.num_slots;
            if (rng() % 5u == 0u) {
                CHECK(pool->reset_slot(s).ok());
                mapped[s] = 0u;
            } else {
                const uint32_t target = 1u + rng() % c.max_model_len;
                const uint32_t need   = std::max(mapped[s], (target + 15u) / 16u);
                const uint32_t bad    = rng() % (3u * tp);
                if (bad < tp) devs[bad]->fake_compute_stream().fail_upload_after = 0;
                else if (bad < 2u * tp) devs[bad - tp]->fail_set_current_after = 0;
                const uint32_t free_before = pool->free_pages();
                const Status   st          = pool->ensure_capacity(s, target);
                for (auto& d : devs) d->fake_compute_stream().fail_upload_after = d->fail_set_current_after = -1;
                if (st.ok()) {
                    mapped[s] = need;
                } else {
                    failures += st.code == ErrorCode::BackendError ? 1u : 0u;
                    CHECK(pool->free_pages() == free_before);
                }
            }
            uint32_t total = 0;
            for (uint32_t r = 0; r < tp; ++r) {
                const uintptr_t   base = reinterpret_cast<uintptr_t>(pool->page_table(r).dev_ptr);
                std::set<int32_t> ids;
                total = 0;
                for (uint32_t q = 0; q < c.num_slots; ++q) {
                    for (uint32_t i = 0; i < mapped[q]; ++i, ++total) {
                        const uint64_t off = 4u * (uint64_t(q) * c.max_pages_per_slot() + i);
                        const auto     it  = table[r].find(base + off);
                        CHECK(it != table[r].end());
                        if (it == table[r].end()) return;
                        CHECK(ids.insert(it->second).second);   // no physical page mapped twice
                        if (r > 0u) CHECK(it->second == table[0].at(reinterpret_cast<uintptr_t>(pool->page_table(0).dev_ptr) + off));
                    }
                }
            }
            CHECK(pool->free_pages() + total == c.num_pages);
            if (g_fail != 0) return;
        }
        CHECK(failures > 100u);
    }
}

} // namespace

int main() {
    test_pin_never_evicts_residents();
    test_state_pool_upload_rollback();
    if (g_fail != 0) return 1;
    std::puts("test_qwen4_r6_safety_cpu: OK");
    return 0;
}
