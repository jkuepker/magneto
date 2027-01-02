// models/nemochonk/tests/test_nemochonk_r6_cpu.cpp — end-of-request token accounting of multi-token verify steps, pin()
// without self-eviction, and page-table rollback on upload errors (deterministic seeds, pure CPU).

#include "../../../core/cache/tests/fake_hip.hpp"
#include "nemochonk_deliver_helpers.hpp"
#include "nemochonk_prefix_cache.hpp"
#include "nemochonk_state.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::nemochonk;
using magneto::testing::FakeHipDevice;
namespace fs = std::filesystem;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

// What one-token decoding commits for the token stream `toks`, by NemoChonkEngine::accept_token's rules.
struct Outcome {
    uint32_t committed = 0, completion = 0;
    bool     finished = false;
    bool     operator==(const Outcome&) const = default;
};

void test_deliverable_count_matches_one_token_decoding() {
    std::mt19937               rng(0xDE11BE7u);
    const std::vector<int32_t> eos = {2, 3};
    uint32_t                   early = 0;
    for (int t = 0; t < 20000; ++t) {
        SamplingParams sp;
        sp.max_tokens = 1u + rng() % 40u;
        sp.min_tokens = rng() % 3u == 0u ? rng() % 30u : 0u;
        sp.ignore_eos = rng() % 4u == 0u;
        if (rng() % 2u) sp.stop_token_ids = {5};
        const uint32_t       prompt = 1u + rng() % 20u, max_len = prompt + 2u + rng() % 60u;
        std::vector<int32_t> stream(80);
        for (auto& v : stream) v = int32_t(rng() % 24u);

        // `rows(i)` tokens per step; a step of 1 row is plain decoding.
        auto run = [&](auto&& rows) {
            Outcome  o;
            uint32_t len = prompt;
            while (!o.finished) {
                uint32_t R = nc_clamp_verify_rows(rows(), o.completion, sp.max_tokens);
                R          = std::min(R, max_len > len ? max_len - len : 1u);
                CHECK(R >= 1u && o.completion + R <= std::max(sp.max_tokens, o.completion + 1u));
                const std::span<const int32_t> g(stream.data() + o.committed, R);
                const uint32_t a = nc_deliverable_count(sp, eos, o.completion, len, max_len, g);
                CHECK(a >= 1u && a <= R);
                early += a < R ? 1u : 0u;
                for (uint32_t j = 0; j < a; ++j) {
                    CHECK(!o.finished);   // nothing is committed past the token that ends the request
                    ++o.committed;
                    if (nc_is_stop_token(sp, eos, o.completion, g[j])) {
                        o.finished = true;
                        continue;
                    }
                    ++o.completion;
                    o.finished = o.completion >= sp.max_tokens || len + j + 2u >= max_len;
                }
                len += a;
            }
            return o;
        };
        const Outcome plain = run([] { return 1u; });
        const Outcome spec  = run([&] { return 1u + uint32_t(rng() % 8u); });
        CHECK(plain == spec);
        CHECK(plain.completion <= sp.max_tokens);
        // Stopped by a stop token (committed but not delivered) => at least min_tokens were delivered.
        if (plain.committed > plain.completion) CHECK(plain.completion >= sp.min_tokens);
        if (g_fail != 0) return;
    }
    CHECK(early > 1000u);

    SamplingParams sp;   // min_tokens guards stop_token_ids as well as EOS
    sp.min_tokens     = 2;
    sp.ignore_eos     = true;
    sp.stop_token_ids = {5};
    CHECK(!nc_is_stop_token(sp, eos, 1u, 5) && nc_is_stop_token(sp, eos, 2u, 5) && !nc_is_stop_token(sp, eos, 2u, 2));
    sp.ignore_eos = false;
    CHECK(!nc_is_stop_token(sp, eos, 1u, 2) && nc_is_stop_token(sp, eos, 2u, 2));
}

std::vector<int32_t> key_tokens(uint32_t id) { return std::vector<int32_t>(4u + id, int32_t(100u + id)); }

// Pinning a resident entry adds no bytes to any tier: with every tier at 60-95 % occupancy it must never drop the entry
// itself or any unpinned one, and it may rotate out older pins only when the pinned cap requires it.
void test_pin_never_evicts_residents(const fs::path& root) {
    std::mt19937 rng(0x9119u);
    uint32_t     pins = 0, rotations = 0;
    for (const bool async : {false, true}) {
        ::setenv("MAGNETO_NO_NC_W12_ASYNC_SSD", async ? "0" : "1", 1);
        for (uint32_t occupancy = 60u; occupancy <= 95u; occupancy += 5u) {
            std::vector<uint64_t> ram_sz(14), file_sz(14);
            uint64_t              ram_sum = 0, file_sum = 0;
            for (size_t i = 0; i < ram_sz.size(); ++i) {
                ram_sz[i]  = 1000u + rng() % 60000u;
                file_sz[i] = kSsdFileAlign + (ram_sz[i] + kSsdFileAlign - 1u) / kSsdFileAlign * kSsdFileAlign;
                ram_sum += ram_sz[i], file_sum += file_sz[i];
            }
            NcPrefixCacheConfig cfg;
            cfg.ram_max_bytes = ram_sum * 100u / occupancy;
            cfg.ssd_dir       = (root / (std::to_string(occupancy) + (async ? "a" : "s"))).string();
            cfg.ssd_max_bytes = file_sum * 100u / occupancy;
            std::unique_ptr<NemoChonkPrefixCache> pc;
            CHECK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc).ok());
            if (!pc) return;
            CHECK(pc->async_ssd_on() == async);
            for (uint32_t id = 0; id < ram_sz.size(); ++id) {
                CHECK(pc->put_raw_for_test(key_tokens(id), std::vector<uint8_t>(ram_sz[id], uint8_t(id)), 0u, false).ok());
            }
            pc->flush();
            CHECK(pc->stats().ram_bytes == ram_sum && pc->stats().ssd_bytes == file_sum);
            for (uint32_t id = 0; id < ram_sz.size(); ++id) {   // LRU order: the worst case for self-eviction
                const NcPrefixCacheStats before = pc->stats();
                pc->pin(key_tokens(id));
                pc->flush();
                const NcPrefixCacheStats after = pc->stats();
                CHECK(pc->is_pinned(key_tokens(id)));
                for (uint32_t q = id; q < ram_sz.size(); ++q) CHECK(pc->in_ram(key_tokens(q)));
                CHECK(after.ram_pinned_bytes <= cfg.ram_max_bytes / 2u && after.ssd_pinned_bytes <= cfg.ssd_max_bytes / 2u);
                if (before.ram_pinned_bytes + ram_sz[id] <= cfg.ram_max_bytes / 2u) {
                    CHECK(after.ram_bytes == before.ram_bytes);
                    CHECK(after.ram_pinned_bytes == before.ram_pinned_bytes + ram_sz[id]);
                } else {
                    ++rotations;
                }
                if (before.ssd_pinned_bytes + file_sz[id] <= cfg.ssd_max_bytes / 2u) {
                    CHECK(after.ssd_bytes == before.ssd_bytes);
                    CHECK(after.ssd_pinned_bytes == before.ssd_pinned_bytes + file_sz[id]);
                }
                ++pins;
            }
        }
    }
    ::unsetenv("MAGNETO_NO_NC_W12_ASYNC_SSD");
    CHECK(pins == 2u * 8u * 14u && rotations > 0u);
    // One entry above half of each budget in total occupancy, pinned twice.
    {
        NcPrefixCacheConfig cfg;
        cfg.ram_max_bytes = 100000;
        cfg.ssd_dir       = (root / "single").string();
        cfg.ssd_max_bytes = 128u << 10;
        std::unique_ptr<NemoChonkPrefixCache> pc;
        CHECK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc).ok());
        CHECK(pc->put_raw_for_test(key_tokens(0), std::vector<uint8_t>(45000, 1), 0u, false).ok());
        CHECK(pc->put_raw_for_test(key_tokens(1), std::vector<uint8_t>(45000, 2), 0u, false).ok());
        pc->flush();
        const NcPrefixCacheStats before = pc->stats();
        pc->pin(key_tokens(0));
        pc->pin(key_tokens(0));
        pc->flush();
        const NcPrefixCacheStats after = pc->stats();
        CHECK(after.ram_bytes == before.ram_bytes && after.ssd_bytes == before.ssd_bytes);
        CHECK(after.ram_pinned_bytes == 45000u && after.ssd_pinned_bytes > 0u);
        CHECK(pc->in_ram(key_tokens(0)) && pc->in_ram(key_tokens(1)));
    }
}

// An entry that only exists as a queued SSD write (payload larger than the RAM tier) can be pinned.
void test_pin_pending_ssd_only(const fs::path& root) {
    NcPrefixCacheConfig cfg;
    cfg.ram_max_bytes = 1024;
    cfg.ssd_dir       = (root / "pending").string();
    cfg.ssd_max_bytes = 64ULL << 20;
    std::unique_ptr<NemoChonkPrefixCache> pc;
    CHECK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc).ok());
    for (uint32_t id = 0; id < 24u; ++id) {
        CHECK(pc->put_raw_for_test(key_tokens(id), std::vector<uint8_t>(1u << 20, uint8_t(id)), 0u, false).ok());
        pc->pin(key_tokens(id));
        if (pc->contains(key_tokens(id), 0u)) CHECK(pc->is_pinned(key_tokens(id)));
        pc->flush();
        if (pc->contains(key_tokens(id), 0u)) CHECK(pc->is_pinned(key_tokens(id)));
        CHECK(pc->stats().ssd_pinned_bytes <= cfg.ssd_max_bytes / 2u);
    }
}

// Device page tables must equal the host's view after any mix of failed and successful ensure_capacity calls.
void test_state_pool_upload_rollback() {
    for (uint32_t tp : {1u, 2u}) {
        NemoChonkStateConfig c;
        c.tp = tp, c.num_slots = 4, c.max_model_len = 128, c.page_tokens = 16, c.num_pages = 20;
        c.num_gdp_layers = 1, c.gdp_heads_local = 1, c.gdp_conv_channels = 8;
        c.num_dsa_layers = 1, c.dsa_head_dim = 8, c.index_head_dim = 8;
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
        std::unique_ptr<NemoChonkStatePool> pool;
        CHECK(NemoChonkStatePool::create(c, dp, &pool).ok());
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
    const fs::path  root = fs::temp_directory_path() / ("magneto_nc_r6_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    test_deliverable_count_matches_one_token_decoding();
    test_pin_never_evicts_residents(root);
    test_pin_pending_ssd_only(root);
    test_state_pool_upload_rollback();
    fs::remove_all(root, ec);
    if (g_fail != 0) return 1;
    std::puts("test_nemochonk_r6_cpu: OK");
    return 0;
}
