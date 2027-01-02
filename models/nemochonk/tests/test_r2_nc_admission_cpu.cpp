// R2 regression: NemoChonk KV admission gate and per-slot page reservation.

#include "../src/nemochonk_kv_admission.hpp"

#include "../../../core/cache/tests/fake_hip.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::nemochonk;

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

void test_admission_rules() {
    CHECK(nc_pages_for(0, 16) == 0u && nc_pages_for(16, 16) == 1u && nc_pages_for(17, 16) == 2u);
    CHECK(nc_admit_fits(0u, 0u, 100u, 1000u, 8u, 16u));   // idle: always admit
    CHECK(nc_admit_fits(1u, 0u, 0u, 1000u, 0u, 16u));     // max_tokens == 0 needs no page
    CHECK(!nc_admit_fits(1u, 2u, 0u, 32u, 8u, 16u));      // 33 rows = 3 pages
    CHECK(nc_admit_fits(1u, 3u, 0u, 32u, 8u, 16u));
    CHECK(!nc_admit_fits(1u, 3u, 1u, 32u, 8u, 16u));      // a page already promised to a prefilling prompt
    std::mt19937 rng(0xAD317u);
    for (int i = 0; i < 20000; ++i) {
        const uint32_t pt = 1u + rng() % 64u, len = rng() % 5000u, done = rng() % (len + 1u);
        CHECK(nc_pages_owed(len, done, pt) == nc_pages_for(len + 1u, pt) - nc_pages_for(done, pt));
    }
}

// A slot that cannot get pages is refused on its own; the pool and every other slot are left untouched.
void test_reserve_isolation() {
    NemoChonkStateConfig c;
    c.tp = 1, c.num_slots = 4, c.max_model_len = 128, c.page_tokens = 16, c.num_pages = 12;
    c.num_gdp_layers = 1, c.gdp_heads_local = 1, c.gdp_conv_channels = 8;
    c.num_dsa_layers = 1, c.dsa_head_dim = 8, c.index_head_dim = 8;
    c.enable_snapshots = false;
    auto                     dev = std::make_unique<testing::FakeHipDevice>();
    std::vector<HipDevice*>  dp{dev.get()};
    std::unique_ptr<NemoChonkStatePool> pool;
    CHECK(NemoChonkStatePool::create(c, dp, &pool).ok());
    if (!pool) return;

    std::mt19937          rng(0x0011Eu);
    std::vector<uint32_t> mapped(c.num_slots, 0u);
    for (uint32_t s = 0; s < c.num_slots; ++s) CHECK(pool->allocate_slot(s).ok());
    uint32_t granted_full = 0, degraded = 0, refused = 0;
    for (int step = 0; step < 4000; ++step) {
        const uint32_t s = rng() % c.num_slots;
        if (rng() % 6u == 0u) {
            CHECK(pool->reset_slot(s).ok());
            mapped[s] = 0u;
            continue;
        }
        const uint32_t len  = rng() % 112u, rows = 1u + rng() % 16u;
        const uint32_t before = pool->free_pages();
        Status         why;
        const uint32_t got  = nc_reserve_rows(*pool, s, len, rows, &why);
        auto extra = [&](uint32_t n) {
            const uint32_t need = nc_pages_for(len + n, c.page_tokens);
            return need > mapped[s] ? need - mapped[s] : 0u;
        };
        if (got == 0u) {
            ++refused;
            CHECK(extra(1u) > before && pool->free_pages() == before && why.code == ErrorCode::OutOfMemory);
        } else {
            CHECK(got == rows || got == 1u);
            if (got < rows) { ++degraded; CHECK(extra(rows) > before); } else { ++granted_full; }
            CHECK(pool->free_pages() == before - extra(got));
            mapped[s] += extra(got);
        }
    }
    CHECK(granted_full > 0u && degraded > 0u && refused > 0u);
}

}  // namespace

int main() {
    test_admission_rules();
    test_reserve_isolation();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_r2_nc_admission_cpu: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_r2_nc_admission_cpu: OK\n");
    return 0;
}
