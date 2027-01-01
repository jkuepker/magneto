// models/muse_glimmer/tests/test_muse_glimmer_c2r1_plan.cpp — CPU unit + seeded property tests for the
// Campaign 2 Round 1 planners (decode split-K, prefill chunk choice / VRAM fit, DFlash-2 prompt-tap clipping).

#include "check.hpp"
#include "mg_c2r1_plan.hpp"
#include "mg_w7_plan.hpp"

#include <cstdint>
#include <cstdlib>
#include <random>

using namespace magneto::muse_glimmer;

namespace {

void test_rollback_flags() {
    CHECK(!mg_c2r1_rollback_set(nullptr));
    CHECK(!mg_c2r1_rollback_set(""));
    CHECK(!mg_c2r1_rollback_set("0"));
    CHECK(mg_c2r1_rollback_set("1"));
    CHECK(mg_c2r1_rollback_set("00"));

    const char* name = "MAGNETO_NO_MG_C2R1_CHUNK4K";
    unsetenv(name);
    CHECK(mg_c2r1_enabled(name));
    setenv(name, "0", 1);
    CHECK(mg_c2r1_enabled(name));
    setenv(name, "1", 1);
    CHECK(!mg_c2r1_enabled(name));
    unsetenv(name);
}

void test_splitk() {
    // o_proj / mlp_down / DFlash fc are the shapes the wider band picks up.
    CHECK(mg_c2r1_gemv_splitk(6656, 2048, true));
    CHECK(mg_c2r1_gemv_splitk(6656, 9984, true));
    CHECK(!mg_c2r1_gemv_splitk(6656, 2048, false));
    CHECK(mg_c2r1_gemv_splitk(8192, 512, true));
    CHECK(!mg_c2r1_gemv_splitk(8193, 512, true));
    CHECK(!mg_c2r1_gemv_splitk(8192, 511, true));
    // gate/up (9984 columns per rank at TP=2) stays on the BN=64 kernel.
    CHECK(!mg_c2r1_gemv_splitk(9984, 6656, true));

    std::mt19937 rng(0xC2511u);
    for (int i = 0; i < 20000; ++i) {
        const uint32_t n = rng() % 24000u, k = rng() % 12000u;
        const bool     on = mg_c2r1_gemv_splitk(n, k, true), off = mg_c2r1_gemv_splitk(n, k, false);
        CHECK(!off || on);                             // the new band only widens the old one
        CHECK(on == off || (n > 4096u && n <= 8192u)); // and only inside (4096, 8192]
    }

    for (int o : {0, 1}) {
        g_mg_c2r1_decode_sk_override.store(o);
        CHECK(mg_c2r1_decode_sk_enabled() == (o != 0));
        CHECK(mg_w7_gemv_uses_splitk(6656, 2048) == (o != 0));
    }
    g_mg_c2r1_decode_sk_override.store(-1);
}

void test_prefill_chunk() {
    CHECK(mg_c2r1_engine_prefill_chunk(2048, 2048, true) == 4096u);
    CHECK(mg_c2r1_engine_prefill_chunk(2048, 2048, false) == 1024u);
    CHECK(mg_c2r1_engine_prefill_chunk(512, 2048, true) == 512u);
    CHECK(mg_c2r1_engine_prefill_chunk(1, 2048, true) == 16u);
    CHECK(mg_c2r1_engine_prefill_chunk(100000, 2048, true) == 4096u);

    CHECK(mg_c2r1_fit_prefill_chunk(4096, 10000, 1, 0) == 4096u);
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 3000, 1, 0) == 2048u);
    CHECK(mg_c2r1_fit_prefill_chunk(4096, 0, 1, 0) == 1024u);
    CHECK(mg_c2r1_fit_prefill_chunk(512, 0, 1, 0) == 512u);

    std::mt19937_64 rng(0xC2512u);
    for (int i = 0; i < 20000; ++i) {
        const uint32_t req = 16u + static_cast<uint32_t>(rng() % 4081u);
        const uint64_t per = 1u + rng() % (1u << 22);
        const uint64_t free_b = rng() % (1ull << 35), res = rng() % (1ull << 32);
        const uint32_t p     = mg_c2r1_fit_prefill_chunk(req, free_b, per, res);
        const uint32_t floor = req < 1024u ? req : 1024u;
        CHECK(p >= floor && p <= req);
        CHECK(p == floor || uint64_t{p} * per <= (free_b > res ? free_b - res : 0u));
    }
}

void test_tap_clip() {
    std::mt19937 rng(0xC2513u);
    for (int i = 0; i < 20000; ++i) {
        const uint32_t prompt = 1u + rng() % 20000u;
        const uint32_t window = rng() % 4096u;
        const uint32_t chunk  = 1u + rng() % 4096u;
        const uint32_t start  = rng() % prompt; // rows before `start` come from the prefix cache
        const bool     on     = (rng() & 1u) != 0u;
        const uint32_t begin  = (on && window != 0u && prompt > window) ? prompt - window : 0u;
        uint32_t       next   = start > begin ? start : begin; // every needed row, once, in order
        for (uint32_t pos = start; pos < prompt; pos += chunk) {
            const uint32_t  n = prompt - pos < chunk ? prompt - pos : chunk;
            const MgTapClip c = mg_c2r1_tap_clip(prompt, window, pos, n, on);
            CHECK(c.skip + c.count == n);
            if (c.count == 0u) continue;
            CHECK(pos + c.skip == next);
            next += c.count;
        }
        CHECK(next == prompt);
    }
}

} // namespace

int main() {
    test_rollback_flags();
    test_splitk();
    test_prefill_chunk();
    test_tap_clip();
    return finish("test_muse_glimmer_c2r1_plan");
}
