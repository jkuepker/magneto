// models/muse_glimmer/tests/test_muse_glimmer_c2r2_plan.cpp — CPU unit + seeded property tests for the Campaign 2 Round 2
// planners (rollback flags, SK=2 shape rule, prefill head groups, slot fit, batch graph key, step planner).

#include "check.hpp"
#include "mg_c2r2_plan.hpp"
#include "mg_w7_plan.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

using namespace magneto::muse_glimmer;

namespace {

void test_flags() {
    const std::array<const char*, 4> names = {"MAGNETO_NO_MG_C2R2_ATTN_FP8", "MAGNETO_NO_MG_C2R2_GQA_PF",
                                              "MAGNETO_MG_C2R2_GQA_PF", "MAGNETO_NO_MG_C2R2_MULTISLOT"};
    for (const char* n : names) unsetenv(n);
    const MgC2r2Flags def = mg_c2r2_flags_from_env();
    CHECK(def.attn_fp8 && !def.gqa_pf && def.multislot);
    setenv("MAGNETO_NO_MG_C2R2_ATTN_FP8", "1", 1);
    CHECK(!mg_c2r2_flags_from_env().attn_fp8);
    unsetenv("MAGNETO_NO_MG_C2R2_ATTN_FP8");
    setenv("MAGNETO_MG_C2R2_GQA_PF", "1", 1);
    CHECK(mg_c2r2_flags_from_env().gqa_pf);
    setenv("MAGNETO_NO_MG_C2R2_GQA_PF", "1", 1);
    CHECK(!mg_c2r2_flags_from_env().gqa_pf);
    unsetenv("MAGNETO_MG_C2R2_GQA_PF");
    unsetenv("MAGNETO_NO_MG_C2R2_GQA_PF");
    setenv("MAGNETO_NO_MG_C2R2_MULTISLOT", "1", 1);
    CHECK(!mg_c2r2_flags_from_env().multislot);
    unsetenv("MAGNETO_NO_MG_C2R2_MULTISLOT");

    const MgW7Flags   on;
    const MgC2r2Flags c_on, c_off{false, true, true};
    CHECK(mg_w7_fp8_attn(on, c_on, true, 17u));
    CHECK(!mg_w7_fp8_attn(on, c_on, true, 16u));                     // exact rows
    CHECK(!mg_w7_fp8_attn(on, c_on, false, 1024u));                  // verify rows
    CHECK(!mg_w7_fp8_attn(on, c_off, true, 1024u));                  // own rollback
    CHECK(!mg_w7_fp8_attn(MgW7Flags{true, false}, c_on, true, 1024u)); // no FP8 staging buffers
}

void test_sk2() {
    for (uint32_t n = 1u; n < 24000u; ++n) {
        const bool want = n > 8192u && n <= 10240u;
        CHECK(mg_c2r2_gemv_sk2(n, 6656u, true) == want);
        CHECK(!mg_c2r2_gemv_sk2(n, 6656u, false));
        CHECK(!mg_c2r2_gemv_sk2(n, 128u, true));
    }
    g_mg_c2r2_gu_sk2_override.store(1);
    CHECK(mg_w7_gemv_split_k(9984u, 6656u) == 2u);
    CHECK(mg_w7_fuse_gate_up(MgW7Flags{}, 1u, 9984u, 6656u));
    g_mg_c2r2_gu_sk2_override.store(0);
    CHECK(mg_w7_gemv_split_k(9984u, 6656u) == 1u);
    CHECK(mg_w7_fuse_gate_up(MgW7Flags{}, 1u, 9984u, 6656u));
    g_mg_c2r2_gu_sk2_override.store(-1);
    CHECK(mg_w7_gemv_split_k(2048u, 6656u) == 4u);
    CHECK(mg_w7_gemv_split_k(19968u, 6656u) == 1u);
}

void test_prefill_shapes() {
    CHECK(mg_c2r2_prefill_head_group(true, 16u, 1u) == 4u);  // 30B TP=2
    CHECK(mg_c2r2_prefill_head_group(true, 32u, 2u) == 4u);  // 30B TP=1
    CHECK(mg_c2r2_prefill_head_group(false, 16u, 1u) == 1u);
    CHECK(mg_c2r2_prefill_head_group(true, 6u, 1u) == 1u);
    CHECK(mg_c2r2_prefill_head_group(true, 4u, 2u) == 1u);
    CHECK(mg_c2r2_prefill_head_group(true, 0u, 1u) == 1u);
    CHECK(mg_c2r2_prefill_head_group(true, 4u, 0u) == 1u);
    for (uint32_t hq = 1u; hq <= 64u; ++hq) {
        for (uint32_t kv = 1u; kv <= hq; ++kv) {
            if (hq % kv != 0u || mg_c2r2_prefill_head_group(true, hq, kv) != 4u) continue;
            for (uint32_t h = 0u; h < hq; ++h) CHECK(h / (hq / kv) == (h / 4u * 4u) / (hq / kv)); // one KV head per group
        }
    }
    CHECK(mg_c2r2_fp8_row_width(6656u, 9984u, 2048u) == 9984u);
    CHECK(mg_c2r2_fp8_row_width(64u, 32u, 128u) == 128u);
}

void test_fit_slots() {
    CHECK(mg_c2r2_fit_slots(4u, 0u, 1u, 1u) == 1u);          // unknown free memory
    CHECK(mg_c2r2_fit_slots(4u, 100u, 100u, 1u) == 1u);      // nothing above the reserve
    CHECK(mg_c2r2_fit_slots(4u, 130u, 100u, 10u) == 3u);
    CHECK(mg_c2r2_fit_slots(4u, 130u, 100u, 31u) == 1u);
    CHECK(mg_c2r2_fit_slots(0u, 1u << 20, 0u, 1u) == 1u);
    CHECK(mg_c2r2_fit_slots(64u, 1u << 20, 0u, 1u) == 4u);
    CHECK(mg_c2r2_fit_slots(4u, UINT64_MAX, 0u, UINT64_MAX / 2u) == 2u); // a 64-bit product would wrap
    std::mt19937_64 rng(0xC2F17u);
    for (int i = 0; i < 50000; ++i) {
        const uint32_t req  = static_cast<uint32_t>(rng() % 9u);
        const uint64_t free = rng() >> (rng() % 64u), res = rng() >> (rng() % 64u), per = rng() >> (rng() % 64u);
        const uint32_t n    = mg_c2r2_fit_slots(req, free, res, per);
        CHECK(n >= 1u && n <= kMgMaxSlots && n <= (req > 1u ? req : 1u));
        if (n > 1u) CHECK(free > res && per <= (free - res) / n);
        CHECK(mg_c2r2_fit_slots(req, free / 2u, res, per) <= n); // less memory never gives more slots
    }
}

void test_batch_key() {
    std::set<uint32_t> keys;
    for (uint32_t mask = 0u; mask < 16u; ++mask) {
        std::vector<uint32_t> slots;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (mask >> i & 1u) slots.push_back(i);
        }
        const uint32_t k = mg_c2r2_batch_slot_key(slots);
        if (slots.size() < 2u) {
            CHECK(k == 0u);
            continue;
        }
        CHECK(k > 0xFFu && k <= 0xFFFFu); // distinct from every single-slot key, fits the 16-bit field
        CHECK(keys.insert(k).second);
    }
    CHECK(keys.size() == 11u);
    CHECK(mg_c2r2_batch_slot_key(std::array<uint32_t, 2>{1u, 1u}) == 0u);
    CHECK(mg_c2r2_batch_slot_key(std::array<uint32_t, 2>{2u, 1u}) == 0u);
    CHECK(mg_c2r2_batch_slot_key(std::array<uint32_t, 2>{0u, 4u}) == 0u);
    CHECK(mg_c2r2_batch_slot_key(std::array<uint32_t, 5>{0u, 1u, 2u, 3u, 4u}) == 0u);
}

// Simulates the worker loop over random request streams: every request finishes, decoders are never held up for long,
// batches have 2..4 rows, and prefill goes in admission order.
void test_step_planner() {
    CHECK(mg_c2r2_plan_step({}, false, 0u, true).kind == MgStepKind::Idle);
    std::mt19937 rng(0xC2517u);
    for (int trial = 0; trial < 3000; ++trial) {
        struct Req { uint32_t chunks, tokens; bool spec; };
        const uint32_t S         = 1u + rng() % 4u;
        const bool     can_batch = (S > 1u) && (rng() % 4u != 0u);
        std::vector<Req> queue(1u + rng() % 12u);
        for (auto& q : queue) {
            q = Req{static_cast<uint32_t>(1u + rng() % 4u), static_cast<uint32_t>(1u + rng() % 12u),
                    (rng() & 1u) != 0u};
        }

        std::vector<MgSlotView> v(S);
        std::vector<Req>        cur(S);
        std::vector<uint32_t>   wait(S, 0u);
        uint64_t order = 0u;
        size_t   next = 0u, finished = 0u;
        uint32_t last_slot = S - 1u, steps = 0u;
        bool     last_pf = false;
        while (finished < queue.size()) {
            CHECK(++steps < 2000u);
            if (steps >= 2000u) return;
            for (uint32_t i = 0u; i < S && next < queue.size(); ++i) {
                if (v[i].active) continue;
                cur[i]  = queue[next++];
                v[i]    = MgSlotView{true, true, order++, 0u, cur[i].spec};
                wait[i] = 0u;
            }
            const MgStepPlan p = mg_c2r2_plan_step(v, last_pf, last_slot, can_batch);
            CHECK(p.kind != MgStepKind::Idle);
            std::vector<uint32_t> stepped;
            if (p.kind == MgStepKind::Prefill) {
                CHECK(v[p.slot].active && v[p.slot].prefill);
                for (const auto& o : v) CHECK(!(o.active && o.prefill) || o.order >= v[p.slot].order);
                if (--cur[p.slot].chunks == 0u) {
                    v[p.slot].prefill   = false;
                    v[p.slot].generated = 1u;
                }
            } else if (p.kind == MgStepKind::Solo) {
                CHECK(v[p.slot].active && !v[p.slot].prefill);
                last_slot = p.slot;
                stepped   = {p.slot};
            } else {
                CHECK(can_batch);
                for (uint32_t i = 0u; i < S; ++i) {
                    if (v[i].active && !v[i].prefill) stepped.push_back(i);
                }
                CHECK(stepped.size() >= 2u && stepped.size() <= kMgMaxSlots);
            }
            for (uint32_t i = 0u; i < S; ++i) {
                if (v[i].active && !v[i].prefill) CHECK(++wait[i] <= 32u); // at most 3 prompts of 4 chunks + rotation
            }
            for (uint32_t i : stepped) {
                ++v[i].generated;
                wait[i] = 0u;
            }
            for (uint32_t i = 0u; i < S; ++i) {
                if (!v[i].active || v[i].prefill || v[i].generated < cur[i].tokens) continue;
                v[i] = MgSlotView{};
                ++finished;
            }
            last_pf = (p.kind == MgStepKind::Prefill);
        }
    }

    // c=4 burst: all prompts first, then full batches. Two speculating requests take turns.
    std::array<MgSlotView, 4> v{};
    for (uint32_t i = 0u; i < 4u; ++i) v[i] = MgSlotView{true, i != 0u, i, i == 0u ? 1u : 0u, true};
    CHECK(mg_c2r2_plan_step(v, true, 0u, true).kind == MgStepKind::Prefill);
    CHECK(mg_c2r2_plan_step(v, true, 0u, true).slot == 1u);
    for (auto& s : v) s.prefill = false;
    CHECK(mg_c2r2_plan_step(v, true, 0u, true).kind == MgStepKind::Batch);
    CHECK(mg_c2r2_plan_step(v, true, 0u, false).kind == MgStepKind::Solo);
    v[1].active = v[2].active = false;
    CHECK(mg_c2r2_plan_step(v, false, 0u, true).kind == MgStepKind::Solo);
    CHECK(mg_c2r2_plan_step(v, false, 0u, true).slot == 3u);
    CHECK(mg_c2r2_plan_step(v, false, 3u, true).slot == 0u);
    v[3].spec = false;
    CHECK(mg_c2r2_plan_step(v, false, 0u, true).kind == MgStepKind::Batch);
}

} // namespace

int main() {
    test_flags();
    test_sk2();
    test_prefill_shapes();
    test_fit_slots();
    test_batch_key();
    test_step_planner();
    return finish("test_muse_glimmer_c2r2_plan");
}
