// models/nemochonk/tests/test_nemochonk_r3_cpu.cpp — Round 3 CPU unit + deterministic-seed property tests (no GPU):
//   1. Zero-alloc `plan_batched_draft_depths_into` with persistent `DraftPlannerScratch` + `BatchedDraftPlan`:
//      exact parity with `plan_batched_draft_depths` across 500 random batches AND 0 heap allocations in steady state.
//   2. `DraftLatencyEma` multi-depth separation + outlier clamp inside `NcStepCostModel`.
//   3. `neural_catchup_ms_per_skipped_row` deferred KV-only catch-up debt pricing + `observe_kv_catchup`.
//   4. `MorphSpecDrafter::propose_chain_with_probs` + `NcTrainFreeChain` integration (zero allocs, exact chain match).
//   5. All Round 3 rollback env switches (`MAGNETO_NO_NC_R3_*=1`) and kernel test-override hooks.

#include "armature/morph_spec.hpp"
#include "armature/spec_sampling.hpp"

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_mqa_wmma.hpp"
#include "nemochonk_r2_helpers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

// Global `operator new` counter to assert zero steady-state heap allocations inside hot planning loops.
namespace {
std::atomic<uint64_t> g_alloc_count{0};
thread_local bool     g_count_allocs = false;
} // namespace

void* operator new(std::size_t n) {
    if (g_count_allocs) g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    void* p = std::malloc(n == 0 ? 1u : n);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace magneto::nemochonk;
using armature::cache::BatchedDraftPlan;
using armature::cache::DraftPlannerConfig;
using armature::cache::DraftPlannerScratch;
using armature::cache::DraftSlotInput;
using armature::cache::DraftSource;
using armature::cache::DraftSourceDecision;
using armature::cache::MorphSpecConfig;
using armature::cache::MorphSpecDrafter;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

bool approx_eq(double a, double b, double eps = 1e-12) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::fabs(a - b) <= eps * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

// ---------------------------------------------------------------------------------------------------------
// 1. Zero-alloc `plan_batched_draft_depths_into` property test
// ---------------------------------------------------------------------------------------------------------
void test_zero_alloc_planner() {
    NcStepCostModel m;
    // Train verify + draft curves to realistic TP=2 values.
    for (uint32_t i = 0; i < 60u; ++i) {
        m.observe_verify(1u, 1u, 10.6, true);
        m.observe_verify(1u, 4u, 11.3, true);
        m.observe_verify(4u, 12u, 13.8, true);
        m.observe_mtp(1u, 1.5, true);
        m.observe_mtp(3u, 4.1, true);
    }

    constexpr size_t kMaxSlots = 16u;
    DraftPlannerScratch scratch;
    BatchedDraftPlan    out_plan;
    scratch.reserve(kMaxSlots, 32u);
    out_plan.slots.reserve(kMaxSlots);

    std::vector<std::array<float, kNcTrainFreeMaxDepth>> chain_storage(kMaxSlots);
    std::vector<DraftSlotInput>                          in;
    in.reserve(kMaxSlots);

    std::mt19937 rng(0x52333001u);

    // Warm-up call with max shape so any lazy buffer growth completes before counting.
    in.assign(kMaxSlots, DraftSlotInput{});
    armature::cache::plan_batched_draft_depths_into(in, m.verify, m.planner(32u, kNcTrainFreeMaxDepth, true), &scratch,
                                                    &out_plan);

    for (uint32_t it = 0; it < 500u; ++it) {
        const uint32_t B     = 1u + uint32_t(rng() % kMaxSlots);
        const uint32_t rows  = B + uint32_t(rng() % (33u - B));
        const bool     catch_on = (it & 1u) != 0u;
        const DraftPlannerConfig cfg = m.planner(rows, kNcTrainFreeMaxDepth, catch_on);

        in.assign(B, DraftSlotInput{});
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t len = uint32_t(rng() % (kNcTrainFreeMaxDepth + 1u));
            for (uint32_t j = 0; j < len; ++j) {
                chain_storage[i][j] = float(rng() % 101u) / 100.0f;
            }
            in[i].p_chain          = std::span<const float>(chain_storage[i].data(), len);
            in[i].neural_ema       = float(rng() % 101u) / 100.0f;
            in[i].neural_max_depth = 1u + uint32_t(rng() % 3u);
        }

        // Exact reference via by-value API.
        const BatchedDraftPlan ref = armature::cache::plan_batched_draft_depths(in, m.verify, cfg);

        // Hot-path zero-alloc call.
        const uint64_t before = g_alloc_count.load(std::memory_order_relaxed);
        g_count_allocs        = true;
        armature::cache::plan_batched_draft_depths_into(in, m.verify, cfg, &scratch, &out_plan);
        g_count_allocs        = false;
        const uint64_t after  = g_alloc_count.load(std::memory_order_relaxed);

        CHECK(after == before);
        CHECK(out_plan.slots.size() == ref.slots.size());
        CHECK(out_plan.total_rows == ref.total_rows);
        CHECK(approx_eq(out_plan.draft_ms, ref.draft_ms));
        CHECK(approx_eq(out_plan.verify_ms, ref.verify_ms));
        CHECK(approx_eq(out_plan.expected_tokens, ref.expected_tokens));
        CHECK(approx_eq(out_plan.tokens_per_ms, ref.tokens_per_ms));
        CHECK(approx_eq(out_plan.catchup_ms, ref.catchup_ms));
        for (size_t i = 0; i < ref.slots.size(); ++i) {
            CHECK(out_plan.slots[i].source == ref.slots[i].source);
            CHECK(out_plan.slots[i].depth == ref.slots[i].depth);
            CHECK(approx_eq(out_plan.slots[i].expected_accepted, ref.slots[i].expected_accepted));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. DraftLatencyEma multi-depth separation inside NcStepCostModel
// ---------------------------------------------------------------------------------------------------------
void test_draft_latency_ema() {
    NcStepCostModel m;
    // Before observations: base == 0, per_depth == kNcR2MtpPerDepthMs.
    CHECK(approx_eq(m.draft.base_ms(), 0.0));
    CHECK(approx_eq(m.draft.per_depth_ms(), kNcR2MtpPerDepthMs));

    // Feed synthetic latency: ms = 0.6 + 1.2 * depth across varying depths 1, 2, 3.
    for (uint32_t i = 0; i < 200u; ++i) {
        const uint32_t d = 1u + (i % 3u);
        m.observe_mtp(d, 0.6 + 1.2 * double(d), true);
    }
    CHECK(m.draft.identified);
    CHECK(std::fabs(m.draft.base_ms() - 0.6) < 0.05);
    CHECK(std::fabs(m.draft.per_depth_ms() - 1.2) < 0.05);
    CHECK(std::fabs(m.draft.predict_ms(3u) - 4.2) < 0.05);

    const DraftPlannerConfig cfg = m.planner(kNcR2MaxStepRows, kNcTrainFreeMaxDepth, false);
    CHECK(approx_eq(cfg.neural_draft_ms, m.draft.base_ms()));
    CHECK(approx_eq(cfg.neural_draft_ms_per_depth, m.draft.per_depth_ms()));

    // Non-clean or invalid observations must be ignored.
    const uint64_t s_before = m.mtp_samples;
    const double   b_before = m.draft.base_ms();
    m.observe_mtp(3u, 999.0, false);
    m.observe_mtp(0u, 2.0, true);
    m.observe_mtp(2u, -1.0, true);
    m.observe_mtp(2u, std::numeric_limits<double>::quiet_NaN(), true);
    CHECK(m.mtp_samples == s_before && approx_eq(m.draft.base_ms(), b_before));
}

// ---------------------------------------------------------------------------------------------------------
// 3. Catch-up debt pricing (`neural_catchup_ms_per_skipped_row` + `observe_kv_catchup`)
// ---------------------------------------------------------------------------------------------------------
void test_catchup_pricing() {
    NcStepCostModel m;
    CHECK(approx_eq(m.catchup_ms_per_row, kNcR3CatchupRowMs));
    CHECK(approx_eq(m.planner(16u, 7u, false).neural_catchup_ms_per_skipped_row, 0.0));
    CHECK(approx_eq(m.planner(16u, 7u, true).neural_catchup_ms_per_skipped_row, kNcR3CatchupRowMs));

    // Outlier clamp + convergence on observe_kv_catchup.
    m.observe_kv_catchup(0u, 5.0, true);
    m.observe_kv_catchup(4u, 5.0, false);
    m.observe_kv_catchup(4u, std::numeric_limits<double>::infinity(), true);
    CHECK(m.catchup_samples == 0u);
    m.observe_kv_catchup(4u, 1e6, true);
    CHECK(m.catchup_ms_per_row <= kNcR3CatchupRowMs * (1.0 + 2.0 * kNcR2CostAlpha) + 1e-9);
    for (uint32_t i = 0; i < 200u; ++i) {
        m.observe_kv_catchup(8u, 1.6, true);  // 0.20 ms / row
    }
    CHECK(std::fabs(m.catchup_ms_per_row - 0.20) < 1e-3);

    // Marginal train-free chain: wins without catch-up pricing, loses when catch-up debt is high.
    std::array<float, 3> marginal = {0.58f, 0.58f, 0.58f};
    DraftSlotInput       slot;
    slot.p_chain          = marginal;
    slot.neural_ema       = 0.72f;
    slot.neural_max_depth = 3u;

    DraftPlannerConfig free_cfg = m.planner(16u, 7u, false);
    free_cfg.bypass_margin      = 0.0;
    const DraftSourceDecision d_free = armature::cache::choose_draft_source_and_depth(slot, m.verify, free_cfg);

    DraftPlannerConfig debt_cfg                = free_cfg;
    debt_cfg.neural_catchup_ms_per_skipped_row = 2.0;  // steep catch-up debt
    const DraftSourceDecision d_debt = armature::cache::choose_draft_source_and_depth(slot, m.verify, debt_cfg);

    CHECK(d_free.source == DraftSource::TrainFree || d_debt.source == DraftSource::Neural);
    // For any chain, increasing catch-up debt can never make a train-free bypass strictly MORE attractive than neural.
    CHECK(!(d_free.source == DraftSource::Neural && d_debt.source == DraftSource::TrainFree));

    // A very strong train-free chain still wins under realistic catch-up pricing (0.20 ms/row).
    std::array<float, 7> strong = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    slot.p_chain                = strong;
    const DraftSourceDecision d_strong =
        armature::cache::choose_draft_source_and_depth(slot, m.verify, m.planner(16u, 7u, true));
    CHECK(d_strong.source == DraftSource::TrainFree && d_strong.depth == 7u);
}

// ---------------------------------------------------------------------------------------------------------
// 4. MorphSpecDrafter::propose_chain_with_probs integration
// ---------------------------------------------------------------------------------------------------------
void test_morph_propose_chain_with_probs() {
    const std::array<int32_t, 1> eos = {2};
    MorphSpecConfig              cfg = MorphSpecConfig::compact_slot_preset();
    MorphSpecDrafter             drafter(cfg, eos);

    // Feed a strongly repeating token pattern so MorphSpec builds high-confidence predictions.
    const std::array<int32_t, 8> pat = {10, 20, 30, 40, 50, 60, 70, 80};
    for (uint32_t rep = 0; rep < 6u; ++rep) {
        drafter.ingest_committed(pat);
    }
    const std::array<int32_t, 2> trig = {10, 20};
    drafter.ingest_committed(trig);

    std::array<int32_t, kNcTrainFreeMaxDepth> tok_ref{}, tok_wp{};
    std::array<float, kNcTrainFreeMaxDepth>   prob_wp{};
    double                                    exp_ref = 0.0, exp_wp = 0.0;

    const uint32_t k_ref = drafter.propose_chain(tok_ref, &exp_ref);

    const uint64_t before = g_alloc_count.load(std::memory_order_relaxed);
    g_count_allocs        = true;
    const uint32_t k_wp   = drafter.propose_chain_with_probs(tok_wp, prob_wp, &exp_wp);
    g_count_allocs        = false;
    const uint64_t after  = g_alloc_count.load(std::memory_order_relaxed);

    CHECK(after == before);
    CHECK(k_wp == k_ref && k_wp > 0u);
    CHECK(approx_eq(exp_wp, exp_ref, 1e-6));

    NcTrainFreeChain chain;
    for (uint32_t i = 0; i < k_wp; ++i) {
        CHECK(tok_wp[i] == tok_ref[i]);
        CHECK(std::isfinite(prob_wp[i]) && prob_wp[i] >= 0.0f && prob_wp[i] <= 1.0f);
        CHECK(chain.push(tok_wp[i], prob_wp[i], 1000u));
    }
    CHECK(chain.length == k_wp);
    CHECK(approx_eq(chain.expected(), exp_wp, 1e-6));
}

// ---------------------------------------------------------------------------------------------------------
// 5. Round 3 rollback env switches & test-override hooks
// ---------------------------------------------------------------------------------------------------------
void test_r3_env_switches() {
    auto check_no_env = [](const char* name, bool (*fn)() noexcept) {
        const char*       old   = std::getenv(name);
        const std::string saved = old != nullptr ? old : "";
        ::unsetenv(name);
        CHECK(fn() == true);
        ::setenv(name, "1", 1);
        CHECK(fn() == false);
        ::setenv(name, "0", 1);
        CHECK(fn() == true);
        if (old != nullptr) ::setenv(name, saved.c_str(), 1);
        else ::unsetenv(name);
    };

    check_no_env("MAGNETO_NO_NC_R3_GDP_CONCAT", &nc_r3_gdp_concat_enabled);
    check_no_env("MAGNETO_NO_NC_R3_SHARED_AR_OVL", &nc_r3_shared_ar_ovl_enabled);
    // Catch-up pricing is opt-in default OFF (`MAGNETO_NC_R3_CATCHUP_PRICE=1`, overridden by `MAGNETO_NO_*`).
    {
        const char* o1 = std::getenv("MAGNETO_NC_R3_CATCHUP_PRICE");
        const char* o2 = std::getenv("MAGNETO_NO_NC_R3_CATCHUP_PRICE");
        std::string s1 = o1 ? o1 : "", s2 = o2 ? o2 : "";
        ::unsetenv("MAGNETO_NC_R3_CATCHUP_PRICE");
        ::unsetenv("MAGNETO_NO_NC_R3_CATCHUP_PRICE");
        CHECK(nc_r3_catchup_price_enabled() == false);
        ::setenv("MAGNETO_NC_R3_CATCHUP_PRICE", "1", 1);
        CHECK(nc_r3_catchup_price_enabled() == true);
        ::setenv("MAGNETO_NO_NC_R3_CATCHUP_PRICE", "1", 1);
        CHECK(nc_r3_catchup_price_enabled() == false);
        if (o1) ::setenv("MAGNETO_NC_R3_CATCHUP_PRICE", s1.c_str(), 1);
        else ::unsetenv("MAGNETO_NC_R3_CATCHUP_PRICE");
        if (o2) ::setenv("MAGNETO_NO_NC_R3_CATCHUP_PRICE", s2.c_str(), 1);
        else ::unsetenv("MAGNETO_NO_NC_R3_CATCHUP_PRICE");
    }

    // Kernel-level rollback hooks are latched once on first call in HIP builds; verify default ON + test overrides.
    nc_set_r3_mqa_hg16_override_for_test(-1);
    CHECK(nc_r3_mqa_hg16_enabled() == true);
    nc_set_r3_mqa_hg16_override_for_test(0);
    CHECK(!nc_r3_mqa_hg16_enabled());
    nc_set_r3_mqa_hg16_override_for_test(1);
    CHECK(nc_r3_mqa_hg16_enabled());
    nc_set_r3_mqa_hg16_override_for_test(-1);

    nc_set_r3_moe_opt_override_for_test(-1);
    CHECK(nc_r3_moe_opt_enabled() == true);
    nc_set_r3_moe_opt_override_for_test(0);
    CHECK(!nc_r3_moe_opt_enabled());
    nc_set_r3_moe_opt_override_for_test(1);
    CHECK(nc_r3_moe_opt_enabled());
    nc_set_r3_moe_opt_override_for_test(-1);
}

} // namespace

int main() {
    test_zero_alloc_planner();
    test_draft_latency_ema();
    test_catchup_pricing();
    test_morph_propose_chain_with_probs();
    test_r3_env_switches();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_r3_cpu: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_r3_cpu: ALL PASS\n");
    return 0;
}
