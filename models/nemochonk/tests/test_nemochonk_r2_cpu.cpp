// models/nemochonk/tests/test_nemochonk_r2_cpu.cpp — Round 2 CPU unit + deterministic-seed property tests (no GPU):
//   1. Calibrated planner at the TP = 2 cost priors: strong train-free chains beat MTP, weak ones lose.
//   2. Online cost model and acceptance estimates.
//   3. Deep (R <= 8) verifies: record leases, commit, lazy MTP stash, rows-exact rule.
//   4. KV-only HipGraph keys and shapes.
//   5. Prefill profile, env switches.
// The GPU half (R = 8 verify and prefill overlap, 0-bit) is in test_nc_w4_mtp_chain.inc.

#include "nemochonk_r1_helpers.hpp"
#include "nemochonk_r2_helpers.hpp"
#include "nemochonk_state.hpp"
#include "nemochonk_vram_pools.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

using namespace magneto::nemochonk;
using armature::cache::BatchedDraftPlan;
using armature::cache::DraftSlotInput;
using armature::cache::DraftSource;
using armature::cache::DraftSourceDecision;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

// ---------------------------------------------------------------------------------------------------------
// 1. Planner
// ---------------------------------------------------------------------------------------------------------
DraftSourceDecision choose(const std::vector<float>& chain, float rate, const NcStepCostModel& m) {
    DraftSlotInput in;
    in.p_chain          = chain;
    in.neural_ema       = NcNeuralDepth{}.step_prob(rate);
    in.neural_max_depth = 3u;
    return armature::cache::choose_draft_source_and_depth(in, m.verify, m.planner(kNcR2MaxStepRows, kNcTrainFreeMaxDepth));
}

void test_planner_single() {
    const NcStepCostModel m;
    CHECK(std::abs(m.verify.predict_ms(1u, 1u) - 10.6) < 1e-9);
    CHECK(std::abs(m.verify.predict_ms(1u, 8u) - (10.6 + 7.0 * 0.22)) < 1e-9);
    CHECK(std::abs(3.0 * m.mtp_per_depth_ms - 4.2) < 1e-9);
    for (uint32_t k = 3; k <= kNcTrainFreeMaxDepth; ++k) {
        for (float rate : {0.3f, 0.5f, 0.65f}) {
            const DraftSourceDecision d = choose(std::vector<float>(k, 0.9f), rate, m);
            CHECK(d.source == DraftSource::TrainFree && d.depth == k);
        }
    }
    // The chain Round 1 took too often: 38 % per step, against MTP at its usual acceptance.
    for (uint32_t k = 2; k <= kNcTrainFreeMaxDepth; ++k) {
        const DraftSourceDecision d = choose(std::vector<float>(k, 0.38f), 0.65f, m);
        CHECK(d.source == DraftSource::Neural && d.depth == 3u);
    }
    // MTP that is almost never right is not worth its 1.4 ms per draft.
    CHECK(choose({}, 0.05f, m).source == DraftSource::None);
    CHECK(choose({}, 0.65f, m).source == DraftSource::Neural);
}

void test_planner_batch() {
    const NcStepCostModel m;
    std::mt19937          rng(0x52325u);
    uint32_t              deep = 0, neural = 0;
    for (uint32_t it = 0; it < 400u; ++it) {
        const uint32_t                  B  = 1u + rng() % 4u;
        const uint32_t                  tf = nc_r2_train_free_depth(B, 3u, true);
        std::vector<std::vector<float>> p(B);
        std::vector<DraftSlotInput>     in(B);
        for (uint32_t i = 0; i < B; ++i) {
            p[i].assign(rng() % (tf + 1u), float(rng() % 101u) / 100.0f);
            in[i].p_chain          = p[i];
            in[i].neural_ema       = float(rng() % 101u) / 100.0f;
            in[i].neural_max_depth = 3u;
        }
        const BatchedDraftPlan plan = armature::cache::plan_batched_draft_depths(in, m.verify, m.planner(kNcR2MaxStepRows, tf));
        CHECK(plan.slots.size() == B && plan.total_rows <= kNcR2MaxStepRows);
        for (uint32_t i = 0; i < B; ++i) {
            const DraftSourceDecision& d = plan.slots[i];
            if (d.source == DraftSource::TrainFree) CHECK(d.depth <= p[i].size());
            if (d.source == DraftSource::Neural) CHECK(d.depth <= kNcW12MtpMaxDepth);
            deep += d.depth > 3u ? 1u : 0u;
            neural += d.source == DraftSource::Neural ? 1u : 0u;
        }
    }
    CHECK(deep > 0u && neural > 0u);
    CHECK(nc_r2_train_free_depth(1u, 3u, true) == 7u && nc_r2_train_free_depth(2u, 3u, true) == 7u);
    CHECK(nc_r2_train_free_depth(3u, 3u, true) == 3u && nc_r2_train_free_depth(1u, 3u, false) == 3u);
}

// ---------------------------------------------------------------------------------------------------------
// 2. Cost model + estimates
// ---------------------------------------------------------------------------------------------------------
void test_cost_model() {
    NcStepCostModel m;
    m.observe_mtp(3u, 4.2, false);   // warm-up / capture steps teach nothing
    m.observe_verify(1u, 4u, 500.0, false);
    m.observe_mtp(0u, 4.2, true);
    m.observe_mtp(3u, std::numeric_limits<double>::quiet_NaN(), true);
    m.observe_verify(2u, 1u, 11.0, true);
    CHECK(m.verify_samples == 0u && m.mtp_samples == 0u && m.mtp_per_depth_ms == kNcR2MtpPerDepthMs);
    m.observe_mtp(3u, 1e6, true);   // one stall moves the EMA by at most alpha * (3x - x)
    CHECK(m.mtp_per_depth_ms <= kNcR2MtpPerDepthMs * (1.0 + 2.0 * kNcR2CostAlpha) + 1e-9);
    for (uint32_t i = 0; i < 200u; ++i) {
        m.observe_mtp(3u, 6.0, true);
        m.observe_verify(1u, 1u, 20.0, true);
        m.observe_verify(1u, 4u, 23.0, true);
    }
    CHECK(std::abs(m.mtp_per_depth_ms - 2.0) < 1e-3);
    CHECK(std::abs(m.verify.predict_ms(1u, 1u) - 20.0) < 0.05);
    CHECK(std::abs(m.verify.predict_ms(1u, 4u) - 23.0) < 0.1);
}

void test_estimates() {
    float e = 0.05f;
    for (uint32_t i = 0; i < 400u; ++i) {
        const float before = e;
        nc_r2_decay(&e, kNcR2NeuralPrior);
        CHECK(e >= before && e <= kNcR2NeuralPrior);
    }
    CHECK(std::abs(e - kNcR2NeuralPrior) < 1e-2f);
    // (p + p^2 + p^3) / 3 == rate at the cold-start depth; the rate itself once MTP runs at depth 1.
    NcNeuralDepth d;
    const float   p = d.step_prob(0.65f);
    CHECK(std::abs((p + p * p + p * p * p) / 3.0f - 0.65f) < 1e-3f);
    for (uint32_t i = 0; i < 100u; ++i) d.observe(1u);
    CHECK(std::abs(d.step_prob(0.4f) - 0.4f) < 1e-5f);
    // Per-step estimate converges to the true conditional probability whatever the chain length.
    for (uint32_t K : {3u, 7u}) {
        for (float truth : {0.3f, 0.8f}) {
            std::mt19937  rng(K);
            NcStepProbEma q(0.5f);
            double        sum = 0.0;
            for (uint32_t i = 0; i < 6000u; ++i) {
                uint32_t a = 0;
                while (a < K && float(rng() % 10000u) / 10000.0f < truth) ++a;
                q.observe(K, a);
                CHECK(q.p >= 0.0f && q.p <= 1.0f);
                if (i >= 1000u) sum += double(q.p);
            }
            CHECK(std::abs(sum / 5000.0 - double(truth)) < 0.12);
        }
    }
    NcStepProbEma z(kNcR2CopyPrior);
    z.observe(0u, 0u);
    CHECK(z.p == kNcR2CopyPrior);
    NcTrainFreeChain c;
    CHECK(!c.push(-1, 1.0f, 100u) && !c.push(100, 1.0f, 100u) && c.length == 0u && c.expected() == 0.0);
    for (uint32_t i = 0; i < kNcTrainFreeMaxDepth; ++i) CHECK(c.push(int32_t(i), 0.5f, 100u));
    CHECK(!c.push(1, 1.0f, 100u) && c.p_chain().size() == kNcTrainFreeMaxDepth);
    CHECK(std::abs(c.expected() - (1.0 - std::pow(0.5, 7.0))) < 1e-9);
}

// ---------------------------------------------------------------------------------------------------------
// 3. Deep verifies
// ---------------------------------------------------------------------------------------------------------
// Random verify rounds of R <= 8 over 4 x 3 records: base leases first, then deep chains borrow. Every record id stays
// unique, no row lacks a record, and the accepted row's record becomes the committed one.
void test_deep_leases() {
    constexpr uint32_t      S = 6, L = 4, K = 3, kBase = 20;
    NcSpecLeasePool         p;
    std::array<uint32_t, S> cur{};
    p.init(S, L, K, kBase, kNcTrainFreeMaxDepth);
    CHECK(p.max_per_slot() == kNcTrainFreeMaxDepth);
    for (uint32_t s = 0; s < S; ++s) cur[s] = s;
    std::mt19937 rng(0xDEE9u);
    uint32_t     full_deep = 0, cut = 0;
    for (uint32_t step = 0; step < 2000u; ++step) {
        const uint32_t        B = 1u + rng() % L;
        std::vector<uint32_t> who(S);
        for (uint32_t s = 0; s < S; ++s) who[s] = s;
        std::shuffle(who.begin(), who.end(), rng);
        who.resize(B);
        for (uint32_t s : who) CHECK(p.acquire(s) && p.held_records(s) == K);
        for (uint32_t s : who) {
            const uint32_t want = 1u + rng() % kNcTrainFreeMaxDepth;
            const uint32_t got  = p.extend(s, want);
            CHECK(got >= K && got <= std::max(K, want));
            if (want > K) (got == want ? full_deep : cut) += 1u;
            if (B == 1u) CHECK(got >= want);   // a lone sequence always gets its 7 drafts
        }
        std::set<int32_t> seen;
        uint32_t          total = 0;
        for (uint32_t s = 0; s < S; ++s) {
            CHECK(seen.insert(int32_t(cur[s])).second);
            for (uint32_t j = 0; j < p.held_records(s); ++j) CHECK(p.record(s, j) >= 0 && seen.insert(p.record(s, j)).second);
            CHECK(p.record(s, p.held_records(s)) == -1);
            total += p.held_records(s);
        }
        CHECK(total <= L * K);
        for (uint32_t s : who) {
            const uint32_t a = 1u + rng() % (p.held_records(s) + 1u);
            if (a >= 2u) {
                const int32_t want = p.record(s, a - 2u);
                CHECK(p.swap_committed(s, a - 2u, &cur[s]) && int32_t(cur[s]) == want);
            }
            p.release(s);
        }
        CHECK(p.free_leases() == L);
    }
    CHECK(full_deep > 100u && cut > 100u);
    CHECK(p.extend(0u, 7u) == 0u);   // nothing to extend without a lease
    // Two deep sequences share 12 records: 8 + 6 rows, inside the 16-row step limit.
    CHECK(p.acquire(0u) && p.acquire(1u));
    CHECK(p.extend(0u, 7u) == 7u && p.extend(1u, 7u) == 5u && !p.acquire(2u));

    NemoChonkStateConfig c;
    c.num_slots = 16u, c.spec_records_per_slot = 3u, c.max_spec_seqs = 4u;
    const uint32_t before = c.total_records();
    CHECK(c.spec_records_limit() == 3u);
    c.spec_records_deep = kNcTrainFreeMaxDepth;
    CHECK(c.spec_records_limit() == 7u && c.total_records() == before);   // zero extra VRAM
    c.max_spec_seqs = 2u;
    CHECK(c.spec_records_limit() == 6u);
    c.spec_records_per_slot = 0u;
    CHECK(c.spec_records_limit() == 0u);
}

// Up to 8 accepted rows per step: every trunk position reaches the MTP cache exactly once and in order, and a draft request
// stays within one captured graph.
void test_deep_stash() {
    std::mt19937 rng(0x57A5u);
    uint32_t     splits = 0;
    for (uint32_t it = 0; it < 300u; ++it) {
        NcLazyMtpState                          st;
        std::array<uint32_t, kNcR1MtpStashRows> stash{};
        uint32_t                                len = 1u + rng() % 50u, filled = len;
        const auto run = [&](const NcLazyMtpRun& r, uint32_t base, uint32_t a) {
            CHECK(r.stash_rows <= r.rows && r.h_off + (r.rows - r.stash_rows) <= a);
            for (uint32_t i = 0; i < r.rows; ++i) {
                const uint32_t hidden = i < r.stash_rows ? stash[i] : base + r.h_off + (i - r.stash_rows);
                CHECK(hidden == r.pos0 + i && hidden == filled);
                ++filled;
            }
        };
        for (uint32_t k = 0; k < 60u; ++k) {
            const uint32_t      a = 1u + rng() % kNcVerifyMaxRows, base = len;
            const bool          want = rng() % 4u == 0u;
            const NcLazyMtpPlan p    = nc_lazy_mtp_plan(&st, base, a, want);
            len += a;
            if (p.stash_n > 0u) {
                CHECK(p.stash_n == a && p.stash_dst + a <= kNcR1MtpStashRows);
                for (uint32_t j = 0; j < a; ++j) stash[p.stash_dst + j] = base + j;
                continue;
            }
            CHECK(p.kv.rows <= kNcR1MtpStashRows + kNcVerifyMaxRows && p.draft.rows <= kNcR1MtpDirectRows);
            run(p.kv, base, a);
            run(p.draft, base, a);
            splits += p.kv.rows > 0u && p.draft.rows > 0u ? 1u : 0u;
            CHECK(filled == len);
        }
    }
    CHECK(splits > 0u);
}

void test_exact_rule() {
    for (uint32_t n = 1; n <= 20u; ++n) {
        CHECK(nc_r2_seq_exact(n, false, 4u, kNcVerifyMaxRows) == (n <= 4u));   // prompt chunks keep their kernels
        CHECK(nc_r2_seq_exact(n, true, 4u, kNcVerifyMaxRows) == (n <= 8u));
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4. KV-only graphs
// ---------------------------------------------------------------------------------------------------------
void test_kv_only_keys() {
    std::unordered_set<NcMtpGraphKey, NcMtpGraphKeyHash>           m;
    std::unordered_set<NcMtpChainGraphKey, NcMtpChainGraphKeyHash> c;
    std::set<size_t>                                               hm, hc;
    size_t                                                         n = 0;
    for (bool kv : {false, true}) {
        for (bool sparse : {false, true}) {
            for (uint32_t stride : {64u, 4096u}) {
                for (uint32_t rows = 1; rows <= 16u; ++rows) {
                    const std::array<uint32_t, 1> len{rows};
                    const std::array<bool, 3>     sp{sparse, sparse, sparse};
                    const std::array<uint32_t, 3> st{stride, stride, stride};
                    const NcMtpGraphKey           a = nc_make_mtp_graph_key(len, 1u, stride, sparse, false, kv);
                    const NcMtpChainGraphKey      b = nc_make_mtp_chain_graph_key(len, 3u, sp, st, kv);
                    CHECK(a.kv_only == kv && b.kv_only == kv);
                    CHECK(m.insert(a).second && c.insert(b).second);
                    hm.insert(NcMtpGraphKeyHash{}(a)), hc.insert(NcMtpChainGraphKeyHash{}(b));
                    ++n;
                }
            }
        }
    }
    CHECK(hm.size() == n && hc.size() == n);   // the bit reaches the hash, not only operator==
    const std::array<uint32_t, 1> one{4u};
    CHECK(nc_make_mtp_graph_key(one, 0u, 64u, false, false) == nc_make_mtp_graph_key(one, 0u, 64u, false, false, false));

    CHECK(nc_r2_mtp_graph_shape_ok(true, true, 16u, 16u, 4u, 16u, 256u));
    CHECK(!nc_r2_mtp_graph_shape_ok(true, true, 17u, 17u, 4u, 16u, 256u));
    CHECK(!nc_r2_mtp_graph_shape_ok(true, false, 4u, 4u, 4u, 16u, 256u));   // rollback: KV-only always eager
    for (bool on : {false, true}) {                                       // full steps never depend on the switch
        CHECK(nc_r2_mtp_graph_shape_ok(false, on, 256u, 4u, 4u, 16u, 256u));
        CHECK(!nc_r2_mtp_graph_shape_ok(false, on, 5u, 5u, 4u, 16u, 256u));
    }
}

// ---------------------------------------------------------------------------------------------------------
// 5. Profile + env
// ---------------------------------------------------------------------------------------------------------
void test_profile() {
    NcPrefillProfile p;
    p.add(NcPfPhase::Gdp, 6.0);
    p.add(NcPfPhase::P2P, 1.0);
    p.add(NcPfPhase::P2P, 1.0);
    CHECK(p.total() == 8.0);
    const std::string s = p.format("prefill", 4096u);
    CHECK(s.find("prefill T=4096 total=8.000 ms") != std::string::npos);
    CHECK(s.find("gdp 6.000 (75.0%)") != std::string::npos && s.find("p2p_ar 2.000 (25.0%)") != std::string::npos);
    CHECK(s.find("dsa") == std::string::npos);
    CHECK(NcPrefillProfile{}.format("x", 0u).find("total=0.000") != std::string::npos);
}

void test_env() {
    struct Switch {
        const char* name;
        bool (*on)() noexcept;
        bool def;
    };
    const std::array<Switch, 4> sw{{{"MAGNETO_NO_NC_R2_CAL_GATE", &nc_r2_cal_gate_enabled, true},
                                    {"MAGNETO_NO_NC_R2_DEEP_MORPH", &nc_r2_deep_morph_enabled, true},
                                    {"MAGNETO_NO_NC_R2_PF_OVERLAP", &nc_r2_pf_overlap_enabled, true},
                                    {"MAGNETO_NC_PROFILE", &nc_profile_enabled, false}}};
    for (const Switch& s : sw) ::unsetenv(s.name);
    for (const Switch& s : sw) {
        CHECK(s.on() == s.def);
        ::setenv(s.name, "1", 1);
        for (const Switch& o : sw) CHECK(o.on() == (o.name == s.name ? !o.def : o.def));   // independent
        ::setenv(s.name, "0", 1);
        CHECK(s.on() == s.def);
        ::unsetenv(s.name);
    }
}

} // namespace

int main() {
    test_planner_single();
    test_planner_batch();
    test_cost_model();
    test_estimates();
    test_deep_leases();
    test_deep_stash();
    test_exact_rule();
    test_kv_only_keys();
    test_profile();
    test_env();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_r2_cpu: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_r2_cpu: PASS\n");
    return 0;
}
