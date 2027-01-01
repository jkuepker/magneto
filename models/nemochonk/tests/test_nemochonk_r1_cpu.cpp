// models/nemochonk/tests/test_nemochonk_r1_cpu.cpp — Round 1 CPU unit + deterministic-seed property tests (no GPU):
//   1. Draft-row plan of a KV-only MTP step (single sequence, later chunks, packed sequences).
//   2. Lazy MTP catch-up state machine against a reference cache.
//   3. Morph-vs-neural gate and ContextCopy fallback order.
//   4. Deferred prompt capture life cycle and payload buffer pool.
//   5. Per-slot depth planner.
//   6. Prefill chunk planner + tail-absorb MoE workspace bounds.
//   7. Env switches.
// The GPU half of the KV-only contract (bit-identical MTP KV) is checked by test_nc_w4_mtp_chain.inc.

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_r1_helpers.hpp"
#include "nemochonk_spec_helpers.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace magneto;
using namespace magneto::nemochonk;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

struct ScopedEnv {
    std::string                name;
    std::optional<std::string> old;
    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* c = std::getenv(n)) old = c;
        if (v != nullptr) ::setenv(n, v, 1);
        else ::unsetenv(n);
    }
    ~ScopedEnv() {
        if (old) ::setenv(name.c_str(), old->c_str(), 1);
        else ::unsetenv(name.c_str());
    }
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next() noexcept {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t below(uint32_t n) noexcept { return uint32_t(next() % n); }
    float    unit() noexcept { return float(next() % 10001u) / 10000.0f; }
};

// One slot's MTP cache: value of row p = f(hidden row p, token p + 1); 0 = never written.
uint64_t kv_value(uint32_t hidden_pos, int32_t next_tok) { return (uint64_t(hidden_pos) + 1u) << 32 | uint32_t(next_tok); }

// ---------------------------------------------------------------------------------------------------------
// 1. Draft rows of a KV-only step
// ---------------------------------------------------------------------------------------------------------
void test_kv_only_rows() {
    XorShift64 rng(0x4B56u);
    for (uint32_t it = 0; it < 2000u; ++it) {
        const uint32_t           S = it % 3u == 0u ? 1u : 1u + rng.below(8u);
        std::vector<NcKvOnlySeq> seqs(S);
        uint32_t                 want = 0;
        for (NcKvOnlySeq& q : seqs) {
            q.pos0 = it % 3u == 1u ? 0u : rng.below(5000u);   // later chunks start past 0
            q.rows = 1u + rng.below(600u);
            q.want = rng.below(2u) != 0u;
            want += q.want ? 1u : 0u;
        }
        const NcKvOnlyRows p = nc_kv_only_rows(seqs);
        CHECK(p.src_row.size() == want && p.pos.size() == want && p.seq.size() == want && p.draft_of_seq.size() == S);
        uint32_t t = 0, k = 0;
        for (uint32_t i = 0; i < S; ++i) {
            t += seqs[i].rows;
            if (!seqs[i].want) {
                CHECK(p.draft_of_seq[i] == UINT32_MAX);   // cannot be chained from
                continue;
            }
            CHECK(p.draft_of_seq[i] == k && p.seq[k] == i);
            CHECK(p.src_row[k] == t - 1u && p.pos[k] == seqs[i].pos0 + seqs[i].rows - 1u);
            ++k;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. Lazy catch-up
// ---------------------------------------------------------------------------------------------------------
struct SlotModel {
    std::vector<int32_t>                     hist;    // tokens
    std::vector<uint64_t>                    kv;      // MTP cache
    std::vector<uint32_t>                    writes;  // per row
    std::array<uint32_t, kNcR1MtpStashRows>  stash{}; // hidden position parked in each stash row
    NcLazyMtpState                           st;
    uint32_t                                 len = 0; // trunk length

    void run(const NcLazyMtpRun& r, uint32_t base, uint32_t a) {
        CHECK(r.stash_rows <= r.rows && r.stash_rows <= kNcR1MtpStashRows);
        CHECK(r.h_off + (r.rows - r.stash_rows) <= a);   // trunk rows stay inside this step's rows
        for (uint32_t i = 0; i < r.rows; ++i) {
            const uint32_t hidden = i < r.stash_rows ? stash[i] : base + r.h_off + (i - r.stash_rows);
            const uint32_t p      = r.pos0 + i;
            CHECK(hidden == p);
            kv[p] = kv_value(hidden, hist[p + 1u]);
            ++writes[p];
        }
    }
};

void test_lazy_random() {
    XorShift64 rng(0x4E43523161ULL);
    uint32_t   flushes = 0, splits = 0, directs = 0, skipped_steps = 0;
    for (uint32_t iter = 0; iter < 400u; ++iter) {
        SlotModel      m;
        const uint32_t prompt = 1u + rng.below(40u);
        const uint32_t steps  = 1u + rng.below(120u);
        const uint32_t want_p = rng.below(101u);   // percent of steps that need a neural draft
        m.hist.resize(prompt + 1u);
        for (int32_t& t : m.hist) t = int32_t(rng.below(1000u));
        m.len = prompt;
        m.kv.assign(prompt, 1u);                   // the prefill wrote [0, prompt)
        m.writes.assign(prompt, 1u);
        for (uint32_t k = 0; k < steps; ++k) {
            const uint32_t a = 1u + rng.below(kNcR1MtpDirectRows), base = m.len;
            for (uint32_t j = 0; j < a; ++j) m.hist.push_back(int32_t(rng.below(1000u)));
            m.len += a;
            m.kv.resize(m.len, 0u);
            m.writes.resize(m.len, 0u);
            const bool          want = rng.below(100u) < want_p;
            const NcLazyMtpPlan p    = nc_lazy_mtp_plan(&m.st, base, a, want);
            CHECK((p.draft.rows > 0u) == want);
            if (p.stash_n > 0u) {
                CHECK(!want && p.kv.rows == 0u && p.stash_n == a && p.stash_dst + a <= kNcR1MtpStashRows);
                for (uint32_t j = 0; j < a; ++j) m.stash[p.stash_dst + j] = base + j;
                ++skipped_steps;
                continue;
            }
            CHECK(p.kv.rows <= kNcR1MtpStashRows + kNcR1MtpDirectRows);
            if (p.kv.rows > 0u) m.run(p.kv, base, a);
            if (!want) ++flushes;
            if (want) {
                CHECK(p.draft.rows <= kNcR1MtpDirectRows);
                m.run(p.draft, base, a);
                CHECK(p.draft.pos0 + p.draft.rows == m.len);   // the last accepted row drafts
                p.kv.rows > 0u ? ++splits : ++directs;
            }
            // Whatever ran left no holes and wrote every row exactly once.
            CHECK(m.st.n == 0u);
            for (uint32_t q = prompt; q < m.len; ++q) CHECK(m.writes[q] == 1u && m.kv[q] == kv_value(q, m.hist[q + 1u]));
        }
    }
    CHECK(flushes > 0u && splits > 0u && directs > 0u && skipped_steps > 0u);
}

void test_lazy_edges() {
    // Nothing parked: identical to the eager catch-up.
    NcLazyMtpState st;
    NcLazyMtpPlan  p = nc_lazy_mtp_plan(&st, 100u, 4u, true);
    CHECK(p.kv.rows == 0u && p.draft.pos0 == 100u && p.draft.rows == 4u && p.draft.stash_rows == 0u && p.draft.h_off == 0u);
    // 1 parked + 3 new rows still fit one captured graph; 2 + 3 split.
    (void)nc_lazy_mtp_plan(&st, 104u, 1u, false);
    p = nc_lazy_mtp_plan(&st, 105u, 3u, true);
    CHECK(p.kv.rows == 0u && p.draft.pos0 == 104u && p.draft.rows == 4u && p.draft.stash_rows == 1u);
    (void)nc_lazy_mtp_plan(&st, 108u, 2u, false);
    p = nc_lazy_mtp_plan(&st, 110u, 3u, true);
    CHECK(p.kv.pos0 == 108u && p.kv.rows == 4u && p.kv.stash_rows == 2u);
    CHECK(p.draft.pos0 == 112u && p.draft.rows == 1u && p.draft.h_off == 2u && p.draft.stash_rows == 0u);
    // Exactly full, then overflow -> KV-only flush including the new rows.
    for (uint32_t i = 0; i < 8u; ++i) CHECK(nc_lazy_mtp_plan(&st, 113u + 4u * i, 4u, false).stash_n == 4u);
    CHECK(st.n == kNcR1MtpStashRows);
    p = nc_lazy_mtp_plan(&st, 145u, 1u, false);
    CHECK(p.stash_n == 0u && p.draft.rows == 0u && p.kv.pos0 == 113u && p.kv.rows == 33u && p.kv.stash_rows == 32u);
    // A gap (speculation was off) drops the parked rows instead of writing them at wrong positions.
    (void)nc_lazy_mtp_plan(&st, 146u, 2u, false);
    p = nc_lazy_mtp_plan(&st, 200u, 2u, true);
    CHECK(p.kv.rows == 0u && p.draft.pos0 == 200u && p.draft.rows == 2u && p.draft.stash_rows == 0u);
    CHECK(nc_lazy_mtp_plan(&st, 202u, 0u, true).draft.rows == 0u);
}

// ---------------------------------------------------------------------------------------------------------
// 3. Gate + fallback
// ---------------------------------------------------------------------------------------------------------
void test_morph_gate() {
    // The bug this replaces: a k = 2 chain at p = 0.38 per token (0.52 expected) displaced a well-predicted MTP chain.
    CHECK(!nc_morph_beats_neural(0.38 + 0.38 * 0.38, 2u, 3u, 0.65f, 1u));
    CHECK(nc_morph_beats_neural(2.9, 3u, 3u, 0.95f, 1u));
    CHECK(nc_morph_beats_neural(0.52, 2u, 3u, 0.10f, 1u));   // MTP does badly on this slot
    CHECK(nc_morph_beats_neural(1.2, 2u, 0u, 0.0f, 4u));     // no MTP planned
    CHECK(!nc_morph_beats_neural(0.52, 2u, 0u, 0.0f, 4u));   // batched rows need a better hit rate
    CHECK(!nc_morph_beats_neural(0.0, 2u, 0u, 0.0f, 1u));
    CHECK(!nc_morph_beats_neural(1.0, 0u, 0u, 0.0f, 1u));
    XorShift64 rng(7u);
    for (uint32_t i = 0; i < 5000u; ++i) {   // monotone in both expectations
        const double   e  = 3.0 * double(rng.unit());
        const float    r  = rng.unit();
        const uint32_t nk = rng.below(4u), B = 1u + rng.below(4u);
        if (nc_morph_beats_neural(e, 3u, nk, r, B)) {
            CHECK(nc_morph_beats_neural(e + 0.1, 3u, nk, r, B));
            CHECK(nc_morph_beats_neural(e, 3u, nk, r * 0.5f, B));
        } else {
            CHECK(!nc_morph_beats_neural(e * 0.5, 3u, nk, r, B));
        }
    }
}

void test_context_copy_fallback() {
    // A weak Morph chain is declined, and ContextCopy (kept up to date with every token) still finds the exact repeat.
    std::vector<int32_t> text;
    for (int32_t i = 0; i < 48; ++i) text.push_back(1000 + i);
    std::vector<int32_t> prompt = text;
    prompt.push_back(7);
    NcContextCopy cc(prompt, 3u);
    for (int32_t i = 0; i < 24; ++i) cc.push(text[size_t(i)]);
    CHECK(!nc_morph_beats_neural(0.5, 2u, 3u, 0.65f, 1u));
    const std::vector<int32_t> d = cc.propose(3u);
    CHECK(d.size() == 3u && d[0] == text[24] && d[1] == text[25] && d[2] == text[26]);
}

// ---------------------------------------------------------------------------------------------------------
// 4. Deferred capture
// ---------------------------------------------------------------------------------------------------------
void test_deferred_capture() {
    const NcDeferredCapture none{}, d{4000u};
    NcFinishCapture         c = nc_r1_finish_capture(none, true, true, 4100u, 512u);
    CHECK(c.end_state && !c.prompt);                                 // nothing deferred: unchanged behaviour
    c = nc_r1_finish_capture(d, true, true, 4100u, 512u);
    CHECK(!c.end_state && c.prompt);                                 // one capture, not two nearly equal ones
    c = nc_r1_finish_capture(d, true, true, 4512u, 512u);
    CHECK(c.end_state && c.prompt);
    c = nc_r1_finish_capture(d, true, false, 4005u, 512u);
    CHECK(!c.end_state && c.prompt);                                 // short or cancelled generation keeps the prompt
    c = nc_r1_finish_capture(d, false, true, 9000u, 512u);
    CHECK(!c.end_state && !c.prompt);                                // engine error: state is not trusted
    c = nc_r1_finish_capture(d, true, true, 4000u, 0u);
    CHECK(!c.end_state && c.prompt);
}

void test_payload_pool() {
    std::shared_ptr<NcPayloadBytes> outlives;
    {
        NcPayloadPool  pool(2u, 3u << 20);
        const uint8_t* ptr = nullptr;
        {
            auto a = pool.acquire(1u << 20);
            CHECK(a->size() == (1u << 20));
            std::fill(a->begin(), a->end(), uint8_t(0xA5));
            ptr = a->data();
        }
        CHECK(pool.free_bytes() >= (1u << 20));
        {
            auto b = pool.acquire((1u << 20) - 100u);   // same buffer, exact size
            CHECK(b->data() == ptr && b->size() == (1u << 20) - 100u && pool.reuses() == 1u && pool.free_bytes() == 0u);
        }
        {
            auto c = pool.acquire(1000u);               // a small payload never pins the large buffer
            CHECK(c->size() == 1000u && c->data() != ptr && pool.reuses() == 1u);
        }
        std::vector<std::shared_ptr<NcPayloadBytes>> many;
        for (uint32_t i = 0; i < 6u; ++i) many.push_back(pool.acquire(1u << 20));
        many.clear();
        CHECK(pool.free_bytes() <= (3u << 20));         // bounded
        std::vector<std::thread> th;
        for (uint32_t t = 0; t < 4u; ++t) {
            th.emplace_back([&pool, t] {
                XorShift64 rng(t + 1u);
                for (uint32_t i = 0; i < 300u; ++i) {
                    auto p = pool.acquire(1u + rng.below(8192u));
                    p->back() = uint8_t(t);
                }
            });
        }
        for (std::thread& t : th) t.join();
        outlives = pool.acquire(64u);
    }
    outlives.reset();   // released after the pool is gone
}

// ---------------------------------------------------------------------------------------------------------
// 5. Per-slot depth
// ---------------------------------------------------------------------------------------------------------
void test_slot_depth() {
    uint32_t gated = 0;
    CHECK(nc_r1_slot_depth(0.0f, 1u, 3u, &gated) == 3u);    // c = 1 unchanged
    CHECK(nc_r1_slot_depth(0.9f, 5u, 3u, &gated) == 0u);    // > kNcMaxSpecBatch: none
    CHECK(nc_r1_slot_depth(0.9f, 4u, 0u, &gated) == 0u);
    // One bad slot no longer drags the others down.
    const std::array<float, 4>   ema{0.90f, 0.85f, 0.80f, 0.05f};
    const std::array<uint8_t, 4> on{1u, 1u, 1u, 1u};
    NcMtpDepthPlanner            batch;
    CHECK(batch.plan(ema, on, 3u) < 3u);
    for (size_t i = 0; i < 3u; ++i) CHECK(nc_r1_slot_depth(ema[i], 4u, 3u, &gated) == 3u);
    gated = 0;
    uint32_t probes = 0;
    for (uint32_t i = 0; i < 3u * NcMtpDepthPlanner::kProbePeriod; ++i) {
        const uint32_t k = nc_r1_slot_depth(ema[3], 4u, 3u, &gated);
        CHECK(k <= 1u);
        probes += k;
    }
    CHECK(probes == 3u);
    XorShift64 rng(0xD3);
    for (uint32_t it = 0; it < 4000u; ++it) {
        const float    e = rng.unit();
        const uint32_t B = 2u + rng.below(3u), base = 1u + rng.below(3u);
        uint32_t       g0 = 0, g1 = 0;
        const uint32_t lo = nc_r1_slot_depth(e * 0.5f, B, base, &g0), hi = nc_r1_slot_depth(e, B, base, &g1);
        CHECK(lo <= hi && hi <= base);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 6. Prefill chunks + workspace
// ---------------------------------------------------------------------------------------------------------
std::vector<uint32_t> chunks(uint32_t L, uint32_t absorb, bool busy, uint32_t cap) {
    std::vector<uint32_t> out;
    for (uint32_t pos = 0; pos < L;) {
        NcPrefillCandidate c;
        c.prompt_len        = L;
        c.prefill_pos       = pos;
        const uint32_t b    = nc_r1_prefill_budget(kNcR1TailBaseRows, absorb, L - pos, busy, cap);
        const auto     plan = nc_plan_packed_prefill(std::span<const NcPrefillCandidate>(&c, 1u), b, 64u, 64u, false);
        CHECK(plan.size() == 1u && plan[0].pos == pos && plan[0].n > 0u);
        if (plan.empty() || plan[0].n == 0u) break;
        out.push_back(plan[0].n);
        pos += plan[0].n;
        CHECK(plan[0].last == (pos == L));
    }
    return out;
}

void test_prefill_chunks() {
    const auto eq = [](const std::vector<uint32_t>& a, std::initializer_list<uint32_t> b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
    };
    CHECK(eq(chunks(4096u, 128u, false, 0u), {4096u}));
    CHECK(eq(chunks(4105u, 128u, false, 0u), {4105u}));
    CHECK(eq(chunks(4224u, 128u, false, 0u), {4224u}));
    CHECK(eq(chunks(4225u, 128u, false, 0u), {4096u, 129u}));
    CHECK(eq(chunks(8200u, 128u, false, 0u), {4096u, 4104u}));
    CHECK(eq(chunks(4105u, 0u, false, 0u), {4096u, 9u}));
    CHECK(eq(chunks(2500u, 128u, true, 1024u), {1024u, 1024u, 452u}));
    CHECK(eq(chunks(4105u, 128u, true, 0u), {4105u}));   // default: chunks do not depend on other sequences
    XorShift64 rng(99u);
    for (uint32_t i = 0; i < 2000u; ++i) {
        const uint32_t L = 1u + rng.below(20000u);
        uint32_t       sum = 0;
        for (const uint32_t n : chunks(L, 128u, false, 0u)) {
            CHECK(n <= 4224u);
            sum += n;
        }
        CHECK(sum == L);
        CHECK(chunks(L, 128u, false, 0u).size() <= chunks(L, 0u, false, 0u).size());
    }
}

void test_tail_absorb_workspace() {
    constexpr uint64_t kBudget = 224ULL << 20;
    // Released geometry: top-10 of 512 experts, 4096 / TP intermediate, 768 latent.
    constexpr auto tp2 = [](uint32_t rows) { return mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(rows, 10u, 2048u, 768u, 512u); };
    constexpr auto tp1 = [](uint32_t rows) { return mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(rows, 10u, 4096u, 768u, 512u); };
    static_assert(tp2(4224u) <= kBudget);
    static_assert(nc_r1_tail_absorb_rows(4096u, kBudget, tp2) == 128u);
    static_assert(nc_r1_tail_absorb_rows(4096u, tp2(4160u), tp2) == 64u);
    static_assert(nc_r1_tail_absorb_rows(4096u, tp2(4096u), tp2) == 0u);
    static_assert(nc_r1_tail_absorb_rows(4096u, kBudget, tp1) == 0u);   // does not fit one pass: no absorb
    // The planner keeps the whole grown chunk as ONE MoE pass; the F32 layout would not.
    CHECK(mxfp4_moe_plan_chunk_rows(4224u, kBudget, 10u, 2048u, 768u, 512u, true, true) == 4224u);
    CHECK(mxfp4_moe_plan_chunk_rows(4224u, kBudget, 10u, 2048u, 768u, 512u, true, false) < 4096u);
}

void test_env() {
    const auto check = [](const char* name, bool (*fn)() noexcept) {
        { ScopedEnv e(name, nullptr); CHECK(fn()); }
        { ScopedEnv e(name, "0"); CHECK(fn()); }
        { ScopedEnv e(name, "1"); CHECK(!fn()); }
    };
    check("MAGNETO_NO_NC_R1_KV_ONLY_MTP_PF", nc_r1_kv_only_mtp_enabled);
    check("MAGNETO_NO_NC_R1_LAZY_MTP", nc_r1_lazy_mtp_enabled);
    check("MAGNETO_NO_NC_R1_DEFER_CAPTURE", nc_r1_defer_capture_enabled);
    check("MAGNETO_NO_NC_R1_RAGGED_C4", nc_r1_ragged_c4_enabled);
    check("MAGNETO_NO_NC_R1_TAIL_ABSORB", nc_r1_tail_absorb_enabled);
    ScopedEnv no("MAGNETO_NO_NC_R1_BUSY_CHUNK", nullptr);
    { ScopedEnv e("MAGNETO_NC_R1_BUSY_CHUNK", nullptr); CHECK(nc_r1_busy_chunk_rows() == 0u); }
    { ScopedEnv e("MAGNETO_NC_R1_BUSY_CHUNK", "0"); CHECK(nc_r1_busy_chunk_rows() == 0u); }
    { ScopedEnv e("MAGNETO_NC_R1_BUSY_CHUNK", "1"); CHECK(nc_r1_busy_chunk_rows() == 1024u); }
    { ScopedEnv e("MAGNETO_NC_R1_BUSY_CHUNK", "512"); CHECK(nc_r1_busy_chunk_rows() == 512u); }
    {
        ScopedEnv e("MAGNETO_NC_R1_BUSY_CHUNK", "512");
        ScopedEnv n("MAGNETO_NO_NC_R1_BUSY_CHUNK", "1");
        CHECK(nc_r1_busy_chunk_rows() == 0u);
    }
}

} // namespace

int main() {
    test_kv_only_rows();
    test_lazy_random();
    test_lazy_edges();
    test_morph_gate();
    test_context_copy_fallback();
    test_deferred_capture();
    test_payload_pool();
    test_slot_depth();
    test_prefill_chunks();
    test_tail_absorb_workspace();
    test_env();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_r1_cpu: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_r1_cpu: all passed\n");
    return 0;
}
