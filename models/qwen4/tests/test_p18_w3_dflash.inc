// models/qwen4/tests/test_p18_w3_dflash.inc -- [p18-w3] DFlash2 acceptance-aware verify-depth trim.
//
// TWO sections, selected by the including TU. Not a standalone TU and it #includes nothing.
//
// (1) CPU SECTION (default; no /dev/kfd, no HIP). Uses only what `test_qwen4_cpu.cpp` already provides at file scope: CHECK,
//     `using namespace magneto::qwen4`, "../src/qwen4_dflash.hpp" (Qwen4DfTrim, qwen4_dflash_trim_*, Qwen4DFlashGate*,
//     qwen4_dflash_gate_*), <array>, <span>, <cstdio>, <cstdint>. Wire it up in `test_qwen4_cpu.cpp` (coordinator):
//
//         #include "test_p18_w3_dflash.inc"     // file scope, next to `test_p15_w3_cpu.inc`
//         ...
//         test_p18_w3_dflash_cpu();             // CPU: verify-depth trim
//         test_p18_w3_gate_censor_cpu();        // CPU: gate exploring / trimmed-step timing / censoring-aware record
//
// (2) GPU SECTION (`#define MAGNETO_P18W3_DFLASH_GPU_SECTION 1` before the include; GPU TU only, label `gpu`): same pattern as
//     `MAGNETO_P14W3_DFLASH_SECTION` in test_p14_w3.inc (helpers used: CHECK, CHECK_OK, gpu.dev / gpu.st, sync, dalloc, dl):
//
//         #define MAGNETO_P18W3_DFLASH_GPU_SECTION 1
//         #include "test_p18_w3_dflash.inc"     // in test_qwen4_kernels_gpu.cpp, after test_p14_w3.inc
//         #undef MAGNETO_P18W3_DFLASH_GPU_SECTION
//         ...
//         test_p18_w3_p2p_wait_relax_gpu();     // GPU: k_dflash_p2p_wait_flag relax == 0 / 1 loopback + bounded-spin timeout
//
// There are no tests for the engine-only host reorderings (`MAGNETO_Q4_DF_EARLY_ING_P18`, `MAGNETO_Q4_DF_B1_DEFER_P18`, the TP = 2
// enqueue / collect path of `MAGNETO_Q4_DF_TP2_DEFER_P18`): they have no pure-header surface (`will_finish` shares
// `finish_reason_of` with `deliver` by construction). Their T = 0 parity / HipGraph hit-rate gates are the usual tatooine
// `spec=off == spec=dflash` runs (c = 1 and TP = 2).
//
// Asserts:
//   PARSE.   `MAGNETO_Q4_DF_TRIM_HEADROOM_P18`: unset / empty / non-digit -> 1; digits clamped to [0, 4].
//   BOUNDS.  trim depth <= proposed depth m; >= 1 for m >= 1; 0 stays 0; m <= 2 and "no history" are untouched.
//   BUCKET.  depth is one of {2, 3, 5, 7} or exactly m (so verify shapes stay inside {T = 1 + m, m <= spec_k}).
//   MONO.    depth is non-decreasing in the EMA and in the headroom, and non-decreasing in m for a fixed EMA.
//   FULL.    EMA >= 7 (json / math / code) => full depth for every m (headroom >= 1; with headroom 0 for every m <= 7); a saturated step (whole draft accepted) is censored:
//            the EMA is lifted to the verified depth, so a long accepted run walks 2 -> 3 -> 5 -> 7 -> m.
//   LOW.     chat / prose: acceptance 0..1 per step settles at depth 2 (headroom 1) -- never above 3 -- and the EMA decays
//            back from a json-like burst without ever exceeding the proposed depth.
//   RESET.   a default `Qwen4DfTrim{}` has no history (full depth); `proposed == 0` carries no evidence.
//   CONSTEXPR. every helper is usable in constant expressions.

#if !defined(MAGNETO_P18W3_DFLASH_GPU_SECTION)  // ===================== CPU SECTION =====================

static_assert(qwen4_dflash_trim_parse_headroom(nullptr) == 1u);
static_assert(qwen4_dflash_trim_parse_headroom("") == 1u);
static_assert(qwen4_dflash_trim_parse_headroom("0") == 0u);
static_assert(qwen4_dflash_trim_parse_headroom("3") == 3u);
static_assert(qwen4_dflash_trim_parse_headroom("99") == 4u);
static_assert(qwen4_dflash_trim_parse_headroom("x") == 1u);
static_assert(qwen4_dflash_trim_depth(Qwen4DfTrim{}, 7u, 1u) == 7u);  // no history => full depth

[[maybe_unused]] static void test_p18_w3_dflash_cpu() {
    std::printf("[p18-w3] DFlash2 acceptance-aware verify-depth trim (CPU)\n");

    // ---- PARSE ----
    CHECK(qwen4_dflash_trim_parse_headroom("2") == 2u);
    CHECK(qwen4_dflash_trim_parse_headroom("4") == 4u);
    CHECK(qwen4_dflash_trim_parse_headroom("5") == 4u);
    CHECK(qwen4_dflash_trim_parse_headroom("-1") == 1u);
    CHECK(qwen4_dflash_trim_parse_headroom("1.5") == 1u);
    CHECK(qwen4_dflash_trim_parse_headroom("99999999999") == 4u);  // saturating accumulate, no overflow

    constexpr uint32_t kMaxM = 15u;
    const auto is_bucket = [](uint32_t d) {
        for (const uint32_t b : kQ4DfTrimBuckets) {
            if (d == b) return true;
        }
        return false;
    };

    // ---- BOUNDS / BUCKET / MONO over a dense (m, ema, headroom) grid ----
    for (uint32_t hr = 0u; hr <= kQ4DfTrimMaxHeadroom; ++hr) {
        for (uint32_t m = 0u; m <= kMaxM; ++m) {
            uint32_t prev = 0u;
            for (int e100 = 0; e100 <= 1500; e100 += 5) {  // ema 0.00 .. 15.00
                Qwen4DfTrim t{};
                t.ema = float(e100) / 100.0f;
                const uint32_t d = qwen4_dflash_trim_depth(t, m, hr);
                CHECK(d <= m);                       // never deeper than the proposal
                CHECK(m == 0u || d >= 1u);           // a non-empty draft keeps >= 1 row
                CHECK(m != 0u || d == 0u);
                if (m <= kQ4DfTrimBuckets[0]) CHECK(d == m);  // nothing to trim at <= 2 rows
                CHECK(d == m || is_bucket(d));       // {2, 3, 5, 7} or the untrimmed depth
                CHECK(d >= prev);                    // monotone in the EMA
                prev = d;
                if (t.ema >= 7.0f && hr >= 1u) CHECK(d == m);  // json / math / code keeps the full depth (want >= 8 > every bucket)
                if (t.ema >= 7.0f && m <= 7u) CHECK(d == m);   // ... and with headroom 0 for any depth the largest bucket covers
                if (hr + 1u <= kQ4DfTrimMaxHeadroom) CHECK(qwen4_dflash_trim_depth(t, m, hr + 1u) >= d);  // monotone in headroom
            }
            Qwen4DfTrim none{};
            CHECK(qwen4_dflash_trim_depth(none, m, hr) == m);  // RESET: no history => full depth
        }
    }
    for (uint32_t hr = 0u; hr <= kQ4DfTrimMaxHeadroom; ++hr) {  // monotone in m for a fixed EMA
        for (int e100 = 0; e100 <= 900; e100 += 25) {
            Qwen4DfTrim t{};
            t.ema = float(e100) / 100.0f;
            uint32_t prev = 0u;
            for (uint32_t m = 0u; m <= kMaxM; ++m) {
                const uint32_t d = qwen4_dflash_trim_depth(t, m, hr);
                CHECK(d >= prev);
                prev = d;
            }
        }
    }

    // ---- exact table at the default headroom (1): ceil(ema) + 1 rounded UP to a bucket ----
    {
        const auto depth = [](float ema, uint32_t m) {
            Qwen4DfTrim t{};
            t.ema = ema;
            return qwen4_dflash_trim_depth(t, m, kQ4DfTrimDefHeadroom);
        };
        CHECK(depth(0.0f, 7u) == 2u);
        CHECK(depth(0.4f, 7u) == 2u);
        CHECK(depth(1.0f, 7u) == 2u);
        CHECK(depth(1.2f, 7u) == 3u);   // chat/prose average (~1.2 accepted) -> 3 verify rows beyond the anchor
        CHECK(depth(2.0f, 7u) == 3u);
        CHECK(depth(2.5f, 7u) == 5u);
        CHECK(depth(4.0f, 7u) == 5u);
        CHECK(depth(4.9f, 7u) == 7u);
        CHECK(depth(6.0f, 7u) == 7u);
        CHECK(depth(7.0f, 7u) == 7u);
        CHECK(depth(1.2f, 3u) == 3u);   // capped at the proposed depth
        CHECK(depth(0.0f, 1u) == 1u);
        CHECK(depth(9.0f, 11u) == 11u); // beyond the largest bucket: keep everything
        CHECK(depth(4.9f, 11u) == 7u);
    }

    // ---- RECORD: censoring / EMA dynamics ----
    {
        Qwen4DfTrim t{};
        qwen4_dflash_trim_record(t, 0u, 0u);   // no evidence
        CHECK(t.ema < 0.0f);
        qwen4_dflash_trim_record(t, 7u, 0u);   // first sample seeds the EMA
        CHECK(t.ema == 0.0f);
        CHECK(qwen4_dflash_trim_depth(t, 7u, 1u) == 2u);

        // saturation walk-back: always accept everything that was verified -> 2 -> 3 -> 5 -> 7 -> 7
        const uint32_t want[5] = {2u, 3u, 5u, 7u, 7u};
        for (uint32_t i = 0u; i < 5u; ++i) {
            const uint32_t d = qwen4_dflash_trim_depth(t, 7u, 1u);
            CHECK(d == want[i]);
            qwen4_dflash_trim_record(t, d, d);  // whole draft accepted (censored)
            CHECK(t.ema >= float(d));           // lifted to at least the verified depth
        }
        CHECK(qwen4_dflash_trim_depth(t, 7u, 1u) == 7u);

        // accepted is clamped to proposed (a stale / oversize value never lifts the EMA above the depth)
        Qwen4DfTrim c{};
        qwen4_dflash_trim_record(c, 3u, 99u);
        CHECK(c.ema == 3.0f);
    }

    // ---- LOW: chat / prose (0..1 accepted per step) settles shallow; json (7 accepted) stays full; bursts recover ----
    {
        Qwen4DfTrim chat{};
        uint32_t    d = 7u;
        for (uint32_t i = 0u; i < 64u; ++i) {
            d = qwen4_dflash_trim_depth(chat, 7u, 1u);
            qwen4_dflash_trim_record(chat, d, (i & 1u) ? 1u : 0u);  // 0, 1, 0, 1 ...
        }
        CHECK(d == 2u);  // never above 3, settles at the smallest bucket
        for (uint32_t i = 0u; i < 4u; ++i) {  // a burst of full acceptance returns to depth 7 within 4 steps
            d = qwen4_dflash_trim_depth(chat, 7u, 1u);
            qwen4_dflash_trim_record(chat, d, d);
        }
        CHECK(qwen4_dflash_trim_depth(chat, 7u, 1u) == 7u);
        // ... and decays back once acceptance drops again (EMA, not a latch)
        for (uint32_t i = 0u; i < 64u; ++i) {
            d = qwen4_dflash_trim_depth(chat, 7u, 1u);
            qwen4_dflash_trim_record(chat, d, 0u);
        }
        CHECK(qwen4_dflash_trim_depth(chat, 7u, 1u) == 2u);

        Qwen4DfTrim json{};
        for (uint32_t i = 0u; i < 64u; ++i) {
            d = qwen4_dflash_trim_depth(json, 7u, 1u);
            CHECK(d == 7u);
            qwen4_dflash_trim_record(json, d, 7u);
        }
        // mostly-high acceptance with occasional misses keeps >= 5 rows (EMA stays >= 4)
        Qwen4DfTrim mix{};
        for (uint32_t i = 0u; i < 200u; ++i) {
            d = qwen4_dflash_trim_depth(mix, 7u, 1u);
            qwen4_dflash_trim_record(mix, d, (i % 5u == 0u) ? 1u : d);
            if (i >= 8u) CHECK(d >= 5u);
        }
    }

    // ---- never emits a depth that could exceed the untrimmed row count (rows_exact regime) over random-ish traces ----
    {
        uint32_t x = 12345u;
        Qwen4DfTrim t{};
        for (uint32_t i = 0u; i < 5000u; ++i) {
            x = x * 1664525u + 1013904223u;
            const uint32_t m = 1u + (x >> 8) % 7u;           // proposed depth 1..7
            const uint32_t d = qwen4_dflash_trim_depth(t, m, 1u + ((x >> 16) % 3u));
            CHECK(d >= 1u && d <= m);
            qwen4_dflash_trim_record(t, d, (x >> 20) % (d + 1u));
            CHECK(t.ema >= 0.0f && t.ema <= 7.0f + 1e-3f);
        }
    }

    // ---- CONSTEXPR ----
    static_assert([] {
        Qwen4DfTrim t{};
        qwen4_dflash_trim_record(t, 7u, 7u);
        return qwen4_dflash_trim_depth(t, 7u, 1u) == 7u;
    }());
    static_assert([] {
        Qwen4DfTrim t{};
        qwen4_dflash_trim_record(t, 7u, 1u);
        return qwen4_dflash_trim_depth(t, 7u, 1u) == 2u;
    }());
}

// ---------------------------------------------------------------------------------------------------------------------
// Gate x trim interaction: `qwen4_dflash_gate_exploring`, trimmed-step timing, censoring-aware `qwen4_dflash_gate_record`.
//   OBS.     `qwen4_dflash_obs_censored_at`: only a TRIMMED observation with accepted >= proposed is censored, and only above
//            `proposed` (a rejection inside the prefix, or a drafter-cut draft, is exact).
//   EXPLORE. true while deep has < 2 timed samples / a candidate is untimed / plain has < 2 / probe_left / up_left; false in
//            steady state, for `Always` and for m_max == 0.
//   TIMING.  a trimmed step (any obs.trimmed or the `any_trimmed` flag) never touches raw / n_ms / ms, but still sets last_run.
//   CENSOR.  hand-computed EMA values for censored / uncensored mixes in Deep and V2 mode; zero uncensored observations =>
//            the statistic (value, n_tok, last_tok, n_gain) is not updated; untrimmed observations behave exactly as before.
//   TRACE.   a random trim-depth trace over a constant true acceptance A = 5 leaves tok(3) == 4, p_sat == 1, gain == 2 EXACTLY
//            (the old, censoring-blind record dragged all three down on every trimmed step).
// ---------------------------------------------------------------------------------------------------------------------
[[maybe_unused]] static void test_p18_w3_gate_censor_cpu() {
    std::printf("[p18-w3] DFlash2 gate: exploring / trimmed timing / censoring-aware record (CPU)\n");
    using M = Qwen4DFlashGateMode;
    using O = Qwen4DFlashGateObs;
    const auto one = [](const O& o) { return std::span<const O>(&o, 1u); };
    const auto near = [](double a, double b) { return a - b < 1e-12 && b - a < 1e-12; };

    // ---- OBS ----
    static_assert(qwen4_dflash_obs_censored_at(O{3u, 3u, true}, 7u));
    static_assert(!qwen4_dflash_obs_censored_at(O{3u, 3u, true}, 3u));
    static_assert(!qwen4_dflash_obs_censored_at(O{3u, 3u, true}, 2u));
    static_assert(!qwen4_dflash_obs_censored_at(O{3u, 2u, true}, 7u));   // rejected inside the prefix: exact at every depth
    static_assert(!qwen4_dflash_obs_censored_at(O{3u, 3u, false}, 7u));  // drafter-cut draft: deterministic, exact
    static_assert(qwen4_dflash_obs_censored_at(O{3u, 9u, true}, 4u));    // accepted > proposed is still "everything accepted"
    CHECK(!qwen4_dflash_obs_censored_at(O{}, 7u));

    // ---- EXPLORE ----
    {
        Qwen4DFlashGate g;  // V2: candidates {3, 7}
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));
        g.cell[7].n_ms = 2u;
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));  // depth 3 never timed
        g.cell[3].n_ms = 1u;
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));  // plain decode never timed
        g.cell[0].n_ms = 1u;
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));  // plain decode needs 2 samples
        g.cell[0].n_ms = 2u;
        CHECK(!qwen4_dflash_gate_exploring(g, 7u, M::V2)); // steady state
        g.probe_left = 1u;
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));
        g.probe_left = 0u;
        g.up_left = 1u;
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));
        g.up_left = 0u;
        g.cell[7].n_ms = 1u;
        CHECK(qwen4_dflash_gate_exploring(g, 7u, M::V2));  // deepest depth: < kQ4DfGateExploreDeep timed samples
        CHECK(!qwen4_dflash_gate_exploring(g, 0u, M::V2));  // no candidate at all
        Qwen4DFlashGate fresh;
        CHECK(!qwen4_dflash_gate_exploring(fresh, 7u, M::Always));  // never decides on timings
        CHECK(qwen4_dflash_gate_exploring(fresh, 7u, M::Deep));
        fresh.cell[7].n_ms = 2u;  // Deep: the single candidate is the deepest depth; depth 3 is irrelevant
        fresh.cell[0].n_ms = 2u;
        CHECK(!qwen4_dflash_gate_exploring(fresh, 7u, M::Deep));
        CHECK(qwen4_dflash_gate_exploring(fresh, 7u, M::V2));  // ... but V2 still has to time depth 3
        fresh.probe_left = 3u;
        CHECK(qwen4_dflash_gate_exploring(fresh, 7u, M::Deep));
    }

    // ---- TIMING ----
    {
        Qwen4DFlashGate g;
        g.step = 5u;
        const O t31{3u, 1u, true};
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 10.0, one(t31));
        CHECK(g.cell[7].raw == 0u && g.cell[7].n_ms == 0u && g.cell[7].ms == 0.0);  // a trimmed step is not a run
        CHECK(g.cell[7].last_run == 5u);
        const O full{7u, 5u};
        for (uint32_t i = 0u; i < 3u; ++i) qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 20.0, one(full));
        CHECK(g.cell[7].raw == 3u && g.cell[7].n_ms == 1u && g.cell[7].ms == 20.0);  // 2 cold samples discarded, 3rd seeds
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 4.0, one(t31));
        CHECK(g.cell[7].raw == 3u && g.cell[7].n_ms == 1u && g.cell[7].ms == 20.0);  // still untouched
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 4.0, one(full), /*any_trimmed=*/true);  // explicit flag, untrimmed obs
        CHECK(g.cell[7].raw == 3u && g.cell[7].n_ms == 1u && g.cell[7].ms == 20.0);
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 30.0, one(full));  // an untrimmed step times as before
        CHECK(g.cell[7].raw == 4u && g.cell[7].n_ms == 2u && near(g.cell[7].ms, 22.0));  // 20 + 0.2 * (30 - 20)
    }

    // ---- CENSOR (Deep: single candidate 7) ----
    {
        Qwen4DFlashGate g;
        qwen4_dflash_gate_record(g, 7u, 7u, M::Deep, 10.0, one(O{3u, 3u, true}));  // all 3 accepted: nothing about depth 7
        CHECK(g.cell[7].tok == 1.0 && g.cell[7].n_tok == 0u && g.cell[7].last_tok == 0u);
        qwen4_dflash_gate_record(g, 7u, 7u, M::Deep, 10.0, one(O{3u, 1u, true}));  // rejected inside: exact (1 + 1)
        CHECK(near(g.cell[7].tok, 2.0) && g.cell[7].n_tok == 1u);
        const O mix[2] = {{3u, 3u, true}, {5u, 2u, true}};  // the first is censored: mean over the second only (1 + 2)
        qwen4_dflash_gate_record(g, 7u, 7u, M::Deep, 10.0, std::span<const O>(mix, 2u));
        CHECK(near(g.cell[7].tok, 2.0 + 0.2 * (3.0 - 2.0)) && g.cell[7].n_tok == 2u);
    }

    // ---- CENSOR (V2: candidates {3, 7}) ----
    {
        Qwen4DFlashGate g;
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 10.0, one(O{3u, 3u, true}));
        CHECK(near(g.cell[3].tok, 4.0) && g.cell[3].n_tok == 1u);                       // exact at depth 3
        CHECK(near(g.cell[7].p_sat, 1.0) && g.cell[7].n_tok == 1u);                     // exact at lo = 3: saturated
        CHECK(g.cell[7].n_gain == 0u && g.cell[7].gain == 0.0);                          // censored at hi = 7: no gain sample
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 10.0, one(O{2u, 2u, true}));         // censored below both depths
        CHECK(near(g.cell[3].tok, 4.0) && g.cell[3].n_tok == 1u);
        CHECK(near(g.cell[7].p_sat, 1.0) && g.cell[7].n_tok == 1u && g.cell[7].n_gain == 0u);
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 10.0, one(O{2u, 1u, true}));         // rejected inside: exact everywhere
        CHECK(near(g.cell[3].tok, 4.0 + 0.2 * (2.0 - 4.0)) && g.cell[3].n_tok == 2u);   // 1 + min(1, 2, 3) = 2
        CHECK(near(g.cell[7].p_sat, 1.0 + 0.2 * (0.0 - 1.0)) && g.cell[7].n_tok == 2u); // a = 1 < lo: not saturated
        CHECK(g.cell[7].n_gain == 0u);
        // a draft the DRAFTER cut short (not trimmed) keeps its pre-P18 meaning: exact, counts as "not saturated"
        qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 10.0, one(O{2u, 2u, false}));
        CHECK(near(g.cell[3].tok, 3.6 + 0.2 * (3.0 - 3.6)));
        CHECK(near(g.cell[7].p_sat, 0.8 + 0.2 * (0.0 - 0.8)) && g.cell[7].n_tok == 3u);

        Qwen4DFlashGate h;  // a depth-7 draft verified in full is exact at depth 7: gain = min(7, 7) - 3
        qwen4_dflash_gate_record(h, 7u, 7u, M::V2, 10.0, one(O{7u, 7u, true}));
        CHECK(near(h.cell[3].tok, 4.0) && near(h.cell[7].p_sat, 1.0) && near(h.cell[7].gain, 4.0) && h.cell[7].n_gain == 1u);
        Qwen4DFlashGate k5;  // depth 5 fully accepted: exact at 3, censored at 7
        qwen4_dflash_gate_record(k5, 7u, 7u, M::V2, 10.0, one(O{5u, 5u, true}));
        CHECK(near(k5.cell[3].tok, 4.0) && near(k5.cell[7].p_sat, 1.0) && k5.cell[7].n_gain == 0u);
        // two sequences, one censored at depth 3 (proposed 2 < 3) and one saturated: p_sat over the uncensored one only
        Qwen4DFlashGate m2;
        const O two[2] = {{2u, 2u, true}, {7u, 7u, true}};
        qwen4_dflash_gate_record(m2, 7u, 7u, M::V2, 10.0, std::span<const O>(two, 2u));
        CHECK(near(m2.cell[3].tok, 4.0));  // only the second is exact at depth 3
        CHECK(near(m2.cell[7].p_sat, 1.0) && near(m2.cell[7].gain, 4.0) && m2.cell[7].n_gain == 1u);
    }

    // ---- TRACE: constant true acceptance A = 5, random trim depths (always including the untrimmed depth 7) ----
    {
        Qwen4DFlashGate g;
        const uint32_t depths[4] = {2u, 3u, 5u, 7u};
        uint32_t       x = 7u;
        for (uint32_t i = 0u; i < 4000u; ++i) {
            x = x * 1664525u + 1013904223u;
            const uint32_t d = (i == 0u) ? 7u : depths[(x >> 16) & 3u];
            const O        o{d, d < 5u ? d : 5u, d < 7u};
            qwen4_dflash_gate_record(g, 7u, 7u, M::V2, 10.0, one(o));
            if (g.cell[3].n_tok > 0u) CHECK(g.cell[3].tok == 4.0);   // 1 + min(5, 3), exactly
            if (g.cell[7].n_tok > 0u) CHECK(g.cell[7].p_sat == 1.0); // a >= 3 every time
            if (g.cell[7].n_gain > 0u) CHECK(g.cell[7].gain == 2.0); // min(5, 7) - 3
        }
        CHECK(g.cell[3].n_tok > 0u && g.cell[7].n_gain > 0u);
    }
}

#else  // ===================== GPU SECTION (MAGNETO_P18W3_DFLASH_GPU_SECTION) =====================

// k_dflash_p2p_wait_flag with relax == 0 (per-poll acquire, pre-P18) and relax == 1 (relaxed polling + one acquire after the loop):
// single-GPU loopback of the epoch-flag protocol (same shape as test_p14_w3_p2p_loopback) -- payloads land, epochs stay in
// lockstep, no error bits -- plus a bounded-spin timeout: nothing ever posts the flag, so the kernel must give up after `spin_limit`
// polls, set the error bit (ctrl[2] & 1) and still advance ctrl[1] (the epoch counters stay in lockstep).
[[maybe_unused]] void test_p18_w3_p2p_wait_relax_gpu() {
    namespace kp = magneto::qwen4::k_dflash_p2p;
    std::printf("[p18-w3] k_dflash_p2p_wait_flag relax = 0 / 1 (single-GPU loopback + bounded-spin timeout)\n");
    void* const hs = gpu.st->native_handle();

    constexpr uint64_t kPay = 4096u;
    DeviceBuffer       recv;
    const Status       a1 = gpu.dev->alloc_finegrained(kp::kFlagBytes + kPay, &recv);
    if (!a1.ok()) {
        std::printf("  skip  fine-grained VRAM unavailable (%s)\n", a1.message.c_str());
        return;
    }
    constexpr uint64_t kSpin = 1u << 24;  // bounded: a protocol bug must not hang the GPU
    for (uint32_t relax = 0u; relax <= 1u; ++relax) {
        DeviceBuffer ctrl_p = dalloc(kp::kCtrlBytes), ctrl_c = dalloc(kp::kCtrlBytes);
        CHECK_OK(gpu.st->memset_async(recv.view(), 0u, kp::kFlagBytes + kPay));
        CHECK_OK(gpu.st->memset_async(ctrl_p.view(), 0u, kp::kCtrlBytes));
        CHECK_OK(gpu.st->memset_async(ctrl_c.view(), 0u, kp::kCtrlBytes));
        DeviceBuffer src = dalloc(kPay);
        CHECK_OK(gpu.st->memset_async(src.view(), 0x5Au, kPay));
        bool all_ok = true;
        for (uint32_t call = 1u; call <= 3u; ++call) {
            CHECK(kp::launch_dflash_p2p_push_bf16(hs, src.dev_ptr(), static_cast<uint8_t*>(recv.dev_ptr()) + kp::kFlagBytes, kPay,
                                                  recv.dev_ptr(), ctrl_p.dev_ptr()) == 0);
            CHECK(kp::launch_dflash_p2p_wait_flag(hs, recv.dev_ptr(), ctrl_c.dev_ptr(), kSpin, relax) == 0);
            sync();
            const auto cp = dl<uint64_t>(ctrl_p.view(), 3u);
            const auto cc = dl<uint64_t>(ctrl_c.view(), 3u);
            const auto fl = dl<uint64_t>(recv.view(0, 8u), 1u);
            const auto pl = dl<uint8_t>(recv.view(kp::kFlagBytes, kPay), static_cast<size_t>(kPay));
            bool       pay_ok = true;
            for (uint8_t b : pl) pay_ok = pay_ok && b == 0x5Au;
            const bool ep_ok = cp[0] == call && cc[1] == call && cp[2] == 0u && cc[2] == 0u && fl[0] == call;
            CHECK(pay_ok);
            CHECK(ep_ok);
            all_ok = all_ok && pay_ok && ep_ok;
        }
        // bounded-spin timeout: a fresh flag nobody posts
        DeviceBuffer never, ctrl_t = dalloc(kp::kCtrlBytes);
        const Status a2 = gpu.dev->alloc_finegrained(kp::kFlagBytes, &never);
        if (a2.ok()) {
            CHECK_OK(gpu.st->memset_async(never.view(), 0u, kp::kFlagBytes));
            CHECK_OK(gpu.st->memset_async(ctrl_t.view(), 0u, kp::kCtrlBytes));
            CHECK(kp::launch_dflash_p2p_wait_flag(hs, never.dev_ptr(), ctrl_t.dev_ptr(), 256u, relax) == 0);
            sync();
            const auto ct = dl<uint64_t>(ctrl_t.view(), 3u);
            const bool to_ok = (ct[2] & 1u) == 1u && ct[1] == 1u;
            CHECK(to_ok);
            all_ok = all_ok && to_ok;
        }
        std::printf("  %s  relax=%u: 3 loopback calls (payload, epochs) + bounded-spin timeout\n", all_ok ? "ok  " : "FAIL", relax);
    }
}

#endif  // MAGNETO_P18W3_DFLASH_GPU_SECTION
