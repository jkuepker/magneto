// models/qwen4/tests/test_p15_w3_cpu.inc -- [p15-w3] adaptive DFlash2 prompt-lookup bypass (CPU, no /dev/kfd).
//
// NOT a standalone TU and it #includes nothing. It uses only what `test_qwen4_cpu.cpp` already provides at file scope:
// CHECK, `using namespace magneto::qwen4`, "../src/qwen4_dflash.hpp" (qwen4_pl6_lookup, qwen4_pl4_lookup,
// qwen4_pl_bypass_parse_mode, Qwen4PlHyst, qwen4_pl_hyst_try / _record), "qwen4/constants.hpp" (kEosTokenIds,
// kTokImEnd, kTokEndOfText), <array>, <span>, <vector>. Wire it up in `test_qwen4_cpu.cpp`:
//
//     #include "test_p15_w3_cpu.inc"     // file scope, after the existing `test_dflash_pl4_lookup_12_4`
//     ...
//     test_p15_w3_pl_bypass();           // in main(), next to the other DFlash2 CPU tests
//
// Asserts:
//   MODE. `MAGNETO_Q4_DFLASH_PL_BYPASS` parsing: "0" off, "1" legacy 4-gram, "2" / unset / empty / anything else ->
//         adaptive (default 2); names.
//   HIT.  6-gram hits: proposal = the real continuation of the MOST RECENT occurrence, capped at
//         min(max_k, match_len, available, kMaxDraftTokens); `match_end` / `match_len` (backwards extension, capped at
//         kQ4PlMaxMatchLen); a unique occurrence; an overlapping run.
//   MISS. 5-gram-only matches (the legacy 4-gram lookup DOES hit them), bigram-prefilter false positives, the suffix
//         alone, short histories (< 7 tokens), max_k == 0, out == nullptr, window bound, stop tokens inside the suffix,
//         the continuation cut before a stop token (0 left => miss), match_len never extends across a stop token.
//   HYST. Cooldown: accepted >= 2 => never cools; accepted < 2 => exactly kQ4PlCooldownSteps skipped opportunities,
//         then the lookup is tried again; a second bad bypass re-arms the full cooldown; constexpr-evaluable.
//   OUTCOME. `qwen4_pl_lookup_outcome`: the lookup's acceptance is exact when derivable from a hybrid-merged / truncated
//         verified draft and "unknown" (no cooldown) when the lookup's next token was never verified.

[[maybe_unused]] static void test_p15_w3_pl_bypass() {
    std::printf("[p15-w3] adaptive prompt-lookup bypass: 6-gram lookup + per-slot cooldown\n");
    using V = std::vector<int32_t>;
    const std::span<const int32_t>       stops(kEosTokenIds.data(), kEosTokenIds.size());
    std::array<int32_t, kMaxDraftTokens> out{};
    Qwen4PlMatch                         mr{};
    const auto run = [&](const V& h, uint32_t k, size_t window = 0u, bool with_stops = true) {
        out.fill(-7);
        mr = qwen4_pl6_lookup(std::span<const int32_t>(h.data(), h.size()), k,
                              with_stops ? stops : std::span<const int32_t>(), out.data(), window);
        CHECK(mr.n <= k && mr.n <= kMaxDraftTokens);
        CHECK(mr.n == 0u || mr.match_len >= kQ4PlMinMatch);
        CHECK(mr.n <= mr.match_len);
        CHECK(mr.match_len <= kQ4PlMaxMatchLen);
        for (uint32_t i = mr.n; i < kMaxDraftTokens; ++i) CHECK(out[i] == -7);  // nothing written past the count
        return V(out.begin(), out.begin() + mr.n);
    };
    const auto run4 = [&](const V& h, uint32_t k) {
        std::array<int32_t, kMaxDraftTokens> o4{};
        const uint32_t n = qwen4_pl4_lookup(std::span<const int32_t>(h.data(), h.size()), k, stops, o4.data());
        return V(o4.begin(), o4.begin() + n);
    };

    // ---- MODE ----
    CHECK(qwen4_pl_bypass_parse_mode("0") == Qwen4PlBypassMode::Off);
    CHECK(qwen4_pl_bypass_parse_mode("1") == Qwen4PlBypassMode::Legacy4);
    CHECK(qwen4_pl_bypass_parse_mode("2") == Qwen4PlBypassMode::Adaptive6);
    CHECK(qwen4_pl_bypass_parse_mode(nullptr) == Qwen4PlBypassMode::Adaptive6);  // default
    CHECK(qwen4_pl_bypass_parse_mode("") == Qwen4PlBypassMode::Adaptive6);
    CHECK(qwen4_pl_bypass_parse_mode("10") == Qwen4PlBypassMode::Adaptive6);
    CHECK(qwen4_pl_bypass_parse_mode("on") == Qwen4PlBypassMode::Adaptive6);
    static_assert(qwen4_pl_bypass_parse_mode("0") == Qwen4PlBypassMode::Off);
    static_assert(qwen4_pl_bypass_parse_mode(nullptr) == Qwen4PlBypassMode::Adaptive6);
    CHECK(std::string(qwen4_pl_bypass_mode_name(Qwen4PlBypassMode::Off)) == "off");
    CHECK(std::string(qwen4_pl_bypass_mode_name(Qwen4PlBypassMode::Legacy4)) == "legacy4");
    CHECK(std::string(qwen4_pl_bypass_mode_name(Qwen4PlBypassMode::Adaptive6)) == "adaptive6");

    // ---- HIT ----
    {   // exactly 6 matched tokens (index 0 is a different token): draft capped at match_len = 6
        const V h = {99, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 28, 77, 10, 11, 12, 13, 14, 15};
        CHECK(run(h, 7u) == (V{20, 21, 22, 23, 24, 25}));
        CHECK(mr.match_end == 6u && mr.match_len == 6u);
        CHECK(run(h, 3u) == (V{20, 21, 22}));   // max_k (the engine's min(spec_k_, budget)) caps first
        CHECK(run(h, 1u) == (V{20}));
    }
    {   // longer common suffix: match_len 9 lets the full k = 8 through
        const V h = {5, 6, 7, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 5, 6, 7, 10, 11, 12, 13, 14, 15};
        CHECK(run(h, 8u) == (V{20, 21, 22, 23, 24, 25, 26, 27}));
        CHECK(mr.match_end == 8u && mr.match_len == 9u);
        CHECK(run(h, 16u).size() == 9u);           // still capped by match_len (9), not by the 19 available tokens
    }
    {   // the most recent occurrence decides (earlier one has a longer match but is older)
        const V h = {1, 2, 3, 4, 5, 6, 50, 51, 52, 53, 54, 55, 56, 57, 1, 2, 3, 4, 5, 6, 60, 61, 62, 63, 64, 65, 66,
                     1, 2, 3, 4, 5, 6};
        CHECK(run(h, 7u) == (V{60, 61, 62, 63, 64, 65}));
        CHECK(mr.match_end == 19u);
    }
    {   // overlapping run: only the one real continuation token
        const V h = {8, 8, 8, 8, 8, 8, 8};
        CHECK(run(h, 7u) == (V{8}));
        CHECK(mr.match_end == 5u && mr.match_len == 6u);
    }
    {   // match_len extension is capped at kQ4PlMaxMatchLen; draft capped at kMaxDraftTokens
        V h;
        for (int32_t i = 0; i < 100; ++i) h.push_back(1000 + i);
        for (int32_t i = 0; i < 100; ++i) h.push_back(1000 + i);
        const V got = run(h, 1000u);
        CHECK(got.size() == kMaxDraftTokens);
        CHECK(mr.match_len == kQ4PlMaxMatchLen);
        CHECK(mr.match_end == 99u);
        for (size_t i = 0; i < got.size(); ++i) CHECK(got[i] == 1000 + int32_t(i));  // h[100 + i]
    }

    // ---- MISS ----
    {   // only the last 5 tokens repeat: legacy 4-gram hits, adaptive 6-gram does not
        const V h = {90, 11, 12, 13, 14, 15, 20, 21, 22, 80, 11, 12, 13, 14, 15};
        CHECK(run(h, 7u).empty());
        CHECK(mr.match_len == 0u);
        CHECK(run4(h, 7u) == (V{20, 21, 22, 80, 11, 12, 13}));
    }
    CHECK(run(V{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 7u).empty());                     // no repetition
    CHECK(run(V{9, 2, 3, 4, 5, 6, 40, 41, 1, 2, 3, 4, 5, 6}, 7u).empty());        // 5-gram (first token differs)
    CHECK(run(V{1, 2, 3, 9, 5, 6, 40, 1, 2, 3, 4, 5, 6}, 7u).empty());            // prefilter hit, confirm fails
    CHECK(run(V{1, 2, 3, 4, 5, 6}, 7u).empty());                                  // the suffix alone (N < 7)
    CHECK(run(V{}, 7u).empty());
    CHECK(run(V{1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6}, 0u).empty());                // max_k == 0
    {
        const V h = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
        CHECK(qwen4_pl6_lookup(std::span<const int32_t>(h.data(), h.size()), 7u, stops, nullptr).n == 0u);
        CHECK(run(h, 7u) == (V{1, 2, 3, 4, 5, 6}));                                // sanity: hits with a buffer
        CHECK(mr.match_end == 5u);
    }
    {   // window: the occurrence ends 12 tokens before the anchor
        V h = {1, 2, 3, 4, 5, 6};
        for (int32_t i = 0; i < 6; ++i) h.push_back(200 + i);
        for (int32_t i = 1; i <= 6; ++i) h.push_back(i);
        // N = 18, occurrence end e = 5: reachable iff e >= N - 1 - window <=> window >= 12
        CHECK(run(h, 7u, 12u).size() == 6u);
        CHECK(run(h, 7u, 11u).empty());
        CHECK(run(h, 7u, 0u).size() == 6u);                                        // 0 = unlimited
    }
    {   // a stop token inside the 6-token suffix never matches
        const V h = {1, 2, kTokImEnd, 4, 5, 6, 30, 31, 1, 2, kTokImEnd, 4, 5, 6};
        CHECK(run(h, 7u).empty());
        CHECK(run(h, 7u, 0u, /*with_stops=*/false) == (V{30, 31, 1, 2, kTokImEnd, 4}));  // without stops it would
    }
    {   // continuation cut before the stop token; 0 left => miss
        const V h1 = {1, 2, 3, 4, 5, 6, 30, kTokEndOfText, 9, 1, 2, 3, 4, 5, 6};
        CHECK(run(h1, 7u) == (V{30}));
        const V h2 = {1, 2, 3, 4, 5, 6, kTokImEnd, 9, 1, 2, 3, 4, 5, 6};
        CHECK(run(h2, 7u).empty());
        CHECK(mr.match_len >= kQ4PlMinMatch);                                      // matched, but nothing to propose
    }
    {   // match_len never extends backwards across a stop token
        const V h = {7, kTokImEnd, 1, 2, 3, 4, 5, 6, 40, 41, 42, 43, 44, 45, 46, 7, kTokImEnd, 1, 2, 3, 4, 5, 6};
        CHECK(run(h, 16u).size() == 6u);
        CHECK(mr.match_len == 6u && mr.match_end == 7u);
    }

    // ---- HYST ----
    {
        Qwen4PlHyst h{};
        for (int i = 0; i < 10; ++i) {  // good bypasses never cool down
            CHECK(qwen4_pl_hyst_try(h));
            qwen4_pl_hyst_record(h, kQ4PlMinAccept + uint32_t(i % 3));
        }
        CHECK(h.cool == 0u);
        CHECK(qwen4_pl_hyst_try(h));
        qwen4_pl_hyst_record(h, 1u);  // bad bypass (< 2 accepted)
        CHECK(h.cool == kQ4PlCooldownSteps);
        for (uint32_t i = 0; i < kQ4PlCooldownSteps; ++i) CHECK(!qwen4_pl_hyst_try(h));  // exactly 4 skipped
        CHECK(h.cool == 0u);
        CHECK(qwen4_pl_hyst_try(h));  // the 5th opportunity tries the lookup again
        qwen4_pl_hyst_record(h, 0u);  // bad again -> re-armed in full
        CHECK(h.cool == kQ4PlCooldownSteps);
        CHECK(!qwen4_pl_hyst_try(h));
        CHECK(!qwen4_pl_hyst_try(h));
        CHECK(h.cool == kQ4PlCooldownSteps - 2u);
        CHECK(qwen4_pl_hyst_try(h) == false && qwen4_pl_hyst_try(h) == false);
        CHECK(qwen4_pl_hyst_try(h));
    }
    static_assert([] {
        Qwen4PlHyst h{};
        qwen4_pl_hyst_record(h, 1u);
        uint32_t skipped = 0u;
        while (!qwen4_pl_hyst_try(h)) ++skipped;
        return skipped == kQ4PlCooldownSteps && h.cool == 0u;
    }());
    static_assert(kQ4PlMinMatch == 6u && kQ4PlMinAccept == 2u && kQ4PlCooldownSteps == 4u);

    // ---- OUTCOME: lookup acceptance derived from a (possibly hybrid-merged / truncated) verified draft ----
    {
        uint32_t acc = 999u;
        // verified draft == lookup draft (pl_ok = m = pl_n = 6)
        CHECK(qwen4_pl_lookup_outcome(6u, 6u, 0u, &acc) && acc == 0u);  // first token rejected
        CHECK(qwen4_pl_lookup_outcome(6u, 6u, 1u, &acc) && acc == 1u);
        CHECK(qwen4_pl_lookup_outcome(6u, 6u, 6u, &acc) && acc == 6u);  // fully accepted
        // suffix merge kept token 0 then diverged (pl_ok = 1): target accepted the suffix token -> lookup fails at 1
        acc = 999u;
        CHECK(qwen4_pl_lookup_outcome(6u, 1u, 3u, &acc) && acc == 1u);
        // ... target rejected the suffix token at 1: the lookup's token 1 was never verified -> unknown
        acc = 999u;
        CHECK(!qwen4_pl_lookup_outcome(6u, 1u, 1u, &acc) && acc == 999u);
        // verify budget truncated the lookup draft to 1 token, which was accepted: unknown beyond it
        CHECK(!qwen4_pl_lookup_outcome(6u, 1u, 1u, &acc));
        // lookup draft fully contained in a longer verified draft, all accepted: exactly pl_n
        CHECK(qwen4_pl_lookup_outcome(3u, 3u, 3u, &acc) && acc == 3u);
        CHECK(qwen4_pl_lookup_outcome(3u, 3u, 5u, &acc) && acc == 3u);
        // rejection inside the shared prefix
        CHECK(qwen4_pl_lookup_outcome(6u, 4u, 2u, &acc) && acc == 2u);
        static_assert([] {
            uint32_t x = 0u;
            return qwen4_pl_lookup_outcome(6u, 2u, 0u, &x) && x == 0u;
        }());
    }
    {   // PL_BYPASS env default is Off; 1 / 2 opt in
        CHECK(qwen4_pl_bypass_env_mode(nullptr) == Qwen4PlBypassMode::Off);
        CHECK(qwen4_pl_bypass_env_mode("") == Qwen4PlBypassMode::Off);
        CHECK(qwen4_pl_bypass_env_mode("0") == Qwen4PlBypassMode::Off);
        CHECK(qwen4_pl_bypass_env_mode("1") == Qwen4PlBypassMode::Legacy4);
        CHECK(qwen4_pl_bypass_env_mode("2") == Qwen4PlBypassMode::Adaptive6);
    }
    {   // ADAPTIVE_CUT=2 (v2) A/B table; v1 untouched
        CHECK(qwen4_dflash_adaptive_cut_v2(3u, 0.0) == 0.0f);
        CHECK(qwen4_dflash_adaptive_cut_v2(8u, 0.5) == 0.0f);   // exp 4.0
        CHECK(qwen4_dflash_adaptive_cut_v2(8u, 0.3) == 0.25f);  // exp 2.4
        CHECK(qwen4_dflash_adaptive_cut_v2(8u, 0.1) == 0.40f);  // exp 0.8
        CHECK(qwen4_dflash_adaptive_cut(8u, 0.1) == 0.30f);
    }
}
