// models/qwen4/tests/test_p29_spec_policy.inc -- [P29] DFlash2 speculation policy: B == 1 Deep gate tuning (MAGNETO_Q4_DF_GATE_P29), per-slot
// adaptive cut (MAGNETO_Q4_DF_ADAPT_CUT_P29), guarded copy hybrid + cooldown + 6-gram Whole copy (MAGNETO_Q4_DF_COPY_HYB_P29) and the
// proposal pipeline (MAGNETO_Q4_DF_PIPE_P29). Helpers: qwen4_dflash.hpp ("[P29]" sections) and qwen4_verify_util.hpp ("[P29]").
//
// CPU ONLY (no /dev/kfd, no HIP). Not a standalone TU and it #includes nothing: it uses what `test_qwen4_cpu.cpp` already provides at
// file scope: CHECK, g_fail, `using namespace magneto` / `magneto::qwen4`, "../src/qwen4_dflash.hpp", "../src/qwen4_mtp.hpp"
// (`qwen4_dflash_adaptive_cut`), "../src/qwen4_verify_util.hpp" (everything [P28] / [P29]), <algorithm>, <array>, <cmath>, <cstdint>,
// <cstdio>, <cstdlib>, <span>, <vector>.
//
// Wiring (coordinator, models/qwen4/tests/test_qwen4_cpu.cpp, 2 lines):
//
//     #include "test_p29_spec_policy.inc"      // file scope, right after `#include "test_p28_copy_hyb.inc"`
//     CHECK(qwen4_p29_spec_policy_test());      // in main(), right after `CHECK(qwen4_p28_copy_hyb_test());`
//
// Asserts:
//   KNOBS.  `qwen4_p29_parse_mode` ("0" / "1" / "2" => itself, everything else => 1), the four test overrides (-1 = env / default, 0 / 1 / 2
//           pass through, > 2 and < -1 are "unset"), getters == parser(getenv) when unset; every override is reset to -1 at the end.
//   GATE.   gate_p29 applies only for B == 1 + Deep; off_lose_streak 4 vs 12 (helper + a driven gate: parks at exactly 4 / 12 losing
//           evaluations); refresh 256 x 2 (cold plain, or P29 off) vs 2048 x 1 (t_dec measured) via the helper AND a driven winning gate
//           (deep run length before the first plain refresh step, and its length); the 3-argument `choose` == `p29 = false` == `p29 = true`
//           outside Deep over random streams (V2 / Deep / Always); `on_new_request` unparks a parked gate (next `choose` drafts),
//           resets the transient state, preserves every `cell[d]` + `step`, and the gate parks again only after a FRESH streak of 12.
//   CUT.    `qwen4_dflash_adaptive_cut_p29` modes 0 / 1 == `qwen4_dflash_adaptive_cut` (random + boundary sweep), mode 2 thresholds 2.6 /
//           1.6 (exact boundaries via nextafter), k <= 3 never cuts, monotone in ema / values on the grid; `Qwen4P29SlotAcc` EMA +
//           `qwen4_p29_adapt_ema` selection.
//   COPY.   generic copy lookup: min_match 8 == the P28 lookup, min_match 6 == brute force; mode 0 == `qwen4_p28_agree_copy_merge` bit for
//           bit (random sweep, any cooling / tail_match_len / c6); guarded Tail (cap 11 unless tail_match_len >= 12, never clips d);
//           `Qwen4P29CopyCool` trigger / non-trigger table + exactly 4 cooled merges; cooled Whole / Tail windows <= 7 rows (<= 7-row
//           Whole stays, no shrink of a longer d, Hold never triggers); mode 2 6-gram Whole (two-token agreement, nc6 > nd, 8-gram wins);
//           toy file-edit decode loop (spec=off == P29 for every mode with every P29 path exercised and every window invariant held).
//   PIPE.   `qwen4_p29_early_ingest` / `qwen4_p29_prefetch_eligible` truth tables (exhaustive), `Qwen4P29PrefetchTicket` lifecycle
//           (arm / matches on every single field / NaN / take consumes / clear / invalidate_slot).
// Not covered here (needs the real drafter + target on tatooine): end-to-end spec=off == spec=dflash parity with the knobs 0 / 1 / 2, the
// prefetch's `propose_enqueue` ordering against `deliver()`, localeval / BetterBench tok/s A/B.

namespace p29_spec_policy_detail {

constexpr uint32_t kV = kVocabReal;  // 248320: kEosTokenIds are in vocab

inline std::span<const int32_t> stops() noexcept { return std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()); }

struct Rng {
    uint64_t s;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) noexcept { return n == 0u ? 0u : uint32_t(next() % n); }
    double   unit() noexcept { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

inline bool is_stop(int32_t t) noexcept { return t == kTokImEnd || t == kTokEndOfText; }

// ---- gate drivers -------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kGateM = 7;  // the deep depth of every driven gate (Deep mode => one candidate)

// One B == 1 Deep-mode group step: choose -> (simulated) run -> record. `ms_deep` / `ms_plain` = the step times, `acc` = drafts accepted.
inline uint32_t gstep(Qwen4DFlashGate& g, bool p29, double ms_deep, double ms_plain, uint32_t acc) {
    const uint32_t m = qwen4_dflash_gate_choose(g, kGateM, Qwen4DFlashGateMode::Deep, p29);
    const Qwen4DFlashGateObs o(m, std::min(acc, m));
    qwen4_dflash_gate_record(g, m, kGateM, Qwen4DFlashGateMode::Deep, m == 0u ? ms_plain : ms_deep,
                             std::span<const Qwen4DFlashGateObs>(&o, m == 0u ? 0u : 1u));
    return m;
}
// Losing steps (drafting slower than plain decode and accepting nothing) until the gate parks: the first plain step after exploration
// with a non-zero gated-off counter. Returns the losing streak at that moment (0 = never parked within 400 steps).
inline uint32_t run_until_parked(Qwen4DFlashGate& g, bool p29) {
    for (uint32_t i = 0u; i < 400u; ++i) {
        const uint32_t m = gstep(g, p29, 20.0, 10.0, 0u);
        if (m == 0u && g.off_steps > 0u && g.cell[0].n_ms >= 2u) return g.lose_streak;
    }
    return 0u;
}
// Winning steps (drafting 2x faster than plain, everything accepted); explores first. Returns {deep steps before the first plain refresh
// step, plain steps of that refresh}.
inline std::pair<uint32_t, uint32_t> run_refresh_cycle(Qwen4DFlashGate& g, bool p29) {
    for (uint32_t i = 0u; i < 64u && qwen4_dflash_gate_exploring(g, kGateM, Qwen4DFlashGateMode::Deep); ++i) gstep(g, p29, 10.0, 20.0, kGateM);
    uint32_t deep_run = 0u, plain_run = 0u;
    for (uint32_t i = 0u; i < 5000u; ++i) {
        const uint32_t m = gstep(g, p29, 10.0, 20.0, kGateM);
        if (m != 0u) {
            if (plain_run > 0u) break;
            ++deep_run;
        } else {
            ++plain_run;
        }
    }
    return {deep_run, plain_run};
}
inline bool cell_eq(const Qwen4DFlashGateCell& a, const Qwen4DFlashGateCell& b) {
    return a.ms == b.ms && a.tok == b.tok && a.p_sat == b.p_sat && a.gain == b.gain && a.n_ms == b.n_ms && a.n_tok == b.n_tok &&
           a.n_gain == b.n_gain && a.raw == b.raw && a.last_run == b.last_run && a.last_tok == b.last_tok && a.last_gain == b.last_gain;
}
inline bool cells_eq(const Qwen4DFlashGate& a, const Qwen4DFlashGate& b) {
    for (uint32_t i = 0u; i <= kQ4DfGateMaxM; ++i) {
        if (!cell_eq(a.cell[i], b.cell[i])) return false;
    }
    return true;
}
inline bool gate_eq(const Qwen4DFlashGate& a, const Qwen4DFlashGate& b) {
    return cells_eq(a, b) && a.step == b.step && a.last_up == b.last_up && a.up_probes == b.up_probes && a.stale_probes == b.stale_probes &&
           a.up_cool == b.up_cool && a.up_left == b.up_left && a.up_m == b.up_m && a.sat_run == b.sat_run && a.prev_best == b.prev_best &&
           a.off_steps == b.off_steps && a.on_steps == b.on_steps && a.probe_left == b.probe_left && a.refresh_left == b.refresh_left &&
           a.lose_streak == b.lose_streak && a.off_every == b.off_every;
}

// ---- brute-force copy lookup with a configurable minimum match (generalises the P28 reference) --------------------------------------------
struct RefCopy {
    bool                 found = false;
    uint32_t             e     = 0;
    std::vector<int32_t> ids;
};
inline RefCopy ref_lookup(const std::vector<int32_t>& hist, const std::vector<int32_t>& tail, uint32_t cap, uint32_t vocab, size_t window,
                          size_t G) {
    RefCopy r;
    std::vector<int32_t> v(hist);
    v.insert(v.end(), tail.begin(), tail.end());
    const size_t N0 = hist.size(), N = v.size();
    if (cap == 0u || vocab == 0u || N0 < G + 1u) return r;
    for (size_t i = N - G; i < N; ++i) {
        if (is_stop(v[i])) return r;
    }
    size_t e_min = G - 1u;
    if (window != 0u && N0 > window + 1u) e_min = std::max<size_t>(G - 1u, N0 - 1u - window);
    for (size_t e = N0 - 2u + 1u; e-- > e_min;) {
        bool eq = true;
        for (size_t j = 0u; j < G && eq; ++j) eq = hist[e - j] == v[N - 1u - j];
        if (!eq) continue;
        r.found          = true;
        r.e              = uint32_t(e);
        const size_t lim = std::min<size_t>(std::min<uint32_t>(cap, 15u), N0 - 1u - e);
        for (size_t w = 0u; w < lim; ++w) {
            const int32_t t = hist[e + 1u + w];
            if (is_stop(t) || t < 0 || uint32_t(t) >= vocab) break;
            r.ids.push_back(t);
        }
        return r;
    }
    return r;
}
inline Qwen4P28Copy look(const std::vector<int32_t>& hist, const std::vector<int32_t>& tail, uint32_t cap, size_t window,
                         std::array<int32_t, kMaxDraftTokens>& out, size_t min_match, uint32_t vocab = kV) {
    return qwen4_p29_copy_lookup(std::span<const int32_t>(hist.data(), hist.size()), std::span<const int32_t>(tail.data(), tail.size()), cap,
                                 vocab, stops(), window, out.data(), min_match);
}
inline void filler(std::vector<int32_t>& h, size_t n, int32_t& next_unique) {
    for (size_t i = 0u; i < n; ++i) h.push_back(next_unique++);
}

inline bool merge_eq_p28(const Qwen4P29Merge& a, const Qwen4P28Merge& b) {
    if (a.count != b.count || a.tail_from != b.tail_from || a.kind != b.kind) return false;
    for (uint32_t i = 0u; i < a.count; ++i) {
        if (a.ids[i] != b.ids[i]) return false;
    }
    return true;
}

// ---- toy file-edit decode loop (PARITY; same target model as the P28 test, own copy so this file stands alone) ---------------------------
struct Toy {
    std::vector<int32_t> prompt;
    uint64_t             seed     = 0;
    uint32_t             alpha    = 64;
    uint32_t             edit_pct = 4;
    int32_t next(const std::vector<int32_t>& ctx) const {
        const size_t n = ctx.size();
        uint64_t     h = seed ^ (uint64_t(n) * 0x9E3779B97F4A7C15ull);
        for (size_t j = 0u; j < 3u && j < n; ++j) h = (h ^ uint64_t(uint32_t(ctx[n - 1u - j]))) * 0x100000001B3ull;
        h ^= h >> 29;
        const size_t P = prompt.size();
        if (h % 100u >= edit_pct) {
            for (size_t s = 0u; s <= 8u && n >= 8u + s; ++s) {
                for (size_t e = P - 1u - s; e-- > 7u;) {  // continuation prompt[e + 1 + s] must exist
                    bool eq = true;
                    for (size_t j = 0u; j < 8u && eq; ++j) eq = prompt[e - j] == ctx[n - 1u - s - j];
                    if (eq) return prompt[e + 1u + s];
                }
            }
        }
        return int32_t((h >> 7) % alpha);
    }
};

struct SimStats {
    uint32_t steps = 0, whole = 0, whole6 = 0, tail = 0, tail_long = 0, tail_capped = 0, cooled_steps = 0, cooled_windows = 0, triggers = 0;
};

// spec=off vs the P29 loop in `mode` for `gen` tokens: true iff the streams are identical and every window invariant held.
inline bool run_sim(int mode, uint64_t seed, uint32_t gen, SimStats& st) {
    Rng rng{seed * 7919u + 13u};
    Toy toy;
    toy.seed     = seed;
    toy.alpha    = 48u + rng.below(64u);
    toy.edit_pct = 1u + uint32_t(seed % 6u);
    const uint32_t file_len = 120u + rng.below(200u);
    for (uint32_t i = 0u; i < file_len; ++i) toy.prompt.push_back(int32_t(rng.below(toy.alpha)));
    for (uint32_t i = 0u; i < 6u; ++i) toy.prompt.push_back(int32_t(500u + i));
    for (uint32_t i = 0u; i < 8u; ++i) toy.prompt.push_back(toy.prompt[i]);

    std::vector<int32_t> plain = toy.prompt;
    for (uint32_t g = 0u; g < gen; ++g) plain.push_back(toy.next(plain));

    std::vector<int32_t> ctx = toy.prompt;
    ctx.push_back(toy.next(ctx));
    Qwen4P29CopyCool cool{};
    bool             ok     = true;
    const size_t     window = (seed % 3u == 0u) ? size_t{64} : kQ4P28DefWindow;
    while (ctx.size() < toy.prompt.size() + gen) {
        ++st.steps;
        const uint32_t remain = uint32_t(toy.prompt.size() + gen - ctx.size());
        static constexpr uint32_t kCaps[6] = {15u, 15u, 15u, 9u, 7u, 3u};
        const uint32_t cap = std::min<uint32_t>(kCaps[rng.below(6u)], remain);
        static constexpr uint32_t kRamp[4] = {3u, 7u, 15u, 0u};
        const uint32_t k = std::min<uint32_t>(kRamp[rng.below(4u)], cap);
        std::array<int32_t, kMaxDraftTokens> draft{};
        uint32_t                             K    = 0u;
        Qwen4P28Kind                         kind = Qwen4P28Kind::None;
        const bool                           cooling = mode >= 1 && cool.is_cooling();
        if (cap > 0u && k > 0u) {
            std::vector<int32_t> tmp = ctx;
            std::vector<int32_t> d;
            const uint32_t       nd = rng.below(k + 1u);
            for (uint32_t i = 0u; i < nd; ++i) {
                const int32_t t = rng.below(10u) < 7u ? toy.next(tmp) : int32_t(rng.below(toy.alpha));
                d.push_back(t);
                tmp.push_back(t);
            }
            std::array<int32_t, kMaxDraftTokens> c{}, c6{}, t{};
            const uint32_t nc  = look(ctx, {}, cap, window, c, kQ4P28MinMatch).n;
            const bool     ag8 = qwen4_p28_copy_agrees(d.data(), uint32_t(d.size()), c.data(), nc);
            uint32_t       nc6 = 0u;
            if (qwen4_p29_six_gram_wanted(mode, ag8, uint32_t(d.size()))) nc6 = look(ctx, {}, cap, window, c6, kQ4P29MinMatch6).n;
            uint32_t tml = 0u, nt = 0u;
            if (!ag8) {
                const uint32_t tcap = qwen4_p29_tail_lookup_cap(mode, cooling, uint32_t(d.size()), cap);
                if (tcap > 0u) {
                    const Qwen4P28Copy tc = look(ctx, d, tcap, window, t, kQ4P28MinMatch);
                    nt                    = tc.n;
                    tml                   = tc.match_len;
                }
            }
            const Qwen4P29Merge mg = qwen4_p29_copy_merge(mode, cooling, d.data(), uint32_t(d.size()), c.data(), nc, t.data(), nt, tml,
                                                          c6.data(), nc6, cap);
            K    = mg.count;
            kind = mg.kind;
            for (uint32_t i = 0u; i < K; ++i) draft[i] = mg.ids[i];
            // ---- window invariants ----
            ok = ok && K <= std::min<uint32_t>(15u, cap);
            for (uint32_t i = 0u; i < K; ++i) ok = ok && draft[i] >= 0 && uint32_t(draft[i]) < kV && !is_stop(draft[i]);
            if (kind == Qwen4P28Kind::None) {
                ok = ok && K == std::min<uint32_t>(uint32_t(d.size()), cap);
                for (uint32_t i = 0u; i < K; ++i) ok = ok && draft[i] == d[i];
            }
            if (kind == Qwen4P28Kind::Tail) {
                ++st.tail;
                ok = ok && mg.tail_from == d.size() && K > mg.tail_from;
                for (uint32_t i = 0u; i < mg.tail_from; ++i) ok = ok && draft[i] == d[i];
                if (mode >= 1 && K > kQ4P29TailCap) {
                    ++st.tail_long;
                    ok = ok && tml >= kQ4P29TailLongMatch;  // > 11 total rows only for a long tail match
                }
                st.tail_capped += mg.tail_capped ? 1u : 0u;
            }
            if (kind == Qwen4P28Kind::Whole) {
                ++st.whole;
                st.whole6 += mg.six_gram ? 1u : 0u;
                ok = ok && (mode >= 2 || !mg.six_gram);
            }
            if (cooling && (kind == Qwen4P28Kind::Whole || kind == Qwen4P28Kind::Tail)) {
                ok = ok && K <= kQ4P29CoolRows;  // a cooled window never exceeds 7 rows
                ++st.cooled_windows;
            }
            if (mode >= 1 && cooling) ++st.cooled_steps;
            if (mode == 0) ok = ok && !mg.six_gram && !mg.tail_capped && !mg.cool_capped;
        }
        std::vector<int32_t> v = ctx;
        uint32_t             a = 0u;
        while (a < K && draft[a] == toy.next(v)) v.push_back(draft[a++]);
        v.push_back(toy.next(v));
        if (mode >= 1) {
            const uint32_t before = cool.left;
            cool.observe(K > 0u ? kind : Qwen4P28Kind::None, K, a);
            if (cool.left == kQ4P29CoolSteps) ++st.triggers;
            ok = ok && (cool.left == kQ4P29CoolSteps || cool.left == (before > 0u ? before - 1u : 0u));
        }
        ctx.swap(v);
    }
    ctx.resize(toy.prompt.size() + gen);
    return ok && ctx == plain;
}

}  // namespace p29_spec_policy_detail

[[maybe_unused]] static bool qwen4_p29_spec_policy_test() {
    namespace pd    = p29_spec_policy_detail;
    const int fail0 = g_fail;
    std::printf("[p29] spec policy: gate / adaptive cut / copy hybrid / pipeline (CPU)\n");

    // ---- KNOBS ---------------------------------------------------------------------------------------------------------------
    static_assert(qwen4_p29_parse_mode(nullptr) == 1 && qwen4_p29_parse_mode("") == 1);
    static_assert(qwen4_p29_parse_mode("0") == 0 && qwen4_p29_parse_mode("1") == 1 && qwen4_p29_parse_mode("2") == 2);
    static_assert(qwen4_p29_parse_mode("3") == 1 && qwen4_p29_parse_mode("9") == 1 && qwen4_p29_parse_mode("-1") == 1);
    static_assert(qwen4_p29_parse_mode("01") == 1 && qwen4_p29_parse_mode("00") == 1 && qwen4_p29_parse_mode("20") == 1);
    static_assert(qwen4_p29_parse_mode("on") == 1 && qwen4_p29_parse_mode(" 0") == 1 && qwen4_p29_parse_mode("2x") == 1);
    static_assert(detail_p29::norm_mode_override(-1) == -1 && detail_p29::norm_mode_override(-9) == -1 &&
                  detail_p29::norm_mode_override(0) == 0 && detail_p29::norm_mode_override(1) == 1 &&
                  detail_p29::norm_mode_override(2) == 2 && detail_p29::norm_mode_override(3) == -1 &&
                  detail_p29::norm_mode_override(100) == -1);
    static_assert(kQ4DfGateP29OffLoseStreak == 12u && kQ4DfGateP29RefreshEvery == 2048u && kQ4DfGateP29RefreshLen == 1u);
    static_assert(kQ4DfGateOffLoseStreak == 4u && kQ4DfGateRefreshEvery == 256u && kQ4DfGateRefreshLen == 2u);  // the legacy values stay
    static_assert(kQ4P29TailCap == 11u && kQ4P29TailLongMatch == 12u && kQ4P29CoolRows == 7u && kQ4P29CoolSteps == 4u &&
                  kQ4P29MinMatch6 == 6u);

    struct KnobCase {
        const char* name;
        void (*set)(int);
        int (*get)();
        int def;
    };
    const KnobCase knobs[3] = {{"MAGNETO_Q4_DF_ADAPT_CUT_P29", qwen4_set_df_adapt_cut_p29_override_for_test, qwen4_df_adapt_cut_p29_mode, 0},
                               {"MAGNETO_Q4_DF_COPY_HYB_P29", qwen4_set_df_copy_hyb_p29_override_for_test, qwen4_df_copy_hyb_p29_mode, 2},
                               {"MAGNETO_Q4_DF_PIPE_P29", qwen4_set_df_pipe_p29_override_for_test, qwen4_df_pipe_p29_mode, 0}};
    for (const KnobCase& kc : knobs) {
        const int env_mode = qwen4_p29_parse_mode(std::getenv(kc.name), kc.def);
        kc.set(-1);
        CHECK(kc.get() == env_mode);  // unset override: env / default
        for (int m = 0; m <= 2; ++m) {
            kc.set(m);
            CHECK(kc.get() == m);
        }
        kc.set(2);
        kc.set(-1);  // reset restores the env / default
        CHECK(kc.get() == env_mode);
        kc.set(2);
        kc.set(3);  // out of range == unset (never a silent mode 3)
        CHECK(kc.get() == env_mode);
        kc.set(0);
        kc.set(-77);
        CHECK(kc.get() == env_mode);
        kc.set(1);
        kc.set(2147483647);
        CHECK(kc.get() == env_mode);
        kc.set(-1);
    }
    {
        const bool env_on = qwen4_p27_flag_on(std::getenv("MAGNETO_Q4_DF_GATE_P29"));
        qwen4_set_df_gate_p29_override_for_test(-1);
        CHECK(qwen4_df_gate_p29_enabled() == env_on);
        qwen4_set_df_gate_p29_override_for_test(0);
        CHECK(!qwen4_df_gate_p29_enabled());
        qwen4_set_df_gate_p29_override_for_test(1);
        CHECK(qwen4_df_gate_p29_enabled());
        qwen4_set_df_gate_p29_override_for_test(5);  // any non-zero => on (the P27 flag convention)
        CHECK(qwen4_df_gate_p29_enabled());
        qwen4_set_df_gate_p29_override_for_test(0);
        qwen4_set_df_gate_p29_override_for_test(-1);
        CHECK(qwen4_df_gate_p29_enabled() == env_on);
    }

    // ---- GATE: scope + helpers -------------------------------------------------------------------------------------------------
    {
        using M = Qwen4DFlashGateMode;
        for (const M mode : {M::V2, M::Legacy, M::Deep, M::Always}) {
            for (uint32_t B = 0u; B <= 4u; ++B) {
                for (const bool en : {false, true}) {
                    CHECK(qwen4_dflash_gate_p29_applies(en, B, mode) == (en && B == 1u && mode == M::Deep));
                }
            }
        }
        CHECK(qwen4_dflash_gate_off_lose_streak(false) == 4u && qwen4_dflash_gate_off_lose_streak(true) == 12u);
        Qwen4DFlashGate g{};
        CHECK(g.cell[0].n_ms == 0u);
        for (const bool p29 : {false, true}) {  // t_dec not measured yet: the cold-start plain calibration keeps the legacy refresh
            const Qwen4DFlashRefresh r = qwen4_dflash_gate_refresh(p29, g);
            CHECK(r.every == 256u && r.len == 2u);
        }
        g.cell[0].n_ms = kQ4DfGateColdPlain;  // exactly the threshold: measured
        CHECK(qwen4_dflash_gate_refresh(false, g).every == 256u && qwen4_dflash_gate_refresh(false, g).len == 2u);
        CHECK(qwen4_dflash_gate_refresh(true, g).every == 2048u && qwen4_dflash_gate_refresh(true, g).len == 1u);
        g.cell[0].n_ms = 99u;
        CHECK(qwen4_dflash_gate_refresh(true, g).every == 2048u && qwen4_dflash_gate_refresh(true, g).len == 1u);
        CHECK(qwen4_dflash_gate_refresh(false, g).every == 256u && qwen4_dflash_gate_refresh(false, g).len == 2u);
        static_assert(qwen4_dflash_gate_refresh(true, Qwen4DFlashGate{}).every == 256u);
    }

    // ---- GATE: driven gates (park streak, refresh cadence) ---------------------------------------------------------------------
    {
        Qwen4DFlashGate legacy{}, tuned{};
        CHECK(pd::run_until_parked(legacy, false) == 4u);  // legacy: parks at the 4th consecutive losing evaluation
        CHECK(pd::run_until_parked(tuned, true) == 12u);   // P29: the 12th
        CHECK(legacy.lose_streak == 4u && tuned.lose_streak == 12u);
        // p29 = true outside Deep keeps the legacy streak (the tuning is Deep-only)
        for (const Qwen4DFlashGateMode mode : {Qwen4DFlashGateMode::V2}) {
            Qwen4DFlashGate v2{};
            uint32_t        streak = 0u;
            for (uint32_t i = 0u; i < 400u && streak == 0u; ++i) {
                const uint32_t m = qwen4_dflash_gate_choose(v2, kQ4DfGateMaxM, mode, true);
                const Qwen4DFlashGateObs o(m, 0u);
                qwen4_dflash_gate_record(v2, m, kQ4DfGateMaxM, mode, m == 0u ? 10.0 : 20.0,
                                         std::span<const Qwen4DFlashGateObs>(&o, m == 0u ? 0u : 1u));
                if (m == 0u && v2.off_steps > 0u && v2.cell[0].n_ms >= 2u) streak = v2.lose_streak;
            }
            CHECK(streak == 4u);
        }
        Qwen4DFlashGate gl{}, gt{};
        const auto      rl = pd::run_refresh_cycle(gl, false);
        const auto      rt = pd::run_refresh_cycle(gt, true);
        CHECK(rl.first == 256u && rl.second == 2u);    // legacy: 256 gated-on steps, then 2 plain refresh steps
        CHECK(rt.first == 2048u && rt.second == 1u);   // P29: 2048, then 1
    }

    // ---- GATE: 3-argument choose == p29 = false == p29 = true outside Deep (legacy exactness over random streams) --------------------
    {
        pd::Rng rng{0x29A11CEull};
        bool    ok = true;
        for (const Qwen4DFlashGateMode mode : {Qwen4DFlashGateMode::V2, Qwen4DFlashGateMode::Deep, Qwen4DFlashGateMode::Always}) {
            for (const uint32_t m_max : {3u, 7u, 15u}) {
                Qwen4DFlashGate a{}, b{}, c{};
                for (uint32_t i = 0u; i < 6000u; ++i) {
                    const uint32_t ma = qwen4_dflash_gate_choose(a, m_max, mode);
                    const uint32_t mb = qwen4_dflash_gate_choose(b, m_max, mode, false);
                    const uint32_t mc = qwen4_dflash_gate_choose(c, m_max, mode, mode != Qwen4DFlashGateMode::Deep);  // tuned only in Deep
                    ok = ok && ma == mb && ma == mc;
                    const double   ms  = ma == 0u ? 9.0 + 2.0 * rng.unit() : 5.0 + 20.0 * rng.unit();
                    const uint32_t acc = std::min(ma, rng.below(ma + 1u));
                    const Qwen4DFlashGateObs o(ma, acc);
                    const std::span<const Qwen4DFlashGateObs> os(&o, ma == 0u ? 0u : 1u);
                    qwen4_dflash_gate_record(a, ma, m_max, mode, ms, os);
                    qwen4_dflash_gate_record(b, ma, m_max, mode, ms, os);
                    qwen4_dflash_gate_record(c, ma, m_max, mode, ms, os);
                    ok = ok && pd::gate_eq(a, b) && pd::gate_eq(a, c);
                }
            }
        }
        CHECK(ok);
        // Deep + p29: identical to legacy until the first 4-streak could matter; diverges only through the tuned constants.
        Qwen4DFlashGate x{}, y{};
        bool            same = true;
        for (uint32_t i = 0u; i < 200u; ++i) {  // a stream that always wins never reaches the streak / the 256-step refresh before step 200
            const uint32_t mx = pd::gstep(x, false, 10.0, 20.0, pd::kGateM);
            const uint32_t my = pd::gstep(y, true, 10.0, 20.0, pd::kGateM);
            same = same && mx == my && pd::gate_eq(x, y);
        }
        CHECK(same);
    }

    // ---- GATE: on_new_request --------------------------------------------------------------------------------------------------
    {
        for (const bool p29 : {false, true}) {
            const uint32_t streak = p29 ? 12u : 4u;
            Qwen4DFlashGate g{};
            CHECK(pd::run_until_parked(g, p29) == streak);
            CHECK(g.off_steps > 0u && g.lose_streak == streak);
            const Qwen4DFlashGate before = g;  // value copy: cells + counters
            qwen4_dflash_gate_on_new_request(g);
            CHECK(g.lose_streak == 0u && g.off_steps == 0u && g.probe_left == 0u && g.refresh_left == 0u && g.up_left == 0u &&
                  g.off_every == kQ4DfGateOffProbeEvery);
            CHECK(pd::cells_eq(g, before));  // every cell[d] bit for bit
            CHECK(g.step == before.step && g.on_steps == before.on_steps && g.prev_best == before.prev_best &&
                  g.up_cool == before.up_cool && g.last_up == before.last_up && g.sat_run == before.sat_run);
            // The next step drafts immediately (unparked) ...
            CHECK(qwen4_dflash_gate_choose(g, pd::kGateM, Qwen4DFlashGateMode::Deep, p29) == pd::kGateM);
            CHECK(g.lose_streak == 1u && g.off_steps == 0u);
            // ... and a hard prompt needs a FRESH full streak to park again (not streak - 1 more evaluations).
            qwen4_dflash_gate_on_new_request(g);
            CHECK(pd::run_until_parked(g, p29) == streak);
            // A request that arrives while the previous prompt is mid-streak (not parked) also starts clean.
            Qwen4DFlashGate h{};
            for (uint32_t i = 0u; i < 400u && h.lose_streak < streak - 1u; ++i) pd::gstep(h, p29, 20.0, 10.0, 0u);
            CHECK(h.lose_streak == streak - 1u && h.off_steps == 0u);
            qwen4_dflash_gate_on_new_request(h);
            CHECK(h.lose_streak == 0u);
            CHECK(pd::run_until_parked(h, p29) == streak);
        }
        // transient windows are cleared, learned state is not
        Qwen4DFlashGate t{};
        pd::run_refresh_cycle(t, true);  // calibrated gate, winning
        t.refresh_left = 3u;
        t.probe_left   = 4u;
        t.up_left      = 2u;
        t.off_every    = kQ4DfGateOffProbeEveryMax;
        t.lose_streak  = 9u;
        t.off_steps    = 5u;
        t.on_steps     = 77u;
        t.up_cool      = 8u;
        t.prev_best    = 7u;
        const Qwen4DFlashGate snap = t;
        qwen4_dflash_gate_on_new_request(t);
        CHECK(t.refresh_left == 0u && t.probe_left == 0u && t.up_left == 0u && t.off_every == kQ4DfGateOffProbeEvery &&
              t.lose_streak == 0u && t.off_steps == 0u);
        CHECK(t.on_steps == 77u && t.up_cool == 8u && t.prev_best == 7u && t.step == snap.step && pd::cells_eq(t, snap));
        CHECK(!qwen4_dflash_gate_exploring(t, pd::kGateM, Qwen4DFlashGateMode::Deep));  // calibrated: the engine's trim is not blocked
        // idempotent, and a no-op on a fresh gate
        Qwen4DFlashGate u = t;
        qwen4_dflash_gate_on_new_request(u);
        CHECK(pd::gate_eq(u, t));
        Qwen4DFlashGate fresh{}, fresh2{};
        qwen4_dflash_gate_on_new_request(fresh);
        CHECK(pd::gate_eq(fresh, fresh2));
        static_assert([] {
            Qwen4DFlashGate g;
            g.lose_streak = 5u;
            g.off_every   = 32u;
            qwen4_dflash_gate_on_new_request(g);
            return g.lose_streak == 0u && g.off_every == kQ4DfGateOffProbeEvery;
        }());
    }

    // ---- CUT -------------------------------------------------------------------------------------------------------------------
    {
        // modes 0 / 1 == the legacy cut everywhere (boundaries + random), any other mode value too
        pd::Rng rng{0x29C07ull};
        bool    ok = true;
        for (uint32_t k = 0u; k <= 16u; ++k) {
            for (uint32_t i = 0u; i <= 400u; ++i) {
                const double ema = double(i) / 400.0;
                const float  ref = qwen4_dflash_adaptive_cut(k, ema);
                ok = ok && qwen4_dflash_adaptive_cut_p29(k, ema, 0) == ref && qwen4_dflash_adaptive_cut_p29(k, ema, 1) == ref &&
                     qwen4_dflash_adaptive_cut_p29(k, ema, -1) == ref && qwen4_dflash_adaptive_cut_p29(k, ema, 7) == ref;
            }
            for (const double thr : {1.2, 2.0}) {  // the legacy exact boundaries
                const double e = thr / double(std::max(k, 1u));
                for (const double ema : {e, std::nextafter(e, 0.0), std::nextafter(e, 2.0)}) {
                    ok = ok && qwen4_dflash_adaptive_cut_p29(k, ema, 1) == qwen4_dflash_adaptive_cut(k, ema);
                }
            }
        }
        for (uint32_t it = 0u; it < 20000u; ++it) {
            const uint32_t k = rng.below(17u);
            const double   e = rng.unit() * 1.2 - 0.1;  // includes out-of-range rates
            ok = ok && qwen4_dflash_adaptive_cut_p29(k, e, 1) == qwen4_dflash_adaptive_cut(k, e) &&
                 qwen4_dflash_adaptive_cut_p29(k, e, 0) == qwen4_dflash_adaptive_cut(k, e);
        }
        const double nan = std::nan("");  // legacy: NaN falls through to the strongest cut
        ok = ok && qwen4_dflash_adaptive_cut_p29(8u, nan, 1) == qwen4_dflash_adaptive_cut(8u, nan);
        CHECK(ok);
        static_assert(qwen4_dflash_adaptive_cut_p29(8u, 0.1, 1) == 0.30f && qwen4_dflash_adaptive_cut_p29(8u, 0.2, 1) == 0.15f &&
                      qwen4_dflash_adaptive_cut_p29(8u, 0.5, 0) == 0.0f);

        // mode 2: tuned thresholds {>= 2.6: 0, >= 1.6: 0.10, else 0.20}, k <= 3 never cuts
        for (uint32_t k = 0u; k <= 3u; ++k) {
            for (const double ema : {0.0, 0.1, 0.5, 1.0}) CHECK(qwen4_dflash_adaptive_cut_p29(k, ema, 2) == 0.0f);
        }
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.5, 2) == 0.0f);    // exp 4.0
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.4, 2) == 0.0f);    // exp 3.2
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.3, 2) == 0.10f);   // exp 2.4 (legacy mode: no cut)
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.3, 1) == 0.0f);
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.25, 2) == 0.10f);  // exp 2.0 (legacy boundary: no cut) -> 0.10 tuned
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.21, 2) == 0.10f);  // exp 1.68
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.19, 2) == 0.20f);  // exp 1.52
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.1, 2) == 0.20f);   // exp 0.8
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.0, 2) == 0.20f);
        CHECK(qwen4_dflash_adaptive_cut_p29(15u, 0.0, 2) == 0.20f && qwen4_dflash_adaptive_cut_p29(15u, 1.0, 2) == 0.0f);
        CHECK(qwen4_dflash_adaptive_cut_p29(4u, 0.65, 2) == 0.0f);                          // exp_acc == 2.6 exactly (4 * double(0.65))
        CHECK(qwen4_dflash_adaptive_cut_p29(4u, std::nextafter(0.65, 0.0), 2) == 0.10f);    // just below 2.6
        CHECK(qwen4_dflash_adaptive_cut_p29(4u, std::nextafter(0.65, 1.0), 2) == 0.0f);
        CHECK(qwen4_dflash_adaptive_cut_p29(4u, 0.4, 2) == 0.10f);                          // exp_acc == 1.6 exactly
        CHECK(qwen4_dflash_adaptive_cut_p29(4u, std::nextafter(0.4, 0.0), 2) == 0.20f);     // just below 1.6
        CHECK(qwen4_dflash_adaptive_cut_p29(4u, std::nextafter(0.4, 1.0), 2) == 0.10f);
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, 0.325, 2) == 0.0f && qwen4_dflash_adaptive_cut_p29(8u, 0.2, 2) == 0.10f);  // same, k = 8
        // monotone (non-increasing in ema) + values on the cut grid, every mode and k
        bool mono = true, grid = true;
        for (int mode = 0; mode <= 2; ++mode) {
            for (uint32_t k = 0u; k <= 16u; ++k) {
                float prev = 1.0f;
                for (uint32_t i = 0u; i <= 1000u; ++i) {
                    const float cut = qwen4_dflash_adaptive_cut_p29(k, double(i) / 1000.0, mode);
                    mono = mono && cut <= prev && cut >= 0.0f && cut <= 0.30f;
                    grid = grid && std::fabs(cut * 20.0f - std::round(cut * 20.0f)) < 1e-4f;  // the engine's 0.05 quantization is exact
                    prev = cut;
                }
            }
        }
        CHECK(mono && grid);
        // mode 2 never cuts harder than 0.20 and never cuts where mode 1 does not at high acceptance
        bool soft = true;
        for (uint32_t k = 4u; k <= 15u; ++k) {
            for (uint32_t i = 0u; i <= 1000u; ++i) {
                const double e = double(i) / 1000.0;
                soft = soft && qwen4_dflash_adaptive_cut_p29(k, e, 2) <= 0.20f;
                if (e * double(k) >= 2.6) soft = soft && qwen4_dflash_adaptive_cut_p29(k, e, 2) == 0.0f;
            }
        }
        CHECK(soft);

        // per-slot EMA
        Qwen4P29SlotAcc sa{};
        CHECK(sa.ema < 0.0 && sa.value(0.5) == 0.5 && sa.value(0.123) == 0.123);
        sa.record(0u, 0u, 0.5);  // nothing proposed: no history yet
        CHECK(sa.ema < 0.0);
        sa.record(8u, 8u, 0.5);  // first sample moves from the prior: 0.5 + 0.2 * (1 - 0.5)
        CHECK(std::fabs(sa.ema - 0.6) < 1e-12 && sa.value(0.9) == sa.ema);
        sa.record(8u, 0u, 0.9);  // later samples ignore the prior: 0.6 + 0.2 * (0 - 0.6)
        CHECK(std::fabs(sa.ema - 0.48) < 1e-12);
        sa.record(0u, 5u, 0.0);  // no-op
        CHECK(std::fabs(sa.ema - 0.48) < 1e-12);
        sa.record(4u, 99u, 0.0);  // accepted clamped to proposed => rate 1
        CHECK(std::fabs(sa.ema - (0.48 + 0.2 * 0.52)) < 1e-12);
        Qwen4P29SlotAcc sb{};
        sb.record(5u, 5u, 7.0);  // prior clamped to [0, 1]
        CHECK(std::fabs(sb.ema - 1.0) < 1e-12);
        Qwen4P29SlotAcc sc{};
        sc.record(5u, 0u, -3.0);
        CHECK(sc.ema == 0.0);
        Qwen4P29SlotAcc sd{};
        for (uint32_t i = 0u; i < 200u; ++i) sd.record(7u, 7u, 0.5);
        CHECK(sd.ema > 0.999 && sd.ema <= 1.0);
        for (uint32_t i = 0u; i < 200u; ++i) sd.record(7u, 0u, 0.5);
        CHECK(sd.ema >= 0.0 && sd.ema < 0.001);
        // EMA selection: mode 0 = global, modes 1 / 2 = slot (global while the slot has no history)
        Qwen4P29SlotAcc none{}, have{};
        have.ema = 0.25;
        CHECK(qwen4_p29_adapt_ema(0, 0.5, none) == 0.5 && qwen4_p29_adapt_ema(0, 0.5, have) == 0.5);
        CHECK(qwen4_p29_adapt_ema(1, 0.5, none) == 0.5 && qwen4_p29_adapt_ema(1, 0.5, have) == 0.25);
        CHECK(qwen4_p29_adapt_ema(2, 0.5, none) == 0.5 && qwen4_p29_adapt_ema(2, 0.5, have) == 0.25);
        // a slot with a hard prompt cuts harder than the global EMA would say
        Qwen4P29SlotAcc hard{};
        hard.ema = 0.2;  // exp_acc 1.6 at k = 8
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, qwen4_p29_adapt_ema(1, 0.6, hard), 1) == 0.15f);
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, qwen4_p29_adapt_ema(2, 0.6, hard), 2) == 0.10f);
        CHECK(qwen4_dflash_adaptive_cut_p29(8u, qwen4_p29_adapt_ema(0, 0.6, hard), 0) == 0.0f);  // legacy: the global EMA says "easy"
    }

    std::array<int32_t, kMaxDraftTokens> out{};
    int32_t                              uniq = 20000;

    // ---- COPY: generic lookup ---------------------------------------------------------------------------------------------------
    {
        // 6-token repeat: the 8-gram P28 lookup misses, min_match = 6 hits
        const std::vector<int32_t> span6 = {1, 2, 3, 4, 5, 6};
        const std::vector<int32_t> cont  = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
        std::vector<int32_t>       h;
        pd::filler(h, 5u, uniq);
        h.insert(h.end(), span6.begin(), span6.end());
        h.insert(h.end(), cont.begin(), cont.end());
        pd::filler(h, 9u, uniq);
        h.insert(h.end(), span6.begin(), span6.end());
        CHECK(pd::look(h, {}, 15u, 0u, out, 8u).n == 0u && pd::look(h, {}, 15u, 0u, out, 8u).match_len == 0u);
        const Qwen4P28Copy c6 = pd::look(h, {}, 15u, 0u, out, 6u);
        CHECK(c6.n == 15u && c6.match_len == 6u && c6.match_end == 5u + 5u && out[0] == 21 && out[14] == 35);
        CHECK(pd::look(h, {}, 4u, 0u, out, 6u).n == 4u && pd::look(h, {}, 0u, 0u, out, 6u).n == 0u);
        // a 5-token overlap is not a 6-gram
        std::vector<int32_t> h5 = h;
        h5[5 + 5] = 998;  // last token of the earlier occurrence
        CHECK(pd::look(h5, {}, 15u, 0u, out, 6u).n == 0u);
        // the P28 entry point is the min_match == 8 instance: identical results incl. diagnostics and untouched `out`
        std::vector<int32_t> h8;
        pd::filler(h8, 4u, uniq);
        for (int32_t t = 1; t <= 8; ++t) h8.push_back(t);
        for (int32_t t = 90; t < 100; ++t) h8.push_back(t);
        pd::filler(h8, 3u, uniq);
        for (int32_t t = 1; t <= 8; ++t) h8.push_back(t);
        std::array<int32_t, kMaxDraftTokens> o8{};
        const Qwen4P28Copy a8 = qwen4_p28_copy_lookup(std::span<const int32_t>(h8.data(), h8.size()), {}, 15u, pd::kV, pd::stops(), 0u, o8.data());
        const Qwen4P28Copy b8 = pd::look(h8, {}, 15u, 0u, out, 8u);
        bool same_ids = true;
        for (uint32_t i = 0u; i < b8.n; ++i) same_ids = same_ids && o8[i] == out[i];
        CHECK(a8.n == 15u && a8.n == b8.n && a8.match_end == b8.match_end && a8.match_len == b8.match_len && b8.match_end == 11u && same_ids);
        // clamps: min_match 0 / 1 behave as 2, > 64 as 64, never UB
        CHECK(pd::look(h8, {}, 15u, 0u, out, 0u).n == pd::look(h8, {}, 15u, 0u, out, 2u).n);
        CHECK(pd::look(h8, {}, 15u, 0u, out, 1u).match_len == pd::look(h8, {}, 15u, 0u, out, 2u).match_len);
        CHECK(pd::look(h8, {}, 15u, 0u, out, 1000u).n == pd::look(h8, {}, 15u, 0u, out, kQ4P28MaxMatchLen).n);
        CHECK(qwen4_p29_copy_lookup(std::span<const int32_t>(h8.data(), h8.size()), {}, 15u, pd::kV, pd::stops(), 0u, nullptr, 6u).n == 0u);
        // a stop in the matched suffix never matches, whatever min_match
        std::vector<int32_t> hs = h;
        hs[hs.size() - 3u] = kTokImEnd;
        CHECK(pd::look(hs, {}, 15u, 0u, out, 6u).n == 0u);
    }

    // ---- COPY: random streams == brute force, for every min_match; min_match 8 == P28 ------------------------------------------------
    {
        pd::Rng  rng{0x29C0FFEEull};
        uint32_t hits = 0u, total = 0u;
        bool     ok = true, p28_same = true;
        for (uint32_t iter = 0u; iter < 4000u; ++iter) {
            const uint32_t alpha = iter % 3u == 0u ? 3u : (iter % 3u == 1u ? 6u : 5000u);
            const uint32_t len   = rng.below(400u);
            std::vector<int32_t> h(len);
            for (int32_t& t : h) {
                const uint32_t r = rng.below(1000u);
                t = r == 0u ? kTokImEnd : (r == 1u ? int32_t(pd::kV) + 3 : (r == 2u ? -1 : int32_t(rng.below(alpha))));
            }
            if (len > 60u && rng.below(2u) == 0u) {
                const uint32_t src = rng.below(len / 2u), n = 6u + rng.below(20u);
                for (uint32_t i = 0u; i < n && src + i < len / 2u; ++i) {
                    const int32_t t = h[src + i];
                    h.push_back(t);
                }
            }
            std::vector<int32_t> tail;
            const uint32_t       tmode = rng.below(3u);
            if (tmode == 0u) {
                const uint32_t nt = rng.below(16u);
                for (uint32_t i = 0u; i < nt; ++i) tail.push_back(int32_t(rng.below(alpha)));
            } else if (tmode == 1u && h.size() > 24u) {
                const uint32_t nt = 6u + rng.below(8u);
                const uint32_t p  = rng.below(uint32_t(h.size()) - nt - 1u);
                for (uint32_t i = 0u; i < nt; ++i) tail.push_back(h[p + i]);
            }
            const uint32_t cap    = rng.below(20u);
            const size_t   window = rng.below(4u) == 0u ? size_t(0) : size_t(1u + rng.below(300u));
            const uint32_t vocab  = rng.below(8u) == 0u ? 4u : pd::kV;
            const size_t   G      = size_t(2u + rng.below(10u));  // 2 .. 11
            out.fill(-12345);
            const Qwen4P28Copy c   = pd::look(h, tail, cap, window, out, G, vocab);
            const pd::RefCopy  ref = pd::ref_lookup(h, tail, cap, vocab, window, G);
            ++total;
            bool same = c.n == uint32_t(ref.ids.size()) && (c.match_len > 0u) == ref.found && (!ref.found || c.match_end == ref.e);
            for (uint32_t i = 0u; i < c.n && same; ++i) same = out[i] == ref.ids[i];
            same = same && c.n <= std::min<uint32_t>(cap, 15u);
            for (uint32_t i = c.n; i < kMaxDraftTokens && same; ++i) same = out[i] == -12345;
            if (c.match_len > 0u) {
                std::vector<int32_t> v(h);
                v.insert(v.end(), tail.begin(), tail.end());
                for (uint32_t j = 0u; j < c.match_len && same; ++j) same = h[c.match_end - j] == v[v.size() - 1u - j];
                same = same && c.match_len >= G && c.match_len <= kQ4P28MaxMatchLen;
            }
            if (!same) std::fprintf(stderr, "  FAIL p29 lookup iter %u: G %zu n %u ref %zu\n", iter, G, c.n, ref.ids.size());
            ok = ok && same;
            hits += c.n > 0u ? 1u : 0u;
            // the P28 entry point == min_match 8 (same diagnostics, same bytes written)
            std::array<int32_t, kMaxDraftTokens> o28{}, o29{};
            o28.fill(-777);
            o29.fill(-777);
            const Qwen4P28Copy x = qwen4_p28_copy_lookup(std::span<const int32_t>(h.data(), h.size()),
                                                         std::span<const int32_t>(tail.data(), tail.size()), cap, vocab, pd::stops(), window,
                                                         o28.data());
            const Qwen4P28Copy y = pd::look(h, tail, cap, window, o29, 8u, vocab);
            p28_same = p28_same && x.n == y.n && x.match_end == y.match_end && x.match_len == y.match_len && o28 == o29;
        }
        CHECK(ok);
        CHECK(p28_same);
        CHECK(hits >= 200u);
        std::printf("  generic copy lookup == reference over %u random streams (%u hits): %s\n", total, hits, ok && p28_same ? "PASS" : "FAIL");
    }

    // ---- COPY: mode 0 == P28 merge bit for bit ---------------------------------------------------------------------------------------
    {
        pd::Rng rng{0x29ABCDull};
        bool    ok = true;
        for (uint32_t it = 0u; it < 40000u; ++it) {
            std::array<int32_t, 15> rc{}, rd{}, rt{}, r6{};
            for (uint32_t i = 0u; i < 15u; ++i) {
                rc[i] = int32_t(rng.below(3u));
                rd[i] = int32_t(rng.below(3u));
                rt[i] = int32_t(rng.below(3u));
                r6[i] = int32_t(rng.below(3u));
            }
            const uint32_t nd = rng.below(16u), nc = rng.below(16u), nt = rng.below(16u), n6 = rng.below(16u), cap = rng.below(20u);
            const uint32_t tml = rng.below(20u);
            const bool     cooling = rng.below(2u) != 0u;
            const bool     nulls   = rng.below(16u) == 0u;
            const int32_t* pd_ = nulls && rng.below(2u) ? nullptr : rd.data();
            const int32_t* pc  = nulls && rng.below(2u) ? nullptr : rc.data();
            const int32_t* pt  = nulls && rng.below(2u) ? nullptr : rt.data();
            const Qwen4P29Merge a = qwen4_p29_copy_merge(0, cooling, pd_, nd, pc, nc, pt, nt, tml, r6.data(), n6, cap);
            const Qwen4P28Merge b = qwen4_p28_agree_copy_merge(pd_, nd, pc, nc, pt, nt, cap);
            ok = ok && pd::merge_eq_p28(a, b) && !a.six_gram && !a.tail_capped && !a.cool_capped;
            const Qwen4P29Merge n = qwen4_p29_copy_merge(-3, cooling, pd_, nd, pc, nc, pt, nt, tml, r6.data(), n6, cap);  // mode <= 0 == 0
            ok = ok && pd::merge_eq_p28(n, b);
        }
        CHECK(ok);
    }

    // ---- COPY: guarded Tail (cap 11 unless tail_match_len >= 12; never clips d) ------------------------------------------------------
    {
        std::array<int32_t, 15> d{}, c{}, t{};
        for (uint32_t i = 0u; i < 15u; ++i) {
            d[i] = int32_t(100u + i);
            c[i] = int32_t(300u + i);  // disagrees with d at [0]
            t[i] = int32_t(500u + i);
        }
        using K = Qwen4P28Kind;
        const auto tail = [&](int mode, uint32_t nd, uint32_t nt, uint32_t tml, uint32_t cap, bool cooling = false) {
            return qwen4_p29_copy_merge(mode, cooling, d.data(), nd, nullptr, 0u, t.data(), nt, tml, nullptr, 0u, cap);
        };
        // P28 / mode 0 extends to 15
        Qwen4P29Merge m = tail(0, 8u, 15u, 8u, 15u);
        CHECK(m.kind == K::Tail && m.count == 15u && m.tail_from == 8u);
        // mode 1: total capped at 11 for short matches
        for (const int mode : {1, 2}) {
            m = tail(mode, 8u, 15u, 8u, 15u);
            CHECK(m.kind == K::Tail && m.count == 11u && m.tail_from == 8u && m.ids[7] == d[7] && m.ids[8] == 500 && m.ids[10] == 502 &&
                  m.tail_capped && !m.cool_capped);
            m = tail(mode, 8u, 15u, 11u, 15u);  // 11 is still short
            CHECK(m.count == 11u && m.tail_capped);
            m = tail(mode, 8u, 15u, 12u, 15u);  // 12 lifts the cap
            CHECK(m.kind == K::Tail && m.count == 15u && m.ids[14] == 506 && !m.tail_capped);
            m = tail(mode, 8u, 15u, 64u, 15u);
            CHECK(m.count == 15u);
            m = tail(mode, 3u, 15u, 0u, 15u);  // tail_match_len 0 (caller never filled it) == short
            CHECK(m.count == 11u && m.tail_from == 3u);
            m = tail(mode, 3u, 15u, 12u, 15u);
            CHECK(m.count == 15u);
            // the extension is bounded by nt and cap as before when the cap does not bind
            m = tail(mode, 3u, 2u, 5u, 15u);
            CHECK(m.kind == K::Tail && m.count == 5u && !m.tail_capped);
            m = tail(mode, 3u, 15u, 5u, 9u);  // cap 9 < 11: the guard is moot
            CHECK(m.kind == K::Tail && m.count == 9u && !m.tail_capped);
            m = tail(mode, 3u, 15u, 5u, 11u);
            CHECK(m.count == 11u && !m.tail_capped);
            // the cap never clips DFlash2's own draft: nd already at / above 11 => None with d verbatim (no 0-row "Tail")
            for (uint32_t nd = 11u; nd <= 14u; ++nd) {
                m = tail(mode, nd, 15u, 8u, 15u);
                bool verbatim = m.kind == K::None && m.count == nd && m.tail_from == 0u && m.tail_capped;
                for (uint32_t i = 0u; i < nd; ++i) verbatim = verbatim && m.ids[i] == d[i];
                CHECK(verbatim);
                m = tail(mode, nd, 15u, 12u, 15u);  // a long match extends past 11
                CHECK(m.kind == K::Tail && m.count == 15u && m.tail_from == nd);
            }
            m = tail(mode, 10u, 15u, 8u, 15u);  // one row of room
            CHECK(m.kind == K::Tail && m.count == 11u && m.tail_from == 10u && m.ids[10] == 500);
            m = tail(mode, 15u, 15u, 8u, 15u);  // nd == cap: nothing to extend (as P28)
            CHECK(m.kind == K::None && m.count == 15u);
            m = tail(mode, 0u, 15u, 12u, 15u);  // DFlash2 abstained: no tail (as P28)
            CHECK(m.kind == K::None && m.count == 0u);
            m = tail(mode, 5u, 0u, 12u, 15u);  // no tail copy
            CHECK(m.kind == K::None && m.count == 5u);
            m = tail(mode, 5u, 15u, 12u, 0u);  // cap 0
            CHECK(m.kind == K::None && m.count == 0u);
        }
        // Whole is NOT subject to the Tail guard: a 15-row agreeing copy stays 15 rows
        std::array<int32_t, 15> d3{}, c3{};
        for (uint32_t i = 0u; i < 15u; ++i) {
            c3[i] = int32_t(700u + i);
            d3[i] = i < 3u ? c3[i] : int32_t(900u + i);
        }
        for (const int mode : {0, 1, 2}) {
            m = qwen4_p29_copy_merge(mode, false, d3.data(), 3u, c3.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Whole && m.count == 15u && !m.six_gram && m.ids[14] == 714);
        }
        (void)c;
    }

    // ---- COPY: cooldown struct ---------------------------------------------------------------------------------------------------
    {
        using K = Qwen4P28Kind;
        Qwen4P29CopyCool cc{};  // value-initialized per request
        CHECK(!cc.is_cooling() && cc.left == 0u);
        // triggers: m > 7 Whole / Tail step that accepted < 7
        for (const K kind : {K::Whole, K::Tail}) {
            for (uint32_t m = 8u; m <= 15u; ++m) {
                for (uint32_t a = 0u; a <= m; ++a) {
                    Qwen4P29CopyCool x{};
                    x.observe(kind, m, a);
                    CHECK(x.is_cooling() == (a < 7u) && x.left == (a < 7u ? 4u : 0u));
                }
            }
            for (uint32_t m = 0u; m <= 7u; ++m) {  // m <= 7: never
                for (uint32_t a = 0u; a <= m; ++a) {
                    Qwen4P29CopyCool x{};
                    x.observe(kind, m, a);
                    CHECK(!x.is_cooling());
                }
            }
        }
        for (const K kind : {K::None, K::Hold}) {  // a P28 Hold step (and a non-copy step) never triggers
            for (uint32_t m = 0u; m <= 15u; ++m) {
                for (uint32_t a = 0u; a <= m; ++a) {
                    Qwen4P29CopyCool x{};
                    x.observe(kind, m, a);
                    CHECK(!x.is_cooling());
                }
            }
        }
        // exactly 4 cooled steps, then uncapped again (steps tick even when plain / m == 0)
        cc.observe(K::Whole, 15u, 3u);
        CHECK(cc.is_cooling() && cc.left == 4u);
        for (uint32_t i = 0u; i < 4u; ++i) {
            CHECK(cc.is_cooling());
            cc.observe(i % 2u ? K::None : K::Hold, i % 2u ? 0u : 9u, i % 2u ? 0u : 0u);  // plain / Hold steps tick and never re-trigger
        }
        CHECK(!cc.is_cooling() && cc.left == 0u);
        cc.observe(K::None, 0u, 0u);
        CHECK(!cc.is_cooling());
        // a new trigger restarts the count (it does not stack)
        cc.observe(K::Tail, 11u, 6u);
        cc.observe(K::None, 0u, 0u);
        cc.observe(K::None, 0u, 0u);
        CHECK(cc.left == 2u);
        cc.observe(K::Whole, 9u, 0u);
        CHECK(cc.left == 4u);
        // an accepting big step does not shorten / extend an active cooldown beyond the tick
        cc.observe(K::Whole, 15u, 15u);
        CHECK(cc.left == 3u);
        cc.reset();
        CHECK(!cc.is_cooling() && cc.left == 0u);
        static_assert([] {
            Qwen4P29CopyCool c;
            c.observe(Qwen4P28Kind::Whole, 8u, 6u);
            return c.is_cooling() && c.left == 4u;
        }());
        static_assert(!Qwen4P29CopyCool{}.is_cooling());
    }

    // ---- COPY: cooled merges ---------------------------------------------------------------------------------------------------
    {
        using K = Qwen4P28Kind;
        std::array<int32_t, 15> c{}, d{}, t{}, c6{};
        for (uint32_t i = 0u; i < 15u; ++i) {
            c[i]  = int32_t(100u + i);
            d[i]  = int32_t(100u + i);  // d == c where nd allows (agreeing)
            t[i]  = int32_t(500u + i);
            c6[i] = int32_t(100u + i);
        }
        for (const int mode : {1, 2}) {
            // not cooling: unchanged vs P28 (Whole 15)
            Qwen4P29Merge m = qwen4_p29_copy_merge(mode, false, d.data(), 3u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Whole && m.count == 15u && !m.cool_capped);
            // cooling: the > 7-row Whole is clipped to 7 rows, still Whole
            m = qwen4_p29_copy_merge(mode, true, d.data(), 3u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Whole && m.count == 7u && m.cool_capped && m.ids[6] == 106);
            // a <= 7-row Whole stays active under cooldown (nc > nd, and nc >= 8 clipped to exactly 7 >= nd)
            m = qwen4_p29_copy_merge(mode, true, d.data(), 3u, c.data(), 5u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Whole && m.count == 5u && !m.cool_capped);
            m = qwen4_p29_copy_merge(mode, true, d.data(), 7u, c.data(), 7u + 1u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Whole && m.count == 7u);  // nc = 8: agreement via nc >= 8, clipped to 7 == nd
            m = qwen4_p29_copy_merge(mode, true, d.data(), 4u, c.data(), 6u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Whole && m.count == 6u);
            // cooling must not shrink a longer DFlash2 draft: nd = 10 > 7 => None, d verbatim
            m = qwen4_p29_copy_merge(mode, true, d.data(), 10u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            bool verbatim = m.kind == K::None && m.count == 10u && m.cool_capped;
            for (uint32_t i = 0u; i < 10u; ++i) verbatim = verbatim && m.ids[i] == d[i];
            CHECK(verbatim);
            m = qwen4_p29_copy_merge(mode, false, d.data(), 10u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);  // not cooling: Whole 15
            CHECK(m.kind == K::Whole && m.count == 15u);
            // cap below 7 binds first
            m = qwen4_p29_copy_merge(mode, true, d.data(), 2u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 5u);
            CHECK(m.kind == K::Whole && m.count == 5u && !m.cool_capped);

            // Tail under cooldown: total bounded to 7 rows
            std::array<int32_t, 15> dd = d;
            dd[0]                      = 55;  // no whole agreement
            m = qwen4_p29_copy_merge(mode, true, dd.data(), 3u, nullptr, 0u, t.data(), 15u, 20u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Tail && m.count == 7u && m.tail_from == 3u && m.ids[3] == 500 && m.ids[6] == 503 && m.cool_capped &&
                  !m.tail_capped);
            m = qwen4_p29_copy_merge(mode, true, dd.data(), 6u, nullptr, 0u, t.data(), 15u, 20u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Tail && m.count == 7u && m.tail_from == 6u);
            m = qwen4_p29_copy_merge(mode, true, dd.data(), 7u, nullptr, 0u, t.data(), 15u, 20u, nullptr, 0u, 15u);  // already 7: no extension
            CHECK(m.kind == K::None && m.count == 7u && m.cool_capped);
            m = qwen4_p29_copy_merge(mode, true, dd.data(), 9u, nullptr, 0u, t.data(), 15u, 20u, nullptr, 0u, 15u);  // d itself is untouched
            CHECK(m.kind == K::None && m.count == 9u && m.ids[8] == dd[8]);
            m = qwen4_p29_copy_merge(mode, true, dd.data(), 3u, nullptr, 0u, t.data(), 2u, 20u, nullptr, 0u, 15u);  // small tail: <= 7, unaffected
            CHECK(m.kind == K::Tail && m.count == 5u && !m.cool_capped);
            m = qwen4_p29_copy_merge(mode, false, dd.data(), 3u, nullptr, 0u, t.data(), 15u, 20u, nullptr, 0u, 15u);
            CHECK(m.kind == K::Tail && m.count == 15u);  // not cooling: long match => full cap
        }
        // mode 0 ignores the cooling flag (exact P28)
        Qwen4P29Merge m0 = qwen4_p29_copy_merge(0, true, d.data(), 3u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);
        CHECK(m0.kind == K::Whole && m0.count == 15u);
        // helpers
        CHECK(qwen4_p29_tail_lookup_cap(1, false, 3u, 15u) == 12u && qwen4_p29_tail_lookup_cap(0, false, 3u, 15u) == 12u);
        CHECK(qwen4_p29_tail_lookup_cap(1, true, 3u, 15u) == 4u && qwen4_p29_tail_lookup_cap(2, true, 6u, 15u) == 1u);
        CHECK(qwen4_p29_tail_lookup_cap(1, true, 7u, 15u) == 0u && qwen4_p29_tail_lookup_cap(1, true, 12u, 15u) == 0u);
        CHECK(qwen4_p29_tail_lookup_cap(0, true, 12u, 15u) == 3u);  // mode 0 never cools
        CHECK(qwen4_p29_tail_lookup_cap(1, false, 0u, 15u) == 0u && qwen4_p29_tail_lookup_cap(1, false, 15u, 15u) == 0u);
        CHECK(qwen4_p29_tail_lookup_cap(1, false, 3u, 9u) == 6u && qwen4_p29_tail_lookup_cap(1, false, 3u, 99u) == 12u);
        CHECK(qwen4_p29_six_gram_wanted(2, false, 2u) && !qwen4_p29_six_gram_wanted(2, true, 2u) && !qwen4_p29_six_gram_wanted(2, false, 1u) &&
              !qwen4_p29_six_gram_wanted(1, false, 5u) && !qwen4_p29_six_gram_wanted(0, false, 5u));

        // exactly 4 cooled merges, then the 5th is uncapped (cooldown driven by the engine's call order: merge consults, observe ticks)
        Qwen4P29CopyCool cool{};
        cool.observe(K::Whole, 15u, 2u);  // the step that triggers
        uint32_t capped_steps = 0u;
        std::array<uint32_t, 6> counts{};
        for (uint32_t step = 0u; step < 6u; ++step) {
            const Qwen4P29Merge x = qwen4_p29_copy_merge(1, cool.is_cooling(), d.data(), 3u, c.data(), 15u, nullptr, 0u, 0u, nullptr, 0u, 15u);
            counts[step]          = x.count;
            capped_steps += x.cool_capped ? 1u : 0u;
            cool.observe(x.kind, x.count, x.count);  // fully accepted windows: never re-trigger, just tick
        }
        CHECK(capped_steps == 4u && counts[0] == 7u && counts[3] == 7u && counts[4] == 15u && counts[5] == 15u);
    }

    // ---- COPY: mode 2 six-gram Whole -------------------------------------------------------------------------------------------------
    {
        using K = Qwen4P28Kind;
        std::array<int32_t, 15> d{}, c6{}, c8{}, t{};
        for (uint32_t i = 0u; i < 15u; ++i) {
            d[i]  = int32_t(100u + i);
            c6[i] = int32_t(100u + i);
            c8[i] = int32_t(700u + i);
            t[i]  = int32_t(500u + i);
        }
        // two-token agreement + longer than d => 6-gram Whole (mode 2 only)
        Qwen4P29Merge m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 9u, 15u);
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 9u && m.ids[0] == 100 && m.ids[8] == 108);
        for (const int mode : {0, 1}) {
            m = qwen4_p29_copy_merge(mode, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 9u, 15u);
            CHECK(m.kind == K::None && m.count == 3u && !m.six_gram);
        }
        // c6[0] == d[0] but c6[1] != d[1]: one token agreeing is not enough
        std::array<int32_t, 15> x6 = c6;
        x6[1]                      = 4242;
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, x6.data(), 9u, 15u);
        CHECK(m.kind == K::None && m.count == 3u && !m.six_gram);
        x6    = c6;
        x6[0] = 4242;  // c6[0] != d[0] (c6[1] == d[1])
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, x6.data(), 9u, 15u);
        CHECK(m.kind == K::None && !m.six_gram);
        // the third token may differ (only two are required)
        x6    = c6;
        x6[2] = 4242;
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, x6.data(), 9u, 15u);
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 9u && m.ids[2] == 4242);
        // needs nd >= 2 and nc6 >= 2, and must extend strictly past d
        m = qwen4_p29_copy_merge(2, false, d.data(), 1u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 9u, 15u);
        CHECK(m.kind == K::None && m.count == 1u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 0u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 9u, 15u);
        CHECK(m.kind == K::None && m.count == 0u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 2u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 1u, 15u);
        CHECK(m.kind == K::None && m.count == 2u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 6u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 6u, 15u);  // nc6 == nd
        CHECK(m.kind == K::None && m.count == 6u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 6u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 7u, 15u);  // nc6 == nd + 1
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 7u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 2u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 3u, 15u);
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 3u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, nullptr, 9u, 15u);  // null c6
        CHECK(m.kind == K::None && m.count == 3u);
        // capped by cap
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 12u, 5u);
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 5u);
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 12u, 0u);
        CHECK(m.count == 0u && m.kind == K::None);
        // an agreeing >= 8-token Whole copy wins over (and is not marked as) the 6-gram
        std::array<int32_t, 15> d8 = d, c8a = d;
        m = qwen4_p29_copy_merge(2, false, d8.data(), 3u, c8a.data(), 12u, nullptr, 0u, 0u, c6.data(), 9u, 15u);
        CHECK(m.kind == K::Whole && !m.six_gram && m.count == 12u);
        // a disagreeing 8-gram copy does not block an agreeing 6-gram (more recent / different occurrence)
        m = qwen4_p29_copy_merge(2, false, d.data(), 3u, c8.data(), 12u, nullptr, 0u, 0u, c6.data(), 9u, 15u);
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 9u);
        // ... and when neither agrees but a tail exists, the guarded Tail still applies
        std::array<int32_t, 15> d2 = d;
        d2[1]                      = 31337;  // c6[1] != d2[1]
        m = qwen4_p29_copy_merge(2, false, d2.data(), 3u, c8.data(), 12u, t.data(), 15u, 6u, c6.data(), 9u, 15u);
        CHECK(m.kind == K::Tail && m.count == 11u && m.tail_from == 3u);
        // cooldown bounds the 6-gram copy too (7 rows), and the no-shrink rule applies
        m = qwen4_p29_copy_merge(2, true, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 12u, 15u);
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 7u && m.cool_capped);
        m = qwen4_p29_copy_merge(2, true, d.data(), 9u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 12u, 15u);
        CHECK(m.kind == K::None && m.count == 9u);
        m = qwen4_p29_copy_merge(2, true, d.data(), 3u, nullptr, 0u, nullptr, 0u, 0u, c6.data(), 5u, 15u);  // <= 7 rows stay active
        CHECK(m.kind == K::Whole && m.six_gram && m.count == 5u && !m.cool_capped);
    }

    // ---- COPY: random merge invariants (every mode) --------------------------------------------------------------------------------
    {
        pd::Rng rng{0x29E1ull};
        bool    ok = true;
        for (const int mode : {1, 2}) {
            for (uint32_t it = 0u; it < 30000u; ++it) {
                std::array<int32_t, 15> rc{}, rd{}, rt{}, r6{};
                for (uint32_t i = 0u; i < 15u; ++i) {
                    rc[i] = int32_t(rng.below(3u));
                    rd[i] = int32_t(rng.below(3u));
                    rt[i] = int32_t(rng.below(3u));
                    r6[i] = int32_t(rng.below(3u));
                }
                const uint32_t nd = rng.below(16u), nc = rng.below(16u), nt = rng.below(16u), n6 = rng.below(16u), cap = rng.below(20u);
                const uint32_t tml     = rng.below(20u);
                const bool     cooling = rng.below(2u) != 0u;
                const Qwen4P29Merge m  = qwen4_p29_copy_merge(mode, cooling, rd.data(), nd, rc.data(), nc, rt.data(), nt, tml, r6.data(), n6, cap);
                const uint32_t      cp = std::min<uint32_t>(cap, 15u);
                bool                g  = m.count <= cp;
                if (cp == 0u) {
                    g = g && m.count == 0u && m.kind == Qwen4P28Kind::None;
                } else if (m.kind == Qwen4P28Kind::Whole) {
                    const int32_t* src = m.six_gram ? r6.data() : rc.data();
                    const uint32_t ns  = m.six_gram ? n6 : nc;
                    g = g && (mode >= 2 || !m.six_gram) && m.count >= 1u && m.count <= std::min(ns, cp);
                    for (uint32_t i = 0u; i < m.count && g; ++i) g = m.ids[i] == src[i];
                    if (cooling) g = g && m.count <= 7u && m.count >= std::min<uint32_t>({nd, 7u, cp});
                    g = g && (m.six_gram ? (nd >= 2u && n6 > nd && r6[0] == rd[0] && r6[1] == rd[1] && !qwen4_p28_copy_agrees(rd.data(), nd, rc.data(), nc))
                                         : qwen4_p28_copy_agrees(rd.data(), nd, rc.data(), nc));
                } else if (m.kind == Qwen4P28Kind::Tail) {
                    g = g && nd > 0u && nd < cp && m.tail_from == nd && m.count > nd && m.count - nd <= nt;
                    for (uint32_t i = 0u; i < nd && g; ++i) g = m.ids[i] == rd[i];
                    for (uint32_t i = nd; i < m.count && g; ++i) g = m.ids[i] == rt[i - nd];
                    g = g && (tml >= 12u || m.count <= 11u) && (!cooling || m.count <= 7u);
                } else {
                    // None: DFlash2's own draft verbatim (clipped to cap), never shortened by a copy cap
                    g = g && m.count == std::min(nd, cp) && m.tail_from == 0u;
                    for (uint32_t i = 0u; i < m.count && g; ++i) g = m.ids[i] == rd[i];
                }
                ok = ok && g;
            }
        }
        CHECK(ok);
    }

    // ---- COPY: end-to-end 6-gram through the real lookups ---------------------------------------------------------------------------
    {
        // earlier: ... 61 62 63 64 65 66 | 71 72 73 74 75 76 77 78 ; now (after an edit): ... 61 62 63 64 65 66 (anchor 66)
        std::vector<int32_t> h;
        pd::filler(h, 4u, uniq);
        for (int32_t t : {61, 62, 63, 64, 65, 66, 71, 72, 73, 74, 75, 76, 77, 78}) h.push_back(t);
        pd::filler(h, 5u, uniq);
        for (int32_t t : {61, 62, 63, 64, 65, 66}) h.push_back(t);
        std::array<int32_t, kMaxDraftTokens> c8{}, c6{};
        CHECK(pd::look(h, {}, 15u, 0u, c8, kQ4P28MinMatch).n == 0u);  // the P28 lookup misses (only 6 tokens agree)
        const Qwen4P28Copy x6 = pd::look(h, {}, 15u, 0u, c6, kQ4P29MinMatch6);
        CHECK(x6.n == 15u && x6.match_len == 6u && x6.match_end == 9u && c6[0] == 71 && c6[7] == 78);  // the copy runs on into real history
        const int32_t d[3] = {71, 72, 99};  // DFlash2 agrees on the first two tokens
        Qwen4P29Merge m    = qwen4_p29_copy_merge(2, false, d, 3u, c8.data(), 0u, nullptr, 0u, 0u, c6.data(), x6.n, 15u);
        CHECK(m.kind == Qwen4P28Kind::Whole && m.six_gram && m.count == 15u && m.ids[7] == 78);
        const int32_t d1[3] = {71, 99, 73};
        m = qwen4_p29_copy_merge(2, false, d1, 3u, c8.data(), 0u, nullptr, 0u, 0u, c6.data(), x6.n, 15u);
        CHECK(m.kind == Qwen4P28Kind::None && m.count == 3u);
    }

    // ---- PARITY: toy file-edit decode loop, spec=off == P29 in every mode ---------------------------------------------------------------
    {
        pd::SimStats st[3]{};
        bool         ok = true;
        for (int mode = 0; mode <= 2; ++mode) {
            for (uint64_t seed = 1u; seed <= 60u; ++seed) {
                const bool r = pd::run_sim(mode, seed, 160u + uint32_t(seed % 7u) * 20u, st[mode]);
                if (!r) std::fprintf(stderr, "  FAIL p29 parity mode %d seed %llu\n", mode, static_cast<unsigned long long>(seed));
                ok = ok && r;
            }
        }
        CHECK(ok);
        CHECK(st[0].whole > 0u && st[0].tail > 0u && st[0].triggers == 0u && st[0].cooled_steps == 0u);
        for (int mode = 1; mode <= 2; ++mode) {
            CHECK(st[mode].whole > 0u && st[mode].tail > 0u && st[mode].triggers > 0u && st[mode].cooled_steps > 0u &&
                  st[mode].cooled_windows > 0u && st[mode].tail_capped > 0u);
        }
        CHECK(st[1].whole6 == 0u && st[2].whole6 > 0u);
        std::printf("  spec=off == P29 (modes 0 / 1 / 2): whole %u / %u / %u, 6-gram %u, tail %u / %u / %u (capped %u / %u, long %u / %u), "
                    "cooldown triggers %u / %u, cooled steps %u / %u: %s\n",
                    st[0].whole, st[1].whole, st[2].whole, st[2].whole6, st[0].tail, st[1].tail, st[2].tail, st[1].tail_capped,
                    st[2].tail_capped, st[1].tail_long, st[2].tail_long, st[1].triggers, st[2].triggers, st[1].cooled_steps,
                    st[2].cooled_steps, ok ? "PASS" : "FAIL");
    }

    // ---- PIPE: eligibility ------------------------------------------------------------------------------------------------------------
    {
        bool ok = true;
        for (int mode = 0; mode <= 2; ++mode) {
            for (uint32_t bits = 0u; bits < 32u; ++bits) {
                const bool p18 = bits & 1u, fin = bits & 2u, one = bits & 4u, greedy = bits & 8u, hold = bits & 16u;
                ok = ok && qwen4_p29_early_ingest(mode, p18, fin) == (!fin && (mode >= 1 || p18));
                for (const bool def : {false, true}) {
                    const bool e = qwen4_p29_prefetch_eligible(mode, one, greedy, fin, hold, def);
                    ok = ok && e == (mode == 2 && one && greedy && !fin && !hold && def);
                }
            }
        }
        CHECK(ok);
        // the documented examples
        CHECK(!qwen4_p29_early_ingest(0, false, false) && qwen4_p29_early_ingest(0, true, false) && !qwen4_p29_early_ingest(0, true, true));
        CHECK(qwen4_p29_early_ingest(1, false, false) && qwen4_p29_early_ingest(2, false, false) && !qwen4_p29_early_ingest(1, false, true) &&
              !qwen4_p29_early_ingest(2, true, true));
        CHECK(qwen4_p29_prefetch_eligible(2, true, true, false, false, true));
        CHECK(!qwen4_p29_prefetch_eligible(1, true, true, false, false, true) && !qwen4_p29_prefetch_eligible(0, true, true, false, false, true));
        CHECK(!qwen4_p29_prefetch_eligible(2, false, true, false, false, true));  // B >= 2
        CHECK(!qwen4_p29_prefetch_eligible(2, true, false, false, false, true));  // sampled
        CHECK(!qwen4_p29_prefetch_eligible(2, true, true, true, false, true));    // finishing
        CHECK(!qwen4_p29_prefetch_eligible(2, true, true, false, true, true));    // hold: the next proposal is bypassed
        CHECK(!qwen4_p29_prefetch_eligible(2, true, true, false, false, false));  // drafter cannot enqueue
        static_assert(qwen4_p29_prefetch_eligible(2, true, true, false, false, true) && !qwen4_p29_early_ingest(2, true, true));
    }

    // ---- PIPE: prefetch ticket ---------------------------------------------------------------------------------------------------------
    {
        Qwen4P29PrefetchTicket tk{};
        CHECK(!tk.valid);
        // an unarmed ticket matches nothing, not even the all-zero key it holds
        CHECK(!tk.ticket_matches(0u, 0, 0u, 0u, 0.0f, false));
        tk.arm(1u, 4242, 777u, 7u, 0.15f, false);
        CHECK(tk.valid && tk.slot == 1u && tk.anchor == 4242 && tk.pos0 == 777u && tk.k == 7u && tk.cut == 0.15f && !tk.ignore_eos);
        CHECK(tk.ticket_matches(1u, 4242, 777u, 7u, 0.15f, false));
        // every single field mismatching alone fails (and does not consume: `ticket_matches` is const)
        CHECK(!tk.ticket_matches(0u, 4242, 777u, 7u, 0.15f, false));   // slot
        CHECK(!tk.ticket_matches(2u, 4242, 777u, 7u, 0.15f, false));
        CHECK(!tk.ticket_matches(1u, 4241, 777u, 7u, 0.15f, false));   // anchor
        CHECK(!tk.ticket_matches(1u, -4242, 777u, 7u, 0.15f, false));
        CHECK(!tk.ticket_matches(1u, 4242, 776u, 7u, 0.15f, false));   // pos0
        CHECK(!tk.ticket_matches(1u, 4242, 778u, 7u, 0.15f, false));
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 6u, 0.15f, false));   // k
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 8u, 0.15f, false));
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 7u, 0.10f, false));   // cut
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 7u, 0.30f, false));
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 7u, 0.0f, false));
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 7u, std::nextafter(0.15f, 1.0f), false));
        CHECK(!tk.ticket_matches(1u, 4242, 777u, 7u, 0.15f, true));    // ignore_eos
        CHECK(tk.valid && tk.ticket_matches(1u, 4242, 777u, 7u, 0.15f, false));
        // take: a mismatch consumes (invalidates) the ticket ...
        CHECK(!tk.take(1u, 4242, 777u, 8u, 0.15f, false));
        CHECK(!tk.valid && !tk.ticket_matches(1u, 4242, 777u, 7u, 0.15f, false));
        // ... a match consumes it too (single shot)
        tk.arm(3u, -5, 0u, 15u, 0.0f, true);
        CHECK(tk.take(3u, -5, 0u, 15u, 0.0f, true));
        CHECK(!tk.valid && !tk.take(3u, -5, 0u, 15u, 0.0f, true));
        // clear resets every field
        tk.arm(9u, 9, 9u, 9u, 0.9f, true);
        tk.clear();
        CHECK(!tk.valid && tk.slot == 0u && tk.anchor == 0 && tk.pos0 == 0u && tk.k == 0u && tk.cut == 0.0f && !tk.ignore_eos);
        CHECK(!tk.ticket_matches(9u, 9, 9u, 9u, 0.9f, true) && !tk.ticket_matches(0u, 0, 0u, 0u, 0.0f, false));
        // re-arming overwrites the previous guess
        tk.arm(1u, 1, 1u, 1u, 0.05f, false);
        tk.arm(2u, 2, 2u, 2u, 0.10f, true);
        CHECK(!tk.ticket_matches(1u, 1, 1u, 1u, 0.05f, false) && tk.ticket_matches(2u, 2, 2u, 2u, 0.10f, true));
        // invalidate_slot: only the ticket's own slot
        tk.invalidate_slot(1u);
        CHECK(tk.valid);
        tk.invalidate_slot(2u);
        CHECK(!tk.valid);
        tk.invalidate_slot(2u);  // idempotent on an unarmed ticket
        CHECK(!tk.valid);
        // the first slot / extreme values
        tk.arm(0u, std::numeric_limits<int32_t>::min(), std::numeric_limits<uint32_t>::max(), 0u, 0.0f, false);
        CHECK(tk.ticket_matches(0u, std::numeric_limits<int32_t>::min(), std::numeric_limits<uint32_t>::max(), 0u, 0.0f, false));
        CHECK(tk.ticket_matches(0u, std::numeric_limits<int32_t>::min(), std::numeric_limits<uint32_t>::max(), 0u, -0.0f, false));  // -0 == 0
        // NaN never matches (a NaN cut is never a valid guess), and a NaN ticket is simply dropped by `take`
        tk.arm(1u, 1, 1u, 7u, std::nanf(""), false);
        CHECK(!tk.ticket_matches(1u, 1, 1u, 7u, std::nanf(""), false) && !tk.ticket_matches(1u, 1, 1u, 7u, 0.0f, false));
        CHECK(!tk.take(1u, 1, 1u, 7u, std::nanf(""), false) && !tk.valid);
        // a typical step: arm for (slot, bonus token, committed length, guessed k / cut), next draft() asks with the real values
        tk.arm(1u, 1234, 900u, 7u, 0.15f, false);
        CHECK(tk.take(1u, 1234, 900u, 7u, 0.15f, false));  // guess was right: reuse the prefetched proposal
        tk.arm(1u, 1234, 900u, 7u, 0.15f, false);
        CHECK(!tk.take(1u, 1234, 900u, 3u, 0.0f, false));  // gate went shallow: drop it and propose normally
        static_assert([] {
            Qwen4P29PrefetchTicket t;
            t.arm(1u, 2, 3u, 4u, 0.5f, true);
            const bool a = t.ticket_matches(1u, 2, 3u, 4u, 0.5f, true);
            const bool b = t.take(1u, 2, 3u, 5u, 0.5f, true);
            return a && !b && !t.valid;
        }());
        static_assert(!Qwen4P29PrefetchTicket{}.valid);
    }

    // ---- leave no override behind ------------------------------------------------------------------------------------------------------
    qwen4_set_df_gate_p29_override_for_test(-1);
    qwen4_set_df_adapt_cut_p29_override_for_test(-1);
    qwen4_set_df_copy_hyb_p29_override_for_test(-1);
    qwen4_set_df_pipe_p29_override_for_test(-1);
    CHECK(qwen4_df_gate_p29_enabled() == qwen4_p27_flag_on(std::getenv("MAGNETO_Q4_DF_GATE_P29")));
    CHECK(qwen4_df_adapt_cut_p29_mode() == qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_ADAPT_CUT_P29"), 0));
    CHECK(qwen4_df_copy_hyb_p29_mode() == qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_COPY_HYB_P29"), 2));
    CHECK(qwen4_df_pipe_p29_mode() == qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_PIPE_P29"), 0));

    const bool pass = g_fail == fail0;
    std::printf("[p29] %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
