// models/qwen4/tests/test_p29w4_spec_policy.inc -- [P29-W4] DFlash2 speculation policy: bucket-aware adaptive verify depth
// (MAGNETO_Q4_DF_BUCKET_P29W4 + _TAU_LOW_P29W4 / _TAU_R2_P29W4), its mode-2 ADAPT_K / CHAIN2 default-on folding into the P27 getters,
// and the MAGNETO_Q4_DF_COPY_HYB_P29 default 2. Helpers: qwen4_verify_util.hpp ("[P29-W4]" sections).
//
// CPU ONLY (no /dev/kfd, no HIP). Not a standalone TU and it #includes nothing: it uses what `test_qwen4_cpu.cpp` already provides at
// file scope: CHECK, g_fail, `using namespace magneto` / `magneto::qwen4`, "../src/qwen4_verify_util.hpp", <algorithm>, <array>,
// <cmath>, <cstdint>, <cstdio>, <cstdlib>.
//
// Wiring (coordinator, models/qwen4/tests/test_qwen4_cpu.cpp, 2 lines):
//
//     #include "test_p29w4_spec_policy.inc"     // file scope, right after `#include "test_p29_spec_policy.inc"`
//     CHECK(qwen4_p29w4_spec_policy_test());     // in main(), right after `CHECK(qwen4_p29_spec_policy_test());`
//
// Asserts:
//   KNOBS.  `qwen4_p29w4_parse_mode` / `qwen4_p29w4_parse_tau` / `qwen4_p29w4_env_tri` tables; the bucket override round trip (-1 = env /
//           default, 0 / 1 / 2 pass through, out of range == unset); tau getters == parser(getenv); COPY_HYB_P29 default == 2; the
//           mode-2 folding of `qwen4_df_adapt_k_p27` / `qwen4_df_chain2_p27` / `qwen4_df_chain2_tau_p27` (explicit "0" env wins, test
//           overrides win over everything). Every override touched is reset to -1 at the end.
//   DEPTH.  `qwen4_p29w4_adapt_depth` vs an independent reference over random prefix-product confidences x boundary taus (exact cum
//           values and their float neighbours, 0, negative, NaN, > 1) x every m in [0, 15] x m_min in {0 .. 16}: bounds (0 iff m == 0,
//           else lo <= r <= m), never 4 / 5 / 6 when m >= 7, monotone non-increasing in each tau and non-decreasing in every p_r, the
//           R = 8 bucket (cum[2] >= tau_low) lands in [7, 15]; `qwen4_p29w4_verify_depth` mode <= 0 == `qwen4_p27_adapt_depth` bit for
//           bit and mode >= 1 == the bucket depth.
// Not covered here (needs the real drafter + target on tatooine): end-to-end spec=off == spec=dflash parity under each bucket mode,
// tok/s A/B of the bucket thresholds.

namespace p29w4_spec_policy_detail {

struct Rng {
    uint64_t s;
    constexpr uint32_t next() noexcept {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 32);
    }
    constexpr float unit() noexcept { return float(next() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
    constexpr uint32_t below(uint32_t n) noexcept { return n == 0u ? 0u : next() % n; }
};

// cum = prefix products of p_chain (non-increasing for p in [0, 1]); rows beyond `rows` stay zero.
constexpr Qwen4P27Conf make_conf(const std::array<float, kQ4P27MaxRows>& p, uint32_t rows) noexcept {
    Qwen4P27Conf c{};
    c.rows    = rows;
    float acc = 1.0f;
    for (uint32_t r = 0u; r < rows && r < kQ4P27MaxRows; ++r) {
        c.p_chain[r] = p[r];
        acc *= p[r];
        c.cum[r] = acc;
    }
    return c;
}

// Independent reference of the spec (written as "candidate list, then tail scan" rather than the early-return form).
inline uint32_t ref_depth(const Qwen4P27Conf& c, uint32_t m, uint32_t m_min, float tau_low, float tau_r2) noexcept {
    if (m == 0u) return 0u;
    const uint32_t lo  = std::min<uint32_t>(std::max<uint32_t>(m_min, 1u), m);
    uint32_t       out = m;
    if (c.rows != 0u) {
        bool fast = false;
        for (uint32_t d = 2u; d <= 3u && !fast; ++d) {
            if (lo <= d && m >= d && c.rows >= d && c.cum[d - 1u] < tau_low) {
                out  = d;
                fast = true;
            }
        }
        if (!fast && m > 7u) {
            const uint32_t known = std::min(c.rows, m);
            for (uint32_t r = 7u; r < known; ++r) {
                if (c.cum[r] < tau_r2) {
                    out = r;
                    break;
                }
            }
        }
    }
    return std::clamp(out, lo, m);
}

inline std::array<float, kQ4P27MaxRows> random_p(Rng& g) noexcept {
    std::array<float, kQ4P27MaxRows> p{};
    const uint32_t                   style = g.below(5u);
    for (float& x : p) {
        const float u = g.unit();
        switch (style) {
            case 0: x = u; break;                                       // anything
            case 1: x = 1.0f - 0.08f * u; break;                        // confident run (deep R = 8 bucket)
            case 2: x = u < 0.15f ? 0.05f * u : 0.9f + 0.1f * u; break;  // mostly confident, a few cliffs
            case 3: x = std::sqrt(u); break;
            default: x = u < 0.1f ? 0.0f : (u > 0.9f ? 1.0f : u); break;  // exact 0 / 1 values
        }
    }
    return p;
}

// Boundary taus for `c`: fixed values plus every cum value and its two float neighbours.
inline uint32_t boundary_taus(const Qwen4P27Conf& c, std::array<float, 3u * kQ4P27MaxRows + 12u>& t) noexcept {
    uint32_t n = 0u;
    for (const float f : {std::nanf(""), -1.0f, 0.0f, 1e-30f, 0.15f, 0.25f, 0.5f, 0.8f, 1.0f, 2.0f}) t[n++] = f;
    for (uint32_t r = 0u; r < c.rows; ++r) {
        t[n++] = c.cum[r];
        t[n++] = std::nextafter(c.cum[r], -1.0f);
        t[n++] = std::nextafter(c.cum[r], 2.0f);
    }
    return n;
}

inline bool is_mid_bucket(uint32_t d) noexcept { return d >= 4u && d <= 6u; }

}  // namespace p29w4_spec_policy_detail

[[maybe_unused]] static bool qwen4_p29w4_spec_policy_test() {
    namespace pd    = p29w4_spec_policy_detail;
    const int fail0 = g_fail;
    std::printf("[p29w4] spec policy: bucket-aware adaptive depth / mode-2 knob folding / copy_hyb default (CPU)\n");

    // ---- KNOBS ---------------------------------------------------------------------------------------------------------------
    static_assert(kQ4P29W4DefTauLow == 0.15f && kQ4P29W4DefTauR2 == 0.25f && kQ4P29W4DefTauChain2 == 0.80f);
    static_assert(kQ4P29W4FastBucketMax == 3u && kQ4P29W4BaseBucket == 7u);
    static_assert(qwen4_p29w4_parse_mode(nullptr) == 1 && qwen4_p29w4_parse_mode("") == 1 && qwen4_p29w4_parse_mode("0") == 0 &&
                  qwen4_p29w4_parse_mode("1") == 1 && qwen4_p29w4_parse_mode("2") == 2 && qwen4_p29w4_parse_mode("3") == 1 &&
                  qwen4_p29w4_parse_mode("02") == 1 && qwen4_p29w4_parse_mode("-1") == 1 && qwen4_p29w4_parse_mode("on") == 1);
    static_assert(qwen4_p29w4_parse_tau(nullptr, 0.15f) == 0.15f && qwen4_p29w4_parse_tau("", 0.15f) == 0.15f &&
                  qwen4_p29w4_parse_tau("0.3", 0.15f) == 0.3f && qwen4_p29w4_parse_tau(".25", 0.15f) == 0.25f &&
                  qwen4_p29w4_parse_tau("0", 0.15f) == 0.0f && qwen4_p29w4_parse_tau("1", 0.15f) == 1.0f &&
                  qwen4_p29w4_parse_tau("1.5", 0.15f) == 1.0f && qwen4_p29w4_parse_tau("7", 0.15f) == 1.0f &&
                  qwen4_p29w4_parse_tau("-0.2", 0.15f) == 0.15f && qwen4_p29w4_parse_tau("abc", 0.15f) == 0.15f &&
                  qwen4_p29w4_parse_tau(".", 0.15f) == 0.15f && qwen4_p29w4_parse_tau("0.1.2", 0.15f) == 0.15f &&
                  qwen4_p29w4_parse_tau("0.1234567891", 0.15f) == 0.15f);
    static_assert(qwen4_p29w4_env_tri(nullptr) == -1 && qwen4_p29w4_env_tri("") == -1 && qwen4_p29w4_env_tri("0") == 0 &&
                  qwen4_p29w4_env_tri("00") == 0 && qwen4_p29w4_env_tri("1") == 1 && qwen4_p29w4_env_tri("yes") == 1);
    static_assert(detail_p29w4::norm_mode_override(-1) == -1 && detail_p29w4::norm_mode_override(-5) == -1 &&
                  detail_p29w4::norm_mode_override(0) == 0 && detail_p29w4::norm_mode_override(1) == 1 &&
                  detail_p29w4::norm_mode_override(2) == 2 && detail_p29w4::norm_mode_override(3) == -1);
    // COPY_HYB_P29 default is 2 (the generic parse_mode default stays 1 for the other P29 knobs).
    static_assert(qwen4_p29_parse_mode(nullptr, 2) == 2 && qwen4_p29_parse_mode("", 2) == 2 && qwen4_p29_parse_mode("1", 2) == 1 &&
                  qwen4_p29_parse_mode("0", 2) == 0 && qwen4_p29_parse_mode("x", 2) == 2 && qwen4_p29_parse_mode(nullptr) == 1);
    {
        qwen4_set_df_copy_hyb_p29_override_for_test(-1);
        const char* env = std::getenv("MAGNETO_Q4_DF_COPY_HYB_P29");
        CHECK(qwen4_df_copy_hyb_p29_mode() == qwen4_p29_parse_mode(env, 2));
        if (env == nullptr) CHECK(qwen4_df_copy_hyb_p29_mode() == 2);
    }

    const int bucket_env = qwen4_p29w4_parse_mode(std::getenv("MAGNETO_Q4_DF_BUCKET_P29W4"));
    qwen4_set_df_bucket_p29w4_override_for_test(-1);
    CHECK(qwen4_df_bucket_p29w4_mode() == bucket_env);
    for (int m = 0; m <= 2; ++m) {
        qwen4_set_df_bucket_p29w4_override_for_test(m);
        CHECK(qwen4_df_bucket_p29w4_mode() == m);
    }
    for (const int bad : {3, 99, -2, -2147483647}) {
        qwen4_set_df_bucket_p29w4_override_for_test(2);
        qwen4_set_df_bucket_p29w4_override_for_test(bad);
        CHECK(qwen4_df_bucket_p29w4_mode() == bucket_env);
    }
    CHECK(qwen4_df_bucket_tau_low_p29w4() ==
          qwen4_p29w4_parse_tau(std::getenv("MAGNETO_Q4_DF_BUCKET_TAU_LOW_P29W4"), kQ4P29W4DefTauLow));
    CHECK(qwen4_df_bucket_tau_r2_p29w4() ==
          qwen4_p29w4_parse_tau(std::getenv("MAGNETO_Q4_DF_BUCKET_TAU_R2_P29W4"), kQ4P29W4DefTauR2));
    CHECK(qwen4_df_bucket_tau_low_p29w4() >= 0.0f && qwen4_df_bucket_tau_low_p29w4() <= 1.0f);
    CHECK(qwen4_df_bucket_tau_r2_p29w4() >= 0.0f && qwen4_df_bucket_tau_r2_p29w4() <= 1.0f);

    // Mode-2 folding: unset / empty ADAPT_K / CHAIN2 env => ON under bucket 2 only; an explicit env value (incl. "0") always decides.
    {
        qwen4_set_df_adapt_k_p27_override_for_test(-1);
        qwen4_set_df_chain2_p27_override_for_test(-1);
        const int   a_env  = qwen4_p29w4_env_tri(std::getenv("MAGNETO_Q4_DF_ADAPT_K_P27"));
        const int   c_env  = qwen4_p29w4_env_tri(std::getenv("MAGNETO_Q4_DF_CHAIN2_P27"));
        const float t2_env = qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_DF_CHAIN2_TAU_P27"), -1.0f);
        for (int b = 0; b <= 2; ++b) {
            qwen4_set_df_bucket_p29w4_override_for_test(b);
            const bool a_want = a_env >= 0 ? a_env != 0 : b >= 2;
            const bool c_want = a_want && (c_env >= 0 ? c_env != 0 : b >= 2);
            CHECK(qwen4_df_adapt_k_p27() == a_want);
            CHECK(qwen4_df_chain2_p27() == c_want);
            const float t_want = t2_env >= 0.0f ? t2_env : (b >= 2 ? kQ4P29W4DefTauChain2 : kQ4P27DefTauChain2);
            CHECK(qwen4_df_chain2_tau_p27() == t_want);
            if (b < 2 && a_env < 0) CHECK(!qwen4_df_adapt_k_p27());  // modes 0 / 1 never change the opt-in default
        }
        // Test overrides beat the mode-2 default in both directions.
        qwen4_set_df_bucket_p29w4_override_for_test(2);
        qwen4_set_df_adapt_k_p27_override_for_test(0);
        CHECK(!qwen4_df_adapt_k_p27() && !qwen4_df_chain2_p27());
        qwen4_set_df_adapt_k_p27_override_for_test(1);
        qwen4_set_df_chain2_p27_override_for_test(0);
        CHECK(qwen4_df_adapt_k_p27() && !qwen4_df_chain2_p27());
        qwen4_set_df_bucket_p29w4_override_for_test(0);
        qwen4_set_df_chain2_p27_override_for_test(1);
        CHECK(qwen4_df_adapt_k_p27() && qwen4_df_chain2_p27());
        qwen4_set_df_adapt_k_p27_override_for_test(-1);
        qwen4_set_df_chain2_p27_override_for_test(-1);
        qwen4_set_df_bucket_p29w4_override_for_test(-1);
    }
    std::printf("  knobs / overrides / mode-2 folding / copy_hyb default 2: done\n");

    // ---- DEPTH: hand cases (constexpr) -----------------------------------------------------------------------------------------
    static_assert([] {
        std::array<float, kQ4P27MaxRows> p{};
        for (float& x : p) x = 1.0f;
        const Qwen4P27Conf all1 = pd::make_conf(p, kQ4P27MaxRows);
        bool ok = qwen4_p29w4_adapt_depth(all1, 0u, 2u, 0.15f, 0.25f) == 0u;
        ok      = ok && qwen4_p29w4_adapt_depth(all1, 15u, 2u, 0.15f, 0.25f) == 15u;   // fully confident: untouched
        ok      = ok && qwen4_p29w4_adapt_depth(Qwen4P27Conf{}, 9u, 2u, 0.15f, 0.25f) == 9u;  // no table
        p[1]                    = 0.1f;  // cum[1] = 0.1 < 0.15 => fast bucket 2
        const Qwen4P27Conf c2   = pd::make_conf(p, kQ4P27MaxRows);
        ok = ok && qwen4_p29w4_adapt_depth(c2, 15u, 2u, 0.15f, 0.25f) == 2u;
        ok = ok && qwen4_p29w4_adapt_depth(c2, 15u, 3u, 0.15f, 0.25f) == 3u;  // lo = 3: candidate 3 (cum[2] = 0.1)
        ok = ok && qwen4_p29w4_adapt_depth(c2, 15u, 4u, 0.15f, 0.25f) == 7u;  // lo = 4: no fast bucket; cum[7] = 0.1 < 0.25 => 7
        ok = ok && qwen4_p29w4_adapt_depth(c2, 15u, 9u, 0.15f, 0.25f) == 9u;  // ... clamped up to lo
        p[1]                    = 0.5f;
        p[2]                    = 0.2f;  // cum = 1, .5, .1 => fast bucket 3
        const Qwen4P27Conf c3   = pd::make_conf(p, kQ4P27MaxRows);
        ok = ok && qwen4_p29w4_adapt_depth(c3, 15u, 2u, 0.15f, 0.25f) == 3u;
        ok = ok && qwen4_p29w4_adapt_depth(c3, 6u, 2u, 0.15f, 0.25f) == 3u;
        ok = ok && qwen4_p29w4_adapt_depth(c3, 2u, 2u, 0.15f, 0.25f) == 2u;
        p[2]                    = 1.0f;
        p[9]                    = 0.4f;  // cum = 1, .5, .5 ... .5, .2 (row 9) => tail cut at 9 (R = 10)
        const Qwen4P27Conf ct   = pd::make_conf(p, kQ4P27MaxRows);
        ok = ok && qwen4_p29w4_adapt_depth(ct, 15u, 2u, 0.15f, 0.25f) == 9u;
        ok = ok && qwen4_p29w4_adapt_depth(ct, 9u, 2u, 0.15f, 0.25f) == 9u;
        ok = ok && qwen4_p29w4_adapt_depth(ct, 6u, 2u, 0.15f, 0.25f) == 6u;      // m <= 7 stays whole
        ok = ok && qwen4_p29w4_adapt_depth(ct, 15u, 2u, 0.15f, 0.6f) == 7u;      // tau_r2 above every tail cum => 7, never 4 .. 6
        ok = ok && qwen4_p29w4_adapt_depth(ct, 15u, 2u, 0.15f, 0.0f) == 15u;     // tau_r2 = 0 never trims
        return ok;
    }());
    {  // the same cases at run time (plus NaN taus and a short table)
        std::array<float, kQ4P27MaxRows> p{};
        for (float& x : p) x = 1.0f;
        p[1]                  = 0.1f;
        const Qwen4P27Conf c2 = pd::make_conf(p, kQ4P27MaxRows);
        CHECK(qwen4_p29w4_adapt_depth(c2, 15u, 2u, 0.15f, 0.25f) == 2u);
        CHECK(qwen4_p29w4_adapt_depth(c2, 15u, 3u, 0.15f, 0.25f) == 3u);
        CHECK(qwen4_p29w4_adapt_depth(c2, 15u, 4u, 0.15f, 0.25f) == 7u);  // lo = 4: fast buckets barred, tail row 7 cum 0.1 < 0.25
        CHECK(qwen4_p29w4_adapt_depth(c2, 15u, 9u, 0.15f, 0.25f) == 9u);  // ... clamped up to lo
        CHECK(qwen4_p29w4_adapt_depth(c2, 1u, 2u, 0.15f, 0.25f) == 1u);
        p[1]                  = 0.5f;
        p[2]                  = 0.2f;
        const Qwen4P27Conf c3 = pd::make_conf(p, kQ4P27MaxRows);
        CHECK(qwen4_p29w4_adapt_depth(c3, 15u, 2u, 0.15f, 0.25f) == 3u);
        CHECK(qwen4_p29w4_adapt_depth(c3, 6u, 2u, 0.15f, 0.25f) == 3u);
        CHECK(qwen4_p29w4_adapt_depth(c3, 2u, 2u, 0.15f, 0.25f) == 2u);
        p[2]                  = 1.0f;
        p[9]                  = 0.4f;
        const Qwen4P27Conf ct = pd::make_conf(p, kQ4P27MaxRows);
        CHECK(qwen4_p29w4_adapt_depth(ct, 15u, 2u, 0.15f, 0.25f) == 9u);
        CHECK(qwen4_p29w4_adapt_depth(ct, 6u, 2u, 0.15f, 0.25f) == 6u);
        CHECK(qwen4_p29w4_adapt_depth(ct, 15u, 2u, 0.15f, 0.6f) == 7u);
        CHECK(qwen4_p29w4_adapt_depth(ct, 15u, 2u, 0.15f, 0.0f) == 15u);
        CHECK(qwen4_p29w4_adapt_depth(ct, 15u, 2u, std::nanf(""), std::nanf("")) == 15u);
        const Qwen4P27Conf short_tab = pd::make_conf(p, 8u);  // rows 0 .. 7 known, all >= 0.25 => keep m
        CHECK(qwen4_p29w4_adapt_depth(short_tab, 15u, 2u, 0.15f, 0.25f) == 15u);
        CHECK(qwen4_p29w4_adapt_depth(Qwen4P27Conf{}, 9u, 2u, 0.15f, 0.25f) == 9u);
    }

    // ---- DEPTH: random sweep x boundary taus -----------------------------------------------------------------------------------
    {
        pd::Rng                                      g{0x9E3779B97F4A7C15ull};
        std::array<float, 3u * kQ4P27MaxRows + 12u> taus{};
        const uint32_t                               m_mins[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 16u};
        uint64_t n_eval = 0u, n_fast = 0u, n_tail = 0u, n_mid_m = 0u;
        int      bad_ref = 0, bad_bound = 0, bad_mid = 0, bad_tau = 0, bad_p = 0, bad_tail = 0, bad_legacy = 0;
        for (uint32_t it = 0u; it < 240u; ++it) {
            const auto     p    = pd::random_p(g);
            const uint32_t rows = (it % 7u == 0u) ? g.below(kQ4P27MaxRows + 1u) : kQ4P27MaxRows;
            const Qwen4P27Conf c = pd::make_conf(p, rows);
            const uint32_t nt = pd::boundary_taus(c, taus);
            // p-perturbation: raise one row's p (cum' >= cum element-wise).
            auto           p_up = p;
            const uint32_t ru   = g.below(kQ4P27MaxRows);
            p_up[ru]            = p_up[ru] + (1.0f - p_up[ru]) * g.unit();
            const Qwen4P27Conf c_up = pd::make_conf(p_up, rows);
            for (uint32_t m = 0u; m <= kQ4MaxSpecRows; ++m) {
                for (const uint32_t mm : m_mins) {
                    const uint32_t lo = m == 0u ? 0u : std::min(std::max(mm, 1u), m);
                    for (uint32_t i = 0u; i < nt; i += (it % 3u == 0u ? 1u : 3u)) {
                        const float tl = taus[i];
                        const float tr = taus[(i * 7u + it) % nt];
                        const uint32_t d = qwen4_p29w4_adapt_depth(c, m, mm, tl, tr);
                        ++n_eval;
                        if (d != pd::ref_depth(c, m, mm, tl, tr)) ++bad_ref;
                        if ((m == 0u) != (d == 0u) || (m > 0u && (d < lo || d > m))) ++bad_bound;
                        if (m >= 7u && pd::is_mid_bucket(d)) ++bad_mid;
                        if (m >= 4u && m <= 6u && d >= 4u && d < m) ++n_mid_m;  // m in 4..6: only m itself or a fast bucket
                        if (d >= 2u && d <= 3u && d < m) ++n_fast;
                        if (d >= 7u && d < m) ++n_tail;
                        // R = 8 bucket: cum[2] >= tau_low (and cum[1] >= tau_low) keeps >= 7 rows of an m >= 7 draft, <= 15.
                        if (m >= 7u && rows >= 3u && c.cum[1] >= tl && c.cum[2] >= tl && mm <= 7u && (d < 7u || d > 15u)) ++bad_tail;
                        // monotone in each tau (skip NaN: no order).
                        for (uint32_t j = (i + it) % 9u; j < nt; j += 9u) {  // rotating subset of the boundary taus
                            const float t2 = taus[j];
                            if (std::isnan(t2) || std::isnan(tl) || std::isnan(tr)) continue;
                            if (t2 <= tl && qwen4_p29w4_adapt_depth(c, m, mm, t2, tr) < d) ++bad_tau;
                            if (t2 >= tl && qwen4_p29w4_adapt_depth(c, m, mm, t2, tr) > d) ++bad_tau;
                            if (t2 <= tr && qwen4_p29w4_adapt_depth(c, m, mm, tl, t2) < d) ++bad_tau;
                            if (t2 >= tr && qwen4_p29w4_adapt_depth(c, m, mm, tl, t2) > d) ++bad_tau;
                        }
                        // monotone in p_r.
                        if (qwen4_p29w4_adapt_depth(c_up, m, mm, tl, tr) < d) ++bad_p;
                        // dispatcher: mode <= 0 == legacy bit for bit; mode >= 1 == bucket depth.
                        const float tt = taus[(i * 3u + 1u) % nt];
                        if (qwen4_p29w4_verify_depth(0, c, m, mm, tt, tl, tr) != qwen4_p27_adapt_depth(c, m, mm, tt)) ++bad_legacy;
                        if (qwen4_p29w4_verify_depth(-1, c, m, mm, tt, tl, tr) != qwen4_p27_adapt_depth(c, m, mm, tt)) ++bad_legacy;
                        if (qwen4_p29w4_verify_depth(1, c, m, mm, tt, tl, tr) != d) ++bad_legacy;
                        if (qwen4_p29w4_verify_depth(2, c, m, mm, tt, tl, tr) != d) ++bad_legacy;
                    }
                }
            }
        }
        CHECK(bad_ref == 0);
        CHECK(bad_bound == 0);
        CHECK(bad_mid == 0);
        CHECK(n_mid_m == 0u);
        CHECK(bad_tau == 0);
        CHECK(bad_p == 0);
        CHECK(bad_tail == 0);
        CHECK(bad_legacy == 0);
        CHECK(n_fast > 0u && n_tail > 0u);  // both trim kinds are exercised by the sweep
        std::printf("  depth sweep: %llu evals (fast trims %llu, tail trims %llu) ref=%d bound=%d mid=%d tau=%d p=%d tail=%d legacy=%d\n",
                    (unsigned long long)n_eval, (unsigned long long)n_fast, (unsigned long long)n_tail, bad_ref, bad_bound, bad_mid,
                    bad_tau, bad_p, bad_tail, bad_legacy);
    }

    // ---- leave no override behind ------------------------------------------------------------------------------------------------------
    qwen4_set_df_bucket_p29w4_override_for_test(-1);
    qwen4_set_df_adapt_k_p27_override_for_test(-1);
    qwen4_set_df_chain2_p27_override_for_test(-1);
    qwen4_set_df_copy_hyb_p29_override_for_test(-1);
    CHECK(qwen4_df_bucket_p29w4_mode() == bucket_env);
    CHECK(qwen4_df_copy_hyb_p29_mode() == qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_COPY_HYB_P29"), 2));

    const bool pass = g_fail == fail0;
    std::printf("[p29w4] %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
