// models/qwen4/tests/test_p27a_spec.inc -- [P27-A] confidence-adaptive DFlash2 speculation: per-step adaptive verify depth
// (MAGNETO_Q4_DF_ADAPT_K_P27), confidence-gated 2-block chain with a host-table Round-2 decision (MAGNETO_Q4_DF_CHAIN2_P27) and
// the compact conditional tree at a fixed, prewarmed node count (MAGNETO_Q4_DF_TREE_P27). Helpers: qwen4_verify_util.hpp [P27-A].
//
// TWO sections, selected by the including TU. Not a standalone TU and it #includes nothing.
//
// (1) CPU SECTION (default; no /dev/kfd, no HIP). Uses only what `test_qwen4_cpu.cpp` provides at file scope: CHECK,
//     `using namespace magneto::qwen4`, "../src/qwen4_dflash.hpp" (P23 knobs / overrides, Qwen4DFlashDrafter::p23_ / p27_chained_cap),
//     "../src/qwen4_graph.hpp" (Qwen4TreeSpec, qwen4_tree_finalize / _valid / _greedy_walk / _path / _win_contiguous),
//     "../src/qwen4_verify_util.hpp" (everything [P27-A]), <algorithm>, <array>, <cmath>, <cstdio>, <cstdint>, <cstring>, <vector>.
//     Wiring (coordinator, test_qwen4_cpu.cpp, 2 lines):
//
//         #include "test_p27a_spec.inc"        // file scope, next to `test_p23_w3_spec.inc`
//         p27a_spec_cpu_test();                // in main(), after test_p23_w3_spec_cpu()
//
// (2) GPU SECTION (`#define MAGNETO_P27A_SPEC_GPU_SECTION 1` before the include; this file #undefs it at its end). Included
//     INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`; helpers used: CHECK, gpu.st, sync, dalloc, dup, dl,
//     ::magneto::k_dflash::hip_launch_dflash_cand_select / DFlashSelectorLaunchArgs ("dflash_launchers.hpp", already included).
//     Wiring (coordinator, test_qwen4_kernels_gpu.cpp):
//
//         #define MAGNETO_P27A_SPEC_GPU_SECTION 1
//         #include "test_p27a_spec.inc"        // after `#include "test_p26_calib.inc"`
//         ...
//         p27a_spec_gpu_test();                // in main(), after test_p26_calib_property()
//
// Asserts (CPU):
//   KNOBS.   default-on flag rule, node-budget parse + clamp [4, 12], overrides (chain2 only with adapt on), p27_chained_cap follows
//            the P27 chain knob while p23_chained_cap stays P23-only, tau defaults (tau_trim above the default selector cut 0.30).
//   CONF.    qwen4_p27_row_conf: probabilities in [0, 1], uniform rows => 1/16, NaN / Inf logits sanitized, all-NaN row => uniform,
//            absent chain token => row minimum, duplicate ids owned by the first occurrence, out-of-vocab runner-ups skipped,
//            runner-ups sorted (prob desc, rank asc) and distinct from the chain token, cum = running product (non-increasing),
//            rows = min(n, cand_rows, 16), missing inputs => rows 0, softcap never changes the row argmax, deterministic.
//   ADAPT.   qwen4_p27_adapt_depth: bounds [min(max(m_min, 1), m), m], monotone non-increasing in tau and non-decreasing in every
//            p_r (random sweeps), exact threshold boundary (cum == tau kept), tau 0 / NaN / no table => m, m = 0 / 1, unknown tail.
//   CHAIN2.  qwen4_p27_r2_decide truth table; == the P23 probe MODEL (nk_probe >= k1 <=> prod conf >= tau) for k1 >= 2 when both
//            read the same per-step confidences (in production the probe reads the codebook-adjusted selector confidence).
//   TREE.    qwen4_p27_build_tree: no fork / weak runner-up / bad args => no tree; every built tree: exactly n_nodes nodes,
//            finalize + qwen4_tree_valid, chain prefix + runner-up LEAVES at fork rows <= 3, no duplicate siblings, in-vocab ids,
//            e_tree / value test consistent, deterministic; exact tau_split / tau_alt boundaries; n_nodes 4 .. 16 caps.
//   PARITY.  T = 0 bitwise trace equivalence on a deterministic toy target (hash LM) and a noisy drafter with top-16 tables:
//            spec=off == linear (untrimmed) == linear (P27 trim) == P27 tree (+ trim) over many seeds / thresholds / node budgets,
//            with trees and branch wins actually exercised; P27 trees never accept less than the linear chain would.
//   PLAN.    qwen4_p27_plan exhaustive truth table (T > 0 / B >= 2 / calibrating gate / non-pure / empty / no table => nothing);
//            sampled requests never speculate (qwen4_request_spec_allowed), so P27 never touches a T > 0 sampling stream.
//   BOUNDS.  prewarm mirrors (every trimmed R <= 1 + spec_rows is a warmed linear shape, the tree only at tree_prewarm_nodes),
//            qwen4_p27_spec_rows clamps (<= 15), full_record_partial / chain_accepted semantics.
// Asserts (GPU):
//   SELECTOR. DEGENERATE CASE ONLY: with zero hidden projection / codebooks the core candidate selector's scores == cand_base, so
//            its per-step confidence is the table softmax: for confidence profiles x taus, the selector's greedy ids are the host
//            rows' argmax (p_chain is the row maximum), its cum_cut stop position == the host cumulative-confidence count, the host
//            Round-2 decision == the P23 device probe gate (nk_probe >= k1), and qwen4_p27_adapt_depth(tau) == max(2, selector nk
//            at cum_cut = tau) (near-boundary products are skipped). With trained codebooks the selector adds a low-rank term, so
//            P27's target-head confidence and the selector's own confidence differ in production (not asserted here).
// Not covered here (needs the real drafter + target on tatooine): end-to-end spec=off == spec=dflash parity with the knobs 0 / 1 at
// TP = 1 / 2, HipGraph hit rate of the trimmed / tree / Round-2 keys, BetterBench tok/s A/B.

#if !defined(MAGNETO_P27A_SPEC_GPU_SECTION)  // ===================== CPU SECTION =====================

static_assert(qwen4_p27_flag_on(nullptr) && qwen4_p27_flag_on("") && qwen4_p27_flag_on("1") && !qwen4_p27_flag_on("0") &&
              !qwen4_p27_flag_on("00"));
static_assert(!qwen4_p27_opt_in_on(nullptr) && !qwen4_p27_opt_in_on("") && qwen4_p27_opt_in_on("1") &&
              !qwen4_p27_opt_in_on("0"));
static_assert(qwen4_p27_parse_nodes(nullptr) == kQ4P27TreeDefNodes && qwen4_p27_parse_nodes("") == kQ4P27TreeDefNodes &&
              qwen4_p27_parse_nodes("x") == kQ4P27TreeDefNodes && qwen4_p27_parse_nodes("1") == kQ4P27TreeMinNodes &&
              qwen4_p27_parse_nodes("10") == 10u && qwen4_p27_parse_nodes("99") == kQ4P27TreeMaxNodes);
static_assert(qwen4_p27_linear_rows_prewarmed(1u, 0u) && !qwen4_p27_linear_rows_prewarmed(2u, 0u) &&
              qwen4_p27_linear_rows_prewarmed(8u, 7u) && !qwen4_p27_linear_rows_prewarmed(9u, 7u) &&
              qwen4_p27_linear_rows_prewarmed(16u, 15u) && !qwen4_p27_linear_rows_prewarmed(17u, 16u));
static_assert(qwen4_p27_tree_nodes_prewarmed(8u, 8u) && !qwen4_p27_tree_nodes_prewarmed(9u, 8u) &&
              !qwen4_p27_tree_nodes_prewarmed(1u, 1u) && !qwen4_p27_tree_nodes_prewarmed(8u, 0u));
static_assert(qwen4_p27_spec_rows(7u, 0u, 0u) == 7u && qwen4_p27_spec_rows(7u, 14u, 0u) == 14u &&
              qwen4_p27_spec_rows(7u, 99u, 0u) == 15u && qwen4_p27_spec_rows(7u, 0u, 12u) == 11u &&
              qwen4_p27_spec_rows(3u, 0u, 99u) == 15u && qwen4_p27_spec_rows(15u, 0u, 8u) == 15u);
static_assert(qwen4_p27_chain_accepted(3u, true) == 2u && qwen4_p27_chain_accepted(3u, false) == 3u &&
              qwen4_p27_chain_accepted(0u, true) == 0u);
static_assert(kQ4P27DefTauTrim > 0.30f && kQ4P27TreeDefNodes <= 8u && kQ4P27TreeMaxNodes <= 12u);

namespace p27a_cpu {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x27A27A27ULL) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double   uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t((next() >> 33) % n); }
};

struct KnobGuard {
    ~KnobGuard() {
        qwen4_set_df_adapt_k_p27_override_for_test(-1);
        qwen4_set_df_chain2_p27_override_for_test(-1);
        qwen4_set_df_tree_p27_override_for_test(-1);
        qwen4_set_spec_boost_p23_override_for_test(-1);
        qwen4_set_spec_chain2_conf_p23_override_for_test(-1);
    }
};

// A conf with only p_chain / cum filled (adaptive-depth properties).
inline Qwen4P27Conf conf_from_p(const float* p, uint32_t rows) {
    Qwen4P27Conf c{};
    c.rows     = rows;
    double run = 1.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        run *= double(p[r]);
        c.p_chain[r] = p[r];
        c.cum[r]     = float(run);
    }
    return c;
}

// One top-16 row: `chain` at a random slot with logit `top`, an optional `runner` at `top - gap`, the rest distinct ids below.
inline void make_row(Rng& rng, uint32_t vocab, int32_t chain, int32_t runner, float top, float gap, int32_t* ids, float* lg) {
    std::array<int32_t, kQ4P27TopK> rid{};
    std::array<float, kQ4P27TopK>   rlg{};
    uint32_t                        n = 0u;
    rid[n]   = chain;
    rlg[n++] = top;
    if (runner >= 0 && runner != chain) {
        rid[n]   = runner;
        rlg[n++] = top - gap;
    }
    while (n < kQ4P27TopK) {
        const int32_t id  = int32_t(rng.below(vocab));
        bool          dup = false;
        for (uint32_t q = 0u; q < n && !dup; ++q) dup = rid[q] == id;
        if (dup) continue;
        rid[n]   = id;
        rlg[n++] = top - gap - 0.25f - float(rng.uni() * 4.0);
    }
    // random permutation: the table order must not matter beyond tie-breaking
    for (uint32_t i = kQ4P27TopK - 1u; i > 0u; --i) {
        const uint32_t j = rng.below(i + 1u);
        std::swap(rid[i], rid[j]);
        std::swap(rlg[i], rlg[j]);
    }
    for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
        ids[j] = rid[j];
        lg[j]  = rlg[j];
    }
}

// ---- toy deterministic target (greedy argmax after a context) and a noisy drafter with top-16 tables -------------------------
constexpr uint32_t kV = 61u;  // small vocab: runner-ups hit the target often enough to exercise branch wins

inline int32_t target_next(const std::vector<int32_t>& ctx) {
    uint64_t     h  = 0xCBF29CE484222325ULL ^ uint64_t(ctx.size());
    const size_t lo = ctx.size() > 3u ? ctx.size() - 3u : 0u;
    for (size_t i = lo; i < ctx.size(); ++i) {
        h ^= uint64_t(uint32_t(ctx[i])) + 0x9E37ULL;
        h *= 0x100000001B3ULL;
    }
    h ^= h >> 29;
    return int32_t(h % kV);
}

struct Draft {
    std::array<int32_t, kQ4P27MaxRows>               chain{};
    uint32_t                                         n = 0u;
    std::array<int32_t, kQ4P27MaxRows * kQ4P27TopK>  ids{};
    std::array<float, kQ4P27MaxRows * kQ4P27TopK>    lg{};
};

// k drafts after `ctx`: row r's truth = target after [ctx, chain[0..r)]; the chain token is the row's top-1 (greedy selector) and
// equals the truth with a per-row probability; a wrong chain token usually has the truth as its runner-up.
inline Draft make_draft(Rng& rng, const std::vector<int32_t>& ctx, uint32_t k) {
    Draft                d;
    std::vector<int32_t> cur = ctx;
    d.n                      = k;
    for (uint32_t r = 0u; r < k; ++r) {
        const int32_t truth  = target_next(cur);
        const double  q      = r == 0u ? 0.55 : 0.80;
        int32_t       chain  = truth;
        int32_t       runner = -1;
        if (rng.uni() >= q) {
            do {
                chain = int32_t(rng.below(kV));
            } while (chain == truth);
            runner = rng.uni() < 0.8 ? truth : -1;
        } else if (rng.uni() < 0.5) {
            runner = int32_t(rng.below(kV));
        }
        const float gap = 0.05f + float(rng.uni() * 3.0);
        make_row(rng, kV, chain, runner, 6.0f, gap, d.ids.data() + size_t(r) * kQ4P27TopK, d.lg.data() + size_t(r) * kQ4P27TopK);
        d.chain[r] = chain;
        cur.push_back(chain);
    }
    return d;
}

enum class Mode : uint32_t { Off = 0, Linear, Trim, Tree, TreeTrim };

struct SimStats {
    uint64_t steps = 0, trees = 0, branch_wins = 0, tree_acc = 0, tree_lin_acc = 0, trims = 0;
};

// Emits `want` tokens after `prompt` the way the engine does (one verify step at a time); returns them.
inline std::vector<int32_t> simulate(Mode mode, uint64_t seed, const std::vector<int32_t>& prompt, uint32_t want, float tau_trim,
                                     uint32_t nodes, SimStats* st) {
    Rng                  rng(seed);
    std::vector<int32_t> seq = prompt;
    const size_t         p0  = prompt.size();
    constexpr uint32_t   k   = 7u;
    while (seq.size() - p0 < want) {
        ++st->steps;
        if (mode == Mode::Off) {
            seq.push_back(target_next(seq));
            continue;
        }
        const Draft  d = make_draft(rng, seq, k);
        Qwen4P27Conf conf;
        const bool   ok = qwen4_p27_row_conf(d.chain.data(), d.n, d.ids.data(), d.lg.data(), d.n, 0.0f, kV, &conf);
        CHECK(ok && conf.rows == d.n);
        uint32_t m = d.n;
        if (mode == Mode::Trim || mode == Mode::TreeTrim) {
            const uint32_t mt = qwen4_p27_adapt_depth(conf, m, kQ4P27MinDepth, tau_trim);
            if (mt < m) ++st->trims;
            m = mt;
        }
        // acceptance of the WHOLE chain (prefix property: a window of m rows accepts min(a_full, m)); the tree reference too
        uint32_t             a_full = 0u;
        std::vector<int32_t> cur    = seq;
        while (a_full < d.n && target_next(cur) == d.chain[a_full]) cur.push_back(d.chain[a_full++]);
        const uint32_t a_lin = std::min(a_full, m);
        Qwen4P27Tree   tr;
        const bool   use_tree = (mode == Mode::Tree || mode == Mode::TreeTrim) &&
                              qwen4_p27_build_tree(seq.back(), d.chain.data(), d.n, conf, m, nodes, kQ4P27DefTauSplit,
                                                   kQ4P27DefTauAlt, kQ4P27FixedRows, &tr);
        if (use_tree) {
            Qwen4TreeSpec spec{};
            spec.num_nodes = tr.num_nodes;
            for (uint32_t i = 0u; i < tr.num_nodes; ++i) spec.parent[i] = tr.parent[i];
            CHECK(qwen4_tree_finalize(&spec) && qwen4_tree_valid(spec));
            // target argmax after every node's root path (node 0 = the anchor = seq.back())
            std::array<int32_t, kQ4MaxVerifyRows> target{};
            for (uint32_t i = 0u; i < tr.num_nodes; ++i) {
                std::array<uint32_t, kQ4MaxVerifyRows> path{};
                const uint32_t                         pl  = qwen4_tree_path(spec, i, path.data());
                std::vector<int32_t>                   ctx = seq;
                for (uint32_t j = 1u; j < pl; ++j) ctx.push_back(tr.tok[path[j]]);
                target[i] = target_next(ctx);
            }
            const Qwen4TreeWalk tw = qwen4_tree_greedy_walk(spec, tr.tok.data(), target.data());
            // ended on a runner-up <=> last accepted node index > chain_len (the engine's test; contiguity is not enough)
            const bool on_alt = tw.len > 1u && tw.win[tw.len - 1u] > tr.chain_len;
            ++st->trees;
            st->branch_wins += on_alt ? 1u : 0u;
            st->tree_acc += tw.len - 1u;
            // the chain part of a P27 tree is a chain prefix: accepted on it == the linear walk clamped to it
            st->tree_lin_acc += std::min(a_full, tr.chain_len);
            CHECK(qwen4_p27_chain_accepted(tw.len - 1u, on_alt) == std::min(a_full, tr.chain_len));
            // a runner-up wins only where the chain was rejected: exactly at row chain-accepted
            if (on_alt) CHECK(a_full == tw.len - 2u && tr.parent[tw.win[tw.len - 1u]] == int32_t(tw.len - 2u));
            for (uint32_t j = 1u; j < tw.len; ++j) seq.push_back(tr.tok[tw.win[j]]);
            seq.push_back(tw.bonus);
        } else {
            for (uint32_t i = 0u; i < a_lin; ++i) seq.push_back(d.chain[i]);
            seq.push_back(target_next(seq));
        }
    }
    using Diff = std::vector<int32_t>::difference_type;
    return std::vector<int32_t>(seq.begin() + Diff(p0), seq.begin() + Diff(p0 + want));
}

// Host model of the core selector's greedy stop on per-step confidences (cum_cut = tau, min_draft_k = 1, no EOS).
inline uint32_t probe_nk(const float* conf, uint32_t k, float tau) {
    float running = 1.0f;
    for (uint32_t s = 0u; s < k; ++s) {
        const float next = running * conf[s];
        if (s >= 1u && tau > 0.0f && next < tau) return s;
        running = next;
    }
    return k;
}

}  // namespace p27a_cpu

[[maybe_unused]] static void p27a_spec_cpu_test() {
    std::printf("[p27a] confidence-adaptive verify depth / host-table chain2 / compact conditional tree (CPU)\n");
    namespace pc = p27a_cpu;

    // ---------------------------------------------------------------------------------------------------------------- KNOBS
    {
        pc::KnobGuard g;
        qwen4_set_spec_boost_p23_override_for_test(0);  // P23 off: its own cap stays 0 whatever P27 does (test_p23_w3 relies on it)
        qwen4_set_df_adapt_k_p27_override_for_test(0);
        qwen4_set_df_chain2_p27_override_for_test(1);
        qwen4_set_df_tree_p27_override_for_test(0);
        CHECK(!qwen4_df_adapt_k_p27() && !qwen4_df_chain2_p27() && !qwen4_df_tree_p27());  // chain2 needs adapt on
        CHECK(Qwen4DFlashDrafter::p27_chained_cap(8u) == 0u && Qwen4DFlashDrafter::p23_chained_cap(8u) == 0u);
        qwen4_set_df_adapt_k_p27_override_for_test(7);
        qwen4_set_df_tree_p27_override_for_test(7);
        CHECK(qwen4_df_adapt_k_p27() && qwen4_df_chain2_p27() && qwen4_df_tree_p27());
        CHECK(Qwen4DFlashDrafter::p27_chained_cap(8u) == 14u);   // 2 (B - 1)
        CHECK(Qwen4DFlashDrafter::p27_chained_cap(16u) == 15u);  // capped at kQ4MaxSpecRows
        CHECK(Qwen4DFlashDrafter::p27_chained_cap(1u) == 0u);
        CHECK(Qwen4DFlashDrafter::p23_chained_cap(8u) == 0u);    // P27 never perturbs the P23 sizing
        qwen4_set_df_chain2_p27_override_for_test(0);
        CHECK(qwen4_df_adapt_k_p27() && !qwen4_df_chain2_p27() && Qwen4DFlashDrafter::p27_chained_cap(8u) == 0u);
        const float t = qwen4_df_adapt_tau_p27(), c2 = qwen4_df_chain2_tau_p27();
        const float sp = qwen4_df_tree_split_p27(), al = qwen4_df_tree_alt_p27();
        CHECK(t >= 0.0f && t <= 1.0f && c2 >= 0.0f && c2 <= 1.0f && sp >= 0.0f && sp <= 1.0f && al >= 0.0f && al <= 1.0f);
        const uint32_t nn = qwen4_df_tree_nodes_p27();
        CHECK(nn >= kQ4P27TreeMinNodes && nn <= kQ4P27TreeMaxNodes);
    }
    CHECK(qwen4_p23_parse_unit("0.40", -1.0f) == 0.40f && qwen4_p23_parse_unit("1.5", 0.40f) == 0.40f);
    std::printf("  knobs / overrides / chained cap / parse: done\n");

    // ----------------------------------------------------------------------------------------------------------------- CONF
    {
        const uint32_t                                 V = 1000u;
        std::array<int32_t, kQ4P27MaxRows * kQ4P27TopK> ids{};
        std::array<float, kQ4P27MaxRows * kQ4P27TopK>   lg{};
        std::array<int32_t, kQ4P27MaxRows>              ch{};
        // uniform rows: every probability 1/16, cum = 16^-(r+1), 3 runner-ups (rank order)
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
                ids[size_t(r) * kQ4P27TopK + j] = int32_t(r * 100u + j);
                lg[size_t(r) * kQ4P27TopK + j]  = 1.25f;
            }
            ch[r] = int32_t(r * 100u + 5u);
        }
        Qwen4P27Conf c;
        CHECK(qwen4_p27_row_conf(ch.data(), 4u, ids.data(), lg.data(), 4u, 0.0f, V, &c) && c.rows == 4u);
        bool ok = true;
        double run = 1.0;
        for (uint32_t r = 0u; r < 4u; ++r) {
            run *= 1.0 / 16.0;
            ok = ok && std::fabs(c.p_chain[r] - 1.0f / 16.0f) < 1e-6f && std::fabs(double(c.cum[r]) - run) < 1e-9 &&
                 c.n_alt[r] == kQ4P27MaxAltsPerRow && c.alt_id[size_t(r) * kQ4P27MaxAltsPerRow] == int32_t(r * 100u) &&
                 c.alt_id[size_t(r) * kQ4P27MaxAltsPerRow + 1u] == int32_t(r * 100u + 1u);
        }
        CHECK(ok);
        // uniform => adaptive depth collapses to the floor; with the floor 1 => 1
        CHECK(qwen4_p27_adapt_depth(c, 4u, kQ4P27MinDepth, 0.4f) == 2u && qwen4_p27_adapt_depth(c, 4u, 1u, 0.4f) == 1u);

        // NaN / Inf sanitized; an all-NaN row is uniform; the chain token absent => the row minimum
        for (uint32_t j = 0u; j < kQ4P27TopK; ++j) lg[j] = std::nanf("");
        lg[kQ4P27TopK + 0u] = HUGE_VALF;  // row 1: +Inf is treated like -1e30 (non-finite)
        lg[kQ4P27TopK + 1u] = 3.0f;
        ch[1]               = 77777;  // absent from row 1 (and out of vocab)
        CHECK(qwen4_p27_row_conf(ch.data(), 2u, ids.data(), lg.data(), 2u, 30.0f, V, &c) && c.rows == 2u);
        CHECK(std::fabs(c.p_chain[0] - 1.0f / 16.0f) < 1e-6f);  // all-NaN row => uniform
        // absent => the row minimum: the sanitized +Inf entry, ~0
        CHECK(std::isfinite(c.p_chain[1]) && c.p_chain[1] >= 0.0f && c.p_chain[1] < 1e-6f && c.cum[1] <= c.p_chain[1]);
        CHECK(c.alt_id[size_t(1u) * kQ4P27MaxAltsPerRow] == ids[kQ4P27TopK + 1u]);  // the 3.0 entry leads the runner-ups

        // duplicates: the first occurrence owns its probability; out-of-vocab runner-ups skipped; rows clamp
        for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
            ids[j] = int32_t(10u + j);
            lg[j]  = -float(j);
        }
        ids[3] = ids[1];         // duplicate of rank 1 (skipped)
        ids[2] = int32_t(V + 5u);  // out of vocab (skipped as a runner-up)
        ch[0]  = ids[0];
        CHECK(qwen4_p27_row_conf(ch.data(), 1u, ids.data(), lg.data(), 9u, 0.0f, V, &c) && c.rows == 1u);
        CHECK(c.n_alt[0] == 3u && c.alt_id[0] == ids[1] && c.alt_id[1] == ids[4] && c.alt_id[2] == ids[5]);
        CHECK(c.p_chain[0] > c.alt_p[0] && c.alt_p[0] > c.alt_p[1] && c.alt_p[1] > c.alt_p[2]);
        // missing inputs
        CHECK(!qwen4_p27_row_conf(nullptr, 1u, ids.data(), lg.data(), 1u, 0.0f, V, &c) && c.rows == 0u);
        CHECK(!qwen4_p27_row_conf(ch.data(), 0u, ids.data(), lg.data(), 1u, 0.0f, V, &c) && c.rows == 0u);
        CHECK(!qwen4_p27_row_conf(ch.data(), 1u, ids.data(), lg.data(), 0u, 0.0f, V, &c) && c.rows == 0u);
        CHECK(!qwen4_p27_row_conf(ch.data(), 1u, nullptr, lg.data(), 1u, 0.0f, V, &c) && c.rows == 0u);
        CHECK(!qwen4_p27_row_conf(ch.data(), 1u, ids.data(), nullptr, 1u, 0.0f, V, &c) && c.rows == 0u);
        CHECK(!qwen4_p27_row_conf(ch.data(), 1u, ids.data(), lg.data(), 1u, 0.0f, V, nullptr));

        // random tables: invariants + determinism + softcap keeps the argmax
        pc::Rng rng(0x27A0C0F1ULL);
        bool    inv = true;
        for (uint32_t it = 0u; it < 400u; ++it) {
            const uint32_t n = 1u + rng.below(kQ4P27MaxRows);
            const uint32_t rows_in = 1u + rng.below(kQ4P27MaxRows);
            for (uint32_t r = 0u; r < kQ4P27MaxRows; ++r) {
                const int32_t truth = int32_t(rng.below(pc::kV));
                const int32_t runner = rng.uni() < 0.7 ? int32_t(rng.below(pc::kV)) : -1;
                pc::make_row(rng, pc::kV, truth, runner, float(rng.uni() * 8.0 - 2.0), float(rng.uni() * 3.0),
                             ids.data() + size_t(r) * kQ4P27TopK, lg.data() + size_t(r) * kQ4P27TopK);
                ch[r] = rng.uni() < 0.9 ? truth : int32_t(rng.below(pc::kV));
            }
            Qwen4P27Conf a, b, s;
            const float  cap = rng.uni() < 0.5 ? 0.0f : 30.0f;
            inv = inv && qwen4_p27_row_conf(ch.data(), n, ids.data(), lg.data(), rows_in, cap, pc::kV, &a);
            inv = inv && qwen4_p27_row_conf(ch.data(), n, ids.data(), lg.data(), rows_in, cap, pc::kV, &b);
            inv = inv && qwen4_p27_row_conf(ch.data(), n, ids.data(), lg.data(), rows_in, 3.0f, pc::kV, &s);
            inv = inv && a.rows == std::min(n, rows_in) && std::memcmp(&a, &b, sizeof(a)) == 0;
            for (uint32_t r = 0u; r < a.rows && inv; ++r) {
                inv = a.p_chain[r] >= 0.0f && a.p_chain[r] <= 1.0f && a.cum[r] >= 0.0f && a.cum[r] <= 1.0f &&
                      (r == 0u || a.cum[r] <= a.cum[r - 1u]) && a.n_alt[r] <= kQ4P27MaxAltsPerRow;
                float sum = a.p_chain[r];
                for (uint32_t q = 0u; q < a.n_alt[r] && inv; ++q) {
                    const size_t  o  = size_t(r) * kQ4P27MaxAltsPerRow + q;
                    const int32_t id = a.alt_id[o];
                    inv = id >= 0 && uint32_t(id) < pc::kV && id != ch[r] && (q == 0u || a.alt_p[o] <= a.alt_p[o - 1u]);
                    for (uint32_t q2 = 0u; q2 < q && inv; ++q2) inv = a.alt_id[size_t(r) * kQ4P27MaxAltsPerRow + q2] != id;
                    sum += a.alt_p[o];
                }
                inv = inv && sum <= 1.0f + 1e-5f;
                // softcap is monotone: the chain token stays the row maximum iff it was (ties aside)
                const bool top_a = a.n_alt[r] == 0u || a.p_chain[r] > a.alt_p[size_t(r) * kQ4P27MaxAltsPerRow] + 1e-6f;
                const bool top_s = s.n_alt[r] == 0u || s.p_chain[r] >= s.alt_p[size_t(r) * kQ4P27MaxAltsPerRow];
                inv = inv && (!top_a || top_s);
            }
        }
        CHECK(inv);
    }
    std::printf("  per-position confidence (softmax / sanitize / absent / duplicates / runner-ups / determinism): done\n");

    // ---------------------------------------------------------------------------------------------------------------- ADAPT
    {
        const float  p_hi[7] = {0.95f, 0.9f, 0.9f, 0.85f, 0.8f, 0.8f, 0.7f};
        Qwen4P27Conf c       = pc::conf_from_p(p_hi, 7u);
        // cum: .95 .855 .7695 .654 .523 .419 .293
        CHECK(qwen4_p27_adapt_depth(c, 7u, 2u, 0.40f) == 6u);
        CHECK(qwen4_p27_adapt_depth(c, 7u, 2u, 0.25f) == 7u);
        CHECK(qwen4_p27_adapt_depth(c, 7u, 2u, 0.99f) == 2u);      // floor
        CHECK(qwen4_p27_adapt_depth(c, 7u, 2u, c.cum[3]) == 4u);  // exact boundary: cum == tau is kept
        CHECK(qwen4_p27_adapt_depth(c, 7u, 2u, std::nextafter(c.cum[3], 1.0f)) == 3u);
        CHECK(qwen4_p27_adapt_depth(c, 7u, 2u, 0.0f) == 7u && qwen4_p27_adapt_depth(c, 7u, 2u, std::nanf("")) == 7u);
        CHECK(qwen4_p27_adapt_depth(c, 0u, 2u, 0.4f) == 0u && qwen4_p27_adapt_depth(c, 1u, 2u, 0.99f) == 1u);
        CHECK(qwen4_p27_adapt_depth(c, 5u, 0u, 0.99f) == 1u);  // m_min 0 behaves as 1: never 0 for a non-empty draft
        CHECK(qwen4_p27_adapt_depth(c, 3u, 2u, 0.4f) == 3u);   // never deeper than the proposal
        Qwen4P27Conf none{};
        CHECK(qwen4_p27_adapt_depth(none, 7u, 2u, 0.4f) == 7u);  // no table => no trim
        // unknown tail (table shorter than the draft): kept only while every known row passed
        Qwen4P27Conf c3 = pc::conf_from_p(p_hi, 3u);
        CHECK(qwen4_p27_adapt_depth(c3, 14u, 2u, 0.40f) == 14u && qwen4_p27_adapt_depth(c3, 14u, 2u, 0.80f) == 2u);

        // random monotonicity sweeps
        pc::Rng rng(0x27ADA97ULL);
        bool    mono = true;
        for (uint32_t it = 0u; it < 3000u && mono; ++it) {
            const uint32_t rows = 1u + rng.below(kQ4P27MaxRows);
            const uint32_t m    = rng.below(kQ4P27MaxRows + 1u);
            const uint32_t mmin = rng.below(4u);
            std::array<float, kQ4P27MaxRows> p{};
            for (uint32_t r = 0u; r < rows; ++r) p[r] = float(rng.uni());
            const Qwen4P27Conf a = pc::conf_from_p(p.data(), rows);
            const float        t1 = float(rng.uni()), t2 = float(rng.uni());
            const uint32_t     d1 = qwen4_p27_adapt_depth(a, m, mmin, std::min(t1, t2));
            const uint32_t     d2 = qwen4_p27_adapt_depth(a, m, mmin, std::max(t1, t2));
            const uint32_t     lo = m == 0u ? 0u : std::min(std::max(mmin, 1u), m);
            mono = d1 >= d2 && d1 <= m && d2 <= m && d2 >= lo;
            // raising one p_r never makes the depth shallower
            const uint32_t r = rng.below(rows);
            p[r]             = std::min(1.0f, p[r] + float(rng.uni()));
            const Qwen4P27Conf b = pc::conf_from_p(p.data(), rows);
            mono = mono && qwen4_p27_adapt_depth(b, m, mmin, t1) >= qwen4_p27_adapt_depth(a, m, mmin, t1);
            // prewarm: every trimmed R = 1 + depth is a warmed linear shape for any valid spec_rows (m <= kQ4MaxSpecRows)
            const uint32_t d = qwen4_p27_adapt_depth(a, m, mmin, t1);
            mono = mono && (m == 0u || m > kQ4MaxSpecRows || qwen4_p27_linear_rows_prewarmed(1u + d, m));
        }
        CHECK(mono);
    }
    std::printf("  adaptive depth (bounds / monotone in tau and p / boundary / prewarmed R): done\n");

    // --------------------------------------------------------------------------------------------------------------- CHAIN2
    {
        const float  p_ok[7] = {0.99f, 0.99f, 0.98f, 0.99f, 0.99f, 0.98f, 0.99f};  // prod ~0.912
        Qwen4P27Conf c       = pc::conf_from_p(p_ok, 7u);
        CHECK(qwen4_p27_r2_decide(7u, 7u, true, c, 0.90f) == Qwen4P27R2Why::Run);
        CHECK(qwen4_p27_r2_decide(6u, 7u, true, c, 0.90f) == Qwen4P27R2Why::Short);
        CHECK(qwen4_p27_r2_decide(7u, 0u, true, c, 0.90f) == Qwen4P27R2Why::Short);
        CHECK(qwen4_p27_r2_decide(7u, 7u, true, c, 0.95f) == Qwen4P27R2Why::LowConf);
        CHECK(qwen4_p27_r2_decide(7u, 7u, false, c, 0.90f) == Qwen4P27R2Why::Prep);
        CHECK(qwen4_p27_r2_decide(7u, 7u, true, c, std::nanf("")) == Qwen4P27R2Why::LowConf);
        CHECK(qwen4_p27_r2_decide(7u, 7u, true, c, c.cum[6]) == Qwen4P27R2Why::Run);  // boundary inclusive
        Qwen4P27Conf short_tab = pc::conf_from_p(p_ok, 6u);
        CHECK(qwen4_p27_r2_decide(7u, 7u, true, short_tab, 0.5f) == Qwen4P27R2Why::NoTable);
        CHECK(qwen4_p27_r2_decide(7u, 7u, true, Qwen4P27Conf{}, 0.0f) == Qwen4P27R2Why::NoTable);
        // == the P23 probe model for k1 >= 2 (away from float rounding at the boundary)
        pc::Rng rng(0x27C2A1ULL);
        bool    eq = true;
        for (uint32_t it = 0u; it < 4000u && eq; ++it) {
            const uint32_t k1 = 2u + rng.below(14u);
            std::array<float, kQ4P27MaxRows> p{};
            for (uint32_t r = 0u; r < k1; ++r) p[r] = float(0.6 + 0.4 * rng.uni());
            const Qwen4P27Conf a   = pc::conf_from_p(p.data(), k1);
            const float        tau = float(0.2 + 0.79 * rng.uni());
            if (std::fabs(a.cum[k1 - 1u] - tau) < 1e-4f) continue;
            const bool host  = qwen4_p27_r2_decide(k1, k1, true, a, tau) == Qwen4P27R2Why::Run;
            const bool probe = qwen4_p23_r2_decide(k1, pc::probe_nk(p.data(), k1, tau), k1, true) == Qwen4P23R2Why::Run;
            eq = host == probe;
        }
        CHECK(eq);
    }
    std::printf("  host-table Round-2 decision (truth table, == P23 probe gate for k1 >= 2): done\n");

    // ----------------------------------------------------------------------------------------------------------------- TREE
    {
        // hand case: fork at row 0 (p 0.48, runner-up 0.42, third 0.10 < tau_alt), confident tail (0.9 / 0.1)
        // cum = .48 .432 .3888 .34992 .31493 .28344 .25509 (sum 2.5042); N = 8 keeps chain 0..5 + the 0.42 runner-up (e_tree 2.6691)
        std::array<int32_t, kQ4P27MaxRows * kQ4P27TopK> ids{};
        std::array<float, kQ4P27MaxRows * kQ4P27TopK>   lg{};
        std::array<int32_t, kQ4P27MaxRows>              ch{};
        const uint32_t                                 V = 50000u;
        for (uint32_t r = 0u; r < 7u; ++r) {
            for (uint32_t j = 0u; j < kQ4P27TopK; ++j) {
                ids[size_t(r) * kQ4P27TopK + j] = int32_t(1000u * (r + 1u) + j);
                lg[size_t(r) * kQ4P27TopK + j]  = -30.0f;
            }
            ch[r] = ids[size_t(r) * kQ4P27TopK];
            if (r == 0u) {
                lg[0] = std::log(0.48f);
                lg[1] = std::log(0.42f);
                lg[2] = std::log(0.10f);
            } else {
                lg[size_t(r) * kQ4P27TopK]      = std::log(0.9f);
                lg[size_t(r) * kQ4P27TopK + 1u] = std::log(0.1f);
            }
        }
        Qwen4P27Conf c;
        CHECK(qwen4_p27_row_conf(ch.data(), 7u, ids.data(), lg.data(), 7u, 0.0f, V, &c));
        CHECK(qwen4_p27_is_fork(c, 0u, kQ4P27DefTauSplit, kQ4P27DefTauAlt) && !qwen4_p27_is_fork(c, 1u, 0.6f, 0.15f));
        Qwen4P27Tree t;
        CHECK(qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, 8u, kQ4P27DefTauSplit, kQ4P27DefTauAlt, kQ4P27FixedRows, &t));
        CHECK(t.num_nodes == 8u && t.fork_row == 0u && t.alts == 1u && t.chain_len == 6u && t.tok[0] == 42);
        CHECK(t.tok[1] == ch[0] && t.parent[1] == 0 && t.tok[7] == ids[1] && t.parent[7] == 0);
        CHECK(std::fabs(t.e_tree - 2.6691f) < 2e-3f && std::fabs(t.e_lin - 2.5042f) < 2e-3f);
        // weak runner-up / exact boundaries / no fork / bad arguments
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, 8u, kQ4P27DefTauSplit, 0.43f, kQ4P27FixedRows, &t));  // alt < tau_alt
        CHECK(qwen4_p27_is_fork(c, 0u, 0.6f, c.alt_p[0]) && !qwen4_p27_is_fork(c, 0u, c.p_chain[0], 0.15f));  // >= alt, < split
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, 8u, 0.40f, kQ4P27DefTauAlt, kQ4P27FixedRows, &t));  // p0 .48 >= split
        CHECK(t.fork_row == kQ4P27NoFork && t.num_nodes == 0u);
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, 2u, 0.6f, 0.15f, kQ4P27FixedRows, &t));
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, 17u, 0.6f, 0.15f, kQ4P27FixedRows, &t));
        CHECK(!qwen4_p27_build_tree(42, nullptr, 7u, c, 7u, 8u, 0.6f, 0.15f, kQ4P27FixedRows, &t));
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 8u, c, 7u, 8u, 0.6f, 0.15f, kQ4P27FixedRows, &t));  // table shorter than chain
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, 8u, 0.6f, 0.15f, kQ4P27FixedRows, nullptr));
        // a huge fixed cost makes the extra rows free: the tree wins whenever it has runner-ups; zero fixed cost vs a 2-row
        // trimmed window loses ((1 + 2.669) * 3 < (1 + 0.912) * 8)
        CHECK(qwen4_p27_build_tree(42, ch.data(), 7u, c, 2u, 8u, 0.6f, 0.15f, 1.0e6f, &t));
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 2u, 8u, 0.6f, 0.15f, 0.0f, &t) && t.e_lin > 0.9f && t.e_tree > 2.6f);
        // k = 1: chain node + the anchor's single qualifying runner-up => exactly 3 nodes; 4 nodes cannot be filled
        CHECK(qwen4_p27_build_tree(42, ch.data(), 1u, c, 1u, 3u, 0.6f, 0.15f, kQ4P27FixedRows, &t) && t.num_nodes == 3u &&
              t.chain_len == 1u && t.alts == 1u && t.tok[2] == ids[1] && t.parent[2] == 0);
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 1u, c, 1u, 4u, 0.6f, 0.15f, kQ4P27FixedRows, &t));
        // a lower tau_alt admits the 0.10 third candidate: k = 1 fills 4 nodes (chain + 2 runner-ups, both children of the anchor)
        CHECK(qwen4_p27_build_tree(42, ch.data(), 1u, c, 1u, 4u, 0.6f, 0.05f, kQ4P27FixedRows, &t) && t.alts == 2u &&
              t.parent[2] == 0 && t.parent[3] == 0 && t.tok[2] == ids[1] && t.tok[3] == ids[2]);
        // node-budget cap: 12 nodes from a 7-chain + 1 runner-up cannot be filled (8 candidates) => linear
        CHECK(!qwen4_p27_build_tree(42, ch.data(), 7u, c, 7u, kQ4P27TreeMaxNodes, 0.6f, 0.15f, kQ4P27FixedRows, &t));

        // random structural invariants over node budgets 4 .. 16
        pc::Rng rng(0x27C3EEULL);
        bool    inv = true;
        uint64_t built = 0u;
        for (uint32_t it = 0u; it < 3000u && inv; ++it) {
            const uint32_t n = 1u + rng.below(kQ4P27MaxRows);
            std::vector<int32_t> ctx = {int32_t(rng.below(pc::kV))};
            const pc::Draft d = pc::make_draft(rng, ctx, n);
            Qwen4P27Conf     cc;
            inv = qwen4_p27_row_conf(d.chain.data(), n, d.ids.data(), d.lg.data(), n, 0.0f, pc::kV, &cc);
            const uint32_t nodes = kQ4P27TreeMinNodes + rng.below(kQ4MaxVerifyRows - kQ4P27TreeMinNodes + 1u);
            const uint32_t m_lin = 1u + rng.below(n);
            const float    fx    = float(rng.uni() * 16.0);
            Qwen4P27Tree   a, b;
            const bool     fa = qwen4_p27_build_tree(7, d.chain.data(), n, cc, m_lin, nodes, 0.6f, 0.15f, fx, &a);
            const bool     fb = qwen4_p27_build_tree(7, d.chain.data(), n, cc, m_lin, nodes, 0.6f, 0.15f, fx, &b);
            inv = inv && fa == fb && std::memcmp(&a, &b, sizeof(a)) == 0;  // deterministic
            if (!fa) {
                inv = inv && a.num_nodes == 0u;
                continue;
            }
            ++built;
            Qwen4TreeSpec spec{};
            spec.num_nodes = a.num_nodes;
            for (uint32_t i = 0u; i < a.num_nodes; ++i) spec.parent[i] = a.parent[i];
            inv = inv && a.num_nodes == nodes && qwen4_tree_finalize(&spec) && qwen4_tree_valid(spec) && a.alts >= 1u &&
                  a.chain_len + a.alts + 1u == nodes && a.chain_len <= n && a.fork_row <= kQ4P27SplitMaxPos;
            inv = inv && (1.0 + double(a.e_tree)) * (double(fx) + 1.0 + double(m_lin)) >
                             (1.0 + double(a.e_lin)) * (double(fx) + double(nodes)) * (1.0 - 1e-6);
            for (uint32_t i = 1u; i <= a.chain_len && inv; ++i) inv = a.tok[i] == d.chain[i - 1u] && a.parent[i] == int32_t(i) - 1;
            for (uint32_t i = 1u + a.chain_len; i < nodes && inv; ++i) {
                const int32_t r = a.parent[i];  // fork row r: parent node r (anchor for r = 0)
                inv = r >= 0 && uint32_t(r) <= kQ4P27SplitMaxPos && uint32_t(r) <= a.chain_len && a.tok[i] >= 0 &&
                      uint32_t(a.tok[i]) < pc::kV && a.tok[i] != d.chain[uint32_t(r)] &&
                      qwen4_p27_is_fork(cc, uint32_t(r), 0.6f, 0.15f);
                for (uint32_t q = 1u; q < nodes && inv; ++q) inv = a.parent[q] != int32_t(i);  // runner-ups are leaves
                for (uint32_t q = 1u; q < nodes && inv; ++q) {  // no duplicate siblings
                    inv = q == i || a.parent[q] != a.parent[i] || a.tok[q] != a.tok[i];
                }
            }
        }
        CHECK(inv && built > 0u);
    }
    std::printf("  compact conditional tree (fork gate / boundaries / fixed node count / leaves / value test): done\n");

    // --------------------------------------------------------------------------------------------------------------- PARITY
    {
        const std::array<uint32_t, 3> node_budgets = {4u, 8u, 12u};
        const std::array<float, 3>    taus         = {0.25f, 0.40f, 0.60f};
        bool                          same         = true;
        pc::SimStats                  tot{};
        for (uint64_t seed = 1u; seed <= 24u && same; ++seed) {
            const std::vector<int32_t> prompt = {int32_t(seed % pc::kV), int32_t((seed * 7u) % pc::kV), 3, 11};
            const uint32_t             want   = 160u;
            pc::SimStats               s_off{};
            const std::vector<int32_t> off = pc::simulate(pc::Mode::Off, seed, prompt, want, 0.4f, 8u, &s_off);
            pc::SimStats               s_lin{};
            same = same && pc::simulate(pc::Mode::Linear, seed, prompt, want, 0.4f, 8u, &s_lin) == off;
            for (const uint32_t nodes : node_budgets) {
                for (const float tau : taus) {
                    pc::SimStats st{};
                    same = same && pc::simulate(pc::Mode::Trim, seed, prompt, want, tau, nodes, &st) == off;
                    same = same && pc::simulate(pc::Mode::Tree, seed, prompt, want, tau, nodes, &st) == off;
                    same = same && pc::simulate(pc::Mode::TreeTrim, seed, prompt, want, tau, nodes, &st) == off;
                    tot.trees += st.trees;
                    tot.branch_wins += st.branch_wins;
                    tot.trims += st.trims;
                    tot.tree_acc += st.tree_acc;
                    tot.tree_lin_acc += st.tree_lin_acc;
                }
            }
        }
        CHECK(same);
        CHECK(tot.trees > 0u && tot.branch_wins > 0u && tot.trims > 0u);  // the paths were really exercised
        CHECK(tot.tree_acc >= tot.tree_lin_acc);  // a tree never accepts less than its own chain prefix would
        std::printf("  T = 0 trace parity off == linear == trim == tree == tree+trim: %s (trees %llu, branch wins %llu, trims %llu)\n",
                    same ? "PASS" : "FAIL", (unsigned long long)tot.trees, (unsigned long long)tot.branch_wins,
                    (unsigned long long)tot.trims);
    }

    // ----------------------------------------------------------------------------------------------------------------- PLAN
    {
        bool ok = true;
        for (uint32_t bits = 0u; bits < 256u; ++bits) {
            const bool     greedy = (bits & 1u) != 0u, b1 = (bits & 2u) != 0u, gate = (bits & 4u) != 0u, pure = (bits & 8u) != 0u;
            const bool     r2 = (bits & 16u) != 0u, ad = (bits & 32u) != 0u, tr = (bits & 64u) != 0u;
            const uint32_t m  = (bits & 128u) != 0u ? 7u : 1u;
            for (const uint32_t rows : {0u, 3u, 7u, 14u}) {
                const Qwen4P27Plan p = qwen4_p27_plan(greedy, b1, gate, pure, m, rows, r2, ad, tr);
                const bool         base = greedy && b1 && gate && pure && rows > 0u;
                ok = ok && p.adapt == (base && ad && m > 1u) && p.tree == (base && tr && !r2 && rows >= m);
                if (!greedy) ok = ok && !p.adapt && !p.tree;  // T > 0: P27 never runs
            }
            const Qwen4P27Plan z = qwen4_p27_plan(greedy, b1, gate, pure, 0u, 7u, r2, ad, tr);
            ok = ok && !z.adapt && !z.tree;  // empty draft
        }
        CHECK(ok);
        // sampled requests never draft at all (the engine's admission gate), so no P27 decision can reach a T > 0 sampling stream
        for (uint32_t c = 1u; c <= 8u; ++c) CHECK(!qwen4_request_spec_allowed(true, true, /*greedy=*/false, c, 8u));
        // P27 helpers are pure: repeated calls on the same inputs are bitwise identical (no hidden state / RNG use)
        const float  p[5] = {0.5f, 0.9f, 0.4f, 0.8f, 0.7f};
        Qwen4P27Conf c1   = pc::conf_from_p(p, 5u), c2 = pc::conf_from_p(p, 5u);
        CHECK(std::memcmp(&c1, &c2, sizeof(c1)) == 0 &&
              qwen4_p27_adapt_depth(c1, 5u, 2u, 0.3f) == qwen4_p27_adapt_depth(c2, 5u, 2u, 0.3f));
    }
    std::printf("  plan truth table (T > 0 / B >= 2 / gate / non-pure / no table => nothing): done\n");

    // --------------------------------------------------------------------------------------------------------------- BOUNDS
    {
        bool ok = true;
        for (uint32_t spec_rows = 1u; spec_rows <= kQ4MaxSpecRows; ++spec_rows) {
            for (uint32_t m = 1u; m <= spec_rows; ++m) ok = ok && qwen4_p27_linear_rows_prewarmed(1u + m, spec_rows);
            ok = ok && !qwen4_p27_linear_rows_prewarmed(2u + spec_rows, spec_rows);
            for (uint32_t nodes = kQ4P27TreeMinNodes; nodes <= kQ4P27TreeMaxNodes; ++nodes) {
                const uint32_t r = qwen4_p27_spec_rows(spec_rows, 0u, nodes);
                ok = ok && r >= nodes - 1u && r >= spec_rows && r <= kQ4MaxSpecRows && qwen4_p27_tree_nodes_prewarmed(nodes, nodes);
            }
        }
        CHECK(ok);
        Qwen4P23SlotConf s{};
        qwen4_p27_full_record_partial(s, 3u, 3u, 7u);  // censored: every verified chain row accepted => no sample
        CHECK(s.full_ema < 0.0f);
        qwen4_p27_full_record_partial(s, 3u, 1u, 7u);  // rejected inside the verified chain => exact "not full"
        CHECK(s.full_ema == 0.0f);
        qwen4_p27_full_record_partial(s, 0u, 0u, 7u);
        qwen4_p27_full_record_partial(s, 3u, 1u, 0u);
        CHECK(s.full_ema == 0.0f);
        Qwen4P23SlotConf s2{};
        qwen4_p27_full_record_partial(s2, 9u, 8u, 7u);  // >= k1 chain rows accepted: Round 1 WAS full => exact 1 sample
        CHECK(s2.full_ema == 1.0f);
        Qwen4P23SlotConf s3{};
        qwen4_p27_full_record_partial(s3, 5u, 9u, 7u);  // accepted clamped to verified (5 < k1, censored) => no sample
        CHECK(s3.full_ema < 0.0f);
    }
    std::printf("  bounds (prewarmed R / tree nodes / spec_rows / easy-span partial record): done\n");
}

#else  // ===================== GPU SECTION (test_qwen4_kernels_gpu.cpp, inside its anonymous namespace) =====================

namespace p27a_gpu {

constexpr uint32_t kK1   = 7u;    // block_size 8
constexpr uint32_t kV    = 64u;   // selector codebook vocab
constexpr uint32_t kRank = 64u;   // selector rank (multiple of 64)
constexpr uint64_t kPack = 4u + 16u * 4u + 16u * 4u;  // [nk | ids[16] | probs[16]]

struct Rows {
    std::vector<int32_t> ids;
    std::vector<float>   base;
    std::vector<int32_t> best;
};

// Row s: best = 10 at a per-row slot, the other 15 = 10 - d_s - 0.001 j (distinct ids, no ties).
inline Rows make_rows(const float* d) {
    Rows r;
    r.ids.resize(size_t(kK1) * 16u);
    r.base.resize(size_t(kK1) * 16u);
    for (uint32_t s = 0u; s < kK1; ++s) {
        const uint32_t bj = (s * 7u + 5u) % 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            r.ids[size_t(s) * 16u + j]  = int32_t((s * 5u + j * 4u) % kV);
            r.base[size_t(s) * 16u + j] = j == bj ? 10.0f : 10.0f - d[s] - 0.001f * float(j);
        }
        r.best.push_back(r.ids[size_t(s) * 16u + bj]);
    }
    return r;
}

inline ::magneto::k_dflash::DFlashSelectorLaunchArgs sel_args(const DeviceBuffer& ids, const DeviceBuffer& base, const DeviceBuffer& hp,
                                                              const DeviceBuffer& cb, const DeviceBuffer& anchor, DeviceBuffer& out,
                                                              float cum_cut) {
    ::magneto::k_dflash::DFlashSelectorLaunchArgs sa{};
    uint8_t* const o   = static_cast<uint8_t*>(out.dev_ptr());
    sa.cand_ids        = ids.dev_ptr();
    sa.cand_base       = base.dev_ptr();
    sa.hidden_proj     = hp.dev_ptr();
    sa.pred_cb         = cb.dev_ptr();
    sa.succ_cb         = cb.dev_ptr();
    sa.anchor_ids      = anchor.dev_ptr();
    sa.out_ids         = o + 4u;
    sa.out_probs       = o + 4u + 16u * 4u;
    sa.out_k           = o;
    sa.out_cand_probs  = nullptr;
    sa.K_draft         = kK1;
    sa.top_k           = 16u;
    sa.rank            = kRank;
    sa.batch_count     = 1u;
    sa.out_stride      = kK1;
    sa.eos_token_id    = -1;  // no EOS: only the confidence cut stops the selector
    sa.ignore_eos_mask = 0u;
    sa.min_draft_k     = 1u;  // as the drafter launches it
    sa.vocab_cb        = kV;
    sa.softcap         = 0.0f;
    sa.step_tau        = 0.0f;
    sa.cum_cut         = cum_cut;
    sa.anchor_pos[0]   = 321u;
    sa.d_step_params   = nullptr;
    return sa;
}

}  // namespace p27a_gpu

[[maybe_unused]] void p27a_spec_gpu_test() {
    namespace pg = p27a_gpu;
    std::printf("[p27a] host top-16 confidence (P27) vs the core candidate selector's own cumulative confidence (GPU)\n");
    void* const hs = gpu.st->native_handle();

    // confidence profiles (conf_s ~ 1 / (1 + 15 e^{-d_s})): confident, a mid-block dip, a slow decay, a weak row 0
    const float d_hi[pg::kK1]    = {9.0f, 9.5f, 8.5f, 10.0f, 9.0f, 9.2f, 8.8f};
    const float d_dip[pg::kK1]   = {8.0f, 7.5f, 2.6f, 8.0f, 9.0f, 7.0f, 8.0f};
    const float d_decay[pg::kK1] = {5.0f, 4.4f, 4.0f, 3.6f, 3.3f, 3.0f, 2.8f};
    const float d_lo0[pg::kK1]   = {1.5f, 9.5f, 8.5f, 9.0f, 9.0f, 9.2f, 8.8f};
    const float* const profiles[4] = {d_hi, d_dip, d_decay, d_lo0};
    const float        taus[5]     = {0.0f, 0.30f, 0.40f, 0.85f, 0.90f};

    auto hp     = dalloc(uint64_t(pg::kK1) * pg::kRank * 4u);  // zero hidden projection => selector logits == cand_base
    auto cb     = dalloc(uint64_t(pg::kV) * pg::kRank * 2u);   // zero codebooks
    auto anchor = dup(std::vector<int32_t>{9});
    bool all_ok = true;
    uint32_t compared = 0u;
    for (const float* prof : profiles) {
        const pg::Rows r    = pg::make_rows(prof);
        auto           dids = dup(r.ids), dbase = dup(r.base);
        // the main greedy selector (cum_cut 0): ids are each row's argmax; P27's host confidence of that chain
        auto mainp = dalloc(pg::kPack);
        ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, mainp, 0.0f));
        sync();
        const auto mh = dl<uint8_t>(mainp.view(), pg::kPack);
        uint32_t   nk_main = 0u;
        std::memcpy(&nk_main, mh.data(), 4u);
        std::array<int32_t, pg::kK1> chain{};
        bool ok = nk_main == pg::kK1;
        for (uint32_t s = 0u; s < pg::kK1 && ok; ++s) {
            std::memcpy(&chain[s], mh.data() + 4u + s * 4u, 4u);
            ok = chain[s] == r.best[s];
        }
        Qwen4P27Conf conf;
        ok = ok && qwen4_p27_row_conf(chain.data(), pg::kK1, r.ids.data(), r.base.data(), pg::kK1, 0.0f, pg::kV, &conf) &&
             conf.rows == pg::kK1;
        for (uint32_t s = 0u; s < pg::kK1 && ok; ++s) ok = conf.n_alt[s] == 0u || conf.p_chain[s] > conf.alt_p[s * kQ4P27MaxAltsPerRow];
        if (!ok) std::fprintf(stderr, "  FAIL p27a selector argmax / host conf (main nk %u)\n", nk_main);
        CHECK(ok);
        all_ok = all_ok && ok;
        for (const float tau : taus) {
            // near-boundary products (float device vs double host) are not asserted
            bool near = false;
            for (uint32_t s = 0u; s < pg::kK1; ++s) near = near || std::fabs(conf.cum[s] - tau) < 1e-4f;
            if (near) continue;
            auto probe = dalloc(pg::kPack);
            ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, probe, tau));
            sync();
            const auto ph = dl<uint8_t>(probe.view(), pg::kPack);
            uint32_t   nk = 0u;
            std::memcpy(&nk, ph.data(), 4u);
            // host model of the selector stop on the P27 confidence: step 0 always, then while cum >= tau
            uint32_t want = 1u;
            while (tau > 0.0f && want < pg::kK1 && conf.cum[want] >= tau) ++want;
            if (!(tau > 0.0f)) want = pg::kK1;
            const bool r2_host  = qwen4_p27_r2_decide(pg::kK1, pg::kK1, true, conf, tau) == Qwen4P27R2Why::Run;
            const bool r2_probe = nk >= pg::kK1;
            // P27's verify trim at the same tau == the selector's own stop (floored at kQ4P27MinDepth)
            const uint32_t depth = qwen4_p27_adapt_depth(conf, pg::kK1, kQ4P27MinDepth, tau);
            const uint32_t sel_d = std::max<uint32_t>(std::min<uint32_t>(kQ4P27MinDepth, pg::kK1), nk);
            const bool     t_ok  = nk == want && r2_host == r2_probe && (tau > 0.0f ? depth == sel_d : depth == pg::kK1);
            if (!t_ok) {
                std::fprintf(stderr, "  FAIL p27a tau %.2f: device nk %u host %u r2 host %d probe %d depth %u sel %u\n",
                             static_cast<double>(tau), nk, want, r2_host ? 1 : 0, r2_probe ? 1 : 0, depth, sel_d);
            }
            CHECK(t_ok);
            all_ok = all_ok && t_ok;
            ++compared;
        }
    }
    CHECK(compared >= 12u);
    std::printf("  selector stop == host cum count, Round-2 host gate == device probe, trim == selector depth (%u cases): %s\n",
                compared, all_ok ? "PASS" : "FAIL");
}

#endif  // MAGNETO_P27A_SPEC_GPU_SECTION
#undef MAGNETO_P27A_SPEC_GPU_SECTION
