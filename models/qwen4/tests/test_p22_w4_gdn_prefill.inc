// models/qwen4/tests/test_p22_w4_gdn_prefill.inc -- [P22-W4] GDN chunk-64 prefill: MAGNETO_Q4_GDN_SCAN_P22 slice-span policy (Lever a)
// and the 0-bit-diff P22 prep / scan kernels (Lever b: k_gdn_chunk_prep_p22_pair, k_gdn_chunk_scan<6, true, true, true, false, true>).
//
// NOT a standalone TU. Include it INSIDE the anonymous namespace of test_qwen4_kernels_gpu.cpp after the other GDN suites (it uses the
// harness: gpu, dalloc, dup, dl, upload_bytes, download_bytes, b2f, Rng, sync, CHECK, CHECK_OK, check_bits, GdnIn / gdn_gen / GdnDev /
// gdn_upload / gdn_run, BatchDev / make_batch / one_seq_batch / iota_i), e.g. right after `#include "test_p21_w4_runtime.inc"`:
//         #include "test_p22_w4_gdn_prefill.inc"
// and call `test_p22_w4_gdn_prefill_gpu();` LAST in main() (after `test_p21_w4_runtime_gpu();`, i.e. once the P19 sub-chunk and the
// P20 overrides have been restored to -1). Every override this file touches (P22, P19, sub-chunk) is restored to -1 by an RAII guard.
//
// Coverage (policy / modes: qwen4_gdn.hpp):
//   1. Knob: default mode 1 (env unset); modes 0..5; 6..63 -> 1; explicit spans (>= 64, clamp [1024, 65536], multiple of 64);
//      per-nv default span (32 -> 2048, 16 -> 4096, 8 -> 8192, 64 -> 1024); mode 3 has no span.
//   2. Every mode {0, 1, 2, 3, 4, 5, 1024, 4096, 65536} on every case: o and the final S BIT-IDENTICAL to mode 0 (P19 slicing +
//      W17 kernels); the whole F32 W / U / P workspace (+ carry area) bit-identical (64-bit hash) between modes sharing a slice plan
//      (1 == 2 == 4 == 5: pair prep / P22 scan vs W17; 3 == 0); HARD-CODED prep / scan launch counts and slice sizes (P19 1024 with
//      its 512 fallback below T = 1076; balanced spans), P22 kernel engagement counters (pair prep only with qk_repeated_by_ratio,
//      nv == 2 nk and chunks x nk >= 128 per launch; P22 scan on every scan launch of modes 1 / 3 / 5 / >= 64), the 8K reduction.
//   3. Cases: T = 17, 63, 64, 65, 128, 1024, 1025, 2048, 2049, 4096, 8192 at TP=2 heads (nk 8 / nv 16) and TP=1 heads (16 / 32), plus
//      T = 9000 at nk 4 / nv 8 (4544-token slices); q / k pair-repeated with GdnDims::qk_repeated_by_ratio = true (the
//      qwen4_graph.cpp:3679 path) and independent heads with the flag false; carried non-zero S_init and fresh state.
//   4. vs the exact recurrent step (whole sequence) and, for short T, a literal chain of T = 1 recurrent launches: o rel_l2 <= 1.2e-3,
//      S rel_l2 <= 2e-4 (test_p15_w3's FAST_PREFILL=4 gates; the chunked algorithm with BF16 o / wmma3 products cannot reach 1e-5
//      against a different summation order whatever P22 does -- measured values and whether 1e-5 is met are printed).
//   5. Workspace bounds: exactly gdn_chunk64_workspace_bytes(T) + 4 KiB 0xA5 guard (intact), o guard, input record unchanged,
//      canary record untouched; a workspace 256 B short is rejected before any enqueue; explicit sizes / P19 off win.
//   6. Pair-kernel engagement probe: qk_repeated_by_ratio = true on NON-repeated q / k must change W / U (the pair kernel really
//      runs), while flag = false keeps the W17 kernel bit for bit.
//   7. HipGraph: a 4-slice (span 1024, T = 4096) and a 2-slice (default, T = 8192) P22 prefill captured once, replayed 3x on the
//      captured inputs and once on NEW in-place q / k / v / beta / g: bit-identical to eager; counters count the capture once.

} // namespace
#include "../kernels/qwen4_gdn.hpp"
namespace {

struct P22w4Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
};

[[maybe_unused]] P22w4Diff p22w4_diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    P22w4Diff    d;
    double       num = 0.0, den = 0.0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double x = double(b2f(got[i])), y = double(b2f(ref[i]));
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(x - y));
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

[[maybe_unused]] P22w4Diff p22w4_diff_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    P22w4Diff    d;
    double       num = 0.0, den = 0.0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double x = double(got[i]), y = double(ref[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(x - y));
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

template <class V>
bool p22w4_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

[[maybe_unused]] bool p22w4_all_bytes(const std::vector<uint8_t>& v, uint8_t value) {
    return std::all_of(v.begin(), v.end(), [value](uint8_t x) { return x == value; });
}

[[maybe_unused]] bool p22w4_env_clean(const char* name) {
    const char* e = std::getenv(name);
    return e == nullptr || *e == '\0';
}

// 64-bit FNV-1a over the bytes of a device range (downloaded in 16 MiB pieces; nothing large stays resident on the host).
[[maybe_unused]] uint64_t p22w4_hash_dev(const DeviceView& v, uint64_t bytes) {
    uint64_t             hsh = 1469598103934665603ULL;
    std::vector<uint8_t> buf;
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - off, 16ULL << 20);
        buf.resize(n);
        download_bytes(v.slice(off, n), buf.data(), n);
        for (const uint8_t b : buf) {
            hsh ^= b;
            hsh *= 1099511628211ULL;
        }
        off += n;
    }
    return hsh;
}

// Makes v-head h's q / k rows a bit copy of its KV head's first v-head (h - h % ratio): launch_gdn_conv_qk_beta_g's layout.
[[maybe_unused]] void p22w4_repeat_qk(GdnIn& in, size_t T, const GdnDims& d) {
    const size_t nv = d.num_v_heads, nk = d.num_k_heads, HD = d.head_dim, ratio = nv / nk;
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < nv; ++h) {
            const size_t src = h - h % ratio;
            if (src == h) continue;
            std::memcpy(&in.q[(t * nv + h) * HD], &in.q[(t * nv + src) * HD], HD * sizeof(float));
            std::memcpy(&in.k[(t * nv + h) * HD], &in.k[(t * nv + src) * HD], HD * sizeof(float));
        }
    }
}

// Expected k_gdn_chunk_prep_p22_pair launches of one prefill: T tokens cut into `slice`-token launches (0 = one launch), a launch
// takes the pair kernel iff q / k are pair-repeated (flag set, nv == 2 nk in every case here) and ceil(len / 64) * nk >= 128.
[[maybe_unused]] uint64_t p22w4_expected_pairs(size_t T, size_t slice, size_t nk, bool qk_rep) {
    if (!qk_rep) return 0u;
    const size_t step = (slice == 0u || slice >= T) ? T : slice;
    uint64_t     cnt  = 0u;
    for (size_t b = 0; b < T; b += step) {
        const size_t len = std::min(step, T - b);
        if (((len + 63u) / 64u) * nk >= 128u) ++cnt;
    }
    return cnt;
}

// Every override this file touches back to -1 (env / default).
[[maybe_unused]] void p22w4_reset_all() {
    qwen4_gdn_set_scan_p22_override_for_test(-1);
    qwen4_gdn_set_subchunk_p19_override_for_test(-1);
    gdn_wmma_set_subchunk_override_for_test(-1);
    qwen4_gdn_set_w10_opt_override_for_test(-1);
}

struct P22w4OverrideGuard {
    P22w4OverrideGuard()                                     = default;
    P22w4OverrideGuard(const P22w4OverrideGuard&)            = delete;
    P22w4OverrideGuard& operator=(const P22w4OverrideGuard&) = delete;
    ~P22w4OverrideGuard() { p22w4_reset_all(); }
};

// Launch-count / kernel-engagement checks need the production GDN dispatch (FAST_PREFILL=4 + W7 + W8 scan + W10 + W17 slot) and the
// AUTO sub-chunk default: any of these env vars set skips them (the bit-identity checks always run).
[[maybe_unused]] bool p22w4_counts_env_clean() {
    const char* const kEnv[] = {"MAGNETO_Q4_GDN_PREFILL_SUBCHUNK", "MAGNETO_Q4_GDN_FAST_PREFILL", "MAGNETO_Q4_GDN_FP16_WMMA",
                                "MAGNETO_Q4_GDN_FP16_RC",          "MAGNETO_Q4_GDN_PREP_OPT",     "MAGNETO_Q4_GDN_PREP_WMMA_LP",
                                "MAGNETO_Q4_GDN_PREP_WMMA_P",      "MAGNETO_Q4_GDN_PREP_WMMA3_P", "MAGNETO_Q4_GDN_W7_OPT",
                                "MAGNETO_Q4_GDN_W8_OPT",           "MAGNETO_Q4_GDN_W9_PREP",      "MAGNETO_Q4_GDN_W10_PREP",
                                "MAGNETO_Q4_GDN_PREP_W13",         "MAGNETO_Q4_GDN_SCAN_W12",     "MAGNETO_Q4_GDN_W15",
                                "MAGNETO_Q4_GDN_W16",              "MAGNETO_Q4_GDN_W17",          "MAGNETO_Q4_GDN_PREP_WMMA_P20",
                                "MAGNETO_Q4_GDN_SCAN_OPT_P20"};
    bool clean = true;
    for (const char* e : kEnv) clean = clean && p22w4_env_clean(e);
    return clean;
}

// ================================================ 1. knob ================================================
[[maybe_unused]] void p22w4_knob_test() {
    std::printf("[p22-w4] MAGNETO_Q4_GDN_SCAN_P22 knob: modes 0..5 / explicit spans / clamp / per-nv default span\n");
    P22w4OverrideGuard guard_ov;

    qwen4_gdn_set_scan_p22_override_for_test(0);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 0);
    CHECK(qwen4_gdn_p22_span_for_test(32u) == 0u && qwen4_gdn_p22_span_for_test(16u) == 0u);

    qwen4_gdn_set_scan_p22_override_for_test(1);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 1);
    CHECK(qwen4_gdn_p22_span_for_test(32u) == 2048u);  // TP=1: 2048 x 32 x 1280 B = 80 MiB
    CHECK(qwen4_gdn_p22_span_for_test(16u) == 4096u);  // TP=2: same 80 MiB slice footprint
    CHECK(qwen4_gdn_p22_span_for_test(8u) == 8192u);
    CHECK(qwen4_gdn_p22_span_for_test(64u) == 1024u);  // never below the P19 span

    for (int m = 2; m <= 5; ++m) {
        qwen4_gdn_set_scan_p22_override_for_test(m);
        CHECK(qwen4_gdn_scan_p22_mode_for_test() == m);
        CHECK(qwen4_gdn_p22_span_for_test(32u) == (m == 3 ? 0u : 2048u));  // mode 3: P22 kernels with P19 slicing
    }
    qwen4_gdn_set_scan_p22_override_for_test(6);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 1);
    qwen4_gdn_set_scan_p22_override_for_test(63);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 1);
    qwen4_gdn_set_scan_p22_override_for_test(64);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 1024);  // explicit span, clamped to the minimum
    qwen4_gdn_set_scan_p22_override_for_test(4096);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 4096);
    CHECK(qwen4_gdn_p22_span_for_test(32u) == 4096u);
    qwen4_gdn_set_scan_p22_override_for_test(5000);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 4992);  // rounded down to a multiple of 64
    qwen4_gdn_set_scan_p22_override_for_test(1 << 20);
    CHECK(qwen4_gdn_scan_p22_mode_for_test() == 65536);

    qwen4_gdn_set_scan_p22_override_for_test(-1);
    const bool env_clean = p22w4_env_clean("MAGNETO_Q4_GDN_SCAN_P22");
    if (env_clean) {
        CHECK(qwen4_gdn_scan_p22_mode_for_test() == 0);  // pruned opt-in default
        CHECK(qwen4_gdn_p22_span_for_test(32u) == 0u);
    }
    std::printf("  ok   p22-w4 knob (env MAGNETO_Q4_GDN_SCAN_P22 %s, mode in effect %d, span nv=32 %u / nv=16 %u)\n",
                env_clean ? "unset" : "SET", qwen4_gdn_scan_p22_mode_for_test(), qwen4_gdn_p22_span_for_test(32u),
                qwen4_gdn_p22_span_for_test(16u));
}

// ================================================ 2..7. prefill ================================================
struct P22w4Res {
    std::vector<uint16_t> o;
    std::vector<float>    s;  // final S of the sequence (output record)
    uint64_t              ws_hash = 0;
    uint64_t              prep = 0, scan = 0, pk = 0, sk = 0, engaged = 0;
    uint32_t              last = 0;
    bool                  status_ok = true, ws_guard = true, o_guard = true, rec_ok = true;
};

struct P22w4Case {
    const char* tag;
    uint32_t    nk, nv, T;
    int32_t     in_rec;        // 0 = carried non-zero S_init (record 0), -1 = fresh (zero) state
    bool        qk_rep;        // q / k pair-repeated AND GdnDims::qk_repeated_by_ratio = true (else independent heads, flag false)
    uint32_t    exp_p19;       // prep (= scan) launches, P19 slicing (modes 0 / 3)
    uint32_t    exp_p19_last;  // P19 slice tokens (0 = un-sliced)
    uint32_t    exp_p22;       // launches with the default span (modes 1 / 2 / 4 / 5)
    uint32_t    exp_p22_last;  // default-span slice tokens (0 = un-sliced)
    uint32_t    exp_s1024;     // launches with the explicit span 1024
    uint32_t    exp_s4096;     // launches with the explicit span 4096
    uint32_t    exp_pair22;    // k_gdn_chunk_prep_p22_pair launches of mode 1 (hard-coded; cross-checked with the rule)
    bool        t1_chain;      // also compare with a literal chain of T = 1 recurrent launches
    bool        precedence;    // P19 off / explicit sub-chunk sizes win + too-small workspace rejection
    int         graph;         // 0 = none, 1 = capture span 1024, 2 = capture the default (mode 1)
};

[[maybe_unused]] void p22w4_prefill_test() {
    std::printf("[p22-w4] GDN chunk64 prefill: P22 modes 0..5 / spans vs P22=0 (0-bit o / S / W / U / P), vs recurrent, counters, "
                "guards, HipGraph\n");
    P22w4OverrideGuard guard_ov;

    const bool counts_ok  = p22w4_counts_env_clean();
    const bool dflt_clean = counts_ok && p22w4_env_clean("MAGNETO_Q4_GDN_SCAN_P22") &&
                            p22w4_env_clean("MAGNETO_Q4_GDN_SUBCHUNK_P19");
    if (!counts_ok) std::printf("  note p22-w4: a GDN dispatch / sub-chunk env var is set: launch-count checks skipped\n");

    constexpr double   kOTol   = 1.2e-3;  // o (BF16) rel_l2 vs exact recurrent (test_p15_w3 gate of FAST_PREFILL=4, the default)
    constexpr double   kSTol   = 2e-4;    // S (FP32) rel_l2 vs exact recurrent (same)
    constexpr uint64_t kGuardB = 4096;
    constexpr uint64_t kRecIn = 0, kRecOut = 1, kRecRef = 2, kRecCanary = 3, kRecT1 = 4, kNumRec = 5;

    // Expected plans with a workspace of exactly gdn_chunk64_workspace_bytes(T) (1280 B per (token, v-head); carry = 64 KiB per
    // v-head = 51.2 token rows). P19 (modes 0 / 3): the 1024 AUTO slice needs T >= 1076, else P19 falls back to 512, which slices
    // when T > 512 and T >= 564 (T = 1024 -> 2 x 512, T = 1025 -> 512 + 512 + 1). Default span (2048 @ nv 32, 4096 @ nv 16, 8192 @
    // nv 8): T <= span -> un-sliced; else ceil(T / span) slices of round_up_64(ceil(T / n)) (2049 @ 2048 -> 1088, 9000 @ 8192 ->
    // 4544). Span 1024: 1025 -> 2 x 576, 2049 -> 704 + 704 + 641. Span 4096: 9000 -> 3 x 3008. Pair prep per launch: chunks x nk >=
    // 128 (nk 8: >= 961 tokens, nk 16: >= 449, nk 4: >= 1985).
    // clang-format off
    const std::vector<P22w4Case> cases = {
        //  tag                    nk  nv     T  in   qk  p19 p19_last p22 p22_last s1k s4k pair t1    prec   graph
        {"TP=2 T=17",             8u, 16u,   17u,  0, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, true,  false, 0},
        {"TP=2 T=63 fresh",       8u, 16u,   63u, -1, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, true,  false, 0},
        {"TP=2 T=64",             8u, 16u,   64u,  0, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, false, false, 0},
        {"TP=2 T=65 fresh qk0",   8u, 16u,   65u, -1, false, 1u,    0u, 1u,    0u, 1u, 1u, 0u, true,  false, 0},
        {"TP=2 T=128",            8u, 16u,  128u,  0, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, false, false, 0},
        {"TP=2 T=1024",           8u, 16u, 1024u,  0, true,  2u,  512u, 1u,    0u, 1u, 1u, 1u, false, false, 0},
        {"TP=2 T=1025 fresh",     8u, 16u, 1025u, -1, true,  3u,  512u, 1u,    0u, 2u, 1u, 1u, false, false, 0},
        {"TP=2 T=2048",           8u, 16u, 2048u,  0, true,  2u, 1024u, 1u,    0u, 2u, 1u, 1u, false, true,  0},
        {"TP=2 T=2049 qk0",       8u, 16u, 2049u,  0, false, 3u, 1024u, 1u,    0u, 3u, 1u, 0u, false, true,  0},
        {"TP=2 T=4096 fresh",     8u, 16u, 4096u, -1, true,  4u, 1024u, 1u,    0u, 4u, 1u, 1u, false, false, 1},
        {"TP=2 T=8192",           8u, 16u, 8192u,  0, true,  8u, 1024u, 2u, 4096u, 8u, 2u, 2u, false, false, 2},
        {"TP=1 T=17",            16u, 32u,   17u,  0, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, true,  false, 0},
        {"TP=1 T=63 fresh",      16u, 32u,   63u, -1, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, false, false, 0},
        {"TP=1 T=64",            16u, 32u,   64u,  0, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, false, false, 0},
        {"TP=1 T=65",            16u, 32u,   65u,  0, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, true,  false, 0},
        {"TP=1 T=128 fresh",     16u, 32u,  128u, -1, true,  1u,    0u, 1u,    0u, 1u, 1u, 0u, false, false, 0},
        {"TP=1 T=1024",          16u, 32u, 1024u,  0, true,  2u,  512u, 1u,    0u, 1u, 1u, 1u, false, false, 0},
        {"TP=1 T=1025",          16u, 32u, 1025u,  0, true,  3u,  512u, 1u,    0u, 2u, 1u, 1u, false, false, 0},
        {"TP=1 T=2048 fresh qk0",16u, 32u, 2048u, -1, false, 2u, 1024u, 1u,    0u, 2u, 1u, 0u, false, false, 0},
        {"TP=1 T=2049",          16u, 32u, 2049u,  0, true,  3u, 1024u, 2u, 1088u, 3u, 1u, 2u, false, false, 0},
        {"TP=1 T=4096",          16u, 32u, 4096u,  0, true,  4u, 1024u, 2u, 2048u, 4u, 1u, 2u, false, false, 0},
        {"TP=1 T=8192",          16u, 32u, 8192u,  0, true,  8u, 1024u, 4u, 2048u, 8u, 2u, 4u, false, false, 0},
        {"nv=8 T=9000",           4u,  8u, 9000u,  0, true,  9u, 1024u, 2u, 4544u, 9u, 3u, 2u, false, false, 0},
    };
    // clang-format on
    // Modes exercised on every case (index 0 = the reference P22 = 0).
    constexpr int kModes[] = {0, 1, 2, 3, 4, 5, 1024, 4096, 65536};

    Rng rng(0x22D4A1ULL);
    for (const P22w4Case& tc : cases) {
        GdnDims d;
        d.num_k_heads          = tc.nk;
        d.num_v_heads          = tc.nv;
        d.qk_repeated_by_ratio = tc.qk_rep;
        const size_t   nv = d.num_v_heads, nk = d.num_k_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD, T = tc.T;
        const uint64_t rec = uint64_t(SZ) * 4u;
        CHECK(tc.exp_pair22 == p22w4_expected_pairs(T, tc.exp_p22_last, nk, tc.qk_rep));  // table vs the engagement rule

        // State records: kRecIn = S_init (random, never written), kRecOut = chunk output, kRecRef = recurrent output,
        // kRecCanary = 0x5A canary (never written), kRecT1 = in-place state of the T = 1 chain.
        auto dstate = dalloc(kNumRec * rec, false);
        CHECK_OK(gpu.st->memset_async(dstate.view(), 0x5A, kNumRec * rec));
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);
        upload_bytes(dstate.view(kRecIn * rec, rec), init.data(), rec);
        const SlotStateView sv{dstate.view(), rec};

        GdnIn in = gdn_gen(rng, T, d);  // L2-normalized q / k, beta in (0.1, 0.9), g in (-0.15, -0.005)
        if (tc.qk_rep) p22w4_repeat_qk(in, T, d);
        GdnDev               dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1), so_ref(T, -1);
        so[T - 1u]     = int32_t(kRecOut);
        so_ref[T - 1u] = int32_t(kRecRef);
        auto bt   = make_batch({0, int32_t(T)}, {tc.in_rec}, so, iota_i(T), std::vector<int32_t>(T, 0));
        auto bref = make_batch({0, int32_t(T)}, {tc.in_rec}, so_ref, iota_i(T), std::vector<int32_t>(T, 0));

        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb   = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws    = dalloc(wsb + kGuardB, false);
        auto           o_buf = dalloc(T * orow + kGuardB, false);

        auto launch = [&](uint64_t ws_bytes) {
            return launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                              dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                              o_buf.view(0, T * orow), ws.view(0, ws_bytes));
        };
        auto prepare = [&]() {
            CHECK_OK(gpu.st->memset_async(ws.view(0, wsb), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuardB), 0xA5, kGuardB));
            CHECK_OK(gpu.st->memset_async(o_buf.view(0, T * orow), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(o_buf.view(T * orow, kGuardB), 0xA5, kGuardB));
            CHECK_OK(gpu.st->memset_async(dstate.view(kRecOut * rec, rec), 0xFF, rec));
        };
        auto collect = [&](P22w4Res& r, bool hash_ws) {
            std::vector<uint8_t> gb(kGuardB);
            download_bytes(ws.view(wsb, kGuardB), gb.data(), kGuardB);
            r.ws_guard = p22w4_all_bytes(gb, 0xA5u);
            download_bytes(o_buf.view(T * orow, kGuardB), gb.data(), kGuardB);
            r.o_guard = p22w4_all_bytes(gb, 0xA5u);
            r.o       = dl<uint16_t>(o_buf.view(0, T * orow), T * ROW);
            r.s       = dl<float>(dstate.view(kRecOut * rec, rec), SZ);
            std::vector<uint8_t> cb(rec);
            download_bytes(dstate.view(kRecCanary * rec, rec), cb.data(), rec);
            r.rec_ok = p22w4_same(dl<float>(dstate.view(kRecIn * rec, rec), SZ), init) && p22w4_all_bytes(cb, 0x5Au);
            if (hash_ws) r.ws_hash = p22w4_hash_dev(ws.view(0, wsb), wsb);
        };
        // p22 / p19 / subov: override values (-1 = env / default). P19 forced on so the AUTO default is 1024.
        auto run = [&](int p22, int p19, int subov, uint64_t ws_bytes, bool hash_ws) {
            prepare();
            qwen4_gdn_set_scan_p22_override_for_test(p22);
            qwen4_gdn_set_subchunk_p19_override_for_test(p19);
            qwen4_gdn_set_w10_opt_override_for_test(0);  // [Q4-W10] these cases assert the 1024-token AUTO slice plan
            gdn_wmma_set_subchunk_override_for_test(subov);
            qwen4_gdn_reset_p22_launches_for_test();
            const Status stt = launch(ws_bytes);
            sync();
            P22w4Res r;
            r.status_ok = stt.ok();
            r.prep      = qwen4_gdn_p22_prep_launches_for_test();
            r.scan      = qwen4_gdn_p22_scan_launches_for_test();
            r.pk        = qwen4_gdn_p22_prep_kernel_launches_for_test();
            r.sk        = qwen4_gdn_p22_scan_kernel_launches_for_test();
            r.engaged   = qwen4_gdn_p22_engaged_for_test();
            r.last      = qwen4_gdn_p22_last_slice_tokens_for_test();
            p22w4_reset_all();
            collect(r, hash_ws);
            return r;
        };
        auto same_res = [&](const P22w4Res& x, const P22w4Res& y) { return p22w4_same(x.o, y.o) && p22w4_same(x.s, y.s); };
        auto clean    = [&](const P22w4Res& x) { return x.status_ok && x.ws_guard && x.o_guard && x.rec_ok; };

        // ---- every mode vs the P22 = 0 reference ----
        const P22w4Res r0 = run(0, 1, -1, wsb, true);  // P19 slicing + W17 kernels
        P22w4Res       r1;                             // mode 1 (default), kept for the recurrent / graph comparisons
        bool           all_bits = clean(r0), all_counts = true;
        uint64_t       hm[6] = {r0.ws_hash, 0u, 0u, 0u, 0u, 0u};  // whole-workspace hash of modes 0..5
        for (const int m : kModes) {
            if (m == 0) continue;
            const bool     hash_ws = m <= 5;
            const P22w4Res r       = run(m, 1, -1, wsb, hash_ws);
            const bool     bits    = same_res(r, r0) && clean(r);
            all_bits               = all_bits && bits;
            // Expected plan of this mode.
            uint64_t exp_n = 0, exp_pk = 0, exp_sk = 0, exp_eng = 1;
            uint32_t exp_last   = 0;
            bool     last_known = true;
            if (m == 3) {
                exp_n    = tc.exp_p19;
                exp_last = tc.exp_p19_last;
                exp_eng  = 0;
            } else if (m <= 5) {
                exp_n    = tc.exp_p22;
                exp_last = tc.exp_p22_last;
            } else if (m == 1024) {
                exp_n      = tc.exp_s1024;
                last_known = false;
            } else if (m == 4096) {
                exp_n      = tc.exp_s4096;
                last_known = false;
            } else {
                exp_n = 1u;
            }
            const size_t slice = last_known ? size_t(exp_last) : size_t(r.last);
            const bool   has_prep = m == 1 || m == 3 || m == 4 || m >= 64, has_scan = m == 1 || m == 3 || m == 5 || m >= 64;
            exp_pk = has_prep ? p22w4_expected_pairs(T, slice, nk, tc.qk_rep) : 0u;
            exp_sk = has_scan ? exp_n : 0u;
            if (m == 1 || m == 4) exp_pk = tc.exp_pair22;
            const bool cnt = r.prep == exp_n && r.scan == exp_n && r.pk == exp_pk && r.sk == exp_sk && r.engaged == exp_eng &&
                             (!last_known || r.last == exp_last) && (r.last % 64u) == 0u;
            if (counts_ok) all_counts = all_counts && cnt;
            if (hash_ws && m > 0 && m < 6) hm[static_cast<size_t>(m)] = r.ws_hash;
            if (m == 1) r1 = r;
            if (!bits || (counts_ok && !cnt)) {
                std::printf("  FAIL p22-w4 %-22s mode %5d: bits %s | prep %llu scan %llu (exp %llu) pair %llu (exp %llu) p22scan "
                            "%llu (exp %llu) engaged %llu slice %u\n",
                            tc.tag, m, bits ? "eq" : "DIFF", static_cast<unsigned long long>(r.prep),
                            static_cast<unsigned long long>(r.scan), static_cast<unsigned long long>(exp_n),
                            static_cast<unsigned long long>(r.pk), static_cast<unsigned long long>(exp_pk),
                            static_cast<unsigned long long>(r.sk), static_cast<unsigned long long>(exp_sk),
                            static_cast<unsigned long long>(r.engaged), r.last);
            }
        }
        // Modes sharing a slice plan must leave the whole W / U / P workspace (+ carry) bit-identical: 1 / 4 / 5 vs 2 (span slicing;
        // pair prep / P22 scan vs the W17 kernels) and 3 vs 0 (P19 slicing).
        const bool ws_eq = hm[1] == hm[2] && hm[4] == hm[2] && hm[5] == hm[2] && hm[3] == hm[0];
        CHECK(all_bits);
        CHECK(ws_eq);
        if (counts_ok) {
            CHECK(r0.prep == tc.exp_p19 && r0.scan == tc.exp_p19 && r0.last == tc.exp_p19_last && r0.engaged == 0u &&
                  r0.pk == 0u && r0.sk == 0u);
            CHECK(all_counts);
            if (T >= 2048u) CHECK(r1.prep < r0.prep);  // the Lever (a) launch reduction
        }
        check_bits((std::string("p22-w4 o: P22=1 == P22=0 (") + tc.tag + ")").c_str(), r1.o.data(), r0.o.data(), r0.o.size() * 2u);
        check_bits((std::string("p22-w4 S: P22=1 == P22=0 (") + tc.tag + ")").c_str(), r1.s.data(), r0.s.data(), r0.s.size() * 4u);

        // ---- exact recurrent references ----
        auto oref = dalloc(T * orow);
        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bref, d, dvi, 0, T, sv, oref, 0));
        sync();
        const auto      o_rec = dl<uint16_t>(oref.view(), T * ROW);
        const auto      s_rec = dl<float>(dstate.view(kRecRef * rec, rec), SZ);
        const P22w4Diff d_o1  = p22w4_diff_bf16(r1.o, o_rec), d_s1 = p22w4_diff_f32(r1.s, s_rec);
        const P22w4Diff d_o0  = p22w4_diff_bf16(r0.o, o_rec), d_s0 = p22w4_diff_f32(r0.s, s_rec);
        const P22w4Diff d_o10 = p22w4_diff_bf16(r1.o, r0.o), d_s10 = p22w4_diff_f32(r1.s, r0.s);
        const size_t    nonfinite = d_o1.nonfinite + d_s1.nonfinite + d_o10.nonfinite + d_s10.nonfinite;
        CHECK(nonfinite == 0u);
        CHECK(d_o1.rel <= kOTol);
        CHECK(d_s1.rel <= kSTol);
        CHECK(d_o10.rel == 0.0 && d_s10.rel == 0.0 && d_o10.max_abs == 0.0 && d_s10.max_abs == 0.0);
        CHECK(d_o1.rel == d_o0.rel && d_s1.rel == d_s0.rel);  // follows from the bit identity

        // Literal chain of T = 1 recurrent launches (state carried in place through record kRecT1).
        P22w4Diff dt_o, dt_s;
        if (tc.t1_chain) {
            auto first = one_seq_batch(1, tc.in_rec, int32_t(kRecT1));
            auto next  = one_seq_batch(1, int32_t(kRecT1), int32_t(kRecT1));
            auto o1    = dalloc(T * orow);
            for (size_t t = 0; t < T; ++t) CHECK_OK(gdn_run(&launch_gdn_recurrent_step, t == 0 ? first : next, d, dvi, t, 1, sv, o1, t));
            sync();
            dt_o = p22w4_diff_bf16(r1.o, dl<uint16_t>(o1.view(), T * ROW));
            dt_s = p22w4_diff_f32(r1.s, dl<float>(dstate.view(kRecT1 * rec, rec), SZ));
            CHECK(dt_o.nonfinite == 0u && dt_s.nonfinite == 0u);
            CHECK(dt_o.rel <= kOTol);
            CHECK(dt_s.rel <= kSTol);
        }

        const bool pass = all_bits && ws_eq && (!counts_ok || all_counts) && nonfinite == 0u && d_o1.rel <= kOTol &&
                          d_s1.rel <= kSTol;
        std::printf("  %s p22-w4 %-22s qk_rep %d | launches P22=0 %llu -> P22=1 %llu (slice %u; pair prep %llu, P22 scan %llu) | "
                    "9 modes o/S 0-bit %s, W/U/P 0-bit %s | P22=1 vs P22=0 max |d| o %.1e S %.1e | vs recurrent o %.3e S %.3e "
                    "(1e-5 target: %s)\n",
                    pass ? "ok  " : "FAIL", tc.tag, tc.qk_rep ? 1 : 0, static_cast<unsigned long long>(r0.prep),
                    static_cast<unsigned long long>(r1.prep), r1.last, static_cast<unsigned long long>(r1.pk),
                    static_cast<unsigned long long>(r1.sk), all_bits ? "yes" : "NO", ws_eq ? "yes" : "NO", d_o10.max_abs,
                    d_s10.max_abs, d_o1.rel, d_s1.rel, (d_o1.rel < 1e-5 && d_s1.rel < 1e-5) ? "met" : "not met");
        if (tc.t1_chain) std::printf("       %-22s vs T=1 chain: o rel %.3e, S rel %.3e\n", tc.tag, dt_o.rel, dt_s.rel);

        // ---- production default dispatch (every override -1, env unset) == mode 0 ----
        if (dflt_clean) {
            const P22w4Res df = run(-1, -1, -1, wsb, false);
            CHECK(same_res(df, r0) && clean(df));
            CHECK(df.prep == tc.exp_p19 && df.scan == tc.exp_p19 && df.last == tc.exp_p19_last && df.engaged == 0u &&
                  df.pk == 0u && df.sk == 0u);
        }

        // ---- precedence (explicit sizes / P19 off win over the span policy) + workspace rejection ----
        if (tc.precedence) {
            const P22w4Res p19off = run(1, 0, -1, wsb, false);   // P19 off: 512-token AUTO default, span policy not engaged
            const P22w4Res s256   = run(1, 1, 256, wsb, false);  // explicit sub-chunk 256 wins
            const P22w4Res s0     = run(1, 1, 0, wsb, false);    // explicit "no slicing" wins
            CHECK(same_res(p19off, r0) && same_res(s256, r0) && same_res(s0, r0));
            CHECK(clean(p19off) && clean(s256) && clean(s0));
            if (counts_ok) {
                const uint64_t n512 = (T + 511u) / 512u, n256 = (T + 255u) / 256u;
                CHECK(p19off.prep == n512 && p19off.scan == n512 && p19off.engaged == 0u && p19off.last == 512u &&
                      p19off.sk == n512);
                CHECK(s256.prep == n256 && s256.scan == n256 && s256.engaged == 0u && s256.last == 256u && s256.sk == n256);
                CHECK(s0.prep == 1u && s0.scan == 1u && s0.engaged == 0u && s0.last == 0u && s0.sk == 1u);
            }
            // A workspace 256 B short of gdn_chunk64_workspace_bytes(T) is rejected before any enqueue.
            const P22w4Res small = run(1, 1, -1, wsb - 256u, false);
            bool untouched = !small.status_ok && small.prep == 0u && small.scan == 0u && small.pk == 0u && small.sk == 0u &&
                             small.ws_guard && small.o_guard && small.rec_ok;
            for (const uint16_t x : small.o) untouched = untouched && x == 0xFFFFu;
            for (const float x : small.s) {
                uint32_t u = 0;
                std::memcpy(&u, &x, 4);
                untouched = untouched && u == 0xFFFFFFFFu;
            }
            std::printf("  %s p22-w4 %-22s precedence (P19 off / sub 256 / sub 0 == P22=0 bits, span policy not engaged) + "
                        "short workspace rejected untouched: %s\n",
                        untouched ? "ok  " : "FAIL", tc.tag, untouched ? "yes" : "NO");
            CHECK(untouched);
        }

        // ---- HipGraph: multi-slice capture, replays on captured and in-place updated inputs ----
        if (tc.graph != 0) {
            const int                     gmode = tc.graph == 1 ? 1024 : 1;
            const uint64_t                gexp  = tc.graph == 1 ? tc.exp_s1024 : tc.exp_p22;
            const P22w4Res                ref0  = run(gmode, 1, -1, wsb, false);
            std::unique_ptr<HipGraphExec> exec;
            prepare();
            qwen4_gdn_set_scan_p22_override_for_test(gmode);
            qwen4_gdn_set_subchunk_p19_override_for_test(1);
            gdn_wmma_set_subchunk_override_for_test(-1);
            qwen4_gdn_reset_p22_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            const Status cap_st = launch(wsb);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK_OK(cap_st);
            const uint64_t cap_p  = qwen4_gdn_p22_prep_launches_for_test(), cap_s = qwen4_gdn_p22_scan_launches_for_test();
            const uint64_t cap_pk = qwen4_gdn_p22_prep_kernel_launches_for_test();
            const uint64_t cap_sk = qwen4_gdn_p22_scan_kernel_launches_for_test();
            p22w4_reset_all();
            CHECK(same_res(ref0, r0));
            if (counts_ok) {
                CHECK(cap_p == gexp && cap_s == gexp && cap_sk == gexp);
                CHECK(cap_pk == ref0.pk && (!tc.qk_rep || cap_pk == gexp));  // every slice of these cases takes the pair prep
            }
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                auto replay = [&]() {
                    prepare();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    P22w4Res r;
                    collect(r, false);
                    return r;
                };
                bool eq0 = true;
                for (int rep = 0; rep < 3; ++rep) {
                    const P22w4Res gr = replay();
                    eq0               = eq0 && same_res(gr, ref0) && gr.ws_guard && gr.o_guard && gr.rec_ok;
                }
                const bool cnt_stable = qwen4_gdn_p22_prep_launches_for_test() == cap_p &&
                                        qwen4_gdn_p22_scan_launches_for_test() == cap_s &&
                                        qwen4_gdn_p22_prep_kernel_launches_for_test() == cap_pk &&
                                        qwen4_gdn_p22_scan_kernel_launches_for_test() == cap_sk;  // replays never enqueue
                // New inputs at the same device addresses (the per-step device data of a captured prefill).
                GdnIn in2 = gdn_gen(rng, T, d);
                if (tc.qk_rep) p22w4_repeat_qk(in2, T, d);
                upload_bytes(dvi.q.view(0, T * qrow), in2.q.data(), T * qrow);
                upload_bytes(dvi.k.view(0, T * qrow), in2.k.data(), T * qrow);
                upload_bytes(dvi.v.view(0, T * qrow), in2.v.data(), T * qrow);
                upload_bytes(dvi.beta.view(0, T * brow), in2.beta.data(), T * brow);
                upload_bytes(dvi.g.view(0, T * brow), in2.g.data(), T * brow);
                const P22w4Res e2  = run(gmode, 1, -1, wsb, false);
                const P22w4Res e20 = run(0, 1, -1, wsb, false);  // P22 = 0 on the new inputs
                const P22w4Res g1  = replay();
                const bool     eq1 = same_res(g1, e2) && same_res(e2, e20) && clean(e2) && g1.ws_guard && g1.o_guard &&
                                 g1.rec_ok && !p22w4_same(e2.o, ref0.o);
                std::printf("  %s p22-w4 %-22s HipGraph %llu-slice capture (pair prep %llu, P22 scan %llu): 3 replays == eager "
                            "%s, updated inputs %s, host counters stable across replays %s\n",
                            (eq0 && eq1 && cnt_stable) ? "ok  " : "FAIL", tc.tag, static_cast<unsigned long long>(cap_p),
                            static_cast<unsigned long long>(cap_pk), static_cast<unsigned long long>(cap_sk),
                            eq0 ? "bit-eq" : "DIFF", eq1 ? "bit-eq" : "DIFF", cnt_stable ? "yes" : "NO");
                CHECK(eq0);
                CHECK(eq1);
                CHECK(cnt_stable);
            }
        }
    }
}

// ================================================ 6. pair-kernel engagement probe ================================================
// GdnDims::qk_repeated_by_ratio = true on NON-repeated q / k violates the pair contract: if k_gdn_chunk_prep_p22_pair really runs,
// head 2j + 1's W / U are computed from head 2j's q / k and the workspace must differ from the W17 kernel's (mode 4 vs mode 2).
// With the flag false the same data keeps the W17 kernel (no pair launch) and the workspace is bit-identical.
[[maybe_unused]] void p22w4_pair_probe_test() {
    std::printf("[p22-w4] pair prep engagement probe (contract violation changes W / U; flag = 0 keeps W17 bit for bit)\n");
    P22w4OverrideGuard guard_ov;
    const bool         counts_ok = p22w4_counts_env_clean();

    Rng          rng(0x22D4B2ULL);
    const size_t T = 2048;
    for (const bool flag : {true, false}) {
        GdnDims d;
        d.num_k_heads          = 8u;
        d.num_v_heads          = 16u;
        d.qk_repeated_by_ratio = flag;
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec  = uint64_t(SZ) * 4u;
        auto           dstate = dalloc(2u * rec);
        const SlotStateView sv{dstate.view(), rec};
        GdnIn                in  = gdn_gen(rng, T, d);  // independent q / k per v-head
        GdnDev               dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        so[T - 1u]           = 1;
        auto           bt    = make_batch({0, int32_t(T)}, {-1}, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws   = dalloc(wsb, false);
        auto           o    = dalloc(T * orow, false);
        auto run = [&](int mode, uint64_t& pk) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            qwen4_gdn_set_scan_p22_override_for_test(mode);
            qwen4_gdn_set_subchunk_p19_override_for_test(1);
            qwen4_gdn_reset_p22_launches_for_test();
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                                dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                                o.view(), ws.view()));
            sync();
            pk = qwen4_gdn_p22_prep_kernel_launches_for_test();
            p22w4_reset_all();
            return p22w4_hash_dev(ws.view(), wsb);
        };
        uint64_t       pk2 = 0, pk4 = 0;
        const uint64_t h2  = run(2, pk2);  // span only: W17 prep (one launch, T = 2048 <= 4096)
        const uint64_t h4  = run(4, pk4);  // span + P22 prep
        const bool     ok  = flag ? (h4 != h2) : (h4 == h2);
        std::printf("  %s p22-w4 probe flag=%d: workspace %s W17 (pair launches %llu)\n", ok ? "ok  " : "FAIL", flag ? 1 : 0,
                    h4 == h2 ? "==" : "!=", static_cast<unsigned long long>(pk4));
        CHECK(ok);
        if (counts_ok) CHECK(pk2 == 0u && pk4 == (flag ? 1u : 0u));
    }
}

[[maybe_unused]] void test_p22_w4_gdn_prefill_gpu() {
    p22w4_reset_all();
    p22w4_knob_test();
    p22w4_reset_all();
    p22w4_prefill_test();
    p22w4_reset_all();
    p22w4_pair_probe_test();
    p22w4_reset_all();
}
