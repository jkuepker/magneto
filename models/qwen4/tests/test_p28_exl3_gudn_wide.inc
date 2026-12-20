// models/qwen4/tests/test_p28_exl3_gudn_wide.inc — Phase 28 (GPU): `MAGNETO_EXL3_W4A8_MOE_GUDN_P28` (single-launch decode routed MoE:
// gate + up + SiLU + H128 + i8 quant + down + in-kernel finalize [+ shared-expert fold]) and `MAGNETO_EXL3_W4A8_WIDE_PF_P28` (k_bits 3..6
// `mul24` dense prefill on the wide BM = 128 x BN = 256 / padded-U4 reconstruct-once GEMM).
//
// Wiring (`models/qwen4/tests/test_qwen4_exl3_gpu.cpp`; this file is never compiled on its own):
//   (1) INSIDE the anonymous namespace, AFTER the P27-C GPU section (it reuses `P27cMoe` / `p27c_make_moe` / `p27c_moe_ref` /
//       `p27c_reset_hooks`, `P27bLin` / `p27b_make_lin` / `p27b_reset_hooks` / `p27b_canary_bad` and the `p25w4_*` helpers):
//         #include "test_p28_exl3_gudn_wide.inc"
//   (2) `main()`, with the other pre-phase pins at the top (both P28 knobs default to 1, so earlier tests that assert pre-P28 launch
//       counters on `launch_exl3_w4a8_moe_p22` M = 1..8 / k_bits 3 `dense_recon` / `dense_preq` M >= 512 must keep the pre-P28 routes):
//         exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
//         exl3_w4a8_set_wide_pf_p28_override_for_test(0);
//   (3) `main()`, after `p27c_moe34_gpu_test();`:
//         exl3_w4a8_moe_set_gudn_p28_override_for_test(-1);
//         exl3_w4a8_set_wide_pf_p28_override_for_test(-1);
//         (void)qwen4_p28_exl3_gudn_wide_gpu_test(); // failures are counted by the CHECKs inside (also returned as `false`)
//
// Uses only the harness (`gpu`, `CHECK` / `CHECK_OK`, `dalloc` / `dup` / `dl` / `upload_bytes` / `sync`, `Rng`, `rand_*`, `bits_f32`, `b2f`,
// `rel_l2_f32`, `HipGraphExec`) and the earlier `.inc` helpers named above; every helper here has a `p28_` prefix.
//
//   (P28-0) Knobs: GUDN override / getter / mode / enabled round trips (-1 / 0 / 1 / 2 / clamp 9 -> 2), WIDE (0 / 1 / clamp 5 -> 1), env
//           defaults (both 1) when unset, `exl3_w4a8_wide_pf_p28_min_m() == 512`, launch-counter resets, RAII -1; host-only
//           `exl3_w4a8_moe_gudn_p28_supported` truth table: (3,3,3) / (3,3,4) / (4,4,4) `mul24`, M = 1..8, I = 128..512 accepted;
//           M = 0 / 9, topk = 9, K != 2048, I = 640, N / 128 = 65, E = 257, (4,4,3) / (3,4,4) / (3,3,5) / (4,4,5), `mul1` down rejected.
//   (P28-1) GUDN routed parity, E = 16, topk = 8, K = N = 2048, I = 512 (TP = 1; Split-K 2 for M = 1 / 2, 1 for M = 4 / 8) and I = 256
//           (TP = 2 shard; Split-K 2 for M <= 4), every mix (3,3,3) / (3,3,4) / (4,4,4), dropped (-1) ids:
//             * reference = `launch_exl3_w4a8_moe_forward` M = 1 per row (never GUDN: no P22 extension), F32 + BF16, FP64 parity;
//             * `rows_exact`: GUDN M = 1 per row, and M = 1 / 2 / 4 / 8 in one call, BITWISE == the reference rows (F32 + BF16);
//             * GUDN (`P28 = 1`) vs the unfused P22 / P23 routes (`P28 = 0`) in the same process: `rel_l2 < 2e-3`, 0 NaN / Inf (the bitwise
//               difference count is reported; the design is 0-bit-diff);
//             * exact GUDN launch-counter deltas (1 per call when on, 0 when off / declined);
//             * explicit `launch_exl3_w4a8_moe_gudn_p28` (ignores the knob) == the reference; unsupported calls (M = 9, `mul1` down,
//               k_bits 5 down, `MOE_I64 = 0`) return false and launch NOTHING (poisoned output untouched, counter unchanged);
//             * `dedup_precomputed = true` (router-dedup tables from `launch_exl3_w4a8_moe_dedup_tables_p22`), M = 2 / 8: mode 1 runs
//               GUDN (counter + 1), mode 2 keeps the dedup route (counter + 0), both bitwise, then mode 1 again on the same workspace;
//             * dirty workspace: (a) `MOE_I64 = 1` with the WHOLE workspace at 0xA5 (+ consecutive runs, no re-zeroing); (b) the default
//               `MOE_I64 = 3` with the `done[]` header at 0xA5 (`acc_i64` zero, the `int64` routes' contract): bitwise, every GUDN header
//               word (column blocks, live Split-K words, ready counters, ticket, global) back to 0, then 2 more consecutive runs bitwise;
//             * HipGraph: GUDN M = 1 and M = 8 captured once, 3 replays with mutated x / ids / weights == eager.
//           Shared expert (I = 512, every mix, TP = 1 BF16 + TP = 2 in-place): mode 1 folds it at M = 1 / 2 / 4 (`shared_mlp_small`) and
//           M = 6 / 8 (`shared_mlp_med_1p`), BITWISE == the standalone `moe_p22` (P28 = 0, no co-dispatch) + `shared_mlp_acc` pair (`y`,
//           `y_bf16`, `sg`), `*out_shared_done` true; mode 2 folds M = 1 only and leaves M = 2 / 4 / 8 to the P22 / P23 co-dispatch.
//   (P28-2) Wide prefill (`launch_exl3_w4a8_dense_recon` + `launch_exl3_w4a8_preq` / `_dense_preq`), k_bits 3 AND 4, K = 2048 / 1024,
//           N = 2048 / 4096, single- and 3-chunk scratch, M = 511 (below the P28 minimum), 512, 600 (M tail), 1024, 2048, F32 + BF16:
//           P28 = 1 vs P28 = 0 BITWISE and `rel_l2 < 1e-3`, 0 NaN / Inf, every output word written; exact P28 launch counts (k_bits 3 AND
//           4: one per chunk at M >= 512, 0 below / at P28 = 0); canaries past `y` / `dense_ws` / `recon_scratch`; row property (the first
//           600 rows of M = 2048 == M = 600); HipGraph capture of the 3-chunk route (k_bits 3 and 4) + 3 replays == eager P28 = 0.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p28_reset_hooks() {
    p27c_reset_hooks(); // p25w4 decode / shared hooks + noatomic / combine-fused / recon
    p27b_reset_hooks(); // dense + grouped-MoE prefill hooks
    exl3_w4a8_moe_set_gudn_p28_override_for_test(-1);
    exl3_w4a8_set_wide_pf_p28_override_for_test(-1);
}

struct P28HookGuard {
    ~P28HookGuard() { p28_reset_hooks(); }
};

inline uint64_t p28_gudn_n() { return exl3_w4a8_moe_get_gudn_p28_launches_for_test(); }
inline uint64_t p28_wide_n() { return exl3_w4a8_get_wide_pf_p28_launches_for_test(); }

// Value of one output word: F32 bits, or a BF16 half widened to 32 bit (`p25w4_bits` / `p27b_bits` layout).
inline double p28_val(uint32_t w, bool f32) {
    return f32 ? static_cast<double>(bits_f32(w)) : static_cast<double>(b2f(static_cast<uint16_t>(w & 0xFFFFu)));
}

inline size_t p28_nonfinite(const std::vector<uint32_t>& v, bool f32) {
    size_t n = 0u;
    for (uint32_t w : v) n += std::isfinite(p28_val(w, f32)) ? 0u : 1u;
    return n;
}

inline double p28_rel_l2(const std::vector<uint32_t>& got, const std::vector<uint32_t>& ref, bool f32) {
    if (got.size() != ref.size()) return 1e9;
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < got.size(); ++i) {
        const double g = p28_val(got[i], f32);
        const double r = p28_val(ref[i], f32);
        if (!std::isfinite(g) || !std::isfinite(r)) return 1e9;
        num += (g - r) * (g - r);
        den += r * r;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

inline size_t p28_count_not(const std::vector<uint32_t>& v, uint32_t pattern) {
    size_t n = 0u;
    for (uint32_t w : v) n += (w == pattern) ? 0u : 1u;
    return n;
}

// ---------------------------------------------------------------------------------------------------------------
// (P28-0) knobs + host-only GUDN shape predicate
// ---------------------------------------------------------------------------------------------------------------
inline void p28_knobs() {
    {
        const P28HookGuard g{};
        exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
        CHECK(exl3_w4a8_moe_get_gudn_p28_override_for_test() == 0 && exl3_w4a8_moe_gudn_p28_mode() == 0u &&
              !exl3_w4a8_moe_gudn_p28_enabled());
        exl3_w4a8_moe_set_gudn_p28_override_for_test(1);
        CHECK(exl3_w4a8_moe_gudn_p28_mode() == 1u && exl3_w4a8_moe_gudn_p28_enabled());
        exl3_w4a8_moe_set_gudn_p28_override_for_test(2);
        CHECK(exl3_w4a8_moe_gudn_p28_mode() == 2u);
        exl3_w4a8_moe_set_gudn_p28_override_for_test(9); // clamps to the maximum mode
        CHECK(exl3_w4a8_moe_get_gudn_p28_override_for_test() == 9 && exl3_w4a8_moe_gudn_p28_mode() == 2u);
        exl3_w4a8_moe_set_gudn_p28_override_for_test(-7); // any negative value = env / default
        CHECK(exl3_w4a8_moe_get_gudn_p28_override_for_test() == -1);

        exl3_w4a8_set_wide_pf_p28_override_for_test(0);
        CHECK(exl3_w4a8_get_wide_pf_p28_override_for_test() == 0 && exl3_w4a8_wide_pf_p28_mode() == 0u && !exl3_w4a8_wide_pf_p28_enabled());
        exl3_w4a8_set_wide_pf_p28_override_for_test(1);
        CHECK(exl3_w4a8_wide_pf_p28_mode() == 1u && exl3_w4a8_wide_pf_p28_enabled());
        exl3_w4a8_set_wide_pf_p28_override_for_test(5); // clamps to 1
        CHECK(exl3_w4a8_get_wide_pf_p28_override_for_test() == 5 && exl3_w4a8_wide_pf_p28_mode() == 1u);
        exl3_w4a8_set_wide_pf_p28_override_for_test(-3);
        CHECK(exl3_w4a8_get_wide_pf_p28_override_for_test() == -1);
        exl3_w4a8_moe_set_gudn_p28_override_for_test(2); // the guard restores -1 on scope exit
        exl3_w4a8_set_wide_pf_p28_override_for_test(0);
    }
    CHECK(exl3_w4a8_moe_get_gudn_p28_override_for_test() == -1);
    CHECK(exl3_w4a8_get_wide_pf_p28_override_for_test() == -1);
    if (p25w4_env_unset("MAGNETO_EXL3_W4A8_MOE_GUDN_P28")) CHECK(exl3_w4a8_moe_gudn_p28_mode() == 0u);
    if (p25w4_env_unset("MAGNETO_EXL3_W4A8_WIDE_PF_P28")) CHECK(exl3_w4a8_wide_pf_p28_mode() == 0u);
    CHECK(exl3_w4a8_wide_pf_p28_min_m() == 512u);
    exl3_w4a8_moe_reset_gudn_p28_launches_for_test();
    exl3_w4a8_reset_wide_pf_p28_launches_for_test();
    CHECK(p28_gudn_n() == 0u && p28_wide_n() == 0u);

    // Host-only predicate: the views carry no device memory (never dereferenced).
    auto view = [](uint32_t E, uint32_t Kd, uint32_t Nd, uint32_t kb, uint8_t cb) {
        Exl3MoeGroupView v{};
        v.E        = E;
        v.K        = Kd;
        v.N        = Nd;
        v.k_bits   = kb;
        v.codebook = cb;
        return v;
    };
    struct S {
        uint32_t M, topk, E, K, I, N, g, u, d;
        uint8_t  cbd;
        bool     want;
    };
    std::vector<S> cases;
    for (const uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
        for (const uint32_t I : {128u, 256u, 384u, 512u}) {
            cases.push_back(S{M, 8u, 16u, 2048u, I, 2048u, 3u, 3u, 3u, 3u, true});
            cases.push_back(S{M, 8u, 16u, 2048u, I, 2048u, 3u, 3u, 4u, 3u, true});
            cases.push_back(S{M, 8u, 16u, 2048u, I, 2048u, 4u, 4u, 4u, 3u, true});
        }
    }
    cases.push_back(S{1u, 1u, 256u, 2048u, 512u, 8192u, 3u, 3u, 4u, 3u, true}); // topk 1, E = 256, N / 128 = 64
    cases.push_back(S{0u, 8u, 16u, 2048u, 512u, 2048u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{9u, 8u, 16u, 2048u, 512u, 2048u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{1u, 9u, 16u, 2048u, 512u, 2048u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{1u, 8u, 16u, 1024u, 512u, 2048u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{1u, 8u, 16u, 2048u, 640u, 2048u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{1u, 8u, 16u, 2048u, 512u, 8320u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{1u, 8u, 257u, 2048u, 512u, 2048u, 3u, 3u, 3u, 3u, false});
    cases.push_back(S{2u, 8u, 16u, 2048u, 512u, 2048u, 4u, 4u, 3u, 3u, false});
    cases.push_back(S{2u, 8u, 16u, 2048u, 512u, 2048u, 3u, 4u, 4u, 3u, false});
    cases.push_back(S{2u, 8u, 16u, 2048u, 512u, 2048u, 3u, 3u, 5u, 3u, false});
    cases.push_back(S{2u, 8u, 16u, 2048u, 512u, 2048u, 4u, 4u, 5u, 3u, false});
    cases.push_back(S{2u, 8u, 16u, 2048u, 512u, 2048u, 3u, 3u, 4u, 2u, false}); // `mul1` down
    size_t pred_bad = 0u;
    for (const S& c : cases) {
        const bool got = exl3_w4a8_moe_gudn_p28_supported(c.M, c.topk, view(c.E, c.K, c.I, c.g, 3u), view(c.E, c.K, c.I, c.u, 3u),
                                                          view(c.E, c.I, c.N, c.d, c.cbd));
        if (got != c.want) {
            std::fprintf(stderr, "  FAIL p28 gudn_supported M=%u topk=%u E=%u K=%u I=%u N=%u kb=(%u,%u,%u) cbd=%u: got %d want %d\n", c.M,
                         c.topk, c.E, c.K, c.I, c.N, c.g, c.u, c.d, static_cast<uint32_t>(c.cbd), got ? 1 : 0, c.want ? 1 : 0);
            ++pred_bad;
        }
    }
    CHECK(pred_bad == 0u);
    std::printf("  ok   p28 knobs (override / getter / clamp / env default / min_m / reset / RAII -1), gudn_supported %zu cases bad=%zu\n",
                cases.size(), pred_bad);
}

// ---------------------------------------------------------------------------------------------------------------
// (P28-1) GUDN routed parity / rows_exact / fallback / dirty workspace / HipGraph
// ---------------------------------------------------------------------------------------------------------------
struct P28Mix {
    uint32_t    g, u, d;
    const char* tag;
};

struct P28GudnTally {
    size_t d_rows     = 0u; // bitwise diffs vs the M = 1 reference rows (must be 0)
    size_t d_off_bits = 0u; // bitwise diffs GUDN vs P28 = 0 (reported; design is 0)
    size_t d_dirty    = 0u;
    size_t d_graph    = 0u;
    size_t d_shared   = 0u;
    size_t sh_miss    = 0u;
    size_t hdr_bad    = 0u;
    size_t cnt_bad    = 0u;
    size_t rej_bad    = 0u;
    size_t nonfin     = 0u;
    size_t n_cases    = 0u;
    double worst_off  = 0.0;
    double worst64    = 0.0;
};

inline void p28_gudn_routes(Rng& r, uint32_t I, const P28Mix& mx, P28GudnTally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, kM = 8u, kAlloc = 16u;
    P27cMoe            mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, mx.g, mx.u, mx.d);
    const auto     x   = rand_bf16(r, size_t(kAlloc) * K, 0.85);
    const auto     idv = p25w4_ids(kAlloc, topk, E, 5u + mx.d);
    const auto     wtv = p25w4_wts(idv.size(), topk, 5u + mx.g);
    DeviceBuffer   d_x = dup(x), d_ids = dup(idv), d_wts = dup(wtv);
    const uint64_t ws_b = exl3_w4a8_moe_ws_bytes(kAlloc, topk, E, K, I, N);
    DeviceBuffer   ws_ref = dalloc(ws_b), ws_on = dalloc(ws_b), ws_off = dalloc(ws_b), ws_dirty = dalloc(ws_b);
    const uint64_t y_b = uint64_t(kAlloc) * N * 4u;
    DeviceBuffer   y_ref = dalloc(y_b), y_refb = dalloc(y_b), y_on = dalloc(y_b), y_off = dalloc(y_b);
    auto cptr = [](const DeviceBuffer& b, uint64_t bytes) -> const void* { return static_cast<const uint8_t*>(b.dev_ptr()) + bytes; };
    auto mptr = [](DeviceBuffer& b, uint64_t bytes) -> void* { return static_cast<uint8_t*>(b.dev_ptr()) + bytes; };
    // `launch_exl3_w4a8_moe_p22` on rows [row0, row0 + M) (no recon scratch, no shared, no precomputed dedup); `y` row-offset too.
    auto p22 = [&](DeviceBuffer& y, DeviceBuffer& ws, uint32_t M, bool f32, uint32_t row0) {
        launch_exl3_w4a8_moe_p22(st, cptr(d_x, uint64_t(row0) * K * 2u), cptr(d_ids, uint64_t(row0) * topk * 4u),
                                 cptr(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv, mptr(y, uint64_t(row0) * N * (f32 ? 4u : 2u)),
                                 ws.dev_ptr(), M, topk, f32, 4u, nullptr, 0u, false, nullptr, nullptr);
    };
    auto poison = [&](DeviceBuffer& y) { CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b)); };
    size_t dd_local = 0u;
    auto   report   = [&](const char* what, uint32_t M, bool f32, size_t dd) {
        if (dd != 0u) {
            std::fprintf(stderr, "  FAIL p28 gudn %s %s I=%u M=%u f32=%d diff=%zu\n", mx.tag, what, I, M, f32 ? 1 : 0, dd);
        }
        dd_local += dd;
    };

    // ---- reference: `launch_exl3_w4a8_moe_forward` M = 1 per row (no P22 extension -> never GUDN), F32 + BF16 ----
    p28_reset_hooks();
    exl3_w4a8_moe_set_i64_override_for_test(3);
    {
        const uint64_t c0 = p28_gudn_n();
        for (uint32_t m = 0u; m < kM; ++m) {
            for (const bool f32 : {true, false}) {
                launch_exl3_w4a8_moe_forward(st, cptr(d_x, uint64_t(m) * K * 2u), cptr(d_ids, uint64_t(m) * topk * 4u),
                                             cptr(d_wts, uint64_t(m) * topk * 4u), mo.gv, mo.uv, mo.dv,
                                             mptr(f32 ? y_ref : y_refb, uint64_t(m) * N * (f32 ? 4u : 2u)), ws_ref.dev_ptr(), 1u, topk, f32,
                                             4u);
            }
        }
        sync();
        t.cnt_bad += (p28_gudn_n() == c0) ? 0u : 1u;
    }
    const auto ref_f = p25w4_bits(y_ref, size_t(kM) * N, true);
    const auto ref_b = p25w4_bits(y_refb, size_t(kM) * N, false);
    t.nonfin += p28_nonfinite(ref_f, true) + p28_nonfinite(ref_b, false);
    auto refv = [&](uint32_t M, bool f32) {
        const auto& rr = f32 ? ref_f : ref_b;
        return std::vector<uint32_t>(rr.begin(), rr.begin() + static_cast<std::ptrdiff_t>(M) * N);
    };
    {
        std::vector<uint32_t> rows(kM);
        for (uint32_t m = 0u; m < kM; ++m) rows[m] = m;
        const auto         ref64 = p27c_moe_ref(mo, x, idv, wtv, rows, topk);
        std::vector<float> g(size_t(kM) * N);
        for (size_t i = 0u; i < g.size(); ++i) g[i] = bits_f32(ref_f[i]);
        const double rl = rel_l2_f32(g, ref64);
        if (rl >= 0.035) std::fprintf(stderr, "  FAIL p28 gudn %s I=%u FP64 rel_l2 %.4f\n", mx.tag, I, rl);
        CHECK(rl < 0.035);
        t.worst64 = std::max(t.worst64, rl);
    }

    // ---- rows_exact: GUDN M = 1 per row (sequential), then M = 1 / 2 / 4 / 8 in one call; P28 = 0 parity ----
    p28_reset_hooks();
    exl3_w4a8_moe_set_i64_override_for_test(3);
    for (const bool f32 : {true, false}) {
        exl3_w4a8_moe_set_gudn_p28_override_for_test(1);
        poison(y_on);
        const uint64_t c0 = p28_gudn_n();
        for (uint32_t m = 0u; m < kM; ++m) p22(y_on, ws_on, 1u, f32, m);
        const auto g = p25w4_bits(y_on, size_t(kM) * N, f32);
        t.cnt_bad += (p28_gudn_n() - c0 == kM) ? 0u : 1u;
        report("M=1-seq", 1u, f32, p25w4_diff(g, refv(kM, f32)));
        ++t.n_cases;
    }
    for (const uint32_t M : {1u, 2u, 4u, 8u}) {
        for (const bool f32 : {true, false}) {
            exl3_w4a8_moe_set_gudn_p28_override_for_test(1);
            poison(y_on);
            uint64_t c0 = p28_gudn_n();
            p22(y_on, ws_on, M, f32, 0u);
            const auto g_on = p25w4_bits(y_on, size_t(M) * N, f32);
            t.cnt_bad += (p28_gudn_n() - c0 == 1u) ? 0u : 1u;
            t.nonfin += p28_nonfinite(g_on, f32);
            report("rows_exact", M, f32, p25w4_diff(g_on, refv(M, f32)));

            exl3_w4a8_moe_set_gudn_p28_override_for_test(0); // the unfused P22 / P23 routes, same process
            poison(y_off);
            c0 = p28_gudn_n();
            p22(y_off, ws_off, M, f32, 0u);
            const auto g_off = p25w4_bits(y_off, size_t(M) * N, f32);
            t.cnt_bad += (p28_gudn_n() == c0) ? 0u : 1u;
            t.nonfin += p28_nonfinite(g_off, f32);
            const double rl = p28_rel_l2(g_on, g_off, f32);
            if (rl >= 2e-3) std::fprintf(stderr, "  FAIL p28 gudn %s I=%u M=%u f32=%d vs P28=0 rel_l2 %.3e\n", mx.tag, I, M, f32 ? 1 : 0, rl);
            CHECK(rl < 2e-3);
            t.worst_off = std::max(t.worst_off, rl);
            t.d_off_bits += p25w4_diff(g_on, g_off);
            ++t.n_cases;
        }
    }

    // ---- explicit launcher (ignores the knob) ----
    exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
    for (const uint32_t M : {1u, 8u}) {
        poison(y_on);
        const uint64_t c0  = p28_gudn_n();
        bool           sd  = true;
        const bool     ran = launch_exl3_w4a8_moe_gudn_p28(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv,
                                                           y_on.dev_ptr(), ws_on.dev_ptr(), M, topk, true, nullptr, &sd);
        const auto     g   = p25w4_bits(y_on, size_t(M) * N, true);
        t.cnt_bad += (ran && !sd && p28_gudn_n() - c0 == 1u) ? 0u : 1u;
        report("explicit", M, true, p25w4_diff(g, refv(M, true)));
        ++t.n_cases;
    }
    // unsupported calls: false, NOTHING launched (poisoned output untouched), counter unchanged
    {
        Exl3MoeGroupView d_mul1 = mo.dv;
        d_mul1.codebook         = 2u;
        Exl3MoeGroupView d_kb5  = mo.dv;
        d_kb5.k_bits            = 5u;
        struct Rej {
            uint32_t                M;
            const Exl3MoeGroupView* d;
            int                     i64;
            const char*             tag;
        };
        const Rej rejs[] = {{9u, &mo.dv, 3, "M=9"}, {2u, &d_mul1, 3, "mul1-down"}, {2u, &d_kb5, 3, "kb5-down"}, {1u, &mo.dv, 0, "MOE_I64=0"}};
        for (const Rej& rj : rejs) {
            exl3_w4a8_moe_set_i64_override_for_test(rj.i64);
            poison(y_on);
            const uint64_t c0  = p28_gudn_n();
            bool           sd  = true;
            const bool     ran = launch_exl3_w4a8_moe_gudn_p28(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, *rj.d,
                                                               y_on.dev_ptr(), ws_on.dev_ptr(), rj.M, topk, true, nullptr, &sd);
            const size_t   touched = p28_count_not(p25w4_bits(y_on, size_t(rj.M) * N, true), 0xA5A5A5A5u);
            const bool     bad     = ran || sd || p28_gudn_n() != c0 || touched != 0u;
            if (bad) {
                std::fprintf(stderr, "  FAIL p28 gudn %s I=%u reject %s: ran=%d sd=%d touched=%zu\n", mx.tag, I, rj.tag, ran ? 1 : 0,
                             sd ? 1 : 0, touched);
            }
            t.rej_bad += bad ? 1u : 0u;
        }
        exl3_w4a8_moe_set_i64_override_for_test(3);
    }

    // ---- `dedup_precomputed = true` (router-dedup tables written into the workspace first): mode 1 runs GUDN anyway (the table is not
    //      needed and leaves no state behind), mode 2 (conservative) keeps the precomputed dedup route; both bitwise, consecutive calls ----
    for (const int mode : {1, 2, 1}) {
        p25w4_pin_decode(1, 1, 1);
        exl3_w4a8_moe_set_gudn_p28_override_for_test(mode);
        for (const uint32_t M : {2u, 8u}) {
            (void)launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), ws_off.dev_ptr(), M, topk, mo.gv, mo.uv, mo.dv);
            poison(y_off);
            const uint64_t c0 = p28_gudn_n();
            launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y_off.dev_ptr(),
                                     ws_off.dev_ptr(), M, topk, true, 4u, nullptr, 0u, /*dedup_precomputed=*/true, nullptr, nullptr);
            const auto     g    = p25w4_bits(y_off, size_t(M) * N, true);
            const uint64_t want = (mode == 1) ? 1u : 0u;
            t.cnt_bad += (p28_gudn_n() - c0 == want) ? 0u : 1u;
            report(mode == 1 ? "dedup-precomputed-gudn" : "dedup-precomputed-mode2", M, true, p25w4_diff(g, refv(M, true)));
            ++t.n_cases;
        }
    }
    p28_reset_hooks();
    exl3_w4a8_moe_set_i64_override_for_test(3);
    t.d_rows += dd_local;
    dd_local = 0u;

    // ---- dirty workspace ----
    exl3_w4a8_moe_set_gudn_p28_override_for_test(1);
    // (a) MOE_I64 = 1: the WHOLE workspace at 0xA5 (the per-call header + `acc_i64` memset runs before the GUDN launch), consecutive runs
    exl3_w4a8_moe_set_i64_override_for_test(1);
    CHECK_OK(gpu.st->memset_async(ws_dirty.view(), 0xA5, ws_b));
    for (const uint32_t M : {1u, 8u}) {
        for (uint32_t rep = 0u; rep < 2u; ++rep) {
            poison(y_on);
            const uint64_t c0 = p28_gudn_n();
            p22(y_on, ws_dirty, M, true, 0u);
            const auto g = p25w4_bits(y_on, size_t(M) * N, true);
            t.cnt_bad += (p28_gudn_n() - c0 == 1u) ? 0u : 1u;
            report("dirty-i64=1", M, true, p25w4_diff(g, refv(M, true)));
            ++t.n_cases;
        }
    }
    // (b) MOE_I64 = 3 (production decode): `acc_i64` zero (the persistent-workspace contract), the `done[]` header (1 KiB at offset 0)
    //     poisoned; every GUDN counter self-heals in-launch and is back to 0 afterwards.
    exl3_w4a8_moe_set_i64_override_for_test(3);
    const uint32_t nkg = I / 128u;
    auto           hdr_bad = [&](uint32_t M) -> size_t {
        const auto     h  = dl<uint32_t>(ws_dirty.view(0, 1024u), 256u);
        const uint32_t P  = M * topk;
        const uint32_t SK = (P * nkg <= 64u) ? 2u : 1u;
        size_t         n  = 0u;
        for (uint32_t w = 0u; w < N / 128u; ++w) n += (h[w] == 0u) ? 0u : 1u;
        for (uint32_t p = 0u; p < P; ++p) {
            n += (h[128u + p] == 0u) ? 0u : 1u;
            const bool live = idv[p] >= 0 && idv[p] < static_cast<int32_t>(E);
            if (SK == 2u && live) {
                for (uint32_t nb = 0u; nb < nkg; ++nb) n += (h[64u + p * nkg + nb] == 0u) ? 0u : 1u;
            }
        }
        n += (h[252] == 0u) ? 0u : 1u;
        n += (h[255] == 0u) ? 0u : 1u;
        return n;
    };
    for (const uint32_t M : {1u, 2u, 4u, 8u}) {
        CHECK_OK(gpu.st->memset_async(ws_dirty.view(), 0, ws_b));
        CHECK_OK(gpu.st->memset_async(ws_dirty.view(0, 1024u), 0xA5, 1024u));
        for (uint32_t rep = 0u; rep < 3u; ++rep) {
            poison(y_on);
            const uint64_t c0 = p28_gudn_n();
            p22(y_on, ws_dirty, M, true, 0u);
            const auto g = p25w4_bits(y_on, size_t(M) * N, true);
            t.cnt_bad += (p28_gudn_n() - c0 == 1u) ? 0u : 1u;
            report("dirty-hdr-i64=3", M, true, p25w4_diff(g, refv(M, true)));
            const size_t hb = hdr_bad(M);
            if (hb != 0u) std::fprintf(stderr, "  FAIL p28 gudn %s I=%u M=%u rep=%u header words not reset: %zu\n", mx.tag, I, M, rep, hb);
            t.hdr_bad += hb;
            ++t.n_cases;
        }
    }
    t.d_dirty += dd_local;
    dd_local = 0u;

    // ---- HipGraph: GUDN captured once, 3 replays with mutated x / ids / weights == eager ----
    for (const uint32_t M : {1u, 8u}) {
        p28_reset_hooks();
        exl3_w4a8_moe_set_i64_override_for_test(3);
        exl3_w4a8_moe_set_gudn_p28_override_for_test(1);
        std::unique_ptr<HipGraphExec> exec;
        const uint64_t                c0 = p28_gudn_n();
        CHECK_OK(gpu.st->begin_capture());
        p22(y_on, ws_on, M, true, 0u);
        CHECK_OK(gpu.st->end_capture(&exec));
        t.cnt_bad += (p28_gudn_n() - c0 == 1u) ? 0u : 1u;
        CHECK(exec != nullptr && exec->valid());
        if (exec == nullptr || !exec->valid()) continue;
        for (uint32_t rep = 1u; rep <= 3u; ++rep) {
            const auto nx   = rand_bf16(r, size_t(M) * K, 0.85);
            const auto nids = p25w4_ids(M, topk, E, 40u + rep + M);
            const auto nwts = p25w4_wts(nids.size(), topk, 60u + rep);
            upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
            upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
            upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
            poison(y_on);
            CHECK_OK(gpu.st->launch_graph(*exec));
            const auto yg = p25w4_bits(y_on, size_t(M) * N, true);
            t.nonfin += p28_nonfinite(yg, true);
            poison(y_off);
            p22(y_off, ws_on, M, true, 0u);
            const size_t dd = p25w4_diff(yg, p25w4_bits(y_off, size_t(M) * N, true));
            if (dd != 0u) std::fprintf(stderr, "  FAIL p28 gudn %s graph I=%u M=%u replay %u diff=%zu\n", mx.tag, I, M, rep, dd);
            t.d_graph += dd;
        }
        upload_bytes(d_x.view(0, x.size() * 2u), x.data(), x.size() * 2u);
        upload_bytes(d_ids.view(0, idv.size() * 4u), idv.data(), idv.size() * 4u);
        upload_bytes(d_wts.view(0, wtv.size() * 4u), wtv.data(), wtv.size() * 4u);
    }
    p28_reset_hooks();
}

// GUDN + `shared_mlp_small` fold == the standalone pair (P28 = 0, no co-dispatch + `launch_exl3_w4a8_shared_mlp_acc`), bitwise.
inline void p28_gudn_shared(Rng& r, const P28Mix& mx, P28GudnTally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, I = 512u, Is = 512u, kM = 8u;
    const bool env_clean = p25w4_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") &&
                           p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") && p25w4_env_unset("MAGNETO_EXL3_MOE_SIMT_SK");
    P27cMoe mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, mx.g, mx.u, mx.d);
    DeviceBuffer d_sg_t = dup(rand_trellis(r, K, Is, 4u)), d_su_t = dup(rand_trellis(r, K, Is, 4u)), d_sd_t = dup(rand_trellis(r, Is, N, 4u));
    DeviceBuffer d_sg_s = dup(rand_f16_signs(r, K)), d_su_s = dup(rand_f16_signs(r, K)), d_sd_s = dup(rand_f16_signs(r, Is));
    DeviceBuffer d_sg_v = dup(rand_f16_scales(r, Is, 0.05, 0.18)), d_su_v = dup(rand_f16_scales(r, Is, 0.05, 0.18));
    DeviceBuffer d_sd_v = dup(rand_f16_scales(r, N, 0.05, 0.18));
    const Exl3LinearView g{d_sg_t.dev_ptr(), d_sg_s.dev_ptr(), d_sg_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    const Exl3LinearView u{d_su_t.dev_ptr(), d_su_s.dev_ptr(), d_su_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    const Exl3LinearView d{d_sd_t.dev_ptr(), d_sd_s.dev_ptr(), d_sd_v.dev_ptr(), Is, N, 4u, kExl3CodebookMul24};
    const uint64_t       moe_ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N);
    const uint64_t       sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kM, K, Is, N);
    const uint64_t       y_b = uint64_t(kM) * N * 4u, yb_b = uint64_t(kM) * N * 2u;
    DeviceBuffer         ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b), ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);
    DeviceBuffer         y_ref = dalloc(y_b), y_p = dalloc(y_b), yb_ref = dalloc(yb_b), yb_p = dalloc(yb_b);
    DeviceBuffer         sg_ref = dalloc(256u), sg_p = dalloc(256u);
    DeviceBuffer         d_mid = dalloc(uint64_t(kM) * Is * 2u), d_dnv = dalloc(uint64_t(kM) * N * 4u);
    DeviceBuffer         d_x = dup(rand_bf16(r, size_t(kM) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
    const auto           idv = p25w4_ids(kM, topk, E, 3u + mx.d);
    DeviceBuffer         d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 3u));
    auto pin = [&](int p22, int gudn) {
        p25w4_pin_decode(1, 1, 1);
        exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(p22);
        exl3_w4a8_set_shared_fuse_p22_override_for_test(p22);
        exl3_w4a8_set_preq_override_for_test(0);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
        exl3_w4a8_set_shared_acc_override_for_test(1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
        exl3_w4a8_set_shared_w13_override_for_test(0);
        exl3_w4a8_set_shared_2k_p20_override_for_test(0);
        exl3_w4a8_moe_set_gudn_p28_override_for_test(gudn);
    };
    auto run = [&](bool ref, uint32_t M, bool tp1, bool* done) {
        DeviceBuffer& y   = ref ? y_ref : y_p;
        DeviceBuffer& yb  = ref ? yb_ref : yb_p;
        DeviceBuffer& sg  = ref ? sg_ref : sg_p;
        DeviceBuffer& wsm = ref ? ws_m_ref : ws_m_p;
        DeviceBuffer& wss = ref ? ws_s_ref : ws_s_p;
        CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
        CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, yb_b));
        CHECK_OK(gpu.st->memset_async(sg.view(), 0xA5, 256u));
        W4SharedFusedArgs a{};
        a.gate_w        = g;
        a.up_w          = u;
        a.down_w        = d;
        a.gate_inp_bf16 = d_gi.dev_ptr();
        a.sg_f32        = sg.dev_ptr();
        a.y_out_bf16    = tp1 ? yb.dev_ptr() : nullptr;
        a.ws            = wss.dev_ptr();
        a.ws_bytes      = sh_ws_b;
        launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), wsm.dev_ptr(), M,
                                 topk, true, 4u, nullptr, 0u, false, &a, done);
        if (!*done) {
            launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), sg.dev_ptr(),
                                            y.dev_ptr(), d_dnv.dev_ptr(), wss.dev_ptr(), M, 4u, true, a.y_out_bf16);
        }
        sync();
    };
    // expect: 1 = GUDN with the shared fold (counter + 1, `done` when the env does not re-route; M <= 4 `shared_mlp_small`, M = 6 / 8
    // `shared_mlp_med_1p`), 0 = GUDN declines (mode 2 = conservative: the P22 / P23 co-dispatch keeps the call, counter + 0 when the env
    // does not re-route).
    struct Arm {
        uint32_t M;
        int      gudn;
        int      expect;
    };
    const Arm arms[] = {{1u, 1, 1}, {2u, 1, 1}, {4u, 1, 1}, {6u, 1, 1}, {8u, 1, 1}, {1u, 2, 1}, {2u, 2, 0}, {4u, 2, 0}, {8u, 2, 0}};
    for (const Arm& am : arms) {
        for (const bool tp1 : {true, false}) {
            pin(0, 0);
            bool done_ref = false;
            run(true, am.M, tp1, &done_ref);
            pin(1, am.gudn);
            bool           done = false;
            const uint64_t c0   = p28_gudn_n();
            run(false, am.M, tp1, &done);
            const uint64_t dl_n = p28_gudn_n() - c0;
            size_t         dd   = p25w4_diff(p25w4_bits(y_p, size_t(am.M) * N, true), p25w4_bits(y_ref, size_t(am.M) * N, true));
            if (tp1) dd += p25w4_diff(p25w4_bits(yb_p, size_t(am.M) * N, false), p25w4_bits(yb_ref, size_t(am.M) * N, false));
            dd += p25w4_diff(dl<uint32_t>(sg_p.view(), am.M), dl<uint32_t>(sg_ref.view(), am.M));
            bool miss = done_ref;
            if (am.expect == 1) miss = miss || dl_n != 1u || (env_clean && !done);
            if (am.expect == 0 && env_clean) miss = miss || dl_n != 0u;
            if (dd != 0u || miss) {
                std::fprintf(stderr, "  FAIL p28 gudn %s shared M=%u gudn=%d tp1=%d diff=%zu done=%d/%d launches=%llu\n", mx.tag, am.M,
                             am.gudn, tp1 ? 1 : 0, dd, done ? 1 : 0, done_ref ? 1 : 0, static_cast<unsigned long long>(dl_n));
            }
            t.d_shared += dd;
            t.sh_miss += miss ? 1u : 0u;
            ++t.n_cases;
        }
    }
    p28_reset_hooks();
}

// ---------------------------------------------------------------------------------------------------------------
// (P28-2) wide k_bits 3 dense prefill (and the unchanged k_bits 4 P27-B route)
// ---------------------------------------------------------------------------------------------------------------
inline void p28_wide(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t kMmax  = 2048u;
    constexpr uint64_t kTailB = 4096u;
    struct Cfg {
        uint32_t    K, N, kb;
        uint64_t    cols; // recon scratch columns (route 0): N = one chunk, less = several chunks
        const char* tag;
    };
    const Cfg cfgs[] = {
        {2048u, 2048u, 3u, 2048u, "kb3 K2048 N2048"},          // BN = 256 at M = 2048, padded U4 below
        {2048u, 4096u, 3u, 4096u, "kb3 K2048 N4096"},          // BN = 256 from M = 1024
        {2048u, 4096u, 3u, 1536u, "kb3 K2048 N4096 3-chunk"},  // chunks 1536 / 1536 / 1024 columns
        {1024u, 2048u, 3u, 2048u, "kb3 K1024 N2048 TP2-row"},  // row-parallel shard (K halved)
        {2048u, 2048u, 4u, 2048u, "kb4 K2048 N2048"},          // k_bits 4: P28 engages ahead of the P19..P27 cascade
        {2048u, 4096u, 4u, 4096u, "kb4 K2048 N4096"},
        {2048u, 4096u, 4u, 1536u, "kb4 K2048 N4096 3-chunk"},
        {1024u, 2048u, 4u, 2048u, "kb4 K1024 N2048 TP2-row"},
    };
    const uint32_t Ms[] = {511u, 512u, 600u, 1024u, 2048u};
    size_t         d_bits = 0u, cnt_bad = 0u, tail_bad = 0u, nonfin = 0u, n_cases = 0u, d_rows = 0u, d_graph = 0u, unwritten = 0u;
    double         worst = 0.0;
    uint64_t       n_wide = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        P27bLin        w;
        p27b_make_lin(r, w, K, N, cf.kb);
        const auto     xv   = rand_bf16(r, size_t(kMmax) * K, 0.85);
        DeviceBuffer   d_x  = dup(xv);
        const uint64_t ws_b = exl3_w4a8_dense_ws_bytes(kMmax, K, N);
        DeviceBuffer   d_ws = dalloc(ws_b + kTailB);
        const uint64_t y_b  = uint64_t(kMmax) * N * 4u + kTailB;
        DeviceBuffer   d_y0 = dalloc(y_b), d_y1 = dalloc(y_b);
        const uint64_t rs_b = uint64_t(K) * cf.cols;
        DeviceBuffer   d_rs = dalloc(rs_b + kTailB, false);
        const uint64_t chunk_n  = std::min<uint64_t>(N, cf.cols);
        const uint64_t n_chunks = (N + chunk_n - 1u) / chunk_n;
        // One call on rows [0, M); returns the P28 launch delta. `route` 0 = `dense_recon` (caller scratch), 1 = `preq` + `dense_preq`.
        auto run = [&](DeviceBuffer& y, int p28, int route, uint32_t M, bool f32) -> uint64_t {
            exl3_w4a8_set_wide_pf_p28_override_for_test(p28);
            CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
            CHECK_OK(gpu.st->memset_async(d_ws.view(ws_b, kTailB), 0x5C, kTailB));
            CHECK_OK(gpu.st->memset_async(d_rs.view(rs_b, kTailB), 0x5C, kTailB));
            const uint64_t c0 = p28_wide_n();
            if (route == 0) {
                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, M, f32, 4u, false);
            } else {
                launch_exl3_w4a8_preq(st, d_x.dev_ptr(), w.w.suh_f16, d_ws.dev_ptr(), M, K, /*need_sum_a=*/false);
                launch_exl3_w4a8_dense_preq(st, w.w, y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
            }
            sync();
            const uint64_t dn = p28_wide_n() - c0;
            tail_bad += p27b_canary_bad(y, uint64_t(M) * N * (f32 ? 4u : 2u), kTailB / 2u, 0xA5u);
            tail_bad += p27b_canary_bad(d_ws, ws_b, kTailB, 0x5Cu);
            if (route == 0) tail_bad += p27b_canary_bad(d_rs, rs_b, kTailB, 0x5Cu);
            return dn;
        };
        for (const uint32_t M : Ms) {
            // Both dtypes where BN = 256 can engage (M >= 1024); below, alternate (511 -> F32, 512 / 600 -> BF16).
            const bool     dtypes[2] = {(M >= 1024u) || (((M / 512u) % 2u) == 0u), false};
            const uint32_t n_dt      = (M >= 1024u) ? 2u : 1u;
            for (const int route : {0, 1}) {
                if (route == 1 && cf.cols != N) continue; // the in-workspace scratch has its own chunking
                for (uint32_t di = 0u; di < n_dt; ++di) {
                    const bool     f32  = dtypes[di];
                    const bool     wide = M >= 512u; // k_bits 3 and 4 alike (`mul24`)
                    const uint64_t dn1  = run(d_y1, 1, route, M, f32);
                    const auto     y1   = p25w4_bits(d_y1, size_t(M) * N, f32);
                    const uint64_t dn0  = run(d_y0, 0, route, M, f32);
                    const auto     y0   = p25w4_bits(d_y0, size_t(M) * N, f32);
                    // Expected P28 launches: M >= 512 (k_bits 3 and 4): one per chunk (route 0: the caller-scratch chunking; route 1: the
                    // in-workspace carve, one N-wide chunk -- the p27b route-1 assumption); never for M < 512 or P28 = 0.
                    const bool cnt_ok = dn0 == 0u && (wide ? (dn1 == ((route == 0) ? n_chunks : 1u)) : dn1 == 0u);
                    if (!cnt_ok) {
                        std::fprintf(stderr, "  FAIL p28 wide counters %s M=%u route=%d: P28=1 %llu (chunks %llu, wide %d), P28=0 %llu\n",
                                     cf.tag, M, route, static_cast<unsigned long long>(dn1), static_cast<unsigned long long>(n_chunks),
                                     wide ? 1 : 0, static_cast<unsigned long long>(dn0));
                    }
                    cnt_bad += cnt_ok ? 0u : 1u;
                    n_wide += dn1;
                    nonfin += p28_nonfinite(y1, f32) + p28_nonfinite(y0, f32);
                    // Both arms must have WRITTEN every output word (a bitwise match of two untouched poisoned buffers proves nothing).
                    const uint32_t pat = f32 ? 0xA5A5A5A5u : 0x0000A5A5u;
                    unwritten += (y1.size() - p28_count_not(y1, pat)) + (y0.size() - p28_count_not(y0, pat));
                    const size_t dd = p25w4_diff(y1, y0);
                    const double rl = p28_rel_l2(y1, y0, f32);
                    if (dd != 0u || rl >= 1e-3) {
                        std::fprintf(stderr, "  FAIL p28 wide %s M=%u route=%d f32=%d: diff=%zu rel_l2=%.3e\n", cf.tag, M, route, f32 ? 1 : 0,
                                     dd, rl);
                    }
                    CHECK(rl < 1e-3);
                    worst = std::max(worst, rl);
                    d_bits += dd;
                    ++n_cases;
                }
            }
        }
        // Row property (P28 = 1): the first 600 rows of M = 2048 == the M = 600 call (BN = 256 vs padded-U4 tiles, M tail).
        if (cf.cols == N) {
            (void)run(d_y1, 1, 0, 2048u, true);
            const auto full = p25w4_bits(d_y1, size_t(600u) * N, true);
            (void)run(d_y0, 1, 0, 600u, true);
            d_rows += p25w4_diff(p25w4_bits(d_y0, size_t(600u) * N, true), full);
        }
        // HipGraph: the multi-chunk route (k_bits 3 and 4, M = 1024) captured once, 3 replays with mutated activations == eager P28 = 0.
        if (cf.cols != N) {
            constexpr uint32_t M = 1024u;
            exl3_w4a8_set_wide_pf_p28_override_for_test(1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y1.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, M, true, 4u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                    const auto nx = rand_bf16(r, size_t(M) * K, 0.85);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    CHECK_OK(gpu.st->memset_async(d_y1.view(), 0xA5, y_b));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p25w4_bits(d_y1, size_t(M) * N, true);
                    nonfin += p28_nonfinite(yg, true);
                    (void)run(d_y0, 0, 0, M, true);
                    const size_t dd = p25w4_diff(yg, p25w4_bits(d_y0, size_t(M) * N, true));
                    if (dd != 0u) std::fprintf(stderr, "  FAIL p28 wide graph %s replay %u diff=%zu\n", cf.tag, rep, dd);
                    d_graph += dd;
                }
            }
            upload_bytes(d_x.view(0, xv.size() * 2u), xv.data(), xv.size() * 2u);
        }
    }
    p28_reset_hooks();
    CHECK(d_bits == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfin == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_graph == 0u);
    CHECK(unwritten == 0u);
    std::printf("  ok   p28 wide pf (kb3 + kb4, M=511..2048, F32/BF16, 2 routes): P28=1 vs P28=0 diff=%zu rel_l2<=%.2e (%zu cases), "
                "P28 GEMM chunks=%llu, counters bad=%zu, canaries bad=%zu, unwritten=%zu, rows diff=%zu, graph diff=%zu, nonfinite=%zu\n",
                d_bits, worst, n_cases, static_cast<unsigned long long>(n_wide), cnt_bad, tail_bad, unwritten, d_rows, d_graph, nonfin);
}

inline bool qwen4_p28_exl3_gudn_wide_gpu_test() {
    std::printf("[P28] EXL3 W4A8 MOE_GUDN_P28 (single-launch decode MoE) + WIDE_PF_P28 (k_bits 3 wide prefill GEMM)...\n");
    const int    fail0 = g_failures;
    P28HookGuard guard;
    Rng          r(2801u);
    p28_knobs();

    const P28Mix mixes[] = {{3u, 3u, 3u, "(3,3,3)"}, {3u, 3u, 4u, "(3,3,4)"}, {4u, 4u, 4u, "(4,4,4)"}};
    P28GudnTally t;
    for (const uint32_t I : {512u, 256u}) { // TP = 1, TP = 2 shard
        for (const P28Mix& mx : mixes) p28_gudn_routes(r, I, mx, t);
    }
    for (const P28Mix& mx : mixes) p28_gudn_shared(r, mx, t);
    CHECK(t.d_rows == 0u);
    CHECK(t.d_dirty == 0u);
    CHECK(t.hdr_bad == 0u);
    CHECK(t.d_graph == 0u);
    CHECK(t.d_shared == 0u);
    CHECK(t.sh_miss == 0u);
    CHECK(t.cnt_bad == 0u);
    CHECK(t.rej_bad == 0u);
    CHECK(t.nonfin == 0u);
    std::printf("  ok   p28 gudn (3,3,3)/(3,3,4)/(4,4,4) I=512/256 M=1..8: rows_exact diff=%zu, vs P28=0 rel_l2<=%.2e (bitwise diff %zu), "
                "FP64 rel_l2<=%.4f, dirty diff=%zu hdr_bad=%zu, graph diff=%zu, shared diff=%zu miss=%zu, counters bad=%zu, reject bad=%zu, "
                "nonfinite=%zu (%zu cases)\n",
                t.d_rows, t.worst_off, t.d_off_bits, t.worst64, t.d_dirty, t.hdr_bad, t.d_graph, t.d_shared, t.sh_miss, t.cnt_bad,
                t.rej_bad, t.nonfin, t.n_cases);

    p28_wide(r);
    p28_reset_hooks();
    return g_failures == fail0;
}
