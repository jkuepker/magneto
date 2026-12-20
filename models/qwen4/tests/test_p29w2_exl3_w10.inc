// models/qwen4/tests/test_p29w2_exl3_w10.inc — Phase 29 Wave 2 [P29-W2] 4-deep trellis-pipelined `dedup_w13_w10_p29w2` + `I == 256`
// 2-column-block fusion on the `PREQ = 0` W10 route (`MAGNETO_EXL3_W4A8_W10_P29W2`): knob / hook contracts, 0-bit-diff route parity,
// launch counters, ineligible layers / routes, P23 shared co-dispatch, HipGraph (GPU).
//
// Wiring (the coordinator applies these 3 lines; this file is never compiled on its own):
//
//   models/qwen4/tests/test_qwen4_exl3_gpu.cpp
//     (1) INSIDE the anonymous namespace, right AFTER `#include "test_p29_dedup_w13.inc"` (reuses the `p25w4_*` helpers of
//         test_p25_w4_exl3_kb3.inc and `P27cMoe` / `p27c_make_moe` / `p27c_reset_hooks` of test_p27c_moe34.inc; no includes, no `main`):
//           #include "test_p29w2_exl3_w10.inc"
//     (2) main(), after `exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(0);` (pre-P29W2 tests assert pre-P29W2 W10 routes):
//           exl3_w4a8_moe_set_w10_p29w2_override_for_test(0);
//     (3) main(), after `p29_dedup_w13_gpu_test();`:
//           exl3_w4a8_moe_set_w10_p29w2_override_for_test(-1); p29w2_exl3_w10_gpu_test();   // (== run_p29w2_exl3_w10_tests())
//
// Coverage (topk = 8, K = N = 2048, `mul24` gate / up, every MoE output F32):
//   (P29W2-0) Knobs: override / getter round trips (0 / 1 / 2 / 7 -> clamp 2), negative -> -1, env default 2 when unset, `*_active`,
//             counter slots < kExl3W4A8P15KernelCount, `exl3_w4a8_reset_p29w2_launch_counts_for_test`.
//   (P29W2-1) Standalone W10 route (PREQ = 0, PREPQ_W16 = 0, DEDUP_W10 = 1, OPT = 1, OPT2 / W12 / W15 / P20 / NB4_P24 / GUDN / FUSED /
//             WMMA_FUSED = 0), E = 64, (3, 3, 4) / (4, 4, 4) x I in {256, 512} x 4 routing patterns x M in {2, 4, 8, 12, 16} x
//             W10_P29W2 in {0, 1, 2}: BITWISE == the M = 1 rows AND == the mode-0 output; counters `kDedupW10` +1,
//             `kDedupW13W10P29W2` +1 iff mode >= 1, `kDedupW13W10Nb2P29W2` +1 iff the column-block rule picks 2. Explicit `DEDUP_W10` 3 / 2
//             pins, `DEDUP_W13_NB4_P24 = 1` precedence, `DEDUP_CNT1 = 0`, HipGraph (I = 256, M = 8 / 16, mode 2, mutated ids) == eager.
//   (P29W2-2) Ineligible: (5, 5, 4) `mul24` and (4, 4, 4) `mul1` on the W10 route, (3, 3, 4) on the PREQ = 1 route -> P29W2 counters 0,
//             mode 2 == mode 0 bitwise.
//   (P29W2-3) P23 `SHARED_FUSE_DEDUP_P23` co-dispatch (routed P29W2 slice), (3, 3, 4) / (4, 4, 4) x I in {256, 512} x M in {2, 4, 8, 12, 16}
//             x TP = 1 / 2 x precomputed tables off / on x modes 0 / 1 / 2: `y`, `y_bf16`, `sg` BITWISE == the standalone `moe_p22` +
//             `shared_mlp_acc` pair; `*done`, P22 / P23 / W10 / P29W2 / precomp counter deltas; HipGraph (I = 256, M = 8, TP = 2) == eager.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p29w2_reset_hooks() {
    p27c_reset_hooks(); // p25w4 hooks + noatomic / combine / recon
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
    exl3_w4a8_moe_set_gudn_p28_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(-1);
    exl3_w4a8_moe_set_w10_p29w2_override_for_test(-1);
}

struct P29w2HookGuard {
    ~P29w2HookGuard() { p29w2_reset_hooks(); }
};

// The production `PREQ = 0` W10 decode route (4-pair tiles for every M = 2..16, `dedup_w2_p24` mode 1, P18 finalize, `int64` mode 3), GUDN
// off, plus the `DEDUP_W10` / `NB4_P24` / `CNT1` test values and the P29W2 mode.
inline void p29w2_pin_w10(int mode, int w10 = 1, int nb4 = 0, int cnt1 = 1) {
    p29w2_reset_hooks();
    p25w4_pin_decode(1, nb4, 1);
    exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
    exl3_w4a8_set_preq_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w10_override_for_test(w10);
    exl3_w4a8_moe_set_dedup_cnt1_override_for_test(cnt1);
    exl3_w4a8_moe_set_w10_p29w2_override_for_test(mode);
}

// Host replica of `w4_w10_p29w2_cols` (eligible layer) on top of `w4_dedup_w10_nbcols`: P29W2 column blocks per workgroup (0 = legacy body).
inline uint32_t p29w2_want_cols(int mode, int w10, uint32_t M, uint32_t topk, uint32_t I) {
    if (mode <= 0) return 0u;
    const uint32_t nbk   = I >> 7;
    auto           nbcol = [&](int w) -> uint32_t {
        if (nbk < 2u) return 1u;
        if (w == 2) return 2u;
        if (w == 3) return 1u;
        return (uint64_t(M) * topk * ((nbk + 1u) >> 1) >= 80u) ? 2u : 1u;
    };
    if (w10 == 2 || w10 == 3) return nbcol(w10); // explicit `DEDUP_W10` test pin
    if (mode >= 2 && nbk == 2u) return 2u;       // I == 256 fusion
    return nbcol(w10);
}

// Every counter slot this file asserts on (deltas compared as a whole).
struct P29w2Cnt {
    uint64_t w10 = 0u, p29w2 = 0u, nb2 = 0u, nb4 = 0u, p23 = 0u, p22 = 0u, pre = 0u;
    bool     operator==(const P29w2Cnt&) const = default;
};

inline P29w2Cnt p29w2_cnt() {
    using K = Exl3W4A8P15Kernel;
    return {p25w4_cnt(K::kDedupW10),          p25w4_cnt(K::kDedupW13W10P29W2), p25w4_cnt(K::kDedupW13W10Nb2P29W2),
            p25w4_cnt(K::kDedupW13Nb4P24),    p25w4_cnt(K::kSharedFuseDedupP23), p25w4_cnt(K::kSharedFuseP22),
            p25w4_cnt(K::kDedupPrecompP22)};
}

inline P29w2Cnt p29w2_delta(const P29w2Cnt& c0) {
    const P29w2Cnt c = p29w2_cnt();
    return {c.w10 - c0.w10, c.p29w2 - c0.p29w2, c.nb2 - c0.nb2, c.nb4 - c0.nb4, c.p23 - c0.p23, c.p22 - c0.p22, c.pre - c0.pre};
}

inline void p29w2_print_cnt(const char* tag, const P29w2Cnt& c) {
    std::fprintf(stderr, "    %s: w10=%llu p29w2=%llu nb2=%llu nb4=%llu p23=%llu p22=%llu precomp=%llu\n", tag,
                 static_cast<unsigned long long>(c.w10), static_cast<unsigned long long>(c.p29w2), static_cast<unsigned long long>(c.nb2),
                 static_cast<unsigned long long>(c.nb4), static_cast<unsigned long long>(c.p23), static_cast<unsigned long long>(c.p22),
                 static_cast<unsigned long long>(c.pre));
}

// Routing patterns (rows depend on the token index only, so the first M tokens of the 16-token table ARE the M-token routing):
//   0 `spread`: token m -> experts (8 m + k) % E (E = 64: cnt 1 up to M = 8, cnt 2 at M = 12 / 16);
//   1 `hot`:    every token -> experts 0 .. topk - 1 (cnt = M: 4-pair tiles split 4 + 4 + ...);
//   2 `mixed`:  `p25w4_ids` (even tokens share a pool of topk + 2, odd tokens spread over E, slots dropped);
//   3 `rand`:   topk distinct experts per token from a pool of min(20, E) (cnt 1 .. ~6, incl. 3), every 11th slot dropped (-1).
inline std::vector<int32_t> p29w2_ids(uint32_t pat, uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
    if (pat == 2u) return p25w4_ids(M, topk, E, salt);
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk, -1);
    Rng                  r(2900u + salt);
    const uint32_t       n = std::min(20u, E);
    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t pool[20];
        for (uint32_t q = 0u; q < n; ++q) pool[q] = q;
        for (uint32_t k = 0u; k < topk; ++k) {
            const size_t p = static_cast<size_t>(m) * topk + k;
            if (pat == 0u) {
                ids[p] = static_cast<int32_t>((m * topk + k) % E);
            } else if (pat == 1u) {
                ids[p] = static_cast<int32_t>(k % E);
            } else {
                const uint32_t j = k + r.u32() % (n - k); // partial Fisher-Yates: distinct experts per token
                std::swap(pool[k], pool[j]);
                ids[p] = ((p + salt) % 11u == 10u) ? -1 : static_cast<int32_t>(pool[k]);
            }
        }
    }
    return ids;
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W2-0) knobs / hooks / counters
// ---------------------------------------------------------------------------------------------------------------
inline void p29w2_knob_tests() {
    size_t bad = 0u;
    for (const int v : {0, 1, 2, 7}) {
        exl3_w4a8_moe_set_w10_p29w2_override_for_test(v);
        const uint32_t want = static_cast<uint32_t>(std::min(v, 2));
        bad += (exl3_w4a8_moe_get_w10_p29w2_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_moe_w10_p29w2_mode() == want) ? 0u : 1u;
        bad += (exl3_w4a8_moe_w10_p29w2_active() == (want != 0u)) ? 0u : 1u;
    }
    exl3_w4a8_moe_set_w10_p29w2_override_for_test(-5); // any negative = unset
    bad += (exl3_w4a8_moe_get_w10_p29w2_override_for_test() == -1) ? 0u : 1u;
    if (p25w4_env_unset("MAGNETO_EXL3_W4A8_W10_P29W2")) {
        bad += (exl3_w4a8_moe_w10_p29w2_mode() == 1u) ? 0u : 1u;
        bad += exl3_w4a8_moe_w10_p29w2_active() ? 0u : 1u;
    }
    for (Exl3W4A8P15Kernel k : {Exl3W4A8P15Kernel::kDedupW13W10P29W2, Exl3W4A8P15Kernel::kDedupW13W10Nb2P29W2}) {
        bad += (static_cast<uint32_t>(k) < kExl3W4A8P15KernelCount) ? 0u : 1u;
    }
    exl3_w4a8_reset_p29w2_launch_counts_for_test();
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W10P29W2) == 0u) ? 0u : 1u;
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W10Nb2P29W2) == 0u) ? 0u : 1u;
    p29w2_reset_hooks();
    CHECK(bad == 0u);
    std::printf("  ok   p29w2 knobs: override round trips / clamp / env default 1 / counter slots / reset (bad=%zu)\n", bad);
}

struct P29w2Stats {
    size_t d_ref = 0u, d_legacy = 0u, cnt_bad = 0u, nonfin = 0u, d_graph = 0u, n_cases = 0u;
};

// ---------------------------------------------------------------------------------------------------------------
// (P29W2-1) standalone W10 route parity + counters + pins + HipGraph
// ---------------------------------------------------------------------------------------------------------------
inline void p29w2_moe_routes(Rng& r, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t I, P29w2Stats& S) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 64u, topk = 8u, K = 2048u, N = 2048u, kM = 16u;
    P27cMoe            mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, kbg, kbu, kbd);
    DeviceBuffer   d_x = dup(rand_bf16(r, static_cast<size_t>(kM) * K, 0.85)), d_ids = dalloc(uint64_t(kM) * topk * 4u);
    DeviceBuffer   d_wts = dup(p25w4_wts(size_t(kM) * topk, topk, 31u));
    const uint64_t ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N), y_b = uint64_t(kM) * N * 4u;
    DeviceBuffer   ws_ref = dalloc(ws_b), ws_p = dalloc(ws_b); // persistent (`int64` mode 3: zero at first use)
    DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), y_q = dalloc(y_b);
    auto off = [](const DeviceBuffer& b, uint64_t bytes) -> const void* { return static_cast<const uint8_t*>(b.dev_ptr()) + bytes; };
    auto fwd = [&](DeviceBuffer& y, DeviceBuffer& ws, uint32_t M, uint32_t row0) {
        launch_exl3_w4a8_moe_forward(st, off(d_x, uint64_t(row0) * K * 2u), off(d_ids, uint64_t(row0) * topk * 4u),
                                     off(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv,
                                     static_cast<uint8_t*>(y.dev_ptr()) + uint64_t(row0) * N * 4u, ws.dev_ptr(), M, topk, true, 4u);
    };
    auto run = [&](uint32_t M) {
        CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
        fwd(y_p, ws_p, M, 0u);
        return p25w4_bits(y_p, static_cast<size_t>(M) * N, true);
    };
    auto upload_ids = [&](const std::vector<int32_t>& v) { upload_bytes(d_ids.view(0, v.size() * 4u), v.data(), v.size() * 4u); };
    const bool  env_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M"); // else M = 12 / 16 may fall back to 8-pair tiles
    const char* pats[]    = {"spread", "hot", "mixed", "rand"};

    // One W10-route arm: BITWISE == `ref_m` (and == `legacy` when given) + exact counter deltas. `nb4 = 1` is only passed where the
    // NB4_P24 rule picks 4 column blocks (I = 512, M = 8), which then takes precedence over P29W2.
    auto arm = [&](const char* what, uint32_t pat, uint32_t M, int mode, int w10, int nb4, int cnt1, const std::vector<uint32_t>& ref_m,
                   const std::vector<uint32_t>* legacy) {
        p29w2_pin_w10(mode, w10, nb4, cnt1);
        const P29w2Cnt c0   = p29w2_cnt();
        auto           g    = run(M);
        const P29w2Cnt d    = p29w2_delta(c0);
        const uint32_t cols = (nb4 >= 1) ? 0u : p29w2_want_cols(mode, w10, M, topk, I);
        P29w2Cnt       want;
        want.w10   = 1u;
        want.p29w2 = (cols != 0u) ? 1u : 0u;
        want.nb2   = (cols == 2u) ? 1u : 0u;
        want.nb4   = (nb4 >= 1) ? 1u : 0u;
        const bool   cbad = env_clean && (!(d == want) || exl3_w4a8_moe_dedup_tile_p22(M, topk, mo.gv, mo.uv, mo.dv) != 4u);
        const size_t dr   = p25w4_diff(g, ref_m);
        const size_t dleg = (legacy != nullptr) ? p25w4_diff(g, *legacy) : 0u;
        S.nonfin += p25w4_nonfinite(g);
        if (dr != 0u || dleg != 0u || cbad) {
            std::fprintf(stderr, "  FAIL p29w2 %s (%u,%u,%u) I=%u %s M=%u mode=%d w10=%d nb4=%d cnt1=%d: diff vs M=1 rows %zu, vs legacy %zu\n",
                         what, kbg, kbu, kbd, I, pats[pat], M, mode, w10, nb4, cnt1, dr, dleg);
            if (cbad) {
                p29w2_print_cnt("got ", d);
                p29w2_print_cnt("want", want);
            }
        }
        S.d_ref += dr;
        S.d_legacy += dleg;
        S.cnt_bad += cbad ? 1u : 0u;
        ++S.n_cases;
        return g;
    };

    for (uint32_t pat = 0u; pat < 4u; ++pat) {
        upload_ids(p29w2_ids(pat, kM, topk, E, 7u + pat));
        // reference: M = 1 per row (no dedup route; the P29W2 knob never applies to M = 1)
        p29w2_reset_hooks();
        exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
        for (uint32_t m = 0u; m < kM; ++m) fwd(y_ref, ws_ref, 1u, m);
        const auto ref = p25w4_bits(y_ref, static_cast<size_t>(kM) * N, true);
        S.nonfin += p25w4_nonfinite(ref);

        for (const uint32_t M : {2u, 4u, 8u, 12u, 16u}) {
            const std::vector<uint32_t> ref_m(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(M) * N);
            const auto                  legacy = arm("w10", pat, M, 0, 1, 0, 1, ref_m, nullptr); // mode 0 = the legacy body
            for (const int mode : {1, 2}) arm("w10", pat, M, mode, 1, 0, 1, ref_m, &legacy);
            if (I == 256u && M == 8u) {
                arm("DEDUP_W10=3", pat, M, 2, 3, 0, 1, ref_m, &legacy); // test pin 1 column block beats the I == 256 fusion
                arm("CNT1=0", pat, M, 2, 1, 0, 0, ref_m, &legacy);      // cnt == 1 tiles through the MR = 1 dispatch
            }
            if (I == 512u && M == 4u) arm("DEDUP_W10=2", pat, M, 1, 2, 0, 1, ref_m, &legacy); // test pin 2 column blocks
            if (I == 512u && M == 8u) arm("NB4_P24=1", pat, M, 2, 1, 1, 1, ref_m, &legacy);   // NB4 precedence
        }
    }

    // HipGraph (I = 256): mode 2 captured once per M (fixed grids, `blockIdx.y >= counts[0]` exits), replayed with mutated ids == eager.
    if (I == 256u) {
        for (const uint32_t M : {8u, 16u}) {
            p29w2_pin_w10(2);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            fwd(y_q, ws_p, M, 0u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 4u; ++rep) {
                upload_ids(p29w2_ids(rep, kM, topk, E, 50u + rep));
                CHECK_OK(gpu.st->memset_async(y_q.view(), 0xA5, y_b));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto yg = p25w4_bits(y_q, static_cast<size_t>(M) * N, true);
                S.nonfin += p25w4_nonfinite(yg);
                const size_t dd = p25w4_diff(yg, run(M));
                if (dd != 0u) std::fprintf(stderr, "  FAIL p29w2 graph (%u,%u,%u) I=%u M=%u replay %u diff=%zu\n", kbg, kbu, kbd, I, M, rep, dd);
                S.d_graph += dd;
            }
        }
    }
    p29w2_reset_hooks();
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W2-2) ineligible layers / routes: P29W2 counters stay 0, mode 2 == mode 0 bitwise
// ---------------------------------------------------------------------------------------------------------------
inline void p29w2_legacy_only(const char* what, const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                              bool preq, Rng& r, P29w2Stats& S) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t topk = 8u, kM = 16u;
    const uint32_t     E = gv.E, K = gv.K, I = gv.N, N = dv.N;
    DeviceBuffer       d_x = dup(rand_bf16(r, static_cast<size_t>(kM) * K, 0.85));
    const auto         idv = p29w2_ids(2u, kM, topk, E, 13u);
    DeviceBuffer       d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 13u));
    const uint64_t     ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N), y_b = uint64_t(kM) * N * 4u;
    DeviceBuffer       ws = dalloc(ws_b), y = dalloc(y_b);
    const bool         env_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
    for (const uint32_t M : preq ? std::vector<uint32_t>{8u} : std::vector<uint32_t>{2u, 8u, 16u}) {
        std::vector<uint32_t> out[2];
        for (int a = 0; a < 2; ++a) {
            p29w2_pin_w10(a == 0 ? 0 : 2);
            if (preq) { // the P29 pre-quantized SIMT route (dedup WMMA min M 17 -> `dedup_w13_preq_p29`, explicit mode 2)
                exl3_w4a8_set_preq_override_for_test(1);
                exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(17);
                exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(2);
            }
            exl3_w4a8_reset_p29w2_launch_counts_for_test();
            const uint64_t c_w10 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW10);
            const uint64_t c_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29);
            CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, y.dev_ptr(), ws.dev_ptr(), M, topk,
                                         true, 4u);
            out[a]               = p25w4_bits(y, static_cast<size_t>(M) * N, true);
            const uint64_t d_w10 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW10) - c_w10;
            const uint64_t d_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) - c_p29;
            const bool     cbad  = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W10P29W2) != 0u ||
                              p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W10Nb2P29W2) != 0u ||
                              (env_clean && (d_w10 != (preq ? 0u : 1u) || d_p29 != (preq ? 1u : 0u)));
            if (cbad) {
                std::fprintf(stderr, "  FAIL p29w2 %s M=%u mode=%d: route counters bad (d_w10=%llu d_p29=%llu)\n", what, M, a == 0 ? 0 : 2,
                             static_cast<unsigned long long>(d_w10), static_cast<unsigned long long>(d_p29));
            }
            S.cnt_bad += cbad ? 1u : 0u;
        }
        const size_t dd     = p25w4_diff(out[1], out[0]);
        size_t       poison = 0u; // the forward must have written every output word (the layer IS supported, only not by P29W2)
        for (const uint32_t v : out[0]) poison += (v == 0xA5A5A5A5u) ? 1u : 0u;
        if (dd != 0u || poison != 0u) {
            std::fprintf(stderr, "  FAIL p29w2 %s M=%u: mode 2 vs mode 0 diff=%zu, unwritten words=%zu\n", what, M, dd, poison);
        }
        S.d_legacy += dd;
        S.cnt_bad += (poison != 0u) ? 1u : 0u;
        S.nonfin += p25w4_nonfinite(out[0]);
        ++S.n_cases;
    }
    p29w2_reset_hooks();
}

inline void p29w2_moe_ineligible(Rng& r, P29w2Stats& S) {
    constexpr uint32_t E = 16u, K = 2048u, N = 2048u, I = 256u;
    {
        P27cMoe mo; // `mul24` gate / up k_bits 5 (no P29W2 instance)
        p27c_make_moe(r, mo, E, 2u, K, I, N, 5u, 5u, 4u);
        p29w2_legacy_only("(5,5,4) mul24 W10", mo.gv, mo.uv, mo.dv, false, r, S);
    }
    {
        P25w4Moe mo; // `mul1` (codebook 2) 4bpw
        p25w4_make_moe(r, mo, E, 2u, K, I, N, 4u, kExl3CodebookMul1);
        p29w2_legacy_only("(4,4,4) mul1 W10", mo.gv, mo.uv, mo.dv, false, r, S);
    }
    {
        P27cMoe mo; // eligible layer, but PREQ = 1 never reaches the W10 route
        p27c_make_moe(r, mo, E, 2u, K, I, N, 3u, 3u, 4u);
        p29w2_legacy_only("(3,3,4) PREQ=1", mo.gv, mo.uv, mo.dv, true, r, S);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W2-3) P23 shared-expert co-dispatch with the P29W2 routed slice (+ precomputed dedup tables, HipGraph)
// ---------------------------------------------------------------------------------------------------------------
inline void p29w2_moe_shared(Rng& r, uint32_t kb13, uint32_t kbd, uint32_t I, P29w2Stats& S) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, Is = 512u, kMmax = 16u;
    const bool env_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") && p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") &&
                           p25w4_env_unset("MAGNETO_EXL3_MOE_SIMT_SK");
    P27cMoe mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, kb13, kb13, kbd);
    // shared expert: 4bpw `mul24` (`w4_p22_shared_co_prepare` requires shared k_bits 4)
    DeviceBuffer   d_sg_t = dup(rand_trellis(r, K, Is, 4u)), d_su_t = dup(rand_trellis(r, K, Is, 4u)), d_sd_t = dup(rand_trellis(r, Is, N, 4u));
    DeviceBuffer   d_sg_s = dup(rand_f16_signs(r, K)), d_su_s = dup(rand_f16_signs(r, K)), d_sd_s = dup(rand_f16_signs(r, Is));
    DeviceBuffer   d_sg_v = dup(rand_f16_scales(r, Is, 0.05, 0.18)), d_su_v = dup(rand_f16_scales(r, Is, 0.05, 0.18));
    DeviceBuffer   d_sd_v = dup(rand_f16_scales(r, N, 0.05, 0.18));
    Exl3LinearView g{d_sg_t.dev_ptr(), d_sg_s.dev_ptr(), d_sg_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    Exl3LinearView u{d_su_t.dev_ptr(), d_su_s.dev_ptr(), d_su_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    Exl3LinearView d{d_sd_t.dev_ptr(), d_sd_s.dev_ptr(), d_sd_v.dev_ptr(), Is, N, 4u, kExl3CodebookMul24};
    const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
    const uint64_t sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, Is, N);
    const uint64_t y_b = uint64_t(kMmax) * N * 4u, yb_b = uint64_t(kMmax) * N * 2u;
    DeviceBuffer   ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b), ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);
    DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), yb_ref = dalloc(yb_b), yb_p = dalloc(yb_b);
    DeviceBuffer   sg_ref = dalloc(256u), sg_p = dalloc(256u);
    DeviceBuffer   d_mid = dalloc(uint64_t(kMmax) * Is * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
    DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
    const auto     idv = p25w4_ids(kMmax, topk, E, 6u);
    DeviceBuffer   d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 6u));

    auto pin = [&](int co, int mode) {
        p29w2_pin_w10(mode); // NB4_P24 = 0: P29W2 owns the routed slice at I = 512 too
        exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(co);
        exl3_w4a8_set_shared_fuse_p22_override_for_test(co);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
        exl3_w4a8_set_shared_acc_override_for_test(1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
        exl3_w4a8_set_shared_w13_override_for_test(0);
        exl3_w4a8_set_shared_2k_p20_override_for_test(0);
    };
    auto clear = [&](bool ref) {
        CHECK_OK(gpu.st->memset_async((ref ? y_ref : y_p).view(), 0xA5, y_b));
        CHECK_OK(gpu.st->memset_async((ref ? yb_ref : yb_p).view(), 0xA5, yb_b));
        CHECK_OK(gpu.st->memset_async((ref ? sg_ref : sg_p).view(), 0xA5, 256u));
    };
    // The `Qwen4Graph` caller pattern (no sync: capturable): [dedup_tables_p22 ->] `moe_p22` with the shared args, then the standalone
    // shared MLP iff `*done == false`. Returns the precomputed table's tile (0 when `pre` is off).
    auto issue = [&](bool ref, uint32_t M, bool tp1, bool pre, bool* done) -> uint32_t {
        DeviceBuffer&     wsm = ref ? ws_m_ref : ws_m_p;
        DeviceBuffer&     wss = ref ? ws_s_ref : ws_s_p;
        DeviceBuffer&     y   = ref ? y_ref : y_p;
        W4SharedFusedArgs a{};
        a.gate_w        = g;
        a.up_w          = u;
        a.down_w        = d;
        a.gate_inp_bf16 = d_gi.dev_ptr();
        a.sg_f32        = (ref ? sg_ref : sg_p).dev_ptr();
        a.y_out_bf16    = tp1 ? (ref ? yb_ref : yb_p).dev_ptr() : nullptr;
        a.ws            = wss.dev_ptr();
        a.ws_bytes      = sh_ws_b;
        const uint32_t tile =
            pre ? launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), wsm.dev_ptr(), M, topk, mo.gv, mo.uv, mo.dv) : 0u;
        launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), wsm.dev_ptr(), M,
                                 topk, true, 4u, nullptr, 0u, pre, &a, done);
        if (!*done) {
            launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), a.sg_f32,
                                            y.dev_ptr(), d_dnv.dev_ptr(), wss.dev_ptr(), M, 4u, true, a.y_out_bf16);
        }
        return tile;
    };
    // Reference arm: co-dispatch off, mode 0 -> `moe_p22` (`*done == false`) + standalone `shared_mlp_acc`.
    auto reference = [&](uint32_t M, bool tp1) {
        pin(0, 0);
        bool done_ref = false;
        clear(true);
        (void)issue(true, M, tp1, false, &done_ref);
        sync();
        return done_ref;
    };
    auto cmp = [&](uint32_t M, bool tp1) -> size_t {
        size_t dd = p25w4_diff(p25w4_bits(y_p, size_t(M) * N, true), p25w4_bits(y_ref, size_t(M) * N, true));
        if (tp1) dd += p25w4_diff(p25w4_bits(yb_p, size_t(M) * N, false), p25w4_bits(yb_ref, size_t(M) * N, false));
        dd += p25w4_diff(dl<uint32_t>(sg_p.view(), M), dl<uint32_t>(sg_ref.view(), M));
        return dd;
    };

    for (const uint32_t M : {2u, 4u, 8u, 12u, 16u}) { // M <= 4: `shared_mlp_small` (kKind 0), M = 5..16: `shared_mlp_med_1p` (kKind 2)
        for (const bool tp1 : {true, false}) {
            const bool done_ref = reference(M, tp1);
            for (const bool pre : {false, true}) { // `pre = false` first: `ws_m_p` is warm before any precomputed table lands in it
                for (const int mode : {0, 1, 2}) {
                    pin(1, mode);
                    bool           done = false;
                    const P29w2Cnt c0   = p29w2_cnt();
                    clear(false);
                    const uint32_t tile = issue(false, M, tp1, pre, &done);
                    sync();
                    const size_t   dd   = cmp(M, tp1);
                    const P29w2Cnt dc   = p29w2_delta(c0);
                    const uint32_t cols = p29w2_want_cols(mode, 1, M, topk, I);
                    P29w2Cnt       want;
                    want.w10   = 1u;
                    want.p29w2 = (cols != 0u) ? 1u : 0u;
                    want.nb2   = (cols == 2u) ? 1u : 0u;
                    want.p23   = 1u;
                    want.p22   = 1u;
                    want.pre   = pre ? 1u : 0u;
                    const bool bad = done_ref || (env_clean && (!done || !(dc == want) || (pre && tile != 4u)));
                    if (dd != 0u || bad) {
                        std::fprintf(stderr,
                                     "  FAIL p29w2 p23 co-dispatch (%u,%u,%u) I=%u M=%u tp1=%d pre=%d mode=%d: diff=%zu done=%d/%d tile=%u\n",
                                     kb13, kb13, kbd, I, M, tp1 ? 1 : 0, pre ? 1 : 0, mode, dd, done ? 1 : 0, done_ref ? 1 : 0, tile);
                        if (bad) {
                            p29w2_print_cnt("got ", dc);
                            p29w2_print_cnt("want", want);
                        }
                    }
                    S.d_legacy += dd;
                    S.cnt_bad += bad ? 1u : 0u;
                    ++S.n_cases;
                }
            }
        }
    }

    // HipGraph (I = 256, M = 8, TP = 2, mode 2): `dedup_tables_p22` + co-dispatched `moe_p22(dedup_precomputed = true)` captured once,
    // replayed with mutated routing ids == the eager standalone reference (`y`, `sg`).
    if (I == 256u) {
        constexpr uint32_t M = 8u;
        pin(1, 2);
        std::unique_ptr<HipGraphExec> exec;
        bool                          done_g = false;
        CHECK_OK(gpu.st->begin_capture());
        const uint32_t tile = issue(false, M, false, true, &done_g);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (env_clean && (!done_g || tile != 4u)) {
            std::fprintf(stderr, "  FAIL p29w2 p23 graph capture (%u,%u,%u): done=%d tile=%u\n", kb13, kb13, kbd, done_g ? 1 : 0, tile);
            ++S.cnt_bad;
        }
        if (exec != nullptr && exec->valid()) {
            for (uint32_t rep = 0u; rep < 4u; ++rep) {
                const auto ids = p29w2_ids(rep, kMmax, topk, E, 60u + rep);
                upload_bytes(d_ids.view(0, ids.size() * 4u), ids.data(), ids.size() * 4u);
                const bool done_ref = reference(M, false);
                clear(false);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const size_t dd = cmp(M, false);
                S.nonfin += p25w4_nonfinite(p25w4_bits(y_p, size_t(M) * N, true));
                if (dd != 0u || done_ref) {
                    std::fprintf(stderr, "  FAIL p29w2 p23 graph (%u,%u,%u) replay %u: diff=%zu done_ref=%d\n", kb13, kb13, kbd, rep, dd,
                                 done_ref ? 1 : 0);
                }
                S.d_graph += dd;
                S.cnt_bad += done_ref ? 1u : 0u;
            }
        }
    }
    p29w2_reset_hooks();
}

inline void run_p29w2_exl3_w10_tests() {
    std::printf("[P29-W2] dedup_w13_w10_p29w2 (trellis-pipelined W10 dedup w13, I == 256 2-col fusion): knobs, parity, counters, co-dispatch...\n");
    P29w2HookGuard guard;
    Rng            r(2902u);
    p29w2_knob_tests();
    struct Cfg {
        uint32_t kbg, kbu, kbd;
    };
    const Cfg cfgs[] = {{3u, 3u, 4u}, {4u, 4u, 4u}};

    P29w2Stats S;
    for (const Cfg& c : cfgs) {
        for (const uint32_t I : {256u, 512u}) p29w2_moe_routes(r, c.kbg, c.kbu, c.kbd, I, S);
    }
    CHECK(S.d_ref == 0u);
    CHECK(S.d_legacy == 0u);
    CHECK(S.cnt_bad == 0u);
    CHECK(S.nonfin == 0u);
    CHECK(S.d_graph == 0u);
    std::printf("  ok   p29w2 W10 route (3,3,4)/(4,4,4) x I=256/512 x 4 patterns x M=2..16 x modes 0/1/2 (+ W10=3/2, NB4, CNT1=0 pins): "
                "diff vs M=1 rows=%zu, vs legacy=%zu, counter_bad=%zu, graph diff=%zu, nonfinite=%zu (%zu cases)\n",
                S.d_ref, S.d_legacy, S.cnt_bad, S.d_graph, S.nonfin, S.n_cases);

    P29w2Stats Sn;
    p29w2_moe_ineligible(r, Sn);
    CHECK(Sn.d_legacy == 0u);
    CHECK(Sn.cnt_bad == 0u);
    CHECK(Sn.nonfin == 0u);
    std::printf("  ok   p29w2 ineligible ((5,5,4) mul24, (4,4,4) mul1, PREQ=1) keep the legacy route: diff=%zu counter_bad=%zu (%zu cases)\n",
                Sn.d_legacy, Sn.cnt_bad, Sn.n_cases);

    P29w2Stats Sc;
    for (const Cfg& c : cfgs) {
        for (const uint32_t I : {256u, 512u}) p29w2_moe_shared(r, c.kbg, c.kbd, I, Sc);
    }
    CHECK(Sc.d_legacy == 0u);
    CHECK(Sc.cnt_bad == 0u);
    CHECK(Sc.d_graph == 0u);
    CHECK(Sc.nonfin == 0u);
    std::printf("  ok   p29w2 P23 shared co-dispatch (routed P29W2 slice, modes 0/1/2, TP=1/2, precomputed 0/1) == standalone: diff=%zu "
                "counter/co bad=%zu, graph diff=%zu (%zu cases)\n",
                Sc.d_legacy, Sc.cnt_bad, Sc.d_graph, Sc.n_cases);
}

inline void p29w2_exl3_w10_gpu_test() { run_p29w2_exl3_w10_tests(); }
