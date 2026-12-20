// models/qwen4/tests/test_p29_dedup_w13.inc — Phase 29 [P29] pipelined pre-quantized SIMT dedup w13 (`dedup_w13_preq_p29`,
// `MAGNETO_EXL3_W4A8_DEDUP_W13_P29`) + 4-pair dedup tiles for M = 9..16 (`MAGNETO_EXL3_W4A8_DEDUP_TILE4_M16_P29`): knob / hook contracts,
// 0-bit-diff route parity, launch counters, tile selection, P22 shared co-dispatch, HipGraph (GPU).
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/qwen4/tests/test_qwen4_exl3_gpu.cpp
//     #include "test_p29_dedup_w13.inc"   // INSIDE the anonymous namespace, AFTER `#include "test_p28_exl3_gudn_wide.inc"` (it reuses the
//                                         // `p25w4_*` helpers of test_p25_w4_exl3_kb3.inc and `P27cMoe` / `p27c_make_moe` /
//                                         // `p27c_reset_hooks` of the test_p27c_moe34.inc GPU section; no includes, no `main`)
//     main(), next to the other "pre-Pxx tests assert pre-Pxx counters" pins at the top:
//       exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(0);
//       exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(0);   // older tests pin M = 9..16 tile / counter expectations
//     main(), after `(void)qwen4_p28_exl3_gudn_wide_gpu_test();`:
//       exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(-1);
//       exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(-1);
//       p29_dedup_w13_gpu_test();                                      // (== run_p29_dedup_w13_tests())
//
// Coverage (E = 64 routed experts (16 for the co-dispatch), topk = 8, K = N = 2048, `mul24` gate / up, every output F32):
//   (P29-0) Knobs: override / getter round trips (-1 / 0 / 1 / 2 / 7 -> clamp 2 resp. 1), env defaults (1) when unset, `*_active`, counter
//           slots < kExl3W4A8P15KernelCount, `exl3_w4a8_reset_p29_launch_counts_for_test`.
//   (P29-1) Routed parity, (gate, up, down) k_bits in {(3, 3, 4), (4, 4, 4)} x I in {256 (TP = 2), 512 (TP = 1)} x 4 routing patterns
//           (all-singleton `spread`, all-duplicate `hot`, the p25w4 `mixed` pool with dropped slots, random pools incl. cnt == 3) x
//           M in {2, 4, 8, 12, 16} x DEDUP_W13_P29 in {0, 1, 2} x TILE4_M16_P29 in {0, 1} on the pre-quantized SIMT route (`PREQ = 1`,
//           dedup WMMA min M 17 -> `dedup_w13_preq[_p29]` for every M) on the production decode pins (`int64` mode 3, P18 finalize,
//           `dedup_w2_p24` mode 2, CNT1, TILE4 = 1): BITWISE == the M = 1 rows AND == the mode-0 / TILE4_M16-0 (legacy) output; launch
//           counters `kDedupW13PreqP29` (+1 iff mode >= 1 on a 4-pair tile), `kDedupW13PreqNb2P29` (+1 iff mode 2 and I == 256),
//           `kDedupTile4M16P29` (+1 iff TILE4_M16 = 1 and M >= 9), `kDedupW2P24` (+1 iff the tile is 4: M = 9..16 now reach it);
//           `exl3_w4a8_moe_dedup_tile_p22` == the tile actually used. Explicit `TILE4_MAX_M = 7` pin -> legacy 8-pair tiles at M = 12 / 16
//           (no P29 counter, still bitwise). `MOE_PREPQ_W16 = 1` route (PREQ unset) modes 1 / 2: bitwise + counters. HipGraph: M = 16
//           mode 2 captured once, replayed with mutated ids == eager.
//   (P29-2) Ineligible layers keep the legacy body: (5, 5, 4) `mul24` and (4, 4, 4) `mul1` -> P29 counters 0, mode 2 == mode 0 bitwise.
//   (P29-3) P22 `SHARED_FUSE_P22` co-dispatch (`k_exl3_w4a8_p22_dedup_w13_shared<KBR, 4, kKind, kP29>`), routed (3, 3, 4) / (4, 4, 4),
//           I in {256, 512}, M in {2, 4, 8, 12, 16}, modes 0 / 1 / 2, TP = 1 (BF16 out) and TP = 2 (F32 in place): `y`, `y_bf16`, `sg`
//           BITWISE == the standalone `moe_p22` + `shared_mlp_acc` pair (co-dispatch off, mode 0); `*out_shared_done`, `kSharedFuseP22`,
//           `kDedupW13PreqP29`, `kDedupW13PreqNb2P29` deltas.
// Every override touched here is reset at the end (also on a failing CHECK: RAII guard).

inline void p29_reset_hooks() {
    p27c_reset_hooks(); // p25w4 hooks + noatomic / combine / recon
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
    exl3_w4a8_moe_set_gudn_p28_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(-1);
}

struct P29HookGuard {
    ~P29HookGuard() { p29_reset_hooks(); }
};

// The pre-quantized SIMT dedup route for EVERY M = 2..16 (`PREQ = 1`, dedup WMMA min M 17: `dedup_prep_w14` -> `dedup_w13_preq[_p29]` ->
// `dedup_w2[_p24]` + P18 finalize) on the production decode pins, GUDN off, with the two P29 knobs.
inline void p29_pin_preq(int p29, int t16) {
    p29_reset_hooks();
    p25w4_pin_decode(2, 0, 1);
    exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
    exl3_w4a8_set_preq_override_for_test(1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(17);
    exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(p29);
    exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(t16);
}

// The dedup tile under `p29_pin_preq` (TILE4 = 1 -> M = 5..8 use 4; M <= 4 <= TILE4_MAX_M 7 -> 4; M = 9..16 -> 4 iff TILE4_M16_P29).
inline uint32_t p29_want_tile(uint32_t M, int t16) { return (M <= 8u || t16 >= 1) ? 4u : 8u; }

// Routing patterns (rows depend on the token index only, so the first M tokens of the 16-token table ARE the M-token routing):
//   0 `spread`: token m -> experts (8 m + k) % E (E = 64: every expert cnt 1 up to M = 8, cnt 2 at M = 16 -> the cnt == 1 fast path);
//   1 `hot`:    every token -> experts 0 .. topk - 1 (cnt = M: 4-pair tile splits 4 + 4 + 4 / 8 + 4 at M = 12);
//   2 `mixed`:  `p25w4_ids` (even tokens share a pool of topk + 2, odd tokens spread over E, slots dropped);
//   3 `rand`:   topk distinct experts per token from a pool of 20 (cnt 1 .. ~6, incl. 3), every 13th slot dropped.
inline std::vector<int32_t> p29_ids(uint32_t pat, uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
    if (pat == 2u) return p25w4_ids(M, topk, E, salt);
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk, -1);
    Rng                  r(1000u + salt);
    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t pool[20];
        for (uint32_t q = 0u; q < 20u; ++q) pool[q] = q % E;
        for (uint32_t k = 0u; k < topk; ++k) {
            const size_t p = static_cast<size_t>(m) * topk + k;
            if (pat == 0u) {
                ids[p] = static_cast<int32_t>((m * topk + k) % E);
            } else if (pat == 1u) {
                ids[p] = static_cast<int32_t>(k % E);
            } else {
                const uint32_t j = k + r.u32() % (20u - k); // partial Fisher-Yates: distinct experts per token
                std::swap(pool[k], pool[j]);
                ids[p] = static_cast<int32_t>(pool[k]);
                if ((p + salt) % 13u == 12u) ids[p] = -1;
            }
        }
    }
    return ids;
}

// ---------------------------------------------------------------------------------------------------------------
// (P29-0) knobs / hooks / counters
// ---------------------------------------------------------------------------------------------------------------
inline void p29_knob_tests() {
    size_t bad = 0u;
    // round trips + clamps
    const int sets[] = {0, 1, 2, 7};
    for (int v : sets) {
        exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(v);
        exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(v);
        const uint32_t want_w13 = static_cast<uint32_t>(std::min(v, 2));
        const uint32_t want_t16 = static_cast<uint32_t>(std::min(v, 1));
        bad += (exl3_w4a8_moe_get_dedup_w13_p29_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_moe_get_dedup_tile4_m16_p29_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_moe_dedup_w13_p29_mode() == want_w13) ? 0u : 1u;
        bad += (exl3_w4a8_moe_dedup_tile4_m16_p29_mode() == want_t16) ? 0u : 1u;
        bad += (exl3_w4a8_moe_dedup_w13_p29_active() == (want_w13 != 0u)) ? 0u : 1u;
        bad += (exl3_w4a8_moe_dedup_tile4_m16_p29_active() == (want_t16 != 0u)) ? 0u : 1u;
    }
    exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(-5); // any negative = unset
    exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(-5);
    bad += (exl3_w4a8_moe_get_dedup_w13_p29_override_for_test() == -1) ? 0u : 1u;
    bad += (exl3_w4a8_moe_get_dedup_tile4_m16_p29_override_for_test() == -1) ? 0u : 1u;
    if (p25w4_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W13_P29")) bad += (exl3_w4a8_moe_dedup_w13_p29_mode() == 2u) ? 0u : 1u;
    if (p25w4_env_unset("MAGNETO_EXL3_W4A8_DEDUP_TILE4_M16_P29")) bad += (exl3_w4a8_moe_dedup_tile4_m16_p29_mode() == 1u) ? 0u : 1u;
    // counter slots + reset hook
    for (Exl3W4A8P15Kernel k : {Exl3W4A8P15Kernel::kDedupW13PreqP29, Exl3W4A8P15Kernel::kDedupW13PreqNb2P29,
                                Exl3W4A8P15Kernel::kDedupTile4M16P29}) {
        bad += (static_cast<uint32_t>(k) < kExl3W4A8P15KernelCount) ? 0u : 1u;
    }
    exl3_w4a8_reset_p29_launch_counts_for_test();
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) == 0u) ? 0u : 1u;
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqNb2P29) == 0u) ? 0u : 1u;
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kDedupTile4M16P29) == 0u) ? 0u : 1u;
    p29_reset_hooks();
    CHECK(bad == 0u);
    std::printf("  ok   p29 knobs: override round trips / clamps / env defaults / counter slots / reset (bad=%zu)\n", bad);
}

// ---------------------------------------------------------------------------------------------------------------
// (P29-1) routed parity + counters + tile selection (+ (P29-2) the ineligible layers via `p29_moe_legacy_only`)
// ---------------------------------------------------------------------------------------------------------------
struct P29Stats {
    size_t d_ref = 0u, d_legacy = 0u, cnt_bad = 0u, tile_bad = 0u, nonfin = 0u, d_graph = 0u, n_cases = 0u;
};

inline void p29_moe_routes(Rng& r, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t I, P29Stats& S) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 64u, topk = 8u, K = 2048u, N = 2048u, kM = 16u;
    P27cMoe            mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, kbg, kbu, kbd);
    const auto     x   = rand_bf16(r, static_cast<size_t>(kM) * K, 0.85);
    DeviceBuffer   d_x = dup(x), d_ids = dalloc(uint64_t(kM) * topk * 4u), d_wts = dup(p25w4_wts(size_t(kM) * topk, topk, 29u));
    const uint64_t ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N);
    DeviceBuffer   ws_ref = dalloc(ws_b), ws_p = dalloc(ws_b); // persistent (`int64` mode 3: zero at first use)
    const uint64_t y_b = uint64_t(kM) * N * 4u;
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
    const bool tile_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
    const bool preq_clean = p25w4_env_unset("MAGNETO_EXL3_W4A8_PREQ");
    const uint32_t Ms[]   = {2u, 4u, 8u, 12u, 16u};
    const char*    pats[] = {"spread", "hot", "mixed", "rand"};

    for (uint32_t pat = 0u; pat < 4u; ++pat) {
        const auto idv = p29_ids(pat, kM, topk, E, 7u + pat);
        upload_ids(idv);
        // reference: M = 1 per row (`simt_w13[_sk]` + `simt_w2` + P18 finalize; the P29 knobs never apply to M = 1)
        p29_reset_hooks();
        exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
        for (uint32_t m = 0u; m < kM; ++m) fwd(y_ref, ws_ref, 1u, m);
        const auto ref = p25w4_bits(y_ref, static_cast<size_t>(kM) * N, true);
        S.nonfin += p25w4_nonfinite(ref);

        for (const uint32_t M : Ms) {
            const std::vector<uint32_t> ref_m(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(M) * N);
            std::vector<uint32_t>       legacy;
            for (const int t16 : {0, 1}) {
                for (const int p29 : {0, 1, 2}) { // (t16, p29) = (0, 0) first: the legacy output
                    p29_pin_preq(p29, t16);
                    const uint64_t c_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29);
                    const uint64_t c_nb2 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqNb2P29);
                    const uint64_t c_t16 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupTile4M16P29);
                    const uint64_t c_w2  = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW2P24);
                    const auto     g     = run(M);
                    const size_t   dr    = p25w4_diff(g, ref_m);
                    size_t         dleg  = 0u;
                    if (t16 == 0 && p29 == 0) legacy = g;
                    else                      dleg = p25w4_diff(g, legacy);
                    S.nonfin += p25w4_nonfinite(g);
                    bool cbad = false, tbad = false;
                    if (tile_clean) {
                        const uint32_t want  = p29_want_tile(M, t16);
                        const bool     ran   = p29 >= 1 && want == 4u;
                        const uint64_t d_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) - c_p29;
                        const uint64_t d_nb2 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqNb2P29) - c_nb2;
                        const uint64_t d_t16 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupTile4M16P29) - c_t16;
                        const uint64_t d_w2  = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW2P24) - c_w2;
                        cbad = d_p29 != (ran ? 1u : 0u) || d_nb2 != ((ran && p29 == 2 && I == 256u) ? 1u : 0u) ||
                               d_t16 != ((t16 >= 1 && M >= 9u) ? 1u : 0u) || d_w2 != ((want == 4u) ? 1u : 0u);
                        tbad = exl3_w4a8_moe_dedup_tile_p22(M, topk, mo.gv, mo.uv, mo.dv) != want;
                        if (cbad || tbad) {
                            std::fprintf(stderr,
                                         "  FAIL p29 counters (%u,%u,%u) I=%u %s M=%u p29=%d t16=%d: d_p29=%llu d_nb2=%llu d_t16=%llu "
                                         "d_w2p24=%llu want_tile=%u tile_sel=%u\n",
                                         kbg, kbu, kbd, I, pats[pat], M, p29, t16, static_cast<unsigned long long>(d_p29),
                                         static_cast<unsigned long long>(d_nb2), static_cast<unsigned long long>(d_t16),
                                         static_cast<unsigned long long>(d_w2), want,
                                         exl3_w4a8_moe_dedup_tile_p22(M, topk, mo.gv, mo.uv, mo.dv));
                        }
                    }
                    if (dr != 0u || dleg != 0u) {
                        std::fprintf(stderr, "  FAIL p29 parity (%u,%u,%u) I=%u %s M=%u p29=%d t16=%d: diff vs M=1 rows %zu, vs legacy %zu\n",
                                     kbg, kbu, kbd, I, pats[pat], M, p29, t16, dr, dleg);
                    }
                    S.d_ref += dr;
                    S.d_legacy += dleg;
                    S.cnt_bad += cbad ? 1u : 0u;
                    S.tile_bad += tbad ? 1u : 0u;
                    ++S.n_cases;
                }
            }
            // An explicit `TILE4_MAX_M` pin keeps its own rule: M = 12 / 16 -> legacy 8-pair tiles, no P29 launch, still bitwise.
            if (M >= 9u) {
                p29_pin_preq(2, 1);
                exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(7);
                const uint64_t c_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29);
                const uint64_t c_t16 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupTile4M16P29);
                const auto     g     = run(M);
                const size_t   dr    = p25w4_diff(g, ref_m);
                const bool     cbad  = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) != c_p29 ||
                                  p25w4_cnt(Exl3W4A8P15Kernel::kDedupTile4M16P29) != c_t16 ||
                                  exl3_w4a8_moe_dedup_tile_p22(M, topk, mo.gv, mo.uv, mo.dv) != 8u;
                if (dr != 0u || cbad) {
                    std::fprintf(stderr, "  FAIL p29 explicit TILE4_MAX_M (%u,%u,%u) I=%u %s M=%u: diff=%zu counters/tile bad=%d\n", kbg,
                                 kbu, kbd, I, pats[pat], M, dr, cbad ? 1 : 0);
                }
                S.d_ref += dr;
                S.cnt_bad += cbad ? 1u : 0u;
                ++S.n_cases;
            }
            // `MOE_PREPQ_W16 = 1` (PREQ unset): the same pre-quantized SIMT route, reached without `preq_mode` (WMMA never taken).
            if (preq_clean) {
                for (const int p29 : {1, 2}) {
                    p29_pin_preq(p29, 1);
                    exl3_w4a8_set_preq_override_for_test(-1);
                    exl3_w4a8_set_moe_prepq_w16_override_for_test(1);
                    const uint64_t c_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29);
                    const auto     g     = run(M);
                    const size_t   dr    = p25w4_diff(g, ref_m);
                    const bool     cbad  = tile_clean && p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) - c_p29 != 1u;
                    if (dr != 0u || cbad) {
                        std::fprintf(stderr, "  FAIL p29 prepq_w16 (%u,%u,%u) I=%u %s M=%u p29=%d: diff=%zu counter bad=%d\n", kbg, kbu, kbd,
                                     I, pats[pat], M, p29, dr, cbad ? 1 : 0);
                    }
                    S.d_ref += dr;
                    S.cnt_bad += cbad ? 1u : 0u;
                    ++S.n_cases;
                }
            }
        }
    }

    // HipGraph: M = 16, mode 2, captured once (fixed grids, `blockIdx.y >= counts[0]` exits), replayed with mutated routing == eager.
    {
        p29_pin_preq(2, 1);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        fwd(y_q, ws_p, kM, 0u);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (uint32_t rep = 0u; rep < 4u; ++rep) {
                upload_ids(p29_ids(rep, kM, topk, E, 50u + rep));
                CHECK_OK(gpu.st->memset_async(y_q.view(), 0xA5, y_b));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto yg = p25w4_bits(y_q, static_cast<size_t>(kM) * N, true);
                S.nonfin += p25w4_nonfinite(yg);
                const size_t dd = p25w4_diff(yg, run(kM));
                if (dd != 0u) std::fprintf(stderr, "  FAIL p29 graph (%u,%u,%u) I=%u replay %u diff=%zu\n", kbg, kbu, kbd, I, rep, dd);
                S.d_graph += dd;
            }
        }
    }
    p29_reset_hooks();
}

// (P29-2) An ineligible layer (`gv` / `uv` / `dv` built by the caller): every P29 counter stays 0 and mode 2 == mode 0 bitwise.
inline void p29_moe_legacy_only(const char* what, const Exl3MoeGroupView& gv, const Exl3MoeGroupView& uv, const Exl3MoeGroupView& dv,
                                Rng& r, P29Stats& S) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t topk = 8u, kM = 16u;
    const uint32_t     E = gv.E, K = gv.K, I = gv.N, N = dv.N;
    DeviceBuffer       d_x = dup(rand_bf16(r, static_cast<size_t>(kM) * K, 0.85));
    const auto         idv = p29_ids(2u, kM, topk, E, 11u);
    DeviceBuffer       d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 11u));
    const uint64_t     ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N), y_b = uint64_t(kM) * N * 4u;
    DeviceBuffer       ws = dalloc(ws_b), y = dalloc(y_b);
    for (const uint32_t M : {2u, 8u, 16u}) {
        std::vector<uint32_t> out[2];
        for (int a = 0; a < 2; ++a) {
            p29_pin_preq(a == 0 ? 0 : 2, 1);
            exl3_w4a8_reset_p29_launch_counts_for_test();
            CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, y.dev_ptr(), ws.dev_ptr(), M, topk,
                                         true, 4u);
            out[a]          = p25w4_bits(y, static_cast<size_t>(M) * N, true);
            const bool cbad = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) != 0u ||
                              p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqNb2P29) != 0u;
            if (cbad) std::fprintf(stderr, "  FAIL p29 %s M=%u: P29 ran on an ineligible layer\n", what, M);
            S.cnt_bad += cbad ? 1u : 0u;
        }
        const size_t dd     = p25w4_diff(out[1], out[0]);
        size_t       poison = 0u; // the forward must have written every output word (the layer IS supported, only not by P29)
        for (uint32_t v : out[0]) poison += (v == 0xA5A5A5A5u) ? 1u : 0u;
        if (dd != 0u || poison != 0u) {
            std::fprintf(stderr, "  FAIL p29 %s M=%u: mode 2 vs mode 0 diff=%zu, unwritten words=%zu\n", what, M, dd, poison);
        }
        S.d_legacy += dd;
        S.cnt_bad += (poison != 0u) ? 1u : 0u;
        S.nonfin += p25w4_nonfinite(out[0]);
        ++S.n_cases;
    }
    p29_reset_hooks();
}

inline void p29_moe_ineligible(Rng& r, P29Stats& S) {
    constexpr uint32_t E = 16u, K = 2048u, N = 2048u, I = 256u;
    {
        P27cMoe mo; // `mul24` gate / up k_bits 5 (no P29 instance)
        p27c_make_moe(r, mo, E, 2u, K, I, N, 5u, 5u, 4u);
        p29_moe_legacy_only("(5,5,4) mul24", mo.gv, mo.uv, mo.dv, r, S);
    }
    {
        P25w4Moe mo; // `mul1` (codebook 2) 4bpw
        p25w4_make_moe(r, mo, E, 2u, K, I, N, 4u, kExl3CodebookMul1);
        p29_moe_legacy_only("(4,4,4) mul1", mo.gv, mo.uv, mo.dv, r, S);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// (P29-3) P22 shared-expert co-dispatch with the P29 routed slice
// ---------------------------------------------------------------------------------------------------------------
inline void p29_moe_shared(Rng& r, uint32_t kb13, uint32_t kbd, uint32_t I, P29Stats& S) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, Is = 512u, kMmax = 16u;
    const bool env_route_clean = p25w4_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") &&
                                 p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") && p25w4_env_unset("MAGNETO_EXL3_MOE_SIMT_SK");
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
    const auto     idv = p25w4_ids(kMmax, topk, E, 4u);
    DeviceBuffer   d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 4u));

    auto pin = [&](int p22, int p29) {
        p29_pin_preq(p29, 1);
        exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(0);
        exl3_w4a8_set_shared_fuse_p22_override_for_test(p22);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
        exl3_w4a8_set_shared_acc_override_for_test(1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
        exl3_w4a8_set_shared_w13_override_for_test(0);
        exl3_w4a8_set_shared_2k_p20_override_for_test(0);
    };
    // The `Qwen4Graph` caller pattern: `moe_p22` with the shared args, then the standalone shared MLP iff `*done == false`.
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
    auto cmp = [&](uint32_t M, bool tp1) -> size_t {
        size_t dd = p25w4_diff(p25w4_bits(y_p, size_t(M) * N, true), p25w4_bits(y_ref, size_t(M) * N, true));
        if (tp1) dd += p25w4_diff(p25w4_bits(yb_p, size_t(M) * N, false), p25w4_bits(yb_ref, size_t(M) * N, false));
        dd += p25w4_diff(dl<uint32_t>(sg_p.view(), M), dl<uint32_t>(sg_ref.view(), M));
        return dd;
    };
    for (const uint32_t M : {2u, 4u, 8u, 12u, 16u}) {
        for (const bool tp1 : {true, false}) {
            pin(0, 0); // reference arm: co-dispatch off, legacy body -> standalone shared MLP
            bool done_ref = false;
            run(true, M, tp1, &done_ref);
            for (const int p29 : {0, 1, 2}) {
                pin(1, p29);
                bool           done  = false;
                const uint64_t c22   = p25w4_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                const uint64_t c_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29);
                const uint64_t c_nb2 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqNb2P29);
                run(false, M, tp1, &done);
                const size_t   dd    = cmp(M, tp1);
                const uint64_t d22   = p25w4_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) - c22;
                const uint64_t d_p29 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqP29) - c_p29;
                const uint64_t d_nb2 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13PreqNb2P29) - c_nb2;
                // every M here runs 4-pair tiles (TILE4_M16_P29 = 1), so P29 runs whenever its mode is on (co-dispatched or not)
                const bool     want_p29 = p29 >= 1 && env_route_clean;
                const bool     bad      = done_ref || d22 != (done ? 1u : 0u) ||
                                 (env_route_clean && (d_p29 != (want_p29 ? 1u : 0u) ||
                                                      d_nb2 != ((want_p29 && p29 == 2 && I == 256u) ? 1u : 0u)));
                const bool     miss     = env_route_clean && !done;
                if (dd != 0u || bad || miss) {
                    std::fprintf(stderr,
                                 "  FAIL p29 shared co-dispatch (%u,%u,%u) I=%u M=%u tp1=%d p29=%d: diff=%zu done=%d/%d d22=%llu d_p29=%llu "
                                 "d_nb2=%llu\n",
                                 kb13, kb13, kbd, I, M, tp1 ? 1 : 0, p29, dd, done ? 1 : 0, done_ref ? 1 : 0,
                                 static_cast<unsigned long long>(d22), static_cast<unsigned long long>(d_p29),
                                 static_cast<unsigned long long>(d_nb2));
                }
                S.d_legacy += dd;
                S.cnt_bad += (bad || miss) ? 1u : 0u;
                ++S.n_cases;
            }
        }
    }
    p29_reset_hooks();
}

inline void run_p29_dedup_w13_tests() {
    std::printf("[P29] dedup_w13_preq_p29 (pipelined pre-quantized SIMT dedup w13) + TILE4_M16: knobs, parity, counters, co-dispatch...\n");
    P29HookGuard guard;
    Rng          r(2901u);
    p29_knob_tests();
    P29Stats S;
    struct Cfg {
        uint32_t kbg, kbu, kbd;
    };
    for (const Cfg& c : {Cfg{3u, 3u, 4u}, Cfg{4u, 4u, 4u}}) {
        for (const uint32_t I : {256u, 512u}) p29_moe_routes(r, c.kbg, c.kbu, c.kbd, I, S);
    }
    CHECK(S.d_ref == 0u);
    CHECK(S.d_legacy == 0u);
    CHECK(S.cnt_bad == 0u);
    CHECK(S.tile_bad == 0u);
    CHECK(S.nonfin == 0u);
    CHECK(S.d_graph == 0u);
    std::printf("  ok   p29 routed (3,3,4)/(4,4,4) x I=256/512 x 4 patterns x M=2..16 x modes 0/1/2 x TILE4_M16 0/1: diff vs M=1 rows=%zu, "
                "vs legacy=%zu, counter_bad=%zu, tile_bad=%zu, graph diff=%zu, nonfinite=%zu (%zu cases)\n",
                S.d_ref, S.d_legacy, S.cnt_bad, S.tile_bad, S.d_graph, S.nonfin, S.n_cases);

    P29Stats Sn;
    p29_moe_ineligible(r, Sn);
    CHECK(Sn.d_legacy == 0u);
    CHECK(Sn.cnt_bad == 0u);
    CHECK(Sn.nonfin == 0u);
    std::printf("  ok   p29 ineligible layers ((5,5,4) mul24, (4,4,4) mul1) keep the legacy body: diff=%zu counter_bad=%zu (%zu cases)\n",
                Sn.d_legacy, Sn.cnt_bad, Sn.n_cases);

    P29Stats Sc;
    for (const Cfg& c : {Cfg{3u, 3u, 4u}, Cfg{4u, 4u, 4u}}) {
        for (const uint32_t I : {256u, 512u}) p29_moe_shared(r, c.kbg, c.kbd, I, Sc);
    }
    CHECK(Sc.d_legacy == 0u);
    CHECK(Sc.cnt_bad == 0u);
    std::printf("  ok   p29 P22 shared co-dispatch (routed P29 slice, modes 0/1/2, TP=1/2) == standalone: diff=%zu counter/co bad=%zu (%zu cases)\n",
                Sc.d_legacy, Sc.cnt_bad, Sc.n_cases);
}

inline void p29_dedup_w13_gpu_test() { run_p29_dedup_w13_tests(); }
