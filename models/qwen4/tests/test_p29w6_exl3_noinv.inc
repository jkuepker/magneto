// models/qwen4/tests/test_p29w6_exl3_noinv.inc — Phase 29 Wave 6 [P29-W6] `global_inv`-free decode MoE instances (GPU):
//   (1) `MAGNETO_EXL3_W4A8_W13_NOINV_P29W6`: P23 co-dispatch `k_exl3_w4a8_p23_dedup_w13_w10_shared_p29w2<KBR, kNbCols, kKind, kNoInv = true>`
//       (shared slice = `w4_p22_shared_part<kKind, true>`, the P28 GUDN `global_inv = 0` bodies).
//   (2) `MAGNETO_EXL3_W4A8_W2_NOINV_P29W6`: fused-finalize `k_exl3_w4a8_moe_dedup_w2_p24<KB, mul24, kNbCols, kFin = true, kNoInv = true>`
//       (fold operands `sg` / `shd` through relaxed agent-scope loads).
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own). Both knobs are 0-bit-diff and only
// add the NEW counter slots `kW13NoInvP29W6` / `kW2NoInvP29W6`, so the pre-P29W6 suites need NO `..._override_for_test(0)` pin in main():
//   models/qwen4/tests/test_qwen4_exl3_gpu.cpp      <- the EXL3 TU (reuses `p29w5_reset_hooks`, `p29w2_pin_w10`, `p29w2_ids`, `P27cMoe` /
//                                                      `p27c_make_moe` and the `p25w4_*` helpers, which only exist there; no includes here)
//     (1) INSIDE the anonymous namespace, right AFTER `#include "test_p29w5_exl3_hot.inc"`:
//           #include "test_p29w6_exl3_noinv.inc"
//     (2) main(), right after `p29w5_exl3_hot_gpu_test();` (defensive; nothing earlier pins these hooks):
//           exl3_w4a8_set_w13_noinv_p29w6_override_for_test(-1); exl3_w4a8_set_w2_noinv_p29w6_override_for_test(-1);
//     (3) main(), next line (last test call):
//           p29w6_exl3_noinv_gpu_test();
//
// Coverage (topk = 8, K = N = 2048, `mul24`, every routed MoE output F32; production decode pins: `p29w2_pin_w10` = PREQ 0, W10 route,
// `dedup_w2_p24` mode 1, P18 finalize, `int64` mode 3, GUDN off):
//   (P29W6-0) Knobs: W13_NOINV_P29W6 / W2_NOINV_P29W6 override / getter round trips (0 / 1 / 2 / 7 -> clamp 1), negative -> -1, env
//             defaults 1 when unset, counter slots < kExl3W4A8P15KernelCount, `exl3_w4a8_reset_p29w6_launch_counts_for_test`.
//   (P29W6-1) Standalone W10 route (`launch_exl3_w4a8_moe_forward`, no shared expert: plain P18 finalize), E = 64, (3, 3, 3) / (3, 3, 4) /
//             (4, 4, 4) x I in {256, 512} x patterns spread / hot / rand x M in {1, 2, 4, 8, 12, 16} x arms (W13, W2, W2_P24 mode) in
//             {(0,0,1), (1,1,1), (1,0,1), (0,1,1), (0,0,2), (1,1,2)}: BITWISE == the M = 1 rows (rows_exact) AND == arm (0,0,1);
//             `kW2NoInvP29W6` +1 iff W2 on and M >= 2, `kW13NoInvP29W6` +0, `kDedupW2P24` +1 iff M >= 2. HipGraph (I = 256, M = 8 / 16,
//             both knobs on): captured once, 3 replays with mutated ids == eager.
//   (P29W6-2) P23 shared co-dispatch (routed P29W2 slice + `shared_mlp_small` (kKind 0, M <= 4) / `shared_mlp_med_1p` (kKind 2, M = 5..16)
//             + `dedup_w2_p24` P18 finalize with the P23 fold), E = 16, (kb13, kbd) in {(3, 3), (3, 4), (4, 4)} x I in {256, 512} x
//             patterns spread (uniform) / hot (skewed) x M in {1, 2, 4, 8, 12, 16} x TP = 1 (BF16) / 2 (F32) x arms (co, W13_T16, W13, W2) in
//             {(1,1,0,0), (1,1,1,0), (1,1,0,1), (1,1,1,1), (1,2,0,0), (1,2,1,1), (0,1,0,1) (= `sh_done == false`)}: `y`, `y_bf16`, `sg`
//             BITWISE == the pre-P29W6 standalone pair (co off, P29W2 mode 0, both knobs 0: `moe_p22` + `shared_mlp_acc`); `*done` == co;
//             counter deltas (M >= 2): P23 == co, P29W2 1, `kW13NoInvP29W6` == co && W13, `kW2NoInvP29W6` == W2, `kDedupW2P24` 1; M = 1:
//             both P29W6 counters +0. rows_exact (TP = 2, arm (1,1,1,1), M >= 2): row m == the M = 1 completed call on row m (`y` and `sg`).
//             HipGraph (I = 256): arm (1,1,1,1) M = 8 TP = 1 and arm (0,1,0,1) M = 12 TP = 2 captured once, 3 replays with mutated ids
//             == the eager same-config call AND == the pre-P29W6 reference.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p29w6_reset_hooks() {
    p29w5_reset_hooks(); // p29w2 / p27c / p25w4 hooks + SINGLE_FQ / W13_T16 / multi / atomic_sk
    exl3_w4a8_set_w13_noinv_p29w6_override_for_test(-1);
    exl3_w4a8_set_w2_noinv_p29w6_override_for_test(-1);
}

struct P29w6HookGuard {
    ~P29w6HookGuard() { p29w6_reset_hooks(); }
};

struct P29w6Tally {
    size_t d_knob = 0u, d_rows = 0u, d_graph = 0u, cnt_bad = 0u, nonfin = 0u, cases = 0u;
};

// Every counter slot this file asserts on (deltas compared field by field).
struct P29w6Cnt {
    uint64_t w13ni = 0u, w2ni = 0u, p29w2 = 0u, p23 = 0u, p24 = 0u;
};

inline P29w6Cnt p29w6_cnt() {
    using K = Exl3W4A8P15Kernel;
    P29w6Cnt c;
    c.w13ni = p25w4_cnt(K::kW13NoInvP29W6);
    c.w2ni  = p25w4_cnt(K::kW2NoInvP29W6);
    c.p29w2 = p25w4_cnt(K::kDedupW13W10P29W2);
    c.p23   = p25w4_cnt(K::kSharedFuseDedupP23);
    c.p24   = p25w4_cnt(K::kDedupW2P24);
    return c;
}

inline P29w6Cnt p29w6_delta(const P29w6Cnt& c0) {
    const P29w6Cnt c = p29w6_cnt();
    P29w6Cnt       d;
    d.w13ni = c.w13ni - c0.w13ni;
    d.w2ni  = c.w2ni - c0.w2ni;
    d.p29w2 = c.p29w2 - c0.p29w2;
    d.p23   = c.p23 - c0.p23;
    d.p24   = c.p24 - c0.p24;
    return d;
}

inline void p29w6_print_cnt(const char* tag, const P29w6Cnt& c) {
    std::fprintf(stderr, "    %s: w13_noinv=%llu w2_noinv=%llu p29w2=%llu p23=%llu p24=%llu\n", tag,
                 static_cast<unsigned long long>(c.w13ni), static_cast<unsigned long long>(c.w2ni),
                 static_cast<unsigned long long>(c.p29w2), static_cast<unsigned long long>(c.p23), static_cast<unsigned long long>(c.p24));
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W6-0) knobs / hooks / counters
// ---------------------------------------------------------------------------------------------------------------
inline void p29w6_knob_tests() {
    size_t bad = 0u;
    for (const int v : {0, 1, 2, 7}) {
        exl3_w4a8_set_w13_noinv_p29w6_override_for_test(v);
        bad += (exl3_w4a8_get_w13_noinv_p29w6_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_w13_noinv_p29w6_enabled() == (v != 0)) ? 0u : 1u;
        exl3_w4a8_set_w2_noinv_p29w6_override_for_test(v);
        bad += (exl3_w4a8_get_w2_noinv_p29w6_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_w2_noinv_p29w6_enabled() == (v != 0)) ? 0u : 1u;
    }
    exl3_w4a8_set_w13_noinv_p29w6_override_for_test(-4); // any negative = unset
    exl3_w4a8_set_w2_noinv_p29w6_override_for_test(-9);
    bad += (exl3_w4a8_get_w13_noinv_p29w6_override_for_test() == -1) ? 0u : 1u;
    bad += (exl3_w4a8_get_w2_noinv_p29w6_override_for_test() == -1) ? 0u : 1u;
    const bool w13_env = p25w4_env_unset("MAGNETO_EXL3_W4A8_W13_NOINV_P29W6");
    const bool w2_env  = p25w4_env_unset("MAGNETO_EXL3_W4A8_W2_NOINV_P29W6");
    if (w13_env) bad += exl3_w4a8_w13_noinv_p29w6_enabled() ? 0u : 1u; // default ON
    if (w2_env) bad += exl3_w4a8_w2_noinv_p29w6_enabled() ? 0u : 1u;
    for (const Exl3W4A8P15Kernel k : {Exl3W4A8P15Kernel::kW13NoInvP29W6, Exl3W4A8P15Kernel::kW2NoInvP29W6}) {
        bad += (static_cast<uint32_t>(k) < kExl3W4A8P15KernelCount) ? 0u : 1u;
    }
    exl3_w4a8_reset_p29w6_launch_counts_for_test();
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kW13NoInvP29W6) == 0u) ? 0u : 1u;
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kW2NoInvP29W6) == 0u) ? 0u : 1u;
    p29w6_reset_hooks();
    CHECK(bad == 0u);
    std::printf("  %s p29w6 knobs: W13_NOINV / W2_NOINV round trips + clamp, env defaults 1 / 1 (env %s / %s), counter slots / reset "
                "(bad=%zu)\n",
                bad == 0u ? "ok  " : "FAIL", w13_env ? "unset" : "set", w2_env ? "unset" : "set", bad);
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W6-1) standalone W10 route (plain P18 finalize): rows_exact + knob parity + counters + HipGraph
// ---------------------------------------------------------------------------------------------------------------
inline void p29w6_moe_routes(Rng& r, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t I, P29w6Tally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 64u, topk = 8u, K = 2048u, N = 2048u, kM = 16u;
    P27cMoe            mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, kbg, kbu, kbd);
    DeviceBuffer   d_x = dup(rand_bf16(r, static_cast<size_t>(kM) * K, 0.85)), d_ids = dalloc(uint64_t(kM) * topk * 4u);
    DeviceBuffer   d_wts = dup(p25w4_wts(size_t(kM) * topk, topk, 41u));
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
    struct Arm {
        int w13, w2, p24;
    };
    // P29W2 mode 1 + W13_T16 1 (production); `p24` = DEDUP_W2_P24 mode (1: 2 column blocks for the even N / 128 = 16, 2: 1 column block).
    auto pin = [&](const Arm& a) {
        p29w2_pin_w10(1);
        exl3_w4a8_set_w13_t16_p29w5_override_for_test(1);
        exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(a.p24);
        exl3_w4a8_set_w13_noinv_p29w6_override_for_test(a.w13);
        exl3_w4a8_set_w2_noinv_p29w6_override_for_test(a.w2);
    };
    const bool  env_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
    const char* pats[]    = {"spread", "hot", "mixed", "rand"};
    const Arm   arms[]    = {{0, 0, 1}, {1, 1, 1}, {1, 0, 1}, {0, 1, 1}, {0, 0, 2}, {1, 1, 2}};

    for (const uint32_t pat : {0u, 1u, 3u}) { // uniform, heavily skewed (every token -> experts 0..7), random pools (incl. dropped slots)
        upload_ids(p29w2_ids(pat, kM, topk, E, 90u + pat));
        // rows_exact reference: M = 1 per row, pre-P29W6 (both knobs 0; M = 1 never reaches the dedup route anyway)
        p29w6_reset_hooks();
        exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
        exl3_w4a8_set_w13_noinv_p29w6_override_for_test(0);
        exl3_w4a8_set_w2_noinv_p29w6_override_for_test(0);
        for (uint32_t m = 0u; m < kM; ++m) fwd(y_ref, ws_ref, 1u, m);
        const auto ref = p25w4_bits(y_ref, static_cast<size_t>(kM) * N, true);
        t.nonfin += p25w4_nonfinite(ref);
        for (const uint32_t M : {1u, 2u, 4u, 8u, 12u, 16u}) {
            const std::vector<uint32_t> ref_m(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(M) * N);
            std::vector<uint32_t>       base;
            for (const Arm& a : arms) {
                pin(a);
                const P29w6Cnt c0 = p29w6_cnt();
                const auto     g  = run(M);
                const P29w6Cnt d  = p29w6_delta(c0);
                const bool     dedup = M >= 2u; // the dedup route (and with it `dedup_w2_p24` + finalize) only runs for M >= 2
                const bool     cbad =
                    env_clean && (d.w13ni != 0u || d.w2ni != ((dedup && a.w2 != 0) ? 1u : 0u) || d.p24 != (dedup ? 1u : 0u));
                if (base.empty()) base = g;
                const size_t dr = p25w4_diff(g, ref_m);
                const size_t db = p25w4_diff(g, base);
                t.nonfin += p25w4_nonfinite(g);
                if (dr != 0u || db != 0u || cbad) {
                    std::fprintf(stderr, "  FAIL p29w6 route (%u,%u,%u) I=%u %s M=%u w13=%d w2=%d p24=%d: diff vs M=1 rows %zu, vs arm 0 %zu\n",
                                 kbg, kbu, kbd, I, pats[pat], M, a.w13, a.w2, a.p24, dr, db);
                    if (cbad) p29w6_print_cnt("got ", d);
                }
                t.d_rows += dr;
                t.d_knob += db;
                t.cnt_bad += cbad ? 1u : 0u;
                ++t.cases;
            }
        }
    }

    // HipGraph (I = 256): both knobs on, captured once per M (fixed grids), 3 replays with mutated ids == eager (same config).
    if (I == 256u) {
        for (const uint32_t M : {8u, 16u}) {
            const Arm on{1, 1, 1};
            pin(on);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            fwd(y_q, ws_p, M, 0u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                upload_ids(p29w2_ids(rep == 2u ? 3u : rep, kM, topk, E, 110u + rep));
                CHECK_OK(gpu.st->memset_async(y_q.view(), 0xA5, y_b));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto yg = p25w4_bits(y_q, static_cast<size_t>(M) * N, true);
                t.nonfin += p25w4_nonfinite(yg);
                pin(on);
                const size_t dd = p25w4_diff(yg, run(M));
                if (dd != 0u) std::fprintf(stderr, "  FAIL p29w6 route graph (%u,%u,%u) I=%u M=%u replay %u diff=%zu\n", kbg, kbu, kbd, I, M, rep, dd);
                t.d_graph += dd;
            }
        }
    }
    p29w6_reset_hooks();
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W6-2) P23 shared co-dispatch (W13 kNoInv slice) + `dedup_w2_p24` finalize with / without the P23 fold (W2 kNoInv)
// ---------------------------------------------------------------------------------------------------------------
inline void p29w6_moe_shared(Rng& r, uint32_t kb13, uint32_t kbd, uint32_t I, P29w6Tally& t) {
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
    // three output / workspace sets: 0 = pre-P29W6 reference, 1 = the arm under test, 2 = the M = 1 rows of rows_exact
    DeviceBuffer ws_m[3] = {dalloc(moe_ws_b), dalloc(moe_ws_b), dalloc(moe_ws_b)};
    DeviceBuffer ws_s[3] = {dalloc(sh_ws_b), dalloc(sh_ws_b), dalloc(sh_ws_b)};
    DeviceBuffer ys[3]   = {dalloc(y_b), dalloc(y_b), dalloc(y_b)};
    DeviceBuffer ybs[3]  = {dalloc(yb_b), dalloc(yb_b), dalloc(yb_b)};
    DeviceBuffer sgs[3]  = {dalloc(256u), dalloc(256u), dalloc(256u)};
    DeviceBuffer d_mid = dalloc(uint64_t(kMmax) * Is * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
    DeviceBuffer d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
    DeviceBuffer d_ids = dalloc(uint64_t(kMmax) * topk * 4u), d_wts = dup(p25w4_wts(size_t(kMmax) * topk, topk, 43u));
    auto off = [](const DeviceBuffer& b, uint64_t bytes) -> const void* { return static_cast<const uint8_t*>(b.dev_ptr()) + bytes; };
    auto upload_ids = [&](const std::vector<int32_t>& v) { upload_bytes(d_ids.view(0, v.size() * 4u), v.data(), v.size() * 4u); };

    struct Arm {
        int co, t16, w13, w2;
    };
    auto pin = [&](const Arm& a, int p29w2_mode) {
        p29w2_pin_w10(p29w2_mode); // NB4_P24 = 0: P29W2 owns the routed slice at I = 512 too
        exl3_w4a8_set_w13_t16_p29w5_override_for_test(a.t16);
        exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(a.co);
        exl3_w4a8_set_shared_fuse_p22_override_for_test(a.co);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
        exl3_w4a8_set_shared_acc_override_for_test(1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
        exl3_w4a8_set_shared_w13_override_for_test(0);
        exl3_w4a8_set_shared_2k_p20_override_for_test(0);
        exl3_w4a8_set_w13_noinv_p29w6_override_for_test(a.w13);
        exl3_w4a8_set_w2_noinv_p29w6_override_for_test(a.w2);
    };
    auto clear = [&](uint32_t s) {
        CHECK_OK(gpu.st->memset_async(ys[s].view(), 0xA5, y_b));
        CHECK_OK(gpu.st->memset_async(ybs[s].view(), 0xA5, yb_b));
        CHECK_OK(gpu.st->memset_async(sgs[s].view(), 0xA5, 256u));
    };
    // The `Qwen4Graph` caller pattern (no sync: capturable): `moe_p22` with the shared args on rows [row0, row0 + M), then the standalone
    // shared MLP iff `*done == false`. Outputs land at the start of set `s`.
    auto issue = [&](uint32_t s, uint32_t M, uint32_t row0, bool tp1, bool* done) {
        W4SharedFusedArgs a{};
        a.gate_w        = g;
        a.up_w          = u;
        a.down_w        = d;
        a.gate_inp_bf16 = d_gi.dev_ptr();
        a.sg_f32        = sgs[s].dev_ptr();
        a.y_out_bf16    = tp1 ? ybs[s].dev_ptr() : nullptr;
        a.ws            = ws_s[s].dev_ptr();
        a.ws_bytes      = sh_ws_b;
        const void* xp  = off(d_x, uint64_t(row0) * K * 2u);
        launch_exl3_w4a8_moe_p22(st, xp, off(d_ids, uint64_t(row0) * topk * 4u), off(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv,
                                 mo.dv, ys[s].dev_ptr(), ws_m[s].dev_ptr(), M, topk, true, 4u, nullptr, 0u, false, &a, done);
        if (!*done) {
            launch_exl3_w4a8_shared_mlp_acc(st, xp, a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), a.sg_f32,
                                            ys[s].dev_ptr(), d_dnv.dev_ptr(), ws_s[s].dev_ptr(), M, 4u, true, a.y_out_bf16);
        }
    };
    // Pre-P29W6 reference: co-dispatch off, P29W2 mode 0, both knobs 0 -> `moe_p22` (`*done == false`) + standalone `shared_mlp_acc`.
    auto reference = [&](uint32_t M, bool tp1) {
        pin(Arm{0, 0, 0, 0}, 0);
        bool done_ref = false;
        clear(0u);
        issue(0u, M, 0u, tp1, &done_ref);
        sync();
        return done_ref;
    };
    auto cmp = [&](uint32_t M, bool tp1) -> size_t {
        size_t dd = p25w4_diff(p25w4_bits(ys[1], size_t(M) * N, true), p25w4_bits(ys[0], size_t(M) * N, true));
        if (tp1) dd += p25w4_diff(p25w4_bits(ybs[1], size_t(M) * N, false), p25w4_bits(ybs[0], size_t(M) * N, false));
        dd += p25w4_diff(dl<uint32_t>(sgs[1].view(), M), dl<uint32_t>(sgs[0].view(), M));
        return dd;
    };
    const Arm   arms[] = {{1, 1, 0, 0}, {1, 1, 1, 0}, {1, 1, 0, 1}, {1, 1, 1, 1}, {1, 2, 0, 0}, {1, 2, 1, 1}, {0, 1, 0, 1}};
    const char* pats[] = {"spread", "hot"};

    for (const uint32_t pat : {0u, 1u}) { // uniform / skewed active experts
        upload_ids(p29w2_ids(pat, kMmax, topk, E, 120u + pat));
        for (const uint32_t M : {1u, 2u, 4u, 8u, 12u, 16u}) { // M <= 4: `shared_mlp_small` (kKind 0), M = 5..16: `shared_mlp_med_1p` (kKind 2)
            for (const bool tp1 : {true, false}) {
                const bool done_ref = reference(M, tp1);
                for (const Arm& a : arms) {
                    pin(a, 1);
                    bool           done = false;
                    const P29w6Cnt c0   = p29w6_cnt();
                    clear(1u);
                    issue(1u, M, 0u, tp1, &done);
                    sync();
                    const size_t   dd = cmp(M, tp1);
                    const P29w6Cnt dc = p29w6_delta(c0);
                    bool           bad = done_ref;
                    if (env_clean && M >= 2u) {
                        const uint64_t co = (a.co != 0) ? 1u : 0u;
                        bad = bad || done != (a.co != 0) || dc.p23 != co || dc.p29w2 != 1u || dc.p24 != 1u ||
                              dc.w13ni != ((a.co != 0 && a.w13 != 0) ? 1u : 0u) || dc.w2ni != ((a.w2 != 0) ? 1u : 0u);
                    }
                    if (env_clean && M == 1u) bad = bad || dc.w13ni != 0u || dc.w2ni != 0u; // M = 1: no dedup route
                    t.nonfin += p25w4_nonfinite(p25w4_bits(ys[1], size_t(M) * N, true));
                    if (dd != 0u || bad) {
                        std::fprintf(stderr,
                                     "  FAIL p29w6 co-dispatch (%u,%u,%u) I=%u %s M=%u tp1=%d co=%d t16=%d w13=%d w2=%d: diff=%zu done=%d/%d\n",
                                     kb13, kb13, kbd, I, pats[pat], M, tp1 ? 1 : 0, a.co, a.t16, a.w13, a.w2, dd, done ? 1 : 0,
                                     done_ref ? 1 : 0);
                        if (bad) p29w6_print_cnt("got ", dc);
                    }
                    t.d_knob += dd;
                    t.cnt_bad += bad ? 1u : 0u;
                    ++t.cases;
                    // rows_exact (TP = 2 F32, completed outputs, both knobs on): row m of this M == the M = 1 call on row m (`y`, `sg`).
                    if (tp1 || M < 2u || a.co == 0 || a.t16 != 1 || a.w13 == 0 || a.w2 == 0) continue;
                    const auto full = p25w4_bits(ys[1], size_t(M) * N, true);
                    const auto sgf  = dl<uint32_t>(sgs[1].view(), M);
                    size_t     drow = 0u;
                    for (uint32_t m = 0u; m < M; ++m) {
                        bool dn = false;
                        clear(2u);
                        issue(2u, 1u, m, false, &dn);
                        sync();
                        const auto row = p25w4_bits(ys[2], N, true);
                        drow += p25w4_diff(row, std::vector<uint32_t>(full.begin() + static_cast<std::ptrdiff_t>(size_t(m) * N),
                                                                      full.begin() + static_cast<std::ptrdiff_t>(size_t(m + 1u) * N)));
                        drow += (dl<uint32_t>(sgs[2].view(), 1u)[0] == sgf[m]) ? 0u : 1u;
                    }
                    if (drow != 0u) {
                        std::fprintf(stderr, "  FAIL p29w6 co-dispatch rows_exact (%u,%u,%u) I=%u %s M=%u: diff=%zu\n", kb13, kb13, kbd, I,
                                     pats[pat], M, drow);
                    }
                    t.d_rows += drow;
                }
            }
        }
    }

    // HipGraph (I = 256): captured once, 3 replays with mutated ids == the eager same-config call AND == the pre-P29W6 reference.
    if (I == 256u) {
        struct G {
            Arm      a;
            uint32_t M;
            bool     tp1;
        };
        const G gs[] = {{{1, 1, 1, 1}, 8u, true}, {{0, 1, 0, 1}, 12u, false}};
        for (const G& gc : gs) {
            pin(gc.a, 1);
            std::unique_ptr<HipGraphExec> exec;
            bool                          done_g = false;
            CHECK_OK(gpu.st->begin_capture());
            issue(1u, gc.M, 0u, gc.tp1, &done_g);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (env_clean && done_g != (gc.a.co != 0)) {
                std::fprintf(stderr, "  FAIL p29w6 co-dispatch graph capture (%u,%u,%u) co=%d: done=%d\n", kb13, kb13, kbd, gc.a.co,
                             done_g ? 1 : 0);
                ++t.cnt_bad;
            }
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                upload_ids(p29w2_ids(rep == 2u ? 3u : rep, kMmax, topk, E, 130u + rep));
                const bool done_ref = reference(gc.M, gc.tp1);
                clear(1u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const size_t d_ref = cmp(gc.M, gc.tp1); // graph == pre-P29W6 reference
                const auto   yg    = p25w4_bits(ys[1], size_t(gc.M) * N, true);
                const auto   ybg   = p25w4_bits(ybs[1], size_t(gc.M) * N, false);
                const auto   sgg   = dl<uint32_t>(sgs[1].view(), gc.M);
                t.nonfin += p25w4_nonfinite(yg);
                pin(gc.a, 1); // eager same config into the same set
                bool done_e = false;
                clear(1u);
                issue(1u, gc.M, 0u, gc.tp1, &done_e);
                sync();
                size_t d_eager = p25w4_diff(yg, p25w4_bits(ys[1], size_t(gc.M) * N, true));
                if (gc.tp1) d_eager += p25w4_diff(ybg, p25w4_bits(ybs[1], size_t(gc.M) * N, false));
                d_eager += p25w4_diff(sgg, dl<uint32_t>(sgs[1].view(), gc.M));
                if (d_ref != 0u || d_eager != 0u || done_ref || done_e != done_g) {
                    std::fprintf(stderr, "  FAIL p29w6 co-dispatch graph (%u,%u,%u) co=%d M=%u replay %u: vs ref %zu, vs eager %zu\n", kb13,
                                 kb13, kbd, gc.a.co, gc.M, rep, d_ref, d_eager);
                }
                t.d_graph += d_ref + d_eager;
                t.cnt_bad += (done_ref || done_e != done_g) ? 1u : 0u;
            }
        }
    }
    p29w6_reset_hooks();
}

inline void run_p29w6_exl3_noinv_tests() {
    std::printf("[P29-W6] global_inv-free p23_dedup_w13_w10_shared_p29w2 (W13_NOINV_P29W6) + dedup_w2_p24 finalize (W2_NOINV_P29W6)...\n");
    P29w6HookGuard guard;
    Rng            r(2906u);
    p29w6_knob_tests();

    struct Cfg {
        uint32_t kbg, kbu, kbd;
    };
    const Cfg  cfgs[] = {{3u, 3u, 3u}, {3u, 3u, 4u}, {4u, 4u, 4u}};
    P29w6Tally a;
    for (const Cfg& cf : cfgs) {
        for (const uint32_t I : {256u, 512u}) p29w6_moe_routes(r, cf.kbg, cf.kbu, cf.kbd, I, a);
    }
    CHECK(a.d_knob == 0u);
    CHECK(a.d_rows == 0u);
    CHECK(a.d_graph == 0u);
    CHECK(a.cnt_bad == 0u);
    CHECK(a.nonfin == 0u);
    std::printf("  %s p29w6 W10 route (3,3,3)/(3,3,4)/(4,4,4) x I 256/512 x spread/hot/rand x M 1..16 x (W13, W2, W2_P24) arms: "
                "diff vs arm 0=%zu, vs M=1 rows=%zu, graph=%zu, cnt_bad=%zu, nonfinite=%zu (%zu cases)\n",
                (a.d_knob + a.d_rows + a.d_graph + a.cnt_bad + a.nonfin) == 0u ? "ok  " : "FAIL", a.d_knob, a.d_rows, a.d_graph, a.cnt_bad,
                a.nonfin, a.cases);

    P29w6Tally b;
    for (const Cfg& cf : cfgs) {
        for (const uint32_t I : {256u, 512u}) p29w6_moe_shared(r, cf.kbg, cf.kbd, I, b);
    }
    CHECK(b.d_knob == 0u);
    CHECK(b.d_rows == 0u);
    CHECK(b.d_graph == 0u);
    CHECK(b.cnt_bad == 0u);
    CHECK(b.nonfin == 0u);
    std::printf("  %s p29w6 P23 co-dispatch + dedup_w2_p24 fold ((kb13, kbd) (3,3)/(3,4)/(4,4) x I 256/512 x spread/hot x M 1..16 x "
                "TP 1/2 x (co, T16, W13, W2) arms) == pre-P29W6 pair: diff=%zu rows_exact=%zu graph=%zu cnt/done bad=%zu nonfinite=%zu "
                "(%zu cases)\n",
                (b.d_knob + b.d_rows + b.d_graph + b.cnt_bad + b.nonfin) == 0u ? "ok  " : "FAIL", b.d_knob, b.d_rows, b.d_graph, b.cnt_bad,
                b.nonfin, b.cases);
}

inline void p29w6_exl3_noinv_gpu_test() { run_p29w6_exl3_noinv_tests(); }
