// models/qwen4/tests/test_p29w5_exl3_hot.inc — Phase 29 Wave 5 [P29-W5] EXL3 hot-path routing (GPU):
//   (1) HeadScreen top-16: `kHsTop16Rescore2Def` 64 (was 96) + `k_exl3_hs_top16_finish<3u>` / `<4u>` buckets (n_resc <= 96 / <= 128).
//   (2) `MAGNETO_EXL3_W4A8_SINGLE_FQ_P29W5`: single-target `launch_exl3_w4a8_dense` as ONE `dense_bm16_multi_fq_p29w3` (count 1) launch.
//   (3) `MAGNETO_EXL3_W4A8_W13_T16_P29W5`: `dedup_w13_w10_p29w2` column blocks per routed workgroup (0 = P29W2 rule, 1 = one, 2 = two).
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own):
//   models/qwen4/tests/test_qwen4_exl3_gpu.cpp      <- NOTE: the EXL3 TU, not test_qwen4_kernels_gpu.cpp: (3) reuses `p29w2_ids`,
//                                                      `p29w2_pin_w10`, `p29w2_cnt` / `p29w2_delta`, `P27cMoe` / `p27c_make_moe` and the
//                                                      `p25w4_*` helpers, which only exist in that TU (it already includes
//                                                      "exl3_head_screen.hpp" and "exl3_w4a8_launchers.hpp"; no includes here).
//     (1) INSIDE the anonymous namespace, right AFTER `#include "test_p29w2_exl3_w10.inc"`:
//           #include "test_p29w5_exl3_hot.inc"
//     (2) main(), next to `exl3_w4a8_moe_set_w10_p29w2_override_for_test(0);` (pre-P29W5 suites assert pre-P29W5 routes / counters:
//         test_p21_w2_exl3.inc / test_p24_w3_exl3.inc count `kDenseFusedP21` / `kHadqReg` on single-target dense calls, and
//         test_p29w2_exl3_w10.inc's `p29w2_want_cols` replicates the P29W2 column rule):
//           exl3_w4a8_set_single_fq_p29w5_override_for_test(0);
//           exl3_w4a8_set_w13_t16_p29w5_override_for_test(0);
//     (3) main(), last (after `p29w2_exl3_w10_gpu_test();`):
//           exl3_w4a8_set_single_fq_p29w5_override_for_test(-1); exl3_w4a8_set_w13_t16_p29w5_override_for_test(-1); p29w5_exl3_hot_gpu_test();
//
// Coverage:
//   (P29W5-0) Knobs: SINGLE_FQ_P29W5 / W13_T16_P29W5 override / getter round trips (0 / 1 / 2 / 7 -> clamp, negative -> -1), env defaults
//             (1 / 1) when unset, `kSingleFqP29W5` slot < kExl3W4A8P15KernelCount + reset, `exl3_hs_top16_rescore2() == 64` (env unset).
//   (P29W5-1) `exl3_hs_top16_finish_for_test`: V = 4096, M in {1, 5, 16}, n_resc in {1, 16, 64, 65, 80, 96, 97, 112, 128, 129, 200, 240} x
//             3 patterns (distinct gaussian, 4-level ties, NaN / +-inf / -0 sprinkled), slots >= n_resc poisoned with WINNING values: every
//             instantiated NJ with 32 NJ >= n_resc (and the production bucket nj = 0) BITWISE == <8u>; invalid nj / n_resc rejected (-1).
//   (P29W5-2) SINGLE_FQ: K = 2048, N in {2048, 512}, KB in {3, 4, 6}, M in {1, 2, 4, 8, 16}, F32 / BF16: knob 1 BITWISE == knob 0 (P21
//             `dense_bm16_multi_fused` count 1 / the had_quant + bm16 chain) and == the M = 1 rows (rows_exact); `kSingleFqP29W5` +1 iff
//             M >= 2 (knob on), `kDenseFusedP21` +0 when on, multi-launch counter +0; the 1 KiB header all-zero after a 0xA5-poisoned call.
//   (P29W5-3) W13_T16: standalone W10 route (`p29w2_pin_w10(1)`), (3, 3, 4) / (4, 4, 4) x I in {256, 512} x patterns spread / hot / rand x
//             M in {1, 4, 8, 12, 16}: modes 1 / 2 BITWISE == mode 0 AND == the M = 1 rows; `kDedupW13W10Nb2P29W2` +1 iff the mode's column
//             rule picks 2. P23 co-dispatch (the profiled `p23_dedup_w13_w10_shared_p29w2`): (3, 3, 4) x I in {256, 512} x M in
//             {2, 4, 8, 12, 16} x modes 0 / 1 / 2: `y`, `sg` BITWISE == the standalone `moe_p22` + `shared_mlp_acc` pair, `*done`.
// Every override touched here is reset to -1 / 0 at the end (also on a failing CHECK: RAII guard).

inline void p29w5_reset_hooks() {
    p29w2_reset_hooks(); // p27c / p25w4 hooks + W10_P29W2 / P29 / GUDN / tile hooks
    exl3_w4a8_set_single_fq_p29w5_override_for_test(-1);
    exl3_w4a8_set_w13_t16_p29w5_override_for_test(-1);
    exl3_w4a8_set_multi_fq_p29w3_override_for_test(-1);
    exl3_w4a8_set_multi_mixed_p21_override_for_test(-1);
    exl3_w4a8_set_multi_override_for_test(-1);
    exl3_w4a8_set_bm16_pf_override_for_test(-1);
    exl3_w4a8_set_bm16_fused_override_for_test(-1);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_hs_set_top16_rescore2_override_for_test(0);
}

struct P29w5HookGuard {
    ~P29w5HookGuard() { p29w5_reset_hooks(); }
};

// ---------------------------------------------------------------------------------------------------------------
// (P29W5-0) knobs / hooks / counters
// ---------------------------------------------------------------------------------------------------------------
inline void p29w5_knob_tests() {
    size_t bad = 0u;
    for (const int v : {0, 1, 2, 7}) {
        exl3_w4a8_set_single_fq_p29w5_override_for_test(v);
        bad += (exl3_w4a8_get_single_fq_p29w5_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_single_fq_p29w5_enabled() == (v != 0)) ? 0u : 1u;
        exl3_w4a8_set_w13_t16_p29w5_override_for_test(v);
        bad += (exl3_w4a8_get_w13_t16_p29w5_override_for_test() == v) ? 0u : 1u;
        bad += (exl3_w4a8_w13_t16_p29w5_mode() == static_cast<uint32_t>(std::min(v, 2))) ? 0u : 1u;
    }
    exl3_w4a8_set_single_fq_p29w5_override_for_test(-4); // any negative = unset
    exl3_w4a8_set_w13_t16_p29w5_override_for_test(-9);
    bad += (exl3_w4a8_get_single_fq_p29w5_override_for_test() == -1) ? 0u : 1u;
    bad += (exl3_w4a8_get_w13_t16_p29w5_override_for_test() == -1) ? 0u : 1u;
    const bool fq_env  = p25w4_env_unset("MAGNETO_EXL3_W4A8_SINGLE_FQ_P29W5");
    const bool t16_env = p25w4_env_unset("MAGNETO_EXL3_W4A8_W13_T16_P29W5");
    const bool rs_env  = p25w4_env_unset("MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE");
    if (fq_env) bad += exl3_w4a8_single_fq_p29w5_enabled() ? 0u : 1u;
    if (t16_env) bad += (exl3_w4a8_w13_t16_p29w5_mode() == 1u) ? 0u : 1u;
    exl3_hs_set_top16_rescore2_override_for_test(0);
    if (rs_env) bad += (exl3_hs_top16_rescore2() == 64u) ? 0u : 1u; // [P29-W5] default 64 (was 96)
    exl3_hs_set_top16_rescore2_override_for_test(96);
    bad += (exl3_hs_top16_rescore2() == 96u) ? 0u : 1u;
    exl3_hs_set_top16_rescore2_override_for_test(0);
    bad += (static_cast<uint32_t>(Exl3W4A8P15Kernel::kSingleFqP29W5) < kExl3W4A8P15KernelCount) ? 0u : 1u;
    exl3_w4a8_reset_p29w5_launch_counts_for_test();
    bad += (p25w4_cnt(Exl3W4A8P15Kernel::kSingleFqP29W5) == 0u) ? 0u : 1u;
    p29w5_reset_hooks();
    CHECK(bad == 0u);
    std::printf("  %s p29w5 knobs: SINGLE_FQ / W13_T16 round trips + clamp, env defaults 1 / 1 (env %s / %s), rescore2 default 64 (env %s), "
                "counter slot / reset (bad=%zu)\n",
                bad == 0u ? "ok  " : "FAIL", fq_env ? "unset" : "set", t16_env ? "unset" : "set", rs_env ? "unset" : "set", bad);
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W5-1) `k_exl3_hs_top16_finish<NJ>` buckets
// ---------------------------------------------------------------------------------------------------------------
struct P29w5Tally {
    size_t d_out = 0u, d_rows = 0u, cnt_bad = 0u, ret_bad = 0u, hdr_bad = 0u, nonfin = 0u, cases = 0u;
};

// Row m of the cand region: 512 words (ids [0, 256), value bits [256, 512)). Slots >= n_resc hold WINNING poison (in-range ids, huge
// finite values) so an NJ that failed to mask them would change the output.
inline std::vector<uint32_t> p29w5_cand_row(Rng& r, uint32_t V, uint32_t n_resc, uint32_t pat) {
    std::vector<uint32_t> w(512u, 0u);
    std::vector<uint32_t> perm(V);
    std::iota(perm.begin(), perm.end(), 0u);
    for (uint32_t i = 0u; i < n_resc; ++i) { // distinct ids (partial Fisher-Yates)
        const uint32_t j = i + r.u32() % (V - i);
        std::swap(perm[i], perm[j]);
    }
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (s < n_resc) {
            w[s]        = perm[s];
            uint32_t vb = f32_bits(static_cast<float>(r.gauss()));
            if (pat == 1u) vb = f32_bits(0.5f * static_cast<float>(static_cast<int>(r.u32() % 4u) - 1)); // 4 levels: ties everywhere
            if (pat == 2u) {
                const uint32_t k = r.u32() % 100u;
                if (k < 4u)       vb = 0x7FC00000u | (r.u32() & 0x3FFFFFu); // NaN payloads
                else if (k < 6u)  vb = 0xFFC00001u;
                else if (k < 8u)  vb = 0x7F800000u;                          // +inf
                else if (k < 10u) vb = 0xFF800000u;                          // -inf
                else if (k < 12u) vb = 0x80000000u;                          // -0
            }
            w[256u + s] = vb;
        } else {
            w[s]        = (s * 37u) % V;                  // in-range id
            w[256u + s] = f32_bits(1.0e30f + float(s));   // would win every round if not masked
        }
    }
    return w;
}

inline void p29w5_finish_sweep(Rng& r, P29w5Tally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t V  = 4096u;
    const uint64_t     wb = exl3_hs_workspace_bytes(16u, V);
    DeviceBuffer       ws = dalloc(wb);
    DeviceBuffer       oi = dalloc(16u * 16u * 4u), ov = dalloc(16u * 16u * 4u);
    auto run = [&](uint32_t M, uint32_t n_resc, uint32_t nj, std::vector<uint32_t>& ids, std::vector<uint32_t>& vals) -> int {
        CHECK_OK(gpu.st->memset_async(oi.view(), 0xA5, 16u * 16u * 4u));
        CHECK_OK(gpu.st->memset_async(ov.view(), 0xA5, 16u * 16u * 4u));
        const int ret = exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, M, n_resc, nj, oi.dev_ptr(), ov.dev_ptr());
        sync();
        ids  = dl<uint32_t>(oi.view(0u, uint64_t(M) * 64u), size_t(M) * 16u);
        vals = dl<uint32_t>(ov.view(0u, uint64_t(M) * 64u), size_t(M) * 16u);
        return ret;
    };
    for (const uint32_t M : {1u, 5u, 16u}) {
        const auto o = exl3_hs_top16_ws_offsets_for_test(V, M);
        CHECK(o.cand_stride >= 512u && o.pool == 240u);
        for (const uint32_t n_resc : {1u, 16u, 64u, 65u, 80u, 96u, 97u, 112u, 128u, 129u, 200u, 240u}) {
            for (uint32_t pat = 0u; pat < 3u; ++pat) {
                for (uint32_t m = 0u; m < M; ++m) {
                    const auto row = p29w5_cand_row(r, V, n_resc, pat);
                    upload_bytes(ws.view(o.cand_ids + uint64_t(m) * o.cand_stride * 4u, 512u * 4u), row.data(), 512u * 4u);
                }
                std::vector<uint32_t> ri, rv;
                const int             r8 = run(M, n_resc, 8u, ri, rv);
                t.ret_bad += (r8 == 0) ? 0u : 1u;
                for (const uint32_t nj : {0u, 2u, 3u, 4u}) {
                    if (nj != 0u && 32u * nj < n_resc) continue;
                    std::vector<uint32_t> gi, gv;
                    const int             rr = run(M, n_resc, nj, gi, gv);
                    const size_t          d  = p25w4_diff(gi, ri) + p25w4_diff(gv, rv);
                    if (d != 0u || rr != 0) {
                        std::fprintf(stderr, "  FAIL p29w5 top16 finish M=%u n_resc=%u pat=%u nj=%u vs <8u>: diff=%zu ret=%d\n", M, n_resc,
                                     pat, nj, d, rr);
                    }
                    t.d_out += d;
                    t.ret_bad += (rr == 0) ? 0u : 1u;
                    ++t.cases;
                }
            }
        }
    }
    // Invalid arguments: -1, nothing launched.
    size_t bad = 0u;
    bad += (exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, 4u, 97u, 3u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u;  // 96 < 97
    bad += (exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, 4u, 129u, 4u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u; // 128 < 129
    bad += (exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, 4u, 64u, 5u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u;  // not instantiated
    bad += (exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, 4u, 0u, 0u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u;
    bad += (exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, 4u, 241u, 8u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u;
    bad += (exl3_hs_top16_finish_for_test(st, ws.dev_ptr(), V, 17u, 64u, 0u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u;
    bad += (exl3_hs_top16_finish_for_test(st, nullptr, V, 4u, 64u, 0u, oi.dev_ptr(), ov.dev_ptr()) == -1) ? 0u : 1u;
    sync();
    if (bad != 0u) std::fprintf(stderr, "  FAIL p29w5 top16 finish invalid-argument rejection: bad=%zu\n", bad);
    t.ret_bad += bad;
    t.cases += 7u;
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W5-2) SINGLE_FQ_P29W5: single-target dense parity, rows_exact, counters, header
// ---------------------------------------------------------------------------------------------------------------
inline void p29w5_pin_dense(int single_fq) {
    p29w5_reset_hooks();
    exl3_w4a8_set_single_fq_p29w5_override_for_test(single_fq);
    exl3_w4a8_set_multi_fq_p29w3_override_for_test(1);
    exl3_w4a8_set_multi_mixed_p21_override_for_test(1);
    exl3_w4a8_set_multi_override_for_test(1);
    exl3_w4a8_set_atomic_sk_override_for_test(2);
    exl3_w4a8_set_bm16_pf_override_for_test(4);
    exl3_w4a8_set_bm16_fused_override_for_test(0);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(0);
}

inline void p29w5_single_fq_sweep(Rng& r, P29w5Tally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t K = 2048u, kM = 16u, kMinM = 2u;
    const bool         env_clean = p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") && p25w4_env_unset("MAGNETO_EXL3_W4A8_MULTI_FQ_P29W3");
    const auto         xv        = rand_bf16(r, size_t(kM) * K, 0.85);
    DeviceBuffer       d_x       = dup(xv);
    for (const uint32_t N : {2048u, 512u}) {
        for (const uint32_t kb : {3u, 4u, 6u}) {
            DeviceBuffer   d_tr = dup(rand_trellis(r, K, N, kb)), d_suh = dup(rand_f16_signs(r, K));
            DeviceBuffer   d_svh = dup(rand_f16_scales(r, N, 0.04, 0.16));
            Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, kb, kExl3CodebookMul24};
            const uint64_t ws_b = exl3_w4a8_dense_ws_bytes(kM, K, N), y_b = uint64_t(kM) * N * 4u;
            DeviceBuffer   ws_ref = dalloc(ws_b), ws_p = dalloc(ws_b), y_ref = dalloc(y_b), y_p = dalloc(y_b);
            for (const bool f32 : {true, false}) {
                const uint64_t esz = f32 ? 4u : 2u;
                // rows_exact reference: the M = 1 call on every row (knob-independent: M = 1 never reaches the P29W5 route).
                p29w5_pin_dense(1);
                CHECK_OK(gpu.st->memset_async(y_ref.view(), 0xA5, y_b));
                for (uint32_t m = 0u; m < kM; ++m) {
                    launch_exl3_w4a8_dense(st, static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u, wv,
                                           static_cast<uint8_t*>(y_ref.dev_ptr()) + uint64_t(m) * N * esz, ws_ref.dev_ptr(), 1u, f32, kMinM,
                                           false);
                }
                const auto rows = p25w4_bits(y_ref, size_t(kM) * N, f32);
                for (const uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
                    const std::vector<uint32_t> rows_m(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(M) * N);
                    // knob 0: the pre-P29W5 route (P21 `dense_bm16_multi_fused` count 1, or the chain for KB 3).
                    p29w5_pin_dense(0);
                    CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
                    const uint64_t s0 = p25w4_cnt(Exl3W4A8P15Kernel::kSingleFqP29W5);
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, y_p.dev_ptr(), ws_ref.dev_ptr(), M, f32, kMinM, false);
                    const auto     ref = p25w4_bits(y_p, size_t(M) * N, f32);
                    const uint64_t s1  = p25w4_cnt(Exl3W4A8P15Kernel::kSingleFqP29W5);
                    // knob 1 on a 0xA5-poisoned workspace (the ordered-ticket header sanitizes it; all-zero after).
                    p29w5_pin_dense(1);
                    if (M >= 2u) CHECK_OK(gpu.st->memset_async(ws_p.view(), 0xA5, ws_b));
                    CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
                    const uint64_t f0 = p25w4_cnt(Exl3W4A8P15Kernel::kDenseFusedP21);
                    const uint64_t m0 = exl3_w4a8_multi_launch_count_for_test();
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, y_p.dev_ptr(), ws_p.dev_ptr(), M, f32, kMinM, false);
                    const auto     got = p25w4_bits(y_p, size_t(M) * N, f32);
                    const uint64_t s2  = p25w4_cnt(Exl3W4A8P15Kernel::kSingleFqP29W5);
                    const uint64_t df  = p25w4_cnt(Exl3W4A8P15Kernel::kDenseFusedP21) - f0;
                    const uint64_t dm  = exl3_w4a8_multi_launch_count_for_test() - m0;
                    size_t         hz  = 0u;
                    if (M >= 2u) {
                        for (const uint32_t w : dl<uint32_t>(ws_p.view(0u, 1024u), 256u)) hz += (w != 0u) ? 1u : 0u;
                    }
                    const size_t d  = p25w4_diff(got, ref);
                    const size_t dr = p25w4_diff(got, rows_m);
                    const bool   cb = env_clean && (s1 != s0 || s2 - s1 != ((M >= 2u) ? 1u : 0u) || df != 0u || dm != 0u);
                    size_t       nf = 0u;
                    if (f32) nf = p25w4_nonfinite(got);
                    if (d != 0u || dr != 0u || cb || hz != 0u || nf != 0u) {
                        std::fprintf(stderr,
                                     "  FAIL p29w5 single_fq N=%u kb=%u M=%u f32=%d: diff vs knob 0=%zu, vs M=1 rows=%zu, hdr=%zu, nonfinite=%zu, "
                                     "kSingleFqP29W5 %llu/%llu kDenseFusedP21 %llu multi %llu\n",
                                     N, kb, M, f32 ? 1 : 0, d, dr, hz, nf, static_cast<unsigned long long>(s1 - s0),
                                     static_cast<unsigned long long>(s2 - s1), static_cast<unsigned long long>(df),
                                     static_cast<unsigned long long>(dm));
                    }
                    t.d_out += d;
                    t.d_rows += dr;
                    t.cnt_bad += cb ? 1u : 0u;
                    t.hdr_bad += hz;
                    t.nonfin += nf;
                    ++t.cases;
                }
            }
        }
    }
    p29w5_reset_hooks();
}

// ---------------------------------------------------------------------------------------------------------------
// (P29W5-3) W13_T16_P29W5: standalone W10 route + P23 co-dispatch parity across modes 0 / 1 / 2
// ---------------------------------------------------------------------------------------------------------------
// Host replica of the P29W5 column rule on an eligible layer with `DEDUP_W10 = 1` (no test pin), on top of P29W2 mode `p29w2_mode`.
inline uint32_t p29w5_want_cols(int t16, int p29w2_mode, uint32_t M, uint32_t topk, uint32_t I) {
    if (p29w2_mode <= 0) return 0u;
    if (t16 == 1) return 1u;
    if (t16 >= 2) return ((I >> 7) >= 2u) ? 2u : 1u;
    return p29w2_want_cols(p29w2_mode, 1, M, topk, I);
}

inline void p29w5_moe_routes(Rng& r, uint32_t kbg, uint32_t kbu, uint32_t kbd, uint32_t I, P29w5Tally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 64u, topk = 8u, K = 2048u, N = 2048u, kM = 16u;
    P27cMoe            mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, kbg, kbu, kbd);
    DeviceBuffer   d_x = dup(rand_bf16(r, static_cast<size_t>(kM) * K, 0.85)), d_ids = dalloc(uint64_t(kM) * topk * 4u);
    DeviceBuffer   d_wts = dup(p25w4_wts(size_t(kM) * topk, topk, 37u));
    const uint64_t ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N), y_b = uint64_t(kM) * N * 4u;
    DeviceBuffer   ws_ref = dalloc(ws_b), ws_p = dalloc(ws_b);
    DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b);
    auto off = [](const DeviceBuffer& b, uint64_t bytes) -> const void* { return static_cast<const uint8_t*>(b.dev_ptr()) + bytes; };
    auto fwd = [&](DeviceBuffer& y, DeviceBuffer& ws, uint32_t M, uint32_t row0) {
        launch_exl3_w4a8_moe_forward(st, off(d_x, uint64_t(row0) * K * 2u), off(d_ids, uint64_t(row0) * topk * 4u),
                                     off(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv,
                                     static_cast<uint8_t*>(y.dev_ptr()) + uint64_t(row0) * N * 4u, ws.dev_ptr(), M, topk, true, 4u);
    };
    const bool  env_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
    const char* pats[]    = {"spread", "hot", "mixed", "rand"};
    for (const uint32_t pat : {0u, 1u, 3u}) { // uniform, heavily skewed (every token -> experts 0..7), random pools
        const auto idv = p29w2_ids(pat, kM, topk, E, 70u + pat);
        upload_bytes(d_ids.view(0, idv.size() * 4u), idv.data(), idv.size() * 4u);
        p29w5_reset_hooks();
        exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
        for (uint32_t m = 0u; m < kM; ++m) fwd(y_ref, ws_ref, 1u, m);
        const auto ref = p25w4_bits(y_ref, static_cast<size_t>(kM) * N, true);
        t.nonfin += p25w4_nonfinite(ref);
        for (const uint32_t M : {1u, 4u, 8u, 12u, 16u}) {
            const std::vector<uint32_t> ref_m(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(M) * N);
            std::vector<uint32_t>       legacy;
            for (const int t16 : {0, 1, 2}) {
                p29w2_pin_w10(1); // P29W2 mode 1, the production W10 route
                exl3_w4a8_set_w13_t16_p29w5_override_for_test(t16);
                const P29w2Cnt c0 = p29w2_cnt();
                CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
                fwd(y_p, ws_p, M, 0u);
                const auto     g    = p25w4_bits(y_p, static_cast<size_t>(M) * N, true);
                const P29w2Cnt d    = p29w2_delta(c0);
                const uint32_t cols = (M >= 2u) ? p29w5_want_cols(t16, 1, M, topk, I) : 0u;
                const bool     cbad = env_clean && M >= 2u && (d.p29w2 != ((cols != 0u) ? 1u : 0u) || d.nb2 != ((cols == 2u) ? 1u : 0u));
                if (t16 == 0) legacy = g;
                const size_t dr  = p25w4_diff(g, ref_m);
                const size_t dl0 = p25w4_diff(g, legacy);
                t.nonfin += p25w4_nonfinite(g);
                if (dr != 0u || dl0 != 0u || cbad) {
                    std::fprintf(stderr, "  FAIL p29w5 w13_t16 (%u,%u,%u) I=%u %s M=%u mode=%d: diff vs M=1 rows %zu, vs mode 0 %zu\n", kbg, kbu,
                                 kbd, I, pats[pat], M, t16, dr, dl0);
                    if (cbad) p29w2_print_cnt("got ", d);
                }
                t.d_rows += dr;
                t.d_out += dl0;
                t.cnt_bad += cbad ? 1u : 0u;
                ++t.cases;
            }
        }
    }
    p29w5_reset_hooks();
}

// The P23 co-dispatch (routed P29W2 slice + `shared_mlp_*` in ONE launch): the profiled `p23_dedup_w13_w10_shared_p29w2<KB, kNbCols, kKind>`.
inline void p29w5_moe_shared(Rng& r, uint32_t kb13, uint32_t kbd, uint32_t I, P29w5Tally& t) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, Is = 512u, kMmax = 16u;
    const bool env_clean = p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") && p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") &&
                           p25w4_env_unset("MAGNETO_EXL3_MOE_SIMT_SK");
    P27cMoe mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, kb13, kb13, kbd);
    DeviceBuffer   d_sg_t = dup(rand_trellis(r, K, Is, 4u)), d_su_t = dup(rand_trellis(r, K, Is, 4u)), d_sd_t = dup(rand_trellis(r, Is, N, 4u));
    DeviceBuffer   d_sg_s = dup(rand_f16_signs(r, K)), d_su_s = dup(rand_f16_signs(r, K)), d_sd_s = dup(rand_f16_signs(r, Is));
    DeviceBuffer   d_sg_v = dup(rand_f16_scales(r, Is, 0.05, 0.18)), d_su_v = dup(rand_f16_scales(r, Is, 0.05, 0.18));
    DeviceBuffer   d_sd_v = dup(rand_f16_scales(r, N, 0.05, 0.18));
    Exl3LinearView g{d_sg_t.dev_ptr(), d_sg_s.dev_ptr(), d_sg_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    Exl3LinearView u{d_su_t.dev_ptr(), d_su_s.dev_ptr(), d_su_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    Exl3LinearView d{d_sd_t.dev_ptr(), d_sd_s.dev_ptr(), d_sd_v.dev_ptr(), Is, N, 4u, kExl3CodebookMul24};
    const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
    const uint64_t sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, Is, N);
    const uint64_t y_b      = uint64_t(kMmax) * N * 4u;
    DeviceBuffer   ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b), ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);
    DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b);
    DeviceBuffer   sg_ref = dalloc(256u), sg_p = dalloc(256u);
    DeviceBuffer   d_mid = dalloc(uint64_t(kMmax) * Is * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
    DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
    const auto     idv = p25w4_ids(kMmax, topk, E, 9u);
    DeviceBuffer   d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 9u));

    auto pin = [&](int co, int mode, int t16) {
        p29w2_pin_w10(mode); // NB4_P24 = 0: P29W2 owns the routed slice at I = 512 too
        exl3_w4a8_set_w13_t16_p29w5_override_for_test(t16);
        exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(co);
        exl3_w4a8_set_shared_fuse_p22_override_for_test(co);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
        exl3_w4a8_set_shared_acc_override_for_test(1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
        exl3_w4a8_set_shared_w13_override_for_test(0);
        exl3_w4a8_set_shared_2k_p20_override_for_test(0);
    };
    // The `Qwen4Graph` caller pattern (TP = 2: no BF16 copy): `moe_p22` with the shared args, then the standalone shared MLP iff `*done == false`.
    auto issue = [&](bool ref, uint32_t M, bool* done) {
        DeviceBuffer&     wsm = ref ? ws_m_ref : ws_m_p;
        DeviceBuffer&     wss = ref ? ws_s_ref : ws_s_p;
        DeviceBuffer&     y   = ref ? y_ref : y_p;
        W4SharedFusedArgs a{};
        a.gate_w        = g;
        a.up_w          = u;
        a.down_w        = d;
        a.gate_inp_bf16 = d_gi.dev_ptr();
        a.sg_f32        = (ref ? sg_ref : sg_p).dev_ptr();
        a.y_out_bf16    = nullptr;
        a.ws            = wss.dev_ptr();
        a.ws_bytes      = sh_ws_b;
        CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
        CHECK_OK(gpu.st->memset_async((ref ? sg_ref : sg_p).view(), 0xA5, 256u));
        launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), wsm.dev_ptr(), M,
                                 topk, true, 4u, nullptr, 0u, false, &a, done);
        if (!*done) {
            launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), a.sg_f32,
                                            y.dev_ptr(), d_dnv.dev_ptr(), wss.dev_ptr(), M, 4u, true, a.y_out_bf16);
        }
        sync();
    };

    for (const uint32_t M : {2u, 4u, 8u, 12u, 16u}) { // M <= 4: `shared_mlp_small` (kKind 0), M = 5..16: `shared_mlp_med_1p` (kKind 2)
        // Reference: co-dispatch off, P29W2 mode 0 -> `moe_p22` (`*done == false`) + standalone `shared_mlp_acc`.
        pin(0, 0, 0);
        bool done_ref = false;
        issue(true, M, &done_ref);
        const auto yr = p25w4_bits(y_ref, size_t(M) * N, true);
        const auto sr = dl<uint32_t>(sg_ref.view(), M);
        for (const int t16 : {0, 1, 2}) {
            pin(1, 1, t16);
            bool           done = false;
            const P29w2Cnt c0   = p29w2_cnt();
            issue(false, M, &done);
            const P29w2Cnt dc   = p29w2_delta(c0);
            const auto     yp   = p25w4_bits(y_p, size_t(M) * N, true);
            const size_t   dd   = p25w4_diff(yp, yr) + p25w4_diff(dl<uint32_t>(sg_p.view(), M), sr);
            const uint32_t cols = p29w5_want_cols(t16, 1, M, topk, I);
            const bool     bad  = done_ref || (env_clean && (!done || dc.p23 != 1u || dc.p29w2 != ((cols != 0u) ? 1u : 0u) ||
                                                         dc.nb2 != ((cols == 2u) ? 1u : 0u)));
            t.nonfin += p25w4_nonfinite(yp);
            if (dd != 0u || bad) {
                std::fprintf(stderr, "  FAIL p29w5 w13_t16 p23 co-dispatch (%u,%u,%u) I=%u M=%u mode=%d: diff=%zu done=%d/%d\n", kb13, kb13, kbd,
                             I, M, t16, dd, done ? 1 : 0, done_ref ? 1 : 0);
                if (bad) p29w2_print_cnt("got ", dc);
            }
            t.d_out += dd;
            t.cnt_bad += bad ? 1u : 0u;
            ++t.cases;
        }
    }
    p29w5_reset_hooks();
}

inline void run_p29w5_exl3_hot_tests() {
    std::printf("[P29-W5] EXL3 hot path: HS top-16 finish <3u>/<4u> + rescore2 64, SINGLE_FQ_P29W5 o_proj, W13_T16_P29W5 dedup w13 columns...\n");
    P29w5HookGuard guard;
    Rng            r(2905u);
    p29w5_knob_tests();

    P29w5Tally a;
    p29w5_finish_sweep(r, a);
    CHECK(a.d_out == 0u);
    CHECK(a.ret_bad == 0u);
    std::printf("  %s p29w5 top16 finish NJ 2/3/4 + production bucket vs <8u> (M 1/5/16 x n_resc 1..240 x 3 patterns, poisoned tails): "
                "diff=%zu ret_bad=%zu (%zu cases)\n",
                (a.d_out + a.ret_bad) == 0u ? "ok  " : "FAIL", a.d_out, a.ret_bad, a.cases);

    P29w5Tally b;
    p29w5_single_fq_sweep(r, b);
    CHECK(b.d_out == 0u);
    CHECK(b.d_rows == 0u);
    CHECK(b.cnt_bad == 0u);
    CHECK(b.hdr_bad == 0u);
    CHECK(b.nonfin == 0u);
    std::printf("  %s p29w5 single_fq (N 2048/512 x KB 3/4/6 x M 1..16 x F32/BF16) vs knob 0: diff=%zu rows_exact=%zu cnt_bad=%zu hdr=%zu "
                "nonfinite=%zu (%zu cases)\n",
                (b.d_out + b.d_rows + b.cnt_bad + b.hdr_bad + b.nonfin) == 0u ? "ok  " : "FAIL", b.d_out, b.d_rows, b.cnt_bad, b.hdr_bad,
                b.nonfin, b.cases);

    struct Cfg {
        uint32_t kbg, kbu, kbd;
    };
    const Cfg  cfgs[] = {{3u, 3u, 4u}, {4u, 4u, 4u}};
    P29w5Tally c;
    for (const Cfg& cf : cfgs) {
        for (const uint32_t I : {256u, 512u}) p29w5_moe_routes(r, cf.kbg, cf.kbu, cf.kbd, I, c);
    }
    for (const uint32_t I : {256u, 512u}) p29w5_moe_shared(r, 3u, 4u, I, c);
    CHECK(c.d_out == 0u);
    CHECK(c.d_rows == 0u);
    CHECK(c.cnt_bad == 0u);
    CHECK(c.nonfin == 0u);
    std::printf("  %s p29w5 w13_t16 modes 1/2 vs 0 (W10 route (3,3,4)/(4,4,4) x I 256/512 x spread/hot/rand x M 1..16 + P23 co-dispatch): "
                "diff=%zu vs M=1 rows=%zu cnt_bad=%zu nonfinite=%zu (%zu cases)\n",
                (c.d_out + c.d_rows + c.cnt_bad + c.nonfin) == 0u ? "ok  " : "FAIL", c.d_out, c.d_rows, c.cnt_bad, c.nonfin, c.cases);
}

inline void p29w5_exl3_hot_gpu_test() { run_p29w5_exl3_hot_tests(); }
