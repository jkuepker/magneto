// models/qwen4/tests/test_p23_w1_exl3.inc — Phase 23 [P23-W1] EXL3 W4A8: shared-expert co-dispatch on the `PREQ = 0` dedup route
// (`MAGNETO_EXL3_W4A8_SHARED_FUSE_DEDUP_P23`, GPU, 0-bit-diff) + prefill route-equivalence harness (GPU).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here; self-contained: every helper is defined here with a `p23w1_`
// prefix, nothing from other `.inc` files is used). Then call `p23w1_exl3_test();` from `main()` (after `p22w1_exl3_moe_test();`, i.e.
// with every earlier override back at -1):
//
//   void p23w1_exl3_test();
//
//   (P23-0) Knob: override / getter round trip, env default (1) when unset; `kExl3W4A8P15KernelCount` covers the new counter.
//   (P23-1) `SHARED_FUSE_DEDUP_P23` 1 vs 0, BITWISE, on the PRODUCTION decode route (`PREQ` unset, `MOE_PREPQ_W16 = 0` -> `dedup_small` ->
//           `dedup_w13_w10` -> legacy `dedup_w2` + P18 finalize; shared `shared_mlp_small` M <= 4 / `shared_mlp_med_1p` M = 5..16):
//           E = 32, topk = 8, K = N = 2048, routed I (`Iloc`) = 512 and 256 (TP = 1 / TP = 2 shards, shared I = routed I), every k_bits 4,
//           `mul24`; M = 2, 4, 8, 12, 16 (both W10 `kNbCols` = 1 and 2 are reached: P * ceil(I / 256) >= 80); TP = 1 (`y` F32 keeps `r`,
//           `y_bf16 = bf16(r + sg * s)`) and TP = 2 (`y = r + sg * s` F32 in place). Both sides are the `Qwen4Graph` caller pattern
//           (`launch_exl3_w4a8_moe_p22`, then the standalone `launch_exl3_w4a8_shared_mlp_acc` only if `*out_shared_done == false`) and must
//           equal the pre-P22 `launch_exl3_w4a8_moe_forward` + `launch_exl3_w4a8_shared_mlp_acc` pair BITWISE (`y`, `y_bf16`, `sg`).
//           Knob 1 runs twice: in-launch bucketing, and on top of `launch_exl3_w4a8_moe_dedup_tables_p22` + `dedup_precomputed = true`
//           (the production router-dedup call). Non-vacuity: knob 1 -> `*out_shared_done == true` and `kSharedFuseDedupP23` + 1 /
//           `kSharedFuseP22` + 1; knob 0 -> false, + 0. `rows_exact` (TP = 2, knob 1): row m of M = 4 / 12 == the M = 1 call on row m.
//           Persistent headers (MoE `done | counts | acc_i64`, shared `done[]`) all-zero after every call; canaries past `y` / `y_bf16`.
//   (P23-2) Contract (TP = 1): `SHARED_FUSE_P22 = 0` -> no co-dispatch; `MOE_PREPQ_W16 = 1` (preq route) -> the P22 co-dispatch runs (P23
//           counter + 0); `DEDUP_W12 = 1` -> no co-dispatch; `DEDUP_CNT1 = 0`, forced W10 `kNbCols` 2 / 1 (test modes 2 / 3; incl.
//           `<kNbCols = 2, shared_mlp_small>` at M = 4 and `<1, med_1p>` at M = 16) -> P23 co-dispatch. Every completed output bitwise == the
//           pre-P22 pair.
//   (P23-3) HipGraph: `dedup_tables_p22` + `moe_p22(dedup_precomputed, shared)` (P23 co-dispatched, TP = 1, M = 8) captured once, replayed
//           6x with mutated x / ids / weights == the eager pre-P22 pair; headers zero after every replay.
//   (P23-4) `MAGNETO_EXL3_W4A8_PF_DENSE_P23` 1 vs 0 + prefill dense route equivalence (`launch_exl3_w4a8_dense_recon`, K = 2048,
//           N = 2048 / 512, M = 64, 256, 1024, 1064, 1500, 4096 (1064 / 1500: partial BM = 256 tiles), F32 + BF16): trellis `dense_gemm`
//           (recon off) == `dense_i8_gemm_p19` (P23 = 0) == `_p20` == `_p21` == `_w16` (PF_P19 off) == PF_DENSE_P23 = 1 (`dense_i8_gemm_p23`
//           where M >= 1024 and the BM = 256 grid has >= 64 workgroups, P19 elsewhere), BITWISE. Counters: `kPfDenseP23` moves exactly on
//           that predicate with P23 = 1 (never with P23 = 0), `kDenseI8GemmP19` keeps counting.
//   (P23-5) `MAGNETO_EXL3_W4A8_PF_MOE_P23` 1 vs 0 + prefill MoE route equivalence (`launch_exl3_w4a8_moe_forward` / `_recon_p22`, E = 256,
//           topk = 8, K = 2048, I = 256, N = 2048, skewed routing, M = 64, 256, 1024, 4096): baseline (P23 = 0: `bm128_8w` / BM 64 /
//           `int64` at M = 64) == `bm64_w14` == `bm256_p20` == `moe_recon_p22` == P23 = 1 == P23 = 1 + recon, BITWISE; baseline vs the
//           exact `int64` fixed-point mode: rel-L2 <= 1e-2, zero non-finite; sub-modes 2 / 3 / 4 (rot_quant / tile-major / combine only)
//           bitwise too. Counters with mode 1: `kPfMoeP23` + 1, `kRotQP23` + 1, `kMoeOrderP23` + 1 iff M >= 1024 (BM = 128 route),
//           `kCombineP23` + 1 iff M > 64 (non-atomic route); sub-modes move only their own counter (+ `kPfMoeP23` iff it ran); all + 0 at 0.
//           Fused combine (`launch_exl3_w4a8_moe_forward_fused`, F32 shared, BF16 out): P23 1 vs 0 bitwise (BF16 output + F32 fallback),
//           `kMoeCombineFused` / `kCombineP23` deltas.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p23w1_reset_hooks() {
    exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(-1);
    exl3_w4a8_set_pf_dense_p23_override_for_test(-1);
    exl3_w4a8_set_pf_moe_p23_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_p22_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w10_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(-1);
    exl3_w4a8_moe_set_w13_256t_p20_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_cnt1_override_for_test(-1);
    exl3_w4a8_set_dedup_tile4_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    exl3_w4a8_moe_set_fin_p18_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_fused_override_for_test(-1);
    exl3_w4a8_set_shared_acc_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_1pass_override_for_test(-1);
    exl3_w4a8_set_shared_w13_override_for_test(-1);
    exl3_w4a8_set_shared_2k_p20_override_for_test(-1);
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(-1);
    exl3_w4a8_set_dense_pf_p19_override_for_test(-1);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(-1);
    exl3_w4a8_set_dense_occ_p21_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(-1);
    exl3_w4a8_moe_set_recon_p22_override_for_test(-1);
    exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(-1);
    exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(-1);
}

struct P23w1HookGuard {
    ~P23w1HookGuard() { p23w1_reset_hooks(); }
};

inline bool p23w1_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

inline uint64_t p23w1_cnt(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p23w1_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p23w1_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// Number of bytes in `[off, off + bytes)` of `buf` that differ from `pattern`.
inline size_t p23w1_canary_bad(const DeviceBuffer& buf, uint64_t off, uint64_t bytes, uint8_t pattern) {
    sync();
    const auto v = dl<uint8_t>(buf.view(off, bytes), static_cast<size_t>(bytes));
    size_t     n = 0u;
    for (uint8_t b : v) n += (b != pattern) ? 1u : 0u;
    return n;
}

inline uint64_t p23w1_align256(uint64_t v) { return (v + 255u) & ~uint64_t(255u); }

struct P23w1Moe {
    DeviceBuffer     d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView gv{}, uv{}, dv{};
};

// `n_uniq` distinct random trellis sets, tiled over the E experts (keeps E = 256 host generation cheap); `suh` / `svh` distinct per expert.
inline void p23w1_make_moe(Rng& rng, P23w1Moe& mo, uint32_t E, uint32_t n_uniq, uint32_t K, uint32_t I, uint32_t N, uint32_t kb,
                           uint8_t cb) {
    const size_t          e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kb);
    const size_t          e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kb);
    std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_g), tdv(E * e_tr_d);
    std::vector<uint16_t> gsuh(size_t(E) * K), usuh(size_t(E) * K), dsuh(size_t(E) * I);
    std::vector<uint16_t> gsvh(size_t(E) * I), usvh(size_t(E) * I), dsvh(size_t(E) * N);
    std::vector<std::vector<int16_t>> ug(n_uniq), uu(n_uniq), ud(n_uniq);
    for (uint32_t q = 0u; q < n_uniq; ++q) {
        ug[q] = rand_trellis(rng, K, I, kb);
        uu[q] = rand_trellis(rng, K, I, kb);
        ud[q] = rand_trellis(rng, I, N, kb);
    }
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t q = (e * 7u + 3u) % n_uniq;
        std::copy(ug[q].begin(), ug[q].end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
        std::copy(uu[q].begin(), uu[q].end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
        std::copy(ud[q].begin(), ud[q].end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
        const auto s0 = rand_f16_signs(rng, K), s1 = rand_f16_signs(rng, K), s2 = rand_f16_signs(rng, I);
        std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        const auto v0 = rand_f16_scales(rng, I, 0.05, 0.18), v1 = rand_f16_scales(rng, I, 0.05, 0.18);
        const auto v2 = rand_f16_scales(rng, N, 0.05, 0.18);
        std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * N));
    }
    mo.d_tg = dup(tgv);
    mo.d_tu = dup(tuv);
    mo.d_td = dup(tdv);
    mo.d_gs = dup(gsuh);
    mo.d_us = dup(usuh);
    mo.d_ds = dup(dsuh);
    mo.d_gv = dup(gsvh);
    mo.d_uv = dup(usvh);
    mo.d_dv = dup(dsvh);
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kb, cb};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kb, cb};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kb, cb};
}

struct P23w1Lin {
    DeviceBuffer   d_t, d_s, d_v;
    Exl3LinearView w{};
};

inline void p23w1_make_lin(Rng& rng, P23w1Lin& l, uint32_t K, uint32_t N, uint32_t kb, uint8_t cb) {
    l.d_t = dup(rand_trellis(rng, K, N, kb));
    l.d_s = dup(rand_f16_signs(rng, K));
    l.d_v = dup(rand_f16_scales(rng, N, 0.05, 0.18));
    l.w   = Exl3LinearView{l.d_t.dev_ptr(), l.d_s.dev_ptr(), l.d_v.dev_ptr(), K, N, kb, cb};
}

// Decode routing: `topk` distinct experts per token; even tokens share a pool of `topk + 2` experts (multi-pair dedup tiles), odd tokens
// spread over all E; slots `p % 11 == 10` dropped (-1).
inline std::vector<int32_t> p23w1_decode_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk);
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t pool = ((m & 1u) == 0u) ? (topk + 2u) : E;
        const uint32_t base = (m * 5u + salt * 3u) % pool;
        for (uint32_t k = 0u; k < topk; ++k) {
            const uint32_t p = m * topk + k;
            ids[p]           = static_cast<int32_t>((base + k) % pool);
            if ((p + salt) % 11u == 10u) ids[p] = -1;
        }
    }
    return ids;
}

// Prefill routing: slot 0 -> hot experts 0..3 (M / 4 pairs each: several BM = 128 tiles at M >= 1024), other slots spread over E with an
// odd stride (distinct within a token); slots `p % 29 == 17` dropped (-1), `p % 31 == 30` out of range (E).
inline std::vector<int32_t> p23w1_prefill_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < topk; ++k) {
            const uint32_t p = m * topk + k;
            int32_t        e = (k == 0u) ? static_cast<int32_t>((m + salt) % 4u)
                                         : static_cast<int32_t>(4u + (m * 37u + k * 29u + salt) % (E - 4u));
            if ((p + salt) % 29u == 17u) e = -1;
            if ((p + salt) % 31u == 30u) e = static_cast<int32_t>(E);
            ids[p] = e;
        }
    }
    return ids;
}

inline std::vector<float> p23w1_wts(size_t n, uint32_t topk, uint32_t salt) {
    std::vector<float> w(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t k = static_cast<uint32_t>(i % topk);
        w[i] = static_cast<float>((0.5 + 0.0625 * double((i + salt) % 7u)) * (1.0 + 0.25 * double(k)) / double(topk));
    }
    return w;
}

// (P23-0)
inline void p23w1_knobs() {
    p23w1_reset_hooks();
    exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(0);
    CHECK(!exl3_w4a8_shared_fuse_dedup_p23_active());
    exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(1);
    CHECK(exl3_w4a8_shared_fuse_dedup_p23_active());
    exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(7); // > 0 = on
    CHECK(exl3_w4a8_shared_fuse_dedup_p23_active());
    exl3_w4a8_set_pf_dense_p23_override_for_test(0);
    CHECK(!exl3_w4a8_pf_dense_p23_active());
    exl3_w4a8_set_pf_dense_p23_override_for_test(1);
    CHECK(exl3_w4a8_pf_dense_p23_active());
    exl3_w4a8_set_pf_moe_p23_override_for_test(0);
    CHECK(!exl3_w4a8_pf_moe_p23_active());
    exl3_w4a8_set_pf_moe_p23_override_for_test(1);
    CHECK(exl3_w4a8_pf_moe_p23_active());
    exl3_w4a8_set_pf_moe_p23_override_for_test(3); // sub-mode (tile-major only) still reports "active"
    CHECK(exl3_w4a8_pf_moe_p23_active());
    p23w1_reset_hooks();
    if (p23w1_env_unset("MAGNETO_EXL3_W4A8_SHARED_FUSE_DEDUP_P23")) CHECK(exl3_w4a8_shared_fuse_dedup_p23_active());
    if (p23w1_env_unset("MAGNETO_EXL3_W4A8_PF_DENSE_P23")) CHECK(!exl3_w4a8_pf_dense_p23_active());
    if (p23w1_env_unset("MAGNETO_EXL3_W4A8_PF_MOE_P23")) CHECK(exl3_w4a8_pf_moe_p23_active());
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kSharedFuseDedupP23) < kExl3W4A8P15KernelCount);
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kMoeOrderP23) < kExl3W4A8P15KernelCount);
    std::printf("  ok   p23w1 knobs (override / getter / env default / counter slots)\n");
}

// (P23-1) + (P23-2) + (P23-3)
inline void p23w1_shared_dedup(Rng& r) {
    void* const        st   = gpu.st->native_handle();
    constexpr uint32_t E = 32u, topk = 8u, K = 2048u, N = 2048u, kMmax = 16u;
    constexpr uint64_t kTailW = 256u;
    size_t d_on = 0u, d_off = 0u, d_rows = 0u, d_contract = 0u, d_graph = 0u, cnt_bad = 0u, hdr_bad = 0u, tail_bad = 0u;
    size_t n_co = 0u, co_miss = 0u, n_nb2 = 0u, n_nb1 = 0u;
    // The P23 co-dispatch is expected on every M = 2..16 call unless the environment re-routes something no test hook overrides.
    const bool env_route_clean = p23w1_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p23w1_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") &&
                                 p23w1_env_unset("MAGNETO_EXL3_W4A8_SK");

    for (const uint32_t I : {512u, 256u}) { // routed Iloc (TP = 1 / TP = 2 shard); the shared expert uses the same width
        const uint32_t Is = I;
        P23w1Moe       mo;
        p23w1_make_moe(r, mo, E, E, K, I, N, 4u, kExl3CodebookMul24);
        P23w1Lin g, u, d;
        p23w1_make_lin(r, g, K, Is, 4u, kExl3CodebookMul24);
        p23w1_make_lin(r, u, K, Is, 4u, kExl3CodebookMul24);
        p23w1_make_lin(r, d, Is, N, 4u, kExl3CodebookMul24);

        const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
        const uint64_t sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, Is, N);
        const uint64_t hdr_b    = 1024u + p23w1_align256(4u * std::max<uint32_t>(E, 2u)) + 8ull * 64u * N;
        DeviceBuffer   ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b); // persistent, zeroed once
        DeviceBuffer   ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);   // persistent, zeroed once
        DeviceBuffer   y_ref = dalloc((uint64_t(kMmax) * N + kTailW) * 4u), y_p = dalloc((uint64_t(kMmax) * N + kTailW) * 4u);
        DeviceBuffer   yb_ref = dalloc((uint64_t(kMmax) * N + kTailW) * 2u), yb_p = dalloc((uint64_t(kMmax) * N + kTailW) * 2u);
        DeviceBuffer   sg_ref = dalloc(256u), sg_p = dalloc(256u);
        DeviceBuffer   d_mid  = dalloc(uint64_t(kMmax) * Is * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
        DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
        const auto     idv = p23w1_decode_ids(kMmax, topk, E, 1u);
        DeviceBuffer   d_ids = dup(idv), d_wts = dup(p23w1_wts(idv.size(), topk, 1u));

        W4SharedFusedArgs sa{};
        sa.gate_w        = g.w;
        sa.up_w          = u.w;
        sa.down_w        = d.w;
        sa.gate_inp_bf16 = d_gi.dev_ptr();
        sa.sg_f32        = sg_p.dev_ptr();
        sa.ws            = ws_s_p.dev_ptr();
        sa.ws_bytes      = sh_ws_b;

        // Pins the PRODUCTION decode routes (`PREQ` unset, `MOE_PREPQ_W16 = 0`): routed `dedup_small` -> `dedup_w13_w10` -> legacy
        // `dedup_w2` + P18 finalize (M = 2..16; `simt_w13_sk` -> `simt_w2` for M = 1); shared `shared_mlp_small` (M <= 4) /
        // `shared_mlp_med_1p` (M = 5..16). `w10` = `DEDUP_W10` mode (1 = production, 2 / 3 = forced 2 / 1 column blocks).
        auto pin = [&](int p23, int p22, int w10) {
            p23w1_reset_hooks();
            exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(p23);
            exl3_w4a8_set_shared_fuse_p22_override_for_test(p22);
            exl3_w4a8_set_atomic_sk_override_for_test(2);
            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
            exl3_w4a8_set_shared_acc_override_for_test(1);
            exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
            exl3_w4a8_set_shared_w13_override_for_test(0);
            exl3_w4a8_set_shared_2k_p20_override_for_test(0);
            exl3_w4a8_moe_set_i64_override_for_test(3); // decode default: `int64`, NO memset (persistent headers)
            exl3_w4a8_moe_set_fin_p18_override_for_test(1);
            exl3_w4a8_moe_set_dedup_override_for_test(16);
            exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
            exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w10_override_for_test(w10);
            exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
            exl3_w4a8_moe_set_dedup_opt2_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w12_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(0);
            exl3_w4a8_moe_set_w13_256t_p20_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(0);
            exl3_w4a8_moe_set_dedup_cnt1_override_for_test(1);
            exl3_w4a8_set_dedup_tile4_override_for_test(1);
        };
        auto poison_ref = [&]() {
            CHECK_OK(gpu.st->memset_async(y_ref.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
            CHECK_OK(gpu.st->memset_async(yb_ref.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 2u));
            CHECK_OK(gpu.st->memset_async(sg_ref.view(), 0xA5, 256u));
        };
        auto poison_p = [&]() {
            CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
            CHECK_OK(gpu.st->memset_async(yb_p.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 2u));
            CHECK_OK(gpu.st->memset_async(sg_p.view(), 0xA5, 256u));
        };
        const auto off_b = [&](const DeviceBuffer& b, uint64_t bytes) -> const void* {
            return static_cast<const uint8_t*>(b.dev_ptr()) + bytes;
        };
        // Pre-P22 reference: routed MoE + `launch_exl3_w4a8_shared_mlp_acc` (returns whether the standalone shared launch took its fused path).
        auto ref = [&](uint32_t M, bool tp1, uint32_t row0) -> bool {
            const void* xp = off_b(d_x, uint64_t(row0) * K * 2u);
            launch_exl3_w4a8_moe_forward(st, xp, off_b(d_ids, uint64_t(row0) * topk * 4u), off_b(d_wts, uint64_t(row0) * topk * 4u),
                                         mo.gv, mo.uv, mo.dv, y_ref.dev_ptr(), ws_m_ref.dev_ptr(), M, topk, true, 4u);
            return launch_exl3_w4a8_shared_mlp_acc(st, xp, g.w, u.w, d.w, d_gi.dev_ptr(), d_mid.dev_ptr(), sg_ref.dev_ptr(),
                                                   y_ref.dev_ptr(), d_dnv.dev_ptr(), ws_s_ref.dev_ptr(), M, 4u, true,
                                                   tp1 ? yb_ref.dev_ptr() : nullptr);
        };
        // The `Qwen4Graph` caller pattern: [router-dedup fusion: `dedup_tables_p22` + `dedup_precomputed = true` when `pre`] `moe_p22`
        // with the shared args, then the standalone shared MLP iff `*done == false`.
        auto run_p = [&](uint32_t M, bool tp1, uint32_t row0, bool* done, bool pre) {
            W4SharedFusedArgs a   = sa;
            a.y_out_bf16          = tp1 ? yb_p.dev_ptr() : nullptr;
            const void* xp        = off_b(d_x, uint64_t(row0) * K * 2u);
            const void* idp       = off_b(d_ids, uint64_t(row0) * topk * 4u);
            if (pre) (void)launch_exl3_w4a8_moe_dedup_tables_p22(st, idp, ws_m_p.dev_ptr(), M, topk, mo.gv, mo.uv, mo.dv);
            launch_exl3_w4a8_moe_p22(st, xp, idp, off_b(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv, y_p.dev_ptr(),
                                     ws_m_p.dev_ptr(), M, topk, true, 4u, nullptr, 0u, pre, &a, done);
            if (!*done) {
                launch_exl3_w4a8_shared_mlp_acc(st, xp, a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), sg_p.dev_ptr(),
                                                y_p.dev_ptr(), d_dnv.dev_ptr(), ws_s_p.dev_ptr(), M, 4u, true, a.y_out_bf16);
            }
        };
        // Bitwise comparison of the live outputs (`y` F32 [M, N], `y_bf16` [M, N] when tp1, `sg` [M]) + tails / headers.
        auto cmp = [&](uint32_t M, bool tp1) -> size_t {
            size_t dd = p23w1_diff(p23w1_bits(y_p, size_t(M) * N, true), p23w1_bits(y_ref, size_t(M) * N, true));
            if (tp1) dd += p23w1_diff(p23w1_bits(yb_p, size_t(M) * N, false), p23w1_bits(yb_ref, size_t(M) * N, false));
            dd += p23w1_diff(dl<uint32_t>(sg_p.view(), M), dl<uint32_t>(sg_ref.view(), M));
            tail_bad += p23w1_canary_bad(y_p, uint64_t(M) * N * 4u, kTailW * 4u, 0xA5u);
            tail_bad += p23w1_canary_bad(yb_p, uint64_t(M) * N * 2u, kTailW * 2u, 0xA5u);
            hdr_bad += p23w1_canary_bad(ws_m_p, 0u, hdr_b, 0u);
            hdr_bad += p23w1_canary_bad(ws_s_p, 0u, 1024u, 0u);
            return dd;
        };

        // (P23-1) knob 1 vs knob 0, both == the pre-P22 pair; non-vacuity via `*done` + counters.
        for (const uint32_t M : {2u, 4u, 8u, 12u, 16u}) {
            const uint32_t P   = M * topk;
            const bool     nb2 = static_cast<uint64_t>(P) * (((I >> 7) + 1u) >> 1) >= 80u; // `w4_dedup_w10_nbcols` production rule
            for (const bool tp1 : {true, false}) {
                pin(1, 1, 1);
                poison_ref();
                const bool ref_fused = ref(M, tp1, 0u);

                // knob 0: the standalone shared launch must run (P22 cannot co-dispatch on the PREQ = 0 route either).
                pin(0, 1, 1);
                poison_p();
                bool           done0 = true; // reset to false by the launcher
                const uint64_t a0    = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23);
                const uint64_t b0    = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                run_p(M, tp1, 0u, &done0, false);
                const size_t dd0 = cmp(M, tp1);
                if (done0 || p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23) != a0 || p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) != b0) {
                    ++cnt_bad;
                }
                d_off += dd0 + (ref_fused ? 0u : 1u);

                // knob 1: ONE co-dispatched launch, with the in-launch bucketing (`pre` false) and on top of the router-dedup
                // precomputed tables (`pre` true: `dedup_tables_p22` + `dedup_precomputed`, the production decode call).
                for (const bool pre : {false, true}) {
                    pin(1, 1, 1);
                    poison_p();
                    bool           done1 = false;
                    const uint64_t a1    = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23);
                    const uint64_t b1    = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                    run_p(M, tp1, 0u, &done1, pre);
                    const size_t   dd1 = cmp(M, tp1);
                    const uint64_t da  = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23) - a1;
                    const uint64_t db  = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) - b1;
                    if (da != (done1 ? 1u : 0u) || db != (done1 ? 1u : 0u)) ++cnt_bad;
                    const bool miss = env_route_clean && !done1;
                    if (dd0 != 0u || dd1 != 0u || !ref_fused || miss) {
                        std::fprintf(stderr, "  FAIL p23w1 shared I=%u M=%u tp1=%d pre=%d diff_off=%zu diff_on=%zu done=%d ref_fused=%d\n",
                                     I, M, tp1 ? 1 : 0, pre ? 1 : 0, dd0, dd1, done1 ? 1 : 0, ref_fused ? 1 : 0);
                    }
                    d_on += dd1;
                    co_miss += miss ? 1u : 0u;
                    n_co += done1 ? 1u : 0u;
                    if (done1) (nb2 ? n_nb2 : n_nb1) += 1u;
                }

                // rows_exact (TP = 2 F32, completed outputs, knob 1; the last run above): row m of this M == the M = 1 call on row m.
                if (tp1 || (M != 4u && M != 12u)) continue;
                const auto full = p23w1_bits(y_p, size_t(M) * N, true);
                for (uint32_t m = 0u; m < M; ++m) {
                    bool dn = false;
                    run_p(1u, false, m, &dn, false);
                    const auto row = p23w1_bits(y_p, N, true);
                    d_rows += p23w1_diff(row, std::vector<uint32_t>(full.begin() + static_cast<ptrdiff_t>(size_t(m) * N),
                                                                    full.begin() + static_cast<ptrdiff_t>(size_t(m + 1u) * N)));
                }
            }
        }

        // (P23-2) contract, TP = 1.
        {
            struct Ct {
                const char* name;
                uint32_t    M;
                int         p22, w10, prepq, w12, cnt1;
                bool        co_p23, co_any; // expected: P23 counter + 1 / `*done`
            };
            const Ct cts[] = {
                {"p22-off", 8u, 0, 1, 0, 0, 1, false, false},
                {"preq-route", 8u, 1, 1, 1, 0, 1, false, true}, // the P22 co-dispatch (`dedup_w13_preq`) takes it
                {"w12-route", 8u, 1, 1, 0, 1, 1, false, false},
                {"cnt1-off", 8u, 1, 1, 0, 0, 0, true, true},
                {"w10-nb2", 8u, 1, 2, 0, 0, 1, true, true},
                {"w10-nb1", 8u, 1, 3, 0, 0, 1, true, true},
                {"w10-nb2-small", 4u, 1, 2, 0, 0, 1, true, true}, // `<kNbCols = 2, shared_mlp_small>` (never chosen by the production rule)
                {"w10-nb1-med", 16u, 1, 3, 0, 0, 1, true, true},  // `<kNbCols = 1, shared_mlp_med_1p>` at the largest M
            };
            for (const Ct& ct : cts) {
                const uint32_t M = ct.M;
                pin(1, ct.p22, ct.w10);
                exl3_w4a8_set_moe_prepq_w16_override_for_test(ct.prepq);
                exl3_w4a8_moe_set_dedup_w12_override_for_test(ct.w12);
                exl3_w4a8_moe_set_dedup_cnt1_override_for_test(ct.cnt1);
                poison_ref();
                ref(M, true, 0u);
                poison_p();
                bool           done = true;
                const uint64_t a    = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23);
                run_p(M, true, 0u, &done, false);
                const size_t   dd   = cmp(M, true);
                const uint64_t da   = p23w1_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23) - a;
                const bool     bad  = dd != 0u || (env_route_clean && (done != ct.co_any || da != (ct.co_p23 ? 1u : 0u))) ||
                                 (!ct.co_p23 && da != 0u);
                if (bad) {
                    std::fprintf(stderr, "  FAIL p23w1 contract I=%u M=%u %s diff=%zu done=%d p23_delta=%llu\n", I, M, ct.name, dd,
                                 done ? 1 : 0, static_cast<unsigned long long>(da));
                }
                d_contract += dd + (bad ? 1u : 0u);
            }
        }

        // (P23-3) HipGraph: moe_p22 (P23 co-dispatched) captured once, 6 replays with mutated inputs, no memset in between.
        {
            constexpr uint32_t kM = 8u;
            pin(1, 1, 1);
            W4SharedFusedArgs a = sa;
            a.y_out_bf16        = yb_p.dev_ptr();
            bool                          done_cap = false;
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            // the production decode sequence: router-dedup tables (`dedup_small`) + `moe_p22(dedup_precomputed = true, shared)`
            (void)launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), ws_m_p.dev_ptr(), kM, topk, mo.gv, mo.uv, mo.dv);
            launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y_p.dev_ptr(),
                                     ws_m_p.dev_ptr(), kM, topk, true, 4u, nullptr, 0u, true, &a, &done_cap);
            if (!done_cap) {
                launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(),
                                                sg_p.dev_ptr(), y_p.dev_ptr(), d_dnv.dev_ptr(), ws_s_p.dev_ptr(), kM, 4u, true,
                                                a.y_out_bf16);
            }
            CHECK_OK(gpu.st->end_capture(&exec));
            if (env_route_clean) CHECK(done_cap);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 6u; ++rep) {
                    const auto nx   = rand_bf16(r, size_t(kM) * K, 0.85);
                    const auto nids = p23w1_decode_ids(kM, topk, E, 5u + rep);
                    const auto nwts = p23w1_wts(nids.size(), topk, 2u + rep);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    poison_p();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    poison_ref();
                    ref(kM, true, 0u);
                    const size_t dd = cmp(kM, true);
                    if (dd != 0u && (rep == 1u || rep == 6u)) std::fprintf(stderr, "  FAIL p23w1 graph replay %u diff=%zu\n", rep, dd);
                    d_graph += dd;
                }
            }
        }
        p23w1_reset_hooks();
        std::printf("  ok?  p23w1 shared/dedup I=%u\n", I);
    }
    CHECK(d_on == 0u);
    CHECK(d_off == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_contract == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(hdr_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(co_miss == 0u);
    if (env_route_clean) {
        CHECK(n_co == 40u); // 2 I x 5 M x 2 TP x 2 (`dedup_precomputed` false / true): every call co-dispatched
        CHECK(n_nb1 > 0u && n_nb2 > 0u); // both W10 column-block variants reached
    }
    std::printf("  ok   p23w1 shared/dedup diff_on=%zu diff_off=%zu rows_exact_diff=%zu contract_diff=%zu graph_diff=%zu counter_mismatch=%zu "
                "hdr_nonzero=%zu tail_bad=%zu co_dispatched=%zu (nb1=%zu nb2=%zu) co_expectation_miss=%zu\n",
                d_on, d_off, d_rows, d_contract, d_graph, cnt_bad, hdr_bad, tail_bad, n_co, n_nb1, n_nb2, co_miss);
}

// (P23-4) PF_DENSE_P23 + prefill dense route equivalence.
inline void p23w1_prefill_dense(Rng& r) {
    void* const        st   = gpu.st->native_handle();
    constexpr uint32_t K = 2048u, kMmax = 4096u;
    constexpr uint64_t kTailW = 1024u;
    size_t             d_total = 0u, cnt_bad = 0u, tail_bad = 0u, nonfinite = 0u, n_cases = 0u;
    for (const uint32_t N : {2048u, 512u}) {
        P23w1Lin w;
        p23w1_make_lin(r, w, K, N, 4u, kExl3CodebookMul24);
        DeviceBuffer   d_x  = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
        DeviceBuffer   d_ws = dalloc(exl3_w4a8_dense_ws_bytes(kMmax, K, N));
        const uint64_t rs_b = uint64_t(K) * N; // every column decoded in one chunk
        DeviceBuffer   d_rs = dalloc(rs_b, false);
        DeviceBuffer   d_y  = dalloc((uint64_t(kMmax) * N + kTailW) * 4u);
        // arm 0 = trellis `dense_gemm` (recon off), 1 = `dense_i8_gemm_p19` (PF_DENSE_P23 = 0), 2 = `_p20`, 3 = `_p21`, 4 = `_w16` (PF_P19 off),
        // 5 = `PF_DENSE_P23 = 1` (`dense_i8_gemm_p23` for M >= 1024, `_p19` below). Every arm except 5 pins PF_DENSE_P23 = 0.
        auto pin = [&](int arm) {
            p23w1_reset_hooks();
            exl3_w4a8_set_recon_i8_w16_override_for_test(arm == 0 ? 0 : 1);
            exl3_w4a8_set_recon_i8_min_m_override_for_test(64);
            exl3_w4a8_set_dense_pf_p19_override_for_test(arm == 4 ? 0 : 1);
            exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(arm == 2 ? 1 : 0);
            exl3_w4a8_set_dense_occ_p21_override_for_test(arm == 3 ? 1 : 0);
            exl3_w4a8_set_pf_dense_p23_override_for_test(arm == 5 ? 1 : 0);
        };
        // 1064 / 1500: partial BM = 256 tiles (`rows < 256`, zero-filled activation rows, idle M-waves, early epilogue strip exit).
        for (const uint32_t M : {64u, 256u, 1024u, 1064u, 1500u, 4096u}) {
            // `w4_pf_dense_p23_shape_ok`: M >= 1024 and >= 64 BM = 256 workgroups over the (single) reconstruct chunk.
            const bool p23_m = M >= 1024u && uint64_t(N / 128u) * ((M + 255u) / 256u) >= 64u;
            for (const bool f32 : {true, false}) {
                std::vector<uint32_t> y0;
                for (int arm = 0; arm < 6; ++arm) {
                    pin(arm);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
                    const uint64_t rc0 = exl3_w4a8_recon_i8_w16_launches_for_test();
                    const uint64_t g19 = p23w1_cnt(Exl3W4A8P15Kernel::kDenseI8GemmP19);
                    const uint64_t g20 = p23w1_cnt(Exl3W4A8P15Kernel::kDensePfLdsBP20);
                    const uint64_t g21 = p23w1_cnt(Exl3W4A8P15Kernel::kDenseOccP21);
                    const uint64_t g23 = p23w1_cnt(Exl3W4A8P15Kernel::kPfDenseP23);
                    launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, M, f32, 4u,
                                                 false);
                    auto y = p23w1_bits(d_y, size_t(M) * N, f32);
                    tail_bad += p23w1_canary_bad(d_y, uint64_t(M) * N * (f32 ? 4u : 2u), kTailW * 4u, 0xA5u);
                    const bool rc  = exl3_w4a8_recon_i8_w16_launches_for_test() != rc0;
                    const bool c19 = p23w1_cnt(Exl3W4A8P15Kernel::kDenseI8GemmP19) != g19;
                    const bool c20 = p23w1_cnt(Exl3W4A8P15Kernel::kDensePfLdsBP20) != g20;
                    const bool c21 = p23w1_cnt(Exl3W4A8P15Kernel::kDenseOccP21) != g21;
                    const bool c23 = p23w1_cnt(Exl3W4A8P15Kernel::kPfDenseP23) != g23;
                    // PF_DENSE_P23 = 1: the P23 counter moves exactly for M >= 1024 (and the P19 coverage counter always); = 0: never.
                    const bool route_ok = (arm == 0) ? (!rc && !c23)
                                        : (arm == 1) ? (rc && c19 && !c20 && !c21 && !c23)
                                        : (arm == 2) ? (rc && c20 && !c23)
                                        : (arm == 3) ? (rc && c21 && !c23)
                                        : (arm == 4) ? (rc && !c19 && !c23)
                                                     : (rc && c19 && !c20 && !c21 && c23 == p23_m);
                    if (!route_ok) {
                        std::fprintf(stderr, "  FAIL p23w1 dense route N=%u M=%u f32=%d arm=%d recon=%d p19=%d p20=%d p21=%d p23=%d\n", N,
                                     M, f32 ? 1 : 0, arm, rc ? 1 : 0, c19 ? 1 : 0, c20 ? 1 : 0, c21 ? 1 : 0, c23 ? 1 : 0);
                        ++cnt_bad;
                    }
                    if (arm == 0) {
                        if (f32) {
                            for (uint32_t b : y) nonfinite += std::isfinite(bits_f32(b)) ? 0u : 1u;
                        }
                        y0 = std::move(y);
                        continue;
                    }
                    const size_t d = p23w1_diff(y, y0);
                    if (d != 0u) std::fprintf(stderr, "  FAIL p23w1 dense N=%u M=%u f32=%d arm=%d diff=%zu\n", N, M, f32 ? 1 : 0, arm, d);
                    d_total += d;
                    ++n_cases;
                }
            }
        }
        p23w1_reset_hooks();
    }
    CHECK(d_total == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfinite == 0u);
    std::printf("  ok   p23w1 prefill dense routes (trellis == p19 == p20 == p21 == w16 == PF_DENSE_P23) diff=%zu route_mismatch=%zu tail_bad=%zu "
                "nonfinite=%zu cases=%zu\n",
                d_total, cnt_bad, tail_bad, nonfinite, n_cases);
}

// (P23-5) prefill MoE route equivalence (E = 256).
inline void p23w1_prefill_moe(Rng& r) {
    void* const        st   = gpu.st->native_handle();
    constexpr uint32_t E = 256u, topk = 8u, K = 2048u, I = 256u, N = 2048u, kMmax = 4096u; // I / 128 = 2: w13 tile-major really reorders
    constexpr uint64_t kTailW = 1024u;
    P23w1Moe           mo;
    p23w1_make_moe(r, mo, E, 16u, K, I, N, 4u, kExl3CodebookMul24);
    DeviceBuffer   d_ws = dalloc(exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N));
    const uint64_t rs_b = exl3_w4a8_moe_recon_p22_scratch_bytes(K, I, N, 8u);
    DeviceBuffer   d_rs = dalloc(rs_b, false);
    DeviceBuffer   d_y  = dalloc((uint64_t(kMmax) * N + kTailW) * 4u);
    DeviceBuffer   d_x  = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
    const auto     idv  = p23w1_prefill_ids(kMmax, topk, E, 1u);
    DeviceBuffer   d_ids = dup(idv), d_wts = dup(p23w1_wts(idv.size(), topk, 1u));
    DeviceBuffer   d_sh  = dalloc(uint64_t(kMmax) * N * 4u);                  // shared-expert F32 `[M, N]` (filled below)
    DeviceBuffer   d_sg  = dalloc(uint64_t(kMmax) * 4u);
    DeviceBuffer   d_yb  = dalloc((uint64_t(kMmax) * N + kTailW) * 2u);       // fused-combine BF16 output
    {
        std::vector<float> shv(size_t(kMmax) * N), sgv(kMmax);
        for (size_t i = 0u; i < shv.size(); ++i) shv[i] = static_cast<float>(r.gauss() * 0.3);
        for (size_t i = 0u; i < sgv.size(); ++i) sgv[i] = static_cast<float>(0.1 + 0.8 * r.uni());
        upload_bytes(d_sh.view(), shv.data(), shv.size() * 4u);
        upload_bytes(d_sg.view(), sgv.data(), sgv.size() * 4u);
    }
    size_t   d_total = 0u, tail_bad = 0u, nonfinite = 0u, close_bad = 0u, n_cases = 0u, cnt_bad = 0u, d_fused = 0u;
    double   worst_rel = 0.0;
    uint64_t n_recon = 0u;
    // arm 0 = default with PF_MOE_P23 = 0 (the pre-P23 baseline), 1 = `bm64_w14`, 2 = `bm256_p20`, 3 = `moe_recon_p22`, 4 = exact `int64` fixed
    // point (closeness reference), 5 = PF_MOE_P23 = 1 (wave-per-pair rot_quant + tile-major w13 / w2 + hoisted combine), 6 = PF_MOE_P23 = 1 +
    // `moe_recon_p22` (tile-major cold tiles next to the hot recon GEMMs), 7 / 8 / 9 = PF_MOE_P23 sub-modes 2 / 3 / 4 (rot_quant only /
    // tile-major only / combine only). Arms 0..4 pin PF_MOE_P23 = 0.
    auto mode_of = [](int arm) -> int { return (arm == 5 || arm == 6) ? 1 : ((arm >= 7) ? (arm - 5) : 0); };
    auto pin     = [&](int arm) {
        p23w1_reset_hooks();
        exl3_w4a8_moe_set_noatomic_override_for_test(1);
        exl3_w4a8_moe_set_i64_override_for_test(arm == 4 ? 1 : 3);
        exl3_w4a8_moe_set_bm64_w14_override_for_test(arm == 1 ? 1 : 0);
        exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(arm == 2 ? 1 : 0);
        exl3_w4a8_moe_set_recon_p22_override_for_test((arm == 3 || arm == 6) ? 1 : 0);
        exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(64);
        exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(64);
        exl3_w4a8_set_pf_moe_p23_override_for_test(mode_of(arm));
    };
    const Exl3W4A8P15Kernel kc[4] = {Exl3W4A8P15Kernel::kPfMoeP23, Exl3W4A8P15Kernel::kRotQP23, Exl3W4A8P15Kernel::kMoeOrderP23,
                                     Exl3W4A8P15Kernel::kCombineP23};
    // Default-route knobs the P23 sub-routes sit on (no test hook pinned here): exact counter expectations only when none is set in the env.
    bool env_clean = true;
    for (const char* nm : {"MAGNETO_EXL3_W4A8_MOE_8W", "MAGNETO_EXL3_W4A8_MOE_BK32", "MAGNETO_EXL3_W4A8_W13_W9", "MAGNETO_EXL3_W4A8_PREFILL_W8",
                           "MAGNETO_EXL3_W4A8_MOE_PF_P19", "MAGNETO_EXL3_W4A8_ROTQ_OPT", "MAGNETO_EXL3_W4A8_ROTQ_W10", "MAGNETO_EXL3_W4A8_ROTQ_W12",
                           "MAGNETO_EXL3_W4A8_ROTQ_TOK_P21", "MAGNETO_EXL3_W4A8_COMBINE_W12", "MAGNETO_EXL3_MOE_BM128_MIN_M"}) {
        env_clean = env_clean && p23w1_env_unset(nm);
    }
    for (const uint32_t M : {64u, 256u, 1024u, 4096u}) {
        // Expected P23 counter deltas per mode: rot_quant whenever enabled (K == 2048, `mul24`), tile-major only on the BM = 128 route
        // (default threshold M >= 1024), combine only on the non-atomic route (M > 64; M = 64 is the `int64` route); `kPfMoeP23` iff any.
        auto want_of = [&](int mode, uint64_t (&w)[4]) {
            const bool rq  = mode == 1 || mode == 2;
            const bool ord = (mode == 1 || mode == 3) && M >= 1024u;
            const bool cmb = (mode == 1 || mode == 4) && M > 64u;
            w[0]           = (rq || ord || cmb) ? 1u : 0u;
            w[1]           = rq ? 1u : 0u;
            w[2]           = ord ? 1u : 0u;
            w[3]           = cmb ? 1u : 0u;
        };
        std::vector<uint32_t> y0;
        for (int arm = 0; arm < 10; ++arm) {
            uint64_t want_on[4];
            want_of(mode_of(arm), want_on);
            pin(arm);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
            const uint64_t rc0 = p23w1_cnt(Exl3W4A8P15Kernel::kMoeReconP22);
            uint64_t       c0[4];
            for (uint32_t i = 0u; i < 4u; ++i) c0[i] = p23w1_cnt(kc[i]);
            if (arm == 3 || arm == 6) {
                launch_exl3_w4a8_moe_recon_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                               d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, M, topk, true, 4u);
            } else {
                launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                             d_ws.dev_ptr(), M, topk, true, 4u);
            }
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint64_t d = p23w1_cnt(kc[i]) - c0[i];
                // knob 0: never any P23 counter; knob 1: the exact expectation (when no env knob re-routes the default kernels).
                const bool bad = (mode_of(arm) == 0) ? (d != 0u) : (env_clean && d != want_on[i]);
                if (bad) {
                    std::fprintf(stderr, "  FAIL p23w1 moe counters M=%u arm=%d counter=%u delta=%llu\n", M, arm, i,
                                 static_cast<unsigned long long>(d));
                    ++cnt_bad;
                }
            }
            n_recon += p23w1_cnt(Exl3W4A8P15Kernel::kMoeReconP22) - rc0;
            auto y = p23w1_bits(d_y, size_t(M) * N, true);
            tail_bad += p23w1_canary_bad(d_y, uint64_t(M) * N * 4u, kTailW * 4u, 0xA5u);
            for (uint32_t b : y) nonfinite += std::isfinite(bits_f32(b)) ? 0u : 1u;
            if (arm == 0) {
                y0 = std::move(y);
                continue;
            }
            if (arm == 4) { // default (BF16 `ypair` route for M > 64) vs exact fixed point: documented rel-L2 < 1e-2
                double num = 0.0, den = 0.0;
                for (size_t i = 0u; i < y.size() && i < y0.size(); ++i) {
                    const double a = bits_f32(y0[i]), b = bits_f32(y[i]);
                    num += (a - b) * (a - b);
                    den += b * b;
                }
                const double rel = (den > 0.0) ? std::sqrt(num / den) : 0.0;
                worst_rel        = std::max(worst_rel, rel);
                if (!(rel <= 1e-2)) {
                    std::fprintf(stderr, "  FAIL p23w1 moe M=%u default vs int64 rel_l2=%.3e\n", M, rel);
                    ++close_bad;
                }
                continue;
            }
            const size_t d = p23w1_diff(y, y0);
            if (d != 0u) std::fprintf(stderr, "  FAIL p23w1 moe M=%u arm=%d diff=%zu\n", M, arm, d);
            d_total += d;
            ++n_cases;
        }

        // Fused combine (`launch_exl3_w4a8_moe_forward_fused`, F32 shared, BF16 `y = bf16(routed + sg * shared)`): PF_MOE_P23 1 vs 0 bitwise
        // on the BF16 output AND the F32 routed fallback buffer (M = 64 is not the non-atomic route: the fallback path runs on both sides).
        std::vector<uint32_t> fb[2], fy[2];
        bool                  fused[2] = {false, false};
        for (int on = 0; on < 2; ++on) {
            pin(on != 0 ? 5 : 0);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
            CHECK_OK(gpu.st->memset_async(d_yb.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 2u));
            const uint64_t cf0 = p23w1_cnt(Exl3W4A8P15Kernel::kMoeCombineFused);
            const uint64_t cc0 = p23w1_cnt(Exl3W4A8P15Kernel::kCombineP23);
            fused[on] = launch_exl3_w4a8_moe_forward_fused(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv,
                                                           d_sh.dev_ptr(), d_sg.dev_ptr(), /*shared_is_bf16=*/false, d_yb.dev_ptr(),
                                                           /*out_is_f32=*/false, d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, 4u);
            fb[on]             = p23w1_bits(d_yb, size_t(M) * N, false);
            fy[on]             = p23w1_bits(d_y, size_t(M) * N, true);
            const uint64_t dcf = p23w1_cnt(Exl3W4A8P15Kernel::kMoeCombineFused) - cf0;
            const uint64_t dcc = p23w1_cnt(Exl3W4A8P15Kernel::kCombineP23) - cc0;
            if (dcf != (fused[on] ? 1u : 0u) || (on == 0 && dcc != 0u) || (on != 0 && env_clean && dcc != (fused[on] ? 1u : 0u))) {
                ++cnt_bad;
            }
        }
        const size_t dfz = p23w1_diff(fb[1], fb[0]) + p23w1_diff(fy[1], fy[0]) + ((fused[0] == fused[1]) ? 0u : 1u) +
                           ((!env_clean || fused[1] == (M > 64u)) ? 0u : 1u);
        if (dfz != 0u) std::fprintf(stderr, "  FAIL p23w1 moe fused combine M=%u diff=%zu fused=%d/%d\n", M, dfz, fused[0] ? 1 : 0,
                                    fused[1] ? 1 : 0);
        d_fused += dfz;
    }
    p23w1_reset_hooks();
    CHECK(d_total == 0u);
    CHECK(d_fused == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfinite == 0u);
    CHECK(close_bad == 0u);
    CHECK(n_recon > 0u);
    std::printf("  ok   p23w1 prefill moe routes (baseline == bm64_w14 == bm256_p20 == recon_p22 == PF_MOE_P23 [+ recon]) diff=%zu "
                "fused_combine_diff=%zu counter_mismatch=%zu tail_bad=%zu nonfinite=%zu rel_l2_vs_int64=%.3e recon_forwards=%llu "
                "cases=%zu\n",
                d_total, d_fused, cnt_bad, tail_bad, nonfinite, worst_rel, static_cast<unsigned long long>(n_recon), n_cases);
}

[[maybe_unused]] void p23w1_exl3_test() {
    std::printf("[p23-w1] EXL3 W4A8: shared co-dispatch on the PREQ = 0 dedup route (0-bit-diff) + prefill route equivalence...\n");
    Rng                  r(23001);
    const P23w1HookGuard hook_guard{};
    p23w1_knobs();
    p23w1_shared_dedup(r);
    p23w1_prefill_dense(r);
    p23w1_prefill_moe(r);
    p23w1_reset_hooks();
    std::printf("[p23-w1] done\n");
}
