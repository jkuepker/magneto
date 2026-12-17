// models/qwen4/tests/test_p22_w1_exl3_moe.inc — Phase 22 [P22-W1] EXL3 W4A8 routed MoE: reconstruct-once hot experts
// (`MAGNETO_EXL3_W4A8_MOE_RECON_P22`), shared-expert hand-off (`MAGNETO_EXL3_W4A8_SHARED_FUSE_P22`) and `dedup_precomputed` (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here); then call `p22w1_exl3_moe_test();` from `main()` (after
// `test_p21_w2_exl3_gpu();`, i.e. with every earlier override back at -1). Every symbol is prefixed `p22w1_`:
//
//   void p22w1_exl3_moe_test();
//
//   (P22-0) Knobs: override / getter round trips for RECON, RECON min M / min tokens (incl. clamps), SHARED_FUSE; env defaults when unset.
//   (P22-1) `launch_exl3_w4a8_moe_recon_p22` RECON 1 vs 0, BITWISE (F32 + BF16 `y` words), skewed prefill routing (hot experts spanning
//           2..8 BM = 128 tiles next to cold experts below the threshold, dropped (-1) and out-of-range (E) ids):
//           * E = 32, topk = 4, K = 512, I = 256, N = 512, `mul24` (4, 4, 4): M = 512 and 2048, cold routes BM = 64 legacy (M < 1024),
//             `bm64_w14` (M >= 1024), `bm128_8w` (BM128 min 256 + BM64_W14 0), `bm256_p20` (+ PF_MULTI_M_P20 1), the `int64` mode (I64 = 1),
//             and the `int32` + replay mode (I64 = 0: recon must NOT engage, counter + 0);
//           * (4, 5, 6) bits, the production geometry (E = 16, topk = 8, K = 2048, I = 512, N = 2048, min tokens 256, min M 512), and `mul1`
//             (fallback, counter + 0);
//           * scratch sizes: all experts in one batch, 2 experts per batch (multi-batch overflow), exactly 1, 1 byte short (fallback),
//             nullptr (fallback), misaligned (fallback); counters `kMoeReconP22` / `kMoeReconW13P22` / `kMoeReconW2P22` == the documented
//             batch formula; guard canaries around `recon_scratch` and past the end of `y` stay intact.
//   (P22-2) HipGraph: the recon forward captured once (M = 512, no memset needed for the default `ypair` route), replayed 10x with mutated
//           activations / ids (the HOT SET changes every replay) / weights in the same buffers == the eager RECON 0 forward; `counts[]` zero
//           after every replay; scratch guards intact.
//   (P22-3) `SHARED_FUSE_P22` single-grid co-dispatch (`launch_exl3_w4a8_moe_p22` + `W4SharedFusedArgs`; E = 16, topk = 8, K = 2048,
//           I = 512, N = 2048, every k_bits 4; shared I = 512 and 256 (TP = 2); `mul24` (co-dispatched) and `mul1` (never co-dispatched)),
//           with the decode default routes pinned (dedup_prep_w14 -> dedup_w13_preq -> dedup_w2 + P18 finalize; simt_w13_sk -> simt_w2 +
//           P18 finalize; shared_mlp_small / shared_mlp_med_1p): M = 1, 2, 4, 5, 8, 16, TP = 1 (BF16 `bf16(r + sg * s)`, `y` keeps `r`)
//           and TP = 2 (F32 in place). The P22 side is the caller pattern (`moe_p22`, then the standalone `launch_exl3_w4a8_shared_mlp_acc`
//           only if `*out_shared_done == false`) and must equal the pre-P22 `launch_exl3_w4a8_moe_forward` + `launch_exl3_w4a8_shared_mlp_acc`
//           pair BITWISE (`y`, `y_bf16`, `sg`); `*out_shared_done` MUST be true for every `mul24` M = 2..16 call (co-dispatch really ran;
//           M = 1 reported) and false for `mul1`; `kSharedFuseP22` + 1 exactly when true; `rows_exact`: row r of every M == the M = 1 call
//           on row r; contract: knob 0 / `shared == nullptr` / `out_is_f32 == false` / shared I = 640 (> 512) / too-small `ws_bytes` ->
//           `*out_shared_done == false` and NOTHING shared written (canaries), routed output still bitwise; `out_shared_done == nullptr`
//           accepted; guard canaries past `y` / `y_bf16`; persistent headers (MoE `done | counts | acc_i64`, shared `done[]`) all-zero after
//           every call (self-resetting tickets / Split-K counters, no memset).
//   (P22-4) `dedup_precomputed = true` after `launch_exl3_w4a8_moe_dedup_tables_p22` (= `dedup_small`, simulating the router fusion) ==
//           the normal call bitwise, with and without the shared expert (co-dispatch on top of the precomputed tables on the default route),
//           M = 1 (tile 0: flag ignored), 2, 4, 5, 8, 9, 16 under the default (`dedup_prep_w14` -> plain `dedup_preq`), PREQ = 1 (WMMA preq,
//           16-row tiles), DEDUP_FUSED = 1 and MOE_PREPQ_W16 = 0 (legacy `dedup_small`) routes; returned tile ==
//           `exl3_w4a8_moe_dedup_tile_p22`; `kDedupPrecompP22` + 1 exactly when tile != 0.
//   (P22-5) HipGraph decode: `dedup_tables_p22` + `moe_p22(dedup_precomputed, shared TP = 1)` (co-dispatched) captured once (M = 8),
//           replayed 10x with mutated x / ids / weights == the eager pre-P22 pair; headers zero after every replay (no memset in between).
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p22w1_reset_hooks() {
    exl3_w4a8_moe_set_recon_p22_override_for_test(-1);
    exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(-1);
    exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_p22_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_fused_override_for_test(-1);
    exl3_w4a8_set_shared_acc_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_1pass_override_for_test(-1);
    exl3_w4a8_set_shared_w13_override_for_test(-1);
    exl3_w4a8_set_shared_2k_p20_override_for_test(-1);
    exl3_w4a8_moe_set_fin_p18_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_opt2_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w12_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
}

struct P22w1HookGuard {
    ~P22w1HookGuard() { p22w1_reset_hooks(); }
};

inline bool p22w1_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

inline uint64_t p22w1_cnt(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p22w1_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p22w1_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// Number of bytes in `[off, off + bytes)` of `buf` that differ from `pattern`.
inline size_t p22w1_canary_bad(const DeviceBuffer& buf, uint64_t off, uint64_t bytes, uint8_t pattern) {
    sync();
    const auto v = dl<uint8_t>(buf.view(off, bytes), static_cast<size_t>(bytes));
    size_t     n = 0u;
    for (uint8_t b : v) n += (b != pattern) ? 1u : 0u;
    return n;
}

inline size_t p22w1_nonzero_bytes(const DeviceBuffer& buf, uint64_t off, uint64_t bytes) { return p22w1_canary_bad(buf, off, bytes, 0u); }

inline uint64_t p22w1_align256(uint64_t v) { return (v + 255u) & ~uint64_t(255u); }

struct P22w1Moe {
    DeviceBuffer     d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView gv{}, uv{}, dv{};
};

inline void p22w1_make_moe(Rng& rng, P22w1Moe& mo, uint32_t E, uint32_t K, uint32_t I, uint32_t N, uint32_t kbg, uint32_t kbu,
                           uint32_t kbd, uint8_t cb) {
    const size_t          e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbg);
    const size_t          e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbu);
    const size_t          e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kbd);
    std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_u), tdv(E * e_tr_d);
    std::vector<uint16_t> gsuh(size_t(E) * K), usuh(size_t(E) * K), dsuh(size_t(E) * I);
    std::vector<uint16_t> gsvh(size_t(E) * I), usvh(size_t(E) * I), dsvh(size_t(E) * N);
    for (uint32_t e = 0u; e < E; ++e) {
        const auto a = rand_trellis(rng, K, I, kbg), b = rand_trellis(rng, K, I, kbu), c = rand_trellis(rng, I, N, kbd);
        std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
        std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
        std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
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
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kbg, cb};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kbu, cb};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kbd, cb};
}

struct P22w1Lin {
    DeviceBuffer   d_t, d_s, d_v;
    Exl3LinearView w{};
};

inline void p22w1_make_lin(Rng& rng, P22w1Lin& l, uint32_t K, uint32_t N, uint32_t kb, uint8_t cb) {
    l.d_t = dup(rand_trellis(rng, K, N, kb));
    l.d_s = dup(rand_f16_signs(rng, K));
    l.d_v = dup(rand_f16_scales(rng, N, 0.05, 0.18));
    l.w   = Exl3LinearView{l.d_t.dev_ptr(), l.d_s.dev_ptr(), l.d_v.dev_ptr(), K, N, kb, cb};
}

// Skewed prefill routing (`topk >= 3`, `E >= topk + 3`): slot 0 -> experts 0..2 (~M / 3 pairs each), slot 1 -> experts 3..4 (~M / 2 each),
// slots >= 2 -> distinct experts among 5..E-1 (cold for M (topk - 2) / (E - 5) < min tokens). Some slots dropped (-1) / out of range (E).
inline std::vector<int32_t> p22w1_prefill_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk);
    const uint32_t       nc = E - 5u;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t base = (m * 13u + salt * 7u) % nc;
        for (uint32_t k = 0u; k < topk; ++k) {
            const uint32_t p = m * topk + k;
            int32_t        e = 0;
            if (k == 0u)      e = static_cast<int32_t>((m * 7u + salt) % 3u);
            else if (k == 1u) e = static_cast<int32_t>(3u + ((m + salt) % 2u));
            else              e = static_cast<int32_t>(5u + ((base + (k - 2u)) % nc));
            if ((p + salt) % 29u == 17u) e = -1;
            if ((p + salt) % 31u == 30u) e = static_cast<int32_t>(E);
            ids[p] = e;
        }
    }
    return ids;
}

// Decode routing: `topk` distinct experts per token; even tokens share a pool of `topk + 2` experts (multi-pair dedup tiles), odd tokens
// spread over all E; slots `p % 11 == 10` dropped (-1).
inline std::vector<int32_t> p22w1_decode_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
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

inline std::vector<float> p22w1_wts(size_t n, uint32_t topk, uint32_t salt) {
    std::vector<float> w(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t k = static_cast<uint32_t>(i % topk);
        w[i] = static_cast<float>((0.5 + 0.0625 * double((i + salt) % 7u)) * (1.0 + 0.25 * double(k)) / double(topk));
    }
    return w;
}

// (P22-0)
inline void p22w1_knobs() {
    p22w1_reset_hooks();
    exl3_w4a8_moe_set_recon_p22_override_for_test(0);
    CHECK(!exl3_w4a8_moe_recon_p22_active());
    exl3_w4a8_moe_set_recon_p22_override_for_test(1);
    CHECK(exl3_w4a8_moe_recon_p22_active());
    exl3_w4a8_set_shared_fuse_p22_override_for_test(0);
    CHECK(!exl3_w4a8_shared_fuse_p22_active());
    exl3_w4a8_set_shared_fuse_p22_override_for_test(1);
    CHECK(exl3_w4a8_shared_fuse_p22_active());
    exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(1000);
    CHECK(exl3_w4a8_moe_recon_min_m_p22() == 1000u);
    exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(10); // clamps to 64
    CHECK(exl3_w4a8_moe_recon_min_m_p22() == 64u);
    exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(1);
    CHECK(exl3_w4a8_moe_recon_min_tokens_p22() == 1u);
    exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(192);
    CHECK(exl3_w4a8_moe_recon_min_tokens_p22() == 192u);
    p22w1_reset_hooks();
    if (p22w1_env_unset("MAGNETO_EXL3_W4A8_MOE_RECON_P22")) CHECK(!exl3_w4a8_moe_recon_p22_active());
    if (p22w1_env_unset("MAGNETO_EXL3_W4A8_SHARED_FUSE_P22")) CHECK(exl3_w4a8_shared_fuse_p22_active());
    if (p22w1_env_unset("MAGNETO_EXL3_W4A8_MOE_RECON_MIN_M_P22")) CHECK(exl3_w4a8_moe_recon_min_m_p22() == 512u);
    if (p22w1_env_unset("MAGNETO_EXL3_W4A8_MOE_RECON_MIN_TOKENS_P22")) CHECK(exl3_w4a8_moe_recon_min_tokens_p22() == 256u);
    // Scratch formula (4 KiB plan table + max(2 K I, I N) per expert).
    CHECK(exl3_w4a8_moe_recon_p22_scratch_bytes(2048u, 512u, 2048u, 1u) == 4096ull + 2ull * 2048u * 512u);
    CHECK(exl3_w4a8_moe_recon_p22_scratch_bytes(512u, 256u, 2048u, 3u) == 4096ull + 3ull * 256u * 2048u);
    // Dedup table offsets: `done` at 0, `counts` right after the 1 KiB `done[256]` (unchanged P14b layout).
    uint64_t d_off = 1u, c_off = 0u, o_off = 0u, t_off = 0u, s_off = 0u;
    exl3_w4a8_moe_ws_dedup_offsets(8u, 8u, 256u, 2048u, 512u, 2048u, &d_off, &c_off, &o_off, &t_off, &s_off);
    CHECK(d_off == 0u && c_off == 1024u && o_off > c_off && t_off > o_off && s_off > t_off);
    CHECK(s_off + 4u * 64u <= exl3_w4a8_moe_ws_bytes(8u, 8u, 256u, 2048u, 512u, 2048u));
    std::printf("  ok   p22w1 knobs (override / getter / clamp / scratch formula / dedup offsets)\n");
}

// (P22-1) + (P22-2)
inline void p22w1_recon(Rng& r) {
    void* const st = gpu.st->native_handle();
    struct Cfg {
        const char*           name;
        uint32_t              E, topk, K, I, N, kbg, kbu, kbd;
        uint8_t               cb;
        int                   min_m, min_tok;
        std::vector<uint32_t> Ms;
        bool                  variants, scratch_sweep, graph;
    };
    // Expected pair counts (~6.7 % of the slots dropped): small E = 32 / topk = 4: experts 0..2 ~159 (M = 512) / ~637 (M = 2048), 3..4
    // ~239 / ~955, 5..31 ~36 / ~141 -> min tokens 150 = 5 hot experts (2..8 BM = 128 tiles) + 27 cold; production E = 16 / topk = 8,
    // M = 512: 0..2 ~159 (cold), 3..4 ~239, 5..15 ~261 (hot, 2..3 tiles) at min tokens 192.
    const Cfg cfgs[] = {
        {"small-mul24", 32u, 4u, 512u, 256u, 512u, 4u, 4u, 4u, kExl3CodebookMul24, 64, 150, {512u, 2048u}, true, true, true},
        {"small-kb456", 32u, 4u, 512u, 256u, 512u, 4u, 5u, 6u, kExl3CodebookMul24, 64, 150, {512u}, false, false, false},
        {"prod-mul24", 16u, 8u, 2048u, 512u, 2048u, 4u, 4u, 4u, kExl3CodebookMul24, 512, 192, {512u}, false, true, false},
        {"small-mul1", 32u, 4u, 512u, 256u, 512u, 4u, 4u, 4u, kExl3CodebookMul1, 64, 150, {512u}, false, false, false},
    };
    constexpr uint64_t kGuard = 4096u;
    constexpr uint64_t kTailW = 1024u; // canary words past the end of `y`
    size_t diff_y = 0u, d_scr = 0u, d_graph = 0u, cnt_bad = 0u, guard_bad = 0u, tail_bad = 0u, hdr_bad = 0u, n_recon = 0u, n_hot_cfg = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t E = cf.E, topk = cf.topk, K = cf.K, I = cf.I, N = cf.N;
        const uint32_t M_max = *std::max_element(cf.Ms.begin(), cf.Ms.end());
        P22w1Moe       mo;
        p22w1_make_moe(r, mo, E, K, I, N, cf.kbg, cf.kbu, cf.kbd, cf.cb);
        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc((uint64_t(M_max) * N + kTailW) * 4u);
        const uint64_t sc_full  = exl3_w4a8_moe_recon_p22_scratch_bytes(K, I, N, E); // every expert of a batch fits
        DeviceBuffer   d_rs     = dalloc(sc_full + 2u * kGuard + 256u, false);
        CHECK_OK(gpu.st->memset_async(d_rs.view(), 0xC3, sc_full + 2u * kGuard + 256u));
        void* const    rsp      = static_cast<uint8_t*>(d_rs.dev_ptr()) + kGuard; // 256 B aligned (allocations are)

        const auto     xv  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
        const auto     idv = p22w1_prefill_ids(M_max, topk, E, 1u);
        const auto     wtv = p22w1_wts(idv.size(), topk, 1u);
        DeviceBuffer   d_x = dup(xv), d_ids = dup(idv), d_wts = dup(wtv);

        // `variant`: 0 = defaults (`ypair` + combine; BM 64 legacy / `bm64_w14`), 1 = `int64` mode 1, 2 = `bm128_8w`, 3 = `bm256_p20`,
        // 4 = `int32` + replay (no recon).
        auto pin = [&](int recon, int variant) {
            p22w1_reset_hooks();
            exl3_w4a8_moe_set_recon_p22_override_for_test(recon);
            exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(cf.min_m);
            exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(cf.min_tok);
            exl3_w4a8_moe_set_noatomic_override_for_test(1);
            exl3_w4a8_moe_set_i64_override_for_test(variant == 1 ? 1 : (variant == 4 ? 0 : 3));
            if (variant == 2 || variant == 3) {
                exl3_w4a8_moe_set_bm128_override_for_test(256);
                exl3_w4a8_moe_set_bm64_w14_override_for_test(0);
            }
            exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(variant == 3 ? 1 : 0);
        };
        // One forward into `d_y` (0xA5-poisoned first, incl. the tail canary); returns the three P22 counter deltas.
        auto fwd = [&](uint32_t M, bool f32, void* scratch, uint64_t bytes, std::vector<uint32_t>& y) -> std::array<uint64_t, 3> {
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, (uint64_t(M_max) * N + kTailW) * 4u));
            const uint64_t c0 = p22w1_cnt(Exl3W4A8P15Kernel::kMoeReconP22);
            const uint64_t c1 = p22w1_cnt(Exl3W4A8P15Kernel::kMoeReconW13P22);
            const uint64_t c2 = p22w1_cnt(Exl3W4A8P15Kernel::kMoeReconW2P22);
            launch_exl3_w4a8_moe_recon_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                           d_ws.dev_ptr(), scratch, bytes, M, topk, f32, 4u);
            y = p22w1_bits(d_y, static_cast<size_t>(M) * N, f32);
            const uint64_t esz = f32 ? 4u : 2u;
            tail_bad += p22w1_canary_bad(d_y, uint64_t(M) * N * esz, kTailW * 4u, 0xA5u);
            return {p22w1_cnt(Exl3W4A8P15Kernel::kMoeReconP22) - c0, p22w1_cnt(Exl3W4A8P15Kernel::kMoeReconW13P22) - c1,
                    p22w1_cnt(Exl3W4A8P15Kernel::kMoeReconW2P22) - c2};
        };
        // The documented batch formula (`exl3_w4a8_launchers.hpp`): max_hot = min(E, P / min_tok), S = min((bytes - 4096) / slot, max_hot).
        auto expect = [&](uint32_t M, uint64_t bytes, bool on) -> std::array<uint64_t, 3> {
            if (!on) return {0u, 0u, 0u};
            const uint64_t P       = uint64_t(M) * topk;
            const uint64_t max_hot = std::min<uint64_t>(E, P / static_cast<uint64_t>(cf.min_tok));
            const uint64_t avail   = bytes - 4096u;
            const uint64_t s13     = std::min<uint64_t>(avail / (2ull * K * I), max_hot);
            const uint64_t s2      = std::min<uint64_t>(avail / (uint64_t(I) * N), max_hot);
            return {1u, (max_hot + s13 - 1u) / s13, (max_hot + s2 - 1u) / s2};
        };
        const bool cb_ok = cf.cb == kExl3CodebookMul24;

        // Test validity: the routing really has hot AND cold experts at every M.
        for (uint32_t M : cf.Ms) {
            std::vector<uint32_t> cnt(E, 0u);
            for (size_t i = 0u; i < size_t(M) * topk; ++i) {
                if (idv[i] >= 0 && static_cast<uint32_t>(idv[i]) < E) ++cnt[static_cast<size_t>(idv[i])];
            }
            uint32_t n_hot = 0u, n_cold = 0u, max_tiles = 0u;
            for (uint32_t c : cnt) {
                if (c >= static_cast<uint32_t>(cf.min_tok)) {
                    ++n_hot;
                    max_tiles = std::max<uint32_t>(max_tiles, (c + 127u) / 128u);
                } else if (c > 0u) {
                    ++n_cold;
                }
            }
            CHECK(n_hot >= 2u && n_cold >= 2u && max_tiles >= 2u);
            n_hot_cfg += n_hot;
        }

        // (P22-1) RECON 1 vs 0 across the cold-route variants and both output dtypes.
        for (uint32_t M : cf.Ms) {
            for (int variant = 0; variant < 5; ++variant) {
                if (!cf.variants && variant != 0) continue;
                for (bool f32 : {true, false}) {
                    std::vector<uint32_t> y_off, y_on;
                    pin(0, variant);
                    const auto c_off = fwd(M, f32, rsp, sc_full, y_off);
                    pin(1, variant);
                    const auto c_on = fwd(M, f32, rsp, sc_full, y_on);
                    const size_t d  = p22w1_diff(y_on, y_off);
                    const auto   want = expect(M, sc_full, cb_ok && variant != 4);
                    if (d != 0u) {
                        std::fprintf(stderr, "  FAIL p22w1 recon %s M=%u variant=%d f32=%d diff=%zu\n", cf.name, M, variant, f32 ? 1 : 0, d);
                    }
                    if (c_off != std::array<uint64_t, 3>{0u, 0u, 0u} || c_on != want) {
                        std::fprintf(stderr, "  FAIL p22w1 recon counters %s M=%u variant=%d on=%llu/%llu/%llu want=%llu/%llu/%llu\n",
                                     cf.name, M, variant, static_cast<unsigned long long>(c_on[0]),
                                     static_cast<unsigned long long>(c_on[1]), static_cast<unsigned long long>(c_on[2]),
                                     static_cast<unsigned long long>(want[0]), static_cast<unsigned long long>(want[1]),
                                     static_cast<unsigned long long>(want[2]));
                        ++cnt_bad;
                    }
                    diff_y += d;
                    n_recon += static_cast<size_t>(c_on[0]);
                }
            }
        }

        // (P22-1) scratch sweep: multi-batch overflow / exact fit / fallbacks.
        if (cf.scratch_sweep) {
            const uint32_t M = cf.Ms.front();
            struct Sc {
                const char* name;
                void*       p;
                uint64_t    bytes;
                bool        on;
            };
            const uint64_t one = exl3_w4a8_moe_recon_p22_scratch_bytes(K, I, N, 1u);
            const Sc scs[] = {
                {"two-per-batch", rsp, exl3_w4a8_moe_recon_p22_scratch_bytes(K, I, N, 2u), true},
                {"exact-one", rsp, one, true},
                {"one-byte-short", rsp, one - 1u, false},
                {"nullptr", nullptr, sc_full, false},
                {"misaligned", static_cast<uint8_t*>(rsp) + 16u, sc_full - 16u, false},
            };
            std::vector<uint32_t> y_ref;
            pin(0, 0);
            fwd(M, true, rsp, sc_full, y_ref);
            for (const Sc& sc : scs) {
                std::vector<uint32_t> y;
                pin(1, 0);
                const auto   c    = fwd(M, true, sc.p, sc.bytes, y);
                const auto   want = expect(M, sc.bytes, cb_ok && sc.on);
                const size_t d    = p22w1_diff(y, y_ref);
                if (d != 0u || c != want) {
                    std::fprintf(stderr, "  FAIL p22w1 scratch %s %s diff=%zu counters=%llu/%llu/%llu want=%llu/%llu/%llu\n", cf.name,
                                 sc.name, d, static_cast<unsigned long long>(c[0]), static_cast<unsigned long long>(c[1]),
                                 static_cast<unsigned long long>(c[2]), static_cast<unsigned long long>(want[0]),
                                 static_cast<unsigned long long>(want[1]), static_cast<unsigned long long>(want[2]));
                    if (c != want) ++cnt_bad;
                }
                d_scr += d;
            }
        }

        // (P22-2) HipGraph capture + 10 replays (the hot set moves with the ids), no memset between replays.
        if (cf.graph) {
            const uint32_t kM = cf.Ms.front();
            pin(1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_moe_recon_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, d_y.dev_ptr(),
                                           d_ws.dev_ptr(), rsp, sc_full, kM, topk, true, 4u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 10u; ++rep) {
                    const auto nx   = rand_bf16(r, static_cast<size_t>(kM) * K, 0.85);
                    const auto nids = p22w1_prefill_ids(kM, topk, E, 3u + rep);
                    const auto nwts = p22w1_wts(nids.size(), topk, rep);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, (uint64_t(M_max) * N + kTailW) * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p22w1_bits(d_y, static_cast<size_t>(kM) * N, true);
                    tail_bad += p22w1_canary_bad(d_y, uint64_t(kM) * N * 4u, kTailW * 4u, 0xA5u);
                    hdr_bad += p22w1_nonzero_bytes(d_ws, 1024u, 4u * E); // `counts[]` re-zeroed by the combine
                    std::vector<uint32_t> ye;
                    pin(0, 0);
                    fwd(kM, true, rsp, sc_full, ye);
                    pin(1, 0);
                    const size_t d = p22w1_diff(yg, ye);
                    if (d != 0u && (rep == 1u || rep == 10u)) std::fprintf(stderr, "  FAIL p22w1 graph replay %u diff=%zu\n", rep, d);
                    d_graph += d;
                }
            }
        }

        guard_bad += p22w1_canary_bad(d_rs, 0u, kGuard, 0xC3u);
        guard_bad += p22w1_canary_bad(d_rs, kGuard + sc_full, kGuard, 0xC3u);
        p22w1_reset_hooks();
        std::printf("  ok?  p22w1 recon %-12s E=%u topk=%u K=%u I=%u N=%u kb=%u/%u/%u cb=%u\n", cf.name, E, topk, K, I, N, cf.kbg, cf.kbu,
                    cf.kbd, unsigned(cf.cb));
    }
    CHECK(diff_y == 0u);
    CHECK(d_scr == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(guard_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(hdr_bad == 0u);
    CHECK(n_recon > 0u);
    std::printf("  ok   p22w1 recon y_diff=%zu scratch_diff=%zu graph_diff=%zu counter_mismatch=%zu guard_bad=%zu tail_bad=%zu "
                "counts_nonzero=%zu recon_forwards=%zu hot_experts=%zu\n",
                diff_y, d_scr, d_graph, cnt_bad, guard_bad, tail_bad, hdr_bad, n_recon, n_hot_cfg);
}

// (P22-3) + (P22-4) + (P22-5)
inline void p22w1_shared_dedup(Rng& r) {
    void* const        st   = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, I = 512u, N = 2048u, kMmax = 16u;
    constexpr uint64_t kTailW = 256u;
    size_t d_main = 0u, d_rows = 0u, d_contract = 0u, d_pre = 0u, d_graph = 0u, cnt_bad = 0u, hdr_bad = 0u, tail_bad = 0u;
    size_t n_fused = 0u, n_pre = 0u, co_miss = 0u, co_m1 = 0u;
    // The co-dispatch is expected on every `mul24` M = 2..16 default-route call unless the env re-routes the routed / shared kernels.
    const bool env_route_clean = p22w1_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p22w1_env_unset("MAGNETO_EXL3_MOE_DEDUP_MAX_M") &&
                                 p22w1_env_unset("MAGNETO_EXL3_MOE_DEDUP_P_MAX");

    struct Cfg {
        const char* name;
        uint32_t    Is;
        uint8_t     cb;
    };
    const Cfg cfgs[] = {{"mul24-Is512", 512u, kExl3CodebookMul24},
                        {"mul24-Is256", 256u, kExl3CodebookMul24},
                        {"mul1-Is512", 512u, kExl3CodebookMul1}};
    for (const Cfg& cf : cfgs) {
        const uint32_t Is = cf.Is;
        P22w1Moe       mo;
        p22w1_make_moe(r, mo, E, K, I, N, 4u, 4u, 4u, cf.cb);
        P22w1Lin g, u, d, big_g, big_u, big_d;
        p22w1_make_lin(r, g, K, Is, 4u, cf.cb);
        p22w1_make_lin(r, u, K, Is, 4u, cf.cb);
        p22w1_make_lin(r, d, Is, N, 4u, cf.cb);
        p22w1_make_lin(r, big_g, K, 640u, 4u, cf.cb); // shared I = 640 > 512: outside the fused shared MLP
        p22w1_make_lin(r, big_u, K, 640u, 4u, cf.cb);
        p22w1_make_lin(r, big_d, 640u, N, 4u, cf.cb);

        const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
        const uint64_t sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, 640u, N);
        const uint64_t hdr_b    = 1024u + p22w1_align256(4u * std::max<uint32_t>(E, 2u)) + 8ull * 64u * N;
        DeviceBuffer   ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b); // persistent, zeroed once
        DeviceBuffer   ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);   // persistent, zeroed once
        DeviceBuffer   y_ref = dalloc((uint64_t(kMmax) * N + kTailW) * 4u), y_p = dalloc((uint64_t(kMmax) * N + kTailW) * 4u);
        DeviceBuffer   yb_ref = dalloc((uint64_t(kMmax) * N + kTailW) * 2u), yb_p = dalloc((uint64_t(kMmax) * N + kTailW) * 2u);
        DeviceBuffer   sg_ref = dalloc(256u), sg_p = dalloc(256u);
        DeviceBuffer   d_mid  = dalloc(uint64_t(kMmax) * 640u * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
        DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
        auto           idv = p22w1_decode_ids(kMmax, topk, E, 1u);
        DeviceBuffer   d_ids = dup(idv), d_wts = dup(p22w1_wts(idv.size(), topk, 1u));

        W4SharedFusedArgs sa{};
        sa.gate_w        = g.w;
        sa.up_w          = u.w;
        sa.down_w        = d.w;
        sa.gate_inp_bf16 = d_gi.dev_ptr();
        sa.sg_f32        = sg_p.dev_ptr();
        sa.ws            = ws_s_p.dev_ptr();
        sa.ws_bytes      = sh_ws_b;

        // Pins the decode default routes: routed `dedup_prep_w14` -> `dedup_w13_preq` -> legacy `dedup_w2` + P18 finalize (M = 2..16),
        // `simt_w13_sk` -> `simt_w2` + P18 finalize (M = 1); shared `shared_mlp_small` (M <= 4) / `shared_mlp_med_1p` (M = 5..16).
        auto pin = [&](int fuse) {
            p22w1_reset_hooks();
            exl3_w4a8_set_shared_fuse_p22_override_for_test(fuse);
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
            exl3_w4a8_moe_set_dedup_opt2_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w12_override_for_test(0);
            exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(0);
            exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
            exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
            exl3_w4a8_set_moe_prepq_w16_override_for_test(1);
        };
        auto poison = [&]() {
            CHECK_OK(gpu.st->memset_async(y_ref.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
            CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 4u));
            CHECK_OK(gpu.st->memset_async(yb_ref.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 2u));
            CHECK_OK(gpu.st->memset_async(yb_p.view(), 0xA5, (uint64_t(kMmax) * N + kTailW) * 2u));
            CHECK_OK(gpu.st->memset_async(sg_ref.view(), 0xA5, 256u));
            CHECK_OK(gpu.st->memset_async(sg_p.view(), 0xA5, 256u));
        };
        const auto off_b = [&](const DeviceBuffer& b, uint64_t bytes) -> const void* {
            return static_cast<const uint8_t*>(b.dev_ptr()) + bytes;
        };
        // Pre-P22 reference: routed MoE + `launch_exl3_w4a8_shared_mlp_acc` (`with_shared == false`: routed only).
        auto ref = [&](uint32_t M, bool tp1, bool with_shared, uint32_t row0) -> bool {
            const void* xp = off_b(d_x, uint64_t(row0) * K * 2u);
            launch_exl3_w4a8_moe_forward(st, xp, off_b(d_ids, uint64_t(row0) * topk * 4u), off_b(d_wts, uint64_t(row0) * topk * 4u),
                                         mo.gv, mo.uv, mo.dv, y_ref.dev_ptr(), ws_m_ref.dev_ptr(), M, topk, true, 4u);
            if (!with_shared) return false;
            return launch_exl3_w4a8_shared_mlp_acc(st, xp, g.w, u.w, d.w, d_gi.dev_ptr(), d_mid.dev_ptr(), sg_ref.dev_ptr(),
                                                   y_ref.dev_ptr(), d_dnv.dev_ptr(), ws_s_ref.dev_ptr(), M, 4u, true,
                                                   tp1 ? yb_ref.dev_ptr() : nullptr);
        };
        // P22 side. `complete` = the `Qwen4Graph` caller pattern: when `*out_shared_done == false` the caller runs its standalone shared
        // MLP (`launch_exl3_w4a8_shared_mlp_acc` on the P22 side's own persistent workspace) -> the completed output must equal the
        // pre-P22 pair whatever route ran. `done == nullptr` is passed through (then no completion).
        auto p22 = [&](uint32_t M, bool tp1, const W4SharedFusedArgs* sh, bool pre, uint32_t row0, bool* done,
                       bool complete) -> uint32_t {
            W4SharedFusedArgs a{};
            if (sh != nullptr) {
                a            = *sh;
                a.y_out_bf16 = tp1 ? yb_p.dev_ptr() : nullptr;
            }
            const void* xp   = off_b(d_x, uint64_t(row0) * K * 2u);
            const void* idp  = off_b(d_ids, uint64_t(row0) * topk * 4u);
            uint32_t    tile = 0u;
            if (pre) tile = launch_exl3_w4a8_moe_dedup_tables_p22(st, idp, ws_m_p.dev_ptr(), M, topk, mo.gv, mo.uv, mo.dv);
            launch_exl3_w4a8_moe_p22(st, xp, idp, off_b(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv, y_p.dev_ptr(),
                                     ws_m_p.dev_ptr(), M, topk, true, 4u, nullptr, 0u, pre, sh != nullptr ? &a : nullptr, done);
            if (complete && sh != nullptr && done != nullptr && !*done) {
                launch_exl3_w4a8_shared_mlp_acc(st, xp, a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), sg_p.dev_ptr(),
                                                y_p.dev_ptr(), d_dnv.dev_ptr(), ws_s_p.dev_ptr(), M, 4u, true, a.y_out_bf16);
            }
            return tile;
        };
        // Co-dispatch expectation of a default-route call with the shared expert (`mul24`, M = 2..16; M = 1 depends on the SIMT Split-K
        // heuristic and is only reported).
        const auto co_expected = [&](uint32_t M) { return cf.cb == kExl3CodebookMul24 && env_route_clean && M >= 2u; };
        // Bitwise comparison of the live outputs (`y` F32 [M, N], `y_bf16` [M, N] when tp1, `sg` [M]) + tails / headers.
        auto cmp = [&](uint32_t M, bool tp1) -> size_t {
            size_t dd = p22w1_diff(p22w1_bits(y_p, size_t(M) * N, true), p22w1_bits(y_ref, size_t(M) * N, true));
            if (tp1) dd += p22w1_diff(p22w1_bits(yb_p, size_t(M) * N, false), p22w1_bits(yb_ref, size_t(M) * N, false));
            dd += p22w1_diff(dl<uint32_t>(sg_p.view(), M), dl<uint32_t>(sg_ref.view(), M));
            tail_bad += p22w1_canary_bad(y_p, uint64_t(M) * N * 4u, kTailW * 4u, 0xA5u);
            tail_bad += p22w1_canary_bad(yb_p, uint64_t(M) * N * 2u, kTailW * 2u, 0xA5u);
            hdr_bad += p22w1_nonzero_bytes(ws_m_p, 0u, hdr_b);
            hdr_bad += p22w1_nonzero_bytes(ws_s_p, 0u, 1024u);
            return dd;
        };

        // (P22-3) fused shared expert == the pre-P22 pair; rows_exact vs M = 1.
        for (uint32_t M : {1u, 2u, 4u, 5u, 8u, 16u}) {
            for (bool tp1 : {true, false}) {
                pin(1);
                poison();
                const bool     ref_fused = ref(M, tp1, true, 0u); // the standalone shared launch takes its fused (acc) branch here
                bool           done      = true;                  // must be reset to false at entry, then set by the launcher
                const uint64_t c0        = p22w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                p22(M, tp1, &sa, false, 0u, &done, /*complete=*/true);
                const size_t dd     = cmp(M, tp1);
                const bool   co_bad = co_expected(M) ? !done : (cf.cb != kExl3CodebookMul24 && done); // mul1: never co-dispatched
                if (dd != 0u || !ref_fused || co_bad) {
                    std::fprintf(stderr, "  FAIL p22w1 shared %s M=%u tp1=%d diff=%zu done=%d ref_fused=%d\n", cf.name, M, tp1 ? 1 : 0,
                                 dd, done ? 1 : 0, ref_fused ? 1 : 0);
                }
                if (p22w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) - c0 != (done ? 1u : 0u)) ++cnt_bad;
                d_main += dd + (ref_fused ? 0u : 1u);
                co_miss += co_bad ? 1u : 0u;
                n_fused += done ? 1u : 0u;
                if (M == 1u && done) ++co_m1;
                if (tp1 || M == 1u) continue;
                // rows_exact (TP = 2 F32, completed outputs): row m of this M == the M = 1 call on row m. (The M = 1 call runs the
                // `simt` routed kernels and `shared_mlp_small`; equality also holds for the pre-P22 pair, which this output equals.)
                const auto full = p22w1_bits(y_p, size_t(M) * N, true);
                for (uint32_t m = 0u; m < M; ++m) {
                    bool dn = false;
                    p22(1u, false, &sa, false, m, &dn, /*complete=*/true);
                    const auto row = p22w1_bits(y_p, N, true);
                    d_rows += p22w1_diff(row, std::vector<uint32_t>(full.begin() + static_cast<ptrdiff_t>(size_t(m) * N),
                                                                    full.begin() + static_cast<ptrdiff_t>(size_t(m + 1u) * N)));
                }
            }
        }

        // (P22-3) contract: nothing shared is launched unless the fused path runs; the routed output stays bitwise.
        {
            const uint32_t M = 8u;
            struct Ct {
                const char* name;
                int         fuse;
                int         kind; // 0 = knob, 1 = nullptr args, 2 = BF16 routed out, 3 = I = 640, 4 = small ws_bytes, 5 = null done
            };
            const Ct cts[] = {{"knob-off", 0, 0}, {"shared-null", 1, 1}, {"bf16-routed", 1, 2}, {"I640", 1, 3}, {"ws-small", 1, 4},
                              {"done-null", 1, 5}};
            for (const Ct& ct : cts) {
                if (ct.kind == 5 && !co_expected(M)) continue; // `done == nullptr` cannot be completed: only where the co-dispatch runs
                pin(ct.fuse);
                poison();
                W4SharedFusedArgs a = sa;
                if (ct.kind == 3) {
                    a.gate_w = big_g.w;
                    a.up_w   = big_u.w;
                    a.down_w = big_d.w;
                }
                if (ct.kind == 4) a.ws_bytes = exl3_w4a8_shared_mlp_ws_bytes(M, K, Is, N) - 1u;
                const bool fused_expected = ct.kind == 5;
                if (ct.kind == 2) {
                    // Routed BF16 output (`out_is_f32 = false`): reference = the routed MoE alone in BF16.
                    launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv,
                                                 yb_ref.dev_ptr(), ws_m_ref.dev_ptr(), M, topk, false, 4u);
                } else {
                    ref(M, true, fused_expected, 0u);
                }
                bool done = true;
                if (ct.kind == 2) {
                    launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, yb_p.dev_ptr(),
                                             ws_m_p.dev_ptr(), M, topk, false, 4u, nullptr, 0u, false, &a, &done);
                } else {
                    p22(M, true, ct.kind == 1 ? nullptr : &a, false, 0u, ct.kind == 5 ? nullptr : &done, /*complete=*/false);
                }
                size_t dd = 0u;
                if (ct.kind == 2) {
                    dd += p22w1_diff(p22w1_bits(yb_p, size_t(M) * N, false), p22w1_bits(yb_ref, size_t(M) * N, false));
                    dd += p22w1_canary_bad(sg_p, 0u, 256u, 0xA5u);
                } else {
                    dd += cmp(M, true); // non-fused: `y_bf16` / `sg` untouched (0xA5) on BOTH sides; fused: the pre-P22 pair
                }
                const bool done_ok = (ct.kind == 5) ? true : (done == false);
                if (dd != 0u || !done_ok) std::fprintf(stderr, "  FAIL p22w1 contract %s %s diff=%zu done=%d\n", cf.name, ct.name, dd, done ? 1 : 0);
                d_contract += dd + (done_ok ? 0u : 1u);
            }
        }

        // (P22-4) `dedup_precomputed` == the normal call, every dedup sub-route, with / without the shared expert.
        for (int route = 0; route < 4; ++route) { // 0 = default, 1 = PREQ 1, 2 = DEDUP_FUSED 1, 3 = MOE_PREPQ_W16 0 (legacy dedup_small)
            for (uint32_t M : {1u, 2u, 4u, 5u, 8u, 9u, 16u}) {
                for (bool with_sh : {false, true}) {
                    pin(1);
                    if (route == 1) exl3_w4a8_set_preq_override_for_test(1);
                    if (route == 2) exl3_w4a8_moe_set_dedup_fused_override_for_test(1);
                    if (route == 3) exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
                    poison();
                    ref(M, true, with_sh, 0u);
                    const uint32_t want_t   = exl3_w4a8_moe_dedup_tile_p22(M, topk, mo.gv, mo.uv, mo.dv);
                    const uint64_t c0       = p22w1_cnt(Exl3W4A8P15Kernel::kDedupPrecompP22);
                    const uint64_t s0       = p22w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                    bool           done     = false;
                    const uint32_t tile     = p22(M, true, with_sh ? &sa : nullptr, true, 0u, &done, /*complete=*/true);
                    const size_t   dd       = cmp(M, true);
                    const bool     tile_ok  = (tile == want_t) && ((M == 1u) ? (tile == 0u) : (tile == 4u || tile == 8u || tile == 16u));
                    const uint64_t dc       = p22w1_cnt(Exl3W4A8P15Kernel::kDedupPrecompP22) - c0;
                    // Default route + shared: the co-dispatch must run on top of the precomputed tables as well.
                    const bool co_bad = (route == 0 && with_sh && co_expected(M) && !done) || (!with_sh && done);
                    if (dd != 0u || !tile_ok || co_bad) {
                        std::fprintf(stderr, "  FAIL p22w1 precomputed %s route=%d M=%u shared=%d diff=%zu tile=%u want_tile=%u done=%d\n",
                                     cf.name, route, M, with_sh ? 1 : 0, dd, tile, want_t, done ? 1 : 0);
                    }
                    if (dc != ((tile != 0u) ? 1u : 0u)) ++cnt_bad;
                    if (p22w1_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) - s0 != (done ? 1u : 0u)) ++cnt_bad;
                    d_pre += dd + (tile_ok ? 0u : 1u);
                    co_miss += co_bad ? 1u : 0u;
                    n_pre += static_cast<size_t>(dc);
                }
            }
        }

        // (P22-5) HipGraph decode: tables + moe_p22(precomputed, shared TP = 1) captured once, 10 replays with mutated inputs.
        {
            const uint32_t kM = 8u;
            pin(1);
            W4SharedFusedArgs a = sa;
            a.y_out_bf16        = yb_p.dev_ptr();
            bool done_cap       = false;
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), ws_m_p.dev_ptr(), kM, topk, mo.gv, mo.uv, mo.dv);
            launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y_p.dev_ptr(),
                                     ws_m_p.dev_ptr(), kM, topk, true, 4u, nullptr, 0u, true, &a, &done_cap);
            if (!done_cap) { // the caller's standalone shared MLP, captured into the same graph (decode `Qwen4Graph` pattern)
                launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(),
                                                sg_p.dev_ptr(), y_p.dev_ptr(), d_dnv.dev_ptr(), ws_s_p.dev_ptr(), kM, 4u, true,
                                                a.y_out_bf16);
            }
            CHECK_OK(gpu.st->end_capture(&exec));
            if (co_expected(kM)) CHECK(done_cap);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 10u; ++rep) {
                    const auto nx   = rand_bf16(r, size_t(kM) * K, 0.85);
                    const auto nids = p22w1_decode_ids(kM, topk, E, 5u + rep);
                    const auto nwts = p22w1_wts(nids.size(), topk, 2u + rep);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    poison();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    ref(kM, true, true, 0u);
                    const size_t dd = cmp(kM, true);
                    if (dd != 0u && (rep == 1u || rep == 10u)) std::fprintf(stderr, "  FAIL p22w1 decode graph replay %u diff=%zu\n", rep, dd);
                    d_graph += dd;
                }
            }
        }
        p22w1_reset_hooks();
        std::printf("  ok?  p22w1 shared/dedup %s\n", cf.name);
    }
    CHECK(d_main == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_contract == 0u);
    CHECK(d_pre == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(hdr_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(co_miss == 0u);
    if (env_route_clean) CHECK(n_fused > 0u);
    CHECK(n_pre > 0u);
    std::printf("  ok   p22w1 shared/dedup main_diff=%zu rows_exact_diff=%zu contract_diff=%zu precomputed_diff=%zu graph_diff=%zu "
                "counter_mismatch=%zu hdr_nonzero=%zu tail_bad=%zu co_dispatched=%zu (M=1: %zu) co_expectation_miss=%zu "
                "precomputed=%zu\n",
                d_main, d_rows, d_contract, d_pre, d_graph, cnt_bad, hdr_bad, tail_bad, n_fused, co_m1, co_miss, n_pre);
}

[[maybe_unused]] void p22w1_exl3_moe_test() {
    std::printf("[p22-w1] EXL3 W4A8 MoE: reconstruct-once hot experts, shared-expert hand-off, dedup_precomputed (0-bit-diff)...\n");
    Rng                  r(22001);
    const P22w1HookGuard hook_guard{};
    p22w1_knobs();
    p22w1_recon(r);
    p22w1_shared_dedup(r);
    p22w1_reset_hooks();
    std::printf("[p22-w1] done\n");
}
