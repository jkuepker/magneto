// models/qwen4/tests/test_p24_w3_exl3.inc — Phase 24 [P24-W3] EXL3 W4A8: dedup MoE `w2` / `w13` restructuring + prefill / decode dense
// squeeze (GPU, every route 0-bit-diff vs its P23 `0` path).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after `#include "test_p23_w1_exl3.inc"` (uses only the
// harness: `gpu`, `CHECK` / `CHECK_OK`, `dalloc` / `dup` / `dl` / `upload_bytes` / `sync`, `Rng`, `rand_*`, `bits_f32`; no includes, no `main`,
// no namespaces; every helper is defined here with a `p24w3_` prefix). Entry points (identical, both zero-argument):
//
//   void run_p24_w3_exl3_tests();
//   void p24w3_exl3_test();
//
//   (P24-0) Knobs: override / getter round trips (-1 / 0 / 1 / 2 / clamp), env defaults (1) when unset, counter slots < kExl3W4A8P15KernelCount,
//           `exl3_w4a8_reset_p24_launch_counts_for_test`.
//   (P24-1) `MAGNETO_EXL3_W4A8_DEDUP_W2_P24` (0 / 1 / 2) x `MAGNETO_EXL3_W4A8_DEDUP_W13_NB4_P24` (0 / 1 / 2), standalone
//           `launch_exl3_w4a8_moe_forward` on the production decode route (`PREQ` unset, `MOE_PREPQ_W16 = 0`, W10, `int64` mode 3, P18 finalize
//           on AND off), E = 32, topk = 8, K = 2048: (mul24 kb 4, I 512, N 2048), (mul24 kb 4, I 256, N 2048), (mul24 kb 6, I 512, N 384: odd
//           N / 128 tail), (mul1 kb 4, I 512, N 1024); M = 1, 2, 3, 4, 8, 12, 16; F32 + BF16 outputs; multi-pair / single-pair / dropped ids.
//           Every arm BITWISE == the P23 arm (both knobs 0); non-vacuous `kDedupW2P24` / `kDedupW13Nb4P24` deltas, `kMoeFinP18` deltas equal to
//           the P23 arm's; persistent header (`done | counts | acc_i64`) all-zero after every call; output tails intact; `rows_exact` (row m of
//           M = 4 / 12 == the M = 1 call on row m); HipGraph capture of the P24 forward + 4 replays with mutated x / ids / weights == eager P23.
//   (P24-2) The same knobs under the `SHARED_FUSE_P22` / `SHARED_FUSE_DEDUP_P23` co-dispatch (`launch_exl3_w4a8_moe_p22` + `W4SharedFusedArgs`,
//           mul24 kb 4, I = 512 / 256, M = 2, 4, 8, 16, TP = 1 BF16 + TP = 2 F32 in place, `dedup_precomputed` false / true): BITWISE == P23
//           (`y`, `y_bf16`, `sg`), `*out_shared_done == true` in every arm, P23 / P22 co-dispatch counters + 1, P24 counters as predicted,
//           routed + shared headers zero; HipGraph (`dedup_tables_p22` + `moe_p22(pre, shared)` with both P24 knobs on, 3 replays) == eager P23.
//   (P24-3) `MAGNETO_EXL3_W4A8_PF_DENSE_U4_P24` 1 vs 0: `launch_exl3_w4a8_dense_recon` (1-chunk and 256-column multi-chunk scratch) and
//           `launch_exl3_w4a8_preq` + `launch_exl3_w4a8_dense_preq` (in-workspace `part` scratch), K = 2048 / 4096, N = 256 / 512 / 2048, kb 4 / 6,
//           M = 64, 65, 256, 513, 1024, 1064, F32 + BF16; explicit P20 / P21 / P23 pins keep their GEMM (and the uint2 layout) bitwise; counters
//           (`kPfDenseU4P24` == U4 chunks, `kDenseI8GemmP19` == every chunk); canaries past `dense_ws` / `recon_scratch`; HipGraph replay.
//   (P24-4) `MAGNETO_EXL3_W4A8_DENSE_BM16_P24` 0 / 1 / 2: single-target `launch_exl3_w4a8_dense` (P21 (c) route, `BM16_W13` 0 / 1), M = 2, 4, 7, 8,
//           15, 16, K = 2048 / 4096, N = 256 / 384 / 2048 / 4096, kb 4 / 6, F32 + BF16; `launch_exl3_w4a8_dense_multi` uniform (kb 4: 2048 / 512 /
//           512, kb 6: 384 / 384 odd blocks, kb 4: 4096 / 4096 SK = 1) + mixed (kb 4 / 6 / 6 / 4: 2048 / 256 / 256 / 128) at M = 2, 4, 8, 16.
//           BITWISE == P23; `kDenseBm16P24` / `kDenseFusedP21` / `kMultiFused` / `kMultiMixedP21` / multi-launch deltas; `done[]` all-zero after
//           every call; 0x5A / 0xFF poisoned workspaces still exact; `rows_exact` (row m of M = 8 == the M = 1 call); HipGraph (mixed multi).
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p24w3_reset_hooks() {
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(-1);
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(-1);
    exl3_w4a8_set_dense_bm16_p24_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(-1);
    exl3_w4a8_set_pf_dense_p23_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_p22_override_for_test(-1);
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
    exl3_w4a8_set_multi_override_for_test(-1);
    exl3_w4a8_set_multi_fused_override_for_test(-1);
    exl3_w4a8_set_multi_mixed_p21_override_for_test(-1);
    exl3_w4a8_set_bm16_fused_override_for_test(-1);
    exl3_w4a8_set_bm16_w13_override_for_test(-1);
    exl3_w4a8_set_bm16_nosk_n_override_for_test(-1);
    exl3_w4a8_set_bm16_pf_override_for_test(-1);
    exl3_w4a8_set_sk_override_for_test(-1);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(-1);
    exl3_w4a8_set_hadq_reg_override_for_test(-1);
}

struct P24w3HookGuard {
    ~P24w3HookGuard() { p24w3_reset_hooks(); }
};

inline bool p24w3_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

inline uint64_t p24w3_cnt(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p24w3_bits(const DeviceBuffer& y, size_t n, bool f32, uint64_t byte_off = 0u) {
    sync();
    if (f32) return dl<uint32_t>(y.view(byte_off, n * 4u), n);
    const auto            b = dl<uint16_t>(y.view(byte_off, n * 2u), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p24w3_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// Number of bytes in `[off, off + bytes)` of `buf` that differ from `pattern`.
inline size_t p24w3_canary_bad(const DeviceBuffer& buf, uint64_t off, uint64_t bytes, uint8_t pattern) {
    sync();
    const auto v = dl<uint8_t>(buf.view(off, bytes), static_cast<size_t>(bytes));
    size_t     n = 0u;
    for (uint8_t b : v) n += (b != pattern) ? 1u : 0u;
    return n;
}

inline uint64_t p24w3_align256(uint64_t v) { return (v + 255u) & ~uint64_t(255u); }

struct P24w3Moe {
    DeviceBuffer     d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView gv{}, uv{}, dv{};
};

// `n_uniq` distinct random trellis sets tiled over the E experts; `suh` / `svh` distinct per expert.
inline void p24w3_make_moe(Rng& rng, P24w3Moe& mo, uint32_t E, uint32_t n_uniq, uint32_t K, uint32_t I, uint32_t N, uint32_t kb,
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

struct P24w3Lin {
    DeviceBuffer   d_t, d_s, d_v;
    Exl3LinearView w{};
};

inline void p24w3_make_lin(Rng& rng, P24w3Lin& l, uint32_t K, uint32_t N, uint32_t kb, uint8_t cb) {
    l.d_t = dup(rand_trellis(rng, K, N, kb));
    l.d_s = dup(rand_f16_signs(rng, K));
    l.d_v = dup(rand_f16_scales(rng, N, 0.05, 0.18));
    l.w   = Exl3LinearView{l.d_t.dev_ptr(), l.d_s.dev_ptr(), l.d_v.dev_ptr(), K, N, kb, cb};
}

// Decode routing: `topk` distinct experts per token; even tokens share a pool of `topk + 2` experts (multi-pair dedup tiles, up to 4 pairs),
// odd tokens spread over all E (single-pair tiles); slots `(p + salt) % 11 == 10` dropped (-1).
inline std::vector<int32_t> p24w3_decode_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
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

inline std::vector<float> p24w3_wts(size_t n, uint32_t topk, uint32_t salt) {
    std::vector<float> w(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t k = static_cast<uint32_t>(i % topk);
        w[i] = static_cast<float>((0.5 + 0.0625 * double((i + salt) % 7u)) * (1.0 + 0.25 * double(k)) / double(topk));
    }
    return w;
}

// The `w4_dedup_w13_nb4_pick` rule of the kernel library (W10 mode 1): 4 column blocks per W10 workgroup.
inline bool p24w3_nb4_expected(int nb4_mode, uint32_t P, uint32_t I) {
    const uint32_t nbk = I >> 7;
    if (nb4_mode <= 0 || nbk < 4u || (nbk & 3u) != 0u) return false;
    return nb4_mode >= 2 || static_cast<uint64_t>(P) * ((nbk + 1u) >> 1) >= 80u;
}

// ---------------------------------------------------------------------------------------------------------------
// (P24-0) knobs
// ---------------------------------------------------------------------------------------------------------------
inline void p24w3_knobs() {
    p24w3_reset_hooks();
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(0);
    CHECK(!exl3_w4a8_moe_dedup_w2_p24_active() && exl3_w4a8_moe_dedup_w2_p24_mode() == 0u);
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(1);
    CHECK(exl3_w4a8_moe_dedup_w2_p24_active() && exl3_w4a8_moe_dedup_w2_p24_mode() == 1u);
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(2);
    CHECK(exl3_w4a8_moe_dedup_w2_p24_mode() == 2u);
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(9); // clamps to the maximum mode
    CHECK(exl3_w4a8_moe_dedup_w2_p24_mode() == 2u);

    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(0);
    CHECK(!exl3_w4a8_moe_dedup_w13_nb4_p24_active() && exl3_w4a8_moe_dedup_w13_nb4_p24_mode() == 0u);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(1);
    CHECK(exl3_w4a8_moe_dedup_w13_nb4_p24_active() && exl3_w4a8_moe_dedup_w13_nb4_p24_mode() == 1u);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(2);
    CHECK(exl3_w4a8_moe_dedup_w13_nb4_p24_mode() == 2u);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(7);
    CHECK(exl3_w4a8_moe_dedup_w13_nb4_p24_mode() == 2u);

    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(0);
    CHECK(!exl3_w4a8_pf_dense_u4_p24_active());
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(1);
    CHECK(exl3_w4a8_pf_dense_u4_p24_active());
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(5); // > 0 = on
    CHECK(exl3_w4a8_pf_dense_u4_p24_active());

    exl3_w4a8_set_dense_bm16_p24_override_for_test(0);
    CHECK(!exl3_w4a8_dense_bm16_p24_active() && exl3_w4a8_dense_bm16_p24_mode() == 0u);
    exl3_w4a8_set_dense_bm16_p24_override_for_test(1);
    CHECK(exl3_w4a8_dense_bm16_p24_active() && exl3_w4a8_dense_bm16_p24_mode() == 1u);
    exl3_w4a8_set_dense_bm16_p24_override_for_test(2);
    CHECK(exl3_w4a8_dense_bm16_p24_mode() == 2u);
    exl3_w4a8_set_dense_bm16_p24_override_for_test(3);
    CHECK(exl3_w4a8_dense_bm16_p24_mode() == 2u);

    p24w3_reset_hooks();
    if (p24w3_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W2_P24")) CHECK(exl3_w4a8_moe_dedup_w2_p24_mode() == 2u);
    if (p24w3_env_unset("MAGNETO_EXL3_W4A8_DEDUP_W13_NB4_P24")) CHECK(exl3_w4a8_moe_dedup_w13_nb4_p24_mode() == 0u);
    if (p24w3_env_unset("MAGNETO_EXL3_W4A8_PF_DENSE_U4_P24")) CHECK(exl3_w4a8_pf_dense_u4_p24_active());
    if (p24w3_env_unset("MAGNETO_EXL3_W4A8_DENSE_BM16_P24")) CHECK(exl3_w4a8_dense_bm16_p24_mode() == 2u);
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kDedupW2P24) < kExl3W4A8P15KernelCount);
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kDedupW13Nb4P24) < kExl3W4A8P15KernelCount);
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kPfDenseU4P24) < kExl3W4A8P15KernelCount);
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kDenseBm16P24) < kExl3W4A8P15KernelCount);
    CHECK(static_cast<uint32_t>(Exl3W4A8P15Kernel::kMoeOrderP23) < static_cast<uint32_t>(Exl3W4A8P15Kernel::kDedupW2P24));
    exl3_w4a8_reset_p24_launch_counts_for_test();
    CHECK(p24w3_cnt(Exl3W4A8P15Kernel::kDedupW2P24) == 0u);
    CHECK(p24w3_cnt(Exl3W4A8P15Kernel::kDedupW13Nb4P24) == 0u);
    CHECK(p24w3_cnt(Exl3W4A8P15Kernel::kPfDenseU4P24) == 0u);
    CHECK(p24w3_cnt(Exl3W4A8P15Kernel::kDenseBm16P24) == 0u);
    std::printf("  ok   p24w3 knobs (override / getter / clamp / env default / counter slots / reset)\n");
}

// Pins the PRODUCTION decode MoE routes (`PREQ` unset, `MOE_PREPQ_W16 = 0`): `dedup_small` -> W10 `dedup_w13` -> legacy-route `dedup_w2`
// (`int64` mode 3, no memset), with the P24 knobs `w2` / `nb4` and the P18 finalize `fin`.
inline void p24w3_pin_moe(int w2, int nb4, int fin) {
    p24w3_reset_hooks();
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(w2);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(nb4);
    exl3_w4a8_moe_set_i64_override_for_test(3);
    exl3_w4a8_moe_set_fin_p18_override_for_test(fin);
    exl3_w4a8_moe_set_dedup_override_for_test(16);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w10_override_for_test(1);
    exl3_w4a8_moe_set_dedup_opt_override_for_test(1);
    exl3_w4a8_moe_set_dedup_opt2_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w12_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w13_w15_override_for_test(0);
    exl3_w4a8_moe_set_w13_256t_p20_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w2_w11_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w2_w15_override_for_test(0);
    exl3_w4a8_moe_set_dedup_cnt1_override_for_test(1);
    exl3_w4a8_set_dedup_tile4_override_for_test(1);
}

// ---------------------------------------------------------------------------------------------------------------
// (P24-1) standalone dedup MoE: DEDUP_W2_P24 x DEDUP_W13_NB4_P24 vs P23
// ---------------------------------------------------------------------------------------------------------------
inline void p24w3_moe_standalone(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 32u, topk = 8u, K = 2048u, kMmax = 16u;
    constexpr uint64_t kTailW = 256u;
    // The dedup decode route (4-pair tiles) is expected on every M = 2..16 call unless the environment re-routes something no hook overrides.
    const bool env_route_clean = p24w3_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p24w3_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M");
    struct Cfg {
        uint8_t  cb;
        uint32_t kb, I, N;
    };
    const Cfg cfgs[] = {
        {kExl3CodebookMul24, 4u, 512u, 2048u}, // Qwen4 EXL3-INT8 1x (I / 128 = 4: NB4 + 2-column-block w2)
        {kExl3CodebookMul24, 4u, 256u, 2048u}, // TP = 2 shard (I / 128 = 2: NB4 never applies)
        {kExl3CodebookMul24, 6u, 512u, 384u},  // odd N / 128 = 3: w2 falls back to 1 column block per workgroup
        {kExl3CodebookMul1, 4u, 512u, 1024u},  // `mul1` codebook (offset-binary dots + `sum_a`)
    };
    struct Arm {
        int w2, nb4;
    };
    const Arm arms[] = {{0, 0}, {1, 1}, {2, 2}, {0, 2}, {1, 0}}; // arm 0 = P23
    size_t    d_arm = 0u, d_rows = 0u, d_graph = 0u, cnt_bad = 0u, hdr_bad = 0u, tail_bad = 0u, nonfinite = 0u;
    size_t    n_w2 = 0u, n_nb4 = 0u, n_cases = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t I = cf.I, N = cf.N;
        P24w3Moe       mo;
        p24w3_make_moe(r, mo, E, 8u, K, I, N, cf.kb, cf.cb);
        const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
        const uint64_t hdr_b    = 1024u + p24w3_align256(4u * std::max<uint32_t>(E, 2u)) + 8ull * 64u * N;
        const uint64_t y_b      = (uint64_t(kMmax) * N + kTailW) * 4u;
        DeviceBuffer   ws_ref = dalloc(moe_ws_b), ws_p = dalloc(moe_ws_b); // persistent (`int64` mode 3: zero at first use)
        DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), y_row = dalloc(uint64_t(N) * 4u + 1024u);
        DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
        const auto     idv = p24w3_decode_ids(kMmax, topk, E, 3u);
        DeviceBuffer   d_ids = dup(idv), d_wts = dup(p24w3_wts(idv.size(), topk, 3u));
        const auto     off_b = [](const DeviceBuffer& b, uint64_t bytes) -> const void* {
            return static_cast<const uint8_t*>(b.dev_ptr()) + bytes;
        };
        auto fwd = [&](DeviceBuffer& y, DeviceBuffer& ws, uint32_t M, bool f32, uint32_t row0) {
            launch_exl3_w4a8_moe_forward(st, off_b(d_x, uint64_t(row0) * K * 2u), off_b(d_ids, uint64_t(row0) * topk * 4u),
                                         off_b(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv, y.dev_ptr(), ws.dev_ptr(), M,
                                         topk, f32, 4u);
        };

        for (const uint32_t M : {1u, 2u, 3u, 4u, 8u, 12u, 16u}) {
            const uint32_t P = M * topk;
            for (const int fin : {1, 0}) {
                for (const bool f32 : {true, false}) {
                    if (fin == 0 && !f32) continue; // the separate-finalize route: F32 is enough
                    std::vector<uint32_t> y0;
                    uint64_t              fin0 = 0u;
                    for (const Arm& a : arms) {
                        const bool ref = (&a == &arms[0]);
                        p24w3_pin_moe(a.w2, a.nb4, fin);
                        DeviceBuffer& y  = ref ? y_ref : y_p;
                        DeviceBuffer& ws = ref ? ws_ref : ws_p;
                        CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
                        const uint64_t c_w2  = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW2P24);
                        const uint64_t c_nb4 = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW13Nb4P24);
                        const uint64_t c_fin = p24w3_cnt(Exl3W4A8P15Kernel::kMoeFinP18);
                        fwd(y, ws, M, f32, 0u);
                        auto           yb   = p24w3_bits(y, size_t(M) * N, f32);
                        const uint64_t dw2  = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW2P24) - c_w2;
                        const uint64_t dnb4 = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW13Nb4P24) - c_nb4;
                        const uint64_t dfin = p24w3_cnt(Exl3W4A8P15Kernel::kMoeFinP18) - c_fin;
                        tail_bad += p24w3_canary_bad(y, uint64_t(M) * N * (f32 ? 4u : 2u), kTailW * 2u, 0xA5u);
                        hdr_bad += p24w3_canary_bad(ws, 0u, hdr_b, 0u);
                        const bool dedup = M >= 2u;
                        const bool e_w2  = env_route_clean && dedup && a.w2 >= 1;
                        const bool e_nb4 = env_route_clean && dedup && p24w3_nb4_expected(a.nb4, P, I);
                        bool       bad   = false;
                        if (env_route_clean && (dw2 != (e_w2 ? 1u : 0u) || dnb4 != (e_nb4 ? 1u : 0u))) bad = true;
                        if (!env_route_clean && ((a.w2 == 0 && dw2 != 0u) || (a.nb4 == 0 && dnb4 != 0u))) bad = true;
                        n_w2 += dw2;
                        n_nb4 += dnb4;
                        if (ref) {
                            fin0 = dfin;
                            if (f32) {
                                for (uint32_t b : yb) nonfinite += std::isfinite(bits_f32(b)) ? 0u : 1u;
                            }
                            y0 = std::move(yb);
                        } else {
                            if (dfin != fin0) bad = true;
                            const size_t d = p24w3_diff(yb, y0);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p24w3 moe cb=%u kb=%u I=%u N=%u M=%u fin=%d f32=%d w2=%d nb4=%d diff=%zu\n",
                                             unsigned(cf.cb), cf.kb, I, N, M, fin, f32 ? 1 : 0, a.w2, a.nb4, d);
                            }
                            d_arm += d;
                            ++n_cases;
                        }
                        if (bad) {
                            std::fprintf(stderr, "  FAIL p24w3 moe counters I=%u N=%u M=%u fin=%d w2=%d nb4=%d dw2=%llu dnb4=%llu dfin=%llu/%llu\n",
                                         I, N, M, fin, a.w2, a.nb4, static_cast<unsigned long long>(dw2),
                                         static_cast<unsigned long long>(dnb4), static_cast<unsigned long long>(dfin),
                                         static_cast<unsigned long long>(fin0));
                            ++cnt_bad;
                        }
                    }
                }
            }
            // rows_exact (both P24 knobs at their default mode 1, F32, fused finalize): row m of this M == the M = 1 call on row m.
            if (M != 4u && M != 12u) continue;
            p24w3_pin_moe(1, 1, 1);
            fwd(y_p, ws_p, M, true, 0u);
            const auto full = p24w3_bits(y_p, size_t(M) * N, true);
            for (uint32_t m = 0u; m < M; ++m) {
                fwd(y_row, ws_p, 1u, true, m);
                const auto row = p24w3_bits(y_row, N, true);
                d_rows += p24w3_diff(row, std::vector<uint32_t>(full.begin() + static_cast<ptrdiff_t>(size_t(m) * N),
                                                                full.begin() + static_cast<ptrdiff_t>(size_t(m + 1u) * N)));
            }
            hdr_bad += p24w3_canary_bad(ws_p, 0u, hdr_b, 0u);
        }

        // HipGraph: the P24 forward (both knobs 1, fused finalize, BF16 out, M = 8) captured once, 4 replays with mutated inputs.
        if (cf.cb == kExl3CodebookMul24 && cf.kb == 4u) {
            constexpr uint32_t kM = 8u;
            p24w3_pin_moe(1, 1, 1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            fwd(y_p, ws_p, kM, false, 0u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 4u; ++rep) {
                    const auto nx   = rand_bf16(r, size_t(kM) * K, 0.85);
                    const auto nids = p24w3_decode_ids(kM, topk, E, 7u + rep);
                    const auto nwts = p24w3_wts(nids.size(), topk, 4u + rep);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p24w3_bits(y_p, size_t(kM) * N, false);
                    p24w3_pin_moe(0, 0, 1);
                    fwd(y_ref, ws_ref, kM, false, 0u);
                    const size_t dd = p24w3_diff(yg, p24w3_bits(y_ref, size_t(kM) * N, false));
                    if (dd != 0u) std::fprintf(stderr, "  FAIL p24w3 moe graph I=%u replay %u diff=%zu\n", I, rep, dd);
                    d_graph += dd;
                    hdr_bad += p24w3_canary_bad(ws_p, 0u, hdr_b, 0u) + p24w3_canary_bad(ws_ref, 0u, hdr_b, 0u);
                }
            }
        }
        p24w3_reset_hooks();
    }
    CHECK(d_arm == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(hdr_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfinite == 0u);
    if (env_route_clean) CHECK(n_w2 > 0u && n_nb4 > 0u);
    std::printf("  ok   p24w3 moe standalone (DEDUP_W2_P24 x DEDUP_W13_NB4_P24 == P23) diff=%zu rows_exact_diff=%zu graph_diff=%zu "
                "counter_mismatch=%zu hdr_nonzero=%zu tail_bad=%zu nonfinite=%zu w2_p24_launches=%zu nb4_launches=%zu cases=%zu\n",
                d_arm, d_rows, d_graph, cnt_bad, hdr_bad, tail_bad, nonfinite, n_w2, n_nb4, n_cases);
}

// ---------------------------------------------------------------------------------------------------------------
// (P24-2) the same knobs under the P22 / P23 shared-expert co-dispatch
// ---------------------------------------------------------------------------------------------------------------
inline void p24w3_moe_shared(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 32u, topk = 8u, K = 2048u, N = 2048u, kMmax = 16u;
    constexpr uint64_t kTailW = 256u;
    const bool env_route_clean = p24w3_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p24w3_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") &&
                                 p24w3_env_unset("MAGNETO_EXL3_W4A8_SK");
    size_t d_arm = 0u, d_graph = 0u, cnt_bad = 0u, hdr_bad = 0u, tail_bad = 0u, co_miss = 0u, n_cases = 0u, n_nb4 = 0u;

    for (const uint32_t I : {512u, 256u}) {
        P24w3Moe mo;
        p24w3_make_moe(r, mo, E, 8u, K, I, N, 4u, kExl3CodebookMul24);
        P24w3Lin g, u, d;
        p24w3_make_lin(r, g, K, I, 4u, kExl3CodebookMul24);
        p24w3_make_lin(r, u, K, I, 4u, kExl3CodebookMul24);
        p24w3_make_lin(r, d, I, N, 4u, kExl3CodebookMul24);

        const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
        const uint64_t sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, I, N);
        const uint64_t hdr_b    = 1024u + p24w3_align256(4u * std::max<uint32_t>(E, 2u)) + 8ull * 64u * N;
        const uint64_t y_b = (uint64_t(kMmax) * N + kTailW) * 4u, yb_b = (uint64_t(kMmax) * N + kTailW) * 2u;
        DeviceBuffer   ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b);
        DeviceBuffer   ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);
        DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), yb_ref = dalloc(yb_b), yb_p = dalloc(yb_b);
        DeviceBuffer   sg_ref = dalloc(256u), sg_p = dalloc(256u);
        DeviceBuffer   d_mid = dalloc(uint64_t(kMmax) * I * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
        DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
        const auto     idv = p24w3_decode_ids(kMmax, topk, E, 1u);
        DeviceBuffer   d_ids = dup(idv), d_wts = dup(p24w3_wts(idv.size(), topk, 1u));

        // `ref == true`: the P23 arm on its own buffers; both arms are the `Qwen4Graph` caller pattern (`moe_p22` with the shared args, then
        // the standalone shared MLP iff `*done == false`).
        auto pin = [&](int w2, int nb4) {
            p24w3_pin_moe(w2, nb4, 1);
            exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(1);
            exl3_w4a8_set_shared_fuse_p22_override_for_test(1);
            exl3_w4a8_set_atomic_sk_override_for_test(2);
            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
            exl3_w4a8_set_shared_acc_override_for_test(1);
            exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
            exl3_w4a8_set_shared_w13_override_for_test(0);
            exl3_w4a8_set_shared_2k_p20_override_for_test(0);
        };
        auto run = [&](bool ref, uint32_t M, bool tp1, bool pre, bool* done) {
            DeviceBuffer&     y   = ref ? y_ref : y_p;
            DeviceBuffer&     yb  = ref ? yb_ref : yb_p;
            DeviceBuffer&     sg  = ref ? sg_ref : sg_p;
            DeviceBuffer&     wsm = ref ? ws_m_ref : ws_m_p;
            DeviceBuffer&     wss = ref ? ws_s_ref : ws_s_p;
            W4SharedFusedArgs a{};
            a.gate_w        = g.w;
            a.up_w          = u.w;
            a.down_w        = d.w;
            a.gate_inp_bf16 = d_gi.dev_ptr();
            a.sg_f32        = sg.dev_ptr();
            a.y_out_bf16    = tp1 ? yb.dev_ptr() : nullptr;
            a.ws            = wss.dev_ptr();
            a.ws_bytes      = sh_ws_b;
            if (pre) (void)launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), wsm.dev_ptr(), M, topk, mo.gv, mo.uv, mo.dv);
            launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), wsm.dev_ptr(), M,
                                     topk, true, 4u, nullptr, 0u, pre, &a, done);
            if (!*done) {
                launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(),
                                                sg.dev_ptr(), y.dev_ptr(), d_dnv.dev_ptr(), wss.dev_ptr(), M, 4u, true, a.y_out_bf16);
            }
        };
        auto poison = [&](bool ref) {
            CHECK_OK(gpu.st->memset_async((ref ? y_ref : y_p).view(), 0xA5, y_b));
            CHECK_OK(gpu.st->memset_async((ref ? yb_ref : yb_p).view(), 0xA5, yb_b));
            CHECK_OK(gpu.st->memset_async((ref ? sg_ref : sg_p).view(), 0xA5, 256u));
        };
        auto cmp = [&](uint32_t M, bool tp1) -> size_t {
            size_t dd = p24w3_diff(p24w3_bits(y_p, size_t(M) * N, true), p24w3_bits(y_ref, size_t(M) * N, true));
            if (tp1) dd += p24w3_diff(p24w3_bits(yb_p, size_t(M) * N, false), p24w3_bits(yb_ref, size_t(M) * N, false));
            dd += p24w3_diff(dl<uint32_t>(sg_p.view(), M), dl<uint32_t>(sg_ref.view(), M));
            tail_bad += p24w3_canary_bad(y_p, uint64_t(M) * N * 4u, kTailW * 4u, 0xA5u);
            tail_bad += p24w3_canary_bad(yb_p, uint64_t(M) * N * 2u, kTailW * 2u, 0xA5u);
            hdr_bad += p24w3_canary_bad(ws_m_p, 0u, hdr_b, 0u) + p24w3_canary_bad(ws_m_ref, 0u, hdr_b, 0u);
            hdr_bad += p24w3_canary_bad(ws_s_p, 0u, 1024u, 0u) + p24w3_canary_bad(ws_s_ref, 0u, 1024u, 0u);
            return dd;
        };

        struct Arm {
            int w2, nb4;
        };
        const Arm arms[] = {{1, 1}, {2, 2}, {1, 2}};
        for (const uint32_t M : {2u, 4u, 8u, 16u}) {
            const uint32_t P = M * topk;
            for (const bool tp1 : {true, false}) {
                for (const bool pre : {false, true}) {
                    pin(0, 0);
                    poison(true);
                    bool done_ref = false;
                    run(true, M, tp1, pre, &done_ref);
                    sync();
                    for (const Arm& a : arms) {
                        pin(a.w2, a.nb4);
                        poison(false);
                        bool           done = false;
                        const uint64_t c23  = p24w3_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23);
                        const uint64_t c22  = p24w3_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                        const uint64_t cw2  = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW2P24);
                        const uint64_t cnb4 = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW13Nb4P24);
                        run(false, M, tp1, pre, &done);
                        const size_t   dd   = cmp(M, tp1);
                        const uint64_t d23  = p24w3_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23) - c23;
                        const uint64_t d22  = p24w3_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) - c22;
                        const uint64_t dw2  = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW2P24) - cw2;
                        const uint64_t dnb4 = p24w3_cnt(Exl3W4A8P15Kernel::kDedupW13Nb4P24) - cnb4;
                        n_nb4 += dnb4;
                        const bool e_nb4 = p24w3_nb4_expected(a.nb4, P, I);
                        bool       bad   = (d23 != (done ? 1u : 0u)) || (d22 != (done ? 1u : 0u));
                        if (env_route_clean && (dw2 != 1u || dnb4 != (e_nb4 ? 1u : 0u))) bad = true;
                        const bool miss = env_route_clean && (!done || !done_ref);
                        if (dd != 0u || bad || miss) {
                            std::fprintf(stderr, "  FAIL p24w3 shared I=%u M=%u tp1=%d pre=%d w2=%d nb4=%d diff=%zu done=%d/%d dw2=%llu dnb4=%llu\n",
                                         I, M, tp1 ? 1 : 0, pre ? 1 : 0, a.w2, a.nb4, dd, done ? 1 : 0, done_ref ? 1 : 0,
                                         static_cast<unsigned long long>(dw2), static_cast<unsigned long long>(dnb4));
                        }
                        d_arm += dd;
                        cnt_bad += bad ? 1u : 0u;
                        co_miss += miss ? 1u : 0u;
                        ++n_cases;
                    }
                }
            }
        }

        // HipGraph: router-dedup tables + `moe_p22(dedup_precomputed, shared)` with both P24 knobs on (TP = 1, M = 8), 3 replays.
        {
            constexpr uint32_t kM = 8u;
            pin(1, 1);
            W4SharedFusedArgs a{};
            a.gate_w        = g.w;
            a.up_w          = u.w;
            a.down_w        = d.w;
            a.gate_inp_bf16 = d_gi.dev_ptr();
            a.sg_f32        = sg_p.dev_ptr();
            a.y_out_bf16    = yb_p.dev_ptr();
            a.ws            = ws_s_p.dev_ptr();
            a.ws_bytes      = sh_ws_b;
            bool                          done_cap = false;
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            (void)launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), ws_m_p.dev_ptr(), kM, topk, mo.gv, mo.uv, mo.dv);
            launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y_p.dev_ptr(),
                                     ws_m_p.dev_ptr(), kM, topk, true, 4u, nullptr, 0u, true, &a, &done_cap);
            if (!done_cap) {
                launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(),
                                                sg_p.dev_ptr(), y_p.dev_ptr(), d_dnv.dev_ptr(), ws_s_p.dev_ptr(), kM, 4u, true, a.y_out_bf16);
            }
            CHECK_OK(gpu.st->end_capture(&exec));
            if (env_route_clean) CHECK(done_cap);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                    const auto nx   = rand_bf16(r, size_t(kM) * K, 0.85);
                    const auto nids = p24w3_decode_ids(kM, topk, E, 11u + rep);
                    const auto nwts = p24w3_wts(nids.size(), topk, 6u + rep);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    poison(false);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    pin(0, 0);
                    poison(true);
                    bool done_ref = false;
                    run(true, kM, true, true, &done_ref);
                    const size_t dd = cmp(kM, true);
                    if (dd != 0u) std::fprintf(stderr, "  FAIL p24w3 shared graph I=%u replay %u diff=%zu\n", I, rep, dd);
                    d_graph += dd;
                }
            }
        }
        p24w3_reset_hooks();
    }
    CHECK(d_arm == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(hdr_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(co_miss == 0u);
    if (env_route_clean) CHECK(n_nb4 > 0u);
    std::printf("  ok   p24w3 moe shared co-dispatch (P24 == P23) diff=%zu graph_diff=%zu counter_mismatch=%zu hdr_nonzero=%zu tail_bad=%zu "
                "co_miss=%zu nb4_launches=%zu cases=%zu\n",
                d_arm, d_graph, cnt_bad, hdr_bad, tail_bad, co_miss, n_nb4, n_cases);
}

// ---------------------------------------------------------------------------------------------------------------
// (P24-3) PF_DENSE_U4_P24: interleaved reconstruct layout + `dense_i8_gemm_u4_p24`
// ---------------------------------------------------------------------------------------------------------------
inline void p24w3_prefill_dense(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t kMmax = 1064u;
    constexpr uint64_t kTailB = 4096u;
    size_t             d_total = 0u, cnt_bad = 0u, tail_bad = 0u, nonfinite = 0u, n_cases = 0u, d_graph = 0u;
    uint64_t           n_u4 = 0u;
    struct Cfg {
        uint32_t K, N, kb;
    };
    const Cfg cfgs[] = {{2048u, 2048u, 4u}, {2048u, 512u, 6u}, {4096u, 256u, 4u}, {4096u, 2048u, 6u}};
    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        P24w3Lin       w;
        p24w3_make_lin(r, w, K, N, cf.kb, kExl3CodebookMul24);
        DeviceBuffer   d_x   = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
        const uint64_t ws_b  = exl3_w4a8_dense_ws_bytes(kMmax, K, N);
        DeviceBuffer   d_ws  = dalloc(ws_b + kTailB);
        const uint64_t y_b   = uint64_t(kMmax) * N * 4u + kTailB;
        DeviceBuffer   d_y   = dalloc(y_b);
        for (const uint64_t cols : {uint64_t(N), uint64_t(256u)}) { // 1 chunk / 256-column chunks (multi-chunk when N > 256)
            const uint64_t rs_b    = uint64_t(K) * cols;
            DeviceBuffer   d_rs    = dalloc(rs_b + kTailB, false);
            const uint32_t chunk_n = static_cast<uint32_t>(std::min<uint64_t>(N, cols));
            // arm 0 = P19 (U4 = 0), 1 = U4, 2 = U4 + P23 pin, 3 = U4 + P20 pin, 4 = U4 + P21 pin; route 0 = `dense_recon`, 1 = `preq` + `dense_preq`.
            auto pin = [&](int arm) {
                p24w3_reset_hooks();
                exl3_w4a8_set_pf_dense_u4_p24_override_for_test(arm == 0 ? 0 : 1);
                exl3_w4a8_set_recon_i8_w16_override_for_test(1);
                exl3_w4a8_set_recon_i8_min_m_override_for_test(64);
                exl3_w4a8_set_dense_pf_p19_override_for_test(1);
                exl3_w4a8_set_pf_dense_p23_override_for_test(arm == 2 ? 1 : 0);
                exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(arm == 3 ? 1 : 0);
                exl3_w4a8_set_dense_occ_p21_override_for_test(arm == 4 ? 1 : 0);
            };
            for (const uint32_t M : {64u, 65u, 256u, 513u, 1024u, 1064u}) {
                for (const int route : {0, 1}) {
                    if (route == 1 && cols != N) continue; // the in-workspace scratch has its own (single-chunk here) width
                    const uint32_t eff_chunk = (route == 0) ? chunk_n : N;
                    const uint32_t n_chunks  = (N + eff_chunk - 1u) / eff_chunk;
                    for (const bool f32 : {true, false}) {
                        std::vector<uint32_t> y0;
                        for (int arm = 0; arm < 5; ++arm) {
                            pin(arm);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, y_b));
                            CHECK_OK(gpu.st->memset_async(d_ws.view(ws_b, kTailB), 0x5C, kTailB));
                            CHECK_OK(gpu.st->memset_async(d_rs.view(rs_b, kTailB), 0x5C, kTailB));
                            const uint64_t c_u4 = p24w3_cnt(Exl3W4A8P15Kernel::kPfDenseU4P24);
                            const uint64_t c19  = p24w3_cnt(Exl3W4A8P15Kernel::kDenseI8GemmP19);
                            if (route == 0) {
                                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, M, f32,
                                                             4u, false);
                            } else {
                                launch_exl3_w4a8_preq(st, d_x.dev_ptr(), w.w.suh_f16, d_ws.dev_ptr(), M, K, /*need_sum_a=*/false);
                                launch_exl3_w4a8_dense_preq(st, w.w, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                            }
                            auto           y   = p24w3_bits(d_y, size_t(M) * N, f32);
                            const uint64_t du4 = p24w3_cnt(Exl3W4A8P15Kernel::kPfDenseU4P24) - c_u4;
                            const uint64_t d19 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseI8GemmP19) - c19;
                            tail_bad += p24w3_canary_bad(d_y, uint64_t(M) * N * (f32 ? 4u : 2u), kTailB / 2u, 0xA5u);
                            tail_bad += p24w3_canary_bad(d_ws, ws_b, kTailB, 0x5Cu);
                            if (route == 0) tail_bad += p24w3_canary_bad(d_rs, rs_b, kTailB, 0x5Cu);
                            // Expected U4 chunks: arm 1 every chunk; arm 2 the chunks NOT taken by P23 (`M >= 1024` and >= 64 BM = 256 groups).
                            uint64_t e_u4 = 0u;
                            if (arm == 1) e_u4 = n_chunks;
                            if (arm == 2) {
                                for (uint32_t nb = 0u; nb < N; nb += eff_chunk) {
                                    const uint32_t cur_nb = std::min<uint32_t>(eff_chunk, N - nb) / 128u;
                                    const bool     p23    = M >= 1024u && uint64_t(cur_nb) * ((M + 255u) / 256u) >= 64u;
                                    e_u4 += p23 ? 0u : 1u;
                                }
                            }
                            n_u4 += du4;
                            if (du4 != e_u4 || d19 != n_chunks) {
                                std::fprintf(stderr, "  FAIL p24w3 dense counters K=%u N=%u M=%u cols=%llu route=%d arm=%d u4=%llu/%llu p19=%llu/%u\n",
                                             K, N, M, static_cast<unsigned long long>(cols), route, arm, static_cast<unsigned long long>(du4),
                                             static_cast<unsigned long long>(e_u4), static_cast<unsigned long long>(d19), n_chunks);
                                ++cnt_bad;
                            }
                            if (arm == 0) {
                                if (f32) {
                                    for (uint32_t b : y) nonfinite += std::isfinite(bits_f32(b)) ? 0u : 1u;
                                }
                                y0 = std::move(y);
                                continue;
                            }
                            const size_t d = p24w3_diff(y, y0);
                            if (d != 0u) {
                                std::fprintf(stderr, "  FAIL p24w3 dense K=%u N=%u M=%u cols=%llu route=%d f32=%d arm=%d diff=%zu\n", K, N, M,
                                             static_cast<unsigned long long>(cols), route, f32 ? 1 : 0, arm, d);
                            }
                            d_total += d;
                            ++n_cases;
                        }
                    }
                }
            }
            // HipGraph: the U4 multi-chunk recon captured once, 3 replays with mutated activations == eager P19.
            if (cols == 256u && N > 256u) {
                constexpr uint32_t kM = 513u;
                pin(1);
                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, kM, true, 4u, false);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                        const auto nx = rand_bf16(r, size_t(kM) * K, 0.85);
                        upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        const auto yg = p24w3_bits(d_y, size_t(kM) * N, true);
                        pin(0);
                        launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, kM, true, 4u,
                                                     false);
                        const size_t dd = p24w3_diff(yg, p24w3_bits(d_y, size_t(kM) * N, true));
                        if (dd != 0u) std::fprintf(stderr, "  FAIL p24w3 dense graph K=%u N=%u replay %u diff=%zu\n", K, N, rep, dd);
                        d_graph += dd;
                    }
                }
            }
        }
        p24w3_reset_hooks();
    }
    CHECK(d_total == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfinite == 0u);
    CHECK(n_u4 > 0u);
    std::printf("  ok   p24w3 prefill dense (PF_DENSE_U4_P24 == P19 == P20 / P21 / P23 pins) diff=%zu graph_diff=%zu counter_mismatch=%zu "
                "tail_bad=%zu nonfinite=%zu u4_chunks=%llu cases=%zu\n",
                d_total, d_graph, cnt_bad, tail_bad, nonfinite, static_cast<unsigned long long>(n_u4), n_cases);
}

// ---------------------------------------------------------------------------------------------------------------
// (P24-4) DENSE_BM16_P24: paired column blocks in the fused bm16 single-target / multi routes
// ---------------------------------------------------------------------------------------------------------------
inline void p24w3_pin_bm16(int p24, int w13) {
    p24w3_reset_hooks();
    exl3_w4a8_set_dense_bm16_p24_override_for_test(p24);
    exl3_w4a8_set_bm16_w13_override_for_test(w13);
    exl3_w4a8_set_atomic_sk_override_for_test(2);
    exl3_w4a8_set_multi_override_for_test(1);
    exl3_w4a8_set_multi_fused_override_for_test(2);
    exl3_w4a8_set_multi_mixed_p21_override_for_test(1);
    exl3_w4a8_set_bm16_fused_override_for_test(0);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(0);
    exl3_w4a8_set_bm16_nosk_n_override_for_test(0);
}

inline void p24w3_dense_bm16(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t kMmax = 16u;
    constexpr uint64_t kTailB = 1024u;
    const bool         env_clean = p24w3_env_unset("MAGNETO_EXL3_W4A8_SK") && p24w3_env_unset("MAGNETO_EXL3_W4A8_BM16_PF");
    size_t d_single = 0u, d_multi = 0u, d_rows = 0u, d_poison = 0u, d_graph = 0u, cnt_bad = 0u, done_bad = 0u, tail_bad = 0u, n_cases = 0u;
    uint64_t n_p24 = 0u;

    // ---- single target (`launch_exl3_w4a8_dense`, P21 (c) route) ----
    struct SCfg {
        uint32_t K, N, kb;
    };
    const SCfg scfgs[] = {{2048u, 2048u, 4u}, {4096u, 2048u, 6u}, {2048u, 384u, 4u}, {4096u, 4096u, 4u}, {2048u, 256u, 6u}};
    for (const SCfg& cf : scfgs) {
        const uint32_t K = cf.K, N = cf.N, nbk = N >> 7;
        P24w3Lin       w;
        p24w3_make_lin(r, w, K, N, cf.kb, kExl3CodebookMul24);
        DeviceBuffer   d_x  = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
        const uint64_t ws_b = exl3_w4a8_dense_ws_bytes(kMmax, K, N);
        DeviceBuffer   d_ws = dalloc(ws_b);
        const uint64_t y_b  = uint64_t(kMmax) * N * 4u + kTailB;
        DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), y_row = dalloc(uint64_t(N) * 4u + kTailB);
        const auto     xoff  = [&](uint32_t row) -> const void* { return static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(row) * K * 2u; };
        for (const int w13 : {0, 1}) {
            for (const uint32_t M : {2u, 4u, 7u, 8u, 15u, 16u}) {
                for (const bool f32 : {true, false}) {
                    p24w3_pin_bm16(0, w13);
                    CHECK_OK(gpu.st->memset_async(y_ref.view(), 0xA5, y_b));
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w.w, y_ref.dev_ptr(), d_ws.dev_ptr(), M, f32, 2u, false);
                    const auto y0 = p24w3_bits(y_ref, size_t(M) * N, f32);
                    for (const int mode : {1, 2}) {
                        p24w3_pin_bm16(mode, w13);
                        CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
                        const uint64_t c24 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseBm16P24);
                        const uint64_t c21 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseFusedP21);
                        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w.w, y_p.dev_ptr(), d_ws.dev_ptr(), M, f32, 2u, false);
                        const auto     y   = p24w3_bits(y_p, size_t(M) * N, f32);
                        const uint64_t d24 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseBm16P24) - c24;
                        const uint64_t d21 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseFusedP21) - c21;
                        tail_bad += p24w3_canary_bad(y_p, uint64_t(M) * N * (f32 ? 4u : 2u), kTailB, 0xA5u);
                        done_bad += p24w3_canary_bad(d_ws, 0u, 1024u, 0u);
                        n_p24 += d24;
                        // mode 1: every call with >= 2 column blocks pairs; mode 2: at most one paired launch. Both keep counting P21.
                        const bool bad = d24 > 1u || (env_clean && (d21 != 1u || (mode == 1 && d24 != (nbk >= 2u ? 1u : 0u))));
                        if (bad) {
                            std::fprintf(stderr, "  FAIL p24w3 bm16 single counters K=%u N=%u M=%u w13=%d mode=%d p24=%llu p21=%llu\n", K, N, M,
                                         w13, mode, static_cast<unsigned long long>(d24), static_cast<unsigned long long>(d21));
                            ++cnt_bad;
                        }
                        const size_t d = p24w3_diff(y, y0);
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL p24w3 bm16 single K=%u N=%u M=%u w13=%d mode=%d f32=%d diff=%zu\n", K, N, M, w13, mode,
                                         f32 ? 1 : 0, d);
                        }
                        d_single += d;
                        ++n_cases;
                    }
                    // Poisoned workspaces (0x5A / 0xFF: counters sanitized at entry) give the same bits; then a clean call re-zeroes `done[]`.
                    if (w13 == 0 && f32 && (M == 8u || M == 16u)) {
                        for (const uint8_t pat : {uint8_t(0x5Au), uint8_t(0xFFu)}) {
                            p24w3_pin_bm16(1, 0);
                            CHECK_OK(gpu.st->memset_async(d_ws.view(), pat, ws_b));
                            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w.w, y_p.dev_ptr(), d_ws.dev_ptr(), M, true, 2u, false);
                            d_poison += p24w3_diff(p24w3_bits(y_p, size_t(M) * N, true), y0);
                        }
                        CHECK_OK(gpu.st->memset_async(d_ws.view(), 0, ws_b));
                    }
                    // rows_exact: row m of the paired M = 8 call == the M = 1 call on row m.
                    if (w13 == 0 && f32 && M == 8u) {
                        p24w3_pin_bm16(1, 0);
                        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w.w, y_p.dev_ptr(), d_ws.dev_ptr(), M, true, 2u, false);
                        const auto full = p24w3_bits(y_p, size_t(M) * N, true);
                        for (uint32_t m = 0u; m < M; ++m) {
                            launch_exl3_w4a8_dense(st, xoff(m), w.w, y_row.dev_ptr(), d_ws.dev_ptr(), 1u, true, 2u, false);
                            d_rows += p24w3_diff(p24w3_bits(y_row, N, true),
                                                 std::vector<uint32_t>(full.begin() + static_cast<ptrdiff_t>(size_t(m) * N),
                                                                       full.begin() + static_cast<ptrdiff_t>(size_t(m + 1u) * N)));
                        }
                    }
                }
            }
        }
        p24w3_reset_hooks();
    }

    // ---- multi target (`launch_exl3_w4a8_dense_multi`): uniform + mixed `k_bits` ----
    struct MCfg {
        uint32_t K, count;
        uint32_t N[4], kb[4];
        bool     mixed;
    };
    const MCfg mcfgs[] = {
        {2048u, 3u, {2048u, 512u, 512u, 0u}, {4u, 4u, 4u, 0u}, false},       // GQA-like uniform (Q / K / V)
        {2048u, 4u, {2048u, 256u, 256u, 128u}, {4u, 6u, 6u, 4u}, true},      // GQA mixed k_bits incl. a 1-column-block target
        {4096u, 2u, {384u, 384u, 0u, 0u}, {6u, 6u, 0u, 0u}, false},          // odd column blocks per target (3 + 3)
        {2048u, 2u, {4096u, 4096u, 0u, 0u}, {4u, 4u, 0u, 0u}, false},        // GDN-like: 64 column blocks -> SK = 1
    };
    for (const MCfg& cf : mcfgs) {
        const uint32_t K = cf.K;
        P24w3Lin       ws_lin[4];
        uint32_t       max_n = 0u;
        for (uint32_t t = 0u; t < cf.count; ++t) {
            p24w3_make_lin(r, ws_lin[t], K, cf.N[t], cf.kb[t], kExl3CodebookMul24);
            max_n = std::max(max_n, cf.N[t]);
        }
        DeviceBuffer   d_x  = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
        const uint64_t ws_b = exl3_w4a8_dense_ws_bytes(kMmax, K, max_n);
        DeviceBuffer   d_ws = dalloc(ws_b);
        DeviceBuffer   y_ref[4], y_p[4];
        for (uint32_t t = 0u; t < cf.count; ++t) {
            y_ref[t] = dalloc(uint64_t(kMmax) * cf.N[t] * 4u + kTailB);
            y_p[t]   = dalloc(uint64_t(kMmax) * cf.N[t] * 4u + kTailB);
        }
        auto f32_of = [&](uint32_t t) { return (t & 1u) == 0u; }; // targets alternate F32 / BF16 outputs
        auto run_multi = [&](bool ref, uint32_t M) {
            Exl3W4A8MultiTarget tg[4];
            for (uint32_t t = 0u; t < cf.count; ++t) {
                tg[t].w          = ws_lin[t].w;
                tg[t].y_out      = (ref ? y_ref[t] : y_p[t]).dev_ptr();
                tg[t].out_is_f32 = f32_of(t);
            }
            launch_exl3_w4a8_dense_multi(st, d_x.dev_ptr(), tg, cf.count, d_ws.dev_ptr(), M, 2u, false);
        };
        auto outs = [&](bool ref, uint32_t M) {
            std::vector<uint32_t> o;
            for (uint32_t t = 0u; t < cf.count; ++t) {
                const auto b = p24w3_bits(ref ? y_ref[t] : y_p[t], size_t(M) * cf.N[t], f32_of(t));
                o.insert(o.end(), b.begin(), b.end());
            }
            return o;
        };
        for (const uint32_t M : {2u, 4u, 8u, 16u}) {
            p24w3_pin_bm16(0, 0);
            for (uint32_t t = 0u; t < cf.count; ++t) CHECK_OK(gpu.st->memset_async(y_ref[t].view(), 0xA5, uint64_t(kMmax) * cf.N[t] * 4u + kTailB));
            const uint64_t m0 = exl3_w4a8_multi_launch_count_for_test();
            const uint64_t f0 = p24w3_cnt(Exl3W4A8P15Kernel::kMultiFused);
            const uint64_t x0 = p24w3_cnt(Exl3W4A8P15Kernel::kMultiMixedP21);
            run_multi(true, M);
            const auto     o0  = outs(true, M);
            const uint64_t dm0 = exl3_w4a8_multi_launch_count_for_test() - m0;
            const uint64_t df0 = p24w3_cnt(Exl3W4A8P15Kernel::kMultiFused) - f0;
            const uint64_t dx0 = p24w3_cnt(Exl3W4A8P15Kernel::kMultiMixedP21) - x0;
            for (const int mode : {1, 2}) {
                p24w3_pin_bm16(mode, 0);
                for (uint32_t t = 0u; t < cf.count; ++t) CHECK_OK(gpu.st->memset_async(y_p[t].view(), 0xA5, uint64_t(kMmax) * cf.N[t] * 4u + kTailB));
                const uint64_t m1 = exl3_w4a8_multi_launch_count_for_test();
                const uint64_t f1 = p24w3_cnt(Exl3W4A8P15Kernel::kMultiFused);
                const uint64_t x1 = p24w3_cnt(Exl3W4A8P15Kernel::kMultiMixedP21);
                const uint64_t c1 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseBm16P24);
                run_multi(false, M);
                const auto     o   = outs(false, M);
                const uint64_t d24 = p24w3_cnt(Exl3W4A8P15Kernel::kDenseBm16P24) - c1;
                n_p24 += d24;
                for (uint32_t t = 0u; t < cf.count; ++t) {
                    tail_bad += p24w3_canary_bad(y_p[t], uint64_t(M) * cf.N[t] * (f32_of(t) ? 4u : 2u), kTailB, 0xA5u);
                }
                done_bad += p24w3_canary_bad(d_ws, 0u, 1024u, 0u);
                const bool bad = (exl3_w4a8_multi_launch_count_for_test() - m1) != dm0 || (p24w3_cnt(Exl3W4A8P15Kernel::kMultiFused) - f1) != df0 ||
                                 (p24w3_cnt(Exl3W4A8P15Kernel::kMultiMixedP21) - x1) != dx0 || d24 > 1u ||
                                 (env_clean && mode == 1 && d24 != (df0 == 1u ? 1u : 0u)) || (env_clean && df0 != 1u);
                if (bad) {
                    std::fprintf(stderr, "  FAIL p24w3 bm16 multi counters K=%u count=%u mixed=%d M=%u mode=%d p24=%llu fused=%llu\n", K, cf.count,
                                 cf.mixed ? 1 : 0, M, mode, static_cast<unsigned long long>(d24), static_cast<unsigned long long>(df0));
                    ++cnt_bad;
                }
                const size_t d = p24w3_diff(o, o0);
                if (d != 0u) {
                    std::fprintf(stderr, "  FAIL p24w3 bm16 multi K=%u count=%u mixed=%d M=%u mode=%d diff=%zu\n", K, cf.count, cf.mixed ? 1 : 0,
                                 M, mode, d);
                }
                d_multi += d;
                ++n_cases;
            }
        }
        // HipGraph: the paired multi launch (mode 1, M = 8) captured once, 3 replays with mutated activations == eager P23.
        if (cf.mixed) {
            constexpr uint32_t kM = 8u;
            p24w3_pin_bm16(1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            run_multi(false, kM);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                    const auto nx = rand_bf16(r, size_t(kM) * K, 0.85);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto og = outs(false, kM);
                    p24w3_pin_bm16(0, 0);
                    run_multi(true, kM);
                    const size_t dd = p24w3_diff(og, outs(true, kM));
                    if (dd != 0u) std::fprintf(stderr, "  FAIL p24w3 bm16 multi graph replay %u diff=%zu\n", rep, dd);
                    d_graph += dd;
                    done_bad += p24w3_canary_bad(d_ws, 0u, 1024u, 0u);
                }
            }
        }
        p24w3_reset_hooks();
    }
    CHECK(d_single == 0u);
    CHECK(d_multi == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_poison == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(done_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(n_p24 > 0u);
    std::printf("  ok   p24w3 dense bm16 (DENSE_BM16_P24 == P23) single_diff=%zu multi_diff=%zu rows_exact_diff=%zu poison_diff=%zu graph_diff=%zu "
                "counter_mismatch=%zu done_nonzero=%zu tail_bad=%zu p24_launches=%llu cases=%zu\n",
                d_single, d_multi, d_rows, d_poison, d_graph, cnt_bad, done_bad, tail_bad, static_cast<unsigned long long>(n_p24), n_cases);
}

[[maybe_unused]] void run_p24_w3_exl3_tests() {
    std::printf("[p24-w3] EXL3 W4A8: dedup MoE w2 / w13 (NB4) + PF_DENSE_U4 + DENSE_BM16 pairs (0-bit-diff vs P23)...\n");
    Rng                  r(24003);
    const P24w3HookGuard hook_guard{};
    p24w3_knobs();
    p24w3_moe_standalone(r);
    p24w3_moe_shared(r);
    p24w3_prefill_dense(r);
    p24w3_dense_bm16(r);
    p24w3_reset_hooks();
    std::printf("[p24-w3] done\n");
}

[[maybe_unused]] void p24w3_exl3_test() { run_p24_w3_exl3_tests(); }
