// models/qwen4/tests/test_p27b_exl3_pf.inc — Phase 27 [P27-B] EXL3 W4A8 prefill squeeze (GPU): `MAGNETO_EXL3_W4A8_DENSE_PF_P27` (BN = 256 U4
// reconstruct-once GEMM + stall-padded U4 grids) and `MAGNETO_EXL3_W4A8_MOE_PF_P27` (bitmask: w13 / w2 `kP27` epilogue, `rot_quant_2048_p27`,
// `combine_bf16_p27`). Every P27 route is 0-bit-diff vs the route it replaces, so every check below is BITWISE against the P27 = 0 arm.
//
// Wiring (`models/qwen4/tests/test_qwen4_exl3_gpu.cpp`, 2 lines):
//   #include "test_p27b_exl3_pf.inc"      // after `#include "test_p25_w4_exl3_kb3.inc"`, INSIDE the anonymous namespace
//   p27b_exl3_pf_gpu_test();               // in `main()`, after `run_p25_w4_exl3_kb3_tests();`
//
// Textually included INSIDE the anonymous namespace of `test_qwen4_exl3_gpu.cpp` (uses only the harness: `gpu`, `CHECK` / `CHECK_OK`, `dalloc`
// / `dup` / `dl` / `upload_bytes` / `sync`, `Rng`, `rand_*`, `bits_f32`, `HipGraphExec`; no includes, no `main`, no namespaces; every helper
// here has a `p27b_` prefix). Entry point: `void p27b_exl3_pf_gpu_test();` (zero-argument).
//
//   (P27-0) Knobs: dense override / getter / mode round trips (-1 / 0 / 1 / 2 / clamp 9 -> 2), MoE bitmask (0 / 1 / 2 / 4 / 8 / 12 / 14 / clamp
//           99 -> 15, `sub_active`), env defaults (both 1) when unset, counter slots < kExl3W4A8P15KernelCount, `reset_*` hooks, and the RAII
//           guard restoring both overrides to -1.
//   (P27-1) Dense reconstruct-once (`launch_exl3_w4a8_dense_recon` + `launch_exl3_w4a8_preq` / `_dense_preq`): TP = 1 / TP = 2 (column- and
//           row-parallel) shapes K = 512 .. 4096, N = 384 .. 4096 (odd N / 128 tail), k_bits 3 (no recon route: P27 must not engage) / 4 / 5 / 6,
//           M = 16, 64, 256, 512, 1024, 2048, F32 + BF16, single- and multi-chunk scratch; arms P27 = 0 / 1 / 2 + explicit P20 / P21 pins;
//           exact counter predictions (`kPfDenseBn256P27`, `kPfDensePadP27`, `kPfDenseU4P24`, `kDenseI8GemmP19`, launch counter); canaries past
//           `y` / `dense_ws` / `recon_scratch`; row property (rows of M = 1024 == first rows of M = 2048 across BN = 256 / padded-U4 kernels);
//           HipGraph capture of a 2-chunk BN = 256 recon + 3 replays with mutated activations == eager P27 = 0.
//   (P27-2) Grouped prefill MoE (`launch_exl3_w4a8_moe_forward`, E = 32, topk = 8, K = 2048): uniform k_bits 3 AND 4 (TP = 1 I = 512 / N = 2048,
//           TP = 2 I = 256 / N = 1024) + mixed (4, 5, 6) N = 512, M = 16, 64, 256, 512, 1024, 2048, NON-UNIFORM skewed routing with 0-token
//           experts and dropped ids; BM = 128 at the production threshold (1024) and forced from M = 64; arms MOE_PF_P27 = 0 / 1 / 2 / 4 / 8 /
//           12 / 14 (every sub-route alone and combined); exact P27 counter predictions + pre-P27 counters (`kRotQP23`, `kCombineP23`,
//           `kMoeOrderP23`, `kMoeNoAtomic`) identical to the P27 = 0 arm; `int64` (M <= 64), `int32` + replay (MOE_I64 = 0) and `int64` mode 1 w2
//           passes; fused shared combine (F32 + BF16 shared input, `launch_exl3_w4a8_moe_forward_fused`); row-reversal equivariance; output tail
//           canaries; HipGraph capture (k_bits 3 and 4, M = 1024) + 3 replays with mutated x / ids / weights == eager P27 = 0.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p27b_reset_hooks() {
    exl3_w4a8_set_dense_pf_p27_override_for_test(-1);
    exl3_w4a8_moe_set_moe_pf_p27_override_for_test(-1);
    // dense routes
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(-1);
    exl3_w4a8_set_pf_dense_p23_override_for_test(-1);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(-1);
    exl3_w4a8_set_dense_occ_p21_override_for_test(-1);
    exl3_w4a8_set_dense_pf_p19_override_for_test(-1);
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(-1);
    exl3_w4a8_set_swizzle_w15_override_for_test(-1);
    // MoE routes
    exl3_w4a8_set_pf_moe_p23_override_for_test(-1);
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_opt_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_w10_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_w12_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_cache_override_for_test(-1);
    exl3_w4a8_moe_set_moe_8w_override_for_test(-1);
    exl3_w4a8_moe_set_bk32_override_for_test(-1);
    exl3_w4a8_moe_set_w13_w9_override_for_test(-1);
    exl3_w4a8_set_prefill_w8_override_for_test(-1);
    exl3_w4a8_moe_set_moe_pf_p19_override_for_test(-1);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
    exl3_w4a8_moe_set_combine_w12_override_for_test(-1);
    exl3_w4a8_moe_set_combine_fused_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
    exl3_w4a8_moe_set_recon_p22_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
}

struct P27bHookGuard {
    ~P27bHookGuard() { p27b_reset_hooks(); }
};

inline bool p27b_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

inline uint64_t p27b_cnt(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p27b_bits(const DeviceBuffer& y, size_t n, bool f32, uint64_t byte_off = 0u) {
    sync();
    if (f32) return dl<uint32_t>(y.view(byte_off, n * 4u), n);
    const auto            b = dl<uint16_t>(y.view(byte_off, n * 2u), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p27b_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// Number of bytes in `[off, off + bytes)` of `buf` that differ from `pattern`.
inline size_t p27b_canary_bad(const DeviceBuffer& buf, uint64_t off, uint64_t bytes, uint8_t pattern) {
    sync();
    const auto v = dl<uint8_t>(buf.view(off, bytes), static_cast<size_t>(bytes));
    size_t     n = 0u;
    for (uint8_t b : v) n += (b != pattern) ? 1u : 0u;
    return n;
}

inline size_t p27b_nonfinite(const std::vector<uint32_t>& f32_bits_v) {
    size_t n = 0u;
    for (uint32_t b : f32_bits_v) n += std::isfinite(bits_f32(b)) ? 0u : 1u;
    return n;
}

// ---------------------------------------------------------------------------------------------------------------
// (P27-0) knobs
// ---------------------------------------------------------------------------------------------------------------
inline void p27b_knobs() {
    {
        const P27bHookGuard g{};
        exl3_w4a8_set_dense_pf_p27_override_for_test(0);
        CHECK(exl3_w4a8_get_dense_pf_p27_override_for_test() == 0 && exl3_w4a8_dense_pf_p27_mode() == 0u);
        exl3_w4a8_set_dense_pf_p27_override_for_test(1);
        CHECK(exl3_w4a8_get_dense_pf_p27_override_for_test() == 1 && exl3_w4a8_dense_pf_p27_mode() == 1u);
        exl3_w4a8_set_dense_pf_p27_override_for_test(2);
        CHECK(exl3_w4a8_dense_pf_p27_mode() == 2u);
        exl3_w4a8_set_dense_pf_p27_override_for_test(9); // clamps to the maximum mode
        CHECK(exl3_w4a8_get_dense_pf_p27_override_for_test() == 9 && exl3_w4a8_dense_pf_p27_mode() == 2u);
        exl3_w4a8_set_dense_pf_p27_override_for_test(-7); // any negative value = env / default
        CHECK(exl3_w4a8_get_dense_pf_p27_override_for_test() == -1);

        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(0);
        CHECK(exl3_w4a8_moe_pf_p27_mode() == 0u);
        CHECK(!exl3_w4a8_moe_pf_p27_sub_active(2u) && !exl3_w4a8_moe_pf_p27_sub_active(4u) && !exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(1); // odd = all
        CHECK(exl3_w4a8_moe_pf_p27_sub_active(2u) && exl3_w4a8_moe_pf_p27_sub_active(4u) && exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(2);
        CHECK(exl3_w4a8_moe_pf_p27_sub_active(2u) && !exl3_w4a8_moe_pf_p27_sub_active(4u) && !exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(4);
        CHECK(!exl3_w4a8_moe_pf_p27_sub_active(2u) && exl3_w4a8_moe_pf_p27_sub_active(4u) && !exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(8);
        CHECK(!exl3_w4a8_moe_pf_p27_sub_active(2u) && !exl3_w4a8_moe_pf_p27_sub_active(4u) && exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(12);
        CHECK(!exl3_w4a8_moe_pf_p27_sub_active(2u) && exl3_w4a8_moe_pf_p27_sub_active(4u) && exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(14);
        CHECK(exl3_w4a8_moe_pf_p27_mode() == 14u && exl3_w4a8_moe_pf_p27_sub_active(2u) && exl3_w4a8_moe_pf_p27_sub_active(4u) &&
              exl3_w4a8_moe_pf_p27_sub_active(8u));
        exl3_w4a8_moe_set_moe_pf_p27_override_for_test(99); // clamps to 15 (odd = all)
        CHECK(exl3_w4a8_moe_get_moe_pf_p27_override_for_test() == 99 && exl3_w4a8_moe_pf_p27_mode() == 15u);
        // The guard restores -1 on scope exit.
    }
    CHECK(exl3_w4a8_get_dense_pf_p27_override_for_test() == -1);
    CHECK(exl3_w4a8_moe_get_moe_pf_p27_override_for_test() == -1);
    if (p27b_env_unset("MAGNETO_EXL3_W4A8_DENSE_PF_P27")) CHECK(exl3_w4a8_dense_pf_p27_mode() == 1u);
    if (p27b_env_unset("MAGNETO_EXL3_W4A8_MOE_PF_P27")) CHECK(exl3_w4a8_moe_pf_p27_mode() == 2u);
    for (Exl3W4A8P15Kernel k : {Exl3W4A8P15Kernel::kPfDenseBn256P27, Exl3W4A8P15Kernel::kPfDensePadP27, Exl3W4A8P15Kernel::kPfMoeP27,
                                Exl3W4A8P15Kernel::kMoeEpiP27, Exl3W4A8P15Kernel::kRotQP27, Exl3W4A8P15Kernel::kCombineP27}) {
        CHECK(static_cast<uint32_t>(k) < kExl3W4A8P15KernelCount);
        CHECK(static_cast<uint32_t>(k) > static_cast<uint32_t>(Exl3W4A8P15Kernel::kDenseBm16P24));
    }
    exl3_w4a8_reset_p27_launch_counts_for_test();
    CHECK(p27b_cnt(Exl3W4A8P15Kernel::kPfDenseBn256P27) == 0u && p27b_cnt(Exl3W4A8P15Kernel::kPfDensePadP27) == 0u);
    CHECK(p27b_cnt(Exl3W4A8P15Kernel::kPfMoeP27) == 0u && p27b_cnt(Exl3W4A8P15Kernel::kMoeEpiP27) == 0u);
    CHECK(p27b_cnt(Exl3W4A8P15Kernel::kRotQP27) == 0u && p27b_cnt(Exl3W4A8P15Kernel::kCombineP27) == 0u);
    CHECK(exl3_w4a8_get_dense_pf_p27_launches_for_test() == 0u && exl3_w4a8_moe_get_moe_pf_p27_launches_for_test() == 0u);
    exl3_w4a8_reset_dense_pf_p27_launches_for_test();
    exl3_w4a8_moe_reset_moe_pf_p27_launches_for_test();
    CHECK(exl3_w4a8_get_dense_pf_p27_launches_for_test() == 0u && exl3_w4a8_moe_get_moe_pf_p27_launches_for_test() == 0u);
    std::printf("  ok   p27b knobs (override / getter / clamp / bitmask sub-routes / env default / counter slots / reset / RAII -1)\n");
}

// ---------------------------------------------------------------------------------------------------------------
// (P27-1) dense reconstruct-once GEMM
// ---------------------------------------------------------------------------------------------------------------
struct P27bLin {
    DeviceBuffer   d_t, d_s, d_v;
    Exl3LinearView w{};
};

inline void p27b_make_lin(Rng& rng, P27bLin& l, uint32_t K, uint32_t N, uint32_t kb) {
    l.d_t = dup(rand_trellis(rng, K, N, kb));
    l.d_s = dup(rand_f16_signs(rng, K));
    l.d_v = dup(rand_f16_scales(rng, N, 0.05, 0.18));
    l.w   = Exl3LinearView{l.d_t.dev_ptr(), l.d_s.dev_ptr(), l.d_v.dev_ptr(), K, N, kb, kExl3CodebookMul24};
}

// The library's `w4_dense_bn256_p27_shape_ok` rule.
inline bool p27b_bn256_ok(uint32_t M, uint32_t cur_nb) {
    return cur_nb >= 2u && (cur_nb & 1u) == 0u && static_cast<uint64_t>(cur_nb >> 1) * ((M + 127u) / 128u) >= 128u;
}

// pin 0 = the P24 U4 route (P20 / P21 / P23 off), 1 = explicit P20 LDS-B pin, 2 = explicit P21 occupancy pin.
inline void p27b_pin_dense(int p27, int pin) {
    p27b_reset_hooks();
    exl3_w4a8_set_dense_pf_p27_override_for_test(p27);
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(1);
    exl3_w4a8_set_recon_i8_w16_override_for_test(1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(64);
    exl3_w4a8_set_dense_pf_p19_override_for_test(1);
    exl3_w4a8_set_pf_dense_p23_override_for_test(0);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(pin == 1 ? 1 : 0);
    exl3_w4a8_set_dense_occ_p21_override_for_test(pin == 2 ? 1 : 0);
}

struct P27bDenseCnt {
    uint64_t bn, pad, u4, p19, launches;
};

inline P27bDenseCnt p27b_dense_snap() {
    return P27bDenseCnt{p27b_cnt(Exl3W4A8P15Kernel::kPfDenseBn256P27), p27b_cnt(Exl3W4A8P15Kernel::kPfDensePadP27),
                        p27b_cnt(Exl3W4A8P15Kernel::kPfDenseU4P24), p27b_cnt(Exl3W4A8P15Kernel::kDenseI8GemmP19),
                        exl3_w4a8_get_dense_pf_p27_launches_for_test()};
}

inline void p27b_dense(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t kMmax  = 2048u;
    constexpr uint64_t kTailB = 4096u;
    size_t             d_total = 0u, cnt_bad = 0u, tail_bad = 0u, nonfinite = 0u, n_cases = 0u, d_graph = 0u, d_rows = 0u;
    uint64_t           n_bn = 0u, n_pad = 0u;
    struct Cfg {
        uint32_t    K, N, kb;
        const char* tag;
    };
    const Cfg cfgs[] = {
        {2048u, 2048u, 4u, "TP1 K2048 N2048 kb4"},       // GDN z / qkv slice, attention projections
        {2048u, 4096u, 5u, "TP1 K2048 N4096 kb5"},       // M = 1024 BN = 256 eligible (16 x 8 workgroups)
        {4096u, 1024u, 6u, "TP2-col K4096 N1024 kb6"},   // column-parallel shard (N halved)
        {1024u, 2048u, 4u, "TP2-row K1024 N2048 kb4"},   // row-parallel shard (K halved)
        {512u, 2048u, 6u, "shared-down K512 N2048 kb6"}, // 8 K chunks only
        {2048u, 512u, 4u, "shared-gu K2048 N512 kb4"},   // BN = 256 needs M >= 8192 -> padded U4
        {2048u, 384u, 4u, "odd K2048 N384 kb4"},         // N / 128 = 3 (odd): never BN = 256
        {2048u, 2048u, 3u, "kb3 K2048 N2048"},           // k_bits 3: no reconstruct-once route -> P27 never engages
    };
    const uint32_t Ms[] = {16u, 64u, 256u, 512u, 1024u, 2048u};

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        const bool     recon_kb = cf.kb != 3u;
        P27bLin        w;
        p27b_make_lin(r, w, K, N, cf.kb);
        DeviceBuffer   d_x  = dup(rand_bf16(r, size_t(kMmax) * K, 0.85));
        const uint64_t ws_b = exl3_w4a8_dense_ws_bytes(kMmax, K, N);
        DeviceBuffer   d_ws = dalloc(ws_b + kTailB);
        const uint64_t y_b  = uint64_t(kMmax) * N * 4u + kTailB;
        DeviceBuffer   d_y  = dalloc(y_b);
        std::vector<uint64_t> col_opts{uint64_t(N)};
        if (N > 2048u) col_opts.push_back(2048u); // 2 chunks of 16 blocks (BN = 256 eligible at M = 2048)
        if (N >= 768u) col_opts.push_back(384u);  // odd 3-block chunks (+ a shorter tail): always the padded U4 GEMM
        for (const uint64_t cols : col_opts) {
            const uint64_t rs_b    = uint64_t(K) * cols;
            DeviceBuffer   d_rs    = dalloc(rs_b + kTailB, false);
            const uint32_t chunk_n = static_cast<uint32_t>(std::min<uint64_t>(N, cols));
            for (const uint32_t M : Ms) {
                for (const int route : {0, 1}) { // 0 = `dense_recon` (caller scratch), 1 = `preq` + `dense_preq` (in-workspace scratch)
                    if (route == 1 && cols != N) continue;
                    const uint32_t eff_chunk = (route == 0) ? chunk_n : N;
                    const bool     recon_on  = recon_kb && M >= 64u;
                    const bool     f32_list[2] = {true, false};
                    const size_t   n_f32       = (M == 64u || M == 2048u) ? 2u : 1u; // both dtypes at the ends, else alternate
                    for (size_t fi = 0u; fi < n_f32; ++fi) {
                        const bool f32 = (n_f32 == 2u) ? f32_list[fi] : ((M / 256u) % 2u == 0u);
                        std::vector<uint32_t> y0;
                        const int             n_arms = (M == 1024u) ? 5 : 3; // explicit P20 / P21 pins at M = 1024
                        for (int arm = 0; arm < n_arms; ++arm) {
                            const int p27 = (arm <= 2) ? arm : 1;      // arms 3 / 4: P27 = 1 under the P20 / P21 pins
                            const int pin = (arm <= 2) ? 0 : (arm - 2); // 1 = P20, 2 = P21
                            p27b_pin_dense(p27, pin);
                            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, y_b));
                            CHECK_OK(gpu.st->memset_async(d_ws.view(ws_b, kTailB), 0x5C, kTailB));
                            CHECK_OK(gpu.st->memset_async(d_rs.view(rs_b, kTailB), 0x5C, kTailB));
                            const P27bDenseCnt c0 = p27b_dense_snap();
                            if (route == 0) {
                                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, M, f32,
                                                             4u, false);
                            } else {
                                launch_exl3_w4a8_preq(st, d_x.dev_ptr(), w.w.suh_f16, d_ws.dev_ptr(), M, K, /*need_sum_a=*/false);
                                launch_exl3_w4a8_dense_preq(st, w.w, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
                            }
                            auto               y  = p27b_bits(d_y, size_t(M) * N, f32);
                            const P27bDenseCnt c1 = p27b_dense_snap();
                            tail_bad += p27b_canary_bad(d_y, uint64_t(M) * N * (f32 ? 4u : 2u), kTailB / 2u, 0xA5u);
                            tail_bad += p27b_canary_bad(d_ws, ws_b, kTailB, 0x5Cu);
                            if (route == 0) tail_bad += p27b_canary_bad(d_rs, rs_b, kTailB, 0x5Cu);
                            // Expected counters (the library's chunking + BN = 256 rule).
                            P27bDenseCnt e{0u, 0u, 0u, 0u, 0u};
                            if (recon_on) {
                                for (uint32_t nb = 0u; nb < N; nb += eff_chunk) {
                                    const uint32_t cur_nb = std::min<uint32_t>(eff_chunk, N - nb) / 128u;
                                    e.p19 += 1u;
                                    if (pin != 0) continue; // P20 / P21: neither the U4 route nor P27
                                    e.u4 += 1u;
                                    if (p27 == 0) continue;
                                    e.launches += 1u;
                                    if (p27 == 1 && p27b_bn256_ok(M, cur_nb)) e.bn += 1u;
                                    else                                      e.pad += 1u;
                                }
                            }
                            const P27bDenseCnt d{c1.bn - c0.bn, c1.pad - c0.pad, c1.u4 - c0.u4, c1.p19 - c0.p19, c1.launches - c0.launches};
                            n_bn += d.bn;
                            n_pad += d.pad;
                            if (d.bn != e.bn || d.pad != e.pad || d.u4 != e.u4 || d.p19 != e.p19 || d.launches != e.launches) {
                                std::fprintf(stderr,
                                             "  FAIL p27b dense counters %s M=%u cols=%llu route=%d arm=%d bn=%llu/%llu pad=%llu/%llu u4=%llu/%llu "
                                             "p19=%llu/%llu launches=%llu/%llu\n",
                                             cf.tag, M, static_cast<unsigned long long>(cols), route, arm,
                                             static_cast<unsigned long long>(d.bn), static_cast<unsigned long long>(e.bn),
                                             static_cast<unsigned long long>(d.pad), static_cast<unsigned long long>(e.pad),
                                             static_cast<unsigned long long>(d.u4), static_cast<unsigned long long>(e.u4),
                                             static_cast<unsigned long long>(d.p19), static_cast<unsigned long long>(e.p19),
                                             static_cast<unsigned long long>(d.launches), static_cast<unsigned long long>(e.launches));
                                ++cnt_bad;
                            }
                            if (arm == 0) {
                                if (f32) nonfinite += p27b_nonfinite(y);
                                y0 = std::move(y);
                                continue;
                            }
                            const size_t dd = p27b_diff(y, y0);
                            if (dd != 0u) {
                                std::fprintf(stderr, "  FAIL p27b dense %s M=%u cols=%llu route=%d f32=%d arm=%d diff=%zu\n", cf.tag, M,
                                             static_cast<unsigned long long>(cols), route, f32 ? 1 : 0, arm, dd);
                            }
                            d_total += dd;
                            ++n_cases;
                        }
                    }
                }
            }
            // Row property: with P27 = 1 the rows of M = 1024 (padded U4 / BN = 256 by shape) == the first 1024 rows of M = 2048 (BN = 256 when
            // the chunk allows it): a row's result is independent of M and of the GEMM tile that produced it.
            if (recon_kb && cols == N) {
                p27b_pin_dense(1, 0);
                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, 2048u, true, 4u, false);
                const auto full = p27b_bits(d_y, size_t(1024u) * N, true);
                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, 1024u, true, 4u, false);
                d_rows += p27b_diff(p27b_bits(d_y, size_t(1024u) * N, true), full);
            }
            // HipGraph: the 2-chunk BN = 256 recon (M = 2048) captured once, 3 replays with mutated activations == eager P27 = 0.
            if (recon_kb && N > 2048u && cols == 2048u) {
                constexpr uint32_t kM = 2048u;
                p27b_pin_dense(1, 0);
                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, kM, false, 4u, false);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                        const auto nx = rand_bf16(r, size_t(kM) * K, 0.85);
                        upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                        const uint64_t b0 = p27b_cnt(Exl3W4A8P15Kernel::kPfDenseBn256P27);
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        CHECK(p27b_cnt(Exl3W4A8P15Kernel::kPfDenseBn256P27) == b0); // replay: no host-side work at all
                        const auto yg = p27b_bits(d_y, size_t(kM) * N, false);
                        p27b_pin_dense(0, 0);
                        launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), w.w, d_y.dev_ptr(), d_ws.dev_ptr(), d_rs.dev_ptr(), rs_b, kM, false, 4u,
                                                     false);
                        const size_t dd = p27b_diff(yg, p27b_bits(d_y, size_t(kM) * N, false));
                        if (dd != 0u) std::fprintf(stderr, "  FAIL p27b dense graph %s replay %u diff=%zu\n", cf.tag, rep, dd);
                        d_graph += dd;
                        p27b_pin_dense(1, 0);
                    }
                }
            }
        }
        p27b_reset_hooks();
    }
    CHECK(d_total == 0u);
    CHECK(d_rows == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfinite == 0u);
    CHECK(n_bn > 0u && n_pad > 0u); // both P27 dense kernels were exercised
    std::printf("  ok   p27b dense (DENSE_PF_P27 0 / 1 / 2 == P24 U4; P20 / P21 pins untouched) diff=%zu rows_diff=%zu graph_diff=%zu "
                "counter_mismatch=%zu tail_bad=%zu nonfinite=%zu bn256_chunks=%llu padded_chunks=%llu cases=%zu\n",
                d_total, d_rows, d_graph, cnt_bad, tail_bad, nonfinite, static_cast<unsigned long long>(n_bn),
                static_cast<unsigned long long>(n_pad), n_cases);
}

// ---------------------------------------------------------------------------------------------------------------
// (P27-2) grouped prefill MoE
// ---------------------------------------------------------------------------------------------------------------
struct P27bMoe {
    DeviceBuffer     d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView gv{}, uv{}, dv{};
};

// `n_uniq` distinct random trellis sets tiled over the E experts (per-matrix k_bits); `suh` / `svh` distinct per expert.
inline void p27b_make_moe(Rng& rng, P27bMoe& mo, uint32_t E, uint32_t n_uniq, uint32_t K, uint32_t I, uint32_t N, uint32_t kbg,
                          uint32_t kbu, uint32_t kbd) {
    const size_t          e_tg = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbg);
    const size_t          e_tu = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbu);
    const size_t          e_td = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kbd);
    std::vector<int16_t>  tgv(E * e_tg), tuv(E * e_tu), tdv(E * e_td);
    std::vector<uint16_t> gsuh(size_t(E) * K), usuh(size_t(E) * K), dsuh(size_t(E) * I);
    std::vector<uint16_t> gsvh(size_t(E) * I), usvh(size_t(E) * I), dsvh(size_t(E) * N);
    std::vector<std::vector<int16_t>> ug(n_uniq), uu(n_uniq), ud(n_uniq);
    for (uint32_t q = 0u; q < n_uniq; ++q) {
        ug[q] = rand_trellis(rng, K, I, kbg);
        uu[q] = rand_trellis(rng, K, I, kbu);
        ud[q] = rand_trellis(rng, I, N, kbd);
    }
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t q = (e * 7u + 3u) % n_uniq;
        std::copy(ug[q].begin(), ug[q].end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tg));
        std::copy(uu[q].begin(), uu[q].end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tu));
        std::copy(ud[q].begin(), ud[q].end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_td));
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
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kbg, kExl3CodebookMul24};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kbu, kExl3CodebookMul24};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kbd, kExl3CodebookMul24};
}

// NON-UNIFORM prefill routing: experts with `(e + salt) % 5 == 4` are dead (0 tokens); live experts are drawn with a squared-uniform skew
// (low live indices are hot: multi-tile experts next to 1-row experts), `topk` distinct experts per token, ~1 / 13 of the slots dropped (-1).
inline std::vector<int32_t> p27b_prefill_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
    std::vector<uint32_t> live;
    for (uint32_t e = 0u; e < E; ++e) {
        if ((e + salt) % 5u != 4u) live.push_back(e);
    }
    Rng                  g(0x27B0ULL + uint64_t(salt) * 7919ULL + M);
    std::vector<int32_t> ids(static_cast<size_t>(M) * topk);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < topk; ++k) {
            const size_t p    = static_cast<size_t>(m) * topk + k;
            int32_t      pick = -1;
            for (uint32_t attempt = 0u; attempt < 64u && pick < 0; ++attempt) {
                const double   u   = g.uni();
                const uint32_t idx = std::min<uint32_t>(static_cast<uint32_t>(u * u * double(live.size())), uint32_t(live.size()) - 1u);
                const int32_t  e   = static_cast<int32_t>(live[idx]);
                bool           dup_e = false;
                for (uint32_t j = 0u; j < k; ++j) dup_e = dup_e || (ids[static_cast<size_t>(m) * topk + j] == e);
                if (!dup_e) pick = e;
            }
            for (size_t li = 0u; li < live.size() && pick < 0; ++li) { // deterministic fallback: first unused live expert
                const int32_t e     = static_cast<int32_t>(live[li]);
                bool          dup_e = false;
                for (uint32_t j = 0u; j < k; ++j) dup_e = dup_e || (ids[static_cast<size_t>(m) * topk + j] == e);
                if (!dup_e) pick = e;
            }
            ids[p] = pick;
        }
        for (uint32_t k = 0u; k < topk; ++k) {
            if (g.u32() % 13u == 0u) ids[static_cast<size_t>(m) * topk + k] = -1; // dropped slot
        }
    }
    return ids;
}

inline std::vector<float> p27b_wts(size_t n, uint32_t topk, uint32_t salt) {
    std::vector<float> w(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t k = static_cast<uint32_t>(i % topk);
        w[i] = static_cast<float>((0.5 + 0.0625 * double((i + salt) % 7u)) * (1.0 + 0.25 * double(k)) / double(topk));
    }
    return w;
}

// Pins the grouped prefill route: P23 sub-routes on, every older opt-in off, BM = 128 from `bm128_min` rows, `MOE_I64` = `i64`.
inline void p27b_pin_moe(int p27, int bm128_min, int i64) {
    p27b_reset_hooks();
    exl3_w4a8_moe_set_moe_pf_p27_override_for_test(p27);
    exl3_w4a8_set_pf_moe_p23_override_for_test(1);
    exl3_w4a8_moe_set_bm128_override_for_test(bm128_min);
    exl3_w4a8_moe_set_rotq_opt_override_for_test(1);
    exl3_w4a8_moe_set_rotq_w10_override_for_test(0);
    exl3_w4a8_moe_set_rotq_w12_override_for_test(0);
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(0);
    exl3_w4a8_moe_set_rotq_cache_override_for_test(1);
    exl3_w4a8_moe_set_moe_8w_override_for_test(1);
    exl3_w4a8_moe_set_bk32_override_for_test(1);
    exl3_w4a8_moe_set_w13_w9_override_for_test(1);
    exl3_w4a8_set_prefill_w8_override_for_test(1);
    exl3_w4a8_moe_set_moe_pf_p19_override_for_test(1);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(0);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(0);
    exl3_w4a8_moe_set_combine_w12_override_for_test(0);
    exl3_w4a8_moe_set_combine_fused_override_for_test(1);
    exl3_w4a8_moe_set_noatomic_override_for_test(1);
    exl3_w4a8_moe_set_i64_override_for_test(i64);
    exl3_w4a8_moe_set_recon_p22_override_for_test(0);
    exl3_w4a8_moe_set_dedup_override_for_test(16);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
}

struct P27bMoeCnt {
    uint64_t rot, epi, cmb, pf, launches, rot23, cmb23, ord23, noat;
};

inline P27bMoeCnt p27b_moe_snap() {
    return P27bMoeCnt{p27b_cnt(Exl3W4A8P15Kernel::kRotQP27),     p27b_cnt(Exl3W4A8P15Kernel::kMoeEpiP27),
                      p27b_cnt(Exl3W4A8P15Kernel::kCombineP27),  p27b_cnt(Exl3W4A8P15Kernel::kPfMoeP27),
                      exl3_w4a8_moe_get_moe_pf_p27_launches_for_test(), p27b_cnt(Exl3W4A8P15Kernel::kRotQP23),
                      p27b_cnt(Exl3W4A8P15Kernel::kCombineP23),  p27b_cnt(Exl3W4A8P15Kernel::kMoeOrderP23),
                      p27b_cnt(Exl3W4A8P15Kernel::kMoeNoAtomic)};
}

inline P27bMoeCnt p27b_moe_delta(const P27bMoeCnt& a, const P27bMoeCnt& b) {
    return P27bMoeCnt{b.rot - a.rot,     b.epi - a.epi,     b.cmb - a.cmb,     b.pf - a.pf,    b.launches - a.launches,
                      b.rot23 - a.rot23, b.cmb23 - a.cmb23, b.ord23 - a.ord23, b.noat - a.noat};
}

// Expected P27 deltas of one `launch_exl3_w4a8_moe_forward` under `p27b_pin_moe(mode, bm128_min, i64)` (topk = 8, K = 2048, mul24).
inline P27bMoeCnt p27b_moe_expect(int mode, uint32_t M, uint32_t bm128_min, int i64m) {
    const uint32_t m       = (mode < 0) ? 1u : std::min<uint32_t>(static_cast<uint32_t>(mode), 15u);
    auto           sub     = [&](uint32_t bit) { return (m & 1u) != 0u || (m & bit) != 0u; };
    const bool     grouped = M > 16u;
    const bool     bm128   = grouped && M > 32u && M >= bm128_min;
    const bool     i64     = i64m == 1 || i64m == 2 || (i64m >= 3 && M <= 64u);
    const bool     noat    = grouped && i64m >= 3 && !i64 && M > 64u;
    P27bMoeCnt     e{};
    e.rot      = (grouped && sub(4u)) ? 1u : 0u;
    e.epi      = (bm128 && sub(2u)) ? 2u : 0u;
    e.cmb      = (noat && sub(8u)) ? 1u : 0u;
    e.launches = e.rot + ((e.epi != 0u) ? (1u + ((noat || i64) ? 1u : 2u)) : 0u) + e.cmb;
    e.pf       = (e.rot + e.epi + e.cmb != 0u) ? 1u : 0u;
    return e;
}

inline void p27b_moe(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 32u, topk = 8u, K = 2048u, kMmax = 2048u;
    constexpr uint64_t kTailB = 1024u;
    size_t             d_arm = 0u, d_rev = 0u, d_fused = 0u, d_graph = 0u, cnt_bad = 0u, tail_bad = 0u, nonfinite = 0u, n_cases = 0u;
    uint64_t           n_rot = 0u, n_epi = 0u, n_cmb = 0u;
    struct Cfg {
        uint32_t    kbg, kbu, kbd, I, N;
        bool        f32;
        const char* tag;
    };
    const Cfg cfgs[] = {
        {3u, 3u, 3u, 512u, 2048u, true, "kb3 TP1 I512 N2048"},
        {3u, 3u, 3u, 256u, 1024u, false, "kb3 TP2 I256 N1024"},
        {4u, 4u, 4u, 512u, 2048u, false, "kb4 TP1 I512 N2048"},
        {4u, 4u, 4u, 256u, 1024u, true, "kb4 TP2 I256 N1024"},
        {4u, 5u, 6u, 512u, 512u, true, "kb4/5/6 I512 N512"},
    };
    const uint32_t Ms[]   = {16u, 64u, 256u, 512u, 1024u, 2048u};
    const int      arms[] = {0, 1, 2, 4, 8, 12, 14}; // arm 0 = P27 off (reference)
    uint32_t       salt   = 1u;

    for (const Cfg& cf : cfgs) {
        const uint32_t I = cf.I, N = cf.N;
        const bool     f32 = cf.f32;
        P27bMoe        mo;
        p27b_make_moe(r, mo, E, 6u, K, I, N, cf.kbg, cf.kbu, cf.kbd);
        const auto     xv  = rand_bf16(r, size_t(kMmax) * K, 0.85);
        const auto     idv = p27b_prefill_ids(kMmax, topk, E, salt);
        const auto     wtv = p27b_wts(idv.size(), topk, salt);
        ++salt;
        DeviceBuffer   d_x = dup(xv), d_ids = dup(idv), d_wts = dup(wtv);
        DeviceBuffer   d_xr = dalloc(uint64_t(kMmax) * K * 2u, false), d_idr = dalloc(uint64_t(kMmax) * topk * 4u, false);
        DeviceBuffer   d_wtr = dalloc(uint64_t(kMmax) * topk * 4u, false);
        const uint64_t ws_b  = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
        DeviceBuffer   d_ws  = dalloc(ws_b), d_ws2 = dalloc(ws_b); // persistent (`int64` mode 3: zero at first use); d_ws2: MOE_I64 0 / 1 arms
        const uint64_t yw    = f32 ? 4u : 2u;
        const uint64_t y_b   = uint64_t(kMmax) * N * 4u + kTailB;
        DeviceBuffer   d_y = dalloc(y_b), d_yr = dalloc(y_b);
        auto fwd = [&](const DeviceBuffer& x, const DeviceBuffer& ids, const DeviceBuffer& wts, DeviceBuffer& y, DeviceBuffer& ws, uint32_t M,
                       bool of32) {
            launch_exl3_w4a8_moe_forward(st, x.dev_ptr(), ids.dev_ptr(), wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), ws.dev_ptr(), M, topk,
                                         of32, 4u);
        };

        for (const uint32_t M : Ms) {
            const uint32_t bm_opts[2] = {1024u, 64u}; // production threshold; forced BM = 128 from M = 64 (M = 64 .. 512 then run P27 epilogues)
            const size_t   n_bm       = (M >= 1024u || M <= 16u) ? 1u : 2u;
            for (size_t bi = 0u; bi < n_bm; ++bi) {
                const uint32_t        bm = bm_opts[bi];
                std::vector<uint32_t> y0;
                P27bMoeCnt            d0{};
                for (const int mode : arms) {
                    p27b_pin_moe(mode, static_cast<int>(bm), 3);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, y_b));
                    const P27bMoeCnt c0 = p27b_moe_snap();
                    fwd(d_x, d_ids, d_wts, d_y, d_ws, M, f32);
                    auto             y = p27b_bits(d_y, size_t(M) * N, f32);
                    const P27bMoeCnt d = p27b_moe_delta(c0, p27b_moe_snap());
                    tail_bad += p27b_canary_bad(d_y, uint64_t(M) * N * yw, kTailB, 0xA5u);
                    const P27bMoeCnt e = p27b_moe_expect(mode, M, bm, 3);
                    n_rot += d.rot;
                    n_epi += d.epi;
                    n_cmb += d.cmb;
                    bool bad = d.rot != e.rot || d.epi != e.epi || d.cmb != e.cmb || d.pf != e.pf || d.launches != e.launches;
                    if (mode == 0) {
                        if (f32) nonfinite += p27b_nonfinite(y);
                        y0 = std::move(y);
                        d0 = d;
                    } else {
                        // P27 replaces P23 launches 1:1: every pre-P27 counter delta equals the P27 = 0 arm's.
                        bad = bad || d.rot23 != d0.rot23 || d.cmb23 != d0.cmb23 || d.ord23 != d0.ord23 || d.noat != d0.noat;
                        const size_t dd = p27b_diff(y, y0);
                        if (dd != 0u) std::fprintf(stderr, "  FAIL p27b moe %s M=%u bm128=%u mode=%d diff=%zu\n", cf.tag, M, bm, mode, dd);
                        d_arm += dd;
                        ++n_cases;
                    }
                    if (bad) {
                        std::fprintf(stderr,
                                     "  FAIL p27b moe counters %s M=%u bm128=%u mode=%d rot=%llu/%llu epi=%llu/%llu cmb=%llu/%llu pf=%llu/%llu "
                                     "launches=%llu/%llu (p23 rot %llu/%llu cmb %llu/%llu ord %llu/%llu noat %llu/%llu)\n",
                                     cf.tag, M, bm, mode, static_cast<unsigned long long>(d.rot), static_cast<unsigned long long>(e.rot),
                                     static_cast<unsigned long long>(d.epi), static_cast<unsigned long long>(e.epi),
                                     static_cast<unsigned long long>(d.cmb), static_cast<unsigned long long>(e.cmb),
                                     static_cast<unsigned long long>(d.pf), static_cast<unsigned long long>(e.pf),
                                     static_cast<unsigned long long>(d.launches), static_cast<unsigned long long>(e.launches),
                                     static_cast<unsigned long long>(d.rot23), static_cast<unsigned long long>(d0.rot23),
                                     static_cast<unsigned long long>(d.cmb23), static_cast<unsigned long long>(d0.cmb23),
                                     static_cast<unsigned long long>(d.ord23), static_cast<unsigned long long>(d0.ord23),
                                     static_cast<unsigned long long>(d.noat), static_cast<unsigned long long>(d0.noat));
                        ++cnt_bad;
                    }
                }
            }

            // Row-reversal equivariance (P27 on, production threshold): reversing the token rows of x / ids / wts reverses the output rows
            // bitwise (every pair's result is independent of its tile / slot / slice position).
            if (M == 256u || M == 1024u) {
                std::vector<uint16_t> xr(size_t(M) * K);
                std::vector<int32_t>  ir(size_t(M) * topk);
                std::vector<float>    wr(size_t(M) * topk);
                for (uint32_t m = 0u; m < M; ++m) {
                    const size_t src = M - 1u - m;
                    std::copy(xv.begin() + static_cast<ptrdiff_t>(src * K), xv.begin() + static_cast<ptrdiff_t>((src + 1u) * K),
                              xr.begin() + static_cast<ptrdiff_t>(size_t(m) * K));
                    std::copy(idv.begin() + static_cast<ptrdiff_t>(src * topk), idv.begin() + static_cast<ptrdiff_t>((src + 1u) * topk),
                              ir.begin() + static_cast<ptrdiff_t>(size_t(m) * topk));
                    std::copy(wtv.begin() + static_cast<ptrdiff_t>(src * topk), wtv.begin() + static_cast<ptrdiff_t>((src + 1u) * topk),
                              wr.begin() + static_cast<ptrdiff_t>(size_t(m) * topk));
                }
                upload_bytes(d_xr.view(0, xr.size() * 2u), xr.data(), xr.size() * 2u);
                upload_bytes(d_idr.view(0, ir.size() * 4u), ir.data(), ir.size() * 4u);
                upload_bytes(d_wtr.view(0, wr.size() * 4u), wr.data(), wr.size() * 4u);
                p27b_pin_moe(1, 1024, 3);
                fwd(d_x, d_ids, d_wts, d_y, d_ws, M, f32);
                fwd(d_xr, d_idr, d_wtr, d_yr, d_ws, M, f32);
                const auto ya = p27b_bits(d_y, size_t(M) * N, f32);
                const auto yb = p27b_bits(d_yr, size_t(M) * N, f32);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t c = 0u; c < N; ++c) {
                        d_rev += (ya[size_t(m) * N + c] != yb[size_t(M - 1u - m) * N + c]) ? 1u : 0u;
                    }
                }
            }
        }

        // `w2` accumulation modes beyond the default: `int32` atomic + replay (MOE_I64 = 0: the w2 kernel runs twice) and `int64` mode 1, on the
        // forced BM = 128 route at M = 256 (P27 epilogue w2 with the prefetched routing weights). Separate zeroed workspace.
        for (const int i64m : {0, 1}) {
            std::vector<uint32_t> y0;
            for (const int mode : {0, 1, 2}) {
                p27b_pin_moe(mode, 64, i64m);
                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, y_b));
                const P27bMoeCnt c0 = p27b_moe_snap();
                fwd(d_x, d_ids, d_wts, d_y, d_ws2, 256u, true);
                auto             y = p27b_bits(d_y, size_t(256u) * N, true);
                const P27bMoeCnt d = p27b_moe_delta(c0, p27b_moe_snap());
                const P27bMoeCnt e = p27b_moe_expect(mode, 256u, 64u, i64m);
                if (d.rot != e.rot || d.epi != e.epi || d.cmb != e.cmb || d.launches != e.launches) {
                    std::fprintf(stderr, "  FAIL p27b moe i64=%d counters %s mode=%d epi=%llu/%llu launches=%llu/%llu\n", i64m, cf.tag, mode,
                                 static_cast<unsigned long long>(d.epi), static_cast<unsigned long long>(e.epi),
                                 static_cast<unsigned long long>(d.launches), static_cast<unsigned long long>(e.launches));
                    ++cnt_bad;
                }
                tail_bad += p27b_canary_bad(d_y, uint64_t(256u) * N * 4u, kTailB, 0xA5u);
                if (mode == 0) {
                    nonfinite += p27b_nonfinite(y);
                    y0 = std::move(y);
                    continue;
                }
                const size_t dd = p27b_diff(y, y0);
                if (dd != 0u) std::fprintf(stderr, "  FAIL p27b moe i64=%d %s mode=%d diff=%zu\n", i64m, cf.tag, mode, dd);
                d_arm += dd;
                ++n_cases;
            }
        }

        // Fused shared combine (`launch_exl3_w4a8_moe_forward_fused`, M = 1024: F32 and BF16 shared input, `routed + sg * shared`).
        {
            constexpr uint32_t kM = 1024u;
            std::vector<float> shv(size_t(kM) * N);
            for (size_t i = 0u; i < shv.size(); ++i) shv[i] = static_cast<float>(r.sym(0.75));
            DeviceBuffer d_sh32 = dup(shv), d_sh16 = dup(rand_bf16(r, size_t(kM) * N, 0.6));
            std::vector<float> sgv(kM);
            for (auto& v : sgv) v = static_cast<float>(0.1 + 0.8 * r.uni());
            DeviceBuffer d_sg = dup(sgv);
            for (const bool sbf : {false, true}) {
                std::vector<uint32_t> y0;
                for (const int mode : {0, 1, 8}) {
                    p27b_pin_moe(mode, 1024, 3);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, y_b));
                    const uint64_t c27 = p27b_cnt(Exl3W4A8P15Kernel::kCombineP27);
                    const bool     ok  = launch_exl3_w4a8_moe_forward_fused(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv,
                                                                            mo.dv, sbf ? d_sh16.dev_ptr() : d_sh32.dev_ptr(), d_sg.dev_ptr(),
                                                                            sbf, d_y.dev_ptr(), f32, nullptr, d_ws.dev_ptr(), kM, topk, 4u);
                    CHECK(ok);
                    auto y = p27b_bits(d_y, size_t(kM) * N, f32);
                    CHECK(p27b_cnt(Exl3W4A8P15Kernel::kCombineP27) - c27 == ((mode != 0) ? 1u : 0u));
                    tail_bad += p27b_canary_bad(d_y, uint64_t(kM) * N * yw, kTailB, 0xA5u);
                    if (mode == 0) {
                        y0 = std::move(y);
                        continue;
                    }
                    const size_t dd = p27b_diff(y, y0);
                    if (dd != 0u) std::fprintf(stderr, "  FAIL p27b moe fused %s sbf=%d mode=%d diff=%zu\n", cf.tag, sbf ? 1 : 0, mode, dd);
                    d_fused += dd;
                    ++n_cases;
                }
            }
        }

        // HipGraph: the P27 forward (all sub-routes, M = 1024, production threshold) captured once, 3 replays with mutated x / ids / weights
        // (new skewed routing, other dead experts) == eager P27 = 0. Uniform k_bits 3 and 4 TP = 1 configs.
        if (I == 512u && N == 2048u) {
            constexpr uint32_t kM = 1024u;
            p27b_pin_moe(1, 1024, 3);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            fwd(d_x, d_ids, d_wts, d_yr, d_ws, kM, f32);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                    const auto nx   = rand_bf16(r, size_t(kM) * K, 0.85);
                    const auto nids = p27b_prefill_ids(kM, topk, E, 100u + rep);
                    const auto nwts = p27b_wts(nids.size(), topk, 40u + rep);
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_yr.view(), 0xA5, y_b));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p27b_bits(d_yr, size_t(kM) * N, f32);
                    tail_bad += p27b_canary_bad(d_yr, uint64_t(kM) * N * yw, kTailB, 0xA5u);
                    p27b_pin_moe(0, 1024, 3);
                    fwd(d_x, d_ids, d_wts, d_y, d_ws, kM, f32);
                    const size_t dd = p27b_diff(yg, p27b_bits(d_y, size_t(kM) * N, f32));
                    if (dd != 0u) std::fprintf(stderr, "  FAIL p27b moe graph %s replay %u diff=%zu\n", cf.tag, rep, dd);
                    d_graph += dd;
                    p27b_pin_moe(1, 1024, 3);
                }
            }
        }
        p27b_reset_hooks();
    }
    CHECK(d_arm == 0u);
    CHECK(d_rev == 0u);
    CHECK(d_fused == 0u);
    CHECK(d_graph == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(tail_bad == 0u);
    CHECK(nonfinite == 0u);
    CHECK(n_rot > 0u && n_epi > 0u && n_cmb > 0u); // every P27 MoE sub-route was exercised
    std::printf("  ok   p27b moe (MOE_PF_P27 0 / 1 / 2 / 4 / 8 / 12 / 14 == P23, kb 3 + 4 + mixed, TP 1 / 2) diff=%zu reverse_diff=%zu "
                "fused_diff=%zu graph_diff=%zu counter_mismatch=%zu tail_bad=%zu nonfinite=%zu rot=%llu epi=%llu cmb=%llu cases=%zu\n",
                d_arm, d_rev, d_fused, d_graph, cnt_bad, tail_bad, nonfinite, static_cast<unsigned long long>(n_rot),
                static_cast<unsigned long long>(n_epi), static_cast<unsigned long long>(n_cmb), n_cases);
}

[[maybe_unused]] void p27b_exl3_pf_gpu_test() {
    std::printf("[p27b] EXL3 W4A8 prefill: DENSE_PF_P27 (BN = 256 / padded U4) + MOE_PF_P27 (rot_quant / w13+w2 epilogue / combine) "
                "(0-bit-diff vs P24 / P23)...\n");
    Rng                 r(27002u);
    const P27bHookGuard hook_guard{};
    p27b_knobs();
    p27b_dense(r);
    p27b_moe(r);
    p27b_reset_hooks();
    std::printf("[p27b] done\n");
}
