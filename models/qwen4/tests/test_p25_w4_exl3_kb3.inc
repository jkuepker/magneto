// models/qwen4/tests/test_p25_w4_exl3_kb3.inc — Phase 25 [P25-W4] EXL3-INT8 `mul24` k_bits 3 (3bpw, 24 words = 96 B / tile): decode,
// dense and routed-MoE parity (GPU).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after `#include "test_p24_w3_exl3.inc"` (uses only the
// harness: `gpu`, `CHECK` / `CHECK_OK`, `dalloc` / `dup` / `dl` / `upload_bytes` / `sync`, `Rng`, `rand_*`, `f32_bits` / `bits_f32` / `b2f`,
// `decode_trellis_matrix_cpu`, `compute_w_eff_cpu`, `silu_d`, `rel_l2*`; no includes, no `main`, no namespaces; every helper is defined
// here with a `p25w4_` prefix). Entry points (identical, both zero-argument):
//
//   void run_p25_w4_exl3_kb3_tests();
//   void p25w4_exl3_kb3_test();
//
//   (P25-a) KB = 3 tile decode, bit-exact:
//           * host port of `exl3_dev::extract_mul1_states<3u>` (2-shuffle form, so in {3, 11, 19, 27}) == the circular MSB-first bit
//             reader on every state of edge tiles (zeros, ones, 0xAAAA.. / 0x5555.., the 3-bit periods 0x92492492 / 0x49249249 /
//             0x24924924, a single set bit at every word boundary bit 0 / 1 / 30 / 31) and random 96-byte tiles;
//           * GPU `launch_exl3_reconstruct_f16` (SIMT `exl3_mul1_tile_decode_fast<3, mul24>`) == `decode_trellis_matrix_cpu(.., 3, ..,
//             mul24)` BITWISE (FP16 half(alpha * q_i8)) over the full matrix and a column window; `mul1` + k_bits 3 is a silent no-op.
//   (P25-b) Dense k_bits 3 (`mul24`), K x N in {2048 x 512, 512 x 2048, 4096 x 256}:
//           * `launch_exl3_w4a8_dense` (exl3_device.cuh decode): SIMT (`force_simt`) vs FP64 (`rel_l2 < 0.025`), and EVERY route
//             (M = 1 fused GEMV, SIMT, `bm16` M = 2..63, BM = 64 / 128 GEMM M >= 64) BITWISE == the SIMT rows; `preq` + `dense_preq`
//             BITWISE == SIMT; `mul1` + k_bits 3 is a silent no-op;
//           * SIMT FP16 `launch_exl3_gemv_mr`: FP64 parity (`rel_l2 < 1e-2`) and `rows_exact` (M = 1 per row == M = 16 / 20).
//   (P25-c) Routed MoE k_bits 3 (gate = up = down = 3, `mul24`), E = 16, topk = 8, K = N = 2048, I = 512 (1x) and 256 (TP = 2 shard):
//           * reference = M = 1 per row (`simt_w13[_sk]` + `simt_w2` + P18 finalize); FP64 parity (`rel_l2 < 0.035`);
//           * BITWISE == the reference for: the production dedup decode route (`dedup_small` -> W10 `dedup_w13_w10` [x NB4 0 / 1 / 2] ->
//             `dedup_w2` / `dedup_w2_p24` [W2_P24 0 / 1 / 2], P18 finalize on / off), `PREQ = 1` (`dedup_w13_preq` / `dedup_w13_wmma`),
//             `DEDUP_FUSED` (`dedup_w13_w2`), `DEDUP_WMMA_FUSED`, dedup off (SIMT M < 4, `moe_wmma_w13` / `moe_wmma_w2` kBM 16), the
//             grouped WMMA route M = 17 .. 64 (kBM 16 / 64, BM128 override), F32 + BF16 outputs;
//           * shared-expert co-dispatch with the 3bpw routed body (`k_exl3_w4a8_p22_simt_w13_sk_shared<3>` M = 1,
//             `k_exl3_w4a8_p23_dedup_w13_w10_shared<3, ..>` PREQ = 0, `k_exl3_w4a8_p22_dedup_w13_shared<3, ..>` PREQ = 1; shared expert
//             k_bits 4): BITWISE == the standalone `moe_p22` + `shared_mlp_acc` pair (`y`, `y_bf16`, `sg`), `*out_shared_done` true and
//             the P22 / P23 counters + 1 when the environment does not re-route;
//           * SIMT FP16 `launch_exl3_moe_simt_w13` + `_w2` (exl3_mul1_simt.hip): FP64 parity + `rows_exact` (M = 1 per row == M = 8).
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p25w4_reset_hooks() {
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_p22_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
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
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_fused_override_for_test(-1);
    exl3_w4a8_set_shared_acc_override_for_test(-1);
    exl3_w4a8_set_shared_mlp_1pass_override_for_test(-1);
    exl3_w4a8_set_shared_w13_override_for_test(-1);
    exl3_w4a8_set_shared_2k_p20_override_for_test(-1);
}

struct P25w4HookGuard {
    ~P25w4HookGuard() { p25w4_reset_hooks(); }
};

inline bool p25w4_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

inline uint64_t p25w4_cnt(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p25w4_bits(const DeviceBuffer& y, size_t n, bool f32, uint64_t byte_off = 0u) {
    sync();
    if (f32) return dl<uint32_t>(y.view(byte_off, n * 4u), n);
    const auto            b = dl<uint16_t>(y.view(byte_off, n * 2u), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p25w4_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p25w4_nonfinite(const std::vector<uint32_t>& f32_bits_v) {
    size_t n = 0u;
    for (uint32_t b : f32_bits_v) n += std::isfinite(bits_f32(b)) ? 0u : 1u;
    return n;
}

// ---------------------------------------------------------------------------------------------------------------
// (P25-a) KB = 3 tile decode
// ---------------------------------------------------------------------------------------------------------------
// Host port of `make_mul1_lane_map<3u>` + `load_tile_words<3u>` + `extract_mul1_states<3u>` (exl3_device.cuh, 2-shuffle form).
inline void p25w4_lane_states_kb3(const uint32_t* tp, uint32_t* out256) {
    uint32_t m0[32];
    for (uint32_t lane = 0u; lane < 32u; ++lane) m0[lane] = (lane < 24u) ? tp[lane] : 0u;
    auto funnel = [](uint32_t hi, uint32_t lo, uint32_t s) -> uint32_t {
        s &= 31u;
        return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
    };
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t e0 = (lane * 8u + 257u) * 3u;
        const uint32_t s0 = (e0 - 16u) % 768u;
        const uint32_t q  = s0 >> 5;
        const uint32_t so = s0 & 31u;
        const uint32_t i0 = (q >= 24u) ? (q - 24u) : q;
        const uint32_t i1 = (q + 1u >= 24u) ? (q + 1u - 24u) : (q + 1u);
        const uint32_t W0 = m0[i0 & 31u];
        const uint32_t W1 = m0[i1 & 31u];
        const uint32_t S0 = (W0 << so) | ((W1 >> 1) >> (31u - so));
        const uint32_t S1 = W1 << so;
        uint32_t*      v  = out256 + lane * 8u;
        v[0]              = (S0 >> 16) & 0xFFFFu;
        v[1]              = (S0 >> 13) & 0xFFFFu;
        v[2]              = (S0 >> 10) & 0xFFFFu;
        v[3]              = (S0 >> 7) & 0xFFFFu;
        v[4]              = (S0 >> 4) & 0xFFFFu;
        v[5]              = (S0 >> 1) & 0xFFFFu;
        v[6]              = funnel(S0, S1, 30u) & 0xFFFFu;
        v[7]              = funnel(S0, S1, 27u) & 0xFFFFu;
    }
}

// Independent circular bit reader: state t = 16-bit MSB-first window ending at stream bit (t + 257) * 3 mod 768.
inline uint32_t p25w4_window_kb3(const uint32_t* tp, uint32_t t) {
    const uint32_t start = ((t + 257u) * 3u - 16u) % 768u;
    uint32_t       v     = 0u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t p = (start + b) % 768u;
        v                = (v << 1) | ((tp[p >> 5] >> (31u - (p & 31u))) & 1u);
    }
    return v;
}

// [K/16, N/16, 48] int16 trellis whose tiles cycle through edge patterns (and random tiles).
inline std::vector<int16_t> p25w4_edge_trellis(Rng& r, uint32_t K, uint32_t N) {
    const uint32_t        n_tiles = (K / 16u) * (N / 16u);
    std::vector<uint32_t> words(static_cast<size_t>(n_tiles) * 24u);
    const uint32_t        fills[] = {0u, 0xFFFFFFFFu, 0xAAAAAAAAu, 0x55555555u, 0x92492492u, 0x49249249u, 0x24924924u};
    constexpr uint32_t    kFills  = 7u;
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        uint32_t*      w   = &words[static_cast<size_t>(ti) * 24u];
        const uint32_t sel = ti % (kFills + 24u * 4u + 8u);
        for (uint32_t i = 0u; i < 24u; ++i) w[i] = 0u;
        if (sel < kFills) {
            for (uint32_t i = 0u; i < 24u; ++i) w[i] = fills[sel];
        } else if (sel < kFills + 96u) { // one set bit at word (sel - kFills) / 4, bit {0, 1, 30, 31}
            const uint32_t k   = sel - kFills;
            const uint32_t bit = (k & 3u) == 0u ? 0u : ((k & 3u) == 1u ? 1u : ((k & 3u) == 2u ? 30u : 31u));
            w[k >> 2]          = 1u << bit;
        } else {
            for (uint32_t i = 0u; i < 24u; ++i) w[i] = r.u32();
        }
    }
    std::vector<int16_t> tr(words.size() * 2u);
    std::memcpy(tr.data(), words.data(), words.size() * 4u); // little-endian halves == the `[.., 48]` int16 layout
    return tr;
}

inline void p25w4_decode_tests(Rng& r) {
    void* const st = gpu.st->native_handle();
    // 1) lane geometry: s0 = (24 l - 13) mod 768 is odd, so in {3, 11, 19, 27} (never the shift-by-32 corner), windows end <= bit 64.
    size_t geo_bad = 0u;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t s0 = ((lane * 8u + 257u) * 3u - 16u) % 768u;
        const uint32_t so = s0 & 31u;
        geo_bad += (s0 == (24u * lane + 755u) % 768u && (s0 & 1u) == 1u &&
                    (so == 3u || so == 11u || so == 19u || so == 27u) && so + 21u + 16u <= 64u)
                       ? 0u
                       : 1u;
    }
    CHECK(geo_bad == 0u);

    // 2) host lane port == circular reader on every state of every edge / random tile.
    constexpr uint32_t K = 256u, N = 256u; // 256 tiles: 7 fills + 96 single bits + 8 random per 111-tile cycle
    const auto         tr = p25w4_edge_trellis(r, K, N);
    size_t             lane_bad = 0u;
    for (uint32_t ti = 0u; ti < (K / 16u) * (N / 16u); ++ti) {
        uint32_t w[24];
        std::memcpy(w, tr.data() + static_cast<size_t>(ti) * 48u, sizeof(w));
        uint32_t v[256];
        p25w4_lane_states_kb3(w, v);
        for (uint32_t t = 0u; t < 256u; ++t) lane_bad += (v[t] == p25w4_window_kb3(w, t)) ? 0u : 1u;
    }
    CHECK(lane_bad == 0u);

    // 3) GPU SIMT reconstruct (exl3_mul1_tile_decode_fast<3, mul24>) == decode_trellis_matrix_cpu, BITWISE.
    std::vector<uint16_t> ref_f16;
    decode_trellis_matrix_cpu(tr, K, N, 3u, &ref_f16, nullptr, kExl3CodebookMul24);
    DeviceBuffer   d_tr  = dup(tr);
    DeviceBuffer   d_suh = dup(rand_f16_signs(r, K)), d_svh = dup(rand_f16_scales(r, N, 0.05, 0.15));
    DeviceBuffer   d_out = dalloc(static_cast<uint64_t>(K) * N * 2u);
    Exl3LinearView w{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, 3u, kExl3CodebookMul24};
    launch_exl3_reconstruct_f16(st, w, d_out.dev_ptr(), 0u, N);
    sync();
    const auto got = dl<uint16_t>(d_out.view(), static_cast<size_t>(K) * N);
    size_t     full_bad = 0u;
    for (size_t i = 0u; i < got.size(); ++i) full_bad += (got[i] == ref_f16[i]) ? 0u : 1u;
    CHECK(full_bad == 0u);
    // column window [48, 80) -> row-major [K, 32]
    constexpr uint32_t kNb = 48u, kNc = 32u;
    CHECK_OK(gpu.st->memset_async(d_out.view(), 0, static_cast<uint64_t>(K) * N * 2u));
    launch_exl3_reconstruct_f16(st, w, d_out.dev_ptr(), kNb, kNc);
    sync();
    const auto win     = dl<uint16_t>(d_out.view(), static_cast<size_t>(K) * kNc);
    size_t     win_bad = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        for (uint32_t n = 0u; n < kNc; ++n) {
            win_bad += (win[static_cast<size_t>(k) * kNc + n] == ref_f16[static_cast<size_t>(k) * N + kNb + n]) ? 0u : 1u;
        }
    }
    CHECK(win_bad == 0u);
    // `mul1` + k_bits 3 is NOT a supported combination: silent no-op (poisoned output untouched).
    CHECK_OK(gpu.st->memset_async(d_out.view(), 0xA5, static_cast<uint64_t>(K) * N * 2u));
    Exl3LinearView w_m1 = w;
    w_m1.codebook       = kExl3CodebookMul1;
    launch_exl3_reconstruct_f16(st, w_m1, d_out.dev_ptr(), 0u, N);
    sync();
    const auto poison = dl<uint16_t>(d_out.view(), static_cast<size_t>(K) * N);
    size_t     touched = 0u;
    for (uint16_t v : poison) touched += (v == 0xA5A5u) ? 0u : 1u;
    CHECK(touched == 0u);
    std::printf("  ok   p25w4 KB=3 decode: lane geometry bad=%zu, lane port vs circular reader bad=%zu (65,536 states), GPU reconstruct "
                "vs CPU bad=%zu (+ window %zu), mul1+kb3 no-op touched=%zu\n",
                geo_bad, lane_bad, full_bad, win_bad, touched);
}

// ---------------------------------------------------------------------------------------------------------------
// (P25-b) dense k_bits 3
// ---------------------------------------------------------------------------------------------------------------
inline std::vector<double> p25w4_dense_ref(const std::vector<uint16_t>& x, const std::vector<double>& w_eff, uint32_t M, uint32_t K,
                                           uint32_t N) {
    std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
    std::vector<double> xr(K);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) xr[k] = static_cast<double>(b2f(x[static_cast<size_t>(m) * K + k]));
        double* y = &ref[static_cast<size_t>(m) * N];
        for (uint32_t k = 0u; k < K; ++k) {
            const double  xv = xr[k];
            const double* wr = &w_eff[static_cast<size_t>(k) * N];
            for (uint32_t n = 0u; n < N; ++n) y[n] += xv * wr[n];
        }
    }
    return ref;
}

inline void p25w4_dense_tests(Rng& r) {
    void* const st = gpu.st->native_handle();
    struct Cfg {
        uint32_t K, N;
    };
    const Cfg          cfgs[] = {{2048u, 512u}, {512u, 2048u}, {4096u, 256u}};
    constexpr uint32_t kMmax  = 130u;
    size_t             d_route = 0u, d_preq = 0u, d_rows = 0u, nonfin = 0u, touched = 0u, n_cases = 0u;
    double             worst_w4 = 0.0, worst_fp16 = 0.0;
    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        const auto     tr  = rand_trellis(r, K, N, 3u);
        const auto     suh = rand_f16_signs(r, K);
        const auto     svh = rand_f16_scales(r, N, 0.04, 0.16);
        const auto     x   = rand_bf16(r, static_cast<size_t>(kMmax) * K, 0.7);
        std::vector<double> w_t;
        decode_trellis_matrix_cpu(tr, K, N, 3u, nullptr, &w_t, kExl3CodebookMul24);
        const std::vector<double> w_eff = compute_w_eff_cpu(w_t, suh.data(), svh.data(), K, N);
        const std::vector<double> ref   = p25w4_dense_ref(x, w_eff, kMmax, K, N);

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView w{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, 3u, kExl3CodebookMul24};
        DeviceBuffer   d_ws = dalloc(exl3_w4a8_dense_ws_bytes(kMmax, K, N));
        DeviceBuffer   d_rf = dalloc(static_cast<uint64_t>(kMmax) * N * 4u), d_rb = dalloc(static_cast<uint64_t>(kMmax) * N * 2u);
        DeviceBuffer   d_yf = dalloc(static_cast<uint64_t>(kMmax) * N * 4u), d_yb = dalloc(static_cast<uint64_t>(kMmax) * N * 2u);

        // SIMT reference (all rows), F32 + BF16
        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w, d_rf.dev_ptr(), d_ws.dev_ptr(), kMmax, true, 4u, /*force_simt=*/true);
        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w, d_rb.dev_ptr(), d_ws.dev_ptr(), kMmax, false, 4u, /*force_simt=*/true);
        const auto ref_f = p25w4_bits(d_rf, static_cast<size_t>(kMmax) * N, true);
        const auto ref_b = p25w4_bits(d_rb, static_cast<size_t>(kMmax) * N, false);
        nonfin += p25w4_nonfinite(ref_f);
        {
            std::vector<float> g(ref_f.size());
            for (size_t i = 0u; i < g.size(); ++i) g[i] = bits_f32(ref_f[i]);
            const double rl = rel_l2_f32(g, ref);
            CHECK(rl < 0.025);
            worst_w4 = std::max(worst_w4, rl);
        }
        // every route of the unified dense launcher == the SIMT rows (exact int32 dots, identical FP32 epilogue)
        for (uint32_t M : {1u, 2u, 3u, 4u, 7u, 8u, 16u, 17u, 33u, 63u, 64u, 65u, 128u, 130u}) {
            for (const bool f32 : {true, false}) {
                DeviceBuffer& y = f32 ? d_yf : d_yb;
                CHECK_OK(gpu.st->memset_async(y.view(), 0x5A, static_cast<uint64_t>(kMmax) * N * (f32 ? 4u : 2u)));
                launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w, y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, /*force_simt=*/false);
                const auto g = p25w4_bits(y, static_cast<size_t>(M) * N, f32);
                const auto& rr = f32 ? ref_f : ref_b;
                const size_t dd = p25w4_diff(g, std::vector<uint32_t>(rr.begin(), rr.begin() + static_cast<std::ptrdiff_t>(M) * N));
                if (dd != 0u) std::fprintf(stderr, "  FAIL p25w4 dense K=%u N=%u M=%u f32=%d diff=%zu\n", K, N, M, f32 ? 1 : 0, dd);
                d_route += dd;
                ++n_cases;
            }
        }
        // pre-quantized API (`mul24`: zero-`sum_a` consumers) == SIMT
        for (uint32_t M : {1u, 4u, 16u, 64u}) {
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, /*need_sum_a=*/false);
            launch_exl3_w4a8_dense_preq(st, w, d_yf.dev_ptr(), d_ws.dev_ptr(), M, true, 4u, false);
            const auto g = p25w4_bits(d_yf, static_cast<size_t>(M) * N, true);
            d_preq += p25w4_diff(g, std::vector<uint32_t>(ref_f.begin(), ref_f.begin() + static_cast<std::ptrdiff_t>(M) * N));
        }
        // `mul1` + k_bits 3: silent no-op
        {
            Exl3LinearView w_m1 = w;
            w_m1.codebook       = kExl3CodebookMul1;
            CHECK_OK(gpu.st->memset_async(d_yf.view(), 0xA5, static_cast<uint64_t>(kMmax) * N * 4u));
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), w_m1, d_yf.dev_ptr(), d_ws.dev_ptr(), 8u, true, 4u, false);
            sync();
            const auto pz = dl<uint8_t>(d_yf.view(), static_cast<size_t>(8u) * N * 4u);
            for (uint8_t b : pz) touched += (b == 0xA5u) ? 0u : 1u;
        }
        // SIMT FP16 GEMV (exl3_mul1_simt.hip): FP64 parity + rows_exact
        {
            DeviceBuffer d_xrot = dalloc(static_cast<uint64_t>(kMmax) * K * 2u);
            DeviceBuffer d_sk   = dalloc(exl3_gemv_splitk_ws_bytes(kMmax, N));
            DeviceBuffer d_g1   = dalloc(static_cast<uint64_t>(N) * 4u);
            std::vector<uint32_t> rows;
            for (uint32_t m = 0u; m < 20u; ++m) {
                launch_exl3_gemv_mr(st, static_cast<const uint8_t*>(d_x.dev_ptr()) + static_cast<uint64_t>(m) * K * 2u, w,
                                    d_g1.dev_ptr(), 1u, true, d_xrot.dev_ptr(), d_sk.dev_ptr());
                const auto g = p25w4_bits(d_g1, N, true);
                rows.insert(rows.end(), g.begin(), g.end());
            }
            for (uint32_t M : {16u, 20u}) {
                launch_exl3_gemv_mr(st, d_x.dev_ptr(), w, d_yf.dev_ptr(), M, true, d_xrot.dev_ptr(), d_sk.dev_ptr());
                const auto g = p25w4_bits(d_yf, static_cast<size_t>(M) * N, true);
                d_rows += p25w4_diff(g, std::vector<uint32_t>(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(M) * N));
                std::vector<float> gf(g.size());
                for (size_t i = 0u; i < gf.size(); ++i) gf[i] = bits_f32(g[i]);
                const std::vector<double> rm(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(M) * N);
                const double              rl = rel_l2_f32(gf, rm);
                CHECK(rl < 1e-2);
                worst_fp16 = std::max(worst_fp16, rl);
            }
        }
    }
    CHECK(d_route == 0u);
    CHECK(d_preq == 0u);
    CHECK(d_rows == 0u);
    CHECK(nonfin == 0u);
    CHECK(touched == 0u);
    std::printf("  ok   p25w4 dense kb3 mul24: w4a8 SIMT rel_l2<=%.5f, every route == SIMT diff=%zu (%zu cases), preq diff=%zu, mul1+kb3 "
                "no-op touched=%zu; FP16 gemv_mr rel_l2<=%.5f rows_exact diff=%zu\n",
                worst_w4, d_route, n_cases, d_preq, touched, worst_fp16, d_rows);
}

// ---------------------------------------------------------------------------------------------------------------
// (P25-c) routed MoE k_bits 3
// ---------------------------------------------------------------------------------------------------------------
struct P25w4Moe {
    DeviceBuffer          d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView      gv{}, uv{}, dv{};
    std::vector<int16_t>  tg, tu, td;             // [E, ...] host copies (FP64 reference)
    std::vector<uint16_t> gsuh, usuh, dsuh, gsvh, usvh, dsvh;
    uint32_t              E = 0u, K = 0u, I = 0u, N = 0u;
};

// `n_uniq` distinct random trellis sets tiled over the E experts; `suh` / `svh` distinct per expert.
inline void p25w4_make_moe(Rng& r, P25w4Moe& mo, uint32_t E, uint32_t n_uniq, uint32_t K, uint32_t I, uint32_t N, uint32_t kb,
                           uint8_t cb) {
    const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kb);
    const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kb);
    mo.E = E;
    mo.K = K;
    mo.I = I;
    mo.N = N;
    mo.tg.assign(E * e_tr_g, 0);
    mo.tu.assign(E * e_tr_g, 0);
    mo.td.assign(E * e_tr_d, 0);
    mo.gsuh.assign(size_t(E) * K, 0u);
    mo.usuh.assign(size_t(E) * K, 0u);
    mo.dsuh.assign(size_t(E) * I, 0u);
    mo.gsvh.assign(size_t(E) * I, 0u);
    mo.usvh.assign(size_t(E) * I, 0u);
    mo.dsvh.assign(size_t(E) * N, 0u);
    std::vector<std::vector<int16_t>> ug(n_uniq), uu(n_uniq), ud(n_uniq);
    for (uint32_t q = 0u; q < n_uniq; ++q) {
        ug[q] = rand_trellis(r, K, I, kb);
        uu[q] = rand_trellis(r, K, I, kb);
        ud[q] = rand_trellis(r, I, N, kb);
    }
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t q = (e * 7u + 3u) % n_uniq;
        std::copy(ug[q].begin(), ug[q].end(), mo.tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
        std::copy(uu[q].begin(), uu[q].end(), mo.tu.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
        std::copy(ud[q].begin(), ud[q].end(), mo.td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
        const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
        std::copy(s0.begin(), s0.end(), mo.gsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s1.begin(), s1.end(), mo.usuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s2.begin(), s2.end(), mo.dsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
        const auto v2 = rand_f16_scales(r, N, 0.05, 0.18);
        std::copy(v0.begin(), v0.end(), mo.gsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v1.begin(), v1.end(), mo.usvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v2.begin(), v2.end(), mo.dsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * N));
    }
    mo.d_tg = dup(mo.tg);
    mo.d_tu = dup(mo.tu);
    mo.d_td = dup(mo.td);
    mo.d_gs = dup(mo.gsuh);
    mo.d_us = dup(mo.usuh);
    mo.d_ds = dup(mo.dsuh);
    mo.d_gv = dup(mo.gsvh);
    mo.d_uv = dup(mo.usvh);
    mo.d_dv = dup(mo.dsvh);
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kb, cb};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kb, cb};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kb, cb};
}

// FP64 routed-MoE reference (exact `alpha * q_i8` weights, `mul24` element map), expert by expert (3 W_eff resident at a time).
inline std::vector<double> p25w4_moe_ref(const P25w4Moe& mo, const std::vector<uint16_t>& x, const std::vector<int32_t>& ids,
                                         const std::vector<float>& wts, uint32_t M, uint32_t topk, uint32_t kb) {
    const uint32_t E = mo.E, K = mo.K, I = mo.I, N = mo.N;
    const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kb);
    const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kb);
    std::vector<double> out(static_cast<size_t>(M) * N, 0.0);
    for (uint32_t e = 0u; e < E; ++e) {
        bool used = false;
        for (uint32_t p = 0u; p < M * topk; ++p) used = used || (ids[p] == static_cast<int32_t>(e));
        if (!used) continue;
        const std::vector<int16_t> tg(mo.tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g), mo.tg.begin() + static_cast<ptrdiff_t>((e + 1u) * e_tr_g));
        const std::vector<int16_t> tu(mo.tu.begin() + static_cast<ptrdiff_t>(e * e_tr_g), mo.tu.begin() + static_cast<ptrdiff_t>((e + 1u) * e_tr_g));
        const std::vector<int16_t> td(mo.td.begin() + static_cast<ptrdiff_t>(e * e_tr_d), mo.td.begin() + static_cast<ptrdiff_t>((e + 1u) * e_tr_d));
        std::vector<double>        wtg, wtu, wtd;
        decode_trellis_matrix_cpu(tg, K, I, kb, nullptr, &wtg, kExl3CodebookMul24);
        decode_trellis_matrix_cpu(tu, K, I, kb, nullptr, &wtu, kExl3CodebookMul24);
        decode_trellis_matrix_cpu(td, I, N, kb, nullptr, &wtd, kExl3CodebookMul24);
        const auto wg = compute_w_eff_cpu(wtg, &mo.gsuh[size_t(e) * K], &mo.gsvh[size_t(e) * I], K, I);
        const auto wu = compute_w_eff_cpu(wtu, &mo.usuh[size_t(e) * K], &mo.usvh[size_t(e) * I], K, I);
        const auto wd = compute_w_eff_cpu(wtd, &mo.dsuh[size_t(e) * I], &mo.dsvh[size_t(e) * N], I, N);
        std::vector<double> ag(I), au(I);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                const size_t p = static_cast<size_t>(m) * topk + k;
                if (ids[p] != static_cast<int32_t>(e)) continue;
                std::fill(ag.begin(), ag.end(), 0.0);
                std::fill(au.begin(), au.end(), 0.0);
                for (uint32_t h = 0u; h < K; ++h) {
                    const double  xv = static_cast<double>(b2f(x[static_cast<size_t>(m) * K + h]));
                    const double* gr = &wg[static_cast<size_t>(h) * I];
                    const double* ur = &wu[static_cast<size_t>(h) * I];
                    for (uint32_t i = 0u; i < I; ++i) {
                        ag[i] += xv * gr[i];
                        au[i] += xv * ur[i];
                    }
                }
                const double wt = static_cast<double>(wts[p]);
                double*      y  = &out[static_cast<size_t>(m) * N];
                for (uint32_t i = 0u; i < I; ++i) {
                    const double  mid = silu_d(ag[i]) * au[i] * wt;
                    const double* dr  = &wd[static_cast<size_t>(i) * N];
                    for (uint32_t n = 0u; n < N; ++n) y[n] += mid * dr[n];
                }
            }
        }
    }
    return out;
}

// Decode routing: `topk` distinct experts per token; even tokens share a pool of `topk + 2` experts (multi-pair dedup tiles), odd tokens
// spread over all E; slots `(p + salt) % 11 == 10` dropped (-1).
inline std::vector<int32_t> p25w4_ids(uint32_t M, uint32_t topk, uint32_t E, uint32_t salt) {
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

inline std::vector<float> p25w4_wts(size_t n, uint32_t topk, uint32_t salt) {
    std::vector<float> w(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t k = static_cast<uint32_t>(i % topk);
        w[i] = static_cast<float>((0.5 + 0.0625 * double((i + salt) % 7u)) * (1.0 + 0.25 * double(k)) / double(topk));
    }
    return w;
}

// The production decode route (`PREQ` unset, `MOE_PREPQ_W16 = 0`, W10 dedup, `int64` mode 3) + the P24 knobs `w2` / `nb4` and the P18
// finalize `fin`.
inline void p25w4_pin_decode(int w2, int nb4, int fin) {
    p25w4_reset_hooks();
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

inline void p25w4_moe_tests(Rng& r) {
    void* const        st = gpu.st->native_handle();
    // kMmax = 64: the bitwise route checks stay in the `int64` single-pass modes (M > 64 prefill switches to the NOATOMIC BF16 `ypair`
    // fold, which is intentionally not bit-identical to the F32 M = 1 rows).
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, kMmax = 64u, kb = 3u;
    size_t             d_total = 0u, nonfin = 0u, n_cases = 0u, d_simt_rows = 0u;
    double             worst = 0.0, worst_simt = 0.0;

    for (const uint32_t I : {512u, 256u}) {
        P25w4Moe mo;
        p25w4_make_moe(r, mo, E, 4u, K, I, N, kb, kExl3CodebookMul24);
        const auto   x   = rand_bf16(r, static_cast<size_t>(kMmax) * K, 0.85);
        const auto   idv = p25w4_ids(kMmax, topk, E, 5u);
        const auto   wtv = p25w4_wts(idv.size(), topk, 5u);
        DeviceBuffer d_x = dup(x), d_ids = dup(idv), d_wts = dup(wtv);
        const uint64_t ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
        DeviceBuffer   ws_ref = dalloc(ws_b), ws_p = dalloc(ws_b); // persistent (`int64` mode 3: zero at first use)
        DeviceBuffer   y_ref = dalloc(static_cast<uint64_t>(kMmax) * N * 4u), y_p = dalloc(static_cast<uint64_t>(kMmax) * N * 4u);
        auto off = [](const DeviceBuffer& b, uint64_t bytes) -> const void* { return static_cast<const uint8_t*>(b.dev_ptr()) + bytes; };
        auto fwd = [&](DeviceBuffer& y, DeviceBuffer& ws, uint32_t M, bool f32, uint32_t row0) {
            launch_exl3_w4a8_moe_forward(st, off(d_x, uint64_t(row0) * K * 2u), off(d_ids, uint64_t(row0) * topk * 4u),
                                         off(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv,
                                         static_cast<uint8_t*>(y.dev_ptr()) + uint64_t(row0) * N * (f32 ? 4u : 2u), ws.dev_ptr(), M,
                                         topk, f32, 4u);
        };

        // Reference: M = 1 per row (fused SIMT `simt_w13[_sk]` + `simt_w2`), F32 and BF16, default knobs.
        p25w4_reset_hooks();
        std::vector<uint32_t> ref_f, ref_b;
        for (const bool f32 : {true, false}) {
            for (uint32_t m = 0u; m < kMmax; ++m) fwd(y_ref, ws_ref, 1u, f32, m);
            (f32 ? ref_f : ref_b) = p25w4_bits(y_ref, static_cast<size_t>(kMmax) * N, f32);
        }
        nonfin += p25w4_nonfinite(ref_f);
        {
            constexpr uint32_t kMr = 16u;
            const auto         ref64 = p25w4_moe_ref(mo, x, idv, wtv, kMr, topk, kb);
            std::vector<float> g(static_cast<size_t>(kMr) * N);
            for (size_t i = 0u; i < g.size(); ++i) g[i] = bits_f32(ref_f[i]);
            const double rl = rel_l2_f32(g, ref64);
            CHECK(rl < 0.035);
            worst = std::max(worst, rl);
        }

        // Every route == the M = 1 rows, bitwise.
        auto check = [&](const char* what, uint32_t M, bool f32) {
            CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, static_cast<uint64_t>(kMmax) * N * 4u));
            fwd(y_p, ws_p, M, f32, 0u);
            const auto  g  = p25w4_bits(y_p, static_cast<size_t>(M) * N, f32);
            const auto& rr = f32 ? ref_f : ref_b;
            const size_t dd = p25w4_diff(g, std::vector<uint32_t>(rr.begin(), rr.begin() + static_cast<std::ptrdiff_t>(M) * N));
            if (dd != 0u) std::fprintf(stderr, "  FAIL p25w4 moe %s I=%u M=%u f32=%d diff=%zu\n", what, I, M, f32 ? 1 : 0, dd);
            d_total += dd;
            ++n_cases;
        };
        const uint32_t dedup_ms[] = {2u, 3u, 4u, 8u, 12u, 16u};
        for (const int w2 : {0, 1, 2}) { // production decode route x P24 knobs (`dedup_w2` / `dedup_w2_p24`, NB4 `dedup_w13_w10`)
            for (const int nb4 : {0, 2}) {
                for (const int fin : {1, 0}) {
                    p25w4_pin_decode(w2, nb4, fin);
                    for (uint32_t M : dedup_ms) check("decode", M, true);
                    if (fin == 1) check("decode-bf16", 16u, false);
                }
            }
        }
        p25w4_pin_decode(1, 1, 1);
        exl3_w4a8_set_preq_override_for_test(1); // `dedup_preq` -> `dedup_w13_preq` (M < 4) / `dedup_w13_wmma` + `dedup_w2_wmma`
        for (uint32_t M : dedup_ms) check("preq", M, true);
        exl3_w4a8_set_preq_override_for_test(-1);
        p25w4_reset_hooks();
        exl3_w4a8_moe_set_i64_override_for_test(3);
        exl3_w4a8_moe_set_dedup_fused_override_for_test(1); // `dedup_w13_w2<3, 3, 3, mul24>`
        for (uint32_t M : dedup_ms) check("dedup-fused", M, true);
        exl3_w4a8_moe_set_dedup_fused_override_for_test(0);
        exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(1); // M = 5..16: `dedup_w13_wmma_fused` + `dedup_w2_wmma`
        for (uint32_t M : {8u, 16u}) check("dedup-wmma-fused", M, true);
        p25w4_reset_hooks();
        exl3_w4a8_moe_set_dedup_override_for_test(0); // no dedup: SIMT M < 4, grouped WMMA (kBM 16) M >= 4
        for (uint32_t M : {2u, 3u, 4u, 8u, 16u}) check("nodedup", M, true);
        p25w4_reset_hooks();
        for (uint32_t M : {17u, 32u, 33u, 64u}) { // grouped WMMA (`moe_wmma_w13` / `moe_wmma_w2`, kBM 16 / 64)
            check("grouped", M, true);
            check("grouped-bf16", M, false);
        }
        exl3_w4a8_moe_set_bm128_override_for_test(33); // BM = 128 route for 33 <= M
        for (uint32_t M : {33u, 48u, 64u}) check("grouped-bm128", M, true);
        p25w4_reset_hooks();

        // SIMT FP16 MoE (exl3_mul1_simt.hip): FP64 parity + rows_exact.
        {
            constexpr uint32_t kMs  = 8u;
            DeviceBuffer       wss  = dalloc(exl3_moe_simt_ws_bytes(kMs, topk, K, I, E));
            DeviceBuffer       mid  = dalloc(static_cast<uint64_t>(kMs) * topk * I * 2u);
            DeviceBuffer       ys   = dalloc(static_cast<uint64_t>(kMs) * N * 4u);
            DeviceBuffer       ys1  = dalloc(static_cast<uint64_t>(N) * 4u);
            std::vector<uint32_t> rows;
            for (uint32_t m = 0u; m < kMs; ++m) {
                launch_exl3_moe_simt_w13(st, off(d_x, uint64_t(m) * K * 2u), off(d_ids, uint64_t(m) * topk * 4u), mo.gv, mo.uv,
                                         mo.dv.suh_f16, mid.dev_ptr(), wss.dev_ptr(), 1u, topk);
                launch_exl3_moe_simt_w2(st, mid.dev_ptr(), off(d_ids, uint64_t(m) * topk * 4u), off(d_wts, uint64_t(m) * topk * 4u), mo.dv,
                                        ys1.dev_ptr(), wss.dev_ptr(), 1u, topk, true);
                const auto g = p25w4_bits(ys1, N, true);
                rows.insert(rows.end(), g.begin(), g.end());
            }
            launch_exl3_moe_simt_w13(st, d_x.dev_ptr(), d_ids.dev_ptr(), mo.gv, mo.uv, mo.dv.suh_f16, mid.dev_ptr(), wss.dev_ptr(), kMs,
                                     topk);
            launch_exl3_moe_simt_w2(st, mid.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.dv, ys.dev_ptr(), wss.dev_ptr(), kMs, topk,
                                    true);
            const auto g = p25w4_bits(ys, static_cast<size_t>(kMs) * N, true);
            d_simt_rows += p25w4_diff(g, rows);
            const auto         ref64 = p25w4_moe_ref(mo, x, idv, wtv, kMs, topk, kb);
            std::vector<float> gf(g.size());
            for (size_t i = 0u; i < gf.size(); ++i) gf[i] = bits_f32(g[i]);
            const double rl = rel_l2_f32(gf, ref64);
            CHECK(rl < 1e-2);
            worst_simt = std::max(worst_simt, rl);
        }
    }
    CHECK(d_total == 0u);
    CHECK(nonfin == 0u);
    CHECK(d_simt_rows == 0u);
    std::printf("  ok   p25w4 routed moe kb3 mul24: rel_l2(M=1 rows vs FP64)<=%.5f, every route == M=1 rows diff=%zu (%zu cases), "
                "FP16 SIMT moe rel_l2<=%.5f rows_exact diff=%zu\n",
                worst, d_total, n_cases, worst_simt, d_simt_rows);
}

// Shared-expert co-dispatch with the 3bpw routed body: `k_exl3_w4a8_p22_simt_w13_sk_shared<3>` (M = 1), `p23_dedup_w13_w10_shared<3, ..>`
// (PREQ = 0, M = 2..16), `p22_dedup_w13_shared<3, ..>` (PREQ = 1) == the standalone `moe_p22` + `shared_mlp_acc` pair.
inline void p25w4_moe_shared_tests(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, Is = 512u, kMmax = 16u;
    const bool env_route_clean = p25w4_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") &&
                                 p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") && p25w4_env_unset("MAGNETO_EXL3_MOE_SIMT_SK");
    size_t d_arm = 0u, cnt_bad = 0u, co_miss = 0u, n_cases = 0u;

    for (const uint32_t I : {512u, 256u}) {
        P25w4Moe mo;
        p25w4_make_moe(r, mo, E, 4u, K, I, N, 3u, kExl3CodebookMul24);
        // shared expert stays 4bpw (`mul24`, k_bits 4)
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
        const auto     idv = p25w4_ids(kMmax, topk, E, 2u);
        DeviceBuffer   d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 2u));

        auto pin = [&](int p22, int p23, int preq) {
            p25w4_pin_decode(1, 1, 1);
            exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(p23);
            exl3_w4a8_set_shared_fuse_p22_override_for_test(p22);
            exl3_w4a8_set_preq_override_for_test(preq);
            exl3_w4a8_set_atomic_sk_override_for_test(2);
            exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
            exl3_w4a8_set_shared_acc_override_for_test(1);
            exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
            exl3_w4a8_set_shared_w13_override_for_test(0);
            exl3_w4a8_set_shared_2k_p20_override_for_test(0);
        };
        // The `Qwen4Graph` caller pattern: `moe_p22` with the shared args, then the standalone shared MLP iff `*done == false`.
        auto run = [&](bool ref, uint32_t M, bool tp1, bool* done) {
            DeviceBuffer&     y   = ref ? y_ref : y_p;
            DeviceBuffer&     yb  = ref ? yb_ref : yb_p;
            DeviceBuffer&     sg  = ref ? sg_ref : sg_p;
            DeviceBuffer&     wsm = ref ? ws_m_ref : ws_m_p;
            DeviceBuffer&     wss = ref ? ws_s_ref : ws_s_p;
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
                launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(),
                                                sg.dev_ptr(), y.dev_ptr(), d_dnv.dev_ptr(), wss.dev_ptr(), M, 4u, true, a.y_out_bf16);
            }
            sync();
        };
        auto cmp = [&](uint32_t M, bool tp1) -> size_t {
            size_t dd = p25w4_diff(p25w4_bits(y_p, size_t(M) * N, true), p25w4_bits(y_ref, size_t(M) * N, true));
            if (tp1) dd += p25w4_diff(p25w4_bits(yb_p, size_t(M) * N, false), p25w4_bits(yb_ref, size_t(M) * N, false));
            dd += p25w4_diff(dl<uint32_t>(sg_p.view(), M), dl<uint32_t>(sg_ref.view(), M));
            return dd;
        };
        struct Arm {
            int         preq;
            uint32_t    M;
            const char* what;
        };
        const Arm arms[] = {{0, 1u, "simt_w13_sk_shared<3>"},   {0, 2u, "p23_w10_shared<3>"},  {0, 4u, "p23_w10_shared<3>"},
                            {0, 8u, "p23_w10_shared<3>"},       {0, 16u, "p23_w10_shared<3>"}, {1, 2u, "p22_dedup_shared<3>"},
                            {1, 3u, "p22_dedup_shared<3>"}};
        for (const Arm& am : arms) {
            for (const bool tp1 : {true, false}) {
                pin(0, 0, am.preq); // reference arm: co-dispatch off -> standalone shared MLP
                bool done_ref = false;
                run(true, am.M, tp1, &done_ref);
                pin(1, 1, am.preq);
                bool           done = false;
                const uint64_t c22  = p25w4_cnt(Exl3W4A8P15Kernel::kSharedFuseP22);
                const uint64_t c23  = p25w4_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23);
                run(false, am.M, tp1, &done);
                const size_t   dd  = cmp(am.M, tp1);
                const uint64_t d22 = p25w4_cnt(Exl3W4A8P15Kernel::kSharedFuseP22) - c22;
                const uint64_t d23 = p25w4_cnt(Exl3W4A8P15Kernel::kSharedFuseDedupP23) - c23;
                const bool     p23 = am.preq == 0 && am.M >= 2u;
                bool           bad = done_ref || (d22 != (done ? 1u : 0u)) || (d23 != ((done && p23) ? 1u : 0u));
                const bool     miss = env_route_clean && !done;
                if (dd != 0u || bad || miss) {
                    std::fprintf(stderr, "  FAIL p25w4 shared %s I=%u M=%u tp1=%d diff=%zu done=%d/%d d22=%llu d23=%llu\n", am.what, I, am.M,
                                 tp1 ? 1 : 0, dd, done ? 1 : 0, done_ref ? 1 : 0, static_cast<unsigned long long>(d22),
                                 static_cast<unsigned long long>(d23));
                }
                d_arm += dd;
                cnt_bad += bad ? 1u : 0u;
                co_miss += miss ? 1u : 0u;
                ++n_cases;
            }
        }
        p25w4_reset_hooks();
    }
    CHECK(d_arm == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(co_miss == 0u);
    std::printf("  ok   p25w4 shared co-dispatch with kb3 routed body (P22 simt_w13_sk / P23 dedup_w13_w10 / P22 dedup_w13_preq) == standalone: "
                "diff=%zu counter_mismatch=%zu co_miss=%zu cases=%zu\n",
                d_arm, cnt_bad, co_miss, n_cases);
}

inline void run_p25_w4_exl3_kb3_tests() {
    std::printf("[P25-W4] EXL3-INT8 mul24 k_bits 3 (3bpw): decode, dense, routed MoE (+ shared co-dispatch) parity...\n");
    P25w4HookGuard guard;
    Rng            r(2504u);
    p25w4_decode_tests(r);
    p25w4_dense_tests(r);
    p25w4_moe_tests(r);
    p25w4_moe_shared_tests(r);
}

inline void p25w4_exl3_kb3_test() { run_p25_w4_exl3_kb3_tests(); }
