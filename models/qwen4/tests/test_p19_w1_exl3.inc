// models/qwen4/tests/test_p19_w1_exl3.inc — Phase 19 [P19-W1] EXL3 W4A8 prefill / decode squeeze (GPU, 0-bit-diff).
//
// Textually included by `test_qwen4_exl3_gpu.cpp` INSIDE its anonymous namespace, after the GPU harness / PRNG / `rand_*` helpers and the
// `CHECK` / `CHECK_OK` macros (no includes, no `main`, no namespaces here); then call `p19w1_exl3_test();` from `main()`. Every symbol is
// prefixed `p19w1_`:
//
//   void p19w1_exl3_test();
//
// Wiring (in `test_qwen4_exl3_gpu.cpp`, NOT done by this file): `#include "test_p19_w1_exl3.inc"` after `test_p18_w1_exl3.inc`; pin the three
// P19 hooks to 0 at the top of `main()` next to the P16-W16 / P18 pins (the pre-P19 tests assert pre-P19 launch counters, e.g. `kHadqReg`
// for `launch_exl3_w4a8_dense` M = 2..16), reset them to -1 right before `p19w1_exl3_test();`:
//     exl3_w4a8_set_dense_pf_p19_override_for_test(0);       ... (-1)
//     exl3_w4a8_set_dense_fuse_q_p19_override_for_test(0);   ... (-1)
//     exl3_w4a8_moe_set_moe_pf_p19_override_for_test(0);     ... (-1)
//
//   (P19-1) `MAGNETO_EXL3_W4A8_DENSE_PF_P19` (a): `launch_exl3_w4a8_preq` + `launch_exl3_w4a8_dense_preq` at prefill M (recon min M hooked to
//           64): 1 (reconstruct-once in the `dense_ws` Split-K region, single AND multi-chunk: K = 8192 / N = 256 and K = 8192 / N = 2048
//           split into 2 chunks) vs 0 (trellis-decoding `dense_gemm`), BITWISE, F32 + BF16, M = 64 / 200 / 513 (tail rows), `k_bits`
//           4 / 6 / 8; the quantized prefix (`a_i8` / `a_scale`) is not modified by the consumer (a second `dense_preq` on the same prefix
//           is bitwise equal); `mul1` and `M < min M` keep `dense_gemm` (counter +0). Counters `kDensePreqReconP19` (+1 per call) and
//           `kDenseI8GemmP19` (+1 per chunk).
//           (b): `launch_exl3_w4a8_dense_recon` with a 2-chunk scratch: `dense_i8_gemm_p19` (1) vs `dense_i8_gemm_w16` (0) BITWISE.
//           HipGraph: `preq` + `dense_preq` captured once (P19 = 1), replayed with mutated activations == eager P19 = 0.
//   (P19-2) `MAGNETO_EXL3_W4A8_DENSE_FUSE_Q_P19`: `launch_exl3_w4a8_dense` M = 2..16 (+ M = 17 / `mul1` / `force_simt`, never fused) 1 vs 0
//           BITWISE, F32 + BF16, K = 512 / 2048 / 4096 (`kMaxIt` 2 / 4), N = 128 (ONE workgroup: a single producer quantizes every row) /
//           1024 / 2048, `k_bits` 4 / 5 / 8, Split-K heuristic (SK > 1, in-kernel atomic reduce) and forced SK = 1, `BM16_W13` 0 / 1
//           (`kRoll`, 128-workgroup Split-K). ONE persistent workspace per side, zeroed once, every shape interleaved on it: after every
//           fused call `done[0 .. 255]` must be all-zero (self-resetting handshake + Split-K counters) and the quantized prefix
//           (`a_i8`, `a_scale`) must equal the unfused chain's. Poisoned workspaces (whole workspace 0x5A, `done[]` 0xFF) stay exact and
//           end with `done[]` all-zero. 32-run determinism stress and HipGraph capture (mutated `x` replays == eager unfused).
//           Counters: `kDenseFuseQP19` +1 / `kHadqReg` +0 when fused, the reverse when not.
//   (P19-3) `MAGNETO_EXL3_W4A8_MOE_PF_P19`: grouped prefill routed MoE on the `moe_wmma_w2_bm128_8w<.., kPp>` route (BM = 128 hooked to
//           M >= 33): 1 vs 0 BITWISE on `y` (F32 + BF16) for the non-atomic `ypair` + `combine` route (default, K >= N), the `int32`
//           atomic + overflow-replay route (`MOE_NOATOMIC = 0`) and the `int64` route (`MOE_I64 = 1`), I = 256 / 512 (2 / 4 `kg`
//           groups), K = 1024 / 2048 (`rot_quant` generic / `_2048_opt`), M = 100 / 257 (tail tiles), dropped expert ids. HipGraph capture
//           (P19 = 1) replayed with mutated x / ids / wts == eager P19 = 0. Counter `kMoeW2PfP19` +1 per forward when on, 0 when off.
// Counter assertions only run when none of the route-picking env knobs listed in `p19w1_env_clean` is set. Every hook touched here is
// reset to -1 at the end (also on a failing CHECK: RAII guard).

inline void p19w1_reset_hooks() {
    exl3_w4a8_set_dense_pf_p19_override_for_test(-1);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(-1);
    exl3_w4a8_moe_set_moe_pf_p19_override_for_test(-1);
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_recon_i8_min_m_override_for_test(-1);
    exl3_w4a8_set_bm16_fused_override_for_test(-1);
    exl3_w4a8_set_hadq_reg_override_for_test(-1);
    exl3_w4a8_set_bm16_pf_override_for_test(-1);
    exl3_w4a8_set_atomic_sk_override_for_test(-1);
    exl3_w4a8_set_sk_override_for_test(-1);
    exl3_w4a8_set_bm16_w13_override_for_test(-1);
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_moe_set_moe_8w_override_for_test(-1);
    exl3_w4a8_set_prefill_w8_override_for_test(-1);
    exl3_w4a8_moe_set_bk32_override_for_test(-1);
    exl3_w4a8_moe_set_bm64_w14_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_i64_override_for_test(-1);
}

struct P19w1HookGuard {
    ~P19w1HookGuard() { p19w1_reset_hooks(); }
};

inline bool p19w1_env_unset(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0';
}

// Routes depend only on hooks pinned below, unless one of these (no hook, or read by a route predicate) is set in the environment.
inline bool p19w1_env_clean() {
    const char* const names[] = {"MAGNETO_EXL3_W4A8_DENSE_PF_P19",   "MAGNETO_EXL3_W4A8_DENSE_FUSE_Q_P19", "MAGNETO_EXL3_W4A8_MOE_PF_P19",
                                 "MAGNETO_EXL3_W4A8_SWIZZLE_W15",    "MAGNETO_EXL3_W4A8_DENSE_8W",          "MAGNETO_EXL3_W4A8_W13_W9",
                                 "MAGNETO_EXL3_W4A8_COMBINE_W12",    "MAGNETO_EXL3_W4A8_ROTQ_W12",          "MAGNETO_EXL3_W4A8_ROTQ_W10",
                                 "MAGNETO_EXL3_W4A8_BM16_NOSK_N",    "MAGNETO_EXL3_W4A8_ROTQ_OPT"};
    for (const char* n : names) {
        if (!p19w1_env_unset(n)) return false;
    }
    return true;
}

inline uint64_t p19w1_count(Exl3W4A8P15Kernel k) { return exl3_w4a8_p15_launch_count_for_test(k); }

// Raw output bits: F32 words, or BF16 halves widened to 32 bit.
inline std::vector<uint32_t> p19w1_dl_bits(const DeviceBuffer& y, size_t n, bool f32) {
    sync();
    if (f32) return dl<uint32_t>(y.view(), n);
    const auto            b = dl<uint16_t>(y.view(), n);
    std::vector<uint32_t> o(b.begin(), b.end());
    return o;
}

inline size_t p19w1_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p19w1_diff8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0u; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

inline size_t p19w1_done_nonzero(const DeviceBuffer& ws) {
    sync();
    const auto d = dl<uint32_t>(ws.view(0, 1024u), 256u);
    size_t     n = 0u;
    for (uint32_t w : d) n += (w != 0u) ? 1u : 0u;
    return n;
}

// The quantizer-visible prefix of `dense_ws` for `(M, K)`: `a_i8[M][K]` bytes + `a_scale[M]` words.
inline std::vector<uint8_t> p19w1_prefix(const DeviceBuffer& ws, uint32_t M, uint32_t K) {
    uint64_t done_off = 0u, a_i8_off = 0u, a_scale_off = 0u, done_bytes = 0u;
    exl3_w4a8_dense_ws_a_offsets(M, K, &done_off, &a_i8_off, &a_scale_off, &done_bytes);
    sync();
    std::vector<uint8_t> a = dl<uint8_t>(ws.view(a_i8_off, uint64_t(M) * K), static_cast<size_t>(uint64_t(M) * K));
    const auto           s = dl<uint8_t>(ws.view(a_scale_off, uint64_t(M) * 4u), static_cast<size_t>(M) * 4u);
    a.insert(a.end(), s.begin(), s.end());
    return a;
}

// ------------------------------------------------------------------------------------------------------------
// (P19-1) DENSE_PF_P19
// ------------------------------------------------------------------------------------------------------------
inline void p19w1_dense_pf(Rng& r, void* st, bool env_clean) {
    struct Cfg {
        uint32_t K, N, kb;
        uint8_t  cb;
    };
    const Cfg cfgs[] = {
        {2048u, 2048u, 4u, kExl3CodebookMul24}, // one chunk
        {4096u, 1024u, 6u, kExl3CodebookMul24}, // one chunk, `kMaxIt` 4 quantizer upstream
        {8192u, 256u, 8u, kExl3CodebookMul24},  // part = 1 MiB -> 128-column chunks: 2 chunks
        {8192u, 2048u, 4u, kExl3CodebookMul24}, // part = 8 MiB -> 1024-column chunks: 2 chunks
        {1024u, 512u, 5u, kExl3CodebookMul1},   // `mul1`: never rerouted
    };
    const uint32_t Ms[]  = {64u, 200u, 513u};
    constexpr uint32_t M_max = 513u;
    size_t diff_y = 0u, d_reuse = 0u, d_recon = 0u, d_graph = 0u, cnt_bad = 0u, n_recon = 0u, n_gemm = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        const bool     zs = (cf.cb == kExl3CodebookMul24);
        DeviceBuffer   d_tr = dup(rand_trellis(r, K, N, cf.kb)), d_suh = dup(rand_f16_signs(r, K));
        DeviceBuffer   d_svh = dup(rand_f16_scales(r, N, 0.04, 0.16));
        DeviceBuffer   d_x   = dup(rand_bf16(r, static_cast<size_t>(M_max) * K, 0.8));
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
        const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);
        // Expected recon chunks of the P19 preq route: `part` = 4096 * min(N, 4096) bytes for M >= 64.
        const uint64_t part   = 4096ull * std::min<uint64_t>(N, 4096u);
        const uint64_t chunk  = std::min<uint64_t>(N, ((part / K) / 128u) * 128u);
        const uint64_t chunks = (N + chunk - 1u) / chunk;

        auto pin = [&](int p19) {
            p19w1_reset_hooks();
            exl3_w4a8_set_recon_i8_w16_override_for_test(1);
            exl3_w4a8_set_recon_i8_min_m_override_for_test(64);
            exl3_w4a8_set_dense_pf_p19_override_for_test(p19);
        };
        // `preq` + `dense_preq` into `d_y` (poisoned 0xA5 first); returns the output bits.
        auto run = [&](uint32_t M, bool f32, bool requant) {
            if (requant) {
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, /*need_sum_a=*/!zs);
            }
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, f32, 4u, false);
            return p19w1_dl_bits(d_y, static_cast<size_t>(M) * N, f32);
        };

        for (uint32_t M : Ms) {
            for (bool f32 : {true, false}) {
                pin(0);
                const uint64_t a0 = p19w1_count(Exl3W4A8P15Kernel::kDensePreqReconP19);
                const auto     y0 = run(M, f32, true);
                const uint64_t a1 = p19w1_count(Exl3W4A8P15Kernel::kDensePreqReconP19);
                pin(1);
                const uint64_t g0  = p19w1_count(Exl3W4A8P15Kernel::kDenseI8GemmP19);
                const auto     y1  = run(M, f32, true);
                const uint64_t a2  = p19w1_count(Exl3W4A8P15Kernel::kDensePreqReconP19);
                const uint64_t g1  = p19w1_count(Exl3W4A8P15Kernel::kDenseI8GemmP19);
                const auto     y1b = run(M, f32, false); // same quantized prefix, second consumer: prefix untouched by the first
                const size_t   d   = p19w1_diff(y1, y0);
                if (d != 0u) {
                    std::fprintf(stderr, "  FAIL p19w1 dense_pf preq cb=%u kb=%u K=%u N=%u M=%u f32=%d diff=%zu\n", unsigned(cf.cb), cf.kb,
                                 K, N, M, f32 ? 1 : 0, d);
                }
                diff_y += d;
                d_reuse += p19w1_diff(y1b, y1);
                const uint64_t want = zs ? 1u : 0u;
                if (env_clean && (a1 - a0 != 0u || a2 - a1 != want || (g1 - g0) != want * chunks)) {
                    std::fprintf(stderr, "  FAIL p19w1 dense_pf counters K=%u N=%u M=%u off=%llu on=%llu gemm=%llu (want %llu / %llu)\n", K,
                                 N, M, static_cast<unsigned long long>(a1 - a0), static_cast<unsigned long long>(a2 - a1),
                                 static_cast<unsigned long long>(g1 - g0), static_cast<unsigned long long>(want),
                                 static_cast<unsigned long long>(want * chunks));
                    ++cnt_bad;
                }
                n_recon += static_cast<size_t>(a2 - a1);
                n_gemm += static_cast<size_t>(g1 - g0);
            }
        }
        // Below the recon min M (63 < 64): `dense_gemm` (BM = 64) either way, never counted.
        {
            pin(1);
            const uint64_t a0 = p19w1_count(Exl3W4A8P15Kernel::kDensePreqReconP19);
            const auto     y1 = run(63u, true, true);
            const uint64_t a1 = p19w1_count(Exl3W4A8P15Kernel::kDensePreqReconP19);
            pin(0);
            const auto y0 = run(63u, true, true);
            diff_y += p19w1_diff(y1, y0);
            if (env_clean && a1 != a0) ++cnt_bad;
        }

        // (b) `launch_exl3_w4a8_dense_recon` with a 2-chunk scratch: `dense_i8_gemm_p19` vs `dense_i8_gemm_w16`.
        if (zs) {
            const uint64_t sbytes = uint64_t(K) * ((N >= 256u) ? (N / 2u) : N);
            DeviceBuffer   d_sc   = dalloc(sbytes);
            for (uint32_t M : {200u, 513u}) {
                std::vector<uint32_t> yb[2];
                for (int p19 = 0; p19 < 2; ++p19) {
                    pin(p19);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    launch_exl3_w4a8_dense_recon(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), d_sc.dev_ptr(), sbytes, M, true, 4u,
                                                 false);
                    yb[p19] = p19w1_dl_bits(d_y, static_cast<size_t>(M) * N, true);
                }
                d_recon += p19w1_diff(yb[1], yb[0]);
            }
        }

        // HipGraph: `preq` + `dense_preq` (P19 = 1) captured once, replayed with mutated activations == eager P19 = 0.
        if (zs && K == 2048u) {
            constexpr uint32_t kM = 200u;
            pin(1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), kM, K, false);
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), kM, false, 4u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.5 + 0.25 * double(rep));
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p19w1_dl_bits(d_y, static_cast<size_t>(kM) * N, false);
                    pin(0);
                    const auto ye = run(kM, false, true);
                    pin(1);
                    d_graph += p19w1_diff(yg, ye);
                }
            }
        }
    }
    p19w1_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_reuse == 0u);
    CHECK(d_recon == 0u);
    CHECK(d_graph == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_recon > 0u);
        CHECK(n_gemm > n_recon); // the multi-chunk shapes launched > 1 GEMM per call
    }
    std::printf("  ok   p19w1 dense_pf preq_recon_diff=%zu reuse_diff=%zu i8gemm_p19_vs_w16_diff=%zu graph_diff=%zu recon_calls=%zu "
                "gemm_launches=%zu count_mismatch=%zu\n",
                diff_y, d_reuse, d_recon, d_graph, n_recon, n_gemm, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P19-2) DENSE_FUSE_Q_P19
// ------------------------------------------------------------------------------------------------------------
inline void p19w1_dense_fuse_q(Rng& r, void* st, bool env_clean) {
    struct Cfg {
        uint32_t K, N, kb;
        uint8_t  cb;
    };
    const Cfg cfgs[] = {
        {512u, 1024u, 4u, kExl3CodebookMul24},
        {2048u, 2048u, 4u, kExl3CodebookMul24}, // the decode `o_proj`-like shape
        {2048u, 128u, 5u, kExl3CodebookMul24},  // ONE column block: G = SK workgroups, few producers for 16 rows
        {4096u, 2048u, 8u, kExl3CodebookMul24}, // `kMaxIt` = 4
        {1024u, 512u, 5u, kExl3CodebookMul1},   // `mul1`: never fused
    };
    const std::vector<uint32_t> Ms = {2u, 16u, 5u, 3u, 9u, 4u, 15u, 8u, 17u}; // interleaved on one persistent workspace per side
    constexpr uint32_t          M_max = 17u;
    size_t diff_y = 0u, d_pre = 0u, d_poison = 0u, d_det = 0u, d_graph = 0u, done_bad = 0u, cnt_bad = 0u, n_fused = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t K = cf.K, N = cf.N;
        const bool     zs = (cf.cb == kExl3CodebookMul24);
        DeviceBuffer   d_tr = dup(rand_trellis(r, K, N, cf.kb)), d_suh = dup(rand_f16_signs(r, K));
        DeviceBuffer   d_svh = dup(rand_f16_scales(r, N, 0.04, 0.16));
        auto           xv    = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.8);
        // Row 3: all zero (amax 0 -> scale 0); row 6: one +Inf (amax inf -> scale 0 / inv 0) -- the quantizer edge cases.
        std::fill(xv.begin() + static_cast<ptrdiff_t>(3u * K), xv.begin() + static_cast<ptrdiff_t>(4u * K), static_cast<uint16_t>(0u));
        xv[static_cast<size_t>(6u) * K + 17u] = 0x7F80u;
        DeviceBuffer   d_x = dup(xv);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
        const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
        DeviceBuffer   ws_on    = dalloc(ws_bytes); // persistent, zeroed once (fused side)
        DeviceBuffer   ws_off   = dalloc(ws_bytes); // persistent, zeroed once (reference side)
        DeviceBuffer   ws_p     = dalloc(ws_bytes); // poisoned per call
        DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);

        auto pin = [&](int p19, int sk1, int w13) {
            p19w1_reset_hooks();
            exl3_w4a8_set_bm16_fused_override_for_test(0);
            exl3_w4a8_set_hadq_reg_override_for_test(1);
            exl3_w4a8_set_bm16_pf_override_for_test(4);
            exl3_w4a8_set_atomic_sk_override_for_test(2);
            exl3_w4a8_set_sk_override_for_test(sk1 != 0 ? 1 : -1);
            exl3_w4a8_set_bm16_w13_override_for_test(w13);
            exl3_w4a8_set_dense_fuse_q_p19_override_for_test(p19);
        };
        auto fwd = [&](DeviceBuffer& ws, uint32_t M, bool f32, bool force_simt, uint64_t& dq, uint64_t& dh) {
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
            const uint64_t q0 = p19w1_count(Exl3W4A8P15Kernel::kDenseFuseQP19);
            const uint64_t h0 = p19w1_count(Exl3W4A8P15Kernel::kHadqReg);
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), ws.dev_ptr(), M, f32, 2u, force_simt);
            auto y = p19w1_dl_bits(d_y, static_cast<size_t>(M) * N, f32);
            dq     = p19w1_count(Exl3W4A8P15Kernel::kDenseFuseQP19) - q0;
            dh     = p19w1_count(Exl3W4A8P15Kernel::kHadqReg) - h0;
            return y;
        };

        for (int w13 = 0; w13 < 2; ++w13) {
            for (int sk1 = 0; sk1 < 2; ++sk1) {
                for (uint32_t M : Ms) {
                    for (bool f32 : {true, false}) {
                        uint64_t dq0 = 0u, dh0 = 0u, dq1 = 0u, dh1 = 0u;
                        pin(0, sk1, w13);
                        const auto y0 = fwd(ws_off, M, f32, false, dq0, dh0);
                        const auto p0 = p19w1_prefix(ws_off, M, K);
                        pin(1, sk1, w13);
                        const auto   y1 = fwd(ws_on, M, f32, false, dq1, dh1);
                        const auto   p1 = p19w1_prefix(ws_on, M, K);
                        const size_t dn = p19w1_done_nonzero(ws_on) + p19w1_done_nonzero(ws_off);
                        const size_t d  = p19w1_diff(y1, y0);
                        const size_t dp = p19w1_diff8(p1, p0);
                        if (d != 0u || dp != 0u || dn != 0u) {
                            std::fprintf(stderr,
                                         "  FAIL p19w1 fuse_q cb=%u kb=%u K=%u N=%u M=%u f32=%d sk1=%d w13=%d diff=%zu prefix_diff=%zu "
                                         "done_nonzero=%zu\n",
                                         unsigned(cf.cb), cf.kb, K, N, M, f32 ? 1 : 0, sk1, w13, d, dp, dn);
                        }
                        diff_y += d;
                        d_pre += dp;
                        done_bad += dn;
                        const bool fused = zs && M >= 2u && M <= 16u;
                        // `kHadqReg` +1 on both sides for `mul24` (the fused route also counts its in-kernel register quantizer).
                        if (env_clean && (dq0 != 0u || dq1 != (fused ? 1u : 0u) || dh0 != (zs ? 1u : 0u) || dh1 != dh0)) {
                            std::fprintf(stderr, "  FAIL p19w1 fuse_q counters K=%u N=%u M=%u fq=%llu/%llu hadq=%llu/%llu\n", K, N, M,
                                         static_cast<unsigned long long>(dq0), static_cast<unsigned long long>(dq1),
                                         static_cast<unsigned long long>(dh0), static_cast<unsigned long long>(dh1));
                            ++cnt_bad;
                        }
                        n_fused += static_cast<size_t>(dq1);
                    }
                }
            }
        }

        // `force_simt` (and M below `wmma_min_m` is the same branch): never fused, unchanged.
        {
            uint64_t dq0 = 0u, dh0 = 0u, dq1 = 0u, dh1 = 0u;
            pin(0, 0, 0);
            const auto y0 = fwd(ws_off, 8u, true, true, dq0, dh0);
            pin(1, 0, 0);
            const auto y1 = fwd(ws_on, 8u, true, true, dq1, dh1);
            diff_y += p19w1_diff(y1, y0);
            if (env_clean && dq1 != 0u) ++cnt_bad;
        }
        if (!zs) continue;

        // Poisoned workspaces: the whole workspace 0x5A (handshake / Split-K counters >= every limit), then `done[]` only 0xFF.
        for (int pv = 0; pv < 2; ++pv) {
            for (uint32_t M : {16u, 2u, 7u}) {
                uint64_t dq = 0u, dh = 0u;
                pin(0, 0, 0);
                const auto y0 = fwd(ws_off, M, true, false, dq, dh);
                pin(1, 0, 0);
                if (pv == 0) CHECK_OK(gpu.st->memset_async(ws_p.view(), 0x5A, ws_bytes));
                else         CHECK_OK(gpu.st->memset_async(ws_p.view(0, 1024u), 0xFF, 1024u));
                const auto   y1 = fwd(ws_p, M, true, false, dq, dh);
                const size_t dn = p19w1_done_nonzero(ws_p);
                const size_t d  = p19w1_diff(y1, y0);
                if (d != 0u || dn != 0u) {
                    std::fprintf(stderr, "  FAIL p19w1 fuse_q poison=%d K=%u N=%u M=%u diff=%zu done_nonzero=%zu\n", pv, K, N, M, d, dn);
                }
                d_poison += d;
                done_bad += dn;
            }
        }

        // Determinism / race stress: 32 consecutive fused runs on the persistent workspace == the unfused reference.
        for (uint32_t M : {16u, 4u}) {
            uint64_t dq = 0u, dh = 0u;
            pin(0, 0, 0);
            const auto ref = fwd(ws_off, M, true, false, dq, dh);
            pin(1, 0, 0);
            for (int rep = 0; rep < 32; ++rep) d_det += p19w1_diff(fwd(ws_on, M, true, false, dq, dh), ref);
            done_bad += p19w1_done_nonzero(ws_on);
        }

        // HipGraph: capture the fused launch once (persistent workspace, no memset inside), replay with mutated `x` in the SAME buffer.
        for (uint32_t kM : {16u, 5u}) {
            pin(1, 0, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), ws_on.dev_ptr(), kM, false, 2u, false);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec == nullptr || !exec->valid()) continue;
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const auto nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.4 + 0.3 * double(rep));
                upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto yg = p19w1_dl_bits(d_y, static_cast<size_t>(kM) * N, false);
                done_bad += p19w1_done_nonzero(ws_on);
                uint64_t dq = 0u, dh = 0u;
                pin(0, 0, 0);
                const auto ye = fwd(ws_off, kM, false, false, dq, dh);
                pin(1, 0, 0);
                d_graph += p19w1_diff(yg, ye);
            }
        }
    }
    p19w1_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_pre == 0u);
    CHECK(d_poison == 0u);
    CHECK(d_det == 0u);
    CHECK(d_graph == 0u);
    CHECK(done_bad == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_fused > 0u);
    }
    std::printf("  ok   p19w1 fuse_q diff=%zu prefix_diff=%zu poison_diff=%zu determinism_diff=%zu graph_diff=%zu done_nonzero=%zu "
                "fused_launches=%zu count_mismatch=%zu\n",
                diff_y, d_pre, d_poison, d_det, d_graph, done_bad, n_fused, cnt_bad);
}

// ------------------------------------------------------------------------------------------------------------
// (P19-3) MOE_PF_P19
// ------------------------------------------------------------------------------------------------------------
inline void p19w1_moe_pf(Rng& r, void* st, bool env_clean) {
    struct Cfg {
        uint32_t E, topk, K, I, N, kbg, kbu, kbd;
    };
    const Cfg cfgs[] = {
        {8u, 4u, 1024u, 256u, 512u, 4u, 4u, 4u},  // 2 `kg` groups, generic `rot_quant`
        {8u, 4u, 2048u, 512u, 1024u, 4u, 5u, 6u}, // 4 `kg` groups (the Qwen4 I), `rot_quant_2048_opt`
    };
    constexpr uint32_t M_max = 257u;
    size_t diff_y = 0u, d_graph = 0u, cnt_bad = 0u, n_p19 = 0u;

    for (const Cfg& cf : cfgs) {
        const uint32_t E = cf.E, topk = cf.topk, K = cf.K, I = cf.I, N = cf.N;
        const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbg);
        const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * cf.kbu);
        const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * cf.kbd);
        std::vector<int16_t>  tgv(E * e_tr_g), tuv(E * e_tr_u), tdv(E * e_tr_d);
        std::vector<uint16_t> gsuh(size_t(E) * K), usuh(size_t(E) * K), dsuh(size_t(E) * I);
        std::vector<uint16_t> gsvh(size_t(E) * I), usvh(size_t(E) * I), dsvh(size_t(E) * N);
        for (uint32_t e = 0u; e < E; ++e) {
            const auto a = rand_trellis(r, K, I, cf.kbg), b = rand_trellis(r, K, I, cf.kbu), c = rand_trellis(r, I, N, cf.kbd);
            std::copy(a.begin(), a.end(), tgv.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(b.begin(), b.end(), tuv.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(c.begin(), c.end(), tdv.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
            std::copy(s0.begin(), s0.end(), gsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
            std::copy(s1.begin(), s1.end(), usuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
            std::copy(s2.begin(), s2.end(), dsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
            const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
            const auto v2 = rand_f16_scales(r, N, 0.05, 0.18);
            std::copy(v0.begin(), v0.end(), gsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
            std::copy(v1.begin(), v1.end(), usvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
            std::copy(v2.begin(), v2.end(), dsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * N));
        }
        DeviceBuffer     d_tg = dup(tgv), d_tu = dup(tuv), d_td = dup(tdv);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, cf.kbg, kExl3CodebookMul24};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, cf.kbu, kExl3CodebookMul24};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, cf.kbd, kExl3CodebookMul24};

        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);

        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.85);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                const uint32_t p = m * topk + k;
                ids[p] = static_cast<int32_t>((m * 5u + k * 3u + (m >> 4)) % E);
                if ((p % 13u) == 12u) ids[p] = -1; // dropped
                wts[p] = static_cast<float>((1.0 / double(topk)) * (1.0 + 0.125 * double(k)));
            }
        }
        DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);

        // route: 0 = default (non-atomic `ypair` + combine, K >= N), 1 = `MOE_NOATOMIC = 0` (`int32` atomic + replay), 2 = `MOE_I64 = 1`.
        auto pin = [&](int p19, int route) {
            p19w1_reset_hooks();
            exl3_w4a8_moe_set_bm128_override_for_test(33);
            exl3_w4a8_moe_set_bm64_w14_override_for_test(0);
            exl3_w4a8_moe_set_moe_8w_override_for_test(1);
            exl3_w4a8_set_prefill_w8_override_for_test(1);
            exl3_w4a8_moe_set_bk32_override_for_test(1);
            exl3_w4a8_moe_set_noatomic_override_for_test(route == 1 ? 0 : 1);
            exl3_w4a8_moe_set_i64_override_for_test(route == 2 ? 1 : 3);
            exl3_w4a8_moe_set_moe_pf_p19_override_for_test(p19);
        };
        auto fwd = [&](uint32_t M, bool f32, uint64_t& dc) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
            const uint64_t c0 = p19w1_count(Exl3W4A8P15Kernel::kMoeW2PfP19);
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(), d_ws.dev_ptr(), M,
                                         topk, f32, 4u);
            auto y = p19w1_dl_bits(d_y, static_cast<size_t>(M) * N, f32);
            dc     = p19w1_count(Exl3W4A8P15Kernel::kMoeW2PfP19) - c0;
            return y;
        };

        for (int route = 0; route < 3; ++route) {
            for (uint32_t M : {100u, 257u}) {
                for (bool f32 : {true, false}) {
                    uint64_t c_off = 0u, c_on = 0u;
                    pin(0, route);
                    const auto   y0 = fwd(M, f32, c_off);
                    pin(1, route);
                    const auto   y1 = fwd(M, f32, c_on);
                    const size_t d  = p19w1_diff(y1, y0);
                    if (d != 0u) {
                        std::fprintf(stderr, "  FAIL p19w1 moe_pf K=%u I=%u N=%u route=%d M=%u f32=%d diff=%zu\n", K, I, N, route, M, f32 ? 1 : 0,
                                     d);
                    }
                    diff_y += d;
                    if (env_clean && (c_off != 0u || c_on != 1u)) {
                        std::fprintf(stderr, "  FAIL p19w1 moe_pf counter route=%d M=%u off=%llu on=%llu\n", route, M,
                                     static_cast<unsigned long long>(c_off), static_cast<unsigned long long>(c_on));
                        ++cnt_bad;
                    }
                    n_p19 += static_cast<size_t>(c_on);
                }
            }
        }

        // HipGraph (default route, P19 = 1): one capture, replays with mutated x / ids / wts in the SAME buffers == eager P19 = 0.
        {
            constexpr uint32_t kM = 100u;
            pin(1, 0);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(), d_ws.dev_ptr(), kM,
                                         topk, true, 4u);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 1u; rep <= 3u; ++rep) {
                    const auto           nx = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.6 + 0.1 * double(rep));
                    std::vector<int32_t> nids(M_max * topk);
                    std::vector<float>   nwts(M_max * topk);
                    for (uint32_t m = 0u; m < M_max; ++m) {
                        for (uint32_t k = 0u; k < topk; ++k) {
                            nids[m * topk + k] = static_cast<int32_t>((m * (rep + 2u) + k * 3u + rep) % E);
                            if (rep == 2u && k == 1u) nids[m * topk + k] = -1;
                            nwts[m * topk + k] = static_cast<float>((0.5 + 0.0625 * double(rep)) * (1.0 + 0.25 * double(k)) / double(topk));
                        }
                    }
                    upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
                    upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0u, ws_bytes));
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xA5, uint64_t(M_max) * N * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    const auto yg = p19w1_dl_bits(d_y, static_cast<size_t>(kM) * N, true);
                    uint64_t   dc = 0u;
                    pin(0, 0);
                    const auto ye = fwd(kM, true, dc);
                    pin(1, 0);
                    d_graph += p19w1_diff(yg, ye);
                }
            }
        }
    }
    p19w1_reset_hooks();
    CHECK(diff_y == 0u);
    CHECK(d_graph == 0u);
    if (env_clean) {
        CHECK(cnt_bad == 0u);
        CHECK(n_p19 > 0u);
    }
    std::printf("  ok   p19w1 moe_pf diff=%zu graph_diff=%zu p19_launches=%zu count_mismatch=%zu\n", diff_y, d_graph, n_p19, cnt_bad);
}

[[maybe_unused]] void p19w1_exl3_test() {
    std::printf("[p19-w1] EXL3 W4A8: preq reconstruct-once + 2-deep i8 GEMM, fused-quantizer bm16, w2 mid prefetch (0-bit-diff)...\n");
    Rng         r(19001);
    void* const st = gpu.st->native_handle();

    const P19w1HookGuard hook_guard{};
    p19w1_reset_hooks();
    const bool env_clean = p19w1_env_clean();

    p19w1_dense_pf(r, st, env_clean);
    p19w1_dense_fuse_q(r, st, env_clean);
    p19w1_moe_pf(r, st, env_clean);

    p19w1_reset_hooks();
    std::printf("[p19-w1] done\n");
}
