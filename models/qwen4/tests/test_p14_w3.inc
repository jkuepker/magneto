// models/qwen4/tests/test_p14_w3.inc -- [p14-w3] direct-register EXL3 HeadScreen WMMA, DFlash2 Q4_0 g32 linears,
// TP = 2 on-device top-16 merge + P2P epoch-flag kernels.
//
// NOT a standalone TU and it #includes nothing. It has TWO sections, each for a different GPU test TU (each section
// uses only that TU's harness helpers). Include it INSIDE the TU's anonymous namespace, after the harness helpers and
// after the last existing test, with exactly one of the selector macros defined:
//
//   test_qwen4_exl3_gpu.cpp      (needs "exl3_head_screen.hpp", already included by that TU):
//       #define MAGNETO_P14W3_HS_SECTION 1
//       #include "test_p14_w3.inc"
//       #undef MAGNETO_P14W3_HS_SECTION
//     and call `test_p14_w3_hs_direct();` and `test_p14_w3_hs_shard_no_fallback();` from main(). Helpers used: CHECK,
//     CHECK_OK, gpu, sync, dalloc, dup, dl, Rng, rand_bf16, rand_trellis, rand_f16_signs, rand_f16_scales.
//
//   test_qwen4_kernels_gpu.cpp   (needs "../src/qwen4_dflash.hpp", already included by that TU):
//       #define MAGNETO_P14W3_DFLASH_SECTION 1
//       #include "test_p14_w3.inc"
//       #undef MAGNETO_P14W3_DFLASH_SECTION
//     and call `test_p14_w3_dflash_q4();`, `test_p14_w3_merge_top16();` and `test_p14_w3_p2p_loopback();` from main().
//     Helpers used: CHECK, CHECK_OK, gpu (`dev`, `st`), sync, dalloc, dup, dl, upload_bytes, Rng (`uni`, `gauss`,
//     `below`), rand_bf16, f2b, b2f, ulp_dist.
//
// Asserts:
//   HS.  `MAGNETO_EXL3_HS_WMMA_DIRECT` = 1 (direct-register main loop) vs 0 (legacy LDS transpose), toggled with setenv
//        (the switch is read on every launch): for M in {1, 4, 8, 15}, both `launch_exl3_hs_pipeline` (4-bit bound screen,
//        q2 = null so the 4-bit WMMA screen runs for M >= 4) and `launch_exl3_hs_top16_wmma` (q2 = null): output ids and
//        value bits, the whole `u_buf` region of the workspace, and (pipeline) every row's candidate count are
//        bit-identical. Shapes: V = 124,160 (the real TP = 2 vocab shard: 480 screen blocks x 128 rows = 61,440-row tile
//        stride, so every wave's prefetch crosses row tiles) with K = 128 (every chunk crosses a tile) and K = 384 (odd
//        chunk count), and V = 66,560 with K = 2048.
//   HS2. [P14-W3b] TP = 2 shard, flat logits (V = 124,160, K = 2048, M = 8): candidate lists overflow 8192 yet
//        need_fb == late_fb == 0 on every row (dedup + xrow and dedup per row), top-1 bit-exact vs the dense exact
//        gemv in those modes and in the legacy rescore, DFlash2 top-16 values exact / distinct / descending.
//   Q4.  [P14-W3b] every `launch_linear_q4_0` output is BIT-EXACT vs a CPU replica of the kernel math (downloaded
//        activation block, decoded levels / scales, `q4_split_waves` FMA order); the fused SwiGLU's pre-activations are
//        replicated exactly (silu with the host expf: <= 1 BF16 ulp) and it equals silu(gate) * up of the plain linear.  Q4_0 weights (qkv 2560 x 2048, down 2048 x 6144, conv kp 512 x 2048, gate|up 12288 x 2048) at M in {1, 8, 16}:
//        `launch_linear_q4_0` vs the BF16 reference rel_l2 < 0.09 on EVERY matrix (gate|up included, as a plain 12288-row
//        linear at M = 8); the fused `launch_swiglu_gu_q4_0` output gets an extra BF16 check at < 0.13 (the product of two
//        independently quantized projections compounds their error); both vs the CPU dequantization of
//        the DOWNLOADED packed bytes + scales rel_l2 < 1.5e-2 (pins the nibble layout independently of the quantizer);
//        per-group weight error ||w - w_hat|| / ||w|| < 0.2 on average; bitwise determinism; rows >= M never written;
//        `q4_shape_supported` gate values.
//   MG.  `launch_dflash_p2p_merge_top16` vs a CPU replica of the host merge in `head_and_top16` (sanitize v * mult,
//        non-finite -> -3.0e38f, std::sort by value desc then global id asc, take 16): ids and value bits identical, with
//        ties within and across ranks, NaN, +-Inf, +-0.0, -3.0e38f, multiplier overflow, mult in {1, 2, 0.75}, local-only
//        (n_remote = 0) mode, k in {1, 7, 15}, several calls reusing the output buffers.
//   P2P. Single-GPU loopback of `push_bf16` / `push_top16` / `wait_flag` (fine-grained buffers on the same device): the
//        payload lands, ctrl epochs advance in lockstep (pushed == consumed == call count), error word stays 0.

#if defined(MAGNETO_P14W3_HS_SECTION)

[[maybe_unused]] void test_p14_w3_hs_direct() {
    namespace mk = magneto::kernels;
    std::printf("[p14-w3] EXL3 HeadScreen direct-register WMMA vs legacy LDS twin (0-bit diff)\n");
    Rng r(14031u);

    const char* const kEnv     = "MAGNETO_EXL3_HS_WMMA_DIRECT";
    const char* const prev_env = std::getenv(kEnv);
    const std::string prev_val = prev_env != nullptr ? std::string(prev_env) : std::string();
    const bool        had_prev = prev_env != nullptr;

    struct Case {
        uint32_t V, K, k_bits;
        uint8_t  cb;
    };
    const Case cases[] = {{124160u, 128u, 4u, 2u}, {124160u, 384u, 8u, 2u}, {66560u, 2048u, 6u, 3u}};
    constexpr uint32_t kRows = 16u;
    const uint32_t     Ms[]  = {1u, 4u, 8u, 15u};

    for (const Case& c : cases) {
        const uint32_t V = c.V, K = c.K;
        const auto     tr  = rand_trellis(r, K, V, c.k_bits);
        const auto     suh = rand_f16_signs(r, K);
        const auto     svh = rand_f16_scales(r, V, 0.05, 0.06);
        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh);
        mk::Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, c.k_bits, c.cb};
        CHECK(mk::exl3_hs_view_supported(wv));
        CHECK(mk::exl3_hs_top16_supported(15u, V, K));

        const uint32_t chunk_n = std::min<uint32_t>(V, 2048u);
        const auto     sz      = mk::exl3_hs_table_sizes(V, K);
        const uint64_t ws_bytes = mk::exl3_hs_workspace_bytes(kRows, V);
        DeviceBuffer   d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer   d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer   d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer   d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer   d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer   d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer   d_ws    = dalloc(ws_bytes);
        DeviceBuffer   d_xrot  = dalloc(static_cast<uint64_t>(kRows) * K * 2u);
        DeviceBuffer   d_x     = dup(rand_bf16(r, static_cast<size_t>(kRows) * K, 1.0));
        DeviceBuffer   d_ids   = dalloc(static_cast<uint64_t>(kRows) * 16u * 4u);
        DeviceBuffer   d_vals  = dalloc(static_cast<uint64_t>(kRows) * 16u * 4u);
        mk::launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                 d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), nullptr, nullptr);
        sync();

        struct Out {
            std::vector<int32_t>  ids;
            std::vector<uint32_t> vals;
            std::vector<uint32_t> ubuf;
            std::vector<uint32_t> cand;
        };
        const uint64_t Vp = (static_cast<uint64_t>(V) + 3u) & ~3ULL;
        auto run = [&](bool direct, bool top16, uint32_t M) {
            Out o;
            CHECK(setenv(kEnv, direct ? "1" : "0", 1) == 0);
            const uint32_t rows  = std::min<uint32_t>(M, kRows);
            const uint64_t u_len = (static_cast<uint64_t>(rows) * Vp * 4u + 255u) & ~255ULL;
            const uint64_t u_off = mk::exl3_hs_workspace_bytes(M, V) - u_len;  // `u_buf` is the LAST workspace region
            const uint32_t per   = top16 ? 16u : 1u;
            CHECK_OK(gpu.st->memset_async(d_ws.view(u_off, u_len), 0xA5, u_len));
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(kRows) * 16u * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0xFF, static_cast<uint64_t>(kRows) * 16u * 4u));
            if (top16) {
                mk::launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                              d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                              d_vals.dev_ptr(), M, nullptr);
            } else {
                mk::launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                            d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                            d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, nullptr, nullptr);
            }
            sync();
            o.ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * per);
            o.vals = dl<uint32_t>(d_vals.view(), static_cast<size_t>(M) * per);
            o.ubuf = dl<uint32_t>(d_ws.view(u_off, u_len), static_cast<size_t>(rows) * Vp);
            if (!top16) {
                for (uint32_t m = 0u; m < rows; ++m) {
                    mk::Exl3HsRowStats rs{};
                    mk::exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &rs);
                    o.cand.push_back(rs.cand_cnt);
                    o.cand.push_back(rs.need_fb);
                    o.cand.push_back(rs.late_fb);
                }
            }
            return o;
        };

        for (const bool top16 : {false, true}) {
            for (const uint32_t M : Ms) {
                const Out a = run(true, top16, M);
                const Out b = run(false, top16, M);
                const bool ids_eq  = a.ids == b.ids;
                const bool vals_eq = a.vals == b.vals;
                const bool ubuf_eq = a.ubuf == b.ubuf;
                const bool cand_eq = a.cand == b.cand;
                size_t     ubad    = 0u;
                for (size_t i = 0u; i < a.ubuf.size() && i < b.ubuf.size(); ++i) ubad += (a.ubuf[i] != b.ubuf[i]) ? 1u : 0u;
                bool ids_ok = true;  // every output id is a real vocabulary row
                for (const int32_t id : a.ids) ids_ok = ids_ok && id >= 0 && static_cast<uint32_t>(id) < V;
                CHECK(ids_eq);
                CHECK(vals_eq);
                CHECK(ubuf_eq);
                CHECK(cand_eq);
                CHECK(ids_ok);
                std::printf("  %s  %-8s V=%-6u K=%-4u kb=%u cb=%u M=%-2u ids=%s vals=%s u_buf=%s (%zu diff) cand=%s\n",
                            (ids_eq && vals_eq && ubuf_eq && cand_eq && ids_ok) ? "ok  " : "FAIL", top16 ? "top16" : "pipeline",
                            V, K, c.k_bits, static_cast<unsigned>(c.cb), M, ids_eq ? "eq" : "DIFF", vals_eq ? "eq" : "DIFF",
                            ubuf_eq ? "eq" : "DIFF", ubad, cand_eq ? "eq" : "DIFF");
            }
        }
    }
    if (had_prev) {
        (void)setenv(kEnv, prev_val.c_str(), 1);
    } else {
        (void)unsetenv(kEnv);
    }
}

// [P14-W3b] TP = 2 shard regression: a vocabulary shard WITHOUT a dominant token (flat column scales, no boosted
// columns) has its seed in a flat logit region, and the rigorous 4-bit bound admits far more than `kHsCandCap` = 8192
// candidates. Before the fix that set `late_fb` and every verify step paid the full-vocabulary fallback. Asserts, for
// V = 124,160 (the real shard), K = 2048, M = 8:
//   * the scenario really overflows (some row has cand_cnt > 8192), yet need_fb == 0 && late_fb == 0 on EVERY row with
//     the default dedup rescore, both with cross-row dedup (xrow = 1) and per-row dedup (xrow = 0);
//   * top-1 (id, value bits) == the dense exact `launch_exl3_gemv_mr` argmax (lowest id on ties) in both modes, and
//     == the legacy rescore (dedup = 0, which still falls back on overflow) -> exact parity unchanged;
//   * the DFlash2 top-16 (`launch_exl3_hs_top16_wmma`): every returned value is the dense exact logit of its id (bits),
//     ids distinct and in range, values descending; recall of the dense top-16 is reported.
[[maybe_unused]] void test_p14_w3_hs_shard_no_fallback() {
    namespace mk = magneto::kernels;
    std::printf("[p14-w3] EXL3 HeadScreen TP=2 shard (flat logits, candidate overflow): no fallback, exact top-1/top-16\n");
    Rng r(14035u);
    constexpr uint32_t V = 124160u, K = 2048u, M = 8u, kRows = 16u, kCap = 8192u;
    constexpr uint32_t k_bits = 4u;
    constexpr uint8_t  cb     = 2u;

    const auto   tr  = rand_trellis(r, K, V, k_bits);
    const auto   suh = rand_f16_signs(r, K);
    const auto   svh = rand_f16_scales(r, V, 0.050, 0.051);  // flat: no column dominates
    DeviceBuffer d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh);
    mk::Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits, cb};
    CHECK(mk::exl3_hs_view_supported(wv));

    const uint32_t chunk_n = 2048u;
    const auto     sz      = mk::exl3_hs_table_sizes(V, K);
    DeviceBuffer   d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
    DeviceBuffer   d_q4    = dalloc(sz.q4_bytes);
    DeviceBuffer   d_gs    = dalloc(sz.gscale_bytes);
    DeviceBuffer   d_beta  = dalloc(sz.beta_bytes);
    DeviceBuffer   d_srow  = dalloc(sz.srow_bytes);
    DeviceBuffer   d_wl2   = dalloc(sz.wl2_bytes);
    DeviceBuffer   d_ws    = dalloc(mk::exl3_hs_workspace_bytes(kRows, V));
    DeviceBuffer   d_xrot  = dalloc(static_cast<uint64_t>(kRows) * K * 2u);
    DeviceBuffer   d_x     = dup(rand_bf16(r, static_cast<size_t>(kRows) * K, 1.0));
    DeviceBuffer   d_ref   = dalloc(static_cast<uint64_t>(M) * V * 4u);
    DeviceBuffer   d_ids   = dalloc(static_cast<uint64_t>(kRows) * 16u * 4u);
    DeviceBuffer   d_vals  = dalloc(static_cast<uint64_t>(kRows) * 16u * 4u);
    mk::launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), nullptr, nullptr);
    mk::launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M, true, d_xrot.dev_ptr(), nullptr);
    sync();
    const auto ref = dl<float>(d_ref.view(), static_cast<size_t>(M) * V);
    std::vector<int32_t>  ref_id(M, -1);
    std::vector<uint32_t> ref_bits(M, 0u);
    for (uint32_t m = 0u; m < M; ++m) {
        float best = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < V; ++v) {
            const float lv = ref[static_cast<size_t>(m) * V + v];
            if (std::isfinite(lv) && (ref_id[m] < 0 || lv > best)) {
                ref_id[m] = static_cast<int32_t>(v);
                best      = lv;
            }
        }
        std::memcpy(&ref_bits[m], &best, 4);
    }

    struct Run {
        std::vector<int32_t>            ids;
        std::vector<uint32_t>           bits;
        std::vector<mk::Exl3HsRowStats> st;
    };
    auto run_pipe = [&]() {
        CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
        CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
        mk::launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                    d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(),
                                    d_ids.dev_ptr(), d_vals.dev_ptr(), M, nullptr, nullptr, nullptr);
        sync();
        Run o;
        o.ids  = dl<int32_t>(d_ids.view(), M);
        o.bits = dl<uint32_t>(d_vals.view(), M);
        o.st.resize(M);
        for (uint32_t m = 0u; m < M; ++m) mk::exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &o.st[m]);
        return o;
    };

    mk::exl3_hs_set_mode_override_for_test(-1, 0);  // 4-bit screen (q2 is not passed anyway)
    for (const int mode : {1, 0, -1}) {  // 1 = dedup + xrow, 0 = dedup per row, -1 = legacy rescore (dedup off)
        mk::exl3_hs_set_dedup_override_for_test(mode >= 0 ? 1 : 0, 0);
        mk::exl3_hs_set_w2_override_for_test(-1, mode == 1 ? 1 : 0);
        const Run o = run_pipe();
        uint32_t  n_ovf = 0u, n_fb = 0u, max_cnt = 0u;
        bool      top1_ok = true;
        for (uint32_t m = 0u; m < M; ++m) {
            n_ovf += (o.st[m].cand_cnt > kCap) ? 1u : 0u;
            n_fb += (o.st[m].need_fb | o.st[m].late_fb) != 0u ? 1u : 0u;
            max_cnt = std::max(max_cnt, o.st[m].cand_cnt);
            top1_ok = top1_ok && o.ids[m] == ref_id[m] && o.bits[m] == ref_bits[m];
        }
        CHECK(top1_ok);
        if (mode >= 0) {
            CHECK(n_ovf > 0u);  // the scenario must exercise the overflow path
            CHECK(n_fb == 0u);  // ... and no row may fall back
        }
        std::printf("  %s  %-14s rows with cand_cnt > %u: %u (max %u), need_fb|late_fb rows: %u, top-1 == dense: %s\n",
                    (top1_ok && (mode < 0 || (n_ovf > 0u && n_fb == 0u))) ? "ok  " : "FAIL",
                    mode == 1 ? "dedup+xrow" : (mode == 0 ? "dedup per-row" : "legacy rescore"), kCap, n_ovf, max_cnt, n_fb,
                    top1_ok ? "yes" : "NO");
    }
    mk::exl3_hs_set_dedup_override_for_test(-1, 0);
    mk::exl3_hs_set_w2_override_for_test(-1, -1);
    mk::exl3_hs_set_mode_override_for_test(-1, -1);

    // DFlash2 top-16 on the same shard: exact values, distinct ids, descending; recall of the dense top-16 reported.
    CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 16u * 4u));
    mk::launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                  d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M,
                                  nullptr);
    sync();
    const auto t_ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
    const auto t_vals = dl<float>(d_vals.view(), static_cast<size_t>(M) * 16u);
    size_t     bad = 0u, hit = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* rv = &ref[static_cast<size_t>(m) * V];
        for (uint32_t k = 0u; k < 16u; ++k) {
            const int32_t id = t_ids[m * 16u + k];
            const float   v  = t_vals[m * 16u + k];
            bool          ok = id >= 0 && static_cast<uint32_t>(id) < V && std::memcmp(&v, &rv[id], 4) == 0 &&
                      (k == 0u || !(v > t_vals[m * 16u + k - 1u]));
            for (uint32_t j = 0u; j < k && ok; ++j) ok = t_ids[m * 16u + j] != id;
            bad += ok ? 0u : 1u;
        }
        std::vector<uint32_t> idx(V);
        std::iota(idx.begin(), idx.end(), 0u);
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                          [&](uint32_t a, uint32_t b) { return rv[a] > rv[b] || (rv[a] == rv[b] && a < b); });
        for (uint32_t i = 0u; i < 16u; ++i) {
            for (uint32_t k = 0u; k < 16u; ++k) hit += (t_ids[m * 16u + k] == static_cast<int32_t>(idx[i])) ? 1u : 0u;
        }
    }
    CHECK(bad == 0u);
    std::printf("  %s  top16 M=%u: %zu non-exact / out-of-order / duplicate entries, recall of dense top-16 %.2f %%\n",
                bad == 0u ? "ok  " : "FAIL", M, bad, 100.0 * static_cast<double>(hit) / (16.0 * M));
}

#endif  // MAGNETO_P14W3_HS_SECTION

#if defined(MAGNETO_P14W3_DFLASH_SECTION)

inline double p14w3_fp16_to_f64(uint16_t h) {
    const int    e = (h >> 10) & 31, m = h & 1023;
    const double s = (h & 0x8000u) ? -1.0 : 1.0;
    if (e == 0) return s * std::ldexp(static_cast<double>(m), -24);
    if (e == 31) return std::numeric_limits<double>::quiet_NaN();
    return s * std::ldexp(static_cast<double>(1024 + m), e - 25);
}

inline double p14w3_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

// A downloaded Q4_0 matrix ([P14-W3b] layout, see `k_dflash_q8` in qwen4_dflash.hpp), decoded independently of the
// kernels: `lv` = signed levels [N, K], `sc` = float scales [N, G] (from the tiled [N / 16][G][16] fp16 table).
struct P14w3Q4 {
    std::vector<int8_t> lv;
    std::vector<float>  sc;
};
inline P14w3Q4 p14w3_decode_q4(const std::vector<uint8_t>& q, const std::vector<uint16_t>& s, size_t N, size_t K) {
    P14w3Q4      d;
    const size_t G = K / 32u;
    d.lv.assign(N * K, 0);
    d.sc.assign(N * G, 0.0f);
    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < G; ++g) {
            d.sc[n * G + g] = static_cast<float>(p14w3_fp16_to_f64(s[((n / 16u) * G + g) * 16u + (n % 16u)]));
            const uint8_t* b = &q[n * (K / 2u) + (g >> 2) * 64u + ((g & 3u) >> 1) * 32u + (g & 1u) * 8u];
            for (size_t hh = 0; hh < 2u; ++hh) {
                for (size_t j = 0; j < 8u; ++j) {
                    const uint8_t by = b[16u * hh + j];
                    d.lv[n * K + g * 32u + 16u * hh + j]      = static_cast<int8_t>(static_cast<int>(by & 15u) - 8);
                    d.lv[n * K + g * 32u + 16u * hh + 8u + j] = static_cast<int8_t>(static_cast<int>(by >> 4) - 8);
                }
            }
        }
    }
    return d;
}

// Bit-exact CPU replica of one Q4_0 kernel output (pre-BF16 F32 sum) from the DOWNLOADED activation block (`a8` int8
// [Mpad, K], `as` f32 [Mpad / 16][G][16]): per wave w (`W` = `q4_split_waves`), groups [w G / W, (w + 1) G / W) in
// ascending order, acc = fmaf(float(int32 dot), s_w * s_a, acc); then the W partials added in wave order.
inline float p14w3_q4_replica(const P14w3Q4& d, const std::vector<int8_t>& a8, const std::vector<float>& as, size_t K,
                              uint32_t W, size_t m, size_t n) {
    const size_t G  = K / 32u;
    const size_t GW = G / W;
    float        v  = 0.0f;
    for (uint32_t w = 0; w < W; ++w) {
        float acc = 0.0f;
        for (size_t g = w * GW; g < (w + 1u) * GW; ++g) {
            int32_t t = 0;
            for (size_t k = 0; k < 32u; ++k) {
                t += static_cast<int32_t>(a8[m * K + g * 32u + k]) * static_cast<int32_t>(d.lv[n * K + g * 32u + k]);
            }
            const float sa = as[((m / 16u) * G + g) * 16u + (m % 16u)];
            const float p  = d.sc[n * G + g] * sa;
            acc            = std::fma(static_cast<float>(t), p, acc);
        }
        v = (w == 0u) ? acc : v + acc;
    }
    return v;
}

[[maybe_unused]] void test_p14_w3_dflash_q4() {
    namespace kq = magneto::qwen4::k_dflash_q8;
    std::printf("[p14-w3] DFlash2 Q4_0 g32 linear + fused gate/up/SwiGLU vs BF16 / dequant references\n");
    Rng r(14032u);

    CHECK(kq::q4_shape_supported(512u, 2048u));     // conv kernel projection
    CHECK(kq::q4_shape_supported(2560u, 2048u));    // qkv
    CHECK(kq::q4_shape_supported(2048u, 6144u));    // down
    CHECK(!kq::q4_shape_supported(512u, 256u));     // K < 512
    CHECK(!kq::q4_shape_supported(512u, 1056u));    // K % 32 == 0 but not the kernels' K % 512
    CHECK(!kq::q4_shape_supported(520u, 2048u));    // N % 16 != 0
    CHECK(kq::q4_weight_bytes(16u, 2048u) == 16u * 1024u);

    // Linears: the spec bound 0.09 vs BF16. Fused gate|up|SwiGLU multiplies TWO independently Q4-quantized projections
    // (silu(g) * u: their ~8 % errors add in quadrature, scaled by g silu'(g) / silu(g) ~ 1 for the large outputs), so
    // its BF16 bound is 0.13; its dequant bound (kernel vs exact math on the same Q4 weights) stays 1.5e-2.
    constexpr double kRelBf16Lin = 0.09;
    constexpr double kRelBf16Gu  = 0.13;
    constexpr double kRelDeq     = 1.5e-2;
    void* const      hs       = gpu.st->native_handle();

    struct Shape {
        const char* name;
        uint32_t    N, K;
        bool        gu;  // fused gate|up|SwiGLU: N = 2 I
    };
    const Shape shapes[] = {{"qkv", 2560u, 2048u, false},
                            {"down", 2048u, 6144u, false},
                            {"conv_kp", 512u, 2048u, false},
                            {"gate_up", 12288u, 2048u, true}};
    const uint32_t Ms[] = {1u, 8u, 16u};

    for (const Shape& sh : shapes) {
        const uint32_t N = sh.N, K = sh.K, G = K / 32u;
        const auto     wb   = rand_bf16(r, static_cast<size_t>(N) * K, 0.05);
        DeviceBuffer   d_w  = dup(wb);
        DeviceBuffer   d_q  = dalloc(kq::q4_weight_bytes(N, K));
        DeviceBuffer   d_s  = dalloc(static_cast<uint64_t>(N) * G * 2u);
        CHECK(kq::launch_quantize_weight_q4_0(hs, d_w.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(), N, K) == 0);
        sync();
        const auto q_h = dl<uint8_t>(d_q.view(), static_cast<size_t>(N) * (K / 2u));
        const auto s_h = dl<uint16_t>(d_s.view(), static_cast<size_t>(N) * G);
        const P14w3Q4 dq = p14w3_decode_q4(q_h, s_h, N, K);
        std::vector<double> w_hat(static_cast<size_t>(N) * K);
        for (size_t n = 0; n < N; ++n) {
            for (size_t k = 0; k < K; ++k) {
                w_hat[n * K + k] = static_cast<double>(dq.lv[n * K + k]) * static_cast<double>(dq.sc[n * G + k / 32u]);
            }
        }

        // Per-group weight reconstruction error (quantizer quality, independent of the kernels).
        double rel_sum = 0.0, rel_max = 0.0;
        size_t n_grp   = 0u;
        for (size_t n = 0; n < N; ++n) {
            for (size_t g = 0; g < G; ++g) {
                double e2 = 0.0, w2 = 0.0;
                for (size_t i = 0; i < 32u; ++i) {
                    const double w = static_cast<double>(b2f(wb[n * K + g * 32u + i]));
                    const double d = w - w_hat[n * K + g * 32u + i];
                    e2 += d * d;
                    w2 += w * w;
                }
                if (w2 > 0.0) {
                    const double rel = std::sqrt(e2 / w2);
                    rel_sum += rel;
                    rel_max = std::max(rel_max, rel);
                    ++n_grp;
                }
            }
        }
        const double rel_mean = n_grp != 0u ? rel_sum / static_cast<double>(n_grp) : 1.0;
        CHECK(rel_mean < 0.2);
        CHECK(rel_max < 0.5);

        for (const uint32_t M : Ms) {
            const uint32_t Nout = sh.gu ? N / 2u : N;
            const auto     xb   = rand_bf16(r, static_cast<size_t>(M) * K, 1.0);
            DeviceBuffer   d_x  = dup(xb);
            DeviceBuffer   d_a  = dalloc(kq::q8_act_bytes(M, K));
            DeviceBuffer   d_as = dalloc(kq::q8_act_scale_bytes(M, K));
            const uint64_t yb   = static_cast<uint64_t>(kq::q8_pad_rows(M)) * Nout * 2u;
            DeviceBuffer   d_y  = dalloc(yb, false);
            DeviceBuffer   d_y2 = dalloc(yb, false);
            CHECK_OK(gpu.st->memset_async(d_y.view(), 0xEE, yb));
            CHECK_OK(gpu.st->memset_async(d_y2.view(), 0x11, yb));
            CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
            for (DeviceBuffer* out : {&d_y, &d_y2}) {
                if (sh.gu) {
                    CHECK(kq::launch_swiglu_gu_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                    out->dev_ptr(), M, Nout, K) == 0);
                } else {
                    CHECK(kq::launch_linear_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                 out->dev_ptr(), M, Nout, K) == 0);
                }
            }
            sync();
            const auto y  = dl<uint16_t>(d_y.view(), static_cast<size_t>(kq::q8_pad_rows(M)) * Nout);
            const auto y2 = dl<uint16_t>(d_y2.view(), static_cast<size_t>(kq::q8_pad_rows(M)) * Nout);

            // [P14-W3b] Bit-exact replica of the kernel math on the downloaded activation block (linear: every output
            // identical bits; fused SwiGLU: gate / up pre-activations replicated exactly, then silu with the HOST expf,
            // which may differ from the device expf by an ulp -> <= 1 BF16 ulp allowed there). Plus the quality bound
            // vs BF16 weights in double, and the dequant reference (exact math on the Q4 weights) in double.
            const auto     a8_h = dl<int8_t>(d_a.view(), static_cast<size_t>(kq::q8_pad_rows(M)) * K);
            const auto     as_h = dl<float>(d_as.view(), static_cast<size_t>(kq::q8_pad_rows(M)) * G);
            const uint32_t W    = kq::q4_split_waves(Nout, K);
            std::vector<double> got(static_cast<size_t>(M) * Nout), ref_bf(got.size()), ref_dq(got.size());
            size_t n_exact = 0u;
            int    max_ulp = 0;
            for (size_t m = 0; m < M; ++m) {
                const auto dot = [&](size_t row, bool deq) {
                    double acc = 0.0;
                    for (size_t k = 0; k < K; ++k) {
                        const double x = static_cast<double>(b2f(xb[m * K + k]));
                        const double w = deq ? w_hat[row * K + k] : static_cast<double>(b2f(wb[row * K + k]));
                        acc += x * w;
                    }
                    return acc;
                };
                for (size_t n = 0; n < Nout; ++n) {
                    got[m * Nout + n] = static_cast<double>(b2f(y[m * Nout + n]));
                    for (int deq = 0; deq < 2; ++deq) {
                        double v = 0.0;
                        if (sh.gu) {
                            const double g = static_cast<double>(b2f(f2b(static_cast<float>(dot(n, deq != 0)))));
                            const double u = static_cast<double>(b2f(f2b(static_cast<float>(dot(Nout + n, deq != 0)))));
                            v              = g / (1.0 + std::exp(-g)) * u;
                        } else {
                            v = dot(n, deq != 0);
                        }
                        (deq != 0 ? ref_dq : ref_bf)[m * Nout + n] = v;
                    }
                    uint16_t rep = 0;
                    if (sh.gu) {
                        const float g = b2f(f2b(p14w3_q4_replica(dq, a8_h, as_h, K, W, m, n)));
                        const float u = b2f(f2b(p14w3_q4_replica(dq, a8_h, as_h, K, W, m, Nout + n)));
                        const float s = g / (1.0f + std::exp(-g));
                        rep           = f2b(s * u);
                    } else {
                        rep = f2b(p14w3_q4_replica(dq, a8_h, as_h, K, W, m, n));
                    }
                    const uint16_t gb = y[m * Nout + n];
                    n_exact += (gb == rep) ? 1u : 0u;
                    max_ulp = std::max(max_ulp, ulp_dist(gb, rep));
                }
            }
            const size_t n_out    = static_cast<size_t>(M) * Nout;
            const bool   exact_ok = sh.gu ? (max_ulp <= 1) : (n_exact == n_out);
            CHECK(exact_ok);
            std::printf("  %s  %-8s N=%-5u K=%-4u M=%-2u split=%u waves: %zu / %zu outputs bit-exact vs CPU replica "
                        "(max %d bf16 ulp%s)\n",
                        exact_ok ? "ok  " : "FAIL", sh.name, N, K, M, W, n_exact, n_out, max_ulp,
                        sh.gu ? ", host vs device expf" : "");
            const double rl_bf = p14w3_rel_l2(got, ref_bf);
            const double rl_dq = p14w3_rel_l2(got, ref_dq);
            bool         det   = true;  // two launches, identical bits
            for (size_t i = 0; i < static_cast<size_t>(M) * Nout; ++i) det = det && (y[i] == y2[i]);
            bool untouched = true;  // padded rows [M, Mpad) keep the 0xEE sentinel
            for (size_t i = static_cast<size_t>(M) * Nout; i < y.size(); ++i) untouched = untouched && (y[i] == 0xEEEEu);
            bool finite = true;
            for (const double v : got) finite = finite && std::isfinite(v);
            // The gate|up matrix as a PLAIN linear too (all 2 I rows): every Q4 matrix meets the spec 0.09 bound.
            if (sh.gu && M == 8u) {
                DeviceBuffer d_yl = dalloc(static_cast<uint64_t>(kq::q8_pad_rows(M)) * N * 2u);
                CHECK(kq::launch_linear_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(), d_yl.dev_ptr(),
                                             M, N, K) == 0);
                sync();
                const auto          yl = dl<uint16_t>(d_yl.view(), static_cast<size_t>(M) * N);
                const uint32_t      Wl = kq::q4_split_waves(N, K);
                std::vector<double> gl(yl.size()), rl(yl.size());
                size_t              lin_exact = 0u, gu_pre_ok = 0u;
                for (size_t m = 0; m < M; ++m) {
                    for (size_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (size_t k = 0; k < K; ++k) {
                            acc += static_cast<double>(b2f(xb[m * K + k])) * static_cast<double>(b2f(wb[n * K + k]));
                        }
                        rl[m * N + n] = acc;
                        gl[m * N + n] = static_cast<double>(b2f(yl[m * N + n]));
                        lin_exact += (yl[m * N + n] == f2b(p14w3_q4_replica(dq, a8_h, as_h, K, Wl, m, n))) ? 1u : 0u;
                    }
                    // Same split for N = 2 I and N = I -> the fused kernel's gate / up pre-activations ARE these outputs:
                    // its result must be silu(gate) * up of them (host expf: <= 1 BF16 ulp).
                    if (Wl == W) {
                        for (size_t n = 0; n < Nout; ++n) {
                            const float g = b2f(yl[m * N + n]), u = b2f(yl[m * N + Nout + n]);
                            gu_pre_ok += (ulp_dist(y[m * Nout + n], f2b(g / (1.0f + std::exp(-g)) * u)) <= 1) ? 1u : 0u;
                        }
                    }
                }
                const double rl_lin = p14w3_rel_l2(gl, rl);
                CHECK(rl_lin < kRelBf16Lin);
                CHECK(lin_exact == yl.size());
                CHECK(Wl != W || gu_pre_ok == static_cast<size_t>(M) * Nout);
                std::printf("  %s  %-8s N=%-5u K=%-4u M=%-2u plain linear rel_l2(bf16)=%.4f (< %.2f), %zu / %zu bit-exact, "
                            "fused == silu(gate) * up of it: %zu / %zu\n",
                            (rl_lin < kRelBf16Lin && lin_exact == yl.size()) ? "ok  " : "FAIL", "gu_lin", N, K, M, rl_lin,
                            kRelBf16Lin, lin_exact, yl.size(), gu_pre_ok, static_cast<size_t>(M) * Nout);
            }
            const double kRelBf16 = sh.gu ? kRelBf16Gu : kRelBf16Lin;
            CHECK(rl_bf < kRelBf16);
            CHECK(rl_dq < kRelDeq);
            CHECK(det);
            CHECK(untouched);
            CHECK(finite);
            std::printf("  %s  %-8s N=%-5u K=%-4u M=%-2u rel_l2(bf16)=%.4f (< %.2f) rel_l2(dequant)=%.2e (< %.1e) "
                        "w_grp_rel(mean=%.4f max=%.4f) det=%d pad_untouched=%d\n",
                        (rl_bf < kRelBf16 && rl_dq < kRelDeq && det && untouched && finite) ? "ok  " : "FAIL", sh.name, N,
                        K, M, rl_bf, kRelBf16, rl_dq, kRelDeq, rel_mean, rel_max, det ? 1 : 0, untouched ? 1 : 0);
        }
    }
}

// CPU replica of the host merge in `Qwen4DFlashDrafter::head_and_top16` (the reference the device merge must match).
inline void p14w3_merge_ref(const std::vector<int32_t>& i0, const std::vector<float>& v0, int32_t b0,
                            const std::vector<int32_t>& i1, const std::vector<float>& v1, int32_t b1, bool remote,
                            float mult, uint32_t k, std::vector<int32_t>& oi, std::vector<float>& ov) {
    oi.assign(static_cast<size_t>(k) * 16u, 0);
    ov.assign(static_cast<size_t>(k) * 16u, 0.0f);
    std::vector<std::pair<float, int32_t>> pairs;
    for (uint32_t i = 0; i < k; ++i) {
        pairs.clear();
        for (uint32_t rr = 0; rr < (remote ? 2u : 1u); ++rr) {
            for (uint32_t j = 0; j < 16u; ++j) {
                const size_t o = static_cast<size_t>(i) * 16u + j;
                float        v = (rr == 0u ? v0[o] : v1[o]) * mult;
                if (!std::isfinite(v)) v = -3.0e38f;
                pairs.emplace_back(v, (rr == 0u ? i0[o] : i1[o]) + (rr == 0u ? b0 : b1));
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (uint32_t j = 0; j < 16u; ++j) {
            oi[static_cast<size_t>(i) * 16u + j] = pairs[j].second;
            ov[static_cast<size_t>(i) * 16u + j] = pairs[j].first;
        }
    }
}

[[maybe_unused]] void test_p14_w3_merge_top16() {
    namespace kp = magneto::qwen4::k_dflash_p2p;
    std::printf("[p14-w3] TP=2 on-device top-16 merge vs the host merge (ties / NaN / Inf / +-0 / multiplier)\n");
    Rng r(14033u);
    void* const hs = gpu.st->native_handle();

    constexpr uint32_t kMaxK  = 16u;
    constexpr int32_t  kBase1 = 124160;
    const float        kNaN   = std::numeric_limits<float>::quiet_NaN();
    const float        kInf   = std::numeric_limits<float>::infinity();
    const float        pool[] = {-1.0f, -0.5f, 0.0f, -0.0f, 0.5f, 1.0f, 2.0f, 2.0f, 7.25f, -3.0e38f, 3.0e38f,
                                 kNaN,  kInf,  -kInf, 1.0e-30f, -1.0e-30f};

    const uint64_t nb     = static_cast<uint64_t>(kMaxK) * 16u * 4u;
    DeviceBuffer   d_i0   = dalloc(nb), d_v0 = dalloc(nb), d_i1 = dalloc(nb), d_v1 = dalloc(nb);
    DeviceBuffer   d_oi   = dalloc(nb), d_ov = dalloc(nb);
    size_t         n_case = 0u, n_bad = 0u;

    auto gen = [&](uint32_t k, std::vector<int32_t>& ids, std::vector<float>& vals, bool distinct_desc) {
        ids.assign(static_cast<size_t>(k) * 16u, 0);
        vals.assign(static_cast<size_t>(k) * 16u, 0.0f);
        for (uint32_t i = 0; i < k; ++i) {
            // Distinct rank-local ids (a real per-rank top-16 never repeats an id).
            std::vector<int32_t> used;
            for (uint32_t j = 0; j < 16u; ++j) {
                int32_t id = 0;
                for (;;) {
                    id = static_cast<int32_t>(r.below(64u));  // small range -> many cross-rank id interleavings
                    if (std::find(used.begin(), used.end(), id) == used.end()) break;
                }
                used.push_back(id);
                ids[static_cast<size_t>(i) * 16u + j] = id;
                vals[static_cast<size_t>(i) * 16u + j] =
                    (r.below(4u) == 0u) ? pool[r.below(static_cast<uint32_t>(sizeof(pool) / sizeof(pool[0])))]
                                        : static_cast<float>(static_cast<int32_t>(r.below(9u)) - 4) * 0.5f;
            }
            if (distinct_desc) {  // like a real exact top-16: descending values (NaN keyed as -inf: strict weak order)
                const auto key = [](float x) { return std::isnan(x) ? -std::numeric_limits<float>::infinity() : x; };
                std::sort(vals.begin() + static_cast<std::ptrdiff_t>(i) * 16, vals.begin() + static_cast<std::ptrdiff_t>(i + 1u) * 16,
                          [&key](float a, float b) { return key(a) > key(b); });
            }
        }
    };

    std::vector<int32_t> i0, i1, ri, gi;
    std::vector<float>   v0, v1, rv, gv;
    for (const uint32_t k : {1u, 7u, 15u}) {
        for (const float mult : {1.0f, 2.0f, 0.75f}) {
            for (const bool remote : {true, false}) {
                for (int rep = 0; rep < 3; ++rep) {  // several calls reusing the same output buffers
                    gen(k, i0, v0, rep == 0);
                    gen(k, i1, v1, rep == 0);
                    const uint64_t bytes = static_cast<uint64_t>(k) * 16u * 4u;
                    upload_bytes(d_i0.view(), i0.data(), bytes);
                    upload_bytes(d_v0.view(), v0.data(), bytes);
                    upload_bytes(d_i1.view(), i1.data(), bytes);
                    upload_bytes(d_v1.view(), v1.data(), bytes);
                    CHECK_OK(gpu.st->memset_async(d_oi.view(), 0xFF, nb));
                    CHECK_OK(gpu.st->memset_async(d_ov.view(), 0xFF, nb));
                    CHECK(kp::launch_dflash_p2p_merge_top16(hs, d_i0.dev_ptr(), d_v0.dev_ptr(), 0, d_i1.dev_ptr(),
                                                            d_v1.dev_ptr(), kBase1, remote ? 16u : 0u, mult,
                                                            d_oi.dev_ptr(), d_ov.dev_ptr(), k) == 0);
                    sync();
                    gi = dl<int32_t>(d_oi.view(), static_cast<size_t>(k) * 16u);
                    gv = dl<float>(d_ov.view(), static_cast<size_t>(k) * 16u);
                    p14w3_merge_ref(i0, v0, 0, i1, v1, kBase1, remote, mult, k, ri, rv);
                    bool same = gi == ri;
                    for (size_t t = 0; t < rv.size() && same; ++t) {
                        uint32_t a = 0u, b = 0u;
                        std::memcpy(&a, &gv[t], 4);
                        std::memcpy(&b, &rv[t], 4);
                        same = (a == b);
                    }
                    ++n_case;
                    if (!same) {
                        ++n_bad;
                        std::fprintf(stderr, "  merge mismatch: k=%u mult=%g remote=%d rep=%d\n", k,
                                     static_cast<double>(mult), remote ? 1 : 0, rep);
                    }
                    CHECK(same);
                }
            }
        }
    }
    // Argument validation: n_remote must be 0 or 16.
    CHECK(kp::launch_dflash_p2p_merge_top16(hs, d_i0.dev_ptr(), d_v0.dev_ptr(), 0, d_i1.dev_ptr(), d_v1.dev_ptr(), kBase1,
                                            8u, 1.0f, d_oi.dev_ptr(), d_ov.dev_ptr(), 1u) != 0);
    sync();
    std::printf("  %s  merge_top16 %zu cases bit-identical to the host merge (%zu mismatches)\n", n_bad == 0u ? "ok  " : "FAIL",
                n_case, n_bad);
}

// Single-GPU loopback of the P2P epoch-flag protocol kernels (the producer and consumer are the same device).
[[maybe_unused]] void test_p14_w3_p2p_loopback() {
    namespace kp = magneto::qwen4::k_dflash_p2p;
    std::printf("[p14-w3] P2P push / wait epoch-flag kernels (single-GPU loopback)\n");
    Rng r(14034u);
    void* const hs = gpu.st->native_handle();

    constexpr uint32_t kRowsMax = 8u, kH = 2048u;
    const uint64_t     pay      = static_cast<uint64_t>(kRowsMax) * kH * 2u;
    DeviceBuffer       recv, top_recv;
    const Status       a1 = gpu.dev->alloc_finegrained(kp::kFlagBytes + pay, &recv);
    const Status       a2 = a1.ok() ? gpu.dev->alloc_finegrained(kp::kFlagBytes + 2u * kRowsMax * 16u * 4u, &top_recv) : a1;
    if (!a1.ok() || !a2.ok()) {
        std::printf("  skip  fine-grained VRAM unavailable (%s)\n", (!a1.ok() ? a1 : a2).message.c_str());
        return;
    }
    DeviceBuffer ctrl_p = dalloc(kp::kCtrlBytes), ctrl_c = dalloc(kp::kCtrlBytes);  // producer / consumer ctrl
    CHECK_OK(gpu.st->memset_async(recv.view(), 0u, kp::kFlagBytes + pay));
    CHECK_OK(gpu.st->memset_async(top_recv.view(), 0u, kp::kFlagBytes + 2u * kRowsMax * 16u * 4u));
    constexpr uint64_t kSpin = 1u << 24;  // bounded: a protocol bug must not hang the GPU

    bool all_ok = true;
    for (uint32_t call = 1u; call <= 3u; ++call) {
        const uint32_t k   = (call == 2u) ? kRowsMax : call;  // 1, 8, 3 rows
        const uint64_t hb  = static_cast<uint64_t>(k) * kH * 2u;
        const auto     src = rand_bf16(r, static_cast<size_t>(k) * kH, 1.0);
        DeviceBuffer   d_src = dup(src);
        CHECK(kp::launch_dflash_p2p_push_bf16(hs, d_src.dev_ptr(), static_cast<uint8_t*>(recv.dev_ptr()) + kp::kFlagBytes, hb,
                                              recv.dev_ptr(), ctrl_p.dev_ptr()) == 0);
        CHECK(kp::launch_dflash_p2p_wait_flag(hs, recv.dev_ptr(), ctrl_c.dev_ptr(), kSpin) == 0);
        // top-16 push into the second buffer: producer = ctrl_c (its pushed counter), consumer = ctrl_p (its consumed one)
        std::vector<int32_t> ids(static_cast<size_t>(k) * 16u);
        std::vector<float>   vals(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i]  = static_cast<int32_t>(r.below(124160u));
            vals[i] = static_cast<float>(r.gauss());
        }
        DeviceBuffer d_ids = dup(ids), d_vals = dup(vals);
        uint8_t* const tb = static_cast<uint8_t*>(top_recv.dev_ptr());
        CHECK(kp::launch_dflash_p2p_push_top16(hs, d_ids.dev_ptr(), d_vals.dev_ptr(), tb + kp::kFlagBytes,
                                               tb + kp::kFlagBytes + kRowsMax * 16u * 4u, k, tb, ctrl_c.dev_ptr()) == 0);
        CHECK(kp::launch_dflash_p2p_wait_flag(hs, tb, ctrl_p.dev_ptr(), kSpin) == 0);
        sync();
        const auto got  = dl<uint16_t>(recv.view(kp::kFlagBytes, hb), static_cast<size_t>(k) * kH);
        const auto gids = dl<int32_t>(top_recv.view(kp::kFlagBytes, ids.size() * 4u), ids.size());
        const auto gval = dl<float>(top_recv.view(kp::kFlagBytes + kRowsMax * 16u * 4u, vals.size() * 4u), vals.size());
        const auto cp   = dl<uint64_t>(ctrl_p.view(), 3u);
        const auto cc   = dl<uint64_t>(ctrl_c.view(), 3u);
        const auto f0   = dl<uint64_t>(recv.view(0, 8u), 1u);
        const auto f1   = dl<uint64_t>(top_recv.view(0, 8u), 1u);
        const bool pay_ok = got == src && gids == ids && std::memcmp(gval.data(), vals.data(), vals.size() * 4u) == 0;
        // producer ctrl_p: pushed = call (hidden), consumed = call (top-16); consumer ctrl_c: pushed = call (top-16),
        // consumed = call (hidden); both flags = call; no error bits.
        const bool ep_ok = cp[0] == call && cp[1] == call && cc[0] == call && cc[1] == call && cp[2] == 0u && cc[2] == 0u &&
                           f0[0] == call && f1[0] == call;
        CHECK(pay_ok);
        CHECK(ep_ok);
        all_ok = all_ok && pay_ok && ep_ok;
    }
    std::printf("  %s  3 loopback calls: payloads landed, epochs in lockstep, no spin timeouts\n", all_ok ? "ok  " : "FAIL");
}

#endif  // MAGNETO_P14W3_DFLASH_SECTION
