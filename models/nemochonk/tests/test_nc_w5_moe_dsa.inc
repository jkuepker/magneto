// models/nemochonk/tests/test_nc_w5_moe_dsa.inc -- [NC-W5] Unit + Property Tests for:
//   Part A: Split-K DSA Decode MQA (`launch_dsa_sparse_mqa_splitk`, `MAGNETO_NC_MQA_SPLITK_W5`) vs `launch_dsa_sparse_mqa`
//   Part B: Small-M (`M = 2..32`) Expert-Deduplicated MXFP4 Decode MoE (`launch_mxfp4_moe_small_dedup`,
//           `MAGNETO_NC_MOE_DEDUP_W5`) vs `launch_mxfp4_moe_forward`
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_nemochonk_kernels_gpu.cpp`, right before its
// closing `} // namespace` (just like `test_nc_w4_fp8_moe.inc`), where `Gpu`, `galloc`, `up_bf`, `up_f32`, `up_i32`,
// `up_u8`, `dn_bf`, `dn_f32`, `dn_i32`, `dn_u8`, `Rng`, `randn_bf`, `randn_f32`, `mxfp4_quant`, `mismatches`, `f2bf`,
// `bf2f`, `CHECK`, `ST` are already in scope.
//
// Wiring (coordinator applies these 2 lines in `models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp`):
//   #include "test_nc_w5_moe_dsa.inc"   // right before `} // namespace` (after test_nc_w4_fp8_moe.inc)
//   {"nc_w5_moe_dsa", [&] { test_nc_w5_moe_dsa(g0); }},   // in `cases[]`

namespace nc_w5_moe_dsa_detail {

inline uint64_t bytes_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return uint64_t(std::max(a.size(), b.size()));
    uint64_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

inline int32_t bf16_ordered(uint16_t b) {
    if ((b & 0x7FFFu) == 0u) return 0;
    return (b & 0x8000u) != 0u ? -int32_t(b & 0x7FFFu) : int32_t(b & 0x7FFFu);
}

struct MqaCmp {
    double   max_abs   = 0.0;
    double   rel_l2    = 0.0;
    int32_t  max_ulp   = 0;
    uint64_t nonfinite = 0;
};

inline MqaCmp compare_bf16_raw(const std::vector<uint8_t>& got_b, const std::vector<uint8_t>& ref_b) {
    MqaCmp c;
    const size_t n = std::min(got_b.size(), ref_b.size()) / 2u;
    double       num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t gb = uint16_t(got_b[2u * i]) | (uint16_t(got_b[2u * i + 1u]) << 8);
        const uint16_t rb = uint16_t(ref_b[2u * i]) | (uint16_t(ref_b[2u * i + 1u]) << 8);
        const float    gf = bf2f(gb);
        const float    rf = bf2f(rb);
        if (!std::isfinite(gf) || !std::isfinite(rf)) {
            ++c.nonfinite;
            continue;
        }
        const double d = double(gf) - double(rf);
        c.max_abs      = std::max(c.max_abs, std::fabs(d));
        num += d * d;
        den += double(rf) * double(rf);
        const int32_t ulp = std::abs(bf16_ordered(gb) - bf16_ordered(rb));
        c.max_ulp         = std::max(c.max_ulp, ulp);
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return c;
}

inline void poison_nan_bf16(Gpu& g, const DeviceView& v, uint64_t n_elems) {
    std::vector<uint16_t> nan_buf(n_elems, 0x7FC0u);
    ST(g.st().upload_sync(nan_buf.data(), v, n_elems * 2u));
}

// =====================================================================================================================
// Part A: Split-K DSA Decode MQA
// =====================================================================================================================
void test_splitk_mqa(Gpu& g) {
    Rng rng(0x57354D5141ull);

    // Scratch size sanity check for production TP=2 geometry (T=16, Hq=8, hd=256 -> ~2.02 MiB).
    const uint64_t prod_scratch = nc_dsa_mqa_splitk_scratch_bytes(16u, 8u, 256u);
    CHECK(prod_scratch > (2ull << 20) && prod_scratch < (2200ull << 10),
          "nc_dsa_mqa_splitk_scratch_bytes(16,8,256) = %llu outside expected ~2.02 MiB",
          (unsigned long long)prod_scratch);

    // Test both BF16 and FP8 E4M3FN KV, both hd = 256 (production) and hd = 128, dense and sparse.
    constexpr uint32_t ptok      = 16u;
    constexpr uint32_t max_len   = 4096u;
    constexpr uint32_t topk      = 2048u;
    constexpr uint32_t kSlots    = 2u;
    constexpr uint32_t ihd       = 8u;
    const uint32_t     npg_slot  = max_len / ptok;  // 256 pages/slot
    const uint32_t     maxp      = npg_slot;
    const uint32_t     num_pages = kSlots * npg_slot + 4u;
    const uint64_t     kv_rows   = uint64_t(num_pages) * ptok;

    // Shuffled non-identity page table for 2 slots (+ 1 unused slot of all -1).
    std::vector<uint32_t> perm(num_pages);
    std::iota(perm.begin(), perm.end(), 0u);
    for (uint32_t i = num_pages - 1u; i > 0u; --i) {
        std::swap(perm[i], perm[uint32_t(rng.next() % (i + 1u))]);
    }
    std::vector<int32_t> pt(size_t(kSlots + 1u) * maxp, -1);
    for (uint32_t s = 0, idx = 0; s < kSlots; ++s) {
        for (uint32_t lp = 0; lp < npg_slot; ++lp) pt[size_t(s) * maxp + lp] = int32_t(perm[idx++]);
    }

    // Pre-build history slot/pos vectors for populating slot 0 [0..4095] and slot 1 [0..2047].
    std::vector<int32_t> hs, hp;
    hs.reserve(max_len + 2048u);
    hp.reserve(max_len + 2048u);
    for (uint32_t p = 0; p < max_len; ++p) {
        hs.push_back(0);
        hp.push_back(int32_t(p));
    }
    for (uint32_t p = 0; p < 2048u; ++p) {
        hs.push_back(1);
        hp.push_back(int32_t(p));
    }
    const uint32_t Hn = uint32_t(hs.size());

    struct Cfg {
        uint32_t hd;
        uint32_t hq;
        bool     fp8;
    };
    const Cfg cfgs[] = {
        {256u, 8u, false},
        {256u, 8u, true},
        {128u, 8u, false},
        {128u, 4u, true},
        {256u, 1u, false},
    };

    for (const Cfg& cfg : cfgs) {
        const uint32_t   hd    = cfg.hd;
        const uint32_t   hq    = cfg.hq;
        const bool       fp8   = cfg.fp8;
        const float      scale = 1.0f / std::sqrt(float(hd));
        const DeviceView dpt   = up_i32(g, pt);
        const DeviceView dhs   = up_i32(g, hs);
        const DeviceView dhp   = up_i32(g, hp);

        // Populate KV cache via launch_dsa_kv_cache_write.
        const DeviceView dk  = up_bf(g, randn_bf(rng, size_t(Hn) * hd, 0.8));
        const DeviceView dv  = up_bf(g, randn_bf(rng, size_t(Hn) * hd, 0.8));
        const DeviceView dik = galloc(g, uint64_t(Hn) * ihd * 2u);
        const uint64_t   eb  = fp8 ? 1u : 2u;
        const DeviceView kc  = galloc(g, kv_rows * hd * eb);
        const DeviceView vc  = galloc(g, kv_rows * hd * eb);
        const DeviceView ikc = galloc(g, kv_rows * ihd * eb);
        const DeviceView ks  = fp8 ? galloc(g, kv_rows * 4u) : DeviceView{};
        const DeviceView vs  = fp8 ? galloc(g, kv_rows * 4u) : DeviceView{};
        const DeviceView iks = fp8 ? galloc(g, kv_rows * 4u) : DeviceView{};
        ST(launch_dsa_kv_cache_write(g.st(), dk, dv, dik, kc, vc, ikc, dpt, dhs, dhp, Hn, maxp, ptok, hd, ihd, ks, vs,
                                     iks));

        const DeviceView scratch = galloc(g, nc_dsa_mqa_splitk_scratch_bytes(16u, hq, hd));

        // (1) Sweep L = {1, 17, 255, 2048, 4096} for T = 1 (dense + sparse when L > topk).
        for (const uint32_t L : {1u, 17u, 255u, 2048u, 4096u}) {
            const auto           qh = randn_bf(rng, size_t(hq) * hd, 0.9);
            const DeviceView     dq = up_bf(g, qh);
            const DeviceView     ds = up_i32(g, {0});
            const DeviceView     dp = up_i32(g, {int32_t(L - 1u)});
            std::vector<int32_t> tk(topk, -1);
            if (L <= topk) {
                for (uint32_t i = 0; i < L; ++i) tk[i] = int32_t(i);
            } else {
                // Ascending distinct selection of `topk` positions in [0, L-1], plus a couple -1 / out-of-range slots.
                for (uint32_t i = 0; i < topk; ++i) tk[i] = int32_t((uint64_t(i) * (L - 1u)) / topk);
                tk[17]   = -1;
                tk[1023] = int32_t(L + 5u);
            }
            const DeviceView dtk = up_i32(g, tk);

            for (const bool pass_tk : {false, true}) {
                const DeviceView tk_view = pass_tk ? dtk : DeviceView{};
                const DeviceView o_ref   = galloc(g, uint64_t(hq) * hd * 2u);
                const DeviceView o_sk    = galloc(g, uint64_t(hq) * hd * 2u);
                poison_nan_bf16(g, o_ref, uint64_t(hq) * hd);
                poison_nan_bf16(g, o_sk, uint64_t(hq) * hd);

                nc_set_mqa_splitk_w5_override_for_test(1);
                ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, ds, dp, tk_view, o_ref, 1u, maxp, ptok, hq, hd, topk,
                                         scale, ks, vs));
                ST(launch_dsa_sparse_mqa_splitk(g.st(), dq, kc, vc, dpt, ds, dp, tk_view, scratch, o_sk, 1u, maxp, ptok,
                                                hq, hd, topk, scale, ks, vs));
                const auto ref_b = dn_u8(g, o_ref, uint64_t(hq) * hd * 2u);
                const auto sk_b  = dn_u8(g, o_sk, uint64_t(hq) * hd * 2u);
                const MqaCmp c   = compare_bf16_raw(sk_b, ref_b);
                CHECK(c.nonfinite == 0u && c.rel_l2 <= 1e-3 && (c.max_ulp <= 1 || c.max_abs <= 1e-4),
                      "splitk MQA hd=%u hq=%u %s L=%u %s: max_abs=%.3e rel_l2=%.3e max_ulp=%d nonfinite=%llu", hd, hq,
                      fp8 ? "fp8" : "bf16", L, pass_tk ? "sparse" : "dense", c.max_abs, c.rel_l2, c.max_ulp,
                      (unsigned long long)c.nonfinite);
            }
        }

        // (2) Batched T = 4 and T = 16 with mixed L (1, 17, 255, 2048, 4096), both slots, and padded rows (ps < 0,
        //     sl < 0) + rows_exact (every row t in T=4 and T=16 matches T=1 0-bit-diff!).
        const uint32_t             T_big = 16u;
        const auto                 q16   = randn_bf(rng, size_t(T_big) * hq * hd, 0.9);
        const std::vector<int32_t> sl16  = {0, 1, 0, -1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 2, 0};
        const std::vector<int32_t> ps16  = {4095, 2047, 16, 100, -1, 0, 254, 2047, 15, 4095, 511, 2048, 3, 1999, 50, 0};
        std::vector<int32_t>       tk16(size_t(T_big) * topk, -1);
        for (uint32_t t = 0; t < T_big; ++t) {
            if (ps16[t] < 0) continue;
            const uint32_t L = uint32_t(ps16[t]) + 1u;
            if (L <= topk) {
                for (uint32_t i = 0; i < L; ++i) tk16[size_t(t) * topk + i] = int32_t(i);
            } else {
                for (uint32_t i = 0; i < topk; ++i) {
                    tk16[size_t(t) * topk + i] = int32_t((uint64_t(i) * (L - 1u)) / topk);
                }
                tk16[size_t(t) * topk + 5u] = -1;
            }
        }
        const DeviceView dq16  = up_bf(g, q16);
        const DeviceView dsl16 = up_i32(g, sl16);
        const DeviceView dps16 = up_i32(g, ps16);
        const DeviceView dtk16 = up_i32(g, tk16);
        const uint64_t   row_b = uint64_t(hq) * hd * 2u;

        std::vector<uint8_t> sk4_b, sk16_b;
        for (const uint32_t T : {4u, 16u}) {
            const DeviceView o_ref = galloc(g, uint64_t(T) * row_b);
            const DeviceView o_sk  = galloc(g, uint64_t(T) * row_b);
            const DeviceView o_via = galloc(g, uint64_t(T) * row_b);
            poison_nan_bf16(g, o_ref, uint64_t(T) * hq * hd);
            poison_nan_bf16(g, o_sk, uint64_t(T) * hq * hd);
            poison_nan_bf16(g, o_via, uint64_t(T) * hq * hd);

            nc_set_mqa_splitk_w5_override_for_test(1);
            ST(launch_dsa_sparse_mqa(g.st(), dq16.slice(0, T * row_b), kc, vc, dpt, dsl16.slice(0, T * 4u),
                                     dps16.slice(0, T * 4u), dtk16.slice(0, T * topk * 4u), o_ref, T, maxp, ptok, hq,
                                     hd, topk, scale, ks, vs));
            ST(launch_dsa_sparse_mqa_splitk(g.st(), dq16.slice(0, T * row_b), kc, vc, dpt, dsl16.slice(0, T * 4u),
                                            dps16.slice(0, T * 4u), dtk16.slice(0, T * topk * 4u), scratch, o_sk, T,
                                            maxp, ptok, hq, hd, topk, scale, ks, vs));
            // Also verify optional scratch_f32 integration on launch_dsa_sparse_mqa is 0-bit-diff.
            ST(launch_dsa_sparse_mqa(g.st(), dq16.slice(0, T * row_b), kc, vc, dpt, dsl16.slice(0, T * 4u),
                                     dps16.slice(0, T * 4u), dtk16.slice(0, T * topk * 4u), o_via, T, maxp, ptok, hq,
                                     hd, topk, scale, ks, vs, scratch));
            const auto   ref_b = dn_u8(g, o_ref, uint64_t(T) * row_b);
            const auto   sk_b  = dn_u8(g, o_sk, uint64_t(T) * row_b);
            const auto   via_b = dn_u8(g, o_via, uint64_t(T) * row_b);
            const MqaCmp c     = compare_bf16_raw(sk_b, ref_b);
            CHECK(c.nonfinite == 0u && c.rel_l2 <= 1e-3 && (c.max_ulp <= 1 || c.max_abs <= 1e-4),
                  "splitk MQA batch T=%u hd=%u hq=%u %s: max_abs=%.3e rel_l2=%.3e max_ulp=%d nonfinite=%llu", T, hd,
                  hq, fp8 ? "fp8" : "bf16", c.max_abs, c.rel_l2, c.max_ulp, (unsigned long long)c.nonfinite);
            CHECK(bytes_diff(sk_b, via_b) == 0u, "splitk MQA via launch_dsa_sparse_mqa scratch arg differs");

            // Padded / invalid-slot rows must be exact 0.0f (0x0000).
            for (uint32_t t = 0; t < T; ++t) {
                if (ps16[t] >= 0 && sl16[t] >= 0 && sl16[t] < int32_t(kSlots)) continue;
                uint64_t nz = 0u;
                for (uint64_t i = 0; i < row_b; ++i) nz += sk_b[t * row_b + i] != 0u;
                CHECK(nz == 0u, "splitk MQA T=%u padded/inactive row %u has %llu non-zero bytes", T, t,
                      (unsigned long long)nz);
            }
            if (T == 4u) sk4_b = sk_b;
            if (T == 16u) sk16_b = sk_b;
        }

        // rows_exact: every row t in T=4 (and T=16!) must match solo T=1 0-bit-diff.
        uint64_t rows_exact_diff = 0u;
        for (uint32_t t = 0; t < 4u; ++t) {
            const DeviceView o_solo = galloc(g, row_b);
            poison_nan_bf16(g, o_solo, uint64_t(hq) * hd);
            ST(launch_dsa_sparse_mqa_splitk(g.st(), dq16.slice(t * row_b, row_b), kc, vc, dpt,
                                            dsl16.slice(t * 4u, 4u), dps16.slice(t * 4u, 4u),
                                            dtk16.slice(uint64_t(t) * topk * 4u, uint64_t(topk) * 4u), scratch, o_solo,
                                            1u, maxp, ptok, hq, hd, topk, scale, ks, vs));
            const auto solo_b = dn_u8(g, o_solo, row_b);
            for (uint64_t i = 0; i < row_b; ++i) {
                rows_exact_diff += (solo_b[i] != sk4_b[t * row_b + i]) + (solo_b[i] != sk16_b[t * row_b + i]);
            }
        }
        CHECK(rows_exact_diff == 0u, "splitk MQA hd=%u hq=%u %s: rows_exact broken (%llu byte diffs vs T=1)", hd, hq,
              fp8 ? "fp8" : "bf16", (unsigned long long)rows_exact_diff);

        // Env override MAGNETO_NC_MQA_SPLITK_W5=0 must match launch_dsa_sparse_mqa 0-bit-diff.
        {
            const DeviceView o_off = galloc(g, 4u * row_b);
            const DeviceView o_leg = galloc(g, 4u * row_b);
            nc_set_mqa_splitk_w5_override_for_test(0);
            ST(launch_dsa_sparse_mqa_splitk(g.st(), dq16.slice(0, 4u * row_b), kc, vc, dpt, dsl16.slice(0, 16u),
                                            dps16.slice(0, 16u), dtk16.slice(0, 4u * topk * 4u), scratch, o_off, 4u,
                                            maxp, ptok, hq, hd, topk, scale, ks, vs));
            ST(launch_dsa_sparse_mqa(g.st(), dq16.slice(0, 4u * row_b), kc, vc, dpt, dsl16.slice(0, 16u),
                                     dps16.slice(0, 16u), dtk16.slice(0, 4u * topk * 4u), o_leg, 4u, maxp, ptok, hq, hd,
                                     topk, scale, ks, vs));
            nc_set_mqa_splitk_w5_override_for_test(-1);
            CHECK(bytes_diff(dn_u8(g, o_off, 4u * row_b), dn_u8(g, o_leg, 4u * row_b)) == 0u,
                  "splitk MQA override=0 did not match legacy launch_dsa_sparse_mqa 0-bit-diff");
        }

        // (3) HipGraph capture + replay with dynamic tok_pos mutations (dense -> sparse -> padded) on production hd=256.
        if (hd == 256u && hq == 8u) {
            const uint32_t   Tg   = 4u;
            const DeviceView dg_q = up_bf(g, randn_bf(rng, size_t(Tg) * hq * hd, 0.9));
            const DeviceView dg_s = up_i32(g, {0, 1, 0, 1});
            const DeviceView dg_p = up_i32(g, {16, 254, 2047, 0});
            const DeviceView dg_t = up_i32(g, std::vector<int32_t>(tk16.begin(), tk16.begin() + ptrdiff_t(Tg * topk)));
            const DeviceView dg_o = galloc(g, Tg * row_b);
            const DeviceView de_o = galloc(g, Tg * row_b);

            nc_set_mqa_splitk_w5_override_for_test(1);
            std::unique_ptr<HipGraphExec> exec;
            ST(g.st().begin_capture());
            ST(launch_dsa_sparse_mqa_splitk(g.st(), dg_q, kc, vc, dpt, dg_s, dg_p, dg_t, scratch, dg_o, Tg, maxp, ptok,
                                            hq, hd, topk, scale, ks, vs));
            ST(g.st().end_capture(&exec));
            CHECK(exec && exec->valid(), "splitk MQA HipGraph capture failed");

            const std::vector<int32_t> pos_steps[3] = {
                {16, 254, 2047, 0},
                {4095, 2047, 4095, -1},
                {-1, 16, 0, 2047},
            };
            for (int step = 0; step < 3; ++step) {
                ST(g.st().upload_sync(pos_steps[step].data(), dg_p, Tg * 4u));
                poison_nan_bf16(g, dg_o, uint64_t(Tg) * hq * hd);
                poison_nan_bf16(g, de_o, uint64_t(Tg) * hq * hd);
                ST(g.st().launch_graph(*exec));
                ST(launch_dsa_sparse_mqa_splitk(g.st(), dg_q, kc, vc, dpt, dg_s, dg_p, dg_t, scratch, de_o, Tg, maxp,
                                                ptok, hq, hd, topk, scale, ks, vs));
                CHECK(bytes_diff(dn_u8(g, dg_o, Tg * row_b), dn_u8(g, de_o, Tg * row_b)) == 0u,
                      "splitk MQA %s HipGraph replay step %d differs from eager", fp8 ? "fp8" : "bf16", step);
            }
            nc_set_mqa_splitk_w5_override_for_test(-1);
        }

        std::printf("  [W5] splitk MQA hd=%u hq=%u %-4s: dense/sparse L=1..4096, T=1/4/16, rows_exact, HipGraph OK\n",
                    hd, hq, fp8 ? "fp8" : "bf16");
        (void)g.st().synchronize();
        g.keep.clear();
    }
}

// =====================================================================================================================
// Part B: Small-M (M = 2..32) Expert-Deduplicated MXFP4 Decode MoE
// =====================================================================================================================
void run_dedup_moe_suite(Gpu& g, Rng& rng, const char* tag, uint32_t E, uint32_t topk, uint32_t k_in, uint32_t n_inter) {
    constexpr float clamp = 16.0f;

    std::vector<uint8_t> w1b, w1s, w2b, w2s;
    mxfp4_quant(randn_f32(rng, size_t(E) * n_inter * k_in, 1.0 / std::sqrt(double(k_in))), E * n_inter, k_in, &w1b,
                &w1s);
    mxfp4_quant(randn_f32(rng, size_t(E) * k_in * n_inter, 0.5 / std::sqrt(double(n_inter))), E * k_in, n_inter, &w2b,
                &w2s);
    const DeviceView dw1b = up_u8(g, w1b), dw1s = up_u8(g, w1s), dw2b = up_u8(g, w2b), dw2s = up_u8(g, w2s);

    const uint32_t   maxT   = 32u;
    const DeviceView dws    = galloc(g, mxfp4_moe_workspace_bytes(maxT, topk, n_inter, k_in));
    const DeviceView ddedup = galloc(g, nc_mxfp4_moe_small_dedup_scratch_bytes(maxT, topk));
    const DeviceView dref_o = galloc(g, uint64_t(maxT) * k_in * 2u);
    const DeviceView ddup_o = galloc(g, uint64_t(maxT) * k_in * 2u);

    auto make_ids = [&](uint32_t T, int pattern) {
        std::vector<int32_t> ids(size_t(T) * topk, -1);
        for (uint32_t t = 0; t < T; ++t) {
            if (pattern == 0) {
                // Heavy collision: ALL tokens route to the exact same `topk` experts (cnt = T, up to 32 -> 8 tiles/expert!).
                for (uint32_t k = 0; k < topk; ++k) ids[size_t(t) * topk + k] = int32_t((k * 7u) % E);
            } else if (pattern == 1) {
                // Partial overlap + invalid ids (-1 and == E) + one all-invalid token.
                if (t == T - 1u) continue;
                for (uint32_t k = 0; k < topk; ++k) {
                    const size_t p = size_t(t) * topk + k;
                    if (p % 13u == 3u) {
                        ids[p] = -1;
                    } else if (p % 29u == 5u) {
                        ids[p] = int32_t(E);
                    } else {
                        ids[p] = int32_t((k < 3u ? (k * 3u) : (rng.next() % std::min<uint32_t>(E, 24u))) % E);
                    }
                }
            } else if (pattern == 2) {
                // All distinct experts (when P <= E), cnt = 1 everywhere.
                for (uint32_t k = 0; k < topk; ++k) {
                    ids[size_t(t) * topk + k] = int32_t((size_t(t) * topk + k) % E);
                }
            } else {
                // All invalid (-1) -> *d_u_count == 0 -> exact zero output.
            }
        }
        return ids;
    };

    nc_set_moe_dedup_w5_override_for_test(1);
    for (const uint32_t T : {2u, 4u, 8u, 16u, 32u}) {
        const auto       xh  = randn_bf(rng, size_t(T) * k_in, 1.0);
        const DeviceView dx  = up_bf(g, xh);
        const uint64_t   ob  = uint64_t(T) * k_in * 2u;
        const size_t     P   = size_t(T) * topk;
        std::vector<float> wts(P);
        for (float& w : wts) w = float(0.15 + rng.uni());
        const DeviceView dwt = up_f32(g, wts);

        for (int pat = 0; pat < 4; ++pat) {
            const auto       ids = make_ids(T, pat);
            const DeviceView did = up_i32(g, ids);
            poison_nan_bf16(g, dref_o, uint64_t(T) * k_in);
            poison_nan_bf16(g, ddup_o, uint64_t(T) * k_in);

            ST(launch_mxfp4_moe_forward(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dref_o, T, E, topk, k_in,
                                        n_inter, clamp));
            ST(launch_mxfp4_moe_small_dedup(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, ddedup, ddup_o, T, E,
                                            topk, k_in, n_inter, clamp));
            const auto     rb = dn_u8(g, dref_o, ob);
            const auto     db = dn_u8(g, ddup_o, ob);
            const uint64_t d  = bytes_diff(db, rb);
            CHECK(d == 0u, "small-M dedup MoE [%s] T=%u pat=%d: %llu byte diffs vs SIMT (must be 0-bit-diff)", tag, T,
                  pat, (unsigned long long)d);
            if (pat == 3) {
                uint64_t nz = 0u;
                for (uint8_t b : db) nz += b != 0u;
                CHECK(nz == 0u, "small-M dedup MoE [%s] T=%u all-invalid: %llu non-zero bytes", tag, T,
                      (unsigned long long)nz);
            }
        }
    }

    // Fallback check: T = 1 and MAGNETO_NC_MOE_DEDUP_W5 = 0 must both match launch_mxfp4_moe_forward 0-bit-diff.
    {
        const uint32_t     T   = 4u;
        const DeviceView   dx  = up_bf(g, randn_bf(rng, size_t(T) * k_in, 1.0));
        const DeviceView   did = up_i32(g, make_ids(T, 1));
        std::vector<float> wts(size_t(T) * topk, 0.5f);
        const DeviceView   dwt = up_f32(g, wts);

        nc_set_moe_dedup_w5_override_for_test(0);
        ST(launch_mxfp4_moe_small_dedup(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, ddedup, ddup_o, T, E, topk,
                                        k_in, n_inter, clamp));
        ST(launch_mxfp4_moe_forward(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dref_o, T, E, topk, k_in,
                                    n_inter, clamp));
        nc_set_moe_dedup_w5_override_for_test(1);
        CHECK(bytes_diff(dn_u8(g, ddup_o, uint64_t(T) * k_in * 2u), dn_u8(g, dref_o, uint64_t(T) * k_in * 2u)) == 0u,
              "small-M dedup MoE [%s] override=0 differs from SIMT", tag);

        ST(launch_mxfp4_moe_small_dedup(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, ddedup, ddup_o, 1u, E, topk,
                                        k_in, n_inter, clamp));
        ST(launch_mxfp4_moe_forward(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dref_o, 1u, E, topk, k_in,
                                    n_inter, clamp));
        CHECK(bytes_diff(dn_u8(g, ddup_o, uint64_t(k_in) * 2u), dn_u8(g, dref_o, uint64_t(k_in) * 2u)) == 0u,
              "small-M dedup MoE [%s] T=1 fallback differs from SIMT", tag);
    }

    // HipGraph capture + replay at T = 16, mutating routing patterns (all-same -> distinct -> all-invalid -> mixed).
    {
        const uint32_t     Tg  = 16u;
        const uint64_t     ob  = uint64_t(Tg) * k_in * 2u;
        const DeviceView   dx  = up_bf(g, randn_bf(rng, size_t(Tg) * k_in, 1.0));
        const DeviceView   did = up_i32(g, make_ids(Tg, 0));
        std::vector<float> wts(size_t(Tg) * topk);
        for (float& w : wts) w = float(0.2 + rng.uni());
        const DeviceView dwt = up_f32(g, wts);

        std::unique_ptr<HipGraphExec> exec;
        ST(g.st().begin_capture());
        ST(launch_mxfp4_moe_small_dedup(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, ddedup, ddup_o, Tg, E, topk,
                                        k_in, n_inter, clamp));
        ST(g.st().end_capture(&exec));
        CHECK(exec && exec->valid(), "small-M dedup MoE [%s] HipGraph capture failed", tag);

        for (int pat = 0; pat < 4; ++pat) {
            const auto ids = make_ids(Tg, pat);
            ST(g.st().upload_sync(ids.data(), did, ids.size() * 4u));
            poison_nan_bf16(g, ddup_o, uint64_t(Tg) * k_in);
            poison_nan_bf16(g, dref_o, uint64_t(Tg) * k_in);
            ST(g.st().launch_graph(*exec));
            ST(launch_mxfp4_moe_forward(g.st(), dx, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dref_o, Tg, E, topk, k_in,
                                        n_inter, clamp));
            CHECK(bytes_diff(dn_u8(g, ddup_o, ob), dn_u8(g, dref_o, ob)) == 0u,
                  "small-M dedup MoE [%s] HipGraph replay pat=%d differs from SIMT", tag, pat);
        }
    }

    nc_set_moe_dedup_w5_override_for_test(-1);
    std::printf("  [W5] small-M dedup MoE %-18s (E=%u k=%u K=%u N=%u): T=2..32 0-bit-diff + HipGraph OK\n", tag, E,
                topk, k_in, n_inter);
    (void)g.st().synchronize();
    g.keep.clear();
}

void test_small_dedup_moe(Gpu& g) {
    Rng rng(0x57354D4F45ull);
    CHECK(nc_mxfp4_moe_small_dedup_scratch_bytes(32u, 10u) == 5376u,
          "nc_mxfp4_moe_small_dedup_scratch_bytes(32, 10) unexpected size");
    // (a) Full E = 512, topk = 10 routing (all-same, partial overlap, all-distinct, all-invalid) + HipGraph replay.
    run_dedup_moe_suite(g, rng, "E512_k10", 512u, 10u, 128u, 256u);
    // (b) Production NemoChonk dimensions (k_in = 768 -> kLPR=8, n_inter = 2048 -> kLPR=32 + 2 K-windows).
    run_dedup_moe_suite(g, rng, "prod_768x2048", 16u, 10u, 768u, 2048u);
    // (c) kLPR = 16 coverage (k_in = 512, n_inter = 512).
    run_dedup_moe_suite(g, rng, "lpr16_512x512", 16u, 10u, 512u, 512u);
}

} // namespace nc_w5_moe_dsa_detail

void test_nc_w5_moe_dsa(Gpu& g) {
    nc_w5_moe_dsa_detail::test_splitk_mqa(g);
    nc_w5_moe_dsa_detail::test_small_dedup_moe(g);
}
