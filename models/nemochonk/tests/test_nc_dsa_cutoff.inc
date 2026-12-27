// models/nemochonk/tests/test_nc_dsa_cutoff.inc -- Unit + Property Tests for 1-Pass Sampled Block-Cutoff DSA Top-K
// Select (`k_nc_idx_select_sampled`, `launch_dsa_indexer_select`, `MAGNETO_NC_DSA_CUTOFF_1PASS`) vs legacy 4-pass
// radix select (`k_nc_idx_select`).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_nemochonk_kernels_gpu.cpp`, right before its
// closing `} // namespace`, where `Gpu`, `galloc`, `up_bf`, `up_f32`, `up_i32`, `dn_i32`, `Rng`, `randn_bf`,
// `CHECK`, `ST` are already in scope.

namespace nc_dsa_cutoff_detail {

inline uint32_t okey_host(float f) {
    if (std::isnan(f)) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if (f == 0.0f) u = 0u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

inline float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::vector<int32_t> ref_select_scores_host(const float* row, uint32_t L, uint32_t topk) {
    std::vector<int32_t> out(topk, -1);
    if (L <= topk) {
        for (uint32_t i = 0; i < L; ++i) out[i] = int32_t(i);
        return out;
    }
    std::vector<uint32_t> idx(L);
    std::iota(idx.begin(), idx.end(), 0u);
    std::nth_element(idx.begin(), idx.begin() + ptrdiff_t(topk), idx.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t ka = okey_host(row[a]);
        const uint32_t kb = okey_host(row[b]);
        return ka > kb || (ka == kb && a < b);
    });
    std::sort(idx.begin(), idx.begin() + ptrdiff_t(topk));
    for (uint32_t i = 0; i < topk; ++i) out[i] = int32_t(idx[i]);
    return out;
}

enum class DistKind : int {
    Uniform = 0,
    HeavyTail,
    ManyTiesAtCutoff,
    AllIdentical,
    AntiSampleOvershoot,
    AntiSampleUndershoot,
    NegInfNanZeros,
    AllNan,
    MostlyNan,
};

inline const char* dist_name(DistKind d) {
    switch (d) {
        case DistKind::Uniform: return "uniform";
        case DistKind::HeavyTail: return "heavy_tail";
        case DistKind::ManyTiesAtCutoff: return "many_ties_cutoff";
        case DistKind::AllIdentical: return "all_identical";
        case DistKind::AntiSampleOvershoot: return "anti_sample_overshoot";
        case DistKind::AntiSampleUndershoot: return "anti_sample_undershoot";
        case DistKind::NegInfNanZeros: return "neg_inf_nan_zeros";
        case DistKind::AllNan: return "all_nan";
        case DistKind::MostlyNan: return "mostly_nan";
    }
    return "unknown";
}

inline void fill_row_scores(Rng& rng, DistKind kind, uint32_t L, uint32_t topk, float* dst) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();
    const float snan = bits_to_f32(0xFFC00001u);  // negative quiet NaN payload

    switch (kind) {
        case DistKind::Uniform:
            for (uint32_t i = 0; i < L; ++i) dst[i] = float(rng.uni() * 20.0 - 10.0);
            break;

        case DistKind::HeavyTail:
            for (uint32_t i = 0; i < L; ++i) {
                const double u = std::max(rng.uni(), 1e-6);
                float        v = float(-std::log(u) * (rng.uni() < 0.05 ? 12.0 : 1.0));
                if (L > 256u && i >= L - 256u) v += 6.0f;  // recency spike at the tail
                dst[i] = v;
            }
            break;

        case DistKind::ManyTiesAtCutoff: {
            // Mix strictly-greater values (~topk/2), a large pool of exact ties at 5.0f spanning across topk,
            // and smaller values (< 5.0f). Exercises both fast-path tie-trim (eq_total > rem_eq) and exact fallback.
            const uint32_t n_gt = std::min(L, topk / 2u);
            const uint32_t n_eq = std::min(L - n_gt, std::max<uint32_t>(topk, 64u) + 300u);
            for (uint32_t i = 0; i < L; ++i) dst[i] = float(rng.uni() * 4.0 - 2.0);
            for (uint32_t i = 0; i < n_eq; ++i) {
                const uint32_t p = uint32_t(rng.next() % L);
                dst[p]           = 5.0f;
            }
            for (uint32_t i = 0; i < n_gt; ++i) {
                const uint32_t p = uint32_t(rng.next() % L);
                dst[p]           = 6.0f + float(rng.uni() * 10.0);
            }
            break;
        }

        case DistKind::AllIdentical:
            for (uint32_t i = 0; i < L; ++i) dst[i] = 1.5f;
            break;

        case DistKind::AntiSampleOvershoot: {
            // Put 0.0f at every sampled position (matching k_nc_idx_select_sampled's Q16 sample grid) and large
            // positive scores at all unsampled positions -> sample guess = 0.0f -> full scan collects count = L > CAP
            // -> forces overshoot fallback!
            for (uint32_t i = 0; i < L; ++i) dst[i] = 10.0f + float(rng.uni() * 5.0);
            const uint32_t samples = std::min<uint32_t>(std::max<uint32_t>(L >> 3, 1u), 7680u);
            const uint32_t step16  = uint32_t((uint64_t(L) << 16) / samples);
            for (uint32_t s = 0; s < samples; ++s) {
                const uint32_t p = std::min<uint32_t>(uint32_t((uint64_t(s) * step16) >> 16), L - 1u);
                dst[p]           = 0.0f;
            }
            break;
        }

        case DistKind::AntiSampleUndershoot: {
            // Put +1000.0f ONLY at sampled positions (when samples < topk, e.g. L = 4096 -> S = 512 < 2048, or on the
            // first topk/4 sampled positions otherwise) and negative scores everywhere else -> forces count < topk
            // undershoot fallback!
            for (uint32_t i = 0; i < L; ++i) dst[i] = -1.0f - float(rng.uni() * 10.0);
            const uint32_t samples = std::min<uint32_t>(std::max<uint32_t>(L >> 3, 1u), 7680u);
            const uint32_t step16  = uint32_t((uint64_t(L) << 16) / samples);
            const uint32_t n_spike = std::min<uint32_t>(samples, std::max<uint32_t>(1u, topk / 2u));
            for (uint32_t s = 0; s < n_spike; ++s) {
                const uint32_t p = std::min<uint32_t>(uint32_t((uint64_t(s) * step16) >> 16), L - 1u);
                dst[p]           = 1000.0f + float(s) * 0.001f;
            }
            break;
        }

        case DistKind::NegInfNanZeros:
            for (uint32_t i = 0; i < L; ++i) {
                const uint32_t m = uint32_t(rng.next() % 10u);
                if (m == 0u) {
                    dst[i] = qnan;
                } else if (m == 1u) {
                    dst[i] = snan;
                } else if (m == 2u) {
                    dst[i] = ninf;
                } else if (m == 3u) {
                    dst[i] = -0.0f;
                } else if (m == 4u) {
                    dst[i] = +0.0f;
                } else if (m == 5u && (i % 97u == 0u)) {
                    dst[i] = pinf;
                } else {
                    dst[i] = float(rng.normal() * 5.0 - 2.0);
                }
            }
            break;

        case DistKind::AllNan:
            for (uint32_t i = 0; i < L; ++i) dst[i] = (i & 1u) ? snan : qnan;
            break;

        case DistKind::MostlyNan:
            for (uint32_t i = 0; i < L; ++i) dst[i] = qnan;
            for (uint32_t i = 0; i < std::min<uint32_t>(L, topk / 2u); ++i) {
                const uint32_t p = uint32_t(rng.next() % L);
                dst[p]           = (i % 7u == 0u) ? ninf : float(-100.0 - rng.uni() * 50.0);
            }
            break;
    }
}

inline void poison_i32(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<int32_t> p(n, -999999);
    ST(g.st().upload_sync(p.data(), v, n * 4u));
}

void run_single_token_sweep(Gpu& g, Rng& rng) {
    const uint32_t lengths_2048[] = {1u, 512u, 2048u, 2049u, 3840u, 3841u, 4096u, 4097u, 8192u, 16384u, 32768u, 65536u,
                                     131072u};
    const DistKind dists[]        = {
        DistKind::Uniform,      DistKind::HeavyTail,           DistKind::ManyTiesAtCutoff,
        DistKind::AllIdentical, DistKind::AntiSampleOvershoot, DistKind::AntiSampleUndershoot,
        DistKind::NegInfNanZeros, DistKind::AllNan,            DistKind::MostlyNan,
    };

    const uint32_t   max_stride = 131072u + 37u;  // non-aligned stride tests row addressing
    const DeviceView d_scores   = galloc(g, uint64_t(max_stride) * 4u);
    const DeviceView d_slot     = up_i32(g, {0});
    const DeviceView d_pos      = galloc(g, 4u);
    const DeviceView d_out_ref  = galloc(g, uint64_t(4096u) * 4u);
    const DeviceView d_out_1p   = galloc(g, uint64_t(4096u) * 4u);

    uint32_t checked = 0u;
    for (uint32_t L : lengths_2048) {
        const uint32_t stride = L + 13u;
        const int32_t  pos_h  = int32_t(L - 1u);
        ST(g.st().upload_sync(&pos_h, d_pos, 4u));

        std::vector<float> row(stride, -777.0f);
        for (DistKind dk : dists) {
            // Keep 131072 fast: test the key distributions including tie-trim, fallback, and NaN/zero edge cases.
            if (L == 131072u && dk != DistKind::Uniform && dk != DistKind::ManyTiesAtCutoff &&
                dk != DistKind::AllIdentical && dk != DistKind::NegInfNanZeros) {
                continue;
            }
            fill_row_scores(rng, dk, L, 2048u, row.data());
            // Poison past L to verify neither kernel reads beyond L.
            for (uint32_t i = L; i < stride; ++i) row[i] = 1e30f;
            ST(g.st().upload_sync(row.data(), d_scores.slice(0, uint64_t(stride) * 4u), uint64_t(stride) * 4u));
            poison_i32(g, d_out_ref, 2048u);
            poison_i32(g, d_out_1p, 2048u);

            ST(launch_dsa_indexer_select(g.st(), d_scores, d_slot, d_pos, d_out_ref, 1u, stride, 2048u, 1u, false));
            ST(launch_dsa_indexer_select(g.st(), d_scores, d_slot, d_pos, d_out_1p, 1u, stride, 2048u, 1u, true));

            const auto ref = dn_i32(g, d_out_ref, 2048u);
            const auto got = dn_i32(g, d_out_1p, 2048u);
            CHECK(got == ref, "dsa_cutoff L=%u topk=2048 dist=%s: mismatch vs legacy k_nc_idx_select", L,
                  dist_name(dk));
            // Also spot-check against independent CPU reference on critical sizes.
            if (L == 2048u || L == 2049u || L == 3840u || L == 3841u || L == 4097u || L == 16384u) {
                const auto cpu = ref_select_scores_host(row.data(), L, 2048u);
                CHECK(got == cpu, "dsa_cutoff L=%u topk=2048 dist=%s: mismatch vs CPU reference", L, dist_name(dk));
            }
            ++checked;
        }
    }

    // Smaller topk (64, 512) and topk > kSampledCap (4096) coverage.
    struct SmallCase {
        uint32_t L;
        uint32_t topk;
    };
    const SmallCase extra[] = {
        {1u, 64u},      {64u, 64u},     {65u, 64u},     {512u, 64u},    {4096u, 64u},  {16384u, 64u},
        {512u, 512u},   {513u, 512u},   {3840u, 512u},  {4096u, 512u},  {32768u, 512u},
        {8192u, 4096u},  // topk > kSampledCap (3840) -> exercises direct exact fallback
    };
    for (const SmallCase& sc : extra) {
        const uint32_t stride = sc.L + 7u;
        const int32_t  pos_h  = int32_t(sc.L - 1u);
        ST(g.st().upload_sync(&pos_h, d_pos, 4u));
        std::vector<float> row(stride, 1e30f);
        for (DistKind dk : {DistKind::Uniform, DistKind::ManyTiesAtCutoff, DistKind::AllIdentical,
                            DistKind::AntiSampleUndershoot, DistKind::NegInfNanZeros}) {
            fill_row_scores(rng, dk, sc.L, sc.topk, row.data());
            ST(g.st().upload_sync(row.data(), d_scores.slice(0, uint64_t(stride) * 4u), uint64_t(stride) * 4u));
            poison_i32(g, d_out_ref, sc.topk);
            poison_i32(g, d_out_1p, sc.topk);
            ST(launch_dsa_indexer_select(g.st(), d_scores, d_slot, d_pos, d_out_ref, 1u, stride, sc.topk, 1u, false));
            ST(launch_dsa_indexer_select(g.st(), d_scores, d_slot, d_pos, d_out_1p, 1u, stride, sc.topk, 1u, true));
            const auto ref = dn_i32(g, d_out_ref, sc.topk);
            const auto got = dn_i32(g, d_out_1p, sc.topk);
            const auto cpu = ref_select_scores_host(row.data(), sc.L, sc.topk);
            CHECK(got == ref && got == cpu, "dsa_cutoff L=%u topk=%u dist=%s: mismatch", sc.L, sc.topk, dist_name(dk));
            ++checked;
        }
    }
    std::printf("  [DSA-1PASS] single-token sweep (%u cases across L=1..131072, topk=64/512/2048/4096): OK\n", checked);
}

void run_multi_token_and_graph(Gpu& g, Rng& rng) {
    constexpr uint32_t topk      = 2048u;
    constexpr uint32_t num_slots = 4u;
    const DistKind     dists[]   = {
        DistKind::Uniform,      DistKind::HeavyTail,           DistKind::ManyTiesAtCutoff,
        DistKind::AllIdentical, DistKind::AntiSampleOvershoot, DistKind::AntiSampleUndershoot,
        DistKind::NegInfNanZeros, DistKind::AllNan,            DistKind::MostlyNan,
    };

    for (uint32_t T : {1u, 8u, 64u}) {
        const uint32_t       stride = 16384u;
        std::vector<float>   scores(size_t(T) * stride, 1e20f);
        std::vector<int32_t> slots(T, 0);
        std::vector<int32_t> pos(T, 0);

        for (uint32_t t = 0; t < T; ++t) {
            if (T > 1u && t == 1u) {
                slots[t] = -1;  // invalid slot -> padding (all -1)
                pos[t]   = 5000;
                continue;
            }
            if (T > 1u && t == 2u) {
                slots[t] = 0;
                pos[t]   = -1;  // negative pos -> padding (all -1)
                continue;
            }
            if (T > 1u && t == 3u) {
                slots[t] = int32_t(num_slots);  // out-of-range slot -> padding (all -1)
                pos[t]   = 4096;
                continue;
            }
            slots[t]               = int32_t(t % num_slots);
            const uint32_t lens[8] = {1u, 512u, 2048u, 2049u, 3840u, 4096u, 8192u, 16384u};
            const uint32_t L       = (T == 1u) ? 16384u : lens[t % 8u];
            pos[t]                 = int32_t(L - 1u);
            fill_row_scores(rng, dists[t % 9u], L, topk, scores.data() + size_t(t) * stride);
        }

        const DeviceView d_sc      = up_f32(g, scores);
        const DeviceView d_sl      = up_i32(g, slots);
        const DeviceView d_ps      = up_i32(g, pos);
        const DeviceView d_out_ref = galloc(g, uint64_t(T) * topk * 4u);
        const DeviceView d_out_1p  = galloc(g, uint64_t(T) * topk * 4u);
        poison_i32(g, d_out_ref, size_t(T) * topk);
        poison_i32(g, d_out_1p, size_t(T) * topk);

        ST(launch_dsa_indexer_select(g.st(), d_sc, d_sl, d_ps, d_out_ref, T, stride, topk, num_slots, false));
        ST(launch_dsa_indexer_select(g.st(), d_sc, d_sl, d_ps, d_out_1p, T, stride, topk, num_slots, true));

        const auto ref = dn_i32(g, d_out_ref, size_t(T) * topk);
        const auto got = dn_i32(g, d_out_1p, size_t(T) * topk);
        CHECK(got == ref, "dsa_cutoff batch T=%u: mismatch vs legacy k_nc_idx_select", T);

        // HipGraph capture + replay at T = 8 with dynamic tok_pos mutations (dense -> fast path -> fallback -> padding).
        if (T == 8u) {
            const DeviceView d_out_g = galloc(g, uint64_t(T) * topk * 4u);
            std::unique_ptr<HipGraphExec> exec;
            ST(g.st().begin_capture());
            ST(launch_dsa_indexer_select(g.st(), d_sc, d_sl, d_ps, d_out_g, T, stride, topk, num_slots, true));
            ST(g.st().end_capture(&exec));
            CHECK(exec && exec->valid(), "dsa_cutoff HipGraph capture failed");

            const std::vector<int32_t> pos_mut[3] = {
                {16383, 5000, -1, 4096, 3839, 4095, 8191, 2047},
                {2048, -1, 16383, 0, 16383, 100, 4096, 8191},
                {-1, 0, 1024, 2047, 16383, 16383, 16383, 16383},
            };
            for (int step = 0; step < 3; ++step) {
                ST(g.st().upload_sync(pos_mut[step].data(), d_ps, T * 4u));
                poison_i32(g, d_out_g, size_t(T) * topk);
                poison_i32(g, d_out_ref, size_t(T) * topk);
                ST(g.st().launch_graph(*exec));
                ST(launch_dsa_indexer_select(g.st(), d_sc, d_sl, d_ps, d_out_ref, T, stride, topk, num_slots, false));
                CHECK(dn_i32(g, d_out_g, size_t(T) * topk) == dn_i32(g, d_out_ref, size_t(T) * topk),
                      "dsa_cutoff HipGraph replay step %d differs from legacy k_nc_idx_select", step);
            }
        }
        (void)g.st().synchronize();
        g.keep.clear();
    }
    std::printf("  [DSA-1PASS] multi-token batches (T=1/8/64, mixed lengths/padding) + HipGraph replay: OK\n");
}

void run_end_to_end_indexer_knob(Gpu& g, Rng& rng) {
    // End-to-end launch_dsa_indexer_topk at L = 4096, topk = 2048 (both BF16 and FP8 idx_k_slab), comparing
    // MAGNETO_NC_DSA_CUTOFF_1PASS = 1 vs 0 -> must be 0-bit-diff.
    constexpr uint32_t ih          = 4u;
    constexpr uint32_t ihd         = 128u;
    constexpr uint32_t topk        = 2048u;
    constexpr uint32_t ptok        = 16u;
    constexpr uint32_t L           = 4096u;
    constexpr uint32_t maxp        = L / ptok;  // 256
    constexpr uint32_t num_pages   = maxp + 2u;
    constexpr uint32_t stride      = L + 16u;
    constexpr uint32_t T           = 4u;
    const float        wscale      = 1.0f / std::sqrt(float(ih * ihd));

    std::vector<int32_t> pt(maxp);
    for (uint32_t i = 0; i < maxp; ++i) pt[i] = int32_t((i * 17u + 3u) % maxp);
    const DeviceView dpt = up_i32(g, pt);

    std::vector<int32_t> hs(L, 0), hp(L);
    std::iota(hp.begin(), hp.end(), 0);
    const DeviceView dhs = up_i32(g, hs), dhp = up_i32(g, hp);
    const DeviceView dk_dummy = galloc(g, uint64_t(L) * 16u * 2u);
    const DeviceView dik      = up_bf(g, randn_bf(rng, size_t(L) * ihd, 1.0));
    const DeviceView dqi      = up_bf(g, randn_bf(rng, size_t(T) * ih * ihd, 1.0));
    const DeviceView dwi      = up_bf(g, randn_bf(rng, size_t(T) * ih, 1.0));
    const DeviceView dsl      = up_i32(g, {0, 0, 0, -1});
    const DeviceView dps      = up_i32(g, {4095, 3840, 2047, 4095});
    const DeviceView dscores  = galloc(g, uint64_t(T) * stride * 4u);
    const DeviceView dsel_0   = galloc(g, uint64_t(T) * topk * 4u);
    const DeviceView dsel_1   = galloc(g, uint64_t(T) * topk * 4u);

    for (bool fp8 : {false, true}) {
        const uint64_t   rows = uint64_t(num_pages) * ptok;
        const uint64_t   eb   = fp8 ? 1u : 2u;
        const DeviceView kc   = galloc(g, rows * 16u * eb);
        const DeviceView vc   = galloc(g, rows * 16u * eb);
        const DeviceView ikc  = galloc(g, rows * ihd * eb);
        const DeviceView ks   = fp8 ? galloc(g, rows * 4u) : DeviceView{};
        const DeviceView vs   = fp8 ? galloc(g, rows * 4u) : DeviceView{};
        const DeviceView iks  = fp8 ? galloc(g, rows * 4u) : DeviceView{};

        ST(launch_dsa_kv_cache_write(g.st(), dk_dummy, dk_dummy, dik, kc, vc, ikc, dpt, dhs, dhp, L, maxp, ptok, 16u,
                                     ihd, ks, vs, iks));

        poison_i32(g, dsel_0, size_t(T) * topk);
        poison_i32(g, dsel_1, size_t(T) * topk);

        nc_set_dsa_cutoff_1pass_override_for_test(0);
        CHECK(!nc_dsa_cutoff_1pass_enabled(), "dsa_cutoff override=0 did not disable 1pass");
        ST(launch_dsa_indexer_topk(g.st(), dqi, dwi, ikc, dpt, dsl, dps, dscores, stride, dsel_0, T, maxp, ptok, ih,
                                   ihd, topk, wscale, iks));

        nc_set_dsa_cutoff_1pass_override_for_test(1);
        CHECK(nc_dsa_cutoff_1pass_enabled(), "dsa_cutoff override=1 did not enable 1pass");
        ST(launch_dsa_indexer_topk(g.st(), dqi, dwi, ikc, dpt, dsl, dps, dscores, stride, dsel_1, T, maxp, ptok, ih,
                                   ihd, topk, wscale, iks));
        nc_set_dsa_cutoff_1pass_override_for_test(-1);

        CHECK(dn_i32(g, dsel_1, size_t(T) * topk) == dn_i32(g, dsel_0, size_t(T) * topk),
              "launch_dsa_indexer_topk (%s) 1pass vs legacy mismatch", fp8 ? "fp8" : "bf16");
    }
    std::printf("  [DSA-1PASS] end-to-end launch_dsa_indexer_topk (BF16 & FP8, L=4096, topk=2048) knob parity: OK\n");
}

} // namespace nc_dsa_cutoff_detail

void test_nc_dsa_cutoff(Gpu& g) {
    Rng rng(0x4453413150415353ull);
    nc_dsa_cutoff_detail::run_single_token_sweep(g, rng);
    (void)g.st().synchronize();
    g.keep.clear();
    nc_dsa_cutoff_detail::run_multi_token_and_graph(g, rng);
    (void)g.st().synchronize();
    g.keep.clear();
    nc_dsa_cutoff_detail::run_end_to_end_indexer_knob(g, rng);
    (void)g.st().synchronize();
    g.keep.clear();
}
