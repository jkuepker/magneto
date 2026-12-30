// models/nemochonk/tests/test_nc_w9_fusion.inc — Wave 9 GPU oracle tests for NemoChonk:
//   1. `launch_nc_p2p_mixmoe_wide_norm_fused`: 0-bit exact vs unfused (`launch_p2p_allreduce` +
//      `launch_wide_residual_fused` + `launch_rmsnorm_bf16`) on `mix_out`, `moe_y`, `moe_yn`, `streams`, `reads[0..1]`
//      for both `lat = 768 > 256` (95B shape) and `lat = 128 <= 256`, `T in {1, 4, 16, 17(fallback)}`, TP=2 & loopback.
//   2. `launch_nc_p2p_mixmoe_mtp_norm_fused`: 0-bit exact vs unfused (`AR(mix_out) + AR(moe_y) + add(x0, mix_out -> h1)
//      + rmsnorm(h1 -> xf) + rmsnorm(moe_y -> moe_yn)`) for `D = 3072, lat = 768` and `D = 256, lat = 128`.
//   3. `launch_nc_gemv_relu2_sparse`: 0-bit exact vs `launch_clamped_relu2_bf16` + `launch_nc_gemv` across
//      `M = 1..16`, FP8 & BF16, `K = 2048/6144/256`, 85-90% sparse + 100% zero + 100% dense + large clamp + negative
//      scale edge cases, plus strict `rows_exact` (`M < 16` == `M = 16`).
//
// Included at FILE scope in `test_nemochonk_kernels_gpu.cpp` right after `test_nc_w4_gemv_p2p.inc` so `NcTPair`,
// `NcTOn`, `nc_t_make_pair`, `nc_t_sync_check_err`, `nc_t_bytes_diff`, `nc_t_rand_fp8`, `Gpu`, etc. are visible.

namespace {

void test_nc_w9_p2p_mixmoe_wide_case(NcTPair& P, Rng& rng, const char* tag, uint32_t T, uint32_t D, uint32_t lat,
                                     uint32_t num_reads, bool chain1) {
    constexpr uint32_t S   = kNcP2PWideStreams;
    constexpr float    eps = 1e-5f;
    constexpr float    mf  = 0.1f;

    const std::vector<float> h_streams = randn_bf(rng, size_t(T) * S * D, 1.0);
    const std::vector<float> h_wl      = randn_f32(rng, S, 0.5);
    const std::vector<float> h_rl      = randn_f32(rng, S, 0.5);
    const std::vector<float> h_rd0     = randn_f32(rng, S, 0.5);
    const std::vector<float> h_rd1     = randn_f32(rng, S, 0.5);
    const std::vector<float> h_nw0     = randn_bf(rng, D, 0.25, 1.0);
    const std::vector<float> h_nw1     = randn_bf(rng, D, 0.25, 1.0);
    const std::vector<float> h_mnw     = randn_bf(rng, lat, 0.25, 1.0);

    std::array<std::vector<float>, 2> h_mix, h_my;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        h_mix[r] = randn_bf(rng, size_t(T) * D, 0.5);
        h_my[r]  = randn_bf(rng, size_t(T) * lat, 0.5);
    }

    struct RankBufs {
        DeviceView streams, mix, my, myn, out0, out1;
        DeviceView wl, rl, rd0, rd1, nw0, nw1, mnw;
    };
    auto alloc_rank = [&](uint32_t r) {
        const NcTOn on(P, r);
        Gpu&        g = *P.g[r];
        RankBufs    b{};
        b.streams = up_bf(g, h_streams);
        b.mix     = up_bf(g, h_mix[r]);
        b.my      = up_bf(g, h_my[r]);
        b.myn     = galloc(g, uint64_t(T) * lat * 2u);
        b.out0    = galloc(g, uint64_t(T) * D * 2u);
        b.out1    = galloc(g, uint64_t(T) * D * 2u);
        b.wl      = up_f32(g, h_wl);
        b.rl      = up_f32(g, h_rl);
        b.rd0     = up_f32(g, h_rd0);
        b.rd1     = up_f32(g, h_rd1);
        b.nw0     = up_bf(g, h_nw0);
        b.nw1     = up_bf(g, h_nw1);
        b.mnw     = up_bf(g, h_mnw);
        return b;
    };

    std::array<RankBufs, 2> ref{}, got{};
    for (uint32_t r = 0; r < P.ranks; ++r) {
        ref[r] = alloc_rank(r);
        got[r] = alloc_rank(r);
    }

    // Reference unfused sequence: AR(mix) -> AR(my) -> wide_residual_fused -> rmsnorm_bf16(my -> myn)
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a{};
        a.input     = ref[r].mix;
        a.output    = ref[r].mix;
        a.num_elems = uint64_t(T) * D;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a{};
        a.input     = ref[r].my;
        a.output    = ref[r].my;
        a.num_elems = uint64_t(T) * lat;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn     on(P, r);
        NcWideWrite     wr{ref[r].mix, DeviceView{}, ref[r].wl, ref[r].rl, mf};
        NcWideRead      rd[2] = {{ref[r].rd0, ref[r].nw0, ref[r].out0, false},
                                 {chain1 ? DeviceView{} : ref[r].rd1, ref[r].nw1, ref[r].out1, chain1}};
        ST(launch_wide_residual_fused(P.s(r), ref[r].streams, &wr, rd, num_reads, T, S, D, eps));
        ST(launch_rmsnorm_bf16(P.s(r), ref[r].my, ref[r].mnw, ref[r].myn, T, lat, eps));
    }
    nc_t_sync_check_err(P, tag);

    // Fused 1-WG kernel (or fallback when T > 16)
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        NcWideWrite wr{got[r].mix, DeviceView{}, got[r].wl, got[r].rl, mf};
        NcWideRead  rd[2] = {{got[r].rd0, got[r].nw0, got[r].out0, false},
                             {chain1 ? DeviceView{} : got[r].rd1, got[r].nw1, got[r].out1, chain1}};
        ST(launch_nc_p2p_mixmoe_wide_norm_fused(P.s(r), P.st[r], got[r].streams, wr, rd, num_reads, got[r].my,
                                                got[r].mnw, got[r].myn, T, S, D, lat, eps));
    }
    nc_t_sync_check_err(P, tag);

    const uint64_t sb = uint64_t(T) * S * D * 2u;
    const uint64_t db = uint64_t(T) * D * 2u;
    const uint64_t lb = uint64_t(T) * lat * 2u;
    std::array<std::vector<uint8_t>, 2> g_st, g_myn, g_o0;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        Gpu&        g = *P.g[r];
        g_st[r]       = dn_u8(g, got[r].streams, sb);
        g_myn[r]      = dn_u8(g, got[r].myn, lb);
        g_o0[r]       = dn_u8(g, got[r].out0, db);
        CHECK(nc_t_bytes_diff(g_st[r], dn_u8(g, ref[r].streams, sb)) == 0u, "%s r=%u streams diff", tag, r);
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].mix, db), dn_u8(g, ref[r].mix, db)) == 0u, "%s r=%u mix_out diff", tag, r);
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].my, lb), dn_u8(g, ref[r].my, lb)) == 0u, "%s r=%u moe_y diff", tag, r);
        CHECK(nc_t_bytes_diff(g_myn[r], dn_u8(g, ref[r].myn, lb)) == 0u, "%s r=%u moe_yn diff", tag, r);
        if (num_reads >= 1u) CHECK(nc_t_bytes_diff(g_o0[r], dn_u8(g, ref[r].out0, db)) == 0u, "%s r=%u out0 diff", tag, r);
        if (num_reads >= 2u) {
            CHECK(nc_t_bytes_diff(dn_u8(g, got[r].out1, db), dn_u8(g, ref[r].out1, db)) == 0u, "%s r=%u out1 diff", tag, r);
        }
    }
    if (P.ranks == 2u) {
        CHECK(nc_t_bytes_diff(g_st[0], g_st[1]) == 0u, "%s rank0 != rank1 streams", tag);
        CHECK(nc_t_bytes_diff(g_myn[0], g_myn[1]) == 0u, "%s rank0 != rank1 moe_yn", tag);
        if (num_reads >= 1u) CHECK(nc_t_bytes_diff(g_o0[0], g_o0[1]) == 0u, "%s rank0 != rank1 out0", tag);
    }
}

void test_nc_w9_p2p_mixmoe_mtp_case(NcTPair& P, Rng& rng, const char* tag, uint32_t T, uint32_t D, uint32_t lat) {
    constexpr float eps = 1e-5f;

    const std::vector<float> h_x0    = randn_bf(rng, size_t(T) * D, 1.0);
    const std::vector<float> h_ffnnw = randn_bf(rng, D, 0.25, 1.0);
    const std::vector<float> h_mnw   = randn_bf(rng, lat, 0.25, 1.0);

    std::array<std::vector<float>, 2> h_mix, h_my;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        h_mix[r] = randn_bf(rng, size_t(T) * D, 0.5);
        h_my[r]  = randn_bf(rng, size_t(T) * lat, 0.5);
    }

    struct RankBufs {
        DeviceView x0, mix, h1, ffnnw, xf, my, mnw, myn;
    };
    auto alloc_rank = [&](uint32_t r) {
        const NcTOn on(P, r);
        Gpu&        g = *P.g[r];
        RankBufs    b{};
        b.x0    = up_bf(g, h_x0);
        b.mix   = up_bf(g, h_mix[r]);
        b.h1    = galloc(g, uint64_t(T) * D * 2u);
        b.ffnnw = up_bf(g, h_ffnnw);
        b.xf    = galloc(g, uint64_t(T) * D * 2u);
        b.my    = up_bf(g, h_my[r]);
        b.mnw   = up_bf(g, h_mnw);
        b.myn   = galloc(g, uint64_t(T) * lat * 2u);
        return b;
    };

    std::array<RankBufs, 2> ref{}, got{};
    for (uint32_t r = 0; r < P.ranks; ++r) {
        ref[r] = alloc_rank(r);
        got[r] = alloc_rank(r);
    }

    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a{};
        a.input     = ref[r].mix;
        a.output    = ref[r].mix;
        a.num_elems = uint64_t(T) * D;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a{};
        a.input     = ref[r].my;
        a.output    = ref[r].my;
        a.num_elems = uint64_t(T) * lat;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        ST(launch_nc_add_bf16(P.s(r), ref[r].x0, ref[r].mix, DeviceView{}, ref[r].h1, uint64_t(T) * D));
        ST(launch_rmsnorm_bf16(P.s(r), ref[r].h1, ref[r].ffnnw, ref[r].xf, T, D, eps));
        ST(launch_rmsnorm_bf16(P.s(r), ref[r].my, ref[r].mnw, ref[r].myn, T, lat, eps));
    }
    nc_t_sync_check_err(P, tag);

    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        ST(launch_nc_p2p_mixmoe_mtp_norm_fused(P.s(r), P.st[r], got[r].x0, got[r].mix, got[r].h1, got[r].ffnnw,
                                               got[r].xf, got[r].my, got[r].mnw, got[r].myn, T, D, lat, eps));
    }
    nc_t_sync_check_err(P, tag);

    const uint64_t db = uint64_t(T) * D * 2u;
    const uint64_t lb = uint64_t(T) * lat * 2u;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        Gpu&        g = *P.g[r];
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].mix, db), dn_u8(g, ref[r].mix, db)) == 0u, "%s r=%u mix_out diff", tag, r);
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].h1, db), dn_u8(g, ref[r].h1, db)) == 0u, "%s r=%u mtp_h1 diff", tag, r);
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].xf, db), dn_u8(g, ref[r].xf, db)) == 0u, "%s r=%u xf diff", tag, r);
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].my, lb), dn_u8(g, ref[r].my, lb)) == 0u, "%s r=%u moe_y diff", tag, r);
        CHECK(nc_t_bytes_diff(dn_u8(g, got[r].myn, lb), dn_u8(g, ref[r].myn, lb)) == 0u, "%s r=%u moe_yn diff", tag, r);
    }
}

void test_nc_w9_sparse_ffn_case(Gpu& g, Rng& rng, const char* tag, uint32_t K, uint32_t N, bool fp8, double neg_prob,
                                bool extreme_vals) {
    constexpr float clamp = 16.0f;
    std::vector<float> hx(size_t(16) * K);
    for (size_t i = 0; i < hx.size(); ++i) {
        if (rng.uni() < neg_prob) {
            hx[i] = extreme_vals ? ((i & 1u) ? -0.0f : -500.0f) : float(rb(-0.5 - std::fabs(rng.normal())));
        } else {
            hx[i] = extreme_vals ? float(rb(100.0 + 400.0 * rng.uni())) : float(rb(0.1 + std::fabs(rng.normal())));
        }
    }
    const DeviceView dx = up_bf(g, hx);
    DeviceView       dw, dsc;
    if (fp8) {
        dw = up_u8(g, nc_t_rand_fp8(rng, size_t(N) * K));
        std::vector<float> sc(N);
        for (uint32_t i = 0; i < N; ++i) {
            const float mag = float(1e-3 * (0.25 + rng.uni()));
            sc[i]           = (extreme_vals && (i & 3u) == 0u) ? -mag : mag;
        }
        dsc = up_f32(g, sc);
    } else {
        dw = up_bf(g, randn_bf(rng, size_t(N) * K, 0.05));
    }

    const uint64_t act_bytes = uint64_t(16) * K * 2u;
    const uint64_t out_bytes = uint64_t(16) * N * 2u;
    const DeviceView d_act   = galloc(g, act_bytes);
    const DeviceView d_ref   = galloc(g, out_bytes);
    const DeviceView d_got   = galloc(g, out_bytes);

    std::vector<uint8_t> got16;
    uint64_t             bad_ref = 0u, bad_rows = 0u;
    for (uint32_t M : {16u, 12u, 8u, 7u, 4u, 3u, 2u, 1u}) {
        const uint64_t mb = uint64_t(M) * N * 2u;
        ST(g.st().memset_async(d_ref, 0u, out_bytes));
        ST(g.st().memset_async(d_got, 0u, out_bytes));

        ST(launch_clamped_relu2_bf16(g.st(), dx, d_act, uint64_t(M) * K, clamp));
        NcGemvSeg seg{};
        seg.w     = dw;
        seg.scale = dsc;
        seg.out   = d_ref;
        seg.n     = N;
        seg.fp8   = fp8;
        ST(launch_nc_gemv(g.st(), d_act, M, K, &seg, 1u));
        ST(launch_nc_gemv_relu2_sparse(g.st(), dx, M, K, dw, dsc, d_got, N, fp8, clamp));

        const std::vector<uint8_t> r = dn_u8(g, d_ref, mb);
        const std::vector<uint8_t> u = dn_u8(g, d_got, mb);
        bad_ref += nc_t_bytes_diff(r, u);
        if (M == 16u) {
            got16 = u;
        } else {
            for (uint64_t i = 0; i < mb; ++i) bad_rows += (u[i] != got16[i]);
        }
    }
    CHECK(bad_ref == 0u, "w9 sparse ffn [%s]: %llu byte diffs vs clamped_relu2 + launch_nc_gemv", tag,
          (unsigned long long)bad_ref);
    CHECK(bad_rows == 0u, "w9 sparse ffn [%s]: %llu byte diffs vs M=16 (rows_exact broken)", tag,
          (unsigned long long)bad_rows);
}

void test_nc_w9_fusion(Gpu& g0, Gpu* g1) {
    Rng rng(9001);

    // 1. P2P mixmoe wide + norm fused & MTP mixmoe fused (TP=2 or loopback)
    NcTPair P{};
    if (nc_t_make_pair(g0, g1, 1ull << 20, 4u, P)) {
        test_nc_w9_p2p_mixmoe_wide_case(P, rng, "w9_mixmoe_95b_t1_r1", 1u, 3072u, 768u, 1u, false);
        test_nc_w9_p2p_mixmoe_wide_case(P, rng, "w9_mixmoe_95b_t4_r1", 4u, 3072u, 768u, 1u, false);
        test_nc_w9_p2p_mixmoe_wide_case(P, rng, "w9_mixmoe_95b_t16_r2", 16u, 3072u, 768u, 2u, false);
        test_nc_w9_p2p_mixmoe_wide_case(P, rng, "w9_mixmoe_small_t3_chain", 3u, 256u, 128u, 2u, true);
        test_nc_w9_p2p_mixmoe_wide_case(P, rng, "w9_mixmoe_small_t1_r0", 1u, 256u, 128u, 0u, false);
        test_nc_w9_p2p_mixmoe_wide_case(P, rng, "w9_mixmoe_fallback_t17", 17u, 512u, 128u, 1u, false);

        test_nc_w9_p2p_mixmoe_mtp_case(P, rng, "w9_mtp_95b_t1", 1u, 3072u, 768u);
        test_nc_w9_p2p_mixmoe_mtp_case(P, rng, "w9_mtp_95b_t4", 4u, 3072u, 768u);
        test_nc_w9_p2p_mixmoe_mtp_case(P, rng, "w9_mtp_95b_t16", 16u, 3072u, 768u);
        test_nc_w9_p2p_mixmoe_mtp_case(P, rng, "w9_mtp_small_t3", 3u, 256u, 128u);
        test_nc_w9_p2p_mixmoe_mtp_case(P, rng, "w9_mtp_fallback_t17", 17u, 512u, 128u);
    }

    // 2. Fused clamped_relu2 + activation-sparse W2 GEMV (FP8 & BF16, 95B shapes + edge cases)
    test_nc_w9_sparse_ffn_case(g0, rng, "shared_w2_fp8_85pct", 2048u, 3072u, true, 0.85, false);
    test_nc_w9_sparse_ffn_case(g0, rng, "shared_w2_bf16_85pct", 2048u, 3072u, false, 0.85, false);
    test_nc_w9_sparse_ffn_case(g0, rng, "ffn_w2_fp8_90pct", 6144u, 3072u, true, 0.90, false);
    test_nc_w9_sparse_ffn_case(g0, rng, "ffn_w2_bf16_90pct", 6144u, 3072u, false, 0.90, false);
    test_nc_w9_sparse_ffn_case(g0, rng, "all_zero_fp8", 2048u, 512u, true, 1.00, true);
    test_nc_w9_sparse_ffn_case(g0, rng, "all_dense_clamp_fp8", 256u, 77u, true, 0.00, true);
    test_nc_w9_sparse_ffn_case(g0, rng, "all_zero_bf16", 256u, 77u, false, 1.00, true);
}

} // namespace
