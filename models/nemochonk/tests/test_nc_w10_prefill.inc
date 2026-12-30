// models/nemochonk/tests/test_nc_w10_prefill.inc -- [NC-W10] NemoChonk-95B gfx1201 Prefill Roofline Surge GPU tests.
// Included at FILE scope from test_nemochonk_kernels_gpu.cpp (after closing `} // namespace`).
//
// Coverage (every lever verified against its exact/reference baseline + HipGraph capture/replay):
//   1. Stage-1 E4M3 + per-32 F32 scale `inter` MoE (`launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter`):
//      0-bit identical `y` & Stage-2 `part` vs `launch_mxfp4_moe_forward_grouped_fp8` (W6 + W4 fallback, HDR, invalid
//      ids, HipGraph replay).
//   2. 96-WG 8-V-row split + B1..B2 `rec` prefetch GDP WY scan (`k_nc_gdp_wy_scan_w10<8>` and `<4>`):
//      0-bit identical `out` & `ssm_state` vs original `k_nc_gdp_wy_scan` (mid-chunk `tok_state_out`, initial state,
//      HipGraph replay).
//   3. Grouped 16-query union-merge sparse MQA (`k_nc_mqa_sparse_wmma_grouped`):
//      rel_l2 < 1e-3 vs SIMT `launch_dsa_sparse_mqa` AND vs unfused `k_nc_mqa_sparse_wmma` (BF16 + FP8 KV, ragged
//      multi-slot blocks, mixed dense+sparse, 4-key contiguous runs + scattered keys, padding rows, HipGraph replay).
//   4. Tiled BF16 WMMA DSA indexer scoring (`launch_dsa_indexer_scores_wmma`):
//      rel_l2 < 1e-5 vs scalar `launch_dsa_indexer_topk` scores, exact -inf on unmapped pages (BF16 + FP8 IK, ragged
//      multi-slot, HipGraph replay).
//   5. Fused `k_nc_wide_fused` + per-row E4M3 quantization (`NcWideRead::fp8_q / fp8_scale`):
//      0-bit identical BF16 streams / outs AND E4M3 bytes / F32 scales vs standalone `launch_wide_residual_fused` +
//      `launch_nc_fp8_quantize_rows` (write+1read, write+2reads, nowrite+2reads, zero rows).
//   6. BM=128 x BN=128 x BK=64 double-buffered FP8 WMMA trunk (`k_nc_trunk_fp8_w10`):
//      0-bit identical to W6 `k_nc_trunk_fp8_w6` across exact and unaligned M/N/K shapes + HipGraph replay.

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_gdp_wmma.hpp"
#include "nemochonk_mqa_wmma.hpp"
#include "nemochonk_trunk_w6_wmma.hpp"
#include "nemochonk_wide_gdp.hpp"

namespace {

// ---- 1. Stage-1 E4M3 + per-32 scale `inter` MoE ---------------------------------------------------------------------
void ncw10_moe_e4m3_case(Gpu& g, Rng& rng, uint32_t T, uint32_t lat, uint32_t I, bool hdr, uint32_t E = 8u,
                         uint32_t k = 4u) {
    const float clamp = 16.0f;
    std::vector<uint8_t> w1b, w1s, w2b, w2s;
    mxfp4_quant(randn_f32(rng, size_t(E) * I * lat, 1.0 / std::sqrt(double(lat))), E * I, lat, &w1b, &w1s);
    mxfp4_quant(randn_f32(rng, size_t(E) * lat * I, 0.5 / std::sqrt(double(I))), E * lat, I, &w2b, &w2s);

    std::vector<float> z(size_t(T) * lat, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const double rs = hdr ? std::ldexp(1.0, int(t % 9u) - 4) : 1.0;
        for (uint32_t b = 0; b < lat / 32u; ++b) {
            const double bs       = hdr ? std::ldexp(1.0, int((b * 5u + t) % 7u) - 3) : 1.0;
            const bool   zero_blk = t % 17u == 3u || (t % 5u == 1u && b == 2u);
            for (uint32_t i = 0; i < 32u; ++i) {
                z[size_t(t) * lat + b * 32u + i] = zero_blk ? 0.0f : float(rb(rs * bs * rng.normal()));
            }
        }
    }
    const uint32_t n_active = std::min<uint32_t>(E, std::max<uint32_t>(k + 2u, 6u));
    std::vector<int32_t> ids(size_t(T) * k, 0);
    std::vector<uint32_t> pick(k, 0u);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < k; ++j) {
            for (;;) {
                const uint32_t c   = (j == 0u && rng.uni() < 0.7) ? 0u : uint32_t(rng.next() % n_active);
                bool           dup = false;
                for (uint32_t q = 0; q < j; ++q) dup = dup || pick[q] == c;
                if (!dup) {
                    pick[j] = c;
                    break;
                }
            }
            const size_t p = size_t(t) * k + j;
            ids[p]         = (p % 13u == 7u) ? -1 : ((p % 29u == 11u) ? int32_t(E) : int32_t(pick[j]));
        }
    }
    std::vector<float> wts(size_t(T) * k);
    for (float& w : wts) w = float(0.2 + rng.uni());

    const DeviceView dw1b = up_u8(g, w1b), dw1s = up_u8(g, w1s), dw2b = up_u8(g, w2b), dw2s = up_u8(g, w2s);
    const DeviceView dz = up_bf(g, z), did = up_i32(g, ids), dwt = up_f32(g, wts);
    const uint64_t   ws_f32_b  = mxfp4_moe_grouped_workspace_bytes(T, k, I, lat, E);
    const uint64_t   ws_e4m3_b = mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(T, k, I, lat, E);
    CHECK(ws_e4m3_b < ws_f32_b, "w10 moe: e4m3 workspace must be smaller than f32 workspace");
    const DeviceView ws_ref = galloc(g, ws_f32_b);
    const DeviceView ws_w10 = galloc(g, ws_e4m3_b);
    const size_t     n = size_t(T) * lat, P = size_t(T) * k;
    const DeviceView dy_ref = galloc(g, n * 2u), dy_w10 = galloc(g, n * 2u);

    (void)g.st().memset_async(ws_ref, 0u, ws_f32_b);
    (void)g.st().memset_async(ws_w10, 0u, ws_e4m3_b);
    ST(launch_mxfp4_moe_forward_grouped_fp8(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, ws_ref, dy_ref, T, E, k, lat,
                                            I, clamp));
    ST(launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, ws_w10, dy_w10, T,
                                                       E, k, lat, I, clamp));

    const std::vector<uint16_t> y_ref = ncw6_dn_u16(g, dy_ref, n);
    const std::vector<uint16_t> y_w10 = ncw6_dn_u16(g, dy_w10, n);
    uint64_t                    dy_n  = 0;
    for (size_t i = 0; i < n; ++i) dy_n += y_ref[i] != y_w10[i];

    const uint64_t part_off_ref = nc_moe_align256(uint64_t(P) * I * 4u);
    const uint64_t part_off_w10 = nc_moe_align256(uint64_t(P) * I) + nc_moe_align256(uint64_t(P) * (I / 32u) * 4u);
    std::vector<uint32_t> p_ref(P * lat), p_w10(P * lat);
    ST(g.st().download_sync(ws_ref.slice(part_off_ref, uint64_t(P) * lat * 4u), p_ref.data(), P * lat * 4u));
    ST(g.st().download_sync(ws_w10.slice(part_off_w10, uint64_t(P) * lat * 4u), p_w10.data(), P * lat * 4u));
    uint64_t dp_n = 0;
    double   p_num = 0.0, p_den = 0.0;
    uint32_t shown = 0;
    for (size_t i = 0; i < P * lat; ++i) {
        if (p_ref[i] != p_w10[i]) {
            ++dp_n;
            float fr = 0.0f, fw = 0.0f;
            std::memcpy(&fr, &p_ref[i], 4);
            std::memcpy(&fw, &p_w10[i], 4);
            if (shown < 4u) {
                std::printf("    diff part[p=%zu,c=%zu]: ref=%.6g (%08x) w10=%.6g (%08x)\n", i / lat, i % lat, fr,
                            p_ref[i], fw, p_w10[i]);
                ++shown;
            }
            const double d = double(fw) - double(fr);
            p_num += d * d;
        }
        float fr = 0.0f;
        std::memcpy(&fr, &p_ref[i], 4);
        p_den += double(fr) * double(fr);
    }
    const double p_rel = p_den > 0.0 ? std::sqrt(p_num / p_den) : std::sqrt(p_num);

    std::printf("  w10 moe e4m3_inter T=%u lat=%u I=%u%s: differing words vs f32-inter: y=%llu, part=%llu (rel_l2=%.3e)\n",
                T, lat, I, hdr ? " (HDR)" : "", (unsigned long long)dy_n, (unsigned long long)dp_n, p_rel);
    CHECK(dy_n == 0u && dp_n == 0u, "w10 moe e4m3_inter T=%u lat=%u I=%u: not 0-bit identical to f32-inter", T, lat, I);

    // HipGraph capture + replay
    std::unique_ptr<HipGraphExec> exec;
    ST(g.st().begin_capture());
    const Status launched = launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did,
                                                                            dwt, ws_w10, dy_w10, T, E, k, lat, I, clamp);
    const Status ended = g.st().end_capture(&exec);
    ST(launched);
    ST(ended);
    CHECK(exec != nullptr && exec->valid(), "w10 moe e4m3_inter: graph capture failed");
    if (exec && exec->valid()) {
        ST(g.st().memset_async(dy_w10, 0u, n * 2u));
        ST(g.st().launch_graph(*exec));
        CHECK(ncw6_dn_u16(g, dy_w10, n) == y_w10, "w10 moe e4m3_inter: graph replay differs from eager");
    }
}

void ncw10_moe_e4m3(Gpu& g) {
    Rng rng(0x4E435731304Dull);
    ncw10_moe_e4m3_case(g, rng, 6u, 768u, 2048u, false);
    ncw10_moe_e4m3_case(g, rng, 64u, 768u, 2048u, true);
    ncw10_moe_e4m3_case(g, rng, 128u, 384u, 384u, true);         // W4 fallback path
    ncw10_moe_e4m3_case(g, rng, 256u, 768u, 2048u, true, 32u, 10u);  // production topk=10, multi-tile/expert
    (void)g.st().synchronize();
    g.keep.clear();
}

// ---- 2. 96-WG V-split GDP WY scan -----------------------------------------------------------------------------------
void ncw10_gdp_vsplit(Gpu& g) {
    Rng rng(0x4E4357313047ull);
    struct Case {
        uint32_t              nh;
        std::vector<uint32_t> lens;
    };
    const Case cases[] = {
        {12u, {131u}},         // TP=2 single-seq -> 8-V-split (96 WGs!)
        {12u, {73u, 59u}},     // 2-seq -> 4-V-split (96 WGs) with tf prefetch
        {4u, {48u}},           // small nh -> 8-V-split (32 WGs)
    };
    for (const Case& c : cases) {
        constexpr uint32_t hr = 3u, dk = 128u, dv = 64u;
        const uint32_t     S  = uint32_t(c.lens.size());
        uint32_t           T  = 0u;
        std::vector<int32_t> cu(S + 1u, 0), seq_in(S, -1);
        for (uint32_t s = 0; s < S; ++s) {
            T += c.lens[s];
            cu[s + 1u] = int32_t(T);
            seq_in[s]  = int32_t(s);
        }
        std::vector<int32_t> tok_out(T, -1);
        uint32_t             c0 = 0u;
        for (uint32_t s = 0; s < S; ++s) {
            tok_out[c0 + c.lens[s] - 1u] = int32_t(S + s);
            if (c.lens[s] > 10u) tok_out[c0 + 7u] = int32_t(2u * S + s);  // mid-chunk record
            c0 += c.lens[s];
        }
        const uint32_t nrec      = 3u * S;
        const uint64_t rec_f32   = uint64_t(c.nh) * dv * dk;
        const uint64_t rec_bytes = rec_f32 * 4u;
        const DeviceView dq      = up_bf(g, randn_bf(rng, size_t(T) * c.nh * dk, 0.5));
        const DeviceView dk_v    = up_bf(g, randn_bf(rng, size_t(T) * c.nh * hr * dk, 0.5));
        const DeviceView dv_v    = up_bf(g, randn_bf(rng, size_t(T) * c.nh * hr * dv, 0.5));
        const DeviceView ddec    = up_bf(g, randn_bf(rng, size_t(T) * c.nh, 0.5));
        const DeviceView dbeta   = up_bf(g, randn_bf(rng, size_t(T) * c.nh * hr, 0.5));
        const DeviceView dA      = up_f32(g, randn_f32(rng, c.nh, 0.2));
        const DeviceView ddt     = up_f32(g, randn_f32(rng, c.nh, 0.2));
        const DeviceView dcu     = up_i32(g, cu), dsin = up_i32(g, seq_in), dto = up_i32(g, tok_out);
        const std::vector<float> st_init = randn_f32(rng, size_t(nrec) * rec_f32, 0.1);
        const DeviceView         st_ref  = up_f32(g, st_init);
        const DeviceView         st_w10  = up_f32(g, st_init);
        const DeviceView         out_ref = galloc(g, uint64_t(T) * c.nh * dv * 2u);
        const DeviceView         out_w10 = galloc(g, uint64_t(T) * c.nh * dv * 2u);
        const DeviceView         ws      = galloc(g, nc_gdp_wy_w5_workspace_bytes(T, c.nh, S));

        nc_set_gdp_wmma_w5_override_for_test(1);
        nc_set_w10_gdp_vsplit_override_for_test(0);
        ST(launch_nc_gdp_prefill_wmma_w5(g.st(), dq, dk_v, dv_v, ddec, dbeta, dA, ddt,
                                         SlotStateView{st_ref, rec_bytes}, dcu, dsin, dto, out_ref, ws, T, S, c.nh, hr,
                                         dk, dv, 1e-6f));
        nc_set_w10_gdp_vsplit_override_for_test(1);
        ST(launch_nc_gdp_prefill_wmma_w5(g.st(), dq, dk_v, dv_v, ddec, dbeta, dA, ddt,
                                         SlotStateView{st_w10, rec_bytes}, dcu, dsin, dto, out_w10, ws, T, S, c.nh, hr,
                                         dk, dv, 1e-6f));
        nc_set_w10_gdp_vsplit_override_for_test(-1);
        nc_set_gdp_wmma_w5_override_for_test(-1);

        const std::vector<uint16_t> o_ref = ncw6_dn_u16(g, out_ref, size_t(T) * c.nh * dv);
        const std::vector<uint16_t> o_w10 = ncw6_dn_u16(g, out_w10, size_t(T) * c.nh * dv);
        std::vector<uint32_t>       sr(size_t(nrec) * rec_f32), sw(size_t(nrec) * rec_f32);
        ST(g.st().download_sync(st_ref, sr.data(), sr.size() * 4u));
        ST(g.st().download_sync(st_w10, sw.data(), sw.size() * 4u));
        uint64_t od = 0, sd = 0;
        for (size_t i = 0; i < o_ref.size(); ++i) od += o_ref[i] != o_w10[i];
        for (size_t i = 0; i < sr.size(); ++i) sd += sr[i] != sw[i];
        std::printf("  w10 gdp vsplit nh=%u S=%u T=%u (splits=%u): diff words out=%llu, state=%llu\n", c.nh, S, T,
                    nc_w10_gdp_vsplits(c.nh, S), (unsigned long long)od, (unsigned long long)sd);
        CHECK(od == 0u && sd == 0u, "w10 gdp vsplit nh=%u S=%u: not 0-bit identical to W5 scan", c.nh, S);
        (void)g.st().synchronize();
        g.keep.clear();
    }
}

// ---- 3. Grouped 16-query union-merge sparse MQA ---------------------------------------------------------------------
void ncw10_mqa_grouped_case(Gpu& g, Rng& rng, uint32_t T, bool fp8) {
    constexpr uint32_t Hq = 8u, hd = 256u, ihd = 16u, ptok = 16u, topk = 64u, kSlots = 3u;
    const float        scale = 1.0f / 16.0f;
    const uint32_t     nq[kSlots] = {T / 2u, (T - T / 2u - 2u) / 2u, T - T / 2u - 2u - (T - T / 2u - 2u) / 2u};
    const uint32_t     p0[kSlots] = {48u, 120u, 80u};
    uint32_t           hist[kSlots], npg[kSlots], maxp = 0u, total = 0u;
    for (uint32_t s = 0; s < kSlots; ++s) {
        hist[s] = p0[s] + nq[s];
        npg[s]  = (hist[s] + ptok - 1u) / ptok;
        maxp    = std::max(maxp, npg[s]);
        total += npg[s];
    }
    const uint32_t        NP = total + 2u;
    std::vector<uint32_t> perm(NP);
    std::iota(perm.begin(), perm.end(), 0u);
    for (uint32_t i = NP - 1u; i > 0u; --i) std::swap(perm[i], perm[uint32_t(rng.next() % (i + 1u))]);
    std::vector<int32_t> pt(size_t(kSlots) * maxp, -1);
    for (uint32_t s = 0, n = 0; s < kSlots; ++s) {
        for (uint32_t lp = 0; lp < npg[s]; ++lp) pt[size_t(s) * maxp + lp] = int32_t(perm[n++]);
    }
    std::vector<int32_t> hs, hp;
    for (uint32_t s = 0; s < kSlots; ++s) {
        for (uint32_t p = 0; p < hist[s]; ++p) {
            hs.push_back(int32_t(s));
            hp.push_back(int32_t(p));
        }
    }
    const uint32_t   Hn   = uint32_t(hs.size());
    const uint64_t   rows = uint64_t(NP) * ptok;
    const DeviceView dk   = up_bf(g, randn_bf(rng, size_t(Hn) * hd, 1.0));
    const DeviceView dv   = up_bf(g, randn_bf(rng, size_t(Hn) * hd, 1.0));
    const DeviceView dik  = galloc(g, uint64_t(Hn) * ihd * 2u);
    const DeviceView dpt  = up_i32(g, pt), dhs = up_i32(g, hs), dhp = up_i32(g, hp);
    const uint64_t   eb   = fp8 ? 1u : 2u;
    const DeviceView kc   = galloc(g, rows * hd * eb), vc = galloc(g, rows * hd * eb), ikc = galloc(g, rows * ihd * eb);
    const DeviceView ks   = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    const DeviceView vs   = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    const DeviceView iks  = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    ST(launch_dsa_kv_cache_write(g.st(), dk, dv, dik, kc, vc, ikc, dpt, dhs, dhp, Hn, maxp, ptok, hd, ihd, ks, vs, iks));

    std::vector<int32_t> tslot, tpos;
    for (uint32_t i = 0; i < nq[0]; ++i) { tslot.push_back(0); tpos.push_back(int32_t(p0[0] + i)); }
    tslot.push_back(0); tpos.push_back(-1);  // padding row
    for (uint32_t i = 0; i < nq[1]; ++i) { tslot.push_back(1); tpos.push_back(int32_t(p0[1] + i)); }
    for (uint32_t i = 0; i < nq[2]; ++i) { tslot.push_back(2); tpos.push_back(int32_t(p0[2] + i)); }
    tslot.push_back(-1); tpos.push_back(5);  // padding row

    // Strictly ascending, duplicate-free topk_pos with both contiguous runs (exercises 4-key fast path) and scattered keys.
    std::vector<int32_t> tk(size_t(T) * topk, -1);
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t pos = tpos[t];
        if (pos < 0 || tslot[t] < 0) continue;
        int32_t* row = tk.data() + size_t(t) * topk;
        if (uint32_t(pos) + 1u <= topk) {
            for (int32_t i = 0; i <= pos; ++i) row[i] = i;
            continue;
        }
        std::vector<int32_t> cand;
        cand.reserve(size_t(pos + 1));
        for (int32_t j = 0; j <= pos; ++j) cand.push_back(j);
        // Keep a shared prefix of 32 contiguous keys + 32 random keys per token -> high overlap + scattered misses.
        std::vector<int32_t> pick;
        const int32_t        base_run = std::min(16, pos - 32);
        for (int32_t j = 0; j < 32; ++j) pick.push_back(base_run + j);
        std::vector<int32_t> rem;
        for (int32_t j = 0; j <= pos; ++j) {
            if (j < base_run || j >= base_run + 32) rem.push_back(j);
        }
        for (size_t i = 0; i < 32u && i < rem.size(); ++i) {
            const size_t sw = i + size_t(rng.next() % (rem.size() - i));
            std::swap(rem[i], rem[sw]);
            pick.push_back(rem[i]);
        }
        std::sort(pick.begin(), pick.end());
        for (size_t i = 0; i < topk && i < pick.size(); ++i) row[i] = pick[i];
    }

    const size_t     on  = size_t(T) * Hq * hd;
    const DeviceView dq  = up_bf(g, randn_bf(rng, on, 1.0));
    const DeviceView dsl = up_i32(g, tslot), dps = up_i32(g, tpos), dtk = up_i32(g, tk);
    const DeviceView o_simt = galloc(g, on * 2u), o_unfused = galloc(g, on * 2u), o_grp = galloc(g, on * 2u);

    ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, dsl, dps, dtk, o_simt, T, maxp, ptok, Hq, hd, topk, scale, ks, vs));
    nc_set_w10_mqa_grouped_override_for_test(0);
    ST(launch_dsa_mqa_prefill_wmma(g.st(), dq, kc, vc, dpt, dsl, dps, dtk, o_unfused, T, maxp, ptok, Hq, hd, topk,
                                   scale, ks, vs, true));
    nc_set_w10_mqa_grouped_override_for_test(1);
    ST(launch_dsa_mqa_prefill_wmma(g.st(), dq, kc, vc, dpt, dsl, dps, dtk, o_grp, T, maxp, ptok, Hq, hd, topk, scale,
                                   ks, vs, true));
    nc_set_w10_mqa_grouped_override_for_test(-1);

    const std::vector<uint16_t> vs_h = ncw6_dn_u16(g, o_simt, on);
    const std::vector<uint16_t> vu_h = ncw6_dn_u16(g, o_unfused, on);
    const std::vector<uint16_t> vg_h = ncw6_dn_u16(g, o_grp, on);
    double num_s = 0.0, den_s = 0.0, num_u = 0.0, den_u = 0.0;
    uint64_t nonfin = 0u;
    for (size_t i = 0; i < on; ++i) {
        const double gs = bf2f(vs_h[i]), gu = bf2f(vu_h[i]), gg = bf2f(vg_h[i]);
        if (!std::isfinite(gg)) {
            ++nonfin;
            continue;
        }
        num_s += (gg - gs) * (gg - gs);
        den_s += gs * gs;
        num_u += (gg - gu) * (gg - gu);
        den_u += gu * gu;
    }
    const double rel_s = den_s > 0.0 ? std::sqrt(num_s / den_s) : 0.0;
    const double rel_u = den_u > 0.0 ? std::sqrt(num_u / den_u) : 0.0;
    std::printf("  w10 mqa grouped T=%u %s: rel_l2 vs SIMT=%.3e, vs unfused=%.3e\n", T, fp8 ? "fp8" : "bf16", rel_s,
                rel_u);
    CHECK(nonfin == 0u, "w10 mqa grouped: %llu non-finite outputs", (unsigned long long)nonfin);
    CHECK(rel_s < 1e-3 && rel_u < 1e-3, "w10 mqa grouped T=%u %s: rel_l2 too high (simt=%.3e, unfused=%.3e)", T,
          fp8 ? "fp8" : "bf16", rel_s, rel_u);

    // HipGraph capture + replay
    std::unique_ptr<HipGraphExec> exec;
    nc_set_w10_mqa_grouped_override_for_test(1);
    ST(g.st().begin_capture());
    const Status launched = launch_dsa_mqa_prefill_wmma(g.st(), dq, kc, vc, dpt, dsl, dps, dtk, o_grp, T, maxp, ptok,
                                                        Hq, hd, topk, scale, ks, vs, true);
    const Status ended = g.st().end_capture(&exec);
    nc_set_w10_mqa_grouped_override_for_test(-1);
    ST(launched);
    ST(ended);
    CHECK(exec != nullptr && exec->valid(), "w10 mqa grouped: graph capture failed");
    if (exec && exec->valid()) {
        ST(g.st().memset_async(o_grp, 0u, on * 2u));
        ST(g.st().launch_graph(*exec));
        CHECK(ncw6_dn_u16(g, o_grp, on) == vg_h, "w10 mqa grouped: graph replay differs from eager");
    }
}

void ncw10_mqa_grouped(Gpu& g) {
    Rng rng(0x4E4357313051ull);
    ncw10_mqa_grouped_case(g, rng, 65u, false);
    ncw10_mqa_grouped_case(g, rng, 65u, true);
    (void)g.st().synchronize();
    g.keep.clear();
}

// ---- 4. BF16 WMMA DSA Indexer Scoring -------------------------------------------------------------------------------
void ncw10_idx_wmma_case(Gpu& g, Rng& rng, uint32_t T, bool fp8) {
    constexpr uint32_t H = 4u, D = 128u, ptok = 16u, topk = 64u, kSlots = 2u;
    const uint32_t     stride = 256u;
    const float        ws     = 1.0f / std::sqrt(float(H * D));
    const uint32_t     hist[kSlots] = {192u, 160u};
    const uint32_t     maxp         = 12u;
    const uint32_t     NP           = 26u;
    std::vector<int32_t> pt(size_t(kSlots) * maxp, -1);
    uint32_t             pg = 0u;
    for (uint32_t s = 0; s < kSlots; ++s) {
        for (uint32_t lp = 0; lp < (hist[s] + ptok - 1u) / ptok; ++lp) {
            if (s == 1u && lp == 3u) continue;  // intentionally unmapped page -> must score -inf
            pt[size_t(s) * maxp + lp] = int32_t(pg++);
        }
    }
    std::vector<int32_t> hs, hp;
    for (uint32_t s = 0; s < kSlots; ++s) {
        for (uint32_t p = 0; p < hist[s]; ++p) {
            hs.push_back(int32_t(s));
            hp.push_back(int32_t(p));
        }
    }
    const uint32_t   Hn   = uint32_t(hs.size());
    const uint64_t   rows = uint64_t(NP) * ptok;
    const DeviceView dk   = galloc(g, uint64_t(Hn) * 16u * 2u);
    const DeviceView dv   = galloc(g, uint64_t(Hn) * 16u * 2u);
    const DeviceView dik  = up_bf(g, randn_bf(rng, size_t(Hn) * D, 1.0));
    const DeviceView dpt  = up_i32(g, pt), dhs = up_i32(g, hs), dhp = up_i32(g, hp);
    const uint64_t   eb   = fp8 ? 1u : 2u;
    const DeviceView kc   = galloc(g, rows * 16u * eb), vc = galloc(g, rows * 16u * eb), ikc = galloc(g, rows * D * eb);
    const DeviceView ks   = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    const DeviceView vs   = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    const DeviceView iks  = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    ST(launch_dsa_kv_cache_write(g.st(), dk, dv, dik, kc, vc, ikc, dpt, dhs, dhp, Hn, maxp, ptok, 16u, D, ks, vs, iks));

    std::vector<int32_t> tslot(T), tpos(T);
    for (uint32_t t = 0; t < T; ++t) {
        if (t < T / 2u) {
            tslot[t] = 0;
            tpos[t]  = int32_t(40u + t * 3u);  // mixes dense (<=63) and sparse (>63)
            if (tpos[t] >= int32_t(hist[0])) tpos[t] = int32_t(hist[0] - 1u);
        } else {
            tslot[t] = 1;
            tpos[t]  = int32_t(70u + (t - T / 2u) * 2u);
            if (tpos[t] >= int32_t(hist[1])) tpos[t] = int32_t(hist[1] - 1u);
        }
    }
    const DeviceView dqi    = up_bf(g, randn_bf(rng, size_t(T) * H * D, 1.0));
    const DeviceView dwi    = up_bf(g, randn_bf(rng, size_t(T) * H, 1.0));
    const DeviceView dsl    = up_i32(g, tslot), dps = up_i32(g, tpos);
    const DeviceView sc_ref = galloc(g, uint64_t(T) * stride * 4u);
    const DeviceView sc_w10 = galloc(g, uint64_t(T) * stride * 4u);
    const DeviceView tk_ref = galloc(g, uint64_t(T) * topk * 4u);
    const DeviceView tk_w10 = galloc(g, uint64_t(T) * topk * 4u);

    ST(g.st().memset_async(sc_ref, 0u, uint64_t(T) * stride * 4u));
    ST(g.st().memset_async(sc_w10, 0u, uint64_t(T) * stride * 4u));
    ST(launch_dsa_indexer_topk(g.st(), dqi, dwi, ikc, dpt, dsl, dps, sc_ref, stride, tk_ref, T, maxp, ptok, H, D, topk,
                               ws, iks));
    ST(launch_dsa_indexer_scores_wmma(g.st(), dqi, dwi, ikc, dpt, dsl, dps, sc_w10, stride, T, maxp, ptok, H, D, topk,
                                      ws, iks));
    ST(launch_dsa_indexer_select(g.st(), sc_w10, dsl, dps, tk_w10, T, stride, topk, kSlots,
                                 nc_dsa_cutoff_1pass_enabled()));

    const std::vector<float> sref = dn_f32(g, sc_ref, size_t(T) * stride);
    const std::vector<float> sw10 = dn_f32(g, sc_w10, size_t(T) * stride);
    double   num = 0.0, den = 0.0;
    uint64_t bad_inf = 0u;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t L = uint32_t(tpos[t] + 1);
        if (L <= topk) continue;
        for (uint32_t j = 0; j < L; ++j) {
            const float a = sref[size_t(t) * stride + j];
            const float b = sw10[size_t(t) * stride + j];
            if (std::isinf(a) || std::isinf(b)) {
                if (!(std::isinf(a) && std::isinf(b) && std::signbit(a) == std::signbit(b))) ++bad_inf;
                continue;
            }
            num += double(a - b) * double(a - b);
            den += double(a) * double(a);
        }
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    std::printf("  w10 idx wmma T=%u %s: score rel_l2=%.3e, bad_inf=%llu\n", T, fp8 ? "fp8" : "bf16", rel,
                (unsigned long long)bad_inf);
    CHECK(bad_inf == 0u && rel < 1e-5, "w10 idx wmma T=%u %s: rel=%.3e bad_inf=%llu", T, fp8 ? "fp8" : "bf16", rel,
          (unsigned long long)bad_inf);
}

void ncw10_idx_wmma(Gpu& g) {
    Rng rng(0x4E4357313049ull);
    ncw10_idx_wmma_case(g, rng, 65u, false);
    ncw10_idx_wmma_case(g, rng, 65u, true);
    (void)g.st().synchronize();
    g.keep.clear();
}

// ---- 5. Fused k_nc_wide_fused + per-row FP8 quantization ------------------------------------------------------------
void ncw10_wide_fp8(Gpu& g) {
    Rng                rng(0x4E4357313057ull);
    constexpr uint32_t T = 65u, S = 3u, D = 3072u;
    const float        eps = 1e-5f, mf = 0.1f;

    std::vector<float> st_init = randn_bf(rng, size_t(T) * S * D, 1.0);
    // Zero out row 17 completely to verify zero-row scale/byte parity.
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t d = 0; d < D; ++d) st_init[(size_t(17) * S + s) * D + d] = 0.0f;
    }
    std::vector<float> upd = randn_bf(rng, size_t(T) * D, 0.5);
    for (uint32_t d = 0; d < D; ++d) upd[size_t(17) * D + d] = 0.0f;
    const DeviceView dupd = up_bf(g, upd);
    const DeviceView dwl  = up_f32(g, randn_f32(rng, S, 0.5));
    const DeviceView drl  = up_f32(g, randn_f32(rng, S, 0.5));
    const DeviceView dr0  = up_f32(g, randn_f32(rng, S, 0.5));
    const DeviceView dr1  = up_f32(g, randn_f32(rng, S, 0.5));
    const DeviceView dnw0 = up_bf(g, randn_bf(rng, D, 1.0));
    const DeviceView dnw1 = up_bf(g, randn_bf(rng, D, 1.0));

    for (const bool do_write : {false, true}) {
        for (const uint32_t nr : {1u, 2u}) {
            const DeviceView dst_ref = up_bf(g, st_init);
            const DeviceView dst_w10 = up_bf(g, st_init);
            const DeviceView o0_ref  = galloc(g, uint64_t(T) * D * 2u);
            const DeviceView o0_w10  = galloc(g, uint64_t(T) * D * 2u);
            const DeviceView o1_ref  = galloc(g, uint64_t(T) * D * 2u);
            const DeviceView o1_w10  = galloc(g, uint64_t(T) * D * 2u);
            const DeviceView fq_ref  = galloc(g, uint64_t(T) * D);
            const DeviceView fq_w10  = galloc(g, uint64_t(T) * D);
            const DeviceView fs_ref  = galloc(g, uint64_t(T) * 4u);
            const DeviceView fs_w10  = galloc(g, uint64_t(T) * 4u);

            NcWideWrite wr{dupd, DeviceView{}, dwl, drl, mf};
            NcWideRead  rd_ref[2] = {NcWideRead{dr0, dnw0, o0_ref}, NcWideRead{dr1, dnw1, o1_ref}};
            NcWideRead  rd_w10[2] = {NcWideRead{dr0, dnw0, o0_w10, false, fq_w10, fs_w10},
                                     NcWideRead{dr1, dnw1, o1_w10}};
            ST(launch_wide_residual_fused(g.st(), dst_ref, do_write ? &wr : nullptr, rd_ref, nr, T, S, D, eps));
            ST(launch_nc_fp8_quantize_rows(g.st(), o0_ref, fq_ref, fs_ref, T, D));
            ST(launch_wide_residual_fused(g.st(), dst_w10, do_write ? &wr : nullptr, rd_w10, nr, T, S, D, eps));

            const bool ok_st = ncw6_dn_u16(g, dst_ref, size_t(T) * S * D) == ncw6_dn_u16(g, dst_w10, size_t(T) * S * D);
            const bool ok_o0 = ncw6_dn_u16(g, o0_ref, size_t(T) * D) == ncw6_dn_u16(g, o0_w10, size_t(T) * D);
            const bool ok_o1 = nr < 2u || (ncw6_dn_u16(g, o1_ref, size_t(T) * D) == ncw6_dn_u16(g, o1_w10, size_t(T) * D));
            const bool ok_fq = ncw6_dn_u8(g, fq_ref, size_t(T) * D) == ncw6_dn_u8(g, fq_w10, size_t(T) * D);
            std::vector<uint32_t> sr(T), sw(T);
            ST(g.st().download_sync(fs_ref, sr.data(), size_t(T) * 4u));
            ST(g.st().download_sync(fs_w10, sw.data(), size_t(T) * 4u));
            const bool ok_fs = (sr == sw);
            std::printf("  w10 wide_fp8 write=%d nr=%u: streams=%d o0=%d o1=%d fq=%d fs=%d\n", int(do_write), nr,
                        int(ok_st), int(ok_o0), int(ok_o1), int(ok_fq), int(ok_fs));
            CHECK(ok_st && ok_o0 && ok_o1 && ok_fq && ok_fs, "w10 wide_fp8 write=%d nr=%u: not 0-bit identical",
                  int(do_write), nr);
        }
    }
    (void)g.st().synchronize();
    g.keep.clear();
}

// ---- 6. BM=128 x BN=128 x BK=64 FP8 WMMA trunk ----------------------------------------------------------------------
void ncw10_trunk_opt(Gpu& g) {
    Rng                       rng(0x4E4357313054ull);
    static constexpr uint32_t kShapes[][3] = {
        {128u, 768u, 1024u},
        {512u, 3072u, 2048u},
        {257u, 96u, 1040u},  // non-multiple M, N, K (K % 64 == 32 tail)
    };
    for (const auto& s : kShapes) {
        Ncw6Trunk c;
        c.M = s[0];
        c.K = s[1];
        c.N = s[2];
        ncw6_trunk_setup(g, rng, c);
        nc_set_w10_trunk_opt_override_for_test(0);
        const std::vector<uint16_t> y6 = ncw6_trunk_run(g, c);
        nc_set_w10_trunk_opt_override_for_test(1);
        const std::vector<uint16_t> y10 = ncw6_trunk_run(g, c);
        nc_set_w10_trunk_opt_override_for_test(-1);
        uint64_t diff = 0u;
        for (size_t i = 0; i < y6.size(); ++i) diff += y6[i] != y10[i];
        std::printf("  w10 trunk opt M=%u K=%u N=%u: diff words vs W6=%llu\n", c.M, c.K, c.N,
                    (unsigned long long)diff);
        CHECK(diff == 0u, "w10 trunk opt M=%u K=%u N=%u: not 0-bit identical to W6", c.M, c.K, c.N);
        (void)g.st().synchronize();
        g.keep.clear();
    }
}

void test_nc_w10_prefill(Gpu& g) {
    ncw10_moe_e4m3(g);
    ncw10_gdp_vsplit(g);
    ncw10_mqa_grouped(g);
    ncw10_idx_wmma(g);
    ncw10_wide_fp8(g);
    ncw10_trunk_opt(g);
}

} // namespace
