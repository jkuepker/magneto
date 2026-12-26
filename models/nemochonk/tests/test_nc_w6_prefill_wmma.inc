// models/nemochonk/tests/test_nc_w6_prefill_wmma.inc — [NC-W6] prefill WMMA squeeze:
//   (A) `launch_nc_trunk_fp8_wmma_w6` (nemochonk_trunk_w6_wmma.hip);
//   (B) the 16-wave grouped MoE FP8 stage kernel (MAGNETO_NC_MOE_FP8_W6, nemochonk_moe_wmma.hip) vs the W4 kernel.
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp (2 lines):
//     #include "test_nc_w6_prefill_wmma.inc"   // FILE scope, after the closing `} // namespace` (next to
//                                             // test_nc_w4_gemv_p2p.inc): includes its header, then reopens the
//                                             // anonymous namespace, reusing Gpu, Rng, rb, randn_f32, mxfp4_quant /
//                                             // mxfp4_dequant, up_* / dn_* / galloc, CHECK, ST and the ncw4_* helpers
//     {"nc_w6_prefill_wmma", [&] { test_nc_w6_prefill_wmma(g0); }},   // in `cases[]`
//
// Gates (A): vs an exact FP8xFP8 reference built from the DEVICE's quantized bytes / scales, rel_l2 < 1e-3; three
// launches bit-identical; every word of [M, N] written and nothing past it; zero rows give 0; HipGraph replay ==
// eager, also after the inputs change in place.
// Gates (B): W6 output, `inter` and `part` bit-identical to W4 (same per-element math and sum order); two W6 launches
// bit-identical; 0 non-finite; FP8-emulated FP64 reference per stage (from the kernel's own inputs) rel_l2 <= 1e-5;
// HipGraph replay == eager, also after the routing and activations change in place.

#include "nemochonk_trunk_w6_wmma.hpp"
#include "nemochonk_trunk_wmma.hpp"

namespace {

constexpr size_t   kNcw6Guard  = 4096u;
constexpr uint16_t kNcw6Poison = 0xA5A5u;  // as BF16 ~ -2.9e-16: never a result of the Gaussian cases below

float ncw6_e4m3_dec(uint8_t b) {
    const uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
    float          v;
    if (e == 0xFu && m == 7u) {
        v = std::nanf("");
    } else if (e == 0u) {
        v = float(m) / 512.0f;
    } else {
        v = std::ldexp(float(8u + m), int(e) - 10);
    }
    return (b & 0x80u) != 0u ? -v : v;
}

std::vector<uint8_t> ncw6_dn_u8(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<uint8_t> o(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n), o.data(), n);
    return o;
}
std::vector<uint16_t> ncw6_dn_u16(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<uint16_t> o(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n * 2u), o.data(), n * 2u);
    return o;
}

// Gaussian rows with per-row magnitudes 2^[-3, 3] (a swapped / shifted row or column scale cannot hide).
std::vector<float> ncw6_rows(Rng& rng, uint32_t rows, uint32_t cols, double sd) {
    std::vector<float> v(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const double s = sd * std::ldexp(1.0, int((r * 5u) % 7u) - 3);
        for (uint32_t c = 0; c < cols; ++c) v[size_t(r) * cols + c] = float(rb(s * rng.normal()));
    }
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// (A) trunk
// ---------------------------------------------------------------------------------------------------------------------
struct Ncw6Trunk {
    uint32_t             M = 0, K = 0, N = 0;
    DeviceView           dxq, dxs, dwq, dws, dout;
    std::vector<uint8_t> xq, wq;
    std::vector<float>   xs, ws;
};

void ncw6_trunk_setup(Gpu& g, Rng& rng, Ncw6Trunk& c) {
    const size_t     MK = size_t(c.M) * c.K, NK = size_t(c.N) * c.K, MN = size_t(c.M) * c.N;
    const DeviceView dx = up_bf(g, ncw6_rows(rng, c.M, c.K, 1.0));
    const DeviceView dw = up_bf(g, ncw6_rows(rng, c.N, c.K, 1.0 / std::sqrt(double(c.K))));
    c.dxq  = galloc(g, MK);
    c.dxs  = galloc(g, size_t(c.M) * 4u);
    c.dwq  = galloc(g, NK);
    c.dws  = galloc(g, size_t(c.N) * 4u);
    c.dout = galloc(g, (MN + kNcw6Guard) * 2u);
    ST(launch_nc_fp8_quantize_rows(g.st(), dx, c.dxq, c.dxs, c.M, c.K));
    ST(launch_nc_fp8_quantize_rows(g.st(), dw, c.dwq, c.dws, c.N, c.K));
    c.xq = ncw6_dn_u8(g, c.dxq, MK);
    c.wq = ncw6_dn_u8(g, c.dwq, NK);
    c.xs = dn_f32(g, c.dxs, c.M);
    c.ws = dn_f32(g, c.dws, c.N);
}

// Poisons out + guard, launches once, returns the raw M x N words; checks full coverage and the guard band.
std::vector<uint16_t> ncw6_trunk_run(Gpu& g, const Ncw6Trunk& c) {
    const size_t MN = size_t(c.M) * c.N;
    (void)g.st().memset_async(c.dout, 0xA5u, (MN + kNcw6Guard) * 2u);
    const Status st = launch_nc_trunk_fp8_wmma_w6(g.st(), c.dxq, c.dxs, c.dwq, c.dws, c.dout, c.M, c.N, c.K);
    CHECK(st.ok(), "w6 trunk M=%u K=%u N=%u: launch failed: %s", c.M, c.K, c.N, st.message.c_str());
    std::vector<uint16_t> y       = ncw6_dn_u16(g, c.dout, MN + kNcw6Guard);
    uint64_t              dirty   = 0, missing = 0;
    for (size_t i = MN; i < y.size(); ++i) dirty += y[i] != kNcw6Poison;
    for (size_t i = 0; i < MN; ++i) missing += y[i] == kNcw6Poison;
    CHECK(dirty == 0u, "w6 trunk M=%u K=%u N=%u: %llu words written past [M, N]", c.M, c.K, c.N,
          (unsigned long long)dirty);
    CHECK(missing == 0u, "w6 trunk M=%u K=%u N=%u: %llu words never written", c.M, c.K, c.N,
          (unsigned long long)missing);
    y.resize(MN);
    return y;
}

void ncw6_trunk_accuracy(Gpu& g, Rng& rng, uint32_t M, uint32_t K, uint32_t N) {
    Ncw6Trunk c;
    c.M = M;
    c.K = K;
    c.N = N;
    ncw6_trunk_setup(g, rng, c);
    const std::vector<uint16_t> y = ncw6_trunk_run(g, c);
    for (int rep = 0; rep < 2; ++rep) {
        CHECK(ncw6_trunk_run(g, c) == y, "w6 trunk M=%u K=%u N=%u: repeated launch is not bit-identical", M, K, N);
    }
    // Direct W5-vs-W6 bitwise identity on the exact same quantized inputs (strongest check of the XOR swizzle + 4x4 grid).
    if (nc_trunk_fp8_wmma_supported(M, N, K)) {
        const size_t MN = size_t(M) * N;
        (void)g.st().memset_async(c.dout, 0xA5u, MN * 2u);
        ST(launch_nc_trunk_fp8_wmma(g.st(), c.dxq, c.dxs, c.dwq, c.dws, c.dout, M, N, K));
        const std::vector<uint16_t> y_w5 = ncw6_dn_u16(g, c.dout, MN);
        uint64_t                    diff = 0;
        for (size_t i = 0; i < MN; ++i) diff += y[i] != y_w5[i];
        CHECK(diff == 0u, "w6 trunk M=%u K=%u N=%u: %llu / %zu words differ from W5", M, K, N,
              (unsigned long long)diff, MN);
    }

    // Reference rows: all of them for small cases, else block / super-tile boundary rows.
    std::vector<uint32_t> rows;
    if (uint64_t(M) * K * N <= 200000000ull) {
        for (uint32_t m = 0; m < M; ++m) rows.push_back(m);
    } else {
        for (const uint32_t m : {0u, 31u, 32u, 63u, 64u, 255u, 256u, M / 2u, (M - 1u) / 64u * 64u, M - 1u}) {
            if (m < M) rows.push_back(m);
        }
    }
    float dec[256];
    for (uint32_t b = 0; b < 256u; ++b) dec[b] = ncw6_e4m3_dec(uint8_t(b));
    double             num = 0.0, den = 0.0;
    uint64_t           nonfinite = 0;
    std::vector<float> a(K);
    for (const uint32_t m : rows) {
        for (uint32_t k = 0; k < K; ++k) a[k] = dec[c.xq[size_t(m) * K + k]];
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t* wq = &c.wq[size_t(n) * K];
            float          s  = 0.0f;
            for (uint32_t k = 0; k < K; ++k) s += a[k] * dec[wq[k]];
            const double r   = double(bf2f(f2bf((s * c.xs[m]) * c.ws[n])));
            const double got = double(bf2f(y[size_t(m) * N + n]));
            if (!std::isfinite(got)) {
                ++nonfinite;
                continue;
            }
            num += (got - r) * (got - r);
            den += r * r;
        }
    }
    const double e = den > 0.0 ? std::sqrt(num / den) : 1.0;
    std::printf("  w6 trunk fp8 M=%-4u K=%-4u N=%-4u: vs FP8xFP8 rel_l2 %.3e\n", M, K, N, e);
    CHECK(nonfinite == 0u, "w6 trunk M=%u K=%u N=%u: %llu non-finite outputs", M, K, N, (unsigned long long)nonfinite);
    CHECK(e < 1e-3, "w6 trunk M=%u K=%u N=%u vs exact FP8xFP8: rel_l2 %.3e >= 1e-3", M, K, N, e);
}

void ncw6_trunk_zero_and_graph(Gpu& g, Rng& rng) {
    // Zero x_scale / w_scale over non-zero bytes: exactly 0.
    Ncw6Trunk c;
    c.M = 129;
    c.K = 2048;
    c.N = 768;
    ncw6_trunk_setup(g, rng, c);
    {
        Ncw6Trunk          z  = c;
        std::vector<float> xs = c.xs, ws = c.ws;
        xs[67]  = 0.0f;
        ws[263] = 0.0f;
        z.dxs   = up_f32(g, xs);
        z.dws   = up_f32(g, ws);
        const std::vector<uint16_t> y   = ncw6_trunk_run(g, z);
        uint64_t                    bad = 0;
        for (uint32_t n = 0; n < c.N; ++n) bad += (y[size_t(67) * c.N + n] & 0x7FFFu) != 0u;
        for (uint32_t m = 0; m < c.M; ++m) bad += (y[size_t(m) * c.N + 263u] & 0x7FFFu) != 0u;
        CHECK(bad == 0u, "w6 trunk: %llu non-zero outputs on zero scales", (unsigned long long)bad);
    }

    const size_t                MN    = size_t(c.M) * c.N;
    const std::vector<uint16_t> eager = ncw6_trunk_run(g, c);
    std::unique_ptr<HipGraphExec> exec;
    ST(g.st().begin_capture());
    const Status launched = launch_nc_trunk_fp8_wmma_w6(g.st(), c.dxq, c.dxs, c.dwq, c.dws, c.dout, c.M, c.N, c.K);
    const Status ended    = g.st().end_capture(&exec);  // always end the capture, even after a failed launch
    ST(launched);
    ST(ended);
    CHECK(exec != nullptr && exec->valid(), "w6 trunk: graph capture produced no graph");
    if (exec == nullptr || !exec->valid()) return;
    ST(g.st().memset_async(c.dout, 0u, MN * 2u));
    ST(g.st().launch_graph(*exec));
    CHECK(ncw6_dn_u16(g, c.dout, MN) == eager, "w6 trunk: graph replay differs from eager");
    const DeviceView dx2 = up_bf(g, ncw6_rows(rng, c.M, c.K, 1.0));
    ST(launch_nc_fp8_quantize_rows(g.st(), dx2, c.dxq, c.dxs, c.M, c.K));
    ST(g.st().launch_graph(*exec));
    const std::vector<uint16_t> replay2 = ncw6_dn_u16(g, c.dout, MN);
    CHECK(replay2 == ncw6_trunk_run(g, c), "w6 trunk: graph replay on new inputs differs from eager");
    CHECK(replay2 != eager, "w6 trunk: new inputs did not change the output");
}

void ncw6_trunk(Gpu& g) {
    Rng rng(0x4E43573654ull);
    const DeviceView v = galloc(g, 1u << 16);
    CHECK(launch_nc_trunk_fp8_wmma_w6(g.st(), v, v, v, v, v, 0u, 16u, 32u).ok(), "w6 trunk: M = 0 must be Ok");
    CHECK(!launch_nc_trunk_fp8_wmma_w6(g.st(), v, v, v, v, v, 1u, 8u, 32u).ok(), "w6 trunk: N %% 16 != 0 accepted");
    CHECK(!launch_nc_trunk_fp8_wmma_w6(g.st(), v, v, v, v, v, 1u, 16u, 48u).ok(), "w6 trunk: K %% 32 != 0 accepted");
    CHECK(!launch_nc_trunk_fp8_wmma_w6(g.st(), v, v, v, v, v, 4096u, 16u, 32u).ok(),
          "w6 trunk: undersized views accepted");
    nc_set_trunk_fp8_w6_override_for_test(0);
    CHECK(!nc_trunk_fp8_w6_enabled(), "w6 trunk: override 0 must disable");
    nc_set_trunk_fp8_w6_override_for_test(1);
    CHECK(nc_trunk_fp8_w6_enabled(), "w6 trunk: override 1 must enable");
    nc_set_trunk_fp8_w6_override_for_test(-1);

    // {M, K, N}: M over {17, 65, 129, 512, 2048} with the NemoChonk widths, boundary shapes, and shapes whose block
    // counts are not multiples of the 4 x 4 super-tile (M = 321 -> 6 m tiles, N = 784 -> 7 n tiles, ...).
    static constexpr uint32_t kShapes[][3] = {
        {17u, 768u, 256u},    {17u, 6144u, 6144u},  {65u, 2048u, 768u},   {65u, 3072u, 2304u},
        {129u, 768u, 3072u},  {129u, 1536u, 1536u}, {512u, 3072u, 2048u}, {512u, 6144u, 256u},
        {2048u, 768u, 6144u}, {2048u, 2048u, 2048u}, {2048u, 6144u, 768u}, {1u, 32u, 16u},
        {63u, 800u, 144u},    {200u, 2080u, 272u},  {321u, 96u, 784u},    {257u, 64u, 1168u},
        {577u, 160u, 640u},
    };
    for (const auto& s : kShapes) {
        ncw6_trunk_accuracy(g, rng, s[0], s[1], s[2]);
        (void)g.st().synchronize();
        g.keep.clear();
    }
    ncw6_trunk_zero_and_graph(g, rng);
    (void)g.st().synchronize();
    g.keep.clear();
}

// ---------------------------------------------------------------------------------------------------------------------
// (B) grouped MoE: W6 vs W4
// ---------------------------------------------------------------------------------------------------------------------
struct Ncw6MoeOut {
    std::vector<uint16_t> y;
    std::vector<uint32_t> inter, part;  // raw F32 bits of the workspace rows
};

// `emu_step` = 0: no FP64 reference (large T), else every emu_step-th token. `lat` / `I` pick the stage widths: a width
// that is not a multiple of 256 makes that stage fall back to W4.
void ncw6_moe_case(Gpu& g, Rng& rng, uint32_t T, uint32_t lat, uint32_t I, bool hdr, uint32_t emu_step) {
    const uint32_t E = 8, k = 4;
    const float    clamp = 16.0f;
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
                const double v                   = rs * bs * rng.normal();
                z[size_t(t) * lat + b * 32u + i] = zero_blk ? 0.0f : float(rb(v));
            }
        }
        if (hdr && t % 11u == 4u) z[size_t(t) * lat + (t * 7u) % lat] = float(rb(((t & 1u) != 0u ? -60.0 : 60.0) * rs));
    }
    // Expert 0 hot (full + partial tiles), experts 5 / 6 empty, invalid ids -1 and == E.
    const uint32_t kActive[6] = {0u, 1u, 2u, 3u, 4u, 7u};
    auto           route      = [&](std::vector<int32_t>& ids) {
        ids.assign(size_t(T) * k, 0);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t pick[4] = {0u, 0u, 0u, 0u};
            for (uint32_t j = 0; j < k; ++j) {
                for (;;) {
                    const uint32_t c   = (j == 0u && rng.uni() < 0.75) ? 0u : kActive[rng.next() % 6u];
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
    };
    std::vector<int32_t> ids;
    route(ids);
    std::vector<float> wts(size_t(T) * k);
    for (float& w : wts) w = float(0.2 + rng.uni());

    const DeviceView dw1b = up_u8(g, w1b), dw1s = up_u8(g, w1s), dw2b = up_u8(g, w2b), dw2s = up_u8(g, w2s);
    const DeviceView dz = up_bf(g, z), did = up_i32(g, ids), dwt = up_f32(g, wts);
    const uint64_t   wsb = mxfp4_moe_grouped_workspace_bytes(T, k, I, lat, E);
    const DeviceView ws4 = galloc(g, wsb), ws6 = galloc(g, wsb);
    const size_t     n = size_t(T) * lat, P = size_t(T) * k;
    const DeviceView dy = galloc(g, n * 2u);
    const uint64_t   part_off = nc_moe_align256(uint64_t(P) * I * 4u);
    auto             launch   = [&](const DeviceView& ws) {
        return launch_mxfp4_moe_forward_grouped_fp8(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, ws, dy, T, E, k, lat,
                                                    I, clamp);
    };
    auto bits = [&](const DeviceView& v, size_t cnt) {
        std::vector<uint32_t> o(cnt);
        (void)g.st().synchronize();
        (void)g.st().download_sync(v.slice(0, cnt * 4u), o.data(), cnt * 4u);
        return o;
    };
    auto run = [&](int w6, const DeviceView& ws) {
        nc_set_moe_fp8_w6_override_for_test(w6);
        (void)g.st().memset_async(ws, 0u, wsb);
        (void)g.st().memset_async(dy, 0xA5u, n * 2u);
        const Status st = launch(ws);
        CHECK(st.ok(), "w6 moe T=%u: launch failed: %s", T, st.message.c_str());
        Ncw6MoeOut o;
        o.y     = ncw6_dn_u16(g, dy, n);
        o.inter = bits(ws, P * I);
        o.part  = bits(ws.slice(part_off, uint64_t(P) * lat * 4u), P * lat);
        return o;
    };
    auto same = [](const Ncw6MoeOut& a, const Ncw6MoeOut& b) {
        return a.y == b.y && a.inter == b.inter && a.part == b.part;
    };

    const Ncw6MoeOut r4 = run(0, ws4), r6 = run(1, ws6), r6b = run(1, ws6);
    uint64_t         dy_n = 0, di_n = 0, dp_n = 0, nonfinite = 0;
    for (size_t i = 0; i < n; ++i) dy_n += r4.y[i] != r6.y[i];
    for (size_t i = 0; i < P * I; ++i) di_n += r4.inter[i] != r6.inter[i];
    for (size_t i = 0; i < P * lat; ++i) dp_n += r4.part[i] != r6.part[i];
    for (const uint16_t h : r6.y) nonfinite += !std::isfinite(bf2f(h));
    std::printf("  w6 moe T=%u lat=%u I=%u%s: W6 vs W4 words differing: y %llu, inter %llu, part %llu\n", T, lat, I,
                hdr ? " (HDR)" : "", (unsigned long long)dy_n, (unsigned long long)di_n, (unsigned long long)dp_n);
    CHECK(dy_n == 0u && di_n == 0u && dp_n == 0u, "w6 moe T=%u lat=%u I=%u: not bit-identical to W4", T, lat, I);
    CHECK(same(r6, r6b), "w6 moe T=%u lat=%u I=%u: two W6 launches differ", T, lat, I);
    CHECK(nonfinite == 0u, "w6 moe T=%u lat=%u I=%u: %llu non-finite outputs", T, lat, I,
          (unsigned long long)nonfinite);

    if (emu_step != 0u) {
        const std::vector<float> W1 = mxfp4_dequant(w1b.data(), w1s.data(), E * I, lat);
        const std::vector<float> W2 = mxfp4_dequant(w2b.data(), w2s.data(), E * lat, I);
        std::vector<float>       gi(P * I), gp(P * lat);
        std::memcpy(gi.data(), r6.inter.data(), P * I * 4u);
        std::memcpy(gp.data(), r6.part.data(), P * lat * 4u);
        const Ncw4Emu em = ncw4_emulate(z, T, ids, wts, k, W1, W2, E, I, lat, double(clamp), emu_step, gi, gp);
        const double  s1 = ncw4_ratio(em.s1_num, em.s1_den), s2 = ncw4_ratio(em.s2_num, em.s2_den);
        std::printf("  w6 moe T=%u vs FP8-emulated ref: S1 inter %.3e, S2 part %.3e\n", T, s1, s2);
        CHECK(s1 <= 1e-5, "w6 moe T=%u stage 1 vs FP8-emulated rel_l2 %.3e > 1e-5", T, s1);
        CHECK(s2 <= 1e-5, "w6 moe T=%u stage 2 vs FP8-emulated rel_l2 %.3e > 1e-5", T, s2);
    }

    // HipGraph: capture with W6, replay, then change activations AND routing in place (bucketing runs on the device).
    nc_set_moe_fp8_w6_override_for_test(1);
    std::unique_ptr<HipGraphExec> exec;
    ST(g.st().begin_capture());
    const Status launched = launch(ws6);
    const Status ended    = g.st().end_capture(&exec);
    ST(launched);
    ST(ended);
    CHECK(exec != nullptr && exec->valid(), "w6 moe: graph capture produced no graph");
    if (exec != nullptr && exec->valid()) {
        ST(g.st().memset_async(dy, 0u, n * 2u));
        ST(g.st().launch_graph(*exec));
        CHECK(ncw6_dn_u16(g, dy, n) == r6.y, "w6 moe T=%u: graph replay differs from eager", T);
        std::vector<int32_t> ids2;
        route(ids2);
        (void)g.st().upload_sync(ids2.data(), did, ids2.size() * 4u);
        const DeviceView dz2 = up_bf(g, ncw6_rows(rng, T, lat, 1.0));
        ST(g.st().copy_d2d_async(dz2, dz, n * 2u));
        ST(g.st().launch_graph(*exec));
        const std::vector<uint16_t> replay2 = ncw6_dn_u16(g, dy, n);
        CHECK(replay2 == run(1, ws6).y, "w6 moe T=%u: graph replay on new routing differs from eager", T);
        CHECK(replay2 == run(0, ws4).y, "w6 moe T=%u: W6 != W4 on the second input set", T);
    }
    nc_set_moe_fp8_w6_override_for_test(-1);
}

void test_nc_w6_prefill_wmma(Gpu& g) {
    ncw6_trunk(g);

    Rng rng(0x4E4357364Dull);
    nc_set_moe_fp8_w6_override_for_test(0);
    CHECK(!nc_moe_fp8_w6_enabled(), "w6 moe: override 0 must disable");
    nc_set_moe_fp8_w6_override_for_test(1);
    CHECK(nc_moe_fp8_w6_enabled(), "w6 moe: override 1 must enable");
    nc_set_moe_fp8_w6_override_for_test(-1);

    struct Case {
        uint32_t T, lat, I;
        bool     hdr;
        uint32_t emu_step;
    };
    static constexpr Case kCases[] = {
        {6u, 768u, 2048u, false, 1u},     // every tile <= 16 rows: the second M-subtile is skipped
        {64u, 768u, 2048u, false, 1u},    // production geometry
        {256u, 768u, 2048u, true, 8u},    // high dynamic range
        {2048u, 768u, 2048u, true, 0u},   // full prefill chunk (bitwise vs W4 only: host reference too slow)
        {64u, 384u, 512u, false, 1u},     // stage 2 width 384: W4 fallback for stage 2 only
        {64u, 512u, 384u, false, 1u},     // stage 1 width 384: W4 fallback for stage 1 only
    };
    for (const Case& c : kCases) {
        ncw6_moe_case(g, rng, c.T, c.lat, c.I, c.hdr, c.emu_step);
        (void)g.st().synchronize();
        g.keep.clear();
    }
}

} // namespace
