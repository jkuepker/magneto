// models/nemochonk/tests/test_nc_w5_trunk_fp8.inc — [NC-W5] native FP8-WMMA trunk prefill GEMM
// (`launch_nc_trunk_fp8_wmma`, nemochonk_trunk_wmma.hip).
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp (2 lines):
//     #include "test_nc_w5_trunk_fp8.inc"   // FILE scope, after the closing `} // namespace` (next to
//                                           // test_nc_w4_gemv_p2p.inc): includes its header, then reopens the anonymous
//                                           // namespace, reusing Gpu, Rng, rb, randn_bf, up_* / dn_* / galloc, CHECK, ST
//     {"nc_w5_trunk_fp8", [&] { test_nc_w5_trunk_fp8(g0); }},   // in `cases[]`
//
// `GpuCtx` is an alias of the harness `Gpu` struct.
//
// References are built from the DEVICE's own quantized bytes / scales (launch_nc_fp8_quantize_rows, downloaded), so no
// host re-quantization midpoint flips enter the kernel gate:
//   R8  = bf16((FP32 sum, k ascending, of dec(xq) * dec(wq)) * x_scale * w_scale)     (exact FP8xFP8)
//   R16 = bf16(FP64 sum of the original BF16 x * BF16 w)                              (BF16)
// Gates:
//   * kernel vs R8: rel_l2 < 1e-3 (the kernel gate);
//   * kernel vs R16: rel_l2 <= 1.1 x format_error + 2e-3 and <= 6e-2, format_error = rel_l2(R8, R16). The literal
//     "< 1e-2 vs BF16" figure is PRINTED, not gated: E4M3FN keeps 3 mantissa bits (~2.6 % rms per operand), so for
//     general dense data R8 itself differs from R16 by ~3-4e-2 and no correct FP8 x FP8 kernel can reach 1e-2;
//   * 3 launches bit-identical (raw uint16), nothing written past [M, N], no non-finite outputs;
//   * zero rows / zero scales give exactly 0;
//   * HipGraph capture + replay bit-identical to eager (also after the inputs change in place).

#include "nemochonk_trunk_wmma.hpp"

namespace {

using GpuCtx = Gpu;

constexpr size_t   kNcw5Guard     = 4096u;
constexpr uint16_t kNcw5GuardWord = 0xA5A5u;

float ncw5_e4m3_dec(uint8_t b) {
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

std::vector<uint8_t> ncw5_dn_u8(GpuCtx& g, const DeviceView& v, size_t n) {
    std::vector<uint8_t> o(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n), o.data(), n);
    return o;
}
std::vector<uint16_t> ncw5_dn_u16(GpuCtx& g, const DeviceView& v, size_t n) {
    std::vector<uint16_t> o(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n * 2u), o.data(), n * 2u);
    return o;
}

struct Ncw5Case {
    uint32_t             M = 0, K = 0, N = 0;
    std::vector<float>   x, w;          // original BF16 values
    DeviceView           dxq, dxs, dwq, dws, dout;
    std::vector<uint8_t> xq, wq;        // host copies of the device bytes
    std::vector<float>   xs, ws;        // host copies of the device scales
};

// Gaussian rows with per-row magnitudes 2^[-3, 3] (a swapped / shifted row or column scale cannot hide).
std::vector<float> ncw5_rows(Rng& rng, uint32_t rows, uint32_t cols, double sd) {
    std::vector<float> v(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const double s = sd * std::ldexp(1.0, int((r * 5u) % 7u) - 3);
        for (uint32_t c = 0; c < cols; ++c) v[size_t(r) * cols + c] = float(rb(s * rng.normal()));
    }
    return v;
}

// Uploads x / w, quantizes both on the device and reads bytes + scales back. `out` = M x N BF16 + a guard band.
void ncw5_setup(GpuCtx& g, Ncw5Case& c) {
    const size_t     MK = size_t(c.M) * c.K, NK = size_t(c.N) * c.K, MN = size_t(c.M) * c.N;
    const DeviceView dx = up_bf(g, c.x), dw = up_bf(g, c.w);
    c.dxq  = galloc(g, MK);
    c.dxs  = galloc(g, size_t(c.M) * 4u);
    c.dwq  = galloc(g, NK);
    c.dws  = galloc(g, size_t(c.N) * 4u);
    c.dout = galloc(g, (MN + kNcw5Guard) * 2u);
    ST(launch_nc_fp8_quantize_rows(g.st(), dx, c.dxq, c.dxs, c.M, c.K));
    ST(launch_nc_fp8_quantize_rows(g.st(), dw, c.dwq, c.dws, c.N, c.K));
    c.xq = ncw5_dn_u8(g, c.dxq, MK);
    c.wq = ncw5_dn_u8(g, c.dwq, NK);
    c.xs = dn_f32(g, c.dxs, c.M);
    c.ws = dn_f32(g, c.dws, c.N);
}

// Poisons out + guard, launches once, returns the raw M x N BF16 words; checks that nothing past [M, N] was written.
std::vector<uint16_t> ncw5_run(GpuCtx& g, const Ncw5Case& c) {
    const size_t MN = size_t(c.M) * c.N;
    (void)g.st().memset_async(c.dout, 0xA5u, (MN + kNcw5Guard) * 2u);
    const Status s = launch_nc_trunk_fp8_wmma(g.st(), c.dxq, c.dxs, c.dwq, c.dws, c.dout, c.M, c.N, c.K);
    CHECK(s.ok(), "trunk fp8 M=%u K=%u N=%u: launch failed: %s", c.M, c.K, c.N, s.message.c_str());
    std::vector<uint16_t> y     = ncw5_dn_u16(g, c.dout, MN + kNcw5Guard);
    uint64_t              dirty = 0;
    for (size_t i = MN; i < y.size(); ++i) dirty += y[i] != kNcw5GuardWord;
    CHECK(dirty == 0u, "trunk fp8 M=%u K=%u N=%u: %llu words written past [M, N]", c.M, c.K, c.N,
          (unsigned long long)dirty);
    y.resize(MN);
    return y;
}

uint64_t ncw5_nonfinite(const std::vector<uint16_t>& y) {
    uint64_t n = 0;
    for (const uint16_t h : y) n += (h & 0x7F80u) == 0x7F80u;
    return n;
}

// Rows compared against the host references: all of them when cheap, else the block / subtile boundaries + the tail.
std::vector<uint32_t> ncw5_check_rows(uint32_t M, uint32_t K, uint32_t N) {
    std::vector<uint32_t> r;
    if (uint64_t(M) * K * N <= 200000000ull) {
        for (uint32_t m = 0; m < M; ++m) r.push_back(m);
        return r;
    }
    const uint32_t last = (M - 1u) / 64u * 64u;
    for (const uint32_t m : {0u, 1u, 15u, 16u, 31u, 32u, 47u, 48u, 63u, 64u, M / 2u, last, M - 2u, M - 1u}) {
        if (m < M && std::find(r.begin(), r.end(), m) == r.end()) r.push_back(m);
    }
    return r;
}

void ncw5_accuracy(GpuCtx& g, Rng& rng, uint32_t M, uint32_t K, uint32_t N) {
    Ncw5Case c;
    c.M = M;
    c.K = K;
    c.N = N;
    c.x = ncw5_rows(rng, M, K, 1.0);
    c.w = ncw5_rows(rng, N, K, 1.0 / std::sqrt(double(K)));
    ncw5_setup(g, c);
    if (c.xq.empty()) return;  // setup already reported the failure

    const std::vector<uint16_t> y = ncw5_run(g, c);
    for (int rep = 0; rep < 2; ++rep) {
        const std::vector<uint16_t> y2 = ncw5_run(g, c);
        CHECK(y2 == y, "trunk fp8 M=%u K=%u N=%u: repeated launch %d is not bit-identical", M, K, N, rep + 1);
    }
    CHECK(ncw5_nonfinite(y) == 0u, "trunk fp8 M=%u K=%u N=%u: %llu non-finite outputs", M, K, N,
          (unsigned long long)ncw5_nonfinite(y));

    float dec[256];
    for (uint32_t b = 0; b < 256u; ++b) dec[b] = ncw5_e4m3_dec(uint8_t(b));
    double             n8 = 0.0, d8 = 0.0, n16 = 0.0, d16 = 0.0, nf = 0.0;
    std::vector<float> a(K);
    for (const uint32_t m : ncw5_check_rows(M, K, N)) {
        for (uint32_t k = 0; k < K; ++k) a[k] = dec[c.xq[size_t(m) * K + k]];
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t* wq  = &c.wq[size_t(n) * K];
            const float*   xr  = &c.x[size_t(m) * K];
            const float*   wr  = &c.w[size_t(n) * K];
            float          s8  = 0.0f;
            double         s16 = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                s8 += a[k] * dec[wq[k]];
                s16 += double(xr[k]) * double(wr[k]);
            }
            const double r8  = double(bf2f(f2bf((s8 * c.xs[m]) * c.ws[n])));
            const double r16 = rb(s16);
            const double got = double(bf2f(y[size_t(m) * N + n]));
            n8 += (got - r8) * (got - r8);
            d8 += r8 * r8;
            n16 += (got - r16) * (got - r16);
            d16 += r16 * r16;
            nf += (r8 - r16) * (r8 - r16);
        }
    }
    CHECK(d8 > 0.0 && d16 > 0.0, "trunk fp8 M=%u K=%u N=%u: degenerate reference", M, K, N);
    const double e8 = std::sqrt(n8 / d8), e16 = std::sqrt(n16 / d16), fmt = std::sqrt(nf / d16);
    std::printf("  trunk fp8 M=%-4u K=%-4u N=%-4u: vs FP8xFP8 %.3e | vs BF16 %.3e (FP8 format error %.3e; "
                "< 1e-2: %s)\n",
                M, K, N, e8, e16, fmt, e16 < 1e-2 ? "yes" : "no");
    CHECK(e8 < 1e-3, "trunk fp8 M=%u K=%u N=%u vs exact FP8xFP8: rel_l2 %.3e >= 1e-3", M, K, N, e8);
    CHECK(e16 <= 1.1 * fmt + 2e-3, "trunk fp8 M=%u K=%u N=%u vs BF16: rel_l2 %.3e > 1.1 x format error %.3e + 2e-3",
          M, K, N, e16, fmt);
    CHECK(e16 <= 6e-2, "trunk fp8 M=%u K=%u N=%u vs BF16: rel_l2 %.3e > 6e-2", M, K, N, e16);
}

// Zero x / w rows (quantizer scale 0) and x_scale / w_scale forced to 0 over non-zero bytes: exactly 0.
void ncw5_zero_cases(GpuCtx& g, Rng& rng) {
    const uint32_t M = 70, K = 768, N = 272;
    const uint32_t zx_row = 3, zx_scale = 67, zw_row = 5, zw_scale = 263;
    Ncw5Case       c;
    c.M = M;
    c.K = K;
    c.N = N;
    c.x = ncw5_rows(rng, M, K, 1.0);
    c.w = ncw5_rows(rng, N, K, 1.0 / std::sqrt(double(K)));
    std::fill_n(c.x.begin() + std::ptrdiff_t(size_t(zx_row) * K), K, 0.0f);
    std::fill_n(c.w.begin() + std::ptrdiff_t(size_t(zw_row) * K), K, 0.0f);
    ncw5_setup(g, c);
    if (c.xq.empty()) return;
    CHECK(c.xs[zx_row] == 0.0f && c.ws[zw_row] == 0.0f, "trunk fp8: quantizer scale of a zero row is not 0");
    c.xs[zx_scale] = 0.0f;
    c.ws[zw_scale] = 0.0f;
    c.dxs          = up_f32(g, c.xs);
    c.dws          = up_f32(g, c.ws);

    const std::vector<uint16_t> y = ncw5_run(g, c);
    CHECK(ncw5_nonfinite(y) == 0u, "trunk fp8 zero cases: non-finite outputs");
    uint64_t bad = 0, live = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const bool nonzero = (y[size_t(m) * N + n] & 0x7FFFu) != 0u;
            if (m == zx_row || m == zx_scale || n == zw_row || n == zw_scale) {
                bad += nonzero;
            } else {
                live += nonzero;
            }
        }
    }
    CHECK(bad == 0u, "trunk fp8 zero cases: %llu non-zero outputs on zero rows / zero scales", (unsigned long long)bad);
    CHECK(live > uint64_t(M) * N / 2u, "trunk fp8 zero cases: the other outputs are (mostly) zero too");
}

void ncw5_graph(GpuCtx& g, Rng& rng) {
    Ncw5Case c;
    c.M = 129;
    c.K = 2048;
    c.N = 768;
    c.x = ncw5_rows(rng, c.M, c.K, 1.0);
    c.w = ncw5_rows(rng, c.N, c.K, 1.0 / std::sqrt(double(c.K)));
    ncw5_setup(g, c);
    if (c.xq.empty()) return;
    const size_t                MN    = size_t(c.M) * c.N;
    const std::vector<uint16_t> eager = ncw5_run(g, c);

    std::unique_ptr<HipGraphExec> exec;
    ST(g.st().begin_capture());
    const Status launched = launch_nc_trunk_fp8_wmma(g.st(), c.dxq, c.dxs, c.dwq, c.dws, c.dout, c.M, c.N, c.K);
    const Status ended    = g.st().end_capture(&exec);  // always end the capture, even after a failed launch
    ST(launched);
    ST(ended);
    CHECK(exec != nullptr && exec->valid() && exec->node_count() >= 1u, "trunk fp8: graph capture produced no graph");
    if (exec == nullptr || !exec->valid()) return;

    for (int rep = 0; rep < 2; ++rep) {
        ST(g.st().memset_async(c.dout, 0u, MN * 2u));
        ST(g.st().launch_graph(*exec));
        CHECK(ncw5_dn_u16(g, c.dout, MN) == eager, "trunk fp8: graph replay %d differs from eager", rep);
    }
    // Same graph, new activations in the captured buffers: the replay must follow the data.
    const DeviceView dx2 = up_bf(g, ncw5_rows(rng, c.M, c.K, 1.0));
    ST(launch_nc_fp8_quantize_rows(g.st(), dx2, c.dxq, c.dxs, c.M, c.K));
    ST(g.st().launch_graph(*exec));
    const std::vector<uint16_t> replay2 = ncw5_dn_u16(g, c.dout, MN);
    const std::vector<uint16_t> eager2  = ncw5_run(g, c);
    CHECK(replay2 == eager2, "trunk fp8: graph replay on new inputs differs from eager");
    CHECK(eager2 != eager, "trunk fp8: new inputs did not change the output");
}

void ncw5_api(GpuCtx& g) {
    const DeviceView v = galloc(g, 1u << 16);
    const auto       rc = [&](uint32_t M, uint32_t N, uint32_t K) {
        return launch_nc_trunk_fp8_wmma(g.st(), v, v, v, v, v, M, N, K);
    };
    CHECK(rc(0u, 16u, 32u).ok() && rc(1u, 0u, 32u).ok(), "trunk fp8: zero-size work must be Ok");
    CHECK(!rc(1u, 8u, 32u).ok(), "trunk fp8: N %% 16 != 0 accepted");
    CHECK(!rc(1u, 16u, 48u).ok(), "trunk fp8: K %% 32 != 0 accepted");
    CHECK(!rc(4096u, 16u, 32u).ok(), "trunk fp8: undersized views accepted");

    nc_set_trunk_fp8_w5_override_for_test(0);
    CHECK(!nc_trunk_fp8_w5_enabled(), "trunk fp8: override 0 must disable");
    nc_set_trunk_fp8_w5_override_for_test(1);
    CHECK(nc_trunk_fp8_w5_enabled(), "trunk fp8: override 1 must enable");
    nc_set_trunk_fp8_w5_override_for_test(-1);
}

void test_nc_w5_trunk_fp8(GpuCtx& g) {
    Rng rng(0x4E435735ull);
    ncw5_api(g);

    // {M, K, N}: covering set over M {17, 65, 129, 512, 2048} x K {768 .. 6144} x N {256 .. 6144}, then the boundary
    // shapes (M = 1 / 63 / 64 / 200, K % 64 == 32, N % 128 != 0). M = 2048 x N = 6144 is exactly 6 * 2048 waves before
    // the launcher pads the grid.
    static constexpr uint32_t kShapes[][3] = {
        {17u, 768u, 256u},     {17u, 6144u, 6144u},  {65u, 2048u, 768u},    {65u, 3072u, 2304u},
        {129u, 768u, 3072u},   {129u, 1536u, 1536u}, {512u, 3072u, 2048u},  {512u, 6144u, 256u},
        {512u, 1536u, 4608u},  {2048u, 768u, 6144u}, {2048u, 2048u, 2048u}, {2048u, 6144u, 768u},
        {1u, 32u, 16u},        {63u, 800u, 144u},    {64u, 96u, 128u},      {200u, 2080u, 272u},
    };
    for (const auto& s : kShapes) {
        ncw5_accuracy(g, rng, s[0], s[1], s[2]);
        (void)g.st().synchronize();
        g.keep.clear();
    }
    ncw5_zero_cases(g, rng);
    (void)g.st().synchronize();
    g.keep.clear();
    ncw5_graph(g, rng);
    (void)g.st().synchronize();
}

} // namespace
