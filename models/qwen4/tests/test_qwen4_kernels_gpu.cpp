// models/qwen4/tests/test_qwen4_kernels_gpu.cpp — G0-Q GPU unit tests for the reference-grade gfx1201 Qwen4
// kernels declared in `models/qwen4/kernels/qwen4_kernels.hpp`. CTest labels: `gpu;model;qwen4`.
//
// PURE C++20 host test (zero HIP headers): all device interaction goes through the frozen `magneto` HAL
// (`HipDevice`, `PinnedPool`, `DeviceBuffer`, `HipStream::upload_async/download_async/synchronize`).
// Every kernel is checked against an independent FP64 (or FP32-semantics) CPU reference written here.
//
// Skips cleanly (exit 0) ONLY when no GPU device can be opened; otherwise returns non-zero on any failure.
//
// Coverage (see each `test_*` function):
//   1. RMSNorm: zero-centered `(1 + w)` vs one-centered gated `(w * sigmoid(z))`, groups 128/256/2048/8192.
//   2. mHC: hc_enter / hc_read (inj = 2*sigmoid, mean_s) / hc_write / hc_mixer, rows_exact 1 vs 4 rows.
//   3. PLE: exact OCP E4M3FN decode (all 256 codes), signed-sqrt gate, dilated conv (K=4, d=3, 9-row state)
//      over prefill + multi-step decode + multi-token chunk.
//   4. GDN: conv/qk/beta/g (prefill + decode + chunk, state layout), recurrent step vs FP64 over 96 steps,
//      rows_exact (R=1 vs R=4, spec-verify and batched forms), chunk-64 prefill vs recurrent (T=64/65/73/128).
//   5. GQA + QSA: split_q_gate_rope (partial NeoX RoPE), QSA exact-dense (L=16, 70), L>2051 top-512 group
//      selection (random + all-tie, lowest-index tie break), paged attention with explicit lists.
//   6. MoE: top-k softmax (ties -> lowest id), FP8 128x128 routed experts (T=1/4/32, rows_exact),
//      shared-expert combine.
//
// Interpretation notes (from the header contract):
//   * `q_layernorm` / `k_layernorm` of the QSA indexer are modelled as zero-centered RMSNorm (group 128).
//   * QSA L > 2051: complete groups ranked by (score desc, group asc); the current token's group is forced
//     when complete (counts toward the 512), the incomplete tail [4*n_c, p] is always appended.
//   * Selection is verified strictly against the KERNEL's own score rows (exact rank rule incl. tie break),
//     and the score rows themselves are verified against the CPU reference with tolerance.

#include "../kernels/qwen4_kernels.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace magneto;
using namespace magneto::qwen4;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (!(cond)) {                                                                       \
            ++g_failures;                                                                    \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                                    \
    } while (0)

#define CHECK_OK(expr)                                                                       \
    do {                                                                                     \
        ++g_checks;                                                                          \
        const ::magneto::Status _st = (expr);                                                \
        if (!_st.ok()) {                                                                     \
            ++g_failures;                                                                    \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s -> %s\n", __FILE__, __LINE__,    \
                         #expr, _st.message.c_str());                                        \
        }                                                                                    \
    } while (0)

// ============================================================================
// GPU harness
// ============================================================================
struct Gpu {
    std::unique_ptr<HipDevice> dev;
    std::unique_ptr<PinnedPool> pool;
    HipStream* st = nullptr;
    PinnedBuffer stage;
};
Gpu gpu;

constexpr uint64_t kPinnedCap = 64ULL << 20;
constexpr uint64_t kChunk     = 16ULL << 20;

bool gpu_ok(const Status& s, const char* what) {
    ++g_checks;
    if (!s.ok()) {
        ++g_failures;
        std::fprintf(stderr, "GPU op failed: %s: %s\n", what, s.message.c_str());
        return false;
    }
    return true;
}

void sync() { CHECK_OK(gpu.st->synchronize()); }

DeviceBuffer dalloc(uint64_t bytes, bool zero = true) {
    DeviceBuffer b;
    if (bytes == 0) bytes = 256;
    if (!gpu_ok(gpu.dev->alloc_device(bytes, &b), "alloc_device")) return b;
    if (zero) gpu_ok(gpu.st->memset_async(b.view(), 0, bytes), "memset_async");
    return b;
}

void upload_bytes(const DeviceView& dst, const void* src, uint64_t bytes) {
    const auto* p = static_cast<const uint8_t*>(src);
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - off, kChunk);
        const PinnedView pv = gpu.stage.view(0, n);
        std::memcpy(pv.host_ptr, p + off, n);
        if (!gpu_ok(gpu.st->upload_async(pv, dst.slice(off, n), n), "upload_async")) return;
        if (!gpu_ok(gpu.st->synchronize(), "synchronize(upload)")) return;
        off += n;
    }
}

void download_bytes(const DeviceView& src, void* dst, uint64_t bytes) {
    auto* p = static_cast<uint8_t*>(dst);
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - off, kChunk);
        const PinnedView pv = gpu.stage.view(0, n);
        if (!gpu_ok(gpu.st->download_async(src.slice(off, n), pv, n), "download_async")) return;
        if (!gpu_ok(gpu.st->synchronize(), "synchronize(download)")) return;
        std::memcpy(p + off, pv.host_ptr, n);
        off += n;
    }
}

template <class T>
DeviceBuffer dup(const std::vector<T>& v) {
    DeviceBuffer b = dalloc(v.size() * sizeof(T), false);
    if (b.valid() && !v.empty()) upload_bytes(b.view(), v.data(), v.size() * sizeof(T));
    return b;
}

template <class T>
std::vector<T> dl(const DeviceView& v, size_t n) {
    std::vector<T> out(n);
    if (n != 0) download_bytes(v, out.data(), n * sizeof(T));
    return out;
}

// ============================================================================
// Numerics helpers
// ============================================================================
uint16_t f2b(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    const uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + r) >> 16);
}
float b2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double rb(double x) { return static_cast<double>(b2f(f2b(static_cast<float>(x)))); }
bool bf_isnan(uint16_t b) { return (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0; }
int32_t ord16(uint16_t b) { return (b & 0x8000u) ? -static_cast<int32_t>(b & 0x7FFFu) : static_cast<int32_t>(b); }
int ulp_dist(uint16_t a, uint16_t b) { return std::abs(ord16(a) - ord16(b)); }

double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigm(x); }

// OCP E4M3FN (bias 7, no inf, S.1111.111 = NaN, subnormals for E == 0).
double fp8_dec(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
    const double v = (e == 0) ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -v : v;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
    uint64_t u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double uni() { return static_cast<double>(u64() >> 11) * (1.0 / 9007199254740992.0); }
    double sym(double a) { return (uni() * 2.0 - 1.0) * a; }
    double gauss() {
        double u1 = uni();
        if (u1 < 1e-300) u1 = 1e-300;
        const double u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>(u64() >> 33) % n; }
};

std::vector<uint16_t> rand_bf16(Rng& r, size_t n, double scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2b(static_cast<float>(r.gauss() * scale));
    return v;
}
std::vector<uint16_t> uni_bf16(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2b(static_cast<float>(lo + (hi - lo) * r.uni()));
    return v;
}
std::vector<double> dec(const std::vector<uint16_t>& v) {
    std::vector<double> d(v.size());
    for (size_t i = 0; i < v.size(); ++i) d[i] = static_cast<double>(b2f(v[i]));
    return d;
}

template <class A, class B>
double rel_l2(const A* a, const B* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(a[i]), y = static_cast<double>(b[i]);
        num += (x - y) * (x - y);
        den += y * y;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// Comparison accumulator: counts mismatches, prints the first few, reports one CHECK on finish().
struct Acc {
    std::string name;
    size_t n = 0, bad = 0;
    double max_err = 0;
    explicit Acc(std::string nm) : name(std::move(nm)) {}

    void ok(bool good, size_t idx, double got, double ref) {
        ++n;
        const double e = std::fabs(got - ref);
        if (std::isfinite(e) && e > max_err) max_err = e;
        if (!good) {
            if (bad < 4)
                std::fprintf(stderr, "  MISMATCH [%s] idx=%zu got=%.9g ref=%.9g\n", name.c_str(), idx, got, ref);
            ++bad;
        }
    }
    // BF16 output vs a double reference: within `ulp` BF16 ulps (of the rounded reference) OR |err| <= atol.
    void bf(uint16_t got, double ref, size_t idx, double atol = 2e-3, int ulp = 1) {
        const double g  = static_cast<double>(b2f(got));
        const bool good = !bf_isnan(got) && std::isfinite(ref) &&
                          (ulp_dist(got, f2b(static_cast<float>(ref))) <= ulp || std::fabs(g - ref) <= atol);
        ok(good, idx, g, ref);
    }
    void f32(float got, double ref, size_t idx, double rtol, double atol) {
        const bool good = std::isfinite(got) && std::fabs(static_cast<double>(got) - ref) <= atol + rtol * std::fabs(ref);
        ok(good, idx, static_cast<double>(got), ref);
    }
    void finish() {
        ++g_checks;
        if (bad != 0) {
            ++g_failures;
            std::fprintf(stderr, "FAIL [%s]: %zu/%zu mismatches (max_err %.3g)\n", name.c_str(), bad, n, max_err);
        } else {
            std::printf("  ok   %-52s n=%zu max_err=%.3g\n", name.c_str(), n, max_err);
        }
    }
};

void check_bits(const char* name, const void* a, const void* b, size_t bytes) {
    ++g_checks;
    if (std::memcmp(a, b, bytes) != 0) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [%s]: bitwise mismatch over %zu bytes\n", name, bytes);
    } else {
        std::printf("  ok   %-52s bit-identical (%zu bytes)\n", name, bytes);
    }
}

// Zero-centered RMSNorm reference (no output rounding): y = x * rsqrt(mean(x^2) + eps) * (1 + w).
void rms0c(const double* x, const double* w, size_t n, double* y) {
    double ss = 0;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const double r = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(kQ4RmsEps));
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * r * (1.0 + w[i]);
}

// NeoX rotate_half RoPE on dims [0, rot) (pairs (i, i + rot/2)).
void rope_ref(double* x, double pos, uint32_t rot, double theta) {
    const uint32_t half = rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const double inv = std::pow(theta, -2.0 * i / rot);
        const double a = pos * inv, c = std::cos(a), s = std::sin(a);
        const double x0 = x[i], x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

// ----------------------------------------------------------------------------
// Ragged batch descriptor upload
// ----------------------------------------------------------------------------
struct BatchDev {
    Q4Batch b;
    DeviceBuffer cu, sin, sout, pos, slot;
};
std::vector<int32_t> iota_i(size_t n) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}
BatchDev make_batch(const std::vector<int32_t>& cu, const std::vector<int32_t>& sin,
                    const std::vector<int32_t>& sout, const std::vector<int32_t>& pos,
                    const std::vector<int32_t>& slot) {
    BatchDev d;
    d.cu   = dup(cu);
    d.sin  = dup(sin);
    d.sout = dup(sout);
    d.pos  = dup(pos);
    d.slot = dup(slot);
    d.b.num_tokens    = static_cast<uint32_t>(cu.back());
    d.b.num_seqs      = static_cast<uint32_t>(cu.size() - 1);
    d.b.cu_seqlens    = d.cu.view();
    d.b.seq_state_in  = d.sin.view();
    d.b.tok_state_out = d.sout.view();
    d.b.tok_pos       = d.pos.view();
    d.b.tok_slot      = d.slot.view();
    return d;
}
// One sequence of T tokens at positions 0..T-1, slot 0; state record `in` (-1 = none), last token writes `out`.
BatchDev one_seq_batch(int32_t T, int32_t in, int32_t out) {
    std::vector<int32_t> so(static_cast<size_t>(T), -1);
    so.back() = out;
    return make_batch({0, T}, {in}, so, iota_i(static_cast<size_t>(T)), std::vector<int32_t>(static_cast<size_t>(T), 0));
}

// ============================================================================
// 1. RMSNorm (both centerings)
// ============================================================================
void test_rmsnorm() {
    std::printf("[1] RMSNorm: zero-centered (1+w) vs gated (w*sigmoid(z))\n");
    Rng r(101);
    const uint32_t sizes[] = {128, 256, 2048, 8192};
    const uint32_t G       = 3;
    for (const uint32_t gs : sizes) {
        const size_t n = static_cast<size_t>(G) * gs;
        auto x = rand_bf16(r, n, 1.5);
        auto z = rand_bf16(r, n, 2.0);
        auto w = uni_bf16(r, gs, -0.7, 1.7); // non-trivial: w != 0 and w != 1 almost surely
        auto dx = dup(x), dz = dup(z), dw = dup(w);
        auto y0 = dalloc(n * 2), y1 = dalloc(n * 2), y2 = dalloc(n * 4);
        CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx.view(), dw.view(), y0.view(), G, gs));
        CHECK_OK(launch_gated_rmsnorm_bf16(*gpu.st, dx.view(), dz.view(), dw.view(), y1.view(), G, gs));
        CHECK_OK(launch_zero_centered_rmsnorm_f32(*gpu.st, dx.view(), dw.view(), y2.view(), G, gs));
        sync();
        const auto h0 = dl<uint16_t>(y0.view(), n), h1 = dl<uint16_t>(y1.view(), n);
        const auto h2 = dl<float>(y2.view(), n);
        const auto xd = dec(x), zd = dec(z), wd = dec(w);

        Acc a0("zero-centered bf16 gs=" + std::to_string(gs)), a1("gated bf16 gs=" + std::to_string(gs));
        Acc a2("zero-centered f32  gs=" + std::to_string(gs));
        std::vector<double> y(gs);
        for (uint32_t g = 0; g < G; ++g) {
            const size_t o = static_cast<size_t>(g) * gs;
            rms0c(&xd[o], wd.data(), gs, y.data());
            for (uint32_t i = 0; i < gs; ++i) {
                a0.bf(h0[o + i], y[i], o + i, 1e-2);
                a2.f32(h2[o + i], y[i], o + i, 2e-5, 1e-6);
            }
            // gated: (x * rsqrt(mean + eps) * w) * sigmoid(z)
            double ss = 0;
            for (uint32_t i = 0; i < gs; ++i) ss += xd[o + i] * xd[o + i];
            const double rs = 1.0 / std::sqrt(ss / gs + static_cast<double>(kQ4RmsEps));
            for (uint32_t i = 0; i < gs; ++i)
                a1.bf(h1[o + i], xd[o + i] * rs * wd[i] * sigm(zd[o + i]), o + i, 1e-2);
        }
        a0.finish();
        a1.finish();
        a2.finish();
    }
    // The two centerings must actually differ for the same inputs (guards against a swapped formula).
    {
        const uint32_t gs = 256;
        auto x = rand_bf16(r, gs, 1.0), z = rand_bf16(r, gs, 0.0001), w = uni_bf16(r, gs, 0.2, 0.4);
        auto dx = dup(x), dz = dup(z), dw = dup(w);
        auto ya = dalloc(gs * 2), yb = dalloc(gs * 2);
        CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx.view(), dw.view(), ya.view(), 1, gs));
        CHECK_OK(launch_gated_rmsnorm_bf16(*gpu.st, dx.view(), dz.view(), dw.view(), yb.view(), 1, gs));
        sync();
        const auto ha = dl<uint16_t>(ya.view(), gs), hb = dl<uint16_t>(yb.view(), gs);
        CHECK(std::memcmp(ha.data(), hb.data(), gs * 2) != 0);
    }
}

// ============================================================================
// 2. mHC
// ============================================================================
void hc_reference(size_t T, const std::vector<uint16_t>& h, const std::vector<double>& nw,
                  const std::vector<float>& wd, const std::vector<float>& wu, const std::vector<float>& wi,
                  std::vector<double>& x_out, std::vector<double>& inj_out) {
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    x_out.assign(T * H, 0.0);
    inj_out.assign(T * HC, 0.0);
    std::vector<double> hn(N), d(LR), a(N), tmp(H);
    for (size_t t = 0; t < T; ++t) {
        for (size_t s = 0; s < HC; ++s) {
            for (size_t i = 0; i < H; ++i) tmp[i] = static_cast<double>(b2f(h[(t * HC + s) * H + i]));
            rms0c(tmp.data(), nw.data() + s * H, H, &hn[s * H]); // per-stream weights [hc * H]
        }
        for (size_t j = 0; j < LR; ++j) {
            double acc = 0;
            for (size_t i = 0; i < N; ++i) acc += static_cast<double>(wd[j * N + i]) * hn[i];
            d[j] = silu(acc / static_cast<double>(HC));
        }
        for (size_t i = 0; i < N; ++i) {
            double acc = 0;
            for (size_t j = 0; j < LR; ++j) acc += static_cast<double>(wu[i * LR + j]) * d[j];
            a[i] = sigm(acc);
        }
        for (size_t i = 0; i < H; ++i) {
            double acc = 0;
            for (size_t s = 0; s < HC; ++s) acc += a[s * H + i] * hn[s * H + i];
            x_out[t * H + i] = acc / static_cast<double>(HC); // mean over streams
        }
        for (size_t s = 0; s < HC; ++s) {
            double acc = 0;
            for (size_t i = 0; i < N; ++i) acc += static_cast<double>(wi[s * N + i]) * hn[i];
            inj_out[t * HC + s] = 2.0 * sigm(acc / static_cast<double>(HC));
        }
    }
}

void test_mhc() {
    std::printf("[2] mHC: enter / read / write / mixer, rows_exact\n");
    Rng r(202);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    // --- hc_enter: exact broadcast ---
    {
        const size_t T = 3;
        auto x = rand_bf16(r, T * H, 1.0);
        auto dx = dup(x);
        auto dh = dalloc(T * N * 2);
        CHECK_OK(launch_hc_enter(*gpu.st, dx.view(), dh.view(), static_cast<uint32_t>(T)));
        sync();
        const auto h = dl<uint16_t>(dh.view(), T * N);
        size_t bad = 0;
        for (size_t t = 0; t < T; ++t)
            for (size_t s = 0; s < HC; ++s)
                for (size_t i = 0; i < H; ++i) bad += (h[(t * HC + s) * H + i] != x[t * H + i]);
        CHECK(bad == 0);
        std::printf("  ok   hc_enter broadcast exact (bad=%zu)\n", bad);
    }

    // --- weights ---
    const auto nw_b = uni_bf16(r, N, -0.5, 1.0); // [hc * H]: distinct weights per stream
    const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto d_nw = dup(nw_b), d_wd = dup(wd_b), d_wu = dup(wu_b), d_wi = dup(wi_b);
    HcWeights hw;
    hw.norm_w = d_nw.view();
    hw.w_down = d_wd.view();
    hw.w_up   = d_wu.view();
    hw.w_inj  = d_wi.view();
    const auto nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);

    const size_t T = 4;
    const auto h = rand_bf16(r, T * N, 1.5);
    auto dh = dup(h);
    auto dx4 = dalloc(T * H * 2), dinj4 = dalloc(T * HC * 4), dxm = dalloc(T * H * 2);
    auto ws4 = dalloc(hc_workspace_bytes(static_cast<uint32_t>(T)));
    CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx4.view(), dinj4.view(), ws4.view(), static_cast<uint32_t>(T)));
    CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dxm.view(), ws4.view(), static_cast<uint32_t>(T)));
    sync();
    const auto x4 = dl<uint16_t>(dx4.view(), T * H), xm = dl<uint16_t>(dxm.view(), T * H);
    const auto inj4 = dl<float>(dinj4.view(), T * HC);

    std::vector<double> xr, injr;
    hc_reference(T, h, nwd, wdf, wuf, wif, xr, injr);
    {
        Acc ax("hc_read x (mean_s a*hn)"), am("hc_mixer x"), ai("hc_read inj = 2*sigmoid(W_inj hn / hc)");
        for (size_t i = 0; i < T * H; ++i) {
            ax.bf(x4[i], xr[i], i, 2e-3);
            am.bf(xm[i], xr[i], i, 2e-3);
        }
        bool in_range = true;
        for (size_t i = 0; i < T * HC; ++i) {
            ai.f32(inj4[i], injr[i], i, 1e-4, 1e-6);
            in_range = in_range && inj4[i] > 0.0f && inj4[i] < 2.0f;
        }
        ax.finish();
        am.finish();
        ai.finish();
        CHECK(in_range);
    }

    // --- rows_exact: each row computed alone (T=1) is bit-identical to the same row in the 4-row launch ---
    {
        auto ws1 = dalloc(hc_workspace_bytes(1));
        for (size_t t = 0; t < T; ++t) {
            auto dh1 = dalloc(N * 2, false);
            upload_bytes(dh1.view(), &h[t * N], N * 2);
            auto dx1 = dalloc(H * 2), dinj1 = dalloc(HC * 4), dxm1 = dalloc(H * 2);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws1.view(), 1));
            sync();
            const auto x1 = dl<uint16_t>(dx1.view(), H), xm1 = dl<uint16_t>(dxm1.view(), H);
            const auto inj1 = dl<float>(dinj1.view(), HC);
            const std::string tag = " row " + std::to_string(t);
            check_bits(("hc_read rows_exact x" + tag).c_str(), x1.data(), &x4[t * H], H * 2);
            check_bits(("hc_read rows_exact inj" + tag).c_str(), inj1.data(), &inj4[t * HC], HC * 4);
            check_bits(("hc_mixer rows_exact x" + tag).c_str(), xm1.data(), &xm[t * H], H * 2);
        }
    }

    // --- hc_write: in-place h += inj * y (BF16 and F32 y) ---
    {
        const size_t Tw = 3;
        const auto h0 = rand_bf16(r, Tw * N, 1.5), yb = rand_bf16(r, Tw * H, 1.0);
        std::vector<float> yf(Tw * H), inj(Tw * HC);
        for (auto& v : yf) v = static_cast<float>(r.gauss());
        for (auto& v : inj) v = static_cast<float>(r.sym(1.5));
        auto dinj = dup(inj), dyb = dup(yb), dyf = dup(yf);
        auto dha = dup(h0), dhb = dup(h0);
        CHECK_OK(launch_hc_write(*gpu.st, dha.view(), dyb.view(), Q4DType::BF16, dinj.view(), static_cast<uint32_t>(Tw)));
        CHECK_OK(launch_hc_write(*gpu.st, dhb.view(), dyf.view(), Q4DType::F32, dinj.view(), static_cast<uint32_t>(Tw)));
        sync();
        const auto ra = dl<uint16_t>(dha.view(), Tw * N), rbv = dl<uint16_t>(dhb.view(), Tw * N);
        Acc a1("hc_write y=BF16"), a2("hc_write y=F32");
        for (size_t t = 0; t < Tw; ++t)
            for (size_t s = 0; s < HC; ++s)
                for (size_t i = 0; i < H; ++i) {
                    const size_t idx = (t * HC + s) * H + i;
                    const double base = static_cast<double>(b2f(h0[idx]));
                    const double w   = static_cast<double>(inj[t * HC + s]);
                    a1.bf(ra[idx], base + w * static_cast<double>(b2f(yb[t * H + i])), idx, 1e-3);
                    a2.bf(rbv[idx], base + w * static_cast<double>(yf[t * H + i]), idx, 1e-3);
                }
        a1.finish();
        a2.finish();
    }
}

// ============================================================================
// 3. PLE
// ============================================================================
void test_ple_fp8() {
    std::printf("[3a] PLE fp8_to_bf16: exact OCP E4M3FN decode (all 256 codes, subnormals, NaN)\n");
    const size_t n = 1003; // odd tail
    std::vector<uint8_t> e(n);
    for (size_t i = 0; i < n; ++i) e[i] = static_cast<uint8_t>((i * 37) & 255); // first 256 cover every code
    auto de = dup(e);
    const float scales[] = {1.0f, 0.75f, 0.0173f, 448.0f, 1.0f / 64.0f};
    for (const float sc : scales) {
        auto dout = dalloc(n * 2);
        CHECK_OK(launch_ple_fp8_to_bf16(*gpu.st, de.view(), dout.view(), n, sc));
        sync();
        const auto o = dl<uint16_t>(dout.view(), n);
        size_t bad = 0, nan_codes = 0, sub = 0;
        for (size_t i = 0; i < n; ++i) {
            const double v = fp8_dec(e[i]);
            if (std::isnan(v)) {
                ++nan_codes;
                if (!bf_isnan(o[i])) {
                    ++bad;
                    if (bad < 4) std::fprintf(stderr, "  fp8 NaN code 0x%02x -> 0x%04x\n", e[i], o[i]);
                }
                continue;
            }
            if (((e[i] >> 3) & 15) == 0 && (e[i] & 7) != 0) ++sub;
            const float p = static_cast<float>(v) * sc;
            const uint16_t want = f2b(p);
            const bool zero_ok = (p == 0.0f) && (b2f(o[i]) == 0.0f);
            if (o[i] != want && !zero_ok) {
                ++bad;
                if (bad < 4)
                    std::fprintf(stderr, "  fp8 code 0x%02x scale %g -> got 0x%04x want 0x%04x\n", e[i], sc, o[i], want);
            }
        }
        CHECK(bad == 0);
        CHECK(nan_codes > 0 && sub > 0);
        std::printf("  ok   fp8_to_bf16 scale=%-8g bad=%zu (nan codes %zu, subnormal codes %zu)\n", sc, bad, nan_codes, sub);
    }
}

void test_ple_gate() {
    std::printf("[3b] PLE gate_gv: signed-sqrt gate\n");
    Rng r(303);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, N = HC * H, T = 3;
    const auto kp = rand_bf16(r, T * N, 1.2), h = rand_bf16(r, T * N, 1.5), v = rand_bf16(r, T * H, 1.0);
    // Real checkpoint layout: norm_key / norm_query are [hc * H]; stream s uses w[s * H + c] (distinct per stream).
    const auto wk = uni_bf16(r, N, -0.5, 0.5), wq = uni_bf16(r, N, -0.5, 0.5);
    auto dkp = dup(kp), dh = dup(h), dv = dup(v), dwk = dup(wk), dwq = dup(wq);
    auto dgv = dalloc(T * N * 2);
    CHECK_OK(launch_ple_gate_gv(*gpu.st, dkp.view(), dh.view(), dv.view(), dwk.view(), dwq.view(), dgv.view(),
                                static_cast<uint32_t>(T)));
    sync();
    const auto gv = dl<uint16_t>(dgv.view(), T * N);
    const auto wkd = dec(wk), wqd = dec(wq);
    Acc a("ple_gate_gv sigmoid(signed_sqrt(g)) * v");
    std::vector<double> xs(H), kk(H), qq(H);
    double min_abs_g = 1e9, max_abs_g = 0;
    for (size_t t = 0; t < T; ++t)
        for (size_t s = 0; s < HC; ++s) {
            for (size_t i = 0; i < H; ++i) xs[i] = static_cast<double>(b2f(kp[t * N + s * H + i]));
            rms0c(xs.data(), &wkd[s * H], H, kk.data());
            for (size_t i = 0; i < H; ++i) xs[i] = static_cast<double>(b2f(h[(t * HC + s) * H + i]));
            rms0c(xs.data(), &wqd[s * H], H, qq.data());
            double g = 0;
            for (size_t i = 0; i < H; ++i) g += rb(kk[i]) * rb(qq[i]);
            g /= std::sqrt(static_cast<double>(H));
            min_abs_g = std::min(min_abs_g, std::fabs(g));
            max_abs_g = std::max(max_abs_g, std::fabs(g));
            const double gs   = (g < 0 ? -1.0 : 1.0) * std::sqrt(std::max(std::fabs(g), 1e-6));
            const double gate = sigm(gs);
            for (size_t i = 0; i < H; ++i)
                a.bf(gv[(t * HC + s) * H + i], gate * static_cast<double>(b2f(v[t * H + i])), (t * HC + s) * H + i, 5e-3);
        }
    a.finish();
    std::printf("       |g| range [%.3g, %.3g]\n", min_abs_g, max_abs_g);
}

void test_ple_conv() {
    std::printf("[3c] PLE dilated conv (K=4, d=3, state 9 rows): prefill + decode + chunk\n");
    Rng r(304);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, C = HC * H;
    const auto nw = uni_bf16(r, C, -0.5, 0.5), cw = uni_bf16(r, C * 4, -0.6, 0.6);
    auto dnw = dup(nw), dcw = dup(cw);
    const auto nwd = dec(nw), cwd = dec(cw);
    const uint64_t stride = static_cast<uint64_t>(kQ4PleConvHistory) * C * 2;
    auto dstate = dalloc(stride);
    const SlotStateView sv{dstate.view(), stride};

    struct Step { int T; bool has_state; };
    std::vector<Step> steps = {{5, false}};
    for (int i = 0; i < 8; ++i) steps.push_back({1, true});
    steps.push_back({4, true});
    for (int i = 0; i < 3; ++i) steps.push_back({1, true});

    std::vector<double> xn_hist; // [token][C] BF16-rounded norm_conv(gv) rows
    size_t total = 0, call = 0;
    Acc a("ple_dilated_conv_add h += gv + silu(conv(norm(gv)))");
    std::vector<double> row(H), nrm(H);
    for (const Step& stp : steps) {
        const size_t T = static_cast<size_t>(stp.T);
        const auto gv = rand_bf16(r, T * C, 1.0), h = rand_bf16(r, T * C, 1.0);
        auto b = one_seq_batch(stp.T, stp.has_state ? 0 : -1, 0);
        auto dh = dup(h), dgv = dup(gv);
        auto ws = dalloc(ple_conv_workspace_bytes(static_cast<uint32_t>(T)));
        CHECK_OK(launch_ple_dilated_conv_add(*gpu.st, b.b, dh.view(), dgv.view(), dnw.view(), dcw.view(), sv, ws.view()));
        sync();
        const auto ho = dl<uint16_t>(dh.view(), T * C);
        for (size_t i = 0; i < T; ++i) {
            for (size_t s = 0; s < HC; ++s) {
                for (size_t d = 0; d < H; ++d) row[d] = static_cast<double>(b2f(gv[i * C + s * H + d]));
                rms0c(row.data(), &nwd[s * H], H, nrm.data());
                for (size_t d = 0; d < H; ++d) xn_hist.push_back(rb(nrm[d]));
            }
        }
        for (size_t i = 0; i < T; ++i) {
            const long gi = static_cast<long>(total + i);
            for (size_t ch = 0; ch < C; ++ch) {
                double acc = 0;
                for (long j = 0; j < 4; ++j) {
                    const long src = gi - (3 - j) * 3;
                    if (src >= 0) acc += cwd[ch * 4 + static_cast<size_t>(j)] * xn_hist[static_cast<size_t>(src) * C + ch];
                }
                const double ref = static_cast<double>(b2f(h[i * C + ch])) + static_cast<double>(b2f(gv[i * C + ch])) + silu(acc);
                a.bf(ho[i * C + ch], ref, call * 1000000 + i * C + ch, 3e-3);
            }
        }
        total += T;
        ++call;
    }
    a.finish();
    // Final conv state: last 9 xn rows, oldest first.
    {
        const auto st = dl<uint16_t>(dstate.view(), static_cast<size_t>(kQ4PleConvHistory) * C);
        Acc as("ple conv_state = last 9 xn rows (oldest first)");
        for (size_t k = 0; k < kQ4PleConvHistory; ++k)
            for (size_t ch = 0; ch < C; ++ch)
                as.bf(st[k * C + ch], xn_hist[(total - kQ4PleConvHistory + k) * C + ch], k * C + ch, 1e-3);
        as.finish();
    }
}

// ============================================================================
// 4. GDN
// ============================================================================
void test_gdn_conv() {
    std::printf("[4a] GDN conv + L2norm + beta/g: prefill + decode + chunk, state layout\n");
    Rng r(401);
    const GdnDims d{};
    const size_t C = d.conv_channels(), nv = d.num_v_heads, nk = d.num_k_heads, QD = d.q_dim();
    const size_t HD = d.head_dim, rep = nv / nk;
    const auto cw = uni_bf16(r, C * 4, -0.5, 0.5), Alog = uni_bf16(r, nv, -1.0, 1.0), dtb = uni_bf16(r, nv, -1.0, 1.0);
    auto dcw = dup(cw), dAlog = dup(Alog), ddtb = dup(dtb);
    const auto cwd = dec(cw), Ad = dec(Alog), dtd = dec(dtb);
    const uint64_t stride = static_cast<uint64_t>(kQ4GdnConvHistory) * C * 2;
    auto dstate = dalloc(stride);
    const SlotStateView sv{dstate.view(), stride};

    struct Step { int T; bool has_state; };
    std::vector<Step> steps = {{9, false}};
    for (int i = 0; i < 6; ++i) steps.push_back({1, true});
    steps.push_back({3, true});
    steps.push_back({1, true});

    std::vector<double> raw_hist;
    size_t total = 0;
    Acc aq("gdn conv q (silu/L2norm/scale)"), ak("gdn conv k"), av("gdn conv v"), ab("gdn beta=sigmoid(b)"), ag("gdn g=-exp(A)*softplus(a+dt)");
    for (const Step& stp : steps) {
        const size_t T = static_cast<size_t>(stp.T);
        const auto raw = rand_bf16(r, T * C, 1.0), araw = rand_bf16(r, T * nv, 1.5), braw = rand_bf16(r, T * nv, 1.5);
        auto b = one_seq_batch(stp.T, stp.has_state ? 0 : -1, 0);
        auto draw = dup(raw), da = dup(araw), db = dup(braw);
        auto dq = dalloc(T * nv * HD * 4), dk = dalloc(T * nv * HD * 4), dv = dalloc(T * nv * HD * 4);
        auto dbeta = dalloc(T * nv * 4), dg = dalloc(T * nv * 4);
        auto ws = dalloc(gdn_conv_workspace_bytes(static_cast<uint32_t>(T), d));
        CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, b.b, d, draw.view(), da.view(), db.view(), dcw.view(), dAlog.view(),
                                           ddtb.view(), sv, dq.view(), dk.view(), dv.view(), dbeta.view(), dg.view(),
                                           ws.view()));
        sync();
        const auto q = dl<float>(dq.view(), T * nv * HD), k = dl<float>(dk.view(), T * nv * HD);
        const auto v = dl<float>(dv.view(), T * nv * HD);
        const auto beta = dl<float>(dbeta.view(), T * nv), gg = dl<float>(dg.view(), T * nv);
        for (size_t i = 0; i < T * C; ++i) raw_hist.push_back(static_cast<double>(b2f(raw[i])));
        std::vector<double> qr(C);
        for (size_t i = 0; i < T; ++i) {
            const long gi = static_cast<long>(total + i);
            for (size_t ch = 0; ch < C; ++ch) {
                double acc = 0;
                for (long j = 0; j < 4; ++j) {
                    const long src = gi - (3 - j);
                    if (src >= 0) acc += cwd[ch * 4 + static_cast<size_t>(j)] * raw_hist[static_cast<size_t>(src) * C + ch];
                }
                qr[ch] = rb(silu(acc));
            }
            for (size_t h = 0; h < nv; ++h) {
                const size_t kh = h / rep;
                double sq = 0, sk = 0;
                for (size_t x = 0; x < HD; ++x) {
                    sq += qr[kh * HD + x] * qr[kh * HD + x];
                    sk += qr[QD + kh * HD + x] * qr[QD + kh * HD + x];
                }
                const double rq = 1.0 / std::sqrt(sq + 1e-6), rk = 1.0 / std::sqrt(sk + 1e-6);
                for (size_t x = 0; x < HD; ++x) {
                    const size_t o = (i * nv + h) * HD + x;
                    const double qref = qr[kh * HD + x] * rq / std::sqrt(static_cast<double>(HD));
                    const double kref = qr[QD + kh * HD + x] * rk;
                    const double vref = qr[2 * QD + h * HD + x];
                    aq.f32(q[o], qref, o, 1.5e-2, 1e-6);
                    ak.f32(k[o], kref, o, 1.5e-2, 1e-6);
                    av.f32(v[o], vref, o, 1.5e-2, 1e-6);
                }
                const size_t o = i * nv + h;
                ab.f32(beta[o], sigm(static_cast<double>(b2f(braw[o]))), o, 2e-5, 1e-7);
                const double xx = static_cast<double>(b2f(araw[o])) + dtd[h];
                const double sp = xx > 30.0 ? xx : std::log1p(std::exp(xx));
                ag.f32(gg[o], -std::exp(Ad[h]) * sp, o, 2e-5, 1e-7);
            }
        }
        total += T;
    }
    aq.finish();
    ak.finish();
    av.finish();
    ab.finish();
    ag.finish();
    const auto st = dl<uint16_t>(dstate.view(), static_cast<size_t>(kQ4GdnConvHistory) * C);
    Acc as("gdn conv_state = last 3 raw qkv rows (oldest first)");
    for (size_t k = 0; k < kQ4GdnConvHistory; ++k)
        for (size_t ch = 0; ch < C; ++ch)
            as.ok(static_cast<double>(b2f(st[k * C + ch])) == raw_hist[(total - kQ4GdnConvHistory + k) * C + ch], k * C + ch,
                  static_cast<double>(b2f(st[k * C + ch])), raw_hist[(total - kQ4GdnConvHistory + k) * C + ch]);
    as.finish();
}

struct GdnIn {
    std::vector<float> q, k, v, beta, g;
};
GdnIn gdn_gen(Rng& r, size_t T, const GdnDims& d) {
    const size_t nv = d.num_v_heads, HD = d.head_dim;
    GdnIn in;
    in.q.resize(T * nv * HD);
    in.k.resize(T * nv * HD);
    in.v.resize(T * nv * HD);
    in.beta.resize(T * nv);
    in.g.resize(T * nv);
    for (size_t row = 0; row < T * nv; ++row) {
        double sq = 0, sk = 0;
        for (size_t x = 0; x < HD; ++x) {
            in.q[row * HD + x] = static_cast<float>(r.gauss());
            in.k[row * HD + x] = static_cast<float>(r.gauss());
            in.v[row * HD + x] = static_cast<float>(r.gauss());
            sq += static_cast<double>(in.q[row * HD + x]) * in.q[row * HD + x];
            sk += static_cast<double>(in.k[row * HD + x]) * in.k[row * HD + x];
        }
        for (size_t x = 0; x < HD; ++x) {
            in.q[row * HD + x] = static_cast<float>(in.q[row * HD + x] / std::sqrt(sq) / std::sqrt(static_cast<double>(HD)));
            in.k[row * HD + x] = static_cast<float>(in.k[row * HD + x] / std::sqrt(sk));
        }
        in.beta[row] = static_cast<float>(0.1 + 0.8 * r.uni());
        in.g[row]    = static_cast<float>(-(0.005 + 0.145 * r.uni()));
    }
    return in;
}
struct GdnDev {
    DeviceBuffer q, k, v, beta, g;
};
GdnDev gdn_upload(const GdnIn& in) {
    GdnDev d;
    d.q = dup(in.q);
    d.k = dup(in.k);
    d.v = dup(in.v);
    d.beta = dup(in.beta);
    d.g = dup(in.g);
    return d;
}
// Launch the recurrent (or chunk) kernel on token rows [row0, row0 + rows) of `d`.
using GdnLauncher = Status (*)(HipStream&, const Q4Batch&, const GdnDims&, const DeviceView&, const DeviceView&,
                               const DeviceView&, const DeviceView&, const DeviceView&, const SlotStateView&,
                               const DeviceView&);
Status gdn_run(GdnLauncher fn, const BatchDev& b, const GdnDims& dims, const GdnDev& d, size_t row0, size_t rows,
               const SlotStateView& sv, const DeviceBuffer& o, size_t o_row0) {
    const uint64_t nv = dims.num_v_heads, HD = dims.head_dim;
    const uint64_t qrow = nv * HD * 4, brow = nv * 4, orow = nv * HD * 2;
    return fn(*gpu.st, b.b, dims, d.q.view(row0 * qrow, rows * qrow), d.k.view(row0 * qrow, rows * qrow),
              d.v.view(row0 * qrow, rows * qrow), d.beta.view(row0 * brow, rows * brow),
              d.g.view(row0 * brow, rows * brow), sv, o.view(o_row0 * orow, rows * orow));
}

// FP64 reference of one token for all heads. S: [nv][128 k][128 v].
void gdn_ref_step(std::vector<double>& S, const float* q, const float* k, const float* v, const float* beta,
                  const float* g, size_t nv, double* o) {
    const size_t HD = 128;
    std::vector<double> kv(HD), delta(HD);
    for (size_t h = 0; h < nv; ++h) {
        double* Sh = &S[h * HD * HD];
        const double eg = std::exp(static_cast<double>(g[h]));
        for (size_t i = 0; i < HD * HD; ++i) Sh[i] *= eg;
        std::fill(kv.begin(), kv.end(), 0.0);
        for (size_t i = 0; i < HD; ++i) {
            const double ki = static_cast<double>(k[h * HD + i]);
            for (size_t j = 0; j < HD; ++j) kv[j] += Sh[i * HD + j] * ki;
        }
        for (size_t j = 0; j < HD; ++j) delta[j] = (static_cast<double>(v[h * HD + j]) - kv[j]) * static_cast<double>(beta[h]);
        for (size_t i = 0; i < HD; ++i) {
            const double ki = static_cast<double>(k[h * HD + i]);
            for (size_t j = 0; j < HD; ++j) Sh[i * HD + j] += ki * delta[j];
        }
        for (size_t j = 0; j < HD; ++j) {
            double acc = 0;
            for (size_t i = 0; i < HD; ++i) acc += Sh[i * HD + j] * static_cast<double>(q[h * HD + i]);
            o[h * HD + j] = acc;
        }
    }
}

void test_gdn_recurrent() {
    std::printf("[4b] GDN recurrent step vs FP64 reference + rows_exact\n");
    Rng r(402);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4;
    auto dstate = dalloc(32 * rec);
    const SlotStateView sv{dstate.view(), rec};

    // --- 96 decode steps (T=1, in == out == slot 0) vs FP64 ---
    {
        const size_t steps = 96;
        const GdnIn in = gdn_gen(r, steps, d);
        const GdnDev dv = gdn_upload(in);
        auto dout = dalloc(steps * nv * HD * 2);
        auto first = one_seq_batch(1, -1, 0), next = one_seq_batch(1, 0, 0);
        for (size_t s = 0; s < steps; ++s)
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, s == 0 ? first : next, d, dv, s, 1, sv, dout, s));
        sync();
        const auto S = dl<float>(dstate.view(0, rec), SZ);
        const auto o = dl<uint16_t>(dout.view(), steps * nv * HD);
        std::vector<double> Sr(SZ, 0.0), orow(nv * HD);
        Acc ao("gdn recurrent o (BF16) vs FP64, 96 steps");
        for (size_t s = 0; s < steps; ++s) {
            gdn_ref_step(Sr, &in.q[s * nv * HD], &in.k[s * nv * HD], &in.v[s * nv * HD], &in.beta[s * nv], &in.g[s * nv], nv,
                         orow.data());
            for (size_t i = 0; i < nv * HD; ++i) ao.bf(o[s * nv * HD + i], orow[i], s * nv * HD + i, 2e-4);
        }
        ao.finish();
        const double rel = rel_l2(S.data(), Sr.data(), SZ);
        std::printf("       S rel L2 vs FP64 after %zu steps: %.3g\n", steps, rel);
        CHECK(rel <= 1e-5);
    }

    // --- rows_exact ---
    {
        std::vector<float> init(4 * SZ);
        for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
        upload_bytes(dstate.view(0, 4 * rec), init.data(), 4 * rec * 1);

        // (a) one 4-token sequence (spec-verify, per-row state versions 10..13) == 4 chained single-row launches
        {
            const GdnIn in = gdn_gen(r, 4, d);
            const GdnDev dv = gdn_upload(in);
            auto om = dalloc(4 * nv * HD * 2), oc = dalloc(4 * nv * HD * 2);
            auto bm = make_batch({0, 4}, {0}, {10, 11, 12, 13}, iota_i(4), std::vector<int32_t>(4, 0));
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bm, d, dv, 0, 4, sv, om, 0));
            for (int j = 0; j < 4; ++j) {
                auto bj = make_batch({0, 1}, {j == 0 ? 0 : 13 + j}, {14 + j}, {0}, {0});
                CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bj, d, dv, static_cast<size_t>(j), 1, sv, oc, static_cast<size_t>(j)));
            }
            sync();
            const auto hm = dl<uint16_t>(om.view(), 4 * nv * HD), hc = dl<uint16_t>(oc.view(), 4 * nv * HD);
            check_bits("gdn rows_exact R=4 (one seq) vs 4x R=1: o", hm.data(), hc.data(), hm.size() * 2);
            const auto sm = dl<float>(dstate.view(10 * rec, 4 * rec), 4 * SZ), sc = dl<float>(dstate.view(14 * rec, 4 * rec), 4 * SZ);
            check_bits("gdn rows_exact R=4 (one seq) vs 4x R=1: S per row", sm.data(), sc.data(), sm.size() * 4);
        }
        // (b) 4 independent sequences (batched decode) == each sequence alone
        {
            const GdnIn in = gdn_gen(r, 4, d);
            const GdnDev dv = gdn_upload(in);
            auto om = dalloc(4 * nv * HD * 2), oc = dalloc(4 * nv * HD * 2);
            auto bm = make_batch({0, 1, 2, 3, 4}, {0, 1, 2, 3}, {20, 21, 22, 23}, {0, 0, 0, 0}, {0, 1, 2, 3});
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bm, d, dv, 0, 4, sv, om, 0));
            for (int j = 0; j < 4; ++j) {
                auto bj = make_batch({0, 1}, {j}, {24 + j}, {0}, {0});
                CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bj, d, dv, static_cast<size_t>(j), 1, sv, oc, static_cast<size_t>(j)));
            }
            sync();
            const auto hm = dl<uint16_t>(om.view(), 4 * nv * HD), hc = dl<uint16_t>(oc.view(), 4 * nv * HD);
            check_bits("gdn rows_exact R=4 (4 seqs) vs 4x R=1: o", hm.data(), hc.data(), hm.size() * 2);
            const auto sm = dl<float>(dstate.view(20 * rec, 4 * rec), 4 * SZ), sc = dl<float>(dstate.view(24 * rec, 4 * rec), 4 * SZ);
            check_bits("gdn rows_exact R=4 (4 seqs) vs 4x R=1: S", sm.data(), sc.data(), sm.size() * 4);
        }
    }
}

void test_gdn_chunk() {
    std::printf("[4c] GDN chunk-64 prefill vs recurrent step\n");
    Rng r(403);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4;
    auto dstate = dalloc(8 * rec);
    const SlotStateView sv{dstate.view(), rec};
    {
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec); // record 0: non-zero initial state
    }
    struct Case { size_t T; int in; };
    const Case cases[] = {{73, -1}, {128, -1}, {64, -1}, {65, 0}, {73, 0}, {1, -1}};
    for (const Case& c : cases) {
        const GdnIn in = gdn_gen(r, c.T, d);
        const GdnDev dv = gdn_upload(in);
        auto o1 = dalloc(c.T * nv * HD * 2), o2 = dalloc(c.T * nv * HD * 2);
        auto b1 = one_seq_batch(static_cast<int32_t>(c.T), c.in, 6);
        auto b2 = one_seq_batch(static_cast<int32_t>(c.T), c.in, 7);
        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b1, d, dv, 0, c.T, sv, o1, 0));
        CHECK_OK(gdn_run(&launch_gdn_chunk64_prefill, b2, d, dv, 0, c.T, sv, o2, 0));
        sync();
        const auto h1 = dl<uint16_t>(o1.view(), c.T * nv * HD), h2 = dl<uint16_t>(o2.view(), c.T * nv * HD);
        std::vector<float> f1(h1.size()), f2(h2.size());
        for (size_t i = 0; i < h1.size(); ++i) {
            f1[i] = b2f(h1[i]);
            f2[i] = b2f(h2[i]);
        }
        const auto s1 = dl<float>(dstate.view(6 * rec, rec), SZ), s2 = dl<float>(dstate.view(7 * rec, rec), SZ);
        const double ro = rel_l2(f2.data(), f1.data(), f1.size()), rs = rel_l2(s2.data(), s1.data(), SZ);
        std::printf("       T=%-3zu init=%s: o rel L2 %.3g  S rel L2 %.3g\n", c.T, c.in < 0 ? "zero" : "rand", ro, rs);
        CHECK(ro <= 1e-3);
        CHECK(rs <= 1e-4);
        // Sanity: recurrent S must differ from the initial-state-free trivial value (kernel wrote something).
        double nrm = 0;
        for (size_t i = 0; i < SZ; ++i) nrm += static_cast<double>(s1[i]) * s1[i];
        CHECK(nrm > 0.0);
    }
}

// ============================================================================
// 5. GQA + QSA
// ============================================================================
constexpr size_t kSelStride = kQ4QsaMaxSelected;

struct KvDev {
    DeviceBuffer k, v, pt;
    PagedKvView view;
    std::vector<int32_t> pt_h;
    uint32_t slots = 0, max_pages = 0, phys = 0;
};
constexpr size_t kPageElems = 256 * 256; // [page_tokens][1 kv head][256]
KvDev make_kv(uint32_t slots, uint32_t max_pages, const std::vector<uint16_t>* kinit, const std::vector<uint16_t>* vinit) {
    KvDev kv;
    kv.slots     = slots;
    kv.max_pages = max_pages;
    kv.phys      = slots * max_pages;
    const uint64_t stride = kPageElems * 2;
    kv.pt_h.resize(kv.phys);
    for (uint32_t i = 0; i < kv.phys; ++i) kv.pt_h[i] = static_cast<int32_t>(kv.phys - 1 - i); // non-identity mapping
    kv.k  = kinit ? dup(*kinit) : dalloc(kv.phys * stride);
    kv.v  = vinit ? dup(*vinit) : dalloc(kv.phys * stride);
    kv.pt = dup(kv.pt_h);
    kv.view.k                 = kv.k.view();
    kv.view.v                 = kv.v.view();
    kv.view.page_stride_bytes = stride;
    kv.view.page_tokens       = 256;
    kv.view.page_table        = kv.pt.view();
    kv.view.max_pages         = max_pages;
    return kv;
}
size_t kv_index(const KvDev& kv, size_t slot, size_t pos, size_t d) {
    const size_t phys = static_cast<size_t>(kv.pt_h[slot * kv.max_pages + pos / 256]);
    return phys * kPageElems + (pos % 256) * 256 + d;
}

void test_gqa_rope() {
    std::printf("[5a] GQA split_q_gate_rope: partial NeoX RoPE on dims 0..63\n");
    Rng r(501);
    const GqaDims dims{};
    const size_t nq = dims.num_q_heads, HD = dims.head_dim;
    const std::vector<int32_t> pos = {0, 3, 255, 256, 400}, slot = {0, 0, 1, 1, 0};
    const size_t T = pos.size();
    const auto qg = rand_bf16(r, T * nq * 2 * HD, 1.5), kraw = rand_bf16(r, T * HD, 1.5), vraw = rand_bf16(r, T * HD, 1.5);
    const auto qw = uni_bf16(r, HD, -0.5, 0.5), kw = uni_bf16(r, HD, -0.5, 0.5);
    auto dqg = dup(qg), dk = dup(kraw), dv = dup(vraw), dqw = dup(qw), dkw = dup(kw);
    KvDev kv = make_kv(2, 2, nullptr, nullptr);
    auto dq = dalloc(T * nq * HD * 2), dgate = dalloc(T * nq * HD * 2);
    auto b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), pos, slot);
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b.b, dims, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                          kv.view, dq.view(), dgate.view()));
    sync();
    const auto q = dl<uint16_t>(dq.view(), T * nq * HD), gate = dl<uint16_t>(dgate.view(), T * nq * HD);
    const auto kc = dl<uint16_t>(kv.k.view(), static_cast<size_t>(kv.phys) * kPageElems);
    const auto vc = dl<uint16_t>(kv.v.view(), static_cast<size_t>(kv.phys) * kPageElems);
    const auto qwd = dec(qw), kwd = dec(kw);

    Acc aq_rot("q dims 0..63 (norm + NeoX rotate_half)"), aq_pass("q dims 64..255 (norm only, unrotated)");
    Acc ak_rot("k cache dims 0..63"), ak_pass("k cache dims 64..255"), ag("gate = qg[..., 256:] (exact)"), av("v cache exact");
    std::vector<double> x(HD), y(HD);
    bool rope_changed = false;
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < nq; ++h) {
            for (size_t i = 0; i < HD; ++i) x[i] = static_cast<double>(b2f(qg[(t * nq + h) * 2 * HD + i]));
            rms0c(x.data(), qwd.data(), HD, y.data());
            for (size_t i = 0; i < HD; ++i) y[i] = rb(y[i]);
            std::vector<double> pass = y;
            rope_ref(y.data(), static_cast<double>(pos[t]), dims.rotary_dim, static_cast<double>(dims.rope_theta));
            for (size_t i = 0; i < HD; ++i) {
                const size_t o = (t * nq + h) * HD + i;
                if (i < dims.rotary_dim) {
                    aq_rot.bf(q[o], y[i], o, 3e-3);
                    if (pos[t] > 0 && std::fabs(y[i] - pass[i]) > 1e-2) rope_changed = true;
                } else {
                    aq_pass.bf(q[o], pass[i], o, 3e-3);
                }
                ag.ok(gate[o] == qg[(t * nq + h) * 2 * HD + HD + i], o, static_cast<double>(b2f(gate[o])), 0.0);
            }
        }
        for (size_t i = 0; i < HD; ++i) x[i] = static_cast<double>(b2f(kraw[t * HD + i]));
        rms0c(x.data(), kwd.data(), HD, y.data());
        for (size_t i = 0; i < HD; ++i) y[i] = rb(y[i]);
        std::vector<double> pass = y;
        rope_ref(y.data(), static_cast<double>(pos[t]), dims.rotary_dim, static_cast<double>(dims.rope_theta));
        for (size_t i = 0; i < HD; ++i) {
            const size_t ci = kv_index(kv, static_cast<size_t>(slot[t]), static_cast<size_t>(pos[t]), i);
            if (i < dims.rotary_dim) ak_rot.bf(kc[ci], y[i], ci, 3e-3);
            else ak_pass.bf(kc[ci], pass[i], ci, 3e-3);
            av.ok(vc[ci] == vraw[t * HD + i], ci, static_cast<double>(b2f(vc[ci])), static_cast<double>(b2f(vraw[t * HD + i])));
        }
    }
    aq_rot.finish();
    aq_pass.finish();
    ak_rot.finish();
    ak_pass.finish();
    ag.finish();
    av.finish();
    CHECK(rope_changed);
}

// Dense K/V (slot 0) extracted from the paged cache: [pos][256].
void kv_dense(const KvDev& kv, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc, size_t n,
              std::vector<double>& kd, std::vector<double>& vd) {
    kd.assign(n * 256, 0.0);
    vd.assign(n * 256, 0.0);
    for (size_t p = 0; p < n; ++p)
        for (size_t d = 0; d < 256; ++d) {
            kd[p * 256 + d] = static_cast<double>(b2f(kc[kv_index(kv, 0, p, d)]));
            vd[p * 256 + d] = static_cast<double>(b2f(vc[kv_index(kv, 0, p, d)]));
        }
}

// out[h] = softmax(q_h . K[list] / 16) V[list] * sigmoid(gate_h)
void attn_ref(const double* q, const double* gate, const std::vector<double>& kd, const std::vector<double>& vd,
              const std::vector<int32_t>& list, size_t nq, double* out) {
    std::vector<double> sc(list.size());
    for (size_t h = 0; h < nq; ++h) {
        double m = -1e300;
        for (size_t j = 0; j < list.size(); ++j) {
            double s = 0;
            const size_t p = static_cast<size_t>(list[j]);
            for (size_t d = 0; d < 256; ++d) s += q[h * 256 + d] * kd[p * 256 + d];
            sc[j] = s / 16.0;
            m = std::max(m, sc[j]);
        }
        double den = 0;
        for (double& s : sc) {
            s = std::exp(s - m);
            den += s;
        }
        for (size_t d = 0; d < 256; ++d) {
            double acc = 0;
            for (size_t j = 0; j < list.size(); ++j) acc += sc[j] * vd[static_cast<size_t>(list[j]) * 256 + d];
            out[h * 256 + d] = acc / den * sigm(gate[h * 256 + d]);
        }
    }
}

struct QsaRef {
    std::vector<double> iqn, ikn, keys;
};
QsaRef qsa_ref_prep(const std::vector<uint16_t>& iqk, size_t T, const std::vector<double>& qw, const std::vector<double>& kw) {
    QsaRef R;
    R.iqn.resize(T * 4 * 128);
    R.ikn.resize(T * 128);
    R.keys.resize((T / 4) * 128);
    std::vector<double> tmp(128), nrm(128);
    for (size_t t = 0; t < T; ++t) {
        const uint16_t* row = &iqk[t * 640];
        for (size_t h = 0; h < 4; ++h) {
            for (size_t d = 0; d < 128; ++d) tmp[d] = static_cast<double>(b2f(row[h * 128 + d]));
            rms0c(tmp.data(), qw.data(), 128, nrm.data());
            for (double& v : nrm) v = rb(v);
            rope_ref(nrm.data(), static_cast<double>(t), kQ4RotaryDim, static_cast<double>(kQ4RopeTheta));
            for (size_t d = 0; d < 128; ++d) R.iqn[(t * 4 + h) * 128 + d] = rb(nrm[d]);
        }
        for (size_t d = 0; d < 128; ++d) tmp[d] = static_cast<double>(b2f(row[512 + d]));
        rms0c(tmp.data(), kw.data(), 128, nrm.data());
        for (size_t d = 0; d < 128; ++d) R.ikn[t * 128 + d] = rb(nrm[d]);
    }
    for (size_t g = 0; g < T / 4; ++g) {
        for (size_t d = 0; d < 128; ++d) {
            double m = 0;
            for (size_t i = 0; i < 4; ++i) m += R.ikn[(4 * g + i) * 128 + d];
            nrm[d] = rb(m / 4.0);
        }
        rope_ref(nrm.data(), static_cast<double>(4 * g), kQ4RotaryDim, static_cast<double>(kQ4RopeTheta));
        for (size_t d = 0; d < 128; ++d) R.keys[g * 128 + d] = rb(nrm[d]);
    }
    return R;
}
double qsa_score(const QsaRef& R, size_t t, size_t g) {
    double s = 0;
    for (size_t h = 0; h < 4; ++h) {
        double dot = 0;
        for (size_t d = 0; d < 128; ++d) dot += R.iqn[(t * 4 + h) * 128 + d] * R.keys[g * 128 + d];
        s += std::max(0.0, dot);
    }
    return s / std::sqrt(128.0);
}

// QSA L <= 2051 exact-dense + GQA paged attention over the produced selection, with L == T.
void test_qsa_gqa_small(uint32_t L) {
    std::printf("[5b] QSA exact-dense + GQA paged attention, L=%u\n", L);
    Rng r(510 + L);
    const GqaDims gd{};
    const QsaDims qd{};
    const size_t T = L, nq = gd.num_q_heads, HD = gd.head_dim, maxg = 64;
    const std::string tag = " (L=" + std::to_string(L) + ")";

    // ---- QSA ----
    const auto iqk = rand_bf16(r, T * 640, 1.2);
    const auto qlw = uni_bf16(r, 128, -0.5, 0.5), klw = uni_bf16(r, 128, -0.5, 0.5);
    auto diqk = dup(iqk), dqlw = dup(qlw), dklw = dup(klw);
    auto dpend = dalloc(1024), dgroups = dalloc(maxg * 256);
    QsaBuffers bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), 1024};
    bufs.ik_groups  = SlotStateView{dgroups.view(), maxg * 256};
    bufs.max_groups = static_cast<uint32_t>(maxg);
    auto diq = dalloc(T * 4 * 128 * 2), dik = dalloc(T * 128 * 2), dscores = dalloc(T * maxg * 4);
    auto dsel = dalloc(T * kSelStride * 4), dcnt = dalloc(T * 4);
    auto b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), iota_i(T), std::vector<int32_t>(T, 0));
    CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                         dik.view(), dscores.view(), dsel.view(), dcnt.view()));
    sync();
    const auto sel = dl<int32_t>(dsel.view(), T * kSelStride), cnt = dl<int32_t>(dcnt.view(), T);
    const auto iq = dl<uint16_t>(diq.view(), T * 4 * 128), ik = dl<uint16_t>(dik.view(), T * 128);
    const auto groups = dl<uint16_t>(dgroups.view(), maxg * 128);
    const QsaRef R = qsa_ref_prep(iqk, T, dec(qlw), dec(klw));
    {
        Acc ai("qsa iq_out (norm + RoPE_64)" + tag), ak("qsa ik_out (norm)" + tag), ag("qsa ik_groups (mean -> RoPE at 4g)" + tag);
        for (size_t i = 0; i < iq.size(); ++i) ai.bf(iq[i], R.iqn[i], i, 3e-3);
        for (size_t i = 0; i < ik.size(); ++i) ak.bf(ik[i], R.ikn[i], i, 3e-3);
        for (size_t i = 0; i < (T / 4) * 128; ++i) ag.bf(groups[i], R.keys[i], i, 3e-3);
        ai.finish();
        ak.finish();
        ag.finish();
    }
    {
        size_t bad = 0;
        for (size_t t = 0; t < T; ++t) {
            if (cnt[t] != static_cast<int32_t>(t + 1)) { ++bad; continue; }
            for (size_t j = 0; j <= t; ++j) bad += (sel[t * kSelStride + j] != static_cast<int32_t>(j));
        }
        CHECK(bad == 0);
        std::printf("  ok   exact-dense selection [0, p] for every token (bad=%zu)%s\n", bad, tag.c_str());
    }

    // ---- GQA: split/rope (produces q, gate, paged KV), then attention over the QSA selection ----
    const auto qg = rand_bf16(r, T * nq * 2 * HD, 1.3), kraw = rand_bf16(r, T * HD, 1.3), vraw = rand_bf16(r, T * HD, 1.0);
    const auto qw = uni_bf16(r, HD, -0.5, 0.5), kw = uni_bf16(r, HD, -0.5, 0.5);
    auto dqg = dup(qg), dk = dup(kraw), dv = dup(vraw), dqw = dup(qw), dkw = dup(kw);
    KvDev kv = make_kv(1, 1, nullptr, nullptr);
    auto dq = dalloc(T * nq * HD * 2), dgate = dalloc(T * nq * HD * 2);
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(), kv.view,
                                          dq.view(), dgate.view()));
    auto dout = dalloc(T * nq * HD * 2), dout_dense = dalloc(T * nq * HD * 2);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dout_dense.view()));
    sync();
    const auto q = dl<uint16_t>(dq.view(), T * nq * HD), gate = dl<uint16_t>(dgate.view(), T * nq * HD);
    const auto o = dl<uint16_t>(dout.view(), T * nq * HD), od = dl<uint16_t>(dout_dense.view(), T * nq * HD);
    const auto kc = dl<uint16_t>(kv.k.view(), kPageElems), vc = dl<uint16_t>(kv.v.view(), kPageElems);
    std::vector<double> kd, vd;
    kv_dense(kv, kc, vc, T, kd, vd);
    const auto qd_ = dec(q), gd_ = dec(gate);
    Acc aa("gqa attn over QSA selection vs FP64" + tag);
    std::vector<double> ref(nq * HD);
    for (size_t t = 0; t < T; ++t) {
        std::vector<int32_t> list(static_cast<size_t>(cnt[t]));
        for (size_t j = 0; j < list.size(); ++j) list[j] = sel[t * kSelStride + j];
        attn_ref(&qd_[t * nq * HD], &gd_[t * nq * HD], kd, vd, list, nq, ref.data());
        for (size_t i = 0; i < nq * HD; ++i) aa.bf(o[t * nq * HD + i], ref[i], t * nq * HD + i, 3e-3);
    }
    aa.finish();
    check_bits(("gqa sparse(list=[0,p]) == dense entry point" + tag).c_str(), o.data(), od.data(), o.size() * 2);
}

void test_qsa_large(bool ties) {
    const char* mode = ties ? "all-tie scores (ik = 0)" : "random scores";
    std::printf("[5c] QSA L>2051 top-512 group selection, %s\n", mode);
    Rng r(ties ? 521 : 520);
    const QsaDims qd{};
    const size_t T = 2304, maxg = 576;
    const std::string tag = ties ? " [ties]" : " [random]";
    auto iqk = rand_bf16(r, T * 640, 1.2);
    if (ties)
        for (size_t t = 0; t < T; ++t)
            for (size_t d = 0; d < 128; ++d) iqk[t * 640 + 512 + d] = 0;
    const auto qlw = uni_bf16(r, 128, -0.5, 0.5), klw = uni_bf16(r, 128, -0.5, 0.5);
    auto diqk = dup(iqk), dqlw = dup(qlw), dklw = dup(klw);
    auto dpend = dalloc(1024), dgroups = dalloc(maxg * 256);
    QsaBuffers bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), 1024};
    bufs.ik_groups  = SlotStateView{dgroups.view(), maxg * 256};
    bufs.max_groups = static_cast<uint32_t>(maxg);
    auto diq = dalloc(T * 4 * 128 * 2), dik = dalloc(T * 128 * 2), dscores = dalloc(T * maxg * 4);
    auto dsel = dalloc(T * kSelStride * 4), dcnt = dalloc(T * 4);
    auto b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), iota_i(T), std::vector<int32_t>(T, 0));
    CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                         dik.view(), dscores.view(), dsel.view(), dcnt.view()));
    sync();
    const auto sel = dl<int32_t>(dsel.view(), T * kSelStride), cnt = dl<int32_t>(dcnt.view(), T);
    const auto sc = dl<float>(dscores.view(), T * maxg);
    const auto iq = dl<uint16_t>(diq.view(), T * 4 * 128), ik = dl<uint16_t>(dik.view(), T * 128);
    const QsaRef R = qsa_ref_prep(iqk, T, dec(qlw), dec(klw));
    {
        Acc ai("qsa iq_out" + tag), ak("qsa ik_out" + tag);
        for (size_t i = 0; i < iq.size(); ++i) ai.bf(iq[i], R.iqn[i], i, 3e-3);
        for (size_t i = 0; i < ik.size(); ++i) ak.bf(ik[i], R.ikn[i], i, 3e-3);
        ai.finish();
        ak.finish();
    }

    size_t dense_bad = 0, sparse_bad = 0, struct_bad = 0, tie_bad = 0;
    size_t n_sparse = 0, forced_cases = 0, tail_cases = 0;
    Acc as("qsa scores vs FP64 (complete groups)" + tag);
    for (size_t p = 0; p < T; ++p) {
        const int32_t* sl = &sel[p * kSelStride];
        if (p + 1 <= kQ4QsaMaxSelected) {
            if (cnt[p] != static_cast<int32_t>(p + 1)) { ++dense_bad; continue; }
            for (size_t j = 0; j <= p; ++j) dense_bad += (sl[j] != static_cast<int32_t>(j));
            continue;
        }
        ++n_sparse;
        const size_t n_c   = (p + 1) / 4;
        const size_t tail  = (p % 4 == 3) ? 0 : (p % 4 + 1);
        const bool forced  = (p % 4 == 3);
        (forced ? forced_cases : tail_cases)++;
        const size_t want_cnt = 2048 + tail;
        if (cnt[p] != static_cast<int32_t>(want_cnt)) { ++struct_bad; continue; }

        // Expected group set from the kernel's own scores with the exact rank rule (score desc, index asc).
        const float* sr = &sc[p * maxg];
        std::vector<uint32_t> cand;
        for (size_t g = 0; g < n_c; ++g)
            if (!(forced && g == n_c - 1)) cand.push_back(static_cast<uint32_t>(g));
        std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t c) { return sr[a] > sr[c]; });
        cand.resize(kQ4QsaTopkGroups - (forced ? 1 : 0));
        if (forced) cand.push_back(static_cast<uint32_t>(n_c - 1));
        std::sort(cand.begin(), cand.end());
        std::vector<int32_t> want;
        for (const uint32_t g : cand)
            for (uint32_t i = 0; i < 4; ++i) want.push_back(static_cast<int32_t>(4 * g + i));
        for (size_t tkn = 4 * n_c; tkn <= p; ++tkn) want.push_back(static_cast<int32_t>(tkn));
        bool same = want.size() == want_cnt;
        for (size_t j = 0; same && j < want.size(); ++j) same = (sl[j] == want[j]);
        sparse_bad += !same;

        // Scores vs independent reference (only for a subset in the random mode to bound CPU time; all in ties).
        if (ties) {
            for (size_t g = 0; g < n_c; ++g) tie_bad += (sr[g] != 0.0f);
        } else if ((p & 3u) == 3u || p % 17 == 0) {
            double rowmax = 1e-3;
            std::vector<double> rs(n_c);
            for (size_t g = 0; g < n_c; ++g) {
                rs[g]  = qsa_score(R, p, g);
                rowmax = std::max(rowmax, std::fabs(rs[g]));
            }
            for (size_t g = 0; g < n_c; ++g) as.ok(std::fabs(static_cast<double>(sr[g]) - rs[g]) <= 1e-2 * rowmax + 1e-4, p * maxg + g,
                                                   static_cast<double>(sr[g]), rs[g]);
        }
    }
    as.finish();
    CHECK(dense_bad == 0);
    CHECK(struct_bad == 0);
    CHECK(sparse_bad == 0);
    CHECK(tie_bad == 0);
    CHECK(n_sparse == T - kQ4QsaMaxSelected && forced_cases > 0 && tail_cases > 0);
    std::printf("       tokens: dense_bad=%zu sparse=%zu (forced-complete %zu, tail %zu) struct_bad=%zu rank_bad=%zu tie_bad=%zu\n",
                dense_bad, n_sparse, forced_cases, tail_cases, struct_bad, sparse_bad, tie_bad);

    if (ties) {
        // Exact CPU-side tie expectation for two concrete positions: lowest group indices win.
        for (const size_t p : {size_t(2299), size_t(2300)}) {
            const bool forced = (p % 4 == 3);
            const size_t n_c  = (p + 1) / 4;
            std::vector<int32_t> want;
            if (forced) {
                for (int32_t g = 0; g < 511; ++g)
                    for (int32_t i = 0; i < 4; ++i) want.push_back(4 * g + i);
                for (int32_t i = 0; i < 4; ++i) want.push_back(static_cast<int32_t>(4 * (n_c - 1)) + i);
            } else {
                for (int32_t g = 0; g < 512; ++g)
                    for (int32_t i = 0; i < 4; ++i) want.push_back(4 * g + i);
                for (size_t tkn = 4 * n_c; tkn <= p; ++tkn) want.push_back(static_cast<int32_t>(tkn));
            }
            bool same = cnt[p] == static_cast<int32_t>(want.size());
            for (size_t j = 0; same && j < want.size(); ++j) same = (sel[p * kSelStride + j] == want[j]);
            CHECK(same);
            std::printf("  ok   all-tie p=%zu selects groups 0..%d%s (lowest index wins)\n", p, forced ? 510 : 511,
                        forced ? " + forced current group" : " + tail");
        }
    }
}

// Regression: every verify row with pos % 4 != 3 must be stashed into the QSA pending ring, so that a partial
// commit (+ ring repair of [0, old_len % 4)) followed by decode is bit-identical to purely sequential decode.
void test_qsa_verify_pending_ring() {
    std::printf("[5e] QSA verify pending ring: partial commit + repair + decode == sequential (L%%4 = 0 and 1)\n");
    Rng r(540);
    const QsaDims qd{};
    constexpr size_t maxg = 16, kPend = 1024, kEntry = 256;
    const auto qlw = uni_bf16(r, 128, -0.5, 0.5), klw = uni_bf16(r, 128, -0.5, 0.5);
    auto dqlw = dup(qlw), dklw = dup(klw);

    struct Last {
        std::vector<uint16_t> iq, ik;
        std::vector<int32_t> sel;
        int32_t cnt = 0;
    };
    // One ragged launch of rows.size() consecutive tokens (slot 0) starting at pos0; returns the last row's outputs.
    auto step = [&](DeviceBuffer& dpend, DeviceBuffer& dgroups, int32_t pos0, const std::vector<const uint16_t*>& rows) {
        const size_t T = rows.size();
        std::vector<uint16_t> in;
        for (const uint16_t* p : rows) in.insert(in.end(), p, p + 640);
        std::vector<int32_t> pos(T);
        for (size_t i = 0; i < T; ++i) pos[i] = pos0 + static_cast<int32_t>(i);
        auto diqk = dup(in);
        QsaBuffers bufs;
        bufs.ik_pending = SlotStateView{dpend.view(), kPend};
        bufs.ik_groups  = SlotStateView{dgroups.view(), maxg * 256};
        bufs.max_groups = static_cast<uint32_t>(maxg);
        auto diq = dalloc(T * 4 * 128 * 2), dik = dalloc(T * 128 * 2), dscores = dalloc(T * maxg * 4);
        auto dsel = dalloc(T * kSelStride * 4), dcnt = dalloc(T * 4);
        auto b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
        CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                             dik.view(), dscores.view(), dsel.view(), dcnt.view()));
        sync();
        Last o;
        const auto iq = dl<uint16_t>(diq.view(), T * 512), ik = dl<uint16_t>(dik.view(), T * 128);
        const auto sel = dl<int32_t>(dsel.view(), T * kSelStride), cnt = dl<int32_t>(dcnt.view(), T);
        o.iq.assign(iq.end() - 512, iq.end());
        o.ik.assign(ik.end() - 128, ik.end());
        o.sel.assign(sel.end() - static_cast<long>(kSelStride), sel.end());
        o.cnt = cnt.back();
        return o;
    };

    for (const int L : {8, 9}) {
        const int last = L + 3; // verify window [L, L + 3]
        const auto iqk  = rand_bf16(r, static_cast<size_t>(last + 1) * 640, 1.2);
        const auto junk = rand_bf16(r, 4 * 640, 1.2); // rejected rows carry different tokens
        std::vector<const uint16_t*> pre;
        for (int p = 0; p < L; ++p) pre.push_back(&iqk[static_cast<size_t>(p) * 640]);

        auto sp = dalloc(kPend), sg = dalloc(maxg * 256);
        step(sp, sg, 0, pre);
        Last ref;
        for (int p = L; p <= last; ++p) ref = step(sp, sg, p, {&iqk[static_cast<size_t>(p) * 640]});
        const auto ref_groups = dl<uint16_t>(sg.view(), maxg * 128);
        CHECK(ref.cnt == last + 1);

        for (int kept = 1; kept <= 4; ++kept) {
            const std::string tag = " L=" + std::to_string(L) + " rows_kept=" + std::to_string(kept);
            auto vp = dalloc(kPend), vg = dalloc(maxg * 256);
            step(vp, vg, 0, pre);
            const auto backup = dl<uint8_t>(vp.view(), kPend);
            std::vector<const uint16_t*> vrows;
            for (int j = 0; j < 4; ++j)
                vrows.push_back(j < kept ? &iqk[static_cast<size_t>(L + j) * 640] : &junk[static_cast<size_t>(j) * 640]);
            Last cur = step(vp, vg, L, vrows);
            if ((L + kept) / 4 == L / 4 && L % 4 != 0) { // group did not complete: restore committed ring entries
                auto pend = dl<uint8_t>(vp.view(), kPend);
                std::memcpy(pend.data(), backup.data(), static_cast<size_t>(L % 4) * kEntry);
                upload_bytes(vp.view(), pend.data(), kPend);
            }
            for (int p = L + kept; p <= last; ++p) cur = step(vp, vg, p, {&iqk[static_cast<size_t>(p) * 640]});
            const auto groups = dl<uint16_t>(vg.view(), maxg * 128);
            check_bits(("qsa verify ring: ik_groups" + tag).c_str(), groups.data(), ref_groups.data(), groups.size() * 2);
            check_bits(("qsa verify ring: final iq_out" + tag).c_str(), cur.iq.data(), ref.iq.data(), cur.iq.size() * 2);
            check_bits(("qsa verify ring: final ik_out" + tag).c_str(), cur.ik.data(), ref.ik.data(), cur.ik.size() * 2);
            CHECK(cur.cnt == ref.cnt);
            check_bits(("qsa verify ring: final selection" + tag).c_str(), cur.sel.data(), ref.sel.data(),
                       static_cast<size_t>(ref.cnt) * 4);
        }
    }
}

void test_gqa_sparse_large() {
    std::printf("[5d] GQA paged attention over explicit sparse lists (positions up to 2303, multi-page)\n");
    Rng r(530);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim, NPOS = 2304;
    const uint32_t max_pages = 9;
    const auto kinit = rand_bf16(r, static_cast<size_t>(max_pages) * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, static_cast<size_t>(max_pages) * kPageElems, 1.0);
    KvDev kv = make_kv(1, max_pages, &kinit, &vinit);
    const std::vector<int32_t> pos = {2303, 2050, 5};
    const size_t T = pos.size();
    std::vector<std::vector<int32_t>> lists(T);
    for (int32_t p = 0; p <= 2303; ++p)
        if (r.uni() < 0.3) lists[0].push_back(p);
    lists[0].push_back(2303);
    lists[0].erase(std::unique(lists[0].begin(), lists[0].end()), lists[0].end());
    for (int32_t p = 0; p <= 2050; ++p) lists[1].push_back(p);
    lists[2] = {2, 5};
    std::vector<int32_t> sel(T * kSelStride, 0), cnt(T);
    for (size_t t = 0; t < T; ++t) {
        cnt[t] = static_cast<int32_t>(lists[t].size());
        std::copy(lists[t].begin(), lists[t].end(), sel.begin() + static_cast<long>(t * kSelStride));
    }
    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    auto dq = dup(q), dgate = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
    auto dout = dalloc(T * nq * HD * 2), dense = dalloc(T * nq * HD * 2);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dense.view()));
    sync();
    const auto o = dl<uint16_t>(dout.view(), T * nq * HD), od = dl<uint16_t>(dense.view(), T * nq * HD);
    std::vector<double> kd, vd;
    kv_dense(kv, kinit, vinit, NPOS, kd, vd);
    const auto qd_ = dec(q), gd_ = dec(gate);
    Acc asp("gqa sparse list vs FP64 (700-token random list, [0,2050], {2,5})"), ade("gqa dense entry vs FP64 (L=2304, 2051, 6)");
    std::vector<double> ref(nq * HD);
    for (size_t t = 0; t < T; ++t) {
        attn_ref(&qd_[t * nq * HD], &gd_[t * nq * HD], kd, vd, lists[t], nq, ref.data());
        for (size_t i = 0; i < nq * HD; ++i) asp.bf(o[t * nq * HD + i], ref[i], t * nq * HD + i, 3e-3);
        std::vector<int32_t> full(static_cast<size_t>(pos[t]) + 1);
        std::iota(full.begin(), full.end(), 0);
        attn_ref(&qd_[t * nq * HD], &gd_[t * nq * HD], kd, vd, full, nq, ref.data());
        for (size_t i = 0; i < nq * HD; ++i) ade.bf(od[t * nq * HD + i], ref[i], t * nq * HD + i, 3e-3);
    }
    asp.finish();
    ade.finish();
    check_bits("gqa sparse [0,2050] == dense (token 1)", &o[1 * nq * HD], &od[1 * nq * HD], nq * HD * 2);
}

// ============================================================================
// 6. MoE
// ============================================================================
void test_topk(uint32_t E, bool norm) {
    const std::string tag = " E=" + std::to_string(E) + (norm ? " norm" : " raw");
    std::printf("[6a] MoE top-k softmax%s\n", tag.c_str());
    Rng r(600 + E + (norm ? 1 : 0));
    const size_t T = 6, K = kQ4MoeTopk;
    std::vector<float> lg(T * E);
    for (size_t t = 0; t < 3; ++t)
        for (uint32_t e = 0; e < E; ++e) lg[t * E + e] = static_cast<float>(r.gauss() * 2.0);
    for (uint32_t e = 0; e < E; ++e) lg[3 * E + e] = 0.5f;                                          // all tie
    for (uint32_t e = 0; e < E; ++e) lg[4 * E + e] = static_cast<float>(r.gauss() * 0.5 - 3.0);     // 4-way tie at max
    for (const uint32_t e : {5u, 9u, 17u, 40u}) lg[4 * E + e] = 2.0f;
    for (uint32_t e = 0; e < E; ++e) lg[5 * E + e] = static_cast<float>(r.gauss() * 0.5 - 2.0);     // 10-way tie > top-8
    for (const uint32_t e : {3u, 7u, 11u, 13u, 20u, 31u, 32u, 34u, 55u, 62u}) lg[5 * E + e] = 4.0f;
    auto dl_ = dup(lg);
    auto dids = dalloc(T * K * 4), dw = dalloc(T * K * 4);
    CHECK_OK(launch_moe_topk_softmax(*gpu.st, dl_.view(), dids.view(), dw.view(), static_cast<uint32_t>(T), E,
                                     static_cast<uint32_t>(K), norm));
    sync();
    const auto ids = dl<int32_t>(dids.view(), T * K);
    const auto w   = dl<float>(dw.view(), T * K);
    size_t id_bad = 0;
    Acc aw("topk weights" + tag);
    for (size_t t = 0; t < T; ++t) {
        std::vector<uint32_t> ord(E);
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return lg[t * E + a] > lg[t * E + b]; });
        double mx = -1e300;
        for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, static_cast<double>(lg[t * E + e]));
        double den = 0;
        for (uint32_t e = 0; e < E; ++e) den += std::exp(static_cast<double>(lg[t * E + e]) - mx);
        double sum_top = 0;
        for (size_t k = 0; k < K; ++k) sum_top += std::exp(static_cast<double>(lg[t * E + ord[k]]) - mx) / den;
        for (size_t k = 0; k < K; ++k) {
            id_bad += (ids[t * K + k] != static_cast<int32_t>(ord[k]));
            const double p = std::exp(static_cast<double>(lg[t * E + ord[k]]) - mx) / den;
            aw.f32(w[t * K + k], norm ? p / sum_top : p, t * K + k, 2e-5, 1e-8);
        }
    }
    CHECK(id_bad == 0);
    std::printf("  ok   topk ids exact incl. ties -> lowest expert id (bad=%zu)\n", id_bad);
    aw.finish();
    // Concrete tie expectations.
    CHECK(ids[3 * K + 0] == 0 && ids[3 * K + 7] == 7);
    CHECK(ids[4 * K + 0] == 5 && ids[4 * K + 1] == 9 && ids[4 * K + 2] == 17 && ids[4 * K + 3] == 40);
    CHECK(ids[5 * K + 0] == 3 && ids[5 * K + 7] == 34);
}

struct MoeW {
    std::vector<uint8_t> gw, uw, dw;
    std::vector<float> gs, us, ds;
};
std::vector<uint8_t> gen_fp8(Rng& r, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& c : v) {
        const uint32_t e = r.below(10), m = r.below(8), s = r.below(2);
        c = static_cast<uint8_t>((s << 7) | (e << 3) | m); // E <= 9: never the NaN code
    }
    return v;
}
std::vector<float> gen_scales(Rng& r, size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(0.002 + 0.008 * r.uni());
    return v;
}

void moe_routed_ref(const MoeW& W, const double* lut, size_t H, size_t I, const double* x, const int32_t* ids, const float* wt,
                    double* out) {
    const size_t HB = H / 128, IB = I / 128;
    std::vector<double> mid(I);
    std::fill(out, out + H, 0.0);
    for (size_t k = 0; k < kQ4MoeTopk; ++k) {
        const size_t e = static_cast<size_t>(ids[k]);
        for (size_t n = 0; n < I; ++n) {
            double g = 0, u = 0;
            for (size_t kb = 0; kb < HB; ++kb) {
                double bg = 0, bu = 0;
                for (size_t j = 0; j < 128; ++j) {
                    const size_t kk = kb * 128 + j;
                    bg += lut[W.gw[(e * I + n) * H + kk]] * x[kk];
                    bu += lut[W.uw[(e * I + n) * H + kk]] * x[kk];
                }
                g += bg * static_cast<double>(W.gs[(e * IB + n / 128) * HB + kb]);
                u += bu * static_cast<double>(W.us[(e * IB + n / 128) * HB + kb]);
            }
            mid[n] = rb(silu(g) * u);
        }
        for (size_t h = 0; h < H; ++h) {
            double acc = 0;
            for (size_t nb = 0; nb < IB; ++nb) {
                double bsum = 0;
                for (size_t j = 0; j < 128; ++j) bsum += lut[W.dw[(e * H + h) * I + nb * 128 + j]] * mid[nb * 128 + j];
                acc += bsum * static_cast<double>(W.ds[(e * HB + h / 128) * IB + nb]);
            }
            out[h] += static_cast<double>(wt[k]) * acc;
        }
    }
}

void test_moe_routed() {
    std::printf("[6b] MoE FP8 128x128 routed experts (E4M3FN, I_local=256): T=1, 4, 32\n");
    Rng r(610);
    const size_t E = 16, H = kQ4Hidden, I = 256, K = kQ4MoeTopk;
    MoeW W;
    W.gw = gen_fp8(r, E * I * H);
    W.uw = gen_fp8(r, E * I * H);
    W.dw = gen_fp8(r, E * H * I);
    W.gs = gen_scales(r, E * (I / 128) * (H / 128));
    W.us = gen_scales(r, E * (I / 128) * (H / 128));
    W.ds = gen_scales(r, E * (H / 128) * (I / 128));
    double lut[256];
    for (int c = 0; c < 256; ++c) lut[c] = fp8_dec(static_cast<uint8_t>(c));
    auto dgw = dup(W.gw), duw = dup(W.uw), ddw = dup(W.dw), dgs = dup(W.gs), dus = dup(W.us), dds = dup(W.ds);
    MoeFp8Experts ex;
    ex.gate_w = dgw.view();
    ex.gate_s = dgs.view();
    ex.up_w = duw.view();
    ex.up_s = dus.view();
    ex.down_w = ddw.view();
    ex.down_s = dds.view();
    ex.num_experts = static_cast<uint32_t>(E);
    ex.hidden = static_cast<uint32_t>(H);
    ex.inter = static_cast<uint32_t>(I);

    const size_t TMAX = 32;
    const auto x = rand_bf16(r, TMAX * H, 1.0);
    std::vector<int32_t> ids(TMAX * K);
    std::vector<float> wt(TMAX * K);
    for (size_t t = 0; t < TMAX; ++t) {
        std::vector<int32_t> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t i = E - 1; i > 0; --i) std::swap(perm[i], perm[r.below(static_cast<uint32_t>(i + 1))]);
        double sum = 0;
        for (size_t k = 0; k < K; ++k) {
            ids[t * K + k] = perm[k];
            wt[t * K + k]  = static_cast<float>(0.05 + r.uni());
            sum += wt[t * K + k];
        }
        for (size_t k = 0; k < K; ++k) wt[t * K + k] = static_cast<float>(wt[t * K + k] / sum);
    }
    auto dx = dup(x), dids = dup(ids), dwt = dup(wt);

    auto run = [&](size_t row0, size_t T, std::vector<float>& out) {
        auto dout = dalloc(T * H * 4);
        auto ws   = dalloc(moe_routed_workspace_bytes(static_cast<uint32_t>(T), static_cast<uint32_t>(K), static_cast<uint32_t>(I)));
        CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(row0 * H * 2, T * H * 2), dids.view(row0 * K * 4, T * K * 4),
                                       dwt.view(row0 * K * 4, T * K * 4), ex, dout.view(), ws.view(), static_cast<uint32_t>(T)));
        sync();
        out = dl<float>(dout.view(), T * H);
    };
    std::vector<float> o32, o4, o1;
    run(0, 32, o32);
    run(0, 4, o4);

    // CPU reference for all 32 rows.
    std::vector<double> ref(TMAX * H), xd(H);
    for (size_t t = 0; t < TMAX; ++t) {
        for (size_t i = 0; i < H; ++i) xd[i] = static_cast<double>(b2f(x[t * H + i]));
        moe_routed_ref(W, lut, H, I, xd.data(), &ids[t * K], &wt[t * K], &ref[t * H]);
    }
    auto check_rows = [&](const char* name, const std::vector<float>& o, size_t T) {
        Acc a(name);
        double worst_rel = 0;
        for (size_t t = 0; t < T; ++t) {
            const double rl = rel_l2(&o[t * H], &ref[t * H], H);
            worst_rel = std::max(worst_rel, rl);
            double mx = 1e-6;
            for (size_t i = 0; i < H; ++i) mx = std::max(mx, std::fabs(ref[t * H + i]));
            for (size_t i = 0; i < H; ++i)
                a.ok(std::isfinite(o[t * H + i]) && std::fabs(static_cast<double>(o[t * H + i]) - ref[t * H + i]) <= 1e-2 * mx + 1e-6,
                     t * H + i, static_cast<double>(o[t * H + i]), ref[t * H + i]);
        }
        a.finish();
        std::printf("       %s worst-row rel L2 %.3g\n", name, worst_rel);
        CHECK(worst_rel <= 3e-3);
    };
    check_rows("routed prefill T=32 vs FP64", o32, 32);
    check_rows("routed T=4 vs FP64", o4, 4);
    check_bits("routed rows_exact T=4 vs T=32 (rows 0..3)", o4.data(), o32.data(), 4 * H * 4);
    for (size_t t = 0; t < 4; ++t) {
        run(t, 1, o1);
        const std::string nm = "routed rows_exact T=1 vs T=4, row " + std::to_string(t);
        check_bits(nm.c_str(), o1.data(), &o4[t * H], H * 4);
    }
    {
        std::vector<float> o1b;
        run(0, 1, o1b);
        check_rows("routed T=1 vs FP64", o1b, 1);
    }
}

void test_moe_shared() {
    std::printf("[6c] MoE shared expert + sigmoid gate + routed combine\n");
    Rng r(620);
    const size_t H = kQ4Hidden, I = 256, T = 4;
    const auto gw = rand_bf16(r, I * H, 0.05), uw = rand_bf16(r, I * H, 0.05), dw = rand_bf16(r, H * I, 0.1);
    const auto gi = rand_bf16(r, H, 0.05);
    auto dgw = dup(gw), duw = dup(uw), ddw = dup(dw), dgi = dup(gi);
    MoeSharedExpert sh;
    sh.gate_w = dgw.view();
    sh.up_w = duw.view();
    sh.down_w = ddw.view();
    sh.gate_inp = dgi.view();
    sh.hidden = static_cast<uint32_t>(H);
    sh.inter = static_cast<uint32_t>(I);
    const auto x = rand_bf16(r, T * H, 1.0);
    std::vector<float> routed(T * H);
    for (auto& v : routed) v = static_cast<float>(r.gauss() * 0.5);
    auto dx = dup(x), drt = dup(routed);

    // Reference for the shared branch per token.
    const auto gwd = dec(gw), uwd = dec(uw), dwd = dec(dw), gid = dec(gi);
    std::vector<double> shared(T * H);
    std::vector<double> mid(I);
    for (size_t t = 0; t < T; ++t) {
        double gate = 0;
        for (size_t i = 0; i < H; ++i) gate += gid[i] * static_cast<double>(b2f(x[t * H + i]));
        gate = sigm(gate);
        for (size_t n = 0; n < I; ++n) {
            double g = 0, u = 0;
            for (size_t i = 0; i < H; ++i) {
                const double xv = static_cast<double>(b2f(x[t * H + i]));
                g += gwd[n * H + i] * xv;
                u += uwd[n * H + i] * xv;
            }
            mid[n] = rb(silu(g) * u);
        }
        for (size_t h = 0; h < H; ++h) {
            double acc = 0;
            for (size_t n = 0; n < I; ++n) acc += dwd[h * I + n] * mid[n];
            shared[t * H + h] = gate * acc;
        }
    }

    auto ws = dalloc(moe_shared_workspace_bytes(static_cast<uint32_t>(T), static_cast<uint32_t>(I)));
    // (1) F32 out, routed provided
    auto o_f32 = dalloc(T * H * 4);
    CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, drt.view(), o_f32.view(), Q4DType::F32, ws.view(), static_cast<uint32_t>(T)));
    // (2) BF16 out
    auto o_bf = dalloc(T * H * 2);
    CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, drt.view(), o_bf.view(), Q4DType::BF16, ws.view(), static_cast<uint32_t>(T)));
    // (3) routed empty => 0
    auto o_nr = dalloc(T * H * 4);
    CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, DeviceView{}, o_nr.view(), Q4DType::F32, ws.view(), static_cast<uint32_t>(T)));
    // (4) in-place F32 (out aliases routed)
    auto drt2 = dup(routed);
    CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, drt2.view(), drt2.view(), Q4DType::F32, ws.view(), static_cast<uint32_t>(T)));
    sync();
    const auto f32 = dl<float>(o_f32.view(), T * H);
    const auto bf = dl<uint16_t>(o_bf.view(), T * H);
    const auto nr = dl<float>(o_nr.view(), T * H), al = dl<float>(drt2.view(), T * H);
    Acc a1("shared_combine F32 out"), a2("shared_combine BF16 out"), a3("shared_combine routed=empty"), a4("shared_combine in-place F32");
    for (size_t i = 0; i < T * H; ++i) {
        const double ref = static_cast<double>(routed[i]) + shared[i];
        a1.f32(f32[i], ref, i, 1e-4, 2e-5);
        a2.bf(bf[i], ref, i, 3e-3);
        a3.f32(nr[i], shared[i], i, 1e-4, 2e-5);
        a4.f32(al[i], ref, i, 1e-4, 2e-5);
    }
    a1.finish();
    a2.finish();
    a3.finish();
    a4.finish();

    // rows_exact: single-row launches reproduce the 4-row launch bit-for-bit.
    for (size_t t = 0; t < T; ++t) {
        auto ws1 = dalloc(moe_shared_workspace_bytes(1, static_cast<uint32_t>(I)));
        auto o1 = dalloc(H * 4);
        CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(t * H * 2, H * 2), sh, drt.view(t * H * 4, H * 4), o1.view(),
                                           Q4DType::F32, ws1.view(), 1));
        sync();
        const auto h1 = dl<float>(o1.view(), H);
        const std::string nm = "shared_combine rows_exact T=1 vs T=4, row " + std::to_string(t);
        check_bits(nm.c_str(), h1.data(), &f32[t * H], H * 4);
    }
}

} // namespace

int main() {
    // ---- device bring-up: skip (exit 0) ONLY when no GPU can be opened ----
    Status st = HipDevice::create(0, kPinnedCap, &gpu.dev);
    if (!st.ok() || !gpu.dev) {
        std::printf("SKIP: no GPU device available (%s)\n", st.message.c_str());
        return 0;
    }
    gpu.st = &gpu.dev->compute_stream();
    st = PinnedPool::create(kPinnedCap, &gpu.pool);
    if (!st.ok()) {
        std::fprintf(stderr, "FATAL: PinnedPool::create failed: %s\n", st.message.c_str());
        return 1;
    }
    st = gpu.pool->alloc(kChunk, &gpu.stage);
    if (!st.ok() || !gpu.stage.valid()) {
        std::fprintf(stderr, "FATAL: pinned staging alloc failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("test_qwen4_kernels_gpu: device '%s' (%s)\n", gpu.dev->caps().name.c_str(), gpu.dev->caps().gcn_arch_name.c_str());

    test_rmsnorm();
    test_mhc();
    test_ple_fp8();
    test_ple_gate();
    test_ple_conv();
    test_gdn_conv();
    test_gdn_recurrent();
    test_gdn_chunk();
    test_gqa_rope();
    test_qsa_gqa_small(16);
    test_qsa_gqa_small(70);
    test_qsa_large(false);
    test_qsa_large(true);
    test_qsa_verify_pending_ring();
    test_gqa_sparse_large();
    test_topk(256, true);
    test_topk(64, true);
    test_topk(256, false);
    test_moe_routed();
    test_moe_shared();

    gpu.stage.reset();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_qwen4_kernels_gpu: FAILED\n");
        return 1;
    }
    std::printf("test_qwen4_kernels_gpu: PASSED\n");
    return 0;
}
