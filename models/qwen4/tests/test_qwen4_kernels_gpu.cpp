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
//      rows_exact (R=1 vs R=4, spec-verify and batched forms), chunk-64 prefill (parallel two-pass + single-pass ref) vs recurrent (T=1..256, ragged batch).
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
#include "../src/qwen4_dflash.hpp"
#include "dense_gemv.hpp"
#include "dflash_launchers.hpp"
#include "fitq_head_screen.hpp"
#include "fitq_launchers.hpp"
#include "fitq_p30_decode.hpp"
#include "fitq_wmma_p30.hpp"
#include "fitq_wmma_tiles.hpp"
#include "p2p_allreduce.hpp"
#include "magneto/fitq.hpp"
#include "qwen4/weights_fitq.hpp"

#include "armature/kv_quant.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace magneto::kernels {
void fitq_set_p8_rot128_sp_override_for_test(int mode);
} // namespace magneto::kernels

namespace magneto::qwen4 {
void hc_set_t1_vec16_override_for_test(int mode);
void hc_set_i8_wmma_hilo_override_for_test(int mode);
void shared_set_t1_opt_override_for_test(int mode);
void hc_set_x_mtile_override_for_test(int mode);
void hc_set_bm64_override_for_test(int mode);
void hc_set_f16_wmma_override_for_test(int mode);
void hc_set_fuse_write_norm_override_for_test(int mode);
void hc_set_int8_direct_override_for_test(int mode);
void qwen4_hc_set_bf16_fused_p30_override_for_test(int mode) noexcept;
void hc_set_norm_x_override_for_test(int mode);
void qsa_set_7b_opt_override_for_test(int mode);
void gqa_wmma_set_7b_opt_override_for_test(int mode);
void gqa_wmma_set_w5_opt_override_for_test(int mode);
void gqa_wmma_set_9c_sq_lds_override_for_test(int mode);
void gqa_wmma_set_9d_qcache_override_for_test(int mode);
void gdn_wmma_set_fp16_override_for_test(int mode);
void gdn_wmma_set_fp16_rc_override_for_test(int mode);
void gdn_set_256wg_override_for_test(int mode);
void gdn_wmma_set_fast_prefill_override_for_test(int mode);
void gdn_wmma_set_subchunk_override_for_test(int tokens);
} // namespace magneto::qwen4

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
void hc_reference(size_t T, size_t H, size_t HC, size_t LR, const std::vector<uint16_t>& h,
                  const std::vector<double>& nw, const std::vector<float>& wd, const std::vector<float>& wu,
                  const std::vector<float>& wi, std::vector<double>& x_out, std::vector<double>& inj_out) {
    const size_t N = HC * H;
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
    hc_reference(T, H, HC, LR, h, nwd, wdf, wuf, wif, xr, injr);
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

    // --- Class X (rows_exact = true, default): R in {1, 4, 16}; row t of an R-row launch == the T = 1 launch of
    //     that row, bit for bit (x, inj and the exit mixer), plus accuracy vs the FP64 reference. ---
    //     R = 17 / 33 exercise partial tail tiles, R = 33 / 128 multi-tile grid.y > 1 (16 tokens per tile). ---
    for (const size_t R : {size_t(1), size_t(4), size_t(16), size_t(17), size_t(33), size_t(128)}) {
        const auto hR = rand_bf16(r, R * N, 1.5);
        auto dhR = dup(hR);
        auto dxR = dalloc(R * H * 2), dinjR = dalloc(R * HC * 4), dxmR = dalloc(R * H * 2);
        auto wsR = dalloc(hc_workspace_bytes(static_cast<uint32_t>(R)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, dhR.view(), dxR.view(), dinjR.view(), wsR.view(), static_cast<uint32_t>(R)));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhR.view(), dxmR.view(), wsR.view(), static_cast<uint32_t>(R)));
        sync();
        const auto xR = dl<uint16_t>(dxR.view(), R * H), xmR = dl<uint16_t>(dxmR.view(), R * H);
        const auto injR = dl<float>(dinjR.view(), R * HC);
        std::vector<double> xrR, injrR;
        hc_reference(R, H, HC, LR, hR, nwd, wdf, wuf, wif, xrR, injrR);
        const std::string rtag = " [X R=" + std::to_string(R) + "]";
        Acc ax(("hc_read x" + rtag).c_str()), ai(("hc_read inj" + rtag).c_str());
        for (size_t i = 0; i < R * H; ++i) ax.bf(xR[i], xrR[i], i, 2e-3);
        for (size_t i = 0; i < R * HC; ++i) ai.f32(injR[i], injrR[i], i, 1e-4, 1e-6);
        ax.finish();
        ai.finish();
        auto ws1 = dalloc(hc_workspace_bytes(1));
        for (size_t t = 0; t < R; ++t) {
            auto dh1 = dalloc(N * 2, false);
            upload_bytes(dh1.view(), &hR[t * N], N * 2);
            auto dx1 = dalloc(H * 2), dinj1 = dalloc(HC * 4), dxm1 = dalloc(H * 2);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws1.view(), 1));
            sync();
            const auto x1 = dl<uint16_t>(dx1.view(), H), xm1 = dl<uint16_t>(dxm1.view(), H);
            const auto inj1 = dl<float>(dinj1.view(), HC);
            const std::string tag = rtag + " row " + std::to_string(t);
            check_bits(("hc_read class X x" + tag).c_str(), x1.data(), &xR[t * H], H * 2);
            check_bits(("hc_read class X inj" + tag).c_str(), inj1.data(), &injR[t * HC], HC * 4);
            check_bits(("hc_mixer class X x" + tag).c_str(), xm1.data(), &xmR[t * H], H * 2);
        }
    }

    // --- Class F (prefill, hipBLASLt hi/lo split GEMMs): T in {16, 64, 257}, vs FP64 reference ---
    HipBlasLtContext& blt = gpu.dev->blaslt();
    CHECK(!hc_class_f_supported(15, kQ4Hidden, HC, LR));  // below one WMMA-sized tile: prefill glue stays on Class X
    CHECK(hc_class_f_supported(16, kQ4Hidden, HC, LR));
    for (const size_t Tf : {size_t(16), size_t(32), size_t(64), size_t(256), size_t(257), size_t(300)}) {
        const auto hF = rand_bf16(r, Tf * N, 1.5);
        auto dhF = dup(hF);
        auto dxF = dalloc(Tf * H * 2), dinjF = dalloc(Tf * HC * 4), dxmF = dalloc(Tf * H * 2);
        auto dxF2 = dalloc(Tf * H * 2), dinjF2 = dalloc(Tf * HC * 4);
        auto wsF = dalloc(hc_class_f_workspace_bytes(static_cast<uint32_t>(Tf)));
        const auto tf = static_cast<uint32_t>(Tf);
        CHECK(hc_class_f_workspace_bytes(tf) >= hc_workspace_bytes(tf));
        CHECK_OK(launch_hc_read_f(*gpu.st, blt, hw, dhF.view(), dxF.view(), dinjF.view(), wsF.view(), tf));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, blt, hw, dhF.view(), dxmF.view(), wsF.view(), tf));
        CHECK_OK(launch_hc_read_f(*gpu.st, blt, hw, dhF.view(), dxF2.view(), dinjF2.view(), wsF.view(), tf));
        sync();
        const auto xF = dl<uint16_t>(dxF.view(), Tf * H), xmF = dl<uint16_t>(dxmF.view(), Tf * H);
        const auto xF2 = dl<uint16_t>(dxF2.view(), Tf * H);
        const auto injF = dl<float>(dinjF.view(), Tf * HC), injF2 = dl<float>(dinjF2.view(), Tf * HC);
        std::vector<double> xrF, injrF;
        hc_reference(Tf, H, HC, LR, hF, nwd, wdf, wuf, wif, xrF, injrF);
        // x is BF16: compare against the FP64 reference rounded to BF16 (a 1-ulp tie flip is the only legal difference).
        double nx = 0, dx = 0, nm = 0, dm = 0, ni = 0, di = 0;
        size_t flips = 0;
        for (size_t i = 0; i < Tf * H; ++i) {
            const double rr = static_cast<double>(b2f(f2b(static_cast<float>(xrF[i]))));
            const double gx = static_cast<double>(b2f(xF[i])), gm = static_cast<double>(b2f(xmF[i]));
            nx += rr * rr;
            dx += (gx - rr) * (gx - rr);
            nm += rr * rr;
            dm += (gm - rr) * (gm - rr);
            flips += xF[i] != f2b(static_cast<float>(xrF[i]));
        }
        for (size_t i = 0; i < Tf * HC; ++i) {
            ni += injrF[i] * injrF[i];
            di += (static_cast<double>(injF[i]) - injrF[i]) * (static_cast<double>(injF[i]) - injrF[i]);
        }
        const double rx = std::sqrt(dx / nx), rm = std::sqrt(dm / nm), ri = std::sqrt(di / ni);
        std::printf("  hc Class F T=%zu: rel_l2 x=%.3e (bf16 flips %zu / %zu) mixer x=%.3e inj=%.3e\n", Tf, rx, flips,
                    Tf * H, rm, ri);
        CHECK(ri <= 1e-5);
        const double hc_tol = (Tf >= 256u) ? 1.5e-3 : 2e-4;
        CHECK(rx <= hc_tol && rm <= hc_tol);  // T>=256 defaults to FP16 WMMA (~7e-4); T<256 uses BF16 WMMA (~6e-5)
        CHECK(std::memcmp(xF.data(), xF2.data(), Tf * H * 2) == 0);   // deterministic
        CHECK(std::memcmp(injF.data(), injF2.data(), Tf * HC * 4) == 0);

        // Prove dispatch really ran WMMA (T >= 16): the result must differ from the strict Class X output
        // in at least one element (it cannot be a silent fallback), while staying within the tolerances above.
        if (Tf <= 64) {
            auto dxX = dalloc(Tf * H * 2), dinjX = dalloc(Tf * HC * 4), dxmX = dalloc(Tf * H * 2);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dhF.view(), dxX.view(), dinjX.view(), wsF.view(), tf));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhF.view(), dxmX.view(), wsF.view(), tf));
            sync();
            const auto xX = dl<uint16_t>(dxX.view(), Tf * H), xmX = dl<uint16_t>(dxmX.view(), Tf * H);
            const auto injX = dl<float>(dinjX.view(), Tf * HC);
            const bool differs = std::memcmp(xF.data(), xX.data(), Tf * H * 2) != 0 ||
                                 std::memcmp(injF.data(), injX.data(), Tf * HC * 4) != 0 ||
                                 std::memcmp(xmF.data(), xmX.data(), Tf * H * 2) != 0;
            std::printf("  hc Class F T=%zu differs from Class X (WMMA ran): %s\n", Tf, differs ? "yes" : "NO");
            CHECK(differs);
        }
    }

    // T = 15 (below one WMMA tile) never takes Class F: asserted by CHECK(!hc_class_f_supported(15, ...)) above.

    // --- small / unusual template dims: NIT = ceil(hc*H/2048) in {1, 2, 8}, NS = hc in {1, 2, 8}, the generic
    //     fallbacks (lowrank > 256, nit > 8) and Class F -> Class X fallback (lowrank % 16 != 0, hc != 4). ---
    struct Cfg { size_t H, HC, LR; const char* what; };
    const Cfg cfgs[] = {
        {512, 4, 64, "NIT=1 NS=4"},
        {1024, 4, 64, "NIT=2 NS=4"},
        {4096, 4, 64, "NIT=8 NS=4"},
        {2048, 1, 64, "NIT=1 NS=1"},
        {1024, 2, 64, "NIT=1 NS=2"},
        {1024, 8, 64, "NIT=4 NS=8"},
        {1024, 4, 320, "fallback up (lowrank > 256)"},
        {5120, 4, 32, "fallback down (nit = 10 > 8)"},
        {512, 4, 72, "lowrank % 16 != 0 (F -> X)"},
    };
    for (const Cfg& c : cfgs) {
        const size_t cN = c.HC * c.H;
        Rng rc(404 + c.H + c.HC + c.LR);
        const auto cnw = uni_bf16(rc, cN, -0.5, 1.0);
        const auto cwd = rand_bf16(rc, c.LR * cN, 3.0 / std::sqrt(static_cast<double>(cN)));
        const auto cwu = rand_bf16(rc, cN * c.LR, 3.0 / std::sqrt(static_cast<double>(c.LR)));
        const auto cwi = rand_bf16(rc, c.HC * cN, 3.0 / std::sqrt(static_cast<double>(cN)));
        auto c_nw = dup(cnw), c_wd = dup(cwd), c_wu = dup(cwu), c_wi = dup(cwi);
        HcWeights cw;
        cw.norm_w  = c_nw.view();
        cw.w_down  = c_wd.view();
        cw.w_up    = c_wu.view();
        cw.w_inj   = c_wi.view();
        cw.hidden  = static_cast<uint32_t>(c.H);
        cw.hc      = static_cast<uint32_t>(c.HC);
        cw.lowrank = static_cast<uint32_t>(c.LR);
        const auto cnwd = dec(cnw);
        std::vector<float> cwdf(cwd.size()), cwuf(cwu.size()), cwif(cwi.size());
        for (size_t i = 0; i < cwd.size(); ++i) cwdf[i] = b2f(cwd[i]);
        for (size_t i = 0; i < cwu.size(); ++i) cwuf[i] = b2f(cwu[i]);
        for (size_t i = 0; i < cwi.size(); ++i) cwif[i] = b2f(cwi[i]);
        const auto hcc = [&](size_t T) { return hc_workspace_bytes(static_cast<uint32_t>(T), cw.hidden, cw.hc, cw.lowrank); };
        const std::string ctag = std::string(" [") + c.what + "]";
        for (const size_t Tc : {size_t(1), size_t(3), size_t(16)}) {
            const auto hC = rand_bf16(rc, Tc * cN, 1.5);
            auto dhC = dup(hC);
            auto dxC = dalloc(Tc * c.H * 2), dinjC = dalloc(Tc * c.HC * 4), dxmC = dalloc(Tc * c.H * 2);
            auto wsC = dalloc(hcc(Tc));
            const auto tc = static_cast<uint32_t>(Tc);
            CHECK_OK(launch_hc_read(*gpu.st, cw, dhC.view(), dxC.view(), dinjC.view(), wsC.view(), tc, kQ4RmsEps));
            CHECK_OK(launch_hc_mixer(*gpu.st, cw, dhC.view(), dxmC.view(), wsC.view(), tc, kQ4RmsEps));
            sync();
            const auto xC = dl<uint16_t>(dxC.view(), Tc * c.H), xmC = dl<uint16_t>(dxmC.view(), Tc * c.H);
            const auto injC = dl<float>(dinjC.view(), Tc * c.HC);
            std::vector<double> xrC, injrC;
            hc_reference(Tc, c.H, c.HC, c.LR, hC, cnwd, cwdf, cwuf, cwif, xrC, injrC);
            const std::string tg = ctag + " T=" + std::to_string(Tc);
            Acc ax(("hc_read x" + tg).c_str()), am(("hc_mixer x" + tg).c_str()), ai(("hc_read inj" + tg).c_str());
            for (size_t i = 0; i < Tc * c.H; ++i) {
                ax.bf(xC[i], xrC[i], i, 2e-3);
                am.bf(xmC[i], xrC[i], i, 2e-3);
            }
            for (size_t i = 0; i < Tc * c.HC; ++i) ai.f32(injC[i], injrC[i], i, 1e-4, 1e-6);
            ax.finish();
            am.finish();
            ai.finish();
            // Class X row independence: row t alone == row t of the T-row launch.
            if (Tc > 1) {
                auto ws1 = dalloc(hcc(1));
                for (size_t t = 0; t < Tc; ++t) {
                    auto dh1 = dalloc(cN * 2, false);
                    upload_bytes(dh1.view(), &hC[t * cN], cN * 2);
                    auto dx1 = dalloc(c.H * 2), dinj1 = dalloc(c.HC * 4), dxm1 = dalloc(c.H * 2);
                    CHECK_OK(launch_hc_read(*gpu.st, cw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1));
                    CHECK_OK(launch_hc_mixer(*gpu.st, cw, dh1.view(), dxm1.view(), ws1.view(), 1));
                    sync();
                    const std::string rt = tg + " row " + std::to_string(t);
                    check_bits(("hc_read x rows_exact" + rt).c_str(), dl<uint16_t>(dx1.view(), c.H).data(), &xC[t * c.H], c.H * 2);
                    check_bits(("hc_read inj rows_exact" + rt).c_str(), dl<float>(dinj1.view(), c.HC).data(), &injC[t * c.HC], c.HC * 4);
                    check_bits(("hc_mixer x rows_exact" + rt).c_str(), dl<uint16_t>(dxm1.view(), c.H).data(), &xmC[t * c.H], c.H * 2);
                }
            }
            // Class F unsupported geometry (hc != 4 or lowrank % 16 != 0): callers fall back to Class X.
            if (Tc >= 16 && !(c.HC == 4 && c.LR % 16 == 0)) {
                CHECK(!hc_class_f_supported(16, static_cast<uint32_t>(c.H), static_cast<uint32_t>(c.HC), static_cast<uint32_t>(c.LR)));
            }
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

void test_mhc_i8() {
    std::printf("[2b] mHC INT8 shadow quantize + Class X rows_exact + hc_write_vec8 parity\n");
    // [P14] Pin the legacy SIMT rows_exact path (the i8 shadows below are consumed by it, not by the WMMA twin).
    hc_set_wmma_exact_override_for_test(0);
    Rng r(202);
    const size_t H = 2048, HC = 4, LR = 256, N = HC * H;
    const auto nw_b = rand_bf16(r, N, 0.5), wd_b = rand_bf16(r, LR * N, 0.3), wu_b = rand_bf16(r, N * LR, 0.3),
               wi_b = rand_bf16(r, HC * N, 0.3);
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();

    HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                 dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                 uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);
    auto quant_dequant_rows = [](const std::vector<float>& src, size_t rows, size_t cols) {
        std::vector<float> out(rows * cols, 0.0f);
        for (size_t row = 0; row < rows; ++row) {
            float amax = 0.0f;
            for (size_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[row * cols + c]));
            const float scale = amax / 127.0f;
            const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                int q = static_cast<int>(std::nearbyint(src[row * cols + c] * inv));
                q     = std::max(-127, std::min(127, q));
                out[row * cols + c] = static_cast<float>(q) * scale;
            }
        }
        return out;
    };
    const auto wdf_q = quant_dequant_rows(wdf, LR, N);
    const auto wuf_q = quant_dequant_rows(wuf, HC * H, LR);

    for (const size_t R : {size_t(1), size_t(4), size_t(16), size_t(17)}) {
        const auto hR = rand_bf16(r, R * N, 1.5);
        auto dhR = dup(hR);
        auto dxR = dalloc(R * H * 2), dinjR = dalloc(R * HC * 4), dxmR = dalloc(R * H * 2);
        auto wsR = dalloc(hc_workspace_bytes(uint32_t(R), uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, dhR.view(), dxR.view(), dinjR.view(), wsR.view(), uint32_t(R)));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhR.view(), dxmR.view(), wsR.view(), uint32_t(R)));
        sync();
        const auto xR = dl<uint16_t>(dxR.view(), R * H), xmR = dl<uint16_t>(dxmR.view(), R * H);
        const auto injR = dl<float>(dinjR.view(), R * HC);
        std::vector<double> xrR, injrR, xrQ, injrQ;
        hc_reference(R, H, HC, LR, hR, nwd, wdf, wuf, wif, xrR, injrR);
        hc_reference(R, H, HC, LR, hR, nwd, wdf_q, wuf_q, wif, xrQ, injrQ);
        const std::string rtag = " [i8 R=" + std::to_string(R) + "]";
        Acc ax(("hc_i8 x vs i8-deq" + rtag).c_str()), ai(("hc_i8 inj" + rtag).c_str());
        for (size_t i = 0; i < R * H; ++i) ax.bf(xR[i], xrQ[i], i, 1.5e-2);
        for (size_t i = 0; i < R * HC; ++i) ai.f32(injR[i], injrQ[i], i, 1e-4, 1e-6);
        ax.finish();
        ai.finish();
        double num2 = 0.0, den2 = 0.0;
        for (size_t i = 0; i < R * H; ++i) {
            const double d = static_cast<double>(b2f(xR[i])) - xrR[i];
            num2 += d * d;
            den2 += xrR[i] * xrR[i];
        }
        const double rel_l2 = std::sqrt(num2 / std::max(den2, 1e-12));
        CHECK(rel_l2 <= 0.05);
        std::printf("  ok   %-48s rel_l2=%.5f\n", ("hc_i8 x vs bf16" + rtag).c_str(), rel_l2);

        if (R > 1) {
            auto ws1 = dalloc(hc_workspace_bytes(1, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            for (size_t t = 0; t < R; ++t) {
                auto dh1 = dalloc(N * 2, false);
                upload_bytes(dh1.view(), &hR[t * N], N * 2);
                auto dx1 = dalloc(H * 2), dinj1 = dalloc(HC * 4), dxm1 = dalloc(H * 2);
                CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1));
                CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws1.view(), 1));
                sync();
                const auto x1 = dl<uint16_t>(dx1.view(), H), xm1 = dl<uint16_t>(dxm1.view(), H);
                const auto inj1 = dl<float>(dinj1.view(), HC);
                const std::string tag = rtag + " row " + std::to_string(t);
                check_bits(("hc_i8 rows_exact x" + tag).c_str(), x1.data(), &xR[t * H], H * 2);
                check_bits(("hc_i8 rows_exact inj" + tag).c_str(), inj1.data(), &injR[t * HC], HC * 4);
                check_bits(("hc_i8 mixer rows_exact x" + tag).c_str(), xm1.data(), &xmR[t * H], H * 2);
            }
        }
    }
    hc_set_wmma_exact_override_for_test(-1);

    // hc_write_vec8 vs scalar k_hc_write (shifted by +2 bytes to exercise scalar fallback cleanly) -> 0-bit-diff
    {
        const size_t Tw = 17;
        const auto h0 = rand_bf16(r, Tw * N + 2, 1.5), yb = rand_bf16(r, Tw * H + 2, 1.0);
        std::vector<float> yf(Tw * H + 1), inj(Tw * HC);
        for (auto& v : yf) v = static_cast<float>(r.gauss());
        for (auto& v : inj) v = static_cast<float>(r.sym(1.5));
        auto dinj = dup(inj), dyb = dup(yb), dyf = dup(yf);
        auto dh_v = dalloc(Tw * N * 2), dh_s = dalloc(Tw * N * 2 + 4);
        auto dh_vf = dalloc(Tw * N * 2), dh_sf = dalloc(Tw * N * 2 + 4);
        upload_bytes(dh_v.view(), h0.data(), Tw * N * 2);
        upload_bytes(dh_s.view(2, Tw * N * 2), h0.data(), Tw * N * 2);
        upload_bytes(dh_vf.view(), h0.data(), Tw * N * 2);
        upload_bytes(dh_sf.view(2, Tw * N * 2), h0.data(), Tw * N * 2);
        CHECK_OK(launch_hc_write(*gpu.st, dh_v.view(), dyb.view(0, Tw * H * 2), Q4DType::BF16, dinj.view(),
                                 uint32_t(Tw), uint32_t(H), uint32_t(HC)));
        CHECK_OK(launch_hc_write(*gpu.st, dh_s.view(2, Tw * N * 2), dyb.view(0, Tw * H * 2), Q4DType::BF16,
                                 dinj.view(), uint32_t(Tw), uint32_t(H), uint32_t(HC)));
        CHECK_OK(launch_hc_write(*gpu.st, dh_vf.view(), dyf.view(0, Tw * H * 4), Q4DType::F32, dinj.view(),
                                 uint32_t(Tw), uint32_t(H), uint32_t(HC)));
        CHECK_OK(launch_hc_write(*gpu.st, dh_sf.view(2, Tw * N * 2), dyf.view(0, Tw * H * 4), Q4DType::F32,
                                 dinj.view(), uint32_t(Tw), uint32_t(H), uint32_t(HC)));
        sync();
        const auto rv  = dl<uint16_t>(dh_v.view(), Tw * N);
        const auto rs  = dl<uint16_t>(dh_s.view(2, Tw * N * 2), Tw * N);
        const auto rvf = dl<uint16_t>(dh_vf.view(), Tw * N);
        const auto rsf = dl<uint16_t>(dh_sf.view(2, Tw * N * 2), Tw * N);
        check_bits("hc_write_vec8 vs scalar BF16", rv.data(), rs.data(), Tw * N * 2);
        check_bits("hc_write_vec8 vs scalar F32", rvf.data(), rsf.data(), Tw * N * 2);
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
    auto dstate = dalloc(34 * rec);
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
        // (c) one 16-token sequence (k=15 verify window) == 16 chained single-row launches
        {
            const GdnIn in = gdn_gen(r, 16, d);
            const GdnDev dv = gdn_upload(in);
            auto om = dalloc(16 * nv * HD * 2), oc = dalloc(16 * nv * HD * 2);
            std::vector<int32_t> tout_m(16), tout_c(16);
            for (int j = 0; j < 16; ++j) { tout_m[static_cast<size_t>(j)] = 1 + j; }
            auto bm = make_batch({0, 16}, {0}, tout_m, iota_i(16), std::vector<int32_t>(16, 0));
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bm, d, dv, 0, 16, sv, om, 0));
            for (int j = 0; j < 16; ++j) {
                auto bj = make_batch({0, 1}, {j == 0 ? 0 : 16 + j}, {17 + j}, {0}, {0});
                CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bj, d, dv, static_cast<size_t>(j), 1, sv, oc, static_cast<size_t>(j)));
            }
            sync();
            const auto hm = dl<uint16_t>(om.view(), 16 * nv * HD), hc = dl<uint16_t>(oc.view(), 16 * nv * HD);
            check_bits("gdn rows_exact R=16 (one seq) vs 16x R=1: o", hm.data(), hc.data(), hm.size() * 2);
            const auto sm = dl<float>(dstate.view(1 * rec, 16 * rec), 16 * SZ), sc = dl<float>(dstate.view(17 * rec, 16 * rec), 16 * SZ);
            check_bits("gdn rows_exact R=16 (one seq) vs 16x R=1: S per row", sm.data(), sc.data(), sm.size() * 4);
        }
    }
}

void test_gdn_chunk() {
    std::printf("[4c] GDN chunk-64 prefill vs recurrent step\n");
    gdn_wmma_set_fast_prefill_override_for_test(0);
    Rng r(403);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4;
    // Records: 0 init, 1..15 case outputs, 16 sentinel (0xFF), 18..21 in-place, 22..25 in-place / sentinel refs.
    constexpr uint64_t kSent = 16, kX = 18, kRef = 22;
    auto dstate = dalloc(32 * rec);
    const SlotStateView sv{dstate.view(), rec};
    {
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec); // record 0: non-zero initial state
    }
    // Runs the parallel two-pass kernel (workspace sized for the batch, poisoned with NaN bytes) on rows [0, T) of
    // `dv`. The workspace stays alive until the stream has been synchronized.
    auto run_chunk = [&](const BatchDev& b, const GdnDev& dv, size_t T, const DeviceBuffer& o) {
        auto ws = dalloc(gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d), false);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d)));
        const uint64_t qrow = nv * HD * 4, brow = nv * 4;
        const Status st = launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                     dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                     dv.g.view(0, T * brow), sv, o.view(0, T * nv * HD * 2), ws.view());
        sync();
        return st;
    };
    auto to_f = [](const std::vector<uint16_t>& h) {
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
        return f;
    };
    // Compares the parallel kernel and the single-pass reference against the exact recurrent step.
    auto check_case = [&](const char* tag, const BatchDev& b1, const BatchDev& b2, const BatchDev& b3, const GdnDev& dv,
                          size_t T, const std::vector<int>& rec_rec, const std::vector<int>& rec_par,
                          const std::vector<int>& rec_ref) {
        auto o1 = dalloc(T * nv * HD * 2), o2 = dalloc(T * nv * HD * 2), o3 = dalloc(T * nv * HD * 2);
        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b1, d, dv, 0, T, sv, o1, 0));
        CHECK_OK(run_chunk(b2, dv, T, o2));
        CHECK_OK(gdn_run(&launch_gdn_chunk64_prefill_ref, b3, d, dv, 0, T, sv, o3, 0));
        sync();
        const auto f1 = to_f(dl<uint16_t>(o1.view(), T * nv * HD)), f2 = to_f(dl<uint16_t>(o2.view(), T * nv * HD)),
                   f3 = to_f(dl<uint16_t>(o3.view(), T * nv * HD));
        const double ro = rel_l2(f2.data(), f1.data(), f1.size()), rr = rel_l2(f3.data(), f1.data(), f1.size());
        double rs = 0, rsr = 0, nrm = 0;
        for (size_t i = 0; i < rec_rec.size(); ++i) {
            const auto s1 = dl<float>(dstate.view(static_cast<uint64_t>(rec_rec[i]) * rec, rec), SZ);
            const auto s2 = dl<float>(dstate.view(static_cast<uint64_t>(rec_par[i]) * rec, rec), SZ);
            const auto s3 = dl<float>(dstate.view(static_cast<uint64_t>(rec_ref[i]) * rec, rec), SZ);
            rs  = std::max(rs, rel_l2(s2.data(), s1.data(), SZ));
            rsr = std::max(rsr, rel_l2(s3.data(), s1.data(), SZ));
            for (size_t j = 0; j < SZ; ++j) nrm += static_cast<double>(s1[j]) * s1[j];
        }
        std::printf("       %-28s: parallel o %.3g S %.3g | ref o %.3g S %.3g\n", tag, ro, rs, rr, rsr);
        CHECK(ro <= 1e-3);
        CHECK(rs <= 1e-4);
        CHECK(rr <= 1e-3);
        CHECK(rsr <= 1e-4);
        CHECK(nrm > 0.0);  // the recurrent kernel wrote something
    };
    struct Case { size_t T; int in; };
    const Case cases[] = {{73, -1}, {128, -1}, {64, -1}, {65, 0}, {73, 0}, {1, -1}, {4, 0}, {63, -1}, {256, -1}, {256, 0}};
    for (const Case& c : cases) {
        const GdnIn in = gdn_gen(r, c.T, d);
        const GdnDev dv = gdn_upload(in);
        const auto T = static_cast<int32_t>(c.T);
        auto b1 = one_seq_batch(T, c.in, 6), b2 = one_seq_batch(T, c.in, 7), b3 = one_seq_batch(T, c.in, 8);
        char tag[64];
        std::snprintf(tag, sizeof tag, "T=%zu init=%s", c.T, c.in < 0 ? "zero" : "rand");
        check_case(tag, b1, b2, b3, dv, c.T, {6}, {7}, {8});
    }
    // Ragged multi-sequence batch (tail chunks, 1-token and exact-64 sequences, mixed initial states).
    {
        const std::vector<int32_t> cu = {0, 70, 71, 135, 265};
        const size_t T = 265;
        const GdnIn in = gdn_gen(r, T, d);
        const GdnDev dv = gdn_upload(in);
        const std::vector<int32_t> sin = {0, -1, 0, -1};
        auto make = [&](int32_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < 4; ++s) so[static_cast<size_t>(cu[s + 1] - 1)] = rec0 + static_cast<int32_t>(s);
            std::vector<int32_t> slot(T, 0);
            return make_batch(cu, sin, so, iota_i(T), slot);
        };
        auto b1 = make(8), b2 = make(12), b3 = make(1);  // records 8.. / 12.. / 1..4 (record 0 stays the initial state)
        // the reference writes into records 1..4 (distinct from 8.. and 12..)
        check_case("ragged {70,1,64,130}", b1, b2, b3, dv, T, {8, 9, 10, 11}, {12, 13, 14, 15}, {1, 2, 3, 4});
    }
    // ---- in-place state, tok_state_out = -1 on the last token, ignored non-negative middle-token outputs ----
    {
        const auto init0 = dl<float>(dstate.view(0, rec), SZ);
        auto fill_sent = [&] {
            CHECK_OK(gpu.st->memset_async(dstate.view(kSent * rec, rec), 0xFF, rec));
            sync();
        };
        auto sent_intact = [&](const char* tag) {
            const auto s = dl<float>(dstate.view(kSent * rec, rec), SZ);
            bool same = true;
            for (size_t j = 0; j < SZ; ++j) {
                uint32_t u;
                std::memcpy(&u, &s[j], 4);
                same = same && (u == 0xFFFFFFFFu);
            }
            std::printf("       %-28s: sentinel record untouched: %s\n", tag, same ? "yes" : "NO");
            CHECK(same);
        };
        // Recurrent reference (all sequences start from record 0, last token -> record kRef + s). Returns o as F32.
        auto ref_run = [&](const std::vector<int32_t>& cu, const GdnDev& dv) {
            const size_t T = static_cast<size_t>(cu.back()), ns = cu.size() - 1;
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(cu[s + 1] - 1)] = static_cast<int32_t>(kRef + s);
            auto b = make_batch(cu, std::vector<int32_t>(ns, 0), so, iota_i(T), std::vector<int32_t>(T, 0));
            auto o = dalloc(T * nv * HD * 2);
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b, d, dv, 0, T, sv, o, 0));
            sync();
            return to_f(dl<uint16_t>(o.view(), T * nv * HD));
        };
        // Compares o and (optionally) the states of records `recs` against the reference records kRef + s.
        auto cmp = [&](const char* tag, const std::vector<float>& fref, const DeviceBuffer& o, size_t T,
                       const std::vector<uint64_t>& recs) {
            const auto f = to_f(dl<uint16_t>(o.view(), T * nv * HD));
            const double ro = rel_l2(f.data(), fref.data(), fref.size());
            double rs = 0;
            for (size_t s = 0; s < recs.size(); ++s) {
                const auto a = dl<float>(dstate.view(recs[s] * rec, rec), SZ);
                const auto e = dl<float>(dstate.view((kRef + s) * rec, rec), SZ);
                rs = std::max(rs, rel_l2(a.data(), e.data(), SZ));
            }
            std::printf("       %-28s: o %.3g S %.3g\n", tag, ro, rs);
            CHECK(ro <= 1e-3);
            CHECK(rs <= 1e-4);
        };
        auto init_x = [&](size_t n) {
            for (size_t s = 0; s < n; ++s) upload_bytes(dstate.view((kX + s) * rec, rec), init0.data(), rec);
        };
        // (a) in-place seq_state_in == tok_state_out
        for (const auto& cu : std::vector<std::vector<int32_t>>{{0, 73}, {0, 70, 71, 135, 265}}) {
            const size_t T = static_cast<size_t>(cu.back()), ns = cu.size() - 1;
            const GdnIn in = gdn_gen(r, T, d);
            const GdnDev dv = gdn_upload(in);
            const auto fref = ref_run(cu, dv);
            init_x(ns);
            std::vector<int32_t> sin(ns), so(T, -1);
            for (size_t s = 0; s < ns; ++s) {
                sin[s] = static_cast<int32_t>(kX + s);
                so[static_cast<size_t>(cu[s + 1] - 1)] = static_cast<int32_t>(kX + s);
            }
            auto b = make_batch(cu, sin, so, iota_i(T), std::vector<int32_t>(T, 0));
            auto o = dalloc(T * nv * HD * 2);
            CHECK_OK(run_chunk(b, dv, T, o));
            char tag[64];
            std::snprintf(tag, sizeof tag, "in-place T=%zu seqs=%zu", T, ns);
            std::vector<uint64_t> recs;
            for (size_t s = 0; s < ns; ++s) recs.push_back(kX + s);
            cmp(tag, fref, o, T, recs);
        }
        // (b) last token tok_state_out = -1 and (c) non-negative middle-token tok_state_out is ignored
        for (const int mode : {0, 1}) {
            const std::vector<int32_t> cu = {0, 73};
            const size_t T = 73;
            const GdnIn in = gdn_gen(r, T, d);
            const GdnDev dv = gdn_upload(in);
            const auto fref = ref_run(cu, dv);
            std::vector<int32_t> so(T, -1);
            if (mode == 1) {
                so[30] = static_cast<int32_t>(kSent);  // middle token: must be ignored
                so[T - 1] = static_cast<int32_t>(kX);  // last token still produces the final state
            }
            fill_sent();
            auto b = make_batch(cu, {0}, so, iota_i(T), std::vector<int32_t>(T, 0));
            auto o = dalloc(T * nv * HD * 2);
            CHECK_OK(run_chunk(b, dv, T, o));
            const char* tag = mode == 0 ? "last tok_state_out=-1" : "middle tok_state_out ignored";
            cmp(tag, fref, o, T, mode == 1 ? std::vector<uint64_t>{kX} : std::vector<uint64_t>{});
            sent_intact(tag);
        }
    }
    gdn_wmma_set_fast_prefill_override_for_test(-1);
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
    uint32_t nkv = 1, page_tokens = 256;
    size_t   page_elems = 256 * 256; // [page_tokens][nkv][256]
};
constexpr size_t kPageElems = 256 * 256; // [256 page_tokens][1 kv head][256] (default geometry)
// `kinit` / `vinit`, when given, must hold slots * max_pages * page_tokens * nkv * 256 elements.
KvDev make_kv(uint32_t slots, uint32_t max_pages, const std::vector<uint16_t>* kinit, const std::vector<uint16_t>* vinit,
              uint32_t nkv = 1, uint32_t page_tokens = 256) {
    KvDev kv;
    kv.slots       = slots;
    kv.max_pages   = max_pages;
    kv.phys        = slots * max_pages;
    kv.nkv         = nkv;
    kv.page_tokens = page_tokens;
    kv.page_elems  = static_cast<size_t>(page_tokens) * nkv * 256;
    const uint64_t stride = kv.page_elems * 2;
    kv.pt_h.resize(kv.phys);
    for (uint32_t i = 0; i < kv.phys; ++i) kv.pt_h[i] = static_cast<int32_t>(kv.phys - 1 - i); // non-identity mapping
    kv.k  = kinit ? dup(*kinit) : dalloc(kv.phys * stride);
    kv.v  = vinit ? dup(*vinit) : dalloc(kv.phys * stride);
    kv.pt = dup(kv.pt_h);
    kv.view.k                 = kv.k.view();
    kv.view.v                 = kv.v.view();
    kv.view.page_stride_bytes = stride;
    kv.view.page_tokens       = page_tokens;
    kv.view.page_table        = kv.pt.view();
    kv.view.max_pages         = max_pages;
    return kv;
}
size_t kv_index(const KvDev& kv, size_t slot, size_t pos, size_t d, size_t kvh = 0) {
    const size_t phys = static_cast<size_t>(kv.pt_h[slot * kv.max_pages + pos / kv.page_tokens]);
    return phys * kv.page_elems + ((pos % kv.page_tokens) * kv.nkv + kvh) * 256 + d;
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
              std::vector<double>& kd, std::vector<double>& vd, size_t kvh = 0, size_t slot = 0) {
    kd.assign(n * 256, 0.0);
    vd.assign(n * 256, 0.0);
    for (size_t p = 0; p < n; ++p)
        for (size_t d = 0; d < 256; ++d) {
            kd[p * 256 + d] = static_cast<double>(b2f(kc[kv_index(kv, slot, p, d, kvh)]));
            vd[p * 256 + d] = static_cast<double>(b2f(vc[kv_index(kv, slot, p, d, kvh)]));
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

// GQA-aware oracle: Q head h attends KV head h / (nq / nkv). kdv / vdv hold one dense [pos][256] array per KV head.
void attn_ref_gqa(const double* q, const double* gate, const std::vector<std::vector<double>>& kdv,
                  const std::vector<std::vector<double>>& vdv, const std::vector<int32_t>& list, size_t nq, double* out) {
    const size_t nkv = kdv.size(), ratio = nq / nkv;
    for (size_t g = 0; g < nkv; ++g)
        attn_ref(q + g * ratio * 256, gate + g * ratio * 256, kdv[g], vdv[g], list, ratio, out + g * ratio * 256);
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
    auto dpend = dalloc(kQ4QsaPendingSlots * 256u), dgroups = dalloc(maxg * 256);  // 16-entry pending ring (pos & 15) x 256 B
    QsaBuffers bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u};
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
    auto dws = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view(), dws.view(), true));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dout_dense.view(),
                                        dws.view(), true));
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
    auto dpend = dalloc(kQ4QsaPendingSlots * 256u), dgroups = dalloc(maxg * 256);  // 16-entry pending ring (pos & 15) x 256 B
    QsaBuffers bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u};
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

// k_qsa_score grid-stride: max_groups > 2048 (context > 8192) needs more than one pass of the score grid
// (<= 256 blocks x 8 waves = 2048 groups per pass). Groups are preloaded with random BF16 keys and every row sits at
// pos % 4 == 0, so compress never overwrites them. grid.x saturates at 256 for any bound >= 2048 groups, hence the two
// runs (default bound max_groups * 4 vs tight bound = max L) share a grid; both must be bit-identical, and the
// multi-pass scores are additionally checked against an FP64 oracle and the exact top-512 rank rule.
void test_qsa_score_multipass() {
    std::printf("[5c] QSA score grid-stride multi-pass (max_groups = 3200 > 2048, contexts 8301..12001)\n");
    Rng r(522);
    const QsaDims qd{};
    constexpr size_t maxg = 3200;
    const std::vector<int32_t> pos = {12000, 9000, 8300};
    const size_t T = pos.size();
    const auto iqk = rand_bf16(r, T * 640, 1.2);
    const auto qlw = uni_bf16(r, 128, -0.5, 0.5), klw = uni_bf16(r, 128, -0.5, 0.5);
    const auto keys = rand_bf16(r, maxg * 128, 1.0);
    auto diqk = dup(iqk), dqlw = dup(qlw), dklw = dup(klw), dgroups = dup(keys);
    struct Out {
        std::vector<float>    sc;
        std::vector<int32_t>  sel, cnt;
        std::vector<uint16_t> iq;
    };
    const auto run = [&](uint32_t max_ctx) {
        auto dpend = dalloc(kQ4QsaPendingSlots * 256u);
        QsaBuffers bufs;
        bufs.ik_pending = SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u};
        bufs.ik_groups  = SlotStateView{dgroups.view(), maxg * 256};
        bufs.max_groups = static_cast<uint32_t>(maxg);
        auto diq = dalloc(T * 4 * 128 * 2), dik = dalloc(T * 128 * 2), dscores = dalloc(T * maxg * 4);
        auto dsel = dalloc(T * kSelStride * 4), dcnt = dalloc(T * 4);
        auto b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
        CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                             dik.view(), dscores.view(), dsel.view(), dcnt.view(), max_ctx));
        sync();
        Out o;
        o.sc  = dl<float>(dscores.view(), T * maxg);
        o.sel = dl<int32_t>(dsel.view(), T * kSelStride);
        o.cnt = dl<int32_t>(dcnt.view(), T);
        o.iq  = dl<uint16_t>(diq.view(), T * 4 * 128);
        return o;
    };
    const Out a = run(0);
    const Out c = run(static_cast<uint32_t>(pos[0]) + 1u);
    check_bits("qsa score multipass: scores (default vs tight max_ctx)", a.sc.data(), c.sc.data(), a.sc.size() * 4);
    check_bits("qsa score multipass: sel_idx (default vs tight max_ctx)", a.sel.data(), c.sel.data(), a.sel.size() * 4);
    check_bits("qsa score multipass: sel_count (default vs tight max_ctx)", a.cnt.data(), c.cnt.data(), a.cnt.size() * 4);

    const auto iq = dec(a.iq), kd = dec(keys);
    Acc as("qsa multipass scores vs FP64 (all complete groups, incl. g >= 2048)");
    size_t struct_bad = 0, rank_bad = 0;
    for (size_t t = 0; t < T; ++t) {
        const size_t n_c = (static_cast<size_t>(pos[t]) + 1) / 4;
        CHECK(n_c > 2048);
        std::vector<double> rs(n_c);
        double rowmax = 1e-3;
        for (size_t g = 0; g < n_c; ++g) {
            double s = 0;
            for (size_t h = 0; h < 4; ++h) {
                double dot = 0;
                for (size_t d = 0; d < 128; ++d) dot += iq[(t * 4 + h) * 128 + d] * kd[g * 128 + d];
                s += std::max(0.0, dot);
            }
            rs[g]  = s / std::sqrt(128.0);
            rowmax = std::max(rowmax, std::fabs(rs[g]));
        }
        for (size_t g = 0; g < n_c; ++g)
            as.ok(std::fabs(static_cast<double>(a.sc[t * maxg + g]) - rs[g]) <= 1e-2 * rowmax + 1e-4, t * maxg + g,
                  static_cast<double>(a.sc[t * maxg + g]), rs[g]);
        // Exact rank rule on the kernel's own scores: top-512 groups (score desc, index asc), ascending, + tail tokens.
        const size_t tail = (static_cast<size_t>(pos[t]) % 4 == 3) ? 0 : (static_cast<size_t>(pos[t]) % 4 + 1);
        struct_bad += (a.cnt[t] != static_cast<int32_t>(2048 + tail));
        std::vector<uint32_t> cand(n_c);
        std::iota(cand.begin(), cand.end(), 0u);
        std::stable_sort(cand.begin(), cand.end(), [&](uint32_t x, uint32_t y) { return a.sc[t * maxg + x] > a.sc[t * maxg + y]; });
        cand.resize(kQ4QsaTopkGroups);
        std::sort(cand.begin(), cand.end());
        std::vector<int32_t> want;
        for (const uint32_t g : cand)
            for (uint32_t i = 0; i < 4; ++i) want.push_back(static_cast<int32_t>(4 * g + i));
        for (size_t tkn = 4 * n_c; tkn <= static_cast<size_t>(pos[t]); ++tkn) want.push_back(static_cast<int32_t>(tkn));
        bool same = want.size() == static_cast<size_t>(a.cnt[t]);
        for (size_t j = 0; same && j < want.size(); ++j) same = (a.sel[t * kSelStride + j] == want[j]);
        rank_bad += !same;
    }
    as.finish();
    CHECK(struct_bad == 0);
    CHECK(rank_bad == 0);
    std::printf("       multipass: struct_bad=%zu rank_bad=%zu\n", struct_bad, rank_bad);
}

// Regression: every verify row with pos % 4 != 3 must be stashed into the QSA pending ring, so that a partial
// commit (+ ring repair of the committed entries: ring indices [(old_len - old_len % 4) & 7, +old_len % 4), 8-entry
// pos & 7 ring) followed by decode is bit-identical to purely sequential decode.
void test_qsa_verify_pending_ring() {
    std::printf("[5e] QSA verify pending ring: partial commit + repair + decode == sequential (L%%4 = 0 and 1)\n");
    Rng r(540);
    const QsaDims qd{};
    constexpr size_t maxg = 16, kPend = kQ4QsaPendingSlots * 256u, kEntry = 256;  // 16-entry ring (pos & 15)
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
                const size_t gstart = static_cast<size_t>((L - L % 4) & (kQ4QsaPendingSlots - 1u)); // ring index of the group's first token
                std::memcpy(pend.data() + gstart * kEntry, backup.data() + gstart * kEntry, static_cast<size_t>(L % 4) * kEntry);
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
    auto dws = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view(), dws.view(), true));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dgate.view(), kv.view, dense.view(), dws.view(),
                                        true));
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

// ---- [5f] split-K GQA + Class F WMMA prefill ----
enum class AttnMode { SplitDense, SplitSparse, RefDense, RefSparse, WmmaDense };

std::vector<uint16_t> run_gqa_attn(AttnMode mode, const KvDev& kv, const GqaDims& gd, const std::vector<int32_t>& cu,
                                   const std::vector<int32_t>& pos, const std::vector<int32_t>& slot,
                                   const std::vector<uint16_t>& q, const std::vector<uint16_t>& gate,
                                   const std::vector<int32_t>& sel, const std::vector<int32_t>& cnt, uint32_t stride) {
    const size_t T = pos.size(), n = T * gd.num_q_heads * gd.head_dim;
    auto b     = make_batch(cu, std::vector<int32_t>(cu.size() - 1, -1), std::vector<int32_t>(T, -1), pos, slot);
    auto dq    = dup(q);
    auto dg    = dup(gate);
    auto dout  = dalloc(n * 2);
    auto dws   = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
    auto dsel  = dup(sel.empty() ? std::vector<int32_t>(1, 0) : sel);
    auto dcnt  = dup(cnt.empty() ? std::vector<int32_t>(1, 0) : cnt);
    Status s = Status::Ok();
    switch (mode) {
        case AttnMode::SplitDense:
            s = launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dout.view(), dws.view(), true);
            break;
        case AttnMode::SplitSparse:
            s = launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                           stride, dout.view(), dws.view(), true);
            break;
        case AttnMode::RefDense:
            s = launch_gqa_dense_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dout.view());
            break;
        case AttnMode::RefSparse:
            s = launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                               stride, dout.view());
            break;
        case AttnMode::WmmaDense:
            s = launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dout.view(), DeviceView{}, false);
            break;
    }
    CHECK_OK(s);
    sync();
    return dl<uint16_t>(dout.view(), n);
}

int max_ulp_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, ulp_dist(a[i], b[i]));
    return m;
}

// rel_l2 (as doubles) <= rel_tol and, when ulp_tol >= 0, every element within ulp_tol BF16 ulps.
void check_close(const std::string& name, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, double rel_tol,
                 int ulp_tol) {
    ++g_checks;
    const auto da = dec(a), db = dec(b);
    const double rel = rel_l2(da.data(), db.data(), da.size());
    const int    mu  = max_ulp_diff(a, b);
    if (!(rel <= rel_tol) || (ulp_tol >= 0 && mu > ulp_tol)) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [%s]: rel_l2 %.3g (tol %.3g), max ulp %d (tol %d)\n", name.c_str(), rel, rel_tol, mu,
                     ulp_tol);
    } else {
        std::printf("  ok   %-52s rel_l2=%.3g max_ulp=%d\n", name.c_str(), rel, mu);
    }
}

std::vector<uint16_t> row_slice(const std::vector<uint16_t>& v, size_t row_elems, size_t t) {
    return std::vector<uint16_t>(v.begin() + static_cast<long>(t * row_elems), v.begin() + static_cast<long>((t + 1) * row_elems));
}

// kdv / vdv: dense [pos][256] K / V of slot 0 per KV head (index = KV head).
void test_gqa_splitk_len(uint32_t L, const KvDev& kv, const GqaDims& gd, const std::vector<std::vector<double>>& kdv,
                         const std::vector<std::vector<double>>& vdv, Rng& r, const std::string& label = "") {
    const size_t nq = gd.num_q_heads, HD = gd.head_dim, row = nq * HD, stride = 4096;
    const std::string tag = " (L=" + std::to_string(L) + label + ")";
    const std::vector<int32_t> pos = {static_cast<int32_t>(L) - 1, (static_cast<int32_t>(L) - 1) / 2, 0};
    const size_t T = pos.size();
    const auto q = rand_bf16(r, T * row, 1.0), gate = rand_bf16(r, T * row, 1.5);
    std::vector<int32_t> sel(T * stride, 0), cnt(T);
    for (size_t t = 0; t < T; ++t) {
        cnt[t] = pos[t] + 1;
        for (int32_t j = 0; j <= pos[t]; ++j) sel[t * stride + static_cast<size_t>(j)] = j;
    }
    const std::vector<int32_t> cu = {0, static_cast<int32_t>(T)}, slot(T, 0);
    const auto od = run_gqa_attn(AttnMode::SplitDense, kv, gd, cu, pos, slot, q, gate, sel, cnt, stride);
    const auto os = run_gqa_attn(AttnMode::SplitSparse, kv, gd, cu, pos, slot, q, gate, sel, cnt, stride);
    const auto orf = run_gqa_attn(AttnMode::RefDense, kv, gd, cu, pos, slot, q, gate, sel, cnt, stride);
    check_bits(("split sparse([0..pos]) == split dense" + tag).c_str(), od.data(), os.data(), od.size() * 2);
    check_close("split dense vs serial ref" + tag, od, orf, 5e-4, 2);
    // FP64 oracle.
    {
        const auto qd_ = dec(q), gd_ = dec(gate);
        Acc a("split dense vs FP64" + tag);
        std::vector<double> ref(row);
        for (size_t t = 0; t < T; ++t) {
            std::vector<int32_t> list(static_cast<size_t>(pos[t]) + 1);
            std::iota(list.begin(), list.end(), 0);
            attn_ref_gqa(&qd_[t * row], &gd_[t * row], kdv, vdv, list, nq, ref.data());
            for (size_t i = 0; i < row; ++i) a.bf(od[t * row + i], ref[i], t * row + i, 3e-3);
        }
        a.finish();
    }
    // Row-local: every row equals the T=1 run of the same (slot, pos, q, gate).
    {
        bool same = true;
        for (size_t t = 0; t < T; ++t) {
            const std::vector<uint16_t> q1 = row_slice(q, row, t), g1 = row_slice(gate, row, t);
            const auto o1 = run_gqa_attn(AttnMode::SplitDense, kv, gd, {0, 1}, {pos[t]}, {0}, q1, g1, {}, {}, stride);
            same = same && std::memcmp(o1.data(), &od[t * row], row * 2) == 0;
        }
        CHECK(same);
        std::printf("  ok   %-52s %s\n", ("mixed-pos batch rows == T=1 runs" + tag).c_str(), same ? "bit-identical" : "DIFFER");
    }
    // T = 4, 8 and 28 copies of row 0 (pos L - 1): identical to the T = 1 run, bit for bit. T = 28 makes the dense
    // split grid (nkv * 9 blocks * ratio waves per row) land in a 2048-wave stall window for nkv = 1, so the padded
    // rows (t >= T, early exit on the device) are exercised.
    for (const size_t TT : {size_t(4), size_t(8), size_t(28)}) {
        std::vector<uint16_t> qq, gg;
        for (size_t t = 0; t < TT; ++t) {
            qq.insert(qq.end(), q.begin(), q.begin() + static_cast<long>(row));
            gg.insert(gg.end(), gate.begin(), gate.begin() + static_cast<long>(row));
        }
        const auto oT = run_gqa_attn(AttnMode::SplitDense, kv, gd, {0, static_cast<int32_t>(TT)},
                                     std::vector<int32_t>(TT, pos[0]), std::vector<int32_t>(TT, 0), qq, gg, {}, {}, stride);
        const auto o1 = row_slice(od, row, 0);
        bool same = true;
        for (size_t t = 0; t < TT; ++t) same = same && std::memcmp(&oT[t * row], o1.data(), row * 2) == 0;
        CHECK(same);
        std::printf("  ok   %-52s %s\n", ("T=" + std::to_string(TT) + " rows == T=1" + tag).c_str(),
                    same ? "bit-identical" : "DIFFER");
    }
    // Dead rows share a batch with a live row: slot = -1, pos = -1 (dense + sparse) and a valid slot with
    // sel_count = 0 (sparse) all produce exactly-zero BF16 output; the live row is unaffected.
    {
        const int32_t P = pos[0];
        const std::vector<int32_t> pos_d = {P, P, -1, P}, slot_d = {0, -1, 0, 0};
        const size_t TD = pos_d.size();
        std::vector<uint16_t> qq, gg;
        for (size_t t = 0; t < TD; ++t) {
            qq.insert(qq.end(), q.begin(), q.begin() + static_cast<long>(row));
            gg.insert(gg.end(), gate.begin(), gate.begin() + static_cast<long>(row));
        }
        std::vector<int32_t> sel_d(TD * stride, 0), cnt_d = {P + 1, P + 1, P + 1, 0};
        for (size_t t = 0; t < TD; ++t)
            for (int32_t j = 0; j <= P; ++j) sel_d[t * stride + static_cast<size_t>(j)] = j;
        const std::vector<int32_t> cu_d = {0, static_cast<int32_t>(TD)};
        const auto zero_row = [&](const std::vector<uint16_t>& o, size_t t) {
            for (size_t i = 0; i < row; ++i)
                if (o[t * row + i] != 0x0000) return false;
            return true;
        };
        const auto o1   = row_slice(od, row, 0);
        const auto dd   = run_gqa_attn(AttnMode::SplitDense, kv, gd, cu_d, pos_d, slot_d, qq, gg, {}, {}, stride);
        const auto ss   = run_gqa_attn(AttnMode::SplitSparse, kv, gd, cu_d, pos_d, slot_d, qq, gg, sel_d, cnt_d, stride);
        const bool dense_ok = std::memcmp(&dd[0], o1.data(), row * 2) == 0 && zero_row(dd, 1) && zero_row(dd, 2) &&
                              std::memcmp(&dd[3 * row], o1.data(), row * 2) == 0;
        const bool sparse_ok = std::memcmp(&ss[0], o1.data(), row * 2) == 0 && zero_row(ss, 1) && zero_row(ss, 2) &&
                               zero_row(ss, 3);
        CHECK(dense_ok);
        CHECK(sparse_ok);
        std::printf("  ok   %-52s %s\n", ("dead rows (slot -1, pos -1) dense == 0x0000" + tag).c_str(), dense_ok ? "bit-exact" : "DIFFER");
        std::printf("  ok   %-52s %s\n", ("dead rows (slot -1, pos -1, cnt 0) sparse == 0x0000" + tag).c_str(),
                    sparse_ok ? "bit-exact" : "DIFFER");
    }
    // Genuinely sparse ascending list (non-dense path, several splits) for the longest context lengths.
    if (L >= 2051) {
        std::vector<int32_t> list;
        for (int32_t p = 0; p < static_cast<int32_t>(L); ++p)
            if (r.uni() < 0.3) list.push_back(p);
        list.push_back(static_cast<int32_t>(L) - 1);
        list.erase(std::unique(list.begin(), list.end()), list.end());
        std::vector<int32_t> sel1(stride, 0);
        std::copy(list.begin(), list.end(), sel1.begin());
        const std::vector<int32_t> cnt1 = {static_cast<int32_t>(list.size())};
        const auto q1 = row_slice(q, row, 0), g1 = row_slice(gate, row, 0);
        const auto osp = run_gqa_attn(AttnMode::SplitSparse, kv, gd, {0, 1}, {pos[0]}, {0}, q1, g1, sel1, cnt1, stride);
        const auto orf1 = run_gqa_attn(AttnMode::RefSparse, kv, gd, {0, 1}, {pos[0]}, {0}, q1, g1, sel1, cnt1, stride);
        check_close("split sparse(random list) vs serial ref" + tag, osp, orf1, 5e-4, 2);
        const auto qd_ = dec(q1), gd_ = dec(g1);
        Acc a("split sparse(random list) vs FP64" + tag);
        std::vector<double> ref(row);
        attn_ref_gqa(qd_.data(), gd_.data(), kdv, vdv, list, nq, ref.data());
        for (size_t i = 0; i < row; ++i) a.bf(osp[i], ref[i], i, 3e-3);
        a.finish();
    }
}

// `pages` = pages (of 256 tokens) per slot, `dead` = global token indices whose slot is forced to -1 (their
// pos stays valid); a dead row must come out as exactly 0x0000 and must not perturb the live rows of its chunk.
void test_gqa_class_f(const std::string& label, const std::vector<int32_t>& seq_len, const std::vector<int32_t>& pos0,
                      const GqaDims& gd = GqaDims{}, uint32_t pages = 1, const std::vector<size_t>& dead = {}) {
    std::printf("[5f] Class F BF16 WMMA dense prefill %s\n", label.c_str());
    Rng r(550 + static_cast<uint64_t>(seq_len.size()) * 7 + static_cast<uint64_t>(seq_len[0]) +
          static_cast<uint64_t>(pages) * 13 + static_cast<uint64_t>(gd.num_kv_heads) * 31 + dead.size() * 101);
    const size_t nq = gd.num_q_heads, nkv = gd.num_kv_heads, HD = gd.head_dim, row = nq * HD, S = seq_len.size();
    const size_t kv_elems = S * pages * 256 * nkv * 256;
    const auto kinit = rand_bf16(r, kv_elems, 1.0), vinit = rand_bf16(r, kv_elems, 1.0);
    KvDev kv = make_kv(static_cast<uint32_t>(S), pages, &kinit, &vinit, gd.num_kv_heads);
    std::vector<int32_t> cu = {0}, pos, slot;
    for (size_t s = 0; s < S; ++s) {
        cu.push_back(cu.back() + seq_len[s]);
        for (int32_t i = 0; i < seq_len[s]; ++i) {
            pos.push_back(pos0[s] + i);
            slot.push_back(static_cast<int32_t>(s));
        }
    }
    const size_t T = pos.size();
    std::vector<bool> is_dead(T, false);
    for (const size_t d : dead) {
        CHECK(d < T);
        is_dead[d] = true;
        slot[d]    = -1;
    }
    const auto q = rand_bf16(r, T * row, 1.0), gate = rand_bf16(r, T * row, 1.5);
    const auto ow = run_gqa_attn(AttnMode::WmmaDense, kv, gd, cu, pos, slot, q, gate, {}, {}, 0);
    const auto orf = run_gqa_attn(AttnMode::RefDense, kv, gd, cu, pos, slot, q, gate, {}, {}, 0);
    {
        // Dead rows: exactly 0x0000. Live rows are compared against the serial reference.
        std::vector<uint16_t> ow_l, orf_l;
        bool dead_zero = true;
        for (size_t t = 0; t < T; ++t) {
            if (is_dead[t]) {
                for (size_t i = 0; i < row; ++i) dead_zero = dead_zero && ow[t * row + i] == 0x0000;
            } else {
                ow_l.insert(ow_l.end(), ow.begin() + static_cast<long>(t * row), ow.begin() + static_cast<long>((t + 1) * row));
                orf_l.insert(orf_l.end(), orf.begin() + static_cast<long>(t * row), orf.begin() + static_cast<long>((t + 1) * row));
            }
        }
        if (!dead.empty()) {
            CHECK(dead_zero);
            std::printf("  ok   %-52s %s\n", ("WMMA dead rows (slot -1) == 0x0000 (" + label + ")").c_str(),
                        dead_zero ? "bit-exact" : "DIFFER");
        }
        check_close("WMMA prefill vs serial ref (" + label + ")", ow_l, orf_l, 3e-3, -1);
    }
    // FP64 oracle per sequence slot.
    const auto kc = dl<uint16_t>(kv.k.view(), kv_elems), vc = dl<uint16_t>(kv.v.view(), kv_elems);
    const auto qd_ = dec(q), gd_ = dec(gate);
    std::vector<double> ref(row);
    std::vector<double> od, rd;
    for (size_t t = 0; t < T; ++t) {
        if (is_dead[t]) continue;
        const size_t sl = static_cast<size_t>(slot[t]);
        const size_t n  = static_cast<size_t>(pos[t]) + 1;
        std::vector<std::vector<double>> kdv(nkv, std::vector<double>(n * 256)), vdv(nkv, std::vector<double>(n * 256));
        for (size_t g = 0; g < nkv; ++g)
            for (size_t p = 0; p < n; ++p)
                for (size_t d = 0; d < 256; ++d) {
                    kdv[g][p * 256 + d] = static_cast<double>(b2f(kc[kv_index(kv, sl, p, d, g)]));
                    vdv[g][p * 256 + d] = static_cast<double>(b2f(vc[kv_index(kv, sl, p, d, g)]));
                }
        std::vector<int32_t> list(n);
        std::iota(list.begin(), list.end(), 0);
        attn_ref_gqa(&qd_[t * row], &gd_[t * row], kdv, vdv, list, nq, ref.data());
        for (size_t i = 0; i < row; ++i) {
            od.push_back(static_cast<double>(b2f(ow[t * row + i])));
            rd.push_back(ref[i]);
        }
    }
    ++g_checks;
    const double rel = rel_l2(od.data(), rd.data(), od.size());
    bool finite = true;
    for (double v : od) finite = finite && std::isfinite(v);
    if (!(rel <= 3e-3) || !finite) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [WMMA prefill vs FP64 (%s)]: rel_l2 %.3g (tol 3e-3) finite=%d\n", label.c_str(), rel, finite ? 1 : 0);
    } else {
        std::printf("  ok   %-52s rel_l2=%.3g\n", ("WMMA prefill vs FP64 (" + label + ")").c_str(), rel);
    }
}

void test_gqa_splitk_and_class_f() {
    std::printf("[5f] GQA split-K decode attention (multi-page scrambled KV) L in {1,31,256,2051,2304,2305,4096}\n");
    Rng r(540);
    struct Geo {
        GqaDims                 gd;
        uint32_t                page_tokens, pages;
        std::string             label;
        std::vector<uint32_t>   lens;
    };
    const std::vector<Geo> geos = {
        {GqaDims{}, 256, 17, "", {1u, 31u, 256u, 2051u, 2304u, 2305u, 4096u}},
        {GqaDims{16u, 2u}, 256, 17, ", nq=16 nkv=2", {1u, 31u, 256u, 2051u, 2305u, 4096u}},
        // page_tokens not a multiple of 32: a 32-token tile straddles a page boundary.
        {GqaDims{}, 48, 49, ", page_tokens=48", {31u, 49u, 2051u, 2305u}},
    };
    for (const Geo& g : geos) {
        const size_t nkv   = g.gd.num_kv_heads;
        const size_t elems = static_cast<size_t>(g.pages) * g.page_tokens * nkv * 256;
        const auto kinit = rand_bf16(r, elems, 1.0), vinit = rand_bf16(r, elems, 1.0);
        KvDev kv = make_kv(1, g.pages, &kinit, &vinit, g.gd.num_kv_heads, g.page_tokens);
        const size_t n = std::min<size_t>(4096, static_cast<size_t>(g.pages) * g.page_tokens);
        std::vector<std::vector<double>> kdv(nkv), vdv(nkv);
        for (size_t h = 0; h < nkv; ++h) kv_dense(kv, kinit, vinit, n, kdv[h], vdv[h], h);
        for (const uint32_t L : g.lens) test_gqa_splitk_len(L, kv, g.gd, kdv, vdv, r, g.label);
    }
    for (const int32_t T : {16, 64, 128}) test_gqa_class_f("T=" + std::to_string(T), {T}, {0});
    test_gqa_class_f("ragged {33,17}, pos0 {5,100}", {33, 17}, {5, 100});
    // Dead rows (slot -1) inside a chunk: first row of chunk 0, a middle row, and a row of chunk 1.
    test_gqa_class_f("T=40, dead rows {0,5,17}", {40}, {0}, GqaDims{}, 1, {0, 5, 17});
    // Page-table lookup across page index > 0 (position 256): ragged {40,17}, pos0 {250,100}, 2 pages per slot.
    test_gqa_class_f("ragged {40,17}, pos0 {250,100}, 2 pages", {40, 17}, {250, 100}, GqaDims{}, 2);
    // nkv = 2.
    test_gqa_class_f("nq=16 nkv=2, T=64", {64}, {0}, GqaDims{16u, 2u});
    test_gqa_class_f("nq=16 nkv=2, ragged {40,17}, pos0 {250,100}, 2 pages, dead {3}", {40, 17}, {250, 100},
                     GqaDims{16u, 2u}, 2, {3});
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
    size_t E = 0;  // number of experts (ids >= E are invalid and skipped)
};
// Sprinkles invalid expert ids: -1, in [E, 256), and >= 256 (all must be skipped by the kernels).
void inject_invalid_ids(std::vector<int32_t>& ids, size_t T, size_t K, size_t E) {
    for (size_t t = 0; t < T; ++t) {
        if (E < 256 && t % 7 == 2) ids[t * K + 3] = static_cast<int32_t>(E + (t % (256 - E)));
        if (t % 9 == 4) ids[t * K + 6] = static_cast<int32_t>(256 + 3 * t);
        if (t % 11 == 5) ids[t * K + 1] = -1;
    }
}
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
        if (ids[k] < 0 || (W.E && static_cast<size_t>(ids[k]) >= W.E)) continue;  // invalid id: skipped (contributes 0)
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
    W.E = E;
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
    inject_invalid_ids(ids, TMAX, K, E);
    auto dx = dup(x), dids = dup(ids), dwt = dup(wt);

    auto run = [&](size_t row0, size_t T, std::vector<float>& out) {
        auto dout = dalloc(T * H * 4);
        auto ws   = dalloc(moe_routed_workspace_bytes(static_cast<uint32_t>(T), static_cast<uint32_t>(K), static_cast<uint32_t>(I),
                                                      static_cast<uint32_t>(H)));
        CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(row0 * H * 2, T * H * 2), dids.view(row0 * K * 4, T * K * 4),
                                       dwt.view(row0 * K * 4, T * K * 4), ex, dout.view(), ws.view(), static_cast<uint32_t>(T),
                                       kQ4MoeTopk, true));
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
    // rows_exact across R in {2, 8, 16} (weight-reuse Class X: the slot order inside an expert must not matter).
    for (size_t R : {size_t(2), size_t(8), size_t(16)}) {
        std::vector<float> oR;
        run(0, R, oR);
        const std::string nm = "routed rows_exact R=" + std::to_string(R) + " vs T=32 (rows 0..R-1)";
        check_bits(nm.c_str(), oR.data(), o32.data(), R * H * 4);
    }
    {  // determinism: two identical launches are bit-identical
        std::vector<float> oa, ob;
        run(0, 32, oa);
        run(0, 32, ob);
        check_bits("routed Class X determinism (2 runs, T=32)", oa.data(), ob.data(), 32 * H * 4);
    }
}

// Class F (rows_exact == false): grouped BF16 WMMA with exact in-register FP8->BF16 weight dequant. The decomposed
// checks pin the WMMA lane / K-half / scale-block mapping: (1) gate/up (mid) recomputed on the CPU from the raw BF16
// x, (2) down recomputed from the GPU's own BF16 mid, (3) end-to-end vs FP64, (4) determinism.
void test_moe_class_f() {
    std::printf("[6d] MoE Class F grouped BF16 WMMA (FP8 dequant): T=1/16/64/256 random + skewed cnt=1/5/17/65, invalid ids\n");
    Rng r(630);
    const size_t E = 16, H = kQ4Hidden, I = 256, K = kQ4MoeTopk;
    MoeW W;
    W.E = E;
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
    const size_t HB = H / 128, IB = I / 128;

    const size_t TMAX = 256;
    const auto x = rand_bf16(r, TMAX * H, 1.0);
    auto make_case = [&](bool skew, std::vector<int32_t>& ids, std::vector<float>& wt) {
        ids.assign(TMAX * K, 0);
        wt.assign(TMAX * K, 0.0f);
        for (size_t t = 0; t < TMAX; ++t) {
            std::vector<int32_t> perm(E);
            std::iota(perm.begin(), perm.end(), 0);
            if (!skew) for (size_t i = E - 1; i > 0; --i) std::swap(perm[i], perm[r.below(static_cast<uint32_t>(i + 1))]);
            double sum = 0;
            for (size_t k = 0; k < K; ++k) {
                ids[t * K + k] = perm[k];  // skew: every token -> experts 0..7 => cnt[e] == T exactly
                wt[t * K + k]  = static_cast<float>(0.05 + r.uni());
                sum += wt[t * K + k];
            }
            for (size_t k = 0; k < K; ++k) wt[t * K + k] = static_cast<float>(wt[t * K + k] / sum);
        }
        for (size_t t = 3; t < TMAX; t += 11) ids[t * K + 5] = -1;  // invalid pairs are skipped
        if (skew) ids[2 * K + 7] = -1;
        inject_invalid_ids(ids, TMAX, K, E);
    };
    std::vector<int32_t> ids_r, ids_s;
    std::vector<float> wt_r, wt_s;
    make_case(false, ids_r, wt_r);
    make_case(true, ids_s, wt_s);
    auto dx = dup(x), dids_r = dup(ids_r), dwt_r = dup(wt_r), dids_s = dup(ids_s), dwt_s = dup(wt_s);

    struct Run { std::vector<float> out; std::vector<uint8_t> raw; };
    auto run = [&](bool skew, size_t T, bool exact, Run& o) {
        auto& dids = skew ? dids_s : dids_r;
        auto& dwt  = skew ? dwt_s : dwt_r;
        auto dout = dalloc(T * H * 4);
        const uint64_t wb = moe_routed_workspace_bytes(static_cast<uint32_t>(T), static_cast<uint32_t>(K), static_cast<uint32_t>(I),
                                                       static_cast<uint32_t>(H));
        auto ws = dalloc(wb);
        CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(0, T * H * 2), dids.view(0, T * K * 4), dwt.view(0, T * K * 4), ex,
                                       dout.view(), ws.view(), static_cast<uint32_t>(T), static_cast<uint32_t>(K), exact));
        sync();
        o.out = dl<float>(dout.view(), T * H);
        o.raw = dl<uint8_t>(ws.view(), wb);
    };

    auto ref_rows = [&](bool skew, size_t T, size_t stride, std::vector<double>& ref) {
        ref.assign(T * H, 0.0);
        std::vector<double> xd(H);
        const auto& ids = skew ? ids_s : ids_r;
        const auto& wt  = skew ? wt_s : wt_r;
        for (size_t t = 0; t < T; t += stride) {
            for (size_t i = 0; i < H; ++i) xd[i] = static_cast<double>(b2f(x[t * H + i]));
            moe_routed_ref(W, lut, H, I, xd.data(), &ids[t * K], &wt[t * K], &ref[t * H]);
        }
    };

    // ---- decomposed intermediate checks (one chunk, random ids with invalid pairs, T = 64) ----
    {
        const size_t T = 64;
        Run o;
        run(false, T, false, o);
        const auto L = moe_routed_ws_layout(static_cast<uint32_t>(T), static_cast<uint32_t>(K), static_cast<uint32_t>(I),
                                            static_cast<uint32_t>(H));
        const uint16_t* mid = reinterpret_cast<const uint16_t*>(o.raw.data() + L.mid);
        const char* env_fp8 = std::getenv("MAGNETO_Q4_MOE_FP8_WMMA");
        const bool part_is_bf16 = !(env_fp8 && env_fp8[0] == '1' && env_fp8[1] == '\0');
        const uint16_t* part_bf = reinterpret_cast<const uint16_t*>(o.raw.data() + L.part);
        const float* part_f32 = reinterpret_cast<const float*>(o.raw.data() + L.part);

        // gate/up from the raw BF16 x
        double worst_mid = 0, worst_part = 0;
        size_t n_valid = 0;
        std::vector<double> mref(I), pref(H);
        std::vector<float> mgpu(I), pgpu(H);
        for (size_t t = 0; t < T; ++t) {
            for (size_t k = 0; k < K; ++k) {
                const size_t p = t * K + k;
                if (ids_r[p] < 0 || static_cast<size_t>(ids_r[p]) >= E) continue;
                ++n_valid;
                const size_t e = static_cast<size_t>(ids_r[p]);
                for (size_t n = 0; n < I; ++n) {
                    double g = 0, u = 0;
                    for (size_t kb = 0; kb < HB; ++kb) {
                        double bg = 0, bu = 0;
                        for (size_t j = 0; j < 128; ++j) {
                            const double xv = static_cast<double>(b2f(x[t * H + kb * 128 + j]));
                            bg += lut[W.gw[(e * I + n) * H + kb * 128 + j]] * xv;
                            bu += lut[W.uw[(e * I + n) * H + kb * 128 + j]] * xv;
                        }
                        g += bg * static_cast<double>(W.gs[(e * IB + n / 128) * HB + kb]);
                        u += bu * static_cast<double>(W.us[(e * IB + n / 128) * HB + kb]);
                    }
                    mref[n] = silu(g) * u;
                    mgpu[n] = b2f(mid[p * I + n]);
                }
                worst_mid = std::max(worst_mid, rel_l2(mgpu.data(), mref.data(), I));
                // down from the GPU's own BF16 mid
                for (size_t h = 0; h < H; ++h) {
                    double acc = 0;
                    for (size_t ib = 0; ib < IB; ++ib) {
                        double bsum = 0;
                        for (size_t j = 0; j < 128; ++j)
                            bsum += lut[W.dw[(e * H + h) * I + ib * 128 + j]] *
                                    static_cast<double>(b2f(mid[p * I + ib * 128 + j]));
                        acc += bsum * static_cast<double>(W.ds[(e * HB + h / 128) * IB + ib]);
                    }
                    pref[h] = acc;
                    pgpu[h] = part_is_bf16 ? b2f(part_bf[p * H + h]) : part_f32[p * H + h];
                }
                worst_part = std::max(worst_part, rel_l2(pgpu.data(), pref.data(), H));
            }
        }
        std::printf("       class F intermediates: %zu valid pairs, worst mid rel L2 %.3g, worst down-part (%s) rel L2 %.3g\n",
                    n_valid, worst_mid, part_is_bf16 ? "BF16" : "F32", worst_part);
        CHECK(worst_mid <= 6e-3);
        CHECK(worst_part <= (part_is_bf16 ? 6e-3 : 1e-4));
    }

    // ---- end-to-end vs FP64 + determinism ----
    const double kF64Tol = 3e-3;  // BF16 WMMA with exact FP8->BF16 dequant: only BF16 rounding of x / mid remains
    auto e2e = [&](const char* tag, bool skew, size_t T, size_t stride) {
        Run o;
        run(skew, T, false, o);
        std::vector<double> ref;
        ref_rows(skew, T, stride, ref);
        double worst = 0;
        bool finite = true;
        for (size_t t = 0; t < T; t += stride) {
            for (size_t i = 0; i < H; ++i) finite = finite && std::isfinite(o.out[t * H + i]);
            worst = std::max(worst, rel_l2(&o.out[t * H], &ref[t * H], H));
        }
        const std::string nm = std::string("class F ") + tag + " T=" + std::to_string(T) + " vs FP64";
        std::printf("       %s: worst-row rel L2 %.3g (limit %.3g)\n", nm.c_str(), worst, kF64Tol);
        ++g_checks;
        if (!finite || worst > kF64Tol) {
            ++g_failures;
            std::fprintf(stderr, "FAIL [%s]\n", nm.c_str());
        }
    };
    for (size_t T : {size_t(1), size_t(16), size_t(64)}) e2e("random", false, T, 1);
    e2e("random", false, 256, 5);
    for (size_t T : {size_t(1), size_t(5), size_t(17), size_t(65)}) e2e("skewed(cnt=T)", true, T, 1);
    {
        Run a, b;
        run(false, 64, false, a);
        run(false, 64, false, b);
        check_bits("class F determinism (2 runs, T=64)", a.out.data(), b.out.data(), 64 * H * 4);
    }
    {  // Class X on the same ids (incl. invalid pairs) vs FP64, tight
        Run o;
        run(false, 32, true, o);
        std::vector<double> ref;
        ref_rows(false, 32, 1, ref);
        double worst = 0;
        for (size_t t = 0; t < 32; ++t) worst = std::max(worst, rel_l2(&o.out[t * H], &ref[t * H], H));
        std::printf("       class X with invalid ids T=32 vs FP64: worst-row rel L2 %.3g\n", worst);
        CHECK(worst <= 3e-3);
    }
}

// Extra routed-MoE shapes: I=512 (TP=1: kXMaxIb=4, wider WMMA grid), E=256 sparse (1-2 rows/tile), and
// T=2050 > kQ4MoeChunkTokens (chunk-loop indexing). All include invalid ids (-1, [E,256), >=256).
void test_moe_extra() {
    std::printf("[6f] MoE routed extra shapes: I=512, E=256 sparse, T=2050 chunk loop (Class X + Class F)\n");
    Rng r(650);
    const size_t H = kQ4Hidden, K = kQ4MoeTopk;
    double lut[256];
    for (int c = 0; c < 256; ++c) lut[c] = fp8_dec(static_cast<uint8_t>(c));

    auto make_ids = [&](size_t E, size_t T, std::vector<int32_t>& ids, std::vector<float>& wt) {
        ids.assign(T * K, 0);
        wt.assign(T * K, 0.0f);
        for (size_t t = 0; t < T; ++t) {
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
        inject_invalid_ids(ids, T, K, E);
    };

    // Runs one launch of rows [0, T) and returns the F32 output.
    auto launch = [&](const MoeFp8Experts& ex, size_t I, DeviceBuffer& dx, DeviceBuffer& dids,
                      DeviceBuffer& dwt, size_t row0, size_t T, bool exact) {
        auto dout = dalloc(T * H * 4);
        auto ws   = dalloc(moe_routed_workspace_bytes(static_cast<uint32_t>(T), static_cast<uint32_t>(K), static_cast<uint32_t>(I),
                                                      static_cast<uint32_t>(H)));
        CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(row0 * H * 2, T * H * 2), dids.view(row0 * K * 4, T * K * 4),
                                       dwt.view(row0 * K * 4, T * K * 4), ex, dout.view(), ws.view(), static_cast<uint32_t>(T),
                                       static_cast<uint32_t>(K), exact));
        sync();
        return dl<float>(dout.view(), T * H);
    };

    // (E, I, Ts): vs FP64 for both classes.
    struct Cfg { size_t E, I; std::vector<size_t> Ts; };
    for (const Cfg& c : {Cfg{16, 512, {1, 5, 32}}, Cfg{256, 256, {1, 4, 16}}}) {
        const size_t E = c.E, I = c.I, TM = c.Ts.back();
        MoeW W;
        W.E  = E;
        W.gw = gen_fp8(r, E * I * H);
        W.uw = gen_fp8(r, E * I * H);
        W.dw = gen_fp8(r, E * H * I);
        W.gs = gen_scales(r, E * (I / 128) * (H / 128));
        W.us = gen_scales(r, E * (I / 128) * (H / 128));
        W.ds = gen_scales(r, E * (H / 128) * (I / 128));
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
        const auto x = rand_bf16(r, TM * H, 1.0);
        std::vector<int32_t> ids;
        std::vector<float> wt;
        make_ids(E, TM, ids, wt);
        auto dx = dup(x), dids = dup(ids), dwt = dup(wt);
        std::vector<double> ref(TM * H), xd(H);
        for (size_t t = 0; t < TM; ++t) {
            for (size_t i = 0; i < H; ++i) xd[i] = static_cast<double>(b2f(x[t * H + i]));
            moe_routed_ref(W, lut, H, I, xd.data(), &ids[t * K], &wt[t * K], &ref[t * H]);
        }
        for (size_t T : c.Ts) {
            for (bool exact : {true, false}) {
                const auto o = launch(ex, I, dx, dids, dwt, 0, T, exact);
                double worst = 0;
                bool finite = true;
                for (size_t t = 0; t < T; ++t) {
                    for (size_t i = 0; i < H; ++i) finite = finite && std::isfinite(o[t * H + i]);
                    worst = std::max(worst, rel_l2(&o[t * H], &ref[t * H], H));
                }
                const double tol = 3e-3;  // Class X and BF16-WMMA Class F both match FP64 to ~1e-3
                std::printf("       E=%zu I=%zu T=%zu class %c vs FP64: worst-row rel L2 %.3g (limit %.3g)\n", E, I, T,
                            exact ? 'X' : 'F', worst, tol);
                ++g_checks;
                if (!finite || worst > tol) {
                    ++g_failures;
                    std::fprintf(stderr, "FAIL [E=%zu I=%zu T=%zu class %c]\n", E, I, T, exact ? 'X' : 'F');
                }
            }
        }
    }

    {  // T = 2050 > kQ4MoeChunkTokens: chunk loop indexing (E=16, I=256)
        const size_t E = 16, I = 256, T = 2050;
        static_assert(T > kQ4MoeChunkTokens);
        MoeW W;
        W.E  = E;
        W.gw = gen_fp8(r, E * I * H);
        W.uw = gen_fp8(r, E * I * H);
        W.dw = gen_fp8(r, E * H * I);
        W.gs = gen_scales(r, E * (I / 128) * (H / 128));
        W.us = gen_scales(r, E * (I / 128) * (H / 128));
        W.ds = gen_scales(r, E * (H / 128) * (I / 128));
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
        const auto x = rand_bf16(r, T * H, 1.0);
        std::vector<int32_t> ids;
        std::vector<float> wt;
        make_ids(E, T, ids, wt);
        auto dx = dup(x), dids = dup(ids), dwt = dup(wt);
        const auto ox = launch(ex, I, dx, dids, dwt, 0, T, true);
        for (size_t row : {size_t(0), size_t(1), size_t(2047), size_t(2048), size_t(2049)}) {
            const auto o1 = launch(ex, I, dx, dids, dwt, row, 1, true);
            const std::string nm = "routed T=2050 Class X row " + std::to_string(row) + " vs T=1";
            check_bits(nm.c_str(), &ox[row * H], o1.data(), H * 4);
        }
        const auto fa = launch(ex, I, dx, dids, dwt, 0, T, false);
        const auto fb = launch(ex, I, dx, dids, dwt, 0, T, false);
        bool finite = true;
        for (float v : fa) finite = finite && std::isfinite(v);
        CHECK(finite);
        check_bits("routed T=2050 Class F determinism (2 runs)", fa.data(), fb.data(), T * H * 4);
    }
}

// Class F shared-expert elementwise stages (the GEMMs are hipBLASLt in the graph): silu*mul, sgate, scale-add.
void test_moe_shared_f_helpers() {
    std::printf("[6e] MoE shared expert Class F helpers (silu*mul, sgate, scale-add)\n");
    Rng r(640);
    const size_t H = kQ4Hidden, I = 256, T = 19;
    std::vector<float> g(T * I), u(T * I), shared(T * H), routed(T * H);
    for (auto& v : g) v = static_cast<float>(r.gauss() * 2.0);
    for (auto& v : u) v = static_cast<float>(r.gauss());
    for (auto& v : shared) v = static_cast<float>(r.gauss());
    for (auto& v : routed) v = static_cast<float>(r.gauss() * 0.5);
    const auto x = rand_bf16(r, T * H, 1.0), gi = rand_bf16(r, H, 0.05);
    auto dg = dup(g), du = dup(u), dsh = dup(shared), drt = dup(routed), dx = dup(x), dgi = dup(gi);
    auto dmid = dalloc(T * I * 2), dsg = dalloc(T * 4);
    CHECK_OK(launch_moe_shared_act(*gpu.st, dg.view(), du.view(), dx.view(), dgi.view(), dmid.view(), dsg.view(),
                                   static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(I)));
    auto o_f32 = dalloc(T * H * 4), o_bf = dalloc(T * H * 2), o_nr = dalloc(T * H * 4);
    CHECK_OK(launch_moe_shared_scale_add(*gpu.st, drt.view(), dsh.view(), dsg.view(), o_f32.view(), Q4DType::F32,
                                         static_cast<uint32_t>(T), static_cast<uint32_t>(H)));
    CHECK_OK(launch_moe_shared_scale_add(*gpu.st, drt.view(), dsh.view(), dsg.view(), o_bf.view(), Q4DType::BF16,
                                         static_cast<uint32_t>(T), static_cast<uint32_t>(H)));
    CHECK_OK(launch_moe_shared_scale_add(*gpu.st, DeviceView{}, dsh.view(), dsg.view(), o_nr.view(), Q4DType::F32,
                                         static_cast<uint32_t>(T), static_cast<uint32_t>(H)));
    CHECK_OK(launch_moe_shared_scale_add(*gpu.st, drt.view(), dsh.view(), dsg.view(), drt.view(), Q4DType::F32,
                                         static_cast<uint32_t>(T), static_cast<uint32_t>(H)));  // in place
    sync();
    const auto mid = dl<uint16_t>(dmid.view(), T * I);
    const auto sg  = dl<float>(dsg.view(), T);
    const auto f32 = dl<float>(o_f32.view(), T * H), nr = dl<float>(o_nr.view(), T * H), al = dl<float>(drt.view(), T * H);
    const auto bf  = dl<uint16_t>(o_bf.view(), T * H);
    Acc am("shared_act mid"), as("shared_act sgate"), a1("scale_add F32"), a2("scale_add BF16"), a3("scale_add routed=empty"),
        a4("scale_add in-place");
    for (size_t i = 0; i < T * I; ++i) am.bf(mid[i], silu(static_cast<double>(g[i])) * static_cast<double>(u[i]), i, 1e-6);
    std::vector<double> sgr(T);
    for (size_t t = 0; t < T; ++t) {
        double a = 0;
        for (size_t i = 0; i < H; ++i) a += static_cast<double>(b2f(gi[i])) * static_cast<double>(b2f(x[t * H + i]));
        sgr[t] = sigm(a);
        as.f32(sg[t], sgr[t], t, 1e-4, 2e-5);
    }
    for (size_t i = 0; i < T * H; ++i) {
        const double sh  = sgr[i / H] * static_cast<double>(shared[i]);
        const double ref = static_cast<double>(routed[i]) + sh;
        a1.f32(f32[i], ref, i, 1e-4, 2e-5);
        a2.bf(bf[i], ref, i, 3e-3);
        a3.f32(nr[i], sh, i, 1e-4, 2e-5);
        a4.f32(al[i], ref, i, 1e-4, 2e-5);
    }
    am.finish();
    as.finish();
    a1.finish();
    a2.finish();
    a3.finish();
    a4.finish();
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

    // rows_exact: single-row launches reproduce the R-row launch bit-for-bit across {4, 16, 17} and I in {256, 512}.
    for (const size_t Ichk : {size_t(256), size_t(512)}) {
        const auto dgw_c = dup(rand_bf16(r, Ichk * H, 0.5)), duw_c = dup(rand_bf16(r, Ichk * H, 0.5));
        const auto ddw_c = dup(rand_bf16(r, H * Ichk, 0.5));
        MoeSharedExpert shc{};
        shc.gate_w = dgw_c.view(); shc.up_w = duw_c.view(); shc.down_w = ddw_c.view();
        shc.gate_inp = dgi.view(); shc.hidden = static_cast<uint32_t>(H); shc.inter = static_cast<uint32_t>(Ichk);
        for (const size_t R : {size_t(4), size_t(16), size_t(17)}) {
            const auto xR = rand_bf16(r, R * H, 1.0);
            std::vector<float> rtR(R * H);
            for (auto& v : rtR) v = static_cast<float>(r.gauss());
            auto dxR = dup(xR), drtR = dup(rtR);
            auto wsR = dalloc(moe_shared_workspace_bytes(static_cast<uint32_t>(R), static_cast<uint32_t>(Ichk)));
            auto oR  = dalloc(R * H * 4);
            CHECK_OK(launch_moe_shared_combine(*gpu.st, dxR.view(), shc, drtR.view(), oR.view(), Q4DType::F32,
                                               wsR.view(), static_cast<uint32_t>(R)));
            sync();
            const auto full = dl<float>(oR.view(), R * H);
            auto ws1 = dalloc(moe_shared_workspace_bytes(1u, static_cast<uint32_t>(Ichk)));
            auto o1  = dalloc(H * 4);
            for (const size_t t : {size_t(0), R / 2, R - 1}) {
                CHECK_OK(launch_moe_shared_combine(*gpu.st, dxR.view(t * H * 2, H * 2), shc,
                                                   drtR.view(t * H * 4, H * 4), o1.view(), Q4DType::F32, ws1.view(), 1));
                sync();
                const auto h1 = dl<float>(o1.view(), H);
                const std::string nm = "shared_combine rows_exact I=" + std::to_string(Ichk) + " T=1 vs T=" +
                                       std::to_string(R) + " row " + std::to_string(t);
                check_bits(nm.c_str(), h1.data(), &full[t * H], H * 4);
            }
        }
    }
}

// ---- Slice 3E-1: argmax / fused embed+enter / fused topk+bucket ----
void test_argmax() {
    std::printf("[3e1] launch_q4_argmax_f32\n");
    const uint32_t V = 124160, R = 6;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    Rng r(3101);
    std::vector<float> lg(size_t(R) * V);
    for (auto& v : lg) v = static_cast<float>(r.gauss());
    float* row;
    row = &lg[0 * V];  row[77000] = 9.0f;                                   // plain winner
    row = &lg[1 * V];  row[123999] = 7.0f; row[512] = 7.0f; row[31] = 7.0f; // tie -> lowest index (31)
    row = &lg[2 * V];  for (uint32_t i = 0; i < V; ++i) row[i] = -inf;      // all -inf -> 0
    row = &lg[3 * V];  for (uint32_t i = 0; i < V; ++i) row[i] = nan;       // all NaN -> 0
    row = &lg[4 * V];                                                       // NaN never wins, finite beats -inf
    for (uint32_t i = 0; i < V; ++i) row[i] = -inf;
    row[5] = nan; row[V - 1] = -3.0e30f;
    row = &lg[5 * V];                                                       // tie across first / last
    for (uint32_t i = 0; i < V; ++i) row[i] = std::min(row[i], 3.0f);       // background cannot beat the tie
    row[0] = 4.0f; row[V - 1] = 4.0f; row[1024] = nan;
    auto dlg = dup(lg);
    auto dids = dalloc(R * 4), dval = dalloc(R * 4);
    CHECK_OK(launch_q4_argmax_f32(*gpu.st, dlg.view(), dids.view(), dval.view(), R, V));
    sync();
    const auto ids = dl<int32_t>(dids.view(), R);
    const auto val = dl<float>(dval.view(), R);
    const int32_t expect[R] = {77000, 31, 0, 0, static_cast<int32_t>(V - 1), 0};
    for (uint32_t i = 0; i < R; ++i) {
        CHECK(ids[i] == expect[i]);
        if (ids[i] != expect[i]) std::printf("  row %u: got %d expected %d\n", i, ids[i], expect[i]);
    }
    CHECK(val[0] == 9.0f && val[1] == 7.0f && val[4] == -3.0e30f && val[5] == 4.0f);
    std::printf("  ok   argmax ties/-inf/NaN, V=%u\n", V);
}

void test_multi_linear() {
    std::printf("[3e1b] launch_q4_multi_linear_bf16 == separate launch_dense_gemv_bf16\n");
    struct Cfg {
        const char*           name;
        uint32_t              K;
        std::vector<uint32_t> n;
    };
    const std::vector<Cfg> cfgs = {{"gdn", 2048, {2048, 2048, 16, 16}},
                                   {"gqa", 2048, {4096, 256, 256, 640}},
                                   {"tiny", 64, {24, 8, 8, 8}},
                                   {"odd-n", 64, {7, 5, 3}}};
    Rng r(3201);
    for (const auto& c : cfgs) {
        const uint32_t S = static_cast<uint32_t>(c.n.size());
        const auto     x = rand_bf16(r, size_t(32) * c.K, 1.0);
        auto           dx = dup(x);
        std::vector<DeviceBuffer> dw(S);
        for (uint32_t i = 0; i < S; ++i) dw[i] = dup(rand_bf16(r, size_t(c.n[i]) * c.K, 0.05));
        for (const bool f32 : {false, true}) {
            const uint64_t ob = f32 ? 4u : 2u;
            std::vector<std::vector<uint8_t>> t1(S);  // T=1 outputs (== row 0 of every larger T: rows_exact)
            for (const uint32_t T : {1u, 3u, 8u, 17u}) {
                std::vector<DeviceBuffer>      yf(S), yr(S);
                std::vector<MultiLinearTarget> tg(S);
                for (uint32_t i = 0; i < S; ++i) {
                    yf[i]   = dalloc(uint64_t(T) * c.n[i] * ob);
                    yr[i]   = dalloc(uint64_t(T) * c.n[i] * ob);
                    tg[i].w = dw[i].view();
                    tg[i].y = yf[i].view();
                    tg[i].n = c.n[i];
                    kernels::DenseGemvParams gp{};
                    gp.num_rows = T;
                    gp.out_rows = c.n[i];
                    gp.in_cols  = c.K;
                    gp.flags    = 2u | 4u;  // fresh allocations are 16-B aligned
                    kernels::launch_dense_gemv_bf16(gpu.st->native_handle(), dw[i].view().dev_ptr, dx.view().dev_ptr,
                                                    nullptr, yr[i].view().dev_ptr, f32, gp);
                }
                CHECK_OK(launch_q4_multi_linear_bf16(*gpu.st, dx.view(), tg.data(), S, T, c.K, f32));
                sync();
                bool same = true;
                for (uint32_t i = 0; i < S; ++i) {
                    const auto a = dl<uint8_t>(yf[i].view(), size_t(T) * c.n[i] * ob);
                    const auto b = dl<uint8_t>(yr[i].view(), size_t(T) * c.n[i] * ob);
                    same = same && (a == b);
                    if (T == 1u) t1[i] = a;
                    else same = same && std::equal(t1[i].begin(), t1[i].end(), a.begin());
                }
                CHECK(same);
                std::printf("  %s %-5s T=%2u K=%u: %s\n", f32 ? "f32 " : "bf16", c.name, T, c.K,
                            same ? "bit-identical" : "MISMATCH");
            }
        }
    }
}

void test_hc_enter_embed() {
    std::printf("[3e1] launch_hc_enter_embed\n");
    const uint32_t V = 300, H = kQ4Hidden, HC = kQ4HcCount;
    Rng r(3102);
    std::vector<uint16_t> tab(size_t(V) * H);
    for (auto& v : tab) v = f2b(static_cast<float>(r.gauss()));
    auto dtab = dup(tab);
    for (const uint32_t T : {1u, 17u}) {
        std::vector<int32_t> tok(T);
        for (uint32_t t = 0; t < T; ++t) tok[t] = static_cast<int32_t>((t * 37u + 5u) % V);
        tok[T - 1] = static_cast<int32_t>(V - 1);
        auto dtok = dup(tok);
        auto dx = dalloc(uint64_t(T) * H * 2), dh = dalloc(uint64_t(T) * HC * H * 2);
        auto rx = dalloc(uint64_t(T) * H * 2), rh = dalloc(uint64_t(T) * HC * H * 2);
        CHECK_OK(launch_hc_enter_embed(*gpu.st, dtab.view(), dtok.view(), dx.view(), dh.view(), T));
        for (uint32_t t = 0; t < T; ++t)  // reference: explicit row copy + launch_hc_enter
            CHECK_OK(gpu.st->copy_d2d_async(dtab.view(uint64_t(tok[t]) * H * 2, uint64_t(H) * 2),
                                            rx.view(uint64_t(t) * H * 2, uint64_t(H) * 2), uint64_t(H) * 2));
        CHECK_OK(launch_hc_enter(*gpu.st, rx.view(), rh.view(), T));
        sync();
        const auto gx = dl<uint16_t>(dx.view(), size_t(T) * H), gh = dl<uint16_t>(dh.view(), size_t(T) * HC * H);
        const auto ex = dl<uint16_t>(rx.view(), size_t(T) * H), eh = dl<uint16_t>(rh.view(), size_t(T) * HC * H);
        check_bits(("hc_enter_embed x T=" + std::to_string(T)).c_str(), gx.data(), ex.data(), gx.size() * 2);
        check_bits(("hc_enter_embed h T=" + std::to_string(T)).c_str(), gh.data(), eh.data(), gh.size() * 2);
    }
}

void test_topk_and_bucket() {
    std::printf("[3e1] launch_moe_topk_and_bucket\n");
    const uint32_t E = 256, K = kQ4MoeTopk;
    for (const uint32_t T : {1u, 5u, 16u}) {
        Rng r(3103 + T);
        std::vector<float> lg(size_t(T) * E);
        for (auto& v : lg) v = static_cast<float>(r.gauss() * 2.0);
        for (uint32_t e = 0; e < E; ++e) lg[(T - 1) * E + e] = 0.25f;  // all-tie row
        auto dl_ = dup(lg);
        auto dids = dalloc(uint64_t(T) * K * 4), dw = dalloc(uint64_t(T) * K * 4);
        auto dids2 = dalloc(uint64_t(T) * K * 4), dw2 = dalloc(uint64_t(T) * K * 4);
        auto ws = dalloc(moe_routed_workspace_bytes(T, K, 256));
        CHECK_OK(launch_moe_topk_softmax(*gpu.st, dl_.view(), dids.view(), dw.view(), T, E, K, true));
        CHECK_OK(launch_moe_topk_and_bucket(*gpu.st, dl_.view(), dids2.view(), dw2.view(), ws.view(), T, E, K, true));
        sync();
        const auto ids = dl<int32_t>(dids.view(), size_t(T) * K), ids2 = dl<int32_t>(dids2.view(), size_t(T) * K);
        const auto w = dl<float>(dw.view(), size_t(T) * K), w2 = dl<float>(dw2.view(), size_t(T) * K);
        check_bits(("fused topk ids T=" + std::to_string(T)).c_str(), ids.data(), ids2.data(), ids.size() * 4);
        check_bits(("fused topk w T=" + std::to_string(T)).c_str(), w.data(), w2.data(), w.size() * 4);

        const auto L    = moe_routed_ws_layout(T, K, 256);
        const auto meta = dl<uint32_t>(ws.view(L.meta, uint64_t(kQ4MoeMetaInts) * 4), kQ4MoeMetaInts);
        const auto srt  = dl<uint32_t>(ws.view(L.sorted, uint64_t(T) * K * 4), size_t(T) * K);
        std::vector<uint32_t> cnt(E, 0);
        for (const int32_t e : ids) ++cnt[static_cast<uint32_t>(e)];
        uint32_t n_act = 0, off = 0;
        size_t   bad = 0;
        for (uint32_t e = 0; e < E; ++e) {
            bad += (meta[kQ4MoeMetaCnt + e] != cnt[e]);
            bad += (meta[kQ4MoeMetaOffs + e] != off);
            if (cnt[e] != 0) {
                bad += (static_cast<uint32_t>(meta[kQ4MoeMetaAct + n_act]) != e);
                ++n_act;
                std::vector<uint32_t> got(srt.begin() + off, srt.begin() + off + cnt[e]), want;
                for (uint32_t p = 0; p < T * K; ++p)
                    if (static_cast<uint32_t>(ids[p]) == e) want.push_back(p);
                std::sort(got.begin(), got.end());
                bad += (got != want);
            }
            off += cnt[e];
        }
        bad += (meta[kQ4MoeMetaOffs + E] != T * K) + (meta[kQ4MoeMetaScal] != n_act);
        CHECK(bad == 0);
        std::printf("  ok   fused cnt/offs/act/n_act/sorted exact T=%u (n_act=%u, bad=%zu)\n", T, n_act, bad);
    }
}

// launch_moe_topk_and_bucket + launch_moe_fp8_routed(prebucketed = true) == unfused topk_softmax + routed(prebucketed = false),
// bit-for-bit, for rows_exact in {true, false} (Class X and, for T <= 16, the Class F small-batch route).
void test_moe_prebucketed() {
    std::printf("[3e1] launch_moe_fp8_routed prebucketed == unfused\n");
    Rng r(3104);
    const size_t E = 32, H = kQ4Hidden, I = 256, K = kQ4MoeTopk;
    const auto gw = gen_fp8(r, E * I * H), uw = gen_fp8(r, E * I * H), dw = gen_fp8(r, E * H * I);
    const auto gs = gen_scales(r, E * (I / 128) * (H / 128)), us = gen_scales(r, E * (I / 128) * (H / 128)),
               ds = gen_scales(r, E * (H / 128) * (I / 128));
    auto dgw = dup(gw), duw = dup(uw), ddw = dup(dw), dgs = dup(gs), dus = dup(us), dds = dup(ds);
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
    for (const uint32_t T : {1u, 5u, 16u}) {
        std::vector<float> lg(size_t(T) * E);
        for (auto& v : lg) v = static_cast<float>(r.gauss() * 2.0);
        const auto x = rand_bf16(r, size_t(T) * H, 1.0);
        auto dlg = dup(lg), dx = dup(x);
        const uint64_t wb = moe_routed_workspace_bytes(T, static_cast<uint32_t>(K), static_cast<uint32_t>(I), static_cast<uint32_t>(H));
        for (const bool exact : {true, false}) {
            auto ids_a = dalloc(uint64_t(T) * K * 4), w_a = dalloc(uint64_t(T) * K * 4);
            auto ids_b = dalloc(uint64_t(T) * K * 4), w_b = dalloc(uint64_t(T) * K * 4);
            auto out_a = dalloc(uint64_t(T) * H * 4), out_b = dalloc(uint64_t(T) * H * 4);
            auto ws_a = dalloc(wb), ws_b = dalloc(wb);
            CHECK_OK(launch_moe_topk_softmax(*gpu.st, dlg.view(), ids_a.view(), w_a.view(), T, static_cast<uint32_t>(E),
                                             static_cast<uint32_t>(K), true));
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), ids_a.view(), w_a.view(), ex, out_a.view(), ws_a.view(), T,
                                           static_cast<uint32_t>(K), exact, false));
            CHECK_OK(launch_moe_topk_and_bucket(*gpu.st, dlg.view(), ids_b.view(), w_b.view(), ws_b.view(), T,
                                                static_cast<uint32_t>(E), static_cast<uint32_t>(K), true));
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), ids_b.view(), w_b.view(), ex, out_b.view(), ws_b.view(), T,
                                           static_cast<uint32_t>(K), exact, true));
            sync();
            const auto oa = dl<float>(out_a.view(), size_t(T) * H), ob = dl<float>(out_b.view(), size_t(T) * H);
            const std::string nm = std::string("prebucketed routed == unfused T=") + std::to_string(T) +
                                   (exact ? " rows_exact" : " class F");
            check_bits(nm.c_str(), oa.data(), ob.data(), oa.size() * 4);
        }
    }
}

// ============================================================================
// FITQ kernels (core/kernels/fitq_launchers.hpp): Qwen4 SiLU-SwiGLU heterogeneous MoE, Plain8 dense (F32 out),
// Int8Row embedding lookup. Host references: `fitq_matmul_a8_ref` (§9.3 integer-form GEMM) + FP32 SiLU SwiGLU.
// ============================================================================

// Positive normal fp16 encoder (test scales only; v in [2^-14, 65504)).
uint16_t f2h_pos(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t e = ((u >> 23) & 0xFFu) - 127u + 15u;
    return static_cast<uint16_t>((e << 10) | ((u >> 13) & 0x3FFu));
}

uint32_t rand_u32(Rng& r) { return static_cast<uint32_t>(r.u64() >> 16); }

void report_rel(const char* what, double rel, double tol) {
    ++g_checks;
    if (!(rel < tol)) {
        ++g_failures;
        std::fprintf(stderr, "CHECK FAILED %s: rel_l2 %.3e >= %.1e\n", what, rel, tol);
    } else {
        std::printf("  ok  %-52s rel_l2 %.3e (< %.1e)\n", what, rel, tol);
    }
}

void test_fitq_silu_moe_cfg(uint32_t H, uint32_t rot_in, uint32_t I = 256u) {
    constexpr uint32_t E = 16, topk = 8, rot_out = 128, w2_rot_in = 256;
    namespace fk = magneto::kernels;
    Rng r(0xF1710ULL + H);
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,  FitqCodeType::T3P5,
                                                 FitqCodeType::T4, FitqCodeType::T5,   FitqCodeType::T6};
    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};

    // ---- heterogeneous per-expert weights (random payload words; code types differ per expert / per matrix) ----
    std::vector<uint32_t> slab13, slab2, ect13(E), ect2(E);
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    std::vector<int32_t> b13[kFitqNumCodeTypes], b2[kFitqNumCodeTypes];
    uint32_t mask13 = 0u, mask2 = 0u;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = e % 7u, c2 = (e * 3u + 1u) % 7u;
        ect13[e] = c13;
        ect2[e]  = c2;
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e].payload_offset_u32 = slab13.size();
        d13[e].unit               = units[c13];
        d13[e].code_type          = c13;
        d2[e].payload_offset_u32  = slab2.size();
        d2[e].unit                = units[c2];
        d2[e].code_type           = c2;
        mask13 |= 1u << c13;
        mask2 |= 1u << c2;
        b13[c13].push_back(static_cast<int32_t>(e));
        b2[c2].push_back(static_cast<int32_t>(e));
        const size_t n13 = size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W;
        const size_t n2  = size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W;
        for (size_t i = 0; i < n13; ++i) slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < n2; ++i) slab2.push_back(rand_u32(r));
    }
    const uint32_t w13_os_words = (2u * I + 31u) / 32u, w2_os_words = (H + 31u) / 32u, w2_sin_words = (I + 31u) / 32u;
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.2f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.2f * static_cast<float>(r.uni()));
    std::vector<uint32_t> sin13((H + 31u) / 32u), os13(size_t(E) * w13_os_words), sin2(size_t(E) * w2_sin_words),
        os2(size_t(E) * w2_os_words);
    for (auto& w : sin13) w = rand_u32(r);
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);

    auto d_slab13 = dup(slab13), d_slab2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
         d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());

    DeviceBuffer d_b13[kFitqNumCodeTypes], d_b2[kFitqNumCodeTypes];
    uint32_t     n13[kFitqNumCodeTypes]{}, n2[kFitqNumCodeTypes]{};
    const void*  q13[kFitqNumCodeTypes]{};
    const void*  q2[kFitqNumCodeTypes]{};
    for (uint32_t c = 0; c < kFitqNumCodeTypes; ++c) {
        n13[c] = static_cast<uint32_t>(b13[c].size());
        n2[c]  = static_cast<uint32_t>(b2[c].size());
        if (n13[c] != 0u) { d_b13[c] = dup(b13[c]); q13[c] = d_b13[c].dev_ptr(); }
        if (n2[c] != 0u) { d_b2[c] = dup(b2[c]); q2[c] = d_b2[c].dev_ptr(); }
    }

    void* st = gpu.st->native_handle();
    for (const uint32_t T : {1u, 5u, 6u, 32u}) {
        const uint32_t P = T * topk;
        const auto     x = rand_bf16(r, size_t(T) * H, 1.0);
        std::vector<float> xf(x.size());
        for (size_t i = 0; i < x.size(); ++i) xf[i] = b2f(x[i]);
        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {  // 8 distinct experts per token (stride 2 mod 16 + parity offset)
                eids[t * topk + k] = static_cast<int32_t>((t * 5u + k * 2u + (t & 1u)) % E);
                ewts[t * topk + k] = 0.125f + 0.01f * static_cast<float>(k);
            }
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
             d_midsum = dalloc(P * 4u);
        auto d_out = dalloc(size_t(T) * H * 2u);
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::FitqMoeParams mp{};
        mp.num_rows    = T;
        mp.num_experts = E;
        mp.topk        = topk;
        mp.hidden_size = H;
        mp.inter_size  = I;
        mp.rot_in      = rot_in;
        mp.rot_out     = rot_out;
        mp.activation  = fk::FitqMoeActivation::SiluSwiglu;

        auto run_simt_pairs = [&](DeviceBuffer& d_y_pair) {
            fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_eids.dev_ptr(),
                                                d_ewts.dev_ptr(), d_slab13.dev_ptr(), p13, mask13, d_sr13.dev_ptr(),
                                                d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                                d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), mp, nullptr);
            fk::launch_fitq_moe_w2_het_a8_simt(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                               d_eids.dev_ptr(), d_slab2.dev_ptr(), p2, mask2, d_sr2.dev_ptr(),
                                               d_os2.dev_ptr(), d_y_pair.dev_ptr(), mp);
        };

        std::vector<uint16_t> out_simt;
        if (T <= 5u) {  // decode / small verify: SIMT w13 (ref nullptr vs Split-K) + split-K w2 with fused combine
            auto d_ws  = dalloc(size_t(16u) * P * H * 4u);
            auto d_ws1 = dalloc(size_t(16u) * P * H * 4u);
            // Reference path (splitk_ws = nullptr)
            fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_eids.dev_ptr(),
                                                d_ewts.dev_ptr(), d_slab13.dev_ptr(), p13, mask13, d_sr13.dev_ptr(),
                                                d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                                d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), mp, nullptr);
            fk::launch_fitq_moe_w2_het_a8_simt_combine(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                       d_eids.dev_ptr(), d_slab2.dev_ptr(), p2, mask2, d_sr2.dev_ptr(),
                                                       d_os2.dev_ptr(), d_ws.dev_ptr(), d_out.dev_ptr(), mp, false);
            sync();
            const auto mid8_ref  = dl<int8_t>(d_mid8.view(), size_t(P) * I);
            const auto midmax_ref = dl<float>(d_midmax.view(), P);
            const auto midsum_ref = dl<int32_t>(d_midsum.view(), P);
            const auto out_ref    = dl<uint16_t>(d_out.view(), size_t(T) * H);

            // Split-K path (splitk_ws = d_ws1.dev_ptr()) -> 0-bit-diff when H == 2048 & (I == 256 or 512)
            auto d_mid8_sk = dalloc(size_t(P) * I), d_midmax_sk = dalloc(P * 4u), d_midsum_sk = dalloc(P * 4u);
            auto d_out_sk  = dalloc(size_t(T) * H * 2u);
            fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_eids.dev_ptr(),
                                                d_ewts.dev_ptr(), d_slab13.dev_ptr(), p13, mask13, d_sr13.dev_ptr(),
                                                d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                                d_mid8_sk.dev_ptr(), d_midmax_sk.dev_ptr(), d_midsum_sk.dev_ptr(), mp,
                                                d_ws1.dev_ptr());
            fk::launch_fitq_moe_w2_het_a8_simt_combine(st, d_mid8_sk.dev_ptr(), d_midmax_sk.dev_ptr(), d_midsum_sk.dev_ptr(),
                                                       d_eids.dev_ptr(), d_slab2.dev_ptr(), p2, mask2, d_sr2.dev_ptr(),
                                                       d_os2.dev_ptr(), d_ws.dev_ptr(), d_out_sk.dev_ptr(), mp, false);
            sync();
            const std::string sk_tag = "fitq silu splitk H=" + std::to_string(H) + " I=" + std::to_string(I) + " T=" + std::to_string(T);
            check_bits((sk_tag + " mid_a8").c_str(), dl<int8_t>(d_mid8_sk.view(), size_t(P) * I).data(), mid8_ref.data(), size_t(P) * I);
            check_bits((sk_tag + " mid_amax").c_str(), dl<float>(d_midmax_sk.view(), P).data(), midmax_ref.data(), P * 4u);
            check_bits((sk_tag + " mid_suma").c_str(), dl<int32_t>(d_midsum_sk.view(), P).data(), midsum_ref.data(), P * 4u);
            check_bits((sk_tag + " out").c_str(), dl<uint16_t>(d_out_sk.view(), size_t(T) * H).data(), out_ref.data(), size_t(T) * H * 2u);
        } else {  // prefill / large verify: grouped INT8 WMMA with deterministic scatter-combine
            if (T <= 16u) {  // SIMT cross-check (R <= 16)
                auto d_ypair = dalloc(size_t(P) * H * 2u), d_osimt = dalloc(size_t(T) * H * 2u);
                run_simt_pairs(d_ypair);
                fk::launch_fitq_moe_combine_bf16(st, d_ypair.dev_ptr(), d_osimt.dev_ptr(), T, topk, H);
                sync();
                out_simt = dl<uint16_t>(d_osimt.view(), size_t(T) * H);
            }
            auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_tpos = dalloc(P * 4u), d_src = dalloc(P * 4u);
            auto d_as = dalloc(size_t(P) * H), d_ams = dalloc(P * 4u), d_sms = dalloc(P * 4u), d_wts = dalloc(P * 4u);
            auto d_yp = dalloc(size_t(P) * H * 2u);
            fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_tpos.dev_ptr(),
                                           d_src.dev_ptr(), T, E, topk);
            fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                          d_src.dev_ptr(), d_as.dev_ptr(), d_ams.dev_ptr(), d_sms.dev_ptr(),
                                          d_wts.dev_ptr(), P, topk, H);
            fk::launch_fitq_moe_w13_het_a8_wmma(st, d_as.dev_ptr(), d_ams.dev_ptr(), d_sms.dev_ptr(), d_wts.dev_ptr(),
                                                d_off.dev_ptr(), d_slab13.dev_ptr(), p13, n13, q13, d_sr13.dev_ptr(),
                                                d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                                d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
            fk::launch_fitq_moe_w2_het_a8_wmma(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                               d_off.dev_ptr(), d_slab2.dev_ptr(), p2, n2, q2, d_sr2.dev_ptr(),
                                               d_os2.dev_ptr(), d_yp.dev_ptr(), T, mp);
            fk::launch_fitq_moe_scatter_combine_bf16(st, d_yp.dev_ptr(), d_tpos.dev_ptr(), d_out.dev_ptr(), T, topk, H);
            sync();
        }
        const auto out = dl<uint16_t>(d_out.view(), size_t(T) * H);

        // ---- host reference (SiLU SwiGLU, wt baked into mid, unweighted combine) for a few rows ----
        double num = 0, den = 0;
        const uint32_t rows[3] = {0u, T > 2u ? 1u : 0u, T - 1u};
        for (const uint32_t t : rows) {
            std::vector<double> ref(H, 0.0);
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t p = t * topk + k;
                const uint32_t e = static_cast<uint32_t>(eids[p]);
                std::vector<float> gu(2u * I), mid(I), y(H);
                fitq_matmul_a8_ref(xf.data() + size_t(t) * H, 1, 2u * I, H, FitqStorageKind::Packed, cts[ect13[e]],
                                   units[ect13[e]], slab13.data() + d13[e].payload_offset_u32, sr13.data() + size_t(e) * 2u * I,
                                   rot_in, sin13.data(), rot_out, os13.data() + size_t(e) * w13_os_words, gu.data());
                for (uint32_t i = 0; i < I; ++i) {
                    const float g = gu[i], u = gu[I + i];
                    mid[i]        = b2f(f2b((g / (1.0f + std::exp(-g))) * u * ewts[p]));
                }
                fitq_matmul_a8_ref(mid.data(), 1, H, I, FitqStorageKind::Packed, cts[ect2[e]], units[ect2[e]],
                                   slab2.data() + d2[e].payload_offset_u32, sr2.data() + size_t(e) * H, w2_rot_in,
                                   sin2.data() + size_t(e) * w2_sin_words, rot_out, os2.data() + size_t(e) * w2_os_words,
                                   y.data());
                for (uint32_t c = 0; c < H; ++c) ref[c] += static_cast<double>(b2f(f2b(y[c])));
            }
            for (uint32_t c = 0; c < H; ++c) {
                const double g = static_cast<double>(b2f(out[size_t(t) * H + c]));
                num += (g - ref[c]) * (g - ref[c]);
                den += ref[c] * ref[c];
            }
        }
        const std::string nm = std::string("fitq silu moe ") + (T <= 5u ? "simt+combine" : "wmma") + " H=" + std::to_string(H) +
                               " T=" + std::to_string(T) + " vs host";
        report_rel(nm.c_str(), std::sqrt(num / std::max(den, 1e-30)), 3e-2);
        if (!out_simt.empty()) {
            report_rel((std::string("fitq silu moe wmma vs simt H=") + std::to_string(H) + " T=" + std::to_string(T)).c_str(),
                       rel_l2(out.data(), out_simt.data(), out.size()) , 1e-3);
        }
    }
}

void test_fitq_silu_moe_and_dense() {
    test_fitq_silu_moe_cfg(256u, 256u, 256u);
    test_fitq_silu_moe_cfg(2048u, 2048u, 256u);
    test_fitq_silu_moe_cfg(2048u, 2048u, 512u);

    // Property test for fast2048 WHT + A8 quantizer (K = 2048, 4096; M = 1, 4, 16) vs CPU reference.
    auto wht_cpu = [](float* p, uint32_t blk) {
        for (uint32_t step = 1u; step < blk; step <<= 1) {
            for (uint32_t i = 0u; i < blk; i += step * 2u) {
                for (uint32_t j = 0u; j < step; ++j) {
                    const float a = p[i + j];
                    const float b = p[i + j + step];
                    p[i + j]        = a + b;
                    p[i + j + step] = a - b;
                }
            }
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(blk));
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    };
    namespace fk = magneto::kernels;
    Rng r(0x2048F17ULL);
    void* st = gpu.st->native_handle();
    for (const uint32_t K : {2048u, 4096u}) {
        std::vector<uint32_t> sin(K / 32u);
        for (auto& v : sin) v = rand_u32(r);
        auto d_sin = dup(sin);
        for (const uint32_t M : {1u, 4u, 16u}) {
            const auto x = rand_bf16(r, size_t(M) * K, 1.5);
            auto d_x = dup(x);
            auto d_a = dalloc(size_t(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), M, K, 2048u);
            sync();
            const auto ga    = dl<int8_t>(d_a.view(), size_t(M) * K);
            const auto gamax = dl<float>(d_amax.view(), M);
            const auto gsuma = dl<int32_t>(d_suma.view(), M);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> xv(K);
                for (uint32_t c = 0; c < K; ++c) {
                    const uint32_t wd = sin[c >> 5];
                    const float sg = ((wd >> (c & 31u)) & 1u) ? -1.0f : 1.0f;
                    xv[c] = b2f(x[size_t(m) * K + c]) * sg;
                }
                for (uint32_t base = 0; base < K; base += 2048u) wht_cpu(xv.data() + base, 2048u);
                float ref_max = 1e-8f;
                for (uint32_t c = 0; c < K; ++c) ref_max = std::max(ref_max, std::fabs(xv[c]));
                const float rel_amax = std::fabs(gamax[m] - ref_max) / ref_max;
                CHECK(rel_amax < 1e-5f);
                const float inv_s = 127.0f / ref_max;
                int max_diff = 0;
                int32_t got_sum = 0;
                for (uint32_t c = 0; c < K; ++c) {
                    int32_t rq = static_cast<int32_t>(std::rintf(xv[c] * inv_s));
                    rq = std::clamp(rq, -127, 127);
                    max_diff = std::max(max_diff, std::abs(int(ga[size_t(m) * K + c]) - rq));
                    got_sum += int32_t(ga[size_t(m) * K + c]);
                }
                CHECK(max_diff <= 1);
                CHECK(got_sum == gsuma[m]);
            }
        }
    }
}

void test_fitq_dense_plain8_and_embed() {
    namespace fk = magneto::kernels;
    Rng        r(0xF1711ULL);
    void*      st = gpu.st->native_handle();

    // ---- Plain8 dense, F32 output (lm_head style), N not a multiple of 128, rot_out == 1 ----
    {
        const uint32_t N = 520, K = 512, rot_in = 512;
        std::vector<uint8_t> w(size_t(N) * K);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        std::vector<uint16_t> sr(N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.3f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin(K / 32u);
        for (auto& v : sin) v = rand_u32(r);
        auto d_w = dup(w), d_sr = dup(sr), d_sin = dup(sin);
        auto d_scr = dalloc(4ull << 20);
        for (const bool wmma : {false, true}) {
            for (const uint32_t M : wmma ? std::vector<uint32_t>{20u, 64u} : std::vector<uint32_t>{1u, 5u, 16u}) {
                const auto x = rand_bf16(r, size_t(M) * K, 1.0);
                std::vector<float> xf(x.size());
                for (size_t i = 0; i < x.size(); ++i) xf[i] = b2f(x[i]);
                auto d_x = dup(x);
                auto d_a = dalloc(size_t(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
                auto d_y = dalloc(size_t(M) * N * 4u);
                fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                                d_suma.dev_ptr(), M, K, rot_in);
                fk::FitqDenseParams dp;
                dp.M          = M;
                dp.N          = N;
                dp.K          = K;
                dp.rot_in     = rot_in;
                dp.rot_out    = 1u;
                dp.kind       = FitqStorageKind::Plain8;
                dp.out_is_f32 = true;
                if (wmma) {
                    fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                                  d_sr.dev_ptr(), nullptr, d_y.dev_ptr(), dp);
                } else {
                    fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                                  d_sr.dev_ptr(), nullptr, d_y.dev_ptr(), dp, d_scr.dev_ptr());
                }
                sync();
                const auto y = dl<float>(d_y.view(), size_t(M) * N);
                std::vector<float> ref(size_t(M) * N);
                fitq_matmul_a8_ref(xf.data(), M, N, K, FitqStorageKind::Plain8, FitqCodeType::T2, 1.0f, w.data(), sr.data(),
                                   rot_in, sin.data(), 1u, nullptr, ref.data());
                const std::string nm = std::string("fitq plain8 dense f32 ") + (wmma ? "wmma" : "simt") + " M=" +
                                       std::to_string(M);
                report_rel(nm.c_str(), rel_l2(y.data(), ref.data(), y.size()), 5e-3);
            }
        }
    }

    // ---- Int8Row embedding lookup: out = f16_scale[id] * (u8 - 128), invalid ids -> row 0 ----
    for (const uint32_t d : {256u, 2048u}) {
        const uint32_t V = 64;
        std::vector<uint8_t> tbl(size_t(V) * d);
        for (auto& b : tbl) b = static_cast<uint8_t>(r.u64() >> 24);
        std::vector<uint16_t> sc(V);
        for (auto& v : sc) v = f2h_pos(0.01f + 0.1f * static_cast<float>(r.uni()));
        const std::vector<int32_t> ids = {0, 3, 63, 7, -1, 64 + 5, 12};
        const uint32_t nt = static_cast<uint32_t>(ids.size());
        auto d_tbl = dup(tbl), d_sc = dup(sc), d_ids = dup(ids);
        auto d_o16 = dalloc(size_t(nt) * d * 2u), d_o32 = dalloc(size_t(nt) * d * 4u);
        fk::launch_fitq_embed_lookup(st, d_ids.dev_ptr(), d_tbl.dev_ptr(), d_sc.dev_ptr(), d_o16.dev_ptr(), nt, V, d,
                                     FitqStorageKind::Int8Row, FitqCodeType::T2, 1.0f, false);
        fk::launch_fitq_embed_lookup(st, d_ids.dev_ptr(), d_tbl.dev_ptr(), d_sc.dev_ptr(), d_o32.dev_ptr(), nt, V, d,
                                     FitqStorageKind::Int8Row, FitqCodeType::T2, 1.0f, true);
        sync();
        const auto o16 = dl<uint16_t>(d_o16.view(), size_t(nt) * d);
        const auto o32 = dl<float>(d_o32.view(), size_t(nt) * d);
        size_t bad = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t id = (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= V) ? 0u : static_cast<uint32_t>(ids[t]);
            const float    s  = fitq_f16_to_f32(sc[id]);
            for (uint32_t c = 0; c < d; ++c) {
                const float ref = s * static_cast<float>(static_cast<int32_t>(tbl[size_t(id) * d + c]) - 128);
                if (o32[size_t(t) * d + c] != ref || o16[size_t(t) * d + c] != f2b(ref)) ++bad;
            }
        }
        ++g_checks;
        if (bad != 0) {
            ++g_failures;
            std::fprintf(stderr, "CHECK FAILED fitq int8row embed d=%u: %zu mismatches\n", d, bad);
        } else {
            std::printf("  ok  fitq int8row embed d=%u (bf16 + f32, invalid ids -> row 0) exact\n", d);
        }
    }
}

// ============================================================================
// 7. Qwen4StatePool: shared verify lanes (tp == 1, spec_rows == 7) + 8-entry QSA pending ring rollback
// ============================================================================
uint32_t sp_mix(uint32_t slot, uint32_t pos, uint32_t what, bool junk) {
    uint64_t x = (uint64_t(slot) << 40) ^ (uint64_t(pos) << 8) ^ (uint64_t(what) << 1) ^ (junk ? 1u : 0u);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

std::vector<uint32_t> sp_words(size_t n, uint32_t seed) {
    std::vector<uint32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = seed + static_cast<uint32_t>(i) * 0x9E3779B1u;
    return v;
}

void test_state_pool_spec_k15_and_qsa_ring_rollback() {
    std::printf("[7] Qwen4StatePool: flat scratch pool (spec_rows=15, tp=1) + QSA pending ring (pos & 15) rollback\n");
    constexpr uint32_t kSlots      = 5;
    constexpr size_t   kW          = 32; // words (128 B) of every record / layer that the emulated "kernels" write
    constexpr size_t   kEntryWords = 64; // one QSA ring entry = 128 BF16 = 256 B

    Qwen4StateConfig cfg;
    cfg.tp                = 1;
    cfg.num_slots         = kSlots;
    cfg.max_model_len     = 128;
    cfg.page_tokens       = 16;
    cfg.num_pages         = 16;
    cfg.spec_rows         = 15; // up to 16-row verify window; tp == 1 auto-sizes flat pool to 16 scratch records
    cfg.num_linear_layers = 3;
    cfg.gdn_nk_local      = 1;
    cfg.gdn_nv_local      = 1;
    cfg.num_ple_layers    = 1;
    cfg.ple_channels      = 8;
    cfg.num_full_layers   = 1;
    cfg.num_mtp_layers    = 0;
    cfg.nkv_local         = 1;
    cfg.qsa_enabled       = true;
    CHECK(cfg.actual_spec_scratch_records() == 16u);
    CHECK(cfg.spec_pool_slots() == 5u);
    CHECK(cfg.working_records() == 16u);

    HipDevice* devs[1] = {gpu.dev.get()};
    std::unique_ptr<Qwen4StatePool> pool;
    CHECK_OK(Qwen4StatePool::create(cfg, std::span<HipDevice* const>(devs, 1), &pool));
    if (!pool) return;
    CHECK(pool->free_scratch_records() == 16u);
    CHECK(pool->total_scratch_records() == 16u);
    CHECK(pool->metrics().spec_scratch_free == 16u);
    sync();

    // ---- emulated kernel writes (deterministic patterns; `junk` = a rejected draft row's different token) ----
    auto write_words = [&](const DeviceView& v, const std::vector<uint32_t>& w) { upload_bytes(v, w.data(), w.size() * 4); };
    auto rec_view = [&](const SlotStateView& v, int32_t rec) {
        return v.base.slice(static_cast<uint64_t>(rec) * v.stride_bytes, kW * 4);
    };
    auto ring_view = [&](uint32_t slot, uint32_t pos) {
        const SlotStateView pv = pool->qsa(0, 0).ik_pending;
        return pv.base.slice(static_cast<uint64_t>(slot) * pv.stride_bytes + uint64_t(pos & (kQ4QsaPendingSlots - 1u)) * 256u,
                             256u);
    };
    auto write_state = [&](uint32_t slot, int32_t rec, uint32_t pos, bool junk) {
        for (uint32_t l = 0; l < 3; ++l) {
            write_words(rec_view(pool->gdn_state(0, l), rec), sp_words(kW, sp_mix(slot, pos, l, junk)));
            write_words(rec_view(pool->gdn_conv(0, l), rec), sp_words(kW, sp_mix(slot, pos, 16 + l, junk)));
        }
        write_words(rec_view(pool->ple_conv(0, 0), rec), sp_words(kW, sp_mix(slot, pos, 32, junk)));
    };
    auto write_ring = [&](uint32_t slot, uint32_t pos, bool junk) {
        write_words(ring_view(slot, pos), sp_words(kEntryWords, sp_mix(slot, pos, 64, junk)));
    };

    size_t bad = 0;
    auto expect_words = [&](const DeviceView& v, size_t nwords, uint32_t seed, const char* what, uint32_t slot, uint32_t pos) {
        const std::vector<uint32_t> got = dl<uint32_t>(v, nwords);
        if (got != sp_words(nwords, seed)) {
            if (bad < 6) std::fprintf(stderr, "  MISMATCH [pool %s] slot=%u pos=%u\n", what, slot, pos);
            ++bad;
        }
    };
    auto check_slot_state = [&](uint32_t slot, uint32_t len) {
        const int32_t  rec  = pool->current_record(slot);
        const uint32_t last = len - 1u;
        for (uint32_t l = 0; l < 3; ++l) {
            expect_words(rec_view(pool->gdn_state(0, l), rec), kW, sp_mix(slot, last, l, false), "gdn_state", slot, last);
            expect_words(rec_view(pool->gdn_conv(0, l), rec), kW, sp_mix(slot, last, 16 + l, false), "gdn_conv", slot, last);
        }
        expect_words(rec_view(pool->ple_conv(0, 0), rec), kW, sp_mix(slot, last, 32, false), "ple_conv", slot, last);
        for (uint32_t p = kQ4QsaCompress * (len / kQ4QsaCompress); p < len; ++p) {
            expect_words(ring_view(slot, p), kEntryWords, sp_mix(slot, p, 64, false), "qsa_ring", slot, p);
        }
    };

    // ---- prefill emulation: slot s holds L0 = 5 + s committed tokens (L % 4 != 0 so the group is incomplete) ----
    for (uint32_t s = 0; s < kSlots; ++s) {
        CHECK_OK(pool->allocate_slot(s));
        const uint32_t L0 = 5u + s;
        for (uint32_t p = 0; p < L0; ++p) write_ring(s, p, false);
        write_state(s, pool->current_record(s), L0 - 1u, false);
        pool->commit_tokens(s, L0, PleContext{});
        CHECK(pool->state_valid(s));
        CHECK(pool->seq_len(s) == L0);
    }
    sync();

    struct Open {
        uint32_t                slot = 0, base = 0, m = 0, kept = 0;
        std::array<int32_t, 16> recs{};
    };
    // ---- Single-slot 16-row (k=15) verify windows exercising pos & 15 wraparound ----
    const uint32_t solo_kept[] = {1u, 2u, 7u, 15u, 16u, 3u, 11u};
    for (uint32_t kept : solo_kept) {
        Open o;
        o.slot = 0u;
        o.base = pool->seq_len(0u);
        o.m    = 16u;
        o.kept = kept;
        CHECK_OK(pool->begin_verify(0u, 16u, std::span<int32_t>(o.recs.data(), 16u)));
        CHECK(pool->free_scratch_records() == 1u);
        for (uint32_t r = 0; r < o.m; ++r) {
            write_state(0u, o.recs[r], o.base + r, r >= o.kept);
            write_ring(0u, o.base + r, r >= o.kept);
        }
        sync();
        std::vector<int32_t> uniq(o.recs.begin(), o.recs.end());
        std::sort(uniq.begin(), uniq.end());
        CHECK(std::adjacent_find(uniq.begin(), uniq.end()) == uniq.end());
        CHECK_OK(pool->commit_verify(0u, o.kept));
        sync();
        CHECK(pool->free_scratch_records() == 16u);
        check_slot_state(0u, o.base + o.kept);
    }

    // ---- Concurrent 2-slot verify windows sharing the 16-record flat pool ----
    struct Step {
        uint32_t m, kept;
    };
    const Step sched[] = {{8, 1}, {8, 2}, {9, 9}, {5, 5}, {8, 8}, {3, 1}, {7, 2}, {8, 3}, {2, 1}, {9, 4}};
    constexpr size_t kSteps = sizeof(sched) / sizeof(sched[0]);
    for (size_t step = 0; step < kSteps; ++step) {
        std::vector<Open> opens;
        uint32_t          scratch_taken = 0;
        for (uint32_t s = 0; s < 2; ++s) {
            const Step st = sched[(step + 3u * s) % kSteps];
            Open       o;
            o.slot = s;
            o.base = pool->seq_len(s);
            o.m    = st.m;
            o.kept = st.kept;
            CHECK_OK(pool->begin_verify(s, o.m, std::span<int32_t>(o.recs.data(), o.m)));
            CHECK(o.recs[0] == pool->current_record(s));
            for (uint32_t r = 0; r < o.m; ++r) {
                write_state(s, o.recs[r], o.base + r, r >= o.kept);
                write_ring(s, o.base + r, r >= o.kept);
            }
            if (o.m >= 2u) scratch_taken += (o.m - 1u);
            opens.push_back(o);
        }
        sync();
        std::vector<int32_t> all;
        for (const Open& o : opens) all.insert(all.end(), o.recs.begin(), o.recs.begin() + o.m);
        std::sort(all.begin(), all.end());
        CHECK(std::adjacent_find(all.begin(), all.end()) == all.end());
        CHECK(pool->free_scratch_records() == 16u - scratch_taken);
        for (auto it = opens.rbegin(); it != opens.rend(); ++it) {
            CHECK_OK(pool->commit_verify(it->slot, it->kept));
            CHECK(!pool->verify_open(it->slot));
            CHECK(pool->seq_len(it->slot) == it->base + it->kept);
        }
        sync();
        CHECK(pool->free_scratch_records() == 16u);
        for (const Open& o : opens) check_slot_state(o.slot, o.base + o.kept);
    }
    ++g_checks;
    if (bad != 0) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [qwen4 state pool k15/ring]: %zu mismatches\n", bad);
    } else {
        std::printf("  ok   %-52s %zu steps, final L %u/%u\n", "qwen4 state pool k15/ring", kSteps + 7u,
                    pool->seq_len(0), pool->seq_len(1));
    }

    // ---- flat pool exhaustion: 4 x 5 rows uses all 16 scratch records -> 5th slot >=2 rows returns Busy ----
    std::array<int32_t, 16> recs{};
    for (uint32_t s = 0; s < 4; ++s) CHECK_OK(pool->begin_verify(s, 5u, std::span<int32_t>(recs.data(), 5u)));
    CHECK(pool->free_scratch_records() == 0u);
    {
        const Status busy = pool->begin_verify(4, 2, std::span<int32_t>(recs.data(), 2));
        ++g_checks;
        if (busy.code != ErrorCode::Busy) {
            ++g_failures;
            std::fprintf(stderr, "CHECK FAILED: 5th multi-row verify window must be Busy (got '%s')\n", busy.message.c_str());
        }
        CHECK(!pool->verify_open(4));
        CHECK_OK(pool->begin_verify(4, 1, std::span<int32_t>(recs.data(), 1))); // rows == 1 needs 0 scratch
        CHECK_OK(pool->commit_verify(4, 1));
    }
    for (uint32_t s = 0; s < 4; ++s) CHECK_OK(pool->commit_verify(s, 1));
    CHECK(pool->free_scratch_records() == 16u);
    sync();
}

// ============================================================================
// 8. DFlash2 block attention, GQA-8 (Qwen4: 16 q heads / 2 kv heads, head_dim 128, SWA 2048)
//    Mask (from k_dflash_block_attn_s1): key kp in [max(pos0-2047, valid_pos_lo), pos0+T) is visible to block query
//    r (q_pos = pos0 + r) iff kp >= valid_pos_lo && (kp >= pos0 || kp + window > q_pos): the whole block
//    [pos0, pos0+T) is attended NON-causally; the context is a per-query sliding window.
//    NOTE: without device step-params the launcher ignores `num_splits` (it picks 8/12/16 splits from the context
//    length), so the argument only needs scratch for 16 splits; both values must give identical bits.
// ============================================================================
void test_dflash_block_attn_gqa8() {
    std::printf("[8] DFlash2 block attention GQA-8 (16q/2kv, hd128, window 2048, ring 2112, T=8) vs FP64 reference\n");
    constexpr uint32_t T = 8, NQ = 16, NKV = 2, HD = 128, WIN = 2048, RING = 2112, kMaxSplits = 16;
    constexpr size_t   q_dim = size_t(NQ) * HD, kv_dim = size_t(NKV) * HD;
    struct Case {
        const char* name;
        uint32_t    pos0, valid_lo;
    };
    const Case cases[] = {{"pos0=20", 20, 0}, {"pos0=20 valid_pos_lo=6", 20, 6}, {"pos0=4200 (SWA, ring wraps)", 4200, 0}};

    Rng        rng(8801);
    const auto hq_bf = rand_bf16(rng, size_t(T) * q_dim, 1.0);
    const auto hk_bf = rand_bf16(rng, size_t(RING) * kv_dim, 1.0);
    const auto hv_bf = rand_bf16(rng, size_t(RING) * kv_dim, 1.0);
    const auto dq = dec(hq_bf), dk = dec(hk_bf), dv = dec(hv_bf);
    auto       gq = dup(hq_bf), gk = dup(hk_bf), gv = dup(hv_bf);

    for (const bool causal : {false, true}) {
        for (const Case& c : cases) {
            // ---- FP64 reference ----
            std::vector<double> ref(size_t(T) * q_dim, 0.0);
            const uint32_t      win_lo = c.pos0 > (WIN - 1u) ? c.pos0 - (WIN - 1u) : 0u;
            const uint32_t      ctx_lo = std::max<uint32_t>(win_lo, c.valid_lo);
            const double        scale  = 1.0 / std::sqrt(static_cast<double>(HD));
            std::vector<double>   sc;
            std::vector<uint32_t> slots;
            for (uint32_t hq = 0; hq < NQ; ++hq) {
                const uint32_t hkv = hq / (NQ / NKV);
                for (uint32_t r = 0; r < T; ++r) {
                    const uint32_t q_pos = c.pos0 + r;
                    const double*  q     = &dq[size_t(r) * q_dim + size_t(hq) * HD];
                    sc.clear();
                    slots.clear();
                    double mx = -1e300;
                    for (uint32_t kp = ctx_lo; kp < c.pos0 + T; ++kp) {
                        const bool vis =
                            kp >= c.valid_lo && (causal ? (kp <= q_pos && (kp + WIN) > q_pos)
                                                        : (kp >= c.pos0 || (kp + WIN) > q_pos));
                        if (!vis) continue;
                        const uint32_t slot = kp % RING;
                        const double*  k    = &dk[size_t(slot) * kv_dim + size_t(hkv) * HD];
                        double         dot  = 0;
                        for (uint32_t d = 0; d < HD; ++d) dot += q[d] * k[d];
                        sc.push_back(dot * scale);
                        slots.push_back(slot);
                        mx = std::max(mx, sc.back());
                    }
                    double den = 0;
                    for (double& x : sc) {
                        x = std::exp(x - mx);
                        den += x;
                    }
                    double* o = &ref[size_t(r) * q_dim + size_t(hq) * HD];
                    for (size_t i = 0; i < sc.size(); ++i) {
                        const double* v = &dv[size_t(slots[i]) * kv_dim + size_t(hkv) * HD];
                        const double  w = sc[i] / den;
                        for (uint32_t d = 0; d < HD; ++d) o[d] += w * v[d];
                    }
                }
            }

            // ---- device: num_splits argument 1 and 4 (the launcher picks the real split count) ----
            std::vector<uint16_t> first;
            for (const uint32_t ns : {1u, 4u}) {
                auto ml  = dalloc(size_t(NQ) * kMaxSplits * T * 8u);
                auto acc = dalloc(size_t(NQ) * kMaxSplits * T * HD * 4u);
                auto out = dalloc(size_t(T) * q_dim * 2u);
                k_dflash::hip_launch_dflash_block_attn(gpu.st->native_handle(), gq.view().dev_ptr, gk.view().dev_ptr,
                                                       gv.view().dev_ptr, ml.view().dev_ptr, acc.view().dev_ptr,
                                                       out.view().dev_ptr, T, c.pos0, c.valid_lo, NQ, NKV, HD, RING, WIN,
                                                       ns, nullptr, causal);
                sync();
                const auto got = dl<uint16_t>(out.view(), size_t(T) * q_dim);
                Acc        a(std::string("dflash block attn gqa8 causal=") + (causal ? "1 " : "0 ") + c.name +
                             " num_splits=" + std::to_string(ns));
                for (size_t i = 0; i < got.size(); ++i) {
                    const double g = static_cast<double>(b2f(got[i]));
                    a.ok(!bf_isnan(got[i]) && std::fabs(g - ref[i]) <= 2e-2, i, g, ref[i]);
                }
                a.finish();
                if (first.empty()) {
                    first = got;
                } else {
                    check_bits("dflash block attn gqa8 num_splits 1 vs 4", first.data(), got.data(), got.size() * 2);
                }
            }
        }
    }
}

void test_gqa_qsa_wmma_sparse() {
    std::printf("[9] GQA QSA BF16-WMMA prefill (T=64, L=2500 sparse selection vs RefSparse)\n");
    Rng r(901);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim;
    const uint32_t max_pages = 10u;  // 10 * 256 = 2560 >= 2500
    const auto kinit = rand_bf16(r, static_cast<size_t>(max_pages) * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, static_cast<size_t>(max_pages) * kPageElems, 1.0);
    KvDev kv = make_kv(1, max_pages, &kinit, &vinit);

    constexpr size_t T = 64;
    const int32_t pos0 = 2436;
    std::vector<int32_t> pos(T), slot(T, 0), cnt(T);
    std::vector<int32_t> sel(T * kSelStride, 0);
    for (size_t t = 0; t < T; ++t) {
        const int32_t pcur = pos0 + static_cast<int32_t>(t);
        pos[t] = pcur;
        std::vector<int32_t> lst;
        for (int32_t p = 0; p < pcur; ++p) {
            if ((p % 3) == static_cast<int32_t>(t % 3) && lst.size() + 1 < kSelStride) lst.push_back(p);
        }
        lst.push_back(pcur);
        cnt[t] = static_cast<int32_t>(lst.size());
        std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<long>(t * kSelStride));
    }

    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    const std::vector<int32_t> cu = {0, static_cast<int32_t>(T)};
    auto b     = make_batch(cu, {-1}, std::vector<int32_t>(T, -1), pos, slot);
    auto dq    = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto dref  = dalloc(T * nq * HD * 2u), dout = dalloc(T * nq * HD * 2u);
    auto dws   = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
    CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            static_cast<uint32_t>(kSelStride), dref.view()));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view(), dws.view(), false));
    sync();
    const auto r_out = dl<uint16_t>(dref.view(), T * nq * HD);
    const auto w_out = dl<uint16_t>(dout.view(), T * nq * HD);
    size_t nan_cnt = 0;
    for (const uint16_t h : w_out) nan_cnt += bf_isnan(h) ? 1u : 0u;
    CHECK(nan_cnt == 0);
    check_close("gqa qsa wmma sparse T=64 L=2500 vs ref", w_out, r_out, 5e-3, -1);
}

void test_fitq_dense_splitk_bitwise() {
    std::printf("[10] FITQ dense SIMT split-K 0-bit-diff parity (Plain8 F32 + Packed T5/T6)\n");
    namespace fk = magneto::kernels;
    Rng        r(0x5A17ULL);
    void*      st    = gpu.st->native_handle();
    auto       d_scr = dalloc(4ull << 20);

    const uint32_t N = 2048u, K = 2048u;
    std::vector<uint16_t> sr(N);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    std::vector<uint32_t> sin(K / 32u), os(N / 32u);
    for (auto& v : sin) v = rand_u32(r);
    for (auto& v : os) v = rand_u32(r);
    auto d_sr = dup(sr), d_sin = dup(sin), d_os = dup(os);

    // 1. Plain8 out_is_f32=true, rot_out=128
    {
        std::vector<uint8_t> w(size_t(N) * K);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        auto d_w = dup(w);
        for (const uint32_t M : {1u, 4u, 8u}) {
            const auto x = rand_bf16(r, size_t(M) * K, 1.0);
            auto d_x = dup(x), d_a = dalloc(size_t(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
            auto d_ref = dalloc(size_t(M) * N * 4u), d_got = dalloc(size_t(M) * N * 4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), M, K, K);
            fk::FitqDenseParams dp{};
            dp.M = M; dp.N = N; dp.K = K; dp.rot_in = K; dp.rot_out = 128u; dp.unit = 1.0f;
            dp.kind = FitqStorageKind::Plain8; dp.code = FitqCodeType::T2; dp.out_is_f32 = true;
            fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                          d_sr.dev_ptr(), d_os.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
            fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                          d_sr.dev_ptr(), d_os.dev_ptr(), d_got.dev_ptr(), dp, d_scr.dev_ptr());
            sync();
            const auto y_ref = dl<uint32_t>(d_ref.view(), size_t(M) * N);
            const auto y_got = dl<uint32_t>(d_got.view(), size_t(M) * N);
            check_bits(("fitq plain8 splitk f32 M=" + std::to_string(M)).c_str(), y_ref.data(), y_got.data(),
                       size_t(M) * N * 4u);
        }
    }

    // 2. Packed T5 & T6, BF16 and F32 output, rot_out=128
    for (const FitqCodeType ct : {FitqCodeType::T5, FitqCodeType::T6}) {
        const auto* spec = fitq_code_spec(ct);
        std::vector<uint32_t> pay(size_t(N / 16u) * (K / 16u) * spec->W);
        for (auto& v : pay) v = rand_u32(r);
        auto d_pay = dup(pay);
        for (const bool out_f32 : {false, true}) {
            for (const uint32_t M : {1u, 4u, 8u}) {
                const auto x = rand_bf16(r, size_t(M) * K, 1.0);
                auto d_x = dup(x), d_a = dalloc(size_t(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
                const size_t ob = out_f32 ? 4u : 2u;
                auto d_ref = dalloc(size_t(M) * N * ob), d_got = dalloc(size_t(M) * N * ob);
                fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                                d_suma.dev_ptr(), M, K, K);
                fk::FitqDenseParams dp{};
                dp.M = M; dp.N = N; dp.K = K; dp.rot_in = K; dp.rot_out = 128u; dp.unit = 0.05f;
                dp.kind = FitqStorageKind::Packed; dp.code = ct; dp.out_is_f32 = out_f32;
                fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_pay.dev_ptr(),
                                              d_sr.dev_ptr(), d_os.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
                fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_pay.dev_ptr(),
                                              d_sr.dev_ptr(), d_os.dev_ptr(), d_got.dev_ptr(), dp, d_scr.dev_ptr());
                sync();
                const auto y_ref = dl<uint8_t>(d_ref.view(), size_t(M) * N * ob);
                const auto y_got = dl<uint8_t>(d_got.view(), size_t(M) * N * ob);
                check_bits(("fitq packed splitk " + std::string(spec->name) + (out_f32 ? " f32 M=" : " bf16 M=") +
                            std::to_string(M)).c_str(),
                           y_ref.data(), y_got.data(), size_t(M) * N * ob);
            }
        }
    }

    // 3. Packed T6 wide projection (N=8192, K=2048, M=1,4,16 -> Qwen4 in_proj_qkv / q_proj)
    {
        const uint32_t Nw = 8192u, Kw = 2048u;
        const auto* spec = fitq_code_spec(FitqCodeType::T6);
        std::vector<uint32_t> pay(size_t(Nw / 16u) * (Kw / 16u) * spec->W);
        for (auto& v : pay) v = rand_u32(r);
        std::vector<uint16_t> sr_w(Nw);
        for (auto& v : sr_w) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin_w(Kw / 32u), os_w(Nw / 32u);
        for (auto& v : sin_w) v = rand_u32(r);
        for (auto& v : os_w) v = rand_u32(r);
        auto d_pay = dup(pay), d_srw = dup(sr_w), d_sinw = dup(sin_w), d_osw = dup(os_w);
        for (const uint32_t M : {1u, 4u, 16u}) {
            const auto x = rand_bf16(r, size_t(M) * Kw, 1.0);
            auto d_x = dup(x), d_a = dalloc(size_t(M) * Kw), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
            auto d_ref = dalloc(size_t(M) * Nw * 2u), d_got = dalloc(size_t(M) * Nw * 2u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sinw.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), M, Kw, Kw);
            fk::FitqDenseParams dp{};
            dp.M = M; dp.N = Nw; dp.K = Kw; dp.rot_in = Kw; dp.rot_out = 128u; dp.unit = 0.05f;
            dp.kind = FitqStorageKind::Packed; dp.code = FitqCodeType::T6; dp.out_is_f32 = false;
            fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_pay.dev_ptr(),
                                          d_srw.dev_ptr(), d_osw.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
            fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_pay.dev_ptr(),
                                          d_srw.dev_ptr(), d_osw.dev_ptr(), d_got.dev_ptr(), dp, d_scr.dev_ptr());
            sync();
            const auto y_ref = dl<uint16_t>(d_ref.view(), size_t(M) * Nw);
            const auto y_got = dl<uint16_t>(d_got.view(), size_t(M) * Nw);
            check_bits(("fitq packed splitk T6 N=8192 M=" + std::to_string(M)).c_str(),
                       y_ref.data(), y_got.data(), size_t(M) * Nw * 2u);
        }
    }
}

void test_qwen4_prefix_cache_gpu() {
    namespace fs = std::filesystem;
    const fs::path ssd_dir = fs::current_path() / "q4_pc_gpu_tmp";
    std::error_code ec;
    fs::remove_all(ssd_dir, ec);

    Qwen4StateConfig sc;
    sc.tp                = 1;
    sc.num_slots         = 4;
    sc.max_model_len     = 128;
    sc.page_tokens       = 16;
    sc.spec_rows         = 0;
    sc.enable_snapshots  = true;
    sc.num_linear_layers = 2;
    sc.gdn_nk_local      = 1;
    sc.gdn_nv_local      = 1;
    sc.num_ple_layers    = 1;
    sc.ple_channels      = 8;
    sc.num_full_layers   = 1;
    sc.num_mtp_layers    = 0;
    sc.nkv_local         = 1;
    sc.qsa_enabled       = true;

    HipDevice* devs[1] = {gpu.dev.get()};
    std::unique_ptr<Qwen4StatePool> pool;
    CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &pool));
    if (!pool) return;
    sync();

    constexpr uint32_t N = 26;  // 2 KV pages (ceil(26/16)), 6 valid QSA groups (26/4), 26%8 = 2 in pending
    CHECK_OK(pool->allocate_slot(0));
    CHECK_OK(pool->ensure_capacity(0, N));

    // Populate slot 0 recurrent records, KV pages, QSA groups, QSA pending with deterministic bit patterns.
    auto make_pat = [](uint64_t nwords, uint32_t seed) {
        std::vector<uint32_t> w(nwords);
        for (uint64_t i = 0; i < nwords; ++i) w[i] = seed + uint32_t(i * 2654435761u);
        return w;
    };
    const uint32_t rec0 = uint32_t(pool->current_record(0));
    const auto w_gdn_s = make_pat((sc.gdn_state_layer_bytes() / 4u) * sc.num_linear_layers, 0x100u);
    const auto w_gdn_c = make_pat((sc.gdn_conv_layer_bytes() / 4u) * sc.num_linear_layers, 0x200u);
    const auto w_ple_c = make_pat((sc.ple_conv_layer_bytes() / 4u) * sc.num_ple_layers, 0x300u);
    upload_bytes(pool->gdn_state(0, 0).base.slice(uint64_t(rec0) * sc.gdn_state_record_bytes(), w_gdn_s.size() * 4u),
                 w_gdn_s.data(), w_gdn_s.size() * 4u);
    upload_bytes(pool->gdn_conv(0, 0).base.slice(uint64_t(rec0) * sc.gdn_conv_record_bytes(), w_gdn_c.size() * 4u),
                 w_gdn_c.data(), w_gdn_c.size() * 4u);
    upload_bytes(pool->ple_conv(0, 0).base.slice(uint64_t(rec0) * sc.ple_conv_record_bytes(), w_ple_c.size() * 4u),
                 w_ple_c.data(), w_ple_c.size() * 4u);
    sync();

    // Populate QSA groups + pending ring for slot 0 so every region is non-trivial.
    const auto qsa0 = pool->qsa(0, 0);
    const auto w_qg = make_pat((pool->qsa_valid_groups(N) * sc.qsa_head_dim * 2u) / 4u, 0x400u);
    const auto w_qp = make_pat((kQ4QsaPendingSlots * sc.qsa_head_dim * 2u) / 4u, 0x500u);
    upload_bytes(qsa0.ik_groups.base.slice(0, w_qg.size() * 4u), w_qg.data(), w_qg.size() * 4u);
    upload_bytes(qsa0.ik_pending.base.slice(0, w_qp.size() * 4u), w_qp.data(), w_qp.size() * 4u);
    sync();
    const PleContext expected_ple{111, 222};
    pool->commit_tokens(0, N, expected_ple);

    Q4PrefixCacheConfig cfg;
    cfg.ram_max_bytes = pool->prefix_rank_bytes(N) + 64ULL; // room for 1 entry in RAM; inserting 2nd evicts 1st to SSD!
    cfg.ssd_dir       = ssd_dir.string();
    cfg.ssd_max_bytes = 16ULL << 20;
    cfg.stage_bytes   = 1ULL << 20;
    cfg.tp            = 1;
    std::memset(cfg.build_fp.data(), 0x5A, 32);

    std::unique_ptr<Qwen4PrefixCache> pc;
    CHECK_OK(Qwen4PrefixCache::create(cfg, std::span<HipDevice* const>(devs, 1), &pc));
    if (!pc) return;

    std::vector<int32_t> toks(N);
    for (uint32_t i = 0; i < N; ++i) toks[i] = int32_t(2000 + i);

    std::vector<uint8_t> ref_bytes;
    CHECK_OK(pool->export_slot_prefix(0, 0, gpu.stage, &ref_bytes));
    CHECK(ref_bytes.size() == pool->prefix_rank_bytes(N));

    CHECK_OK(pc->capture(0, toks, *pool, nullptr, nullptr));

    // Restore from L1 RAM into slot 1, export slot 1, assert 0-bit-diff + exact seq_len / ple.
    std::vector<int32_t> qtoks = toks;
    qtoks.push_back(4242);
    CHECK_OK(pool->allocate_slot(1));
    Q4PrefixMatch m1{};
    CHECK_OK(pc->lookup_and_restore(1, qtoks, *pool, nullptr, nullptr, &m1));
    CHECK(m1.matched_tokens == N && m1.from_ram && !m1.from_ssd);
    CHECK(pool->seq_len(1) == N && pool->ple_context(1) == expected_ple);
    std::vector<uint8_t> got_ram;
    CHECK_OK(pool->export_slot_prefix(1, 0, gpu.stage, &got_ram));
    check_bits("qwen4_prefix_cache RAM 0-bit-diff", ref_bytes.data(), got_ram.data(), ref_bytes.size());

    // Capture a second distinct sequence on slot 2 -> evicts first entry from RAM (kept in L2 SSD!).
    CHECK_OK(pool->allocate_slot(2));
    CHECK_OK(pool->ensure_capacity(2, N));
    pool->commit_tokens(2, N, expected_ple);
    std::vector<int32_t> toks2(N);
    for (uint32_t i = 0; i < N; ++i) toks2[i] = int32_t(9000 + i);
    CHECK_OK(pc->capture(2, toks2, *pool, nullptr, nullptr));

    // Restore evicted first sequence from L2 SSD into slot 3 -> assert 0-bit-diff!
    CHECK_OK(pool->allocate_slot(3));
    Q4PrefixMatch m2{};
    CHECK_OK(pc->lookup_and_restore(3, qtoks, *pool, nullptr, nullptr, &m2));
    CHECK(m2.matched_tokens == N && m2.from_ssd);
    CHECK(pool->seq_len(3) == N && pool->ple_context(3) == expected_ple);
    std::vector<uint8_t> got_ssd;
    CHECK_OK(pool->export_slot_prefix(3, 0, gpu.stage, &got_ssd));
    check_bits("qwen4_prefix_cache SSD 0-bit-diff", ref_bytes.data(), got_ssd.data(), ref_bytes.size());

    // Property test: batched export/import MUST remain 0-bit-diff across unaligned/small/large staging sizes.
    constexpr uint64_t kStageSizes[] = {64ULL << 10, 192ULL << 10, 1ULL << 20, 8ULL << 20};
    for (uint64_t sbytes : kStageSizes) {
        PinnedBuffer sb;
        CHECK_OK(gpu.pool->alloc(sbytes, &sb));
        if (!sb.valid()) continue;
        std::vector<uint8_t> exp_b;
        CHECK_OK(pool->export_slot_prefix(0, 0, sb, &exp_b));
        check_bits("qwen4_prefix_cache stage-size export 0-bit-diff", ref_bytes.data(), exp_b.data(), ref_bytes.size());

        pool->free_slot(3);
        CHECK_OK(pool->allocate_slot(3));
        CHECK_OK(pool->ensure_capacity(3, N));
        CHECK_OK(pool->import_slot_prefix(3, 0, N, expected_ple, sb, exp_b));
        std::vector<uint8_t> imp_b;
        CHECK_OK(pool->export_slot_prefix(3, 0, sb, &imp_b));
        check_bits("qwen4_prefix_cache stage-size import 0-bit-diff", ref_bytes.data(), imp_b.data(), ref_bytes.size());
    }

    fs::remove_all(ssd_dir, ec);
}

// ---- Phase 5B Property Tests ----
void test_gqa_qsa_wmma_sparse_union_property() {
    std::printf("[5b-1] GQA QSA union-merge WMMA property (multi-seq, overlap/disjoint/empty/-1/dups)\n");
    Rng r(5101);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim;
    const uint32_t max_pages = 12u;
    const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    KvDev kv = make_kv(2, max_pages, &kinit, &vinit);  // 2 sequence slots

    // Sequence 0: 17 tokens (slot 0, cross 16-row chunk boundary); Sequence 1: 31 tokens (slot 1, 2 chunks) -> T = 48.
    const std::vector<int32_t> cu = {0, 17, 48};
    const size_t T = 48;
    std::vector<int32_t> pos(T), slot(T), cnt(T, 0);
    std::vector<int32_t> sel(T * kSelStride, 0);
    for (size_t t = 0; t < T; ++t) {
        const bool s1 = (t >= 17);
        const int32_t loc = static_cast<int32_t>(s1 ? (t - 17) : t);
        const int32_t pcur = 2400 + loc;
        pos[t]  = pcur;
        slot[t] = s1 ? 1 : 0;
        std::vector<int32_t> lst;
        if (t == 15 || t == 32) {
            // Leave empty (cnt == 0) to verify zeroed rows inside active 16-row chunks.
        } else if (!s1 && t < 8) {
            for (int32_t p = 0; p <= pcur && lst.size() < kSelStride; p += 2) lst.push_back(p);
        } else if (!s1) {
            for (int32_t p = 1; p <= pcur && lst.size() < kSelStride; p += 2) lst.push_back(p);  // disjoint from t < 8!
        } else {
            const int32_t step = (loc & 3) + 2;
            for (int32_t p = 0; p < pcur && lst.size() + 1 < kSelStride; p += step) lst.push_back(p);
            lst.push_back(pcur);
        }
        cnt[t] = static_cast<int32_t>(lst.size());
        std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<long>(t * kSelStride));
    }

    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    auto b = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
    auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto dref = dalloc(T * nq * HD * 2u), dout = dalloc(T * nq * HD * 2u);
    auto dws = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
    CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            static_cast<uint32_t>(kSelStride), dref.view()));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view(), dws.view(), false));
    sync();
    const auto r_out = dl<uint16_t>(dref.view(), T * nq * HD);
    const auto w_out = dl<uint16_t>(dout.view(), T * nq * HD);
    size_t nan_cnt = 0;
    for (const uint16_t h : w_out) nan_cnt += bf_isnan(h) ? 1u : 0u;
    CHECK(nan_cnt == 0);
    check_close("gqa qsa union wmma T=48 multi-seq vs ref", w_out, r_out, 5e-3, -1);

    // Property: -1 sentinels and duplicate keys in sel must yield bit-identical output to clean lists.
    std::vector<int32_t> sel_dirty(T * kSelStride, 0);
    std::vector<int32_t> cnt_dirty(T, 0);
    for (size_t t = 0; t < T; ++t) {
        if (cnt[t] == 0) {
            cnt_dirty[t] = 2;
            sel_dirty[t * kSelStride + 0] = -1;
            sel_dirty[t * kSelStride + 1] = -5;
            continue;
        }
        std::vector<int32_t> lst;
        lst.push_back(-1);
        for (int32_t i = 0; i < cnt[t]; ++i) {
            const int32_t v = sel[t * kSelStride + i];
            lst.push_back(v);
            if ((i % 7) == 0 && lst.size() + size_t(cnt[t] - i) + 2 < kSelStride) {
                lst.push_back(v);
                lst.push_back(-1);
            }
        }
        CHECK(lst.size() <= kSelStride);
        cnt_dirty[t] = static_cast<int32_t>(lst.size());
        std::copy(lst.begin(), lst.end(), sel_dirty.begin() + static_cast<long>(t * kSelStride));
    }
    auto dsel2 = dup(sel_dirty), dcnt2 = dup(cnt_dirty);
    auto dout2 = dalloc(T * nq * HD * 2u);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel2.view(), dcnt2.view(),
                                        static_cast<uint32_t>(kSelStride), dout2.view(), dws.view(), false));
    sync();
    const auto w_out2 = dl<uint16_t>(dout2.view(), T * nq * HD);
    check_bits("gqa qsa union -1 sentinel == clean list", w_out2.data(), w_out.data(), w_out.size() * 2);
}

void test_gdn_conv_parallel_property() {
    std::printf("[5b-2] GDN parallel conv1d prefill property (0-bit-diff vs sequential <64 oracle)\n");
    Rng r(5102);
    const GdnDims d{};
    const size_t C = d.conv_channels(), nv = d.num_v_heads, HD = d.head_dim;
    const auto cw = uni_bf16(r, C * 4, -0.5, 0.5), Alog = uni_bf16(r, nv, -1.0, 1.0), dtb = uni_bf16(r, nv, -1.0, 1.0);
    auto dcw = dup(cw), dAlog = dup(Alog), ddtb = dup(dtb);
    const uint64_t stride = static_cast<uint64_t>(kQ4GdnConvHistory) * C * 2;
    constexpr int32_t kNumSlots = 5;  // slots 0..2: sequence states; 3: mid sout; 4: serial-oracle scratch

    // Sizes crossing threshold (64, 65, 256, 513) + mixed multi-seq with len=2 (<3!), len=35, in-place sin==sout.
    struct Case { std::vector<int32_t> lens; std::vector<bool> preseed; };
    const std::vector<Case> cases = {
        {{64}, {false}},
        {{65}, {true}},
        {{2, 35, 219}, {true, false, true}},  // total 256: len < 3 + in-place update + multi-chunk
        {{190, 323}, {true, false}},          // total 513
    };
    for (const auto& cs : cases) {
        std::vector<int32_t> cu = {0}, sin, sout;
        int32_t T = 0;
        for (size_t s = 0; s < cs.lens.size(); ++s) {
            T += cs.lens[s];
            cu.push_back(T);
            sin.push_back(cs.preseed[s] ? static_cast<int32_t>(s) : -1);
            for (int32_t i = 0; i < cs.lens[s]; ++i) sout.push_back(i + 1 == cs.lens[s] ? static_cast<int32_t>(s) : -1);
        }
        // Also mark an intermediate write into slot 3 for long sequences.
        if (T >= 100) sout[40] = 3;

        const auto init_state = rand_bf16(r, size_t(kNumSlots) * (stride / 2), 1.0);
        const auto raw = rand_bf16(r, size_t(T) * C, 1.0), araw = rand_bf16(r, size_t(T) * nv, 1.5),
                   braw = rand_bf16(r, size_t(T) * nv, 1.5);
        auto draw = dup(raw), da = dup(araw), db = dup(braw);

        // Parallel GPU launch (T >= 64 triggers k_gdn_conv_parallel + k_gdn_conv_state_update).
        auto st_par = dup(init_state);
        const SlotStateView sv_par{st_par.view(), stride};
        auto b_par = make_batch(cu, sin, sout, iota_i(size_t(T)), std::vector<int32_t>(size_t(T), 0));
        auto q_par = dalloc(size_t(T) * nv * HD * 4), k_par = dalloc(size_t(T) * nv * HD * 4),
             v_par = dalloc(size_t(T) * nv * HD * 4), b_o = dalloc(size_t(T) * nv * 4), g_o = dalloc(size_t(T) * nv * 4);
        auto ws_par = dalloc(gdn_conv_workspace_bytes(static_cast<uint32_t>(T), d));
        CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, b_par.b, d, draw.view(), da.view(), db.view(), dcw.view(),
                                           dAlog.view(), ddtb.view(), sv_par, q_par.view(), k_par.view(),
                                           v_par.view(), b_o.view(), g_o.view(), ws_par.view()));

        // Serial GPU oracle: run each sequence in chunks <= 32 tokens (each launch has num_tokens < 64 -> k_gdn_conv).
        auto st_ref = dup(init_state);
        const SlotStateView sv_ref{st_ref.view(), stride};
        auto q_ref = dalloc(size_t(T) * nv * HD * 4), k_ref = dalloc(size_t(T) * nv * HD * 4),
             v_ref = dalloc(size_t(T) * nv * HD * 4), b_r = dalloc(size_t(T) * nv * 4), g_r = dalloc(size_t(T) * nv * 4);
        auto ws_ref = dalloc(gdn_conv_workspace_bytes(32u, d));
        for (size_t s = 0; s < cs.lens.size(); ++s) {
            const int32_t s0 = cu[s], s1 = cu[s + 1];
            int32_t cur_sin = sin[s];
            for (int32_t p = s0; p < s1; p += 32) {
                const int32_t cn = std::min(32, s1 - p);
                std::vector<int32_t> csout(static_cast<size_t>(cn));
                for (int32_t i = 0; i < cn; ++i) csout[i] = sout[p + i];
                const int32_t tmp_slot = 4;
                int32_t next_sin = cur_sin;
                if (csout.back() < 0 && p + cn < s1) {
                    csout.back() = tmp_slot;
                    next_sin = tmp_slot;
                } else if (csout.back() >= 0) {
                    next_sin = csout.back();
                }
                auto bc = make_batch({0, cn}, {cur_sin}, csout, iota_i(size_t(cn)), std::vector<int32_t>(size_t(cn), 0));
                const uint64_t off_v = uint64_t(p) * nv * HD * 4u, sz_v = uint64_t(cn) * nv * HD * 4u;
                const uint64_t off_s = uint64_t(p) * nv * 4u, sz_s = uint64_t(cn) * nv * 4u;
                CHECK_OK(launch_gdn_conv_qk_beta_g(
                    *gpu.st, bc.b, d, draw.view(uint64_t(p) * C * 2u, uint64_t(cn) * C * 2u),
                    da.view(uint64_t(p) * nv * 2u, uint64_t(cn) * nv * 2u),
                    db.view(uint64_t(p) * nv * 2u, uint64_t(cn) * nv * 2u), dcw.view(), dAlog.view(), ddtb.view(),
                    sv_ref, q_ref.view(off_v, sz_v), k_ref.view(off_v, sz_v), v_ref.view(off_v, sz_v),
                    b_r.view(off_s, sz_s), g_r.view(off_s, sz_s), ws_ref.view()));
                cur_sin = next_sin;
            }
        }
        sync();
        const auto qp = dl<float>(q_par.view(), size_t(T) * nv * HD), qr = dl<float>(q_ref.view(), size_t(T) * nv * HD);
        const auto kp = dl<float>(k_par.view(), size_t(T) * nv * HD), kr = dl<float>(k_ref.view(), size_t(T) * nv * HD);
        const auto vp = dl<float>(v_par.view(), size_t(T) * nv * HD), vr = dl<float>(v_ref.view(), size_t(T) * nv * HD);
        const std::string tag = "T=" + std::to_string(T);
        for (size_t s = 0; s < cs.lens.size(); ++s) {
            const auto sps = dl<uint16_t>(st_par.view(s * stride, stride), stride / 2);
            const auto srs = dl<uint16_t>(st_ref.view(s * stride, stride), stride / 2);
            check_bits(("gdn conv parallel state[" + std::to_string(s) + "] " + tag).c_str(), sps.data(), srs.data(),
                       sps.size() * 2);
        }
        check_bits(("gdn conv parallel q " + tag).c_str(), qp.data(), qr.data(), qp.size() * 4);
        check_bits(("gdn conv parallel k " + tag).c_str(), kp.data(), kr.data(), kp.size() * 4);
        check_bits(("gdn conv parallel v " + tag).c_str(), vp.data(), vr.data(), vp.size() * 4);
        if (T >= 100) {
            const auto sp3 = dl<uint16_t>(st_par.view(3 * stride, stride), stride / 2);
            const auto sr3 = dl<uint16_t>(st_ref.view(3 * stride, stride), stride / 2);
            check_bits(("gdn conv parallel mid state[3] " + tag).c_str(), sp3.data(), sr3.data(), sp3.size() * 2);
        }
    }
}

void test_p2p_allreduce_hc_write_property() {
    std::printf("[5b-3] launch_p2p_allreduce_hc_write loopback 0-bit-diff property (round_bf16=false/true)\n");
    Rng r(5103);
    const uint32_t H = 2048u, HC = 4u, max_T = 257u;
    k_p2p::P2PAllReduceState st;
    CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 0, uint64_t(max_T) * H * 4u, 8u, &st));
    st.spin_limit = 1000000u;
    CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
    CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));

    for (const uint32_t T : {1u, 4u, 16u, 64u, 257u}) {
        const size_t n = size_t(T) * H;
        std::vector<float> in_f32(n);
        for (size_t i = 0; i < n; ++i) in_f32[i] = static_cast<float>(r.gauss() * 1.5);
        in_f32[0] = -0.0f;
        in_f32[3] = std::numeric_limits<float>::quiet_NaN();
        in_f32[n - 1] = 1e-40f;  // subnormal
        const auto h_init = rand_bf16(r, size_t(T) * HC * H, 1.0);
        std::vector<float> inj(size_t(T) * HC);
        for (auto& v : inj) v = static_cast<float>(0.1 + 1.8 * r.uni());

        auto din = dup(in_f32), dinj = dup(inj);
        for (const bool rbf16 : {false, true}) {
            auto h_fused = dup(h_init);
            auto h_ref   = dup(h_init);
            auto y_tmp   = dalloc(n * (rbf16 ? 2u : 4u));

            k_p2p::P2PAllReduceHcWriteArgs fa;
            fa.input = din.view(); fa.h = h_fused.view(); fa.inj = dinj.view();
            fa.num_tokens = T; fa.hidden = H; fa.hc = HC; fa.round_bf16 = rbf16;
            CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, st, fa));

            k_p2p::P2PAllReduceArgs ra;
            ra.input = din.view(); ra.output = y_tmp.view(); ra.num_elems = n;
            ra.in_dtype = k_p2p::P2PDType::F32;
            ra.out_dtype = rbf16 ? k_p2p::P2PDType::BF16 : k_p2p::P2PDType::F32;
            CHECK_OK(k_p2p::launch_p2p_allreduce(*gpu.st, st, ra));
            CHECK_OK(launch_hc_write(*gpu.st, h_ref.view(), y_tmp.view(), rbf16 ? Q4DType::BF16 : Q4DType::F32,
                                     dinj.view(), T, H, HC));
            sync();
            uint32_t perr = 0;
            CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, st, &perr));
            CHECK(perr == 0u);
            const auto hf = dl<uint16_t>(h_fused.view(), size_t(T) * HC * H);
            const auto hr = dl<uint16_t>(h_ref.view(), size_t(T) * HC * H);
            const std::string nm = "p2p+hc_write T=" + std::to_string(T) + (rbf16 ? " bf16" : " f32");
            check_bits(nm.c_str(), hf.data(), hr.data(), hf.size() * 2);

            // Also verify wire_bf16 = true against round-tripped BF16 loopback (0-bit-diff with host BF16-rounded partials).
            if (T >= 64u) {
                auto h_wb = dup(h_init);
                k_p2p::P2PAllReduceHcWriteArgs wb = fa;
                wb.h         = h_wb.view();
                wb.wire_bf16 = true;
                k_p2p::p2p_set_prefill_mode_override_for_test(2);
                CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, st, wb));
                sync();
                k_p2p::p2p_set_prefill_mode_override_for_test(-1);
                CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, st, &perr));
                CHECK(perr == 0u);
                const auto hw = dl<uint16_t>(h_wb.view(), size_t(T) * HC * H);
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < hw.size(); ++i) {
                    const double gv = b2f(hw[i]), rv = b2f(hr[i]);
                    if (std::isfinite(rv)) {
                        num += (gv - rv) * (gv - rv);
                        den += rv * rv;
                    }
                }
                const double rel = std::sqrt(num / std::max(den, 1e-30));
                CHECK(rel < 1e-2);
            }
        }
    }
}

// ============================================================================
// 11. Top-1-Seeded Exact HeadScreen (NVFP4 + exact seed lower bound, 0-ULP exact argmax)
// ============================================================================
void test_nvhs_seeded_headscreen_exact() {
    std::printf("[11] Exact Top-1-Seeded HeadScreen (QuantKind::None BF16, H=2048, V=8192, R=1,4,8,16)\n");
    constexpr uint32_t V = 8192u, H = 2048u;
    Rng r(11001);
    std::vector<uint16_t> w_bf16(size_t(V) * H);
    for (auto& v : w_bf16) v = f2b(static_cast<float>(r.gauss() * 0.03));
    // Plant two identical weight rows (id 123 and 5000) to exercise exact lowest-id tie breaking.
    for (uint32_t c = 0; c < H; ++c) w_bf16[size_t(5000u) * H + c] = w_bf16[size_t(123u) * H + c];

    auto dw        = dup(w_bf16);
    auto dnv       = dalloc(size_t(V) * (H / 2u), false);
    auto dscales   = dalloc(size_t(V) * (H / 16u), false);
    auto dgs       = dalloc(size_t(V) * 4u, false);
    auto dbeta     = dalloc(size_t(V) * 4u, false);
    auto dabits    = dalloc(uint64_t(kernels::kNvhsMaxRowsHost) * V * 4u);
    auto dws       = dalloc(kernels::nvhs_workspace_bytes());
    auto dam_ids   = dalloc(uint64_t(kernels::kNvhsMaxRowsHost) * 4u);
    auto dam_vals  = dalloc(uint64_t(kernels::kNvhsMaxRowsHost) * 4u);
    auto dlogits   = dalloc(uint64_t(kernels::kNvhsMaxRowsHost) * V * 4u);

    kernels::launch_nvhs_build(gpu.st->native_handle(), QuantKind::None, dw.view().dev_ptr, nullptr, false,
                               dnv.view().dev_ptr, dscales.view().dev_ptr, dgs.view().dev_ptr, dbeta.view().dev_ptr, V, H);
    sync();

    for (const uint32_t R : {1u, 4u, 8u, 16u}) {
        std::vector<uint16_t> x(size_t(R) * H);
        // Large Qwen4-like hidden norm (||x||_2 ~ 80-110), strong signal aligned to row 123 on tie row.
        for (uint32_t row = 0; row < R; ++row) {
            const uint32_t target = (row == 1u) ? 123u : ((row * 997u + 17u) % V);
            for (uint32_t c = 0; c < H; ++c) {
                const float wt = b2f(w_bf16[size_t(target) * H + c]);
                x[size_t(row) * H + c] = f2b(static_cast<float>(r.gauss() * 1.9) + wt * 65.0f);
            }
        }
        // Inject a quiet NaN on the last row when R == 16 to verify seamless on-device fallback without crash/NaN win.
        const bool inject_nan = (R == 16u);
        if (inject_nan) x[size_t(R - 1u) * H + 7u] = 0x7FC0u;

        auto dx = dup(x);
        kernels::DenseGemvParams gp{};
        gp.num_rows = R;
        gp.out_rows = V;
        gp.in_cols  = H;
        gp.flags    = 2u | 4u;
        kernels::launch_dense_gemv_bf16(gpu.st->native_handle(), dw.view().dev_ptr, dx.view().dev_ptr, nullptr,
                                        dlogits.view().dev_ptr, true, gp);

        const bool    ignore_eos = (R >= 4u);
        const int32_t eos_id     = 123;  // masks tie winner 123 -> 5000 must win!
        kernels::launch_nvhs_multi_pipeline(gpu.st->native_handle(), dx.view().dev_ptr, dnv.view().dev_ptr,
                                            dscales.view().dev_ptr, dgs.view().dev_ptr, dbeta.view().dev_ptr,
                                            QuantKind::None, dw.view().dev_ptr, nullptr, false,
                                            dabits.view().dev_ptr, dws.view().dev_ptr, dam_ids.view().dev_ptr,
                                            dam_vals.view().dev_ptr, R, V, H, ignore_eos, eos_id, false);
        sync();

        const auto logits   = dl<float>(dlogits.view(), size_t(R) * V);
        const auto got_ids  = dl<int32_t>(dam_ids.view(), R);
        const auto got_vals = dl<uint32_t>(dam_vals.view(), R);
        // cand_cnt sits at offset 4 * 16 * 3 + 8 * 16 = 320 bytes in NvhsWorkspace (`alignas(64)`).
        const auto ws_hdr   = dl<uint32_t>(dws.view(), 320u / 4u + R);
        const size_t cnt_off = 320u / 4u;

        for (uint32_t row = 0; row < R; ++row) {
            float    bv = 0.0f;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t v = 0; v < V; ++v) {
                if (ignore_eos && int32_t(v) == eos_id) continue;
                const float lv = logits[size_t(row) * V + v];
                if (std::isnan(lv)) continue;
                if (bi == 0xFFFFFFFFu || lv > bv) {
                    bv = lv;
                    bi = v;
                }
            }
            const int32_t expected_id = (bi == 0xFFFFFFFFu) ? ((ignore_eos && eos_id == 0) ? 1 : 0) : int32_t(bi);
            CHECK(got_ids[row] == expected_id);
            if (!(inject_nan && row == R - 1u)) {
                uint32_t expected_bits = 0u;
                std::memcpy(&expected_bits, &bv, sizeof(expected_bits));
                CHECK(got_vals[row] == expected_bits);
                const uint32_t ct = ws_hdr[cnt_off + row];
                CHECK(ct >= 1u && ct <= 2048u);
            }
        }
    }
}

void test_fitq_wmma_bm16_splitk_property() {
    std::printf("[6c-1] FITQ bm16 Split-K 0-bit-diff property (Plain8 + Packed T6, BF16 + F32)\n");
    namespace fk = magneto::kernels;
    Rng        r(0x6C01ULL);
    void*      st    = gpu.st->native_handle();
    auto       d_scr = dalloc(4ull << 20);

    struct Shape {
        uint32_t N, K;
    };
    for (const Shape sh : {Shape{2048u, 2048u}, Shape{2048u, 4096u}, Shape{4096u, 2048u}, Shape{6144u, 2048u}}) {
        std::vector<uint16_t> sr(sh.N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin(sh.K / 32u), os(sh.N / 32u);
        for (auto& v : sin) v = rand_u32(r);
        for (auto& v : os) v = rand_u32(r);
        auto d_sr = dup(sr), d_sin = dup(sin), d_os = dup(os);

        std::vector<uint8_t> w_p8(size_t(sh.N) * sh.K);
        for (auto& b : w_p8) b = static_cast<uint8_t>(r.u64() >> 24);
        auto d_wp8 = dup(w_p8);

        const auto*           spec = fitq_code_spec(FitqCodeType::T6);
        std::vector<uint32_t> pay(size_t(sh.N / 16u) * (sh.K / 16u) * spec->W);
        for (auto& v : pay) v = rand_u32(r);
        auto d_pay = dup(pay);

        for (const uint32_t M : {8u, 12u, 16u}) {
            const auto x = rand_bf16(r, size_t(M) * sh.K, 1.0);
            auto       d_x = dup(x), d_a = dalloc(size_t(M) * sh.K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), M, sh.K, sh.K);
            for (const FitqStorageKind kind : {FitqStorageKind::Plain8, FitqStorageKind::Packed}) {
                const void* wptr = (kind == FitqStorageKind::Plain8) ? d_wp8.dev_ptr() : d_pay.dev_ptr();
                for (const bool out_f32 : {false, true}) {
                    for (const uint32_t rot_out : {1u, 128u}) {
                        const size_t ob = out_f32 ? 4u : 2u;
                        auto d_ref = dalloc(size_t(M) * sh.N * ob), d_got = dalloc(size_t(M) * sh.N * ob);
                        fk::FitqDenseParams dp{};
                        dp.M          = M;
                        dp.N          = sh.N;
                        dp.K          = sh.K;
                        dp.rot_in     = sh.K;
                        dp.rot_out    = rot_out;
                        dp.unit       = (kind == FitqStorageKind::Plain8) ? 1.0f : 0.05f;
                        dp.kind       = kind;
                        dp.code       = (kind == FitqStorageKind::Plain8) ? FitqCodeType::T2 : FitqCodeType::T6;
                        dp.out_is_f32 = out_f32;
                        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
                        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_got.dev_ptr(), dp, d_scr.dev_ptr());
                        sync();
                        const auto y_ref = dl<uint16_t>(d_ref.view(), size_t(M) * sh.N * ob / 2u);
                        const auto y_got = dl<uint16_t>(d_got.view(), size_t(M) * sh.N * ob / 2u);
                        const std::string tag = std::string("bm16_sk ") +
                                                (kind == FitqStorageKind::Plain8 ? "P8" : "T6") +
                                                (out_f32 ? " F32" : " BF16") + " r=" + std::to_string(rot_out) +
                                                " M=" + std::to_string(M) + " N=" + std::to_string(sh.N) +
                                                " K=" + std::to_string(sh.K);
                        check_bits(tag.c_str(), y_ref.data(), y_got.data(), size_t(M) * sh.N * ob);
                    }
                }
            }
        }
    }
}

void test_hc_i8_wmma_property() {
    std::printf("[6c-2] hc_i8 WMMA Class F small-batch parity vs Class X (T=9, 12, 16)\n");
    Rng          r(0x6C02ULL);
    const size_t H = 2048, HC = 4, LR = 256, N = HC * H;
    const auto   nw_b = rand_bf16(r, N, 0.5), wd_b = rand_bf16(r, LR * N, 0.3), wu_b = rand_bf16(r, N * LR, 0.3),
                 wi_b = rand_bf16(r, HC * N, 0.3);
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();

    HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                 dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                 uint32_t(H), uint32_t(HC), uint32_t(LR)};
    HipBlasLtContext& bl = gpu.dev->blaslt();

    for (const uint32_t T : {9u, 12u, 16u}) {
        const auto hT  = rand_bf16(r, size_t(T) * N, 1.5);
        auto       dhT = dup(hT);
        auto dx_ref = dalloc(size_t(T) * H * 2u), dinj_ref = dalloc(size_t(T) * HC * 4u), dxm_ref = dalloc(size_t(T) * H * 2u);
        auto dx_got = dalloc(size_t(T) * H * 2u), dinj_got = dalloc(size_t(T) * HC * 4u), dxm_got = dalloc(size_t(T) * H * 2u);
        auto ws_x   = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        auto ws_f   = dalloc(hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));

        CHECK_OK(launch_hc_read(*gpu.st, hw, dhT.view(), dx_ref.view(), dinj_ref.view(), ws_x.view(), T));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhT.view(), dxm_ref.view(), ws_x.view(), T));
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhT.view(), dx_got.view(), dinj_got.view(), ws_f.view(), T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhT.view(), dxm_got.view(), ws_f.view(), T));
        sync();

        const auto xr  = dl<uint16_t>(dx_ref.view(), size_t(T) * H);
        const auto xg  = dl<uint16_t>(dx_got.view(), size_t(T) * H);
        const auto xmr = dl<uint16_t>(dxm_ref.view(), size_t(T) * H);
        const auto xmg = dl<uint16_t>(dxm_got.view(), size_t(T) * H);
        const auto ir  = dl<float>(dinj_ref.view(), size_t(T) * HC);
        const auto ig  = dl<float>(dinj_got.view(), size_t(T) * HC);

        auto check_rel = [&](const char* name, const std::vector<uint16_t>& g, const std::vector<uint16_t>& ref) {
            double num = 0.0, den = 0.0, max_e = 0.0;
            for (size_t i = 0; i < g.size(); ++i) {
                const double fg = b2f(g[i]), fr = b2f(ref[i]), d = fg - fr;
                num += d * d;
                den += fr * fr;
                max_e = std::max(max_e, std::fabs(d));
            }
            const double rl2 = std::sqrt(num / std::max(den, 1e-12));
            CHECK(max_e <= 2.5e-2);
            CHECK(rl2 <= 2e-3);
            std::printf("  ok   %-44s max_err=%.5f rel_l2=%.6f\n", name, max_e, rl2);
        };
        check_rel(("hc_i8_wmma read x T=" + std::to_string(T)).c_str(), xg, xr);
        check_rel(("hc_i8_wmma mixer x T=" + std::to_string(T)).c_str(), xmg, xmr);
        Acc ai(("hc_i8_wmma inj T=" + std::to_string(T)).c_str());
        for (size_t i = 0; i < ir.size(); ++i) ai.f32(ig[i], ir[i], i, 1e-4, 1e-6);
        ai.finish();
    }
}

void test_q4_gdn_ab_bf16_property() {
    std::printf("[6c-3] launch_q4_gdn_ab_bf16 accuracy + rows_exact 0-bit-diff (T=1,4,9,16, N=16,32)\n");
    Rng          r(0x6C03ULL);
    const uint32_t K = 2048u;
    for (const uint32_t N : {16u, 32u}) {
        const auto wa_b = rand_bf16(r, size_t(N) * K, 0.35);
        const auto wb_b = rand_bf16(r, size_t(N) * K, 0.35);
        auto       d_wa = dup(wa_b), d_wb = dup(wb_b);

        const uint32_t Tmax = 16u;
        const auto     x_all = rand_bf16(r, size_t(Tmax) * K, 1.2);
        std::vector<uint16_t> ya_1(size_t(Tmax) * N), yb_1(size_t(Tmax) * N);
        for (uint32_t t = 0u; t < Tmax; ++t) {
            std::vector<uint16_t> x1(x_all.begin() + size_t(t) * K, x_all.begin() + size_t(t + 1u) * K);
            auto dx1 = dup(x1), dya = dalloc(size_t(N) * 2u), dyb = dalloc(size_t(N) * 2u);
            CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, dx1.view(), d_wa.view(), d_wb.view(), dya.view(), dyb.view(), 1u, N, K));
            sync();
            const auto a1 = dl<uint16_t>(dya.view(), N), b1 = dl<uint16_t>(dyb.view(), N);
            std::memcpy(&ya_1[size_t(t) * N], a1.data(), size_t(N) * 2u);
            std::memcpy(&yb_1[size_t(t) * N], b1.data(), size_t(N) * 2u);

            Acc aa(("gdn_ab_a T=1 N=" + std::to_string(N) + " t=" + std::to_string(t)).c_str());
            Acc ab(("gdn_ab_b T=1 N=" + std::to_string(N) + " t=" + std::to_string(t)).c_str());
            for (uint32_t n = 0u; n < N; ++n) {
                double sa = 0.0, sb = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    const double xv = b2f(x1[k]);
                    sa += xv * b2f(wa_b[size_t(n) * K + k]);
                    sb += xv * b2f(wb_b[size_t(n) * K + k]);
                }
                if (t == 0u) {
                    aa.bf(a1[n], sa, n, 3e-2);
                    ab.bf(b1[n], sb, n, 3e-2);
                }
            }
            if (t == 0u) {
                aa.finish();
                ab.finish();
            }
        }
        for (const uint32_t T : {4u, 9u, 16u}) {
            std::vector<uint16_t> xT(x_all.begin(), x_all.begin() + size_t(T) * K);
            auto dxT = dup(xT), dya = dalloc(size_t(T) * N * 2u), dyb = dalloc(size_t(T) * N * 2u);
            CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, dxT.view(), d_wa.view(), d_wb.view(), dya.view(), dyb.view(), T, N, K));
            sync();
            const auto aT = dl<uint16_t>(dya.view(), size_t(T) * N), bT = dl<uint16_t>(dyb.view(), size_t(T) * N);
            check_bits(("gdn_ab_a rows_exact N=" + std::to_string(N) + " T=" + std::to_string(T)).c_str(),
                       aT.data(), ya_1.data(), size_t(T) * N * 2u);
            check_bits(("gdn_ab_b rows_exact N=" + std::to_string(N) + " T=" + std::to_string(T)).c_str(),
                       bT.data(), yb_1.data(), size_t(T) * N * 2u);
        }
    }
}

double rel_l2_f32(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

void test_moe_fp8_bm16_wmma_property() {
    std::printf("[6d-2] FP8 routed MoE BM=16 BF16-WMMA vs exact SIMT (T=1, 9, 16; prebucketed={false, true})\n");
    Rng r(0x6D02ULL);
    const size_t E = 32, H = kQ4Hidden, K = kQ4MoeTopk;
    for (const size_t I : {size_t(256), size_t(512)}) {
        MoeW W;
        W.E  = E;
        W.gw = gen_fp8(r, E * I * H);
        W.uw = gen_fp8(r, E * I * H);
        W.dw = gen_fp8(r, E * H * I);
        W.gs = gen_scales(r, E * (I / 128) * (H / 128));
        W.us = gen_scales(r, E * (I / 128) * (H / 128));
        W.ds = gen_scales(r, E * (H / 128) * (I / 128));
        auto dgw = dup(W.gw), duw = dup(W.uw), ddw = dup(W.dw), dgs = dup(W.gs), dus = dup(W.us), dds = dup(W.ds);
        MoeFp8Experts ex{};
        ex.gate_w      = dgw.view();
        ex.gate_s      = dgs.view();
        ex.up_w        = duw.view();
        ex.up_s        = dus.view();
        ex.down_w      = ddw.view();
        ex.down_s      = dds.view();
        ex.num_experts = static_cast<uint32_t>(E);
        ex.hidden      = static_cast<uint32_t>(H);
        ex.inter       = static_cast<uint32_t>(I);

        for (const uint32_t T : {1u, 9u, 16u}) {
            const auto x = rand_bf16(r, size_t(T) * H, 1.0);
            std::vector<float> logits(size_t(T) * E);
            for (auto& v : logits) v = static_cast<float>(2.0 * r.uni() - 1.0);
            auto dx = dup(x), dlg = dup(logits);
            auto dids = dalloc(size_t(T) * K * 4u), dwt = dalloc(size_t(T) * K * 4u);
            auto dids_b = dalloc(size_t(T) * K * 4u), dwt_b = dalloc(size_t(T) * K * 4u);
            const uint64_t wb = moe_routed_workspace_bytes(T, static_cast<uint32_t>(K), static_cast<uint32_t>(I),
                                                           static_cast<uint32_t>(H));
            auto ws_ref = dalloc(wb), ws_wm = dalloc(wb), ws_pb = dalloc(wb);
            auto o_ref  = dalloc(size_t(T) * H * 4u), o_wm = dalloc(size_t(T) * H * 4u), o_pb = dalloc(size_t(T) * H * 4u);

            CHECK_OK(launch_moe_topk_softmax(*gpu.st, dlg.view(), dids.view(), dwt.view(), T, uint32_t(E), uint32_t(K), true));
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), dids.view(), dwt.view(), ex, o_ref.view(), ws_ref.view(),
                                           T, uint32_t(K), true, false));
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), dids.view(), dwt.view(), ex, o_wm.view(), ws_wm.view(),
                                           T, uint32_t(K), false, false));
            CHECK_OK(launch_moe_topk_and_bucket(*gpu.st, dlg.view(), dids_b.view(), dwt_b.view(), ws_pb.view(), T,
                                                uint32_t(E), uint32_t(K), true));
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), dids_b.view(), dwt_b.view(), ex, o_pb.view(),
                                           ws_pb.view(), T, uint32_t(K), false, true));
            sync();

            const auto y_ref = dl<float>(o_ref.view(), size_t(T) * H);
            const auto y_wm  = dl<float>(o_wm.view(), size_t(T) * H);
            const auto y_pb  = dl<float>(o_pb.view(), size_t(T) * H);
            size_t nf = 0;
            for (float v : y_wm)
                if (!std::isfinite(v)) ++nf;
            CHECK(nf == 0);
            const double rel = rel_l2_f32(y_wm.data(), y_ref.data(), y_wm.size());
            std::printf("  ok   moe_bm16 I=%zu T=%u rel_l2=%.3g nf=%zu\n", I, T, rel, nf);
            CHECK(rel < 1e-3);
            const std::string tag = "moe_bm16 prebucket I=" + std::to_string(I) + " T=" + std::to_string(T);
            check_bits(tag.c_str(), y_pb.data(), y_wm.data(), size_t(T) * H * 4u);
        }
    }
}

void test_moe_fp8_down8col_exact_property() {
    std::printf("[6d-2b] MoE FP8 8-col SIMT down & gate_up kFull 0-bit-diff vs T=1 (T=16, I=256/128, E=32)\n");
    Rng r(0x6D2BULL);
    const uint32_t E = 32u, H = kQ4Hidden, K = kQ4MoeTopk, T = 16u;
    for (const uint32_t I : {256u, 128u}) {
        const auto gw = gen_fp8(r, size_t(E) * I * H);
        const auto uw = gen_fp8(r, size_t(E) * I * H);
        const auto dw = gen_fp8(r, size_t(E) * H * I);
        const auto gs = gen_scales(r, size_t(E) * (I / 128u) * (H / 128u));
        const auto us = gen_scales(r, size_t(E) * (I / 128u) * (H / 128u));
        const auto ds = gen_scales(r, size_t(E) * (H / 128u) * (I / 128u));
        auto dgw = dup(gw), duw = dup(uw), ddw = dup(dw), dgs = dup(gs), dus = dup(us), dds = dup(ds);
        MoeFp8Experts ex{};
        ex.gate_w      = dgw.view();
        ex.gate_s      = dgs.view();
        ex.up_w        = duw.view();
        ex.up_s        = dus.view();
        ex.down_w      = ddw.view();
        ex.down_s      = dds.view();
        ex.num_experts = E;
        ex.hidden      = H;
        ex.inter       = I;

        const auto x = rand_bf16(r, size_t(T) * H, 1.0);
        std::vector<int32_t> ids(size_t(T) * K);
        std::vector<float>   wt(size_t(T) * K);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<int32_t> perm(E);
            std::iota(perm.begin(), perm.end(), 0);
            for (uint32_t i = E - 1u; i > 0u; --i) std::swap(perm[i], perm[r.below(i + 1u)]);
            double sum = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                ids[size_t(t) * K + k] = perm[k];
                wt[size_t(t) * K + k]  = static_cast<float>(0.05 + r.uni());
                sum += wt[size_t(t) * K + k];
            }
            for (uint32_t k = 0u; k < K; ++k) wt[size_t(t) * K + k] = static_cast<float>(wt[size_t(t) * K + k] / sum);
        }
        auto dx = dup(x), dids = dup(ids), dwt = dup(wt);
        auto ws16 = dalloc(moe_routed_workspace_bytes(T, K, I, H));
        auto ws1  = dalloc(moe_routed_workspace_bytes(1u, K, I, H));
        auto o16  = dalloc(size_t(T) * H * 4u);
        auto o1   = dalloc(size_t(H) * 4u);

        CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), dids.view(), dwt.view(), ex, o16.view(), ws16.view(), T, K,
                                       true, false));
        sync();
        const auto got = dl<float>(o16.view(), size_t(T) * H);

        std::vector<float> ref(size_t(T) * H);
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(size_t(t) * H * 2u, size_t(H) * 2u),
                                           dids.view(size_t(t) * K * 4u, size_t(K) * 4u),
                                           dwt.view(size_t(t) * K * 4u, size_t(K) * 4u), ex, o1.view(), ws1.view(), 1u,
                                           K, true, false));
            sync();
            const auto row = dl<float>(o1.view(), H);
            std::memcpy(&ref[size_t(t) * H], row.data(), size_t(H) * sizeof(float));
        }
        const std::string lbl = "moe_fp8 down8col T=16 vs 16x T=1 (I=" + std::to_string(I) + ")";
        check_bits(lbl.c_str(), got.data(), ref.data(), size_t(T) * H * sizeof(float));
    }
}

void test_moe_shared_wmma_bm16_property() {
    std::printf("[6d-3] Shared expert Split-K=4 BF16-WMMA vs exact SIMT (T=9, 12, 16; F32/BF16 + aliasing)\n");
    Rng r(0x6D03ULL);
    const uint32_t H = kQ4Hidden;
    for (const uint32_t I : {256u, 512u}) {
        const auto gw = rand_bf16(r, size_t(I) * H, 0.05), uw = rand_bf16(r, size_t(I) * H, 0.05),
                   dw = rand_bf16(r, size_t(H) * I, 0.1), gi = rand_bf16(r, H, 0.05);
        auto dgw = dup(gw), duw = dup(uw), ddw = dup(dw), dgi = dup(gi);
        MoeSharedExpert sh{dgw.view(), duw.view(), ddw.view(), dgi.view(), H, I};
        for (const uint32_t T : {9u, 12u, 16u}) {
            const auto x = rand_bf16(r, size_t(T) * H, 1.0);
            std::vector<float> rt(size_t(T) * H);
            for (auto& v : rt) v = static_cast<float>(0.5 * (2.0 * r.uni() - 1.0));
            auto dx = dup(x), drt = dup(rt);
            auto ws = dalloc(moe_shared_workspace_bytes(T, I, H));
            for (const bool with_rt : {false, true}) {
                for (const Q4DType dt : {Q4DType::F32, Q4DType::BF16}) {
                    const size_t ob = q4_dtype_bytes(dt);
                    auto o_ref = dalloc(size_t(T) * H * ob), o_wm = dalloc(size_t(T) * H * ob);
                    const DeviceView rview = with_rt ? drt.view() : DeviceView{};
                    CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, rview, o_ref.view(), dt, ws.view(), T, true));
                    CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, rview, o_wm.view(), dt, ws.view(), T, false));
                    sync();
                    double rel = 0.0, ma = 0.0;
                    if (dt == Q4DType::F32) {
                        const auto a = dl<float>(o_ref.view(), size_t(T) * H);
                        const auto b = dl<float>(o_wm.view(), size_t(T) * H);
                        for (float v : b) CHECK(std::isfinite(v));
                        rel = rel_l2_f32(b.data(), a.data(), b.size());
                        for (size_t i = 0; i < b.size(); ++i) ma = std::max(ma, std::abs(double(a[i]) - double(b[i])));
                    } else {
                        const auto ab = dl<uint16_t>(o_ref.view(), size_t(T) * H);
                        const auto bb = dl<uint16_t>(o_wm.view(), size_t(T) * H);
                        const auto af = dec(ab), bf = dec(bb);
                        for (double v : bf) CHECK(std::isfinite(v));
                        rel = rel_l2(bf.data(), af.data(), bf.size());
                        for (size_t i = 0; i < bf.size(); ++i) ma = std::max(ma, std::abs(af[i] - bf[i]));
                    }
                    std::printf("  ok   shared_wmma I=%u T=%u rt=%d dt=%s rel_l2=%.3g max_abs=%.3g\n",
                                I, T, int(with_rt), dt == Q4DType::F32 ? "F32" : "BF16", rel, ma);
                    CHECK(rel < 5e-4);
                    CHECK(ma < (dt == Q4DType::F32 ? 5e-3 : 0.05));
                }
            }
            // Exact in-place `out == routed` F32 aliasing check (matches TP=2 phase_moe_compute).
            auto drt_ref = dup(rt), drt_wm = dup(rt);
            CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, drt_ref.view(), drt_ref.view(), Q4DType::F32, ws.view(), T, true));
            CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, drt_wm.view(), drt_wm.view(), Q4DType::F32, ws.view(), T, false));
            sync();
            const auto ar = dl<float>(drt_ref.view(), size_t(T) * H), bw = dl<float>(drt_wm.view(), size_t(T) * H);
            const double rel_al = rel_l2_f32(bw.data(), ar.data(), bw.size());
            std::printf("  ok   shared_wmma alias I=%u T=%u rel_l2=%.3g\n", I, T, rel_al);
            CHECK(rel_al < 5e-4);
        }
    }
}

void test_q4_linear_bf16_wmma_bm16_property() {
    std::printf("[6e-2] BF16-WMMA dense linear bm16 vs exact SIMT (M=9,12,16; N=256,640,2048,4096; F32/BF16)\n");
    Rng r(0x6E02ULL);
    const uint32_t K = kQ4Hidden;
    auto ws = dalloc(q4_linear_bm16_workspace_bytes());
    for (const uint32_t N : {256u, 640u, 2048u, 4096u}) {
        const auto w = rand_bf16(r, size_t(N) * K, 0.05);
        auto dw = dup(w);
        for (const uint32_t M : {9u, 12u, 16u}) {
            const auto x = rand_bf16(r, size_t(M) * K, 1.0);
            auto dx = dup(x);
            for (const bool f32_out : {false, true}) {
                const size_t ob = f32_out ? 4u : 2u;
                auto y_ref = dalloc(size_t(M) * N * ob);
                auto y_wm  = dalloc(size_t(M) * N * ob);
                kernels::DenseGemvParams gp{};
                gp.num_rows = M;
                gp.out_rows = N;
                gp.in_cols  = K;
                gp.flags    = 2u | 4u;
                kernels::launch_dense_gemv_bf16(gpu.st->native_handle(), dw.view().dev_ptr, dx.view().dev_ptr, nullptr,
                                                y_ref.view().dev_ptr, f32_out, gp);
                CHECK_OK(launch_q4_linear_bf16_wmma_bm16(*gpu.st, dx.view(), dw.view(), y_wm.view(), ws.view(), M, N,
                                                         K, f32_out));
                sync();
                double rel = 0.0;
                if (f32_out) {
                    const auto a = dl<float>(y_ref.view(), size_t(M) * N);
                    const auto b = dl<float>(y_wm.view(), size_t(M) * N);
                    for (float v : b) CHECK(std::isfinite(v));
                    rel = rel_l2_f32(b.data(), a.data(), b.size());
                } else {
                    const auto af = dec(dl<uint16_t>(y_ref.view(), size_t(M) * N));
                    const auto bf = dec(dl<uint16_t>(y_wm.view(), size_t(M) * N));
                    for (double v : bf) CHECK(std::isfinite(v));
                    rel = rel_l2(bf.data(), af.data(), bf.size());
                }
                std::printf("  ok   linear_bm16 M=%-2u N=%-4u dt=%s rel_l2=%.3g\n", M, N, f32_out ? "F32" : "BF16", rel);
                CHECK(rel < 5e-4);
            }
        }
    }
    {
        const uint32_t K_small = 256u;
        const uint32_t N_ple   = 2048u;
        const auto     w       = rand_bf16(r, size_t(N_ple) * K_small, 0.05);
        auto           dw      = dup(w);
        for (const uint32_t M : {9u, 14u, 16u}) {
            const auto x  = rand_bf16(r, size_t(M) * K_small, 1.0);
            auto       dx = dup(x);
            for (const bool f32_out : {false, true}) {
                const size_t ob    = f32_out ? 4u : 2u;
                auto         y_ref = dalloc(size_t(M) * N_ple * ob);
                auto         y_wm  = dalloc(size_t(M) * N_ple * ob);
                kernels::DenseGemvParams gp{};
                gp.num_rows = M;
                gp.out_rows = N_ple;
                gp.in_cols  = K_small;
                gp.flags    = 2u | 4u;
                kernels::launch_dense_gemv_bf16(gpu.st->native_handle(), dw.view().dev_ptr, dx.view().dev_ptr, nullptr,
                                                y_ref.view().dev_ptr, f32_out, gp);
                CHECK_OK(launch_q4_linear_bf16_wmma_bm16(*gpu.st, dx.view(), dw.view(), y_wm.view(), ws.view(), M,
                                                         N_ple, K_small, f32_out));
                sync();
                double rel = 0.0;
                if (f32_out) {
                    const auto a = dl<float>(y_ref.view(), size_t(M) * N_ple);
                    const auto b = dl<float>(y_wm.view(), size_t(M) * N_ple);
                    for (float v : b) CHECK(std::isfinite(v));
                    rel = rel_l2_f32(b.data(), a.data(), b.size());
                } else {
                    const auto af = dec(dl<uint16_t>(y_ref.view(), size_t(M) * N_ple));
                    const auto bf = dec(dl<uint16_t>(y_wm.view(), size_t(M) * N_ple));
                    for (double v : bf) CHECK(std::isfinite(v));
                    rel = rel_l2(bf.data(), af.data(), bf.size());
                }
                std::printf("  ok   linear_bm16 M=%-2u N=%-4u K=256 dt=%s rel_l2=%.3g\n", M, N_ple,
                            f32_out ? "F32" : "BF16", rel);
                CHECK(rel < 5e-4);
            }
        }
    }
}

void test_gqa_qsa_4group_property() {
    std::printf("[6f-1] GQA QSA 4-key aligned group fast-path + trailing partial group property\n");
    Rng r(6601);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim;
    const uint32_t max_pages = 12u;
    const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    KvDev kv = make_kv(2, max_pages, &kinit, &vinit);

    // 2 sequences (19 + 15 tokens = 34): mix full aligned 4-key groups ([g*4..g*4+3]), partial trailing keys (<=2),
    // causal cutoffs inside groups (pos in middle of 4-group), short lists (<4), and empty queries (cnt==0).
    const std::vector<int32_t> cu = {0, 19, 34};
    const size_t T = 34;
    std::vector<int32_t> pos(T), slot(T), cnt(T, 0);
    std::vector<int32_t> sel(T * kSelStride, 0);
    for (size_t t = 0; t < T; ++t) {
        const bool s1 = (t >= 19);
        const int32_t loc = static_cast<int32_t>(s1 ? (t - 19) : t);
        const int32_t pcur = 2400 + loc;
        pos[t] = pcur;
        slot[t] = s1 ? 1 : 0;
        std::vector<int32_t> lst;
        if (t == 7 || t == 25) {
            // empty sel
        } else if (t == 18) {
            // < 4 keys
            lst.push_back(0);
            lst.push_back(1);
            lst.push_back(pcur);
        } else {
            // aligned 4-token blocks matching top-k QSA compressed groups + trailing local window
            for (int32_t g = 0; g * 4 + 3 <= pcur && g < 200; g += (t & 1) ? 3 : 5) {
                if (lst.size() + 8 >= kSelStride) break;
                lst.push_back(g * 4 + 0);
                lst.push_back(g * 4 + 1);
                lst.push_back(g * 4 + 2);
                lst.push_back(g * 4 + 3);
            }
            for (int32_t p = std::max(0, pcur - 2); p <= pcur && lst.size() < kSelStride; ++p) {
                if (lst.empty() || lst.back() < p) lst.push_back(p);
            }
        }
        cnt[t] = static_cast<int32_t>(lst.size());
        std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<long>(t * kSelStride));
    }

    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    auto b = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
    auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto dref = dalloc(T * nq * HD * 2u), dout = dalloc(T * nq * HD * 2u);
    auto dws = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
    CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            static_cast<uint32_t>(kSelStride), dref.view()));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), dout.view(), dws.view(), false));
    sync();
    const auto r_out = dl<uint16_t>(dref.view(), T * nq * HD);
    const auto w_out = dl<uint16_t>(dout.view(), T * nq * HD);
    check_close("gqa qsa 4-group wmma T=34 multi-seq vs ref", w_out, r_out, 5e-3, -1);
}

void test_gqa_split_and_radix_select_6g_property() {
    std::printf("[6g-1] GQA split union+offset rows_exact & QSA 4-pass radix selection property\n");
    Rng r(0x6701ULL);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim;
    const uint32_t max_pages = 16u;
    const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    KvDev kv = make_kv(2, max_pages, &kinit, &vinit);

    // Compare T=4 rows_exact split path (with sparse + dense + empty sel rows) against T=1 per-row calls (0-bit-diff)
    // and against exact ref at L > 2051.
    const size_t T = 4u;
    const std::vector<int32_t> cu = {0, 1, 2, 3, 4};
    std::vector<int32_t> pos = {2405, 199, 2055, 17};
    std::vector<int32_t> slot = {0, 1, 0, -1};
    std::vector<int32_t> cnt = {129, 200, 0, 0};
    std::vector<int32_t> sel(T * kSelStride, 0);
    for (int32_t i = 0; i < 129; ++i) sel[i] = i * 16;
    for (int32_t i = 0; i < 200; ++i) sel[kSelStride + i] = i;

    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    auto b = make_batch(cu, {-1, -1, -1, -1}, {-1, -1, -1, -1}, pos, slot);
    auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto dref = dalloc(T * nq * HD * 2u), dout4 = dalloc(T * nq * HD * 2u), dout1 = dalloc(nq * HD * 2u);
    auto dws4 = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
    auto dws1 = dalloc(gqa_attn_workspace_bytes(1u, gd));
    CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            uint32_t(kSelStride), dref.view()));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        uint32_t(kSelStride), dout4.view(), dws4.view(), true));
    sync();
    const auto g4 = dl<uint16_t>(dout4.view(), T * nq * HD);
    const auto rf = dl<uint16_t>(dref.view(), T * nq * HD);
    std::vector<uint16_t> g1_all(T * nq * HD);
    for (size_t t = 0; t < T; ++t) {
        auto b1 = make_batch({0, 1}, {-1}, {-1}, {pos[t]}, {slot[t]});
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b1.b, gd, dq.view(t * nq * HD * 2u, nq * HD * 2u),
                                            dg.view(t * nq * HD * 2u, nq * HD * 2u), kv.view,
                                            dsel.view(t * kSelStride * 4u, kSelStride * 4u),
                                            dcnt.view(t * 4u, 4u), uint32_t(kSelStride), dout1.view(), dws1.view(), true));
        sync();
        const auto r1 = dl<uint16_t>(dout1.view(), nq * HD);
        std::memcpy(&g1_all[t * nq * HD], r1.data(), nq * HD * 2u);
    }
    check_bits("gqa split union+off T=4 vs 4x T=1 (0-bit-diff)", g4.data(), g1_all.data(), T * nq * HD * 2u);
    check_close("gqa split union+off T=4 vs ref", g4, rf, 2e-3, -1);

    // Verify 4-pass radix k_qsa_select bit-exact vs host stable_sort at large group counts (n_c = 1024, forced & ties).
    const QsaDims qd{};
    const size_t TQ = 16u, maxg = 1024u;
    auto iqk = rand_bf16(r, TQ * 640u, 1.2);
    for (size_t t = 0; t < TQ; ++t) {
        if ((t & 3u) == 0u) {
            for (size_t d = 0; d < 128u; ++d) iqk[t * 640u + 512u + d] = 0u;  // all-tie case
        } else if ((t & 3u) == 1u) {
            for (size_t d = 0; d < 128u; ++d) iqk[t * 640u + 512u + d] = 0x8000u;  // -0.0f tie edge
        }
    }
    const auto qlw = uni_bf16(r, 128u, -0.5, 0.5), klw = uni_bf16(r, 128u, -0.5, 0.5);
    // Populate maxg=1024 groups cleanly by advancing slot 0 across 4096 positions, then score TQ positions in [2052..4095].
    auto dpend = dalloc(kQ4QsaPendingSlots * 256u), dgroups = dalloc(maxg * 256u);
    QsaBuffers bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u};
    bufs.ik_groups = SlotStateView{dgroups.view(), maxg * 256u};
    bufs.max_groups = uint32_t(maxg);
    const size_t FillT = 4096u;
    auto dfill_iqk = dup(rand_bf16(r, FillT * 640u, 1.2));
    auto dqlw = dup(qlw), dklw = dup(klw);
    auto df_iq = dalloc(FillT * 4u * 128u * 2u), df_ik = dalloc(FillT * 128u * 2u),
         df_sc = dalloc(FillT * maxg * 4u), df_sel = dalloc(FillT * kSelStride * 4u), df_cnt = dalloc(FillT * 4u);
    auto bfill = make_batch({0, int32_t(FillT)}, {-1}, std::vector<int32_t>(FillT, -1), iota_i(FillT),
                            std::vector<int32_t>(FillT, 0));
    CHECK_OK(launch_qsa_index_and_select(*gpu.st, bfill.b, qd, dfill_iqk.view(), dqlw.view(), dklw.view(), bufs,
                                         df_iq.view(), df_ik.view(), df_sc.view(), df_sel.view(), df_cnt.view()));
    sync();
    const auto sc_all = dl<float>(df_sc.view(), FillT * maxg);
    const auto sel_all = dl<int32_t>(df_sel.view(), FillT * kSelStride);
    const auto cnt_all = dl<int32_t>(df_cnt.view(), FillT);
    size_t bad = 0;
    for (const size_t p : {size_t(2051), size_t(2052), size_t(3071), size_t(3500), size_t(4094), size_t(4095)}) {
        const size_t n_c = (p + 1u) / 4u;
        const bool forced = (p % 4u == 3u);
        const size_t tail = forced ? 0u : (p % 4u + 1u);
        if (cnt_all[p] != int32_t(2048u + tail)) { ++bad; continue; }
        const float* sr = &sc_all[p * maxg];
        std::vector<uint32_t> cand;
        for (size_t g = 0; g < n_c; ++g)
            if (!(forced && g == n_c - 1u)) cand.push_back(uint32_t(g));
        std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t c) { return sr[a] > sr[c]; });
        cand.resize(kQ4QsaTopkGroups - (forced ? 1u : 0u));
        if (forced) cand.push_back(uint32_t(n_c - 1u));
        std::sort(cand.begin(), cand.end());
        std::vector<int32_t> want;
        for (uint32_t g : cand)
            for (uint32_t i = 0; i < 4u; ++i) want.push_back(int32_t(4u * g + i));
        for (size_t tkn = 4u * n_c; tkn <= p; ++tkn) want.push_back(int32_t(tkn));
        const int32_t* sl = &sel_all[p * kSelStride];
        for (size_t j = 0; j < want.size(); ++j)
            if (sl[j] != want[j]) { ++bad; break; }
    }
    CHECK(bad == 0);
    std::printf("  ok   qsa radix selection at L<=4096 (%zu bad)\n", bad);
}

void test_rmsnorm_and_gdn_conv_vec_6g_property() {
    std::printf("[6g-2] RMSNorm vec8/vec4 alignment-invariant rows_exact & GDN conv vec8 property\n");
    Rng r(0x6702ULL);
    // 1. RMSNorm gs=2048 & gs=128: R=16 vs 16x R=1, aligned vs +2B unaligned sub-view, and x==y aliasing (0-bit-diff).
    for (const uint32_t gs : {2048u, 128u}) {
        const uint32_t R = 16u;
        const size_t n = size_t(R) * gs;
        auto x = rand_bf16(r, n + 4u, 1.5), w = uni_bf16(r, gs + 4u, -0.7, 1.7), z = rand_bf16(r, n + 4u, 1.5);
        auto dx = dup(x), dw = dup(w), dz = dup(z);
        auto y_al = dalloc((n + 4u) * 2u), y_un = dalloc((n + 4u) * 2u), y_r1 = dalloc(gs * 2u);
        auto dx_ip = dup(x);
        CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx.view(0, n * 2u), dw.view(0, gs * 2u),
                                                   y_al.view(0, n * 2u), R, gs));
        CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx.view(2u, n * 2u), dw.view(0, gs * 2u),
                                                   y_un.view(2u, n * 2u), R, gs));
        CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx_ip.view(0, n * 2u), dw.view(0, gs * 2u),
                                                   dx_ip.view(0, n * 2u), R, gs));
        sync();
        // Also compare R=16 aligned output against R=1 unaligned rows from shifted dx.
        const auto hal = dl<uint16_t>(y_al.view(0, n * 2u), n);
        const auto hip = dl<uint16_t>(dx_ip.view(0, n * 2u), n);
        check_bits(("rmsnorm bf16 in-place x==y gs=" + std::to_string(gs)).c_str(), hip.data(), hal.data(), n * 2u);

        std::vector<uint16_t> h1_al(n);
        for (uint32_t g = 0u; g < R; ++g) {
            CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx.view(size_t(g) * gs * 2u, gs * 2u),
                                                       dw.view(0, gs * 2u), y_r1.view(), 1u, gs));
            sync();
            const auto row = dl<uint16_t>(y_r1.view(), gs);
            std::memcpy(&h1_al[size_t(g) * gs], row.data(), gs * 2u);
        }
        check_bits(("rmsnorm bf16 R=16 vs 16x R=1 gs=" + std::to_string(gs)).c_str(), hal.data(), h1_al.data(), n * 2u);

        // Unaligned sub-view shifted by +1 element (2 B) matches aligned output on the same shifted input.
        auto dx_s = dup(std::vector<uint16_t>(x.begin() + 1, x.begin() + 1 + n));
        auto y_ref_s = dalloc(n * 2u);
        CHECK_OK(launch_zero_centered_rmsnorm_bf16(*gpu.st, dx_s.view(), dw.view(0, gs * 2u), y_ref_s.view(), R, gs));
        sync();
        const auto hun = dl<uint16_t>(y_un.view(2u, n * 2u), n);
        const auto href_s = dl<uint16_t>(y_ref_s.view(), n);
        check_bits(("rmsnorm bf16 unaligned +2B vs aligned gs=" + std::to_string(gs)).c_str(), hun.data(),
                   href_s.data(), n * 2u);
    }

    // 2. GDN conv vec8 (aligned) vs unaligned fallback (+2B) 0-bit-diff at T=1 and T=16.
    {
        const GdnDims d{};
        const size_t C = d.conv_channels(), nv = d.num_v_heads, HD = d.head_dim;
        const size_t T = 16u;
        const auto cw = uni_bf16(r, C * 4u, -0.5, 0.5), Alog = uni_bf16(r, nv, -1.0, 1.0),
                   dtb = uni_bf16(r, nv, -1.0, 1.0), raw = rand_bf16(r, T * C, 1.0),
                   araw = rand_bf16(r, T * nv, 1.5), braw = rand_bf16(r, T * nv, 1.5);
        std::vector<uint16_t> raw_pad(T * C + 1u, 0u);
        std::copy(raw.begin(), raw.end(), raw_pad.begin() + 1);
        auto dcw = dup(cw), dA = dup(Alog), ddt = dup(dtb), draw0 = dup(raw), draw1 = dup(raw_pad);
        auto da = dup(araw), db = dup(braw);
        const uint64_t stride = uint64_t(kQ4GdnConvHistory) * C * 2u;
        auto dst0 = dalloc(stride), dst1 = dalloc(stride);
        CHECK_OK(gpu.st->memset_async(dst0.view(), 0, stride));
        CHECK_OK(gpu.st->memset_async(dst1.view(), 0, stride));
        const SlotStateView sv0{dst0.view(), stride}, sv1{dst1.view(), stride};
        auto dq0 = dalloc(T * nv * HD * 4u), dk0 = dalloc(T * nv * HD * 4u), dv0 = dalloc(T * nv * HD * 4u),
             db0 = dalloc(T * nv * 4u), dg0 = dalloc(T * nv * 4u);
        auto dq1 = dalloc(T * nv * HD * 4u), dk1 = dalloc(T * nv * HD * 4u), dv1 = dalloc(T * nv * HD * 4u),
             db1 = dalloc(T * nv * 4u), dg1 = dalloc(T * nv * 4u);
        auto ws = dalloc(gdn_conv_workspace_bytes(uint32_t(T), d));
        auto batch = one_seq_batch(int32_t(T), 0, 0);
        CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, batch.b, d, draw0.view(), da.view(), db.view(), dcw.view(),
                                           dA.view(), ddt.view(), sv0, dq0.view(), dk0.view(), dv0.view(), db0.view(),
                                           dg0.view(), ws.view()));
        CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, batch.b, d, draw1.view(2u, T * C * 2u), da.view(), db.view(),
                                           dcw.view(), dA.view(), ddt.view(), sv1, dq1.view(), dk1.view(), dv1.view(),
                                           db1.view(), dg1.view(), ws.view()));
        sync();
        const auto q0 = dl<float>(dq0.view(), T * nv * HD), q1 = dl<float>(dq1.view(), T * nv * HD);
        const auto st0 = dl<uint16_t>(dst0.view(), size_t(kQ4GdnConvHistory) * C);
        const auto st1 = dl<uint16_t>(dst1.view(), size_t(kQ4GdnConvHistory) * C);
        check_bits("gdn conv_vec8 T=16 q 0-bit-diff vs scalar", q0.data(), q1.data(), q0.size() * 4u);
        check_bits("gdn conv_vec8 T=16 state 0-bit-diff vs scalar", st0.data(), st1.data(), st0.size() * 2u);
    }
}

void test_moe_fp8_6g_exact_property() {
    std::printf("[6g-3] MoE FP8 2-col gate_up / 4-col combine / 4-tok down 0-bit-diff vs T=1 (T=7,9,16, I=256,512)\n");
    Rng r(0x6703ULL);
    const uint32_t E = 16u, H = kQ4Hidden, K = kQ4MoeTopk;
    for (const uint32_t I : {256u, 512u}) {
        const auto gw = gen_fp8(r, size_t(E) * I * H), uw = gen_fp8(r, size_t(E) * I * H),
                   dw = gen_fp8(r, size_t(E) * H * I);
        const auto gs = gen_scales(r, size_t(E) * (I / 128u) * (H / 128u)),
                   us = gen_scales(r, size_t(E) * (I / 128u) * (H / 128u)),
                   ds = gen_scales(r, size_t(E) * (H / 128u) * (I / 128u));
        auto dgw = dup(gw), duw = dup(uw), ddw = dup(dw), dgs = dup(gs), dus = dup(us), dds = dup(ds);
        MoeFp8Experts ex{};
        ex.gate_w = dgw.view(); ex.gate_s = dgs.view();
        ex.up_w = duw.view();   ex.up_s = dus.view();
        ex.down_w = ddw.view(); ex.down_s = dds.view();
        ex.num_experts = E;     ex.hidden = H;     ex.inter = I;

        for (const uint32_t T : {7u, 9u, 16u}) {
            const auto x = rand_bf16(r, size_t(T) * H, 1.0);
            std::vector<int32_t> ids(size_t(T) * K);
            std::vector<float> wt(size_t(T) * K);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t k = 0u; k < K; ++k) {
                    ids[size_t(t) * K + k] = int32_t((k + (t & 1u)) % E);  // force multi-token collisions for m+=4/m+=2/1
                    wt[size_t(t) * K + k] = float(0.05 + r.uni());
                }
            }
            auto dx = dup(x), dids = dup(ids), dwt = dup(wt);
            auto wsT = dalloc(moe_routed_workspace_bytes(T, K, I, H));
            auto ws1 = dalloc(moe_routed_workspace_bytes(1u, K, I, H));
            auto oT = dalloc(size_t(T) * H * 4u), o1 = dalloc(size_t(H) * 4u);
            CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(), dids.view(), dwt.view(), ex, oT.view(), wsT.view(), T,
                                           K, true, false));
            sync();
            const auto got = dl<float>(oT.view(), size_t(T) * H);
            std::vector<float> ref(size_t(T) * H);
            for (uint32_t t = 0u; t < T; ++t) {
                CHECK_OK(launch_moe_fp8_routed(*gpu.st, dx.view(size_t(t) * H * 2u, size_t(H) * 2u),
                                               dids.view(size_t(t) * K * 4u, size_t(K) * 4u),
                                               dwt.view(size_t(t) * K * 4u, size_t(K) * 4u), ex, o1.view(), ws1.view(),
                                               1u, K, true, false));
                sync();
                const auto row = dl<float>(o1.view(), H);
                std::memcpy(&ref[size_t(t) * H], row.data(), size_t(H) * sizeof(float));
            }
            const std::string lbl = "moe_fp8_6g T=" + std::to_string(T) + " vs T=1 I=" + std::to_string(I);
            check_bits(lbl.c_str(), got.data(), ref.data(), size_t(T) * H * sizeof(float));
        }
    }
}

void test_fitq_plain8_hs_6h_property() {
    std::printf("[6h-1] FITQ Plain8 HeadScreen + fused argmax 0-bit-diff property (normal, tie, zero, NaN, K>8192)\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6801ULL);
    void* st = gpu.st->native_handle();

    // Case A: standard V=8192, K=2048 across M in {1, 4, 8, 16}, including lowest-id tie, zero row (amax==0), NaN row.
    {
        const uint32_t V = 8192u, K = 2048u;
        std::vector<uint8_t>  w(size_t(V) * K);
        std::vector<uint16_t> sr(V);
        std::vector<uint32_t> sin(K / 32u);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
        for (auto& v : sin) v = rand_u32(r);
        // Make row 5000 identical to row 123 (forced tie -> lowest id 123 must win!).
        std::memcpy(&w[size_t(5000u) * K], &w[size_t(123u) * K], K);
        sr[5000u] = sr[123u];

        auto dw = dup(w), dsr = dup(sr), dsin = dup(sin);
        const auto sz = fk::fitq_plain8_hs_table_sizes(V, K);
        auto dq4 = dalloc(sz.q4_bytes), dgs = dalloc(sz.gscale_bytes), dbeta = dalloc(sz.beta_bytes);
        auto dws = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
        fk::launch_fitq_plain8_hs_build(st, dw.dev_ptr(), dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(),
                                        dbeta.dev_ptr(), V, K);
        sync();

        for (const uint32_t M : {1u, 4u, 8u, 16u}) {
            auto x = rand_bf16(r, size_t(M) * K, 1.0);
            for (uint32_t c = 0; c < K; ++c) {
                const float wt = static_cast<float>(int(w[size_t(123u) * K + c]) - 128) / 127.0f;
                if (M >= 2u) x[size_t(1u) * K + c] = f2b(static_cast<float>(r.gauss() * 0.4) + wt * 2.5f);
                if (M == 4u) x[size_t(2u) * K + c] = 0u;  // amax == 0 -> all 0 logits, id 0 must win
            }
            const bool inj_nan = (M == 16u);
            if (inj_nan) x[size_t(15u) * K + 9u] = 0x7FC0u;

            auto dx = dup(x);
            auto da = dalloc(size_t(M) * K), damax = dalloc(M * 4u), dsuma = dalloc(M * 4u);
            auto dlogits = dalloc(size_t(M) * V * 4u), dids = dalloc(M * 4u), dvals = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), dsin.dev_ptr(), da.dev_ptr(), damax.dev_ptr(),
                                            dsuma.dev_ptr(), M, K, 1u);
            fk::FitqDenseParams dp{};
            dp.M = M; dp.N = V; dp.K = K; dp.rot_in = 1u; dp.rot_out = 1u;
            dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = true;
            fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                          dsr.dev_ptr(), nullptr, dlogits.dev_ptr(), dp, nullptr);
            fk::launch_fitq_plain8_hs_pipeline(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                               dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(), dbeta.dev_ptr(),
                                               dws.dev_ptr(), dids.dev_ptr(), dvals.dev_ptr(), M, V, K);
            sync();

            const auto logits   = dl<float>(dlogits.view(), size_t(M) * V);
            const auto got_ids  = dl<int32_t>(dids.view(), M);
            const auto got_vals = dl<uint32_t>(dvals.view(), M);
            for (uint32_t m = 0; m < M; ++m) {
                float    bv = 0.0f;
                uint32_t bi = 0xFFFFFFFFu;
                for (uint32_t v = 0; v < V; ++v) {
                    const float lv = logits[size_t(m) * V + v];
                    if (std::isnan(lv)) continue;
                    if (bi == 0xFFFFFFFFu || lv > bv) {
                        bv = lv;
                        bi = v;
                    }
                }
                const int32_t exp_id = (bi == 0xFFFFFFFFu) ? 0 : int32_t(bi);
                CHECK(got_ids[m] == exp_id);
                if (bi != 0xFFFFFFFFu) {
                    uint32_t exp_bits = 0u, bv_bits = 0u;
                    std::memcpy(&exp_bits, &bv, 4u);
                    // -0.0f vs +0.0f compares equal in float; compare sign-normalized if 0.0f, else 0-bit-diff.
                    if (bv == 0.0f) CHECK(dl<float>(dvals.view(), M)[m] == 0.0f);
                    else {
                        (void)bv_bits;
                        CHECK(got_vals[m] == exp_bits);
                    }
                }
            }
            if (M == 1u) {
                auto dfid = dalloc(4u), dfval = dalloc(4u);
                fk::launch_fitq_plain8_coalesced_argmax(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(),
                                                        dw.dev_ptr(), dsr.dev_ptr(), dws.dev_ptr(),
                                                        dfid.dev_ptr(), dfval.dev_ptr(), V, K);
                sync();
                CHECK(dl<int32_t>(dfid.view(), 1u)[0] == got_ids[0]);
                CHECK(dl<uint32_t>(dfval.view(), 1u)[0] == got_vals[0]);
            }
        }
    }

    // Case B: small V <= 64 (u_cut == -inf -> must still find exact winner) & K > kFitqPlain8HsMaxK fallback.
    for (const auto& sh : {std::pair<uint32_t, uint32_t>{48u, 512u},
                           std::pair<uint32_t, uint32_t>{256u, 9216u}}) {
        const uint32_t V = sh.first, K = sh.second, M = 3u;
        std::vector<uint8_t>  w(size_t(V) * K);
        std::vector<uint16_t> sr(V);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        for (auto& v : sr) v = f2h_pos(0.10f + 0.20f * static_cast<float>(r.uni()));
        const auto x = rand_bf16(r, size_t(M) * K, 1.0);
        auto dw = dup(w), dsr = dup(sr), dx = dup(x);
        auto da = dalloc(size_t(M) * K), damax = dalloc(M * 4u), dsuma = dalloc(M * 4u);
        auto dlogits = dalloc(size_t(M) * V * 4u), dids = dalloc(M * 4u), dvals = dalloc(M * 4u);
        auto dws = dalloc(fk::fitq_plain8_hs_workspace_bytes(M, V));
        const auto sz = fk::fitq_plain8_hs_table_sizes(V, K);
        auto dq4 = dalloc(sz.q4_bytes), dgs = dalloc(sz.gscale_bytes), dbeta = dalloc(sz.beta_bytes);
        if (K <= fk::kFitqPlain8HsMaxK) {
            fk::launch_fitq_plain8_hs_build(st, dw.dev_ptr(), dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(),
                                            dbeta.dev_ptr(), V, K);
        }
        fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), nullptr, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), M,
                                        K, 1u);
        fk::FitqDenseParams dp{};
        dp.M = M; dp.N = V; dp.K = K; dp.rot_in = 1u; dp.rot_out = 1u;
        dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = true;
        fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(), dsr.dev_ptr(),
                                      nullptr, dlogits.dev_ptr(), dp, nullptr);
        fk::launch_fitq_plain8_hs_pipeline(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                           dsr.dev_ptr(), K <= fk::kFitqPlain8HsMaxK ? dq4.dev_ptr() : nullptr,
                                           K <= fk::kFitqPlain8HsMaxK ? dgs.dev_ptr() : nullptr,
                                           K <= fk::kFitqPlain8HsMaxK ? dbeta.dev_ptr() : nullptr,
                                           dws.dev_ptr(), dids.dev_ptr(), dvals.dev_ptr(), M, V, K);
        sync();
        const auto logits = dl<float>(dlogits.view(), size_t(M) * V);
        const auto gids   = dl<int32_t>(dids.view(), M);
        const auto gvals  = dl<uint32_t>(dvals.view(), M);
        for (uint32_t m = 0; m < M; ++m) {
            float bv = -1e30f; int32_t bi = 0;
            for (uint32_t v = 0; v < V; ++v) {
                if (v == 0 || logits[size_t(m) * V + v] > bv) { bv = logits[size_t(m) * V + v]; bi = int32_t(v); }
            }
            uint32_t exp_bits = 0u;
            std::memcpy(&exp_bits, &bv, 4u);
            CHECK(gids[m] == bi);
            CHECK(gvals[m] == exp_bits);
        }
    }
}

void test_fitq_moe_tiled_6h_property() {
    std::printf("[6h-2] FITQ tiled heterogeneous MoE WMMA 0-bit-diff vs bucketed (T=8, 16, 40, 128)\n");
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 32u, topk = 8u, H = 512u, I = 256u, rot_in = 512u, rot_out = 128u, w2_rot_in = 256u;
    Rng r(0x6802ULL);
    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3, FitqCodeType::T3P5,
                                                 FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    std::vector<int32_t> b13[kFitqNumCodeTypes], b2[kFitqNumCodeTypes];
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = (e * 5u + 2u) % 7u, c2 = (e * 3u + 4u) % 7u;
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), units[c13], c13};
        d2[e]  = {slab2.size(), units[c2], c2};
        b13[c13].push_back(int32_t(e));
        b2[c2].push_back(int32_t(e));
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
        os2(size_t(E) * (H / 32u));
    for (auto& w : sin13) w = rand_u32(r);
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);

    auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
         d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);
    DeviceBuffer d_b13[kFitqNumCodeTypes], d_b2[kFitqNumCodeTypes];
    uint32_t     n13[kFitqNumCodeTypes]{}, n2[kFitqNumCodeTypes]{};
    const void * q13[kFitqNumCodeTypes]{}, *q2[kFitqNumCodeTypes]{};
    for (uint32_t c = 0; c < kFitqNumCodeTypes; ++c) {
        n13[c] = uint32_t(b13[c].size());
        n2[c]  = uint32_t(b2[c].size());
        if (n13[c]) { d_b13[c] = dup(b13[c]); q13[c] = d_b13[c].dev_ptr(); }
        if (n2[c])  { d_b2[c]  = dup(b2[c]);  q2[c]  = d_b2[c].dev_ptr();  }
    }

    void* st = gpu.st->native_handle();
    for (const uint32_t T : {8u, 16u, 40u, 128u}) {
        const uint32_t P = T * topk;
        const auto     x = rand_bf16(r, size_t(T) * H, 1.0);
        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        // Leave several experts completely empty + concentrate some experts above BM=32/64 to stress tiling.
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                eids[t * topk + k] = int32_t((k * 2u + (t & 1u)) % 20u);  // experts 20..31 empty!
                ewts[t * topk + k] = 0.125f + 0.01f * float(k);
            }
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
        auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
        auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
             d_midsum = dalloc(P * 4u);
        auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
        auto d_ref_y = dalloc(size_t(P) * H * 2u), d_got_y = dalloc(size_t(P) * H * 2u);
        auto d_ref = dalloc(size_t(T) * H * 4u), d_got = dalloc(size_t(T) * H * 4u);

        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, E, topk);
        fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                      d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                      d_wts.dev_ptr(), P, topk, H);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;

        const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
        const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());
        fk::launch_fitq_moe_w13_het_a8_wmma(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(), d_wts.dev_ptr(),
                                            d_off.dev_ptr(), d_s13.dev_ptr(), p13, n13, q13, d_sr13.dev_ptr(),
                                            d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                            d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_w2_het_a8_wmma(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                           d_off.dev_ptr(), d_s2.dev_ptr(), p2, n2, q2, d_sr2.dev_ptr(),
                                           d_os2.dev_ptr(), d_ref_y.dev_ptr(), T, mp);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_ref_y.dev_ptr(), d_pos.dev_ptr(), d_ref.dev_ptr(), T, topk, H, true);

        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                                  d_wts.dev_ptr(), d_off.dev_ptr(), d_s13.dev_ptr(), p13,
                                                  d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in,
                                                  d_tile.dev_ptr(), d_mid.dev_ptr(), d_mid8.dev_ptr(),
                                                  d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                 d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(),
                                                 d_os2.dev_ptr(), d_tile.dev_ptr(), d_got_y.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_got_y.dev_ptr(), d_pos.dev_ptr(), d_got.dev_ptr(), T, topk, H, true);
        sync();
        const auto r_out = dl<uint32_t>(d_ref.view(), size_t(T) * H);
        const auto g_out = dl<uint32_t>(d_got.view(), size_t(T) * H);
        const std::string tag = "fitq_moe_tiled_6h T=" + std::to_string(T);
        check_bits(tag.c_str(), g_out.data(), r_out.data(), size_t(T) * H * 4u);
    }
}

void test_fitq_plain8_prefill_and_mhc_bm64_6h_property() {
    std::printf("[6h-3] Direct-reg Plain8 prefill WMMA & Class-F BM=64 mHC + GDN chunk64 property\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6803ULL);
    void* st = gpu.st->native_handle();

    // Direct-reg Plain8 WMMA (M=20, 64, 140) vs exact SIMT rows_exact oracle (rot_out in {1, 128}, BF16 + F32).
    for (const uint32_t N : {2048u, 3072u}) {
        const uint32_t K = 2048u;
        std::vector<uint8_t>  w(size_t(N) * K);
        std::vector<uint16_t> sr(N);
        std::vector<uint32_t> os(N / 32u);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        for (auto& v : os) v = rand_u32(r);
        auto dw = dup(w), dsr = dup(sr), dos = dup(os);

        for (const uint32_t M : {20u, 64u, 140u}) {
            const auto x = rand_bf16(r, size_t(M) * K, 1.0);
            auto dx = dup(x), da = dalloc(size_t(M) * K), damax = dalloc(M * 4u), dsuma = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), nullptr, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(),
                                            M, K, 1u);
            for (const uint32_t rot_out : {1u, 128u}) {
                for (const bool f32 : {false, true}) {
                    const size_t ob = f32 ? 4u : 2u;
                    auto d_ref = dalloc(size_t(M) * N * ob), d_got = dalloc(size_t(M) * N * ob);
                    fk::FitqDenseParams dp{};
                    dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 1u; dp.rot_out = rot_out;
                    dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = f32;
                    fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                                  dsr.dev_ptr(), dos.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
                    fk::launch_fitq_dense_a8_wmma(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                                  dsr.dev_ptr(), dos.dev_ptr(), d_got.dev_ptr(), dp, nullptr);
                    sync();
                    const auto vr = dl<uint16_t>(d_ref.view(), size_t(M) * N * ob / 2u);
                    const auto vg = dl<uint16_t>(d_got.view(), size_t(M) * N * ob / 2u);
                    const std::string tag = "plain8_wmma M=" + std::to_string(M) + " N=" + std::to_string(N) +
                                            " r=" + std::to_string(rot_out) + (f32 ? " F32" : " BF16");
                    check_bits(tag.c_str(), vg.data(), vr.data(), size_t(M) * N * ob);
                }
            }
        }
    }
}

void test_fitq_hs_v2_6i_property() {
    std::printf("[6i-1] HeadScreen v2 negative/zero-span/peaked 0-bit-diff property (M=1..16, K=2048,4096)\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6901ULL);
    void* st = gpu.st->native_handle();
    for (const uint32_t K : {2048u, 4096u}) {
        const uint32_t V = 4096u;
        std::vector<uint8_t>  w(size_t(V) * K);
        std::vector<uint16_t> sr(V);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        // Include zero-span groups (constant 32-element group) and negative/tiny scales.
        for (uint32_t k = 0; k < 64u; ++k) w[size_t(7u) * K + k] = 177u;
        for (uint32_t v = 0; v < V; ++v) {
            const uint16_t hpos = f2h_pos(0.04f + 0.25f * static_cast<float>(r.uni()));
            sr[v] = (v % 5u == 0u) ? static_cast<uint16_t>(hpos | 0x8000u) : hpos;
        }
        auto dw = dup(w), dsr = dup(sr);
        const auto sz = fk::fitq_plain8_hs_table_sizes(V, K);
        auto dq4 = dalloc(sz.q4_bytes), dgs = dalloc(sz.gscale_bytes), dbeta = dalloc(sz.beta_bytes);
        auto dws = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
        fk::launch_fitq_plain8_hs_build(st, dw.dev_ptr(), dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(),
                                        dbeta.dev_ptr(), V, K);
        sync();
        for (const uint32_t M : {1u, 2u, 8u, 16u}) {
            auto x = rand_bf16(r, size_t(M) * K, 1.0);
            for (uint32_t c = 0; c < K; ++c) {
                const float wt = static_cast<float>(int(w[size_t(333u) * K + c]) - 128) / 127.0f;
                x[c] = f2b(static_cast<float>(r.gauss() * 0.25) + wt * 3.0f);
            }
            auto dx = dup(x);
            auto da = dalloc(size_t(M) * K), damax = dalloc(M * 4u), dsuma = dalloc(M * 4u);
            auto dlogits = dalloc(size_t(M) * V * 4u), dids = dalloc(M * 4u), dvals = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), nullptr, da.dev_ptr(), damax.dev_ptr(),
                                            dsuma.dev_ptr(), M, K, 1u);
            fk::FitqDenseParams dp{};
            dp.M = M; dp.N = V; dp.K = K; dp.rot_in = 1u; dp.rot_out = 1u;
            dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = true;
            fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                          dsr.dev_ptr(), nullptr, dlogits.dev_ptr(), dp, nullptr);
            fk::launch_fitq_plain8_hs_pipeline(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                               dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(), dbeta.dev_ptr(),
                                               dws.dev_ptr(), dids.dev_ptr(), dvals.dev_ptr(), M, V, K);
            sync();
            const auto logits   = dl<float>(dlogits.view(), size_t(M) * V);
            const auto got_ids  = dl<int32_t>(dids.view(), M);
            const auto got_vals = dl<uint32_t>(dvals.view(), M);
            for (uint32_t m = 0; m < M; ++m) {
                float bv = 0.0f; uint32_t bi = 0xFFFFFFFFu;
                for (uint32_t v = 0; v < V; ++v) {
                    const float lv = logits[size_t(m) * V + v];
                    if (std::isnan(lv)) continue;
                    if (bi == 0xFFFFFFFFu || lv > bv) { bv = lv; bi = v; }
                }
                CHECK(got_ids[m] == int32_t(bi));
                uint32_t exp_bits = 0u;
                std::memcpy(&exp_bits, &bv, 4u);
                if (bv == 0.0f) CHECK(dl<float>(dvals.view(), M)[m] == 0.0f);
                else CHECK(got_vals[m] == exp_bits);
            }
        }
    }
}

void test_fitq_w2_singlepass_and_plain8_6i_property() {
    std::printf("[6i-2] Single-pass fused w2+combine & Plain8 single-pass rows_exact 0-bit-diff (R=1..4)\n");
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 16u, topk = 8u, H = 512u, I = 256u, w2_rot_in = 256u, rot_out = 128u;
    Rng r(0x6902ULL);
    void* st = gpu.st->native_handle();
    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3, FitqCodeType::T3P5,
                                                 FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};
    std::vector<uint32_t> slab2;
    std::vector<fk::FitqExpertDesc> d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c2 = e % 7u;
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d2[e] = {slab2.size(), units[c2], c2};
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i) slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr2(size_t(E) * H);
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os2(size_t(E) * (H / 32u));
    for (auto& w : os2) w = rand_u32(r);
    auto d_s2 = dup(slab2), d_d2 = dup(d2), d_sr2 = dup(sr2), d_os2 = dup(os2);
    auto d_ws = dalloc(4ull << 20);

    constexpr uint32_t Rmax = 4u;
    std::vector<int32_t> eids(Rmax * topk);
    for (uint32_t i = 0; i < Rmax * topk; ++i) eids[i] = int32_t((i * 5u + 1u) % E);
    std::vector<int8_t> mid8(size_t(Rmax) * topk * I);
    for (auto& v : mid8) v = static_cast<int8_t>(int(r.u64() % 240u) - 120);
    std::vector<float> midmax(Rmax * topk);
    std::vector<int32_t> midsum(Rmax * topk, 0);
    for (uint32_t p = 0; p < Rmax * topk; ++p) {
        midmax[p] = 0.25f + 0.75f * static_cast<float>(r.uni());
        int32_t s = 0;
        for (uint32_t c = 0; c < I; ++c) s += int32_t(mid8[size_t(p) * I + c]);
        midsum[p] = s;
    }
    auto d_eids = dup(eids), d_mid8 = dup(mid8), d_midmax = dup(midmax), d_midsum = dup(midsum);
    for (const bool out_f32 : {false, true}) {
        const size_t ob = out_f32 ? 4u : 2u;
        auto d_r4 = dalloc(size_t(Rmax) * H * ob);
        fk::FitqMoeParams mp{};
        mp.num_rows = Rmax; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = w2_rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
        fk::launch_fitq_moe_w2_het_a8_simt_combine(
            st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), d_eids.dev_ptr(), d_s2.dev_ptr(),
            static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr()), 0x7Fu, d_sr2.dev_ptr(), d_os2.dev_ptr(),
            d_ws.dev_ptr(), d_r4.dev_ptr(), mp, out_f32);
        sync();
        const auto y4 = dl<uint8_t>(d_r4.view(), size_t(Rmax) * H * ob);
        for (uint32_t row = 0; row < Rmax; ++row) {
            std::vector<int32_t> e1(eids.begin() + row * topk, eids.begin() + (row + 1u) * topk);
            std::vector<int8_t>  m1(mid8.begin() + size_t(row) * topk * I, mid8.begin() + size_t(row + 1u) * topk * I);
            std::vector<float>   mx1(midmax.begin() + row * topk, midmax.begin() + (row + 1u) * topk);
            std::vector<int32_t> ms1(midsum.begin() + row * topk, midsum.begin() + (row + 1u) * topk);
            auto de1 = dup(e1), dm1 = dup(m1), dmx1 = dup(mx1), dms1 = dup(ms1), d_r1 = dalloc(size_t(H) * ob);
            mp.num_rows = 1u;
            fk::launch_fitq_moe_w2_het_a8_simt_combine(
                st, dm1.dev_ptr(), dmx1.dev_ptr(), dms1.dev_ptr(), de1.dev_ptr(), d_s2.dev_ptr(),
                static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr()), 0x7Fu, d_sr2.dev_ptr(), d_os2.dev_ptr(),
                d_ws.dev_ptr(), d_r1.dev_ptr(), mp, out_f32);
            sync();
            const auto y1 = dl<uint8_t>(d_r1.view(), size_t(H) * ob);
            const std::string tag = "w2_combine rows_exact R=4 row=" + std::to_string(row) + (out_f32 ? " F32" : " BF16");
            check_bits(tag.c_str(), &y4[size_t(row) * H * ob], y1.data(), size_t(H) * ob);
        }
    }

    // Plain8 single-pass rows_exact across M=1, 4, 16 (N=2048,3072, K=2048, rot_out=1).
    for (const uint32_t N : {2048u, 3072u}) {
        const uint32_t K = 2048u;
        std::vector<uint8_t>  w(size_t(N) * K);
        std::vector<uint16_t> sr(N);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        auto dw = dup(w), dsr = dup(sr);
        const auto x16 = rand_bf16(r, size_t(16u) * K, 1.0);
        auto dx16 = dup(x16), da16 = dalloc(size_t(16u) * K), dam16 = dalloc(16u * 4u), dsm16 = dalloc(16u * 4u);
        auto dy16 = dalloc(size_t(16u) * N * 2u);
        fk::launch_fitq_rotate_quant_a8(st, dx16.dev_ptr(), nullptr, da16.dev_ptr(), dam16.dev_ptr(), dsm16.dev_ptr(),
                                        16u, K, 1u);
        fk::FitqDenseParams dp{};
        dp.M = 16u; dp.N = N; dp.K = K; dp.rot_in = 1u; dp.rot_out = 1u;
        dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = false;
        fk::launch_fitq_dense_a8_simt(st, da16.dev_ptr(), dam16.dev_ptr(), dsm16.dev_ptr(), dw.dev_ptr(), dsr.dev_ptr(),
                                      nullptr, dy16.dev_ptr(), dp, d_ws.dev_ptr());
        sync();
        const auto y16 = dl<uint16_t>(dy16.view(), size_t(16u) * N);
        for (uint32_t row : {0u, 7u, 15u}) {
            std::vector<uint16_t> x1(x16.begin() + size_t(row) * K, x16.begin() + size_t(row + 1u) * K);
            auto dx1 = dup(x1), da1 = dalloc(K), dam1 = dalloc(4u), dsm1 = dalloc(4u), dy1 = dalloc(size_t(N) * 2u);
            fk::launch_fitq_rotate_quant_a8(st, dx1.dev_ptr(), nullptr, da1.dev_ptr(), dam1.dev_ptr(), dsm1.dev_ptr(),
                                            1u, K, 1u);
            dp.M = 1u;
            fk::launch_fitq_dense_a8_simt(st, da1.dev_ptr(), dam1.dev_ptr(), dsm1.dev_ptr(), dw.dev_ptr(),
                                          dsr.dev_ptr(), nullptr, dy1.dev_ptr(), dp, d_ws.dev_ptr());
            sync();
            const auto y1 = dl<uint16_t>(dy1.view(), N);
            const std::string tag = "plain8_singlepass rows_exact N=" + std::to_string(N) + " r=" + std::to_string(row);
            check_bits(tag.c_str(), &y16[size_t(row) * N], y1.data(), size_t(N) * 2u);
        }
    }
}

void test_fitq_bm16_simt_and_t6_wmma_6i_property() {
    std::printf("[6i-3] bm16_tiled low-row (<=4 vs >4) SIMT fast-path & Packed T6 WMMA 0-bit-diff property\n");
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 32u, topk = 8u, H = 512u, I = 256u, rot_in = 512u, rot_out = 128u, w2_rot_in = 256u;
    Rng r(0x6903ULL);
    void* st = gpu.st->native_handle();
    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3, FitqCodeType::T3P5,
                                                 FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    std::vector<int32_t> b13[kFitqNumCodeTypes], b2[kFitqNumCodeTypes];
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = (e * 3u + 1u) % 7u, c2 = (e * 5u + 2u) % 7u;
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), units[c13], c13};
        d2[e]  = {slab2.size(), units[c2], c2};
        b13[c13].push_back(int32_t(e));
        b2[c2].push_back(int32_t(e));
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
        os2(size_t(E) * (H / 32u));
    for (auto& w : sin13) w = rand_u32(r);
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);
    auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
         d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);
    DeviceBuffer d_b13[kFitqNumCodeTypes], d_b2[kFitqNumCodeTypes];
    uint32_t n13[kFitqNumCodeTypes]{}, n2[kFitqNumCodeTypes]{};
    const void *q13[kFitqNumCodeTypes]{}, *q2[kFitqNumCodeTypes]{};
    for (uint32_t c = 0; c < kFitqNumCodeTypes; ++c) {
        n13[c] = uint32_t(b13[c].size()); n2[c] = uint32_t(b2[c].size());
        if (n13[c]) { d_b13[c] = dup(b13[c]); q13[c] = d_b13[c].dev_ptr(); }
        if (n2[c])  { d_b2[c]  = dup(b2[c]);  q2[c]  = d_b2[c].dev_ptr();  }
    }
    // T = 6: mixed low-row experts (rows 1,2,3,4) AND >4-row experts (rows 6) so both paths execute in the same launch.
    const uint32_t T = 6u, P = T * topk;
    const auto x = rand_bf16(r, size_t(T) * H, 1.0);
    std::vector<int32_t> eids(P);
    std::vector<float> ewts(P);
    for (uint32_t t = 0; t < T; ++t) {
        eids[t * topk + 0u] = 0;                         // rows == 6 (> 4 -> WMMA path)
        eids[t * topk + 1u] = int32_t(1u + (t / 4u));    // rows == 4 (== 4 -> low-row SIMT) and 2
        eids[t * topk + 2u] = int32_t(3u + (t / 3u));    // rows == 3
        eids[t * topk + 3u] = int32_t(5u + t);           // rows == 1
        eids[t * topk + 4u] = int32_t(11u + t);          // rows == 1
        eids[t * topk + 5u] = int32_t(17u + (t / 2u));   // rows == 2
        eids[t * topk + 6u] = int32_t(20u + (t / 3u));   // rows == 3
        eids[t * topk + 7u] = int32_t(22u + (t / 4u));   // rows == 4 / 2
        for (uint32_t k = 0; k < topk; ++k) ewts[t * topk + k] = 0.125f + 0.01f * float(k);
    }
    auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
    auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
    auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
    auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
    auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
         d_midsum = dalloc(P * 4u), d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
    auto d_ref_y = dalloc(size_t(P) * H * 2u), d_got_y = dalloc(size_t(P) * H * 2u);
    auto d_ref = dalloc(size_t(T) * H * 4u), d_got = dalloc(size_t(T) * H * 4u);

    fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                    d_suma.dev_ptr(), T, H, rot_in);
    fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                   d_src.dev_ptr(), T, E, topk);
    fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                  d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                  d_wts.dev_ptr(), P, topk, H);
    fk::FitqMoeParams mp{};
    mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());
    fk::launch_fitq_moe_w13_het_a8_wmma(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(), d_wts.dev_ptr(),
                                        d_off.dev_ptr(), d_s13.dev_ptr(), p13, n13, q13, d_sr13.dev_ptr(),
                                        d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                        d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
    fk::launch_fitq_moe_w2_het_a8_wmma(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), d_off.dev_ptr(),
                                       d_s2.dev_ptr(), p2, n2, q2, d_sr2.dev_ptr(), d_os2.dev_ptr(),
                                       d_ref_y.dev_ptr(), T, mp);
    fk::launch_fitq_moe_scatter_combine_bf16(st, d_ref_y.dev_ptr(), d_pos.dev_ptr(), d_ref.dev_ptr(), T, topk, H, true);
    fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                              d_wts.dev_ptr(), d_off.dev_ptr(), d_s13.dev_ptr(), p13,
                                              d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in,
                                              d_tile.dev_ptr(), d_mid.dev_ptr(), d_mid8.dev_ptr(),
                                              d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
    fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                             d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(), d_os2.dev_ptr(),
                                             d_tile.dev_ptr(), d_got_y.dev_ptr(), P, T, mp);
    fk::launch_fitq_moe_scatter_combine_bf16(st, d_got_y.dev_ptr(), d_pos.dev_ptr(), d_got.dev_ptr(), T, topk, H, true);
    sync();
    check_bits("bm16_tiled_lowrow_6i", dl<uint32_t>(d_got.view(), size_t(T) * H).data(),
               dl<uint32_t>(d_ref.view(), size_t(T) * H).data(), size_t(T) * H * 4u);

    // Packed T6 WMMA cross-chunk prefetch (M=64, N=2048, K=2048, rot_out=128) vs exact SIMT.
    const uint32_t M = 64u, N = 2048u, K = 2048u;
    const auto* spec = fitq_code_spec(FitqCodeType::T6);
    std::vector<uint32_t> pay(size_t(N / 16u) * (K / 16u) * spec->W);
    for (auto& v : pay) v = rand_u32(r);
    std::vector<uint16_t> sr(N);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os(N / 32u);
    for (auto& v : os) v = rand_u32(r);
    const auto xd = rand_bf16(r, size_t(M) * K, 1.0);
    auto d_pay = dup(pay), d_sr = dup(sr), d_os = dup(os), d_xd = dup(xd);
    auto d_ad = dalloc(size_t(M) * K), d_amd = dalloc(M * 4u), d_smd = dalloc(M * 4u);
    auto d_yref = dalloc(size_t(M) * N * 2u), d_ygot = dalloc(size_t(M) * N * 2u);
    fk::launch_fitq_rotate_quant_a8(st, d_xd.dev_ptr(), nullptr, d_ad.dev_ptr(), d_amd.dev_ptr(), d_smd.dev_ptr(), M, K, 1u);
    fk::FitqDenseParams dp{};
    dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 1u; dp.rot_out = 128u; dp.unit = 0.0368f;
    dp.kind = FitqStorageKind::Packed; dp.code = FitqCodeType::T6; dp.out_is_f32 = false;
    fk::launch_fitq_dense_a8_simt(st, d_ad.dev_ptr(), d_amd.dev_ptr(), d_smd.dev_ptr(), d_pay.dev_ptr(),
                                  d_sr.dev_ptr(), d_os.dev_ptr(), d_yref.dev_ptr(), dp, nullptr);
    fk::launch_fitq_dense_a8_wmma(st, d_ad.dev_ptr(), d_amd.dev_ptr(), d_smd.dev_ptr(), d_pay.dev_ptr(),
                                  d_sr.dev_ptr(), d_os.dev_ptr(), d_ygot.dev_ptr(), dp, nullptr);
    sync();
    check_bits("packed_t6_wmma_6i", dl<uint16_t>(d_ygot.view(), size_t(M) * N).data(),
               dl<uint16_t>(d_yref.view(), size_t(M) * N).data(), size_t(M) * N * 2u);
}

void test_mhc_fused_t1_6i_property() {
    std::printf("[6i-4] Fused T=1 mHC RMSNorm+hc_down 0-bit-diff vs T=2 rows_exact (hn, dws, inj, x_out)\n");
    // [P14] Pin the legacy SIMT rows_exact path (i8 shadows are consumed by it, not by the WMMA twin).
    hc_set_wmma_exact_override_for_test(0);
    Rng r(0x6904ULL);
    const uint32_t H = 2048u, HC = 4u, LR = 256u, N = HC * H;
    auto dnw = dup(rand_bf16(r, N, 0.5)), dwd = dup(rand_bf16(r, size_t(LR) * N, 0.3)),
         dwu = dup(rand_bf16(r, size_t(N) * LR, 0.3)), dwi = dup(rand_bf16(r, size_t(HC) * N, 0.3));
    auto dwd_i8 = dalloc(size_t(LR) * N), dwd_s = dalloc(size_t(LR) * 4u),
         dwu_i8 = dalloc(size_t(N) * LR), dwu_s = dalloc(size_t(N) * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), LR, N));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), N, LR));
    HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                 dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(), H, HC, LR};

    const auto h2 = rand_bf16(r, size_t(2u) * N, 1.5);
    auto dh2 = dup(h2), dx2 = dalloc(size_t(2u) * H * 2u), dinj2 = dalloc(size_t(2u) * HC * 4u),
         dxm2 = dalloc(size_t(2u) * H * 2u);
    auto ws2 = dalloc(hc_workspace_bytes(2u, H, HC, LR));
    CHECK_OK(launch_hc_read(*gpu.st, hw, dh2.view(), dx2.view(), dinj2.view(), ws2.view(), 2u));
    CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh2.view(), dxm2.view(), ws2.view(), 2u));
    sync();
    const auto x2 = dl<uint16_t>(dx2.view(), size_t(2u) * H), xm2 = dl<uint16_t>(dxm2.view(), size_t(2u) * H);
    const auto inj2 = dl<float>(dinj2.view(), size_t(2u) * HC);

    auto ws1 = dalloc(hc_workspace_bytes(1u, H, HC, LR));
    for (uint32_t t = 0; t < 2u; ++t) {
        std::vector<uint16_t> h1(h2.begin() + size_t(t) * N, h2.begin() + size_t(t + 1u) * N);
        auto dh1 = dup(h1), dx1 = dalloc(size_t(H) * 2u), dinj1 = dalloc(size_t(HC) * 4u), dxm1 = dalloc(size_t(H) * 2u);
        CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1u));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws1.view(), 1u));
        sync();
        check_bits(("hc_fused_t1 x t=" + std::to_string(t)).c_str(), dl<uint16_t>(dx1.view(), H).data(),
                   &x2[size_t(t) * H], size_t(H) * 2u);
        check_bits(("hc_fused_t1 inj t=" + std::to_string(t)).c_str(), dl<float>(dinj1.view(), HC).data(),
                   &inj2[size_t(t) * HC], size_t(HC) * 4u);
        check_bits(("hc_fused_t1 xm t=" + std::to_string(t)).c_str(), dl<uint16_t>(dxm1.view(), H).data(),
                   &xm2[size_t(t) * H], size_t(H) * 2u);
    }
    hc_set_wmma_exact_override_for_test(-1);
}

void test_fitq_hs_6j_property() {
    std::printf("[6j-1] Plain8 HeadScreen 0-bit-diff vs coalesced argmax & zero fallback (M=1..16, K=2048, V=4096)\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6A01ULL);
    void* st = gpu.st->native_handle();

    const uint32_t V = 4096u, K = 2048u;
    std::vector<uint8_t>  w(size_t(V) * K);
    std::vector<uint16_t> sr(V);
    for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
    // Give the tie cluster strictly higher positive scale (0.5f vs <=0.25f) so row 123 is guaranteed global winner.
    for (auto& v : sr) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    // Anchor columns 0 and 7 so rows 2049/2050 strictly score below row 123/2048 for adversarial inputs.
    w[size_t(123u) * K + 0u] = 200u;
    w[size_t(123u) * K + 7u] = 200u;
    sr[123u] = f2h_pos(0.50f);
    std::memcpy(&w[size_t(2048u) * K], &w[size_t(123u) * K], K);
    sr[2048u] = sr[123u];
    std::memcpy(&w[size_t(2049u) * K], &w[size_t(123u) * K], K);
    w[size_t(2049u) * K + 0u] = 199u;
    sr[2049u] = sr[123u];
    std::memcpy(&w[size_t(2050u) * K], &w[size_t(123u) * K], K);
    w[size_t(2050u) * K + 7u] = 198u;
    sr[2050u] = sr[123u];

    auto dw = dup(w), dsr = dup(sr);
    const auto sz = fk::fitq_plain8_hs_table_sizes(V, K);
    auto dq4 = dalloc(sz.q4_bytes), dgs = dalloc(sz.gscale_bytes), dbeta = dalloc(sz.beta_bytes);
    auto dws = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
    auto dws_am = dalloc(fk::fitq_plain8_argmax_workspace_bytes(V));
    fk::launch_fitq_plain8_hs_build(st, dw.dev_ptr(), dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(),
                                    dbeta.dev_ptr(), V, K);
    sync();

    // Mirror `HsLayout` offsets from `core/kernels/fitq_head_screen.hip` tied to public ABI constants.
    static_assert(fk::kFitqPlain8HsMaxRows == 16u && fk::kFitqPlain8HsMaxK == 8192u,
                  "HsLayout workspace offset check assumes kHsRows=16, kFitqPlain8HsMaxK=8192");
    auto align256 = [](uint64_t b) constexpr -> uint64_t { return (b + 255ULL) & ~255ULL; };
    constexpr uint64_t kRows = fk::kFitqPlain8HsMaxRows;
    constexpr uint64_t kGMax = fk::kFitqPlain8HsMaxK / 32u;
    constexpr uint64_t kCandCntOff = align256(kRows * kGMax * 4ULL) + align256(kRows * 8ULL * 4ULL) +
                                   align256(3ULL * kRows * 4ULL) + align256(kRows * 512ULL * 4ULL) +
                                   align256(kRows * 64ULL * 4ULL) + align256(kRows * 64ULL * 4ULL) +
                                   align256(kRows * 4ULL) + align256(kRows * 4ULL);
    constexpr uint64_t kNeedFbOff  = kCandCntOff + align256(kRows * 4ULL);
    constexpr uint64_t kLateFbOff  = kNeedFbOff + align256(kRows * 4ULL);
    static_assert(kCandCntOff == 58624ULL && kNeedFbOff == 58880ULL && kLateFbOff == 59136ULL,
                  "HsLayout offsets drifted from fitq_head_screen.hip");

    for (const uint32_t M : {1u, 4u, 5u, 12u, 16u}) {
        auto x = rand_bf16(r, size_t(M) * K, 1.0);
        // Make row 0 (and odd rows when M > 1) strongly aligned with adversarial near-tie cluster around row 123.
        for (uint32_t m = 0u; m < M; ++m) {
            if (m == 0u || (m & 1u) != 0u) {
                for (uint32_t c = 0u; c < K; ++c) {
                    const float wt = static_cast<float>(int(w[size_t(123u) * K + c]) - 128) / 127.0f;
                    x[size_t(m) * K + c] = f2b(static_cast<float>(r.gauss() * 0.05) + wt * 2.5f);
                }
                x[size_t(m) * K + 0u] = f2b(2.5f);
                x[size_t(m) * K + 7u] = f2b(2.5f);
            }
        }
        auto dx = dup(x);
        auto da = dalloc(size_t(M) * K), damax = dalloc(M * 4u), dsuma = dalloc(M * 4u);
        auto dids = dalloc(M * 4u), dvals = dalloc(M * 4u);
        auto dref_id = dalloc(4u), dref_val = dalloc(4u);
        fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), nullptr, da.dev_ptr(), damax.dev_ptr(),
                                        dsuma.dev_ptr(), M, K, 1u);
        fk::launch_fitq_plain8_hs_pipeline(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                           dsr.dev_ptr(), dq4.dev_ptr(), dgs.dev_ptr(), dbeta.dev_ptr(),
                                           dws.dev_ptr(), dids.dev_ptr(), dvals.dev_ptr(), M, V, K);
        sync();
        const auto got_ids  = dl<int32_t>(dids.view(), M);
        const auto got_vals = dl<uint32_t>(dvals.view(), M);
        const auto cand_cnt = dl<uint32_t>(dws.view(kCandCntOff, M * 4u), M);
        const auto need_fb  = dl<uint32_t>(dws.view(kNeedFbOff, M * 4u), M);
        const auto late_fb  = dl<uint32_t>(dws.view(kLateFbOff, M * 4u), M);

        for (uint32_t m = 0u; m < M; ++m) {
            CHECK(need_fb[m] == 0u);
            CHECK(late_fb[m] == 0u);
            CHECK(cand_cnt[m] >= 1u && cand_cnt[m] <= 2048u);
            if (m == 0u || (m & 1u) != 0u) CHECK(got_ids[m] == 123);
            fk::launch_fitq_plain8_coalesced_argmax(
                st, da.view(size_t(m) * K, K).dev_ptr, damax.view(size_t(m) * 4u, 4u).dev_ptr,
                dsuma.view(size_t(m) * 4u, 4u).dev_ptr, dw.dev_ptr(), dsr.dev_ptr(), dws_am.dev_ptr(),
                dref_id.dev_ptr(), dref_val.dev_ptr(), V, K);
            sync();
            const auto ref_id  = dl<int32_t>(dref_id.view(), 1u);
            const auto ref_val = dl<uint32_t>(dref_val.view(), 1u);
            CHECK(got_ids[m] == ref_id[0]);
            CHECK(got_vals[m] == ref_val[0]);
        }
        std::printf("  ok   hs_6j M=%-2u V=%u K=%u (zero fallback, 0-bit-diff argmax)\n", M, V, K);
    }
}

void test_fitq_moe_bm64_and_dense_1x8_6j_property() {
    std::printf("[6j-2] MoE tiled (T=1024 -> bm64) & Dense WMMA (BM=128 T5/T6/Plain8 -> 1x8) vs SIMT\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6A02ULL);
    void* st = gpu.st->native_handle();

    // Part A: launch_fitq_moe_w13_het_a8_wmma_tiled (T = 1024 >= 1024) vs SIMT reference chunks.
    {
        constexpr uint32_t E = 18u, topk = 8u, H = 512u, I = 256u, rot_in = 512u, rot_out = 128u, w2_rot_in = 256u;
        constexpr uint32_t T = 1024u, P = T * topk;
        const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
        const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                     FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};
        std::vector<uint32_t> slab13, slab2;
        std::vector<fk::FitqExpertDesc> d13(E), d2(E);
        uint32_t mask13 = 0u, mask2 = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c13 = (e * 5u + 2u) % 7u, c2 = (e * 3u + 4u) % 7u;
            while (slab13.size() % 16u != 0u) slab13.push_back(0u);
            while (slab2.size() % 16u != 0u) slab2.push_back(0u);
            d13[e] = {slab13.size(), units[c13], c13};
            d2[e]  = {slab2.size(), units[c2], c2};
            mask13 |= 1u << c13;
            mask2  |= 1u << c2;
            for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W; ++i)
                slab13.push_back(rand_u32(r));
            for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
                slab2.push_back(rand_u32(r));
        }
        std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
        for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
            os2(size_t(E) * (H / 32u));
        for (auto& w : sin13) w = rand_u32(r);
        for (auto& w : os13) w = rand_u32(r);
        for (auto& w : sin2) w = rand_u32(r);
        for (auto& w : os2) w = rand_u32(r);
        auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
             d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);

        const auto x = rand_bf16(r, size_t(T) * H, 1.0);
        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        // Ragged non-multiple-of-64 expert counts across bm64/bm32/bm16/empty:
        // counts = {0:1023, 1:1007, 2:961, 3:959, 4:897, 5:824, 6:301, 7:445, 8:200, 9:127, 10:65, 11:63, 12:17,
        //           13:1, 14:723, 15:579, 16:0, 17:0}; 8 disjoint pairs ensure distinct topk per token.
        for (uint32_t t = 0u; t < T; ++t) {
            eids[t * topk + 0u] = (t < 1u)   ? 13 : 0;
            eids[t * topk + 1u] = (t < 17u)  ? 12 : 1;
            eids[t * topk + 2u] = (t < 63u)  ? 11 : 2;
            eids[t * topk + 3u] = (t < 65u)  ? 10 : 3;
            eids[t * topk + 4u] = (t < 127u) ? 9  : 4;
            eids[t * topk + 5u] = (t < 200u) ? 8  : 5;
            eids[t * topk + 6u] = (t < 301u) ? 6  : 14;
            eids[t * topk + 7u] = (t < 445u) ? 7  : 15;
            for (uint32_t k = 0u; k < topk; ++k) {
                ewts[t * topk + k] = 0.125f + 0.01f * float(k);
            }
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
        auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
        auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
             d_midsum = dalloc(P * 4u);
        auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
        auto d_got_y = dalloc(size_t(P) * H * 2u), d_got = dalloc(size_t(T) * H * 2u), d_ref = dalloc(size_t(T) * H * 2u);

        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, E, topk);
        fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                      d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                      d_wts.dev_ptr(), P, topk, H);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
        const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
        const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                                  d_wts.dev_ptr(), d_off.dev_ptr(), d_s13.dev_ptr(), p13,
                                                  d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in,
                                                  d_tile.dev_ptr(), d_mid.dev_ptr(), d_mid8.dev_ptr(),
                                                  d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                 d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(),
                                                 d_os2.dev_ptr(), d_tile.dev_ptr(), d_got_y.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_got_y.dev_ptr(), d_pos.dev_ptr(), d_got.dev_ptr(), T, topk, H, false);

        // Reference SIMT in 16-row chunks (exact oracle).
        constexpr uint32_t kC = 16u;
        auto d_mids = dalloc(size_t(kC) * topk * I * 2u), d_mid8s = dalloc(size_t(kC) * topk * I),
             d_midmaxs = dalloc(kC * topk * 4u), d_midsums = dalloc(kC * topk * 4u),
             d_ypairs = dalloc(size_t(kC) * topk * H * 2u);
        for (uint32_t t0 = 0u; t0 < T; t0 += kC) {
            const uint32_t mc = std::min(kC, T - t0);
            fk::FitqMoeParams mp_s = mp;
            mp_s.num_rows = mc;
            fk::launch_fitq_moe_w13_het_a8_simt(
                st, d_a.view(size_t(t0) * H, size_t(mc) * H).dev_ptr, d_amax.view(t0 * 4u, mc * 4u).dev_ptr,
                d_suma.view(t0 * 4u, mc * 4u).dev_ptr, d_eids.view(size_t(t0) * topk * 4u, size_t(mc) * topk * 4u).dev_ptr,
                d_ewts.view(size_t(t0) * topk * 4u, size_t(mc) * topk * 4u).dev_ptr, d_s13.dev_ptr(), p13, mask13,
                d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mids.dev_ptr(),
                d_mid8s.dev_ptr(), d_midmaxs.dev_ptr(), d_midsums.dev_ptr(), mp_s, nullptr);
            fk::launch_fitq_moe_w2_het_a8_simt(
                st, d_mid8s.dev_ptr(), d_midmaxs.dev_ptr(), d_midsums.dev_ptr(),
                d_eids.view(size_t(t0) * topk * 4u, size_t(mc) * topk * 4u).dev_ptr, d_s2.dev_ptr(), p2, mask2,
                d_sr2.dev_ptr(), d_os2.dev_ptr(), d_ypairs.dev_ptr(), mp_s);
            fk::launch_fitq_moe_combine_bf16(st, d_ypairs.dev_ptr(),
                                             d_ref.view(size_t(t0) * H * 2u, size_t(mc) * H * 2u).dev_ptr,
                                             mc, topk, H);
        }
        sync();
        const auto got = dl<uint16_t>(d_got.view(), size_t(T) * H);
        const auto ref = dl<uint16_t>(d_ref.view(), size_t(T) * H);
        double num = 0.0, den = 0.0, max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double fg = b2f(got[i]), fr = b2f(ref[i]), df = std::fabs(fg - fr);
            num += df * df;
            den += fr * fr;
            max_abs = std::max(max_abs, df);
            max_ref = std::max(max_ref, std::fabs(fr));
        }
        const double rl2 = std::sqrt(num / std::max(den, 1e-30));
        std::printf("  ok   moe_tiled T=%u vs SIMT: max_abs=%.4g (max_ref=%.4g) rel_l2=%.3e\n", T, max_abs, max_ref, rl2);
        CHECK(rl2 <= 2e-3);
        CHECK(max_abs <= std::max(0.05, 0.03 * max_ref));
    }

    // Part B: launch_fitq_dense_a8_wmma (BM=128: M=128, 140; Packed T5/T6 & Plain8) vs SIMT.
    {
        const uint32_t N = 2048u, K = 2048u;
        std::vector<uint16_t> sr(N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin(K / 32u), os(N / 32u);
        for (auto& v : sin) v = rand_u32(r);
        for (auto& v : os) v = rand_u32(r);
        auto d_sr = dup(sr), d_sin = dup(sin), d_os = dup(os);

        std::vector<uint8_t> wp8(size_t(N) * K);
        for (auto& b : wp8) b = static_cast<uint8_t>(r.u64() >> 24);
        auto d_wp8 = dup(wp8);

        struct KindCfg { FitqStorageKind kind; FitqCodeType code; float unit; const char* tag; };
        const KindCfg cfgs[3] = {
            {FitqStorageKind::Plain8, FitqCodeType::T2, 1.0f, "Plain8"},
            {FitqStorageKind::Packed, FitqCodeType::T5, 0.033f, "T5"},
            {FitqStorageKind::Packed, FitqCodeType::T6, 0.037f, "T6"},
        };
        DeviceBuffer d_pay[3];
        for (int ci = 1; ci < 3; ++ci) {
            const auto* sp = fitq_code_spec(cfgs[ci].code);
            std::vector<uint32_t> pay(size_t(N / 16u) * (K / 16u) * sp->W);
            for (auto& v : pay) v = rand_u32(r);
            d_pay[ci] = dup(pay);
        }

        for (const uint32_t M : {128u, 140u}) {
            const auto x = rand_bf16(r, size_t(M) * K, 1.0);
            auto d_x = dup(x), d_a = dalloc(size_t(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), M, K, K);
            for (int ci = 0; ci < 3; ++ci) {
                const void* wptr = (ci == 0) ? d_wp8.dev_ptr() : d_pay[ci].dev_ptr();
                for (const uint32_t rot_out : {1u, 128u}) {
                    for (const bool f32 : {false, true}) {
                        const size_t ob = f32 ? 4u : 2u;
                        auto d_ref = dalloc(size_t(M) * N * ob), d_got = dalloc(size_t(M) * N * ob);
                        fk::FitqDenseParams dp{};
                        dp.M = M; dp.N = N; dp.K = K; dp.rot_in = K; dp.rot_out = rot_out;
                        dp.unit = cfgs[ci].unit; dp.kind = cfgs[ci].kind; dp.code = cfgs[ci].code; dp.out_is_f32 = f32;
                        fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
                        fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_got.dev_ptr(), dp, nullptr);
                        sync();
                        double num = 0.0, den = 0.0, max_abs = 0.0, max_ref = 0.0;
                        if (f32) {
                            const auto vr = dl<float>(d_ref.view(), size_t(M) * N);
                            const auto vg = dl<float>(d_got.view(), size_t(M) * N);
                            for (size_t i = 0; i < vr.size(); ++i) {
                                const double d = std::fabs(double(vg[i]) - double(vr[i]));
                                num += d * d; den += double(vr[i]) * double(vr[i]);
                                max_abs = std::max(max_abs, d); max_ref = std::max(max_ref, std::fabs(double(vr[i])));
                            }
                        } else {
                            const auto vr = dl<uint16_t>(d_ref.view(), size_t(M) * N);
                            const auto vg = dl<uint16_t>(d_got.view(), size_t(M) * N);
                            for (size_t i = 0; i < vr.size(); ++i) {
                                const double fg = b2f(vg[i]), fr = b2f(vr[i]), d = std::fabs(fg - fr);
                                num += d * d; den += fr * fr;
                                max_abs = std::max(max_abs, d); max_ref = std::max(max_ref, std::fabs(fr));
                            }
                        }
                        const double rl2 = std::sqrt(num / std::max(den, 1e-30));
                        CHECK(rl2 <= 5e-4);
                        CHECK(max_abs <= std::max(0.05, 0.01 * max_ref));
                        std::printf("  ok   dense_wmma_bm128 %-6s M=%u r=%u %s max_abs=%.4g rel_l2=%.3e\n",
                                    cfgs[ci].tag, M, rot_out, f32 ? "F32 " : "BF16", max_abs, rl2);
                    }
                }
            }
        }
    }
}

void test_mhc_bm64_and_t1_multi_6j_property() {
    std::printf("[6j-3] mHC Class F (T=64, 71, 256 -> BM64) & T=1 260-row i8 (t1_multi) parity\n");
    hc_set_t1_vec16_override_for_test(0);
    Rng r(0x6A03ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();

    HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                 dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                 uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);

    // Part A: Class F (T = 64, 71, 256) vs FP64 reference.
    HipBlasLtContext& blt = gpu.dev->blaslt();
    for (const uint32_t T : {64u, 71u, 256u}) {
        const auto hF = rand_bf16(r, size_t(T) * N, 1.5);
        auto dhF = dup(hF);
        auto dxF = dalloc(size_t(T) * H * 2u), dinjF = dalloc(size_t(T) * HC * 4u), dxmF = dalloc(size_t(T) * H * 2u);
        auto dxF2 = dalloc(size_t(T) * H * 2u), dinjF2 = dalloc(size_t(T) * HC * 4u);
        auto wsF = dalloc(hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read_f(*gpu.st, blt, hw, dhF.view(), dxF.view(), dinjF.view(), wsF.view(), T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, blt, hw, dhF.view(), dxmF.view(), wsF.view(), T));
        CHECK_OK(launch_hc_read_f(*gpu.st, blt, hw, dhF.view(), dxF2.view(), dinjF2.view(), wsF.view(), T));
        sync();
        const auto xF = dl<uint16_t>(dxF.view(), size_t(T) * H), xmF = dl<uint16_t>(dxmF.view(), size_t(T) * H);
        const auto xF2 = dl<uint16_t>(dxF2.view(), size_t(T) * H);
        const auto injF = dl<float>(dinjF.view(), size_t(T) * HC), injF2 = dl<float>(dinjF2.view(), size_t(T) * HC);
        std::vector<double> xrF, injrF;
        hc_reference(T, H, HC, LR, hF, nwd, wdf, wuf, wif, xrF, injrF);
        double nx = 0.0, dx = 0.0, nm = 0.0, dm = 0.0, ni = 0.0, di = 0.0;
        for (size_t i = 0; i < size_t(T) * H; ++i) {
            const double rr = static_cast<double>(b2f(f2b(static_cast<float>(xrF[i]))));
            const double gx = static_cast<double>(b2f(xF[i])), gm = static_cast<double>(b2f(xmF[i]));
            nx += rr * rr; dx += (gx - rr) * (gx - rr);
            nm += rr * rr; dm += (gm - rr) * (gm - rr);
        }
        for (size_t i = 0; i < size_t(T) * HC; ++i) {
            ni += injrF[i] * injrF[i];
            di += (static_cast<double>(injF[i]) - injrF[i]) * (static_cast<double>(injF[i]) - injrF[i]);
        }
        const double rx = std::sqrt(dx / nx), rm = std::sqrt(dm / nm), ri = std::sqrt(di / ni);
        const double hc_tol = (T >= 256u) ? 1.5e-3 : 2e-4;
        CHECK(rx <= hc_tol && rm <= hc_tol && ri <= 1e-5);
        CHECK(std::memcmp(xF.data(), xF2.data(), size_t(T) * H * 2u) == 0);
        CHECK(std::memcmp(injF.data(), injF2.data(), size_t(T) * HC * 4u) == 0);
        std::printf("  ok   hc_class_f T=%-3u rel_l2: read_x=%.3e mixer_x=%.3e inj=%.3e\n", T, rx, rm, ri);
    }

    // Part B: T=1 Class X i8 (260 rows: LR + HC) vs CPU i8-dequantized & BF16 references + T=4 rows_exact.
    {
        auto quant_dequant_rows = [](const std::vector<float>& src, size_t rows, size_t cols) {
            std::vector<float> out(rows * cols, 0.0f);
            for (size_t row = 0; row < rows; ++row) {
                float amax = 0.0f;
                for (size_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[row * cols + c]));
                const float scale = amax / 127.0f;
                const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (size_t c = 0; c < cols; ++c) {
                    int q = static_cast<int>(std::nearbyint(src[row * cols + c] * inv));
                    q     = std::max(-127, std::min(127, q));
                    out[row * cols + c] = static_cast<float>(q) * scale;
                }
            }
            return out;
        };
        const auto wdf_q = quant_dequant_rows(wdf, LR, N);
        const auto wuf_q = quant_dequant_rows(wuf, N, LR);
        const auto h4    = rand_bf16(r, 4u * N, 1.5);
        auto dh4 = dup(h4), dx4 = dalloc(4u * H * 2u), dinj4 = dalloc(4u * HC * 4u), dxm4 = dalloc(4u * H * 2u);
        auto ws4 = dalloc(hc_workspace_bytes(4u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_read(*gpu.st, hw, dh4.view(), dx4.view(), dinj4.view(), ws4.view(), 4u));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh4.view(), dxm4.view(), ws4.view(), 4u));
        sync();
        const auto x4 = dl<uint16_t>(dx4.view(), 4u * H), xm4 = dl<uint16_t>(dxm4.view(), 4u * H);
        const auto inj4 = dl<float>(dinj4.view(), 4u * HC);

        std::vector<double> xr_q, injr_q, xr_b, injr_b;
        hc_reference(4u, H, HC, LR, h4, nwd, wdf_q, wuf_q, wif, xr_q, injr_q);
        hc_reference(4u, H, HC, LR, h4, nwd, wdf, wuf, wif, xr_b, injr_b);

        auto ws1 = dalloc(hc_workspace_bytes(1u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        for (uint32_t t = 0u; t < 4u; ++t) {
            std::vector<uint16_t> h1(h4.begin() + size_t(t) * N, h4.begin() + size_t(t + 1u) * N);
            auto dh1 = dup(h1), dx1 = dalloc(H * 2u), dinj1 = dalloc(HC * 4u), dxm1 = dalloc(H * 2u);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1u));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws1.view(), 1u));
            sync();
            const auto x1 = dl<uint16_t>(dx1.view(), H), xm1 = dl<uint16_t>(dxm1.view(), H);
            const auto inj1 = dl<float>(dinj1.view(), HC);
            check_bits(("hc_t1_6j x t=" + std::to_string(t)).c_str(), x1.data(), &x4[size_t(t) * H], H * 2u);
            check_bits(("hc_t1_6j inj t=" + std::to_string(t)).c_str(), inj1.data(), &inj4[size_t(t) * HC], HC * 4u);
            check_bits(("hc_t1_6j xm t=" + std::to_string(t)).c_str(), xm1.data(), &xm4[size_t(t) * H], H * 2u);
            std::vector<float> fx(H), fxm(H);
            for (size_t i = 0; i < H; ++i) { fx[i] = b2f(x1[i]); fxm[i] = b2f(xm1[i]); }
            const double rq  = rel_l2(fx.data(), &xr_q[size_t(t) * H], H);
            const double rmq = rel_l2(fxm.data(), &xr_q[size_t(t) * H], H);
            const double rbf = rel_l2(fx.data(), &xr_b[size_t(t) * H], H);
            const double ri  = rel_l2(inj1.data(), &injr_q[size_t(t) * HC], HC);
            CHECK(rq <= 2e-3 && rmq <= 2e-3 && rbf <= 1.5e-2 && ri <= 1e-5);
        }
    }
    hc_set_t1_vec16_override_for_test(-1);
}

void test_gdn_chunk_wmma3_6j_property() {
    std::printf("[6j-4] GDN chunk-64 prefill (T=64, 128, 195 + multi-seq) strict rel_l2 vs recurrent FP32\n");
    gdn_wmma_set_fast_prefill_override_for_test(0);
    Rng r(0x6A04ULL);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
    auto dstate = dalloc(10u * rec);
    const SlotStateView sv{dstate.view(), rec};
    {
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);
    }
    auto to_f = [](const std::vector<uint16_t>& h) {
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
        return f;
    };
    auto check_run = [&](const char* tag, const BatchDev& br, const BatchDev& bc, const GdnDev& dv, size_t T,
                         const std::vector<uint64_t>& r_rec, const std::vector<uint64_t>& r_chk) {
        auto o_rec = dalloc(T * nv * HD * 2u), o_chk = dalloc(T * nv * HD * 2u);
        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto ws = dalloc(wsb, false);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        const uint64_t qrow = nv * HD * 4u, brow = nv * 4u;
        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, br, d, dv, 0, T, sv, o_rec, 0));
        CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bc.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                            dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                            dv.g.view(0, T * brow), sv, o_chk.view(0, T * nv * HD * 2u), ws.view()));
        sync();
        const auto f_rec = to_f(dl<uint16_t>(o_rec.view(), T * nv * HD));
        const auto f_chk = to_f(dl<uint16_t>(o_chk.view(), T * nv * HD));
        const double ro  = rel_l2(f_chk.data(), f_rec.data(), f_rec.size());
        double rs = 0.0;
        for (size_t s = 0; s < r_rec.size(); ++s) {
            const auto sr = dl<float>(dstate.view(r_rec[s] * rec, rec), SZ);
            const auto sc = dl<float>(dstate.view(r_chk[s] * rec, rec), SZ);
            rs = std::max(rs, rel_l2(sc.data(), sr.data(), SZ));
        }
        std::printf("  ok   %-28s o_rel_l2=%.3e S_rel_l2=%.3e\n", tag, ro, rs);
        CHECK(ro <= 8e-4);
        CHECK(rs <= 8e-5);
    };

    for (const size_t T : {size_t(64), size_t(128), size_t(195)}) {
        for (const int in_rec : {-1, 0}) {
            const GdnIn in = gdn_gen(r, T, d);
            const GdnDev dv = gdn_upload(in);
            auto br = one_seq_batch(static_cast<int32_t>(T), in_rec, 1);
            auto bc = one_seq_batch(static_cast<int32_t>(T), in_rec, 2);
            const std::string tag = "gdn_wmma3 T=" + std::to_string(T) + (in_rec < 0 ? " zero" : " rand");
            check_run(tag.c_str(), br, bc, dv, T, {1u}, {2u});
        }
    }

    // Multi-sequence batch covering {64, 128, 195} simultaneously with mixed initial states.
    {
        const std::vector<int32_t> cu = {0, 64, 192, 387};
        const size_t T = 387;
        const GdnIn in = gdn_gen(r, T, d);
        const GdnDev dv = gdn_upload(in);
        const std::vector<int32_t> sin = {-1, 0, -1};
        auto make = [&](int32_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < 3; ++s) so[static_cast<size_t>(cu[s + 1] - 1)] = rec0 + static_cast<int32_t>(s);
            return make_batch(cu, sin, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto br = make(1), bc = make(4);
        check_run("gdn_wmma3 multiseq {64,128,195}", br, bc, dv, T, {1u, 2u, 3u}, {4u, 5u, 6u});
    }
    gdn_wmma_set_fast_prefill_override_for_test(-1);
}

void test_fitq_plain8_rot128_sp_6j_property() {
    std::printf("[6j-5] Plain8 rot_out=128 singlepass 0-bit-diff vs Split-K/SIMT (M=1..4, strides, K=512..4096)\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6A05ULL);
    void* st    = gpu.st->native_handle();
    auto  d_scr = dalloc(fk::kFitqDenseSplitkScratchBytes);

    struct SpCase { uint32_t N, K, stride_pad; };
    const SpCase cases[] = {
        {8192u, 2048u, 0u},  // SP vs Split-K (tight aligned)
        {8192u, 4096u, 16u}, // SP vs Split-K (aligned out_stride != N)
        {8192u, 2048u, 2u},  // SP vs Split-K (unaligned out_stride -> scalar store fallback)
        {8192u, 512u,  0u},  // SP vs generic k_fitq_dense_a8_simt (K < 1024 skips Split-K)
        {4096u, 2048u, 0u},  // nb < 64 stays on Split-K
    };
    for (const SpCase& cs : cases) {
        const uint32_t N = cs.N, K = cs.K, ld_out = N + cs.stride_pad;
        std::vector<uint8_t>  w(size_t(N) * K);
        std::vector<uint16_t> sr(N);
        std::vector<uint32_t> sin(K / 32u), os(N / 32u);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        for (auto& v : sin) v = rand_u32(r);
        for (auto& v : os) v = rand_u32(r);
        auto dw = dup(w), dsr = dup(sr), dsin = dup(sin), dos = dup(os);

        for (const uint32_t M : {1u, 2u, 3u, 4u}) {
            const auto x = rand_bf16(r, size_t(M) * K, 1.0);
            auto dx = dup(x), da = dalloc(size_t(M) * K), damax = dalloc(M * 4u), dsuma = dalloc(M * 4u);
            fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), dsin.dev_ptr(), da.dev_ptr(), damax.dev_ptr(),
                                            dsuma.dev_ptr(), M, K, K);
            for (const bool f32 : {false, true}) {
                const size_t ob = f32 ? 4u : 2u;
                auto d_ref = dalloc(size_t(M) * ld_out * ob), d_got = dalloc(size_t(M) * ld_out * ob),
                     d_got0 = dalloc(size_t(M) * ld_out * ob);
                fk::FitqDenseParams dp{};
                dp.M = M; dp.N = N; dp.K = K; dp.rot_in = K; dp.rot_out = 128u;
                dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = f32; dp.out_stride = cs.stride_pad ? ld_out : 0u;

                fk::fitq_set_p8_rot128_sp_override_for_test(0);
                fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                              dsr.dev_ptr(), dos.dev_ptr(), d_ref.dev_ptr(), dp, d_scr.dev_ptr());
                fk::fitq_set_p8_rot128_sp_override_for_test(1);
                fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                              dsr.dev_ptr(), dos.dev_ptr(), d_got.dev_ptr(), dp, d_scr.dev_ptr());
                fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                              dsr.dev_ptr(), dos.dev_ptr(), d_got0.dev_ptr(), dp, nullptr);
                sync();
                const auto vref  = dl<uint8_t>(d_ref.view(), size_t(M) * ld_out * ob);
                const auto vgot  = dl<uint8_t>(d_got.view(), size_t(M) * ld_out * ob);
                const auto vgot0 = dl<uint8_t>(d_got0.view(), size_t(M) * ld_out * ob);
                const std::string tag = "p8_rot128_sp N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                        " pad=" + std::to_string(cs.stride_pad) + " M=" + std::to_string(M) +
                                        (f32 ? " F32" : " BF16");
                check_bits(tag.c_str(), vgot.data(), vref.data(), size_t(M) * ld_out * ob);
                check_bits((tag + " null_scr").c_str(), vgot0.data(), vref.data(), size_t(M) * ld_out * ob);

                if (M == 4u && cs.stride_pad == 0u) {
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        auto d_r1 = dalloc(size_t(N) * ob);
                        fk::FitqDenseParams dp1 = dp;
                        dp1.M = 1u;
                        fk::launch_fitq_dense_a8_simt(
                            st, da.view(size_t(m) * K, K).dev_ptr, damax.view(m * 4u, 4u).dev_ptr,
                            dsuma.view(m * 4u, 4u).dev_ptr, dw.dev_ptr(), dsr.dev_ptr(), dos.dev_ptr(),
                            d_r1.dev_ptr(), dp1, d_scr.dev_ptr());
                        sync();
                        const auto vr1 = dl<uint8_t>(d_r1.view(), size_t(N) * ob);
                        check_bits((tag + " rows_exact r=" + std::to_string(m)).c_str(),
                                   &vgot[size_t(m) * N * ob], vr1.data(), size_t(N) * ob);
                    }
                }
            }
        }
    }
    fk::fitq_set_p8_rot128_sp_override_for_test(-1);
}

void test_fitq_signin_dedup_and_reuse_quant_6j_property() {
    std::printf("[6j-6] FITQ sign_in dedup (TP=1 & TP=2 Replicate/Rows/Cols) & reuse_quant 0-bit-diff\n");
    namespace fk = magneto::kernels;
    namespace fs = std::filesystem;
    Rng r(0x6A06ULL);

    constexpr uint32_t N = 256u, K = 256u, kRotIn = 128u;
    struct PartBuild { std::string name; std::vector<uint8_t> bytes; size_t offset = 0; };
    struct TensorBuild { std::string name, extra_json, sha256; std::vector<PartBuild> parts; };
    auto write_u32_le = [](std::vector<uint8_t>& out, uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    };
    auto write_u64_le = [](std::vector<uint8_t>& out, uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    };

    std::vector<uint32_t> sign_a(K / 32u), sign_b(K / 32u);
    for (auto& w : sign_a) w = rand_u32(r);
    for (auto& w : sign_b) w = rand_u32(r);
    auto u32_bytes = [](const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto u16_bytes = [](const std::vector<uint16_t>& v) {
        std::vector<uint8_t> b(v.size() * 2u);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };

    // Records must be ordered by tensor name, and each tensor's `parts` sorted by part name (`§3.3`).
    std::vector<TensorBuild> tbs;
    tbs.push_back({"sign_a", "\"block\":128,\"kind\":\"signs\",\"layer\":-1,\"n\":256,\"role\":\"signs\",\"shape\":[256]",
                   "", {{"bits", u32_bytes(sign_a)}}});
    tbs.push_back({"sign_b", "\"block\":128,\"kind\":\"signs\",\"layer\":-1,\"n\":256,\"role\":\"signs\",\"shape\":[256]",
                   "", {{"bits", u32_bytes(sign_b)}}});

    auto add_plain8 = [&](const std::string& nm, const std::string& sname) {
        std::vector<uint16_t> sr(N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint8_t> u8(size_t(N) * K);
        for (auto& b : u8) b = static_cast<uint8_t>(r.u64() >> 24);
        tbs.push_back({nm,
                       "\"kind\":\"plain8\",\"layer\":0,\"role\":\"linear\",\"rot_in\":128,"
                       "\"rot_out\":1,\"shape\":[256,256],\"sign_in\":\"" + sname + "\"",
                       "",
                       {{"s_row", u16_bytes(sr)}, {"u8", std::move(u8)}}});
    };
    add_plain8("w_col1", "sign_a");
    add_plain8("w_col2", "sign_a");
    add_plain8("w_other", "sign_b");
    add_plain8("w_rep", "sign_a");
    add_plain8("w_row1", "sign_a");

    // Packed T4 [256, 256] sharing `sign_a` with `rot_in=128, rot_out=128` (exact FP32 power-of-2 unit=0.0625).
    {
        const FitqCodeSpec* sp = fitq_code_spec(FitqCodeType::T4);
        std::vector<uint32_t> os(N / 32u), stw((N / 16u) * (K / 16u) * sp->W);
        std::vector<uint16_t> sr(N);
        for (auto& v : os) v = rand_u32(r);
        for (auto& v : stw) v = rand_u32(r);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        tbs.push_back({"w_row2",
                       "\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"t4\",\"effort\":\"1x\",\"kS\":16,"
                       "\"kind\":\"packed\",\"layer\":0,\"role\":\"linear\",\"rot_in\":128,"
                       "\"rot_out\":128,\"shape\":[256,256],\"sign_in\":\"sign_a\",\"unit\":0.0625",
                       "",
                       {{"out_signs", u32_bytes(os)}, {"s_row", u16_bytes(sr)}, {"streams", u32_bytes(stw)}}});
    }
    std::sort(tbs.begin(), tbs.end(), [](const TensorBuild& a, const TensorBuild& b) { return a.name < b.name; });

    std::vector<uint8_t> payload;
    for (auto& tb : tbs) {
        std::sort(tb.parts.begin(), tb.parts.end(), [](const PartBuild& a, const PartBuild& b) { return a.name < b.name; });
        std::vector<uint8_t> concat;
        for (auto& pt : tb.parts) {
            payload.resize((payload.size() + 63u) & ~size_t(63u), 0u);
            pt.offset = payload.size();
            payload.insert(payload.end(), pt.bytes.begin(), pt.bytes.end());
            concat.insert(concat.end(), pt.bytes.begin(), pt.bytes.end());
        }
        tb.sha256 = fitq_sha256_hex(concat.data(), concat.size());
    }
    std::ostringstream ts, rs;
    ts << "{"; rs << "{";
    for (size_t i = 0; i < tbs.size(); ++i) {
        if (i > 0) { ts << ","; rs << ","; }
        ts << "\"" << tbs[i].name << "\":\"" << tbs[i].sha256 << "\"";
        rs << "\"" << tbs[i].name << "\":{" << tbs[i].extra_json << ",\"parts\":{";
        for (size_t j = 0; j < tbs[i].parts.size(); ++j) {
            if (j > 0) rs << ",";
            rs << "\"" << tbs[i].parts[j].name << "\":[" << tbs[i].parts[j].offset << ","
               << tbs[i].parts[j].bytes.size() << "]";
        }
        rs << "}}";
    }
    ts << "}"; rs << "}";
    const std::string T = ts.str(), R = rs.str();
    const std::string w_in  = "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
    const std::string w_sha = fitq_sha256_hex(w_in.data(), w_in.size());
    auto make_hdr = [&](const std::string& sig) {
        return std::string("{\"format\":\"FITQ\",\"meta\":{\"activation_route\":\"a8\",\"names\":{") +
               "\"embedding\":\"w_rep\",\"experts\":\"mlp.experts\",\"head\":\"w_rep\",\"layers\":\"layers.\"}," +
               "\"partial\":null,\"signature\":\"" + sig + "\",\"snapshot\":\"1.0\",\"tensor_sha256\":" + T +
               ",\"weights_sha256\":\"" + w_sha + "\"},\"tensors\":" + R + ",\"version\":1}";
    };
    const std::string hdr0 = make_hdr(std::string(64, '0'));
    std::string       hdr  = make_hdr(fitq_sha256_hex(hdr0.data(), hdr0.size()));
    const size_t      padded = (16u + hdr.size() + 63u) & ~size_t(63u);
    const uint64_t    Hlen   = padded - 16u;
    hdr.resize(static_cast<size_t>(Hlen), ' ');

    const fs::path tmp_dir = fs::temp_directory_path() / ("q4_signin_dedup_" + std::to_string(::getpid()));
    fs::create_directories(tmp_dir);
    const fs::path fpath = tmp_dir / "dedup.fitq";
    {
        std::vector<uint8_t> bytes{'F', 'I', 'T', 'Q'};
        write_u32_le(bytes, 1u);
        write_u64_le(bytes, Hlen);
        bytes.insert(bytes.end(), hdr.begin(), hdr.end());
        bytes.insert(bytes.end(), payload.begin(), payload.end());
        std::ofstream ofs(fpath, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    auto build_plan = [](uint32_t tp) {
        Qwen4FitqLoadPlan p;
        p.tp = tp;
        p.entries = {
            {"w_rep", Qwen4FitqRole::Linear, FitqSplit::Replicate, {}},
            {"w_row1", Qwen4FitqRole::Linear, FitqSplit::Rows, {}},
            {"w_row2", Qwen4FitqRole::Linear, FitqSplit::Rows, {}},
            {"w_col1", Qwen4FitqRole::Linear, FitqSplit::Cols, {}},
            {"w_col2", Qwen4FitqRole::Linear, FitqSplit::Cols, {}},
            {"w_other", Qwen4FitqRole::Linear, FitqSplit::Rows, {}},
        };
        return p;
    };

    try {
        const FitqFile    file = FitqFile::open(fpath.string());
        const Qwen4Config cfg{};
        const uint64_t    sign_bytes = 4ULL * (K / 32u);

        // TP = 1: Replicate, Rows, and degenerated Cols sharing `sign_a` all alias identically; `sign_b` distinct.
        std::vector<Qwen4FitqDeviceWeights> w_tp1;
        {
            const Qwen4FitqLoadPlan p1 = build_plan(1u);
            Qwen4RankTarget rt1{gpu.dev.get(), &gpu.dev->compute_stream(), gpu.stage.view(0, 4ULL << 20)};
            CHECK_OK(load_qwen4_fitq_weights(cfg, file, p1, std::span<Qwen4RankTarget>(&rt1, 1u), &w_tp1));
            CHECK(w_tp1.size() == 1u);
            if (w_tp1.size() == 1u) {
                const auto* rep = w_tp1[0].linear("w_rep");
                const auto* r1  = w_tp1[0].linear("w_row1");
                const auto* r2  = w_tp1[0].linear("w_row2");
                const auto* c1  = w_tp1[0].linear("w_col1");
                const auto* c2  = w_tp1[0].linear("w_col2");
                const auto* oth = w_tp1[0].linear("w_other");
                CHECK(rep && r1 && r2 && c1 && c2 && oth);
                if (rep && r1 && r2 && c1 && c2 && oth) {
                    CHECK(rep->sign_in.dev_ptr != nullptr && rep->sign_in.size == sign_bytes);
                    CHECK(rep->sign_in.dev_ptr == r1->sign_in.dev_ptr && r1->sign_in.dev_ptr == r2->sign_in.dev_ptr);
                    CHECK(r1->sign_in.dev_ptr == c1->sign_in.dev_ptr && c1->sign_in.dev_ptr == c2->sign_in.dev_ptr);
                    CHECK(oth->sign_in.dev_ptr != nullptr && oth->sign_in.dev_ptr != rep->sign_in.dev_ptr);
                    CHECK(dl<uint32_t>(rep->sign_in, K / 32u) == sign_a);
                    CHECK(dl<uint32_t>(oth->sign_in, K / 32u) == sign_b);
                }
            }
        }

        // TP = 2: Replicate/Rows share full `sign_a` (32 B); Cols share rank's 16 B half slice; `sign_b` distinct.
        {
            const Qwen4FitqLoadPlan p2 = build_plan(2u);
            Qwen4RankTarget rts[2] = {
                {gpu.dev.get(), &gpu.dev->compute_stream(), gpu.stage.view(0, 4ULL << 20)},
                {gpu.dev.get(), &gpu.dev->transfer_stream(), gpu.stage.view(4ULL << 20, 4ULL << 20)},
            };
            std::vector<Qwen4FitqDeviceWeights> w_tp2;
            CHECK_OK(load_qwen4_fitq_weights(cfg, file, p2, std::span<Qwen4RankTarget>(rts, 2u), &w_tp2));
            CHECK(w_tp2.size() == 2u);
            if (w_tp2.size() == 2u) {
                for (uint32_t rk = 0u; rk < 2u; ++rk) {
                    const auto* rep = w_tp2[rk].linear("w_rep");
                    const auto* r1  = w_tp2[rk].linear("w_row1");
                    const auto* r2  = w_tp2[rk].linear("w_row2");
                    const auto* c1  = w_tp2[rk].linear("w_col1");
                    const auto* c2  = w_tp2[rk].linear("w_col2");
                    const auto* oth = w_tp2[rk].linear("w_other");
                    CHECK(rep && r1 && r2 && c1 && c2 && oth);
                    if (rep && r1 && r2 && c1 && c2 && oth) {
                        CHECK(rep->sign_in.dev_ptr == r1->sign_in.dev_ptr && r1->sign_in.dev_ptr == r2->sign_in.dev_ptr);
                        CHECK(rep->sign_in.size == sign_bytes);
                        CHECK(c1->sign_in.dev_ptr == c2->sign_in.dev_ptr && c1->sign_in.size == sign_bytes / 2u);
                        CHECK(c1->sign_in.dev_ptr != rep->sign_in.dev_ptr);
                        CHECK(oth->sign_in.dev_ptr != rep->sign_in.dev_ptr && oth->sign_in.dev_ptr != c1->sign_in.dev_ptr);
                        CHECK(dl<uint32_t>(rep->sign_in, K / 32u) == sign_a);
                        CHECK(dl<uint32_t>(oth->sign_in, K / 32u) == sign_b);
                        const uint32_t hw = (K / 32u) / 2u;
                        const std::vector<uint32_t> half_exp(sign_a.begin() + rk * hw, sign_a.begin() + (rk + 1u) * hw);
                        CHECK(dl<uint32_t>(c1->sign_in, hw) == half_exp);
                    }
                }
            }
        }

        // `reuse_quant` end-to-end parity: shared `sign_in.dev_ptr` across Plain8 (`w_row1`) + Packed T4 (`w_row2`),
        // verified against an independent `d_sign_dup != r1->sign_in.dev_ptr` quantization.
        if (w_tp1.size() == 1u) {
            const auto* r1 = w_tp1[0].linear("w_row1");
            const auto* r2 = w_tp1[0].linear("w_row2");
            CHECK(r1 != nullptr && r2 != nullptr);
            if (r1 != nullptr && r2 != nullptr) {
                constexpr uint32_t M = 4u;
                const auto x = rand_bf16(r, size_t(M) * K, 1.0);
                auto d_sign_dup = dup(sign_a);
                CHECK(d_sign_dup.dev_ptr() != r1->sign_in.dev_ptr);
                auto dx = dup(x), da1 = dalloc(size_t(M) * K), dam1 = dalloc(M * 4u), dsm1 = dalloc(M * 4u);
                auto da2 = dalloc(size_t(M) * K), dam2 = dalloc(M * 4u), dsm2 = dalloc(M * 4u);
                auto dy1 = dalloc(size_t(M) * N * 2u), dy2_reuse = dalloc(size_t(M) * N * 2u),
                     dy2_sep = dalloc(size_t(M) * N * 2u);
                void* st = gpu.st->native_handle();

                fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), r1->sign_in.dev_ptr, da1.dev_ptr(), dam1.dev_ptr(),
                                                dsm1.dev_ptr(), M, K, kRotIn);
                fk::FitqDenseParams dp1{};
                dp1.M = M; dp1.N = N; dp1.K = K; dp1.rot_in = r1->rot_in; dp1.rot_out = r1->rot_out;
                dp1.kind = r1->kind; dp1.code = r1->code; dp1.unit = r1->unit;
                fk::launch_fitq_dense_a8_simt(st, da1.dev_ptr(), dam1.dev_ptr(), dsm1.dev_ptr(), r1->payload.dev_ptr,
                                              r1->s_row.dev_ptr, r1->out_signs.dev_ptr, dy1.dev_ptr(), dp1, nullptr);
                fk::FitqDenseParams dp2{};
                dp2.M = M; dp2.N = N; dp2.K = K; dp2.rot_in = r2->rot_in; dp2.rot_out = r2->rot_out;
                dp2.kind = r2->kind; dp2.code = r2->code; dp2.unit = r2->unit;
                fk::launch_fitq_dense_a8_simt(st, da1.dev_ptr(), dam1.dev_ptr(), dsm1.dev_ptr(), r2->payload.dev_ptr,
                                              r2->s_row.dev_ptr, r2->out_signs.dev_ptr, dy2_reuse.dev_ptr(), dp2, nullptr);

                fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), d_sign_dup.dev_ptr(), da2.dev_ptr(), dam2.dev_ptr(),
                                                dsm2.dev_ptr(), M, K, kRotIn);
                fk::launch_fitq_dense_a8_simt(st, da2.dev_ptr(), dam2.dev_ptr(), dsm2.dev_ptr(), r2->payload.dev_ptr,
                                              r2->s_row.dev_ptr, r2->out_signs.dev_ptr, dy2_sep.dev_ptr(), dp2, nullptr);
                sync();
                check_bits("reuse_quant w_row2 output", dl<uint16_t>(dy2_reuse.view(), size_t(M) * N).data(),
                           dl<uint16_t>(dy2_sep.view(), size_t(M) * N).data(), size_t(M) * N * 2u);
            }
        }
    } catch (const std::exception& e) {
        ++g_checks;
        ++g_failures;
        std::fprintf(stderr, "FAIL [6j-6] exception: %s\n", e.what());
    }

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

void test_mhc_t1_vec16_and_wmma_hilo_6k_property() {
    std::printf("[6k-4] mHC T=1 uint4 vec16 (with & without inj, rel_l2 < 1e-6) & i8 WMMA hilo=0 vs 1 (T=16)\n");
    Rng r(0x6B04ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();

    HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                 dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                 uint32_t(H), uint32_t(HC), uint32_t(LR)};
    const auto nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);

    auto quant_dequant_rows = [](const std::vector<float>& src, size_t rows, size_t cols) {
        std::vector<float> out(rows * cols, 0.0f);
        for (size_t row = 0; row < rows; ++row) {
            float amax = 0.0f;
            for (size_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[row * cols + c]));
            const float scale = amax / 127.0f;
            const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                int q = static_cast<int>(std::nearbyint(src[row * cols + c] * inv));
                q     = std::max(-127, std::min(127, q));
                out[row * cols + c] = static_cast<float>(q) * scale;
            }
        }
        return out;
    };
    const auto wdf_q = quant_dequant_rows(wdf, LR, N);
    const auto wuf_q = quant_dequant_rows(wuf, N, LR);

    // Part A: T=1 MAGNETO_Q4_HC_T1_VEC16=1 vs VEC16=0 (with & without inj; hn, dws, inj, x) + T=4 rows_exact 0-bit-diff.
    {
        // [P14] Pin the legacy SIMT rows_exact path (i8 shadows are consumed by it, not by the WMMA twin).
        hc_set_wmma_exact_override_for_test(0);
        auto ws = dalloc(hc_workspace_bytes(1u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const uint64_t hn_bytes = q4_align256(uint64_t(N) * 4u);
        for (uint32_t sample = 0u; sample < 4u; ++sample) {
            const auto h1 = rand_bf16(r, N, 1.5);
            auto dh1 = dup(h1);
            auto dx_ref = dalloc(H * 2u), dinj_ref = dalloc(HC * 4u), dxm_ref = dalloc(H * 2u);
            auto dx_vec = dalloc(H * 2u), dinj_vec = dalloc(HC * 4u), dxm_vec = dalloc(H * 2u);

            // VEC16=0 reference (capture hn + dws from launch_hc_read and launch_hc_mixer).
            hc_set_t1_vec16_override_for_test(0);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx_ref.view(), dinj_ref.view(), ws.view(), 1u));
            sync();
            const auto hn_ref_r  = dl<float>(ws.view(0, N * 4u), N);
            const auto dws_ref_r = dl<float>(ws.view(hn_bytes, LR * 4u), LR);
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm_ref.view(), ws.view(), 1u));
            sync();
            const auto hn_ref_m  = dl<float>(ws.view(0, N * 4u), N);
            const auto dws_ref_m = dl<float>(ws.view(hn_bytes, LR * 4u), LR);

            // VEC16=1 (default) path (with inj & without inj).
            hc_set_t1_vec16_override_for_test(1);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx_vec.view(), dinj_vec.view(), ws.view(), 1u));
            sync();
            const auto hn_vec_r  = dl<float>(ws.view(0, N * 4u), N);
            const auto dws_vec_r = dl<float>(ws.view(hn_bytes, LR * 4u), LR);
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm_vec.view(), ws.view(), 1u));
            sync();
            const auto hn_vec_m  = dl<float>(ws.view(0, N * 4u), N);
            const auto dws_vec_m = dl<float>(ws.view(hn_bytes, LR * 4u), LR);

            const auto xr  = dl<uint16_t>(dx_ref.view(), H), xmr = dl<uint16_t>(dxm_ref.view(), H);
            const auto xv  = dl<uint16_t>(dx_vec.view(), H), xmv = dl<uint16_t>(dxm_vec.view(), H);
            const auto ir  = dl<float>(dinj_ref.view(), HC), iv  = dl<float>(dinj_vec.view(), HC);

            // Exact 0-bit-diff on hn; FP32 dws and inj strictly < 1e-6 vs VEC16=0 reference.
            check_bits(("hc_t1_vec16 hn read s=" + std::to_string(sample)).c_str(), hn_vec_r.data(), hn_ref_r.data(),
                       N * 4u);
            check_bits(("hc_t1_vec16 hn mixer s=" + std::to_string(sample)).c_str(), hn_vec_m.data(), hn_ref_m.data(),
                       N * 4u);
            const double rl2_dws_r = rel_l2(dws_vec_r.data(), dws_ref_r.data(), LR);
            const double rl2_dws_m = rel_l2(dws_vec_m.data(), dws_ref_m.data(), LR);
            CHECK(rl2_dws_r < 1e-6 && rl2_dws_m < 1e-6);

            std::vector<double> xr_q, injr_q;
            hc_reference(1u, H, HC, LR, h1, nwd, wdf_q, wuf_q, wif, xr_q, injr_q);

            std::vector<float> fxr(H), fxv(H), fxmr(H), fxmv(H);
            int max_ulp_x = 0, max_ulp_xm = 0;
            for (size_t i = 0; i < H; ++i) {
                fxr[i]  = b2f(xr[i]);
                fxv[i]  = b2f(xv[i]);
                fxmr[i] = b2f(xmr[i]);
                fxmv[i] = b2f(xmv[i]);
                max_ulp_x  = std::max(max_ulp_x, ulp_dist(xv[i], xr[i]));
                max_ulp_xm = std::max(max_ulp_xm, ulp_dist(xmv[i], xmr[i]));
            }
            const double rl2_x_ref   = rel_l2(fxv.data(), fxr.data(), H);
            const double rl2_xm_ref  = rel_l2(fxmv.data(), fxmr.data(), H);
            const double rl2_inj_ref = rel_l2(iv.data(), ir.data(), HC);
            const double rl2_inj_fp  = rel_l2(iv.data(), injr_q.data(), HC);
            const double rl2_x_fp    = rel_l2(fxv.data(), xr_q.data(), H);
            const double rl2_xm_fp   = rel_l2(fxmv.data(), xr_q.data(), H);
            CHECK(rl2_inj_ref < 1e-6 && rl2_inj_fp < 1e-6);
            CHECK(max_ulp_x <= 1 && max_ulp_xm <= 1);
            CHECK(rl2_x_ref <= 5e-4 && rl2_xm_ref <= 5e-4);
            CHECK(rl2_x_fp <= 2e-3 && rl2_xm_fp <= 2e-3);
            std::printf("  ok   hc_t1_vec16 s=%u rl2(vs vec16=0): dws=%.2e/%.2e inj=%.2e x=%.2e(ulp=%d)/%.2e(ulp=%d)\n",
                        sample, rl2_dws_r, rl2_dws_m, rl2_inj_ref, rl2_x_ref, max_ulp_x, rl2_xm_ref, max_ulp_xm);
        }

        // rows_exact under VEC16=1: T=1 == T=4 row t (0-bit-diff on hn, dws, inj, read_x, mixer_x).
        const uint32_t T4 = 4u;
        const auto h4 = rand_bf16(r, size_t(T4) * N, 1.5);
        auto dh4 = dup(h4), dx4 = dalloc(size_t(T4) * H * 2u), dinj4 = dalloc(size_t(T4) * HC * 4u),
             dxm4 = dalloc(size_t(T4) * H * 2u);
        auto ws4 = dalloc(hc_workspace_bytes(T4, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const uint64_t hn4_bytes = q4_align256(uint64_t(T4) * N * 4u);
        hc_set_t1_vec16_override_for_test(1);
        CHECK_OK(launch_hc_read(*gpu.st, hw, dh4.view(), dx4.view(), dinj4.view(), ws4.view(), T4));
        sync();
        const auto dws4_r = dl<float>(ws4.view(hn4_bytes, size_t(T4) * LR * 4u), size_t(T4) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh4.view(), dxm4.view(), ws4.view(), T4));
        sync();
        const auto x4   = dl<uint16_t>(dx4.view(), size_t(T4) * H);
        const auto xm4  = dl<uint16_t>(dxm4.view(), size_t(T4) * H);
        const auto inj4 = dl<float>(dinj4.view(), size_t(T4) * HC);
        for (uint32_t t = 0u; t < T4; ++t) {
            auto dh1 = dup(std::vector<uint16_t>(h4.begin() + size_t(t) * N, h4.begin() + size_t(t + 1u) * N));
            auto dx1 = dalloc(H * 2u), dinj1 = dalloc(HC * 4u), dxm1 = dalloc(H * 2u);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws.view(), 1u));
            sync();
            const auto dws1_r = dl<float>(ws.view(hn_bytes, LR * 4u), LR);
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws.view(), 1u));
            sync();
            check_bits(("hc_t1_vec16 rows_exact dws t=" + std::to_string(t)).c_str(), dws1_r.data(),
                       &dws4_r[size_t(t) * LR], LR * 4u);
            check_bits(("hc_t1_vec16 rows_exact inj t=" + std::to_string(t)).c_str(),
                       dl<float>(dinj1.view(), HC).data(), &inj4[size_t(t) * HC], HC * 4u);
            check_bits(("hc_t1_vec16 rows_exact x t=" + std::to_string(t)).c_str(),
                       dl<uint16_t>(dx1.view(), H).data(), &x4[size_t(t) * H], H * 2u);
            check_bits(("hc_t1_vec16 rows_exact xm t=" + std::to_string(t)).c_str(),
                       dl<uint16_t>(dxm1.view(), H).data(), &xm4[size_t(t) * H], H * 2u);
        }
        hc_set_t1_vec16_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(-1);
    }

    // Part B: MAGNETO_Q4_HC_I8_WMMA_HILO=0 vs =1 at T=16 vs Class X reference.
    {
        const uint32_t T = 16u;
        const auto hT = rand_bf16(r, size_t(T) * N, 1.5);
        auto dhT = dup(hT);
        auto ws_x = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        auto ws_f = dalloc(hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        auto dx_x = dalloc(size_t(T) * H * 2u), dinj_x = dalloc(size_t(T) * HC * 4u), dxm_x = dalloc(size_t(T) * H * 2u);
        auto dx_h1 = dalloc(size_t(T) * H * 2u), dinj_h1 = dalloc(size_t(T) * HC * 4u), dxm_h1 = dalloc(size_t(T) * H * 2u);
        auto dx_h0 = dalloc(size_t(T) * H * 2u), dinj_h0 = dalloc(size_t(T) * HC * 4u), dxm_h0 = dalloc(size_t(T) * H * 2u);

        HipBlasLtContext& bl = gpu.dev->blaslt();
        CHECK_OK(launch_hc_read(*gpu.st, hw, dhT.view(), dx_x.view(), dinj_x.view(), ws_x.view(), T));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhT.view(), dxm_x.view(), ws_x.view(), T));

        hc_set_i8_wmma_hilo_override_for_test(1);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhT.view(), dx_h1.view(), dinj_h1.view(), ws_f.view(), T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhT.view(), dxm_h1.view(), ws_f.view(), T));

        hc_set_i8_wmma_hilo_override_for_test(0);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhT.view(), dx_h0.view(), dinj_h0.view(), ws_f.view(), T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhT.view(), dxm_h0.view(), ws_f.view(), T));
        sync();
        hc_set_i8_wmma_hilo_override_for_test(-1);

        const auto xx  = dl<uint16_t>(dx_x.view(), size_t(T) * H),  xmx = dl<uint16_t>(dxm_x.view(), size_t(T) * H);
        const auto xh1 = dl<uint16_t>(dx_h1.view(), size_t(T) * H), xmh1 = dl<uint16_t>(dxm_h1.view(), size_t(T) * H);
        const auto xh0 = dl<uint16_t>(dx_h0.view(), size_t(T) * H), xmh0 = dl<uint16_t>(dxm_h0.view(), size_t(T) * H);
        const auto ix  = dl<float>(dinj_x.view(), size_t(T) * HC);
        const auto ih1 = dl<float>(dinj_h1.view(), size_t(T) * HC);
        const auto ih0 = dl<float>(dinj_h0.view(), size_t(T) * HC);

        auto rel_bf = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = static_cast<double>(b2f(a[i])) - static_cast<double>(b2f(b[i]));
                const double r = static_cast<double>(b2f(b[i]));
                num += d * d;
                den += r * r;
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };
        const double r1_x  = rel_bf(xh1, xx),  r1_xm = rel_bf(xmh1, xmx);
        const double r0_x  = rel_bf(xh0, xx),  r0_xm = rel_bf(xmh0, xmx);
        const double r1_i  = rel_l2(ih1.data(), ix.data(), ix.size());
        const double r0_i  = rel_l2(ih0.data(), ix.data(), ix.size());
        CHECK(r1_x <= 2e-3 && r1_xm <= 2e-3 && r1_i <= 1e-4);
        CHECK(r0_x <= 1e-2 && r0_xm <= 1e-2 && r0_i <= 1e-4);
        CHECK(std::memcmp(xh0.data(), xh1.data(), size_t(T) * H * 2u) != 0);
        std::printf("  ok   hc_i8_wmma T=16 hilo=1 rl2(%.3e/%.3e) vs hilo=0 rl2(%.3e/%.3e)\n", r1_x, r1_xm, r0_x, r0_xm);
    }
}

void test_moe_shared_t1_opt_6k_property() {
    std::printf("[6k-5] MoE shared expert T=1 opt (I in {256, 512}, BF16 & F32, 0-bit-diff vs T=1 ref)\n");
    Rng r(0x6B05ULL);
    const size_t H = kQ4Hidden;
    const auto gi = rand_bf16(r, H, 0.05);
    auto dgi = dup(gi);
    const auto gid = dec(gi);

    for (const size_t I : {size_t(256), size_t(512)}) {
        const auto gw = rand_bf16(r, I * H, 0.05), uw = rand_bf16(r, I * H, 0.05), dw = rand_bf16(r, H * I, 0.1);
        auto dgw = dup(gw), duw = dup(uw), ddw = dup(dw);
        MoeSharedExpert sh{};
        sh.gate_w   = dgw.view();
        sh.up_w     = duw.view();
        sh.down_w   = ddw.view();
        sh.gate_inp = dgi.view();
        sh.hidden   = static_cast<uint32_t>(H);
        sh.inter    = static_cast<uint32_t>(I);

        const auto gwd = dec(gw), uwd = dec(uw), dwd = dec(dw);
        const auto x   = rand_bf16(r, H, 1.0);
        std::vector<float> routed(H);
        for (auto& v : routed) v = static_cast<float>(r.gauss() * 0.5);
        auto dx = dup(x), drt = dup(routed);

        // Independent FP64 CPU reference for T=1.
        std::vector<double> mid(I), shared_ref(H);
        double gate = 0.0;
        for (size_t c = 0; c < H; ++c) gate += gid[c] * static_cast<double>(b2f(x[c]));
        gate = sigm(gate);
        for (size_t n = 0; n < I; ++n) {
            double g = 0.0, u = 0.0;
            for (size_t c = 0; c < H; ++c) {
                const double xv = static_cast<double>(b2f(x[c]));
                g += gwd[n * H + c] * xv;
                u += uwd[n * H + c] * xv;
            }
            mid[n] = rb(silu(g) * u);
        }
        for (size_t h = 0; h < H; ++h) {
            double acc = 0.0;
            for (size_t n = 0; n < I; ++n) acc += dwd[h * I + n] * mid[n];
            shared_ref[h] = gate * acc;
        }

        auto ws = dalloc(moe_shared_workspace_bytes(1u, static_cast<uint32_t>(I), static_cast<uint32_t>(H)));
        for (const bool with_routed : {false, true}) {
            const DeviceView rt_v = with_routed ? drt.view() : DeviceView{};
            // F32 output: T1_OPT=0 vs T1_OPT=1 (0-bit-diff) + FP64 check.
            {
                auto o_ref = dalloc(H * 4u), o_opt = dalloc(H * 4u);
                shared_set_t1_opt_override_for_test(0);
                CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, rt_v, o_ref.view(), Q4DType::F32, ws.view(), 1u));
                shared_set_t1_opt_override_for_test(1);
                CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, rt_v, o_opt.view(), Q4DType::F32, ws.view(), 1u));
                sync();
                const auto href = dl<float>(o_ref.view(), H), hopt = dl<float>(o_opt.view(), H);
                const std::string tag = "shared_t1_opt I=" + std::to_string(I) + " F32" +
                                        (with_routed ? " +routed" : " no_routed");
                check_bits(tag.c_str(), hopt.data(), href.data(), H * 4u);
                CHECK(rel_l2(hopt.data(), href.data(), H) < 1e-6);
                Acc af(tag.c_str());
                for (size_t c = 0; c < H; ++c) {
                    const double rval = (with_routed ? static_cast<double>(routed[c]) : 0.0) + shared_ref[c];
                    af.f32(hopt[c], rval, c, 1e-4, 2e-5);
                }
                af.finish();
            }
            // BF16 output: T1_OPT=0 vs T1_OPT=1 (0-bit-diff) + FP64 check.
            {
                auto o_ref = dalloc(H * 2u), o_opt = dalloc(H * 2u);
                shared_set_t1_opt_override_for_test(0);
                CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, rt_v, o_ref.view(), Q4DType::BF16, ws.view(), 1u));
                shared_set_t1_opt_override_for_test(1);
                CHECK_OK(launch_moe_shared_combine(*gpu.st, dx.view(), sh, rt_v, o_opt.view(), Q4DType::BF16, ws.view(), 1u));
                sync();
                const auto href = dl<uint16_t>(o_ref.view(), H), hopt = dl<uint16_t>(o_opt.view(), H);
                const std::string tag = "shared_t1_opt I=" + std::to_string(I) + " BF16" +
                                        (with_routed ? " +routed" : " no_routed");
                check_bits(tag.c_str(), hopt.data(), href.data(), H * 2u);
                Acc ab(tag.c_str());
                for (size_t c = 0; c < H; ++c) {
                    const double rval = (with_routed ? static_cast<double>(routed[c]) : 0.0) + shared_ref[c];
                    ab.bf(hopt[c], rval, c, 3e-3);
                }
                ab.finish();
            }
        }
        // rows_exact: T=1 (T1_OPT=1) == row t of T=4 launch (0-bit-diff).
        {
            const uint32_t T4 = 4u;
            const auto x4 = rand_bf16(r, T4 * H, 1.0);
            std::vector<float> rt4(T4 * H);
            for (auto& v : rt4) v = static_cast<float>(r.gauss());
            auto dx4 = dup(x4), drt4 = dup(rt4);
            auto ws4 = dalloc(moe_shared_workspace_bytes(T4, static_cast<uint32_t>(I), static_cast<uint32_t>(H)));
            auto o4  = dalloc(T4 * H * 4u);
            shared_set_t1_opt_override_for_test(1);
            CHECK_OK(launch_moe_shared_combine(*gpu.st, dx4.view(), sh, drt4.view(), o4.view(), Q4DType::F32, ws4.view(), T4));
            sync();
            const auto full = dl<float>(o4.view(), T4 * H);
            auto o1 = dalloc(H * 4u);
            for (const uint32_t t : {0u, 3u}) {
                CHECK_OK(launch_moe_shared_combine(*gpu.st, dx4.view(t * H * 2u, H * 2u), sh,
                                                   drt4.view(t * H * 4u, H * 4u), o1.view(), Q4DType::F32, ws.view(), 1u));
                sync();
                const auto h1 = dl<float>(o1.view(), H);
                const std::string tag = "shared_t1_opt rows_exact I=" + std::to_string(I) + " t=" + std::to_string(t);
                check_bits(tag.c_str(), h1.data(), &full[size_t(t) * H], H * 4u);
            }
        }
    }
    shared_set_t1_opt_override_for_test(-1);
}

void test_qsa_lazy_and_gdn_wmma_p_6k_property() {
    std::printf("[6k-1] QSA lazy refill(mask)+8/4-run union (T=64, cnt=128..160) & GDN WMMA_P prefill property\n");
    Rng r(0x6B01ULL);
    // Part A: QSA lazy refill(mask) + 8-key / 4-key contiguous run merge (cnt > 64 => multi-tile).
    {
        const GqaDims gd{};
        const size_t nq = gd.num_q_heads, HD = gd.head_dim;
        const uint32_t max_pages = 24u;
        const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
        const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
        KvDev kv = make_kv(2, max_pages, &kinit, &vinit);

        const std::vector<int32_t> cu = {0, 32, 64};
        const size_t T = 64;
        std::vector<int32_t> pos(T), slot(T), cnt(T, 0);
        std::vector<int32_t> sel(T * kSelStride, 0);
        for (size_t t = 0; t < T; ++t) {
            const bool s1 = (t >= 32);
            const int32_t loc = static_cast<int32_t>(s1 ? (t - 32) : t);
            const int32_t pcur = 3000 + loc;
            pos[t] = pcur;
            slot[t] = s1 ? 1 : 0;
            std::vector<int32_t> lst;
            if (t == 7 || t == 41) {
                // empty query
            } else if (t == 19) {
                lst = {0, 1, pcur};
            } else if ((t % 3) == 0) {
                // Aligned 8-key contiguous runs across 128..156 keys -> multiple kBQ=64 refill tiles + trailing keys.
                for (int32_t g = 0; g * 8 + 7 <= pcur && lst.size() + 12 < 160; g += 19) {
                    for (int32_t j = 0; j < 8; ++j) lst.push_back(g * 8 + j);
                }
                for (int32_t p = std::max(0, pcur - 2); p <= pcur && lst.size() < kSelStride; ++p) {
                    if (lst.empty() || lst.back() < p) lst.push_back(p);
                }
            } else if ((t % 3) == 1) {
                // Aligned 4-key runs + misaligned 5-key run + s_refill_mask != 0 and == 0 transitions.
                for (int32_t g = 0; g * 4 + 3 <= pcur && lst.size() + 10 < 156; g += 13) {
                    for (int32_t j = 0; j < 4; ++j) lst.push_back(g * 4 + j);
                }
                if (pcur >= 2905 && lst.size() + 5 < kSelStride) {
                    for (int32_t p = 2901; p <= 2905; ++p) lst.push_back(p); // misaligned start
                }
                if (lst.empty() || lst.back() < pcur) lst.push_back(pcur);
            } else {
                // Mixed 8-key runs + single sparse keys across pages.
                for (int32_t g = 0; g * 8 + 7 <= pcur && lst.size() + 10 < 148; g += 23) {
                    for (int32_t j = 0; j < 8; ++j) lst.push_back(g * 8 + j);
                    const int32_t sp = g * 8 + 11;
                    if (sp <= pcur) lst.push_back(sp);
                }
                if (pcur >= 2 && (lst.empty() || lst.back() < pcur - 1)) {
                    lst.push_back(pcur - 1);
                    lst.push_back(pcur);
                }
            }
            CHECK(lst.size() <= kSelStride);
            cnt[t] = static_cast<int32_t>(lst.size());
            std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<long>(t * kSelStride));
        }

        const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
        auto b = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
        auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
        auto dref = dalloc(T * nq * HD * 2u), dout = dalloc(T * nq * HD * 2u);
        auto dws = dalloc(gqa_attn_workspace_bytes(static_cast<uint32_t>(T), gd));
        CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                dcnt.view(), static_cast<uint32_t>(kSelStride), dref.view()));
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                            dcnt.view(), static_cast<uint32_t>(kSelStride), dout.view(),
                                            dws.view(), false));
        sync();
        check_close("qsa lazy refill T=64 cnt=128..160 vs ref",
                    dl<uint16_t>(dout.view(), T * nq * HD), dl<uint16_t>(dref.view(), T * nq * HD), 5e-3, -1);

        // Duplicate + -1 sentinel invariance across multi-tile lazy refill (cnt > 64 -> fallback + refill).
        std::vector<int32_t> sel_dirty(T * kSelStride, 0);
        std::vector<int32_t> cnt_dirty(T, 0);
        for (size_t t = 0; t < T; ++t) {
            if (cnt[t] == 0) {
                cnt_dirty[t] = 2;
                sel_dirty[t * kSelStride + 0] = -1;
                sel_dirty[t * kSelStride + 1] = -3;
                continue;
            }
            std::vector<int32_t> lst = {-1};
            for (int32_t i = 0; i < cnt[t]; ++i) {
                const int32_t v = sel[t * kSelStride + i];
                lst.push_back(v);
                if ((i % 19) == 0 && lst.size() + size_t(cnt[t] - i) + 2 < kSelStride) {
                    lst.push_back(v);
                    lst.push_back(-1);
                }
            }
            CHECK(lst.size() <= kSelStride);
            cnt_dirty[t] = static_cast<int32_t>(lst.size());
            std::copy(lst.begin(), lst.end(), sel_dirty.begin() + static_cast<long>(t * kSelStride));
        }
        auto dsel2 = dup(sel_dirty), dcnt2 = dup(cnt_dirty);
        auto dout2 = dalloc(T * nq * HD * 2u);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel2.view(),
                                            dcnt2.view(), static_cast<uint32_t>(kSelStride), dout2.view(),
                                            dws.view(), false));
        sync();
        check_bits("qsa lazy refill dirty == clean list",
                   dl<uint16_t>(dout2.view(), T * nq * HD).data(),
                   dl<uint16_t>(dout.view(), T * nq * HD).data(), T * nq * HD * 2u);
    }

    // Part B: GDN chunk-64 prefill (default exact FP32) vs recurrent FP32.
    {
        gdn_wmma_set_fast_prefill_override_for_test(0);
        const GdnDims d{};
        const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD;
        const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
        auto dstate = dalloc(6u * rec);
        const SlotStateView sv{dstate.view(), rec};
        {
            std::vector<float> init(SZ);
            for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
            upload_bytes(dstate.view(0, rec), init.data(), rec);
        }
        auto to_f = [](const std::vector<uint16_t>& h) {
            std::vector<float> f(h.size());
            for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
            return f;
        };
        for (const size_t T : {size_t(65), size_t(195)}) {
            for (const int in_rec : {-1, 0}) {
                const GdnIn in = gdn_gen(r, T, d);
                const GdnDev dv = gdn_upload(in);
                auto br = one_seq_batch(static_cast<int32_t>(T), in_rec, 1);
                auto bc = one_seq_batch(static_cast<int32_t>(T), in_rec, 2);
                auto o_rec = dalloc(T * nv * HD * 2u), o_chk = dalloc(T * nv * HD * 2u);
                const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
                auto ws = dalloc(wsb, false);
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
                const uint64_t qrow = nv * HD * 4u, brow = nv * 4u;
                CHECK_OK(gdn_run(&launch_gdn_recurrent_step, br, d, dv, 0, T, sv, o_rec, 0));
                CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bc.b, d, dv.q.view(0, T * qrow),
                                                    dv.k.view(0, T * qrow), dv.v.view(0, T * qrow),
                                                    dv.beta.view(0, T * brow), dv.g.view(0, T * brow), sv,
                                                    o_chk.view(0, T * nv * HD * 2u), ws.view()));
                sync();
                const auto f_rec = to_f(dl<uint16_t>(o_rec.view(), T * nv * HD));
                const auto f_chk = to_f(dl<uint16_t>(o_chk.view(), T * nv * HD));
                const double ro  = rel_l2(f_chk.data(), f_rec.data(), f_rec.size());
                const auto sr = dl<float>(dstate.view(1u * rec, rec), SZ);
                const auto sc = dl<float>(dstate.view(2u * rec, rec), SZ);
                const double rs = rel_l2(sc.data(), sr.data(), SZ);
                std::printf("  ok   gdn_wmma_p T=%-3zu %-4s o_rel_l2=%.3e S_rel_l2=%.3e\n",
                            T, in_rec < 0 ? "zero" : "rand", ro, rs);
                CHECK(ro <= 8e-4);
                CHECK(rs <= 8e-5);
            }
        }
        gdn_wmma_set_fast_prefill_override_for_test(-1);
    }
}

void test_fitq_p8_m1_and_packed_lds_6k_property() {
    std::printf("[6k-2] FITQ Plain8 M=1 2row, Packed M=1 LDS=8KB kU=2, and w13 I=512 split-K gu4 0-bit-diff\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6B02ULL);
    void* st    = gpu.st->native_handle();
    auto  d_scr = dalloc(fk::kFitqDenseSplitkScratchBytes);

    // Part A: Plain8 M=1 (N in {2048, 2176}, K=2048, rot_out in {1, 128}, BF16 & F32) == row 0 of M=2.
    for (const uint32_t N : {2048u, 2176u}) {
        const uint32_t K = 2048u;
        std::vector<uint8_t>  w(size_t(N) * K);
        std::vector<uint16_t> sr(N);
        std::vector<uint32_t> sin(K / 32u), os(N / 32u);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        for (auto& v : sin) v = rand_u32(r);
        for (auto& v : os) v = rand_u32(r);
        auto dw = dup(w), dsr = dup(sr), dsin = dup(sin), dos = dup(os);

        const auto x2 = rand_bf16(r, size_t(2u) * K, 1.0);
        auto dx2 = dup(x2), da2 = dalloc(size_t(2u) * K), dam2 = dalloc(8u), dsm2 = dalloc(8u);
        fk::launch_fitq_rotate_quant_a8(st, dx2.dev_ptr(), dsin.dev_ptr(), da2.dev_ptr(), dam2.dev_ptr(),
                                        dsm2.dev_ptr(), 2u, K, K);
        for (const uint32_t rot_out : {1u, 128u}) {
            for (const bool f32 : {false, true}) {
                const size_t ob = f32 ? 4u : 2u;
                auto dy2 = dalloc(size_t(2u) * N * ob), dy1 = dalloc(size_t(N) * ob);
                fk::FitqDenseParams dp{};
                dp.M = 2u; dp.N = N; dp.K = K; dp.rot_in = K; dp.rot_out = rot_out;
                dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = f32;
                fk::launch_fitq_dense_a8_simt(st, da2.dev_ptr(), dam2.dev_ptr(), dsm2.dev_ptr(), dw.dev_ptr(),
                                              dsr.dev_ptr(), rot_out > 1u ? dos.dev_ptr() : nullptr,
                                              dy2.dev_ptr(), dp, d_scr.dev_ptr());
                dp.M = 1u;
                fk::launch_fitq_dense_a8_simt(st, da2.dev_ptr(), dam2.dev_ptr(), dsm2.dev_ptr(), dw.dev_ptr(),
                                              dsr.dev_ptr(), rot_out > 1u ? dos.dev_ptr() : nullptr,
                                              dy1.dev_ptr(), dp, d_scr.dev_ptr());
                sync();
                const auto vref = dl<uint8_t>(dy2.view(), size_t(N) * ob);
                const auto vgot = dl<uint8_t>(dy1.view(), size_t(N) * ob);
                const std::string tag = "p8_m1_2row N=" + std::to_string(N) + " ro=" + std::to_string(rot_out) +
                                        (f32 ? " F32" : " BF16");
                check_bits(tag.c_str(), vgot.data(), vref.data(), size_t(N) * ob);
            }
        }
    }

    // Part B: Packed T4/T6 M=1, K=6144 (8 KiB LDS + kU=2) == M=1 generic (null scratch) & row 0 of M=2.
    {
        const uint32_t N = 2048u, K = 6144u, rot_in = 2048u, rot_out = 128u;
        std::vector<uint16_t> sr(N);
        std::vector<uint32_t> sin(K / 32u), os(N / 32u);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        for (auto& v : sin) v = rand_u32(r);
        for (auto& v : os) v = rand_u32(r);
        auto dsr = dup(sr), dsin = dup(sin), dos = dup(os);

        const auto x2 = rand_bf16(r, size_t(2u) * K, 1.0);
        auto dx2 = dup(x2), da2 = dalloc(size_t(2u) * K), dam2 = dalloc(8u), dsm2 = dalloc(8u);
        fk::launch_fitq_rotate_quant_a8(st, dx2.dev_ptr(), dsin.dev_ptr(), da2.dev_ptr(), dam2.dev_ptr(),
                                        dsm2.dev_ptr(), 2u, K, rot_in);
        for (const FitqCodeType ct : {FitqCodeType::T4, FitqCodeType::T6}) {
            const FitqCodeSpec* sp = fitq_code_spec(ct);
            std::vector<uint32_t> stw(size_t(N / 16u) * (K / 16u) * sp->W);
            for (auto& v : stw) v = rand_u32(r);
            auto d_stw = dup(stw);
            auto dy_lds = dalloc(size_t(N) * 2u), dy_null = dalloc(size_t(N) * 2u), dy_m2 = dalloc(size_t(2u) * N * 2u);
            fk::FitqDenseParams dp{};
            dp.M = 1u; dp.N = N; dp.K = K; dp.rot_in = rot_in; dp.rot_out = rot_out;
            dp.unit = (ct == FitqCodeType::T4) ? 0.1202f : 0.0368f;
            dp.kind = FitqStorageKind::Packed; dp.code = ct;
            fk::launch_fitq_dense_a8_simt(st, da2.dev_ptr(), dam2.dev_ptr(), dsm2.dev_ptr(), d_stw.dev_ptr(),
                                          dsr.dev_ptr(), dos.dev_ptr(), dy_lds.dev_ptr(), dp, d_scr.dev_ptr());
            fk::launch_fitq_dense_a8_simt(st, da2.dev_ptr(), dam2.dev_ptr(), dsm2.dev_ptr(), d_stw.dev_ptr(),
                                          dsr.dev_ptr(), dos.dev_ptr(), dy_null.dev_ptr(), dp, nullptr);
            dp.M = 2u;
            fk::launch_fitq_dense_a8_simt(st, da2.dev_ptr(), dam2.dev_ptr(), dsm2.dev_ptr(), d_stw.dev_ptr(),
                                          dsr.dev_ptr(), dos.dev_ptr(), dy_m2.dev_ptr(), dp, d_scr.dev_ptr());
            sync();
            const auto v_lds  = dl<uint16_t>(dy_lds.view(), N);
            const auto v_null = dl<uint16_t>(dy_null.view(), N);
            const auto v_m2   = dl<uint16_t>(dy_m2.view(), N);
            const std::string tag = std::string("packed_lds8k_") + (ct == FitqCodeType::T4 ? "t4" : "t6");
            check_bits((tag + " vs null_scr").c_str(), v_lds.data(), v_null.data(), size_t(N) * 2u);
            check_bits((tag + " rows_exact M=2").c_str(), v_lds.data(), v_m2.data(), size_t(N) * 2u);
        }
    }

    // Part C: MoE w13 I=512 (num_rows=1 -> p2_quant_rot256<2>, kSplits=8) + w2 I=512 (kSplits=3, topk=8) 0-bit-diff.
    {
        constexpr uint32_t E = 16u, topk = 8u, H = 2048u, I = 512u, rot_in = 2048u, rot_out = 128u, w2_rot_in = 512u;
        constexpr uint32_t T = 1u, P = T * topk;
        const FitqCodeType cts[2] = {FitqCodeType::T4, FitqCodeType::T6};
        const float units[2] = {0.1202f, 0.0368f};
        std::vector<uint32_t> slab13, slab2;
        std::vector<fk::FitqExpertDesc> d13(E), d2(E);
        uint32_t mask13 = 0u, mask2 = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t ci = e & 1u;
            const uint32_t c_code = static_cast<uint32_t>(cts[ci]);
            while (slab13.size() % 16u != 0u) slab13.push_back(0u);
            while (slab2.size() % 16u != 0u) slab2.push_back(0u);
            d13[e] = {slab13.size(), units[ci], c_code};
            d2[e]  = {slab2.size(), units[ci ^ 1u], static_cast<uint32_t>(cts[ci ^ 1u])};
            mask13 |= 1u << c_code;
            mask2  |= 1u << static_cast<uint32_t>(cts[ci ^ 1u]);
            for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[ci])->W; ++i)
                slab13.push_back(rand_u32(r));
            for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[ci ^ 1u])->W; ++i)
                slab2.push_back(rand_u32(r));
        }
        std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
        for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
            os2(size_t(E) * (H / 32u));
        for (auto& w : sin13) w = rand_u32(r);
        for (auto& w : os13) w = rand_u32(r);
        for (auto& w : sin2) w = rand_u32(r);
        for (auto& w : os2) w = rand_u32(r);
        auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
             d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);

        const auto x = rand_bf16(r, H, 1.0);
        const std::vector<int32_t> eids = {0, 2, 4, 6, 9, 11, 13, 15};
        const std::vector<float> ewts = {0.20f, 0.16f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.08f};
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(H), d_amax = dalloc(4u), d_suma = dalloc(4u);
        auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
             d_midsum = dalloc(P * 4u);
        auto d_mid8_sk = dalloc(size_t(P) * I), d_midmax_sk = dalloc(P * 4u), d_midsum_sk = dalloc(P * 4u);
        auto d_ws = dalloc(size_t(16u) * P * H * 4u), d_ws1 = dalloc(size_t(16u) * P * H * 4u);
        auto d_out = dalloc(size_t(H) * 2u), d_out_sk = dalloc(size_t(H) * 2u);

        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
        const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
        const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());
        fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_eids.dev_ptr(),
                                            d_ewts.dev_ptr(), d_s13.dev_ptr(), p13, mask13, d_sr13.dev_ptr(),
                                            d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                            d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), mp, nullptr);
        fk::launch_fitq_moe_w2_het_a8_simt_combine(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                   d_eids.dev_ptr(), d_s2.dev_ptr(), p2, mask2, d_sr2.dev_ptr(),
                                                   d_os2.dev_ptr(), d_ws.dev_ptr(), d_out.dev_ptr(), mp, false);
        fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_eids.dev_ptr(),
                                            d_ewts.dev_ptr(), d_s13.dev_ptr(), p13, mask13, d_sr13.dev_ptr(),
                                            d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mid.dev_ptr(),
                                            d_mid8_sk.dev_ptr(), d_midmax_sk.dev_ptr(), d_midsum_sk.dev_ptr(), mp,
                                            d_ws1.dev_ptr());
        fk::launch_fitq_moe_w2_het_a8_simt_combine(st, d_mid8_sk.dev_ptr(), d_midmax_sk.dev_ptr(), d_midsum_sk.dev_ptr(),
                                                   d_eids.dev_ptr(), d_s2.dev_ptr(), p2, mask2, d_sr2.dev_ptr(),
                                                   d_os2.dev_ptr(), d_ws.dev_ptr(), d_out_sk.dev_ptr(), mp, false);
        sync();
        check_bits("w13 I=512 T=1 mid_a8", dl<int8_t>(d_mid8_sk.view(), size_t(P) * I).data(),
                   dl<int8_t>(d_mid8.view(), size_t(P) * I).data(), size_t(P) * I);
        check_bits("w13 I=512 T=1 mid_amax", dl<float>(d_midmax_sk.view(), P).data(),
                   dl<float>(d_midmax.view(), P).data(), P * 4u);
        check_bits("w13 I=512 T=1 mid_suma", dl<int32_t>(d_midsum_sk.view(), P).data(),
                   dl<int32_t>(d_midsum.view(), P).data(), P * 4u);
        check_bits("w2 I=512 T=1 splitk_out", dl<uint16_t>(d_out_sk.view(), H).data(),
                   dl<uint16_t>(d_out.view(), H).data(), size_t(H) * 2u);
    }
}

void test_fitq_moe_bm64_occ3_and_split_simt_6k_property() {
    std::printf("[6k-3] FITQ MoE split-SIMT bm16 (T=16, rows=1..16) & bm64_tiled<3> (T=1024) vs SIMT oracle\n");
    namespace fk = magneto::kernels;
    Rng   r(0x6B03ULL);
    void* st = gpu.st->native_handle();

    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                 FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};

    auto run_case = [&](const char* tag, uint32_t E, uint32_t H, uint32_t I, uint32_t T,
                        const std::vector<int32_t>& eids) {
        constexpr uint32_t topk = 8u;
        const uint32_t rot_in = H, rot_out = 128u, w2_rot_in = I, P = T * topk;
        std::vector<uint32_t> slab13, slab2;
        std::vector<fk::FitqExpertDesc> d13(E), d2(E);
        uint32_t mask13 = 0u, mask2 = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c13 = (e * 5u + 2u) % 7u, c2 = (e * 3u + 4u) % 7u;
            while (slab13.size() % 16u != 0u) slab13.push_back(0u);
            while (slab2.size() % 16u != 0u) slab2.push_back(0u);
            d13[e] = {slab13.size(), units[c13], c13};
            d2[e]  = {slab2.size(), units[c2], c2};
            mask13 |= 1u << c13;
            mask2  |= 1u << c2;
            for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W; ++i)
                slab13.push_back(rand_u32(r));
            for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
                slab2.push_back(rand_u32(r));
        }
        std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
        for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
            os2(size_t(E) * (H / 32u));
        for (auto& w : sin13) w = rand_u32(r);
        for (auto& w : os13) w = rand_u32(r);
        for (auto& w : sin2) w = rand_u32(r);
        for (auto& w : os2) w = rand_u32(r);
        auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
             d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);

        const auto x = rand_bf16(r, size_t(T) * H, 1.0);
        std::vector<float> ewts(P);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) ewts[t * topk + k] = 0.125f + 0.01f * float(k);
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
        auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
        auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
             d_midsum = dalloc(P * 4u);
        auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
        auto d_got_y = dalloc(size_t(P) * H * 2u), d_got = dalloc(size_t(T) * H * 2u), d_ref = dalloc(size_t(T) * H * 2u);

        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, E, topk);
        fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                      d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                      d_wts.dev_ptr(), P, topk, H);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
        const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
        const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                                  d_wts.dev_ptr(), d_off.dev_ptr(), d_s13.dev_ptr(), p13,
                                                  d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in,
                                                  d_tile.dev_ptr(), d_mid.dev_ptr(), d_mid8.dev_ptr(),
                                                  d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                 d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(),
                                                 d_os2.dev_ptr(), d_tile.dev_ptr(), d_got_y.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_got_y.dev_ptr(), d_pos.dev_ptr(), d_got.dev_ptr(), T, topk, H, false);

        constexpr uint32_t kC = 16u;
        auto d_mids = dalloc(size_t(kC) * topk * I * 2u), d_mid8s = dalloc(size_t(kC) * topk * I),
             d_midmaxs = dalloc(kC * topk * 4u), d_midsums = dalloc(kC * topk * 4u),
             d_ypairs = dalloc(size_t(kC) * topk * H * 2u);
        for (uint32_t t0 = 0u; t0 < T; t0 += kC) {
            const uint32_t mc = std::min(kC, T - t0);
            fk::FitqMoeParams mp_s = mp;
            mp_s.num_rows = mc;
            fk::launch_fitq_moe_w13_het_a8_simt(
                st, d_a.view(size_t(t0) * H, size_t(mc) * H).dev_ptr, d_amax.view(t0 * 4u, mc * 4u).dev_ptr,
                d_suma.view(t0 * 4u, mc * 4u).dev_ptr, d_eids.view(size_t(t0) * topk * 4u, size_t(mc) * topk * 4u).dev_ptr,
                d_ewts.view(size_t(t0) * topk * 4u, size_t(mc) * topk * 4u).dev_ptr, d_s13.dev_ptr(), p13, mask13,
                d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mids.dev_ptr(),
                d_mid8s.dev_ptr(), d_midmaxs.dev_ptr(), d_midsums.dev_ptr(), mp_s, nullptr);
            fk::launch_fitq_moe_w2_het_a8_simt(
                st, d_mid8s.dev_ptr(), d_midmaxs.dev_ptr(), d_midsums.dev_ptr(),
                d_eids.view(size_t(t0) * topk * 4u, size_t(mc) * topk * 4u).dev_ptr, d_s2.dev_ptr(), p2, mask2,
                d_sr2.dev_ptr(), d_os2.dev_ptr(), d_ypairs.dev_ptr(), mp_s);
            fk::launch_fitq_moe_combine_bf16(st, d_ypairs.dev_ptr(),
                                             d_ref.view(size_t(t0) * H * 2u, size_t(mc) * H * 2u).dev_ptr,
                                             mc, topk, H);
        }
        sync();
        const auto got = dl<uint16_t>(d_got.view(), size_t(T) * H);
        const auto ref = dl<uint16_t>(d_ref.view(), size_t(T) * H);
        double num = 0.0, den = 0.0, max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double fg = b2f(got[i]), fr = b2f(ref[i]), df = std::fabs(fg - fr);
            num += df * df;
            den += fr * fr;
            max_abs = std::max(max_abs, df);
            max_ref = std::max(max_ref, std::fabs(fr));
        }
        const double rl2 = std::sqrt(num / std::max(den, 1e-30));
        std::printf("  ok   %-32s max_abs=%.4g (max_ref=%.4g) rel_l2=%.3e\n", tag, max_abs, max_ref, rl2);
        CHECK(rl2 <= 2e-3);
        CHECK(max_abs <= std::max(0.05, 0.03 * max_ref));
    };

    // Case 1: T=16 exercising split-SIMT (rows=1,2,3,4) and WMMA complement (rows=8,16) in one launch.
    {
        constexpr uint32_t E = 36u, T = 16u, topk = 8u;
        std::vector<int32_t> eids(T * topk);
        for (uint32_t t = 0u; t < T; ++t) {
            eids[t * topk + 0u] = 0;                       // 16 rows -> WMMA
            eids[t * topk + 1u] = int32_t(1u + (t / 8u));  // 8 rows each -> WMMA
            eids[t * topk + 2u] = int32_t(3u + (t / 4u));  // 4 rows each -> SIMT kRows=4
            eids[t * topk + 3u] = int32_t(7u + (t / 3u));  // 3/3/3/3/3/1 rows -> SIMT kRows=4/1
            eids[t * topk + 4u] = int32_t(13u + (t / 2u)); // 2 rows each -> SIMT kRows=2
            eids[t * topk + 5u] = int32_t(21u + (t / 8u)); // 8 rows each -> WMMA
            eids[t * topk + 6u] = int32_t(23u + (t / 6u)); // 6/6/4 rows -> WMMA + SIMT kRows=4
            eids[t * topk + 7u] = int32_t(26u + (t % 9u)); // 2/1 rows -> SIMT kRows=2/1
        }
        run_case("split_simt_bm16 T=16 I=512", E, 512u, 512u, T, eids);
    }

    // Case 2: T=1024 exercising bm64_tiled<3> with ragged expert counts.
    {
        constexpr uint32_t E = 18u, T = 1024u, topk = 8u;
        std::vector<int32_t> eids(T * topk);
        for (uint32_t t = 0u; t < T; ++t) {
            eids[t * topk + 0u] = (t < 1u)   ? 13 : 0;
            eids[t * topk + 1u] = (t < 17u)  ? 12 : 1;
            eids[t * topk + 2u] = (t < 63u)  ? 11 : 2;
            eids[t * topk + 3u] = (t < 65u)  ? 10 : 3;
            eids[t * topk + 4u] = (t < 127u) ? 9  : 4;
            eids[t * topk + 5u] = (t < 200u) ? 8  : 5;
            eids[t * topk + 6u] = (t < 301u) ? 6  : 14;
            eids[t * topk + 7u] = (t < 445u) ? 7  : 15;
        }
        run_case("bm64_occ3 T=1024 I=512", E, 512u, 512u, T, eids);
    }
}

void test_fitq_hs_top16_and_2bit_7a_property() {
    std::printf("[7a-1] FITQ HeadScreen 4-bit WMMA Top-16 rescore & 2-bit M=1 exact argmax\n");
    namespace fk = magneto::kernels;
    Rng   r(0x7A01ULL);
    void* st = gpu.st->native_handle();

    // Part A: Top-16 WMMA + exact top-64 Plain8 rescore vs full exact Plain8 GEMV (M in {1, 7, 15, 16}, non-pow2 V).
    {
        constexpr uint32_t K = 2048u, M_max = 16u;
        for (const uint32_t V : {2051u, 12349u}) {
            std::vector<uint8_t>  p8(size_t(V) * K);
            std::vector<uint16_t> sr(V);
            for (size_t i = 0; i < p8.size(); ++i) p8[i] = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
            for (uint32_t i = 0; i < V; ++i) sr[i] = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
            const auto x = rand_bf16(r, size_t(M_max) * K, 1.0);
            auto d_p8 = dup(p8), d_sr = dup(sr), d_x = dup(x);

            const auto tsz = fk::fitq_plain8_hs_table_sizes(V, K);
            auto d_q4 = dalloc(tsz.q4_bytes), d_gs = dalloc(tsz.gscale_bytes), d_beta = dalloc(tsz.beta_bytes);
            auto d_ws = dalloc(fk::fitq_plain8_hs_workspace_bytes(M_max, V));
            fk::launch_fitq_plain8_hs_build(st, d_p8.dev_ptr(), d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(),
                                            d_beta.dev_ptr(), V, K);

            auto d_a = dalloc(size_t(M_max) * K), d_amax = dalloc(M_max * 4u), d_suma = dalloc(M_max * 4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), nullptr, d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), M_max, K, 1u);

            auto d_logits = dalloc(size_t(M_max) * V * 4u);
            auto d_sk     = dalloc(fk::kFitqDenseSplitkScratchBytes);
            fk::FitqDenseParams dp{};
            dp.M = M_max; dp.N = V; dp.K = K; dp.rot_in = 1u; dp.rot_out = 1u;
            dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = true;
            fk::launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                          d_sr.dev_ptr(), nullptr, d_logits.dev_ptr(), dp, d_sk.dev_ptr());
            sync();
            const auto full_l = dl<float>(d_logits.view(), size_t(M_max) * V);

            for (const uint32_t M : {1u, 7u, 15u, 16u}) {
                auto d_ids = dalloc(size_t(M) * 16u * 4u), d_vals = dalloc(size_t(M) * 16u * 4u);
                CHECK(fk::fitq_plain8_hs_top16_supported(M, V, K));
                fk::launch_fitq_plain8_hs_top16_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                                     d_p8.dev_ptr(), d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(),
                                                     d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, V, K);
                sync();
                const auto got_id  = dl<int32_t>(d_ids.view(), size_t(M) * 16u);
                const auto got_val = dl<float>(d_vals.view(), size_t(M) * 16u);

                uint32_t top1_hits = 0u;
                for (uint32_t m = 0; m < M; ++m) {
                    const float* row = full_l.data() + size_t(m) * V;
                    std::vector<uint32_t> order(V);
                    std::iota(order.begin(), order.end(), 0u);
                    std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](uint32_t a, uint32_t b) {
                        if (row[a] != row[b]) return row[a] > row[b];
                        return a < b;
                    });
                    if (got_id[size_t(m) * 16u] == int32_t(order[0])) ++top1_hits;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const int32_t id = got_id[size_t(m) * 16u + j];
                        CHECK(id >= 0 && uint32_t(id) < V);
                        for (uint32_t p = 0; p < j; ++p) CHECK(got_id[size_t(m) * 16u + p] != id);
                        // Rescored value MUST be 0-bit-diff vs full Plain8 logits; strict descending order.
                        check_bits("hs_top16_rescore_exact", &got_val[size_t(m) * 16u + j], &row[id], 4u);
                        if (j > 0u) {
                            const float prev = got_val[size_t(m) * 16u + j - 1u];
                            const int32_t pid = got_id[size_t(m) * 16u + j - 1u];
                            CHECK(prev > got_val[size_t(m) * 16u + j] ||
                                  (prev == got_val[size_t(m) * 16u + j] && pid < id));
                        }
                    }
                }
                CHECK(top1_hits == M);
            }
            std::printf("  ok   hs_top16 V=%u K=%u (0-bit-diff rescore, 100%% top-1)\n", V, K);
        }
    }

    // Part B: 2-bit M=1 HeadScreen exact argmax (0-bit-diff vs full Plain8, non-pow2 V=12345 + planted near-tie).
    {
        constexpr uint32_t V = 12345u, K = 2048u;
        std::vector<uint8_t>  p8(size_t(V) * K);
        std::vector<uint16_t> sr(V);
        for (size_t i = 0; i < p8.size(); ++i) p8[i] = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
        // Inject near-identical high-magnitude rows (low + higher id) to exercise tie & tight-margin pruning.
        std::memcpy(&p8[size_t(777u) * K], &p8[size_t(12001u) * K], K);
        for (uint32_t i = 0; i < V; ++i) sr[i] = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
        sr[777u] = sr[12001u] = f2h_pos(0.35f);
        auto d_p8 = dup(p8), d_sr = dup(sr);

        const auto tsz  = fk::fitq_plain8_hs_table_sizes(V, K);
        const auto tsz2 = fk::fitq_plain8_hs2_table_sizes(V, K);
        auto d_q4 = dalloc(tsz.q4_bytes), d_gs = dalloc(tsz.gscale_bytes), d_b4 = dalloc(tsz.beta_bytes);
        auto d_q2 = dalloc(tsz2.q2_bytes), d_b2 = dalloc(tsz2.beta_bytes);
        auto d_ws = dalloc(fk::fitq_plain8_hs_workspace_bytes(1u, V));
        fk::launch_fitq_plain8_hs_build(st, d_p8.dev_ptr(), d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(),
                                        d_b4.dev_ptr(), V, K);
        fk::launch_fitq_plain8_hs2_build(st, d_p8.dev_ptr(), d_gs.dev_ptr(), d_q2.dev_ptr(), d_b2.dev_ptr(), V, K);

        for (uint32_t rep = 0; rep < 4u; ++rep) {
            const auto x = rand_bf16(r, K, 1.0);
            auto d_x = dup(x), d_a = dalloc(K), d_amax = dalloc(4u), d_suma = dalloc(4u);
            auto d_ws_am = dalloc(fk::fitq_plain8_argmax_workspace_bytes(V));
            auto d_rid = dalloc(4u), d_rval = dalloc(4u), d_gid = dalloc(4u), d_gval = dalloc(4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), nullptr, d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), 1u, K, 1u);
            fk::launch_fitq_plain8_coalesced_argmax(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                                    d_p8.dev_ptr(), d_sr.dev_ptr(), d_ws_am.dev_ptr(), d_rid.dev_ptr(),
                                                    d_rval.dev_ptr(), V, K);
            fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_p8.dev_ptr(),
                                               d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(),
                                               d_ws.dev_ptr(), d_gid.dev_ptr(), d_gval.dev_ptr(), 1u, V, K,
                                               d_q2.dev_ptr(), d_b2.dev_ptr());
            sync();
            const auto rid  = dl<int32_t>(d_rid.view(), 1), gid  = dl<int32_t>(d_gid.view(), 1);
            const auto rval = dl<uint32_t>(d_rval.view(), 1), gval = dl<uint32_t>(d_gval.view(), 1);
            CHECK(rid[0] == gid[0]);
            check_bits("hs2_m1_val", gval.data(), rval.data(), 4u);
        }
        std::printf("  ok   hs2 M=1 V=%u K=%u (4/4 0-bit-diff exact argmax)\n", V, K);
    }
}

void test_moe_atomic_w2_7a_property() {
    std::printf("[7a-2] FITQ MoE direct-atomic FP32 w2 (bm16 T=16 rows=1..16 & bm64 T=128) vs ypair+scatter\n");
    namespace fk = magneto::kernels;
    Rng   r(0x7A02ULL);
    void* st = gpu.st->native_handle();

    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                 FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};

    auto run_atomic_case = [&](const char* tag, uint32_t E, uint32_t H, uint32_t I, uint32_t T,
                               const std::vector<int32_t>& eids) {
        constexpr uint32_t topk = 8u;
        const uint32_t P = T * topk;
        std::vector<uint32_t> slab2;
        std::vector<fk::FitqExpertDesc> d2(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c2 = (e * 3u + 1u) % 7u;
            while (slab2.size() % 16u != 0u) slab2.push_back(0u);
            d2[e] = {slab2.size(), units[c2], c2};
            for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
                slab2.push_back(rand_u32(r));
        }
        std::vector<uint16_t> sr2(size_t(E) * H);
        std::vector<uint32_t> sin2(size_t(E) * (I / 32u)), os2(size_t(E) * (H / 32u));
        for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        for (auto& w : sin2) w = rand_u32(r);
        for (auto& w : os2) w = rand_u32(r);
        auto d_s2 = dup(slab2), d_d2 = dup(d2), d_sr2 = dup(sr2), d_sin2 = dup(sin2), d_os2 = dup(os2);

        const auto mid_bf16 = rand_bf16(r, size_t(P) * I, 0.8);
        auto d_mid = dup(mid_bf16), d_eids = dup(eids);
        auto d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u), d_midsum = dalloc(P * 4u);
        auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
        auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
        auto d_ypair = dalloc(size_t(P) * H * 2u), d_ref = dalloc(size_t(T) * H * 4u), d_got = dalloc(size_t(T) * H * 4u);

        fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, E, topk);
        fk::launch_fitq_rotate_quant_a8_expert(st, d_mid.dev_ptr(), d_off.dev_ptr(), true, E, d_sin2.dev_ptr(),
                                               d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, I, I);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = I; mp.rot_out = 128u;
        const auto* p2 = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());

        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                 d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(), d_os2.dev_ptr(),
                                                 d_tile.dev_ptr(), d_ypair.dev_ptr(), P, T, mp);
        fk::launch_fitq_moe_scatter_combine_bf16(st, d_ypair.dev_ptr(), d_pos.dev_ptr(), d_ref.dev_ptr(), T, topk, H, true);

        CHECK_OK(gpu.st->memset_async(d_got.view(), 0u, size_t(T) * H * 4u));
        fk::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                        d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(),
                                                        d_os2.dev_ptr(), d_src.dev_ptr(), d_tile.dev_ptr(),
                                                        d_got.dev_ptr(), P, T, mp);
        sync();
        const auto got = dl<float>(d_got.view(), size_t(T) * H);
        const auto ref = dl<float>(d_ref.view(), size_t(T) * H);
        uint32_t nonfinite = 0u;
        double   max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) ++nonfinite;
            max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(ref[i])));
            max_ref = std::max(max_ref, std::fabs(double(ref[i])));
        }
        const double rl2 = rel_l2(got.data(), ref.data(), got.size());
        std::printf("  ok   %-28s nonfinite=%u max_abs=%.4g rel_l2=%.3e\n", tag, nonfinite, max_abs, rl2);
        CHECK(nonfinite == 0u);
        CHECK(rl2 <= 3e-3);
        CHECK(max_abs <= std::max(0.05, 0.03 * max_ref));
    };

    {
        constexpr uint32_t E = 36u, T = 16u, topk = 8u;
        std::vector<int32_t> eids(T * topk);
        for (uint32_t t = 0u; t < T; ++t) {
            eids[t * topk + 0u] = 0;                      // 16 rows -> WMMA
            eids[t * topk + 1u] = int32_t(1u + (t / 4u)); // 4 rows -> SIMT
            eids[t * topk + 2u] = int32_t(5u + (t / 2u)); // 2 rows -> SIMT
            for (uint32_t k = 3u; k < topk; ++k) eids[t * topk + k] = int32_t(13u + ((t + k * 3u) % 23u)); // rows=1..2
        }
        run_atomic_case("atomic_w2_bm16 T=16", E, 512u, 512u, T, eids);
    }
    {
        constexpr uint32_t E = 24u, T = 128u, topk = 8u;
        std::vector<int32_t> eids(T * topk);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) eids[t * topk + k] = int32_t((t * 3u + k * 5u) % E);
        }
        run_atomic_case("atomic_w2_bm64 T=128", E, 512u, 512u, T, eids);
    }
}

void test_gdn_fused_t1_and_rot128_reg_7a_property() {
    std::printf("[7a-3] GDN 1-launch fused T=1 (cold/out-of-place/in-place+dummy) & Plain8 M=1 reg rot128 0-bit-diff\n");
    Rng   r(0x7A03ULL);
    void* st = gpu.st->native_handle();

    // Part A: launch_gdn_fused_t1_step vs conv+qk_norm+recurrent (0-bit-diff on o, gdn_state, conv_state).
    for (const uint32_t B : {1u, 4u, 16u}) {
        GdnDims d{};
        d.num_k_heads = 8u;
        d.num_v_heads = 16u;
        const size_t C = d.conv_channels(), nv = d.num_v_heads, HD = d.head_dim;
        const size_t num_recs = size_t(B) * 2u + 2u;
        const uint64_t conv_stride = uint64_t(kQ4GdnConvHistory) * C * 2u;
        const uint64_t gdn_stride  = uint64_t(nv) * HD * HD * 4u;

        const auto cw = uni_bf16(r, C * 4u, -0.5, 0.5), Alog = uni_bf16(r, nv, -1.0, 1.0),
                   dtb = uni_bf16(r, nv, -1.0, 1.0);
        const auto qkv = rand_bf16(r, size_t(B) * C, 0.8), ar = rand_bf16(r, size_t(B) * nv, 1.2),
                   br  = rand_bf16(r, size_t(B) * nv, 1.2);
        const auto init_conv = rand_bf16(r, num_recs * kQ4GdnConvHistory * C, 0.5);
        std::vector<float> init_gdn(num_recs * nv * HD * HD);
        for (auto& v : init_gdn) v = static_cast<float>(r.gauss() * 0.2);

        auto dcw = dup(cw), dAlog = dup(Alog), ddtb = dup(dtb);
        auto dqkv = dup(qkv), dar = dup(ar), dbr = dup(br);

        for (const int mode : {0, 1, 2}) { // 0: cold (rin=-1), 1: out-of-place, 2: in-place rin==ro + dummy ro=-1
            std::vector<int32_t> cu(B + 1u), sin(B), sout(B), pos(B, 0), slot(B);
            for (uint32_t s = 0; s < B; ++s) {
                cu[s]   = int32_t(s);
                slot[s] = int32_t(s);
                if (mode == 0) {
                    sin[s]  = -1;
                    sout[s] = int32_t(s);
                } else if (mode == 1) {
                    sin[s]  = int32_t(s);
                    sout[s] = int32_t(B + s);
                } else {
                    sin[s]  = int32_t(s);
                    sout[s] = (s + 1u == B && B > 1u) ? -1 : int32_t(s);
                }
            }
            cu[B] = int32_t(B);
            auto bd = make_batch(cu, sin, sout, pos, slot);

            auto conv_ref = dup(init_conv), conv_opt = dup(init_conv);
            auto gdn_ref  = dup(init_gdn),  gdn_opt  = dup(init_gdn);
            auto dq = dalloc(B * nv * HD * 4u), dk = dalloc(B * nv * HD * 4u), dv = dalloc(B * nv * HD * 4u),
                 dbe = dalloc(B * nv * 4u), dg = dalloc(B * nv * 4u);
            auto ws  = dalloc(gdn_conv_workspace_bytes(B, d));
            auto o_ref = dalloc(size_t(B) * nv * HD * 2u), o_opt = dalloc(size_t(B) * nv * HD * 2u);

            CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, bd.b, d, dqkv.view(), dar.view(), dbr.view(), dcw.view(),
                                               dAlog.view(), ddtb.view(), {conv_ref.view(), conv_stride}, dq.view(),
                                               dk.view(), dv.view(), dbe.view(), dg.view(), ws.view()));
            CHECK_OK(launch_gdn_recurrent_step(*gpu.st, bd.b, d, dq.view(), dk.view(), dv.view(), dbe.view(), dg.view(),
                                               {gdn_ref.view(), gdn_stride}, o_ref.view()));
            CHECK_OK(launch_gdn_fused_t1_step(*gpu.st, bd.b, d, dqkv.view(), dar.view(), dbr.view(), dcw.view(),
                                              dAlog.view(), ddtb.view(), {conv_opt.view(), conv_stride},
                                              {gdn_opt.view(), gdn_stride}, o_opt.view()));
            sync();
            const std::string tag = "gdn_fused_t1 B=" + std::to_string(B) + " m=" + std::to_string(mode);
            check_bits((tag + " o").c_str(), dl<uint16_t>(o_opt.view(), B * nv * HD).data(),
                       dl<uint16_t>(o_ref.view(), B * nv * HD).data(), B * nv * HD * 2u);
            check_bits((tag + " conv").c_str(),
                       dl<uint16_t>(conv_opt.view(), num_recs * kQ4GdnConvHistory * C).data(),
                       dl<uint16_t>(conv_ref.view(), num_recs * kQ4GdnConvHistory * C).data(),
                       num_recs * kQ4GdnConvHistory * C * 2u);
            check_bits((tag + " state").c_str(), dl<uint32_t>(gdn_opt.view(), num_recs * nv * HD * HD).data(),
                       dl<uint32_t>(gdn_ref.view(), num_recs * nv * HD * HD).data(),
                       num_recs * nv * HD * HD * 4u);
        }
        std::printf("  ok   gdn_fused_t1 B=%u (cold/out/in-place+dummy 0-bit-diff)\n", B);
    }

    // Part B: Plain8 M=1 register-only rot_out=128 vs Split-K (N in {4096, 8192}, K in {2048, 4096}, BF16 & F32).
    {
        namespace fk = magneto::kernels;
        auto d_scr = dalloc(fk::kFitqDenseSplitkScratchBytes);
        for (const uint32_t K : {2048u, 4096u}) {
            for (const uint32_t N : {4096u, 8192u}) {
                std::vector<uint8_t>  w(size_t(N) * K);
                std::vector<uint16_t> sr(N);
                std::vector<uint32_t> os(N / 32u);
                for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
                for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
                for (auto& v : os) v = rand_u32(r);
                const auto x = rand_bf16(r, K, 1.0);
                auto dw = dup(w), dsr = dup(sr), dos = dup(os), dx = dup(x);
                auto da = dalloc(K), damax = dalloc(4u), dsuma = dalloc(4u);
                fk::launch_fitq_rotate_quant_a8(st, dx.dev_ptr(), nullptr, da.dev_ptr(), damax.dev_ptr(),
                                                dsuma.dev_ptr(), 1u, K, 1u);
                for (const bool f32 : {false, true}) {
                    const size_t ob = f32 ? 4u : 2u;
                    auto dy_ref = dalloc(size_t(N) * ob), dy_opt = dalloc(size_t(N) * ob);
                    fk::FitqDenseParams dp{};
                    dp.M = 1u; dp.N = N; dp.K = K; dp.rot_in = 1u; dp.rot_out = 128u;
                    dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = f32;
                    fk::fitq_set_p8_rot128_sp_override_for_test(0);
                    fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                                  dsr.dev_ptr(), dos.dev_ptr(), dy_ref.dev_ptr(), dp, d_scr.dev_ptr());
                    fk::fitq_set_p8_rot128_sp_override_for_test(1);
                    fk::launch_fitq_dense_a8_simt(st, da.dev_ptr(), damax.dev_ptr(), dsuma.dev_ptr(), dw.dev_ptr(),
                                                  dsr.dev_ptr(), dos.dev_ptr(), dy_opt.dev_ptr(), dp, d_scr.dev_ptr());
                    fk::fitq_set_p8_rot128_sp_override_for_test(-1);
                    sync();
                    const std::string tag = "p8_rot128_m1_reg N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                            (f32 ? " F32" : " BF16");
                    check_bits(tag.c_str(), dl<uint8_t>(dy_opt.view(), size_t(N) * ob).data(),
                               dl<uint8_t>(dy_ref.view(), size_t(N) * ob).data(), size_t(N) * ob);
                }
            }
        }
        std::printf("  ok   p8_rot128_m1_reg N in {4096,8192} K in {2048,4096} (0-bit-diff BF16 & F32)\n");
    }
}

void test_bm16_rows1_fast_path_7a_property() {
    std::printf("[7a-4] bm16_tiled rows==1 unrolled w13+w2 (atomic & ypair) vs SIMT oracle\n");
    namespace fk = magneto::kernels;
    Rng   r(0x7A04ULL);
    void* st = gpu.st->native_handle();

    constexpr uint32_t E = 64u, H = 512u, I = 512u, T = 16u, topk = 8u;
    constexpr uint32_t rot_in = H, rot_out = 128u, w2_rot_in = I, P = T * topk;
    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                 FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6};
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    uint32_t mask13 = 0u, mask2 = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t c13 = e % 7u, c2 = (e + 3u) % 7u;
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), units[c13], c13};
        d2[e]  = {slab2.size(), units[c2], c2};
        mask13 |= 1u << c13;
        mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
        os2(size_t(E) * (H / 32u));
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& w : sin13) w = rand_u32(r);
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);
    auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
         d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);

    // Predominantly rows == 1 (c=16 signature), plus rows = 2, 3, 4, 8.
    std::vector<int32_t> eids(P);
    std::vector<float>   ewts(P);
    for (uint32_t t = 0u; t < T; ++t) {
        eids[t * topk + 0u] = int32_t(t / 8u);         // rows=8 -> WMMA
        eids[t * topk + 1u] = int32_t(2u + t / 4u);    // rows=4 -> SIMT
        eids[t * topk + 2u] = int32_t(6u + t / 2u);    // rows=2 -> SIMT
        for (uint32_t k = 3u; k < topk; ++k) eids[t * topk + k] = int32_t(14u + ((t * 5u + k) % 50u)); // mostly rows=1
        for (uint32_t k = 0u; k < topk; ++k) ewts[t * topk + k] = 0.10f + 0.01f * float(k);
    }
    const auto x = rand_bf16(r, size_t(T) * H, 1.0);
    auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
    auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
    auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
    auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
    auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
         d_midsum = dalloc(P * 4u);
    auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
    auto d_ypair = dalloc(size_t(P) * H * 2u), d_got_y = dalloc(size_t(T) * H * 4u),
         d_got_a = dalloc(size_t(T) * H * 4u), d_ref = dalloc(size_t(T) * H * 4u);

    fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                    d_suma.dev_ptr(), T, H, rot_in);
    fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                   d_src.dev_ptr(), T, E, topk);
    fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                  d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                  d_wts.dev_ptr(), P, topk, H);
    fk::FitqMoeParams mp{};
    mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());

    fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                              d_wts.dev_ptr(), d_off.dev_ptr(), d_s13.dev_ptr(), p13,
                                              d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in,
                                              d_tile.dev_ptr(), d_mid.dev_ptr(), d_mid8.dev_ptr(), d_midmax.dev_ptr(),
                                              d_midsum.dev_ptr(), P, T, mp);
    fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                             d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(), d_os2.dev_ptr(),
                                             d_tile.dev_ptr(), d_ypair.dev_ptr(), P, T, mp);
    fk::launch_fitq_moe_scatter_combine_bf16(st, d_ypair.dev_ptr(), d_pos.dev_ptr(), d_got_y.dev_ptr(), T, topk, H, true);

    CHECK_OK(gpu.st->memset_async(d_got_a.view(), 0u, size_t(T) * H * 4u));
    fk::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                    d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(),
                                                    d_os2.dev_ptr(), d_src.dev_ptr(), d_tile.dev_ptr(),
                                                    d_got_a.dev_ptr(), P, T, mp);

    // Pure SIMT oracle
    auto d_mids = dalloc(size_t(P) * I * 2u), d_mid8s = dalloc(size_t(P) * I), d_midmaxs = dalloc(P * 4u),
         d_midsums = dalloc(P * 4u), d_ypairs = dalloc(size_t(P) * H * 2u);
    fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_eids.dev_ptr(),
                                        d_ewts.dev_ptr(), d_s13.dev_ptr(), p13, mask13, d_sr13.dev_ptr(),
                                        d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in, d_mids.dev_ptr(),
                                        d_mid8s.dev_ptr(), d_midmaxs.dev_ptr(), d_midsums.dev_ptr(), mp, nullptr);
    fk::launch_fitq_moe_w2_het_a8_simt(st, d_mid8s.dev_ptr(), d_midmaxs.dev_ptr(), d_midsums.dev_ptr(), d_eids.dev_ptr(),
                                       d_s2.dev_ptr(), p2, mask2, d_sr2.dev_ptr(), d_os2.dev_ptr(), d_ypairs.dev_ptr(), mp);
    // Combine SIMT BF16 pairs in F32 via scatter_combine with identity pos (0..P-1)
    auto id_pos = dalloc(P * 4u);
    {
        std::vector<int32_t> ip(P);
        std::iota(ip.begin(), ip.end(), 0);
        id_pos = dup(ip);
    }
    fk::launch_fitq_moe_scatter_combine_bf16(st, d_ypairs.dev_ptr(), id_pos.dev_ptr(), d_ref.dev_ptr(), T, topk, H, true);
    sync();

    const auto gy = dl<float>(d_got_y.view(), size_t(T) * H);
    const auto ga = dl<float>(d_got_a.view(), size_t(T) * H);
    const auto rf = dl<float>(d_ref.view(), size_t(T) * H);
    uint32_t nf = 0u;
    for (float v : ga) {
        if (!std::isfinite(v)) ++nf;
    }
    const double rl_y = rel_l2(gy.data(), rf.data(), gy.size());
    const double rl_a = rel_l2(ga.data(), rf.data(), ga.size());
    std::printf("  ok   bm16 rows==1 fast path: ypair_rl2=%.3e atomic_rl2=%.3e nonfinite=%u\n", rl_y, rl_a, nf);
    CHECK(nf == 0u);
    CHECK(rl_y <= 3e-3);
    CHECK(rl_a <= 3e-3);
}

void test_fitq_wmma_bm16_rows_7b_property() {
    std::printf("[7b-1] FITQ INT8 WMMA BM=16 (M=4,8,12,16; Plain8/T5/T6; split-K & direct) vs sequential M=1 SIMT 0-bit-diff\n");
    namespace fk = magneto::kernels;
    Rng        r(0x7B01ULL);
    void*      st    = gpu.st->native_handle();
    auto       d_scr = dalloc(4ull << 20);
    const uint32_t K = 2048u;

    // N=2048 (4 splits), N=6144 (2 splits) exercise split-K when splitk_ws != nullptr; N=8704 (> 8192) is direct bm16.
    for (const uint32_t N : {2048u, 6144u, 8704u}) {
        std::vector<uint16_t> sr(N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint32_t> sin(K / 32u), os(N / 32u);
        for (auto& v : sin) v = rand_u32(r);
        for (auto& v : os) v = rand_u32(r);
        auto d_sr = dup(sr), d_sin = dup(sin), d_os = dup(os);

        std::vector<uint8_t> wp8(size_t(N) * K);
        for (auto& b : wp8) b = static_cast<uint8_t>(r.u64() >> 24);
        auto d_wp8 = dup(wp8);

        struct KindCfg { FitqStorageKind kind; FitqCodeType code; float unit; const char* tag; };
        const KindCfg cfgs[3] = {
            {FitqStorageKind::Plain8, FitqCodeType::T2, 1.0f, "P8"},
            {FitqStorageKind::Packed, FitqCodeType::T5, 0.033f, "T5"},
            {FitqStorageKind::Packed, FitqCodeType::T6, 0.037f, "T6"},
        };
        DeviceBuffer d_pay[3];
        for (int ci = 1; ci < 3; ++ci) {
            const auto*           sp = fitq_code_spec(cfgs[ci].code);
            std::vector<uint32_t> pay(size_t(N / 16u) * (K / 16u) * sp->W);
            for (auto& v : pay) v = rand_u32(r);
            d_pay[ci] = dup(pay);
        }

        // Quantize once at M=16; per-row quantization is independent, so rows [0, M) are valid for every M <= 16.
        const auto x = rand_bf16(r, size_t(16u) * K, 1.0);
        auto d_x = dup(x), d_a = dalloc(size_t(16u) * K), d_amax = dalloc(16u * 4u), d_suma = dalloc(16u * 4u);
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), 16u, K, K);

        for (const uint32_t M : {4u, 8u, 12u, 16u}) {
            for (int ci = 0; ci < 3; ++ci) {
                const void* wptr = (ci == 0) ? d_wp8.dev_ptr() : d_pay[ci].dev_ptr();
                for (const uint32_t rot_out : {1u, 128u}) {
                    for (const bool out_f32 : {false, true}) {
                        const size_t ob = out_f32 ? 4u : 2u;
                        fk::FitqDenseParams dp{};
                        dp.N          = N;
                        dp.K          = K;
                        dp.rot_in     = K;
                        dp.rot_out    = rot_out;
                        dp.unit       = cfgs[ci].unit;
                        dp.kind       = cfgs[ci].kind;
                        dp.code       = cfgs[ci].code;
                        dp.out_is_f32 = out_f32;

                        // Reference: sequential M=1 SIMT, one launch per row.
                        auto d_ref = dalloc(size_t(M) * N * ob);
                        for (uint32_t row = 0; row < M; ++row) {
                            dp.M = 1u;
                            fk::launch_fitq_dense_a8_simt(
                                st, static_cast<const uint8_t*>(d_a.dev_ptr()) + size_t(row) * K,
                                static_cast<const uint8_t*>(d_amax.dev_ptr()) + size_t(row) * 4u,
                                static_cast<const uint8_t*>(d_suma.dev_ptr()) + size_t(row) * 4u, wptr, d_sr.dev_ptr(),
                                rot_out > 1u ? d_os.dev_ptr() : nullptr,
                                static_cast<uint8_t*>(d_ref.dev_ptr()) + size_t(row) * N * ob, dp, nullptr);
                        }

                        dp.M = M;
                        for (const bool use_ws : {true, false}) {
                            auto d_got = dalloc(size_t(M) * N * ob);
                            fk::launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), wptr,
                                                          d_sr.dev_ptr(), rot_out > 1u ? d_os.dev_ptr() : nullptr,
                                                          d_got.dev_ptr(), dp, use_ws ? d_scr.dev_ptr() : nullptr);
                            sync();
                            const auto y_ref = dl<uint8_t>(d_ref.view(), size_t(M) * N * ob);
                            const auto y_got = dl<uint8_t>(d_got.view(), size_t(M) * N * ob);
                            const std::string tag = std::string("7b wmma_bm16 ") + cfgs[ci].tag +
                                                    (out_f32 ? " F32" : " BF16") + " r=" + std::to_string(rot_out) +
                                                    " M=" + std::to_string(M) + " N=" + std::to_string(N) +
                                                    (use_ws ? (N <= 8192u ? " splitk" : " direct(N>8192)") : " direct(no ws)");
                            check_bits(tag.c_str(), y_ref.data(), y_got.data(), size_t(M) * N * ob);
                        }
                    }
                }
            }
        }
    }
}

void test_fitq_wmma_7b_property() {
    std::printf("[7b-2] FITQ bm16 dense vs SIMT M=1 (direct+splitk) & opt-vs-baseline 0-bit-diff (bm64/bm16 MoE, 1x8)\n");
    namespace fk = magneto::kernels;
    Rng   r(0x7B02ULL);
    void* st = gpu.st->native_handle();
    auto  at = [](const DeviceBuffer& b, size_t bytes) -> void* {
        return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(b.dev_ptr()) + bytes);
    };
    auto reset_overrides = []() {
        for (int w = 0; w < 3; ++w) fk::fitq_set_wmma_opt_override_for_test(w, -1);
    };
    auto d_scr = dalloc(8ull << 20);

    // Synthetic quantized activations: bit-equality between two launches only needs IDENTICAL inputs.
    struct ActA8 {
        DeviceBuffer a, amax, suma;
    };
    auto make_a8 = [&](uint32_t M, uint32_t K) {
        std::vector<int8_t>  a(size_t(M) * K);
        std::vector<float>   amax(M);
        std::vector<int32_t> suma(M, 0);
        for (uint32_t m = 0u; m < M; ++m) {
            amax[m] = 0.5f + 1.5f * static_cast<float>(r.uni());
            for (uint32_t k = 0u; k < K; ++k) {
                const int8_t v = static_cast<int8_t>(static_cast<int>(rand_u32(r) & 0xFFu) - 128);
                a[size_t(m) * K + k] = v;
                suma[m] += v;
            }
        }
        return ActA8{dup(a), dup(amax), dup(suma)};
    };

    // (1) bm16 dense (direct, scratch == nullptr) and bm16 Split-K (scratch != nullptr, K >= 2048) vs SIMT M=1 per row.
    struct Shape {
        uint32_t N, K;
    };
    for (const Shape sh : {Shape{512u, 512u}, Shape{2048u, 2048u}, Shape{2000u, 2048u}, Shape{4096u, 2048u}}) {
        std::vector<uint16_t> sr(sh.N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint32_t> os((sh.N + 31u) / 32u);
        for (auto& v : os) v = rand_u32(r);
        auto d_sr = dup(sr), d_os = dup(os);
        std::vector<uint8_t> w_p8(size_t(sh.N) * sh.K);
        for (auto& b : w_p8) b = static_cast<uint8_t>(r.u64() >> 24);
        auto d_wp8 = dup(w_p8);
        struct PK {
            FitqCodeType ct;
            const char*  nm;
        };
        for (const FitqStorageKind kind : {FitqStorageKind::Plain8, FitqStorageKind::Packed}) {
            const PK pks[] = {{FitqCodeType::T5, kind == FitqStorageKind::Plain8 ? "P8" : "T5"},
                              {FitqCodeType::T6, "T6"}};
            const size_t n_pk = (kind == FitqStorageKind::Plain8) ? 1u : 2u;
            for (size_t pi = 0; pi < n_pk; ++pi) {
                const FitqCodeType ct = pks[pi].ct;
                std::vector<uint32_t> pay;
                DeviceBuffer          d_pay;
                if (kind == FitqStorageKind::Packed) {
                    pay.resize(size_t(sh.N / 16u) * (sh.K / 16u) * fitq_code_spec(ct)->W);
                    for (auto& v : pay) v = rand_u32(r);
                    d_pay = dup(pay);
                }
                const void* wptr = (kind == FitqStorageKind::Plain8) ? d_wp8.dev_ptr() : d_pay.dev_ptr();
                for (const uint32_t M : {1u, 7u, 16u}) {
                    const ActA8 x = make_a8(M, sh.K);
                    for (const bool out_f32 : {false, true}) {
                        for (const uint32_t rot_out : {1u, 128u}) {
                            if (rot_out == 128u && (sh.N & 127u) != 0u) continue;
                            for (const bool splitk : {false, true}) {
                                if (splitk && sh.K < 2048u) continue;
                                const size_t ob = out_f32 ? 4u : 2u;
                                auto d_ref = dalloc(size_t(M) * sh.N * ob), d_got = dalloc(size_t(M) * sh.N * ob);
                                fk::FitqDenseParams dp{};
                                dp.M = M; dp.N = sh.N; dp.K = sh.K; dp.rot_in = sh.K; dp.rot_out = rot_out;
                                dp.unit = (kind == FitqStorageKind::Plain8) ? 1.0f : 0.05f;
                                dp.kind = kind; dp.code = ct; dp.out_is_f32 = out_f32;
                                // SIMT oracle: sequential M == 1 per row.
                                for (uint32_t m = 0u; m < M; ++m) {
                                    fk::FitqDenseParams d1 = dp;
                                    d1.M = 1u;
                                    fk::launch_fitq_dense_a8_simt(st, at(x.a, size_t(m) * sh.K), at(x.amax, size_t(m) * 4u),
                                                                  at(x.suma, size_t(m) * 4u), wptr, d_sr.dev_ptr(),
                                                                  d_os.dev_ptr(), at(d_ref, size_t(m) * sh.N * ob), d1,
                                                                  nullptr);
                                }
                                fk::launch_fitq_dense_a8_wmma(st, x.a.dev_ptr(), x.amax.dev_ptr(), x.suma.dev_ptr(), wptr,
                                                              d_sr.dev_ptr(), d_os.dev_ptr(), d_got.dev_ptr(), dp,
                                                              splitk ? d_scr.dev_ptr() : nullptr);
                                sync();
                                const auto y_ref = dl<uint8_t>(d_ref.view(), size_t(M) * sh.N * ob);
                                const auto y_got = dl<uint8_t>(d_got.view(), size_t(M) * sh.N * ob);
                                const std::string tag = std::string("bm16 vs SIMT M=1 ") +
                                                        (kind == FitqStorageKind::Plain8 ? "P8" : pks[pi].nm) +
                                                        (out_f32 ? " F32" : " BF16") + " r=" + std::to_string(rot_out) +
                                                        (splitk ? " splitk" : " direct") + " M=" + std::to_string(M) +
                                                        " N=" + std::to_string(sh.N) + " K=" + std::to_string(sh.K);
                                check_bits(tag.c_str(), y_ref.data(), y_got.data(), y_ref.size());
                            }
                        }
                    }
                }
            }
        }
    }

    // (2) dense 1x8 (M > 64): MAGNETO_FITQ_1X8_OPT opt (1) vs baseline (0). Packed K = 2064 => last chunk has sub_lim = 1
    //     (cross-chunk tile carry boundary); N = 2000 exercises the wave-uniform `row_w < N` guard; M = 100 = partial M-block.
    for (const Shape sh : {Shape{2048u, 2048u}, Shape{2000u, 2064u}}) {
        std::vector<uint16_t> sr(sh.N);
        for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
        std::vector<uint32_t> os((sh.N + 31u) / 32u);
        for (auto& v : os) v = rand_u32(r);
        auto d_sr = dup(sr), d_os = dup(os);
        std::vector<uint8_t> w_p8(size_t(sh.N) * sh.K);
        for (auto& b : w_p8) b = static_cast<uint8_t>(r.u64() >> 24);
        auto d_wp8 = dup(w_p8);
        for (const FitqStorageKind kind : {FitqStorageKind::Plain8, FitqStorageKind::Packed}) {
            for (const FitqCodeType ct : {FitqCodeType::T6, FitqCodeType::T3}) {
                if (kind == FitqStorageKind::Plain8 && ct != FitqCodeType::T6) continue;
                std::vector<uint32_t> pay;
                DeviceBuffer          d_pay;
                if (kind == FitqStorageKind::Packed) {
                    pay.resize(size_t(sh.N / 16u) * (sh.K / 16u) * fitq_code_spec(ct)->W);
                    for (auto& v : pay) v = rand_u32(r);
                    d_pay = dup(pay);
                }
                const void* wptr = (kind == FitqStorageKind::Plain8) ? d_wp8.dev_ptr() : d_pay.dev_ptr();
                for (const uint32_t M : {100u, 256u}) {
                    const ActA8 x = make_a8(M, sh.K);
                    for (const bool out_f32 : {false, true}) {
                        const uint32_t rot_out = ((sh.N & 127u) == 0u) ? 128u : 1u;
                        const size_t   ob      = out_f32 ? 4u : 2u;
                        auto d_ref = dalloc(size_t(M) * sh.N * ob), d_got = dalloc(size_t(M) * sh.N * ob);
                        fk::FitqDenseParams dp{};
                        dp.M = M; dp.N = sh.N; dp.K = sh.K; dp.rot_in = sh.K; dp.rot_out = rot_out;
                        dp.unit = (kind == FitqStorageKind::Plain8) ? 1.0f : 0.05f;
                        dp.kind = kind; dp.code = ct; dp.out_is_f32 = out_f32;
                        fk::fitq_set_wmma_opt_override_for_test(1, 0);
                        fk::launch_fitq_dense_a8_wmma(st, x.a.dev_ptr(), x.amax.dev_ptr(), x.suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_ref.dev_ptr(), dp, nullptr);
                        fk::fitq_set_wmma_opt_override_for_test(1, 1);
                        fk::launch_fitq_dense_a8_wmma(st, x.a.dev_ptr(), x.amax.dev_ptr(), x.suma.dev_ptr(), wptr,
                                                      d_sr.dev_ptr(), d_os.dev_ptr(), d_got.dev_ptr(), dp, nullptr);
                        fk::fitq_set_wmma_opt_override_for_test(1, -1);
                        sync();
                        const auto y_ref = dl<uint8_t>(d_ref.view(), size_t(M) * sh.N * ob);
                        const auto y_got = dl<uint8_t>(d_got.view(), size_t(M) * sh.N * ob);
                        const std::string tag = std::string("1x8 opt vs base ") +
                                                (kind == FitqStorageKind::Plain8 ? "P8" : (ct == FitqCodeType::T6 ? "T6" : "T3")) +
                                                (out_f32 ? " F32" : " BF16") + " M=" + std::to_string(M) +
                                                " N=" + std::to_string(sh.N) + " K=" + std::to_string(sh.K);
                        check_bits(tag.c_str(), y_ref.data(), y_got.data(), y_ref.size());
                    }
                }
            }
        }
    }

    // (3) MoE w13 + w2 (ypair path): bm16 tiled (max_rows <= 16, rows in [3, 16]) and bm64 tiled (max_rows > 32,
    //     total_pairs >= 32 * E) with OPT=1 vs OPT=0 (BM64 + BM16 gates flipped together). H, I % 128 == 0 so the
    //     opt (aligned) code runs. Atomic-F32 w2 is NOT bit-compared (atomicAdd order is nondeterministic).
    const float units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
    const FitqCodeType cts[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                 FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                 FitqCodeType::T6};
    struct MoeCfg {
        const char* tag;
        uint32_t    E, H, I, T;
        bool        all_experts_all_rows;
    };
    for (const MoeCfg cfg : {MoeCfg{"bm16 E=8  all-rows", 8u, 512u, 512u, 16u, true},
                             MoeCfg{"bm16 E=24 ragged", 24u, 1024u, 512u, 16u, false},
                             MoeCfg{"bm64 E=24 T=128", 24u, 1024u, 512u, 128u, false},
                             MoeCfg{"bm64 E=24 T=128 odd-kc", 24u, 640u, 384u, 128u, false}}) {
        constexpr uint32_t topk = 8u;
        const uint32_t E = cfg.E, H = cfg.H, I = cfg.I, T = cfg.T, P = T * topk;
        const uint32_t rot_in = 128u, rot_out = 128u, w2_rot_in = 128u;
        std::vector<uint32_t> slab13, slab2;
        std::vector<fk::FitqExpertDesc> d13(E), d2(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c13 = e % 7u, c2 = (e + 3u) % 7u;
            while (slab13.size() % 16u != 0u) slab13.push_back(0u);
            while (slab2.size() % 16u != 0u) slab2.push_back(0u);
            d13[e] = {slab13.size(), units[c13], c13};
            d2[e]  = {slab2.size(), units[c2], c2};
            for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(cts[c13])->W; ++i)
                slab13.push_back(rand_u32(r));
            for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(cts[c2])->W; ++i)
                slab2.push_back(rand_u32(r));
        }
        std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
        std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
            os2(size_t(E) * (H / 32u));
        for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
        for (auto& w : sin13) w = rand_u32(r);
        for (auto& w : os13) w = rand_u32(r);
        for (auto& w : sin2) w = rand_u32(r);
        for (auto& w : os2) w = rand_u32(r);
        auto d_s13 = dup(slab13), d_s2 = dup(slab2), d_d13 = dup(d13), d_d2 = dup(d2), d_sr13 = dup(sr13),
             d_sr2 = dup(sr2), d_sin13 = dup(sin13), d_os13 = dup(os13), d_sin2 = dup(sin2), d_os2 = dup(os2);

        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) {
                eids[t * topk + k] = cfg.all_experts_all_rows ? int32_t(k) : int32_t((t * 3u + k * 5u) % E);
                ewts[t * topk + k] = 0.10f + 0.01f * float(k);
            }
        }
        const auto x = rand_bf16(r, size_t(T) * H, 1.0);
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
        auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
        auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
        auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, E, topk);
        fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                      d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                      d_wts.dev_ptr(), P, topk, H);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;
        const auto* p13 = static_cast<const fk::FitqExpertDesc*>(d_d13.dev_ptr());
        const auto* p2  = static_cast<const fk::FitqExpertDesc*>(d_d2.dev_ptr());

        struct MoeOut {
            std::vector<uint16_t> mid, ypair;
            std::vector<uint8_t>  mid8;
            std::vector<float>    midmax;
            std::vector<int32_t>  midsum;
        };
        auto run_moe = [&](int mode) {
            for (int w : {0, 2}) fk::fitq_set_wmma_opt_override_for_test(w, mode);
            auto d_mid = dalloc(size_t(P) * I * 2u), d_mid8 = dalloc(size_t(P) * I), d_midmax = dalloc(P * 4u),
                 d_midsum = dalloc(P * 4u), d_ypair = dalloc(size_t(P) * H * 2u);
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                                      d_wts.dev_ptr(), d_off.dev_ptr(), d_s13.dev_ptr(), p13,
                                                      d_sr13.dev_ptr(), d_os13.dev_ptr(), d_sin2.dev_ptr(), w2_rot_in,
                                                      d_tile.dev_ptr(), d_mid.dev_ptr(), d_mid8.dev_ptr(),
                                                      d_midmax.dev_ptr(), d_midsum.dev_ptr(), P, T, mp);
            fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8.dev_ptr(), d_midmax.dev_ptr(), d_midsum.dev_ptr(),
                                                     d_off.dev_ptr(), d_s2.dev_ptr(), p2, d_sr2.dev_ptr(),
                                                     d_os2.dev_ptr(), d_tile.dev_ptr(), d_ypair.dev_ptr(), P, T, mp);
            sync();
            MoeOut o;
            o.mid    = dl<uint16_t>(d_mid.view(), size_t(P) * I);
            o.mid8   = dl<uint8_t>(d_mid8.view(), size_t(P) * I);
            o.midmax = dl<float>(d_midmax.view(), P);
            o.midsum = dl<int32_t>(d_midsum.view(), P);
            o.ypair  = dl<uint16_t>(d_ypair.view(), size_t(P) * H);
            return o;
        };
        const MoeOut base = run_moe(0);
        const MoeOut opt  = run_moe(1);
        const std::string tg = std::string("moe ") + cfg.tag + " opt vs base ";
        check_bits((tg + "w13 mid_bf16").c_str(), base.mid.data(), opt.mid.data(), base.mid.size() * 2u);
        check_bits((tg + "w13 mid_a8").c_str(), base.mid8.data(), opt.mid8.data(), base.mid8.size());
        check_bits((tg + "w13 mid_amax").c_str(), base.midmax.data(), opt.midmax.data(), base.midmax.size() * 4u);
        check_bits((tg + "w13 mid_suma").c_str(), base.midsum.data(), opt.midsum.data(), base.midsum.size() * 4u);
        check_bits((tg + "w2 ypair").c_str(), base.ypair.data(), opt.ypair.data(), base.ypair.size() * 2u);
    }
    reset_overrides();
}


// [7b-3] Phase 7B Slice 3 GDN chunk-64 prefill: k_gdn_chunk_prep_opt<3> (MAGNETO_Q4_GDN_PREP_WMMA3_P, default 1:
// exact FP32 L + wmma3 P), the one-wave __shfl_up gate scan (chunk_gates, 1 barrier) and the cross-chunk prefetched
// k_gdn_chunk_scan, vs the exact recurrent step:
//   * o (BF16) vs launch_gdn_recurrent_step's BF16 o (BF16-vs-BF16: an unrounded FP64 o has a ~8e-4 BF16 floor),
//   * S (FP32) vs the recurrent FP32 S AND an FP64 recurrent reference (gdn_ref_step),
//   * o (BF16) vs the FP64 reference o (<= 2.5e-3: BF16 output rounding floor ~8e-4 RMS),
//   * every o / S finite with the workspace NaN-poisoned (0xFF) before every chunk launch (coverage holes -> NaN),
//   * multi-seq batch re-run bit-identical (o and S).
// The launcher reads MAGNETO_Q4_GDN_PREP_* once and caches it (earlier tests already launched the chunk prefill), so
// this test checks the process-wide mode and prints it; the strict o / S gates apply to opt<3>, opt<0> and the legacy
// kernel (opt<1> / opt<2> quantize L / P by design: printed only). Re-run the binary with
// MAGNETO_Q4_GDN_PREP_WMMA3_P=0 and MAGNETO_Q4_GDN_PREP_OPT=0 to cover the fallbacks.
void test_gdn_chunk_wmma3_p_7b_property() {
    std::printf("[7b-3] GDN chunk64 wmma3 P + wave32 gate scan + prefetched scan vs recurrent FP32/FP64 "
                "(T=64,100,192,512 + multi-seq)\n");
    auto env_is = [](const char* name, const char* val) {
        const char* e = std::getenv(name);
        return e != nullptr && std::strcmp(e, val) == 0;
    };
    const bool legacy = env_is("MAGNETO_Q4_GDN_PREP_OPT", "0");
    const bool lp     = !legacy && env_is("MAGNETO_Q4_GDN_PREP_WMMA_LP", "1");
    const bool p1     = !legacy && !lp && env_is("MAGNETO_Q4_GDN_PREP_WMMA_P", "1");
    const bool w3p    = !legacy && !lp && !p1 && env_is("MAGNETO_Q4_GDN_PREP_WMMA3_P", "1");
    const char* mode  = legacy ? "legacy k_gdn_chunk_prep"
                        : lp    ? "opt<1> wmma3 L + P (experimental)"
                        : p1    ? "opt<2> BF16 WMMA P"
                        : w3p   ? "opt<3> exact FP32 L + wmma3 P (opt-in)"
                                : "opt<0> exact FP32 L + P (default)";
    const bool strict = !lp && !p1;
    std::printf("       prep Step (1): %s (strict gates: %s)\n", mode, strict ? "yes" : "print-only");
    gdn_wmma_set_fast_prefill_override_for_test(0);

    Rng r(0x7B03ULL);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
    constexpr size_t kMaxSeq = 4;
    // State records: 0 = initial state, 1..4 recurrent outputs, 5..8 chunk outputs, 9..12 chunk re-run outputs.
    auto dstate = dalloc((1u + 3u * kMaxSeq) * rec);
    const SlotStateView sv{dstate.view(), rec};
    std::vector<float> init(SZ);
    for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
    upload_bytes(dstate.view(0, rec), init.data(), rec);
    auto to_f = [](const std::vector<uint16_t>& h) {
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
        return f;
    };

    auto run = [&](const std::string& tag, const std::vector<int32_t>& cu, const std::vector<int32_t>& sin_rec,
                   bool rerun) {
        const size_t ns = cu.size() - 1, T = static_cast<size_t>(cu.back());
        CHECK(ns <= kMaxSeq && sin_rec.size() == ns);
        for (const int32_t si : sin_rec) CHECK(si == -1 || si == 0);  // record 0 = init (FP64 reference below)
        const GdnIn in = gdn_gen(r, T, d);
        const GdnDev dv = gdn_upload(in);
        auto make = [&](size_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(cu[s + 1] - 1)] = static_cast<int32_t>(rec0 + s);
            return make_batch(cu, sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto b_rec = make(1u), b_chk = make(1u + kMaxSeq), b_chk2 = make(1u + 2u * kMaxSeq);
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto o_rec = dalloc(T * orow), o_chk = dalloc(T * orow), o_chk2 = dalloc(T * orow);
        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto ws = dalloc(wsb, false);
        auto chunk = [&](const BatchDev& b, const DeviceBuffer& o) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));  // NaN-poison: every consumed entry must be written
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                dv.g.view(0, T * brow), sv, o.view(0, T * orow), ws.view()));
        };
        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b_rec, d, dv, 0, T, sv, o_rec, 0));
        chunk(b_chk, o_chk);
        if (rerun) chunk(b_chk2, o_chk2);
        sync();

        // FP64 recurrent reference per sequence (o for every token, S after the last token).
        std::vector<double> o64(T * ROW, 0.0);
        std::vector<std::vector<double>> s64(ns);
        for (size_t s = 0; s < ns; ++s) {
            std::vector<double> S(SZ, 0.0);
            if (sin_rec[s] >= 0) {
                for (size_t i = 0; i < SZ; ++i) S[i] = static_cast<double>(init[i]);
            }
            for (size_t t = static_cast<size_t>(cu[s]); t < static_cast<size_t>(cu[s + 1]); ++t) {
                gdn_ref_step(S, &in.q[t * ROW], &in.k[t * ROW], &in.v[t * ROW], &in.beta[t * nv], &in.g[t * nv], nv,
                             &o64[t * ROW]);
            }
            s64[s] = std::move(S);
        }

        const auto h_chk = dl<uint16_t>(o_chk.view(), T * ROW);
        const auto f_rec = to_f(dl<uint16_t>(o_rec.view(), T * ROW));
        const auto f_chk = to_f(h_chk);
        size_t nonfinite = 0;
        for (const float x : f_chk) nonfinite += std::isfinite(x) ? 0u : 1u;
        const double ro     = rel_l2(f_chk.data(), f_rec.data(), f_rec.size());
        const double ro64   = rel_l2(f_chk.data(), o64.data(), o64.size());
        const double ro64_r = rel_l2(f_rec.data(), o64.data(), o64.size());
        double rs = 0.0, rs64 = 0.0;
        std::vector<std::vector<float>> s_chk(ns);
        for (size_t s = 0; s < ns; ++s) {
            const auto sr = dl<float>(dstate.view((1u + s) * rec, rec), SZ);
            s_chk[s]      = dl<float>(dstate.view((1u + kMaxSeq + s) * rec, rec), SZ);
            for (const float x : s_chk[s]) nonfinite += std::isfinite(x) ? 0u : 1u;
            rs   = std::max(rs, rel_l2(s_chk[s].data(), sr.data(), SZ));
            rs64 = std::max(rs64, rel_l2(s_chk[s].data(), s64[s].data(), SZ));
        }
        const bool pass = nonfinite == 0 && (!strict || (ro <= 5e-4 && rs <= 5e-4 && rs64 <= 5e-4 && ro64 <= 2.5e-3));
        std::printf("  %s %-26s o_rel_l2=%.3e s_rel_l2=%.3e | vs FP64: o=%.3e (recurrent %.3e) s=%.3e nonfinite=%zu\n",
                    pass ? "ok  " : "FAIL", tag.c_str(), ro, rs, ro64, ro64_r, rs64, nonfinite);
        CHECK(nonfinite == 0);
        if (strict) {
            CHECK(ro <= 5e-4);
            CHECK(rs <= 5e-4);
            CHECK(rs64 <= 5e-4);
            CHECK(ro64 <= 2.5e-3);
        }
        if (rerun) {
            check_bits((tag + " re-run o").c_str(), dl<uint16_t>(o_chk2.view(), T * ROW).data(), h_chk.data(),
                       T * orow);
            for (size_t s = 0; s < ns; ++s) {
                const auto s2 = dl<float>(dstate.view((1u + 2u * kMaxSeq + s) * rec, rec), SZ);
                check_bits((tag + " re-run S[" + std::to_string(s) + "]").c_str(), s2.data(), s_chk[s].data(), rec);
            }
        }
    };

    // Single sequences: 1 full chunk, full + 36-row tail, 3 full chunks, 8 full chunks; zero / random initial state.
    for (const size_t T : {size_t(64), size_t(100), size_t(192), size_t(512)}) {
        for (const int32_t in_rec : {int32_t(-1), int32_t(0)}) {
            const std::string tag = "T=" + std::to_string(T) + (in_rec < 0 ? " zero" : " rand");
            run(tag, {0, static_cast<int32_t>(T)}, {in_rec}, false);
        }
    }
    // Ragged multi-seq: 100 (tail 36), 192 (3 full), 1 (n = 1), 64 (full chunk starting at a non-64-aligned token);
    // mixed initial states; re-run must be bit-identical.
    run("multiseq {100,192,1,64}", {0, 100, 292, 293, 357}, {0, -1, -1, 0}, true);
    gdn_wmma_set_fast_prefill_override_for_test(-1);
}


void test_mhc_qsa_7b_property() {
    std::printf("[7b-4] mHC MTILE 0-bit-diff (T=2..33), Class-F BM=64 (T>=256), & QSA 7B opt (M=1/prefill)\n");
    Rng r(0x7B04ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    // Part A: mHC multi-token weight reuse (0-bit-diff vs T=1 and vs MTILE=0) + Class-F BM=64 (T>=256).
    {
        const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
        const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
        const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
        const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
        auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
        auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
        sync();
        HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                     dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                     uint32_t(H), uint32_t(HC), uint32_t(LR)};

        const auto nwd = dec(nw_b);
        std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
        for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
        for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
        for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);

        auto ws1 = dalloc(hc_workspace_bytes(1u, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const uint64_t hn1_bytes = q4_align256(uint64_t(N) * 4u);
        hc_set_t1_vec16_override_for_test(1);
        // [P14] Pin the legacy SIMT rows_exact path (i8 shadows are consumed by it, not by the WMMA twin).
        hc_set_wmma_exact_override_for_test(0);

        for (const uint32_t T : {2u, 3u, 4u, 5u, 8u, 15u, 16u, 17u, 33u}) {
            const auto hT = rand_bf16(r, size_t(T) * N, 1.5);
            auto dhT = dup(hT);
            auto dx_mt = dalloc(size_t(T) * H * 2u), dinj_mt = dalloc(size_t(T) * HC * 4u), dxm_mt = dalloc(size_t(T) * H * 2u);
            auto dx_0  = dalloc(size_t(T) * H * 2u), dinj_0  = dalloc(size_t(T) * HC * 4u), dxm_0  = dalloc(size_t(T) * H * 2u);
            auto wsT = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            const uint64_t hnT_bytes = q4_align256(uint64_t(T) * N * 4u);

            hc_set_x_mtile_override_for_test(1);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dhT.view(), dx_mt.view(), dinj_mt.view(), wsT.view(), T));
            sync();
            const auto dws_mt = dl<float>(wsT.view(hnT_bytes, size_t(T) * LR * 4u), size_t(T) * LR);
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhT.view(), dxm_mt.view(), wsT.view(), T));
            sync();

            hc_set_x_mtile_override_for_test(0);
            CHECK_OK(launch_hc_read(*gpu.st, hw, dhT.view(), dx_0.view(), dinj_0.view(), wsT.view(), T));
            sync();
            const auto dws_0 = dl<float>(wsT.view(hnT_bytes, size_t(T) * LR * 4u), size_t(T) * LR);
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhT.view(), dxm_0.view(), wsT.view(), T));
            sync();

            const auto x_mt = dl<uint16_t>(dx_mt.view(), size_t(T) * H), xm_mt = dl<uint16_t>(dxm_mt.view(), size_t(T) * H);
            const auto inj_mt = dl<float>(dinj_mt.view(), size_t(T) * HC);
            const auto x_0  = dl<uint16_t>(dx_0.view(), size_t(T) * H), xm_0  = dl<uint16_t>(dxm_0.view(), size_t(T) * H);
            const auto inj_0  = dl<float>(dinj_0.view(), size_t(T) * HC);

            check_bits(("7b hc_mtile vs 0 dws T=" + std::to_string(T)).c_str(), dws_mt.data(), dws_0.data(), size_t(T) * LR * 4u);
            check_bits(("7b hc_mtile vs 0 x T=" + std::to_string(T)).c_str(), x_mt.data(), x_0.data(), size_t(T) * H * 2u);
            check_bits(("7b hc_mtile vs 0 xm T=" + std::to_string(T)).c_str(), xm_mt.data(), xm_0.data(), size_t(T) * H * 2u);
            check_bits(("7b hc_mtile vs 0 inj T=" + std::to_string(T)).c_str(), inj_mt.data(), inj_0.data(), size_t(T) * HC * 4u);

            for (uint32_t t = 0u; t < T; ++t) {
                auto dh1 = dup(std::vector<uint16_t>(hT.begin() + size_t(t) * N, hT.begin() + size_t(t + 1u) * N));
                auto dx1 = dalloc(H * 2u), dinj1 = dalloc(HC * 4u), dxm1 = dalloc(H * 2u);
                CHECK_OK(launch_hc_read(*gpu.st, hw, dh1.view(), dx1.view(), dinj1.view(), ws1.view(), 1u));
                sync();
                const auto dws1 = dl<float>(ws1.view(hn1_bytes, LR * 4u), LR);
                CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh1.view(), dxm1.view(), ws1.view(), 1u));
                sync();
                const std::string tag = " T=" + std::to_string(T) + " t=" + std::to_string(t);
                check_bits(("7b hc_mtile==T1 dws" + tag).c_str(), dws1.data(), &dws_mt[size_t(t) * LR], LR * 4u);
                check_bits(("7b hc_mtile==T1 inj" + tag).c_str(), dl<float>(dinj1.view(), HC).data(), &inj_mt[size_t(t) * HC], HC * 4u);
                check_bits(("7b hc_mtile==T1 x" + tag).c_str(), dl<uint16_t>(dx1.view(), H).data(), &x_mt[size_t(t) * H], H * 2u);
                check_bits(("7b hc_mtile==T1 xm" + tag).c_str(), dl<uint16_t>(dxm1.view(), H).data(), &xm_mt[size_t(t) * H], H * 2u);
            }
        }
        hc_set_x_mtile_override_for_test(-1);
        hc_set_t1_vec16_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(-1);

        // BM=64 Class-F mHC (T in {256, 257, 300, 513}) vs BM=32 (0-bit-diff) and vs FP64 reference.
        HipBlasLtContext& bl = gpu.dev->blaslt();
        for (const uint32_t Tf : {256u, 257u, 300u, 513u}) {
            const auto hF = rand_bf16(r, size_t(Tf) * N, 1.5);
            auto dhF = dup(hF);
            auto wsF = dalloc(hc_class_f_workspace_bytes(Tf));
            const uint64_t d_off_f = q4_align256(uint64_t(Tf) * 16u);
            auto dx64 = dalloc(size_t(Tf) * H * 2u), dinj64 = dalloc(size_t(Tf) * HC * 4u), dxm64 = dalloc(size_t(Tf) * H * 2u);
            auto dx64_b = dalloc(size_t(Tf) * H * 2u), dinj64_b = dalloc(size_t(Tf) * HC * 4u);
            auto dx32 = dalloc(size_t(Tf) * H * 2u), dinj32 = dalloc(size_t(Tf) * HC * 4u), dxm32 = dalloc(size_t(Tf) * H * 2u);

            hc_set_f16_wmma_override_for_test(0);
            hc_set_bm64_override_for_test(1);
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhF.view(), dx64.view(), dinj64.view(), wsF.view(), Tf));
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhF.view(), dxm64.view(), wsF.view(), Tf));
            sync();
            const auto d64 = dl<float>(wsF.view(d_off_f, size_t(Tf) * LR * 4u), size_t(Tf) * LR);
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhF.view(), dx64_b.view(), dinj64_b.view(), wsF.view(), Tf));
            hc_set_bm64_override_for_test(0);
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhF.view(), dx32.view(), dinj32.view(), wsF.view(), Tf));
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhF.view(), dxm32.view(), wsF.view(), Tf));
            sync();
            const auto d32 = dl<float>(wsF.view(d_off_f, size_t(Tf) * LR * 4u), size_t(Tf) * LR);
            hc_set_bm64_override_for_test(-1);
            hc_set_f16_wmma_override_for_test(-1);

            const auto x64 = dl<uint16_t>(dx64.view(), size_t(Tf) * H), xm64 = dl<uint16_t>(dxm64.view(), size_t(Tf) * H);
            const auto x64b = dl<uint16_t>(dx64_b.view(), size_t(Tf) * H);
            const auto i64 = dl<float>(dinj64.view(), size_t(Tf) * HC), i64b = dl<float>(dinj64_b.view(), size_t(Tf) * HC);
            const auto x32 = dl<uint16_t>(dx32.view(), size_t(Tf) * H), xm32 = dl<uint16_t>(dxm32.view(), size_t(Tf) * H);
            const auto i32 = dl<float>(dinj32.view(), size_t(Tf) * HC);

            check_bits(("7b hc_bm64 det x T=" + std::to_string(Tf)).c_str(), x64.data(), x64b.data(), size_t(Tf) * H * 2u);
            check_bits(("7b hc_bm64 det inj T=" + std::to_string(Tf)).c_str(), i64.data(), i64b.data(), size_t(Tf) * HC * 4u);
            check_bits(("7b hc_bm64 vs bm32 d T=" + std::to_string(Tf)).c_str(), d64.data(), d32.data(), size_t(Tf) * LR * 4u);
            check_bits(("7b hc_bm64 vs bm32 x T=" + std::to_string(Tf)).c_str(), x64.data(), x32.data(), size_t(Tf) * H * 2u);
            check_bits(("7b hc_bm64 vs bm32 xm T=" + std::to_string(Tf)).c_str(), xm64.data(), xm32.data(), size_t(Tf) * H * 2u);
            check_bits(("7b hc_bm64 vs bm32 inj T=" + std::to_string(Tf)).c_str(), i64.data(), i32.data(), size_t(Tf) * HC * 4u);

            std::vector<double> xrF, injrF;
            hc_reference(Tf, H, HC, LR, hF, nwd, wdf, wuf, wif, xrF, injrF);
            double nx = 0, dx_e = 0, nm = 0, dm_e = 0, ni = 0, di_e = 0;
            for (size_t i = 0; i < size_t(Tf) * H; ++i) {
                const double rr = static_cast<double>(b2f(f2b(static_cast<float>(xrF[i]))));
                const double gx = static_cast<double>(b2f(x64[i])), gm = static_cast<double>(b2f(xm64[i]));
                nx += rr * rr; dx_e += (gx - rr) * (gx - rr);
                nm += rr * rr; dm_e += (gm - rr) * (gm - rr);
            }
            for (size_t i = 0; i < size_t(Tf) * HC; ++i) {
                ni += injrF[i] * injrF[i];
                di_e += (static_cast<double>(i64[i]) - injrF[i]) * (static_cast<double>(i64[i]) - injrF[i]);
            }
            const double rx = std::sqrt(dx_e / nx), rm = std::sqrt(dm_e / nm), ri = std::sqrt(di_e / ni);
            CHECK(rx <= 2e-4 && rm <= 2e-4 && ri <= 1e-5);
            std::printf("  ok   hc_bm64 T=%u vs FP64 rel_l2: x=%.3e mixer=%.3e inj=%.3e\n", Tf, rx, rm, ri);
        }
    }

    // Part B: QSA 7B opt (score_opt + select_opt at T=1/16K & T=2304 ties/random, plus exact-dense L<=2051, plus gqa_sparse_wmma_grouped_7b).
    {
        const QsaDims qd{};
        const auto qlw = uni_bf16(r, 128, -0.5, 0.5), klw = uni_bf16(r, 128, -0.5, 0.5);
        auto dqlw = dup(qlw), dklw = dup(klw);

        // (1) T=2304 prefill (covers L <= 2051 exact-dense AND L > 2051 sparse, both random & all-tie ik=0).
        for (const bool ties : {false, true}) {
            const size_t T = 2304u, maxg = 576u;
            auto iqk = rand_bf16(r, T * 640u, 1.2);
            if (ties)
                for (size_t t = 0; t < T; ++t)
                    for (size_t d = 0; d < 128; ++d) iqk[t * 640u + 512u + d] = 0;
            auto diqk = dup(iqk);
            auto dpend = dalloc(kQ4QsaPendingSlots * 256u), dgroups = dalloc(maxg * 256u);
            QsaBuffers bufs{SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u}, SlotStateView{dgroups.view(), maxg * 256u}, uint32_t(maxg)};
            auto diq = dalloc(T * 4u * 128u * 2u), dik = dalloc(T * 128u * 2u), dsc1 = dalloc(T * maxg * 4u), dsc0 = dalloc(T * maxg * 4u);
            auto dsel1 = dalloc(T * kSelStride * 4u), dcnt1 = dalloc(T * 4u), dsel0 = dalloc(T * kSelStride * 4u), dcnt0 = dalloc(T * 4u);
            auto b = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), iota_i(T), std::vector<int32_t>(T, 0));

            qsa_set_7b_opt_override_for_test(1);
            CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                 diq.view(), dik.view(), dsc1.view(), dsel1.view(), dcnt1.view()));
            qsa_set_7b_opt_override_for_test(0);
            CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                 diq.view(), dik.view(), dsc0.view(), dsel0.view(), dcnt0.view()));
            sync();
            qsa_set_7b_opt_override_for_test(-1);

            const auto sel1 = dl<int32_t>(dsel1.view(), T * kSelStride), cnt1 = dl<int32_t>(dcnt1.view(), T);
            const auto sel0 = dl<int32_t>(dsel0.view(), T * kSelStride), cnt0 = dl<int32_t>(dcnt0.view(), T);
            const auto sc1 = dl<float>(dsc1.view(), T * maxg);
            if (ties) {
                check_bits("7b qsa ties cnt opt==ref", cnt1.data(), cnt0.data(), T * 4u);
                check_bits("7b qsa ties sel opt==ref", sel1.data(), sel0.data(), T * kSelStride * 4u);
            } else {
                const QsaRef R = qsa_ref_prep(iqk, T, dec(qlw), dec(klw));
                size_t dense_bad = 0, rank_bad = 0, sc_bad = 0;
                for (size_t p = 0; p < T; ++p) {
                    const int32_t* sl = &sel1[p * kSelStride];
                    if (p + 1u <= kQ4QsaMaxSelected) {
                        if (cnt1[p] != int32_t(p + 1u)) { ++dense_bad; continue; }
                        for (size_t j = 0; j <= p; ++j) dense_bad += (sl[j] != int32_t(j));
                        continue;
                    }
                    const size_t n_c = (p + 1u) / 4u, tail = (p % 4 == 3) ? 0 : (p % 4 + 1);
                    const bool forced = (p % 4 == 3);
                    if (cnt1[p] != int32_t(2048u + tail)) { ++rank_bad; continue; }
                    const float* sr = &sc1[p * maxg];
                    std::vector<uint32_t> cand;
                    for (size_t g = 0; g < n_c; ++g) if (!(forced && g == n_c - 1)) cand.push_back(uint32_t(g));
                    std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t c) { return sr[a] > sr[c]; });
                    cand.resize(kQ4QsaTopkGroups - (forced ? 1u : 0u));
                    if (forced) cand.push_back(uint32_t(n_c - 1));
                    std::sort(cand.begin(), cand.end());
                    std::vector<int32_t> want;
                    for (uint32_t g : cand) for (uint32_t i = 0; i < 4u; ++i) want.push_back(int32_t(4u * g + i));
                    for (size_t tkn = 4 * n_c; tkn <= p; ++tkn) want.push_back(int32_t(tkn));
                    for (size_t j = 0; j < want.size(); ++j) if (sl[j] != want[j]) { ++rank_bad; break; }
                    if ((p & 63u) == 63u) {
                        double rowmax = 1e-3;
                        std::vector<double> rs(n_c);
                        for (size_t g = 0; g < n_c; ++g) { rs[g] = qsa_score(R, p, g); rowmax = std::max(rowmax, std::fabs(rs[g])); }
                        for (size_t g = 0; g < n_c; ++g) if (std::fabs(double(sr[g]) - rs[g]) > 1e-2 * rowmax + 1e-4) ++sc_bad;
                    }
                }
                CHECK(dense_bad == 0 && rank_bad == 0 && sc_bad == 0);
                std::printf("  ok   qsa_7b_opt T=2304 dense_bad=%zu rank_bad=%zu sc_bad=%zu\n", dense_bad, rank_bad, sc_bad);
            }
        }

        // (2) M=1 decode at 16K context (L=16384 -> n_c=4096, L=16400 -> n_c=4100 > 4096 forced, L=16402 -> non-forced tail=2) + all-ties L=16400.
        for (const uint32_t L : {16384u, 16400u, 16402u}) {
            const uint32_t maxg = (L + 3u) / 4u;
            const auto iqk = rand_bf16(r, 640u, 1.2);
            const auto grp_init = rand_bf16(r, size_t(maxg) * 128u, 1.0);
            auto diqk = dup(iqk), dgroups = dup(grp_init), dpend = dalloc(kQ4QsaPendingSlots * 256u);
            QsaBuffers bufs{SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u}, SlotStateView{dgroups.view(), size_t(maxg) * 256u}, maxg};
            auto diq = dalloc(4u * 128u * 2u), dik = dalloc(128u * 2u), dsc1 = dalloc(size_t(maxg) * 4u), dsc0 = dalloc(size_t(maxg) * 4u);
            auto dsel1 = dalloc(kSelStride * 4u), dcnt1 = dalloc(4u), dsel0 = dalloc(kSelStride * 4u), dcnt0 = dalloc(4u);
            auto b = make_batch({0, 1}, {-1}, {-1}, {int32_t(L - 1u)}, {0});

            qsa_set_7b_opt_override_for_test(1);
            CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                 diq.view(), dik.view(), dsc1.view(), dsel1.view(), dcnt1.view(), L));
            qsa_set_7b_opt_override_for_test(0);
            CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                 diq.view(), dik.view(), dsc0.view(), dsel0.view(), dcnt0.view(), L));
            sync();
            qsa_set_7b_opt_override_for_test(-1);

            const auto sc1 = dl<float>(dsc1.view(), maxg), sc0 = dl<float>(dsc0.view(), maxg);
            const double rl2_sc = rel_l2(sc1.data(), sc0.data(), maxg);
            CHECK(rl2_sc <= 1e-5);
            const auto sel1 = dl<int32_t>(dsel1.view(), kSelStride), cnt1 = dl<int32_t>(dcnt1.view(), 1);
            const uint32_t n_c = L / 4u;
            const bool forced = (L % 4u) == 0u;
            CHECK(cnt1[0] == int32_t(2048u + (forced ? 0u : (L % 4u))));
            std::vector<uint32_t> cand;
            for (uint32_t g = 0; g < n_c; ++g) if (!(forced && g == n_c - 1u)) cand.push_back(g);
            std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t c) { return sc1[a] > sc1[c]; });
            cand.resize(kQ4QsaTopkGroups - (forced ? 1u : 0u));
            if (forced) cand.push_back(n_c - 1u);
            std::sort(cand.begin(), cand.end());
            std::vector<int32_t> want;
            for (uint32_t g : cand) for (uint32_t i = 0; i < 4u; ++i) want.push_back(int32_t(4u * g + i));
            for (uint32_t tkn = 4u * n_c; tkn < L; ++tkn) want.push_back(int32_t(tkn));
            check_bits(("7b qsa M=1 L=" + std::to_string(L) + " sel").c_str(), sel1.data(), want.data(), want.size() * 4u);
            std::printf("  ok   qsa_7b_opt M=1 L=%u score_rl2=%.2e\n", L, rl2_sc);
        }
        {
            // All-ties (grp_init = 0) at L=16400 (n_c=4100 > 4096): exercises non-LDS binary-search fallback with 0 < m_ties < ceq.
            const uint32_t L = 16400u, maxg = L / 4u;
            const auto iqk = rand_bf16(r, 640u, 1.2);
            const std::vector<uint16_t> grp_zero(size_t(maxg) * 128u, uint16_t(0));
            auto diqk = dup(iqk), dgroups = dup(grp_zero), dpend = dalloc(kQ4QsaPendingSlots * 256u);
            QsaBuffers bufs{SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u}, SlotStateView{dgroups.view(), size_t(maxg) * 256u}, maxg};
            auto diq = dalloc(4u * 128u * 2u), dik = dalloc(128u * 2u), dsc1 = dalloc(size_t(maxg) * 4u), dsc0 = dalloc(size_t(maxg) * 4u);
            auto dsel1 = dalloc(kSelStride * 4u), dcnt1 = dalloc(4u), dsel0 = dalloc(kSelStride * 4u), dcnt0 = dalloc(4u);
            auto b = make_batch({0, 1}, {-1}, {-1}, {int32_t(L - 1u)}, {0});

            qsa_set_7b_opt_override_for_test(1);
            CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                 diq.view(), dik.view(), dsc1.view(), dsel1.view(), dcnt1.view(), L));
            qsa_set_7b_opt_override_for_test(0);
            CHECK_OK(launch_qsa_index_and_select(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                 diq.view(), dik.view(), dsc0.view(), dsel0.view(), dcnt0.view(), L));
            sync();
            qsa_set_7b_opt_override_for_test(-1);

            const auto sel1 = dl<int32_t>(dsel1.view(), kSelStride), cnt1 = dl<int32_t>(dcnt1.view(), 1);
            const auto sel0 = dl<int32_t>(dsel0.view(), kSelStride), cnt0 = dl<int32_t>(dcnt0.view(), 1);
            check_bits("7b qsa M=1 L=16400 all-ties cnt opt==ref", cnt1.data(), cnt0.data(), 4u);
            check_bits("7b qsa M=1 L=16400 all-ties sel opt==ref", sel1.data(), sel0.data(), size_t(cnt0[0]) * 4u);
            std::printf("  ok   qsa_7b_opt M=1 L=%u all-ties opt==ref 0-bit-diff\n", L);
        }

        // (3) Grouped sparse QSA prefill (k_gqa_sparse_wmma_grouped_7b vs ref & orig: partial chunk cu={0,21,64}, pos<=2050 dense rows, varied sparse rows).
        const GqaDims gd{};
        const size_t nq = gd.num_q_heads, HD = gd.head_dim;
        const uint32_t max_pages = 24u;
        const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
        const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
        KvDev kv = make_kv(2, max_pages, &kinit, &vinit);
        const size_t T = 64u;
        const std::vector<int32_t> cu = {0, 21, 64};
        std::vector<int32_t> pos(T), slot(T), cnt(T, 0), sel(T * kSelStride, 0);
        for (size_t t = 0; t < T; ++t) {
            const bool s1 = (t >= 21u);
            slot[t] = s1 ? 1 : 0;
            if (!s1) {
                // Seq 0 (t=0..20 -> chunk 0 [0..16) + partial chunk 1 [16..21)): pos <= 2050 exact-dense rows (L <= 2051).
                const int32_t pcur = int32_t(2030u + t);
                pos[t] = pcur;
                cnt[t] = pcur + 1;
                for (int32_t k = 0; k <= pcur; ++k) sel[t * kSelStride + size_t(k)] = k;
            } else {
                // Seq 1 (t=21..63 -> chunks 2, 3, + partial chunk 4): varied sparse lists across rows within each chunk.
                const int32_t pcur = int32_t(3000u + (t - 21u));
                pos[t] = pcur;
                std::vector<int32_t> lst;
                if (t == 22u) {
                    lst.push_back(pcur);
                } else {
                    const int32_t g_start = int32_t(t % 7u);
                    const int32_t g_step = int32_t(5u + (t % 9u));
                    for (int32_t g = g_start; g * 4 + 3 <= pcur && lst.size() + 8u < 160u; g += g_step)
                        for (int32_t j = 0; j < 4; ++j) lst.push_back(g * 4 + j);
                    const int32_t tail_base = 2901 + int32_t(t % 5u);
                    if (tail_base + 1 < pcur && lst.size() + 4u < kSelStride) {
                        lst.push_back(tail_base);
                        lst.push_back(tail_base + 1);
                    }
                    lst.push_back(pcur);
                }
                cnt[t] = int32_t(lst.size());
                std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<std::ptrdiff_t>(t * kSelStride));
            }
        }
        const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
        auto b = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
        auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
        auto dref = dalloc(T * nq * HD * 2u), dopt = dalloc(T * nq * HD * 2u), dorig = dalloc(T * nq * HD * 2u),
             dw5  = dalloc(T * nq * HD * 2u);
        auto dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));

        CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                dcnt.view(), uint32_t(kSelStride), dref.view()));
        gqa_wmma_set_7b_opt_override_for_test(1);
        gqa_wmma_set_w5_opt_override_for_test(0);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                            dcnt.view(), uint32_t(kSelStride), dopt.view(), dws.view(), false));
        gqa_wmma_set_w5_opt_override_for_test(1);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                            dcnt.view(), uint32_t(kSelStride), dw5.view(), dws.view(), false));
        gqa_wmma_set_w5_opt_override_for_test(-1);
        gqa_wmma_set_7b_opt_override_for_test(0);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                            dcnt.view(), uint32_t(kSelStride), dorig.view(), dws.view(), false));
        // [P16-W6] default (no overrides): MAGNETO_Q4_GQA_W5_OPT defaults to 0, so the production path is the legacy 7b kernel.
        // Only meaningful while the QSA / W5 env knobs are unset (an explicit env opt-in legitimately selects another kernel).
        const bool env_unset_w5 =
            std::getenv("MAGNETO_Q4_GQA_W5_OPT") == nullptr && std::getenv("MAGNETO_Q4_QSA_7B_OPT") == nullptr &&
            std::getenv("MAGNETO_Q4_QSA_SQ_LDS") == nullptr && std::getenv("MAGNETO_Q4_QSA_Q_CACHE") == nullptr &&
            std::getenv("MAGNETO_Q4_GQA_SPARSE_OPT") == nullptr;
        auto ddef = dalloc(T * nq * HD * 2u);
        gqa_wmma_set_7b_opt_override_for_test(-1);
        gqa_wmma_set_w5_opt_override_for_test(-1);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                            dcnt.view(), uint32_t(kSelStride), ddef.view(), dws.view(), false));
        sync();
        gqa_wmma_set_7b_opt_override_for_test(-1);
        gqa_wmma_set_w5_opt_override_for_test(-1);

        const auto vref = dl<uint16_t>(dref.view(), T * nq * HD);
        const auto vopt = dl<uint16_t>(dopt.view(), T * nq * HD);
        const auto vw5  = dl<uint16_t>(dw5.view(), T * nq * HD);
        const auto vori = dl<uint16_t>(dorig.view(), T * nq * HD);
        check_close("7b gqa_sparse_grouped_7b vs ref (incl pos<=2050 dense + partial chunks)", vopt, vref, 5e-3, -1);
        check_close("7b gqa_sparse_grouped_7b vs orig", vopt, vori, 2e-3, -1);
        check_close("w5 gqa_sparse_grouped_w5 vs ref", vw5, vref, 5e-3, -1);
        check_close("w5 gqa_sparse_grouped_w5 vs 7b", vw5, vopt, 1e-3, -1);
        if (env_unset_w5) {
            const auto vdef = dl<uint16_t>(ddef.view(), T * nq * HD);
            check_bits("w6 default (W5_OPT unset) == 7b (7b=1, w5=0)", vdef.data(), vopt.data(),
                       vdef.size() * sizeof(uint16_t));
        } else {
            std::printf("  skip w6 default == 7b: MAGNETO_Q4_GQA_W5_OPT / QSA_* env set\n");
        }
    }
}

void test_gdn_fp16_wmma_9c_property() {
    std::printf("[9c-1] GDN chunk64 FP16 WMMA (modes 1 & 2) vs recurrent FP32/FP64 (T=192 + multi-seq + scale invariance)\n");
    Rng r(0x9C01ULL);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
    constexpr size_t kMaxSeq = 2;
    auto dstate = dalloc((1u + 2u * kMaxSeq) * rec);
    const SlotStateView sv{dstate.view(), rec};
    std::vector<float> init(SZ);
    for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
    upload_bytes(dstate.view(0, rec), init.data(), rec);
    auto to_f = [](const std::vector<uint16_t>& h) {
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
        return f;
    };

    struct Case {
        const char* tag;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        float q_scale;
        float v_scale;
    };
    const Case cases[] = {
        {"T=192 normal", {0, 192}, {0}, 1.0f, 1.0f},
        {"T=192 scale=1e-4", {0, 192}, {-1}, 1e-4f, 1e-4f},
        {"T=192 scale=1e3", {0, 192}, {-1}, 1e3f, 1e3f},
        {"multiseq {65,127}", {0, 65, 192}, {0, -1}, 1.0f, 1.0f},
    };
    for (const auto& tc : cases) {
        GdnIn in = gdn_gen(r, static_cast<size_t>(tc.cu.back()), d);
        if (tc.q_scale != 1.0f) for (float& x : in.q) x *= tc.q_scale;
        if (tc.v_scale != 1.0f) for (float& x : in.v) x *= tc.v_scale;
        const size_t T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        const GdnDev dv = gdn_upload(in);
        auto make = [&](size_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(rec0 + s);
            return make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto b_rec = make(1u), b_chk = make(1u + kMaxSeq);
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto o_rec = dalloc(T * orow), o_chk = dalloc(T * orow);
        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto ws = dalloc(wsb, false);

        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b_rec, d, dv, 0, T, sv, o_rec, 0));
        sync();
        const auto f_rec = to_f(dl<uint16_t>(o_rec.view(), T * ROW));

        for (const int mode : {1, 2}) {
            gdn_wmma_set_fp16_override_for_test(mode);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b_chk.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                dv.g.view(0, T * brow), sv, o_chk.view(0, T * orow), ws.view()));
            sync();
            gdn_wmma_set_fp16_override_for_test(-1);

            const auto f_chk = to_f(dl<uint16_t>(o_chk.view(), T * ROW));
            size_t nonfinite = 0;
            for (const float x : f_chk) nonfinite += std::isfinite(x) ? 0u : 1u;
            const double ro = rel_l2(f_chk.data(), f_rec.data(), f_rec.size());
            double rs = 0.0;
            for (size_t s = 0; s < ns; ++s) {
                const auto sr = dl<float>(dstate.view((1u + s) * rec, rec), SZ);
                const auto sc = dl<float>(dstate.view((1u + kMaxSeq + s) * rec, rec), SZ);
                for (const float x : sc) nonfinite += std::isfinite(x) ? 0u : 1u;
                rs = std::max(rs, rel_l2(sc.data(), sr.data(), SZ));
            }
            std::printf("  ok   mode=%d %-20s o_rel_l2=%.3e s_rel_l2=%.3e nonfinite=%zu\n", mode, tc.tag, ro, rs,
                        nonfinite);
            CHECK(nonfinite == 0);
            CHECK(ro < 2e-3);
            CHECK(rs < 2e-3);
        }
    }
}

void test_qsa_step16_and_sq_lds_9c_property() {
    std::printf("[9c-2] QSA step=16 (7b) & k_gqa_sparse_wmma_grouped_9c (SQ_LDS) vs ref (T=192 dense + sparse)\n");
    Rng r(0x9C02ULL);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim;
    const uint32_t max_pages = 32u;
    const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    KvDev kv = make_kv(2, max_pages, &kinit, &vinit);

    const size_t T = 192u;
    const std::vector<int32_t> cu = {0, 48, 192};
    std::vector<int32_t> pos(T), slot(T), cnt(T, 0), sel(T * kSelStride, 0);
    for (size_t t = 0; t < T; ++t) {
        const bool s1 = (t >= 48u);
        slot[t] = s1 ? 1 : 0;
        if (!s1) {
            const int32_t pcur = int32_t(2000u + t);
            pos[t] = pcur;
            cnt[t] = pcur + 1;
            for (int32_t k = 0; k <= pcur; ++k) sel[t * kSelStride + size_t(k)] = k;
        } else {
            const int32_t pcur = int32_t(2500u + (t - 48u));
            pos[t] = pcur;
            std::vector<int32_t> lst;
            // Contiguous 16-aligned blocks (step=16), 4-aligned blocks (step=4), and singletons (step=1).
            for (int32_t b = int32_t((t % 3u) * 16u); b + 15 <= pcur && lst.size() + 32u < kSelStride; b += 48) {
                for (int32_t j = 0; j < 16; ++j) lst.push_back(b + j);
            }
            if (2400 + 3 < pcur && lst.size() + 8u < kSelStride) {
                for (int32_t j = 0; j < 4; ++j) lst.push_back(2400 + j);
            }
            if (2451 < pcur && lst.size() + 4u < kSelStride) lst.push_back(2451);
            lst.push_back(pcur);
            std::sort(lst.begin(), lst.end());
            lst.erase(std::unique(lst.begin(), lst.end()), lst.end());
            cnt[t] = int32_t(lst.size());
            std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<std::ptrdiff_t>(t * kSelStride));
        }
    }
    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    auto b = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
    auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto dref = dalloc(T * nq * HD * 2u), dorig = dalloc(T * nq * HD * 2u), d7b = dalloc(T * nq * HD * 2u),
         d9c  = dalloc(T * nq * HD * 2u);
    auto dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));

    CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            uint32_t(kSelStride), dref.view()));
    gqa_wmma_set_9c_sq_lds_override_for_test(0);
    gqa_wmma_set_7b_opt_override_for_test(0);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        uint32_t(kSelStride), dorig.view(), dws.view(), false));
    gqa_wmma_set_7b_opt_override_for_test(1);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        uint32_t(kSelStride), d7b.view(), dws.view(), false));
    gqa_wmma_set_7b_opt_override_for_test(-1);
    gqa_wmma_set_9c_sq_lds_override_for_test(1);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        uint32_t(kSelStride), d9c.view(), dws.view(), false));
    sync();
    gqa_wmma_set_9c_sq_lds_override_for_test(-1);

    const auto vref  = dl<uint16_t>(dref.view(), T * nq * HD);
    const auto vorig = dl<uint16_t>(dorig.view(), T * nq * HD);
    const auto v7b   = dl<uint16_t>(d7b.view(), T * nq * HD);
    const auto v9c   = dl<uint16_t>(d9c.view(), T * nq * HD);
    check_close("9c qsa_7b_step16 vs ref", v7b, vref, 5e-3, -1);
    check_close("9c qsa_9c_sq_lds vs ref", v9c, vref, 5e-3, -1);
    check_close("9c qsa_7b_step16 vs orig", v7b, vorig, 2e-3, -1);
    check_close("9c qsa_9c_sq_lds vs 7b", v9c, v7b, 1e-4, -1);
}

void test_gdn_fp16_rc_9d2_property() {
    std::printf("[9d-2] GDN per-row/per-col FP16 WMMA vs exact recurrent ref (including mixed 1e-3..1e3 rows)\n");
    Rng r(0x9D02ULL);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
    constexpr size_t kMaxSeq = 2;
    auto dstate = dalloc((1u + 2u * kMaxSeq) * rec);
    const SlotStateView sv{dstate.view(), rec};
    std::vector<float> init(SZ);
    for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
    upload_bytes(dstate.view(0, rec), init.data(), rec);
    auto to_f = [](const std::vector<uint16_t>& h) {
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
        return f;
    };

    struct Case {
        const char* tag;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        bool mixed_rows;
    };
    const Case cases[] = {
        {"T=192 normal", {0, 192}, {0}, false},
        {"T=192 mixed 1e-3..1e3", {0, 192}, {-1}, true},
        {"multiseq {65,127}", {0, 65, 192}, {0, -1}, true},
    };
    for (const auto& tc : cases) {
        GdnIn in = gdn_gen(r, static_cast<size_t>(tc.cu.back()), d);
        if (tc.mixed_rows) {
            const size_t T = static_cast<size_t>(tc.cu.back());
            for (size_t t = 0; t < T; ++t) {
                const float rs = ((t & 1u) != 0u) ? 1e3f : 1e-3f;
                for (size_t c = 0; c < ROW; ++c) {
                    in.q[t * ROW + c] *= rs;
                    in.v[t * ROW + c] *= ((t & 2u) != 0u) ? 1e3f : 1e-3f;
                }
            }
        }
        const size_t T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        const GdnDev dv = gdn_upload(in);
        auto make = [&](size_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(rec0 + s);
            return make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto b_rec = make(1u), b_chk = make(1u + kMaxSeq);
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto o_rec = dalloc(T * orow), o_chk = dalloc(T * orow);
        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto ws = dalloc(wsb, false);

        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b_rec, d, dv, 0, T, sv, o_rec, 0));
        sync();
        const auto f_rec = to_f(dl<uint16_t>(o_rec.view(), T * ROW));

        for (const int rc_mode : {1, 2, 3}) {
            gdn_wmma_set_fp16_rc_override_for_test(rc_mode);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b_chk.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                dv.g.view(0, T * brow), sv, o_chk.view(0, T * orow), ws.view()));
            sync();
            gdn_wmma_set_fp16_rc_override_for_test(-1);

            const auto f_chk = to_f(dl<uint16_t>(o_chk.view(), T * ROW));
            size_t nonfinite = 0;
            for (const float x : f_chk) nonfinite += std::isfinite(x) ? 0u : 1u;
            const double ro = rel_l2(f_chk.data(), f_rec.data(), f_rec.size());
            double rs = 0.0;
            for (size_t s = 0; s < ns; ++s) {
                const auto sr = dl<float>(dstate.view((1u + s) * rec, rec), SZ);
                const auto sc = dl<float>(dstate.view((1u + kMaxSeq + s) * rec, rec), SZ);
                for (const float x : sc) nonfinite += std::isfinite(x) ? 0u : 1u;
                rs = std::max(rs, rel_l2(sc.data(), sr.data(), SZ));
            }
            std::printf("  ok   rc_mode=%d %-22s o_rel_l2=%.3e s_rel_l2=%.3e nonfinite=%zu\n", rc_mode, tc.tag, ro,
                        rs, nonfinite);
            CHECK(nonfinite == 0);
            CHECK(ro < 5e-3);
            CHECK(rs < 5e-3);
        }
    }
}

// Phase 10A-1: k_gdn_recurrent_256wg (1 wave, 0 LDS, 0 barriers) vs legacy k_gdn_recurrent + rows_exact bitwise.
void test_gdn_256wg_10a1_property() {
    std::printf("[10a-1] GDN recurrent 256-WG vs legacy k_gdn_recurrent + rows_exact (0-bit-diff)\n");
    Rng r(0x10A1ULL);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4;
    constexpr size_t kInRecs = 8, kOutBase = 8, kChainBase = 40, kRecs = 80;  // out recs 8..71 (T <= 64)
    auto dstate_a = dalloc(kRecs * rec), dstate_b = dalloc(kRecs * rec);
    const SlotStateView sva{dstate_a.view(), rec}, svb{dstate_b.view(), rec};
    auto reset = [&](const DeviceBuffer& ds, const std::vector<float>& init) {
        CHECK_OK(gpu.st->memset_async(ds.view(), 0, kRecs * rec));
        sync();
        upload_bytes(ds.view(0, kInRecs * rec), init.data(), kInRecs * rec);
    };
    auto bf_finite = [](uint16_t b) { return (b & 0x7F80u) != 0x7F80u; };

    // --- (1) 256wg vs legacy over R x num_seqs, mixed tok_out (-1 / >= 0) and rin = -1 sequences ---
    for (const size_t ns : {size_t(1), size_t(4)}) {
        for (const size_t R : {size_t(1), size_t(2), size_t(4), size_t(8), size_t(16)}) {
            const size_t T = ns * R;
            std::vector<float> init(kInRecs * SZ);
            for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
            const GdnIn in = gdn_gen(r, T, d);
            const GdnDev dv = gdn_upload(in);
            std::vector<int32_t> cu(ns + 1), sin_rec(ns), sout(T), pos = iota_i(T), slot(T, 0);
            for (size_t s = 0; s <= ns; ++s) cu[s] = static_cast<int32_t>(s * R);
            for (size_t s = 0; s < ns; ++s) sin_rec[s] = (ns > 1 && s == 1) ? -1 : static_cast<int32_t>(s);
            for (size_t t = 0; t < T; ++t)
                sout[t] = (t % R == R - 1 || t % 3 != 1) ? static_cast<int32_t>(kOutBase + t) : -1;
            auto bt = make_batch(cu, sin_rec, sout, pos, slot);
            reset(dstate_a, init);
            reset(dstate_b, init);
            auto o_old = dalloc(T * ROW * 2), o_new = dalloc(T * ROW * 2);
            gdn_set_256wg_override_for_test(0);
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bt, d, dv, 0, T, sva, o_old, 0));
            gdn_set_256wg_override_for_test(1);
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bt, d, dv, 0, T, svb, o_new, 0));
            gdn_set_256wg_override_for_test(-1);
            sync();
            char nm[96];
            std::snprintf(nm, sizeof nm, "gdn 256wg vs legacy o (BF16 <=1ulp) ns=%zu R=%zu", ns, R);
            const auto ho = dl<uint16_t>(o_old.view(), T * ROW), hn = dl<uint16_t>(o_new.view(), T * ROW);
            Acc ao(nm);
            for (size_t i = 0; i < ho.size(); ++i)
                ao.ok(bf_finite(hn[i]) && bf_finite(ho[i]) && ulp_dist(ho[i], hn[i]) <= 1, i,
                      static_cast<double>(b2f(hn[i])), static_cast<double>(b2f(ho[i])));
            ao.finish();
            std::snprintf(nm, sizeof nm, "gdn 256wg vs legacy state (<1e-5) ns=%zu R=%zu", ns, R);
            const auto sa = dl<float>(dstate_a.view(), kRecs * SZ), sb = dl<float>(dstate_b.view(), kRecs * SZ);
            Acc as(nm);
            for (size_t i = 0; i < sa.size(); ++i)
                as.ok(std::isfinite(sb[i]) && std::fabs(static_cast<double>(sa[i]) - sb[i]) < 1e-5, i,
                      static_cast<double>(sb[i]), static_cast<double>(sa[i]));
            as.finish();
        }
    }

    // --- (2) rows_exact on 256wg: one R-token sequence == R chained single-row launches, bitwise ---
    gdn_set_256wg_override_for_test(1);
    for (const size_t R : {size_t(8), size_t(16)}) {
        std::vector<float> init(kInRecs * SZ);
        for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
        const GdnIn in = gdn_gen(r, R, d);
        const GdnDev dv = gdn_upload(in);
        reset(dstate_a, init);
        std::vector<int32_t> sout(R);
        for (size_t j = 0; j < R; ++j) sout[j] = static_cast<int32_t>(kOutBase + j);
        auto om = dalloc(R * ROW * 2), oc = dalloc(R * ROW * 2);
        auto bm = make_batch({0, static_cast<int32_t>(R)}, {0}, sout, iota_i(R), std::vector<int32_t>(R, 0));
        CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bm, d, dv, 0, R, sva, om, 0));
        sync();
        for (size_t j = 0; j < R; ++j) {
            auto bj = make_batch({0, 1}, {j == 0 ? 0 : static_cast<int32_t>(kChainBase + j - 1)},
                                 {static_cast<int32_t>(kChainBase + j)}, {0}, {0});
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bj, d, dv, j, 1, sva, oc, j));
            sync();
        }
        const auto hm = dl<uint16_t>(om.view(), R * ROW), hc = dl<uint16_t>(oc.view(), R * ROW);
        char nm[96];
        std::snprintf(nm, sizeof nm, "gdn 256wg rows_exact R=%zu vs %zux R=1: o", R, R);
        check_bits(nm, hm.data(), hc.data(), hm.size() * 2);
        const auto sm = dl<float>(dstate_a.view(kOutBase * rec, R * rec), R * SZ);
        const auto sc = dl<float>(dstate_a.view(kChainBase * rec, R * rec), R * SZ);
        std::snprintf(nm, sizeof nm, "gdn 256wg rows_exact R=%zu vs %zux R=1: S per row", R, R);
        check_bits(nm, sm.data(), sc.data(), sm.size() * 4);
    }
    gdn_set_256wg_override_for_test(-1);
}

void test_qsa_qcache_9d3_property() {
    std::printf("[9d-3] QSA k_gqa_sparse_wmma_grouped_9d (LDS Q-cache) 0-bit-diff vs 7b & ref\n");
    Rng r(0x9D03ULL);
    const GqaDims gd{};
    const size_t nq = gd.num_q_heads, HD = gd.head_dim;
    const uint32_t max_pages = 32u;
    const auto kinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    const auto vinit = rand_bf16(r, size_t(2u) * max_pages * kPageElems, 1.0);
    KvDev kv = make_kv(2, max_pages, &kinit, &vinit);

    const size_t T = 192u;
    const std::vector<int32_t> cu = {0, 48, 192};
    std::vector<int32_t> pos(T), slot(T), cnt(T, 0), sel(T * kSelStride, 0);
    for (size_t t = 0; t < T; ++t) {
        const bool s1 = (t >= 48u);
        slot[t] = s1 ? 1 : 0;
        if (!s1) {
            const int32_t pcur = int32_t(2000u + t);
            pos[t] = pcur;
            cnt[t] = pcur + 1;
            for (int32_t k = 0; k <= pcur; ++k) sel[t * kSelStride + size_t(k)] = k;
        } else {
            const int32_t pcur = int32_t(2500u + (t - 48u));
            pos[t] = pcur;
            std::vector<int32_t> lst;
            for (int32_t b = int32_t((t % 3u) * 16u); b + 15 <= pcur && lst.size() + 32u < kSelStride; b += 48) {
                for (int32_t j = 0; j < 16; ++j) lst.push_back(b + j);
            }
            if (2400 + 3 < pcur && lst.size() + 8u < kSelStride) {
                for (int32_t j = 0; j < 4; ++j) lst.push_back(2400 + j);
            }
            if (2451 < pcur && lst.size() + 4u < kSelStride) lst.push_back(2451);
            lst.push_back(pcur);
            std::sort(lst.begin(), lst.end());
            lst.erase(std::unique(lst.begin(), lst.end()), lst.end());
            cnt[t] = int32_t(lst.size());
            std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<std::ptrdiff_t>(t * kSelStride));
        }
    }
    const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
    auto b = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
    auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
    auto dref = dalloc(T * nq * HD * 2u), d7b = dalloc(T * nq * HD * 2u), d9d = dalloc(T * nq * HD * 2u);
    auto dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));

    CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            uint32_t(kSelStride), dref.view()));
    gqa_wmma_set_9d_qcache_override_for_test(0);
    gqa_wmma_set_9c_sq_lds_override_for_test(0);
    gqa_wmma_set_7b_opt_override_for_test(1);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        uint32_t(kSelStride), d7b.view(), dws.view(), false));
    gqa_wmma_set_7b_opt_override_for_test(-1);
    gqa_wmma_set_9d_qcache_override_for_test(1);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                        uint32_t(kSelStride), d9d.view(), dws.view(), false));
    sync();
    gqa_wmma_set_9d_qcache_override_for_test(-1);
    gqa_wmma_set_9c_sq_lds_override_for_test(-1);

    const auto vref = dl<uint16_t>(dref.view(), T * nq * HD);
    const auto v7b  = dl<uint16_t>(d7b.view(), T * nq * HD);
    const auto v9d  = dl<uint16_t>(d9d.view(), T * nq * HD);
    size_t diff_bits = 0u;
    for (size_t i = 0; i < v9d.size(); ++i) {
        if (v9d[i] != v7b[i]) ++diff_bits;
    }
    std::printf("  ok   9d qsa_9d_qcache vs 7b diff_bits=%zu\n", diff_bits);
    CHECK(diff_bits == 0u);
    check_close("9d qsa_9d_qcache vs ref", v9d, vref, 5e-3, -1);
}

void test_mhc_f16_wmma_9c_property() {
    std::printf("[9c-3] mHC Class-F FP16 WMMA (bm64 down + bm32/bm64 up) vs ref (T=192,256, wide scale)\n");
    Rng r(0x9C03ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(), dwd_i8.view(), dwd_s.view(), dwu_i8.view(),
                 dwu_s.view(), uint32_t(H), uint32_t(HC), uint32_t(LR)};

    const auto nwd = dec(nw_b);
    std::vector<float> wdf(wd_b.size()), wuf(wu_b.size()), wif(wi_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf[i] = b2f(wu_b[i]);
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);

    HipBlasLtContext& bl = gpu.dev->blaslt();
    const struct {
        uint32_t T;
        double h_std;
    } cases[] = {
        {192u, 1.5},
        {256u, 1.5},
        {256u, 200.0},
    };
    for (const auto& tc : cases) {
        const auto hF = rand_bf16(r, size_t(tc.T) * N, tc.h_std);
        auto dhF = dup(hF);
        auto wsF = dalloc(hc_class_f_workspace_bytes(tc.T));
        auto dx16 = dalloc(size_t(tc.T) * H * 2u), dinj16 = dalloc(size_t(tc.T) * HC * 4u), dxm16 = dalloc(size_t(tc.T) * H * 2u);
        auto dx0  = dalloc(size_t(tc.T) * H * 2u), dinj0  = dalloc(size_t(tc.T) * HC * 4u), dxm0  = dalloc(size_t(tc.T) * H * 2u);

        hc_set_prefill_w7_override_for_test(0);
        hc_set_f16_wmma_override_for_test(1);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhF.view(), dx16.view(), dinj16.view(), wsF.view(), tc.T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhF.view(), dxm16.view(), wsF.view(), tc.T));
        hc_set_f16_wmma_override_for_test(0);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dhF.view(), dx0.view(), dinj0.view(), wsF.view(), tc.T));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dhF.view(), dxm0.view(), wsF.view(), tc.T));
        sync();
        hc_set_f16_wmma_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);

        const auto x16 = dl<uint16_t>(dx16.view(), size_t(tc.T) * H), xm16 = dl<uint16_t>(dxm16.view(), size_t(tc.T) * H);
        const auto i16 = dl<float>(dinj16.view(), size_t(tc.T) * HC);
        const auto x0  = dl<uint16_t>(dx0.view(), size_t(tc.T) * H), xm0  = dl<uint16_t>(dxm0.view(), size_t(tc.T) * H);
        const auto i0  = dl<float>(dinj0.view(), size_t(tc.T) * HC);

        check_bits(("9c hc_f16 vs bf16 inj T=" + std::to_string(tc.T)).c_str(), i16.data(), i0.data(), size_t(tc.T) * HC * 4u);
        check_close(("9c hc_f16 vs bf16 x T=" + std::to_string(tc.T)).c_str(), x16, x0, 2e-3, -1);
        check_close(("9c hc_f16 vs bf16 xm T=" + std::to_string(tc.T)).c_str(), xm16, xm0, 2e-3, -1);

        std::vector<double> xrF, injrF;
        hc_reference(tc.T, H, HC, LR, hF, nwd, wdf, wuf, wif, xrF, injrF);
        std::vector<float> xf16(size_t(tc.T) * H), xmf16(size_t(tc.T) * H);
        size_t nonfinite = 0;
        for (size_t i = 0; i < size_t(tc.T) * H; ++i) {
            xf16[i]  = b2f(x16[i]);
            xmf16[i] = b2f(xm16[i]);
            if (!std::isfinite(xf16[i]) || !std::isfinite(xmf16[i])) ++nonfinite;
        }
        const double rx = rel_l2(xf16.data(), xrF.data(), xrF.size());
        const double rm = rel_l2(xmf16.data(), xrF.data(), xrF.size());
        std::printf("  ok   hc_f16 T=%u std=%.1f vs FP64 rel_l2: x=%.3e mixer=%.3e nonfinite=%zu\n", tc.T, tc.h_std,
                    rx, rm, nonfinite);
        CHECK(nonfinite == 0);
        CHECK(rx < 2e-3);
        CHECK(rm < 2e-3);
    }
}

// ============================================================================
// [10b-3] Opt-in FP8 E4M3 paged KV cache (`kv_fp8=true`) + BF16 WMMA + QSA + prefix roundtrip
// ============================================================================
void test_kv_fp8_10b3_property() {
    std::printf("[10b-3] Qwen4 FP8 E4M3 paged KV cache (kv_fp8=true): decode/WMMA/QSA/prefix...\n");
    Rng r(10103);
    const GqaDims gd{};
    const uint32_t T_pre = 70u, nq = gd.num_q_heads, nkv = gd.num_kv_heads, HD = gd.head_dim;

    auto make_pool = [&](bool kv_fp8) {
        Qwen4StateConfig sc;
        sc.tp                = 1;
        sc.num_slots         = 2;
        sc.max_model_len     = 256;
        sc.page_tokens       = 16;
        sc.num_pages         = 32;
        sc.spec_rows         = 0;
        sc.enable_snapshots  = true;
        sc.num_linear_layers = 1;
        sc.gdn_nk_local      = 1;
        sc.gdn_nv_local      = 1;
        sc.num_ple_layers    = 1;
        sc.ple_channels      = 8;
        sc.num_full_layers   = 1;
        sc.num_mtp_layers    = 0;
        sc.nkv_local         = nkv;
        sc.qsa_enabled       = true;
        sc.kv_fp8            = kv_fp8;
        HipDevice* devs[1]   = {gpu.dev.get()};
        std::unique_ptr<Qwen4StatePool> p;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &p));
        return p;
    };

    auto pool_bf = make_pool(false);
    auto pool_f8 = make_pool(true);
    if (!pool_bf || !pool_f8) return;
    CHECK(pool_f8->prefix_rank_bytes(T_pre) < pool_bf->prefix_rank_bytes(T_pre));
    CHECK_OK(pool_bf->allocate_slot(0));
    CHECK_OK(pool_bf->ensure_capacity(0, T_pre + 4u));
    CHECK_OK(pool_f8->allocate_slot(0));
    CHECK_OK(pool_f8->ensure_capacity(0, T_pre + 4u));
    CHECK_OK(pool_f8->allocate_slot(1));
    CHECK_OK(pool_f8->ensure_capacity(1, T_pre + 4u));

    auto qg_pre = rand_bf16(r, size_t(T_pre) * nq * 2u * HD, 1.2);
    auto k_pre  = rand_bf16(r, size_t(T_pre) * nkv * HD, 1.3);
    auto v_pre  = rand_bf16(r, size_t(T_pre) * nkv * HD, 1.1);
    // Inject extreme magnitude tokens (small & large) to stress per-(token, kv head) F32 scales.
    for (uint32_t d = 0; d < HD; ++d) {
        k_pre[5u * HD + d]  = f2b(b2f(k_pre[5u * HD + d]) * 35.0f);
        v_pre[5u * HD + d]  = f2b(b2f(v_pre[5u * HD + d]) * 35.0f);
        k_pre[19u * HD + d] = f2b(b2f(k_pre[19u * HD + d]) * 0.04f);
        v_pre[19u * HD + d] = f2b(b2f(v_pre[19u * HD + d]) * 0.04f);
    }
    const auto qw = uni_bf16(r, HD, -0.4, 0.4), kw = uni_bf16(r, HD, -0.4, 0.4);
    auto dqg = dup(qg_pre), dk = dup(k_pre), dv = dup(v_pre), dqw = dup(qw), dkw = dup(kw);
    auto dq = dalloc(size_t(T_pre) * nq * HD * 2u), dgate = dalloc(size_t(T_pre) * nq * HD * 2u);
    auto dq_f8 = dalloc(size_t(T_pre) * nq * HD * 2u), dg_f8 = dalloc(size_t(T_pre) * nq * HD * 2u);
    auto do_bf = dalloc(size_t(T_pre) * nq * HD * 2u), do_f8_wmma = dalloc(size_t(T_pre) * nq * HD * 2u);
    auto do_f8_sk = dalloc(size_t(T_pre) * nq * HD * 2u), do_f8_qsa = dalloc(size_t(T_pre) * nq * HD * 2u);
    auto dws = dalloc(gqa_attn_workspace_bytes(T_pre, gd));

    auto b_pre = make_batch({0, static_cast<int32_t>(T_pre)}, {-1}, std::vector<int32_t>(T_pre, -1), iota_i(T_pre),
                            std::vector<int32_t>(T_pre, 0));
    const PagedKvView kv_bf = pool_bf->kv(0, 0);
    const PagedKvView kv_f8 = pool_f8->kv(0, 0);
    CHECK(!kv_bf.kv_fp8 && kv_f8.kv_fp8);

    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_pre.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(),
                                          dkw.view(), kv_bf, dq.view(), dgate.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_pre.b, gd, dq.view(), dgate.view(), kv_bf, do_bf.view(),
                                        dws.view(), false));

    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_pre.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(),
                                          dkw.view(), kv_f8, dq_f8.view(), dg_f8.view()));
    // Exact dense vs BF16-WMMA FlashAttention on FP8 KV
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_pre.b, gd, dq_f8.view(), dg_f8.view(), kv_f8, do_f8_wmma.view(),
                                        dws.view(), false));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_pre.b, gd, dq_f8.view(), dg_f8.view(), kv_f8, do_f8_sk.view(),
                                        dws.view(), true));
    // Sparse QSA exact-dense list [0..pos] must match rows_exact=true split-K bit-identically
    std::vector<int32_t> sel_h(size_t(T_pre) * kSelStride, 0), cnt_h(T_pre, 0);
    for (uint32_t t = 0; t < T_pre; ++t) {
        cnt_h[t] = static_cast<int32_t>(t + 1u);
        for (uint32_t j = 0; j <= t; ++j) sel_h[size_t(t) * kSelStride + j] = static_cast<int32_t>(j);
    }
    auto dsel = dup(sel_h), dcnt = dup(cnt_h);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b_pre.b, gd, dq_f8.view(), dg_f8.view(), kv_f8, dsel.view(),
                                        dcnt.view(), static_cast<uint32_t>(kSelStride), do_f8_qsa.view(), dws.view(),
                                        true));
    sync();

    // Check zero NaNs in FP8 KV payload and verify WMMA vs BF16 KV accuracy + 0-bit-diff sparse vs dense
    const auto f8_kbytes = dl<uint8_t>(kv_f8.k, kv_f8.k.size);
    const auto f8_vbytes = dl<uint8_t>(kv_f8.v, kv_f8.v.size);
    size_t nan_bytes = 0u;
    for (uint8_t b : f8_kbytes) if ((b & 0x7Fu) == 0x7Fu) ++nan_bytes;
    for (uint8_t b : f8_vbytes) if ((b & 0x7Fu) == 0x7Fu) ++nan_bytes;
    CHECK(nan_bytes == 0u);

    const auto o_bf   = dl<uint16_t>(do_bf.view(), size_t(T_pre) * nq * HD);
    const auto o_wmma = dl<uint16_t>(do_f8_wmma.view(), size_t(T_pre) * nq * HD);
    const auto o_sk   = dl<uint16_t>(do_f8_sk.view(), size_t(T_pre) * nq * HD);
    const auto o_qsa  = dl<uint16_t>(do_f8_qsa.view(), size_t(T_pre) * nq * HD);
    check_bits("10b-3 kv_fp8 sparse_qsa == dense_splitk", o_qsa.data(), o_sk.data(), o_sk.size() * 2u);
    check_close("10b-3 kv_fp8 wmma vs splitk", o_wmma, o_sk, 5e-3, -1);
    check_close("10b-3 kv_fp8 wmma vs bf16_kv", o_wmma, o_bf, 5e-2, -1);

    // Commit T_pre tokens into pool_f8 slot 0, export -> import into slot 1, and decode pos=T_pre on both slots!
    const PleContext ple{77, 88};
    pool_f8->commit_tokens(0, T_pre, ple);
    pool_bf->commit_tokens(0, T_pre, ple);
    std::vector<uint8_t> px_bytes;
    CHECK_OK(pool_f8->export_slot_prefix(0, 0, gpu.stage, &px_bytes));
    CHECK(px_bytes.size() == pool_f8->prefix_rank_bytes(T_pre));
    CHECK_OK(pool_f8->import_slot_prefix(1, 0, T_pre, ple, gpu.stage, px_bytes));

    const auto qg1 = rand_bf16(r, nq * 2u * HD, 1.2), k1 = rand_bf16(r, nkv * HD, 1.2), v1 = rand_bf16(r, nkv * HD, 1.2);
    auto dqg1 = dup(qg1), dk1 = dup(k1), dv1 = dup(v1);
    auto dq0 = dalloc(nq * HD * 2u), dg0 = dalloc(nq * HD * 2u), do0 = dalloc(nq * HD * 2u);
    auto dq1 = dalloc(nq * HD * 2u), dg1 = dalloc(nq * HD * 2u), do1 = dalloc(nq * HD * 2u);
    auto do1_bf = dalloc(nq * HD * 2u);
    auto b_dec0 = make_batch({0, 1}, {0}, {0}, {static_cast<int32_t>(T_pre)}, {0});
    auto b_dec1 = make_batch({0, 1}, {1}, {1}, {static_cast<int32_t>(T_pre)}, {1});
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_dec0.b, gd, dqg1.view(), dk1.view(), dv1.view(), dqw.view(),
                                          dkw.view(), kv_bf, dq0.view(), dg0.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_dec0.b, gd, dq0.view(), dg0.view(), kv_bf, do1_bf.view(),
                                        dws.view(), true));
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_dec0.b, gd, dqg1.view(), dk1.view(), dv1.view(), dqw.view(),
                                          dkw.view(), kv_f8, dq0.view(), dg0.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_dec0.b, gd, dq0.view(), dg0.view(), kv_f8, do0.view(),
                                        dws.view(), true));
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_dec1.b, gd, dqg1.view(), dk1.view(), dv1.view(), dqw.view(),
                                          dkw.view(), kv_f8, dq1.view(), dg1.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_dec1.b, gd, dq1.view(), dg1.view(), kv_f8, do1.view(),
                                        dws.view(), true));
    sync();
    const auto dec0 = dl<uint16_t>(do0.view(), nq * HD), dec1 = dl<uint16_t>(do1.view(), nq * HD);
    const auto dec_bf = dl<uint16_t>(do1_bf.view(), nq * HD);
    check_bits("10b-3 kv_fp8 prefix_import decode 0-bit-diff", dec0.data(), dec1.data(), dec0.size() * 2u);
    check_close("10b-3 kv_fp8 decode vs bf16_kv", dec0, dec_bf, 5e-2, -1);
    std::printf("  ok   kv_fp8 T=%u+1 decode/WMMA/QSA/prefix passed (bytes=%zu vs bf16=%zu)\n", T_pre,
                static_cast<size_t>(pool_f8->prefix_rank_bytes(T_pre)),
                static_cast<size_t>(pool_bf->prefix_rank_bytes(T_pre)));
}

// [11-1] Opt-in symmetric INT8 paged KV cache (`kv_q8=true`): BF16 parity, WMMA/QSA/ref dispatch, exact codec, prefix.
void test_kv_q8_11_1_property() {
    std::printf("[11-1] Qwen4 symmetric INT8 paged KV cache (kv_q8=true)...\n");
    constexpr double kQ8VsBf16RelL2 = 2e-2;
    Rng r(11101);
    const GqaDims gd{};
    const uint32_t T_pre = 70u, nq = gd.num_q_heads, nkv = gd.num_kv_heads, HD = gd.head_dim;

    auto make_cfg = [&](bool fp8, bool q8) {
        Qwen4StateConfig sc;
        sc.tp = 1; sc.num_slots = 2; sc.max_model_len = 256; sc.page_tokens = 16; sc.num_pages = 32;
        sc.spec_rows = 0; sc.enable_snapshots = true;
        sc.num_linear_layers = 1; sc.gdn_nk_local = 1; sc.gdn_nv_local = 1;
        sc.num_ple_layers = 1; sc.ple_channels = 8; sc.num_full_layers = 1; sc.num_mtp_layers = 0;
        sc.nkv_local = nkv; sc.qsa_enabled = true;
        sc.kv_fp8 = fp8; sc.kv_q8 = q8;
        return sc;
    };
    HipDevice* devs[1] = {gpu.dev.get()};
    auto make_pool = [&](bool fp8, bool q8) {
        std::unique_ptr<Qwen4StatePool> p;
        CHECK_OK(Qwen4StatePool::create(make_cfg(fp8, q8), std::span<HipDevice* const>(devs, 1), &p));
        return p;
    };

    {
        const Qwen4StateConfig both = make_cfg(true, true);
        CHECK(!both.validate().ok());
        std::unique_ptr<Qwen4StatePool> p;
        CHECK(!Qwen4StatePool::create(both, std::span<HipDevice* const>(devs, 1), &p).ok());
    }

    auto pool_bf = make_pool(false, false);
    auto pool_f8 = make_pool(true, false);
    auto pool_q8 = make_pool(false, true);
    if (!pool_bf || !pool_f8 || !pool_q8) return;
    CHECK(pool_q8->prefix_rank_bytes(T_pre) == pool_f8->prefix_rank_bytes(T_pre));
    CHECK(pool_q8->prefix_rank_bytes(T_pre) <  pool_bf->prefix_rank_bytes(T_pre));
    CHECK(pool_q8->config().kv_is_1byte() && pool_q8->config().kv_token_layer_bytes() ==
                                                 pool_f8->config().kv_token_layer_bytes());
    CHECK_OK(pool_bf->allocate_slot(0)); CHECK_OK(pool_bf->ensure_capacity(0, T_pre + 4u));
    CHECK_OK(pool_q8->allocate_slot(0)); CHECK_OK(pool_q8->ensure_capacity(0, T_pre + 4u));
    CHECK_OK(pool_q8->allocate_slot(1)); CHECK_OK(pool_q8->ensure_capacity(1, T_pre + 4u));

    auto qg_pre = rand_bf16(r, size_t(T_pre) * nq * 2u * HD, 1.2);
    auto k_pre  = rand_bf16(r, size_t(T_pre) * nkv * HD, 1.3);
    auto v_pre  = rand_bf16(r, size_t(T_pre) * nkv * HD, 1.1);
    for (uint32_t kvh = 0; kvh < nkv; ++kvh) {           // (e) extreme magnitude V tokens: 35x and 0.04x
        for (uint32_t d = 0; d < HD; ++d) {
            auto& a = v_pre[(size_t(5u) * nkv + kvh) * HD + d];  a = f2b(b2f(a) * 35.0f);
            auto& b = v_pre[(size_t(19u) * nkv + kvh) * HD + d]; b = f2b(b2f(b) * 0.04f);
        }
    }
    const auto qw = uni_bf16(r, HD, -0.4, 0.4), kw = uni_bf16(r, HD, -0.4, 0.4);
    auto dqg = dup(qg_pre), dk = dup(k_pre), dv = dup(v_pre), dqw = dup(qw), dkw = dup(kw);
    const size_t on = size_t(T_pre) * nq * HD * 2u;
    auto dq_bf = dalloc(on), dg_bf = dalloc(on), dq_q8 = dalloc(on), dg_q8 = dalloc(on);
    auto do_bf_sk = dalloc(on), do_q8_sk = dalloc(on), do_q8_wmma = dalloc(on);
    auto do_q8_qsa = dalloc(on), do_q8_qsa_wmma = dalloc(on), do_q8_ref = dalloc(on);
    auto dws = dalloc(gqa_attn_workspace_bytes(T_pre, gd));

    auto b_pre = make_batch({0, static_cast<int32_t>(T_pre)}, {-1}, std::vector<int32_t>(T_pre, -1), iota_i(T_pre),
                            std::vector<int32_t>(T_pre, 0));
    const PagedKvView kv_bf = pool_bf->kv(0, 0);
    const PagedKvView kv_q8 = pool_q8->kv(0, 0);
    CHECK(!kv_bf.kv_q8 && kv_q8.kv_q8 && !kv_q8.kv_fp8);

    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_pre.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                          kv_bf, dq_bf.view(), dg_bf.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_pre.b, gd, dq_bf.view(), dg_bf.view(), kv_bf, do_bf_sk.view(),
                                        dws.view(), true));
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_pre.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                          kv_q8, dq_q8.view(), dg_q8.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_pre.b, gd, dq_q8.view(), dg_q8.view(), kv_q8, do_q8_wmma.view(),
                                        dws.view(), false));                       // Class F BF16 WMMA
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_pre.b, gd, dq_q8.view(), dg_q8.view(), kv_q8, do_q8_sk.view(),
                                        dws.view(), true));                        // split-K
    CHECK_OK(launch_gqa_dense_attn_gate_ref(*gpu.st, b_pre.b, gd, dq_q8.view(), dg_q8.view(), kv_q8,
                                            do_q8_ref.view()));                    // k_gqa_attn_ref<2>
    std::vector<int32_t> sel_h(size_t(T_pre) * kSelStride, 0), cnt_h(T_pre, 0);
    for (uint32_t t = 0; t < T_pre; ++t) {
        cnt_h[t] = static_cast<int32_t>(t + 1u);
        for (uint32_t j = 0; j <= t; ++j) sel_h[size_t(t) * kSelStride + j] = static_cast<int32_t>(j);
    }
    auto dsel = dup(sel_h), dcnt = dup(cnt_h);
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b_pre.b, gd, dq_q8.view(), dg_q8.view(), kv_q8, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), do_q8_qsa.view(), dws.view(), true));
    CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b_pre.b, gd, dq_q8.view(), dg_q8.view(), kv_q8, dsel.view(), dcnt.view(),
                                        static_cast<uint32_t>(kSelStride), do_q8_qsa_wmma.view(), dws.view(), false));
    sync();

    const size_t on_el = size_t(T_pre) * nq * HD;
    const auto o_bf = dl<uint16_t>(do_bf_sk.view(), on_el), o_sk = dl<uint16_t>(do_q8_sk.view(), on_el);
    const auto o_wm = dl<uint16_t>(do_q8_wmma.view(), on_el), o_ref = dl<uint16_t>(do_q8_ref.view(), on_el);
    const auto o_qs = dl<uint16_t>(do_q8_qsa.view(), on_el), o_qw = dl<uint16_t>(do_q8_qsa_wmma.view(), on_el);

    // (a) Q8 vs BF16 KV
    {
        const auto da = dec(o_sk), db = dec(o_bf);
        const double rel = rel_l2(da.data(), db.data(), da.size());
        std::printf("  info kv_q8 vs bf16_kv rel_l2=%.3e (bound %.1e)\n", rel, kQ8VsBf16RelL2);
        CHECK(rel < kQ8VsBf16RelL2);
    }
    // (b) wmma vs splitk (+ sparse-WMMA + ref)
    check_close("11-1 kv_q8 wmma vs splitk", o_wm, o_sk, 5e-3, -1);
    check_close("11-1 kv_q8 sparse_wmma vs splitk", o_qw, o_sk, 5e-3, -1);
    check_close("11-1 kv_q8 ref vs splitk", o_ref, o_sk, 5e-3, -1);
    // (c) QSA exact-dense: all-selected sparse list == dense split-K, 0-bit-diff
    check_bits("11-1 kv_q8 sparse_qsa == dense_splitk", o_qs.data(), o_sk.data(), o_sk.size() * 2u);

    // ---- exact codec + (e) extreme 35x / 0.04x magnitude check ----
    {
        const auto pt  = dl<int32_t>(kv_q8.page_table, kv_q8.page_table.size / 4u);
        const auto ptb = dl<int32_t>(kv_bf.page_table, kv_bf.page_table.size / 4u);
        const auto kq  = dl<uint8_t>(kv_q8.k, kv_q8.k.size), vq = dl<uint8_t>(kv_q8.v, kv_q8.v.size);
        const auto ksc = dl<float>(kv_q8.k_scales, kv_q8.k_scales.size / 4u);
        const auto vsc = dl<float>(kv_q8.v_scales, kv_q8.v_scales.size / 4u);
        const auto kbf = dl<uint16_t>(kv_bf.k, kv_bf.k.size / 2u);
        const uint64_t sc_stride = kv_q8.scale_page_stride_bytes / 4u;
        size_t v_code_bad = 0, v_scale_bad = 0, k_err_bad = 0, k_peak_bad = 0, neg128 = 0, v_peak_bad = 0;
        std::vector<float> v_scale_by_tok(T_pre, 0.0f);
        for (uint32_t t = 0; t < T_pre; ++t) {
            for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
                const uint32_t row = t % kv_q8.page_tokens;
                const uint64_t pg = uint64_t(pt[t / kv_q8.page_tokens]);
                const size_t   boff = size_t(pg * kv_q8.page_stride_bytes + (uint64_t(row) * nkv + kvh) * HD);
                const size_t   sidx = size_t(pg * sc_stride + uint64_t(row) * nkv + kvh);
                const uint64_t pgb  = uint64_t(ptb[t / kv_bf.page_tokens]);
                const size_t   boff_bf = size_t((pgb * kv_bf.page_stride_bytes) / 2u + (uint64_t(row) * nkv + kvh) * HD);
                float amax = 0.0f;
                for (uint32_t d = 0; d < HD; ++d) {
                    const float x = b2f(v_pre[(size_t(t) * nkv + kvh) * HD + d]);
                    if (std::isfinite(x)) amax = std::fmax(amax, std::fabs(x));
                }
                const float sc_ref = std::fmax(amax * (1.0f / 127.0f), 1.0e-12f);
                if (std::memcmp(&sc_ref, &vsc[sidx], 4u) != 0) ++v_scale_bad;
                if (kvh == 0) v_scale_by_tok[t] = vsc[sidx];
                int vpeak = 0;
                for (uint32_t d = 0; d < HD; ++d) {
                    float x = b2f(v_pre[(size_t(t) * nkv + kvh) * HD + d]);
                    if (!std::isfinite(x)) x = 0.0f;
                    const float q = std::fmin(127.0f, std::fmax(-127.0f, x / sc_ref));
                    const int8_t c_ref = static_cast<int8_t>(std::nearbyint(q));
                    if (static_cast<uint8_t>(c_ref) != vq[boff + d]) ++v_code_bad;
                    vpeak = std::max(vpeak, std::abs(int(static_cast<int8_t>(vq[boff + d]))));
                    if (vq[boff + d] == 0x80u) ++neg128;
                }
                if (vpeak != 127) ++v_peak_bad;
                int kpeak = 0;
                for (uint32_t d = 0; d < HD; ++d) {
                    const int8_t c = static_cast<int8_t>(kq[boff + d]);
                    if (kq[boff + d] == 0x80u) ++neg128;
                    kpeak = std::max(kpeak, std::abs(int(c)));
                    const float err = std::fabs(float(c) * ksc[sidx] - b2f(kbf[boff_bf + d]));
                    if (!(err <= 0.5f * ksc[sidx] * 1.0001f + 1e-30f)) ++k_err_bad;
                }
                if (kpeak != 127) ++k_peak_bad;
            }
        }
        CHECK(v_code_bad == 0u && v_scale_bad == 0u && k_err_bad == 0u && k_peak_bad == 0u && v_peak_bad == 0u && neg128 == 0u);
        const float typ = v_scale_by_tok[0];
        CHECK(v_scale_by_tok[5] > 20.0f * typ);
        CHECK(v_scale_by_tok[19] < 0.1f * typ && v_scale_by_tok[19] > 0.0f);
        size_t nz19 = 0;
        {
            const uint64_t pg = uint64_t(pt[19 / kv_q8.page_tokens]);
            const size_t   boff = size_t(pg * kv_q8.page_stride_bytes + uint64_t(19 % kv_q8.page_tokens) * nkv * HD);
            for (uint32_t d = 0; d < HD; ++d) nz19 += (vq[boff + d] != 0u);
        }
        CHECK(nz19 >= 100u);
    }

    // (d) prefix export -> import into slot 1, then decode pos = T_pre on both slots: 0-bit-diff
    const PleContext ple{77, 88};
    pool_q8->commit_tokens(0, T_pre, ple);
    pool_bf->commit_tokens(0, T_pre, ple);
    std::vector<uint8_t> px;
    CHECK_OK(pool_q8->export_slot_prefix(0, 0, gpu.stage, &px));
    CHECK(px.size() == pool_q8->prefix_rank_bytes(T_pre));
    CHECK_OK(pool_q8->import_slot_prefix(1, 0, T_pre, ple, gpu.stage, px));

    const auto qg1 = rand_bf16(r, nq * 2u * HD, 1.2), k1 = rand_bf16(r, nkv * HD, 1.2), v1 = rand_bf16(r, nkv * HD, 1.2);
    auto dqg1 = dup(qg1), dk1 = dup(k1), dv1 = dup(v1);
    auto dq0 = dalloc(nq * HD * 2u), dg0 = dalloc(nq * HD * 2u), do0 = dalloc(nq * HD * 2u);
    auto dq1 = dalloc(nq * HD * 2u), dg1 = dalloc(nq * HD * 2u), do1 = dalloc(nq * HD * 2u);
    auto do_bf = dalloc(nq * HD * 2u);
    auto b_dec0 = make_batch({0, 1}, {0}, {0}, {static_cast<int32_t>(T_pre)}, {0});
    auto b_dec1 = make_batch({0, 1}, {1}, {1}, {static_cast<int32_t>(T_pre)}, {1});
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_dec0.b, gd, dqg1.view(), dk1.view(), dv1.view(), dqw.view(),
                                          dkw.view(), kv_bf, dq0.view(), dg0.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_dec0.b, gd, dq0.view(), dg0.view(), kv_bf, do_bf.view(), dws.view(), true));
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_dec0.b, gd, dqg1.view(), dk1.view(), dv1.view(), dqw.view(),
                                          dkw.view(), kv_q8, dq0.view(), dg0.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_dec0.b, gd, dq0.view(), dg0.view(), kv_q8, do0.view(), dws.view(), true));
    CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_dec1.b, gd, dqg1.view(), dk1.view(), dv1.view(), dqw.view(),
                                          dkw.view(), kv_q8, dq1.view(), dg1.view()));
    CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b_dec1.b, gd, dq1.view(), dg1.view(), kv_q8, do1.view(), dws.view(), true));
    sync();
    const auto dec0 = dl<uint16_t>(do0.view(), nq * HD), dec1 = dl<uint16_t>(do1.view(), nq * HD);
    const auto dec_bf = dl<uint16_t>(do_bf.view(), nq * HD);
    check_bits("11-1 kv_q8 prefix_import decode 0-bit-diff", dec0.data(), dec1.data(), dec0.size() * 2u);
    {
        const auto da = dec(dec0), db = dec(dec_bf);
        const double rel = rel_l2(da.data(), db.data(), da.size());
        std::printf("  info kv_q8 decode vs bf16_kv rel_l2=%.3e\n", rel);
        CHECK(rel < kQ8VsBf16RelL2);
    }
    std::printf("  ok   kv_q8 T=%u+1 decode/WMMA/QSA/ref/prefix/codec passed (bytes=%zu vs bf16=%zu)\n", T_pre,
                static_cast<size_t>(pool_q8->prefix_rank_bytes(T_pre)),
                static_cast<size_t>(pool_bf->prefix_rank_bytes(T_pre)));
}

// [11-2] GDN fast prefill modes 1/2 (compact scaled-FP16 W/U/P) vs launch_gdn_chunk64_prefill_ref
void test_gdn_fast_prefill_11_2_property() {
    std::printf("[11-2] GDN fast prefill modes 1/2 (compact scaled-FP16 W/U/P) vs launch_gdn_chunk64_prefill_ref\n");
    Rng r(0x11B2ULL);
    const GdnDims d{};
    const size_t nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
    constexpr size_t kMaxSeq = 2;
    constexpr uint64_t kGuard = 4096;
    auto dstate = dalloc((1u + 2u * kMaxSeq) * rec);
    const SlotStateView sv{dstate.view(), rec};
    std::vector<float> init(SZ);
    for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
    upload_bytes(dstate.view(0, rec), init.data(), rec);
    auto to_f = [](const std::vector<uint16_t>& h) {
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = b2f(h[i]);
        return f;
    };

    struct Case {
        const char* tag;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        bool mixed;
        int sub;
    };
    const Case cases[] = {
        {"T=192 normal", {0, 192}, {0}, false, 0},
        {"T=192 mixed 1e-3..1e3", {0, 192}, {-1}, true, 0},
        {"multiseq {65,127} mixed", {0, 65, 192}, {0, -1}, true, 0},
        {"T=1", {0, 1}, {0}, false, 0},
        {"T=63 odd mixed", {0, 63}, {-1}, true, 0},
        {"T=192 sub=64 mixed (carry)", {0, 192}, {0}, true, 64},
        {"T=200 sub=128 (tail slice)", {0, 200}, {0}, false, 128},
    };
    for (const auto& tc : cases) {
        const size_t T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        GdnIn in = gdn_gen(r, T, d);
        if (tc.mixed) {
            for (size_t t = 0; t < T; ++t) {
                const float qs = ((t & 1u) != 0u) ? 1e3f : 1e-3f;
                const float vs = ((t & 2u) != 0u) ? 1e3f : 1e-3f;
                for (size_t c = 0; c < ROW; ++c) {
                    in.q[t * ROW + c] *= qs;
                    in.v[t * ROW + c] *= vs;
                }
            }
        }
        const GdnDev dv = gdn_upload(in);
        auto make = [&](size_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(rec0 + s);
            return make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto b_ref = make(1u), b_chk = make(1u + kMaxSeq);
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto o_ref = dalloc(T * orow), o_chk = dalloc(T * orow);

        CHECK_OK(gdn_run(&launch_gdn_chunk64_prefill_ref, b_ref, d, dv, 0, T, sv, o_ref, 0));
        sync();
        const auto f_ref = to_f(dl<uint16_t>(o_ref.view(), T * ROW));
        std::vector<std::vector<float>> s_ref(ns);
        for (size_t s = 0; s < ns; ++s) s_ref[s] = dl<float>(dstate.view((1u + s) * rec, rec), SZ);

        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto ws = dalloc(wsb + kGuard, false);
        for (const int mode : {1, 2}) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb + kGuard));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuard), 0xA5, kGuard));
            gdn_wmma_set_fast_prefill_override_for_test(mode);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b_chk.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                dv.g.view(0, T * brow), sv, o_chk.view(0, T * orow), ws.view(0, wsb)));
            sync();
            gdn_wmma_set_fast_prefill_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);

            std::vector<uint8_t> guard(kGuard);
            download_bytes(ws.view(wsb, kGuard), guard.data(), kGuard);
            const bool guard_ok = std::all_of(guard.begin(), guard.end(), [](uint8_t b) { return b == 0xA5u; });

            const auto f_chk = to_f(dl<uint16_t>(o_chk.view(), T * ROW));
            size_t nonfinite = 0;
            for (const float x : f_chk) nonfinite += std::isfinite(x) ? 0u : 1u;
            const double ro = rel_l2(f_chk.data(), f_ref.data(), f_ref.size());
            double worst_row = 0.0;
            for (size_t row = 0; row < T * nv; ++row) {
                double num = 0.0, den = 0.0;
                for (size_t x = 0; x < HD; ++x) {
                    const double a = f_chk[row * HD + x], b = f_ref[row * HD + x];
                    num += (a - b) * (a - b);
                    den += b * b;
                }
                if (den > 0.0) worst_row = std::max(worst_row, std::sqrt(num / den));
            }
            double rs = 0.0;
            for (size_t s = 0; s < ns; ++s) {
                const auto sc = dl<float>(dstate.view((1u + kMaxSeq + s) * rec, rec), SZ);
                for (const float x : sc) nonfinite += std::isfinite(x) ? 0u : 1u;
                rs = std::max(rs, rel_l2(sc.data(), s_ref[s].data(), SZ));
            }
            const bool pass = nonfinite == 0 && guard_ok && ro < 2e-3 && rs < 5e-4;
            std::printf("  %s mode=%d %-28s o_rel_l2=%.3e s_rel_l2=%.3e worst_row=%.3e nonfinite=%zu guard=%s\n",
                        pass ? "ok  " : "FAIL", mode, tc.tag, ro, rs, worst_row, nonfinite, guard_ok ? "ok" : "OVERRUN");
            CHECK(nonfinite == 0);
            CHECK(guard_ok);
            CHECK(ro < 2e-3);
            CHECK(rs < 5e-4);
        }
    }
    gdn_wmma_set_fast_prefill_override_for_test(-1);
    gdn_wmma_set_subchunk_override_for_test(-1);
}

// ============================================================================
// [12-3] / [12-7] Fused hc_write + hc_read: 0-bit-diff vs the unfused launch_hc_write + launch_hc_read for
// T = 1..8 and 16, BF16 and F32 `y`, over two chained steps (step 2 consumes the residual / gains step 1 left), for
// BOTH fused modes: 1 = [12-7] split (k_hc_write_norm_x: write + RMSNorm once -> unfused vec16 down / up + mix,
// the default) and 2 = [12-3] legacy (k_hc_write_norm_down_x_i8 + up_mix commit). Also the knob-off and
// unsupported-T / unsupported-order fallbacks.
// ============================================================================
void test_hc_fuse_write_norm_12_3_property() {
    std::printf("[12-3/12-7] mHC fused hc_write + RMSNorm (modes 1, 2; T=1..8,16; BF16 / F32 y) 0-bit-diff vs unfused\n");
    Rng          r(0x1203ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights hw{dnw.view(), dwd.view(), dwu.view(), dwi.view(),
                       dwd_i8.view(), dwd_s.view(), dwu_i8.view(), dwu_s.view(),
                       uint32_t(H), uint32_t(HC), uint32_t(LR)};

    hc_set_wmma_exact_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);

    // One side of the A/B: two chained write + read steps on its own h / inj / x / workspace; outputs after each step.
    struct StepOut {
        std::vector<uint16_t> h, x;
        std::vector<float>    inj, hn, dws;
    };
    struct Inputs {
        std::vector<uint16_t> h0;
        std::vector<float>    inj0;
        DeviceBuffer          y[2];  // step 1 / step 2 write operands
        Q4DType               ydt = Q4DType::BF16;
    };
    const auto make_inputs = [&](uint32_t T, bool y_bf16) {
        Inputs in;
        in.h0  = rand_bf16(r, size_t(T) * N, 1.5);
        in.ydt = y_bf16 ? Q4DType::BF16 : Q4DType::F32;
        in.inj0.resize(size_t(T) * HC);
        for (auto& v : in.inj0) v = static_cast<float>(r.sym(1.5));
        for (auto& dy : in.y) {
            if (y_bf16) {
                dy = dup(rand_bf16(r, size_t(T) * H, 1.0));
            } else {
                std::vector<float> yf(size_t(T) * H);
                for (auto& v : yf) v = static_cast<float>(r.gauss());
                dy = dup(yf);
            }
        }
        return in;
    };
    // `fused`: launch_hc_write_read (override decides whether it really fuses); else the explicit unfused pair.
    const auto run_side = [&](const Inputs& in, uint32_t T, bool fused, bool expect_supported, StepOut out[2]) {
        auto dh = dup(in.h0), dinj = dup(in.inj0);
        auto dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        for (int step = 0; step < 2; ++step) {
            if (fused) {
                CHECK(hc_write_read_supported(hw, dh.view(), in.y[step].view(), in.ydt, dinj.view(), dx.view(),
                                              ws.view(), T) == expect_supported);
                CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), in.y[step].view(), in.ydt, dinj.view(),
                                              dx.view(), ws.view(), T));
            } else {
                CHECK_OK(launch_hc_write(*gpu.st, dh.view(), in.y[step].view(), in.ydt, dinj.view(), T));
                CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
            }
            sync();
            out[step].h   = dl<uint16_t>(dh.view(), size_t(T) * N);
            out[step].x   = dl<uint16_t>(dx.view(), size_t(T) * H);
            out[step].inj = dl<float>(dinj.view(), size_t(T) * HC);
            out[step].hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
            out[step].dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
        }
    };
    const auto compare = [&](const std::string& tag, uint32_t T, const StepOut a[2], const StepOut b[2]) {
        for (int step = 0; step < 2; ++step) {
            const std::string t = tag + " step=" + std::to_string(step + 1);
            check_bits((t + " h").c_str(), a[step].h.data(), b[step].h.data(), size_t(T) * N * 2u);
            check_bits((t + " hn").c_str(), a[step].hn.data(), b[step].hn.data(), size_t(T) * N * 4u);
            check_bits((t + " dws").c_str(), a[step].dws.data(), b[step].dws.data(), size_t(T) * LR * 4u);
            check_bits((t + " inj").c_str(), a[step].inj.data(), b[step].inj.data(), size_t(T) * HC * 4u);
            check_bits((t + " x").c_str(), a[step].x.data(), b[step].x.data(), size_t(T) * H * 2u);
        }
    };

    // mode 1 = [12-7] split (default), mode 2 = [12-3] legacy 3-in-1.
    for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
        for (const bool y_bf16 : {true, false}) {
            const Inputs in = make_inputs(T, y_bf16);
            StepOut      ref[2];
            hc_set_fuse_write_norm_override_for_test(0);
            run_side(in, T, /*fused=*/false, false, ref);
            // The write must actually change the residual (guards against a vacuous pass on untouched buffers).
            CHECK(std::memcmp(ref[0].h.data(), in.h0.data(), size_t(T) * N * 2u) != 0);
            CHECK(std::memcmp(ref[1].h.data(), ref[0].h.data(), size_t(T) * N * 2u) != 0);
            CHECK(std::memcmp(ref[0].inj.data(), in.inj0.data(), size_t(T) * HC * 4u) != 0);
            for (const int mode : {1, 2}) {
                const std::string tag = "12-7 hc_fuse mode=" + std::to_string(mode) + " T=" + std::to_string(T) +
                                        (y_bf16 ? " y=bf16" : " y=f32");
                StepOut fus[2];
                hc_set_fuse_write_norm_override_for_test(mode);
                run_side(in, T, /*fused=*/true, /*expect_supported=*/true, fus);
                compare(tag, T, ref, fus);
            }
        }
    }

    // Fallbacks of launch_hc_write_read stay bit-identical to the unfused pair: knob off (T = 4), T > 16 (T = 17,
    // not fusable), and the vec16 order disabled (the unfused dispatch then uses another reduction order, so neither
    // fused path may be taken).
    {
        const Inputs in4 = make_inputs(4u, true);
        StepOut      ref[2], fb[2];
        hc_set_fuse_write_norm_override_for_test(0);
        run_side(in4, 4u, false, false, ref);
        run_side(in4, 4u, true, /*expect_supported=*/false, fb);
        compare("12-7 hc_fuse knob=0 T=4", 4u, ref, fb);

        const Inputs in17 = make_inputs(17u, false);
        StepOut      ref17[2];
        run_side(in17, 17u, false, false, ref17);
        for (const int mode : {1, 2}) {
            StepOut fb17[2];
            hc_set_fuse_write_norm_override_for_test(mode);
            run_side(in17, 17u, true, /*expect_supported=*/false, fb17);
            compare("12-7 hc_fuse mode=" + std::to_string(mode) + " T=17 fallback", 17u, ref17, fb17);
        }

        const Inputs in1 = make_inputs(1u, false);
        StepOut      ref1[2];
        hc_set_t1_vec16_override_for_test(0);
        hc_set_fuse_write_norm_override_for_test(0);
        run_side(in1, 1u, false, false, ref1);
        for (const int mode : {1, 2}) {
            StepOut fb1[2];
            hc_set_fuse_write_norm_override_for_test(mode);
            run_side(in1, 1u, true, /*expect_supported=*/false, fb1);
            compare("12-7 hc_fuse mode=" + std::to_string(mode) + " vec16=0 T=1 fallback", 1u, ref1, fb1);
        }
        hc_set_t1_vec16_override_for_test(1);

        // T >= 2 with the 4-token tiling off: the unfused up + mix is not the mt_vec16 kernel -> not fusable.
        const Inputs in3 = make_inputs(3u, true);
        StepOut      ref3[2];
        hc_set_x_mtile_override_for_test(0);
        hc_set_fuse_write_norm_override_for_test(0);
        run_side(in3, 3u, false, false, ref3);
        for (const int mode : {1, 2}) {
            StepOut fb3[2];
            hc_set_fuse_write_norm_override_for_test(mode);
            run_side(in3, 3u, true, /*expect_supported=*/false, fb3);
            compare("12-7 hc_fuse mode=" + std::to_string(mode) + " mtile=0 T=3 fallback", 3u, ref3, fb3);
        }
    }

    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);
    std::printf("  ok   hc_write_read fused (modes 1, 2) == unfused (h, hn, dws, inj, x) T in {1..8,16}, BF16 / F32 y, "
                "2 chained steps\n");
}

// ============================================================================
// [12-8] Native EXL3-INT8 `int8_w32` mHC mix weights (I8 + one F16 scale per 32 columns of a row) on the `sudot4`
// Class X kernels (k_hc_norm_w32_x -> k_hc_down_w32 -> k_hc_up_mix_w32):
//   * vs an FP64 reference on the EXACT checkpoint weights f16(scale) * q (hn, the 16-bit activation codes, d, inj, x);
//   * vs the BF16-dequantized HcWeights on the exact BF16 kernels and on the per-row INT8 shadow kernels (the
//     pre-[12-8] pipeline), with inj / hn bit-identical;
//   * rows_exact: row t of an R-row launch == the T = 1 launch of that row (read, mixer), R up to 33;
//   * fused hc_write + read (launch_hc_write_read, T = 1, 4, 8, 16, BF16 & F32 y, two chained steps) == the unfused
//     pair, and h / inj == the shadow path's;
//   * MAGNETO_Q4_HC_INT8_DIRECT A/B (override 0 == the shadow dispatch bit for bit);
//   * launch_hc_quantize_w32 (MAGNETO_Q4_HC_QUANT_Q8) vs its CPU definition, then end to end;
//   * MAGNETO_Q4_HC_NORM_X: the k_rmsnorm replacement of the shadow / BF16 collapse is 0-bit-diff.
// ============================================================================
// IEEE binary16 <-> FP32 (RNE), host side.
float h2f(uint16_t h) {
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    double         v;
    if (e == 0u) v = std::ldexp(static_cast<double>(m), -24);
    else if (e == 31u) v = (m != 0u) ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    else v = std::ldexp(static_cast<double>(m | 0x400u), static_cast<int>(e) - 25);
    return static_cast<float>((h & 0x8000u) ? -v : v);
}
uint16_t f2h(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const double   a    = std::fabs(static_cast<double>(f));
    if (!(a == a)) return static_cast<uint16_t>(sign | 0x7E00u);
    if (a >= 65520.0) return static_cast<uint16_t>(sign | 0x7C00u);
    if (a == 0.0) return sign;
    int ex = 0;
    (void)std::frexp(a, &ex);
    ex -= 1;                                           // floor(log2(a))
    if (ex < -14) ex = -14;                            // subnormal range: fixed quantum 2^-24
    const double r = std::nearbyint(std::ldexp(a, 10 - ex));  // RNE; [1024, 2048] normal, [0, 1024] subnormal
    if (ex == -14 && r < 1024.0) return static_cast<uint16_t>(sign | static_cast<uint16_t>(r));
    uint32_t mant = static_cast<uint32_t>(r);
    int      be   = ex + 15;
    if (mant == 2048u) {
        mant = 1024u;
        ++be;
    }
    if (be >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(be) << 10) | (mant - 1024u));
}

struct HcRefEx {
    std::vector<double> hn, d, x, inj;  // [T, hc*H], [T, LR], [T, H], [T, hc]
};
// hc_reference with the intermediates kept (FP64; `wd` / `wu` / `wi` are the exact FP32 weight values).
void hc_reference_ex(size_t T, size_t H, size_t HC, size_t LR, const std::vector<uint16_t>& h,
                     const std::vector<double>& nw, const std::vector<float>& wd, const std::vector<float>& wu,
                     const std::vector<float>& wi, HcRefEx& o) {
    const size_t N = HC * H;
    o.hn.assign(T * N, 0.0);
    o.d.assign(T * LR, 0.0);
    o.x.assign(T * H, 0.0);
    o.inj.assign(T * HC, 0.0);
    std::vector<double> tmp(H), a(N);
    for (size_t t = 0; t < T; ++t) {
        double* hn = &o.hn[t * N];
        for (size_t s = 0; s < HC; ++s) {
            for (size_t i = 0; i < H; ++i) tmp[i] = static_cast<double>(b2f(h[(t * HC + s) * H + i]));
            rms0c(tmp.data(), nw.data() + s * H, H, hn + s * H);
        }
        for (size_t j = 0; j < LR; ++j) {
            double acc = 0;
            for (size_t i = 0; i < N; ++i) acc += static_cast<double>(wd[j * N + i]) * hn[i];
            o.d[t * LR + j] = silu(acc / static_cast<double>(HC));
        }
        for (size_t i = 0; i < N; ++i) {
            double acc = 0;
            for (size_t j = 0; j < LR; ++j) acc += static_cast<double>(wu[i * LR + j]) * o.d[t * LR + j];
            a[i] = sigm(acc);
        }
        for (size_t i = 0; i < H; ++i) {
            double acc = 0;
            for (size_t s = 0; s < HC; ++s) acc += a[s * H + i] * hn[s * H + i];
            o.x[t * H + i] = acc / static_cast<double>(HC);
        }
        for (size_t s = 0; s < HC; ++s) {
            double acc = 0;
            for (size_t i = 0; i < N; ++i) acc += static_cast<double>(wi[s * N + i]) * hn[i];
            o.inj[t * HC + s] = 2.0 * sigm(acc / static_cast<double>(HC));
        }
    }
}

void test_hc_int8_w32_12_8_property() {
    std::printf("[12-8] mHC native int8_w32 (sudot4 + group-32 F16 scales): read / mixer / fused write, T=1..33, "
                "BF16 & F32 y; INT8_DIRECT A/B; quantize_w32; norm_x\n");
    Rng          r(0x1208ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H, G = kQ4HcW32Group;

    // ---- native int8_w32 weights exactly as a checkpoint stores them ----
    const auto make_w32 = [&](size_t rows, size_t cols, double target_std, std::vector<int8_t>& q,
                              std::vector<uint16_t>& sc) {
        q.resize(rows * cols);
        sc.resize(rows * cols / G);
        for (auto& v : q) v = static_cast<int8_t>(static_cast<int32_t>(r.below(255u)) - 127);
        for (size_t i = 0; i < q.size(); i += 4099u) q[i] = static_cast<int8_t>(-128);  // legal two's complement I8
        for (auto& s : sc) s = f2h(static_cast<float>(target_std / 73.0 * (0.25 + 1.5 * r.uni())));
    };
    // w[r, c] = f16(scale[r, c / 32]) * q[r, c]: exact in FP32 (11-bit x 8-bit significands).
    const auto deq_f32 = [&](const std::vector<int8_t>& q, const std::vector<uint16_t>& sc) {
        std::vector<float> w(q.size());
        for (size_t i = 0; i < q.size(); ++i) w[i] = h2f(sc[i / G]) * static_cast<float>(q[i]);
        return w;
    };
    const auto to_bf16 = [](const std::vector<float>& w) {
        std::vector<uint16_t> b(w.size());
        for (size_t i = 0; i < w.size(); ++i) b[i] = f2b(w[i]);
        return b;
    };
    {   // host F16 helpers: round trip on every finite bit pattern
        size_t bad = 0;
        for (uint32_t b = 0; b < 0x10000u; ++b) {
            if (((b >> 10) & 0x1Fu) == 31u) continue;
            bad += (f2h(h2f(static_cast<uint16_t>(b))) != static_cast<uint16_t>(b)) ? 1u : 0u;
        }
        CHECK(bad == 0);
    }

    std::vector<int8_t>   qd, qu;
    std::vector<uint16_t> sd, su;
    make_w32(LR, N, 3.0 / std::sqrt(static_cast<double>(N)), qd, sd);
    make_w32(N, LR, 3.0 / std::sqrt(static_cast<double>(LR)), qu, su);
    const auto wdf = deq_f32(qd, sd), wuf = deq_f32(qu, su);  // exact checkpoint weights
    const auto wd_b = to_bf16(wdf), wu_b = to_bf16(wuf);      // the loader's BF16 dequantization
    std::vector<float> wdf_b(wd_b.size()), wuf_b(wu_b.size());
    for (size_t i = 0; i < wd_b.size(); ++i) wdf_b[i] = b2f(wd_b[i]);
    for (size_t i = 0; i < wu_b.size(); ++i) wuf_b[i] = b2f(wu_b[i]);
    const auto nw_b = uni_bf16(r, N, -0.5, 1.0);
    const auto wi_b = rand_bf16(r, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto nwd  = dec(nw_b);
    std::vector<float> wif(wi_b.size());
    for (size_t i = 0; i < wi_b.size(); ++i) wif[i] = b2f(wi_b[i]);

    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dqd = dup(qd), dsd = dup(sd), dqu = dup(qu), dsu = dup(su);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();

    HcWeights hw_bf;  // BF16 dequantization only (exact BF16 Class X kernels)
    hw_bf.norm_w = dnw.view();
    hw_bf.w_down = dwd.view();
    hw_bf.w_up   = dwu.view();
    hw_bf.w_inj  = dwi.view();
    HcWeights hw_sh = hw_bf;  // + per-row INT8 shadows: the pre-[12-8] decode pipeline of these tensors
    hw_sh.w_down_i8 = dwd_i8.view();
    hw_sh.w_down_s  = dwd_s.view();
    hw_sh.w_up_i8   = dwu_i8.view();
    hw_sh.w_up_s    = dwu_s.view();
    HcWeights hw_nat = hw_bf;  // + native int8_w32, no shadows: what the graph builds for EXL3-INT8 L20..39 + mixer
    hw_nat.w_down_q  = dqd.view();
    hw_nat.w_down_qs = dsd.view();
    hw_nat.w_up_q    = dqu.view();
    hw_nat.w_up_qs   = dsu.view();
    HcWeights hw_all = hw_sh;  // everything (A/B of the dispatch on one object)
    hw_all.w_down_q  = dqd.view();
    hw_all.w_down_qs = dsd.view();
    hw_all.w_up_q    = dqu.view();
    hw_all.w_up_qs   = dsu.view();

    hc_set_wmma_exact_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(1);
    hc_set_int8_direct_override_for_test(1);
    CHECK(hc_int8_direct_enabled());
    CHECK(hc_w32_supported(hw_nat, true) && hc_w32_supported(hw_nat, false) && hc_w32_supported(hw_all, true));
    CHECK(!hc_w32_supported(hw_sh, true) && !hc_w32_supported(hw_bf, false));
    {   // a native set with a missing tensor or a non-production geometry is not routed
        HcWeights p = hw_nat;
        p.w_up_qs   = DeviceView{};
        CHECK(!hc_w32_supported(p, true));
        HcWeights g = hw_nat;
        g.lowrank   = 128u;
        CHECK(!hc_w32_supported(g, true));
    }
    hc_set_int8_direct_override_for_test(0);
    CHECK(!hc_int8_direct_enabled() && !hc_w32_supported(hw_nat, true));
    hc_set_int8_direct_override_for_test(1);

    struct Out {
        std::vector<uint16_t> x, xm;
        std::vector<float>    inj, hn, dws, ha;
        std::vector<uint8_t>  hq;
    };
    const auto run_read = [&](const HcWeights& hw, const uint16_t* h_rows, size_t R, bool want_q) {
        Out            o;
        const uint32_t T = static_cast<uint32_t>(R);
        auto           dh = dalloc(R * N * 2, false);
        upload_bytes(dh.view(), h_rows, R * N * 2);
        auto dx = dalloc(R * H * 2), dinj = dalloc(R * HC * 4), dxm = dalloc(R * H * 2);
        auto ws = dalloc(hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dxm.view(), ws.view(), T));
        CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
        sync();
        o.x   = dl<uint16_t>(dx.view(), R * H);
        o.xm  = dl<uint16_t>(dxm.view(), R * H);
        o.inj = dl<float>(dinj.view(), R * HC);
        o.hn  = dl<float>(ws.view(0, R * N * 4), R * N);
        o.dws = dl<float>(ws.view(q4_align256(R * N * 4), R * LR * 4), R * LR);
        if (want_q) {
            const uint64_t qo = hc_w32_scratch_offset(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
            o.hq = dl<uint8_t>(ws.view(qo, R * N * 2), R * N * 2);
            o.ha = dl<float>(ws.view(qo + q4_align256(R * N * 2), R * (N / G) * 4), R * (N / G));
        }
        return o;
    };
    const auto rel_x = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = static_cast<double>(b2f(a[i])), y = static_cast<double>(b2f(b[i]));
            num += (x - y) * (x - y);
            den += y * y;
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };

    // ---- read / mixer: accuracy, cross-path parity, rows_exact ----
    for (const size_t R : {size_t(1), size_t(4), size_t(8), size_t(16), size_t(17), size_t(33)}) {
        const auto        hR   = rand_bf16(r, R * N, 1.5);
        const std::string rtag = " [w32 R=" + std::to_string(R) + "]";
        const Out         nat  = run_read(hw_nat, hR.data(), R, /*want_q=*/true);

        HcRefEx ref;  // FP64 on the exact checkpoint weights
        hc_reference_ex(R, H, HC, LR, hR, nwd, wdf, wuf, wif, ref);
        {
            Acc ah(("hn F32 vs FP64" + rtag).c_str()), ad(("d = silu(W_down hn / 4) vs FP64" + rtag).c_str());
            Acc ax(("hc_read x vs FP64 exact-weights" + rtag).c_str()), am(("hc_mixer x vs FP64" + rtag).c_str());
            Acc ai(("hc_read inj vs FP64" + rtag).c_str());
            for (size_t i = 0; i < R * N; ++i) ah.f32(nat.hn[i], ref.hn[i], i, 1e-5, 1e-6);
            for (size_t i = 0; i < R * LR; ++i) ad.f32(nat.dws[i], ref.d[i], i, 1e-3, 3e-4);
            for (size_t i = 0; i < R * H; ++i) {
                ax.bf(nat.x[i], ref.x[i], i, 2e-3);
                am.bf(nat.xm[i], ref.x[i], i, 2e-3);
            }
            for (size_t i = 0; i < R * HC; ++i) ai.f32(nat.inj[i], ref.inj[i], i, 1e-4, 1e-6);
            ah.finish();
            ad.finish();
            ax.finish();
            am.finish();
            ai.finish();
            // d is the tight probe of the integer path: FP32-grade, far below BF16 / per-row INT8 weight rounding.
            const double rd = rel_l2(nat.dws.data(), ref.d.data(), R * LR);
            CHECK(rd < 2e-4);
            std::printf("  ok   %-52s rel_l2=%.3e\n", ("d native vs FP64" + rtag).c_str(), rd);
        }
        check_bits(("hc_mixer x == hc_read x (native)" + rtag).c_str(), nat.xm.data(), nat.x.data(), R * H * 2);

        // 16-bit activation codes: hn ~= ha[g] * (256 * int8(hi) + uint8(lo)) within half a step; every group's
        // largest code is +-32767 (the group amax spans the 4 threads that own the 32 columns).
        {
            size_t bad_step = 0, bad_peak = 0;
            for (size_t t = 0; t < R; ++t) {
                for (size_t g = 0; g < N / G; ++g) {
                    const double   step = static_cast<double>(nat.ha[t * (N / G) + g]);
                    const uint8_t* gp   = &nat.hq[(t * (N / G) + g) * 64u];
                    int            peak = 0;
                    for (size_t i = 0; i < G; ++i) {
                        const int    code = static_cast<int>(static_cast<int8_t>(gp[i])) * 256 + static_cast<int>(gp[32u + i]);
                        const double x    = static_cast<double>(nat.hn[t * N + g * G + i]);
                        peak              = std::max(peak, std::abs(code));
                        if (!(std::fabs(x - step * code) <= 0.56 * step + 1e-30)) ++bad_step;
                    }
                    if (peak != 32767) ++bad_peak;
                }
            }
            CHECK(bad_step == 0);
            CHECK(bad_peak == 0);
            std::printf("  ok   %-52s bad_step=%zu bad_peak=%zu\n", ("hq / ha 16-bit codes" + rtag).c_str(), bad_step, bad_peak);
        }

        // BF16-dequantized weights on the exact BF16 kernels and on the per-row INT8 shadow kernels.
        hc_set_int8_direct_override_for_test(0);
        qwen4_hc_set_bf16_fused_p30_override_for_test(0);
        const Out bfo = run_read(hw_bf, hR.data(), R, false);
        qwen4_hc_set_bf16_fused_p30_override_for_test(-1);
        const Out sho = run_read(hw_sh, hR.data(), R, false);
        const Out abo = run_read(hw_all, hR.data(), R, false);  // DIRECT=0 on the full object == the shadow dispatch
        hc_set_int8_direct_override_for_test(1);
        const Out aon = run_read(hw_all, hR.data(), R, false);  // DIRECT=1 on the full object == the native-only one
        check_bits(("INT8_DIRECT=0 x == shadow path" + rtag).c_str(), abo.x.data(), sho.x.data(), R * H * 2);
        check_bits(("INT8_DIRECT=0 inj == shadow path" + rtag).c_str(), abo.inj.data(), sho.inj.data(), R * HC * 4);
        check_bits(("INT8_DIRECT=1 x == native-only" + rtag).c_str(), aon.x.data(), nat.x.data(), R * H * 2);
        check_bits(("INT8_DIRECT=1 inj == native-only" + rtag).c_str(), aon.inj.data(), nat.inj.data(), R * HC * 4);
        // The RMSNorm output and the gains do not involve the mix weights: bit-identical across all three paths.
        check_bits(("hn native == BF16 path" + rtag).c_str(), nat.hn.data(), bfo.hn.data(), R * N * 4);
        check_bits(("hn native == shadow path" + rtag).c_str(), nat.hn.data(), sho.hn.data(), R * N * 4);
        check_bits(("inj native == BF16 path" + rtag).c_str(), nat.inj.data(), bfo.inj.data(), R * HC * 4);
        check_bits(("inj native == shadow path" + rtag).c_str(), nat.inj.data(), sho.inj.data(), R * HC * 4);
        {
            HcRefEx refb;  // FP64 on the BF16-dequantized weights: what the BF16 kernels approximate
            hc_reference_ex(R, H, HC, LR, hR, nwd, wdf_b, wuf_b, wif, refb);
            Acc ab(("BF16-dequant path x vs its FP64" + rtag).c_str());
            for (size_t i = 0; i < R * H; ++i) ab.bf(bfo.x[i], refb.x[i], i, 2e-3);
            ab.finish();
            const double e_nat = rel_l2(nat.dws.data(), ref.d.data(), R * LR);   // native vs the checkpoint weights
            const double e_bf  = rel_l2(bfo.dws.data(), ref.d.data(), R * LR);   // BF16 dequant vs the checkpoint
            const double e_sh  = rel_l2(sho.dws.data(), ref.d.data(), R * LR);   // + per-row INT8 shadow
            const double x_bf  = rel_x(nat.x, bfo.x), x_sh = rel_x(nat.x, sho.x);
            CHECK(e_nat < e_bf);   // lossless weights beat the BF16 round trip ...
            CHECK(e_nat < e_sh);   // ... and the double quantization of the shadow
            CHECK(x_bf < 1e-2);
            CHECK(x_sh < 5e-2);
            std::printf("  ok   %-52s d err: native=%.2e bf16=%.2e shadow=%.2e | x native vs bf16=%.2e shadow=%.2e\n",
                        ("native vs BF16-dequant / shadow" + rtag).c_str(), e_nat, e_bf, e_sh, x_bf, x_sh);
        }

        // rows_exact: every row alone (T = 1) is bit-identical to that row of the R-row launch.
        if (R > 1) {
            size_t bad = 0;
            for (size_t t = 0; t < R; ++t) {
                const Out one = run_read(hw_nat, &hR[t * N], 1, false);
                bad += std::memcmp(one.x.data(), &nat.x[t * H], H * 2) != 0 ? 1u : 0u;
                bad += std::memcmp(one.xm.data(), &nat.xm[t * H], H * 2) != 0 ? 1u : 0u;
                bad += std::memcmp(one.inj.data(), &nat.inj[t * HC], HC * 4) != 0 ? 1u : 0u;
                bad += std::memcmp(one.dws.data(), &nat.dws[t * LR], LR * 4) != 0 ? 1u : 0u;
                bad += std::memcmp(one.hn.data(), &nat.hn[t * N], N * 4) != 0 ? 1u : 0u;
            }
            CHECK(bad == 0);
            std::printf("  %s %-52s mismatching (row, tensor) pairs=%zu\n", bad == 0 ? "ok  " : "FAIL",
                        ("rows_exact x / mixer / inj / d / hn" + rtag).c_str(), bad);
        }
    }

    // ---- fused hc_write + read (launch_hc_write_read) on native weights ----
    {
        struct StepOut {
            std::vector<uint16_t> h, x;
            std::vector<float>    inj, hn, dws;
        };
        struct Inputs {
            std::vector<uint16_t> h0;
            std::vector<float>    inj0;
            DeviceBuffer          y[2];
            Q4DType               ydt = Q4DType::BF16;
        };
        const auto make_inputs = [&](uint32_t T, bool y_bf16) {
            Inputs in;
            in.h0  = rand_bf16(r, size_t(T) * N, 1.5);
            in.ydt = y_bf16 ? Q4DType::BF16 : Q4DType::F32;
            in.inj0.resize(size_t(T) * HC);
            for (auto& v : in.inj0) v = static_cast<float>(r.sym(1.5));
            for (auto& dy : in.y) {
                if (y_bf16) {
                    dy = dup(rand_bf16(r, size_t(T) * H, 1.0));
                } else {
                    std::vector<float> yf(size_t(T) * H);
                    for (auto& v : yf) v = static_cast<float>(r.gauss());
                    dy = dup(yf);
                }
            }
            return in;
        };
        const auto run_side = [&](const HcWeights& hw, const Inputs& in, uint32_t T, bool fused, bool expect_supported,
                                  StepOut out[2]) {
            auto dh = dup(in.h0), dinj = dup(in.inj0);
            auto dx = dalloc(size_t(T) * H * 2u);
            auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR)));
            const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
            for (int step = 0; step < 2; ++step) {
                if (fused) {
                    CHECK(hc_write_read_supported(hw, dh.view(), in.y[step].view(), in.ydt, dinj.view(), dx.view(),
                                                  ws.view(), T) == expect_supported);
                    CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), in.y[step].view(), in.ydt, dinj.view(),
                                                  dx.view(), ws.view(), T));
                } else {
                    CHECK_OK(launch_hc_write(*gpu.st, dh.view(), in.y[step].view(), in.ydt, dinj.view(), T));
                    CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T));
                }
                sync();
                out[step].h   = dl<uint16_t>(dh.view(), size_t(T) * N);
                out[step].x   = dl<uint16_t>(dx.view(), size_t(T) * H);
                out[step].inj = dl<float>(dinj.view(), size_t(T) * HC);
                out[step].hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
                out[step].dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * LR * 4u), size_t(T) * LR);
            }
        };
        const auto compare = [&](const std::string& tag, uint32_t T, const StepOut a[2], const StepOut b[2]) {
            for (int step = 0; step < 2; ++step) {
                const std::string t = tag + " step=" + std::to_string(step + 1);
                check_bits((t + " h").c_str(), a[step].h.data(), b[step].h.data(), size_t(T) * N * 2u);
                check_bits((t + " hn").c_str(), a[step].hn.data(), b[step].hn.data(), size_t(T) * N * 4u);
                check_bits((t + " dws").c_str(), a[step].dws.data(), b[step].dws.data(), size_t(T) * LR * 4u);
                check_bits((t + " inj").c_str(), a[step].inj.data(), b[step].inj.data(), size_t(T) * HC * 4u);
                check_bits((t + " x").c_str(), a[step].x.data(), b[step].x.data(), size_t(T) * H * 2u);
            }
        };
        for (const uint32_t T : {1u, 4u, 8u, 16u}) {
            for (const bool y_bf16 : {true, false}) {
                const Inputs      in  = make_inputs(T, y_bf16);
                const std::string tag = "12-8 w32 write_read T=" + std::to_string(T) + (y_bf16 ? " y=bf16" : " y=f32");
                StepOut           ref[2], fus[2], knob0[2], sh[2];
                run_side(hw_nat, in, T, /*fused=*/false, false, ref);  // launch_hc_write + native launch_hc_read
                CHECK(std::memcmp(ref[0].h.data(), in.h0.data(), size_t(T) * N * 2u) != 0);
                CHECK(std::memcmp(ref[1].h.data(), ref[0].h.data(), size_t(T) * N * 2u) != 0);
                CHECK(std::memcmp(ref[0].inj.data(), in.inj0.data(), size_t(T) * HC * 4u) != 0);
                for (const int mode : {1, 2}) {  // any fused mode: the write rides in the native norm launch
                    hc_set_fuse_write_norm_override_for_test(mode);
                    run_side(hw_nat, in, T, /*fused=*/true, /*expect_supported=*/true, fus);
                    compare(tag + " mode=" + std::to_string(mode), T, ref, fus);
                }
                hc_set_fuse_write_norm_override_for_test(0);  // knob off: write + native read, same bits
                run_side(hw_nat, in, T, /*fused=*/true, /*expect_supported=*/false, knob0);
                compare(tag + " knob=0", T, ref, knob0);
                hc_set_fuse_write_norm_override_for_test(1);
                // The residual and the gains never see the mix weights: identical to the shadow pipeline's.
                hc_set_int8_direct_override_for_test(0);
                run_side(hw_sh, in, T, /*fused=*/true, /*expect_supported=*/true, sh);
                hc_set_int8_direct_override_for_test(1);
                for (int step = 0; step < 2; ++step) {
                    const std::string t = tag + " vs shadow step=" + std::to_string(step + 1);
                    check_bits((t + " h").c_str(), ref[step].h.data(), sh[step].h.data(), size_t(T) * N * 2u);
                    check_bits((t + " hn").c_str(), ref[step].hn.data(), sh[step].hn.data(), size_t(T) * N * 4u);
                    check_bits((t + " inj").c_str(), ref[step].inj.data(), sh[step].inj.data(), size_t(T) * HC * 4u);
                }
            }
        }
        {   // T = 17: beyond the fused window -> write + native read (bit-identical by construction)
            const Inputs in17 = make_inputs(17u, false);
            StepOut      ref17[2], fb17[2];
            run_side(hw_nat, in17, 17u, false, false, ref17);
            run_side(hw_nat, in17, 17u, true, /*expect_supported=*/false, fb17);
            compare("12-8 w32 write_read T=17 fallback", 17u, ref17, fb17);
        }
    }

    // ---- launch_hc_quantize_w32 (MAGNETO_Q4_HC_QUANT_Q8): vs its CPU definition, then through the native kernels ----
    {
        auto wq_src = rand_bf16(r, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
        auto wu_src = rand_bf16(r, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
        for (size_t i = 0; i < G; ++i) wq_src[5u * N + 7u * G + i] = 0u;  // an all-zero group: scale 0, codes 0
        auto dsrc_d = dup(wq_src), dsrc_u = dup(wu_src);
        auto dq_d = dalloc(LR * N), ds_d = dalloc(LR * (N / G) * 2), dq_u = dalloc(N * LR), ds_u = dalloc(N * (LR / G) * 2);
        CHECK_OK(launch_hc_quantize_w32(*gpu.st, dsrc_d.view(), dq_d.view(), ds_d.view(), uint32_t(LR), uint32_t(N)));
        CHECK_OK(launch_hc_quantize_w32(*gpu.st, dsrc_u.view(), dq_u.view(), ds_u.view(), uint32_t(N), uint32_t(LR)));
        sync();
        const auto gq_d = dl<int8_t>(dq_d.view(), LR * N), gq_u = dl<int8_t>(dq_u.view(), N * LR);
        const auto gs_d = dl<uint16_t>(ds_d.view(), LR * (N / G)), gs_u = dl<uint16_t>(ds_u.view(), N * (LR / G));
        // Contract (independent of how the device rounds its FP32 divisions): the F16 scale is amax / 127 to within
        // one F16 code, every code is the nearest integer of w / f32(scale) clamped to +-127, a zero group is all
        // zero. `exact_*` additionally count agreement with the host evaluation of the same formula (informational).
        const auto check_quant = [&](const char* name, const std::vector<uint16_t>& src, const std::vector<int8_t>& gq,
                                     const std::vector<uint16_t>& gs) {
            size_t bad_s = 0, bad_q = 0, exact_s = 0, exact_q = 0;
            double se = 0.0, sw = 0.0;
            for (size_t g = 0; g < gs.size(); ++g) {
                float amax = 0.0f;
                for (size_t i = 0; i < G; ++i) amax = std::max(amax, std::fabs(b2f(src[g * G + i])));
                const uint16_t dh   = f2h(std::min(amax / 127.0f, 65504.0f));
                const float    dq_h = h2f(dh);
                const float    iv_h = dq_h > 0.0f ? 1.0f / dq_h : 0.0f;
                const double   dq   = static_cast<double>(h2f(gs[g]));  // the device's scale
                exact_s += (gs[g] == dh) ? 1u : 0u;
                if (std::abs(static_cast<int>(gs[g]) - static_cast<int>(dh)) > 1) ++bad_s;
                if (amax == 0.0f && gs[g] != 0u) ++bad_s;
                for (size_t i = 0; i < G; ++i) {
                    const float w    = b2f(src[g * G + i]);
                    const int   code = static_cast<int>(gq[g * G + i]);
                    int         q_h  = static_cast<int>(std::nearbyint(w * iv_h));
                    q_h              = std::max(-127, std::min(127, q_h));
                    exact_q += (code == q_h) ? 1u : 0u;
                    bool ok = code >= -127 && code <= 127;
                    if (dq > 0.0) {
                        const double ideal = std::max(-127.0, std::min(127.0, static_cast<double>(w) / dq));
                        ok = ok && std::fabs(static_cast<double>(code) - ideal) <= 0.5 + 1e-3;
                    } else {
                        ok = ok && code == 0;
                    }
                    if (!ok) ++bad_q;
                    const double e = dq * code - static_cast<double>(w);
                    se += e * e;
                    sw += static_cast<double>(w) * static_cast<double>(w);
                }
            }
            CHECK(bad_s == 0);
            CHECK(bad_q == 0);
            const double rel = std::sqrt(se / std::max(sw, 1e-30));
            CHECK(rel < 1.5e-2);  // group-32 Q8: ~0.5 % weight error
            std::printf("  %s %-40s bad_scales=%zu bad_codes=%zu (== host formula: scales %zu/%zu, codes %zu/%zu) "
                        "weight rel_l2=%.3e\n",
                        (bad_s == 0 && bad_q == 0) ? "ok  " : "FAIL", name, bad_s, bad_q, exact_s, gs.size(), exact_q,
                        gq.size(), rel);
        };
        check_quant("quantize_w32 W_down [256, 8192]", wq_src, gq_d, gs_d);
        check_quant("quantize_w32 W_up [8192, 256]", wu_src, gq_u, gs_u);
        CHECK(gs_d[5u * (N / G) + 7u] == 0u);

        // End to end (what MAGNETO_Q4_HC_QUANT_Q8=1 runs): native kernels on the quantizer's output vs FP64 on the
        // dequantized weights, and vs the unquantized BF16 weights (the quantization loss itself).
        HcWeights hw_q8;
        hw_q8.norm_w    = dnw.view();
        hw_q8.w_down    = dsrc_d.view();
        hw_q8.w_up      = dsrc_u.view();
        hw_q8.w_inj     = dwi.view();
        hw_q8.w_down_q  = dq_d.view();
        hw_q8.w_down_qs = ds_d.view();
        hw_q8.w_up_q    = dq_u.view();
        hw_q8.w_up_qs   = ds_u.view();
        CHECK(hc_w32_supported(hw_q8, true));
        const size_t R  = 4;
        const auto   hR = rand_bf16(r, R * N, 1.5);
        const Out    q8 = run_read(hw_q8, hR.data(), R, false);
        const auto   wdq = deq_f32(gq_d, gs_d), wuq = deq_f32(gq_u, gs_u);
        std::vector<float> wds(wq_src.size()), wus(wu_src.size());
        for (size_t i = 0; i < wq_src.size(); ++i) wds[i] = b2f(wq_src[i]);
        for (size_t i = 0; i < wu_src.size(); ++i) wus[i] = b2f(wu_src[i]);
        HcRefEx rq, rs;
        hc_reference_ex(R, H, HC, LR, hR, nwd, wdq, wuq, wif, rq);
        hc_reference_ex(R, H, HC, LR, hR, nwd, wds, wus, wif, rs);
        Acc ax("QUANT_Q8 native x vs FP64 on its int8_w32 weights");
        for (size_t i = 0; i < R * H; ++i) ax.bf(q8.x[i], rq.x[i], i, 2e-3);
        ax.finish();
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < R * H; ++i) {
            const double dlt = static_cast<double>(b2f(q8.x[i])) - rs.x[i];
            num += dlt * dlt;
            den += rs.x[i] * rs.x[i];
        }
        const double loss = std::sqrt(num / std::max(den, 1e-30));
        CHECK(loss < 5e-2);
        std::printf("  ok   %-52s rel_l2=%.3e\n", "QUANT_Q8 x vs FP64 on the unquantized weights", loss);
    }

    // ---- MAGNETO_Q4_HC_NORM_X: k_hc_norm_w32_x<0, false> == k_rmsnorm in the shadow / BF16 collapse (0-bit) ----
    hc_set_int8_direct_override_for_test(0);
    qwen4_hc_set_bf16_fused_p30_override_for_test(0);
    for (const size_t R : {size_t(1), size_t(2), size_t(8), size_t(17), size_t(64)}) {  // 64: 2048-wave stall padding
        const auto        hR   = rand_bf16(r, R * N, 1.5);
        const std::string rtag = " [norm_x R=" + std::to_string(R) + "]";
        for (const HcWeights* hw : {&hw_bf, &hw_sh}) {
            const std::string wtag = rtag + (hw == &hw_bf ? " bf16" : " shadow");
            hc_set_norm_x_override_for_test(0);
            const Out a = run_read(*hw, hR.data(), R, false);
            hc_set_norm_x_override_for_test(1);
            const Out b = run_read(*hw, hR.data(), R, false);
            check_bits(("norm_x hn" + wtag).c_str(), a.hn.data(), b.hn.data(), R * N * 4);
            check_bits(("norm_x dws" + wtag).c_str(), a.dws.data(), b.dws.data(), R * LR * 4);
            check_bits(("norm_x x" + wtag).c_str(), a.x.data(), b.x.data(), R * H * 2);
            check_bits(("norm_x mixer x" + wtag).c_str(), a.xm.data(), b.xm.data(), R * H * 2);
            check_bits(("norm_x inj" + wtag).c_str(), a.inj.data(), b.inj.data(), R * HC * 4);
        }
    }

    hc_set_int8_direct_override_for_test(-1);
    qwen4_hc_set_bf16_fused_p30_override_for_test(-1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_fuse_write_norm_override_for_test(-1);
    hc_set_x_mtile_override_for_test(-1);
    hc_set_t1_vec16_override_for_test(-1);
    hc_set_wmma_exact_override_for_test(-1);
    std::printf("  ok   native int8_w32 mHC: FP64 / BF16-dequant / shadow parity, rows_exact, fused write, A/B, Q8, norm_x\n");
}

#include "test_p13_w3.inc"
#include "test_p13_w4.inc"
#include "test_p14_w2.inc"
#include "test_p15_w2.inc"
#define MAGNETO_P14W3_DFLASH_SECTION 1
#include "test_p14_w3.inc"
#define MAGNETO_P18W3_DFLASH_GPU_SECTION 1
#include "test_p18_w3_dflash.inc"
#undef MAGNETO_P18W3_DFLASH_GPU_SECTION
#define MAGNETO_P19W3_DFLASH_GPU_SECTION 1
#include "test_p19_w3_dflash.inc"
#undef MAGNETO_P19W3_DFLASH_GPU_SECTION
#undef MAGNETO_P14W3_DFLASH_SECTION
#include "test_p14_w4.inc"
#include "test_p15_w4.inc"
#define MAGNETO_P15W3_GDN_SECTION 1
#include "test_p15_w3.inc"
#undef MAGNETO_P15W3_GDN_SECTION
#include "test_p16_w12_gdn.inc"
#include "test_p16_w12_gqa.inc"
#include "test_p16_w13_gdn.inc"
#include "test_p16_w13_dflash.inc"
#include "test_p16_w14_gqa.inc"
#include "test_p16_w14_mhc.inc"
#include "test_p16_w14_dec_q4.inc"
#include "test_p16_w15_mhc.inc"
#include "test_p16_w15_gqa_gdn.inc"
#include "test_p16_w15_router_df.inc"
#include "test_p16_w16_mhc.inc"
#include "test_p16_w16_gqa_gdn.inc"
#include "test_p16_w16_dec_fuse.inc"
#include "test_p17_w1_fitq_moe.inc"
#include "test_p17_w1_fitq_hs.inc"
#include "test_p17_w1_hc_p2p.inc"
#define MAGNETO_P18_W4_GPU_TESTS 1
#include "test_p18_w4_p2p_ple.inc"
#undef MAGNETO_P18_W4_GPU_TESTS
#include "test_p17_w2_attn_gdn.inc"
#include "test_p17_w2_fitq_p2p.inc"
#include "test_p17_w3_fitq_wmma.inc"
#include "test_p17_w3_fitq_simt.inc"
#include "test_p17_w3_mhc_wmma.inc"
#include "test_p17_w4_gdn_fuse.inc"
#include "test_p17_w4_fitq_simt.inc"
#include "test_p17_w4_fitq_wmma.inc"
#include "test_p18_w2_fuse.inc"
#include "test_p19_w2_prefill_fuse.inc"
#include "test_p20_w1_mhc_router.inc"
#include "test_p20_w3_gqa_gdn.inc"
#include "test_p20_w4_p2p_df.inc"
#include "test_p21_w1_gqa.inc"
#include "test_p21_w3_mhc_p2p.inc"
#include "test_p21_w4_runtime.inc"
#include "test_p22_w2_router_qsa.inc"
#include "test_p22_w3_mhc_dflash.inc"
#include "test_p22_w4_gdn_prefill.inc"
#include "test_p23_w2_nonmoe.inc"
#define MAGNETO_P23W3_SPEC_GPU_SECTION 1
#include "test_p23_w3_spec.inc"
#undef MAGNETO_P23W3_SPEC_GPU_SECTION
#include "test_p23_w4_fitq.inc"
#include "test_p24_w1_mhc.inc"
#include "test_p24_w2_qsa.inc"
#include "test_p24_w4_fitq.inc"
#include "test_p25_w1_tree.inc"
#include "test_p25_w2_fitq.inc"
#include "test_p25_w3_mhc_p2p.inc"
#include "test_p26_calib.inc"
#define MAGNETO_P27A_SPEC_GPU_SECTION 1
#include "test_p27a_spec.inc"
#include "test_p27a_df_kern.inc"
#include "test_p27b_nonmoe_pf.inc"
#include "test_p28_hc_router.inc"
#include "test_p28_hs_gdn.inc"
#include "test_p29_gdn_mt_preq.inc"
#include "test_p29_dflash_p2p.inc"
#include "test_p29w2_p2p_mhc.inc"
#include "test_p29w2_df_head.inc"
#include "test_p29w2_hs_p2p_seed.inc"
#include "test_p29w3_mhc_fast.inc"
#include "test_p29w3_gdn.inc"
#include "test_p29w3_exl3_w4a8.inc"
#include "test_p29w4_exl3_hs.inc"
#include "test_p29w4_dflash.inc"
#include "test_p29w5_dflash_tp2.inc"
#include "test_p29w6_dflash_tp2_fast.inc"
#include "test_p29w5_mhc_gdn.inc"
#include "test_p29w6_gqa_mhc.inc"
#include "test_p30_fitq_dflash_ple.inc"
#include "test_p30_fitq_decode.inc"
#include "test_p30_fitq_prefill.inc"
#include "test_p30_mhc_p2p.inc"
#include "test_p30w2_fitq_dense.inc"
#include "test_p30w2_fitq_moe.inc"
#include "test_p30w2_dflash_mhc.inc"
#include "test_qwen4_mhc_fitq2_p33_gpu.inc"
#include "test_p30w2_prefill_attn.inc"
#include "test_p31w1_fitq_dense.inc"
#include "test_p31w1_fitq_moe.inc"
#include "test_p31w1_dflash_mhc.inc"
#include "test_p31w1_prefill_gdn_p2p.inc"
#include "test_p32_dflash_tp2_tree.inc"
#include "test_p32_fitq_dense_mhc.inc"
#include "test_p33_fitq_hs2_wmma.inc"
#include "test_p33_mhc_wmma_dec.inc"
#include "test_p33_fitq_moe_dec.inc"
#include "test_q4_w9_fitq2_gdn.inc"
#include "test_q4_w10_prefill.inc"
#include "test_q4_subframe_sp_gpu.inc"

// ============================================================================
// [Wave 8] Qwen4 GPU WHT-128 K8/V4 KV cache oracle (`--kv-dtype wht-q4`)
//   1. Byte-for-byte KV pack parity vs `armature::cache::WhtKvCodec(K8V4)` on head_dim=256
//      (including non-zero RMSNorm + RoPE-64, multiple KV heads, multiple pages, zero rows,
//      subnormal FP16 scales, and huge inputs saturating FP16 scales at 65504.0f = 0x7BFF).
//   2. Attention oracle vs FP32 CPU reference on unquantized BF16 K/V (`rel_l2 < 3e-2`, 0 nonfinite),
//      plus `R=1 == R=16` 0-bit rows-exact parity, dense==sparse exact parity, and P22 fusion parity.
// ============================================================================
void test_qwen4_wht_q4_kv_gpu() {
    std::printf("[w8-qwen4-wht-q4] GPU WHT-128 K8/V4 KV pack & attention oracle\n");
    Rng rng(0x57485434ULL);

    const uint32_t hd          = kQ4GqaHeadDim;  // 256
    const uint32_t nkv         = 2u;
    const uint32_t nq          = 16u;
    const uint32_t page_tokens = 16u;
    const uint32_t L           = 320u;           // 20 pages (> 256 -> exercises multi-split Split-K + single-split!)
    const uint32_t max_pages   = L / page_tokens;

    GqaDims gd;
    gd.num_q_heads  = nq;
    gd.num_kv_heads = nkv;
    gd.head_dim     = hd;
    gd.rotary_dim   = kQ4RotaryDim;
    gd.rope_theta   = kQ4RopeTheta;

    // Scrambled physical page table for slot 0 to catch any page-indexing bugs.
    std::vector<int32_t> pt(max_pages);
    for (uint32_t p = 0; p < max_pages; ++p) pt[p] = static_cast<int32_t>((p * 7u + 3u) % max_pages);
    DeviceBuffer d_pt = dup(pt);

    // 1. Generate L tokens of (qg, k_raw, v_raw) + norm weights, injecting corner cases in early tokens:
    //    t=0: all zeros; t=1: huge values (> 1e6 -> saturate FP16 scale at 65504.0f); t=2: tiny values (subnormal scales).
    std::vector<uint16_t> h_qg(size_t(L) * nq * 2u * hd);
    std::vector<uint16_t> h_kr = rand_bf16(rng, size_t(L) * nkv * hd, 1.5);
    std::vector<uint16_t> h_vr = rand_bf16(rng, size_t(L) * nkv * hd, 1.2);
    for (size_t i = 0; i < h_qg.size(); ++i) h_qg[i] = f2b(static_cast<float>(rng.gauss() * 1.1));
    std::vector<uint16_t> h_qnw = rand_bf16(rng, hd, 0.25);
    std::vector<uint16_t> h_knw = rand_bf16(rng, hd, 0.25);

    // Corner cases for pack parity (tokens 0..2, tested separately before full attention):
    std::vector<uint16_t> h_kr_edge = rand_bf16(rng, size_t(4u) * nkv * hd, 1.5);
    std::vector<uint16_t> h_vr_edge = rand_bf16(rng, size_t(4u) * nkv * hd, 1.2);
    // t=0: all-zero K and V
    std::fill_n(h_kr_edge.begin(), size_t(nkv) * hd, uint16_t(0u));
    std::fill_n(h_vr_edge.begin(), size_t(nkv) * hd, uint16_t(0u));
    // t=1: huge V (> 65504 * 7 -> FP16 scale saturates at 0x7BFF)
    for (uint32_t i = 0; i < nkv * hd; ++i) {
        h_vr_edge[size_t(1u) * nkv * hd + i] = f2b((i & 1u) ? 1.0e7f : -1.0e7f);
    }
    // t=2: tiny V (~1e-6 -> FP16 subnormal scale)
    for (uint32_t i = 0; i < nkv * hd; ++i) {
        h_vr_edge[size_t(2u) * nkv * hd + i] = f2b(static_cast<float>(rng.gauss() * 1.0e-6));
    }

    auto build_kv_bf16 = [&](uint32_t num_pg, DeviceBuffer& dk, DeviceBuffer& dv) -> PagedKvView {
        const uint64_t ps = uint64_t(page_tokens) * nkv * hd * 2u;
        dk                = dalloc(uint64_t(num_pg) * ps, true);
        dv                = dalloc(uint64_t(num_pg) * ps, true);
        PagedKvView kv;
        kv.k                 = dk.view();
        kv.v                 = dv.view();
        kv.page_stride_bytes = ps;
        kv.page_tokens       = page_tokens;
        kv.page_table        = d_pt.view();
        kv.max_pages         = max_pages;
        return kv;
    };

    auto build_kv_wht = [&](uint32_t num_pg, DeviceBuffer& dk, DeviceBuffer& dv, DeviceBuffer& dks,
                            DeviceBuffer& dvs) -> PagedKvView {
        const uint64_t k_ps  = uint64_t(page_tokens) * nkv * hd;
        const uint64_t v_ps  = uint64_t(page_tokens) * nkv * (hd / 2u);
        const uint64_t ks_ps = q4_align256(uint64_t(page_tokens) * nkv * (hd / 16u) * 2u);
        const uint64_t vs_ps = q4_align256(uint64_t(page_tokens) * nkv * (hd / 32u) * 2u);
        dk                   = dalloc(uint64_t(num_pg) * k_ps, true);
        dv                   = dalloc(uint64_t(num_pg) * v_ps, true);
        dks                  = dalloc(uint64_t(num_pg) * ks_ps, true);
        dvs                  = dalloc(uint64_t(num_pg) * vs_ps, true);
        PagedKvView kv;
        kv.k                         = dk.view();
        kv.v                         = dv.view();
        kv.page_stride_bytes         = k_ps;
        kv.v_page_stride_bytes       = v_ps;
        kv.page_tokens               = page_tokens;
        kv.page_table                = d_pt.view();
        kv.max_pages                 = max_pages;
        kv.k_scales                  = dks.view();
        kv.v_scales                  = dvs.view();
        kv.scale_page_stride_bytes   = ks_ps;
        kv.v_scale_page_stride_bytes = vs_ps;
        kv.kv_wht_q4                 = true;
        return kv;
    };

    // ---- (1) Byte-for-byte pack parity vs armature::cache::WhtKvCodec(K8V4) ----
    {
        const uint32_t       Te = 4u;
        std::vector<int32_t> pos_e{0, 17, 35, 63};
        std::vector<int32_t> slot_e(Te, 0);
        DeviceBuffer         d_pos = dup(pos_e), d_slot = dup(slot_e);
        Q4Batch              b{};
        b.num_tokens = Te;
        b.tok_pos    = d_pos.view();
        b.tok_slot   = d_slot.view();

        DeviceBuffer d_qg = dup(std::vector<uint16_t>(h_qg.begin(), h_qg.begin() + ptrdiff_t(size_t(Te) * nq * 2u * hd)));
        DeviceBuffer d_kr = dup(h_kr_edge), d_vr = dup(h_vr_edge);
        DeviceBuffer d_qnw = dup(h_qnw), d_knw = dup(h_knw);
        DeviceBuffer d_q0 = dalloc(size_t(Te) * nq * hd * 2u), d_g0 = dalloc(size_t(Te) * nq * hd * 2u);
        DeviceBuffer d_q1 = dalloc(size_t(Te) * nq * hd * 2u), d_g1 = dalloc(size_t(Te) * nq * hd * 2u);

        DeviceBuffer bk, bv, wk, wv, wks, wvs;
        PagedKvView  kv_bf  = build_kv_bf16(max_pages, bk, bv);
        PagedKvView  kv_wht = build_kv_wht(max_pages, wk, wv, wks, wvs);

        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b, gd, d_qg.view(), d_kr.view(), d_vr.view(), d_qnw.view(),
                                              d_knw.view(), kv_bf, d_q0.view(), d_g0.view()));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b, gd, d_qg.view(), d_kr.view(), d_vr.view(), d_qnw.view(),
                                              d_knw.view(), kv_wht, d_q1.view(), d_g1.view()));
        sync();

        // q_out and gate_out must be 0-bit identical between BF16 and WHT-Q4!
        CHECK(dl<uint16_t>(d_q0.view(), size_t(Te) * nq * hd) == dl<uint16_t>(d_q1.view(), size_t(Te) * nq * hd));
        CHECK(dl<uint16_t>(d_g0.view(), size_t(Te) * nq * hd) == dl<uint16_t>(d_g1.view(), size_t(Te) * nq * hd));

        const auto h_bk  = dl<uint16_t>(bk.view(), bk.size() / 2u);
        const auto h_bv  = dl<uint16_t>(bv.view(), bv.size() / 2u);
        const auto h_wk  = dl<uint8_t>(wk.view(), wk.size());
        const auto h_wv  = dl<uint8_t>(wv.view(), wv.size());
        const auto h_wks = dl<uint16_t>(wks.view(), wks.size() / 2u);
        const auto h_wvs = dl<uint16_t>(wvs.view(), wvs.size() / 2u);

        const armature::cache::WhtKvCodec codec(armature::cache::WhtKvFormat::K8V4);
        CHECK(codec.key_row_bytes(hd) == 288u);
        CHECK(codec.value_row_bytes(hd) == 144u);

        uint64_t k_mismatches = 0u, v_mismatches = 0u;
        for (uint32_t t = 0; t < Te; ++t) {
            const uint32_t pos  = static_cast<uint32_t>(pos_e[t]);
            const uint32_t page = static_cast<uint32_t>(pt[pos / page_tokens]);
            const uint32_t row  = pos % page_tokens;
            for (uint32_t h = 0; h < nkv; ++h) {
                const uint64_t ri = uint64_t(row) * nkv + h;
                std::vector<float> kf(hd), vf(hd);
                const uint64_t     bf_off = (uint64_t(page) * kv_bf.page_stride_bytes) / 2u + ri * hd;
                for (uint32_t d = 0; d < hd; ++d) {
                    kf[d] = b2f(h_bk[bf_off + d]);
                    vf[d] = b2f(h_bv[bf_off + d]);
                }
                std::vector<uint8_t> ref_k(codec.key_row_bytes(hd)), ref_v(codec.value_row_bytes(hd));
                CHECK_OK(codec.encode_key(kf, ref_k));
                CHECK_OK(codec.encode_value(vf, ref_v));

                std::vector<uint8_t> got_k(288u), got_v(144u);
                const uint64_t       k_off = uint64_t(page) * kv_wht.page_stride_bytes + ri * hd;
                const uint64_t       v_off = uint64_t(page) * kv_wht.v_page_stride_bytes + ri * (hd / 2u);
                const uint64_t       ks_i  = uint64_t(page) * (kv_wht.scale_page_stride_bytes / 2u) + ri * 16u;
                const uint64_t       vs_i  = uint64_t(page) * (kv_wht.v_scale_page_stride_bytes / 2u) + ri * 8u;
                std::memcpy(got_k.data(), h_wk.data() + k_off, hd);
                std::memcpy(got_k.data() + hd, h_wks.data() + ks_i, 32u);
                std::memcpy(got_v.data(), h_wv.data() + v_off, hd / 2u);
                std::memcpy(got_v.data() + hd / 2u, h_wvs.data() + vs_i, 16u);

                for (size_t i = 0; i < ref_k.size(); ++i) k_mismatches += (got_k[i] != ref_k[i]) ? 1u : 0u;
                for (size_t i = 0; i < ref_v.size(); ++i) v_mismatches += (got_v[i] != ref_v[i]) ? 1u : 0u;
                if (t == 1u) {
                    // Huge V input must saturate every FP16 scale at 0x7BFF (65504.0f), never Inf/NaN.
                    for (uint32_t b_i = 0; b_i < 8u; ++b_i) CHECK(h_wvs[vs_i + b_i] == 0x7BFFu);
                }
            }
        }
        CHECK(k_mismatches == 0u);
        CHECK(v_mismatches == 0u);
        std::printf("  ok   WHT-128 K8/V4 pack byte-for-byte vs WhtKvCodec(K8V4): k_bad=%llu v_bad=%llu\n",
                    (unsigned long long)k_mismatches, (unsigned long long)v_mismatches);
    }

    // ---- (2) Attention accuracy vs FP32 ref + R=1 == R=16 0-bit rows_exact + dense==sparse + P22 fuse ----
    {
        std::vector<int32_t> pos_all(L), slot_all(L, 0), cu_all{0, static_cast<int32_t>(L)};
        std::iota(pos_all.begin(), pos_all.end(), 0);
        DeviceBuffer d_pos = dup(pos_all), d_slot = dup(slot_all), d_cu = dup(cu_all);
        Q4Batch      b_all{};
        b_all.num_tokens = L;
        b_all.num_seqs   = 1u;
        b_all.tok_pos    = d_pos.view();
        b_all.tok_slot   = d_slot.view();
        b_all.cu_seqlens = d_cu.view();

        DeviceBuffer d_qg = dup(h_qg), d_kr = dup(h_kr), d_vr = dup(h_vr);
        DeviceBuffer d_qnw = dup(h_qnw), d_knw = dup(h_knw);
        DeviceBuffer d_q = dalloc(size_t(L) * nq * hd * 2u), d_g = dalloc(size_t(L) * nq * hd * 2u);
        DeviceBuffer d_q2 = dalloc(size_t(L) * nq * hd * 2u), d_g2 = dalloc(size_t(L) * nq * hd * 2u);

        DeviceBuffer bk, bv, wk, wv, wks, wvs;
        PagedKvView  kv_bf  = build_kv_bf16(max_pages, bk, bv);
        PagedKvView  kv_wht = build_kv_wht(max_pages, wk, wv, wks, wvs);

        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_all, gd, d_qg.view(), d_kr.view(), d_vr.view(), d_qnw.view(),
                                              d_knw.view(), kv_bf, d_q.view(), d_g.view()));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b_all, gd, d_qg.view(), d_kr.view(), d_vr.view(), d_qnw.view(),
                                              d_knw.view(), kv_wht, d_q2.view(), d_g2.view()));
        sync();

        // Download exact post-RoPE BF16 Q, gate, K, V for CPU FP32 reference.
        const auto h_q  = dl<uint16_t>(d_q.view(), size_t(L) * nq * hd);
        const auto h_gt = dl<uint16_t>(d_g.view(), size_t(L) * nq * hd);
        const auto h_bk = dl<uint16_t>(bk.view(), bk.size() / 2u);
        const auto h_bv = dl<uint16_t>(bv.view(), bv.size() / 2u);

        // Pick 16 query positions spanning both single-split (<256) and multi-split (>=256) regimes.
        constexpr uint32_t R = 16u;
        std::vector<int32_t> qpos{0, 1, 15, 16, 31, 63, 127, 255, 256, 257, 270, 287, 300, 310, 318, 319};
        std::vector<int32_t> qslot(R, 0), qcu{0, int32_t(R)};
        std::vector<uint16_t> h_qr(size_t(R) * nq * hd), h_gr(size_t(R) * nq * hd);
        for (uint32_t r = 0; r < R; ++r) {
            const size_t src = size_t(qpos[r]) * nq * hd;
            std::copy_n(h_q.begin() + ptrdiff_t(src), size_t(nq) * hd, h_qr.begin() + ptrdiff_t(size_t(r) * nq * hd));
            std::copy_n(h_gt.begin() + ptrdiff_t(src), size_t(nq) * hd, h_gr.begin() + ptrdiff_t(size_t(r) * nq * hd));
        }

        // FP32 CPU references on (a) unquantized BF16 K/V and (b) exact dequantized WhtKvCodec(K8V4) K/V.
        const armature::cache::WhtKvCodec codec_attn(armature::cache::WhtKvFormat::K8V4);
        std::vector<float> dq_k(size_t(L) * nkv * hd), dq_v(size_t(L) * nkv * hd);
        for (uint32_t j = 0; j < L; ++j) {
            const uint32_t pg = static_cast<uint32_t>(pt[j / page_tokens]);
            for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
                const uint64_t ri  = uint64_t(j % page_tokens) * nkv + kvh;
                const uint64_t off = (uint64_t(pg) * kv_bf.page_stride_bytes) / 2u + ri * hd;
                std::vector<float> kf(hd), vf(hd);
                for (uint32_t d = 0; d < hd; ++d) {
                    kf[d] = b2f(h_bk[off + d]);
                    vf[d] = b2f(h_bv[off + d]);
                }
                std::vector<uint8_t> rk(codec_attn.key_row_bytes(hd)), rv(codec_attn.value_row_bytes(hd));
                CHECK_OK(codec_attn.encode_key(kf, rk));
                CHECK_OK(codec_attn.encode_value(vf, rv));
                const size_t dst_off = (size_t(j) * nkv + kvh) * hd;
                CHECK_OK(codec_attn.decode_key(rk, std::span<float>(dq_k.data() + dst_off, hd)));
                CHECK_OK(codec_attn.decode_value(rv, std::span<float>(dq_v.data() + dst_off, hd)));
            }
        }
        std::vector<float> cpu_ref(size_t(R) * nq * hd, 0.0f);
        std::vector<float> cpu_qref(size_t(R) * nq * hd, 0.0f);
        const uint32_t     ratio = nq / nkv;
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t pos = static_cast<uint32_t>(qpos[r]);
            for (uint32_t hq = 0; hq < nq; ++hq) {
                const uint32_t  kvh = hq / ratio;
                const uint16_t* qp  = h_qr.data() + (size_t(r) * nq + hq) * hd;
                const uint16_t* gp  = h_gr.data() + (size_t(r) * nq + hq) * hd;
                std::vector<float> sc(pos + 1u, 0.0f), sc_q(pos + 1u, 0.0f);
                float              mx   = -std::numeric_limits<float>::infinity();
                float              mx_q = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0; j <= pos; ++j) {
                    const uint32_t pg  = static_cast<uint32_t>(pt[j / page_tokens]);
                    const uint64_t ri  = uint64_t(j % page_tokens) * nkv + kvh;
                    const uint64_t off = (uint64_t(pg) * kv_bf.page_stride_bytes) / 2u + ri * hd;
                    const size_t   qof = (size_t(j) * nkv + kvh) * hd;
                    float          dot = 0.0f, dot_q = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) {
                        const float qf = b2f(qp[d]);
                        dot   += qf * b2f(h_bk[off + d]);
                        dot_q += qf * dq_k[qof + d];
                    }
                    sc[j]   = dot * 0.0625f;
                    sc_q[j] = dot_q * 0.0625f;
                    mx      = std::max(mx, sc[j]);
                    mx_q    = std::max(mx_q, sc_q[j]);
                }
                float sum = 0.0f, sum_q = 0.0f;
                for (uint32_t j = 0; j <= pos; ++j) {
                    sc[j]   = std::exp(sc[j] - mx);
                    sc_q[j] = std::exp(sc_q[j] - mx_q);
                    sum   += sc[j];
                    sum_q += sc_q[j];
                }
                float* dst  = cpu_ref.data() + (size_t(r) * nq + hq) * hd;
                float* dstq = cpu_qref.data() + (size_t(r) * nq + hq) * hd;
                for (uint32_t j = 0; j <= pos; ++j) {
                    const float    w   = sc[j] / sum;
                    const float    wq  = sc_q[j] / sum_q;
                    const uint32_t pg  = static_cast<uint32_t>(pt[j / page_tokens]);
                    const uint64_t ri  = uint64_t(j % page_tokens) * nkv + kvh;
                    const uint64_t off = (uint64_t(pg) * kv_bf.page_stride_bytes) / 2u + ri * hd;
                    const size_t   qof = (size_t(j) * nkv + kvh) * hd;
                    for (uint32_t d = 0; d < hd; ++d) {
                        dst[d]  += w * b2f(h_bv[off + d]);
                        dstq[d] += wq * dq_v[qof + d];
                    }
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    const float g = 1.0f / (1.0f + std::exp(-b2f(gp[d])));
                    dst[d]  *= g;
                    dstq[d] *= g;
                }
            }
        }

        DeviceBuffer d_qr = dup(h_qr), d_gr = dup(h_gr), d_qpos = dup(qpos), d_qslot = dup(qslot), d_qcu = dup(qcu);
        DeviceBuffer d_ws       = dalloc(gqa_attn_workspace_bytes(R, gd));
        DeviceBuffer d_out_r16  = dalloc(size_t(R) * nq * hd * 2u);
        DeviceBuffer d_out_pf   = dalloc(size_t(R) * nq * hd * 2u);
        DeviceBuffer d_out_ref  = dalloc(size_t(R) * nq * hd * 2u);
        DeviceBuffer d_out_unf  = dalloc(size_t(R) * nq * hd * 2u);
        DeviceBuffer d_out_sp   = dalloc(size_t(R) * nq * hd * 2u);

        Q4Batch br{};
        br.num_tokens = R;
        br.num_seqs   = 1u;
        br.tok_pos    = d_qpos.view();
        br.tok_slot   = d_qslot.view();
        br.cu_seqlens = d_qcu.view();

        // Fused P22 (default) dense R=16 (`rows_exact = true` and `rows_exact = false`) + serial ref.
        qwen4_gqa_set_decode_fuse_p22_override_for_test(1);
        CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, br, gd, d_qr.view(), d_gr.view(), kv_wht, d_out_r16.view(),
                                            d_ws.view(), /*rows_exact=*/true));
        CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, br, gd, d_qr.view(), d_gr.view(), kv_wht, d_out_pf.view(),
                                            d_ws.view(), /*rows_exact=*/false));
        CHECK_OK(launch_gqa_dense_attn_gate_ref(*gpu.st, br, gd, d_qr.view(), d_gr.view(), kv_wht, d_out_ref.view()));

        // Unfused P22=0 dense R=16: must be 0-bit identical to fused P22=1!
        qwen4_gqa_set_decode_fuse_p22_override_for_test(0);
        CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, br, gd, d_qr.view(), d_gr.view(), kv_wht, d_out_unf.view(),
                                            d_ws.view(), /*rows_exact=*/true));
        qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);

        // Exact-dense explicit list through `launch_gqa_paged_attn_gate`: must be 0-bit identical to dense!
        const uint32_t       sel_stride = L;
        std::vector<int32_t> h_sel(size_t(R) * sel_stride, 0), h_cnt(R, 0);
        for (uint32_t r = 0; r < R; ++r) {
            h_cnt[r] = qpos[r] + 1;
            for (int32_t j = 0; j < h_cnt[r]; ++j) h_sel[size_t(r) * sel_stride + size_t(j)] = j;
        }
        DeviceBuffer d_sel = dup(h_sel), d_cnt = dup(h_cnt);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, br, gd, d_qr.view(), d_gr.view(), kv_wht, d_sel.view(),
                                            d_cnt.view(), sel_stride, d_out_sp.view(), d_ws.view(), /*rows_exact=*/true));
        sync();

        const auto o_r16 = dl<uint16_t>(d_out_r16.view(), size_t(R) * nq * hd);
        const auto o_pf  = dl<uint16_t>(d_out_pf.view(), size_t(R) * nq * hd);
        const auto o_ref = dl<uint16_t>(d_out_ref.view(), size_t(R) * nq * hd);
        const auto o_unf = dl<uint16_t>(d_out_unf.view(), size_t(R) * nq * hd);
        const auto o_sp  = dl<uint16_t>(d_out_sp.view(), size_t(R) * nq * hd);

        CHECK(o_r16 == o_pf);
        CHECK(o_r16 == o_unf);
        CHECK(o_r16 == o_sp);

        // R=1 vs R=16 0-bit rows-exact parity for every row!
        DeviceBuffer d_out_r1 = dalloc(size_t(nq) * hd * 2u);
        for (uint32_t r = 0; r < R; ++r) {
            Q4Batch b1{};
            b1.num_tokens = 1u;
            b1.tok_pos    = d_qpos.view(uint64_t(r) * 4u, 4u);
            b1.tok_slot   = d_qslot.view(uint64_t(r) * 4u, 4u);
            const uint64_t row_b = uint64_t(nq) * hd * 2u;
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b1, gd, d_qr.view(uint64_t(r) * row_b, row_b),
                                                d_gr.view(uint64_t(r) * row_b, row_b), kv_wht, d_out_r1.view(),
                                                d_ws.view(), /*rows_exact=*/true));
            sync();
            const auto o1 = dl<uint16_t>(d_out_r1.view(), size_t(nq) * hd);
            for (size_t i = 0; i < o1.size(); ++i) {
                CHECK(o1[i] == o_r16[size_t(r) * nq * hd + i]);
            }
        }

        // Non-finite check + exact quantized WhtKvCodec oracle (< 4e-3) + unquantized 4-bit Gaussian bound (< 1.2e-1).
        uint64_t           nonfinite = 0u;
        std::vector<float> f_r16(o_r16.size()), f_ref(o_ref.size());
        for (size_t i = 0; i < o_r16.size(); ++i) {
            f_r16[i] = b2f(o_r16[i]);
            f_ref[i] = b2f(o_ref[i]);
            if (!std::isfinite(f_r16[i]) || !std::isfinite(f_ref[i])) ++nonfinite;
        }
        const double err_qsplit = rel_l2(f_r16.data(), cpu_qref.data(), cpu_qref.size());
        const double err_qref   = rel_l2(f_ref.data(), cpu_qref.data(), cpu_qref.size());
        const double err_split  = rel_l2(f_r16.data(), cpu_ref.data(), cpu_ref.size());
        const double err_ref    = rel_l2(f_ref.data(), cpu_ref.data(), cpu_ref.size());
        const double err_sr     = rel_l2(f_r16.data(), f_ref.data(), f_ref.size());
        CHECK(nonfinite == 0u);
        CHECK(err_qsplit < 4.0e-3);
        CHECK(err_qref < 4.0e-3);
        CHECK(err_split < 1.2e-1);
        CHECK(err_ref < 1.2e-1);
        CHECK(err_sr < 2.0e-3);
        std::printf("  ok   WHT-128 K8/V4 attn vs WhtKvCodec(split=%.4e ref=%.4e) vs unquant(%.4e) "
                    "split~ref=%.4e nonfinite=%llu R=1==R=16 0-bit PASS\n",
                    err_qsplit, err_qref, err_split, err_sr, (unsigned long long)nonfinite);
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

    // [P16-W15] existing tests compare default dispatch against pinned W12/W10 kernels bit-for-bit:
    qwen4_gqa_set_w15_override_for_test(0);
    gdn_set_w15_override_for_test(0);
    // [P31W1] pin new default-ON GDN/P2P paths off for legacy suites; test_p31w1_prefill_gdn_p2p restores -1:
    magneto::k_p2p::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
    magneto::k_p2p::p2p_set_dec_mwg_p31_override_for_test(0);
    qwen4_gdn_set_pf_p31_override_for_test(0);
    qwen4_gdn_set_scan6_opt_p31w2_override_for_test(0);
    qwen4_gdn_set_prep_p31w2_override_for_test(0);
    // [P32] pin new default-ON P32 paths off for legacy suites; P32 tests restore -1:
    magneto::kernels::fitq_p31_dense_set_dec_small_n_override_for_test(0);
    qwen4_set_mhc_dec_opt_p32_override_for_test(0);
    magneto::kernels::fitq_hs_set_2bit_wmma_p33_override_for_test(0);
    qwen4_set_mhc_fitq2_up_p33_override_for_test(0);
    qwen4_set_mhc_down_p33_override_for_test(0);
    qwen4_set_mhc_down_wmma_p33_override_for_test(0);
    qwen4_set_mhc_up_opt_p33_override_for_test(0);
    magneto::kernels::fitq_p33_moe_set_comb_override_for_test(0);
    magneto::kernels::fitq_p33_moe_set_w13_dec_override_for_test(0);
    qwen4_set_df_tp2_f32_ar_p32_override_for_test(0);
    // [P16-W16] pre-W16 suites (6j-3, p15-w3, p16-w12/w14/w15) assert FP16 mHC tolerance or unpinned pre-W16 kernels:
    qwen4_hc_set_prefill_i8_w16_override_for_test(0);
    qwen4_gqa_set_w16_override_for_test(0);
    gdn_set_w16_override_for_test(0);
    qsa_set_fuse_w16_override_for_test(0);
    // [P17-W3] pre-P17W3 mHC suites compare SIMT T=1 vs T=5..16 or check W15 counters; test_p17_w3_mhc_wmma restores -1:
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    // [P18-W2] pre-P18 mHC / router suites assert legacy launch counters or non-P18 paths:
    q4_set_hc_down_p18_override_for_test(0);
    q4_set_hc_up_p18_override_for_test(0);
    q4_router_set_p18_override_for_test(0);
    // [P19-W2] pre-P19 GDN suite asserts 512-token sub-chunk launch counts when tc.sub < 0:
    qwen4_gdn_set_subchunk_p19_override_for_test(0);
    // [P20] pre-P20 suites assert legacy SIMT/W15/W17/P2P paths & launch counters:
    qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    qwen4_router_set_no_split_p20_override_for_test(0);
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(0);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(0);
    qwen4_gdn_set_scan_opt_p20_override_for_test(0);
    magneto::k_p2p::p2p_set_1wg_wide_p20_override_for_test(0);
    magneto::k_p2p::p2p_set_8k_bulk_p20_override_for_test(0);
    // [P21] pre-P21 suites assert legacy W15 / W16 / W18 / unpipelined paths & launch counters:
    qwen4_gqa_set_splitd_p21_override_for_test(0);
    set_mhc_down_occ_p21_override(0);
    set_mhc_dec_occ_p21_override(0);
    magneto::k_p2p::set_p2p_pipe_mhc_p21_override(0);
    // [P22] pre-P22 suites assert legacy launch counters / non-P22 paths:
    qwen4_router_set_dedup_fuse_p22_override_for_test(0);
    qwen4_gqa_set_decode_fuse_p22_override_for_test(0);
    set_mhc_dec_fast_p22_override(0);
    qwen4_dflash_set_fuse_p22_override_for_test(0);
    qwen4_gdn_set_scan_p22_override_for_test(0);
    // [P24] pre-P24 suites assert legacy counters or unquantized SIMT / P23 / P17 paths:
    set_mhc_dec_i8_p24_override(0);
    set_mhc_pf_bm128_p24_override(0);
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(0);
    magneto::kernels::fitq_set_shared_fuse_p24_override_for_test(0);
    magneto::kernels::fitq_set_pf_1x8_p24_override_for_test(0);
    // [P25] pre-P25 suites assert legacy mHC / P2P / DFlash counters and paths:
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    magneto::k_p2p::p2p_set_hc_norm_p25_override_for_test(0);
    qwen4_dflash_set_kern_p25_override_for_test(0);
    qwen4_dflash_set_fuse_p27_override_for_test(0);
    // [P30W2] legacy QSA/GDN suites assert pre-P30W2 default dispatch, counters, or bits:
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(0);
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(0);
    qwen4_gqa_set_pf_qsa_p27_override_for_test(0);
    qwen4_gdn_set_pf_p27_override_for_test(0);
    set_pf_mhc_p27_override(0);
    set_hc_planar_pf_p28_override(0);
    qwen4_gdn_set_p28_override_for_test(0);
    qwen4_hc_set_down_p29w3_override_for_test(0);
    qwen4_hc_set_router_p29w3_override_for_test(0);
    set_qwen4_gdn_mt_p29w3_override_for_test(0);

    test_rmsnorm();
    test_mhc();
    test_mhc_i8();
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
    test_qsa_score_multipass();
    test_qsa_verify_pending_ring();
    test_gqa_sparse_large();
    test_gqa_splitk_and_class_f();
    test_topk(256, true);
    test_topk(64, true);
    test_topk(256, false);
    test_moe_routed();
    test_moe_class_f();
    test_moe_extra();
    test_moe_shared_f_helpers();
    test_moe_shared();
    test_argmax();
    test_multi_linear();
    test_hc_enter_embed();
    test_topk_and_bucket();
    test_moe_prebucketed();
    test_fitq_silu_moe_and_dense();
    test_fitq_dense_plain8_and_embed();
    test_state_pool_spec_k15_and_qsa_ring_rollback();
    test_dflash_block_attn_gqa8();
    test_gqa_qsa_wmma_sparse();
    test_fitq_dense_splitk_bitwise();
    test_qwen4_prefix_cache_gpu();
    test_gqa_qsa_wmma_sparse_union_property();
    test_gdn_conv_parallel_property();
    test_p2p_allreduce_hc_write_property();
    test_nvhs_seeded_headscreen_exact();
    test_fitq_wmma_bm16_splitk_property();
    test_hc_i8_wmma_property();
    test_q4_gdn_ab_bf16_property();
    test_moe_fp8_bm16_wmma_property();
    test_moe_fp8_down8col_exact_property();
    test_moe_shared_wmma_bm16_property();
    test_q4_linear_bf16_wmma_bm16_property();
    test_gqa_qsa_4group_property();
    test_gqa_split_and_radix_select_6g_property();
    test_rmsnorm_and_gdn_conv_vec_6g_property();
    test_moe_fp8_6g_exact_property();
    test_fitq_plain8_hs_6h_property();
    test_fitq_moe_tiled_6h_property();
    test_fitq_plain8_prefill_and_mhc_bm64_6h_property();
    test_fitq_hs_v2_6i_property();
    test_fitq_w2_singlepass_and_plain8_6i_property();
    test_fitq_bm16_simt_and_t6_wmma_6i_property();
    test_mhc_fused_t1_6i_property();
    test_fitq_hs_6j_property();
    test_fitq_moe_bm64_and_dense_1x8_6j_property();
    test_mhc_bm64_and_t1_multi_6j_property();
    test_gdn_chunk_wmma3_6j_property();
    test_fitq_plain8_rot128_sp_6j_property();
    test_fitq_signin_dedup_and_reuse_quant_6j_property();
    test_mhc_t1_vec16_and_wmma_hilo_6k_property();
    test_moe_shared_t1_opt_6k_property();
    test_qsa_lazy_and_gdn_wmma_p_6k_property();
    test_fitq_p8_m1_and_packed_lds_6k_property();
    test_fitq_moe_bm64_occ3_and_split_simt_6k_property();
    test_fitq_hs_top16_and_2bit_7a_property();
    test_moe_atomic_w2_7a_property();
    test_gdn_fused_t1_and_rot128_reg_7a_property();
    test_bm16_rows1_fast_path_7a_property();
    test_fitq_wmma_bm16_rows_7b_property();
    test_fitq_wmma_7b_property();
    test_gdn_chunk_wmma3_p_7b_property();
    test_mhc_qsa_7b_property();
    test_gdn_fp16_wmma_9c_property();
    test_qsa_step16_and_sq_lds_9c_property();
    test_mhc_f16_wmma_9c_property();
    test_gdn_fp16_rc_9d2_property();
    test_qsa_qcache_9d3_property();
    test_gdn_256wg_10a1_property();
    test_kv_fp8_10b3_property();
    test_kv_q8_11_1_property();
    test_gdn_fast_prefill_11_2_property();
    test_hc_fuse_write_norm_12_3_property();
    test_hc_int8_w32_12_8_property();
    test_p13_w3_mhc_router_wmma();
    test_p13_w4_dflash_q8();
    test_p14_w2();
    test_p14_w3_dflash_q4();
    test_p14_w3_merge_top16();
    test_p14_w3_p2p_loopback();
    test_p14_w4_p2p();
    test_p15_w2_mhc_router_gdn();
    test_p15_w4_p2p_1wg();
    test_p15_w3_gdn_fast_prefill3();
    test_p16_w12_gdn();
    test_p16_w12_gqa();
    p16w13_gdn_prep_pair_test();
    p16w13_dflash_test();
    p16w14_gqa_test();
    p16w14_mhc_test();
    p16w14_dec_q4_test();
    qwen4_gqa_set_w15_override_for_test(-1);
    gdn_set_w15_override_for_test(-1);
    p16w15_mhc_test();
    p16w15_gqa_gdn_test();
    p16w15_router_df_test();
    qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
    qwen4_gqa_set_w16_override_for_test(-1);
    gdn_set_w16_override_for_test(-1);
    qsa_set_fuse_w16_override_for_test(-1);
    p16w16_mhc_test();
    p16w16_gqa_gdn_test();
    p16w16_dec_fuse_test();
    test_p17_w1_fitq_moe_property();
    test_p17_w1_fitq_hs_top16();
    test_p17_w1_fitq_hs_fallback_prune();
    p17w1_hc_p2p_test();
    p17w2_attn_gdn_test();
    p17w2_fitq_p2p_test();
    q4_set_hc_dec_wmma_p17_override_for_test(-1);
    test_p17_w3_fitq_wmma();
    test_p17_w3_fitq_simt();
    test_p17_w3_mhc_wmma();
    test_p17_w4_gdn_fuse();
    test_p17_w4_fitq_simt();
    test_p17_w4_fitq_wmma();
    q4_set_gdn_rms_fitq_p17_override_for_test(-1);
    magneto::kernels::fitq_set_moe_prep_e256_p17_override_for_test(-1);
    magneto::kernels::fitq_set_rot256_expert_p17_override_for_test(-1);
    magneto::kernels::fitq_set_packed_fused_sk_p17_override_for_test(-1);
    magneto::kernels::fitq_set_moe_bm16_simt_t46_p17_override_for_test(-1);
    magneto::kernels::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
    magneto::kernels::fitq_set_bm16_split_simt_override_for_test(-1);
    q4_set_hc_down_p18_override_for_test(-1);
    q4_set_hc_up_p18_override_for_test(-1);
    q4_router_set_p18_override_for_test(-1);
    test_p18_w3_p2p_wait_relax_gpu();
    test_p18_w4_p2p_gpu();
    test_p18_w2_fuse();
    qwen4_gdn_set_subchunk_p19_override_for_test(-1);
    test_p19_w3_dflash_gpu();
    test_p19_w2_prefill_fuse_gpu();
    qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
    qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
    qwen4_router_set_no_split_p20_override_for_test(-1);
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(-1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(-1);
    qwen4_gdn_set_scan_opt_p20_override_for_test(-1);
    magneto::k_p2p::p2p_set_1wg_wide_p20_override_for_test(-1);
    magneto::k_p2p::p2p_set_8k_bulk_p20_override_for_test(-1);
    set_mhc_dec_occ_p21_override(-1);
    test_p20_w1_mhc_router_gpu();
    test_p20_w3_gqa_gdn_gpu();
    test_p20_w4_p2p_df_gpu();
    qwen4_gqa_set_splitd_p21_override_for_test(-1);
    set_mhc_down_occ_p21_override(-1);
    magneto::k_p2p::set_p2p_pipe_mhc_p21_override(-1);
    test_p21_w1_gqa_gpu();
    test_p21_w3_mhc_p2p_gpu();
    test_p21_w4_runtime_gpu();
    qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
    qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
    set_mhc_dec_fast_p22_override(-1);
    qwen4_dflash_set_fuse_p22_override_for_test(-1);
    qwen4_gdn_set_scan_p22_override_for_test(-1);
    test_p22_w2_router_qsa_gpu();
    test_p22_w3_mhc_dflash_gpu();
    test_p22_w4_gdn_prefill_gpu();
    test_p23_w2_nonmoe_gpu();
    test_p23_w3_spec_gpu();
    test_p23_w4_fitq();
    set_mhc_dec_i8_p24_override(-1);
    set_mhc_pf_bm128_p24_override(-1);
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(-1);
    magneto::kernels::fitq_set_shared_fuse_p24_override_for_test(-1);
    magneto::kernels::fitq_set_pf_1x8_p24_override_for_test(-1);
    run_p24_w1_mhc_tests();
    run_p24_w2_qsa_tests();
    run_p24_w4_fitq_tests();
    run_p25_w1_tree_tests();
    run_p25_w2_fitq_tests();
    set_mhc_cu_p25_override(-1);
    set_hc_wn_down_p25_override(-1);
    magneto::k_p2p::p2p_set_hc_norm_p25_override_for_test(-1);
    qwen4_dflash_set_kern_p25_override_for_test(-1);
    run_p25_w3_mhc_p2p_tests();
    test_p26_calib_property();
    qwen4_dflash_set_fuse_p27_override_for_test(-1);
    p27a_spec_gpu_test();
    p27a_df_kern_gpu_test();
    qwen4_gqa_set_pf_qsa_p27_override_for_test(-1);
    qwen4_gdn_set_pf_p27_override_for_test(-1);
    set_pf_mhc_p27_override(-1);
    p27b_nonmoe_pf_gpu_test();
    set_hc_router_fuse_p28_override(-1);
    set_hc_planar_pf_p28_override(-1);
    CHECK(qwen4_p28_hc_router_gpu_test());
    qwen4_gdn_set_p28_override_for_test(-1);
    magneto::kernels::exl3_hs_set_mall_p28_override_for_test(-1);
    CHECK(qwen4_p28_hs_gdn_gpu_test());
    set_qwen4_gdn_mt_preq_p29_override_for_test(-1);
    CHECK(qwen4_p29_gdn_mt_preq_gpu_test());
    magneto::k_p2p::p2p_set_1wg_opt_p29_override_for_test(-1);
    qwen4_dflash_set_q4_opt_p29_override_for_test(-1);
    CHECK(qwen4_p29_dflash_p2p_gpu_test());
    CHECK(qwen4_p29w2_p2p_mhc_gpu_test());
    CHECK(qwen4_p29w2_df_head_gpu_test());
    CHECK(qwen4_p29w2_hs_p2p_seed_gpu_test());
    qwen4_hc_set_down_p29w3_override_for_test(-1);
    qwen4_hc_set_router_p29w3_override_for_test(-1);
    set_qwen4_gdn_mt_p29w3_override_for_test(-1);
    CHECK(qwen4_p29w3_mhc_fast_gpu_test());
    CHECK(qwen4_p29w3_gdn_gpu_test());
    CHECK(qwen4_p29w3_exl3_w4a8_gpu_test());
    CHECK(qwen4_p29w4_exl3_hs_gpu_test());
    CHECK(qwen4_p29w4_dflash_gpu_test());
    CHECK(qwen4_p29w5_dflash_tp2_gpu_test());
    CHECK(qwen4_p29w6_dflash_tp2_fast_gpu_test());
    CHECK(qwen4_p29w5_mhc_gdn_gpu_test());
    CHECK(qwen4_p29w6_gqa_mhc_gpu_test());
    test_p30_fitq_dflash_ple();
    test_p30_fitq_decode();
    test_p30_fitq_prefill();
    CHECK(qwen4_p30_mhc_p2p_gpu_test());
    test_p30w2_fitq_dense();
    test_p30w2_fitq_moe();
    CHECK(qwen4_p30w2_dflash_mhc_gpu_test());
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(-1);
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(-1);
    p30w2_prefill_attn_gpu_test();
    p31w1_dense_test::run();
    test_p31w1_fitq_moe();
    CHECK(qwen4_p31w1_dflash_mhc_gpu_test());
    magneto::k_p2p::p2p_set_pf_p2p_bulk_all_p31_override_for_test(-1);
    magneto::k_p2p::p2p_set_dec_mwg_p31_override_for_test(-1);
    qwen4_gdn_set_pf_p31_override_for_test(-1);
    qwen4_gdn_set_scan6_opt_p31w2_override_for_test(-1);
    qwen4_gdn_set_prep_p31w2_override_for_test(-1);
    CHECK(qwen4_p31w1_prefill_gdn_p2p_gpu_test());
    magneto::kernels::fitq_p31_dense_set_dec_small_n_override_for_test(-1);
    qwen4_set_mhc_dec_opt_p32_override_for_test(-1);
    qwen4_set_df_tp2_f32_ar_p32_override_for_test(-1);
    CHECK(qwen4_p32_dflash_tp2_tree_gpu_test());
    CHECK(qwen4_p32_fitq_dense_mhc_gpu_test());
    magneto::kernels::fitq_hs_set_2bit_wmma_p33_override_for_test(-1);
    qwen4_set_mhc_down_wmma_p33_override_for_test(-1);
    qwen4_set_mhc_up_opt_p33_override_for_test(-1);
    magneto::kernels::fitq_p33_moe_set_comb_override_for_test(-1);
    magneto::kernels::fitq_p33_moe_set_w13_dec_override_for_test(-1);
    CHECK(qwen4_p33_fitq_hs2_wmma_gpu_test());
    CHECK(qwen4_p33_mhc_wmma_dec_gpu_test());
    CHECK(qwen4_p33_fitq_moe_dec_gpu_test());
    CHECK(qwen4_q4_w10_prefill_gpu_test());
    CHECK(qwen4_w9_fitq2_gdn_gpu_test());
    CHECK(qwen4_subframe_sp_gpu_test());

    // Enigma-labz 1-pass sampled QSA block top-k cutoff (`k_qsa_select_cutoff`): 0-bit-diff vs `k_qsa_select` across
    // uniform, peaked, heavy ties, all-equal (fallback), adversarial anti-sample (fallback), and L<=2051 exact-dense.
    {
        std::printf("[enigma-qsa] 1-pass sampled QSA cutoff 0-bit-diff parity test\n");
        Rng r(0x20261226ULL);
        const std::vector<uint32_t> n_groups_list = {512u, 513u, 2048u, 2049u, 4096u, 8192u, 16384u, 32768u};
        for (uint32_t ng : n_groups_list) {
            const uint32_t T = 6u;
            const uint32_t L = ng * 4u + 2u;
            std::vector<int32_t> pos(T, static_cast<int32_t>(L - 1u));
            std::vector<int32_t> slot(T, 0);
            std::vector<float>   scores(size_t(T) * ng, 0.0f);
            // Row 0: uniform random
            for (uint32_t g = 0; g < ng; ++g) scores[0 * ng + g] = static_cast<float>(r.uni() * 10.0 - 5.0);
            // Row 1: heavy-tail / peaked
            for (uint32_t g = 0; g < ng; ++g) scores[1 * ng + g] = (g % 37u == 0u) ? 10.0f + float(g) * 1e-4f : -1.0f;
            // Row 2: heavy ties at cutoff
            for (uint32_t g = 0; g < ng; ++g) scores[2 * ng + g] = float(g % 7u);
            // Row 3: all identical (forces count > CAP fallback)
            for (uint32_t g = 0; g < ng; ++g) scores[3 * ng + g] = 1.25f;
            // Row 4: adversarial anti-sample (low values at strided sample points, high elsewhere)
            for (uint32_t g = 0; g < ng; ++g) scores[4 * ng + g] = (g % 8u == 0u) ? -100.0f : 5.0f + float(g % 13u);
            // Row 5: L <= 2051 exact-dense check on row 5
            pos[5] = 2050; // L = 2051 -> exact dense [0..2050]

            auto dpos = dup(pos), dslot = dup(slot), dsc = dup(scores);
            auto dsel_ref = dalloc(T * kSelStride * 4u), dcnt_ref = dalloc(T * 4u);
            auto dsel_cut = dalloc(T * kSelStride * 4u), dcnt_cut = dalloc(T * 4u);
            CHECK(qwen4_launch_qsa_select_ref_for_test(gpu.st->native_handle(), dpos.dev_ptr(), dslot.dev_ptr(),
                                                       dsc.dev_ptr(), ng, dsel_ref.dev_ptr(), dcnt_ref.dev_ptr(), T) == 0);
            CHECK(qwen4_launch_qsa_select_cutoff_for_test(gpu.st->native_handle(), dpos.dev_ptr(), dslot.dev_ptr(),
                                                          dsc.dev_ptr(), ng, dsel_cut.dev_ptr(), dcnt_cut.dev_ptr(), T) == 0);
            CHECK_OK(gpu.st->synchronize());
            auto sref = dl<int32_t>(dsel_ref.view(), T * kSelStride), cref = dl<int32_t>(dcnt_ref.view(), T);
            auto scut = dl<int32_t>(dsel_cut.view(), T * kSelStride), ccut = dl<int32_t>(dcnt_cut.view(), T);
            for (uint32_t t = 0; t < T; ++t) {
                CHECK(ccut[t] == cref[t]);
                const uint32_t n = static_cast<uint32_t>(std::max(0, cref[t]));
                for (uint32_t i = 0; i < n; ++i) {
                    CHECK(scut[t * kSelStride + i] == sref[t * kSelStride + i]);
                }
            }
            // Verify L <= 2051 exact dense invariant on row 5.
            CHECK(ccut[5] == 2051);
            for (int32_t i = 0; i < 2051; ++i) CHECK(scut[5 * kSelStride + size_t(i)] == i);
        }
        std::printf("  ok   1-pass sampled QSA cutoff 0-bit-diff PASS across ng=512..32768 + exact-dense L<=2051\n");
    }

    if (g_failures == 0) test_qwen4_mhc_fitq2_p33(*gpu.dev);
    test_qwen4_wht_q4_kv_gpu();

    gpu.stage.reset();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_qwen4_kernels_gpu: FAILED\n");
        return 1;
    }
    std::printf("test_qwen4_kernels_gpu: PASSED\n");
    return 0;
}
