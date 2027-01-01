// models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp — G0-N / G1-N GPU tests for NemoChonk. CTest labels:
// `gpu;model;nemochonk`. SELF-CONTAINED: no checkpoint, tokenizer or golden files are read; every input is generated
// in-process from a fixed seed.
//
// PURE C++20 host test (zero HIP headers): all device interaction goes through the `magneto` HAL (`HipDevice`,
// `DeviceBuffer`, `HipStream::upload_sync / download_sync`). Every kernel is checked against an independent FP64 CPU
// reference written here, which rounds to BF16 exactly where `nemochonk_graph.hpp` (equations block) and the kernel
// headers say the GPU does: wide-residual streams after init and after every write, GDP decay / beta / Householder
// output, the indexer weights w_idx; the MoE stage-1 intermediate stays F32.
//
// Coverage:
//   1. TP vocab-sharded embedding gather; wide residual init / read+RMSNorm / write (with and without extra_update)
//      on BF16 [T, num_streams, dim] streams
//   2. LayerNorm (indexer q_input_norm / k_norm) and plain BF16 RMSNorm
//   3. GDP: causal conv1d + SiLU (separate q / k / v conv weights; ragged 2-sequence prefill, batched decode on the
//      saved records, a restart from a mid-prefill per-token record, a T >= 64 chunk-parallel step), split_qkv,
//      rank-3 Householder recurrence (BF16 outputs + final F32 state records + bit-exact conv records), gated RMSNorm
//      (shared [64] and per-channel [nh * 64] weights); pack_qkv / split_qkv bit-exact round trip
//   4. clamped ReLU^2 (16 tanh clamp, large magnitudes)
//   5. MXFP4 E2M1 + UE8M0 dequant (all 16 codes x several exponents) and the routed MXFP4 MoE forward (F32 stage 1,
//      invalid expert ids skipped, decode T <= 16 rows bit-identical to the same rows in a T > 16 launch)
//   5b. grouped-expert WMMA MoE prefill (on-device bucketing, multi-tile experts, invalid ids) vs FP64, vs SIMT, and
//       run-to-run determinism
//   5c. trunk linear ops: per-row FP8 E4M3FN quantization (scale = amax / 448, RNE bound), FP8 -> BF16 dequant
//       (bit-exact), grouped BF16 / FP8 GEMV (ldc + column offset, multi-chunk LDS, R = 1 vs R = 5 / 16 bit-identical
//       rows), device argmax (NaN -> -inf, lowest id on ties, all-NaN row)
//   6. router top-k: sigmoid + bias key (bias on scores and on logits), ties -> lowest expert id, normalized *
//      routed_scale
//   7. DSA: paged KV / indexer-key write (non-identity page table), indexer top-k (exact-dense L <= topk with -1
//      padding vs sparse L > topk, all-tie -> lowest positions) and sparse MQA vs dense softmax over the selected
//      keys (plus the dense no-topk path)
//   8. Full NemoChonkGraph on a synthetic tiny checkpoint ("M-*E": GDP + dense FFN, DSA + shortcut MoE) bound by the
//      real Mistral tensor names: prefill logits vs the FP64 reference (max_abs_diff < 2e-2, nonfinite == 0),
//      prefill == decode parity, ragged multi-sequence batches, chunked prefill parity, rollback / snapshot replay;
//      TP = 1 with the fused wqkv and with the 3-GEMM + pack_qkv path; TP = 2 (sharded views) when a second GPU can
//      be opened, else SKIP that part.
//
// Skips cleanly (exit 0) ONLY when no GPU device can be opened; otherwise returns non-zero on any failure.

#include "nemochonk_graph.hpp"
#include "nemochonk_state.hpp"

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_linear.hpp"
#include "nemochonk_r2_helpers.hpp"
#include "nemochonk_mtp_ops.hpp"
#include "nemochonk_wide_gdp.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace magneto;
using namespace magneto::nemochonk;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);      \
            std::fprintf(stderr, __VA_ARGS__);                             \
            std::fprintf(stderr, "\n");                                    \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

#define ST(expr)                                                                                      \
    do {                                                                                              \
        ::magneto::Status _s = (expr);                                                                \
        if (!_s.ok()) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
            ++g_fail;                                                                                 \
            return;                                                                                   \
        }                                                                                             \
    } while (0)

// ============================================================================
// Numerics helpers
// ============================================================================
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}
double rb(double x) { return double(bf2f(f2bf(float(x)))); }
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigm(x); }
double softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
double relu2c(double x, double c) {
    const double y = std::max(0.0, c * std::tanh(x / c));
    return y * y;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        const double u1 = std::max(uni(), 1e-300), u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

std::vector<float> randn_bf(Rng& r, size_t n, double sd, double mean = 0.0) {
    std::vector<float> v(n);
    for (float& x : v) x = float(rb(mean + sd * r.normal()));
    return v;
}
std::vector<float> randn_f32(Rng& r, size_t n, double sd, double mean = 0.0) {
    std::vector<float> v(n);
    for (float& x : v) x = float(mean + sd * r.normal());
    return v;
}

struct Diff {
    double   max_abs   = 0.0;
    uint64_t nonfinite = 0;
};
template <class A, class B>
Diff diff(const A& got, const B& ref, size_t n) {
    Diff d;
    for (size_t i = 0; i < n; ++i) {
        const double g = double(got[i]);
        if (!std::isfinite(g)) {
            ++d.nonfinite;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(g - double(ref[i])));
    }
    return d;
}
// Relative-to-magnitude check: |g - r| <= tol * max(1, |r|).
template <class A, class B>
bool close_rel(const A& got, const B& ref, size_t n, double tol, double* worst) {
    double w = 0.0;
    bool   ok = true;
    for (size_t i = 0; i < n; ++i) {
        const double g = double(got[i]), r = double(ref[i]);
        const double e = std::fabs(g - r) / std::max(1.0, std::fabs(r));
        if (!std::isfinite(g) || e > tol) ok = false;
        if (std::isfinite(e)) w = std::max(w, e);
    }
    if (worst) *worst = w;
    return ok;
}
// Exact (value) equality count; -0 == +0.
template <class A, class B>
uint64_t mismatches(const A& got, const B& ref, size_t n) {
    uint64_t m = 0;
    for (size_t i = 0; i < n; ++i) m += double(got[i]) != double(ref[i]);
    return m;
}

// ============================================================================
// GPU helpers
// ============================================================================
struct Gpu {
    std::unique_ptr<HipDevice> dev;
    std::vector<DeviceBuffer>  keep;
    HipStream& st() { return dev->compute_stream(); }
};

// Zero-filled allocation; the returned view is EXACTLY `bytes` long (the kernels classify some weights by view size).
DeviceView galloc(Gpu& g, uint64_t bytes) {
    DeviceBuffer b;
    if (!g.dev->alloc_device(std::max<uint64_t>(bytes, 256u), &b).ok()) return DeviceView{};
    (void)g.st().memset_async(b.view(), 0u, b.size());
    (void)g.st().synchronize();
    const DeviceView v = b.view(0, std::max<uint64_t>(bytes, 1u));
    g.keep.push_back(std::move(b));
    return v;
}
DeviceView up_bf(Gpu& g, const std::vector<float>& h) {
    std::vector<uint16_t> b(h.size());
    for (size_t i = 0; i < h.size(); ++i) b[i] = f2bf(h[i]);
    const DeviceView v = galloc(g, b.size() * 2u);
    if (v.valid() && !b.empty()) (void)g.st().upload_sync(b.data(), v, b.size() * 2u);
    return v;
}
DeviceView up_f32(Gpu& g, const std::vector<float>& h) {
    const DeviceView v = galloc(g, h.size() * 4u);
    if (v.valid() && !h.empty()) (void)g.st().upload_sync(h.data(), v, h.size() * 4u);
    return v;
}
DeviceView up_i32(Gpu& g, const std::vector<int32_t>& h) {
    const DeviceView v = galloc(g, h.size() * 4u);
    if (v.valid() && !h.empty()) (void)g.st().upload_sync(h.data(), v, h.size() * 4u);
    return v;
}
DeviceView up_u8(Gpu& g, const std::vector<uint8_t>& h) {
    const DeviceView v = galloc(g, h.size());
    if (v.valid() && !h.empty()) (void)g.st().upload_sync(h.data(), v, h.size());
    return v;
}
std::vector<float> dn_bf(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<uint16_t> b(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n * 2u), b.data(), n * 2u);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = bf2f(b[i]);
    return f;
}
std::vector<float> dn_f32(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<float> f(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n * 4u), f.data(), n * 4u);
    return f;
}
std::vector<int32_t> dn_i32(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<int32_t> f(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n * 4u), f.data(), n * 4u);
    return f;
}

// ============================================================================
// FP64 reference primitives (row-major; W is [N, K] "out x in")
// ============================================================================
using Vec = std::vector<double>;

Vec matmul(const Vec& x, uint32_t T, uint32_t K, const std::vector<float>& W, uint32_t N, double alpha = 1.0) {
    Vec y(size_t(T) * N, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += x[size_t(t) * K + k] * double(W[size_t(n) * K + k]);
            y[size_t(t) * N + n] = alpha * acc;
        }
    }
    return y;
}
Vec round_bf(Vec v) {
    for (double& x : v) x = rb(x);
    return v;
}
Vec to_vec(const std::vector<float>& f) { return Vec(f.begin(), f.end()); }
std::vector<float> concat(std::vector<float> a, const std::vector<float>& b, const std::vector<float>& c) {
    a.insert(a.end(), b.begin(), b.end());
    a.insert(a.end(), c.begin(), c.end());
    return a;
}

// Wide residual. Streams S [T][nres][dim] hold BF16 values (the device stores BF16).
Vec ref_read_rmsnorm(const Vec& S, uint32_t T, uint32_t nres, uint32_t dim, const std::vector<float>& rl,
                     const std::vector<float>& w, double eps) {
    Vec out(size_t(T) * dim);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<double> x(dim, 0.0);
        for (uint32_t s = 0; s < nres; ++s) {
            const double c = sigm(double(rl[s]));
            for (uint32_t d = 0; d < dim; ++d) x[d] += c * S[(size_t(t) * nres + s) * dim + d];
        }
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double inv = 1.0 / std::sqrt(ss / dim + eps);
        for (uint32_t d = 0; d < dim; ++d) out[size_t(t) * dim + d] = rb(x[d] * inv * double(w[d]));
    }
    return out;
}
// S = bf16(S * (1 - max_forget * sigmoid(-kl[s])) + (u + extra) * 2 * sigmoid(wl[s])).
void ref_write(Vec& S, uint32_t T, uint32_t nres, uint32_t dim, const Vec& u, const Vec* extra,
               const std::vector<float>& wl, const std::vector<float>& kl, double max_forget) {
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < nres; ++s) {
            const double w = 2.0 * sigm(double(wl[s]));
            const double r = 1.0 - max_forget * sigm(-double(kl[s]));
            for (uint32_t d = 0; d < dim; ++d) {
                double upd = u[size_t(t) * dim + d];
                if (extra) upd += (*extra)[size_t(t) * dim + d];
                double& v = S[(size_t(t) * nres + s) * dim + d];
                v         = rb(v * r + upd * w);   // streams are BF16 on the device
            }
        }
    }
}
Vec ref_rmsnorm(const Vec& x, uint32_t rows, uint32_t cols, const std::vector<float>& w, double eps) {
    Vec y(x.size());
    for (uint32_t t = 0; t < rows; ++t) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += x[size_t(t) * cols + c] * x[size_t(t) * cols + c];
        const double inv = 1.0 / std::sqrt(ss / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) y[size_t(t) * cols + c] = rb(x[size_t(t) * cols + c] * inv * double(w[c]));
    }
    return y;
}
Vec ref_layernorm(const Vec& x, uint32_t rows, uint32_t cols, const std::vector<float>& w, const std::vector<float>& b,
                  double eps) {
    Vec y(x.size());
    for (uint32_t t = 0; t < rows; ++t) {
        double m = 0.0, v = 0.0;
        for (uint32_t c = 0; c < cols; ++c) m += x[size_t(t) * cols + c];
        m /= cols;
        for (uint32_t c = 0; c < cols; ++c) v += (x[size_t(t) * cols + c] - m) * (x[size_t(t) * cols + c] - m);
        v /= cols;
        const double inv = 1.0 / std::sqrt(v + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            y[size_t(t) * cols + c] = rb((x[size_t(t) * cols + c] - m) * inv * double(w[c]) + double(b[c]));
        }
    }
    return y;
}

// ---- GDP reference (one sequence, explicit state) ----
struct GdpGeom {
    uint32_t nh = 0, hr = 3, K = 4;
    uint32_t q_dim() const { return nh * kNcGdpDk; }
    uint32_t k_dim() const { return hr * nh * kNcGdpDk; }
    uint32_t v_dim() const { return hr * nh * kNcGdpDv; }
    uint32_t C() const { return q_dim() + k_dim() + v_dim(); }
    uint32_t od() const { return nh * kNcGdpDv; }
};
struct GdpState {
    std::vector<double> S;      // [nh][64][128]
    std::vector<double> hist;   // [K-1][C] raw (bf16) input rows, oldest first (== the device conv record)
};
GdpState gdp_zero_state(const GdpGeom& g) {
    GdpState s;
    s.S.assign(size_t(g.nh) * kNcGdpDv * kNcGdpDk, 0.0);
    s.hist.assign(size_t(g.K - 1u) * g.C(), 0.0);
    return s;
}
// One token: x = raw packed qkv row [C] (bf16 values), dec [nh], bl [nh * hr] (bf16 values); conv_w = q|k|v conv
// weights concatenated [C][K]. Writes conv_out [C] = bf16(silu(conv)) and o [nh * 64] = bf16(S q).
void ref_gdp_token(const GdpGeom& g, GdpState& st, const double* x, const double* dec, const double* bl,
                   const std::vector<float>& conv_w, const std::vector<float>& A_log, const std::vector<float>& dt_bias,
                   double* conv_out, double* o) {
    const uint32_t C = g.C(), K = g.K;
    for (uint32_t c = 0; c < C; ++c) {
        double acc = 0.0;
        for (uint32_t j = 0; j < K; ++j) {
            const double v = (j + 1u < K) ? st.hist[size_t(j) * C + c] : x[c];
            acc += double(conv_w[size_t(c) * K + j]) * v;
        }
        conv_out[c] = rb(silu(acc));
    }
    for (uint32_t j = 0; j + 2u < K; ++j) {
        std::copy_n(st.hist.begin() + size_t(j + 1u) * C, C, st.hist.begin() + size_t(j) * C);
    }
    std::copy_n(x, C, st.hist.begin() + size_t(K - 2u) * C);

    const double* cv = conv_out;
    for (uint32_t h = 0; h < g.nh; ++h) {
        double q[kNcGdpDk];
        double qs = 0.0;
        for (uint32_t i = 0; i < kNcGdpDk; ++i) {
            q[i] = cv[h * kNcGdpDk + i];
            qs += q[i] * q[i];
        }
        const double qn = 1.0 / std::sqrt(qs + double(kNcL2Eps)) / std::sqrt(double(kNcGdpDk));
        for (double& v : q) v *= qn;
        const double gg = -std::exp(double(A_log[h])) * softplus(dec[h] + double(dt_bias[h]));
        double*      S  = st.S.data() + size_t(h) * kNcGdpDv * kNcGdpDk;
        for (uint32_t r = 0; r < g.hr; ++r) {
            double        k[kNcGdpDk];
            double        ks = 0.0;
            const double* kp = cv + g.q_dim() + (size_t(h) * g.hr + r) * kNcGdpDk;
            for (uint32_t i = 0; i < kNcGdpDk; ++i) {
                k[i] = kp[i];
                ks += k[i] * k[i];
            }
            const double kn = 1.0 / std::sqrt(ks + double(kNcL2Eps));
            for (double& v : k) v *= kn;
            const double* vp   = cv + g.q_dim() + g.k_dim() + (size_t(h) * g.hr + r) * kNcGdpDv;
            const double  beta = sigm(bl[size_t(h) * g.hr + r]);
            if (r == 0u) {
                const double e = std::exp(gg);
                for (size_t i = 0; i < size_t(kNcGdpDv) * kNcGdpDk; ++i) S[i] *= e;
            }
            for (uint32_t i = 0; i < kNcGdpDv; ++i) {
                double sk = 0.0;
                for (uint32_t j = 0; j < kNcGdpDk; ++j) sk += S[i * kNcGdpDk + j] * k[j];
                const double dlt = beta * (vp[i] - sk);
                for (uint32_t j = 0; j < kNcGdpDk; ++j) S[i * kNcGdpDk + j] += dlt * k[j];
            }
        }
        for (uint32_t i = 0; i < kNcGdpDv; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < kNcGdpDk; ++j) acc += S[i * kNcGdpDk + j] * q[j];
            o[h * kNcGdpDv + i] = rb(acc);
        }
    }
}
// T tokens of ONE sequence: qkv [T][C], dec [T][nh], bl [T][nh * hr].
void ref_gdp_seq(const GdpGeom& g, GdpState& st, const Vec& qkv, const Vec& dec, const Vec& bl, uint32_t T,
                 const std::vector<float>& conv_w, const std::vector<float>& A_log, const std::vector<float>& dt_bias,
                 Vec* conv_out, Vec* o) {
    const uint32_t C = g.C();
    conv_out->assign(size_t(T) * C, 0.0);
    o->assign(size_t(T) * g.od(), 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        ref_gdp_token(g, st, qkv.data() + size_t(t) * C, dec.data() + size_t(t) * g.nh, bl.data() + size_t(t) * g.nh * g.hr,
                      conv_w, A_log, dt_bias, conv_out->data() + size_t(t) * C, o->data() + size_t(t) * g.od());
    }
}
// y = bf16(rmsnorm_head(o * silu(gate)) * w), w per-channel [nh * 64] or shared [64].
Vec ref_gated_norm(const Vec& o, const Vec& gate, uint32_t T, uint32_t nh, const std::vector<float>& w) {
    const uint32_t hd = kNcGdpNormGroup, cols = nh * hd;
    const bool     per_ch = w.size() == size_t(cols);
    Vec            y(size_t(T) * cols);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < nh; ++h) {
            const size_t base = size_t(t) * cols + size_t(h) * hd;
            double       ss   = 0.0;
            double       v[kNcGdpNormGroup];
            for (uint32_t i = 0; i < hd; ++i) {
                v[i] = o[base + i] * silu(gate[base + i]);
                ss += v[i] * v[i];
            }
            const double inv = 1.0 / std::sqrt(ss / hd + double(kNcRmsEps));
            for (uint32_t i = 0; i < hd; ++i) y[base + i] = rb(v[i] * inv * double(w[per_ch ? h * hd + i : i]));
        }
    }
    return y;
}

// ---- MXFP4 ----
constexpr double kE2M1[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
double ue8m0(uint8_t b) { return std::ldexp(1.0, int(b) - 127); }
// blocks [rows][cols/2] (low nibble = even column), scales [rows][cols/32]
std::vector<float> mxfp4_dequant(const uint8_t* blocks, const uint8_t* scales, uint32_t rows, uint32_t cols) {
    std::vector<float> w(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const uint8_t byte = blocks[size_t(r) * (cols / 2u) + c / 2u];
            const uint8_t nib  = (c & 1u) ? uint8_t(byte >> 4) : uint8_t(byte & 0xFu);
            w[size_t(r) * cols + c] = float(kE2M1[nib] * ue8m0(scales[size_t(r) * (cols / 32u) + c / 32u]));
        }
    }
    return w;
}
// RNE-ish quantizer: per 32-block scale 2^ceil(log2(amax/6)), nearest E2M1 code (ties -> even code index).
void mxfp4_quant(const std::vector<float>& w, uint32_t rows, uint32_t cols, std::vector<uint8_t>* blocks,
                 std::vector<uint8_t>* scales) {
    blocks->assign(size_t(rows) * cols / 2u, 0u);
    scales->assign(size_t(rows) * cols / 32u, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < cols / 32u; ++b) {
            double amax = 0.0;
            for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(double(w[size_t(r) * cols + b * 32u + i])));
            int e = amax > 0.0 ? int(std::ceil(std::log2(amax / 6.0))) : -126;
            e     = std::clamp(e, -126, 127);
            (*scales)[size_t(r) * (cols / 32u) + b] = uint8_t(e + 127);
            const double sc = std::ldexp(1.0, e);
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint32_t c    = b * 32u + i;
                const double   x    = double(w[size_t(r) * cols + c]) / sc;
                uint8_t        best = 0;
                double         be   = 1e300;
                for (uint8_t q = 0; q < 16u; ++q) {
                    const double e2 = std::fabs(kE2M1[q] - x);
                    if (e2 < be || (e2 == be && (q & 1u) == 0u)) {
                        be   = e2;
                        best = q;
                    }
                }
                uint8_t& byte = (*blocks)[size_t(r) * (cols / 2u) + c / 2u];
                byte          = (c & 1u) ? uint8_t((byte & 0x0Fu) | (best << 4)) : uint8_t((byte & 0xF0u) | best);
            }
        }
    }
}

// ---- router: p = sigmoid(logit); key = (bias_on_logits ? logit : p) + bias (F32); w = p / sum * scale ----
void ref_router(const Vec& logits, const std::vector<float>& bias, uint32_t T, uint32_t E, uint32_t k, double scale,
                bool bias_on_logits, std::vector<int32_t>* ids, std::vector<double>* w) {
    ids->assign(size_t(T) * k, 0);
    w->assign(size_t(T) * k, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> p(E), key(E);
        for (uint32_t e = 0; e < E; ++e) {
            const float lg = float(logits[size_t(t) * E + e]);
            p[e]           = float(sigm(double(lg)));
            key[e]         = (bias_on_logits ? lg : p[e]) + bias[e];
        }
        std::vector<int32_t> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return key[size_t(a)] > key[size_t(b)]; });
        double s = 0.0;
        for (uint32_t i = 0; i < k; ++i) s += double(p[size_t(idx[i])]);
        for (uint32_t i = 0; i < k; ++i) {
            (*ids)[size_t(t) * k + i] = idx[i];
            (*w)[size_t(t) * k + i]   = double(p[size_t(idx[i])]) / s * scale;
        }
    }
}

// ---- routed MXFP4 experts (dequantized weights W1 [E][I][lat], W2 [E][lat][I]) ----
// Stage 1 stays F32 (no BF16 rounding of W1 z nor of clamped_relu2); stage 2 sums k in order -> BF16 once.
Vec ref_moe(const Vec& z, uint32_t T, const std::vector<int32_t>& ids, const std::vector<double>& w, uint32_t k,
            const std::vector<float>& W1, const std::vector<float>& W2, uint32_t E, uint32_t I, uint32_t lat,
            double clamp) {
    Vec y(size_t(T) * lat, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        Vec acc(lat, 0.0);
        for (uint32_t j = 0; j < k; ++j) {
            const int32_t id = ids[size_t(t) * k + j];
            if (id < 0 || uint32_t(id) >= E) continue;
            const size_t e = size_t(id);
            Vec          a(I);
            for (uint32_t i = 0; i < I; ++i) {
                double h = 0.0;
                for (uint32_t c = 0; c < lat; ++c) h += double(W1[(e * I + i) * lat + c]) * z[size_t(t) * lat + c];
                a[i] = relu2c(h, clamp);
            }
            for (uint32_t c = 0; c < lat; ++c) {
                double o = 0.0;
                for (uint32_t i = 0; i < I; ++i) o += double(W2[(e * lat + c) * I + i]) * a[i];
                acc[c] += w[size_t(t) * k + j] * o;
            }
        }
        for (uint32_t c = 0; c < lat; ++c) y[size_t(t) * lat + c] = rb(acc[c]);
    }
    return y;
}

// ---- DSA indexer selection + attention (one sequence; keys 0..pos) ----
// wi_t = the (already weights_scale-scaled) indexer weights of token t. Returns ascending positions.
std::vector<int32_t> ref_select(const Vec& qi_t, const Vec& wi_t, const Vec& ki, uint32_t pos, uint32_t ih, uint32_t ihd,
                                uint32_t topk) {
    std::vector<int32_t> sel;
    if (pos + 1u <= topk) {
        for (uint32_t j = 0; j <= pos; ++j) sel.push_back(int32_t(j));
        return sel;
    }
    std::vector<double> sc(pos + 1u, 0.0);
    for (uint32_t j = 0; j <= pos; ++j) {
        for (uint32_t h = 0; h < ih; ++h) {
            double d = 0.0;
            for (uint32_t c = 0; c < ihd; ++c) d += qi_t[size_t(h) * ihd + c] * ki[size_t(j) * ihd + c];
            sc[j] += wi_t[h] * std::max(0.0, d);
        }
    }
    std::vector<int32_t> idx(pos + 1u);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return sc[size_t(a)] > sc[size_t(b)]; });
    sel.assign(idx.begin(), idx.begin() + topk);
    std::sort(sel.begin(), sel.end());
    return sel;
}
Vec ref_mqa(const Vec& q_t, const Vec& kc, const Vec& vc, const std::vector<int32_t>& sel, uint32_t nq, uint32_t hd) {
    Vec out(size_t(nq) * hd, 0.0);
    for (uint32_t h = 0; h < nq; ++h) {
        std::vector<double> lg(sel.size());
        double              mx = -1e300;
        for (size_t i = 0; i < sel.size(); ++i) {
            double d = 0.0;
            for (uint32_t c = 0; c < hd; ++c) d += q_t[size_t(h) * hd + c] * kc[size_t(sel[i]) * hd + c];
            lg[i] = d / std::sqrt(double(hd));
            mx    = std::max(mx, lg[i]);
        }
        double s = 0.0;
        for (double& x : lg) {
            x = std::exp(x - mx);
            s += x;
        }
        for (size_t i = 0; i < sel.size(); ++i) {
            for (uint32_t c = 0; c < hd; ++c) out[size_t(h) * hd + c] += lg[i] / s * vc[size_t(sel[i]) * hd + c];
        }
        for (uint32_t c = 0; c < hd; ++c) out[size_t(h) * hd + c] = rb(out[size_t(h) * hd + c]);
    }
    return out;
}

// =====================================================================================================================
// 1. Embedding gather + wide residual
// =====================================================================================================================
void test_wide_residual(Gpu& g) {
    Rng            rng(1);
    const uint32_t T = 5, dim = 256, S = kNcNumResiduals;

    // (a) TP vocab-sharded gather: this card owns rows [32, 64) of a 64-row table; other ids give zero rows.
    {
        const uint32_t             V = 64, vb = 32, ve = 64;
        const auto                 table = randn_bf(rng, size_t(V) * dim, 1.0);
        const std::vector<float>   shard(table.begin() + ptrdiff_t(vb) * dim, table.end());
        const std::vector<int32_t> ids = {0, 33, 63, 31, 32, 7, 40};
        const uint32_t             n   = uint32_t(ids.size());
        const DeviceView dids = up_i32(g, ids), demb = up_bf(g, shard), dout = galloc(g, size_t(n) * dim * 2u);
        ST(launch_embed_gather_tp(g.st(), dids, demb, dout, n, dim, vb, ve));
        const auto got = dn_bf(g, dout, size_t(n) * dim);
        uint64_t   bad = 0;
        for (uint32_t t = 0; t < n; ++t) {
            const bool own = ids[t] >= int32_t(vb) && ids[t] < int32_t(ve);
            for (uint32_t d = 0; d < dim; ++d) {
                const float want = own ? table[size_t(ids[t]) * dim + d] : 0.0f;
                bad += got[size_t(t) * dim + d] != want;
            }
        }
        CHECK(bad == 0u, "embed_gather_tp: %llu mismatches (must be bit-exact)", (unsigned long long)bad);
    }

    // (b) init: bit-exact replication into BF16 [T, S, dim].
    const auto       x  = randn_bf(rng, size_t(T) * dim, 1.0);
    const DeviceView dx = up_bf(g, x), ds = galloc(g, size_t(T) * S * dim * 2u);
    ST(launch_wide_residual_init(g.st(), dx, ds, T, S, dim));
    const auto s0       = dn_bf(g, ds, size_t(T) * S * dim);
    uint64_t   bad_init = 0;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t s = 0; s < S; ++s)
            for (uint32_t d = 0; d < dim; ++d) bad_init += s0[(size_t(t) * S + s) * dim + d] != x[size_t(t) * dim + d];
    CHECK(bad_init == 0u, "wide_residual_init: %llu mismatches", (unsigned long long)bad_init);

    // (c) read + RMSNorm.
    const auto Sb = randn_bf(rng, size_t(T) * S * dim, 1.0);
    const auto rl = randn_f32(rng, S, 0.7);
    const auto wl = randn_f32(rng, S, 0.7);
    const auto kl = randn_f32(rng, S, 0.7);
    const auto nw = randn_bf(rng, dim, 0.1, 1.0);
    const DeviceView dS = up_bf(g, Sb), drl = up_f32(g, rl), dwl = up_f32(g, wl), dkl = up_f32(g, kl), dnw = up_bf(g, nw);
    const DeviceView dout = galloc(g, size_t(T) * dim * 2u);
    ST(launch_wide_residual_read_rmsnorm(g.st(), dS, drl, dnw, dout, T, S, dim, kNcRmsEps));
    const Vec ref   = ref_read_rmsnorm(to_vec(Sb), T, S, dim, rl, nw, kNcRmsEps);
    double    worst = 0.0;
    CHECK(close_rel(dn_bf(g, dout, size_t(T) * dim), ref, size_t(T) * dim, 1e-2, &worst),
          "wide_residual_read_rmsnorm: worst rel err %.3e", worst);

    // (d) write (BF16 result; one BF16 ulp of slack for device expf vs host exp at RNE boundaries).
    for (int with_extra = 0; with_extra < 2; ++with_extra) {
        const auto       u   = randn_bf(rng, size_t(T) * dim, 1.0);
        const auto       e   = randn_bf(rng, size_t(T) * dim, 1.0);
        const DeviceView dS2 = up_bf(g, Sb), du = up_bf(g, u), de = up_bf(g, e);
        ST(launch_wide_residual_write(g.st(), dS2, du, with_extra ? de : DeviceView{}, dwl, dkl, kNcMaxForget, T, S,
                                      dim));
        Vec       Sr = to_vec(Sb);
        const Vec ev = to_vec(e);
        ref_write(Sr, T, S, dim, to_vec(u), with_extra ? &ev : nullptr, wl, kl, double(kNcMaxForget));
        CHECK(close_rel(dn_bf(g, dS2, size_t(T) * S * dim), Sr, size_t(T) * S * dim, 1e-2, &worst),
              "wide_residual_write(extra=%d): worst rel err %.3e", with_extra, worst);
    }
}

// =====================================================================================================================
// 2. LayerNorm / RMSNorm
// =====================================================================================================================
void test_norms(Gpu& g) {
    Rng rng(2);
    for (uint32_t cols : {128u, 256u}) {
        const uint32_t rows = 7;
        const auto     x    = randn_bf(rng, size_t(rows) * cols, 2.0, 0.5);
        const auto     w    = randn_bf(rng, cols, 0.2, 1.0);
        const auto     b    = randn_bf(rng, cols, 0.1);
        const DeviceView dx = up_bf(g, x), dw = up_bf(g, w), db = up_bf(g, b), dy = galloc(g, size_t(rows) * cols * 2u);
        ST(launch_layernorm_bf16(g.st(), dx, dw, db, dy, rows, cols, kNcIndexerLnEps));
        double worst = 0.0;
        CHECK(close_rel(dn_bf(g, dy, size_t(rows) * cols), ref_layernorm(to_vec(x), rows, cols, w, b, kNcIndexerLnEps),
                        size_t(rows) * cols, 1e-2, &worst),
              "layernorm_bf16 cols=%u: worst rel err %.3e", cols, worst);
        ST(launch_rmsnorm_bf16(g.st(), dx, dw, dy, rows, cols, kNcRmsEps));
        CHECK(close_rel(dn_bf(g, dy, size_t(rows) * cols), ref_rmsnorm(to_vec(x), rows, cols, w, kNcRmsEps),
                        size_t(rows) * cols, 1e-2, &worst),
              "rmsnorm_bf16 cols=%u: worst rel err %.3e", cols, worst);
    }
}

// =====================================================================================================================
// 3. GDP conv1d + split + rank-3 Householder + gated RMSNorm (ragged prefill, batched decode on the saved records,
//    restart from a per-token mid-prefill record, T >= 64 chunk-parallel conv step)
// =====================================================================================================================
void test_gdp(Gpu& g) {
    Rng     rng(3);
    GdpGeom geo;
    geo.nh               = 2;
    const uint32_t C     = geo.C(), K = geo.K, nh = geo.nh, hr = geo.hr, od = geo.od();
    const uint32_t qd    = geo.q_dim(), kd = geo.k_dim(), vd = geo.v_dim();
    const auto     cwq   = randn_bf(rng, size_t(qd) * K, 0.4);
    const auto     cwk   = randn_bf(rng, size_t(kd) * K, 0.4);
    const auto     cwv   = randn_bf(rng, size_t(vd) * K, 0.4);
    const auto     convw = concat(cwq, cwk, cwv);   // reference [C][K]
    std::vector<float> A_log(nh), dt_bias = randn_f32(rng, nh, 0.5);
    for (float& a : A_log) a = float(std::log(1.0 + 15.0 * rng.uni()));
    const auto onorm_sh = randn_bf(rng, kNcGdpNormGroup, 0.1, 1.0);   // shared [64]
    const auto onorm_ch = randn_bf(rng, od, 0.1, 1.0);                // per-channel [nh * 64]

    // Three records per kind; record layout identical to NemoChonkStatePool (one layer).
    constexpr uint32_t  kRecs    = 3;
    const uint64_t      conv_rec = nc_align256(uint64_t(K - 1u) * C * 2u);
    const uint64_t      st_rec   = nc_align256(uint64_t(nh) * kNcGdpDv * kNcGdpDk * 4u);
    const DeviceView    conv_buf = galloc(g, kRecs * conv_rec), st_buf = galloc(g, kRecs * st_rec);
    const SlotStateView conv_sv{conv_buf, conv_rec}, ssm_sv{st_buf, st_rec};
    const DeviceView    dcwq = up_bf(g, cwq), dcwk = up_bf(g, cwk), dcwv = up_bf(g, cwv);
    const DeviceView    dA = up_f32(g, A_log), ddt = up_f32(g, dt_bias);
    const DeviceView    dnw_sh = up_bf(g, onorm_sh), dnw_ch = up_bf(g, onorm_ch);
    std::array<GdpState, kRecs> ref_rec{gdp_zero_state(geo), gdp_zero_state(geo), gdp_zero_state(geo)};

    struct Step {
        std::vector<uint32_t>                    lens;
        std::vector<int32_t>                     in;      // per sequence
        std::vector<int32_t>                     last;    // record written after each sequence's last token
        std::vector<std::pair<uint32_t, int32_t>> extra;  // (launch token row, record) intermediate writes
    };
    const Step steps[4] = {
        {{5u, 3u}, {-1, -1}, {0, 1}, {{2u, 2}}},   // ragged prefill; seq 0 also records its token 2 into record 2
        {{1u, 1u}, {0, 1}, {0, 1}, {}},            // batched decode, in place
        {{2u, 1u}, {0, 2}, {0, 1}, {}},            // seq 1 restarts from the mid-prefill record 2
        {{66u, 2u}, {0, 1}, {0, 1}, {{40u, 2}}},   // T >= 64: chunk-parallel conv + intermediate record
    };
    for (uint32_t si = 0; si < 4u; ++si) {
        const Step&          sp = steps[si];
        const uint32_t       S  = uint32_t(sp.lens.size());
        std::vector<int32_t> cu(S + 1u, 0);
        for (uint32_t i = 0; i < S; ++i) cu[i + 1u] = cu[i] + int32_t(sp.lens[i]);
        const uint32_t       T = uint32_t(cu[S]);
        std::vector<int32_t> tok_out(T, -1);
        for (uint32_t i = 0; i < S; ++i) tok_out[size_t(cu[i + 1u] - 1)] = sp.last[i];
        for (const auto& [row, rec] : sp.extra) tok_out[row] = rec;

        const auto qkv  = randn_bf(rng, size_t(T) * C, 1.0);
        const auto dec  = randn_bf(rng, size_t(T) * nh, 1.0);
        const auto bl   = randn_bf(rng, size_t(T) * nh * hr, 1.0);
        const auto gate = randn_bf(rng, size_t(T) * od, 1.0);
        const DeviceView dqkv = up_bf(g, qkv), ddec = up_bf(g, dec), dbl = up_bf(g, bl), dgate = up_bf(g, gate);
        const DeviceView dcu = up_i32(g, cu), din = up_i32(g, sp.in), dtok = up_i32(g, tok_out);
        const DeviceView dconv = galloc(g, size_t(T) * C * 2u);
        const DeviceView dq = galloc(g, size_t(T) * qd * 2u), dk = galloc(g, size_t(T) * kd * 2u);
        const DeviceView dv = galloc(g, size_t(T) * vd * 2u);
        const DeviceView dO = galloc(g, size_t(T) * od * 2u), dy = galloc(g, size_t(T) * od * 2u);
        const DeviceView dy2 = galloc(g, size_t(T) * od * 2u);
        ST(launch_gdp_conv1d_silu(g.st(), dqkv, dcwq, dcwk, dcwv, dconv, conv_sv, dcu, din, dtok, T, S, qd, kd, vd, K));
        ST(launch_split_qkv_bf16(g.st(), dconv, dq, dk, dv, T, qd, kd, vd));
        ST(launch_gdp_householder_step(g.st(), dq, dk, dv, ddec, dbl, dA, ddt, ssm_sv, dcu, din, dtok, dO, T, S, nh, hr,
                                       kNcGdpDk, kNcGdpDv, kNcL2Eps));
        ST(launch_gdp_gated_rmsnorm(g.st(), dO, dgate, dnw_sh, dy, T, nh, kNcGdpDv, kNcRmsEps));
        ST(launch_gdp_gated_rmsnorm(g.st(), dO, dgate, dnw_ch, dy2, T, nh, kNcGdpDv, kNcRmsEps));

        // Reference: every input record is read before any output record is written.
        std::vector<GdpState> st_in;
        for (uint32_t i = 0; i < S; ++i) st_in.push_back(sp.in[i] < 0 ? gdp_zero_state(geo) : ref_rec[size_t(sp.in[i])]);
        Vec       conv_ref(size_t(T) * C), o_ref(size_t(T) * od);
        const Vec qv = to_vec(qkv), dv64 = to_vec(dec), bv = to_vec(bl);
        for (uint32_t i = 0; i < S; ++i) {
            GdpState& st = st_in[i];
            for (uint32_t t = uint32_t(cu[i]); t < uint32_t(cu[i + 1u]); ++t) {
                ref_gdp_token(geo, st, qv.data() + size_t(t) * C, dv64.data() + size_t(t) * nh,
                              bv.data() + size_t(t) * nh * hr, convw, A_log, dt_bias, conv_ref.data() + size_t(t) * C,
                              o_ref.data() + size_t(t) * od);
                if (tok_out[t] >= 0) ref_rec[size_t(tok_out[t])] = st;
            }
        }
        double worst = 0.0;
        CHECK(close_rel(dn_bf(g, dconv, size_t(T) * C), conv_ref, size_t(T) * C, 1e-2, &worst),
              "gdp_conv1d_silu step %u: worst rel err %.3e", si, worst);
        const auto o_gpu = dn_bf(g, dO, size_t(T) * od);
        CHECK(close_rel(o_gpu, o_ref, size_t(T) * od, 2e-2, &worst), "gdp_householder_step step %u: worst rel err %.3e",
              si, worst);
        // Gated norm checked on the GPU's own `o` (isolates the norm from the recurrence error).
        const Vec y_sh = ref_gated_norm(to_vec(o_gpu), to_vec(gate), T, nh, onorm_sh);
        CHECK(close_rel(dn_bf(g, dy, size_t(T) * od), y_sh, size_t(T) * od, 1e-2, &worst),
              "gdp_gated_rmsnorm (shared [64]) step %u: worst rel err %.3e", si, worst);
        const Vec y_ch = ref_gated_norm(to_vec(o_gpu), to_vec(gate), T, nh, onorm_ch);
        CHECK(close_rel(dn_bf(g, dy2, size_t(T) * od), y_ch, size_t(T) * od, 1e-2, &worst),
              "gdp_gated_rmsnorm (per-channel [nh*64]) step %u: worst rel err %.3e", si, worst);
    }
    for (uint32_t rec = 0; rec < kRecs; ++rec) {
        const size_t n     = size_t(nh) * kNcGdpDv * kNcGdpDk;
        const auto   gs    = dn_f32(g, st_buf.slice(uint64_t(rec) * st_rec, n * 4u), n);
        double       worst = 0.0;
        CHECK(close_rel(gs, ref_rec[rec].S, n, 2e-2, &worst), "gdp state record %u: worst rel err %.3e", rec, worst);
        // Conv record = BF16 [K-1, C], the last K-1 raw inputs oldest first: bit-exact.
        const size_t nc = size_t(K - 1u) * C;
        const auto   gc = dn_bf(g, conv_buf.slice(uint64_t(rec) * conv_rec, nc * 2u), nc);
        CHECK(mismatches(gc, ref_rec[rec].hist, nc) == 0u, "gdp conv record %u: %llu mismatches (must be bit-exact)", rec,
              (unsigned long long)mismatches(gc, ref_rec[rec].hist, nc));
    }
}

// 3b. pack_qkv / split_qkv: bit-exact round trip (uint4 path: all dims % 8 == 0; scalar path: odd dims).
void test_gdp_pack_split(Gpu& g) {
    Rng                                 rng(31);
    const std::array<uint32_t, 3>       dims[2] = {{128u, 384u, 192u}, {5u, 7u, 3u}};
    for (const auto& [qd, kd, vd] : dims) {
        const uint32_t T  = 6, C = qd + kd + vd;
        const auto     q  = randn_bf(rng, size_t(T) * qd, 1.0);
        const auto     k  = randn_bf(rng, size_t(T) * kd, 1.0);
        const auto     v  = randn_bf(rng, size_t(T) * vd, 1.0);
        const DeviceView dq = up_bf(g, q), dk = up_bf(g, k), dv = up_bf(g, v), dp = galloc(g, size_t(T) * C * 2u);
        ST(launch_pack_qkv_bf16(g.st(), dq, dk, dv, dp, T, qd, kd, vd));
        std::vector<float> want;
        for (uint32_t t = 0; t < T; ++t) {
            want.insert(want.end(), q.begin() + ptrdiff_t(t) * qd, q.begin() + ptrdiff_t(t + 1u) * qd);
            want.insert(want.end(), k.begin() + ptrdiff_t(t) * kd, k.begin() + ptrdiff_t(t + 1u) * kd);
            want.insert(want.end(), v.begin() + ptrdiff_t(t) * vd, v.begin() + ptrdiff_t(t + 1u) * vd);
        }
        const auto packed = dn_bf(g, dp, size_t(T) * C);
        CHECK(mismatches(packed, want, want.size()) == 0u, "pack_qkv (%u,%u,%u): mismatch", qd, kd, vd);
        const DeviceView sq = galloc(g, size_t(T) * qd * 2u), sk = galloc(g, size_t(T) * kd * 2u);
        const DeviceView sv = galloc(g, size_t(T) * vd * 2u);
        ST(launch_split_qkv_bf16(g.st(), dp, sq, sk, sv, T, qd, kd, vd));
        const auto rq = dn_bf(g, sq, q.size()), rk = dn_bf(g, sk, k.size()), rv = dn_bf(g, sv, v.size());
        CHECK(mismatches(rq, q, q.size()) == 0u && mismatches(rk, k, k.size()) == 0u && mismatches(rv, v, v.size()) == 0u,
              "split_qkv (%u,%u,%u): round trip mismatch", qd, kd, vd);
    }
}

// =====================================================================================================================
// 4. Clamped ReLU^2
// =====================================================================================================================
void test_clamped_relu2(Gpu& g) {
    Rng                rng(4);
    const uint32_t     n = 4099;
    std::vector<float> x(n);
    for (float& v : x) v = float(rb((rng.uni() * 2.0 - 1.0) * 60.0));
    x[0] = 0.0f, x[1] = -0.0f, x[2] = 16.0f, x[3] = -16.0f, x[4] = 1000.0f;
    const DeviceView dx = up_bf(g, x), dy = galloc(g, size_t(n) * 2u);
    ST(launch_clamped_relu2_bf16(g.st(), dx, dy, n, 16.0f));
    Vec ref(n);
    for (uint32_t i = 0; i < n; ++i) ref[i] = rb(relu2c(double(x[i]), 16.0));
    double worst = 0.0;
    CHECK(close_rel(dn_bf(g, dy, n), ref, n, 8e-3, &worst), "clamped_relu2: worst rel err %.3e", worst);
}

// =====================================================================================================================
// 5. MXFP4 dequant + routed MoE forward
// =====================================================================================================================
void test_mxfp4(Gpu& g) {
    Rng rng(5);
    // (a) dequant: every code in every row, exponents 120..134.
    const uint32_t       rows = 6, cols = 64;
    std::vector<uint8_t> blocks(size_t(rows) * cols / 2u), scales(size_t(rows) * cols / 32u);
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = uint8_t((i * 7u + (i >> 3)) & 0xFFu);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = uint8_t(120u + (i * 5u) % 15u);
    const DeviceView db = up_u8(g, blocks), ds = up_u8(g, scales), dw = galloc(g, size_t(rows) * cols * 4u);
    ST(launch_mxfp4_dequant_to_f32(g.st(), db, ds, dw, rows, cols / 2u));   // packed_cols = cols / 2
    const auto ref  = mxfp4_dequant(blocks.data(), scales.data(), rows, cols);
    const auto got  = dn_f32(g, dw, size_t(rows) * cols);
    uint64_t   mism = 0;
    for (size_t i = 0; i < got.size(); ++i) mism += got[i] != ref[i];
    CHECK(mism == 0u, "mxfp4_dequant_to_f32: %llu mismatches (must be bit-exact)", (unsigned long long)mism);

    // (b) routed experts: E = 8, k = 2, I = 128 (n_inter_local) != latent = 64 (k_in) so a swap cannot hide.
    const uint32_t       E = 8, k = 2, I = 128, lat = 64;
    std::vector<uint8_t> w1b, w1s, w2b, w2s;
    mxfp4_quant(randn_f32(rng, size_t(E) * I * lat, 0.125), E * I, lat, &w1b, &w1s);
    mxfp4_quant(randn_f32(rng, size_t(E) * lat * I, 0.0625), E * lat, I, &w2b, &w2s);
    const auto       W1 = mxfp4_dequant(w1b.data(), w1s.data(), E * I, lat);
    const auto       W2 = mxfp4_dequant(w2b.data(), w2s.data(), E * lat, I);
    const DeviceView dw1b = up_u8(g, w1b), dw1s = up_u8(g, w1s), dw2b = up_u8(g, w2b), dw2s = up_u8(g, w2s);

    // Decode (T = 3 <= 16) and prefill (T = 20 > 16) tilings; rows 0..2 of the prefill launch repeat the decode rows.
    const uint32_t       Td = 3, Tp = 20;
    auto                 z   = randn_bf(rng, size_t(Td) * lat, 1.0);
    std::vector<int32_t> ids = {3, 0, 7, 5, 1, -1};   // -1: invalid pair, contributes nothing
    std::vector<float>   wts = {1.2f, 0.4f, 2.0f, 1.16f, 0.9f, 2.26f};
    std::vector<float>   out_decode;
    for (uint32_t T : {Td, Tp}) {
        if (T == Tp) {
            const auto zr = randn_bf(rng, size_t(Tp - Td) * lat, 1.0);
            z.insert(z.end(), zr.begin(), zr.end());
            for (uint32_t i = 0; i < (Tp - Td) * k; ++i) {
                ids.push_back(int32_t(rng.next() % E));
                wts.push_back(float(0.2 + rng.uni()));
            }
        }
        const DeviceView dz = up_bf(g, z), did = up_i32(g, ids), dwt = up_f32(g, wts);
        const DeviceView dws = galloc(g, mxfp4_moe_workspace_bytes(T, k, I)), dy = galloc(g, size_t(T) * lat * 2u);
        ST(launch_mxfp4_moe_forward(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dy, T, E, k, lat, I, 16.0f));
        const std::vector<double> wd(wts.begin(), wts.end());
        const Vec  yref  = ref_moe(to_vec(z), T, ids, wd, k, W1, W2, E, I, lat, 16.0);
        const auto ygot  = dn_bf(g, dy, size_t(T) * lat);
        double     worst = 0.0;
        CHECK(close_rel(ygot, yref, size_t(T) * lat, 3e-2, &worst), "mxfp4_moe_forward T=%u: worst rel err %.3e", T,
              worst);
        if (T == Td) {
            out_decode = ygot;
        } else {
            CHECK(mismatches(ygot, out_decode, out_decode.size()) == 0u,
                  "mxfp4_moe_forward: T<=16 rows are not bit-identical to the same rows of a T>16 launch");
        }
    }
}

// =====================================================================================================================
// 5b. Grouped-expert WMMA MoE (prefill path) vs the FP64 reference, vs the SIMT launch, and run-to-run determinism.
//     Skewed routing (experts 0 / 1 get > 32 pairs -> multi-tile experts + partial tiles) and invalid ids.
// =====================================================================================================================
void test_mxfp4_grouped(Gpu& g) {
    Rng                  rng(11);
    const uint32_t       E = 8, k = 3, I = 256, lat = 128, T = 70;
    std::vector<uint8_t> w1b, w1s, w2b, w2s;
    mxfp4_quant(randn_f32(rng, size_t(E) * I * lat, 1.0 / std::sqrt(double(lat))), E * I, lat, &w1b, &w1s);
    mxfp4_quant(randn_f32(rng, size_t(E) * lat * I, 0.5 / std::sqrt(double(I))), E * lat, I, &w2b, &w2s);
    const auto W1 = mxfp4_dequant(w1b.data(), w1s.data(), E * I, lat);
    const auto W2 = mxfp4_dequant(w2b.data(), w2s.data(), E * lat, I);
    const auto z  = randn_bf(rng, size_t(T) * lat, 1.0);
    std::vector<int32_t> ids(size_t(T) * k);
    std::vector<float>   wts(size_t(T) * k);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i % 11u == 5u ? -1 : int32_t(rng.next() % (i < 120u ? 2u : E));
        wts[i] = float(0.2 + rng.uni());
    }
    CHECK(mxfp4_moe_grouped_supported(E, lat, I), "grouped MoE geometry unexpectedly unsupported");
    const DeviceView dw1b = up_u8(g, w1b), dw1s = up_u8(g, w1s), dw2b = up_u8(g, w2b), dw2s = up_u8(g, w2s);
    const DeviceView dz = up_bf(g, z), did = up_i32(g, ids), dwt = up_f32(g, wts);
    const DeviceView dwg = galloc(g, mxfp4_moe_grouped_workspace_bytes(T, k, I, lat, E));
    const DeviceView dws = galloc(g, mxfp4_moe_workspace_bytes(T, k, I, lat));
    const DeviceView dyg = galloc(g, size_t(T) * lat * 2u), dyg2 = galloc(g, size_t(T) * lat * 2u);
    const DeviceView dys = galloc(g, size_t(T) * lat * 2u);
    ST(launch_mxfp4_moe_forward_grouped(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dwg, dyg, T, E, k, lat, I, 16.0f));
    ST(launch_mxfp4_moe_forward_grouped(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dwg, dyg2, T, E, k, lat, I, 16.0f));
    ST(launch_mxfp4_moe_forward(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dys, T, E, k, lat, I, 16.0f));
    const std::vector<double> wd(wts.begin(), wts.end());
    const Vec  yref = ref_moe(to_vec(z), T, ids, wd, k, W1, W2, E, I, lat, 16.0);
    const auto yg   = dn_bf(g, dyg, size_t(T) * lat);
    const auto yg2  = dn_bf(g, dyg2, size_t(T) * lat);
    const auto ys   = dn_bf(g, dys, size_t(T) * lat);
    double     worst = 0.0;
    CHECK(close_rel(yg, yref, size_t(T) * lat, 3e-2, &worst), "grouped MoE vs FP64 reference: worst rel err %.3e", worst);
    std::printf("  grouped MoE vs FP64 reference: worst rel err %.3e\n", worst);
    CHECK(close_rel(yg, ys, size_t(T) * lat, 1e-2, &worst), "grouped MoE vs SIMT MoE: worst rel err %.3e", worst);
    std::printf("  grouped MoE vs SIMT MoE: worst rel err %.3e\n", worst);
    CHECK(mismatches(yg, yg2, yg.size()) == 0u, "grouped MoE is not run-to-run deterministic");
}

// =====================================================================================================================
// 5c. Trunk linear ops: per-row FP8 E4M3FN quantization (scale = amax / 448, RNE error bound), FP8 -> BF16 dequant
//     (bit-exact), grouped GEMV (BF16 + FP8 segments, BF16 / F32 out, ldc + column offset, multi-chunk LDS staging,
//     R = 1 rows bit-identical to the same rows of an R = 5 / 16 launch), device argmax (NaN -> -inf, lowest id ties).
// =====================================================================================================================
double fp8_host(uint8_t b) {
    const uint32_t s = b >> 7, e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return std::nan("");
    const double v = e == 0u ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) / 8.0, int(e) - 7);
    return s ? -v : v;
}

std::vector<uint8_t> dn_u8(Gpu& g, const DeviceView& v, size_t n) {
    std::vector<uint8_t> b(n);
    (void)g.st().synchronize();
    (void)g.st().download_sync(v.slice(0, n), b.data(), n);
    return b;
}

void test_linear(Gpu& g) {
    Rng rng(21);
    // ---- (a) quantize + dequant ----
    const uint32_t N = 200, K = 160;
    auto           w = randn_bf(rng, size_t(N) * K, 0.05);
    for (uint32_t c = 0; c < K; ++c) w[size_t(7) * K + c] = 0.0f;   // all-zero row -> scale 0
    w[size_t(9) * K + 3] = float(rb(37.5));                         // outlier row
    const DeviceView dw = up_bf(g, w), dq = galloc(g, size_t(N) * K), ds = galloc(g, size_t(N) * 4u);
    ST(launch_nc_fp8_quantize_rows(g.st(), dw, dq, ds, N, K));
    const auto q = dn_u8(g, dq, size_t(N) * K);
    const auto s = dn_f32(g, ds, N);
    uint64_t   bad_scale = 0, bad_err = 0;
    for (uint32_t r = 0; r < N; ++r) {
        float amax = 0.0f;
        for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(w[size_t(r) * K + c]));
        const float sref = amax > 0.0f ? amax / 448.0f : 0.0f;
        bad_scale += s[r] != sref;
        for (uint32_t c = 0; c < K; ++c) {
            const double x = w[size_t(r) * K + c], d = fp8_host(q[size_t(r) * K + c]) * double(s[r]);
            const double bound = 0.0625 * std::fabs(x) * 1.0001 + double(s[r]) * std::ldexp(1.0, -10) * 1.01 + 1e-30;
            if (!(std::fabs(x - d) <= bound)) ++bad_err;
        }
    }
    CHECK(bad_scale == 0u, "fp8 quantize: %llu rows with scale != amax / 448", (unsigned long long)bad_scale);
    CHECK(bad_err == 0u, "fp8 quantize: %llu elements outside the E4M3 RNE error bound", (unsigned long long)bad_err);
    const DeviceView dd = galloc(g, size_t(N) * K * 2u);
    ST(launch_nc_fp8_dequant_bf16(g.st(), dq, ds, dd, N, K));
    const auto         deq = dn_bf(g, dd, size_t(N) * K);
    std::vector<float> deq_ref(deq.size());
    for (size_t i = 0; i < deq.size(); ++i) deq_ref[i] = bf2f(f2bf(float(fp8_host(q[i])) * s[i / K]));
    CHECK(mismatches(deq, deq_ref, deq.size()) == 0u, "fp8 dequant -> bf16 is not bit-exact");

    // ---- (b) grouped GEMV: seg0 BF16 [96, K] -> BF16 [M, 96]; seg1 FP8 [N, K] -> F32 cols [16, 16 + N) of [M, 256] ----
    const std::vector<float> wb = randn_bf(rng, size_t(96) * K, 0.1);
    auto run_gemv = [&](uint32_t M, const std::vector<float>& x, std::vector<float>* o0, std::vector<float>* o1) {
        const uint32_t   N0 = 96, LD1 = 256;
        const DeviceView dx = up_bf(g, x), dwb = up_bf(g, wb);
        const DeviceView out0 = galloc(g, size_t(M) * N0 * 2u), out1 = galloc(g, size_t(M) * LD1 * 4u);
        NcGemvSeg sg[2];
        sg[0].w = dwb, sg[0].out = out0, sg[0].n = N0;
        sg[1].w = dq, sg[1].scale = ds, sg[1].fp8 = true, sg[1].out = out1.slice(16u * 4u, out1.size - 64u), sg[1].n = N;
        sg[1].ldc = LD1, sg[1].out_f32 = true;
        ST(launch_nc_gemv(g.st(), dx, M, K, sg, 2u));
        *o0 = dn_bf(g, out0, size_t(M) * N0);
        const auto f = dn_f32(g, out1, size_t(M) * LD1);
        o1->assign(size_t(M) * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) (*o1)[size_t(m) * N + n] = f[size_t(m) * LD1 + 16u + n];
        }
        // FP64 references
        Vec r0(size_t(M) * N0), r1(size_t(M) * N);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N0; ++n) {
                double a = 0.0;
                for (uint32_t c = 0; c < K; ++c) a += double(wb[size_t(n) * K + c]) * x[size_t(m) * K + c];
                r0[size_t(m) * N0 + n] = rb(a);
            }
            for (uint32_t n = 0; n < N; ++n) {
                double a = 0.0;
                for (uint32_t c = 0; c < K; ++c) a += fp8_host(q[size_t(n) * K + c]) * double(s[n]) * x[size_t(m) * K + c];
                r1[size_t(m) * N + n] = a;
            }
        }
        double worst = 0.0;
        CHECK(close_rel(*o0, r0, r0.size(), 1e-2, &worst), "gemv M=%u bf16 seg: worst rel err %.3e", M, worst);
        CHECK(close_rel(*o1, r1, r1.size(), 1e-4, &worst), "gemv M=%u fp8 seg: worst rel err %.3e", M, worst);
    };
    const auto         x5 = randn_bf(rng, size_t(5) * K, 1.0);
    std::vector<float> a0, a1, b0, b1;
    run_gemv(5u, x5, &a0, &a1);
    run_gemv(1u, std::vector<float>(x5.begin(), x5.begin() + K), &b0, &b1);
    CHECK(mismatches(b0, a0, b0.size()) == 0u && mismatches(b1, a1, b1.size()) == 0u,
          "gemv: R = 1 rows are not bit-identical to the same rows of an R = 5 launch");

    // multi-chunk LDS staging (kM = 16 -> K chunks of 1024): K2 = 2048, M = 16 vs M = 1.
    {
        const uint32_t   K2 = 2048, N2 = 64;
        const auto       wb2 = randn_bf(rng, size_t(N2) * K2, 0.03), x16 = randn_bf(rng, size_t(16) * K2, 1.0);
        const DeviceView dwb2 = up_bf(g, wb2), dx16 = up_bf(g, x16);
        const DeviceView o16 = galloc(g, size_t(16) * N2 * 4u), o1 = galloc(g, size_t(N2) * 4u);
        NcGemvSeg sg;
        sg.w = dwb2, sg.n = N2, sg.out_f32 = true, sg.out = o16;
        ST(launch_nc_gemv(g.st(), dx16, 16u, K2, &sg, 1u));
        sg.out = o1;
        ST(launch_nc_gemv(g.st(), dx16, 1u, K2, &sg, 1u));
        const auto f16 = dn_f32(g, o16, size_t(16) * N2), f1 = dn_f32(g, o1, N2);
        Vec        ref(size_t(16) * N2);
        for (uint32_t m = 0; m < 16u; ++m) {
            for (uint32_t n = 0; n < N2; ++n) {
                double a = 0.0;
                for (uint32_t c = 0; c < K2; ++c) a += double(wb2[size_t(n) * K2 + c]) * x16[size_t(m) * K2 + c];
                ref[size_t(m) * N2 + n] = a;
            }
        }
        double worst = 0.0;
        CHECK(close_rel(f16, ref, ref.size(), 1e-4, &worst), "gemv M=16 K=2048: worst rel err %.3e", worst);
        CHECK(mismatches(f1, f16, N2) == 0u, "gemv: R = 1 row not bit-identical to row 0 of an R = 16 launch");
    }

    // ---- (c) device argmax ----
    for (uint32_t cols : {1000u, 999u}) {
        const uint32_t rows = 4, ld = 1000;
        auto           lg   = randn_f32(rng, size_t(rows) * ld, 1.0);
        lg[size_t(0) * ld + 10] = 9.0f, lg[size_t(0) * ld + 700] = 9.0f;            // tie -> 10
        lg[size_t(1) * ld + 5] = std::nanf(""), lg[size_t(1) * ld + 6] = 7.0f;      // NaN ignored
        for (uint32_t c = 0; c < ld; ++c) lg[size_t(2) * ld + c] = std::nanf("");   // all NaN -> id 0, -inf
        lg[size_t(3) * ld + cols - 1u] = 50.0f;                                     // last column wins
        const DeviceView dl = up_f32(g, lg), di = galloc(g, rows * 4u), dv = galloc(g, rows * 4u);
        ST(launch_nc_argmax_f32(g.st(), dl, rows, cols, ld, di, dv));
        const auto ids = dn_i32(g, di, rows);
        const auto vals = dn_f32(g, dv, rows);
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t best = 0;
            float   bv   = -std::numeric_limits<float>::infinity();
            bool    any  = false;
            for (uint32_t c = 0; c < cols; ++c) {
                float v = lg[size_t(r) * ld + c];
                if (std::isnan(v)) v = -std::numeric_limits<float>::infinity();
                if (!any || v > bv) {
                    bv = v, best = int32_t(c), any = true;
                }
            }
            CHECK(ids[r] == best && (vals[r] == bv), "argmax cols=%u row %u: got (%d, %g), want (%d, %g)", cols, r,
                  ids[r], double(vals[r]), best, double(bv));
        }
    }
}

// =====================================================================================================================
// 6. Router top-k tie order (bias on scores and on logits)
// =====================================================================================================================
void test_router(Gpu& g) {
    Rng                rng(6);
    const uint32_t     T = 3, E = 16, k = 4;
    const float        scale = 3.16f;
    std::vector<float> logits(size_t(T) * E, 0.0f), bias(E, 0.0f);   // row 0: all tied -> ids by bias, then id
    for (uint32_t e = 0; e < E; ++e) logits[E + e] = float(rng.normal());
    logits[E + 5] = logits[E + 9] = 4.0f;                              // row 1: tie 5 / 9 at the top -> 5 first
    logits[E + 12] = 3.0f;
    for (uint32_t e = 0; e < E; ++e) logits[2u * E + e] = float(rng.normal());
    for (uint32_t e = 0; e < E; ++e) bias[e] = float(0.01 * rng.normal());
    bias[5] = bias[9] = 0.0f;
    bias[2] = bias[3] = 0.0f;                                          // row 0 stays tied only where bias is equal
    const DeviceView dl = up_f32(g, logits), db = up_f32(g, bias);
    for (bool on_logits : {false, true}) {
        const DeviceView di = galloc(g, size_t(T) * k * 4u), dw = galloc(g, size_t(T) * k * 4u);
        ST(launch_moe_router_topk(g.st(), dl, db, di, dw, T, E, k, scale, on_logits));
        std::vector<int32_t> rid;
        std::vector<double>  rw;
        ref_router(to_vec(logits), bias, T, E, k, scale, on_logits, &rid, &rw);
        const auto gid = dn_i32(g, di, size_t(T) * k);
        const auto gw  = dn_f32(g, dw, size_t(T) * k);
        for (size_t i = 0; i < rid.size(); ++i) {
            CHECK(gid[i] == rid[i], "router top-k (bias_on_logits=%d): row %zu slot %zu id %d != ref %d", int(on_logits),
                  i / k, i % k, gid[i], rid[i]);
            CHECK(std::fabs(double(gw[i]) - rw[i]) <= 1e-5 * std::max(1.0, std::fabs(rw[i])),
                  "router weight (bias_on_logits=%d) %zu: %.7f vs %.7f", int(on_logits), i, double(gw[i]), rw[i]);
        }
    }
}

// =====================================================================================================================
// 7. DSA: paged cache write, indexer top-k (exact-dense / sparse / all-tie), sparse MQA
// =====================================================================================================================
void test_dsa(Gpu& g) {
    Rng            rng(7);
    const uint32_t nq = 2, hd = 256, ih = 4, ihd = 128, topk = 8;
    const uint32_t page_tokens = 16, num_pages = 4, max_pages = 4;
    const float    wscale = 1.0f / std::sqrt(float(ih * ihd));   // graph: (ih * ihd)^-0.5, applied in F32
    const float    attn_scale = 1.0f / std::sqrt(float(hd));
    for (int tie = 0; tie < 2; ++tie) {
        const uint32_t T    = tie ? 12u : 20u;   // tie case: slot 1; random case: slot 0 (crosses a page)
        const int32_t  slot = tie ? 1 : 0;
        const uint32_t stride = T + 5u;          // scores_stride >= max position + 1 (not == T: tests the stride)
        const std::vector<int32_t> pt = {2, 0, 3, 1, 1, 3, 0, 2};   // [2 slots][max_pages], non-identity
        auto q  = randn_bf(rng, size_t(T) * nq * hd, 1.0);
        auto k  = randn_bf(rng, size_t(T) * hd, 1.0);
        auto v  = randn_bf(rng, size_t(T) * hd, 1.0);
        auto ik = randn_bf(rng, size_t(T) * ihd, 1.0);
        auto qi = randn_bf(rng, size_t(T) * ih * ihd, 1.0);
        auto wi = randn_bf(rng, size_t(T) * ih, 1.0);   // BF16 w_idx
        if (tie) {   // identical keys -> all scores of a token equal -> lowest positions win
            for (uint32_t t = 1; t < T; ++t) std::copy_n(ik.begin(), ihd, ik.begin() + ptrdiff_t(t) * ihd);
            for (float& w : wi) w = float(rb(std::fabs(double(w)) + 0.1));
        }
        std::vector<int32_t> pos(T), tslot(T, slot);
        std::iota(pos.begin(), pos.end(), 0);
        const DeviceView dk = up_bf(g, k), dv = up_bf(g, v), dik = up_bf(g, ik), dq = up_bf(g, q), dqi = up_bf(g, qi);
        const DeviceView dwi = up_bf(g, wi), dpt = up_i32(g, pt), dpos = up_i32(g, pos), dsl = up_i32(g, tslot);
        const uint64_t   kvb = uint64_t(num_pages) * page_tokens * hd * 2u;
        const DeviceView kc = galloc(g, kvb), vc = galloc(g, kvb), ikc = galloc(g, uint64_t(num_pages) * page_tokens * ihd * 2u);
        const DeviceView scores = galloc(g, uint64_t(T) * stride * 4u);
        const DeviceView sel = galloc(g, size_t(T) * topk * 4u);
        const DeviceView out = galloc(g, size_t(T) * nq * hd * 2u), out_dense = galloc(g, size_t(T) * nq * hd * 2u);
        ST(launch_dsa_kv_cache_write(g.st(), dk, dv, dik, kc, vc, ikc, dpt, dsl, dpos, T, max_pages, page_tokens, hd, ihd));
        ST(launch_dsa_indexer_topk(g.st(), dqi, dwi, ikc, dpt, dsl, dpos, scores, stride, sel, T, max_pages, page_tokens, ih,
                                   ihd, topk, wscale));
        ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, dsl, dpos, sel, out, T, max_pages, page_tokens, nq, hd, topk,
                                 attn_scale));
        ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, dsl, dpos, DeviceView{}, out_dense, T, max_pages, page_tokens, nq,
                                 hd, topk, attn_scale));
        // cache placement: token t of slot -> page pt[slot][t / 16], row t % 16
        const auto kcache    = dn_bf(g, kc, size_t(num_pages) * page_tokens * hd);
        const auto ikcache   = dn_bf(g, ikc, size_t(num_pages) * page_tokens * ihd);
        uint64_t   misplaced = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const size_t page = size_t(pt[size_t(slot) * max_pages + t / page_tokens]);
            const size_t row  = page * page_tokens + t % page_tokens;
            for (uint32_t c = 0; c < hd; ++c) misplaced += kcache[row * hd + c] != k[size_t(t) * hd + c];
            for (uint32_t c = 0; c < ihd; ++c) misplaced += ikcache[row * ihd + c] != ik[size_t(t) * ihd + c];
        }
        CHECK(misplaced == 0u, "dsa_kv_cache_write (tie=%d): %llu misplaced K / IK elements", tie,
              (unsigned long long)misplaced);

        const auto gsel  = dn_i32(g, sel, size_t(T) * topk);
        const auto gout  = dn_bf(g, out, size_t(T) * nq * hd);
        const auto gdns  = dn_bf(g, out_dense, size_t(T) * nq * hd);
        const Vec  kv_k = to_vec(k), kv_v = to_vec(v), ikv = to_vec(ik);
        for (uint32_t t = 0; t < T; ++t) {
            const Vec qi_t(qi.begin() + ptrdiff_t(t) * ih * ihd, qi.begin() + ptrdiff_t(t + 1u) * ih * ihd);
            Vec       wi_t(ih);
            for (uint32_t h = 0; h < ih; ++h) wi_t[h] = double(wi[size_t(t) * ih + h] * wscale);
            const std::vector<int32_t> rsel = ref_select(qi_t, wi_t, ikv, t, ih, ihd, topk);
            std::vector<int32_t>       want(topk, -1);   // L <= topk: 0..L-1 then -1; else topk ascending positions
            std::copy(rsel.begin(), rsel.end(), want.begin());
            const std::vector<int32_t> got(gsel.begin() + ptrdiff_t(t) * topk, gsel.begin() + ptrdiff_t(t + 1u) * topk);
            CHECK(got == want, "dsa_indexer_topk (tie=%d) t=%u: selection mismatch (%s)", tie, t,
                  t + 1u <= topk ? "exact-dense" : "sparse");
            const Vec q_t(q.begin() + ptrdiff_t(t) * nq * hd, q.begin() + ptrdiff_t(t + 1u) * nq * hd);
            const Vec oref  = ref_mqa(q_t, kv_k, kv_v, rsel, nq, hd);
            double    worst = 0.0;
            CHECK(close_rel(gout.data() + size_t(t) * nq * hd, oref, size_t(nq) * hd, 2e-2, &worst),
                  "dsa_sparse_mqa (tie=%d) t=%u: worst rel err %.3e", tie, t, worst);
            std::vector<int32_t> all(t + 1u);
            std::iota(all.begin(), all.end(), 0);
            const Vec dref = ref_mqa(q_t, kv_k, kv_v, all, nq, hd);
            CHECK(close_rel(gdns.data() + size_t(t) * nq * hd, dref, size_t(nq) * hd, 2e-2, &worst),
                  "dsa_sparse_mqa dense path (tie=%d) t=%u: worst rel err %.3e", tie, t, worst);
        }
    }
}

// =====================================================================================================================
// 7b. DSA with the FP8 E4M3FN KV + indexer-K cache: per-row scale = amax / 448 and the RNE error bound on every cached
//     row; indexer top-k and sparse / dense MQA vs FP64 references computed on the DEQUANTIZED cache rows (the kernels
//     dequantize on load and keep all attention math in FP32).
// =====================================================================================================================
std::vector<uint8_t> dn_u8(Gpu& g, const DeviceView& v, size_t n);
double               fp8_host(uint8_t b);

void test_dsa_fp8(Gpu& g) {
    Rng            rng(17);
    const uint32_t nq = 2, hd = 256, ih = 4, ihd = 128, topk = 8;
    const uint32_t page_tokens = 16, num_pages = 4, max_pages = 4;
    const float    wscale = 1.0f / std::sqrt(float(ih * ihd)), attn_scale = 1.0f / std::sqrt(float(hd));
    for (int tie = 0; tie < 2; ++tie) {
        const uint32_t T = tie ? 12u : 20u, stride = T + 5u;
        const int32_t  slot = tie ? 1 : 0;
        const std::vector<int32_t> pt = {2, 0, 3, 1, 1, 3, 0, 2};
        auto q  = randn_bf(rng, size_t(T) * nq * hd, 1.0);
        auto k  = randn_bf(rng, size_t(T) * hd, 1.0);
        auto v  = randn_bf(rng, size_t(T) * hd, 1.0);
        auto ik = randn_bf(rng, size_t(T) * ihd, 1.0);
        auto qi = randn_bf(rng, size_t(T) * ih * ihd, 1.0);
        auto wi = randn_bf(rng, size_t(T) * ih, 1.0);
        if (tie) {
            for (uint32_t t = 1; t < T; ++t) std::copy_n(ik.begin(), ihd, ik.begin() + ptrdiff_t(t) * ihd);
            for (float& w : wi) w = float(rb(std::fabs(double(w)) + 0.1));
        }
        std::vector<int32_t> pos(T), tslot(T, slot);
        std::iota(pos.begin(), pos.end(), 0);
        const DeviceView dk = up_bf(g, k), dv = up_bf(g, v), dik = up_bf(g, ik), dq = up_bf(g, q), dqi = up_bf(g, qi);
        const DeviceView dwi = up_bf(g, wi), dpt = up_i32(g, pt), dpos = up_i32(g, pos), dsl = up_i32(g, tslot);
        const uint64_t   rows = uint64_t(num_pages) * page_tokens;
        const DeviceView kc = galloc(g, rows * hd), vc = galloc(g, rows * hd), ikc = galloc(g, rows * ihd);
        const DeviceView ks = galloc(g, rows * 4u), vs = galloc(g, rows * 4u), iks = galloc(g, rows * 4u);
        const DeviceView scores = galloc(g, uint64_t(T) * stride * 4u), sel = galloc(g, size_t(T) * topk * 4u);
        const DeviceView out = galloc(g, size_t(T) * nq * hd * 2u), out_dense = galloc(g, size_t(T) * nq * hd * 2u);
        ST(launch_dsa_kv_cache_write(g.st(), dk, dv, dik, kc, vc, ikc, dpt, dsl, dpos, T, max_pages, page_tokens, hd, ihd,
                                     ks, vs, iks));
        ST(launch_dsa_indexer_topk(g.st(), dqi, dwi, ikc, dpt, dsl, dpos, scores, stride, sel, T, max_pages, page_tokens,
                                   ih, ihd, topk, wscale, iks));
        ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, dsl, dpos, sel, out, T, max_pages, page_tokens, nq, hd, topk,
                                 attn_scale, ks, vs));
        ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, dsl, dpos, DeviceView{}, out_dense, T, max_pages, page_tokens,
                                 nq, hd, topk, attn_scale, ks, vs));
        const auto kq = dn_u8(g, kc, rows * hd), vq = dn_u8(g, vc, rows * hd), iq = dn_u8(g, ikc, rows * ihd);
        const auto kss = dn_f32(g, ks, rows), vss = dn_f32(g, vs, rows), iss = dn_f32(g, iks, rows);
        // Dequantized per-token rows (token order) + quantization checks.
        Vec      kd(size_t(T) * hd), vd(size_t(T) * hd), ikd(size_t(T) * ihd);
        uint64_t bad = 0;
        auto deq = [&](const std::vector<float>& src, const std::vector<uint8_t>& qb, const std::vector<float>& sc,
                       uint32_t dim, uint32_t t, size_t row, Vec* dst) {
            float amax = 0.0f;
            for (uint32_t c = 0; c < dim; ++c) amax = std::max(amax, std::fabs(src[size_t(t) * dim + c]));
            bad += sc[row] != (amax > 0.0f ? amax / 448.0f : 0.0f);
            for (uint32_t c = 0; c < dim; ++c) {
                const double x = src[size_t(t) * dim + c], d = fp8_host(qb[row * dim + c]) * double(sc[row]);
                (*dst)[size_t(t) * dim + c] = d;
                bad += !(std::fabs(x - d) <= 0.0625 * std::fabs(x) * 1.0001 + double(sc[row]) * std::ldexp(1.0, -10) * 1.01);
            }
        };
        for (uint32_t t = 0; t < T; ++t) {
            const size_t row = size_t(pt[size_t(slot) * max_pages + t / page_tokens]) * page_tokens + t % page_tokens;
            deq(k, kq, kss, hd, t, row, &kd);
            deq(v, vq, vss, hd, t, row, &vd);
            deq(ik, iq, iss, ihd, t, row, &ikd);
        }
        CHECK(bad == 0u, "dsa fp8 kv write (tie=%d): %llu scale / RNE-bound violations", tie, (unsigned long long)bad);
        const auto gsel = dn_i32(g, sel, size_t(T) * topk);
        const auto gout = dn_bf(g, out, size_t(T) * nq * hd);
        const auto gdns = dn_bf(g, out_dense, size_t(T) * nq * hd);
        for (uint32_t t = 0; t < T; ++t) {
            const Vec qi_t(qi.begin() + ptrdiff_t(t) * ih * ihd, qi.begin() + ptrdiff_t(t + 1u) * ih * ihd);
            Vec       wi_t(ih);
            for (uint32_t h = 0; h < ih; ++h) wi_t[h] = double(wi[size_t(t) * ih + h] * wscale);
            const std::vector<int32_t> rsel = ref_select(qi_t, wi_t, ikd, t, ih, ihd, topk);
            std::vector<int32_t>       want(topk, -1);
            std::copy(rsel.begin(), rsel.end(), want.begin());
            const std::vector<int32_t> got(gsel.begin() + ptrdiff_t(t) * topk, gsel.begin() + ptrdiff_t(t + 1u) * topk);
            CHECK(got == want, "dsa fp8 indexer (tie=%d) t=%u: selection mismatch", tie, t);
            const Vec q_t(q.begin() + ptrdiff_t(t) * nq * hd, q.begin() + ptrdiff_t(t + 1u) * nq * hd);
            double    worst = 0.0;
            CHECK(close_rel(gout.data() + size_t(t) * nq * hd, ref_mqa(q_t, kd, vd, rsel, nq, hd), size_t(nq) * hd, 2e-2,
                            &worst),
                  "dsa fp8 sparse mqa (tie=%d) t=%u: worst rel err %.3e", tie, t, worst);
            std::vector<int32_t> all(t + 1u);
            std::iota(all.begin(), all.end(), 0);
            CHECK(close_rel(gdns.data() + size_t(t) * nq * hd, ref_mqa(q_t, kd, vd, all, nq, hd), size_t(nq) * hd, 2e-2,
                            &worst),
                  "dsa fp8 dense mqa (tie=%d) t=%u: worst rel err %.3e", tie, t, worst);
        }
    }
}

// =====================================================================================================================
// 7c. Wave-2 fusions are bit-exact rewrites: fused wide write + 0..2 reads == standalone write then reads (D = 256 and
//     the 2-chunk D = 3072 layout); conv1d split outputs == conv1d packed + split_qkv (serial T = 5 and chunk-parallel
//     T = 70, values AND conv records).
// =====================================================================================================================
void test_fusions(Gpu& g) {
    Rng rng(29);
    const uint32_t S = kNcNumResiduals;
    for (uint32_t D : {256u, 3072u}) {
        const uint32_t T  = 5;
        const auto     st = randn_bf(rng, size_t(T) * S * D, 1.0), up = randn_bf(rng, size_t(T) * D, 0.5),
                   ex = randn_bf(rng, size_t(T) * D, 0.5), n0 = randn_bf(rng, D, 0.1, 1.0), n1 = randn_bf(rng, D, 0.1, 1.0);
        const auto wl = randn_f32(rng, S, 0.7), rl = randn_f32(rng, S, 0.7), r0 = randn_f32(rng, S, 0.7),
                   r1 = randn_f32(rng, S, 0.7);
        const DeviceView sa = up_bf(g, st), sb = up_bf(g, st), du = up_bf(g, up), de = up_bf(g, ex);
        const DeviceView dn0 = up_bf(g, n0), dn1 = up_bf(g, n1), dwl = up_f32(g, wl), drl = up_f32(g, rl);
        const DeviceView dr0 = up_f32(g, r0), dr1 = up_f32(g, r1);
        const uint64_t   ob = uint64_t(T) * D * 2u;
        const DeviceView a0 = galloc(g, ob), a1 = galloc(g, ob), b0 = galloc(g, ob), b1 = galloc(g, ob);
        ST(launch_wide_residual_write(g.st(), sa, du, de, dwl, drl, kNcMaxForget, T, S, D));
        ST(launch_wide_residual_read_rmsnorm(g.st(), sa, dr0, dn0, a0, T, S, D, kNcRmsEps));
        ST(launch_wide_residual_read_rmsnorm(g.st(), sa, dr1, dn1, a1, T, S, D, kNcRmsEps));
        const NcWideWrite wr{du, de, dwl, drl, kNcMaxForget};
        const NcWideRead  rd[2] = {NcWideRead{dr0, dn0, b0}, NcWideRead{dr1, dn1, b1}};
        ST(launch_wide_residual_fused(g.st(), sb, &wr, rd, 2u, T, S, D, kNcRmsEps));
        CHECK(mismatches(dn_bf(g, sa, size_t(T) * S * D), dn_bf(g, sb, size_t(T) * S * D), size_t(T) * S * D) == 0u,
              "wide fused D=%u: streams differ from the standalone write", D);
        CHECK(mismatches(dn_bf(g, a0, size_t(T) * D), dn_bf(g, b0, size_t(T) * D), size_t(T) * D) == 0u &&
                  mismatches(dn_bf(g, a1, size_t(T) * D), dn_bf(g, b1, size_t(T) * D), size_t(T) * D) == 0u,
              "wide fused D=%u: reads differ from the standalone read_rmsnorm", D);
        // read-only, two outputs
        const DeviceView c0 = galloc(g, ob), c1 = galloc(g, ob);
        const NcWideRead rc[2] = {NcWideRead{dr0, dn0, c0}, NcWideRead{dr1, dn1, c1}};
        ST(launch_wide_residual_fused(g.st(), sa, nullptr, rc, 2u, T, S, D, kNcRmsEps));
        CHECK(mismatches(dn_bf(g, a0, size_t(T) * D), dn_bf(g, c0, size_t(T) * D), size_t(T) * D) == 0u &&
                  mismatches(dn_bf(g, a1, size_t(T) * D), dn_bf(g, c1, size_t(T) * D), size_t(T) * D) == 0u,
              "wide fused read-only D=%u: differs from the standalone read_rmsnorm", D);
        // Chained second read (MTP post-norm hidden): rmsnorm(read0 output) * n1 in the same pass vs read + rmsnorm.
        const DeviceView h0 = galloc(g, ob), h1 = galloc(g, ob), hr = galloc(g, ob);
        NcWideRead       rch[2] = {NcWideRead{dr0, dn0, h0}, NcWideRead{dr1, dn1, h1}};
        rch[1].chain_prev       = true;
        ST(launch_wide_residual_fused(g.st(), sa, nullptr, rch, 2u, T, S, D, kNcRmsEps));
        ST(launch_rmsnorm_bf16(g.st(), a0, dn1, hr, T, D, kNcRmsEps));
        double worst = 0.0;
        CHECK(mismatches(dn_bf(g, a0, size_t(T) * D), dn_bf(g, h0, size_t(T) * D), size_t(T) * D) == 0u,
              "wide fused chained D=%u: first read differs", D);
        CHECK(close_rel(dn_bf(g, h1, size_t(T) * D), dn_bf(g, hr, size_t(T) * D), size_t(T) * D, 1e-2, &worst),
              "wide fused chained D=%u: chained rmsnorm worst rel err %.3e", D, worst);
    }

    // conv1d split vs packed + split_qkv
    const uint32_t qd = 128, kd = 384, vd = 192, C = qd + kd + vd;
    for (uint32_t T : {5u, 70u}) {
        const auto x  = randn_bf(rng, size_t(T) * C, 1.0);
        const auto wq = randn_bf(rng, size_t(qd) * 4u, 0.5), wk = randn_bf(rng, size_t(kd) * 4u, 0.5),
                   wv = randn_bf(rng, size_t(vd) * 4u, 0.5);
        const uint64_t rec = (uint64_t(3u) * C * 2u + 255u) & ~uint64_t(255u);
        const auto     hist = randn_bf(rng, size_t(rec / 2u) * 2u, 1.0);   // 2 records: in (0), out (1)
        const DeviceView dx = up_bf(g, x), dwq = up_bf(g, wq), dwk = up_bf(g, wk), dwv = up_bf(g, wv);
        const DeviceView sa = up_bf(g, hist), sb = up_bf(g, hist);
        const std::vector<int32_t> cu = {0, int32_t(T)}, sin = {0};
        std::vector<int32_t>       tout(T, -1);
        tout[T - 1u] = 1;
        tout[T / 2u] = 1;   // a mid-sequence record write too
        const DeviceView dcu = up_i32(g, cu), dsin = up_i32(g, sin), dtout = up_i32(g, tout);
        const DeviceView packed = galloc(g, size_t(T) * C * 2u), pq = galloc(g, size_t(T) * qd * 2u),
                         pk = galloc(g, size_t(T) * kd * 2u), pv = galloc(g, size_t(T) * vd * 2u);
        const DeviceView sq = galloc(g, size_t(T) * qd * 2u), sk = galloc(g, size_t(T) * kd * 2u),
                         sv = galloc(g, size_t(T) * vd * 2u);
        ST(launch_gdp_conv1d_silu(g.st(), dx, dwq, dwk, dwv, packed, SlotStateView{sa, rec}, dcu, dsin, dtout, T, 1u, qd,
                                  kd, vd, 4u));
        ST(launch_split_qkv_bf16(g.st(), packed, pq, pk, pv, T, qd, kd, vd));
        ST(launch_gdp_conv1d_silu_split(g.st(), dx, dwq, dwk, dwv, sq, sk, sv, SlotStateView{sb, rec}, dcu, dsin, dtout,
                                        T, 1u, qd, kd, vd, 4u));
        uint64_t m = mismatches(dn_bf(g, pq, size_t(T) * qd), dn_bf(g, sq, size_t(T) * qd), size_t(T) * qd);
        m += mismatches(dn_bf(g, pk, size_t(T) * kd), dn_bf(g, sk, size_t(T) * kd), size_t(T) * kd);
        m += mismatches(dn_bf(g, pv, size_t(T) * vd), dn_bf(g, sv, size_t(T) * vd), size_t(T) * vd);
        m += mismatches(dn_bf(g, sa, hist.size()), dn_bf(g, sb, hist.size()), hist.size());
        CHECK(m == 0u, "conv1d split T=%u: %llu mismatches vs packed conv + split_qkv", T, (unsigned long long)m);
    }
}

// =====================================================================================================================
// 8. Full NemoChonkGraph on a synthetic tiny checkpoint (real Mistral tensor names, `NcNames`)
// =====================================================================================================================
struct HT {
    char                  kind = 'b';   // 'b' BF16, 'f' F32, 'u' U8, 'x' host-only (reference) F32
    std::vector<float>    f;
    std::vector<uint8_t>  u8;
    std::vector<uint32_t> shape;
};
using HostModel = std::map<std::string, HT>;

// Wide-residual connection names (relative to "layers.{i}."; base = "attention_connection" | "ffn_connection").
std::string conn_read(std::string_view base) { return std::string(base) + ".reader.read_logit"; }
std::string conn_write(std::string_view base) { return std::string(base) + ".writer.write_logit"; }
std::string conn_ret(std::string_view base) { return std::string(base) + ".writer.discount.retention_logit"; }
constexpr std::string_view kAttConn = "attention_connection";
constexpr std::string_view kFfnConn = "ffn_connection";

// Kernel constraints: GDP dk = 128, dv = 64, K = 4; DSA hd in {128, 256}, ih <= 8, ihd % 8 == 0; MoE latent and
// expert_hidden / tp multiples of 32, E <= 512, topk <= 32.
NemoChonkDims tiny_dims() {
    NemoChonkDims D;
    D.dim = 256, D.vocab_size = 256, D.hidden_dim = 512;
    D.gdp_qk_heads = 4, D.gdp_v_heads = 4, D.gdp_qk_head_dim = 128, D.gdp_v_head_dim = 64;
    D.gdp_householder = 3, D.gdp_conv_kernel = 4;
    D.dsa_heads = 4, D.dsa_kv_heads = 1, D.dsa_head_dim = 256, D.index_heads = 4, D.index_head_dim = 128, D.index_topk = 8;
    D.num_experts = 16, D.moe_topk = 4, D.routed_scale = 3.16f, D.expert_hidden_dim = 256, D.expert_latent_dim = 64;
    D.shared_hidden_dim = 256, D.tanh_clamp = 16.0f, D.router_bias_on_logits = false;
    D.rms_eps = kNcRmsEps, D.num_residuals = kNcNumResiduals, D.max_forget = kNcMaxForget;
    D.indexer_eps = kNcIndexerLnEps;
    (void)NemoChonkDims::parse_pattern("M-*E", &D.blocks);
    return D;
}

HostModel make_tiny(const NemoChonkDims& D, uint64_t seed) {
    Rng       rng(seed);
    HostModel M;
    auto bf = [&](const std::string& n, std::vector<uint32_t> shape, double sd, double mean = 0.0) {
        size_t c = 1;
        for (uint32_t s : shape) c *= s;
        HT t;
        t.kind  = 'b';
        t.f     = randn_bf(rng, c, sd, mean);
        t.shape = std::move(shape);
        M[n]    = std::move(t);
    };
    auto f32 = [&](const std::string& n, std::vector<uint32_t> shape, double sd, double mean = 0.0) {
        size_t c = 1;
        for (uint32_t s : shape) c *= s;
        HT t;
        t.kind  = 'f';
        t.f     = randn_f32(rng, c, sd, mean);
        t.shape = std::move(shape);
        M[n]    = std::move(t);
    };
    const uint32_t R    = D.num_residuals;
    auto           conn = [&](uint32_t sub, std::string_view base) {
        f32(NcNames::layer(sub, conn_read(base)), {R}, 0.5);
        f32(NcNames::layer(sub, conn_write(base)), {R}, 0.5);
        f32(NcNames::layer(sub, conn_ret(base)), {R}, 0.5, 1.0);
    };
    const uint32_t dim = D.dim, V = D.vocab_size, nh = D.gdp_v_heads, hr = D.gdp_householder, K = D.gdp_conv_kernel;
    const double   sx  = 1.0 / std::sqrt(double(dim));
    bf(std::string(NcNames::kEmbed), {V, dim}, 1.0);
    bf(std::string(NcNames::kNorm), {dim}, 0.1, 1.0);
    bf(std::string(NcNames::kOutput), {V, dim}, 0.05);
    f32(std::string(NcNames::kReadout), {R}, 0.5);
    for (const NcBlock& b : D.blocks) {
        const uint32_t m = b.mixer_sublayer;
        auto           L = [&](std::string_view s) { return NcNames::layer(m, s); };
        conn(m, kAttConn);
        bf(L("attention_norm.weight"), {dim}, 0.1, 1.0);
        if (b.mixer == NcMixerKind::Gdp) {
            bf(L("attention.wq.weight"), {nh * 128u, dim}, sx);
            bf(L("attention.wk.weight"), {hr * nh * 128u, dim}, sx);   // head-major [h][r][128]
            bf(L("attention.wv.weight"), {hr * nh * 64u, dim}, sx);    // head-major [h][r][64]
            bf(L("attention.wo_gate.weight"), {nh * 64u, dim}, sx);
            bf(L("attention.w_decay.weight"), {nh, dim}, sx);
            bf(L("attention.w_beta.weight"), {nh * hr, dim}, sx);       // head-major [h][r]
            bf(L("attention.q_conv1d.weight"), {nh * 128u, K}, 0.3);
            bf(L("attention.k_conv1d.weight"), {hr * nh * 128u, K}, 0.3);
            bf(L("attention.v_conv1d.weight"), {hr * nh * 64u, K}, 0.3);
            HT a;
            a.kind  = 'f';
            a.shape = {nh};
            for (uint32_t h = 0; h < nh; ++h) a.f.push_back(float(std::log(1.0 + 15.0 * rng.uni())));
            M[L("attention.decay.A_log")] = a;
            f32(L("attention.decay.dt_bias"), {nh}, 0.3);
            bf(L("attention.o_norm.weight"), {nh * 64u}, 0.1, 1.0);     // per-channel (row-split under TP)
            bf(L("attention.wo.weight"), {dim, nh * 64u}, 0.5 / std::sqrt(double(nh * 64u)));
        } else {
            const uint32_t nq = D.dsa_heads, hd = D.dsa_head_dim, ih = D.index_heads, ihd = D.index_head_dim;
            bf(L("attention.wq.weight"), {nq * hd, dim}, sx);
            bf(L("attention.wk.weight"), {hd, dim}, sx);
            bf(L("attention.wv.weight"), {hd, dim}, sx);
            bf(L("attention.wo.weight"), {dim, nq * hd}, 0.5 / std::sqrt(double(nq * hd)));
            bf(L("attention.indexer.wq_b.weight"), {ih * ihd, dim}, sx);
            bf(L("attention.indexer.wk.weight"), {ihd, dim}, sx);
            bf(L("attention.indexer.weights_proj.weight"), {ih, dim}, sx);
            bf(L("attention.indexer.q_input_norm.weight"), {dim}, 0.1, 1.0);
            bf(L("attention.indexer.q_input_norm.bias"), {dim}, 0.05);
            bf(L("attention.indexer.k_norm.weight"), {ihd}, 0.1, 1.0);
            bf(L("attention.indexer.k_norm.bias"), {ihd}, 0.05);
        }
        if (!b.has_ffn()) continue;
        const uint32_t f = b.ffn_key_sublayer();
        conn(f, kFfnConn);
        bf(NcNames::layer(f, "ffn_norm.weight"), {dim}, 0.1, 1.0);
        if (b.ffn == NcFfnKind::Dense) {
            bf(NcNames::layer(f, "ffn.ffn.w1.weight"), {D.hidden_dim, dim}, sx);
            bf(NcNames::layer(f, "ffn.ffn.w2.weight"), {dim, D.hidden_dim}, 0.7 / std::sqrt(double(D.hidden_dim)));
        } else {
            const uint32_t E = D.num_experts, I = D.expert_hidden_dim, lat = D.expert_latent_dim;
            bf(L("gate.weight"), {E, dim}, sx);
            f32(L("router_biases"), {E}, 0.01);
            f32(L("shortcut_moe_reader.read_logit"), {R}, 0.5);
            bf(L("shortcut_moe_pre_norm.weight"), {dim}, 0.1, 1.0);
            bf(L("routed_expert_down_proj.weight"), {lat, dim}, sx);
            bf(L("routed_expert_norm.weight"), {lat}, 0.1, 1.0);
            bf(L("routed_expert_up_proj.weight"), {dim, lat}, 0.5 / std::sqrt(double(lat)));
            HT w1b, w1s, w2b, w2s, w1d, w2d;
            mxfp4_quant(randn_f32(rng, size_t(E) * I * lat, 1.0 / std::sqrt(double(lat))), E * I, lat, &w1b.u8, &w1s.u8);
            mxfp4_quant(randn_f32(rng, size_t(E) * lat * I, 0.5 / std::sqrt(double(I))), E * lat, I, &w2b.u8, &w2s.u8);
            w1b.kind = w1s.kind = w2b.kind = w2s.kind = 'u';
            w1b.shape = {E, I, lat / 2u}, w1s.shape = {E, I, lat / 32u};
            w2b.shape = {E, lat, I / 2u}, w2s.shape = {E, lat, I / 32u};
            w1d.kind = w2d.kind = 'x';
            w1d.f = mxfp4_dequant(w1b.u8.data(), w1s.u8.data(), E * I, lat);
            w2d.f = mxfp4_dequant(w2b.u8.data(), w2s.u8.data(), E * lat, I);
            M[L(NcNames::kExpertsW1)] = w1b, M[L(NcNames::kExpertsW1Scale)] = w1s;
            M[L(NcNames::kExpertsW2)] = w2b, M[L(NcNames::kExpertsW2Scale)] = w2s;
            M[L("#ref.experts.w1.deq")] = w1d, M[L("#ref.experts.w2.deq")] = w2d;
            bf(L("shared_experts.w1.weight"), {D.shared_hidden_dim, dim}, sx);
            bf(L("shared_experts.w2.weight"), {dim, D.shared_hidden_dim}, 0.5 / std::sqrt(double(D.shared_hidden_dim)));
        }
    }
    return M;
}

// FP64 reference forward of the whole (unsharded) model over one sequence from an empty state, rounding to BF16
// where the nemochonk_graph.hpp equations do.
Vec ref_forward(const HostModel& M, const NemoChonkDims& D, const std::vector<int32_t>& toks) {
    const uint32_t T = uint32_t(toks.size()), dim = D.dim, V = D.vocab_size, R = D.num_residuals;
    const double   eps = D.rms_eps, mf = D.max_forget;
    auto W = [&](const std::string& n) -> const std::vector<float>& { return M.at(n).f; };
    Vec  S(size_t(T) * R * dim);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t s = 0; s < R; ++s)
            for (uint32_t d = 0; d < dim; ++d)
                S[(size_t(t) * R + s) * dim + d] = W(std::string(NcNames::kEmbed))[size_t(toks[t]) * dim + d];
    for (const NcBlock& b : D.blocks) {
        const uint32_t m = b.mixer_sublayer;
        auto           L = [&](std::string_view s) { return NcNames::layer(m, s); };
        const Vec xn = ref_read_rmsnorm(S, T, R, dim, W(L(conn_read(kAttConn))), W(L("attention_norm.weight")), eps);
        Vec       sc;   // shortcut MoE input: read from the PRE-mixer streams
        if (b.is_moe())
            sc = ref_read_rmsnorm(S, T, R, dim, W(L("shortcut_moe_reader.read_logit")), W(L("shortcut_moe_pre_norm.weight")),
                                  eps);
        Vec mix;
        if (b.mixer == NcMixerKind::Gdp) {
            GdpGeom geo;
            geo.nh = D.gdp_v_heads, geo.hr = D.gdp_householder, geo.K = D.gdp_conv_kernel;
            const auto wqkv  = concat(W(L("attention.wq.weight")), W(L("attention.wk.weight")), W(L("attention.wv.weight")));
            const auto convw = concat(W(L("attention.q_conv1d.weight")), W(L("attention.k_conv1d.weight")),
                                      W(L("attention.v_conv1d.weight")));
            const Vec qkv  = round_bf(matmul(xn, T, dim, wqkv, geo.C()));
            const Vec gate = round_bf(matmul(xn, T, dim, W(L("attention.wo_gate.weight")), geo.od()));
            const Vec dec  = round_bf(matmul(xn, T, dim, W(L("attention.w_decay.weight")), geo.nh));
            const Vec bl   = round_bf(matmul(xn, T, dim, W(L("attention.w_beta.weight")), geo.nh * geo.hr));
            GdpState  st   = gdp_zero_state(geo);
            Vec       co, o;
            ref_gdp_seq(geo, st, qkv, dec, bl, T, convw, W(L("attention.decay.A_log")), W(L("attention.decay.dt_bias")), &co,
                        &o);
            const Vec y = ref_gated_norm(o, gate, T, geo.nh, W(L("attention.o_norm.weight")));
            mix         = round_bf(matmul(y, T, geo.od(), W(L("attention.wo.weight")), dim));
        } else {
            const uint32_t nq = D.dsa_heads, hd = D.dsa_head_dim, ih = D.index_heads, ihd = D.index_head_dim;
            const double   ie = D.indexer_eps;
            const Vec q    = round_bf(matmul(xn, T, dim, W(L("attention.wq.weight")), nq * hd));
            const Vec k    = round_bf(matmul(xn, T, dim, W(L("attention.wk.weight")), hd));
            const Vec v    = round_bf(matmul(xn, T, dim, W(L("attention.wv.weight")), hd));
            const Vec qin  = ref_layernorm(xn, T, dim, W(L("attention.indexer.q_input_norm.weight")),
                                           W(L("attention.indexer.q_input_norm.bias")), ie);
            const Vec qi   = round_bf(matmul(qin, T, dim, W(L("attention.indexer.wq_b.weight")), ih * ihd));
            const Vec kraw = round_bf(matmul(xn, T, dim, W(L("attention.indexer.wk.weight")), ihd));
            const Vec ki   = ref_layernorm(kraw, T, ihd, W(L("attention.indexer.k_norm.weight")),
                                           W(L("attention.indexer.k_norm.bias")), ie);
            // wi = bf16(xn @ weights_proj^T), scaled by (ih * ihd)^-0.5 in F32 inside the indexer kernel.
            Vec         wi     = round_bf(matmul(xn, T, dim, W(L("attention.indexer.weights_proj.weight")), ih));
            const float wscale = 1.0f / std::sqrt(float(ih * ihd));
            for (double& x : wi) x = double(float(x) * wscale);
            Vec ao(size_t(T) * nq * hd);
            for (uint32_t t = 0; t < T; ++t) {
                const Vec qi_t(qi.begin() + ptrdiff_t(t) * ih * ihd, qi.begin() + ptrdiff_t(t + 1u) * ih * ihd);
                const Vec wi_t(wi.begin() + ptrdiff_t(t) * ih, wi.begin() + ptrdiff_t(t + 1u) * ih);
                const Vec q_t(q.begin() + ptrdiff_t(t) * nq * hd, q.begin() + ptrdiff_t(t + 1u) * nq * hd);
                const Vec o_t = ref_mqa(q_t, k, v, ref_select(qi_t, wi_t, ki, t, ih, ihd, D.index_topk), nq, hd);
                std::copy(o_t.begin(), o_t.end(), ao.begin() + ptrdiff_t(t) * nq * hd);
            }
            mix = round_bf(matmul(ao, T, nq * hd, W(L("attention.wo.weight")), dim));
        }
        ref_write(S, T, R, dim, mix, nullptr, W(L(conn_write(kAttConn))), W(L(conn_ret(kAttConn))), mf);
        if (!b.has_ffn()) continue;
        const uint32_t f  = b.ffn_key_sublayer();
        auto           F  = [&](std::string_view s) { return NcNames::layer(f, s); };
        const Vec      xf = ref_read_rmsnorm(S, T, R, dim, W(F(conn_read(kFfnConn))), W(F("ffn_norm.weight")), eps);
        auto relu2v = [&](Vec h) {   // BF16 clamped_relu2 kernel output (feeds a BF16 GEMM)
            for (double& x : h) x = rb(relu2c(x, D.tanh_clamp));
            return h;
        };
        if (b.ffn == NcFfnKind::Dense) {
            const Vec a   = relu2v(round_bf(matmul(xf, T, dim, W(F("ffn.ffn.w1.weight")), D.hidden_dim)));
            const Vec out = round_bf(matmul(a, T, D.hidden_dim, W(F("ffn.ffn.w2.weight")), dim));
            ref_write(S, T, R, dim, out, nullptr, W(F(conn_write(kFfnConn))), W(F(conn_ret(kFfnConn))), mf);
        } else {
            const uint32_t E = D.num_experts, k = D.moe_topk, lat = D.expert_latent_dim, I = D.expert_hidden_dim;
            const Vec      lg = matmul(sc, T, dim, W(L("gate.weight")), E);
            std::vector<int32_t> ids;
            std::vector<double>  wts;
            ref_router(lg, W(L("router_biases")), T, E, k, D.routed_scale, D.router_bias_on_logits, &ids, &wts);
            const Vec z      = round_bf(matmul(sc, T, dim, W(L("routed_expert_down_proj.weight")), lat));
            const Vec y      = ref_moe(z, T, ids, wts, k, W(L("#ref.experts.w1.deq")), W(L("#ref.experts.w2.deq")), E, I,
                                       lat, D.tanh_clamp);
            const Vec yn     = ref_rmsnorm(y, T, lat, W(L("routed_expert_norm.weight")), eps);
            const Vec routed = round_bf(matmul(yn, T, lat, W(L("routed_expert_up_proj.weight")), dim));
            const Vec a      = relu2v(round_bf(matmul(xf, T, dim, W(L("shared_experts.w1.weight")), D.shared_hidden_dim)));
            const Vec shared = round_bf(matmul(a, T, D.shared_hidden_dim, W(L("shared_experts.w2.weight")), dim));
            ref_write(S, T, R, dim, routed, &shared, W(F(conn_write(kFfnConn))), W(F(conn_ret(kFfnConn))), mf);
        }
    }
    const Vec xr = ref_read_rmsnorm(S, T, R, dim, W(std::string(NcNames::kReadout)), W(std::string(NcNames::kNorm)), eps);
    return matmul(xr, T, dim, W(std::string(NcNames::kOutput)), V);
}

// ---- TP sharding of the host model (rank r of 2) ----
HT rows_of(const HT& t, uint32_t r0, uint32_t r1) {
    HT           o    = t;
    const size_t cols = t.shape.size() > 1 ? t.f.size() / t.shape[0] : 1u;
    o.f.assign(t.f.begin() + ptrdiff_t(size_t(r0) * cols), t.f.begin() + ptrdiff_t(size_t(r1) * cols));
    o.shape[0] = r1 - r0;
    return o;
}
HT cols_of(const HT& t, uint32_t c0, uint32_t c1) {
    HT             o = t;
    const uint32_t R = t.shape[0], C = t.shape[1];
    o.f.clear();
    for (uint32_t r = 0; r < R; ++r) {
        o.f.insert(o.f.end(), t.f.begin() + ptrdiff_t(size_t(r) * C + c0), t.f.begin() + ptrdiff_t(size_t(r) * C + c1));
    }
    o.shape[1] = c1 - c0;
    return o;
}
HT u8_mid(const HT& t, uint32_t m0, uint32_t m1) {   // [E, R, X] -> [E, m1 - m0, X]
    HT             o = t;
    const uint32_t E = t.shape[0], R = t.shape[1], X = t.shape[2];
    o.u8.clear();
    for (uint32_t e = 0; e < E; ++e) {
        o.u8.insert(o.u8.end(), t.u8.begin() + ptrdiff_t((size_t(e) * R + m0) * X),
                    t.u8.begin() + ptrdiff_t((size_t(e) * R + m1) * X));
    }
    o.shape[1] = m1 - m0;
    return o;
}
HT u8_last(const HT& t, uint32_t c0, uint32_t c1) {  // [E, R, X] -> [E, R, c1 - c0]
    HT             o = t;
    const uint32_t E = t.shape[0], R = t.shape[1], X = t.shape[2];
    o.u8.clear();
    for (size_t row = 0; row < size_t(E) * R; ++row) {
        o.u8.insert(o.u8.end(), t.u8.begin() + ptrdiff_t(row * X + c0), t.u8.begin() + ptrdiff_t(row * X + c1));
    }
    o.shape[2] = c1 - c0;
    return o;
}
// Tiny MTP module (bind_rank_views names: mtp_norm_{e,h}.weight, mtp_norm.weight, mtp_linear.half{0,1} [dim, dim]
// column halves, mtp_layers.0.<trunk DSA + MoE names incl. the packed experts>).
void add_tiny_mtp(HostModel& M, const NemoChonkDims& D, uint64_t seed) {
    Rng  rng(seed);
    auto bf = [&](const std::string& n, std::vector<uint32_t> shape, double sd, double mean = 0.0) {
        size_t c = 1;
        for (uint32_t s : shape) c *= s;
        HT t;
        t.kind  = 'b';
        t.f     = randn_bf(rng, c, sd, mean);
        t.shape = std::move(shape);
        M[n]    = std::move(t);
    };
    const uint32_t dim = D.dim;
    const double   s   = 1.0 / std::sqrt(double(dim));
    const std::string P = "mtp_layers.0.";
    bf("mtp_norm_e.weight", {dim}, 0.1, 1.0);
    bf("mtp_norm_h.weight", {dim}, 0.1, 1.0);
    bf("mtp_norm.weight", {dim}, 0.1, 1.0);
    bf("mtp_linear.half0", {dim, dim}, s);
    bf("mtp_linear.half1", {dim, dim}, s);
    bf(P + "attention_norm.weight", {dim}, 0.1, 1.0);
    bf(P + "ffn_norm.weight", {dim}, 0.1, 1.0);
    const uint32_t nq = D.dsa_heads, hd = D.dsa_head_dim, ih = D.index_heads, ihd = D.index_head_dim;
    bf(P + "attention.wq.weight", {nq * hd, dim}, s);
    bf(P + "attention.wk.weight", {hd, dim}, s);
    bf(P + "attention.wv.weight", {hd, dim}, s);
    bf(P + "attention.wo.weight", {dim, nq * hd}, 0.5 / std::sqrt(double(nq * hd)));
    bf(P + "attention.indexer.wq_b.weight", {ih * ihd, dim}, s);
    bf(P + "attention.indexer.wk.weight", {ihd, dim}, s);
    bf(P + "attention.indexer.weights_proj.weight", {ih, dim}, s);
    bf(P + "attention.indexer.q_input_norm.weight", {dim}, 0.1, 1.0);
    bf(P + "attention.indexer.q_input_norm.bias", {dim}, 0.05);
    bf(P + "attention.indexer.k_norm.weight", {ihd}, 0.1, 1.0);
    bf(P + "attention.indexer.k_norm.bias", {ihd}, 0.05);
    const uint32_t E = D.num_experts, I = D.expert_hidden_dim, lat = D.expert_latent_dim;
    bf(P + "gate.weight", {E, dim}, s);
    {
        HT t;
        t.kind  = 'f';
        t.f     = randn_f32(rng, E, 0.01);
        t.shape = {E};
        M[P + "router_biases"] = std::move(t);
    }
    bf(P + "shortcut_moe_pre_norm.weight", {dim}, 0.1, 1.0);
    bf(P + "routed_expert_down_proj.weight", {lat, dim}, s);
    bf(P + "routed_expert_norm.weight", {lat}, 0.1, 1.0);
    bf(P + "routed_expert_up_proj.weight", {dim, lat}, 0.5 / std::sqrt(double(lat)));
    HT w1b, w1s, w2b, w2s;
    mxfp4_quant(randn_f32(rng, size_t(E) * I * lat, 1.0 / std::sqrt(double(lat))), E * I, lat, &w1b.u8, &w1s.u8);
    mxfp4_quant(randn_f32(rng, size_t(E) * lat * I, 0.5 / std::sqrt(double(I))), E * lat, I, &w2b.u8, &w2s.u8);
    w1b.kind = w1s.kind = w2b.kind = w2s.kind = 'u';
    w1b.shape = {E, I, lat / 2u}, w1s.shape = {E, I, lat / 32u};
    w2b.shape = {E, lat, I / 2u}, w2s.shape = {E, lat, I / 32u};
    M[P + std::string(NcNames::kExpertsW1)] = w1b, M[P + std::string(NcNames::kExpertsW1Scale)] = w1s;
    M[P + std::string(NcNames::kExpertsW2)] = w2b, M[P + std::string(NcNames::kExpertsW2Scale)] = w2s;
    bf(P + "shared_experts.w1.weight", {D.shared_hidden_dim, dim}, s);
    bf(P + "shared_experts.w2.weight", {dim, D.shared_hidden_dim}, 0.5 / std::sqrt(double(D.shared_hidden_dim)));
}

HostModel shard(const HostModel& M, const NemoChonkDims& D, uint32_t r) {
    const uint32_t tp = 2;
    HostModel      R;
    for (const auto& [n, t] : M) {
        if (t.kind != 'x') R[n] = t;
    }
    const uint32_t Vl = D.vocab_local(tp);
    R[std::string(NcNames::kEmbed)]  = rows_of(M.at(std::string(NcNames::kEmbed)), r * Vl, (r + 1u) * Vl);
    R[std::string(NcNames::kOutput)] = rows_of(M.at(std::string(NcNames::kOutput)), r * Vl, (r + 1u) * Vl);
    for (const NcBlock& b : D.blocks) {
        const uint32_t m = b.mixer_sublayer;
        auto           L = [&](std::string_view s) { return NcNames::layer(m, s); };
        auto rows = [&](std::string_view s, uint32_t r0, uint32_t r1) { R[L(s)] = rows_of(M.at(L(s)), r0, r1); };
        auto cols = [&](std::string_view s, uint32_t c0, uint32_t c1) { R[L(s)] = cols_of(M.at(L(s)), c0, c1); };
        if (b.mixer == NcMixerKind::Gdp) {
            const uint32_t h = D.gdp_heads_local(tp), hr = D.gdp_householder;
            const uint32_t q0 = r * h * 128u, k0 = r * h * hr * 128u, v0 = r * h * hr * 64u;
            rows("attention.wq.weight", q0, q0 + h * 128u);
            rows("attention.wk.weight", k0, k0 + h * hr * 128u);
            rows("attention.wv.weight", v0, v0 + h * hr * 64u);
            rows("attention.q_conv1d.weight", q0, q0 + h * 128u);
            rows("attention.k_conv1d.weight", k0, k0 + h * hr * 128u);
            rows("attention.v_conv1d.weight", v0, v0 + h * hr * 64u);
            rows("attention.wo_gate.weight", r * h * 64u, (r + 1u) * h * 64u);
            rows("attention.w_decay.weight", r * h, (r + 1u) * h);
            rows("attention.w_beta.weight", r * h * hr, (r + 1u) * h * hr);
            rows("attention.decay.A_log", r * h, (r + 1u) * h);
            rows("attention.decay.dt_bias", r * h, (r + 1u) * h);
            rows("attention.o_norm.weight", r * h * 64u, (r + 1u) * h * 64u);
            cols("attention.wo.weight", r * h * 64u, (r + 1u) * h * 64u);
        } else {
            const uint32_t qn = D.dsa_heads_local(tp) * D.dsa_head_dim;
            rows("attention.wq.weight", r * qn, (r + 1u) * qn);
            cols("attention.wo.weight", r * qn, (r + 1u) * qn);
        }
        if (b.ffn == NcFfnKind::Dense) {
            const uint32_t    f = b.ffn_sublayer, hl = D.hidden_local(tp);
            const std::string n1 = NcNames::layer(f, "ffn.ffn.w1.weight"), n2 = NcNames::layer(f, "ffn.ffn.w2.weight");
            R[n1] = rows_of(M.at(n1), r * hl, (r + 1u) * hl);
            R[n2] = cols_of(M.at(n2), r * hl, (r + 1u) * hl);
        } else if (b.ffn == NcFfnKind::Moe) {
            const uint32_t il = D.expert_hidden_local(tp), sl = D.shared_hidden_local(tp);
            R[L(NcNames::kExpertsW1)]      = u8_mid(M.at(L(NcNames::kExpertsW1)), r * il, (r + 1u) * il);
            R[L(NcNames::kExpertsW1Scale)] = u8_mid(M.at(L(NcNames::kExpertsW1Scale)), r * il, (r + 1u) * il);
            R[L(NcNames::kExpertsW2)]      = u8_last(M.at(L(NcNames::kExpertsW2)), r * il / 2u, (r + 1u) * il / 2u);
            R[L(NcNames::kExpertsW2Scale)] =
                u8_last(M.at(L(NcNames::kExpertsW2Scale)), r * il / kNcMxfp4Block, (r + 1u) * il / kNcMxfp4Block);
            rows("shared_experts.w1.weight", r * sl, (r + 1u) * sl);
            cols("shared_experts.w2.weight", r * sl, (r + 1u) * sl);
        }
    }
    // MTP module (when present): sharded like a trunk DSA + MoE block; rank r keeps mtp_linear column half r.
    if (M.count("mtp_norm_e.weight")) {
        const std::string P  = "mtp_layers.0.";
        const uint32_t    qn = D.dsa_heads_local(tp) * D.dsa_head_dim, il = D.expert_hidden_local(tp);
        const uint32_t    sl = D.shared_hidden_local(tp);
        auto rows = [&](const std::string& n, uint32_t r0, uint32_t r1) { R[n] = rows_of(M.at(n), r0, r1); };
        auto cols = [&](const std::string& n, uint32_t c0, uint32_t c1) { R[n] = cols_of(M.at(n), c0, c1); };
        rows(P + "attention.wq.weight", r * qn, (r + 1u) * qn);
        cols(P + "attention.wo.weight", r * qn, (r + 1u) * qn);
        const std::string e1 = P + std::string(NcNames::kExpertsW1), e1s = P + std::string(NcNames::kExpertsW1Scale);
        const std::string e2 = P + std::string(NcNames::kExpertsW2), e2s = P + std::string(NcNames::kExpertsW2Scale);
        R[e1]  = u8_mid(M.at(e1), r * il, (r + 1u) * il);
        R[e1s] = u8_mid(M.at(e1s), r * il, (r + 1u) * il);
        R[e2]  = u8_last(M.at(e2), r * il / 2u, (r + 1u) * il / 2u);
        R[e2s] = u8_last(M.at(e2s), r * il / kNcMxfp4Block, (r + 1u) * il / kNcMxfp4Block);
        rows(P + "shared_experts.w1.weight", r * sl, (r + 1u) * sl);
        cols(P + "shared_experts.w2.weight", r * sl, (r + 1u) * sl);
        R["mtp_linear.half0"] = M.at(r == 0u ? "mtp_linear.half0" : "mtp_linear.half1");
        R.erase("mtp_linear.half1");
    }
    return R;
}

// Uploads a (rank-local) host model and binds the graph views. `fused`: provide a pack_wqkv callback (fused wqkv
// GEMM); otherwise an empty callback (3 GEMMs + pack_qkv).
Status bind_uploaded(Gpu& g, const HostModel& M, const NemoChonkDims& D, uint32_t tp, bool fused,
                     NemoChonkRankViews* out) {
    std::map<std::string, DeviceView> dv;
    for (const auto& [n, t] : M) {
        if (t.kind == 'x') continue;
        const DeviceView v = t.kind == 'b' ? up_bf(g, t.f) : (t.kind == 'f' ? up_f32(g, t.f) : up_u8(g, t.u8));
        if (!v.valid()) return Status::Err(ErrorCode::OutOfMemory, "upload " + n);
        dv[n] = v;
    }
    auto lookup = [&dv](const std::string& n) -> DeviceView {
        auto it = dv.find(n);
        return it == dv.end() ? DeviceView{} : it->second;
    };
    NcPackWqkvFn pack;
    if (fused) {
        pack = [&g](uint32_t, const DeviceView& wq, const DeviceView& wk, const DeviceView& wv, DeviceView* o) -> Status {
            const DeviceView dst = galloc(g, wq.size + wk.size + wv.size);
            if (!dst.valid()) return Status::Err(ErrorCode::OutOfMemory, "pack alloc");
            if (Status s = g.st().copy_d2d_async(wq, dst.slice(0, wq.size), wq.size); !s.ok()) return s;
            if (Status s = g.st().copy_d2d_async(wk, dst.slice(wq.size, wk.size), wk.size); !s.ok()) return s;
            if (Status s = g.st().copy_d2d_async(wv, dst.slice(wq.size + wk.size, wv.size), wv.size); !s.ok()) return s;
            *o = dst;
            return g.st().synchronize();
        };
    }
    return bind_rank_views(D, tp, lookup, pack, out);
}

void run_graph_case(std::vector<Gpu*> gpus, const HostModel& M, const NemoChonkDims& D, const Vec& ref,
                    const std::vector<int32_t>& toks, bool fused, bool kv_fp8 = false) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::vector<NemoChonkRankViews> views(tp);
    std::vector<HipDevice*>         devs;
    for (uint32_t r = 0; r < tp; ++r) {
        devs.push_back(gpus[r]->dev.get());
        ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, fused, &views[r]));
    }
    NemoChonkGraphOptions o;
    o.dev_snapshots = 1;   // one device snapshot: the second one pushes the first to pinned host RAM
    o.tp = tp, o.max_slots = 6, o.max_model_len = 64, o.max_tokens = 32, o.logits_rows = 32, o.page_tokens = 16;
    o.num_kv_pages = 24, o.scratch_records = 2, o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
    // Small context- / expert-sized scratches so the 20-token prefill runs the indexer (8 rows) and the MoE
    // (>= 16 rows) in row chunks.
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
    o.kv_fp8               = kv_fp8;
    std::unique_ptr<NemoChonkGraph> graph;
    ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {}, &graph));
    NemoChonkStatePool& pool = graph->state_pool();
    const uint32_t      P = uint32_t(toks.size()), V = D.vocab_size;
    const char*         path = kv_fp8 ? (fused ? "fused-wqkv+kv-fp8" : "3gemm+pack+kv-fp8") : (fused ? "fused-wqkv" : "3gemm+pack");
    CHECK(graph->state_pool().config().kv_fp8 == kv_fp8, "tp=%u %s: kv_fp8 option not applied", tp, path);
    // FP8 E4M3FN KV quantizes K / V / indexer-K (attention math stays FP32): looser bound vs the BF16-KV FP64
    // reference; every self-consistency check below (decode == prefill, batches, chunks, replays) keeps its bound.
    const double ref_tol = kv_fp8 ? 1e-1 : 2e-2;

    // (a) one-shot prefill, all logits, vs the FP64 reference.
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    ST(pool.acquire_any_slot(&s0));
    NcSeqInput q;
    q.slot       = s0;
    q.tokens     = std::span<const int32_t>(toks.data(), P);
    q.all_logits = true;
    NcForwardRequest req;
    req.seqs = std::span<const NcSeqInput>(&q, 1u);
    NcForwardResult res;
    ST(graph->forward(req, &res));
    CHECK(res.num_logit_rows == P, "tp=%u %s prefill rows %u != %u", tp, path, res.num_logit_rows, P);
    std::vector<float> pre(size_t(P) * V), row(V);
    Diff               dref;
    for (uint32_t t = 0; t < P; ++t) {
        ST(graph->logits_row(t, std::span<float>(pre.data() + size_t(t) * V, V)));
        const Diff d = diff(pre.data() + size_t(t) * V, ref.data() + size_t(t) * V, V);
        dref.max_abs = std::max(dref.max_abs, d.max_abs);
        dref.nonfinite += d.nonfinite;
    }
    std::printf("  tp=%u %s prefill vs FP64 reference: max_abs_diff=%.3e nonfinite=%llu\n", tp, path, dref.max_abs,
                (unsigned long long)dref.nonfinite);
    CHECK(dref.nonfinite == 0u, "tp=%u %s prefill: %llu non-finite logits", tp, path, (unsigned long long)dref.nonfinite);
    CHECK(dref.max_abs < ref_tol, "tp=%u %s prefill vs reference: max_abs_diff %.3e >= %.0e", tp, path, dref.max_abs,
          ref_tol);

    // (b) token-by-token decode == prefill (exact-dense positions and sparse positions > index_topk).
    ST(pool.acquire_any_slot(&s1));
    double dec_max = 0.0;
    for (uint32_t t = 0; t < P; ++t) {
        NcSeqInput d1;
        d1.slot   = s1;
        d1.tokens = std::span<const int32_t>(toks.data() + t, 1u);
        req.seqs  = std::span<const NcSeqInput>(&d1, 1u);
        ST(graph->forward(req, &res));
        ST(graph->logits_row(0, row));
        const Diff d = diff(row.data(), pre.data() + size_t(t) * V, V);
        dec_max      = std::max(dec_max, d.max_abs);
        CHECK(d.nonfinite == 0u, "tp=%u %s decode t=%u non-finite logits", tp, path, t);
    }
    std::printf("  tp=%u %s decode vs prefill: max_abs_diff=%.3e\n", tp, path, dec_max);
    CHECK(dec_max < 2e-2, "tp=%u %s decode vs prefill: max_abs_diff %.3e >= 2e-2", tp, path, dec_max);

    // (b2) multi-sequence ragged batches (cu_seqlens, per-sequence records, DSA paging across slots, row mapping):
    //      step 1 = {A: toks[0, 5) all rows, B: toks[0, 3) all rows}; step 2 = {A: toks[5] last row, B: toks[3, P) all}.
    {
        uint32_t sa = 0, sb = 0;
        ST(pool.acquire_any_slot(&sa));
        ST(pool.acquire_any_slot(&sb));
        double                    bmax = 0.0;
        std::array<NcSeqInput, 2> two{};
        two[0].slot = sa, two[0].tokens = std::span<const int32_t>(toks.data(), 5u), two[0].all_logits = true;
        two[1].slot = sb, two[1].tokens = std::span<const int32_t>(toks.data(), 3u), two[1].all_logits = true;
        req.seqs = std::span<const NcSeqInput>(two.data(), 2u);
        ST(graph->forward(req, &res));
        CHECK(res.num_logit_rows == 8u, "tp=%u %s batched step 1 rows %u != 8", tp, path, res.num_logit_rows);
        for (uint32_t i = 0; i < res.num_logit_rows && i < res.rows.size(); ++i) {
            ST(graph->logits_row(i, row));
            bmax = std::max(bmax, diff(row.data(), pre.data() + size_t(res.rows[i].token) * V, V).max_abs);
        }
        two[0].tokens = std::span<const int32_t>(toks.data() + 5u, 1u), two[0].all_logits = false, two[0].want_logits = true;
        two[1].tokens = std::span<const int32_t>(toks.data() + 3u, P - 3u);
        ST(graph->forward(req, &res));
        CHECK(res.num_logit_rows == 1u + (P - 3u), "tp=%u %s batched step 2 rows %u", tp, path, res.num_logit_rows);
        for (uint32_t i = 0; i < res.num_logit_rows && i < res.rows.size(); ++i) {
            const uint32_t base = res.rows[i].seq == 0u ? 5u : 3u;
            ST(graph->logits_row(i, row));
            bmax = std::max(bmax, diff(row.data(), pre.data() + size_t(base + res.rows[i].token) * V, V).max_abs);
        }
        std::printf("  tp=%u %s ragged multi-sequence batches vs prefill: max_abs_diff=%.3e\n", tp, path, bmax);
        CHECK(bmax < 2e-2, "tp=%u %s ragged batches vs prefill: max_abs_diff %.3e >= 2e-2", tp, path, bmax);
        pool.free_slot(sa), pool.free_slot(sb);
    }

    // (b3) greedy_only forwards (device argmax, 8 B / row D2H): greedy() == host argmax of the on-demand logits rows,
    //      over a prefill and 4 greedy decode steps (HipGraph warm-up / capture / replay when graphs are on).
    {
        uint32_t sg = 0;
        ST(pool.acquire_any_slot(&sg));
        std::vector<int32_t> ids(1, 0);
        int32_t              cur = 0;
        for (uint32_t step = 0; step < 5u; ++step) {
            NcSeqInput q1;
            q1.slot          = sg;
            q1.tokens        = step == 0u ? std::span<const int32_t>(toks.data(), P) : std::span<const int32_t>(&cur, 1u);
            q1.want_logits   = true;
            req.seqs         = std::span<const NcSeqInput>(&q1, 1u);
            req.greedy_only  = true;
            ST(graph->forward(req, &res));
            ST(graph->greedy(ids));
            ST(graph->logits_row(0, row));
            int32_t best = 0;
            for (uint32_t v = 1; v < V; ++v) {
                const float a = std::isnan(row[v]) ? -std::numeric_limits<float>::infinity() : row[v];
                const float b = std::isnan(row[size_t(best)]) ? -std::numeric_limits<float>::infinity() : row[size_t(best)];
                if (a > b) best = int32_t(v);
            }
            CHECK(ids[0] == best, "tp=%u %s greedy_only step %u: device argmax %d != host argmax %d", tp, path, step,
                  ids[0], best);
            cur = ids[0];
        }
        req.greedy_only = false;
        pool.free_slot(sg);
    }

    // (c) chunked prefill (5 + rest) of a single sequence vs the one-shot prefill.
    ST(pool.acquire_any_slot(&s2));
    const uint32_t c0        = 5;
    double         chunk_max = 0.0;
    for (uint32_t pos = 0; pos < P;) {
        const uint32_t n = pos == 0 ? c0 : P - pos;
        NcSeqInput     c;
        c.slot       = s2;
        c.tokens     = std::span<const int32_t>(toks.data() + pos, n);
        c.all_logits = true;
        req.seqs     = std::span<const NcSeqInput>(&c, 1u);
        ST(graph->forward(req, &res));
        for (uint32_t j = 0; j < n; ++j) {
            ST(graph->logits_row(j, row));
            chunk_max = std::max(chunk_max, diff(row.data(), pre.data() + size_t(pos + j) * V, V).max_abs);
        }
        pos += n;
    }
    CHECK(chunk_max < 2e-2, "tp=%u %s chunked prefill vs one-shot: max_abs_diff %.3e", tp, path, chunk_max);

    // (d) checkpoint -> speculative token -> rollback -> same token reproduces bit-identical logits.
    const int32_t extra = toks[0];
    ST(pool.checkpoint(s1));
    std::vector<float> first(V), second(V);
    NcSeqInput         x;
    x.slot   = s1;
    x.tokens = std::span<const int32_t>(&extra, 1u);
    req.seqs = std::span<const NcSeqInput>(&x, 1u);
    ST(graph->forward(req, &res));
    ST(graph->logits_row(0, first));
    ST(pool.rollback(s1));
    CHECK(pool.seq_len(s1) == P, "tp=%u %s rollback seq_len %u != %u", tp, path, pool.seq_len(s1), P);
    ST(graph->forward(req, &res));
    ST(graph->logits_row(0, second));
    CHECK(diff(second.data(), first.data(), V).max_abs == 0.0, "tp=%u %s rollback replay is not bit-identical", tp, path);

    // (e) snapshot -> evicted to the host tier -> advance -> restore -> the same token reproduces bit-identical logits.
    ST(pool.snapshot_recurrent(s2));
    ST(pool.snapshot_recurrent(s1));
    CHECK(pool.snapshot_on_host(s2) && !pool.snapshot_on_host(s1), "tp=%u %s snapshot LRU placement", tp, path);
    NcSeqInput sx;
    sx.slot   = s2;
    sx.tokens = std::span<const int32_t>(&extra, 1u);
    req.seqs  = std::span<const NcSeqInput>(&sx, 1u);
    ST(graph->forward(req, &res));
    ST(graph->logits_row(0, first));
    ST(pool.restore_recurrent(s2));
    CHECK(pool.seq_len(s2) == P, "tp=%u %s restore seq_len %u != %u", tp, path, pool.seq_len(s2), P);
    ST(graph->forward(req, &res));
    ST(graph->logits_row(0, second));
    CHECK(diff(second.data(), first.data(), V).max_abs == 0.0, "tp=%u %s snapshot restore replay is not bit-identical", tp,
          path);
    pool.free_slot(s0), pool.free_slot(s1), pool.free_slot(s2);
}

void test_graph(Gpu& g0, Gpu* g1) {
    const NemoChonkDims D = tiny_dims();
    if (Status s = D.validate(1); !s.ok()) {
        CHECK(false, "tiny dims invalid (tp=1): %s", s.message.c_str());
        return;
    }
    const HostModel M = make_tiny(D, 42);
    Rng             rng(43);
    // 20 tokens: > index_topk = 8 (exact-dense AND sparse DSA positions) and > 16 rows (the MoE prefill tiling and
    // the padded GEMM buckets every production prefill takes); spans two 16-token KV pages.
    std::vector<int32_t> toks(20);
    for (int32_t& t : toks) t = int32_t(3u + rng.next() % (D.vocab_size - 3u));
    const Vec ref = ref_forward(M, D, toks);
    run_graph_case({&g0}, M, D, ref, toks, /*fused=*/true);
    g0.keep.clear();
    run_graph_case({&g0}, M, D, ref, toks, /*fused=*/false);
    if (g1 != nullptr) {
        if (Status s = D.validate(2); !s.ok()) {
            CHECK(false, "tiny dims invalid (tp=2): %s", s.message.c_str());
            return;
        }
        g0.keep.clear();
        run_graph_case({&g0, g1}, M, D, ref, toks, /*fused=*/false);
        g0.keep.clear();
        g1->keep.clear();
        run_graph_case({&g0, g1}, M, D, ref, toks, /*fused=*/false, /*kv_fp8=*/true);
    } else {
        std::printf("  SKIP tp=2 graph case: no second GPU\n");
    }
    g0.keep.clear();
    run_graph_case({&g0}, M, D, ref, toks, /*fused=*/false, /*kv_fp8=*/true);
}

// =====================================================================================================================
// 9. Built-in MTP speculative decoding (`--spec mtp`) T = 0 parity: greedy one-token decoding (reference) vs the engine's
//    verify / accept / MTP catch-up + chained-draft loop, with (a) the MTP drafts, (b) oracle drafts (full
//    acceptance), (c) oracle drafts with a corrupted middle draft (partial acceptance + recurrent-state rollback). The
//    generated token ids must be bit-identical in every mode (rows-exact kernels + O(1) spec-record commit).
// =====================================================================================================================
void run_mtp_case(std::vector<Gpu*> gpus, const HostModel& M, const NemoChonkDims& D, const std::vector<int32_t>& prompt,
                  bool kv_fp8) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::vector<NemoChonkRankViews> views(tp);
    std::vector<HipDevice*>         devs;
    for (uint32_t r = 0; r < tp; ++r) {
        devs.push_back(gpus[r]->dev.get());
        ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &views[r]));
    }
    NemoChonkGraphOptions o;
    o.tp = tp, o.max_slots = 4, o.max_model_len = 64, o.max_tokens = 32, o.logits_rows = 32, o.page_tokens = 16;
    o.num_kv_pages = 20, o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
    o.kv_fp8               = kv_fp8;
    o.mtp_depth            = 3;
    std::unique_ptr<NemoChonkGraph> graph;
    ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {}, &graph));
    if (!graph) return;
    CHECK(graph->mtp_enabled() && graph->dims().mtp_depth == 3u, "tp=%u: MTP not enabled", tp);
    if (!graph->mtp_enabled()) return;
    NemoChonkStatePool& pool = graph->state_pool();
    const uint32_t      P = uint32_t(prompt.size()), N = 12, K = 3;
    const char*         kv = kv_fp8 ? "kv-fp8" : "kv-bf16";

    auto prefill = [&](uint32_t slot, int32_t* first) {
        *first = 0;
        NcSeqInput q;
        q.slot   = slot;
        q.tokens = std::span<const int32_t>(prompt.data(), P);
        NcForwardRequest req;
        req.seqs        = std::span<const NcSeqInput>(&q, 1u);
        req.greedy_only = true;
        NcForwardResult res;
        std::vector<int32_t> id(1, 0);
        ST(graph->forward(req, &res));
        ST(graph->greedy(id));
        *first = id[0];
    };

    // Reference: plain greedy decoding.
    uint32_t sr = 0;
    ST(pool.acquire_any_slot(&sr));
    std::vector<int32_t> ref(1, 0);
    prefill(sr, &ref[0]);
    while (ref.size() < N) {
        NcSeqInput q;
        q.slot   = sr;
        q.tokens = std::span<const int32_t>(&ref.back(), 1u);
        NcForwardRequest req;
        req.seqs        = std::span<const NcSeqInput>(&q, 1u);
        req.greedy_only = true;
        NcForwardResult      res;
        std::vector<int32_t> id(1, 0);
        ST(graph->forward(req, &res));
        ST(graph->greedy(id));
        ref.push_back(id[0]);
    }
    pool.free_slot(sr);

    for (int mode = 0; mode < 3; ++mode) {
        const char* mname = mode == 0 ? "mtp-drafts" : (mode == 1 ? "oracle-drafts" : "corrupted-drafts");
        uint32_t    s     = 0;
        ST(pool.acquire_any_slot(&s));
        std::vector<int32_t> out(1, 0);
        prefill(s, &out[0]);
        // MTP catch-up over the prompt (+ first draft), then K - 1 chained drafts.
        std::array<int32_t, 4> vin{};
        uint32_t               ndraft = 0;
        auto run_drafts = [&](uint32_t pos0, std::span<const int32_t> toks) {
            NcMtpSeq m;
            m.slot   = s;
            m.pos0   = pos0;
            m.tokens = toks;
            m.h_row  = 0;
            NcMtpRequest req;
            req.seqs = std::span<const NcMtpSeq>(&m, 1u);
            std::vector<int32_t> d(1, 0);
            ST(graph->mtp_forward(req, d));
            vin[1]          = d[0];
            uint32_t last_p = pos0 + uint32_t(toks.size()) - 1u;
            for (uint32_t k = 1; k < K; ++k) {
                NcMtpSeq c;
                c.slot     = s;
                c.pos0     = ++last_p;
                c.tokens   = std::span<const int32_t>(&vin[k], 1u);
                c.h_row    = -1;
                c.prev_seq = 0;
                req.seqs   = std::span<const NcMtpSeq>(&c, 1u);
                ST(graph->mtp_forward(req, d));
                vin[k + 1u] = d[0];
            }
            for (uint32_t k = 1; k <= K; ++k) {
                CHECK(vin[k] >= 0 && uint32_t(vin[k]) < D.vocab_size, "tp=%u %s: draft id %d out of range", tp, kv,
                      vin[k]);
            }
            ndraft = K;
        };
        {
            std::vector<int32_t> shifted(prompt.begin() + 1, prompt.end());
            shifted.push_back(out[0]);
            run_drafts(0u, shifted);
        }
        uint32_t accepted_total = 0;
        while (out.size() < N) {
            const uint32_t base = pool.seq_len(s);
            vin[0]              = out.back();
            if (mode >= 1) {   // oracle drafts = the reference continuation (mode 2 corrupts the middle one)
                for (uint32_t k = 1; k <= K; ++k) {
                    const size_t ix = out.size() - 1u + k;
                    vin[k]          = ix < ref.size() ? ref[ix] : 0;
                }
                if (mode == 2) vin[2] = (vin[2] + 1) % int32_t(D.vocab_size);
            }
            const uint32_t R = 1u + ndraft;
            NcSeqInput     q;
            q.slot       = s;
            q.tokens     = std::span<const int32_t>(vin.data(), R);
            q.verify     = R > 1u;
            q.all_logits = true;
            NcForwardRequest req;
            req.seqs        = std::span<const NcSeqInput>(&q, 1u);
            req.greedy_only = true;
            NcForwardResult      res;
            std::vector<int32_t> g(R, 0);
            ST(graph->forward(req, &res));
            ST(graph->greedy(g));
            uint32_t a = 1;
            while (a < R && vin[a] == g[a - 1u]) ++a;
            if (q.verify) ST(graph->accept(s, base + a, a));
            CHECK(pool.seq_len(s) == base + a, "tp=%u %s %s: committed length %u != %u", tp, kv, mname, pool.seq_len(s),
                  base + a);
            accepted_total += a - 1u;
            for (uint32_t j = 0; j < a && out.size() < N; ++j) out.push_back(g[j]);
            // MTP catch-up on the accepted rows (tokens g_0 .. g_{a-1} paired with verify rows 0 .. a-1) + drafts.
            run_drafts(base, std::span<const int32_t>(g.data(), a));
        }
        out.resize(N);
        CHECK(out == ref, "tp=%u %s %s: speculative tokens differ from plain greedy decoding", tp, kv, mname);
        if (mode == 1) {
            CHECK(accepted_total > 0u, "tp=%u %s oracle drafts: nothing accepted", tp, kv);
        }
        std::printf("  tp=%u %s %s: parity %s, accepted drafts %u\n", tp, kv, mname, out == ref ? "OK" : "FAIL",
                    accepted_total);
        pool.free_slot(s);
    }
}

// Batched (c > 1) parity: slots A and B advance in the SAME forwards with mixed shapes -- A verifies R = 4 oracle
// drafts (corrupted every other step), B alternates plain R = 1 decoding (verify = false) and R = 4 verification of its
// own MTP drafts -- and one multi-sequence mtp_forward (+ chained prev_seq drafts) serves both. Each slot's tokens
// must equal its solo greedy reference bit for bit.
void run_mtp_batched_case(std::vector<Gpu*> gpus, const HostModel& M, const NemoChonkDims& D,
                          const std::vector<int32_t>& pa, const std::vector<int32_t>& pb, bool kv_fp8) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::vector<NemoChonkRankViews> views(tp);
    std::vector<HipDevice*>         devs;
    for (uint32_t r = 0; r < tp; ++r) {
        devs.push_back(gpus[r]->dev.get());
        ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &views[r]));
    }
    NemoChonkGraphOptions o;
    o.tp = tp, o.max_slots = 4, o.max_model_len = 64, o.max_tokens = 32, o.logits_rows = 32, o.page_tokens = 16;
    o.num_kv_pages = 20, o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
    o.kv_fp8               = kv_fp8;
    o.mtp_depth            = 3;
    o.max_spec_seqs        = 2;   // 4 slots share the records of 2 speculating sequences
    std::unique_ptr<NemoChonkGraph> graph;
    ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {}, &graph));
    if (!graph || !graph->mtp_enabled()) {
        CHECK(false, "tp=%u batched: MTP not enabled", tp);
        return;
    }
    NemoChonkStatePool& pool = graph->state_pool();
    const uint32_t      N = 12, K = 3;
    const char*         kv = kv_fp8 ? "kv-fp8" : "kv-bf16";

    struct Run {
        std::vector<int32_t>   prompt, ref, out;
        uint32_t               slot = 0;
        std::array<int32_t, 4> vin{};
        uint32_t               ndraft = 0;
    };
    std::array<Run, 2> run;
    run[0].prompt = pa;
    run[1].prompt = pb;
    auto one_step = [&](uint32_t slot, std::span<const int32_t> toks, std::vector<int32_t>* ids) {
        NcSeqInput q;
        q.slot   = slot;
        q.tokens = toks;
        NcForwardRequest req;
        req.seqs        = std::span<const NcSeqInput>(&q, 1u);
        req.greedy_only = true;
        NcForwardResult res;
        ids->assign(1, 0);
        ST(graph->forward(req, &res));
        ST(graph->greedy(*ids));
    };
    // Solo references.
    for (Run& x : run) {
        uint32_t s = 0;
        ST(pool.acquire_any_slot(&s));
        std::vector<int32_t> id;
        one_step(s, std::span<const int32_t>(x.prompt.data(), x.prompt.size()), &id);
        x.ref.push_back(id[0]);
        while (x.ref.size() < N) {
            one_step(s, std::span<const int32_t>(&x.ref.back(), 1u), &id);
            x.ref.push_back(id[0]);
        }
        pool.free_slot(s);
    }
    std::vector<NcMtpSeq> ms;
    std::vector<std::vector<int32_t>> mt;
    auto mtp_round = [&](std::vector<Run*>& who, std::vector<uint32_t>& pos0, std::vector<int32_t>& hrow) {
        ms.assign(who.size(), NcMtpSeq{});
        for (size_t i = 0; i < who.size(); ++i) {
            ms[i].slot   = who[i]->slot;
            ms[i].pos0   = pos0[i];
            ms[i].tokens = std::span<const int32_t>(mt[i].data(), mt[i].size());
            ms[i].h_row  = hrow[i];
        }
        NcMtpRequest req;
        req.seqs = std::span<const NcMtpSeq>(ms.data(), ms.size());
        std::vector<int32_t> d(who.size(), 0);
        ST(graph->mtp_forward(req, d));
        std::vector<uint32_t> lastp(who.size());
        for (size_t i = 0; i < who.size(); ++i) {
            who[i]->vin[1] = d[i];
            lastp[i]       = pos0[i] + uint32_t(mt[i].size()) - 1u;
        }
        for (uint32_t k = 1; k < K; ++k) {
            std::vector<NcMtpSeq> c(who.size());
            for (size_t i = 0; i < who.size(); ++i) {
                c[i].slot     = who[i]->slot;
                c[i].pos0     = ++lastp[i];
                c[i].tokens   = std::span<const int32_t>(&who[i]->vin[k], 1u);
                c[i].h_row    = -1;
                c[i].prev_seq = uint32_t(i);
            }
            req.seqs = std::span<const NcMtpSeq>(c.data(), c.size());
            ST(graph->mtp_forward(req, d));
            for (size_t i = 0; i < who.size(); ++i) who[i]->vin[k + 1u] = d[i];
        }
        for (Run* x : who) x->ndraft = K;
    };
    // Prefill each slot, immediately followed by its MTP prompt catch-up (h rows of its own prefill forward).
    for (Run& x : run) {
        ST(pool.acquire_any_slot(&x.slot));
        std::vector<int32_t> id;
        one_step(x.slot, std::span<const int32_t>(x.prompt.data(), x.prompt.size()), &id);
        x.out.push_back(id[0]);
        std::vector<Run*>     who{&x};
        std::vector<uint32_t> p0{0u};
        std::vector<int32_t>  hr{0};
        mt.assign(1, std::vector<int32_t>(x.prompt.begin() + 1, x.prompt.end()));
        mt[0].push_back(x.out[0]);
        mtp_round(who, p0, hr);
    }
    for (uint32_t step = 0; step < 64u; ++step) {
        std::vector<Run*>       who;
        std::vector<NcSeqInput> in;
        std::vector<uint32_t>   base;
        for (uint32_t i = 0; i < 2u; ++i) {
            Run& x = run[i];
            if (x.out.size() >= N) continue;
            x.vin[0] = x.out.back();
            uint32_t R = 1u + x.ndraft;
            if (i == 0u) {   // oracle drafts, corrupted on odd steps
                for (uint32_t k = 1; k <= K; ++k) {
                    const size_t ix = x.out.size() - 1u + k;
                    x.vin[k]        = ix < x.ref.size() ? x.ref[ix] : 0;
                }
                if (step & 1u) x.vin[2] = (x.vin[2] + 1) % int32_t(D.vocab_size);
            } else if ((step & 1u) == 0u) {
                R = 1u;   // B: plain one-token decode on even steps
            }
            NcSeqInput q;
            q.slot       = x.slot;
            q.tokens     = std::span<const int32_t>(x.vin.data(), R);
            q.verify     = R > 1u;
            q.all_logits = true;
            in.push_back(q);
            who.push_back(&x);
            base.push_back(pool.seq_len(x.slot));
        }
        if (in.empty()) break;
        NcForwardRequest req;
        req.seqs        = std::span<const NcSeqInput>(in.data(), in.size());
        req.greedy_only = true;
        NcForwardResult      res;
        uint32_t             rows = 0;
        for (const NcSeqInput& q : in) rows += uint32_t(q.tokens.size());
        std::vector<int32_t> g(rows, 0);
        ST(graph->forward(req, &res));
        ST(graph->greedy(g));
        std::vector<uint32_t> p0;
        std::vector<int32_t>  hr;
        mt.clear();
        uint32_t row = 0;
        for (size_t i = 0; i < who.size(); ++i) {
            Run&           x = *who[i];
            const uint32_t R = uint32_t(in[i].tokens.size());
            uint32_t       a = 1;
            while (a < R && x.vin[a] == g[row + a - 1u]) ++a;
            if (in[i].verify) ST(graph->accept(x.slot, base[i] + a, a));
            for (uint32_t j = 0; j < a; ++j) x.out.push_back(g[row + j]);
            mt.emplace_back(g.begin() + row, g.begin() + row + a);
            p0.push_back(base[i]);
            hr.push_back(int32_t(row));
            row += R;
        }
        mtp_round(who, p0, hr);
    }
    for (uint32_t i = 0; i < 2u; ++i) {
        Run& x = run[i];
        x.out.resize(std::min<size_t>(x.out.size(), N));
        CHECK(x.out == x.ref, "tp=%u %s batched slot %u: speculative tokens differ from its solo greedy decoding", tp,
              kv, i);
        pool.free_slot(x.slot);
    }
    std::printf("  tp=%u %s batched (R=4 oracle + R=1/R=4 mtp, shared MTP calls): parity %s\n", tp, kv,
                run[0].out == run[0].ref && run[1].out == run[1].ref ? "OK" : "FAIL");
}

void test_mtp(Gpu& g0, Gpu* g1) {
    const NemoChonkDims D0 = tiny_dims();
    HostModel           M  = make_tiny(D0, 42);
    add_tiny_mtp(M, D0, 77);
    Rng                  rng(91);
    std::vector<int32_t> prompt(20);
    for (int32_t& t : prompt) t = int32_t(3u + rng.next() % (D0.vocab_size - 3u));
    std::vector<int32_t> prompt_b(13);
    for (int32_t& t : prompt_b) t = int32_t(3u + rng.next() % (D0.vocab_size - 3u));
    for (bool fp8 : {false, true}) {
        run_mtp_case({&g0}, M, D0, prompt, fp8);
        g0.keep.clear();
        run_mtp_batched_case({&g0}, M, D0, prompt, prompt_b, fp8);
        g0.keep.clear();
        if (g1 != nullptr && D0.validate(2).ok()) {
            run_mtp_case({&g0, g1}, M, D0, prompt, fp8);
            g0.keep.clear();
            g1->keep.clear();
            run_mtp_batched_case({&g0, g1}, M, D0, prompt, prompt_b, fp8);
            g0.keep.clear();
            g1->keep.clear();
        }
    }
}

// ---- Phase 2 Wave 4 suites (each .inc documents its own wiring) ----
#include "test_nc_w4_mtp_chain.inc"   // needs NemoChonkGraph::mtp_forward_chain + the tiny-model helpers above
#include "test_nc_w4_gdp_mqa.inc"     // closes / reopens this anonymous namespace around its own includes
#include "test_nc_w4_fp8_moe.inc"     // right before the closing `} // namespace`

// ---- Phase 2 Wave 5 suites ----
#include "test_nc_w5_gdp_wy.inc"      // closes / reopens anonymous namespace around its own includes
#include "test_nc_w5_moe_dsa.inc"     // inside anonymous namespace
#include "test_nc_w5_headscreen.inc"  // inside anonymous namespace

// ---- Phase 2 Wave 6 suites (inside anonymous namespace) ----
#include "test_nc_w6_prefix_cache.inc" // closes / reopens anonymous namespace around its own includes
#include "test_nc_dsa_cutoff.inc"      // inside anonymous namespace

} // namespace

#include "test_nc_w4_gemv_p2p.inc"     // FILE scope: includes its headers, then reopens the anonymous namespace
#include "test_nc_w9_fusion.inc"       // FILE scope: Wave 9 P2P mixmoe + MTP + sparse FFN oracle tests
#include "test_nc_w5_trunk_fp8.inc"    // FILE scope: includes nemochonk_trunk_wmma.hpp, then reopens anonymous namespace
#include "test_nc_w6_headscreen_4b.inc" // FILE scope: includes nemochonk_head_screen_4b.hpp, then reopens anonymous namespace
#include "test_nc_w6_prefill_wmma.inc"  // FILE scope: includes nemochonk_trunk_w6_wmma.hpp, then reopens anonymous namespace
#include "test_nc_w6_research.inc"      // FILE scope: Sparse-W2, Early-Reject lm_head, Short-Chat snapshot guard
#include "test_nc_w10_prefill.inc"     // FILE scope: Wave 10 prefill roofline surge oracle tests
#include "test_nc_c2r1_dsa_concat.inc" // FILE scope: C2R1 concatenated FP8 DSA projection oracle

int main() {
    Gpu    g0;
    Status st = HipDevice::create(0, 256ull << 20, &g0.dev);
    if (!st.ok() || !g0.dev) {
        std::printf("SKIP: no GPU device available (%s)\n", st.message.c_str());
        return 0;
    }
    std::printf("test_nemochonk_kernels_gpu: device '%s' (%s)\n", g0.dev->caps().name.c_str(),
                g0.dev->caps().gcn_arch_name.c_str());

    Gpu  g1;
    Gpu* g1p = nullptr;
    if (HipDevice::create(1, 256ull << 20, &g1.dev).ok() && g1.dev) g1p = &g1;
    (void)g0.dev->set_current();

    struct Case {
        const char*           name;
        std::function<void()> fn;
    };
    const Case cases[] = {
        {"wide_residual", [&] { test_wide_residual(g0); }},
        {"norms", [&] { test_norms(g0); }},
        {"gdp", [&] { test_gdp(g0); }},
        {"gdp_pack_split", [&] { test_gdp_pack_split(g0); }},
        {"clamped_relu2", [&] { test_clamped_relu2(g0); }},
        {"mxfp4", [&] { test_mxfp4(g0); }},
        {"mxfp4_grouped", [&] { test_mxfp4_grouped(g0); }},
        {"mxfp4_grouped_fp8", [&] { test_nc_w4_fp8_moe(g0); }},
        {"linear", [&] { test_linear(g0); }},
        {"router", [&] { test_router(g0); }},
        {"dsa", [&] { test_dsa(g0); }},
        {"dsa_fp8", [&] { test_dsa_fp8(g0); }},
        {"fusions", [&] { test_fusions(g0); }},
        {"graph", [&] { test_graph(g0, g1p); }},
        {"mtp", [&] { test_mtp(g0, g1p); }},
        {"nc_w4_mtp_chain", [&] { test_nc_w4_mtp_chain(g0, g1p); }},
        {"w4_gdp_prefill_wmma", [&] { nc_w4::test_gdp_prefill_wmma(g0); }},
        {"w4_mqa_prefill_wmma", [&] { nc_w4::test_mqa_prefill_wmma(g0); }},
        {"nc_w4_gemv_p2p", [&] { test_nc_w4_gemv_p2p(g0, g1p); }},
        {"w5_gdp_wy", [&] { nc_w5::test_nc_w5_gdp_wy(g0); }},
        {"nc_w5_moe_dsa", [&] { test_nc_w5_moe_dsa(g0); }},
        {"nc_w5_headscreen", [&] { test_nc_w5_headscreen(g0); }},
        {"nc_w5_trunk_fp8", [&] { test_nc_w5_trunk_fp8(g0); }},
        {"nc_w6_prefix_cache", [&] { test_nc_w6_prefix_cache(g0, g1p); }},
        {"nc_w6_headscreen_4b", [&] { test_nc_w6_headscreen_4b(g0); }},
        {"nc_w6_prefill_wmma", [&] { test_nc_w6_prefill_wmma(g0); }},
        {"nc_dsa_cutoff", [&] { test_nc_dsa_cutoff(g0); }},
        {"nc_w6_research", [&] { test_nc_w6_research(g0, g1p); }},
        {"nc_w9_fusion", [&] { test_nc_w9_fusion(g0, g1p); }},
        {"nc_w10_prefill", [&] { test_nc_w10_prefill(g0); }},
        {"nc_c2r1_dsa_concat", [&] { test_nc_c2r1_dsa_concat(g0); }},
    };
    for (const Case& c : cases) {
        (void)g0.dev->set_current();
        const int before = g_fail;
        c.fn();
        (void)g0.st().synchronize();
        g0.keep.clear();
        if (g1p) g1.keep.clear();
        std::printf("[%s] %s\n", g_fail == before ? "PASS" : "FAIL", c.name);
    }
    if (g_fail != 0) {
        std::printf("test_nemochonk_kernels_gpu: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_kernels_gpu: ALL PASS\n");
    return 0;
}
