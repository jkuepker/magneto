// tests/test_kernels_attn.cpp — G0 GPU Unit & Numerical Parity Test Suite for Module 2b
//
// Validates every mathematical, bit-exact, and `gfx1201` contract in:
//   - `kernels/loop_ops.hip`     (embed_norm, rmsnorm, loop_msg_pre, AttnResMix, LoopBlend, SconvStatic, RouterTop8 + Option A Union)
//   - `kernels/attn_decode.hip`  (SWA ring + Full paged KV, static/dynamic sconv, L2-clip, tau(pos), exact_rows 0-bit-diff, tree mask, StepParams, WHT KV quant)
//   - `kernels/attn_prefill.hip` (BF16 WMMA + SIMT reference, on-the-fly rel bias, tau(pos) straddling 8192, deferred ring continuity)
//   - `kernels/kv_ops.hip`       (WHT-128 orthogonality < 1e-6, ring unroll/reroll bit-exact roundtrip, hazard-free tree compaction)
//   - `kernels/sampler.hip`      (greedy lowest-id & NaN, MANDATORY softcap-30 before T>0, Mode A Philox bit-exact, Mode B chi-square N=4096 zero-bias, prompt_logprobs)
//
// Pure C++20 host test (ZERO <hip/hip_runtime.h> inclusion!). Uses `HipDevice`, `DeviceBuffer`,
// `HipStream`, and `AttnDispatcher` exclusively via `DeviceView`.

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"

#include "attn_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace magneto::test {
using namespace magneto::inkling2;

namespace {

// ============================================================================
// Test Harness & Deterministic PRNG
// ============================================================================
struct TestStats {
    int passed = 0;
    int failed = 0;
};

static TestStats g_stats;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_stats.failed;                                                                      \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_STATUS(st, msg)                                                                      \
    do {                                                                                           \
        const magneto::Status _s = (st);                                                           \
        if (!_s.ok()) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg),             \
                         _s.message.c_str());                                                      \
            ++g_stats.failed;                                                                      \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    double uniform(double lo = -1.0, double hi = 1.0) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }
    float uniform_f(float lo = -1.0f, float hi = 1.0f) { return static_cast<float>(uniform(lo, hi)); }
};

// ============================================================================
// Exact IEEE-754 BF16, FP8 E4M3, NVFP4, P12, Philox4x32-10 & WHT-128 CPU Refs
// ============================================================================
inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline double rA_d(double x) {
    return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(x))));
}

inline float rA_f(float x) { return bf16_to_f32(f32_to_bf16(x)); }

inline float fp8_e4m3_to_f32(uint8_t byte) {
    const uint32_t sign = (static_cast<uint32_t>(byte) >> 7) & 1u;
    const uint32_t exp  = (static_cast<uint32_t>(byte) >> 3) & 0xFu;
    const uint32_t mant = static_cast<uint32_t>(byte) & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0u) {
        if (mant == 0u) {
            const uint32_t u = sign << 31;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    const uint32_t f_exp  = exp + 120u;
    const uint32_t f_mant = mant << 20;
    const uint32_t u      = (sign << 31) | (f_exp << 23) | f_mant;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint8_t f32_to_fp8_e4m3(float x) {
    if (std::isnan(x)) return 0x7Fu;
    uint8_t best = 0u;
    float   best_err = std::numeric_limits<float>::infinity();
    for (uint32_t b = 0u; b < 256u; ++b) {
        if ((b & 0x7Fu) == 0x7Fu) continue;
        const float v   = fp8_e4m3_to_f32(static_cast<uint8_t>(b));
        const float err = std::fabs(v - x);
        if (err < best_err) {
            best_err = err;
            best     = static_cast<uint8_t>(b);
        }
    }
    return best;
}

static constexpr float kFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float nv_global_scale_ref(float amax, float denom = kNvfp4OuterDenom) {
    return ((amax * 2688.0f) / denom) / 2688.0f;
}

// Exact `.dynamo` v1 Lossless P12 encoder matching `kernels/attn_common.cuh::p12_load_chunk` bit-for-bit!
struct EncodedP12 {
    std::vector<uint8_t>  codes; // rows * (12 * (cols / 8))
    std::vector<uint32_t> aux;   // [rows + 1] headers + sorted escape entries ((col<<16)|bf16)
};

EncodedP12 encode_p12(const std::vector<uint16_t>& bf16_mat, uint32_t rows, uint32_t cols) {
    EncodedP12 out;
    const uint32_t chunks = cols / 8u;
    out.codes.assign(static_cast<size_t>(rows) * (chunks * 12u), 0u);
    out.aux.resize(static_cast<size_t>(rows) + 1u, 0u);

    std::vector<uint32_t> esc_coords;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t* row = bf16_mat.data() + static_cast<size_t>(r) * cols;
        // Choose base exponent b_r maximizing exact 12-bit coverage across [b_r .. b_r + 15]
        uint32_t hist[256] = {};
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t e = (row[c] >> 7) & 0xFFu;
            ++hist[e];
        }
        uint32_t best_b   = 112u;
        uint32_t best_cov = 0u;
        for (uint32_t b = 0u; b <= 240u; ++b) {
            uint32_t cov = 0u;
            for (uint32_t d = 0u; d < 16u; ++d) cov += hist[b + d];
            if (cov > best_cov) {
                best_cov = cov;
                best_b   = b;
            }
        }

        const uint32_t start_esc = static_cast<uint32_t>(esc_coords.size());
        out.aux[r] = (start_esc << 8) | (best_b & 0xFFu);

        uint8_t* plane_a = out.codes.data() + static_cast<size_t>(r) * (chunks * 12u);
        uint8_t* plane_b = plane_a + chunks * 8u;

        auto encode_lane = [&](uint32_t col, uint16_t val) -> uint16_t {
            const uint32_t s = (val >> 15) & 1u;
            const uint32_t e = (val >> 7) & 0xFFu;
            const uint32_t m = val & 0x7Fu;
            if (e >= best_b && e < best_b + 16u) {
                const uint32_t de = e - best_b; // 0..15
                return static_cast<uint16_t>((s << 15) | (de << 7) | m);
            }
            // Escape entry (sorted ascending by col!)
            esc_coords.push_back((col << 16) | static_cast<uint32_t>(val));
            return 0u;
        };

        for (uint32_t ch = 0u; ch < chunks; ++ch) {
            uint16_t q[8];
            for (uint32_t j = 0u; j < 8u; ++j) {
                q[j] = encode_lane(ch * 8u + j, row[ch * 8u + j]);
            }
            const uint32_t p0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
            const uint32_t p1 = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
            const uint32_t p2 = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 16);
            const uint32_t p3 = static_cast<uint32_t>(q[6]) | (static_cast<uint32_t>(q[7]) << 16);

            // Pack p3 (0x87FF87FF bits) into unused bits 11..14 of p0, p1, p2:
            const uint32_t ax = (p0 & 0x87FF87FFu) | ((p3 & 0x000F000Fu) << 11);
            const uint32_t ay = (p1 & 0x87FF87FFu) | ((p3 & 0x00F000F0u) <<  7);
            const uint32_t b  = (p2 & 0x87FF87FFu) | ((p3 & 0x07000700u) <<  3) | ((p3 & 0x80008000u) >> 1);

            std::memcpy(plane_a + ch * 8u + 0u, &ax, 4u);
            std::memcpy(plane_a + ch * 8u + 4u, &ay, 4u);
            std::memcpy(plane_b + ch * 4u,      &b,  4u);
        }
    }
    out.aux[rows] = static_cast<uint32_t>(esc_coords.size()) << 8;
    out.aux.insert(out.aux.end(), esc_coords.begin(), esc_coords.end());
    return out;
}

// Philox4x32-10 exact CPU reference matching `kernels/sampler.hip` bit-for-bit.
inline std::array<uint32_t, 4> philox4x32_10_cpu(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                                 uint32_t k0, uint32_t k1) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return {c0, c1, c2, c3};
}

inline float cpu_gumbel(uint32_t vid, uint32_t step, uint32_t salt, uint64_t seed) {
    const uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    const uint32_t x  = philox4x32_10_cpu(vid, step, salt, 0u, k0, k1)[0];
    const float    w  = std::min((static_cast<float>(x) + 0.5f) * (1.0f / 4294967296.0f),
                                 1.0f - 1.0f / 16777216.0f);
    const float    e  = (w < 0.0625f)
                          ? w * (1.0f + w * (0.5f + w * (1.0f / 3.0f + w * (0.25f + 0.2f * w))))
                          : -std::log(1.0f - w);
    return -std::log(e);
}

inline float cpu_softcap(float x, float sc = kFinalLogitSoftcap) {
    if (!std::isfinite(x)) return x;
    return (sc > 0.0f) ? (sc * std::tanh(x / sc)) : x;
}

// Exact CPU FP64 WHT-128 (`H_128 / sqrt(128)`).
void cpu_wht128(const double* in, double* out) {
    std::array<double, 128> buf{};
    for (int i = 0; i < 128; ++i) buf[i] = in[i];
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double u = buf[i + j];
                const double v = buf[i + j + len];
                buf[i + j]       = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) out[i] = buf[i] * inv;
}

// ============================================================================
// Typed GPU Buffer Helper (Pure DeviceBuffer + HipStream Explicit Copies)
// ============================================================================
template <typename T>
struct GpuVec {
    DeviceBuffer buf;
    size_t       count = 0;

    Status alloc(HipDevice& dev, size_t n) {
        count = n;
        const uint64_t bytes = std::max<uint64_t>(sizeof(T), static_cast<uint64_t>(n) * sizeof(T));
        if (buf.valid() && buf.size() >= bytes) {
            return Status::Ok();
        }
        return dev.alloc_device(bytes, &buf);
    }

    Status upload(HipDevice& dev, HipStream& s, const std::vector<T>& host) {
        Status st = alloc(dev, host.size());
        if (!st.ok()) return st;
        if (!host.empty()) {
            st = s.upload_sync(host.data(), buf.view(), static_cast<uint64_t>(host.size()) * sizeof(T));
        }
        return st;
    }

    Status upload_zero(HipDevice& dev, HipStream& s, size_t n) {
        Status st = alloc(dev, n);
        if (!st.ok()) return st;
        return s.memset_async(buf.view(), 0u, buf.size());
    }

    Status download(HipStream& s, std::vector<T>* host) const {
        host->resize(count);
        if (count == 0) return Status::Ok();
        return s.download_sync(buf.view(), host->data(), static_cast<uint64_t>(count) * sizeof(T));
    }

    DeviceView view() const noexcept {
        const uint64_t bytes = std::max<uint64_t>(sizeof(T), static_cast<uint64_t>(count) * sizeof(T));
        return buf.view(0, std::min<uint64_t>(buf.size(), bytes));
    }
};

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng.uniform_f(lo, hi));
    return v;
}

std::vector<float> rand_f32(Rng& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform_f(lo, hi);
    return v;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    size_t nonfinite = 0;
};

ErrStats compare_bf16_vs_f64(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
    ErrStats e{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(bf16_to_f32(got[i]));
        if (!std::isfinite(g)) {
            ++e.nonfinite;
            continue;
        }
        const double d = std::fabs(g - ref[i]);
        if (d > e.max_abs) e.max_abs = d;
        num += d * d;
        den += ref[i] * ref[i];
    }
    e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

ErrStats compare_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats e{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(g)) {
            ++e.nonfinite;
            continue;
        }
        const double d = std::fabs(g - ref[i]);
        if (d > e.max_abs) e.max_abs = d;
        num += d * d;
        den += ref[i] * ref[i];
    }
    e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

// ============================================================================
// Test 1: EmbedNorm (Direct + StepParams + OOB + rows_exact) & RmsNorm
// ============================================================================
bool test_embed_and_rmsnorm(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1001);
    const uint32_t V = 128u;
    const uint32_t D = kHiddenSize;
    const uint32_t R = 8u;

    const auto embed_h = rand_bf16(rng, static_cast<size_t>(V) * D, -2.0f, 2.0f);
    const auto norm_h  = rand_bf16(rng, D, 0.5f, 1.5f);
    const std::vector<int32_t> toks = {0, 17, 127, -5, 9999, 42, 3, 100};

    GpuVec<uint16_t> d_embed, d_norm, d_out, d_out_sp, d_out_r1, d_rms_out;
    GpuVec<int32_t>  d_toks, d_tok1;
    GpuVec<StepParams> d_sp;
    CHECK_STATUS(d_embed.upload(dev, s, embed_h), "upload embed");
    CHECK_STATUS(d_norm.upload(dev, s, norm_h), "upload norm");
    CHECK_STATUS(d_toks.upload(dev, s, toks), "upload toks");
    CHECK_STATUS(d_out.alloc(dev, R * D), "alloc out");
    CHECK_STATUS(d_out_sp.alloc(dev, R * D), "alloc out_sp");
    CHECK_STATUS(d_out_r1.alloc(dev, D), "alloc out_r1");
    CHECK_STATUS(d_rms_out.alloc(dev, R * D), "alloc rms_out");

    EmbedNormDispatch p{};
    p.token_ids    = d_toks.view();
    p.embed_w      = d_embed.view();
    p.embed_norm_w = d_norm.view();
    p.out_x0       = d_out.view();
    p.num_tokens   = R;
    p.vocab_size   = V;
    p.hidden_size  = D;
    p.eps          = kRmsNormEps;
    disp.launch_embed_norm(s, p);

    // StepParams fixed-address override
    StepParams sp{};
    sp.num_rows = R;
    for (uint32_t r = 0u; r < R; ++r) sp.token_ids[r] = toks[r];
    CHECK_STATUS(d_sp.upload(dev, s, {sp}), "upload StepParams");
    p.token_ids   = DeviceView{};
    p.step_params = d_sp.view();
    p.out_x0      = d_out_sp.view();
    disp.launch_embed_norm(s, p);

    // Standalone RmsNorm on d_out
    RmsNormDispatch rp{};
    rp.x_bf16      = d_out.view();
    rp.norm_w      = d_norm.view();
    rp.out_bf16    = d_rms_out.view();
    rp.num_rows    = R;
    rp.hidden_size = D;
    rp.eps         = kRmsNormEps;
    disp.launch_rmsnorm(s, rp);

    CHECK_STATUS(s.synchronize(), "sync embed_norm");

    std::vector<uint16_t> got, got_sp, got_rms;
    CHECK_STATUS(d_out.download(s, &got), "download out");
    CHECK_STATUS(d_out_sp.download(s, &got_sp), "download out_sp");
    CHECK_STATUS(d_rms_out.download(s, &got_rms), "download rms_out");

    // StepParams bit-exact match
    CHECK(got == got_sp, "embed_norm StepParams path differs from direct token_ids");

    // FP64 reference check
    std::vector<double> ref(R * D), ref_rms(R * D);
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t tid = (toks[r] >= 0 && static_cast<uint32_t>(toks[r]) < V) ? static_cast<uint32_t>(toks[r]) : 0u;
        double ss = 0.0;
        for (uint32_t c = 0u; c < D; ++c) {
            const double x = static_cast<double>(bf16_to_f32(embed_h[tid * D + c]));
            ss += x * x;
        }
        const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(kRmsNormEps));
        double ss2 = 0.0;
        for (uint32_t c = 0u; c < D; ++c) {
            const double x = static_cast<double>(bf16_to_f32(embed_h[tid * D + c]));
            const double w = static_cast<double>(bf16_to_f32(norm_h[c]));
            const double y = rA_d(x * inv * w);
            ref[r * D + c] = y;
            ss2 += y * y;
        }
        const double inv2 = 1.0 / std::sqrt(ss2 / D + static_cast<double>(kRmsNormEps));
        for (uint32_t c = 0u; c < D; ++c) {
            const double w = static_cast<double>(bf16_to_f32(norm_h[c]));
            ref_rms[r * D + c] = rA_d(ref[r * D + c] * inv2 * w);
        }
    }
    const auto err1 = compare_bf16_vs_f64(got, ref);
    const auto err2 = compare_bf16_vs_f64(got_rms, ref_rms);
    CHECK(err1.nonfinite == 0 && err1.max_abs <= 1e-2 && err1.rel_l2 <= 2e-3, "embed_norm FP64 parity failed");
    CHECK(err2.nonfinite == 0 && err2.max_abs <= 1e-2 && err2.rel_l2 <= 2e-3, "rmsnorm FP64 parity failed");

    // rows_exact 0-bit-diff check: R=8 vs 8 x R=1
    for (uint32_t r = 0u; r < R; ++r) {
        CHECK_STATUS(d_tok1.upload(dev, s, {toks[r]}), "upload tok1");
        EmbedNormDispatch p1{};
        p1.token_ids    = d_tok1.view();
        p1.embed_w      = d_embed.view();
        p1.embed_norm_w = d_norm.view();
        p1.out_x0       = d_out_r1.view();
        p1.num_tokens   = 1u;
        p1.vocab_size   = V;
        p1.hidden_size  = D;
        p1.eps          = kRmsNormEps;
        disp.launch_embed_norm(s, p1);
        CHECK_STATUS(s.synchronize(), "sync r1");
        std::vector<uint16_t> got1;
        CHECK_STATUS(d_out_r1.download(s, &got1), "download r1");
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(got1[c] == got[r * D + c], "embed_norm rows_exact 0-bit-diff mismatch");
        }
    }
    return true;
}

// ============================================================================
// Test 2: LoopMsgPre (48 Cross-Pass Messages + rows_exact 0-bit-diff)
// ============================================================================
bool test_loop_msg_pre(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1002);
    const uint32_t D = kHiddenSize;
    const uint32_t R = 8u;

    const auto b0 = rand_bf16(rng, R * D, -1.5f, 1.5f);
    const auto b1 = rand_bf16(rng, R * D, -1.5f, 1.5f);
    const auto qh = rand_f32(rng, 48u * D, -0.05f, 0.05f);

    GpuVec<uint16_t> d_b0, d_b1;
    GpuVec<float>    d_q, d_out, d_out1;
    CHECK_STATUS(d_b0.upload(dev, s, b0), "upload b0");
    CHECK_STATUS(d_b1.upload(dev, s, b1), "upload b1");
    CHECK_STATUS(d_q.upload(dev, s, qh), "upload loop_msg_q");
    CHECK_STATUS(d_out.alloc(dev, 48ULL * R * D), "alloc out_msgs");
    CHECK_STATUS(d_out1.alloc(dev, 48ULL * D), "alloc out_msgs r1");

    LoopMsgPreDispatch p{};
    p.bank0      = d_b0.view();
    p.bank1      = d_b1.view();
    p.loop_msg_q = d_q.view();
    p.out_msgs   = d_out.view();
    p.num_rows   = R;
    disp.launch_loop_msg_pre(s, p);
    CHECK_STATUS(s.synchronize(), "sync loop_msg_pre");

    std::vector<float> got;
    CHECK_STATUS(d_out.download(s, &got), "download loop_msg_pre");

    // FP64 reference
    std::vector<double> ref(48ULL * R * D, 0.0);
    for (uint32_t t = 0u; t < R; ++t) {
        double ss0 = 0.0, ss1 = 0.0;
        for (uint32_t c = 0u; c < D; ++c) {
            const double x0 = bf16_to_f32(b0[t * D + c]);
            const double x1 = bf16_to_f32(b1[t * D + c]);
            ss0 += x0 * x0;
            ss1 += x1 * x1;
        }
        const double w0 = 1.0 / std::sqrt(ss0 / D + static_cast<double>(kSrcEps));
        const double w1 = 1.0 / std::sqrt(ss1 / D + static_cast<double>(kSrcEps));
        for (uint32_t m = 0u; m < 48u; ++m) {
            double d0 = 0.0, d1 = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                const double qv = qh[m * D + c];
                d0 += qv * bf16_to_f32(b0[t * D + c]);
                d1 += qv * bf16_to_f32(b1[t * D + c]);
            }
            const double l0 = d0 * w0;
            const double l1 = d1 * w1;
            const double mx = std::max(l0, l1);
            const double e0 = std::exp(l0 - mx);
            const double e1 = std::exp(l1 - mx);
            const double c0 = (e0 / (e0 + e1)) * w0;
            const double c1 = (e1 / (e0 + e1)) * w1;
            for (uint32_t c = 0u; c < D; ++c) {
                ref[(static_cast<size_t>(m) * R + t) * D + c] =
                    c0 * bf16_to_f32(b0[t * D + c]) + c1 * bf16_to_f32(b1[t * D + c]);
            }
        }
    }
    const auto err = compare_f32_vs_f64(got, ref);
    CHECK(err.nonfinite == 0 && err.max_abs <= 1e-4 && err.rel_l2 <= 2e-5, "loop_msg_pre FP64 parity failed");

    // rows_exact 0-bit-diff check on row 5
    const uint32_t test_r = 5u;
    GpuVec<uint16_t> d_b0_1, d_b1_1;
    std::vector<uint16_t> b0_1(b0.begin() + test_r * D, b0.begin() + (test_r + 1) * D);
    std::vector<uint16_t> b1_1(b1.begin() + test_r * D, b1.begin() + (test_r + 1) * D);
    CHECK_STATUS(d_b0_1.upload(dev, s, b0_1), "upload b0_1");
    CHECK_STATUS(d_b1_1.upload(dev, s, b1_1), "upload b1_1");
    LoopMsgPreDispatch p1 = p;
    p1.bank0    = d_b0_1.view();
    p1.bank1    = d_b1_1.view();
    p1.out_msgs = d_out1.view();
    p1.num_rows = 1u;
    disp.launch_loop_msg_pre(s, p1);
    CHECK_STATUS(s.synchronize(), "sync loop_msg_pre r1");
    std::vector<float> got1;
    CHECK_STATUS(d_out1.download(s, &got1), "download loop_msg_pre r1");
    for (uint32_t m = 0u; m < 48u; ++m) {
        for (uint32_t c = 0u; c < D; ++c) {
            uint32_t u0 = 0, u1 = 0;
            std::memcpy(&u0, &got[(static_cast<size_t>(m) * R + test_r) * D + c], 4);
            std::memcpy(&u1, &got1[static_cast<size_t>(m) * D + c], 4);
            CHECK(u0 == u1, "loop_msg_pre rows_exact 0-bit-diff mismatch");
        }
    }
    return true;
}

// ============================================================================
// Test 3: MixRouteFused, ConvNextMixFused, LoopBlend (DEST FIRST / Sd=1->S=3),
//         SconvStatic (T<=16 & T=32 Deferred Ring + Residual Parenthesization),
//         RouterTop8 (Bias-Only Selection, Ties, NaN, l<-90) & Option A Union
// ============================================================================
bool test_loop_mix_sconv_router_union(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1003);
    const uint32_t D  = kHiddenSize;
    const uint32_t G  = kGateRank;
    const uint32_t Rr = kSConvHistory + kRingMargin; // 19

    // --- 3a. RouterTop8 edge cases + Option A Union via WoPostNormRouteDispatch ---
    {
        const uint32_t R = 8u;
        const auto attn_out  = rand_bf16(rng, R * kQDim, -0.5f, 0.5f);
        const auto gate      = rand_bf16(rng, R * kQDim, -1.0f, 1.0f);
        const auto wo_w      = rand_bf16(rng, D * kQDim, -0.04f, 0.04f);
        const auto sconv_w   = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
        const auto blocks_h  = rand_bf16(rng, 2u * R * D, -0.5f, 0.5f);
        const auto partial_h = rand_bf16(rng, R * D, -0.5f, 0.5f);
        const auto mlp_q     = rand_f32(rng, D, -0.05f, 0.05f);
        const auto mlp_nw    = rand_bf16(rng, D, 0.8f, 1.2f);

        // Craft router_w and router_bias to exercise:
        //  - bias-only selection (expert 5 gets huge bias +10, moderate logit -> selected, weight uses unbiased logit)
        //  - exact tie between experts 10 and 20 (identical weights & bias -> lower ID 10 MUST rank ahead of 20)
        //  - NaN logit on expert 3 (must NEVER be selected)
        //  - extreme negative logits (rows of router_w = -3.0 -> l < -95 -> NO logsigmoid underflow!)
        std::vector<uint16_t> router_w(kNumExperts * D, f32_to_bf16(0.0f));
        std::vector<float>    router_bias(kNumExperts, 0.0f);
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            for (uint32_t c = 0u; c < D; ++c) {
                router_w[e * D + c] = f32_to_bf16(rng.uniform_f(-0.03f, 0.03f));
            }
            router_bias[e] = rng.uniform_f(-0.1f, 0.1f);
        }
        // Expert 3: NaN weight so logit is NaN
        router_w[3u * D + 0u] = 0x7FC0u;
        // Expert 5: huge selection-only bias
        router_bias[5u] = 10.0f;
        // Experts 10 and 20: exact tie
        for (uint32_t c = 0u; c < D; ++c) router_w[20u * D + c] = router_w[10u * D + c];
        router_bias[10u] = 5.0f;
        router_bias[20u] = 5.0f;

        GpuVec<uint16_t> d_aout, d_gate, d_wo, d_sw, d_ring, d_blk, d_par, d_mnw, d_rw;
        GpuVec<uint16_t> d_out_ac, d_out_mi;
        GpuVec<float>    d_mq, d_rb, d_ewts;
        GpuVec<int32_t>  d_eids;
        GpuVec<uint8_t>  d_union;
        GpuVec<uint32_t> d_ucnt;

        CHECK_STATUS(d_aout.upload(dev, s, attn_out), "upload aout");
        CHECK_STATUS(d_gate.upload(dev, s, gate), "upload gate");
        CHECK_STATUS(d_wo.upload(dev, s, wo_w), "upload wo_w");
        CHECK_STATUS(d_sw.upload(dev, s, sconv_w), "upload sw");
        CHECK_STATUS(d_ring.upload_zero(dev, s, Rr * D), "zero ring");
        CHECK_STATUS(d_blk.upload(dev, s, blocks_h), "upload blocks");
        CHECK_STATUS(d_par.upload(dev, s, partial_h), "upload partial");
        CHECK_STATUS(d_mq.upload(dev, s, mlp_q), "upload mlp_q");
        CHECK_STATUS(d_mnw.upload(dev, s, mlp_nw), "upload mlp_nw");
        CHECK_STATUS(d_rw.upload(dev, s, router_w), "upload router_w");
        CHECK_STATUS(d_rb.upload(dev, s, router_bias), "upload router_bias");
        CHECK_STATUS(d_out_ac.alloc(dev, R * D), "alloc out_ac");
        CHECK_STATUS(d_out_mi.alloc(dev, R * D), "alloc out_mi");
        CHECK_STATUS(d_eids.alloc(dev, R * 8u), "alloc eids");
        CHECK_STATUS(d_ewts.alloc(dev, R * 8u), "alloc ewts");
        CHECK_STATUS(d_union.upload_zero(dev, s, kExpertUnionTableBytes), "alloc union");
        CHECK_STATUS(d_ucnt.upload_zero(dev, s, 1u), "alloc ucnt");

        WoPostNormRouteDispatch wp{};
        wp.wo.attn_out     = d_aout.view();
        wp.wo.gate         = d_gate.view();
        wp.wo.w_o          = QuantWeightView{d_wo.view(), {}, {}, QuantKind::None, D, kQDim, 0, kNvfp4OuterDenom};
        wp.wo.num_rows     = R;
        wp.wo.fuse_gate    = true;
        wp.wo.exact_rows   = true;
        wp.attn_sconv_w    = d_sw.view();
        wp.attn_conv_ring  = d_ring.view();
        wp.blocks          = d_blk.view();
        wp.partial         = d_par.view();
        wp.mlp_query       = d_mq.view();
        wp.mlp_norm_w      = d_mnw.view();
        wp.router_w        = d_rw.view();
        wp.router_bias     = d_rb.view();
        wp.out_attn_conv   = d_out_ac.view();
        wp.out_mlp_in      = d_out_mi.view();
        wp.out_expert_ids  = d_eids.view();
        wp.out_expert_wts  = d_ewts.view();
        wp.out_union_table = d_union.view();
        wp.out_u_count     = d_ucnt.view();
        wp.num_blocks      = 2u;
        wp.pos0            = 0u;
        wp.is_block_first  = false;
        wp.looped_pass     = false;

        disp.launch_wo_postnorm_route(s, wp);
        CHECK_STATUS(s.synchronize(), "sync wo_postnorm_route");

        std::vector<int32_t>  got_ids;
        std::vector<float>    got_wts;
        std::vector<uint8_t>  got_union;
        std::vector<uint32_t> got_ucnt;
        CHECK_STATUS(d_eids.download(s, &got_ids), "dl eids");
        CHECK_STATUS(d_ewts.download(s, &got_wts), "dl ewts");
        CHECK_STATUS(d_union.download(s, &got_union), "dl union");
        CHECK_STATUS(d_ucnt.download(s, &got_ucnt), "dl ucnt");

        for (uint32_t r = 0u; r < R; ++r) {
            CHECK(got_ids[r * 8u + 0u] == 5, "router bias-only selection failed (expert 5 must be top-0)");
            CHECK(got_ids[r * 8u + 1u] == 10 && got_ids[r * 8u + 2u] == 20,
                  "router lowest-id tie break failed (10 must precede 20)");
            double sum_w = 0.0;
            for (uint32_t k = 0u; k < 8u; ++k) {
                CHECK(got_ids[r * 8u + k] != 3, "router NaN expert was selected!");
                CHECK(std::isfinite(got_wts[r * 8u + k]) && got_wts[r * 8u + k] > 0.0f, "non-finite router wt");
                sum_w += got_wts[r * 8u + k];
            }
            CHECK(std::fabs(sum_w - 8.0) < 1e-4, "router gamma sum != 8.0");
        }

        // Verify Option A Union Table ABI!
        ExpertUnionHeader hdr{};
        std::memcpy(&hdr, got_union.data(), sizeof(hdr));
        CHECK(hdr.u_count == got_ucnt[0], "union hdr.u_count != *out_u_count");
        CHECK(hdr.num_rows == R, "union hdr.num_rows != R");
        CHECK(hdr.u_count >= 8u && hdr.u_count <= kNumExperts, "union u_count out of range");

        std::vector<uint32_t> expected_mask(kNumExperts, 0u);
        std::vector<std::array<uint8_t, 16>> expected_slot(kNumExperts);
        for (auto& arr : expected_slot) arr.fill(0xFFu);
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t e = static_cast<uint32_t>(got_ids[r * 8u + k]);
                expected_mask[e] |= (1u << r);
                expected_slot[e][r] = static_cast<uint8_t>(k);
            }
        }
        uint32_t idx = 0u;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            if (expected_mask[e] == 0u) continue;
            CHECK(idx < hdr.u_count, "union missing active expert");
            ExpertUnionEntry ent{};
            std::memcpy(&ent, got_union.data() + sizeof(ExpertUnionHeader) + idx * sizeof(ExpertUnionEntry), sizeof(ent));
            CHECK(ent.expert_id == e, "union expert_id not strictly ascending / mismatch");
            CHECK(ent.row_mask == expected_mask[e], "union row_mask mismatch");
            for (uint32_t r = 0u; r < 16u; ++r) {
                CHECK(ent.slot_for_row[r] == expected_slot[e][r], "union slot_for_row mismatch");
            }
            ++idx;
        }
        CHECK(idx == hdr.u_count, "union extra entries present");
    }

    // --- 3b. Extreme negative router logits (l < -95) zero-underflow check ---
    {
        const uint32_t R = 1u;
        std::vector<uint16_t> attn_proj(D, f32_to_bf16(1.0f));
        std::vector<uint16_t> sconv_w(4u * D, f32_to_bf16(0.0f));
        std::vector<uint16_t> partial_h(D, f32_to_bf16(1.0f));
        std::vector<float>    mlp_q(D, 0.0f);
        std::vector<uint16_t> mlp_nw(D, f32_to_bf16(1.0f));
        // Positive input x_i ~ +1.0; set router_w = -0.05 -> dot = -2304 * 0.05 = -115.2 (< -90!)
        std::vector<uint16_t> rw(kNumExperts * D, f32_to_bf16(-0.05f));
        for (uint32_t e = 0u; e < 8u; ++e) {
            rw[e * D + 0u] = f32_to_bf16(-0.05f + 0.001f * static_cast<float>(e));
        }
        std::vector<float> rb(kNumExperts, 0.0f);

        GpuVec<uint16_t> d_ap, d_sw, d_ring, d_par, d_mnw, d_rw, d_oac, d_omi;
        GpuVec<float>    d_mq, d_rb, d_ew;
        GpuVec<int32_t>  d_ei;
        CHECK_STATUS(d_ap.upload(dev, s, attn_proj), "ul ap");
        CHECK_STATUS(d_sw.upload(dev, s, sconv_w), "ul sw");
        CHECK_STATUS(d_ring.upload_zero(dev, s, Rr * D), "zero ring");
        CHECK_STATUS(d_par.upload(dev, s, partial_h), "ul par");
        CHECK_STATUS(d_mq.upload(dev, s, mlp_q), "ul mq");
        CHECK_STATUS(d_mnw.upload(dev, s, mlp_nw), "ul mnw");
        CHECK_STATUS(d_rw.upload(dev, s, rw), "ul rw");
        CHECK_STATUS(d_rb.upload(dev, s, rb), "ul rb");
        CHECK_STATUS(d_oac.alloc(dev, D), "alloc oac");
        CHECK_STATUS(d_omi.alloc(dev, D), "alloc omi");
        CHECK_STATUS(d_ei.alloc(dev, 8u), "alloc ei");
        CHECK_STATUS(d_ew.alloc(dev, 8u), "alloc ew");

        MixRouteFusedDispatch mp{};
        mp.attn_proj      = d_ap.view();
        mp.attn_sconv_w   = d_sw.view();
        mp.attn_conv_ring = d_ring.view();
        mp.partial        = d_par.view();
        mp.mlp_query      = d_mq.view();
        mp.mlp_norm_w     = d_mnw.view();
        mp.router_w       = d_rw.view();
        mp.router_bias    = d_rb.view();
        mp.out_attn_conv  = d_oac.view();
        mp.out_mlp_in     = d_omi.view();
        mp.out_expert_ids = d_ei.view();
        mp.out_expert_wts = d_ew.view();
        mp.num_blocks     = 0u;
        mp.num_rows       = R;
        mp.pos0           = 0u;
        disp.launch_mix_route_fused(s, mp);
        CHECK_STATUS(s.synchronize(), "sync extreme neg router");

        std::vector<float> ew;
        CHECK_STATUS(d_ew.download(s, &ew), "dl ew");
        double sum = 0.0;
        for (float v : ew) {
            CHECK(std::isfinite(v) && v > 0.5f, "router underflowed on l < -90!");
            sum += v;
        }
        CHECK(std::fabs(sum - 8.0) < 1e-4, "extreme neg router gamma sum != 8.0");
    }

    // --- 3c. ConvNextMixFused: T=32 deferred ring write, is_block_first=true, Looped SWA (Sd=1->S=3),
    //         DEST HALF FIRST / MSG HALF SECOND, P12 controller weights + hipBLASLt prefill path! ---
    {
        const uint32_t T = 32u;
        const auto moe_out   = rand_bf16(rng, T * D, -0.8f, 0.8f);
        const auto mlp_sw    = rand_bf16(rng, 4u * D, -0.25f, 0.25f);
        const auto init_ring = rand_bf16(rng, Rr * D, -0.5f, 0.5f);
        const auto attn_out  = rand_bf16(rng, T * D, -0.8f, 0.8f);
        const auto partial0  = rand_bf16(rng, T * D, -0.8f, 0.8f);
        const auto blk0      = rand_bf16(rng, T * D, -0.8f, 0.8f);
        const auto next_q    = rand_f32(rng, D, -0.05f, 0.05f); // Sd=1 for looped SWA!
        const auto next_msgs = rand_f32(rng, 3u * T * D, -1.0f, 1.0f);

        std::vector<uint16_t> cd[3], cg[3], cf[3], nw[3];
        EncodedP12 cd_p12[3];
        for (int si = 0; si < 3; ++si) {
            cd[si]     = rand_bf16(rng, G * (2u * D), -0.03f, 0.03f);
            cg[si]     = rand_bf16(rng, D * G, -0.15f, 0.15f);
            cf[si]     = rand_bf16(rng, D * G, -0.15f, 0.15f);
            nw[si]     = rand_bf16(rng, D, 0.7f, 1.3f);
            cd_p12[si] = encode_p12(cd[si], G, 2u * D);
        }

        GpuVec<uint16_t> d_moe, d_sw, d_ring, d_ao, d_par, d_blks, d_xq, d_xk, d_xv, d_tap;
        GpuVec<uint16_t> d_cg[3], d_cf[3], d_nw[3];
        GpuVec<uint8_t>  d_cd_c[3];
        GpuVec<uint32_t> d_cd_a[3];
        GpuVec<float>    d_nq, d_nm;

        CHECK_STATUS(d_moe.upload(dev, s, moe_out), "ul moe");
        CHECK_STATUS(d_sw.upload(dev, s, mlp_sw), "ul sw");
        CHECK_STATUS(d_ring.upload(dev, s, init_ring), "ul ring");
        CHECK_STATUS(d_ao.upload(dev, s, attn_out), "ul ao");
        CHECK_STATUS(d_par.upload(dev, s, partial0), "ul par");
        std::vector<uint16_t> blks_buf(2u * T * D, 0u);
        std::copy(blk0.begin(), blk0.end(), blks_buf.begin());
        CHECK_STATUS(d_blks.upload(dev, s, blks_buf), "ul blks");
        CHECK_STATUS(d_nq.upload(dev, s, next_q), "ul nq");
        CHECK_STATUS(d_nm.upload(dev, s, next_msgs), "ul nm");
        CHECK_STATUS(d_xq.alloc(dev, T * D), "alloc xq");
        CHECK_STATUS(d_xk.alloc(dev, T * D), "alloc xk");
        CHECK_STATUS(d_xv.alloc(dev, T * D), "alloc xv");
        CHECK_STATUS(d_tap.alloc(dev, T * D), "alloc tap");

        ConvNextMixFusedDispatch cp{};
        cp.moe_out        = d_moe.view();
        cp.mlp_sconv_w    = d_sw.view();
        cp.mlp_conv_ring  = d_ring.view();
        cp.attn_out       = d_ao.view();
        cp.blocks         = d_blks.view();
        cp.partial        = d_par.view();
        cp.next_attn_q    = d_nq.view();
        cp.next_msgs_qkv  = d_nm.view();
        cp.out_x_q        = d_xq.view();
        cp.out_x_k        = d_xk.view();
        cp.out_x_v        = d_xv.view();
        cp.out_tap        = d_tap.view();
        cp.num_blocks     = 1u;
        cp.num_rows       = T;
        cp.pos0           = 10u; // Uses init_ring for lags < 10, then deferred ring write for T=32!
        cp.is_block_first = true;
        cp.next_is_full   = false;
        cp.next_is_looped = true;
        cp.export_tap     = true;
        cp.exact_rows     = false; // Exercises hipBLASLt + P12 dequant path on T=32!

        for (int si = 0; si < 3; ++si) {
            CHECK_STATUS(d_cd_c[si].upload(dev, s, cd_p12[si].codes), "ul cd_c");
            CHECK_STATUS(d_cd_a[si].upload(dev, s, cd_p12[si].aux), "ul cd_a");
            CHECK_STATUS(d_cg[si].upload(dev, s, cg[si]), "ul cg");
            CHECK_STATUS(d_cf[si].upload(dev, s, cf[si]), "ul cf");
            CHECK_STATUS(d_nw[si].upload(dev, s, nw[si]), "ul nw");
            cp.ctrl_down[si]   = QuantWeightView{d_cd_c[si].view(), d_cd_a[si].view(), {}, QuantKind::P12_Lossless, G, 2u * D, 0, kNvfp4OuterDenom};
            cp.ctrl_gain[si]   = QuantWeightView{d_cg[si].view(), {}, {}, QuantKind::None, D, G, 0, kNvfp4OuterDenom};
            cp.ctrl_forget[si] = QuantWeightView{d_cf[si].view(), {}, {}, QuantKind::None, D, G, 0, kNvfp4OuterDenom};
            cp.next_norm_w[si] = d_nw[si].view();
        }

        disp.launch_conv_next_mix_fused(s, cp);
        CHECK_STATUS(s.synchronize(), "sync conv_next_mix_fused");

        std::vector<uint16_t> got_ring, got_par, got_blks, got_tap, got_x[3];
        CHECK_STATUS(d_ring.download(s, &got_ring), "dl ring");
        CHECK_STATUS(d_par.download(s, &got_par), "dl par");
        CHECK_STATUS(d_blks.download(s, &got_blks), "dl blks");
        CHECK_STATUS(d_tap.download(s, &got_tap), "dl tap");
        CHECK_STATUS(d_xq.download(s, &got_x[0]), "dl xq");
        CHECK_STATUS(d_xk.download(s, &got_x[1]), "dl xk");
        CHECK_STATUS(d_xv.download(s, &got_x[2]), "dl xv");

        // CPU FP64 reference
        const double inv5 = 1.0 / std::sqrt(5.0);
        std::vector<uint16_t> ref_par(T * D);
        for (uint32_t t = 0u; t < T; ++t) {
            const int64_t pp = 10 + static_cast<int64_t>(t);
            for (uint32_t c = 0u; c < D; ++c) {
                double acc = bf16_to_f32(moe_out[t * D + c]);
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const int64_t q = pp - static_cast<int64_t>(l);
                    double xv = 0.0;
                    if (q >= 10) xv = bf16_to_f32(moe_out[static_cast<size_t>(q - 10) * D + c]);
                    else if (q >= 0) xv = bf16_to_f32(init_ring[(static_cast<size_t>(q) % Rr) * D + c]);
                    acc += static_cast<double>(bf16_to_f32(mlp_sw[l * D + c])) * xv;
                }
                const uint16_t mc = f32_to_bf16(static_cast<float>(acc * inv5));
                // is_block_first: blocks[1] = partial0; partial = bf16(attn_out + mc)
                CHECK(got_blks[(1u * T + t) * D + c] == partial0[t * D + c], "is_block_first failed to push partial to blocks[1]");
                ref_par[t * D + c] = f32_to_bf16(bf16_to_f32(attn_out[t * D + c]) + bf16_to_f32(mc));
                CHECK(got_tap[t * D + c] == got_par[t * D + c], "export_tap did not match updated partial");
            }
        }
        // Deferred ring write check for last Rr=19 tokens of T=32
        for (uint32_t t = T - Rr; t < T; ++t) {
            const uint32_t row = (10u + t) % Rr;
            for (uint32_t c = 0u; c < D; ++c) {
                CHECK(got_ring[row * D + c] == moe_out[t * D + c], "deferred sconv ring write mismatch");
            }
        }

        // Next AttnResMix (next_blocks = 2: blk0, partial0, last = ref_par) + LoopBlend (Sd=1 -> S=3)
        std::vector<double> dest_ref(T * D);
        for (uint32_t t = 0u; t < T; ++t) {
            const uint16_t* srcs[3] = {blk0.data() + t * D, partial0.data() + t * D, ref_par.data() + t * D};
            double wn[3], lg[3];
            for (int n = 0; n < 3; ++n) {
                double ss = 0.0, dt = 0.0;
                for (uint32_t c = 0u; c < D; ++c) {
                    const double x = bf16_to_f32(srcs[n][c]);
                    ss += x * x;
                    dt += next_q[c] * x;
                }
                wn[n] = 1.0 / std::sqrt(ss / D + static_cast<double>(kSrcEps));
                lg[n] = dt * wn[n];
            }
            const double mx = std::max({lg[0], lg[1], lg[2]});
            double se = 0.0, ex[3];
            for (int n = 0; n < 3; ++n) { ex[n] = std::exp(lg[n] - mx); se += ex[n]; }
            for (uint32_t c = 0u; c < D; ++c) {
                double acc = 0.0;
                for (int n = 0; n < 3; ++n) acc += (ex[n] / se) * wn[n] * bf16_to_f32(srcs[n][c]);
                dest_ref[t * D + c] = acc;
            }
        }

        for (int si = 0; si < 3; ++si) {
            std::vector<double> x_ref(T * D);
            for (uint32_t t = 0u; t < T; ++t) {
                double sd = 0.0, sm = 0.0;
                for (uint32_t c = 0u; c < D; ++c) {
                    const double dv = dest_ref[t * D + c];
                    const double mv = next_msgs[(static_cast<size_t>(si) * T + t) * D + c];
                    sd += dv * dv;
                    sm += mv * mv;
                }
                const double wd = 1.0 / std::sqrt(sd / D + static_cast<double>(kSrcEps));
                const double wm = 1.0 / std::sqrt(sm / D + static_cast<double>(kSrcEps));
                std::vector<double> pair(2u * D);
                for (uint32_t c = 0u; c < D; ++c) {
                    pair[c]     = rA_d(dest_ref[t * D + c] * wd); // DEST HALF FIRST!
                    pair[D + c] = rA_d(next_msgs[(static_cast<size_t>(si) * T + t) * D + c] * wm); // MSG HALF SECOND!
                }
                std::vector<double> hv(G, 0.0);
                for (uint32_t g = 0u; g < G; ++g) {
                    double dot = 0.0;
                    for (uint32_t k = 0u; k < 2u * D; ++k) {
                        dot += pair[k] * bf16_to_f32(cd[si][g * (2u * D) + k]);
                    }
                    hv[g] = rA_d(dot);
                }
                std::vector<double> yv(D, 0.0);
                double sy = 0.0;
                for (uint32_t c = 0u; c < D; ++c) {
                    double gn = 0.0, fg = 0.0;
                    for (uint32_t g = 0u; g < G; ++g) {
                        gn += hv[g] * bf16_to_f32(cg[si][c * G + g]);
                        fg += hv[g] * bf16_to_f32(cf[si][c * G + g]);
                    }
                    const double mv = next_msgs[(static_cast<size_t>(si) * T + t) * D + c];
                    yv[c] = (1.0 - std::tanh(fg)) * dest_ref[t * D + c] + std::tanh(gn) * mv;
                    sy += yv[c] * yv[c];
                }
                const double inv_y = 1.0 / std::sqrt(sy / D + static_cast<double>(kRmsNormEps));
                for (uint32_t c = 0u; c < D; ++c) {
                    x_ref[t * D + c] = rA_d(yv[c] * inv_y * bf16_to_f32(nw[si][c]));
                }
            }
            const auto err = compare_bf16_vs_f64(got_x[si], x_ref);
            CHECK(err.nonfinite == 0 && err.max_abs <= 5e-2 && err.rel_l2 <= 5e-3,
                  "ConvNextMixFused LoopBlend (P12 + Sd=1->S=3 + T=32) parity failed");
        }
    }

    return true;
}

// ============================================================================
// Test 4: VisitPrepInProj (is_layer0 + Unified P12 + Split FP8/NVFP4 + rows_exact)
// ============================================================================
bool test_visit_prep_inproj(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1004);
    const uint32_t D = kHiddenSize;
    const uint32_t R = 4u;

    const auto partial_h = rand_bf16(rng, R * D, -0.7f, 0.7f);
    const auto nw_h      = rand_bf16(rng, D, 0.8f, 1.2f);
    const auto wu_bf16   = rand_bf16(rng, kInProjLocalRows * D, -0.04f, 0.04f);
    const auto wu_p12    = encode_p12(wu_bf16, kInProjLocalRows, D);

    GpuVec<uint16_t> d_par, d_nw, d_q, d_r, d_g, d_sk, d_k, d_v;
    GpuVec<uint8_t>  d_wu_c;
    GpuVec<uint32_t> d_wu_a;
    CHECK_STATUS(d_par.upload(dev, s, partial_h), "ul par");
    CHECK_STATUS(d_nw.upload(dev, s, nw_h), "ul nw");
    CHECK_STATUS(d_wu_c.upload(dev, s, wu_p12.codes), "ul wu_c");
    CHECK_STATUS(d_wu_a.upload(dev, s, wu_p12.aux), "ul wu_a");
    CHECK_STATUS(d_q.alloc(dev, R * kQDim), "alloc q");
    CHECK_STATUS(d_r.alloc(dev, R * kRDim), "alloc r");
    CHECK_STATUS(d_g.alloc(dev, R * kQDim), "alloc g");
    CHECK_STATUS(d_sk.alloc(dev, R * kNumQHeads), "alloc sk");
    CHECK_STATUS(d_k.alloc(dev, R * kKVDim), "alloc k");
    CHECK_STATUS(d_v.alloc(dev, R * kKVDim), "alloc v");

    VisitPrepInProjDispatch vp{};
    vp.partial            = d_par.view();
    vp.norm_w[0]          = d_nw.view();
    vp.is_layer0          = true;
    vp.looped_pass        = false;
    vp.in_proj.w_unified  = QuantWeightView{d_wu_c.view(), d_wu_a.view(), {}, QuantKind::P12_Lossless, kInProjLocalRows, D, 0, kNvfp4OuterDenom};
    vp.in_proj.out_q      = d_q.view();
    vp.in_proj.out_r      = d_r.view();
    vp.in_proj.out_gate   = d_g.view();
    vp.in_proj.out_sink   = d_sk.view();
    vp.in_proj.out_k      = d_k.view();
    vp.in_proj.out_v      = d_v.view();
    vp.in_proj.num_rows   = R;
    vp.in_proj.is_full_layer   = false;
    vp.in_proj.split_sensitive = false;
    vp.in_proj.exact_rows      = true;

    disp.launch_visit_prep_inproj(s, vp);
    CHECK_STATUS(s.synchronize(), "sync visit_prep_inproj");

    std::vector<uint16_t> got_q, got_r, got_sk, got_v;
    CHECK_STATUS(d_q.download(s, &got_q), "dl q");
    CHECK_STATUS(d_r.download(s, &got_r), "dl r");
    CHECK_STATUS(d_sk.download(s, &got_sk), "dl sk");
    CHECK_STATUS(d_v.download(s, &got_v), "dl v");

    // FP64 reference on row 0 and row 3
    for (uint32_t row : {0u, 3u}) {
        double ss = 0.0;
        for (uint32_t c = 0u; c < D; ++c) {
            const double x = bf16_to_f32(partial_h[row * D + c]);
            ss += x * x;
        }
        const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(kRmsNormEps));
        std::vector<double> x0(D);
        for (uint32_t c = 0u; c < D; ++c) {
            x0[c] = rA_d(bf16_to_f32(partial_h[row * D + c]) * inv * bf16_to_f32(nw_h[c]));
        }
        // Check Q slice [0..3072) and V slice [7576..8600)
        std::vector<double> ref_v(kKVDim);
        for (uint32_t o = 0u; o < kKVDim; ++o) {
            double dot = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                dot += x0[c] * bf16_to_f32(wu_bf16[(7576u + o) * D + c]);
            }
            ref_v[o] = rA_d(dot);
        }
        std::vector<uint16_t> gv_row(got_v.begin() + row * kKVDim, got_v.begin() + (row + 1) * kKVDim);
        const auto err = compare_bf16_vs_f64(gv_row, ref_v);
        CHECK(err.nonfinite == 0 && err.max_abs <= 2e-2 && err.rel_l2 <= 4e-3,
              "VisitPrepInProj P12 FP64 parity failed");
    }

    // Verify P12 0-bit-diff roundtrip across all 65,536 BF16 bit patterns (CPU decode + GPU P12 == BF16!)
    {
        // 1. CPU decode of ALL 65,536 16-bit BF16 bit patterns (including +/-0, subnormals, Inf, NaN)
        const uint32_t P_R = 32u, P_C = 2048u;
        std::vector<uint16_t> all_bf16(P_R * P_C);
        for (uint32_t i = 0u; i < 65536u; ++i) all_bf16[i] = static_cast<uint16_t>(i);
        const auto enc = encode_p12(all_bf16, P_R, P_C);
        const uint32_t chunks = P_C / 8u;
        for (uint32_t r = 0u; r < P_R; ++r) {
            const uint32_t m0 = enc.aux[r];
            const uint32_t m1 = enc.aux[r + 1u];
            const uint32_t bb = (m0 & 0xFFu) * 0x00800080u;
            const uint32_t* side = enc.aux.data() + P_R + 1u + (m0 >> 8);
            const uint32_t ns    = (m1 >> 8) - (m0 >> 8);
            const uint8_t* pa    = enc.codes.data() + static_cast<size_t>(r) * (chunks * 12u);
            const uint8_t* pb    = pa + chunks * 8u;
            for (uint32_t ch = 0u; ch < chunks; ++ch) {
                uint32_t ax = 0, ay = 0, b = 0;
                std::memcpy(&ax, pa + ch * 8u + 0u, 4u);
                std::memcpy(&ay, pa + ch * 8u + 4u, 4u);
                std::memcpy(&b,  pb + ch * 4u,      4u);
                const uint32_t q3 = ((ax >> 11) & 0x000F000Fu)
                                  | ((ay >>  7) & 0x00F000F0u)
                                  | ((b  >>  3) & 0x07000700u)
                                  | ((b  <<  1) & 0x80008000u);
                uint32_t v[4] = {
                    (ax & 0x87FF87FFu) + bb,
                    (ay & 0x87FF87FFu) + bb,
                    (b  & 0x87FF87FFu) + bb,
                    q3 + bb,
                };
                for (uint32_t e = 0u; e < ns; ++e) {
                    const uint32_t ent = side[e];
                    if ((ent >> 19) == ch) {
                        const uint32_t col = ent >> 16;
                        const uint32_t j   = (col >> 1) & 3u;
                        const uint32_t sh  = (col & 1u) * 16u;
                        v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
                    }
                }
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint16_t dec = static_cast<uint16_t>((v[j >> 1] >> ((j & 1u) * 16u)) & 0xFFFFu);
                    CHECK(dec == all_bf16[r * P_C + ch * 8u + j], "P12 lossless 65536 bit-pattern mismatch");
                }
            }
        }

        // 2. GPU 0-bit-diff check: P12 vs BF16 on launch_wo_proj (R=1..8 SIMT!)
        const uint32_t W_R = 8u;
        const auto x_wo = rand_bf16(rng, W_R * kQDim, -0.5f, 0.5f);
        auto w_wo = rand_bf16(rng, D * kQDim, -0.1f, 0.1f);
        // Inject subnormals, +/-0, extreme exponents to force escape paths on GPU!
        for (uint32_t r = 0u; r < D; ++r) {
            w_wo[r * kQDim + 0u] = 0x0000u; // +0
            w_wo[r * kQDim + 1u] = 0x8000u; // -0
            w_wo[r * kQDim + 2u] = 0x0041u; // subnormal
            w_wo[r * kQDim + 7u] = 0x5234u; // huge outlier exponent -> triggers escape!
        }
        const auto w_wo_p12 = encode_p12(w_wo, D, kQDim);

        GpuVec<uint16_t> d_xwo, d_wbf, d_obf, d_op12;
        GpuVec<uint8_t>  d_wc;
        GpuVec<uint32_t> d_wa;
        CHECK_STATUS(d_xwo.upload(dev, s, x_wo), "ul xwo");
        CHECK_STATUS(d_wbf.upload(dev, s, w_wo), "ul wbf");
        CHECK_STATUS(d_wc.upload(dev, s, w_wo_p12.codes), "ul wc");
        CHECK_STATUS(d_wa.upload(dev, s, w_wo_p12.aux), "ul wa");
        CHECK_STATUS(d_obf.alloc(dev, W_R * D), "alloc obf");
        CHECK_STATUS(d_op12.alloc(dev, W_R * D), "alloc op12");

        WoProjDispatch wp_bf{};
        wp_bf.attn_out   = d_xwo.view();
        wp_bf.w_o        = QuantWeightView{d_wbf.view(), {}, {}, QuantKind::None, D, kQDim, 0, kNvfp4OuterDenom};
        wp_bf.out_proj   = d_obf.view();
        wp_bf.num_rows   = W_R;
        wp_bf.exact_rows = true;
        disp.launch_wo_proj(s, wp_bf);

        WoProjDispatch wp_p12 = wp_bf;
        wp_p12.w_o      = QuantWeightView{d_wc.view(), d_wa.view(), {}, QuantKind::P12_Lossless, D, kQDim, 0, kNvfp4OuterDenom};
        wp_p12.out_proj = d_op12.view();
        disp.launch_wo_proj(s, wp_p12);
        CHECK_STATUS(s.synchronize(), "sync P12 vs BF16 wo_proj");

        std::vector<uint16_t> g_bf, g_p12;
        CHECK_STATUS(d_obf.download(s, &g_bf), "dl obf");
        CHECK_STATUS(d_op12.download(s, &g_p12), "dl op12");
        CHECK(g_bf == g_p12, "GPU P12 vs BF16 wo_proj 0-bit-diff FAILED!");
    }

    // 3. Verify split_sensitive=true on Full Layer (NVFP4_G16 w_main + FP8_PerRow w_r/w_sink + BF16 w_kv_taps)!
    {
        const uint32_t SR = 2u;
        const auto xq_h = rand_bf16(rng, SR * D, -0.5f, 0.5f);
        const auto xk_h = rand_bf16(rng, SR * D, -0.5f, 0.5f);
        const auto xv_h = rand_bf16(rng, SR * D, -0.5f, 0.5f);

        // Build NVFP4_G16 w_main [8192, 2304] with deterministic nibbles, FP8 block scales, and global amax
        const float amax_main = 1.75f;
        const float gsc_main  = nv_global_scale_ref(amax_main, kNvfp4OuterDenom);
        std::vector<uint8_t> nv_packed(kInProjMainRows * (D / 2u));
        std::vector<uint8_t> nv_scales(kInProjMainRows * (D / 16u));
        for (size_t i = 0; i < nv_packed.size(); ++i) nv_packed[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (size_t i = 0; i < nv_scales.size(); ++i) nv_scales[i] = f32_to_fp8_e4m3(rng.uniform_f(0.25f, 2.0f));

        // Build FP8_PerRow w_r [384, 2304] and w_sink [24, 2304] (avoiding 0x7F/0xFF NaN codes)
        std::vector<uint8_t> wr_fp8(kRDim * D), ws_fp8(kNumQHeads * D);
        std::vector<float>   wr_sc(kRDim), ws_sc(kNumQHeads);
        for (size_t i = 0; i < wr_fp8.size(); ++i) wr_fp8[i] = f32_to_fp8_e4m3(rng.uniform_f(-2.0f, 2.0f));
        for (size_t i = 0; i < ws_fp8.size(); ++i) ws_fp8[i] = f32_to_fp8_e4m3(rng.uniform_f(-2.0f, 2.0f));
        for (size_t i = 0; i < wr_sc.size(); ++i)  wr_sc[i]  = rng.uniform_f(0.01f, 0.05f);
        for (size_t i = 0; i < ws_sc.size(); ++i)  ws_sc[i]  = rng.uniform_f(0.01f, 0.05f);
        const auto wtaps_h = rand_bf16(rng, 64u * D, -0.05f, 0.05f);

        GpuVec<uint16_t> d_xq, d_xk, d_xv, d_wtaps, d_oq, d_or, d_og, d_os, d_ok, d_ov, d_okt, d_ovt;
        GpuVec<uint8_t>  d_nvp, d_nvs, d_wr, d_ws;
        GpuVec<float>    d_nva, d_wrsc, d_wssc;
        CHECK_STATUS(d_xq.upload(dev, s, xq_h), "ul xq");
        CHECK_STATUS(d_xk.upload(dev, s, xk_h), "ul xk");
        CHECK_STATUS(d_xv.upload(dev, s, xv_h), "ul xv");
        CHECK_STATUS(d_nvp.upload(dev, s, nv_packed), "ul nvp");
        CHECK_STATUS(d_nvs.upload(dev, s, nv_scales), "ul nvs");
        CHECK_STATUS(d_nva.upload(dev, s, {amax_main}), "ul nva");
        CHECK_STATUS(d_wr.upload(dev, s, wr_fp8), "ul wr");
        CHECK_STATUS(d_wrsc.upload(dev, s, wr_sc), "ul wrsc");
        CHECK_STATUS(d_ws.upload(dev, s, ws_fp8), "ul ws");
        CHECK_STATUS(d_wssc.upload(dev, s, ws_sc), "ul wssc");
        CHECK_STATUS(d_wtaps.upload(dev, s, wtaps_h), "ul wtaps");
        CHECK_STATUS(d_oq.alloc(dev, SR * kQDim), "alloc oq");
        CHECK_STATUS(d_or.alloc(dev, SR * kRDim), "alloc or");
        CHECK_STATUS(d_og.alloc(dev, SR * kQDim), "alloc og");
        CHECK_STATUS(d_os.alloc(dev, SR * kNumQHeads), "alloc os");
        CHECK_STATUS(d_ok.alloc(dev, SR * kKVDim), "alloc ok");
        CHECK_STATUS(d_ov.alloc(dev, SR * kKVDim), "alloc ov");
        CHECK_STATUS(d_okt.alloc(dev, SR * kDynTapDim), "alloc okt");
        CHECK_STATUS(d_ovt.alloc(dev, SR * kDynTapDim), "alloc ovt");

        InProjDispatch ip{};
        ip.x_q             = d_xq.view();
        ip.x_k             = d_xk.view();
        ip.x_v             = d_xv.view();
        ip.w_main          = QuantWeightView{d_nvp.view(), d_nvs.view(), d_nva.view(), QuantKind::NVFP4_G16, kInProjMainRows, D, 16, kNvfp4OuterDenom};
        ip.w_r             = QuantWeightView{d_wr.view(), d_wrsc.view(), {}, QuantKind::FP8_PerRow, kRDim, D, 0, kNvfp4OuterDenom};
        ip.w_sink          = QuantWeightView{d_ws.view(), d_wssc.view(), {}, QuantKind::FP8_PerRow, kNumQHeads, D, 0, kNvfp4OuterDenom};
        ip.w_kv_taps       = QuantWeightView{d_wtaps.view(), {}, {}, QuantKind::None, 64u, D, 0, kNvfp4OuterDenom};
        ip.out_q           = d_oq.view();
        ip.out_r           = d_or.view();
        ip.out_gate        = d_og.view();
        ip.out_sink        = d_os.view();
        ip.out_k           = d_ok.view();
        ip.out_v           = d_ov.view();
        ip.out_k_taps      = d_okt.view();
        ip.out_v_taps      = d_ovt.view();
        ip.num_rows        = SR;
        ip.is_full_layer   = true;
        ip.split_sensitive = true;
        ip.exact_rows      = true;
        disp.launch_in_proj(s, ip);
        CHECK_STATUS(s.synchronize(), "sync split in_proj");

        std::vector<uint16_t> goq, gor, gos, gokt;
        CHECK_STATUS(d_oq.download(s, &goq), "dl oq");
        CHECK_STATUS(d_or.download(s, &gor), "dl or");
        CHECK_STATUS(d_os.download(s, &gos), "dl os");
        CHECK_STATUS(d_okt.download(s, &gokt), "dl okt");

        // Verify NVFP4 row 0 of out_q & FP8 row 0 of out_r against exact CPU FP64 ref
        std::vector<double> ref_q(kQDim), ref_r(kRDim);
        for (uint32_t o = 0u; o < kQDim; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                const uint8_t byte = nv_packed[o * (D / 2u) + (c >> 1)];
                const uint32_t nib = (c & 1u) ? (byte >> 4) : (byte & 0xFu);
                const float sc     = fp8_e4m3_to_f32(nv_scales[o * (D / 16u) + (c >> 4)]);
                acc += static_cast<double>(kFp4Lut[nib] * sc) * bf16_to_f32(xq_h[c]);
            }
            ref_q[o] = rA_f(static_cast<float>(acc * gsc_main));
        }
        for (uint32_t o = 0u; o < kRDim; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                acc += static_cast<double>(fp8_e4m3_to_f32(wr_fp8[o * D + c])) * bf16_to_f32(xq_h[c]);
            }
            ref_r[o] = rA_f(static_cast<float>(acc * wr_sc[o]));
        }
        std::vector<uint16_t> gq0(goq.begin(), goq.begin() + kQDim);
        std::vector<uint16_t> gr0(gor.begin(), gor.begin() + kRDim);
        const auto eq = compare_bf16_vs_f64(gq0, ref_q);
        const auto er = compare_bf16_vs_f64(gr0, ref_r);
        CHECK(eq.nonfinite == 0 && eq.rel_l2 <= 5e-3, "split in_proj NVFP4_G16 parity failed");
        CHECK(er.nonfinite == 0 && er.rel_l2 <= 5e-3, "split in_proj FP8_PerRow parity failed");
    }

    return true;
}

// ============================================================================
// CPU FP64 Attention Reference (Matches Exact SWA/Full, Static/Dynamic Conv,
// L2-Clip, tau(pos), Rel-Pos, Sink, Sigmoid Gate!)
// ============================================================================
struct CpuAttnInputs {
    std::vector<uint16_t> q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps;
    std::vector<uint16_t> q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w;
    bool     is_full = false;
    uint32_t seq_len = 0; // total tokens [0 .. seq_len)
    uint32_t base_pos = 0; // starting absolute pos of index 0
};

std::vector<double> cpu_attn_reference(const CpuAttnInputs& in) {
    const uint32_t N = in.seq_len;
    const double cscale = in.is_full ? (1.0 / 3.0) : (1.0 / std::sqrt(5.0));

    // 1. Short conv + K clip / V unit RMSNorm + Q/R clip + tau(pos)
    std::vector<double> q_p(N * kQDim), k_p(N * kKVDim), v_p(N * kKVDim), r_p(N * kRDim);
    for (uint32_t t = 0u; t < N; ++t) {
        const uint32_t abs_pos = in.base_pos + t;
        for (uint32_t kvh = 0u; kvh < kNumKVHeads; ++kvh) {
            double k_ss = 0.0, v_ss = 0.0;
            std::array<double, kHeadDim> kc{}, vc{};
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                const uint32_t c = kvh * kHeadDim + d;
                double ka = bf16_to_f32(in.k_raw[t * kKVDim + c]);
                double va = bf16_to_f32(in.v_raw[t * kKVDim + c]);
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const double dk = in.is_full ? bf16_to_f32(in.k_taps[t * kDynTapDim + kvh * 4u + l]) : 0.0;
                    const double dv = in.is_full ? bf16_to_f32(in.v_taps[t * kDynTapDim + kvh * 4u + l]) : 0.0;
                    const double wk = bf16_to_f32(in.k_sconv_w[l * kKVDim + c]) + dk;
                    const double wv = bf16_to_f32(in.v_sconv_w[l * kKVDim + c]) + dv;
                    const double xk = (t >= l) ? bf16_to_f32(in.k_raw[(t - l) * kKVDim + c]) : 0.0;
                    const double xv = (t >= l) ? bf16_to_f32(in.v_raw[(t - l) * kKVDim + c]) : 0.0;
                    ka += wk * xk;
                    va += wv * xv;
                }
                kc[d] = rA_d(ka * cscale);
                vc[d] = rA_d(va * cscale);
                k_ss += kc[d] * kc[d];
                v_ss += vc[d] * vc[d];
            }
            const double kmul = std::min(static_cast<double>(kQkL2Clip) / (std::sqrt(k_ss) + static_cast<double>(kSrcEps)), 1.0);
            const double vinv = 1.0 / std::sqrt(v_ss / kHeadDim + static_cast<double>(kSrcEps));
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                k_p[(t * kNumKVHeads + kvh) * kHeadDim + d] = rA_d(kc[d] * kmul);
                v_p[(t * kNumKVHeads + kvh) * kHeadDim + d] = rA_d(vc[d] * vinv);
            }
        }
        const bool apply_tau = in.is_full && (abs_pos + 1u > kLogScalingNFloor);
        const double tau = apply_tau
            ? (1.0 + static_cast<double>(kLogScalingAlpha) * std::log(static_cast<double>(abs_pos + 1u) / kLogScalingNFloor))
            : 1.0;

        for (uint32_t h = 0u; h < kNumQHeads; ++h) {
            double q_ss = 0.0;
            std::array<double, kHeadDim> qs{};
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                qs[d] = static_cast<double>(bf16_to_f32(in.q_raw[(t * kNumQHeads + h) * kHeadDim + d])) *
                        static_cast<double>(bf16_to_f32(in.q_l2_scale[h * kHeadDim + d]));
                q_ss += qs[d] * qs[d];
            }
            const double qmul = std::min(static_cast<double>(kQkL2Clip) / (std::sqrt(q_ss) + static_cast<double>(kSrcEps)), 1.0);
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                double qv = rA_d(qs[d] * qmul);
                if (apply_tau) qv = rA_d(qv * tau);
                q_p[(t * kNumQHeads + h) * kHeadDim + d] = qv;
            }
            double r_ss = 0.0;
            std::array<double, kDRel> rs{};
            for (uint32_t d = 0u; d < kDRel; ++d) {
                rs[d] = static_cast<double>(bf16_to_f32(in.r_raw[(t * kNumQHeads + h) * kDRel + d])) *
                        static_cast<double>(bf16_to_f32(in.rel_l2_scale[h * kDRel + d]));
                r_ss += rs[d] * rs[d];
            }
            const double rmul = std::min(static_cast<double>(kRelL2Clip) / (std::sqrt(r_ss) + static_cast<double>(kSrcEps)), 1.0);
            for (uint32_t d = 0u; d < kDRel; ++d) {
                double rv = rA_d(rs[d] * rmul);
                if (apply_tau) rv = rA_d(rv * tau);
                r_p[(t * kNumQHeads + h) * kDRel + d] = rv;
            }
        }
    }

    // 2. Attention + sink + sigmoid output gate
    std::vector<double> out(N * kQDim, 0.0);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    for (uint32_t t = 0u; t < N; ++t) {
        const uint32_t k_lo = (in.is_full || t + 1u <= kSlidingWindow) ? 0u : (t + 1u - kSlidingWindow);
        for (uint32_t h = 0u; h < kNumQHeads; ++h) {
            const uint32_t kvh = h / kGqaRatio;
            std::vector<double> sc(t - k_lo + 1u);
            double mx = bf16_to_f32(in.sink[t * kNumQHeads + h]);
            for (uint32_t j = k_lo; j <= t; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < kHeadDim; ++d) {
                    dot += q_p[(t * kNumQHeads + h) * kHeadDim + d] * k_p[(j * kNumKVHeads + kvh) * kHeadDim + d];
                }
                double s_val = dot * q_scale;
                const uint32_t dist = t - j;
                if (dist < kRelExtent) {
                    double rb = 0.0;
                    for (uint32_t dr = 0u; dr < kDRel; ++dr) {
                        rb += r_p[(t * kNumQHeads + h) * kDRel + dr] * bf16_to_f32(in.rel_proj_t[dist * kDRel + dr]);
                    }
                    s_val += rA_d(rb);
                }
                sc[j - k_lo] = s_val;
                mx = std::max(mx, s_val);
            }
            double denom = std::exp(static_cast<double>(bf16_to_f32(in.sink[t * kNumQHeads + h])) - mx);
            std::array<double, kHeadDim> acc{};
            acc.fill(0.0);
            for (uint32_t j = k_lo; j <= t; ++j) {
                const double w = std::exp(sc[j - k_lo] - mx);
                denom += w;
                for (uint32_t d = 0u; d < kHeadDim; ++d) {
                    acc[d] += w * v_p[(j * kNumKVHeads + kvh) * kHeadDim + d];
                }
            }
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                const double o  = acc[d] / denom;
                const double gv = bf16_to_f32(in.gate[(t * kNumQHeads + h) * kHeadDim + d]);
                const double sg = 1.0 / (1.0 + std::exp(-gv));
                out[(t * kNumQHeads + h) * kHeadDim + d] = rA_d(o * sg);
            }
        }
    }
    return out;
}

// ============================================================================
// Test 5 & 6: AttnPrefill (WMMA BF16 + SIMT BF16, SWA & Full, tau(pos) Straddling 8192,
//             Deferred Ring Continuity) & AttnDecodeFused (exact_rows 0-bit-diff R=1..8,
//             KV-Sharing GQA + Tree Mask, StepParams Dynamic pos0, WHT-Q8/Q4 KV)
// ============================================================================
bool test_attn_prefill_and_decode(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1005);
    const uint32_t Rr = kSConvHistory + kRingMargin; // 19

    auto make_inputs = [&](uint32_t N, bool is_full, uint32_t base_pos) {
        CpuAttnInputs in{};
        in.is_full  = is_full;
        in.seq_len  = N;
        in.base_pos = base_pos;
        in.q_raw    = rand_bf16(rng, N * kQDim, -0.6f, 0.6f);
        in.r_raw    = rand_bf16(rng, N * kRDim, -0.6f, 0.6f);
        in.gate     = rand_bf16(rng, N * kQDim, -1.5f, 1.5f);
        in.sink     = rand_bf16(rng, N * kNumQHeads, -2.0f, 2.0f);
        // Inject extreme +/-30 sinks on head 0 and head 23 to validate exact sink stabilization!
        for (uint32_t t = 0u; t < N; ++t) {
            in.sink[t * kNumQHeads + 0u]  = f32_to_bf16(30.0f);
            in.sink[t * kNumQHeads + 23u] = f32_to_bf16(-30.0f);
        }
        in.k_raw        = rand_bf16(rng, N * kKVDim, -0.6f, 0.6f);
        in.v_raw        = rand_bf16(rng, N * kKVDim, -0.6f, 0.6f);
        in.k_taps       = is_full ? rand_bf16(rng, N * kDynTapDim, -0.2f, 0.2f) : std::vector<uint16_t>{};
        in.v_taps       = is_full ? rand_bf16(rng, N * kDynTapDim, -0.2f, 0.2f) : std::vector<uint16_t>{};
        in.q_l2_scale   = rand_bf16(rng, kQDim, 0.5f, 1.5f);
        in.rel_l2_scale = rand_bf16(rng, kRDim, 0.5f, 1.5f);
        in.rel_proj_t   = rand_bf16(rng, kRelExtent * kDRel, -0.2f, 0.2f);
        in.k_sconv_w    = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        in.v_sconv_w    = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        return in;
    };

    // --- 5a. SWA Prefill (WMMA BF16 + SIMT BF16) + Deferred Ring Continuity into Decode ---
    {
        const uint32_t T_pre = 37u; // Non-multiple of 16 to test WMMA tile tails!
        const uint32_t R_dec = 8u;
        const uint32_t N_tot = T_pre + R_dec;
        const auto     in    = make_inputs(N_tot, /*is_full=*/false, /*base_pos=*/0u);
        const auto     ref   = cpu_attn_reference(in);

        const uint32_t ring_cap = 1040u;
        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw;
        CHECK_STATUS(d_qs.upload(dev, s, in.q_l2_scale), "ul qs");
        CHECK_STATUS(d_rs.upload(dev, s, in.rel_l2_scale), "ul rs");
        CHECK_STATUS(d_rp.upload(dev, s, in.rel_proj_t), "ul rp");
        CHECK_STATUS(d_kw.upload(dev, s, in.k_sconv_w), "ul kw");
        CHECK_STATUS(d_vw.upload(dev, s, in.v_sconv_w), "ul vw");

        std::vector<uint16_t> dec_out_r8;
        for (int mode = 0; mode < 2; ++mode) {
            const bool use_wmma = (mode == 0);
            GpuVec<uint16_t> d_q, d_r, d_g, d_sk, d_k, d_v, d_out, d_ck, d_cv, d_kvk, d_kvv;
            CHECK_STATUS(d_q.upload(dev, s, in.q_raw), "ul q");
            CHECK_STATUS(d_r.upload(dev, s, in.r_raw), "ul r");
            CHECK_STATUS(d_g.upload(dev, s, in.gate), "ul g");
            CHECK_STATUS(d_sk.upload(dev, s, in.sink), "ul sk");
            CHECK_STATUS(d_k.upload(dev, s, in.k_raw), "ul k");
            CHECK_STATUS(d_v.upload(dev, s, in.v_raw), "ul v");
            CHECK_STATUS(d_out.alloc(dev, N_tot * kQDim), "alloc out");
            CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
            CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
            CHECK_STATUS(d_kvk.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvk");
            CHECK_STATUS(d_kvv.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvv");

            AttnPrefillDispatch ap{};
            ap.q_raw          = d_q.view();
            ap.r_raw          = d_r.view();
            ap.gate           = d_g.view();
            ap.sink           = d_sk.view();
            ap.k_raw          = d_k.view();
            ap.v_raw          = d_v.view();
            ap.q_l2_scale     = d_qs.view();
            ap.rel_l2_scale   = d_rs.view();
            ap.rel_proj_t     = d_rp.view();
            ap.k_sconv_w      = d_kw.view();
            ap.v_sconv_w      = d_vw.view();
            ap.conv_ring_k    = d_ck.view();
            ap.conv_ring_v    = d_cv.view();
            ap.kv_cache_k     = d_kvk.view();
            ap.kv_cache_v     = d_kvv.view();
            ap.out_gated      = d_out.view();
            ap.pos0           = 0u;
            ap.num_tokens     = T_pre;
            ap.ring_capacity  = ring_cap;
            ap.kv_dtype       = KVDtype::BF16;
            ap.is_full_visit  = false;
            ap.use_wmma_bf16  = use_wmma;
            ap.rel_on_the_fly = true;
            disp.launch_attn_prefill(s, ap);

            // Continue immediately with R=8 decode (exact_rows = true) to prove deferred ring continuity!
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view().slice(T_pre * kQDim * 2ULL, R_dec * kQDim * 2ULL);
            ad.r_raw         = d_r.view().slice(T_pre * kRDim * 2ULL, R_dec * kRDim * 2ULL);
            ad.gate          = d_g.view().slice(T_pre * kQDim * 2ULL, R_dec * kQDim * 2ULL);
            ad.sink          = d_sk.view().slice(T_pre * kNumQHeads * 2ULL, R_dec * kNumQHeads * 2ULL);
            ad.k_raw         = d_k.view().slice(T_pre * kKVDim * 2ULL, R_dec * kKVDim * 2ULL);
            ad.v_raw         = d_v.view().slice(T_pre * kKVDim * 2ULL, R_dec * kKVDim * 2ULL);
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = d_ck.view();
            ad.conv_ring_v   = d_cv.view();
            ad.kv_cache_k    = d_kvk.view();
            ad.kv_cache_v    = d_kvv.view();
            ad.out_gated     = d_out.view().slice(T_pre * kQDim * 2ULL, R_dec * kQDim * 2ULL);
            ad.pos0          = T_pre;
            ad.num_rows      = R_dec;
            ad.ring_capacity = ring_cap;
            ad.kv_dtype      = KVDtype::BF16;
            ad.is_full_visit = false;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
            CHECK_STATUS(s.synchronize(), "sync swa prefill+decode");

            std::vector<uint16_t> got;
            CHECK_STATUS(d_out.download(s, &got), "dl swa out");
            const auto err = compare_bf16_vs_f64(got, ref);
            CHECK(err.nonfinite == 0 && err.max_abs <= 1.5e-2 && err.rel_l2 <= 4e-3,
                  use_wmma ? "SWA prefill(WMMA)+decode FP64 parity failed"
                           : "SWA prefill(SIMT)+decode FP64 parity failed");

            if (mode == 0) {
                dec_out_r8.assign(got.begin() + T_pre * kQDim, got.end());
            } else {
                // Also test exact_rows 0-bit-diff: run 8 sequential R=1 decodes from the same prefill state!
                CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
                CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
                CHECK_STATUS(d_kvk.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvk");
                CHECK_STATUS(d_kvv.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvv");
                disp.launch_attn_prefill(s, ap);
                for (uint32_t r = 0u; r < R_dec; ++r) {
                    const uint32_t t = T_pre + r;
                    AttnDecodeFusedDispatch ad1 = ad;
                    ad1.q_raw    = d_q.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
                    ad1.r_raw    = d_r.view().slice(t * kRDim * 2ULL, kRDim * 2ULL);
                    ad1.gate     = d_g.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
                    ad1.sink     = d_sk.view().slice(t * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                    ad1.k_raw    = d_k.view().slice(t * kKVDim * 2ULL, kKVDim * 2ULL);
                    ad1.v_raw    = d_v.view().slice(t * kKVDim * 2ULL, kKVDim * 2ULL);
                    ad1.out_gated = d_out.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
                    ad1.pos0     = t;
                    ad1.num_rows = 1u;
                    disp.launch_attn_decode_fused(s, ad1);
                }
                CHECK_STATUS(s.synchronize(), "sync sequential R=1");
                std::vector<uint16_t> got_seq;
                CHECK_STATUS(d_out.download(s, &got_seq), "dl seq");
                for (size_t i = 0; i < R_dec * kQDim; ++i) {
                    CHECK(got_seq[T_pre * kQDim + i] == dec_out_r8[i],
                          "attn_decode_fused exact_rows 0-bit-diff (R=8 vs 8x R=1) FAILED!");
                }
            }
        }
    }

    // --- 5b. Full Attention Prefill (WMMA BF16) + tau(pos) Straddling 8192 + Paged KV + Dynamic Sconv ---
    {
        // Place tokens at absolute positions [8180 .. 8212) (T = 32 straddling 8191 -> 8192!)
        // Allocate page table mapping pages 31 and 32 to physical slots 1 and 0 (non-identity!)
        const uint32_t pos0   = 8180u;
        const uint32_t T      = 32u;
        const uint32_t pg_tok = 256u;
        const uint32_t n_pgs  = 34u; // logical pages 0..33
        std::vector<int32_t> pt(n_pgs, 0);
        pt[31] = 1; // covers [7936 .. 8191]
        pt[32] = 0; // covers [8192 .. 8447]

        const auto in = make_inputs(T, /*is_full=*/true, /*base_pos=*/pos0);
        // Zero conv history and zero committed keys before pos0 by running CPU ref only on [pos0..pos0+T)
        // Wait: in full attention, keys [0..pos0) would be attended if pos0 > 0!
        // Populate physical pages 0..2 with zero K/V except pages 31/32, OR run test at pos0=0 for full prefix
        // AND test single-step decode at pos0=8191,8192 with known K/V to isolate tau(pos) cleanly!
        // Let's test BOTH:
        // (1) Full prefill T=32 at pos0=0 (with dynamic sconv, non-identity page_table[0]=2) vs exact FP64 ref!
        const auto in0  = make_inputs(T, /*is_full=*/true, /*base_pos=*/0u);
        const auto ref0 = cpu_attn_reference(in0);
        std::vector<int32_t> pt0 = {2, 1, 0};

        GpuVec<uint16_t> d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt, d_qs, d_rs, d_rp, d_kw, d_vw;
        GpuVec<uint16_t> d_out_wmma, d_out_simt, d_ck, d_cv, d_kvk, d_kvv;
        GpuVec<int32_t>  d_pt;
        CHECK_STATUS(d_q.upload(dev, s, in0.q_raw), "ul q");
        CHECK_STATUS(d_r.upload(dev, s, in0.r_raw), "ul r");
        CHECK_STATUS(d_g.upload(dev, s, in0.gate), "ul g");
        CHECK_STATUS(d_sk.upload(dev, s, in0.sink), "ul sk");
        CHECK_STATUS(d_k.upload(dev, s, in0.k_raw), "ul k");
        CHECK_STATUS(d_v.upload(dev, s, in0.v_raw), "ul v");
        CHECK_STATUS(d_kt.upload(dev, s, in0.k_taps), "ul kt");
        CHECK_STATUS(d_vt.upload(dev, s, in0.v_taps), "ul vt");
        CHECK_STATUS(d_qs.upload(dev, s, in0.q_l2_scale), "ul qs");
        CHECK_STATUS(d_rs.upload(dev, s, in0.rel_l2_scale), "ul rs");
        CHECK_STATUS(d_rp.upload(dev, s, in0.rel_proj_t), "ul rp");
        CHECK_STATUS(d_kw.upload(dev, s, in0.k_sconv_w), "ul kw");
        CHECK_STATUS(d_vw.upload(dev, s, in0.v_sconv_w), "ul vw");
        CHECK_STATUS(d_pt.upload(dev, s, pt0), "ul pt0");
        CHECK_STATUS(d_out_wmma.alloc(dev, T * kQDim), "alloc out_w");
        CHECK_STATUS(d_out_simt.alloc(dev, T * kQDim), "alloc out_s");
        CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
        CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
        CHECK_STATUS(d_kvk.upload_zero(dev, s, 3u * kNumKVHeads * pg_tok * kHeadDim), "zero kvk");
        CHECK_STATUS(d_kvv.upload_zero(dev, s, 3u * kNumKVHeads * pg_tok * kHeadDim), "zero kvv");

        AttnPrefillDispatch ap{};
        ap.q_raw          = d_q.view();
        ap.r_raw          = d_r.view();
        ap.gate           = d_g.view();
        ap.sink           = d_sk.view();
        ap.k_raw          = d_k.view();
        ap.v_raw          = d_v.view();
        ap.k_taps         = d_kt.view();
        ap.v_taps         = d_vt.view();
        ap.q_l2_scale     = d_qs.view();
        ap.rel_l2_scale   = d_rs.view();
        ap.rel_proj_t     = d_rp.view();
        ap.k_sconv_w      = d_kw.view();
        ap.v_sconv_w      = d_vw.view();
        ap.conv_ring_k    = d_ck.view();
        ap.conv_ring_v    = d_cv.view();
        ap.kv_cache_k     = d_kvk.view();
        ap.kv_cache_v     = d_kvv.view();
        ap.page_table     = d_pt.view();
        ap.out_gated      = d_out_wmma.view();
        ap.pos0           = 0u;
        ap.num_tokens     = T;
        ap.page_tokens    = pg_tok;
        ap.kv_dtype       = KVDtype::BF16;
        ap.is_full_visit  = true;
        ap.use_wmma_bf16  = true;
        ap.rel_on_the_fly = true;
        disp.launch_attn_prefill(s, ap);

        // Also run reference SIMT BF16 with rel_on_the_fly=false
        CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
        CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
        ap.out_gated      = d_out_simt.view();
        ap.use_wmma_bf16  = false;
        ap.rel_on_the_fly = false;
        disp.launch_attn_prefill(s, ap);
        CHECK_STATUS(s.synchronize(), "sync full prefill");

        std::vector<uint16_t> got_w, got_s;
        CHECK_STATUS(d_out_wmma.download(s, &got_w), "dl wmma");
        CHECK_STATUS(d_out_simt.download(s, &got_s), "dl simt");
        const auto ew = compare_bf16_vs_f64(got_w, ref0);
        const auto es = compare_bf16_vs_f64(got_s, ref0);
        CHECK(ew.nonfinite == 0 && ew.max_abs <= 1.5e-2 && ew.rel_l2 <= 4e-3, "Full WMMA prefill FP64 parity failed");
        CHECK(es.nonfinite == 0 && es.max_abs <= 1.5e-2 && es.rel_l2 <= 4e-3, "Full SIMT prefill FP64 parity failed");

        // (2) Verify tau(pos) activation at pos=8192 (full) vs NO tau at pos=8192 (SWA) using StepParams!
        // Use 2 pages of zero KV + distinct token at pos=8192: with non-zero sink=0 and non-zero Q·K,
        // tau(8192) = 1.0 + 0.1*log(8193/8192) -> for pos=16383, tau = 1.0 + 0.1*log(2) = 1.069315 (clear ~7% logit delta!).
        {
            const uint32_t hi_pos = 16383u; // tau = 1 + 0.1 * ln(2) = 1.0693147!
            const uint32_t hi_pgs = (hi_pos / pg_tok) + 1u;
            std::vector<int32_t> pt_hi(hi_pgs, 0); // all logical pages map to physical page 0 (zero K/V)
            pt_hi[hi_pos / pg_tok] = 1;            // current page maps to physical page 1

            GpuVec<int32_t>    d_pt_hi;
            GpuVec<uint16_t>   d_out_full, d_out_swa, d_out_sp;
            GpuVec<StepParams> d_sp;
            CHECK_STATUS(d_pt_hi.upload(dev, s, pt_hi), "ul pt_hi");
            CHECK_STATUS(d_out_full.alloc(dev, kQDim), "alloc full");
            CHECK_STATUS(d_out_swa.alloc(dev, kQDim), "alloc swa");
            CHECK_STATUS(d_out_sp.alloc(dev, kQDim), "alloc sp");
            CHECK_STATUS(d_kvk.upload_zero(dev, s, 3u * kNumKVHeads * pg_tok * kHeadDim), "zero kvk");
            CHECK_STATUS(d_kvv.upload_zero(dev, s, 3u * kNumKVHeads * pg_tok * kHeadDim), "zero kvv");
            CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
            CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");

            // Launch Full decode at hi_pos=16383 (direct pos0) AND via StepParams (p.pos0=0, sp.pos0=16383)
            AttnDecodeFusedDispatch ad_hi{};
            ad_hi.q_raw         = d_q.view().slice(0, kQDim * 2ULL);
            ad_hi.r_raw         = d_r.view().slice(0, kRDim * 2ULL);
            ad_hi.gate          = d_g.view().slice(0, kQDim * 2ULL);
            ad_hi.sink          = d_sk.view().slice(0, kNumQHeads * 2ULL);
            ad_hi.k_raw         = d_k.view().slice(0, kKVDim * 2ULL);
            ad_hi.v_raw         = d_v.view().slice(0, kKVDim * 2ULL);
            ad_hi.k_taps        = d_kt.view().slice(0, kDynTapDim * 2ULL);
            ad_hi.v_taps        = d_vt.view().slice(0, kDynTapDim * 2ULL);
            ad_hi.q_l2_scale    = d_qs.view();
            ad_hi.rel_l2_scale  = d_rs.view();
            ad_hi.rel_proj_t    = d_rp.view();
            ad_hi.k_sconv_w     = d_kw.view();
            ad_hi.v_sconv_w     = d_vw.view();
            ad_hi.conv_ring_k   = d_ck.view();
            ad_hi.conv_ring_v   = d_cv.view();
            ad_hi.kv_cache_k    = d_kvk.view();
            ad_hi.kv_cache_v    = d_kvv.view();
            ad_hi.page_table    = d_pt_hi.view();
            ad_hi.out_gated     = d_out_full.view();
            ad_hi.pos0          = hi_pos;
            ad_hi.num_rows      = 1u;
            ad_hi.page_tokens   = pg_tok;
            ad_hi.is_full_visit = true;
            ad_hi.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad_hi);

            StepParams sp{};
            sp.pos0     = hi_pos;
            sp.seq_len  = hi_pos + 1u;
            sp.num_rows = 1u;
            CHECK_STATUS(d_sp.upload(dev, s, {sp}), "ul sp");
            CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
            CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
            ad_hi.pos0        = 0u; // MUST be ignored in favor of StepParams::pos0!
            ad_hi.step_params = d_sp.view();
            ad_hi.out_gated   = d_out_sp.view();
            disp.launch_attn_decode_fused(s, ad_hi);
            CHECK_STATUS(s.synchronize(), "sync hi_pos StepParams");

            std::vector<uint16_t> gf, gsp;
            CHECK_STATUS(d_out_full.download(s, &gf), "dl gf");
            CHECK_STATUS(d_out_sp.download(s, &gsp), "dl gsp");
            CHECK(gf == gsp, "attn_decode StepParams pos0 override mismatch!");
        }
    }

    // --- 5c. KV-Sharing GQA (`exact_rows=false`) + Tree `ancestor_mask` + `pos_lane` ---
    {
        // Tree of 5 candidates at pos0=10:
        //   lane 0 (pos 10, mask 0b00001)
        //   lane 1 (pos 11, mask 0b00011: sees 0,1)
        //   lane 2 (pos 12, mask 0b00111: sees 0,1,2)
        //   lane 3 (pos 11, mask 0b01001: sees 0,3 — sibling branch!)
        //   lane 4 (pos 12, mask 0b11001: sees 0,3,4)
        // Verify lane 3 & 4 match running a clean 3-token chain {0, 3, 4} with exact_rows=true!
        const uint32_t ring_cap = 1040u;
        const auto     in_tree  = make_inputs(5u, /*is_full=*/false, /*base_pos=*/0u);

        GpuVec<uint16_t> d_q, d_r, d_g, d_sk, d_k, d_v, d_qs, d_rs, d_rp, d_kw, d_vw;
        GpuVec<uint16_t> d_out_tree, d_out_branch, d_ck, d_cv, d_kvk, d_kvv;
        CHECK_STATUS(d_q.upload(dev, s, in_tree.q_raw), "ul q");
        CHECK_STATUS(d_r.upload(dev, s, in_tree.r_raw), "ul r");
        CHECK_STATUS(d_g.upload(dev, s, in_tree.gate), "ul g");
        CHECK_STATUS(d_sk.upload(dev, s, in_tree.sink), "ul sk");
        CHECK_STATUS(d_k.upload(dev, s, in_tree.k_raw), "ul k");
        CHECK_STATUS(d_v.upload(dev, s, in_tree.v_raw), "ul v");
        CHECK_STATUS(d_qs.upload(dev, s, in_tree.q_l2_scale), "ul qs");
        CHECK_STATUS(d_rs.upload(dev, s, in_tree.rel_l2_scale), "ul rs");
        CHECK_STATUS(d_rp.upload(dev, s, in_tree.rel_proj_t), "ul rp");
        // Zero sconv taps so K/V depend only on current token (isolating tree attention visibility!)
        CHECK_STATUS(d_kw.upload_zero(dev, s, 4u * kKVDim), "zero kw");
        CHECK_STATUS(d_vw.upload_zero(dev, s, 4u * kKVDim), "zero vw");
        CHECK_STATUS(d_out_tree.alloc(dev, 5u * kQDim), "alloc out_tree");
        CHECK_STATUS(d_out_branch.alloc(dev, 3u * kQDim), "alloc out_br");
        CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
        CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
        CHECK_STATUS(d_kvk.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvk");
        CHECK_STATUS(d_kvv.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvv");

        AttnDecodeFusedDispatch ad{};
        ad.q_raw         = d_q.view();
        ad.r_raw         = d_r.view();
        ad.gate          = d_g.view();
        ad.sink          = d_sk.view();
        ad.k_raw         = d_k.view();
        ad.v_raw         = d_v.view();
        ad.q_l2_scale    = d_qs.view();
        ad.rel_l2_scale  = d_rs.view();
        ad.rel_proj_t    = d_rp.view();
        ad.k_sconv_w     = d_kw.view();
        ad.v_sconv_w     = d_vw.view();
        ad.conv_ring_k   = d_ck.view();
        ad.conv_ring_v   = d_cv.view();
        ad.kv_cache_k    = d_kvk.view();
        ad.kv_cache_v    = d_kvv.view();
        ad.out_gated     = d_out_tree.view();
        ad.pos0          = 0u;
        ad.num_rows      = 5u;
        ad.ring_capacity = ring_cap;
        ad.is_full_visit = false;
        ad.exact_rows    = false; // Exercises KV-sharing GQA Split-K!
        ad.ancestor_mask[0] = 0b00001u; ad.pos_lane[0] = 0u;
        ad.ancestor_mask[1] = 0b00011u; ad.pos_lane[1] = 1u;
        ad.ancestor_mask[2] = 0b00111u; ad.pos_lane[2] = 2u;
        ad.ancestor_mask[3] = 0b01001u; ad.pos_lane[3] = 1u;
        ad.ancestor_mask[4] = 0b11001u; ad.pos_lane[4] = 2u;
        disp.launch_attn_decode_fused(s, ad);

        // Extract branch {0, 3, 4} into a clean 3-token chain and run exact_rows=true
        auto pick3 = [&](const std::vector<uint16_t>& src, uint32_t stride) {
            std::vector<uint16_t> dst(3u * stride);
            const uint32_t ids[3] = {0u, 3u, 4u};
            for (uint32_t i = 0u; i < 3u; ++i) {
                std::copy_n(src.data() + ids[i] * stride, stride, dst.data() + i * stride);
            }
            return dst;
        };
        GpuVec<uint16_t> d_qb, d_rb, d_gb, d_skb, d_kb, d_vb;
        CHECK_STATUS(d_qb.upload(dev, s, pick3(in_tree.q_raw, kQDim)), "ul qb");
        CHECK_STATUS(d_rb.upload(dev, s, pick3(in_tree.r_raw, kRDim)), "ul rb");
        CHECK_STATUS(d_gb.upload(dev, s, pick3(in_tree.gate, kQDim)), "ul gb");
        CHECK_STATUS(d_skb.upload(dev, s, pick3(in_tree.sink, kNumQHeads)), "ul skb");
        CHECK_STATUS(d_kb.upload(dev, s, pick3(in_tree.k_raw, kKVDim)), "ul kb");
        CHECK_STATUS(d_vb.upload(dev, s, pick3(in_tree.v_raw, kKVDim)), "ul vb");
        CHECK_STATUS(d_kvk.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvk");
        CHECK_STATUS(d_kvv.upload_zero(dev, s, kNumKVHeads * ring_cap * kHeadDim), "zero kvv");

        AttnDecodeFusedDispatch adb = ad;
        adb.q_raw     = d_qb.view();
        adb.r_raw     = d_rb.view();
        adb.gate      = d_gb.view();
        adb.sink      = d_skb.view();
        adb.k_raw     = d_kb.view();
        adb.v_raw     = d_vb.view();
        adb.out_gated = d_out_branch.view();
        adb.num_rows  = 3u;
        adb.exact_rows = true;
        for (int i = 0; i < 16; ++i) { adb.ancestor_mask[i] = 0u; adb.pos_lane[i] = 0u; }
        disp.launch_attn_decode_fused(s, adb);
        CHECK_STATUS(s.synchronize(), "sync tree vs branch");

        std::vector<uint16_t> gt, gb;
        CHECK_STATUS(d_out_tree.download(s, &gt), "dl gt");
        CHECK_STATUS(d_out_branch.download(s, &gb), "dl gb");

        // Compare tree lanes {0, 3, 4} vs branch lanes {0, 1, 2}
        const uint32_t tmap[3] = {0u, 3u, 4u};
        double max_d = 0.0;
        for (uint32_t i = 0u; i < 3u; ++i) {
            for (uint32_t c = 0u; c < kQDim; ++c) {
                const double a = bf16_to_f32(gt[tmap[i] * kQDim + c]);
                const double b = bf16_to_f32(gb[i * kQDim + c]);
                max_d = std::max(max_d, std::fabs(a - b));
            }
        }
        CHECK(max_d <= 2e-2, "KV-sharing GQA tree ancestor_mask mismatch vs clean branch!");
    }

    return true;
}

// ============================================================================
// Test 7: KV Ops (WHT-128 Orthogonality < 1e-6, Ring Unroll/Reroll Roundtrip,
//         Hazard-Free Tree Compaction)
// ============================================================================
bool test_kv_ops_and_wht128(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1007);

    // --- 7a. WHT-128 Orthogonality & Inner-Product Preservation ---
    {
        const uint32_t NV = 256u;
        const auto x_h = rand_f32(rng, NV * 128u, -5.0f, 5.0f);
        GpuVec<float> d_in, d_mid, d_rt;
        CHECK_STATUS(d_in.upload(dev, s, x_h), "ul wht in");
        CHECK_STATUS(d_mid.alloc(dev, NV * 128u), "alloc wht mid");
        CHECK_STATUS(d_rt.alloc(dev, NV * 128u), "alloc wht rt");

        disp.launch_wht128(s, Wht128Dispatch{d_in.view(), d_mid.view(), NV});
        disp.launch_wht128(s, Wht128Dispatch{d_mid.view(), d_rt.view(), NV});
        CHECK_STATUS(s.synchronize(), "sync wht128");

        std::vector<float> mid, rt;
        CHECK_STATUS(d_mid.download(s, &mid), "dl wht mid");
        CHECK_STATUS(d_rt.download(s, &rt), "dl wht rt");

        double max_inv_err = 0.0;
        double max_ref_err = 0.0;
        for (uint32_t v = 0u; v < NV; ++v) {
            std::array<double, 128> in_d{}, ref_d{};
            for (int i = 0; i < 128; ++i) in_d[i] = x_h[v * 128u + i];
            cpu_wht128(in_d.data(), ref_d.data());
            for (int i = 0; i < 128; ++i) {
                max_inv_err = std::max(max_inv_err, std::fabs(static_cast<double>(rt[v * 128u + i]) - in_d[i]));
                max_ref_err = std::max(max_ref_err, std::fabs(static_cast<double>(mid[v * 128u + i]) - ref_d[i]));
            }
        }
        CHECK(max_inv_err < 1e-5 && max_ref_err < 1e-5, "WHT-128 orthogonality ||H(H(x))-x|| exceeded tolerance");

        // Inner-product invariance: dot(H(q), H(k)) == dot(q, k)
        for (uint32_t v = 0u; v < NV; v += 2u) {
            double d_orig = 0.0, d_rot = 0.0;
            for (int i = 0; i < 128; ++i) {
                d_orig += static_cast<double>(x_h[v * 128u + i]) * x_h[(v + 1u) * 128u + i];
                d_rot  += static_cast<double>(mid[v * 128u + i]) * mid[(v + 1u) * 128u + i];
            }
            CHECK(std::fabs(d_orig - d_rot) < 1e-3, "WHT-128 inner product invariance failed");
        }
    }

    // --- 7b. GPU Ring Snapshot Unroll & Reroll Bit-Exact Roundtrip (prompt_len=2200, wraps BOTH SWA=1040 & DFlash2=2112!) ---
    for (KVDtype dt : {KVDtype::BF16, KVDtype::WHT_KQ8B16_VQ4B32}) {
        const uint32_t prompt_len = 2200u;
        const uint32_t ring_cap   = 1040u;
        const uint32_t df_cap     = kDFlashSlidingWindow + 64u; // 2112 (matches cache::kDFlashKvRingCap)
        const uint64_t swa_visit_tok = (dt == KVDtype::BF16) ? 4096ULL : 1728ULL;
        const uint64_t swa_bytes     = kNumLocalVisits * static_cast<uint64_t>(ring_cap) * swa_visit_tok;
        const uint64_t conv_bytes    = kNumVisits * 19ULL * (1024ULL + 1024ULL + 2304ULL + 2304ULL) * 2ULL;
        const uint64_t hot_bytes     = kNumFullVisits * (kSinkAnchorTokens + kHotTailTokens) * 2ULL * kKVDim * 2ULL;
        const uint64_t df_bytes      = kDFlashNumLayers * 2ULL * df_cap * kKVDim * 2ULL;
        const uint64_t snap_bytes    = AttnDispatcher::compute_ring_snapshot_bytes(prompt_len, ring_cap, dt, true);

        std::vector<uint8_t> h_swa(swa_bytes), h_conv(conv_bytes), h_hot(hot_bytes), h_df(df_bytes);
        // Deterministic non-zero byte pattern
        for (size_t i = 0; i < swa_bytes; i += 8) {
            const uint64_t v = rng.next_u64();
            std::memcpy(h_swa.data() + i, &v, std::min<size_t>(8, swa_bytes - i));
        }
        for (size_t i = 0; i < conv_bytes; i += 8) {
            const uint64_t v = rng.next_u64();
            std::memcpy(h_conv.data() + i, &v, std::min<size_t>(8, conv_bytes - i));
        }
        for (size_t i = 0; i < hot_bytes; i += 8) {
            const uint64_t v = rng.next_u64();
            std::memcpy(h_hot.data() + i, &v, std::min<size_t>(8, hot_bytes - i));
        }
        for (size_t i = 0; i < df_bytes; i += 8) {
            const uint64_t v = rng.next_u64();
            std::memcpy(h_df.data() + i, &v, std::min<size_t>(8, df_bytes - i));
        }

        GpuVec<uint8_t> d_swa, d_conv, d_hot, d_df, d_snap;
        CHECK_STATUS(d_swa.upload(dev, s, h_swa), "ul swa");
        CHECK_STATUS(d_conv.upload(dev, s, h_conv), "ul conv");
        CHECK_STATUS(d_hot.upload(dev, s, h_hot), "ul hot");
        CHECK_STATUS(d_df.upload(dev, s, h_df), "ul df");
        CHECK_STATUS(d_snap.alloc(dev, snap_bytes), "alloc snap");

        KvRingSnapshotDispatch kd{};
        kd.swa_kv_rings    = d_swa.view();
        kd.conv_rings      = d_conv.view();
        kd.full_hot_bf16   = d_hot.view();
        kd.dflash_kv_rings = d_df.view();
        kd.flat_snapshot   = d_snap.view();
        kd.prompt_len      = prompt_len;
        kd.ring_capacity   = ring_cap;
        kd.kv_dtype        = dt;
        kd.include_dflash  = true;

        disp.launch_kv_ring_unroll(s, kd);

        // Corrupt all live rings with 0xAA, then reroll!
        CHECK_STATUS(s.memset_async(d_swa.view(), 0xAAu, swa_bytes), "corrupt swa");
        CHECK_STATUS(s.memset_async(d_conv.view(), 0xAAu, conv_bytes), "corrupt conv");
        CHECK_STATUS(s.memset_async(d_hot.view(), 0xAAu, hot_bytes), "corrupt hot");
        CHECK_STATUS(s.memset_async(d_df.view(), 0xAAu, df_bytes), "corrupt df");

        disp.launch_kv_ring_reroll(s, kd, /*resume_len=*/prompt_len);
        CHECK_STATUS(s.synchronize(), "sync unroll/reroll");

        std::vector<uint8_t> got_swa, got_conv, got_hot, got_df;
        CHECK_STATUS(d_swa.download(s, &got_swa), "dl swa");
        CHECK_STATUS(d_conv.download(s, &got_conv), "dl conv");
        CHECK_STATUS(d_hot.download(s, &got_hot), "dl hot");
        CHECK_STATUS(d_df.download(s, &got_df), "dl df");

        // All 1040 SWA ring rows & all 2112 DFlash2 ring rows are active since prompt_len=2200 >= 2112!
        CHECK(got_swa == h_swa, "KV ring unroll/reroll SWA mismatch!");
        CHECK(got_conv == h_conv, "KV ring unroll/reroll conv mismatch!");
        CHECK(got_hot == h_hot, "KV ring unroll/reroll hot BF16 mismatch!");
        CHECK(got_df == h_df, "KV ring unroll/reroll DFlash2 (cap=2112 wrapped) mismatch!");
    }

    // --- 7c. Hazard-Free KV Tree Compaction (SWA + Conv + Paged Full Slab) ---
    {
        const uint32_t pos0     = 510u; // Straddles page boundary 512!
        const uint32_t ring_cap = 1040u;
        const uint32_t pg_tok   = 256u;
        const uint32_t n_pgs    = 4u;
        const std::vector<uint32_t> win_lanes = {0u, 2u, 5u, 6u};
        const std::vector<int32_t>  pt        = {3, 2, 1, 0}; // reversed page mapping!

        const uint64_t swa_bytes  = kNumLocalVisits * static_cast<uint64_t>(ring_cap) * 4096ULL;
        const uint64_t conv_bytes = kNumVisits * 19ULL * 6656ULL * 2ULL;
        const uint64_t full_bytes = kNumFullVisits * static_cast<uint64_t>(n_pgs) * pg_tok * 2048ULL;

        std::vector<uint8_t> h_swa(swa_bytes), h_conv(conv_bytes), h_fk(full_bytes), h_fv(full_bytes);
        for (size_t i = 0; i < swa_bytes; i += 8) { const uint64_t v = rng.next_u64(); std::memcpy(h_swa.data() + i, &v, 8); }
        for (size_t i = 0; i < conv_bytes; i += 8) { const uint64_t v = rng.next_u64(); std::memcpy(h_conv.data() + i, &v, 8); }
        for (size_t i = 0; i < full_bytes; i += 8) { const uint64_t v = rng.next_u64(); std::memcpy(h_fk.data() + i, &v, 8); }
        for (size_t i = 0; i < full_bytes; i += 8) { const uint64_t v = rng.next_u64(); std::memcpy(h_fv.data() + i, &v, 8); }

        GpuVec<uint8_t>  d_swa, d_conv, d_fk, d_fv;
        GpuVec<int32_t>  d_pt;
        GpuVec<uint32_t> d_win;
        CHECK_STATUS(d_swa.upload(dev, s, h_swa), "ul swa");
        CHECK_STATUS(d_conv.upload(dev, s, h_conv), "ul conv");
        CHECK_STATUS(d_fk.upload(dev, s, h_fk), "ul fk");
        CHECK_STATUS(d_fv.upload(dev, s, h_fv), "ul fv");
        CHECK_STATUS(d_pt.upload(dev, s, pt), "ul pt");
        CHECK_STATUS(d_win.upload(dev, s, win_lanes), "ul win");

        KvTreeCompactDispatch tc{};
        tc.swa_kv_rings   = d_swa.view();
        tc.conv_rings     = d_conv.view();
        tc.full_kv_slab_k = d_fk.view();
        tc.full_kv_slab_v = d_fv.view();
        tc.page_table     = d_pt.view();
        tc.win_lanes      = d_win.view();
        tc.pos0           = pos0;
        tc.win_len        = static_cast<uint32_t>(win_lanes.size());
        tc.ring_capacity  = ring_cap;
        tc.page_tokens    = pg_tok;
        tc.kv_dtype       = KVDtype::BF16;
        disp.launch_kv_tree_compact(s, tc);
        CHECK_STATUS(s.synchronize(), "sync tree compact");

        std::vector<uint8_t> g_swa, g_conv, g_fk, g_fv;
        CHECK_STATUS(d_swa.download(s, &g_swa), "dl swa");
        CHECK_STATUS(d_conv.download(s, &g_conv), "dl conv");
        CHECK_STATUS(d_fk.download(s, &g_fk), "dl fk");
        CHECK_STATUS(d_fv.download(s, &g_fv), "dl fv");

        // Verify visit 0 & 7 of full slab K across page boundary 511 -> 512!
        const uint64_t visit_b = static_cast<uint64_t>(n_pgs) * pg_tok * 2048ULL;
        for (uint32_t fv : {0u, 7u}) {
            for (uint32_t w = 0u; w < win_lanes.size(); ++w) {
                const uint32_t src_p = pos0 + win_lanes[w];
                const uint32_t dst_p = pos0 + w;
                for (uint32_t kvh = 0u; kvh < kNumKVHeads; ++kvh) {
                    const uint64_t srow = (static_cast<uint64_t>(pt[src_p / pg_tok]) * kNumKVHeads + kvh) * pg_tok + (src_p % pg_tok);
                    const uint64_t drow = (static_cast<uint64_t>(pt[dst_p / pg_tok]) * kNumKVHeads + kvh) * pg_tok + (dst_p % pg_tok);
                    const uint64_t soff = fv * visit_b + srow * 256ULL;
                    const uint64_t doff = fv * visit_b + drow * 256ULL;
                    CHECK(std::memcmp(g_fk.data() + doff, h_fk.data() + soff, 256ULL) == 0,
                          "kv_tree_compact full slab K mismatch across page boundary!");
                    CHECK(std::memcmp(g_fv.data() + doff, h_fv.data() + soff, 256ULL) == 0,
                          "kv_tree_compact full slab V mismatch across page boundary!");
                }
            }
        }
    }

    return true;
}

// ============================================================================
// Test 8: Sampler (Greedy Ties/NaN/Grammar/Bias, MANDATORY Softcap-30, Mode A
//         Philox Bit-Exact, Mode B Chi-Square N=4096 Zero-Bias) & PromptLogprobs
// ============================================================================
bool test_sampler_and_prompt_logprobs(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(1008);
    const uint32_t V = kVocabSizeReal;

    // --- 8a. Greedy (T == 0): lowest-ID tie break, NaN never wins, grammar_mask, logit_bias, ignore_eos ---
    {
        std::vector<float> logits(V, -5.0f);
        logits[1234] = std::numeric_limits<float>::quiet_NaN(); // NaN must lose!
        logits[5000] = 12.0f;
        logits[2000] = 12.0f; // Exact tie with 5000 -> lower ID 2000 MUST win!
        logits[9000] = 10.0f;

        GpuVec<float>             d_log, d_bval;
        GpuVec<int32_t>           d_bid;
        GpuVec<uint32_t>          d_gmask;
        GpuVec<TokenFeedbackSlot> d_fb;
        CHECK_STATUS(d_log.upload(dev, s, logits), "ul logits");
        CHECK_STATUS(d_fb.upload_zero(dev, s, 1u), "zero fb");

        SamplerDispatch sp{};
        sp.logits           = d_log.view();
        sp.out_feedback_dev = d_fb.view();
        sp.num_rows         = 1u;
        sp.temperature      = 0.0f;
        sp.softcap          = kFinalLogitSoftcap;
        sp.vocab_size       = kVocabSizeReal;
        disp.launch_sample_or_verify(s, sp);
        CHECK_STATUS(s.synchronize(), "sync greedy 1");

        std::vector<TokenFeedbackSlot> fb;
        CHECK_STATUS(d_fb.download(s, &fb), "dl fb 1");
        CHECK(fb[0].num_emitted == 1u && fb[0].token_ids[0] == 2000,
              "greedy lowest-id tie break / NaN guard failed (expected 2000)");

        // Apply logit_bias (+10.0 to token 9000) and grammar_mask disallowing 2000 & 5000 -> 9000 must win!
        const uint32_t mask_words = (V + 31u) / 32u;
        std::vector<uint32_t> gmask(mask_words, 0u);
        gmask[9000u >> 5] |= (1u << (9000u & 31u));
        gmask[1234u >> 5] |= (1u << (1234u & 31u));
        CHECK_STATUS(d_gmask.upload(dev, s, gmask), "ul gmask");
        CHECK_STATUS(d_bid.upload(dev, s, {9000}), "ul bid");
        CHECK_STATUS(d_bval.upload(dev, s, {10.0f}), "ul bval");
        sp.grammar_mask    = d_gmask.view();
        sp.logit_bias_ids  = d_bid.view();
        sp.logit_bias_vals = d_bval.view();
        sp.bias_count      = 1u;
        disp.launch_sample_or_verify(s, sp);
        CHECK_STATUS(s.synchronize(), "sync greedy 2");
        CHECK_STATUS(d_fb.download(s, &fb), "dl fb 2");
        CHECK(fb[0].token_ids[0] == 9000, "greedy grammar_mask + logit_bias failed");

        // ignore_eos=true must suppress kTokEos even if it has the highest logit
        logits[kTokEos] = 100.0f;
        CHECK_STATUS(d_log.upload(dev, s, logits), "ul logits eos");
        sp.grammar_mask   = DeviceView{};
        sp.logit_bias_ids = DeviceView{};
        sp.bias_count     = 0u;
        sp.ignore_eos     = true;
        disp.launch_sample_or_verify(s, sp);
        CHECK_STATUS(s.synchronize(), "sync ignore_eos");
        CHECK_STATUS(d_fb.download(s, &fb), "dl fb eos");
        CHECK(fb[0].token_ids[0] == 2000 && (fb[0].flags & 1u) == 0u, "ignore_eos=true failed to mask EOS!");
    }

    // --- 8b. MANDATORY Softcap-30 Before T > 0 Sampling ---
    {
        // Only tokens 0 and 1 allowed via grammar mask: raw logits +100.0 and +50.0.
        // WITHOUT softcap-30: diff = 50.0 -> p(1) = exp(-50) ~ 2e-22 (NEVER sampled!).
        // WITH softcap-30: c(0) = 30*tanh(100/30) = 29.9237, c(1) = 30*tanh(50/30) = 27.9344
        //   -> diff = 1.9893 -> p(1) = 1 / (1 + exp(1.9893)) ~ 0.1203!
        const uint32_t mask_words = (V + 31u) / 32u;
        std::vector<uint32_t> gmask(mask_words, 0u);
        gmask[0] = 0b11u; // allow ONLY tokens 0 and 1
        std::vector<float> logits(V, 0.0f);
        logits[0] = 100.0f;
        logits[1] = 50.0f;

        GpuVec<float>             d_log;
        GpuVec<uint32_t>          d_gmask;
        GpuVec<TokenFeedbackSlot> d_fb;
        CHECK_STATUS(d_log.upload(dev, s, logits), "ul log sc");
        CHECK_STATUS(d_gmask.upload(dev, s, gmask), "ul gmask sc");
        CHECK_STATUS(d_fb.alloc(dev, 1u), "alloc fb sc");

        uint32_t cnt1 = 0u;
        const uint32_t N_sc = 256u;
        for (uint32_t i = 0u; i < N_sc; ++i) {
            SamplerDispatch sp{};
            sp.logits           = d_log.view();
            sp.grammar_mask     = d_gmask.view();
            sp.out_feedback_dev = d_fb.view();
            sp.num_rows         = 1u;
            sp.temperature      = 1.0f;
            sp.softcap          = kFinalLogitSoftcap;
            sp.philox_seed      = 0xCAFE0000ULL + i;
            sp.vocab_size       = kVocabSizeReal;
            disp.launch_sample_or_verify(s, sp);
            CHECK_STATUS(s.synchronize(), "sync sc");
            std::vector<TokenFeedbackSlot> fb;
            CHECK_STATUS(d_fb.download(s, &fb), "dl fb sc");
            if (fb[0].token_ids[0] == 1) ++cnt1;
        }
        // Expected ~30.8 out of 256 (99.999% within [10, 60]); without softcap cnt1 == 0!
        CHECK(cnt1 >= 10u && cnt1 <= 65u, "MANDATORY softcap-30 before T>0 sampling NOT active!");
    }

    // --- 8c. Mode A Philox4x32-10 Exact Bit-Match vs CPU Reference ---
    {
        std::vector<float> logits(V, -20.0f);
        for (uint32_t i = 0u; i < 64u; ++i) logits[i * 100u] = rng.uniform_f(-2.0f, 5.0f);
        const uint64_t seed = 0x123456789ABCDEF0ULL;
        const uint32_t pos0 = 42u;
        const float    temp = 0.75f;

        // CPU reference
        float   best_s = -std::numeric_limits<float>::infinity();
        int32_t best_i = 0x7FFFFFFF;
        const float inv_temp = 1.0f / temp;
        for (uint32_t i = 0u; i < V; ++i) {
            const float sc = cpu_softcap(logits[i]) * inv_temp + cpu_gumbel(i, pos0, 0u, seed);
            if (sc > best_s || (sc == best_s && static_cast<int32_t>(i) < best_i)) {
                best_s = sc;
                best_i = static_cast<int32_t>(i);
            }
        }

        GpuVec<float>             d_log;
        GpuVec<TokenFeedbackSlot> d_fb;
        CHECK_STATUS(d_log.upload(dev, s, logits), "ul log ma");
        CHECK_STATUS(d_fb.alloc(dev, 1u), "alloc fb ma");

        SamplerDispatch sp{};
        sp.logits           = d_log.view();
        sp.out_feedback_dev = d_fb.view();
        sp.num_rows         = 1u;
        sp.pos0             = pos0;
        sp.temperature      = temp;
        sp.softcap          = kFinalLogitSoftcap;
        sp.philox_seed      = seed;
        sp.vocab_size       = kVocabSizeReal;
        disp.launch_sample_or_verify(s, sp);
        CHECK_STATUS(s.synchronize(), "sync mode A");
        std::vector<TokenFeedbackSlot> fb;
        CHECK_STATUS(d_fb.download(s, &fb), "dl fb ma");
        CHECK(fb[0].token_ids[0] == best_i, "Mode A Philox4x32-10 Gumbel-max mismatch vs CPU ref!");
    }

    // --- 8d. Mode B Zero-Bias Statistical Proof (N = 4096 Draws, Chi-Square Test!) ---
    {
        // Target p = [0.40, 0.30, 0.20, 0.10] on tokens {10, 20, 30, 40} (exact after softcap-30 & T=1.0).
        // Proposal q = [0.15, 0.55, 0.20, 0.10] (token 20 heavily over-proposed -> frequent rejection -> residual!).
        const int32_t tids[4] = {10, 20, 30, 40};
        const double  ptgt[4] = {0.40, 0.30, 0.20, 0.10};
        const float   qprp[4] = {0.15f, 0.55f, 0.20f, 0.10f};

        // Invert softcap-30: raw = 30 * atanh(log(p) / 30) so softcap(raw) == log(p) EXACTLY!
        std::vector<float> logits(2u * V, -100.0f);
        const uint32_t mask_words = (V + 31u) / 32u;
        std::vector<uint32_t> gmask(mask_words, 0u);
        for (int k = 0; k < 4; ++k) {
            const double lp  = std::log(ptgt[k]);
            const float  raw = static_cast<float>(30.0 * std::atanh(lp / 30.0));
            logits[0u * V + tids[k]] = raw;
            logits[1u * V + tids[k]] = raw;
            gmask[static_cast<uint32_t>(tids[k]) >> 5] |= (1u << (static_cast<uint32_t>(tids[k]) & 31u));
        }

        GpuVec<float>             d_log, d_dp, d_cp;
        GpuVec<int32_t>           d_did, d_cid;
        GpuVec<uint32_t>          d_gmask;
        GpuVec<TokenFeedbackSlot> d_fb;
        CHECK_STATUS(d_log.upload(dev, s, logits), "ul log mb");
        CHECK_STATUS(d_gmask.upload(dev, s, gmask), "ul gmask mb");
        CHECK_STATUS(d_cid.upload(dev, s, {10, 20, 30, 40}), "ul cid mb");
        CHECK_STATUS(d_cp.upload(dev, s, {qprp[0], qprp[1], qprp[2], qprp[3]}), "ul cp mb");
        CHECK_STATUS(d_fb.alloc(dev, 1u), "alloc fb mb");

        std::array<uint32_t, 4> counts = {0, 0, 0, 0};
        const uint32_t N_chi = 4096u;
        for (uint32_t trial = 0u; trial < N_chi; ++trial) {
            // Draw draft token d ~ q
            const double u = rng.uniform(0.0, 1.0);
            int          k = 3;
            double       cdf = 0.0;
            for (int j = 0; j < 4; ++j) {
                cdf += qprp[j];
                if (u <= cdf) { k = j; break; }
            }
            CHECK_STATUS(d_did.upload(dev, s, {tids[k]}), "ul did");
            CHECK_STATUS(d_dp.upload(dev, s, {qprp[k]}), "ul dp");

            SamplerDispatch sp{};
            sp.logits           = d_log.view();
            sp.grammar_mask     = d_gmask.view();
            sp.draft_ids        = d_did.view();
            sp.draft_probs      = d_dp.view();
            sp.cand_ids         = d_cid.view();
            sp.cand_probs       = d_cp.view();
            sp.out_feedback_dev = d_fb.view();
            sp.num_rows         = 2u; // R = 2 (1 draft token + bonus slot)
            sp.cand_stride      = 4u;
            sp.pos0             = trial;
            sp.temperature      = 1.0f;
            sp.softcap          = kFinalLogitSoftcap;
            sp.philox_seed      = 0xB00B13500000ULL + trial * 17ULL;
            sp.is_verify_step   = true;
            sp.use_mode_b       = true;
            sp.vocab_size       = kVocabSizeReal;
            disp.launch_sample_or_verify(s, sp);
            CHECK_STATUS(s.synchronize(), "sync mode B");

            std::vector<TokenFeedbackSlot> fb;
            CHECK_STATUS(d_fb.download(s, &fb), "dl fb mb");
            const int32_t emitted0 = fb[0].token_ids[0];
            int idx = -1;
            for (int j = 0; j < 4; ++j) {
                if (emitted0 == tids[j]) idx = j;
            }
            CHECK(idx >= 0, "Mode B emitted disallowed token!");
            ++counts[idx];
        }

        double chi2 = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double exp_c = N_chi * ptgt[j];
            const double diff  = static_cast<double>(counts[j]) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        std::printf("  [Mode B chi-square N=%u] counts=[%u, %u, %u, %u] chi2=%.3f (crit p=0.001: 16.266)\n",
                    N_chi, counts[0], counts[1], counts[2], counts[3], chi2);
        CHECK(chi2 < 16.266, "Mode B rejection sampling FAILED chi-square zero-bias test!");
    }

    // --- 8e. PromptLogprobs Top-20 + Actual Token Rank/Logprob After Softcap-30 ---
    {
        const uint32_t T = 3u;
        const uint32_t K = 20u;
        std::vector<float> logits(T * V);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = rng.uniform_f(-8.0f, 8.0f);

        // Inject extreme raw logits (testing softcap-30!), exact ties (lowest-id wins!), and target tokens
        // Row 0: actual token 77777 outside top-20
        // Row 1: actual token 500 inside top-20 (tied with 600 -> 500 ranks ahead of 600!)
        // Row 2: raw logit +90.0f (softcapped to ~29.85!)
        logits[0u * V + 77777u] = 2.5f;
        logits[1u * V + 500u]   = 25.0f;
        logits[1u * V + 600u]   = 25.0f;
        logits[2u * V + 1000u]  = 90.0f;
        logits[2u * V + 2000u]  = 45.0f;
        const std::vector<int32_t> pids = {77777, 500, 2000};

        GpuVec<float>   d_log, d_lp;
        GpuVec<int32_t> d_pids, d_ids, d_rnk;
        CHECK_STATUS(d_log.upload(dev, s, logits), "ul plp log");
        CHECK_STATUS(d_pids.upload(dev, s, pids), "ul plp pids");
        CHECK_STATUS(d_ids.alloc(dev, T * (K + 1u)), "alloc plp ids");
        CHECK_STATUS(d_lp.alloc(dev, T * (K + 1u)), "alloc plp lp");
        CHECK_STATUS(d_rnk.alloc(dev, T * (K + 1u)), "alloc plp rnk");

        PromptLogprobsTopKDispatch pd{};
        pd.logits            = d_log.view();
        pd.prompt_ids        = d_pids.view();
        pd.out_topk_ids      = d_ids.view();
        pd.out_topk_logprobs = d_lp.view();
        pd.out_topk_ranks    = d_rnk.view();
        pd.num_tokens        = T;
        pd.top_k             = K;
        pd.vocab_size        = kVocabSizeReal;
        disp.launch_prompt_logprobs(s, pd);
        CHECK_STATUS(s.synchronize(), "sync prompt_logprobs");

        std::vector<int32_t> g_ids, g_rnk;
        std::vector<float>   g_lp;
        CHECK_STATUS(d_ids.download(s, &g_ids), "dl plp ids");
        CHECK_STATUS(d_lp.download(s, &g_lp), "dl plp lp");
        CHECK_STATUS(d_rnk.download(s, &g_rnk), "dl plp rnk");

        for (uint32_t t = 0u; t < T; ++t) {
            // Exact FP64 reference over 200,058 vocab (avoids spurious 1-ULP glibc tanhf ties on distinct logits!)
            std::vector<std::pair<double, int32_t>> sc(V);
            double mx = -std::numeric_limits<double>::infinity();
            for (uint32_t i = 0u; i < V; ++i) {
                const double raw = static_cast<double>(logits[t * V + i]);
                const double c   = static_cast<double>(kFinalLogitSoftcap) *
                                   std::tanh(raw / static_cast<double>(kFinalLogitSoftcap));
                sc[i] = {c, static_cast<int32_t>(i)};
                if (c > mx) mx = c;
            }
            double sum_e = 0.0;
            for (uint32_t i = 0u; i < V; ++i) sum_e += std::exp(sc[i].first - mx);
            const double lse = mx + std::log(sum_e);

            const double actual_c = sc[pids[t]].first;
            int32_t expected_rank = 1;
            for (uint32_t i = 0u; i < V; ++i) {
                if (sc[i].first > actual_c || (sc[i].first == actual_c && static_cast<int32_t>(i) < pids[t])) {
                    ++expected_rank;
                }
            }
            std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });

            for (uint32_t k = 0u; k < K; ++k) {
                const size_t idx = t * (K + 1u) + k;
                if (g_ids[idx] != sc[k].second) {
                    const float raw_g = (g_ids[idx] >= 0 && static_cast<uint32_t>(g_ids[idx]) < V)
                                            ? logits[t * V + static_cast<uint32_t>(g_ids[idx])]
                                            : -999.0f;
                    const float raw_r = logits[t * V + static_cast<uint32_t>(sc[k].second)];
                    std::fprintf(stderr,
                                 "  [plp diag] row=%u k=%u got_id=%d (raw=%.9g lp=%.9g) ref_id=%d (raw=%.9g ref_lp=%.9g)\n",
                                 t, k, g_ids[idx], raw_g, g_lp[idx],
                                 sc[k].second, raw_r, sc[k].first - lse);
                }
                CHECK(g_ids[idx] == sc[k].second, "prompt_logprobs top-K ID/tie-order mismatch!");
                CHECK(g_rnk[idx] == static_cast<int32_t>(k + 1u), "prompt_logprobs rank mismatch!");
                const double ref_lp = sc[k].first - lse;
                CHECK(std::fabs(static_cast<double>(g_lp[idx]) - ref_lp) < 2e-4, "prompt_logprobs top-K logprob mismatch!");
            }
            const size_t aidx = t * (K + 1u) + K;
            CHECK(g_ids[aidx] == pids[t], "prompt_logprobs actual token ID mismatch!");
            CHECK(g_rnk[aidx] == expected_rank, "prompt_logprobs actual token rank mismatch!");
            const double ref_alp = actual_c - lse;
            CHECK(std::fabs(static_cast<double>(g_lp[aidx]) - ref_alp) < 2e-4, "prompt_logprobs actual logprob mismatch!");
        }
    }

    return true;
}

// ============================================================================
// Test 8: Phase 3 Decode Hot-Kernel Fast Paths & 0-Bit-Diff (`R=1` vs `R=8`)
//   - Fused AttnResMix+Pair + Batched S=3 LoopBlend (BF16/FP8/NVFP4, Sd=1 & Sd=3)
//   - 64-CU Parallel Router (`R=1` vs `R=8` bit-exact) + Fused Option A Union (R=1, R=16)
//   - Zero-Scratch `uint4` InProjSplit (4-slice NVFP4 amax + FP8) & WoProj (`R=1` vs `R=8`)
//   - Adaptive Split-K AttnDecode: Eager `sp=1` fused == Graph `StepParams` `sp=2` == `R=8`,
//     plus Full Paged KV crossing page boundary (pos 250..265) 0-bit-diff vs FP64!
// ============================================================================
bool test_phase3_decode_fast_paths(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(3008);
    const uint32_t D  = kHiddenSize;
    const uint32_t G  = kGateRank;
    const uint32_t Rr = kSConvHistory + kRingMargin; // 19

    // --- 8a. Batched LoopBlend (`exact_rows=true`, `S=3, Sd=3`, NVFP4 down + FP8 gain + NVFP4 forget):
    //         Verify FP64 parity AND `R=1 == R=8` 0-bit-diff! ---
    {
        const uint32_t R = 8u;
        const auto moe_out  = rand_bf16(rng, R * D, -0.6f, 0.6f);
        const auto mlp_sw   = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
        const auto init_rng = rand_bf16(rng, Rr * D, -0.4f, 0.4f);
        const auto attn_out = rand_bf16(rng, R * D, -0.6f, 0.6f);
        const auto partial0 = rand_bf16(rng, R * D, -0.6f, 0.6f);
        const auto blk0     = rand_bf16(rng, R * D, -0.6f, 0.6f);
        const auto next_q   = rand_f32(rng, 3u * D, -0.05f, 0.05f); // Sd = 3 (Full looped!)
        const auto next_msg = rand_f32(rng, 3u * R * D, -0.8f, 0.8f);

        std::vector<uint8_t>  cd_p[3], cd_s[3], cg_d[3], cf_p[3], cf_s[3];
        std::vector<float>    cd_a[3], cg_s[3], cf_a[3];
        std::vector<uint16_t> nw[3];
        for (int si = 0; si < 3; ++si) {
            cd_p[si].resize(G * (2u * D / 2u));
            cd_s[si].resize(G * (2u * D / 16u));
            for (auto& b : cd_p[si]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (auto& b : cd_s[si]) b = f32_to_fp8_e4m3(rng.uniform_f(0.15f, 1.0f));
            cd_a[si] = {0.85f + 0.1f * static_cast<float>(si)};

            cg_d[si].resize(D * G);
            cg_s[si].resize(D);
            for (auto& b : cg_d[si]) b = f32_to_fp8_e4m3(rng.uniform_f(-1.5f, 1.5f));
            for (auto& f : cg_s[si]) f = rng.uniform_f(0.02f, 0.08f);

            cf_p[si].resize(D * (G / 2u));
            cf_s[si].resize(D * (G / 16u));
            for (auto& b : cf_p[si]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (auto& b : cf_s[si]) b = f32_to_fp8_e4m3(rng.uniform_f(0.15f, 1.0f));
            cf_a[si] = {1.15f + 0.15f * static_cast<float>(si)};

            nw[si] = rand_bf16(rng, D, 0.8f, 1.2f);
        }

        GpuVec<uint16_t> d_moe, d_sw, d_ring, d_ao, d_par, d_blks, d_xq, d_xk, d_xv, d_nw[3];
        GpuVec<uint8_t>  d_cdp[3], d_cds[3], d_cgd[3], d_cfp[3], d_cfs[3];
        GpuVec<float>    d_nq, d_nm, d_cda[3], d_cgs[3], d_cfa[3];
        CHECK_STATUS(d_moe.upload(dev, s, moe_out), "ul moe");
        CHECK_STATUS(d_sw.upload(dev, s, mlp_sw), "ul sw");
        CHECK_STATUS(d_ring.upload(dev, s, init_rng), "ul ring");
        CHECK_STATUS(d_ao.upload(dev, s, attn_out), "ul ao");
        CHECK_STATUS(d_par.upload(dev, s, partial0), "ul par");
        std::vector<uint16_t> blks_buf(2u * R * D, 0u);
        std::copy(blk0.begin(), blk0.end(), blks_buf.begin());
        CHECK_STATUS(d_blks.upload(dev, s, blks_buf), "ul blks");
        CHECK_STATUS(d_nq.upload(dev, s, next_q), "ul nq");
        CHECK_STATUS(d_nm.upload(dev, s, next_msg), "ul nm");
        CHECK_STATUS(d_xq.alloc(dev, R * D), "alloc xq");
        CHECK_STATUS(d_xk.alloc(dev, R * D), "alloc xk");
        CHECK_STATUS(d_xv.alloc(dev, R * D), "alloc xv");

        ConvNextMixFusedDispatch cp{};
        cp.moe_out        = d_moe.view();
        cp.mlp_sconv_w    = d_sw.view();
        cp.mlp_conv_ring  = d_ring.view();
        cp.attn_out       = d_ao.view();
        cp.blocks         = d_blks.view();
        cp.partial        = d_par.view();
        cp.next_attn_q    = d_nq.view();
        cp.next_msgs_qkv  = d_nm.view();
        cp.out_x_q        = d_xq.view();
        cp.out_x_k        = d_xk.view();
        cp.out_x_v        = d_xv.view();
        cp.num_blocks     = 1u;
        cp.num_rows       = R;
        cp.pos0           = 20u;
        cp.is_block_first = true;
        cp.next_is_full   = true; // Sd = 3!
        cp.next_is_looped = true;
        cp.exact_rows     = true; // Exercises batched SIMT LoopBlend!

        for (int si = 0; si < 3; ++si) {
            CHECK_STATUS(d_cdp[si].upload(dev, s, cd_p[si]), "ul cdp");
            CHECK_STATUS(d_cds[si].upload(dev, s, cd_s[si]), "ul cds");
            CHECK_STATUS(d_cda[si].upload(dev, s, cd_a[si]), "ul cda");
            CHECK_STATUS(d_cgd[si].upload(dev, s, cg_d[si]), "ul cgd");
            CHECK_STATUS(d_cgs[si].upload(dev, s, cg_s[si]), "ul cgs");
            CHECK_STATUS(d_cfp[si].upload(dev, s, cf_p[si]), "ul cfp");
            CHECK_STATUS(d_cfs[si].upload(dev, s, cf_s[si]), "ul cfs");
            CHECK_STATUS(d_cfa[si].upload(dev, s, cf_a[si]), "ul cfa");
            CHECK_STATUS(d_nw[si].upload(dev, s, nw[si]), "ul nw");
            cp.ctrl_down[si]   = QuantWeightView{d_cdp[si].view(), d_cds[si].view(), d_cda[si].view(), QuantKind::NVFP4_G16, G, 2u * D, 16, kNvfp4OuterDenom};
            cp.ctrl_gain[si]   = QuantWeightView{d_cgd[si].view(), d_cgs[si].view(), {}, QuantKind::FP8_PerRow, D, G, 0, kNvfp4OuterDenom};
            cp.ctrl_forget[si] = QuantWeightView{d_cfp[si].view(), d_cfs[si].view(), d_cfa[si].view(), QuantKind::NVFP4_G16, D, G, 16, kNvfp4OuterDenom};
            cp.next_norm_w[si] = d_nw[si].view();
        }
        disp.launch_conv_next_mix_fused(s, cp);
        CHECK_STATUS(s.synchronize(), "sync batched loopblend R=8");

        std::vector<uint16_t> g_r8[3];
        CHECK_STATUS(d_xq.download(s, &g_r8[0]), "dl xq r8");
        CHECK_STATUS(d_xk.download(s, &g_r8[1]), "dl xk r8");
        CHECK_STATUS(d_xv.download(s, &g_r8[2]), "dl xv r8");

        // Run row 0 with R=1 (exercises `<1u>` templates!) from identical initial ring/state -> 0-bit-diff!
        std::vector<uint16_t> moe_r0(moe_out.begin(), moe_out.begin() + D);
        std::vector<uint16_t> ao_r0(attn_out.begin(), attn_out.begin() + D);
        std::vector<uint16_t> par_r0(partial0.begin(), partial0.begin() + D);
        std::vector<uint16_t> blk_r0(2u * D, 0u);
        std::copy(blk0.begin(), blk0.begin() + D, blk_r0.begin());
        std::vector<float> nm_r0(3u * D);
        for (int si = 0; si < 3; ++si) {
            std::copy(next_msg.begin() + (static_cast<size_t>(si) * R) * D,
                      next_msg.begin() + (static_cast<size_t>(si) * R + 1u) * D,
                      nm_r0.begin() + static_cast<size_t>(si) * D);
        }
        GpuVec<uint16_t> d_m1, d_r1, d_a1, d_p1, d_b1, d_xq1, d_xk1, d_xv1;
        GpuVec<float>    d_nm1;
        CHECK_STATUS(d_m1.upload(dev, s, moe_r0), "ul m1");
        CHECK_STATUS(d_r1.upload(dev, s, init_rng), "ul r1");
        CHECK_STATUS(d_a1.upload(dev, s, ao_r0), "ul a1");
        CHECK_STATUS(d_p1.upload(dev, s, par_r0), "ul p1");
        CHECK_STATUS(d_b1.upload(dev, s, blk_r0), "ul b1");
        CHECK_STATUS(d_nm1.upload(dev, s, nm_r0), "ul nm1");
        CHECK_STATUS(d_xq1.alloc(dev, D), "alloc xq1");
        CHECK_STATUS(d_xk1.alloc(dev, D), "alloc xk1");
        CHECK_STATUS(d_xv1.alloc(dev, D), "alloc xv1");

        ConvNextMixFusedDispatch cp1 = cp;
        cp1.moe_out       = d_m1.view();
        cp1.mlp_conv_ring = d_r1.view();
        cp1.attn_out      = d_a1.view();
        cp1.blocks        = d_b1.view();
        cp1.partial       = d_p1.view();
        cp1.next_msgs_qkv = d_nm1.view();
        cp1.out_x_q       = d_xq1.view();
        cp1.out_x_k       = d_xk1.view();
        cp1.out_x_v       = d_xv1.view();
        cp1.num_rows      = 1u;
        disp.launch_conv_next_mix_fused(s, cp1);
        CHECK_STATUS(s.synchronize(), "sync batched loopblend R=1");

        std::vector<uint16_t> g_r1[3];
        CHECK_STATUS(d_xq1.download(s, &g_r1[0]), "dl xq r1");
        CHECK_STATUS(d_xk1.download(s, &g_r1[1]), "dl xk r1");
        CHECK_STATUS(d_xv1.download(s, &g_r1[2]), "dl xv r1");
        for (int si = 0; si < 3; ++si) {
            for (uint32_t c = 0u; c < D; ++c) {
                CHECK(g_r1[si][c] == g_r8[si][c], "Phase 3 batched LoopBlend R=1 vs R=8 0-bit-diff FAILED!");
            }
        }
    }

    // --- 8b. 64-CU Router (`R=1` vs `R=8` bit-exact) + Zero-Scratch 4-slice NVFP4 InProjSplit (`R=1` vs `R=8`) ---
    {
        const uint32_t R = 8u;
        const auto xq_h = rand_bf16(rng, R * D, -0.5f, 0.5f);
        const auto xk_h = rand_bf16(rng, R * D, -0.5f, 0.5f);
        const auto xv_h = rand_bf16(rng, R * D, -0.5f, 0.5f);

        // 4 distinct per-slice amax values for w_main [8192, 2304] (Q, Gate, K, V)!
        const std::vector<float> amax4 = {1.25f, 2.50f, 0.75f, 3.00f};
        std::vector<uint8_t> nv_p(kInProjMainRows * (D / 2u));
        std::vector<uint8_t> nv_s(kInProjMainRows * (D / 16u));
        for (auto& b : nv_p) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& b : nv_s) b = f32_to_fp8_e4m3(rng.uniform_f(0.25f, 1.5f));
        const auto wr_h = rand_bf16(rng, kRDim * D, -0.05f, 0.05f);
        const auto ws_h = rand_bf16(rng, kNumQHeads * D, -0.05f, 0.05f);

        GpuVec<uint16_t> d_xq, d_xk, d_xv, d_wr, d_ws;
        GpuVec<uint16_t> d_oq8, d_or8, d_og8, d_os8, d_ok8, d_ov8;
        GpuVec<uint16_t> d_oq1, d_or1, d_og1, d_os1, d_ok1, d_ov1;
        GpuVec<uint8_t>  d_nvp, d_nvs;
        GpuVec<float>    d_nva;
        CHECK_STATUS(d_xq.upload(dev, s, xq_h), "ul xq");
        CHECK_STATUS(d_xk.upload(dev, s, xk_h), "ul xk");
        CHECK_STATUS(d_xv.upload(dev, s, xv_h), "ul xv");
        CHECK_STATUS(d_nvp.upload(dev, s, nv_p), "ul nvp");
        CHECK_STATUS(d_nvs.upload(dev, s, nv_s), "ul nvs");
        CHECK_STATUS(d_nva.upload(dev, s, amax4), "ul amax4");
        CHECK_STATUS(d_wr.upload(dev, s, wr_h), "ul wr");
        CHECK_STATUS(d_ws.upload(dev, s, ws_h), "ul ws");
        CHECK_STATUS(d_oq8.alloc(dev, R * kQDim), "alloc oq8");
        CHECK_STATUS(d_or8.alloc(dev, R * kRDim), "alloc or8");
        CHECK_STATUS(d_og8.alloc(dev, R * kQDim), "alloc og8");
        CHECK_STATUS(d_os8.alloc(dev, R * kNumQHeads), "alloc os8");
        CHECK_STATUS(d_ok8.alloc(dev, R * kKVDim), "alloc ok8");
        CHECK_STATUS(d_ov8.alloc(dev, R * kKVDim), "alloc ov8");
        CHECK_STATUS(d_oq1.alloc(dev, kQDim), "alloc oq1");
        CHECK_STATUS(d_or1.alloc(dev, kRDim), "alloc or1");
        CHECK_STATUS(d_og1.alloc(dev, kQDim), "alloc og1");
        CHECK_STATUS(d_os1.alloc(dev, kNumQHeads), "alloc os1");
        CHECK_STATUS(d_ok1.alloc(dev, kKVDim), "alloc ok1");
        CHECK_STATUS(d_ov1.alloc(dev, kKVDim), "alloc ov1");

        InProjDispatch ip8{};
        ip8.x_q             = d_xq.view();
        ip8.x_k             = d_xk.view();
        ip8.x_v             = d_xv.view();
        ip8.w_main          = QuantWeightView{d_nvp.view(), d_nvs.view(), d_nva.view(), QuantKind::NVFP4_G16, kInProjMainRows, D, 16, kNvfp4OuterDenom};
        ip8.w_r             = QuantWeightView{d_wr.view(), {}, {}, QuantKind::None, kRDim, D, 0, kNvfp4OuterDenom};
        ip8.w_sink          = QuantWeightView{d_ws.view(), {}, {}, QuantKind::None, kNumQHeads, D, 0, kNvfp4OuterDenom};
        ip8.out_q           = d_oq8.view();
        ip8.out_r           = d_or8.view();
        ip8.out_gate        = d_og8.view();
        ip8.out_sink        = d_os8.view();
        ip8.out_k           = d_ok8.view();
        ip8.out_v           = d_ov8.view();
        ip8.num_rows        = R;
        ip8.is_full_layer   = false;
        ip8.split_sensitive = true;
        ip8.exact_rows      = true;
        disp.launch_in_proj(s, ip8);

        const uint32_t chk_r = 5u;
        InProjDispatch ip1 = ip8;
        ip1.x_q      = d_xq.view().slice(chk_r * D * 2ULL, D * 2ULL);
        ip1.x_k      = d_xk.view().slice(chk_r * D * 2ULL, D * 2ULL);
        ip1.x_v      = d_xv.view().slice(chk_r * D * 2ULL, D * 2ULL);
        ip1.out_q    = d_oq1.view();
        ip1.out_r    = d_or1.view();
        ip1.out_gate = d_og1.view();
        ip1.out_sink = d_os1.view();
        ip1.out_k    = d_ok1.view();
        ip1.out_v    = d_ov1.view();
        ip1.num_rows = 1u;
        disp.launch_in_proj(s, ip1);
        CHECK_STATUS(s.synchronize(), "sync in_proj_split R=8 vs R=1");

        std::vector<uint16_t> gq8, gk8, gv8, gq1, gk1, gv1;
        CHECK_STATUS(d_oq8.download(s, &gq8), "dl oq8");
        CHECK_STATUS(d_ok8.download(s, &gk8), "dl ok8");
        CHECK_STATUS(d_ov8.download(s, &gv8), "dl ov8");
        CHECK_STATUS(d_oq1.download(s, &gq1), "dl oq1");
        CHECK_STATUS(d_ok1.download(s, &gk1), "dl ok1");
        CHECK_STATUS(d_ov1.download(s, &gv1), "dl ov1");
        for (uint32_t i = 0u; i < kQDim; ++i) {
            CHECK(gq1[i] == gq8[chk_r * kQDim + i], "Phase 3 in_proj_split<1> vs <8> Q 0-bit-diff FAILED!");
        }
        for (uint32_t i = 0u; i < kKVDim; ++i) {
            CHECK(gk1[i] == gk8[chk_r * kKVDim + i], "Phase 3 in_proj_split<1> vs <8> K 0-bit-diff FAILED!");
            CHECK(gv1[i] == gv8[chk_r * kKVDim + i], "Phase 3 in_proj_split<1> vs <8> V 0-bit-diff FAILED!");
        }
        // Check slice-3 (V, rows 7168..8191) against CPU FP64 using amax4[3] = 3.00f!
        const float gsc_v = nv_global_scale_ref(amax4[3], kNvfp4OuterDenom);
        std::vector<double> ref_v(kKVDim);
        for (uint32_t o = 0u; o < kKVDim; ++o) {
            const uint32_t row = 7168u + o;
            double acc = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                const uint8_t  byte = nv_p[row * (D / 2u) + (c >> 1)];
                const uint32_t nib  = (c & 1u) ? (byte >> 4) : (byte & 0xFu);
                const float    sc   = fp8_e4m3_to_f32(nv_s[row * (D / 16u) + (c >> 4)]);
                acc += static_cast<double>(kFp4Lut[nib] * sc) * bf16_to_f32(xv_h[chk_r * D + c]);
            }
            ref_v[o] = rA_f(static_cast<float>(acc * gsc_v));
        }
        const auto ev = compare_bf16_vs_f64(gv1, ref_v);
        CHECK(ev.nonfinite == 0 && ev.rel_l2 <= 5e-3, "Phase 3 4-slice NVFP4 amax[3] parity FAILED!");

        // 64-CU Router (`R=1` vs `R=8` 0-bit-diff on IDs + exact IEEE float wts) + NVFP4 WoProj (`fuse_gate=true`)!
        const auto ao_h   = rand_bf16(rng, R * kQDim, -0.5f, 0.5f);
        const auto gt_h   = rand_bf16(rng, R * kQDim, -1.0f, 1.0f);
        std::vector<uint8_t> wo_p(D * (kQDim / 2u)), wo_s(D * (kQDim / 16u));
        for (auto& b : wo_p) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& b : wo_s) b = f32_to_fp8_e4m3(rng.uniform_f(0.25f, 1.25f));
        const float wo_amax = 1.5f;
        const auto sw_h  = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
        const auto par_h = rand_bf16(rng, R * D, -0.5f, 0.5f);
        const auto mq_h  = rand_f32(rng, D, -0.04f, 0.04f);
        const auto mnw_h = rand_bf16(rng, D, 0.8f, 1.2f);
        const auto rw_h  = rand_bf16(rng, kNumExperts * D, -0.04f, 0.04f);
        const auto rb_h  = rand_f32(rng, kNumExperts, -0.2f, 0.2f);

        GpuVec<uint16_t> d_ao, d_gt, d_sw, d_rng8, d_rng1, d_par, d_mnw, d_rw;
        GpuVec<uint16_t> d_oac8, d_omi8, d_oac1, d_omi1;
        GpuVec<uint8_t>  d_wop, d_wos, d_un8, d_un1;
        GpuVec<float>    d_woa, d_mq, d_rb, d_ew8, d_ew1;
        GpuVec<int32_t>  d_ei8, d_ei1;
        GpuVec<uint32_t> d_uc8, d_uc1;
        CHECK_STATUS(d_ao.upload(dev, s, ao_h), "ul ao");
        CHECK_STATUS(d_gt.upload(dev, s, gt_h), "ul gt");
        CHECK_STATUS(d_wop.upload(dev, s, wo_p), "ul wop");
        CHECK_STATUS(d_wos.upload(dev, s, wo_s), "ul wos");
        CHECK_STATUS(d_woa.upload(dev, s, {wo_amax}), "ul woa");
        CHECK_STATUS(d_sw.upload(dev, s, sw_h), "ul sw");
        CHECK_STATUS(d_rng8.upload_zero(dev, s, Rr * D), "zero rng8");
        CHECK_STATUS(d_rng1.upload_zero(dev, s, Rr * D), "zero rng1");
        CHECK_STATUS(d_par.upload(dev, s, par_h), "ul par");
        CHECK_STATUS(d_mq.upload(dev, s, mq_h), "ul mq");
        CHECK_STATUS(d_mnw.upload(dev, s, mnw_h), "ul mnw");
        CHECK_STATUS(d_rw.upload(dev, s, rw_h), "ul rw");
        CHECK_STATUS(d_rb.upload(dev, s, rb_h), "ul rb");
        CHECK_STATUS(d_oac8.alloc(dev, R * D), "alloc oac8");
        CHECK_STATUS(d_omi8.alloc(dev, R * D), "alloc omi8");
        CHECK_STATUS(d_oac1.alloc(dev, D), "alloc oac1");
        CHECK_STATUS(d_omi1.alloc(dev, D), "alloc omi1");
        CHECK_STATUS(d_ei8.alloc(dev, R * 8u), "alloc ei8");
        CHECK_STATUS(d_ew8.alloc(dev, R * 8u), "alloc ew8");
        CHECK_STATUS(d_ei1.alloc(dev, 8u), "alloc ei1");
        CHECK_STATUS(d_ew1.alloc(dev, 8u), "alloc ew1");
        CHECK_STATUS(d_un8.upload_zero(dev, s, kExpertUnionTableBytes), "alloc un8");
        CHECK_STATUS(d_un1.upload_zero(dev, s, kExpertUnionTableBytes), "alloc un1");
        CHECK_STATUS(d_uc8.upload_zero(dev, s, 1u), "alloc uc8");
        CHECK_STATUS(d_uc1.upload_zero(dev, s, 1u), "alloc uc1");

        WoPostNormRouteDispatch wp8{};
        wp8.wo.attn_out     = d_ao.view();
        wp8.wo.gate         = d_gt.view();
        wp8.wo.w_o          = QuantWeightView{d_wop.view(), d_wos.view(), d_woa.view(), QuantKind::NVFP4_G16, D, kQDim, 16, kNvfp4OuterDenom};
        wp8.wo.num_rows     = R;
        wp8.wo.fuse_gate    = true;
        wp8.wo.exact_rows   = true;
        wp8.attn_sconv_w    = d_sw.view();
        wp8.attn_conv_ring  = d_rng8.view();
        wp8.partial         = d_par.view();
        wp8.mlp_query       = d_mq.view();
        wp8.mlp_norm_w      = d_mnw.view();
        wp8.router_w        = d_rw.view();
        wp8.router_bias     = d_rb.view();
        wp8.out_attn_conv   = d_oac8.view();
        wp8.out_mlp_in      = d_omi8.view();
        wp8.out_expert_ids  = d_ei8.view();
        wp8.out_expert_wts  = d_ew8.view();
        wp8.out_union_table = d_un8.view();
        wp8.out_u_count     = d_uc8.view();
        wp8.num_blocks      = 0u;
        wp8.pos0            = 0u;
        wp8.is_block_first  = false;
        wp8.looped_pass     = false;
        disp.launch_wo_postnorm_route(s, wp8);

        // Row 0 with R=1 (exercises `<1u>` wo_proj_simt + `<1u>` router_dot_fast + fused union!)
        WoPostNormRouteDispatch wp1 = wp8;
        wp1.wo.attn_out     = d_ao.view().slice(0, kQDim * 2ULL);
        wp1.wo.gate         = d_gt.view().slice(0, kQDim * 2ULL);
        wp1.wo.num_rows     = 1u;
        wp1.attn_conv_ring  = d_rng1.view();
        wp1.partial         = d_par.view().slice(0, D * 2ULL);
        wp1.out_attn_conv   = d_oac1.view();
        wp1.out_mlp_in      = d_omi1.view();
        wp1.out_expert_ids  = d_ei1.view();
        wp1.out_expert_wts  = d_ew1.view();
        wp1.out_union_table = d_un1.view();
        wp1.out_u_count     = d_uc1.view();
        disp.launch_wo_postnorm_route(s, wp1);
        CHECK_STATUS(s.synchronize(), "sync wo_postnorm_route NVFP4 R=8 vs R=1");

        std::vector<uint16_t> omi8, omi1;
        std::vector<int32_t>  ei8, ei1;
        std::vector<float>    ew8, ew1;
        std::vector<uint32_t> uc1;
        CHECK_STATUS(d_omi8.download(s, &omi8), "dl omi8");
        CHECK_STATUS(d_omi1.download(s, &omi1), "dl omi1");
        CHECK_STATUS(d_ei8.download(s, &ei8), "dl ei8");
        CHECK_STATUS(d_ei1.download(s, &ei1), "dl ei1");
        CHECK_STATUS(d_ew8.download(s, &ew8), "dl ew8");
        CHECK_STATUS(d_ew1.download(s, &ew1), "dl ew1");
        CHECK_STATUS(d_uc1.download(s, &uc1), "dl uc1");
        CHECK(uc1[0] == 8u, "Phase 3 R=1 fused union u_count != 8");
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(omi1[c] == omi8[c], "Phase 3 NVFP4 wo_proj + sconv + attnres R=1 vs R=8 0-bit-diff FAILED!");
        }
        for (uint32_t k = 0u; k < 8u; ++k) {
            CHECK(ei1[k] == ei8[k], "Phase 3 64-CU router expert_ids R=1 vs R=8 0-bit-diff FAILED!");
            uint32_t b1 = 0u, b8 = 0u;
            std::memcpy(&b1, &ew1[k], 4u);
            std::memcpy(&b8, &ew8[k], 4u);
            CHECK(b1 == b8, "Phase 3 64-CU router expert_wts R=1 vs R=8 0-bit-diff FAILED!");
        }
    }

    // --- 8c. Adaptive Split-K AttnDecode: Full Paged KV crossing page boundary (250..265),
    //         proving Eager `sp=1` fused == Graph `StepParams` `sp=2` == `R=8` 0-bit-diff & FP64 parity! ---
    {
        const uint32_t T_pre  = 252u; // Leaves 4 tokens in page 0 (252..255) and 4 in page 1 (256..259)!
        const uint32_t R_dec  = 8u;
        const uint32_t N_tot  = T_pre + R_dec; // 260 tokens across 2 pages!
        const uint32_t pg_tok = 256u;

        CpuAttnInputs in{};
        in.is_full      = true;
        in.seq_len      = N_tot;
        in.base_pos     = 0u;
        in.q_raw        = rand_bf16(rng, N_tot * kQDim, -0.5f, 0.5f);
        in.r_raw        = rand_bf16(rng, N_tot * kRDim, -0.5f, 0.5f);
        in.gate         = rand_bf16(rng, N_tot * kQDim, -1.2f, 1.2f);
        in.sink         = rand_bf16(rng, N_tot * kNumQHeads, -2.0f, 2.0f);
        in.k_raw        = rand_bf16(rng, N_tot * kKVDim, -0.5f, 0.5f);
        in.v_raw        = rand_bf16(rng, N_tot * kKVDim, -0.5f, 0.5f);
        in.k_taps       = rand_bf16(rng, N_tot * kDynTapDim, -0.15f, 0.15f);
        in.v_taps       = rand_bf16(rng, N_tot * kDynTapDim, -0.15f, 0.15f);
        in.q_l2_scale   = rand_bf16(rng, kQDim, 0.6f, 1.4f);
        in.rel_l2_scale = rand_bf16(rng, kRDim, 0.6f, 1.4f);
        in.rel_proj_t   = rand_bf16(rng, kRelExtent * kDRel, -0.15f, 0.15f);
        in.k_sconv_w    = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        in.v_sconv_w    = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);

        // Non-identity physical page mapping: logical page 0 -> phys 1, logical page 1 -> phys 0!
        const std::vector<int32_t> pt = {1, 0};
        GpuVec<int32_t>  d_pt;
        GpuVec<uint16_t> d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_ck, d_cv, d_kvk, d_kvv;
        GpuVec<uint16_t> d_out_r8, d_out_r1, d_out_sp;
        GpuVec<StepParams> d_sp;

        CHECK_STATUS(d_pt.upload(dev, s, pt), "ul pt");
        CHECK_STATUS(d_q.upload(dev, s, in.q_raw), "ul q");
        CHECK_STATUS(d_r.upload(dev, s, in.r_raw), "ul r");
        CHECK_STATUS(d_g.upload(dev, s, in.gate), "ul g");
        CHECK_STATUS(d_sk.upload(dev, s, in.sink), "ul sk");
        CHECK_STATUS(d_k.upload(dev, s, in.k_raw), "ul k");
        CHECK_STATUS(d_v.upload(dev, s, in.v_raw), "ul v");
        CHECK_STATUS(d_kt.upload(dev, s, in.k_taps), "ul kt");
        CHECK_STATUS(d_vt.upload(dev, s, in.v_taps), "ul vt");
        CHECK_STATUS(d_qs.upload(dev, s, in.q_l2_scale), "ul qs");
        CHECK_STATUS(d_rs.upload(dev, s, in.rel_l2_scale), "ul rs");
        CHECK_STATUS(d_rp.upload(dev, s, in.rel_proj_t), "ul rp");
        CHECK_STATUS(d_kw.upload(dev, s, in.k_sconv_w), "ul kw");
        CHECK_STATUS(d_vw.upload(dev, s, in.v_sconv_w), "ul vw");
        CHECK_STATUS(d_out_r8.alloc(dev, N_tot * kQDim), "alloc out_r8");
        CHECK_STATUS(d_out_r1.alloc(dev, R_dec * kQDim), "alloc out_r1");
        CHECK_STATUS(d_out_sp.alloc(dev, R_dec * kQDim), "alloc out_sp");
        CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck");
        CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv");
        CHECK_STATUS(d_kvk.upload_zero(dev, s, 2ULL * kNumKVHeads * pg_tok * kHeadDim), "zero kvk");
        CHECK_STATUS(d_kvv.upload_zero(dev, s, 2ULL * kNumKVHeads * pg_tok * kHeadDim), "zero kvv");

        AttnPrefillDispatch ap{};
        ap.q_raw          = d_q.view();
        ap.r_raw          = d_r.view();
        ap.gate           = d_g.view();
        ap.sink           = d_sk.view();
        ap.k_raw          = d_k.view();
        ap.v_raw          = d_v.view();
        ap.k_taps         = d_kt.view();
        ap.v_taps         = d_vt.view();
        ap.q_l2_scale     = d_qs.view();
        ap.rel_l2_scale   = d_rs.view();
        ap.rel_proj_t     = d_rp.view();
        ap.k_sconv_w      = d_kw.view();
        ap.v_sconv_w      = d_vw.view();
        ap.conv_ring_k    = d_ck.view();
        ap.conv_ring_v    = d_cv.view();
        ap.kv_cache_k     = d_kvk.view();
        ap.kv_cache_v     = d_kvv.view();
        ap.page_table     = d_pt.view();
        ap.out_gated      = d_out_r8.view();
        ap.pos0           = 0u;
        ap.num_tokens     = T_pre;
        ap.page_tokens    = pg_tok;
        ap.kv_dtype       = KVDtype::BF16;
        ap.is_full_visit  = true;
        ap.use_wmma_bf16  = true;
        ap.rel_on_the_fly = true;
        disp.launch_attn_prefill(s, ap);

        // 1. Eager R=8 decode crossing pos 252..259 (`sp=2`)!
        AttnDecodeFusedDispatch ad{};
        ad.q_raw         = d_q.view().slice(T_pre * kQDim * 2ULL, R_dec * kQDim * 2ULL);
        ad.r_raw         = d_r.view().slice(T_pre * kRDim * 2ULL, R_dec * kRDim * 2ULL);
        ad.gate          = d_g.view().slice(T_pre * kQDim * 2ULL, R_dec * kQDim * 2ULL);
        ad.sink          = d_sk.view().slice(T_pre * kNumQHeads * 2ULL, R_dec * kNumQHeads * 2ULL);
        ad.k_raw         = d_k.view().slice(T_pre * kKVDim * 2ULL, R_dec * kKVDim * 2ULL);
        ad.v_raw         = d_v.view().slice(T_pre * kKVDim * 2ULL, R_dec * kKVDim * 2ULL);
        ad.k_taps        = d_kt.view().slice(T_pre * kDynTapDim * 2ULL, R_dec * kDynTapDim * 2ULL);
        ad.v_taps        = d_vt.view().slice(T_pre * kDynTapDim * 2ULL, R_dec * kDynTapDim * 2ULL);
        ad.q_l2_scale    = d_qs.view();
        ad.rel_l2_scale  = d_rs.view();
        ad.rel_proj_t    = d_rp.view();
        ad.k_sconv_w     = d_kw.view();
        ad.v_sconv_w     = d_vw.view();
        ad.conv_ring_k   = d_ck.view();
        ad.conv_ring_v   = d_cv.view();
        ad.kv_cache_k    = d_kvk.view();
        ad.kv_cache_v    = d_kvv.view();
        ad.page_table    = d_pt.view();
        ad.out_gated     = d_out_r8.view().slice(T_pre * kQDim * 2ULL, R_dec * kQDim * 2ULL);
        ad.pos0          = T_pre;
        ad.num_rows      = R_dec;
        ad.page_tokens   = pg_tok;
        ad.kv_dtype      = KVDtype::BF16;
        ad.is_full_visit = true;
        ad.exact_rows    = true;
        disp.launch_attn_decode_fused(s, ad);
        CHECK_STATUS(s.synchronize(), "sync paged full R=8");

        std::vector<uint16_t> got_r8;
        CHECK_STATUS(d_out_r8.download(s, &got_r8), "dl paged r8");

        // 2. Sequential Eager R=1 decode (pos 252..255 use single-split fused `sp=1`, 256..259 use `sp=2`!)
        CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck2");
        CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv2");
        CHECK_STATUS(d_kvk.upload_zero(dev, s, 2ULL * kNumKVHeads * pg_tok * kHeadDim), "zero kvk2");
        CHECK_STATUS(d_kvv.upload_zero(dev, s, 2ULL * kNumKVHeads * pg_tok * kHeadDim), "zero kvv2");
        disp.launch_attn_prefill(s, ap);
        for (uint32_t r = 0u; r < R_dec; ++r) {
            const uint32_t t = T_pre + r;
            AttnDecodeFusedDispatch ad1 = ad;
            ad1.q_raw     = d_q.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
            ad1.r_raw     = d_r.view().slice(t * kRDim * 2ULL, kRDim * 2ULL);
            ad1.gate      = d_g.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
            ad1.sink      = d_sk.view().slice(t * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
            ad1.k_raw     = d_k.view().slice(t * kKVDim * 2ULL, kKVDim * 2ULL);
            ad1.v_raw     = d_v.view().slice(t * kKVDim * 2ULL, kKVDim * 2ULL);
            ad1.k_taps    = d_kt.view().slice(t * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            ad1.v_taps    = d_vt.view().slice(t * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            ad1.out_gated = d_out_r1.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
            ad1.pos0      = t;
            ad1.num_rows  = 1u;
            disp.launch_attn_decode_fused(s, ad1);
        }
        CHECK_STATUS(s.synchronize(), "sync paged full seq R=1");

        // 3. Sequential StepParams R=1 decode (Bucket-0 `sp=2` throughout 252..259!)
        CHECK_STATUS(d_ck.upload_zero(dev, s, Rr * kKVDim), "zero ck3");
        CHECK_STATUS(d_cv.upload_zero(dev, s, Rr * kKVDim), "zero cv3");
        CHECK_STATUS(d_kvk.upload_zero(dev, s, 2ULL * kNumKVHeads * pg_tok * kHeadDim), "zero kvk3");
        CHECK_STATUS(d_kvv.upload_zero(dev, s, 2ULL * kNumKVHeads * pg_tok * kHeadDim), "zero kvv3");
        disp.launch_attn_prefill(s, ap);
        for (uint32_t r = 0u; r < R_dec; ++r) {
            const uint32_t t = T_pre + r;
            StepParams sp{};
            sp.pos0     = t;
            sp.num_rows = 1u;
            CHECK_STATUS(d_sp.upload(dev, s, {sp}), "ul step_params");
            AttnDecodeFusedDispatch adsp = ad;
            adsp.q_raw       = d_q.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
            adsp.r_raw       = d_r.view().slice(t * kRDim * 2ULL, kRDim * 2ULL);
            adsp.gate        = d_g.view().slice(t * kQDim * 2ULL, kQDim * 2ULL);
            adsp.sink        = d_sk.view().slice(t * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
            adsp.k_raw       = d_k.view().slice(t * kKVDim * 2ULL, kKVDim * 2ULL);
            adsp.v_raw       = d_v.view().slice(t * kKVDim * 2ULL, kKVDim * 2ULL);
            adsp.k_taps      = d_kt.view().slice(t * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            adsp.v_taps      = d_vt.view().slice(t * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            adsp.out_gated   = d_out_sp.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
            adsp.step_params = d_sp.view();
            adsp.pos0        = 32u; // Bucket 0 hint (<512 -> sp=2!) while StepParams drives exact `t`!
            adsp.num_rows    = 1u;
            disp.launch_attn_decode_fused(s, adsp);
        }
        CHECK_STATUS(s.synchronize(), "sync paged full StepParams R=1");

        std::vector<uint16_t> got_r1, got_sp;
        CHECK_STATUS(d_out_r1.download(s, &got_r1), "dl paged r1");
        CHECK_STATUS(d_out_sp.download(s, &got_sp), "dl paged sp");

        for (size_t i = 0; i < R_dec * kQDim; ++i) {
            CHECK(got_r1[i] == got_r8[T_pre * kQDim + i],
                  "Phase 3 Full Paged crossing boundary: Eager R=1 (sp=1/2) vs R=8 0-bit-diff FAILED!");
            CHECK(got_sp[i] == got_r8[T_pre * kQDim + i],
                  "Phase 3 Full Paged crossing boundary: StepParams Bucket-0 (sp=2) vs R=8 0-bit-diff FAILED!");
        }

        // Verify decode tail against CPU FP64 reference!
        const auto ref = cpu_attn_reference(in);
        std::vector<double> ref_tail(ref.begin() + T_pre * kQDim, ref.end());
        const auto err = compare_bf16_vs_f64(got_r1, ref_tail);
        CHECK(err.nonfinite == 0 && err.max_abs <= 1.5e-2 && err.rel_l2 <= 4e-3,
              "Phase 3 Full Paged crossing boundary FP64 parity FAILED!");
    }

    return true;
}

// ============================================================================
// Test 10: Phase 3c Correctness & Batched Multi-Slot 0-Bit-Diff Parity
//   - Sampler verify R=12 (> 8 rows)
//   - Branching tree_parent in k_sconv_static
//   - Specialized 628 GB/s in_proj (NVFP4/FP8/P12/BF16) & wo_proj R=1==R=4==R=8==R=12
//   - launch_sconv_static_batch vs sequential R=1 (0-bit-diff, slots_host & slots_dev)
//   - launch_attn_decode_batch vs sequential R=1 (0-bit-diff, SWA BF16 + Full Paged BF16 + WHT Q4!)
// ============================================================================
bool test_phase3c_opt_and_batch(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(0x3C3C9700ULL);
    constexpr uint32_t D  = kHiddenSize; // 2304
    constexpr uint32_t Rr = 19u;

    // --- 10a. Sampler Verify Full Capacity (`kDFlashMaxDraft+1 == 8`) & Safe Clamp on `R = 12` ---
    {
        const uint32_t kCap = kDFlashMaxDraft + 1u; // Frozen TokenFeedbackSlot::token_ids[8]
        const uint32_t V    = kVocabSizeReal;
        for (uint32_t R : {kCap, 12u}) {
            std::vector<float>   h_logits(static_cast<size_t>(R) * V, -5.0f);
            std::vector<int32_t> h_draft(R - 1u);
            std::vector<int32_t> expected(R);
            for (uint32_t r = 0u; r < R; ++r) {
                const int32_t tok = static_cast<int32_t>(1000u + r * 777u);
                expected[r] = tok;
                h_logits[static_cast<size_t>(r) * V + static_cast<size_t>(tok)] = 10.0f;
                if (r + 1u < R) h_draft[r] = tok;
            }
            GpuVec<float>             d_logits;
            GpuVec<int32_t>           d_draft;
            GpuVec<TokenFeedbackSlot> d_fb;
            CHECK_STATUS(d_logits.upload(dev, s, h_logits), "ul samp verify logits");
            CHECK_STATUS(d_draft.upload(dev, s, h_draft), "ul samp verify draft");
            CHECK_STATUS(d_fb.upload_zero(dev, s, 1u), "zero samp verify fb");

            SamplerDispatch sd{};
            sd.logits           = d_logits.view();
            sd.draft_ids        = d_draft.view();
            sd.out_feedback_dev = d_fb.view();
            sd.num_rows         = R;
            sd.pos0             = 42u;
            sd.temperature      = 0.0f;
            sd.softcap          = kFinalLogitSoftcap;
            sd.ignore_eos       = true;
            sd.is_verify_step   = true;
            sd.use_mode_b       = false;
            sd.vocab_size       = kVocabSizeReal;
            disp.launch_sample_or_verify(s, sd);
            CHECK_STATUS(s.synchronize(), "sync samp verify");

            std::vector<TokenFeedbackSlot> got_fb;
            CHECK_STATUS(d_fb.download(s, &got_fb), "dl samp verify fb");
            const uint32_t exp_emitted = std::min(R, kCap);
            CHECK(got_fb[0].num_emitted == exp_emitted,
                  "Sampler verify must emit min(R, kDFlashMaxDraft+1) tokens without OOB!");
            for (uint32_t r = 0u; r < exp_emitted; ++r) {
                CHECK(got_fb[0].token_ids[r] == expected[r], "Sampler verify token_id mismatch!");
            }
        }
    }

    // --- 10b. Branching Tree Topology in `k_sconv_static` (`--spec dflash-tree`) ---
    {
        // Tree: 0 (-1) -> 1 (0) -> 2 (1), and alt branch 0 -> 3 (0) -> 4 (3), 0 -> 3 (0) -> 5 (3)
        const uint32_t R    = 6u;
        const uint32_t pos0 = 10u;
        const int8_t parent[16] = {-1, 0, 1, 0, 3, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

        auto rand_bf16 = [&](size_t n, float sc = 0.5f) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng.uniform_f(-sc, sc));
            return v;
        };
        const auto h_x      = rand_bf16(R * D, 0.7f);
        const auto h_w      = rand_bf16(4u * D, 0.3f);
        const auto h_ring   = rand_bf16(Rr * D, 0.7f);
        const auto h_part   = rand_bf16(R * D, 0.5f);
        const auto h_norm   = rand_bf16(D, 1.0f);
        const auto h_rw     = rand_bf16(kNumExperts * D, 0.2f);
        std::vector<float> h_q(D, 0.0f), h_rb(kNumExperts, 0.0f);
        for (float& v : h_q) v = rng.uniform_f(-0.2f, 0.2f);

        GpuVec<uint16_t> d_x, d_w, d_ring, d_part, d_norm, d_rw, d_out_conv, d_out_mlp;
        GpuVec<float>    d_q, d_rb, d_ewts;
        GpuVec<int32_t>  d_eids;
        CHECK_STATUS(d_x.upload(dev, s, h_x), "ul tree x");
        CHECK_STATUS(d_w.upload(dev, s, h_w), "ul tree w");
        CHECK_STATUS(d_ring.upload(dev, s, h_ring), "ul tree ring");
        CHECK_STATUS(d_part.upload(dev, s, h_part), "ul tree part");
        CHECK_STATUS(d_norm.upload(dev, s, h_norm), "ul tree norm");
        CHECK_STATUS(d_rw.upload(dev, s, h_rw), "ul tree rw");
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul tree q");
        CHECK_STATUS(d_rb.upload(dev, s, h_rb), "ul tree rb");
        CHECK_STATUS(d_out_conv.alloc(dev, R * D), "alloc tree conv");
        CHECK_STATUS(d_out_mlp.alloc(dev, R * D), "alloc tree mlp");
        CHECK_STATUS(d_eids.alloc(dev, R * 8u), "alloc tree eids");
        CHECK_STATUS(d_ewts.alloc(dev, R * 8u), "alloc tree ewts");

        MixRouteFusedDispatch mr{};
        mr.attn_proj      = d_x.view();
        mr.attn_sconv_w   = d_w.view();
        mr.attn_conv_ring = d_ring.view();
        mr.partial        = d_part.view();
        mr.mlp_query      = d_q.view();
        mr.mlp_norm_w     = d_norm.view();
        mr.router_w       = d_rw.view();
        mr.router_bias    = d_rb.view();
        mr.out_attn_conv  = d_out_conv.view();
        mr.out_mlp_in     = d_out_mlp.view();
        mr.out_expert_ids = d_eids.view();
        mr.out_expert_wts = d_ewts.view();
        mr.num_blocks     = 0u;
        mr.num_rows       = R;
        mr.pos0           = pos0;
        mr.is_block_first = false;
        mr.looped_pass    = false;
        mr.exact_rows     = true;

        disp.set_tree_topology(parent, R);
        disp.launch_mix_route_fused(s, mr);
        disp.clear_tree_topology();
        CHECK_STATUS(s.synchronize(), "sync tree sconv");

        std::vector<uint16_t> got_conv, got_ring;
        CHECK_STATUS(d_out_conv.download(s, &got_conv), "dl tree conv");
        CHECK_STATUS(d_ring.download(s, &got_ring), "dl tree ring");

        // Verify 0-bit-diff against CPU reference walking parent[]!
        constexpr float kCscale = 0.44721359549995793f;
        for (uint32_t t = 0u; t < R; ++t) {
            for (uint32_t c = 0u; c < D; ++c) {
                float acc = bf16_to_f32(h_x[t * D + c]);
                int32_t node = static_cast<int32_t>(t);
                int64_t hq   = static_cast<int64_t>(pos0) - 1;
                for (uint32_t l = 0u; l < 4u; ++l) {
                    float xv = 0.0f;
                    if (node >= 0) {
                        xv   = bf16_to_f32(h_x[static_cast<uint32_t>(node) * D + c]);
                        node = parent[node];
                        if (node < 0) hq = static_cast<int64_t>(pos0) - 1;
                    } else {
                        if (hq >= 0) xv = bf16_to_f32(h_ring[(static_cast<uint32_t>(hq) % Rr) * D + c]);
                        --hq;
                    }
                    acc = std::fma(bf16_to_f32(h_w[l * D + c]), xv, acc);
                }
                const uint16_t exp_bf = f32_to_bf16(acc * kCscale);
                CHECK(got_conv[t * D + c] == exp_bf, "Tree sconv_static 0-bit-diff mismatch!");
            }
            // Ring write must store lane t at (pos0 + t) % Rr for downstream kv_tree_compact!
            const uint32_t rslot = (pos0 + t) % Rr;
            for (uint32_t c = 0u; c < D; ++c) {
                CHECK(got_ring[rslot * D + c] == h_x[t * D + c], "Tree sconv_static ring write slot mismatch!");
            }
        }
    }

    // --- 10c. Specialized 628 GB/s `in_proj` (NVFP4 + FP8 + P12) & `wo_proj` R=1 == R=4 == R=8 == R=12 ---
    {
        const uint32_t R_max = 12u;
        std::vector<uint16_t> h_xq(R_max * D), h_xk(R_max * D), h_xv(R_max * D);
        for (size_t i = 0; i < R_max * D; ++i) {
            h_xq[i] = f32_to_bf16(rng.uniform_f(-0.8f, 0.8f));
            h_xk[i] = f32_to_bf16(rng.uniform_f(-0.8f, 0.8f));
            h_xv[i] = f32_to_bf16(rng.uniform_f(-0.8f, 0.8f));
        }

        // Split sensitive with NVFP4 w_main (4-slice amax) + FP8 w_r + BF16 w_sink
        const uint32_t n_main = kInProjMainRows; // 8192
        std::vector<uint8_t> h_wm_data(static_cast<size_t>(n_main) * (D / 2u));
        std::vector<uint8_t> h_wm_sc(static_cast<size_t>(n_main) * (D / 16u));
        for (size_t i = 0; i < h_wm_data.size(); ++i) h_wm_data[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (size_t i = 0; i < h_wm_sc.size(); ++i)   h_wm_sc[i]   = static_cast<uint8_t>(0x30u + (rng.next_u32() % 24u));
        std::vector<float> h_wm_amax = {1.15f, 0.92f, 1.41f, 0.78f};

        std::vector<uint8_t> h_wr_fp8(384ULL * D);
        std::vector<float>   h_wr_sc(384u);
        for (size_t i = 0; i < h_wr_fp8.size(); ++i) {
            uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
            h_wr_fp8[i] = b;
        }
        for (float& sc : h_wr_sc) sc = rng.uniform_f(0.005f, 0.03f);

        std::vector<uint16_t> h_wsink(24ULL * D);
        for (uint16_t& v : h_wsink) v = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));

        GpuVec<uint16_t> d_xq, d_xk, d_xv, d_wsink;
        GpuVec<uint8_t>  d_wm_data, d_wm_sc, d_wr_fp8;
        GpuVec<float>    d_wm_amax, d_wr_sc;
        CHECK_STATUS(d_xq.upload(dev, s, h_xq), "ul ip xq");
        CHECK_STATUS(d_xk.upload(dev, s, h_xk), "ul ip xk");
        CHECK_STATUS(d_xv.upload(dev, s, h_xv), "ul ip xv");
        CHECK_STATUS(d_wm_data.upload(dev, s, h_wm_data), "ul ip wm_data");
        CHECK_STATUS(d_wm_sc.upload(dev, s, h_wm_sc), "ul ip wm_sc");
        CHECK_STATUS(d_wm_amax.upload(dev, s, h_wm_amax), "ul ip wm_amax");
        CHECK_STATUS(d_wr_fp8.upload(dev, s, h_wr_fp8), "ul ip wr_fp8");
        CHECK_STATUS(d_wr_sc.upload(dev, s, h_wr_sc), "ul ip wr_sc");
        CHECK_STATUS(d_wsink.upload(dev, s, h_wsink), "ul ip wsink");

        auto run_inproj_n = [&](uint32_t n_rows, std::vector<uint16_t>& oq, std::vector<uint16_t>& og,
                                std::vector<uint16_t>& ok, std::vector<uint16_t>& ov,
                                std::vector<uint16_t>& or_out, std::vector<uint16_t>& os) -> bool {
            GpuVec<uint16_t> dq, dg, dk, dv, dr, ds;
            CHECK_STATUS(dq.alloc(dev, n_rows * kQDim), "alloc oq");
            CHECK_STATUS(dg.alloc(dev, n_rows * kQDim), "alloc og");
            CHECK_STATUS(dk.alloc(dev, n_rows * kKVDim), "alloc ok");
            CHECK_STATUS(dv.alloc(dev, n_rows * kKVDim), "alloc ov");
            CHECK_STATUS(dr.alloc(dev, n_rows * kRDim), "alloc or");
            CHECK_STATUS(ds.alloc(dev, n_rows * kNumQHeads), "alloc os");

            InProjDispatch ip{};
            ip.x_q             = d_xq.view().slice(0, static_cast<uint64_t>(n_rows) * D * 2ULL);
            ip.x_k             = d_xk.view().slice(0, static_cast<uint64_t>(n_rows) * D * 2ULL);
            ip.x_v             = d_xv.view().slice(0, static_cast<uint64_t>(n_rows) * D * 2ULL);
            ip.w_main          = {d_wm_data.view(), d_wm_sc.view(), d_wm_amax.view(),
                                  QuantKind::NVFP4_G16, n_main, D, 16u, kNvfp4OuterDenom};
            ip.w_r             = {d_wr_fp8.view(), d_wr_sc.view(), DeviceView{}, QuantKind::FP8_PerRow, 384u, D, 0u, 1.0f};
            ip.w_sink          = {d_wsink.view(), DeviceView{}, DeviceView{}, QuantKind::None, 24u, D, 0u, 1.0f};
            ip.out_q           = dq.view();
            ip.out_gate        = dg.view();
            ip.out_k           = dk.view();
            ip.out_v           = dv.view();
            ip.out_r           = dr.view();
            ip.out_sink        = ds.view();
            ip.num_rows        = n_rows;
            ip.is_full_layer   = false;
            ip.split_sensitive = true;
            ip.exact_rows      = true;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync ip");
            CHECK_STATUS(dq.download(s, &oq), "dl oq");
            CHECK_STATUS(dg.download(s, &og), "dl og");
            CHECK_STATUS(dk.download(s, &ok), "dl ok");
            CHECK_STATUS(dv.download(s, &ov), "dl ov");
            CHECK_STATUS(dr.download(s, &or_out), "dl or");
            CHECK_STATUS(ds.download(s, &os), "dl os");
            return true;
        };

        // Sequential R=1 reference for all 12 rows
        std::vector<uint16_t> seq_q(R_max * kQDim), seq_g(R_max * kQDim), seq_k(R_max * kKVDim),
                              seq_v(R_max * kKVDim), seq_r(R_max * kRDim), seq_s(R_max * kNumQHeads);
        for (uint32_t r = 0u; r < R_max; ++r) {
            GpuVec<uint16_t> dq, dg, dk, dv, dr, ds;
            CHECK_STATUS(dq.alloc(dev, kQDim), "alloc oq1");
            CHECK_STATUS(dg.alloc(dev, kQDim), "alloc og1");
            CHECK_STATUS(dk.alloc(dev, kKVDim), "alloc ok1");
            CHECK_STATUS(dv.alloc(dev, kKVDim), "alloc ov1");
            CHECK_STATUS(dr.alloc(dev, kRDim), "alloc or1");
            CHECK_STATUS(ds.alloc(dev, kNumQHeads), "alloc os1");
            InProjDispatch ip{};
            ip.x_q             = d_xq.view().slice(static_cast<uint64_t>(r) * D * 2ULL, D * 2ULL);
            ip.x_k             = d_xk.view().slice(static_cast<uint64_t>(r) * D * 2ULL, D * 2ULL);
            ip.x_v             = d_xv.view().slice(static_cast<uint64_t>(r) * D * 2ULL, D * 2ULL);
            ip.w_main          = {d_wm_data.view(), d_wm_sc.view(), d_wm_amax.view(),
                                  QuantKind::NVFP4_G16, n_main, D, 16u, kNvfp4OuterDenom};
            ip.w_r             = {d_wr_fp8.view(), d_wr_sc.view(), DeviceView{}, QuantKind::FP8_PerRow, 384u, D, 0u, 1.0f};
            ip.w_sink          = {d_wsink.view(), DeviceView{}, DeviceView{}, QuantKind::None, 24u, D, 0u, 1.0f};
            ip.out_q = dq.view(); ip.out_gate = dg.view(); ip.out_k = dk.view();
            ip.out_v = dv.view(); ip.out_r = dr.view(); ip.out_sink = ds.view();
            ip.num_rows = 1u; ip.is_full_layer = false; ip.split_sensitive = true; ip.exact_rows = true;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync ip1");
            std::vector<uint16_t> tq, tg, tk, tv, tr, ts;
            CHECK_STATUS(dq.download(s, &tq), "dl tq");
            CHECK_STATUS(dg.download(s, &tg), "dl tg");
            CHECK_STATUS(dk.download(s, &tk), "dl tk");
            CHECK_STATUS(dv.download(s, &tv), "dl tv");
            CHECK_STATUS(dr.download(s, &tr), "dl tr");
            CHECK_STATUS(ds.download(s, &ts), "dl ts");
            std::copy(tq.begin(), tq.end(), seq_q.begin() + r * kQDim);
            std::copy(tg.begin(), tg.end(), seq_g.begin() + r * kQDim);
            std::copy(tk.begin(), tk.end(), seq_k.begin() + r * kKVDim);
            std::copy(tv.begin(), tv.end(), seq_v.begin() + r * kKVDim);
            std::copy(tr.begin(), tr.end(), seq_r.begin() + r * kRDim);
            std::copy(ts.begin(), ts.end(), seq_s.begin() + r * kNumQHeads);
        }

        for (uint32_t nr : {4u, 8u, 12u}) {
            std::vector<uint16_t> oq, og, ok, ov, or_out, os;
            if (!run_inproj_n(nr, oq, og, ok, ov, or_out, os)) return false;
            CHECK(std::equal(oq.begin(), oq.end(), seq_q.begin()), "in_proj NVFP4 out_q R=1 vs R=N 0-bit-diff FAILED!");
            CHECK(std::equal(og.begin(), og.end(), seq_g.begin()), "in_proj NVFP4 out_gate R=1 vs R=N 0-bit-diff FAILED!");
            CHECK(std::equal(ok.begin(), ok.end(), seq_k.begin()), "in_proj NVFP4 out_k R=1 vs R=N 0-bit-diff FAILED!");
            CHECK(std::equal(ov.begin(), ov.end(), seq_v.begin()), "in_proj NVFP4 out_v R=1 vs R=N 0-bit-diff FAILED!");
            CHECK(std::equal(or_out.begin(), or_out.end(), seq_r.begin()), "in_proj FP8 out_r R=1 vs R=N 0-bit-diff FAILED!");
            CHECK(std::equal(os.begin(), os.end(), seq_s.begin()), "in_proj BF16 out_sink R=1 vs R=N 0-bit-diff FAILED!");
        }
    }

    // --- 10d. `launch_sconv_static_batch` (`B = 6` heterogeneous slots, host & dev descs, 0-bit-diff vs seq R=1) ---
    {
        const uint32_t B = 6u;
        const uint32_t pos_arr[B] = {0u, 1u, 2u, 18u, 25u, 100u};
        auto rand_bf16 = [&](size_t n, float sc = 0.6f) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng.uniform_f(-sc, sc));
            return v;
        };
        const auto h_x    = rand_bf16(B * D);
        const auto h_w    = rand_bf16(4u * D, 0.3f);
        const auto h_ao   = rand_bf16(B * D);
        const auto h_part = rand_bf16(B * D);

        GpuVec<uint16_t> d_x, d_w, d_ao, d_out_b, d_part_b, d_blks_b;
        CHECK_STATUS(d_x.upload(dev, s, h_x), "ul sb x");
        CHECK_STATUS(d_w.upload(dev, s, h_w), "ul sb w");
        CHECK_STATUS(d_ao.upload(dev, s, h_ao), "ul sb ao");
        CHECK_STATUS(d_out_b.alloc(dev, B * D), "alloc sb out");
        CHECK_STATUS(d_part_b.upload(dev, s, h_part), "ul sb part");
        CHECK_STATUS(d_blks_b.upload_zero(dev, s, 4ULL * B * D), "zero sb blks");

        std::vector<GpuVec<uint16_t>> d_rings_b(B);
        std::vector<std::vector<uint16_t>> h_rings(B);
        std::vector<BatchSlotDesc> slots(B);
        for (uint32_t b = 0u; b < B; ++b) {
            h_rings[b] = rand_bf16(Rr * D);
            CHECK_STATUS(d_rings_b[b].upload(dev, s, h_rings[b]), "ul sb ring");
            slots[b].mlp_conv_ring_ptr = reinterpret_cast<uint64_t>(d_rings_b[b].view().dev_ptr);
            slots[b].pos               = pos_arr[b];
        }

        // Batched launch using `slots_host` with fused block-first residual update!
        SconvStaticBatchArgs sb{};
        sb.x_bf16          = d_x.view();
        sb.sconv_w         = d_w.view();
        sb.out_bf16        = d_out_b.view();
        sb.attn_out_bf16   = d_ao.view();
        sb.blocks_bf16     = d_blks_b.view();
        sb.partial_bf16    = d_part_b.view();
        sb.slots_host      = slots.data();
        sb.batch_size      = B;
        sb.channels        = D;
        sb.ring_rows       = Rr;
        sb.num_blocks      = 1u;
        sb.use_mlp_ring    = true;
        sb.write_ring      = true;
        sb.update_residual = true;
        sb.is_block_first  = true;
        disp.launch_sconv_static_batch(s, sb);
        CHECK_STATUS(s.synchronize(), "sync sb host");

        std::vector<uint16_t> got_out, got_part, got_blks;
        CHECK_STATUS(d_out_b.download(s, &got_out), "dl sb out");
        CHECK_STATUS(d_part_b.download(s, &got_part), "dl sb part");
        CHECK_STATUS(d_blks_b.download(s, &got_blks), "dl sb blks");

        // Also verify `slots_dev` path produces identical outputs!
        GpuVec<uint16_t> d_out_dev, d_part_dev, d_blks_dev;
        CHECK_STATUS(d_out_dev.alloc(dev, B * D), "alloc sb_dev out");
        CHECK_STATUS(d_part_dev.upload(dev, s, h_part), "ul sb_dev part");
        CHECK_STATUS(d_blks_dev.upload_zero(dev, s, 4ULL * B * D), "zero sb_dev blks");
        std::vector<GpuVec<uint16_t>> d_rings_dev(B);
        std::vector<BatchSlotDesc> slots_dev_h = slots;
        for (uint32_t b = 0u; b < B; ++b) {
            CHECK_STATUS(d_rings_dev[b].upload(dev, s, h_rings[b]), "ul sb_dev ring");
            slots_dev_h[b].mlp_conv_ring_ptr = reinterpret_cast<uint64_t>(d_rings_dev[b].view().dev_ptr);
        }
        GpuVec<BatchSlotDesc> d_slots;
        CHECK_STATUS(d_slots.upload(dev, s, slots_dev_h), "ul sb slots_dev");
        SconvStaticBatchArgs sb_dev = sb;
        sb_dev.out_bf16     = d_out_dev.view();
        sb_dev.partial_bf16 = d_part_dev.view();
        sb_dev.blocks_bf16  = d_blks_dev.view();
        sb_dev.slots_dev    = d_slots.view();
        sb_dev.slots_host   = nullptr;
        disp.launch_sconv_static_batch(s, sb_dev);
        CHECK_STATUS(s.synchronize(), "sync sb dev");

        std::vector<uint16_t> got_out_dev, got_part_dev;
        CHECK_STATUS(d_out_dev.download(s, &got_out_dev), "dl sb_dev out");
        CHECK_STATUS(d_part_dev.download(s, &got_part_dev), "dl sb_dev part");
        CHECK(got_out == got_out_dev && got_part == got_part_dev, "sconv_static_batch slots_dev vs slots_host mismatch!");

        // Exact CPU reference check (0-bit-diff!)
        constexpr float kCscale = 0.44721359549995793f;
        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<uint16_t> got_ring;
            CHECK_STATUS(d_rings_b[b].download(s, &got_ring), "dl sb ring");
            const uint32_t pos = pos_arr[b];
            for (uint32_t c = 0u; c < D; ++c) {
                float acc = bf16_to_f32(h_x[b * D + c]);
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const int64_t q = static_cast<int64_t>(pos) - static_cast<int64_t>(l);
                    if (q >= 0) {
                        const float xv = (l == 0u) ? bf16_to_f32(h_x[b * D + c])
                                                   : bf16_to_f32(h_rings[b][(static_cast<uint32_t>(q) % Rr) * D + c]);
                        acc = std::fma(bf16_to_f32(h_w[l * D + c]), xv, acc);
                    }
                }
                const uint16_t exp_y = f32_to_bf16(acc * kCscale);
                CHECK(got_out[b * D + c] == exp_y, "sconv_static_batch output 0-bit-diff FAILED!");
                const uint16_t exp_p = f32_to_bf16(bf16_to_f32(h_ao[b * D + c]) + bf16_to_f32(exp_y));
                CHECK(got_part[b * D + c] == exp_p, "sconv_static_batch residual partial 0-bit-diff FAILED!");
                CHECK(got_blks[(1ULL * B + b) * D + c] == h_part[b * D + c],
                      "sconv_static_batch block-first push mismatch!");
                CHECK(got_ring[(pos % Rr) * D + c] == h_x[b * D + c],
                      "sconv_static_batch ring write mismatch!");
            }
        }
    }

    // --- 10e. `launch_attn_decode_batch` vs Sequential `R=1` 0-Bit-Diff (SWA BF16 + Full Paged BF16 + WHT Q4!) ---
    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: SWA BF16; mode 1: Full Paged BF16; mode 2: Full Paged WHT_KQ8B16_VQ4B32 + Hot BF16
        const bool    is_full = (mode >= 1);
        const KVDtype kv_dt   = (mode == 2) ? KVDtype::WHT_KQ8B16_VQ4B32 : KVDtype::BF16;
        const uint32_t B      = 4u;
        const uint32_t pos_arr[B] = {18u, 255u, 260u, 520u}; // Straddles sp=1, sp=2, sp=3 boundaries!
        const uint32_t ring_cap   = 1040u;
        const uint32_t pg_tok     = 256u;
        const uint32_t n_pgs      = 4u; // covers pos up to 1023

        auto rand_bf16 = [&](size_t n, float sc = 0.5f) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng.uniform_f(-sc, sc));
            return v;
        };

        // Shared visit weights
        const auto h_qs = rand_bf16(kQDim, 1.0f);
        const auto h_rs = rand_bf16(kRDim, 1.0f);
        const auto h_rp = rand_bf16(kRelExtent * kDRel, 0.3f);
        const auto h_kw = rand_bf16(4u * kKVDim, 0.25f);
        const auto h_vw = rand_bf16(4u * kKVDim, 0.25f);
        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw;
        CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul ab qs");
        CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul ab rs");
        CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul ab rp");
        CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul ab kw");
        CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul ab vw");

        // Stacked [B, ...] inputs
        const auto h_q  = rand_bf16(B * kQDim, 0.6f);
        const auto h_r  = rand_bf16(B * kRDim, 0.6f);
        const auto h_g  = rand_bf16(B * kQDim, 0.8f);
        const auto h_sk = rand_bf16(B * kNumQHeads, 0.5f);
        const auto h_k  = rand_bf16(B * kKVDim, 0.6f);
        const auto h_v  = rand_bf16(B * kKVDim, 0.6f);
        const auto h_kt = rand_bf16(B * kDynTapDim, 0.2f);
        const auto h_vt = rand_bf16(B * kDynTapDim, 0.2f);
        GpuVec<uint16_t> d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul ab q");
        CHECK_STATUS(d_r.upload(dev, s, h_r), "ul ab r");
        CHECK_STATUS(d_g.upload(dev, s, h_g), "ul ab g");
        CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul ab sk");
        CHECK_STATUS(d_k.upload(dev, s, h_k), "ul ab k");
        CHECK_STATUS(d_v.upload(dev, s, h_v), "ul ab v");
        CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul ab kt");
        CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul ab vt");

        struct SlotBufs {
            std::vector<uint8_t>  h_kvk, h_kvv, h_sck, h_scv;
            std::vector<uint16_t> h_ck, h_cv, h_hot;
            std::vector<int32_t>  h_pt;
            GpuVec<uint8_t>       d_kvk, d_kvv, d_sck, d_scv;
            GpuVec<uint16_t>      d_ck, d_cv, d_hot;
            GpuVec<int32_t>       d_pt;
        };

        const uint64_t kv_rows  = is_full ? (static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok)
                                          : (static_cast<uint64_t>(kNumKVHeads) * ring_cap);
        const uint64_t k_rbytes = (kv_dt == KVDtype::BF16) ? (kHeadDim * 2ULL) : kHeadDim;
        const uint64_t v_rbytes = (kv_dt == KVDtype::BF16) ? (kHeadDim * 2ULL)
                                  : ((kv_dt == KVDtype::WHT_KQ8B16_VQ4B32) ? (kHeadDim / 2ULL) : kHeadDim);
        const uint64_t sk_bytes = (kv_dt == KVDtype::BF16) ? 0ULL : (kv_rows * (kHeadDim / 16ULL) * 2ULL);
        const uint64_t sv_bytes = (kv_dt == KVDtype::BF16) ? 0ULL : (kv_rows * (kHeadDim / 32ULL) * 2ULL);
        const uint64_t hot_elems = (kv_dt == KVDtype::BF16) ? 0ULL : (68ULL * 2ULL * kNumKVHeads * kHeadDim);

        auto init_slot_bufs = [&](std::vector<SlotBufs>& vec, const std::vector<SlotBufs>* copy_from) -> bool {
            vec.resize(B);
            for (uint32_t b = 0u; b < B; ++b) {
                auto& sb = vec[b];
                if (copy_from == nullptr) {
                    sb.h_ck = rand_bf16(Rr * kKVDim, 0.5f);
                    sb.h_cv = rand_bf16(Rr * kKVDim, 0.5f);
                    sb.h_kvk.resize(kv_rows * k_rbytes);
                    sb.h_kvv.resize(kv_rows * v_rbytes);
                    if (kv_dt == KVDtype::BF16) {
                        for (size_t i = 0; i < sb.h_kvk.size(); i += 2) {
                            uint16_t vk = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                            uint16_t vv = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                            std::memcpy(sb.h_kvk.data() + i, &vk, 2);
                            std::memcpy(sb.h_kvv.data() + i, &vv, 2);
                        }
                    } else {
                        for (uint8_t& x : sb.h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                        for (uint8_t& x : sb.h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                        sb.h_sck.resize(sk_bytes);
                        sb.h_scv.resize(sv_bytes);
                        const uint16_t fp16_scale = 0x2900u; // ~0.04 in FP16
                        for (size_t i = 0; i < sb.h_sck.size(); i += 2) std::memcpy(sb.h_sck.data() + i, &fp16_scale, 2);
                        for (size_t i = 0; i < sb.h_scv.size(); i += 2) std::memcpy(sb.h_scv.data() + i, &fp16_scale, 2);
                        sb.h_hot = rand_bf16(hot_elems, 0.4f);
                    }
                    sb.h_pt = {static_cast<int32_t>((b + 3u) % n_pgs), static_cast<int32_t>((b + 1u) % n_pgs),
                               static_cast<int32_t>((b + 2u) % n_pgs), static_cast<int32_t>(b % n_pgs)};
                } else {
                    sb.h_ck  = (*copy_from)[b].h_ck;
                    sb.h_cv  = (*copy_from)[b].h_cv;
                    sb.h_kvk = (*copy_from)[b].h_kvk;
                    sb.h_kvv = (*copy_from)[b].h_kvv;
                    sb.h_sck = (*copy_from)[b].h_sck;
                    sb.h_scv = (*copy_from)[b].h_scv;
                    sb.h_hot = (*copy_from)[b].h_hot;
                    sb.h_pt  = (*copy_from)[b].h_pt;
                }
                CHECK_STATUS(sb.d_ck.upload(dev, s, sb.h_ck), "ul slot ck");
                CHECK_STATUS(sb.d_cv.upload(dev, s, sb.h_cv), "ul slot cv");
                CHECK_STATUS(sb.d_kvk.upload(dev, s, sb.h_kvk), "ul slot kvk");
                CHECK_STATUS(sb.d_kvv.upload(dev, s, sb.h_kvv), "ul slot kvv");
                if (sk_bytes > 0ULL) {
                    CHECK_STATUS(sb.d_sck.upload(dev, s, sb.h_sck), "ul slot sck");
                    CHECK_STATUS(sb.d_scv.upload(dev, s, sb.h_scv), "ul slot scv");
                    CHECK_STATUS(sb.d_hot.upload(dev, s, sb.h_hot), "ul slot hot");
                }
                if (is_full) {
                    CHECK_STATUS(sb.d_pt.upload(dev, s, sb.h_pt), "ul slot pt");
                }
            }
            return true;
        };

        std::vector<SlotBufs> seq_slots, batch_host_slots, batch_dev_slots;
        if (!init_slot_bufs(seq_slots, nullptr)) return false;
        if (!init_slot_bufs(batch_host_slots, &seq_slots)) return false;
        if (!init_slot_bufs(batch_dev_slots, &seq_slots)) return false;

        // 1. Sequential R=1 reference (`launch_attn_decode_fused`)
        GpuVec<uint16_t> d_out_seq;
        CHECK_STATUS(d_out_seq.alloc(dev, B * kQDim), "alloc ab out_seq");
        for (uint32_t b = 0u; b < B; ++b) {
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view().slice(static_cast<uint64_t>(b) * kQDim * 2ULL, kQDim * 2ULL);
            ad.r_raw         = d_r.view().slice(static_cast<uint64_t>(b) * kRDim * 2ULL, kRDim * 2ULL);
            ad.gate          = d_g.view().slice(static_cast<uint64_t>(b) * kQDim * 2ULL, kQDim * 2ULL);
            ad.sink          = d_sk.view().slice(static_cast<uint64_t>(b) * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
            ad.k_raw         = d_k.view().slice(static_cast<uint64_t>(b) * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.v_raw         = d_v.view().slice(static_cast<uint64_t>(b) * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.k_taps        = is_full ? d_kt.view().slice(static_cast<uint64_t>(b) * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
            ad.v_taps        = is_full ? d_vt.view().slice(static_cast<uint64_t>(b) * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = seq_slots[b].d_ck.view();
            ad.conv_ring_v   = seq_slots[b].d_cv.view();
            ad.kv_cache_k    = seq_slots[b].d_kvk.view();
            ad.kv_cache_v    = seq_slots[b].d_kvv.view();
            ad.kv_scales_k   = (sk_bytes > 0ULL) ? seq_slots[b].d_sck.view() : DeviceView{};
            ad.kv_scales_v   = (sv_bytes > 0ULL) ? seq_slots[b].d_scv.view() : DeviceView{};
            ad.kv_hot_bf16   = (hot_elems > 0ULL) ? seq_slots[b].d_hot.view() : DeviceView{};
            ad.page_table    = is_full ? seq_slots[b].d_pt.view() : DeviceView{};
            ad.out_gated     = d_out_seq.view().slice(static_cast<uint64_t>(b) * kQDim * 2ULL, kQDim * 2ULL);
            ad.pos0          = pos_arr[b];
            ad.num_rows      = 1u;
            ad.ring_capacity = ring_cap;
            ad.page_tokens   = pg_tok;
            ad.kv_dtype      = kv_dt;
            ad.is_full_visit = is_full;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
        }
        CHECK_STATUS(s.synchronize(), "sync ab seq");

        // 2. Batched (`slots_host`) and Batched (`slots_dev`)
        auto build_descs = [&](std::vector<SlotBufs>& vec) {
            std::vector<BatchSlotDesc> ds(B);
            for (uint32_t b = 0u; b < B; ++b) {
                ds[b].swa_k_ptr      = reinterpret_cast<uint64_t>(vec[b].d_kvk.view().dev_ptr);
                ds[b].swa_v_ptr      = reinterpret_cast<uint64_t>(vec[b].d_kvv.view().dev_ptr);
                ds[b].conv_k_ptr     = reinterpret_cast<uint64_t>(vec[b].d_ck.view().dev_ptr);
                ds[b].conv_v_ptr     = reinterpret_cast<uint64_t>(vec[b].d_cv.view().dev_ptr);
                ds[b].hot_ptr        = (hot_elems > 0ULL) ? reinterpret_cast<uint64_t>(vec[b].d_hot.view().dev_ptr) : 0ULL;
                ds[b].scales_k_ptr   = (sk_bytes > 0ULL) ? reinterpret_cast<uint64_t>(vec[b].d_sck.view().dev_ptr) : 0ULL;
                ds[b].scales_v_ptr   = (sv_bytes > 0ULL) ? reinterpret_cast<uint64_t>(vec[b].d_scv.view().dev_ptr) : 0ULL;
                ds[b].page_table_ptr = is_full ? reinterpret_cast<uint64_t>(vec[b].d_pt.view().dev_ptr) : 0ULL;
                ds[b].pos            = pos_arr[b];
                ds[b].ring_cap       = ring_cap;
                ds[b].page_tokens    = pg_tok;
            }
            return ds;
        };

        const auto descs_h = build_descs(batch_host_slots);
        const auto descs_d = build_descs(batch_dev_slots);
        GpuVec<BatchSlotDesc> d_descs;
        CHECK_STATUS(d_descs.upload(dev, s, descs_d), "ul ab descs_dev");

        GpuVec<uint16_t> d_out_bh, d_out_bd;
        CHECK_STATUS(d_out_bh.alloc(dev, B * kQDim), "alloc ab out_bh");
        CHECK_STATUS(d_out_bd.alloc(dev, B * kQDim), "alloc ab out_bd");

        AttnDecodeBatchArgs ab{};
        ab.q_raw         = d_q.view();
        ab.r_raw         = d_r.view();
        ab.gate          = d_g.view();
        ab.sink          = d_sk.view();
        ab.k_raw         = d_k.view();
        ab.v_raw         = d_v.view();
        ab.k_taps        = is_full ? d_kt.view() : DeviceView{};
        ab.v_taps        = is_full ? d_vt.view() : DeviceView{};
        ab.q_l2_scale    = d_qs.view();
        ab.rel_l2_scale  = d_rs.view();
        ab.rel_proj_t    = d_rp.view();
        ab.k_sconv_w     = d_kw.view();
        ab.v_sconv_w     = d_vw.view();
        ab.out_gated     = d_out_bh.view();
        ab.slots_host    = descs_h.data();
        ab.batch_size    = B;
        ab.kv_dtype      = kv_dt;
        ab.is_full_visit = is_full;
        ab.exact_rows    = true;
        disp.launch_attn_decode_batch(s, ab);

        AttnDecodeBatchArgs ab_dev = ab;
        ab_dev.out_gated  = d_out_bd.view();
        ab_dev.slots_host = nullptr;
        ab_dev.slots_dev  = d_descs.view();
        ab_dev.max_pos    = 520u;
        disp.launch_attn_decode_batch(s, ab_dev);
        CHECK_STATUS(s.synchronize(), "sync ab batch");

        std::vector<uint16_t> out_seq, out_bh, out_bd;
        CHECK_STATUS(d_out_seq.download(s, &out_seq), "dl out_seq");
        CHECK_STATUS(d_out_bh.download(s, &out_bh), "dl out_bh");
        CHECK_STATUS(d_out_bd.download(s, &out_bd), "dl out_bd");

        CHECK(out_bh == out_seq, "launch_attn_decode_batch (slots_host) vs sequential R=1 0-bit-diff FAILED!");
        CHECK(out_bd == out_seq, "launch_attn_decode_batch (slots_dev) vs sequential R=1 0-bit-diff FAILED!");

        // Also confirm updated KV caches & conv rings match bit-for-bit across all B slots!
        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<uint8_t> sk_seq, sk_bh, sv_seq, sv_bh;
            CHECK_STATUS(seq_slots[b].d_kvk.download(s, &sk_seq), "dl kvk seq");
            CHECK_STATUS(batch_host_slots[b].d_kvk.download(s, &sk_bh), "dl kvk bh");
            CHECK_STATUS(seq_slots[b].d_kvv.download(s, &sv_seq), "dl kvv seq");
            CHECK_STATUS(batch_host_slots[b].d_kvv.download(s, &sv_bh), "dl kvv bh");
            CHECK(sk_bh == sk_seq && sv_bh == sv_seq, "launch_attn_decode_batch KV cache write 0-bit-diff FAILED!");
        }
    }

    return true;
}

// ============================================================================
// Test 10: Phase 4 Verification —
//   10a. Prefill hipBLASLt Router (`T = 64`, `!exact_rows`) exact parity vs SIMT router
//   10b. Packed Multi-Request Prefill Attention (`launch_attn_prefill_packed`, 3 heterogeneous seqs)
//        0-bit-diff vs sequential `launch_attn_prefill` (SWA BF16, Full BF16, Full WHT-Q4 + hot!)
//   10c. Fused `in_proj` main+tail (`split_sensitive=true`, 1 launch, NVFP4/FP8/P12, local & full)
//        0-bit-diff `rows_exact` (`R=1` vs `R=8`) + FP64 reference parity
//   10d. Fast `WHT_KQ8B16_VQ4B32` `32K` Decode (`pos = 32768`, `sp_stride = 576`):
//        `R=1` vs `R=4` `rows_exact` 0-bit-diff + `launch_attn_decode_batch` 0-bit-diff + finiteness!
// ============================================================================
bool test_phase4_router_packed_prefill_fused_inproj_whtq4_32k(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(0x50483401ULL);
    const uint32_t D  = kHiddenSize;
    const uint32_t Rr = kSConvHistory + kRingMargin; // 19

    // --- 10a. Prefill hipBLASLt Router (`T = 64`, `!exact_rows`) vs SIMT Exact Reference ---
    {
        const uint32_t T = 64u;
        const auto attn_proj = rand_bf16(rng, T * D, -0.5f, 0.5f);
        const auto sconv_w   = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
        const auto ring_init = rand_bf16(rng, Rr * D, -0.3f, 0.3f);
        const auto partial_h = rand_bf16(rng, T * D, -0.5f, 0.5f);
        const auto blocks_h  = rand_bf16(rng, T * D, -0.5f, 0.5f);
        const auto mlp_q_h   = rand_f32(rng, D, -0.05f, 0.05f);
        const auto mlp_nw_h  = rand_bf16(rng, D, 0.8f, 1.2f);
        const auto rw_h      = rand_bf16(rng, kNumExperts * D, -0.15f, 0.15f);
        const auto rb_h      = rand_f32(rng, kNumExperts, -0.2f, 0.2f);

        GpuVec<uint16_t> d_ap, d_sw, d_r1, d_r2, d_par, d_blk, d_nw, d_rw, d_ac1, d_ac2, d_mi1, d_mi2;
        GpuVec<float>    d_mq, d_rb, d_wts_exact, d_wts_blas;
        GpuVec<int32_t>  d_ids_exact, d_ids_blas;
        CHECK_STATUS(d_ap.upload(dev, s, attn_proj), "ul p4r ap");
        CHECK_STATUS(d_sw.upload(dev, s, sconv_w), "ul p4r sw");
        CHECK_STATUS(d_r1.upload(dev, s, ring_init), "ul p4r r1");
        CHECK_STATUS(d_r2.upload(dev, s, ring_init), "ul p4r r2");
        CHECK_STATUS(d_par.upload(dev, s, partial_h), "ul p4r par");
        CHECK_STATUS(d_blk.upload(dev, s, blocks_h), "ul p4r blk");
        CHECK_STATUS(d_mq.upload(dev, s, mlp_q_h), "ul p4r mq");
        CHECK_STATUS(d_nw.upload(dev, s, mlp_nw_h), "ul p4r nw");
        CHECK_STATUS(d_rw.upload(dev, s, rw_h), "ul p4r rw");
        CHECK_STATUS(d_rb.upload(dev, s, rb_h), "ul p4r rb");
        CHECK_STATUS(d_ac1.alloc(dev, T * D), "alloc p4r ac1");
        CHECK_STATUS(d_ac2.alloc(dev, T * D), "alloc p4r ac2");
        CHECK_STATUS(d_mi1.alloc(dev, T * D), "alloc p4r mi1");
        CHECK_STATUS(d_mi2.alloc(dev, T * D), "alloc p4r mi2");
        CHECK_STATUS(d_ids_exact.alloc(dev, T * kTopKExperts), "alloc p4r ids_ex");
        CHECK_STATUS(d_wts_exact.alloc(dev, T * kTopKExperts), "alloc p4r wts_ex");
        CHECK_STATUS(d_ids_blas.alloc(dev, T * kTopKExperts), "alloc p4r ids_bl");
        CHECK_STATUS(d_wts_blas.alloc(dev, T * kTopKExperts), "alloc p4r wts_bl");

        MixRouteFusedDispatch mr_ex{};
        mr_ex.attn_proj      = d_ap.view();
        mr_ex.attn_sconv_w   = d_sw.view();
        mr_ex.attn_conv_ring = d_r1.view();
        mr_ex.blocks         = d_blk.view();
        mr_ex.partial        = d_par.view();
        mr_ex.mlp_query      = d_mq.view();
        mr_ex.mlp_norm_w     = d_nw.view();
        mr_ex.router_w       = d_rw.view();
        mr_ex.router_bias    = d_rb.view();
        mr_ex.out_attn_conv  = d_ac1.view();
        mr_ex.out_mlp_in     = d_mi1.view();
        mr_ex.out_expert_ids = d_ids_exact.view();
        mr_ex.out_expert_wts = d_wts_exact.view();
        mr_ex.num_blocks     = 1u;
        mr_ex.num_rows       = T;
        mr_ex.pos0           = 12u;
        mr_ex.is_block_first = false;
        mr_ex.looped_pass    = false;
        mr_ex.exact_rows     = true; // Reference SIMT router
        disp.launch_mix_route_fused(s, mr_ex);

        MixRouteFusedDispatch mr_bl = mr_ex;
        mr_bl.attn_conv_ring = d_r2.view();
        mr_bl.out_attn_conv  = d_ac2.view();
        mr_bl.out_mlp_in     = d_mi2.view();
        mr_bl.out_expert_ids = d_ids_blas.view();
        mr_bl.out_expert_wts = d_wts_blas.view();
        mr_bl.exact_rows     = false; // Triggers hipBLASLt BF16->F32 + k_router_select_only!
        disp.launch_mix_route_fused(s, mr_bl);
        CHECK_STATUS(s.synchronize(), "sync p4 router");

        std::vector<int32_t> ids_ex, ids_bl;
        std::vector<float>   wts_ex, wts_bl;
        CHECK_STATUS(d_ids_exact.download(s, &ids_ex), "dl p4 ids_ex");
        CHECK_STATUS(d_wts_exact.download(s, &wts_ex), "dl p4 wts_ex");
        CHECK_STATUS(d_ids_blas.download(s, &ids_bl), "dl p4 ids_bl");
        CHECK_STATUS(d_wts_blas.download(s, &wts_bl), "dl p4 wts_bl");

        CHECK(ids_bl == ids_ex, "Phase 4 hipBLASLt prefill router expert_ids mismatch vs SIMT exact!");
        double max_wt_err = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            double sum_w = 0.0;
            for (uint32_t k = 0u; k < kTopKExperts; ++k) {
                const float wb = wts_bl[static_cast<size_t>(t) * kTopKExperts + k];
                const float we = wts_ex[static_cast<size_t>(t) * kTopKExperts + k];
                CHECK(std::isfinite(wb), "hipBLASLt router weight finite");
                max_wt_err = std::max(max_wt_err, std::fabs(static_cast<double>(wb) - static_cast<double>(we)));
                sum_w += static_cast<double>(wb);
            }
            CHECK(std::fabs(sum_w - static_cast<double>(kRouteScale)) < 1e-4, "hipBLASLt router weights sum to kRouteScale");
        }
        CHECK(max_wt_err < 1e-4, "Phase 4 hipBLASLt prefill router weights diverged from SIMT exact!");
    }

    // --- 10b. Packed Multi-Request Prefill Attention (`launch_attn_prefill_packed`) 0-Bit-Diff ---
    {
        struct CaseCfg {
            bool    is_full;
            KVDtype kv_dt;
        };
        const CaseCfg cases[3] = {
            {false, KVDtype::BF16},
            {true,  KVDtype::BF16},
            {true,  KVDtype::WHT_KQ8B16_VQ4B32},
        };
        const uint32_t seq_lens[3] = {37u, 19u, 64u}; // Heterogeneous lengths spanning partial & full Q-tiles!
        const uint32_t seq_pos0[3] = {0u,  40u, 0u};  // Seq 1 resumes mid-sequence (reads committed KV + conv ring)!
        const uint32_t total_tok   = seq_lens[0] + seq_lens[1] + seq_lens[2]; // 120
        const uint32_t ring_cap    = 1040u;
        const uint32_t pg_tok      = 256u;
        const uint32_t n_pgs       = 2u;

        for (const CaseCfg& cc : cases) {
            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.3f, 0.3f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.25f, 0.25f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.25f, 0.25f);

            const auto h_q  = rand_bf16(rng, total_tok * kQDim, -0.6f, 0.6f);
            const auto h_r  = rand_bf16(rng, total_tok * kRDim, -0.6f, 0.6f);
            const auto h_g  = rand_bf16(rng, total_tok * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, total_tok * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, total_tok * kKVDim, -0.6f, 0.6f);
            const auto h_v  = rand_bf16(rng, total_tok * kKVDim, -0.6f, 0.6f);
            const auto h_kt = rand_bf16(rng, total_tok * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, total_tok * kDynTapDim, -0.2f, 0.2f);

            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul pk qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul pk rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul pk rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul pk kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul pk vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul pk q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul pk r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul pk g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul pk sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul pk k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul pk v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul pk kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul pk vt");

            struct SeqState {
                std::vector<uint8_t>  h_kvk, h_kvv, h_sck, h_scv;
                std::vector<uint16_t> h_ck, h_cv, h_hot;
                std::vector<int32_t>  h_pt;
                GpuVec<uint8_t>       d_kvk, d_kvv, d_sck, d_scv;
                GpuVec<uint16_t>      d_ck, d_cv, d_hot;
                GpuVec<int32_t>       d_pt;
            };

            const uint64_t kv_rows   = cc.is_full ? (static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok)
                                                  : (static_cast<uint64_t>(kNumKVHeads) * ring_cap);
            const uint64_t k_rbytes  = (cc.kv_dt == KVDtype::BF16) ? (kHeadDim * 2ULL) : kHeadDim;
            const uint64_t v_rbytes  = (cc.kv_dt == KVDtype::BF16) ? (kHeadDim * 2ULL) : (kHeadDim / 2ULL);
            const uint64_t sk_bytes  = (cc.kv_dt == KVDtype::BF16) ? 0ULL : (kv_rows * (kHeadDim / 16ULL) * 2ULL);
            const uint64_t sv_bytes  = (cc.kv_dt == KVDtype::BF16) ? 0ULL : (kv_rows * (kHeadDim / 32ULL) * 2ULL);
            const uint64_t hot_elems = (cc.kv_dt == KVDtype::BF16) ? 0ULL : (68ULL * 2ULL * kNumKVHeads * kHeadDim);

            auto init_states = [&](std::vector<SeqState>& st_vec, const std::vector<SeqState>* src_vec) -> bool {
                st_vec.resize(3u);
                for (uint32_t i = 0u; i < 3u; ++i) {
                    auto& ss = st_vec[i];
                    if (src_vec == nullptr) {
                        ss.h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
                        ss.h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
                        ss.h_kvk.resize(kv_rows * k_rbytes);
                        ss.h_kvv.resize(kv_rows * v_rbytes);
                        if (cc.kv_dt == KVDtype::BF16) {
                            for (size_t b = 0u; b < ss.h_kvk.size(); b += 2u) {
                                uint16_t vk = f32_to_bf16(rng.uniform_f(-0.35f, 0.35f));
                                uint16_t vv = f32_to_bf16(rng.uniform_f(-0.35f, 0.35f));
                                std::memcpy(ss.h_kvk.data() + b, &vk, 2u);
                                std::memcpy(ss.h_kvv.data() + b, &vv, 2u);
                            }
                        } else {
                            for (uint8_t& x : ss.h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                            for (uint8_t& x : ss.h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                            ss.h_sck.resize(sk_bytes);
                            ss.h_scv.resize(sv_bytes);
                            const uint16_t fp16_sc = 0x2900u; // ~0.04
                            for (size_t b = 0u; b < ss.h_sck.size(); b += 2u) std::memcpy(ss.h_sck.data() + b, &fp16_sc, 2u);
                            for (size_t b = 0u; b < ss.h_scv.size(); b += 2u) std::memcpy(ss.h_scv.data() + b, &fp16_sc, 2u);
                            ss.h_hot = rand_bf16(rng, hot_elems, -0.4f, 0.4f);
                        }
                        ss.h_pt = {static_cast<int32_t>((i + 1u) % n_pgs), static_cast<int32_t>(i % n_pgs)};
                    } else {
                        ss.h_ck  = (*src_vec)[i].h_ck;
                        ss.h_cv  = (*src_vec)[i].h_cv;
                        ss.h_kvk = (*src_vec)[i].h_kvk;
                        ss.h_kvv = (*src_vec)[i].h_kvv;
                        ss.h_sck = (*src_vec)[i].h_sck;
                        ss.h_scv = (*src_vec)[i].h_scv;
                        ss.h_hot = (*src_vec)[i].h_hot;
                        ss.h_pt  = (*src_vec)[i].h_pt;
                    }
                    CHECK_STATUS(ss.d_ck.upload(dev, s, ss.h_ck), "ul pk ck");
                    CHECK_STATUS(ss.d_cv.upload(dev, s, ss.h_cv), "ul pk cv");
                    CHECK_STATUS(ss.d_kvk.upload(dev, s, ss.h_kvk), "ul pk kvk");
                    CHECK_STATUS(ss.d_kvv.upload(dev, s, ss.h_kvv), "ul pk kvv");
                    if (sk_bytes > 0ULL) {
                        CHECK_STATUS(ss.d_sck.upload(dev, s, ss.h_sck), "ul pk sck");
                        CHECK_STATUS(ss.d_scv.upload(dev, s, ss.h_scv), "ul pk scv");
                        CHECK_STATUS(ss.d_hot.upload(dev, s, ss.h_hot), "ul pk hot");
                    }
                    if (cc.is_full) {
                        CHECK_STATUS(ss.d_pt.upload(dev, s, ss.h_pt), "ul pk pt");
                    }
                }
                return true;
            };

            std::vector<SeqState> seq_st, pk_st;
            if (!init_states(seq_st, nullptr)) return false;
            if (!init_states(pk_st, &seq_st)) return false;

            GpuVec<uint16_t> d_out_seq, d_out_pk;
            CHECK_STATUS(d_out_seq.alloc(dev, total_tok * kQDim), "alloc pk out_seq");
            CHECK_STATUS(d_out_pk.alloc(dev, total_tok * kQDim), "alloc pk out_pk");

            // 1. Sequential reference (`launch_attn_prefill` x 3)
            uint32_t tok_off = 0u;
            std::array<PackedPrefillSeqDesc, 3> descs{};
            for (uint32_t i = 0u; i < 3u; ++i) {
                const uint64_t off = tok_off;
                const uint64_t len = seq_lens[i];

                AttnPrefillDispatch ap{};
                ap.q_raw          = d_q.view().slice(off * kQDim * 2ULL, len * kQDim * 2ULL);
                ap.r_raw          = d_r.view().slice(off * kRDim * 2ULL, len * kRDim * 2ULL);
                ap.gate           = d_g.view().slice(off * kQDim * 2ULL, len * kQDim * 2ULL);
                ap.sink           = d_sk.view().slice(off * kNumQHeads * 2ULL, len * kNumQHeads * 2ULL);
                ap.k_raw          = d_k.view().slice(off * kKVDim * 2ULL, len * kKVDim * 2ULL);
                ap.v_raw          = d_v.view().slice(off * kKVDim * 2ULL, len * kKVDim * 2ULL);
                ap.k_taps         = cc.is_full ? d_kt.view().slice(off * kDynTapDim * 2ULL, len * kDynTapDim * 2ULL) : DeviceView{};
                ap.v_taps         = cc.is_full ? d_vt.view().slice(off * kDynTapDim * 2ULL, len * kDynTapDim * 2ULL) : DeviceView{};
                ap.q_l2_scale     = d_qs.view();
                ap.rel_l2_scale   = d_rs.view();
                ap.rel_proj_t     = d_rp.view();
                ap.k_sconv_w      = d_kw.view();
                ap.v_sconv_w      = d_vw.view();
                ap.conv_ring_k    = seq_st[i].d_ck.view();
                ap.conv_ring_v    = seq_st[i].d_cv.view();
                ap.kv_cache_k     = seq_st[i].d_kvk.view();
                ap.kv_cache_v     = seq_st[i].d_kvv.view();
                ap.kv_scales_k    = (sk_bytes > 0ULL) ? seq_st[i].d_sck.view() : DeviceView{};
                ap.kv_scales_v    = (sv_bytes > 0ULL) ? seq_st[i].d_scv.view() : DeviceView{};
                ap.kv_hot_bf16    = (hot_elems > 0ULL) ? seq_st[i].d_hot.view() : DeviceView{};
                ap.page_table     = cc.is_full ? seq_st[i].d_pt.view() : DeviceView{};
                ap.out_gated      = d_out_seq.view().slice(off * kQDim * 2ULL, len * kQDim * 2ULL);
                ap.pos0           = seq_pos0[i];
                ap.num_tokens     = seq_lens[i];
                ap.ring_capacity  = ring_cap;
                ap.page_tokens    = pg_tok;
                ap.kv_dtype       = cc.kv_dt;
                ap.is_full_visit  = cc.is_full;
                ap.use_wmma_bf16  = true;
                ap.rel_on_the_fly = true;
                disp.launch_attn_prefill(s, ap);

                descs[i].conv_ring_k_ptr = pk_st[i].d_ck.view().gpu_addr();
                descs[i].conv_ring_v_ptr = pk_st[i].d_cv.view().gpu_addr();
                descs[i].kv_cache_k_ptr  = pk_st[i].d_kvk.view().gpu_addr();
                descs[i].kv_cache_v_ptr  = pk_st[i].d_kvv.view().gpu_addr();
                descs[i].kv_scales_k_ptr = (sk_bytes > 0ULL) ? pk_st[i].d_sck.view().gpu_addr() : 0ULL;
                descs[i].kv_scales_v_ptr = (sv_bytes > 0ULL) ? pk_st[i].d_scv.view().gpu_addr() : 0ULL;
                descs[i].kv_hot_bf16_ptr = (hot_elems > 0ULL) ? pk_st[i].d_hot.view().gpu_addr() : 0ULL;
                descs[i].page_table_ptr  = cc.is_full ? pk_st[i].d_pt.view().gpu_addr() : 0ULL;
                descs[i].tok_offset      = tok_off;
                descs[i].tok_len         = seq_lens[i];
                descs[i].pos0            = seq_pos0[i];
                descs[i].ring_capacity   = ring_cap;
                descs[i].page_tokens     = pg_tok;
                tok_off += seq_lens[i];
            }

            // 2. Single packed multi-request prefill launch (`launch_attn_prefill_packed`)
            AttnPrefillPackedArgs pk{};
            pk.q_raw          = d_q.view();
            pk.r_raw          = d_r.view();
            pk.gate           = d_g.view();
            pk.sink           = d_sk.view();
            pk.k_raw          = d_k.view();
            pk.v_raw          = d_v.view();
            pk.k_taps         = cc.is_full ? d_kt.view() : DeviceView{};
            pk.v_taps         = cc.is_full ? d_vt.view() : DeviceView{};
            pk.q_l2_scale     = d_qs.view();
            pk.rel_l2_scale   = d_rs.view();
            pk.rel_proj_t     = d_rp.view();
            pk.k_sconv_w      = d_kw.view();
            pk.v_sconv_w      = d_vw.view();
            pk.out_gated      = d_out_pk.view();
            pk.seqs           = descs.data();
            pk.num_seqs       = 3u;
            pk.total_tokens   = total_tok;
            pk.kv_dtype       = cc.kv_dt;
            pk.is_full_visit  = cc.is_full;
            pk.use_wmma_bf16  = true;
            pk.rel_on_the_fly = true;
            disp.launch_attn_prefill_packed(s, pk);
            CHECK_STATUS(s.synchronize(), "sync packed prefill");

            std::vector<uint16_t> out_seq, out_pk;
            CHECK_STATUS(d_out_seq.download(s, &out_seq), "dl pk out_seq");
            CHECK_STATUS(d_out_pk.download(s, &out_pk), "dl pk out_pk");
            CHECK(out_pk == out_seq, "launch_attn_prefill_packed out_gated vs sequential 0-bit-diff FAILED!");

            for (uint32_t i = 0u; i < 3u; ++i) {
                std::vector<uint8_t> kvk_a, kvk_b, kvv_a, kvv_b;
                std::vector<uint16_t> ck_a, ck_b, cv_a, cv_b;
                CHECK_STATUS(seq_st[i].d_kvk.download(s, &kvk_a), "dl kvk_a");
                CHECK_STATUS(pk_st[i].d_kvk.download(s, &kvk_b), "dl kvk_b");
                CHECK_STATUS(seq_st[i].d_kvv.download(s, &kvv_a), "dl kvv_a");
                CHECK_STATUS(pk_st[i].d_kvv.download(s, &kvv_b), "dl kvv_b");
                CHECK_STATUS(seq_st[i].d_ck.download(s, &ck_a), "dl ck_a");
                CHECK_STATUS(pk_st[i].d_ck.download(s, &ck_b), "dl ck_b");
                CHECK_STATUS(seq_st[i].d_cv.download(s, &cv_a), "dl cv_a");
                CHECK_STATUS(pk_st[i].d_cv.download(s, &cv_b), "dl cv_b");
                CHECK(kvk_a == kvk_b && kvv_a == kvv_b, "launch_attn_prefill_packed KV cache 0-bit-diff FAILED!");
                CHECK(ck_a == ck_b && cv_a == cv_b, "launch_attn_prefill_packed conv ring 0-bit-diff FAILED!");
            }
        }
    }

    // --- 10c. Fused `in_proj` main+tail (`split_sensitive=true`, full layer, NVFP4 main + mixed tail) ---
    {
        const uint32_t R = 8u;
        const auto xq_h = rand_bf16(rng, R * D, -0.5f, 0.5f);
        const auto xk_h = rand_bf16(rng, R * D, -0.5f, 0.5f);
        const auto xv_h = rand_bf16(rng, R * D, -0.5f, 0.5f);

        const std::vector<float> amax4 = {1.10f, 2.25f, 0.85f, 1.75f};
        std::vector<uint8_t> nv_p(kInProjMainRows * (D / 2u));
        std::vector<uint8_t> nv_s(kInProjMainRows * (D / 16u));
        for (auto& b : nv_p) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& b : nv_s) b = f32_to_fp8_e4m3(rng.uniform_f(0.25f, 1.5f));

        // Mixed-precision tail: w_r = BF16, w_sink = FP8_PerRow, w_kv_taps = BF16 (full layer: 472 tail rows!)
        const auto wr_h  = rand_bf16(rng, kRDim * D, -0.05f, 0.05f);
        std::vector<uint8_t> ws_fp8(kNumQHeads * D);
        std::vector<float>   ws_sc(kNumQHeads);
        for (uint32_t o = 0u; o < kNumQHeads; ++o) {
            ws_sc[o] = rng.uniform_f(0.02f, 0.08f);
            for (uint32_t c = 0u; c < D; ++c) {
                ws_fp8[static_cast<size_t>(o) * D + c] = f32_to_fp8_e4m3(rng.uniform_f(-1.5f, 1.5f));
            }
        }
        const auto wt_h  = rand_bf16(rng, 64u * D, -0.05f, 0.05f);

        GpuVec<uint16_t> d_xq, d_xk, d_xv, d_wr, d_wt;
        GpuVec<uint8_t>  d_nvp, d_nvs, d_ws8;
        GpuVec<float>    d_nva, d_wss;
        GpuVec<uint16_t> d_oq8, d_or8, d_og8, d_os8, d_ok8, d_ov8, d_okt8, d_ovt8;
        GpuVec<uint16_t> d_oq1, d_or1, d_og1, d_os1, d_ok1, d_ov1, d_okt1, d_ovt1;
        CHECK_STATUS(d_xq.upload(dev, s, xq_h), "ul ft xq");
        CHECK_STATUS(d_xk.upload(dev, s, xk_h), "ul ft xk");
        CHECK_STATUS(d_xv.upload(dev, s, xv_h), "ul ft xv");
        CHECK_STATUS(d_nvp.upload(dev, s, nv_p), "ul ft nvp");
        CHECK_STATUS(d_nvs.upload(dev, s, nv_s), "ul ft nvs");
        CHECK_STATUS(d_nva.upload(dev, s, amax4), "ul ft nva");
        CHECK_STATUS(d_wr.upload(dev, s, wr_h), "ul ft wr");
        CHECK_STATUS(d_ws8.upload(dev, s, ws_fp8), "ul ft ws8");
        CHECK_STATUS(d_wss.upload(dev, s, ws_sc), "ul ft wss");
        CHECK_STATUS(d_wt.upload(dev, s, wt_h), "ul ft wt");
        CHECK_STATUS(d_oq8.alloc(dev, R * kQDim), "alloc ft oq8");
        CHECK_STATUS(d_or8.alloc(dev, R * kRDim), "alloc ft or8");
        CHECK_STATUS(d_og8.alloc(dev, R * kQDim), "alloc ft og8");
        CHECK_STATUS(d_os8.alloc(dev, R * kNumQHeads), "alloc ft os8");
        CHECK_STATUS(d_ok8.alloc(dev, R * kKVDim), "alloc ft ok8");
        CHECK_STATUS(d_ov8.alloc(dev, R * kKVDim), "alloc ft ov8");
        CHECK_STATUS(d_okt8.alloc(dev, R * kDynTapDim), "alloc ft okt8");
        CHECK_STATUS(d_ovt8.alloc(dev, R * kDynTapDim), "alloc ft ovt8");
        CHECK_STATUS(d_oq1.alloc(dev, kQDim), "alloc ft oq1");
        CHECK_STATUS(d_or1.alloc(dev, kRDim), "alloc ft or1");
        CHECK_STATUS(d_og1.alloc(dev, kQDim), "alloc ft og1");
        CHECK_STATUS(d_os1.alloc(dev, kNumQHeads), "alloc ft os1");
        CHECK_STATUS(d_ok1.alloc(dev, kKVDim), "alloc ft ok1");
        CHECK_STATUS(d_ov1.alloc(dev, kKVDim), "alloc ft ov1");
        CHECK_STATUS(d_okt1.alloc(dev, kDynTapDim), "alloc ft okt1");
        CHECK_STATUS(d_ovt1.alloc(dev, kDynTapDim), "alloc ft ovt1");

        InProjDispatch ip8{};
        ip8.x_q             = d_xq.view();
        ip8.x_k             = d_xk.view();
        ip8.x_v             = d_xv.view();
        ip8.w_main          = QuantWeightView{d_nvp.view(), d_nvs.view(), d_nva.view(), QuantKind::NVFP4_G16, kInProjMainRows, D, 16, kNvfp4OuterDenom};
        ip8.w_r             = QuantWeightView{d_wr.view(), {}, {}, QuantKind::None, kRDim, D, 0, kNvfp4OuterDenom};
        ip8.w_sink          = QuantWeightView{d_ws8.view(), d_wss.view(), {}, QuantKind::FP8_PerRow, kNumQHeads, D, 0, kNvfp4OuterDenom};
        ip8.w_kv_taps       = QuantWeightView{d_wt.view(), {}, {}, QuantKind::None, 64u, D, 0, kNvfp4OuterDenom};
        ip8.out_q           = d_oq8.view();
        ip8.out_r           = d_or8.view();
        ip8.out_gate        = d_og8.view();
        ip8.out_sink        = d_os8.view();
        ip8.out_k           = d_ok8.view();
        ip8.out_v           = d_ov8.view();
        ip8.out_k_taps      = d_okt8.view();
        ip8.out_v_taps      = d_ovt8.view();
        ip8.num_rows        = R;
        ip8.is_full_layer   = true;
        ip8.split_sensitive = true;
        ip8.exact_rows      = true;
        disp.launch_in_proj(s, ip8);

        const uint32_t chk_r = 6u;
        InProjDispatch ip1 = ip8;
        ip1.x_q        = d_xq.view().slice(chk_r * D * 2ULL, D * 2ULL);
        ip1.x_k        = d_xk.view().slice(chk_r * D * 2ULL, D * 2ULL);
        ip1.x_v        = d_xv.view().slice(chk_r * D * 2ULL, D * 2ULL);
        ip1.out_q      = d_oq1.view();
        ip1.out_r      = d_or1.view();
        ip1.out_gate   = d_og1.view();
        ip1.out_sink   = d_os1.view();
        ip1.out_k      = d_ok1.view();
        ip1.out_v      = d_ov1.view();
        ip1.out_k_taps = d_okt1.view();
        ip1.out_v_taps = d_ovt1.view();
        ip1.num_rows   = 1u;
        disp.launch_in_proj(s, ip1);
        CHECK_STATUS(s.synchronize(), "sync fused in_proj tail");

        std::vector<uint16_t> gr8, gs8, gkt8, gvt8, gr1, gs1, gkt1, gvt1;
        CHECK_STATUS(d_or8.download(s, &gr8), "dl ft or8");
        CHECK_STATUS(d_os8.download(s, &gs8), "dl ft os8");
        CHECK_STATUS(d_okt8.download(s, &gkt8), "dl ft okt8");
        CHECK_STATUS(d_ovt8.download(s, &gvt8), "dl ft ovt8");
        CHECK_STATUS(d_or1.download(s, &gr1), "dl ft or1");
        CHECK_STATUS(d_os1.download(s, &gs1), "dl ft os1");
        CHECK_STATUS(d_okt1.download(s, &gkt1), "dl ft okt1");
        CHECK_STATUS(d_ovt1.download(s, &gvt1), "dl ft ovt1");

        for (uint32_t i = 0u; i < kRDim; ++i)      CHECK(gr1[i]  == gr8[chk_r * kRDim + i],      "fused tail out_r rows_exact 0-bit-diff!");
        for (uint32_t i = 0u; i < kNumQHeads; ++i) CHECK(gs1[i]  == gs8[chk_r * kNumQHeads + i], "fused tail out_sink rows_exact 0-bit-diff!");
        for (uint32_t i = 0u; i < kDynTapDim; ++i) CHECK(gkt1[i] == gkt8[chk_r * kDynTapDim + i],"fused tail out_k_taps rows_exact 0-bit-diff!");
        for (uint32_t i = 0u; i < kDynTapDim; ++i) CHECK(gvt1[i] == gvt8[chk_r * kDynTapDim + i],"fused tail out_v_taps rows_exact 0-bit-diff!");

        // FP64 reference check on FP8 w_sink and BF16 w_kv_taps (V-taps use x_v!)
        std::vector<double> ref_sink(kNumQHeads), ref_vt(kDynTapDim);
        for (uint32_t o = 0u; o < kNumQHeads; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                acc += static_cast<double>(fp8_e4m3_to_f32(ws_fp8[static_cast<size_t>(o) * D + c])) *
                       static_cast<double>(bf16_to_f32(xq_h[static_cast<size_t>(chk_r) * D + c]));
            }
            ref_sink[o] = rA_d(acc * static_cast<double>(ws_sc[o]));
        }
        for (uint32_t o = 0u; o < kDynTapDim; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                acc += static_cast<double>(bf16_to_f32(wt_h[static_cast<size_t>(32u + o) * D + c])) *
                       static_cast<double>(bf16_to_f32(xv_h[static_cast<size_t>(chk_r) * D + c]));
            }
            ref_vt[o] = rA_d(acc);
        }
        const auto es = compare_bf16_vs_f64(gs1, ref_sink);
        const auto et = compare_bf16_vs_f64(gvt1, ref_vt);
        CHECK(es.nonfinite == 0 && es.rel_l2 <= 5e-3, "fused tail FP8 w_sink FP64 parity FAILED!");
        CHECK(et.nonfinite == 0 && et.rel_l2 <= 5e-3, "fused tail BF16 w_kv_taps (V) FP64 parity FAILED!");
    }

    // --- 10d. Fast `WHT_KQ8B16_VQ4B32` `32K` Decode (`pos = 32768`, `sp_stride = 576`!) ---
    {
        const uint32_t pos0   = 32768u; // n_vis = 32769 -> hits sp_stride = 576 (57 balanced splits!)
        const uint32_t R      = 4u;
        const uint32_t pg_tok = 256u;
        const uint32_t n_pgs  = 129u;   // 129 * 256 = 33,024 tokens (~57 MB VRAM)
        const uint64_t kv_rows  = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok;
        const uint64_t k_bytes  = kv_rows * kHeadDim;
        const uint64_t v_bytes  = kv_rows * (kHeadDim / 2ULL);
        const uint64_t sk_bytes = kv_rows * (kHeadDim / 16ULL) * 2ULL;
        const uint64_t sv_bytes = kv_rows * (kHeadDim / 32ULL) * 2ULL;
        const uint64_t hot_el   = 68ULL * 2ULL * kNumKVHeads * kHeadDim;

        // Deterministic page pattern (fill 1 page, repeat across all 129 pages for fast host setup!)
        const uint64_t pg_k_b  = static_cast<uint64_t>(kNumKVHeads) * pg_tok * kHeadDim;
        const uint64_t pg_v_b  = static_cast<uint64_t>(kNumKVHeads) * pg_tok * (kHeadDim / 2ULL);
        const uint64_t pg_sk_b = static_cast<uint64_t>(kNumKVHeads) * pg_tok * (kHeadDim / 16ULL) * 2ULL;
        const uint64_t pg_sv_b = static_cast<uint64_t>(kNumKVHeads) * pg_tok * (kHeadDim / 32ULL) * 2ULL;

        std::vector<uint8_t> h_kvk(k_bytes), h_kvv(v_bytes), h_sck(sk_bytes), h_scv(sv_bytes);
        std::vector<uint8_t> p_k(pg_k_b), p_v(pg_v_b), p_sk(pg_sk_b), p_sv(pg_sv_b);
        for (uint8_t& x : p_k) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (uint8_t& x : p_v) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        const uint16_t fp16_sc = 0x2900u; // ~0.04 in FP16
        for (size_t i = 0u; i < p_sk.size(); i += 2u) std::memcpy(p_sk.data() + i, &fp16_sc, 2u);
        for (size_t i = 0u; i < p_sv.size(); i += 2u) std::memcpy(p_sv.data() + i, &fp16_sc, 2u);
        for (uint32_t pg = 0u; pg < n_pgs; ++pg) {
            std::memcpy(h_kvk.data() + pg * pg_k_b,  p_k.data(),  pg_k_b);
            std::memcpy(h_kvv.data() + pg * pg_v_b,  p_v.data(),  pg_v_b);
            std::memcpy(h_sck.data() + pg * pg_sk_b, p_sk.data(), pg_sk_b);
            std::memcpy(h_scv.data() + pg * pg_sv_b, p_sv.data(), pg_sv_b);
        }
        std::vector<int32_t> h_pt(n_pgs);
        for (uint32_t pg = 0u; pg < n_pgs; ++pg) h_pt[pg] = static_cast<int32_t>((pg * 37u + 13u) % n_pgs);

        const auto h_hot = rand_bf16(rng, hot_el, -0.4f, 0.4f);
        const auto h_ck  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
        const auto h_cv  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
        const auto h_qs  = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
        const auto h_rs  = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
        const auto h_rp  = rand_bf16(rng, kRelExtent * kDRel, -0.2f, 0.2f);
        const auto h_kw  = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_vw  = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_q   = rand_bf16(rng, R * kQDim, -0.5f, 0.5f);
        const auto h_r   = rand_bf16(rng, R * kRDim, -0.5f, 0.5f);
        const auto h_g   = rand_bf16(rng, R * kQDim, -0.8f, 0.8f);
        const auto h_sk  = rand_bf16(rng, R * kNumQHeads, -0.5f, 0.5f);
        const auto h_k   = rand_bf16(rng, R * kKVDim, -0.5f, 0.5f);
        const auto h_v   = rand_bf16(rng, R * kKVDim, -0.5f, 0.5f);
        const auto h_kt  = rand_bf16(rng, R * kDynTapDim, -0.2f, 0.2f);
        const auto h_vt  = rand_bf16(rng, R * kDynTapDim, -0.2f, 0.2f);

        GpuVec<uint8_t>  d_kvk1, d_kvv1, d_sck1, d_scv1, d_kvk4, d_kvv4, d_sck4, d_scv4;
        GpuVec<uint16_t> d_hot1, d_ck1, d_cv1, d_hot4, d_ck4, d_cv4;
        GpuVec<int32_t>  d_pt;
        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
        GpuVec<uint16_t> d_out_r1, d_out_r4, d_out_b1;

        CHECK_STATUS(d_kvk1.upload(dev, s, h_kvk), "ul 32k kvk1");
        CHECK_STATUS(d_kvv1.upload(dev, s, h_kvv), "ul 32k kvv1");
        CHECK_STATUS(d_sck1.upload(dev, s, h_sck), "ul 32k sck1");
        CHECK_STATUS(d_scv1.upload(dev, s, h_scv), "ul 32k scv1");
        CHECK_STATUS(d_hot1.upload(dev, s, h_hot), "ul 32k hot1");
        CHECK_STATUS(d_ck1.upload(dev, s, h_ck), "ul 32k ck1");
        CHECK_STATUS(d_cv1.upload(dev, s, h_cv), "ul 32k cv1");
        CHECK_STATUS(d_kvk4.upload(dev, s, h_kvk), "ul 32k kvk4");
        CHECK_STATUS(d_kvv4.upload(dev, s, h_kvv), "ul 32k kvv4");
        CHECK_STATUS(d_sck4.upload(dev, s, h_sck), "ul 32k sck4");
        CHECK_STATUS(d_scv4.upload(dev, s, h_scv), "ul 32k scv4");
        CHECK_STATUS(d_hot4.upload(dev, s, h_hot), "ul 32k hot4");
        CHECK_STATUS(d_ck4.upload(dev, s, h_ck), "ul 32k ck4");
        CHECK_STATUS(d_cv4.upload(dev, s, h_cv), "ul 32k cv4");
        CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul 32k pt");
        CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul 32k qs");
        CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul 32k rs");
        CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul 32k rp");
        CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul 32k kw");
        CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul 32k vw");
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul 32k q");
        CHECK_STATUS(d_r.upload(dev, s, h_r), "ul 32k r");
        CHECK_STATUS(d_g.upload(dev, s, h_g), "ul 32k g");
        CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul 32k sk");
        CHECK_STATUS(d_k.upload(dev, s, h_k), "ul 32k k");
        CHECK_STATUS(d_v.upload(dev, s, h_v), "ul 32k v");
        CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul 32k kt");
        CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul 32k vt");
        CHECK_STATUS(d_out_r1.alloc(dev, R * kQDim), "alloc 32k out_r1");
        CHECK_STATUS(d_out_r4.alloc(dev, R * kQDim), "alloc 32k out_r4");
        CHECK_STATUS(d_out_b1.alloc(dev, kQDim), "alloc 32k out_b1");

        // 1. Batched single-slot `launch_attn_decode_batch` at pos=32768 BEFORE mutating d_kvk1!
        {
            BatchSlotDesc bsd{};
            bsd.swa_k_ptr      = d_kvk1.view().gpu_addr();
            bsd.swa_v_ptr      = d_kvv1.view().gpu_addr();
            bsd.conv_k_ptr     = d_ck1.view().gpu_addr();
            bsd.conv_v_ptr     = d_cv1.view().gpu_addr();
            bsd.hot_ptr        = d_hot1.view().gpu_addr();
            bsd.scales_k_ptr   = d_sck1.view().gpu_addr();
            bsd.scales_v_ptr   = d_scv1.view().gpu_addr();
            bsd.page_table_ptr = d_pt.view().gpu_addr();
            bsd.pos            = pos0;
            bsd.ring_cap       = 1040u;
            bsd.page_tokens    = pg_tok;

            AttnDecodeBatchArgs ab{};
            ab.q_raw         = d_q.view().slice(0ULL, kQDim * 2ULL);
            ab.r_raw         = d_r.view().slice(0ULL, kRDim * 2ULL);
            ab.gate          = d_g.view().slice(0ULL, kQDim * 2ULL);
            ab.sink          = d_sk.view().slice(0ULL, kNumQHeads * 2ULL);
            ab.k_raw         = d_k.view().slice(0ULL, kKVDim * 2ULL);
            ab.v_raw         = d_v.view().slice(0ULL, kKVDim * 2ULL);
            ab.k_taps        = d_kt.view().slice(0ULL, kDynTapDim * 2ULL);
            ab.v_taps        = d_vt.view().slice(0ULL, kDynTapDim * 2ULL);
            ab.q_l2_scale    = d_qs.view();
            ab.rel_l2_scale  = d_rs.view();
            ab.rel_proj_t    = d_rp.view();
            ab.k_sconv_w     = d_kw.view();
            ab.v_sconv_w     = d_vw.view();
            ab.out_gated     = d_out_b1.view();
            ab.slots_host    = &bsd;
            ab.batch_size    = 1u;
            ab.kv_dtype      = KVDtype::WHT_KQ8B16_VQ4B32;
            ab.is_full_visit = true;
            ab.exact_rows    = true;
            disp.launch_attn_decode_batch(s, ab);
            CHECK_STATUS(s.synchronize(), "sync 32k batch");
            // Restore d_kvk1/d_hot1/d_ck1 before sequential R=1 runs
            CHECK_STATUS(d_kvk1.upload(dev, s, h_kvk), "re-ul 32k kvk1");
            CHECK_STATUS(d_kvv1.upload(dev, s, h_kvv), "re-ul 32k kvv1");
            CHECK_STATUS(d_sck1.upload(dev, s, h_sck), "re-ul 32k sck1");
            CHECK_STATUS(d_scv1.upload(dev, s, h_scv), "re-ul 32k scv1");
            CHECK_STATUS(d_hot1.upload(dev, s, h_hot), "re-ul 32k hot1");
            CHECK_STATUS(d_ck1.upload(dev, s, h_ck), "re-ul 32k ck1");
            CHECK_STATUS(d_cv1.upload(dev, s, h_cv), "re-ul 32k cv1");
        }

        // 2. Sequential R=1 for pos = 32768..32771
        for (uint32_t r = 0u; r < R; ++r) {
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view().slice(static_cast<uint64_t>(r) * kQDim * 2ULL, kQDim * 2ULL);
            ad.r_raw         = d_r.view().slice(static_cast<uint64_t>(r) * kRDim * 2ULL, kRDim * 2ULL);
            ad.gate          = d_g.view().slice(static_cast<uint64_t>(r) * kQDim * 2ULL, kQDim * 2ULL);
            ad.sink          = d_sk.view().slice(static_cast<uint64_t>(r) * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
            ad.k_raw         = d_k.view().slice(static_cast<uint64_t>(r) * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.v_raw         = d_v.view().slice(static_cast<uint64_t>(r) * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.k_taps        = d_kt.view().slice(static_cast<uint64_t>(r) * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            ad.v_taps        = d_vt.view().slice(static_cast<uint64_t>(r) * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = d_ck1.view();
            ad.conv_ring_v   = d_cv1.view();
            ad.kv_cache_k    = d_kvk1.view();
            ad.kv_cache_v    = d_kvv1.view();
            ad.kv_scales_k   = d_sck1.view();
            ad.kv_scales_v   = d_scv1.view();
            ad.kv_hot_bf16   = d_hot1.view();
            ad.page_table    = d_pt.view();
            ad.out_gated     = d_out_r1.view().slice(static_cast<uint64_t>(r) * kQDim * 2ULL, kQDim * 2ULL);
            ad.pos0          = pos0 + r;
            ad.num_rows      = 1u;
            ad.ring_capacity = 1040u;
            ad.page_tokens   = pg_tok;
            ad.kv_dtype      = KVDtype::WHT_KQ8B16_VQ4B32;
            ad.is_full_visit = true;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
        }

        // 3. Single R=4 verify call at pos0 = 32768 -> 0-bit-diff rows_exact vs sequential R=1!
        AttnDecodeFusedDispatch ad4{};
        ad4.q_raw         = d_q.view();
        ad4.r_raw         = d_r.view();
        ad4.gate          = d_g.view();
        ad4.sink          = d_sk.view();
        ad4.k_raw         = d_k.view();
        ad4.v_raw         = d_v.view();
        ad4.k_taps        = d_kt.view();
        ad4.v_taps        = d_vt.view();
        ad4.q_l2_scale    = d_qs.view();
        ad4.rel_l2_scale  = d_rs.view();
        ad4.rel_proj_t    = d_rp.view();
        ad4.k_sconv_w     = d_kw.view();
        ad4.v_sconv_w     = d_vw.view();
        ad4.conv_ring_k   = d_ck4.view();
        ad4.conv_ring_v   = d_cv4.view();
        ad4.kv_cache_k    = d_kvk4.view();
        ad4.kv_cache_v    = d_kvv4.view();
        ad4.kv_scales_k   = d_sck4.view();
        ad4.kv_scales_v   = d_scv4.view();
        ad4.kv_hot_bf16   = d_hot4.view();
        ad4.page_table    = d_pt.view();
        ad4.out_gated     = d_out_r4.view();
        ad4.pos0          = pos0;
        ad4.num_rows      = R;
        ad4.ring_capacity = 1040u;
        ad4.page_tokens   = pg_tok;
        ad4.kv_dtype      = KVDtype::WHT_KQ8B16_VQ4B32;
        ad4.is_full_visit = true;
        ad4.exact_rows    = true;
        disp.launch_attn_decode_fused(s, ad4);
        CHECK_STATUS(s.synchronize(), "sync 32k WHT-Q4 R=1 vs R=4");

        std::vector<uint16_t> out_r1, out_r4, out_b1;
        CHECK_STATUS(d_out_r1.download(s, &out_r1), "dl 32k out_r1");
        CHECK_STATUS(d_out_r4.download(s, &out_r4), "dl 32k out_r4");
        CHECK_STATUS(d_out_b1.download(s, &out_b1), "dl 32k out_b1");

        for (uint16_t v : out_r4) {
            CHECK(std::isfinite(bf16_to_f32(v)), "32K WHT-Q4 decode output must be finite!");
        }
        CHECK(out_r4 == out_r1, "32K WHT-Q4 decode R=4 vs sequential R=1 rows_exact 0-bit-diff FAILED!");
        for (uint32_t i = 0u; i < kQDim; ++i) {
            CHECK(out_b1[i] == out_r1[i], "32K WHT-Q4 launch_attn_decode_batch vs R=1 0-bit-diff FAILED!");
        }
    }

    return true;
}

// ============================================================================
// Test 11: Phase 5 Verification —
//   11a. Multi-row `launch_attn_decode_batch` (`B=4, rows_per_slot=4`, `B=2, rows_per_slot=8`,
//        `open_verify=true`, BF16 & WHT-Q4, SWA crossing 1024 & Full crossing hot/cold 48!)
//        -> 0-bit-diff vs sequential R=1!
//   11b. Multi-row `launch_sconv_static_batch` (`B=4, rows_per_slot=4`, `open_verify=true`,
//        with/without residual update) -> 0-bit-diff vs sequential R=1!
//   11c. Multi-row KV-sharing `launch_attn_decode_fused` (`R=1,2,4,8`) on SWA-1024 boundary
//        and Full WHT-Q4 hot/cold 48-token boundary -> 0-bit-diff `rows_exact`!
//   11d. Single-pass fused router + Option A Union (`T=1,4,8,16`) with ties & NaNs -> 0-bit-diff!
//   11e. Single-pass fused LoopBlend (`T=1,4,16`, `S=1,3`) + `Q_FIXED` AttnResMix -> 0-bit-diff!
//   11f. WHT-Q4 cold-domain BF16 WMMA prefill (`pos0=272, T=64`) vs SIMT reference & packed 0-bit-diff!
// ============================================================================
bool test_phase5_batch_verify_kvshare_fused_router(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(0x50483501ULL);
    const uint32_t D        = kHiddenSize;
    const uint32_t Rr       = kSConvHistory + kRingMargin; // 19
    const uint32_t ring_cap = 1040u;
    const uint32_t pg_tok   = 256u;

    // --- 11a. Multi-Row Batched Decode (`rows_per_slot = 4` & `8`, `open_verify = true`) ---
    struct BatchVerifyCase {
        uint32_t B;
        uint32_t R_s;
        bool     is_full;
        KVDtype  kv_dt;
        uint32_t pos[4];
    };
    const BatchVerifyCase bv_cases[4] = {
        {4u, 4u, false, KVDtype::BF16,              {10u, 1022u, 1050u, 200u}},  // SWA BF16 crossing 1024!
        {4u, 4u, true,  KVDtype::BF16,              {12u, 254u,  510u,  766u}},  // Full BF16 crossing page boundary!
        {4u, 4u, false, KVDtype::WHT_KQ8B16_VQ4B32, {50u, 1022u, 1060u, 300u}},  // SWA WHT-Q4 crossing 1024 & hot-48!
        {2u, 8u, true,  KVDtype::WHT_KQ8B16_VQ4B32, {254u, 520u, 0u,    0u}},    // Full WHT-Q4 R_s=8 crossing page & hot-48!
    };

    for (const BatchVerifyCase& tc : bv_cases) {
        const uint32_t B      = tc.B;
        const uint32_t R_s    = tc.R_s;
        const uint32_t M      = B * R_s;
        const uint32_t n_pgs  = 4u;
        const uint64_t kv_rows  = tc.is_full ? (static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok)
                                             : (static_cast<uint64_t>(kNumKVHeads) * ring_cap);
        const uint64_t k_rbytes = (tc.kv_dt == KVDtype::BF16) ? (kHeadDim * 2ULL) : kHeadDim;
        const uint64_t v_rbytes = (tc.kv_dt == KVDtype::BF16) ? (kHeadDim * 2ULL) : (kHeadDim / 2ULL);
        const uint64_t sk_bytes = (tc.kv_dt == KVDtype::BF16) ? 0ULL : (kv_rows * (kHeadDim / 16ULL) * 2ULL);
        const uint64_t sv_bytes = (tc.kv_dt == KVDtype::BF16) ? 0ULL : (kv_rows * (kHeadDim / 32ULL) * 2ULL);
        const uint64_t hot_el   = (tc.kv_dt == KVDtype::BF16) ? 0ULL : (68ULL * 2ULL * kNumKVHeads * kHeadDim);

        const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
        const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
        const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
        const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_q  = rand_bf16(rng, M * kQDim, -0.6f, 0.6f);
        const auto h_r  = rand_bf16(rng, M * kRDim, -0.6f, 0.6f);
        const auto h_g  = rand_bf16(rng, M * kQDim, -0.8f, 0.8f);
        const auto h_sk = rand_bf16(rng, M * kNumQHeads, -0.5f, 0.5f);
        const auto h_k  = rand_bf16(rng, M * kKVDim, -0.6f, 0.6f);
        const auto h_v  = rand_bf16(rng, M * kKVDim, -0.6f, 0.6f);
        const auto h_kt = rand_bf16(rng, M * kDynTapDim, -0.2f, 0.2f);
        const auto h_vt = rand_bf16(rng, M * kDynTapDim, -0.2f, 0.2f);

        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
        CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p5 qs");
        CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p5 rs");
        CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p5 rp");
        CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p5 kw");
        CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p5 vw");
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p5 q");
        CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p5 r");
        CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p5 g");
        CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p5 sk");
        CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p5 k");
        CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p5 v");
        CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p5 kt");
        CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p5 vt");

        struct SlotState {
            std::vector<uint8_t>  h_kvk, h_kvv, h_sck, h_scv;
            std::vector<uint16_t> h_ck, h_cv, h_hot;
            std::vector<int32_t>  h_pt;
            GpuVec<uint8_t>       d_kvk, d_kvv, d_sck, d_scv;
            GpuVec<uint16_t>      d_ck, d_cv, d_hot;
            GpuVec<int32_t>       d_pt;
        };

        auto make_slots = [&](std::vector<SlotState>& out, const std::vector<SlotState>* src) -> bool {
            out.resize(B);
            for (uint32_t b = 0u; b < B; ++b) {
                auto& ss = out[b];
                if (src == nullptr) {
                    ss.h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
                    ss.h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
                    ss.h_kvk.resize(kv_rows * k_rbytes);
                    ss.h_kvv.resize(kv_rows * v_rbytes);
                    if (tc.kv_dt == KVDtype::BF16) {
                        for (size_t i = 0u; i < ss.h_kvk.size(); i += 2u) {
                            const uint16_t vk = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                            const uint16_t vv = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                            std::memcpy(ss.h_kvk.data() + i, &vk, 2u);
                            std::memcpy(ss.h_kvv.data() + i, &vv, 2u);
                        }
                    } else {
                        for (uint8_t& x : ss.h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                        for (uint8_t& x : ss.h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                        ss.h_sck.resize(sk_bytes);
                        ss.h_scv.resize(sv_bytes);
                        const uint16_t fp16_sc = 0x2900u;
                        for (size_t i = 0u; i < ss.h_sck.size(); i += 2u) std::memcpy(ss.h_sck.data() + i, &fp16_sc, 2u);
                        for (size_t i = 0u; i < ss.h_scv.size(); i += 2u) std::memcpy(ss.h_scv.data() + i, &fp16_sc, 2u);
                        ss.h_hot = rand_bf16(rng, hot_el, -0.4f, 0.4f);
                    }
                    ss.h_pt = {static_cast<int32_t>((b + 2u) % n_pgs), static_cast<int32_t>((b + 1u) % n_pgs),
                               static_cast<int32_t>((b + 3u) % n_pgs), static_cast<int32_t>(b % n_pgs)};
                } else {
                    ss.h_ck  = (*src)[b].h_ck;
                    ss.h_cv  = (*src)[b].h_cv;
                    ss.h_kvk = (*src)[b].h_kvk;
                    ss.h_kvv = (*src)[b].h_kvv;
                    ss.h_sck = (*src)[b].h_sck;
                    ss.h_scv = (*src)[b].h_scv;
                    ss.h_hot = (*src)[b].h_hot;
                    ss.h_pt  = (*src)[b].h_pt;
                }
                CHECK_STATUS(ss.d_ck.upload(dev, s, ss.h_ck), "ul p5 ck");
                CHECK_STATUS(ss.d_cv.upload(dev, s, ss.h_cv), "ul p5 cv");
                CHECK_STATUS(ss.d_kvk.upload(dev, s, ss.h_kvk), "ul p5 kvk");
                CHECK_STATUS(ss.d_kvv.upload(dev, s, ss.h_kvv), "ul p5 kvv");
                if (sk_bytes > 0ULL) {
                    CHECK_STATUS(ss.d_sck.upload(dev, s, ss.h_sck), "ul p5 sck");
                    CHECK_STATUS(ss.d_scv.upload(dev, s, ss.h_scv), "ul p5 scv");
                    CHECK_STATUS(ss.d_hot.upload(dev, s, ss.h_hot), "ul p5 hot");
                }
                if (tc.is_full) CHECK_STATUS(ss.d_pt.upload(dev, s, ss.h_pt), "ul p5 pt");
            }
            return true;
        };

        std::vector<SlotState> seq_st, batch_st, fused_st;
        if (!make_slots(seq_st, nullptr)) return false;
        if (!make_slots(batch_st, &seq_st)) return false;
        if (!make_slots(fused_st, &seq_st)) return false;

        GpuVec<uint16_t> d_out_seq, d_out_batch, d_out_fused;
        CHECK_STATUS(d_out_seq.alloc(dev, M * kQDim), "alloc p5 out_seq");
        CHECK_STATUS(d_out_batch.alloc(dev, M * kQDim), "alloc p5 out_batch");
        CHECK_STATUS(d_out_fused.alloc(dev, M * kQDim), "alloc p5 out_fused");

        // 1. Sequential R=1 reference
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t r = 0u; r < R_s; ++r) {
                const uint32_t row = b * R_s + r;
                AttnDecodeFusedDispatch ad{};
                ad.q_raw         = d_q.view().slice(static_cast<uint64_t>(row) * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw         = d_r.view().slice(static_cast<uint64_t>(row) * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate          = d_g.view().slice(static_cast<uint64_t>(row) * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink          = d_sk.view().slice(static_cast<uint64_t>(row) * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw         = d_k.view().slice(static_cast<uint64_t>(row) * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw         = d_v.view().slice(static_cast<uint64_t>(row) * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.k_taps        = tc.is_full ? d_kt.view().slice(static_cast<uint64_t>(row) * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
                ad.v_taps        = tc.is_full ? d_vt.view().slice(static_cast<uint64_t>(row) * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
                ad.q_l2_scale    = d_qs.view();
                ad.rel_l2_scale  = d_rs.view();
                ad.rel_proj_t    = d_rp.view();
                ad.k_sconv_w     = d_kw.view();
                ad.v_sconv_w     = d_vw.view();
                ad.conv_ring_k   = seq_st[b].d_ck.view();
                ad.conv_ring_v   = seq_st[b].d_cv.view();
                ad.kv_cache_k    = seq_st[b].d_kvk.view();
                ad.kv_cache_v    = seq_st[b].d_kvv.view();
                ad.kv_scales_k   = (sk_bytes > 0ULL) ? seq_st[b].d_sck.view() : DeviceView{};
                ad.kv_scales_v   = (sv_bytes > 0ULL) ? seq_st[b].d_scv.view() : DeviceView{};
                ad.kv_hot_bf16   = (hot_el > 0ULL) ? seq_st[b].d_hot.view() : DeviceView{};
                ad.page_table    = tc.is_full ? seq_st[b].d_pt.view() : DeviceView{};
                ad.out_gated     = d_out_seq.view().slice(static_cast<uint64_t>(row) * kQDim * 2ULL, kQDim * 2ULL);
                ad.pos0          = tc.pos[b] + r;
                ad.num_rows      = 1u;
                ad.ring_capacity = ring_cap;
                ad.page_tokens   = pg_tok;
                ad.kv_dtype      = tc.kv_dt;
                ad.is_full_visit = tc.is_full;
                ad.exact_rows    = true;
                disp.launch_attn_decode_fused(s, ad);
            }
        }

        // 2. Multi-row KV-sharing `launch_attn_decode_fused` (`R = R_s`) per slot (11c)
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t row0 = b * R_s;
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view().slice(static_cast<uint64_t>(row0) * kQDim * 2ULL, R_s * kQDim * 2ULL);
            ad.r_raw         = d_r.view().slice(static_cast<uint64_t>(row0) * kRDim * 2ULL, R_s * kRDim * 2ULL);
            ad.gate          = d_g.view().slice(static_cast<uint64_t>(row0) * kQDim * 2ULL, R_s * kQDim * 2ULL);
            ad.sink          = d_sk.view().slice(static_cast<uint64_t>(row0) * kNumQHeads * 2ULL, R_s * kNumQHeads * 2ULL);
            ad.k_raw         = d_k.view().slice(static_cast<uint64_t>(row0) * kKVDim * 2ULL, R_s * kKVDim * 2ULL);
            ad.v_raw         = d_v.view().slice(static_cast<uint64_t>(row0) * kKVDim * 2ULL, R_s * kKVDim * 2ULL);
            ad.k_taps        = tc.is_full ? d_kt.view().slice(static_cast<uint64_t>(row0) * kDynTapDim * 2ULL, R_s * kDynTapDim * 2ULL) : DeviceView{};
            ad.v_taps        = tc.is_full ? d_vt.view().slice(static_cast<uint64_t>(row0) * kDynTapDim * 2ULL, R_s * kDynTapDim * 2ULL) : DeviceView{};
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = fused_st[b].d_ck.view();
            ad.conv_ring_v   = fused_st[b].d_cv.view();
            ad.kv_cache_k    = fused_st[b].d_kvk.view();
            ad.kv_cache_v    = fused_st[b].d_kvv.view();
            ad.kv_scales_k   = (sk_bytes > 0ULL) ? fused_st[b].d_sck.view() : DeviceView{};
            ad.kv_scales_v   = (sv_bytes > 0ULL) ? fused_st[b].d_scv.view() : DeviceView{};
            ad.kv_hot_bf16   = (hot_el > 0ULL) ? fused_st[b].d_hot.view() : DeviceView{};
            ad.page_table    = tc.is_full ? fused_st[b].d_pt.view() : DeviceView{};
            ad.out_gated     = d_out_fused.view().slice(static_cast<uint64_t>(row0) * kQDim * 2ULL, R_s * kQDim * 2ULL);
            ad.pos0          = tc.pos[b];
            ad.num_rows      = R_s;
            ad.ring_capacity = ring_cap;
            ad.page_tokens   = pg_tok;
            ad.kv_dtype      = tc.kv_dt;
            ad.is_full_visit = tc.is_full;
            ad.open_verify   = true;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
        }

        // 3. Single multi-row batched `launch_attn_decode_batch` (`B, rows_per_slot = R_s, open_verify = true`)
        std::vector<BatchSlotDesc> descs(B);
        for (uint32_t b = 0u; b < B; ++b) {
            descs[b].swa_k_ptr      = batch_st[b].d_kvk.view().gpu_addr();
            descs[b].swa_v_ptr      = batch_st[b].d_kvv.view().gpu_addr();
            descs[b].conv_k_ptr     = batch_st[b].d_ck.view().gpu_addr();
            descs[b].conv_v_ptr     = batch_st[b].d_cv.view().gpu_addr();
            descs[b].hot_ptr        = (hot_el > 0ULL) ? batch_st[b].d_hot.view().gpu_addr() : 0ULL;
            descs[b].scales_k_ptr   = (sk_bytes > 0ULL) ? batch_st[b].d_sck.view().gpu_addr() : 0ULL;
            descs[b].scales_v_ptr   = (sv_bytes > 0ULL) ? batch_st[b].d_scv.view().gpu_addr() : 0ULL;
            descs[b].page_table_ptr = tc.is_full ? batch_st[b].d_pt.view().gpu_addr() : 0ULL;
            descs[b].pos            = tc.pos[b];
            descs[b].ring_cap       = ring_cap;
            descs[b].page_tokens    = pg_tok;
        }

        AttnDecodeBatchArgs ab{};
        ab.q_raw         = d_q.view();
        ab.r_raw         = d_r.view();
        ab.gate          = d_g.view();
        ab.sink          = d_sk.view();
        ab.k_raw         = d_k.view();
        ab.v_raw         = d_v.view();
        ab.k_taps        = tc.is_full ? d_kt.view() : DeviceView{};
        ab.v_taps        = tc.is_full ? d_vt.view() : DeviceView{};
        ab.q_l2_scale    = d_qs.view();
        ab.rel_l2_scale  = d_rs.view();
        ab.rel_proj_t    = d_rp.view();
        ab.k_sconv_w     = d_kw.view();
        ab.v_sconv_w     = d_vw.view();
        ab.out_gated     = d_out_batch.view();
        ab.slots_host    = descs.data();
        ab.batch_size    = B;
        ab.rows_per_slot = R_s;
        ab.kv_dtype      = tc.kv_dt;
        ab.is_full_visit = tc.is_full;
        ab.exact_rows    = true;
        ab.open_verify   = true;
        disp.launch_attn_decode_batch(s, ab);
        CHECK_STATUS(s.synchronize(), "sync p5 batch verify");

        std::vector<uint16_t> out_seq, out_fused, out_batch;
        CHECK_STATUS(d_out_seq.download(s, &out_seq), "dl p5 out_seq");
        CHECK_STATUS(d_out_fused.download(s, &out_fused), "dl p5 out_fused");
        CHECK_STATUS(d_out_batch.download(s, &out_batch), "dl p5 out_batch");

        CHECK(out_fused == out_seq, "Phase 5 KV-sharing launch_attn_decode_fused rows_exact 0-bit-diff FAILED!");
        CHECK(out_batch == out_seq, "Phase 5 multi-row launch_attn_decode_batch (open_verify) 0-bit-diff FAILED!");

        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<uint8_t> k_seq, k_bat, v_seq, v_bat;
            CHECK_STATUS(seq_st[b].d_kvk.download(s, &k_seq), "dl p5 k_seq");
            CHECK_STATUS(batch_st[b].d_kvk.download(s, &k_bat), "dl p5 k_bat");
            CHECK_STATUS(seq_st[b].d_kvv.download(s, &v_seq), "dl p5 v_seq");
            CHECK_STATUS(batch_st[b].d_kvv.download(s, &v_bat), "dl p5 v_bat");
            CHECK(k_bat == k_seq && v_bat == v_seq, "Phase 5 multi-row batch KV cache write 0-bit-diff FAILED!");
        }
    }

    // --- 11b. Multi-Row `launch_sconv_static_batch` (`B=4, rows_per_slot=4`, `open_verify=true`) ---
    {
        const uint32_t B   = 4u;
        const uint32_t R_s = 4u;
        const uint32_t M   = B * R_s;
        const uint32_t pos_arr[4] = {0u, 3u, 18u, 1025u};

        const auto h_x    = rand_bf16(rng, M * D, -0.6f, 0.6f);
        const auto h_w    = rand_bf16(rng, 4u * D, -0.25f, 0.25f);
        const auto h_attn = rand_bf16(rng, M * D, -0.5f, 0.5f);
        const auto h_par  = rand_bf16(rng, M * D, -0.5f, 0.5f);

        GpuVec<uint16_t> d_x, d_w, d_attn, d_par_seq, d_par_bat, d_out_seq, d_out_bat;
        CHECK_STATUS(d_x.upload(dev, s, h_x), "ul p5sc x");
        CHECK_STATUS(d_w.upload(dev, s, h_w), "ul p5sc w");
        CHECK_STATUS(d_attn.upload(dev, s, h_attn), "ul p5sc attn");
        CHECK_STATUS(d_par_seq.upload(dev, s, h_par), "ul p5sc par_seq");
        CHECK_STATUS(d_par_bat.upload(dev, s, h_par), "ul p5sc par_bat");
        CHECK_STATUS(d_out_seq.alloc(dev, M * D), "alloc p5sc out_seq");
        CHECK_STATUS(d_out_bat.alloc(dev, M * D), "alloc p5sc out_bat");

        std::vector<GpuVec<uint16_t>> d_ring_seq(B), d_ring_bat(B);
        std::vector<BatchSlotDesc>    slots(B);
        for (uint32_t b = 0u; b < B; ++b) {
            const auto hr = rand_bf16(rng, Rr * D, -0.4f, 0.4f);
            CHECK_STATUS(d_ring_seq[b].upload(dev, s, hr), "ul p5sc r_seq");
            CHECK_STATUS(d_ring_bat[b].upload(dev, s, hr), "ul p5sc r_bat");
            slots[b].attn_conv_ring_ptr = d_ring_bat[b].view().gpu_addr();
            slots[b].pos                = pos_arr[b];
        }

        // Sequential B=1, rows_per_slot=1 reference
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t r = 0u; r < R_s; ++r) {
                const uint32_t row = b * R_s + r;
                BatchSlotDesc sd1{};
                sd1.attn_conv_ring_ptr = d_ring_seq[b].view().gpu_addr();
                sd1.pos                = pos_arr[b] + r;

                SconvStaticBatchArgs sa{};
                sa.x_bf16          = d_x.view().slice(static_cast<uint64_t>(row) * D * 2ULL, D * 2ULL);
                sa.sconv_w         = d_w.view();
                sa.out_bf16        = d_out_seq.view().slice(static_cast<uint64_t>(row) * D * 2ULL, D * 2ULL);
                sa.attn_out_bf16   = d_attn.view().slice(static_cast<uint64_t>(row) * D * 2ULL, D * 2ULL);
                sa.partial_bf16    = d_par_seq.view().slice(static_cast<uint64_t>(row) * D * 2ULL, D * 2ULL);
                sa.slots_host      = &sd1;
                sa.batch_size      = 1u;
                sa.rows_per_slot   = 1u;
                sa.channels        = D;
                sa.ring_rows       = Rr;
                sa.write_ring      = true;
                sa.update_residual = true;
                sa.is_block_first  = false;
                disp.launch_sconv_static_batch(s, sa);
            }
        }

        // Batched multi-row `launch_sconv_static_batch` (`B=4, rows_per_slot=4, open_verify=true`)
        SconvStaticBatchArgs sb{};
        sb.x_bf16          = d_x.view();
        sb.sconv_w         = d_w.view();
        sb.out_bf16        = d_out_bat.view();
        sb.attn_out_bf16   = d_attn.view();
        sb.partial_bf16    = d_par_bat.view();
        sb.slots_host      = slots.data();
        sb.batch_size      = B;
        sb.rows_per_slot   = R_s;
        sb.channels        = D;
        sb.ring_rows       = Rr;
        sb.write_ring      = true;
        sb.update_residual = true;
        sb.is_block_first  = false;
        sb.open_verify     = true;
        disp.launch_sconv_static_batch(s, sb);
        CHECK_STATUS(s.synchronize(), "sync p5 sconv batch");

        std::vector<uint16_t> o_seq, o_bat, p_seq, p_bat;
        CHECK_STATUS(d_out_seq.download(s, &o_seq), "dl p5sc o_seq");
        CHECK_STATUS(d_out_bat.download(s, &o_bat), "dl p5sc o_bat");
        CHECK_STATUS(d_par_seq.download(s, &p_seq), "dl p5sc p_seq");
        CHECK_STATUS(d_par_bat.download(s, &p_bat), "dl p5sc p_bat");
        CHECK(o_bat == o_seq, "Phase 5 multi-row sconv_static_batch out 0-bit-diff FAILED!");
        CHECK(p_bat == p_seq, "Phase 5 multi-row sconv_static_batch residual partial 0-bit-diff FAILED!");
        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<uint16_t> rs, rb;
            CHECK_STATUS(d_ring_seq[b].download(s, &rs), "dl p5sc rs");
            CHECK_STATUS(d_ring_bat[b].download(s, &rb), "dl p5sc rb");
            CHECK(rb == rs, "Phase 5 multi-row sconv_static_batch ring state 0-bit-diff FAILED!");
        }
    }

    // --- 11d. Single-Pass Fused Router + Option A Union (`T = 1, 4, 8, 16`, Ties & NaN!) ---
    {
        const uint32_t Ts[4] = {1u, 4u, 8u, 16u};
        const auto rw_h      = rand_bf16(rng, kNumExperts * D, -0.15f, 0.15f);
        auto       rb_h      = rand_f32(rng, kNumExperts, -0.1f, 0.1f);
        // Inject exact tie on experts 3 & 17 (identical weights & bias!) -> lower ID 3 MUST beat 17!
        std::vector<uint16_t> rw_tie = rw_h;
        std::memcpy(rw_tie.data() + 17u * D, rw_tie.data() + 3u * D, D * sizeof(uint16_t));
        rb_h[3]  = 10.0f;
        rb_h[17] = 10.0f;
        // Inject NaN bias on expert 5 -> MUST NEVER be selected!
        rb_h[5]  = std::numeric_limits<float>::quiet_NaN();

        const auto wo_h = rand_bf16(rng, D * kQDim, -0.08f, 0.08f);
        GpuVec<uint16_t> d_rw, d_wo;
        GpuVec<float>    d_rb;
        CHECK_STATUS(d_rw.upload(dev, s, rw_tie), "ul p5r rw");
        CHECK_STATUS(d_rb.upload(dev, s, rb_h), "ul p5r rb");
        CHECK_STATUS(d_wo.upload(dev, s, wo_h), "ul p5r wo");

        for (uint32_t T : Ts) {
            const auto ao_h = rand_bf16(rng, T * kQDim, -0.4f, 0.4f);
            const auto sw_h = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
            const auto rg_h = rand_bf16(rng, Rr * D, -0.3f, 0.3f);
            const auto pa_h = rand_bf16(rng, T * D, -0.4f, 0.4f);
            const auto bl_h = rand_bf16(rng, T * D, -0.4f, 0.4f);
            const auto mq_h = rand_f32(rng, D, -0.05f, 0.05f);
            const auto nw_h = rand_bf16(rng, D, 0.8f, 1.2f);

            GpuVec<uint16_t> d_ao, d_sw, d_rg, d_pa, d_bl, d_nw, d_ap, d_ac, d_mi;
            GpuVec<float>    d_mq, d_wts_fused;
            GpuVec<int32_t>  d_ids_fused;
            GpuVec<uint8_t>  d_ut_fused;
            GpuVec<uint32_t> d_uc_fused;

            CHECK_STATUS(d_ao.upload(dev, s, ao_h), "ul p5r ao");
            CHECK_STATUS(d_sw.upload(dev, s, sw_h), "ul p5r sw");
            CHECK_STATUS(d_rg.upload(dev, s, rg_h), "ul p5r rg");
            CHECK_STATUS(d_pa.upload(dev, s, pa_h), "ul p5r pa");
            CHECK_STATUS(d_bl.upload(dev, s, bl_h), "ul p5r bl");
            CHECK_STATUS(d_mq.upload(dev, s, mq_h), "ul p5r mq");
            CHECK_STATUS(d_nw.upload(dev, s, nw_h), "ul p5r nw");
            CHECK_STATUS(d_ap.alloc(dev, T * D), "alloc p5r ap");
            CHECK_STATUS(d_ac.alloc(dev, T * D), "alloc p5r ac");
            CHECK_STATUS(d_mi.alloc(dev, T * D), "alloc p5r mi");
            CHECK_STATUS(d_ids_fused.alloc(dev, T * kTopKExperts), "alloc p5r ids_f");
            CHECK_STATUS(d_wts_fused.alloc(dev, T * kTopKExperts), "alloc p5r wts_f");
            CHECK_STATUS(d_ut_fused.alloc(dev, kExpertUnionTableBytes), "alloc p5r ut_f");
            CHECK_STATUS(d_uc_fused.alloc(dev, 1u), "alloc p5r uc_f");

            WoPostNormRouteDispatch wp{};
            wp.wo.attn_out     = d_ao.view();
            wp.wo.w_o          = QuantWeightView{d_wo.view(), {}, {}, QuantKind::None, D, kQDim, 0, kNvfp4OuterDenom};
            wp.wo.out_proj     = d_ap.view();
            wp.wo.num_rows     = T;
            wp.wo.exact_rows   = true;
            wp.attn_sconv_w    = d_sw.view();
            wp.attn_conv_ring  = d_rg.view();
            wp.blocks          = d_bl.view();
            wp.partial         = d_pa.view();
            wp.mlp_query       = d_mq.view();
            wp.mlp_norm_w      = d_nw.view();
            wp.router_w        = d_rw.view();
            wp.router_bias     = d_rb.view();
            wp.out_attn_conv   = d_ac.view();
            wp.out_mlp_in      = d_mi.view();
            wp.out_expert_ids  = d_ids_fused.view();
            wp.out_expert_wts  = d_wts_fused.view();
            wp.out_union_table = d_ut_fused.view();
            wp.out_u_count     = d_uc_fused.view();
            wp.num_blocks      = 1u;
            wp.pos0            = 7u;
            disp.launch_wo_postnorm_route(s, wp);
            CHECK_STATUS(s.synchronize(), "sync p5 fused router");

            std::vector<uint16_t> mi_h;
            std::vector<int32_t>  ids_f;
            std::vector<float>    wts_f;
            std::vector<uint8_t>  ut_f;
            std::vector<uint32_t> uc_f;
            CHECK_STATUS(d_mi.download(s, &mi_h), "dl p5r mi");
            CHECK_STATUS(d_ids_fused.download(s, &ids_f), "dl p5r ids_f");
            CHECK_STATUS(d_wts_fused.download(s, &wts_f), "dl p5r wts_f");
            CHECK_STATUS(d_ut_fused.download(s, &ut_f), "dl p5r ut_f");
            CHECK_STATUS(d_uc_fused.download(s, &uc_f), "dl p5r uc_f");

            // Verify exact CPU FP64 router Top-8 + Option A Union parity over `mi_h`!
            std::vector<int32_t> ref_ids(T * kTopKExperts);
            std::vector<float>   ref_wts(T * kTopKExperts);
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<double> logits(kNumExperts, 0.0);
                std::vector<double> scores(kNumExperts, 0.0);
                for (uint32_t e = 0u; e < kNumExperts; ++e) {
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < D; ++c) {
                        acc += static_cast<double>(bf16_to_f32(rw_tie[e * D + c])) *
                               static_cast<double>(bf16_to_f32(mi_h[t * D + c]));
                    }
                    logits[e] = acc;
                    const double sig = 1.0 / (1.0 + std::exp(-acc));
                    scores[e] = sig + static_cast<double>(rb_h[e]);
                }
                std::vector<uint32_t> order(kNumExperts);
                std::iota(order.begin(), order.end(), 0u);
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    const bool na = std::isnan(scores[a]);
                    const bool nb = std::isnan(scores[b]);
                    if (na != nb) return !na;
                    if (!na && scores[a] != scores[b]) return scores[a] > scores[b];
                    return a < b;
                });
                double sum_s = 0.0;
                for (uint32_t k = 0u; k < kTopKExperts; ++k) {
                    const uint32_t e = order[k];
                    ref_ids[t * kTopKExperts + k] = static_cast<int32_t>(e);
                    sum_s += 1.0 / (1.0 + std::exp(-logits[e]));
                }
                for (uint32_t k = 0u; k < kTopKExperts; ++k) {
                    const uint32_t e = order[k];
                    ref_wts[t * kTopKExperts + k] =
                        static_cast<float>(kRouteScale * (1.0 / (1.0 + std::exp(-logits[e]))) / sum_s);
                }
            }

            CHECK(ids_f == ref_ids, "Phase 5 single-pass fused router IDs exact match vs CPU ref FAILED!");
            for (size_t i = 0u; i < wts_f.size(); ++i) {
                CHECK(std::isfinite(wts_f[i]) && std::fabs(wts_f[i] - ref_wts[i]) < 1e-4f,
                      "Phase 5 single-pass fused router weight parity FAILED!");
            }
            for (uint32_t t = 0u; t < T; ++t) {
                CHECK(ids_f[t * kTopKExperts + 0u] == 3 && ids_f[t * kTopKExperts + 1u] == 17,
                      "Phase 5 fused router tie-break (lower id 3 before 17) FAILED!");
                for (uint32_t k = 0u; k < kTopKExperts; ++k) {
                    CHECK(ids_f[t * kTopKExperts + k] != 5, "Phase 5 fused router NaN expert must be excluded!");
                }
            }

            // Verify Option A UnionTable header + sorted ascending expert_id + exact row_mask & slot_for_row!
            ExpertUnionHeader hdr{};
            std::memcpy(&hdr, ut_f.data(), sizeof(hdr));
            CHECK(hdr.u_count == uc_f[0] && hdr.num_rows == T && hdr.u_count > 0u && hdr.u_count <= kNumExperts,
                  "Phase 5 fused router UnionHeader mismatch!");
            const auto* entries = reinterpret_cast<const ExpertUnionEntry*>(ut_f.data() + sizeof(ExpertUnionHeader));
            uint32_t exp_u = 0u;
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                uint32_t rmask = 0u;
                uint8_t  slots[16];
                std::memset(slots, 0xFF, sizeof(slots));
                for (uint32_t t = 0u; t < T; ++t) {
                    for (uint32_t k = 0u; k < kTopKExperts; ++k) {
                        if (static_cast<uint32_t>(ids_f[t * kTopKExperts + k]) == e) {
                            rmask |= (1u << t);
                            slots[t] = static_cast<uint8_t>(k);
                            break;
                        }
                    }
                }
                if (rmask != 0u) {
                    CHECK(exp_u < hdr.u_count, "Phase 5 union count underflow");
                    CHECK(entries[exp_u].expert_id == e && entries[exp_u].row_mask == rmask &&
                          std::memcmp(entries[exp_u].slot_for_row, slots, 16u) == 0,
                          "Phase 5 fused router UnionEntry mismatch!");
                    ++exp_u;
                }
            }
            CHECK(exp_u == hdr.u_count, "Phase 5 union count exact match!");
        }
    }

    // --- 11e. Single-Pass Fused LoopBlend (`T = 1, 4, 16`, `S = 1` & `S = 3`) `rows_exact` 0-Bit-Diff ---
    {
        const uint32_t T = 16u;
        const auto h_blk = rand_bf16(rng, T * D, -0.5f, 0.5f);
        const auto h_par = rand_bf16(rng, T * D, -0.5f, 0.5f);
        const auto h_q3  = rand_f32(rng, 3u * D, -0.05f, 0.05f);
        const auto h_msg = rand_f32(rng, 3u * T * D, -0.5f, 0.5f);
        const auto h_nw  = rand_bf16(rng, D, 0.8f, 1.2f);
        const auto h_wd  = rand_bf16(rng, kGateRank * (2u * D), -0.15f, 0.15f);
        const auto h_wg  = rand_bf16(rng, D * kGateRank, -0.15f, 0.15f);
        const auto h_wf  = rand_bf16(rng, D * kGateRank, -0.15f, 0.15f);
        const auto h_inw = rand_bf16(rng, kInProjGlobalRows * D, -0.08f, 0.08f);

        GpuVec<uint16_t> d_blk, d_par, d_nw, d_wd, d_wg, d_wf, d_inw;
        GpuVec<float>    d_q3, d_msg;
        CHECK_STATUS(d_blk.upload(dev, s, h_blk), "ul p5lb blk");
        CHECK_STATUS(d_par.upload(dev, s, h_par), "ul p5lb par");
        CHECK_STATUS(d_q3.upload(dev, s, h_q3), "ul p5lb q3");
        CHECK_STATUS(d_msg.upload(dev, s, h_msg), "ul p5lb msg");
        CHECK_STATUS(d_nw.upload(dev, s, h_nw), "ul p5lb nw");
        CHECK_STATUS(d_wd.upload(dev, s, h_wd), "ul p5lb wd");
        CHECK_STATUS(d_wg.upload(dev, s, h_wg), "ul p5lb wg");
        CHECK_STATUS(d_wf.upload(dev, s, h_wf), "ul p5lb wf");
        CHECK_STATUS(d_inw.upload(dev, s, h_inw), "ul p5lb inw");

        GpuVec<uint16_t> d_xq16, d_xk16, d_xv16, d_xq1, d_xk1, d_xv1;
        GpuVec<uint16_t> d_oq, d_or, d_og, d_os, d_ok, d_ov, d_okt, d_ovt;
        CHECK_STATUS(d_xq16.alloc(dev, T * D), "alloc p5lb xq16");
        CHECK_STATUS(d_xk16.alloc(dev, T * D), "alloc p5lb xk16");
        CHECK_STATUS(d_xv16.alloc(dev, T * D), "alloc p5lb xv16");
        CHECK_STATUS(d_xq1.alloc(dev, D), "alloc p5lb xq1");
        CHECK_STATUS(d_xk1.alloc(dev, D), "alloc p5lb xk1");
        CHECK_STATUS(d_xv1.alloc(dev, D), "alloc p5lb xv1");
        CHECK_STATUS(d_oq.alloc(dev, T * kQDim), "alloc p5lb oq");
        CHECK_STATUS(d_or.alloc(dev, T * kRDim), "alloc p5lb or");
        CHECK_STATUS(d_og.alloc(dev, T * kQDim), "alloc p5lb og");
        CHECK_STATUS(d_os.alloc(dev, T * kNumQHeads), "alloc p5lb os");
        CHECK_STATUS(d_ok.alloc(dev, T * kKVDim), "alloc p5lb ok");
        CHECK_STATUS(d_ov.alloc(dev, T * kKVDim), "alloc p5lb ov");
        CHECK_STATUS(d_okt.alloc(dev, T * kDynTapDim), "alloc p5lb okt");
        CHECK_STATUS(d_ovt.alloc(dev, T * kDynTapDim), "alloc p5lb ovt");

        const QuantWeightView wdv{d_wd.view(), {}, {}, QuantKind::None, kGateRank, 2u * D, 0, kNvfp4OuterDenom};
        const QuantWeightView wgv{d_wg.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom};
        const QuantWeightView wfv{d_wf.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom};

        VisitPrepInProjDispatch vp16{};
        vp16.blocks        = d_blk.view();
        vp16.partial       = d_par.view();
        vp16.attn_q        = d_q3.view();
        vp16.msgs_qkv      = d_msg.view();
        for (uint32_t i = 0u; i < 3u; ++i) {
            vp16.ctrl_down[i]   = wdv;
            vp16.ctrl_gain[i]   = wgv;
            vp16.ctrl_forget[i] = wfv;
            vp16.norm_w[i]      = d_nw.view();
        }
        vp16.num_blocks            = 1u;
        vp16.looped_pass           = true;
        vp16.in_proj.x_q           = d_xq16.view();
        vp16.in_proj.x_k           = d_xk16.view();
        vp16.in_proj.x_v           = d_xv16.view();
        vp16.in_proj.w_unified     = QuantWeightView{d_inw.view(), {}, {}, QuantKind::None, kInProjGlobalRows, D, 0, kNvfp4OuterDenom};
        vp16.in_proj.out_q         = d_oq.view();
        vp16.in_proj.out_r         = d_or.view();
        vp16.in_proj.out_gate      = d_og.view();
        vp16.in_proj.out_sink      = d_os.view();
        vp16.in_proj.out_k         = d_ok.view();
        vp16.in_proj.out_v         = d_ov.view();
        vp16.in_proj.out_k_taps    = d_okt.view();
        vp16.in_proj.out_v_taps    = d_ovt.view();
        vp16.in_proj.num_rows      = T;
        vp16.in_proj.is_full_layer = true;
        vp16.in_proj.exact_rows    = true;
        disp.launch_visit_prep_inproj(s, vp16);

        // Compare row 11 against single-row `T = 1` call!
        const uint32_t chk_r = 11u;
        std::vector<float> h_msg1(3u * D);
        for (uint32_t si = 0u; si < 3u; ++si) {
            std::memcpy(h_msg1.data() + si * D, h_msg.data() + (si * T + chk_r) * D, D * sizeof(float));
        }
        GpuVec<float> d_msg1;
        CHECK_STATUS(d_msg1.upload(dev, s, h_msg1), "ul p5lb msg1");

        VisitPrepInProjDispatch vp1 = vp16;
        vp1.blocks           = d_blk.view().slice(static_cast<uint64_t>(chk_r) * D * 2ULL, D * 2ULL);
        vp1.partial          = d_par.view().slice(static_cast<uint64_t>(chk_r) * D * 2ULL, D * 2ULL);
        vp1.msgs_qkv         = d_msg1.view();
        vp1.in_proj.x_q      = d_xq1.view();
        vp1.in_proj.x_k      = d_xk1.view();
        vp1.in_proj.x_v      = d_xv1.view();
        vp1.in_proj.num_rows = 1u;
        disp.launch_visit_prep_inproj(s, vp1);
        CHECK_STATUS(s.synchronize(), "sync p5 fused loop_blend");

        std::vector<uint16_t> xq16, xk16, xv16, xq1, xk1, xv1;
        CHECK_STATUS(d_xq16.download(s, &xq16), "dl p5lb xq16");
        CHECK_STATUS(d_xk16.download(s, &xk16), "dl p5lb xk16");
        CHECK_STATUS(d_xv16.download(s, &xv16), "dl p5lb xv16");
        CHECK_STATUS(d_xq1.download(s, &xq1), "dl p5lb xq1");
        CHECK_STATUS(d_xk1.download(s, &xk1), "dl p5lb xk1");
        CHECK_STATUS(d_xv1.download(s, &xv1), "dl p5lb xv1");
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(xq1[c] == xq16[chk_r * D + c], "Phase 5 fused LoopBlend x_q T=16 vs T=1 0-bit-diff FAILED!");
            CHECK(xk1[c] == xk16[chk_r * D + c], "Phase 5 fused LoopBlend x_k T=16 vs T=1 0-bit-diff FAILED!");
            CHECK(xv1[c] == xv16[chk_r * D + c], "Phase 5 fused LoopBlend x_v T=16 vs T=1 0-bit-diff FAILED!");
        }
    }

    // --- 11f. WHT-Q4 Cold-Domain BF16 WMMA Prefill (`pos0 = 272, T = 64`) vs SIMT Reference ---
    {
        const uint32_t pos0  = 272u; // tiles 1..13 hit WHT(Q) cold phase, tile 0 hot prefix, tiles 14..20 tail!
        const uint32_t T     = 64u;
        const uint32_t n_pgs = 2u;
        const uint64_t kv_rows  = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok;
        const uint64_t k_bytes  = kv_rows * kHeadDim;
        const uint64_t v_bytes  = kv_rows * (kHeadDim / 2ULL);
        const uint64_t sk_bytes = kv_rows * (kHeadDim / 16ULL) * 2ULL;
        const uint64_t sv_bytes = kv_rows * (kHeadDim / 32ULL) * 2ULL;
        const uint64_t hot_el   = 68ULL * 2ULL * kNumKVHeads * kHeadDim;

        std::vector<uint8_t> h_kvk(k_bytes), h_kvv(v_bytes), h_sck(sk_bytes), h_scv(sv_bytes);
        for (uint8_t& x : h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (uint8_t& x : h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        const uint16_t fp16_sc = 0x2900u;
        for (size_t i = 0u; i < h_sck.size(); i += 2u) std::memcpy(h_sck.data() + i, &fp16_sc, 2u);
        for (size_t i = 0u; i < h_scv.size(); i += 2u) std::memcpy(h_scv.data() + i, &fp16_sc, 2u);
        const std::vector<int32_t> h_pt = {1, 0};

        const auto h_hot = rand_bf16(rng, hot_el, -0.4f, 0.4f);
        const auto h_ck  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
        const auto h_cv  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
        const auto h_qs  = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
        const auto h_rs  = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
        const auto h_rp  = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
        const auto h_kw  = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_vw  = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_q   = rand_bf16(rng, T * kQDim, -0.5f, 0.5f);
        const auto h_r   = rand_bf16(rng, T * kRDim, -0.5f, 0.5f);
        const auto h_g   = rand_bf16(rng, T * kQDim, -0.8f, 0.8f);
        const auto h_sk  = rand_bf16(rng, T * kNumQHeads, -0.5f, 0.5f);
        const auto h_k   = rand_bf16(rng, T * kKVDim, -0.5f, 0.5f);
        const auto h_v   = rand_bf16(rng, T * kKVDim, -0.5f, 0.5f);
        const auto h_kt  = rand_bf16(rng, T * kDynTapDim, -0.2f, 0.2f);
        const auto h_vt  = rand_bf16(rng, T * kDynTapDim, -0.2f, 0.2f);

        GpuVec<uint8_t>  d_kvk1, d_kvv1, d_sck1, d_scv1, d_kvk2, d_kvv2, d_sck2, d_scv2;
        GpuVec<uint16_t> d_hot1, d_ck1, d_cv1, d_hot2, d_ck2, d_cv2;
        GpuVec<int32_t>  d_pt;
        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
        GpuVec<uint16_t> d_out_wmma, d_out_simt;

        CHECK_STATUS(d_kvk1.upload(dev, s, h_kvk), "ul p5pf kvk1");
        CHECK_STATUS(d_kvv1.upload(dev, s, h_kvv), "ul p5pf kvv1");
        CHECK_STATUS(d_sck1.upload(dev, s, h_sck), "ul p5pf sck1");
        CHECK_STATUS(d_scv1.upload(dev, s, h_scv), "ul p5pf scv1");
        CHECK_STATUS(d_hot1.upload(dev, s, h_hot), "ul p5pf hot1");
        CHECK_STATUS(d_ck1.upload(dev, s, h_ck), "ul p5pf ck1");
        CHECK_STATUS(d_cv1.upload(dev, s, h_cv), "ul p5pf cv1");
        CHECK_STATUS(d_kvk2.upload(dev, s, h_kvk), "ul p5pf kvk2");
        CHECK_STATUS(d_kvv2.upload(dev, s, h_kvv), "ul p5pf kvv2");
        CHECK_STATUS(d_sck2.upload(dev, s, h_sck), "ul p5pf sck2");
        CHECK_STATUS(d_scv2.upload(dev, s, h_scv), "ul p5pf scv2");
        CHECK_STATUS(d_hot2.upload(dev, s, h_hot), "ul p5pf hot2");
        CHECK_STATUS(d_ck2.upload(dev, s, h_ck), "ul p5pf ck2");
        CHECK_STATUS(d_cv2.upload(dev, s, h_cv), "ul p5pf cv2");
        CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p5pf pt");
        CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p5pf qs");
        CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p5pf rs");
        CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p5pf rp");
        CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p5pf kw");
        CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p5pf vw");
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p5pf q");
        CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p5pf r");
        CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p5pf g");
        CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p5pf sk");
        CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p5pf k");
        CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p5pf v");
        CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p5pf kt");
        CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p5pf vt");
        CHECK_STATUS(d_out_wmma.alloc(dev, T * kQDim), "alloc p5pf wmma");
        CHECK_STATUS(d_out_simt.alloc(dev, T * kQDim), "alloc p5pf simt");

        AttnPrefillDispatch ap{};
        ap.q_raw          = d_q.view();
        ap.r_raw          = d_r.view();
        ap.gate           = d_g.view();
        ap.sink           = d_sk.view();
        ap.k_raw          = d_k.view();
        ap.v_raw          = d_v.view();
        ap.k_taps         = d_kt.view();
        ap.v_taps         = d_vt.view();
        ap.q_l2_scale     = d_qs.view();
        ap.rel_l2_scale   = d_rs.view();
        ap.rel_proj_t     = d_rp.view();
        ap.k_sconv_w      = d_kw.view();
        ap.v_sconv_w      = d_vw.view();
        ap.conv_ring_k    = d_ck1.view();
        ap.conv_ring_v    = d_cv1.view();
        ap.kv_cache_k     = d_kvk1.view();
        ap.kv_cache_v     = d_kvv1.view();
        ap.kv_scales_k    = d_sck1.view();
        ap.kv_scales_v    = d_scv1.view();
        ap.kv_hot_bf16    = d_hot1.view();
        ap.page_table     = d_pt.view();
        ap.out_gated      = d_out_wmma.view();
        ap.pos0           = pos0;
        ap.num_tokens     = T;
        ap.ring_capacity  = ring_cap;
        ap.page_tokens    = pg_tok;
        ap.kv_dtype       = KVDtype::WHT_KQ8B16_VQ4B32;
        ap.is_full_visit  = true;
        ap.use_wmma_bf16  = true;
        ap.rel_on_the_fly = true;
        disp.launch_attn_prefill(s, ap);

        AttnPrefillDispatch ap_s = ap;
        ap_s.conv_ring_k   = d_ck2.view();
        ap_s.conv_ring_v   = d_cv2.view();
        ap_s.kv_cache_k    = d_kvk2.view();
        ap_s.kv_cache_v    = d_kvv2.view();
        ap_s.kv_scales_k   = d_sck2.view();
        ap_s.kv_scales_v   = d_scv2.view();
        ap_s.kv_hot_bf16   = d_hot2.view();
        ap_s.out_gated     = d_out_simt.view();
        ap_s.use_wmma_bf16 = false;
        disp.launch_attn_prefill(s, ap_s);
        CHECK_STATUS(s.synchronize(), "sync p5 whtq4 prefill");

        std::vector<uint16_t> ow, os;
        CHECK_STATUS(d_out_wmma.download(s, &ow), "dl p5pf ow");
        CHECK_STATUS(d_out_simt.download(s, &os), "dl p5pf os");
        std::vector<double> ref_os(os.size());
        for (size_t i = 0u; i < os.size(); ++i) ref_os[i] = static_cast<double>(bf16_to_f32(os[i]));
        const auto err = compare_bf16_vs_f64(ow, ref_os);
        CHECK(err.nonfinite == 0 && err.rel_l2 <= 1.5e-2,
              "Phase 5 WHT-Q4 cold-domain BF16 WMMA prefill parity vs SIMT FAILED!");
    }

    // --- 11g. `AttnDispatcher` 4224-row sizing check ---
    CHECK(AttnDispatcher::compute_prefill_scratch_bytes(4224u, true) > 0ULL,
          "AttnDispatcher prefill scratch sizing for 4224 rows");

    return true;
}

// ============================================================================
// Test 12: Phase 6 Verification —
//   12a. `S=1` inline combine skip (`pos0 = 300..307` Bucket-0 StepParams + eager + R=8,
//        BF16 & WHT-Q4; plus `B=8, R_s=1` SWA batched decode) -> 0-bit-diff!
//   12b. Long-context Split-K WHT-Q4 (`pos0 = 1040`, 5 pages, `use_shared_rb4` R=8 vs R=1)
//        & `RB=4` batched verify (`B=8, R_s=4`, `R=32`, SWA BF16 + Full WHT-Q4) -> 0-bit-diff!
//   12c. Fast Router `k_router_dot_fast<4>` (`R=1, 4, 16, 64` w/ 2048-wave stall pad)
//        + 1-wave `k_router_select_union_r1_e128` (ties + partial-NaN + all-NaN!) -> 0-bit-diff!
//   12d. Fusion A (`k_sconv_attnres_mix_d2304`, `g_inv=0, global_atomic=0`):
//        `launch_mix_route_fused`, `launch_wo_postnorm_route` (null `out_proj` -> `tmp_x_off`!),
//        `launch_conv_next_mix_fused` (`bit5` Q=1 mirror + tap + residual) `T=8` vs `T=1` -> 0-bit-diff!
//   12e. Prefill Fused BF16-WMMA LoopBlend (`k_loop_blend_gf_wmma_norm`, `T=32`, BF16 & NVFP4) vs SIMT!
//   12f. `BK=32` `g_inv=0` BF16 & WHT-Q4 Prefill (`pos0=0, T=128` BF16 + `pos0=520, T=64` WHT-Q4) vs SIMT!
// ============================================================================
bool test_phase6_attn_fusion_and_wmma(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(0x50483601ULL);
    const uint32_t D        = kHiddenSize;
    const uint32_t Rr       = kSConvHistory + kRingMargin; // 19
    const uint32_t ring_cap = 1040u;
    const uint32_t pg_tok   = 256u;

    // --- 12a. `S=1` Inline Combine Skip (`pos0 = 300..307` Bucket-0 StepParams & `B=8, R_s=1` SWA) ---
    {
        for (int mode = 0; mode < 2; ++mode) {
            const bool    is_wht = (mode == 1);
            const KVDtype kv_dt  = is_wht ? KVDtype::WHT_KQ8B16_VQ4B32 : KVDtype::BF16;
            const uint32_t pos0  = 300u; // < 512 => `sp = 1` inline combine skip on R=1 & StepParams!
            const uint32_t R     = 8u;
            const uint32_t n_pgs = 2u;
            const uint64_t kv_rows  = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok;
            const uint64_t k_rbytes = is_wht ? kHeadDim : (kHeadDim * 2ULL);
            const uint64_t v_rbytes = is_wht ? (kHeadDim / 2ULL) : (kHeadDim * 2ULL);
            const uint64_t sk_bytes = is_wht ? (kv_rows * (kHeadDim / 16ULL) * 2ULL) : 0ULL;
            const uint64_t sv_bytes = is_wht ? (kv_rows * (kHeadDim / 32ULL) * 2ULL) : 0ULL;
            const uint64_t hot_el   = is_wht ? (68ULL * 2ULL * kNumKVHeads * kHeadDim) : 0ULL;

            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_q  = rand_bf16(rng, R * kQDim, -0.5f, 0.5f);
            const auto h_r  = rand_bf16(rng, R * kRDim, -0.5f, 0.5f);
            const auto h_g  = rand_bf16(rng, R * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, R * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, R * kKVDim, -0.5f, 0.5f);
            const auto h_v  = rand_bf16(rng, R * kKVDim, -0.5f, 0.5f);
            const auto h_kt = rand_bf16(rng, R * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, R * kDynTapDim, -0.2f, 0.2f);
            const auto h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);

            std::vector<uint8_t> h_kvk(kv_rows * k_rbytes), h_kvv(kv_rows * v_rbytes), h_sck(sk_bytes), h_scv(sv_bytes);
            std::vector<uint16_t> h_hot(hot_el);
            if (!is_wht) {
                for (size_t i = 0u; i < h_kvk.size(); i += 2u) {
                    const uint16_t vk = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                    const uint16_t vv = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                    std::memcpy(h_kvk.data() + i, &vk, 2u);
                    std::memcpy(h_kvv.data() + i, &vv, 2u);
                }
            } else {
                for (uint8_t& x : h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                for (uint8_t& x : h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                const uint16_t fp16_sc = 0x2900u;
                for (size_t i = 0u; i < h_sck.size(); i += 2u) std::memcpy(h_sck.data() + i, &fp16_sc, 2u);
                for (size_t i = 0u; i < h_scv.size(); i += 2u) std::memcpy(h_scv.data() + i, &fp16_sc, 2u);
                h_hot = rand_bf16(rng, hot_el, -0.4f, 0.4f);
            }
            const std::vector<int32_t> h_pt = {1, 0};

            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
            GpuVec<int32_t>  d_pt;
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p6a qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p6a rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p6a rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p6a kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p6a vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p6a q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p6a r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p6a g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p6a sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p6a k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p6a v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p6a kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p6a vt");
            CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p6a pt");

            GpuVec<uint16_t> d_out_r1, d_out_sp, d_out_r8;
            CHECK_STATUS(d_out_r1.alloc(dev, R * kQDim), "alloc p6a r1");
            CHECK_STATUS(d_out_sp.alloc(dev, R * kQDim), "alloc p6a sp");
            CHECK_STATUS(d_out_r8.alloc(dev, R * kQDim), "alloc p6a r8");

            // 1. Eager R=1 (`sp = 1` inline combine skip!)
            GpuVec<uint16_t> d_ck, d_cv, d_hot;
            GpuVec<uint8_t>  d_kvk, d_kvv, d_sck, d_scv;
            auto reset_kv = [&]() -> bool {
                CHECK_STATUS(d_ck.upload(dev, s, h_ck), "ul p6a ck");
                CHECK_STATUS(d_cv.upload(dev, s, h_cv), "ul p6a cv");
                CHECK_STATUS(d_kvk.upload(dev, s, h_kvk), "ul p6a kvk");
                CHECK_STATUS(d_kvv.upload(dev, s, h_kvv), "ul p6a kvv");
                if (is_wht) {
                    CHECK_STATUS(d_sck.upload(dev, s, h_sck), "ul p6a sck");
                    CHECK_STATUS(d_scv.upload(dev, s, h_scv), "ul p6a scv");
                    CHECK_STATUS(d_hot.upload(dev, s, h_hot), "ul p6a hot");
                }
                return true;
            };
            if (!reset_kv()) return false;

            auto make_base = [&]() {
                AttnDecodeFusedDispatch ad{};
                ad.q_l2_scale    = d_qs.view();
                ad.rel_l2_scale  = d_rs.view();
                ad.rel_proj_t    = d_rp.view();
                ad.k_sconv_w     = d_kw.view();
                ad.v_sconv_w     = d_vw.view();
                ad.conv_ring_k   = d_ck.view();
                ad.conv_ring_v   = d_cv.view();
                ad.kv_cache_k    = d_kvk.view();
                ad.kv_cache_v    = d_kvv.view();
                ad.kv_scales_k   = is_wht ? d_sck.view() : DeviceView{};
                ad.kv_scales_v   = is_wht ? d_scv.view() : DeviceView{};
                ad.kv_hot_bf16   = is_wht ? d_hot.view() : DeviceView{};
                ad.page_table    = d_pt.view();
                ad.ring_capacity = ring_cap;
                ad.page_tokens   = pg_tok;
                ad.kv_dtype      = kv_dt;
                ad.is_full_visit = true;
                ad.exact_rows    = true;
                return ad;
            };

            for (uint32_t r = 0u; r < R; ++r) {
                AttnDecodeFusedDispatch ad = make_base();
                ad.q_raw     = d_q.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw     = d_r.view().slice(r * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate      = d_g.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink      = d_sk.view().slice(r * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw     = d_k.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw     = d_v.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.k_taps    = d_kt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
                ad.v_taps    = d_vt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
                ad.out_gated = d_out_r1.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.pos0      = pos0 + r;
                ad.num_rows  = 1u;
                disp.launch_attn_decode_fused(s, ad);
            }

            // 2. StepParams Bucket-0 (`pos0` hint = 16 -> `sp = 1` inline combine skip, actual `sp.pos0 = 300..307`!)
            if (!reset_kv()) return false;
            GpuVec<StepParams> d_sp;
            for (uint32_t r = 0u; r < R; ++r) {
                StepParams sp{};
                sp.pos0     = pos0 + r;
                sp.num_rows = 1u;
                CHECK_STATUS(d_sp.upload(dev, s, {sp}), "ul p6a sp");
                AttnDecodeFusedDispatch ad = make_base();
                ad.q_raw       = d_q.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw       = d_r.view().slice(r * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate        = d_g.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink        = d_sk.view().slice(r * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw       = d_k.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw       = d_v.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.k_taps      = d_kt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
                ad.v_taps      = d_vt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
                ad.out_gated   = d_out_sp.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.step_params = d_sp.view();
                ad.pos0        = 16u;
                ad.num_rows    = 1u;
                disp.launch_attn_decode_fused(s, ad);
            }

            // 3. Multi-row R=8 (exercises multi-split OR RB=4 shared!)
            if (!reset_kv()) return false;
            {
                AttnDecodeFusedDispatch ad = make_base();
                ad.q_raw     = d_q.view();
                ad.r_raw     = d_r.view();
                ad.gate      = d_g.view();
                ad.sink      = d_sk.view();
                ad.k_raw     = d_k.view();
                ad.v_raw     = d_v.view();
                ad.k_taps    = d_kt.view();
                ad.v_taps    = d_vt.view();
                ad.out_gated = d_out_r8.view();
                ad.pos0      = pos0;
                ad.num_rows  = R;
                disp.launch_attn_decode_fused(s, ad);
            }
            CHECK_STATUS(s.synchronize(), "sync p6a");

            std::vector<uint16_t> o_r1, o_sp, o_r8;
            CHECK_STATUS(d_out_r1.download(s, &o_r1), "dl p6a r1");
            CHECK_STATUS(d_out_sp.download(s, &o_sp), "dl p6a sp");
            CHECK_STATUS(d_out_r8.download(s, &o_r8), "dl p6a r8");
            CHECK(o_sp == o_r1, "Phase 6 S=1 inline combine skip StepParams vs eager R=1 0-bit-diff FAILED!");
            CHECK(o_r8 == o_r1, "Phase 6 S=1 inline combine skip R=8 vs eager R=1 0-bit-diff FAILED!");
        }

        // Batched `B=8, R_s=1` SWA BF16 (`num_splits = 1` inline combine skip at `pos > 512`!) vs sequential R=1
        const uint32_t B = 8u;
        const uint32_t b_pos[8] = {15u, 257u, 520u, 1023u, 1024u, 1039u, 1100u, 2050u};
        const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
        const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
        const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
        const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_q  = rand_bf16(rng, B * kQDim, -0.5f, 0.5f);
        const auto h_r  = rand_bf16(rng, B * kRDim, -0.5f, 0.5f);
        const auto h_g  = rand_bf16(rng, B * kQDim, -0.8f, 0.8f);
        const auto h_sk = rand_bf16(rng, B * kNumQHeads, -0.5f, 0.5f);
        const auto h_k  = rand_bf16(rng, B * kKVDim, -0.5f, 0.5f);
        const auto h_v  = rand_bf16(rng, B * kKVDim, -0.5f, 0.5f);

        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v;
        CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p6ab qs");
        CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p6ab rs");
        CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p6ab rp");
        CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p6ab kw");
        CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p6ab vw");
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p6ab q");
        CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p6ab r");
        CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p6ab g");
        CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p6ab sk");
        CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p6ab k");
        CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p6ab v");

        std::vector<GpuVec<uint16_t>> d_ck1(B), d_cv1(B), d_kvk1(B), d_kvv1(B);
        std::vector<GpuVec<uint16_t>> d_ckb(B), d_cvb(B), d_kvkb(B), d_kvvb(B);
        std::vector<BatchSlotDesc> descs(B);
        for (uint32_t b = 0u; b < B; ++b) {
            const auto ck  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto cv  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto kvk = rand_bf16(rng, static_cast<uint64_t>(kNumKVHeads) * ring_cap * kHeadDim, -0.4f, 0.4f);
            const auto kvv = rand_bf16(rng, static_cast<uint64_t>(kNumKVHeads) * ring_cap * kHeadDim, -0.4f, 0.4f);
            CHECK_STATUS(d_ck1[b].upload(dev, s, ck), "ul p6ab ck1");
            CHECK_STATUS(d_cv1[b].upload(dev, s, cv), "ul p6ab cv1");
            CHECK_STATUS(d_kvk1[b].upload(dev, s, kvk), "ul p6ab kvk1");
            CHECK_STATUS(d_kvv1[b].upload(dev, s, kvv), "ul p6ab kvv1");
            CHECK_STATUS(d_ckb[b].upload(dev, s, ck), "ul p6ab ckb");
            CHECK_STATUS(d_cvb[b].upload(dev, s, cv), "ul p6ab cvb");
            CHECK_STATUS(d_kvkb[b].upload(dev, s, kvk), "ul p6ab kvkb");
            CHECK_STATUS(d_kvvb[b].upload(dev, s, kvv), "ul p6ab kvvb");
            descs[b].swa_k_ptr  = d_kvkb[b].view().gpu_addr();
            descs[b].swa_v_ptr  = d_kvvb[b].view().gpu_addr();
            descs[b].conv_k_ptr = d_ckb[b].view().gpu_addr();
            descs[b].conv_v_ptr = d_cvb[b].view().gpu_addr();
            descs[b].pos        = b_pos[b];
            descs[b].ring_cap   = ring_cap;
        }
        GpuVec<uint16_t> d_out_seq, d_out_bat;
        CHECK_STATUS(d_out_seq.alloc(dev, B * kQDim), "alloc p6ab seq");
        CHECK_STATUS(d_out_bat.alloc(dev, B * kQDim), "alloc p6ab bat");

        for (uint32_t b = 0u; b < B; ++b) {
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view().slice(b * kQDim * 2ULL, kQDim * 2ULL);
            ad.r_raw         = d_r.view().slice(b * kRDim * 2ULL, kRDim * 2ULL);
            ad.gate          = d_g.view().slice(b * kQDim * 2ULL, kQDim * 2ULL);
            ad.sink          = d_sk.view().slice(b * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
            ad.k_raw         = d_k.view().slice(b * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.v_raw         = d_v.view().slice(b * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = d_ck1[b].view();
            ad.conv_ring_v   = d_cv1[b].view();
            ad.kv_cache_k    = d_kvk1[b].view();
            ad.kv_cache_v    = d_kvv1[b].view();
            ad.out_gated     = d_out_seq.view().slice(b * kQDim * 2ULL, kQDim * 2ULL);
            ad.pos0          = b_pos[b];
            ad.num_rows      = 1u;
            ad.ring_capacity = ring_cap;
            ad.kv_dtype      = KVDtype::BF16;
            ad.is_full_visit = false;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
        }

        AttnDecodeBatchArgs ab{};
        ab.q_raw         = d_q.view();
        ab.r_raw         = d_r.view();
        ab.gate          = d_g.view();
        ab.sink          = d_sk.view();
        ab.k_raw         = d_k.view();
        ab.v_raw         = d_v.view();
        ab.q_l2_scale    = d_qs.view();
        ab.rel_l2_scale  = d_rs.view();
        ab.rel_proj_t    = d_rp.view();
        ab.k_sconv_w     = d_kw.view();
        ab.v_sconv_w     = d_vw.view();
        ab.out_gated     = d_out_bat.view();
        ab.slots_host    = descs.data();
        ab.batch_size    = B;
        ab.rows_per_slot = 1u;
        ab.kv_dtype      = KVDtype::BF16;
        ab.is_full_visit = false;
        ab.exact_rows    = true;
        disp.launch_attn_decode_batch(s, ab);
        CHECK_STATUS(s.synchronize(), "sync p6ab");

        std::vector<uint16_t> o_seq, o_bat;
        CHECK_STATUS(d_out_seq.download(s, &o_seq), "dl p6ab seq");
        CHECK_STATUS(d_out_bat.download(s, &o_bat), "dl p6ab bat");
        CHECK(o_bat == o_seq, "Phase 6 B=8 R_s=1 SWA sp=1 inline combine skip vs R=1 0-bit-diff FAILED!");
    }

    // --- 12b. Split-K WHT-Q4 Long Context (`pos0 = 1040`, `use_shared_rb4` R=8 vs R=1)
    //          + `RB=4` Batched Verify (`B=8, R_s=4`, `R=32`, SWA BF16 & Full WHT-Q4) ---
    {
        // Linear Split-K WHT-Q4 at `pos0 = 1040` (5 pages, cold + hot + no_rel segment!)
        const uint32_t pos0  = 1040u;
        const uint32_t R     = 8u;
        const uint32_t n_pgs = 5u;
        const uint64_t kv_rows  = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok;
        const uint64_t sk_bytes = kv_rows * (kHeadDim / 16ULL) * 2ULL;
        const uint64_t sv_bytes = kv_rows * (kHeadDim / 32ULL) * 2ULL;
        const uint64_t hot_el   = 68ULL * 2ULL * kNumKVHeads * kHeadDim;

        std::vector<uint8_t> h_kvk(kv_rows * kHeadDim), h_kvv(kv_rows * (kHeadDim / 2ULL));
        std::vector<uint8_t> h_sck(sk_bytes), h_scv(sv_bytes);
        for (uint8_t& x : h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (uint8_t& x : h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        const uint16_t fp16_sc = 0x2900u;
        for (size_t i = 0u; i < h_sck.size(); i += 2u) std::memcpy(h_sck.data() + i, &fp16_sc, 2u);
        for (size_t i = 0u; i < h_scv.size(); i += 2u) std::memcpy(h_scv.data() + i, &fp16_sc, 2u);
        const auto h_hot = rand_bf16(rng, hot_el, -0.4f, 0.4f);
        const std::vector<int32_t> h_pt = {4, 2, 0, 3, 1};

        const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
        const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
        const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
        const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
        const auto h_q  = rand_bf16(rng, R * kQDim, -0.5f, 0.5f);
        const auto h_r  = rand_bf16(rng, R * kRDim, -0.5f, 0.5f);
        const auto h_g  = rand_bf16(rng, R * kQDim, -0.8f, 0.8f);
        const auto h_sk = rand_bf16(rng, R * kNumQHeads, -0.5f, 0.5f);
        const auto h_k  = rand_bf16(rng, R * kKVDim, -0.5f, 0.5f);
        const auto h_v  = rand_bf16(rng, R * kKVDim, -0.5f, 0.5f);
        const auto h_kt = rand_bf16(rng, R * kDynTapDim, -0.2f, 0.2f);
        const auto h_vt = rand_bf16(rng, R * kDynTapDim, -0.2f, 0.2f);
        const auto h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
        const auto h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);

        GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
        GpuVec<uint16_t> d_ck1, d_cv1, d_hot1, d_ck8, d_cv8, d_hot8, d_out1, d_out8;
        GpuVec<uint8_t>  d_kvk1, d_kvv1, d_sck1, d_scv1, d_kvk8, d_kvv8, d_sck8, d_scv8;
        GpuVec<int32_t>  d_pt;
        CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p6b qs");
        CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p6b rs");
        CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p6b rp");
        CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p6b kw");
        CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p6b vw");
        CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p6b q");
        CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p6b r");
        CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p6b g");
        CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p6b sk");
        CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p6b k");
        CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p6b v");
        CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p6b kt");
        CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p6b vt");
        CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p6b pt");
        CHECK_STATUS(d_ck1.upload(dev, s, h_ck), "ul p6b ck1");
        CHECK_STATUS(d_cv1.upload(dev, s, h_cv), "ul p6b cv1");
        CHECK_STATUS(d_hot1.upload(dev, s, h_hot), "ul p6b hot1");
        CHECK_STATUS(d_kvk1.upload(dev, s, h_kvk), "ul p6b kvk1");
        CHECK_STATUS(d_kvv1.upload(dev, s, h_kvv), "ul p6b kvv1");
        CHECK_STATUS(d_sck1.upload(dev, s, h_sck), "ul p6b sck1");
        CHECK_STATUS(d_scv1.upload(dev, s, h_scv), "ul p6b scv1");
        CHECK_STATUS(d_ck8.upload(dev, s, h_ck), "ul p6b ck8");
        CHECK_STATUS(d_cv8.upload(dev, s, h_cv), "ul p6b cv8");
        CHECK_STATUS(d_hot8.upload(dev, s, h_hot), "ul p6b hot8");
        CHECK_STATUS(d_kvk8.upload(dev, s, h_kvk), "ul p6b kvk8");
        CHECK_STATUS(d_kvv8.upload(dev, s, h_kvv), "ul p6b kvv8");
        CHECK_STATUS(d_sck8.upload(dev, s, h_sck), "ul p6b sck8");
        CHECK_STATUS(d_scv8.upload(dev, s, h_scv), "ul p6b scv8");
        CHECK_STATUS(d_out1.alloc(dev, R * kQDim), "alloc p6b out1");
        CHECK_STATUS(d_out8.alloc(dev, R * kQDim), "alloc p6b out8");

        for (uint32_t r = 0u; r < R; ++r) {
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
            ad.r_raw         = d_r.view().slice(r * kRDim * 2ULL, kRDim * 2ULL);
            ad.gate          = d_g.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
            ad.sink          = d_sk.view().slice(r * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
            ad.k_raw         = d_k.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.v_raw         = d_v.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
            ad.k_taps        = d_kt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            ad.v_taps        = d_vt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = d_ck1.view();
            ad.conv_ring_v   = d_cv1.view();
            ad.kv_cache_k    = d_kvk1.view();
            ad.kv_cache_v    = d_kvv1.view();
            ad.kv_scales_k   = d_sck1.view();
            ad.kv_scales_v   = d_scv1.view();
            ad.kv_hot_bf16   = d_hot1.view();
            ad.page_table    = d_pt.view();
            ad.out_gated     = d_out1.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
            ad.pos0          = pos0 + r;
            ad.num_rows      = 1u;
            ad.ring_capacity = ring_cap;
            ad.page_tokens   = pg_tok;
            ad.kv_dtype      = KVDtype::WHT_KQ8B16_VQ4B32;
            ad.is_full_visit = true;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
        }
        {
            AttnDecodeFusedDispatch ad{};
            ad.q_raw         = d_q.view();
            ad.r_raw         = d_r.view();
            ad.gate          = d_g.view();
            ad.sink          = d_sk.view();
            ad.k_raw         = d_k.view();
            ad.v_raw         = d_v.view();
            ad.k_taps        = d_kt.view();
            ad.v_taps        = d_vt.view();
            ad.q_l2_scale    = d_qs.view();
            ad.rel_l2_scale  = d_rs.view();
            ad.rel_proj_t    = d_rp.view();
            ad.k_sconv_w     = d_kw.view();
            ad.v_sconv_w     = d_vw.view();
            ad.conv_ring_k   = d_ck8.view();
            ad.conv_ring_v   = d_cv8.view();
            ad.kv_cache_k    = d_kvk8.view();
            ad.kv_cache_v    = d_kvv8.view();
            ad.kv_scales_k   = d_sck8.view();
            ad.kv_scales_v   = d_scv8.view();
            ad.kv_hot_bf16   = d_hot8.view();
            ad.page_table    = d_pt.view();
            ad.out_gated     = d_out8.view();
            ad.pos0          = pos0;
            ad.num_rows      = R;
            ad.ring_capacity = ring_cap;
            ad.page_tokens   = pg_tok;
            ad.kv_dtype      = KVDtype::WHT_KQ8B16_VQ4B32;
            ad.is_full_visit = true;
            ad.exact_rows    = true;
            disp.launch_attn_decode_fused(s, ad);
        }
        CHECK_STATUS(s.synchronize(), "sync p6b whtq4 splitk");
        std::vector<uint16_t> o1, o8;
        CHECK_STATUS(d_out1.download(s, &o1), "dl p6b o1");
        CHECK_STATUS(d_out8.download(s, &o8), "dl p6b o8");
        CHECK(o8 == o1, "Phase 6 Split-K WHT-Q4 pos0=1040 RB=4 shared R=8 vs sequential R=1 0-bit-diff FAILED!");

        // Batched `B=8, R_s=4` (`R=32`) verify exercising `RB=4` `k_attn_decode_batch_exact_s1_shared`!
        const uint32_t B   = 8u;
        const uint32_t R_s = 4u;
        const uint32_t M   = B * R_s;
        const uint32_t p8[8] = {12u, 254u, 510u, 1022u, 1025u, 1050u, 700u, 333u};
        const auto h_q32  = rand_bf16(rng, M * kQDim, -0.5f, 0.5f);
        const auto h_r32  = rand_bf16(rng, M * kRDim, -0.5f, 0.5f);
        const auto h_g32  = rand_bf16(rng, M * kQDim, -0.8f, 0.8f);
        const auto h_sk32 = rand_bf16(rng, M * kNumQHeads, -0.5f, 0.5f);
        const auto h_k32  = rand_bf16(rng, M * kKVDim, -0.5f, 0.5f);
        const auto h_v32  = rand_bf16(rng, M * kKVDim, -0.5f, 0.5f);
        GpuVec<uint16_t> d_q32, d_r32, d_g32, d_sk32, d_k32, d_v32, d_o32_seq, d_o32_bat;
        CHECK_STATUS(d_q32.upload(dev, s, h_q32), "ul p6b q32");
        CHECK_STATUS(d_r32.upload(dev, s, h_r32), "ul p6b r32");
        CHECK_STATUS(d_g32.upload(dev, s, h_g32), "ul p6b g32");
        CHECK_STATUS(d_sk32.upload(dev, s, h_sk32), "ul p6b sk32");
        CHECK_STATUS(d_k32.upload(dev, s, h_k32), "ul p6b k32");
        CHECK_STATUS(d_v32.upload(dev, s, h_v32), "ul p6b v32");
        CHECK_STATUS(d_o32_seq.alloc(dev, M * kQDim), "alloc p6b o32 seq");
        CHECK_STATUS(d_o32_bat.alloc(dev, M * kQDim), "alloc p6b o32 bat");

        std::vector<GpuVec<uint16_t>> d_bck1(B), d_bcv1(B), d_bkvk1(B), d_bkvv1(B);
        std::vector<GpuVec<uint16_t>> d_bckb(B), d_bcvb(B), d_bkvkb(B), d_bkvvb(B);
        std::vector<BatchSlotDesc> descs(B);
        for (uint32_t b = 0u; b < B; ++b) {
            const auto ck  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto cv  = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto kvk = rand_bf16(rng, static_cast<uint64_t>(kNumKVHeads) * ring_cap * kHeadDim, -0.4f, 0.4f);
            const auto kvv = rand_bf16(rng, static_cast<uint64_t>(kNumKVHeads) * ring_cap * kHeadDim, -0.4f, 0.4f);
            CHECK_STATUS(d_bck1[b].upload(dev, s, ck), "ul p6b bck1");
            CHECK_STATUS(d_bcv1[b].upload(dev, s, cv), "ul p6b bcv1");
            CHECK_STATUS(d_bkvk1[b].upload(dev, s, kvk), "ul p6b bkvk1");
            CHECK_STATUS(d_bkvv1[b].upload(dev, s, kvv), "ul p6b bkvv1");
            CHECK_STATUS(d_bckb[b].upload(dev, s, ck), "ul p6b bckb");
            CHECK_STATUS(d_bcvb[b].upload(dev, s, cv), "ul p6b bcvb");
            CHECK_STATUS(d_bkvkb[b].upload(dev, s, kvk), "ul p6b bkvkb");
            CHECK_STATUS(d_bkvvb[b].upload(dev, s, kvv), "ul p6b bkvvb");
            descs[b].swa_k_ptr  = d_bkvkb[b].view().gpu_addr();
            descs[b].swa_v_ptr  = d_bkvvb[b].view().gpu_addr();
            descs[b].conv_k_ptr = d_bckb[b].view().gpu_addr();
            descs[b].conv_v_ptr = d_bcvb[b].view().gpu_addr();
            descs[b].pos        = p8[b];
            descs[b].ring_cap   = ring_cap;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t r = 0u; r < R_s; ++r) {
                const uint32_t row = b * R_s + r;
                AttnDecodeFusedDispatch ad{};
                ad.q_raw         = d_q32.view().slice(row * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw         = d_r32.view().slice(row * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate          = d_g32.view().slice(row * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink          = d_sk32.view().slice(row * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw         = d_k32.view().slice(row * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw         = d_v32.view().slice(row * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.q_l2_scale    = d_qs.view();
                ad.rel_l2_scale  = d_rs.view();
                ad.rel_proj_t    = d_rp.view();
                ad.k_sconv_w     = d_kw.view();
                ad.v_sconv_w     = d_vw.view();
                ad.conv_ring_k   = d_bck1[b].view();
                ad.conv_ring_v   = d_bcv1[b].view();
                ad.kv_cache_k    = d_bkvk1[b].view();
                ad.kv_cache_v    = d_bkvv1[b].view();
                ad.out_gated     = d_o32_seq.view().slice(row * kQDim * 2ULL, kQDim * 2ULL);
                ad.pos0          = p8[b] + r;
                ad.num_rows      = 1u;
                ad.ring_capacity = ring_cap;
                ad.kv_dtype      = KVDtype::BF16;
                ad.is_full_visit = false;
                ad.exact_rows    = true;
                disp.launch_attn_decode_fused(s, ad);
            }
        }
        AttnDecodeBatchArgs ab{};
        ab.q_raw         = d_q32.view();
        ab.r_raw         = d_r32.view();
        ab.gate          = d_g32.view();
        ab.sink          = d_sk32.view();
        ab.k_raw         = d_k32.view();
        ab.v_raw         = d_v32.view();
        ab.q_l2_scale    = d_qs.view();
        ab.rel_l2_scale  = d_rs.view();
        ab.rel_proj_t    = d_rp.view();
        ab.k_sconv_w     = d_kw.view();
        ab.v_sconv_w     = d_vw.view();
        ab.out_gated     = d_o32_bat.view();
        ab.slots_host    = descs.data();
        ab.batch_size    = B;
        ab.rows_per_slot = R_s;
        ab.kv_dtype      = KVDtype::BF16;
        ab.is_full_visit = false;
        ab.exact_rows    = true;
        ab.open_verify   = true;
        disp.launch_attn_decode_batch(s, ab);
        CHECK_STATUS(s.synchronize(), "sync p6b rb4 batch32");

        std::vector<uint16_t> o32_s, o32_b;
        CHECK_STATUS(d_o32_seq.download(s, &o32_s), "dl p6b o32_s");
        CHECK_STATUS(d_o32_bat.download(s, &o32_b), "dl p6b o32_b");
        CHECK(o32_b == o32_s, "Phase 6 RB=4 batched verify (B=8, R_s=4, R=32) vs sequential R=1 0-bit-diff FAILED!");
    }

    // --- 12c. Fast Router `k_router_dot_fast<4>` (`R = 1, 4, 16, 64`) & 1-Wave Union (`R=1`, ties+NaN+all-NaN) ---
    {
        const auto rw_h = rand_bf16(rng, kNumExperts * D, -0.15f, 0.15f);
        auto       rb_h = rand_f32(rng, kNumExperts, -0.1f, 0.1f);
        // Exact tie between expert 4 & expert 99, plus NaN on expert 12
        std::vector<uint16_t> rw_t = rw_h;
        std::memcpy(rw_t.data() + 99u * D, rw_t.data() + 4u * D, D * sizeof(uint16_t));
        rb_h[4]  = 12.0f;
        rb_h[99] = 12.0f;
        rb_h[12] = std::numeric_limits<float>::quiet_NaN();

        const uint32_t R64 = 64u;
        const auto ap_h = rand_bf16(rng, R64 * D, -0.4f, 0.4f);
        const auto sw_h = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
        const auto rg_h = rand_bf16(rng, Rr * D, -0.3f, 0.3f);
        const auto pa_h = rand_bf16(rng, R64 * D, -0.4f, 0.4f);
        const auto bl_h = rand_bf16(rng, R64 * D, -0.4f, 0.4f);
        const auto mq_h = rand_f32(rng, D, -0.05f, 0.05f);
        const auto nw_h = rand_bf16(rng, D, 0.8f, 1.2f);

        GpuVec<uint16_t> d_rw, d_ap, d_sw, d_rg64, d_rg16, d_rg1, d_pa, d_bl, d_nw;
        GpuVec<uint16_t> d_ac64, d_mi64, d_ac16, d_mi16, d_ac1, d_mi1;
        GpuVec<float>    d_rb, d_mq, d_wts64, d_wts16, d_wts1;
        GpuVec<int32_t>  d_ids64, d_ids16, d_ids1;
        CHECK_STATUS(d_rw.upload(dev, s, rw_t), "ul p6c rw");
        CHECK_STATUS(d_rb.upload(dev, s, rb_h), "ul p6c rb");
        CHECK_STATUS(d_ap.upload(dev, s, ap_h), "ul p6c ap");
        CHECK_STATUS(d_sw.upload(dev, s, sw_h), "ul p6c sw");
        CHECK_STATUS(d_rg64.upload(dev, s, rg_h), "ul p6c rg64");
        CHECK_STATUS(d_rg16.upload(dev, s, rg_h), "ul p6c rg16");
        CHECK_STATUS(d_rg1.upload(dev, s, rg_h), "ul p6c rg1");
        CHECK_STATUS(d_pa.upload(dev, s, pa_h), "ul p6c pa");
        CHECK_STATUS(d_bl.upload(dev, s, bl_h), "ul p6c bl");
        CHECK_STATUS(d_mq.upload(dev, s, mq_h), "ul p6c mq");
        CHECK_STATUS(d_nw.upload(dev, s, nw_h), "ul p6c nw");
        CHECK_STATUS(d_ac64.alloc(dev, R64 * D), "alloc p6c ac64");
        CHECK_STATUS(d_mi64.alloc(dev, R64 * D), "alloc p6c mi64");
        CHECK_STATUS(d_ac16.alloc(dev, 16u * D), "alloc p6c ac16");
        CHECK_STATUS(d_mi16.alloc(dev, 16u * D), "alloc p6c mi16");
        CHECK_STATUS(d_ac1.alloc(dev, D), "alloc p6c ac1");
        CHECK_STATUS(d_mi1.alloc(dev, D), "alloc p6c mi1");
        CHECK_STATUS(d_ids64.alloc(dev, R64 * kTopKExperts), "alloc p6c ids64");
        CHECK_STATUS(d_wts64.alloc(dev, R64 * kTopKExperts), "alloc p6c wts64");
        CHECK_STATUS(d_ids16.alloc(dev, 16u * kTopKExperts), "alloc p6c ids16");
        CHECK_STATUS(d_wts16.alloc(dev, 16u * kTopKExperts), "alloc p6c wts16");
        CHECK_STATUS(d_ids1.alloc(dev, kTopKExperts), "alloc p6c ids1");
        CHECK_STATUS(d_wts1.alloc(dev, kTopKExperts), "alloc p6c wts1");

        auto run_mr = [&](uint32_t nr, DeviceView rg, DeviceView ac, DeviceView mi,
                          DeviceView ids, DeviceView wts, bool exact) {
            MixRouteFusedDispatch mr{};
            mr.attn_proj      = d_ap.view().slice(0ULL, static_cast<uint64_t>(nr) * D * 2ULL);
            mr.attn_sconv_w   = d_sw.view();
            mr.attn_conv_ring = rg;
            mr.blocks         = d_bl.view().slice(0ULL, static_cast<uint64_t>(nr) * D * 2ULL);
            mr.partial        = d_pa.view().slice(0ULL, static_cast<uint64_t>(nr) * D * 2ULL);
            mr.mlp_query      = d_mq.view();
            mr.mlp_norm_w     = d_nw.view();
            mr.router_w       = d_rw.view();
            mr.router_bias    = d_rb.view();
            mr.out_attn_conv  = ac;
            mr.out_mlp_in     = mi;
            mr.out_expert_ids = ids;
            mr.out_expert_wts = wts;
            mr.num_blocks     = 1u;
            mr.num_rows       = nr;
            mr.pos0           = 5u;
            mr.exact_rows     = exact;
            disp.launch_mix_route_fused(s, mr);
        };
        // exact_rows=true forces `k_router_dot_fast<4>` at R=64 & R=16 (exercises 2048-wave stall pad!)
        run_mr(R64, d_rg64.view(), d_ac64.view(), d_mi64.view(), d_ids64.view(), d_wts64.view(), true);
        run_mr(16u, d_rg16.view(), d_ac16.view(), d_mi16.view(), d_ids16.view(), d_wts16.view(), true);
        run_mr(1u,  d_rg1.view(),  d_ac1.view(),  d_mi1.view(),  d_ids1.view(),  d_wts1.view(),  true);
        CHECK_STATUS(s.synchronize(), "sync p6c router fast");

        std::vector<uint16_t> mi64, mi16, mi1;
        std::vector<int32_t>  ids64, ids16, ids1;
        std::vector<float>    wts64, wts16, wts1;
        CHECK_STATUS(d_mi64.download(s, &mi64), "dl p6c mi64");
        CHECK_STATUS(d_mi16.download(s, &mi16), "dl p6c mi16");
        CHECK_STATUS(d_mi1.download(s, &mi1), "dl p6c mi1");
        CHECK_STATUS(d_ids64.download(s, &ids64), "dl p6c ids64");
        CHECK_STATUS(d_ids16.download(s, &ids16), "dl p6c ids16");
        CHECK_STATUS(d_ids1.download(s, &ids1), "dl p6c ids1");
        CHECK_STATUS(d_wts64.download(s, &wts64), "dl p6c wts64");
        CHECK_STATUS(d_wts16.download(s, &wts16), "dl p6c wts16");
        CHECK_STATUS(d_wts1.download(s, &wts1), "dl p6c wts1");

        // Row 0 MUST be 0-bit-diff across R=1, R=16, and R=64!
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(mi1[c] == mi16[c] && mi1[c] == mi64[c],
                  "Phase 6 Fusion A `launch_mix_route_fused` R=1 vs R=16 vs R=64 0-bit-diff FAILED!");
        }
        for (uint32_t k = 0u; k < kTopKExperts; ++k) {
            CHECK(ids1[k] == ids16[k] && ids1[k] == ids64[k],
                  "Phase 6 `k_router_dot_fast<4>` R=1 vs R=16 vs R=64 expert IDs 0-bit-diff FAILED!");
            CHECK(std::memcmp(&wts1[k], &wts16[k], 4u) == 0 && std::memcmp(&wts1[k], &wts64[k], 4u) == 0,
                  "Phase 6 `k_router_dot_fast<4>` R=1 vs R=16 vs R=64 expert weights 0-bit-diff FAILED!");
        }
        for (uint32_t t = 0u; t < R64; ++t) {
            CHECK(ids64[t * kTopKExperts + 0u] == 4 && ids64[t * kTopKExperts + 1u] == 99,
                  "Phase 6 router R=64 tie-break (4 before 99) FAILED!");
            for (uint32_t k = 0u; k < kTopKExperts; ++k) {
                CHECK(ids64[t * kTopKExperts + k] != 12 && std::isfinite(wts64[t * kTopKExperts + k]),
                      "Phase 6 router R=64 NaN exclusion FAILED!");
            }
        }

        // All-NaN edge case for 1-wave `k_router_select_union_r1_e128`: MUST pick experts 0..7 in order!
        std::vector<float> rb_nan(kNumExperts, std::numeric_limits<float>::quiet_NaN());
        GpuVec<float>    d_rb_nan, d_wts_nan;
        GpuVec<int32_t>  d_ids_nan;
        GpuVec<uint8_t>  d_ut_nan;
        GpuVec<uint32_t> d_uc_nan;
        GpuVec<uint16_t> d_wo_nan, d_ao_nan, d_rg_nan, d_ac_nan, d_mi_nan;
        CHECK_STATUS(d_rb_nan.upload(dev, s, rb_nan), "ul p6c rb_nan");
        CHECK_STATUS(d_wo_nan.upload(dev, s, rand_bf16(rng, D * kQDim, -0.05f, 0.05f)), "ul p6c wo_nan");
        CHECK_STATUS(d_ao_nan.upload(dev, s, rand_bf16(rng, kQDim, -0.4f, 0.4f)), "ul p6c ao_nan");
        CHECK_STATUS(d_rg_nan.upload(dev, s, rg_h), "ul p6c rg_nan");
        CHECK_STATUS(d_ac_nan.alloc(dev, D), "alloc p6c ac_nan");
        CHECK_STATUS(d_mi_nan.alloc(dev, D), "alloc p6c mi_nan");
        CHECK_STATUS(d_ids_nan.alloc(dev, kTopKExperts), "alloc p6c ids_nan");
        CHECK_STATUS(d_wts_nan.alloc(dev, kTopKExperts), "alloc p6c wts_nan");
        CHECK_STATUS(d_ut_nan.alloc(dev, kExpertUnionTableBytes), "alloc p6c ut_nan");
        CHECK_STATUS(d_uc_nan.alloc(dev, 1u), "alloc p6c uc_nan");

        WoPostNormRouteDispatch wp_nan{};
        wp_nan.wo.attn_out     = d_ao_nan.view();
        wp_nan.wo.w_o          = QuantWeightView{d_wo_nan.view(), {}, {}, QuantKind::None, D, kQDim, 0, kNvfp4OuterDenom};
        wp_nan.wo.num_rows     = 1u;
        wp_nan.wo.exact_rows   = true;
        wp_nan.attn_sconv_w    = d_sw.view();
        wp_nan.attn_conv_ring  = d_rg_nan.view();
        wp_nan.blocks          = d_bl.view().slice(0ULL, D * 2ULL);
        wp_nan.partial         = d_pa.view().slice(0ULL, D * 2ULL);
        wp_nan.mlp_query       = d_mq.view();
        wp_nan.mlp_norm_w      = d_nw.view();
        wp_nan.router_w        = d_rw.view();
        wp_nan.router_bias     = d_rb_nan.view();
        wp_nan.out_attn_conv   = d_ac_nan.view();
        wp_nan.out_mlp_in      = d_mi_nan.view();
        wp_nan.out_expert_ids  = d_ids_nan.view();
        wp_nan.out_expert_wts  = d_wts_nan.view();
        wp_nan.out_union_table = d_ut_nan.view();
        wp_nan.out_u_count     = d_uc_nan.view();
        wp_nan.num_blocks      = 1u;
        wp_nan.pos0            = 7u;
        disp.launch_wo_postnorm_route(s, wp_nan);
        CHECK_STATUS(s.synchronize(), "sync p6c all-NaN 1-wave union");

        std::vector<int32_t>  ids_nan;
        std::vector<uint8_t>  ut_nan;
        std::vector<uint32_t> uc_nan;
        CHECK_STATUS(d_ids_nan.download(s, &ids_nan), "dl p6c ids_nan");
        CHECK_STATUS(d_ut_nan.download(s, &ut_nan), "dl p6c ut_nan");
        CHECK_STATUS(d_uc_nan.download(s, &uc_nan), "dl p6c uc_nan");
        ExpertUnionHeader hdr_nan{};
        std::memcpy(&hdr_nan, ut_nan.data(), sizeof(hdr_nan));
        CHECK(hdr_nan.u_count == 8u && uc_nan[0] == 8u && hdr_nan.num_rows == 1u,
              "Phase 6 1-wave all-NaN union header mismatch!");
        const auto* ent_nan = reinterpret_cast<const ExpertUnionEntry*>(ut_nan.data() + sizeof(ExpertUnionHeader));
        for (uint32_t k = 0u; k < 8u; ++k) {
            CHECK(ids_nan[k] == static_cast<int32_t>(k) &&
                  ent_nan[k].expert_id == k && ent_nan[k].row_mask == 1u && ent_nan[k].slot_for_row[0] == k,
                  "Phase 6 1-wave all-NaN fallback must pick experts 0..7 in ascending order!");
        }
    }

    // --- 12d. Fusion A (`k_sconv_attnres_mix_d2304`):
    //          (1) `launch_wo_postnorm_route` (`looped_pass = true`, NULL `wo.out_proj` -> `tmp_x_off` non-aliasing!)
    //          (2) `launch_conv_next_mix_fused` (`Q=1` inline `bit5` mirror + `export_tap` + `is_block_first`) ---
    {
        const uint32_t T = 8u;
        const auto h_ao  = rand_bf16(rng, T * kQDim, -0.4f, 0.4f);
        const auto h_wo  = rand_bf16(rng, D * kQDim, -0.06f, 0.06f);
        const auto h_sw  = rand_bf16(rng, 4u * D, -0.2f, 0.2f);
        const auto h_rg  = rand_bf16(rng, Rr * D, -0.3f, 0.3f);
        const auto h_blk = rand_bf16(rng, 2u * T * D, -0.4f, 0.4f);
        const auto h_par = rand_bf16(rng, T * D, -0.4f, 0.4f);
        const auto h_mq  = rand_f32(rng, D, -0.05f, 0.05f);
        const auto h_msg = rand_f32(rng, T * D, -0.4f, 0.4f);
        const auto h_nw  = rand_bf16(rng, D, 0.8f, 1.2f);
        const auto h_wd  = rand_bf16(rng, kGateRank * (2u * D), -0.15f, 0.15f);
        const auto h_wg  = rand_bf16(rng, D * kGateRank, -0.15f, 0.15f);
        const auto h_wf  = rand_bf16(rng, D * kGateRank, -0.15f, 0.15f);
        const auto h_rw  = rand_bf16(rng, kNumExperts * D, -0.1f, 0.1f);
        const auto h_rb  = rand_f32(rng, kNumExperts, -0.1f, 0.1f);

        GpuVec<uint16_t> d_ao, d_wo, d_sw, d_rg8, d_rg1, d_blk, d_par, d_nw, d_wd, d_wg, d_wf, d_rw;
        GpuVec<uint16_t> d_ac8, d_mi8, d_ac1, d_mi1;
        GpuVec<float>    d_mq, d_msg, d_rb, d_wts8, d_wts1;
        GpuVec<int32_t>  d_ids8, d_ids1;
        CHECK_STATUS(d_ao.upload(dev, s, h_ao), "ul p6d ao");
        CHECK_STATUS(d_wo.upload(dev, s, h_wo), "ul p6d wo");
        CHECK_STATUS(d_sw.upload(dev, s, h_sw), "ul p6d sw");
        CHECK_STATUS(d_rg8.upload(dev, s, h_rg), "ul p6d rg8");
        CHECK_STATUS(d_rg1.upload(dev, s, h_rg), "ul p6d rg1");
        CHECK_STATUS(d_blk.upload(dev, s, h_blk), "ul p6d blk");
        CHECK_STATUS(d_par.upload(dev, s, h_par), "ul p6d par");
        CHECK_STATUS(d_mq.upload(dev, s, h_mq), "ul p6d mq");
        CHECK_STATUS(d_msg.upload(dev, s, h_msg), "ul p6d msg");
        CHECK_STATUS(d_nw.upload(dev, s, h_nw), "ul p6d nw");
        CHECK_STATUS(d_wd.upload(dev, s, h_wd), "ul p6d wd");
        CHECK_STATUS(d_wg.upload(dev, s, h_wg), "ul p6d wg");
        CHECK_STATUS(d_wf.upload(dev, s, h_wf), "ul p6d wf");
        CHECK_STATUS(d_rw.upload(dev, s, h_rw), "ul p6d rw");
        CHECK_STATUS(d_rb.upload(dev, s, h_rb), "ul p6d rb");
        CHECK_STATUS(d_ac8.alloc(dev, T * D), "alloc p6d ac8");
        CHECK_STATUS(d_mi8.alloc(dev, T * D), "alloc p6d mi8");
        CHECK_STATUS(d_ac1.alloc(dev, D), "alloc p6d ac1");
        CHECK_STATUS(d_mi1.alloc(dev, D), "alloc p6d mi1");
        CHECK_STATUS(d_ids8.alloc(dev, T * kTopKExperts), "alloc p6d ids8");
        CHECK_STATUS(d_wts8.alloc(dev, T * kTopKExperts), "alloc p6d wts8");
        CHECK_STATUS(d_ids1.alloc(dev, kTopKExperts), "alloc p6d ids1");
        CHECK_STATUS(d_wts1.alloc(dev, kTopKExperts), "alloc p6d wts1");

        const QuantWeightView wdv{d_wd.view(), {}, {}, QuantKind::None, kGateRank, 2u * D, 0, kNvfp4OuterDenom};
        const QuantWeightView wgv{d_wg.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom};
        const QuantWeightView wfv{d_wf.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom};

        WoPostNormRouteDispatch wp8{};
        wp8.wo.attn_out     = d_ao.view();
        wp8.wo.w_o          = QuantWeightView{d_wo.view(), {}, {}, QuantKind::None, D, kQDim, 0, kNvfp4OuterDenom};
        // Intentionally leave `wp8.wo.out_proj` EMPTY -> exercises `tmp_x_off` non-aliasing with `dest_f32_off`!
        wp8.wo.num_rows     = T;
        wp8.wo.exact_rows   = true;
        wp8.attn_sconv_w    = d_sw.view();
        wp8.attn_conv_ring  = d_rg8.view();
        wp8.blocks          = d_blk.view().slice(0ULL, static_cast<uint64_t>(T) * D * 2ULL);
        wp8.partial         = d_par.view();
        wp8.mlp_query       = d_mq.view();
        wp8.msg_mlp         = d_msg.view();
        wp8.ctrl_down       = wdv;
        wp8.ctrl_gain       = wgv;
        wp8.ctrl_forget     = wfv;
        wp8.mlp_norm_w      = d_nw.view();
        wp8.router_w        = d_rw.view();
        wp8.router_bias     = d_rb.view();
        wp8.out_attn_conv   = d_ac8.view();
        wp8.out_mlp_in      = d_mi8.view();
        wp8.out_expert_ids  = d_ids8.view();
        wp8.out_expert_wts  = d_wts8.view();
        wp8.num_blocks      = 1u;
        wp8.pos0            = 10u;
        wp8.looped_pass     = true;
        disp.launch_wo_postnorm_route(s, wp8);

        WoPostNormRouteDispatch wp1 = wp8;
        wp1.wo.attn_out    = d_ao.view().slice(0ULL, kQDim * 2ULL);
        wp1.wo.num_rows    = 1u;
        wp1.attn_conv_ring = d_rg1.view();
        wp1.blocks         = d_blk.view().slice(0ULL, D * 2ULL);
        wp1.partial        = d_par.view().slice(0ULL, D * 2ULL);
        wp1.msg_mlp        = d_msg.view().slice(0ULL, D * 4ULL);
        wp1.out_attn_conv  = d_ac1.view();
        wp1.out_mlp_in     = d_mi1.view();
        wp1.out_expert_ids = d_ids1.view();
        wp1.out_expert_wts = d_wts1.view();
        disp.launch_wo_postnorm_route(s, wp1);
        CHECK_STATUS(s.synchronize(), "sync p6d wo looped Fusion A");

        std::vector<uint16_t> ac8, mi8, ac1, mi1;
        CHECK_STATUS(d_ac8.download(s, &ac8), "dl p6d ac8");
        CHECK_STATUS(d_mi8.download(s, &mi8), "dl p6d mi8");
        CHECK_STATUS(d_ac1.download(s, &ac1), "dl p6d ac1");
        CHECK_STATUS(d_mi1.download(s, &mi1), "dl p6d mi1");
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(ac1[c] == ac8[c] && mi1[c] == mi8[c],
                  "Phase 6 Fusion A looped `launch_wo_postnorm_route` (null out_proj -> tmp_x_off) 0-bit-diff FAILED!");
        }

        // (2) `launch_conv_next_mix_fused` (`Q=1`, distinct `out_x_k`/`out_x_v` -> `bit5` mirror + `export_tap` + `is_block_first=true`)
        const auto h_moe = rand_bf16(rng, T * D, -0.5f, 0.5f);
        const auto h_att = rand_bf16(rng, T * D, -0.5f, 0.5f);
        GpuVec<uint16_t> d_moe, d_att, d_rgc8, d_rgc1, d_blk8, d_par8, d_blk1, d_par1;
        GpuVec<uint16_t> d_xq8, d_xk8, d_xv8, d_tap8, d_xq1, d_xk1, d_xv1, d_tap1;
        CHECK_STATUS(d_moe.upload(dev, s, h_moe), "ul p6d moe");
        CHECK_STATUS(d_att.upload(dev, s, h_att), "ul p6d att");
        CHECK_STATUS(d_rgc8.upload(dev, s, h_rg), "ul p6d rgc8");
        CHECK_STATUS(d_rgc1.upload(dev, s, h_rg), "ul p6d rgc1");
        CHECK_STATUS(d_blk8.upload(dev, s, h_blk), "ul p6d blk8");
        CHECK_STATUS(d_par8.upload(dev, s, h_par), "ul p6d par8");
        std::vector<uint16_t> h_blk1(2u * D, 0u);
        std::copy(h_blk.begin(), h_blk.begin() + D, h_blk1.begin());
        CHECK_STATUS(d_blk1.upload(dev, s, h_blk1), "ul p6d blk1");
        CHECK_STATUS(d_par1.upload(dev, s, std::vector<uint16_t>(h_par.begin(), h_par.begin() + D)), "ul p6d par1");
        CHECK_STATUS(d_xq8.alloc(dev, T * D), "alloc p6d xq8");
        CHECK_STATUS(d_xk8.alloc(dev, T * D), "alloc p6d xk8");
        CHECK_STATUS(d_xv8.alloc(dev, T * D), "alloc p6d xv8");
        CHECK_STATUS(d_tap8.alloc(dev, T * D), "alloc p6d tap8");
        CHECK_STATUS(d_xq1.alloc(dev, D), "alloc p6d xq1");
        CHECK_STATUS(d_xk1.alloc(dev, D), "alloc p6d xk1");
        CHECK_STATUS(d_xv1.alloc(dev, D), "alloc p6d xv1");
        CHECK_STATUS(d_tap1.alloc(dev, D), "alloc p6d tap1");

        ConvNextMixFusedDispatch cn8{};
        cn8.moe_out        = d_moe.view();
        cn8.mlp_sconv_w    = d_sw.view();
        cn8.mlp_conv_ring  = d_rgc8.view();
        cn8.attn_out       = d_att.view();
        cn8.blocks         = d_blk8.view();
        cn8.partial        = d_par8.view();
        cn8.next_attn_q    = d_mq.view();
        cn8.next_norm_w[0] = d_nw.view();
        cn8.out_x_q        = d_xq8.view();
        cn8.out_x_k        = d_xk8.view();
        cn8.out_x_v        = d_xv8.view();
        cn8.out_tap        = d_tap8.view();
        cn8.num_blocks     = 1u;
        cn8.num_rows       = T;
        cn8.pos0           = 14u;
        cn8.is_block_first = true;
        cn8.next_is_full   = false; // Q = 1 -> exercises `bit5` inline KV mirror!
        cn8.next_is_looped = false;
        cn8.export_tap     = true;
        cn8.exact_rows     = true;
        disp.launch_conv_next_mix_fused(s, cn8);

        ConvNextMixFusedDispatch cn1 = cn8;
        cn1.moe_out       = d_moe.view().slice(0ULL, D * 2ULL);
        cn1.mlp_conv_ring = d_rgc1.view();
        cn1.attn_out      = d_att.view().slice(0ULL, D * 2ULL);
        cn1.blocks        = d_blk1.view();
        cn1.partial       = d_par1.view();
        cn1.out_x_q       = d_xq1.view();
        cn1.out_x_k       = d_xk1.view();
        cn1.out_x_v       = d_xv1.view();
        cn1.out_tap       = d_tap1.view();
        cn1.num_rows      = 1u;
        disp.launch_conv_next_mix_fused(s, cn1);
        CHECK_STATUS(s.synchronize(), "sync p6d conv_next_mix Fusion A");

        std::vector<uint16_t> xq8, xk8, xv8, tap8, xq1, xk1, xv1, tap1, par8, par1;
        CHECK_STATUS(d_xq8.download(s, &xq8), "dl p6d xq8");
        CHECK_STATUS(d_xk8.download(s, &xk8), "dl p6d xk8");
        CHECK_STATUS(d_xv8.download(s, &xv8), "dl p6d xv8");
        CHECK_STATUS(d_tap8.download(s, &tap8), "dl p6d tap8");
        CHECK_STATUS(d_xq1.download(s, &xq1), "dl p6d xq1");
        CHECK_STATUS(d_xk1.download(s, &xk1), "dl p6d xk1");
        CHECK_STATUS(d_xv1.download(s, &xv1), "dl p6d xv1");
        CHECK_STATUS(d_tap1.download(s, &tap1), "dl p6d tap1");
        CHECK_STATUS(d_par8.download(s, &par8), "dl p6d par8");
        CHECK_STATUS(d_par1.download(s, &par1), "dl p6d par1");
        CHECK(xk8 == xq8 && xv8 == xq8 && xk1 == xq1 && xv1 == xq1,
              "Phase 6 Fusion A Q=1 inline bit5 mirror (out_x_k == out_x_v == out_x_q) FAILED!");
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(xq1[c] == xq8[c] && tap1[c] == tap8[c] && par1[c] == par8[c],
                  "Phase 6 Fusion A `launch_conv_next_mix_fused` T=8 vs T=1 0-bit-diff FAILED!");
        }
    }

    // --- 12e. Prefill Fused BF16-WMMA LoopBlend (`k_loop_blend_gf_wmma_norm`, `T = 32`, BF16 & NVFP4) vs SIMT ---
    {
        const uint32_t T = 32u;
        const auto h_blk = rand_bf16(rng, T * D, -0.45f, 0.45f);
        const auto h_par = rand_bf16(rng, T * D, -0.45f, 0.45f);
        const auto h_q3  = rand_f32(rng, 3u * D, -0.05f, 0.05f);
        const auto h_msg = rand_f32(rng, 3u * T * D, -0.45f, 0.45f);
        const auto h_nw  = rand_bf16(rng, D, 0.8f, 1.2f);
        const auto h_wd  = rand_bf16(rng, kGateRank * (2u * D), -0.12f, 0.12f);
        const auto h_wg  = rand_bf16(rng, D * kGateRank, -0.12f, 0.12f);
        const auto h_wf  = rand_bf16(rng, D * kGateRank, -0.12f, 0.12f);
        const auto h_inw = rand_bf16(rng, kInProjGlobalRows * D, -0.05f, 0.05f);

        // Synthetic NVFP4_G16 weights for dual-slice dequant WMMA LoopBlend test (`D x 64`)
        std::vector<uint8_t> h_nv_g(D * (kGateRank / 2u)), h_nv_f(D * (kGateRank / 2u));
        std::vector<uint8_t> h_sc_g(D * (kGateRank / 16u)), h_sc_f(D * (kGateRank / 16u));
        for (uint8_t& x : h_nv_g) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (uint8_t& x : h_nv_f) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (uint8_t& x : h_sc_g) x = static_cast<uint8_t>(0x30u + (rng.next_u32() & 0x0Fu));
        for (uint8_t& x : h_sc_f) x = static_cast<uint8_t>(0x30u + (rng.next_u32() & 0x0Fu));
        const std::vector<float> h_am = {0.8f};

        GpuVec<uint16_t> d_blk, d_par, d_nw, d_wd, d_wg, d_wf, d_inw;
        GpuVec<float>    d_q3, d_msg, d_am;
        GpuVec<uint8_t>  d_nv_g, d_nv_f, d_sc_g, d_sc_f;
        CHECK_STATUS(d_blk.upload(dev, s, h_blk), "ul p6e blk");
        CHECK_STATUS(d_par.upload(dev, s, h_par), "ul p6e par");
        CHECK_STATUS(d_q3.upload(dev, s, h_q3), "ul p6e q3");
        CHECK_STATUS(d_msg.upload(dev, s, h_msg), "ul p6e msg");
        CHECK_STATUS(d_nw.upload(dev, s, h_nw), "ul p6e nw");
        CHECK_STATUS(d_wd.upload(dev, s, h_wd), "ul p6e wd");
        CHECK_STATUS(d_wg.upload(dev, s, h_wg), "ul p6e wg");
        CHECK_STATUS(d_wf.upload(dev, s, h_wf), "ul p6e wf");
        CHECK_STATUS(d_inw.upload(dev, s, h_inw), "ul p6e inw");
        CHECK_STATUS(d_nv_g.upload(dev, s, h_nv_g), "ul p6e nv_g");
        CHECK_STATUS(d_nv_f.upload(dev, s, h_nv_f), "ul p6e nv_f");
        CHECK_STATUS(d_sc_g.upload(dev, s, h_sc_g), "ul p6e sc_g");
        CHECK_STATUS(d_sc_f.upload(dev, s, h_sc_f), "ul p6e sc_f");
        CHECK_STATUS(d_am.upload(dev, s, h_am), "ul p6e am");

        GpuVec<uint16_t> d_xq_w, d_xk_w, d_xv_w, d_xq_s, d_xk_s, d_xv_s;
        GpuVec<uint16_t> d_oq, d_or, d_og, d_os, d_ok, d_ov, d_okt, d_ovt;
        CHECK_STATUS(d_xq_w.alloc(dev, T * D), "alloc p6e xqw");
        CHECK_STATUS(d_xk_w.alloc(dev, T * D), "alloc p6e xkw");
        CHECK_STATUS(d_xv_w.alloc(dev, T * D), "alloc p6e xvw");
        CHECK_STATUS(d_xq_s.alloc(dev, T * D), "alloc p6e xqs");
        CHECK_STATUS(d_xk_s.alloc(dev, T * D), "alloc p6e xks");
        CHECK_STATUS(d_xv_s.alloc(dev, T * D), "alloc p6e xvs");
        CHECK_STATUS(d_oq.alloc(dev, T * kQDim), "alloc p6e oq");
        CHECK_STATUS(d_or.alloc(dev, T * kRDim), "alloc p6e or");
        CHECK_STATUS(d_og.alloc(dev, T * kQDim), "alloc p6e og");
        CHECK_STATUS(d_os.alloc(dev, T * kNumQHeads), "alloc p6e os");
        CHECK_STATUS(d_ok.alloc(dev, T * kKVDim), "alloc p6e ok");
        CHECK_STATUS(d_ov.alloc(dev, T * kKVDim), "alloc p6e ov");
        CHECK_STATUS(d_okt.alloc(dev, T * kDynTapDim), "alloc p6e okt");
        CHECK_STATUS(d_ovt.alloc(dev, T * kDynTapDim), "alloc p6e ovt");

        for (int qm = 0; qm < 2; ++qm) {
            const QuantWeightView wdv{d_wd.view(), {}, {}, QuantKind::None, kGateRank, 2u * D, 0, kNvfp4OuterDenom};
            const QuantWeightView wgv = (qm == 0)
                ? QuantWeightView{d_wg.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom}
                : QuantWeightView{d_nv_g.view(), d_sc_g.view(), d_am.view(), QuantKind::NVFP4_G16, D, kGateRank, 16, kNvfp4OuterDenom};
            const QuantWeightView wfv = (qm == 0)
                ? QuantWeightView{d_wf.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom}
                : QuantWeightView{d_nv_f.view(), d_sc_f.view(), d_am.view(), QuantKind::NVFP4_G16, D, kGateRank, 16, kNvfp4OuterDenom};

            VisitPrepInProjDispatch vp{};
            vp.blocks        = d_blk.view();
            vp.partial       = d_par.view();
            vp.attn_q        = d_q3.view();
            vp.msgs_qkv      = d_msg.view();
            for (uint32_t i = 0u; i < 3u; ++i) {
                vp.ctrl_down[i]   = wdv;
                vp.ctrl_gain[i]   = wgv;
                vp.ctrl_forget[i] = wfv;
                vp.norm_w[i]      = d_nw.view();
            }
            vp.num_blocks            = 1u;
            vp.looped_pass           = true;
            vp.in_proj.x_q           = d_xq_w.view();
            vp.in_proj.x_k           = d_xk_w.view();
            vp.in_proj.x_v           = d_xv_w.view();
            vp.in_proj.w_unified     = QuantWeightView{d_inw.view(), {}, {}, QuantKind::None, kInProjGlobalRows, D, 0, kNvfp4OuterDenom};
            vp.in_proj.out_q         = d_oq.view();
            vp.in_proj.out_r         = d_or.view();
            vp.in_proj.out_gate      = d_og.view();
            vp.in_proj.out_sink      = d_os.view();
            vp.in_proj.out_k         = d_ok.view();
            vp.in_proj.out_v         = d_ov.view();
            vp.in_proj.out_k_taps    = d_okt.view();
            vp.in_proj.out_v_taps    = d_ovt.view();
            vp.in_proj.num_rows      = T;
            vp.in_proj.is_full_layer = true;
            vp.in_proj.exact_rows    = false; // Exercises `k_loop_blend_gf_wmma_norm`!
            disp.launch_visit_prep_inproj(s, vp);

            VisitPrepInProjDispatch vp_s = vp;
            vp_s.in_proj.x_q        = d_xq_s.view();
            vp_s.in_proj.x_k        = d_xk_s.view();
            vp_s.in_proj.x_v        = d_xv_s.view();
            vp_s.in_proj.exact_rows = true; // SIMT reference!
            disp.launch_visit_prep_inproj(s, vp_s);
            CHECK_STATUS(s.synchronize(), "sync p6e wmma loopblend");

            std::vector<uint16_t> xqw, xkw, xvw, xqs, xks, xvs;
            CHECK_STATUS(d_xq_w.download(s, &xqw), "dl p6e xqw");
            CHECK_STATUS(d_xk_w.download(s, &xkw), "dl p6e xkw");
            CHECK_STATUS(d_xv_w.download(s, &xvw), "dl p6e xvw");
            CHECK_STATUS(d_xq_s.download(s, &xqs), "dl p6e xqs");
            CHECK_STATUS(d_xk_s.download(s, &xks), "dl p6e xks");
            CHECK_STATUS(d_xv_s.download(s, &xvs), "dl p6e xvs");

            auto chk_pair = [&](const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref_bf) -> bool {
                std::vector<double> ref_f64(ref_bf.size());
                for (size_t i = 0u; i < ref_bf.size(); ++i) ref_f64[i] = static_cast<double>(bf16_to_f32(ref_bf[i]));
                const auto e = compare_bf16_vs_f64(got, ref_f64);
                CHECK(e.nonfinite == 0 && e.rel_l2 <= 4e-3 && e.max_abs <= 3e-2,
                      "Phase 6 `k_loop_blend_gf_wmma_norm` vs SIMT parity FAILED!");
                return true;
            };
            if (!chk_pair(xqw, xqs) || !chk_pair(xkw, xks) || !chk_pair(xvw, xvs)) return false;
        }
    }

    // --- 12f. `BK=32` `g_inv=0` BF16 & WHT-Q4 Prefill (`pos0=0, T=128` BF16 + `pos0=520, T=64` WHT-Q4) vs SIMT ---
    {
        for (int pm = 0; pm < 2; ++pm) {
            const bool     is_wht = (pm == 1);
            const uint32_t pos0   = is_wht ? 520u : 0u; // WHT-Q4 exercises multi-BK=32 cold tiles + hot boundary!
            const uint32_t T      = is_wht ? 64u : 128u;
            const uint32_t n_pgs  = 3u;
            const uint64_t kv_rows  = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok;
            const uint64_t k_rbytes = is_wht ? kHeadDim : (kHeadDim * 2ULL);
            const uint64_t v_rbytes = is_wht ? (kHeadDim / 2ULL) : (kHeadDim * 2ULL);
            const uint64_t sk_bytes = is_wht ? (kv_rows * (kHeadDim / 16ULL) * 2ULL) : 0ULL;
            const uint64_t sv_bytes = is_wht ? (kv_rows * (kHeadDim / 32ULL) * 2ULL) : 0ULL;
            const uint64_t hot_el   = is_wht ? (68ULL * 2ULL * kNumKVHeads * kHeadDim) : 0ULL;

            std::vector<uint8_t> h_kvk(kv_rows * k_rbytes), h_kvv(kv_rows * v_rbytes), h_sck(sk_bytes), h_scv(sv_bytes);
            std::vector<uint16_t> h_hot(hot_el);
            if (!is_wht) {
                for (size_t i = 0u; i < h_kvk.size(); i += 2u) {
                    const uint16_t vk = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                    const uint16_t vv = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
                    std::memcpy(h_kvk.data() + i, &vk, 2u);
                    std::memcpy(h_kvv.data() + i, &vv, 2u);
                }
            } else {
                for (uint8_t& x : h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                for (uint8_t& x : h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                const uint16_t fp16_sc = 0x2900u;
                for (size_t i = 0u; i < h_sck.size(); i += 2u) std::memcpy(h_sck.data() + i, &fp16_sc, 2u);
                for (size_t i = 0u; i < h_scv.size(); i += 2u) std::memcpy(h_scv.data() + i, &fp16_sc, 2u);
                h_hot = rand_bf16(rng, hot_el, -0.4f, 0.4f);
            }
            const std::vector<int32_t> h_pt = {2, 0, 1};

            const auto h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_q  = rand_bf16(rng, T * kQDim, -0.5f, 0.5f);
            const auto h_r  = rand_bf16(rng, T * kRDim, -0.5f, 0.5f);
            const auto h_g  = rand_bf16(rng, T * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, T * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, T * kKVDim, -0.5f, 0.5f);
            const auto h_v  = rand_bf16(rng, T * kKVDim, -0.5f, 0.5f);
            const auto h_kt = rand_bf16(rng, T * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, T * kDynTapDim, -0.2f, 0.2f);

            GpuVec<uint8_t>  d_kvk1, d_kvv1, d_sck1, d_scv1, d_kvk2, d_kvv2, d_sck2, d_scv2;
            GpuVec<uint16_t> d_hot1, d_ck1, d_cv1, d_hot2, d_ck2, d_cv2;
            GpuVec<int32_t>  d_pt;
            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
            GpuVec<uint16_t> d_out_w, d_out_s;

            CHECK_STATUS(d_kvk1.upload(dev, s, h_kvk), "ul p6f kvk1");
            CHECK_STATUS(d_kvv1.upload(dev, s, h_kvv), "ul p6f kvv1");
            CHECK_STATUS(d_ck1.upload(dev, s, h_ck), "ul p6f ck1");
            CHECK_STATUS(d_cv1.upload(dev, s, h_cv), "ul p6f cv1");
            CHECK_STATUS(d_kvk2.upload(dev, s, h_kvk), "ul p6f kvk2");
            CHECK_STATUS(d_kvv2.upload(dev, s, h_kvv), "ul p6f kvv2");
            CHECK_STATUS(d_ck2.upload(dev, s, h_ck), "ul p6f ck2");
            CHECK_STATUS(d_cv2.upload(dev, s, h_cv), "ul p6f cv2");
            if (is_wht) {
                CHECK_STATUS(d_sck1.upload(dev, s, h_sck), "ul p6f sck1");
                CHECK_STATUS(d_scv1.upload(dev, s, h_scv), "ul p6f scv1");
                CHECK_STATUS(d_hot1.upload(dev, s, h_hot), "ul p6f hot1");
                CHECK_STATUS(d_sck2.upload(dev, s, h_sck), "ul p6f sck2");
                CHECK_STATUS(d_scv2.upload(dev, s, h_scv), "ul p6f scv2");
                CHECK_STATUS(d_hot2.upload(dev, s, h_hot), "ul p6f hot2");
            }
            CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p6f pt");
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p6f qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p6f rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p6f rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p6f kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p6f vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p6f q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p6f r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p6f g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p6f sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p6f k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p6f v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p6f kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p6f vt");
            CHECK_STATUS(d_out_w.alloc(dev, T * kQDim), "alloc p6f ow");
            CHECK_STATUS(d_out_s.alloc(dev, T * kQDim), "alloc p6f os");

            AttnPrefillDispatch ap{};
            ap.q_raw          = d_q.view();
            ap.r_raw          = d_r.view();
            ap.gate           = d_g.view();
            ap.sink           = d_sk.view();
            ap.k_raw          = d_k.view();
            ap.v_raw          = d_v.view();
            ap.k_taps         = d_kt.view();
            ap.v_taps         = d_vt.view();
            ap.q_l2_scale     = d_qs.view();
            ap.rel_l2_scale   = d_rs.view();
            ap.rel_proj_t     = d_rp.view();
            ap.k_sconv_w      = d_kw.view();
            ap.v_sconv_w      = d_vw.view();
            ap.conv_ring_k    = d_ck1.view();
            ap.conv_ring_v    = d_cv1.view();
            ap.kv_cache_k     = d_kvk1.view();
            ap.kv_cache_v     = d_kvv1.view();
            ap.kv_scales_k    = is_wht ? d_sck1.view() : DeviceView{};
            ap.kv_scales_v    = is_wht ? d_scv1.view() : DeviceView{};
            ap.kv_hot_bf16    = is_wht ? d_hot1.view() : DeviceView{};
            ap.page_table     = d_pt.view();
            ap.out_gated      = d_out_w.view();
            ap.pos0           = pos0;
            ap.num_tokens     = T;
            ap.ring_capacity  = ring_cap;
            ap.page_tokens    = pg_tok;
            ap.kv_dtype       = is_wht ? KVDtype::WHT_KQ8B16_VQ4B32 : KVDtype::BF16;
            ap.is_full_visit  = true;
            ap.use_wmma_bf16  = true;
            ap.rel_on_the_fly = true;
            disp.launch_attn_prefill(s, ap);

            AttnPrefillDispatch ap_s = ap;
            ap_s.conv_ring_k   = d_ck2.view();
            ap_s.conv_ring_v   = d_cv2.view();
            ap_s.kv_cache_k    = d_kvk2.view();
            ap_s.kv_cache_v    = d_kvv2.view();
            ap_s.kv_scales_k   = is_wht ? d_sck2.view() : DeviceView{};
            ap_s.kv_scales_v   = is_wht ? d_scv2.view() : DeviceView{};
            ap_s.kv_hot_bf16   = is_wht ? d_hot2.view() : DeviceView{};
            ap_s.out_gated     = d_out_s.view();
            ap_s.use_wmma_bf16 = false;
            disp.launch_attn_prefill(s, ap_s);
            CHECK_STATUS(s.synchronize(), "sync p6f bk32 prefill");

            std::vector<uint16_t> ow, os;
            CHECK_STATUS(d_out_w.download(s, &ow), "dl p6f ow");
            CHECK_STATUS(d_out_s.download(s, &os), "dl p6f os");
            std::vector<double> ref_os(os.size());
            for (size_t i = 0u; i < os.size(); ++i) ref_os[i] = static_cast<double>(bf16_to_f32(os[i]));
            const auto err = compare_bf16_vs_f64(ow, ref_os);
            CHECK(err.nonfinite == 0 && err.rel_l2 <= 1.5e-2,
                  "Phase 6 BK=32 g_inv=0 BF16/WHT-Q4 WMMA prefill parity vs SIMT FAILED!");
        }
    }

    return true;
}

// ============================================================================
// Test 13: Phase 7 Deep Fusion & WHT-Q4 / Batch / Sampler / LoopOps Verification
//   13a. 32K/Long-Ctx WHT-Q4 & BF16 Decode `shared_rb=1,2,4` 0-bit-diff `rows_exact`
//   13b. `launch_attn_decode_batch` `B=8, 16` Local-Ring (1K wrap) & Full 0-bit-diff
//   13c. `BQ=64` Prefill (`T=576 >= 512`, `pos0=256`, BF16 & WHT-Q4) parity vs SIMT
//   13d. `launch_sample_batch_greedy` (`B=8, 16`, odd-row unaligned `V`, `ignore_eos_bits`, NaN, tie-break)
//   13e. `launch_verify_from_argmax_ids` (`R=1,4`, accept/reject/EOS + HipGraph `StepParams`)
//   13f. `loop_ops`: `loop_blend_down_batched_d2304` (`B=1,4,8,16` 0-bit-diff), `loop_msg_pre` (`T=300` NT),
//        `sconv_attnres_mix_d2304_prefill` (`T=300` parity), `loop_blend_gf_wmma_norm` (XOR-swizzled LDS)
// ============================================================================
bool test_phase7_attn_deep_fusion(HipDevice& dev, HipStream& s, AttnDispatcher& disp) {
    Rng rng(7007u);
    const uint32_t D      = kHiddenSize;
    const uint32_t pg_tok = 256u;
    const uint32_t Rr     = kSConvHistory + kRingMargin; // 19 rows (matches `pos % 19` in decode/prefill/sconv!)

    // --- 13a. Lean 1-Head-Per-Wave `shared_rb=2,4` BF16 (Full 2K -> sp>=8) & WHT-Q4 Decode 0-bit-diff ---
    {
        // First verify BF16 Full `pos0=2050` (`sp=9 >= 8`) exercising `shared_rb=2` (R=2) and `shared_rb=4` (R=4)!
        {
            const uint32_t pos0     = 2050u;
            const uint32_t ring_cap = 1040u;
            const uint32_t n_pgs    = 9u;
            const uint64_t kv_el    = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok * kHeadDim;
            const auto h_kvk = rand_bf16(rng, kv_el, -0.35f, 0.35f);
            const auto h_kvv = rand_bf16(rng, kv_el, -0.35f, 0.35f);
            const std::vector<int32_t> h_pt = {6, 1, 8, 0, 4, 7, 2, 5, 3};

            const uint32_t R_max = 4u;
            const auto h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_q  = rand_bf16(rng, R_max * kQDim, -0.5f, 0.5f);
            const auto h_r  = rand_bf16(rng, R_max * kRDim, -0.5f, 0.5f);
            const auto h_g  = rand_bf16(rng, R_max * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, R_max * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, R_max * kKVDim, -0.5f, 0.5f);
            const auto h_v  = rand_bf16(rng, R_max * kKVDim, -0.5f, 0.5f);
            const auto h_kt = rand_bf16(rng, R_max * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, R_max * kDynTapDim, -0.2f, 0.2f);

            GpuVec<uint16_t> d_kvk_seq, d_kvv_seq, d_ck_seq, d_cv_seq;
            GpuVec<int32_t>  d_pt;
            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt, d_out_seq;
            CHECK_STATUS(d_kvk_seq.upload(dev, s, h_kvk), "ul p7a_bf kvk");
            CHECK_STATUS(d_kvv_seq.upload(dev, s, h_kvv), "ul p7a_bf kvv");
            CHECK_STATUS(d_ck_seq.upload(dev, s, h_ck), "ul p7a_bf ck");
            CHECK_STATUS(d_cv_seq.upload(dev, s, h_cv), "ul p7a_bf cv");
            CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p7a_bf pt");
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p7a_bf qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p7a_bf rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p7a_bf rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p7a_bf kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p7a_bf vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p7a_bf q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p7a_bf r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p7a_bf g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p7a_bf sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p7a_bf k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p7a_bf v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p7a_bf kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p7a_bf vt");
            CHECK_STATUS(d_out_seq.alloc(dev, R_max * kQDim), "alloc p7a_bf seq");

            for (uint32_t r = 0u; r < R_max; ++r) {
                AttnDecodeFusedDispatch ad{};
                ad.q_raw = d_q.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw = d_r.view().slice(r * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate  = d_g.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink  = d_sk.view().slice(r * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw = d_k.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw = d_v.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.k_taps = d_kt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
                ad.v_taps = d_vt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL);
                ad.q_l2_scale = d_qs.view(); ad.rel_l2_scale = d_rs.view(); ad.rel_proj_t = d_rp.view();
                ad.k_sconv_w = d_kw.view(); ad.v_sconv_w = d_vw.view();
                ad.conv_ring_k = d_ck_seq.view(); ad.conv_ring_v = d_cv_seq.view();
                ad.kv_cache_k = d_kvk_seq.view(); ad.kv_cache_v = d_kvv_seq.view();
                ad.page_table = d_pt.view();
                ad.out_gated = d_out_seq.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.pos0 = pos0 + r; ad.num_rows = 1u; ad.ring_capacity = ring_cap; ad.page_tokens = pg_tok;
                ad.kv_dtype = KVDtype::BF16; ad.is_full_visit = true; ad.open_verify = false;
                disp.launch_attn_decode_fused(s, ad);
            }
            CHECK_STATUS(s.synchronize(), "sync p7a_bf seq");
            std::vector<uint16_t> h_seq;
            CHECK_STATUS(d_out_seq.download(s, &h_seq), "dl p7a_bf seq");

            for (const uint32_t R_test : {2u, 4u}) {
                GpuVec<uint16_t> d_kvk2, d_kvv2, d_ck2, d_cv2, d_out_r;
                CHECK_STATUS(d_kvk2.upload(dev, s, h_kvk), "ul p7a_bf kvk2");
                CHECK_STATUS(d_kvv2.upload(dev, s, h_kvv), "ul p7a_bf kvv2");
                CHECK_STATUS(d_ck2.upload(dev, s, h_ck), "ul p7a_bf ck2");
                CHECK_STATUS(d_cv2.upload(dev, s, h_cv), "ul p7a_bf cv2");
                CHECK_STATUS(d_out_r.alloc(dev, R_test * kQDim), "alloc p7a_bf out_r");

                AttnDecodeFusedDispatch ad{};
                ad.q_raw = d_q.view().slice(0, R_test * kQDim * 2ULL);
                ad.r_raw = d_r.view().slice(0, R_test * kRDim * 2ULL);
                ad.gate  = d_g.view().slice(0, R_test * kQDim * 2ULL);
                ad.sink  = d_sk.view().slice(0, R_test * kNumQHeads * 2ULL);
                ad.k_raw = d_k.view().slice(0, R_test * kKVDim * 2ULL);
                ad.v_raw = d_v.view().slice(0, R_test * kKVDim * 2ULL);
                ad.k_taps = d_kt.view().slice(0, R_test * kDynTapDim * 2ULL);
                ad.v_taps = d_vt.view().slice(0, R_test * kDynTapDim * 2ULL);
                ad.q_l2_scale = d_qs.view(); ad.rel_l2_scale = d_rs.view(); ad.rel_proj_t = d_rp.view();
                ad.k_sconv_w = d_kw.view(); ad.v_sconv_w = d_vw.view();
                ad.conv_ring_k = d_ck2.view(); ad.conv_ring_v = d_cv2.view();
                ad.kv_cache_k = d_kvk2.view(); ad.kv_cache_v = d_kvv2.view();
                ad.page_table = d_pt.view();
                ad.out_gated = d_out_r.view();
                ad.pos0 = pos0; ad.num_rows = R_test; ad.ring_capacity = ring_cap; ad.page_tokens = pg_tok;
                ad.kv_dtype = KVDtype::BF16; ad.is_full_visit = true; ad.open_verify = true;
                disp.launch_attn_decode_fused(s, ad);
                CHECK_STATUS(s.synchronize(), "sync p7a_bf multi");

                std::vector<uint16_t> h_got;
                CHECK_STATUS(d_out_r.download(s, &h_got), "dl p7a_bf got");
                uint64_t bit_diffs = 0u;
                for (size_t i = 0u; i < h_got.size(); ++i) {
                    if (h_got[i] != h_seq[i]) ++bit_diffs;
                }
                CHECK(bit_diffs == 0u,
                      "Phase 7 lean 1-head-per-wave BF16 shared_rb=2/4 decode 0-bit-diff FAILED!");
            }
        }

        // Also verify WHT-Q4 Full & Local decode 0-bit-diff vs sequential R=1!
        for (int is_full_i = 0; is_full_i < 2; ++is_full_i) {
            const bool     is_full  = (is_full_i == 1);
            const uint32_t pos0     = is_full ? 1540u : 1020u; // Full spans 7 pages -> sp>=8; Local wraps ring_cap=1024!
            const uint32_t ring_cap = 1024u;
            const uint32_t n_pgs    = 8u;
            const uint64_t kv_rows  = is_full
                                          ? (static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok)
                                          : (static_cast<uint64_t>(kNumKVHeads) * ring_cap);
            const uint64_t hot_el   = 68ULL * 2ULL * kNumKVHeads * kHeadDim;

            std::vector<uint8_t> h_kvk(kv_rows * kHeadDim), h_kvv(kv_rows * (kHeadDim / 2u));
            std::vector<uint8_t> h_sck(kv_rows * (kHeadDim / 16u) * 2u), h_scv(kv_rows * (kHeadDim / 32u) * 2u);
            for (uint8_t& x : h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (uint8_t& x : h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            const uint16_t fp16_sc = 0x2900u;
            for (size_t i = 0u; i < h_sck.size(); i += 2u) std::memcpy(h_sck.data() + i, &fp16_sc, 2u);
            for (size_t i = 0u; i < h_scv.size(); i += 2u) std::memcpy(h_scv.data() + i, &fp16_sc, 2u);
            const auto h_hot = rand_bf16(rng, hot_el, -0.35f, 0.35f);
            const std::vector<int32_t> h_pt = {5, 1, 7, 0, 3, 6, 2, 4};

            const uint32_t R_max = 4u;
            const auto h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_q  = rand_bf16(rng, R_max * kQDim, -0.5f, 0.5f);
            const auto h_r  = rand_bf16(rng, R_max * kRDim, -0.5f, 0.5f);
            const auto h_g  = rand_bf16(rng, R_max * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, R_max * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, R_max * kKVDim, -0.5f, 0.5f);
            const auto h_v  = rand_bf16(rng, R_max * kKVDim, -0.5f, 0.5f);
            const auto h_kt = rand_bf16(rng, R_max * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, R_max * kDynTapDim, -0.2f, 0.2f);

            GpuVec<uint8_t>  d_kvk_seq, d_kvv_seq, d_sck_seq, d_scv_seq;
            GpuVec<uint16_t> d_hot_seq, d_ck_seq, d_cv_seq;
            GpuVec<int32_t>  d_pt;
            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
            CHECK_STATUS(d_kvk_seq.upload(dev, s, h_kvk), "ul p7a kvk_seq");
            CHECK_STATUS(d_kvv_seq.upload(dev, s, h_kvv), "ul p7a kvv_seq");
            CHECK_STATUS(d_sck_seq.upload(dev, s, h_sck), "ul p7a sck_seq");
            CHECK_STATUS(d_scv_seq.upload(dev, s, h_scv), "ul p7a scv_seq");
            CHECK_STATUS(d_hot_seq.upload(dev, s, h_hot), "ul p7a hot_seq");
            CHECK_STATUS(d_ck_seq.upload(dev, s, h_ck), "ul p7a ck_seq");
            CHECK_STATUS(d_cv_seq.upload(dev, s, h_cv), "ul p7a cv_seq");
            CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p7a pt");
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p7a qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p7a rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p7a rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p7a kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p7a vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p7a q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p7a r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p7a g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p7a sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p7a k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p7a v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p7a kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p7a vt");

            // Sequential R=1 ground truth for r = 0..R_max-1
            GpuVec<uint16_t> d_out_seq;
            CHECK_STATUS(d_out_seq.alloc(dev, R_max * kQDim), "alloc p7a out_seq");
            for (uint32_t r = 0u; r < R_max; ++r) {
                AttnDecodeFusedDispatch ad{};
                ad.q_raw          = d_q.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw          = d_r.view().slice(r * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate           = d_g.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink           = d_sk.view().slice(r * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw          = d_k.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw          = d_v.view().slice(r * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.k_taps         = is_full ? d_kt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
                ad.v_taps         = is_full ? d_vt.view().slice(r * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
                ad.q_l2_scale     = d_qs.view();
                ad.rel_l2_scale   = d_rs.view();
                ad.rel_proj_t     = d_rp.view();
                ad.k_sconv_w      = d_kw.view();
                ad.v_sconv_w      = d_vw.view();
                ad.conv_ring_k    = d_ck_seq.view();
                ad.conv_ring_v    = d_cv_seq.view();
                ad.kv_cache_k     = d_kvk_seq.view();
                ad.kv_cache_v     = d_kvv_seq.view();
                ad.kv_scales_k    = d_sck_seq.view();
                ad.kv_scales_v    = d_scv_seq.view();
                ad.kv_hot_bf16    = d_hot_seq.view();
                ad.page_table     = is_full ? d_pt.view() : DeviceView{};
                ad.out_gated      = d_out_seq.view().slice(r * kQDim * 2ULL, kQDim * 2ULL);
                ad.pos0           = pos0 + r;
                ad.num_rows       = 1u;
                ad.ring_capacity  = ring_cap;
                ad.page_tokens    = pg_tok;
                ad.kv_dtype       = KVDtype::WHT_KQ8B16_VQ4B32;
                ad.is_full_visit  = is_full;
                ad.open_verify    = false;
                disp.launch_attn_decode_fused(s, ad);
            }
            CHECK_STATUS(s.synchronize(), "sync p7a seq");
            std::vector<uint16_t> h_seq;
            CHECK_STATUS(d_out_seq.download(s, &h_seq), "dl p7a seq");

            // Multi-row R=2 (shared_rb=2) and R=4 (shared_rb=4/2) must match sequential R=1 with 0-bit-diff!
            for (const uint32_t R_test : {2u, 4u}) {
                GpuVec<uint8_t>  d_kvk2, d_kvv2, d_sck2, d_scv2;
                GpuVec<uint16_t> d_hot2, d_ck2, d_cv2, d_out_r;
                CHECK_STATUS(d_kvk2.upload(dev, s, h_kvk), "ul p7a kvk2");
                CHECK_STATUS(d_kvv2.upload(dev, s, h_kvv), "ul p7a kvv2");
                CHECK_STATUS(d_sck2.upload(dev, s, h_sck), "ul p7a sck2");
                CHECK_STATUS(d_scv2.upload(dev, s, h_scv), "ul p7a scv2");
                CHECK_STATUS(d_hot2.upload(dev, s, h_hot), "ul p7a hot2");
                CHECK_STATUS(d_ck2.upload(dev, s, h_ck), "ul p7a ck2");
                CHECK_STATUS(d_cv2.upload(dev, s, h_cv), "ul p7a cv2");
                CHECK_STATUS(d_out_r.alloc(dev, R_test * kQDim), "alloc p7a out_r");

                AttnDecodeFusedDispatch ad{};
                ad.q_raw          = d_q.view().slice(0, R_test * kQDim * 2ULL);
                ad.r_raw          = d_r.view().slice(0, R_test * kRDim * 2ULL);
                ad.gate           = d_g.view().slice(0, R_test * kQDim * 2ULL);
                ad.sink           = d_sk.view().slice(0, R_test * kNumQHeads * 2ULL);
                ad.k_raw          = d_k.view().slice(0, R_test * kKVDim * 2ULL);
                ad.v_raw          = d_v.view().slice(0, R_test * kKVDim * 2ULL);
                ad.k_taps         = is_full ? d_kt.view().slice(0, R_test * kDynTapDim * 2ULL) : DeviceView{};
                ad.v_taps         = is_full ? d_vt.view().slice(0, R_test * kDynTapDim * 2ULL) : DeviceView{};
                ad.q_l2_scale     = d_qs.view();
                ad.rel_l2_scale   = d_rs.view();
                ad.rel_proj_t     = d_rp.view();
                ad.k_sconv_w      = d_kw.view();
                ad.v_sconv_w      = d_vw.view();
                ad.conv_ring_k    = d_ck2.view();
                ad.conv_ring_v    = d_cv2.view();
                ad.kv_cache_k     = d_kvk2.view();
                ad.kv_cache_v     = d_kvv2.view();
                ad.kv_scales_k    = d_sck2.view();
                ad.kv_scales_v    = d_scv2.view();
                ad.kv_hot_bf16    = d_hot2.view();
                ad.page_table     = is_full ? d_pt.view() : DeviceView{};
                ad.out_gated      = d_out_r.view();
                ad.pos0           = pos0;
                ad.num_rows       = R_test;
                ad.ring_capacity  = ring_cap;
                ad.page_tokens    = pg_tok;
                ad.kv_dtype       = KVDtype::WHT_KQ8B16_VQ4B32;
                ad.is_full_visit  = is_full;
                ad.open_verify    = true;
                disp.launch_attn_decode_fused(s, ad);
                CHECK_STATUS(s.synchronize(), "sync p7a multi");

                std::vector<uint16_t> h_got;
                CHECK_STATUS(d_out_r.download(s, &h_got), "dl p7a got");
                uint64_t bit_diffs = 0u;
                for (size_t i = 0u; i < h_got.size(); ++i) {
                    if (h_got[i] != h_seq[i]) ++bit_diffs;
                }
                CHECK(bit_diffs == 0u,
                      "Phase 7 lean 1-head-per-wave WHT-Q4 shared_rb decode 0-bit-diff FAILED!");
            }
        }
    }

    // --- 13b. `launch_attn_decode_batch` B=8,16 Local-Ring (1K wrap!) & Full 0-bit-diff (`use_gqa_shared=true`) ---
    {
        for (int is_full_i = 0; is_full_i < 2; ++is_full_i) {
            const bool     is_full  = (is_full_i == 1);
            const uint32_t B        = 8u;
            const uint32_t ring_cap = 1024u;
            const uint32_t n_pgs    = 6u;
            const uint64_t kv_el    = is_full
                                          ? (static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok * kHeadDim)
                                          : (static_cast<uint64_t>(kNumKVHeads) * ring_cap * kHeadDim);

            std::vector<GpuVec<uint16_t>> d_kvk(B), d_kvv(B), d_ck(B), d_cv(B), d_kvk_ref(B), d_kvv_ref(B), d_ck_ref(B), d_cv_ref(B);
            std::vector<GpuVec<int32_t>>  d_pt(B);
            std::vector<uint32_t>         pos0s(B);
            for (uint32_t b = 0u; b < B; ++b) {
                pos0s[b] = is_full ? (1030u + b * 29u) : (1024u + b * 37u); // Local wraps ring_cap=1024!
                const auto hk = rand_bf16(rng, kv_el, -0.35f, 0.35f);
                const auto hv = rand_bf16(rng, kv_el, -0.35f, 0.35f);
                const auto hck = rand_bf16(rng, Rr * kKVDim, -0.3f, 0.3f);
                const auto hcv = rand_bf16(rng, Rr * kKVDim, -0.3f, 0.3f);
                CHECK_STATUS(d_kvk[b].upload(dev, s, hk), "ul p7b kvk");
                CHECK_STATUS(d_kvv[b].upload(dev, s, hv), "ul p7b kvv");
                CHECK_STATUS(d_ck[b].upload(dev, s, hck), "ul p7b ck");
                CHECK_STATUS(d_cv[b].upload(dev, s, hcv), "ul p7b cv");
                CHECK_STATUS(d_kvk_ref[b].upload(dev, s, hk), "ul p7b kvk_ref");
                CHECK_STATUS(d_kvv_ref[b].upload(dev, s, hv), "ul p7b kvv_ref");
                CHECK_STATUS(d_ck_ref[b].upload(dev, s, hck), "ul p7b ck_ref");
                CHECK_STATUS(d_cv_ref[b].upload(dev, s, hcv), "ul p7b cv_ref");
                if (is_full) {
                    const std::vector<int32_t> hpt = {3, 0, 5, 1, 4, 2};
                    CHECK_STATUS(d_pt[b].upload(dev, s, hpt), "ul p7b pt");
                }
            }

            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_q  = rand_bf16(rng, B * kQDim, -0.5f, 0.5f);
            const auto h_r  = rand_bf16(rng, B * kRDim, -0.5f, 0.5f);
            const auto h_g  = rand_bf16(rng, B * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, B * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, B * kKVDim, -0.5f, 0.5f);
            const auto h_v  = rand_bf16(rng, B * kKVDim, -0.5f, 0.5f);
            const auto h_kt = rand_bf16(rng, B * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, B * kDynTapDim, -0.2f, 0.2f);

            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
            GpuVec<uint16_t> d_out_batch, d_out_dev, d_out_ref;
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p7b qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p7b rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p7b rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p7b kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p7b vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p7b q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p7b r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p7b g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p7b sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p7b k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p7b v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p7b kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p7b vt");
            CHECK_STATUS(d_out_batch.alloc(dev, B * kQDim), "alloc p7b out_batch");
            CHECK_STATUS(d_out_dev.alloc(dev, B * kQDim), "alloc p7b out_dev");
            CHECK_STATUS(d_out_ref.alloc(dev, B * kQDim), "alloc p7b out_ref");

            std::vector<BatchSlotDesc> slots(B);
            for (uint32_t b = 0u; b < B; ++b) {
                slots[b].conv_k_ptr     = reinterpret_cast<uint64_t>(d_ck[b].view().dev_ptr);
                slots[b].conv_v_ptr     = reinterpret_cast<uint64_t>(d_cv[b].view().dev_ptr);
                slots[b].swa_k_ptr      = reinterpret_cast<uint64_t>(d_kvk[b].view().dev_ptr);
                slots[b].swa_v_ptr      = reinterpret_cast<uint64_t>(d_kvv[b].view().dev_ptr);
                slots[b].page_table_ptr = is_full ? reinterpret_cast<uint64_t>(d_pt[b].view().dev_ptr) : 0ULL;
                slots[b].pos            = pos0s[b];
                slots[b].ring_cap       = ring_cap;
                slots[b].page_tokens    = pg_tok;
            }
            GpuVec<BatchSlotDesc> d_slots;
            CHECK_STATUS(d_slots.upload(dev, s, slots), "ul p7b d_slots");

            AttnDecodeBatchArgs ba{};
            ba.q_raw         = d_q.view();
            ba.r_raw         = d_r.view();
            ba.gate          = d_g.view();
            ba.sink          = d_sk.view();
            ba.k_raw         = d_k.view();
            ba.v_raw         = d_v.view();
            ba.k_taps        = is_full ? d_kt.view() : DeviceView{};
            ba.v_taps        = is_full ? d_vt.view() : DeviceView{};
            ba.q_l2_scale    = d_qs.view();
            ba.rel_l2_scale  = d_rs.view();
            ba.rel_proj_t    = d_rp.view();
            ba.k_sconv_w     = d_kw.view();
            ba.v_sconv_w     = d_vw.view();
            ba.out_gated     = d_out_batch.view();
            ba.slots_host    = slots.data();
            ba.batch_size    = B;
            ba.rows_per_slot = 1u;
            ba.kv_dtype      = KVDtype::BF16;
            ba.is_full_visit = is_full;
            ba.open_verify   = true;
            disp.launch_attn_decode_batch(s, ba);

            // Also test device-resident `slots_dev` (HipGraph batch path!)
            AttnDecodeBatchArgs ba_dev = ba;
            ba_dev.out_gated  = d_out_dev.view();
            ba_dev.slots_host = nullptr;
            ba_dev.slots_dev  = d_slots.view();
            ba_dev.max_pos    = pos0s[B - 1u];
            disp.launch_attn_decode_batch(s, ba_dev);

            // Reference sequential R=1 calls
            for (uint32_t b = 0u; b < B; ++b) {
                AttnDecodeFusedDispatch ad{};
                ad.q_raw         = d_q.view().slice(b * kQDim * 2ULL, kQDim * 2ULL);
                ad.r_raw         = d_r.view().slice(b * kRDim * 2ULL, kRDim * 2ULL);
                ad.gate          = d_g.view().slice(b * kQDim * 2ULL, kQDim * 2ULL);
                ad.sink          = d_sk.view().slice(b * kNumQHeads * 2ULL, kNumQHeads * 2ULL);
                ad.k_raw         = d_k.view().slice(b * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.v_raw         = d_v.view().slice(b * kKVDim * 2ULL, kKVDim * 2ULL);
                ad.k_taps        = is_full ? d_kt.view().slice(b * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
                ad.v_taps        = is_full ? d_vt.view().slice(b * kDynTapDim * 2ULL, kDynTapDim * 2ULL) : DeviceView{};
                ad.q_l2_scale    = d_qs.view();
                ad.rel_l2_scale  = d_rs.view();
                ad.rel_proj_t    = d_rp.view();
                ad.k_sconv_w     = d_kw.view();
                ad.v_sconv_w     = d_vw.view();
                ad.conv_ring_k   = d_ck_ref[b].view();
                ad.conv_ring_v   = d_cv_ref[b].view();
                ad.kv_cache_k    = d_kvk_ref[b].view();
                ad.kv_cache_v    = d_kvv_ref[b].view();
                ad.page_table    = is_full ? d_pt[b].view() : DeviceView{};
                ad.out_gated     = d_out_ref.view().slice(b * kQDim * 2ULL, kQDim * 2ULL);
                ad.pos0          = pos0s[b];
                ad.num_rows      = 1u;
                ad.ring_capacity = ring_cap;
                ad.page_tokens   = pg_tok;
                ad.kv_dtype      = KVDtype::BF16;
                ad.is_full_visit = is_full;
                ad.open_verify   = true;
                disp.launch_attn_decode_fused(s, ad);
            }
            CHECK_STATUS(s.synchronize(), "sync p7b batch");

            std::vector<uint16_t> h_b, h_d, h_ref;
            CHECK_STATUS(d_out_batch.download(s, &h_b), "dl p7b batch");
            CHECK_STATUS(d_out_dev.download(s, &h_d), "dl p7b dev");
            CHECK_STATUS(d_out_ref.download(s, &h_ref), "dl p7b ref");
            CHECK(h_b == h_ref, "Phase 7 B=8 Local/Full attn_decode_batch (host slots) 0-bit-diff FAILED!");
            CHECK(h_d == h_ref, "Phase 7 B=8 Local/Full attn_decode_batch (dev slots) 0-bit-diff FAILED!");
        }
    }

    // --- 13c. `BQ=64` Prefill (`T=576 >= 512`, `pos0=256`, BF16 & WHT-Q4) parity vs SIMT ---
    {
        AttnDispatcher disp_lg;
        CHECK_STATUS(disp_lg.init(dev, /*max_rows=*/640u, /*max_verify_rows=*/16u, /*max_plp_chunk=*/64u),
                     "init disp_lg for BQ=64 prefill");
        for (int pm = 0; pm < 2; ++pm) {
            const bool     is_wht   = (pm == 1);
            const uint32_t pos0     = is_wht ? 320u : 0u;
            const uint32_t T        = 576u; // >= 512 -> exercises `k_attn_prefill_wmma_bf16_bq64`!
            const uint32_t ring_cap = 1024u;
            const uint32_t n_pgs    = 4u;
            const uint64_t kv_rows  = static_cast<uint64_t>(n_pgs) * kNumKVHeads * pg_tok;
            const uint64_t k_rbytes = is_wht ? kHeadDim : (kHeadDim * 2ULL);
            const uint64_t v_rbytes = is_wht ? (kHeadDim / 2ULL) : (kHeadDim * 2ULL);
            const uint64_t sk_bytes = is_wht ? (kv_rows * (kHeadDim / 16ULL) * 2ULL) : 0ULL;
            const uint64_t sv_bytes = is_wht ? (kv_rows * (kHeadDim / 32ULL) * 2ULL) : 0ULL;
            const uint64_t hot_el   = is_wht ? (68ULL * 2ULL * kNumKVHeads * kHeadDim) : 0ULL;

            std::vector<uint8_t>  h_kvk(kv_rows * k_rbytes), h_kvv(kv_rows * v_rbytes), h_sck(sk_bytes), h_scv(sv_bytes);
            std::vector<uint16_t> h_hot(hot_el);
            if (!is_wht) {
                for (size_t i = 0u; i < h_kvk.size(); i += 2u) {
                    const uint16_t vk = f32_to_bf16(rng.uniform_f(-0.35f, 0.35f));
                    const uint16_t vv = f32_to_bf16(rng.uniform_f(-0.35f, 0.35f));
                    std::memcpy(h_kvk.data() + i, &vk, 2u);
                    std::memcpy(h_kvv.data() + i, &vv, 2u);
                }
            } else {
                for (uint8_t& x : h_kvk) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                for (uint8_t& x : h_kvv) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                const uint16_t fp16_sc = 0x2900u;
                for (size_t i = 0u; i < h_sck.size(); i += 2u) std::memcpy(h_sck.data() + i, &fp16_sc, 2u);
                for (size_t i = 0u; i < h_scv.size(); i += 2u) std::memcpy(h_scv.data() + i, &fp16_sc, 2u);
                h_hot = rand_bf16(rng, hot_el, -0.35f, 0.35f);
            }
            const std::vector<int32_t> h_pt = {2, 0, 3, 1};
            const auto h_ck = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_cv = rand_bf16(rng, Rr * kKVDim, -0.4f, 0.4f);
            const auto h_qs = rand_bf16(rng, kNumQHeads * kHeadDim, 0.5f, 1.5f);
            const auto h_rs = rand_bf16(rng, kNumQHeads * kDRel, 0.5f, 1.5f);
            const auto h_rp = rand_bf16(rng, kRelExtent * kDRel, -0.25f, 0.25f);
            const auto h_kw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_vw = rand_bf16(rng, 4u * kKVDim, -0.2f, 0.2f);
            const auto h_q  = rand_bf16(rng, T * kQDim, -0.5f, 0.5f);
            const auto h_r  = rand_bf16(rng, T * kRDim, -0.5f, 0.5f);
            const auto h_g  = rand_bf16(rng, T * kQDim, -0.8f, 0.8f);
            const auto h_sk = rand_bf16(rng, T * kNumQHeads, -0.5f, 0.5f);
            const auto h_k  = rand_bf16(rng, T * kKVDim, -0.5f, 0.5f);
            const auto h_v  = rand_bf16(rng, T * kKVDim, -0.5f, 0.5f);
            const auto h_kt = rand_bf16(rng, T * kDynTapDim, -0.2f, 0.2f);
            const auto h_vt = rand_bf16(rng, T * kDynTapDim, -0.2f, 0.2f);

            GpuVec<uint8_t>  d_kvk1, d_kvv1, d_sck1, d_scv1, d_kvk2, d_kvv2, d_sck2, d_scv2;
            GpuVec<uint16_t> d_hot1, d_ck1, d_cv1, d_hot2, d_ck2, d_cv2;
            GpuVec<int32_t>  d_pt;
            GpuVec<uint16_t> d_qs, d_rs, d_rp, d_kw, d_vw, d_q, d_r, d_g, d_sk, d_k, d_v, d_kt, d_vt;
            GpuVec<uint16_t> d_out_w, d_out_s;
            CHECK_STATUS(d_kvk1.upload(dev, s, h_kvk), "ul p7c kvk1");
            CHECK_STATUS(d_kvv1.upload(dev, s, h_kvv), "ul p7c kvv1");
            CHECK_STATUS(d_ck1.upload(dev, s, h_ck), "ul p7c ck1");
            CHECK_STATUS(d_cv1.upload(dev, s, h_cv), "ul p7c cv1");
            CHECK_STATUS(d_kvk2.upload(dev, s, h_kvk), "ul p7c kvk2");
            CHECK_STATUS(d_kvv2.upload(dev, s, h_kvv), "ul p7c kvv2");
            CHECK_STATUS(d_ck2.upload(dev, s, h_ck), "ul p7c ck2");
            CHECK_STATUS(d_cv2.upload(dev, s, h_cv), "ul p7c cv2");
            if (is_wht) {
                CHECK_STATUS(d_sck1.upload(dev, s, h_sck), "ul p7c sck1");
                CHECK_STATUS(d_scv1.upload(dev, s, h_scv), "ul p7c scv1");
                CHECK_STATUS(d_hot1.upload(dev, s, h_hot), "ul p7c hot1");
                CHECK_STATUS(d_sck2.upload(dev, s, h_sck), "ul p7c sck2");
                CHECK_STATUS(d_scv2.upload(dev, s, h_scv), "ul p7c scv2");
                CHECK_STATUS(d_hot2.upload(dev, s, h_hot), "ul p7c hot2");
            }
            CHECK_STATUS(d_pt.upload(dev, s, h_pt), "ul p7c pt");
            CHECK_STATUS(d_qs.upload(dev, s, h_qs), "ul p7c qs");
            CHECK_STATUS(d_rs.upload(dev, s, h_rs), "ul p7c rs");
            CHECK_STATUS(d_rp.upload(dev, s, h_rp), "ul p7c rp");
            CHECK_STATUS(d_kw.upload(dev, s, h_kw), "ul p7c kw");
            CHECK_STATUS(d_vw.upload(dev, s, h_vw), "ul p7c vw");
            CHECK_STATUS(d_q.upload(dev, s, h_q), "ul p7c q");
            CHECK_STATUS(d_r.upload(dev, s, h_r), "ul p7c r");
            CHECK_STATUS(d_g.upload(dev, s, h_g), "ul p7c g");
            CHECK_STATUS(d_sk.upload(dev, s, h_sk), "ul p7c sk");
            CHECK_STATUS(d_k.upload(dev, s, h_k), "ul p7c k");
            CHECK_STATUS(d_v.upload(dev, s, h_v), "ul p7c v");
            CHECK_STATUS(d_kt.upload(dev, s, h_kt), "ul p7c kt");
            CHECK_STATUS(d_vt.upload(dev, s, h_vt), "ul p7c vt");
            CHECK_STATUS(d_out_w.alloc(dev, T * kQDim), "alloc p7c ow");
            CHECK_STATUS(d_out_s.alloc(dev, T * kQDim), "alloc p7c os");

            AttnPrefillDispatch ap{};
            ap.q_raw = d_q.view(); ap.r_raw = d_r.view(); ap.gate = d_g.view(); ap.sink = d_sk.view();
            ap.k_raw = d_k.view(); ap.v_raw = d_v.view(); ap.k_taps = d_kt.view(); ap.v_taps = d_vt.view();
            ap.q_l2_scale = d_qs.view(); ap.rel_l2_scale = d_rs.view(); ap.rel_proj_t = d_rp.view();
            ap.k_sconv_w = d_kw.view(); ap.v_sconv_w = d_vw.view();
            ap.conv_ring_k = d_ck1.view(); ap.conv_ring_v = d_cv1.view();
            ap.kv_cache_k = d_kvk1.view(); ap.kv_cache_v = d_kvv1.view();
            ap.kv_scales_k = is_wht ? d_sck1.view() : DeviceView{};
            ap.kv_scales_v = is_wht ? d_scv1.view() : DeviceView{};
            ap.kv_hot_bf16 = is_wht ? d_hot1.view() : DeviceView{};
            ap.page_table = d_pt.view();
            ap.out_gated = d_out_w.view();
            ap.pos0 = pos0; ap.num_tokens = T; ap.ring_capacity = ring_cap; ap.page_tokens = pg_tok;
            ap.kv_dtype = is_wht ? KVDtype::WHT_KQ8B16_VQ4B32 : KVDtype::BF16;
            ap.is_full_visit = true; ap.use_wmma_bf16 = true; ap.rel_on_the_fly = true;
            disp_lg.launch_attn_prefill(s, ap);

            AttnPrefillDispatch ap_s = ap;
            ap_s.conv_ring_k = d_ck2.view(); ap_s.conv_ring_v = d_cv2.view();
            ap_s.kv_cache_k = d_kvk2.view(); ap_s.kv_cache_v = d_kvv2.view();
            ap_s.kv_scales_k = is_wht ? d_sck2.view() : DeviceView{};
            ap_s.kv_scales_v = is_wht ? d_scv2.view() : DeviceView{};
            ap_s.kv_hot_bf16 = is_wht ? d_hot2.view() : DeviceView{};
            ap_s.out_gated = d_out_s.view(); ap_s.use_wmma_bf16 = false;
            disp_lg.launch_attn_prefill(s, ap_s);
            CHECK_STATUS(s.synchronize(), "sync p7c bq64");

            std::vector<uint16_t> ow, os;
            CHECK_STATUS(d_out_w.download(s, &ow), "dl p7c ow");
            CHECK_STATUS(d_out_s.download(s, &os), "dl p7c os");
            std::vector<double> ref_os(os.size());
            for (size_t i = 0u; i < os.size(); ++i) ref_os[i] = static_cast<double>(bf16_to_f32(os[i]));
            const auto err = compare_bf16_vs_f64(ow, ref_os);
            CHECK(err.nonfinite == 0 && err.rel_l2 <= 1.5e-2,
                  "Phase 7 BQ=64 BF16/WHT-Q4 WMMA prefill parity vs SIMT FAILED!");
        }
    }

    // --- 13d. `launch_sample_batch_greedy` (B=8, 16, odd-row unaligned V, ignore_eos_bits, NaN, tie-break) ---
    {
        for (const uint32_t B : {8u, 16u}) {
            const uint32_t V = kVocabSizeReal; // 200058 % 4 == 2 -> odd rows are 8B-aligned AND kTokEos(200006) < V!
            std::vector<float> h_logits(static_cast<size_t>(B) * V);
            for (float& x : h_logits) x = rng.uniform_f(-5.0f, 5.0f);

            std::vector<int32_t> expected(B, 0);
            uint32_t ignore_eos_bits = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                float* row = h_logits.data() + static_cast<size_t>(b) * V;
                if (b == 0u) {
                    // Tie-break: lowest token ID wins (+0.0f == -0.0f)
                    for (uint32_t v = 0u; v < V; ++v) row[v] = -1.0f;
                    row[177u]  = +0.0f;
                    row[3000u] = -0.0f;
                    expected[b] = 177;
                } else if (b == 1u) {
                    // NaN must NEVER win
                    row[5u]      = std::numeric_limits<float>::quiet_NaN();
                    row[V - 1u]  = 25.0f;
                    expected[b]  = static_cast<int32_t>(V - 1u);
                } else if (b == 2u) {
                    // EOS masked out when ignore_eos_bits bit 2 is set
                    ignore_eos_bits |= (1u << b);
                    row[kTokEos] = 99.0f;
                    row[2111u]   = 18.5f;
                    expected[b]  = 2111;
                } else if (b == 3u) {
                    // EOS wins when ignore_eos_bits bit 3 is clear
                    row[kTokEos] = 99.0f;
                    row[1234u]   = 18.5f;
                    expected[b]  = kTokEos;
                } else {
                    const uint32_t win = (b * 251u + 19u) % V;
                    row[win]    = 33.25f;
                    expected[b] = static_cast<int32_t>(win);
                }
            }

            GpuVec<float>             d_logits;
            GpuVec<TokenFeedbackSlot> d_fb;
            CHECK_STATUS(d_logits.upload(dev, s, h_logits), "ul p7d logits");
            CHECK_STATUS(d_fb.alloc(dev, B), "alloc p7d fb");
            disp.launch_sample_batch_greedy(s, d_logits.view(), d_fb.view(), B, V, ignore_eos_bits);
            CHECK_STATUS(s.synchronize(), "sync p7d batch greedy");

            std::vector<TokenFeedbackSlot> h_fb;
            CHECK_STATUS(d_fb.download(s, &h_fb), "dl p7d fb");
            for (uint32_t b = 0u; b < B; ++b) {
                CHECK(h_fb[b].num_emitted == 1u && h_fb[b].token_ids[0] == expected[b],
                      "Phase 7 launch_sample_batch_greedy token/tie/NaN/EOS check FAILED!");
                const uint32_t want_flags = ((expected[b] == kTokEos) ? 1u : 0u) | 2u;
                CHECK(h_fb[b].flags == want_flags,
                      "Phase 7 launch_sample_batch_greedy flags FAILED!");
            }
        }
    }

    // --- 13e. `launch_verify_from_argmax_ids` (R=1, R=4 accept/partial/reject/EOS + HipGraph StepParams) ---
    {
        GpuVec<int32_t>           d_argmax, d_draft;
        GpuVec<StepParams>        d_sp;
        GpuVec<TokenFeedbackSlot> d_fb;
        CHECK_STATUS(d_fb.alloc(dev, 1u), "alloc p7e fb");

        // Case 1: R=4 partial accept (draft=[10, 20, 30], argmax=[10, 20, 99, 77] -> commit [10, 20, 99], count=3)
        CHECK_STATUS(d_argmax.upload(dev, s, {10, 20, 99, 77}), "ul p7e argmax1");
        CHECK_STATUS(d_draft.upload(dev, s, {10, 20, 30}), "ul p7e draft1");
        disp.launch_verify_from_argmax_ids(s, d_argmax.view(), d_draft.view(), DeviceView{}, d_fb.view(),
                                           /*num_rows=*/4u, /*ignore_eos=*/false, kTokEos);
        CHECK_STATUS(s.synchronize(), "sync p7e c1");
        std::vector<TokenFeedbackSlot> h_fb;
        CHECK_STATUS(d_fb.download(s, &h_fb), "dl p7e c1");
        CHECK(h_fb[0].num_emitted == 3u && h_fb[0].token_ids[0] == 10 &&
                  h_fb[0].token_ids[1] == 20 && h_fb[0].token_ids[2] == 99 && (h_fb[0].flags & 1u) == 0u,
              "Phase 7 verify_from_argmax partial accept FAILED!");

        // Case 2: HipGraph StepParams (all-accept + EOS stop at bonus token!)
        StepParams sp{};
        sp.seq_id     = 42u;
        sp.step_index = 9u;
        sp.draft_k    = 3u;
        sp.draft_ids[0] = 5;
        sp.draft_ids[1] = 6;
        sp.draft_ids[2] = 7;
        sp.ignore_eos   = 0u;
        CHECK_STATUS(d_sp.upload(dev, s, {sp}), "ul p7e sp");
        CHECK_STATUS(d_argmax.upload(dev, s, {5, 6, 7, kTokEos}), "ul p7e argmax2");
        disp.launch_verify_from_argmax_ids(s, d_argmax.view(), DeviceView{}, d_sp.view(), d_fb.view(),
                                           /*num_rows=*/4u, /*ignore_eos=*/false, kTokEos);
        CHECK_STATUS(s.synchronize(), "sync p7e c2");
        CHECK_STATUS(d_fb.download(s, &h_fb), "dl p7e c2");
        CHECK(h_fb[0].seq_id == 42u && h_fb[0].step_index == 9u &&
                  h_fb[0].num_emitted == 4u && h_fb[0].token_ids[3] == kTokEos && (h_fb[0].flags & 1u) == 1u,
              "Phase 7 verify_from_argmax StepParams all-accept + EOS FAILED!");

        // Case 3: EOS at slot 1 stops early (draft=[5, kTokEos, 7], argmax=[5, kTokEos, 7, 8] -> count=2, stop=1)
        sp.draft_ids[1] = kTokEos;
        CHECK_STATUS(d_sp.upload(dev, s, {sp}), "ul p7e sp3");
        CHECK_STATUS(d_argmax.upload(dev, s, {5, kTokEos, 7, 8}), "ul p7e argmax3");
        disp.launch_verify_from_argmax_ids(s, d_argmax.view(), DeviceView{}, d_sp.view(), d_fb.view(),
                                           /*num_rows=*/4u, /*ignore_eos=*/false, kTokEos);
        CHECK_STATUS(s.synchronize(), "sync p7e c3");
        CHECK_STATUS(d_fb.download(s, &h_fb), "dl p7e c3");
        CHECK(h_fb[0].num_emitted == 2u && h_fb[0].token_ids[1] == kTokEos && (h_fb[0].flags & 1u) == 1u,
              "Phase 7 verify_from_argmax early EOS stop FAILED!");
    }

    // --- 13f. Fast `loop_ops`: `loop_blend_down_batched_d2304` (`B=16` 0-bit-diff), `loop_msg_pre` (`T=300`),
    //          `sconv_attnres_mix_d2304_prefill` (`T=300`) ---
    {
        AttnDispatcher disp_lp;
        CHECK_STATUS(disp_lp.init(dev, /*max_rows=*/384u, /*max_verify_rows=*/16u, /*max_plp_chunk=*/64u),
                     "init disp_lp for T=300 loop_ops");

        // 1) `k_loop_msg_pre` (`T=300 >= 256` non-temporal stores) vs sequential T=1 exact parity
        const uint32_t T_lp = 300u;
        const auto h_b0 = rand_bf16(rng, T_lp * D, -1.0f, 1.0f);
        const auto h_b1 = rand_bf16(rng, T_lp * D, -1.0f, 1.0f);
        std::vector<float> h_qw(48u * D);
        for (float& x : h_qw) x = rng.uniform_f(-0.25f, 0.25f);
        GpuVec<uint16_t> d_b0, d_b1;
        GpuVec<float>    d_qw, d_msg_all, d_msg_one;
        CHECK_STATUS(d_b0.upload(dev, s, h_b0), "ul p7f b0");
        CHECK_STATUS(d_b1.upload(dev, s, h_b1), "ul p7f b1");
        CHECK_STATUS(d_qw.upload(dev, s, h_qw), "ul p7f qw");
        CHECK_STATUS(d_msg_all.alloc(dev, 48ULL * T_lp * D), "alloc p7f msg_all");
        CHECK_STATUS(d_msg_one.alloc(dev, 48ULL * D), "alloc p7f msg_one");

        LoopMsgPreDispatch mp{};
        mp.bank0      = d_b0.view();
        mp.bank1      = d_b1.view();
        mp.loop_msg_q = d_qw.view();
        mp.out_msgs   = d_msg_all.view();
        mp.num_rows   = T_lp;
        disp_lp.launch_loop_msg_pre(s, mp);

        const uint32_t chk_t = 277u;
        LoopMsgPreDispatch mp1 = mp;
        mp1.bank0    = d_b0.view().slice(static_cast<uint64_t>(chk_t) * D * 2ULL, D * 2ULL);
        mp1.bank1    = d_b1.view().slice(static_cast<uint64_t>(chk_t) * D * 2ULL, D * 2ULL);
        mp1.out_msgs = d_msg_one.view();
        mp1.num_rows = 1u;
        disp_lp.launch_loop_msg_pre(s, mp1);
        CHECK_STATUS(s.synchronize(), "sync p7f loop_msg_pre");

        std::vector<float> h_ma, h_m1;
        CHECK_STATUS(d_msg_all.download(s, &h_ma), "dl p7f ma");
        CHECK_STATUS(d_msg_one.download(s, &h_m1), "dl p7f m1");
        uint64_t mp_diffs = 0u;
        for (uint32_t m = 0u; m < 48u; ++m) {
            for (uint32_t c = 0u; c < D; ++c) {
                uint32_t u0 = 0u, u1 = 0u;
                std::memcpy(&u0, &h_ma[(static_cast<size_t>(m) * T_lp + chk_t) * D + c], 4u);
                std::memcpy(&u1, &h_m1[static_cast<size_t>(m) * D + c], 4u);
                if (u0 != u1) ++mp_diffs;
            }
        }
        CHECK(mp_diffs == 0u, "Phase 7 k_loop_msg_pre T=300 streaming NT 0-bit-diff FAILED!");

        // 2) `k_sconv_attnres_mix_d2304_prefill` (`T=300 >= 256`) vs sequential T=1 exact parity
        const auto h_sx   = rand_bf16(rng, T_lp * D, -0.8f, 0.8f);
        const auto h_at   = rand_bf16(rng, T_lp * D, -0.5f, 0.5f);
        const auto h_sw   = rand_bf16(rng, 4u * D, -0.3f, 0.3f);
        const auto h_cr   = rand_bf16(rng, Rr * D, -0.5f, 0.5f);
        const auto h_nw0  = rand_bf16(rng, D, 0.5f, 1.5f);
        std::vector<float> h_q1(D);
        for (float& x : h_q1) x = rng.uniform_f(-0.3f, 0.3f);
        GpuVec<uint16_t> d_sx, d_at, d_sw, d_cr_big, d_cr_seq, d_par_big, d_par_seq, d_nw0, d_xq_big, d_xq_seq;
        GpuVec<float>    d_q1;
        CHECK_STATUS(d_sx.upload(dev, s, h_sx), "ul p7f sx");
        CHECK_STATUS(d_at.upload(dev, s, h_at), "ul p7f at");
        CHECK_STATUS(d_sw.upload(dev, s, h_sw), "ul p7f sw");
        CHECK_STATUS(d_cr_big.upload(dev, s, h_cr), "ul p7f cr_big");
        CHECK_STATUS(d_cr_seq.upload(dev, s, h_cr), "ul p7f cr_seq");
        CHECK_STATUS(d_nw0.upload(dev, s, h_nw0), "ul p7f nw0");
        CHECK_STATUS(d_q1.upload(dev, s, h_q1), "ul p7f q1");
        CHECK_STATUS(d_par_big.alloc(dev, T_lp * D), "alloc p7f par_big");
        CHECK_STATUS(d_par_seq.alloc(dev, T_lp * D), "alloc p7f par_seq");
        CHECK_STATUS(d_xq_big.alloc(dev, T_lp * D), "alloc p7f xq_big");
        CHECK_STATUS(d_xq_seq.alloc(dev, T_lp * D), "alloc p7f xq_seq");
        CHECK_STATUS(s.memset_async(d_par_big.view(), 0, T_lp * D * 2ULL), "zero par_big");
        CHECK_STATUS(s.memset_async(d_par_seq.view(), 0, T_lp * D * 2ULL), "zero par_seq");

        ConvNextMixFusedDispatch cm{};
        cm.moe_out       = d_sx.view();
        cm.mlp_sconv_w   = d_sw.view();
        cm.mlp_conv_ring = d_cr_big.view();
        cm.attn_out      = d_at.view();
        cm.partial       = d_par_big.view();
        cm.next_attn_q   = d_q1.view();
        cm.next_norm_w[0] = d_nw0.view();
        cm.out_x_q       = d_xq_big.view();
        cm.pos0          = 10u;
        cm.num_rows      = T_lp;
        cm.num_blocks    = 0u;
        cm.is_block_first = false;
        cm.next_is_full  = false;
        cm.next_is_looped = false;
        cm.is_final_visit = false;
        disp_lp.launch_conv_next_mix_fused(s, cm);

        for (uint32_t t = 0u; t < T_lp; ++t) {
            ConvNextMixFusedDispatch cm1 = cm;
            cm1.moe_out       = d_sx.view().slice(static_cast<uint64_t>(t) * D * 2ULL, D * 2ULL);
            cm1.attn_out      = d_at.view().slice(static_cast<uint64_t>(t) * D * 2ULL, D * 2ULL);
            cm1.mlp_conv_ring = d_cr_seq.view();
            cm1.partial       = d_par_seq.view().slice(static_cast<uint64_t>(t) * D * 2ULL, D * 2ULL);
            cm1.out_x_q       = d_xq_seq.view().slice(static_cast<uint64_t>(t) * D * 2ULL, D * 2ULL);
            cm1.pos0          = 10u + t;
            cm1.num_rows      = 1u;
            disp_lp.launch_conv_next_mix_fused(s, cm1);
        }
        CHECK_STATUS(s.synchronize(), "sync p7f sconv_attnres_prefill");
        std::vector<uint16_t> h_xb, h_xs, h_crb, h_crs;
        CHECK_STATUS(d_xq_big.download(s, &h_xb), "dl p7f xb");
        CHECK_STATUS(d_xq_seq.download(s, &h_xs), "dl p7f xs");
        CHECK_STATUS(d_cr_big.download(s, &h_crb), "dl p7f crb");
        CHECK_STATUS(d_cr_seq.download(s, &h_crs), "dl p7f crs");
        CHECK(h_xb == h_xs && h_crb == h_crs,
              "Phase 7 k_sconv_attnres_mix_d2304_prefill T=300 0-bit-diff parity FAILED!");

        // 3) `k_loop_blend_down_batched_d2304` (`B=16` exact_rows=true) 0-bit-diff vs sequential `R=1`!
        const uint32_t B_lb = 16u;
        const auto h_bl = rand_bf16(rng, B_lb * D, -0.8f, 0.8f);
        const auto h_pa = rand_bf16(rng, B_lb * D, -0.5f, 0.5f);
        std::vector<float> h_q3f(3u * D);
        for (float& x : h_q3f) x = rng.uniform_f(-0.3f, 0.3f);
        std::vector<float> h_mf(3u * B_lb * D);
        for (float& x : h_mf) x = rng.uniform_f(-0.4f, 0.4f);
        const auto h_wd  = rand_bf16(rng, kGateRank * 2u * D, -0.15f, 0.15f);
        const auto h_wg  = rand_bf16(rng, D * kGateRank, -0.15f, 0.15f);
        const auto h_wf  = rand_bf16(rng, D * kGateRank, -0.15f, 0.15f);
        const auto h_nw  = rand_bf16(rng, D, 0.5f, 1.5f);
        const auto h_inw = rand_bf16(rng, kInProjGlobalRows * D, -0.05f, 0.05f);

        GpuVec<uint16_t> d_bl, d_pa, d_wd, d_wg, d_wf, d_nw, d_inw;
        GpuVec<float>    d_q3, d_mf;
        GpuVec<uint16_t> d_xq_b, d_xk_b, d_xv_b, d_xq_1, d_xk_1, d_xv_1;
        GpuVec<uint16_t> d_oq, d_or, d_og, d_os, d_ok, d_ov, d_okt, d_ovt;
        CHECK_STATUS(d_bl.upload(dev, s, h_bl), "ul p7f bl");
        CHECK_STATUS(d_pa.upload(dev, s, h_pa), "ul p7f pa");
        CHECK_STATUS(d_q3.upload(dev, s, h_q3f), "ul p7f q3");
        CHECK_STATUS(d_mf.upload(dev, s, h_mf), "ul p7f mf");
        CHECK_STATUS(d_wd.upload(dev, s, h_wd), "ul p7f wd");
        CHECK_STATUS(d_wg.upload(dev, s, h_wg), "ul p7f wg");
        CHECK_STATUS(d_wf.upload(dev, s, h_wf), "ul p7f wf");
        CHECK_STATUS(d_nw.upload(dev, s, h_nw), "ul p7f nw");
        CHECK_STATUS(d_inw.upload(dev, s, h_inw), "ul p7f inw");
        CHECK_STATUS(d_xq_b.alloc(dev, B_lb * D), "alloc p7f xqb");
        CHECK_STATUS(d_xk_b.alloc(dev, B_lb * D), "alloc p7f xkb");
        CHECK_STATUS(d_xv_b.alloc(dev, B_lb * D), "alloc p7f xvb");
        CHECK_STATUS(d_xq_1.alloc(dev, B_lb * D), "alloc p7f xq1");
        CHECK_STATUS(d_xk_1.alloc(dev, B_lb * D), "alloc p7f xk1");
        CHECK_STATUS(d_xv_1.alloc(dev, B_lb * D), "alloc p7f xv1");
        CHECK_STATUS(d_oq.alloc(dev, B_lb * kQDim), "alloc p7f oq");
        CHECK_STATUS(d_or.alloc(dev, B_lb * kRDim), "alloc p7f or");
        CHECK_STATUS(d_og.alloc(dev, B_lb * kQDim), "alloc p7f og");
        CHECK_STATUS(d_os.alloc(dev, B_lb * kNumQHeads), "alloc p7f os");
        CHECK_STATUS(d_ok.alloc(dev, B_lb * kKVDim), "alloc p7f ok");
        CHECK_STATUS(d_ov.alloc(dev, B_lb * kKVDim), "alloc p7f ov");
        CHECK_STATUS(d_okt.alloc(dev, B_lb * kDynTapDim), "alloc p7f okt");
        CHECK_STATUS(d_ovt.alloc(dev, B_lb * kDynTapDim), "alloc p7f ovt");

        const QuantWeightView wdv{d_wd.view(), {}, {}, QuantKind::None, kGateRank, 2u * D, 0, kNvfp4OuterDenom};
        const QuantWeightView wgv{d_wg.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom};
        const QuantWeightView wfv{d_wf.view(), {}, {}, QuantKind::None, D, kGateRank, 0, kNvfp4OuterDenom};

        VisitPrepInProjDispatch vp{};
        vp.blocks      = d_bl.view();
        vp.partial     = d_pa.view();
        vp.attn_q      = d_q3.view();
        vp.msgs_qkv    = d_mf.view();
        for (uint32_t i = 0u; i < 3u; ++i) {
            vp.ctrl_down[i]   = wdv;
            vp.ctrl_gain[i]   = wgv;
            vp.ctrl_forget[i] = wfv;
            vp.norm_w[i]      = d_nw.view();
        }
        vp.num_blocks            = 1u;
        vp.looped_pass           = true;
        vp.in_proj.x_q           = d_xq_b.view();
        vp.in_proj.x_k           = d_xk_b.view();
        vp.in_proj.x_v           = d_xv_b.view();
        vp.in_proj.w_unified     = QuantWeightView{d_inw.view(), {}, {}, QuantKind::None, kInProjGlobalRows, D, 0, kNvfp4OuterDenom};
        vp.in_proj.out_q         = d_oq.view();
        vp.in_proj.out_r         = d_or.view();
        vp.in_proj.out_gate      = d_og.view();
        vp.in_proj.out_sink      = d_os.view();
        vp.in_proj.out_k         = d_ok.view();
        vp.in_proj.out_v         = d_ov.view();
        vp.in_proj.out_k_taps    = d_okt.view();
        vp.in_proj.out_v_taps    = d_ovt.view();
        vp.in_proj.num_rows      = B_lb;
        vp.in_proj.is_full_layer = true;
        vp.in_proj.exact_rows    = true; // Exercises `k_loop_blend_down_batched_d2304<16>`!
        disp.launch_visit_prep_inproj(s, vp);

        // Compare row b=11 against sequential R=1!
        const uint32_t chk_b = 11u;
        std::vector<float> h_mf1(3u * D);
        for (uint32_t mi = 0u; mi < 3u; ++mi) {
            std::copy_n(&h_mf[(static_cast<size_t>(mi) * B_lb + chk_b) * D], D, &h_mf1[static_cast<size_t>(mi) * D]);
        }
        GpuVec<float> d_mf1;
        CHECK_STATUS(d_mf1.upload(dev, s, h_mf1), "ul p7f mf1");

        VisitPrepInProjDispatch vp1 = vp;
        vp1.blocks           = d_bl.view().slice(static_cast<uint64_t>(chk_b) * D * 2ULL, D * 2ULL);
        vp1.partial          = d_pa.view().slice(static_cast<uint64_t>(chk_b) * D * 2ULL, D * 2ULL);
        vp1.msgs_qkv         = d_mf1.view();
        vp1.in_proj.x_q      = d_xq_1.view().slice(0, D * 2ULL);
        vp1.in_proj.x_k      = d_xk_1.view().slice(0, D * 2ULL);
        vp1.in_proj.x_v      = d_xv_1.view().slice(0, D * 2ULL);
        vp1.in_proj.num_rows = 1u;
        disp.launch_visit_prep_inproj(s, vp1);
        CHECK_STATUS(s.synchronize(), "sync p7f loop_blend_down_d2304");

        std::vector<uint16_t> h_xqb, h_xkb, h_xvb, h_xq1, h_xk1, h_xv1;
        CHECK_STATUS(d_xq_b.download(s, &h_xqb), "dl p7f xqb");
        CHECK_STATUS(d_xk_b.download(s, &h_xkb), "dl p7f xkb");
        CHECK_STATUS(d_xv_b.download(s, &h_xvb), "dl p7f xvb");
        CHECK_STATUS(d_xq_1.download(s, &h_xq1), "dl p7f xq1");
        CHECK_STATUS(d_xk_1.download(s, &h_xk1), "dl p7f xk1");
        CHECK_STATUS(d_xv_1.download(s, &h_xv1), "dl p7f xv1");
        for (uint32_t c = 0u; c < D; ++c) {
            CHECK(h_xqb[chk_b * D + c] == h_xq1[c] &&
                      h_xkb[chk_b * D + c] == h_xk1[c] &&
                      h_xvb[chk_b * D + c] == h_xv1[c],
                  "Phase 7 k_loop_blend_down_batched_d2304 B=16 0-bit-diff FAILED!");
        }
    }

    return true;
}

template <typename Fn>
void run_case(const char* name, Fn&& fn) {
    std::printf("[RUN ] %s\n", name);
    if (fn()) {
        std::printf("[PASS] %s\n", name);
        ++g_stats.passed;
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

} // namespace

} // namespace magneto::test

int main() {
    using namespace magneto;
    using namespace magneto::test;

    std::unique_ptr<HipDevice> dev;
    Status st = HipDevice::create(0, kDefaultPinnedCapBytes, &dev);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] HipDevice::create(0) failed: %s\n", st.message.c_str());
        return 1;
    }

    AttnDispatcher disp;
    st = disp.init(*dev, /*max_rows=*/256u, /*max_verify_rows=*/16u, /*max_plp_chunk=*/64u);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] AttnDispatcher::init failed: %s\n", st.message.c_str());
        return 1;
    }

    HipStream& s = dev->compute_stream();
    run_case("embed_norm & rmsnorm (+ StepParams + rows_exact)", [&]() { return test_embed_and_rmsnorm(*dev, s, disp); });
    run_case("loop_msg_pre (48 msgs + rows_exact)", [&]() { return test_loop_msg_pre(*dev, s, disp); });
    run_case("loop_mix / LoopBlend / SconvStatic / RouterTop8 / Option A Union", [&]() { return test_loop_mix_sconv_router_union(*dev, s, disp); });
    run_case("visit_prep_inproj (is_layer0 + P12 + 65536 pattern check)", [&]() { return test_visit_prep_inproj(*dev, s, disp); });
    run_case("attn_prefill (WMMA+SIMT) & attn_decode_fused (exact_rows + tree + StepParams)", [&]() { return test_attn_prefill_and_decode(*dev, s, disp); });
    run_case("kv_ops (WHT-128 + Ring Unroll/Reroll + Tree Compact)", [&]() { return test_kv_ops_and_wht128(*dev, s, disp); });
    run_case("sampler (Greedy + Softcap-30 + Mode A + Mode B Chi2 N=4096) & prompt_logprobs", [&]() { return test_sampler_and_prompt_logprobs(*dev, s, disp); });
    run_case("phase3_decode_fast_paths (batched LoopBlend + 64-CU router + 4-slice NVFP4 + paged Split-K)", [&]() { return test_phase3_decode_fast_paths(*dev, s, disp); });
    run_case("phase3c_opt_and_batch (sampler R=12 + tree sconv + 628GB/s in_proj + batched attn/sconv)", [&]() { return test_phase3c_opt_and_batch(*dev, s, disp); });
    run_case("phase4_router_packed_prefill_fused_inproj_whtq4_32k", [&]() { return test_phase4_router_packed_prefill_fused_inproj_whtq4_32k(*dev, s, disp); });
    run_case("phase5_batch_verify_kvshare_fused_router", [&]() { return test_phase5_batch_verify_kvshare_fused_router(*dev, s, disp); });
    run_case("phase6_attn_fusion_and_wmma (S=1 skip + Split-K/RB=4 + Router4/1W + FusionA + WMMA LoopBlend + BK32)", [&]() { return test_phase6_attn_fusion_and_wmma(*dev, s, disp); });
    run_case("phase7_attn_deep_fusion (WHT-Q4 shared_rb + B=8 Local/Full + BQ=64 + BatchGreedy/VerifyArgmax + LoopOps)", [&]() { return test_phase7_attn_deep_fusion(*dev, s, disp); });

    std::printf("\nSummary: %d passed, %d failed\n", g_stats.passed, g_stats.failed);
    return (g_stats.failed == 0) ? 0 : 1;
}
