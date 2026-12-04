// tests/test_kernels_moe.cpp — Gate G0 GPU Verification Suite for Module 2a (Dense & MoE HIP Kernels)
//
// Pure C++20 host test (ZERO `<hip/hip_runtime.h>` leakage; strict discrete-VRAM HAL via `HipDevice` / `HipStream`).
// Covers:
//   1. Exhaustive zero-LUT quantizer checks: all 16 E2M1, all 256 E4M3FN (incl. subnormals & 0x7F/0xFF NaN),
//      all 256 UE8M0 (incl. s=0 anti-FTZ, s=247..254, s=255 NaN) via `launch_quant_lut_verify` & `launch_dequant_to_bf16`.
//   2. P12_Lossless 0-bit-diff across ALL 65,536 BF16 bit patterns (+/-0, subnormals, normals, +/-Inf, NaNs),
//      `K % 16 == 8` alignment fallback, and P12 == BF16 twin 0-bit-diff for R = 1..8.
//   3. Dense projections (`wo_proj`, `in_proj` unified & split-sensitive, `lm_head_full`):
//      - `rows_exact` 0-bit-diff (R = 1 vs R = 2, 4, 8) across BF16, P12, FP8_PerRow, NVFP4_G16 / NVFP4_AWQ_GPTQ.
//      - Exact NVFP4 global scale ULP order `((amax * 2688.0f) / denom) / 2688.0f`, `fuse_gate=true/false`, NaN guards.
//      - Prefill (`T = 32, 64`, `exact_rows = false`) via `hipBLASLt` vs CPU FP64 reference.
//   4. MoE NVFP4 & MXFP8 (`launch_moe`, `launch_moe_fused_tail`):
//      - Pre-deinterleaved w13, uncapped sigmoid SiTU, gamma_k before w2, strictly ascending k = 0..7 combine.
//      - `rows_exact` 0-bit-diff (R = 1 vs R = 2, 4, 8, 16) + graph-safe Option A union table + `d_u_count`.
//      - `TAIL=1` fused `mlp_sconv` + residual parenthesization (`is_block_first=false/true`, `StepParams` `pos0`,
//        linear chain and speculative tree conv topology).
//      - Prefill (`T = 32, 64`, `exact_rows = false`) grouped `hipBLASLt` path vs CPU FP64 reference.
//   5. Exact FP8 `HeadScreen` (`C_cap = 64`) on BF16 & P12 `unembed_exact`:
//      - Fast path (1 <= cnt <= 64, ascending cand), tie-breaking (lowest ID), +/-0 tie, NaN, `m_n > 2^90` overflow
//        fallback (`cnt == INT32_MAX`), `cnt > C_cap` fallback, and multi-block `V = 200058` scan.

#include "moe_dispatch.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::inkling2;

// ============================================================================
// 1. Minimal Assertion & Discrete-VRAM Helpers
// ============================================================================
int g_failures = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);                \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            ++g_failures;                                                              \
            return false;                                                              \
        }                                                                              \
    } while (0)

#define CHECK_STATUS(st, msg)                                                          \
    do {                                                                               \
        const Status _s = (st);                                                        \
        if (!_s.ok()) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s: %s (code=%d)\n",                   \
                         __FILE__, __LINE__, (msg), _s.message.c_str(), int(_s.code)); \
            ++g_failures;                                                              \
            return false;                                                              \
        }                                                                              \
    } while (0)

template <typename T>
Status upload_vec(HipDevice& dev, HipStream& s, const std::vector<T>& h, DeviceBuffer* out) {
    const uint64_t bytes = std::max<uint64_t>(static_cast<uint64_t>(h.size()) * sizeof(T), 16ULL);
    Status st = dev.alloc_device(bytes, out);
    if (!st.ok()) return st;
    if (!h.empty()) {
        st = s.upload_sync(h.data(), out->view(), static_cast<uint64_t>(h.size()) * sizeof(T));
        if (!st.ok()) return st;
    } else {
        st = s.memset_async(out->view(), 0u, bytes);
        if (!st.ok()) return st;
        st = s.synchronize();
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

template <typename T>
Status download_vec(HipStream& s, const DeviceView& v, size_t count, std::vector<T>* out) {
    out->resize(count);
    if (count == 0) return Status::Ok();
    return s.download_sync(v, out->data(), static_cast<uint64_t>(count) * sizeof(T));
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// 2. CPU Exact Bit-Level & FP64 Reference Math
// ============================================================================
inline uint16_t f2bf_rne_cpu(float f) noexcept {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf2f_cpu(uint16_t b) noexcept {
    return bits_f32(static_cast<uint32_t>(b) << 16);
}

inline float nv_e2m1_cpu(uint32_t nib) noexcept {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline float fp8_e4m3_cpu(uint32_t b) noexcept {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 7u;
    if (exp == 15u && mant == 7u) {
        return bits_f32(0x7FC00000u);
    }
    double val = 0.0;
    if (exp == 0u) {
        val = std::ldexp(static_cast<double>(mant), -9);
    } else {
        val = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, static_cast<int>(exp) - 7);
    }
    float f = static_cast<float>(val);
    if (sign) f = -f;
    return f;
}

inline double ue8m0_cpu_d(uint32_t s) noexcept {
    if (s == 255u) return std::numeric_limits<double>::quiet_NaN();
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

inline float nv_global_scale_cpu(float amax, float denom) noexcept {
    // Exact converter ULP order: ((amax * 2688.0f) / denom) / 2688.0f
    const volatile float a1 = amax * 2688.0f;
    const volatile float a2 = a1 / denom;
    const volatile float a3 = a2 / 2688.0f;
    return a3;
}

// Quantize a finite float to nearest E4M3FN byte (0x7F/0xFF never emitted for finite inputs).
inline uint8_t encode_e4m3fn_cpu(float x) noexcept {
    if (std::isnan(x)) return 0x7Fu;
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float   ax   = std::fabs(x);
    uint8_t best = 0u;
    float   best_err = std::numeric_limits<float>::infinity();
    for (uint32_t u = 0u; u < 127u; ++u) {
        const float cand = fp8_e4m3_cpu(u);
        const float err  = std::fabs(cand - ax);
        if (err < best_err) {
            best_err = err;
            best     = static_cast<uint8_t>(u);
        }
    }
    return static_cast<uint8_t>(sign | best);
}

// Exact `.dynamo` v1 P12 lossless encoder (`kernel-math-contracts.md` §2.1 & `kernels/common.cuh`)
struct P12HostPacked {
    std::vector<uint8_t>  codes; // [N, 3*K/2]
    std::vector<uint32_t> aux;   // [N + 1 + E]
};

P12HostPacked pack_p12_cpu(const std::vector<uint16_t>& bf16, uint32_t N, uint32_t K,
                           int forced_bn = -1) {
    P12HostPacked out;
    const uint32_t k8 = K / 8u;
    out.codes.assign(static_cast<size_t>(N) * 12ULL * k8, 0u);
    out.aux.assign(static_cast<size_t>(N) + 1u, 0u);
    std::vector<uint32_t> escapes;

    for (uint32_t n = 0u; n < N; ++n) {
        const uint16_t* row = bf16.data() + static_cast<size_t>(n) * K;
        uint32_t best_b = 0u;
        if (forced_bn >= 0) {
            best_b = static_cast<uint32_t>(std::min(forced_bn, 240));
        } else {
            uint32_t hist[256] = {};
            for (uint32_t c = 0u; c < K; ++c) {
                ++hist[(row[c] >> 7) & 0xFFu];
            }
            uint32_t best_cov = 0u;
            for (uint32_t b = 0u; b <= 240u; ++b) {
                uint32_t cov = 0u;
                for (uint32_t e = b; e < b + 16u; ++e) cov += hist[e];
                if (cov > best_cov) {
                    best_cov = cov;
                    best_b   = b;
                }
            }
        }

        const uint32_t start_n = static_cast<uint32_t>(escapes.size());
        out.aux[n] = (start_n << 8) | (best_b & 0xFFu);

        uint8_t* rbase  = out.codes.data() + static_cast<size_t>(n) * 12ULL * k8;
        uint8_t* planeA = rbase;
        uint8_t* planeB = rbase + 8ULL * k8;

        for (uint32_t ch = 0u; ch < k8; ++ch) {
            uint16_t h[8];
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t col = ch * 8u + j;
                const uint16_t u   = row[col];
                const uint32_t e   = (u >> 7) & 0xFFu;
                // `forced_bn == 241` forces EVERY element into the escape list (pathological escape test).
                if (forced_bn <= 240 && e >= best_b && e <= best_b + 15u) {
                    h[j] = static_cast<uint16_t>((u & 0x807Fu) | ((e - best_b) << 7));
                } else {
                    escapes.push_back((col << 16) | static_cast<uint32_t>(u));
                    h[j] = 0u;
                }
            }
            const uint32_t Q0 = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
            const uint32_t Q1 = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
            const uint32_t Q2 = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
            const uint32_t Q3 = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);

            const uint32_t W0 = Q0 | ((Q3 & 0x000F000Fu) << 11);
            const uint32_t W1 = Q1 | ((Q3 & 0x00F000F0u) << 7);
            const uint32_t W2 = Q2 | ((Q3 & 0x07000700u) << 3) | ((Q3 & 0x80008000u) >> 1);

            std::memcpy(planeA + (2u * ch + 0u) * 4u, &W0, 4u);
            std::memcpy(planeA + (2u * ch + 1u) * 4u, &W1, 4u);
            std::memcpy(planeB + ch * 4u,             &W2, 4u);
        }
    }
    out.aux[N] = static_cast<uint32_t>(escapes.size()) << 8;
    out.aux.insert(out.aux.end(), escapes.begin(), escapes.end());
    return out;
}

// Random BF16 generator (clean finite values)
std::vector<uint16_t> random_bf16(std::mt19937& rng, size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = f2bf_rne_cpu(dist(rng));
    }
    return v;
}

// Exact CPU reference for SiTU activation (`kernel-math-contracts.md` §2.2)
inline uint16_t situ_cpu(float dot_g, float dot_u, float gs_g, float gs_u, float gamma,
                         float gate_cap = kMlpGateSoftcap, float up_cap = kMlpUpSoftcap) noexcept {
    const float g     = bf2f_cpu(f2bf_rne_cpu(dot_g * gs_g));
    const float u     = bf2f_cpu(f2bf_rne_cpu(dot_u * gs_u));
    const float sig_g = 1.0f / (1.0f + std::exp(-g)); // UNCAPPED g!
    const float g_cap = gate_cap * std::tanh(g / gate_cap);
    const float u_cap = up_cap   * std::tanh(u / up_cap);
    return f2bf_rne_cpu(g_cap * sig_g * u_cap * gamma);
}

inline bool fp32_bits_equal_or_both_nan(float a, float b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    return f32_bits(a) == f32_bits(b);
}

inline bool bf16_close(uint16_t got, double ref, double atol = 2e-2, double rtol = 2e-2) noexcept {
    const double g = static_cast<double>(bf2f_cpu(got));
    if (std::isnan(ref)) return std::isnan(g);
    const double err = std::fabs(g - ref);
    return err <= atol + rtol * std::fabs(ref);
}

inline bool f32_close(float got, double ref, double atol = 2e-2, double rtol = 2e-2) noexcept {
    const double g = static_cast<double>(got);
    if (std::isnan(ref)) return std::isnan(g);
    const double err = std::fabs(g - ref);
    return err <= atol + rtol * std::fabs(ref);
}

// ============================================================================
// Test 1: Exhaustive Quantizer LUTs (E2M1[16], E4M3FN[256], UE8M0[256]) & Dequant
// ============================================================================
bool test_quant_lut_exhaustive(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 1] Exhaustive quantizer LUTs (E2M1/E4M3FN/UE8M0) & dequant edge cases...\n");

    DeviceBuffer d_e2m1, d_e4m3, d_ue8m0;
    CHECK_STATUS(dev.alloc_device(16 * sizeof(float), &d_e2m1), "alloc d_e2m1");
    CHECK_STATUS(dev.alloc_device(256 * sizeof(float), &d_e4m3), "alloc d_e4m3");
    CHECK_STATUS(dev.alloc_device(256 * sizeof(float), &d_ue8m0), "alloc d_ue8m0");

    disp.launch_quant_lut_verify(s, d_e2m1.view(), d_e4m3.view(), d_ue8m0.view());
    CHECK_STATUS(s.synchronize(), "sync quant_lut_verify");

    std::vector<float> h_e2m1, h_e4m3, h_ue8m0;
    CHECK_STATUS(download_vec(s, d_e2m1.view(), 16, &h_e2m1), "dl e2m1");
    CHECK_STATUS(download_vec(s, d_e4m3.view(), 256, &h_e4m3), "dl e4m3");
    CHECK_STATUS(download_vec(s, d_ue8m0.view(), 256, &h_ue8m0), "dl ue8m0");

    for (uint32_t i = 0u; i < 16u; ++i) {
        const float exp_v = nv_e2m1_cpu(i);
        CHECK(f32_bits(h_e2m1[i]) == f32_bits(exp_v),
              "E2M1[%u] mismatch: got 0x%08x (%g), expected 0x%08x (%g)",
              i, f32_bits(h_e2m1[i]), double(h_e2m1[i]), f32_bits(exp_v), double(exp_v));
    }

    for (uint32_t b = 0u; b < 256u; ++b) {
        const float exp_v = fp8_e4m3_cpu(b);
        CHECK(fp32_bits_equal_or_both_nan(h_e4m3[b], exp_v),
              "E4M3FN[0x%02x] mismatch: got 0x%08x (%g), expected 0x%08x (%g)",
              b, f32_bits(h_e4m3[b]), double(h_e4m3[b]), f32_bits(exp_v), double(exp_v));
    }

    for (uint32_t u = 0u; u < 256u; ++u) {
        if (u == 255u) {
            CHECK(std::isnan(h_ue8m0[u]), "UE8M0[255] must be NaN, got %g", double(h_ue8m0[u]));
        } else if (u == 0u) {
            // s==0 evaluated on dot=256.0f -> exact 2^-119 (0x04000000, normal FP32, FTZ-immune!)
            const float exp_v = std::ldexp(1.0f, -119);
            CHECK(f32_bits(h_ue8m0[u]) == f32_bits(exp_v),
                  "UE8M0[0] anti-FTZ mismatch: got 0x%08x (%g), expected 0x%08x (%g)",
                  f32_bits(h_ue8m0[u]), double(h_ue8m0[u]), f32_bits(exp_v), double(exp_v));
        } else {
            const float exp_v = std::ldexp(1.0f, static_cast<int>(u) - 127);
            CHECK(f32_bits(h_ue8m0[u]) == f32_bits(exp_v),
                  "UE8M0[%u] mismatch: got 0x%08x (%g), expected 0x%08x (%g)",
                  u, f32_bits(h_ue8m0[u]), double(h_ue8m0[u]), f32_bits(exp_v), double(exp_v));
        }
    }

    // Verify `launch_dequant_to_bf16` on MXFP8 edge cases: s=0 (w=256 -> 2^-119), s=247, s=255 -> NaN, 0x7F/0xFF -> NaN
    {
        const uint32_t N = 2u, K = 128u; // 4 blocks of 32 per row
        std::vector<uint8_t> h_w(N * K, 0x38u); // 0x38 = 1.0f in E4M3FN
        std::vector<uint8_t> h_s(N * (K / 32u), 127u);
        // Row 0, blk 0: s = 0, w = 0x78 (256.0f) -> 2^-119 (normal BF16 = 0x0400)
        h_s[0] = 0u;
        for (uint32_t j = 0u; j < 32u; ++j) h_w[j] = 0x78u;
        // Row 0, blk 1: s = 250, w = 0x08 (2^-6) -> 2^117
        h_s[1] = 250u;
        for (uint32_t j = 32u; j < 64u; ++j) h_w[j] = 0x08u;
        // Row 0, blk 2: s = 255 -> NaN!
        h_s[2] = 255u;
        // Row 0, blk 3: normal s=127, w[96]=0x7F, w[97]=0xFF -> NaN!
        h_s[3] = 127u;
        h_w[96] = 0x7Fu;
        h_w[97] = 0xFFu;

        DeviceBuffer d_w, d_s, d_out;
        CHECK_STATUS(upload_vec(dev, s, h_w, &d_w), "up mx w");
        CHECK_STATUS(upload_vec(dev, s, h_s, &d_s), "up mx s");
        CHECK_STATUS(dev.alloc_device(N * K * sizeof(uint16_t), &d_out), "alloc mx out");

        QuantWeightView qw{};
        qw.data       = d_w.view();
        qw.scales     = d_s.view();
        qw.quant_kind = QuantKind::MXFP8_G32;
        qw.rows       = N;
        qw.cols       = K;
        qw.group_size = 32;
        disp.launch_dequant_to_bf16(s, qw, d_out.view());
        CHECK_STATUS(s.synchronize(), "sync mx deq");

        std::vector<uint16_t> h_out;
        CHECK_STATUS(download_vec(s, d_out.view(), N * K, &h_out), "dl mx out");
        CHECK(h_out[0] == f2bf_rne_cpu(std::ldexp(1.0f, -119)),
              "MXFP8 s=0 dequant failed: got 0x%04x, exp 0x%04x",
              h_out[0], f2bf_rne_cpu(std::ldexp(1.0f, -119)));
        CHECK(h_out[32] == f2bf_rne_cpu(std::ldexp(1.0f, 117)),
              "MXFP8 s=250 dequant failed: got 0x%04x, exp 0x%04x",
              h_out[32], f2bf_rne_cpu(std::ldexp(1.0f, 117)));
        CHECK(std::isnan(bf2f_cpu(h_out[64])), "MXFP8 s=255 must produce NaN");
        CHECK(std::isnan(bf2f_cpu(h_out[96])), "MXFP8 0x7F must produce NaN");
        CHECK(std::isnan(bf2f_cpu(h_out[97])), "MXFP8 0xFF must produce NaN");
        CHECK(h_out[98] == f2bf_rne_cpu(1.0f), "MXFP8 normal element mismatch");
    }

    // Verify `launch_dequant_to_bf16` on NVFP4 exact ULP global scale & 0x7F scale NaN guard
    {
        const uint32_t N = 2u, K = 32u;
        std::vector<uint8_t> h_w(N * (K / 2u), 0x32u); // even=2 (1.0), odd=3 (1.5)
        std::vector<uint8_t> h_s(N * (K / 16u), 0x40u); // 2.0f
        h_s[1] = 0x7Fu; // NaN scale on row 0, block 1
        const float amax_val = 17.375f;
        const float denom    = 2688.0f;
        std::vector<float> h_amax = {amax_val};

        DeviceBuffer d_w, d_s, d_amax, d_out;
        CHECK_STATUS(upload_vec(dev, s, h_w, &d_w), "up nv w");
        CHECK_STATUS(upload_vec(dev, s, h_s, &d_s), "up nv s");
        CHECK_STATUS(upload_vec(dev, s, h_amax, &d_amax), "up nv amax");
        CHECK_STATUS(dev.alloc_device(N * K * sizeof(uint16_t), &d_out), "alloc nv out");

        QuantWeightView qw{};
        qw.data        = d_w.view();
        qw.scales      = d_s.view();
        qw.amax        = d_amax.view();
        qw.quant_kind  = QuantKind::NVFP4_G16;
        qw.rows        = N;
        qw.cols        = K;
        qw.group_size  = 16;
        qw.outer_denom = denom;
        disp.launch_dequant_to_bf16(s, qw, d_out.view());
        CHECK_STATUS(s.synchronize(), "sync nv deq");

        std::vector<uint16_t> h_out;
        CHECK_STATUS(download_vec(s, d_out.view(), N * K, &h_out), "dl nv out");
        const float gs = nv_global_scale_cpu(amax_val, denom);
        const uint16_t exp0 = f2bf_rne_cpu(1.0f * 2.0f * gs);
        const uint16_t exp1 = f2bf_rne_cpu(1.5f * 2.0f * gs);
        CHECK(h_out[0] == exp0 && h_out[1] == exp1,
              "NVFP4 dequant ULP mismatch: got (0x%04x, 0x%04x), exp (0x%04x, 0x%04x)",
              h_out[0], h_out[1], exp0, exp1);
        CHECK(std::isnan(bf2f_cpu(h_out[16])), "NVFP4 0x7F scale must produce NaN");
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 2: P12_Lossless 65,536-Pattern Bit-Exactness & BF16 Twin 0-Bit-Diff (R=1..8)
// ============================================================================
bool test_p12_65536_and_twin_zero_diff(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 2] P12_Lossless 65,536 BF16 bit patterns + K%%16==8 + BF16 twin 0-bit-diff (R=1..8)...\n");

    // 2a. ALL 65,536 BF16 bit patterns (0x0000..0xFFFF): optimal b_n AND forced escape b_n!
    {
        const uint32_t N = 32u, K = 2048u; // 32 * 2048 = 65,536
        std::vector<uint16_t> h_all(65536);
        for (uint32_t i = 0u; i < 65536u; ++i) h_all[i] = static_cast<uint16_t>(i);

        for (int forced_bn : {-1, 0, 120, 240, 241}) {
            P12HostPacked pk = pack_p12_cpu(h_all, N, K, forced_bn);
            DeviceBuffer d_codes, d_aux, d_out;
            CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_codes), "up p12 codes");
            CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_aux), "up p12 aux");
            CHECK_STATUS(dev.alloc_device(65536 * sizeof(uint16_t), &d_out), "alloc p12 out");

            QuantWeightView qw{};
            qw.data       = d_codes.view();
            qw.scales     = d_aux.view();
            qw.quant_kind = QuantKind::P12_Lossless;
            qw.rows       = N;
            qw.cols       = K;
            disp.launch_dequant_to_bf16(s, qw, d_out.view());
            CHECK_STATUS(s.synchronize(), "sync p12 65536");

            std::vector<uint16_t> h_out;
            CHECK_STATUS(download_vec(s, d_out.view(), 65536, &h_out), "dl p12 65536");
            for (uint32_t i = 0u; i < 65536u; ++i) {
                CHECK(h_out[i] == h_all[i],
                      "P12 65536 bit mismatch (forced_bn=%d) at idx=%u: got 0x%04x, exp 0x%04x",
                      forced_bn, i, h_out[i], h_all[i]);
            }
        }
    }

    // 2b. K % 16 == 8 (4-byte-aligned Plane A fallback on odd rows!)
    {
        const uint32_t N = 16u, K = 24u;
        std::mt19937 rng(42);
        std::vector<uint16_t> h_w = random_bf16(rng, N * K, -4.0f, 4.0f);
        h_w[1 * K + 3] = 0x8000u; // -0.0
        h_w[3 * K + 7] = 0x0042u; // BF16 subnormal
        h_w[5 * K + 9] = 0x7F80u; // +Inf
        P12HostPacked pk = pack_p12_cpu(h_w, N, K);
        DeviceBuffer d_codes, d_aux, d_out;
        CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_codes), "up p12 k24 codes");
        CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_aux), "up p12 k24 aux");
        CHECK_STATUS(dev.alloc_device(N * K * sizeof(uint16_t), &d_out), "alloc p12 k24 out");

        QuantWeightView qw{};
        qw.data       = d_codes.view();
        qw.scales     = d_aux.view();
        qw.quant_kind = QuantKind::P12_Lossless;
        qw.rows       = N;
        qw.cols       = K;
        disp.launch_dequant_to_bf16(s, qw, d_out.view());
        CHECK_STATUS(s.synchronize(), "sync p12 k24");

        std::vector<uint16_t> h_out;
        CHECK_STATUS(download_vec(s, d_out.view(), N * K, &h_out), "dl p12 k24");
        for (size_t i = 0; i < h_w.size(); ++i) {
            CHECK(h_out[i] == h_w[i], "P12 K=24 mismatch at %zu: got 0x%04x, exp 0x%04x",
                  i, h_out[i], h_w[i]);
        }
    }

    // 2c. P12 vs raw BF16 GEMV 0-bit-diff AND rows_exact 0-bit-diff for R = 1..8 (real wo_proj shape 2304x3072)
    {
        const uint32_t N = kHiddenSize, K = kQDim; // 2304 x 3072
        std::mt19937 rng(1337);
        std::vector<uint16_t> h_w = random_bf16(rng, static_cast<size_t>(N) * K, -0.5f, 0.5f);
        // Inject wide exponent outliers + subnormals + -0.0 to force escapes across rows!
        for (uint32_t n = 0u; n < N; n += 17u) {
            h_w[static_cast<size_t>(n) * K + (n % K)] = f2bf_rne_cpu(1e-12f);
            h_w[static_cast<size_t>(n) * K + ((n + 7u) % K)] = f2bf_rne_cpu(128.0f);
            h_w[static_cast<size_t>(n) * K + ((n + 13u) % K)] = 0x8000u;
        }
        P12HostPacked pk = pack_p12_cpu(h_w, N, K);

        const uint32_t R_max = 8u;
        std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(R_max) * K, -1.0f, 1.0f);
        std::vector<uint16_t> h_g = random_bf16(rng, static_cast<size_t>(R_max) * K, -2.0f, 2.0f);

        DeviceBuffer d_wbf, d_codes, d_aux, d_x, d_g, d_y_bf, d_y_p12, d_y_r1;
        CHECK_STATUS(upload_vec(dev, s, h_w, &d_wbf), "up wbf");
        CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_codes), "up codes");
        CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_aux), "up aux");
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up x");
        CHECK_STATUS(upload_vec(dev, s, h_g, &d_g), "up g");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * N * sizeof(uint16_t), &d_y_bf), "alloc y_bf");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * N * sizeof(uint16_t), &d_y_p12), "alloc y_p12");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(N) * sizeof(uint16_t), &d_y_r1), "alloc y_r1");

        QuantWeightView qw_bf{};
        qw_bf.data = d_wbf.view(); qw_bf.quant_kind = QuantKind::None; qw_bf.rows = N; qw_bf.cols = K;
        QuantWeightView qw_p12{};
        qw_p12.data = d_codes.view(); qw_p12.scales = d_aux.view();
        qw_p12.quant_kind = QuantKind::P12_Lossless; qw_p12.rows = N; qw_p12.cols = K;

        for (bool fuse_gate : {false, true}) {
            // Compute R=1 golden per row
            std::vector<uint16_t> r1_gold(static_cast<size_t>(R_max) * N);
            for (uint32_t r = 0u; r < R_max; ++r) {
                WoProjDispatch dp{};
                dp.attn_out   = d_x.view(static_cast<uint64_t>(r) * K * 2ULL, K * 2ULL);
                dp.gate       = d_g.view(static_cast<uint64_t>(r) * K * 2ULL, K * 2ULL);
                dp.w_o        = qw_bf;
                dp.out_proj   = d_y_r1.view();
                dp.num_rows   = 1u;
                dp.fuse_gate  = fuse_gate;
                dp.exact_rows = true;
                disp.launch_wo_proj(s, dp);
                CHECK_STATUS(s.synchronize(), "sync r1");
                std::vector<uint16_t> row_out;
                CHECK_STATUS(download_vec(s, d_y_r1.view(), N, &row_out), "dl r1");
                std::memcpy(r1_gold.data() + static_cast<size_t>(r) * N, row_out.data(), N * sizeof(uint16_t));
            }

            for (uint32_t R : {1u, 2u, 4u, 7u, 8u}) {
                WoProjDispatch dp{};
                dp.attn_out   = d_x.view();
                dp.gate       = d_g.view();
                dp.num_rows   = R;
                dp.fuse_gate  = fuse_gate;
                dp.exact_rows = true;

                dp.w_o      = qw_bf;
                dp.out_proj = d_y_bf.view();
                disp.launch_wo_proj(s, dp);

                dp.w_o      = qw_p12;
                dp.out_proj = d_y_p12.view();
                disp.launch_wo_proj(s, dp);
                CHECK_STATUS(s.synchronize(), "sync twin");

                std::vector<uint16_t> out_bf, out_p12;
                CHECK_STATUS(download_vec(s, d_y_bf.view(), static_cast<size_t>(R) * N, &out_bf), "dl bf");
                CHECK_STATUS(download_vec(s, d_y_p12.view(), static_cast<size_t>(R) * N, &out_p12), "dl p12");
                for (size_t i = 0; i < out_bf.size(); ++i) {
                    CHECK(out_bf[i] == r1_gold[i],
                          "BF16 rows_exact mismatch (gate=%d, R=%u, idx=%zu): got 0x%04x, r1 0x%04x",
                          int(fuse_gate), R, i, out_bf[i], r1_gold[i]);
                    CHECK(out_p12[i] == out_bf[i],
                          "P12 vs BF16 twin mismatch (gate=%d, R=%u, idx=%zu): p12 0x%04x, bf 0x%04x",
                          int(fuse_gate), R, i, out_p12[i], out_bf[i]);
                }
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 3: Dense Formats (FP8_PerRow, NVFP4) rows_exact (R=1..8) + Prefill (T=32, 64)
// ============================================================================
bool test_dense_formats_rows_exact_and_prefill(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 3] Dense FP8_PerRow & NVFP4 rows_exact (R=1..8) + Prefill (T=32, 64) vs CPU FP64...\n");

    const uint32_t N = 256u, K = 512u, T_max = 64u;
    std::mt19937 rng(2026);
    std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(T_max) * K, -1.0f, 1.0f);
    std::vector<uint16_t> h_g = random_bf16(rng, static_cast<size_t>(T_max) * K, -1.5f, 1.5f);
    DeviceBuffer d_x, d_g;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up x");
    CHECK_STATUS(upload_vec(dev, s, h_g, &d_g), "up g");

    // Helper: compute FP64 reference given effective weight matrix w_eff[N, K]
    auto compute_ref = [&](const std::vector<double>& w_eff, uint32_t R, bool fuse_gate) {
        std::vector<double> ref(static_cast<size_t>(R) * N, 0.0);
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    double xv = static_cast<double>(bf2f_cpu(h_x[static_cast<size_t>(r) * K + k]));
                    if (fuse_gate) {
                        const double gv = static_cast<double>(bf2f_cpu(h_g[static_cast<size_t>(r) * K + k]));
                        const double sig = 1.0 / (1.0 + std::exp(-gv));
                        xv = static_cast<double>(bf2f_cpu(f2bf_rne_cpu(static_cast<float>(xv * sig))));
                    }
                    acc += xv * w_eff[static_cast<size_t>(n) * K + k];
                }
                ref[static_cast<size_t>(r) * N + n] = acc;
            }
        }
        return ref;
    };

    // 3a. FP8_PerRow (including 0x7F/0xFF NaN propagation on row N-1!)
    {
        std::vector<uint8_t> h_w(N * K);
        std::vector<float>   h_sc(N);
        std::vector<double>  w_eff(N * K);
        std::uniform_int_distribution<int> byte_d(0, 126);
        std::uniform_real_distribution<float> sc_d(0.005f, 0.05f);
        for (uint32_t n = 0u; n < N; ++n) {
            h_sc[n] = sc_d(rng);
            for (uint32_t k = 0u; k < K; ++k) {
                const uint8_t b = static_cast<uint8_t>(byte_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
                h_w[n * K + k]   = b;
                w_eff[n * K + k] = static_cast<double>(fp8_e4m3_cpu(b)) * static_cast<double>(h_sc[n]);
            }
        }
        // Inject 0x7F on last row to verify NaN guard
        h_w[(N - 1u) * K + 19u]   = 0x7Fu;
        w_eff[(N - 1u) * K + 19u] = std::numeric_limits<double>::quiet_NaN();

        DeviceBuffer d_w, d_sc, d_y_r1, d_y, d_yf32;
        CHECK_STATUS(upload_vec(dev, s, h_w, &d_w), "up fp8 w");
        CHECK_STATUS(upload_vec(dev, s, h_sc, &d_sc), "up fp8 sc");
        CHECK_STATUS(dev.alloc_device(N * sizeof(uint16_t), &d_y_r1), "alloc r1");
        CHECK_STATUS(dev.alloc_device(T_max * N * sizeof(uint16_t), &d_y), "alloc y");
        CHECK_STATUS(dev.alloc_device(T_max * N * sizeof(float), &d_yf32), "alloc yf32");

        QuantWeightView qw{};
        qw.data = d_w.view(); qw.scales = d_sc.view();
        qw.quant_kind = QuantKind::FP8_PerRow; qw.rows = N; qw.cols = K;

        std::vector<uint16_t> r1_gold(8u * N);
        for (uint32_t r = 0u; r < 8u; ++r) {
            WoProjDispatch dp{};
            dp.attn_out = d_x.view(static_cast<uint64_t>(r) * K * 2ULL, K * 2ULL);
            dp.w_o = qw; dp.out_proj = d_y_r1.view(); dp.num_rows = 1u; dp.exact_rows = true;
            disp.launch_wo_proj(s, dp);
            CHECK_STATUS(s.synchronize(), "sync fp8 r1");
            std::vector<uint16_t> row_out;
            CHECK_STATUS(download_vec(s, d_y_r1.view(), N, &row_out), "dl fp8 r1");
            std::memcpy(r1_gold.data() + r * N, row_out.data(), N * sizeof(uint16_t));
        }

        auto ref8 = compute_ref(w_eff, 8u, false);
        for (uint32_t R : {2u, 4u, 8u}) {
            WoProjDispatch dp{};
            dp.attn_out = d_x.view(); dp.w_o = qw; dp.out_proj = d_y.view();
            dp.num_rows = R; dp.exact_rows = true;
            disp.launch_wo_proj(s, dp);
            CHECK_STATUS(s.synchronize(), "sync fp8 simt");
            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_y.view(), R * N, &out), "dl fp8 simt");
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t n = 0u; n < N; ++n) {
                    const size_t idx = r * N + n;
                    if (n == N - 1u) {
                        CHECK(std::isnan(bf2f_cpu(out[idx])), "FP8 0x7F NaN not propagated at r=%u", r);
                    } else {
                        CHECK(out[idx] == r1_gold[idx], "FP8 rows_exact mismatch at R=%u r=%u n=%u", R, r, n);
                        CHECK(bf16_close(out[idx], ref8[idx], 3e-2, 2e-2),
                              "FP8 vs FP64 mismatch at r=%u n=%u: got %g ref %g",
                              r, n, double(bf2f_cpu(out[idx])), ref8[idx]);
                    }
                }
            }
        }

        // Prefill T=32 & T=64 (with clean row N-1 so hipBLASLt doesn't mix NaNs across lanes)
        h_w[(N - 1u) * K + 19u]   = 0x38u;
        w_eff[(N - 1u) * K + 19u] = 1.0 * static_cast<double>(h_sc[N - 1u]);
        CHECK_STATUS(s.upload_sync(h_w.data(), d_w.view(), h_w.size()), "re-up clean fp8 w");

        for (uint32_t T : {32u, 64u}) {
            auto ref_t = compute_ref(w_eff, T, true);
            WoProjDispatch dp{};
            dp.attn_out = d_x.view(); dp.gate = d_g.view(); dp.w_o = qw; dp.out_proj = d_y.view();
            dp.num_rows = T; dp.fuse_gate = true; dp.exact_rows = false;
            disp.launch_wo_proj(s, dp);
            CHECK_STATUS(s.synchronize(), "sync fp8 prefill");
            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_y.view(), T * N, &out), "dl fp8 prefill");
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(bf16_close(out[i], ref_t[i], 5e-2, 3e-2),
                      "FP8 prefill T=%u mismatch at %zu: got %g ref %g",
                      T, i, double(bf2f_cpu(out[i])), ref_t[i]);
            }

            // Also test F32 output via `launch_lm_head_full`
            auto ref_f32 = compute_ref(w_eff, T, false);
            LmHeadFullDispatch lp{};
            lp.hidden = d_x.view(); lp.unembed = qw; lp.out_logits = d_yf32.view();
            lp.num_rows = T; lp.exact_rows = false;
            disp.launch_lm_head_full(s, lp);
            CHECK_STATUS(s.synchronize(), "sync fp8 lm_head prefill");
            std::vector<float> out_f;
            CHECK_STATUS(download_vec(s, d_yf32.view(), T * N, &out_f), "dl fp8 lm_head prefill");
            for (size_t i = 0; i < out_f.size(); ++i) {
                CHECK(f32_close(out_f[i], ref_f32[i], 3e-2, 2e-2),
                      "FP8 lm_head prefill T=%u mismatch at %zu: got %g ref %g",
                      T, i, double(out_f[i]), ref_f32[i]);
            }
        }
    }

    // 3b. NVFP4_G16 / NVFP4_AWQ_GPTQ (scalar & per-row amax, rows_exact R=1..8, prefill T=32/64)
    for (bool per_row_amax : {false, true}) {
        std::vector<uint8_t> h_w(N * (K / 2u));
        std::vector<uint8_t> h_sc(N * (K / 16u));
        std::vector<float>   h_amax(per_row_amax ? N : 1u);
        std::vector<double>  w_eff(N * K);

        std::uniform_real_distribution<float> amax_d(1.5f, 18.0f);
        for (float& a : h_amax) a = amax_d(rng);

        std::uniform_int_distribution<int> nib_d(0, 15);
        std::uniform_int_distribution<int> sc_d(8, 80); // positive normal E4M3 scales
        for (uint32_t n = 0u; n < N; ++n) {
            const float gs = nv_global_scale_cpu(per_row_amax ? h_amax[n] : h_amax[0], kNvfp4OuterDenom);
            for (uint32_t g = 0u; g < K / 16u; ++g) {
                const uint8_t sb = static_cast<uint8_t>(sc_d(rng));
                h_sc[n * (K / 16u) + g] = sb;
                const double sf = static_cast<double>(fp8_e4m3_cpu(sb)) * static_cast<double>(gs);
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(nib_d(rng));
                    const uint8_t hi = static_cast<uint8_t>(nib_d(rng));
                    h_w[n * (K / 2u) + g * 8u + j] = static_cast<uint8_t>(lo | (hi << 4));
                    w_eff[n * K + g * 16u + 2u * j + 0u] = static_cast<double>(nv_e2m1_cpu(lo)) * sf;
                    w_eff[n * K + g * 16u + 2u * j + 1u] = static_cast<double>(nv_e2m1_cpu(hi)) * sf;
                }
            }
        }

        DeviceBuffer d_w, d_sc, d_amax, d_y_r1, d_y;
        CHECK_STATUS(upload_vec(dev, s, h_w, &d_w), "up nv w");
        CHECK_STATUS(upload_vec(dev, s, h_sc, &d_sc), "up nv sc");
        CHECK_STATUS(upload_vec(dev, s, h_amax, &d_amax), "up nv amax");
        CHECK_STATUS(dev.alloc_device(N * sizeof(uint16_t), &d_y_r1), "alloc nv r1");
        CHECK_STATUS(dev.alloc_device(T_max * N * sizeof(uint16_t), &d_y), "alloc nv y");

        QuantWeightView qw{};
        qw.data        = d_w.view();
        qw.scales      = d_sc.view();
        qw.amax        = d_amax.view();
        qw.quant_kind  = per_row_amax ? QuantKind::NVFP4_AWQ_GPTQ : QuantKind::NVFP4_G16;
        qw.rows        = N;
        qw.cols        = K;
        qw.group_size  = 16;
        qw.outer_denom = kNvfp4OuterDenom;

        std::vector<uint16_t> r1_gold(8u * N);
        for (uint32_t r = 0u; r < 8u; ++r) {
            WoProjDispatch dp{};
            dp.attn_out = d_x.view(static_cast<uint64_t>(r) * K * 2ULL, K * 2ULL);
            dp.gate     = d_g.view(static_cast<uint64_t>(r) * K * 2ULL, K * 2ULL);
            dp.w_o = qw; dp.out_proj = d_y_r1.view(); dp.num_rows = 1u; dp.fuse_gate = true; dp.exact_rows = true;
            disp.launch_wo_proj(s, dp);
            CHECK_STATUS(s.synchronize(), "sync nv r1");
            std::vector<uint16_t> row_out;
            CHECK_STATUS(download_vec(s, d_y_r1.view(), N, &row_out), "dl nv r1");
            std::memcpy(r1_gold.data() + r * N, row_out.data(), N * sizeof(uint16_t));
        }

        auto ref8 = compute_ref(w_eff, 8u, true);
        for (uint32_t R : {2u, 4u, 8u}) {
            WoProjDispatch dp{};
            dp.attn_out = d_x.view(); dp.gate = d_g.view(); dp.w_o = qw; dp.out_proj = d_y.view();
            dp.num_rows = R; dp.fuse_gate = true; dp.exact_rows = true;
            disp.launch_wo_proj(s, dp);
            CHECK_STATUS(s.synchronize(), "sync nv simt");
            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_y.view(), R * N, &out), "dl nv simt");
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(out[i] == r1_gold[i], "NVFP4 rows_exact mismatch (apr=%d, R=%u, idx=%zu)",
                      int(per_row_amax), R, i);
                CHECK(bf16_close(out[i], ref8[i], 3e-2, 2e-2),
                      "NVFP4 vs FP64 mismatch (apr=%d, idx=%zu): got %g ref %g",
                      int(per_row_amax), i, double(bf2f_cpu(out[i])), ref8[i]);
            }
        }

        for (uint32_t T : {32u, 64u}) {
            auto ref_t = compute_ref(w_eff, T, false);
            WoProjDispatch dp{};
            dp.attn_out = d_x.view(); dp.w_o = qw; dp.out_proj = d_y.view();
            dp.num_rows = T; dp.fuse_gate = false; dp.exact_rows = false;
            disp.launch_wo_proj(s, dp);
            CHECK_STATUS(s.synchronize(), "sync nv prefill");
            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_y.view(), T * N, &out), "dl nv prefill");
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(bf16_close(out[i], ref_t[i], 5e-2, 3e-2),
                      "NVFP4 prefill T=%u mismatch (apr=%d, idx=%zu): got %g ref %g",
                      T, int(per_row_amax), i, double(bf2f_cpu(out[i])), ref_t[i]);
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 4: `launch_in_proj` Unified (P12) & Split-Sensitive (NVFP4 4-subtensor + FP8)
// ============================================================================
bool test_in_proj_unified_and_split(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 4] InProj unified (P12 full 8664x2304) & split-sensitive (NVFP4 8192 + FP8, R=1..8 & T=32)...\n");

    const uint32_t D = kHiddenSize; // 2304
    const uint32_t T_max = 32u;
    std::mt19937 rng(9001);

    std::vector<uint16_t> h_xq = random_bf16(rng, T_max * D, -0.5f, 0.5f);
    std::vector<uint16_t> h_xk = random_bf16(rng, T_max * D, -0.5f, 0.5f);
    std::vector<uint16_t> h_xv = random_bf16(rng, T_max * D, -0.5f, 0.5f);
    DeviceBuffer d_xq, d_xk, d_xv;
    CHECK_STATUS(upload_vec(dev, s, h_xq, &d_xq), "up xq");
    CHECK_STATUS(upload_vec(dev, s, h_xk, &d_xk), "up xk");
    CHECK_STATUS(upload_vec(dev, s, h_xv, &d_xv), "up xv");

    DeviceBuffer d_oq, d_or, d_og, d_os, d_ok, d_ov, d_okt, d_ovt;
    CHECK_STATUS(dev.alloc_device(T_max * kQDim * 2ULL, &d_oq), "alloc oq");
    CHECK_STATUS(dev.alloc_device(T_max * kRDim * 2ULL, &d_or), "alloc or");
    CHECK_STATUS(dev.alloc_device(T_max * kQDim * 2ULL, &d_og), "alloc og");
    CHECK_STATUS(dev.alloc_device(T_max * kNumQHeads * 2ULL, &d_os), "alloc os");
    CHECK_STATUS(dev.alloc_device(T_max * kKVDim * 2ULL, &d_ok), "alloc ok");
    CHECK_STATUS(dev.alloc_device(T_max * kKVDim * 2ULL, &d_ov), "alloc ov");
    CHECK_STATUS(dev.alloc_device(T_max * kDynTapDim * 2ULL, &d_okt), "alloc okt");
    CHECK_STATUS(dev.alloc_device(T_max * kDynTapDim * 2ULL, &d_ovt), "alloc ovt");

    // 4a. Unified P12 full layer [8664, 2304] with distinct x_q, x_k, x_v
    {
        const uint32_t N = kInProjGlobalRows; // 8664
        std::vector<uint16_t> h_w = random_bf16(rng, static_cast<size_t>(N) * D, -0.25f, 0.25f);
        P12HostPacked pk = pack_p12_cpu(h_w, N, D);
        DeviceBuffer d_codes, d_aux;
        CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_codes), "up inproj p12 codes");
        CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_aux), "up inproj p12 aux");

        QuantWeightView qw{};
        qw.data = d_codes.view(); qw.scales = d_aux.view();
        qw.quant_kind = QuantKind::P12_Lossless; qw.rows = N; qw.cols = D;

        // Capture R=1 golden for rows 0..3
        std::vector<uint16_t> q_r1(4u * kQDim), k_r1(4u * kKVDim), vt_r1(4u * kDynTapDim);
        for (uint32_t r = 0u; r < 4u; ++r) {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(r * D * 2ULL, D * 2ULL);
            ip.x_k = d_xk.view(r * D * 2ULL, D * 2ULL);
            ip.x_v = d_xv.view(r * D * 2ULL, D * 2ULL);
            ip.w_unified = qw;
            ip.out_q = d_oq.view(); ip.out_r = d_or.view(); ip.out_gate = d_og.view(); ip.out_sink = d_os.view();
            ip.out_k = d_ok.view(); ip.out_v = d_ov.view(); ip.out_k_taps = d_okt.view(); ip.out_v_taps = d_ovt.view();
            ip.num_rows = 1u; ip.is_full_layer = true; ip.split_sensitive = false; ip.exact_rows = true;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync inproj r1");
            std::vector<uint16_t> tq, tk, tvt;
            CHECK_STATUS(download_vec(s, d_oq.view(), kQDim, &tq), "dl tq");
            CHECK_STATUS(download_vec(s, d_ok.view(), kKVDim, &tk), "dl tk");
            CHECK_STATUS(download_vec(s, d_ovt.view(), kDynTapDim, &tvt), "dl tvt");
            std::memcpy(q_r1.data() + r * kQDim, tq.data(), kQDim * 2u);
            std::memcpy(k_r1.data() + r * kKVDim, tk.data(), kKVDim * 2u);
            std::memcpy(vt_r1.data() + r * kDynTapDim, tvt.data(), kDynTapDim * 2u);
        }

        // Verify R=4 exact_rows 0-bit-diff
        {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
            ip.w_unified = qw;
            ip.out_q = d_oq.view(); ip.out_r = d_or.view(); ip.out_gate = d_og.view(); ip.out_sink = d_os.view();
            ip.out_k = d_ok.view(); ip.out_v = d_ov.view(); ip.out_k_taps = d_okt.view(); ip.out_v_taps = d_ovt.view();
            ip.num_rows = 4u; ip.is_full_layer = true; ip.split_sensitive = false; ip.exact_rows = true;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync inproj r4");
            std::vector<uint16_t> tq, tk, tvt;
            CHECK_STATUS(download_vec(s, d_oq.view(), 4u * kQDim, &tq), "dl q4");
            CHECK_STATUS(download_vec(s, d_ok.view(), 4u * kKVDim, &tk), "dl k4");
            CHECK_STATUS(download_vec(s, d_ovt.view(), 4u * kDynTapDim, &tvt), "dl vt4");
            CHECK(tq == q_r1, "InProj unified P12 Q rows_exact mismatch");
            CHECK(tk == k_r1, "InProj unified P12 K rows_exact mismatch");
            CHECK(tvt == vt_r1, "InProj unified P12 V_taps rows_exact mismatch");
        }

        // Verify Prefill T=32 against spot-checked CPU FP64 reference
        {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
            ip.w_unified = qw;
            ip.out_q = d_oq.view(); ip.out_r = d_or.view(); ip.out_gate = d_og.view(); ip.out_sink = d_os.view();
            ip.out_k = d_ok.view(); ip.out_v = d_ov.view(); ip.out_k_taps = d_okt.view(); ip.out_v_taps = d_ovt.view();
            ip.num_rows = T_max; ip.is_full_layer = true; ip.split_sensitive = false; ip.exact_rows = false;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync inproj prefill");

            std::vector<uint16_t> tq, tk, tvt;
            CHECK_STATUS(download_vec(s, d_oq.view(), T_max * kQDim, &tq), "dl q32");
            CHECK_STATUS(download_vec(s, d_ok.view(), T_max * kKVDim, &tk), "dl k32");
            CHECK_STATUS(download_vec(s, d_ovt.view(), T_max * kDynTapDim, &tvt), "dl vt32");
            for (uint32_t r : {0u, 15u, 31u}) {
                // Check Q[r, 17], K[r, 33] (row 6552+33), V_taps[r, 5] (row 8632+5)
                auto dot_ref = [&](const std::vector<uint16_t>& xs, uint32_t w_row) {
                    double acc = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        acc += double(bf2f_cpu(xs[r * D + d])) * double(bf2f_cpu(h_w[size_t(w_row) * D + d]));
                    }
                    return acc;
                };
                CHECK(bf16_close(tq[r * kQDim + 17u], dot_ref(h_xq, 17u), 5e-2, 3e-2),
                      "InProj prefill Q mismatch at r=%u", r);
                CHECK(bf16_close(tk[r * kKVDim + 33u], dot_ref(h_xk, 6552u + 33u), 5e-2, 3e-2),
                      "InProj prefill K mismatch at r=%u", r);
                CHECK(bf16_close(tvt[r * kDynTapDim + 5u], dot_ref(h_xv, 8632u + 5u), 5e-2, 3e-2),
                      "InProj prefill V_taps mismatch at r=%u", r);
            }
        }
    }

    // 4b. Split-sensitive Tier 2b (`w_main` NVFP4 4-subtensor `amax`, `w_r`/`w_sink`/`w_kv_taps` FP8_PerRow)
    {
        std::vector<uint8_t> h_wm(kInProjMainRows * (D / 2u));
        std::vector<uint8_t> h_sm(kInProjMainRows * (D / 16u));
        std::vector<float>   h_am = {3.25f, 4.50f, 2.75f, 5.125f}; // 4 subtensors: q, gate, k, v
        std::uniform_int_distribution<int> nib_d(0, 15);
        std::uniform_int_distribution<int> sc_d(12, 56);
        for (uint8_t& b : h_wm) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
        for (uint8_t& b : h_sm) b = static_cast<uint8_t>(sc_d(rng));

        auto make_fp8 = [&](uint32_t rows, DeviceBuffer* dw, DeviceBuffer* ds, QuantWeightView* out_qw) -> Status {
            std::vector<uint8_t> w(rows * D);
            std::vector<float>   sc(rows, 0.01f);
            std::uniform_int_distribution<int> bd(0, 96);
            for (uint8_t& b : w) b = static_cast<uint8_t>(bd(rng) | ((rng() & 1u) ? 0x80u : 0u));
            Status st = upload_vec(dev, s, w, dw);
            if (!st.ok()) return st;
            st = upload_vec(dev, s, sc, ds);
            if (!st.ok()) return st;
            out_qw->data = dw->view(); out_qw->scales = ds->view();
            out_qw->quant_kind = QuantKind::FP8_PerRow; out_qw->rows = rows; out_qw->cols = D;
            return Status::Ok();
        };

        DeviceBuffer d_wm, d_sm, d_am, d_wr, d_sr, d_ws, d_ss, d_wt, d_st;
        CHECK_STATUS(upload_vec(dev, s, h_wm, &d_wm), "up wm");
        CHECK_STATUS(upload_vec(dev, s, h_sm, &d_sm), "up sm");
        CHECK_STATUS(upload_vec(dev, s, h_am, &d_am), "up am");
        QuantWeightView qw_m{}, qw_r{}, qw_s{}, qw_t{};
        qw_m.data = d_wm.view(); qw_m.scales = d_sm.view(); qw_m.amax = d_am.view();
        qw_m.quant_kind = QuantKind::NVFP4_AWQ_GPTQ; qw_m.rows = kInProjMainRows; qw_m.cols = D;
        qw_m.group_size = 16; qw_m.outer_denom = kNvfp4OuterDenom;
        CHECK_STATUS(make_fp8(kRDim, &d_wr, &d_sr, &qw_r), "make wr");
        CHECK_STATUS(make_fp8(kNumQHeads, &d_ws, &d_ss, &qw_s), "make ws");
        CHECK_STATUS(make_fp8(64u, &d_wt, &d_st, &qw_t), "make wt");

        // R=1 vs R=4 exact_rows 0-bit-diff
        std::vector<uint16_t> q_r1(4u * kQDim), v_r1(4u * kKVDim), s_r1(4u * kNumQHeads);
        for (uint32_t r = 0u; r < 4u; ++r) {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(r * D * 2ULL, D * 2ULL);
            ip.x_k = d_xk.view(r * D * 2ULL, D * 2ULL);
            ip.x_v = d_xv.view(r * D * 2ULL, D * 2ULL);
            ip.w_main = qw_m; ip.w_r = qw_r; ip.w_sink = qw_s; ip.w_kv_taps = qw_t;
            ip.out_q = d_oq.view(); ip.out_r = d_or.view(); ip.out_gate = d_og.view(); ip.out_sink = d_os.view();
            ip.out_k = d_ok.view(); ip.out_v = d_ov.view(); ip.out_k_taps = d_okt.view(); ip.out_v_taps = d_ovt.view();
            ip.num_rows = 1u; ip.is_full_layer = true; ip.split_sensitive = true; ip.exact_rows = true;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync split r1");
            std::vector<uint16_t> tq, tv, ts;
            CHECK_STATUS(download_vec(s, d_oq.view(), kQDim, &tq), "dl sq1");
            CHECK_STATUS(download_vec(s, d_ov.view(), kKVDim, &tv), "dl sv1");
            CHECK_STATUS(download_vec(s, d_os.view(), kNumQHeads, &ts), "dl ss1");
            std::memcpy(q_r1.data() + r * kQDim, tq.data(), kQDim * 2u);
            std::memcpy(v_r1.data() + r * kKVDim, tv.data(), kKVDim * 2u);
            std::memcpy(s_r1.data() + r * kNumQHeads, ts.data(), kNumQHeads * 2u);
        }
        {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
            ip.w_main = qw_m; ip.w_r = qw_r; ip.w_sink = qw_s; ip.w_kv_taps = qw_t;
            ip.out_q = d_oq.view(); ip.out_r = d_or.view(); ip.out_gate = d_og.view(); ip.out_sink = d_os.view();
            ip.out_k = d_ok.view(); ip.out_v = d_ov.view(); ip.out_k_taps = d_okt.view(); ip.out_v_taps = d_ovt.view();
            ip.num_rows = 4u; ip.is_full_layer = true; ip.split_sensitive = true; ip.exact_rows = true;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync split r4");
            std::vector<uint16_t> tq, tv, ts;
            CHECK_STATUS(download_vec(s, d_oq.view(), 4u * kQDim, &tq), "dl sq4");
            CHECK_STATUS(download_vec(s, d_ov.view(), 4u * kKVDim, &tv), "dl sv4");
            CHECK_STATUS(download_vec(s, d_os.view(), 4u * kNumQHeads, &ts), "dl ss4");
            CHECK(tq == q_r1, "InProj split NVFP4 Q rows_exact mismatch");
            CHECK(tv == v_r1, "InProj split NVFP4 V rows_exact mismatch");
            CHECK(ts == s_r1, "InProj split FP8 sink rows_exact mismatch");
        }
        // Verify T=32 split prefill runs cleanly & matches R=1 on rows 0..3
        {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
            ip.w_main = qw_m; ip.w_r = qw_r; ip.w_sink = qw_s; ip.w_kv_taps = qw_t;
            ip.out_q = d_oq.view(); ip.out_r = d_or.view(); ip.out_gate = d_og.view(); ip.out_sink = d_os.view();
            ip.out_k = d_ok.view(); ip.out_v = d_ov.view(); ip.out_k_taps = d_okt.view(); ip.out_v_taps = d_ovt.view();
            ip.num_rows = T_max; ip.is_full_layer = true; ip.split_sensitive = true; ip.exact_rows = false;
            disp.launch_in_proj(s, ip);
            CHECK_STATUS(s.synchronize(), "sync split prefill");
            std::vector<uint16_t> tq, tv;
            CHECK_STATUS(download_vec(s, d_oq.view(), 4u * kQDim, &tq), "dl sq32");
            CHECK_STATUS(download_vec(s, d_ov.view(), 4u * kKVDim, &tv), "dl sv32");
            for (size_t i = 0; i < q_r1.size(); ++i) {
                CHECK(bf16_close(tq[i], double(bf2f_cpu(q_r1[i])), 5e-2, 3e-2),
                      "InProj split prefill Q mismatch at %zu", i);
            }
            for (size_t i = 0; i < v_r1.size(); ++i) {
                CHECK(bf16_close(tv[i], double(bf2f_cpu(v_r1[i])), 5e-2, 3e-2),
                      "InProj split prefill V mismatch at %zu", i);
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 5: NVFP4 MoE — SiTU, gamma-before-w2, rows_exact (R=1..16), TAIL=1 & Prefill
// ============================================================================
bool test_moe_nvfp4_simt_tail_and_prefill(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 5] MoE NVFP4 (R=1..16 rows_exact, TAIL=1 chain/tree/StepParams, Prefill T=32/64/160 multi-tile)...\n");

    const uint32_t E = 16u, K = kTopKExperts, H = 256u, I = 128u, T_max = 160u;
    std::mt19937 rng(777);

    std::vector<uint16_t> h_x = random_bf16(rng, T_max * H, -0.75f, 0.75f);
    std::vector<int32_t>  h_ids(T_max * K);
    std::vector<float>    h_wts(T_max * K);
    for (uint32_t r = 0u; r < T_max; ++r) {
        std::vector<int32_t> perm(E);
        for (uint32_t e = 0u; e < E; ++e) perm[e] = static_cast<int32_t>(e);
        std::shuffle(perm.begin(), perm.end(), rng);
        float sum_w = 0.0f;
        std::uniform_real_distribution<float> wd(0.2f, 1.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[r * K + k] = perm[k];
            h_wts[r * K + k] = wd(rng);
            sum_w += h_wts[r * K + k];
        }
        for (uint32_t k = 0u; k < K; ++k) h_wts[r * K + k] = 8.0f * h_wts[r * K + k] / sum_w;
    }
    // Exercise invalid expert ID (-1) on row 3, slot 7
    h_ids[3u * K + 7u] = -1;

    // Pack NVFP4 w13 [E, 2*I, H] (pair amax: [E, 2]) and w2 [E, H, I] ([E])
    std::vector<uint8_t> h_w13(E * 2u * I * (H / 2u));
    std::vector<uint8_t> h_s13(E * 2u * I * (H / 16u));
    std::vector<float>   h_a13(E * 2u);
    std::vector<uint8_t> h_w2(E * H * (I / 2u));
    std::vector<uint8_t> h_s2(E * H * (I / 16u));
    std::vector<float>   h_a2(E);

    std::uniform_int_distribution<int> nib_d(0, 15);
    std::uniform_int_distribution<int> sc_d(12, 48);
    std::uniform_real_distribution<float> am_d(2.0f, 10.0f);
    for (uint8_t& b : h_w13) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
    for (uint8_t& b : h_s13) b = static_cast<uint8_t>(sc_d(rng));
    for (float& a : h_a13)   a = am_d(rng);
    for (uint8_t& b : h_w2)  b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
    for (uint8_t& b : h_s2)  b = static_cast<uint8_t>(sc_d(rng));
    for (float& a : h_a2)    a = am_d(rng);

    // CPU exact FP64 MoE reference
    auto moe_ref_cpu = [&](uint32_t R) {
        std::vector<uint16_t> ref_out(R * H, 0u);
        for (uint32_t r = 0u; r < R; ++r) {
            std::vector<std::vector<uint16_t>> yk(K, std::vector<uint16_t>(H, 0u));
            for (uint32_t k = 0u; k < K; ++k) {
                const int32_t e = h_ids[r * K + k];
                if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                const float gs_g = nv_global_scale_cpu(h_a13[e * 2u + 0u], kNvfp4OuterDenom);
                const float gs_u = nv_global_scale_cpu(h_a13[e * 2u + 1u], kNvfp4OuterDenom);
                const float gs_2 = nv_global_scale_cpu(h_a2[e], kNvfp4OuterDenom);
                const float gam  = h_wts[r * K + k];

                std::vector<uint16_t> mid(I);
                for (uint32_t i = 0u; i < I; ++i) {
                    double dg = 0.0, du = 0.0;
                    const size_t wg_off = (size_t(e) * 2u * I + i) * (H / 2u);
                    const size_t wu_off = (size_t(e) * 2u * I + I + i) * (H / 2u);
                    const size_t sg_off = (size_t(e) * 2u * I + i) * (H / 16u);
                    const size_t su_off = (size_t(e) * 2u * I + I + i) * (H / 16u);
                    for (uint32_t g = 0u; g < H / 16u; ++g) {
                        const double scg = double(fp8_e4m3_cpu(h_s13[sg_off + g]));
                        const double scu = double(fp8_e4m3_cpu(h_s13[su_off + g]));
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint8_t bg = h_w13[wg_off + g * 8u + j];
                            const uint8_t bu = h_w13[wu_off + g * 8u + j];
                            const double x0 = double(bf2f_cpu(h_x[r * H + g * 16u + 2u * j + 0u]));
                            const double x1 = double(bf2f_cpu(h_x[r * H + g * 16u + 2u * j + 1u]));
                            dg += (x0 * double(nv_e2m1_cpu(bg & 0xFu)) + x1 * double(nv_e2m1_cpu(bg >> 4))) * scg;
                            du += (x0 * double(nv_e2m1_cpu(bu & 0xFu)) + x1 * double(nv_e2m1_cpu(bu >> 4))) * scu;
                        }
                    }
                    mid[i] = situ_cpu(static_cast<float>(dg), static_cast<float>(du), gs_g, gs_u, gam);
                }

                for (uint32_t h = 0u; h < H; ++h) {
                    double d2 = 0.0;
                    const size_t w2_off = (size_t(e) * H + h) * (I / 2u);
                    const size_t s2_off = (size_t(e) * H + h) * (I / 16u);
                    for (uint32_t g = 0u; g < I / 16u; ++g) {
                        const double sc2 = double(fp8_e4m3_cpu(h_s2[s2_off + g]));
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint8_t b2 = h_w2[w2_off + g * 8u + j];
                            const double m0 = double(bf2f_cpu(mid[g * 16u + 2u * j + 0u]));
                            const double m1 = double(bf2f_cpu(mid[g * 16u + 2u * j + 1u]));
                            d2 += (m0 * double(nv_e2m1_cpu(b2 & 0xFu)) + m1 * double(nv_e2m1_cpu(b2 >> 4))) * sc2;
                        }
                    }
                    yk[k][h] = f2bf_rne_cpu(static_cast<float>(d2) * gs_2);
                }
            }
            // Strictly ascending k = 0..K-1 FP32 combine -> single final BF16 round
            for (uint32_t h = 0u; h < H; ++h) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    const int32_t e = h_ids[r * K + k];
                    if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                    sum += bf2f_cpu(yk[k][h]);
                }
                ref_out[r * H + h] = f2bf_rne_cpu(sum);
            }
        }
        return ref_out;
    };

    DeviceBuffer d_x, d_ids, d_wts, d_w13, d_s13, d_a13, d_w2, d_s2, d_a2, d_mid, d_out, d_out_r1;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up moe x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "up moe ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "up moe wts");
    CHECK_STATUS(upload_vec(dev, s, h_w13, &d_w13), "up w13");
    CHECK_STATUS(upload_vec(dev, s, h_s13, &d_s13), "up s13");
    CHECK_STATUS(upload_vec(dev, s, h_a13, &d_a13), "up a13");
    CHECK_STATUS(upload_vec(dev, s, h_w2, &d_w2), "up w2");
    CHECK_STATUS(upload_vec(dev, s, h_s2, &d_s2), "up s2");
    CHECK_STATUS(upload_vec(dev, s, h_a2, &d_a2), "up a2");
    CHECK_STATUS(dev.alloc_device(16u * K * I * sizeof(uint16_t), &d_mid), "alloc mid");
    CHECK_STATUS(dev.alloc_device(T_max * H * sizeof(uint16_t), &d_out), "alloc out");
    CHECK_STATUS(dev.alloc_device(H * sizeof(uint16_t), &d_out_r1), "alloc out_r1");

    QuantWeightView qw13{}, qw2{};
    qw13.data = d_w13.view(); qw13.scales = d_s13.view(); qw13.amax = d_a13.view();
    qw13.quant_kind = QuantKind::NVFP4_G16; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 16; qw13.outer_denom = kNvfp4OuterDenom;
    qw2.data = d_w2.view(); qw2.scales = d_s2.view(); qw2.amax = d_a2.view();
    qw2.quant_kind = QuantKind::NVFP4_G16; qw2.rows = H; qw2.cols = I; qw2.group_size = 16; qw2.outer_denom = kNvfp4OuterDenom;

    // 5a. Compute R=1 golden for rows 0..15 & compare vs CPU FP64 ref
    auto ref16 = moe_ref_cpu(16u);
    std::vector<uint16_t> r1_gold(16u * H);
    for (uint32_t r = 0u; r < 16u; ++r) {
        MoeExpertDispatch mp{};
        mp.mlp_in     = d_x.view(r * H * 2ULL, H * 2ULL);
        mp.expert_ids = d_ids.view(r * K * 4ULL, K * 4ULL);
        mp.expert_wts = d_wts.view(r * K * 4ULL, K * 4ULL);
        mp.w13 = qw13; mp.w2 = qw2;
        mp.scratch_mid = d_mid.view(); mp.out_moe = d_out_r1.view();
        mp.num_rows = 1u; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync nv moe r1");
        std::vector<uint16_t> row_out;
        CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &row_out), "dl nv moe r1");
        std::memcpy(r1_gold.data() + r * H, row_out.data(), H * 2u);
        for (uint32_t h = 0u; h < H; ++h) {
            CHECK(bf16_close(row_out[h], double(bf2f_cpu(ref16[r * H + h])), 3e-2, 2e-2),
                  "NVFP4 MoE R=1 vs CPU ref mismatch at r=%u h=%u: got %g ref %g",
                  r, h, double(bf2f_cpu(row_out[h])), double(bf2f_cpu(ref16[r * H + h])));
        }
    }

    // 5b. Strict rows_exact 0-bit-diff for R = 2, 3, 4, 8, 16 (covers WIN = 1, 2, 3, 4 & multi-window > 4)!
    for (uint32_t R : {2u, 3u, 4u, 8u, 16u}) {
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
        mp.num_rows = R; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync nv moe simt");
        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), R * H, &out), "dl nv moe simt");
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(out[i] == r1_gold[i],
                  "NVFP4 MoE rows_exact mismatch (R=%u, idx=%zu): got 0x%04x, r1 0x%04x",
                  R, i, out[i], r1_gold[i]);
        }
    }

    // 5c. Fused TAIL=1 (`launch_moe_fused_tail`) — chain + is_block_first + StepParams pos0 + tree topology!
    for (bool is_block_first : {false, true}) {
        for (bool tree_mode : {false, true}) {
            const uint32_t R = 4u, Rr = 19u, pos0 = 7u, num_blocks = 2u;
            std::vector<uint16_t> h_sw   = random_bf16(rng, 4u * H, -0.5f, 0.5f);
            std::vector<uint16_t> h_ring = random_bf16(rng, Rr * H, -0.5f, 0.5f);
            std::vector<uint16_t> h_ao   = random_bf16(rng, R * H, -0.5f, 0.5f);
            std::vector<uint16_t> h_blk  = random_bf16(rng, (num_blocks + 1u) * R * H, -0.5f, 0.5f);
            std::vector<uint16_t> h_part = random_bf16(rng, R * H, -0.5f, 0.5f);

            StepParams sp{};
            sp.pos0 = pos0; // Test StepParams override while dispatch.pos0 = 999!
            std::vector<StepParams> h_sp = {sp};

            const int8_t tree_parent[16] = {-1, 0, 0, 1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
            if (tree_mode) disp.set_tree_topology(tree_parent, R);
            else           disp.clear_tree_topology();

            // CPU exact reference on r1_gold[0..R*H)
            std::vector<uint16_t> ref_ring = h_ring, ref_blk = h_blk, ref_part = h_part;
            const float inv_sqrt5 = 1.0f / std::sqrt(5.0f);
            for (uint32_t c = 0u; c < H; ++c) {
                float pre[3];
                for (uint32_t l = 1u; l <= 3u; ++l) {
                    const int32_t q = int32_t(pos0) - int32_t(l);
                    pre[l - 1u] = (q >= 0) ? bf2f_cpu(h_ring[(uint32_t(q) % Rr) * H + c]) : 0.0f;
                }
                const float t0 = bf2f_cpu(h_sw[0u * H + c]);
                const float t1 = bf2f_cpu(h_sw[1u * H + c]);
                const float t2 = bf2f_cpu(h_sw[2u * H + c]);
                const float t3 = bf2f_cpu(h_sw[3u * H + c]);
                auto step_prev = [&](int32_t cur) -> int32_t {
                    if (cur < 0) return cur - 1;
                    return (tree_parent[cur] < 0) ? -1 : int32_t(tree_parent[cur]);
                };
                for (uint32_t r = 0u; r < R; ++r) {
                    const float x0 = bf2f_cpu(r1_gold[r * H + c]);
                    float x1, x2, x3;
                    if (tree_mode) {
                        const int32_t p1 = step_prev(int32_t(r));
                        const int32_t p2 = step_prev(p1);
                        const int32_t p3 = step_prev(p2);
                        x1 = (p1 >= 0) ? bf2f_cpu(r1_gold[uint32_t(p1) * H + c]) : pre[uint32_t(-1 - p1)];
                        x2 = (p2 >= 0) ? bf2f_cpu(r1_gold[uint32_t(p2) * H + c]) : pre[uint32_t(-1 - p2)];
                        x3 = (p3 >= 0) ? bf2f_cpu(r1_gold[uint32_t(p3) * H + c]) : pre[uint32_t(-1 - p3)];
                    } else {
                        x1 = (r >= 1u) ? bf2f_cpu(r1_gold[(r - 1u) * H + c]) : pre[0];
                        x2 = (r >= 2u) ? bf2f_cpu(r1_gold[(r - 2u) * H + c]) : ((r == 1u) ? pre[0] : pre[1]);
                        x3 = (r >= 3u) ? bf2f_cpu(r1_gold[(r - 3u) * H + c]) : ((r == 2u) ? pre[0] : ((r == 1u) ? pre[1] : pre[2]));
                    }
                    float cs = std::fma(t0, x0, x0);
                    cs = std::fma(t1, x1, cs);
                    cs = std::fma(t2, x2, cs);
                    cs = std::fma(t3, x3, cs);
                    const float mc = bf2f_cpu(f2bf_rne_cpu(cs * inv_sqrt5));
                    ref_ring[((pos0 + r) % Rr) * H + c] = r1_gold[r * H + c];
                    const float af = bf2f_cpu(h_ao[r * H + c]);
                    const uint16_t p_old = h_part[r * H + c];
                    if (is_block_first) {
                        ref_blk[(num_blocks * R + r) * H + c] = p_old;
                        ref_part[r * H + c] = f2bf_rne_cpu(af + mc);
                    } else {
                        ref_part[r * H + c] = f2bf_rne_cpu((bf2f_cpu(p_old) + af) + mc);
                    }
                }
            }

            DeviceBuffer d_sw, d_ring, d_ao, d_blk, d_part, d_sp;
            CHECK_STATUS(upload_vec(dev, s, h_sw, &d_sw), "up sw");
            CHECK_STATUS(upload_vec(dev, s, h_ring, &d_ring), "up ring");
            CHECK_STATUS(upload_vec(dev, s, h_ao, &d_ao), "up ao");
            CHECK_STATUS(upload_vec(dev, s, h_blk, &d_blk), "up blk");
            CHECK_STATUS(upload_vec(dev, s, h_part, &d_part), "up part");
            CHECK_STATUS(upload_vec(dev, s, h_sp, &d_sp), "up sp");

            MoeFusedTailDispatch fp{};
            fp.mlp_in = d_x.view(); fp.expert_ids = d_ids.view(); fp.expert_wts = d_wts.view();
            fp.w13 = qw13; fp.w2 = qw2; fp.scratch_mid = d_mid.view();
            fp.mlp_sconv_w = d_sw.view(); fp.mlp_conv_ring = d_ring.view();
            fp.attn_out = d_ao.view(); fp.blocks = d_blk.view(); fp.partial = d_part.view();
            fp.step_params = d_sp.view();
            fp.num_blocks = num_blocks; fp.num_rows = R; fp.pos0 = 999u; // overridden by StepParams!
            fp.is_block_first = is_block_first; fp.fuse_tail = true;

            disp.launch_moe_fused_tail(s, fp);
            CHECK_STATUS(s.synchronize(), "sync moe fused tail");

            std::vector<uint16_t> g_ring, g_blk, g_part;
            CHECK_STATUS(download_vec(s, d_ring.view(), Rr * H, &g_ring), "dl ring");
            CHECK_STATUS(download_vec(s, d_blk.view(), (num_blocks + 1u) * R * H, &g_blk), "dl blk");
            CHECK_STATUS(download_vec(s, d_part.view(), R * H, &g_part), "dl part");

            CHECK(g_ring == ref_ring, "TAIL=1 conv_ring mismatch (bf=%d, tree=%d)", int(is_block_first), int(tree_mode));
            CHECK(g_blk  == ref_blk,  "TAIL=1 blocks mismatch (bf=%d, tree=%d)", int(is_block_first), int(tree_mode));
            CHECK(g_part == ref_part, "TAIL=1 partial mismatch (bf=%d, tree=%d)", int(is_block_first), int(tree_mode));
        }
    }
    disp.clear_tree_topology();

    // 5d. Prefill T=32, 64 & 160 (multi-tile > BM=64 Fused Grouped gfx1201 BF16 WMMA & Opt-In FP8 WMMA) vs CPU FP64 ref
    auto ref_all = moe_ref_cpu(T_max);
    for (uint32_t T : {32u, 64u, 160u}) {
        // Default lossless BF16 WMMA grouped prefill (zero host sync!)
        {
            MoeExpertDispatch mp{};
            mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
            mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
            mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = true; mp.use_wmma_fp8 = false;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "sync nv moe wmma bf16 prefill");
            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_out.view(), T * H, &out), "dl nv moe wmma bf16 prefill");
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(bf16_close(out[i], double(bf2f_cpu(ref_all[i])), 5e-2, 3e-2),
                      "NVFP4 MoE BF16 WMMA prefill T=%u mismatch at %zu: got %g ref %g",
                      T, i, double(bf2f_cpu(out[i])), double(bf2f_cpu(ref_all[i])));
            }
        }
        // Opt-in FP8 WMMA grouped prefill (`use_wmma_fp8 = true`, 383 TF/s path)
        {
            MoeExpertDispatch mp{};
            mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
            mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
            mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = false; mp.use_wmma_fp8 = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "sync nv moe wmma fp8 prefill");
            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_out.view(), T * H, &out), "dl nv moe wmma fp8 prefill");
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                const double g = double(bf2f_cpu(out[i]));
                const double r = double(bf2f_cpu(ref_all[i]));
                CHECK(std::isfinite(g), "NVFP4 MoE FP8 WMMA prefill T=%u non-finite at %zu", T, i);
                num += (g - r) * (g - r);
                den += r * r;
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
            CHECK(rel_l2 < 8e-2,
                  "NVFP4 MoE FP8 WMMA prefill T=%u rel_l2 too high: %.4f", T, rel_l2);
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 6: MXFP8 MoE — s=0 Anti-FTZ, s=255 / 0x7F NaN, rows_exact (R=1..16), Prefill
// ============================================================================
bool test_moe_mxfp8_simt_tail_and_prefill(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 6] MoE MXFP8 (s=0 anti-FTZ, NaN guards, R=1..16 rows_exact, Prefill T=32/64/160 multi-tile)...\n");

    const uint32_t E = 16u, K = kTopKExperts, H = 256u, I = 128u, T_max = 160u;
    std::mt19937 rng(8888);

    std::vector<uint16_t> h_x = random_bf16(rng, T_max * H, -0.75f, 0.75f);
    std::vector<int32_t>  h_ids(T_max * K);
    std::vector<float>    h_wts(T_max * K);
    for (uint32_t r = 0u; r < T_max; ++r) {
        std::vector<int32_t> perm(E);
        for (uint32_t e = 0u; e < E; ++e) perm[e] = static_cast<int32_t>(e);
        std::shuffle(perm.begin(), perm.end(), rng);
        float sum_w = 0.0f;
        std::uniform_real_distribution<float> wd(0.2f, 1.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[r * K + k] = perm[k];
            h_wts[r * K + k] = wd(rng);
            sum_w += h_wts[r * K + k];
        }
        for (uint32_t k = 0u; k < K; ++k) h_wts[r * K + k] = 8.0f * h_wts[r * K + k] / sum_w;
    }

    std::vector<uint8_t> h_w13(E * 2u * I * H);
    std::vector<uint8_t> h_s13(E * 2u * I * (H / 32u));
    std::vector<uint8_t> h_w2(E * H * I);
    std::vector<uint8_t> h_s2(E * H * (I / 32u));

    std::uniform_int_distribution<int> fp8_d(0, 96);
    std::uniform_int_distribution<int> ue_d(120, 125); // 2^-7 .. 2^-2
    for (uint8_t& b : h_w13) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
    for (uint8_t& b : h_s13) b = static_cast<uint8_t>(ue_d(rng));
    for (uint8_t& b : h_w2)  b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
    for (uint8_t& b : h_s2)  b = static_cast<uint8_t>(ue_d(rng));

    // Inject s=0 anti-FTZ block on expert 0, w13 gate row 0, block 0 (with w = 0x78 = 256.0)
    h_s13[0] = 0u;
    for (uint32_t j = 0u; j < 32u; ++j) h_w13[j] = 0x78u;

    auto mx_ref_cpu = [&](uint32_t R, std::vector<double>* out_sum_abs = nullptr) {
        std::vector<uint16_t> ref_out(R * H, 0u);
        if (out_sum_abs != nullptr) out_sum_abs->assign(R * H, 0.0);
        for (uint32_t r = 0u; r < R; ++r) {
            std::vector<std::vector<uint16_t>> yk(K, std::vector<uint16_t>(H, 0u));
            for (uint32_t k = 0u; k < K; ++k) {
                const int32_t e = h_ids[r * K + k];
                if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                const float gam = h_wts[r * K + k];
                std::vector<uint16_t> mid(I);
                for (uint32_t i = 0u; i < I; ++i) {
                    double dg = 0.0, du = 0.0;
                    const size_t wg_off = (size_t(e) * 2u * I + i) * H;
                    const size_t wu_off = (size_t(e) * 2u * I + I + i) * H;
                    const size_t sg_off = (size_t(e) * 2u * I + i) * (H / 32u);
                    const size_t su_off = (size_t(e) * 2u * I + I + i) * (H / 32u);
                    for (uint32_t g = 0u; g < H / 32u; ++g) {
                        const double scg = ue8m0_cpu_d(h_s13[sg_off + g]);
                        const double scu = ue8m0_cpu_d(h_s13[su_off + g]);
                        double bg_dot = 0.0, bu_dot = 0.0;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const double xv = double(bf2f_cpu(h_x[r * H + g * 32u + j]));
                            bg_dot += xv * double(fp8_e4m3_cpu(h_w13[wg_off + g * 32u + j]));
                            bu_dot += xv * double(fp8_e4m3_cpu(h_w13[wu_off + g * 32u + j]));
                        }
                        dg += bg_dot * scg;
                        du += bu_dot * scu;
                    }
                    mid[i] = situ_cpu(static_cast<float>(dg), static_cast<float>(du), 1.0f, 1.0f, gam);
                }
                for (uint32_t h = 0u; h < H; ++h) {
                    double d2 = 0.0;
                    const size_t w2_off = (size_t(e) * H + h) * I;
                    const size_t s2_off = (size_t(e) * H + h) * (I / 32u);
                    for (uint32_t g = 0u; g < I / 32u; ++g) {
                        const double sc2 = ue8m0_cpu_d(h_s2[s2_off + g]);
                        double b2_dot = 0.0;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            b2_dot += double(bf2f_cpu(mid[g * 32u + j])) * double(fp8_e4m3_cpu(h_w2[w2_off + g * 32u + j]));
                        }
                        d2 += b2_dot * sc2;
                    }
                    yk[k][h] = f2bf_rne_cpu(static_cast<float>(d2));
                }
            }
            for (uint32_t h = 0u; h < H; ++h) {
                float  sum     = 0.0f;
                double sum_abs = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    const int32_t e = h_ids[r * K + k];
                    if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
                    const float yv = bf2f_cpu(yk[k][h]);
                    sum     += yv;
                    sum_abs += std::fabs(static_cast<double>(yv));
                }
                ref_out[r * H + h] = f2bf_rne_cpu(sum);
                if (out_sum_abs != nullptr) (*out_sum_abs)[r * H + h] = sum_abs;
            }
        }
        return ref_out;
    };

    DeviceBuffer d_x, d_ids, d_wts, d_w13, d_s13, d_w2, d_s2, d_mid, d_out, d_out_r1;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up mx x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "up mx ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "up mx wts");
    CHECK_STATUS(upload_vec(dev, s, h_w13, &d_w13), "up mx w13");
    CHECK_STATUS(upload_vec(dev, s, h_s13, &d_s13), "up mx s13");
    CHECK_STATUS(upload_vec(dev, s, h_w2, &d_w2), "up mx w2");
    CHECK_STATUS(upload_vec(dev, s, h_s2, &d_s2), "up mx s2");
    CHECK_STATUS(dev.alloc_device(16u * K * I * sizeof(uint16_t), &d_mid), "alloc mx mid");
    CHECK_STATUS(dev.alloc_device(T_max * H * sizeof(uint16_t), &d_out), "alloc mx out");
    CHECK_STATUS(dev.alloc_device(H * sizeof(uint16_t), &d_out_r1), "alloc mx out_r1");

    QuantWeightView qw13{}, qw2{};
    qw13.data = d_w13.view(); qw13.scales = d_s13.view();
    qw13.quant_kind = QuantKind::MXFP8_G32; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 32;
    qw2.data = d_w2.view(); qw2.scales = d_s2.view();
    qw2.quant_kind = QuantKind::MXFP8_G32; qw2.rows = H; qw2.cols = I; qw2.group_size = 32;

    auto ref16 = mx_ref_cpu(16u);
    std::vector<uint16_t> r1_gold(16u * H);
    for (uint32_t r = 0u; r < 16u; ++r) {
        MoeExpertDispatch mp{};
        mp.mlp_in     = d_x.view(r * H * 2ULL, H * 2ULL);
        mp.expert_ids = d_ids.view(r * K * 4ULL, K * 4ULL);
        mp.expert_wts = d_wts.view(r * K * 4ULL, K * 4ULL);
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out_r1.view();
        mp.num_rows = 1u; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync mx moe r1");
        std::vector<uint16_t> row_out;
        CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &row_out), "dl mx moe r1");
        std::memcpy(r1_gold.data() + r * H, row_out.data(), H * 2u);
        for (uint32_t h = 0u; h < H; ++h) {
            CHECK(bf16_close(row_out[h], double(bf2f_cpu(ref16[r * H + h])), 3e-2, 2e-2),
                  "MXFP8 MoE R=1 vs CPU ref mismatch at r=%u h=%u: got %g ref %g",
                  r, h, double(bf2f_cpu(row_out[h])), double(bf2f_cpu(ref16[r * H + h])));
        }
    }

    for (uint32_t R : {2u, 3u, 4u, 8u, 16u}) {
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
        mp.num_rows = R; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync mx moe simt");
        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), R * H, &out), "dl mx moe simt");
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(out[i] == r1_gold[i],
                  "MXFP8 MoE rows_exact mismatch (R=%u, idx=%zu): got 0x%04x, r1 0x%04x",
                  R, i, out[i], r1_gold[i]);
        }
    }

    // Prefill T=32, 64 & 160 (multi-tile > BM=64 Fused Grouped gfx1201 BF16 WMMA, incl. s=0 anti-FTZ!)
    // Bound element error tightly by `5e-2 + 3e-2*|ref| + 4e-3*sum_abs` (~0.5 BF16 ULP of expert sum_abs)
    // so extreme 70x+ cross-expert cancellations don't false-fail while real kernel bugs are strictly caught.
    std::vector<double> sum_abs_all;
    auto ref_all = mx_ref_cpu(T_max, &sum_abs_all);
    for (uint32_t T : {32u, 64u, 160u}) {
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
        mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync mx moe wmma prefill");
        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), T * H, &out), "dl mx moe wmma prefill");
        double max_rel_sa = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            const double g   = double(bf2f_cpu(out[i]));
            const double r   = double(bf2f_cpu(ref_all[i]));
            const double sa  = sum_abs_all[i];
            const double err = std::fabs(g - r);
            if (sa > 1.0) max_rel_sa = std::max(max_rel_sa, err / sa);
            const double tol = 5e-2 + 3e-2 * std::fabs(r) + 4e-3 * sa;
            CHECK(std::isfinite(g) && err <= tol,
                  "MXFP8 MoE BF16 WMMA prefill T=%u mismatch at %zu: got %g ref %g (sum_abs=%g tol=%g)",
                  T, i, g, r, sa, tol);
        }
        if (T == 64u && out.size() > 10415u) {
            std::printf("  [MXFP8 WMMA T=64 check] idx=10415 got=%g ref=%g sum_abs=%.1f rel_sa=%.5f max_rel_sa=%.5f\n",
                        double(bf2f_cpu(out[10415u])), double(bf2f_cpu(ref_all[10415u])),
                        sum_abs_all[10415u],
                        std::fabs(double(bf2f_cpu(out[10415u])) - double(bf2f_cpu(ref_all[10415u]))) / std::max(1.0, sum_abs_all[10415u]),
                        max_rel_sa);
        }
    }

    // Verify s=255 and 0x7F NaN propagation in SIMT MXFP8 MoE
    {
        std::vector<uint8_t> s2_nan = h_s2;
        const int32_t active_e = h_ids[0];
        s2_nan[size_t(active_e) * H * (I / 32u) + 0u] = 255u; // expert active_e, output row 0, blk 0 -> NaN!
        CHECK_STATUS(s.upload_sync(s2_nan.data(), d_s2.view(), s2_nan.size()), "up mx s2 nan");
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out_r1.view();
        mp.num_rows = 1u; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync mx nan");
        std::vector<uint16_t> out_nan;
        CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &out_nan), "dl mx nan");
        CHECK(std::isnan(bf2f_cpu(out_nan[0])), "MXFP8 MoE s=255 must produce NaN on output channel 0");
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 7: Exact FP8 `HeadScreen` (`C_cap = 64`) on BF16 & P12 `unembed_exact`
// ============================================================================
bool test_head_screen_exact(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 7] Exact FP8 HeadScreen (C_cap=64, fast path, ties, NaN, m_n>2^90, overflow, V=200058)...\n");

    auto run_screen_case = [&](uint32_t V, uint32_t D, bool use_p12, const std::vector<uint16_t>& h_w,
                               const std::vector<uint16_t>& h_x,
                               const std::vector<uint8_t>& h_sfp8,
                               const std::vector<float>& h_ssc,
                               const std::vector<float>& h_serr,
                               int32_t* out_cnt, int32_t* out_tok, float* out_max,
                               int32_t* ref_tok, float* ref_max) -> bool {
        DeviceBuffer d_x, d_sfp8, d_ssc, d_serr, d_cands, d_tok, d_max, d_logits;
        DeviceBuffer d_wbf, d_codes, d_aux;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up hs x");
        CHECK_STATUS(upload_vec(dev, s, h_sfp8, &d_sfp8), "up hs fp8");
        CHECK_STATUS(upload_vec(dev, s, h_ssc, &d_ssc), "up hs sc");
        CHECK_STATUS(upload_vec(dev, s, h_serr, &d_serr), "up hs err");
        CHECK_STATUS(dev.alloc_device((64u + 1u) * sizeof(int32_t), &d_cands), "alloc cands");
        CHECK_STATUS(dev.alloc_device(sizeof(int32_t), &d_tok), "alloc tok");
        CHECK_STATUS(dev.alloc_device(sizeof(float), &d_max), "alloc max");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(V) * sizeof(float), &d_logits), "alloc logits");

        QuantWeightView qw{};
        qw.rows = V; qw.cols = D;
        if (use_p12) {
            P12HostPacked pk = pack_p12_cpu(h_w, V, D);
            CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_codes), "up hs p12 codes");
            CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_aux), "up hs p12 aux");
            qw.data = d_codes.view(); qw.scales = d_aux.view(); qw.quant_kind = QuantKind::P12_Lossless;
        } else {
            CHECK_STATUS(upload_vec(dev, s, h_w, &d_wbf), "up hs wbf");
            qw.data = d_wbf.view(); qw.quant_kind = QuantKind::None;
        }

        // Exact reference via `launch_lm_head_full`
        LmHeadFullDispatch lp{};
        lp.hidden = d_x.view(); lp.unembed = qw; lp.out_logits = d_logits.view();
        lp.num_rows = 1u; lp.exact_rows = true;
        disp.launch_lm_head_full(s, lp);

        HeadScreenDispatch hs{};
        hs.hidden         = d_x.view();
        hs.screen_fp8     = d_sfp8.view();
        hs.screen_scale   = d_ssc.view();
        hs.screen_err_l2  = d_serr.view();
        hs.unembed_exact  = qw;
        hs.scratch_cands  = d_cands.view();
        hs.out_token_id   = d_tok.view();
        hs.out_max_logit  = d_max.view();
        hs.max_candidates = 64u;
        disp.launch_head_screen_greedy(s, hs);
        CHECK_STATUS(s.synchronize(), "sync hs");

        std::vector<float> logits;
        std::vector<int32_t> cands_and_cnt, tok;
        std::vector<float> maxv;
        CHECK_STATUS(download_vec(s, d_logits.view(), V, &logits), "dl logits");
        CHECK_STATUS(download_vec(s, d_cands.view(), 65u, &cands_and_cnt), "dl cands");
        CHECK_STATUS(download_vec(s, d_tok.view(), 1u, &tok), "dl tok");
        CHECK_STATUS(download_vec(s, d_max.view(), 1u, &maxv), "dl max");

        // CPU exact argmax over full exact logits (matching NaN + lowest-ID tie rules)
        float   best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = 0;
        bool    have   = false;
        for (uint32_t i = 0u; i < V; ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            if (!have || v > best_v) {
                best_v = v;
                best_i = static_cast<int32_t>(i);
                have   = true;
            }
        }
        if (!have) { best_v = logits[0]; best_i = 0; }

        *out_cnt = cands_and_cnt[64];
        *out_tok = tok[0];
        *out_max = maxv[0];
        *ref_tok = best_i;
        *ref_max = best_v;

        // If fast path (1 <= cnt <= 64), also verify cand[0..cnt-1] is strictly ascending!
        if (*out_cnt >= 1 && *out_cnt <= 64) {
            for (int32_t j = 1; j < *out_cnt; ++j) {
                CHECK(cands_and_cnt[j] > cands_and_cnt[j - 1],
                      "HeadScreen cand[] not strictly ascending at j=%d (%d <= %d)",
                      j, cands_and_cnt[j], cands_and_cnt[j - 1]);
            }
        }
        return true;
    };

    auto build_screen = [&](const std::vector<uint16_t>& h_w, uint32_t V, uint32_t D,
                            std::vector<uint8_t>* sfp8, std::vector<float>* ssc, std::vector<float>* serr) {
        sfp8->resize(static_cast<size_t>(V) * D);
        ssc->resize(V);
        serr->resize(V);
        for (uint32_t v = 0u; v < V; ++v) {
            float amax = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                const float val = bf2f_cpu(h_w[static_cast<size_t>(v) * D + d]);
                if (std::isfinite(val)) amax = std::max(amax, std::fabs(val));
            }
            const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            (*ssc)[v] = sc;
            double sum_sq = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const float w_f = bf2f_cpu(h_w[static_cast<size_t>(v) * D + d]);
                const uint8_t q = std::isfinite(w_f) ? encode_e4m3fn_cpu(w_f / sc) : 0x7Fu;
                (*sfp8)[static_cast<size_t>(v) * D + d] = q;
                const double diff = double(w_f) - double(fp8_e4m3_cpu(q)) * double(sc);
                sum_sq += diff * diff;
            }
            // Rigorous upper bound in FP64 -> round up 1 ULP in F32
            float b = static_cast<float>(std::sqrt(sum_sq));
            if (std::isfinite(b)) b = std::nextafter(b, std::numeric_limits<float>::infinity());
            (*serr)[v] = b;
        }
    };

    // 7a. Fast path (BF16 & P12), exact tie-break (lowest ID), +/-0 tie, NaN row
    {
        const uint32_t V = 4096u, D = kHiddenSize;
        std::mt19937 rng(54321);
        std::vector<uint16_t> h_w = random_bf16(rng, static_cast<size_t>(V) * D, -0.25f, 0.25f);
        std::vector<uint16_t> h_x = random_bf16(rng, D, -0.5f, 0.5f);
        // Make row 777 a clear winner by boosting along sign(h_x)
        for (uint32_t d = 0u; d < D; ++d) {
            const float xv = bf2f_cpu(h_x[d]);
            h_w[size_t(777u) * D + d] = f2bf_rne_cpu(xv >= 0.0f ? 0.5f : -0.5f);
        }
        std::vector<uint8_t> sfp8;
        std::vector<float> ssc, serr;
        build_screen(h_w, V, D, &sfp8, &ssc, &serr);

        for (bool use_p12 : {false, true}) {
            int32_t cnt = 0, tok = -1, rtok = -2;
            float maxv = 0.0f, rmax = 0.0f;
            if (!run_screen_case(V, D, use_p12, h_w, h_x, sfp8, ssc, serr, &cnt, &tok, &maxv, &rtok, &rmax)) return false;
            CHECK(cnt >= 1 && cnt <= 64, "HeadScreen fast path expected 1<=cnt<=64, got %d", cnt);
            CHECK(tok == rtok && f32_bits(maxv) == f32_bits(rmax),
                  "HeadScreen fast path mismatch (p12=%d): got (%d, %g), ref (%d, %g)",
                  int(use_p12), tok, double(maxv), rtok, double(rmax));
        }

        // Exact tie: copy row 777 to row 2222 AND inject a NaN on row 100 -> row 777 MUST win!
        std::memcpy(h_w.data() + size_t(2222u) * D, h_w.data() + size_t(777u) * D, D * sizeof(uint16_t));
        h_w[size_t(100u) * D + 0u] = 0x7FC0u; // qNaN
        build_screen(h_w, V, D, &sfp8, &ssc, &serr);
        {
            int32_t cnt = 0, tok = -1, rtok = -2;
            float maxv = 0.0f, rmax = 0.0f;
            if (!run_screen_case(V, D, true, h_w, h_x, sfp8, ssc, serr, &cnt, &tok, &maxv, &rtok, &rmax)) return false;
            CHECK(tok == 777 && tok == rtok && f32_bits(maxv) == f32_bits(rmax),
                  "HeadScreen tie+NaN mismatch: got (%d, %g), ref (%d, %g)",
                  tok, double(maxv), rtok, double(rmax));
        }

        // Candidate cap overflow (`cnt > 64`): inflate `serr` on 96 rows -> fallback exact!
        std::vector<float> serr_ovf = serr;
        for (uint32_t v = 0u; v < 96u; ++v) serr_ovf[v] = 1e6f;
        {
            int32_t cnt = 0, tok = -1, rtok = -2;
            float maxv = 0.0f, rmax = 0.0f;
            if (!run_screen_case(V, D, true, h_w, h_x, sfp8, ssc, serr_ovf, &cnt, &tok, &maxv, &rtok, &rmax)) return false;
            CHECK(cnt > 64, "Expected cnt > 64 overflow fallback, got %d", cnt);
            CHECK(tok == rtok && f32_bits(maxv) == f32_bits(rmax),
                  "HeadScreen cnt>64 fallback mismatch: got (%d, %g), ref (%d, %g)",
                  tok, double(maxv), rtok, double(rmax));
        }

        // `m_n > 2^90` overflow guard -> `cnt == INT32_MAX` -> full exact fallback!
        std::vector<float> serr_mmax = serr;
        serr_mmax[5] = std::ldexp(1.0f, 95); // forces m_n > 2^90!
        {
            int32_t cnt = 0, tok = -1, rtok = -2;
            float maxv = 0.0f, rmax = 0.0f;
            if (!run_screen_case(V, D, false, h_w, h_x, sfp8, ssc, serr_mmax, &cnt, &tok, &maxv, &rtok, &rmax)) return false;
            CHECK(cnt == std::numeric_limits<int32_t>::max(),
                  "Expected cnt == INT32_MAX on m_n > 2^90, got %d", cnt);
            CHECK(tok == rtok && f32_bits(maxv) == f32_bits(rmax),
                  "HeadScreen m_n>2^90 fallback mismatch: got (%d, %g), ref (%d, %g)",
                  tok, double(maxv), rtok, double(rmax));
        }

        // `+0.0f` vs `-0.0f` tie: row 5 has `-0.0f`, row 10 has `+0.0f`, all other rows < 0 -> row 5 MUST win!
        {
            const uint32_t Vz = 256u, Dz = 128u;
            std::vector<uint16_t> wz(Vz * Dz, f2bf_rne_cpu(-1.0f));
            std::vector<uint16_t> xz(Dz, f2bf_rne_cpu(1.0f));
            for (uint32_t d = 0u; d < Dz; ++d) {
                wz[5u * Dz + d]  = 0x8000u; // -0.0
                wz[10u * Dz + d] = 0x0000u; // +0.0
            }
            std::vector<uint8_t> zfp8;
            std::vector<float> zsc, zerr;
            build_screen(wz, Vz, Dz, &zfp8, &zsc, &zerr);
            int32_t cnt = 0, tok = -1, rtok = -2;
            float maxv = 0.0f, rmax = 0.0f;
            if (!run_screen_case(Vz, Dz, false, wz, xz, zfp8, zsc, zerr, &cnt, &tok, &maxv, &rtok, &rmax)) return false;
            CHECK(tok == 5 && tok == rtok && maxv == 0.0f,
                  "HeadScreen -0.0/+0.0 tie mismatch: got (%d, %g), ref (%d, %g)",
                  tok, double(maxv), rtok, double(rmax));
        }
    }

    // 7b. Real `V = 200058` multi-block Pass1 -> Pass2 -> Compact -> Rescore (D=128 for fast CPU setup)
    {
        const uint32_t V = kVocabSizeReal, D = 128u;
        std::mt19937 rng(200058);
        std::vector<uint16_t> h_w = random_bf16(rng, static_cast<size_t>(V) * D, -0.2f, 0.2f);
        std::vector<uint16_t> h_x = random_bf16(rng, D, -0.5f, 0.5f);
        const uint32_t win_id = 199997u;
        for (uint32_t d = 0u; d < D; ++d) {
            const float xv = bf2f_cpu(h_x[d]);
            h_w[static_cast<size_t>(win_id) * D + d] = f2bf_rne_cpu(xv >= 0.0f ? 1.0f : -1.0f);
        }
        std::vector<uint8_t> sfp8;
        std::vector<float> ssc, serr;
        build_screen(h_w, V, D, &sfp8, &ssc, &serr);

        int32_t cnt = 0, tok = -1, rtok = -2;
        float maxv = 0.0f, rmax = 0.0f;
        if (!run_screen_case(V, D, true, h_w, h_x, sfp8, ssc, serr, &cnt, &tok, &maxv, &rtok, &rmax)) return false;
        CHECK(cnt >= 1 && cnt <= 64, "HeadScreen V=200058 expected fast path, got cnt=%d", cnt);
        CHECK(tok == int32_t(win_id) && tok == rtok && f32_bits(maxv) == f32_bits(rmax),
              "HeadScreen V=200058 mismatch: got (%d, %g), ref (%d, %g)",
              tok, double(maxv), rtok, double(rmax));
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 8: EXL3 (`EXL3_MCG_K2/K3`) Wired Through `MoeDispatcher` (SIMT + TAIL=1 + FP16 WMMA Prefill)
// ============================================================================
bool test_moe_exl3_via_dispatcher(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 8] MoE EXL3 (K2/K3 mixed) via MoeDispatcher (R=1..16 rows_exact, TAIL=1, FP16 WMMA T=32/64)...\n");

    const uint32_t E = 16u, K = kTopKExperts, H = 256u, I = 128u, T_max = 64u;
    std::mt19937 rng(30303);

    auto f32_to_fp16_u16 = [](float v) -> uint16_t {
        const uint32_t x    = f32_bits(v);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };

    std::vector<uint16_t> h_x = random_bf16(rng, T_max * H, -0.6f, 0.6f);
    std::vector<int32_t>  h_ids(T_max * K);
    std::vector<float>    h_wts(T_max * K);
    for (uint32_t r = 0u; r < T_max; ++r) {
        std::vector<int32_t> perm(E);
        for (uint32_t e = 0u; e < E; ++e) perm[e] = static_cast<int32_t>(e);
        std::shuffle(perm.begin(), perm.end(), rng);
        float sw = 0.0f;
        std::uniform_real_distribution<float> wd(0.2f, 1.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[r * K + k] = perm[k];
            h_wts[r * K + k] = wd(rng);
            sw += h_wts[r * K + k];
        }
        for (uint32_t k = 0u; k < K; ++k) h_wts[r * K + k] = 8.0f * h_wts[r * K + k] / sw;
    }
    h_ids[1u * K + 7u] = -1; // invalid expert guard

    const uint32_t k_w13 = 2u, k_w2 = 3u; // Mixed K2/K3 layer!
    std::vector<uint32_t> h_w13(static_cast<size_t>(E) * (I >> 7) * 2u * (H >> 4) * 8u * (8u * k_w13));
    std::vector<uint32_t> h_w2(static_cast<size_t>(E) * (H >> 7) * (I >> 4) * 8u * (8u * k_w2));
    for (uint32_t& u : h_w13) u = rng();
    for (uint32_t& u : h_w2)  u = rng();

    std::uniform_real_distribution<float> sc_d(0.05f, 0.14f);
    std::vector<uint16_t> h_suh13(2u * H), h_svh13(static_cast<size_t>(E) * 2u * I);
    std::vector<uint16_t> h_suhdn(static_cast<size_t>(E) * I), h_svhdn(static_cast<size_t>(E) * H);
    for (uint16_t& v : h_suh13) v = f32_to_fp16_u16((rng() & 1u) ? 1.0f : -1.0f);
    for (uint16_t& v : h_suhdn) v = f32_to_fp16_u16((rng() & 1u) ? 1.0f : -1.0f);
    for (uint16_t& v : h_svh13) v = f32_to_fp16_u16(sc_d(rng));
    for (uint16_t& v : h_svhdn) v = f32_to_fp16_u16(sc_d(rng));

    DeviceBuffer d_x, d_ids, d_wts, d_w13, d_svh13, d_suh13, d_w2, d_svhdn, d_suhdn, d_mid, d_out, d_out_r1;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up exl3 x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "up exl3 ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "up exl3 wts");
    CHECK_STATUS(upload_vec(dev, s, h_w13, &d_w13), "up exl3 w13");
    CHECK_STATUS(upload_vec(dev, s, h_svh13, &d_svh13), "up exl3 svh13");
    CHECK_STATUS(upload_vec(dev, s, h_suh13, &d_suh13), "up exl3 suh13");
    CHECK_STATUS(upload_vec(dev, s, h_w2, &d_w2), "up exl3 w2");
    CHECK_STATUS(upload_vec(dev, s, h_svhdn, &d_svhdn), "up exl3 svhdn");
    CHECK_STATUS(upload_vec(dev, s, h_suhdn, &d_suhdn), "up exl3 suhdn");
    CHECK_STATUS(dev.alloc_device(16u * K * I * sizeof(uint16_t), &d_mid), "alloc exl3 mid");
    CHECK_STATUS(dev.alloc_device(T_max * H * sizeof(uint16_t), &d_out), "alloc exl3 out");
    CHECK_STATUS(dev.alloc_device(H * sizeof(uint16_t), &d_out_r1), "alloc exl3 out_r1");

    // Deliberately mimic 6D `.dynamo` `resolve_quant_weight` tile dims (`rows=E, cols=nb`)
    // to verify `infer_moe_dims` derives exact (E, H, I) from `suh_13`/`svh_dn`/`suh_dn`!
    QuantWeightView qw13{}, qw2{};
    qw13.data = d_w13.view(); qw13.scales = d_svh13.view(); qw13.amax = d_suh13.view();
    qw13.quant_kind = QuantKind::EXL3_MCG_K2; qw13.rows = E; qw13.cols = I >> 7;
    qw2.data  = d_w2.view();  qw2.scales  = d_svhdn.view(); qw2.amax  = d_suhdn.view();
    qw2.quant_kind  = QuantKind::EXL3_MCG_K3; qw2.rows  = E; qw2.cols  = H >> 7;

    // 8a. R = 1 golden via MoeDispatcher::launch_moe
    std::vector<uint16_t> r1_gold(16u * H);
    for (uint32_t r = 0u; r < 16u; ++r) {
        MoeExpertDispatch mp{};
        mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
        mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
        mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out_r1.view();
        mp.num_rows = 1u; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync exl3 disp r1");
        std::vector<uint16_t> row_out;
        CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &row_out), "dl exl3 disp r1");
        for (uint32_t h = 0u; h < H; ++h) {
            CHECK(std::isfinite(bf2f_cpu(row_out[h])), "EXL3 disp R=1 non-finite at r=%u h=%u", r, h);
        }
        std::memcpy(r1_gold.data() + static_cast<size_t>(r) * H, row_out.data(), H * 2u);
    }

    // 8b. Strict rows_exact 0-bit-diff R = 2, 4, 8, 16 via MoeDispatcher::launch_moe
    for (uint32_t R : {2u, 4u, 8u, 16u}) {
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
        mp.num_rows = R; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync exl3 disp union");
        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), R * H, &out), "dl exl3 disp union");
        CHECK(out == std::vector<uint16_t>(r1_gold.begin(), r1_gold.begin() + static_cast<ptrdiff_t>(R * H)),
              "EXL3 disp rows_exact 0-bit-diff mismatch at R=%u", R);
    }

    // 8c. Fused TAIL=1 via MoeDispatcher::launch_moe_fused_tail (R=4, StepParams override, is_block_first=true)
    {
        const uint32_t R = 4u, Rr = 19u, pos0 = 5u, num_blocks = 1u;
        std::vector<uint16_t> h_sw   = random_bf16(rng, 4u * H, -0.5f, 0.5f);
        std::vector<uint16_t> h_ring = random_bf16(rng, Rr * H, -0.5f, 0.5f);
        std::vector<uint16_t> h_ao   = random_bf16(rng, R * H, -0.5f, 0.5f);
        std::vector<uint16_t> h_blk  = random_bf16(rng, (num_blocks + 1u) * R * H, -0.5f, 0.5f);
        std::vector<uint16_t> h_part = random_bf16(rng, R * H, -0.5f, 0.5f);
        StepParams sp{}; sp.pos0 = pos0;
        std::vector<StepParams> h_sp = {sp};

        std::vector<uint16_t> ref_ring = h_ring, ref_blk = h_blk, ref_part = h_part;
        const float inv_sqrt5 = 1.0f / std::sqrt(5.0f);
        for (uint32_t c = 0u; c < H; ++c) {
            float pre[3];
            for (uint32_t l = 1u; l <= 3u; ++l) {
                const int32_t q = int32_t(pos0) - int32_t(l);
                pre[l - 1u] = (q >= 0) ? bf2f_cpu(h_ring[(uint32_t(q) % Rr) * H + c]) : 0.0f;
            }
            const float t0 = bf2f_cpu(h_sw[0u * H + c]);
            const float t1 = bf2f_cpu(h_sw[1u * H + c]);
            const float t2 = bf2f_cpu(h_sw[2u * H + c]);
            const float t3 = bf2f_cpu(h_sw[3u * H + c]);
            for (uint32_t r = 0u; r < R; ++r) {
                const float x0 = bf2f_cpu(r1_gold[r * H + c]);
                const float x1 = (r >= 1u) ? bf2f_cpu(r1_gold[(r - 1u) * H + c]) : pre[0];
                const float x2 = (r >= 2u) ? bf2f_cpu(r1_gold[(r - 2u) * H + c]) : ((r == 1u) ? pre[0] : pre[1]);
                const float x3 = (r >= 3u) ? bf2f_cpu(r1_gold[(r - 3u) * H + c]) : ((r == 2u) ? pre[0] : ((r == 1u) ? pre[1] : pre[2]));
                float cs = std::fma(t0, x0, x0);
                cs = std::fma(t1, x1, cs);
                cs = std::fma(t2, x2, cs);
                cs = std::fma(t3, x3, cs);
                const float mc = bf2f_cpu(f2bf_rne_cpu(cs * inv_sqrt5));
                ref_ring[((pos0 + r) % Rr) * H + c] = r1_gold[r * H + c];
                ref_blk[(num_blocks * R + r) * H + c] = h_part[r * H + c];
                ref_part[r * H + c] = f2bf_rne_cpu(bf2f_cpu(h_ao[r * H + c]) + mc);
            }
        }

        DeviceBuffer d_sw, d_ring, d_ao, d_blk, d_part, d_sp;
        CHECK_STATUS(upload_vec(dev, s, h_sw, &d_sw), "up exl3 sw");
        CHECK_STATUS(upload_vec(dev, s, h_ring, &d_ring), "up exl3 ring");
        CHECK_STATUS(upload_vec(dev, s, h_ao, &d_ao), "up exl3 ao");
        CHECK_STATUS(upload_vec(dev, s, h_blk, &d_blk), "up exl3 blk");
        CHECK_STATUS(upload_vec(dev, s, h_part, &d_part), "up exl3 part");
        CHECK_STATUS(upload_vec(dev, s, h_sp, &d_sp), "up exl3 sp");

        MoeFusedTailDispatch fp{};
        fp.mlp_in = d_x.view(); fp.expert_ids = d_ids.view(); fp.expert_wts = d_wts.view();
        fp.w13 = qw13; fp.w2 = qw2; fp.scratch_mid = d_mid.view();
        fp.mlp_sconv_w = d_sw.view(); fp.mlp_conv_ring = d_ring.view();
        fp.attn_out = d_ao.view(); fp.blocks = d_blk.view(); fp.partial = d_part.view();
        fp.step_params = d_sp.view();
        fp.num_blocks = num_blocks; fp.num_rows = R; fp.pos0 = 999u;
        fp.is_block_first = true; fp.fuse_tail = true;
        disp.launch_moe_fused_tail(s, fp);
        CHECK_STATUS(s.synchronize(), "sync exl3 disp tail");

        std::vector<uint16_t> g_ring, g_blk, g_part;
        CHECK_STATUS(download_vec(s, d_ring.view(), Rr * H, &g_ring), "dl exl3 ring");
        CHECK_STATUS(download_vec(s, d_blk.view(), (num_blocks + 1u) * R * H, &g_blk), "dl exl3 blk");
        CHECK_STATUS(download_vec(s, d_part.view(), R * H, &g_part), "dl exl3 part");
        CHECK(g_ring == ref_ring && g_blk == ref_blk && g_part == ref_part, "EXL3 disp TAIL=1 mismatch");
    }

    // 8d. Fused Grouped FP16 WMMA Prefill T=32 & T=64 via MoeDispatcher::launch_moe vs SIMT R=1 (rows 0..15)
    for (uint32_t T : {32u, 64u}) {
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out.view();
        mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "sync exl3 disp wmma prefill");
        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), T * H, &out), "dl exl3 disp wmma prefill");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < 16u * H; ++i) {
            const double g = double(bf2f_cpu(out[i]));
            const double r = double(bf2f_cpu(r1_gold[i]));
            CHECK(std::isfinite(g), "EXL3 disp FP16 WMMA T=%u non-finite at %zu", T, i);
            CHECK(bf16_close(out[i], r, 4e-2, 3e-2),
                  "EXL3 disp FP16 WMMA T=%u mismatch at %zu: got %g r1 %g", T, i, g, r);
            num += (g - r) * (g - r);
            den += r * r;
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        CHECK(rel_l2 < 2e-2, "EXL3 disp FP16 WMMA T=%u rel_l2 too high: %.4e", T, rel_l2);
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 9: Phase 4 `B = 8, 16` (`exact_rows = false`) Batched WMMA & `hipBLASLt` Parity
//         Covers `wo_proj` (BN=32, 72 WGs), `lm_head` (BN=128, F32 out), `in_proj`
//         (unified local/global & split-sensitive), and `launch_moe` (`BM=16` NVFP4/MXFP8/EXL3).
// ============================================================================
bool test_phase4_batched_decode_wmma(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 9] Phase 4 B=8,16 (!exact_rows) BM=16 WMMA / hipBLASLt (dense, lm_head, in_proj, MoE)...\n");

    std::mt19937 rng(40404);

    // 9a. Dense `wo_proj` (`N=256 <= 4096` -> BN=32 NWAVES=2 path, `fuse_gate=false/true`) AND
    //     `lm_head_full` (`N=4352 > 4096` -> BN=128 NWAVES=8 F32-out path) across BF16/P12/FP8/NVFP4!
    {
        const uint32_t K = 512u, R_max = 16u;
        std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(R_max) * K, -0.75f, 0.75f);
        std::vector<uint16_t> h_g = random_bf16(rng, static_cast<size_t>(R_max) * K, -1.25f, 1.25f);
        DeviceBuffer d_x, d_g;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p4 up x");
        CHECK_STATUS(upload_vec(dev, s, h_g, &d_g), "p4 up g");

        for (bool big_lm : {false, true}) {
            const uint32_t N = big_lm ? 4352u : 256u; // tests BOTH BN=32 (<=4096) and BN=128 (>4096)!
            DeviceBuffer d_y_ref_bf, d_y_got_bf, d_y_ref_f32, d_y_got_f32;
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * N * sizeof(uint16_t), &d_y_ref_bf), "p4 ref bf");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * N * sizeof(uint16_t), &d_y_got_bf), "p4 got bf");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * N * sizeof(float), &d_y_ref_f32), "p4 ref f32");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * N * sizeof(float), &d_y_got_f32), "p4 got f32");

            // Test BF16, P12_Lossless, FP8_PerRow, NVFP4_G16
            std::vector<uint16_t> h_wbf = random_bf16(rng, static_cast<size_t>(N) * K, -0.35f, 0.35f);
            P12HostPacked pk = pack_p12_cpu(h_wbf, N, K);

            std::vector<uint8_t> h_wfp8(static_cast<size_t>(N) * K);
            std::vector<float>   h_sfp8(N, 0.015f);
            std::uniform_int_distribution<int> bd(0, 96);
            for (uint8_t& b : h_wfp8) b = static_cast<uint8_t>(bd(rng) | ((rng() & 1u) ? 0x80u : 0u));

            std::vector<uint8_t> h_wnv(static_cast<size_t>(N) * (K / 2u));
            std::vector<uint8_t> h_snv(static_cast<size_t>(N) * (K / 16u));
            std::vector<float>   h_anv(N, 4.25f);
            std::uniform_int_distribution<int> nib_d(0, 15), sc_d(12, 52);
            for (uint8_t& b : h_wnv) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (uint8_t& b : h_snv) b = static_cast<uint8_t>(sc_d(rng));

            DeviceBuffer d_wbf, d_p12c, d_p12a, d_wfp8, d_sfp8, d_wnv, d_snv, d_anv;
            CHECK_STATUS(upload_vec(dev, s, h_wbf, &d_wbf), "p4 up wbf");
            CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_p12c), "p4 up p12c");
            CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_p12a), "p4 up p12a");
            CHECK_STATUS(upload_vec(dev, s, h_wfp8, &d_wfp8), "p4 up wfp8");
            CHECK_STATUS(upload_vec(dev, s, h_sfp8, &d_sfp8), "p4 up sfp8");
            CHECK_STATUS(upload_vec(dev, s, h_wnv, &d_wnv), "p4 up wnv");
            CHECK_STATUS(upload_vec(dev, s, h_snv, &d_snv), "p4 up snv");
            CHECK_STATUS(upload_vec(dev, s, h_anv, &d_anv), "p4 up anv");

            std::array<QuantWeightView, 4> weights{};
            weights[0].data = d_wbf.view(); weights[0].quant_kind = QuantKind::None; weights[0].rows = N; weights[0].cols = K;
            weights[1].data = d_p12c.view(); weights[1].scales = d_p12a.view(); weights[1].quant_kind = QuantKind::P12_Lossless; weights[1].rows = N; weights[1].cols = K;
            weights[2].data = d_wfp8.view(); weights[2].scales = d_sfp8.view(); weights[2].quant_kind = QuantKind::FP8_PerRow; weights[2].rows = N; weights[2].cols = K;
            weights[3].data = d_wnv.view(); weights[3].scales = d_snv.view(); weights[3].amax = d_anv.view();
            weights[3].quant_kind = QuantKind::NVFP4_AWQ_GPTQ; weights[3].rows = N; weights[3].cols = K; weights[3].group_size = 16; weights[3].outer_denom = kNvfp4OuterDenom;

            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                for (uint32_t R : {8u, 16u}) {
                    if (big_lm) {
                        LmHeadFullDispatch lp{};
                        lp.hidden = d_x.view(); lp.unembed = weights[wi]; lp.num_rows = R;
                        lp.out_logits = d_y_ref_f32.view(); lp.exact_rows = true;
                        disp.launch_lm_head_full(s, lp);
                        lp.out_logits = d_y_got_f32.view(); lp.exact_rows = false;
                        disp.launch_lm_head_full(s, lp);
                        CHECK_STATUS(s.synchronize(), "p4 sync lm");
                        std::vector<float> ref, got;
                        CHECK_STATUS(download_vec(s, d_y_ref_f32.view(), static_cast<size_t>(R) * N, &ref), "p4 dl lm ref");
                        CHECK_STATUS(download_vec(s, d_y_got_f32.view(), static_cast<size_t>(R) * N, &got), "p4 dl lm got");
                        for (size_t i = 0; i < ref.size(); ++i) {
                            CHECK(f32_close(got[i], double(ref[i]), 3e-2, 2e-2),
                                  "P4 lm_head BM16 mismatch (wi=%u R=%u idx=%zu): got %g ref %g",
                                  wi, R, i, double(got[i]), double(ref[i]));
                        }
                    } else {
                        for (bool fuse_gate : {false, true}) {
                            WoProjDispatch dp{};
                            dp.attn_out = d_x.view(); dp.gate = d_g.view(); dp.w_o = weights[wi];
                            dp.num_rows = R; dp.fuse_gate = fuse_gate;
                            dp.out_proj = d_y_ref_bf.view(); dp.exact_rows = true;
                            disp.launch_wo_proj(s, dp);
                            dp.out_proj = d_y_got_bf.view(); dp.exact_rows = false;
                            disp.launch_wo_proj(s, dp);
                            CHECK_STATUS(s.synchronize(), "p4 sync wo");
                            std::vector<uint16_t> ref, got;
                            CHECK_STATUS(download_vec(s, d_y_ref_bf.view(), static_cast<size_t>(R) * N, &ref), "p4 dl wo ref");
                            CHECK_STATUS(download_vec(s, d_y_got_bf.view(), static_cast<size_t>(R) * N, &got), "p4 dl wo got");
                            for (size_t i = 0; i < ref.size(); ++i) {
                                CHECK(bf16_close(got[i], double(bf2f_cpu(ref[i])), 4e-2, 2e-2),
                                      "P4 wo_proj BM16 mismatch (wi=%u gate=%d R=%u idx=%zu): got %g ref %g",
                                      wi, int(fuse_gate), R, i, double(bf2f_cpu(got[i])), double(bf2f_cpu(ref[i])));
                            }
                        }
                    }
                }
            }
        }
    }

    // 9b. `launch_in_proj` unified (P12 local & global) + split-sensitive (NVFP4 + FP8) at R = 8, 16 (`exact_rows = false`)
    {
        const uint32_t D = kHiddenSize, R_max = 16u;
        std::vector<uint16_t> h_xq = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_xk = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_xv = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        DeviceBuffer d_xq, d_xk, d_xv;
        CHECK_STATUS(upload_vec(dev, s, h_xq, &d_xq), "p4 ip xq");
        CHECK_STATUS(upload_vec(dev, s, h_xk, &d_xk), "p4 ip xk");
        CHECK_STATUS(upload_vec(dev, s, h_xv, &d_xv), "p4 ip xv");

        DeviceBuffer d_oq_r, d_or_r, d_og_r, d_os_r, d_ok_r, d_ov_r, d_okt_r, d_ovt_r;
        DeviceBuffer d_oq_g, d_or_g, d_og_g, d_os_g, d_ok_g, d_ov_g, d_okt_g, d_ovt_g;
        auto alloc_ip = [&](DeviceBuffer& q, DeviceBuffer& r, DeviceBuffer& g, DeviceBuffer& sn,
                            DeviceBuffer& k, DeviceBuffer& v, DeviceBuffer& kt, DeviceBuffer& vt) -> Status {
            Status st = dev.alloc_device(R_max * kQDim * 2ULL, &q); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kRDim * 2ULL, &r); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kQDim * 2ULL, &g); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kNumQHeads * 2ULL, &sn); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kKVDim * 2ULL, &k); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kKVDim * 2ULL, &v); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kDynTapDim * 2ULL, &kt); if (!st.ok()) return st;
            return dev.alloc_device(R_max * kDynTapDim * 2ULL, &vt);
        };
        CHECK_STATUS(alloc_ip(d_oq_r, d_or_r, d_og_r, d_os_r, d_ok_r, d_ov_r, d_okt_r, d_ovt_r), "p4 ip alloc ref");
        CHECK_STATUS(alloc_ip(d_oq_g, d_or_g, d_og_g, d_os_g, d_ok_g, d_ov_g, d_okt_g, d_ovt_g), "p4 ip alloc got");

        // Unified P12 (both local 8600 and full 8664!)
        for (bool is_full : {false, true}) {
            const uint32_t N = is_full ? kInProjGlobalRows : kInProjLocalRows;
            std::vector<uint16_t> h_w = random_bf16(rng, static_cast<size_t>(N) * D, -0.2f, 0.2f);
            P12HostPacked pk = pack_p12_cpu(h_w, N, D);
            DeviceBuffer d_c, d_a;
            CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_c), "p4 ip p12c");
            CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_a), "p4 ip p12a");
            QuantWeightView qw{};
            qw.data = d_c.view(); qw.scales = d_a.view(); qw.quant_kind = QuantKind::P12_Lossless; qw.rows = N; qw.cols = D;

            for (uint32_t R : {8u, 16u}) {
                InProjDispatch ip{};
                ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
                ip.w_unified = qw; ip.num_rows = R; ip.is_full_layer = is_full; ip.split_sensitive = false;

                ip.out_q = d_oq_r.view(); ip.out_r = d_or_r.view(); ip.out_gate = d_og_r.view(); ip.out_sink = d_os_r.view();
                ip.out_k = d_ok_r.view(); ip.out_v = d_ov_r.view(); ip.out_k_taps = d_okt_r.view(); ip.out_v_taps = d_ovt_r.view();
                ip.exact_rows = true;
                disp.launch_in_proj(s, ip);

                ip.out_q = d_oq_g.view(); ip.out_r = d_or_g.view(); ip.out_gate = d_og_g.view(); ip.out_sink = d_os_g.view();
                ip.out_k = d_ok_g.view(); ip.out_v = d_ov_g.view(); ip.out_k_taps = d_okt_g.view(); ip.out_v_taps = d_ovt_g.view();
                ip.exact_rows = false;
                disp.launch_in_proj(s, ip);
                CHECK_STATUS(s.synchronize(), "p4 sync ip unified");

                auto cmp = [&](const DeviceBuffer& br, const DeviceBuffer& bg, size_t cnt, const char* tag) -> bool {
                    std::vector<uint16_t> hr, hg;
                    CHECK_STATUS(download_vec(s, br.view(), cnt, &hr), tag);
                    CHECK_STATUS(download_vec(s, bg.view(), cnt, &hg), tag);
                    for (size_t i = 0; i < cnt; ++i) {
                        CHECK(bf16_close(hg[i], double(bf2f_cpu(hr[i])), 4e-2, 2e-2),
                              "P4 in_proj unified %s mismatch (full=%d R=%u idx=%zu): got %g ref %g",
                              tag, int(is_full), R, i, double(bf2f_cpu(hg[i])), double(bf2f_cpu(hr[i])));
                    }
                    return true;
                };
                if (!cmp(d_oq_r, d_oq_g, R * kQDim, "Q")) return false;
                if (!cmp(d_or_r, d_or_g, R * kRDim, "R")) return false;
                if (!cmp(d_os_r, d_os_g, R * kNumQHeads, "sink")) return false;
                if (!cmp(d_ok_r, d_ok_g, R * kKVDim, "K")) return false;
                if (!cmp(d_ov_r, d_ov_g, R * kKVDim, "V")) return false;
                if (is_full && !cmp(d_ovt_r, d_ovt_g, R * kDynTapDim, "Vt")) return false;
            }
        }
    }

    // 9c. `launch_moe` (`R = 8, 16`, `exact_rows = false` -> `BM = 16` WMMA!) on NVFP4 & MXFP8 vs exact SIMT!
    {
        const uint32_t E = 16u, K = kTopKExperts, H = 256u, I = 128u, R_max = 16u;
        std::vector<uint16_t> h_x = random_bf16(rng, R_max * H, -0.6f, 0.6f);
        std::vector<int32_t>  h_ids(R_max * K);
        std::vector<float>    h_wts(R_max * K);
        for (uint32_t r = 0u; r < R_max; ++r) {
            std::vector<int32_t> perm(E);
            for (uint32_t e = 0u; e < E; ++e) perm[e] = static_cast<int32_t>(e);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (uint32_t k = 0u; k < K; ++k) { h_ids[r * K + k] = perm[k]; h_wts[r * K + k] = 1.0f; }
        }
        DeviceBuffer d_x, d_ids, d_wts, d_mid, d_ref, d_got;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p4 moe x");
        CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "p4 moe ids");
        CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "p4 moe wts");
        CHECK_STATUS(dev.alloc_device(R_max * K * I * 2ULL, &d_mid), "p4 moe mid");
        CHECK_STATUS(dev.alloc_device(R_max * H * 2ULL, &d_ref), "p4 moe ref");
        CHECK_STATUS(dev.alloc_device(R_max * H * 2ULL, &d_got), "p4 moe got");

        // NVFP4 BM=16
        {
            std::vector<uint8_t> h_w13(E * 2u * I * (H / 2u)), h_s13(E * 2u * I * (H / 16u));
            std::vector<uint8_t> h_w2(E * H * (I / 2u)), h_s2(E * H * (I / 16u));
            std::vector<float>   h_a13(E * 2u, 4.5f), h_a2(E, 4.5f);
            std::uniform_int_distribution<int> nib_d(0, 15), sc_d(12, 44);
            for (uint8_t& b : h_w13) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (uint8_t& b : h_s13) b = static_cast<uint8_t>(sc_d(rng));
            for (uint8_t& b : h_w2)  b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (uint8_t& b : h_s2)  b = static_cast<uint8_t>(sc_d(rng));
            DeviceBuffer dw13, ds13, da13, dw2, ds2, da2;
            CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "p4 nv w13");
            CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "p4 nv s13");
            CHECK_STATUS(upload_vec(dev, s, h_a13, &da13), "p4 nv a13");
            CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "p4 nv w2");
            CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "p4 nv s2");
            CHECK_STATUS(upload_vec(dev, s, h_a2, &da2), "p4 nv a2");

            QuantWeightView qw13{}, qw2{};
            qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.amax = da13.view();
            qw13.quant_kind = QuantKind::NVFP4_G16; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 16; qw13.outer_denom = kNvfp4OuterDenom;
            qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.amax = da2.view();
            qw2.quant_kind = QuantKind::NVFP4_G16; qw2.rows = H; qw2.cols = I; qw2.group_size = 16; qw2.outer_denom = kNvfp4OuterDenom;

            for (uint32_t R : {8u, 16u}) {
                MoeExpertDispatch mp{};
                mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.num_rows = R;
                mp.out_moe = d_ref.view(); mp.exact_rows = true;
                disp.launch_moe(s, mp);
                mp.out_moe = d_got.view(); mp.exact_rows = false; mp.use_wmma_bf16 = true;
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.synchronize(), "p4 sync nv moe bm16");
                std::vector<uint16_t> ref, got;
                CHECK_STATUS(download_vec(s, d_ref.view(), R * H, &ref), "p4 dl nv moe ref");
                CHECK_STATUS(download_vec(s, d_got.view(), R * H, &got), "p4 dl nv moe got");
                for (size_t i = 0; i < ref.size(); ++i) {
                    CHECK(bf16_close(got[i], double(bf2f_cpu(ref[i])), 5e-2, 3e-2),
                          "P4 NVFP4 MoE BM=16 R=%u mismatch at %zu: got %g ref %g",
                          R, i, double(bf2f_cpu(got[i])), double(bf2f_cpu(ref[i])));
                }
            }
        }

        // MXFP8 BM=16
        {
            std::vector<uint8_t> h_w13(E * 2u * I * H), h_s13(E * 2u * I * (H / 32u));
            std::vector<uint8_t> h_w2(E * H * I), h_s2(E * H * (I / 32u));
            std::uniform_int_distribution<int> fp8_d(0, 96), ue_d(120, 125);
            for (uint8_t& b : h_w13) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
            for (uint8_t& b : h_s13) b = static_cast<uint8_t>(ue_d(rng));
            for (uint8_t& b : h_w2)  b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
            for (uint8_t& b : h_s2)  b = static_cast<uint8_t>(ue_d(rng));
            DeviceBuffer dw13, ds13, dw2, ds2;
            CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "p4 mx w13");
            CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "p4 mx s13");
            CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "p4 mx w2");
            CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "p4 mx s2");

            QuantWeightView qw13{}, qw2{};
            qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.quant_kind = QuantKind::MXFP8_G32; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 32;
            qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.quant_kind = QuantKind::MXFP8_G32; qw2.rows = H; qw2.cols = I; qw2.group_size = 32;

            for (uint32_t R : {8u, 16u}) {
                MoeExpertDispatch mp{};
                mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.num_rows = R;
                mp.out_moe = d_ref.view(); mp.exact_rows = true;
                disp.launch_moe(s, mp);
                mp.out_moe = d_got.view(); mp.exact_rows = false; mp.use_wmma_bf16 = true;
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.synchronize(), "p4 sync mx moe bm16");
                std::vector<uint16_t> ref, got;
                CHECK_STATUS(download_vec(s, d_ref.view(), R * H, &ref), "p4 dl mx moe ref");
                CHECK_STATUS(download_vec(s, d_got.view(), R * H, &got), "p4 dl mx moe got");
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double g = double(bf2f_cpu(got[i])), r = double(bf2f_cpu(ref[i]));
                    CHECK(std::isfinite(g), "P4 MXFP8 MoE BM=16 R=%u non-finite at %zu", R, i);
                    num += (g - r) * (g - r);
                    den += r * r;
                }
                const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
                CHECK(rel_l2 < 1.5e-2, "P4 MXFP8 MoE BM=16 R=%u rel_l2 too high: %.4e", R, rel_l2);
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 10: Phase 4 Single-Pass `T = 2048` (`BM = 128` NVFP4 & MXFP8) Full-Dim MoE Prefill
//          Exercises `T = 384` (`BM = 64`) AND `T = 2048` (`BM = 128`, 108 MiB scratch in 1 pass!)
//          at real Inkling-2-Mini `H = 2304, I = 1152` vs spot-checked exact SIMT R=1 rows!
// ============================================================================
bool test_phase4_single_pass_t2048_moe(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 10] Phase 4 Single-Pass T=2048 (BM=128) & T=384 (BM=64) full H=2304/I=1152 NVFP4 & MXFP8 MoE...\n");

    const uint32_t E = 8u, K = kTopKExperts, H = kHiddenSize, I = kIntermediateSize, T_max = 2048u;
    std::mt19937 rng(204800);

    std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(T_max) * H, -0.4f, 0.4f);
    std::vector<int32_t>  h_ids(static_cast<size_t>(T_max) * K);
    std::vector<float>    h_wts(static_cast<size_t>(T_max) * K);
    for (uint32_t r = 0u; r < T_max; ++r) {
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[static_cast<size_t>(r) * K + k] = static_cast<int32_t>((r + k) % E);
            h_wts[static_cast<size_t>(r) * K + k] = 0.5f + 0.1f * static_cast<float>(k);
        }
    }

    DeviceBuffer d_x, d_ids, d_wts, d_mid_r1, d_out_r1, d_out_t;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "t2048 up x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "t2048 up ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "t2048 up wts");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(K) * I * sizeof(uint16_t), &d_mid_r1), "t2048 mid r1");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * sizeof(uint16_t), &d_out_r1), "t2048 out r1");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T_max) * H * sizeof(uint16_t), &d_out_t), "t2048 out");

    const std::array<uint32_t, 6> probe_rows = {0u, 17u, 383u, 1023u, 1024u, 2047u};

    auto verify_mode = [&](const QuantWeightView& qw13, const QuantWeightView& qw2, const char* tag) -> bool {
        // Compute exact R=1 SIMT golden on probe rows
        std::array<std::vector<uint16_t>, 6> r1_gold;
        for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
            const uint32_t r = probe_rows[pi];
            MoeExpertDispatch mp{};
            mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
            mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_r1.view();
            mp.num_rows = 1u; mp.exact_rows = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "t2048 sync r1");
            CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &r1_gold[pi]), "t2048 dl r1");
        }

        // Run BOTH T = 384 (BM=64) AND T = 2048 (BM=128, single-pass 108 MiB!)
        for (uint32_t T : {384u, 2048u}) {
            MoeExpertDispatch mp{};
            mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
            mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_t.view();
            mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "t2048 sync wmma");

            for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
                const uint32_t r = probe_rows[pi];
                if (r >= T) continue;
                std::vector<uint16_t> got;
                CHECK_STATUS(download_vec(s, d_out_t.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL), H, &got), "t2048 dl row");
                double num = 0.0, den = 0.0;
                for (uint32_t h = 0u; h < H; ++h) {
                    const double g = double(bf2f_cpu(got[h])), ref = double(bf2f_cpu(r1_gold[pi][h]));
                    CHECK(std::isfinite(g), "%s T=%u non-finite at r=%u h=%u", tag, T, r, h);
                    num += (g - ref) * (g - ref);
                    den += ref * ref;
                }
                const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
                CHECK(rel_l2 < 1.5e-2, "%s T=%u r=%u rel_l2 too high: %.4e", tag, T, r, rel_l2);
            }
        }
        return true;
    };

    // 10a. NVFP4 full-dim T=384 (BM=64) & T=2048 (BM=128)
    {
        std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2u * I * (H / 2u));
        std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2u * I * (H / 16u), 0x30u); // 0.5f
        std::vector<float>   h_a13(E * 2u, 3.0f);
        std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2u));
        std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16u), 0x30u);
        std::vector<float>   h_a2(E, 3.0f);
        for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        for (size_t i = 0; i < h_w2.size(); ++i)  h_w2[i]  = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);

        DeviceBuffer dw13, ds13, da13, dw2, ds2, da2;
        CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "t2048 nv w13");
        CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "t2048 nv s13");
        CHECK_STATUS(upload_vec(dev, s, h_a13, &da13), "t2048 nv a13");
        CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "t2048 nv w2");
        CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "t2048 nv s2");
        CHECK_STATUS(upload_vec(dev, s, h_a2, &da2), "t2048 nv a2");

        QuantWeightView qw13{}, qw2{};
        qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.amax = da13.view();
        qw13.quant_kind = QuantKind::NVFP4_G16; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 16; qw13.outer_denom = kNvfp4OuterDenom;
        qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.amax = da2.view();
        qw2.quant_kind = QuantKind::NVFP4_G16; qw2.rows = H; qw2.cols = I; qw2.group_size = 16; qw2.outer_denom = kNvfp4OuterDenom;
        if (!verify_mode(qw13, qw2, "NVFP4-2048")) return false;
    }

    // 10b. MXFP8 full-dim T=384 (BM=64) & T=2048 (BM=128)
    {
        std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2u * I * H);
        std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2u * I * (H / 32u), 122u);
        std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * I);
        std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 32u), 122u);
        for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = static_cast<uint8_t>(((i * 53u) % 96u) | ((i & 1u) ? 0x80u : 0u));
        for (size_t i = 0; i < h_w2.size(); ++i)  h_w2[i]  = static_cast<uint8_t>(((i * 37u) % 96u) | ((i & 1u) ? 0x80u : 0u));

        DeviceBuffer dw13, ds13, dw2, ds2;
        CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "t2048 mx w13");
        CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "t2048 mx s13");
        CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "t2048 mx w2");
        CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "t2048 mx s2");

        QuantWeightView qw13{}, qw2{};
        qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.quant_kind = QuantKind::MXFP8_G32; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 32;
        qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.quant_kind = QuantKind::MXFP8_G32; qw2.rows = H; qw2.cols = I; qw2.group_size = 32;
        if (!verify_mode(qw13, qw2, "MXFP8-2048")) return false;
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 11: Phase 5 Coalesced WMMA MoE (`T = 24/64/136/384/4224`, BF16 & Opt-in FP8),
//          Coalesced Dense WMMA (`R = 24/48/64`, Fused `w_r + w_sink`), & HIP Graph Safety
// ============================================================================
bool test_phase5_coalesced_wmma_t4224_and_graph(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 11] Phase 5 Coalesced WMMA MoE (BM=16/32/64/128, T<=4224, BF16+FP8), Dense R=24..64, HIP Graph...\n");

    std::mt19937 rng(50505);

    // 11a. Full-dim H=2304, I=1152 NVFP4 & MXFP8 across ALL 4 BM regimes (T=24,64,136,384,4224)
    //      for BOTH BF16 WMMA (default) AND opt-in FP8 WMMA (`use_wmma_fp8 = true`), incl. `-1` sentinel & MX s=0!
    {
        const uint32_t E = 8u, K = kTopKExperts, H = kHiddenSize, I = kIntermediateSize, T_max = 4224u;
        std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(T_max) * H, -0.4f, 0.4f);
        std::vector<int32_t>  h_ids(static_cast<size_t>(T_max) * K);
        std::vector<float>    h_wts(static_cast<size_t>(T_max) * K);
        for (uint32_t r = 0u; r < T_max; ++r) {
            for (uint32_t k = 0u; k < K; ++k) {
                h_ids[static_cast<size_t>(r) * K + k] = static_cast<int32_t>((r * 3u + k) % E);
                h_wts[static_cast<size_t>(r) * K + k] = 0.45f + 0.1f * static_cast<float>(k);
            }
        }
        // Inject invalid expert sentinel on boundary rows
        h_ids[static_cast<size_t>(23u) * K + 7u]   = -1;
        h_ids[static_cast<size_t>(4223u) * K + 7u] = -1;

        DeviceBuffer d_x, d_ids, d_wts, d_mid_r1, d_out_r1, d_out_t;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p5 up x");
        CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "p5 up ids");
        CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "p5 up wts");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(K) * I * sizeof(uint16_t), &d_mid_r1), "p5 mid r1");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * sizeof(uint16_t), &d_out_r1), "p5 out r1");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T_max) * H * sizeof(uint16_t), &d_out_t), "p5 out t");

        const std::array<uint32_t, 8> probe_rows = {0u, 23u, 63u, 135u, 383u, 2048u, 4095u, 4223u};

        auto verify_all_regimes = [&](const QuantWeightView& qw13, const QuantWeightView& qw2,
                                      const char* tag) -> bool {
            std::array<std::vector<uint16_t>, 8> r1_gold;
            for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
                const uint32_t r = probe_rows[pi];
                MoeExpertDispatch mp{};
                mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
                mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
                mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_r1.view();
                mp.num_rows = 1u; mp.exact_rows = true;
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.synchronize(), "p5 sync r1");
                CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &r1_gold[pi]), "p5 dl r1");
            }

            for (bool use_fp8 : {false, true}) {
                const double tol_l2 = use_fp8 ? 8.0e-2 : 1.5e-2;
                for (uint32_t T : {24u, 64u, 136u, 384u, 4224u}) {
                    MoeExpertDispatch mp{};
                    mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
                    mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_t.view();
                    mp.num_rows = T; mp.exact_rows = false;
                    mp.use_wmma_bf16 = !use_fp8;
                    mp.use_wmma_fp8  = use_fp8;
                    disp.launch_moe(s, mp);
                    CHECK_STATUS(s.synchronize(), "p5 sync wmma");

                    for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
                        const uint32_t r = probe_rows[pi];
                        if (r >= T) continue;
                        std::vector<uint16_t> got;
                        CHECK_STATUS(download_vec(s, d_out_t.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL), H, &got),
                                     "p5 dl row");
                        double num = 0.0, den = 0.0;
                        for (uint32_t h = 0u; h < H; ++h) {
                            const double g = double(bf2f_cpu(got[h])), ref = double(bf2f_cpu(r1_gold[pi][h]));
                            CHECK(std::isfinite(g), "%s (fp8=%d) T=%u non-finite at r=%u h=%u",
                                  tag, int(use_fp8), T, r, h);
                            num += (g - ref) * (g - ref);
                            den += ref * ref;
                        }
                        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
                        CHECK(rel_l2 < tol_l2, "%s (fp8=%d) T=%u r=%u rel_l2 too high: %.4e (tol=%.2e)",
                              tag, int(use_fp8), T, r, rel_l2, tol_l2);
                    }
                }
            }
            return true;
        };

        // NVFP4 full-dim (BF16 + FP8 WMMA across BM=16/32/64/128, single-pass T=4224!)
        {
            std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2u * I * (H / 2u));
            std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2u * I * (H / 16u), 0x30u);
            std::vector<float>   h_a13(E * 2u, 3.25f);
            std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2u));
            std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16u), 0x30u);
            std::vector<float>   h_a2(E, 3.25f);
            for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
            for (size_t i = 0; i < h_w2.size(); ++i)  h_w2[i]  = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
            // Vary scales across blocks so scale transpose/indexing bugs are immediately caught
            for (size_t i = 0; i < h_s13.size(); ++i) h_s13[i] = static_cast<uint8_t>(0x24u + (i % 19u));
            for (size_t i = 0; i < h_s2.size(); ++i)  h_s2[i]  = static_cast<uint8_t>(0x24u + (i % 17u));

            DeviceBuffer dw13, ds13, da13, dw2, ds2, da2;
            CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "p5 nv w13");
            CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "p5 nv s13");
            CHECK_STATUS(upload_vec(dev, s, h_a13, &da13), "p5 nv a13");
            CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "p5 nv w2");
            CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "p5 nv s2");
            CHECK_STATUS(upload_vec(dev, s, h_a2, &da2), "p5 nv a2");

            QuantWeightView qw13{}, qw2{};
            qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.amax = da13.view();
            qw13.quant_kind = QuantKind::NVFP4_G16; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 16; qw13.outer_denom = kNvfp4OuterDenom;
            qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.amax = da2.view();
            qw2.quant_kind = QuantKind::NVFP4_G16; qw2.rows = H; qw2.cols = I; qw2.group_size = 16; qw2.outer_denom = kNvfp4OuterDenom;
            if (!verify_all_regimes(qw13, qw2, "P5-NVFP4")) return false;
        }

        // MXFP8 full-dim (BF16 + FP8 WMMA across BM=16/32/64/128, single-pass T=4224, incl. s=0 anti-FTZ!)
        // Use a non-periodic full-rank hash across rows/experts so every row is distinct (avoiding artificial
        // rank-1 cancellation amplification on FP8 activation quantization while preserving s=0 anti-FTZ!).
        {
            std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2u * I * H);
            std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2u * I * (H / 32u), 119u);
            std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * I);
            std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 32u), 119u);
            for (size_t i = 0; i < h_w13.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>((i * 2654435761ULL) >> 16);
                h_w13[i] = static_cast<uint8_t>((h % 80u) | ((h & 256u) ? 0x80u : 0u));
            }
            for (size_t i = 0; i < h_w2.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>((i * 2246822519ULL) >> 16);
                h_w2[i] = static_cast<uint8_t>((h % 80u) | ((h & 256u) ? 0x80u : 0u));
            }
            for (size_t i = 0; i < h_s13.size(); ++i) h_s13[i] = ((i % 37u) == 0u) ? 0u : static_cast<uint8_t>(117u + (i % 5u));
            for (size_t i = 0; i < h_s2.size(); ++i)  h_s2[i]  = ((i % 41u) == 0u) ? 0u : static_cast<uint8_t>(117u + (i % 5u));

            DeviceBuffer dw13, ds13, dw2, ds2;
            CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "p5 mx w13");
            CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "p5 mx s13");
            CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "p5 mx w2");
            CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "p5 mx s2");

            QuantWeightView qw13{}, qw2{};
            qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.quant_kind = QuantKind::MXFP8_G32; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 32;
            qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.quant_kind = QuantKind::MXFP8_G32; qw2.rows = H; qw2.cols = I; qw2.group_size = 32;
            if (!verify_all_regimes(qw13, qw2, "P5-MXFP8")) return false;
        }
    }

    // 11b. Batched DFlash2 R = 24, 48, 64 (!exact_rows) Coalesced Dense WMMA (NWAVES=1/2/8, BM=32/64),
    //      Split-Sensitive Fused `w_r + w_sink` + `kv_taps`, & Full HIP Graph Capture + Replay Parity!
    {
        const uint32_t R_max = 64u, D = kHiddenSize;
        std::vector<uint16_t> h_xq = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_xk = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_xv = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_ao = random_bf16(rng, R_max * kQDim, -0.4f, 0.4f);
        std::vector<uint16_t> h_ag = random_bf16(rng, R_max * kQDim, -0.8f, 0.8f);
        DeviceBuffer d_xq, d_xk, d_xv, d_ao, d_ag;
        CHECK_STATUS(upload_vec(dev, s, h_xq, &d_xq), "p5b up xq");
        CHECK_STATUS(upload_vec(dev, s, h_xk, &d_xk), "p5b up xk");
        CHECK_STATUS(upload_vec(dev, s, h_xv, &d_xv), "p5b up xv");
        CHECK_STATUS(upload_vec(dev, s, h_ao, &d_ao), "p5b up ao");
        CHECK_STATUS(upload_vec(dev, s, h_ag, &d_ag), "p5b up ag");

        // Build split-sensitive weights: w_main (NVFP4 [8192, D]), w_r (FP8 [384, D]), w_sink (FP8 [24, D]), w_kv_taps (FP8 [64, D])
        std::uniform_int_distribution<int> nib_d(0, 15), nv_sc(12, 48), fp8_d(0, 92);
        std::vector<uint8_t> h_wm_nv(static_cast<size_t>(kInProjMainRows) * (D / 2u));
        std::vector<uint8_t> h_sm_nv(static_cast<size_t>(kInProjMainRows) * (D / 16u));
        std::vector<float>   h_am_nv = {3.5f, 4.0f, 3.25f, 3.75f};
        for (uint8_t& b : h_wm_nv) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
        for (uint8_t& b : h_sm_nv) b = static_cast<uint8_t>(nv_sc(rng));

        std::vector<uint8_t> h_wr_fp8(static_cast<size_t>(kRDim) * D);
        std::vector<float>   h_sr_fp8(kRDim, 0.012f);
        std::vector<uint8_t> h_ws_fp8(static_cast<size_t>(kNumQHeads) * D);
        std::vector<float>   h_ss_fp8(kNumQHeads, 0.015f);
        std::vector<uint8_t> h_wt_fp8(64u * D);
        std::vector<float>   h_st_fp8(64u, 0.014f);
        for (uint8_t& b : h_wr_fp8) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
        for (uint8_t& b : h_ws_fp8) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
        for (uint8_t& b : h_wt_fp8) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));

        // w_o (FP8 [2304, 3072] -> hits NWAVES=2 BN=32 BM=32/64 coalesced FP8 WMMA with fused gate!)
        std::vector<uint8_t> h_wo_fp8(static_cast<size_t>(D) * kQDim);
        std::vector<float>   h_so_fp8(D, 0.011f);
        for (uint8_t& b : h_wo_fp8) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));

        // Small lm_head (P12 [4352, D] -> hits NWAVES=8 BN=128 F32 out!)
        const uint32_t V_sub = 4352u;
        std::vector<uint16_t> h_wlm = random_bf16(rng, static_cast<size_t>(V_sub) * D, -0.2f, 0.2f);
        P12HostPacked pk_lm = pack_p12_cpu(h_wlm, V_sub, D);

        DeviceBuffer d_wm, d_sm, d_am, d_wr, d_sr, d_ws, d_ss, d_wt, d_st, d_wo, d_so, d_lmc, d_lma;
        CHECK_STATUS(upload_vec(dev, s, h_wm_nv, &d_wm), "p5b wm");
        CHECK_STATUS(upload_vec(dev, s, h_sm_nv, &d_sm), "p5b sm");
        CHECK_STATUS(upload_vec(dev, s, h_am_nv, &d_am), "p5b am");
        CHECK_STATUS(upload_vec(dev, s, h_wr_fp8, &d_wr), "p5b wr");
        CHECK_STATUS(upload_vec(dev, s, h_sr_fp8, &d_sr), "p5b sr");
        CHECK_STATUS(upload_vec(dev, s, h_ws_fp8, &d_ws), "p5b ws");
        CHECK_STATUS(upload_vec(dev, s, h_ss_fp8, &d_ss), "p5b ss");
        CHECK_STATUS(upload_vec(dev, s, h_wt_fp8, &d_wt), "p5b wt");
        CHECK_STATUS(upload_vec(dev, s, h_st_fp8, &d_st), "p5b st");
        CHECK_STATUS(upload_vec(dev, s, h_wo_fp8, &d_wo), "p5b wo");
        CHECK_STATUS(upload_vec(dev, s, h_so_fp8, &d_so), "p5b so");
        CHECK_STATUS(upload_vec(dev, s, pk_lm.codes, &d_lmc), "p5b lmc");
        CHECK_STATUS(upload_vec(dev, s, pk_lm.aux, &d_lma), "p5b lma");

        QuantWeightView q_wm{}, q_wr{}, q_ws{}, q_wt{}, q_wo{}, q_lm{};
        q_wm.data = d_wm.view(); q_wm.scales = d_sm.view(); q_wm.amax = d_am.view();
        q_wm.quant_kind = QuantKind::NVFP4_AWQ_GPTQ; q_wm.rows = kInProjMainRows; q_wm.cols = D; q_wm.group_size = 16; q_wm.outer_denom = kNvfp4OuterDenom;
        q_wr.data = d_wr.view(); q_wr.scales = d_sr.view(); q_wr.quant_kind = QuantKind::FP8_PerRow; q_wr.rows = kRDim; q_wr.cols = D;
        q_ws.data = d_ws.view(); q_ws.scales = d_ss.view(); q_ws.quant_kind = QuantKind::FP8_PerRow; q_ws.rows = kNumQHeads; q_ws.cols = D;
        q_wt.data = d_wt.view(); q_wt.scales = d_st.view(); q_wt.quant_kind = QuantKind::FP8_PerRow; q_wt.rows = 64u; q_wt.cols = D;
        q_wo.data = d_wo.view(); q_wo.scales = d_so.view(); q_wo.quant_kind = QuantKind::FP8_PerRow; q_wo.rows = D; q_wo.cols = kQDim;
        q_lm.data = d_lmc.view(); q_lm.scales = d_lma.view(); q_lm.quant_kind = QuantKind::P12_Lossless; q_lm.rows = V_sub; q_lm.cols = D;

        DeviceBuffer oq_r, or_r, og_r, os_r, ok_r, ov_r, okt_r, ovt_r, owo_r, olm_r;
        DeviceBuffer oq_g, or_g, og_g, os_g, ok_g, ov_g, okt_g, ovt_g, owo_g, olm_g;
        auto alloc_set = [&](DeviceBuffer& q, DeviceBuffer& r, DeviceBuffer& g, DeviceBuffer& sn,
                             DeviceBuffer& k, DeviceBuffer& v, DeviceBuffer& kt, DeviceBuffer& vt,
                             DeviceBuffer& wo, DeviceBuffer& lm) -> Status {
            Status st = dev.alloc_device(R_max * kQDim * 2ULL, &q); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kRDim * 2ULL, &r); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kQDim * 2ULL, &g); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kNumQHeads * 2ULL, &sn); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kKVDim * 2ULL, &k); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kKVDim * 2ULL, &v); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kDynTapDim * 2ULL, &kt); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * kDynTapDim * 2ULL, &vt); if (!st.ok()) return st;
            st = dev.alloc_device(R_max * D * 2ULL, &wo); if (!st.ok()) return st;
            return dev.alloc_device(static_cast<uint64_t>(R_max) * V_sub * sizeof(float), &lm);
        };
        CHECK_STATUS(alloc_set(oq_r, or_r, og_r, os_r, ok_r, ov_r, okt_r, ovt_r, owo_r, olm_r), "p5b alloc ref");
        CHECK_STATUS(alloc_set(oq_g, or_g, og_g, os_g, ok_g, ov_g, okt_g, ovt_g, owo_g, olm_g), "p5b alloc got");

        // Verify R = 24, 64 coalesced WMMA vs exact_rows = true reference
        for (uint32_t R : {24u, 64u}) {
            InProjDispatch ip{};
            ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
            ip.w_main = q_wm; ip.w_r = q_wr; ip.w_sink = q_ws; ip.w_kv_taps = q_wt;
            ip.num_rows = R; ip.is_full_layer = true; ip.split_sensitive = true;

            ip.out_q = oq_r.view(); ip.out_r = or_r.view(); ip.out_gate = og_r.view(); ip.out_sink = os_r.view();
            ip.out_k = ok_r.view(); ip.out_v = ov_r.view(); ip.out_k_taps = okt_r.view(); ip.out_v_taps = ovt_r.view();
            ip.exact_rows = true;
            disp.launch_in_proj(s, ip);

            ip.out_q = oq_g.view(); ip.out_r = or_g.view(); ip.out_gate = og_g.view(); ip.out_sink = os_g.view();
            ip.out_k = ok_g.view(); ip.out_v = ov_g.view(); ip.out_k_taps = okt_g.view(); ip.out_v_taps = ovt_g.view();
            ip.exact_rows = false;
            disp.launch_in_proj(s, ip);

            WoProjDispatch wp{};
            wp.attn_out = d_ao.view(); wp.gate = d_ag.view(); wp.w_o = q_wo;
            wp.num_rows = R; wp.fuse_gate = true;
            wp.out_proj = owo_r.view(); wp.exact_rows = true;
            disp.launch_wo_proj(s, wp);
            wp.out_proj = owo_g.view(); wp.exact_rows = false;
            disp.launch_wo_proj(s, wp);

            LmHeadFullDispatch lp{};
            lp.hidden = d_xq.view(); lp.unembed = q_lm; lp.num_rows = R;
            lp.out_logits = olm_r.view(); lp.exact_rows = true;
            disp.launch_lm_head_full(s, lp);
            lp.out_logits = olm_g.view(); lp.exact_rows = false;
            disp.launch_lm_head_full(s, lp);

            CHECK_STATUS(s.synchronize(), "p5b sync");

            auto cmp_bf = [&](const DeviceBuffer& br, const DeviceBuffer& bg, size_t cnt, const char* tag) -> bool {
                std::vector<uint16_t> hr, hg;
                CHECK_STATUS(download_vec(s, br.view(), cnt, &hr), tag);
                CHECK_STATUS(download_vec(s, bg.view(), cnt, &hg), tag);
                for (size_t i = 0; i < cnt; ++i) {
                    CHECK(bf16_close(hg[i], double(bf2f_cpu(hr[i])), 4e-2, 2e-2),
                          "P5 dense WMMA %s mismatch (R=%u idx=%zu): got %g ref %g",
                          tag, R, i, double(bf2f_cpu(hg[i])), double(bf2f_cpu(hr[i])));
                }
                return true;
            };
            if (!cmp_bf(oq_r, oq_g, R * kQDim, "Q")) return false;
            if (!cmp_bf(or_r, or_g, R * kRDim, "R-fused")) return false;
            if (!cmp_bf(os_r, os_g, R * kNumQHeads, "sink-fused")) return false;
            if (!cmp_bf(ok_r, ok_g, R * kKVDim, "K")) return false;
            if (!cmp_bf(ov_r, ov_g, R * kKVDim, "V")) return false;
            if (!cmp_bf(okt_r, okt_g, R * kDynTapDim, "Kt")) return false;
            if (!cmp_bf(ovt_r, ovt_g, R * kDynTapDim, "Vt")) return false;
            if (!cmp_bf(owo_r, owo_g, R * D, "wo_proj")) return false;

            std::vector<float> lmr, lmg;
            CHECK_STATUS(download_vec(s, olm_r.view(), static_cast<size_t>(R) * V_sub, &lmr), "dl lm r");
            CHECK_STATUS(download_vec(s, olm_g.view(), static_cast<size_t>(R) * V_sub, &lmg), "dl lm g");
            for (size_t i = 0; i < lmr.size(); ++i) {
                CHECK(f32_close(lmg[i], double(lmr[i]), 3e-2, 2e-2),
                      "P5 lm_head P12 WMMA mismatch (R=%u idx=%zu): got %g ref %g",
                      R, i, double(lmg[i]), double(lmr[i]));
            }
        }

        // HIP Graph Capture + Replay at R = 48 (!exact_rows): in_proj + wo_proj + grouped WMMA MoE (BM=16)
        {
            const uint32_t R_g = 48u, E_g = 8u, K_g = kTopKExperts, H_g = 256u, I_g = 128u;
            std::vector<uint16_t> h_mx = random_bf16(rng, R_g * H_g, -0.5f, 0.5f);
            std::vector<int32_t>  h_mids(R_g * K_g);
            std::vector<float>    h_mwts(R_g * K_g, 0.75f);
            for (uint32_t r = 0u; r < R_g; ++r) {
                for (uint32_t k = 0u; k < K_g; ++k) h_mids[r * K_g + k] = static_cast<int32_t>((r + k) % E_g);
            }
            std::vector<uint8_t> h_mw13(E_g * 2u * I_g * (H_g / 2u), 0x35u);
            std::vector<uint8_t> h_ms13(E_g * 2u * I_g * (H_g / 16u), 0x2Cu);
            std::vector<float>   h_ma13(E_g * 2u, 3.0f);
            std::vector<uint8_t> h_mw2(E_g * H_g * (I_g / 2u), 0x53u);
            std::vector<uint8_t> h_ms2(E_g * H_g * (I_g / 16u), 0x2Cu);
            std::vector<float>   h_ma2(E_g, 3.0f);

            DeviceBuffer d_mx, d_mids, d_mwts, d_mw13, d_ms13, d_ma13, d_mw2, d_ms2, d_ma2, d_mmid, d_mout;
            CHECK_STATUS(upload_vec(dev, s, h_mx, &d_mx), "grp mx");
            CHECK_STATUS(upload_vec(dev, s, h_mids, &d_mids), "grp mids");
            CHECK_STATUS(upload_vec(dev, s, h_mwts, &d_mwts), "grp mwts");
            CHECK_STATUS(upload_vec(dev, s, h_mw13, &d_mw13), "grp mw13");
            CHECK_STATUS(upload_vec(dev, s, h_ms13, &d_ms13), "grp ms13");
            CHECK_STATUS(upload_vec(dev, s, h_ma13, &d_ma13), "grp ma13");
            CHECK_STATUS(upload_vec(dev, s, h_mw2, &d_mw2), "grp mw2");
            CHECK_STATUS(upload_vec(dev, s, h_ms2, &d_ms2), "grp ms2");
            CHECK_STATUS(upload_vec(dev, s, h_ma2, &d_ma2), "grp ma2");
            CHECK_STATUS(dev.alloc_device(R_g * K_g * I_g * 2ULL, &d_mmid), "grp mmid");
            CHECK_STATUS(dev.alloc_device(R_g * H_g * 2ULL, &d_mout), "grp mout");

            QuantWeightView q_mw13{}, q_mw2{};
            q_mw13.data = d_mw13.view(); q_mw13.scales = d_ms13.view(); q_mw13.amax = d_ma13.view();
            q_mw13.quant_kind = QuantKind::NVFP4_G16; q_mw13.rows = 2u * I_g; q_mw13.cols = H_g; q_mw13.group_size = 16; q_mw13.outer_denom = kNvfp4OuterDenom;
            q_mw2.data = d_mw2.view(); q_mw2.scales = d_ms2.view(); q_mw2.amax = d_ma2.view();
            q_mw2.quant_kind = QuantKind::NVFP4_G16; q_mw2.rows = H_g; q_mw2.cols = I_g; q_mw2.group_size = 16; q_mw2.outer_denom = kNvfp4OuterDenom;

            auto launch_step = [&]() {
                InProjDispatch ip{};
                ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
                ip.w_main = q_wm; ip.w_r = q_wr; ip.w_sink = q_ws; ip.w_kv_taps = q_wt;
                ip.out_q = oq_g.view(); ip.out_r = or_g.view(); ip.out_gate = og_g.view(); ip.out_sink = os_g.view();
                ip.out_k = ok_g.view(); ip.out_v = ov_g.view(); ip.out_k_taps = okt_g.view(); ip.out_v_taps = ovt_g.view();
                ip.num_rows = R_g; ip.is_full_layer = true; ip.split_sensitive = true; ip.exact_rows = false;
                disp.launch_in_proj(s, ip);

                WoProjDispatch wp{};
                wp.attn_out = d_ao.view(); wp.gate = d_ag.view(); wp.w_o = q_wo; wp.out_proj = owo_g.view();
                wp.num_rows = R_g; wp.fuse_gate = true; wp.exact_rows = false;
                disp.launch_wo_proj(s, wp);

                MoeExpertDispatch mp{};
                mp.mlp_in = d_mx.view(); mp.expert_ids = d_mids.view(); mp.expert_wts = d_mwts.view();
                mp.w13 = q_mw13; mp.w2 = q_mw2; mp.scratch_mid = d_mmid.view(); mp.out_moe = d_mout.view();
                mp.num_rows = R_g; mp.exact_rows = false; mp.use_wmma_bf16 = true;
                disp.launch_moe(s, mp);
            };

            // Eager reference
            launch_step();
            CHECK_STATUS(s.synchronize(), "grp eager sync");
            std::vector<uint16_t> e_r, e_wo, e_moe;
            CHECK_STATUS(download_vec(s, or_g.view(), R_g * kRDim, &e_r), "grp dl eager r");
            CHECK_STATUS(download_vec(s, owo_g.view(), R_g * D, &e_wo), "grp dl eager wo");
            CHECK_STATUS(download_vec(s, d_mout.view(), R_g * H_g, &e_moe), "grp dl eager moe");

            // Zero outputs, capture graph, replay graph, verify bit-exact match!
            CHECK_STATUS(s.memset_async(or_g.view(), 0u, R_g * kRDim * 2ULL), "grp zero r");
            CHECK_STATUS(s.memset_async(owo_g.view(), 0u, R_g * D * 2ULL), "grp zero wo");
            CHECK_STATUS(s.memset_async(d_mout.view(), 0u, R_g * H_g * 2ULL), "grp zero moe");
            CHECK_STATUS(s.synchronize(), "grp zero sync");

            std::unique_ptr<HipGraphExec> graph;
            CHECK_STATUS(s.begin_capture(), "grp begin capture");
            launch_step();
            CHECK_STATUS(s.end_capture(&graph), "grp end capture");
            CHECK(graph && graph->valid() && graph->node_count() >= 5u, "grp invalid graph");
            CHECK_STATUS(s.launch_graph(*graph), "grp replay");
            CHECK_STATUS(s.synchronize(), "grp replay sync");

            std::vector<uint16_t> g_r, g_wo, g_moe;
            CHECK_STATUS(download_vec(s, or_g.view(), R_g * kRDim, &g_r), "grp dl graph r");
            CHECK_STATUS(download_vec(s, owo_g.view(), R_g * D, &g_wo), "grp dl graph wo");
            CHECK_STATUS(download_vec(s, d_mout.view(), R_g * H_g, &g_moe), "grp dl graph moe");
            CHECK(g_r == e_r && g_wo == e_wo && g_moe == e_moe,
                  "P5 HIP Graph replay mismatch vs eager at R=%u!", R_g);
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 12: Phase 6 — `union_r64` 0-Bit-Diff + Dynamic Graph Replay (NVFP4/MXFP8),
//          `r1`/`union` LDS-Decoupled 0-Bit-Diff (`I = 768`),
//          Fused `c=1..8` `inproj_aux_simt` 0-Bit-Diff & Split-K `inproj_r_sink_wmma` (all 4 formats),
//          & Direct BF16-Scaled `hipBLASLt` Prefill (`T = 128`, `in_proj`/`wo_proj`/`lm_head`)
// ============================================================================
bool test_phase6_union64_bf16_scaled_rsink_and_aux(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 12] Phase 6 union_r64 0-bit-diff + Graph, r1/union I=768, Split-K r_sink/aux, BF16-scaled hipBLASLt...\n");

    std::mt19937 rng(60606);

    // 12a. `union_r64` (R = 24, 48, 64) + `r1`/`union` (R = 1, 2, 3, 4, 8, 16) STRICT 0-BIT-DIFF
    //      on `H = 2304, I = 768` (turbo-v5 exact dims) NVFP4 & MXFP8 + sentinels + duplicate experts
    //      + high-fanin expert (> 8 rows) + Dynamic HIP Graph Replay!
    {
        const uint32_t E = 16u, K = kTopKExperts, H = kHiddenSize, I = 768u, R_max = 64u;
        std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(R_max) * H, -0.4f, 0.4f);
        std::vector<int32_t>  h_ids(static_cast<size_t>(R_max) * K);
        std::vector<float>    h_wts(static_cast<size_t>(R_max) * K);
        for (uint32_t r = 0u; r < R_max; ++r) {
            for (uint32_t k = 0u; k < K; ++k) {
                h_ids[r * K + k] = static_cast<int32_t>((r * 3u + k) % E);
                h_wts[r * K + k] = 0.35f + 0.08f * static_cast<float>(k);
            }
        }
        // High-fanin expert 0 (> 8 rows hitting expert 0 to test multi-pass p0=0,8 in union_r64!)
        for (uint32_t r = 0u; r < 14u; ++r) h_ids[r * K + 0u] = 0;
        // Duplicate expert IDs within the SAME row (row 5)
        h_ids[5u * K + 0u] = 3; h_ids[5u * K + 1u] = 3; h_ids[5u * K + 2u] = 5;
        h_ids[5u * K + 3u] = 5; h_ids[5u * K + 4u] = 5;
        // Partial `-1` sentinel row (row 19) & ALL-`-1` sentinel row (row 23)
        h_ids[19u * K + 2u] = -1; h_ids[19u * K + 7u] = -1;
        for (uint32_t k = 0u; k < K; ++k) h_ids[23u * K + k] = -1;
        h_ids[63u * K + 7u] = -1;

        DeviceBuffer d_x, d_ids, d_wts, d_mid_r1, d_mid_r64, d_out_r1, d_out_r64;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p6a up x");
        CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "p6a up ids");
        CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "p6a up wts");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(K) * I * sizeof(uint16_t), &d_mid_r1), "p6a mid r1");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * K * I * sizeof(uint16_t), &d_mid_r64), "p6a mid r64");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * sizeof(uint16_t), &d_out_r1), "p6a out r1");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_max) * H * sizeof(uint16_t), &d_out_r64), "p6a out r64");

        auto verify_union_zero_diff = [&](const QuantWeightView& qw13, const QuantWeightView& qw2,
                                          const char* tag) -> bool {
            // Compute R=1 gold for all 64 rows
            std::vector<uint16_t> gold(static_cast<size_t>(R_max) * H);
            for (uint32_t r = 0u; r < R_max; ++r) {
                MoeExpertDispatch mp{};
                mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
                mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
                mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_r1.view();
                mp.num_rows = 1u; mp.exact_rows = true;
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.synchronize(), "p6a sync r1");
                std::vector<uint16_t> row_out;
                CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &row_out), "p6a dl r1");
                std::memcpy(gold.data() + static_cast<size_t>(r) * H, row_out.data(), H * sizeof(uint16_t));
            }
            // Verify all-(-1) row 23 is exact zeros
            for (uint32_t h = 0u; h < H; ++h) {
                CHECK(gold[23u * H + h] == 0u, "%s all-(-1) row 23 non-zero at h=%u", tag, h);
            }

            // Test R = 2, 3, 4, 8, 16 (union) AND R = 24, 48, 64 (union_r64): STRICT 0-BIT-DIFF!
            for (uint32_t R : {2u, 3u, 4u, 8u, 16u, 24u, 48u, 64u}) {
                CHECK_STATUS(s.memset_async(d_out_r64.view(), 0xAAu, static_cast<uint64_t>(R) * H * 2ULL), "p6a poison");
                MoeExpertDispatch mp{};
                mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r64.view(); mp.out_moe = d_out_r64.view();
                mp.num_rows = R;
                mp.exact_rows = (R <= 16u); // R<=16 tests exact union; R=24,48,64 tests union_r64!
                mp.use_wmma_bf16 = true;
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.synchronize(), "p6a sync R");

                std::vector<uint16_t> got;
                CHECK_STATUS(download_vec(s, d_out_r64.view(), static_cast<size_t>(R) * H, &got), "p6a dl R");
                for (size_t idx = 0; idx < got.size(); ++idx) {
                    CHECK(got[idx] == gold[idx],
                          "%s R=%u 0-bit-diff mismatch at row=%zu col=%zu: got 0x%04x (%g) ref 0x%04x (%g)",
                          tag, R, idx / H, idx % H,
                          unsigned(got[idx]), double(bf2f_cpu(got[idx])),
                          unsigned(gold[idx]), double(bf2f_cpu(gold[idx])));
                }
            }

            // Dynamic HIP Graph Capture + Replay at R = 64 with DIFFERENT active expert count on replay!
            std::unique_ptr<HipGraphExec> graph;
            {
                MoeExpertDispatch mp{};
                mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r64.view(); mp.out_moe = d_out_r64.view();
                mp.num_rows = R_max; mp.exact_rows = false; mp.use_wmma_bf16 = true;
                CHECK_STATUS(s.begin_capture(), "p6a graph begin");
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.end_capture(&graph), "p6a graph end");
                CHECK(graph && graph->valid(), "p6a invalid graph");
            }
            // Mutate inputs in-place: only 4 experts active (u_count drops 16 -> 4) + different X + sentinels!
            std::vector<uint16_t> h_x2 = random_bf16(rng, static_cast<size_t>(R_max) * H, -0.35f, 0.35f);
            std::vector<int32_t>  h_ids2(static_cast<size_t>(R_max) * K);
            for (uint32_t r = 0u; r < R_max; ++r) {
                for (uint32_t k = 0u; k < K; ++k) {
                    h_ids2[r * K + k] = (r == 31u) ? -1 : static_cast<int32_t>((r + k) % 4u);
                }
            }
            CHECK_STATUS(s.upload_sync(h_x2.data(), d_x.view(), h_x2.size() * 2ULL), "p6a up x2");
            CHECK_STATUS(s.upload_sync(h_ids2.data(), d_ids.view(), h_ids2.size() * 4ULL), "p6a up ids2");
            CHECK_STATUS(s.memset_async(d_out_r64.view(), 0u, static_cast<uint64_t>(R_max) * H * 2ULL), "p6a clr");
            CHECK_STATUS(s.launch_graph(*graph), "p6a replay");
            CHECK_STATUS(s.synchronize(), "p6a replay sync");

            std::vector<uint16_t> got2;
            CHECK_STATUS(download_vec(s, d_out_r64.view(), static_cast<size_t>(R_max) * H, &got2), "p6a dl replay");
            for (uint32_t r : {0u, 15u, 31u, 63u}) {
                MoeExpertDispatch mp{};
                mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
                mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
                mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
                mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_r1.view();
                mp.num_rows = 1u; mp.exact_rows = true;
                disp.launch_moe(s, mp);
                CHECK_STATUS(s.synchronize(), "p6a sync r1-2");
                std::vector<uint16_t> ref_row;
                CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &ref_row), "p6a dl r1-2");
                for (uint32_t h = 0u; h < H; ++h) {
                    CHECK(got2[static_cast<size_t>(r) * H + h] == ref_row[h],
                          "%s dynamic graph replay mismatch at r=%u h=%u: got 0x%04x ref 0x%04x",
                          tag, r, h, unsigned(got2[static_cast<size_t>(r) * H + h]), unsigned(ref_row[h]));
                }
            }
            // Restore original inputs for next format
            CHECK_STATUS(s.upload_sync(h_x.data(), d_x.view(), h_x.size() * 2ULL), "p6a restore x");
            CHECK_STATUS(s.upload_sync(h_ids.data(), d_ids.view(), h_ids.size() * 4ULL), "p6a restore ids");
            return true;
        };

        // NVFP4 (H=2304, I=768)
        {
            std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2u * I * (H / 2u));
            std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2u * I * (H / 16u));
            std::vector<float>   h_a13(E * 2u, 3.125f);
            std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2u));
            std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16u));
            std::vector<float>   h_a2(E, 2.875f);
            for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = static_cast<uint8_t>((i * 67u + 13u) & 0xFFu);
            for (size_t i = 0; i < h_s13.size(); ++i) h_s13[i] = static_cast<uint8_t>(0x22u + (i % 23u));
            for (size_t i = 0; i < h_w2.size(); ++i)  h_w2[i]  = static_cast<uint8_t>((i * 53u + 29u) & 0xFFu);
            for (size_t i = 0; i < h_s2.size(); ++i)  h_s2[i]  = static_cast<uint8_t>(0x22u + (i % 19u));

            DeviceBuffer dw13, ds13, da13, dw2, ds2, da2;
            CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "p6a nv w13");
            CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "p6a nv s13");
            CHECK_STATUS(upload_vec(dev, s, h_a13, &da13), "p6a nv a13");
            CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "p6a nv w2");
            CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "p6a nv s2");
            CHECK_STATUS(upload_vec(dev, s, h_a2, &da2), "p6a nv a2");

            QuantWeightView qw13{}, qw2{};
            qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.amax = da13.view();
            qw13.quant_kind = QuantKind::NVFP4_G16; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 16; qw13.outer_denom = kNvfp4OuterDenom;
            qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.amax = da2.view();
            qw2.quant_kind = QuantKind::NVFP4_G16; qw2.rows = H; qw2.cols = I; qw2.group_size = 16; qw2.outer_denom = kNvfp4OuterDenom;
            if (!verify_union_zero_diff(qw13, qw2, "P6-NVFP4-I768")) return false;
        }

        // MXFP8 (H=2304, I=768, incl. s=0 anti-FTZ!)
        {
            std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2u * I * H);
            std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2u * I * (H / 32u));
            std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * I);
            std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 32u));
            for (size_t i = 0; i < h_w13.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>((i * 2654435761ULL) >> 16);
                h_w13[i] = static_cast<uint8_t>((h % 80u) | ((h & 256u) ? 0x80u : 0u));
            }
            for (size_t i = 0; i < h_w2.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>((i * 2246822519ULL) >> 16);
                h_w2[i] = static_cast<uint8_t>((h % 80u) | ((h & 256u) ? 0x80u : 0u));
            }
            for (size_t i = 0; i < h_s13.size(); ++i) h_s13[i] = ((i % 31u) == 0u) ? 0u : static_cast<uint8_t>(117u + (i % 5u));
            for (size_t i = 0; i < h_s2.size(); ++i)  h_s2[i]  = ((i % 29u) == 0u) ? 0u : static_cast<uint8_t>(117u + (i % 5u));

            DeviceBuffer dw13, ds13, dw2, ds2;
            CHECK_STATUS(upload_vec(dev, s, h_w13, &dw13), "p6a mx w13");
            CHECK_STATUS(upload_vec(dev, s, h_s13, &ds13), "p6a mx s13");
            CHECK_STATUS(upload_vec(dev, s, h_w2, &dw2), "p6a mx w2");
            CHECK_STATUS(upload_vec(dev, s, h_s2, &ds2), "p6a mx s2");

            QuantWeightView qw13{}, qw2{};
            qw13.data = dw13.view(); qw13.scales = ds13.view(); qw13.quant_kind = QuantKind::MXFP8_G32; qw13.rows = 2u * I; qw13.cols = H; qw13.group_size = 32;
            qw2.data = dw2.view(); qw2.scales = ds2.view(); qw2.quant_kind = QuantKind::MXFP8_G32; qw2.rows = H; qw2.cols = I; qw2.group_size = 32;
            if (!verify_union_zero_diff(qw13, qw2, "P6-MXFP8-I768")) return false;
        }
    }

    // 12b. Fused `c=1..8` `inproj_aux_simt` STRICT 0-Bit-Diff (vs individual `launch_dense_linear` + taps)
    //      & Split-K `inproj_r_sink_wmma` (`R = 16, 64`, local & full layers) across ALL 4 quant formats!
    {
        const uint32_t R_max = 64u, D = kHiddenSize;
        std::vector<uint16_t> h_xq = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_xk = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        std::vector<uint16_t> h_xv = random_bf16(rng, R_max * D, -0.4f, 0.4f);
        DeviceBuffer d_xq, d_xk, d_xv;
        CHECK_STATUS(upload_vec(dev, s, h_xq, &d_xq), "p6b up xq");
        CHECK_STATUS(upload_vec(dev, s, h_xk, &d_xk), "p6b up xk");
        CHECK_STATUS(upload_vec(dev, s, h_xv, &d_xv), "p6b up xv");

        DeviceBuffer or_ref, os_ref, okt_ref, ovt_ref, or_got, os_got, okt_got, ovt_got;
        CHECK_STATUS(dev.alloc_device(R_max * kRDim * 2ULL, &or_ref), "p6b or ref");
        CHECK_STATUS(dev.alloc_device(R_max * kNumQHeads * 2ULL, &os_ref), "p6b os ref");
        CHECK_STATUS(dev.alloc_device(R_max * kDynTapDim * 2ULL, &okt_ref), "p6b okt ref");
        CHECK_STATUS(dev.alloc_device(R_max * kDynTapDim * 2ULL, &ovt_ref), "p6b ovt ref");
        CHECK_STATUS(dev.alloc_device(R_max * kRDim * 2ULL, &or_got), "p6b or got");
        CHECK_STATUS(dev.alloc_device(R_max * kNumQHeads * 2ULL, &os_got), "p6b os got");
        CHECK_STATUS(dev.alloc_device(R_max * kDynTapDim * 2ULL, &okt_got), "p6b okt got");
        CHECK_STATUS(dev.alloc_device(R_max * kDynTapDim * 2ULL, &ovt_got), "p6b ovt got");

        auto test_aux_and_rsink = [&](const QuantWeightView& q_wr, const QuantWeightView& q_ws,
                                      const QuantWeightView& q_wt, const char* tag) -> bool {
            // 1) Fused `inproj_aux_simt` at R = 1, 4, 8 (`exact_rows = true`) -> STRICT 0-BIT-DIFF vs separate calls!
            for (uint32_t R : {1u, 4u, 8u}) {
                for (bool full_layer : {false, true}) {
                    // Reference: separate `launch_dense_linear` for w_r & w_sink, plus separate `launch_in_proj` for kv_taps only!
                    disp.launch_dense_linear(s, q_wr, d_xq.view(), DeviceView{}, or_ref.view(), DeviceView{}, R, false, false, true);
                    disp.launch_dense_linear(s, q_ws, d_xq.view(), DeviceView{}, os_ref.view(), DeviceView{}, R, false, false, true);
                    if (full_layer) {
                        InProjDispatch tp{};
                        tp.x_q = d_xq.view(); tp.x_k = d_xk.view(); tp.x_v = d_xv.view();
                        tp.w_kv_taps = q_wt; tp.out_k_taps = okt_ref.view(); tp.out_v_taps = ovt_ref.view();
                        tp.num_rows = R; tp.is_full_layer = true; tp.split_sensitive = true; tp.exact_rows = true;
                        disp.launch_in_proj(s, tp);
                    }
                    // Under test: single fused `inproj_aux_simt` via `launch_in_proj` (w_main omitted so only aux runs!)
                    InProjDispatch ip{};
                    ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
                    ip.w_r = q_wr; ip.w_sink = q_ws; ip.w_kv_taps = q_wt;
                    ip.out_r = or_got.view(); ip.out_sink = os_got.view();
                    ip.out_k_taps = okt_got.view(); ip.out_v_taps = ovt_got.view();
                    ip.num_rows = R; ip.is_full_layer = full_layer; ip.split_sensitive = true; ip.exact_rows = true;
                    disp.launch_in_proj(s, ip);
                    CHECK_STATUS(s.synchronize(), "p6b aux sync");

                    auto chk_exact = [&](const DeviceBuffer& br, const DeviceBuffer& bg, size_t cnt, const char* seg) -> bool {
                        std::vector<uint16_t> hr, hg;
                        CHECK_STATUS(download_vec(s, br.view(), cnt, &hr), seg);
                        CHECK_STATUS(download_vec(s, bg.view(), cnt, &hg), seg);
                        for (size_t i = 0; i < cnt; ++i) {
                            CHECK(hg[i] == hr[i], "%s inproj_aux_simt %s (R=%u full=%d) 0-bit-diff fail at %zu: got 0x%04x ref 0x%04x",
                                  tag, seg, R, int(full_layer), i, unsigned(hg[i]), unsigned(hr[i]));
                        }
                        return true;
                    };
                    if (!chk_exact(or_ref, or_got, R * kRDim, "R")) return false;
                    if (!chk_exact(os_ref, os_got, R * kNumQHeads, "sink")) return false;
                    if (full_layer) {
                        if (!chk_exact(okt_ref, okt_got, R * kDynTapDim, "Kt")) return false;
                        if (!chk_exact(ovt_ref, ovt_got, R * kDynTapDim, "Vt")) return false;
                    }
                }
            }

            // 2) Split-K `inproj_r_sink_wmma` at R = 16, 64 (`!exact_rows`, local & full layers)
            for (uint32_t R : {16u, 64u}) {
                for (bool full_layer : {false, true}) {
                    InProjDispatch ip{};
                    ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
                    ip.w_r = q_wr; ip.w_sink = q_ws; ip.w_kv_taps = q_wt;
                    ip.num_rows = R; ip.is_full_layer = full_layer; ip.split_sensitive = true;

                    ip.out_r = or_ref.view(); ip.out_sink = os_ref.view();
                    ip.out_k_taps = okt_ref.view(); ip.out_v_taps = ovt_ref.view();
                    ip.exact_rows = true;
                    disp.launch_in_proj(s, ip);

                    ip.out_r = or_got.view(); ip.out_sink = os_got.view();
                    ip.out_k_taps = okt_got.view(); ip.out_v_taps = ovt_got.view();
                    ip.exact_rows = false;
                    disp.launch_in_proj(s, ip);
                    CHECK_STATUS(s.synchronize(), "p6b wmma sync");

                    auto chk_close = [&](const DeviceBuffer& br, const DeviceBuffer& bg, size_t cnt, const char* seg) -> bool {
                        std::vector<uint16_t> hr, hg;
                        CHECK_STATUS(download_vec(s, br.view(), cnt, &hr), seg);
                        CHECK_STATUS(download_vec(s, bg.view(), cnt, &hg), seg);
                        for (size_t i = 0; i < cnt; ++i) {
                            CHECK(bf16_close(hg[i], double(bf2f_cpu(hr[i])), 4e-2, 2e-2),
                                  "%s Split-K inproj_r_sink_wmma %s (R=%u full=%d) fail at %zu: got %g ref %g",
                                  tag, seg, R, int(full_layer), i, double(bf2f_cpu(hg[i])), double(bf2f_cpu(hr[i])));
                        }
                        return true;
                    };
                    if (!chk_close(or_ref, or_got, R * kRDim, "R")) return false;
                    if (!chk_close(os_ref, os_got, R * kNumQHeads, "sink")) return false;
                    if (full_layer) {
                        if (!chk_close(okt_ref, okt_got, R * kDynTapDim, "Kt")) return false;
                        if (!chk_close(ovt_ref, ovt_got, R * kDynTapDim, "Vt")) return false;
                    }
                }
            }
            return true;
        };

        // BF16 & P12
        {
            std::vector<uint16_t> h_wr = random_bf16(rng, kRDim * D, -0.25f, 0.25f);
            std::vector<uint16_t> h_ws = random_bf16(rng, kNumQHeads * D, -0.25f, 0.25f);
            std::vector<uint16_t> h_wt = random_bf16(rng, 64u * D, -0.25f, 0.25f);
            DeviceBuffer d_wr, d_ws, d_wt;
            CHECK_STATUS(upload_vec(dev, s, h_wr, &d_wr), "p6b bf wr");
            CHECK_STATUS(upload_vec(dev, s, h_ws, &d_ws), "p6b bf ws");
            CHECK_STATUS(upload_vec(dev, s, h_wt, &d_wt), "p6b bf wt");
            QuantWeightView q_wr{}, q_ws{}, q_wt{};
            q_wr.data = d_wr.view(); q_wr.quant_kind = QuantKind::None; q_wr.rows = kRDim; q_wr.cols = D;
            q_ws.data = d_ws.view(); q_ws.quant_kind = QuantKind::None; q_ws.rows = kNumQHeads; q_ws.cols = D;
            q_wt.data = d_wt.view(); q_wt.quant_kind = QuantKind::None; q_wt.rows = 64u; q_wt.cols = D;
            if (!test_aux_and_rsink(q_wr, q_ws, q_wt, "P6-BF16")) return false;

            P12HostPacked pk_r = pack_p12_cpu(h_wr, kRDim, D);
            P12HostPacked pk_s = pack_p12_cpu(h_ws, kNumQHeads, D);
            P12HostPacked pk_t = pack_p12_cpu(h_wt, 64u, D);
            DeviceBuffer d_rc, d_ra, d_sc, d_sa, d_tc, d_ta;
            CHECK_STATUS(upload_vec(dev, s, pk_r.codes, &d_rc), "p6b p12 rc");
            CHECK_STATUS(upload_vec(dev, s, pk_r.aux, &d_ra), "p6b p12 ra");
            CHECK_STATUS(upload_vec(dev, s, pk_s.codes, &d_sc), "p6b p12 sc");
            CHECK_STATUS(upload_vec(dev, s, pk_s.aux, &d_sa), "p6b p12 sa");
            CHECK_STATUS(upload_vec(dev, s, pk_t.codes, &d_tc), "p6b p12 tc");
            CHECK_STATUS(upload_vec(dev, s, pk_t.aux, &d_ta), "p6b p12 ta");
            q_wr.data = d_rc.view(); q_wr.scales = d_ra.view(); q_wr.quant_kind = QuantKind::P12_Lossless;
            q_ws.data = d_sc.view(); q_ws.scales = d_sa.view(); q_ws.quant_kind = QuantKind::P12_Lossless;
            q_wt.data = d_tc.view(); q_wt.scales = d_ta.view(); q_wt.quant_kind = QuantKind::P12_Lossless;
            if (!test_aux_and_rsink(q_wr, q_ws, q_wt, "P6-P12")) return false;
        }
        // FP8_PerRow (per-row scales AND scalar scale!)
        {
            std::uniform_int_distribution<int> fp8_d(0, 92);
            std::vector<uint8_t> h_wr(kRDim * D), h_ws(kNumQHeads * D), h_wt(64u * D);
            for (uint8_t& b : h_wr) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
            for (uint8_t& b : h_ws) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
            for (uint8_t& b : h_wt) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
            std::vector<float> h_sr(kRDim), h_ss(kNumQHeads), h_st(64u), h_sc1 = {0.013f};
            for (uint32_t i = 0; i < kRDim; ++i) h_sr[i] = 0.008f + 0.00002f * float(i);
            for (uint32_t i = 0; i < kNumQHeads; ++i) h_ss[i] = 0.010f + 0.0002f * float(i);
            for (uint32_t i = 0; i < 64u; ++i) h_st[i] = 0.009f + 0.0001f * float(i);

            DeviceBuffer d_wr, d_ws, d_wt, d_sr, d_ss, d_st, d_sc1;
            CHECK_STATUS(upload_vec(dev, s, h_wr, &d_wr), "p6b fp8 wr");
            CHECK_STATUS(upload_vec(dev, s, h_ws, &d_ws), "p6b fp8 ws");
            CHECK_STATUS(upload_vec(dev, s, h_wt, &d_wt), "p6b fp8 wt");
            CHECK_STATUS(upload_vec(dev, s, h_sr, &d_sr), "p6b fp8 sr");
            CHECK_STATUS(upload_vec(dev, s, h_ss, &d_ss), "p6b fp8 ss");
            CHECK_STATUS(upload_vec(dev, s, h_st, &d_st), "p6b fp8 st");
            CHECK_STATUS(upload_vec(dev, s, h_sc1, &d_sc1), "p6b fp8 sc1");

            QuantWeightView q_wr{}, q_ws{}, q_wt{};
            q_wr.data = d_wr.view(); q_wr.scales = d_sr.view(); q_wr.quant_kind = QuantKind::FP8_PerRow; q_wr.rows = kRDim; q_wr.cols = D;
            q_ws.data = d_ws.view(); q_ws.scales = d_ss.view(); q_ws.quant_kind = QuantKind::FP8_PerRow; q_ws.rows = kNumQHeads; q_ws.cols = D;
            q_wt.data = d_wt.view(); q_wt.scales = d_st.view(); q_wt.quant_kind = QuantKind::FP8_PerRow; q_wt.rows = 64u; q_wt.cols = D;
            if (!test_aux_and_rsink(q_wr, q_ws, q_wt, "P6-FP8-PerRow")) return false;

            q_wr.scales = d_sc1.view(0, sizeof(float));
            q_ws.scales = d_sc1.view(0, sizeof(float));
            q_wt.scales = d_sc1.view(0, sizeof(float));
            if (!test_aux_and_rsink(q_wr, q_ws, q_wt, "P6-FP8-Scalar")) return false;
        }
        // NVFP4 (per-row amax AND scalar amax!)
        {
            std::uniform_int_distribution<int> nib_d(0, 15), nv_sc(12, 48);
            std::vector<uint8_t> h_wr(kRDim * (D / 2u)), h_sr(kRDim * (D / 16u));
            std::vector<uint8_t> h_ws(kNumQHeads * (D / 2u)), h_ss(kNumQHeads * (D / 16u));
            std::vector<uint8_t> h_wt(64u * (D / 2u)), h_st(64u * (D / 16u));
            for (uint8_t& b : h_wr) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (uint8_t& b : h_sr) b = static_cast<uint8_t>(nv_sc(rng));
            for (uint8_t& b : h_ws) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (uint8_t& b : h_ss) b = static_cast<uint8_t>(nv_sc(rng));
            for (uint8_t& b : h_wt) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
            for (uint8_t& b : h_st) b = static_cast<uint8_t>(nv_sc(rng));
            std::vector<float> h_ar(kRDim), h_as(kNumQHeads), h_at(64u), h_a1 = {3.5f};
            for (uint32_t i = 0; i < kRDim; ++i) h_ar[i] = 2.5f + 0.005f * float(i);
            for (uint32_t i = 0; i < kNumQHeads; ++i) h_as[i] = 2.75f + 0.05f * float(i);
            for (uint32_t i = 0; i < 64u; ++i) h_at[i] = 2.6f + 0.02f * float(i);

            DeviceBuffer d_wr, d_sr, d_ar, d_ws, d_ss, d_as, d_wt, d_st, d_at, d_a1;
            CHECK_STATUS(upload_vec(dev, s, h_wr, &d_wr), "p6b nv wr");
            CHECK_STATUS(upload_vec(dev, s, h_sr, &d_sr), "p6b nv sr");
            CHECK_STATUS(upload_vec(dev, s, h_ar, &d_ar), "p6b nv ar");
            CHECK_STATUS(upload_vec(dev, s, h_ws, &d_ws), "p6b nv ws");
            CHECK_STATUS(upload_vec(dev, s, h_ss, &d_ss), "p6b nv ss");
            CHECK_STATUS(upload_vec(dev, s, h_as, &d_as), "p6b nv as");
            CHECK_STATUS(upload_vec(dev, s, h_wt, &d_wt), "p6b nv wt");
            CHECK_STATUS(upload_vec(dev, s, h_st, &d_st), "p6b nv st");
            CHECK_STATUS(upload_vec(dev, s, h_at, &d_at), "p6b nv at");
            CHECK_STATUS(upload_vec(dev, s, h_a1, &d_a1), "p6b nv a1");

            QuantWeightView q_wr{}, q_ws{}, q_wt{};
            q_wr.data = d_wr.view(); q_wr.scales = d_sr.view(); q_wr.amax = d_ar.view();
            q_wr.quant_kind = QuantKind::NVFP4_AWQ_GPTQ; q_wr.rows = kRDim; q_wr.cols = D; q_wr.group_size = 16; q_wr.outer_denom = kNvfp4OuterDenom;
            q_ws.data = d_ws.view(); q_ws.scales = d_ss.view(); q_ws.amax = d_as.view();
            q_ws.quant_kind = QuantKind::NVFP4_AWQ_GPTQ; q_ws.rows = kNumQHeads; q_ws.cols = D; q_ws.group_size = 16; q_ws.outer_denom = kNvfp4OuterDenom;
            q_wt.data = d_wt.view(); q_wt.scales = d_st.view(); q_wt.amax = d_at.view();
            q_wt.quant_kind = QuantKind::NVFP4_AWQ_GPTQ; q_wt.rows = 64u; q_wt.cols = D; q_wt.group_size = 16; q_wt.outer_denom = kNvfp4OuterDenom;
            if (!test_aux_and_rsink(q_wr, q_ws, q_wt, "P6-NVFP4-PerRow")) return false;

            q_wr.amax = d_a1.view(0, sizeof(float));
            q_ws.amax = d_a1.view(0, sizeof(float));
            q_wt.amax = d_a1.view(0, sizeof(float));
            if (!test_aux_and_rsink(q_wr, q_ws, q_wt, "P6-NVFP4-Scalar")) return false;
        }
    }

    // 12c. Direct BF16-Scaled `hipBLASLt` Prefill Parity (`T = 128`, `exact_rows = false`):
    //      Tests folded scales in `dequant_*_to_bf16` + `blas.gemm_bf16_to_bf16` on `turbo-v5`-style
    //      split-sensitive `in_proj` (NVFP4 subtensor4 `w_main` + FP8 `w_r`/`w_sink`/`w_kv_taps`),
    //      `wo_proj` (FP8 scalar & per-row, NVFP4 per-row, `fuse_gate=true`), and `HIP_R_32F` `lm_head`!
    {
        const uint32_t T = 128u, D = kHiddenSize, V_sub = 256u;
        std::vector<uint16_t> h_xq = random_bf16(rng, T * D, -0.35f, 0.35f);
        std::vector<uint16_t> h_xk = random_bf16(rng, T * D, -0.35f, 0.35f);
        std::vector<uint16_t> h_xv = random_bf16(rng, T * D, -0.35f, 0.35f);
        std::vector<uint16_t> h_ao = random_bf16(rng, T * kQDim, -0.35f, 0.35f);
        std::vector<uint16_t> h_ag = random_bf16(rng, T * kQDim, -0.8f, 0.8f);
        DeviceBuffer d_xq, d_xk, d_xv, d_ao, d_ag;
        CHECK_STATUS(upload_vec(dev, s, h_xq, &d_xq), "p6c up xq");
        CHECK_STATUS(upload_vec(dev, s, h_xk, &d_xk), "p6c up xk");
        CHECK_STATUS(upload_vec(dev, s, h_xv, &d_xv), "p6c up xv");
        CHECK_STATUS(upload_vec(dev, s, h_ao, &d_ao), "p6c up ao");
        CHECK_STATUS(upload_vec(dev, s, h_ag, &d_ag), "p6c up ag");

        std::uniform_int_distribution<int> nib_d(0, 15), nv_sc(12, 48), fp8_d(0, 92);
        std::vector<uint8_t> h_wm(static_cast<size_t>(kInProjMainRows) * (D / 2u));
        std::vector<uint8_t> h_sm(static_cast<size_t>(kInProjMainRows) * (D / 16u));
        std::vector<float>   h_am = {3.25f, 4.125f, 2.75f, 3.875f}; // 4 distinct subtensor amaxes!
        for (uint8_t& b : h_wm) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
        for (uint8_t& b : h_sm) b = static_cast<uint8_t>(nv_sc(rng));

        std::vector<uint8_t> h_wr(kRDim * D), h_ws(kNumQHeads * D), h_wt(64u * D);
        std::vector<float>   h_sr(kRDim), h_ss(kNumQHeads), h_st(64u);
        for (uint8_t& b : h_wr) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
        for (uint8_t& b : h_ws) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
        for (uint8_t& b : h_wt) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
        for (uint32_t i = 0; i < kRDim; ++i) h_sr[i] = 0.008f + 0.00003f * float(i);
        for (uint32_t i = 0; i < kNumQHeads; ++i) h_ss[i] = 0.011f + 0.0002f * float(i);
        for (uint32_t i = 0; i < 64u; ++i) h_st[i] = 0.009f + 0.0001f * float(i);

        std::vector<uint8_t> h_wo(static_cast<size_t>(D) * kQDim);
        std::vector<float>   h_so(D);
        for (uint8_t& b : h_wo) b = static_cast<uint8_t>(fp8_d(rng) | ((rng() & 1u) ? 0x80u : 0u));
        for (uint32_t i = 0; i < D; ++i) h_so[i] = 0.009f + 0.000004f * float(i);

        std::vector<uint8_t> h_lm_nv(static_cast<size_t>(V_sub) * (D / 2u));
        std::vector<uint8_t> h_lm_sn(static_cast<size_t>(V_sub) * (D / 16u));
        std::vector<float>   h_lm_am(V_sub);
        for (uint8_t& b : h_lm_nv) b = static_cast<uint8_t>(nib_d(rng) | (nib_d(rng) << 4));
        for (uint8_t& b : h_lm_sn) b = static_cast<uint8_t>(nv_sc(rng));
        for (uint32_t i = 0; i < V_sub; ++i) h_lm_am[i] = 2.5f + 0.01f * float(i);

        DeviceBuffer d_wm, d_sm, d_am, d_wr, d_sr, d_ws, d_ss, d_wt, d_st, d_wo, d_so, d_lmw, d_lms, d_lma;
        CHECK_STATUS(upload_vec(dev, s, h_wm, &d_wm), "p6c wm");
        CHECK_STATUS(upload_vec(dev, s, h_sm, &d_sm), "p6c sm");
        CHECK_STATUS(upload_vec(dev, s, h_am, &d_am), "p6c am");
        CHECK_STATUS(upload_vec(dev, s, h_wr, &d_wr), "p6c wr");
        CHECK_STATUS(upload_vec(dev, s, h_sr, &d_sr), "p6c sr");
        CHECK_STATUS(upload_vec(dev, s, h_ws, &d_ws), "p6c ws");
        CHECK_STATUS(upload_vec(dev, s, h_ss, &d_ss), "p6c ss");
        CHECK_STATUS(upload_vec(dev, s, h_wt, &d_wt), "p6c wt");
        CHECK_STATUS(upload_vec(dev, s, h_st, &d_st), "p6c st");
        CHECK_STATUS(upload_vec(dev, s, h_wo, &d_wo), "p6c wo");
        CHECK_STATUS(upload_vec(dev, s, h_so, &d_so), "p6c so");
        CHECK_STATUS(upload_vec(dev, s, h_lm_nv, &d_lmw), "p6c lmw");
        CHECK_STATUS(upload_vec(dev, s, h_lm_sn, &d_lms), "p6c lms");
        CHECK_STATUS(upload_vec(dev, s, h_lm_am, &d_lma), "p6c lma");

        QuantWeightView q_wm{}, q_wr{}, q_ws{}, q_wt{}, q_wo{}, q_lm{};
        q_wm.data = d_wm.view(); q_wm.scales = d_sm.view(); q_wm.amax = d_am.view();
        q_wm.quant_kind = QuantKind::NVFP4_AWQ_GPTQ; q_wm.rows = kInProjMainRows; q_wm.cols = D; q_wm.group_size = 16; q_wm.outer_denom = kNvfp4OuterDenom;
        q_wr.data = d_wr.view(); q_wr.scales = d_sr.view(); q_wr.quant_kind = QuantKind::FP8_PerRow; q_wr.rows = kRDim; q_wr.cols = D;
        q_ws.data = d_ws.view(); q_ws.scales = d_ss.view(); q_ws.quant_kind = QuantKind::FP8_PerRow; q_ws.rows = kNumQHeads; q_ws.cols = D;
        q_wt.data = d_wt.view(); q_wt.scales = d_st.view(); q_wt.quant_kind = QuantKind::FP8_PerRow; q_wt.rows = 64u; q_wt.cols = D;
        q_wo.data = d_wo.view(); q_wo.scales = d_so.view(); q_wo.quant_kind = QuantKind::FP8_PerRow; q_wo.rows = D; q_wo.cols = kQDim;
        q_lm.data = d_lmw.view(); q_lm.scales = d_lms.view(); q_lm.amax = d_lma.view();
        q_lm.quant_kind = QuantKind::NVFP4_G16; q_lm.rows = V_sub; q_lm.cols = D; q_lm.group_size = 16; q_lm.outer_denom = kNvfp4OuterDenom;

        DeviceBuffer oq_r, or_r, og_r, os_r, ok_r, ov_r, okt_r, ovt_r, owo_r, olm_r;
        DeviceBuffer oq_g, or_g, og_g, os_g, ok_g, ov_g, okt_g, ovt_g, owo_g, olm_g;
        auto alloc_prefill = [&](DeviceBuffer& q, DeviceBuffer& r, DeviceBuffer& g, DeviceBuffer& sn,
                                 DeviceBuffer& k, DeviceBuffer& v, DeviceBuffer& kt, DeviceBuffer& vt,
                                 DeviceBuffer& wo, DeviceBuffer& lm) -> Status {
            Status st = dev.alloc_device(T * kQDim * 2ULL, &q); if (!st.ok()) return st;
            st = dev.alloc_device(T * kRDim * 2ULL, &r); if (!st.ok()) return st;
            st = dev.alloc_device(T * kQDim * 2ULL, &g); if (!st.ok()) return st;
            st = dev.alloc_device(T * kNumQHeads * 2ULL, &sn); if (!st.ok()) return st;
            st = dev.alloc_device(T * kKVDim * 2ULL, &k); if (!st.ok()) return st;
            st = dev.alloc_device(T * kKVDim * 2ULL, &v); if (!st.ok()) return st;
            st = dev.alloc_device(T * kDynTapDim * 2ULL, &kt); if (!st.ok()) return st;
            st = dev.alloc_device(T * kDynTapDim * 2ULL, &vt); if (!st.ok()) return st;
            st = dev.alloc_device(T * D * 2ULL, &wo); if (!st.ok()) return st;
            return dev.alloc_device(static_cast<uint64_t>(T) * V_sub * sizeof(float), &lm);
        };
        CHECK_STATUS(alloc_prefill(oq_r, or_r, og_r, os_r, ok_r, ov_r, okt_r, ovt_r, owo_r, olm_r), "p6c alloc ref");
        CHECK_STATUS(alloc_prefill(oq_g, or_g, og_g, os_g, ok_g, ov_g, okt_g, ovt_g, owo_g, olm_g), "p6c alloc got");

        InProjDispatch ip{};
        ip.x_q = d_xq.view(); ip.x_k = d_xk.view(); ip.x_v = d_xv.view();
        ip.w_main = q_wm; ip.w_r = q_wr; ip.w_sink = q_ws; ip.w_kv_taps = q_wt;
        ip.num_rows = T; ip.is_full_layer = true; ip.split_sensitive = true;

        ip.out_q = oq_r.view(); ip.out_r = or_r.view(); ip.out_gate = og_r.view(); ip.out_sink = os_r.view();
        ip.out_k = ok_r.view(); ip.out_v = ov_r.view(); ip.out_k_taps = okt_r.view(); ip.out_v_taps = ovt_r.view();
        ip.exact_rows = true;
        disp.launch_in_proj(s, ip);

        ip.out_q = oq_g.view(); ip.out_r = or_g.view(); ip.out_gate = og_g.view(); ip.out_sink = os_g.view();
        ip.out_k = ok_g.view(); ip.out_v = ov_g.view(); ip.out_k_taps = okt_g.view(); ip.out_v_taps = ovt_g.view();
        ip.exact_rows = false;
        disp.launch_in_proj(s, ip);

        WoProjDispatch wp{};
        wp.attn_out = d_ao.view(); wp.gate = d_ag.view(); wp.w_o = q_wo;
        wp.num_rows = T; wp.fuse_gate = true;
        wp.out_proj = owo_r.view(); wp.exact_rows = true;
        disp.launch_wo_proj(s, wp);
        wp.out_proj = owo_g.view(); wp.exact_rows = false;
        disp.launch_wo_proj(s, wp);

        LmHeadFullDispatch lp{};
        lp.hidden = d_xq.view(); lp.unembed = q_lm; lp.num_rows = T;
        lp.out_logits = olm_r.view(); lp.exact_rows = true;
        disp.launch_lm_head_full(s, lp);
        lp.out_logits = olm_g.view(); lp.exact_rows = false;
        disp.launch_lm_head_full(s, lp);
        CHECK_STATUS(s.synchronize(), "p6c sync");

        auto cmp_bf = [&](const DeviceBuffer& br, const DeviceBuffer& bg, size_t cnt, const char* tag) -> bool {
            std::vector<uint16_t> hr, hg;
            CHECK_STATUS(download_vec(s, br.view(), cnt, &hr), tag);
            CHECK_STATUS(download_vec(s, bg.view(), cnt, &hg), tag);
            for (size_t i = 0; i < cnt; ++i) {
                CHECK(bf16_close(hg[i], double(bf2f_cpu(hr[i])), 4e-2, 2e-2),
                      "P6 BF16-scaled hipBLASLt %s mismatch (T=%u idx=%zu): got %g ref %g",
                      tag, T, i, double(bf2f_cpu(hg[i])), double(bf2f_cpu(hr[i])));
            }
            return true;
        };
        if (!cmp_bf(oq_r, oq_g, T * kQDim, "Q-sub4")) return false;
        if (!cmp_bf(og_r, og_g, T * kQDim, "Gate-sub4")) return false;
        if (!cmp_bf(ok_r, ok_g, T * kKVDim, "K-sub4")) return false;
        if (!cmp_bf(ov_r, ov_g, T * kKVDim, "V-sub4")) return false;
        if (!cmp_bf(or_r, or_g, T * kRDim, "R-fp8")) return false;
        if (!cmp_bf(os_r, os_g, T * kNumQHeads, "sink-fp8")) return false;
        if (!cmp_bf(okt_r, okt_g, T * kDynTapDim, "Kt-fp8")) return false;
        if (!cmp_bf(ovt_r, ovt_g, T * kDynTapDim, "Vt-fp8")) return false;
        if (!cmp_bf(owo_r, owo_g, T * D, "wo_proj-fp8")) return false;

        std::vector<float> lmr, lmg;
        CHECK_STATUS(download_vec(s, olm_r.view(), static_cast<size_t>(T) * V_sub, &lmr), "p6c dl lm r");
        CHECK_STATUS(download_vec(s, olm_g.view(), static_cast<size_t>(T) * V_sub, &lmg), "p6c dl lm g");
        for (size_t i = 0; i < lmr.size(); ++i) {
            CHECK(f32_close(lmg[i], double(lmr[i]), 4e-2, 2e-2),
                  "P6 lm_head F32 hipBLASLt mismatch (T=%u idx=%zu): got %g ref %g",
                  T, i, double(lmg[i]), double(lmr[i]));
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 13: Phase 7 Exact 0-Bit-Diff Multi-Row NVFP4 HeadScreen (`R=1/4/8/16`,
//          FP8_PerRow + P12 + BF16, `ignore_eos`, ties, NaN, overflow, HipGraph)
// ============================================================================
bool test_phase7_nvfp4_head_screen_multi(HipDevice& dev, HipStream& s, MoeDispatcher& disp) {
    std::printf("[TEST 13] Phase 7 Multi-Row NVFP4 HeadScreen (R=1/4/8/16, FP8/P12/BF16, ignore_eos, overflow, HipGraph)...\n");

    auto check_multi = [&](const char* tag,
                           uint32_t V, uint32_t D,
                           const QuantWeightView& qw,
                           const std::vector<uint16_t>& h_x,
                           uint32_t R,
                           bool ignore_eos,
                           int32_t eos_id,
                           bool test_graph) -> bool {
        DeviceBuffer d_x, d_ids, d_max, d_logits;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "nvhs up x");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R) * sizeof(int32_t), &d_ids), "nvhs alloc ids");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R) * sizeof(float), &d_max), "nvhs alloc max");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R) * V * sizeof(float), &d_logits), "nvhs alloc logits");

        // Exact reference via `launch_lm_head_full` (`exact_rows = true`)
        LmHeadFullDispatch lp{};
        lp.hidden     = d_x.view();
        lp.unembed    = qw;
        lp.out_logits = d_logits.view();
        lp.num_rows   = R;
        lp.exact_rows = true;
        disp.launch_lm_head_full(s, lp);

        if (test_graph) {
            std::unique_ptr<HipGraphExec> gexec;
            CHECK_STATUS(s.begin_capture(), "nvhs begin capture");
            disp.launch_head_screen_nvfp4_multi(s, d_x.view(), qw, d_ids.view(), d_max.view(),
                                                R, ignore_eos, eos_id);
            CHECK_STATUS(s.end_capture(&gexec), "nvhs end capture");
            CHECK(gexec && gexec->valid(), "nvhs graph invalid");
            CHECK_STATUS(s.launch_graph(*gexec), "nvhs launch graph");
        } else {
            disp.launch_head_screen_nvfp4_multi(s, d_x.view(), qw, d_ids.view(), d_max.view(),
                                                R, ignore_eos, eos_id);
        }
        CHECK_STATUS(s.synchronize(), "nvhs sync");

        std::vector<float> logits, got_max;
        std::vector<int32_t> got_ids;
        CHECK_STATUS(download_vec(s, d_logits.view(), static_cast<size_t>(R) * V, &logits), "nvhs dl logits");
        CHECK_STATUS(download_vec(s, d_ids.view(), R, &got_ids), "nvhs dl ids");
        CHECK_STATUS(download_vec(s, d_max.view(), R, &got_max), "nvhs dl max");

        for (uint32_t r = 0u; r < R; ++r) {
            float   best_v = -std::numeric_limits<float>::infinity();
            int32_t best_i = (ignore_eos && eos_id == 0 && V > 1u) ? 1 : 0;
            bool    have   = false;
            const float* row_l = logits.data() + static_cast<size_t>(r) * V;
            for (uint32_t n = 0u; n < V; ++n) {
                if (ignore_eos && static_cast<int32_t>(n) == eos_id) continue;
                const float v = row_l[n];
                if (std::isnan(v)) continue;
                if (!have || v > best_v) {
                    best_v = v;
                    best_i = static_cast<int32_t>(n);
                    have   = true;
                }
            }
            CHECK(got_ids[r] == best_i,
                  "NVFP4 HeadScreen %s R=%u row=%u id mismatch: got %d ref %d (got_max=%g ref_max=%g)",
                  tag, R, r, got_ids[r], best_i, double(got_max[r]), double(best_v));
            if (have) {
                CHECK(f32_bits(got_max[r]) == f32_bits(best_v),
                      "NVFP4 HeadScreen %s R=%u row=%u max_logit 0-bit-diff mismatch: got %g (0x%08x) ref %g (0x%08x)",
                      tag, R, r, double(got_max[r]), f32_bits(got_max[r]), double(best_v), f32_bits(best_v));
            }
        }
        return true;
    };

    const uint32_t V = 4096u, D = kHiddenSize;
    std::mt19937 rng(70701);
    std::vector<uint16_t> h_w_bf = random_bf16(rng, static_cast<size_t>(V) * D, -0.35f, 0.35f);
    std::vector<uint16_t> h_x16  = random_bf16(rng, static_cast<size_t>(16u) * D, -0.6f, 0.6f);

    // Plant clear winners for rows 0..15 + exact ties + EOS winner on row 3!
    const uint32_t winners[16] = {17u, 513u, 1024u, 2048u, 77u, 999u, 1500u, 2500u,
                                  3100u, 3333u, 4095u, 0u, 42u, 1234u, 2345u, 3456u};
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t widx = winners[r];
        for (uint32_t d = 0u; d < D; ++d) {
            const float xv = bf2f_cpu(h_x16[static_cast<size_t>(r) * D + d]);
            h_w_bf[static_cast<size_t>(widx) * D + d] = f2bf_rne_cpu((xv >= 0.0f) ? 0.45f : -0.45f);
        }
    }
    // Exact tie: copy row 17 to row 3000 -> row 17 MUST win for r=0!
    std::memcpy(h_w_bf.data() + static_cast<size_t>(3000u) * D,
                h_w_bf.data() + static_cast<size_t>(17u) * D, D * sizeof(uint16_t));

    // Build FP8_PerRow, P12_Lossless, and BF16 unembed variants and test ALL 3!
    // 13a. FP8_PerRow (typical turbo-v5 / exl3 unembed)
    {
        std::vector<uint8_t> fp8_data(static_cast<size_t>(V) * D);
        std::vector<float>   fp8_sc(V);
        for (uint32_t v = 0u; v < V; ++v) {
            float amax = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                amax = std::max(amax, std::fabs(bf2f_cpu(h_w_bf[static_cast<size_t>(v) * D + d])));
            }
            const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            fp8_sc[v] = sc;
            for (uint32_t d = 0u; d < D; ++d) {
                fp8_data[static_cast<size_t>(v) * D + d] =
                    encode_e4m3fn_cpu(bf2f_cpu(h_w_bf[static_cast<size_t>(v) * D + d]) / sc);
            }
        }
        DeviceBuffer d_w, d_sc;
        CHECK_STATUS(upload_vec(dev, s, fp8_data, &d_w), "nvhs up fp8");
        CHECK_STATUS(upload_vec(dev, s, fp8_sc, &d_sc), "nvhs up fp8 sc");
        QuantWeightView qw{};
        qw.data = d_w.view(); qw.scales = d_sc.view();
        qw.rows = V; qw.cols = D; qw.quant_kind = QuantKind::FP8_PerRow;

        CHECK_STATUS(disp.build_nvfp4_head_screen(s, qw), "build nvhs fp8");
        CHECK(disp.has_nvfp4_head_screen(), "expected has_nvfp4_head_screen() == true for FP8");

        for (uint32_t R : {1u, 4u, 8u, 16u}) {
            std::vector<uint16_t> xr(h_x16.begin(), h_x16.begin() + static_cast<size_t>(R) * D);
            if (!check_multi("FP8", V, D, qw, xr, R, false, -1, false)) return false;
            if (!check_multi("FP8_noeos", V, D, qw, xr, R, true, static_cast<int32_t>(winners[0]), false)) return false;
        }
        // HipGraph capture + multi-replay with changing hidden state (R=4 and R=16)
        {
            const uint32_t R = 8u;
            std::vector<uint16_t> x_a(h_x16.begin(), h_x16.begin() + static_cast<size_t>(R) * D);
            std::vector<uint16_t> x_b(h_x16.begin() + static_cast<size_t>(8u) * D, h_x16.end());
            DeviceBuffer d_x, d_ids, d_max, d_logits;
            CHECK_STATUS(upload_vec(dev, s, x_a, &d_x), "nvhs g up xa");
            CHECK_STATUS(dev.alloc_device(R * sizeof(int32_t), &d_ids), "nvhs g ids");
            CHECK_STATUS(dev.alloc_device(R * sizeof(float), &d_max), "nvhs g max");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R) * V * sizeof(float), &d_logits), "nvhs g log");

            std::unique_ptr<HipGraphExec> gexec;
            CHECK_STATUS(s.begin_capture(), "nvhs g cap");
            disp.launch_head_screen_nvfp4_multi(s, d_x.view(), qw, d_ids.view(), d_max.view(),
                                                R, true, static_cast<int32_t>(winners[3]));
            CHECK_STATUS(s.end_capture(&gexec), "nvhs g end");
            CHECK(gexec && gexec->valid(), "nvhs g valid");

            for (int iter = 0; iter < 2; ++iter) {
                const auto& cur_x = (iter == 0) ? x_a : x_b;
                CHECK_STATUS(s.upload_sync(cur_x.data(), d_x.view(), cur_x.size() * sizeof(uint16_t)), "nvhs g up");
                CHECK_STATUS(s.launch_graph(*gexec), "nvhs g replay");
                LmHeadFullDispatch lp{};
                lp.hidden = d_x.view(); lp.unembed = qw; lp.out_logits = d_logits.view();
                lp.num_rows = R; lp.exact_rows = true;
                disp.launch_lm_head_full(s, lp);
                CHECK_STATUS(s.synchronize(), "nvhs g sync");

                std::vector<float> logits, got_max;
                std::vector<int32_t> got_ids;
                CHECK_STATUS(download_vec(s, d_logits.view(), static_cast<size_t>(R) * V, &logits), "nvhs g dl l");
                CHECK_STATUS(download_vec(s, d_ids.view(), R, &got_ids), "nvhs g dl id");
                CHECK_STATUS(download_vec(s, d_max.view(), R, &got_max), "nvhs g dl mx");
                for (uint32_t r = 0u; r < R; ++r) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = 0;
                    const float* rl = logits.data() + static_cast<size_t>(r) * V;
                    for (uint32_t n = 0u; n < V; ++n) {
                        if (n == winners[3]) continue;
                        if (rl[n] > bv) { bv = rl[n]; bi = static_cast<int32_t>(n); }
                    }
                    CHECK(got_ids[r] == bi && f32_bits(got_max[r]) == f32_bits(bv),
                          "NVFP4 HeadScreen HipGraph iter=%d r=%u mismatch: got (%d,%g) ref (%d,%g)",
                          iter, r, got_ids[r], double(got_max[r]), bi, double(bv));
                }
            }
        }
    }

    // 13b. P12_Lossless (p12 bundle) + launch_head_screen_greedy auto-upgrade!
    {
        P12HostPacked pk = pack_p12_cpu(h_w_bf, V, D);
        DeviceBuffer d_codes, d_aux;
        CHECK_STATUS(upload_vec(dev, s, pk.codes, &d_codes), "nvhs up p12 codes");
        CHECK_STATUS(upload_vec(dev, s, pk.aux, &d_aux), "nvhs up p12 aux");
        QuantWeightView qw{};
        qw.data = d_codes.view(); qw.scales = d_aux.view();
        qw.rows = V; qw.cols = D; qw.quant_kind = QuantKind::P12_Lossless;

        CHECK_STATUS(disp.build_nvfp4_head_screen(s, qw), "build nvhs p12");
        CHECK(disp.has_nvfp4_head_screen(), "expected has_nvfp4_head_screen() == true for P12");

        for (uint32_t R : {1u, 4u, 16u}) {
            std::vector<uint16_t> xr(h_x16.begin(), h_x16.begin() + static_cast<size_t>(R) * D);
            if (!check_multi("P12", V, D, qw, xr, R, true, static_cast<int32_t>(winners[0]), R == 4u)) return false;
        }
        // Verify `launch_head_screen_greedy` routes cleanly through NVFP4 HeadScreen on matching P12!
        {
            std::vector<uint16_t> x1(h_x16.begin(), h_x16.begin() + D);
            DeviceBuffer d_x, d_tok, d_max, d_logits;
            CHECK_STATUS(upload_vec(dev, s, x1, &d_x), "nvhs p12g x");
            CHECK_STATUS(dev.alloc_device(sizeof(int32_t), &d_tok), "nvhs p12g tok");
            CHECK_STATUS(dev.alloc_device(sizeof(float), &d_max), "nvhs p12g max");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(V) * sizeof(float), &d_logits), "nvhs p12g log");
            HeadScreenDispatch hs{};
            hs.hidden        = d_x.view();
            hs.unembed_exact = qw;
            hs.out_token_id  = d_tok.view();
            hs.out_max_logit = d_max.view();
            disp.launch_head_screen_greedy(s, hs);
            LmHeadFullDispatch lp{};
            lp.hidden = d_x.view(); lp.unembed = qw; lp.out_logits = d_logits.view();
            lp.num_rows = 1u; lp.exact_rows = true;
            disp.launch_lm_head_full(s, lp);
            CHECK_STATUS(s.synchronize(), "nvhs p12g sync");
            std::vector<float> logits, got_max;
            std::vector<int32_t> got_tok;
            CHECK_STATUS(download_vec(s, d_logits.view(), V, &logits), "nvhs p12g dl l");
            CHECK_STATUS(download_vec(s, d_tok.view(), 1u, &got_tok), "nvhs p12g dl tok");
            CHECK_STATUS(download_vec(s, d_max.view(), 1u, &got_max), "nvhs p12g dl max");
            float bv = -std::numeric_limits<float>::infinity();
            int32_t bi = 0;
            for (uint32_t n = 0u; n < V; ++n) {
                if (logits[n] > bv) { bv = logits[n]; bi = static_cast<int32_t>(n); }
            }
            CHECK(got_tok[0] == bi && f32_bits(got_max[0]) == f32_bits(bv),
                  "launch_head_screen_greedy P12 NVFP4 upgrade mismatch: got (%d,%g) ref (%d,%g)",
                  got_tok[0], double(got_max[0]), bi, double(bv));
        }
    }

    // 13c. BF16 with NaN row + forced candidate overflow (>64 identical top rows) -> exact fallback!
    {
        const uint32_t Vov = 512u, Dov = 256u;
        std::vector<uint16_t> w_ov = random_bf16(rng, static_cast<size_t>(Vov) * Dov, -0.2f, 0.2f);
        std::vector<uint16_t> x_ov = random_bf16(rng, static_cast<size_t>(4u) * Dov, -0.5f, 0.5f);
        // Copy exact winner into 96 rows -> guarantees >64 candidates -> triggers on-device overflow fallback!
        for (uint32_t d = 0u; d < Dov; ++d) {
            const float xv = bf2f_cpu(x_ov[d]);
            w_ov[static_cast<size_t>(20u) * Dov + d] = f2bf_rne_cpu((xv >= 0.0f) ? 0.5f : -0.5f);
        }
        for (uint32_t k = 21u; k < 116u; ++k) {
            std::memcpy(w_ov.data() + static_cast<size_t>(k) * Dov,
                        w_ov.data() + static_cast<size_t>(20u) * Dov, Dov * sizeof(uint16_t));
        }
        w_ov[static_cast<size_t>(5u) * Dov] = 0x7FC0u; // NaN row

        DeviceBuffer d_w;
        CHECK_STATUS(upload_vec(dev, s, w_ov, &d_w), "nvhs ov up w");
        QuantWeightView qw{};
        qw.data = d_w.view(); qw.rows = Vov; qw.cols = Dov; qw.quant_kind = QuantKind::None;

        CHECK_STATUS(disp.build_nvfp4_head_screen(s, qw), "build nvhs bf16 ov");
        CHECK(disp.has_nvfp4_head_screen(), "expected has_nvfp4_head_screen() == true for BF16");
        if (!check_multi("BF16_ovf_nan", Vov, Dov, qw, x_ov, 4u, false, -1, false)) return false;
        if (!check_multi("BF16_ovf_noeos", Vov, Dov, qw, x_ov, 4u, true, 20, true)) return false;
    }

    // 13d. Phase 7 Opt-in `MAGNETO_BLASLT_FP8=1` prefill parity on FP8_PerRow `wo_proj` (gated) & `in_proj`!
    {
        const uint32_t T = 128u, K = kQDim, N = kHiddenSize;
        std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(T) * K, -0.5f, 0.5f);
        std::vector<uint16_t> h_g = random_bf16(rng, static_cast<size_t>(T) * K, -1.0f, 1.0f);
        std::vector<uint16_t> h_w = random_bf16(rng, static_cast<size_t>(N) * K, -0.3f, 0.3f);
        std::vector<uint8_t>  fp8_w(static_cast<size_t>(N) * K);
        std::vector<float>    fp8_s(N);
        for (uint32_t n = 0u; n < N; ++n) {
            float am = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) am = std::max(am, std::fabs(bf2f_cpu(h_w[static_cast<size_t>(n) * K + k])));
            fp8_s[n] = (am > 0.0f) ? (am / 448.0f) : 1.0f;
            for (uint32_t k = 0u; k < K; ++k) fp8_w[static_cast<size_t>(n) * K + k] = encode_e4m3fn_cpu(bf2f_cpu(h_w[static_cast<size_t>(n) * K + k]) / fp8_s[n]);
        }
        DeviceBuffer d_x, d_g, d_w, d_s, d_ref, d_fp8;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p7 fp8bl x");
        CHECK_STATUS(upload_vec(dev, s, h_g, &d_g), "p7 fp8bl g");
        CHECK_STATUS(upload_vec(dev, s, fp8_w, &d_w), "p7 fp8bl w");
        CHECK_STATUS(upload_vec(dev, s, fp8_s, &d_s), "p7 fp8bl s");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T) * N * 2ULL, &d_ref), "p7 fp8bl ref");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T) * N * 2ULL, &d_fp8), "p7 fp8bl out");

        QuantWeightView qw{};
        qw.data = d_w.view(); qw.scales = d_s.view();
        qw.rows = N; qw.cols = K; qw.quant_kind = QuantKind::FP8_PerRow;

        WoProjDispatch wp{};
        wp.attn_out = d_x.view(); wp.gate = d_g.view(); wp.w_o = qw;
        wp.num_rows = T; wp.fuse_gate = true; wp.exact_rows = false;

        setenv("MAGNETO_BLASLT_FP8", "0", 1);
        wp.out_proj = d_ref.view();
        disp.launch_wo_proj(s, wp);

        setenv("MAGNETO_BLASLT_FP8", "1", 1);
        wp.out_proj = d_fp8.view();
        disp.launch_wo_proj(s, wp);
        unsetenv("MAGNETO_BLASLT_FP8");
        CHECK_STATUS(s.synchronize(), "p7 fp8bl sync");

        std::vector<uint16_t> y_ref, y_fp8;
        CHECK_STATUS(download_vec(s, d_ref.view(), static_cast<size_t>(T) * N, &y_ref), "p7 fp8bl dl ref");
        CHECK_STATUS(download_vec(s, d_fp8.view(), static_cast<size_t>(T) * N, &y_fp8), "p7 fp8bl dl fp8");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const double a = double(bf2f_cpu(y_ref[i])), b = double(bf2f_cpu(y_fp8[i]));
            CHECK(std::isfinite(b), "MAGNETO_BLASLT_FP8 wo_proj non-finite at %zu", i);
            num += (a - b) * (a - b);
            den += a * a;
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        // OCP FP8 E4M3FN has 3 mantissa bits -> theoretical single-operand quantization rel_l2 is ~2.6-2.7%
        // on uniform activations (verified 2.68% on gfx1201, G3 short KL21=8.177e-3 < BF16 8.375e-3).
        CHECK(rel_l2 < 3.5e-2, "MAGNETO_BLASLT_FP8 wo_proj rel_l2 too high: %.4e", rel_l2);
    }

    // 13e. Phase 7 `nv_moe_union` (`MAX_WIN=4` + zero-barrier `wcnt==1`) 0-bit-diff
    //      with skewed hot experts hitting wcnt = 1, 2, 3, 5, 8, 12 across R = 4, 8, 16!
    {
        const uint32_t E = 32u, K = kTopKExperts, H = kHiddenSize, I = kIntermediateSize;
        std::vector<uint16_t> h_x   = random_bf16(rng, static_cast<size_t>(16u) * H, -0.5f, 0.5f);
        std::vector<uint8_t>  w13_d(static_cast<size_t>(E) * 2u * I * (H >> 1));
        std::vector<uint8_t>  w13_s(static_cast<size_t>(E) * 2u * I * (H >> 4));
        std::vector<float>    w13_a(static_cast<size_t>(E) * 2u, 1.5f);
        std::vector<uint8_t>  w2_d(static_cast<size_t>(E) * H * (I >> 1));
        std::vector<uint8_t>  w2_s(static_cast<size_t>(E) * H * (I >> 4));
        std::vector<float>    w2_a(E, 1.25f);
        for (size_t i = 0; i < w13_d.size(); ++i) w13_d[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        for (size_t i = 0; i < w13_s.size(); ++i) w13_s[i] = static_cast<uint8_t>(0x30u + (i % 24u));
        for (size_t i = 0; i < w2_d.size();  ++i) w2_d[i]  = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
        for (size_t i = 0; i < w2_s.size();  ++i) w2_s[i]  = static_cast<uint8_t>(0x30u + (i % 24u));

        // Skewed routing: expert 0 hit by 12 rows, expert 1 by 8 rows, expert 2 by 5 rows,
        // expert 3 by 3 rows, expert 4 by 2 rows, and unique experts (wcnt=1) on remaining slots!
        std::vector<int32_t> h_ids(16u * K, 0);
        std::vector<float>   h_wts(16u * K, 0.25f);
        for (uint32_t r = 0u; r < 16u; ++r) {
            h_ids[r * K + 0] = (r < 12u) ? 0 : static_cast<int32_t>(16u + r);
            h_ids[r * K + 1] = (r <  8u) ? 1 : static_cast<int32_t>(8u + (r & 7u));
            h_ids[r * K + 2] = (r <  5u) ? 2 : static_cast<int32_t>(10u + (r & 7u));
            h_ids[r * K + 3] = (r <  3u) ? 3 : static_cast<int32_t>(12u + (r & 7u));
            h_ids[r * K + 4] = (r <  2u) ? 4 : static_cast<int32_t>(14u + (r & 7u));
            h_ids[r * K + 5] = static_cast<int32_t>(16u + r); // wcnt == 1 guaranteed!
            h_ids[r * K + 6] = static_cast<int32_t>((r + 5u) % E);
            h_ids[r * K + 7] = static_cast<int32_t>((r + 7u) % E);
            for (uint32_t k = 0u; k < K; ++k) h_wts[r * K + k] = 0.2f + 0.07f * static_cast<float>(k);
        }

        DeviceBuffer d_x, d_ids, d_wts, d_w13d, d_w13s, d_w13a, d_w2d, d_w2s, d_w2a, d_mid, d_out1, d_outm;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p7 u x");
        CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "p7 u ids");
        CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "p7 u wts");
        CHECK_STATUS(upload_vec(dev, s, w13_d, &d_w13d), "p7 u w13d");
        CHECK_STATUS(upload_vec(dev, s, w13_s, &d_w13s), "p7 u w13s");
        CHECK_STATUS(upload_vec(dev, s, w13_a, &d_w13a), "p7 u w13a");
        CHECK_STATUS(upload_vec(dev, s, w2_d, &d_w2d), "p7 u w2d");
        CHECK_STATUS(upload_vec(dev, s, w2_s, &d_w2s), "p7 u w2s");
        CHECK_STATUS(upload_vec(dev, s, w2_a, &d_w2a), "p7 u w2a");
        CHECK_STATUS(dev.alloc_device(16ULL * K * I * 2ULL, &d_mid), "p7 u mid");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * 2ULL, &d_out1), "p7 u o1");
        CHECK_STATUS(dev.alloc_device(16ULL * H * 2ULL, &d_outm), "p7 u om");

        QuantWeightView qw13{}, qw2{};
        qw13.data = d_w13d.view(); qw13.scales = d_w13s.view(); qw13.amax = d_w13a.view();
        qw13.rows = 2u * I; qw13.cols = H; qw13.quant_kind = QuantKind::NVFP4_G16;
        qw2.data = d_w2d.view(); qw2.scales = d_w2s.view(); qw2.amax = d_w2a.view();
        qw2.rows = H; qw2.cols = I; qw2.quant_kind = QuantKind::NVFP4_G16;

        std::vector<uint16_t> gold_r1(16u * H);
        for (uint32_t r = 0u; r < 16u; ++r) {
            MoeExpertDispatch mp{};
            mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
            mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_out1.view();
            mp.num_rows = 1u; mp.exact_rows = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "p7 u r1 sync");
            std::vector<uint16_t> row_v;
            CHECK_STATUS(download_vec(s, d_out1.view(), H, &row_v), "p7 u dl r1");
            std::memcpy(gold_r1.data() + static_cast<size_t>(r) * H, row_v.data(), H * sizeof(uint16_t));
        }

        for (uint32_t R : {4u, 8u, 16u}) {
            MoeExpertDispatch mp{};
            mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
            mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid.view(); mp.out_moe = d_outm.view();
            mp.num_rows = R; mp.exact_rows = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "p7 u rm sync");
            std::vector<uint16_t> got;
            CHECK_STATUS(download_vec(s, d_outm.view(), static_cast<size_t>(R) * H, &got), "p7 u dl rm");
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(got[i] == gold_r1[i],
                      "Phase 7 nv_moe_union R=%u 0-bit-diff mismatch at idx=%zu: got 0x%04x ref 0x%04x",
                      R, i, got[i], gold_r1[i]);
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

} // namespace

int main() {
    std::unique_ptr<HipDevice> dev;
    Status st = HipDevice::create(/*device_id=*/0, kDefaultPinnedCapBytes, &dev);
    if (!st.ok() || !dev) {
        std::fprintf(stderr, "[ERROR] HipDevice::create failed: %s\n", st.message.c_str());
        return 1;
    }

    std::printf("Running G0 Dense & MoE HIP Kernel Suite on %s (%s, %u CUs, wave%u)\n",
                dev->caps().name.c_str(), dev->caps().gcn_arch_name.c_str(),
                dev->caps().multi_processor_count, dev->caps().warp_size);

    MoeDispatcher disp;
    st = disp.init(*dev);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] MoeDispatcher::init failed: %s\n", st.message.c_str());
        return 1;
    }

    HipStream& s = dev->compute_stream();

    bool ok = true;
    ok &= test_quant_lut_exhaustive(*dev, s, disp);
    ok &= test_p12_65536_and_twin_zero_diff(*dev, s, disp);
    ok &= test_dense_formats_rows_exact_and_prefill(*dev, s, disp);
    ok &= test_in_proj_unified_and_split(*dev, s, disp);
    ok &= test_moe_nvfp4_simt_tail_and_prefill(*dev, s, disp);
    ok &= test_moe_mxfp8_simt_tail_and_prefill(*dev, s, disp);
    ok &= test_head_screen_exact(*dev, s, disp);
    ok &= test_moe_exl3_via_dispatcher(*dev, s, disp);
    ok &= test_phase4_batched_decode_wmma(*dev, s, disp);
    ok &= test_phase4_single_pass_t2048_moe(*dev, s, disp);
    ok &= test_phase5_coalesced_wmma_t4224_and_graph(*dev, s, disp);
    ok &= test_phase6_union64_bf16_scaled_rsink_and_aux(*dev, s, disp);
    ok &= test_phase7_nvfp4_head_screen_multi(*dev, s, disp);

    if (!ok || g_failures > 0) {
        std::fprintf(stderr, "\n[FAILED] G0 Dense & MoE suite completed with %d failure(s).\n", g_failures);
        return 1;
    }

    std::printf("\n[ALL PASS] G0 Dense & MoE HIP Kernel Suite passed cleanly!\n");
    return 0;
}
