// models/nemochonk/kernels/nemochonk_head_screen_4b.hip -- [NC-W6] 4-bit per-group HeadScreen (IEEE-strict TU: NOT
// `*_wmma*`, so cmake/HipR9700.cmake compiles it with `-fno-fast-math -ffp-contract=off`; every FMA is an explicit
// fmaf). Contract: nemochonk_head_screen_4b.hpp.
//
//    build : per row and per 128-element group, least-squares (lo, step) 4-bit fit of q = f32(w_q), stored BF16;
//            codes chosen against the STORED values; residual measured in FP64, rounded up.
//    A     : xinfo (||x||) -> scan (ub [m, v], per-block best lower bound) -> seed (lb[m] = that bound or the EXACT
//            logit of its row, whichever is larger) -> filter (rows with !(ub < lb), per block) -> compact
//            (<= 64 candidates, else overflow[m]).
//    B     : rescore: one wave per (candidate, m).
//    C     : full exact scan when some overflow[m] is set (block-uniform early exit otherwise), then one argmax block per
//            row over either the full logits or the rescored candidates, ordered exactly like k_nc_argmax.
//    Every scratch region a step reads is written earlier in that step (capture / replay safe); no atomics.
//
//    EXACT ARITHMETIC (must track k_nc_gemv / k_nc_gemv_w4 in nemochonk_linear.hip): a row is owned by L lanes
//    (32 if K >= 1536, 16 if K >= 512, else 8); lane g runs one fmaf chain over the 16-element chunks g, g + L, ...
//    (elements ascending), then the xor butterfly over the L lanes, then * scale.
//
//    ROUNDING: the exact logit is fl(fl_chain(q . x) * s) with fewer than 150 FP32 operations on any path, so it differs
//    from s (q . x) by < 2^-16 |s| ||q|| ||x||. s_hat = s * sum_u (lo_g sx_u + step_g d_u), d_u = code . x over 32
//    elements, sx_u = sum of x over the same elements: fewer than 250 operations on any path over terms whose absolute
//    sum is <= sum_g (|lo_g| + 15 step_g) ||x_g||_1 <= sqrt(128 sum_g mag_g^2) ||x||. kHsKappa = 2^-14 covers both
//    (> 4x); kHsAbs covers flushed subnormals.

#include "nemochonk_head_screen_4b.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::nemochonk {
namespace {

constexpr uint32_t kWave          = 32u;
constexpr uint32_t kNone          = 0xFFFFFFFFu;
constexpr uint32_t kHsThreads     = 256u;
constexpr uint32_t kHsWaves       = kHsThreads / kWave;
constexpr uint32_t kHsRowsPerWave = 4u;
constexpr uint32_t kHsFitIters    = 6u;
constexpr uint32_t kAmThreads     = 512u;
constexpr uint32_t kAmWaves       = kAmThreads / kWave;
constexpr float    kHsKappa       = 1.0f / 16384.0f;
constexpr float    kHsAbs         = 1.0e-30f;
constexpr float    kHsNormUp      = 1.0f + 1.0f / 1024.0f;

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
__device__ __forceinline__ void hs_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t hs_lane() { return threadIdx.x & (kWave - 1u); }

__device__ __forceinline__ uint32_t hs_xor_u(uint32_t v, uint32_t m) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(static_cast<int>((hs_lane() ^ m) << 2), static_cast<int>(v)));
#else
    (void)m;
    return v;
#endif
}

__device__ __forceinline__ float hs_xor_f(float v, uint32_t m) {
    return __builtin_bit_cast(float, hs_xor_u(__builtin_bit_cast(uint32_t, v), m));
}

__device__ __forceinline__ float hs_wave_sum(float v) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) v += hs_xor_f(v, m);
    return v;
}

__device__ __forceinline__ double hs_wave_sum_d(double v) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        const uint64_t u  = __builtin_bit_cast(uint64_t, v);
        const uint32_t lo = hs_xor_u(static_cast<uint32_t>(u), m);
        const uint32_t hi = hs_xor_u(static_cast<uint32_t>(u >> 32), m);
        v += __builtin_bit_cast(double, (static_cast<uint64_t>(hi) << 32) | lo);
    }
    return v;
}

__device__ __forceinline__ float hs_bf16_lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float hs_bf16_hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xFFFF0000u); }

__device__ __forceinline__ uint32_t hs_f2bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x0040u;  // quiet NaN
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;                      // RNE
}

__device__ __forceinline__ void hs_bf16x8(const uint4& u, float (&f)[8]) {
    f[0] = hs_bf16_lo(u.x);
    f[1] = hs_bf16_hi(u.x);
    f[2] = hs_bf16_lo(u.y);
    f[3] = hs_bf16_hi(u.y);
    f[4] = hs_bf16_lo(u.z);
    f[5] = hs_bf16_hi(u.z);
    f[6] = hs_bf16_lo(u.w);
    f[7] = hs_bf16_hi(u.w);
}

// 4 OCP E4M3FN bytes -> 4 exact F32 (same conversion as the GEMV).
[[maybe_unused]] __device__ __forceinline__ float hs_fp8_sw(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return __builtin_bit_cast(float, 0x7FC00000u);
    if (e == 0u) {
        const float v = static_cast<float>(m) * (1.0f / 512.0f);
        return s != 0u ? -v : v;
    }
    return __builtin_bit_cast(float, s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void hs_fp8x4(uint32_t w, float& a, float& b, float& c, float& d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    typedef float v2f __attribute__((ext_vector_type(2)));
    const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    a = lo[0], b = lo[1], c = hi[0], d = hi[1];
#else
    a = hs_fp8_sw(w & 0xFFu), b = hs_fp8_sw((w >> 8) & 0xFFu), c = hs_fp8_sw((w >> 16) & 0xFFu), d = hs_fp8_sw(w >> 24);
#endif
}

// 4 codes held one per byte -> 4 F32 (v_cvt_f32_ubyte0..3).
__device__ __forceinline__ void hs_ubyte4(uint32_t u, float& a, float& b, float& c, float& d) {
    a = static_cast<float>(u & 0xFFu);
    b = static_cast<float>((u >> 8) & 0xFFu);
    c = static_cast<float>((u >> 16) & 0xFFu);
    d = static_cast<float>(u >> 24);
}

__device__ __forceinline__ uint32_t hs_lpr(uint32_t K) { return K >= 1536u ? 32u : (K >= 512u ? 16u : 8u); }

// Total order of k_nc_argmax: value desc (NaN -> -inf), index asc.
__device__ __forceinline__ bool hs_am_better(float v, uint32_t i, float bv, uint32_t bi) {
    if (i == kNone) return false;
    if (bi == kNone) return true;
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void hs_am_take(float v, uint32_t i, float& bv, uint32_t& bi) {
    const float c = (v != v) ? -__builtin_inff() : v;
    if (hs_am_better(c, i, bv, bi)) {
        bv = c;
        bi = i;
    }
}

__device__ __forceinline__ void hs_am_wave_reduce(float& bv, uint32_t& bi) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        const float    ov = hs_xor_f(bv, m);
        const uint32_t oi = hs_xor_u(bi, m);
        if (hs_am_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

// =====================================================================================================================
// Build: one wave per row, one 128-element group at a time (lane l owns elements 4 l .. 4 l + 3 of the group).
// =====================================================================================================================
__device__ __forceinline__ float hs_code(float q, float lo, float inv) {
    return fminf(fmaxf(rintf((q - lo) * inv), 0.0f), 15.0f);  // NaN -> 0
}

// Lloyd / least-squares refinement of (lo, step) for one group; returns the F32 squared error (selection only).
__device__ __forceinline__ float hs_fit(const float (&f)[4], float sq, float& lo, float& step) {
    constexpr float n = static_cast<float>(kNcHs4Group);
    for (uint32_t it = 0u; it < kHsFitIters; ++it) {
        const float inv = step > 0.0f ? 1.0f / step : 0.0f;
        float       c1 = 0.0f, c2 = 0.0f, cq = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float c = hs_code(f[j], lo, inv);
            c1 += c;
            c2 = fmaf(c, c, c2);
            cq = fmaf(c, f[j], cq);
        }
        c1 = hs_wave_sum(c1);
        c2 = hs_wave_sum(c2);
        cq = hs_wave_sum(cq);
        const float den = n * c2 - c1 * c1;
        if (den > 0.0f) {
            step = fmaxf((n * cq - c1 * sq) / den, 0.0f);
            lo   = (sq - step * c1) / n;
        }
    }
    const float inv = step > 0.0f ? 1.0f / step : 0.0f;
    float       e   = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float d = f[j] - (lo + step * hs_code(f[j], lo, inv));
        e             = fmaf(d, d, e);
    }
    return hs_wave_sum(e);
}

__global__ __launch_bounds__(kHsThreads) void k_nc_hs4_build(const uint8_t* __restrict__ w,
                                                             const float* __restrict__ scale,
                                                             uint32_t* __restrict__ codes,
                                                             uint32_t* __restrict__ params, float2* __restrict__ meta,
                                                             float* __restrict__ eps_out, uint32_t V, uint32_t K) {
    const uint32_t row = blockIdx.x * kHsWaves + (threadIdx.x >> 5);
    if (row >= V) return;  // wave-uniform; no barrier in this kernel
    const uint32_t  lane = hs_lane();
    const uint32_t  G    = K / kNcHs4Group;
    const uint32_t* wr   = reinterpret_cast<const uint32_t*>(w + uint64_t(row) * K);

    double sse = 0.0, nq = 0.0, mag2 = 0.0;
    for (uint32_t g = 0u; g < G; ++g) {
        float f[4];
        hs_fp8x4(wr[g * (kNcHs4Group / 4u) + lane], f[0], f[1], f[2], f[3]);
        float sum = 0.0f, mn = f[0], mx = f[0], sqq = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            sum += f[j];
            sqq = fmaf(f[j], f[j], sqq);
            mn  = fminf(mn, f[j]);
            mx  = fmaxf(mx, f[j]);
        }
#pragma unroll
        for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
            mn = fminf(mn, hs_xor_f(mn, m));
            mx = fmaxf(mx, hs_xor_f(mx, m));
        }
        sum = hs_wave_sum(sum);
        sqq = hs_wave_sum(sqq);
        const float mean = sum / static_cast<float>(kNcHs4Group);
        const float sd   = sqrtf(fmaxf(sqq / static_cast<float>(kNcHs4Group) - mean * mean, 0.0f));
        // two starts: the full range (flat data) and the MSE-optimal 16-level uniform quantizer of a Gaussian
        float lo_a = mn, step_a = (mx - mn) * (1.0f / 15.0f);
        float step_b = 0.335f * sd, lo_b = mean - 7.5f * step_b;
        const float e_a = hs_fit(f, sum, lo_a, step_a);
        const float e_b = hs_fit(f, sum, lo_b, step_b);
        const float lo_f = e_b < e_a ? lo_b : lo_a, step_f = e_b < e_a ? step_b : step_a;

        // store BF16, then code and measure the residual against EXACTLY the stored values
        const uint32_t lo_bits = hs_f2bf16(lo_f), step_bits = hs_f2bf16(step_f);
        const float    lo = hs_bf16_lo(lo_bits), step = hs_bf16_lo(step_bits);
        const float    inv = step > 0.0f ? 1.0f / step : 0.0f;
        uint32_t       nib = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float  c  = hs_code(f[j], lo, inv);
            const double qd = static_cast<double>(f[j]);
            const double d  = qd - (static_cast<double>(lo) + static_cast<double>(step) * static_cast<double>(c));
            sse += d * d;
            nq += qd * qd;
            nib |= static_cast<uint32_t>(c) << (8u * j);
        }
        const uint32_t other = hs_xor_u(nib, 1u);  // lane pair (2 p, 2 p + 1) = elements 8 p .. 8 p + 7 = one word
        if ((lane & 1u) == 0u) {
            codes[uint64_t(row) * (K / 8u) + g * (kNcHs4Group / 8u) + (lane >> 1)] = nib | (other << 4);
        }
        if (lane == 0u) {
            params[uint64_t(row) * G + g] = lo_bits | (step_bits << 16);
            const double mag = fabs(static_cast<double>(lo)) + 15.0 * fabs(static_cast<double>(step));
            mag2 += mag * mag;  // lane 0 only
        }
    }
    sse = hs_wave_sum_d(sse);
    nq  = hs_wave_sum_d(nq);
    if (lane == 0u) {
        const float  s  = scale[row];
        const double as = fabs(static_cast<double>(s));
        const bool   ok = __builtin_isfinite(sse) && __builtin_isfinite(mag2) && as <= 1.0e15;  // NaN scale -> false
        if (ok) {
            const double res = sqrt(sse);
            const double b   = as * (res + static_cast<double>(kHsKappa) *
                                               (sqrt(nq) + sqrt(static_cast<double>(kNcHs4Group) * mag2)));
            meta[row]    = make_float2(static_cast<float>(b * (1.0 + 1.0e-6)), s);
            eps_out[row] = static_cast<float>(as * res * (1.0 + 1.0e-6));
        } else {
            meta[row]    = make_float2(__builtin_inff(), 0.0f);
            eps_out[row] = __builtin_inff();
        }
    }
}

// =====================================================================================================================
// Stage A
// =====================================================================================================================
// xinfo[m] = {||x[m]|| rounded up, ok, 0, 0}; ok = 0 for NaN / inf / tiny / huge rows (-> full scan).
__global__ __launch_bounds__(32) void k_nc_hs4_xinfo(const uint16_t* __restrict__ x, float4* __restrict__ xinfo,
                                                     uint32_t K) {
    const uint32_t  m = blockIdx.x, lane = hs_lane();
    const uint16_t* xr = x + uint64_t(m) * K;
    float           ss = 0.0f;
    for (uint32_t k = lane; k < K; k += kWave) {
        const float v = hs_bf16_lo(static_cast<uint32_t>(xr[k]));
        ss            = fmaf(v, v, ss);
    }
    ss            = hs_wave_sum(ss);
    const bool ok = ss >= 1.0e-24f && ss <= 1.0e30f;  // false for NaN
    if (lane == 0u) xinfo[m] = make_float4(ok ? sqrtf(ss) * kHsNormUp : 0.0f, ok ? 1.0f : 0.0f, 0.0f, 0.0f);
}

// Contiguous row range per block, 4 rows per wave; lane l owns the 32-element spans u = l, l + 32, ... of each row.
// LDS: x [kM][K / 8] uint4, then sx [kM][K / 32] F32 (25.5 KiB at kM = 4, K = 3072).
// seed [gridDim.x][4] = {best approximate lower bound, row id}.
template <uint32_t kM>
__global__ __launch_bounds__(kHsThreads) void k_nc_hs4_scan(const uint16_t* __restrict__ x,
                                                            const uint4* __restrict__ codes,
                                                            const uint32_t* __restrict__ params,
                                                            const float2* __restrict__ meta,
                                                            const float4* __restrict__ xinfo, float* __restrict__ ub,
                                                            uint2* __restrict__ seed, uint32_t V, uint32_t K,
                                                            uint32_t M, uint32_t blk) {
    extern __shared__ uint4 s_hx[];
    __shared__ float    s_bv[kHsWaves][kM];
    __shared__ uint32_t s_bi[kHsWaves][kM];
    const uint32_t      k8 = K / 8u, nu = K / 32u, G = K / kNcHs4Group;
    float*              s_sx = reinterpret_cast<float*>(s_hx + kM * k8);
    for (uint32_t i = threadIdx.x; i < kM * k8; i += kHsThreads) {
        const uint32_t m = i / k8, c = i - m * k8;
        uint4          v = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) v = *reinterpret_cast<const uint4*>(x + uint64_t(m) * K + 8u * c);
        s_hx[i] = v;
    }
    hs_lds_barrier();
    for (uint32_t i = threadIdx.x; i < kM * nu; i += kHsThreads) {
        const uint32_t m = i / nu, u = i - m * nu;
        float          s = 0.0f;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            float xv[8];
            hs_bf16x8(s_hx[m * k8 + 4u * u + q], xv);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) s += xv[j];
        }
        s_sx[i] = s;
    }
    hs_lds_barrier();

    const uint32_t wid = threadIdx.x >> 5, lane = hs_lane();
    float          xn[kM], bv[kM];
    uint32_t       bi[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        xn[m] = xinfo[m < M ? m : 0u].x;
        bv[m] = -__builtin_inff();
        bi[m] = kNone;
    }

    const uint32_t start = blockIdx.x * blk < V ? blockIdx.x * blk : V;
    const uint32_t end   = V - start < blk ? V : start + blk;
    for (uint32_t row0 = start + wid * kHsRowsPerWave; row0 < end; row0 += kHsWaves * kHsRowsPerWave) {
        float acc[kHsRowsPerWave][kM];
#pragma unroll
        for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
        }
        for (uint32_t u = lane; u < nu; u += kWave) {
            uint4 cw[kHsRowsPerWave];
            float lo[kHsRowsPerWave], step[kHsRowsPerWave];
#pragma unroll
            for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                const uint32_t row = row0 + r < end ? row0 + r : end - 1u;  // clamped rows are never written
                cw[r]              = codes[uint64_t(row) * nu + u];
                const uint32_t p   = params[uint64_t(row) * G + (u >> 2)];
                lo[r]              = hs_bf16_lo(p);
                step[r]            = hs_bf16_hi(p);
            }
            float d[kHsRowsPerWave][kM];
#pragma unroll
            for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) d[r][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {  // code word q = elements 8 q .. 8 q + 7 of the span
                float cf[kHsRowsPerWave][8];
#pragma unroll
                for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                    const uint32_t word = q == 0u ? cw[r].x : q == 1u ? cw[r].y : q == 2u ? cw[r].z : cw[r].w;
                    hs_ubyte4(word & 0x0F0F0F0Fu, cf[r][0], cf[r][1], cf[r][2], cf[r][3]);
                    hs_ubyte4((word >> 4) & 0x0F0F0F0Fu, cf[r][4], cf[r][5], cf[r][6], cf[r][7]);
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    float xv[8];
                    hs_bf16x8(s_hx[m * k8 + 4u * u + q], xv);
#pragma unroll
                    for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                        float s = d[r][m];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) s = fmaf(cf[r][j], xv[j], s);
                        d[r][m] = s;
                    }
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                const float sx = s_sx[m * nu + u];
#pragma unroll
                for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                    acc[r][m] = fmaf(step[r], d[r][m], fmaf(lo[r], sx, acc[r][m]));
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                const float    dot = hs_wave_sum(acc[r][m]);
                const uint32_t row = row0 + r;
                if (lane == r * kM + m && row < end && m < M) {
                    const float2 mt  = meta[row];  // {bound, scale}
                    float        u   = __builtin_inff();
                    float        low = -__builtin_inff();
                    if (mt.x < __builtin_inff()) {
                        const float sh = mt.y * dot;
                        const float t  = mt.x * xn[m] + kHsAbs;
                        u              = sh + t;
                        low            = sh - t;
                    }
                    ub[uint64_t(m) * V + row] = u;
                    hs_am_take(low, row, bv[m], bi[m]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        hs_am_wave_reduce(bv[m], bi[m]);
        if (lane == 0u) {
            s_bv[wid][m] = bv[m];
            s_bi[wid][m] = bi[m];
        }
    }
    hs_lds_barrier();
    if (wid == 0u) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float    v = lane < kHsWaves ? s_bv[lane][m] : -__builtin_inff();
            uint32_t i = lane < kHsWaves ? s_bi[lane][m] : kNone;
            hs_am_wave_reduce(v, i);
            if (lane == 0u) seed[blockIdx.x * kNcHs4MaxRows + m] = make_uint2(__builtin_bit_cast(uint32_t, v), i);
        }
    }
}

// EXACT logit of one FP8 row for activation row xr, wave-uniform, no barrier: the chain / butterfly / scale of the GEMV
// with lane g = lane & (L - 1) (each L-lane group of the wave computes the same row).
__device__ __forceinline__ float hs_exact_row(const uint4* __restrict__ wr, const uint4* __restrict__ xr, float scale,
                                              uint32_t c16, uint32_t L) {
    float acc = 0.0f;
    for (uint32_t c = hs_lane() & (L - 1u); c < c16; c += L) {
        const uint4 wv = wr[c];
        float       wf[16], xa[8], xb[8];
        hs_fp8x4(wv.x, wf[0], wf[1], wf[2], wf[3]);
        hs_fp8x4(wv.y, wf[4], wf[5], wf[6], wf[7]);
        hs_fp8x4(wv.z, wf[8], wf[9], wf[10], wf[11]);
        hs_fp8x4(wv.w, wf[12], wf[13], wf[14], wf[15]);
        hs_bf16x8(xr[2u * c], xa);
        hs_bf16x8(xr[2u * c + 1u], xb);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc = fmaf(wf[j], xa[j], acc);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc = fmaf(wf[8u + j], xb[j], acc);
    }
    for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) acc += hs_xor_f(acc, msk);
    return acc * scale;
}

// One block per row m: combine the per-block bounds; lb[m] = max(best approximate bound, exact logit of its row).
__global__ __launch_bounds__(kHsThreads) void k_nc_hs4_seed(const uint8_t* __restrict__ w,
                                                            const float* __restrict__ scale,
                                                            const uint16_t* __restrict__ x,
                                                            const uint2* __restrict__ seed, float* __restrict__ lb,
                                                            uint32_t nscan, uint32_t K) {
    __shared__ float    s_v[kHsWaves];
    __shared__ uint32_t s_i[kHsWaves];
    __shared__ float    s_best_v;
    __shared__ uint32_t s_best_i;
    const uint32_t      m = blockIdx.x, wid = threadIdx.x >> 5, lane = hs_lane();
    float               bv = -__builtin_inff();
    uint32_t            bi = kNone;
    for (uint32_t i = threadIdx.x; i < nscan; i += kHsThreads) {
        const uint2 p = seed[i * kNcHs4MaxRows + m];
        hs_am_take(__builtin_bit_cast(float, p.x), p.y, bv, bi);
    }
    hs_am_wave_reduce(bv, bi);
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    hs_lds_barrier();
    if (wid == 0u) {
        float    v = lane < kHsWaves ? s_v[lane] : -__builtin_inff();
        uint32_t i = lane < kHsWaves ? s_i[lane] : kNone;
        hs_am_wave_reduce(v, i);
        if (lane == 0u) {
            s_best_v = v;
            s_best_i = i;
        }
    }
    hs_lds_barrier();
    if (wid != 0u) return;
    const float    approx = s_best_v;
    const uint32_t id     = s_best_i == kNone ? 0u : s_best_i;
    const float    y      = hs_exact_row(reinterpret_cast<const uint4*>(w + uint64_t(id) * K),
                                         reinterpret_cast<const uint4*>(x + uint64_t(m) * K), scale[id], K / 16u,
                                         hs_lpr(K));
    if (lane == 0u) lb[m] = y > approx ? y : approx;  // NaN y is ignored
}

__global__ __launch_bounds__(kHsThreads) void k_nc_hs4_filter(const float* __restrict__ ub,
                                                              const float* __restrict__ lb,
                                                              uint32_t* __restrict__ bcount,
                                                              int32_t* __restrict__ blist, uint32_t V, uint32_t M,
                                                              uint32_t blk) {
    __shared__ uint32_t s_cnt[kHsWaves];
    const uint32_t      g = blockIdx.x, wid = threadIdx.x >> 5, lane = hs_lane();
    const uint32_t      start = g * blk < V ? g * blk : V;
    const uint32_t      end   = V - start < blk ? V : start + blk;
    const uint32_t      sub   = (end - start + kHsThreads - 1u) / kHsThreads;
    const uint32_t      n0    = start + threadIdx.x * sub < end ? start + threadIdx.x * sub : end;
    const uint32_t      n1    = end - n0 < sub ? end : n0 + sub;
    for (uint32_t m = 0u; m < M; ++m) {
        const float  l    = lb[m];
        const float* u    = ub + uint64_t(m) * V;
        uint32_t     mine = 0u;
        for (uint32_t v = n0; v < n1; ++v) mine += !(u[v] < l) ? 1u : 0u;  // ties and NaN stay candidates
        uint32_t pre = 0u, tot = mine;
#pragma unroll
        for (uint32_t h = 1u; h < kWave; h <<= 1u) {  // exclusive prefix + wave total
            const uint32_t o = hs_xor_u(tot, h);
            if ((lane & h) != 0u) pre += o;
            tot += o;
        }
        if (lane == 0u) s_cnt[wid] = tot;
        hs_lds_barrier();
        uint32_t base = 0u, all = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kHsWaves; ++w) {
            const uint32_t c = s_cnt[w];
            if (w < wid) base += c;
            all += c;
        }
        const uint32_t slot = g * kNcHs4MaxRows + m;
        uint32_t       pos  = base + pre;
        if (mine != 0u && pos < kNcHs4CandCap) {
            for (uint32_t v = n0; v < n1 && pos < kNcHs4CandCap; ++v) {
                if (!(u[v] < l)) blist[uint64_t(slot) * kNcHs4CandCap + pos++] = static_cast<int32_t>(v);
            }
        }
        if (threadIdx.x == 0u) bcount[slot] = all;
        hs_lds_barrier();  // s_cnt is reused by the next m
    }
}

// force != 0 (screen disabled): every row goes to the full scan and nothing from Stage A is read.
__global__ __launch_bounds__(32) void k_nc_hs4_compact(const uint32_t* __restrict__ bcount,
                                                       const int32_t* __restrict__ blist,
                                                       const float4* __restrict__ xinfo, int32_t* __restrict__ cand,
                                                       uint32_t* __restrict__ count, uint32_t* __restrict__ overflow,
                                                       uint32_t force) {
    if (hs_lane() != 0u) return;
    const uint32_t m     = blockIdx.x;
    uint32_t       total = 0u, out = 0u;
    bool           ok    = false;
    if (force == 0u) {
        ok = xinfo[m].y != 0.0f;
        for (uint32_t g = 0u; g < kNcHs4FilterBlocks; ++g) {
            const uint32_t slot = g * kNcHs4MaxRows + m;
            const uint32_t c    = bcount[slot];
            const uint32_t take = c < kNcHs4CandCap - out ? c : kNcHs4CandCap - out;
            for (uint32_t i = 0u; i < take; ++i) cand[m * kNcHs4CandCap + out++] = blist[uint64_t(slot) * kNcHs4CandCap + i];
            total += c;
        }
    }
    while (out < kNcHs4CandCap) cand[m * kNcHs4CandCap + out++] = -1;
    count[m]    = total;
    overflow[m] = (!ok || total == 0u || total > kNcHs4CandCap) ? 1u : 0u;
}

// ---- Stage B: one wave per (candidate slot, m). ---------------------------------------------------------------------
__global__ __launch_bounds__(32) void k_nc_hs4_rescore(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                       const uint16_t* __restrict__ x, const int32_t* __restrict__ cand,
                                                       const uint32_t* __restrict__ overflow,
                                                       float* __restrict__ cand_val, uint32_t K) {
    const uint32_t j = blockIdx.x, m = blockIdx.y;
    if (overflow[m] != 0u) return;
    const int32_t id = cand[m * kNcHs4CandCap + j];
    if (id < 0) return;
    const float y = hs_exact_row(reinterpret_cast<const uint4*>(w + uint64_t(static_cast<uint32_t>(id)) * K),
                                 reinterpret_cast<const uint4*>(x + uint64_t(m) * K), scale[id], K / 16u, hs_lpr(K));
    if (hs_lane() == 0u) cand_val[m * kNcHs4CandCap + j] = y;
}

// =====================================================================================================================
// Stage C: full exact scan (only when some row overflowed). Same lane-group geometry as the GEMV; x [kM][K] staged in LDS
// once; one-chunk-ahead weight prefetch. kRW / kM never change bits.
// =====================================================================================================================
template <uint32_t kM, uint32_t kRW>
__global__ __launch_bounds__(kHsThreads) void k_nc_hs4_full(const uint8_t* __restrict__ w,
                                                            const float* __restrict__ scale,
                                                            const uint16_t* __restrict__ x,
                                                            const uint32_t* __restrict__ overflow,
                                                            float* __restrict__ logits, uint32_t V, uint32_t K,
                                                            uint32_t M) {
    extern __shared__ uint4 s_fx[];
    uint32_t                any = 0u;
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) any |= overflow[m < M ? m : 0u];
    const uint32_t L = hs_lpr(K);
    // nothing overflowed, or a padded (stall-avoidance) block: both block-uniform, before any barrier
    if (any == 0u || blockIdx.x * (kHsWaves * (kWave / L) * kRW) >= V) return;
    const uint32_t k8 = K / 8u, c16 = K / 16u;
    for (uint32_t i = threadIdx.x; i < kM * k8; i += kHsThreads) {
        const uint32_t m = i / k8, c = i - m * k8;
        uint4          v = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) v = *reinterpret_cast<const uint4*>(x + uint64_t(m) * K + 8u * c);
        s_fx[i] = v;
    }
    hs_lds_barrier();

    const uint32_t lane = hs_lane(), wid = threadIdx.x >> 5;
    const uint32_t q    = lane / L;
    const uint32_t g    = lane - q * L;
    const uint32_t rpw  = (kWave / L) * kRW;
    const uint32_t row0 = blockIdx.x * (kHsWaves * rpw) + wid * rpw + q * kRW;

    float        acc[kRW][kM];
    const uint4* wp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r < V ? row0 + r : V - 1u;  // clamped rows are never stored
        wp[r]              = reinterpret_cast<const uint4*>(w + uint64_t(row) * K);
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if (g < c16) {
        uint4 cur[kRW];
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) cur[r] = wp[r][g];
        for (uint32_t c = g; c < c16; c += L) {
            uint4 nxt[kRW];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) nxt[r] = cur[r];
            if (c + L < c16) {
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) nxt[r] = wp[r][c + L];
            }
            const uint2* xl = reinterpret_cast<const uint2*>(s_fx) + uint64_t(c) * 4u;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {  // elements 4 h .. 4 h + 3 of the chunk
                float wf[kRW][4];
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    const uint32_t wq = h == 0u ? cur[r].x : h == 1u ? cur[r].y : h == 2u ? cur[r].z : cur[r].w;
                    hs_fp8x4(wq, wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const uint2 v  = xl[uint64_t(m) * (2u * k8) + h];
                    const float x0 = hs_bf16_lo(v.x), x1 = hs_bf16_hi(v.x), x2 = hs_bf16_lo(v.y), x3 = hs_bf16_hi(v.y);
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
                        float s = acc[r][m];
                        s       = fmaf(wf[r][0], x0, s);
                        s       = fmaf(wf[r][1], x1, s);
                        s       = fmaf(wf[r][2], x2, s);
                        s       = fmaf(wf[r][3], x3, s);
                        acc[r][m] = s;
                    }
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) cur[r] = nxt[r];
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float v = acc[r][m];
            for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v += hs_xor_f(v, msk);
            if (g == ((r * kM + m) & (L - 1u)) && row < V && m < M) logits[uint64_t(m) * V + row] = v * scale[row];
        }
    }
}

// One 512-thread block per row m, ordered exactly like k_nc_argmax.
__global__ __launch_bounds__(kAmThreads) void k_nc_hs4_argmax(const float* __restrict__ logits,
                                                              const int32_t* __restrict__ cand,
                                                              const float* __restrict__ cand_val,
                                                              const uint32_t* __restrict__ overflow,
                                                              int32_t* __restrict__ ids, float* __restrict__ vals,
                                                              uint32_t V) {
    __shared__ float    s_v[kAmWaves];
    __shared__ uint32_t s_i[kAmWaves];
    const uint32_t      m  = blockIdx.x;
    float               bv = -__builtin_inff();
    uint32_t            bi = kNone;
    if (overflow[m] != 0u) {
        const float* p = logits + uint64_t(m) * V;
        for (uint32_t i = threadIdx.x; i < V; i += kAmThreads) hs_am_take(p[i], i, bv, bi);
    } else if (threadIdx.x < kNcHs4CandCap) {
        const int32_t id = cand[m * kNcHs4CandCap + threadIdx.x];
        if (id >= 0) hs_am_take(cand_val[m * kNcHs4CandCap + threadIdx.x], static_cast<uint32_t>(id), bv, bi);
    }
    hs_am_wave_reduce(bv, bi);
    const uint32_t wid = threadIdx.x >> 5, lane = hs_lane();
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    hs_lds_barrier();
    if (wid == 0u) {
        bv = lane < kAmWaves ? s_v[lane] : -__builtin_inff();
        bi = lane < kAmWaves ? s_i[lane] : kNone;
        hs_am_wave_reduce(bv, bi);
        if (lane == 0u) {
            ids[m]  = bi == kNone ? 0 : static_cast<int32_t>(bi);
            vals[m] = bv;
        }
    }
}

// =====================================================================================================================
// Host side
// =====================================================================================================================
std::atomic<int> g_nc_hs4_override{-1};  // -1 = env / default (opt-in off), 0 = off, 1 = on

bool hs_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_HEAD_SCREEN_4B_W6");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}

Status hs_hip(const char* fn) {
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(fn) + " failed: " + (name ? name : "unknown"));
}

Status hs_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool hs_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }
bool hs_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): bump a 1-D grid out of `2048 k +- 64` total waves.
uint32_t hs_avoid_2048(uint32_t gx, uint32_t waves_per_block) {
    for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
        const uint64_t total = uint64_t(gx) * waves_per_block;
        if (total < 1984u) return gx;
        const uint64_t rem = total & 2047u;
        if (rem > 64u && rem < 1984u) return gx;
        const uint64_t need = rem <= 64u ? (65u - rem) : (2048u - rem + 65u);
        gx += static_cast<uint32_t>((need + waves_per_block - 1u) / waves_per_block);
    }
    return gx;
}

Status hs_check_shape(const char* fn, uint32_t V, uint32_t K) {
    if (K == 0u || K % kNcHs4Group != 0u || K > kNcHs4MaxK) return hs_bad(fn, "need 0 < K <= 4096, K % 128 == 0");
    if (V > 0x7FFFFFFFu) return hs_bad(fn, "V too large");
    return Status::Ok();
}

// The full kernel derives its row range from blockIdx.x alone, so surplus (stall-avoidance) blocks see rows >= V.
template <uint32_t kM, uint32_t kRW>
Status hs_launch_full_t(hipStream_t st, uint32_t V, uint32_t K, uint32_t M, const uint8_t* w, const float* scale,
                        const uint16_t* x, const uint32_t* overflow, float* logits) {
    const uint32_t L   = K >= 1536u ? 32u : (K >= 512u ? 16u : 8u);
    const uint32_t rpb = kHsWaves * (kWave / L) * kRW;
    const uint32_t gx  = hs_avoid_2048(static_cast<uint32_t>((uint64_t(V) + rpb - 1u) / rpb), kHsWaves);
    hipLaunchKernelGGL((k_nc_hs4_full<kM, kRW>), dim3(gx), dim3(kHsThreads), size_t(kM) * K * 2u, st, w, scale, x,
                       overflow, logits, V, K, M);
    return hs_hip("launch_nc_fp8_head_screen_4b_argmax(full)");
}

template <uint32_t kM>
Status hs_launch_full(hipStream_t st, uint32_t V, uint32_t K, uint32_t M, const uint8_t* w, const float* scale,
                      const uint16_t* x, const uint32_t* overflow, float* logits) {
    if constexpr (kM == 1u) {
        if (V >= 65536u) return hs_launch_full_t<kM, 8u>(st, V, K, M, w, scale, x, overflow, logits);
    }
    if (V >= 16384u) return hs_launch_full_t<kM, 4u>(st, V, K, M, w, scale, x, overflow, logits);
    if (V >= 2048u) return hs_launch_full_t<kM, 2u>(st, V, K, M, w, scale, x, overflow, logits);
    return hs_launch_full_t<kM, 1u>(st, V, K, M, w, scale, x, overflow, logits);
}

template <uint32_t kM>
Status hs_launch_scan(hipStream_t st, uint32_t gx, const uint16_t* x, const uint4* codes, const uint32_t* params,
                      const float2* meta, const float4* xinfo, float* ub, uint2* seed, uint32_t V, uint32_t K,
                      uint32_t M) {
    const uint32_t blk = static_cast<uint32_t>((uint64_t(V) + gx - 1u) / gx);
    const size_t   lds = size_t(kM) * (size_t(K) * 2u + size_t(K / 32u) * 4u);
    hipLaunchKernelGGL(k_nc_hs4_scan<kM>, dim3(gx), dim3(kHsThreads), lds, st, x, codes, params, meta, xinfo, ub, seed,
                       V, K, M, blk);
    return hs_hip("launch_nc_fp8_head_screen_4b_argmax(scan)");
}

} // namespace

bool nc_head_screen_4b_w6_enabled() noexcept {
    const int ov = g_nc_hs4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return hs_env();
}

void nc_set_head_screen_4b_w6_override_for_test(int mode) noexcept {
    g_nc_hs4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_fp8_hs4_build(HipStream& stream, DeviceView w_q, DeviceView w_scale, uint32_t V, uint32_t K,
                               DeviceView table) {
    constexpr const char* fn = "launch_nc_fp8_hs4_build";
    if (V == 0u) return Status::Ok();
    if (Status s = hs_check_shape(fn, V, K); !s.ok()) return s;
    const NcFp8Hs4TableLayout t = nc_fp8_hs4_table_layout(V, K);
    if (!hs_holds(w_q, uint64_t(V) * K) || !hs_holds(w_scale, uint64_t(V) * 4u) || !hs_holds(table, t.bytes)) {
        return hs_bad(fn, "views too small");
    }
    if (!hs_aligned(w_q, 16u) || !hs_aligned(w_scale, 4u) || !hs_aligned(table, 16u)) {
        return hs_bad(fn, "alignment (w_q / table 16 B, scale 4 B) required");
    }
    auto*          base = static_cast<uint8_t*>(table.dev_ptr);
    const uint32_t gx   = hs_avoid_2048(static_cast<uint32_t>((uint64_t(V) + kHsWaves - 1u) / kHsWaves), kHsWaves);
    hipLaunchKernelGGL(k_nc_hs4_build, dim3(gx), dim3(kHsThreads), 0, static_cast<hipStream_t>(stream.native_handle()),
                       static_cast<const uint8_t*>(w_q.dev_ptr), static_cast<const float*>(w_scale.dev_ptr),
                       reinterpret_cast<uint32_t*>(base + t.codes), reinterpret_cast<uint32_t*>(base + t.params),
                       reinterpret_cast<float2*>(base + t.meta), reinterpret_cast<float*>(base + t.eps), V, K);
    return hs_hip(fn);
}

Status launch_nc_fp8_head_screen_4b_argmax(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, DeviceView w_q,
                                           DeviceView w_scale, uint32_t V, DeviceView table, DeviceView scratch,
                                           DeviceView out_ids_i32, DeviceView out_vals_f32) {
    constexpr const char* fn = "launch_nc_fp8_head_screen_4b_argmax";
    if (M == 0u) return Status::Ok();
    if (M > kNcHs4MaxRows) return hs_bad(fn, "M must be <= 4");
    if (V == 0u) return hs_bad(fn, "V must be > 0");
    if (Status s = hs_check_shape(fn, V, K); !s.ok()) return s;
    const bool                  screen = nc_head_screen_4b_w6_enabled();
    const NcFp8Hs4ScratchLayout l      = nc_fp8_hs4_scratch_layout(M, V);
    const NcFp8Hs4TableLayout   t      = nc_fp8_hs4_table_layout(V, K);
    if (!hs_holds(x_bf16, uint64_t(M) * K * 2u) || !hs_holds(w_q, uint64_t(V) * K) ||
        !hs_holds(w_scale, uint64_t(V) * 4u) || !hs_holds(scratch, l.bytes) || !hs_holds(out_ids_i32, uint64_t(M) * 4u) ||
        !hs_holds(out_vals_f32, uint64_t(M) * 4u) || (screen && !hs_holds(table, t.bytes))) {
        return hs_bad(fn, "views too small");
    }
    if (!hs_aligned(x_bf16, 16u) || !hs_aligned(w_q, 16u) || !hs_aligned(w_scale, 4u) || !hs_aligned(scratch, 16u) ||
        !hs_aligned(out_ids_i32, 4u) || !hs_aligned(out_vals_f32, 4u) || (screen && !hs_aligned(table, 16u))) {
        return hs_bad(fn, "alignment (x / w_q / table / scratch 16 B, scale / outputs 4 B) required");
    }

    const hipStream_t st    = static_cast<hipStream_t>(stream.native_handle());
    const auto*       x     = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    const auto*       w     = static_cast<const uint8_t*>(w_q.dev_ptr);
    const auto*       scale = static_cast<const float*>(w_scale.dev_ptr);
    auto*             sb    = static_cast<uint8_t*>(scratch.dev_ptr);
    auto*             ovf   = reinterpret_cast<uint32_t*>(sb + l.overflow);
    auto*             count = reinterpret_cast<uint32_t*>(sb + l.count);
    auto*             lb    = reinterpret_cast<float*>(sb + l.lb);
    auto*             xinfo = reinterpret_cast<float4*>(sb + l.xinfo);
    auto*             seed  = reinterpret_cast<uint2*>(sb + l.seed);
    auto*             cand  = reinterpret_cast<int32_t*>(sb + l.cand);
    auto*             cval  = reinterpret_cast<float*>(sb + l.cand_val);
    auto*             bcnt  = reinterpret_cast<uint32_t*>(sb + l.bcount);
    auto*             blist = reinterpret_cast<int32_t*>(sb + l.blist);
    auto*             ub    = reinterpret_cast<float*>(sb + l.ub);
    auto*             lg    = reinterpret_cast<float*>(sb + l.logits);
    const uint32_t    kM    = M <= 1u ? 1u : M <= 2u ? 2u : 4u;

    if (screen) {
        const auto*    tb     = static_cast<const uint8_t*>(table.dev_ptr);
        const auto*    codes  = reinterpret_cast<const uint4*>(tb + t.codes);
        const auto*    params = reinterpret_cast<const uint32_t*>(tb + t.params);
        const auto*    meta   = reinterpret_cast<const float2*>(tb + t.meta);
        // at most 384 blocks (3072 waves); only 249..264 blocks fall into the 2048-wave stall window and get bumped
        const uint32_t gsl = hs_avoid_2048(
            std::min<uint32_t>(static_cast<uint32_t>((uint64_t(V) + 31u) / 32u), kNcHs4ScanBlocks), kHsWaves);
        hipLaunchKernelGGL(k_nc_hs4_xinfo, dim3(M), dim3(32), 0, st, x, xinfo, K);
        if (Status s = hs_hip(fn); !s.ok()) return s;
        Status s = kM == 1u   ? hs_launch_scan<1u>(st, gsl, x, codes, params, meta, xinfo, ub, seed, V, K, M)
                   : kM == 2u ? hs_launch_scan<2u>(st, gsl, x, codes, params, meta, xinfo, ub, seed, V, K, M)
                              : hs_launch_scan<4u>(st, gsl, x, codes, params, meta, xinfo, ub, seed, V, K, M);
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_nc_hs4_seed, dim3(M), dim3(kHsThreads), 0, st, w, scale, x, seed, lb, gsl, K);
        if (s = hs_hip(fn); !s.ok()) return s;
        const uint32_t blk = static_cast<uint32_t>((uint64_t(V) + kNcHs4FilterBlocks - 1u) / kNcHs4FilterBlocks);
        hipLaunchKernelGGL(k_nc_hs4_filter, dim3(kNcHs4FilterBlocks), dim3(kHsThreads), 0, st, ub, lb, bcnt, blist, V,
                           M, blk);
        if (s = hs_hip(fn); !s.ok()) return s;
    }
    hipLaunchKernelGGL(k_nc_hs4_compact, dim3(M), dim3(32), 0, st, bcnt, blist, xinfo, cand, count, ovf,
                       screen ? 0u : 1u);
    if (Status s = hs_hip(fn); !s.ok()) return s;
    if (screen) {
        hipLaunchKernelGGL(k_nc_hs4_rescore, dim3(kNcHs4CandCap, M), dim3(32), 0, st, w, scale, x, cand, ovf, cval, K);
        if (Status s = hs_hip(fn); !s.ok()) return s;
    }
    Status s = kM == 1u   ? hs_launch_full<1u>(st, V, K, M, w, scale, x, ovf, lg)
               : kM == 2u ? hs_launch_full<2u>(st, V, K, M, w, scale, x, ovf, lg)
                          : hs_launch_full<4u>(st, V, K, M, w, scale, x, ovf, lg);
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_nc_hs4_argmax, dim3(M), dim3(kAmThreads), 0, st, lg, cand, cval, ovf,
                       static_cast<int32_t*>(out_ids_i32.dev_ptr), static_cast<float*>(out_vals_f32.dev_ptr), V);
    return hs_hip(fn);
}

} // namespace magneto::nemochonk
