// models/nemochonk/kernels/nemochonk_dsa_moe.hip -- NemoChonk DSA sparse MQA, lightning indexer, Clamped ReLU^2,
// sigmoid top-K router and OCP MXFP4 Shortcut Latent MoE (IEEE-strict TU: NOT named `*_wmma*`, so cmake/HipR9700.cmake
// compiles it with `-fno-fast-math -ffp-contract=off`; every FMA below is an explicit fmaf).
//
// Contract: nemochonk_dsa_moe.hpp. gfx1201 wave32 discipline:
//   * __launch_bounds__ on every kernel, LDS-only barriers (nc_lds_barrier, never __syncthreads()), no float atomics.
//   * Register arrays are only indexed with compile-time indices after full unrolling (PRIV = 0 / no scratch).
//   * Cross-lane reductions use ds_bpermute xor-butterflies (commutative adds => every lane holds the identical sum).

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_moe_internal.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace magneto::nemochonk {
namespace {

constexpr uint32_t kWave   = 32u;
constexpr uint32_t kNoIdx  = 0xFFFFFFFFu;

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
__device__ __forceinline__ void nc_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t nc_lane() { return threadIdx.x & (kWave - 1u); }

__device__ __forceinline__ uint32_t nc_bperm(uint32_t src_lane, uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(src_lane << 2), static_cast<int>(v)));
#else
    (void)src_lane;
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_xor_u(uint32_t v, uint32_t m) { return nc_bperm(nc_lane() ^ m, v); }

__device__ __forceinline__ float nc_xor_f(float v, uint32_t m) {
    return __builtin_bit_cast(float, nc_xor_u(__builtin_bit_cast(uint32_t, v), m));
}

__device__ __forceinline__ float nc_wave_sum(float v) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) v += nc_xor_f(v, m);
    return v;
}

__device__ __forceinline__ uint32_t nc_wave_incl_scan(uint32_t v) {
    const uint32_t lane = nc_lane();
#pragma unroll
    for (uint32_t d = 1u; d < kWave; d <<= 1u) {
        const uint32_t o = nc_bperm(lane >= d ? lane - d : lane, v);
        if (lane >= d) v += o;
    }
    return v;
}

// BF16 <-> F32 (BF16 stored as raw uint16 bits).
__device__ __forceinline__ float nc_bf16_lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float nc_bf16_hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xFFFF0000u); }
__device__ __forceinline__ float nc_bf16(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }

__device__ __forceinline__ uint16_t nc_f2bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);                    // RNE
}

template <uint32_t kN>
__device__ __forceinline__ void nc_load_bf16(const uint16_t* p, float (&f)[kN]) {
    if constexpr (kN == 8u) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        f[0] = nc_bf16_lo(u.x); f[1] = nc_bf16_hi(u.x);
        f[2] = nc_bf16_lo(u.y); f[3] = nc_bf16_hi(u.y);
        f[4] = nc_bf16_lo(u.z); f[5] = nc_bf16_hi(u.z);
        f[6] = nc_bf16_lo(u.w); f[7] = nc_bf16_hi(u.w);
    } else {
        static_assert(kN == 4u, "nc_load_bf16: 4 or 8 elements");
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        f[0] = nc_bf16_lo(u.x); f[1] = nc_bf16_hi(u.x);
        f[2] = nc_bf16_lo(u.y); f[3] = nc_bf16_hi(u.y);
    }
}

// OCP E2M1 nibble -> F32 without a LUT. mag = (e1 e0 m): mag >= 2 -> exponent 126 + e, mantissa bit m;
// mag == 1 -> 0.5; mag == 0 -> 0. Sign = bit 3 (nibble 8 -> -0.0f).
__device__ __forceinline__ float nc_e2m1(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t bits = mag >= 2u ? ((mag + 252u) << 22) : (mag == 1u ? 0x3F000000u : 0u);
    return __builtin_bit_cast(float, bits | ((nib & 8u) << 28));
}

// UE8M0 scale exactly as specified: bit_cast<float>(u8 << 23).
__device__ __forceinline__ float nc_ue8m0(uint32_t u8) { return __builtin_bit_cast(float, u8 << 23); }

// ---- FP8 E4M3FN (OCP) KV storage helpers: storage ONLY. Attention math stays FP32 on dequantized values. -------------
// 4 E4M3FN bytes (one uint32) -> 4 exact F32 (v_cvt_pk_f32_fp8 on gfx12; exact software decode elsewhere).
[[maybe_unused]] __device__ __forceinline__ float nc_fp8_sw(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return __builtin_bit_cast(float, 0x7FC00000u);
    if (e == 0u) {
        const float v = static_cast<float>(m) * (1.0f / 512.0f);
        return s != 0u ? -v : v;
    }
    return __builtin_bit_cast(float, s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void nc_fp8x4(uint32_t w, float* f) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    typedef float v2f __attribute__((ext_vector_type(2)));
    const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    f[0] = lo[0], f[1] = lo[1], f[2] = hi[0], f[3] = hi[1];
#else
    f[0] = nc_fp8_sw(w & 0xFFu), f[1] = nc_fp8_sw((w >> 8) & 0xFFu), f[2] = nc_fp8_sw((w >> 16) & 0xFFu);
    f[3] = nc_fp8_sw(w >> 24);
#endif
}

// 4 F32 (pre-scaled into +-448) -> 4 E4M3FN bytes, RNE, saturating clamp.
__device__ __forceinline__ uint32_t nc_pack_fp8x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0, false);
    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), pk, true);
    return static_cast<uint32_t>(pk);
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0u;  // host pass only
#endif
}

// kN (4 or 8) consecutive K / V / IK elements of row `row` (element offset `e0` inside the row of `dim`): BF16 slab, or
// FP8 slab * per-row F32 scale (dequantized to F32 on load).
template <uint32_t kN, bool kFp8>
__device__ __forceinline__ void nc_load_kv(const void* slab, const float* scale, uint64_t row, uint32_t dim, uint32_t e0,
                                           float (&f)[kN]) {
    if constexpr (kFp8) {
        const uint8_t* p = static_cast<const uint8_t*>(slab) + row * dim + e0;
        const float    s = scale[row];
        if constexpr (kN == 8u) {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            nc_fp8x4(u.x, f);
            nc_fp8x4(u.y, f + 4);
        } else {
            static_assert(kN == 4u, "nc_load_kv: 4 or 8 elements");
            nc_fp8x4(*reinterpret_cast<const uint32_t*>(p), f);
        }
#pragma unroll
        for (uint32_t i = 0u; i < kN; ++i) f[i] = f[i] * s;
    } else {
        (void)scale;
        nc_load_bf16<kN>(static_cast<const uint16_t*>(slab) + row * dim + e0, f);
    }
}

__device__ __forceinline__ float nc_clamped_relu2(float v, float c) {
    const float y = fmaxf(0.0f, c * tanhf(v / c));
    return y * y;
}

__device__ __forceinline__ float nc_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// =====================================================================================================================
// 1. Clamped ReLU^2 (elementwise, grid-stride)
// =====================================================================================================================
constexpr uint32_t kEwThreads = 256u;

__global__ __launch_bounds__(kEwThreads) void k_nc_clamped_relu2(const uint16_t* __restrict__ in,
                                                                  uint16_t* __restrict__ out, uint64_t n, float c) {
    const uint64_t step = uint64_t(gridDim.x) * kEwThreads;
    for (uint64_t i = uint64_t(blockIdx.x) * kEwThreads + threadIdx.x; i < n; i += step) {
        out[i] = nc_f2bf16(nc_clamped_relu2(nc_bf16(in[i]), c));
    }
}

// =====================================================================================================================
// 2. Router top-K: one wave per token, E/32 keys per lane in registers, topk rounds of a wave argmax. No barriers.
// =====================================================================================================================
constexpr uint32_t kRtThreads = 256u;
constexpr uint32_t kRtPerLane = kNcRouterMaxExperts / kWave;  // 16

// Strict total order on (key, id): key desc, id asc; kNoIdx never wins.
__device__ __forceinline__ bool nc_better(float ka, uint32_t ia, float kb, uint32_t ib) {
    if (ia == kNoIdx) return false;
    if (ib == kNoIdx) return true;
    return ka > kb || (ka == kb && ia < ib);
}

__global__ __launch_bounds__(kRtThreads) void k_nc_router_topk(const float* __restrict__ logits,
                                                                const float* __restrict__ bias,
                                                                int32_t* __restrict__ ids, float* __restrict__ wts,
                                                                uint32_t T, uint32_t E, uint32_t topk, float scale,
                                                                uint32_t bias_on_logits) {
    const uint32_t t = blockIdx.x * (kRtThreads / kWave) + (threadIdx.x >> 5);
    if (t >= T) return;  // wave-uniform; this kernel has no barrier
    const uint32_t lane = nc_lane();
    const float*   lg   = logits + uint64_t(t) * E;

    float    key[kRtPerLane];
    uint32_t avail = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kRtPerLane; ++i) {
        const uint32_t e = lane + i * kWave;
        key[i]           = 0.0f;
        if (e < E) {
            const float x = lg[e];
            const float b = bias[e];
            float       k = bias_on_logits != 0u ? x + b : nc_sigmoid(x) + b;
            if (k != k) k = __builtin_inff();
            key[i] = k;
            avail |= 1u << i;
        }
    }

    uint32_t my_id = kNoIdx;  // lane k holds the k-th winner
    for (uint32_t k = 0u; k < topk; ++k) {
        float    bk = 0.0f;
        uint32_t bi = kNoIdx;
#pragma unroll
        for (uint32_t i = 0u; i < kRtPerLane; ++i) {
            const uint32_t e = lane + i * kWave;
            if (((avail >> i) & 1u) != 0u && nc_better(key[i], e, bk, bi)) {
                bk = key[i];
                bi = e;
            }
        }
#pragma unroll
        for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
            const float    ok = nc_xor_f(bk, m);
            const uint32_t oi = nc_xor_u(bi, m);
            if (nc_better(ok, oi, bk, bi)) {
                bk = ok;
                bi = oi;
            }
        }
        // Total order => every lane converged on the same winner (topk <= E => bi != kNoIdx).
        if (bi != kNoIdx && (bi & (kWave - 1u)) == lane) avail &= ~(1u << (bi >> 5));
        if (lane == k) my_id = bi;
    }

    const bool  mine  = lane < topk && my_id < E;
    const float score = mine ? nc_sigmoid(lg[my_id]) : 0.0f;
    float       sum   = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {  // sequential k-order sum, identical on every lane
        sum = sum + __builtin_bit_cast(float, nc_bperm(k, __builtin_bit_cast(uint32_t, score)));
    }
    if (lane < topk) {
        const uint64_t o = uint64_t(t) * topk + lane;
        ids[o]           = mine ? static_cast<int32_t>(my_id) : -1;
        wts[o]           = (mine && sum > 0.0f) ? score / sum * scale : 0.0f;
    }
}

// =====================================================================================================================
// 3. MXFP4 dequant -> F32: one thread per uint32 (8 outputs inside one 32-element scale block).
// =====================================================================================================================
__global__ __launch_bounds__(kEwThreads) void k_nc_mxfp4_dequant(const uint32_t* __restrict__ packed,
                                                                  const uint8_t* __restrict__ scales,
                                                                  float* __restrict__ out, uint64_t rows,
                                                                  uint64_t words_per_row) {
    const uint64_t total = rows * words_per_row;
    const uint64_t bpr   = words_per_row / 4u;  // scale blocks per row
    const uint64_t step  = uint64_t(gridDim.x) * kEwThreads;
    for (uint64_t g = uint64_t(blockIdx.x) * kEwThreads + threadIdx.x; g < total; g += step) {
        const uint64_t r = g / words_per_row;
        const uint64_t w = g - r * words_per_row;
        const uint32_t u = packed[g];
        const float    s = nc_ue8m0(scales[r * bpr + (w >> 2)]);
        float4         a, b;
        a.x            = nc_e2m1(u & 15u) * s;
        a.y            = nc_e2m1((u >> 4) & 15u) * s;
        a.z            = nc_e2m1((u >> 8) & 15u) * s;
        a.w            = nc_e2m1((u >> 12) & 15u) * s;
        b.x            = nc_e2m1((u >> 16) & 15u) * s;
        b.y            = nc_e2m1((u >> 20) & 15u) * s;
        b.z            = nc_e2m1((u >> 24) & 15u) * s;
        b.w            = nc_e2m1(u >> 28) * s;
        float4* o      = reinterpret_cast<float4*>(out + g * 8u);
        o[0]           = a;
        o[1]           = b;
    }
}

// =====================================================================================================================
// 4. MXFP4 Shortcut Latent MoE, SIMT path (three launches, deterministic, no atomics).
//    Every weight load is one uint4 = 16 B = 32 E2M1 nibbles = exactly ONE MXFP4 block sharing ONE UE8M0 scale byte.
//    A row of C = cols / 32 chunks is owned by kLPR lanes of a wave (kLPR in {8, 16, 32}, the largest dividing C, so
//    K = 768 -> 24 chunks -> 8 lanes x 3 chunks, every lane busy; 32 / kLPR rows per wave). Lane g of a row accumulates
//    chunks c = g, g + kLPR, ... as acc = fmaf(dot32(chunk, x[32 c, +32)), scale_c, acc) (dot32 = fixed fmaf chain),
//    then a fixed xor butterfly over the kLPR lanes. kLPR depends only on the row length, never on T, so every tiling
//    of one launch is bit-identical (the T <= 16 vs T > 16 contract).
//    Stage 1: inter[p, n]  = clamped_relu2(W1[e_p][n] . x[t_p])                     grid P x (N / rows_per_block)
//    Stage 2: part[p, j]   = W2[e_p][j] . inter[p]   (unweighted, F32)              grid P x (K / rows_per_block)
//    Reduce : out[t, j]    = bf16(acc), acc = acc + w[t,k] * part[t*topk+k, j], k = 0..topk-1 ascending (valid ids)
//    Stage 2 runs T * topk * row_tiles workgroups (T = 1: 10 x 96 = 960 for K = 768) with ONE barrier each.
// =====================================================================================================================
constexpr uint32_t kMoeThreads = 256u;
constexpr uint32_t kMoeWaves   = kMoeThreads / kWave;  // 8
// LDS activation layout: 32-element chunk c (8 float4) lives at float4 [9 c, 9 c + 8) -- one pad float4 per chunk, so
// the lanes of a row group (reading chunks c, c + 1, ... in the same instruction) are 144 B apart instead of 128 B and
// spread over the LDS banks (was an 8-way bank conflict at kLPR = 8).
constexpr uint32_t kMoeXsChunk = 9u;
constexpr uint32_t kMoeXsF4    = kNcMoeMaxDim / 32u * kMoeXsChunk;  // 1152 float4 = 18 KiB
__device__ __forceinline__ uint32_t nc_xs4(uint32_t i4) { return i4 + (i4 >> 3); }

// 8 packed E2M1 nibbles -> 8 exact F32 (nibble i = bits [4i, 4i + 4), element 2b = low nibble of byte b).
// gfx12: v_perm_b32 maps each 3-bit magnitude to its exact E4M3FN byte {0, .5, 1, 1.5, 2, 3, 4, 6}, OR the sign, and
// v_cvt_pk_f32_fp8 widens (0-bit-diff vs nc_e2m1 on all 16 codes incl. -0).
__device__ __forceinline__ void nc_unpack8_e2m1(uint32_t w, float4& a, float4& b) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    typedef float v2f __attribute__((ext_vector_type(2)));
    const uint32_t fe  = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, w & 0x07070707u) | ((w & 0x08080808u) << 4);
    const uint32_t wo  = w >> 4;
    const uint32_t fo  = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, wo & 0x07070707u) | ((wo & 0x08080808u) << 4);
    const v2f      e02 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fe), false);
    const v2f      e46 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fe), true);
    const v2f      o13 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fo), false);
    const v2f      o57 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fo), true);
    a = make_float4(e02[0], o13[0], e02[1], o13[1]);
    b = make_float4(e46[0], o57[0], e46[1], o57[1]);
#else
    a = make_float4(nc_e2m1(w & 15u), nc_e2m1((w >> 4) & 15u), nc_e2m1((w >> 8) & 15u), nc_e2m1((w >> 12) & 15u));
    b = make_float4(nc_e2m1((w >> 16) & 15u), nc_e2m1((w >> 20) & 15u), nc_e2m1((w >> 24) & 15u), nc_e2m1(w >> 28));
#endif
}

__device__ __forceinline__ float nc_fma8(const float4& wa, const float4& wb, const float4& xa, const float4& xb,
                                         float s) {
    s = fmaf(wa.x, xa.x, s);
    s = fmaf(wa.y, xa.y, s);
    s = fmaf(wa.z, xa.z, s);
    s = fmaf(wa.w, xa.w, s);
    s = fmaf(wb.x, xb.x, s);
    s = fmaf(wb.y, xb.y, s);
    s = fmaf(wb.z, xb.z, s);
    s = fmaf(wb.w, xb.w, s);
    return s;
}

// dot of one 32-element MXFP4 block (uint4) with 32 F32 activations xs[0..7] (float4) -- unscaled, fixed fmaf chain.
__device__ __forceinline__ float nc_dot32_e2m1(const uint4& w, const float4* xs) {
    float4 a, b;
    float  s = 0.0f;
    nc_unpack8_e2m1(w.x, a, b);
    s = nc_fma8(a, b, xs[0], xs[1], s);
    nc_unpack8_e2m1(w.y, a, b);
    s = nc_fma8(a, b, xs[2], xs[3], s);
    nc_unpack8_e2m1(w.z, a, b);
    s = nc_fma8(a, b, xs[4], xs[5], s);
    nc_unpack8_e2m1(w.w, a, b);
    s = nc_fma8(a, b, xs[6], xs[7], s);
    return s;
}

// [NC-W7] Exact stand-in for the fmaf chain over a group of weights whose activations are all +0.0f: every product is a
// signed zero, so the chain returns `s` unchanged except that s == -0.0f survives only if every weight of the group has
// its sign bit set (-0 + -0 = -0, -0 + +0 = +0). `signs` = the group's nibble sign bits, `mask` = all of them.
__device__ __forceinline__ float nc_zero_group(float s, uint32_t signs, uint32_t mask) {
    return s + ((signs & mask) == mask ? -0.0f : 0.0f);
}

__device__ __forceinline__ bool nc_f4_all_pzero(const float4& x) {
    return (__builtin_bit_cast(uint32_t, x.x) | __builtin_bit_cast(uint32_t, x.y) | __builtin_bit_cast(uint32_t, x.z) |
            __builtin_bit_cast(uint32_t, x.w)) == 0u;
}

__device__ __forceinline__ float nc_fma4(const float4& w, const float4& x, float s) {
    s = fmaf(w.x, x.x, s);
    s = fmaf(w.y, x.y, s);
    s = fmaf(w.z, x.z, s);
    return fmaf(w.w, x.w, s);
}

// nc_fma8 over one packed weight word with a zero test per 4 activations; 0-bit-diff for every input. The word is only
// unpacked when at least one half is active.
__device__ __forceinline__ float nc_fma8_sparse4(uint32_t w, const float4& xa, const float4& xb, float s) {
    const bool za = nc_f4_all_pzero(xa), zb = nc_f4_all_pzero(xb);
    if (za && zb) return nc_zero_group(s, w, 0x88888888u);
    float4 a, b;
    nc_unpack8_e2m1(w, a, b);
    s = za ? nc_zero_group(s, w, 0x00008888u) : nc_fma4(a, xa, s);
    return zb ? nc_zero_group(s, w, 0x88880000u) : nc_fma4(b, xb, s);
}

__device__ __forceinline__ float nc_dot32_e2m1_sparse4(const uint4& w, const float4* xs) {
    float s = nc_fma8_sparse4(w.x, xs[0], xs[1], 0.0f);
    s       = nc_fma8_sparse4(w.y, xs[2], xs[3], s);
    s       = nc_fma8_sparse4(w.z, xs[4], xs[5], s);
    return nc_fma8_sparse4(w.w, xs[6], xs[7], s);
}

// Stage-2 activation sparsity (MAGNETO_NC_SPARSE_W2 = 0 | 1 | 2).
constexpr uint32_t kSpDense  = 0u;
constexpr uint32_t kSpChunk  = 1u;   // skip 32-wide all-zero chunks
constexpr uint32_t kSpGroup4 = 2u;   // kSpChunk + skip all-zero 4-wide groups inside the remaining chunks

// One MXFP4 row dot over C chunks by the kLPR-lane group of `g` (lane index inside the group); the group-reduced sum is
// returned on every lane of the group. `wr` / `sr` = row base (uint4 / scale bytes); `xs` = LDS F32 row (float4).
template <uint32_t kLPR>
__device__ __forceinline__ float nc_mx_row_dot(const uint4* __restrict__ wr, const uint8_t* __restrict__ sr,
                                               const float4* xs, uint32_t C, uint32_t g, bool live) {
    float acc = 0.0f;
    if (live) {
        for (uint32_t c = g; c < C; c += kLPR) {
            const uint4 u  = wr[c];
            const float sc = nc_ue8m0(sr[c]);
            acc            = fmaf(nc_dot32_e2m1(u, xs + kMoeXsChunk * c), sc, acc);
        }
    }
#pragma unroll
    for (uint32_t m = kLPR >> 1; m >= 1u; m >>= 1u) acc += nc_xor_f(acc, m);
    return acc;
}

// Wave32 ballot over 32 chunks [c_base, c_base + 32): bit l is 1 iff chunk c_base + l (< C) has any element whose raw
// IEEE-754 bit pattern != +0.0f (0x00000000u). Bit l == 0 guarantees all 32 floats in the chunk are literally +0.0f.
__device__ __forceinline__ uint32_t nc_chunk_active_ballot(const float4* xs, uint32_t C, uint32_t c_base) {
    const uint32_t c  = c_base + nc_lane();
    uint32_t       nz = 0u;
    if (c < C) {
        const uint4* u = reinterpret_cast<const uint4*>(xs + kMoeXsChunk * c);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint4 v = u[j];
            nz |= v.x | v.y | v.z | v.w;
        }
    }
    return static_cast<uint32_t>(__ballot(nz != 0u ? 1 : 0));
}

// Activation-sparse Stage-2 row dot: 100.00000% 0-bit-diff vs nc_mx_row_dot<kLPR> across ALL IEEE-754 inputs
// (including -0.0f, NaN, and UE8M0 == 255 -> +inf scale yielding NaN). Four scalar SGPR bitmasks m0..m3 cover C <= 128
// chunks with zero local register arrays (PRIV = 0) and zero extra LDS.
template <uint32_t kLPR, uint32_t kSp>
__device__ __forceinline__ float nc_mx_row_dot_sparse(const uint4* __restrict__ wr, const uint8_t* __restrict__ sr,
                                                      const float4* xs, uint32_t C, uint32_t g, bool live, uint32_t m0,
                                                      uint32_t m1, uint32_t m2, uint32_t m3) {
    float acc = 0.0f;
    if (live) {
        for (uint32_t c = g; c < C; c += kLPR) {
            const uint32_t w     = c >> 5;
            const uint32_t mword = (w < 2u) ? (w == 0u ? m0 : m1) : (w == 2u ? m2 : m3);
            const uint8_t  sb    = sr[c];
            if (((mword >> (c & 31u)) & 1u) == 0u && __builtin_expect(sb != 255u, 1)) {
                acc = acc + 0.0f;
                continue;
            }
            const uint4   u  = wr[c];
            const float   sc = nc_ue8m0(sb);
            const float4* xc = xs + kMoeXsChunk * c;
            if constexpr (kSp == kSpGroup4) {
                acc = fmaf(nc_dot32_e2m1_sparse4(u, xc), sc, acc);
            } else {
                acc = fmaf(nc_dot32_e2m1(u, xc), sc, acc);
            }
        }
    }
#pragma unroll
    for (uint32_t m = kLPR >> 1; m >= 1u; m >>= 1u) acc += nc_xor_f(acc, m);
    return acc;
}

// Stage 1: block = (pair p, tile of 8 * (32 / kLPR) rows of W1[eid]); x[t] staged to LDS as F32.
template <uint32_t kLPR>
__global__ __launch_bounds__(kMoeThreads) void k_nc_moe_s1(const uint16_t* __restrict__ x,
                                                           const uint4* __restrict__ w1,
                                                           const uint8_t* __restrict__ s1,
                                                           const int32_t* __restrict__ ids,
                                                           float* __restrict__ inter, uint32_t P, uint32_t E,
                                                           uint32_t topk, uint32_t k_in, uint32_t n_inter,
                                                           uint32_t row_tiles, float clamp_scale) {
    constexpr uint32_t kRP = kWave / kLPR;  // rows per wave
    __shared__ float4  s_x[kMoeXsF4];

    const uint32_t p = blockIdx.x / row_tiles;
    if (p >= P) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier
    const int32_t eid = ids[p];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return;  // block-uniform: invalid pairs are skipped by the reduce
    const uint32_t tile = blockIdx.x - p * row_tiles;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t q    = lane / kLPR;
    const uint32_t g    = lane - q * kLPR;
    const uint32_t row  = tile * (kMoeWaves * kRP) + wid * kRP + q;

    const uint32_t  t  = p / topk;
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(x + uint64_t(t) * k_in);
    for (uint32_t i4 = threadIdx.x; i4 < k_in / 4u; i4 += kMoeThreads) {
        const uint32_t a = xw[2u * i4], b = xw[2u * i4 + 1u];
        s_x[nc_xs4(i4)]  = make_float4(nc_bf16_lo(a), nc_bf16_hi(a), nc_bf16_lo(b), nc_bf16_hi(b));
    }
    nc_lds_barrier();

    const uint32_t C     = k_in / 32u;  // uint4 chunks (= scale bytes) per W1 row
    const bool     live  = row < n_inter;
    const uint64_t rbase = uint64_t(static_cast<uint32_t>(eid)) * n_inter + (live ? row : 0u);
    const float    v     = nc_mx_row_dot<kLPR>(w1 + rbase * C, s1 + rbase * C, s_x, C, g, live);
    if (live && g == 0u) inter[uint64_t(p) * n_inter + row] = nc_clamped_relu2(v, clamp_scale);
}

// Stage 2: block = (pair p, tile of 8 * (32 / kLPR) rows of W2[eid]); inter[p] staged to LDS once (ONE barrier).
template <uint32_t kLPR, uint32_t kSp>
__global__ __launch_bounds__(kMoeThreads) void k_nc_moe_s2(const float* __restrict__ inter,
                                                           const uint4* __restrict__ w2,
                                                           const uint8_t* __restrict__ s2,
                                                           const int32_t* __restrict__ ids,
                                                           float* __restrict__ part, uint32_t P, uint32_t E,
                                                           uint32_t k_in, uint32_t n_inter, uint32_t row_tiles) {
    constexpr uint32_t kRP = kWave / kLPR;
    __shared__ float4  s_x[kMoeXsF4];

    const uint32_t p = blockIdx.x / row_tiles;
    if (p >= P) return;  // padded grid; block-uniform
    const int32_t eid = ids[p];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return;  // block-uniform
    const uint32_t tile = blockIdx.x - p * row_tiles;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t q    = lane / kLPR;
    const uint32_t g    = lane - q * kLPR;
    const uint32_t row  = tile * (kMoeWaves * kRP) + wid * kRP + q;

    const float4* src = reinterpret_cast<const float4*>(inter + uint64_t(p) * n_inter);
    for (uint32_t i = threadIdx.x; i < n_inter / 4u; i += kMoeThreads) s_x[nc_xs4(i)] = src[i];
    nc_lds_barrier();

    const uint32_t C     = n_inter / 32u;
    const bool     live  = row < k_in;
    const uint64_t rbase = uint64_t(static_cast<uint32_t>(eid)) * k_in + (live ? row : 0u);
    float          v     = 0.0f;
    if constexpr (kSp != kSpDense) {
        const uint32_t m0 = nc_chunk_active_ballot(s_x, C, 0u);
        const uint32_t m1 = C > 32u ? nc_chunk_active_ballot(s_x, C, 32u) : 0u;
        const uint32_t m2 = C > 64u ? nc_chunk_active_ballot(s_x, C, 64u) : 0u;
        const uint32_t m3 = C > 96u ? nc_chunk_active_ballot(s_x, C, 96u) : 0u;
        v                 = nc_mx_row_dot_sparse<kLPR, kSp>(w2 + rbase * C, s2 + rbase * C, s_x, C, g, live, m0, m1, m2, m3);
    } else {
        v = nc_mx_row_dot<kLPR>(w2 + rbase * C, s2 + rbase * C, s_x, C, g, live);
    }
    if (live && g == 0u) part[uint64_t(p) * k_in + row] = v;
}

// Reduce: thread per (t, j); k ascending, `acc = acc + w * part` (the pre-split stage-2 expression, IEEE-strict TU).
__global__ __launch_bounds__(kEwThreads) void k_nc_moe_reduce(const float* __restrict__ part,
                                                              const int32_t* __restrict__ ids,
                                                              const float* __restrict__ wts,
                                                              uint16_t* __restrict__ out, uint32_t T, uint32_t E,
                                                              uint32_t topk, uint32_t k_in) {
    const uint64_t i = uint64_t(blockIdx.x) * kEwThreads + threadIdx.x;
    if (i >= uint64_t(T) * k_in) return;
    const uint32_t t   = static_cast<uint32_t>(i / k_in);
    const uint32_t j   = static_cast<uint32_t>(i - uint64_t(t) * k_in);
    float          acc = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t p   = t * topk + k;
        const int32_t  eid = ids[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
        acc = acc + wts[p] * part[uint64_t(p) * k_in + j];
    }
    out[i] = nc_f2bf16(acc);
}

// Grouped-path bucketing (ONE 512-thread block, thread e owns expert e; E <= 512): count pairs per expert (integer LDS
// atomics), exclusive scans of counts and of 32-pair tile counts (wave scans + 16 wave totals), scatter pair ids into
// expert order, emit the (expert, m0) tile table and scal = {valid pairs, num_tiles}. Zero host sync. The order of
// pairs INSIDE one expert segment follows the atomics, which never changes a result: every WMMA output element is one
// (pair, column) dot product and the partials are reduced per token in ascending k.
constexpr uint32_t kBkThreads = 512u;
constexpr uint32_t kBkWaves   = kBkThreads / kWave;

__global__ __launch_bounds__(kBkThreads) void k_nc_moe_bucket(const int32_t* __restrict__ ids, uint32_t P, uint32_t E,
                                                              uint32_t* __restrict__ cnt, uint32_t* __restrict__ offs,
                                                              uint32_t* __restrict__ scal, uint2* __restrict__ tiles,
                                                              uint32_t* __restrict__ pair_pos,
                                                              uint32_t* __restrict__ sorted) {
    __shared__ uint32_t s_cnt[kBkThreads];
    __shared__ uint32_t s_off[kBkThreads];
    __shared__ uint32_t s_wt[2][kBkWaves];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;

    s_cnt[tid] = 0u;
    nc_lds_barrier();
    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t e = static_cast<uint32_t>(ids[p]);  // negative ids wrap to >= E
        pair_pos[p]      = e < E ? atomicAdd(&s_cnt[e], 1u) : kNoIdx;
    }
    nc_lds_barrier();

    const uint32_t c  = tid < E ? s_cnt[tid] : 0u;
    const uint32_t tc = (c + kNcMoeTileM - 1u) / kNcMoeTileM;
    const uint32_t ic = nc_wave_incl_scan(c);
    const uint32_t it = nc_wave_incl_scan(tc);
    if (lane == kWave - 1u) {
        s_wt[0][wid] = ic;
        s_wt[1][wid] = it;
    }
    nc_lds_barrier();
    uint32_t bc = 0u, bt = 0u, tot_c = 0u, tot_t = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < kBkWaves; ++w) {
        if (w < wid) {
            bc += s_wt[0][w];
            bt += s_wt[1][w];
        }
        tot_c += s_wt[0][w];
        tot_t += s_wt[1][w];
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_t = bt + it - tc;
    s_off[tid] = ex_c;
    if (tid < E) {
        cnt[tid]  = c;
        offs[tid] = ex_c;
    }
    for (uint32_t j = 0u; j < tc; ++j) tiles[ex_t + j] = make_uint2(tid, j * kNcMoeTileM);
    if (tid == 0u) {
        offs[E] = tot_c;
        scal[0] = tot_c;
        scal[1] = tot_t;
        scal[2] = 0u;
        scal[3] = 0u;
    }
    nc_lds_barrier();

    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t pos = pair_pos[p];  // written above by this same thread
        if (pos != kNoIdx) sorted[s_off[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

// =====================================================================================================================
// 4b. [NC-W5] Small-M (2 <= T <= 32) Expert-Deduplicated MXFP4 Decode MoE (0-bit-diff vs k_nc_moe_s1/s2/reduce).
//     1-block bucketing kernel compacts active experts into `u = 0..*d_u_count - 1` with contiguous slices of
//     `pair_list[off .. off + cnt)`. Dedup stage-1 / stage-2 kernels load each unique expert's MXFP4 weight chunk
//     (uint4 + UE8M0 scale) and unpack E2M1 ONCE per kNcMoeSmallDedupTileM (= 4) pairs in registers; cnt > 4 loops
//     in sub-passes of up to 4 pairs while the 8.7-13 KiB weight tile stays L1D-resident (32 KiB L1D/CU on gfx1201).
//     Windowed LDS staging (32 chunks = 1024 F32 x 4 rows = 18 KiB) keeps 3 WGs/CU and visits chunks in the exact
//     ascending order `c = g, g + kLPR, ...` of nc_mx_row_dot -> 100% 0-bit-diff. Fixed upper-bound grids with a
//     1-instruction device early exit (`u >= *d_u_count`) -> HipGraph-capturable.
// =====================================================================================================================
constexpr uint32_t kDedupWinC  = 32u;                         // multiple of all kLPR in {8, 16, 32}
constexpr uint32_t kDedupWinF4 = kDedupWinC * kMoeXsChunk;    // 32 * 9 = 288 float4 / row -> 4 rows = 18 KiB LDS

__global__ __launch_bounds__(kBkThreads) void k_nc_moe_small_dedup(const int32_t* __restrict__ ids, uint32_t P,
                                                                   uint32_t E, uint32_t* __restrict__ unique_eid,
                                                                   uint32_t* __restrict__ bucket_off,
                                                                   uint32_t* __restrict__ bucket_cnt,
                                                                   uint32_t* __restrict__ pair_list,
                                                                   uint32_t* __restrict__ d_u_count) {
    __shared__ uint32_t s_cnt[kBkThreads];
    __shared__ uint32_t s_off[kBkThreads];
    __shared__ uint32_t s_pos[kNcMoeSmallDedupMaxPairs];
    __shared__ uint32_t s_wt[2][kBkWaves];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;

    s_cnt[tid] = 0u;
    nc_lds_barrier();
    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t e = static_cast<uint32_t>(ids[p]);  // negative ids wrap to >= E
        s_pos[p]         = e < E ? atomicAdd(&s_cnt[e], 1u) : kNoIdx;
    }
    nc_lds_barrier();

    const uint32_t c      = tid < E ? s_cnt[tid] : 0u;
    const uint32_t active = c > 0u ? 1u : 0u;
    const uint32_t ic     = nc_wave_incl_scan(c);
    const uint32_t iu     = nc_wave_incl_scan(active);
    if (lane == kWave - 1u) {
        s_wt[0][wid] = ic;
        s_wt[1][wid] = iu;
    }
    nc_lds_barrier();

    uint32_t bc = 0u, bu = 0u, tot_u = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < kBkWaves; ++w) {
        if (w < wid) {
            bc += s_wt[0][w];
            bu += s_wt[1][w];
        }
        tot_u += s_wt[1][w];
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_u = bu + iu - active;
    s_off[tid]          = ex_c;
    if (active != 0u) {
        unique_eid[ex_u] = tid;
        bucket_off[ex_u] = ex_c;
        bucket_cnt[ex_u] = c;
    }
    if (tid == 0u) {
        d_u_count[0] = tot_u;
        d_u_count[1] = 0u;
        d_u_count[2] = 0u;
        d_u_count[3] = 0u;
    }
    nc_lds_barrier();

    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t pos = s_pos[p];
        if (pos != kNoIdx) pair_list[s_off[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

// Processes `kM` (1..4) pairs of expert `eid` against weight rows `wr / sr` in the exact chunk & FMA order of
// `nc_mx_row_dot<kLPR>` -> 0-bit-diff vs k_nc_moe_s1 / k_nc_moe_s2. All register-array indices are compile-time
// constants after full unrolling -> PRIV = 0.
template <uint32_t kLPR, uint32_t kM, bool kIsStage1, uint32_t kSp = kSpDense>
__device__ __forceinline__ void nc_dedup_run_tile(const void* __restrict__ act, const uint4* __restrict__ wr,
                                                  const uint8_t* __restrict__ sr,
                                                  const uint32_t* __restrict__ pair_list, float* __restrict__ out,
                                                  float4 (&s_x)[kNcMoeSmallDedupTileM][kDedupWinF4], uint32_t off,
                                                  uint32_t m0, uint32_t topk, uint32_t cols, uint32_t out_stride,
                                                  uint32_t row, uint32_t g, bool live, float clamp_scale) {
    const uint32_t tid = threadIdx.x;
    const uint32_t C   = cols / 32u;

    uint32_t pids[kM];
    uint32_t tids[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        pids[m] = pair_list[off + m0 + m];
        if constexpr (kIsStage1) {
            tids[m] = pids[m] / topk;
        } else {
            tids[m] = 0u;
        }
    }
    if constexpr (!kIsStage1) {
        (void)tids;
        (void)topk;
        (void)clamp_scale;
    }

    float acc[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) acc[m] = 0.0f;

    for (uint32_t c0 = 0u; c0 < C; c0 += kDedupWinC) {
        const uint32_t win_c  = (C - c0 < kDedupWinC) ? (C - c0) : kDedupWinC;
        const uint32_t win_f4 = win_c * 8u;  // <= 256 == kMoeThreads

        if constexpr (kIsStage1) {
            const uint16_t* x = static_cast<const uint16_t*>(act);
            if (tid < win_f4) {
                const uint32_t lds_i = nc_xs4(tid);
                const uint32_t e0    = c0 * 32u + tid * 4u;
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const uint32_t* xw = reinterpret_cast<const uint32_t*>(x + uint64_t(tids[m]) * cols + e0);
                    const uint32_t  a  = xw[0];
                    const uint32_t  b  = xw[1];
                    s_x[m][lds_i]      = make_float4(nc_bf16_lo(a), nc_bf16_hi(a), nc_bf16_lo(b), nc_bf16_hi(b));
                }
            }
        } else {
            const float* inter = static_cast<const float*>(act);
            if (tid < win_f4) {
                const uint32_t lds_i = nc_xs4(tid);
                const uint32_t i4    = c0 * 8u + tid;
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const float4* src = reinterpret_cast<const float4*>(inter + uint64_t(pids[m]) * cols);
                    s_x[m][lds_i]     = src[i4];
                }
            }
        }
        nc_lds_barrier();

        // Union active-chunk bitmask across all kM pairs in this window (win_c <= 32 == 1 wave32 ballot word).
        [[maybe_unused]] uint32_t win_mask = 0xFFFFFFFFu;
        if constexpr (!kIsStage1 && kSp != kSpDense) {
            const uint32_t cw_l = nc_lane();
            uint32_t       nz   = 0u;
            if (cw_l < win_c) {
                const uint32_t xo_l = kMoeXsChunk * cw_l;
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const uint4* u = reinterpret_cast<const uint4*>(&s_x[m][xo_l]);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint4 v = u[j];
                        nz |= v.x | v.y | v.z | v.w;
                    }
                }
            }
            win_mask = static_cast<uint32_t>(__ballot(nz != 0u ? 1 : 0));
        }

        if (live) {
            for (uint32_t cw = g; cw < win_c; cw += kLPR) {
                const uint32_t c  = c0 + cw;
                const uint8_t  sb = sr[c];
                if constexpr (!kIsStage1 && kSp != kSpDense) {
                    if (((win_mask >> cw) & 1u) == 0u && __builtin_expect(sb != 255u, 1)) {
#pragma unroll
                        for (uint32_t m = 0u; m < kM; ++m) acc[m] = acc[m] + 0.0f;
                        continue;
                    }
                }
                const uint4    u  = wr[c];
                const float    sc = nc_ue8m0(sb);
                const uint32_t xo = kMoeXsChunk * cw;

                float d[kM];
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) d[m] = 0.0f;

                if constexpr (!kIsStage1 && kSp == kSpGroup4) {
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        d[m] = nc_fma8_sparse4(u.x, s_x[m][xo + 0u], s_x[m][xo + 1u], d[m]);
                    }
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        d[m] = nc_fma8_sparse4(u.y, s_x[m][xo + 2u], s_x[m][xo + 3u], d[m]);
                    }
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        d[m] = nc_fma8_sparse4(u.z, s_x[m][xo + 4u], s_x[m][xo + 5u], d[m]);
                    }
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        d[m] = nc_fma8_sparse4(u.w, s_x[m][xo + 6u], s_x[m][xo + 7u], d[m]);
                    }
                } else {
                    float4 wa, wb;
                    nc_unpack8_e2m1(u.x, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 0u], s_x[m][xo + 1u], d[m]);

                    nc_unpack8_e2m1(u.y, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 2u], s_x[m][xo + 3u], d[m]);

                    nc_unpack8_e2m1(u.z, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 4u], s_x[m][xo + 5u], d[m]);

                    nc_unpack8_e2m1(u.w, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 6u], s_x[m][xo + 7u], d[m]);
                }

#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) acc[m] = fmaf(d[m], sc, acc[m]);
            }
        }
        if (c0 + kDedupWinC < C) nc_lds_barrier();
    }

#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
#pragma unroll
        for (uint32_t mask = kLPR >> 1; mask >= 1u; mask >>= 1u) acc[m] += nc_xor_f(acc[m], mask);
        if (live && g == 0u) {
            if constexpr (kIsStage1) {
                out[uint64_t(pids[m]) * out_stride + row] = nc_clamped_relu2(acc[m], clamp_scale);
            } else {
                out[uint64_t(pids[m]) * out_stride + row] = acc[m];
            }
        }
    }
}

template <uint32_t kLPR>
__global__ __launch_bounds__(kMoeThreads) void k_nc_moe_dedup_s1(
    const uint16_t* __restrict__ x, const uint4* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint32_t* __restrict__ unique_eid, const uint32_t* __restrict__ bucket_off,
    const uint32_t* __restrict__ bucket_cnt, const uint32_t* __restrict__ pair_list,
    const uint32_t* __restrict__ d_u_count, float* __restrict__ inter, uint32_t max_u, uint32_t topk, uint32_t k_in,
    uint32_t n_inter, uint32_t row_tiles, float clamp_scale) {
    constexpr uint32_t kRP = kWave / kLPR;
    __shared__ float4  s_x[kNcMoeSmallDedupTileM][kDedupWinF4];

    const uint32_t u = blockIdx.x / row_tiles;
    if (u >= max_u || u >= d_u_count[0]) return;  // 1-instruction early exit (also catches 2048-stall pad blocks)
    const uint32_t tile  = blockIdx.x - u * row_tiles;
    const uint32_t wid   = threadIdx.x >> 5;
    const uint32_t lane  = nc_lane();
    const uint32_t q     = lane / kLPR;
    const uint32_t g     = lane - q * kLPR;
    const uint32_t row   = tile * (kMoeWaves * kRP) + wid * kRP + q;
    const uint32_t C     = k_in / 32u;
    const bool     live  = row < n_inter;
    const uint32_t eid   = unique_eid[u];
    const uint32_t off   = bucket_off[u];
    const uint32_t cnt   = bucket_cnt[u];
    const uint64_t rbase = uint64_t(eid) * n_inter + (live ? row : 0u);
    const uint4*   wr    = w1 + rbase * C;
    const uint8_t* sr    = s1 + rbase * C;

    for (uint32_t m0 = 0u; m0 < cnt; m0 += kNcMoeSmallDedupTileM) {
        if (m0 > 0u) nc_lds_barrier();
        const uint32_t rem = cnt - m0;
        if (rem >= 4u) {
            nc_dedup_run_tile<kLPR, 4u, true>(x, wr, sr, pair_list, inter, s_x, off, m0, topk, k_in, n_inter, row, g,
                                              live, clamp_scale);
        } else if (rem == 3u) {
            nc_dedup_run_tile<kLPR, 3u, true>(x, wr, sr, pair_list, inter, s_x, off, m0, topk, k_in, n_inter, row, g,
                                              live, clamp_scale);
        } else if (rem == 2u) {
            nc_dedup_run_tile<kLPR, 2u, true>(x, wr, sr, pair_list, inter, s_x, off, m0, topk, k_in, n_inter, row, g,
                                              live, clamp_scale);
        } else {
            nc_dedup_run_tile<kLPR, 1u, true>(x, wr, sr, pair_list, inter, s_x, off, m0, topk, k_in, n_inter, row, g,
                                              live, clamp_scale);
        }
    }
}

template <uint32_t kLPR, uint32_t kSp>
__global__ __launch_bounds__(kMoeThreads) void k_nc_moe_dedup_s2(
    const float* __restrict__ inter, const uint4* __restrict__ w2, const uint8_t* __restrict__ s2,
    const uint32_t* __restrict__ unique_eid, const uint32_t* __restrict__ bucket_off,
    const uint32_t* __restrict__ bucket_cnt, const uint32_t* __restrict__ pair_list,
    const uint32_t* __restrict__ d_u_count, float* __restrict__ part, uint32_t max_u, uint32_t k_in, uint32_t n_inter,
    uint32_t row_tiles) {
    constexpr uint32_t kRP = kWave / kLPR;
    __shared__ float4  s_x[kNcMoeSmallDedupTileM][kDedupWinF4];

    const uint32_t u = blockIdx.x / row_tiles;
    if (u >= max_u || u >= d_u_count[0]) return;  // 1-instruction early exit (also catches 2048-stall pad blocks)
    const uint32_t tile  = blockIdx.x - u * row_tiles;
    const uint32_t wid   = threadIdx.x >> 5;
    const uint32_t lane  = nc_lane();
    const uint32_t q     = lane / kLPR;
    const uint32_t g     = lane - q * kLPR;
    const uint32_t row   = tile * (kMoeWaves * kRP) + wid * kRP + q;
    const uint32_t C     = n_inter / 32u;
    const bool     live  = row < k_in;
    const uint32_t eid   = unique_eid[u];
    const uint32_t off   = bucket_off[u];
    const uint32_t cnt   = bucket_cnt[u];
    const uint64_t rbase = uint64_t(eid) * k_in + (live ? row : 0u);
    const uint4*   wr    = w2 + rbase * C;
    const uint8_t* sr    = s2 + rbase * C;

    for (uint32_t m0 = 0u; m0 < cnt; m0 += kNcMoeSmallDedupTileM) {
        if (m0 > 0u) nc_lds_barrier();
        const uint32_t rem = cnt - m0;
        if (rem >= 4u) {
            nc_dedup_run_tile<kLPR, 4u, false, kSp>(inter, wr, sr, pair_list, part, s_x, off, m0, 0u, n_inter,
                                                          k_in, row, g, live, 0.0f);
        } else if (rem == 3u) {
            nc_dedup_run_tile<kLPR, 3u, false, kSp>(inter, wr, sr, pair_list, part, s_x, off, m0, 0u, n_inter,
                                                          k_in, row, g, live, 0.0f);
        } else if (rem == 2u) {
            nc_dedup_run_tile<kLPR, 2u, false, kSp>(inter, wr, sr, pair_list, part, s_x, off, m0, 0u, n_inter,
                                                          k_in, row, g, live, 0.0f);
        } else {
            nc_dedup_run_tile<kLPR, 1u, false, kSp>(inter, wr, sr, pair_list, part, s_x, off, m0, 0u, n_inter,
                                                          k_in, row, g, live, 0.0f);
        }
    }
}

// Lanes per MXFP4 row: the largest of {32, 16, 8} dividing the chunk count (else 8: short test rows).
uint32_t nc_moe_lpr(uint32_t chunks) {
    for (uint32_t l : {32u, 16u, 8u}) {
        if (chunks % l == 0u) return l;
    }
    return 8u;
}

// =====================================================================================================================
// 5. Paged DSA KV + indexer-K write: one block per token.
// =====================================================================================================================
constexpr uint32_t kKvThreads = 64u;

__device__ __forceinline__ void nc_copy_row(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, uint32_t n,
                                            uint32_t vec) {
    if (vec != 0u) {
        uint4*       d = reinterpret_cast<uint4*>(dst);
        const uint4* s = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < n / 8u; i += kKvThreads) d[i] = s[i];
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += kKvThreads) dst[i] = src[i];
    }
}

__global__ __launch_bounds__(kKvThreads) void k_nc_kv_write(const uint16_t* __restrict__ k,
                                                            const uint16_t* __restrict__ v,
                                                            const uint16_t* __restrict__ ik,
                                                            uint16_t* __restrict__ k_slab,
                                                            uint16_t* __restrict__ v_slab,
                                                            uint16_t* __restrict__ ik_slab,
                                                            const int32_t* __restrict__ page_table,
                                                            const int32_t* __restrict__ tok_slot,
                                                            const int32_t* __restrict__ tok_pos, uint32_t maxp,
                                                            uint32_t ptok, uint32_t kvd, uint32_t idd,
                                                            uint32_t num_pages, uint32_t num_slots, uint32_t vec) {
    const uint32_t t  = blockIdx.x;
    const int32_t  sl = tok_slot[t];
    const int32_t  ps = tok_pos[t];
    if (sl < 0 || static_cast<uint32_t>(sl) >= num_slots || ps < 0) return;
    const uint32_t pos = static_cast<uint32_t>(ps);
    const uint32_t lp  = pos / ptok;
    if (lp >= maxp) return;
    const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(sl)) * maxp + lp];
    if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) return;
    const uint64_t row = uint64_t(static_cast<uint32_t>(pg)) * ptok + (pos - lp * ptok);
    nc_copy_row(k_slab + row * kvd, k + uint64_t(t) * kvd, kvd, vec);
    nc_copy_row(v_slab + row * kvd, v + uint64_t(t) * kvd, kvd, vec);
    nc_copy_row(ik_slab + row * idd, ik + uint64_t(t) * idd, idd, vec);
}

// FP8 E4M3FN KV write: block = 3 waves per token (wave 0: K row, wave 1: V row, wave 2: indexer-K row). Per row:
// scale = amax / 448 (0 for an all-zero row), q = e4m3(clamp(x * 448 / amax)) (RNE), stored with its F32 scale.
constexpr uint32_t kKv8Threads = 96u;

__device__ __forceinline__ void nc_quant_row_fp8(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                 float* __restrict__ scale, uint32_t n) {
    const uint32_t lane = nc_lane();
    const uint4*   s4   = reinterpret_cast<const uint4*>(src);
    float          amax = 0.0f;
    for (uint32_t i = lane; i < n / 8u; i += kWave) {
        float f[8];
        nc_load_bf16<8u>(src + 8u * i, f);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) amax = fmaxf(amax, fabsf(f[e]));
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) amax = fmaxf(amax, nc_xor_f(amax, m));
    const bool  ok  = amax > 0.0f && amax <= 3.4028234663852886e38f;
    const float inv = ok ? 448.0f / amax : 0.0f;
    for (uint32_t i = lane; i < n / 8u; i += kWave) {
        const uint4 u = s4[i];
        uint2       o;
        o.x = nc_pack_fp8x4(nc_bf16_lo(u.x) * inv, nc_bf16_hi(u.x) * inv, nc_bf16_lo(u.y) * inv, nc_bf16_hi(u.y) * inv);
        o.y = nc_pack_fp8x4(nc_bf16_lo(u.z) * inv, nc_bf16_hi(u.z) * inv, nc_bf16_lo(u.w) * inv, nc_bf16_hi(u.w) * inv);
        *reinterpret_cast<uint2*>(dst + 8u * i) = o;
    }
    if (lane == 0u) *scale = ok ? amax / 448.0f : 0.0f;
}

__global__ __launch_bounds__(kKv8Threads) void k_nc_kv_write_fp8(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ ik,
    uint8_t* __restrict__ k_slab, uint8_t* __restrict__ v_slab, uint8_t* __restrict__ ik_slab, float* __restrict__ ks,
    float* __restrict__ vs, float* __restrict__ iks, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, uint32_t maxp, uint32_t ptok,
    uint32_t kvd, uint32_t idd, uint32_t num_pages, uint32_t num_slots) {
    const uint32_t t  = blockIdx.x;
    const int32_t  sl = tok_slot[t];
    const int32_t  ps = tok_pos[t];
    if (sl < 0 || static_cast<uint32_t>(sl) >= num_slots || ps < 0) return;
    const uint32_t pos = static_cast<uint32_t>(ps);
    const uint32_t lp  = pos / ptok;
    if (lp >= maxp) return;
    const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(sl)) * maxp + lp];
    if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) return;
    const uint64_t row = uint64_t(static_cast<uint32_t>(pg)) * ptok + (pos - lp * ptok);
    const uint32_t wid = threadIdx.x >> 5;  // wave-uniform, no barrier in this kernel
    if (wid == 0u) {
        nc_quant_row_fp8(k + uint64_t(t) * kvd, k_slab + row * kvd, ks + row, kvd);
    } else if (wid == 1u) {
        nc_quant_row_fp8(v + uint64_t(t) * kvd, v_slab + row * kvd, vs + row, kvd);
    } else {
        nc_quant_row_fp8(ik + uint64_t(t) * idd, ik_slab + row * idd, iks + row, idd);
    }
}

// =====================================================================================================================
// 6. Lightning indexer. Pass A: scores -> scratch (thread per position). Pass B: radix top-k select per token.
// =====================================================================================================================
constexpr uint32_t kIdxThreads = 256u;

// L = min(tok_pos + 1, stride) for a live token, 0 for padding.
__device__ __forceinline__ uint32_t nc_idx_len(int32_t ps, int32_t sl, uint32_t num_slots, uint32_t stride) {
    if (ps < 0 || sl < 0 || static_cast<uint32_t>(sl) >= num_slots) return 0u;
    const uint32_t l = static_cast<uint32_t>(ps) + 1u;
    return l < stride ? l : stride;
}

template <bool kFp8>
__global__ __launch_bounds__(kIdxThreads) void k_nc_idx_scores(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ wq, const void* __restrict__ ik_slab,
    const float* __restrict__ ik_scale, const int32_t* __restrict__ page_table, const int32_t* __restrict__ tok_slot,
    const int32_t* __restrict__ tok_pos, float* __restrict__ scratch, uint32_t stride, uint32_t maxp, uint32_t ptok,
    uint32_t H, uint32_t D, uint32_t topk, float ws, uint32_t num_pages, uint32_t num_slots) {
    __shared__ float4 s_q[kNcIdxMaxHeads * kNcIdxMaxHeadDim / 4u];  // 8 KiB
    __shared__ float  s_w[kNcIdxMaxHeads];

    const uint32_t t  = blockIdx.x;
    const int32_t  sl = tok_slot[t];
    const uint32_t L  = nc_idx_len(tok_pos[t], sl, num_slots, stride);
    if (L <= topk) return;  // pass B writes the trivial list
    const uint32_t j0 = blockIdx.y * kIdxThreads;
    if (j0 >= L) return;  // block-uniform, before the barrier

    float*          sqf = reinterpret_cast<float*>(s_q);
    const uint16_t* qt  = q + uint64_t(t) * H * D;
    for (uint32_t i = threadIdx.x; i < H * D; i += kIdxThreads) sqf[i] = nc_bf16(qt[i]);
    if (threadIdx.x < H) s_w[threadIdx.x] = nc_bf16(wq[uint64_t(t) * H + threadIdx.x]) * ws;
    nc_lds_barrier();

    const uint32_t j = j0 + threadIdx.x;
    if (j >= L) return;  // no barrier below

    float          score = -__builtin_inff();
    const uint32_t lp    = j / ptok;
    if (lp < maxp) {
        const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(sl)) * maxp + lp];
        if (pg >= 0 && static_cast<uint32_t>(pg) < num_pages) {
            const uint64_t krow = uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok);
            float acc[kNcIdxMaxHeads];
#pragma unroll
            for (uint32_t h = 0u; h < kNcIdxMaxHeads; ++h) acc[h] = 0.0f;
            for (uint32_t c = 0u; c < D / 8u; ++c) {
                float kf[8];
                nc_load_kv<8u, kFp8>(ik_slab, ik_scale, krow, D, 8u * c, kf);
#pragma unroll
                for (uint32_t h = 0u; h < kNcIdxMaxHeads; ++h) {
                    if (h < H) {
                        const uint32_t qo = (h * D + 8u * c) / 4u;
                        const float4   qa = s_q[qo];
                        const float4   qb = s_q[qo + 1u];
                        float          s  = acc[h];
                        s                 = fmaf(qa.x, kf[0], s);
                        s                 = fmaf(qa.y, kf[1], s);
                        s                 = fmaf(qa.z, kf[2], s);
                        s                 = fmaf(qa.w, kf[3], s);
                        s                 = fmaf(qb.x, kf[4], s);
                        s                 = fmaf(qb.y, kf[5], s);
                        s                 = fmaf(qb.z, kf[6], s);
                        s                 = fmaf(qb.w, kf[7], s);
                        acc[h]            = s;
                    }
                }
            }
            score = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < kNcIdxMaxHeads; ++h) {
                if (h < H) score = score + s_w[h] * fmaxf(0.0f, acc[h]);
            }
        }
    }
    scratch[uint64_t(t) * stride + j] = score;
}

// Order-preserving key: larger score -> larger key. NaN -> 0 (below -inf), -0 -> +0.
__device__ __forceinline__ uint32_t nc_okey(float f) {
    if (f != f) return 0u;
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if (f == 0.0f) u = 0u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

constexpr uint32_t kSelThreads = 512u;
constexpr uint32_t kSelWaves   = kSelThreads / kWave;  // 16

__global__ __launch_bounds__(kSelThreads) void k_nc_idx_select(const float* __restrict__ scratch,
                                                               const int32_t* __restrict__ tok_slot,
                                                               const int32_t* __restrict__ tok_pos,
                                                               int32_t* __restrict__ out, uint32_t stride,
                                                               uint32_t topk, uint32_t num_slots) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_sel[2];  // {digit, remaining}
    __shared__ uint32_t s_wsum[2][kSelWaves];

    const uint32_t t    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;
    int32_t*       o    = out + uint64_t(t) * topk;
    const uint32_t L    = nc_idx_len(tok_pos[t], tok_slot[t], num_slots, stride);

    if (L <= topk) {  // block-uniform
        for (uint32_t i = tid; i < topk; i += kSelThreads) o[i] = i < L ? static_cast<int32_t>(i) : -1;
        return;
    }

    const float* sc = scratch + uint64_t(t) * stride;

    // ---- 4 x 8-bit MSB-first radix select of the topk-th largest key (deterministic integer LDS histograms) ----
    uint32_t prefix = 0u, mask = 0u, rem = topk;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (tid < 256u) s_hist[tid] = 0u;
        nc_lds_barrier();
        for (uint32_t j = tid; j < L; j += kSelThreads) {
            const uint32_t key = nc_okey(sc[j]);
            if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        nc_lds_barrier();
        if (wid == 0u) {
            // lane l owns digits 255 - 8l - i (i = 0..7), i.e. lanes scan from the highest digit down.
            uint32_t c[8];
            uint32_t tot = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                c[i] = s_hist[255u - (lane * 8u + i)];
                tot += c[i];
            }
            const uint32_t incl = nc_wave_incl_scan(tot);
            const uint32_t excl = incl - tot;
            if (excl < rem && rem <= incl) {  // exactly one lane
                uint32_t cum   = excl;
                bool     found = false;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (!found) {
                        if (cum + c[i] >= rem) {
                            s_sel[0] = 255u - (lane * 8u + i);
                            s_sel[1] = rem - cum;
                            found    = true;
                        } else {
                            cum += c[i];
                        }
                    }
                }
            }
        }
        nc_lds_barrier();
        prefix |= s_sel[0] << shift;
        mask |= 255u << shift;
        rem = s_sel[1];
    }
    const uint32_t thr    = prefix;  // exact key of the topk-th largest score
    const uint32_t rem_eq = rem;     // how many threshold-equal keys to take (lowest positions first)

    // ---- Stable compaction in ascending position order: out index = #gt before j + min(#eq before j, rem_eq) ----
    uint32_t G = 0u, Q = 0u, tile = 0u;
    for (uint32_t base = 0u; base < L; base += kSelThreads, ++tile) {
        const uint32_t j      = base + tid;
        const bool     in     = j < L;
        const uint32_t key    = in ? nc_okey(sc[j]) : 0u;
        const uint32_t gt     = (in && key > thr) ? 1u : 0u;
        const uint32_t eq     = (in && key == thr) ? 1u : 0u;
        const uint32_t packed = gt | (eq << 16);  // per-tile counts <= 512: no carry between the 16-bit fields
        const uint32_t incl   = nc_wave_incl_scan(packed);
        uint32_t*      wsum   = s_wsum[tile & 1u];  // double-buffered: one barrier per tile
        if (lane == kWave - 1u) wsum[wid] = incl;
        nc_lds_barrier();
        uint32_t before = 0u, total = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kSelWaves; ++w) {
            const uint32_t v = wsum[w];
            if (w < wid) before += v;
            total += v;
        }
        const uint32_t excl     = before + incl - packed;
        const uint32_t g_before = G + (excl & 0xFFFFu);
        const uint32_t e_before = Q + (excl >> 16);
        if (gt != 0u) {
            o[g_before + (e_before < rem_eq ? e_before : rem_eq)] = static_cast<int32_t>(j);
        } else if (eq != 0u && e_before < rem_eq) {
            o[g_before + e_before] = static_cast<int32_t>(j);
        }
        G += total & 0xFFFFu;
        Q += total >> 16;
        if (G + (Q < rem_eq ? Q : rem_eq) >= topk) break;  // uniform: all topk slots written
    }
}

// =====================================================================================================================
// 6b. 1-Pass Sampled Block-Cutoff DSA Top-K Select (`k_nc_idx_select_sampled`, 0-bit-diff vs `k_nc_idx_select`).
//     Ported from `block-cutoff.patch` for gfx1201 wave32 (256 threads = 8 waves, <= 31.1 KiB LDS -> 2 WGs/CU):
//       * L <= topk: trivial dense pass-through `0..L-1`, then `-1`.
//       * topk < L <= kSampledCap (3840): direct 1-pass load into LDS (no sampling, no atomics), exact LDS radix select.
//       * L > kSampledCap (and topk <= kSampledCap): sample S = min(L / 8, 7680) scores uniformly across [0, L) into
//         `pool[0..S-1]`, pick a cutoff guess `4.25 sigma` above `E[winners in sample]`, then scan all L scores ONCE
//         (`kSampledLoads = 8` coalesced loads in flight/lane) with wave-ballot LDS compaction of `key >= guess` into
//         `VALUES = pool[0..3839]` / `IDS = pool[3840..7679]`.
//       * If `topk <= count <= kSampledCap` (mathematically guarantees every true top-k element is in `VALUES`), run
//         exact 4-pass MSB-first radix select in LDS (`thr`, `rem_eq`, `eq_total`), pack a 2-bit class tag into bits
//         30..31 of `IDS[i]` (freeing `pool[0..3839]` for a 122,880-position windowed bitmap), trim ties if
//         `eq_total > rem_eq`, and emit all `topk` winning positions in STRICTLY ASCENDING position order.
//       * Otherwise (adversarial sample, massive ties, or `topk > kSampledCap`), fall back cleanly to the exact 4-pass
//         radix select + stable compaction over `sc[0..L-1]`.
//     LDS budget: pool[7680] (30,720 B) + s_hist[256] (1,024 B) + s_waves[8] (32 B) + s_sel[4] (16 B) = 31,792 B.
//     Zero spills (PRIV=0, VSP=0, SSP=0): all local arrays compile-time indexed after full unroll; LDS-only barriers.
// =====================================================================================================================
constexpr uint32_t kSampledThreads = 256u;
constexpr uint32_t kSampledWaves   = kSampledThreads / kWave;  // 8
constexpr uint32_t kSampledLoads   = 8u;
constexpr uint32_t kSampledCap     = 3840u;                    // > topk=2048 + 4.25*sigma margin up to L=128K+
constexpr uint32_t kSampledPool    = kSampledCap * 2u;         // 7680 uint32 = 30,720 B
constexpr uint32_t kSampledIdMask  = 0x3FFFFFFFu;
constexpr uint32_t kSampledTagEq   = 1u << 30;
constexpr uint32_t kSampledTagGt   = 2u << 30;

// Exclusive prefix sum across 256 threads (8 waves). Writes `out_total` uniformly on every thread.
// Caller must execute `nc_lds_barrier()` before writing `s_waves` again.
__device__ __forceinline__ uint32_t nc_block_excl_scan(uint32_t v, uint32_t (&s_waves)[kSampledWaves],
                                                       uint32_t& out_total) {
    const uint32_t lane = nc_lane();
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t incl = nc_wave_incl_scan(v);
    if (lane == kWave - 1u) s_waves[wid] = incl;
    nc_lds_barrier();
    uint32_t before = 0u, tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < kSampledWaves; ++w) {
        const uint32_t sw = s_waves[w];
        if (w < wid) before += sw;
        tot += sw;
    }
    out_total = tot;
    return before + incl - v;
}

// Descending 4 x 8-bit MSB-first radix select of the `rank_from_top`-th largest uint32 key in LDS `pool_vals[0..count)`.
// Returns uniform `(out_thr, out_rem_eq, out_eq_total)` with `1 <= out_rem_eq <= out_eq_total`.
__device__ __forceinline__ void nc_select_rank_lds(const uint32_t* pool_vals, uint32_t count, uint32_t rank_from_top,
                                                   uint32_t (&s_hist)[256], uint32_t (&s_waves)[kSampledWaves],
                                                   uint32_t (&s_sel)[4], uint32_t& out_thr, uint32_t& out_rem_eq,
                                                   uint32_t& out_eq_total) {
    const uint32_t tid      = threadIdx.x;
    uint32_t       prefix   = 0u;
    uint32_t       mask     = 0u;
    uint32_t       rem      = rank_from_top;
    uint32_t       eq_total = 0u;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        s_hist[tid]          = 0u;
        nc_lds_barrier();
        for (uint32_t i = tid; i < count; i += kSampledThreads) {
            const uint32_t key = pool_vals[i];
            if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        nc_lds_barrier();
        // 1 digit per thread, descending from 255 down to 0 (no local register array).
        const uint32_t digit = 255u - tid;
        const uint32_t here  = s_hist[digit];
        uint32_t       dummy = 0u;
        const uint32_t excl  = nc_block_excl_scan(here, s_waves, dummy);
        if (excl < rem && rem <= excl + here) {
            s_sel[0] = digit;
            s_sel[1] = rem - excl;
            s_sel[2] = here;
        }
        nc_lds_barrier();
        prefix |= s_sel[0] << shift;
        mask |= 255u << shift;
        rem      = s_sel[1];
        eq_total = s_sel[2];
    }
    out_thr      = prefix;
    out_rem_eq   = rem;
    out_eq_total = eq_total;
}

__global__ __launch_bounds__(kSampledThreads) void k_nc_idx_select_sampled(
    const float* __restrict__ scratch, const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos,
    int32_t* __restrict__ out, uint32_t num_tokens, uint32_t stride, uint32_t topk, uint32_t num_slots) {
    __shared__ uint32_t pool[kSampledPool];        // 30,720 B
    __shared__ uint32_t s_hist[256];               //  1,024 B
    __shared__ uint32_t s_waves[kSampledWaves];    //     32 B
    __shared__ uint32_t s_sel[4];                  //     16 B (digit, rem, eq_total, tail)

    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;
    int32_t*       o    = out + uint64_t(t) * topk;
    const uint32_t L    = nc_idx_len(tok_pos[t], tok_slot[t], num_slots, stride);

    if (L <= topk) {  // block-uniform
        for (uint32_t i = tid; i < topk; i += kSampledThreads) o[i] = i < L ? static_cast<int32_t>(i) : -1;
        return;
    }

    const float* sc    = scratch + uint64_t(t) * stride;
    uint32_t     count = 0u;
    bool         found = false;

    if (topk <= kSampledCap) {
        if (L <= kSampledCap) {
            // Entire row fits in LDS: single coalesced read, zero sampling, zero atomics.
            for (uint32_t j = tid; j < L; j += kSampledThreads) {
                pool[j]               = nc_okey(sc[j]);
                pool[kSampledCap + j] = j;
            }
            nc_lds_barrier();
            count = L;
            found = true;
        } else {
            // Phase 0: sample S = min(L / 8, 7680) positions uniformly across [0, L) via Q16 fixed-point stride.
            const uint32_t l_div8   = L >> 3;
            const uint32_t samples  = l_div8 < kSampledPool ? l_div8 : kSampledPool;
            const uint32_t step_q16 = static_cast<uint32_t>((uint64_t(L) << 16) / samples);
            for (uint32_t base = 0u; base < samples; base += kSampledThreads * kSampledLoads) {
                float raw[kSampledLoads];
#pragma unroll
                for (uint32_t j = 0u; j < kSampledLoads; ++j) {
                    const uint32_t s   = base + j * kSampledThreads + tid;
                    const uint32_t cs  = s < samples ? s : (samples - 1u);
                    uint32_t       pos = static_cast<uint32_t>((uint64_t(cs) * step_q16) >> 16);
                    if (pos >= L) pos = L - 1u;
                    raw[j] = sc[pos];
                }
#pragma unroll
                for (uint32_t j = 0u; j < kSampledLoads; ++j) {
                    const uint32_t s = base + j * kSampledThreads + tid;
                    if (s < samples) pool[s] = nc_okey(raw[j]);
                }
            }

            // Aim 4.25 standard deviations above expected sample winners -> <1e-5 undershoot AND fits kSampledCap=3840.
            const float expected = static_cast<float>(topk) * static_cast<float>(samples) / static_cast<float>(L);
            const float p_win    = static_cast<float>(topk) / static_cast<float>(L);
            const float sigma    = sqrtf(expected * fmaxf(0.0f, 1.0f - p_win));
            uint32_t    want_k   = static_cast<uint32_t>(expected + 4.25f * sigma + 2.0f);
            if (want_k < 1u) want_k = 1u;
            if (want_k > samples) want_k = samples;

            uint32_t guess = 0u, dummy_rem = 0u, dummy_eq = 0u;
            nc_select_rank_lds(pool, samples, want_k, s_hist, s_waves, s_sel, guess, dummy_rem, dummy_eq);
            if (tid == 0u) s_sel[3] = 0u;
            nc_lds_barrier();

            // Phase 1: 1-pass coalesced scan over [0, L) with wave-ballot compaction of all `key >= guess`.
            for (uint32_t base = 0u; base < L; base += kSampledThreads * kSampledLoads) {
                float raw[kSampledLoads];
#pragma unroll
                for (uint32_t j = 0u; j < kSampledLoads; ++j) {
                    const uint32_t idx = base + j * kSampledThreads + tid;
                    raw[j]             = sc[idx < L ? idx : (L - 1u)];
                }
#pragma unroll
                for (uint32_t j = 0u; j < kSampledLoads; ++j) {
                    const uint32_t idx    = base + j * kSampledThreads + tid;
                    const uint32_t vk     = nc_okey(raw[j]);
                    const bool     member = (idx < L) && (vk >= guess);
                    const uint32_t mask   = static_cast<uint32_t>(__ballot(member ? 1 : 0));
                    const uint32_t cnt    = static_cast<uint32_t>(__popc(mask));
                    if (cnt != 0u) {
                        uint32_t start = 0u;
                        if (lane == 0u) start = atomicAdd(&s_sel[3], cnt);
                        start = nc_bperm(0u, start) + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                        if (member && start < kSampledCap) {
                            pool[start]               = vk;
                            pool[kSampledCap + start] = idx;
                        }
                    }
                }
            }
            nc_lds_barrier();
            count = s_sel[3];
            found = (count >= topk) && (count <= kSampledCap);
        }

        if (found) {
            // Phase 2: exact top-k threshold among the `count` collected candidates in LDS.
            uint32_t thr = 0u, rem_eq = 0u, eq_total = 0u;
            nc_select_rank_lds(pool, count, topk, s_hist, s_waves, s_sel, thr, rem_eq, eq_total);

            // Phase 3: pack 2-bit class tag into bits 30..31 of IDS (`id < 2^24`), freeing `pool[0..kSampledCap)` for BITS.
            for (uint32_t i = tid; i < count; i += kSampledThreads) {
                const uint32_t v   = pool[i];
                const uint32_t tag = (v > thr) ? kSampledTagGt : ((v == thr) ? kSampledTagEq : 0u);
                pool[kSampledCap + i] |= tag;
            }
            nc_lds_barrier();

            // Phase 4: windowed bitmap (122,880 positions/window; single window for all L <= 122,880) emits exact
            // ascending position order, matching `k_nc_idx_select` 0-bit-diff.
            constexpr uint32_t kBitWords     = kSampledCap;       // 3840 words
            constexpr uint32_t kBitSpan      = kBitWords * 32u;   // 122,880 positions
            const bool         need_tie_trim = (eq_total > rem_eq);
            uint32_t           out_written   = 0u;
            uint32_t           eq_left       = rem_eq;

            for (uint32_t w0 = 0u; w0 < L && out_written < topk; w0 += kBitSpan) {
                const uint32_t win_len   = (L - w0 < kBitSpan) ? (L - w0) : kBitSpan;
                const uint32_t win_words = (win_len + 31u) >> 5;
                for (uint32_t w = tid; w < win_words; w += kSampledThreads) pool[w] = 0u;
                nc_lds_barrier();

                const uint32_t wa = (win_words * tid) >> 8;
                const uint32_t wb = (win_words * (tid + 1u)) >> 8;

                if (!need_tie_trim) {
                    for (uint32_t i = tid; i < count; i += kSampledThreads) {
                        const uint32_t tagged = pool[kSampledCap + i];
                        if ((tagged >> 30) != 0u) {
                            const uint32_t id = tagged & kSampledIdMask;
                            if (id >= w0 && id < w0 + win_len) {
                                const uint32_t rel = id - w0;
                                atomicOr(&pool[rel >> 5], 1u << (rel & 31u));
                            }
                        }
                    }
                    nc_lds_barrier();
                } else {
                    if (eq_left > 0u) {
                        for (uint32_t i = tid; i < count; i += kSampledThreads) {
                            const uint32_t tagged = pool[kSampledCap + i];
                            if ((tagged & (3u << 30)) == kSampledTagEq) {
                                const uint32_t id = tagged & kSampledIdMask;
                                if (id >= w0 && id < w0 + win_len) {
                                    const uint32_t rel = id - w0;
                                    atomicOr(&pool[rel >> 5], 1u << (rel & 31u));
                                }
                            }
                        }
                        nc_lds_barrier();

                        uint32_t here_eq = 0u;
                        for (uint32_t w = wa; w < wb; ++w) here_eq += static_cast<uint32_t>(__popc(pool[w]));
                        uint32_t       win_eq_total = 0u;
                        const uint32_t eq_before    = nc_block_excl_scan(here_eq, s_waves, win_eq_total);
                        nc_lds_barrier();

                        uint32_t cur_eq = eq_before;
                        for (uint32_t w = wa; w < wb; ++w) {
                            uint32_t bits = pool[w];
                            if (bits != 0u) {
                                const uint32_t c = static_cast<uint32_t>(__popc(bits));
                                if (cur_eq >= eq_left) {
                                    pool[w] = 0u;
                                } else if (cur_eq + c > eq_left) {
                                    uint32_t keep = eq_left - cur_eq;
                                    uint32_t kept = 0u;
                                    while (keep > 0u) {
                                        const uint32_t lsb = bits & (~bits + 1u);
                                        kept |= lsb;
                                        bits ^= lsb;
                                        --keep;
                                    }
                                    pool[w] = kept;
                                }
                                cur_eq += c;
                            }
                        }
                        eq_left = (eq_left > win_eq_total) ? (eq_left - win_eq_total) : 0u;
                        nc_lds_barrier();
                    }

                    for (uint32_t i = tid; i < count; i += kSampledThreads) {
                        const uint32_t tagged = pool[kSampledCap + i];
                        if ((tagged & (3u << 30)) == kSampledTagGt) {
                            const uint32_t id = tagged & kSampledIdMask;
                            if (id >= w0 && id < w0 + win_len) {
                                const uint32_t rel = id - w0;
                                atomicOr(&pool[rel >> 5], 1u << (rel & 31u));
                            }
                        }
                    }
                    nc_lds_barrier();
                }

                uint32_t here = 0u;
                for (uint32_t w = wa; w < wb; ++w) here += static_cast<uint32_t>(__popc(pool[w]));
                uint32_t win_total = 0u;
                uint32_t at        = out_written + nc_block_excl_scan(here, s_waves, win_total);
                nc_lds_barrier();

                for (uint32_t w = wa; w < wb; ++w) {
                    uint32_t bits = pool[w];
                    while (bits != 0u && at < topk) {
                        const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                        o[at++]          = static_cast<int32_t>(w0 + (w << 5) + b);
                        bits &= bits - 1u;
                    }
                }
                out_written += win_total;
                if (w0 + kBitSpan < L && out_written < topk) nc_lds_barrier();
            }
            return;
        }
    }

    // ---- Exact fallback path (adversarial sample, >kSampledCap ties, or topk > kSampledCap): identical to k_nc_idx_select ----
    uint32_t prefix = 0u, mask = 0u, rem = topk;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        s_hist[tid]          = 0u;
        nc_lds_barrier();
        for (uint32_t j = tid; j < L; j += kSampledThreads) {
            const uint32_t key = nc_okey(sc[j]);
            if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        nc_lds_barrier();
        const uint32_t digit = 255u - tid;
        const uint32_t here  = s_hist[digit];
        uint32_t       dummy = 0u;
        const uint32_t excl  = nc_block_excl_scan(here, s_waves, dummy);
        if (excl < rem && rem <= excl + here) {
            s_sel[0] = digit;
            s_sel[1] = rem - excl;
        }
        nc_lds_barrier();
        prefix |= s_sel[0] << shift;
        mask |= 255u << shift;
        rem = s_sel[1];
    }
    const uint32_t thr    = prefix;
    const uint32_t rem_eq = rem;

    uint32_t G = 0u, Q = 0u, tile = 0u;
    for (uint32_t base = 0u; base < L; base += kSampledThreads, ++tile) {
        const uint32_t j      = base + tid;
        const bool     in     = j < L;
        const uint32_t key    = in ? nc_okey(sc[j]) : 0u;
        const uint32_t gt     = (in && key > thr) ? 1u : 0u;
        const uint32_t eq     = (in && key == thr) ? 1u : 0u;
        const uint32_t packed = gt | (eq << 16);  // per-tile counts <= 256: no carry between 16-bit fields
        const uint32_t incl   = nc_wave_incl_scan(packed);
        uint32_t*      wsum   = &pool[(tile & 1u) * kSampledWaves];  // double-buffered in pool[0..15]
        if (lane == kWave - 1u) wsum[wid] = incl;
        nc_lds_barrier();
        uint32_t before = 0u, total = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kSampledWaves; ++w) {
            const uint32_t v = wsum[w];
            if (w < wid) before += v;
            total += v;
        }
        const uint32_t excl     = before + incl - packed;
        const uint32_t g_before = G + (excl & 0xFFFFu);
        const uint32_t e_before = Q + (excl >> 16);
        if (gt != 0u) {
            o[g_before + (e_before < rem_eq ? e_before : rem_eq)] = static_cast<int32_t>(j);
        } else if (eq != 0u && e_before < rem_eq) {
            o[g_before + e_before] = static_cast<int32_t>(j);
        }
        G += total & 0xFFFFu;
        Q += total >> 16;
        if (G + (Q < rem_eq ? Q : rem_eq) >= topk) break;  // uniform: all topk slots written
    }
}

// =====================================================================================================================
// 7. Sparse / dense BF16 MQA (NoPE): block = (token t, kHG query heads), 16 waves split the position list
//    (idx = wave + 16 i); lane owns kDPL of the D = 32 kDPL dims; exact FP32 online softmax per wave; fixed-order merge.
// =====================================================================================================================
constexpr uint32_t kMqaThreads = 512u;
constexpr uint32_t kMqaWaves   = kMqaThreads / kWave;  // 16
constexpr uint32_t kMqaSlots   = kMqaWaves / 2u;       // 8 LDS merge slots

template <uint32_t kHG, uint32_t kDPL, bool kFp8>
__global__ __launch_bounds__(kMqaThreads) void k_nc_mqa(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    uint16_t* __restrict__ out, uint32_t maxp, uint32_t ptok, uint32_t Hq, uint32_t topk, float attn_scale,
    uint32_t num_pages, uint32_t num_slots) {
    constexpr uint32_t kD = kDPL * kWave;
    __shared__ float   s_m[kMqaWaves][kHG];
    __shared__ float   s_l[kMqaWaves][kHG];
    __shared__ float   s_acc[kMqaSlots][kHG * kD];  // <= 32 KiB

    const uint32_t t    = blockIdx.x;
    const uint32_t h0   = blockIdx.y * kHG;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;

    const int32_t  ps     = tok_pos[t];
    const int32_t  sl     = tok_slot[t];
    const bool     live   = ps >= 0 && sl >= 0 && static_cast<uint32_t>(sl) < num_slots;
    const uint32_t L      = live ? static_cast<uint32_t>(ps) + 1u : 0u;
    const bool     sparse = topk_pos != nullptr && L > topk;
    const uint32_t n_item = sparse ? topk : L;
    const uint32_t pmax   = live ? static_cast<uint32_t>(ps) : 0u;

    const uint64_t q_row = uint64_t(t) * Hq * kD;
    float          qf[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) nc_load_bf16<kDPL>(q + q_row + uint64_t(h0 + g) * kD + lane * kDPL, qf[g]);

    float m[kHG], l[kHG], acc[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        m[g] = -__builtin_inff();
        l[g] = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = 0.0f;
    }

    const int32_t* tk  = sparse ? topk_pos + uint64_t(t) * topk : nullptr;
    const int32_t* ptr = page_table + uint64_t(live ? static_cast<uint32_t>(sl) : 0u) * maxp;

    for (uint32_t idx = wid; idx < n_item; idx += kMqaWaves) {  // wave-uniform control flow
        uint32_t j = idx;
        if (sparse) {
            const int32_t jj = tk[idx];
            if (jj < 0 || static_cast<uint32_t>(jj) > pmax) continue;
            j = static_cast<uint32_t>(jj);
        }
        const uint32_t lp = j / ptok;
        if (lp >= maxp) continue;
        const int32_t pg = ptr[lp];
        if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) continue;
        const uint64_t krow = uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok);
        float          kf[kDPL], vf[kDPL];
        nc_load_kv<kDPL, kFp8>(k_slab, k_scale, krow, kD, lane * kDPL, kf);
        nc_load_kv<kDPL, kFp8>(v_slab, v_scale, krow, kD, lane * kDPL, vf);
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            float part = qf[g][0] * kf[0];
#pragma unroll
            for (uint32_t e = 1u; e < kDPL; ++e) part = fmaf(qf[g][e], kf[e], part);
            const float s  = nc_wave_sum(part) * attn_scale;
            const float mn = fmaxf(m[g], s);
            if (mn != -__builtin_inff()) {
                const float a = expf(m[g] - mn);  // m = -inf -> 0
                const float p = expf(s - mn);
                l[g]          = fmaf(l[g], a, p);
#pragma unroll
                for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = fmaf(p, vf[e], acc[g][e] * a);
                m[g] = mn;
            }
        }
    }

    // ---- Merge the 16 wave partials in fixed order ----
    if (lane == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            s_m[wid][g] = m[g];
            s_l[wid][g] = l[g];
        }
    }
    nc_lds_barrier();

    float f_self[kHG], l_tot[kHG];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        float mx = -__builtin_inff();
#pragma unroll
        for (uint32_t w = 0u; w < kMqaWaves; ++w) mx = fmaxf(mx, s_m[w][g]);
        f_self[g] = 0.0f;
        l_tot[g]  = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kMqaWaves; ++w) {
            const float mw = s_m[w][g];
            const float f  = (mw == -__builtin_inff()) ? 0.0f : expf(mw - mx);
            l_tot[g]       = l_tot[g] + s_l[w][g] * f;
            if (w == wid) f_self[g] = f;
        }
    }

    const uint32_t slot = wid & (kMqaSlots - 1u);
    if (wid < kMqaSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) s_acc[slot][g * kD + lane * kDPL + e] = acc[g][e] * f_self[g];
        }
    }
    nc_lds_barrier();
    if (wid >= kMqaSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) {
                const uint32_t o = g * kD + lane * kDPL + e;
                s_acc[slot][o]   = s_acc[slot][o] + acc[g][e] * f_self[g];
            }
        }
    }
    nc_lds_barrier();

    if (tid < kD) {
        uint16_t* dst = out + q_row + uint64_t(h0) * kD;
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            const uint32_t o   = g * kD + tid;
            float          sum = s_acc[0][o];
#pragma unroll
            for (uint32_t s = 1u; s < kMqaSlots; ++s) sum = sum + s_acc[s][o];
            dst[o] = nc_f2bf16(l_tot[g] > 0.0f ? sum / l_tot[g] : 0.0f);
        }
    }
}

// =====================================================================================================================
// 7b. [NC-W5] Split-K DSA Decode MQA (1 <= T <= 16, BF16 & FP8 KV, dense & sparse, rows_exact across T=1..16).
//     Pass 1 (k_nc_mqa_splitk): 128 threads (4 waves), block = (token t, head_group hgi, split s). Contiguous slice
//     of [0, n_item) across fixed kSplits = 16 -> high page locality, >= 64 CTAs even at T=1, 2x-4x KV reuse via kHG.
//     Empty splits write m = -inf, l = 0, o = 0 cleanly.
//     Pass 2 (k_nc_mqa_splitk_reduce): kD threads (128 or 256), block = (token t, head h). Deterministic ascending
//     s = 0..kSplits-1 FP32 online-softmax merge -> BF16 out.
// =====================================================================================================================
constexpr uint32_t kSplitkThreads = 128u;
constexpr uint32_t kSplitkWaves   = kSplitkThreads / kWave;  // 4
constexpr uint32_t kSplitkSlots   = kSplitkWaves / 2u;       // 2 (<= 8 KiB LDS for kHG=4, kD=256)

template <uint32_t kHG, uint32_t kDPL, bool kFp8, uint32_t kSplits>
__global__ __launch_bounds__(kSplitkThreads) void k_nc_mqa_splitk(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l, uint32_t total_blocks,
    uint32_t hg_cnt, uint32_t maxp, uint32_t ptok, uint32_t Hq, uint32_t topk, float attn_scale, uint32_t num_pages,
    uint32_t num_slots) {
    constexpr uint32_t kD = kDPL * kWave;
    __shared__ float   s_m[kSplitkWaves][kHG];
    __shared__ float   s_l[kSplitkWaves][kHG];
    __shared__ float   s_acc[kSplitkSlots][kHG * kD];  // <= 8 KiB

    const uint32_t blk = blockIdx.x;
    if (blk >= total_blocks) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier
    const uint32_t s   = blk % kSplits;
    const uint32_t th  = blk / kSplits;
    const uint32_t hgi = th % hg_cnt;
    const uint32_t t   = th / hg_cnt;
    const uint32_t h0  = hgi * kHG;
    const uint32_t tid = threadIdx.x;

    const int32_t  ps     = tok_pos[t];
    const int32_t  sl     = tok_slot[t];
    const bool     live   = ps >= 0 && sl >= 0 && static_cast<uint32_t>(sl) < num_slots;
    const uint32_t L      = live ? static_cast<uint32_t>(ps) + 1u : 0u;
    const bool     sparse = topk_pos != nullptr && L > topk;
    const uint32_t n_item = sparse ? topk : L;
    const uint32_t pmax   = live ? static_cast<uint32_t>(ps) : 0u;

    const uint32_t chunk       = (n_item / kSplits) + ((n_item % kSplits) != 0u ? 1u : 0u);
    const uint64_t idx_begin64 = uint64_t(s) * chunk;

    // Empty split or inactive/padding token: write m=-inf, l=0, o=0 cleanly (block-uniform, no barriers).
    if (!live || idx_begin64 >= n_item) {
        if (tid < kHG) {
            const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + tid)) * kSplits + s;
            partial_m[sh_idx]     = -__builtin_inff();
            partial_l[sh_idx]     = 0.0f;
        }
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + g)) * kSplits + s;
            float*         dst    = partial_o + sh_idx * kD;
            for (uint32_t d = tid; d < kD; d += kSplitkThreads) dst[d] = 0.0f;
        }
        return;
    }

    const uint32_t idx_begin = static_cast<uint32_t>(idx_begin64);
    const uint64_t idx_end64 = idx_begin64 + chunk;
    const uint32_t idx_end   = idx_end64 < n_item ? static_cast<uint32_t>(idx_end64) : n_item;

    const uint32_t lane  = nc_lane();
    const uint32_t wid   = tid >> 5;
    const uint64_t q_row = uint64_t(t) * Hq * kD;

    float qf[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) nc_load_bf16<kDPL>(q + q_row + uint64_t(h0 + g) * kD + lane * kDPL, qf[g]);

    float m[kHG], l[kHG], acc[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        m[g] = -__builtin_inff();
        l[g] = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = 0.0f;
    }

    const int32_t* tk  = sparse ? topk_pos + uint64_t(t) * topk : nullptr;
    const int32_t* ptr = page_table + uint64_t(static_cast<uint32_t>(sl)) * maxp;

    for (uint32_t idx = idx_begin + wid; idx < idx_end; idx += kSplitkWaves) {  // wave-uniform control flow
        uint32_t j = idx;
        if (sparse) {
            const int32_t jj = tk[idx];
            if (jj < 0 || static_cast<uint32_t>(jj) > pmax) continue;
            j = static_cast<uint32_t>(jj);
        }
        const uint32_t lp = j / ptok;
        if (lp >= maxp) continue;
        const int32_t pg = ptr[lp];
        if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) continue;
        const uint64_t krow = uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok);
        float          kf[kDPL], vf[kDPL];
        nc_load_kv<kDPL, kFp8>(k_slab, k_scale, krow, kD, lane * kDPL, kf);
        nc_load_kv<kDPL, kFp8>(v_slab, v_scale, krow, kD, lane * kDPL, vf);
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            float part = qf[g][0] * kf[0];
#pragma unroll
            for (uint32_t e = 1u; e < kDPL; ++e) part = fmaf(qf[g][e], kf[e], part);
            const float sc = nc_wave_sum(part) * attn_scale;
            const float mn = fmaxf(m[g], sc);
            if (mn != -__builtin_inff()) {
                const float a = expf(m[g] - mn);  // m = -inf -> 0
                const float p = expf(sc - mn);
                l[g]          = fmaf(l[g], a, p);
#pragma unroll
                for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = fmaf(p, vf[e], acc[g][e] * a);
                m[g] = mn;
            }
        }
    }

    // ---- Merge the 4 wave partials in fixed ascending wave order ----
    if (lane == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            s_m[wid][g] = m[g];
            s_l[wid][g] = l[g];
        }
    }
    nc_lds_barrier();

    float mx_g[kHG], f_self[kHG], l_tot[kHG];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        float mx = -__builtin_inff();
#pragma unroll
        for (uint32_t w = 0u; w < kSplitkWaves; ++w) mx = fmaxf(mx, s_m[w][g]);
        mx_g[g]   = mx;
        f_self[g] = 0.0f;
        l_tot[g]  = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kSplitkWaves; ++w) {
            const float mw = s_m[w][g];
            const float f  = (mw == -__builtin_inff()) ? 0.0f : expf(mw - mx);
            l_tot[g]       = l_tot[g] + s_l[w][g] * f;
            if (w == wid) f_self[g] = f;
        }
    }

    const uint32_t slot = wid & (kSplitkSlots - 1u);
    if (wid < kSplitkSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) s_acc[slot][g * kD + lane * kDPL + e] = acc[g][e] * f_self[g];
        }
    }
    nc_lds_barrier();
    if (wid >= kSplitkSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) {
                const uint32_t o = g * kD + lane * kDPL + e;
                s_acc[slot][o]   = s_acc[slot][o] + acc[g][e] * f_self[g];
            }
        }
    }
    nc_lds_barrier();

    if (tid == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + g)) * kSplits + s;
            partial_m[sh_idx]     = mx_g[g];
            partial_l[sh_idx]     = l_tot[g];
        }
    }
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + g)) * kSplits + s;
        float*         dst    = partial_o + sh_idx * kD;
        for (uint32_t d = tid; d < kD; d += kSplitkThreads) {
            const uint32_t o = g * kD + d;
            dst[d]           = s_acc[0][o] + s_acc[1][o];
        }
    }
}

template <uint32_t kD, uint32_t kSplits>
__global__ __launch_bounds__(kD) void k_nc_mqa_splitk_reduce(const float* __restrict__ partial_o,
                                                             const float* __restrict__ partial_m,
                                                             const float* __restrict__ partial_l,
                                                             uint16_t* __restrict__ out, uint32_t total_heads) {
    __shared__ float s_m[kSplits];
    __shared__ float s_l[kSplits];
    __shared__ float s_f[kSplits];
    __shared__ float s_ltot;

    const uint32_t blk = blockIdx.x;
    if (blk >= total_heads) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    const uint64_t sh0 = uint64_t(blk) * kSplits;

    if (tid < kSplits) {
        s_m[tid] = partial_m[sh0 + tid];
        s_l[tid] = partial_l[sh0 + tid];
    }
    nc_lds_barrier();

    if (tid == 0u) {
        float mx = -__builtin_inff();
#pragma unroll
        for (uint32_t s = 0u; s < kSplits; ++s) mx = fmaxf(mx, s_m[s]);
        float lt = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < kSplits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            const float fs = (ms == -__builtin_inff() || ls == 0.0f) ? 0.0f : expf(ms - mx);
            s_f[s]         = fs;
            lt             = lt + ls * fs;
        }
        s_ltot = lt;
    }
    nc_lds_barrier();

    const float lt  = s_ltot;
    float       acc = 0.0f;
    if (lt > 0.0f) {
        const float* ob = partial_o + sh0 * kD + tid;
#pragma unroll
        for (uint32_t s = 0u; s < kSplits; ++s) {
            const float fs = s_f[s];
            if (fs != 0.0f) acc = acc + ob[uint64_t(s) * kD] * fs;
        }
    }
    out[uint64_t(blk) * kD + tid] = nc_f2bf16(lt > 0.0f ? acc / lt : 0.0f);
}

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status nc_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status nc_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool nc_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }

bool nc_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

hipStream_t nc_stream(HipStream& stream) { return static_cast<hipStream_t>(stream.native_handle()); }

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): bump a 1-D grid out of `2048 k +- 64` total waves. Only for
// kernels whose surplus blocks early-exit (or grid-stride).
uint32_t nc_avoid_2048(uint32_t gx, uint32_t waves_per_block) {
    if (gx == 0u || waves_per_block == 0u) return gx;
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

constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;
constexpr uint64_t kMaxGridY = 65535u;

// out[t, j] = bf16(sum_k w[t,k] * part[t*topk+k, j]) (k ascending, valid ids only); shared by the SIMT and grouped paths.
Status nc_launch_moe_reduce(hipStream_t st, const float* part, const DeviceView& ids, const DeviceView& wts,
                            const DeviceView& out, uint32_t T, uint32_t E, uint32_t topk, uint32_t k_in, const char* fn) {
    const uint64_t n      = uint64_t(T) * k_in;
    const uint64_t blocks = (n + kEwThreads - 1u) / kEwThreads;
    if (blocks > kMaxGridX - 4096u) return nc_bad(fn, "reduce grid too large");
    hipLaunchKernelGGL(k_nc_moe_reduce, dim3(static_cast<uint32_t>(blocks)), dim3(kEwThreads), 0, st, part,
                       static_cast<const int32_t*>(ids.dev_ptr), static_cast<const float*>(wts.dev_ptr),
                       static_cast<uint16_t*>(out.dev_ptr), T, E, topk, k_in);
    return nc_hip(hipGetLastError(), "launch_mxfp4_moe(reduce)");
}

// num_slots = page_table.size / (4 * max_pages_per_slot); 0 if unusable.
uint32_t nc_num_slots(const DeviceView& pt, uint32_t maxp) {
    if (!pt.valid() || maxp == 0u) return 0u;
    const uint64_t n = pt.size / (uint64_t(maxp) * 4u);
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

// num_pages = slab.size / (page_tokens * dim * 2); 0 if unusable.
uint32_t nc_num_pages(const DeviceView& slab, uint32_t ptok, uint32_t dim) {
    if (!slab.valid() || ptok == 0u || dim == 0u) return 0u;
    const uint64_t n = slab.size / (uint64_t(ptok) * dim * 2u);
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

// K / V slabs + optional per-row F32 scales (valid => FP8 E4M3FN storage).
struct NcKvArgs {
    const void*  k;
    const void*  v;
    const float* ks;
    const float* vs;
};

template <uint32_t kHG, uint32_t kDPL, bool kFp8>
Status nc_launch_mqa(hipStream_t st, uint32_t T, uint32_t Hq, const DeviceView& q, const NcKvArgs& kv,
                     const DeviceView& pt, const DeviceView& slot, const DeviceView& pos, const int32_t* tk,
                     const DeviceView& out, uint32_t maxp, uint32_t ptok, uint32_t topk, float scale,
                     uint32_t num_pages, uint32_t num_slots) {
    hipLaunchKernelGGL((k_nc_mqa<kHG, kDPL, kFp8>), dim3(T, Hq / kHG), dim3(kMqaThreads), 0, st,
                       static_cast<const uint16_t*>(q.dev_ptr), kv.k, kv.v, kv.ks, kv.vs,
                       static_cast<const int32_t*>(pt.dev_ptr), static_cast<const int32_t*>(slot.dev_ptr),
                       static_cast<const int32_t*>(pos.dev_ptr), tk, static_cast<uint16_t*>(out.dev_ptr), maxp, ptok, Hq,
                       topk, scale, num_pages, num_slots);
    return nc_hip(hipGetLastError(), "launch_dsa_sparse_mqa");
}

template <uint32_t kDPL, bool kFp8>
Status nc_launch_mqa_hg(uint32_t hg, hipStream_t st, uint32_t T, uint32_t Hq, const DeviceView& q, const NcKvArgs& kv,
                        const DeviceView& pt, const DeviceView& slot, const DeviceView& pos, const int32_t* tk,
                        const DeviceView& out, uint32_t maxp, uint32_t ptok, uint32_t topk, float scale,
                        uint32_t num_pages, uint32_t num_slots) {
    if (hg == 4u) {
        return nc_launch_mqa<4u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, out, maxp, ptok, topk, scale,
                                             num_pages, num_slots);
    }
    if (hg == 2u) {
        return nc_launch_mqa<2u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, out, maxp, ptok, topk, scale,
                                             num_pages, num_slots);
    }
    return nc_launch_mqa<1u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, out, maxp, ptok, topk, scale, num_pages,
                                         num_slots);
}

// num_pages of an FP8 slab (1 B / element) whose per-row scale view must cover every row too.
uint32_t nc_num_pages_fp8(const DeviceView& slab, const DeviceView& scale, uint32_t ptok, uint32_t dim) {
    if (!slab.valid() || !scale.valid() || ptok == 0u || dim == 0u) return 0u;
    const uint64_t n = std::min<uint64_t>(slab.size / (uint64_t(ptok) * dim), scale.size / (uint64_t(ptok) * 4u));
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

// ---- [NC-W5] env knobs + Split-K MQA launch helpers -----------------------------------------------------------------
std::atomic<int> g_nc_mqa_splitk_w5_override{-1};
std::atomic<int> g_nc_moe_dedup_w5_override{-1};
std::atomic<int> g_nc_dsa_cutoff_1pass_override{-1};
std::atomic<int> g_nc_sparse_w2_override{-1};

bool nc_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v == nullptr || std::strcmp(v, "0") != 0;
}

bool nc_mqa_splitk_w5_env() noexcept {
    static const bool on = nc_env_default_on("MAGNETO_NC_MQA_SPLITK_W5");
    return on;
}

bool nc_moe_dedup_w5_env() noexcept {
    static const bool on = nc_env_default_on("MAGNETO_NC_MOE_DEDUP_W5");
    return on;
}

bool nc_dsa_cutoff_1pass_env() noexcept {
    static const bool on = nc_env_default_on("MAGNETO_NC_DSA_CUTOFF_1PASS");
    return on;
}

uint32_t nc_sparse_w2_env() noexcept {
    static const uint32_t mode = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_NC_SPARSE_W2");
        if (v == nullptr) return kSpDense;  // opt-in default 0 after tatooine #21390 A/B (214.1 vs 210.4/208.4)
        if (std::strcmp(v, "2") == 0) return kSpGroup4;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) return kSpChunk;
        return kSpDense;
    }();
    return mode;
}

// Stage-2 launches for the runtime (lanes per row, sparsity mode) pair.
template <uint32_t kLPR, class... Args>
void nc_launch_s2_t(uint32_t sp, uint32_t gx, hipStream_t st, Args... args) {
    if (sp == kSpGroup4) {
        hipLaunchKernelGGL((k_nc_moe_s2<kLPR, kSpGroup4>), dim3(gx), dim3(kMoeThreads), 0, st, args...);
    } else if (sp == kSpChunk) {
        hipLaunchKernelGGL((k_nc_moe_s2<kLPR, kSpChunk>), dim3(gx), dim3(kMoeThreads), 0, st, args...);
    } else {
        hipLaunchKernelGGL((k_nc_moe_s2<kLPR, kSpDense>), dim3(gx), dim3(kMoeThreads), 0, st, args...);
    }
}

template <uint32_t kLPR, class... Args>
void nc_launch_dedup_s2_t(uint32_t sp, uint32_t gx, hipStream_t st, Args... args) {
    if (sp == kSpGroup4) {
        hipLaunchKernelGGL((k_nc_moe_dedup_s2<kLPR, kSpGroup4>), dim3(gx), dim3(kMoeThreads), 0, st, args...);
    } else if (sp == kSpChunk) {
        hipLaunchKernelGGL((k_nc_moe_dedup_s2<kLPR, kSpChunk>), dim3(gx), dim3(kMoeThreads), 0, st, args...);
    } else {
        hipLaunchKernelGGL((k_nc_moe_dedup_s2<kLPR, kSpDense>), dim3(gx), dim3(kMoeThreads), 0, st, args...);
    }
}

Status nc_launch_dsa_select_impl(hipStream_t st, const float* scores, const int32_t* tok_slot, const int32_t* tok_pos,
                                 int32_t* out, uint32_t num_tokens, uint32_t scores_stride, uint32_t topk,
                                 uint32_t num_slots, bool use_1pass, const char* op) {
    if (use_1pass) {
        const uint32_t gx = nc_avoid_2048(num_tokens, kSampledWaves);
        hipLaunchKernelGGL(k_nc_idx_select_sampled, dim3(gx), dim3(kSampledThreads), 0, st, scores, tok_slot, tok_pos,
                           out, num_tokens, scores_stride, topk, num_slots);
    } else {
        hipLaunchKernelGGL(k_nc_idx_select, dim3(num_tokens), dim3(kSelThreads), 0, st, scores, tok_slot, tok_pos, out,
                           scores_stride, topk, num_slots);
    }
    return nc_hip(hipGetLastError(), op);
}

template <uint32_t kHG, uint32_t kDPL, bool kFp8>
Status nc_launch_mqa_splitk(hipStream_t st, uint32_t T, uint32_t Hq, const DeviceView& q, const NcKvArgs& kv,
                            const DeviceView& pt, const DeviceView& slot, const DeviceView& pos, const int32_t* tk,
                            float* partial_o, float* partial_m, float* partial_l, const DeviceView& out, uint32_t maxp,
                            uint32_t ptok, uint32_t topk, float scale, uint32_t num_pages, uint32_t num_slots) {
    constexpr uint32_t kSplits      = kNcMqaSplitkSplits;
    constexpr uint32_t kD           = kDPL * kWave;
    const uint32_t     hg_cnt       = Hq / kHG;
    const uint64_t     total_blks64 = uint64_t(T) * hg_cnt * kSplits;
    const uint64_t     total_hds64  = uint64_t(T) * Hq;
    if (total_blks64 > kMaxGridX - 4096u || total_hds64 > kMaxGridX - 4096u) {
        return nc_bad("launch_dsa_sparse_mqa_splitk", "grid too large");
    }
    const uint32_t total_blks = static_cast<uint32_t>(total_blks64);
    const uint32_t total_hds  = static_cast<uint32_t>(total_hds64);
    const uint32_t gx1        = nc_avoid_2048(total_blks, kSplitkWaves);
    const uint32_t gx2        = nc_avoid_2048(total_hds, kD / kWave);

    hipLaunchKernelGGL((k_nc_mqa_splitk<kHG, kDPL, kFp8, kSplits>), dim3(gx1), dim3(kSplitkThreads), 0, st,
                       static_cast<const uint16_t*>(q.dev_ptr), kv.k, kv.v, kv.ks, kv.vs,
                       static_cast<const int32_t*>(pt.dev_ptr), static_cast<const int32_t*>(slot.dev_ptr),
                       static_cast<const int32_t*>(pos.dev_ptr), tk, partial_o, partial_m, partial_l, total_blks,
                       hg_cnt, maxp, ptok, Hq, topk, scale, num_pages, num_slots);
    const Status s = nc_hip(hipGetLastError(), "launch_dsa_sparse_mqa_splitk(pass1)");
    if (!s.ok()) return s;

    hipLaunchKernelGGL((k_nc_mqa_splitk_reduce<kD, kSplits>), dim3(gx2), dim3(kD), 0, st, partial_o, partial_m,
                       partial_l, static_cast<uint16_t*>(out.dev_ptr), total_hds);
    return nc_hip(hipGetLastError(), "launch_dsa_sparse_mqa_splitk(reduce)");
}

template <uint32_t kDPL, bool kFp8>
Status nc_launch_mqa_splitk_hg(uint32_t hg, hipStream_t st, uint32_t T, uint32_t Hq, const DeviceView& q,
                               const NcKvArgs& kv, const DeviceView& pt, const DeviceView& slot, const DeviceView& pos,
                               const int32_t* tk, float* partial_o, float* partial_m, float* partial_l,
                               const DeviceView& out, uint32_t maxp, uint32_t ptok, uint32_t topk, float scale,
                               uint32_t num_pages, uint32_t num_slots) {
    if (hg == 4u) {
        return nc_launch_mqa_splitk<4u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, partial_o, partial_m,
                                                    partial_l, out, maxp, ptok, topk, scale, num_pages, num_slots);
    }
    if (hg == 2u) {
        return nc_launch_mqa_splitk<2u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, partial_o, partial_m,
                                                    partial_l, out, maxp, ptok, topk, scale, num_pages, num_slots);
    }
    return nc_launch_mqa_splitk<1u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, partial_o, partial_m, partial_l,
                                                out, maxp, ptok, topk, scale, num_pages, num_slots);
}

Status nc_launch_dsa_mqa_legacy(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                                DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                                DeviceView topk_pos_i32, DeviceView out_bf16, uint32_t num_tokens,
                                uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                                uint32_t kv_head_dim, uint32_t topk, float attn_scale, DeviceView k_scale_f32,
                                DeviceView v_scale_f32, const char* fn) {
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid();
    if (fp8 && (!k_scale_f32.valid() || !v_scale_f32.valid())) return nc_bad(fn, "FP8 KV needs both K and V scales");
    if (num_tokens == 0u) return Status::Ok();
    if (kv_head_dim != 128u && kv_head_dim != 256u) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": kv_head_dim must be 128 or 256");
    }
    if (num_q_heads_local == 0u || num_q_heads_local > kMaxGridY) return nc_bad(fn, "num_q_heads_local out of range");
    if (max_pages_per_slot == 0u || page_tokens == 0u) return nc_bad(fn, "max_pages_per_slot, page_tokens must be > 0");
    if (num_tokens > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    const uint64_t T      = num_tokens;
    const uint64_t qbytes = T * num_q_heads_local * kv_head_dim * 2u;
    if (!nc_holds(q_bf16, qbytes) || !nc_holds(out_bf16, qbytes) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u)) {
        return nc_bad(fn, "views too small");
    }
    const bool sparse = topk_pos_i32.valid();
    if (sparse) {
        if (topk == 0u) return nc_bad(fn, "topk must be > 0 when topk_pos_i32 is given");
        if (topk_pos_i32.size < T * topk * 4u || !nc_aligned(topk_pos_i32, 4u)) return nc_bad(fn, "topk_pos_i32 too small");
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages =
        fp8 ? std::min(nc_num_pages_fp8(k_slab, k_scale_f32, page_tokens, kv_head_dim),
                       nc_num_pages_fp8(v_slab, v_scale_f32, page_tokens, kv_head_dim))
            : std::min(nc_num_pages(k_slab, page_tokens, kv_head_dim), nc_num_pages(v_slab, page_tokens, kv_head_dim));
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
    const uintptr_t kv_al = fp8 ? 8u : 16u;
    if (!nc_aligned(q_bf16, 16u) || !nc_aligned(k_slab, kv_al) || !nc_aligned(v_slab, kv_al) ||
        !nc_aligned(out_bf16, 2u) || !nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) ||
        !nc_aligned(tok_pos_i32, 4u) || (fp8 && (!nc_aligned(k_scale_f32, 4u) || !nc_aligned(v_scale_f32, 4u)))) {
        return nc_bad(fn, "alignment (q 16 B, k/v 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }
    // Heads per block: amortize K/V reads over up to 4 heads once there are enough blocks to fill the GPU.
    uint32_t hg = 1u;
    for (uint32_t cand : {4u, 2u}) {
        if (num_q_heads_local % cand == 0u && T * (num_q_heads_local / cand) >= 128u) {
            hg = cand;
            break;
        }
    }
    const hipStream_t st = nc_stream(stream);
    const int32_t*    tk = sparse ? static_cast<const int32_t*>(topk_pos_i32.dev_ptr) : nullptr;
    const NcKvArgs    kv{k_slab.dev_ptr, v_slab.dev_ptr, fp8 ? static_cast<const float*>(k_scale_f32.dev_ptr) : nullptr,
                      fp8 ? static_cast<const float*>(v_scale_f32.dev_ptr) : nullptr};
#define NC_MQA(DPL, F8)                                                                                                  \
    return nc_launch_mqa_hg<DPL, F8>(hg, st, num_tokens, num_q_heads_local, q_bf16, kv, page_table_i32, tok_slot_i32,   \
                                     tok_pos_i32, tk, out_bf16, max_pages_per_slot, page_tokens, topk, attn_scale,       \
                                     num_pages, num_slots)
    if (kv_head_dim == 256u) {
        if (fp8) NC_MQA(8u, true);
        NC_MQA(8u, false);
    }
    if (fp8) NC_MQA(4u, true);
    NC_MQA(4u, false);
#undef NC_MQA
}

} // namespace

// =====================================================================================================================
// [NC-W5] Public env knobs
// =====================================================================================================================
bool nc_mqa_splitk_w5_enabled() noexcept {
    const int ov = g_nc_mqa_splitk_w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_mqa_splitk_w5_env();
}

void nc_set_mqa_splitk_w5_override_for_test(int mode) noexcept {
    g_nc_mqa_splitk_w5_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_moe_dedup_w5_enabled() noexcept {
    const int ov = g_nc_moe_dedup_w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_moe_dedup_w5_env();
}

void nc_set_moe_dedup_w5_override_for_test(int mode) noexcept {
    g_nc_moe_dedup_w5_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_dsa_cutoff_1pass_enabled() noexcept {
    const int ov = g_nc_dsa_cutoff_1pass_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_dsa_cutoff_1pass_env();
}

void nc_set_dsa_cutoff_1pass_override_for_test(int mode) noexcept {
    g_nc_dsa_cutoff_1pass_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint32_t nc_sparse_w2_mode() noexcept {
    const int ov = g_nc_sparse_w2_override.load(std::memory_order_relaxed);
    return ov >= 0 ? static_cast<uint32_t>(ov) : nc_sparse_w2_env();
}

bool nc_sparse_w2_enabled() noexcept { return nc_sparse_w2_mode() != kSpDense; }

void nc_set_sparse_w2_override_for_test(int mode) noexcept {
    g_nc_sparse_w2_override.store(mode < 0 ? -1 : std::min(mode, 2), std::memory_order_relaxed);
}

// =====================================================================================================================
// Public launchers
// =====================================================================================================================
Status launch_clamped_relu2_bf16(HipStream& stream, DeviceView in_bf16, DeviceView out_bf16, uint64_t num_elems,
                                 float clamp_scale) {
    constexpr const char* fn = "launch_clamped_relu2_bf16";
    if (num_elems == 0u) return Status::Ok();
    if (!(clamp_scale > 0.0f) || clamp_scale == __builtin_inff()) return nc_bad(fn, "clamp_scale must be finite > 0");
    if (num_elems > (~uint64_t(0) >> 2)) return nc_bad(fn, "num_elems too large");
    if (!nc_holds(in_bf16, num_elems * 2u) || !nc_holds(out_bf16, num_elems * 2u)) return nc_bad(fn, "views too small");
    if (!nc_aligned(in_bf16, 2u) || !nc_aligned(out_bf16, 2u)) return nc_bad(fn, "2 B alignment required");
    const uint64_t blocks = std::min<uint64_t>((num_elems + kEwThreads - 1u) / kEwThreads, 8192u);
    const uint32_t gx     = nc_avoid_2048(static_cast<uint32_t>(blocks), kEwThreads / kWave);
    hipLaunchKernelGGL(k_nc_clamped_relu2, dim3(gx), dim3(kEwThreads), 0, nc_stream(stream),
                       static_cast<const uint16_t*>(in_bf16.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr),
                       num_elems, clamp_scale);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_moe_router_topk(HipStream& stream, DeviceView logits_f32, DeviceView biases_f32, DeviceView topk_ids_i32,
                              DeviceView topk_weights_f32, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                              float routed_scale, bool bias_on_logits) {
    constexpr const char* fn = "launch_moe_router_topk";
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts == 0u || num_experts > kNcRouterMaxExperts) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": num_experts must be in [1, 512]");
    }
    if (topk == 0u || topk > kNcRouterMaxTopk || topk > num_experts) return nc_bad(fn, "topk must be in [1, min(32, E)]");
    const uint64_t T = num_tokens;
    if (!nc_holds(logits_f32, T * num_experts * 4u) || !nc_holds(biases_f32, uint64_t(num_experts) * 4u) ||
        !nc_holds(topk_ids_i32, T * topk * 4u) || !nc_holds(topk_weights_f32, T * topk * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(logits_f32, 4u) || !nc_aligned(biases_f32, 4u) || !nc_aligned(topk_ids_i32, 4u) ||
        !nc_aligned(topk_weights_f32, 4u)) {
        return nc_bad(fn, "4 B alignment required");
    }
    constexpr uint32_t kTokPerBlock = kRtThreads / kWave;
    const uint64_t     blocks       = (T + kTokPerBlock - 1u) / kTokPerBlock;
    if (blocks > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    const uint32_t gx = nc_avoid_2048(static_cast<uint32_t>(blocks), kTokPerBlock);
    hipLaunchKernelGGL(k_nc_router_topk, dim3(gx), dim3(kRtThreads), 0, nc_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr), static_cast<const float*>(biases_f32.dev_ptr),
                       static_cast<int32_t*>(topk_ids_i32.dev_ptr), static_cast<float*>(topk_weights_f32.dev_ptr),
                       num_tokens, num_experts, topk, routed_scale, bias_on_logits ? 1u : 0u);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_mxfp4_dequant_to_f32(HipStream& stream, DeviceView packed_u8, DeviceView scales_ue8m0_u8, DeviceView out_f32,
                                   uint64_t rows, uint64_t packed_cols) {
    constexpr const char* fn = "launch_mxfp4_dequant_to_f32";
    if (rows == 0u || packed_cols == 0u) return Status::Ok();
    if (packed_cols % 16u != 0u) return nc_bad(fn, "packed_cols must be a multiple of 16 (whole 32-element blocks)");
    if (packed_cols > (uint64_t(1) << 32) || rows > (uint64_t(1) << 32) || rows * packed_cols > (uint64_t(1) << 56)) {
        return nc_bad(fn, "shape too large");
    }
    const uint64_t nbytes = rows * packed_cols;
    if (!nc_holds(packed_u8, nbytes) || !nc_holds(scales_ue8m0_u8, nbytes / 16u) || !nc_holds(out_f32, nbytes * 8u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(packed_u8, 4u) || !nc_aligned(out_f32, 16u)) return nc_bad(fn, "packed 4 B / out 16 B alignment");
    const uint64_t words  = nbytes / 4u;
    const uint64_t blocks = std::min<uint64_t>((words + kEwThreads - 1u) / kEwThreads, 16384u);
    const uint32_t gx     = nc_avoid_2048(static_cast<uint32_t>(blocks), kEwThreads / kWave);
    hipLaunchKernelGGL(k_nc_mxfp4_dequant, dim3(gx), dim3(kEwThreads), 0, nc_stream(stream),
                       static_cast<const uint32_t*>(packed_u8.dev_ptr), static_cast<const uint8_t*>(scales_ue8m0_u8.dev_ptr),
                       static_cast<float*>(out_f32.dev_ptr), rows, packed_cols / 4u);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_mxfp4_moe_forward(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8, DeviceView w1_scale_u8,
                                DeviceView w2_packed_u8, DeviceView w2_scale_u8, DeviceView topk_ids_i32,
                                DeviceView topk_weights_f32, DeviceView workspace_f32, DeviceView out_bf16,
                                uint32_t num_tokens, uint32_t num_experts, uint32_t topk, uint32_t k_in,
                                uint32_t n_inter_local, float clamp_scale) {
    constexpr const char* fn = "launch_mxfp4_moe_forward";
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts == 0u || topk == 0u) return nc_bad(fn, "num_experts and topk must be > 0");
    if (k_in == 0u || k_in % 32u != 0u || k_in > kNcMoeMaxDim) return nc_bad(fn, "k_in must be a multiple of 32 <= 4096");
    if (n_inter_local == 0u || n_inter_local % 32u != 0u || n_inter_local > kNcMoeMaxDim) {
        return nc_bad(fn, "n_inter_local must be a multiple of 32 <= 4096");
    }
    if (!(clamp_scale > 0.0f) || clamp_scale == __builtin_inff()) return nc_bad(fn, "clamp_scale must be finite > 0");
    const uint64_t T = num_tokens;
    const uint64_t P = T * topk;
    if (P > 0xFFFFFFFFull) return nc_bad(fn, "num_tokens * topk overflows");
    const uint64_t E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_f32, mxfp4_moe_workspace_bytes(num_tokens, topk, n_inter_local, k_in)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 4u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(topk_ids_i32, 4u) || !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_f32, 16u) ||
        !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x/ids 4 B, packed weights + workspace 16 B) required");
    }
    const hipStream_t st    = nc_stream(stream);
    float*            inter = static_cast<float*>(workspace_f32.dev_ptr);
    float*            part  = inter + P * N;  // 16 B aligned: P * N * 4 % 16 == 0 (N % 32 == 0)

    // Stage 1 / 2: the tiling depends only on the row lengths (never on T) -> every T is bit-identical per row.
    for (uint32_t stage = 1u; stage <= 2u; ++stage) {
        const uint32_t rows  = stage == 1u ? n_inter_local : k_in;          // output rows per pair
        const uint32_t lpr   = nc_moe_lpr((stage == 1u ? k_in : n_inter_local) / 32u);
        const uint32_t tiles = rows / (kMoeWaves * (kWave / lpr));          // rows % 32 == 0, rows/block in {8,16,32}
        const uint64_t g     = P * tiles;
        if (g > kMaxGridX - 4096u) return nc_bad(fn, "MoE grid too large");
        const uint32_t gx = nc_avoid_2048(static_cast<uint32_t>(g), kMoeWaves);
        const auto*    w1 = static_cast<const uint4*>(w1_packed_u8.dev_ptr);
        const auto*    w2 = static_cast<const uint4*>(w2_packed_u8.dev_ptr);
        const auto*    s1 = static_cast<const uint8_t*>(w1_scale_u8.dev_ptr);
        const auto*    s2 = static_cast<const uint8_t*>(w2_scale_u8.dev_ptr);
        const auto*    id = static_cast<const int32_t*>(topk_ids_i32.dev_ptr);
        const auto*    xb = static_cast<const uint16_t*>(x_bf16.dev_ptr);
        const uint32_t pp = static_cast<uint32_t>(P);
        if (stage == 1u) {
            if (lpr == 32u) {
                hipLaunchKernelGGL((k_nc_moe_s1<32u>), dim3(gx), dim3(kMoeThreads), 0, st, xb, w1, s1, id, inter, pp,
                                   num_experts, topk, k_in, n_inter_local, tiles, clamp_scale);
            } else if (lpr == 16u) {
                hipLaunchKernelGGL((k_nc_moe_s1<16u>), dim3(gx), dim3(kMoeThreads), 0, st, xb, w1, s1, id, inter, pp,
                                   num_experts, topk, k_in, n_inter_local, tiles, clamp_scale);
            } else {
                hipLaunchKernelGGL((k_nc_moe_s1<8u>), dim3(gx), dim3(kMoeThreads), 0, st, xb, w1, s1, id, inter, pp,
                                   num_experts, topk, k_in, n_inter_local, tiles, clamp_scale);
            }
        } else {
            const uint32_t sp = nc_sparse_w2_mode();
            if (lpr == 32u) {
                nc_launch_s2_t<32u>(sp, gx, st, inter, w2, s2, id, part, pp, num_experts, k_in, n_inter_local, tiles);
            } else if (lpr == 16u) {
                nc_launch_s2_t<16u>(sp, gx, st, inter, w2, s2, id, part, pp, num_experts, k_in, n_inter_local, tiles);
            } else {
                nc_launch_s2_t<8u>(sp, gx, st, inter, w2, s2, id, part, pp, num_experts, k_in, n_inter_local, tiles);
            }
        }
        const Status s = nc_hip(hipGetLastError(), stage == 1u ? "launch_mxfp4_moe_forward(stage1)"
                                                               : "launch_mxfp4_moe_forward(stage2)");
        if (!s.ok()) return s;
    }
    return nc_launch_moe_reduce(st, part, topk_ids_i32, topk_weights_f32, out_bf16, num_tokens, num_experts, topk, k_in,
                                fn);
}

Status launch_mxfp4_moe_small_dedup(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                    DeviceView w1_scale_u8, DeviceView w2_packed_u8, DeviceView w2_scale_u8,
                                    DeviceView topk_ids_i32, DeviceView topk_weights_f32, DeviceView workspace_f32,
                                    DeviceView dedup_scratch_u8, DeviceView out_bf16, uint32_t num_tokens,
                                    uint32_t num_experts, uint32_t topk, uint32_t k_in, uint32_t n_inter_local,
                                    float clamp_scale) {
    constexpr const char* fn = "launch_mxfp4_moe_small_dedup";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_moe_dedup_w5_enabled() || !mxfp4_moe_small_dedup_supported(num_tokens, num_experts, topk) ||
        !dedup_scratch_u8.valid()) {
        return launch_mxfp4_moe_forward(stream, x_bf16, w1_packed_u8, w1_scale_u8, w2_packed_u8, w2_scale_u8,
                                        topk_ids_i32, topk_weights_f32, workspace_f32, out_bf16, num_tokens,
                                        num_experts, topk, k_in, n_inter_local, clamp_scale);
    }
    if (k_in == 0u || k_in % 32u != 0u || k_in > kNcMoeMaxDim) return nc_bad(fn, "k_in must be a multiple of 32 <= 4096");
    if (n_inter_local == 0u || n_inter_local % 32u != 0u || n_inter_local > kNcMoeMaxDim) {
        return nc_bad(fn, "n_inter_local must be a multiple of 32 <= 4096");
    }
    if (!(clamp_scale > 0.0f) || clamp_scale == __builtin_inff()) return nc_bad(fn, "clamp_scale must be finite > 0");
    const uint64_t T = num_tokens, P = T * topk, E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_f32, mxfp4_moe_workspace_bytes(num_tokens, topk, n_inter_local, k_in)) ||
        !nc_holds(dedup_scratch_u8, nc_mxfp4_moe_small_dedup_scratch_bytes(num_tokens, topk)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 4u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(topk_ids_i32, 4u) || !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_f32, 16u) ||
        !nc_aligned(dedup_scratch_u8, 16u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x/ids 4 B, packed weights + workspace + dedup_scratch 16 B) required");
    }

    // Carve dedup metadata scratch: unique_eid | bucket_off | bucket_cnt | pair_list | d_u_count
    uint8_t* base = static_cast<uint8_t*>(dedup_scratch_u8.dev_ptr);
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    uint32_t* unique_eid = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* bucket_off = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* bucket_cnt = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* pair_list  = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* d_u_count  = reinterpret_cast<uint32_t*>(take(16u));

    const hipStream_t st    = nc_stream(stream);
    float*            inter = static_cast<float*>(workspace_f32.dev_ptr);
    float*            part  = inter + P * N;  // 16 B aligned: P * N * 4 % 16 == 0 (N % 32 == 0)
    const uint32_t    pp    = static_cast<uint32_t>(P);
    const uint32_t    max_u = static_cast<uint32_t>(std::min<uint64_t>(P, E));

    hipLaunchKernelGGL(k_nc_moe_small_dedup, dim3(1), dim3(kBkThreads), 0, st,
                       static_cast<const int32_t*>(topk_ids_i32.dev_ptr), pp, num_experts, unique_eid, bucket_off,
                       bucket_cnt, pair_list, d_u_count);
    Status st_err = nc_hip(hipGetLastError(), "launch_mxfp4_moe_small_dedup(bucket)");
    if (!st_err.ok()) return st_err;

    const auto* w1 = static_cast<const uint4*>(w1_packed_u8.dev_ptr);
    const auto* w2 = static_cast<const uint4*>(w2_packed_u8.dev_ptr);
    const auto* s1 = static_cast<const uint8_t*>(w1_scale_u8.dev_ptr);
    const auto* s2 = static_cast<const uint8_t*>(w2_scale_u8.dev_ptr);
    const auto* xb = static_cast<const uint16_t*>(x_bf16.dev_ptr);

    for (uint32_t stage = 1u; stage <= 2u; ++stage) {
        const uint32_t rows  = stage == 1u ? n_inter_local : k_in;
        const uint32_t lpr   = nc_moe_lpr((stage == 1u ? k_in : n_inter_local) / 32u);
        const uint32_t tiles = rows / (kMoeWaves * (kWave / lpr));
        const uint64_t g     = uint64_t(max_u) * tiles;
        if (g > kMaxGridX - 4096u) return nc_bad(fn, "MoE dedup grid too large");
        const uint32_t gx = nc_avoid_2048(static_cast<uint32_t>(g), kMoeWaves);
        if (stage == 1u) {
            if (lpr == 32u) {
                hipLaunchKernelGGL((k_nc_moe_dedup_s1<32u>), dim3(gx), dim3(kMoeThreads), 0, st, xb, w1, s1, unique_eid,
                                   bucket_off, bucket_cnt, pair_list, d_u_count, inter, max_u, topk, k_in,
                                   n_inter_local, tiles, clamp_scale);
            } else if (lpr == 16u) {
                hipLaunchKernelGGL((k_nc_moe_dedup_s1<16u>), dim3(gx), dim3(kMoeThreads), 0, st, xb, w1, s1, unique_eid,
                                   bucket_off, bucket_cnt, pair_list, d_u_count, inter, max_u, topk, k_in,
                                   n_inter_local, tiles, clamp_scale);
            } else {
                hipLaunchKernelGGL((k_nc_moe_dedup_s1<8u>), dim3(gx), dim3(kMoeThreads), 0, st, xb, w1, s1, unique_eid,
                                   bucket_off, bucket_cnt, pair_list, d_u_count, inter, max_u, topk, k_in,
                                   n_inter_local, tiles, clamp_scale);
            }
        } else {
            const uint32_t sp = nc_sparse_w2_mode();
            if (lpr == 32u) {
                nc_launch_dedup_s2_t<32u>(sp, gx, st, inter, w2, s2, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count,
                                          part, max_u, k_in, n_inter_local, tiles);
            } else if (lpr == 16u) {
                nc_launch_dedup_s2_t<16u>(sp, gx, st, inter, w2, s2, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count,
                                          part, max_u, k_in, n_inter_local, tiles);
            } else {
                nc_launch_dedup_s2_t<8u>(sp, gx, st, inter, w2, s2, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count,
                                          part, max_u, k_in, n_inter_local, tiles);
            }
        }
        st_err = nc_hip(hipGetLastError(), stage == 1u ? "launch_mxfp4_moe_small_dedup(stage1)"
                                                       : "launch_mxfp4_moe_small_dedup(stage2)");
        if (!st_err.ok()) return st_err;
    }
    return nc_launch_moe_reduce(st, part, topk_ids_i32, topk_weights_f32, out_bf16, num_tokens, num_experts, topk, k_in,
                                fn);
}

Status launch_mxfp4_moe_forward_grouped(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                        DeviceView w1_scale_u8, DeviceView w2_packed_u8, DeviceView w2_scale_u8,
                                        DeviceView topk_ids_i32, DeviceView topk_weights_f32, DeviceView workspace_u8,
                                        DeviceView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                        uint32_t k_in, uint32_t n_inter_local, float clamp_scale) {
    constexpr const char* fn = "launch_mxfp4_moe_forward_grouped";
    if (num_tokens == 0u) return Status::Ok();
    if (topk == 0u) return nc_bad(fn, "topk must be > 0");
    if (!mxfp4_moe_grouped_supported(num_experts, k_in, n_inter_local)) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(fn) + ": needs 1 <= E <= 512 and k_in, n_inter_local multiples of 128 <= 4096");
    }
    if (!(clamp_scale > 0.0f) || clamp_scale == __builtin_inff()) return nc_bad(fn, "clamp_scale must be finite > 0");
    const uint64_t T = num_tokens, P = T * topk;
    if (P > 0x7FFFFFFFull) return nc_bad(fn, "num_tokens * topk overflows");
    const uint64_t max_tiles = mxfp4_moe_grouped_max_tiles(P, num_experts);
    if (max_tiles > kMaxGridY) return nc_bad(fn, "too many tiles for grid.y (num_tokens * topk too large)");
    const uint64_t E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_u8, mxfp4_moe_grouped_workspace_bytes(num_tokens, topk, n_inter_local, k_in, num_experts)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 16u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(w1_scale_u8, 4u) || !nc_aligned(w2_scale_u8, 4u) || !nc_aligned(topk_ids_i32, 4u) ||
        !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_u8, 256u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x / packed weights 16 B, scales / ids 4 B, workspace 256 B) required");
    }
    // Carve: inter | part | sorted | pair_pos | cnt | offs | scal | tiles (every region 256 B aligned).
    uint8_t* base = static_cast<uint8_t*>(workspace_u8.dev_ptr);
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    float*    inter    = reinterpret_cast<float*>(take(P * N * 4u));
    float*    part     = reinterpret_cast<float*>(take(P * K * 4u));
    uint32_t* sorted   = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* pair_pos = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* cnt      = reinterpret_cast<uint32_t*>(take(E * 4u));
    uint32_t* offs     = reinterpret_cast<uint32_t*>(take((E + 1u) * 4u));
    uint32_t* scal     = reinterpret_cast<uint32_t*>(take(16u));
    uint2*    tiles    = reinterpret_cast<uint2*>(take(max_tiles * 8u));

    const hipStream_t st = nc_stream(stream);
    hipLaunchKernelGGL(k_nc_moe_bucket, dim3(1), dim3(kBkThreads), 0, st,
                       static_cast<const int32_t*>(topk_ids_i32.dev_ptr), static_cast<uint32_t>(P), num_experts, cnt,
                       offs, scal, tiles, pair_pos, sorted);
    Status s = nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped(bucket)");
    if (!s.ok()) return s;

    detail::NcMoeGroupedArgs a;
    a.stream      = st;
    a.x           = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    a.w1          = static_cast<const uint8_t*>(w1_packed_u8.dev_ptr);
    a.s1          = static_cast<const uint8_t*>(w1_scale_u8.dev_ptr);
    a.w2          = static_cast<const uint8_t*>(w2_packed_u8.dev_ptr);
    a.s2          = static_cast<const uint8_t*>(w2_scale_u8.dev_ptr);
    a.cnt         = cnt;
    a.offs        = offs;
    a.sorted      = sorted;
    a.tiles       = tiles;
    a.scal        = scal;
    a.inter       = inter;
    a.part        = part;
    a.topk        = topk;
    a.k_in        = k_in;
    a.n_inter     = n_inter_local;
    a.max_tiles   = static_cast<uint32_t>(max_tiles);
    a.clamp_scale = clamp_scale;
    s             = detail::nc_moe_grouped_wmma_run(a);
    if (!s.ok()) return s;
    return nc_launch_moe_reduce(st, part, topk_ids_i32, topk_weights_f32, out_bf16, num_tokens, num_experts, topk, k_in,
                                fn);
}

Status launch_dsa_kv_cache_write(HipStream& stream, DeviceView k_bf16, DeviceView v_bf16, DeviceView idx_k_bf16,
                                 DeviceView k_slab, DeviceView v_slab, DeviceView idx_k_slab, DeviceView page_table_i32,
                                 DeviceView tok_slot_i32, DeviceView tok_pos_i32, uint32_t num_tokens,
                                 uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t kv_head_dim,
                                 uint32_t idx_head_dim, DeviceView k_scale_f32, DeviceView v_scale_f32,
                                 DeviceView idx_k_scale_f32) {
    constexpr const char* fn = "launch_dsa_kv_cache_write";
    if (num_tokens == 0u) return Status::Ok();
    if (max_pages_per_slot == 0u || page_tokens == 0u || kv_head_dim == 0u || idx_head_dim == 0u) {
        return nc_bad(fn, "max_pages_per_slot, page_tokens, kv_head_dim, idx_head_dim must be > 0");
    }
    if (num_tokens > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    const uint64_t T = num_tokens;
    if (!nc_holds(k_bf16, T * kv_head_dim * 2u) || !nc_holds(v_bf16, T * kv_head_dim * 2u) ||
        !nc_holds(idx_k_bf16, T * idx_head_dim * 2u) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u)) {
        return nc_bad(fn, "views too small");
    }
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid() || idx_k_scale_f32.valid();
    if (fp8) {
        if (!k_scale_f32.valid() || !v_scale_f32.valid() || !idx_k_scale_f32.valid()) {
            return nc_bad(fn, "FP8 KV needs all three scale views (K, V, indexer K)");
        }
        if (kv_head_dim % 8u != 0u || idx_head_dim % 8u != 0u) return nc_bad(fn, "FP8 KV needs dims % 8 == 0");
        const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
        const uint32_t num_pages = std::min(nc_num_pages_fp8(k_slab, k_scale_f32, page_tokens, kv_head_dim),
                                            std::min(nc_num_pages_fp8(v_slab, v_scale_f32, page_tokens, kv_head_dim),
                                                     nc_num_pages_fp8(idx_k_slab, idx_k_scale_f32, page_tokens,
                                                                      idx_head_dim)));
        if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
        if (!nc_aligned(k_bf16, 16u) || !nc_aligned(v_bf16, 16u) || !nc_aligned(idx_k_bf16, 16u) ||
            !nc_aligned(k_slab, 8u) || !nc_aligned(v_slab, 8u) || !nc_aligned(idx_k_slab, 8u) ||
            !nc_aligned(k_scale_f32, 4u) || !nc_aligned(v_scale_f32, 4u) || !nc_aligned(idx_k_scale_f32, 4u) ||
            !nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u)) {
            return nc_bad(fn, "alignment (k / v / ik 16 B, FP8 slabs 8 B, scales / I32 4 B) required");
        }
        hipLaunchKernelGGL(k_nc_kv_write_fp8, dim3(num_tokens), dim3(kKv8Threads), 0, nc_stream(stream),
                           static_cast<const uint16_t*>(k_bf16.dev_ptr), static_cast<const uint16_t*>(v_bf16.dev_ptr),
                           static_cast<const uint16_t*>(idx_k_bf16.dev_ptr), static_cast<uint8_t*>(k_slab.dev_ptr),
                           static_cast<uint8_t*>(v_slab.dev_ptr), static_cast<uint8_t*>(idx_k_slab.dev_ptr),
                           static_cast<float*>(k_scale_f32.dev_ptr), static_cast<float*>(v_scale_f32.dev_ptr),
                           static_cast<float*>(idx_k_scale_f32.dev_ptr), static_cast<const int32_t*>(page_table_i32.dev_ptr),
                           static_cast<const int32_t*>(tok_slot_i32.dev_ptr), static_cast<const int32_t*>(tok_pos_i32.dev_ptr),
                           max_pages_per_slot, page_tokens, kv_head_dim, idx_head_dim, num_pages, num_slots);
        return nc_hip(hipGetLastError(), fn);
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t np_k      = nc_num_pages(k_slab, page_tokens, kv_head_dim);
    const uint32_t np_v      = nc_num_pages(v_slab, page_tokens, kv_head_dim);
    const uint32_t np_i      = nc_num_pages(idx_k_slab, page_tokens, idx_head_dim);
    const uint32_t num_pages = std::min(np_k, std::min(np_v, np_i));
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
    if (!nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u)) {
        return nc_bad(fn, "4 B alignment required for I32 views");
    }
    const bool vec = kv_head_dim % 8u == 0u && idx_head_dim % 8u == 0u && nc_aligned(k_bf16, 16u) &&
                     nc_aligned(v_bf16, 16u) && nc_aligned(idx_k_bf16, 16u) && nc_aligned(k_slab, 16u) &&
                     nc_aligned(v_slab, 16u) && nc_aligned(idx_k_slab, 16u);
    hipLaunchKernelGGL(k_nc_kv_write, dim3(num_tokens), dim3(kKvThreads), 0, nc_stream(stream),
                       static_cast<const uint16_t*>(k_bf16.dev_ptr), static_cast<const uint16_t*>(v_bf16.dev_ptr),
                       static_cast<const uint16_t*>(idx_k_bf16.dev_ptr), static_cast<uint16_t*>(k_slab.dev_ptr),
                       static_cast<uint16_t*>(v_slab.dev_ptr), static_cast<uint16_t*>(idx_k_slab.dev_ptr),
                       static_cast<const int32_t*>(page_table_i32.dev_ptr), static_cast<const int32_t*>(tok_slot_i32.dev_ptr),
                       static_cast<const int32_t*>(tok_pos_i32.dev_ptr), max_pages_per_slot, page_tokens, kv_head_dim,
                       idx_head_dim, num_pages, num_slots, vec ? 1u : 0u);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_dsa_indexer_topk(HipStream& stream, DeviceView q_idx_bf16, DeviceView w_idx_bf16, DeviceView idx_k_slab,
                               DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                               DeviceView scores_scratch_f32, uint32_t scores_stride, DeviceView out_topk_pos_i32,
                               uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                               uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk, float weights_scale,
                               DeviceView idx_k_scale_f32) {
    constexpr const char* fn = "launch_dsa_indexer_topk";
    const bool            fp8 = idx_k_scale_f32.valid();
    if (num_tokens == 0u) return Status::Ok();
    if (idx_n_heads == 0u || idx_n_heads > kNcIdxMaxHeads) return nc_bad(fn, "idx_n_heads must be in [1, 8]");
    if (idx_head_dim == 0u || idx_head_dim % 8u != 0u || idx_head_dim > kNcIdxMaxHeadDim) {
        return nc_bad(fn, "idx_head_dim must be a multiple of 8 <= 256");
    }
    if (topk == 0u || scores_stride == 0u || max_pages_per_slot == 0u || page_tokens == 0u) {
        return nc_bad(fn, "topk, scores_stride, max_pages_per_slot, page_tokens must be > 0");
    }
    if (num_tokens > kMaxGridX - 4096u) return nc_bad(fn, "num_tokens too large");
    const uint64_t jtiles = (uint64_t(scores_stride) + kIdxThreads - 1u) / kIdxThreads;
    if (jtiles > kMaxGridY) return nc_bad(fn, "scores_stride too large (> 65535 * 256)");
    const uint64_t T = num_tokens;
    if (!nc_holds(q_idx_bf16, T * idx_n_heads * idx_head_dim * 2u) || !nc_holds(w_idx_bf16, T * idx_n_heads * 2u) ||
        !nc_holds(tok_slot_i32, T * 4u) || !nc_holds(tok_pos_i32, T * 4u) ||
        !nc_holds(scores_scratch_f32, T * scores_stride * 4u) || !nc_holds(out_topk_pos_i32, T * topk * 4u)) {
        return nc_bad(fn, "views too small");
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages = fp8 ? nc_num_pages_fp8(idx_k_slab, idx_k_scale_f32, page_tokens, idx_head_dim)
                                   : nc_num_pages(idx_k_slab, page_tokens, idx_head_dim);
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / idx_k_slab smaller than one slot / page");
    if (!nc_aligned(q_idx_bf16, 2u) || !nc_aligned(w_idx_bf16, 2u) || !nc_aligned(idx_k_slab, fp8 ? 8u : 16u) ||
        !nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u) ||
        !nc_aligned(scores_scratch_f32, 4u) || !nc_aligned(out_topk_pos_i32, 4u) ||
        (fp8 && !nc_aligned(idx_k_scale_f32, 4u))) {
        return nc_bad(fn, "alignment (idx_k_slab 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }
    const hipStream_t st = nc_stream(stream);
    const dim3        grid(num_tokens, static_cast<uint32_t>(jtiles));
    const auto*       qp = static_cast<const uint16_t*>(q_idx_bf16.dev_ptr);
    const auto*       wp = static_cast<const uint16_t*>(w_idx_bf16.dev_ptr);
    const auto*       sc = fp8 ? static_cast<const float*>(idx_k_scale_f32.dev_ptr) : nullptr;
    const auto*       pt = static_cast<const int32_t*>(page_table_i32.dev_ptr);
    const auto*       ts = static_cast<const int32_t*>(tok_slot_i32.dev_ptr);
    const auto*       tp = static_cast<const int32_t*>(tok_pos_i32.dev_ptr);
    auto*             so = static_cast<float*>(scores_scratch_f32.dev_ptr);
    if (fp8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_idx_scores<true>), grid, dim3(kIdxThreads), 0, st, qp, wp,
                           idx_k_slab.dev_ptr, sc, pt, ts, tp, so, scores_stride, max_pages_per_slot, page_tokens,
                           idx_n_heads, idx_head_dim, topk, weights_scale, num_pages, num_slots);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_idx_scores<false>), grid, dim3(kIdxThreads), 0, st, qp, wp,
                           idx_k_slab.dev_ptr, sc, pt, ts, tp, so, scores_stride, max_pages_per_slot, page_tokens,
                           idx_n_heads, idx_head_dim, topk, weights_scale, num_pages, num_slots);
    }
    const Status s = nc_hip(hipGetLastError(), "launch_dsa_indexer_topk(scores)");
    if (!s.ok()) return s;
    return nc_launch_dsa_select_impl(st, static_cast<const float*>(scores_scratch_f32.dev_ptr),
                                     static_cast<const int32_t*>(tok_slot_i32.dev_ptr),
                                     static_cast<const int32_t*>(tok_pos_i32.dev_ptr),
                                     static_cast<int32_t*>(out_topk_pos_i32.dev_ptr), num_tokens, scores_stride, topk,
                                     num_slots, nc_dsa_cutoff_1pass_enabled(), "launch_dsa_indexer_topk(select)");
}

Status launch_dsa_indexer_select(HipStream& stream, DeviceView scores_scratch_f32, DeviceView tok_slot_i32,
                                 DeviceView tok_pos_i32, DeviceView out_topk_pos_i32, uint32_t num_tokens,
                                 uint32_t scores_stride, uint32_t topk, uint32_t num_slots, bool use_1pass) {
    constexpr const char* fn = "launch_dsa_indexer_select";
    if (num_tokens == 0u) return Status::Ok();
    if (topk == 0u || scores_stride == 0u || num_slots == 0u) {
        return nc_bad(fn, "topk, scores_stride, num_slots must be > 0");
    }
    if (num_tokens > kMaxGridX - 4096u) return nc_bad(fn, "num_tokens too large");
    const uint64_t T = num_tokens;
    if (!nc_holds(scores_scratch_f32, T * scores_stride * 4u) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u) || !nc_holds(out_topk_pos_i32, T * topk * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(scores_scratch_f32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u) ||
        !nc_aligned(out_topk_pos_i32, 4u)) {
        return nc_bad(fn, "4 B alignment required");
    }
    return nc_launch_dsa_select_impl(nc_stream(stream), static_cast<const float*>(scores_scratch_f32.dev_ptr),
                                     static_cast<const int32_t*>(tok_slot_i32.dev_ptr),
                                     static_cast<const int32_t*>(tok_pos_i32.dev_ptr),
                                     static_cast<int32_t*>(out_topk_pos_i32.dev_ptr), num_tokens, scores_stride, topk,
                                     num_slots, use_1pass, fn);
}

Status launch_dsa_sparse_mqa(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                             DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                             DeviceView topk_pos_i32, DeviceView out_bf16, uint32_t num_tokens,
                             uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                             uint32_t kv_head_dim, uint32_t topk, float attn_scale, DeviceView k_scale_f32,
                             DeviceView v_scale_f32, DeviceView splitk_scratch_f32) {
    if (splitk_scratch_f32.valid() && num_tokens > 0u && num_tokens <= kNcMqaSplitkMaxTokens &&
        nc_mqa_splitk_w5_enabled()) {
        return launch_dsa_sparse_mqa_splitk(stream, q_bf16, k_slab, v_slab, page_table_i32, tok_slot_i32, tok_pos_i32,
                                            topk_pos_i32, splitk_scratch_f32, out_bf16, num_tokens, max_pages_per_slot,
                                            page_tokens, num_q_heads_local, kv_head_dim, topk, attn_scale, k_scale_f32,
                                            v_scale_f32);
    }
    return nc_launch_dsa_mqa_legacy(stream, q_bf16, k_slab, v_slab, page_table_i32, tok_slot_i32, tok_pos_i32,
                                    topk_pos_i32, out_bf16, num_tokens, max_pages_per_slot, page_tokens,
                                    num_q_heads_local, kv_head_dim, topk, attn_scale, k_scale_f32, v_scale_f32,
                                    "launch_dsa_sparse_mqa");
}

Status launch_dsa_sparse_mqa_splitk(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                                    DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                                    DeviceView topk_pos_i32, DeviceView scratch_f32, DeviceView out_bf16,
                                    uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                    uint32_t num_q_heads_local, uint32_t kv_head_dim, uint32_t topk, float attn_scale,
                                    DeviceView k_scale_f32, DeviceView v_scale_f32) {
    constexpr const char* fn = "launch_dsa_sparse_mqa_splitk";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_mqa_splitk_w5_enabled() || num_tokens > kNcMqaSplitkMaxTokens || !scratch_f32.valid()) {
        return nc_launch_dsa_mqa_legacy(stream, q_bf16, k_slab, v_slab, page_table_i32, tok_slot_i32, tok_pos_i32,
                                        topk_pos_i32, out_bf16, num_tokens, max_pages_per_slot, page_tokens,
                                        num_q_heads_local, kv_head_dim, topk, attn_scale, k_scale_f32, v_scale_f32, fn);
    }
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid();
    if (fp8 && (!k_scale_f32.valid() || !v_scale_f32.valid())) return nc_bad(fn, "FP8 KV needs both K and V scales");
    if (kv_head_dim != 128u && kv_head_dim != 256u) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": kv_head_dim must be 128 or 256");
    }
    if (num_q_heads_local == 0u || num_q_heads_local > kMaxGridY) return nc_bad(fn, "num_q_heads_local out of range");
    if (max_pages_per_slot == 0u || page_tokens == 0u) return nc_bad(fn, "max_pages_per_slot, page_tokens must be > 0");
    const uint64_t T      = num_tokens;
    const uint64_t qbytes = T * num_q_heads_local * kv_head_dim * 2u;
    const uint64_t sbytes = nc_dsa_mqa_splitk_scratch_bytes(num_tokens, num_q_heads_local, kv_head_dim);
    if (!nc_holds(q_bf16, qbytes) || !nc_holds(out_bf16, qbytes) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u) || !nc_holds(scratch_f32, sbytes)) {
        return nc_bad(fn, "views too small");
    }
    const bool sparse = topk_pos_i32.valid();
    if (sparse) {
        if (topk == 0u) return nc_bad(fn, "topk must be > 0 when topk_pos_i32 is given");
        if (topk_pos_i32.size < T * topk * 4u || !nc_aligned(topk_pos_i32, 4u)) return nc_bad(fn, "topk_pos_i32 too small");
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages =
        fp8 ? std::min(nc_num_pages_fp8(k_slab, k_scale_f32, page_tokens, kv_head_dim),
                       nc_num_pages_fp8(v_slab, v_scale_f32, page_tokens, kv_head_dim))
            : std::min(nc_num_pages(k_slab, page_tokens, kv_head_dim), nc_num_pages(v_slab, page_tokens, kv_head_dim));
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
    const uintptr_t kv_al = fp8 ? 8u : 16u;
    if (!nc_aligned(q_bf16, 16u) || !nc_aligned(k_slab, kv_al) || !nc_aligned(v_slab, kv_al) ||
        !nc_aligned(out_bf16, 2u) || !nc_aligned(scratch_f32, 16u) || !nc_aligned(page_table_i32, 4u) ||
        !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u) ||
        (fp8 && (!nc_aligned(k_scale_f32, 4u) || !nc_aligned(v_scale_f32, 4u)))) {
        return nc_bad(fn, "alignment (q/scratch 16 B, k/v 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }

    // Heads per block: amortize K/V reads over up to 4 heads while keeping >= 64 CTAs (all 64 gfx1201 CUs active).
    // kHG never alters the FP32 arithmetic of any head -> rows_exact holds across all T = 1..16.
    uint32_t hg = 1u;
    for (uint32_t cand : {4u, 2u}) {
        if (num_q_heads_local % cand == 0u &&
            T * (num_q_heads_local / cand) * uint64_t(kNcMqaSplitkSplits) >= 64u) {
            hg = cand;
            break;
        }
    }
    const hipStream_t st    = nc_stream(stream);
    const int32_t*    tk    = sparse ? static_cast<const int32_t*>(topk_pos_i32.dev_ptr) : nullptr;
    const NcKvArgs    kv{k_slab.dev_ptr, v_slab.dev_ptr, fp8 ? static_cast<const float*>(k_scale_f32.dev_ptr) : nullptr,
                      fp8 ? static_cast<const float*>(v_scale_f32.dev_ptr) : nullptr};
    const uint64_t    slots = T * num_q_heads_local * kNcMqaSplitkSplits;
    uint8_t*          sbase = static_cast<uint8_t*>(scratch_f32.dev_ptr);
    auto              take  = [&](uint64_t bytes) {
        uint8_t* p = sbase;
        sbase += nc_moe_align256(bytes);
        return p;
    };
    float* partial_o = reinterpret_cast<float*>(take(slots * kv_head_dim * 4u));
    float* partial_m = reinterpret_cast<float*>(take(slots * 4u));
    float* partial_l = reinterpret_cast<float*>(take(slots * 4u));

#define NC_MQA_SPLITK(DPL, F8)                                                                                           \
    return nc_launch_mqa_splitk_hg<DPL, F8>(hg, st, num_tokens, num_q_heads_local, q_bf16, kv, page_table_i32,           \
                                            tok_slot_i32, tok_pos_i32, tk, partial_o, partial_m, partial_l, out_bf16,    \
                                            max_pages_per_slot, page_tokens, topk, attn_scale, num_pages, num_slots)
    if (kv_head_dim == 256u) {
        if (fp8) NC_MQA_SPLITK(8u, true);
        NC_MQA_SPLITK(8u, false);
    }
    if (fp8) NC_MQA_SPLITK(4u, true);
    NC_MQA_SPLITK(4u, false);
#undef NC_MQA_SPLITK
}

} // namespace magneto::nemochonk
