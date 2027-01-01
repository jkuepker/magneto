// models/muse_glimmer/kernels/mg_prefill_wmma.hip — Muse-Glimmer-1.5-30B-NVFP4 gfx1201 fast-math
// BF16 WMMA prefill kernels (`*_wmma*.hip` -> `-O3 -ffast-math -ffp-contract=fast`, PRIV=0, VSP=0, SSP=0).
//
// 1. `mg_nvfp4_prefill_wmma_kernel`: BM=64 x BN=64 x BK=64 fused NVFP4 -> BF16 WMMA prefill GEMM
//    (4 waves = 128 threads, 2x2 WMMA subtiles/wave, zero VRAM dequantization round-trip).
// 2. `mg_gqa_prefill_wmma_dh128_kernel`: BM=64 x BN=32 x Dh=128 online-softmax BF16 WMMA FlashAttention
//    with causal + sliding-window mask, finite `-1e30f` sentinel (NaN-free under `-ffast-math`),
//    register-resident softmax & P fragments, and fused `sigmoid(gate)` epilogue.

#include "mg_prefill_wmma.hpp"

#include "mg_c2r2_plan.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace magneto::muse_glimmer {
namespace {

using kernels::bf2f;
using kernels::f2bf_rne;
using kernels::fp8_e4m3_to_f32;

typedef __bf16 mgp_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  mgp_v2f32  __attribute__((ext_vector_type(2)));
typedef float  mgp_v8f32  __attribute__((ext_vector_type(8)));

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ mgp_v8bf16 mgp_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(mgp_v8bf16, x);
}

__device__ __forceinline__ mgp_v8f32 mgp_wmma_bf16_16x16x16(mgp_v8bf16 a, mgp_v8bf16 b, mgp_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ void mgp_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint16_t mgp_f32_to_bf16_finite(float x) {
    uint32_t bits = __float_as_uint(x);
    bits += 0x00007FFFu + ((bits >> 16u) & 1u);
    return static_cast<uint16_t>(bits >> 16u);
}

__device__ __forceinline__ uint32_t mgp_pack_bf16x2_finite(float lo, float hi) {
    return static_cast<uint32_t>(mgp_f32_to_bf16_finite(lo)) |
           (static_cast<uint32_t>(mgp_f32_to_bf16_finite(hi)) << 16u);
}

__device__ __forceinline__ uint32_t mgp_pack_bf16x2_exact(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ float2 mgp_fp8x2_to_f32x2_hw(uint32_t pair) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const mgp_v2f32 v = __builtin_amdgcn_cvt_pk_f32_fp8(pair, false);
    return make_float2(v[0], v[1]);
#else
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>((pair >> 8) & 0xFFu)));
#endif
}

// Exact 0-bit-loss decode of 8 NVFP4 nibbles (uint32) * E4M3 scale -> 8 BF16 (uint4) for gfx1201 WMMA.
__device__ __forceinline__ uint4 mgp_wmma_nv_decode8_to_u4_bf16(uint32_t w_u32, float sc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t sel_e = w_u32 & 0x07070707u;
    const uint32_t sgn_e = (w_u32 & 0x08080808u) << 4;
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_e) | sgn_e;

    const uint32_t w_odd = w_u32 >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_o) | sgn_o;

    const uint32_t p0 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x05010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x07030602u);

    const mgp_v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, false);
    const uint32_t  b0 = mgp_pack_bf16x2_exact(a0[0] * sc, a0[1] * sc);
    const mgp_v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, true);
    const uint32_t  b1 = mgp_pack_bf16x2_exact(a1[0] * sc, a1[1] * sc);
    const mgp_v2f32 a2 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, false);
    const uint32_t  b2 = mgp_pack_bf16x2_exact(a2[0] * sc, a2[1] * sc);
    const mgp_v2f32 a3 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, true);
    const uint32_t  b3 = mgp_pack_bf16x2_exact(a3[0] * sc, a3[1] * sc);
    return make_uint4(b0, b1, b2, b3);
#else
    float4 wa, wb;
    kernels::nv_unpack8_f4(w_u32, wa, wb);
    return make_uint4(
        mgp_pack_bf16x2_exact(wa.x * sc, wa.y * sc),
        mgp_pack_bf16x2_exact(wa.z * sc, wa.w * sc),
        mgp_pack_bf16x2_exact(wb.x * sc, wb.y * sc),
        mgp_pack_bf16x2_exact(wb.z * sc, wb.w * sc));
#endif
}

__device__ __forceinline__ uint4 mgp_load_u4_bytes(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    uint4 v;
    v.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
          (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    v.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
          (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
    v.z = static_cast<uint32_t>(p[8]) | (static_cast<uint32_t>(p[9]) << 8) |
          (static_cast<uint32_t>(p[10]) << 16) | (static_cast<uint32_t>(p[11]) << 24);
    v.w = static_cast<uint32_t>(p[12]) | (static_cast<uint32_t>(p[13]) << 8) |
          (static_cast<uint32_t>(p[14]) << 16) | (static_cast<uint32_t>(p[15]) << 24);
    return v;
}

__device__ __forceinline__ uint4 mgp_load_bf8(const uint16_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    return make_uint4(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16),
        static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16),
        static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 16),
        static_cast<uint32_t>(p[6]) | (static_cast<uint32_t>(p[7]) << 16));
}

__device__ __forceinline__ void mgp_store_row8(void* out_buf, uint32_t row_m, uint32_t col0,
                                               uint32_t out_n, bool out_is_f32, float scale,
                                               mgp_v8f32 acc) {
    if (col0 >= out_n) return;
    float vals[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[j] * scale;

    if (out_is_f32) {
        float* dst = static_cast<float*>(out_buf) + static_cast<size_t>(row_m) * out_n + col0;
        if (col0 + 8u <= out_n && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
            auto* d4 = reinterpret_cast<float4*>(dst);
            d4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            d4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < out_n) dst[j] = vals[j];
            }
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(out_buf) + static_cast<size_t>(row_m) * out_n + col0;
        if (col0 + 8u <= out_n && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                mgp_pack_bf16x2_finite(vals[0], vals[1]), mgp_pack_bf16x2_finite(vals[2], vals[3]),
                mgp_pack_bf16x2_finite(vals[4], vals[5]), mgp_pack_bf16x2_finite(vals[6], vals[7]));
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < out_n) dst[j] = f2bf_rne(vals[j]);
            }
        }
    }
}

// ============================================================================
// 1. Fused NVFP4 -> BF16 WMMA Prefill GEMM (`BM=128, BN=64, BK=64`, 4 waves, 4x2 subtiles/wave)
// ============================================================================
// Each wave owns 64 M rows x 32 N cols (8 WMMA tiles per K=16 step), amortizing each NVFP4 weight
// decode across 4 M-subtiles (2x higher WMMA/VALU ratio, zero VRAM dequantization round-trip, PRIV=0).
__global__ __launch_bounds__(128) void mg_nvfp4_prefill_wmma_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool x_a16, bool w_a16) {
    const uint32_t n_blk = blockIdx.x * 64u;
    const uint32_t m_blk = blockIdx.y * 128u;
    if (n_blk >= out_n || m_blk >= rows_m) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t wm    = wave >> 1; // 0..1 (64 M rows/wave)
    const uint32_t wn    = wave & 1u; // 0..1 (32 N cols/wave)

    const uint32_t nb16  = in_k >> 4;
    const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;

    alignas(16) __shared__ uint4    s_x[128][8]; // XOR-swizzled [128 M][64 K as 8 x uint4] = 16 KiB
    alignas(16) __shared__ uint4    s_w[64][2];  // [64 N][64 K as 2 x uint4 packed NVFP4]  =  2 KiB
    alignas(4)  __shared__ uint32_t s_s[64];     // [64 N][4 x E4M3 scales]                 = 256 B

    mgp_v8f32 acc00 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc01 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc10 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc11 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc20 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc21 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc30 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mgp_v8f32 acc31 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t x_r0  = tid >> 3;  // 0..15
    const uint32_t x_c   = tid & 7u;  // 0..7 (each = 8 BF16s)
    const uint32_t w_n   = tid >> 1;  // 0..63
    const uint32_t w_c   = tid & 1u;  // 0..1 (each = 16 bytes = 32 nibbles)
    const uint32_t n_gl  = (n_blk + w_n < out_n) ? (n_blk + w_n) : (out_n - 1u);
    const uint8_t* w_row = weight + static_cast<uint64_t>(n_gl) * row_w;

    const uint32_t s_n   = (n_blk + tid < out_n) ? (n_blk + tid) : (out_n - 1u);
    const uint8_t* s_row = block_scale + static_cast<uint64_t>(s_n) * nb16;

    const uint32_t m_w0 = wm * 64u + l_idx;
    const uint32_t m_w1 = wm * 64u + 16u + l_idx;
    const uint32_t m_w2 = wm * 64u + 32u + l_idx;
    const uint32_t m_w3 = wm * 64u + 48u + l_idx;
    const uint32_t n_w0 = wn * 32u + l_idx;
    const uint32_t n_w1 = wn * 32u + 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < in_k; k0 += 64u) {
        // 1. Load 128 x 64 BF16 activation tile into XOR-swizzled LDS (8 uint4s/thread).
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t rl = x_r0 + i * 16u;
            const uint32_t mg = m_blk + rl;
            const uint32_t kc = k0 + x_c * 8u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (mg < rows_m && kc + 8u <= in_k) {
                xv = mgp_load_bf8(x + static_cast<size_t>(mg) * in_k + kc, x_a16);
            }
            s_x[rl][x_c ^ (rl & 7u)] = xv;
        }

        // 2. Load 64 x 64 NVFP4 weight tile (1 uint4/thread).
        const uint32_t kwc = k0 + w_c * 32u;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (kwc + 32u <= in_k) {
            wv = mgp_load_u4_bytes(w_row + (kwc >> 1), w_a16);
        } else if (kwc + 16u <= in_k) {
            const uint8_t* p = w_row + (kwc >> 1);
            wv.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            wv.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                   (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
        }
        s_w[w_n][w_c] = wv;

        // 3. Load 64 x 4 E4M3 block scales.
        if (tid < 64u) {
            const uint32_t sb = k0 >> 4;
            uint32_t sw = 0u;
            if (sb + 4u <= nb16) {
                const uint8_t* p = s_row + sb;
                sw = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (sb + j < nb16) sw |= static_cast<uint32_t>(s_row[sb + j]) << (j * 8u);
                }
            }
            s_s[tid] = sw;
        }
        mgp_lds_barrier();

        // 4. Decode 2 N-subtiles once per ks and execute 4x2 = 8 hardware BF16 WMMAs.
        const uint32_t sw0   = s_s[n_w0];
        const uint32_t sw1   = s_s[n_w1];
        const float2   s0_01 = mgp_fp8x2_to_f32x2_hw(sw0 & 0xFFFFu);
        const float2   s0_23 = mgp_fp8x2_to_f32x2_hw(sw0 >> 16);
        const float2   s1_01 = mgp_fp8x2_to_f32x2_hw(sw1 & 0xFFFFu);
        const float2   s1_23 = mgp_fp8x2_to_f32x2_hw(sw1 >> 16);
        const float    sc0[4] = {s0_01.x, s0_01.y, s0_23.x, s0_23.y};
        const float    sc1[4] = {s1_01.x, s1_01.y, s1_23.x, s1_23.y};

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(&s_w[n_w0][ks >> 1]);
            const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(&s_w[n_w1][ks >> 1]);
            const uint32_t  wu0 = wp0[(ks & 1u) * 2u + h_hlf];
            const uint32_t  wu1 = wp1[(ks & 1u) * 2u + h_hlf];
            const mgp_v8bf16 wf0 = mgp_u4_to_v8bf16(mgp_wmma_nv_decode8_to_u4_bf16(wu0, sc0[ks]));
            const mgp_v8bf16 wf1 = mgp_u4_to_v8bf16(mgp_wmma_nv_decode8_to_u4_bf16(wu1, sc1[ks]));

            const uint32_t   xc  = ks * 2u + h_hlf;
            const mgp_v8bf16 xf0 = mgp_u4_to_v8bf16(s_x[m_w0][xc ^ (m_w0 & 7u)]);
            const mgp_v8bf16 xf1 = mgp_u4_to_v8bf16(s_x[m_w1][xc ^ (m_w1 & 7u)]);
            const mgp_v8bf16 xf2 = mgp_u4_to_v8bf16(s_x[m_w2][xc ^ (m_w2 & 7u)]);
            const mgp_v8bf16 xf3 = mgp_u4_to_v8bf16(s_x[m_w3][xc ^ (m_w3 & 7u)]);

            acc00 = mgp_wmma_bf16_16x16x16(wf0, xf0, acc00);
            acc01 = mgp_wmma_bf16_16x16x16(wf1, xf0, acc01);
            acc10 = mgp_wmma_bf16_16x16x16(wf0, xf1, acc10);
            acc11 = mgp_wmma_bf16_16x16x16(wf1, xf1, acc11);
            acc20 = mgp_wmma_bf16_16x16x16(wf0, xf2, acc20);
            acc21 = mgp_wmma_bf16_16x16x16(wf1, xf2, acc21);
            acc30 = mgp_wmma_bf16_16x16x16(wf0, xf3, acc30);
            acc31 = mgp_wmma_bf16_16x16x16(wf1, xf3, acc31);
        }
        mgp_lds_barrier();
    }

    const uint32_t col0 = n_blk + wn * 32u + h_hlf * 8u;
    const uint32_t col1 = col0 + 16u;
    if (m_blk + m_w0 < rows_m) {
        mgp_store_row8(out_buf, m_blk + m_w0, col0, out_n, out_is_f32, weight_scale_2, acc00);
        mgp_store_row8(out_buf, m_blk + m_w0, col1, out_n, out_is_f32, weight_scale_2, acc01);
    }
    if (m_blk + m_w1 < rows_m) {
        mgp_store_row8(out_buf, m_blk + m_w1, col0, out_n, out_is_f32, weight_scale_2, acc10);
        mgp_store_row8(out_buf, m_blk + m_w1, col1, out_n, out_is_f32, weight_scale_2, acc11);
    }
    if (m_blk + m_w2 < rows_m) {
        mgp_store_row8(out_buf, m_blk + m_w2, col0, out_n, out_is_f32, weight_scale_2, acc20);
        mgp_store_row8(out_buf, m_blk + m_w2, col1, out_n, out_is_f32, weight_scale_2, acc21);
    }
    if (m_blk + m_w3 < rows_m) {
        mgp_store_row8(out_buf, m_blk + m_w3, col0, out_n, out_is_f32, weight_scale_2, acc30);
        mgp_store_row8(out_buf, m_blk + m_w3, col1, out_n, out_is_f32, weight_scale_2, acc31);
    }
}

// ============================================================================
// 2. Online-Softmax BF16 WMMA FlashAttention Prefill (`BM=64, BN=32, Dh=128`)
// ============================================================================
// kHg heads of one KV group per workgroup, 4 waves per head: each wave owns 16 query rows x 128 dims (`Q` & `O` resident in
// registers). All waves read the same 32-key K / V tile, so kHg = 4 ([C2R2], 512 threads) does one K / V load and transpose
// for 4 heads in the same LDS. The per-row tile sequence and arithmetic do not depend on kHg.
// `s_k[32][136]` (8.7 KiB) + `s_vt[128][40]` (10.2 KiB) = 18.9 KiB LDS -> high occupancy, PRIV=0.
// Softmax & P fragments stay 100% in registers using 1 `__shfl_xor(..., 16, 32)` per row.
template <uint32_t kHg>
__global__ __launch_bounds__(kHg * 128u) void mg_gqa_prefill_wmma_dh128_kernel(
    const uint16_t* __restrict__ q_buf, const uint16_t* __restrict__ gate_buf,
    const uint16_t* __restrict__ k_step, const uint16_t* __restrict__ v_step,
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ out_buf, uint32_t rows, uint32_t num_heads, uint32_t num_kv_heads,
    uint32_t pos0, uint32_t cache_cap, uint32_t sliding_window, bool is_full) {
    constexpr uint32_t kDh = 128u;
    static_assert(kHg == 1u || kHg == 4u);
    const uint32_t h0    = blockIdx.x * kHg;
    const uint32_t q_blk = blockIdx.y * 64u;
    if (h0 >= num_heads || q_blk >= rows) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;

    const uint32_t h      = h0 + (wave >> 2);
    const bool     h_ok   = (h < num_heads);
    const uint32_t kvh    = h0 / (num_heads / num_kv_heads);  // the launcher guarantees one KV head per group
    const size_t   kv_dim = static_cast<size_t>(num_kv_heads) * kDh;
    const float    scale  = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

    const uint32_t q_r     = q_blk + (wave & 3u) * 16u + l_idx;
    const bool     q_valid = h_ok && (q_r < rows);
    const uint32_t q_pos   = pos0 + q_r;
    const size_t   q_base  = (static_cast<size_t>(q_valid ? q_r : 0u) * num_heads + (h_ok ? h : h0)) * kDh;

    // Load Q fragment for this wave's 16 query rows into registers (8 x uint4 = 32 VGPRs).
    mgp_v8bf16 q_frag[8];
    #pragma unroll
    for (uint32_t ds = 0u; ds < 8u; ++ds) {
        const uint4 qv = q_valid
                             ? *reinterpret_cast<const uint4*>(q_buf + q_base + ds * 16u + h_hlf * 8u)
                             : make_uint4(0u, 0u, 0u, 0u);
        q_frag[ds] = mgp_u4_to_v8bf16(qv);
    }

    mgp_v8f32 o_acc[8];
    #pragma unroll
    for (uint32_t ds = 0u; ds < 8u; ++ds) {
        o_acc[ds] = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_run = -1e30f;
    float l_run = 0.0f;

    // Padded strides preserve 16-byte alignment for every row (`136*2=272 B`, `40*2=80 B`).
    alignas(16) __shared__ uint16_t s_k[32][136];
    alignas(16) __shared__ uint16_t s_vt[128][40];

    const uint32_t q_blk_end = (q_blk + 64u < rows) ? (q_blk + 64u) : rows;
    const uint32_t q_min_pos = pos0 + q_blk;
    const uint32_t kp_min    = is_full ? 0u : ((q_min_pos + 1u > sliding_window) ? (q_min_pos + 1u - sliding_window) : 0u);
    const uint32_t kp_max    = pos0 + q_blk_end - 1u;

    // 32 keys x 16 uint4 of K and V, spread over all threads.
    constexpr uint32_t kTpk   = 4u * kHg;         // threads per key
    constexpr uint32_t kVec   = 16u / kTpk;       // uint4 per thread
    const uint32_t kv_row_loc = tid / kTpk;       // 0..31
    const uint32_t kv_d_base  = (tid % kTpk) * kVec * 8u;

    for (uint32_t k0 = kp_min; k0 <= kp_max; k0 += 32u) {
        // Cooperative load of 32 K rows (row-major) and 32 V rows (transposed) into LDS.
        const uint32_t kp = k0 + kv_row_loc;
        if (kp <= kp_max) {
            const uint16_t* k_ptr;
            const uint16_t* v_ptr;
            if (kp >= pos0) {
                const size_t off = static_cast<size_t>(kp - pos0) * kv_dim + static_cast<size_t>(kvh) * kDh;
                k_ptr = k_step + off;
                v_ptr = v_step + off;
            } else {
                const uint32_t slot = is_full ? kp : (kp % cache_cap);
                const size_t   off  = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * kDh;
                k_ptr = k_cache + off;
                v_ptr = v_cache + off;
            }

            #pragma unroll
            for (uint32_t c = 0u; c < kVec; ++c) {
                const uint32_t d8 = kv_d_base + c * 8u;
                *reinterpret_cast<uint4*>(&s_k[kv_row_loc][d8]) = *reinterpret_cast<const uint4*>(k_ptr + d8);
                const uint4 vv = *reinterpret_cast<const uint4*>(v_ptr + d8);
                s_vt[d8 + 0u][kv_row_loc] = static_cast<uint16_t>(vv.x & 0xFFFFu);
                s_vt[d8 + 1u][kv_row_loc] = static_cast<uint16_t>(vv.x >> 16);
                s_vt[d8 + 2u][kv_row_loc] = static_cast<uint16_t>(vv.y & 0xFFFFu);
                s_vt[d8 + 3u][kv_row_loc] = static_cast<uint16_t>(vv.y >> 16);
                s_vt[d8 + 4u][kv_row_loc] = static_cast<uint16_t>(vv.z & 0xFFFFu);
                s_vt[d8 + 5u][kv_row_loc] = static_cast<uint16_t>(vv.z >> 16);
                s_vt[d8 + 6u][kv_row_loc] = static_cast<uint16_t>(vv.w & 0xFFFFu);
                s_vt[d8 + 7u][kv_row_loc] = static_cast<uint16_t>(vv.w >> 16);
            }
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t c = 0u; c < kVec; ++c) {
                const uint32_t d8 = kv_d_base + c * 8u;
                *reinterpret_cast<uint4*>(&s_k[kv_row_loc][d8]) = z4;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) s_vt[d8 + j][kv_row_loc] = 0u;
            }
        }
        mgp_lds_barrier();

        // Compute S = Q @ K^T for both 16-key subtiles (s0: k0..k0+15, s1: k0+16..k0+31).
        mgp_v8f32 s0 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        mgp_v8f32 s1 = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            const uint32_t d_off = ds * 16u + h_hlf * 8u;
            const mgp_v8bf16 kf0 = mgp_u4_to_v8bf16(*reinterpret_cast<const uint4*>(&s_k[l_idx][d_off]));
            const mgp_v8bf16 kf1 = mgp_u4_to_v8bf16(*reinterpret_cast<const uint4*>(&s_k[16u + l_idx][d_off]));
            s0 = mgp_wmma_bf16_16x16x16(kf0, q_frag[ds], s0);
            s1 = mgp_wmma_bf16_16x16x16(kf1, q_frag[ds], s1);
        }

        // Apply causal + sliding-window mask and online softmax in registers.
        float sc0[8], sc1[8];
        bool  v0[8], v1[8];
        float m_tile = -1e30f;
        const uint32_t k_base0 = k0 + h_hlf * 8u;
        const uint32_t k_base1 = k0 + 16u + h_hlf * 8u;

        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t kp0 = k_base0 + t;
            const bool vis0 = q_valid && (kp0 <= kp_max) && (kp0 <= q_pos) &&
                              (is_full || (q_pos - kp0 < sliding_window));
            v0[t]  = vis0;
            sc0[t] = vis0 ? (s0[t] * scale) : -1e30f;
            m_tile = fmaxf(m_tile, sc0[t]);

            const uint32_t kp1 = k_base1 + t;
            const bool vis1 = q_valid && (kp1 <= kp_max) && (kp1 <= q_pos) &&
                              (is_full || (q_pos - kp1 < sliding_window));
            v1[t]  = vis1;
            sc1[t] = vis1 ? (s1[t] * scale) : -1e30f;
            m_tile = fmaxf(m_tile, sc1[t]);
        }

        // Merge row max across the twin lane (lane ^ 16 holds the other half of each 16-key tile).
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));
        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f) ? exp2f((m_run - m_new) * kLog2E) : 0.0f;

        float p0[8], p1[8];
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            p0[t] = v0[t] ? exp2f((sc0[t] - m_new) * kLog2E) : 0.0f;
            p1[t] = v1[t] ? exp2f((sc1[t] - m_new) * kLog2E) : 0.0f;
            l_tile += p0[t] + p1[t];
        }
        l_tile += __shfl_xor(l_tile, 16, 32);
        l_run = fmaf(l_run, alpha, l_tile);
        m_run = m_new;

        #pragma unroll
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                o_acc[ds][t] *= alpha;
            }
        }

        const mgp_v8bf16 pf0 = mgp_u4_to_v8bf16(make_uint4(
            mgp_pack_bf16x2_finite(p0[0], p0[1]), mgp_pack_bf16x2_finite(p0[2], p0[3]),
            mgp_pack_bf16x2_finite(p0[4], p0[5]), mgp_pack_bf16x2_finite(p0[6], p0[7])));
        const mgp_v8bf16 pf1 = mgp_u4_to_v8bf16(make_uint4(
            mgp_pack_bf16x2_finite(p1[0], p1[1]), mgp_pack_bf16x2_finite(p1[2], p1[3]),
            mgp_pack_bf16x2_finite(p1[4], p1[5]), mgp_pack_bf16x2_finite(p1[6], p1[7])));

        // Accumulate O += V^T @ P^T across all 8 Dh=16 subtiles.
        #pragma unroll
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            const uint32_t   d_row = ds * 16u + l_idx;
            const mgp_v8bf16 vf0   = mgp_u4_to_v8bf16(*reinterpret_cast<const uint4*>(&s_vt[d_row][h_hlf * 8u]));
            const mgp_v8bf16 vf1   = mgp_u4_to_v8bf16(*reinterpret_cast<const uint4*>(&s_vt[d_row][16u + h_hlf * 8u]));
            o_acc[ds] = mgp_wmma_bf16_16x16x16(vf0, pf0, o_acc[ds]);
            o_acc[ds] = mgp_wmma_bf16_16x16x16(vf1, pf1, o_acc[ds]);
        }
        mgp_lds_barrier();
    }

    // Epilogue: normalize O / l_run, fuse sigmoid(gate), store 8 BF16s per subtile.
    if (!q_valid) return;
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    #pragma unroll
    for (uint32_t ds = 0u; ds < 8u; ++ds) {
        const uint32_t d_off = ds * 16u + h_hlf * 8u;
        const uint4    gv    = *reinterpret_cast<const uint4*>(gate_buf + q_base + d_off);
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t       ow[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float g0 = bf2f(static_cast<uint16_t>(gw[p] & 0xFFFFu));
            const float g1 = bf2f(static_cast<uint16_t>(gw[p] >> 16));
            const float y0 = (o_acc[ds][p * 2u] * inv_l) / (1.0f + expf(-g0));
            const float y1 = (o_acc[ds][p * 2u + 1u] * inv_l) / (1.0f + expf(-g1));
            ow[p] = mgp_pack_bf16x2_finite(y0, y1);
        }
        *reinterpret_cast<uint4*>(out_buf + q_base + d_off) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// ============================================================================
// 3. FP8-activation NVFP4 prefill: per-row E4M3 quantization + `fp8_fp8` WMMA GEMM
// ============================================================================
typedef int mgp_v2i32 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ mgp_v8f32 mgp_wmma_fp8_16x16x16(mgp_v2i32 a, mgp_v2i32 b, mgp_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t mgp_pack4_fp8(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f),
                                                  fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f),
                                           fminf(fmaxf(d, -448.0f), 448.0f), pk, true);
#else
    (void)a; (void)b; (void)c; (void)d;
    return 0u;
#endif
}

// 8 NVFP4 nibbles -> 8 E4M3 bytes, exact (every E2M1 value is representable).
__device__ __forceinline__ mgp_v2i32 mgp_nv8_to_fp8(uint32_t w_u32) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, w_u32 & 0x07070707u) |
                           ((w_u32 & 0x08080808u) << 4);
    const uint32_t w_odd = w_u32 >> 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, w_odd & 0x07070707u) |
                           ((w_odd & 0x08080808u) << 4);
    return __builtin_bit_cast(mgp_v2i32, make_uint2(__builtin_amdgcn_perm(fp8_o, fp8_e, 0x05010400u),
                                                    __builtin_amdgcn_perm(fp8_o, fp8_e, 0x07030602u)));
#else
    (void)w_u32;
    return mgp_v2i32{0, 0};
#endif
}

__global__ __launch_bounds__(256) void mg_fp8_quant_rows_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ out, float* __restrict__ scale,
    uint32_t rows, uint32_t cols) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s_max[8];
    const uint32_t  tid   = threadIdx.x;
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;

    float lmax = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) lmax = fmaxf(lmax, fabsf(bf2f(x_row[c])));
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if ((tid & 31u) == 0u) s_max[tid >> 5] = lmax;
    mgp_lds_barrier();
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) amax = fmaxf(amax, s_max[w]);
    const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (tid == 0u) scale[r] = amax * (1.0f / 448.0f);

    uint8_t* o_row = out + static_cast<size_t>(r) * cols;
    for (uint32_t c = tid * 4u; c < cols; c += 1024u) {
        *reinterpret_cast<uint32_t*>(o_row + c) =
            mgp_pack4_fp8(bf2f(x_row[c]) * inv_s, bf2f(x_row[c + 1u]) * inv_s,
                          bf2f(x_row[c + 2u]) * inv_s, bf2f(x_row[c + 3u]) * inv_s);
    }
}

// Same tiling as `mg_nvfp4_prefill_wmma_kernel` (BM=128, BN=64, BK=64, 4 waves, 4 x 2 subtiles per wave), with the
// WMMA operands swapped: a = activation, b = weight, so a lane holds ONE weight row n (= l_idx) over 8 activation
// rows m, and the block-16 weight scale of each K=16 step is a single per-lane factor.
__global__ __launch_bounds__(128) void mg_nvfp4_prefill_fp8_wmma_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ x_scale, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool w_a16) {
    const uint32_t n_blk = blockIdx.x * 64u;
    const uint32_t m_blk = blockIdx.y * 128u;
    if (n_blk >= out_n || m_blk >= rows_m) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t wm    = wave >> 1;
    const uint32_t wn    = wave & 1u;

    const uint32_t nb16  = in_k >> 4;
    const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;

    alignas(16) __shared__ uint2    s_x[128][8]; // XOR-swizzled [128 M][64 K as 8 x 8 FP8] = 8 KiB
    alignas(16) __shared__ uint4    s_w[64][2];  // [64 N][64 K packed NVFP4]
    alignas(4)  __shared__ uint32_t s_s[64];     // [64 N][4 x E4M3 scales]

    mgp_v8f32 acc[4][2];
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        acc[q][0] = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc[q][1] = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const mgp_v8f32 zero = mgp_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t x_r0  = tid >> 3;
    const uint32_t x_c   = tid & 7u;
    const uint32_t w_n   = tid >> 1;
    const uint32_t w_c   = tid & 1u;
    const uint32_t n_gl  = (n_blk + w_n < out_n) ? (n_blk + w_n) : (out_n - 1u);
    const uint8_t* w_row = weight + static_cast<uint64_t>(n_gl) * row_w;
    const uint32_t s_n   = (n_blk + tid < out_n) ? (n_blk + tid) : (out_n - 1u);
    const uint8_t* s_row = block_scale + static_cast<uint64_t>(s_n) * nb16;

    for (uint32_t k0 = 0u; k0 < in_k; k0 += 64u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t rl = x_r0 + i * 16u;
            const uint32_t mg = m_blk + rl;
            const uint32_t kc = k0 + x_c * 8u;
            uint2 xv = make_uint2(0u, 0u);
            if (mg < rows_m && kc + 8u <= in_k) {
                xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(mg) * in_k + kc);
            }
            s_x[rl][x_c ^ (rl & 7u)] = xv;
        }

        const uint32_t kwc = k0 + w_c * 32u;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (kwc + 32u <= in_k) {
            wv = mgp_load_u4_bytes(w_row + (kwc >> 1), w_a16);
        } else if (kwc + 16u <= in_k) {
            const uint8_t* p = w_row + (kwc >> 1);
            wv.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            wv.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                   (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
        }
        s_w[w_n][w_c] = wv;

        if (tid < 64u) {
            const uint32_t sb = k0 >> 4;
            uint32_t sw = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (sb + j < nb16) sw |= static_cast<uint32_t>(s_row[sb + j]) << (j * 8u);
            }
            s_s[tid] = sw;
        }
        mgp_lds_barrier();

        const uint32_t n0 = wn * 32u + l_idx;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const uint32_t n    = n0 + ns * 16u;
            const uint32_t sw   = s_s[n];
            const float2   s01  = mgp_fp8x2_to_f32x2_hw(sw & 0xFFFFu);
            const float2   s23  = mgp_fp8x2_to_f32x2_hw(sw >> 16);
            const float    sc[4] = {s01.x, s01.y, s23.x, s23.y};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(&s_w[n][ks >> 1]);
                const mgp_v2i32 wf = mgp_nv8_to_fp8(wp[(ks & 1u) * 2u + h_hlf]);
                const uint32_t  xc = ks * 2u + h_hlf;
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t  m  = wm * 64u + q * 16u + l_idx;
                    const mgp_v2i32 xf = __builtin_bit_cast(mgp_v2i32, s_x[m][xc ^ (m & 7u)]);
                    const mgp_v8f32 t  = mgp_wmma_fp8_16x16x16(xf, wf, zero);
                    acc[q][ns] += t * sc[ks];
                }
            }
        }
        mgp_lds_barrier();
    }

    // Lane l holds column n (consecutive across the half-wave) of 8 consecutive rows m: coalesced scalar stores.
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t m0 = m_blk + wm * 64u + q * 16u + h_hlf * 8u;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t m = m0 + e;
            if (m >= rows_m) continue;
            const float sx = x_scale[m] * weight_scale_2;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const uint32_t n = n_blk + wn * 32u + ns * 16u + l_idx;
                if (n >= out_n) continue;
                const float  v  = acc[q][ns][e] * sx;
                const size_t at = static_cast<size_t>(m) * out_n + n;
                if (out_is_f32) {
                    static_cast<float*>(out_buf)[at] = v;
                } else {
                    static_cast<uint16_t*>(out_buf)[at] = mgp_f32_to_bf16_finite(v);
                }
            }
        }
    }
}

Status hip_check_launch(const char* name) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + hipGetErrorString(err));
    }
    return Status::Ok();
}

hipStream_t raw_stream(HipStream& stream) noexcept {
    return static_cast<hipStream_t>(stream.native_handle());
}

} // namespace

// ============================================================================
// Host Launchers
// ============================================================================

Status launch_mg_nvfp4_prefill_wmma(HipStream& stream, DeviceView x_bf16, DeviceView weight_u8,
                                    DeviceView block_scale_f8, float weight_scale_2, DeviceView out_buf,
                                    uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32) {
    if (rows_m == 0u || out_n == 0u) return Status::Ok();
    if (in_k == 0u || (in_k % 16u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_prefill_wmma: in_k % 16 != 0");
    }
    uint32_t sc_bits = 0u;
    std::memcpy(&sc_bits, &weight_scale_2, sizeof(sc_bits));
    if ((sc_bits & 0x7F800000u) == 0x7F800000u || !(weight_scale_2 > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_prefill_wmma: bad weight_scale_2");
    }
    const uint64_t x_bytes = static_cast<uint64_t>(rows_m) * in_k * sizeof(uint16_t);
    const uint64_t w_bytes = static_cast<uint64_t>(out_n) * (in_k / 2u);
    const uint64_t s_bytes = static_cast<uint64_t>(out_n) * (in_k / 16u);
    const uint64_t o_bytes = static_cast<uint64_t>(rows_m) * out_n * (out_is_f32 ? sizeof(float) : sizeof(uint16_t));
    if (!x_bf16.dev_ptr || !weight_u8.dev_ptr || !block_scale_f8.dev_ptr || !out_buf.dev_ptr ||
        x_bf16.size < x_bytes || weight_u8.size < w_bytes || block_scale_f8.size < s_bytes ||
        out_buf.size < o_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_prefill_wmma: buffer too small");
    }
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(x_bf16.dev_ptr) & 15u) == 0u) && ((in_k & 7u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(weight_u8.dev_ptr) & 15u) == 0u) && ((in_k & 31u) == 0u);
    const uint32_t gy = (rows_m + 127u) / 128u;
    const uint32_t gx = kernels::avoid_2048_wave_stall((out_n + 63u) / 64u, gy, 128u);
    hipLaunchKernelGGL(mg_nvfp4_prefill_wmma_kernel, dim3(gx, gy), dim3(128u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr),
                       static_cast<const uint8_t*>(weight_u8.dev_ptr),
                       static_cast<const uint8_t*>(block_scale_f8.dev_ptr),
                       weight_scale_2, out_buf.dev_ptr, rows_m, out_n, in_k,
                       out_is_f32, x_a16, w_a16);
    return hip_check_launch("mg_nvfp4_prefill_wmma_kernel");
}

Status launch_mg_gqa_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView gate_bf16,
                                  DeviceView k_step_bf16, DeviceView v_step_bf16,
                                  DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t num_heads,
                                  uint32_t num_kv_heads, uint32_t head_dim, uint32_t pos0,
                                  uint32_t cache_cap, uint32_t sliding_window, bool is_full,
                                  uint32_t head_group) {
    if (rows == 0u) return Status::Ok();
    if (head_group != 1u && head_group != mg_c2r2_prefill_head_group(true, num_heads, num_kv_heads)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_prefill_wmma: heads do not form KV groups of 4");
    }
    if (head_dim != 128u || num_heads == 0u || num_kv_heads == 0u || (num_heads % num_kv_heads) != 0u ||
        cache_cap == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_prefill_wmma: requires head_dim==128");
    }
    if (!is_full && (sliding_window == 0u || cache_cap < sliding_window)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_prefill_wmma: SWA cache_cap < sliding_window");
    }
    if (is_full && pos0 > cache_cap) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_prefill_wmma: full pos0 > cache_cap");
    }
    const uint64_t q_bytes    = static_cast<uint64_t>(rows) * num_heads * head_dim * sizeof(uint16_t);
    const uint64_t step_bytes = static_cast<uint64_t>(rows) * num_kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t cap_bytes  = static_cast<uint64_t>(cache_cap) * num_kv_heads * head_dim * sizeof(uint16_t);
    if (!q_bf16.dev_ptr || !gate_bf16.dev_ptr || !k_step_bf16.dev_ptr || !v_step_bf16.dev_ptr ||
        !k_cache_bf16.dev_ptr || !v_cache_bf16.dev_ptr || !out_bf16.dev_ptr ||
        q_bf16.size < q_bytes || gate_bf16.size < q_bytes || out_bf16.size < q_bytes ||
        k_step_bf16.size < step_bytes || v_step_bf16.size < step_bytes ||
        k_cache_bf16.size < cap_bytes || v_cache_bf16.size < cap_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_prefill_wmma: buffer too small");
    }
    if (((reinterpret_cast<uintptr_t>(q_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(gate_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(k_step_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(v_step_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(k_cache_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(v_cache_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(out_bf16.dev_ptr)) & 15u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_prefill_wmma: buffers must be 16-byte aligned");
    }
    const uint32_t gy = (rows + 63u) / 64u;
    auto launch = [&]<uint32_t kHg>() {
        const uint32_t gx = kernels::avoid_2048_wave_stall((num_heads + kHg - 1u) / kHg, gy, kHg * 128u);
        hipLaunchKernelGGL(mg_gqa_prefill_wmma_dh128_kernel<kHg>, dim3(gx, gy), dim3(kHg * 128u), 0, raw_stream(stream),
                           static_cast<const uint16_t*>(q_bf16.dev_ptr),
                           static_cast<const uint16_t*>(gate_bf16.dev_ptr),
                           static_cast<const uint16_t*>(k_step_bf16.dev_ptr),
                           static_cast<const uint16_t*>(v_step_bf16.dev_ptr),
                           static_cast<const uint16_t*>(k_cache_bf16.dev_ptr),
                           static_cast<const uint16_t*>(v_cache_bf16.dev_ptr),
                           static_cast<uint16_t*>(out_bf16.dev_ptr),
                           rows, num_heads, num_kv_heads, pos0, cache_cap, sliding_window, is_full);
    };
    if (head_group == 4u) launch.template operator()<4u>();
    else                  launch.template operator()<1u>();
    return hip_check_launch("mg_gqa_prefill_wmma_dh128_kernel");
}

Status launch_mg_fp8_quant_rows(HipStream& stream, DeviceView x_bf16, DeviceView out_fp8, DeviceView out_scale_f32,
                                uint32_t rows, uint32_t cols) {
    if (rows == 0u) return Status::Ok();
    const uint64_t n = static_cast<uint64_t>(rows) * cols;
    if (cols == 0u || (cols % 4u) != 0u || !x_bf16.dev_ptr || !out_fp8.dev_ptr || !out_scale_f32.dev_ptr ||
        x_bf16.size < n * sizeof(uint16_t) || out_fp8.size < n || out_scale_f32.size < rows * sizeof(float) ||
        (reinterpret_cast<uintptr_t>(out_fp8.dev_ptr) & 3u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_fp8_quant_rows: bad shape or buffer");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_fp8_quant_rows_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<uint8_t*>(out_fp8.dev_ptr),
                       static_cast<float*>(out_scale_f32.dev_ptr), rows, cols);
    return hip_check_launch("mg_fp8_quant_rows_kernel");
}

Status launch_mg_nvfp4_prefill_fp8_wmma(HipStream& stream, DeviceView x_fp8, DeviceView x_scale_f32,
                                        DeviceView weight_u8, DeviceView block_scale_f8, float weight_scale_2,
                                        DeviceView out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
                                        bool out_is_f32) {
    if (rows_m == 0u || out_n == 0u) return Status::Ok();
    uint32_t sc_bits = 0u;
    std::memcpy(&sc_bits, &weight_scale_2, sizeof(sc_bits));
    if (in_k == 0u || (in_k % 16u) != 0u || (sc_bits & 0x7F800000u) == 0x7F800000u || !(weight_scale_2 > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_prefill_fp8_wmma: bad shape or scale");
    }
    const uint64_t o_bytes = static_cast<uint64_t>(rows_m) * out_n * (out_is_f32 ? sizeof(float) : sizeof(uint16_t));
    if (!x_fp8.dev_ptr || !x_scale_f32.dev_ptr || !weight_u8.dev_ptr || !block_scale_f8.dev_ptr || !out_buf.dev_ptr ||
        x_fp8.size < static_cast<uint64_t>(rows_m) * in_k || x_scale_f32.size < rows_m * sizeof(float) ||
        weight_u8.size < static_cast<uint64_t>(out_n) * (in_k / 2u) ||
        block_scale_f8.size < static_cast<uint64_t>(out_n) * (in_k / 16u) || out_buf.size < o_bytes ||
        (reinterpret_cast<uintptr_t>(x_fp8.dev_ptr) & 7u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_prefill_fp8_wmma: buffer too small");
    }
    const bool     w_a16 = ((reinterpret_cast<uintptr_t>(weight_u8.dev_ptr) & 15u) == 0u) && ((in_k & 31u) == 0u);
    const uint32_t gy    = (rows_m + 127u) / 128u;
    const uint32_t gx    = kernels::avoid_2048_wave_stall((out_n + 63u) / 64u, gy, 128u);
    hipLaunchKernelGGL(mg_nvfp4_prefill_fp8_wmma_kernel, dim3(gx, gy), dim3(128u), 0, raw_stream(stream),
                       static_cast<const uint8_t*>(x_fp8.dev_ptr), static_cast<const float*>(x_scale_f32.dev_ptr),
                       static_cast<const uint8_t*>(weight_u8.dev_ptr),
                       static_cast<const uint8_t*>(block_scale_f8.dev_ptr),
                       weight_scale_2, out_buf.dev_ptr, rows_m, out_n, in_k, out_is_f32, w_a16);
    return hip_check_launch("mg_nvfp4_prefill_fp8_wmma_kernel");
}

} // namespace magneto::muse_glimmer
