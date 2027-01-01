// models/muse_glimmer/kernels/mg_ops.hip — Muse-Glimmer-1.5-30B-NVFP4 gfx1201 wave32 IEEE-strict HIP kernels.
// Compiled without fast-math (`-fno-fast-math -ffp-contract=off`), PRIV=0, explicit __launch_bounds__,
// avoid_2048_wave_stall on grids, and direct ModelOpt `weight_scale_2` multiplication.

#include "mg_ops.hpp"
#include "mg_w7_plan.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace magneto::muse_glimmer {
namespace {

using kernels::bf2f;
using kernels::f2bf_rne;
using kernels::fp8_e4m3_to_f32;
using kernels::nv_e2m1_to_f32;
using kernels::wave32_sum;

typedef __bf16 mg_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  mg_v2f32  __attribute__((ext_vector_type(2)));
typedef float  mg_v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ mg_v8bf16 mg_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(mg_v8bf16, x);
}

__device__ __forceinline__ mg_v8f32 mg_wmma_bf16_16x16x16(mg_v8bf16 a, mg_v8bf16 b, mg_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ float2 mg_fp8x2_to_f32x2_hw(uint32_t pair) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const mg_v2f32 v = __builtin_amdgcn_cvt_pk_f32_fp8(pair, false);
    return make_float2(v[0], v[1]);
#else
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>((pair >> 8) & 0xFFu)));
#endif
}

// Bit-lossless pack of two FP32 values whose low 16 mantissa bits are zero (exact for E2M1 * E4M3).
__device__ __forceinline__ uint32_t mg_pack_bf16x2_exact(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
#endif
}

// Exact 0-bit-loss decode of 8 NVFP4 nibbles (uint32) * E4M3 scale -> 8 BF16 (uint4) for gfx1201 WMMA.
__device__ __forceinline__ uint4 mg_wmma_nv_decode8_to_u4_bf16(uint32_t w_u32, float sc) {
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

    const mg_v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, false);
    const uint32_t b0 = mg_pack_bf16x2_exact(a0[0] * sc, a0[1] * sc);
    const mg_v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, true);
    const uint32_t b1 = mg_pack_bf16x2_exact(a1[0] * sc, a1[1] * sc);
    const mg_v2f32 a2 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, false);
    const uint32_t b2 = mg_pack_bf16x2_exact(a2[0] * sc, a2[1] * sc);
    const mg_v2f32 a3 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, true);
    const uint32_t b3 = mg_pack_bf16x2_exact(a3[0] * sc, a3[1] * sc);
    return make_uint4(b0, b1, b2, b3);
#else
    float4 wa, wb;
    kernels::nv_unpack8_f4(w_u32, wa, wb);
    return make_uint4(
        mg_pack_bf16x2_exact(wa.x * sc, wa.y * sc),
        mg_pack_bf16x2_exact(wa.z * sc, wa.w * sc),
        mg_pack_bf16x2_exact(wb.x * sc, wb.y * sc),
        mg_pack_bf16x2_exact(wb.z * sc, wb.w * sc));
#endif
}

__device__ __forceinline__ uint4 mg_load_u4_bytes(const uint8_t* p, bool aligned16) {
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

__device__ __forceinline__ uint2 mg_load_u2_bytes(const uint8_t* p, bool aligned8) {
    if (aligned8) return *reinterpret_cast<const uint2*>(p);
    uint2 v;
    v.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
          (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    v.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
          (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
    return v;
}

__device__ __forceinline__ uint4 mg_load_bf8(const uint16_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    return make_uint4(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16),
        static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16),
        static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 16),
        static_cast<uint32_t>(p[6]) | (static_cast<uint32_t>(p[7]) << 16));
}

__device__ __forceinline__ uint2 mg_load_s_k128_u2(const uint8_t* sr, uint32_t nb16, uint32_t k_blk, bool s_a8) {
    const uint32_t u0 = k_blk >> 4;
    if (u0 + 8u <= nb16) {
        return mg_load_u2_bytes(sr + u0, s_a8);
    }
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (u0 + j < nb16)      lo |= static_cast<uint32_t>(sr[u0 + j]) << (j * 8u);
        if (u0 + 4u + j < nb16) hi |= static_cast<uint32_t>(sr[u0 + 4u + j]) << (j * 8u);
    }
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void mg_wmma_store_row8(void* out_buf, uint32_t row_m, uint32_t col0,
                                                   uint32_t out_n, bool out_is_f32, const float (&vals)[8]) {
    if (col0 >= out_n) return;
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
            auto pack2 = [](float a, float b) -> uint32_t {
                return static_cast<uint32_t>(f2bf_rne(a)) | (static_cast<uint32_t>(f2bf_rne(b)) << 16);
            };
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                pack2(vals[0], vals[1]), pack2(vals[2], vals[3]),
                pack2(vals[4], vals[5]), pack2(vals[6], vals[7]));
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < out_n) dst[j] = f2bf_rne(vals[j]);
            }
        }
    }
}

__device__ __forceinline__ void mg_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float mg_block_sum_256(float lane_val, float* lds_waves) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float wsum = wave32_sum(lane_val);
    if (lane == 0u) lds_waves[wave] = wsum;
    mg_lds_barrier();
    float total = (lane < 8u) ? lds_waves[lane] : 0.0f;
    total = wave32_sum(total);
    return total;
}

__device__ __forceinline__ bool mg_arg_better(float v, int32_t id, float bv, int32_t bid) {
    if (id < 0) return false;
    if (bid < 0) return true;
    return (v > bv) || (v == bv && id < bid);
}

// ============================================================================
// Core Norm / Activation / GEMV Kernels
// ============================================================================

__global__ __launch_bounds__(256) void mg_rmsnorm_noscale_kernel(
    const uint16_t* x, uint16_t* out,
    uint32_t rows, uint32_t cols, float eps, float scale) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;
    uint16_t*       o_row = out + static_cast<size_t>(r) * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf2f(x_row[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = (1.0f / sqrtf(total / static_cast<float>(cols) + eps)) * scale;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        o_row[c] = f2bf_rne(bf2f(x_row[c]) * inv_rms);
    }
}

__global__ __launch_bounds__(256) void mg_centered_rmsnorm_kernel(
    const uint16_t* x, const uint16_t* __restrict__ w,
    uint16_t* out, uint32_t rows, uint32_t cols, float eps, bool add_to_out) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;
    uint16_t*       o_row = out + static_cast<size_t>(r) * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf2f(x_row[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float normed = (bf2f(x_row[c]) * inv_rms) * (1.0f + bf2f(w[c]));
        const float res    = add_to_out ? (bf2f(o_row[c]) + normed) : normed;
        o_row[c] = f2bf_rne(res);
    }
}

__global__ __launch_bounds__(256) void mg_standard_rmsnorm_kernel(
    const uint16_t* x, const uint16_t* __restrict__ w,
    uint16_t* out, uint32_t rows, uint32_t cols, float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;
    uint16_t*       o_row = out + static_cast<size_t>(r) * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf2f(x_row[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        o_row[c] = f2bf_rne((bf2f(x_row[c]) * inv_rms) * bf2f(w[c]));
    }
}

__global__ __launch_bounds__(128) void mg_qk_norm_rope_kernel(
    uint16_t* __restrict__ x, uint32_t rows, uint32_t num_heads, uint32_t head_dim,
    uint32_t pos0_val, const uint32_t* __restrict__ d_pos0, const uint32_t* __restrict__ d_tree_depth,
    float eps, float qk_scale, float log_rope_theta, bool apply_rope) {
    const uint32_t total_heads = rows * num_heads;
    const uint32_t flat = blockIdx.x;
    if (flat >= total_heads) return;
    const uint32_t r    = flat / num_heads;
    const uint32_t h    = flat % num_heads;
    const uint32_t half = head_dim >> 1;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_val;
    uint16_t* head = x + (static_cast<size_t>(r) * num_heads + h) * head_dim;

    __shared__ float lds_w[4];
    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += 128u) {
        const float v = bf2f(head[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float ws = wave32_sum(sum_sq);
    if (lane == 0u) lds_w[wave] = ws;
    mg_lds_barrier();
    float tot = (lane < 4u) ? lds_w[lane] : 0.0f;
    tot = wave32_sum(tot);
    const float inv_rms = (1.0f / sqrtf(tot / static_cast<float>(head_dim) + eps)) * qk_scale;

    if (!apply_rope) {
        for (uint32_t d = threadIdx.x; d < head_dim; d += 128u) {
            head[d] = f2bf_rne(bf2f(head[d]) * inv_rms);
        }
        return;
    }

    const uint32_t pos_u = d_tree_depth ? d_tree_depth[r] : (pos0 + r);
    const float pos = static_cast<float>(pos_u);
    const float inv_head_dim = 2.0f / static_cast<float>(head_dim);
    for (uint32_t i = threadIdx.x; i < half; i += 128u) {
        const float exponent = static_cast<float>(i) * inv_head_dim;
        const float inv_freq = expf(-exponent * log_rope_theta);
        const float angle    = pos * inv_freq;
        const float c        = cosf(angle);
        const float s        = sinf(angle);
        const float x0       = bf2f(head[i]) * inv_rms;
        const float x1       = bf2f(head[i + half]) * inv_rms;
        head[i]        = f2bf_rne(fmaf(x0, c, -(x1 * s)));
        head[i + half] = f2bf_rne(fmaf(x1, c, x0 * s));
    }
}

__global__ __launch_bounds__(256) void mg_gated_sigmoid_mul_kernel(
    const uint16_t* attn, const uint16_t* gate,
    uint16_t* out, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const float a = bf2f(attn[i]);
    const float g = bf2f(gate[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[i] = f2bf_rne(a * sig);
}

__global__ __launch_bounds__(256) void mg_swiglu_kernel(
    const uint16_t* gate, const uint16_t* up,
    uint16_t* out, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const float g = bf2f(gate[i]);
    const float u = bf2f(up[i]);
    const float silu = g / (1.0f + expf(-g));
    out[i] = f2bf_rne(silu * u);
}

__global__ __launch_bounds__(256) void mg_logit_softcap_kernel(
    const float* logits, float* out,
    uint32_t count, float output_multiplier, float softcap) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const float inv_cap = output_multiplier / softcap;
    out[i] = softcap * tanhf(logits[i] * inv_cap);
}

// ============================================================================
// gfx1201 Hardware BF16 WMMA NVFP4 W4A16 Kernels (BM = 16, 0-ULP Rows-Exact!)
// ============================================================================
// Every row r in [0, rows_m) computes the EXACT same sequence of `v_wmma_f32_16x16x16_bf16_w32_gfx12`
// instructions regardless of `rows_m` (1..N), guaranteeing 0-ULP bitwise T=0 parity between R=1 decode
// and R=2..16 speculative verify while running at RDNA 4 Tensor Core throughput (191 TFLOPS) with
// zero VRAM dequantization round-trips and zero private memory (`PRIV=0`).

// Staging of the GEMV tiles; the split-K tiles reuse the same LDS for the FP32 reduction.
union MgSharedSk4 {
    struct {
        alignas(16) uint4 s_w[4][16][4];
        alignas(8)  uint2 s_s[4][16];
    } q;
    alignas(16) float s_red[4][16][16];
};

// Variant A: BN = 64 / kSk, 4 waves = (4 / kSk) column groups x kSk K-splits, 16 cols per wave.
//   kSk = 1: large N. kSk = 2 ([C2R2], 8192 < N <= 10240): wave pair (2c, 2c + 1) takes the even / odd 128-wide K blocks and
//   sums even + odd through LDS. The split is fixed by the weight shape, so it stays rows-exact.
// kSk = 1 has zero workgroup barriers: each wave operates 100% independently with wave-private LDS (`s_w`, `s_s`)
// and reads the small [<=16, K] BF16 activation rows straight from L0/L1/L2 cache!
template <uint32_t kSk>
__device__ __forceinline__ void mg_gemv_n64_tile(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool x_a16, bool w_a16, bool s_a8,
    uint32_t col_blk, uint32_t m0, MgSharedSk4& sh) {
    static_assert(kSk == 1u || kSk == 2u);
    if (col_blk >= out_n || m0 >= rows_m) return;
    const uint32_t m_valid = (rows_m - m0 < 16u) ? (rows_m - m0) : 16u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t kw    = wave % kSk;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 2;
    const uint32_t sub_c = lane & 3u;
    const uint32_t w_rsh = (l_idx >> 1) & 3u;

    const uint32_t nb16  = in_k >> 4;
    const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;

    const bool      mr_ok     = (l_idx < m_valid);
    const uint16_t* x_row_ptr = x + static_cast<size_t>(m0 + (mr_ok ? l_idx : 0u)) * in_k;

    const uint32_t w_base = col_blk + (wave / kSk) * 16u;
    const uint32_t r0_cl  = (w_base + sub_r < out_n) ? (w_base + sub_r) : (out_n - 1u);
    const uint32_t r1_cl  = (w_base + 8u + sub_r < out_n) ? (w_base + 8u + sub_r) : (out_n - 1u);
    const uint8_t* wr0    = weight + static_cast<uint64_t>(r0_cl) * row_w;
    const uint8_t* wr1    = weight + static_cast<uint64_t>(r1_cl) * row_w;
    const uint32_t sr_cl  = (w_base + l_idx < out_n) ? (w_base + l_idx) : (out_n - 1u);
    const uint8_t* sr     = block_scale + static_cast<uint64_t>(sr_cl) * nb16;

    mg_v8f32 acc = mg_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k_blk = kw * 128u; k_blk < in_k; k_blk += kSk * 128u) {
        const uint32_t kwc = k_blk + sub_c * 32u;
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (kwc + 32u <= in_k) {
            v0 = mg_load_u4_bytes(wr0 + (kwc >> 1), w_a16);
            v1 = mg_load_u4_bytes(wr1 + (kwc >> 1), w_a16);
        } else if (kwc + 16u <= in_k) {
            const uint2 lo0 = mg_load_u2_bytes(wr0 + (kwc >> 1), false);
            const uint2 lo1 = mg_load_u2_bytes(wr1 + (kwc >> 1), false);
            v0 = make_uint4(lo0.x, lo0.y, 0u, 0u);
            v1 = make_uint4(lo1.x, lo1.y, 0u, 0u);
        }
        sh.q.s_w[wave][sub_r][sub_c ^ ((sub_r >> 1) & 3u)]                 = v0;
        sh.q.s_w[wave][8u + sub_r][sub_c ^ (((8u + sub_r) >> 1) & 3u)]     = v1;
        if (lane < 16u) {
            sh.q.s_s[wave][lane] = mg_load_s_k128_u2(sr, nb16, k_blk, s_a8);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif

        const uint2 sc8 = sh.q.s_s[wave][l_idx];
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t k0 = k_blk + sub * 64u;
            if (k0 >= in_k) break;
            const uint32_t sw   = (sub == 0u) ? sc8.x : sc8.y;
            const float2   sc01 = mg_fp8x2_to_f32x2_hw(sw & 0xFFFFu);
            const float2   sc23 = mg_fp8x2_to_f32x2_hw(sw >> 16);
            const float    sc_a[4] = {sc01.x, sc01.y, sc23.x, sc23.y};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t  c_w   = (sub * 2u + (ks >> 1)) ^ w_rsh;
                const uint32_t* wp    = reinterpret_cast<const uint32_t*>(&sh.q.s_w[wave][l_idx][c_w]);
                const uint32_t  w_u32 = wp[(ks & 1u) * 2u + h_hlf];
                const mg_v8bf16 wf    = mg_u4_to_v8bf16(mg_wmma_nv_decode8_to_u4_bf16(w_u32, sc_a[ks]));
                const uint32_t  kc    = k0 + ks * 16u + h_hlf * 8u;
                const mg_v8bf16 xf    = (mr_ok && kc + 8u <= in_k)
                                            ? mg_u4_to_v8bf16(mg_load_bf8(x_row_ptr + kc, x_a16))
                                            : mg_u4_to_v8bf16(make_uint4(0u, 0u, 0u, 0u));
                acc = mg_wmma_bf16_16x16x16(wf, xf, acc);
            }
        }
    }

    if constexpr (kSk == 2u) {
        mg_lds_barrier();
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sh.s_red[wave][l_idx][h_hlf * 8u + j] = acc[j];
        mg_lds_barrier();
        if (kw != 0u) return;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t col = h_hlf * 8u + j;
            acc[j] = sh.s_red[wave][l_idx][col] + sh.s_red[wave + 1u][l_idx][col];
        }
    }
    if (mr_ok) {
        float vals[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[j] * weight_scale_2;
        mg_wmma_store_row8(out_buf, m0 + l_idx, w_base + h_hlf * 8u, out_n, out_is_f32, vals);
    }
}

template <uint32_t kSk>
__global__ __launch_bounds__(128) void mg_nvfp4_wmma_bm16_n64_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool x_a16, bool w_a16, bool s_a8) {
    __shared__ MgSharedSk4 sh;
    mg_gemv_n64_tile<kSk>(x, weight, block_scale, weight_scale_2, out_buf, rows_m, out_n, in_k,
                        out_is_f32, x_a16, w_a16, s_a8,
                     blockIdx.x * (64u / kSk), blockIdx.y * 16u, sh);
}

// Variant B: BN = 16 with K_WAVES = 4 Split-K (128 threads/block) for small N (<= 4096, e.g. q/k/v/gate).
// Deterministic fixed 4-way tree reduction -> 0-ULP rows-exact across all M >= 1!
__device__ __forceinline__ void mg_gemv_sk4_tile(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool x_a16, bool w_a16, bool s_a8,
    uint32_t col_blk, uint32_t m0, MgSharedSk4& sh) {
    constexpr uint32_t K_WAVES = 4u;
    if (col_blk >= out_n || m0 >= rows_m) return;
    const uint32_t m_valid = (rows_m - m0 < 16u) ? (rows_m - m0) : 16u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 2;
    const uint32_t sub_c = lane & 3u;
    const uint32_t w_rsh = (l_idx >> 1) & 3u;

    const uint32_t nb16  = in_k >> 4;
    const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;

    const bool      mr_ok     = (l_idx < m_valid);
    const uint16_t* x_row_ptr = x + static_cast<size_t>(m0 + (mr_ok ? l_idx : 0u)) * in_k;

    const uint32_t r0_cl = (col_blk + sub_r < out_n) ? (col_blk + sub_r) : (out_n - 1u);
    const uint32_t r1_cl = (col_blk + 8u + sub_r < out_n) ? (col_blk + 8u + sub_r) : (out_n - 1u);
    const uint8_t* wr0   = weight + static_cast<uint64_t>(r0_cl) * row_w;
    const uint8_t* wr1   = weight + static_cast<uint64_t>(r1_cl) * row_w;
    const uint32_t sr_cl = (col_blk + l_idx < out_n) ? (col_blk + l_idx) : (out_n - 1u);
    const uint8_t* sr    = block_scale + static_cast<uint64_t>(sr_cl) * nb16;

    mg_v8f32 acc = mg_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k_blk = kw * 128u; k_blk < in_k; k_blk += K_WAVES * 128u) {
        const uint32_t kwc = k_blk + sub_c * 32u;
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (kwc + 32u <= in_k) {
            v0 = mg_load_u4_bytes(wr0 + (kwc >> 1), w_a16);
            v1 = mg_load_u4_bytes(wr1 + (kwc >> 1), w_a16);
        } else if (kwc + 16u <= in_k) {
            const uint2 lo0 = mg_load_u2_bytes(wr0 + (kwc >> 1), false);
            const uint2 lo1 = mg_load_u2_bytes(wr1 + (kwc >> 1), false);
            v0 = make_uint4(lo0.x, lo0.y, 0u, 0u);
            v1 = make_uint4(lo1.x, lo1.y, 0u, 0u);
        }
        sh.q.s_w[kw][sub_r][sub_c ^ ((sub_r >> 1) & 3u)]                 = v0;
        sh.q.s_w[kw][8u + sub_r][sub_c ^ (((8u + sub_r) >> 1) & 3u)]     = v1;
        if (lane < 16u) {
            sh.q.s_s[kw][lane] = mg_load_s_k128_u2(sr, nb16, k_blk, s_a8);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif
        const uint2 sc8 = sh.q.s_s[kw][l_idx];
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t k0 = k_blk + sub * 64u;
            if (k0 >= in_k) break;
            const uint32_t sw   = (sub == 0u) ? sc8.x : sc8.y;
            const float2   sc01 = mg_fp8x2_to_f32x2_hw(sw & 0xFFFFu);
            const float2   sc23 = mg_fp8x2_to_f32x2_hw(sw >> 16);
            const float    sc_a[4] = {sc01.x, sc01.y, sc23.x, sc23.y};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t  c_w   = (sub * 2u + (ks >> 1)) ^ w_rsh;
                const uint32_t* wp    = reinterpret_cast<const uint32_t*>(&sh.q.s_w[kw][l_idx][c_w]);
                const uint32_t  w_u32 = wp[(ks & 1u) * 2u + h_hlf];
                const mg_v8bf16 wf    = mg_u4_to_v8bf16(mg_wmma_nv_decode8_to_u4_bf16(w_u32, sc_a[ks]));
                const uint32_t  kc    = k0 + ks * 16u + h_hlf * 8u;
                const mg_v8bf16 xf    = (mr_ok && kc + 8u <= in_k)
                                            ? mg_u4_to_v8bf16(mg_load_bf8(x_row_ptr + kc, x_a16))
                                            : mg_u4_to_v8bf16(make_uint4(0u, 0u, 0u, 0u));
                acc = mg_wmma_bf16_16x16x16(wf, xf, acc);
            }
        }
    }

    mg_lds_barrier();
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sh.s_red[kw][l_idx][h_hlf * 8u + j] = acc[j];
    }
    mg_lds_barrier();

    if (kw != 0u || !mr_ok) return;
    float vals[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t col = h_hlf * 8u + j;
        const float sum = (sh.s_red[0][l_idx][col] + sh.s_red[1][l_idx][col])
                        + (sh.s_red[2][l_idx][col] + sh.s_red[3][l_idx][col]);
        vals[j] = sum * weight_scale_2;
    }
    mg_wmma_store_row8(out_buf, m0 + l_idx, col_blk + h_hlf * 8u, out_n, out_is_f32, vals);
}

__global__ __launch_bounds__(128) void mg_nvfp4_wmma_bm16_sk4_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool x_a16, bool w_a16, bool s_a8) {
    __shared__ MgSharedSk4 sh;
    mg_gemv_sk4_tile(x, weight, block_scale, weight_scale_2, out_buf, rows_m, out_n, in_k,
                        out_is_f32, x_a16, w_a16, s_a8,
                     blockIdx.x * 16u, blockIdx.y * 16u, sh);
}

// ============================================================================
// Wave 7 decode fusion kernels
// ============================================================================
// (a) One dispatch for several GEMVs that read the same activation (q + gate + k + v). Block ranges along
//     blockIdx.x select the matrix; each block then runs the SAME tile function as the single-matrix kernel,
//     so every output column has the identical instruction sequence (0-bit vs unfused).
// (b) gate + up + SwiGLU in one BN=64 (or BN=32, SK=2) tile.
// (c) P2P AllReduce (optional) + residual RMSNorm + next RMSNorm (optional), one workgroup per token row.

struct MgGemvSeg {
    const uint8_t* w;
    const uint8_t* s;
    void*          out;
    float          ws2;
    uint32_t       out_n;
    uint32_t       gx_end;  // first blockIdx.x past this segment
    bool           w_a16;
    bool           s_a8;
};

// Segments are picked by constant member access only (a dynamically indexed kernarg array would spill to scratch).
#define MG_W7_PICK_SEG(bx)                                                            \
    MgGemvSeg seg = s0;                                                               \
    uint32_t  gx_begin = 0u;                                                          \
    if ((bx) >= s0.gx_end) { seg = s1; gx_begin = s0.gx_end; }                        \
    if ((bx) >= s1.gx_end) { seg = s2; gx_begin = s1.gx_end; }                        \
    if ((bx) >= s2.gx_end) { seg = s3; gx_begin = s2.gx_end; }                        \
    if ((bx) >= s3.gx_end) return

__global__ __launch_bounds__(128) void mg_nvfp4_gemv_multi_n64_kernel(
    const uint16_t* __restrict__ x, MgGemvSeg s0, MgGemvSeg s1, MgGemvSeg s2, MgGemvSeg s3,
    uint32_t rows_m, uint32_t in_k, bool x_a16) {
    __shared__ MgSharedSk4 sh;
    MG_W7_PICK_SEG(blockIdx.x);
    mg_gemv_n64_tile<1u>(x, seg.w, seg.s, seg.ws2, seg.out, rows_m, seg.out_n, in_k, false, x_a16, seg.w_a16, seg.s_a8,
                     (blockIdx.x - gx_begin) * 64u, blockIdx.y * 16u, sh);
}

__global__ __launch_bounds__(128) void mg_nvfp4_gemv_multi_sk4_kernel(
    const uint16_t* __restrict__ x, MgGemvSeg s0, MgGemvSeg s1, MgGemvSeg s2, MgGemvSeg s3,
    uint32_t rows_m, uint32_t in_k, bool x_a16) {
    __shared__ MgSharedSk4 sh;
    MG_W7_PICK_SEG(blockIdx.x);
    mg_gemv_sk4_tile(x, seg.w, seg.s, seg.ws2, seg.out, rows_m, seg.out_n, in_k, false, x_a16, seg.w_a16, seg.s_a8,
                     (blockIdx.x - gx_begin) * 16u, blockIdx.y * 16u, sh);
}
#undef MG_W7_PICK_SEG

union MgSharedGateUp {
    struct {
        alignas(16) uint4 s_w[2][4][16][4];
        alignas(8)  uint2 s_s[2][4][16];
    } q;
    alignas(16) float s_red[2][4][16][16];   // kSk = 2 only
};

// Same staging, decode, WMMA and K-split order as `mg_gemv_n64_tile<kSk>`, with two accumulators. The epilogue repeats the
// unfused BF16 round trip: round gate and up to BF16, then SiLU(gate) * up, then round.
template <uint32_t kSk>
__global__ __launch_bounds__(128) void mg_nvfp4_gate_up_swiglu_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ gw, const uint8_t* __restrict__ gs,
    const uint8_t* __restrict__ uw, const uint8_t* __restrict__ us, float gws2, float uws2,
    uint16_t* __restrict__ out, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
    bool x_a16, bool gw_a16, bool uw_a16, bool gs_a8, bool us_a8) {
    static_assert(kSk == 1u || kSk == 2u);
    const uint32_t col_blk = blockIdx.x * (64u / kSk);
    const uint32_t m0      = blockIdx.y * 16u;
    if (col_blk >= out_n || m0 >= rows_m) return;
    const uint32_t m_valid = (rows_m - m0 < 16u) ? (rows_m - m0) : 16u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t kw    = wave % kSk;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 2;
    const uint32_t sub_c = lane & 3u;
    const uint32_t w_rsh = (l_idx >> 1) & 3u;

    const uint32_t nb16  = in_k >> 4;
    const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;

    const bool      mr_ok     = (l_idx < m_valid);
    const uint16_t* x_row_ptr = x + static_cast<size_t>(m0 + (mr_ok ? l_idx : 0u)) * in_k;

    __shared__ MgSharedGateUp sh;

    const uint32_t w_base = col_blk + (wave / kSk) * 16u;
    const uint32_t r0_cl  = (w_base + sub_r < out_n) ? (w_base + sub_r) : (out_n - 1u);
    const uint32_t r1_cl  = (w_base + 8u + sub_r < out_n) ? (w_base + 8u + sub_r) : (out_n - 1u);
    const uint32_t sr_cl  = (w_base + l_idx < out_n) ? (w_base + l_idx) : (out_n - 1u);

    mg_v8f32 accg = mg_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_v8f32 accu = mg_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k_blk = kw * 128u; k_blk < in_k; k_blk += kSk * 128u) {
        const uint32_t kwc = k_blk + sub_c * 32u;
#pragma unroll
        for (uint32_t g = 0u; g < 2u; ++g) {
            const uint8_t* wr0 = (g == 0u ? gw : uw) + static_cast<uint64_t>(r0_cl) * row_w;
            const uint8_t* wr1 = (g == 0u ? gw : uw) + static_cast<uint64_t>(r1_cl) * row_w;
            const bool     a16 = (g == 0u) ? gw_a16 : uw_a16;
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (kwc + 32u <= in_k) {
                v0 = mg_load_u4_bytes(wr0 + (kwc >> 1), a16);
                v1 = mg_load_u4_bytes(wr1 + (kwc >> 1), a16);
            } else if (kwc + 16u <= in_k) {
                const uint2 lo0 = mg_load_u2_bytes(wr0 + (kwc >> 1), false);
                const uint2 lo1 = mg_load_u2_bytes(wr1 + (kwc >> 1), false);
                v0 = make_uint4(lo0.x, lo0.y, 0u, 0u);
                v1 = make_uint4(lo1.x, lo1.y, 0u, 0u);
            }
            sh.q.s_w[g][wave][sub_r][sub_c ^ ((sub_r >> 1) & 3u)]             = v0;
            sh.q.s_w[g][wave][8u + sub_r][sub_c ^ (((8u + sub_r) >> 1) & 3u)] = v1;
            if (lane < 16u) {
                const uint8_t* sr = (g == 0u ? gs : us) + static_cast<uint64_t>(sr_cl) * nb16;
                sh.q.s_s[g][wave][lane] = mg_load_s_k128_u2(sr, nb16, k_blk, g == 0u ? gs_a8 : us_a8);
            }
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif

        const uint2 sc8g = sh.q.s_s[0][wave][l_idx];
        const uint2 sc8u = sh.q.s_s[1][wave][l_idx];
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t k0 = k_blk + sub * 64u;
            if (k0 >= in_k) break;
            const uint32_t swg = (sub == 0u) ? sc8g.x : sc8g.y;
            const uint32_t swu = (sub == 0u) ? sc8u.x : sc8u.y;
            const float2   g01 = mg_fp8x2_to_f32x2_hw(swg & 0xFFFFu);
            const float2   g23 = mg_fp8x2_to_f32x2_hw(swg >> 16);
            const float2   u01 = mg_fp8x2_to_f32x2_hw(swu & 0xFFFFu);
            const float2   u23 = mg_fp8x2_to_f32x2_hw(swu >> 16);
            const float    scg[4] = {g01.x, g01.y, g23.x, g23.y};
            const float    scu[4] = {u01.x, u01.y, u23.x, u23.y};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t  c_w = (sub * 2u + (ks >> 1)) ^ w_rsh;
                const uint32_t* gp  = reinterpret_cast<const uint32_t*>(&sh.q.s_w[0][wave][l_idx][c_w]);
                const uint32_t* up  = reinterpret_cast<const uint32_t*>(&sh.q.s_w[1][wave][l_idx][c_w]);
                const mg_v8bf16 wfg = mg_u4_to_v8bf16(mg_wmma_nv_decode8_to_u4_bf16(gp[(ks & 1u) * 2u + h_hlf], scg[ks]));
                const mg_v8bf16 wfu = mg_u4_to_v8bf16(mg_wmma_nv_decode8_to_u4_bf16(up[(ks & 1u) * 2u + h_hlf], scu[ks]));
                const uint32_t  kc  = k0 + ks * 16u + h_hlf * 8u;
                const mg_v8bf16 xf  = (mr_ok && kc + 8u <= in_k)
                                          ? mg_u4_to_v8bf16(mg_load_bf8(x_row_ptr + kc, x_a16))
                                          : mg_u4_to_v8bf16(make_uint4(0u, 0u, 0u, 0u));
                accg = mg_wmma_bf16_16x16x16(wfg, xf, accg);
                accu = mg_wmma_bf16_16x16x16(wfu, xf, accu);
            }
        }
    }

    if constexpr (kSk == 2u) {
        mg_lds_barrier();
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            sh.s_red[0][wave][l_idx][h_hlf * 8u + j] = accg[j];
            sh.s_red[1][wave][l_idx][h_hlf * 8u + j] = accu[j];
        }
        mg_lds_barrier();
        if (kw != 0u) return;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t col = h_hlf * 8u + j;
            accg[j] = sh.s_red[0][wave][l_idx][col] + sh.s_red[0][wave + 1u][l_idx][col];
            accu[j] = sh.s_red[1][wave][l_idx][col] + sh.s_red[1][wave + 1u][l_idx][col];
        }
    }
    if (mr_ok) {
        float vals[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float g = bf2f(f2bf_rne(accg[j] * gws2));
            const float u = bf2f(f2bf_rne(accu[j] * uws2));
            vals[j] = (g / (1.0f + expf(-g))) * u;
        }
        mg_wmma_store_row8(out, m0 + l_idx, w_base + h_hlf * 8u, out_n, false, vals);
    }
}

// One-shot 2-rank P2P protocol, same memory model as core/kernels/p2p_allreduce.hip, on a dedicated state:
// block r owns recv row r, flag [parity][r] and seq[r], so the row count may differ between calls.
struct MgArNormParams {
    const uint16_t* in;          // local partial (AR) or the already-summed projection (no AR)
    uint16_t*       sum_out;     // AR result; unused without AR
    const uint16_t* w_post;
    uint16_t*       h;           // residual stream, updated in place
    const uint16_t* w_next;      // next RMSNorm weight (nullptr: none)
    uint16_t*       next_out;    // next RMSNorm output (may equal sum_out)
    uint8_t*        peer_recv;
    const uint8_t*  local_recv;
    uint64_t*       peer_flags;
    uint64_t*       local_flags;
    uint64_t*       seq;
    uint32_t*       err;
    uint64_t        slot_bytes;
    uint64_t        row_stride;  // bytes per row inside a parity slot
    uint64_t        spin_limit;
    uint32_t        rows;
    uint32_t        cols;
    float           post_eps;
    float           next_eps;
};

__device__ __forceinline__ void mg_system_release() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#endif
}

__device__ __forceinline__ void mg_system_acquire() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
}

template <bool kAr>
__global__ __launch_bounds__(256) void mg_ar_norm_kernel(MgArNormParams p) {
    const uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    __shared__ float    lds_a[8];
    __shared__ float    lds_b[8];
    __shared__ uint32_t s_fail[8];

    const uint32_t  tid = threadIdx.x;
    const uint32_t  cols = p.cols;
    const size_t    row = static_cast<size_t>(r) * cols;
    const uint16_t* in_row = p.in + row;
    const uint16_t* peer_row = nullptr;

    if constexpr (kAr) {
        const uint64_t epoch  = p.seq[r] + 1u;
        const uint64_t parity = epoch & 1u;
        const uint64_t off    = parity * p.slot_bytes + r * p.row_stride;
        const uint4*   src    = reinterpret_cast<const uint4*>(in_row);
        uint4*         dst    = reinterpret_cast<uint4*>(p.peer_recv + off);
        for (uint32_t v = tid; v < cols / 8u; v += 256u) dst[v] = src[v];

        mg_system_release();
        mg_lds_barrier();  // every wave has read seq[r] and pushed

        const uint64_t slot = (parity * k_p2p::kP2PMaxBlocks + r) * k_p2p::kP2PFlagStrideU64;
        if (tid == 0u) {
            __hip_atomic_store(p.peer_flags + slot, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            p.seq[r] = epoch;
        }
        uint64_t spins = 0u;
        uint32_t fail  = 0u;
        while (__hip_atomic_load(p.local_flags + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
            ++spins;
            if (p.spin_limit != 0u && spins >= p.spin_limit) {
                fail = 1u;
                break;
            }
        }
        mg_system_acquire();
        if ((tid & 31u) == 0u) {
            s_fail[tid >> 5] = fail;
            if (fail != 0u) {
                __hip_atomic_fetch_or(p.err, k_p2p::kP2PErrSpinTimeout, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        mg_lds_barrier();
        uint32_t any = 0u;  // block-uniform, so no wave can skip a later barrier alone
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) any |= s_fail[w];
        if (any != 0u) return;
        peer_row = reinterpret_cast<const uint16_t*>(p.local_recv + off);
    }

    // Projection row (AR: local + peer, rounded to BF16 exactly like the standalone AllReduce) and its sum of
    // squares, in the element order of `mg_centered_rmsnorm_kernel`.
    float sum_sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        uint16_t bits = in_row[c];
        if constexpr (kAr) {
            bits = f2bf_rne(bf2f(bits) + bf2f(peer_row[c]));
            p.sum_out[row + c] = bits;
        }
        const float v = bf2f(bits);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total   = mg_block_sum_256(sum_sq, lds_a);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(cols) + p.post_eps);

    const uint16_t* proj = kAr ? p.sum_out + row : in_row;
    uint16_t*       h    = p.h + row;
    float sum_h = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float    normed = (bf2f(proj[c]) * inv_rms) * (1.0f + bf2f(p.w_post[c]));
        const uint16_t y      = f2bf_rne(bf2f(h[c]) + normed);
        h[c] = y;
        const float v = bf2f(y);
        sum_h = fmaf(v, v, sum_h);
    }
    if (p.next_out == nullptr) return;

    const float total_h = mg_block_sum_256(sum_h, lds_b);
    const float inv_h   = 1.0f / sqrtf(total_h / static_cast<float>(cols) + p.next_eps);
    for (uint32_t c = tid; c < cols; c += 256u) {
        p.next_out[row + c] = f2bf_rne((bf2f(h[c]) * inv_h) * (1.0f + bf2f(p.w_next[c])));
    }
}

// ============================================================================
// Embed, Dequant, KV Write, Causal GQA+Gate Attention, Argmax, BF16 Add
// ============================================================================

__global__ __launch_bounds__(256) void mg_embed_nvfp4_kernel(
    const int32_t* __restrict__ token_ids, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2, uint16_t* __restrict__ out,
    uint32_t rows, uint32_t hidden_size, uint32_t vocab_begin, uint32_t vocab_local,
    bool apply_embed_norm, float rms_eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];

    const int32_t tok = token_ids[r];
    uint16_t* o_row = out + static_cast<size_t>(r) * hidden_size;
    const bool in_shard = tok >= 0 && static_cast<uint32_t>(tok) >= vocab_begin &&
                          static_cast<uint32_t>(tok) < vocab_begin + vocab_local;
    if (!in_shard) {
        for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
            o_row[c] = 0u;
        }
        return;
    }

    const uint32_t local_row = static_cast<uint32_t>(tok) - vocab_begin;
    const uint8_t* w_row     = weight + static_cast<size_t>(local_row) * (hidden_size >> 1);
    const uint8_t* s_row     = block_scale + static_cast<size_t>(local_row) * (hidden_size >> 4);

    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const uint8_t packed = w_row[c >> 1];
        const uint32_t nib   = ((c & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4) & 0xFu);
        const float sc       = fp8_e4m3_to_f32(s_row[c >> 4]) * weight_scale_2;
        const float val      = nv_e2m1_to_f32(nib) * sc;
        if (apply_embed_norm) {
            sum_sq = fmaf(val, val, sum_sq);
        } else {
            o_row[c] = f2bf_rne(val);
        }
    }

    if (!apply_embed_norm) return;

    const float total   = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(hidden_size) + rms_eps);
    for (uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        const uint8_t packed = w_row[c >> 1];
        const uint32_t nib   = ((c & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4) & 0xFu);
        const float sc       = fp8_e4m3_to_f32(s_row[c >> 4]) * weight_scale_2;
        const float val      = nv_e2m1_to_f32(nib) * sc;
        o_row[c] = f2bf_rne(val * inv_rms);
    }
}

__global__ __launch_bounds__(256) void mg_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ block_scale,
    float weight_scale_2, uint16_t* __restrict__ out,
    uint32_t row_begin, uint32_t nrows, uint32_t in_k) {
    const uint32_t r = blockIdx.y;
    if (r >= nrows) return;
    const uint32_t pair_col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t half_k   = in_k >> 1;
    if (pair_col >= half_k) return;

    const uint32_t src_row = row_begin + r;
    const uint8_t  packed  = weight[static_cast<size_t>(src_row) * half_k + pair_col];
    const float    sc      = fp8_e4m3_to_f32(block_scale[static_cast<size_t>(src_row) * (in_k >> 4) + (pair_col >> 3)]) *
                             weight_scale_2;
    const float    v0      = nv_e2m1_to_f32(packed & 0xFu) * sc;
    const float    v1      = nv_e2m1_to_f32((packed >> 4) & 0xFu) * sc;
    uint16_t*      o_row   = out + static_cast<size_t>(r) * in_k;
    const uint32_t k0      = pair_col << 1;
    o_row[k0]      = f2bf_rne(v0);
    o_row[k0 + 1u] = f2bf_rne(v1);
}

__global__ __launch_bounds__(256) void mg_kv_write_kernel(
    const uint16_t* __restrict__ k_step, const uint16_t* __restrict__ v_step,
    uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
    uint32_t rows, uint32_t kv_dim, uint32_t pos0_val, const uint32_t* __restrict__ d_pos0,
    uint32_t cache_cap, bool is_ring) {
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    if (is_ring && (rows - r) > cache_cap) return;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= kv_dim) return;
    const uint32_t pos0     = d_pos0 ? *d_pos0 : pos0_val;
    const uint32_t dst_slot = is_ring ? ((pos0 + r) % cache_cap) : (pos0 + r);
    if (dst_slot >= cache_cap) return;
    const size_t src_off = static_cast<size_t>(r) * kv_dim + c;
    const size_t dst_off = static_cast<size_t>(dst_slot) * kv_dim + c;
    k_cache[dst_off] = k_step[src_off];
    v_cache[dst_off] = v_step[src_off];
}

// Commits accepted (potentially non-contiguous) verify rows from separate `k_step`/`v_step` staging
// into `k_cache`/`v_cache` starting at `base_pos`. `d_path` layout: `[count, base_pos, path[0..count-1]]`.
__global__ __launch_bounds__(256) void mg_kv_commit_path_kernel(
    const uint16_t* __restrict__ k_step, const uint16_t* __restrict__ v_step,
    uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
    const uint32_t* __restrict__ d_path, uint32_t max_rows,
    uint32_t kv_dim, uint32_t cache_cap, bool is_ring) {
    const uint32_t count = d_path[0];
    const uint32_t r     = blockIdx.y;
    if (r >= count || r >= max_rows) return;
    if (is_ring && (count - r) > cache_cap) return;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= kv_dim) return;
    const uint32_t base_pos = d_path[1];
    const uint32_t src_row  = d_path[2u + r];
    const uint32_t dst_slot = is_ring ? ((base_pos + r) % cache_cap) : (base_pos + r);
    if (dst_slot >= cache_cap) return;
    const size_t src_off = static_cast<size_t>(src_row) * kv_dim + c;
    const size_t dst_off = static_cast<size_t>(dst_slot) * kv_dim + c;
    k_cache[dst_off] = k_step[src_off];
    v_cache[dst_off] = v_step[src_off];
}

__device__ __forceinline__ float4 mg_ld_bf4_u2(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bf2f(static_cast<uint16_t>(u.x & 0xFFFFu)),
                       bf2f(static_cast<uint16_t>(u.x >> 16)),
                       bf2f(static_cast<uint16_t>(u.y & 0xFFFFu)),
                       bf2f(static_cast<uint16_t>(u.y >> 16)));
}

__device__ __forceinline__ void mg_st_bf4_u2(uint16_t* p, float4 v) {
    const uint32_t lo = static_cast<uint32_t>(f2bf_rne(v.x)) | (static_cast<uint32_t>(f2bf_rne(v.y)) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2bf_rne(v.z)) | (static_cast<uint32_t>(f2bf_rne(v.w)) << 16);
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t mg_splitk_active(uint32_t n_vis) {
    const uint32_t want = (n_vis + 63u) >> 6;
    if (want <= 1u) return 1u;
    return (want < kMgAttnMaxSplits) ? want : kMgAttnMaxSplits;
}

// IEEE-strict Wave32 Split-KV GQA Decode/Verify Attention (`head_dim == 128`, 4 Q-heads per block).
// Zero LDS barriers in KV loop, 0-ULP rows-exact (`active_splits` & `[lo, hi)` depend ONLY on `(start_kp, pos)`),
// HipGraph-invariant via `d_pos0` / `d_tree_depth` / `d_tree_ancestors` and 1-instruction early exit on inactive splits.
__global__ __launch_bounds__(128) void mg_gqa_attn_splitk_dh128_kernel(
    const uint16_t* __restrict__ q_buf, const uint16_t* __restrict__ k_step,
    const uint16_t* __restrict__ v_step, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, float* __restrict__ partial_f32,
    uint32_t rows, uint32_t num_heads, uint32_t num_kv_heads, uint32_t pos0_val,
    const uint32_t* __restrict__ d_pos0, const uint32_t* __restrict__ d_tree_depth,
    const uint32_t* __restrict__ d_tree_ancestors,
    uint32_t cache_cap, uint32_t sliding_window, bool is_full) {
    constexpr uint32_t kDh = 128u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = blockIdx.x * 4u + wave;
    const uint32_t r    = blockIdx.y;
    const uint32_t sp   = blockIdx.z;
    if (h >= num_heads || r >= rows || sp >= kMgAttnMaxSplits) return;

    const uint32_t pos0          = d_pos0 ? *d_pos0 : pos0_val;
    const uint32_t pos           = d_tree_depth ? d_tree_depth[r] : (pos0 + r);
    const uint32_t start_kp      = is_full ? 0u : ((pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u);
    const uint32_t n_vis         = pos - start_kp + 1u;
    const uint32_t active_splits = mg_splitk_active(n_vis);
    if (sp >= active_splits) return;

    const uint32_t chunk = (n_vis + active_splits - 1u) / active_splits;
    const uint32_t lo    = start_kp + sp * chunk;
    const uint32_t hi    = (lo + chunk < pos + 1u) ? (lo + chunk) : (pos + 1u);

    uint32_t rem_mask = 0u;
    if (d_tree_ancestors && hi > pos0) {
        rem_mask = d_tree_ancestors[r];
        const uint32_t skip = (lo > pos0) ? (lo - pos0) : 0u;
        for (uint32_t s = 0u; s < skip; ++s) {
            rem_mask &= (rem_mask - 1u);
        }
    }

    const uint32_t kvh    = h / (num_heads / num_kv_heads);
    const size_t   kv_dim = static_cast<size_t>(num_kv_heads) * kDh;
    const uint32_t d0     = lane * 4u;
    const size_t   q_off  = (static_cast<size_t>(r) * num_heads + h) * kDh + d0;
    const float4   qv     = mg_ld_bf4_u2(q_buf + q_off);
    constexpr float kLog2E = 1.44269504088896340736f;
    const float    scale_log2 = (1.0f / sqrtf(static_cast<float>(kDh))) * kLog2E;

    float  m_run = -__builtin_inff();
    float  l_run = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t kp = lo; kp < hi; ++kp) {
        const uint16_t* k_ptr;
        const uint16_t* v_ptr;
        if (kp >= pos0) {
            uint32_t step_row = kp - pos0;
            if (d_tree_ancestors) {
                step_row = (rem_mask != 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(rem_mask)) - 1) : 0u;
                rem_mask &= (rem_mask - 1u);
            }
            const size_t step_off = static_cast<size_t>(step_row) * kv_dim + static_cast<size_t>(kvh) * kDh + d0;
            k_ptr = k_step + step_off;
            v_ptr = v_step + step_off;
        } else {
            const uint32_t slot  = is_full ? kp : (kp % cache_cap);
            const size_t   c_off = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * kDh + d0;
            k_ptr = k_cache + c_off;
            v_ptr = v_cache + c_off;
        }
        const float4 kv = mg_ld_bf4_u2(k_ptr);
        const float4 vv = mg_ld_bf4_u2(v_ptr);

        const float prod  = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        const float score = wave32_sum(prod) * scale_log2;
        if (score > m_run) {
            const float alpha = (m_run == -__builtin_inff()) ? 0.0f : exp2f(m_run - score);
            l_run   *= alpha;
            o_acc.x *= alpha;
            o_acc.y *= alpha;
            o_acc.z *= alpha;
            o_acc.w *= alpha;
            m_run    = score;
        }
        const float p = exp2f(score - m_run);
        l_run   += p;
        o_acc.x  = fmaf(p, vv.x, o_acc.x);
        o_acc.y  = fmaf(p, vv.y, o_acc.y);
        o_acc.z  = fmaf(p, vv.z, o_acc.z);
        o_acc.w  = fmaf(p, vv.w, o_acc.w);
    }

    const size_t p_off = ((static_cast<size_t>(r) * num_heads + h) * kMgAttnMaxSplits + sp) * kMgAttnSplitStrideF;
    *reinterpret_cast<float4*>(partial_f32 + p_off + d0) = o_acc;
    if (lane == 0u) {
        partial_f32[p_off + kDh]      = m_run;
        partial_f32[p_off + kDh + 1u] = l_run;
    }
}

// Strict ascending Split-KV combine + fused `sigmoid(gate)` epilogue (`head_dim == 128`).
__global__ __launch_bounds__(128) void mg_gqa_attn_combine_dh128_kernel(
    const float* __restrict__ partial_f32, const uint16_t* __restrict__ gate_buf,
    uint16_t* __restrict__ out_buf, uint32_t rows, uint32_t num_heads, uint32_t pos0_val,
    const uint32_t* __restrict__ d_pos0, const uint32_t* __restrict__ d_tree_depth,
    uint32_t sliding_window, bool is_full) {
    constexpr uint32_t kDh = 128u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = blockIdx.x * 4u + wave;
    const uint32_t r    = blockIdx.y;
    if (h >= num_heads || r >= rows) return;

    const uint32_t pos0          = d_pos0 ? *d_pos0 : pos0_val;
    const uint32_t pos           = d_tree_depth ? d_tree_depth[r] : (pos0 + r);
    const uint32_t start_kp      = is_full ? 0u : ((pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u);
    const uint32_t n_vis         = pos - start_kp + 1u;
    const uint32_t active_splits = mg_splitk_active(n_vis);

    const uint32_t d0 = lane * 4u;
    const size_t base = (static_cast<size_t>(r) * num_heads + h) * kMgAttnMaxSplits * kMgAttnSplitStrideF;

    float  m_acc = -__builtin_inff();
    float  l_acc = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t sp = 0u; sp < active_splits; ++sp) {
        const size_t p_off = base + static_cast<size_t>(sp) * kMgAttnSplitStrideF;
        const float  ms    = partial_f32[p_off + kDh];
        const float  ls    = partial_f32[p_off + kDh + 1u];
        if (ls <= 0.0f) continue;
        const float4 os    = *reinterpret_cast<const float4*>(partial_f32 + p_off + d0);
        const float  m_new = fmaxf(m_acc, ms);
        const float  a_old = (m_acc == -__builtin_inff()) ? 0.0f : exp2f(m_acc - m_new);
        const float  a_new = exp2f(ms - m_new);
        l_acc   = fmaf(l_acc, a_old, ls * a_new);
        o_acc.x = fmaf(o_acc.x, a_old, os.x * a_new);
        o_acc.y = fmaf(o_acc.y, a_old, os.y * a_new);
        o_acc.z = fmaf(o_acc.z, a_old, os.z * a_new);
        o_acc.w = fmaf(o_acc.w, a_old, os.w * a_new);
        m_acc   = m_new;
    }

    const float  inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    const size_t q_off = (static_cast<size_t>(r) * num_heads + h) * kDh + d0;
    const float4 gv    = mg_ld_bf4_u2(gate_buf + q_off);
    const float4 res   = make_float4(
        (o_acc.x * inv_l) * (1.0f / (1.0f + expf(-gv.x))),
        (o_acc.y * inv_l) * (1.0f / (1.0f + expf(-gv.y))),
        (o_acc.z * inv_l) * (1.0f / (1.0f + expf(-gv.z))),
        (o_acc.w * inv_l) * (1.0f / (1.0f + expf(-gv.w))));
    mg_st_bf4_u2(out_buf + q_off, res);
}

// Causal GQA attention + fused sigmoid(gate) output.
// Grid: (num_heads, rows), Block: 128 threads (4 waves, wave32). Zero private arrays (`PRIV=0`).
// Supports any even head_dim <= 256 (Muse-Glimmer uses head_dim == 128 -> 1 thread per dim element!).
__global__ __launch_bounds__(128) void mg_gqa_attn_kernel(
    const uint16_t* __restrict__ q_buf, const uint16_t* __restrict__ gate_buf,
    const uint16_t* __restrict__ k_step, const uint16_t* __restrict__ v_step,
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ out_buf, uint32_t rows, uint32_t num_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t pos0, const uint32_t* __restrict__ d_tree_depth,
    const uint32_t* __restrict__ d_tree_ancestors,
    uint32_t cache_cap, uint32_t sliding_window, bool is_full) {
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (h >= num_heads || r >= rows) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t wave     = tid >> 5;
    const uint32_t kvh      = h / (num_heads / num_kv_heads);
    const size_t   kv_dim   = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t   q_off    = (static_cast<size_t>(r) * num_heads + h) * head_dim;
    const uint32_t pos      = d_tree_depth ? d_tree_depth[r] : (pos0 + r);
    const uint32_t start_kp = is_full ? 0u : ((pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u);
    const float    scale    = 1.0f / sqrtf(static_cast<float>(head_dim));

    uint32_t rem_mask = 0u;
    if (d_tree_ancestors) {
        rem_mask = d_tree_ancestors[r];
        const uint32_t skip = (start_kp > pos0) ? (start_kp - pos0) : 0u;
        for (uint32_t s = 0u; s < skip; ++s) {
            rem_mask &= (rem_mask - 1u);
        }
    }

    __shared__ float lds_w[2][4];

    // Fast path for head_dim <= 128 (Muse-Glimmer head_dim == 128, and tiny tests head_dim == 4..128):
    // each active thread owns exactly one dimension `tid` in registers -> zero local/scratch memory!
    const bool  active = tid < head_dim;
    const float qv     = active ? bf2f(q_buf[q_off + tid]) : 0.0f;
    float       m_run  = -__builtin_inff();
    float       l_run  = 0.0f;
    float       o_acc  = 0.0f;

    for (uint32_t kp = start_kp; kp <= pos; ++kp) {
        const uint16_t* k_row;
        const uint16_t* v_row;
        if (kp >= pos0) {
            uint32_t step_row = kp - pos0;
            if (d_tree_ancestors) {
                step_row = (rem_mask != 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(rem_mask)) - 1) : 0u;
                rem_mask &= (rem_mask - 1u);
            }
            const size_t step_off = static_cast<size_t>(step_row) * kv_dim + static_cast<size_t>(kvh) * head_dim;
            k_row = k_step + step_off;
            v_row = v_step + step_off;
        } else {
            const uint32_t slot   = is_full ? kp : (kp % cache_cap);
            const size_t   c_off  = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * head_dim;
            k_row = k_cache + c_off;
            v_row = v_cache + c_off;
        }

        const float kv = active ? bf2f(k_row[tid]) : 0.0f;
        const float vv = active ? bf2f(v_row[tid]) : 0.0f;

        const uint32_t b  = kp & 1u;
        const float    ws = wave32_sum(qv * kv);
        if (lane == 0u) lds_w[b][wave] = ws;
        mg_lds_barrier();
        float dot = (lane < 4u) ? lds_w[b][lane] : 0.0f;
        dot = wave32_sum(dot);
        const float score = dot * scale;

        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -__builtin_inff()) ? 0.0f : expf(m_run - m_new);
        const float p     = expf(score - m_new);
        l_run = fmaf(l_run, alpha, p);
        o_acc = fmaf(o_acc, alpha, p * vv);
        m_run = m_new;
    }

    if (active) {
        const float attn_v = (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
        const float g_v    = bf2f(gate_buf[q_off + tid]);
        const float sig    = 1.0f / (1.0f + expf(-g_v));
        out_buf[q_off + tid] = f2bf_rne(attn_v * sig);
    }
}

__global__ __launch_bounds__(256) void mg_argmax_f32_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals, uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset) {
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + static_cast<size_t>(r) * vocab_local;

    float   bv = -__builtin_inff();
    int32_t bi = -1;
    for (uint32_t j = threadIdx.x; j < vocab_local; j += 256u) {
        float v = row[j];
        if (v != v) v = -__builtin_inff();
        const int32_t gid = static_cast<int32_t>(vocab_offset + j);
        if (mg_arg_better(v, gid, bv, bi)) {
            bv = v;
            bi = gid;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (mg_arg_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    if (lane == 0u) {
        s_v[wave] = bv;
        s_i[wave] = bi;
    }
    mg_lds_barrier();
    if (threadIdx.x == 0u) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (mg_arg_better(s_v[w], s_i[w], fv, fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_ids[r]  = (fi >= 0) ? fi : static_cast<int32_t>(vocab_offset);
        out_vals[r] = fv;
    }
}

__global__ __launch_bounds__(256) void mg_bf16_add_inplace_kernel(
    uint16_t* dst, const uint16_t* src, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    dst[i] = f2bf_rne(bf2f(dst[i]) + bf2f(src[i]));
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

Status launch_mg_rmsnorm_noscale(HipStream& stream, DeviceView x_bf16, DeviceView out_bf16,
                                 uint32_t rows, uint32_t cols, float eps, float scale) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !out_bf16.dev_ptr || x_bf16.size < bytes || out_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_rmsnorm_noscale: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_rmsnorm_noscale_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, cols, eps, scale);
    return hip_check_launch("mg_rmsnorm_noscale_kernel");
}

Status launch_mg_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !out_bf16.dev_ptr ||
        x_bf16.size < bytes || out_bf16.size < bytes || w_bf16.size < static_cast<uint64_t>(cols) * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_centered_rmsnorm: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_centered_rmsnorm_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), rows, cols, eps, false);
    return hip_check_launch("mg_centered_rmsnorm_kernel");
}

Status launch_mg_residual_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                           DeviceView h_bf16, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !h_bf16.dev_ptr ||
        x_bf16.size < bytes || h_bf16.size < bytes || w_bf16.size < static_cast<uint64_t>(cols) * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_residual_centered_rmsnorm: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_centered_rmsnorm_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<uint16_t*>(h_bf16.dev_ptr), rows, cols, eps, true);
    return hip_check_launch("mg_residual_centered_rmsnorm_kernel");
}

Status launch_mg_standard_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !out_bf16.dev_ptr ||
        x_bf16.size < bytes || out_bf16.size < bytes || w_bf16.size < static_cast<uint64_t>(cols) * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_standard_rmsnorm: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_standard_rmsnorm_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), rows, cols, eps);
    return hip_check_launch("mg_standard_rmsnorm_kernel");
}

Status launch_mg_qk_norm_rope(HipStream& stream, DeviceView x_bf16, uint32_t rows, uint32_t num_heads,
                              uint32_t head_dim, uint32_t pos0, float eps, float qk_scale,
                              float rope_theta, bool apply_rope, DeviceView d_pos0,
                              DeviceView d_tree_depth) {
    if (rows == 0u || num_heads == 0u) return Status::Ok();
    if (head_dim == 0u || (head_dim & 1u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: head_dim must be positive even");
    }
    if (apply_rope && (!std::isfinite(rope_theta) || !(rope_theta > 0.0f))) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: rope_theta must be finite > 0");
    }
    if (d_pos0.dev_ptr && d_pos0.size < sizeof(uint32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: d_pos0 too small");
    }
    if (d_tree_depth.dev_ptr && d_tree_depth.size < static_cast<uint64_t>(rows) * sizeof(uint32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: d_tree_depth too small");
    }
    const uint64_t total_heads_u64 = static_cast<uint64_t>(rows) * num_heads;
    if (total_heads_u64 > std::numeric_limits<uint32_t>::max()) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: rows * num_heads overflow");
    }
    const uint64_t bytes = total_heads_u64 * head_dim * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || x_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: buffer too small");
    }
    const float log_rope_theta = apply_rope ? std::log(rope_theta) : 0.0f;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(total_heads_u64), 1u, 128u);
    hipLaunchKernelGGL(mg_qk_norm_rope_kernel, dim3(gx), dim3(128u), 0, raw_stream(stream),
                       static_cast<uint16_t*>(x_bf16.dev_ptr), rows, num_heads, head_dim, pos0,
                       static_cast<const uint32_t*>(d_pos0.dev_ptr),
                       static_cast<const uint32_t*>(d_tree_depth.dev_ptr),
                       eps, qk_scale, log_rope_theta, apply_rope);
    return hip_check_launch("mg_qk_norm_rope_kernel");
}

Status launch_mg_gated_sigmoid_mul(HipStream& stream, DeviceView attn_bf16, DeviceView gate_bf16,
                                   DeviceView out_bf16, uint32_t count) {
    if (count == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(uint16_t);
    if (!attn_bf16.dev_ptr || !gate_bf16.dev_ptr || !out_bf16.dev_ptr ||
        attn_bf16.size < bytes || gate_bf16.size < bytes || out_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gated_sigmoid_mul: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_gated_sigmoid_mul_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(attn_bf16.dev_ptr), static_cast<const uint16_t*>(gate_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), count);
    return hip_check_launch("mg_gated_sigmoid_mul_kernel");
}

Status launch_mg_swiglu(HipStream& stream, DeviceView gate_bf16, DeviceView up_bf16,
                        DeviceView out_bf16, uint32_t count) {
    if (count == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(uint16_t);
    if (!gate_bf16.dev_ptr || !up_bf16.dev_ptr || !out_bf16.dev_ptr ||
        gate_bf16.size < bytes || up_bf16.size < bytes || out_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_swiglu: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_swiglu_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(gate_bf16.dev_ptr), static_cast<const uint16_t*>(up_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), count);
    return hip_check_launch("mg_swiglu_kernel");
}

Status launch_mg_logit_softcap(HipStream& stream, DeviceView logits_f32, DeviceView out_f32,
                               uint32_t count, float output_multiplier, float softcap) {
    if (count == 0u) return Status::Ok();
    if (!std::isfinite(softcap) || !(softcap > 0.0f) || !std::isfinite(output_multiplier)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_logit_softcap: softcap/multiplier must be finite > 0");
    }
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(float);
    if (!logits_f32.dev_ptr || !out_f32.dev_ptr || logits_f32.size < bytes || out_f32.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_logit_softcap: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_logit_softcap_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr), static_cast<float*>(out_f32.dev_ptr),
                       count, output_multiplier, softcap);
    return hip_check_launch("mg_logit_softcap_kernel");
}

Status launch_mg_nvfp4_gemv(HipStream& stream, DeviceView x_bf16, DeviceView weight_u8,
                            DeviceView block_scale_f8, float weight_scale_2, DeviceView out_buf,
                            uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32) {
    if (rows_m == 0u || out_n == 0u) return Status::Ok();
    if (in_k == 0u || (in_k % 16u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: in_k must be a positive multiple of 16");
    }
    if (!std::isfinite(weight_scale_2) || !(weight_scale_2 > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: weight_scale_2 must be finite > 0");
    }
    const uint64_t x_bytes = static_cast<uint64_t>(rows_m) * in_k * sizeof(uint16_t);
    const uint64_t w_bytes = static_cast<uint64_t>(out_n) * (in_k / 2u);
    const uint64_t s_bytes = static_cast<uint64_t>(out_n) * (in_k / 16u);
    const uint64_t o_bytes = static_cast<uint64_t>(rows_m) * out_n * (out_is_f32 ? sizeof(float) : sizeof(uint16_t));
    if (!x_bf16.dev_ptr || !weight_u8.dev_ptr || !block_scale_f8.dev_ptr || !out_buf.dev_ptr ||
        x_bf16.size < x_bytes || weight_u8.size < w_bytes || block_scale_f8.size < s_bytes ||
        out_buf.size < o_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: buffer too small");
    }
    if ((reinterpret_cast<uintptr_t>(weight_u8.dev_ptr) & 7u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: weight_u8 must be 8-byte aligned");
    }
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(x_bf16.dev_ptr) & 15u) == 0u) && ((in_k & 7u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(weight_u8.dev_ptr) & 15u) == 0u) && ((in_k & 31u) == 0u);
    const bool s_a8  = ((reinterpret_cast<uintptr_t>(block_scale_f8.dev_ptr) & 7u) == 0u) && (((in_k >> 4) & 7u) == 0u);

    // Hardware gfx1201 BF16 WMMA NVFP4 W4A16 path: 0-ULP rows-exact across ALL rows_m (M=1 == M=2..N)!
    // Split-K choice depends ONLY on weight dimensions (out_n, in_k), never on rows_m.
    const uint32_t gy = (rows_m + 15u) / 16u;
    const uint32_t split_k = mg_w7_gemv_split_k(out_n, in_k);
    if (split_k == 4u) {
        const uint32_t gx = kernels::avoid_2048_wave_stall((out_n + 15u) / 16u, gy, 128u);
        hipLaunchKernelGGL(mg_nvfp4_wmma_bm16_sk4_kernel, dim3(gx, gy), dim3(128u), 0, raw_stream(stream),
                           static_cast<const uint16_t*>(x_bf16.dev_ptr),
                           static_cast<const uint8_t*>(weight_u8.dev_ptr),
                           static_cast<const uint8_t*>(block_scale_f8.dev_ptr),
                           weight_scale_2, out_buf.dev_ptr, rows_m, out_n, in_k,
                           out_is_f32, x_a16, w_a16, s_a8);
        return hip_check_launch("mg_nvfp4_wmma_bm16_sk4_kernel");
    }
    auto launch_n64 = [&]<uint32_t kSk>() {
        constexpr uint32_t kBn = 64u / kSk;
        const uint32_t gx = kernels::avoid_2048_wave_stall((out_n + kBn - 1u) / kBn, gy, 128u);
        hipLaunchKernelGGL(mg_nvfp4_wmma_bm16_n64_kernel<kSk>, dim3(gx, gy), dim3(128u), 0, raw_stream(stream),
                           static_cast<const uint16_t*>(x_bf16.dev_ptr),
                           static_cast<const uint8_t*>(weight_u8.dev_ptr),
                           static_cast<const uint8_t*>(block_scale_f8.dev_ptr),
                           weight_scale_2, out_buf.dev_ptr, rows_m, out_n, in_k,
                           out_is_f32, x_a16, w_a16, s_a8);
    };
    if (split_k == 2u) launch_n64.template operator()<2u>();
    else               launch_n64.template operator()<1u>();
    return hip_check_launch("mg_nvfp4_wmma_bm16_n64_kernel");
}

Status launch_mg_embed_nvfp4(HipStream& stream, DeviceView token_ids_i32, DeviceView weight_u8,
                             DeviceView block_scale_f8, float weight_scale_2, DeviceView out_bf16,
                             uint32_t rows, uint32_t hidden_size, uint32_t vocab_begin,
                             uint32_t vocab_local, bool apply_embed_norm, float rms_eps) {
    if (rows == 0u) return Status::Ok();
    if (hidden_size == 0u || (hidden_size % 16u) != 0u || vocab_local == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_embed_nvfp4: invalid geometry");
    }
    if (!std::isfinite(weight_scale_2) || !(weight_scale_2 > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_embed_nvfp4: weight_scale_2 must be finite > 0");
    }
    const uint64_t t_bytes = static_cast<uint64_t>(rows) * sizeof(int32_t);
    const uint64_t w_bytes = static_cast<uint64_t>(vocab_local) * (hidden_size / 2u);
    const uint64_t s_bytes = static_cast<uint64_t>(vocab_local) * (hidden_size / 16u);
    const uint64_t o_bytes = static_cast<uint64_t>(rows) * hidden_size * sizeof(uint16_t);
    if (!token_ids_i32.dev_ptr || !weight_u8.dev_ptr || !block_scale_f8.dev_ptr || !out_bf16.dev_ptr ||
        token_ids_i32.size < t_bytes || weight_u8.size < w_bytes || block_scale_f8.size < s_bytes ||
        out_bf16.size < o_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_embed_nvfp4: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_embed_nvfp4_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const int32_t*>(token_ids_i32.dev_ptr),
                       static_cast<const uint8_t*>(weight_u8.dev_ptr),
                       static_cast<const uint8_t*>(block_scale_f8.dev_ptr),
                       weight_scale_2, static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, hidden_size, vocab_begin, vocab_local, apply_embed_norm, rms_eps);
    return hip_check_launch("mg_embed_nvfp4_kernel");
}

Status launch_mg_dequant_nvfp4_to_bf16(HipStream& stream, DeviceView weight_u8,
                                       DeviceView block_scale_f8, float weight_scale_2,
                                       DeviceView out_bf16, uint32_t row_begin, uint32_t nrows,
                                       uint32_t in_k) {
    if (nrows == 0u) return Status::Ok();
    if (in_k == 0u || (in_k % 16u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_dequant_nvfp4_to_bf16: in_k % 16 != 0");
    }
    if (!std::isfinite(weight_scale_2) || !(weight_scale_2 > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_dequant_nvfp4_to_bf16: bad weight_scale_2");
    }
    const uint64_t end_row = static_cast<uint64_t>(row_begin) + nrows;
    const uint64_t w_need  = end_row * (in_k / 2u);
    const uint64_t s_need  = end_row * (in_k / 16u);
    const uint64_t o_need  = static_cast<uint64_t>(nrows) * in_k * sizeof(uint16_t);
    if (!weight_u8.dev_ptr || !block_scale_f8.dev_ptr || !out_bf16.dev_ptr ||
        weight_u8.size < w_need || block_scale_f8.size < s_need || out_bf16.size < o_need) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_dequant_nvfp4_to_bf16: buffer too small");
    }
    const uint64_t pairs  = in_k / 2u;
    const uint32_t gx_raw = static_cast<uint32_t>((pairs + 255ULL) / 256ULL);
    const uint32_t gx     = kernels::avoid_2048_wave_stall(gx_raw, nrows, 256u);
    hipLaunchKernelGGL(mg_dequant_nvfp4_to_bf16_kernel, dim3(gx, nrows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint8_t*>(weight_u8.dev_ptr),
                       static_cast<const uint8_t*>(block_scale_f8.dev_ptr),
                       weight_scale_2, static_cast<uint16_t*>(out_bf16.dev_ptr),
                       row_begin, nrows, in_k);
    return hip_check_launch("mg_dequant_nvfp4_to_bf16_kernel");
}

Status launch_mg_kv_write(HipStream& stream, DeviceView k_step_bf16, DeviceView v_step_bf16,
                          DeviceView k_cache_bf16, DeviceView v_cache_bf16, uint32_t rows,
                          uint32_t num_kv_heads, uint32_t head_dim, uint32_t pos0,
                          uint32_t cache_cap, bool is_ring, DeviceView d_pos0) {
    if (rows == 0u) return Status::Ok();
    if (num_kv_heads == 0u || head_dim == 0u || cache_cap == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_kv_write: invalid geometry");
    }
    if (d_pos0.dev_ptr && d_pos0.size < sizeof(uint32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_kv_write: d_pos0 too small");
    }
    if (!d_pos0.dev_ptr && !is_ring && static_cast<uint64_t>(pos0) + rows > cache_cap) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_kv_write: linear cache overflow");
    }
    const uint64_t kv_dim     = static_cast<uint64_t>(num_kv_heads) * head_dim;
    const uint64_t step_bytes = static_cast<uint64_t>(rows) * kv_dim * sizeof(uint16_t);
    const uint64_t cap_bytes  = static_cast<uint64_t>(cache_cap) * kv_dim * sizeof(uint16_t);
    if (!k_step_bf16.dev_ptr || !v_step_bf16.dev_ptr || !k_cache_bf16.dev_ptr || !v_cache_bf16.dev_ptr ||
        k_step_bf16.size < step_bytes || v_step_bf16.size < step_bytes ||
        k_cache_bf16.size < cap_bytes || v_cache_bf16.size < cap_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_kv_write: buffer too small");
    }
    const uint32_t gx_raw = static_cast<uint32_t>((kv_dim + 255ULL) / 256ULL);
    const uint32_t gx     = kernels::avoid_2048_wave_stall(gx_raw, rows, 256u);
    hipLaunchKernelGGL(mg_kv_write_kernel, dim3(gx, rows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(k_step_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_step_bf16.dev_ptr),
                       static_cast<uint16_t*>(k_cache_bf16.dev_ptr),
                       static_cast<uint16_t*>(v_cache_bf16.dev_ptr),
                       rows, static_cast<uint32_t>(kv_dim), pos0,
                       static_cast<const uint32_t*>(d_pos0.dev_ptr), cache_cap, is_ring);
    return hip_check_launch("mg_kv_write_kernel");
}

Status launch_mg_kv_commit_path(HipStream& stream, DeviceView k_step_bf16, DeviceView v_step_bf16,
                                DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                                DeviceView d_path_u32, uint32_t max_rows, uint32_t num_kv_heads,
                                uint32_t head_dim, uint32_t cache_cap, bool is_ring) {
    if (max_rows == 0u) return Status::Ok();
    if (num_kv_heads == 0u || head_dim == 0u || cache_cap == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_kv_commit_path: invalid geometry");
    }
    const uint64_t kv_dim     = static_cast<uint64_t>(num_kv_heads) * head_dim;
    const uint64_t step_bytes = kv_dim * sizeof(uint16_t);
    const uint64_t cap_bytes  = static_cast<uint64_t>(cache_cap) * kv_dim * sizeof(uint16_t);
    const uint64_t path_bytes = (2ULL + max_rows) * sizeof(uint32_t);
    if (!k_step_bf16.dev_ptr || !v_step_bf16.dev_ptr || !k_cache_bf16.dev_ptr ||
        !v_cache_bf16.dev_ptr || !d_path_u32.dev_ptr ||
        k_step_bf16.size < step_bytes || v_step_bf16.size < step_bytes ||
        k_cache_bf16.size < cap_bytes || v_cache_bf16.size < cap_bytes ||
        d_path_u32.size < path_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_kv_commit_path: buffer too small");
    }
    const uint32_t gx_raw = static_cast<uint32_t>((kv_dim + 255ULL) / 256ULL);
    const uint32_t gx     = kernels::avoid_2048_wave_stall(gx_raw, max_rows, 256u);
    hipLaunchKernelGGL(mg_kv_commit_path_kernel, dim3(gx, max_rows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(k_step_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_step_bf16.dev_ptr),
                       static_cast<uint16_t*>(k_cache_bf16.dev_ptr),
                       static_cast<uint16_t*>(v_cache_bf16.dev_ptr),
                       static_cast<const uint32_t*>(d_path_u32.dev_ptr),
                       max_rows, static_cast<uint32_t>(kv_dim), cache_cap, is_ring);
    return hip_check_launch("mg_kv_commit_path_kernel");
}

Status launch_mg_gqa_attn(HipStream& stream, DeviceView q_bf16, DeviceView gate_bf16,
                          DeviceView k_step_bf16, DeviceView v_step_bf16,
                          DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                          DeviceView out_bf16, uint32_t rows, uint32_t num_heads,
                          uint32_t num_kv_heads, uint32_t head_dim, uint32_t pos0,
                          uint32_t cache_cap, uint32_t sliding_window, bool is_full,
                          DeviceView d_tree_depth, DeviceView d_tree_ancestors) {
    if (rows == 0u) return Status::Ok();
    if (num_heads == 0u || num_kv_heads == 0u || (num_heads % num_kv_heads) != 0u ||
        head_dim == 0u || head_dim > 128u || cache_cap == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn: invalid geometry (head_dim must be 1..128)");
    }
    if ((d_tree_depth.dev_ptr != nullptr) != (d_tree_ancestors.dev_ptr != nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn: tree_depth and tree_ancestors must both be set or unset");
    }
    if (d_tree_depth.dev_ptr &&
        (d_tree_depth.size < static_cast<uint64_t>(rows) * sizeof(uint32_t) ||
         d_tree_ancestors.size < static_cast<uint64_t>(rows) * sizeof(uint32_t))) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn: tree buffer too small");
    }
    if (!is_full && (sliding_window == 0u || cache_cap < sliding_window)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn: SWA cache_cap < sliding_window");
    }
    if (is_full && pos0 > cache_cap) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn: full pos0 > cache_cap");
    }
    const uint64_t q_bytes    = static_cast<uint64_t>(rows) * num_heads * head_dim * sizeof(uint16_t);
    const uint64_t step_bytes = static_cast<uint64_t>(rows) * num_kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t cap_bytes  = static_cast<uint64_t>(cache_cap) * num_kv_heads * head_dim * sizeof(uint16_t);
    if (!q_bf16.dev_ptr || !gate_bf16.dev_ptr || !k_step_bf16.dev_ptr || !v_step_bf16.dev_ptr ||
        !k_cache_bf16.dev_ptr || !v_cache_bf16.dev_ptr || !out_bf16.dev_ptr ||
        q_bf16.size < q_bytes || gate_bf16.size < q_bytes || out_bf16.size < q_bytes ||
        k_step_bf16.size < step_bytes || v_step_bf16.size < step_bytes ||
        k_cache_bf16.size < cap_bytes || v_cache_bf16.size < cap_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(num_heads, rows, 128u);
    hipLaunchKernelGGL(mg_gqa_attn_kernel, dim3(gx, rows), dim3(128u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(q_bf16.dev_ptr),
                       static_cast<const uint16_t*>(gate_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_step_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_step_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_cache_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_cache_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, num_heads, num_kv_heads, head_dim, pos0,
                       static_cast<const uint32_t*>(d_tree_depth.dev_ptr),
                       static_cast<const uint32_t*>(d_tree_ancestors.dev_ptr),
                       cache_cap, sliding_window, is_full);
    return hip_check_launch("mg_gqa_attn_kernel");
}

Status launch_mg_gqa_attn_splitk(HipStream& stream, DeviceView q_bf16, DeviceView gate_bf16,
                                 DeviceView k_step_bf16, DeviceView v_step_bf16,
                                 DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                                 DeviceView split_partial_f32, DeviceView out_bf16,
                                 uint32_t rows, uint32_t num_heads, uint32_t num_kv_heads,
                                 uint32_t head_dim, uint32_t pos0, uint32_t cache_cap,
                                 uint32_t sliding_window, bool is_full, DeviceView d_pos0,
                                 DeviceView d_tree_depth, DeviceView d_tree_ancestors) {
    if (rows == 0u) return Status::Ok();
    if (head_dim != 128u || num_heads == 0u || num_kv_heads == 0u || (num_heads % num_kv_heads) != 0u ||
        cache_cap == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: requires head_dim==128");
    }
    if (d_pos0.dev_ptr && d_pos0.size < sizeof(uint32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: d_pos0 too small");
    }
    if ((d_tree_depth.dev_ptr != nullptr) != (d_tree_ancestors.dev_ptr != nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: tree_depth and tree_ancestors must both be set or unset");
    }
    if (d_tree_depth.dev_ptr &&
        (d_tree_depth.size < static_cast<uint64_t>(rows) * sizeof(uint32_t) ||
         d_tree_ancestors.size < static_cast<uint64_t>(rows) * sizeof(uint32_t))) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: tree buffer too small");
    }
    if (!is_full && (sliding_window == 0u || cache_cap < sliding_window)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: SWA cache_cap < sliding_window");
    }
    if (!d_pos0.dev_ptr && is_full && pos0 > cache_cap) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: full pos0 > cache_cap");
    }
    const uint64_t q_bytes     = static_cast<uint64_t>(rows) * num_heads * head_dim * sizeof(uint16_t);
    const uint64_t step_bytes  = static_cast<uint64_t>(rows) * num_kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t cap_bytes   = static_cast<uint64_t>(cache_cap) * num_kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t split_bytes = static_cast<uint64_t>(rows) * num_heads * kMgAttnMaxSplits *
                                 kMgAttnSplitStrideF * sizeof(float);
    if (!q_bf16.dev_ptr || !gate_bf16.dev_ptr || !k_step_bf16.dev_ptr || !v_step_bf16.dev_ptr ||
        !k_cache_bf16.dev_ptr || !v_cache_bf16.dev_ptr || !split_partial_f32.dev_ptr || !out_bf16.dev_ptr ||
        q_bf16.size < q_bytes || gate_bf16.size < q_bytes || out_bf16.size < q_bytes ||
        k_step_bf16.size < step_bytes || v_step_bf16.size < step_bytes ||
        k_cache_bf16.size < cap_bytes || v_cache_bf16.size < cap_bytes ||
        split_partial_f32.size < split_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: buffer too small");
    }
    if (((reinterpret_cast<uintptr_t>(q_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(gate_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(k_step_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(v_step_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(k_cache_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(v_cache_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(out_bf16.dev_ptr)) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(split_partial_f32.dev_ptr) & 15u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gqa_attn_splitk: misaligned buffers");
    }

    const uint32_t hgroups = (num_heads + 3u) / 4u;
    const uint32_t gx1     = kernels::avoid_2048_wave_stall(hgroups, rows * kMgAttnMaxSplits, 128u);
    hipLaunchKernelGGL(mg_gqa_attn_splitk_dh128_kernel, dim3(gx1, rows, kMgAttnMaxSplits), dim3(128u), 0,
                       raw_stream(stream),
                       static_cast<const uint16_t*>(q_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_step_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_step_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_cache_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_cache_bf16.dev_ptr),
                       static_cast<float*>(split_partial_f32.dev_ptr),
                       rows, num_heads, num_kv_heads, pos0,
                       static_cast<const uint32_t*>(d_pos0.dev_ptr),
                       static_cast<const uint32_t*>(d_tree_depth.dev_ptr),
                       static_cast<const uint32_t*>(d_tree_ancestors.dev_ptr),
                       cache_cap, sliding_window, is_full);
    if (Status st = hip_check_launch("mg_gqa_attn_splitk_dh128_kernel"); !st.ok()) return st;

    const uint32_t gx2 = kernels::avoid_2048_wave_stall(hgroups, rows, 128u);
    hipLaunchKernelGGL(mg_gqa_attn_combine_dh128_kernel, dim3(gx2, rows), dim3(128u), 0, raw_stream(stream),
                       static_cast<const float*>(split_partial_f32.dev_ptr),
                       static_cast<const uint16_t*>(gate_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, num_heads, pos0, static_cast<const uint32_t*>(d_pos0.dev_ptr),
                       static_cast<const uint32_t*>(d_tree_depth.dev_ptr),
                       sliding_window, is_full);
    return hip_check_launch("mg_gqa_attn_combine_dh128_kernel");
}

Status launch_mg_argmax_f32(HipStream& stream, DeviceView logits_f32, DeviceView out_ids_i32,
                            DeviceView out_vals_f32, uint32_t rows, uint32_t vocab_local,
                            uint32_t vocab_offset) {
    if (rows == 0u || vocab_local == 0u) return Status::Ok();
    const uint64_t l_bytes = static_cast<uint64_t>(rows) * vocab_local * sizeof(float);
    const uint64_t i_bytes = static_cast<uint64_t>(rows) * sizeof(int32_t);
    const uint64_t v_bytes = static_cast<uint64_t>(rows) * sizeof(float);
    if (!logits_f32.dev_ptr || !out_ids_i32.dev_ptr || !out_vals_f32.dev_ptr ||
        logits_f32.size < l_bytes || out_ids_i32.size < i_bytes || out_vals_f32.size < v_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_argmax_f32: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_argmax_f32_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr),
                       static_cast<int32_t*>(out_ids_i32.dev_ptr),
                       static_cast<float*>(out_vals_f32.dev_ptr),
                       rows, vocab_local, vocab_offset);
    return hip_check_launch("mg_argmax_f32_kernel");
}

Status launch_mg_bf16_add_inplace(HipStream& stream, DeviceView dst_bf16, DeviceView src_bf16,
                                  uint32_t count) {
    if (count == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(uint16_t);
    if (!dst_bf16.dev_ptr || !src_bf16.dev_ptr || dst_bf16.size < bytes || src_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_bf16_add_inplace: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_bf16_add_inplace_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<uint16_t*>(dst_bf16.dev_ptr),
                       static_cast<const uint16_t*>(src_bf16.dev_ptr), count);
    return hip_check_launch("mg_bf16_add_inplace_kernel");
}

#define MG_W7_TRY(expr)                                            \
    do {                                                           \
        if (::magneto::Status _st = (expr); !_st.ok()) return _st; \
    } while (0)

namespace {

Status mg_w7_bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, what);
}

Status check_gemv_weight(DeviceView w, DeviceView s, float ws2, uint32_t out_n, uint32_t in_k) {
    if (out_n == 0u || !std::isfinite(ws2) || !(ws2 > 0.0f)) return mg_w7_bad("mg_w7 gemv: bad shape or scale");
    if (!w.dev_ptr || !s.dev_ptr || w.size < static_cast<uint64_t>(out_n) * (in_k / 2u) ||
        s.size < static_cast<uint64_t>(out_n) * (in_k / 16u)) {
        return mg_w7_bad("mg_w7 gemv: weight buffer too small");
    }
    if ((reinterpret_cast<uintptr_t>(w.dev_ptr) & 7u) != 0u) return mg_w7_bad("mg_w7 gemv: weight must be 8-byte aligned");
    return Status::Ok();
}

bool aligned_to(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }

} // namespace

Status launch_mg_nvfp4_gemv_multi(HipStream& stream, DeviceView x_bf16, std::span<const MgGemvTarget> targets,
                                  uint32_t rows_m, uint32_t in_k) {
    if (rows_m == 0u || targets.empty()) return Status::Ok();
    if (targets.size() > kMgW7MaxGemvTargets || in_k == 0u || (in_k % 16u) != 0u) {
        return mg_w7_bad("launch_mg_nvfp4_gemv_multi: 1..4 targets and in_k % 16 == 0 required");
    }
    if (!x_bf16.dev_ptr || x_bf16.size < static_cast<uint64_t>(rows_m) * in_k * sizeof(uint16_t)) {
        return mg_w7_bad("launch_mg_nvfp4_gemv_multi: x too small");
    }
    for (const auto& t : targets) {
        MG_W7_TRY(check_gemv_weight(t.weight_u8, t.block_scale_f8, t.weight_scale_2, t.out_n, in_k));
        if (!t.out_bf16.dev_ptr || t.out_bf16.size < static_cast<uint64_t>(rows_m) * t.out_n * sizeof(uint16_t)) {
            return mg_w7_bad("launch_mg_nvfp4_gemv_multi: output too small");
        }
    }
    const bool     x_a16 = aligned_to(x_bf16.dev_ptr, 16u) && ((in_k & 7u) == 0u);
    const uint32_t gy    = (rows_m + 15u) / 16u;

    // SK=2 shapes (wide MLP projections) have no multi-target kernel; the single-target launcher gives the same bits.
    for (const auto& t : targets) {
        if (mg_w7_gemv_split_k(t.out_n, in_k) != 2u) continue;
        MG_W7_TRY(launch_mg_nvfp4_gemv(stream, x_bf16, t.weight_u8, t.block_scale_f8, t.weight_scale_2, t.out_bf16, rows_m,
                                       t.out_n, in_k, /*out_is_f32=*/false));
    }
    for (bool splitk : {true, false}) {
        MgGemvSeg seg[kMgW7MaxGemvTargets]{};
        uint32_t  n = 0u, gx = 0u;
        for (const auto& t : targets) {
            if (mg_w7_gemv_split_k(t.out_n, in_k) != (splitk ? 4u : 1u)) continue;
            const uint32_t bn = splitk ? 16u : 64u;
            gx += (t.out_n + bn - 1u) / bn;
            seg[n++] = MgGemvSeg{static_cast<const uint8_t*>(t.weight_u8.dev_ptr),
                                 static_cast<const uint8_t*>(t.block_scale_f8.dev_ptr),
                                 t.out_bf16.dev_ptr, t.weight_scale_2, t.out_n, gx,
                                 aligned_to(t.weight_u8.dev_ptr, 16u) && ((in_k & 31u) == 0u),
                                 aligned_to(t.block_scale_f8.dev_ptr, 8u) && (((in_k >> 4) & 7u) == 0u)};
        }
        if (n == 0u) continue;
        for (uint32_t i = n; i < kMgW7MaxGemvTargets; ++i) seg[i].gx_end = gx;
        const uint32_t gx_launch = kernels::avoid_2048_wave_stall(gx, gy, 128u);
        const auto*    x         = static_cast<const uint16_t*>(x_bf16.dev_ptr);
        if (splitk) {
            hipLaunchKernelGGL(mg_nvfp4_gemv_multi_sk4_kernel, dim3(gx_launch, gy), dim3(128u), 0, raw_stream(stream),
                               x, seg[0], seg[1], seg[2], seg[3], rows_m, in_k, x_a16);
        } else {
            hipLaunchKernelGGL(mg_nvfp4_gemv_multi_n64_kernel, dim3(gx_launch, gy), dim3(128u), 0, raw_stream(stream),
                               x, seg[0], seg[1], seg[2], seg[3], rows_m, in_k, x_a16);
        }
        MG_W7_TRY(hip_check_launch("mg_nvfp4_gemv_multi"));
    }
    return Status::Ok();
}

Status launch_mg_nvfp4_gate_up_swiglu(HipStream& stream, DeviceView x_bf16, const MgGemvTarget& gate,
                                      const MgGemvTarget& up, DeviceView out_bf16, uint32_t rows_m, uint32_t in_k) {
    if (rows_m == 0u) return Status::Ok();
    const uint32_t out_n = gate.out_n;
    if (in_k == 0u || (in_k % 16u) != 0u || up.out_n != out_n || mg_w7_gemv_uses_splitk(out_n, in_k)) {
        return mg_w7_bad("launch_mg_nvfp4_gate_up_swiglu: unsupported geometry");
    }
    MG_W7_TRY(check_gemv_weight(gate.weight_u8, gate.block_scale_f8, gate.weight_scale_2, out_n, in_k));
    MG_W7_TRY(check_gemv_weight(up.weight_u8, up.block_scale_f8, up.weight_scale_2, out_n, in_k));
    if (!x_bf16.dev_ptr || !out_bf16.dev_ptr ||
        x_bf16.size < static_cast<uint64_t>(rows_m) * in_k * sizeof(uint16_t) ||
        out_bf16.size < static_cast<uint64_t>(rows_m) * out_n * sizeof(uint16_t)) {
        return mg_w7_bad("launch_mg_nvfp4_gate_up_swiglu: x / out too small");
    }
    const bool     k32 = (in_k & 31u) == 0u;
    const bool     k8  = ((in_k >> 4) & 7u) == 0u;
    const uint32_t gy  = (rows_m + 15u) / 16u;
    auto launch = [&]<uint32_t kSk>() {
        constexpr uint32_t kBn = 64u / kSk;
        const uint32_t gx = kernels::avoid_2048_wave_stall((out_n + kBn - 1u) / kBn, gy, 128u);
        hipLaunchKernelGGL(mg_nvfp4_gate_up_swiglu_kernel<kSk>, dim3(gx, gy), dim3(128u), 0, raw_stream(stream),
                           static_cast<const uint16_t*>(x_bf16.dev_ptr),
                           static_cast<const uint8_t*>(gate.weight_u8.dev_ptr),
                           static_cast<const uint8_t*>(gate.block_scale_f8.dev_ptr),
                           static_cast<const uint8_t*>(up.weight_u8.dev_ptr),
                           static_cast<const uint8_t*>(up.block_scale_f8.dev_ptr),
                           gate.weight_scale_2, up.weight_scale_2, static_cast<uint16_t*>(out_bf16.dev_ptr),
                           rows_m, out_n, in_k,
                           aligned_to(x_bf16.dev_ptr, 16u) && ((in_k & 7u) == 0u),
                           aligned_to(gate.weight_u8.dev_ptr, 16u) && k32, aligned_to(up.weight_u8.dev_ptr, 16u) && k32,
                           aligned_to(gate.block_scale_f8.dev_ptr, 8u) && k8, aligned_to(up.block_scale_f8.dev_ptr, 8u) && k8);
    };
    if (mg_w7_gemv_split_k(out_n, in_k) == 2u) launch.template operator()<2u>();
    else                                       launch.template operator()<1u>();
    return hip_check_launch("mg_nvfp4_gate_up_swiglu_kernel");
}

Status launch_mg_ar_norm(HipStream& stream, const k_p2p::P2PAllReduceState* ar, const MgArNormArgs& a) {
    if (a.rows == 0u) return Status::Ok();
    if (a.cols == 0u || (a.cols % 8u) != 0u || a.rows > kMgW7ExactMaxRows) {
        return mg_w7_bad("launch_mg_ar_norm: rows <= 16 and cols % 8 == 0 required");
    }
    const uint64_t bytes   = static_cast<uint64_t>(a.rows) * a.cols * sizeof(uint16_t);
    const uint64_t w_bytes = static_cast<uint64_t>(a.cols) * sizeof(uint16_t);
    if (!a.proj.dev_ptr || a.proj.size < bytes || !a.h.dev_ptr || a.h.size < bytes ||
        !a.w_post.dev_ptr || a.w_post.size < w_bytes) {
        return mg_w7_bad("launch_mg_ar_norm: proj / h / w_post too small");
    }
    const bool has_next = a.next_out.dev_ptr != nullptr;
    if (has_next && (a.next_out.size < bytes || !a.w_next.dev_ptr || a.w_next.size < w_bytes)) {
        return mg_w7_bad("launch_mg_ar_norm: next_out / w_next too small");
    }
    MgArNormParams p{};
    p.in       = static_cast<const uint16_t*>(a.proj.dev_ptr);
    p.w_post   = static_cast<const uint16_t*>(a.w_post.dev_ptr);
    p.h        = static_cast<uint16_t*>(a.h.dev_ptr);
    p.w_next   = static_cast<const uint16_t*>(a.w_next.dev_ptr);
    p.next_out = static_cast<uint16_t*>(a.next_out.dev_ptr);
    p.rows     = a.rows;
    p.cols     = a.cols;
    p.post_eps = a.post_eps;
    p.next_eps = a.next_eps;

    if (ar != nullptr) {
        const uint64_t stride = mg_w7_ar_row_stride(a.cols);
        if (!ar->connected() || (stream.device_id() >= 0 && stream.device_id() != ar->device_id)) {
            return mg_w7_bad("launch_mg_ar_norm: P2P state not connected on this device");
        }
        if (ar->slot_bytes < stride * a.rows) return mg_w7_bad("launch_mg_ar_norm: P2P slot too small");
        if (!a.sum_out.dev_ptr || a.sum_out.size < bytes || !aligned_to(a.proj.dev_ptr, 16u)) {
            return mg_w7_bad("launch_mg_ar_norm: sum_out too small or proj not 16-byte aligned");
        }
        p.sum_out     = static_cast<uint16_t*>(a.sum_out.dev_ptr);
        p.peer_recv   = static_cast<uint8_t*>(ar->peer_recv.dev_ptr);
        p.local_recv  = static_cast<const uint8_t*>(ar->recv.dev_ptr());
        p.peer_flags  = static_cast<uint64_t*>(ar->peer_flags.dev_ptr);
        p.local_flags = static_cast<uint64_t*>(ar->flags.dev_ptr());
        p.seq         = static_cast<uint64_t*>(ar->ctrl.dev_ptr());
        p.err         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ar->ctrl.dev_ptr()) + k_p2p::kP2PCtrlSeqBytes);
        p.slot_bytes  = ar->slot_bytes;
        p.row_stride  = stride;
        p.spin_limit  = ar->spin_limit;
    }

    const uint32_t gx = kernels::avoid_2048_wave_stall(a.rows, 1u, 256u);
    if (ar != nullptr) {
        // Extra blocks from the stall sweep exit on `r >= rows` before touching the protocol.
        hipLaunchKernelGGL(mg_ar_norm_kernel<true>, dim3(gx), dim3(256u), 0, raw_stream(stream), p);
    } else {
        hipLaunchKernelGGL(mg_ar_norm_kernel<false>, dim3(gx), dim3(256u), 0, raw_stream(stream), p);
    }
    return hip_check_launch("mg_ar_norm_kernel");
}

} // namespace magneto::muse_glimmer
