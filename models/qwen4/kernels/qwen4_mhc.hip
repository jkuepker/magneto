// models/qwen4/kernels/qwen4_mhc.hip — Qwen4 4-stream manifold hyper-connections (mHC, §3.3), gfx1201 wave32.
//
//   enter : h[t, s, :] = x[t, :]
//   read  : hn = hc_norm(h) (FP32, per-stream w[s*H + c], `launch_zero_centered_rmsnorm`, weight_groups = hc), d = silu((W_down hn) / hc),
//           a = sigmoid(W_up d), x = mean_s(a[s] * hn[s]) -> BF16; inj = 2 sigmoid((W_inj hn) / hc) -> F32
//   write : h = bf16(h + inj[s] * y)  (in place)
//   mixer : read without inj (exit `hyper_connection_mixer`, use_combine = False)
//
// Clean multi-kernel form with a tiny FP32 workspace (hn, d).
//   Class X (rows_exact == true, this TU is IEEE-strict, decode / verify / MTP):
//     k_hc_down_x   : one 256-thread block per PAIR of output rows (W_down rows, then W_inj rows), K split over 8 waves
//                     with both weight rows held in registers (each hn chunk loaded once for the pair); loops over
//                     <= 16 tokens (weight reuse at B = 4..16). Per (row, token): fixed per-thread chunk order, wave32
//                     butterfly, wave-ascending LDS merge -> independent of T. K == NIT * 2048 (8192) is specialized.
//     k_hc_down_x_t1: T == 1 (c = 1 decode): one row per block, chunks streamed (no register-resident row), the exact
//                     per-row arithmetic of k_hc_down_x (bit-identical).
//     k_hc_up_mix_x : one wave per PAIR of hidden indices, the 2 x hc W_up rows register-resident, loops over <= 16
//                     tokens; per index the arithmetic of the reference k_hc_up_mix (bit-identical, independent of T).
//     The reference one-wave-per-row kernels (k_hc_down / k_hc_up_mix) remain the fallback for unusual dims.
//   Class F (prefill, launch_hc_read_f / launch_hc_mixer_f; T >= 16, hc == 4, hc*H and lowrank % 16 == 0; also
//     `hc_i8` WMMA for T in [9, 16] controlled by MAGNETO_Q4_HC_I8_WMMA / MAGNETO_Q4_HC_I8_WMMA_HILO). The BF16
//     Class F paths split the FP32 activations into hi = bf16(v), lo = bf16(v - hi) and run hi.W^T + lo.W^T against
//     the exact BF16 weights with F32 accumulation (~16 mantissa bits, ~1e-5 rel_l2 vs FP64); inj is an exact F32 x
//     `hi` + `lo` BF16 dot; the INT8 shadow WMMA path (`hc_i8`) defaults to `MAGNETO_Q4_HC_I8_WMMA_HILO=1`
//     (`0` switches to hi-only).
//     Fused WMMA (H == 2048, lowrank <= 256, 16 B aligned views): k_hc_norm_down_wmma_f (norm + split + W_down WMMA +
//     silu, inj fused) -> k_hc_up_mix_wmma_f (W_up WMMA + sigmoid * hn mean); only r_inv [T, 4] and d [T, lowrank]
//     F32 touch memory. For T >= 32 (MAGNETO_Q4_MHC_BM32, default 1; MAGNETO_Q4_MHC_BM64=0 also disables) the same two kernels
//     run with 32-token blocks (k_hc_norm_down_wmma_f_bm32 / k_hc_up_mix_wmma_f_bm32: every W tile feeds 2 token
//     tiles; bitwise equal outputs).
//     T == 1 decode (Class X, fused norm + down): MAGNETO_Q4_HC_T1_VEC16 (default 1) = uint4 (16B) 2-row fused
//     norm+down + 16B up+mix (matching T >= 2 k_hc_down_x_i8_vec16 / k_hc_up_mix_x_i8 -> 0-bit-diff rows_exact);
//     VEC16=0 falls back to MAGNETO_Q4_HC_T1_MULTI (default 1) = 4 weight rows per block
//     (k_hc_norm_down_x_i8_t1_multi, bit-identical per row to k_hc_norm_down_x_i8_t1). Otherwise hipBLASLt: two BF16 -> F32 GEMMs per projection into ONE F32 buffer (alpha = 1;
//     beta = 0, then 1) with SIMT elementwise glue (norm + split [+ inj], silu + split, sigmoid * hn mean epilogue).
// Grids avoid the 2048*k +- 64 wave stall windows (detail::moe_grid_avoid_stall; padding blocks exit block-uniformly
// before any barrier). No kernel holds a dynamically indexed private array (PRIV = 0).

#include "qwen4_kernels.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::bf_pack2;
using kernels::f2bf_rne;
using kernels::group16_sum;
using kernels::group8_sum;
using kernels::wave32_sum;

constexpr uint32_t kWaves     = 8u;
constexpr uint32_t kThreads   = kWaves * 32u;
constexpr uint32_t kUpWaves   = 4u;
constexpr uint32_t kUpThreads = kUpWaves * 32u;
constexpr uint32_t kXTokens   = 16u;  // tokens per Class X block (weight reuse)

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + expf(-v)); }

// Class F (prefill, hipBLASLt-backed) ONLY: this TU is IEEE-strict, where expf and `1 / x` expand to long software
// sequences. Hardware v_exp_f32 / v_rcp_f32 (~1 ulp each, same form as inkling2 moe_mxfp8.hip) keep ~1e-6 relative
// accuracy. Saturation: v -> -inf: exp2(+inf) = +inf, rcp(+inf) = 0 (silu -> -0, as v / (1 + inf)); v -> +inf:
// exp2(-inf) = 0, rcp(1) = 1; arguments below -126 flush to 0 (1 + 0 = 1); NaN propagates. The Class X (rows_exact)
// kernels and the inj sigmoid keep the strict sigmoid_f32 / silu_f32 above.
__device__ __forceinline__ float sigmoid_f32_fast(float v) {
    const float arg = -1.4426950408889634f * v;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    float e, r;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(arg));
    asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(1.0f + e));
    return r;
#else
    return 1.0f / (1.0f + exp2f(arg));
#endif
}
__device__ __forceinline__ float silu_f32_fast(float v) { return v * sigmoid_f32_fast(v); }

// Per-lane partial of (BF16 row w) . (F32 vector x) over [0, len), lane-strided by 8 elements x 32 lanes.
__device__ __forceinline__ float lane_dot_bf16_f32(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                   uint32_t len, uint32_t lane) {
    float a = 0.0f;
    for (uint32_t c = lane * 8u; c < len; c += 256u) {
        const uint4  wv = *reinterpret_cast<const uint4*>(w + c);
        const float4 x0 = *reinterpret_cast<const float4*>(x + c);
        const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
        a = fmaf(bf_lo(wv.x), x0.x, a);
        a = fmaf(bf_hi(wv.x), x0.y, a);
        a = fmaf(bf_lo(wv.y), x0.z, a);
        a = fmaf(bf_hi(wv.y), x0.w, a);
        a = fmaf(bf_lo(wv.z), x1.x, a);
        a = fmaf(bf_hi(wv.z), x1.y, a);
        a = fmaf(bf_lo(wv.w), x1.z, a);
        a = fmaf(bf_hi(wv.w), x1.w, a);
    }
    return a;
}

// enter: thread -> one element of h.
__global__ __launch_bounds__(256) void k_hc_enter(const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                                  uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n      = uint64_t(num_tokens) * hc * hidden;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t t = i / (uint64_t(hc) * hidden);
        const uint64_t d = i % hidden;
        h[i] = x[t * hidden + d];
    }
}

// down (+ inj): grid (ceil(rows / 8), T), rows = lowrank (+ hc). wave -> row r.
//   r <  lowrank : dws[t, r]           = silu((W_down[r] . hn[t]) / hc)
//   r >= lowrank : inj[t, r - lowrank] = 2 sigmoid((W_inj[r - lowrank] . hn[t]) / hc)
__global__ __launch_bounds__(kThreads) void k_hc_down(const float* __restrict__ hn,
                                                      const uint16_t* __restrict__ w_down,
                                                      const uint16_t* __restrict__ w_inj,
                                                      float* __restrict__ dws, float* __restrict__ inj,
                                                      uint32_t hidden, uint32_t hc, uint32_t lowrank,
                                                      uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (r >= rows) return;
    const uint32_t  K    = hc * hidden;
    const float*    xr   = hn + uint64_t(t) * K;
    const uint16_t* wrow = (r < lowrank) ? (w_down + uint64_t(r) * K) : (w_inj + uint64_t(r - lowrank) * K);
    const float     dot  = wave32_sum(lane_dot_bf16_f32(wrow, xr, K, lane));
    if (lane != 0u) return;
    const float z = dot / float(hc);
    if (r < lowrank) {
        dws[uint64_t(t) * lowrank + r] = silu_f32(z);
    } else {
        inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(z);
    }
}

// up + mix: grid (ceil(H / 8), T); wave -> hidden index d.
//   x[t, d] = bf16( (sum_s sigmoid(W_up[s*H + d] . dws[t]) * hn[t, s*H + d]) / hc )
__global__ __launch_bounds__(kThreads) void k_hc_up_mix(const float* __restrict__ hn, const float* __restrict__ dws,
                                                        const uint16_t* __restrict__ w_up,
                                                        uint16_t* __restrict__ x_out,
                                                        uint32_t hidden, uint32_t hc, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (d >= hidden) return;
    const float* dr  = dws + uint64_t(t) * lowrank;
    const float* hnr = hn + uint64_t(t) * hc * hidden;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc; ++s) {
        const uint32_t row = s * hidden + d;
        const float    a   = sigmoid_f32(wave32_sum(lane_dot_bf16_f32(w_up + uint64_t(row) * lowrank, dr, lowrank, lane)));
        acc = fmaf(a, hnr[row], acc);
    }
    if (lane == 0u) x_out[uint64_t(t) * hidden + d] = f2bf_rne(acc / float(hc));
}

// 8 INT8 (uint2) . 8 F32 (two float4), fixed ascending fmaf chain into `a`.
__device__ __forceinline__ float dot8_i8(uint2 wv, float4 x0, float4 x1, float a) {
    const int32_t w0 = static_cast<int32_t>(wv.x);
    const int32_t w1 = static_cast<int32_t>(wv.y);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0)),        x0.x, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0 >> 8)),   x0.y, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0 >> 16)),  x0.z, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0 >> 24)),  x0.w, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1)),        x1.x, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1 >> 8)),   x1.y, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1 >> 16)),  x1.z, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1 >> 24)),  x1.w, a);
    return a;
}

// 16 INT8 (uint4) . 16 F32 (four float4), ascending fmaf chain into `a`.
__device__ __forceinline__ float dot16_i8(uint4 wv, float4 x0, float4 x1, float4 x2, float4 x3, float a) {
    a = dot8_i8(make_uint2(wv.x, wv.y), x0, x1, a);
    a = dot8_i8(make_uint2(wv.z, wv.w), x2, x3, a);
    return a;
}

__device__ __forceinline__ int32_t quant_i8_sym(float v) {
    int32_t q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// Per-row symmetric INT8 quantizer: 1 wave per row (`cols` multiple of 8).
__global__ __launch_bounds__(kThreads) void k_hc_quantize_i8(const uint16_t* __restrict__ w_bf16,
                                                             int8_t* __restrict__ w_i8,
                                                             float* __restrict__ w_scale,
                                                             uint32_t rows, uint32_t cols) {
    const uint32_t r = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (r >= rows) return;  // wave-uniform; no barriers
    const uint32_t  lane = threadIdx.x & 31u;
    const uint16_t* wrow = w_bf16 + uint64_t(r) * cols;
    int8_t*         orow = w_i8 + uint64_t(r) * cols;

    float amax = 0.0f;
    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c);
        amax = fmaxf(amax, fabsf(bf_lo(wv.x)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.x)));
        amax = fmaxf(amax, fabsf(bf_lo(wv.y)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.y)));
        amax = fmaxf(amax, fabsf(bf_lo(wv.z)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.z)));
        amax = fmaxf(amax, fabsf(bf_lo(wv.w)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.w)));
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));

    const float scale = amax / 127.0f;
    const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) w_scale[r] = scale;

    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c);
        const uint32_t q0 = (uint32_t(quant_i8_sym(bf_lo(wv.x) * inv) & 0xFF)) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.x) * inv) & 0xFF) << 8) |
                            (uint32_t(quant_i8_sym(bf_lo(wv.y) * inv) & 0xFF) << 16) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.y) * inv) & 0xFF) << 24);
        const uint32_t q1 = (uint32_t(quant_i8_sym(bf_lo(wv.z) * inv) & 0xFF)) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.z) * inv) & 0xFF) << 8) |
                            (uint32_t(quant_i8_sym(bf_lo(wv.w) * inv) & 0xFF) << 16) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.w) * inv) & 0xFF) << 24);
        *reinterpret_cast<uint2*>(orow + c) = make_uint2(q0, q1);
    }
}

// 8 BF16 (uint4) . 8 F32 (two float4), fixed ascending fmaf chain into `a`.
__device__ __forceinline__ float dot8(uint4 wv, float4 x0, float4 x1, float a) {
    a = fmaf(bf_lo(wv.x), x0.x, a);
    a = fmaf(bf_hi(wv.x), x0.y, a);
    a = fmaf(bf_lo(wv.y), x0.z, a);
    a = fmaf(bf_hi(wv.y), x0.w, a);
    a = fmaf(bf_lo(wv.z), x1.x, a);
    a = fmaf(bf_hi(wv.z), x1.y, a);
    a = fmaf(bf_lo(wv.w), x1.z, a);
    a = fmaf(bf_hi(wv.w), x1.w, a);
    return a;
}

// Class X down (+ inj): grid (ceil(rows / 2)', ceil(T / 16)), block 256. Block -> the two weight rows r0 = 2 b and
// r1 = r0 + 1 (r < lowrank: W_down, else W_inj; r1 is absent when rows is odd, a block-uniform flag) and up to 16
// tokens. Thread tid owns K chunks c = (j * 256 + tid) * 8 (j < NIT) of BOTH rows, held in registers, and loads each
// hn chunk once for the two rows (halves the hn L2 traffic). Per (row, token): per-thread ascending fmaf chain, wave32
// butterfly, wave-ascending LDS merge (waves 0..7) -- exactly the one-row-per-block arithmetic, so the result depends
// only on (r, K), never on the token count, the token's place in the group or the row pairing => T = 1 == row t of
// T = R. kFullK (K == NIT * 2048, e.g. hc * H = 8192): every chunk is in range, the `c < K` tests disappear.
constexpr uint32_t kXDownRows = 2u;

template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x(const float* __restrict__ hn,
                                                        const uint16_t* __restrict__ w_down,
                                                        const uint16_t* __restrict__ w_inj,
                                                        float* __restrict__ dws, float* __restrict__ inj,
                                                        uint32_t num_tokens, uint32_t K, uint32_t hc,
                                                        uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];  // 1 KB
    const uint32_t r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier
    const bool     has_r1 = (r0 + 1u) < rows;  // block-uniform
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t t0   = blockIdx.y * kXTokens;
    const uint32_t nt   = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t r1   = has_r1 ? (r0 + 1u) : r0;
    const uint16_t* w0  = (r0 < lowrank) ? (w_down + uint64_t(r0) * K) : (w_inj + uint64_t(r0 - lowrank) * K);
    const uint16_t* w1  = (r1 < lowrank) ? (w_down + uint64_t(r1) * K) : (w_inj + uint64_t(r1 - lowrank) * K);

    uint4 wv0[NIT];
    uint4 wv1[NIT];
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        wv0[j] = make_uint4(0u, 0u, 0u, 0u);
        wv1[j] = make_uint4(0u, 0u, 0u, 0u);
        if (kFullK || c < K) {
            wv0[j] = *reinterpret_cast<const uint4*>(w0 + c);
            if (has_r1) wv1[j] = *reinterpret_cast<const uint4*>(w1 + c);
        }
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* x  = hn + uint64_t(t0 + t) * K;
        float        a0 = 0.0f;
        float        a1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < NIT; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            if (kFullK || c < K) {
                const float4 x0 = *reinterpret_cast<const float4*>(x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = dot8(wv0[j], x0, x1, a0);
                a1 = dot8(wv1[j], x0, x1, a1);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        if (lane == 0u) {
            s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
            s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;  // 0 -> r0, 1 -> r1
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1; w < kWaves; ++w) sum += sp[w];
            const float    z = sum / float(hc);
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) dws[uint64_t(t) * lowrank + r] = silu_f32(z);
            else             inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(z);
        }
    }
}

// Class X down (+ inj) for T == 1 (c = 1 decode): grid (rows)', block 256, block -> ONE weight row r (no token loop,
// so nothing to reuse a register-resident row for: the chunks stream straight into the fmaf chain, half the VGPRs of
// the row pair and 2x finer grid granularity). Per row EXACTLY the arithmetic of k_hc_down_x (same chunk map
// c = (j * 256 + tid) * 8, same ascending dot8 chain, wave32 butterfly, wave-ascending merge, z = sum / hc, strict
// silu / sigmoid) => bit-identical to row t of any T-row launch.
template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_t1(const float* __restrict__ hn,
                                                           const uint16_t* __restrict__ w_down,
                                                           const uint16_t* __restrict__ w_inj,
                                                           float* __restrict__ dws, float* __restrict__ inj,
                                                           uint32_t K, uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_red[kWaves];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;  // block-uniform (stall-avoidance padding), before the barrier
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  lane = tid & 31u;
    const uint32_t  wave = tid >> 5;
    const uint16_t* wrow = (r < lowrank) ? (w_down + uint64_t(r) * K) : (w_inj + uint64_t(r - lowrank) * K);
    float           a    = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        if (kFullK || c < K) {
            const uint4  wv = *reinterpret_cast<const uint4*>(wrow + c);
            const float4 x0 = *reinterpret_cast<const float4*>(hn + c);
            const float4 x1 = *reinterpret_cast<const float4*>(hn + c + 4u);
            a = dot8(wv, x0, x1, a);
        }
    }
    a = wave32_sum(a);
    if (lane == 0u) s_red[wave] = a;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_red[0];
#pragma unroll
        for (uint32_t w = 1; w < kWaves; ++w) sum += s_red[w];
        const float z = sum / float(hc);
        if (r < lowrank) dws[r] = silu_f32(z);
        else             inj[r - lowrank] = 2.0f * sigmoid_f32(z);
    }
}

// INT8 shadow Class X down (+ exact BF16 inj): rows < lowrank read INT8 `w_down_i8` (half bandwidth), rows >= lowrank
// read exact BF16 `w_inj`; scales `w_down_s[r]` are applied once after wave32 + wave-ascending reduction -> rows_exact!
template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8(const float* __restrict__ hn,
                                                           const int8_t* __restrict__ w_down_i8,
                                                           const float* __restrict__ w_down_s,
                                                           const uint16_t* __restrict__ w_inj,
                                                           float* __restrict__ dws, float* __restrict__ inj,
                                                           uint32_t num_tokens, uint32_t K, uint32_t hc,
                                                           uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];
    const uint32_t r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t t0     = blockIdx.y * kXTokens;
    const uint32_t nt     = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    const bool     i8_0   = r0 < lowrank;
    const bool     i8_1   = r1 < lowrank;
    const void*    w0     = i8_0 ? static_cast<const void*>(w_down_i8 + uint64_t(r0) * K)
                                 : static_cast<const void*>(w_inj + uint64_t(r0 - lowrank) * K);
    const void*    w1     = i8_1 ? static_cast<const void*>(w_down_i8 + uint64_t(r1) * K)
                                 : static_cast<const void*>(w_inj + uint64_t(r1 - lowrank) * K);

    uint4 wv0[NIT];
    uint4 wv1[NIT];
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        wv0[j] = make_uint4(0u, 0u, 0u, 0u);
        wv1[j] = make_uint4(0u, 0u, 0u, 0u);
        if (kFullK || c < K) {
            if (i8_0) {
                const uint2 qv = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(w0) + c);
                wv0[j].x = qv.x; wv0[j].y = qv.y;
            } else {
                wv0[j] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w0) + c);
            }
            if (has_r1) {
                if (i8_1) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(w1) + c);
                    wv1[j].x = qv.x; wv1[j].y = qv.y;
                } else {
                    wv1[j] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w1) + c);
                }
            }
        }
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* x  = hn + uint64_t(t0 + t) * K;
        float        a0 = 0.0f;
        float        a1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < NIT; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            if (kFullK || c < K) {
                const float4 x0 = *reinterpret_cast<const float4*>(x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = i8_0 ? dot8_i8(make_uint2(wv0[j].x, wv0[j].y), x0, x1, a0) : dot8(wv0[j], x0, x1, a0);
                a1 = i8_1 ? dot8_i8(make_uint2(wv1[j].x, wv1[j].y), x0, x1, a1) : dot8(wv1[j], x0, x1, a1);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        if (lane == 0u) {
            s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
            s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            else             inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
        }
    }
}

// Vec16 twin of k_hc_down_x_i8 for T >= 2, K == 8192, aligned16(w_down_i8), even lowrank:
// uses the exact uint4 (16B) dot16_i8 accumulation order of k_hc_norm_down_x_i8_t1_vec16 -> 0-bit-diff T == 1 == T >= 2.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_vec16(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];
    const uint32_t   r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t t0     = blockIdx.y * kXTokens;
    const uint32_t nt     = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);

    if (r0 < lowrank) {
        uint4 wv0[2];
        uint4 wv1[2];
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c = k16 * 4096u + tid * 16u;
            wv0[k16]         = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0) * 8192u + c);
            wv1[k16]         = has_r1 ? *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r1) * 8192u + c) : z4;
        }
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* x  = hn + uint64_t(t0 + t) * 8192u;
            float        a0 = 0.0f;
            float        a1 = 0.0f;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                const uint32_t c  = k16 * 4096u + tid * 16u;
                const float4   x0 = *reinterpret_cast<const float4*>(x + c);
                const float4   x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                const float4   x2 = *reinterpret_cast<const float4*>(x + c + 8u);
                const float4   x3 = *reinterpret_cast<const float4*>(x + c + 12u);
                a0 = dot16_i8(wv0[k16], x0, x1, x2, x3, a0);
                if (has_r1) a1 = dot16_i8(wv1[k16], x0, x1, x2, x3, a1);
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
                s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
            }
        }
    } else if (inj != nullptr) {
        uint4 wv0[4];
        uint4 wv1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            wv0[j]           = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r0 - lowrank) * 8192u + c);
            wv1[j]           = has_r1 ? *reinterpret_cast<const uint4*>(w_inj + uint64_t(r1 - lowrank) * 8192u + c) : z4;
        }
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* x  = hn + uint64_t(t0 + t) * 8192u;
            float        a0 = 0.0f;
            float        a1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   x0 = *reinterpret_cast<const float4*>(x + c);
                const float4   x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = dot8(wv0[j], x0, x1, a0);
                if (has_r1) a1 = dot8(wv1[j], x0, x1, a1);
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
                s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
            }
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) {
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else if (inj != nullptr) {
                inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

// Multi-token register-tiled vec16 twin of k_hc_down_x_i8_vec16 (MAGNETO_Q4_HC_X_MTILE, default 1):
// processes up to 4 tokens per inner step across k16 = 0..1 (or j = 0..3 for inj), overlapping hn loads
// across tokens while keeping the EXACT per-token K accumulation order -> 0-bit-diff vs T == 1 and k_hc_down_x_i8_vec16.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_vec16_mt(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];
    const uint32_t   r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t t0     = blockIdx.y * kXTokens;
    const uint32_t nt     = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);

    if (r0 < lowrank) {
        const uint4 wv0_0 = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0) * 8192u + tid * 16u);
        const uint4 wv0_1 = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0) * 8192u + 4096u + tid * 16u);
        const uint4 wv1_0 = has_r1 ? *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r1) * 8192u + tid * 16u) : z4;
        const uint4 wv1_1 =
            has_r1 ? *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r1) * 8192u + 4096u + tid * 16u) : z4;

        for (uint32_t tb = 0u; tb < nt; tb += 4u) {
            const uint32_t nm  = (nt - tb) < 4u ? (nt - tb) : 4u;  // 1..4, block-uniform
            const float*   xp0 = hn + uint64_t(t0 + tb) * 8192u + tid * 16u;
            const float*   xp1 = (nm > 1u) ? (xp0 + 8192u) : xp0;
            const float*   xp2 = (nm > 2u) ? (xp0 + 16384u) : xp0;
            const float*   xp3 = (nm > 3u) ? (xp0 + 24576u) : xp0;

            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

            // k16 = 0
            {
                const float4 x0 = *reinterpret_cast<const float4*>(xp0);
                const float4 x1 = *reinterpret_cast<const float4*>(xp0 + 4u);
                const float4 x2 = *reinterpret_cast<const float4*>(xp0 + 8u);
                const float4 x3 = *reinterpret_cast<const float4*>(xp0 + 12u);
                float4       y0{}, y1{}, y2{}, y3{};
                if (nm > 1u) {
                    y0 = *reinterpret_cast<const float4*>(xp1);
                    y1 = *reinterpret_cast<const float4*>(xp1 + 4u);
                    y2 = *reinterpret_cast<const float4*>(xp1 + 8u);
                    y3 = *reinterpret_cast<const float4*>(xp1 + 12u);
                }
                a0_0 = dot16_i8(wv0_0, x0, x1, x2, x3, a0_0);
                if (has_r1) a1_0 = dot16_i8(wv1_0, x0, x1, x2, x3, a1_0);
                if (nm > 1u) {
                    a0_1 = dot16_i8(wv0_0, y0, y1, y2, y3, a0_1);
                    if (has_r1) a1_1 = dot16_i8(wv1_0, y0, y1, y2, y3, a1_1);
                }
                if (nm > 2u) {
                    const float4 z0 = *reinterpret_cast<const float4*>(xp2);
                    const float4 z1 = *reinterpret_cast<const float4*>(xp2 + 4u);
                    const float4 z2 = *reinterpret_cast<const float4*>(xp2 + 8u);
                    const float4 z3 = *reinterpret_cast<const float4*>(xp2 + 12u);
                    float4       w0{}, w1{}, w2{}, w3{};
                    if (nm > 3u) {
                        w0 = *reinterpret_cast<const float4*>(xp3);
                        w1 = *reinterpret_cast<const float4*>(xp3 + 4u);
                        w2 = *reinterpret_cast<const float4*>(xp3 + 8u);
                        w3 = *reinterpret_cast<const float4*>(xp3 + 12u);
                    }
                    a0_2 = dot16_i8(wv0_0, z0, z1, z2, z3, a0_2);
                    if (has_r1) a1_2 = dot16_i8(wv1_0, z0, z1, z2, z3, a1_2);
                    if (nm > 3u) {
                        a0_3 = dot16_i8(wv0_0, w0, w1, w2, w3, a0_3);
                        if (has_r1) a1_3 = dot16_i8(wv1_0, w0, w1, w2, w3, a1_3);
                    }
                }
            }
            // k16 = 1
            {
                const float4 x0 = *reinterpret_cast<const float4*>(xp0 + 4096u);
                const float4 x1 = *reinterpret_cast<const float4*>(xp0 + 4100u);
                const float4 x2 = *reinterpret_cast<const float4*>(xp0 + 4104u);
                const float4 x3 = *reinterpret_cast<const float4*>(xp0 + 4108u);
                float4       y0{}, y1{}, y2{}, y3{};
                if (nm > 1u) {
                    y0 = *reinterpret_cast<const float4*>(xp1 + 4096u);
                    y1 = *reinterpret_cast<const float4*>(xp1 + 4100u);
                    y2 = *reinterpret_cast<const float4*>(xp1 + 4104u);
                    y3 = *reinterpret_cast<const float4*>(xp1 + 4108u);
                }
                a0_0 = dot16_i8(wv0_1, x0, x1, x2, x3, a0_0);
                if (has_r1) a1_0 = dot16_i8(wv1_1, x0, x1, x2, x3, a1_0);
                if (nm > 1u) {
                    a0_1 = dot16_i8(wv0_1, y0, y1, y2, y3, a0_1);
                    if (has_r1) a1_1 = dot16_i8(wv1_1, y0, y1, y2, y3, a1_1);
                }
                if (nm > 2u) {
                    const float4 z0 = *reinterpret_cast<const float4*>(xp2 + 4096u);
                    const float4 z1 = *reinterpret_cast<const float4*>(xp2 + 4100u);
                    const float4 z2 = *reinterpret_cast<const float4*>(xp2 + 4104u);
                    const float4 z3 = *reinterpret_cast<const float4*>(xp2 + 4108u);
                    float4       w0{}, w1{}, w2{}, w3{};
                    if (nm > 3u) {
                        w0 = *reinterpret_cast<const float4*>(xp3 + 4096u);
                        w1 = *reinterpret_cast<const float4*>(xp3 + 4100u);
                        w2 = *reinterpret_cast<const float4*>(xp3 + 4104u);
                        w3 = *reinterpret_cast<const float4*>(xp3 + 4108u);
                    }
                    a0_2 = dot16_i8(wv0_1, z0, z1, z2, z3, a0_2);
                    if (has_r1) a1_2 = dot16_i8(wv1_1, z0, z1, z2, z3, a1_2);
                    if (nm > 3u) {
                        a0_3 = dot16_i8(wv0_1, w0, w1, w2, w3, a0_3);
                        if (has_r1) a1_3 = dot16_i8(wv1_1, w0, w1, w2, w3, a1_3);
                    }
                }
            }

            a0_0 = wave32_sum(a0_0);
            a1_0 = wave32_sum(a1_0);
            if (nm > 1u) {
                a0_1 = wave32_sum(a0_1);
                a1_1 = wave32_sum(a1_1);
            }
            if (nm > 2u) {
                a0_2 = wave32_sum(a0_2);
                a1_2 = wave32_sum(a1_2);
            }
            if (nm > 3u) {
                a0_3 = wave32_sum(a0_3);
                a1_3 = wave32_sum(a1_3);
            }
            if (lane == 0u) {
                s_part[((tb + 0u) * kXDownRows + 0u) * kWaves + wave] = a0_0;
                s_part[((tb + 0u) * kXDownRows + 1u) * kWaves + wave] = a1_0;
                if (nm > 1u) {
                    s_part[((tb + 1u) * kXDownRows + 0u) * kWaves + wave] = a0_1;
                    s_part[((tb + 1u) * kXDownRows + 1u) * kWaves + wave] = a1_1;
                }
                if (nm > 2u) {
                    s_part[((tb + 2u) * kXDownRows + 0u) * kWaves + wave] = a0_2;
                    s_part[((tb + 2u) * kXDownRows + 1u) * kWaves + wave] = a1_2;
                }
                if (nm > 3u) {
                    s_part[((tb + 3u) * kXDownRows + 0u) * kWaves + wave] = a0_3;
                    s_part[((tb + 3u) * kXDownRows + 1u) * kWaves + wave] = a1_3;
                }
            }
        }
    } else if (inj != nullptr) {
        uint4 wv0[4];
        uint4 wv1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            wv0[j]           = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r0 - lowrank) * 8192u + c);
            wv1[j]           = has_r1 ? *reinterpret_cast<const uint4*>(w_inj + uint64_t(r1 - lowrank) * 8192u + c) : z4;
        }
        for (uint32_t tb = 0u; tb < nt; tb += 4u) {
            const uint32_t nm  = (nt - tb) < 4u ? (nt - tb) : 4u;
            const float*   xp0 = hn + uint64_t(t0 + tb) * 8192u;
            const float*   xp1 = (nm > 1u) ? (xp0 + 8192u) : xp0;
            const float*   xp2 = (nm > 2u) ? (xp0 + 16384u) : xp0;
            const float*   xp3 = (nm > 3u) ? (xp0 + 24576u) : xp0;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   x0 = *reinterpret_cast<const float4*>(xp0 + c);
                const float4   x1 = *reinterpret_cast<const float4*>(xp0 + c + 4u);
                a0_0              = dot8(wv0[j], x0, x1, a0_0);
                if (has_r1) a1_0 = dot8(wv1[j], x0, x1, a1_0);
                if (nm > 1u) {
                    const float4 y0 = *reinterpret_cast<const float4*>(xp1 + c);
                    const float4 y1 = *reinterpret_cast<const float4*>(xp1 + c + 4u);
                    a0_1            = dot8(wv0[j], y0, y1, a0_1);
                    if (has_r1) a1_1 = dot8(wv1[j], y0, y1, a1_1);
                }
                if (nm > 2u) {
                    const float4 z0 = *reinterpret_cast<const float4*>(xp2 + c);
                    const float4 z1 = *reinterpret_cast<const float4*>(xp2 + c + 4u);
                    a0_2            = dot8(wv0[j], z0, z1, a0_2);
                    if (has_r1) a1_2 = dot8(wv1[j], z0, z1, a1_2);
                }
                if (nm > 3u) {
                    const float4 w0 = *reinterpret_cast<const float4*>(xp3 + c);
                    const float4 w1 = *reinterpret_cast<const float4*>(xp3 + c + 4u);
                    a0_3            = dot8(wv0[j], w0, w1, a0_3);
                    if (has_r1) a1_3 = dot8(wv1[j], w0, w1, a1_3);
                }
            }
            a0_0 = wave32_sum(a0_0);
            a1_0 = wave32_sum(a1_0);
            if (nm > 1u) {
                a0_1 = wave32_sum(a0_1);
                a1_1 = wave32_sum(a1_1);
            }
            if (nm > 2u) {
                a0_2 = wave32_sum(a0_2);
                a1_2 = wave32_sum(a1_2);
            }
            if (nm > 3u) {
                a0_3 = wave32_sum(a0_3);
                a1_3 = wave32_sum(a1_3);
            }
            if (lane == 0u) {
                s_part[((tb + 0u) * kXDownRows + 0u) * kWaves + wave] = a0_0;
                s_part[((tb + 0u) * kXDownRows + 1u) * kWaves + wave] = a1_0;
                if (nm > 1u) {
                    s_part[((tb + 1u) * kXDownRows + 0u) * kWaves + wave] = a0_1;
                    s_part[((tb + 1u) * kXDownRows + 1u) * kWaves + wave] = a1_1;
                }
                if (nm > 2u) {
                    s_part[((tb + 2u) * kXDownRows + 0u) * kWaves + wave] = a0_2;
                    s_part[((tb + 2u) * kXDownRows + 1u) * kWaves + wave] = a1_2;
                }
                if (nm > 3u) {
                    s_part[((tb + 3u) * kXDownRows + 0u) * kWaves + wave] = a0_3;
                    s_part[((tb + 3u) * kXDownRows + 1u) * kWaves + wave] = a1_3;
                }
            }
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) {
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else if (inj != nullptr) {
                inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_t1(const float* __restrict__ hn,
                                                              const int8_t* __restrict__ w_down_i8,
                                                              const float* __restrict__ w_down_s,
                                                              const uint16_t* __restrict__ w_inj,
                                                              float* __restrict__ dws, float* __restrict__ inj,
                                                              uint32_t K, uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_red[kWaves];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t  tid   = threadIdx.x;
    const uint32_t  lane  = tid & 31u;
    const uint32_t  wave  = tid >> 5;
    const bool      is_i8 = r < lowrank;
    const int8_t*   wi8   = w_down_i8 + uint64_t(r) * K;
    const uint16_t* wbf   = w_inj + uint64_t(r - lowrank) * K;

    auto load_chunk = [&](uint32_t c, bool ok, uint4& wv, float4& x0, float4& x1) {
        wv = make_uint4(0u, 0u, 0u, 0u);
        x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        x1 = x0;
        if (ok) {
            x0 = *reinterpret_cast<const float4*>(hn + c);
            x1 = *reinterpret_cast<const float4*>(hn + c + 4u);
            if (is_i8) {
                const uint2 qv = *reinterpret_cast<const uint2*>(wi8 + c);
                wv.x = qv.x;
                wv.y = qv.y;
            } else {
                wv = *reinterpret_cast<const uint4*>(wbf + c);
            }
        }
    };

    const uint32_t c0 = tid * 8u;
    uint4          w_cur{};
    float4         x0_cur{}, x1_cur{};
    load_chunk(c0, kFullK || (c0 < K), w_cur, x0_cur, x1_cur);

    float a = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c_cur  = (j * 256u + tid) * 8u;
        const bool     ok_cur = kFullK || (c_cur < K);
        uint4          w_nxt{};
        float4         x0_nxt{}, x1_nxt{};
        if (j + 1u < NIT) {
            const uint32_t c_nxt = ((j + 1u) * 256u + tid) * 8u;
            load_chunk(c_nxt, kFullK || (c_nxt < K), w_nxt, x0_nxt, x1_nxt);
        }
        if (ok_cur) {
            if (is_i8) {
                a = dot8_i8(make_uint2(w_cur.x, w_cur.y), x0_cur, x1_cur, a);
            } else {
                a = dot8(w_cur, x0_cur, x1_cur, a);
            }
        }
        if (j + 1u < NIT) {
            w_cur  = w_nxt;
            x0_cur = x0_nxt;
            x1_cur = x1_nxt;
        }
    }
    a = wave32_sum(a);
    if (lane == 0u) s_red[wave] = a;
    const float w_sc = (tid == 0u && is_i8) ? w_down_s[r] : 0.0f;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_red[0];
#pragma unroll
        for (uint32_t w = 1; w < kWaves; ++w) sum += s_red[w];
        if (is_i8) dws[r] = silu_f32((sum * w_sc) / float(hc));
        else       inj[r - lowrank] = 2.0f * sigmoid_f32(sum / float(hc));
    }
}

// Fused T == 1 zero-centered RMSNorm + hc_down(+inj) for S == 4, H == 2048, K == 8192, INT8 w_down:
// computes inv_rms[0..3] bit-identically to launch_zero_centered_rmsnorm, streams h + norm_w into the exact
// k_hc_down_x_i8_t1 dot8_i8/dot8 accumulation order, and has blockIdx.x == 0 store hnw[0..8191] for up_mix.
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_t1(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj,
    uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ float s_rms[4u][kWaves];
    __shared__ float s_inv[4u];
    __shared__ float s_red[kWaves];

    const uint32_t r = blockIdx.x;
    if (r >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier

    const uint32_t  tid      = threadIdx.x;
    const uint32_t  lane     = tid & 31u;
    const uint32_t  wave     = tid >> 5;
    const bool      is_i8    = r < lowrank;
    const bool      write_hn = (r == 0u);
    const int8_t*   wi8      = is_i8 ? (w_down_i8 + uint64_t(r) * 8192u) : nullptr;
    const uint16_t* wbf      = is_i8 ? nullptr : (w_inj + uint64_t(r - lowrank) * 8192u);

    // Phase 1: exact zero-centered RMSNorm inv_rms[0..3] (matches k_rmsnorm<uint16_t, float, 256u, false>).
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = h + uint64_t(s) * 2048u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        float sum = s_rms[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
        s_inv[tid] = 1.0f / sqrtf(sum / float(2048u) + eps);
    }
    q4_lds_barrier();

    // Phase 2: stream h, norm_w, and weights across j = 0..3 (j == stream s).
    auto load_chunk = [&](uint32_t c, uint4& hv, uint4& nw, uint4& wv) {
        hv = *reinterpret_cast<const uint4*>(h + c);
        nw = *reinterpret_cast<const uint4*>(norm_w + c);
        wv = make_uint4(0u, 0u, 0u, 0u);
        if (is_i8) {
            const uint2 qv = *reinterpret_cast<const uint2*>(wi8 + c);
            wv.x = qv.x;
            wv.y = qv.y;
        } else {
            wv = *reinterpret_cast<const uint4*>(wbf + c);
        }
    };

    const uint32_t c0 = tid * 8u;
    uint4          hv_cur{}, nw_cur{}, wv_cur{};
    load_chunk(c0, hv_cur, nw_cur, wv_cur);

    float a = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c_cur = (j * 256u + tid) * 8u;
        uint4          hv_nxt{}, nw_nxt{}, wv_nxt{};
        if (j + 1u < 4u) {
            const uint32_t c_nxt = ((j + 1u) * 256u + tid) * 8u;
            load_chunk(c_nxt, hv_nxt, nw_nxt, wv_nxt);
        }
        const float  inv_r = s_inv[j];
        const float  o0    = (bf_lo(hv_cur.x) * inv_r) * (1.0f + bf_lo(nw_cur.x));
        const float  o1    = (bf_hi(hv_cur.x) * inv_r) * (1.0f + bf_hi(nw_cur.x));
        const float  o2    = (bf_lo(hv_cur.y) * inv_r) * (1.0f + bf_lo(nw_cur.y));
        const float  o3    = (bf_hi(hv_cur.y) * inv_r) * (1.0f + bf_hi(nw_cur.y));
        const float  o4    = (bf_lo(hv_cur.z) * inv_r) * (1.0f + bf_lo(nw_cur.z));
        const float  o5    = (bf_hi(hv_cur.z) * inv_r) * (1.0f + bf_hi(nw_cur.z));
        const float  o6    = (bf_lo(hv_cur.w) * inv_r) * (1.0f + bf_lo(nw_cur.w));
        const float  o7    = (bf_hi(hv_cur.w) * inv_r) * (1.0f + bf_hi(nw_cur.w));
        const float4 x0    = make_float4(o0, o1, o2, o3);
        const float4 x1    = make_float4(o4, o5, o6, o7);
        if (write_hn) {
            *reinterpret_cast<float4*>(hnw + c_cur)      = x0;
            *reinterpret_cast<float4*>(hnw + c_cur + 4u) = x1;
        }
        if (is_i8) {
            a = dot8_i8(make_uint2(wv_cur.x, wv_cur.y), x0, x1, a);
        } else {
            a = dot8(wv_cur, x0, x1, a);
        }
        if (j + 1u < 4u) {
            hv_cur = hv_nxt;
            nw_cur = nw_nxt;
            wv_cur = wv_nxt;
        }
    }
    a = wave32_sum(a);
    if (lane == 0u) s_red[wave] = a;
    const float w_sc = (tid == 0u && is_i8) ? w_down_s[r] : 0.0f;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_red[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_red[w];
        if (is_i8) dws[r] = silu_f32((sum * w_sc) / 4.0f);
        else       inj[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
    }
}

// Multi-row k_hc_norm_down_x_i8_t1 (MAGNETO_Q4_HC_T1_MULTI, default ON): one block handles kT1Rows = 4 consecutive rows
// (W_down rows, then W_inj rows; a block may mix both kinds when lowrank % 4 != 0), so the RMSNorm and the
// (x0, x1) = hn computation run once per 4 rows instead of once per row: 65 blocks x 8 waves = 520 waves at the production
// shape (260 rows), clear of the 2048-wave window, and 4x fewer redundant norm / hn / norm_w loads.
// Bit-identical per row to k_hc_norm_down_x_i8_t1:
//   - Phase 1 keeps the exact per-thread element order (thread tid sums h[s][k * 256 + tid], k = 0..7, via fmaf), the wave32
//     butterfly and the ascending-wave merge. To vectorize the global loads (one uint4 per stream per thread) the
//     chunk is bounced through LDS (s_h) and re-read as u16 in the original order; the same uint4 registers double as
//     the Phase 2 h chunks (chunk (j * 256 + tid) of the 8192-long row IS stream j, chunk tid).
//   - Phase 2: per j = 0..3 and per row the same ascending dot8_i8 / dot8 chain, wave32 butterfly, ascending-wave
//     sum, `/ 4.0f`, silu / sigmoid. The weights and norm_w are loaded before Phase 1 (latency hidden behind the norm).
// LDS 16,656 B. blockIdx.x == 0 (rows 0..3) stores hnw.
constexpr uint32_t kT1Rows = 4u;

__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_t1_multi(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj,
    uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ uint4 s_h[4u][256u];                 // 16,384 B  h [4 streams][2048] BF16 as uint4 chunks
    __shared__ float s_rms[4u][kWaves];             //    128 B
    __shared__ float s_inv[4u];                     //     16 B
    __shared__ float s_red[kT1Rows][kWaves];        //    128 B
    const uint32_t row0 = blockIdx.x * kT1Rows;
    if (row0 >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    // Early loads: weights of the 4 rows x 4 chunks, norm_w, and the h chunks (uint4 j = stream j, chunk tid).
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       wv[kT1Rows][4];
    bool        is_i8[kT1Rows];
#pragma unroll
    for (uint32_t a = 0u; a < kT1Rows; ++a) {
        const uint32_t r     = row0 + a;
        const bool     valid = r < rows;
        is_i8[a]             = r < lowrank;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint4 v = z4;
            if (valid) {
                const uint32_t c = (j * 256u + tid) * 8u;
                if (is_i8[a]) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(w_down_i8 + uint64_t(r) * 8192u + c);
                    v.x            = qv.x;
                    v.y            = qv.y;
                } else {
                    v = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r - lowrank) * 8192u + c);
                }
            }
            wv[a][j] = v;
        }
    }
    uint4 nw[4];
    uint4 hv[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        nw[j]            = *reinterpret_cast<const uint4*>(norm_w + c);
        hv[j]            = *reinterpret_cast<const uint4*>(h + c);
        s_h[j][tid]      = hv[j];
    }
    q4_lds_barrier();  // s_h visible

    // Phase 1: exact zero-centered RMSNorm inv_rms[0..3] (matches k_rmsnorm<uint16_t, float, 256u, false>).
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        float sum = s_rms[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
        s_inv[tid] = 1.0f / sqrtf(sum / float(2048u) + eps);
    }
    q4_lds_barrier();

    // Phase 2: (x0, x1) once per j for all 4 rows; ascending j chain per row.
    float acc[kT1Rows];
#pragma unroll
    for (uint32_t a = 0u; a < kT1Rows; ++a) acc[a] = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c_cur = (j * 256u + tid) * 8u;
        const float    inv_r = s_inv[j];
        const float    o0    = (bf_lo(hv[j].x) * inv_r) * (1.0f + bf_lo(nw[j].x));
        const float    o1    = (bf_hi(hv[j].x) * inv_r) * (1.0f + bf_hi(nw[j].x));
        const float    o2    = (bf_lo(hv[j].y) * inv_r) * (1.0f + bf_lo(nw[j].y));
        const float    o3    = (bf_hi(hv[j].y) * inv_r) * (1.0f + bf_hi(nw[j].y));
        const float    o4    = (bf_lo(hv[j].z) * inv_r) * (1.0f + bf_lo(nw[j].z));
        const float    o5    = (bf_hi(hv[j].z) * inv_r) * (1.0f + bf_hi(nw[j].z));
        const float    o6    = (bf_lo(hv[j].w) * inv_r) * (1.0f + bf_lo(nw[j].w));
        const float    o7    = (bf_hi(hv[j].w) * inv_r) * (1.0f + bf_hi(nw[j].w));
        const float4   x0    = make_float4(o0, o1, o2, o3);
        const float4   x1    = make_float4(o4, o5, o6, o7);
        if (blockIdx.x == 0u) {
            *reinterpret_cast<float4*>(hnw + c_cur)      = x0;
            *reinterpret_cast<float4*>(hnw + c_cur + 4u) = x1;
        }
#pragma unroll
        for (uint32_t a = 0u; a < kT1Rows; ++a) {
            if (is_i8[a]) {
                acc[a] = dot8_i8(make_uint2(wv[a][j].x, wv[a][j].y), x0, x1, acc[a]);
            } else {
                acc[a] = dot8(wv[a][j], x0, x1, acc[a]);
            }
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < kT1Rows; ++a) {
        const float v = wave32_sum(acc[a]);
        if (lane == 0u) s_red[a][wave] = v;
    }
    const float w_sc = (tid < kT1Rows && (row0 + tid) < lowrank) ? w_down_s[row0 + tid] : 0.0f;
    q4_lds_barrier();
    if (tid < kT1Rows) {
        const uint32_t r = row0 + tid;
        if (r < rows) {
            float sum = s_red[tid][0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += s_red[tid][w];
            if (r < lowrank) dws[r] = silu_f32((sum * w_sc) / 4.0f);
            else             inj[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
        }
    }
}

// High-BW uint4 (16B) T == 1 fused RMSNorm + hc_down (+ optional inj) for S == 4, H == 2048, K == 8192:
// 2 rows/block -> 128 blocks = 2 blocks/CU for R=256 (130 blocks with inj, stall-free); 16 KiB LDS holds h[4][2048]
// BF16; coalesced uint4 (16B) int8 weight loads (256 * 16B = 4096B per stride, 2 strides for K=8192) with 2-stage
// register prefetch; exact FP32 accumulation; supports both inj != nullptr and inj == nullptr; PRIV=0.
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_t1_vec16(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj,
    uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ uint4 s_h[4u][256u];     // 16,384 B: h[4][2048] BF16
    __shared__ float s_rms[4u][kWaves]; //    128 B
    __shared__ float s_inv[4u];         //     16 B
    __shared__ float s_red[2u][kWaves]; //     64 B

    const uint32_t row0 = blockIdx.x * 2u;
    if (row0 >= rows) return;  // block-uniform, before any barrier

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t r1     = row0 + 1u;
    const bool     has_r1 = r1 < rows;

    // Load h into 16 KiB LDS (coalesced 16B loads).
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        s_h[s][tid] = *reinterpret_cast<const uint4*>(h + (s * 256u + tid) * 8u);
    }
    q4_lds_barrier();

    // Phase 1: exact zero-centered RMSNorm inv_rms[0..3].
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        float sum = s_rms[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
        s_inv[tid] = 1.0f / sqrtf(sum / 2048.0f + eps);
    }
    q4_lds_barrier();

    // Phase 2: stream hn from LDS + norm_w against 2-stage register-prefetched uint4 weights.
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float       a0 = 0.0f;
    float       a1 = 0.0f;
    if (row0 < lowrank) {
        // lowrank is even (multiple of 8), so row0 < lowrank implies r1 < lowrank.
        const int8_t* wi0    = w_down_i8 + uint64_t(row0) * 8192u + tid * 16u;
        const int8_t* wi1    = w_down_i8 + uint64_t(r1) * 8192u + tid * 16u;
        uint4         w0_cur = *reinterpret_cast<const uint4*>(wi0);
        uint4         w1_cur = has_r1 ? *reinterpret_cast<const uint4*>(wi1) : z4;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            uint4 w0_nxt = z4;
            uint4 w1_nxt = z4;
            if (k16 == 0u) {
                w0_nxt = *reinterpret_cast<const uint4*>(wi0 + 4096u);
                if (has_r1) w1_nxt = *reinterpret_cast<const uint4*>(wi1 + 4096u);
            }
            const uint32_t c     = k16 * 4096u + tid * 16u;
            const uint32_t s     = k16 * 2u + (tid >> 7);
            const uint32_t idx8  = (tid & 127u) * 2u;
            const float    inv_r = s_inv[s];
            const uint4    hv0   = s_h[s][idx8];
            const uint4    hv1   = s_h[s][idx8 + 1u];
            const uint4    nw0   = *reinterpret_cast<const uint4*>(norm_w + c);
            const uint4    nw1   = *reinterpret_cast<const uint4*>(norm_w + c + 8u);
            const float4   x0    = make_float4((bf_lo(hv0.x) * inv_r) * (1.0f + bf_lo(nw0.x)),
                                               (bf_hi(hv0.x) * inv_r) * (1.0f + bf_hi(nw0.x)),
                                               (bf_lo(hv0.y) * inv_r) * (1.0f + bf_lo(nw0.y)),
                                               (bf_hi(hv0.y) * inv_r) * (1.0f + bf_hi(nw0.y)));
            const float4   x1    = make_float4((bf_lo(hv0.z) * inv_r) * (1.0f + bf_lo(nw0.z)),
                                               (bf_hi(hv0.z) * inv_r) * (1.0f + bf_hi(nw0.z)),
                                               (bf_lo(hv0.w) * inv_r) * (1.0f + bf_lo(nw0.w)),
                                               (bf_hi(hv0.w) * inv_r) * (1.0f + bf_hi(nw0.w)));
            const float4   x2    = make_float4((bf_lo(hv1.x) * inv_r) * (1.0f + bf_lo(nw1.x)),
                                               (bf_hi(hv1.x) * inv_r) * (1.0f + bf_hi(nw1.x)),
                                               (bf_lo(hv1.y) * inv_r) * (1.0f + bf_lo(nw1.y)),
                                               (bf_hi(hv1.y) * inv_r) * (1.0f + bf_hi(nw1.y)));
            const float4   x3    = make_float4((bf_lo(hv1.z) * inv_r) * (1.0f + bf_lo(nw1.z)),
                                               (bf_hi(hv1.z) * inv_r) * (1.0f + bf_hi(nw1.z)),
                                               (bf_lo(hv1.w) * inv_r) * (1.0f + bf_lo(nw1.w)),
                                               (bf_hi(hv1.w) * inv_r) * (1.0f + bf_hi(nw1.w)));
            if (blockIdx.x == 0u) {
                *reinterpret_cast<float4*>(hnw + c)       = x0;
                *reinterpret_cast<float4*>(hnw + c + 4u)  = x1;
                *reinterpret_cast<float4*>(hnw + c + 8u)  = x2;
                *reinterpret_cast<float4*>(hnw + c + 12u) = x3;
            }
            a0 = dot16_i8(w0_cur, x0, x1, x2, x3, a0);
            if (has_r1) a1 = dot16_i8(w1_cur, x0, x1, x2, x3, a1);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
    } else if (inj != nullptr) {
        const uint16_t* wb0    = w_inj + uint64_t(row0 - lowrank) * 8192u + tid * 8u;
        const uint16_t* wb1    = w_inj + uint64_t(r1 - lowrank) * 8192u + tid * 8u;
        uint4           w0_cur = *reinterpret_cast<const uint4*>(wb0);
        uint4           w1_cur = has_r1 ? *reinterpret_cast<const uint4*>(wb1) : z4;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint4 w0_nxt = z4;
            uint4 w1_nxt = z4;
            if (j + 1u < 4u) {
                w0_nxt = *reinterpret_cast<const uint4*>(wb0 + (j + 1u) * 2048u);
                if (has_r1) w1_nxt = *reinterpret_cast<const uint4*>(wb1 + (j + 1u) * 2048u);
            }
            const uint4  hv    = s_h[j][tid];
            const uint4  nw    = *reinterpret_cast<const uint4*>(norm_w + (j * 256u + tid) * 8u);
            const float  inv_r = s_inv[j];
            const float4 x0    = make_float4((bf_lo(hv.x) * inv_r) * (1.0f + bf_lo(nw.x)),
                                             (bf_hi(hv.x) * inv_r) * (1.0f + bf_hi(nw.x)),
                                             (bf_lo(hv.y) * inv_r) * (1.0f + bf_lo(nw.y)),
                                             (bf_hi(hv.y) * inv_r) * (1.0f + bf_hi(nw.y)));
            const float4 x1    = make_float4((bf_lo(hv.z) * inv_r) * (1.0f + bf_lo(nw.z)),
                                             (bf_hi(hv.z) * inv_r) * (1.0f + bf_hi(nw.z)),
                                             (bf_lo(hv.w) * inv_r) * (1.0f + bf_lo(nw.w)),
                                             (bf_hi(hv.w) * inv_r) * (1.0f + bf_hi(nw.w)));
            a0 = dot8(w0_cur, x0, x1, a0);
            if (has_r1) a1 = dot8(w1_cur, x0, x1, a1);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
    }

    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    if (lane == 0u) {
        s_red[0][wave] = a0;
        s_red[1][wave] = a1;
    }
    const float sc0 = (tid == 0u && row0 < lowrank) ? w_down_s[row0] : 0.0f;
    const float sc1 = (tid == 1u && has_r1 && r1 < lowrank) ? w_down_s[r1] : 0.0f;
    q4_lds_barrier();
    if (tid < 2u) {
        const uint32_t r = row0 + tid;
        if (r < rows) {
            float sum = s_red[tid][0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += s_red[tid][w];
            const float sc = (tid == 0u) ? sc0 : sc1;
            if (r < lowrank) {
                dws[r] = silu_f32((sum * sc) / 4.0f);
            } else if (inj != nullptr) {
                inj[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
            }
        }
    }
}

constexpr uint32_t kXUpCols = 2u;

// Low-VGPR streaming Class X up+mix for T == 1: keeps only 2 streams of W_up in flight (cur + nxt prefetch)
// so occupancy doubles while maintaining 0-bit-diff with k_hc_up_mix_x<NS> (`T >= 2`).
template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_t1(const float* __restrict__ hn,
                                                               const float* __restrict__ dws,
                                                               const uint16_t* __restrict__ w_up,
                                                               uint16_t* __restrict__ x_out,
                                                               uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;  // wave-uniform; no barriers
    const bool     has_d1 = (d0 + 1u) < hidden;
    const uint32_t c      = lane * 8u;
    const bool     active = c < lowrank;
    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
    if (active) {
        x0 = *reinterpret_cast<const float4*>(dws + c);
        x1 = *reinterpret_cast<const float4*>(dws + c + 4u);
    }
    const uint16_t* base_row = w_up + uint64_t(d0) * lowrank + c;
    const uint64_t  s_stride = uint64_t(hidden) * lowrank;
    uint4 wa_cur = active ? *reinterpret_cast<const uint4*>(base_row) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wb_cur = (active && has_d1) ? *reinterpret_cast<const uint4*>(base_row + lowrank) : make_uint4(0u, 0u, 0u, 0u);
    const float* hnr = hn + d0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < NS; ++s) {
        uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 wb_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1u < NS && active) {
            const uint16_t* nrow = base_row + uint64_t(s + 1u) * s_stride;
            wa_nxt = *reinterpret_cast<const uint4*>(nrow);
            if (has_d1) wb_nxt = *reinterpret_cast<const uint4*>(nrow + lowrank);
        }
        const float da = wave32_sum(dot8(wa_cur, x0, x1, 0.0f));
        const float db = wave32_sum(dot8(wb_cur, x0, x1, 0.0f));
        if (lane == 0u) {
            acc0 = fmaf(sigmoid_f32(da), hnr[uint64_t(s) * hidden], acc0);
            if (has_d1) acc1 = fmaf(sigmoid_f32(db), hnr[uint64_t(s) * hidden + 1u], acc1);
        }
        wa_cur = wa_nxt;
        wb_cur = wb_nxt;
    }
    if (lane == 0u) {
        uint16_t* xo = x_out + d0;
        xo[0] = f2bf_rne(acc0 / float(NS));
        if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
    }
}

// High-BW uint4 (16B) T == 1 up+mix: dws[256] staged in 1 KiB LDS; 128 blocks = 2 blocks/CU for H=2048 (8 waves x 2
// columns/wave; each 16-lane half-wave owns one column and 16B-aligned uint4 int8 weight chunks -> 512 contiguous bytes
// per wave load) with 2-stage register prefetch over s = 0..NS-1. Exact 0-bit-diff vs k_hc_up_mix_x_i8_t1 /
// k_hc_up_mix_x_i8 via group16_sum(p_even + p_odd). PRIV=0.
template <uint32_t NS>
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_t1_vec16(const float* __restrict__ hn,
                                                                      const float* __restrict__ dws,
                                                                      const int8_t* __restrict__ w_up_i8,
                                                                      const float* __restrict__ w_up_s,
                                                                      uint16_t* __restrict__ x_out, uint32_t hidden,
                                                                      uint32_t lowrank) {
    __shared__ __align__(16) float s_dws[256u];  // 1 KiB LDS (16B-aligned for float4 loads)
    const uint32_t   tid = threadIdx.x;
    if (tid < lowrank) s_dws[tid] = dws[tid];
    q4_lds_barrier();

    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kWaves + wid) * 2u + half;
    if (d >= hidden) return;  // half-wave uniform; barrier already passed

    const uint32_t c      = sub * 16u;
    const bool     active = c < lowrank;
    float4         x0     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4         x1     = x0;
    float4         x2     = x0;
    float4         x3     = x0;
    if (active) {
        x0 = *reinterpret_cast<const float4*>(s_dws + c);
        x1 = *reinterpret_cast<const float4*>(s_dws + c + 4u);
        x2 = *reinterpret_cast<const float4*>(s_dws + c + 8u);
        x3 = *reinterpret_cast<const float4*>(s_dws + c + 12u);
    }

    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w_cur    = active ? *reinterpret_cast<const uint4*>(w_base) : make_uint4(0u, 0u, 0u, 0u);
    float          ws_s[NS]{};
    float          hn_s[NS]{};
    if (sub == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) {
            const uint64_t off = uint64_t(s) * hidden + d;
            ws_s[s]            = w_up_s[off];
            hn_s[s]            = hn[off];
        }
    }

    float acc = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < NS; ++s) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1u < NS && active) {
            w_nxt = *reinterpret_cast<const uint4*>(w_base + uint64_t(s + 1u) * s_stride);
        }
        const float p0 = dot8_i8(make_uint2(w_cur.x, w_cur.y), x0, x1, 0.0f);
        const float p1 = dot8_i8(make_uint2(w_cur.z, w_cur.w), x2, x3, 0.0f);
        const float dp = group16_sum(p0 + p1);
        if (sub == 0u) {
            acc = fmaf(sigmoid_f32(dp * ws_s[s]), hn_s[s], acc);
        }
        w_cur = w_nxt;
    }
    if (sub == 0u) {
        x_out[d] = f2bf_rne(acc / float(NS));
    }
}

// Class X up + mix: grid (ceil(H / 16)', ceil(T / 16)), block 256; wave -> the two hidden indices d0 = 2 w', d0 + 1
// (d0 + 1 absent for odd H: wave-uniform flag), NS = hc register-resident W_up rows per index (lane holds 8 of the
// <= 256 low-rank columns of each; rows s*H + d0 and s*H + d0 + 1 are adjacent, 1 KB contiguous per s), loops over
// <= 16 tokens; the dws chunk of each token is loaded once for both indices. Per index exactly the arithmetic of
// k_hc_up_mix (bit-identical to it), so each token row is independent of the group size.

template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x(const float* __restrict__ hn, const float* __restrict__ dws,
                                                            const uint16_t* __restrict__ w_up,
                                                            uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                            uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;  // wave-uniform; no barriers in this kernel
    const bool     has_d1 = (d0 + 1u) < hidden;  // wave-uniform
    const uint32_t t0 = blockIdx.y * kXTokens;
    const uint32_t nt = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t c  = lane * 8u;
    const bool     active = c < lowrank;
    uint4 wa[NS];
    uint4 wb[NS];
#pragma unroll
    for (uint32_t s = 0; s < NS; ++s) {
        wa[s] = make_uint4(0u, 0u, 0u, 0u);
        wb[s] = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint16_t* row = w_up + uint64_t(s * hidden + d0) * lowrank + c;
            wa[s] = *reinterpret_cast<const uint4*>(row);
            if (has_d1) wb[s] = *reinterpret_cast<const uint4*>(row + lowrank);
        }
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* dr = dws + uint64_t(t0 + t) * lowrank;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
        if (active) {
            x0 = *reinterpret_cast<const float4*>(dr + c);
            x1 = *reinterpret_cast<const float4*>(dr + c + 4u);
        }
        float da[NS];
        float db[NS];
#pragma unroll
        for (uint32_t s = 0; s < NS; ++s) {
            da[s] = wave32_sum(dot8(wa[s], x0, x1, 0.0f));
            db[s] = wave32_sum(dot8(wb[s], x0, x1, 0.0f));
        }
        if (lane == 0u) {
            const float* hnr  = hn + uint64_t(t0 + t) * NS * hidden;
            float        acc0 = 0.0f;
            float        acc1 = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < NS; ++s) {
                acc0 = fmaf(sigmoid_f32(da[s]), hnr[s * hidden + d0], acc0);
                if (has_d1) acc1 = fmaf(sigmoid_f32(db[s]), hnr[s * hidden + d0 + 1u], acc1);
            }
            uint16_t* xo = x_out + uint64_t(t0 + t) * hidden + d0;
            xo[0] = f2bf_rne(acc0 / float(NS));
            if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
        }
    }
}

template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_t1(const float* __restrict__ hn,
                                                                  const float* __restrict__ dws,
                                                                  const int8_t* __restrict__ w_up_i8,
                                                                  const float* __restrict__ w_up_s,
                                                                  uint16_t* __restrict__ x_out,
                                                                  uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;
    const bool     has_d1 = (d0 + 1u) < hidden;
    const uint32_t c      = lane * 8u;
    const bool     active = c < lowrank;
    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
    if (active) {
        x0 = *reinterpret_cast<const float4*>(dws + c);
        x1 = *reinterpret_cast<const float4*>(dws + c + 4u);
    }
    const int8_t*  base_row = w_up_i8 + uint64_t(d0) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint2 wa_cur = active ? *reinterpret_cast<const uint2*>(base_row) : make_uint2(0u, 0u);
    uint2 wb_cur = (active && has_d1) ? *reinterpret_cast<const uint2*>(base_row + lowrank) : make_uint2(0u, 0u);
    const float* hnr = hn + d0;
    float        sa[NS]{}, sb[NS]{}, ha[NS]{}, hb[NS]{};
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) {
            const uint64_t off = uint64_t(s) * hidden;
            const float*   sp  = w_up_s + off + d0;
            const float*   hp  = hnr + off;
            // d0 is even: one 8 B load of the (d0, d0 + 1) pair when the address is 8 B aligned (same values).
            if (has_d1 && ((reinterpret_cast<uintptr_t>(sp) & 7u) == 0u)) {
                const float2 sv = *reinterpret_cast<const float2*>(sp);
                sa[s]           = sv.x;
                sb[s]           = sv.y;
            } else {
                sa[s] = sp[0];
                sb[s] = has_d1 ? sp[1] : 0.0f;
            }
            if (has_d1 && ((reinterpret_cast<uintptr_t>(hp) & 7u) == 0u)) {
                const float2 hv2 = *reinterpret_cast<const float2*>(hp);
                ha[s]            = hv2.x;
                hb[s]            = hv2.y;
            } else {
                ha[s] = hp[0];
                hb[s] = has_d1 ? hp[1] : 0.0f;
            }
        }
    }
    float da[NS]{}, db[NS]{};
#pragma unroll
    for (uint32_t s = 0u; s < NS; ++s) {
        uint2 wa_nxt = make_uint2(0u, 0u);
        uint2 wb_nxt = make_uint2(0u, 0u);
        if (s + 1u < NS && active) {
            const int8_t* nrow = base_row + uint64_t(s + 1u) * s_stride;
            wa_nxt = *reinterpret_cast<const uint2*>(nrow);
            if (has_d1) wb_nxt = *reinterpret_cast<const uint2*>(nrow + lowrank);
        }
        da[s]  = wave32_sum(dot8_i8(wa_cur, x0, x1, 0.0f));
        db[s]  = wave32_sum(dot8_i8(wb_cur, x0, x1, 0.0f));
        wa_cur = wa_nxt;
        wb_cur = wb_nxt;
    }
    if (lane == 0u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) {
            acc0 = fmaf(sigmoid_f32(da[s] * sa[s]), ha[s], acc0);
            if (has_d1) acc1 = fmaf(sigmoid_f32(db[s] * sb[s]), hb[s], acc1);
        }
        uint16_t* xo = x_out + d0;
        xo[0] = f2bf_rne(acc0 / float(NS));
        if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
    }
}

template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8(const float* __restrict__ hn,
                                                               const float* __restrict__ dws,
                                                               const int8_t* __restrict__ w_up_i8,
                                                               const float* __restrict__ w_up_s,
                                                               uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                               uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;
    const bool     has_d1 = (d0 + 1u) < hidden;
    const uint32_t t0 = blockIdx.y * kXTokens;
    const uint32_t nt = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t c  = lane * 8u;
    const bool     active = c < lowrank;
    uint2 wa[NS];
    uint2 wb[NS];
    float sa[NS];
    float sb[NS];
#pragma unroll
    for (uint32_t s = 0; s < NS; ++s) {
        wa[s] = make_uint2(0u, 0u);
        wb[s] = make_uint2(0u, 0u);
        sa[s] = 0.0f;
        sb[s] = 0.0f;
        if (active) {
            const int8_t* row = w_up_i8 + uint64_t(s * hidden + d0) * lowrank + c;
            wa[s] = *reinterpret_cast<const uint2*>(row);
            if (has_d1) wb[s] = *reinterpret_cast<const uint2*>(row + lowrank);
        }
        sa[s] = w_up_s[uint64_t(s) * hidden + d0];
        if (has_d1) sb[s] = w_up_s[uint64_t(s) * hidden + d0 + 1u];
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* dr = dws + uint64_t(t0 + t) * lowrank;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
        if (active) {
            x0 = *reinterpret_cast<const float4*>(dr + c);
            x1 = *reinterpret_cast<const float4*>(dr + c + 4u);
        }
        float da[NS];
        float db[NS];
#pragma unroll
        for (uint32_t s = 0; s < NS; ++s) {
            da[s] = wave32_sum(dot8_i8(wa[s], x0, x1, 0.0f)) * sa[s];
            db[s] = wave32_sum(dot8_i8(wb[s], x0, x1, 0.0f)) * sb[s];
        }
        if (lane == 0u) {
            const float* hnr  = hn + uint64_t(t0 + t) * NS * hidden;
            float        acc0 = 0.0f;
            float        acc1 = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < NS; ++s) {
                acc0 = fmaf(sigmoid_f32(da[s]), hnr[s * hidden + d0], acc0);
                if (has_d1) acc1 = fmaf(sigmoid_f32(db[s]), hnr[s * hidden + d0 + 1u], acc1);
            }
            uint16_t* xo = x_out + uint64_t(t0 + t) * hidden + d0;
            xo[0] = f2bf_rne(acc0 / float(NS));
            if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
        }
    }
}

// 16-lane reduce-scatter in exact group16_sum (xor 1, 2, 4, 8) IEEE addition order:
// lane sub (0..15) receives group16_sum(v[sub]) in 15 shuffles instead of 64.
__device__ __forceinline__ float reduce_scatter16(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float v8, float v9, float v10, float v11, float v12, float v13, float v14, float v15, uint32_t sub) {
    const bool  b0 = (sub & 1u) != 0u;
    const float s0 = b0 ? v0 : v1;   const float r0 = (b0 ? v1 : v0)   + __shfl_xor(s0, 1, 32);
    const float s1 = b0 ? v2 : v3;   const float r1 = (b0 ? v3 : v2)   + __shfl_xor(s1, 1, 32);
    const float s2 = b0 ? v4 : v5;   const float r2 = (b0 ? v5 : v4)   + __shfl_xor(s2, 1, 32);
    const float s3 = b0 ? v6 : v7;   const float r3 = (b0 ? v7 : v6)   + __shfl_xor(s3, 1, 32);
    const float s4 = b0 ? v8 : v9;   const float r4 = (b0 ? v9 : v8)   + __shfl_xor(s4, 1, 32);
    const float s5 = b0 ? v10 : v11; const float r5 = (b0 ? v11 : v10) + __shfl_xor(s5, 1, 32);
    const float s6 = b0 ? v12 : v13; const float r6 = (b0 ? v13 : v12) + __shfl_xor(s6, 1, 32);
    const float s7 = b0 ? v14 : v15; const float r7 = (b0 ? v15 : v14) + __shfl_xor(s7, 1, 32);
    const bool  b1 = (sub & 2u) != 0u;
    const float t0 = b1 ? r0 : r1;   const float q0 = (b1 ? r1 : r0)   + __shfl_xor(t0, 2, 32);
    const float t1 = b1 ? r2 : r3;   const float q1 = (b1 ? r3 : r2)   + __shfl_xor(t1, 2, 32);
    const float t2 = b1 ? r4 : r5;   const float q2 = (b1 ? r5 : r4)   + __shfl_xor(t2, 2, 32);
    const float t3 = b1 ? r6 : r7;   const float q3 = (b1 ? r7 : r6)   + __shfl_xor(t3, 2, 32);
    const bool  b2 = (sub & 4u) != 0u;
    const float u0 = b2 ? q0 : q1;   const float p0 = (b2 ? q1 : q0)   + __shfl_xor(u0, 4, 32);
    const float u1 = b2 ? q2 : q3;   const float p1 = (b2 ? q3 : q2)   + __shfl_xor(u1, 4, 32);
    const bool  b3 = (sub & 8u) != 0u;
    const float w0 = b3 ? p0 : p1;
    return (b3 ? p1 : p0) + __shfl_xor(w0, 8, 32);
}

// Multi-token uint4 (16B) coalesced up+mix (MAGNETO_Q4_HC_X_MTILE, default 1; NS == 4):
// stages dws[nt][lowrank] in 16 KiB LDS, holds W_up_i8 register-resident across all nt <= 16 tokens,
// tiles 4 tokens per step in registers, uses 15-shuffle reduce_scatter16 (exact group16_sum IEEE order),
// and computes all 16 sigmoid_f32 + hn loads in parallel across the 16 lanes of each half-wave
// while preserving exact 0-bit-diff vs k_hc_up_mix_x_i8_t1_vec16<4u>.
template <uint32_t NS>
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_mt_vec16(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    static_assert(NS == 4u, "k_hc_up_mix_x_i8_mt_vec16 specialized for hc == 4");
    __shared__ __align__(16) float s_dws[kXTokens][256u];  // 16 KiB LDS
    const uint32_t t0 = blockIdx.y * kXTokens;
    if (t0 >= num_tokens) return;  // block-uniform before barrier
    const uint32_t nt  = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t tid = threadIdx.x;

    if (tid < lowrank) {
        for (uint32_t t = 0u; t < nt; ++t) {
            s_dws[t][tid] = dws[uint64_t(t0 + t) * lowrank + tid];
        }
    }
    q4_lds_barrier();

    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kWaves + wid) * 2u + half;
    if (d >= hidden) return;  // half-wave uniform; barrier already passed

    const uint32_t c        = sub * 16u;
    const bool     active   = c < lowrank;
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1       = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];

    auto load_dws = [&](uint32_t t_idx, float4& x0, float4& x1, float4& x2, float4& x3) {
        x0 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c]);
        x1 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c + 4u]);
        x2 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c + 8u]);
        x3 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c + 12u]);
    };

#pragma unroll 1
    for (uint32_t tb = 0u; tb < nt; tb += 4u) {
        const uint32_t nm = (nt - tb) < 4u ? (nt - tb) : 4u;
        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        if (active) {
            float4 x0, x1, x2, x3;
            load_dws(tb, x0, x1, x2, x3);
            d00 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
            d01 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
            d02 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
            d03 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            if (nm > 1u) {
                load_dws(tb + 1u, x0, x1, x2, x3);
                d10 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d11 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d12 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d13 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            }
            if (nm > 2u) {
                load_dws(tb + 2u, x0, x1, x2, x3);
                d20 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d21 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d22 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d23 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            }
            if (nm > 3u) {
                load_dws(tb + 3u, x0, x1, x2, x3);
                d30 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d31 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d32 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d33 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            }
        }
        const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30,
                                               d31, d32, d33, sub);
        const float sig_val = sigmoid_f32(dp_mine * ws_mine);
        const float hn_val  = (m_owner < nm)
                                  ? hn[(uint64_t(t0 + tb + m_owner) * 4u + s_owner) * hidden + d]
                                  : 0.0f;
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hv = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hv, acc);
        }
        if (sub < 4u && sub < nm) {
            x_out[uint64_t(t0 + tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
        }
    }
}

// write: thread -> one element of h (in place).
template <bool kYBf16>
__global__ __launch_bounds__(256) void k_hc_write(uint16_t* __restrict__ h, const void* __restrict__ y,
                                                  const float* __restrict__ inj, uint32_t num_tokens,
                                                  uint32_t hidden, uint32_t hc) {
    const uint64_t n      = uint64_t(num_tokens) * hc * hidden;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t ts = i / hidden;  // t * hc + s
        const uint64_t t  = ts / hc;
        const uint64_t d  = i % hidden;
        float yv;
        if constexpr (kYBf16) yv = bf2f(static_cast<const uint16_t*>(y)[t * hidden + d]);
        else                  yv = static_cast<const float*>(y)[t * hidden + d];
        h[i] = f2bf_rne(bf2f(h[i]) + inj[ts] * yv);
    }
}

// Vectorized 8-element coalesced write across all hc=4 streams: loads y[t, d..d+7] and inj[t, 0..3] ONCE per
// thread and updates all 4 streams via 16 B uint4 loads/stores (bit-identical to k_hc_write, zero integer divides).
template <bool kYBf16>
__global__ __launch_bounds__(256) void k_hc_write_vec8(uint16_t* __restrict__ h, const void* __restrict__ y,
                                                       const float* __restrict__ inj, uint32_t num_tokens,
                                                       uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if (t >= num_tokens) return;
    const uint32_t d = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (d >= hidden) return;

    float yv[8];
    if constexpr (kYBf16) {
        const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(t) * hidden + d);
        yv[0] = bf_lo(yu.x); yv[1] = bf_hi(yu.x);
        yv[2] = bf_lo(yu.y); yv[3] = bf_hi(yu.y);
        yv[4] = bf_lo(yu.z); yv[5] = bf_hi(yu.z);
        yv[6] = bf_lo(yu.w); yv[7] = bf_hi(yu.w);
    } else {
        const float* yp = static_cast<const float*>(y) + uint64_t(t) * hidden + d;
        const float4 y0 = *reinterpret_cast<const float4*>(yp);
        const float4 y1 = *reinterpret_cast<const float4*>(yp + 4u);
        yv[0] = y0.x; yv[1] = y0.y; yv[2] = y0.z; yv[3] = y0.w;
        yv[4] = y1.x; yv[5] = y1.y; yv[6] = y1.z; yv[7] = y1.w;
    }
    const float4 inj4  = *reinterpret_cast<const float4*>(inj + uint64_t(t) * 4u);
    const float  w[4]  = {inj4.x, inj4.y, inj4.z, inj4.w};
    const uint64_t base = uint64_t(t) * 4u * hidden + d;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        uint4* const hp = reinterpret_cast<uint4*>(h + base + uint64_t(s) * hidden);
        const uint4  hv = *hp;
        const float  ws = w[s];
        const uint32_t p0 = bf_pack2(bf_lo(hv.x) + ws * yv[0], bf_hi(hv.x) + ws * yv[1]);
        const uint32_t p1 = bf_pack2(bf_lo(hv.y) + ws * yv[2], bf_hi(hv.y) + ws * yv[3]);
        const uint32_t p2 = bf_pack2(bf_lo(hv.z) + ws * yv[4], bf_hi(hv.z) + ws * yv[5]);
        const uint32_t p3 = bf_pack2(bf_lo(hv.w) + ws * yv[6], bf_hi(hv.w) + ws * yv[7]);
        *hp = make_uint4(p0, p1, p2, p3);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_mhc: ") + what); }

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

bool aligned8(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 7u) == 0u; }

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

uint32_t elementwise_blocks(uint64_t n) {
    const uint64_t b = (n + 255u) / 256u;
    // All users are grid-stride loops: padding blocks fall straight through.
    return detail::moe_grid_avoid_stall(1u, static_cast<uint32_t>(b < 8192u ? b : 8192u), 8u);
}

// Wave counts at the production shape (hc * H = 8192, rows = 256 + 4, H = 2048): T >= 2 down 130 row-pair blocks x 8 =
// 1040 waves per 16-token group, up_mix 128 x 8 = 1024 waves. T == 1 down is one row per block: 260 blocks x 8 = 2080
// waves sits inside the 2048 +- 64 window, so moe_grid_avoid_stall pads it to 265 blocks (2120 waves). Padding blocks
// exit block-uniformly before any barrier.
template <uint32_t NIT>
void launch_down_x(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                   uint32_t T, uint32_t K, uint32_t rows) {
    const auto* wd = static_cast<const uint16_t*>(w.w_down.dev_ptr);
    if (T == 1u) {
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, rows, kWaves);
        if (K == NIT * 2048u) {
            hipLaunchKernelGGL((k_hc_down_x_t1<NIT, true>), dim3(g1), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, K,
                               w.hc, w.lowrank, rows);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_t1<NIT, false>), dim3(g1), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, K,
                               w.hc, w.lowrank, rows);
        }
        return;
    }
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
    if (K == NIT * 2048u) {
        hipLaunchKernelGGL((k_hc_down_x<NIT, true>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, T, K,
                           w.hc, w.lowrank, rows);
    } else {
        hipLaunchKernelGGL((k_hc_down_x<NIT, false>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, T, K,
                           w.hc, w.lowrank, rows);
    }
}

template <uint32_t NS>
void launch_up_mix_x(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out,
                     uint32_t T) {
    const uint32_t tg  = (T + kXTokens - 1u) / kXTokens;
    const uint32_t per = kUpWaves * kXUpCols;  // hidden indices per block (8 -> 4 blocks/CU)
    const uint32_t gx  = detail::moe_grid_avoid_stall(tg, (w.hidden + per - 1u) / per, kUpWaves);
    if (T == 1u) {
        hipLaunchKernelGGL((k_hc_up_mix_x_t1<NS>), dim3(gx), dim3(kUpThreads), 0, st, hn, dws,
                           static_cast<const uint16_t*>(w.w_up.dev_ptr), x_out, w.hidden, w.lowrank);
        return;
    }
    hipLaunchKernelGGL((k_hc_up_mix_x<NS>), dim3(gx, tg), dim3(kUpThreads), 0, st, hn, dws,
                       static_cast<const uint16_t*>(w.w_up.dev_ptr), x_out, T, w.hidden, w.lowrank);
}

std::atomic<int> g_hc_t1_vec16_override{-1};
std::atomic<int> g_hc_x_mtile_override{-1};
std::atomic<int> g_hc_bm64_override{-1};
std::atomic<int> g_hc_i8_wmma_hilo_override{-1};

// MAGNETO_Q4_HC_T1_VEC16 (default 1): uint4 (16B) coalesced mHC T == 1 norm+down and up+mix kernels, plus matching
// T >= 2 vec16 reduction order for 0-bit-diff rows_exact (0 = legacy/multi).
bool hc_t1_vec16_enabled() noexcept {
    const int ov = g_hc_t1_vec16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_T1_VEC16");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_HC_X_MTILE (default 1): 4-token register-tiled vec16 mHC down/up_mix for T >= 2 (0-bit-diff vs T == 1).
bool hc_x_mtile_enabled() noexcept {
    const int ov = g_hc_x_mtile_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_X_MTILE");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

template <uint32_t NIT>
void launch_down_x_i8(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                      uint32_t T, uint32_t K, uint32_t rows) {
    const auto* wdi       = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto* wds       = static_cast<const float*>(w.w_down_s.dev_ptr);
    const bool  use_vec16 = (K == 8192u && (w.lowrank & 1u) == 0u && aligned16(w.w_down_i8) && hc_t1_vec16_enabled());
    if (use_vec16) {
        const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
        const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
        if (T >= 2u && hc_x_mtile_enabled()) {
            hipLaunchKernelGGL(k_hc_down_x_i8_vec16_mt, dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                               inj, T, w.hc, w.lowrank, rows);
        } else {
            hipLaunchKernelGGL(k_hc_down_x_i8_vec16, dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws, inj,
                               T, w.hc, w.lowrank, rows);
        }
        return;
    }
    if (T == 1u) {
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, rows, kWaves);
        if (K == NIT * 2048u) {
            hipLaunchKernelGGL((k_hc_down_x_i8_t1<NIT, true>), dim3(g1), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                               inj, K, w.hc, w.lowrank, rows);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_t1<NIT, false>), dim3(g1), dim3(kThreads), 0, st, hn, wdi, wds, wi,
                               dws, inj, K, w.hc, w.lowrank, rows);
        }
        return;
    }
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
    if (K == NIT * 2048u) {
        hipLaunchKernelGGL((k_hc_down_x_i8<NIT, true>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                           inj, T, K, w.hc, w.lowrank, rows);
    } else {
        hipLaunchKernelGGL((k_hc_down_x_i8<NIT, false>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                           inj, T, K, w.hc, w.lowrank, rows);
    }
}

template <uint32_t NS>
void launch_up_mix_x_i8(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out,
                        uint32_t T) {
    const auto* wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* wus = static_cast<const float*>(w.w_up_s.dev_ptr);
    const bool  can_vec16 = (w.lowrank <= 256u && (w.lowrank & 15u) == 0u && aligned16(w.w_up_i8) &&
                            hc_t1_vec16_enabled());
    if (T == 1u && can_vec16) {
        const uint32_t gx = detail::moe_grid_avoid_stall(1u, (w.hidden + 2u * kWaves - 1u) / (2u * kWaves), kWaves);
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_t1_vec16<NS>), dim3(gx), dim3(kThreads), 0, st, hn, dws, wui, wus, x_out,
                           w.hidden, w.lowrank);
        return;
    }
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    if constexpr (NS == 4u) {
        if (T >= 2u && can_vec16 && hc_x_mtile_enabled()) {
            const uint32_t gx = detail::moe_grid_avoid_stall(tg, (w.hidden + 2u * kWaves - 1u) / (2u * kWaves), kWaves);
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_mt_vec16<4u>), dim3(gx, tg), dim3(kThreads), 0, st, hn, dws, wui,
                               wus, x_out, T, w.hidden, w.lowrank);
            return;
        }
    }
    const uint32_t per = kUpWaves * kXUpCols;
    const uint32_t gx  = detail::moe_grid_avoid_stall(tg, (w.hidden + per - 1u) / per, kUpWaves);
    if (T == 1u) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_t1<NS>), dim3(gx), dim3(kUpThreads), 0, st, hn, dws, wui, wus, x_out,
                           w.hidden, w.lowrank);
        return;
    }
    hipLaunchKernelGGL((k_hc_up_mix_x_i8<NS>), dim3(gx, tg), dim3(kUpThreads), 0, st, hn, dws, wui, wus, x_out, T,
                       w.hidden, w.lowrank);
}

bool hc_fused_t1_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_FUSED_T1");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_HC_T1_MULTI (default 1): 4 rows per block in the fused T == 1 norm + down kernel (0 = one row per block).
// Read once (first call) and cached: the launch is HipGraph-invariant.
bool hc_t1_multi_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_T1_MULTI");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// Shared body of launch_hc_read (with_inj) and launch_hc_mixer.
Status hc_collapse(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                   const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = w.hidden;
    const uint32_t S = w.hc;
    const uint32_t R = w.lowrank;
    if (H == 0u || S == 0u || R == 0u || ((S * H) % 8u) != 0u || (R % 8u) != 0u) {
        return bad("hidden * hc and lowrank must be non-zero multiples of 8");
    }
    if (num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");  // reference-kernel fallback grid
    const uint64_t K = uint64_t(S) * H;
    if (!fits(h, uint64_t(num_tokens) * K * 2u)) return bad("h too small");
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u)) return bad("x_out too small");
    if (!fits(w.norm_w, uint64_t(S) * H * 2u)) return bad("norm_w too small (need [hc * H] BF16)");
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return bad("w_down too small / unaligned");
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return bad("w_up too small / unaligned");
    if (inj_out != nullptr) {
        if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return bad("w_inj too small / unaligned");
        if (!fits(*inj_out, uint64_t(num_tokens) * S * 4u)) return bad("inj_out too small");
    }
    if (!fits(workspace, hc_workspace_bytes(num_tokens, H, S, R)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    const DeviceView hn  = workspace.slice(0, hn_bytes);
    auto*            dws = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) + hn_bytes);

    const auto     st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t rows = R + (inj_out != nullptr ? S : 0u);
    float*         inj  = (inj_out != nullptr) ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const uint16_t* wi  = (inj_out != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    float*         hnw  = static_cast<float*>(hn.dev_ptr);
    const float*   hnp  = hnw;
    uint16_t*      xo   = static_cast<uint16_t*>(x_out.dev_ptr);

    const bool use_down_i8 = w.w_down_i8.dev_ptr != nullptr && w.w_down_s.dev_ptr != nullptr &&
                             fits(w.w_down_i8, uint64_t(R) * K) && fits(w.w_down_s, uint64_t(R) * 4u) &&
                             aligned8(w.w_down_i8);
    const bool use_up_i8   = w.w_up_i8.dev_ptr != nullptr && w.w_up_s.dev_ptr != nullptr &&
                             fits(w.w_up_i8, K * R) && fits(w.w_up_s, K * 4u) && aligned8(w.w_up_i8);

    const uint32_t Ku        = static_cast<uint32_t>(K);
    const bool     use_fused_t1 = (num_tokens == 1u && S == 4u && H == 2048u && use_down_i8 && Ku == 8192u &&
                                   aligned16(h) && aligned16(w.norm_w) && hc_fused_t1_enabled());
    Status s = Status::Ok();
    if (!use_fused_t1) {
        s = launch_zero_centered_rmsnorm(stream, h, Q4DType::BF16, w.norm_w, hn, Q4DType::F32,
                                         num_tokens * S, H, eps, /*weight_groups=*/S);
        if (!s.ok()) return s;
    }

    // ---- Class X (strict SIMT): multi-wave K-split down(+inj), register-resident / T=1 streaming W_up ----
    const uint32_t nit       = static_cast<uint32_t>((K + 2047u) / 2048u);
    const bool     down_fast = nit <= 8u;
    if (use_fused_t1 && aligned16(w.w_down_i8) && hc_t1_vec16_enabled()) {
        // 2 rows per block: 256 rows -> 128 blocks = 1024 waves (2 blocks/CU); 260 rows -> 130 blocks = 1040 waves.
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, (rows + 1u) / 2u, kWaves);
        hipLaunchKernelGGL(k_hc_norm_down_x_i8_t1_vec16, dim3(g1), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                           hnw, static_cast<const int8_t*>(w.w_down_i8.dev_ptr),
                           static_cast<const float*>(w.w_down_s.dev_ptr), wi, dws, inj, R, rows, eps);
    } else if (use_fused_t1 && hc_t1_multi_enabled()) {
        // 4 rows per block: 260 rows -> 65 blocks = 520 waves (clear of the 2048-wave window; padding is a no-op).
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, (rows + kT1Rows - 1u) / kT1Rows, kWaves);
        hipLaunchKernelGGL(k_hc_norm_down_x_i8_t1_multi, dim3(g1), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                           hnw, static_cast<const int8_t*>(w.w_down_i8.dev_ptr),
                           static_cast<const float*>(w.w_down_s.dev_ptr), wi, dws, inj, R, rows, eps);
    } else if (use_fused_t1) {
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, rows, kWaves);
        hipLaunchKernelGGL(k_hc_norm_down_x_i8_t1, dim3(g1), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                           hnw, static_cast<const int8_t*>(w.w_down_i8.dev_ptr),
                           static_cast<const float*>(w.w_down_s.dev_ptr), wi, dws, inj, R, rows, eps);
    } else if (nit <= 4u && use_down_i8) {
        if (nit <= 1u)      launch_down_x_i8<1>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else if (nit <= 2u) launch_down_x_i8<2>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else                launch_down_x_i8<4>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
    } else if (down_fast) {
        if (nit <= 1u)      launch_down_x<1>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else if (nit <= 2u) launch_down_x<2>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else if (nit <= 4u) launch_down_x<4>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else                launch_down_x<8>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
    } else {
        hipLaunchKernelGGL(k_hc_down, dim3((rows + kWaves - 1u) / kWaves, num_tokens), dim3(kThreads), 0, st, hnp,
                           static_cast<const uint16_t*>(w.w_down.dev_ptr), wi, dws, inj, H, S, R, rows);
    }
    const bool up_fast = R <= 256u && (S == 1u || S == 2u || S == 4u || S == 8u);
    s = hip_err(hipGetLastError(), "hc_collapse(down)");
    if (!s.ok()) return s;
    if (up_fast && use_up_i8) {
        switch (S) {
            case 1u: launch_up_mix_x_i8<1>(st, hnp, dws, w, xo, num_tokens); break;
            case 2u: launch_up_mix_x_i8<2>(st, hnp, dws, w, xo, num_tokens); break;
            case 4u: launch_up_mix_x_i8<4>(st, hnp, dws, w, xo, num_tokens); break;
            default: launch_up_mix_x_i8<8>(st, hnp, dws, w, xo, num_tokens); break;
        }
    } else if (up_fast) {
        switch (S) {
            case 1u: launch_up_mix_x<1>(st, hnp, dws, w, xo, num_tokens); break;
            case 2u: launch_up_mix_x<2>(st, hnp, dws, w, xo, num_tokens); break;
            case 4u: launch_up_mix_x<4>(st, hnp, dws, w, xo, num_tokens); break;
            default: launch_up_mix_x<8>(st, hnp, dws, w, xo, num_tokens); break;
        }
    } else {
        hipLaunchKernelGGL(k_hc_up_mix, dim3((H + kWaves - 1u) / kWaves, num_tokens), dim3(kThreads), 0, st, hnp,
                           static_cast<const float*>(dws), static_cast<const uint16_t*>(w.w_up.dev_ptr), xo, H, S, R);
    }
    return hip_err(hipGetLastError(), "hc_collapse(up_mix)");
}

// ---------------------------------------------------------------------------------------------------------
// Class F (prefill) building blocks. Everything here is SIMT elementwise glue around hipBLASLt GEMMs.
// ---------------------------------------------------------------------------------------------------------
// Deterministic block sum (same reduction order as qwen4_rmsnorm.hip: wave32 butterfly, waves in ascending order).
template <uint32_t kT>
__device__ __forceinline__ float block_sum_f(float v, float* red) {
    v = wave32_sum(v);
    if constexpr (kT == 32u) {
        return v;
    } else {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t wid  = threadIdx.x >> 5;
        if (lane == 0u) red[wid] = v;
        q4_lds_barrier();
        float s = red[0];
#pragma unroll
        for (uint32_t i = 1u; i < kT / 32u; ++i) s += red[i];
        q4_lds_barrier();
        return s;
    }
}

// hn = hc_norm(h) (zero-centered, per-stream weights; strided reduction across kT threads) in ONE pass, plus
// the hi / lo BF16 split of hn: hi = bf16(hn), lo = bf16(hn - float(hi)). One workgroup per (token, stream) group.
template <uint32_t kT>
__global__ __launch_bounds__(kT) void k_hc_norm_split(const uint16_t* __restrict__ h, const uint16_t* __restrict__ w,
                                                      float* __restrict__ hn, uint16_t* __restrict__ hn_hi,
                                                      uint16_t* __restrict__ hn_lo, uint32_t num_groups,
                                                      uint32_t hidden, uint32_t hc, float eps) {
    __shared__ float red[kT / 32u];
    const uint32_t g = blockIdx.x;
    if (g >= num_groups) return;
    const uint64_t base  = uint64_t(g) * hidden;
    const uint64_t wbase = uint64_t(g % hc) * hidden;
    float          ss    = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden; c += kT) {
        const float v = bf2f(h[base + c]);
        ss            = fmaf(v, v, ss);
    }
    ss            = block_sum_f<kT>(ss, red);
    const float r = 1.0f / sqrtf(ss / float(hidden) + eps);
    for (uint32_t c = threadIdx.x; c < hidden; c += kT) {
        const float    v  = bf2f(h[base + c]);
        const float    o  = (v * r) * (1.0f + bf2f(w[wbase + c]));
        const uint16_t oh = f2bf_rne(o);
        hn[base + c]      = o;
        hn_hi[base + c]   = oh;
        hn_lo[base + c]   = f2bf_rne(o - bf2f(oh));
    }
}

// inj[t, s] = 2 sigmoid((W_inj[s] . hn[t]) / hc) for hc == 4: F32 hn x exact BF16 weights, one workgroup per token,
// K split over 8 waves (thread tid owns chunks (j * 256 + tid) * 8), wave32 butterfly + wave-ascending LDS merge.
__global__ __launch_bounds__(kThreads) void k_hc_inj_f(const float* __restrict__ hn, const uint16_t* __restrict__ w_inj,
                                                       float* __restrict__ inj, uint32_t K, float inv_hc, uint32_t num_tokens) {
    __shared__ float red[kWaves * 4u];
    if (blockIdx.x >= num_tokens) return;  // block-uniform, before the barrier
    const uint32_t t    = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const float*   xr   = hn + uint64_t(t) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t c = threadIdx.x * 8u; c < K; c += kThreads * 8u) {
        const float4 x0 = *reinterpret_cast<const float4*>(xr + c);
        const float4 x1 = *reinterpret_cast<const float4*>(xr + c + 4u);
        a0 = dot8(*reinterpret_cast<const uint4*>(w_inj + c), x0, x1, a0);
        a1 = dot8(*reinterpret_cast<const uint4*>(w_inj + uint64_t(K) + c), x0, x1, a1);
        a2 = dot8(*reinterpret_cast<const uint4*>(w_inj + 2ull * K + c), x0, x1, a2);
        a3 = dot8(*reinterpret_cast<const uint4*>(w_inj + 3ull * K + c), x0, x1, a3);
    }
    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    a2 = wave32_sum(a2);
    a3 = wave32_sum(a3);
    if (lane == 0u) {
        red[wid * 4u + 0u] = a0;
        red[wid * 4u + 1u] = a1;
        red[wid * 4u + 2u] = a2;
        red[wid * 4u + 3u] = a3;
    }
    q4_lds_barrier();
    if (threadIdx.x < 4u) {
        float z = red[threadIdx.x];
#pragma unroll
        for (uint32_t i = 1u; i < kWaves; ++i) z += red[i * 4u + threadIdx.x];
        inj[uint64_t(t) * 4u + threadIdx.x] = 2.0f * sigmoid_f32(z * inv_hc);
    }
}

// d = silu(d_raw / hc) (F32), then the hi / lo BF16 split of d (the up GEMM's A operand).
__global__ __launch_bounds__(256) void k_hc_silu_split(const float* __restrict__ d_raw, uint16_t* __restrict__ d_hi,
                                                       uint16_t* __restrict__ d_lo, uint64_t n, float inv_hc) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float    d  = silu_f32_fast(d_raw[i] * inv_hc);
        const uint16_t dh = f2bf_rne(d);
        d_hi[i]           = dh;
        d_lo[i]           = f2bf_rne(d - bf2f(dh));
    }
}

// x[t, d] = bf16( (sum_s sigmoid(u_raw[t, s*H + d]) * hn[t, s*H + d]) / hc ), thread -> one (t, d).
__global__ __launch_bounds__(256) void k_hc_up_epilogue(const float* __restrict__ u_raw, const float* __restrict__ hn,
                                                        uint16_t* __restrict__ x_out, uint64_t n, uint32_t hidden,
                                                        uint32_t hc) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t t    = i / hidden;
        const uint64_t d    = i % hidden;
        const uint64_t base = t * hc * hidden + d;
        float          acc  = 0.0f;
        for (uint32_t s = 0u; s < hc; ++s) {
            const uint64_t j = base + uint64_t(s) * hidden;
            acc              = fmaf(sigmoid_f32(u_raw[j]), hn[j], acc);
        }
        x_out[i] = f2bf_rne(acc / float(hc));
    }
}

// Fused Class F norm + split + optional w_inj dot for hc == 4, H == 2048, 16B-aligned h & norm_w.
// Block 256 (8 waves) owns one token: 4 streams x 2 waves (64 threads/stream, 4 uint4 chunks = 32 BF16/thread).
template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_split_inj(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_inj,
    float* __restrict__ hn, uint16_t* __restrict__ hn_hi, uint16_t* __restrict__ hn_lo, float* __restrict__ inj,
    uint32_t num_tokens, float eps) {
    __shared__ float s_ss[4u][2u];
    __shared__ float s_red[kWaves * 4u];
    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;  // block-uniform before any barrier
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kS = 4u;
    constexpr uint32_t kK = kS * kH;  // 8192

    const uint32_t tid  = threadIdx.x;
    const uint32_t s    = tid >> 6;         // stream 0..3
    const uint32_t lt   = tid & 63u;        // local thread in stream 0..63
    const uint32_t lw   = (tid >> 5) & 1u;  // wave within stream 0..1
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    const uint64_t stream_off = (uint64_t(t) * kS + s) * kH;
    const uint64_t norm_off   = uint64_t(s) * kH;

    uint4 hv[4];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c = (j * 64u + lt) * 8u;
        const uint4    v = *reinterpret_cast<const uint4*>(h + stream_off + c);
        hv[j]            = v;
        float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
        float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
        ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
        ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_ss[s][lw] = ss;
    q4_lds_barrier();
    const float r = 1.0f / sqrtf((s_ss[s][0] + s_ss[s][1]) * (1.0f / float(kH)) + eps);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c  = (j * 64u + lt) * 8u;
        const uint4    v  = hv[j];
        const uint4    nw = *reinterpret_cast<const uint4*>(norm_w + norm_off + c);
        const float    o0 = (bf_lo(v.x) * r) * (1.0f + bf_lo(nw.x));
        const float    o1 = (bf_hi(v.x) * r) * (1.0f + bf_hi(nw.x));
        const float    o2 = (bf_lo(v.y) * r) * (1.0f + bf_lo(nw.y));
        const float    o3 = (bf_hi(v.y) * r) * (1.0f + bf_hi(nw.y));
        const float    o4 = (bf_lo(v.z) * r) * (1.0f + bf_lo(nw.z));
        const float    o5 = (bf_hi(v.z) * r) * (1.0f + bf_hi(nw.z));
        const float    o6 = (bf_lo(v.w) * r) * (1.0f + bf_lo(nw.w));
        const float    o7 = (bf_hi(v.w) * r) * (1.0f + bf_hi(nw.w));

        const uint64_t goff = stream_off + c;
        *reinterpret_cast<float4*>(hn + goff + 0u) = make_float4(o0, o1, o2, o3);
        *reinterpret_cast<float4*>(hn + goff + 4u) = make_float4(o4, o5, o6, o7);

        const uint32_t h0 = bf_pack2(o0, o1), h1 = bf_pack2(o2, o3), h2 = bf_pack2(o4, o5), h3 = bf_pack2(o6, o7);
        *reinterpret_cast<uint4*>(hn_hi + goff) = make_uint4(h0, h1, h2, h3);

        const uint32_t l0 = bf_pack2(o0 - bf_lo(h0), o1 - bf_hi(h0));
        const uint32_t l1 = bf_pack2(o2 - bf_lo(h1), o3 - bf_hi(h1));
        const uint32_t l2 = bf_pack2(o4 - bf_lo(h2), o5 - bf_hi(h2));
        const uint32_t l3 = bf_pack2(o6 - bf_lo(h3), o7 - bf_hi(h3));
        *reinterpret_cast<uint4*>(hn_lo + goff) = make_uint4(l0, l1, l2, l3);

        if constexpr (kWithInj) {
            const float4   x0   = make_float4(o0, o1, o2, o3);
            const float4   x1   = make_float4(o4, o5, o6, o7);
            const uint64_t col8 = norm_off + c;
            a0 = dot8(*reinterpret_cast<const uint4*>(w_inj + col8), x0, x1, a0);
            a1 = dot8(*reinterpret_cast<const uint4*>(w_inj + uint64_t(kK) + col8), x0, x1, a1);
            a2 = dot8(*reinterpret_cast<const uint4*>(w_inj + 2ull * kK + col8), x0, x1, a2);
            a3 = dot8(*reinterpret_cast<const uint4*>(w_inj + 3ull * kK + col8), x0, x1, a3);
        }
    }
    if constexpr (kWithInj) {
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        a2 = wave32_sum(a2);
        a3 = wave32_sum(a3);
        if (lane == 0u) {
            s_red[wid * 4u + 0u] = a0;
            s_red[wid * 4u + 1u] = a1;
            s_red[wid * 4u + 2u] = a2;
            s_red[wid * 4u + 3u] = a3;
        }
        q4_lds_barrier();
        if (tid < 4u) {
            float z = s_red[tid];
#pragma unroll
            for (uint32_t i = 1u; i < kWaves; ++i) z += s_red[i * 4u + tid];
            inj[uint64_t(t) * 4u + tid] = 2.0f * sigmoid_f32(z * 0.25f);
        }
    }
}

// Vectorized Class F epilogue for hc == 4, H % 4 == 0, 16B-aligned u_raw & hn, 8B-aligned x_out.
__global__ __launch_bounds__(256) void k_hc_up_epilogue_vec4(const float* __restrict__ u_raw,
                                                             const float* __restrict__ hn,
                                                             uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                             uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = (blockIdx.x * 256u + threadIdx.x) * 4u;
    if (t >= num_tokens || d >= hidden) return;
    const uint64_t base = uint64_t(t) * 4u * hidden + d;
    float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint64_t j  = base + uint64_t(s) * hidden;
        const float4   uv = *reinterpret_cast<const float4*>(u_raw + j);
        const float4   hv = *reinterpret_cast<const float4*>(hn + j);
        a0 = fmaf(sigmoid_f32_fast(uv.x), hv.x, a0);
        a1 = fmaf(sigmoid_f32_fast(uv.y), hv.y, a1);
        a2 = fmaf(sigmoid_f32_fast(uv.z), hv.z, a2);
        a3 = fmaf(sigmoid_f32_fast(uv.w), hv.w, a3);
    }
    const uint32_t p0 = bf_pack2(a0 * 0.25f, a1 * 0.25f);
    const uint32_t p1 = bf_pack2(a2 * 0.25f, a3 * 0.25f);
    *reinterpret_cast<uint2*>(x_out + uint64_t(t) * hidden + d) = make_uint2(p0, p1);
}

// 8-wide Class F epilogue for hc == 4, H % 8 == 0, 16B-aligned u_raw, hn & x_out: thread -> 8 columns (16 x 16 B
// loads in flight, one 16 B store). Per element the exact arithmetic of k_hc_up_epilogue_vec4.
__global__ __launch_bounds__(256) void k_hc_up_epilogue_vec8(const float* __restrict__ u_raw,
                                                             const float* __restrict__ hn,
                                                             uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                             uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (t >= num_tokens || d >= hidden) return;  // stall-avoidance padding rows / tail threads; no barriers
    const uint64_t base = uint64_t(t) * 4u * hidden + d;
    float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint64_t j   = base + uint64_t(s) * hidden;
        const float4   uv0 = *reinterpret_cast<const float4*>(u_raw + j);
        const float4   uv1 = *reinterpret_cast<const float4*>(u_raw + j + 4u);
        const float4   hv0 = *reinterpret_cast<const float4*>(hn + j);
        const float4   hv1 = *reinterpret_cast<const float4*>(hn + j + 4u);
        a0 = fmaf(sigmoid_f32_fast(uv0.x), hv0.x, a0);
        a1 = fmaf(sigmoid_f32_fast(uv0.y), hv0.y, a1);
        a2 = fmaf(sigmoid_f32_fast(uv0.z), hv0.z, a2);
        a3 = fmaf(sigmoid_f32_fast(uv0.w), hv0.w, a3);
        a4 = fmaf(sigmoid_f32_fast(uv1.x), hv1.x, a4);
        a5 = fmaf(sigmoid_f32_fast(uv1.y), hv1.y, a5);
        a6 = fmaf(sigmoid_f32_fast(uv1.z), hv1.z, a6);
        a7 = fmaf(sigmoid_f32_fast(uv1.w), hv1.w, a7);
    }
    const uint32_t p0 = bf_pack2(a0 * 0.25f, a1 * 0.25f);
    const uint32_t p1 = bf_pack2(a2 * 0.25f, a3 * 0.25f);
    const uint32_t p2 = bf_pack2(a4 * 0.25f, a5 * 0.25f);
    const uint32_t p3 = bf_pack2(a6 * 0.25f, a7 * 0.25f);
    *reinterpret_cast<uint4*>(x_out + uint64_t(t) * hidden + d) = make_uint4(p0, p1, p2, p3);
}

// ---------------------------------------------------------------------------------------------------------
// Fused Class F (hc == 4, H == 2048, lowrank % 16 == 0 && lowrank <= 256): two BF16 WMMA kernels, no hipBLASLt.
// gfx1201 wave32 v_wmma_f32_16x16x16_bf16, acc = wmma(wf, xf, acc): lane (l_idx = lane & 15, h_hlf = lane >> 4)
// feeds row l_idx (K elements c_loc * 8 .. +7) of both operands and receives acc[j] = C[xf row l_idx][wf row
// h_hlf * 8 + j] (same map as dense_gemv.hip dense_wmma_store_row8 / qwen4_moe_fp8_wmma.hip store_mid8). wf = weight
// rows, xf = token rows, so every lane owns ONE token and 8 contiguous outputs: 16 B h / norm_w / x_out accesses and
// 2 x float4 d stores.
// ---------------------------------------------------------------------------------------------------------
typedef float  v8f32  __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kFBM = 16u;          // tokens per tile (one WMMA M/N edge)
constexpr uint32_t kFH  = 2048u;        // hidden (fused path only)
constexpr uint32_t kFK  = 4u * kFH;     // hc * H = 8192
constexpr uint32_t kFBK = 128u;         // down-kernel K chunk: 16 tokens x 128 = one uint4 per thread
constexpr uint32_t kFBC = kWaves * 16u; // up-kernel hidden columns per block (wave -> 16 columns)

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 u) { return __builtin_bit_cast(v8bf16, u); }

// Bit-exact int8x8 -> 8 BF16 vector: every int8 in [-128, 127] has <= 7 significant bits, so its FP32 top 16 bits
// equal its BF16 representation with zero rounding error.
__device__ __forceinline__ v8bf16 i8x8_to_v8bf16(uint2 wv) {
    const int32_t w0 = static_cast<int32_t>(wv.x);
    const int32_t w1 = static_cast<int32_t>(wv.y);
    auto pair = [](int32_t a, int32_t b) -> uint32_t {
        const uint32_t ha = __float_as_uint(static_cast<float>(a)) >> 16;
        const uint32_t hb = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
        return ha | hb;
    };
    return __builtin_bit_cast(v8bf16, make_uint4(
        pair(static_cast<int8_t>(w0),       static_cast<int8_t>(w0 >> 8)),
        pair(static_cast<int8_t>(w0 >> 16), static_cast<int8_t>(w0 >> 24)),
        pair(static_cast<int8_t>(w1),       static_cast<int8_t>(w1 >> 8)),
        pair(static_cast<int8_t>(w1 >> 16), static_cast<int8_t>(w1 >> 24))));
}

__device__ __forceinline__ v8f32 wmma_bf16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Wave-private LDS hand-off (s_w[wid] is written and read by its own wave only; DS ops of one wave execute in order):
// a wavefront-scope compiler fence on BOTH sides of every write phase (WAR vs the previous reads, RAW for the next).
__device__ __forceinline__ void q4_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#endif
}

// acc += W_down[16 rows, 64 K] (wave-private sw, [r][c ^ (r & 7)]) x hn_{hi, lo}[16 tokens, same 64 K] for the kh-th
// 64-wide half of the 128-wide chunk ([tm][c ^ tm]): 4 K-steps x (hi, lo).
__device__ __forceinline__ v8f32 down_wmma_k64(const uint4 (&sw)[16][8], const uint4 (&shi)[kFBM][kFBK / 8u],
                                               const uint4 (&slo)[kFBM][kFBK / 8u], uint32_t kh, uint32_t l_idx,
                                               uint32_t h_hlf, v8f32 acc) {
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const uint32_t c_loc = ks * 2u + h_hlf;
        const uint32_t xc    = (kh * 8u + c_loc) ^ l_idx;
        const v8bf16   wf    = u4_to_v8bf16(sw[l_idx][c_loc ^ (l_idx & 7u)]);
        acc = wmma_bf16(wf, u4_to_v8bf16(shi[l_idx][xc]), acc);
        acc = wmma_bf16(wf, u4_to_v8bf16(slo[l_idx][xc]), acc);
    }
    return acc;
}

// One wave's 16 x 64 W_down group (rows q * 4 + sub_r, q = 0..3, of the tile; p = &W_down[tile row sub_r, column
// k0 + kh * 64 + sub_c * 8]): 4 named uint4 (no private array), 128 B coalesced per 8 lanes.
__device__ __forceinline__ void load_w4(const uint16_t* __restrict__ p, uint4& a, uint4& b, uint4& c, uint4& d) {
    a = *reinterpret_cast<const uint4*>(p);
    b = *reinterpret_cast<const uint4*>(p + 4ull * kFK);
    c = *reinterpret_cast<const uint4*>(p + 8ull * kFK);
    d = *reinterpret_cast<const uint4*>(p + 12ull * kFK);
}

// Stage a load_w4 group into the wave-private sw ([r][c ^ (r & 7)]), fenced on both sides (WAR / RAW).
__device__ __forceinline__ void stage_w4(uint4 (&sw)[16][8], uint32_t sub_r, uint32_t sub_c, uint4 a, uint4 b,
                                         uint4 c, uint4 d) {
    q4_wave_lds_fence();
    sw[sub_r][sub_c ^ (sub_r & 7u)]               = a;
    sw[sub_r + 4u][sub_c ^ ((sub_r + 4u) & 7u)]   = b;
    sw[sub_r + 8u][sub_c ^ ((sub_r + 8u) & 7u)]   = c;
    sw[sub_r + 12u][sub_c ^ ((sub_r + 12u) & 7u)] = d;
    q4_wave_lds_fence();
}

// d[t, r_base + 8 h_hlf + j] = silu(acc[j] / 4) for the lane's token row (dst = &d[t, r_base + 8 h_hlf], 16 B aligned).
__device__ __forceinline__ void store_silu8(float* __restrict__ dst, v8f32 a) {
    *reinterpret_cast<float4*>(dst) = make_float4(silu_f32_fast(a[0] * 0.25f), silu_f32_fast(a[1] * 0.25f),
                                                  silu_f32_fast(a[2] * 0.25f), silu_f32_fast(a[3] * 0.25f));
    *reinterpret_cast<float4*>(dst + 4) = make_float4(silu_f32_fast(a[4] * 0.25f), silu_f32_fast(a[5] * 0.25f),
                                                      silu_f32_fast(a[6] * 0.25f), silu_f32_fast(a[7] * 0.25f));
}

// Kernel 1: norm + hi/lo split + W_down WMMA (+ exact F32 W_inj dot). grid (ceil(T / 16))', block 256 -> 16 tokens.
//   pass 1: wave -> 8 (token, stream) rows, 32 lanes x 16 B per load (512 B coalesced), wave32 sum -> r_inv
//           (s_rinv in LDS + r_inv[T, 4] F32 for kernel 2).
//   pass 2: K = 8192 in 128-wide chunks (the stream s = k0 / 2048 is chunk-uniform). Thread (tm = tid / 16, c8 = tid %
//           16) loads ONE uint4 of h and of norm_w, forms hn = (h r) (1 + w) in F32, writes hn_hi / hn_lo (zeros for
//           tail tokens) to LDS and (kWithInj) accumulates the 4 W_inj dots from the exact F32 hn. Wave w owns the
//           W_down row tiles 16 w and 16 (w + 8) (active when < lowrank: all 16 tiles of lowrank = 256 in ONE pass
//           over h), staged through wave-private LDS with 128 B coalesced row segments.
//   epilogue: d[t, r] = silu(z / 4) (F32 [T, lowrank]); inj = 2 sigmoid(z_inj / 4) via a 16-lane butterfly.
// LDS 24,832 B (2 blocks / CU). Deterministic: fixed chunk order, fixed WMMA sequence, fixed butterfly.
template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kFBM][4];          //    256 B
    __shared__ uint4 s_hi[kFBM][kFBK / 8u];    //  4,096 B  hn_hi chunk, [tm][c ^ tm]
    __shared__ uint4 s_lo[kFBM][kFBK / 8u];    //  4,096 B  hn_lo chunk, [tm][c ^ tm]
    __shared__ uint4 s_w[kWaves][16][8];       // 16,384 B  wave-private W_down 16 x 64 tiles, [r][c ^ (r & 7)]
    const uint32_t t0 = blockIdx.x * kFBM;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kFBM ? (num_tokens - t0) : kFBM;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] = 1 / sqrt(mean_c h[t, s, c]^2 + eps) ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 8u; ++q) {
        const uint32_t g  = wid * 8u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {  // wave-uniform
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;  // 0 for tail tokens
    }
    q4_lds_barrier();

    // ---- pass 2: streamed K chunks -> hn hi/lo (LDS) -> W_down WMMA ----
    const uint32_t  tm     = tid >> 4;  // staging token row (16 threads per row: tm = 2 wid + h_hlf)
    const uint32_t  c8     = tid & 15u; // staging uint4 column within the 128-wide chunk
    const bool      row_ok = tm < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 3;  // W_down staging: 4 rows x 128 B per load
    const uint32_t  sub_c  = lane & 7u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;  // wave-uniform
    const bool      has1   = r_t1 < lowrank;  // wave-uniform
    const uint16_t* hrow   = hb + uint64_t(row_ok ? tm : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0   = z8;
    v8f32           acc1   = z8;
    [[maybe_unused]] float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += kFBK) {
        // Activation-side loads first (hn needs only these), then the first W_down group (tile 0, kh 0), whose
        // latency hides behind the hn split + block barrier. No private arrays anywhere (PRIV = 0).
        const uint4 hv = row_ok ? *reinterpret_cast<const uint4*>(hrow + k0) : z4;
        const uint4 nw = *reinterpret_cast<const uint4*>(nwp + k0);
        [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
        if constexpr (kWithInj) {
            const uint16_t* wip = w_inj + k0 + c8 * 8u;
            wi0 = *reinterpret_cast<const uint4*>(wip);
            wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
            wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
            wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
        }
        uint4 wq0 = z4, wq1 = z4, wq2 = z4, wq3 = z4;  // current W_down group
        uint4 wn0 = z4, wn1 = z4, wn2 = z4, wn3 = z4;  // next W_down group (in flight during the current WMMAs)
        if (has0) load_w4(wd0 + k0, wq0, wq1, wq2, wq3);  // wave-uniform

        const float r  = s_rinv[tm][k0 / kFH];
        const float o0 = (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x));
        const float o1 = (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x));
        const float o2 = (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y));
        const float o3 = (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y));
        const float o4 = (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z));
        const float o5 = (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z));
        const float o6 = (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w));
        const float o7 = (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w));
        uint4 hi = z4;
        uint4 lo = z4;
        if (row_ok) {
            hi = make_uint4(bf_pack2(o0, o1), bf_pack2(o2, o3), bf_pack2(o4, o5), bf_pack2(o6, o7));
            lo = make_uint4(bf_pack2(o0 - bf_lo(hi.x), o1 - bf_hi(hi.x)), bf_pack2(o2 - bf_lo(hi.y), o3 - bf_hi(hi.y)),
                            bf_pack2(o4 - bf_lo(hi.z), o5 - bf_hi(hi.z)), bf_pack2(o6 - bf_lo(hi.w), o7 - bf_hi(hi.w)));
        }
        s_hi[tm][c8 ^ tm] = hi;  // tail tokens stage zeros: WMMA never sees stale LDS
        s_lo[tm][c8 ^ tm] = lo;
        if constexpr (kWithInj) {
            const float4 x0 = make_float4(o0, o1, o2, o3);
            const float4 x1 = make_float4(o4, o5, o6, o7);
            ia0 = dot8(wi0, x0, x1, ia0);
            ia1 = dot8(wi1, x0, x1, ia1);
            ia2 = dot8(wi2, x0, x1, ia2);
            ia3 = dot8(wi3, x0, x1, ia3);
        }
        q4_lds_barrier();  // hn hi / lo chunk visible

        // Groups (tile, kh) = (0, 0) -> (0, 1) -> (1, 0) -> (1, 1); each one's successor is loaded before its WMMAs.
        // has1 implies has0 (r_t1 > r_t0). Per accumulator the K order is kh 0 then kh 1, as before.
        if (has0) {  // wave-uniform
            load_w4(wd0 + k0 + 64u, wn0, wn1, wn2, wn3);
            stage_w4(s_w[wid], sub_r, sub_c, wq0, wq1, wq2, wq3);
            acc0 = down_wmma_k64(s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, acc0);
            if (has1) load_w4(wd1 + k0, wq0, wq1, wq2, wq3);  // wave-uniform
            stage_w4(s_w[wid], sub_r, sub_c, wn0, wn1, wn2, wn3);
            acc0 = down_wmma_k64(s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, acc0);
            if (has1) {  // wave-uniform
                load_w4(wd1 + k0 + 64u, wn0, wn1, wn2, wn3);
                stage_w4(s_w[wid], sub_r, sub_c, wq0, wq1, wq2, wq3);
                acc1 = down_wmma_k64(s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, acc1);
                stage_w4(s_w[wid], sub_r, sub_c, wn0, wn1, wn2, wn3);
                acc1 = down_wmma_k64(s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, acc1);
            }
        }
        q4_lds_barrier();  // every wave is done with s_hi / s_lo (and s_w) before the next chunk overwrites them
    }

    if constexpr (kWithInj) {
        // Lanes c8 = 0..15 of a half-wave own token tm: xor 1, 2, 4, 8 never crosses the half (all 32 lanes shuffle).
        ia0 = group16_sum(ia0);
        ia1 = group16_sum(ia1);
        ia2 = group16_sum(ia2);
        ia3 = group16_sum(ia3);
        if (c8 == 0u && row_ok) {
            float* ip = inj + uint64_t(t0 + tm) * 4u;
            ip[0] = 2.0f * sigmoid_f32(ia0 * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(ia1 * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(ia2 * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(ia3 * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0);
        if (has1) store_silu8(drow + r_t1, acc1);
    }
}

// ---------------------------------------------------------------------------------------------------------
// BM = 32 variants (MAGNETO_Q4_MHC_BM32, default ON, T >= 32; MAGNETO_Q4_MHC_BM64=0 is honored as a disable alias).
// One block owns 32 tokens (2 WMMA M tiles), so every W tile (W_down 16 x K, W_up 16 x r) fetched from global memory
// and staged through wave-private LDS feeds 2 token tiles (2x fewer W loads / stages than kFBM = 16) while the
// per-wave accumulators stay at 4 (down) / 6 (up) v8f32 and one token per staging thread keeps every live range
// short (zero spills). Per-accumulator WMMA sequence, hn / d hi-lo split, r_inv, silu, sigmoid and every fold are
// the kFBM = 16 kernels' arithmetic verbatim => d, x_out, r_inv AND inj are bitwise equal to the kFBM = 16 kernels
// (MAGNETO_Q4_MHC_BM32=0 vs 1 needs no tolerance).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kBM32 = 32u;  // tokens per block (2 WMMA M tiles)
constexpr uint32_t kBKC  = 64u;  // K (down) / r (up) chunk staged per barrier pair

// Wave-private 16 x 32 W tile ([r][c ^ ((r >> 2) & 3)], 4 uint4 per row = one 64 B row segment per 4 lanes), staged from
// two uint4 per lane (rows sub_r and sub_r + 8), fenced on both sides (WAR / RAW). Conflict-free for the 16-row
// fragment read below: (r & 3, c ^ (r >> 2)) covers all 16 four-bank slots.
__device__ __forceinline__ void stage_w2(uint4 (&sw)[16][4], uint32_t sub_r, uint32_t sub_c, uint4 a, uint4 b) {
    q4_wave_lds_fence();
    sw[sub_r][sub_c ^ ((sub_r >> 2) & 3u)]             = a;
    sw[sub_r + 8u][sub_c ^ (((sub_r + 8u) >> 2) & 3u)] = b;
    q4_wave_lds_fence();
}

// A-operand fragment (row l_idx, K elements 8 * col .. + 7 of the staged 32-wide tile).
__device__ __forceinline__ v8bf16 read_w2(const uint4 (&sw)[16][4], uint32_t l_idx, uint32_t col) {
    return u4_to_v8bf16(sw[l_idx][col ^ ((l_idx >> 2) & 3u)]);
}

// hn = (h r) (1 + w) in F32 (k_hc_norm_down_wmma_f arithmetic, verbatim) -> BF16 (hi, lo) split (zeros for tail
// tokens: WMMA never sees stale LDS) + the exact F32 hn (x0, x1) for the W_inj dots.
__device__ __forceinline__ void hn_split8(uint4 hv, uint4 nw, float r, bool ok, uint4& hi, uint4& lo, float4& x0,
                                          float4& x1) {
    const float o0 = (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x));
    const float o1 = (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x));
    const float o2 = (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y));
    const float o3 = (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y));
    const float o4 = (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z));
    const float o5 = (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z));
    const float o6 = (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w));
    const float o7 = (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w));
    x0 = make_float4(o0, o1, o2, o3);
    x1 = make_float4(o4, o5, o6, o7);
    hi = make_uint4(0u, 0u, 0u, 0u);
    lo = hi;
    if (ok) {
        hi = make_uint4(bf_pack2(o0, o1), bf_pack2(o2, o3), bf_pack2(o4, o5), bf_pack2(o6, o7));
        lo = make_uint4(bf_pack2(o0 - bf_lo(hi.x), o1 - bf_hi(hi.x)), bf_pack2(o2 - bf_lo(hi.y), o3 - bf_hi(hi.y)),
                        bf_pack2(o4 - bf_lo(hi.z), o5 - bf_hi(hi.z)), bf_pack2(o6 - bf_lo(hi.w), o7 - bf_hi(hi.w)));
    }
}

// One W tile's 32-wide K half (hf = 0 / 1 of the 64-wide chunk) against both token tiles (M tiles 0 / 1): 2 K-steps x
// (hi, lo). Only ONE W fragment and one (hi, lo) activation fragment pair are live at a time (the W tile stays in
// wave-private LDS, fragments are read per K-step); every accumulator sees K ascending with (hi, lo) per 16-wide step,
// exactly the kFBM = 16 sequence. M tile 1 is skipped on a wave-uniform condition when the block's tokens end inside
// M tile 0 (tail tokens are zero / never stored); M tile 0 always holds token 0 (m_valid >= 1).
__device__ __forceinline__ void down32_tile(v8f32& a0, v8f32& a1, const uint4 (&sw)[16][4],
                                            const uint4 (&shi)[kBM32][8], const uint4 (&slo)[kBM32][8],
                                            uint32_t hf, uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        const v8bf16   wf = read_w2(sw, l_idx, kk * 2u + h_hlf);
        const uint32_t c  = (hf * 4u + kk * 2u + h_hlf) ^ (l_idx & 7u);
        {
            const v8bf16 xh = u4_to_v8bf16(shi[l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[l_idx][c]);
            a0              = wmma_bf16(wf, xh, a0);
            a0              = wmma_bf16(wf, xl, a0);
        }
        if (16u < m_valid) {  // wave-uniform
            const v8bf16 xh = u4_to_v8bf16(shi[16u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[16u + l_idx][c]);
            a1              = wmma_bf16(wf, xh, a1);
            a1              = wmma_bf16(wf, xl, a1);
        }
    }
}

// Kernel 1 (BM = 32): grid (ceil(T / 32))', block 256 -> 32 tokens. LDS 16,896 B (3 blocks / CU).
//   pass 1: wave -> 16 (token, stream) rows, same per-row arithmetic as the kFBM = 16 kernel => r_inv bitwise equal.
//   pass 2: K = 8192 in 64-wide chunks (two per 128-wide kFBM = 16 chunk; the k0 loop is 128 wide with an unrolled
//           parity pass p so the W_inj accumulators of "even" / "odd" 64-halves are compile-time registers).
//           Thread (tm = tid >> 3, c8 = tid & 7) stages ONE token (one uint4 of h and of norm_w). Wave w owns the
//           W_down row tiles 16 w and 16 (w + 8): per (W tile, 32-wide K half) the group is loaded one step ahead,
//           staged through wave-private LDS and consumed one K-step fragment at a time by both token tiles.
//   inj:    lane c8 of the kFBM = 16 kernel's 16-lane group covers K offsets 8 c8 (c8 < 8: first 64 of the 128 chunk,
//           c8 >= 8: second 64). The even / odd 64-chains below are exactly those two half-groups' chains, merged by
//           group8_sum(even) + group8_sum(odd) == group16_sum (the xor-8 step is a commutative add) => bit-equal inj.
// VGPR (peak, activation phase): 4 x v8f32 acc (32) + W group in flight (8) + W_inj (16) + hv / nw (8) + inj accumulators
// (8) + hn F32 / hi / lo (16) + addressing ~ 100; WMMA phase ~ 32 + 8 + 8 + 8 + addressing ~ 70. Scalar named
// accumulators only (no register arrays) so nothing can be promoted to scratch.
template <bool kWithInj>
__global__ __launch_bounds__(kThreads, 2) void k_hc_norm_down_wmma_f_bm32(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kBM32][4];      //    512 B
    __shared__ uint4 s_hi[kBM32][8];        //  4,096 B  hn_hi chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_lo[kBM32][8];        //  4,096 B  hn_lo chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B  wave-private W_down 16 x 32 tiles
    static_assert(sizeof(s_rinv) + sizeof(s_hi) + sizeof(s_lo) + sizeof(s_w) == 16896u, "bm32 down LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.x * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] = 1 / sqrt(mean_c h[t, s, c]^2 + eps) (kFBM = 16 arithmetic, verbatim) ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 16u; ++q) {
        const uint32_t g  = wid * 16u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {  // wave-uniform
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;  // 0 for tail tokens
    }
    q4_lds_barrier();

    // ---- pass 2: streamed 64-wide K chunks -> hn hi/lo (LDS) -> W_down WMMA for 2 token tiles ----
    const uint32_t  tmA    = tid >> 3;  // staging token row (8 threads per row)
    const uint32_t  c8     = tid & 7u;  // staging uint4 column within the 64-wide chunk
    const bool      okA    = tmA < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;  // W staging: 8 rows x 64 B per load (rows sub_r, sub_r + 8)
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;  // wave-uniform
    const bool      has1   = r_t1 < lowrank;  // wave-uniform; implies has0
    const uint16_t* hrowA  = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8;  // W tile 0, token tile 0 / 1
    v8f32           acc0_1 = z8;
    v8f32           acc1_0 = z8;  // W tile 1, token tile 0 / 1
    v8f32           acc1_1 = z8;
    [[maybe_unused]] float4 iaE = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO = iaE;

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {  // p: even / odd 64-wide half of the 128-wide step (compile-time)
            const uint32_t kb = k0 + p * kBKC;
            // Activation-side loads first, then the first W group (tile 0, K half 0): its latency hides behind the hn
            // split and the block barrier. No private arrays anywhere (PRIV = 0).
            const uint4 hvA = okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4;
            const uint4 nw  = *reinterpret_cast<const uint4*>(nwp + kb);
            [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
            if constexpr (kWithInj) {
                const uint16_t* wip = w_inj + kb + c8 * 8u;
                wi0 = *reinterpret_cast<const uint4*>(wip);
                wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
            }
            uint4 wa0 = z4, wa1 = z4;  // W group in flight (tile 0, K half 0)
            if (has0) {                // wave-uniform
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 8ull * kFK);
            }

            uint4  hiA, loA;
            float4 xA0, xA1;
            hn_split8(hvA, nw, s_rinv[tmA][kb >> 11], okA, hiA, loA, xA0, xA1);  // stream kb / kFH: chunk-uniform
            s_hi[tmA][c8 ^ (tmA & 7u)] = hiA;  // tail tokens stage zeros
            s_lo[tmA][c8 ^ (tmA & 7u)] = loA;
            if constexpr (kWithInj) {
                if (p == 0u) {
                    iaE.x = dot8(wi0, xA0, xA1, iaE.x);
                    iaE.y = dot8(wi1, xA0, xA1, iaE.y);
                    iaE.z = dot8(wi2, xA0, xA1, iaE.z);
                    iaE.w = dot8(wi3, xA0, xA1, iaE.w);
                } else {
                    iaO.x = dot8(wi0, xA0, xA1, iaO.x);
                    iaO.y = dot8(wi1, xA0, xA1, iaO.y);
                    iaO.z = dot8(wi2, xA0, xA1, iaO.z);
                    iaO.w = dot8(wi3, xA0, xA1, iaO.w);
                }
            }
            q4_lds_barrier();  // hn hi / lo chunk visible (block-uniform, outside every wave-conditional)

            // W groups (tile, K half): (0,0) -> (1,0) -> (0,1) -> (1,1); each successor is loaded before the current
            // group's WMMAs (has1 implies has0). Per accumulator the K order is half 0 then half 1, as in kFBM = 16.
            if (has0) {  // wave-uniform
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {  // wave-uniform
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 8ull * kFK);
                }
                down32_tile(acc0_0, acc0_1, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                if (has1) stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u + 8ull * kFK);
                if (has1) down32_tile(acc1_0, acc1_1, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {  // wave-uniform
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u + 8ull * kFK);
                }
                down32_tile(acc0_0, acc0_1, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                if (has1) {  // wave-uniform
                    stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                    down32_tile(acc1_0, acc1_1, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                }
            }
            q4_lds_barrier();  // every wave is done with s_hi / s_lo before the next chunk overwrites them
        }
    }

    if constexpr (kWithInj) {
        // Lanes c8 = 0..7 of an 8-lane group own one token: xor 1, 2, 4 never crosses the group (all 32 lanes shuffle).
        const float a0 = group8_sum(iaE.x) + group8_sum(iaO.x);
        const float a1 = group8_sum(iaE.y) + group8_sum(iaO.y);
        const float a2 = group8_sum(iaE.z) + group8_sum(iaO.z);
        const float a3 = group8_sum(iaE.w) + group8_sum(iaO.w);
        if (c8 == 0u && okA) {
            float* ip = inj + uint64_t(t0 + tmA) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0 * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1 * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2 * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3 * 0.25f);
        }
    }
    // Accumulator lane l owns token (16 m + l_idx) and the 8 contiguous W rows 8 h_hlf .. + 7 of the tile.
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
}

// Kernel 2: up WMMA + sigmoid * hn mean. grid (2048 / 128, (ceil(T / 16))'), block 256 -> 16 tokens x 128 hidden
// columns; wave w -> columns c_base = 128 bx + 16 w for all 4 streams. d [16, lowrank] is split once into d_hi / d_lo
// in LDS (the ONLY block barrier); per stream the wave streams its 16 W_up rows in 32-wide r chunks through
// wave-private LDS (64 B coalesced row segments, next chunk's loads in flight during the WMMAs), then folds
// sigmoid(u) * hn (hn rebuilt from h, r_inv, norm_w with kernel 1's exact arithmetic) into 8 F32 accumulators.
// x = bf16(acc / 4): one 16 B store per lane. LDS 24,832 B. Nothing of u touches memory.
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_f(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kFBM][4];      //    256 B
    __shared__ uint4 s_dhi[kFBM][32];      //  8,192 B  d_hi [tm][c ^ tm], lowrank <= 256
    __shared__ uint4 s_dlo[kFBM][32];      //  8,192 B  d_lo [tm][c ^ tm]
    __shared__ uint4 s_w[kWaves][16][4];   //  8,192 B  wave-private W_up 16 x 32 tiles, [r][c ^ ((r >> 2) & 3)]
    const uint32_t t0 = blockIdx.y * kFBM;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before the barrier
    const uint32_t m_valid = (num_tokens - t0) < kFBM ? (num_tokens - t0) : kFBM;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    if (tid < kFBM * 4u) {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s] = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }
    const uint32_t nc8 = lowrank >> 3;  // <= 32 uint4 per token row
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t e  = i * kThreads + tid;
        const uint32_t tm = e >> 5;
        const uint32_t c8 = e & 31u;
        if (c8 < nc8) {
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 b = a;
            if (tm < m_valid) {  // tail tokens stage zeros
                const float* dp = d + uint64_t(t0 + tm) * lowrank + c8 * 8u;
                a = *reinterpret_cast<const float4*>(dp);
                b = *reinterpret_cast<const float4*>(dp + 4u);
            }
            const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
            const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                        bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                        bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                        bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
            s_dhi[tm][c8 ^ tm] = hi;
            s_dlo[tm][c8 ^ tm] = lo;
        }
    }
    q4_lds_barrier();  // s_rinv, s_dhi, s_dlo visible; no block barrier after this point

    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;  // W_up staging: 8 rows x 64 B per load (rows sub_r, sub_r + 8)
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  sw_rd  = (l_idx >> 2) & 3u;
    const uint32_t  sw_w0  = (sub_r >> 2) & 3u;
    const uint32_t  sw_w1  = ((sub_r + 8u) >> 2) & 3u;
    const uint32_t  c_base = blockIdx.x * kFBC + wid * 16u;
    const bool      row_ok = l_idx < m_valid;
    const uint16_t* hrow   = h + uint64_t(t0 + (row_ok ? l_idx : 0u)) * kFK + c_base + h_hlf * 8u;
    const uint64_t  r8     = uint64_t(8u) * lowrank;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           out    = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col  = s * kFH;
        const uint4     hv   = row_ok ? *reinterpret_cast<const uint4*>(hrow + col) : z4;
        const uint4     nw   = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        const bool      ok0  = sub_c * 8u < lowrank;
        uint4           wn0  = ok0 ? *reinterpret_cast<const uint4*>(wrow) : z4;
        uint4           wn1  = ok0 ? *reinterpret_cast<const uint4*>(wrow + r8) : z4;
        v8f32           u_hi = z8;
        v8f32           u_lo = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += 32u) {
            const uint4    w0 = wn0;
            const uint4    w1 = wn1;
            const uint32_t rn = rk + 32u;
            if (rn < lowrank) {  // wave-uniform: prefetch the next 32-wide chunk
                const bool ok = (rn + sub_c * 8u) < lowrank;
                wn0 = ok ? *reinterpret_cast<const uint4*>(wrow + rn) : z4;
                wn1 = ok ? *reinterpret_cast<const uint4*>(wrow + r8 + rn) : z4;
            }
            q4_wave_lds_fence();
            s_w[wid][sub_r][sub_c ^ sw_w0]      = w0;
            s_w[wid][sub_r + 8u][sub_c ^ sw_w1] = w1;
            q4_wave_lds_fence();
            const uint32_t xc0 = rk >> 3;
            {
                const v8bf16   wf = u4_to_v8bf16(s_w[wid][l_idx][h_hlf ^ sw_rd]);
                const uint32_t xc = (xc0 + h_hlf) ^ l_idx;
                u_hi = wmma_bf16(wf, u4_to_v8bf16(s_dhi[l_idx][xc]), u_hi);
                u_lo = wmma_bf16(wf, u4_to_v8bf16(s_dlo[l_idx][xc]), u_lo);
            }
            if (rk + 16u < lowrank) {  // wave-uniform (lowrank % 32 == 16: the last chunk has one K-step)
                const v8bf16   wf = u4_to_v8bf16(s_w[wid][l_idx][(2u + h_hlf) ^ sw_rd]);
                const uint32_t xc = (xc0 + 2u + h_hlf) ^ l_idx;
                u_hi = wmma_bf16(wf, u4_to_v8bf16(s_dhi[l_idx][xc]), u_hi);
                u_lo = wmma_bf16(wf, u4_to_v8bf16(s_dlo[l_idx][xc]), u_lo);
            }
        }
        const v8f32 u = u_hi + u_lo;
        // u[j] = (W_up d)[t0 + l_idx, s * H + c_base + 8 h_hlf + j]; hn with kernel 1's exact arithmetic.
        const float r = s_rinv[l_idx][s];
        out[0] = fmaf(sigmoid_f32_fast(u[0]), (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)), out[0]);
        out[1] = fmaf(sigmoid_f32_fast(u[1]), (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)), out[1]);
        out[2] = fmaf(sigmoid_f32_fast(u[2]), (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)), out[2]);
        out[3] = fmaf(sigmoid_f32_fast(u[3]), (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)), out[3]);
        out[4] = fmaf(sigmoid_f32_fast(u[4]), (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)), out[4]);
        out[5] = fmaf(sigmoid_f32_fast(u[5]), (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)), out[5]);
        out[6] = fmaf(sigmoid_f32_fast(u[6]), (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)), out[6]);
        out[7] = fmaf(sigmoid_f32_fast(u[7]), (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)), out[7]);
    }
    if (row_ok) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out[0] * 0.25f, out[1] * 0.25f), bf_pack2(out[2] * 0.25f, out[3] * 0.25f),
                       bf_pack2(out[4] * 0.25f, out[5] * 0.25f), bf_pack2(out[6] * 0.25f, out[7] * 0.25f));
    }
}

// out[j] += sigmoid(u[j]) * hn[j] for the lane's 8 contiguous columns (k_hc_up_mix_wmma_f arithmetic, verbatim).
__device__ __forceinline__ void fold_up8(v8f32& out, v8f32 u, uint4 hv, uint4 nw, float r) {
    out[0] = fmaf(sigmoid_f32_fast(u[0]), (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)), out[0]);
    out[1] = fmaf(sigmoid_f32_fast(u[1]), (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)), out[1]);
    out[2] = fmaf(sigmoid_f32_fast(u[2]), (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)), out[2]);
    out[3] = fmaf(sigmoid_f32_fast(u[3]), (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)), out[3]);
    out[4] = fmaf(sigmoid_f32_fast(u[4]), (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)), out[4]);
    out[5] = fmaf(sigmoid_f32_fast(u[5]), (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)), out[5]);
    out[6] = fmaf(sigmoid_f32_fast(u[6]), (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)), out[6]);
    out[7] = fmaf(sigmoid_f32_fast(u[7]), (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)), out[7]);
}

// One 16-wide r K-step (uint4 column `col` of the 64-wide staged d chunk) for the 2 token tiles: u_hi / u_lo chains
// stay separate (summed once per stream, as in the kFBM = 16 kernel). Token tile 1 is skipped wave-uniformly when the
// block's tokens end inside tile 0 (m_valid >= 1, so tile 0 always holds token 0).
__device__ __forceinline__ void up32_step(v8f32& uh0, v8f32& uh1, v8f32& ul0, v8f32& ul1, v8bf16 wf,
                                          const uint4 (&sdh)[kBM32][8], const uint4 (&sdl)[kBM32][8], uint32_t col,
                                          uint32_t l_idx, uint32_t m_valid) {
    const uint32_t c = col ^ (l_idx & 7u);
    uh0              = wmma_bf16(wf, u4_to_v8bf16(sdh[l_idx][c]), uh0);
    ul0              = wmma_bf16(wf, u4_to_v8bf16(sdl[l_idx][c]), ul0);
    if (16u < m_valid) {  // wave-uniform
        uh1 = wmma_bf16(wf, u4_to_v8bf16(sdh[16u + l_idx][c]), uh1);
        ul1 = wmma_bf16(wf, u4_to_v8bf16(sdl[16u + l_idx][c]), ul1);
    }
}

// Kernel 2 (BM = 32): grid (2048 / 128, (ceil(T / 32))'), block 256 -> 32 tokens x 128 hidden columns; wave w ->
// columns c_base = 128 bx + 16 w. LDS 16,896 B. The d chunk [32 tokens][64 r] is split into d_hi / d_lo in LDS per
// (stream, r-chunk) by ONE staging thread per (token, uint4 column) (2 block barriers per chunk; every trip count is a
// function of lowrank only => barrier-uniform); per stream the wave accumulates u_hi / u_lo for the 2 token tiles
// (4 x v8f32), then folds sigmoid(u_hi + u_lo) * hn into out0 / out1 -- 48 accumulator VGPRs in named scalars (no
// register arrays). Each W_up 16 x 64 group is loaded once per (stream, chunk) for all 32 tokens (2x fewer W_up loads
// than kFBM = 16); the second 32-wide half is loaded after the first is staged. lowrank % 16 == 0 and <= 256: chunks /
// halves / K-steps beyond lowrank are skipped wave-uniformly, d columns >= lowrank and tail tokens stage zeros.
// VGPR (peak): 48 acc + 8 hv + 4 nw + 8 W group + d staging (8) + fragments (12) + addressing ~ 100.
__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_wmma_f_bm32(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM32][4];      //    512 B
    __shared__ uint4 s_dhi[kBM32][8];       //  4,096 B  d_hi chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_dlo[kBM32][8];       //  4,096 B  d_lo chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B  wave-private W_up 16 x 32 tiles
    static_assert(sizeof(s_rinv) + sizeof(s_dhi) + sizeof(s_dlo) + sizeof(s_w) == 16896u, "bm32 up LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one d-staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.y * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before the first barrier
    const uint32_t m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    if (tid < kBM32 * 4u) {  // block-uniform barrier-free fill; visible after the first barrier in the chunk loop
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t sub_r  = lane >> 2;  // W_up staging: 8 rows x 64 B per load (rows sub_r, sub_r + 8)
    const uint32_t sub_c  = lane & 3u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const uint64_t r8     = uint64_t(8u) * lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tm_s   = tid >> 3;  // d staging: token row and uint4 column of the 64-wide chunk
    const uint32_t c8_s   = tid & 7u;
    const bool     ok0    = l_idx < m_valid;           // token tile 0 / 1 lane validity
    const bool     ok1    = (16u + l_idx) < m_valid;
    v8f32          out0   = z8;
    v8f32          out1   = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col = s * kFH;
        const uint4     hv0 = ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base +
                                                                    h_hlf * 8u)
                                  : z4;
        const uint4     hv1 = ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col +
                                                                    c_base + h_hlf * 8u)
                                  : z4;
        const uint4     nw   = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        v8f32           uh0  = z8;
        v8f32           uh1  = z8;
        v8f32           ul0  = z8;
        v8f32           ul1  = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            // First W_up group of this chunk (K half 0 x rows sub_r / sub_r + 8); latency hides behind the barrier +
            // d staging below.
            uint4          wa = z4, wb = z4;
            const uint32_t rc0 = rk + sub_c * 8u;
            if (rc0 < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk);
            }
            q4_lds_barrier();  // WAR: every wave finished reading the previous chunk's s_dhi / s_dlo
            {
                const uint32_t rc = rk + c8_s * 8u;
                float4         a  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4         b  = a;
                if (tm_s < m_valid && rc < lowrank) {  // tail tokens / r >= lowrank stage zeros
                    const float* dp = d + uint64_t(t0 + tm_s) * lowrank + rc;
                    a               = *reinterpret_cast<const float4*>(dp);
                    b               = *reinterpret_cast<const float4*>(dp + 4u);
                }
                const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
                const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                            bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                            bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                            bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
                s_dhi[tm_s][c8_s ^ (tm_s & 7u)] = hi;
                s_dlo[tm_s][c8_s ^ (tm_s & 7u)] = lo;
            }
            q4_lds_barrier();  // RAW: s_dhi / s_dlo (and s_rinv on the first trip) visible; no wave-conditional barrier

            // ---- K half 0 (r = rk .. rk + 31); rk < lowrank here, so K-step 0 (16 wide) is always complete ----
            stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
            wa = z4;
            wb = z4;
            if (rc0 + 32u < lowrank) {  // K half 1 group in flight during the half-0 WMMAs
                wa = *reinterpret_cast<const uint4*>(wrow + rk + 32u);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk + 32u);
            }
            up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo, h_hlf, l_idx, m_valid);
            if (rk + 16u < lowrank) {  // wave-uniform
                up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi, s_dlo, 2u + h_hlf, l_idx,
                          m_valid);
            }
            // ---- K half 1 (r = rk + 32 .. rk + 63) ----
            if (rk + 32u < lowrank) {  // wave-uniform
                stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
                up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo, 4u + h_hlf, l_idx,
                          m_valid);
                if (rk + 48u < lowrank) {  // wave-uniform
                    up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi, s_dlo, 6u + h_hlf,
                              l_idx, m_valid);
                }
            }
        }
        // u[j] = (W_up d)[token, s * H + c_base + 8 h_hlf + j]; hn rebuilt with kernel 1's exact arithmetic.
        fold_up8(out0, uh0 + ul0, hv0, nw, s_rinv[l_idx][s]);
        fold_up8(out1, uh1 + ul1, hv1, nw, s_rinv[16u + l_idx][s]);
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
}

// ---------------------------------------------------------------------------------------------------------
// BM = 64 variants (MAGNETO_Q4_HC_BM64, default ON, T >= 256): 4 WMMA M tiles per W_down / W_up weight load
// (halving weight bandwidth vs BM = 32; 25,600 B LDS <= 64 KB, LDS-only barriers, PRIV = 0, VSP = 0, SSP = 0).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kBM64 = 64u;

__device__ __forceinline__ void down64_tile(v8f32& a0, v8f32& a1, v8f32& a2, v8f32& a3, const uint4 (&sw)[16][4],
                                            const uint4 (&shi)[kBM64][8], const uint4 (&slo)[kBM64][8],
                                            uint32_t hf, uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        const v8bf16   wf = read_w2(sw, l_idx, kk * 2u + h_hlf);
        const uint32_t c  = (hf * 4u + kk * 2u + h_hlf) ^ (l_idx & 7u);
        {
            const v8bf16 xh = u4_to_v8bf16(shi[l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[l_idx][c]);
            a0              = wmma_bf16(wf, xh, a0);
            a0              = wmma_bf16(wf, xl, a0);
        }
        if (16u < m_valid) {
            const v8bf16 xh = u4_to_v8bf16(shi[16u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[16u + l_idx][c]);
            a1              = wmma_bf16(wf, xh, a1);
            a1              = wmma_bf16(wf, xl, a1);
        }
        if (32u < m_valid) {
            const v8bf16 xh = u4_to_v8bf16(shi[32u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[32u + l_idx][c]);
            a2              = wmma_bf16(wf, xh, a2);
            a2              = wmma_bf16(wf, xl, a2);
        }
        if (48u < m_valid) {
            const v8bf16 xh = u4_to_v8bf16(shi[48u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[48u + l_idx][c]);
            a3              = wmma_bf16(wf, xh, a3);
            a3              = wmma_bf16(wf, xl, a3);
        }
    }
}

template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kBM64][4];      //  1,024 B
    __shared__ uint4 s_hi[kBM64][8];        //  8,192 B
    __shared__ uint4 s_lo[kBM64][8];        //  8,192 B
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_hi) + sizeof(s_lo) + sizeof(s_w) == 25600u, "bm64 down LDS footprint");
    const uint32_t t0 = blockIdx.x * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 32u; ++q) {
        const uint32_t g  = wid * 32u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;
    }
    q4_lds_barrier();

    // ---- pass 2: 64-wide K chunks -> 4 token tiles ----
    const uint32_t  tmA    = tid >> 3;        // 0..31
    const uint32_t  tmB    = 32u + tmA;       // 32..63
    const uint32_t  c8     = tid & 7u;        // 0..7
    const bool      okA    = tmA < m_valid;
    const bool      okB    = tmB < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;
    const bool      has1   = r_t1 < lowrank;
    const uint16_t* hrowA  = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* hrowB  = hb + uint64_t(okB ? tmB : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8, acc0_2 = z8, acc0_3 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8, acc1_2 = z8, acc1_3 = z8;
    [[maybe_unused]] float4 iaE_A = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_A = iaE_A;
    [[maybe_unused]] float4 iaE_B = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_B = iaE_B;

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t kb  = k0 + p * kBKC;
            const uint4    hvA = okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4;
            const uint4    hvB = okB ? *reinterpret_cast<const uint4*>(hrowB + kb) : z4;
            const uint4    nw  = *reinterpret_cast<const uint4*>(nwp + kb);
            [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
            if constexpr (kWithInj) {
                const uint16_t* wip = w_inj + kb + c8 * 8u;
                wi0 = *reinterpret_cast<const uint4*>(wip);
                wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
            }
            uint4 wa0 = z4, wa1 = z4;
            if (has0) {
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 8ull * kFK);
            }
            const uint32_t s_idx = kb >> 11;
            {
                uint4  hiA, loA;
                float4 xA0, xA1;
                hn_split8(hvA, nw, s_rinv[tmA][s_idx], okA, hiA, loA, xA0, xA1);
                s_hi[tmA][c8 ^ (tmA & 7u)] = hiA;
                s_lo[tmA][c8 ^ (tmA & 7u)] = loA;
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaE_A.x = dot8(wi0, xA0, xA1, iaE_A.x);
                        iaE_A.y = dot8(wi1, xA0, xA1, iaE_A.y);
                        iaE_A.z = dot8(wi2, xA0, xA1, iaE_A.z);
                        iaE_A.w = dot8(wi3, xA0, xA1, iaE_A.w);
                    } else {
                        iaO_A.x = dot8(wi0, xA0, xA1, iaO_A.x);
                        iaO_A.y = dot8(wi1, xA0, xA1, iaO_A.y);
                        iaO_A.z = dot8(wi2, xA0, xA1, iaO_A.z);
                        iaO_A.w = dot8(wi3, xA0, xA1, iaO_A.w);
                    }
                }
            }
            {
                uint4  hiB, loB;
                float4 xB0, xB1;
                hn_split8(hvB, nw, s_rinv[tmB][s_idx], okB, hiB, loB, xB0, xB1);
                s_hi[tmB][c8 ^ (tmB & 7u)] = hiB;
                s_lo[tmB][c8 ^ (tmB & 7u)] = loB;
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaE_B.x = dot8(wi0, xB0, xB1, iaE_B.x);
                        iaE_B.y = dot8(wi1, xB0, xB1, iaE_B.y);
                        iaE_B.z = dot8(wi2, xB0, xB1, iaE_B.z);
                        iaE_B.w = dot8(wi3, xB0, xB1, iaE_B.w);
                    } else {
                        iaO_B.x = dot8(wi0, xB0, xB1, iaO_B.x);
                        iaO_B.y = dot8(wi1, xB0, xB1, iaO_B.y);
                        iaO_B.z = dot8(wi2, xB0, xB1, iaO_B.z);
                        iaO_B.w = dot8(wi3, xB0, xB1, iaO_B.w);
                    }
                }
            }
            q4_lds_barrier();

            if (has0) {
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 8ull * kFK);
                }
                down64_tile(acc0_0, acc0_1, acc0_2, acc0_3, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                if (has1) stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u + 8ull * kFK);
                if (has1) down64_tile(acc1_0, acc1_1, acc1_2, acc1_3, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u + 8ull * kFK);
                }
                down64_tile(acc0_0, acc0_1, acc0_2, acc0_3, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                if (has1) {
                    stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                    down64_tile(acc1_0, acc1_1, acc1_2, acc1_3, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                }
            }
            q4_lds_barrier();
        }
    }

    if constexpr (kWithInj) {
        const float a0A = group8_sum(iaE_A.x) + group8_sum(iaO_A.x);
        const float a1A = group8_sum(iaE_A.y) + group8_sum(iaO_A.y);
        const float a2A = group8_sum(iaE_A.z) + group8_sum(iaO_A.z);
        const float a3A = group8_sum(iaE_A.w) + group8_sum(iaO_A.w);
        if (c8 == 0u && okA) {
            float* ip = inj + uint64_t(t0 + tmA) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0A * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1A * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2A * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3A * 0.25f);
        }
        const float a0B = group8_sum(iaE_B.x) + group8_sum(iaO_B.x);
        const float a1B = group8_sum(iaE_B.y) + group8_sum(iaO_B.y);
        const float a2B = group8_sum(iaE_B.z) + group8_sum(iaO_B.z);
        const float a3B = group8_sum(iaE_B.w) + group8_sum(iaO_B.w);
        if (c8 == 0u && okB) {
            float* ip = inj + uint64_t(t0 + tmB) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0B * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1B * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2B * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3B * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
    if (32u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 32u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_2);
        if (has1) store_silu8(drow + r_t1, acc1_2);
    }
    if (48u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 48u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_3);
        if (has1) store_silu8(drow + r_t1, acc1_3);
    }
}

__device__ __forceinline__ void up64_step(v8f32& uh0, v8f32& uh1, v8f32& uh2, v8f32& uh3, v8f32& ul0,
                                          v8f32& ul1, v8f32& ul2, v8f32& ul3, v8bf16 wf,
                                          const uint4 (&sdh)[kBM64][8], const uint4 (&sdl)[kBM64][8], uint32_t col,
                                          uint32_t l_idx, uint32_t m_valid) {
    const uint32_t c = col ^ (l_idx & 7u);
    uh0 = wmma_bf16(wf, u4_to_v8bf16(sdh[l_idx][c]), uh0);
    ul0 = wmma_bf16(wf, u4_to_v8bf16(sdl[l_idx][c]), ul0);
    if (16u < m_valid) {
        uh1 = wmma_bf16(wf, u4_to_v8bf16(sdh[16u + l_idx][c]), uh1);
        ul1 = wmma_bf16(wf, u4_to_v8bf16(sdl[16u + l_idx][c]), ul1);
    }
    if (32u < m_valid) {
        uh2 = wmma_bf16(wf, u4_to_v8bf16(sdh[32u + l_idx][c]), uh2);
        ul2 = wmma_bf16(wf, u4_to_v8bf16(sdl[32u + l_idx][c]), ul2);
    }
    if (48u < m_valid) {
        uh3 = wmma_bf16(wf, u4_to_v8bf16(sdh[48u + l_idx][c]), uh3);
        ul3 = wmma_bf16(wf, u4_to_v8bf16(sdl[48u + l_idx][c]), ul3);
    }
}

__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_f_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM64][4];      //  1,024 B
    __shared__ uint4 s_dhi[kBM64][8];       //  8,192 B
    __shared__ uint4 s_dlo[kBM64][8];       //  8,192 B
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_dhi) + sizeof(s_dlo) + sizeof(s_w) == 25600u, "bm64 up LDS footprint");
    const uint32_t t0 = blockIdx.y * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t sub_r  = lane >> 2;
    const uint32_t sub_c  = lane & 3u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const uint64_t r8     = uint64_t(8u) * lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tmA    = tid >> 3;
    const uint32_t tmB    = 32u + tmA;
    const uint32_t c8_s   = tid & 7u;
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     ok2    = (32u + l_idx) < m_valid;
    const bool     ok3    = (48u + l_idx) < m_valid;
    v8f32          out0   = z8, out1 = z8, out2 = z8, out3 = z8;

    auto stage_d_row = [&](uint32_t tm, uint32_t rk) {
        const uint32_t rc = rk + c8_s * 8u;
        float4         a  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         b  = a;
        if (tm < m_valid && rc < lowrank) {
            const float* dp = d + uint64_t(t0 + tm) * lowrank + rc;
            a               = *reinterpret_cast<const float4*>(dp);
            b               = *reinterpret_cast<const float4*>(dp + 4u);
        }
        const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
        const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                    bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                    bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                    bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
        s_dhi[tm][c8_s ^ (tm & 7u)] = hi;
        s_dlo[tm][c8_s ^ (tm & 7u)] = lo;
    };

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col  = s * kFH;
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        v8f32           uh0  = z8, uh1 = z8, uh2 = z8, uh3 = z8;
        v8f32           ul0  = z8, ul1 = z8, ul2 = z8, ul3 = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            uint4          wa = z4, wb = z4;
            const uint32_t rc0 = rk + sub_c * 8u;
            if (rc0 < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk);
            }
            q4_lds_barrier();
            stage_d_row(tmA, rk);
            stage_d_row(tmB, rk);
            q4_lds_barrier();

            stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
            wa = z4;
            wb = z4;
            if (rc0 + 32u < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk + 32u);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk + 32u);
            }
            up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo, h_hlf,
                      l_idx, m_valid);
            if (rk + 16u < lowrank) {
                up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi, s_dlo,
                          2u + h_hlf, l_idx, m_valid);
            }
            if (rk + 32u < lowrank) {
                stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
                up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo,
                          4u + h_hlf, l_idx, m_valid);
                if (rk + 48u < lowrank) {
                    up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi,
                              s_dlo, 6u + h_hlf, l_idx, m_valid);
                }
            }
        }
        const uint4 nw  = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint4 hv0 = ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        const uint4 hv1 = ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        const uint4 hv2 = ok2 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 32u + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        const uint4 hv3 = ok3 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 48u + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        fold_up8(out0, uh0 + ul0, hv0, nw, s_rinv[l_idx][s]);
        fold_up8(out1, uh1 + ul1, hv1, nw, s_rinv[16u + l_idx][s]);
        fold_up8(out2, uh2 + ul2, hv2, nw, s_rinv[32u + l_idx][s]);
        fold_up8(out3, uh3 + ul3, hv3, nw, s_rinv[48u + l_idx][s]);
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
    if (ok2) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 32u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out2[0] * 0.25f, out2[1] * 0.25f), bf_pack2(out2[2] * 0.25f, out2[3] * 0.25f),
                       bf_pack2(out2[4] * 0.25f, out2[5] * 0.25f), bf_pack2(out2[6] * 0.25f, out2[7] * 0.25f));
    }
    if (ok3) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 48u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out3[0] * 0.25f, out3[1] * 0.25f), bf_pack2(out3[2] * 0.25f, out3[3] * 0.25f),
                       bf_pack2(out3[4] * 0.25f, out3[5] * 0.25f), bf_pack2(out3[6] * 0.25f, out3[7] * 0.25f));
    }
}

// MAGNETO_Q4_HC_BM64 (default 0; "1" opts in): BM = 64 token tiles for fused Class F when T >= 256.
bool mhc_bm64_enabled() noexcept {
    const int ov = g_hc_bm64_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e_hc  = std::getenv("MAGNETO_Q4_HC_BM64");
        const char* e_mhc = std::getenv("MAGNETO_Q4_MHC_BM64");
        if (e_hc != nullptr && std::string_view(e_hc) == "1") return true;
        if (e_mhc != nullptr && std::string_view(e_mhc) == "1") return true;
        return false;
    }();
    return enabled;
}

// MAGNETO_Q4_MHC_BM32 (default 1; "0" disables): BM = 32 token tiles for fused Class F when BM = 64 is off or
// below BM = 64's min-T. Legacy MAGNETO_Q4_MHC_BM64 == "0" disables both BM = 64 and BM = 32 (falls back to kFBM = 16).
bool mhc_bm32_enabled() noexcept {
    static const bool enabled = []() {
        const char* e32 = std::getenv("MAGNETO_Q4_MHC_BM32");
        const char* e64 = std::getenv("MAGNETO_Q4_MHC_BM64");
        const bool  off32 = e32 != nullptr && std::string_view(e32) == "0";
        const bool  off64 = e64 != nullptr && std::string_view(e64) == "0";
        return !(off32 || off64);
    }();
    return enabled;
}

// Fused Class F host side. Workspace: r_inv F32 [T, 4] | d F32 [T, lowrank] (a tiny prefix of the Class F layout,
// which the caller already validated). Enqueue-only (HipGraph-capturable), deterministic for a given T.
Status hc_collapse_f_wmma(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                          const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    const uint32_t R          = w.lowrank;
    const uint64_t rinv_bytes = q4_align256(uint64_t(num_tokens) * 4u * sizeof(float));
    const uint64_t d_bytes    = q4_align256(uint64_t(num_tokens) * R * sizeof(float));
    if (!fits(workspace, rinv_bytes + d_bytes)) return bad("class F workspace too small");
    auto* const     ws   = static_cast<uint8_t*>(workspace.dev_ptr);
    float* const    rinv = reinterpret_cast<float*>(ws);
    float* const    dws  = reinterpret_cast<float*>(ws + rinv_bytes);
    const auto      st   = static_cast<hipStream_t>(stream.native_handle());
    const auto*     hp   = static_cast<const uint16_t*>(h.dev_ptr);
    const auto*     nwp  = static_cast<const uint16_t*>(w.norm_w.dev_ptr);
    const auto*     wdp  = static_cast<const uint16_t*>(w.w_down.dev_ptr);
    const auto*     wup  = static_cast<const uint16_t*>(w.w_up.dev_ptr);
    uint16_t* const xo   = static_cast<uint16_t*>(x_out.dev_ptr);
    const uint32_t  n_m  = (num_tokens + kFBM - 1u) / kFBM;

    const int  ov_bm64       = g_hc_bm64_override.load(std::memory_order_relaxed);
    const bool bm64_on       = mhc_bm64_enabled();
    const bool bm32_on       = mhc_bm32_enabled();
    const bool use_down_bm64 = bm64_on && (num_tokens >= (ov_bm64 > 0 ? 256u : 2048u));
    const bool use_up_bm64   = bm64_on && (num_tokens >= 256u);

    if (use_down_bm64 || use_up_bm64 || (num_tokens >= kBM32 && bm32_on)) {
        if (use_down_bm64) {
            const uint32_t n_m64 = (num_tokens + kBM64 - 1u) / kBM64;
            const uint32_t g1    = detail::moe_grid_avoid_stall(1u, n_m64, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm64<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm64<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
        } else if (num_tokens >= kBM32 && bm32_on) {
            const uint32_t n_m32 = (num_tokens + kBM32 - 1u) / kBM32;
            const uint32_t g1    = detail::moe_grid_avoid_stall(1u, n_m32, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm32<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm32<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
        } else {
            const uint32_t g1 = detail::moe_grid_avoid_stall(1u, n_m, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
        }
        Status sd = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma)");
        if (!sd.ok()) return sd;

        const uint32_t gx = kFH / kFBC;
        if (use_up_bm64) {
            const uint32_t n_m64 = (num_tokens + kBM64 - 1u) / kBM64;
            const uint32_t gy64  = detail::moe_grid_avoid_stall(gx, n_m64, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f_bm64, dim3(gx, gy64), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        } else if (num_tokens >= kBM32 && bm32_on) {
            const uint32_t n_m32 = (num_tokens + kBM32 - 1u) / kBM32;
            const uint32_t gy32  = detail::moe_grid_avoid_stall(gx, n_m32, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f_bm32, dim3(gx, gy32), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        } else {
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, n_m, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f, dim3(gx, gy), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        }
        return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma)");
    }

    // T = 4096: 256 tiles x 8 = 2048 waves -> padded to 265 blocks (2120 waves).
    const uint32_t g1 = detail::moe_grid_avoid_stall(1u, n_m, kWaves);
    if (inj_out != nullptr) {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_f<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                           static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                           static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
    } else {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_f<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                           static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr), num_tokens,
                           R, eps);
    }
    Status s = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma)");
    if (!s.ok()) return s;
    // T = 4096: 16 x 256 x 8 = 32,768 waves (16 x 2048) -> gy padded out of the window.
    const uint32_t gx = kFH / kFBC;
    const uint32_t gy = detail::moe_grid_avoid_stall(gx, n_m, kWaves);
    hipLaunchKernelGGL(k_hc_up_mix_wmma_f, dim3(gx, gy), dim3(kThreads), 0, st, hp, nwp, wup,
                       static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
    return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma)");
}

// ---------------------------------------------------------------------------------------------------------
// Exact int8->bf16 WMMA hc_i8 for !rows_exact small/medium batches T in [9, 16] (e.g. c=16 decode):
//   MAGNETO_Q4_HC_I8_WMMA_HILO (default 1 = full hi+lo & 16 KiB LDS; 0 = hi-only BF16 WMMA, 1x WMMA ops & 8 KiB LDS).
//   - k_hc_down_x_i8_wmma_p1<kWithInj, kHiLo>: Split-K=4 over K=8192, grid (R/16 + kWithInj, 4) = 64..68 blocks.
//     Stages hn[T, 128] (hi-only or hi+lo) in LDS; each wave reads uint2 (8 int8) of w_down_i8 directly into
//     i8x8_to_v8bf16 + wmma_bf16. kWithInj tail block accumulates exact BF16 w_inj F32 dots across 256 threads.
//   - k_hc_down_x_i8_wmma_p2<kWithInj>: reduces the 4 Split-K partials -> w_down_s / 4 + silu -> dws (& inj).
//   - k_hc_up_mix_x_i8_wmma<kHiLo>: grid (H/32 = 64) blocks x 8 waves (s = wid & 3, c16 = wid >> 2); stages dws[T, R]
//     (hi-only or hi+lo) once, runs w_up_i8 WMMA across K=R, scales by w_up_s, folds sigmoid * hn, reduces over
//     s=0..3 -> BF16.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kI8WmmaSplits = 4u;

template <bool kHiLo>
struct DownSharedHL;
template <>
struct DownSharedHL<true> {
    uint4 hi[2][kFBM][16];
    uint4 lo[2][kFBM][16];
};
template <>
struct DownSharedHL<false> {
    uint4 hi[2][kFBM][16];
};

template <bool kHiLo>
struct UpSharedLo {
    uint4 dlo[kFBM][32];  // 8 KiB
};
template <>
struct UpSharedLo<false> {
    uint32_t unused;
};

template <bool kWithInj, bool kHiLo>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wmma_p1(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const uint16_t* __restrict__ w_inj,
    float* __restrict__ partial, float* __restrict__ partial_inj, uint32_t num_tokens, uint32_t lowrank) {
    constexpr uint32_t kSliceK = kFK / kI8WmmaSplits;  // 2048
    const uint32_t     r_tiles = lowrank >> 4;
    const uint32_t     b_tile  = blockIdx.x;
    const uint32_t     split   = blockIdx.y;
    const uint32_t     tid     = threadIdx.x;
    const uint32_t     lane    = tid & 31u;
    const uint32_t     wid     = tid >> 5;
    const uint32_t     k0_sp   = split * kSliceK;

    if (b_tile < r_tiles) {
        union DownShared {
            DownSharedHL<kHiLo> hl;                      // 16 KiB (hi+lo) or 8 KiB (hi-only)
            float               red[8][kFBM][16];        // 8 KiB, aliases hl
        };
        __shared__ DownShared sh;

        const uint32_t r0     = b_tile * 16u;
        const uint32_t tm     = tid >> 4;
        const uint32_t c8     = tid & 15u;
        const bool     tm_ok  = tm < num_tokens;
        const uint32_t l_idx  = lane & 15u;
        const uint32_t h_hlf  = lane >> 4;
        const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
        v8f32          acc_hi = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        [[maybe_unused]] v8f32 acc_lo = acc_hi;

        auto load_hn_128 = [&](uint32_t k_cur, float4& a, float4& b) {
            if (tm_ok) {
                const float* xp = hn + uint64_t(tm) * kFK + k_cur + c8 * 8u;
                a = *reinterpret_cast<const float4*>(xp);
                b = *reinterpret_cast<const float4*>(xp + 4u);
            } else {
                a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                b = a;
            }
        };
        auto store_hl = [&](uint32_t buf_idx, const float4& a, const float4& b) {
            uint4 hi = z4;
            if (tm_ok) {
                hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
            }
            sh.hl.hi[buf_idx][tm][c8 ^ tm] = hi;
            if constexpr (kHiLo) {
                uint4 lo = z4;
                if (tm_ok) {
                    lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                    bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                    bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                    bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
                }
                sh.hl.lo[buf_idx][tm][c8 ^ tm] = lo;
            }
        };

        float4 a0, b0;
        load_hn_128(k0_sp, a0, b0);
        store_hl(0u, a0, b0);
        const uint64_t w_base = uint64_t(r0 + l_idx) * kFK + k0_sp + wid * 16u + h_hlf * 8u;
        uint2          wv_cur = *reinterpret_cast<const uint2*>(w_down_i8 + w_base);
        q4_lds_barrier();

        uint32_t buf = 0u;
        for (uint32_t kc = 0u; kc < kSliceK; kc += 128u) {
            const bool has_next = (kc + 128u) < kSliceK;
            float4     an, bn;
            uint2      wv_nxt = make_uint2(0u, 0u);
            if (has_next) {
                load_hn_128(k0_sp + kc + 128u, an, bn);
                wv_nxt = *reinterpret_cast<const uint2*>(w_down_i8 + w_base + kc + 128u);
            }
            const v8bf16   wf = i8x8_to_v8bf16(wv_cur);
            const uint32_t xc = (wid * 2u + h_hlf) ^ l_idx;
            acc_hi = wmma_bf16(wf, u4_to_v8bf16(sh.hl.hi[buf][l_idx][xc]), acc_hi);
            if constexpr (kHiLo) {
                acc_lo = wmma_bf16(wf, u4_to_v8bf16(sh.hl.lo[buf][l_idx][xc]), acc_lo);
            }
            if (has_next) {
                store_hl(buf ^ 1u, an, bn);
                q4_lds_barrier();
                buf ^= 1u;
                wv_cur = wv_nxt;
            }
        }
        q4_lds_barrier();
        v8f32 acc = acc_hi;
        if constexpr (kHiLo) acc += acc_lo;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sh.red[wid][l_idx][h_hlf * 8u + j] = acc[j];
        q4_lds_barrier();

        if (tid < num_tokens * 16u) {
            const uint32_t t = tid >> 4;
            const uint32_t r = tid & 15u;
            float          s = sh.red[0][t][r];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) s += sh.red[w][t][r];
            partial[(uint64_t(split) * num_tokens + t) * lowrank + r0 + r] = s;
        }
    } else if constexpr (kWithInj) {
        if (b_tile == r_tiles) {
            __shared__ float s_inj_red[kFBM][4][kWaves];
            const uint64_t   k_col = uint64_t(k0_sp) + tid * 8u;
            const uint4      wi0   = *reinterpret_cast<const uint4*>(w_inj + k_col);
            const uint4      wi1   = *reinterpret_cast<const uint4*>(w_inj + uint64_t(kFK) + k_col);
            const uint4      wi2   = *reinterpret_cast<const uint4*>(w_inj + 2ull * kFK + k_col);
            const uint4      wi3   = *reinterpret_cast<const uint4*>(w_inj + 3ull * kFK + k_col);
            for (uint32_t t = 0u; t < num_tokens; ++t) {
                const float* xp = hn + uint64_t(t) * kFK + k_col;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4u);
                const float  d0 = wave32_sum(dot8(wi0, x0, x1, 0.0f));
                const float  d1 = wave32_sum(dot8(wi1, x0, x1, 0.0f));
                const float  d2 = wave32_sum(dot8(wi2, x0, x1, 0.0f));
                const float  d3 = wave32_sum(dot8(wi3, x0, x1, 0.0f));
                if (lane == 0u) {
                    s_inj_red[t][0][wid] = d0;
                    s_inj_red[t][1][wid] = d1;
                    s_inj_red[t][2][wid] = d2;
                    s_inj_red[t][3][wid] = d3;
                }
            }
            q4_lds_barrier();
            if (tid < num_tokens * 4u) {
                const uint32_t t = tid >> 2;
                const uint32_t s = tid & 3u;
                float          acc = s_inj_red[t][s][0];
#pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) acc += s_inj_red[t][s][w];
                partial_inj[(uint64_t(split) * num_tokens + t) * 4u + s] = acc;
            }
        }
    }
}

template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wmma_p2(
    const float* __restrict__ partial, const float* __restrict__ partial_inj, const float* __restrict__ w_down_s,
    float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens, uint32_t lowrank) {
    const uint32_t r_tiles = lowrank >> 4;
    const uint32_t b_tile  = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (b_tile < r_tiles) {
        if (tid < num_tokens * 16u) {
            const uint32_t t = tid >> 4;
            const uint32_t r = b_tile * 16u + (tid & 15u);
            const uint64_t s_stride = uint64_t(num_tokens) * lowrank;
            float          sum      = partial[uint64_t(t) * lowrank + r];
#pragma unroll
            for (uint32_t sp = 1u; sp < kI8WmmaSplits; ++sp) {
                sum += partial[uint64_t(sp) * s_stride + uint64_t(t) * lowrank + r];
            }
            dws[uint64_t(t) * lowrank + r] = silu_f32_fast((sum * w_down_s[r]) * 0.25f);
        }
    } else if constexpr (kWithInj) {
        if (b_tile == r_tiles && tid < num_tokens * 4u) {
            const uint32_t t        = tid >> 2;
            const uint32_t s        = tid & 3u;
            const uint64_t s_stride = uint64_t(num_tokens) * 4u;
            float          sum      = partial_inj[uint64_t(t) * 4u + s];
#pragma unroll
            for (uint32_t sp = 1u; sp < kI8WmmaSplits; ++sp) {
                sum += partial_inj[uint64_t(sp) * s_stride + uint64_t(t) * 4u + s];
            }
            inj[uint64_t(t) * 4u + s] = 2.0f * sigmoid_f32(sum * 0.25f);
        }
    }
}

template <bool kHiLo>
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_wmma(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t lowrank) {
    __shared__ UpSharedLo<kHiLo> s_lo_buf;  // 8 KiB when kHiLo, 4 B unused otherwise
    (void)s_lo_buf;
    __shared__ union {
        uint4 dhi[kFBM][32];           // 8 KiB
        float acc[4][kFBM][32];        // 8 KiB
    } sh;

    const uint32_t tid = threadIdx.x;
    const uint32_t r8  = lowrank >> 3;
    for (uint32_t idx = tid; idx < kFBM * r8; idx += kThreads) {
        const uint32_t tm = idx / r8;
        const uint32_t c8 = idx % r8;
        float4         a  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         b  = a;
        if (tm < num_tokens) {
            const float* dp = dws + uint64_t(tm) * lowrank + c8 * 8u;
            a = *reinterpret_cast<const float4*>(dp);
            b = *reinterpret_cast<const float4*>(dp + 4u);
        }
        const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
        sh.dhi[tm][c8 ^ tm] = hi;
        if constexpr (kHiLo) {
            const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                        bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                        bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                        bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
            s_lo_buf.dlo[tm][c8 ^ tm] = lo;
        }
    }
    q4_lds_barrier();

    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5;
    const uint32_t s      = wid & 3u;
    const uint32_t c16    = wid >> 2;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t c_tile = blockIdx.x * 32u + c16 * 16u;
    v8f32          u_hi   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] v8f32 u_lo = u_hi;

    const int8_t* w_base = w_up_i8 + uint64_t(s * kFH + c_tile + l_idx) * lowrank + h_hlf * 8u;
    uint2         wv_cur = *reinterpret_cast<const uint2*>(w_base);
#pragma unroll 1
    for (uint32_t rk = 0u; rk < lowrank; rk += 16u) {
        uint2 wv_nxt = make_uint2(0u, 0u);
        if (rk + 16u < lowrank) {
            wv_nxt = *reinterpret_cast<const uint2*>(w_base + rk + 16u);
        }
        const v8bf16   wf = i8x8_to_v8bf16(wv_cur);
        const uint32_t xc = ((rk >> 3) + h_hlf) ^ l_idx;
        u_hi = wmma_bf16(wf, u4_to_v8bf16(sh.dhi[l_idx][xc]), u_hi);
        if constexpr (kHiLo) {
            u_lo = wmma_bf16(wf, u4_to_v8bf16(s_lo_buf.dlo[l_idx][xc]), u_lo);
        }
        wv_cur = wv_nxt;
    }
    q4_lds_barrier();  // ensure all waves finished reading sh.dhi before reusing sh.acc

    if (l_idx < num_tokens) {
        v8f32 u = u_hi;
        if constexpr (kHiLo) u += u_lo;
        const float* wsp = w_up_s + s * kFH + c_tile + h_hlf * 8u;
        const float4 ws0 = *reinterpret_cast<const float4*>(wsp);
        const float4 ws1 = *reinterpret_cast<const float4*>(wsp + 4u);
        const float* hnp = hn + uint64_t(l_idx) * kFK + s * kFH + c_tile + h_hlf * 8u;
        const float4 hn0 = *reinterpret_cast<const float4*>(hnp);
        const float4 hn1 = *reinterpret_cast<const float4*>(hnp + 4u);
        const uint32_t c_off = c16 * 16u + h_hlf * 8u;
        sh.acc[s][l_idx][c_off + 0u] = sigmoid_f32_fast(u[0] * ws0.x) * hn0.x;
        sh.acc[s][l_idx][c_off + 1u] = sigmoid_f32_fast(u[1] * ws0.y) * hn0.y;
        sh.acc[s][l_idx][c_off + 2u] = sigmoid_f32_fast(u[2] * ws0.z) * hn0.z;
        sh.acc[s][l_idx][c_off + 3u] = sigmoid_f32_fast(u[3] * ws0.w) * hn0.w;
        sh.acc[s][l_idx][c_off + 4u] = sigmoid_f32_fast(u[4] * ws1.x) * hn1.x;
        sh.acc[s][l_idx][c_off + 5u] = sigmoid_f32_fast(u[5] * ws1.y) * hn1.y;
        sh.acc[s][l_idx][c_off + 6u] = sigmoid_f32_fast(u[6] * ws1.z) * hn1.z;
        sh.acc[s][l_idx][c_off + 7u] = sigmoid_f32_fast(u[7] * ws1.w) * hn1.w;
    }
    q4_lds_barrier();

    if (tid < num_tokens * 4u) {
        const uint32_t t   = tid >> 2;
        const uint32_t c8  = (tid & 3u) * 8u;
        float          v[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = sh.acc[0][t][c8 + j];
#pragma unroll
        for (uint32_t ss = 1u; ss < 4u; ++ss) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) v[j] += sh.acc[ss][t][c8 + j];
        }
        *reinterpret_cast<uint4*>(x_out + uint64_t(t) * kFH + blockIdx.x * 32u + c8) = make_uint4(
            bf_pack2(v[0] * 0.25f, v[1] * 0.25f), bf_pack2(v[2] * 0.25f, v[3] * 0.25f),
            bf_pack2(v[4] * 0.25f, v[5] * 0.25f), bf_pack2(v[6] * 0.25f, v[7] * 0.25f));
    }
}

bool hc_i8_wmma_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_I8_WMMA");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

bool hc_i8_wmma_hilo_enabled() noexcept {
    const int ov = g_hc_i8_wmma_hilo_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_I8_WMMA_HILO");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

Status hc_collapse_f_i8_wmma(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                             const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    const uint32_t R = w.lowrank;
    const HcClassFLayout L = hc_class_f_layout(num_tokens, kFH, 4u, R);
    const DeviceView hn    = workspace.slice(L.hn, uint64_t(num_tokens) * kFK * 4u);
    const uint64_t part_bytes = q4_align256(uint64_t(kI8WmmaSplits) * num_tokens * R * 4u);
    const uint64_t inj_bytes  = q4_align256(uint64_t(kI8WmmaSplits) * num_tokens * 4u * 4u);
    if (!fits(workspace.slice(L.u, workspace.size - L.u), part_bytes + inj_bytes)) {
        return bad("hc_i8_wmma workspace too small");
    }
    const auto* part_ptr    = static_cast<float*>(workspace.slice(L.u, part_bytes).dev_ptr);
    const auto* part_inj    = static_cast<float*>(workspace.slice(L.u + part_bytes, inj_bytes).dev_ptr);
    auto*       part        = const_cast<float*>(part_ptr);
    auto*       part_inj_rw = const_cast<float*>(part_inj);
    float*      dws         = static_cast<float*>(workspace.slice(L.draw, uint64_t(num_tokens) * R * 4u).dev_ptr);

    Status s = launch_zero_centered_rmsnorm(stream, h, Q4DType::BF16, w.norm_w, hn, Q4DType::F32,
                                            num_tokens * 4u, kFH, eps, /*weight_groups=*/4u);
    if (!s.ok()) return s;

    const auto     st      = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t r_tiles = R >> 4;
    const uint32_t gx1     = r_tiles + (inj_out != nullptr ? 1u : 0u);
    const auto*    hnp     = static_cast<const float*>(hn.dev_ptr);
    const auto*    wdi     = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds     = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto*    wip     = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    const auto*    wui     = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto*    wus     = static_cast<const float*>(w.w_up_s.dev_ptr);
    float*         injp    = inj_out != nullptr ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const bool     hilo    = hc_i8_wmma_hilo_enabled();

    if (inj_out != nullptr) {
        if (hilo) {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<true, true>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, wip, part, part_inj_rw, num_tokens, R);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<true, false>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, wip, part, part_inj_rw, num_tokens, R);
        }
        hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p2<true>), dim3(gx1), dim3(kThreads), 0, st,
                           part, part_inj_rw, wds, dws, injp, num_tokens, R);
    } else {
        if (hilo) {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<false, true>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, nullptr, part, nullptr, num_tokens, R);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<false, false>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, nullptr, part, nullptr, num_tokens, R);
        }
        hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p2<false>), dim3(gx1), dim3(kThreads), 0, st,
                           part, nullptr, wds, dws, nullptr, num_tokens, R);
    }
    s = hip_err(hipGetLastError(), "hc_collapse_f(i8_wmma_down)");
    if (!s.ok()) return s;

    if (hilo) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_wmma<true>), dim3(kFH / 32u), dim3(kThreads), 0, st,
                           hnp, dws, wui, wus, static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, R);
    } else {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_wmma<false>), dim3(kFH / 32u), dim3(kThreads), 0, st,
                           hnp, dws, wui, wus, static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, R);
    }
    return hip_err(hipGetLastError(), "hc_collapse_f(i8_wmma_up)");
}

// Class F collapse (see the header comment): fused WMMA path above when the shape allows, else norm + split -> [inj]
// -> hi/lo down GEMMs -> silu + split -> hi/lo up GEMMs -> sigmoid * hn mean epilogue. Enqueue-only
// (HipGraph-capturable), deterministic for a given T.
Status hc_collapse_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                     const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                     uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = w.hidden;
    const uint32_t S = w.hc;
    const uint32_t R = w.lowrank;
    if (!hc_class_f_supported(kQ4HcClassFMinTokens, H, S, R) || num_tokens < 9u) {
        return bad("class F needs hc == 4, hc*H and lowrank % 16 == 0, T >= 9");
    }
    const uint64_t K = uint64_t(S) * H;
    const bool use_down_i8 = w.w_down_i8.dev_ptr != nullptr && w.w_down_s.dev_ptr != nullptr &&
                             fits(w.w_down_i8, uint64_t(R) * K) && fits(w.w_down_s, uint64_t(R) * 4u) &&
                             aligned8(w.w_down_i8);
    const bool use_up_i8   = w.w_up_i8.dev_ptr != nullptr && w.w_up_s.dev_ptr != nullptr &&
                             fits(w.w_up_i8, K * R) && fits(w.w_up_s, K * 4u) && aligned8(w.w_up_i8);
    const bool can_i8_wmma = num_tokens <= 16u && S == 4u && H == kFH && (R % 16u) == 0u && R <= 256u &&
                             use_down_i8 && use_up_i8 && aligned16(h) && aligned16(w.norm_w) &&
                             aligned16(x_out) && (inj_out == nullptr || aligned16(w.w_inj)) &&
                             hc_i8_wmma_enabled();
    if (num_tokens < kQ4HcClassFMinTokens && !can_i8_wmma) {
        return bad("class F needs T >= 16 (or hc_i8_wmma for T in 9..15)");
    }
    if (!fits(h, uint64_t(num_tokens) * K * 2u)) return bad("h too small");
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u)) return bad("x_out too small");
    if (!fits(w.norm_w, K * 2u)) return bad("norm_w too small (need [hc * H] BF16)");
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return bad("w_down too small / unaligned");
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return bad("w_up too small / unaligned");
    if (inj_out != nullptr) {
        if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return bad("w_inj too small / unaligned");
        if (!fits(*inj_out, uint64_t(num_tokens) * S * 4u)) return bad("inj_out too small");
    }
    if (!fits(workspace, hc_class_f_workspace_bytes(num_tokens, H, S, R)) || !aligned16(workspace)) {
        return bad("class F workspace too small / unaligned");
    }
    if (can_i8_wmma) {
        return hc_collapse_f_i8_wmma(stream, w, h, x_out, inj_out, workspace, num_tokens, eps);
    }
    // Fused 2-kernel WMMA path (covers the production hc = 4, H = 2048, lowrank = 256 for large prefills T >= 256):
    // below 256 tokens (1..8 blocks on 64 CUs, including chat KL21 T = 16 and T = 128 short prefill) hipBLASLt is both
    // higher-precision (rel_l2 1.1e-5 at T = 16) and faster; at T >= 256 the fused WMMA saturates CUs and eliminates
    // hn / u global-memory round trips.
    if (num_tokens >= 256u && S == 4u && H == kFH && (R % 16u) == 0u && R <= 256u && num_tokens <= 65535u &&
        aligned16(h) && aligned16(w.norm_w) && aligned16(w.w_down) && aligned16(w.w_up) && aligned16(x_out)) {
        return hc_collapse_f_wmma(stream, w, h, x_out, inj_out, workspace, num_tokens, eps);
    }
    const HcClassFLayout L  = hc_class_f_layout(num_tokens, H, S, R);
    const uint64_t       TK = uint64_t(num_tokens) * K, TR = uint64_t(num_tokens) * R;
    const DeviceView hn   = workspace.slice(L.hn, TK * 4u);
    const DeviceView hi   = workspace.slice(L.hi, TK * 2u);
    const DeviceView lo   = workspace.slice(L.lo, TK * 2u);
    const DeviceView u    = workspace.slice(L.u, TK * 4u);  // aliases hi | lo: both are dead after the down GEMMs
    const DeviceView draw = workspace.slice(L.draw, TR * 4u);
    const DeviceView dhi  = workspace.slice(L.dhi, TR * 2u);
    const DeviceView dlo  = workspace.slice(L.dlo, TR * 2u);
    const auto       st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t   Ku   = static_cast<uint32_t>(K);
    const float      ihc  = 1.0f / float(S);

    const uint32_t groups = num_tokens * S;
    const bool fused_norm = (S == 4u && H == 2048u && aligned16(h) && aligned16(w.norm_w));
    Status s = Status::Ok();
    if (fused_norm) {
        const uint32_t g_tok = detail::moe_grid_avoid_stall(1u, num_tokens, kWaves);
        if (inj_out != nullptr) {
            hipLaunchKernelGGL((k_hc_norm_split_inj<true>), dim3(g_tok), dim3(kThreads), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               static_cast<const uint16_t*>(w.w_inj.dev_ptr), static_cast<float*>(hn.dev_ptr),
                               static_cast<uint16_t*>(hi.dev_ptr), static_cast<uint16_t*>(lo.dev_ptr),
                               static_cast<float*>(inj_out->dev_ptr), num_tokens, eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_split_inj<false>), dim3(g_tok), dim3(kThreads), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               nullptr, static_cast<float*>(hn.dev_ptr), static_cast<uint16_t*>(hi.dev_ptr),
                               static_cast<uint16_t*>(lo.dev_ptr), nullptr, num_tokens, eps);
        }
        s = hip_err(hipGetLastError(), "hc_collapse_f(norm_split_inj)");
        if (!s.ok()) return s;
    } else {
        if (H <= 256u) {
            hipLaunchKernelGGL((k_hc_norm_split<32u>), dim3(detail::moe_grid_avoid_stall(1u, groups, 1u)), dim3(32), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               static_cast<float*>(hn.dev_ptr), static_cast<uint16_t*>(hi.dev_ptr),
                               static_cast<uint16_t*>(lo.dev_ptr), groups, H, S, eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_split<256u>), dim3(detail::moe_grid_avoid_stall(1u, groups, 8u)), dim3(256), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               static_cast<float*>(hn.dev_ptr), static_cast<uint16_t*>(hi.dev_ptr),
                               static_cast<uint16_t*>(lo.dev_ptr), groups, H, S, eps);
        }
        s = hip_err(hipGetLastError(), "hc_collapse_f(norm_split)");
        if (!s.ok()) return s;
        if (inj_out != nullptr) {
            hipLaunchKernelGGL(k_hc_inj_f, dim3(detail::moe_grid_avoid_stall(1u, num_tokens, 8u)), dim3(kThreads), 0, st, static_cast<const float*>(hn.dev_ptr),
                               static_cast<const uint16_t*>(w.w_inj.dev_ptr), static_cast<float*>(inj_out->dev_ptr), Ku, ihc, num_tokens);
            s = hip_err(hipGetLastError(), "hc_collapse_f(inj)");
            if (!s.ok()) return s;
        }
    }
    // z = hn_hi . W_down^T (+)= hn_lo . W_down^T  (F32 [T, R])
    s = blt.gemm_bf16_to_f32(stream, hi, w.w_down, draw, num_tokens, R, Ku, false, true, 1.0f, 0.0f);
    if (!s.ok()) return s;
    s = blt.gemm_bf16_to_f32(stream, lo, w.w_down, draw, num_tokens, R, Ku, false, true, 1.0f, 1.0f);
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_hc_silu_split, dim3(elementwise_blocks(TR)), dim3(256), 0, st,
                       static_cast<const float*>(draw.dev_ptr), static_cast<uint16_t*>(dhi.dev_ptr),
                       static_cast<uint16_t*>(dlo.dev_ptr), TR, ihc);
    s = hip_err(hipGetLastError(), "hc_collapse_f(silu_split)");
    if (!s.ok()) return s;
    // u = d_hi . W_up^T (+)= d_lo . W_up^T  (F32 [T, hc*H])
    s = blt.gemm_bf16_to_f32(stream, dhi, w.w_up, u, num_tokens, Ku, R, false, true, 1.0f, 0.0f);
    if (!s.ok()) return s;
    s = blt.gemm_bf16_to_f32(stream, dlo, w.w_up, u, num_tokens, Ku, R, false, true, 1.0f, 1.0f);
    if (!s.ok()) return s;
    const bool      epi_vec = S == 4u && aligned16(u) && aligned16(hn) && num_tokens <= 65535u;
    const uintptr_t xo_addr = reinterpret_cast<uintptr_t>(x_out.dev_ptr);
    if (epi_vec && (H & 7u) == 0u && (xo_addr & 15u) == 0u) {
        // Grid from host shapes only (HipGraph-safe); padding rows exit before touching memory.
        const uint32_t gx = (H / 8u + 255u) / 256u;
        const uint32_t gy = detail::moe_grid_avoid_stall(gx, num_tokens, 8u);
        hipLaunchKernelGGL(k_hc_up_epilogue_vec8, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const float*>(u.dev_ptr), static_cast<const float*>(hn.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, H);
    } else if (epi_vec && (H & 3u) == 0u && (xo_addr & 7u) == 0u) {
        const uint32_t gx = (H / 4u + 255u) / 256u;
        const uint32_t gy = detail::moe_grid_avoid_stall(gx, num_tokens, 8u);
        hipLaunchKernelGGL(k_hc_up_epilogue_vec4, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const float*>(u.dev_ptr), static_cast<const float*>(hn.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, H);
    } else {
        const uint64_t TH = uint64_t(num_tokens) * H;
        hipLaunchKernelGGL(k_hc_up_epilogue, dim3(elementwise_blocks(TH)), dim3(256), 0, st,
                           static_cast<const float*>(u.dev_ptr), static_cast<const float*>(hn.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), TH, H, S);
    }
    return hip_err(hipGetLastError(), "hc_collapse_f(up_epilogue)");
}

// Embedding row gather: one 256-thread block per token. x_out[t, :] = table[ids[t], :] and, when kEnter,
// h_out[t, s, :] = the same row for every stream s (fused `enter`). Pure 16 B copies (bit-exact).
template <bool kEnter>
__global__ __launch_bounds__(256) void k_embed_rows(const uint16_t* __restrict__ table, const int32_t* __restrict__ ids,
                                                    uint16_t* __restrict__ x_out, uint16_t* __restrict__ h_out,
                                                    uint32_t hidden, uint32_t hc, uint32_t num_tokens) {
    if (blockIdx.x >= num_tokens) return;
    const uint32_t t   = blockIdx.x;
    const uint32_t n8  = hidden >> 3;
    const uint4*   src = reinterpret_cast<const uint4*>(table + uint64_t(uint32_t(ids[t])) * hidden);
    uint4*         dx  = reinterpret_cast<uint4*>(x_out + uint64_t(t) * hidden);
    uint4*         dh  = reinterpret_cast<uint4*>(h_out + uint64_t(t) * hc * hidden);
    for (uint32_t c = threadIdx.x; c < n8; c += 256u) {
        const uint4 v = src[c];
        dx[c]         = v;
        if constexpr (kEnter) {
            for (uint32_t s = 0u; s < hc; ++s) dh[uint64_t(s) * n8 + c] = v;
        }
    }
}

Status embed_rows_impl(HipStream& stream, const DeviceView& table, const DeviceView& ids, const DeviceView& x_out,
                       const DeviceView* h_out, uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    if (num_tokens == 0u) return Status::Ok();
    if ((hidden & 7u) != 0u) return bad("embed hidden % 8 != 0");
    if (!fits(ids, uint64_t(num_tokens) * 4u)) return bad("embed ids too small");
    if (!fits(x_out, uint64_t(num_tokens) * hidden * 2u)) return bad("embed x_out too small");
    if (table.dev_ptr == nullptr) return bad("embed table null");
    const bool aligned = ((reinterpret_cast<uintptr_t>(table.dev_ptr) | reinterpret_cast<uintptr_t>(x_out.dev_ptr)) & 15u) == 0u;
    if (!aligned) return bad("embed table / x_out must be 16 B aligned");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (h_out == nullptr) {
        hipLaunchKernelGGL(k_embed_rows<false>, dim3(detail::moe_grid_avoid_stall(1u, num_tokens, 8u)), dim3(256), 0, st,
                           static_cast<const uint16_t*>(table.dev_ptr), static_cast<const int32_t*>(ids.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), static_cast<uint16_t*>(nullptr), hidden, hc, num_tokens);
    } else {
        if (!fits(*h_out, uint64_t(num_tokens) * hc * hidden * 2u)) return bad("embed h_out too small");
        if ((reinterpret_cast<uintptr_t>(h_out->dev_ptr) & 15u) != 0u) return bad("embed h_out must be 16 B aligned");
        hipLaunchKernelGGL(k_embed_rows<true>, dim3(detail::moe_grid_avoid_stall(1u, num_tokens, 8u)), dim3(256), 0, st,
                           static_cast<const uint16_t*>(table.dev_ptr), static_cast<const int32_t*>(ids.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), static_cast<uint16_t*>(h_out->dev_ptr), hidden, hc, num_tokens);
    }
    return hip_err(hipGetLastError(), "launch_embed_rows");
}

} // namespace

void hc_set_t1_vec16_override_for_test(int mode) {
    g_hc_t1_vec16_override.store(mode, std::memory_order_relaxed);
}

void hc_set_x_mtile_override_for_test(int mode) {
    g_hc_x_mtile_override.store(mode, std::memory_order_relaxed);
}

void hc_set_bm64_override_for_test(int mode) {
    g_hc_bm64_override.store(mode, std::memory_order_relaxed);
}

void hc_set_i8_wmma_hilo_override_for_test(int mode) {
    g_hc_i8_wmma_hilo_override.store(mode, std::memory_order_relaxed);
}

Status launch_embed_gather(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                           const DeviceView& x_out, uint32_t num_tokens, uint32_t hidden) {
    return embed_rows_impl(stream, table, token_ids, x_out, nullptr, num_tokens, hidden, 0u);
}

Status launch_hc_enter_embed(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                             const DeviceView& x_out, const DeviceView& h_out, uint32_t num_tokens, uint32_t hidden,
                             uint32_t hc) {
    return embed_rows_impl(stream, table, token_ids, x_out, &h_out, num_tokens, hidden, hc);
}

Status launch_hc_enter(HipStream& stream, const DeviceView& x, const DeviceView& h, uint32_t num_tokens,
                       uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(x, uint64_t(num_tokens) * hidden * 2u) || !fits(h, n * 2u)) return bad("enter x/h too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_hc_enter, dim3(elementwise_blocks(n)), dim3(256), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<uint16_t*>(h.dev_ptr),
                       num_tokens, hidden, hc);
    return hip_err(hipGetLastError(), "launch_hc_enter");
}

Status launch_hc_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                      const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse(stream, w, h, x_out, &inj_out, workspace, num_tokens, eps);
}

Status launch_hc_mixer(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                       const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse(stream, w, h, x_out, nullptr, workspace, num_tokens, eps);
}

Status launch_hc_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                        const DeviceView& x_out, const DeviceView& inj_out, const DeviceView& workspace,
                        uint32_t num_tokens, float eps) {
    return hc_collapse_f(stream, blt, w, h, x_out, &inj_out, workspace, num_tokens, eps);
}

Status launch_hc_mixer_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                         const DeviceView& x_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse_f(stream, blt, w, h, x_out, nullptr, workspace, num_tokens, eps);
}

Status launch_hc_quantize_i8(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_i8,
                             const DeviceView& w_scale_f32, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    if ((cols & 7u) != 0u) return bad("hc_quantize_i8: cols must be multiple of 8");
    const uint64_t n = uint64_t(rows) * cols;
    if (!fits(w_bf16, n * 2u) || !aligned16(w_bf16)) return bad("hc_quantize_i8: w_bf16 too small / unaligned");
    if (!fits(w_i8, n) || !aligned8(w_i8)) return bad("hc_quantize_i8: w_i8 too small / unaligned");
    if (!fits(w_scale_f32, uint64_t(rows) * 4u)) return bad("hc_quantize_i8: w_scale too small");
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = detail::moe_grid_avoid_stall(1u, (rows + kWaves - 1u) / kWaves, kWaves);
    hipLaunchKernelGGL(k_hc_quantize_i8, dim3(gx), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<int8_t*>(w_i8.dev_ptr),
                       static_cast<float*>(w_scale_f32.dev_ptr),
                       rows, cols);
    return hip_err(hipGetLastError(), "launch_hc_quantize_i8");
}

Status launch_hc_write(HipStream& stream, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                       const DeviceView& inj, uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(h, n * 2u)) return bad("write h too small");
    if (!fits(y, uint64_t(num_tokens) * hidden * q4_dtype_bytes(y_dtype))) return bad("write y too small");
    if (!fits(inj, uint64_t(num_tokens) * hc * 4u)) return bad("write inj too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (hc == 4u && (hidden & 7u) == 0u && num_tokens <= 65535u && aligned16(h) && aligned16(y) && aligned16(inj)) {
        const uint32_t gx = (hidden / 8u + 255u) / 256u;
        const uint32_t gy = detail::moe_grid_avoid_stall(gx, num_tokens, 8u);
        if (y_dtype == Q4DType::BF16) {
            hipLaunchKernelGGL((k_hc_write_vec8<true>), dim3(gx, gy), dim3(256), 0, st,
                               static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                               static_cast<const float*>(inj.dev_ptr), num_tokens, hidden);
        } else {
            hipLaunchKernelGGL((k_hc_write_vec8<false>), dim3(gx, gy), dim3(256), 0, st,
                               static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                               static_cast<const float*>(inj.dev_ptr), num_tokens, hidden);
        }
        return hip_err(hipGetLastError(), "launch_hc_write");
    }
    if (y_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_hc_write<true>), dim3(elementwise_blocks(n)), dim3(256), 0, st,
                           static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                           static_cast<const float*>(inj.dev_ptr), num_tokens, hidden, hc);
    } else {
        hipLaunchKernelGGL((k_hc_write<false>), dim3(elementwise_blocks(n)), dim3(256), 0, st,
                           static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                           static_cast<const float*>(inj.dev_ptr), num_tokens, hidden, hc);
    }
    return hip_err(hipGetLastError(), "launch_hc_write");
}

} // namespace magneto::qwen4
