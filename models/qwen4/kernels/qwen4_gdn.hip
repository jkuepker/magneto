// models/qwen4/kernels/qwen4_gdn.hip — Qwen4 Gated DeltaNet (`linear_attention`, §3.5), gfx1201 wave32.
//
//   k_gdn_conv        : causal depthwise conv1d (K = 4) + SiLU over Q|K|V channels, per-slot conv history
//                       (one thread per (sequence, channel), rolling window in named registers).
//   k_gdn_qk_norm     : repeat_interleave(Q, K) + FP32 L2-norm + q * 1/sqrt(128), beta = sigmoid(b),
//                       g = -exp(A_log) * softplus(a + dt_bias).
//   k_gdn_recurrent   : exact FP32 delta-rule step (decode / verify, rows_exact); one wave per (seq, v-head, v-tile).
//   k_gdn_chunk64_ref : single-pass chunk-64 WY prefill reference (torch_chunk_gated_delta_rule), FP32 throughout.
//   The parallel two-pass chunk-64 prefill (k_gdn_chunk_prep / k_gdn_chunk_scan, BF16 hi/lo WMMA) is the Class F
//   path and lives in the fast-math TU qwen4_gdn_wmma.hip; this TU stays IEEE-strict.
//
// State discipline (PRIV = 0, LDS-only barriers): the recurrent kernel runs one wave per
// (sequence, v-head, 32-column v tile). Lane l OWNS column v = 32 * tile + l of S [128(k), 128(v)]: its
// column lives in LDS (`Ss[k][l]`). State is read from the input record once and written to output records only by
// its owner, so no global memory is ever exchanged between lanes. Values shared across lanes (q/k rows,
// the 64x64 A tile, cumulative gates) go through LDS behind `q4_lds_barrier()` (no global_inv).
//
// Chunk form used (algebraically identical to §3.5, avoids materializing U / W [64 x 128]):
//   v' = U - W S = A (v_beta - (k_beta * e^G) S)       (A = (I - L)^-1 by forward substitution)
//   o  = (q * e^G) S + P v',   P = (q k^T) * D (lower incl. diagonal)
//   S  = S e^{G_last} + (k * e^{G_last - G})^T v'
// Only differences of the within-chunk cumulative log-decay G are exponentiated (never e^{-G}).
// A tail chunk of n < 64 tokens is processed with n rows, which is exactly the zero-padding semantics
// (padded g = k = v = beta = 0 contribute nothing and leave G_last unchanged).

#include "qwen4_gdn_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::bf_pack2;
using kernels::f2bf_rne;
using kernels::wave32_sum;

constexpr uint32_t kD         = kQ4GdnHeadDim;  // 128
constexpr uint32_t kC         = kQ4GdnChunk;    // 64
constexpr uint32_t kConvChunk = 32u;            // parallel conv1d prefill chunk (>= 3)
constexpr uint32_t kVTile     = 32u;            // v columns per wave
constexpr float    kInvSqrtD  = 0.0883883476483184405f;  // 1 / sqrt(128), correctly rounded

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
__device__ __forceinline__ float softplus_f32(float v) { return (v > 20.0f) ? v : log1pf(expf(v)); }

// [T, nv] scalar index and [T, nv, 128] row base of chunk-relative row i (chunk starts at token tc).
__device__ __forceinline__ uint64_t ri(uint32_t tc, uint32_t i, uint32_t nv, uint32_t h) {
    return uint64_t(tc + i) * nv + h;
}
__device__ __forceinline__ uint64_t rb(uint32_t tc, uint32_t i, uint32_t nv, uint32_t h) {
    return ri(tc, i, nv, h) * kD;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    float p = a.x * b.x;
    p = fmaf(a.y, b.y, p);
    p = fmaf(a.z, b.z, p);
    p = fmaf(a.w, b.w, p);
    return p;
}

// ---------------------------------------------------------------------------------------------------------
// Conv1d K=4 + SiLU. grid (ceil(C / 256), num_seqs), block 256: thread -> channel c of sequence s.
// Records: BF16 [3, C] = the last three raw inputs, oldest first.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_gdn_conv(const uint16_t* __restrict__ qkv_raw,
                                                  const uint16_t* __restrict__ conv_w,
                                                  uint16_t* state, uint64_t rec_elems,
                                                  const int32_t* __restrict__ cu_seqlens,
                                                  const int32_t* __restrict__ seq_in,
                                                  const int32_t* __restrict__ tok_out,
                                                  uint16_t* __restrict__ conv_out, uint32_t C) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C) return;
    const int32_t t0  = cu_seqlens[s];
    const int32_t t1  = cu_seqlens[s + 1u];
    const int32_t rin = seq_in[s];

    uint16_t h0 = 0u, h1 = 0u, h2 = 0u;  // oldest .. newest
    if (rin >= 0) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems;
        h0 = sp[c];
        h1 = sp[C + c];
        h2 = sp[2u * C + c];
    }
    const float w0 = bf2f(conv_w[uint64_t(c) * 4u + 0u]);
    const float w1 = bf2f(conv_w[uint64_t(c) * 4u + 1u]);
    const float w2 = bf2f(conv_w[uint64_t(c) * 4u + 2u]);
    const float w3 = bf2f(conv_w[uint64_t(c) * 4u + 3u]);

    for (int32_t t = t0; t < t1; ++t) {
        const uint16_t xr = qkv_raw[uint64_t(t) * C + c];
        float a = w0 * bf2f(h0);
        a = fmaf(w1, bf2f(h1), a);
        a = fmaf(w2, bf2f(h2), a);
        a = fmaf(w3, bf2f(xr), a);
        conv_out[uint64_t(t) * C + c] = f2bf_rne(silu_f32(a));
        h0 = h1;
        h1 = h2;
        h2 = xr;
        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            uint16_t* op = state + uint64_t(ro) * rec_elems;
            op[c]          = h0;
            op[C + c]      = h1;
            op[2u * C + c] = h2;
        }
    }
}

__device__ __forceinline__ uint32_t conv2_step(uint32_t h0w, uint32_t h1w, uint32_t h2w, uint32_t xrw,
                                               uint32_t w01_a, uint32_t w23_a, uint32_t w01_b, uint32_t w23_b) {
    float a0 = bf_lo(w01_a) * bf_lo(h0w);
    a0 = fmaf(bf_hi(w01_a), bf_lo(h1w), a0);
    a0 = fmaf(bf_lo(w23_a), bf_lo(h2w), a0);
    a0 = fmaf(bf_hi(w23_a), bf_lo(xrw), a0);

    float a1 = bf_lo(w01_b) * bf_hi(h0w);
    a1 = fmaf(bf_hi(w01_b), bf_hi(h1w), a1);
    a1 = fmaf(bf_lo(w23_b), bf_hi(h2w), a1);
    a1 = fmaf(bf_hi(w23_b), bf_hi(xrw), a1);

    return bf_pack2(silu_f32(a0), silu_f32(a1));
}

// Vectorized 8-channel/thread k_gdn_conv fast path ((C & 7) == 0 and all pointers/state-stride 16 B aligned).
// Bit-identical to k_gdn_conv (exact per-channel scalar FMA + SiLU + BF16 RNE order).
__global__ __launch_bounds__(64) void k_gdn_conv_vec8(const uint16_t* __restrict__ qkv_raw,
                                                      const uint16_t* __restrict__ conv_w,
                                                      uint16_t* state, uint64_t rec_elems,
                                                      const int32_t* __restrict__ cu_seqlens,
                                                      const int32_t* __restrict__ seq_in,
                                                      const int32_t* __restrict__ tok_out,
                                                      uint16_t* __restrict__ conv_out, uint32_t C) {
    const uint32_t c = (blockIdx.x * 64u + threadIdx.x) * 8u;
    const uint32_t s = blockIdx.y;
    if (c >= C) return;
    const int32_t t0 = cu_seqlens[s];
    const int32_t t1 = cu_seqlens[s + 1u];
    if (t0 >= t1) return;
    const int32_t rin = seq_in[s];

    uint4 h0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h1 = h0;
    uint4 h2 = h0;
    if (rin >= 0) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems + c;
        h0 = *reinterpret_cast<const uint4*>(sp);
        h1 = *reinterpret_cast<const uint4*>(sp + C);
        h2 = *reinterpret_cast<const uint4*>(sp + 2u * C);
    }
    const uint16_t* wp  = conv_w + uint64_t(c) * 4u;
    const uint4     cw0 = *reinterpret_cast<const uint4*>(wp);
    const uint4     cw1 = *reinterpret_cast<const uint4*>(wp + 8u);
    const uint4     cw2 = *reinterpret_cast<const uint4*>(wp + 16u);
    const uint4     cw3 = *reinterpret_cast<const uint4*>(wp + 24u);

    for (int32_t t = t0; t < t1; ++t) {
        const uint4 xr  = *reinterpret_cast<const uint4*>(qkv_raw + uint64_t(t) * C + c);
        const uint4 out = make_uint4(
            conv2_step(h0.x, h1.x, h2.x, xr.x, cw0.x, cw0.y, cw0.z, cw0.w),
            conv2_step(h0.y, h1.y, h2.y, xr.y, cw1.x, cw1.y, cw1.z, cw1.w),
            conv2_step(h0.z, h1.z, h2.z, xr.z, cw2.x, cw2.y, cw2.z, cw2.w),
            conv2_step(h0.w, h1.w, h2.w, xr.w, cw3.x, cw3.y, cw3.z, cw3.w));
        *reinterpret_cast<uint4*>(conv_out + uint64_t(t) * C + c) = out;
        h0 = h1;
        h1 = h2;
        h2 = xr;
        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            uint16_t* op = state + uint64_t(ro) * rec_elems + c;
            *reinterpret_cast<uint4*>(op)          = h0;
            *reinterpret_cast<uint4*>(op + C)      = h1;
            *reinterpret_cast<uint4*>(op + 2u * C) = h2;
        }
    }
}

__device__ __forceinline__ bool locate_conv_chunk(const int32_t* __restrict__ cu, uint32_t num_seqs, uint32_t g,
                                                  int32_t& s_out, int32_t& t0_out, int32_t& c0_out, int32_t& c1_out) {
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  t0  = cu[s];
        const int32_t  t1  = cu[s + 1u];
        const uint32_t len = t1 > t0 ? static_cast<uint32_t>(t1 - t0) : 0u;
        const uint32_t cs  = (len + kConvChunk - 1u) / kConvChunk;
        if (g < acc + cs) {
            const int32_t c0 = t0 + static_cast<int32_t>((g - acc) * kConvChunk);
            const int32_t c1 = (c0 + static_cast<int32_t>(kConvChunk) < t1) ? (c0 + static_cast<int32_t>(kConvChunk)) : t1;
            s_out  = static_cast<int32_t>(s);
            t0_out = t0;
            c0_out = c0;
            c1_out = c1;
            return true;
        }
        acc += cs;
    }
    return false;
}

// Pass 1 (prefill): read-only on conv_state + qkv_raw, chunk-parallel across time (bit-identical to k_gdn_conv).
__global__ __launch_bounds__(256) void k_gdn_conv_parallel(const uint16_t* __restrict__ qkv_raw,
                                                           const uint16_t* __restrict__ conv_w,
                                                           const uint16_t* __restrict__ state, uint64_t rec_elems,
                                                           const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                           const int32_t* __restrict__ seq_in,
                                                           uint16_t* __restrict__ conv_out, uint32_t C) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    int32_t s = 0, t0 = 0, c0 = 0, c1 = 0;
    if (!locate_conv_chunk(cu_seqlens, num_seqs, blockIdx.y, s, t0, c0, c1)) return;

    uint16_t h0 = 0u, h1 = 0u, h2 = 0u;
    if (c0 == t0) {
        const int32_t rin = seq_in[s];
        if (rin >= 0) {
            const uint16_t* sp = state + uint64_t(rin) * rec_elems;
            h0 = sp[c];
            h1 = sp[C + c];
            h2 = sp[2u * C + c];
        }
    } else {
        // c0 - t0 >= kConvChunk (32) >= 3
        h0 = qkv_raw[uint64_t(c0 - 3) * C + c];
        h1 = qkv_raw[uint64_t(c0 - 2) * C + c];
        h2 = qkv_raw[uint64_t(c0 - 1) * C + c];
    }
    const float w0 = bf2f(conv_w[uint64_t(c) * 4u + 0u]);
    const float w1 = bf2f(conv_w[uint64_t(c) * 4u + 1u]);
    const float w2 = bf2f(conv_w[uint64_t(c) * 4u + 2u]);
    const float w3 = bf2f(conv_w[uint64_t(c) * 4u + 3u]);

    for (int32_t t = c0; t < c1; ++t) {
        const uint16_t xr = qkv_raw[uint64_t(t) * C + c];
        float a = w0 * bf2f(h0);
        a = fmaf(w1, bf2f(h1), a);
        a = fmaf(w2, bf2f(h2), a);
        a = fmaf(w3, bf2f(xr), a);
        conv_out[uint64_t(t) * C + c] = f2bf_rne(silu_f32(a));
        h0 = h1;
        h1 = h2;
        h2 = xr;
    }
}

// Pass 2 (prefill): persist trailing conv state only for chunks containing a tok_out[t] >= 0 (race-free).
__global__ __launch_bounds__(256) void k_gdn_conv_state_update(const uint16_t* __restrict__ qkv_raw,
                                                               uint16_t* state, uint64_t rec_elems,
                                                               const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                               const int32_t* __restrict__ seq_in,
                                                               const int32_t* __restrict__ tok_out, uint32_t C) {
    int32_t s = 0, t0 = 0, c0 = 0, c1 = 0;
    if (!locate_conv_chunk(cu_seqlens, num_seqs, blockIdx.y, s, t0, c0, c1)) return;
    const uint32_t lane    = threadIdx.x & 31u;
    const int32_t  t_chk   = c0 + static_cast<int32_t>(lane);
    const bool     has_out = __any((t_chk < c1) && (tok_out[t_chk] >= 0)) != 0;
    if (!has_out) return;  // wave-uniform across all 8 waves
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;

    uint16_t h0 = 0u, h1 = 0u, h2 = 0u;
    if (c0 == t0) {
        const int32_t rin = seq_in[s];
        if (rin >= 0) {
            const uint16_t* sp = state + uint64_t(rin) * rec_elems;
            h0 = sp[c];
            h1 = sp[C + c];
            h2 = sp[2u * C + c];
        }
    } else {
        h0 = qkv_raw[uint64_t(c0 - 3) * C + c];
        h1 = qkv_raw[uint64_t(c0 - 2) * C + c];
        h2 = qkv_raw[uint64_t(c0 - 1) * C + c];
    }
    for (int32_t t = c0; t < c1; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = qkv_raw[uint64_t(t) * C + c];
        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            uint16_t* op = state + uint64_t(ro) * rec_elems;
            op[c]          = h0;
            op[C + c]      = h1;
            op[2u * C + c] = h2;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Q/K L2-norm + beta/g. grid (ceil(nv / 8), T), block 256: wave -> (t, v-head h); lane owns dims 4l..4l+3.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_gdn_qk_norm(const uint16_t* __restrict__ conv_out,
                                                     const uint16_t* __restrict__ a_raw,
                                                     const uint16_t* __restrict__ b_raw,
                                                     const uint16_t* __restrict__ A_log,
                                                     const uint16_t* __restrict__ dt_bias,
                                                     float* __restrict__ q_out, float* __restrict__ k_out,
                                                     float* __restrict__ v_out, float* __restrict__ beta_out,
                                                     float* __restrict__ g_out, uint32_t nk, uint32_t nv) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (h >= nv) return;
    const uint32_t  C   = (2u * nk + nv) * kD;
    const uint32_t  hk  = h / (nv / nk);  // repeat_interleave: v-head h reads q/k head h / ratio
    const uint16_t* row = conv_out + uint64_t(t) * C;
    const uint2 qv = *reinterpret_cast<const uint2*>(row + hk * kD + lane * 4u);
    const uint2 kv = *reinterpret_cast<const uint2*>(row + nk * kD + hk * kD + lane * 4u);
    const uint2 vv = *reinterpret_cast<const uint2*>(row + 2u * nk * kD + h * kD + lane * 4u);
    const float4 q = make_float4(bf_lo(qv.x), bf_hi(qv.x), bf_lo(qv.y), bf_hi(qv.y));
    const float4 k = make_float4(bf_lo(kv.x), bf_hi(kv.x), bf_lo(kv.y), bf_hi(kv.y));
    const float4 v = make_float4(bf_lo(vv.x), bf_hi(vv.x), bf_lo(vv.y), bf_hi(vv.y));
    const float rq = 1.0f / sqrtf(wave32_sum(dot4(q, q)) + 1e-6f);
    const float rk = 1.0f / sqrtf(wave32_sum(dot4(k, k)) + 1e-6f);
    const uint64_t o = (uint64_t(t) * nv + h) * kD + lane * 4u;
    *reinterpret_cast<float4*>(q_out + o) =
        make_float4((q.x * rq) * kInvSqrtD, (q.y * rq) * kInvSqrtD, (q.z * rq) * kInvSqrtD, (q.w * rq) * kInvSqrtD);
    *reinterpret_cast<float4*>(k_out + o) = make_float4(k.x * rk, k.y * rk, k.z * rk, k.w * rk);
    *reinterpret_cast<float4*>(v_out + o) = v;
    if (lane == 0u) {
        const uint64_t th = uint64_t(t) * nv + h;
        beta_out[th] = sigmoid_f32(bf2f(b_raw[th]));
        g_out[th]    = -expf(bf2f(A_log[h])) * softplus_f32(bf2f(a_raw[th]) + bf2f(dt_bias[h]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Exact recurrent step. grid (nv [+ pad], num_seqs), block 256 (8 waves): (head h) of sequence s.
// Lane owns 4 contiguous v columns (v4 = 4 * lane, 16 B float4 coalesced state + v + 8 B uint2 o).
// Wave w owns 16 k rows (k0 = 16 * w .. +15) in register-resident float4 s[16] (0 state LDS, 9 KB LDS total).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_gdn_recurrent(const float* __restrict__ q, const float* __restrict__ k,
                                                      const float* __restrict__ v, const float* __restrict__ beta,
                                                      const float* __restrict__ g, float* state, uint64_t rec_f32,
                                                      const int32_t* __restrict__ cu_seqlens,
                                                      const int32_t* __restrict__ seq_in,
                                                      const int32_t* __restrict__ tok_out,
                                                      uint16_t* __restrict__ o, uint32_t nv) {
    alignas(16) __shared__ float qs[kD];
    alignas(16) __shared__ float ks[kD];
    alignas(16) __shared__ float red_k[8u][kD];
    alignas(16) __shared__ float red_o[8u][kD];

    const uint32_t h = blockIdx.x;
    if (h >= nv) return;  // block-uniform (stall-avoidance padding), before any barrier
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k0   = wave * 16u;
    const uint32_t v4   = lane * 4u;
    const uint32_t s_id = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s_id];
    const int32_t  t1   = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;  // block-uniform, before any barrier
    const int32_t  rin  = seq_in[s_id];
    const uint64_t hoff = uint64_t(h) * kD * kD;

    float4 s[16];
    if (rin >= 0) {
        const float* sp = state + uint64_t(rin) * rec_f32 + hoff + v4;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int32_t t = t0; t < t1; ++t) {
        const uint64_t th = uint64_t(t) * nv + h;
        const uint64_t hb = th * kD;
        // Overlap q/k coalesced float4 LDS staging + ro/g/beta/v loads + expf(g) with state loads / barrier.
        if (wave == 0u) {
            *reinterpret_cast<float4*>(&qs[v4]) = *reinterpret_cast<const float4*>(q + hb + v4);
        } else if (wave == 1u) {
            *reinterpret_cast<float4*>(&ks[v4]) = *reinterpret_cast<const float4*>(k + hb + v4);
        }
        const int32_t ro = tok_out[t];
        const float   eg = expf(g[th]);
        const float   bt = beta[th];
        const float4  vt = *reinterpret_cast<const float4*>(v + hb + v4);
        q4_lds_barrier();  // qs / ks visible (and wave 0 finished reading previous step's red_o)

        float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s[i].x *= eg;
            s[i].y *= eg;
            s[i].z *= eg;
            s[i].w *= eg;
            const float kv = ks[k0 + i];
            kvm_w.x = fmaf(s[i].x, kv, kvm_w.x);
            kvm_w.y = fmaf(s[i].y, kv, kvm_w.y);
            kvm_w.z = fmaf(s[i].z, kv, kvm_w.z);
            kvm_w.w = fmaf(s[i].w, kv, kvm_w.w);
        }
        *reinterpret_cast<float4*>(&red_k[wave][v4]) = kvm_w;
        q4_lds_barrier();  // all 8 wave kvm partials in red_k

        float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float4 r4 = *reinterpret_cast<const float4*>(&red_k[w][v4]);
            kvm.x += r4.x;
            kvm.y += r4.y;
            kvm.z += r4.z;
            kvm.w += r4.w;
        }
        const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                         (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);

        float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float kv = ks[k0 + i];
            const float qv = qs[k0 + i];
            s[i].x = fmaf(kv, delta.x, s[i].x);
            s[i].y = fmaf(kv, delta.y, s[i].y);
            s[i].z = fmaf(kv, delta.z, s[i].z);
            s[i].w = fmaf(kv, delta.w, s[i].w);
            oacc_w.x = fmaf(s[i].x, qv, oacc_w.x);
            oacc_w.y = fmaf(s[i].y, qv, oacc_w.y);
            oacc_w.z = fmaf(s[i].z, qv, oacc_w.z);
            oacc_w.w = fmaf(s[i].w, qv, oacc_w.w);
        }

        // Stage red_o before global state stores so stores overlap with the LDS barrier + wave-0 reduction.
        *reinterpret_cast<float4*>(&red_o[wave][v4]) = oacc_w;
        if (ro >= 0) {
            float* dp = state + uint64_t(ro) * rec_f32 + hoff + v4;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
            }
        }
        q4_lds_barrier();  // all 8 wave oacc partials in red_o; qs/ks dead until next iteration

        if (wave == 0u) {
            float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float4 r4 = *reinterpret_cast<const float4*>(&red_o[w][v4]);
                oacc.x += r4.x;
                oacc.y += r4.y;
                oacc.z += r4.z;
                oacc.w += r4.w;
            }
            const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
            const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
            *reinterpret_cast<uint2*>(o + hb + v4) = make_uint2(p0, p1);
        }
    }
}

__device__ __forceinline__ float gdn_conv4_eval_f32(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t xr,
                                                    const uint16_t* cw) {
    float a = bf2f(cw[0]) * bf2f(h0);
    a = fmaf(bf2f(cw[1]), bf2f(h1), a);
    a = fmaf(bf2f(cw[2]), bf2f(h2), a);
    a = fmaf(bf2f(cw[3]), bf2f(xr), a);
    return bf2f(f2bf_rne(silu_f32(a)));
}

template <bool kVec8>
__device__ __forceinline__ void gdn_conv_chan4(const uint16_t* __restrict__ qkv_row,
                                               const uint16_t* __restrict__ conv_w,
                                               const uint16_t* __restrict__ state_base,
                                               uint64_t conv_rec_elems,
                                               int32_t rin,
                                               uint32_t ch0,
                                               uint32_t C,
                                               float4& out_f,
                                               uint16_t (&nxt_h0)[4],
                                               uint16_t (&nxt_h1)[4],
                                               uint16_t (&nxt_h2)[4]) {
    uint16_t h0[4]{}, h1[4]{}, h2[4]{}, xr[4]{};
    if (kVec8) {
        if (rin >= 0) {
            const uint16_t* sp = state_base + uint64_t(rin) * conv_rec_elems + ch0;
            const uint2 u0 = *reinterpret_cast<const uint2*>(sp);
            const uint2 u1 = *reinterpret_cast<const uint2*>(sp + C);
            const uint2 u2 = *reinterpret_cast<const uint2*>(sp + 2u * C);
            h0[0] = uint16_t(u0.x); h0[1] = uint16_t(u0.x >> 16); h0[2] = uint16_t(u0.y); h0[3] = uint16_t(u0.y >> 16);
            h1[0] = uint16_t(u1.x); h1[1] = uint16_t(u1.x >> 16); h1[2] = uint16_t(u1.y); h1[3] = uint16_t(u1.y >> 16);
            h2[0] = uint16_t(u2.x); h2[1] = uint16_t(u2.x >> 16); h2[2] = uint16_t(u2.y); h2[3] = uint16_t(u2.y >> 16);
        }
        const uint2 ux = *reinterpret_cast<const uint2*>(qkv_row + ch0);
        xr[0] = uint16_t(ux.x); xr[1] = uint16_t(ux.x >> 16); xr[2] = uint16_t(ux.y); xr[3] = uint16_t(ux.y >> 16);
    } else {
        if (rin >= 0) {
            const uint16_t* sp = state_base + uint64_t(rin) * conv_rec_elems + ch0;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                h0[j] = sp[j];
                h1[j] = sp[C + j];
                h2[j] = sp[2u * C + j];
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) xr[j] = qkv_row[ch0 + j];
    }
    const uint16_t* wp = conv_w + uint64_t(ch0) * 4u;
    out_f.x = gdn_conv4_eval_f32(h0[0], h1[0], h2[0], xr[0], wp + 0u);
    out_f.y = gdn_conv4_eval_f32(h0[1], h1[1], h2[1], xr[1], wp + 4u);
    out_f.z = gdn_conv4_eval_f32(h0[2], h1[2], h2[2], xr[2], wp + 8u);
    out_f.w = gdn_conv4_eval_f32(h0[3], h1[3], h2[3], xr[3], wp + 12u);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        nxt_h0[j] = h1[j];
        nxt_h1[j] = h2[j];
        nxt_h2[j] = xr[j];
    }
}

template <bool kVec8>
__device__ __forceinline__ void gdn_conv_write4(uint16_t* __restrict__ state_base,
                                                uint64_t conv_rec_elems,
                                                int32_t ro,
                                                uint32_t ch0,
                                                uint32_t C,
                                                const uint16_t (&h0)[4],
                                                const uint16_t (&h1)[4],
                                                const uint16_t (&h2)[4]) {
    uint16_t* op = state_base + uint64_t(ro) * conv_rec_elems + ch0;
    if (kVec8) {
        *reinterpret_cast<uint2*>(op) =
            make_uint2(uint32_t(h0[0]) | (uint32_t(h0[1]) << 16), uint32_t(h0[2]) | (uint32_t(h0[3]) << 16));
        *reinterpret_cast<uint2*>(op + C) =
            make_uint2(uint32_t(h1[0]) | (uint32_t(h1[1]) << 16), uint32_t(h1[2]) | (uint32_t(h1[3]) << 16));
        *reinterpret_cast<uint2*>(op + 2u * C) =
            make_uint2(uint32_t(h2[0]) | (uint32_t(h2[1]) << 16), uint32_t(h2[2]) | (uint32_t(h2[3]) << 16));
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            op[j]          = h0[j];
            op[C + j]      = h1[j];
            op[2u * C + j] = h2[j];
        }
    }
}

// Fused 1-launch GDN T=1/seq decode: grid (nk [+ pad], num_seqs), block 256.
// Zero intermediate buffers, zero conv-state race across v-heads (even when rin == ro), 0-bit-diff vs
// launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step.
template <bool kVec8>
__global__ __launch_bounds__(256)
void k_gdn_fused_t1_step(const uint16_t* __restrict__ qkv_raw,
                         const uint16_t* __restrict__ a_raw,
                         const uint16_t* __restrict__ b_raw,
                         const uint16_t* __restrict__ conv_w,
                         const uint16_t* __restrict__ A_log,
                         const uint16_t* __restrict__ dt_bias,
                         uint16_t* __restrict__ conv_state,
                         uint64_t conv_rec_elems,
                         float* __restrict__ gdn_state,
                         uint64_t rec_f32,
                         const int32_t* __restrict__ cu_seqlens,
                         const int32_t* __restrict__ seq_in,
                         const int32_t* __restrict__ tok_out,
                         uint16_t* __restrict__ o,
                         uint32_t nk,
                         uint32_t nv) {
    alignas(16) __shared__ float qs[kD];
    alignas(16) __shared__ float ks[kD];
    alignas(16) __shared__ float vs[kD];
    alignas(16) __shared__ float red_k[8u][kD];
    alignas(16) __shared__ float red_o[8u][kD];

    const uint32_t hk = blockIdx.x;
    if (hk >= nk) return;
    const uint32_t s_id = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s_id];
    const int32_t  t1   = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t k0    = wave * 16u;
    const uint32_t v4    = lane * 4u;
    const uint32_t ratio = nv / nk;
    const uint32_t C     = (2u * nk + nv) * kD;

    const int32_t   rin     = seq_in[s_id];
    const int32_t   ro      = tok_out[t0];
    const uint16_t* qkv_row = qkv_raw + uint64_t(t0) * C;

    // Wave 0 computes Q[hk] conv + L2-norm -> qs[]; Wave 1 computes K[hk] conv + L2-norm -> ks[].
    // Disjoint Q / K conv channels mean rin == ro is 100% race-free.
    if (wave == 0u) {
        const uint32_t cq = hk * kD + v4;
        float4 qv;
        uint16_t nh0[4], nh1[4], nh2[4];
        gdn_conv_chan4<kVec8>(qkv_row, conv_w, conv_state, conv_rec_elems, rin, cq, C, qv, nh0, nh1, nh2);
        if (ro >= 0) gdn_conv_write4<kVec8>(conv_state, conv_rec_elems, ro, cq, C, nh0, nh1, nh2);
        const float rq = 1.0f / sqrtf(wave32_sum(dot4(qv, qv)) + 1e-6f);
        *reinterpret_cast<float4*>(&qs[v4]) =
            make_float4((qv.x * rq) * kInvSqrtD, (qv.y * rq) * kInvSqrtD, (qv.z * rq) * kInvSqrtD, (qv.w * rq) * kInvSqrtD);
    } else if (wave == 1u) {
        const uint32_t ck = (nk + hk) * kD + v4;
        float4 kv;
        uint16_t nh0[4], nh1[4], nh2[4];
        gdn_conv_chan4<kVec8>(qkv_row, conv_w, conv_state, conv_rec_elems, rin, ck, C, kv, nh0, nh1, nh2);
        if (ro >= 0) gdn_conv_write4<kVec8>(conv_state, conv_rec_elems, ro, ck, C, nh0, nh1, nh2);
        const float rk = 1.0f / sqrtf(wave32_sum(dot4(kv, kv)) + 1e-6f);
        *reinterpret_cast<float4*>(&ks[v4]) = make_float4(kv.x * rk, kv.y * rk, kv.z * rk, kv.w * rk);
    }
    q4_lds_barrier();

    for (uint32_t rh = 0u; rh < ratio; ++rh) {
        const uint32_t hv   = hk * ratio + rh;
        const uint32_t cv   = (2u * nk + hv) * kD + v4;
        const uint64_t hoff = uint64_t(hv) * kD * kD;
        const uint64_t th   = uint64_t(t0) * nv + hv;
        const uint64_t hb   = th * kD;

        // Only Wave 0 reads & updates conv_state[V[hv]] in program order -> 100% race-free even when rin == ro.
        if (wave == 0u) {
            float4 vt0;
            uint16_t vh0[4], vh1[4], vh2[4];
            gdn_conv_chan4<kVec8>(qkv_row, conv_w, conv_state, conv_rec_elems, rin, cv, C, vt0, vh0, vh1, vh2);
            if (ro >= 0) gdn_conv_write4<kVec8>(conv_state, conv_rec_elems, ro, cv, C, vh0, vh1, vh2);
            *reinterpret_cast<float4*>(&vs[v4]) = vt0;
        }

        float4 s[16];
        if (rin >= 0) {
            const float* sp = gdn_state + uint64_t(rin) * rec_f32 + hoff + v4;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        const float bt = sigmoid_f32(bf2f(b_raw[th]));
        const float eg = expf(-expf(bf2f(A_log[hv])) * softplus_f32(bf2f(a_raw[th]) + bf2f(dt_bias[hv])));

        float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s[i].x *= eg;
            s[i].y *= eg;
            s[i].z *= eg;
            s[i].w *= eg;
            const float kv = ks[k0 + i];
            kvm_w.x = fmaf(s[i].x, kv, kvm_w.x);
            kvm_w.y = fmaf(s[i].y, kv, kvm_w.y);
            kvm_w.z = fmaf(s[i].z, kv, kvm_w.z);
            kvm_w.w = fmaf(s[i].w, kv, kvm_w.w);
        }
        *reinterpret_cast<float4*>(&red_k[wave][v4]) = kvm_w;
        q4_lds_barrier();

        const float4 vt = *reinterpret_cast<const float4*>(&vs[v4]);
        float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float4 r4 = *reinterpret_cast<const float4*>(&red_k[w][v4]);
            kvm.x += r4.x;
            kvm.y += r4.y;
            kvm.z += r4.z;
            kvm.w += r4.w;
        }
        const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                         (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);

        float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float kv = ks[k0 + i];
            const float qv = qs[k0 + i];
            s[i].x = fmaf(kv, delta.x, s[i].x);
            s[i].y = fmaf(kv, delta.y, s[i].y);
            s[i].z = fmaf(kv, delta.z, s[i].z);
            s[i].w = fmaf(kv, delta.w, s[i].w);
            oacc_w.x = fmaf(s[i].x, qv, oacc_w.x);
            oacc_w.y = fmaf(s[i].y, qv, oacc_w.y);
            oacc_w.z = fmaf(s[i].z, qv, oacc_w.z);
            oacc_w.w = fmaf(s[i].w, qv, oacc_w.w);
        }
        *reinterpret_cast<float4*>(&red_o[wave][v4]) = oacc_w;
        if (ro >= 0) {
            float* dp = gdn_state + uint64_t(ro) * rec_f32 + hoff + v4;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
            }
        }
        q4_lds_barrier();

        if (wave == 0u) {
            float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float4 r4 = *reinterpret_cast<const float4*>(&red_o[w][v4]);
                oacc.x += r4.x;
                oacc.y += r4.y;
                oacc.z += r4.z;
                oacc.w += r4.w;
            }
            const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
            const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
            *reinterpret_cast<uint2*>(o + hb + v4) = make_uint2(p0, p1);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Chunk-64 WY prefill REFERENCE (single pass; G0-Q oracle). grid (nv * 4, num_seqs), block 32. LDS ~41 KB.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(32) void k_gdn_chunk64_ref(const float* __restrict__ q, const float* __restrict__ k,
                                                    const float* __restrict__ v, const float* __restrict__ beta,
                                                    const float* __restrict__ g, float* state, uint64_t rec_f32,
                                                    const int32_t* __restrict__ cu_seqlens,
                                                    const int32_t* __restrict__ seq_in,
                                                    const int32_t* __restrict__ tok_out,
                                                    uint16_t* __restrict__ o, uint32_t nv) {
    __shared__ float Ss[kD * kVTile];  // S[:, tile] (lane-owned columns)
    __shared__ float Am[kC * kC];      // L -> A = (I - L)^-1 -> P
    __shared__ float Ys[kC * kVTile];  // Y -> v' (lane-owned columns)
    __shared__ float Gs[kC];           // cumulative log decay within the chunk
    __shared__ float Bs[kC];           // beta
    __shared__ float Es[kC];           // exp(G_last - G_i)

    const uint32_t lane = threadIdx.x;
    const uint32_t h    = blockIdx.x / (kD / kVTile);
    const uint32_t vcol = (blockIdx.x % (kD / kVTile)) * kVTile + lane;
    const uint32_t s    = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s];
    const int32_t  t1   = cu_seqlens[s + 1u];
    const int32_t  rin  = seq_in[s];
    const uint64_t hoff = uint64_t(h) * kD * kD;

    if (rin >= 0) {
        const float* sp = state + uint64_t(rin) * rec_f32 + hoff;
        for (uint32_t kk = 0u; kk < kD; ++kk) Ss[kk * kVTile + lane] = sp[kk * kD + vcol];
    } else {
        for (uint32_t kk = 0u; kk < kD; ++kk) Ss[kk * kVTile + lane] = 0.0f;
    }

    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n  = static_cast<uint32_t>((t1 - c0) < static_cast<int32_t>(kC) ? (t1 - c0) : static_cast<int32_t>(kC));
        const uint32_t tc = static_cast<uint32_t>(c0);

        // (1) cumulative gates + beta (lane 0, ascending), decay factors.
        q4_lds_barrier();  // previous chunk's readers of Gs/Bs/Es/Am are done
        if (lane == 0u) {
            float acc = 0.0f;
            for (uint32_t i = 0u; i < n; ++i) {
                acc += g[ri(tc, i, nv, h)];
                Gs[i] = acc;
                Bs[i] = beta[ri(tc, i, nv, h)];
            }
        }
        q4_lds_barrier();
        const float g_last = Gs[n - 1u];
        for (uint32_t i = lane; i < n; i += 32u) Es[i] = expf(g_last - Gs[i]);

        // (2) strictly-lower L[i][j] = -beta_i (k_i . k_j) exp(G_i - G_j), wave-cooperative dots.
        for (uint32_t i = 1u; i < n; ++i) {
            const float4 ki = *reinterpret_cast<const float4*>(k + rb(tc, i, nv, h) + lane * 4u);
            for (uint32_t j = 0u; j < i; ++j) {
                const float4 kj = *reinterpret_cast<const float4*>(k + rb(tc, j, nv, h) + lane * 4u);
                const float  d  = wave32_sum(dot4(ki, kj));
                if (lane == 0u) Am[i * kC + j] = -(Bs[i] * d) * expf(Gs[i] - Gs[j]);
            }
        }
        q4_lds_barrier();

        // (3) forward substitution: row i reads its PRE-update entries and the already-final rows j < i.
        for (uint32_t i = 2u; i < n; ++i) {
            float nv0 = 0.0f;
            float nv1 = 0.0f;
            const uint32_t c_a = lane;
            const uint32_t c_b = lane + 32u;
            if (c_a < i) {
                float a = Am[i * kC + c_a];
                for (uint32_t j = c_a + 1u; j < i; ++j) a = fmaf(Am[i * kC + j], Am[j * kC + c_a], a);
                nv0 = a;
            }
            if (c_b < i) {
                float a = Am[i * kC + c_b];
                for (uint32_t j = c_b + 1u; j < i; ++j) a = fmaf(Am[i * kC + j], Am[j * kC + c_b], a);
                nv1 = a;
            }
            q4_lds_barrier();
            if (c_a < i) Am[i * kC + c_a] = nv0;
            if (c_b < i) Am[i * kC + c_b] = nv1;
            q4_lds_barrier();
        }
        for (uint32_t i = lane; i < n; i += 32u) Am[i * kC + i] = 1.0f;
        q4_lds_barrier();

        // (4) Y[i] = beta_i v_i - beta_i e^{G_i} (k_i . S[:, col])   (lane-owned column)
        for (uint32_t i = 0u; i < n; ++i) {
            const float* ki = k + rb(tc, i, nv, h);
            float x = 0.0f;
            for (uint32_t d = 0u; d < kD; ++d) x = fmaf(ki[d], Ss[d * kVTile + lane], x);
            const float bt = Bs[i];
            Ys[i * kVTile + lane] = bt * v[rb(tc, i, nv, h) + vcol] - (bt * expf(Gs[i])) * x;
        }
        // (5) v' = A Y, in place from the last row down (row i only reads rows j <= i).
        for (uint32_t ii = n; ii > 0u; --ii) {
            const uint32_t i = ii - 1u;
            float a = 0.0f;
            for (uint32_t j = 0u; j <= i; ++j) a = fmaf(Am[i * kC + j], Ys[j * kVTile + lane], a);
            Ys[i * kVTile + lane] = a;
        }
        q4_lds_barrier();  // every lane is done reading A before P overwrites it

        // (6) P[i][j] = (q_i . k_j) exp(G_i - G_j) for j <= i (diagonal kept).
        for (uint32_t i = 0u; i < n; ++i) {
            const float4 qi = *reinterpret_cast<const float4*>(q + rb(tc, i, nv, h) + lane * 4u);
            for (uint32_t j = 0u; j <= i; ++j) {
                const float4 kj = *reinterpret_cast<const float4*>(k + rb(tc, j, nv, h) + lane * 4u);
                const float  d  = wave32_sum(dot4(qi, kj));
                if (lane == 0u) Am[i * kC + j] = d * expf(Gs[i] - Gs[j]);
            }
        }
        q4_lds_barrier();

        // (7) o_i = e^{G_i} (q_i . S[:, col]) + sum_{j <= i} P[i][j] v'[j]   (S = state entering the chunk)
        for (uint32_t i = 0u; i < n; ++i) {
            const float* qi = q + rb(tc, i, nv, h);
            float x = 0.0f;
            for (uint32_t d = 0u; d < kD; ++d) x = fmaf(qi[d], Ss[d * kVTile + lane], x);
            float a = expf(Gs[i]) * x;
            for (uint32_t j = 0u; j <= i; ++j) a = fmaf(Am[i * kC + j], Ys[j * kVTile + lane], a);
            o[rb(tc, i, nv, h) + vcol] = f2bf_rne(a);
        }

        // (8) S = S e^{G_last} + sum_i (k_i e^{G_last - G_i}) (x) v'_i   (lane-owned column)
        const float e_last = expf(g_last);
        for (uint32_t d = 0u; d < kD; ++d) {
            float a = Ss[d * kVTile + lane] * e_last;
            for (uint32_t i = 0u; i < n; ++i) a = fmaf(k[rb(tc, i, nv, h) + d] * Es[i], Ys[i * kVTile + lane], a);
            Ss[d * kVTile + lane] = a;
        }
    }

    if (t1 > t0) {
        const int32_t ro = tok_out[t1 - 1];
        if (ro >= 0) {
            float* dp = state + uint64_t(ro) * rec_f32 + hoff;
            for (uint32_t kk = 0u; kk < kD; ++kk) dp[kk * kD + vcol] = Ss[kk * kVTile + lane];
        }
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

// Pure-C++ argument checks shared with the fast-math chunk-64 TU (qwen4_gdn_internal.hpp).
using detail::gdn::aligned16;
using detail::gdn::bad;
using detail::gdn::check_batch;
using detail::gdn::check_dims;
using detail::gdn::check_qkvbg;
using detail::gdn::check_state;
using detail::gdn::fits;

} // namespace

Status launch_gdn_conv_qk_beta_g(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                 const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state,
                                 const DeviceView& q_out, const DeviceView& k_out, const DeviceView& v_out,
                                 const DeviceView& beta_out, const DeviceView& g_out, const DeviceView& workspace) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_dims(dims);
    if (!s.ok()) return s;
    s = check_batch(batch);
    if (!s.ok()) return s;
    s = check_qkvbg(batch, dims, q_out, k_out, v_out, beta_out, g_out);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(a_raw, T * nv * 2u) || !fits(b_raw, T * nv * 2u)) return bad("a_raw/b_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    if (!fits(workspace, gdn_conv_workspace_bytes(batch.num_tokens, dims)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;

    const auto st       = static_cast<hipStream_t>(stream.native_handle());
    auto*      conv_out = static_cast<uint16_t*>(workspace.dev_ptr);
    if (batch.num_tokens >= 64u) {
        const uint32_t gx         = (C + 255u) / 256u;
        const uint32_t max_chunks = (batch.num_tokens + kConvChunk - 1u) / kConvChunk + batch.num_seqs;
        const uint32_t gy         = detail::moe_grid_avoid_stall(gx, max_chunks, 8u);
        hipLaunchKernelGGL(k_gdn_conv_parallel, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),
                           static_cast<const uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr), batch.num_seqs,
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr), conv_out, C);
        s = hip_err(hipGetLastError(), "launch_gdn_conv_qk_beta_g(conv_parallel)");
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_gdn_conv_state_update, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const uint16_t*>(qkv_raw.dev_ptr),
                           static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr), batch.num_seqs,
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), C);
        s = hip_err(hipGetLastError(), "launch_gdn_conv_qk_beta_g(conv_state)");
    } else {
        const bool conv_vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) &&
                               aligned16(conv_state.base) && (conv_state.stride_bytes & 15u) == 0u;
        if (conv_vec8) {
            const uint32_t gx = detail::moe_grid_avoid_stall(batch.num_seqs, (C / 8u + 63u) / 64u, 2u);
            hipLaunchKernelGGL(k_gdn_conv_vec8, dim3(gx, batch.num_seqs), dim3(64), 0, st,
                               static_cast<const uint16_t*>(qkv_raw.dev_ptr),
                               static_cast<const uint16_t*>(conv_w.dev_ptr),
                               static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                               static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                               static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                               static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), conv_out, C);
        } else {
            hipLaunchKernelGGL(k_gdn_conv, dim3((C + 255u) / 256u, batch.num_seqs), dim3(256), 0, st,
                               static_cast<const uint16_t*>(qkv_raw.dev_ptr),
                               static_cast<const uint16_t*>(conv_w.dev_ptr),
                               static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                               static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                               static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                               static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), conv_out, C);
        }
        s = hip_err(hipGetLastError(), "launch_gdn_conv_qk_beta_g(conv)");
    }
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_gdn_qk_norm, dim3((nv + 7u) / 8u, batch.num_tokens), dim3(256), 0, st,
                       static_cast<const uint16_t*>(conv_out), static_cast<const uint16_t*>(a_raw.dev_ptr),
                       static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),
                       static_cast<const uint16_t*>(dt_bias.dev_ptr), static_cast<float*>(q_out.dev_ptr),
                       static_cast<float*>(k_out.dev_ptr), static_cast<float*>(v_out.dev_ptr),
                       static_cast<float*>(beta_out.dev_ptr), static_cast<float*>(g_out.dev_ptr),
                       dims.num_k_heads, nv);
    return hip_err(hipGetLastError(), "launch_gdn_conv_qk_beta_g(qk_norm)");
}

Status launch_gdn_recurrent_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                 const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                 const DeviceView& beta, const DeviceView& g,
                                 const SlotStateView& state, const DeviceView& o_out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_dims(dims);
    if (!s.ok()) return s;
    s = check_batch(batch);
    if (!s.ok()) return s;
    s = check_qkvbg(batch, dims, q, k, v, beta, g);
    if (!s.ok()) return s;
    const uint32_t nv = dims.num_v_heads;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, uint64_t(batch.num_tokens) * dims.v_dim() * 2u)) return bad("o_out too small");
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = detail::moe_grid_avoid_stall(batch.num_seqs, nv, 8u);
    hipLaunchKernelGGL(k_gdn_recurrent, dim3(gx, batch.num_seqs), dim3(256), 0, st,
                       static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                       static_cast<const float*>(v.dev_ptr), static_cast<const float*>(beta.dev_ptr),
                       static_cast<const float*>(g.dev_ptr), static_cast<float*>(state.base.dev_ptr),
                       state.stride_bytes / 4u, static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                       static_cast<uint16_t*>(o_out.dev_ptr), nv);
    return hip_err(hipGetLastError(), "launch_gdn_recurrent_step");
}

Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (batch.num_tokens != batch.num_seqs) return bad("launch_gdn_fused_t1_step: requires num_tokens == num_seqs");
    Status s = check_dims(dims);
    if (!s.ok()) return s;
    s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(a_raw, T * nv * 2u) || !fits(b_raw, T * nv * 2u)) return bad("a_raw/b_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, T * dims.v_dim() * 2u)) return bad("o_out too small");

    const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                      (conv_state.stride_bytes & 15u) == 0u;
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = detail::moe_grid_avoid_stall(batch.num_seqs, nk, 8u);
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_fused_t1_step<true>), dim3(gx, batch.num_seqs), dim3(256), 0, st,
                           static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),
                           static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),
                           static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),
                           static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                           static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                           static_cast<uint16_t*>(o_out.dev_ptr), nk, nv);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_fused_t1_step<false>), dim3(gx, batch.num_seqs), dim3(256), 0, st,
                           static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),
                           static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),
                           static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),
                           static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                           static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                           static_cast<uint16_t*>(o_out.dev_ptr), nk, nv);
    }
    return hip_err(hipGetLastError(), "launch_gdn_fused_t1_step");
}

// launch_gdn_chunk64_prefill (Class F WMMA) lives in qwen4_gdn_wmma.hip (fast-math TU).

Status launch_gdn_chunk64_prefill_ref(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                      const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                      const DeviceView& beta, const DeviceView& g,
                                      const SlotStateView& state, const DeviceView& o_out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_dims(dims);
    if (!s.ok()) return s;
    s = check_batch(batch);
    if (!s.ok()) return s;
    s = check_qkvbg(batch, dims, q, k, v, beta, g);
    if (!s.ok()) return s;
    const uint32_t nv = dims.num_v_heads;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, uint64_t(batch.num_tokens) * dims.v_dim() * 2u)) return bad("o_out too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_gdn_chunk64_ref, dim3(nv * (kD / kVTile), batch.num_seqs), dim3(32), 0, st,
                       static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                       static_cast<const float*>(v.dev_ptr), static_cast<const float*>(beta.dev_ptr),
                       static_cast<const float*>(g.dev_ptr), static_cast<float*>(state.base.dev_ptr),
                       state.stride_bytes / 4u, static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                       static_cast<uint16_t*>(o_out.dev_ptr), nv);
    return hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill_ref");
}

} // namespace magneto::qwen4
