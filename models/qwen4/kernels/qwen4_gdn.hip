// models/qwen4/kernels/qwen4_gdn.hip — Qwen4 Gated DeltaNet (`linear_attention`, §3.5), gfx1201 wave32.
//
//   k_gdn_conv        : causal depthwise conv1d (K = 4) + SiLU over Q|K|V channels, per-slot conv history
//                       (one thread per (sequence, channel), rolling window in named registers).
//   k_gdn_qk_norm     : repeat_interleave(Q, K) + FP32 L2-norm + q * 1/sqrt(128), beta = sigmoid(b),
//                       g = -exp(A_log) * softplus(a + dt_bias).
//   k_gdn_recurrent   : exact FP32 delta-rule step (decode / verify, rows_exact); one wave per (seq, v-head, v-tile).
//   k_gdn_recurrent_256wg : Phase 10A-1 256-WG / 1-wave / 0-LDS / 0-barrier variant, num_seqs <= 8 (default on;
//                       MAGNETO_Q4_GDN_256WG=0 selects k_gdn_recurrent).
//   k_gdn_fused_mt_step : [P15-W2] conv + qk-norm + recurrent step for <= 16 tokens / sequence in one launch (16 waves
//                       per k-head, LDS-staged conv outputs, then the 256-WG per-token body; MAGNETO_Q4_GDN_FUSE_CONV_MT).
//   k_gdn_t1_step_p28 : [P28] k_gdn_fused_t1_step / k_q4_gdn_ab_t1_step_p18 with zero-LDS ascending-__shfl k-reductions (ONE
//                       barrier) + the optional fused gated RMSNorm + WHT-128 + INT8 o_proj quantizer (Q4GdnPreqOut,
//                       last-arriver ticket; MAGNETO_Q4_GDN_P28, see qwen4_gdn.hpp).
//   k_gdn_mt_step_preq_p29 : [P29] k_gdn_fused_mt_step / k_q4_gdn_ab_mt_step_p18 + the same fused quantizer after the token loop
//                       (per-token-row last-arriver tickets; MAGNETO_Q4_GDN_MT_PREQ_P29, see qwen4_gdn.hpp).
//   k_q4_gdn_ab_mt_step_p29w3 : [P29W3] k_q4_gdn_ab_mt_step_p18<true, <= 8> split over 4 x 128-thread workgroups per (k-head,
//                       sequence): one a / b weight row per wave, LDS float4 k / q broadcasts (MAGNETO_Q4_GDN_MT_P29W3).
//   k_q4_gdn_ab_mt_step_p29w5 : [P29W5] k_q4_gdn_ab_mt_step_p18<kVec8, kMaxT> with BF16 vs (<= 16 KiB LDS at kMaxT <= 8), a
//                       low-VGPR fused a / b pair and LDS k / q broadcasts, same grid / block (MAGNETO_Q4_GDN_MT_P29W5).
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
#include "qwen4_gdn.hpp"  // [P25] tree-mode launcher declarations + descriptor layout

#include "common.cuh"
#include "exl3_device.cuh"  // [P28] had128_sg / ld_f16x4: the exact WHT-128 / suh helpers of k_gated_rmsnorm_had_quant_w14

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>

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
// [P16-W7] Fused prefill conv1d (K = 4) + SiLU + Q/K L2-norm + beta/g (`MAGNETO_Q4_GDN_FUSE_PREFILL_CONV_QK`, default 1).
// 0-bit-diff vs k_gdn_conv_parallel + k_gdn_qk_norm, WITHOUT the [T, C] BF16 conv_out round trip. grid
// (ceil((nk + nv) / 8), chunk grid), block 256: wave -> (conv chunk of <= 32 tokens, head slot): slots [0, nk) are q / k
// waves (k-head hk), slots [nk, nk + nv) v waves (v-head h); lane owns dims 4l..4l+3 of the head (its 4 channels),
// exactly k_gdn_qk_norm's lane layout. A q / k wave convolves its 4 q and 4 k channels per token (`conv2_step`, i.e.
// k_gdn_conv_parallel's per-channel `w0 * h0`, 3 x fmaf, SiLU, BF16 RNE -- the BF16 value is what k_gdn_qk_norm used to
// read back), L2-norms them with the verbatim `1 / sqrtf(wave32_sum(dot4) + 1e-6)` expressions and writes q / k to each
// of the `nv / nk` v-heads that repeat_interleave maps onto hk. A v wave convolves its v channels (no reduction) and
// computes beta / g with one lane per chunk token (<= 32 tokens = the wave width). Chunk history: the 3 raw rows before the chunk (qkv_raw, or the sequence's
// `seq_in` conv record / zeros when the chunk starts the sequence). conv_state is NOT written here: the chunks of other
// blocks may still read the record (seq_in == tok_out slot), so the race-free k_gdn_conv_state_update pass follows.
// No LDS, no barrier. Requires 16 B aligned qkv_raw / conv_w / state records (host-checked) and nv % nk == 0.
// ---------------------------------------------------------------------------------------------------------
static_assert(kConvChunk <= 32u, "fused prefill kernel maps one chunk token per lane for beta / g");

struct Hist4 {
    uint2 h0, h1, h2;  // raw rows t-3, t-2, t-1 of this lane's 4 channels (BF16 pairs)
};

__device__ __forceinline__ Hist4 conv_hist4(const uint16_t* __restrict__ qkv_raw, const uint16_t* __restrict__ state,
                                            uint64_t rec_elems, int32_t rin, int32_t t0, int32_t c0, uint32_t C,
                                            uint32_t ch) {
    Hist4 h;
    h.h0 = make_uint2(0u, 0u);
    h.h1 = h.h0;
    h.h2 = h.h0;
    if (c0 == t0) {
        if (rin >= 0) {
            const uint16_t* sp = state + uint64_t(rin) * rec_elems + ch;
            h.h0 = *reinterpret_cast<const uint2*>(sp);
            h.h1 = *reinterpret_cast<const uint2*>(sp + C);
            h.h2 = *reinterpret_cast<const uint2*>(sp + 2u * C);
        }
    } else {
        // c0 - t0 >= kConvChunk (32) >= 3
        h.h0 = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(c0 - 3) * C + ch);
        h.h1 = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(c0 - 2) * C + ch);
        h.h2 = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(c0 - 1) * C + ch);
    }
    return h;
}

// One causal-conv token step for 4 channels; returns the BF16-rounded SiLU outputs (channel pairs packed lo / hi).
__device__ __forceinline__ uint2 conv4_step(const Hist4& h, uint2 xr, uint4 wa, uint4 wb) {
    return make_uint2(conv2_step(h.h0.x, h.h1.x, h.h2.x, xr.x, wa.x, wa.y, wa.z, wa.w),
                      conv2_step(h.h0.y, h.h1.y, h.h2.y, xr.y, wb.x, wb.y, wb.z, wb.w));
}

__device__ __forceinline__ float4 bf4_to_f4(uint2 u) {
    return make_float4(bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y));
}

// [P16-W12] kPipe (MAGNETO_Q4_GDN_STEP_W12, default 1): the raw qkv row of token t + 1 is issued at the top of token t
// (before its conv / wave32_sum / stores), so its latency hides behind token t's work. Only the load issue point moves:
// the loaded values, every FP32 expression and its order, and every store are those of kPipe == false (0-bit-diff).
// +2 (v) / +4 (q / k) VGPRs. Rows past c1 are never loaded (the t + 1 < c1 guard).
template <bool kPipe>
__global__ __launch_bounds__(256) void k_gdn_conv_qk_norm_prefill(
    const uint16_t* __restrict__ qkv_raw, const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ state,
    uint64_t rec_elems, const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
    const int32_t* __restrict__ seq_in, const uint16_t* __restrict__ a_raw, const uint16_t* __restrict__ b_raw,
    const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, float* __restrict__ beta_out, float* __restrict__ g_out,
    uint32_t nk, uint32_t nv) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (wid >= nk + nv) return;  // wave-uniform; no barriers in this kernel
    int32_t s = 0, t0 = 0, c0 = 0, c1 = 0;
    if (!locate_conv_chunk(cu_seqlens, num_seqs, blockIdx.y, s, t0, c0, c1)) return;

    const uint32_t C   = (2u * nk + nv) * kD;
    const int32_t  rin = seq_in[s];

    if (wid < nk) {
        // ---- q / k wave: k-head hk = wid; writes the normalized q / k rows of every v-head it feeds ----
        const uint32_t hk    = wid;
        const uint32_t ratio = nv / nk;
        const uint32_t cq    = hk * kD + lane * 4u;
        const uint32_t ck    = nk * kD + hk * kD + lane * 4u;

        Hist4 hq = conv_hist4(qkv_raw, state, rec_elems, rin, t0, c0, C, cq);
        Hist4 hkh = conv_hist4(qkv_raw, state, rec_elems, rin, t0, c0, C, ck);
        const uint4 wqa = *reinterpret_cast<const uint4*>(conv_w + uint64_t(cq) * 4u);
        const uint4 wqb = *reinterpret_cast<const uint4*>(conv_w + uint64_t(cq) * 4u + 8u);
        const uint4 wka = *reinterpret_cast<const uint4*>(conv_w + uint64_t(ck) * 4u);
        const uint4 wkb = *reinterpret_cast<const uint4*>(conv_w + uint64_t(ck) * 4u + 8u);

        [[maybe_unused]] uint2 xq_n = make_uint2(0u, 0u), xk_n = make_uint2(0u, 0u);  // kPipe: raw rows of token t
        if constexpr (kPipe) {
            if (c0 < c1) {  // wave-uniform (always true for a located chunk; keeps the prologue load in range)
                xq_n = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(c0) * C + cq);
                xk_n = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(c0) * C + ck);
            }
        }
        for (int32_t t = c0; t < c1; ++t) {
            uint2 xq, xk;
            if constexpr (kPipe) {
                xq = xq_n;
                xk = xk_n;
                if (t + 1 < c1) {  // wave-uniform
                    xq_n = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(t + 1) * C + cq);
                    xk_n = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(t + 1) * C + ck);
                }
            } else {
                xq = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(t) * C + cq);
                xk = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(t) * C + ck);
            }
            const float4 q = bf4_to_f4(conv4_step(hq, xq, wqa, wqb));
            const float4 k = bf4_to_f4(conv4_step(hkh, xk, wka, wkb));
            hq.h0 = hq.h1;
            hq.h1 = hq.h2;
            hq.h2 = xq;
            hkh.h0 = hkh.h1;
            hkh.h1 = hkh.h2;
            hkh.h2 = xk;
            const float rq = 1.0f / sqrtf(wave32_sum(dot4(q, q)) + 1e-6f);
            const float rk = 1.0f / sqrtf(wave32_sum(dot4(k, k)) + 1e-6f);
            const float4 qo = make_float4((q.x * rq) * kInvSqrtD, (q.y * rq) * kInvSqrtD, (q.z * rq) * kInvSqrtD,
                                          (q.w * rq) * kInvSqrtD);
            const float4 ko = make_float4(k.x * rk, k.y * rk, k.z * rk, k.w * rk);
            for (uint32_t r = 0u; r < ratio; ++r) {
                const uint64_t o = (uint64_t(t) * nv + hk * ratio + r) * kD + lane * 4u;
                *reinterpret_cast<float4*>(q_out + o) = qo;
                *reinterpret_cast<float4*>(k_out + o) = ko;
            }
        }
        return;
    }

    // ---- v wave: v-head h = wid - nk (no cross-lane reduction): conv + SiLU -> v, and beta / g of the chunk ----
    const uint32_t h  = wid - nk;
    const uint32_t cv = 2u * nk * kD + h * kD + lane * 4u;
    Hist4 hv          = conv_hist4(qkv_raw, state, rec_elems, rin, t0, c0, C, cv);
    const uint4 wva   = *reinterpret_cast<const uint4*>(conv_w + uint64_t(cv) * 4u);
    const uint4 wvb   = *reinterpret_cast<const uint4*>(conv_w + uint64_t(cv) * 4u + 8u);
    [[maybe_unused]] uint2 xv_n = make_uint2(0u, 0u);  // kPipe: raw row of token t
    if constexpr (kPipe) {
        if (c0 < c1) xv_n = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(c0) * C + cv);  // wave-uniform
    }
    for (int32_t t = c0; t < c1; ++t) {
        uint2 xv;
        if constexpr (kPipe) {
            xv = xv_n;
            if (t + 1 < c1) xv_n = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(t + 1) * C + cv);  // wave-uniform
        } else {
            xv = *reinterpret_cast<const uint2*>(qkv_raw + uint64_t(t) * C + cv);
        }
        *reinterpret_cast<float4*>(v_out + (uint64_t(t) * nv + h) * kD + lane * 4u) =
            bf4_to_f4(conv4_step(hv, xv, wva, wvb));
        hv.h0 = hv.h1;
        hv.h1 = hv.h2;
        hv.h2 = xv;
    }
    const int32_t tb = c0 + static_cast<int32_t>(lane);  // chunk <= 32 tokens: one token per lane
    if (tb < c1) {
        const uint64_t th = uint64_t(tb) * nv + h;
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

// ---------------------------------------------------------------------------------------------------------
// Phase 10A-1: 256-WG / 1-Wave32 / 0-LDS / 0-barrier multi-token recurrent step (decode / verify, num_seqs <= 8).
// grid (gx = avoid_stall(num_seqs, nv * 8), num_seqs), block 32. WG -> (head h = bx >> 3, 16-column v tile bx & 7).
// Lane l: v_pair = l & 3 owns v columns v_col = 16 * tile + 4 * v_pair .. +3 (float4 per k row, 64 B coalesced
// per 4-lane group); k_grp = l >> 2 owns k rows 16 * k_grp .. +15 in register-resident float4 s[16].
// q/k are loaded once per token as coalesced float4 (lane m holds elements 4m..4m+3) and broadcast with
// __shfl. Cross-k_grp reductions use an ascending wave32 __shfl loop (w = 0..7) matching k_gdn_recurrent and
// k_gdn_fused_t1_step in exact IEEE-754 order -> 0-bit-diff vs legacy, k_gdn_fused_t1_step, and R=1..16!
// [P14b] kFromConv: k_gdn_qk_norm is fused in. Per token the wave reads the BF16 conv output row (q / k of k-head
// h / (nv / nk): lane m holds dims 4m..4m+3 -- exactly k_gdn_qk_norm's lane layout; v at the lane's v_col) plus
// a_raw / b_raw / A_log / dt_bias and computes q4, k4, vt, beta and g with k_gdn_qk_norm's expressions verbatim
// (wave32_sum of dot4 -> 1 / sqrtf(. + 1e-6f), (q * rq) * 1/sqrt(128), k * rk, sigmoid_f32, -expf * softplus_f32): the
// values equal the F32 q / k / v / beta / g that the unfused path stores and reloads, so the step is 0-bit-diff vs
// launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step (same TU, same IEEE-strict flags). q, k, v, beta, g unused.
template <bool kFromConv>
__global__ __launch_bounds__(32) void k_gdn_recurrent_256wg(const float* __restrict__ q, const float* __restrict__ k,
                                                           const float* __restrict__ v, const float* __restrict__ beta,
                                                           const float* __restrict__ g, float* state, uint64_t rec_f32,
                                                           const int32_t* __restrict__ cu_seqlens,
                                                           const int32_t* __restrict__ seq_in,
                                                           const int32_t* __restrict__ tok_out,
                                                           uint16_t* __restrict__ o, uint32_t nv,
                                                           const uint16_t* __restrict__ conv_out,
                                                           const uint16_t* __restrict__ a_raw,
                                                           const uint16_t* __restrict__ b_raw,
                                                           const uint16_t* __restrict__ A_log,
                                                           const uint16_t* __restrict__ dt_bias, uint32_t nk) {
    const uint32_t h = blockIdx.x >> 3u;
    if (h >= nv) return;  // stall-avoidance padding
    const uint32_t v_tile = blockIdx.x & 7u;
    const uint32_t s_id   = blockIdx.y;
    const int32_t  t0     = cu_seqlens[s_id];
    const int32_t  t1     = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;
    const uint32_t lane   = threadIdx.x;
    const uint32_t v_pair = lane & 3u;
    const uint32_t v_col  = v_tile * 16u + v_pair * 4u;
    const uint32_t k_grp  = lane >> 2;
    const uint32_t k0     = k_grp * 16u;
    const int32_t  rin    = seq_in[s_id];
    const uint64_t hoff   = uint64_t(h) * kD * kD;

    float4 s[16];
    if (rin >= 0) {
        const float* sp = state + uint64_t(rin) * rec_f32 + hoff + v_col;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // [P16-W5] Cross-token operand pipeline (multi-token verify M = 2..8): every operand of token t + 1 depends only on
    // global memory, never on the state, so its loads are issued at the top of token t's iteration (`fetch`, raw
    // loads only) and its arithmetic (`finish`: expf / norm / sigmoid / softplus, the exact expressions that used to
    // run at the top of the iteration) runs at the END of token t, behind the state chain; the k / q lane broadcasts
    // are taken once per token and shared by both passes. No value or FP32 operation order changes (0-bit-diff).
    struct Raw {
        uint2    qv, kv, vv;  // kFromConv: BF16 conv rows (q / k at lane * 4, v at v_col)
        uint16_t ar, br;      // kFromConv: a_raw / b_raw BF16 bits of (t, h)
        float4   q4, k4, vt;  // !kFromConv: F32 operands
        float    gv, bv;      // !kFromConv: g, beta of (t, h)
        int32_t  ro;
    };
    // Loop-invariant (per head) kFromConv operands: -expf(A_log) and dt_bias, exactly as the per-token expression used.
    float neg_exp_alog = 0.0f;
    float dtb          = 0.0f;
    if constexpr (kFromConv) {
        neg_exp_alog = -expf(bf2f(A_log[h]));
        dtb          = bf2f(dt_bias[h]);
    } else {
        (void)A_log;
        (void)dt_bias;
        (void)neg_exp_alog;
        (void)dtb;
    }
    auto fetch = [&](int32_t t) -> Raw {
        Raw            r{};
        const uint64_t th = uint64_t(t) * nv + h;
        if constexpr (kFromConv) {
            const uint32_t  C   = (2u * nk + nv) * kD;
            const uint32_t  hk  = h / (nv / nk);
            const uint16_t* row = conv_out + uint64_t(t) * C;
            r.qv                = *reinterpret_cast<const uint2*>(row + hk * kD + lane * 4u);
            r.kv                = *reinterpret_cast<const uint2*>(row + nk * kD + hk * kD + lane * 4u);
            r.vv                = *reinterpret_cast<const uint2*>(row + 2u * nk * kD + h * kD + v_col);
            r.ar                = a_raw[th];
            r.br                = b_raw[th];
        } else {
            const uint64_t hb = th * kD;
            r.q4              = *reinterpret_cast<const float4*>(q + hb + lane * 4u);
            r.k4              = *reinterpret_cast<const float4*>(k + hb + lane * 4u);
            r.vt              = *reinterpret_cast<const float4*>(v + hb + v_col);
            r.gv              = g[th];
            r.bv              = beta[th];
        }
        r.ro = tok_out[t];
        return r;
    };
    if constexpr (kFromConv) {
        (void)q;
        (void)k;
        (void)v;
        (void)beta;
        (void)g;
    } else {
        (void)conv_out;
        (void)a_raw;
        (void)b_raw;
        (void)nk;
    }
    float4  q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4  k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4  vt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float   eg = 0.0f, bt = 0.0f;
    int32_t ro = -1;
    auto finish = [&](const Raw& r) {
        if constexpr (kFromConv) {
            // k_gdn_qk_norm, verbatim, for (t, h): repeat_interleave q / k head, F32 L2-norm, beta, g.
            const float4 qr = make_float4(bf_lo(r.qv.x), bf_hi(r.qv.x), bf_lo(r.qv.y), bf_hi(r.qv.y));
            const float4 kr = make_float4(bf_lo(r.kv.x), bf_hi(r.kv.x), bf_lo(r.kv.y), bf_hi(r.kv.y));
            const float  rq = 1.0f / sqrtf(wave32_sum(dot4(qr, qr)) + 1e-6f);
            const float  rk = 1.0f / sqrtf(wave32_sum(dot4(kr, kr)) + 1e-6f);
            q4 = make_float4((qr.x * rq) * kInvSqrtD, (qr.y * rq) * kInvSqrtD, (qr.z * rq) * kInvSqrtD,
                             (qr.w * rq) * kInvSqrtD);
            k4 = make_float4(kr.x * rk, kr.y * rk, kr.z * rk, kr.w * rk);
            vt = make_float4(bf_lo(r.vv.x), bf_hi(r.vv.x), bf_lo(r.vv.y), bf_hi(r.vv.y));
            bt = sigmoid_f32(bf2f(r.br));
            const float gg = neg_exp_alog * softplus_f32(bf2f(r.ar) + dtb);
            eg = expf(gg);
        } else {
            q4 = r.q4;
            k4 = r.k4;
            eg = expf(r.gv);
            bt = r.bv;
            vt = r.vt;
        }
        ro = r.ro;
    };
    {
        const Raw r0 = fetch(t0);
        finish(r0);
    }

    for (int32_t t = t0; t < t1; ++t) {
        const uint64_t th      = uint64_t(t) * nv + h;
        const uint64_t hb      = th * kD;
        const bool     has_nxt = (t + 1) < t1;  // wave-uniform
        Raw            nxt{};
        if (has_nxt) nxt = fetch(t + 1);  // loads only; consumed by finish() at the end of this iteration

        // k / q lane broadcasts, shared by both passes: kbr[4 b + c] = k4 component c of lane k_grp * 4 + b.
        float kbr[16];
        float qbr[16];
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const int src = static_cast<int>(k_grp * 4u + b);
            kbr[b * 4u + 0u] = __shfl(k4.x, src, 32);
            kbr[b * 4u + 1u] = __shfl(k4.y, src, 32);
            kbr[b * 4u + 2u] = __shfl(k4.z, src, 32);
            kbr[b * 4u + 3u] = __shfl(k4.w, src, 32);
        }
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const int src = static_cast<int>(k_grp * 4u + b);
            qbr[b * 4u + 0u] = __shfl(q4.x, src, 32);
            qbr[b * 4u + 1u] = __shfl(q4.y, src, 32);
            qbr[b * 4u + 2u] = __shfl(q4.z, src, 32);
            qbr[b * 4u + 3u] = __shfl(q4.w, src, 32);
        }

        float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x *= eg;
                sr.y *= eg;
                sr.z *= eg;
                sr.w *= eg;
                kvm_w.x = fmaf(sr.x, kbr[b * 4u + c], kvm_w.x);
                kvm_w.y = fmaf(sr.y, kbr[b * 4u + c], kvm_w.y);
                kvm_w.z = fmaf(sr.z, kbr[b * 4u + c], kvm_w.z);
                kvm_w.w = fmaf(sr.w, kbr[b * 4u + c], kvm_w.w);
            }
        }
        float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            kvm.x += __shfl(kvm_w.x, sl, 32);
            kvm.y += __shfl(kvm_w.y, sl, 32);
            kvm.z += __shfl(kvm_w.z, sl, 32);
            kvm.w += __shfl(kvm_w.w, sl, 32);
        }
        const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                         (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);

        float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4&     sr = s[b * 4u + c];
                const float kc = kbr[b * 4u + c];
                const float qc = qbr[b * 4u + c];
                sr.x = fmaf(kc, delta.x, sr.x);
                sr.y = fmaf(kc, delta.y, sr.y);
                sr.z = fmaf(kc, delta.z, sr.z);
                sr.w = fmaf(kc, delta.w, sr.w);
                oacc_w.x = fmaf(sr.x, qc, oacc_w.x);
                oacc_w.y = fmaf(sr.y, qc, oacc_w.y);
                oacc_w.z = fmaf(sr.z, qc, oacc_w.z);
                oacc_w.w = fmaf(sr.w, qc, oacc_w.w);
            }
        }
        if (ro >= 0) {
            float* dp = state + uint64_t(ro) * rec_f32 + hoff + v_col;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
            }
        }
        // Token t + 1's operand arithmetic (its loads were issued at the top of this iteration) overlaps the oacc
        // reduction below; q4 / k4 / eg / bt / vt / ro are dead for token t from here on.
        if (has_nxt) finish(nxt);
        float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            oacc.x += __shfl(oacc_w.x, sl, 32);
            oacc.y += __shfl(oacc_w.y, sl, 32);
            oacc.z += __shfl(oacc_w.z, sl, 32);
            oacc.w += __shfl(oacc_w.w, sl, 32);
        }
        if (k_grp == 0u) {
            const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
            const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
            *reinterpret_cast<uint2*>(o + hb + v_col) = make_uint2(p0, p1);
        }
    }
}

std::atomic<int> g_gdn_256wg_override{-1};  // -1 env/default, 0 legacy k_gdn_recurrent, 1 k_gdn_recurrent_256wg

bool gdn_use_256wg() {
    const int ov = g_gdn_256wg_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* e = std::getenv("MAGNETO_Q4_GDN_256WG");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return env_on;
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

// [P18-W2] Exact `k_q4_gdn_ab_bf16` element (K == 2048, 16 B aligned x / w rows -- the aligned `q4_gdn_ab_bf16_body` path) for ONE
// (token row, weight row) pair computed by ONE wave32: the original 256-thread block's thread tid = 32 c + lane owns the uint4 at
// index tid, so chunk c of this wave is the original wave c's partial. Per chunk: bf_dot8_f4 (mul + 7 fmaf) -> wave32_sum (the
// same xor butterfly, every lane holds the sum) -> the 8 chunk sums added ascending from chunk 0 -> BF16 RNE. Returns the F32 value
// of that BF16 (bf2f(y)), i.e. exactly what k_gdn_fused_mt_step / k_gdn_fused_t1_step read back from a_raw / b_raw. Lane-uniform
// result. Constant-indexed register arrays only (PRIV = 0); no LDS, no barrier.
__device__ __forceinline__ float gdn_ab_dot2048_p18(const uint16_t* __restrict__ xrow, const uint16_t* __restrict__ wrow,
                                                    uint32_t lane) {
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xrow);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(wrow);
    uint4                     xv[8];
    uint4                     wv[8];
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        xv[c] = x4[c * 32u + lane];
        wv[c] = w4[c * 32u + lane];
    }
    float part[8];
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        float4 x0, x1, w0, w1;
        kernels::bf_unpack8_f4(xv[c], x0, x1);
        kernels::bf_unpack8_f4(wv[c], w0, w1);
        part[c] = wave32_sum(kernels::bf_dot8_f4(w0, w1, x0, x1));
    }
    float tot = part[0];
#pragma unroll
    for (uint32_t c = 1u; c < 8u; ++c) tot += part[c];
    return bf2f(f2bf_rne(tot));
}

// Fused 1-launch GDN T=1/seq decode: grid (nk [+ pad], num_seqs), block 256.
// Zero intermediate buffers, zero conv-state race across v-heads (even when rin == ro), 0-bit-diff vs
// launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step.
// [P18-W2] kAb == true (k_q4_gdn_ab_t1_step_p18): the gdn_in_a / gdn_in_b projections are computed inside this launch (a_raw / b_raw
// unused): waves 2..7 (idle until the first barrier) take the 2 * ratio (head, a|b) dots round robin through gdn_ab_dot2048_p18 and
// publish the BF16-rounded F32 results in LDS (`ab_s[r][0]` = a, `[r][1]` = b); the ratio loop then reads them where it used to
// read bf2f(a_raw[th]) / bf2f(b_raw[th]). 0-bit-diff vs k_q4_gdn_ab_bf16 + this kernel. Host contract: hidden == 2048, 16 B aligned
// x / w_a / w_b, ratio <= kGdnT1AbMaxRatio, one token per sequence (the T == num_seqs contract of this kernel).
constexpr uint32_t kGdnT1AbMaxRatio = 4u;

template <bool kVec8, bool kAb>
__device__ __forceinline__ void gdn_t1_step_body(const uint16_t* __restrict__ qkv_raw,
                         [[maybe_unused]] const uint16_t* __restrict__ a_raw,
                         [[maybe_unused]] const uint16_t* __restrict__ b_raw,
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
                         uint32_t nv,
                         [[maybe_unused]] const uint16_t* __restrict__ ab_x,
                         [[maybe_unused]] const uint16_t* __restrict__ ab_wa,
                         [[maybe_unused]] const uint16_t* __restrict__ ab_wb) {
    alignas(16) __shared__ float qs[kD];
    alignas(16) __shared__ float ks[kD];
    alignas(16) __shared__ float vs[kD];
    alignas(16) __shared__ float red_k[8u][kD];
    alignas(16) __shared__ float red_o[8u][kD];
    [[maybe_unused]] __shared__ float ab_s[kGdnT1AbMaxRatio][2];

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
    } else if constexpr (kAb) {
        // [P18-W2] waves 2..7: unit q = 2 * r + (0: a, 1: b) of head hv = hk * ratio + r.
        const uint16_t* xrow = ab_x + uint64_t(uint32_t(t0)) * 2048u;
        for (uint32_t q = wave - 2u; q < 2u * ratio; q += 6u) {
            const uint32_t  hv = hk * ratio + (q >> 1);
            const uint16_t* wp = ((q & 1u) != 0u ? ab_wb : ab_wa) + uint64_t(hv) * 2048u;
            const float     v  = gdn_ab_dot2048_p18(xrow, wp, lane);
            if (lane == 0u) ab_s[q >> 1][q & 1u] = v;
        }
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

        float a_val, b_val;
        if constexpr (kAb) {
            a_val = ab_s[rh][0];
            b_val = ab_s[rh][1];
        } else {
            a_val = bf2f(a_raw[th]);
            b_val = bf2f(b_raw[th]);
        }
        const float bt = sigmoid_f32(b_val);
        const float eg = expf(-expf(bf2f(A_log[hv])) * softplus_f32(a_val + bf2f(dt_bias[hv])));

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
    gdn_t1_step_body<kVec8, false>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, conv_rec_elems, gdn_state, rec_f32,
                                   cu_seqlens, seq_in, tok_out, o, nk, nv, nullptr, nullptr, nullptr);
}

// [P18-W2] k_q4_gdn_ab_t1_step_p18: k_q4_gdn_ab_bf16 + k_gdn_fused_t1_step in ONE launch (T == num_seqs decode, M = 1..8).
template <bool kVec8>
__global__ __launch_bounds__(256)
void k_q4_gdn_ab_t1_step_p18(const uint16_t* __restrict__ qkv_raw,
                             const uint16_t* __restrict__ x,
                             const uint16_t* __restrict__ w_a,
                             const uint16_t* __restrict__ w_b,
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
    gdn_t1_step_body<kVec8, true>(qkv_raw, nullptr, nullptr, conv_w, A_log, dt_bias, conv_state, conv_rec_elems, gdn_state, rec_f32,
                                  cu_seqlens, seq_in, tok_out, o, nk, nv, x, w_a, w_b);
}

// ---------------------------------------------------------------------------------------------------------
// [P28] k_gdn_t1_step_p28 (MAGNETO_Q4_GDN_P28, default 1): k_gdn_fused_t1_step / k_q4_gdn_ab_t1_step_p18 without the LDS reduction
// tables, + the optional fused Q4GdnPreqOut epilogue (gated RMSNorm + WHT-128 + per-row INT8 of k_gated_rmsnorm_had_quant_w14).
// grid (nk [+ pad], num_seqs), block 256 = 8 waves, one token per sequence (T == num_seqs), ratio = nv / nk <= kGdnT1P28MaxRatio.
//   Phase A (one barrier): wave 0 = Q[hk] conv + L2-norm -> qs, wave 1 = K[hk] -> ks, wave 2 + r = V[hk * ratio + r] conv -> vs[r]
//     (gdn_conv_chan4 / gdn_conv_write4 / the qs / ks expressions of gdn_t1_step_body verbatim; every conv channel is read and
//     rewritten by exactly one thread -> race-free for rin == ro). kAb: waves 2 + ratio .. 7 compute the 2 * ratio a / b dots
//     (gdn_ab_dot2048_p18, the very function of the P18 kernel) into ab_s.
//   Phase C (no barrier): per v-head r (ascending), wave w = 16-column v tile, lane = (k_grp = lane >> 2, v_pair = lane & 3) owns
//     S[k_grp * 16 .. + 15][w * 16 + 4 v_pair .. + 3] in float4 s[16] (k_gdn_fused_mt_step's map). Per element the FP32 sequence is
//     gdn_t1_step_body's: s *= eg; partial k^T S over the lane's 16 k rows ascending (fmaf); the 8 k-group partials summed from 0.0f
//     in ascending k-group order via __shfl from lanes v_pair + 4 w (== `kvm += red_k[w]`, w = 0 .. 7); delta = (v - kvm) * bt;
//     s = fmaf(k, delta, s); partial q^T S (fmaf, ascending); the 8 partials summed the same way (== `oacc += red_o[w]`); BF16 RNE.
//     -> o, the S records and the conv records are 0-bit-diff vs k_gdn_fused_t1_step (and so vs conv_qk_beta_g + recurrent_step).
//   Epilogue (pq.hpw != 0, kernel-argument uniform): last-arriver ticket per token row over the nk workgroups, then the last arriver
//     runs k_gated_rmsnorm_had_quant_w14's row body verbatim on the row's BF16 o (re-read through agent-scope atomic loads).
// PRIV = 0: every register array is indexed by unrolled compile-time indices only. LDS: q4_lds_barrier only (no global_inv).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kGdnT1P28MaxRatio = kQ4GdnT1P28MaxRatio;  // 6
static_assert(kGdnT1P28MaxRatio + 2u <= 8u, "P28 t1: Phase A stages ratio V heads on waves 2 .. 1 + ratio");
static_assert(kGdnT1AbMaxRatio + 2u < 8u && kGdnT1AbMaxRatio <= kGdnT1P28MaxRatio, "P28 t1 kAb: >= 2 a / b waves");

// Device descriptor of the fused Q4GdnPreqOut epilogue (hpw == 0: no epilogue).
struct GdnPreqDev {
    const uint16_t* z       = nullptr;  // BF16 [T, nv * 128]
    const uint16_t* w       = nullptr;  // BF16 [128]
    const __half*   suh     = nullptr;  // FP16 [nv * 128]
    int8_t*         a_i8    = nullptr;  // dense_ws + a_i8_off
    float*          a_scale = nullptr;  // dense_ws + a_scale_off
    uint32_t*       done    = nullptr;  // dense_ws (1 KiB header)
    uint32_t*       ticket  = nullptr;  // [T] self-resetting arrival counters
    uint32_t        T       = 0u;       // rows of the launch (1 -> gemv_m1_preq packed words)
    uint32_t        hpw     = 0u;       // nv / 8 (heads per wave) in {2, 4}; 0 = no epilogue
    float           eps     = 0.0f;
};

// [W9] Device descriptor of the fused FITQ 2.0 GDN epilogue (hpw == 0: no epilogue).
struct GdnFitq2PreqDev {
    const uint16_t* z         = nullptr;  // BF16 [T, nv * 128]
    const uint16_t* w         = nullptr;  // BF16 [128]
    const uint32_t* sign_in   = nullptr;  // U32 [nv * 4]
    int8_t*         a_i8      = nullptr;  // I8 [T, nv * 128]
    float*          scale_blk = nullptr;  // F32 [T, nv]
    float*          wsuma     = nullptr;  // F32 [T]
    uint32_t*       ticket    = nullptr;  // U32 [T] self-resetting arrival counters
    uint32_t        T         = 0u;
    uint32_t        hpw       = 0u;       // nv / 8 in {2, 4}; 0 = no epilogue
    float           eps       = 0.0f;
};

// BF16 element `i` of a buffer written by OTHER workgroups of this launch: agent-scope relaxed 32-bit atomic load (served by L2,
// never a stale per-WGP L0 line) instead of an acquire fence (global_inv = 0). `p` must be 4 B aligned.
__device__ __forceinline__ float gdn_p28_ld_bf16_coh(const uint16_t* p, uint64_t i) {
    uint32_t* const wp = const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(p) + (i >> 1));
    const uint32_t  v  = __hip_atomic_load(wp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return bf2f(static_cast<uint16_t>(((i & 1u) != 0u) ? (v >> 16) : (v & 0xFFFFu)));
}

// Zero-global_inv last-arriver ticket (workgroup-uniform; the w4_moe_fin_ticket protocol of exl3_w4a8_wmma.hip): every thread
// release-fences its stores at agent scope (write-back only), one LDS-only barrier, thread 0 sanitizes the counter and draws its
// ticket with a relaxed agent-scope fetch-add; the last arriver resets the counter to 0. One more barrier broadcasts the result.
__device__ __forceinline__ bool gdn_p28_ticket_last(uint32_t* ticket, uint32_t limit, uint32_t* s_flag) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    q4_lds_barrier();
    if (threadIdx.x == 0u) {
        const uint32_t v = __hip_atomic_load(ticket, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (v >= limit) (void)atomicCAS(ticket, v, 0u);
        const bool last = __hip_atomic_fetch_add(ticket, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == (limit - 1u);
        if (last) __hip_atomic_store(ticket, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        *s_flag = last ? 1u : 0u;
    }
    q4_lds_barrier();
    return *s_flag != 0u;
}

// k_gated_rmsnorm_had_quant_w14's q4_w4_quant_scales / q4_w4_quant_elem (qwen4_rmsnorm.hip), verbatim.
constexpr float kGdnP28W4AmaxMax = 1.0e20f;

__device__ __forceinline__ void gdn_p28_quant_scales(float amax, float& out_inv_s, float& out_scale) {
    const bool ok = kernels::ink_isfinite(amax) && (amax > 0.0f) && (amax <= kGdnP28W4AmaxMax);
    out_inv_s     = ok ? (127.0f / amax) : 0.0f;
    out_scale     = (kernels::ink_isfinite(amax) && amax <= kGdnP28W4AmaxMax) ? (amax / 127.0f) : 0.0f;
}

__device__ __forceinline__ int8_t gdn_p28_quant_elem(float v, float inv_s) {
    int32_t q = static_cast<int32_t>(rintf(v * inv_s));
    q         = (q > 127) ? 127 : ((q < -127) ? -127 : q);
    return static_cast<int8_t>(q);
}

// k_gated_rmsnorm_had_quant_w14<pq.hpw, pq.T == 1>'s body for token row m (256 threads = 8 waves; wave w owns heads w + 8 c),
// with the head count a kernel-argument-uniform runtime value (c < 4 unrolled + guarded: constant register indices only) and x = the
// BF16 o rows written by the nk workgroups of this launch (coherent loads). Every FP32 expression, its order and the BF16 / transpose
// / WHT / amax / INT8 steps are the reference's (same TU flags: IEEE-strict, contraction off).
// [P29] kDual (512-thread k_gdn_mt_step_preq_p29 only): the two 8-wave halves (wave >> 3) each run this body on their OWN row `m`
// (`act` = the half has a row; half-uniform) against `s_wmax` [16] (half h owns s_wmax[8 h .. 8 h + 7]); every wave of the block
// reaches the one barrier. Per half the thread map (tid & 255, wave & 7), the FP32 sequence and the stores are kDual == false's.
// kDual == false (P28, 256 threads) is the pre-P29 body token for token (act == true, half 0).
template <bool kDual = false>
__device__ __forceinline__ void gdn_p28_preq_row(const uint16_t* __restrict__ x, const GdnPreqDev& pq, uint32_t m, float* s_wmax,
                                                 [[maybe_unused]] bool act = true) {
    const uint32_t tid  = kDual ? (threadIdx.x & 255u) : threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wsl  = kDual ? (threadIdx.x >> 5) : wave;  // s_wmax slot of this wave
    const uint32_t wb   = kDual ? (wsl & 8u) : 0u;            // first s_wmax slot of this half
    const bool     on   = kDual ? act : true;                 // half-uniform
    if (on && pq.done != nullptr && m == 0u) pq.done[tid] = 0u;
    const uint32_t nv = pq.hpw * 8u;
    const uint32_t K  = nv * 128u;

    float4 hr[4];
    float  am = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        hr[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (on && c < pq.hpw) {  // workgroup- (kDual: half-) uniform
            const uint32_t h    = wave + c * 8u;
            const uint64_t base = (static_cast<uint64_t>(m) * nv + h) * 128u;

            // Exact `k_rmsnorm<uint16_t, uint16_t, 32u, true>` reduction order (`col = lane + k * 32`).
            float xs[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                xs[k] = gdn_p28_ld_bf16_coh(x, base + lane + k * 32u);
                ss    = fmaf(xs[k], xs[k], ss);
            }
            ss            = wave32_sum(ss);
            const float r = 1.0f / sqrtf(ss / 128.0f + pq.eps);

            uint16_t yb[4];
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t col = lane + k * 32u;
                const float    zz  = bf2f(pq.z[base + col]);
                const float    sg  = 1.0f / (1.0f + expf(-zz));
                const float    ov  = ((xs[k] * r) * bf2f(pq.w[col])) * sg;
                yb[k]              = static_cast<uint16_t>(f2bf_rne(ov));
            }

            // Transpose wave32 layout from {lane, lane+32, lane+64, lane+96} to {4*lane + 0..3} for WHT-128.
            const uint32_t p01  = static_cast<uint32_t>(yb[0]) | (static_cast<uint32_t>(yb[1]) << 16);
            const uint32_t p23  = static_cast<uint32_t>(yb[2]) | (static_cast<uint32_t>(yb[3]) << 16);
            const int      sb   = static_cast<int>((lane & 7u) * 4u);
            const uint32_t a0   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 0, 32));
            const uint32_t a1   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 1, 32));
            const uint32_t a2   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 2, 32));
            const uint32_t a3   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 3, 32));
            const uint32_t b0   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 0, 32));
            const uint32_t b1   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 1, 32));
            const uint32_t b2   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 2, 32));
            const uint32_t b3   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 3, 32));
            const bool     hi_q = (lane & 16u) != 0u;
            const uint32_t sh   = (lane & 8u) ? 16u : 0u;
            const float4   xt   = make_float4(
                bf2f(static_cast<uint16_t>(((hi_q ? b0 : a0) >> sh) & 0xFFFFu)),
                bf2f(static_cast<uint16_t>(((hi_q ? b1 : a1) >> sh) & 0xFFFFu)),
                bf2f(static_cast<uint16_t>(((hi_q ? b2 : a2) >> sh) & 0xFFFFu)),
                bf2f(static_cast<uint16_t>(((hi_q ? b3 : a3) >> sh) & 0xFFFFu)));

            const uint32_t c4 = h * 128u + lane * 4u;
            const float4   sv = kernels::exl3_dev::ld_f16x4(pq.suh + c4);
            hr[c] = kernels::exl3_dev::had128_sg(make_float4(xt.x * sv.x, xt.y * sv.y, xt.z * sv.z, xt.w * sv.w), lane);
            am    = fmaxf(am, fmaxf(fmaxf(fabsf(hr[c].x), fabsf(hr[c].y)), fmaxf(fabsf(hr[c].z), fabsf(hr[c].w))));
        }
    }

    if (!kernels::ink_isfinite(am)) am = __builtin_inff();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
    if (lane == 0u) s_wmax[wsl] = am;
    q4_lds_barrier();

    float ram = s_wmax[wb];
#pragma unroll
    for (uint32_t ww = 1u; ww < 8u; ++ww) ram = fmaxf(ram, s_wmax[wb + ww]);
    float inv_s = 0.0f;
    float sc    = 0.0f;
    gdn_p28_quant_scales(ram, inv_s, sc);

    uint32_t* const dst_u32 = reinterpret_cast<uint32_t*>(pq.a_i8 + static_cast<uint64_t>(m) * K);
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        if (on && c < pq.hpw) {  // workgroup- (kDual: half-) uniform
            const uint32_t h  = wave + c * 8u;
            const int8_t   q0 = gdn_p28_quant_elem(hr[c].x, inv_s);
            const int8_t   q1 = gdn_p28_quant_elem(hr[c].y, inv_s);
            const int8_t   q2 = gdn_p28_quant_elem(hr[c].z, inv_s);
            const int8_t   q3 = gdn_p28_quant_elem(hr[c].w, inv_s);
            const uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
            if (pq.T == 1u) {  // kPack (gemv_m1_preq words); workgroup-uniform
                const uint32_t rk    = lane & 3u;
                const uint32_t other = static_cast<uint32_t>(__shfl_xor(static_cast<int>(pk), 2, 32));
                if (rk < 2u) {
                    const uint32_t kt               = h * 8u + (lane >> 2);
                    dst_u32[kt * 4u + rk * 2u]      = (pk & 0xFFFFu) | ((other & 0xFFFFu) << 16);
                    dst_u32[kt * 4u + rk * 2u + 1u] = (pk >> 16) | (other & 0xFFFF0000u);
                }
            } else {
                dst_u32[h * 32u + lane] = pk;
            }
        }
    }
    if (on && tid == 0u) pq.a_scale[m] = sc;
}

// [W9] k_gdn_gated_rms_fitq2_quant's per-row body verbatim (qwen4_rmsnorm.hip), 0-bit identical:
// gated RMSNorm (per 128-head) -> BF16 RNE -> register wave32 transpose -> sign_in -> FWHT-128 -> * (1 / sqrtf(128)) ->
// per-head block-128 dynamic A8 quant + scale_blk + wsuma. Zero hr[4] register tile (each head is quantized directly
// inside the c loop -> lower VGPR pressure than EXL3's gdn_p28_preq_row!).
// s_wsuma must hold 32 floats (kDual == false) or 64 floats (kDual == true: half 0 -> [0..31], half 1 -> [32..63]).
template <bool kDual = false>
__device__ __forceinline__ void gdn_w9_fitq2_preq_row(const uint16_t* __restrict__ x, const GdnFitq2PreqDev& fpq,
                                                      uint32_t m, float* s_wsuma, [[maybe_unused]] bool act = true) {
    const uint32_t tid      = kDual ? (threadIdx.x & 255u) : threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wbase    = kDual ? ((threadIdx.x >> 8) * 32u) : 0u;
    const bool     on       = kDual ? act : true;
    const uint32_t nv       = fpq.hpw * 8u;
    const uint32_t K        = nv * 128u;
    const float    inv_s128 = 1.0f / sqrtf(128.0f);

    float wv[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) wv[k] = bf2f(fpq.w[lane + k * 32u]);

    int8_t* const ar     = fpq.a_i8 + static_cast<uint64_t>(m) * K;
    float* const  sc_row = fpq.scale_blk + static_cast<uint64_t>(m) * nv;

#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        if (on && c < fpq.hpw) {
            const uint32_t h    = wave + c * 8u;
            const uint64_t base = (static_cast<uint64_t>(m) * nv + h) * 128u;

            // 1. Exact k_gdn_gated_rms_fitq2_quant gated RMSNorm (coherent loads of o written by peer WGs).
            float xs[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                xs[k] = gdn_p28_ld_bf16_coh(x, base + lane + k * 32u);
                ss    = fmaf(xs[k], xs[k], ss);
            }
            ss            = wave32_sum(ss);
            const float r = 1.0f / sqrtf(ss / 128.0f + fpq.eps);

            uint16_t yb[4];
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t col = lane + k * 32u;
                const float    zz  = bf2f(fpq.z[base + col]);
                const float    sg  = 1.0f / (1.0f + expf(-zz));
                const float    yv  = ((xs[k] * r) * wv[k]) * sg;
                yb[k]              = static_cast<uint16_t>(f2bf_rne(yv));
            }

            // 2. Exact wave32 register transpose {lane, lane+32, lane+64, lane+96} -> {4*lane + 0..3} (0 LDS).
            const uint32_t p01  = static_cast<uint32_t>(yb[0]) | (static_cast<uint32_t>(yb[1]) << 16);
            const uint32_t p23  = static_cast<uint32_t>(yb[2]) | (static_cast<uint32_t>(yb[3]) << 16);
            const int      sb   = static_cast<int>((lane & 7u) * 4u);
            const uint32_t a0   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 0, 32));
            const uint32_t a1   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 1, 32));
            const uint32_t a2   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 2, 32));
            const uint32_t a3   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 3, 32));
            const uint32_t b0   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 0, 32));
            const uint32_t b1   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 1, 32));
            const uint32_t b2   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 2, 32));
            const uint32_t b3   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 3, 32));
            const bool     hi_q = (lane & 16u) != 0u;
            const uint32_t sh   = (lane & 8u) ? 16u : 0u;
            float          v0   = bf2f(static_cast<uint16_t>(((hi_q ? b0 : a0) >> sh) & 0xFFFFu));
            float          v1   = bf2f(static_cast<uint16_t>(((hi_q ? b1 : a1) >> sh) & 0xFFFFu));
            float          v2   = bf2f(static_cast<uint16_t>(((hi_q ? b2 : a2) >> sh) & 0xFFFFu));
            float          v3   = bf2f(static_cast<uint16_t>(((hi_q ? b3 : a3) >> sh) & 0xFFFFu));

            // 3. Exact sign_in + FWHT-128 + per-head block-128 dynamic A8 quant (k_gdn_gated_rms_fitq2_quant verbatim).
            const uint32_t sw = fpq.sign_in[h * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
            if (sw & 1u) v0 = -v0;
            if (sw & 2u) v1 = -v1;
            if (sw & 4u) v2 = -v2;
            if (sw & 8u) v3 = -v3;

            {
                const float t0 = v0 + v1, t1 = v0 - v1;
                const float t2 = v2 + v3, t3 = v2 - v3;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            }
            {
                const float t0 = v0 + v2, t2 = v0 - v2;
                const float t1 = v1 + v3, t3 = v1 - v3;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            }
#pragma unroll
            for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
                const bool  hi = (lane & mask) != 0u;
                const float q0 = __shfl_xor(v0, static_cast<int>(mask));
                const float q1 = __shfl_xor(v1, static_cast<int>(mask));
                const float q2 = __shfl_xor(v2, static_cast<int>(mask));
                const float q3 = __shfl_xor(v3, static_cast<int>(mask));
                v0 = hi ? (q0 - v0) : (v0 + q0);
                v1 = hi ? (q1 - v1) : (v1 + q1);
                v2 = hi ? (q2 - v2) : (v2 + q2);
                v3 = hi ? (q3 - v3) : (v3 + q3);
            }

            v0 *= inv_s128;
            v1 *= inv_s128;
            v2 *= inv_s128;
            v3 *= inv_s128;

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax       = fmaxf(amax, 1e-8f);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));

            const float s_inv = 127.0f / amax;
            const float sc    = amax / 127.0f;

            int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
            int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
            int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
            int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
            if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
            if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

            const uint32_t packed = (static_cast<uint32_t>(q0 & 0xFF)) |
                                    (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                    (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                    (static_cast<uint32_t>(q3 & 0xFF) << 24);
            reinterpret_cast<uint32_t*>(ar + h * 128u)[lane] = packed;

            int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
            if (lane == 0u) {
                sc_row[h]          = sc;
                s_wsuma[wbase + h] = sc * static_cast<float>(lsum);
            }
        }
    }
    q4_lds_barrier();

    if (on && tid == 0u) {
        float wsuma = 0.0f;
        for (uint32_t h = 0u; h < nv; ++h) wsuma += s_wsuma[wbase + h];
        fpq.wsuma[m] = wsuma;
    }
}

template <bool kVec8, bool kAb, bool kFitq2>
__device__ __forceinline__ void gdn_t1_step_p28_body(const uint16_t* __restrict__ qkv_raw,
                                                     [[maybe_unused]] const uint16_t* __restrict__ a_raw,
                                                     [[maybe_unused]] const uint16_t* __restrict__ b_raw,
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
                                                     uint32_t nv,
                                                     [[maybe_unused]] const uint16_t* __restrict__ ab_x,
                                                     [[maybe_unused]] const uint16_t* __restrict__ ab_wa,
                                                     [[maybe_unused]] const uint16_t* __restrict__ ab_wb,
                                                     [[maybe_unused]] const GdnPreqDev& pq,
                                                     [[maybe_unused]] const GdnFitq2PreqDev& fpq) {
    alignas(16) __shared__ float qs[kD];
    alignas(16) __shared__ float ks[kD];
    alignas(16) __shared__ float vs[kGdnT1P28MaxRatio][kD];
    [[maybe_unused]] __shared__ float ab_s[kGdnT1AbMaxRatio][2];
    [[maybe_unused]] __shared__ float s_wmax[8];
    __shared__ uint32_t s_flag;

    const uint32_t hk = blockIdx.x;
    if (hk >= nk) return;  // stall-avoidance padding (block-uniform, before any barrier; never draws a ticket)
    const uint32_t s_id = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s_id];
    const int32_t  t1   = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;  // block-uniform

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t v4    = lane * 4u;
    const uint32_t ratio = nv / nk;
    const uint32_t C     = (2u * nk + nv) * kD;

    const int32_t   rin     = seq_in[s_id];
    const int32_t   ro      = tok_out[t0];
    const uint16_t* qkv_row = qkv_raw + uint64_t(t0) * C;

    // ---------------- Phase A: q / k / every v head (+ a / b dots) -> LDS, ONE barrier ----------------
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
    } else if (wave < 2u + ratio) {
        // V[hk * ratio + rh]: the conv record channels of this head are read and rewritten by this thread only.
        const uint32_t rh = wave - 2u;
        const uint32_t cv = (2u * nk + hk * ratio + rh) * kD + v4;
        float4 vt0;
        uint16_t vh0[4], vh1[4], vh2[4];
        gdn_conv_chan4<kVec8>(qkv_row, conv_w, conv_state, conv_rec_elems, rin, cv, C, vt0, vh0, vh1, vh2);
        if (ro >= 0) gdn_conv_write4<kVec8>(conv_state, conv_rec_elems, ro, cv, C, vh0, vh1, vh2);
        *reinterpret_cast<float4*>(&vs[rh][v4]) = vt0;
    } else if constexpr (kAb) {
        // [P18-W2] a / b projections: units q = 2 * r + (0: a, 1: b) of head hk * ratio + r, round robin over waves 2 + ratio .. 7.
        const uint16_t* xrow = ab_x + uint64_t(uint32_t(t0)) * 2048u;
        const uint32_t  nab  = 6u - ratio;  // >= 2 (host contract ratio <= kGdnT1AbMaxRatio)
        for (uint32_t q = wave - (2u + ratio); q < 2u * ratio; q += nab) {
            const uint32_t  hv = hk * ratio + (q >> 1);
            const uint16_t* wp = ((q & 1u) != 0u ? ab_wb : ab_wa) + uint64_t(hv) * 2048u;
            const float     v  = gdn_ab_dot2048_p18(xrow, wp, lane);
            if (lane == 0u) ab_s[q >> 1][q & 1u] = v;
        }
    }
    q4_lds_barrier();

    // ---------------- Phase C: per v-head, wave = 16-column v tile, zero-LDS ascending __shfl k-reductions ----------------
    const uint32_t v_pair = lane & 3u;
    const uint32_t v_col  = wave * 16u + v_pair * 4u;
    const uint32_t k_grp  = lane >> 2;
    const uint32_t k0     = k_grp * 16u;
    const float4   k4     = *reinterpret_cast<const float4*>(&ks[lane * 4u]);
    const float4   q4     = *reinterpret_cast<const float4*>(&qs[lane * 4u]);

    for (uint32_t rh = 0u; rh < ratio; ++rh) {  // block-uniform
        const uint32_t hv   = hk * ratio + rh;
        const uint64_t hoff = uint64_t(hv) * kD * kD;
        const uint64_t th   = uint64_t(t0) * nv + hv;
        const uint64_t hb   = th * kD;

        float4 s[16];
        if (rin >= 0) {
            const float* sp = gdn_state + uint64_t(rin) * rec_f32 + hoff + v_col;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        float a_val, b_val;
        if constexpr (kAb) {
            a_val = ab_s[rh][0];
            b_val = ab_s[rh][1];
        } else {
            a_val = bf2f(a_raw[th]);
            b_val = bf2f(b_raw[th]);
        }
        const float bt = sigmoid_f32(b_val);
        const float eg = expf(-expf(bf2f(A_log[hv])) * softplus_f32(a_val + bf2f(dt_bias[hv])));

        float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const int    src = static_cast<int>(k_grp * 4u + b);
            const float4 kb  = make_float4(__shfl(k4.x, src, 32), __shfl(k4.y, src, 32),
                                           __shfl(k4.z, src, 32), __shfl(k4.w, src, 32));
            const float kr[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x *= eg;
                sr.y *= eg;
                sr.z *= eg;
                sr.w *= eg;
                kvm_w.x = fmaf(sr.x, kr[c], kvm_w.x);
                kvm_w.y = fmaf(sr.y, kr[c], kvm_w.y);
                kvm_w.z = fmaf(sr.z, kr[c], kvm_w.z);
                kvm_w.w = fmaf(sr.w, kr[c], kvm_w.w);
            }
        }
        float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            kvm.x += __shfl(kvm_w.x, sl, 32);
            kvm.y += __shfl(kvm_w.y, sl, 32);
            kvm.z += __shfl(kvm_w.z, sl, 32);
            kvm.w += __shfl(kvm_w.w, sl, 32);
        }
        const float4 vt    = *reinterpret_cast<const float4*>(&vs[rh][v_col]);
        const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                         (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);

        float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const int    src = static_cast<int>(k_grp * 4u + b);
            const float4 kb  = make_float4(__shfl(k4.x, src, 32), __shfl(k4.y, src, 32),
                                           __shfl(k4.z, src, 32), __shfl(k4.w, src, 32));
            const float4 qb  = make_float4(__shfl(q4.x, src, 32), __shfl(q4.y, src, 32),
                                           __shfl(q4.z, src, 32), __shfl(q4.w, src, 32));
            const float kr[4] = {kb.x, kb.y, kb.z, kb.w};
            const float qr[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x = fmaf(kr[c], delta.x, sr.x);
                sr.y = fmaf(kr[c], delta.y, sr.y);
                sr.z = fmaf(kr[c], delta.z, sr.z);
                sr.w = fmaf(kr[c], delta.w, sr.w);
                oacc_w.x = fmaf(sr.x, qr[c], oacc_w.x);
                oacc_w.y = fmaf(sr.y, qr[c], oacc_w.y);
                oacc_w.z = fmaf(sr.z, qr[c], oacc_w.z);
                oacc_w.w = fmaf(sr.w, qr[c], oacc_w.w);
            }
        }
        if (ro >= 0) {
            float* dp = gdn_state + uint64_t(ro) * rec_f32 + hoff + v_col;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
            }
        }
        float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            oacc.x += __shfl(oacc_w.x, sl, 32);
            oacc.y += __shfl(oacc_w.y, sl, 32);
            oacc.z += __shfl(oacc_w.z, sl, 32);
            oacc.w += __shfl(oacc_w.w, sl, 32);
        }
        if (k_grp == 0u) {
            const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
            const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
            *reinterpret_cast<uint2*>(o + hb + v_col) = make_uint2(p0, p1);
        }
    }

    // ---------------- Epilogue: fused gated RMSNorm + WHT-128 + INT8 of token row t0 (last of its nk workgroups) ----------------
    if constexpr (kFitq2) {
        if (fpq.hpw != 0u) {
            if (gdn_p28_ticket_last(fpq.ticket + uint32_t(t0), nk, &s_flag)) {
                gdn_w9_fitq2_preq_row<false>(o, fpq, uint32_t(t0), qs);
            }
        }
    } else {
        if (pq.hpw != 0u) {  // kernel-argument uniform; every wave of the block reaches it (no early exit in Phase C)
            if (gdn_p28_ticket_last(pq.ticket + uint32_t(t0), nk, &s_flag)) gdn_p28_preq_row(o, pq, uint32_t(t0), s_wmax);
        }
    }
}

template <bool kVec8, bool kAb>
__global__ __launch_bounds__(256)
void k_gdn_t1_step_p28(const uint16_t* __restrict__ qkv_raw,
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
                       uint32_t nv,
                       const uint16_t* __restrict__ ab_x,
                       const uint16_t* __restrict__ ab_wa,
                       const uint16_t* __restrict__ ab_wb,
                       const GdnPreqDev pq) {
    gdn_t1_step_p28_body<kVec8, kAb, false>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, conv_rec_elems,
                                            gdn_state, rec_f32, cu_seqlens, seq_in, tok_out, o, nk, nv, ab_x, ab_wa,
                                            ab_wb, pq, GdnFitq2PreqDev{});
}

template <bool kVec8, bool kAb>
__global__ __launch_bounds__(256)
void k_gdn_t1_step_fitq2_w9(const uint16_t* __restrict__ qkv_raw,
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
                            uint32_t nv,
                            const uint16_t* __restrict__ ab_x,
                            const uint16_t* __restrict__ ab_wa,
                            const uint16_t* __restrict__ ab_wb,
                            const GdnFitq2PreqDev fpq) {
    gdn_t1_step_p28_body<kVec8, kAb, true>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, conv_rec_elems,
                                           gdn_state, rec_f32, cu_seqlens, seq_in, tok_out, o, nk, nv, ab_x, ab_wa,
                                           ab_wb, GdnPreqDev{}, fpq);
}

// ---------------------------------------------------------------------------------------------------------
// [P15-W2] Fused multi-token GDN step (decode / verify / MTP, <= 16 tokens per sequence): conv1d (K = 4) + SiLU ->
// Q/K L2-norm + beta / g -> exact recurrent step, ONE launch, 0-bit-diff vs launch_gdn_conv_qk_beta_g +
// launch_gdn_recurrent_step (== launch_gdn_conv_only + launch_gdn_recurrent_step_from_conv).
// grid (nk [+ pad], num_seqs), block 512 = 16 waves. WG (hk, s) OWNS every conv channel of k-head hk -- Q[hk], K[hk] and
// V[hk * ratio .. + ratio) -- so the conv records are read and rewritten by exactly one thread per channel in program
// order (race-free even when seq_state_in == tok_state_out), as in k_gdn_fused_t1_step.
//   Phase A (waves 0 .. 1 + ratio; one barrier): wave 0 = Q[hk], wave 1 = K[hk], wave 2 + r = V[hk * ratio + r]; lane l
//     owns channels 4 l .. 4 l + 3 (k_gdn_qk_norm's lane layout). The input record is read ONCE, the raw rows of all
//     tokens are prefetched (clamped, branch-free, constant register indices), then per token in order: the
//     k_gdn_conv / k_gdn_conv_vec8 expression (w0 * h0, 3 fmaf, silu_f32, BF16 RNE) on a rolling (h0, h1, h2) window,
//     the record written at tok_state_out[t] >= 0 (k_gdn_conv_vec8's update), and k_gdn_qk_norm's expressions:
//     q = (q * rq) * 1/sqrt(128), k = k * rk (rq / rk = 1 / sqrtf(wave32_sum(dot4) + 1e-6f)), v = the BF16 conv value.
//     Wave 4 computes beta = sigmoid_f32(b) and e^g = expf(-expf(A_log) * softplus_f32(a + dt_bias)) per (token, head).
//     All of it lands in LDS (F32 [16][128] q / k, [2][16][128] v: 32.3 KiB).
//   Phase C (no barriers): wave w = (r = w >> 3, 16-column v tile w & 7) runs k_gdn_recurrent_256wg's per-token body
//     verbatim (register-resident float4 s[16], k_grp / v_pair lane map, ascending xor-free __shfl reductions) on the
//     LDS operands, writing the state record at every tok_state_out[t] >= 0 and o[t]. Waves with r >= ratio exit.
// Host contract: num_tokens <= 16 (so every sequence has <= 16 tokens), ratio = nv / nk in {1, 2}.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kGdnMtMaxT     = 16u;
constexpr uint32_t kGdnMtMaxRatio = 2u;
constexpr uint32_t kGdnMtThreads  = 32u * 8u * kGdnMtMaxRatio;  // 512: one wave per (v-head, 16-column v tile)

// k_gdn_conv's per-channel expression on register operands: w0 * h0, fmaf(w1, h1), fmaf(w2, h2), fmaf(w3, x), silu,
// BF16 RNE (== gdn_conv4_eval_f32 / conv2_step), returned as the F32 value of the BF16 conv output.
__device__ __forceinline__ float gdn_conv4_reg(float h0, float h1, float h2, float xr, uint2 cw) {
    float a = bf_lo(cw.x) * h0;
    a       = fmaf(bf_hi(cw.x), h1, a);
    a       = fmaf(bf_lo(cw.y), h2, a);
    a       = fmaf(bf_hi(cw.y), xr, a);
    return bf2f(f2bf_rne(silu_f32(a)));
}

template <bool kVec8>
__device__ __forceinline__ uint2 gdn_ld4_bf16(const uint16_t* __restrict__ p) {
    if constexpr (kVec8) {
        return *reinterpret_cast<const uint2*>(p);
    } else {
        return make_uint2(uint32_t(p[0]) | (uint32_t(p[1]) << 16), uint32_t(p[2]) | (uint32_t(p[3]) << 16));
    }
}

template <bool kVec8>
__device__ __forceinline__ void gdn_st4_bf16(uint16_t* __restrict__ p, uint2 v) {
    if constexpr (kVec8) {
        *reinterpret_cast<uint2*>(p) = v;
    } else {
        p[0] = uint16_t(v.x);
        p[1] = uint16_t(v.x >> 16);
        p[2] = uint16_t(v.y);
        p[3] = uint16_t(v.y >> 16);
    }
}

// [P16-W12] kMaxT (MAGNETO_Q4_GDN_STEP_W12, default 1): LDS / register capacity in tokens per sequence. The host dispatches
// the smallest of {1, 4, 8, 16} that holds batch.num_tokens (>= every sequence's length), so the LDS shrinks from
// 32,896 B (kMaxT = 16) to 16,512 / 8,256 / 2,064 B and the Phase A prefetch from xr[16] + ro[16] (48 VGPRs) to
// xr[kMaxT] + ro[kMaxT]. Every per-token FP32 operation and its order is unchanged: kMaxT < 16 is 0-bit-diff vs kMaxT = 16
// (and therefore vs launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step) whenever every sequence has <= kMaxT tokens.
// kMaxT = 16 is the pre-W12 kernel up to the Phase C vt / q4 LDS-read reorder shared by every kMaxT (same values / FP ops).
// The launch-bounds 2nd argument is amdgpu_waves_per_eu: 512 threads already imply >= 4 waves / SIMD, so 1 / 2 are hints
// LLVM may ignore; the occupancy gain of kMaxT <= 8 comes from the LDS (<= 16.5 KiB) and the smaller Phase A prefetch.
// kMaxT = 1: nt is the constant 1, so the `#pragma unroll 1` Phase C loop has trip count 1 and folds to straight-line code.

// [P18-W2] kAb == true (k_q4_gdn_ab_mt_step_p18): the gdn_in_a / gdn_in_b projections ([T, nv] BF16, `k_q4_gdn_ab_bf16`) are computed
// INSIDE this launch instead of being read from a_raw / b_raw (both unused, nullptr allowed). Phase A's otherwise idle waves
// (wave >= 2 + ratio; wave 4 used to be the only beta / e^g wave) take the (head r, token t) units u = r * nt + t round robin
// (u = wave - 2 - ratio, += 14 - ratio): per unit a = dot(x[t0 + t], w_a[hv]), b = dot(x[t0 + t], w_b[hv]) via gdn_ab_dot2048_p18
// (0-bit-diff vs the separate k_q4_gdn_ab_bf16 launch), then the SAME beta / e^g expressions on those F32 values. They run
// concurrently with the conv waves; no extra barrier. Host contract: hidden == 2048, x / w_a / w_b 16 B aligned, ratio * nt <= 32.
// Everything else is the P15-W2 / P16-W12 kernel verbatim. The wrappers below carry the launch bounds.
// [P25] kTree == true (k_gdn_tree_mt_step_p25): the batch is ONE sequence whose rows are the nodes of a topological token tree
// (`tree_parent` = I32 [16] parents, parent[0] = -1). Row t starts from parent[t]'s state instead of row t - 1's:
//   Phase A (conv): when parent[t] != t - 1 the rolling (h0, h1, h2) window is reloaded from parent[t]'s conv record
//     (tok_out[t0 + parent[t]], written by THIS thread at iteration parent[t]: a same-thread read-after-write, no sync);
//   Phase C (S): when parent[t] != t - 1 the register-resident s[16] is reloaded from parent[t]'s state record (written by
//     THIS lane at iteration parent[t]; same lane map). parent[t] == t - 1 (the chain) keeps the registers: zero reload.
// Every per-row FP32 expression and its order is the kTree == false body's, so row t is bit-identical to sequential T = 1
// decode of t's root path. kTree == false generates exactly the previous code (the reload blocks are `if constexpr`).
// [P29] kPreq == true (k_gdn_mt_step_preq_p29, non-tree, MAGNETO_Q4_GDN_MT_PREQ_P29): the fused Q4GdnPreqOut epilogue (gated RMSNorm
// + WHT-128 + per-row INT8 of k_gated_rmsnorm_had_quant_w14 into dense_ws) runs AFTER the Phase C token loop, outside the block that
// owns float4 s[16] (dead there: the epilogue's hr[4] / xs reuse its VGPRs). Waves with r >= ratio skip Phase C instead of exiting,
// so all 16 waves reach the epilogue's workgroup barriers. Per token row t0 + t, every workgroup (hk) of the sequence release-fences
// its o stores at agent scope and draws ticket[t0 + t] (thread t: sanitize >= nk, relaxed agent fetch-add, the last arriver resets
// it to 0); the last arriver of each row re-reads the row's BF16 o through agent-scope atomic loads (no acquire fence ->
// global_inv = 0) and quantizes it, two rows per pass (waves 0-7 / 8-15). kPreq == false generates exactly the previous code.
template <bool kVec8, uint32_t kMaxT, bool kAb, bool kTree = false, bool kPreq = false, bool kFitq2 = false>
__device__ __forceinline__ void gdn_mt_step_body(const uint16_t* __restrict__ qkv_raw,
                         [[maybe_unused]] const uint16_t* __restrict__ a_raw,
                         [[maybe_unused]] const uint16_t* __restrict__ b_raw,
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
                         uint32_t nv,
                         [[maybe_unused]] const uint16_t* __restrict__ ab_x,
                         [[maybe_unused]] const uint16_t* __restrict__ ab_wa,
                         [[maybe_unused]] const uint16_t* __restrict__ ab_wb,
                         [[maybe_unused]] const int32_t* __restrict__ tree_parent = nullptr,
                         [[maybe_unused]] const GdnPreqDev& pq = GdnPreqDev{},
                         [[maybe_unused]] const GdnFitq2PreqDev& fpq = GdnFitq2PreqDev{}) {
    static_assert(kMaxT >= 1u && kMaxT <= kGdnMtMaxT, "k_gdn_fused_mt_step: kMaxT in [1, 16]");
    static_assert(kGdnMtMaxRatio * kMaxT <= 32u, "beta / e^g: one (head, token) entry per lane of wave 4");
    static_assert(!(kTree && (kPreq || kFitq2)), "fused preq epilogue is non-tree only");
    static_assert(!(kPreq && kFitq2), "epilogue is EXL3 or FITQ2");
    static_assert(!(kPreq || kFitq2) || (kMaxT <= 16u && kGdnMtThreads == 512u),
                  "epilogue: <= 16 ticket rows (one per thread), 2 x 8-wave halves");
    alignas(16) __shared__ float qs[kMaxT][kD];                  // kMaxT * 512 B ( 8 KiB at kMaxT = 16)
    alignas(16) __shared__ float ks[kMaxT][kD];                  // kMaxT * 512 B ( 8 KiB)
    alignas(16) __shared__ float vs[kGdnMtMaxRatio][kMaxT][kD];  // kMaxT * 1 KiB (16 KiB)
    __shared__ float bts[kGdnMtMaxRatio][kMaxT];
    __shared__ float egs[kGdnMtMaxRatio][kMaxT];

    const uint32_t hk = blockIdx.x;
    if (hk >= nk) return;  // stall-avoidance padding (block-uniform, before the barrier)
    const uint32_t s_id = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s_id];
    const int32_t  t1   = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;  // block-uniform
    // <= kMaxT by the host contract (num_tokens <= kMaxT); the clamp only keeps LDS indices in bounds. kMaxT = 1: t1 - t0
    // >= 1 above, so nt is the compile-time 1 (wave 4's lane / nt, lane % nt and the Phase C loop fold).
    const uint32_t nt    = (kMaxT == 1u) ? 1u
                           : (static_cast<uint32_t>(t1 - t0) < kMaxT) ? static_cast<uint32_t>(t1 - t0)
                                                                       : kMaxT;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t ratio = nv / nk;
    const uint32_t C     = (2u * nk + nv) * kD;
    const int32_t  rin   = seq_in[s_id];

    // ---------------- Phase A: conv (+ record update) + qk-norm / v, beta / g, all tokens -> LDS ----------------
    if (wave < 2u + ratio) {
        const uint32_t ch0 = ((wave == 0u)   ? hk * kD
                              : (wave == 1u) ? (nk + hk) * kD
                                             : (2u * nk + hk * ratio + (wave - 2u)) * kD) +
                             lane * 4u;
        // Conv taps of the lane's 4 channels: cw[j] = conv_w[ch0 + j][0..3].
        const uint16_t* wp = conv_w + uint64_t(ch0) * 4u;
        const uint2     cw0 = gdn_ld4_bf16<kVec8>(wp);
        const uint2     cw1 = gdn_ld4_bf16<kVec8>(wp + 4u);
        const uint2     cw2 = gdn_ld4_bf16<kVec8>(wp + 8u);
        const uint2     cw3 = gdn_ld4_bf16<kVec8>(wp + 12u);
        // Input record (oldest .. newest), read once before any write of this thread.
        uint2 h0 = make_uint2(0u, 0u), h1 = h0, h2 = h0;
        if (rin >= 0) {
            const uint16_t* sp = conv_state + uint64_t(rin) * conv_rec_elems + ch0;
            h0 = gdn_ld4_bf16<kVec8>(sp);
            h1 = gdn_ld4_bf16<kVec8>(sp + C);
            h2 = gdn_ld4_bf16<kVec8>(sp + 2u * C);
        }
        // Prefetch every token's raw row and output record index (clamped => always in-bounds, constant indices).
        uint2   xr[kMaxT];
        int32_t ro[kMaxT];
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            const uint32_t tt = (t < nt) ? t : (nt - 1u);
            xr[t]             = gdn_ld4_bf16<kVec8>(qkv_raw + uint64_t(uint32_t(t0) + tt) * C + ch0);
            ro[t]             = tok_out[uint32_t(t0) + tt];
        }
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            if (t < nt) {  // block-uniform (guard keeps compile-time unroll so xr/ro stay register-resident)
                if constexpr (kTree) {
                    // [P25] non-chain node: its conv window is parent[t]'s record (written by this thread at iteration
                    // parent[t] < t; scalar, block-uniform index; no indexed private array).
                    if (t > 0u) {
                        const int32_t par = tree_parent[t];
                        if (par != int32_t(t) - 1) {
                            const int32_t pr = (par >= 0) ? tok_out[uint32_t(t0) + uint32_t(par)] : rin;
                            if (pr >= 0) {
                                const uint16_t* sp = conv_state + uint64_t(pr) * conv_rec_elems + ch0;
                                h0                 = gdn_ld4_bf16<kVec8>(sp);
                                h1                 = gdn_ld4_bf16<kVec8>(sp + C);
                                h2                 = gdn_ld4_bf16<kVec8>(sp + 2u * C);
                            } else {
                                h0 = make_uint2(0u, 0u);
                                h1 = h0;
                                h2 = h0;
                            }
                        }
                    }
                }
                const uint2  x   = xr[t];
                const float4 out = make_float4(gdn_conv4_reg(bf_lo(h0.x), bf_lo(h1.x), bf_lo(h2.x), bf_lo(x.x), cw0),
                                               gdn_conv4_reg(bf_hi(h0.x), bf_hi(h1.x), bf_hi(h2.x), bf_hi(x.x), cw1),
                                               gdn_conv4_reg(bf_lo(h0.y), bf_lo(h1.y), bf_lo(h2.y), bf_lo(x.y), cw2),
                                               gdn_conv4_reg(bf_hi(h0.y), bf_hi(h1.y), bf_hi(h2.y), bf_hi(x.y), cw3));
                h0 = h1;
                h1 = h2;
                h2 = x;
                if (ro[t] >= 0) {
                    uint16_t* op = conv_state + uint64_t(ro[t]) * conv_rec_elems + ch0;
                    gdn_st4_bf16<kVec8>(op, h0);
                    gdn_st4_bf16<kVec8>(op + C, h1);
                    gdn_st4_bf16<kVec8>(op + 2u * C, h2);
                }
                if (wave == 0u) {
                    const float rq = 1.0f / sqrtf(wave32_sum(dot4(out, out)) + 1e-6f);
                    *reinterpret_cast<float4*>(&qs[t][lane * 4u]) =
                        make_float4((out.x * rq) * kInvSqrtD, (out.y * rq) * kInvSqrtD, (out.z * rq) * kInvSqrtD,
                                    (out.w * rq) * kInvSqrtD);
                } else if (wave == 1u) {
                    const float rk = 1.0f / sqrtf(wave32_sum(dot4(out, out)) + 1e-6f);
                    *reinterpret_cast<float4*>(&ks[t][lane * 4u]) =
                        make_float4(out.x * rk, out.y * rk, out.z * rk, out.w * rk);
                } else {
                    *reinterpret_cast<float4*>(&vs[wave - 2u][t][lane * 4u]) = out;
                }
            }
        }
    } else if constexpr (kAb) {
        // [P18-W2] fused gdn_ab: waves 2 + ratio .. 15 share the ratio * nt (head, token) units (each wave-uniform).
        const uint32_t nd = 14u - ratio;
        for (uint32_t u = wave - (2u + ratio); u < ratio * nt; u += nd) {
            const uint32_t r  = u / nt;
            const uint32_t t  = u % nt;
            const uint32_t hv = hk * ratio + r;
            const uint16_t* xrow = ab_x + uint64_t(uint32_t(t0) + t) * 2048u;
            const float a_v      = gdn_ab_dot2048_p18(xrow, ab_wa + uint64_t(hv) * 2048u, lane);
            const float b_v      = gdn_ab_dot2048_p18(xrow, ab_wb + uint64_t(hv) * 2048u, lane);
            if (lane == 0u) {
                bts[r][t]      = sigmoid_f32(b_v);
                const float gg = -expf(bf2f(A_log[hv])) * softplus_f32(a_v + bf2f(dt_bias[hv]));
                egs[r][t]      = expf(gg);
            }
        }
    } else if (wave == 4u) {
        // beta / e^g per (head r, token t): ratio * nt <= 32 entries, one per lane.
        if (lane < ratio * nt) {
            const uint32_t r  = lane / nt;
            const uint32_t t  = lane % nt;
            const uint32_t hv = hk * ratio + r;
            const uint64_t th = uint64_t(uint32_t(t0) + t) * nv + hv;
            bts[r][t]         = sigmoid_f32(bf2f(b_raw[th]));
            const float gg    = -expf(bf2f(A_log[hv])) * softplus_f32(bf2f(a_raw[th]) + bf2f(dt_bias[hv]));
            egs[r][t]         = expf(gg);
        }
    }
    q4_lds_barrier();

    // ---------------- Phase C: k_gdn_recurrent_256wg's per-token body, one wave per (head, v tile) ----------------
    const uint32_t     r       = wave >> 3;
    constexpr bool     kHasEpi = kPreq || kFitq2;
    if constexpr (!kHasEpi) {
        if (r >= ratio) return;  // wave-uniform; no barrier follows
    }
    // [P29/W9] kHasEpi: waves r >= ratio (ratio == 1) must reach the epilogue barriers, so they skip Phase C (no state load,
    // zero token iterations, no store) instead of exiting. kHasEpi == false: pc is the constant true.
    const bool     pc     = kHasEpi ? (r < ratio) : true;  // wave-uniform
    const uint32_t nt_c   = pc ? nt : 0u;
    const uint32_t hv     = hk * ratio + r;
    const uint32_t v_tile = wave & 7u;
    const uint32_t v_pair = lane & 3u;
    const uint32_t v_col  = v_tile * 16u + v_pair * 4u;
    const uint32_t k_grp  = lane >> 2;
    const uint32_t k0     = k_grp * 16u;
    const uint64_t hoff   = uint64_t(hv) * kD * kD;

    float4 s[16];
    if (pc && rin >= 0) {
        const float* sp = gdn_state + uint64_t(rin) * rec_f32 + hoff + v_col;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

#pragma unroll 1
    for (uint32_t t = 0u; t < nt_c; ++t) {
        if constexpr (kTree) {
            // [P25] non-chain node: S = parent[t]'s state record (this lane stored exactly these elements at iteration
            // parent[t] < t); wave-uniform branch, constant register indices.
            if (t > 0u) {
                const int32_t par = tree_parent[t];
                if (par != int32_t(t) - 1) {
                    const int32_t pr = (par >= 0) ? tok_out[uint32_t(t0) + uint32_t(par)] : rin;
                    if (pr >= 0) {
                        const float* sp = gdn_state + uint64_t(pr) * rec_f32 + hoff + v_col;
#pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
                        }
                    } else {
#pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
        }
        const uint64_t th = uint64_t(uint32_t(t0) + t) * nv + hv;
        const uint64_t hb = th * kD;
        // [P16-W12] vt / q4 are read from LDS where first needed (delta / the o loop), not here: 8 fewer VGPRs live across
        // the k^T S pass (pure LDS-read reorder; every value and FP op unchanged).
        const float4   k4 = *reinterpret_cast<const float4*>(&ks[t][lane * 4u]);
        const float    eg = egs[r][t];
        const float    bt = bts[r][t];
        const int32_t  rot = tok_out[uint32_t(t0) + t];

        float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const int    src = static_cast<int>(k_grp * 4u + b);
            const float4 kb  = make_float4(__shfl(k4.x, src, 32), __shfl(k4.y, src, 32),
                                           __shfl(k4.z, src, 32), __shfl(k4.w, src, 32));
            const float kr[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x *= eg;
                sr.y *= eg;
                sr.z *= eg;
                sr.w *= eg;
                kvm_w.x = fmaf(sr.x, kr[c], kvm_w.x);
                kvm_w.y = fmaf(sr.y, kr[c], kvm_w.y);
                kvm_w.z = fmaf(sr.z, kr[c], kvm_w.z);
                kvm_w.w = fmaf(sr.w, kr[c], kvm_w.w);
            }
        }
        float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            kvm.x += __shfl(kvm_w.x, sl, 32);
            kvm.y += __shfl(kvm_w.y, sl, 32);
            kvm.z += __shfl(kvm_w.z, sl, 32);
            kvm.w += __shfl(kvm_w.w, sl, 32);
        }
        const float4 vt    = *reinterpret_cast<const float4*>(&vs[r][t][v_col]);
        const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                         (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);
        const float4 q4    = *reinterpret_cast<const float4*>(&qs[t][lane * 4u]);

        float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const int    src = static_cast<int>(k_grp * 4u + b);
            const float4 kb  = make_float4(__shfl(k4.x, src, 32), __shfl(k4.y, src, 32),
                                           __shfl(k4.z, src, 32), __shfl(k4.w, src, 32));
            const float4 qb  = make_float4(__shfl(q4.x, src, 32), __shfl(q4.y, src, 32),
                                           __shfl(q4.z, src, 32), __shfl(q4.w, src, 32));
            const float kr[4] = {kb.x, kb.y, kb.z, kb.w};
            const float qr[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x = fmaf(kr[c], delta.x, sr.x);
                sr.y = fmaf(kr[c], delta.y, sr.y);
                sr.z = fmaf(kr[c], delta.z, sr.z);
                sr.w = fmaf(kr[c], delta.w, sr.w);
                oacc_w.x = fmaf(sr.x, qr[c], oacc_w.x);
                oacc_w.y = fmaf(sr.y, qr[c], oacc_w.y);
                oacc_w.z = fmaf(sr.z, qr[c], oacc_w.z);
                oacc_w.w = fmaf(sr.w, qr[c], oacc_w.w);
            }
        }
        if (rot >= 0) {
            float* dp = gdn_state + uint64_t(rot) * rec_f32 + hoff + v_col;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
            }
        }
        float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            oacc.x += __shfl(oacc_w.x, sl, 32);
            oacc.y += __shfl(oacc_w.y, sl, 32);
            oacc.z += __shfl(oacc_w.z, sl, 32);
            oacc.w += __shfl(oacc_w.w, sl, 32);
        }
        if (k_grp == 0u) {
            const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
            const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
            *reinterpret_cast<uint2*>(o + hb + v_col) = make_uint2(p0, p1);
        }
    }

    // ---------------- [P29] Epilogue: fused gated RMSNorm + WHT-128 + INT8 of the rows this workgroup arrives last on ----------------
    // s[16] is dead here (last use: the final iteration's record store / o accumulation above).
    if constexpr (kPreq) {
        __shared__ uint32_t s_last[kMaxT];  // 1 = this workgroup is the last arriver of row t0 + t
        __shared__ float    s_wmax[16];     // gdn_p28_preq_row<true>: [8 h + wave] per half h
        if (pq.hpw != 0u) {                 // kernel-argument uniform (the host only launches this kernel with an epilogue)
            // Every thread's o stores (all nt rows) -> agent scope (write-back only, no invalidate), then one LDS-only barrier
            // orders them before the ticket draws of this workgroup (gdn_p28_ticket_last's protocol, one row per thread t < nt).
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            q4_lds_barrier();
            if (tid < nt) {
                const uint32_t row  = uint32_t(t0) + tid;
                bool           last = false;
                if (row < pq.T) {  // ticket [T] bound (host contract: one sequence, cu_seqlens = {0, T})
                    uint32_t* const tk = pq.ticket + row;
                    const uint32_t  v  = __hip_atomic_load(tk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (v >= nk) (void)atomicCAS(tk, v, 0u);
                    last = __hip_atomic_fetch_add(tk, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == (nk - 1u);
                    if (last) __hip_atomic_store(tk, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_last[tid] = last ? 1u : 0u;
            }
            q4_lds_barrier();
            uint32_t mask = 0u;  // workgroup-uniform (LDS broadcast after the barrier)
#pragma unroll
            for (uint32_t t = 0u; t < kMaxT; ++t) {
                if (t < nt && s_last[t] != 0u) mask |= 1u << t;
            }
            // Uniform by construction; make it an SGPR so the pass loop (and its barriers) is scalar control flow.
#if defined(__HIP_DEVICE_COMPILE__)
            mask = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mask)));
#endif
            // Two rows per pass: waves 0-7 quantize row ta, waves 8-15 row tb (if any). One barrier inside the row body, one
            // between passes (s_wmax reuse).
            const bool hi = (tid >> 8) != 0u;  // half-uniform
#pragma unroll 1
            while (mask != 0u) {
                const uint32_t ta = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= mask - 1u;
                const bool     has_b = mask != 0u;
                const uint32_t tb    = has_b ? static_cast<uint32_t>(__builtin_ctz(mask)) : ta;
                if (has_b) mask &= mask - 1u;
                gdn_p28_preq_row<true>(o, pq, uint32_t(t0) + (hi ? tb : ta), s_wmax, !hi || has_b);
                if (mask != 0u) q4_lds_barrier();
            }
        }
    }

    // ---------------- [W9] Epilogue: fused FITQ 2.0 gated RMSNorm + sign_in + FWHT-128 + block-128 A8 quant ----------------
    if constexpr (kFitq2) {
        __shared__ uint32_t s_last[kMaxT];
        if (fpq.hpw != 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            q4_lds_barrier();
            if (tid < nt) {
                const uint32_t row  = uint32_t(t0) + tid;
                bool           last = false;
                if (row < fpq.T) {
                    uint32_t* const tk = fpq.ticket + row;
                    const uint32_t  v  = __hip_atomic_load(tk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (v >= nk) (void)atomicCAS(tk, v, 0u);
                    last = __hip_atomic_fetch_add(tk, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == (nk - 1u);
                    if (last) __hip_atomic_store(tk, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_last[tid] = last ? 1u : 0u;
            }
            q4_lds_barrier();
            uint32_t mask = 0u;
#pragma unroll
            for (uint32_t t = 0u; t < kMaxT; ++t) {
                if (t < nt && s_last[t] != 0u) mask |= 1u << t;
            }
#if defined(__HIP_DEVICE_COMPILE__)
            mask = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mask)));
#endif
            // Two rows per pass reusing dead qs[0][0..63] as s_wsuma[2][32] (0 extra LDS bytes!).
            const bool hi = (tid >> 8) != 0u;
#pragma unroll 1
            while (mask != 0u) {
                const uint32_t ta = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= mask - 1u;
                const bool     has_b = mask != 0u;
                const uint32_t tb    = has_b ? static_cast<uint32_t>(__builtin_ctz(mask)) : ta;
                if (has_b) mask &= mask - 1u;
                gdn_w9_fitq2_preq_row<true>(o, fpq, uint32_t(t0) + (hi ? tb : ta), &qs[0][0], !hi || has_b);
                if (mask != 0u) q4_lds_barrier();
            }
        }
    }
}

// [P15-W2 / P16-W12] The unfused-ab kernel: a_raw / b_raw come from k_q4_gdn_ab_bf16. Thin wrapper over gdn_mt_step_body<.., false>.
template <bool kVec8, uint32_t kMaxT = kGdnMtMaxT>
__global__ __launch_bounds__(kGdnMtThreads, (kMaxT <= 8u) ? 2 : 1)
void k_gdn_fused_mt_step(const uint16_t* __restrict__ qkv_raw,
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
    gdn_mt_step_body<kVec8, kMaxT, false>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, conv_rec_elems, gdn_state,
                                          rec_f32, cu_seqlens, seq_in, tok_out, o, nk, nv, nullptr, nullptr, nullptr);
}

// [P18-W2] k_q4_gdn_ab_mt_step_p18: k_q4_gdn_ab_bf16 + k_gdn_fused_mt_step in ONE launch (0-bit-diff on conv records, state, o).
template <bool kVec8, uint32_t kMaxT>
__global__ __launch_bounds__(kGdnMtThreads, (kMaxT <= 8u) ? 2 : 1)
void k_q4_gdn_ab_mt_step_p18(const uint16_t* __restrict__ qkv_raw,
                             const uint16_t* __restrict__ x,
                             const uint16_t* __restrict__ w_a,
                             const uint16_t* __restrict__ w_b,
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
    gdn_mt_step_body<kVec8, kMaxT, true>(qkv_raw, nullptr, nullptr, conv_w, A_log, dt_bias, conv_state, conv_rec_elems, gdn_state,
                                         rec_f32, cu_seqlens, seq_in, tok_out, o, nk, nv, x, w_a, w_b);
}

// [P29] k_gdn_mt_step_preq_p29: k_gdn_fused_mt_step (kAb == false: a_raw / b_raw) or k_q4_gdn_ab_mt_step_p18 (kAb == true: x / w_a /
// w_b) + the fused Q4GdnPreqOut epilogue (gdn_mt_step_body kPreq). Same grid / block / launch bounds as the plain kernels.
template <bool kVec8, uint32_t kMaxT, bool kAb>
__global__ __launch_bounds__(kGdnMtThreads, (kMaxT <= 8u) ? 2 : 1)
void k_gdn_mt_step_preq_p29(const uint16_t* __restrict__ qkv_raw,
                            const uint16_t* __restrict__ a_raw,
                            const uint16_t* __restrict__ b_raw,
                            const uint16_t* __restrict__ x,
                            const uint16_t* __restrict__ w_a,
                            const uint16_t* __restrict__ w_b,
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
                            uint32_t nv,
                            const GdnPreqDev pq) {
    gdn_mt_step_body<kVec8, kMaxT, kAb, false, true>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, conv_rec_elems,
                                                     gdn_state, rec_f32, cu_seqlens, seq_in, tok_out, o, nk, nv, x, w_a, w_b,
                                                     nullptr, pq);
}

// [W9] k_gdn_mt_step_fitq2_w9: k_gdn_fused_mt_step (kAb == false) or k_q4_gdn_ab_mt_step_p18 (kAb == true) + fused
// FITQ 2.0 gated RMSNorm + sign_in + FWHT-128 + block-128 A8 quant epilogue (supports any num_seqs >= 1, 1 <= T <= 16).
template <bool kVec8, uint32_t kMaxT, bool kAb>
__global__ __launch_bounds__(kGdnMtThreads, (kMaxT <= 8u) ? 2 : 1)
void k_gdn_mt_step_fitq2_w9(const uint16_t* __restrict__ qkv_raw,
                            const uint16_t* __restrict__ a_raw,
                            const uint16_t* __restrict__ b_raw,
                            const uint16_t* __restrict__ x,
                            const uint16_t* __restrict__ w_a,
                            const uint16_t* __restrict__ w_b,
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
                            uint32_t nv,
                            const GdnFitq2PreqDev fpq) {
    gdn_mt_step_body<kVec8, kMaxT, kAb, false, false, true>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state,
                                                            conv_rec_elems, gdn_state, rec_f32, cu_seqlens, seq_in,
                                                            tok_out, o, nk, nv, x, w_a, w_b, nullptr, GdnPreqDev{}, fpq);
}

// [P25] Tree-mode wrapper (see gdn_mt_step_body kTree): kAb selects the fused a / b projections (x / w_a / w_b) exactly like
// k_q4_gdn_ab_mt_step_p18, otherwise a_raw / b_raw are read like k_gdn_fused_mt_step. `tree` = the I32 tree descriptor.
template <bool kVec8, uint32_t kMaxT, bool kAb>
__global__ __launch_bounds__(kGdnMtThreads, (kMaxT <= 8u) ? 2 : 1)
void k_gdn_tree_mt_step_p25(const uint16_t* __restrict__ qkv_raw,
                            const uint16_t* __restrict__ a_raw,
                            const uint16_t* __restrict__ b_raw,
                            const uint16_t* __restrict__ x,
                            const uint16_t* __restrict__ w_a,
                            const uint16_t* __restrict__ w_b,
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
                            const int32_t* __restrict__ tree,
                            uint16_t* __restrict__ o,
                            uint32_t nk,
                            uint32_t nv) {
    gdn_mt_step_body<kVec8, kMaxT, kAb, true>(qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, conv_rec_elems, gdn_state,
                                              rec_f32, cu_seqlens, seq_in, tok_out, o, nk, nv, x, w_a, w_b,
                                              tree + kQ4TreeOffParent);
}

// ---------------------------------------------------------------------------------------------------------
// [P29W3] k_q4_gdn_ab_mt_step_p29w3 (MAGNETO_Q4_GDN_MT_P29W3, default 1): k_q4_gdn_ab_mt_step_p18<true, kMaxT <= 8> split over 4
// x 128-thread workgroups per (k-head, sequence) instead of one 512-thread workgroup. grid (gx * 4, num_seqs), gx = the P18 grid
// (same stall-avoidance padding, same total wave count), block 128 = 4 waves; hk = blockIdx.x >> 2, sub = blockIdx.x & 3.
// Host contract (gdn_mt_p29w3_shape_ok): 2 <= num_tokens <= 8 (so every sequence has nt <= 8), nk in {8, 16}, nv == 2 nk
// (ratio 2), kVec8 (8 B conv / qkv vectors), hidden == 2048 with 16 B aligned x / w_a / w_b (P18's), no Q4GdnPreqOut.
//   Phase A (every workgroup of the k-head, redundantly): wave 0 = Q[hk], wave 1 = K[hk], wave 2 + r = V[2 hk + r]; per token the
//     P18 Phase A expressions verbatim (conv4 + SiLU + BF16 RNE on the rolling window, q / k L2-norm, v) -> LDS qs / ks / vs.
//     ALL subs read the initial conv record `rin`; ONLY sub 0 writes the conv records tok_out[t] >= 0 (identical values).
//   Phase B (same waves, after their Phase A): wave w owns ONE weight row of (w_a[2 hk], w_b[2 hk], w_a[2 hk + 1], w_b[2 hk + 1])
//     (r = w >> 1, b = w & 1), held in registers, and streams it against x[t0 + t] for every token: gdn_ab_dot2048_p18's exact
//     chain (bf_dot8_f4 -> wave32_sum per 256-element chunk -> ascending chunk sum -> BF16 RNE). Lane 0 writes bts[r][t] (b row:
//     sigmoid_f32) or egs[r][t] (a row: expf(-expf(A_log) * softplus_f32(a + dt_bias))): a feeds only e^g, b only beta, so no
//     wave needs another's result.
//   ONE q4_lds_barrier.
//   Phase C: wave (sub, w) runs the P18 Phase C unit vr = 4 sub + w (r = vr >> 3, 16-column v tile vr & 7) -- the register-
//     resident float4 s[16] update, the ascending v_pair + 4 w __shfl reductions, the S record / o stores verbatim -- except that
//     the k / q broadcasts (P18: __shfl of the lane-owned float4 k4 / q4 from lane 4 k_grp + b) are float4 LDS loads of the same
//     elements ks / qs[t][16 k_grp + 4 b .. + 3]: identical operands, so o / S / conv records are 0-bit-diff vs P18.
// In-place records (tok_out[t] == rin for some t < nt: the production non-verify layout, the segment's last token rewrites its
// input record): sub 0's conv record write would race with subs 1-3's reads of `rin` (different workgroups, no ordering). Such a
// sequence is detected block-uniformly from tok_out; subs 1-3 exit before touching conv_state, and sub 0 runs all 16 Phase C units
// in 4 rounds (vr = 4 round + w; s[16] reloaded per round; units own disjoint S slices, so per-unit read-then-write order is
// P18's). Out-of-place / cold sequences take the 4-workgroup path.
// PRIV = 0: register arrays indexed by unrolled compile-time indices only. LDS 16,512 B; q4_lds_barrier only (no global_inv).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kGdnP29w3MaxT    = kQ4GdnMtP29w3MaxT;  // 8
constexpr uint32_t kGdnP29w3Subs    = kQ4GdnMtP29w3Subs;  // 4 workgroups per (k-head, sequence)
constexpr uint32_t kGdnP29w3Threads = 128u;              // 4 waves
constexpr uint32_t kGdnP29w3Ratio   = 2u;
static_assert(kGdnP29w3MaxT <= kGdnMtMaxT && kGdnP29w3Ratio <= kGdnMtMaxRatio, "P29W3: inside the P18 kernel's contract");
static_assert(kGdnP29w3Subs * (kGdnP29w3Threads / 32u) == kGdnP29w3Ratio * 8u,
              "P29W3: 4 subs x 4 waves == the 16 (v-head, 16-column v tile) units of P18");
static_assert(kGdnP29w3Threads / 32u == 2u + kGdnP29w3Ratio, "P29W3: Phase A = Q, K, V0, V1 waves; Phase B = 2 ratio a / b rows");

// gdn_ab_dot2048_p18 with the weight row already in registers (wv[c] = w4[c * 32 + lane]): the same per-chunk unpack / bf_dot8_f4 /
// wave32_sum and the same ascending chunk sum + BF16 RNE -> bit-identical value. Lane-uniform result.
__device__ __forceinline__ float gdn_ab_dot2048_wreg_p29w3(const uint16_t* __restrict__ xrow, const uint4 (&wv)[8],
                                                           uint32_t lane) {
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xrow);
    uint4                     xv[8];
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) xv[c] = x4[c * 32u + lane];
    float part[8];
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        float4 x0, x1, w0, w1;
        kernels::bf_unpack8_f4(xv[c], x0, x1);
        kernels::bf_unpack8_f4(wv[c], w0, w1);
        part[c] = wave32_sum(kernels::bf_dot8_f4(w0, w1, x0, x1));
    }
    float tot = part[0];
#pragma unroll
    for (uint32_t c = 1u; c < 8u; ++c) tot += part[c];
    return bf2f(f2bf_rne(tot));
}

__global__ __launch_bounds__(kGdnP29w3Threads)
void k_q4_gdn_ab_mt_step_p29w3(const uint16_t* __restrict__ qkv_raw,
                               const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w_a,
                               const uint16_t* __restrict__ w_b,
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
    constexpr uint32_t kMaxT = kGdnP29w3MaxT;
    alignas(16) __shared__ float qs[kMaxT][kD];                  // 4 KiB
    alignas(16) __shared__ float ks[kMaxT][kD];                  // 4 KiB
    alignas(16) __shared__ float vs[kGdnP29w3Ratio][kMaxT][kD];  // 8 KiB
    __shared__ float bts[kGdnP29w3Ratio][kMaxT];
    __shared__ float egs[kGdnP29w3Ratio][kMaxT];

    const uint32_t hk  = blockIdx.x >> 2;
    const uint32_t sub = blockIdx.x & (kGdnP29w3Subs - 1u);
    if (hk >= nk) return;  // stall-avoidance padding (block-uniform, before the barrier)
    const uint32_t s_id = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s_id];
    const int32_t  t1   = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;  // block-uniform
    // <= kMaxT by the host contract (num_tokens <= 8); the clamp only keeps LDS indices in bounds.
    const uint32_t nt   = (static_cast<uint32_t>(t1 - t0) < kMaxT) ? static_cast<uint32_t>(t1 - t0) : kMaxT;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t C    = (2u * nk + nv) * kD;
    const int32_t  rin  = seq_in[s_id];

    // Output record index of every token (clamped => always in-bounds, constant indices; block-uniform scalars).
    int32_t ro[kMaxT];
#pragma unroll
    for (uint32_t t = 0u; t < kMaxT; ++t) {
        const uint32_t tt = (t < nt) ? t : (nt - 1u);
        ro[t]             = tok_out[uint32_t(t0) + tt];
    }
    // In-place records (see the header comment): one workgroup (sub 0) does everything; subs 1-3 leave before any conv_state read.
    bool inplace = false;
    if (rin >= 0) {
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            if (t < nt && ro[t] == rin) inplace = true;
        }
    }
    if (inplace && sub != 0u) return;  // block-uniform, before the barrier

    // Phase B operands requested first so their latency hides behind Phase A: wave w's weight row (r = w >> 1, a | b = w & 1).
    const uint32_t ab_r  = wave >> 1;
    const bool     ab_b  = (wave & 1u) != 0u;
    const uint32_t ab_hv = hk * kGdnP29w3Ratio + ab_r;
    uint4          wv[8];
    {
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>((ab_b ? w_b : w_a) + uint64_t(ab_hv) * 2048u);
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) wv[c] = w4[c * 32u + lane];
    }

    // ---------------- Phase A: conv (+ record update by sub 0) + qk-norm / v, all tokens -> LDS ----------------
    {
        const uint32_t ch0 = ((wave == 0u)   ? hk * kD
                              : (wave == 1u) ? (nk + hk) * kD
                                             : (2u * nk + hk * kGdnP29w3Ratio + (wave - 2u)) * kD) +
                             lane * 4u;
        const uint16_t* wp  = conv_w + uint64_t(ch0) * 4u;
        const uint2     cw0 = gdn_ld4_bf16<true>(wp);
        const uint2     cw1 = gdn_ld4_bf16<true>(wp + 4u);
        const uint2     cw2 = gdn_ld4_bf16<true>(wp + 8u);
        const uint2     cw3 = gdn_ld4_bf16<true>(wp + 12u);
        // Input record (oldest .. newest), read once before any write of this thread (sub 0) / any record write at all (subs 1-3
        // never write; sub 0 only writes records != rin unless it is the sole workgroup of this sequence).
        uint2 h0 = make_uint2(0u, 0u), h1 = h0, h2 = h0;
        if (rin >= 0) {
            const uint16_t* sp = conv_state + uint64_t(rin) * conv_rec_elems + ch0;
            h0 = gdn_ld4_bf16<true>(sp);
            h1 = gdn_ld4_bf16<true>(sp + C);
            h2 = gdn_ld4_bf16<true>(sp + 2u * C);
        }
        uint2 xr[kMaxT];
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            const uint32_t tt = (t < nt) ? t : (nt - 1u);
            xr[t]             = gdn_ld4_bf16<true>(qkv_raw + uint64_t(uint32_t(t0) + tt) * C + ch0);
        }
        const bool writer = sub == 0u;  // block-uniform
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            if (t < nt) {  // block-uniform
                const uint2  xt  = xr[t];
                const float4 out = make_float4(gdn_conv4_reg(bf_lo(h0.x), bf_lo(h1.x), bf_lo(h2.x), bf_lo(xt.x), cw0),
                                               gdn_conv4_reg(bf_hi(h0.x), bf_hi(h1.x), bf_hi(h2.x), bf_hi(xt.x), cw1),
                                               gdn_conv4_reg(bf_lo(h0.y), bf_lo(h1.y), bf_lo(h2.y), bf_lo(xt.y), cw2),
                                               gdn_conv4_reg(bf_hi(h0.y), bf_hi(h1.y), bf_hi(h2.y), bf_hi(xt.y), cw3));
                h0 = h1;
                h1 = h2;
                h2 = xt;
                if (writer && ro[t] >= 0) {
                    uint16_t* op = conv_state + uint64_t(ro[t]) * conv_rec_elems + ch0;
                    gdn_st4_bf16<true>(op, h0);
                    gdn_st4_bf16<true>(op + C, h1);
                    gdn_st4_bf16<true>(op + 2u * C, h2);
                }
                if (wave == 0u) {
                    const float rq = 1.0f / sqrtf(wave32_sum(dot4(out, out)) + 1e-6f);
                    *reinterpret_cast<float4*>(&qs[t][lane * 4u]) =
                        make_float4((out.x * rq) * kInvSqrtD, (out.y * rq) * kInvSqrtD, (out.z * rq) * kInvSqrtD,
                                    (out.w * rq) * kInvSqrtD);
                } else if (wave == 1u) {
                    const float rk = 1.0f / sqrtf(wave32_sum(dot4(out, out)) + 1e-6f);
                    *reinterpret_cast<float4*>(&ks[t][lane * 4u]) =
                        make_float4(out.x * rk, out.y * rk, out.z * rk, out.w * rk);
                } else {
                    *reinterpret_cast<float4*>(&vs[wave - 2u][t][lane * 4u]) = out;
                }
            }
        }
    }

    // ---------------- Phase B: this wave's a | b row against every token's x row -> beta | e^g ----------------
    {
        const float alog = bf2f(A_log[ab_hv]);
        const float dtb  = bf2f(dt_bias[ab_hv]);
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            const float v = gdn_ab_dot2048_wreg_p29w3(x + uint64_t(uint32_t(t0) + t) * 2048u, wv, lane);
            if (lane == 0u) {
                if (ab_b) {
                    bts[ab_r][t] = sigmoid_f32(v);
                } else {
                    const float gg = -expf(alog) * softplus_f32(v + dtb);
                    egs[ab_r][t]   = expf(gg);
                }
            }
        }
    }
    q4_lds_barrier();

    // ---------------- Phase C: P18's per-token body for unit vr = 4 (sub + round) + wave ----------------
    const uint32_t v_pair  = lane & 3u;
    const uint32_t k_grp   = lane >> 2;
    const uint32_t k0      = k_grp * 16u;
    const uint32_t nrounds = inplace ? kGdnP29w3Subs : 1u;  // inplace => sub == 0
#pragma unroll 1
    for (uint32_t rd = 0u; rd < nrounds; ++rd) {
        const uint32_t vr     = (sub + rd) * 4u + wave;
        const uint32_t r      = vr >> 3;
        const uint32_t v_tile = vr & 7u;
        const uint32_t hv     = hk * kGdnP29w3Ratio + r;
        const uint32_t v_col  = v_tile * 16u + v_pair * 4u;
        const uint64_t hoff   = uint64_t(hv) * kD * kD;

        float4 s[16];
        if (rin >= 0) {
            const float* sp = gdn_state + uint64_t(rin) * rec_f32 + hoff + v_col;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint64_t th  = uint64_t(uint32_t(t0) + t) * nv + hv;
            const uint64_t hb  = th * kD;
            const float    eg  = egs[r][t];
            const float    bt  = bts[r][t];
            const int32_t  rot = tok_out[uint32_t(t0) + t];

            float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                // == P18's __shfl(k4, 4 k_grp + b): ks[t][16 k_grp + 4 b .. + 3] (LDS broadcast within each k group).
                const float4 kb   = *reinterpret_cast<const float4*>(&ks[t][k0 + b * 4u]);
                const float  kr[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float4& sr = s[b * 4u + c];
                    sr.x *= eg;
                    sr.y *= eg;
                    sr.z *= eg;
                    sr.w *= eg;
                    kvm_w.x = fmaf(sr.x, kr[c], kvm_w.x);
                    kvm_w.y = fmaf(sr.y, kr[c], kvm_w.y);
                    kvm_w.z = fmaf(sr.z, kr[c], kvm_w.z);
                    kvm_w.w = fmaf(sr.w, kr[c], kvm_w.w);
                }
            }
            float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const int sl = static_cast<int>(v_pair + w * 4u);
                kvm.x += __shfl(kvm_w.x, sl, 32);
                kvm.y += __shfl(kvm_w.y, sl, 32);
                kvm.z += __shfl(kvm_w.z, sl, 32);
                kvm.w += __shfl(kvm_w.w, sl, 32);
            }
            const float4 vt    = *reinterpret_cast<const float4*>(&vs[r][t][v_col]);
            const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                             (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);

            float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const float4 kb   = *reinterpret_cast<const float4*>(&ks[t][k0 + b * 4u]);
                const float4 qb   = *reinterpret_cast<const float4*>(&qs[t][k0 + b * 4u]);
                const float  kr[4] = {kb.x, kb.y, kb.z, kb.w};
                const float  qr[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float4& sr = s[b * 4u + c];
                    sr.x     = fmaf(kr[c], delta.x, sr.x);
                    sr.y     = fmaf(kr[c], delta.y, sr.y);
                    sr.z     = fmaf(kr[c], delta.z, sr.z);
                    sr.w     = fmaf(kr[c], delta.w, sr.w);
                    oacc_w.x = fmaf(sr.x, qr[c], oacc_w.x);
                    oacc_w.y = fmaf(sr.y, qr[c], oacc_w.y);
                    oacc_w.z = fmaf(sr.z, qr[c], oacc_w.z);
                    oacc_w.w = fmaf(sr.w, qr[c], oacc_w.w);
                }
            }
            if (rot >= 0) {
                float* dp = gdn_state + uint64_t(rot) * rec_f32 + hoff + v_col;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
                }
            }
            float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const int sl = static_cast<int>(v_pair + w * 4u);
                oacc.x += __shfl(oacc_w.x, sl, 32);
                oacc.y += __shfl(oacc_w.y, sl, 32);
                oacc.z += __shfl(oacc_w.z, sl, 32);
                oacc.w += __shfl(oacc_w.w, sl, 32);
            }
            if (k_grp == 0u) {
                const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
                const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
                *reinterpret_cast<uint2*>(o + hb + v_col) = make_uint2(p0, p1);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P29W5] k_q4_gdn_ab_mt_step_p29w5<kVec8, kMaxT> (MAGNETO_Q4_GDN_MT_P29W5, default 1): k_q4_gdn_ab_mt_step_p18<kVec8, kMaxT> (same
// grid (nk [+ pad], num_seqs), block 512 = 16 waves, ONE workgroup per (k-head, sequence), one LDS-only barrier, same Phase A / B / C
// work split) with its two occupancy cliffs removed (ISA audit #19866 of <true, 8> / <true, 16>: 149 VGPRs, 16,512 B LDS at kMaxT = 8):
//   LDS: vs held F32 copies of the V conv outputs, but every one of them is gdn_conv4_reg's bf2f(f2bf_rne(.)) -- an exact BF16 value
//        (low 16 bits zero). vs is stored as its BF16 bit patterns (uint16_t [2][kMaxT][128]: the high half of each F32 word, packed
//        two per uint32) and read back with bf_lo / bf_hi, which rebuild the identical F32 words. kMaxT = 8: 4,096 + 4,096 + 4,096 +
//        64 + 64 = 12,416 B (P18: 16,512); kMaxT = 16: 24,832 B (P18: 32,896). No other LDS array changes.
//   VGPRs, Phase B (fused a / b): P18's gdn_ab_dot2048_p18(x, w_a) + gdn_ab_dot2048_p18(x, w_b) can keep x (32), w_a (32) and w_b (32)
//        live together (96 operand VGPRs + unpack temporaries). gdn_ab_pair_p29w5 loads x and the w_a row once, and refills each w_a
//        chunk register with the w_b chunk only after that chunk's a partial is reduced (an asm "+v" / memory pin orders the refill
//        below the reduction), so <= 64 operand VGPRs are live; the a / b chains themselves are gdn_ab_dot2048_p18's verbatim
//        (bf_dot8_f4 -> wave32_sum per 256-element chunk, chunk sums added ascending from chunk 0, bf2f(f2bf_rne(.))).
//   VGPRs, Phase C: P18 broadcasts the lane-owned k4 / q4 with 4 x 4 __shfl per (b) and recomputes kb in the second pass (LLVM CSEs the
//        two passes' kb -> 16 VGPRs live across the delta step, plus k4 / q4). Here kb / qb are float4 LDS loads of the SAME elements
//        ks / qs[t][16 k_grp + 4 b .. + 3] (P29W3's broadcast: identical operands), and a compiler memory fence between the two passes
//        makes the second pass re-read them (no CSE across the delta step). A second fence right after the Phase A / C barrier keeps the
//        float4 s[16] state loads (64 VGPRs) from being scheduled into Phase A's live range.
//   __launch_bounds__(512, 1): no artificial waves-per-EU pressure (P18 asked (512, 2) at kMaxT <= 8). Natural live set ~100 VGPRs
//        (s[16] = 64 + the per-token temporaries); PRIV = 0 by construction (constant register indices only).
// Every FP32 instruction and order is P18's => o, the S records and the conv records are 0-bit-diff vs k_q4_gdn_ab_mt_step_p18 (knob 0),
// rows_exact. q4_lds_barrier only (no global_inv); every early exit is block-uniform and precedes the barrier (Phase C's r >= ratio exit
// is wave-uniform and no barrier follows). Host contract: k_q4_gdn_ab_mt_step_p18's (hidden == 2048, 16 B aligned x / w_a / w_b,
// num_tokens <= kMaxT, ratio in {1, 2}).
// ---------------------------------------------------------------------------------------------------------
// Compiler-only ordering pin: `v` must be computed before, and no memory access may move across (no instruction emitted).
__device__ __forceinline__ void gdn_p29w5_pin(float& v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v) : : "memory");
#else
    (void)v;
#endif
}

// Compiler-only memory fence (no instruction emitted): memory accesses are not moved / CSE'd across it.
__device__ __forceinline__ void gdn_p29w5_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : : : "memory");
#endif
}

// a = gdn_ab_dot2048_p18(xrow, warow), b = gdn_ab_dot2048_p18(xrow, wbrow), bit for bit, with x loaded once and the w_b chunk c loaded
// into w_a chunk c's registers once chunk c's a partial has been reduced (<= 16 uint4 operands live instead of 24).
__device__ __forceinline__ void gdn_ab_pair_p29w5(const uint16_t* __restrict__ xrow, const uint16_t* __restrict__ warow,
                                                  const uint16_t* __restrict__ wbrow, uint32_t lane, float& a_out, float& b_out) {
    const uint4* __restrict__ x4  = reinterpret_cast<const uint4*>(xrow);
    const uint4* __restrict__ wa4 = reinterpret_cast<const uint4*>(warow);
    const uint4* __restrict__ wb4 = reinterpret_cast<const uint4*>(wbrow);
    uint4                     xv[8];
    uint4                     wv[8];
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        xv[c] = x4[c * 32u + lane];
        wv[c] = wa4[c * 32u + lane];
    }
    float ta = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        float4 x0, x1, w0, w1;
        kernels::bf_unpack8_f4(xv[c], x0, x1);
        kernels::bf_unpack8_f4(wv[c], w0, w1);
        const float p = wave32_sum(kernels::bf_dot8_f4(w0, w1, x0, x1));
        ta            = (c == 0u) ? p : (ta + p);  // == gdn_ab_dot2048_p18's tot = part[0]; tot += part[c] (c ascending)
        gdn_p29w5_pin(ta);                         // chunk c of a is reduced before ...
        wv[c] = wb4[c * 32u + lane];               // ... its registers take chunk c of the w_b row
    }
    float tb = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        float4 x0, x1, w0, w1;
        kernels::bf_unpack8_f4(xv[c], x0, x1);
        kernels::bf_unpack8_f4(wv[c], w0, w1);
        const float p = wave32_sum(kernels::bf_dot8_f4(w0, w1, x0, x1));
        tb            = (c == 0u) ? p : (tb + p);
    }
    a_out = bf2f(f2bf_rne(ta));
    b_out = bf2f(f2bf_rne(tb));
}

template <bool kVec8, uint32_t kMaxT>
__global__ __launch_bounds__(kGdnMtThreads, 1)
void k_q4_gdn_ab_mt_step_p29w5(const uint16_t* __restrict__ qkv_raw,
                               const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w_a,
                               const uint16_t* __restrict__ w_b,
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
    static_assert(kMaxT >= 1u && kMaxT <= kGdnMtMaxT, "P29W5: kMaxT in [1, 16]");
    alignas(16) __shared__ float    qs[kMaxT][kD];                  // kMaxT * 512 B
    alignas(16) __shared__ float    ks[kMaxT][kD];                  // kMaxT * 512 B
    alignas(16) __shared__ uint16_t vs[kGdnMtMaxRatio][kMaxT][kD];  // kMaxT * 512 B: exact BF16 V conv outputs
    __shared__ float                bts[kGdnMtMaxRatio][kMaxT];
    __shared__ float                egs[kGdnMtMaxRatio][kMaxT];
    static_assert(kMaxT > kQ4GdnMtP29w5LdsMaxT ||
                      sizeof(qs) + sizeof(ks) + sizeof(vs) + sizeof(bts) + sizeof(egs) <= kQ4GdnMtP29w5LdsBudget,
                  "P29W5: kMaxT <= 8 fits in 16 KiB of LDS");

    const uint32_t hk = blockIdx.x;
    if (hk >= nk) return;  // stall-avoidance padding (block-uniform, before the barrier)
    const uint32_t s_id = blockIdx.y;
    const int32_t  t0   = cu_seqlens[s_id];
    const int32_t  t1   = cu_seqlens[s_id + 1u];
    if (t0 >= t1) return;  // block-uniform
    // <= kMaxT by the host contract; the clamp only keeps LDS indices in bounds (kMaxT = 1: nt is the compile-time 1).
    const uint32_t nt    = (kMaxT == 1u) ? 1u
                           : (static_cast<uint32_t>(t1 - t0) < kMaxT) ? static_cast<uint32_t>(t1 - t0)
                                                                       : kMaxT;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t ratio = nv / nk;
    const uint32_t C     = (2u * nk + nv) * kD;
    const int32_t  rin   = seq_in[s_id];

    // ---------------- Phase A: conv (+ record update) + qk-norm / v, all tokens -> LDS (P18 verbatim, v stored as BF16) ----------
    if (wave < 2u + ratio) {
        const uint32_t ch0 = ((wave == 0u)   ? hk * kD
                              : (wave == 1u) ? (nk + hk) * kD
                                             : (2u * nk + hk * ratio + (wave - 2u)) * kD) +
                             lane * 4u;
        const uint16_t* wp  = conv_w + uint64_t(ch0) * 4u;
        const uint2     cw0 = gdn_ld4_bf16<kVec8>(wp);
        const uint2     cw1 = gdn_ld4_bf16<kVec8>(wp + 4u);
        const uint2     cw2 = gdn_ld4_bf16<kVec8>(wp + 8u);
        const uint2     cw3 = gdn_ld4_bf16<kVec8>(wp + 12u);
        uint2           h0 = make_uint2(0u, 0u), h1 = h0, h2 = h0;
        if (rin >= 0) {
            const uint16_t* sp = conv_state + uint64_t(rin) * conv_rec_elems + ch0;
            h0                 = gdn_ld4_bf16<kVec8>(sp);
            h1                 = gdn_ld4_bf16<kVec8>(sp + C);
            h2                 = gdn_ld4_bf16<kVec8>(sp + 2u * C);
        }
        uint2   xr[kMaxT];
        int32_t ro[kMaxT];
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            const uint32_t tt = (t < nt) ? t : (nt - 1u);
            xr[t]             = gdn_ld4_bf16<kVec8>(qkv_raw + uint64_t(uint32_t(t0) + tt) * C + ch0);
            ro[t]             = tok_out[uint32_t(t0) + tt];
        }
#pragma unroll
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            if (t < nt) {  // block-uniform
                const uint2  xt  = xr[t];
                const float4 out = make_float4(gdn_conv4_reg(bf_lo(h0.x), bf_lo(h1.x), bf_lo(h2.x), bf_lo(xt.x), cw0),
                                               gdn_conv4_reg(bf_hi(h0.x), bf_hi(h1.x), bf_hi(h2.x), bf_hi(xt.x), cw1),
                                               gdn_conv4_reg(bf_lo(h0.y), bf_lo(h1.y), bf_lo(h2.y), bf_lo(xt.y), cw2),
                                               gdn_conv4_reg(bf_hi(h0.y), bf_hi(h1.y), bf_hi(h2.y), bf_hi(xt.y), cw3));
                h0 = h1;
                h1 = h2;
                h2 = xt;
                if (ro[t] >= 0) {
                    uint16_t* op = conv_state + uint64_t(ro[t]) * conv_rec_elems + ch0;
                    gdn_st4_bf16<kVec8>(op, h0);
                    gdn_st4_bf16<kVec8>(op + C, h1);
                    gdn_st4_bf16<kVec8>(op + 2u * C, h2);
                }
                if (wave == 0u) {
                    const float rq = 1.0f / sqrtf(wave32_sum(dot4(out, out)) + 1e-6f);
                    *reinterpret_cast<float4*>(&qs[t][lane * 4u]) =
                        make_float4((out.x * rq) * kInvSqrtD, (out.y * rq) * kInvSqrtD, (out.z * rq) * kInvSqrtD,
                                    (out.w * rq) * kInvSqrtD);
                } else if (wave == 1u) {
                    const float rk = 1.0f / sqrtf(wave32_sum(dot4(out, out)) + 1e-6f);
                    *reinterpret_cast<float4*>(&ks[t][lane * 4u]) =
                        make_float4(out.x * rk, out.y * rk, out.z * rk, out.w * rk);
                } else {
                    // out.* are exact BF16 values (gdn_conv4_reg): their high halves ARE the BF16 bit patterns.
                    const uint32_t p0 = (__float_as_uint(out.x) >> 16) | (__float_as_uint(out.y) & 0xFFFF0000u);
                    const uint32_t p1 = (__float_as_uint(out.z) >> 16) | (__float_as_uint(out.w) & 0xFFFF0000u);
                    *reinterpret_cast<uint2*>(&vs[wave - 2u][t][lane * 4u]) = make_uint2(p0, p1);
                }
            }
        }
    } else {
        // ---------------- Phase B: fused gdn_ab, waves 2 + ratio .. 15 share the ratio * nt (head, token) units ----------------
        const uint32_t nd = 14u - ratio;
        for (uint32_t u = wave - (2u + ratio); u < ratio * nt; u += nd) {
            const uint32_t  r    = u / nt;
            const uint32_t  t    = u % nt;
            const uint32_t  hv   = hk * ratio + r;
            const uint16_t* xrow = x + uint64_t(uint32_t(t0) + t) * 2048u;
            float           a_v, b_v;
            gdn_ab_pair_p29w5(xrow, w_a + uint64_t(hv) * 2048u, w_b + uint64_t(hv) * 2048u, lane, a_v, b_v);
            if (lane == 0u) {
                bts[r][t]      = sigmoid_f32(b_v);
                const float gg = -expf(bf2f(A_log[hv])) * softplus_f32(a_v + bf2f(dt_bias[hv]));
                egs[r][t]      = expf(gg);
            }
        }
    }
    q4_lds_barrier();
    gdn_p29w5_fence();  // Phase C's state loads are not scheduled above this point (into Phase A's live range)

    // ---------------- Phase C: k_gdn_recurrent_256wg's per-token body, one wave per (head, v tile) ----------------
    const uint32_t r = wave >> 3;
    if (r >= ratio) return;  // wave-uniform; no barrier follows
    const uint32_t hv     = hk * ratio + r;
    const uint32_t v_tile = wave & 7u;
    const uint32_t v_pair = lane & 3u;
    const uint32_t v_col  = v_tile * 16u + v_pair * 4u;
    const uint32_t k_grp  = lane >> 2;
    const uint32_t k0     = k_grp * 16u;
    const uint64_t hoff   = uint64_t(hv) * kD * kD;

    float4 s[16];
    if (rin >= 0) {
        const float* sp = gdn_state + uint64_t(rin) * rec_f32 + hoff + v_col;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s[i] = *reinterpret_cast<const float4*>(sp + uint64_t(k0 + i) * kD);
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

#pragma unroll 1
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint64_t th  = uint64_t(uint32_t(t0) + t) * nv + hv;
        const uint64_t hb  = th * kD;
        const float    eg  = egs[r][t];
        const float    bt  = bts[r][t];
        const int32_t  rot = tok_out[uint32_t(t0) + t];

        float4 kvm_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            // == P18's __shfl(k4, 4 k_grp + b): ks[t][16 k_grp + 4 b .. + 3] (LDS broadcast within each k group).
            const float4 kb    = *reinterpret_cast<const float4*>(&ks[t][k0 + b * 4u]);
            const float  kr[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x *= eg;
                sr.y *= eg;
                sr.z *= eg;
                sr.w *= eg;
                kvm_w.x = fmaf(sr.x, kr[c], kvm_w.x);
                kvm_w.y = fmaf(sr.y, kr[c], kvm_w.y);
                kvm_w.z = fmaf(sr.z, kr[c], kvm_w.z);
                kvm_w.w = fmaf(sr.w, kr[c], kvm_w.w);
            }
        }
        float4 kvm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            kvm.x += __shfl(kvm_w.x, sl, 32);
            kvm.y += __shfl(kvm_w.y, sl, 32);
            kvm.z += __shfl(kvm_w.z, sl, 32);
            kvm.w += __shfl(kvm_w.w, sl, 32);
        }
        const uint2  vp    = *reinterpret_cast<const uint2*>(&vs[r][t][v_col]);  // elements v_col .. v_col + 3 (BF16)
        const float4 vt    = make_float4(bf_lo(vp.x), bf_hi(vp.x), bf_lo(vp.y), bf_hi(vp.y));
        const float4 delta = make_float4((vt.x - kvm.x) * bt, (vt.y - kvm.y) * bt,
                                         (vt.z - kvm.z) * bt, (vt.w - kvm.w) * bt);
        gdn_p29w5_fence();  // the second pass re-reads its k broadcasts (no 16-VGPR kb set live across the delta step)

        float4 oacc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const float4 kb    = *reinterpret_cast<const float4*>(&ks[t][k0 + b * 4u]);
            const float4 qb    = *reinterpret_cast<const float4*>(&qs[t][k0 + b * 4u]);
            const float  kr[4] = {kb.x, kb.y, kb.z, kb.w};
            const float  qr[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float4& sr = s[b * 4u + c];
                sr.x     = fmaf(kr[c], delta.x, sr.x);
                sr.y     = fmaf(kr[c], delta.y, sr.y);
                sr.z     = fmaf(kr[c], delta.z, sr.z);
                sr.w     = fmaf(kr[c], delta.w, sr.w);
                oacc_w.x = fmaf(sr.x, qr[c], oacc_w.x);
                oacc_w.y = fmaf(sr.y, qr[c], oacc_w.y);
                oacc_w.z = fmaf(sr.z, qr[c], oacc_w.z);
                oacc_w.w = fmaf(sr.w, qr[c], oacc_w.w);
            }
        }
        if (rot >= 0) {
            float* dp = gdn_state + uint64_t(rot) * rec_f32 + hoff + v_col;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<float4*>(dp + uint64_t(k0 + i) * kD) = s[i];
            }
        }
        float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int sl = static_cast<int>(v_pair + w * 4u);
            oacc.x += __shfl(oacc_w.x, sl, 32);
            oacc.y += __shfl(oacc_w.y, sl, 32);
            oacc.z += __shfl(oacc_w.z, sl, 32);
            oacc.w += __shfl(oacc_w.w, sl, 32);
        }
        if (k_grp == 0u) {
            const uint32_t p0 = f2bf_rne(oacc.x) | (f2bf_rne(oacc.y) << 16);
            const uint32_t p1 = f2bf_rne(oacc.z) | (f2bf_rne(oacc.w) << 16);
            *reinterpret_cast<uint2*>(o + hb + v_col) = make_uint2(p0, p1);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P25] PLE dilated conv over a token tree: k_ple_conv_add (qwen4_ple.hip) per (sequence, channel) thread, verbatim per-token
// expressions (w0 x[t-9] + fmaf w1 x[t-6] + fmaf w2 x[t-3] + fmaf w3 x[t], silu, h = bf16((h + gv) + c)), except that row t
// (= tree node t of the single sequence) starts from parent[t]'s 9-row history record instead of row t - 1's when
// parent[t] != t - 1 (written by THIS thread at iteration parent[t]: same-thread read-after-write). grid (ceil(C / 256),
// num_seqs = 1), block 256. `state` is not __restrict__ (records may alias seq_in, exactly like k_ple_conv_add).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_ple_tree_conv_add_p25(uint16_t* __restrict__ h, const uint16_t* __restrict__ gv,
                                                               const uint16_t* __restrict__ xn,
                                                               const uint16_t* __restrict__ conv_w,
                                                               uint16_t* state, uint64_t rec_elems,
                                                               const int32_t* __restrict__ cu_seqlens,
                                                               const int32_t* __restrict__ seq_in,
                                                               const int32_t* __restrict__ tok_out,
                                                               const int32_t* __restrict__ tree, uint32_t C) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C) return;
    const int32_t t0  = cu_seqlens[s];
    const int32_t t1  = cu_seqlens[s + 1u];
    const int32_t rin = seq_in[s];
    const int32_t* parent = tree + kQ4TreeOffParent;

    uint16_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u, h8 = 0u;
    if (rin >= 0) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems + c;
        h0 = sp[0u * C]; h1 = sp[1u * C]; h2 = sp[2u * C];
        h3 = sp[3u * C]; h4 = sp[4u * C]; h5 = sp[5u * C];
        h6 = sp[6u * C]; h7 = sp[7u * C]; h8 = sp[8u * C];
    }
    const float w0 = bf2f(conv_w[uint64_t(c) * 4u + 0u]);
    const float w1 = bf2f(conv_w[uint64_t(c) * 4u + 1u]);
    const float w2 = bf2f(conv_w[uint64_t(c) * 4u + 2u]);
    const float w3 = bf2f(conv_w[uint64_t(c) * 4u + 3u]);

    for (int32_t t = t0; t < t1; ++t) {
        const int32_t node = t - t0;
        if (node > 0 && node < int32_t(kQ4TreeMaxNodes)) {
            const int32_t par = parent[node];
            if (par != node - 1) {
                const int32_t pr = (par >= 0) ? tok_out[t0 + par] : rin;
                if (pr >= 0) {
                    const uint16_t* sp = state + uint64_t(pr) * rec_elems + c;
                    h0 = sp[0u * C]; h1 = sp[1u * C]; h2 = sp[2u * C];
                    h3 = sp[3u * C]; h4 = sp[4u * C]; h5 = sp[5u * C];
                    h6 = sp[6u * C]; h7 = sp[7u * C]; h8 = sp[8u * C];
                } else {
                    h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = h8 = 0u;
                }
            }
        }
        const uint64_t i  = uint64_t(t) * C + c;
        const uint16_t xc = xn[i];
        float a = w0 * bf2f(h0);
        a = fmaf(w1, bf2f(h3), a);
        a = fmaf(w2, bf2f(h6), a);
        a = fmaf(w3, bf2f(xc), a);
        const float cv = silu_f32(a);
        h[i] = f2bf_rne((bf2f(h[i]) + bf2f(gv[i])) + cv);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xc;
        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            uint16_t* op = state + uint64_t(ro) * rec_elems + c;
            op[0u * C] = h0; op[1u * C] = h1; op[2u * C] = h2;
            op[3u * C] = h3; op[4u * C] = h4; op[5u * C] = h5;
            op[6u * C] = h6; op[7u * C] = h7; op[8u * C] = h8;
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
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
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

// Defined after launch_gdn_conv_qk_beta_g (its conv half).
Status gdn_launch_conv(hipStream_t st, const Q4Batch& batch, uint32_t C, const DeviceView& qkv_raw,
                       const DeviceView& conv_w, const SlotStateView& conv_state, uint16_t* conv_out);

// [P16-W7] `MAGNETO_Q4_GDN_FUSE_PREFILL_CONV_QK` (default 1; "0" = the legacy k_gdn_conv_parallel + k_gdn_qk_norm pair).
// Env read once per process (HipGraph-capture invariant); test override -1 env/default, 0 off, 1 on (host-side only,
// never while a captured graph of the prefill is alive).
std::atomic<int> g_gdn_fuse_prefill_conv_qk_override{-1};

bool q4_gdn_fuse_prefill_conv_qk_enabled() noexcept {
    const int ov = g_gdn_fuse_prefill_conv_qk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_FUSE_PREFILL_CONV_QK");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

} // namespace

void gdn_set_fuse_prefill_conv_qk_override_for_test(int mode) {
    g_gdn_fuse_prefill_conv_qk_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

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
    // [P16-W7] prefill (T >= 64, the k_gdn_conv_parallel branch): one fused conv + SiLU + L2-norm + beta/g kernel, then
    // the unchanged race-free conv-state update. Needs 16 B aligned inputs (uint2 / uint4 channel groups); otherwise the
    // legacy pair below runs.
    if (batch.num_tokens >= 64u && q4_gdn_fuse_prefill_conv_qk_enabled() && (C & 7u) == 0u && aligned16(qkv_raw) &&
        aligned16(conv_w) && aligned16(conv_state.base) && (conv_state.stride_bytes & 15u) == 0u) {
        const uint32_t nk         = dims.num_k_heads;
        const uint32_t gx         = (C + 255u) / 256u;
        const uint32_t gxf        = (nk + nv + 7u) / 8u;  // waves: nk q/k-heads, then nv v-heads
        const uint32_t max_chunks = (batch.num_tokens + kConvChunk - 1u) / kConvChunk + batch.num_seqs;
        const uint32_t gy         = detail::moe_grid_avoid_stall(gx, max_chunks, 8u);
        const uint32_t gyf        = detail::moe_grid_avoid_stall(gxf, max_chunks, 8u);
#define MAGNETO_Q4_GDN_CONV_QK_PREFILL(PIPE)                                                                           \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_conv_qk_norm_prefill<PIPE>), dim3(gxf, gyf), dim3(256), 0, st,              \
                       static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),      \
                       static_cast<const uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,              \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr), batch.num_seqs,                            \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                          \
                       static_cast<const uint16_t*>(a_raw.dev_ptr), static_cast<const uint16_t*>(b_raw.dev_ptr),         \
                       static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),       \
                       static_cast<float*>(q_out.dev_ptr), static_cast<float*>(k_out.dev_ptr),                           \
                       static_cast<float*>(v_out.dev_ptr), static_cast<float*>(beta_out.dev_ptr),                        \
                       static_cast<float*>(g_out.dev_ptr), nk, nv)
        if (q4_gdn_step_w12_enabled()) {  // [P16-W12] next-token qkv_raw prefetch (0-bit-diff)
            MAGNETO_Q4_GDN_CONV_QK_PREFILL(true);
        } else {
            MAGNETO_Q4_GDN_CONV_QK_PREFILL(false);
        }
#undef MAGNETO_Q4_GDN_CONV_QK_PREFILL
        s = hip_err(hipGetLastError(), "launch_gdn_conv_qk_beta_g(fused conv_qk_norm)");
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_gdn_conv_state_update, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const uint16_t*>(qkv_raw.dev_ptr),
                           static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr), batch.num_seqs,
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), C);
        return hip_err(hipGetLastError(), "launch_gdn_conv_qk_beta_g(conv_state)");
    }
    s = gdn_launch_conv(st, batch, C, qkv_raw, conv_w, conv_state, conv_out);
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

namespace {
// [P14b] Conv1d (K = 4) + SiLU of launch_gdn_conv_qk_beta_g, shared with launch_gdn_conv_only: conv_out BF16 [T, C]
// (the head of `workspace`) + conv-state update. Kernel choice depends on T / alignment only (unchanged).
Status gdn_launch_conv(hipStream_t st, const Q4Batch& batch, uint32_t C, const DeviceView& qkv_raw,
                       const DeviceView& conv_w, const SlotStateView& conv_state, uint16_t* conv_out) {
    Status s = Status::Ok();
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
    return s;
}
} // namespace

void gdn_set_256wg_override_for_test(int mode) {
    g_gdn_256wg_override.store(mode, std::memory_order_relaxed);
}

// ---- [P14b] k_gdn_qk_norm fused into k_gdn_recurrent_256wg ------------------------------------------------------
namespace {
std::atomic<int> g_gdn_fuse_qknorm_override{-1};  // -1 env/default, 0 off, 1 on
} // namespace

void gdn_set_fuse_qknorm_override_for_test(int mode) {
    g_gdn_fuse_qknorm_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gdn_fuse_qknorm_enabled() noexcept {
    const int ov = g_gdn_fuse_qknorm_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_FUSE_QKNORM");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

Status launch_gdn_conv_only(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                            const DeviceView& conv_w, const SlotStateView& conv_state, const DeviceView& workspace) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_dims(dims);
    if (!s.ok()) return s;
    s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C = dims.conv_channels();
    const uint64_t T = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(workspace, gdn_conv_workspace_bytes(batch.num_tokens, dims)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;
    return gdn_launch_conv(static_cast<hipStream_t>(stream.native_handle()), batch, C, qkv_raw, conv_w, conv_state,
                           static_cast<uint16_t*>(workspace.dev_ptr));
}

Status launch_gdn_recurrent_step_from_conv(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                           const DeviceView& conv_out, const DeviceView& a_raw,
                                           const DeviceView& b_raw, const DeviceView& A_log,
                                           const DeviceView& dt_bias, const SlotStateView& state,
                                           const DeviceView& o_out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_dims(dims);
    if (!s.ok()) return s;
    s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(conv_out, T * C * 2u) || (reinterpret_cast<uintptr_t>(conv_out.dev_ptr) & 7u) != 0u) {
        return bad("conv_out too small / not 8 B aligned");
    }
    if (!fits(a_raw, T * nv * 2u) || !fits(b_raw, T * nv * 2u)) return bad("a_raw/b_raw too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, T * dims.v_dim() * 2u)) return bad("o_out too small");
    if (batch.num_seqs > 65535u) return bad("num_seqs exceeds grid.y (65535)");
    // Always the 256-WG kernel (it is 0-bit-diff vs k_gdn_recurrent, so the result equals launch_gdn_recurrent_step
    // whichever kernel that one picks); grid sizing as there.
    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx256 = detail::moe_grid_avoid_stall(batch.num_seqs, nv * 8u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_recurrent_256wg<true>), dim3(gx256, batch.num_seqs), dim3(32), 0, st,
                       static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                       static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                       static_cast<const float*>(nullptr), static_cast<float*>(state.base.dev_ptr),
                       state.stride_bytes / 4u, static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),
                       nv, static_cast<const uint16_t*>(conv_out.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),
                       static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),
                       static_cast<const uint16_t*>(dt_bias.dev_ptr), nk);
    return hip_err(hipGetLastError(), "launch_gdn_recurrent_step_from_conv");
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
    if (nv <= 64u && batch.num_seqs <= 8u && gdn_use_256wg()) {
        const uint32_t gx256 = detail::moe_grid_avoid_stall(batch.num_seqs, nv * 8u, 1u);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_recurrent_256wg<false>), dim3(gx256, batch.num_seqs), dim3(32), 0, st,
                           static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                           static_cast<const float*>(v.dev_ptr), static_cast<const float*>(beta.dev_ptr),
                           static_cast<const float*>(g.dev_ptr), static_cast<float*>(state.base.dev_ptr),
                           state.stride_bytes / 4u, static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                           static_cast<uint16_t*>(o_out.dev_ptr), nv, static_cast<const uint16_t*>(nullptr),
                           static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
                           static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
                           dims.num_k_heads);
        return hip_err(hipGetLastError(), "launch_gdn_recurrent_step(256wg)");
    }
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

// ---- [P28] MAGNETO_Q4_GDN_P28 (default 1; exactly "0" disables) -------------------------------------------------------------------
// Env read once per process (HipGraph-capture invariant); test override -1 env / default, 0 off, else on (host-side only).
namespace {
std::atomic<int>      g_gdn_p28_override{-1};
std::atomic<uint64_t> g_gdn_p28_t1_launches{0u};
std::atomic<uint64_t> g_gdn_p28_preq_launches{0u};

const Q4GdnPreqOut kGdnNoPreq{};

// Validates `p` exactly like launch_gated_rmsnorm_had_quant_w14 (nv in {16, 32}, z / norm_w / suh sizes, the dense-ws slice
// contract) plus the fused-path needs (ticket [T] U32, 4 B aligned o for the coherent 32-bit loads) and fills the device
// descriptor. false -> the caller keeps the fused epilogue off and runs the unfused w14 launch instead (which re-validates).
bool gdn_p28_preq_dev(const Q4GdnPreqOut& p, uint32_t T, uint32_t nv, const DeviceView& o_out, GdnPreqDev* out) {
    if (T == 0u || (nv != 16u && nv != 32u)) return false;
    const uint64_t K          = uint64_t(nv) * kD;
    const uint64_t bf16_bytes = uint64_t(T) * K * 2u;
    if (!fits(p.z, bf16_bytes) || !fits(p.norm_w, uint64_t(kD) * 2u) || !fits(p.suh_f16, K * 2u)) return false;
    if (!fits(p.ticket, uint64_t(T) * 4u) || (reinterpret_cast<uintptr_t>(p.ticket.dev_ptr) & 3u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(o_out.dev_ptr) & 3u) != 0u) return false;
    if (p.dense_ws.dev_ptr == nullptr || (reinterpret_cast<uintptr_t>(p.dense_ws.dev_ptr) & 3u) != 0u) return false;
    if (p.done_off != 0u || p.done_bytes != 1024u || p.dense_ws.size < 1024u) return false;
    const uint64_t a_i8_bytes    = uint64_t(T) * K;
    const uint64_t a_scale_bytes = uint64_t(T) * 4u;
    const uint64_t ws_size       = p.dense_ws.size;
    if (p.a_i8_off < 1024u || (p.a_i8_off & 3u) != 0u || p.a_i8_off > ws_size || a_i8_bytes > ws_size - p.a_i8_off) return false;
    if (p.a_scale_off < 1024u || (p.a_scale_off & 3u) != 0u || p.a_scale_off > ws_size || a_scale_bytes > ws_size - p.a_scale_off) {
        return false;
    }
    if (p.a_i8_off < p.a_scale_off + a_scale_bytes && p.a_scale_off < p.a_i8_off + a_i8_bytes) return false;
    auto* const ws = static_cast<uint8_t*>(p.dense_ws.dev_ptr);
    out->z       = static_cast<const uint16_t*>(p.z.dev_ptr);
    out->w       = static_cast<const uint16_t*>(p.norm_w.dev_ptr);
    out->suh     = static_cast<const __half*>(p.suh_f16.dev_ptr);
    out->a_i8    = reinterpret_cast<int8_t*>(ws + p.a_i8_off);
    out->a_scale = reinterpret_cast<float*>(ws + p.a_scale_off);
    out->done    = reinterpret_cast<uint32_t*>(ws);
    out->ticket  = static_cast<uint32_t*>(p.ticket.dev_ptr);
    out->T       = T;
    out->hpw     = nv / 8u;
    out->eps     = p.eps;
    return true;
}

// The unfused reference tail (P28 off / not fusable): exactly the qwen4_graph.cpp launch.
Status gdn_p28_preq_unfused(HipStream& stream, const Q4GdnPreqOut& p, const DeviceView& o_out, uint32_t T, uint32_t nv) {
    return launch_gated_rmsnorm_had_quant_w14(stream, o_out, p.z, p.norm_w, p.suh_f16, p.dense_ws, T, nv, p.eps, p.a_i8_off,
                                              p.a_scale_off, p.done_off, p.done_bytes);
}

// One k_gdn_t1_step_p28 enqueue (grid / block of the pre-P28 t1 kernels). kAb == false: ab_* null; kAb == true: a_raw / b_raw null.
template <bool kAb>
void gdn_launch_t1_p28(hipStream_t st, bool vec8, uint32_t gx, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                       const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                       const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                       const DeviceView& o_out, const uint16_t* ab_x, const uint16_t* ab_wa, const uint16_t* ab_wb,
                       const GdnPreqDev& pq) {
#define MAGNETO_Q4_GDN_T1_P28(VEC)                                                                                             \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_t1_step_p28<VEC, kAb>), dim3(gx, batch.num_seqs), dim3(256), 0, st,              \
                       static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),            \
                       static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),             \
                       static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),            \
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,                         \
                       static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,                                      \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),                                                 \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                               \
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),       \
                       dims.num_k_heads, dims.num_v_heads, ab_x, ab_wa, ab_wb, pq)
    if (vec8) {
        MAGNETO_Q4_GDN_T1_P28(true);
    } else {
        MAGNETO_Q4_GDN_T1_P28(false);
    }
#undef MAGNETO_Q4_GDN_T1_P28
    g_gdn_p28_t1_launches.fetch_add(1u, std::memory_order_relaxed);
    if (pq.hpw != 0u) g_gdn_p28_preq_launches.fetch_add(1u, std::memory_order_relaxed);
}

Status gdn_fused_t1_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                         const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                         const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                         const DeviceView& o_out, const Q4GdnPreqOut& preq);
} // namespace

void qwen4_gdn_set_p28_override_for_test(int mode) {
    g_gdn_p28_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_gdn_p28_enabled() noexcept {
    const int ov = g_gdn_p28_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_P28");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t qwen4_gdn_p28_t1_launches_for_test() noexcept { return g_gdn_p28_t1_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_p28_preq_fused_launches_for_test() noexcept { return g_gdn_p28_preq_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_p28_launches_for_test() noexcept {
    g_gdn_p28_t1_launches.store(0u, std::memory_order_relaxed);
    g_gdn_p28_preq_launches.store(0u, std::memory_order_relaxed);
}

Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) {
    return gdn_fused_t1_impl(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state, o_out, kGdnNoPreq);
}

Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                                const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                                const DeviceView& o_out, const Q4GdnPreqOut& preq) {
    return gdn_fused_t1_impl(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state, o_out, preq);
}

Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& q,
                                  const DeviceView& k, const DeviceView& v, const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out, const DeviceView& workspace,
                                  const Q4GdnPreqOut& preq) {
    Status s = launch_gdn_chunk64_prefill(stream, batch, dims, q, k, v, beta, g, state, o_out, workspace);
    if (!s.ok() || !preq.valid() || batch.num_tokens == 0u) return s;
    // Never fused into k_gdn_chunk_scan (fast-math TU, see qwen4_gdn.hpp [P28] (b)): the IEEE-strict reference tail, any mode.
    return gdn_p28_preq_unfused(stream, preq, o_out, batch.num_tokens, dims.num_v_heads);
}

namespace {
Status gdn_fused_t1_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                         const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                         const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                         const DeviceView& o_out, const Q4GdnPreqOut& preq) {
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
    // [P28] zero-LDS-reduction kernel (+ the fused preq epilogue when the descriptor validates); else the pre-P28 kernel (+ w14).
    const bool want_q = preq.valid();
    if (qwen4_gdn_p28_enabled() && nv / nk <= kGdnT1P28MaxRatio) {
        GdnPreqDev pq{};
        const bool fused_q = want_q && gdn_p28_preq_dev(preq, uint32_t(T), nv, o_out, &pq);
        gdn_launch_t1_p28<false>(st, vec8, gx, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state, o_out,
                                 nullptr, nullptr, nullptr, fused_q ? pq : GdnPreqDev{});
        s = hip_err(hipGetLastError(), "launch_gdn_fused_t1_step(p28)");
        if (!s.ok() || !want_q || fused_q) return s;
        return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
    }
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
    s = hip_err(hipGetLastError(), "launch_gdn_fused_t1_step");
    if (!s.ok() || !want_q) return s;
    return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}
} // namespace

// ---- [P15-W2] fused conv + qk-norm + recurrent step for <= 16 tokens ------------------------------------------------
namespace {
std::atomic<int> g_gdn_fuse_conv_mt_override{-1};  // -1 env/default, 0 off, 1 on
} // namespace

void gdn_set_fuse_conv_mt_override_for_test(int mode) {
    g_gdn_fuse_conv_mt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gdn_fuse_conv_mt_enabled() noexcept {
    const int ov = g_gdn_fuse_conv_mt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_FUSE_CONV_MT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W12] MAGNETO_Q4_GDN_STEP_W12 (default 1; "0" disables): token-capacity-specialized k_gdn_fused_mt_step<kVec8, kMaxT>
// (kMaxT = 1 / 4 / 8 / 16) + the next-token qkv_raw prefetch of k_gdn_conv_qk_norm_prefill. 0-bit-diff either way. Env read
// once per process (HipGraph-capture invariant); test override -1 env/default, 0 off, else on (host-side only, never while a
// captured graph of the step / prefill is alive).
namespace {
std::atomic<int> g_gdn_step_w12_override{-1};
} // namespace

void gdn_set_step_w12_override_for_test(int mode) {
    g_gdn_step_w12_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gdn_step_w12_enabled() noexcept {
    const int ov = g_gdn_step_w12_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_STEP_W12");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

bool gdn_fused_mt_step_supported(const Q4Batch& batch, const GdnDims& dims) noexcept {
    if (!check_dims(dims).ok()) return false;
    const uint32_t ratio = dims.num_v_heads / dims.num_k_heads;
    return batch.num_tokens >= 1u && batch.num_tokens <= kGdnMtMaxT && ratio >= 1u && ratio <= kGdnMtMaxRatio &&
           batch.num_seqs >= 1u && batch.num_seqs <= 65535u;
}

// ---- [P29] MAGNETO_Q4_GDN_MT_PREQ_P29 (default 0 opt-in after A/B pruning; non-empty non-"0" enables) -----------------------------
// Env read once per process (HipGraph-capture invariant); test override -1 env / default, 0 off, else on (host-side only).
namespace {
std::atomic<int>      g_gdn_mt_preq_p29_override{-1};
std::atomic<uint64_t> g_gdn_mt_preq_p29_launches{0u};
} // namespace

void set_qwen4_gdn_mt_preq_p29_override_for_test(int mode) {
    g_gdn_mt_preq_p29_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_gdn_mt_preq_p29_enabled() noexcept {
    const int ov = g_gdn_mt_preq_p29_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_MT_PREQ_P29");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

uint64_t qwen4_gdn_mt_preq_p29_launches_for_test() noexcept { return g_gdn_mt_preq_p29_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_mt_preq_p29_launches_for_test() noexcept { g_gdn_mt_preq_p29_launches.store(0u, std::memory_order_relaxed); }

namespace {
// Fused-epilogue descriptor of an mt launch (caller: the fused-kernel branch, i.e. gdn_fused_mt_step_supported holds): P29 on, ONE
// sequence, 2 <= T <= 16 (kMaxT in {4, 8, 16}; T == 1 keeps the plain kernel + w14), plus every check of gdn_p28_preq_dev (nv in
// {16, 32}, z / norm_w / suh sizes, ticket U32 [T] 4 B aligned, 4 B aligned o, the dense-ws slice contract). false -> plain kernel,
// then launch_gated_rmsnorm_had_quant_w14 (which re-validates `p` and reports a bad descriptor).
bool gdn_p29_mt_preq_dev(const Q4GdnPreqOut& p, const Q4Batch& batch, uint32_t nv, const DeviceView& o_out, GdnPreqDev* out) {
    if (!p.valid() || !qwen4_gdn_mt_preq_p29_enabled()) return false;
    if (batch.num_seqs != 1u || batch.num_tokens < 2u || batch.num_tokens > kGdnMtMaxT) return false;
    return gdn_p28_preq_dev(p, batch.num_tokens, nv, o_out, out);
}

// One k_gdn_mt_step_preq_p29 enqueue (grid / block of the plain mt kernels). kAb == false: ab_* null; kAb == true: a_raw / b_raw
// null. maxt in {4, 8, 16} (T >= 2).
template <bool kAb>
void gdn_launch_mt_p29(hipStream_t st, bool vec8, uint32_t gx, uint32_t maxt, const Q4Batch& batch, const GdnDims& dims,
                       const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw, const uint16_t* ab_x,
                       const uint16_t* ab_wa, const uint16_t* ab_wb, const DeviceView& conv_w, const DeviceView& A_log,
                       const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                       const DeviceView& o_out, const GdnPreqDev& pq) {
    auto go = [&](auto vec_tag, auto maxt_tag) {
        constexpr bool     kV = decltype(vec_tag)::value;
        constexpr uint32_t kT = decltype(maxt_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_mt_step_preq_p29<kV, kT, kAb>), dim3(gx, batch.num_seqs), dim3(kGdnMtThreads), 0,
                           st, static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),
                           static_cast<const uint16_t*>(b_raw.dev_ptr), ab_x, ab_wa, ab_wb,
                           static_cast<const uint16_t*>(conv_w.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),
                           static_cast<const uint16_t*>(dt_bias.dev_ptr), static_cast<uint16_t*>(conv_state.base.dev_ptr),
                           conv_state.stride_bytes / 2u, static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),
                           dims.num_k_heads, dims.num_v_heads, pq);
    };
    auto go_t = [&](auto vec_tag) {
        if (maxt <= 4u) go(vec_tag, std::integral_constant<uint32_t, 4u>{});
        else if (maxt <= 8u) go(vec_tag, std::integral_constant<uint32_t, 8u>{});
        else go(vec_tag, std::integral_constant<uint32_t, 16u>{});
    };
    if (vec8) go_t(std::true_type{});
    else go_t(std::false_type{});
}

Status gdn_fused_mt_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                         const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                         const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                         const DeviceView& o_out, const DeviceView& workspace, const Q4GdnPreqOut& preq);
} // namespace

Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                const DeviceView& workspace) {
    return gdn_fused_mt_impl(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state, o_out,
                             workspace, kGdnNoPreq);
}

Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                const DeviceView& workspace, const Q4GdnPreqOut& preq) {
    return gdn_fused_mt_impl(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state, o_out,
                             workspace, preq);
}

namespace {
Status gdn_fused_mt_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                         const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                         const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                         const DeviceView& o_out, const DeviceView& workspace, const Q4GdnPreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    const bool want_q = preq.valid();
    if (!(q4_gdn_fuse_conv_mt_enabled() && gdn_fused_mt_step_supported(batch, dims))) {
        // Separate launches (the 0-bit-diff reference of the fused kernel): conv (+ record update) -> recurrent step that
        // fuses the qk-norm. Needs workspace >= gdn_conv_workspace_bytes(num_tokens, dims).
        Status s = launch_gdn_conv_only(stream, batch, dims, qkv_raw, conv_w, conv_state, workspace);
        if (!s.ok()) return s;
        s = launch_gdn_recurrent_step_from_conv(stream, batch, dims, workspace, a_raw, b_raw, A_log, dt_bias, state, o_out);
        // [P29] preq on the separate-launch path: never fused, the IEEE-strict reference tail.
        if (!s.ok() || !want_q) return s;
        return gdn_p28_preq_unfused(stream, preq, o_out, batch.num_tokens, dims.num_v_heads);
    }
    Status s = check_batch(batch);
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

    // 8 B vector access of qkv_raw / conv_w / conv records (4 channels per lane); else scalar BF16 accesses.
    const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                      (conv_state.stride_bytes & 15u) == 0u;
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = detail::moe_grid_avoid_stall(batch.num_seqs, nk, kGdnMtThreads / 32u);
    // [P16-W12] smallest token capacity holding num_tokens (>= every sequence length); a pure function of the host
    // shape + the cached knob, so graph capture stays valid. Knob off: kMaxT = 16 (the pre-W12 kernel).
    const bool     w12  = q4_gdn_step_w12_enabled();
    const uint32_t maxt = !w12 ? 16u : (T == 1u ? 1u : (T <= 4u ? 4u : (T <= 8u ? 8u : 16u)));
    // [P29] fused Q4GdnPreqOut epilogue (k_gdn_mt_step_preq_p29) when the descriptor validates; else the plain kernel (+ w14 below).
    GdnPreqDev pq{};
    if (want_q && gdn_p29_mt_preq_dev(preq, batch, nv, o_out, &pq)) {
        gdn_launch_mt_p29<false>(st, vec8, gx, maxt, batch, dims, qkv_raw, a_raw, b_raw, nullptr, nullptr, nullptr, conv_w, A_log,
                                 dt_bias, conv_state, state, o_out, pq);
        s = hip_err(hipGetLastError(), "launch_gdn_fused_mt_step(p29)");
        if (s.ok()) g_gdn_mt_preq_p29_launches.fetch_add(1u, std::memory_order_relaxed);
        return s;
    }
#define MAGNETO_Q4_GDN_MT(VEC, MAXT)                                                                                  \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_fused_mt_step<VEC, MAXT>), dim3(gx, batch.num_seqs), dim3(kGdnMtThreads), \
                       0, st, static_cast<const uint16_t*>(qkv_raw.dev_ptr),                                            \
                       static_cast<const uint16_t*>(a_raw.dev_ptr), static_cast<const uint16_t*>(b_raw.dev_ptr),       \
                       static_cast<const uint16_t*>(conv_w.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),      \
                       static_cast<const uint16_t*>(dt_bias.dev_ptr),                                                  \
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,                  \
                       static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,                               \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),                                          \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                        \
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),                                       \
                       static_cast<uint16_t*>(o_out.dev_ptr), nk, nv)
    if (vec8) {
        if (maxt == 1u) {
            MAGNETO_Q4_GDN_MT(true, 1u);
        } else if (maxt == 4u) {
            MAGNETO_Q4_GDN_MT(true, 4u);
        } else if (maxt == 8u) {
            MAGNETO_Q4_GDN_MT(true, 8u);
        } else {
            MAGNETO_Q4_GDN_MT(true, 16u);
        }
    } else {
        if (maxt == 1u) {
            MAGNETO_Q4_GDN_MT(false, 1u);
        } else if (maxt == 4u) {
            MAGNETO_Q4_GDN_MT(false, 4u);
        } else if (maxt == 8u) {
            MAGNETO_Q4_GDN_MT(false, 8u);
        } else {
            MAGNETO_Q4_GDN_MT(false, 16u);
        }
    }
#undef MAGNETO_Q4_GDN_MT
    s = hip_err(hipGetLastError(), "launch_gdn_fused_mt_step");
    if (!s.ok() || !want_q) return s;
    return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}
} // namespace

// ---- [P18-W2] fused gdn_ab + GDN step (MAGNETO_Q4_GDN_AB_MT_P18, default 1; "0" disables) ------------------------------
// k_q4_gdn_ab_bf16 + k_gdn_fused_t1_step / k_gdn_fused_mt_step in ONE launch (see gdn_mt_step_body / gdn_t1_step_body kAb). Env read
// once per process (HipGraph-capture invariant); test override -1 env / default, 0 off, else on.
namespace {
std::atomic<int>      g_gdn_ab_mt_p18_override{-1};
std::atomic<uint64_t> g_gdn_ab_mt_p18_launches{0};

constexpr uint32_t kGdnAbHidden = 2048u;

bool gdn_ab_p18_common_ok(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                          const DeviceView& w_b, uint32_t hidden) noexcept {
    if (!q4_gdn_ab_mt_p18_enabled() || hidden != kGdnAbHidden || !check_dims(dims).ok()) return false;
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    if (nk == 0u || nv % nk != 0u || batch.num_tokens < 1u || batch.num_seqs < 1u || batch.num_seqs > 65535u) return false;
    const uint64_t T = batch.num_tokens;
    return fits(x, T * hidden * 2u) && fits(w_a, uint64_t(nv) * hidden * 2u) && fits(w_b, uint64_t(nv) * hidden * 2u) &&
           aligned16(x) && aligned16(w_a) && aligned16(w_b);
}
} // namespace

void gdn_set_ab_mt_p18_override_for_test(int mode) {
    g_gdn_ab_mt_p18_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gdn_ab_mt_p18_enabled() noexcept {
    const int ov = g_gdn_ab_mt_p18_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_AB_MT_P18");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t q4_gdn_ab_mt_p18_launches_for_test() noexcept { return g_gdn_ab_mt_p18_launches.load(std::memory_order_relaxed); }

void q4_gdn_ab_mt_p18_reset_launches_for_test() noexcept { g_gdn_ab_mt_p18_launches.store(0u, std::memory_order_relaxed); }

bool gdn_ab_t1_step_p18_supported(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                                  const DeviceView& w_b, uint32_t hidden) noexcept {
    if (!gdn_ab_p18_common_ok(batch, dims, x, w_a, w_b, hidden)) return false;
    return batch.num_tokens == batch.num_seqs && dims.num_v_heads / dims.num_k_heads <= kGdnT1AbMaxRatio;
}

bool gdn_ab_mt_step_p18_supported(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                                  const DeviceView& w_b, uint32_t hidden) noexcept {
    return gdn_ab_p18_common_ok(batch, dims, x, w_a, w_b, hidden) && gdn_fused_mt_step_supported(batch, dims);
}

// ---- [P29W3] MAGNETO_Q4_GDN_MT_P29W3 (opt-in default 0 after P29-W3 A/B; exactly "1" enables) ------------------------------------
// Env read once per process (HipGraph-capture invariant); test override -1 env / opt-in default, 0 off, else on (host-side only).
namespace {
std::atomic<int>      g_gdn_mt_p29w3_override{-1};
std::atomic<uint64_t> g_gdn_mt_p29w3_launches{0u};
} // namespace

void set_qwen4_gdn_mt_p29w3_override_for_test(int mode) {
    g_gdn_mt_p29w3_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_gdn_mt_p29w3_enabled() noexcept {
    const int ov = g_gdn_mt_p29w3_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_MT_P29W3");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

uint64_t qwen4_gdn_mt_p29w3_launches_for_test() noexcept { return g_gdn_mt_p29w3_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_mt_p29w3_launches_for_test() noexcept { g_gdn_mt_p29w3_launches.store(0u, std::memory_order_relaxed); }

// ---- [P29W5] MAGNETO_Q4_GDN_MT_P29W5 (default 1; exactly "0" disables) ------------------------------------------------------------
// Env read once per process (HipGraph-capture invariant); test override -1 env / default, 0 off, else on (host-side only).
namespace {
std::atomic<int>      g_gdn_mt_p29w5_override{-1};
std::atomic<uint64_t> g_gdn_mt_p29w5_launches{0u};

bool gdn_mt_p29w5_env() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_MT_P29W5");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";  // [P29-W5 pruned to opt-in 0 after A/B]
    }();
    return enabled;
}

// Dispatch: an override >= 0 is final; at -1 the knob yields to an explicitly pinned P29W3 override (its suite's exact routes).
bool gdn_mt_p29w5_dispatch() noexcept {
    const int ov = g_gdn_mt_p29w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (g_gdn_mt_p29w3_override.load(std::memory_order_relaxed) >= 0) return false;
    return gdn_mt_p29w5_env();
}
} // namespace

void qwen4_gdn_set_mt_p29w5_override_for_test(int mode) {
    g_gdn_mt_p29w5_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_gdn_get_mt_p29w5_override_for_test() noexcept { return g_gdn_mt_p29w5_override.load(std::memory_order_relaxed); }

bool qwen4_gdn_mt_p29w5_enabled() noexcept {
    const int ov = g_gdn_mt_p29w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return gdn_mt_p29w5_env();
}

uint64_t qwen4_gdn_mt_p29w5_launches_for_test() noexcept { return g_gdn_mt_p29w5_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_mt_p29w5_launches_for_test() noexcept { g_gdn_mt_p29w5_launches.store(0u, std::memory_order_relaxed); }

namespace {
Status gdn_ab_t1_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                      const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw, const DeviceView& conv_w,
                      const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                      const SlotStateView& state, const DeviceView& o_out, const Q4GdnPreqOut& preq);
} // namespace

Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) {
    return gdn_ab_t1_impl(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias, conv_state, state, o_out,
                          kGdnNoPreq);
}

Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnPreqOut& preq) {
    return gdn_ab_t1_impl(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias, conv_state, state, o_out, preq);
}

namespace {
Status gdn_ab_t1_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                      const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw, const DeviceView& conv_w,
                      const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                      const SlotStateView& state, const DeviceView& o_out, const Q4GdnPreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!gdn_ab_t1_step_p18_supported(batch, dims, x, w_a, w_b, hidden)) {
        return bad("launch_gdn_ab_t1_step_p18: unsupported (knob off, hidden != 2048, num_tokens != num_seqs, ratio > 4, "
                   "unaligned / small x, w_a, w_b)");
    }
    Status s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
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
    // [P28] zero-LDS-reduction kernel with the fused a / b dots (+ the fused preq epilogue when the descriptor validates). The P18
    // launch counter keeps counting every fused-a / b t1 enqueue (both kernels compute the identical P18 contract).
    const bool want_q = preq.valid();
    if (qwen4_gdn_p28_enabled() && nv / nk <= kGdnT1AbMaxRatio) {
        GdnPreqDev pq{};
        const bool fused_q = want_q && gdn_p28_preq_dev(preq, uint32_t(T), nv, o_out, &pq);
        gdn_launch_t1_p28<true>(st, vec8, gx, batch, dims, qkv_raw, DeviceView{}, DeviceView{}, conv_w, A_log, dt_bias, conv_state,
                                state, o_out, static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w_a.dev_ptr),
                                static_cast<const uint16_t*>(w_b.dev_ptr), fused_q ? pq : GdnPreqDev{});
        s = hip_err(hipGetLastError(), "launch_gdn_ab_t1_step_p18(p28)");
        if (!s.ok()) return s;
        g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        if (!want_q || fused_q) return s;
        return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
    }
#define MAGNETO_Q4_GDN_AB_T1(VEC)                                                                                          \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_q4_gdn_ab_t1_step_p18<VEC>), dim3(gx, batch.num_seqs), dim3(256), 0, st,         \
                       static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(x.dev_ptr),            \
                       static_cast<const uint16_t*>(w_a.dev_ptr), static_cast<const uint16_t*>(w_b.dev_ptr),              \
                       static_cast<const uint16_t*>(conv_w.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),         \
                       static_cast<const uint16_t*>(dt_bias.dev_ptr), static_cast<uint16_t*>(conv_state.base.dev_ptr),    \
                       conv_state.stride_bytes / 2u, static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,    \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),                                             \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                           \
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),   \
                       nk, nv)
    if (vec8) {
        MAGNETO_Q4_GDN_AB_T1(true);
    } else {
        MAGNETO_Q4_GDN_AB_T1(false);
    }
#undef MAGNETO_Q4_GDN_AB_T1
    const Status r = hip_err(hipGetLastError(), "launch_gdn_ab_t1_step_p18");
    if (r.ok()) g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
    if (!r.ok() || !want_q) return r;
    return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}
} // namespace

namespace {
Status gdn_ab_mt_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                      const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw, const DeviceView& conv_w,
                      const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                      const SlotStateView& state, const DeviceView& o_out, const Q4GdnPreqOut& preq);
} // namespace

Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) {
    return gdn_ab_mt_impl(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias, conv_state, state, o_out,
                          kGdnNoPreq);
}

Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnPreqOut& preq) {
    return gdn_ab_mt_impl(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias, conv_state, state, o_out,
                          preq);
}

namespace {
Status gdn_ab_mt_impl(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                      const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw, const DeviceView& conv_w,
                      const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                      const SlotStateView& state, const DeviceView& o_out, const Q4GdnPreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!gdn_ab_mt_step_p18_supported(batch, dims, x, w_a, w_b, hidden)) {
        return bad("launch_gdn_ab_mt_step_p18: unsupported (knob off, hidden != 2048, num_tokens > 16, ratio not in {1, 2}, "
                   "unaligned / small x, w_a, w_b)");
    }
    Status s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, T * dims.v_dim() * 2u)) return bad("o_out too small");

    const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                      (conv_state.stride_bytes & 15u) == 0u;
    const auto     st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx   = detail::moe_grid_avoid_stall(batch.num_seqs, nk, kGdnMtThreads / 32u);
    // Same token-capacity specialization as launch_gdn_fused_mt_step (MAGNETO_Q4_GDN_STEP_W12).
    const bool     w12  = q4_gdn_step_w12_enabled();
    const uint32_t maxt = !w12 ? 16u : (T == 1u ? 1u : (T <= 4u ? 4u : (T <= 8u ? 8u : 16u)));
    // [P29] fused Q4GdnPreqOut epilogue (k_gdn_mt_step_preq_p29<.., true>) when the descriptor validates; else the plain kernel
    // (+ w14 below). The P18 launch counter counts both kernels (both compute the identical P18 contract).
    const bool want_q = preq.valid();
    GdnPreqDev pq{};
    if (want_q && gdn_p29_mt_preq_dev(preq, batch, nv, o_out, &pq)) {
        gdn_launch_mt_p29<true>(st, vec8, gx, maxt, batch, dims, qkv_raw, DeviceView{}, DeviceView{},
                                static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w_a.dev_ptr),
                                static_cast<const uint16_t*>(w_b.dev_ptr), conv_w, A_log, dt_bias, conv_state, state, o_out, pq);
        s = hip_err(hipGetLastError(), "launch_gdn_ab_mt_step_p18(p29)");
        if (!s.ok()) return s;
        g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        g_gdn_mt_preq_p29_launches.fetch_add(1u, std::memory_order_relaxed);
        return s;
    }
    // [P29W3] 4 x 128-thread workgroups per (k-head, sequence) (k_q4_gdn_ab_mt_step_p29w3): plain signature only (any valid
    // Q4GdnPreqOut keeps the P18 / P29 kernels), kVec8, 2 <= T <= 8, nk in {8, 16}, nv == 2 nk. Grid x = 4 x the P18 grid (the same
    // stall-avoidance padding in k-heads and the same total wave count). o / S / conv records 0-bit-diff vs the P18 kernel.
    if (!want_q && vec8 && gdn_mt_p29w3_shape_ok(uint32_t(T), nk, nv) && qwen4_gdn_mt_p29w3_enabled()) {
        hipLaunchKernelGGL(k_q4_gdn_ab_mt_step_p29w3, dim3(gx * kGdnP29w3Subs, batch.num_seqs), dim3(kGdnP29w3Threads), 0, st,
                           static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(x.dev_ptr),
                           static_cast<const uint16_t*>(w_a.dev_ptr), static_cast<const uint16_t*>(w_b.dev_ptr),
                           static_cast<const uint16_t*>(conv_w.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),
                           static_cast<const uint16_t*>(dt_bias.dev_ptr), static_cast<uint16_t*>(conv_state.base.dev_ptr),
                           conv_state.stride_bytes / 2u, static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr), nk,
                           nv);
        s = hip_err(hipGetLastError(), "launch_gdn_ab_mt_step_p18(p29w3)");
        if (!s.ok()) return s;
        g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        g_gdn_mt_p29w3_launches.fetch_add(1u, std::memory_order_relaxed);
        return s;
    }
    // [P29W5] the P18 kernel's grid / block / token capacity with BF16 vs (<= 16 KiB LDS at kMaxT <= 8), the low-VGPR fused a / b
    // pair and LDS k / q broadcasts (k_q4_gdn_ab_mt_step_p29w5): o / S / conv records 0-bit-diff vs the P18 kernel. A valid
    // Q4GdnPreqOut that did not fuse (above) runs the unfused w14 afterwards, exactly like the P18 path below.
    if (gdn_mt_p29w5_dispatch()) {
#define MAGNETO_Q4_GDN_AB_MT_P29W5(VEC, MAXT)                                                                              \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_q4_gdn_ab_mt_step_p29w5<VEC, MAXT>), dim3(gx, batch.num_seqs),                    \
                       dim3(kGdnMtThreads), 0, st, static_cast<const uint16_t*>(qkv_raw.dev_ptr),                          \
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w_a.dev_ptr),                 \
                       static_cast<const uint16_t*>(w_b.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),            \
                       static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),         \
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,                      \
                       static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,                                   \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),                                              \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                            \
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),    \
                       nk, nv)
        if (vec8) {
            if (maxt == 1u) {
                MAGNETO_Q4_GDN_AB_MT_P29W5(true, 1u);
            } else if (maxt == 4u) {
                MAGNETO_Q4_GDN_AB_MT_P29W5(true, 4u);
            } else if (maxt == 8u) {
                MAGNETO_Q4_GDN_AB_MT_P29W5(true, 8u);
            } else {
                MAGNETO_Q4_GDN_AB_MT_P29W5(true, 16u);
            }
        } else {
            if (maxt == 1u) {
                MAGNETO_Q4_GDN_AB_MT_P29W5(false, 1u);
            } else if (maxt == 4u) {
                MAGNETO_Q4_GDN_AB_MT_P29W5(false, 4u);
            } else if (maxt == 8u) {
                MAGNETO_Q4_GDN_AB_MT_P29W5(false, 8u);
            } else {
                MAGNETO_Q4_GDN_AB_MT_P29W5(false, 16u);
            }
        }
#undef MAGNETO_Q4_GDN_AB_MT_P29W5
        s = hip_err(hipGetLastError(), "launch_gdn_ab_mt_step_p18(p29w5)");
        if (!s.ok()) return s;
        g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        g_gdn_mt_p29w5_launches.fetch_add(1u, std::memory_order_relaxed);
        if (!want_q) return s;
        return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
    }
#define MAGNETO_Q4_GDN_AB_MT(VEC, MAXT)                                                                                    \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_q4_gdn_ab_mt_step_p18<VEC, MAXT>), dim3(gx, batch.num_seqs),                      \
                       dim3(kGdnMtThreads), 0, st, static_cast<const uint16_t*>(qkv_raw.dev_ptr),                          \
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w_a.dev_ptr),                 \
                       static_cast<const uint16_t*>(w_b.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),            \
                       static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),         \
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,                      \
                       static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,                                   \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),                                              \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                            \
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),    \
                       nk, nv)
    if (vec8) {
        if (maxt == 1u) {
            MAGNETO_Q4_GDN_AB_MT(true, 1u);
        } else if (maxt == 4u) {
            MAGNETO_Q4_GDN_AB_MT(true, 4u);
        } else if (maxt == 8u) {
            MAGNETO_Q4_GDN_AB_MT(true, 8u);
        } else {
            MAGNETO_Q4_GDN_AB_MT(true, 16u);
        }
    } else {
        if (maxt == 1u) {
            MAGNETO_Q4_GDN_AB_MT(false, 1u);
        } else if (maxt == 4u) {
            MAGNETO_Q4_GDN_AB_MT(false, 4u);
        } else if (maxt == 8u) {
            MAGNETO_Q4_GDN_AB_MT(false, 8u);
        } else {
            MAGNETO_Q4_GDN_AB_MT(false, 16u);
        }
    }
#undef MAGNETO_Q4_GDN_AB_MT
    const Status r = hip_err(hipGetLastError(), "launch_gdn_ab_mt_step_p18");
    if (r.ok()) g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
    if (!r.ok() || !want_q) return r;
    return gdn_p28_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}
} // namespace

// ---- [P25] tree verify launchers ----------------------------------------------------------------------------------------
bool gdn_tree_mt_step_p25_supported(const Q4Batch& batch, const GdnDims& dims) noexcept {
    if (!check_dims(dims).ok()) return false;
    const uint32_t ratio = dims.num_v_heads / dims.num_k_heads;
    return batch.num_seqs == 1u && batch.num_tokens >= 1u && batch.num_tokens <= kQ4TreeMaxNodes &&
           batch.num_tokens <= kGdnMtMaxT && ratio >= 1u && ratio <= kGdnMtMaxRatio;
}

Status launch_gdn_tree_mt_step_p25(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& tree,
                                   const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                   const DeviceView& ab_x, const DeviceView& ab_wa, const DeviceView& ab_wb, uint32_t hidden,
                                   const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                   const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!gdn_tree_mt_step_p25_supported(batch, dims)) {
        return bad("launch_gdn_tree_mt_step_p25: unsupported (one sequence of <= 16 rows, nv / nk in {1, 2})");
    }
    Status s = check_batch(batch);
    if (!s.ok()) return s;
    if (!fits(tree, uint64_t(kQ4TreeDescInts) * 4u)) return bad("launch_gdn_tree_mt_step_p25: tree descriptor too small");
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    const bool     ab = ab_x.dev_ptr != nullptr;
    if (ab) {
        if (!gdn_ab_p18_common_ok(batch, dims, ab_x, ab_wa, ab_wb, hidden)) {
            return bad("launch_gdn_tree_mt_step_p25: fused a / b needs the P18 knob, hidden == 2048 and 16 B aligned x / w_a / w_b");
        }
    } else if (!fits(a_raw, T * nv * 2u) || !fits(b_raw, T * nv * 2u)) {
        return bad("a_raw/b_raw too small");
    }
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, T * dims.v_dim() * 2u)) return bad("o_out too small");

    const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                      (conv_state.stride_bytes & 15u) == 0u;
    const auto     st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx   = detail::moe_grid_avoid_stall(batch.num_seqs, nk, kGdnMtThreads / 32u);
    // Smallest token capacity holding the tree (kMaxT is 0-bit-diff for any capacity >= the row count).
    const uint32_t maxt = T <= 4u ? 4u : (T <= 8u ? 8u : 16u);
    auto go = [&](auto vec_tag, auto maxt_tag, auto ab_tag) {
        constexpr bool     kV = decltype(vec_tag)::value;
        constexpr uint32_t kT = decltype(maxt_tag)::value;
        constexpr bool     kA = decltype(ab_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_tree_mt_step_p25<kV, kT, kA>), dim3(gx, batch.num_seqs), dim3(kGdnMtThreads), 0,
                           st, static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),
                           static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(ab_x.dev_ptr),
                           static_cast<const uint16_t*>(ab_wa.dev_ptr), static_cast<const uint16_t*>(ab_wb.dev_ptr),
                           static_cast<const uint16_t*>(conv_w.dev_ptr), static_cast<const uint16_t*>(A_log.dev_ptr),
                           static_cast<const uint16_t*>(dt_bias.dev_ptr), static_cast<uint16_t*>(conv_state.base.dev_ptr),
                           conv_state.stride_bytes / 2u, static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<const int32_t*>(tree.dev_ptr),
                           static_cast<uint16_t*>(o_out.dev_ptr), nk, nv);
    };
    auto go_t = [&](auto vec_tag, auto ab_tag) {
        if (maxt == 4u) go(vec_tag, std::integral_constant<uint32_t, 4u>{}, ab_tag);
        else if (maxt == 8u) go(vec_tag, std::integral_constant<uint32_t, 8u>{}, ab_tag);
        else go(vec_tag, std::integral_constant<uint32_t, 16u>{}, ab_tag);
    };
    auto go_a = [&](auto vec_tag) {
        if (ab) go_t(vec_tag, std::true_type{});
        else go_t(vec_tag, std::false_type{});
    };
    if (vec8) go_a(std::true_type{});
    else go_a(std::false_type{});
    return hip_err(hipGetLastError(), "launch_gdn_tree_mt_step_p25");
}

Status launch_ple_tree_conv_add_p25(HipStream& stream, const Q4Batch& batch, const DeviceView& tree, const DeviceView& h,
                                    const DeviceView& gv, const DeviceView& norm_conv_w, const DeviceView& conv_w,
                                    const SlotStateView& conv_state, const DeviceView& workspace, uint32_t hidden,
                                    uint32_t hc, float eps) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (hidden == 0u || hc == 0u) return bad("launch_ple_tree_conv_add_p25: hidden / hc must be non-zero");
    if (batch.num_seqs != 1u || batch.num_tokens > kQ4TreeMaxNodes) {
        return bad("launch_ple_tree_conv_add_p25: one sequence of <= 16 tree rows");
    }
    if (!fits(batch.cu_seqlens, 2u * 4u) || !fits(batch.seq_state_in, 4u) ||
        !fits(batch.tok_state_out, uint64_t(batch.num_tokens) * 4u)) {
        return bad("launch_ple_tree_conv_add_p25: batch descriptors too small");
    }
    if (!fits(tree, uint64_t(kQ4TreeDescInts) * 4u)) return bad("launch_ple_tree_conv_add_p25: tree descriptor too small");
    const uint32_t C = hc * hidden;
    const uint64_t n = uint64_t(batch.num_tokens) * C;
    if (!fits(h, n * 2u) || !fits(gv, n * 2u)) return bad("launch_ple_tree_conv_add_p25: h/gv too small");
    if (!fits(norm_conv_w, uint64_t(C) * 2u)) return bad("launch_ple_tree_conv_add_p25: norm_conv_w too small");
    if (!fits(conv_w, uint64_t(C) * kQ4PleConvK * 2u)) return bad("launch_ple_tree_conv_add_p25: conv_w too small");
    const uint64_t rec_bytes = uint64_t(kQ4PleConvHistory) * C * 2u;
    if (conv_state.base.dev_ptr == nullptr || conv_state.base.size < rec_bytes || conv_state.stride_bytes < rec_bytes ||
        (conv_state.stride_bytes % 2u) != 0u) {
        return bad("launch_ple_tree_conv_add_p25: conv_state too small / bad stride");
    }
    if (!fits(workspace, ple_conv_workspace_bytes(batch.num_tokens, hidden, hc))) {
        return bad("launch_ple_tree_conv_add_p25: workspace too small");
    }
    // xn = norm_conv(gv): the very launch launch_ple_dilated_conv_add issues (per token row, bit-identical).
    const DeviceView xn = workspace.slice(0, n * 2u);
    Status s = launch_zero_centered_rmsnorm_bf16(stream, gv, norm_conv_w, xn, batch.num_tokens * hc, hidden, eps, hc);
    if (!s.ok()) return s;
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_ple_tree_conv_add_p25, dim3((C + 255u) / 256u, batch.num_seqs), dim3(256), 0, st,
                       static_cast<uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(gv.dev_ptr),
                       static_cast<const uint16_t*>(xn.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<const int32_t*>(tree.dev_ptr), C);
    return hip_err(hipGetLastError(), "launch_ple_tree_conv_add_p25");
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

// =====================================================================================================================
// [W9] Fused FITQ 2.0 GDN epilogue host launchers & rollback knob (MAGNETO_NO_Q4_W9_GDN_FITQ2_FUSE=1 disables)
// =====================================================================================================================
namespace {
std::atomic<int>      g_gdn_w9_fitq2_fuse_override{-1};
std::atomic<uint64_t> g_gdn_w9_fitq2_fuse_launches{0u};

bool gdn_w9_fitq2_preq_dev(const Q4GdnFitq2PreqOut& p, uint32_t T, uint32_t nv, const DeviceView& o_out,
                           GdnFitq2PreqDev* out) {
    if (T == 0u || (nv != 16u && nv != 32u) || !(p.eps > 0.0f)) return false;
    const uint64_t K          = uint64_t(nv) * kD;
    const uint64_t bf16_bytes = uint64_t(T) * K * 2u;
    if (!fits(p.z, bf16_bytes) || !fits(p.norm_w, uint64_t(kD) * 2u) ||
        !fits(p.sign_in_u32, uint64_t(K / 32u) * 4u) || !fits(p.a_i8_out, uint64_t(T) * K) ||
        !fits(p.scale_blk_out, uint64_t(T) * nv * 4u) || !fits(p.wsuma_out, uint64_t(T) * 4u) ||
        !fits(p.ticket, uint64_t(T) * 4u)) {
        return false;
    }
    auto mis = [](const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) != 0u; };
    if (mis(o_out, 16u) || mis(p.z, 16u) || mis(p.norm_w, 16u) || mis(p.a_i8_out, 16u) ||
        mis(p.sign_in_u32, 4u) || mis(p.scale_blk_out, 4u) || mis(p.wsuma_out, 4u) || mis(p.ticket, 4u)) {
        return false;
    }
    out->z         = static_cast<const uint16_t*>(p.z.dev_ptr);
    out->w         = static_cast<const uint16_t*>(p.norm_w.dev_ptr);
    out->sign_in   = static_cast<const uint32_t*>(p.sign_in_u32.dev_ptr);
    out->a_i8      = static_cast<int8_t*>(p.a_i8_out.dev_ptr);
    out->scale_blk = static_cast<float*>(p.scale_blk_out.dev_ptr);
    out->wsuma     = static_cast<float*>(p.wsuma_out.dev_ptr);
    out->ticket    = static_cast<uint32_t*>(p.ticket.dev_ptr);
    out->T         = T;
    out->hpw       = nv / 8u;
    out->eps       = p.eps;
    return true;
}

Status gdn_w9_fitq2_preq_unfused(HipStream& stream, const Q4GdnFitq2PreqOut& p, const DeviceView& o_out, uint32_t T,
                                 uint32_t nv) {
    return launch_q4_gdn_gated_rmsnorm_fitq2_quant(stream, o_out, p.z, p.norm_w, p.sign_in_u32, p.a_i8_out,
                                                   p.scale_blk_out, p.wsuma_out, T, nv, p.eps);
}

template <bool kAb>
void gdn_launch_t1_fitq2_w9(hipStream_t st, bool vec8, uint32_t gx, const Q4Batch& batch, const GdnDims& dims,
                            const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                            const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                            const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                            const uint16_t* ab_x, const uint16_t* ab_wa, const uint16_t* ab_wb,
                            const GdnFitq2PreqDev& fpq) {
#define MAGNETO_Q4_GDN_T1_FITQ2_W9(VEC)                                                                                        \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_t1_step_fitq2_w9<VEC, kAb>), dim3(gx, batch.num_seqs), dim3(256), 0, st,          \
                       static_cast<const uint16_t*>(qkv_raw.dev_ptr), static_cast<const uint16_t*>(a_raw.dev_ptr),             \
                       static_cast<const uint16_t*>(b_raw.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),              \
                       static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),             \
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,                          \
                       static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,                                       \
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),                                                  \
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),                                                \
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), static_cast<uint16_t*>(o_out.dev_ptr),        \
                       dims.num_k_heads, dims.num_v_heads, ab_x, ab_wa, ab_wb, fpq)
    if (vec8) {
        MAGNETO_Q4_GDN_T1_FITQ2_W9(true);
    } else {
        MAGNETO_Q4_GDN_T1_FITQ2_W9(false);
    }
#undef MAGNETO_Q4_GDN_T1_FITQ2_W9
    g_gdn_w9_fitq2_fuse_launches.fetch_add(1u, std::memory_order_relaxed);
}

template <bool kAb>
void gdn_launch_mt_fitq2_w9(hipStream_t st, bool vec8, uint32_t gx, uint32_t maxt, const Q4Batch& batch,
                            const GdnDims& dims, const DeviceView& qkv_raw, const DeviceView& a_raw,
                            const DeviceView& b_raw, const uint16_t* ab_x, const uint16_t* ab_wa, const uint16_t* ab_wb,
                            const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                            const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                            const GdnFitq2PreqDev& fpq) {
    auto go = [&](auto vec_tag, auto maxt_tag) {
        constexpr bool     kV = decltype(vec_tag)::value;
        constexpr uint32_t kT = decltype(maxt_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_gdn_mt_step_fitq2_w9<kV, kT, kAb>), dim3(gx, batch.num_seqs),
                           dim3(kGdnMtThreads), 0, st, static_cast<const uint16_t*>(qkv_raw.dev_ptr),
                           static_cast<const uint16_t*>(a_raw.dev_ptr), static_cast<const uint16_t*>(b_raw.dev_ptr),
                           ab_x, ab_wa, ab_wb, static_cast<const uint16_t*>(conv_w.dev_ptr),
                           static_cast<const uint16_t*>(A_log.dev_ptr), static_cast<const uint16_t*>(dt_bias.dev_ptr),
                           static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                           static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u,
                           static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                           static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                           static_cast<uint16_t*>(o_out.dev_ptr), dims.num_k_heads, dims.num_v_heads, fpq);
    };
    auto go_t = [&](auto vec_tag) {
        if (maxt <= 4u) go(vec_tag, std::integral_constant<uint32_t, 4u>{});
        else if (maxt <= 8u) go(vec_tag, std::integral_constant<uint32_t, 8u>{});
        else go(vec_tag, std::integral_constant<uint32_t, 16u>{});
    };
    if (vec8) go_t(std::true_type{});
    else go_t(std::false_type{});
    g_gdn_w9_fitq2_fuse_launches.fetch_add(1u, std::memory_order_relaxed);
}
} // namespace

void qwen4_gdn_set_w9_fitq2_fuse_override_for_test(int mode) {
    g_gdn_w9_fitq2_fuse_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_gdn_w9_fitq2_fuse_enabled() noexcept {
    const int ov = g_gdn_w9_fitq2_fuse_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_NO_Q4_W9_GDN_FITQ2_FUSE");
        return !(e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                  std::string_view(e) == "on" || std::string_view(e) == "TRUE" ||
                                  std::string_view(e) == "ON"));
    }();
    return enabled;
}

uint64_t qwen4_gdn_w9_fitq2_fuse_launches_for_test() noexcept {
    return g_gdn_w9_fitq2_fuse_launches.load(std::memory_order_relaxed);
}

void qwen4_gdn_reset_w9_fitq2_fuse_launches_for_test() noexcept {
    g_gdn_w9_fitq2_fuse_launches.store(0u, std::memory_order_relaxed);
}

Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w,
                                const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                                const SlotStateView& state, const DeviceView& o_out, const Q4GdnFitq2PreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!preq.valid() || !qwen4_gdn_w9_fitq2_fuse_enabled() || !qwen4_gdn_p28_enabled()) {
        Status s = launch_gdn_fused_t1_step(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias,
                                            conv_state, state, o_out);
        if (!s.ok() || !preq.valid()) return s;
        return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, batch.num_tokens, dims.num_v_heads);
    }
    if (batch.num_tokens != batch.num_seqs) return bad("launch_gdn_fused_t1_step(fitq2): requires num_tokens == num_seqs");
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

    GdnFitq2PreqDev fpq{};
    if (nv / nk <= kGdnT1P28MaxRatio && gdn_w9_fitq2_preq_dev(preq, uint32_t(T), nv, o_out, &fpq)) {
        const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                          (conv_state.stride_bytes & 15u) == 0u;
        const auto     st = static_cast<hipStream_t>(stream.native_handle());
        const uint32_t gx = detail::moe_grid_avoid_stall(batch.num_seqs, nk, 8u);
        gdn_launch_t1_fitq2_w9<false>(st, vec8, gx, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias,
                                      conv_state, state, o_out, nullptr, nullptr, nullptr, fpq);
        return hip_err(hipGetLastError(), "launch_gdn_fused_t1_step(fitq2_w9)");
    }
    s = launch_gdn_fused_t1_step(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state,
                                 o_out);
    if (!s.ok()) return s;
    return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}

Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnFitq2PreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!preq.valid() || !qwen4_gdn_w9_fitq2_fuse_enabled() || !qwen4_gdn_p28_enabled()) {
        Status s = launch_gdn_ab_t1_step_p18(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias,
                                             conv_state, state, o_out);
        if (!s.ok() || !preq.valid()) return s;
        return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, batch.num_tokens, dims.num_v_heads);
    }
    if (!gdn_ab_t1_step_p18_supported(batch, dims, x, w_a, w_b, hidden)) {
        return bad("launch_gdn_ab_t1_step_p18(fitq2): unsupported shape / alignment");
    }
    Status s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, T * dims.v_dim() * 2u)) return bad("o_out too small");

    GdnFitq2PreqDev fpq{};
    if (nv / nk <= kGdnT1AbMaxRatio && gdn_w9_fitq2_preq_dev(preq, uint32_t(T), nv, o_out, &fpq)) {
        const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                          (conv_state.stride_bytes & 15u) == 0u;
        const auto     st = static_cast<hipStream_t>(stream.native_handle());
        const uint32_t gx = detail::moe_grid_avoid_stall(batch.num_seqs, nk, 8u);
        gdn_launch_t1_fitq2_w9<true>(st, vec8, gx, batch, dims, qkv_raw, DeviceView{}, DeviceView{}, conv_w, A_log,
                                     dt_bias, conv_state, state, o_out, static_cast<const uint16_t*>(x.dev_ptr),
                                     static_cast<const uint16_t*>(w_a.dev_ptr),
                                     static_cast<const uint16_t*>(w_b.dev_ptr), fpq);
        s = hip_err(hipGetLastError(), "launch_gdn_ab_t1_step_p18(fitq2_w9)");
        if (s.ok()) g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        return s;
    }
    s = launch_gdn_ab_t1_step_p18(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias, conv_state,
                                  state, o_out);
    if (!s.ok()) return s;
    return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}

Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w,
                                const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                                const SlotStateView& state, const DeviceView& o_out, const DeviceView& workspace,
                                const Q4GdnFitq2PreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!preq.valid() || !qwen4_gdn_w9_fitq2_fuse_enabled() ||
        !(q4_gdn_fuse_conv_mt_enabled() && gdn_fused_mt_step_supported(batch, dims))) {
        Status s = launch_gdn_fused_mt_step(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias,
                                            conv_state, state, o_out, workspace);
        if (!s.ok() || !preq.valid()) return s;
        return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, batch.num_tokens, dims.num_v_heads);
    }
    Status s = check_batch(batch);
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

    GdnFitq2PreqDev fpq{};
    if (gdn_w9_fitq2_preq_dev(preq, uint32_t(T), nv, o_out, &fpq)) {
        const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                          (conv_state.stride_bytes & 15u) == 0u;
        const auto     st   = static_cast<hipStream_t>(stream.native_handle());
        const uint32_t gx   = detail::moe_grid_avoid_stall(batch.num_seqs, nk, kGdnMtThreads / 32u);
        const uint32_t maxt = (T <= 4u) ? 4u : (T <= 8u ? 8u : 16u);
        gdn_launch_mt_fitq2_w9<false>(st, vec8, gx, maxt, batch, dims, qkv_raw, a_raw, b_raw, nullptr, nullptr, nullptr,
                                      conv_w, A_log, dt_bias, conv_state, state, o_out, fpq);
        return hip_err(hipGetLastError(), "launch_gdn_fused_mt_step(fitq2_w9)");
    }
    s = launch_gdn_fused_mt_step(stream, batch, dims, qkv_raw, a_raw, b_raw, conv_w, A_log, dt_bias, conv_state, state,
                                 o_out, workspace);
    if (!s.ok()) return s;
    return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}

Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnFitq2PreqOut& preq) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!preq.valid() || !qwen4_gdn_w9_fitq2_fuse_enabled()) {
        Status s = launch_gdn_ab_mt_step_p18(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias,
                                             conv_state, state, o_out);
        if (!s.ok() || !preq.valid()) return s;
        return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, batch.num_tokens, dims.num_v_heads);
    }
    if (!gdn_ab_mt_step_p18_supported(batch, dims, x, w_a, w_b, hidden)) {
        return bad("launch_gdn_ab_mt_step_p18(fitq2): unsupported shape / alignment");
    }
    Status s = check_batch(batch);
    if (!s.ok()) return s;
    const uint32_t C  = dims.conv_channels();
    const uint32_t nk = dims.num_k_heads;
    const uint32_t nv = dims.num_v_heads;
    const uint64_t T  = batch.num_tokens;
    if (!fits(qkv_raw, T * C * 2u)) return bad("qkv_raw too small");
    if (!fits(conv_w, uint64_t(C) * kQ4GdnConvK * 2u)) return bad("conv_w too small");
    if (!fits(A_log, uint64_t(nv) * 2u) || !fits(dt_bias, uint64_t(nv) * 2u)) return bad("A_log/dt_bias too small");
    s = check_state(conv_state, uint64_t(kQ4GdnConvHistory) * C * 2u);
    if (!s.ok()) return s;
    s = check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!fits(o_out, T * dims.v_dim() * 2u)) return bad("o_out too small");

    GdnFitq2PreqDev fpq{};
    if (gdn_w9_fitq2_preq_dev(preq, uint32_t(T), nv, o_out, &fpq)) {
        const bool vec8 = (C & 7u) == 0u && aligned16(qkv_raw) && aligned16(conv_w) && aligned16(conv_state.base) &&
                          (conv_state.stride_bytes & 15u) == 0u;
        const auto     st   = static_cast<hipStream_t>(stream.native_handle());
        const uint32_t gx   = detail::moe_grid_avoid_stall(batch.num_seqs, nk, kGdnMtThreads / 32u);
        const uint32_t maxt = (T <= 4u) ? 4u : (T <= 8u ? 8u : 16u);
        gdn_launch_mt_fitq2_w9<true>(st, vec8, gx, maxt, batch, dims, qkv_raw, DeviceView{}, DeviceView{},
                                     static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w_a.dev_ptr),
                                     static_cast<const uint16_t*>(w_b.dev_ptr), conv_w, A_log, dt_bias, conv_state,
                                     state, o_out, fpq);
        s = hip_err(hipGetLastError(), "launch_gdn_ab_mt_step_p18(fitq2_w9)");
        if (s.ok()) g_gdn_ab_mt_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        return s;
    }
    s = launch_gdn_ab_mt_step_p18(stream, batch, dims, x, w_a, w_b, hidden, qkv_raw, conv_w, A_log, dt_bias, conv_state,
                                  state, o_out);
    if (!s.ok()) return s;
    return gdn_w9_fitq2_preq_unfused(stream, preq, o_out, uint32_t(T), nv);
}

} // namespace magneto::qwen4
