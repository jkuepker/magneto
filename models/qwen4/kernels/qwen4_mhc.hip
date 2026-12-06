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
//     k_hc_up_mix_x : one wave per PAIR of hidden indices, the 2 x hc W_up rows register-resident, loops over <= 16
//                     tokens; per index the arithmetic of the reference k_hc_up_mix (bit-identical, independent of T).
//     The reference one-wave-per-row kernels (k_hc_down / k_hc_up_mix) remain the fallback for unusual dims.
//   Class F (prefill, launch_hc_read_f / launch_hc_mixer_f; T >= 16, hc == 4, hc*H and lowrank % 16 == 0): hipBLASLt
//     hi/lo split GEMMs. hn (F32) is split in the norm pass into hn_hi = bf16(hn), hn_lo = bf16(hn - hi); z = hi.W^T +
//     lo.W^T runs as two BF16 -> F32 GEMMs into ONE F32 buffer (alpha = 1; beta = 0, then 1), so the FP32 activations
//     keep ~16 mantissa bits against the exact BF16 weights (~1e-5 rel_l2 vs FP64). inj is a SIMT F32 x BF16 kernel
//     (4 rows). SIMT kernels only fuse the elementwise parts (norm + split, silu + split, sigmoid * hn mean epilogue).
// Grids avoid the 2048*k +- 64 wave stall windows (detail::moe_grid_avoid_stall; padding blocks exit block-uniformly
// before any barrier). No kernel holds a dynamically indexed private array (PRIV = 0).

#include "qwen4_kernels.hpp"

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
            for (uint32_t s = 0; s < NS; ++s) {
                acc0 = fmaf(sigmoid_f32(da[s]), hnr[s * hidden + d0], acc0);
                if (has_d1) acc1 = fmaf(sigmoid_f32(db[s]), hnr[s * hidden + d0 + 1u], acc1);
            }
            uint16_t* xo = x_out + uint64_t(t0 + t) * hidden + d0;
            xo[0] = f2bf_rne(acc0 / float(NS));
            if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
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

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

uint32_t elementwise_blocks(uint64_t n) {
    const uint64_t b = (n + 255u) / 256u;
    // All users are grid-stride loops: padding blocks fall straight through.
    return detail::moe_grid_avoid_stall(1u, static_cast<uint32_t>(b < 8192u ? b : 8192u), 8u);
}

// Wave counts at the production shape (hc * H = 8192, rows = 256 + 4, H = 2048, T <= 16): down 130 blocks x 8 =
// 1040 waves, up_mix 128 x 8 = 1024 waves -- one resident round, far from every 2048*k +- 64 window (the former
// one-row / one-index-per-wave grids needed 260 / 256 blocks, padded to 265 = 2120 waves). moe_grid_avoid_stall stays
// as the general guard (padding blocks exit block-uniformly before any barrier).
template <uint32_t NIT>
void launch_down_x(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                   uint32_t T, uint32_t K, uint32_t rows) {
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
    const auto*    wd = static_cast<const uint16_t*>(w.w_down.dev_ptr);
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

    Status s = launch_zero_centered_rmsnorm(stream, h, Q4DType::BF16, w.norm_w, hn, Q4DType::F32,
                                            num_tokens * S, H, eps, /*weight_groups=*/S);
    if (!s.ok()) return s;

    // ---- Class X (strict SIMT): multi-wave K-split down(+inj), register-resident / T=1 streaming W_up ----
    const uint32_t nit       = static_cast<uint32_t>((K + 2047u) / 2048u);
    const bool     down_fast = nit <= 8u;
    const uint32_t Ku        = static_cast<uint32_t>(K);
    if (down_fast) {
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
    if (up_fast) {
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

// hn = hc_norm(h) (zero-centered, per-stream weights; same arithmetic as k_rmsnorm<BF16 -> F32>) in ONE pass, plus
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

// Class F collapse (see the header comment): norm + split -> [inj] -> hi/lo down GEMMs -> silu + split -> hi/lo up
// GEMMs -> sigmoid * hn mean epilogue. Enqueue-only (HipGraph-capturable), deterministic for a given T.
Status hc_collapse_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                     const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                     uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = w.hidden;
    const uint32_t S = w.hc;
    const uint32_t R = w.lowrank;
    if (!hc_class_f_supported(kQ4HcClassFMinTokens, H, S, R)) return bad("class F needs hc == 4, hc*H and lowrank % 16 == 0");
    const uint64_t K = uint64_t(S) * H;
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

Status launch_hc_write(HipStream& stream, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                       const DeviceView& inj, uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(h, n * 2u)) return bad("write h too small");
    if (!fits(y, uint64_t(num_tokens) * hidden * q4_dtype_bytes(y_dtype))) return bad("write y too small");
    if (!fits(inj, uint64_t(num_tokens) * hc * 4u)) return bad("write inj too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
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
