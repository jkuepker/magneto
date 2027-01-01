// models/nemochonk/kernels/nemochonk_wide_gdp.hip — NemoChonk wide residual, trunk norms, TP embedding gather and the
// GDP (Gated Delta Product) mixer kernels (§2 of docs/plans/2026-12-18-nemochonk-architecture.md), gfx1201 wave32.
//
//   k_nc_wide_init            : streams[t, s, :] = embed[t, :]                       (block / token, uint4 fast path)
//   k_nc_wide_read_rmsnorm    : sum_s sigmoid(read_logit[s]) * streams -> RMSNorm   (block / token, LDS block sum)
//   k_nc_wide_write           : streams = streams * r[s] + (update + extra) * w[s]  (block / token, in place)
//   k_nc_rmsnorm / k_nc_layernorm : wave / row (dim <= 256) or block / row (dim > 256)
//   k_nc_embed_gather_tp      : vocab-sharded gather, zero rows outside [vocab_begin, vocab_end)
//   k_nc_pack_qkv / k_nc_split_qkv : dense q | k | v <-> packed [T, q_dim + k_dim + v_dim] rows (bit-exact copies)
//   k_nc_gdp_conv{,_parallel,_state_update} : depthwise causal conv1d (K = 4) + SiLU over packed q|k|v, per-slot history
//   k_nc_gdp_householder<HR>  : rank-HR Householder delta-product recurrence, FP32 S[64, 128] per (seq, head) in registers
//   k_nc_gdp_gated_rmsnorm    : x * silu(gate) -> per-head RMSNorm * weight            (wave / (token, head))
//
// IEEE-strict TU (no `_wmma` / `wmma_` / `attn_prefill` in the name => -fno-fast-math -ffp-contract=off). Every
// reduction has a fixed order that depends only on the feature dims (rows_exact). Barriers are LDS-only
// (`nc_lds_barrier`: workgroup/local fences + s_barrier, no global_inv). Register arrays are indexed by fully unrolled
// compile-time indices only (PRIV = 0).
//
// GDP Householder mapping (one 256-thread block per (seq, head)): thread `tid` owns state row v = tid >> 2 (dv = 64)
// and the contiguous k segment [32 * (tid & 3), +32) (dk = 128), i.e. 32 FP32 registers. A quad of 4 lanes holds one
// complete row, so every dk reduction (L2 norms of q / k_r, vp = S @ k_r, out = S @ q) is a 32-term per-thread fmaf
// chain followed by a 2-step __shfl_xor butterfly inside the quad (bit-identical in all 4 lanes since IEEE add is
// commutative). Each thread reads its 32 q / k_r elements straight from global memory (the 64 quads of a block hit the
// same 4 x 64 B, served by the L0), so the kernel needs zero LDS and zero barriers.

#include "nemochonk_wide_gdp.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <string_view>

namespace magneto::nemochonk {
namespace {

using kernels::bf2f;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::bf_pack2;
using kernels::f2bf_rne;
using kernels::wave32_sum;

constexpr uint32_t kMaxStreams     = 8u;    // wide-residual streams staged in LDS (NemoChonk uses 3)
constexpr uint32_t kGdpDk          = 128u;
constexpr uint32_t kGdpDv          = 64u;
constexpr uint32_t kGdpMaxHr       = 3u;
constexpr uint32_t kGdpConvK       = 4u;
constexpr uint32_t kConvChunk      = 32u;   // chunk-parallel conv prefill (>= K - 1, <= wave width)
constexpr uint32_t kMaxGridX       = 0x7FFFFFFFu;
constexpr uint32_t kMaxGridY       = 65535u;
constexpr float    kInvSqrtDk      = 0.0883883476483184405f;  // 1 / sqrt(128), correctly rounded FP32

// LDS-only workgroup barrier (`s_wait_dscnt 0; s_barrier`, no global_inv): only LDS is exchanged across waves.
__device__ __forceinline__ void nc_lds_barrier() {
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
__device__ __forceinline__ float softplus_f32(float v) { return (v < 20.0f) ? log1pf(expf(v)) : v; }

// Deterministic 256-thread block sum: wave32 butterfly, then the 8 wave partials summed in ascending order by every
// thread. Ends with a barrier so `red` can be reused immediately.
__device__ __forceinline__ float block256_sum(float v, float* red) {
    v = wave32_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    if (lane == 0u) red[wid] = v;
    nc_lds_barrier();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) s += red[i];
    nc_lds_barrier();
    return s;
}

__device__ __forceinline__ float block256_max(float v, float* red) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) v = fmaxf(v, __shfl_xor(v, static_cast<int>(m), 32));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    if (lane == 0u) red[wid] = v;
    nc_lds_barrier();
    float mx = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) mx = fmaxf(mx, red[i]);
    nc_lds_barrier();
    return mx;
}

__device__ __forceinline__ uint32_t wide_pack_fp8x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return static_cast<uint32_t>(pk);
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0u;
#endif
}

// Quad (4-lane) butterfly sum: identical bits in all 4 lanes.
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Wide residual
// ---------------------------------------------------------------------------------------------------------------------
template <bool kVec8>
__global__ __launch_bounds__(256) void k_nc_wide_init(const uint16_t* __restrict__ embed, uint16_t* __restrict__ streams,
                                                      uint32_t T, uint32_t S, uint32_t D) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint16_t* src = embed + uint64_t(t) * D;
    uint16_t*       dst = streams + uint64_t(t) * S * D;
    if constexpr (kVec8) {
        const uint32_t n8 = D >> 3;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            const uint4 v = reinterpret_cast<const uint4*>(src)[i];
            for (uint32_t s = 0u; s < S; ++s) reinterpret_cast<uint4*>(dst + uint64_t(s) * D)[i] = v;
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += 256u) {
            const uint16_t v = src[d];
            for (uint32_t s = 0u; s < S; ++s) dst[uint64_t(s) * D + d] = v;
        }
    }
}

// mix = sum_s w[s] * stream_s[d], s ascending, single fmaf chain (same expression in both passes).
__device__ __forceinline__ float wide_mix(const uint16_t* row, const float* s_w, uint32_t S, uint32_t D, uint32_t d) {
    float acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) acc = fmaf(s_w[s], bf2f(row[uint64_t(s) * D + d]), acc);
    return acc;
}

__global__ __launch_bounds__(256) void k_nc_wide_read_rmsnorm(const uint16_t* __restrict__ streams,
                                                              const float* __restrict__ read_logit,
                                                              const uint16_t* __restrict__ norm_w,
                                                              uint16_t* __restrict__ out, uint32_t T, uint32_t S,
                                                              uint32_t D, float eps) {
    __shared__ float s_w[kMaxStreams];
    __shared__ float red[8];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    if (tid < S) s_w[tid] = sigmoid_f32(read_logit[tid]);
    nc_lds_barrier();

    const uint16_t* row = streams + uint64_t(t) * S * D;
    float           ss  = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float m = wide_mix(row, s_w, S, D, d);
        ss            = fmaf(m, m, ss);
    }
    ss            = block256_sum(ss, red);
    const float r = 1.0f / sqrtf(ss / float(D) + eps);

    uint16_t* orow = out + uint64_t(t) * D;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float m = wide_mix(row, s_w, S, D, d);
        orow[d]       = f2bf_rne((m * r) * bf2f(norm_w[d]));
    }
}

// new = x * r + u * w (two products, one add; contraction is off in this TU).
__device__ __forceinline__ float wide_write1(float x, float u, float r, float w) {
    const float a = x * r;
    const float b = u * w;
    return a + b;
}

__device__ __forceinline__ float2 wide_upd2(uint32_t uw, uint32_t ew, bool has_extra) {
    float lo = bf_lo(uw);
    float hi = bf_hi(uw);
    if (has_extra) {
        lo = lo + bf_lo(ew);
        hi = hi + bf_hi(ew);
    }
    return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t wide_write2(uint32_t sw, float2 u, float r, float w) {
    return bf_pack2(wide_write1(bf_lo(sw), u.x, r, w), wide_write1(bf_hi(sw), u.y, r, w));
}

template <bool kVec8>
__global__ __launch_bounds__(256) void k_nc_wide_write(uint16_t* __restrict__ streams, const uint16_t* __restrict__ upd,
                                                       const uint16_t* __restrict__ extra,
                                                       const float* __restrict__ write_logit,
                                                       const float* __restrict__ retention_logit, float max_forget,
                                                       uint32_t T, uint32_t S, uint32_t D) {
    __shared__ float s_r[kMaxStreams];
    __shared__ float s_w[kMaxStreams];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    if (tid < S) {
        s_r[tid] = 1.0f - max_forget * sigmoid_f32(-retention_logit[tid]);
        s_w[tid] = 2.0f * sigmoid_f32(write_logit[tid]);
    }
    nc_lds_barrier();

    const bool      has_extra = extra != nullptr;  // block-uniform
    const uint64_t  ub        = uint64_t(t) * D;
    uint16_t* const row       = streams + uint64_t(t) * S * D;
    if constexpr (kVec8) {
        const uint32_t n8 = D >> 3;
        const uint4*   u4 = reinterpret_cast<const uint4*>(upd + ub);
        const uint4*   e4 = has_extra ? reinterpret_cast<const uint4*>(extra + ub) : nullptr;
        for (uint32_t i = tid; i < n8; i += 256u) {
            const uint4  uv = u4[i];
            const uint4  ev = has_extra ? e4[i] : make_uint4(0u, 0u, 0u, 0u);
            const float2 u0 = wide_upd2(uv.x, ev.x, has_extra);
            const float2 u1 = wide_upd2(uv.y, ev.y, has_extra);
            const float2 u2 = wide_upd2(uv.z, ev.z, has_extra);
            const float2 u3 = wide_upd2(uv.w, ev.w, has_extra);
            for (uint32_t s = 0u; s < S; ++s) {
                uint4* const sp = reinterpret_cast<uint4*>(row + uint64_t(s) * D) + i;
                const uint4  sv = *sp;
                const float  r  = s_r[s];
                const float  w  = s_w[s];
                *sp = make_uint4(wide_write2(sv.x, u0, r, w), wide_write2(sv.y, u1, r, w),
                                 wide_write2(sv.z, u2, r, w), wide_write2(sv.w, u3, r, w));
            }
        }
    } else {
        for (uint32_t d = tid; d < D; d += 256u) {
            float u = bf2f(upd[ub + d]);
            if (has_extra) u = u + bf2f(extra[ub + d]);
            for (uint32_t s = 0u; s < S; ++s) {
                uint16_t* const sp = row + uint64_t(s) * D + d;
                *sp                = f2bf_rne(wide_write1(bf2f(*sp), u, s_r[s], s_w[s]));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 1b. Fused wide-residual write + 0..2 read_rmsnorms (vectorized: D % 8 == 0, D <= kWideFusedMaxD, 16 B aligned).
// Thread tid owns the 8-element chunks i = tid + 256 j (j = 0, 1). Per chunk: every stream is loaded once (uint4),
// optionally rewritten in place (wide_write1 + bf_pack2, exactly k_nc_wide_write<true>), and the BF16 values (as
// stored) feed each read's mix fmaf chain (s ascending, == wide_mix). Sum of squares: per-thread fmaf chain over
// (j asc, element asc), then block256_sum. This mapping is THE vectorized read_rmsnorm: launch_wide_residual_read_rmsnorm
// uses this kernel too, so fused and standalone reads are bit-identical.
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kWideFusedChunks = 2u;
constexpr uint32_t kWideFusedMaxD   = 256u * 8u * kWideFusedChunks;  // 4096

__device__ __forceinline__ void unpack8(const uint4& u, float (&x)[8]) {
    x[0] = bf_lo(u.x), x[1] = bf_hi(u.x), x[2] = bf_lo(u.y), x[3] = bf_hi(u.y);
    x[4] = bf_lo(u.z), x[5] = bf_hi(u.z), x[6] = bf_lo(u.w), x[7] = bf_hi(u.w);
}

template <bool kWrite, uint32_t kNR, bool kFp8Out0 = false>
__global__ __launch_bounds__(256) void k_nc_wide_fused(uint16_t* __restrict__ streams, const uint16_t* __restrict__ upd,
                                                       const uint16_t* __restrict__ extra,
                                                       const float* __restrict__ write_logit,
                                                       const float* __restrict__ retention_logit, float max_forget,
                                                       const float* __restrict__ rd0, const uint16_t* __restrict__ nw0,
                                                       uint16_t* __restrict__ out0, const float* __restrict__ rd1,
                                                       const uint16_t* __restrict__ nw1, uint16_t* __restrict__ out1,
                                                       uint8_t* __restrict__ fp8_q0, float* __restrict__ fp8_s0,
                                                       uint32_t T, uint32_t S, uint32_t D, float eps, uint32_t chain1) {
    __shared__ float s_r[kMaxStreams];
    __shared__ float s_w[kMaxStreams];
    __shared__ float s_a[2][kMaxStreams];
    __shared__ float red[8];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    if (tid < S) {
        if constexpr (kWrite) {
            s_r[tid] = 1.0f - max_forget * sigmoid_f32(-retention_logit[tid]);
            s_w[tid] = 2.0f * sigmoid_f32(write_logit[tid]);
        }
        if constexpr (kNR >= 1u) s_a[0][tid] = sigmoid_f32(rd0[tid]);
        if constexpr (kNR >= 2u) s_a[1][tid] = chain1 != 0u ? 0.0f : sigmoid_f32(rd1[tid]);
    }
    nc_lds_barrier();

    const uint32_t  n8        = D >> 3;
    uint16_t* const row       = streams + uint64_t(t) * S * D;
    const uint64_t  ub        = uint64_t(t) * D;
    const bool      has_extra = kWrite && extra != nullptr;  // block-uniform
    constexpr uint32_t kR     = kNR > 0u ? kNR : 1u;
    float           mix[kR][kWideFusedChunks][8];
#pragma unroll
    for (uint32_t r = 0u; r < kR; ++r) {
#pragma unroll
        for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) mix[r][j][e] = 0.0f;
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
        const uint32_t i = tid + 256u * j;
        if (i >= n8) continue;
        float2 u0 = make_float2(0.0f, 0.0f), u1 = u0, u2 = u0, u3 = u0;
        if constexpr (kWrite) {
            const uint4 uv = reinterpret_cast<const uint4*>(upd + ub)[i];
            const uint4 ev = has_extra ? reinterpret_cast<const uint4*>(extra + ub)[i] : make_uint4(0u, 0u, 0u, 0u);
            u0 = wide_upd2(uv.x, ev.x, has_extra);
            u1 = wide_upd2(uv.y, ev.y, has_extra);
            u2 = wide_upd2(uv.z, ev.z, has_extra);
            u3 = wide_upd2(uv.w, ev.w, has_extra);
        }
        for (uint32_t s = 0u; s < S; ++s) {
            uint4* const sp = reinterpret_cast<uint4*>(row + uint64_t(s) * D) + i;
            uint4        sv = *sp;
            if constexpr (kWrite) {
                const float r = s_r[s];
                const float w = s_w[s];
                sv = make_uint4(wide_write2(sv.x, u0, r, w), wide_write2(sv.y, u1, r, w), wide_write2(sv.z, u2, r, w),
                                wide_write2(sv.w, u3, r, w));
                *sp = sv;
            }
            if constexpr (kNR > 0u) {
                float x[8];
                unpack8(sv, x);
#pragma unroll
                for (uint32_t r = 0u; r < kNR; ++r) {
                    const float a = s_a[r][s];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) mix[r][j][e] = fmaf(a, x[e], mix[r][j][e]);
                }
            }
        }
    }
    if constexpr (kNR > 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < kNR; ++r) {
            float ss = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
                if (tid + 256u * j < n8) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) ss = fmaf(mix[r][j][e], mix[r][j][e], ss);
                }
            }
            ss                     = block256_sum(ss, red);
            const float      rn    = 1.0f / sqrtf(ss / float(D) + eps);
            const uint16_t*        nw    = r == 0u ? nw0 : nw1;
            uint16_t*              o     = (r == 0u ? out0 : out1) + ub;
            [[maybe_unused]] float amax  = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
                const uint32_t i = tid + 256u * j;
                if (i >= n8) continue;
                float w[8];
                unpack8(reinterpret_cast<const uint4*>(nw)[i], w);
                float y[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) y[e] = (mix[r][j][e] * rn) * w[e];
                const uint4 ov =
                    make_uint4(bf_pack2(y[0], y[1]), bf_pack2(y[2], y[3]), bf_pack2(y[4], y[5]), bf_pack2(y[6], y[7]));
                reinterpret_cast<uint4*>(o)[i] = ov;
                if constexpr (kFp8Out0) {
                    if (r == 0u) {
                        // Exact BF16 values as stored -> 0-bit identical amax & E4M3 bytes vs k_nc_fp8_quant_rows.
                        unpack8(ov, mix[0][j]);
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) amax = fmaxf(amax, fabsf(mix[0][j][e]));
                    }
                }
                if constexpr (kNR >= 2u) {
                    // Chained second read: its input is this read's BF16 output (as stored).
                    if (r == 0u && chain1 != 0u) unpack8(ov, mix[1][j]);
                }
            }
            if constexpr (kFp8Out0) {
                if (r == 0u) {
                    amax            = block256_max(amax, red);
                    const bool  ok  = amax > 0.0f && amax <= 3.4028234663852886e38f;
                    const float inv = ok ? 448.0f / amax : 0.0f;
                    if (tid == 0u) fp8_s0[t] = ok ? amax / 448.0f : 0.0f;
                    uint2* const qr = reinterpret_cast<uint2*>(fp8_q0 + ub);
#pragma unroll
                    for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
                        const uint32_t i = tid + 256u * j;
                        if (i >= n8) continue;
                        uint2 q8;
                        q8.x  = wide_pack_fp8x4(mix[0][j][0] * inv, mix[0][j][1] * inv, mix[0][j][2] * inv,
                                                mix[0][j][3] * inv);
                        q8.y  = wide_pack_fp8x4(mix[0][j][4] * inv, mix[0][j][5] * inv, mix[0][j][6] * inv,
                                                mix[0][j][7] * inv);
                        qr[i] = q8;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Trunk norms. kBlock: one 256-thread block per row (LDS block sum); else one wave per row, 8 rows per block (no
// barrier). Every element is read and written by the same thread, so x / y may alias.
// ---------------------------------------------------------------------------------------------------------------------
template <bool kBlock>
__device__ __forceinline__ float row_sum(float v, float* red) {
    if constexpr (kBlock) {
        return block256_sum(v, red);
    } else {
        return wave32_sum(v);
    }
}

template <bool kBlock>
__global__ __launch_bounds__(256) void k_nc_rmsnorm(const uint16_t* x, const uint16_t* __restrict__ w, uint16_t* y,
                                                    uint32_t T, uint32_t D, float eps) {
    __shared__ float red[8];
    const uint32_t row = kBlock ? blockIdx.x : (blockIdx.x * 8u + (threadIdx.x >> 5));
    if (row >= T) return;  // block-uniform (kBlock) / wave-uniform (no barriers)
    const uint32_t i0   = kBlock ? threadIdx.x : (threadIdx.x & 31u);
    const uint32_t step = kBlock ? 256u : 32u;
    const uint64_t base = uint64_t(row) * D;

    float ss = 0.0f;
    for (uint32_t d = i0; d < D; d += step) {
        const float v = bf2f(x[base + d]);
        ss            = fmaf(v, v, ss);
    }
    ss            = row_sum<kBlock>(ss, red);
    const float r = 1.0f / sqrtf(ss / float(D) + eps);
    for (uint32_t d = i0; d < D; d += step) {
        const float v = bf2f(x[base + d]);
        y[base + d]   = f2bf_rne((v * r) * bf2f(w[d]));
    }
}

template <bool kBlock>
__global__ __launch_bounds__(256) void k_nc_layernorm(const uint16_t* x, const uint16_t* __restrict__ w,
                                                      const uint16_t* __restrict__ b, uint16_t* y, uint32_t T,
                                                      uint32_t D, float eps) {
    __shared__ float red[8];
    const uint32_t row = kBlock ? blockIdx.x : (blockIdx.x * 8u + (threadIdx.x >> 5));
    if (row >= T) return;  // block-uniform (kBlock) / wave-uniform (no barriers)
    const uint32_t i0   = kBlock ? threadIdx.x : (threadIdx.x & 31u);
    const uint32_t step = kBlock ? 256u : 32u;
    const uint64_t base = uint64_t(row) * D;

    float sx = 0.0f;
    for (uint32_t d = i0; d < D; d += step) sx += bf2f(x[base + d]);
    sx               = row_sum<kBlock>(sx, red);
    const float mean = sx / float(D);

    float ss = 0.0f;
    for (uint32_t d = i0; d < D; d += step) {
        const float c = bf2f(x[base + d]) - mean;
        ss            = fmaf(c, c, ss);
    }
    ss               = row_sum<kBlock>(ss, red);
    const float rstd = 1.0f / sqrtf(ss / float(D) + eps);

    for (uint32_t d = i0; d < D; d += step) {
        const float n = (bf2f(x[base + d]) - mean) * rstd;
        const float o = n * bf2f(w[d]);
        y[base + d]   = f2bf_rne(o + bf2f(b[d]));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. TP vocab-sharded embedding gather (block / token)
// ---------------------------------------------------------------------------------------------------------------------
template <bool kVec8>
__global__ __launch_bounds__(256) void k_nc_embed_gather_tp(const int32_t* __restrict__ tok_ids,
                                                            const uint16_t* __restrict__ embed,
                                                            uint16_t* __restrict__ out, uint32_t T, uint32_t D,
                                                            uint32_t vocab_begin, uint32_t vocab_end) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const int64_t   tok   = tok_ids[t];
    const bool      local = tok >= int64_t(vocab_begin) && tok < int64_t(vocab_end);
    const uint16_t* src   = embed + (local ? uint64_t(tok - int64_t(vocab_begin)) * D : 0u);
    uint16_t*       dst   = out + uint64_t(t) * D;
    if constexpr (kVec8) {
        const uint32_t n8 = D >> 3;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            reinterpret_cast<uint4*>(dst)[i] = local ? reinterpret_cast<const uint4*>(src)[i] : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += 256u) dst[d] = local ? src[d] : uint16_t(0u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3b. GDP q | k | v pack / split (block / token, bit-exact copies, no LDS, no barriers). kVec8: every dim % 8 == 0 and
// every pointer 16 B aligned, so all segment boundaries of the packed row fall on uint4 boundaries.
// ---------------------------------------------------------------------------------------------------------------------
template <bool kVec8>
__device__ __forceinline__ void nc_copy_row(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    if constexpr (kVec8) {
        const uint32_t n8 = n >> 3;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += 256u) dst[i] = src[i];
    }
}

template <bool kVec8>
__global__ __launch_bounds__(256) void k_nc_pack_qkv(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                     const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
                                                     uint32_t T, uint32_t qd, uint32_t kd, uint32_t vd) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t C   = uint64_t(qd) + kd + vd;
    uint16_t*      row = out + uint64_t(t) * C;
    nc_copy_row<kVec8>(q + uint64_t(t) * qd, row, qd);
    nc_copy_row<kVec8>(k + uint64_t(t) * kd, row + qd, kd);
    nc_copy_row<kVec8>(v + uint64_t(t) * vd, row + qd + kd, vd);
}

template <bool kVec8>
__global__ __launch_bounds__(256) void k_nc_split_qkv(const uint16_t* __restrict__ in, uint16_t* __restrict__ q,
                                                      uint16_t* __restrict__ k, uint16_t* __restrict__ v, uint32_t T,
                                                      uint32_t qd, uint32_t kd, uint32_t vd) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t  C   = uint64_t(qd) + kd + vd;
    const uint16_t* row = in + uint64_t(t) * C;
    nc_copy_row<kVec8>(row, q + uint64_t(t) * qd, qd);
    nc_copy_row<kVec8>(row + qd, k + uint64_t(t) * kd, kd);
    nc_copy_row<kVec8>(row + qd + kd, v + uint64_t(t) * vd, vd);
}

template <bool kVec8>
__global__ __launch_bounds__(256) void k_nc_split_cols4(const uint16_t* __restrict__ in, uint16_t* __restrict__ o0,
                                                        uint16_t* __restrict__ o1, uint16_t* __restrict__ o2,
                                                        uint16_t* __restrict__ o3, uint32_t T, uint32_t d0,
                                                        uint32_t d1, uint32_t d2, uint32_t d3) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t  C   = uint64_t(d0) + d1 + d2 + d3;
    const uint16_t* row = in + uint64_t(t) * C;
    nc_copy_row<kVec8>(row, o0 + uint64_t(t) * d0, d0);
    nc_copy_row<kVec8>(row + d0, o1 + uint64_t(t) * d1, d1);
    nc_copy_row<kVec8>(row + d0 + d1, o2 + uint64_t(t) * d2, d2);
    if (d3 != 0u) nc_copy_row<kVec8>(row + d0 + d1 + d2, o3 + uint64_t(t) * d3, d3);
}

// ---------------------------------------------------------------------------------------------------------------------
// 4a. GDP depthwise causal conv1d (K = 4) + SiLU over packed q|k|v channels.
// Records: BF16 [3, C] = the last three raw inputs, oldest first. Weight row [4]: w[0] * x[t-3] ... w[3] * x[t].
// ---------------------------------------------------------------------------------------------------------------------
struct ConvW {
    float w0, w1, w2, w3;
};

__device__ __forceinline__ ConvW conv_weights(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                              const uint16_t* __restrict__ wv, uint32_t c, uint32_t qd, uint32_t kd) {
    const uint16_t* p = (c < qd) ? (wq + uint64_t(c) * kGdpConvK)
                                 : ((c < qd + kd) ? (wk + uint64_t(c - qd) * kGdpConvK)
                                                  : (wv + uint64_t(c - qd - kd) * kGdpConvK));
    ConvW w;
    w.w0 = bf2f(p[0]);
    w.w1 = bf2f(p[1]);
    w.w2 = bf2f(p[2]);
    w.w3 = bf2f(p[3]);
    return w;
}

__device__ __forceinline__ uint16_t conv_step(const ConvW& w, uint16_t h0, uint16_t h1, uint16_t h2, uint16_t xr) {
    float a = w.w0 * bf2f(h0);
    a       = fmaf(w.w1, bf2f(h1), a);
    a       = fmaf(w.w2, bf2f(h2), a);
    a       = fmaf(w.w3, bf2f(xr), a);
    return f2bf_rne(silu_f32(a));
}

// Conv output destination: packed [T, C] rows (`split == 0`, base = q) or dense q [T, qd] | k [T, kd] | v [T, vd].
struct ConvOut {
    uint16_t* q;
    uint16_t* k;
    uint16_t* v;
    uint32_t  qd, kd, vd;
    uint32_t  split;
};

__device__ __forceinline__ uint16_t* conv_dst(const ConvOut& o, uint64_t t, uint32_t c, uint32_t C) {
    if (o.split == 0u) return o.q + t * C + c;
    if (c < o.qd) return o.q + t * o.qd + c;
    if (c < o.qd + o.kd) return o.k + t * o.kd + (c - o.qd);
    return o.v + t * o.vd + (c - o.qd - o.kd);
}

// Serial (decode / verify / short prefill): grid (ceil(C / 256) [+ pad], num_seqs), thread -> (channel c, sequence).
__global__ __launch_bounds__(256) void k_nc_gdp_conv(const uint16_t* __restrict__ in, const uint16_t* __restrict__ wq,
                                                     const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                                                     const ConvOut out, uint16_t* state, uint64_t rec_elems,
                                                     const int32_t* __restrict__ cu_seqlens,
                                                     const int32_t* __restrict__ seq_in,
                                                     const int32_t* __restrict__ tok_out, uint32_t qd, uint32_t kd,
                                                     uint32_t C, uint32_t in_stride) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C) return;
    const int32_t t0  = cu_seqlens[s];
    const int32_t t1  = cu_seqlens[s + 1u];
    const int32_t rin = seq_in[s];

    uint16_t h0 = 0u, h1 = 0u, h2 = 0u;  // oldest .. newest
    if (rin >= 0 && t0 < t1) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems;
        h0                 = sp[c];
        h1                 = sp[C + c];
        h2                 = sp[2u * C + c];
    }
    const ConvW w = conv_weights(wq, wk, wv, c, qd, kd);
    for (int32_t t = t0; t < t1; ++t) {
        const uint16_t xr                 = in[uint64_t(t) * in_stride + c];
        *conv_dst(out, uint64_t(t), c, C) = conv_step(w, h0, h1, h2, xr);
        h0                                = h1;
        h1                                = h2;
        h2                                = xr;
        const int32_t ro                  = tok_out[t];
        if (ro >= 0) {
            uint16_t* op   = state + uint64_t(ro) * rec_elems;
            op[c]          = h0;
            op[C + c]      = h1;
            op[2u * C + c] = h2;
        }
    }
}

// Flattened chunk index g -> (sequence, sequence start, chunk [c0, c1)); false for padding chunks.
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
            const int32_t ce = c0 + static_cast<int32_t>(kConvChunk);
            s_out            = static_cast<int32_t>(s);
            t0_out           = t0;
            c0_out           = c0;
            c1_out           = ce < t1 ? ce : t1;
            return true;
        }
        acc += cs;
    }
    return false;
}

// History of chunk [c0, ...): the sequence's input record (or zeros) at the sequence start, else the 3 raw rows
// before the chunk (c0 - t0 >= kConvChunk >= 3).
__device__ __forceinline__ void conv_chunk_hist(const uint16_t* __restrict__ in, const uint16_t* state,
                                                uint64_t rec_elems, int32_t rin, int32_t t0, int32_t c0, uint32_t C,
                                                uint32_t in_stride, uint32_t c, uint16_t& h0, uint16_t& h1,
                                                uint16_t& h2) {
    h0 = 0u;
    h1 = 0u;
    h2 = 0u;
    if (c0 == t0) {
        if (rin >= 0) {
            const uint16_t* sp = state + uint64_t(rin) * rec_elems;
            h0                 = sp[c];
            h1                 = sp[C + c];
            h2                 = sp[2u * C + c];
        }
    } else {
        h0 = in[uint64_t(c0 - 3) * in_stride + c];
        h1 = in[uint64_t(c0 - 2) * in_stride + c];
        h2 = in[uint64_t(c0 - 1) * in_stride + c];
    }
}

// Pass 1 (T >= 64): read-only on state, chunk-parallel over time; bit-identical outputs to k_nc_gdp_conv.
__global__ __launch_bounds__(256) void k_nc_gdp_conv_parallel(const uint16_t* __restrict__ in,
                                                              const uint16_t* __restrict__ wq,
                                                              const uint16_t* __restrict__ wk,
                                                              const uint16_t* __restrict__ wv, const ConvOut out,
                                                              const uint16_t* __restrict__ state, uint64_t rec_elems,
                                                              const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                              const int32_t* __restrict__ seq_in, uint32_t qd,
                                                              uint32_t kd, uint32_t C, uint32_t in_stride) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    int32_t s = 0, t0 = 0, c0 = 0, c1 = 0;
    if (!locate_conv_chunk(cu_seqlens, num_seqs, blockIdx.y, s, t0, c0, c1)) return;
    uint16_t h0, h1, h2;
    conv_chunk_hist(in, state, rec_elems, seq_in[s], t0, c0, C, in_stride, c, h0, h1, h2);
    const ConvW w = conv_weights(wq, wk, wv, c, qd, kd);
    for (int32_t t = c0; t < c1; ++t) {
        const uint16_t xr                 = in[uint64_t(t) * in_stride + c];
        *conv_dst(out, uint64_t(t), c, C) = conv_step(w, h0, h1, h2, xr);
        h0                                = h1;
        h1                                = h2;
        h2                                = xr;
    }
}

// Pass 2 (T >= 64): persist the trailing 3 raw inputs for every tok_out[t] >= 0. grid (ceil(C / 256) [+ pad],
// num_seqs): thread -> (channel c, sequence), exactly like k_nc_gdp_conv, so the input record is read by the owning
// thread before any record write of the sequence (in-place safe for ANY tok_out pattern) and writes land in token
// order. The wave scans tok_out 32 tokens at a time (ballot) and only touches tokens that write a record; the window
// after token t is (x[t-2], x[t-1], x[t]) with rows before t0 taken from the input record. Lanes with c >= C stay in
// the loop (they contribute their ballot bit) but skip all memory traffic.
__global__ __launch_bounds__(256) void k_nc_gdp_conv_state_update(const uint16_t* __restrict__ in, uint16_t* state,
                                                                  uint64_t rec_elems,
                                                                  const int32_t* __restrict__ cu_seqlens,
                                                                  const int32_t* __restrict__ seq_in,
                                                                  const int32_t* __restrict__ tok_out, uint32_t C,
                                                                  uint32_t in_stride) {
    const uint32_t c      = blockIdx.x * 256u + threadIdx.x;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t s      = blockIdx.y;
    const int32_t  t0     = cu_seqlens[s];
    const int32_t  t1     = cu_seqlens[s + 1u];
    const bool     active = c < C;
    if (t0 >= t1) return;  // block-uniform
    const int32_t rin = seq_in[s];
    uint16_t      r1 = 0u, r2 = 0u;  // record rows 1, 2 = raw inputs at t0 - 2, t0 - 1 (row 0 is never needed)
    if (active && rin >= 0) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems;
        r1                 = sp[C + c];
        r2                 = sp[2u * C + c];
    }
    for (int32_t tb = t0; tb < t1; tb += 32) {
        const int32_t tl   = tb + static_cast<int32_t>(lane);
        const bool    wr   = (tl < t1) && (tok_out[tl] >= 0);
        uint64_t      mask = static_cast<uint64_t>(__ballot(wr ? 1 : 0)) & 0xFFFFFFFFull;  // wave-uniform
        while (mask != 0ull) {
            const int32_t t  = tb + static_cast<int32_t>(__builtin_ctzll(mask));
            mask &= mask - 1ull;
            if (!active) continue;
            const int32_t  ro = tok_out[t];
            const uint16_t h2 = in[uint64_t(t) * in_stride + c];
            const uint16_t h1 = (t - 1 >= t0) ? in[uint64_t(t - 1) * in_stride + c] : r2;
            const uint16_t h0 = (t - 2 >= t0) ? in[uint64_t(t - 2) * in_stride + c] : ((t - 2 == t0 - 1) ? r2 : r1);
            uint16_t*      op = state + uint64_t(ro) * rec_elems;
            op[c]             = h0;
            op[C + c]         = h1;
            op[2u * C + c]    = h2;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4b. Rank-HR Householder Gated Delta Product step. grid (nh [+ pad], num_seqs), block 256 (see the header comment).
// ---------------------------------------------------------------------------------------------------------------------
// Loads 32 contiguous BF16 (64 B, 16 B aligned) as 16 packed words.
__device__ __forceinline__ void load_bf32(const uint16_t* __restrict__ p, uint32_t (&w)[16]) {
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint4 a = p4[i];
        w[4u * i + 0u] = a.x;
        w[4u * i + 1u] = a.y;
        w[4u * i + 2u] = a.z;
        w[4u * i + 3u] = a.w;
    }
}

// Element j (compile-time after unrolling) of a 16-word BF16 pack.
__device__ __forceinline__ float bf_elem(const uint32_t (&w)[16], uint32_t j) {
    return (j & 1u) ? bf_hi(w[j >> 1]) : bf_lo(w[j >> 1]);
}

// 1 / sqrtf(sum(x^2) + eps) over the quad's 128 elements (per-thread 32-term fmaf chain, then quad butterfly).
__device__ __forceinline__ float quad_l2_rnorm(const uint32_t (&w)[16], float eps) {
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float x = bf_elem(w, j);
        ss            = fmaf(x, x, ss);
    }
    ss = quad_sum(ss);
    return 1.0f / sqrtf(ss + eps);
}

// Row groups: the dv = 64 state rows never interact (every reduction is over dk inside one row's quad), so the 64 rows
// of a head are split over kRG blocks of 256 / kRG threads (kRG = 8: one wave of 8 rows). Each row's arithmetic is
// unchanged (bit-identical to the 1-block-per-head layout); 8x more blocks fill the 64 CUs and each SIMD runs one
// wave's dependent chain instead of four interleaved ones (the prefill recurrence is latency-bound).
constexpr uint32_t kGdpRowGroups = 8u;

template <uint32_t kHr, uint32_t kRG>
__global__ __launch_bounds__(256 / kRG) void k_nc_gdp_householder(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ decay, const uint16_t* __restrict__ beta, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* state, uint64_t rec_f32, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seq_in, const int32_t* __restrict__ tok_out, uint16_t* __restrict__ out, uint32_t nh,
    float eps, uint32_t dec_stride, uint32_t beta_stride) {
    static_assert(kHr >= 1u && kHr <= kGdpMaxHr, "num_householder must be in [1, 3]");
    static_assert(kGdpDv % kRG == 0u && (kGdpDv / kRG) * 4u >= 32u, "row groups must keep >= 1 full wave");
    const uint32_t h  = blockIdx.x / kRG;
    const uint32_t rg = blockIdx.x - h * kRG;
    if (h >= nh) return;  // block-uniform (stall-avoidance padding); no barriers in this kernel
    const uint32_t sq = blockIdx.y;
    const int32_t  t0 = cu_seqlens[sq];
    const int32_t  t1 = cu_seqlens[sq + 1u];
    if (t0 >= t1) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t vr   = rg * (kGdpDv / kRG) + (tid >> 2);  // state row (v index), 0..63
    const uint32_t kc   = (tid & 3u) * 32u;  // first k column of this thread's segment
    const uint64_t soff = (uint64_t(h) * kGdpDv + vr) * kGdpDk + kc;
    const int32_t  rin  = seq_in[sq];

    float s[32];
    if (rin >= 0) {
        const float4* sp = reinterpret_cast<const float4*>(state + uint64_t(rin) * rec_f32 + soff);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float4 a = sp[i];
            s[4u * i + 0u] = a.x;
            s[4u * i + 1u] = a.y;
            s[4u * i + 2u] = a.z;
            s[4u * i + 3u] = a.w;
        }
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) s[j] = 0.0f;
    }

    const float neg_a = -expf(a_log[h]);
    const float dtb   = dt_bias[h];

    for (int32_t t = t0; t < t1; ++t) {
        const uint64_t th = uint64_t(t) * nh + h;  // [T, nh] index
        const float    ld = neg_a * softplus_f32(bf2f(decay[uint64_t(t) * dec_stride + h]) + dtb);
        const float    eg = expf(ld);

#pragma unroll
        for (uint32_t r = 0u; r < kHr; ++r) {
            const uint64_t thr = th * kHr + r;  // [T, nh, hr] index
            uint32_t       kw[16];
            load_bf32(k + thr * kGdpDk + kc, kw);
            const float vt = bf2f(v[thr * kGdpDv + vr]);
            const float bt = sigmoid_f32(bf2f(beta[uint64_t(t) * beta_stride + uint64_t(h) * kHr + r]));
            const float rk = quad_l2_rnorm(kw, eps);

            if (r == 0u) {
#pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) s[j] *= eg;
            }
            float vp = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) vp = fmaf(s[j], bf_elem(kw, j) * rk, vp);
            vp                = quad_sum(vp);
            const float delta = bt * (vt - vp);
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) s[j] = fmaf(bf_elem(kw, j) * rk, delta, s[j]);
        }

        uint32_t qw[16];
        load_bf32(q + th * kGdpDk + kc, qw);
        const float rq = quad_l2_rnorm(qw, eps);
        float       o  = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) o = fmaf(s[j], (bf_elem(qw, j) * rq) * kInvSqrtDk, o);
        o = quad_sum(o);
        if ((tid & 3u) == 0u) out[th * kGdpDv + vr] = f2bf_rne(o);

        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            float4* dp = reinterpret_cast<float4*>(state + uint64_t(ro) * rec_f32 + soff);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                dp[i] = make_float4(s[4u * i + 0u], s[4u * i + 1u], s[4u * i + 2u], s[4u * i + 3u]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4c. Gated RMSNorm (norm_before_gate = False): one wave per (token, head) group, 8 groups per block, no barriers.
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_nc_gdp_gated_rmsnorm(const uint16_t* x, const uint16_t* __restrict__ gate,
                                                              const uint16_t* __restrict__ w, uint16_t* y,
                                                              uint64_t groups, uint32_t nh, uint32_t hd, float eps,
                                                              uint32_t w_per_channel, uint32_t gate_stride) {
    const uint64_t g = uint64_t(blockIdx.x) * 8u + (threadIdx.x >> 5);
    if (g >= groups) return;  // wave-uniform
    const uint32_t lane  = threadIdx.x & 31u;
    const uint64_t base  = g * hd;
    const uint64_t t     = g / nh;
    const uint64_t h     = g - t * nh;
    const uint64_t gbase = t * gate_stride + h * hd;
    const uint64_t wbase = w_per_channel ? h * hd : 0u;

    float ss = 0.0f;
    for (uint32_t c = lane; c < hd; c += 32u) {
        const float gv = bf2f(x[base + c]) * silu_f32(bf2f(gate[gbase + c]));
        ss             = fmaf(gv, gv, ss);
    }
    ss            = wave32_sum(ss);
    const float r = 1.0f / sqrtf(ss / float(hd) + eps);
    for (uint32_t c = lane; c < hd; c += 32u) {
        const float gv = bf2f(x[base + c]) * silu_f32(bf2f(gate[gbase + c]));
        y[base + c]    = f2bf_rne((gv * r) * bf2f(w[wbase + c]));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("nemochonk_wide_gdp: ") + what);
}

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }
bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
bool finite_f32(float x) { return x == x && x - x == 0.0f; }
// Vectorized fused wide-residual path: D % 8 == 0, D <= 4096, every pointer 16 B aligned (nullptr allowed).
bool wide_vec_ok(uint32_t D, std::initializer_list<const void*> ptrs) {
    if (D == 0u || (D & 7u) != 0u || D > kWideFusedMaxD) return false;
    for (const void* p : ptrs) {
        if (!aligned16(p)) return false;
    }
    return true;
}
// Do the accessed byte ranges [a, a + abytes) and [b, b + bbytes) intersect? (Views may be larger arena slices.)
bool overlap(const DeviceView& a, uint64_t abytes, const DeviceView& b, uint64_t bbytes) {
    const uint64_t a0 = reinterpret_cast<uintptr_t>(a.dev_ptr), b0 = reinterpret_cast<uintptr_t>(b.dev_ptr);
    return a0 < b0 + bbytes && b0 < a0 + abytes;
}
hipStream_t native(HipStream& stream) { return static_cast<hipStream_t>(stream.native_handle()); }

Status check_state(const SlotStateView& sv, uint64_t rec_bytes, uint64_t align) {
    if (sv.base.dev_ptr == nullptr) return bad("state base is null");
    if ((reinterpret_cast<uintptr_t>(sv.base.dev_ptr) & (align - 1u)) != 0u) return bad("state base unaligned");
    if (sv.stride_bytes < rec_bytes || (sv.stride_bytes % align) != 0u) return bad("state stride too small / unaligned");
    if (sv.base.size < rec_bytes) return bad("state view too small");
    return Status::Ok();
}

Status check_ragged(const DeviceView& cu, const DeviceView& seq_in, const DeviceView& tok_out, uint32_t num_tokens,
                    uint32_t num_seqs) {
    if (num_seqs == 0u || num_seqs > kMaxGridY) return bad("num_seqs must be in [1, 65535]");
    if (num_tokens > uint32_t(INT32_MAX)) return bad("num_tokens exceeds INT32_MAX");
    if (!fits(cu, uint64_t(num_seqs + 1u) * 4u)) return bad("cu_seqlens too small");
    if (!fits(seq_in, uint64_t(num_seqs) * 4u)) return bad("seq_state_in too small");
    if (!fits(tok_out, uint64_t(num_tokens) * 4u)) return bad("tok_state_out too small");
    return Status::Ok();
}

// Grid of one block per token row, padded away from the 2048-wave stall (padding blocks early-exit).
bool token_grid(uint32_t rows, uint32_t& gx) {
    gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    return gx >= rows && gx <= kMaxGridX;
}

} // namespace

// =====================================================================================================================
// 1. Wide residual
// =====================================================================================================================
Status launch_wide_residual_init(HipStream& stream, DeviceView embed_bf16, DeviceView streams_bf16, uint32_t num_tokens,
                                 uint32_t num_streams, uint32_t hidden_size) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_streams == 0u || hidden_size == 0u) return bad("wide_init: num_streams / hidden_size == 0");
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(embed_bf16, row)) return bad("wide_init: embed too small");
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_init: streams too small");
    if (overlap(embed_bf16, row, streams_bf16, row * num_streams)) return bad("wide_init: embed and streams overlap");
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("wide_init: num_tokens exceeds grid");
    const bool vec8 = (hidden_size & 7u) == 0u && aligned16(embed_bf16.dev_ptr) && aligned16(streams_bf16.dev_ptr);
    const auto* src = static_cast<const uint16_t*>(embed_bf16.dev_ptr);
    auto*       dst = static_cast<uint16_t*>(streams_bf16.dev_ptr);
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_wide_init<true>), dim3(gx), dim3(256), 0, native(stream), src, dst,
                           num_tokens, num_streams, hidden_size);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_wide_init<false>), dim3(gx), dim3(256), 0, native(stream), src, dst,
                           num_tokens, num_streams, hidden_size);
    }
    return hip_err(hipGetLastError(), "launch_wide_residual_init");
}

Status launch_wide_residual_read_rmsnorm(HipStream& stream, DeviceView streams_bf16, DeviceView read_logit_f32,
                                         DeviceView norm_w_bf16, DeviceView out_bf16, uint32_t num_tokens,
                                         uint32_t num_streams, uint32_t hidden_size, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_streams == 0u || num_streams > kMaxStreams) return bad("wide_read: num_streams must be in [1, 8]");
    if (hidden_size == 0u) return bad("wide_read: hidden_size == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("wide_read: eps must be finite and > 0");
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_read: streams too small");
    if (!fits(read_logit_f32, uint64_t(num_streams) * 4u)) return bad("wide_read: read_logit too small");
    if (!fits(norm_w_bf16, uint64_t(hidden_size) * 2u)) return bad("wide_read: norm_w too small");
    if (!fits(out_bf16, row)) return bad("wide_read: out too small");
    if (overlap(streams_bf16, row * num_streams, out_bf16, row)) return bad("wide_read: out overlaps streams");
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("wide_read: num_tokens exceeds grid");
    if (wide_vec_ok(hidden_size, {streams_bf16.dev_ptr, norm_w_bf16.dev_ptr, out_bf16.dev_ptr})) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_wide_fused<false, 1u, false>), dim3(gx), dim3(256), 0, native(stream),
                           static_cast<uint16_t*>(streams_bf16.dev_ptr), nullptr, nullptr, nullptr, nullptr, 0.0f,
                           static_cast<const float*>(read_logit_f32.dev_ptr),
                           static_cast<const uint16_t*>(norm_w_bf16.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr),
                           nullptr, nullptr, nullptr, nullptr, nullptr, num_tokens, num_streams, hidden_size, eps, 0u);
        return hip_err(hipGetLastError(), "launch_wide_residual_read_rmsnorm");
    }
    hipLaunchKernelGGL(k_nc_wide_read_rmsnorm, dim3(gx), dim3(256), 0, native(stream),
                       static_cast<const uint16_t*>(streams_bf16.dev_ptr),
                       static_cast<const float*>(read_logit_f32.dev_ptr),
                       static_cast<const uint16_t*>(norm_w_bf16.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr),
                       num_tokens, num_streams, hidden_size, eps);
    return hip_err(hipGetLastError(), "launch_wide_residual_read_rmsnorm");
}

Status launch_wide_residual_write(HipStream& stream, DeviceView streams_bf16, DeviceView update_bf16,
                                  DeviceView extra_update_bf16, DeviceView write_logit_f32,
                                  DeviceView retention_logit_f32, float max_forget, uint32_t num_tokens,
                                  uint32_t num_streams, uint32_t hidden_size) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_streams == 0u || num_streams > kMaxStreams) return bad("wide_write: num_streams must be in [1, 8]");
    if (hidden_size == 0u) return bad("wide_write: hidden_size == 0");
    if (!finite_f32(max_forget) || max_forget < 0.0f || max_forget > 1.0f) {
        return bad("wide_write: max_forget must be in [0, 1]");
    }
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_write: streams too small");
    if (!fits(update_bf16, row)) return bad("wide_write: update too small");
    const bool has_extra = extra_update_bf16.dev_ptr != nullptr;
    if (has_extra && !fits(extra_update_bf16, row)) return bad("wide_write: extra_update too small");
    if (!fits(write_logit_f32, uint64_t(num_streams) * 4u) || !fits(retention_logit_f32, uint64_t(num_streams) * 4u)) {
        return bad("wide_write: write / retention logits too small");
    }
    if (overlap(streams_bf16, row * num_streams, update_bf16, row) ||
        (has_extra && overlap(streams_bf16, row * num_streams, extra_update_bf16, row))) {
        return bad("wide_write: update / extra_update overlap streams");
    }
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("wide_write: num_tokens exceeds grid");
    const bool vec8 = (hidden_size & 7u) == 0u && aligned16(streams_bf16.dev_ptr) && aligned16(update_bf16.dev_ptr) &&
                      (!has_extra || aligned16(extra_update_bf16.dev_ptr));
    auto*       sp = static_cast<uint16_t*>(streams_bf16.dev_ptr);
    const auto* up = static_cast<const uint16_t*>(update_bf16.dev_ptr);
    const auto* ep = static_cast<const uint16_t*>(extra_update_bf16.dev_ptr);
    const auto* wl = static_cast<const float*>(write_logit_f32.dev_ptr);
    const auto* rl = static_cast<const float*>(retention_logit_f32.dev_ptr);
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_wide_write<true>), dim3(gx), dim3(256), 0, native(stream), sp, up, ep,
                           wl, rl, max_forget, num_tokens, num_streams, hidden_size);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_wide_write<false>), dim3(gx), dim3(256), 0, native(stream), sp, up, ep,
                           wl, rl, max_forget, num_tokens, num_streams, hidden_size);
    }
    return hip_err(hipGetLastError(), "launch_wide_residual_write");
}

Status launch_wide_residual_fused(HipStream& stream, DeviceView streams_bf16, const NcWideWrite* write,
                                  const NcWideRead* reads, uint32_t num_reads, uint32_t num_tokens, uint32_t num_streams,
                                  uint32_t hidden_size, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_reads > kNcWideMaxReads || (num_reads > 0u && reads == nullptr)) return bad("wide_fused: 0..2 reads");
    if (write == nullptr && num_reads == 0u) return Status::Ok();
    if (num_reads > 0u && reads[0].chain_prev) return bad("wide_fused: only the second read can be chained");
    const bool chain1    = num_reads == 2u && reads[1].chain_prev;
    const bool has_fp8_0 = num_reads > 0u && (reads[0].fp8_q.valid() || reads[0].fp8_scale.valid());
    if (num_reads > 1u && (reads[1].fp8_q.valid() || reads[1].fp8_scale.valid())) {
        return bad("wide_fused: only read 0 supports fused fp8_q / fp8_scale");
    }
    if (has_fp8_0) {
        if (!reads[0].fp8_q.valid() || !reads[0].fp8_scale.valid()) {
            return bad("wide_fused: fused FP8 output needs both fp8_q and fp8_scale");
        }
        if ((hidden_size & 15u) != 0u) return bad("wide_fused: fused FP8 output requires hidden_size % 16 == 0");
        if (!fits(reads[0].fp8_q, uint64_t(num_tokens) * hidden_size) ||
            !fits(reads[0].fp8_scale, uint64_t(num_tokens) * 4u)) {
            return bad("wide_fused: fp8_q / fp8_scale too small");
        }
        if (!aligned16(reads[0].fp8_q.dev_ptr) ||
            (reinterpret_cast<uintptr_t>(reads[0].fp8_scale.dev_ptr) & 3u) != 0u) {
            return bad("wide_fused: fp8_q (16 B) / fp8_scale (4 B) alignment required");
        }
    }
    // Fallback (non-vectorizable shapes): the standalone kernels in sequence (identical results).
    bool vec = wide_vec_ok(hidden_size, {streams_bf16.dev_ptr}) && num_streams <= kMaxStreams;
    if (write != nullptr) {
        vec = vec && wide_vec_ok(hidden_size, {write->update.dev_ptr}) &&
              (write->extra.dev_ptr == nullptr || wide_vec_ok(hidden_size, {write->extra.dev_ptr}));
    }
    for (uint32_t i = 0; i < num_reads; ++i) vec = vec && wide_vec_ok(hidden_size, {reads[i].norm_w.dev_ptr, reads[i].out.dev_ptr});
    if (!vec) {
        if (has_fp8_0) return bad("wide_fused: fused FP8 output requires vectorized shape (hidden_size <= 4096, 16 B aligned)");
        if (write != nullptr) {
            Status s = launch_wide_residual_write(stream, streams_bf16, write->update, write->extra, write->write_logit,
                                                  write->retention_logit, write->max_forget, num_tokens, num_streams,
                                                  hidden_size);
            if (!s.ok()) return s;
        }
        for (uint32_t i = 0; i < num_reads; ++i) {
            Status s = (i == 1u && chain1)
                           ? launch_rmsnorm_bf16(stream, reads[0].out, reads[1].norm_w, reads[1].out, num_tokens,
                                                 hidden_size, eps)
                           : launch_wide_residual_read_rmsnorm(stream, streams_bf16, reads[i].read_logit,
                                                               reads[i].norm_w, reads[i].out, num_tokens, num_streams,
                                                               hidden_size, eps);
            if (!s.ok()) return s;
        }
        return Status::Ok();
    }
    // Validation (same rules as the standalone launchers).
    if (num_streams == 0u) return bad("wide_fused: num_streams must be in [1, 8]");
    if (num_reads > 0u && (!(eps > 0.0f) || !finite_f32(eps))) return bad("wide_fused: eps must be finite and > 0");
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_fused: streams too small");
    if (write != nullptr) {
        if (!finite_f32(write->max_forget) || write->max_forget < 0.0f || write->max_forget > 1.0f) {
            return bad("wide_fused: max_forget must be in [0, 1]");
        }
        if (!fits(write->update, row)) return bad("wide_fused: update too small");
        if (write->extra.dev_ptr != nullptr && !fits(write->extra, row)) return bad("wide_fused: extra too small");
        if (!fits(write->write_logit, uint64_t(num_streams) * 4u) ||
            !fits(write->retention_logit, uint64_t(num_streams) * 4u)) {
            return bad("wide_fused: write / retention logits too small");
        }
        if (overlap(streams_bf16, row * num_streams, write->update, row) ||
            (write->extra.dev_ptr != nullptr && overlap(streams_bf16, row * num_streams, write->extra, row))) {
            return bad("wide_fused: update / extra overlap streams");
        }
    }
    for (uint32_t i = 0; i < num_reads; ++i) {
        if (!(i == 1u && chain1) && !fits(reads[i].read_logit, uint64_t(num_streams) * 4u)) {
            return bad("wide_fused: read_logit too small");
        }
        if (i == 1u && chain1 && overlap(reads[0].out, row, reads[1].out, row)) return bad("wide_fused: chained outputs overlap");
        if (!fits(reads[i].norm_w, uint64_t(hidden_size) * 2u)) return bad("wide_fused: norm_w too small");
        if (!fits(reads[i].out, row)) return bad("wide_fused: out too small");
        if (overlap(streams_bf16, row * num_streams, reads[i].out, row)) return bad("wide_fused: out overlaps streams");
        if (write != nullptr && (overlap(write->update, row, reads[i].out, row) ||
                                 (write->extra.dev_ptr != nullptr && overlap(write->extra, row, reads[i].out, row)))) {
            return bad("wide_fused: out overlaps update / extra");
        }
    }
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("wide_fused: num_tokens exceeds grid");
    auto*        sp  = static_cast<uint16_t*>(streams_bf16.dev_ptr);
    const auto*  up  = write ? static_cast<const uint16_t*>(write->update.dev_ptr) : nullptr;
    const auto*  ep  = write ? static_cast<const uint16_t*>(write->extra.dev_ptr) : nullptr;
    const auto*  wl  = write ? static_cast<const float*>(write->write_logit.dev_ptr) : nullptr;
    const auto*  rl  = write ? static_cast<const float*>(write->retention_logit.dev_ptr) : nullptr;
    const float  mf  = write ? write->max_forget : 0.0f;
    const auto*  r0  = num_reads > 0u ? static_cast<const float*>(reads[0].read_logit.dev_ptr) : nullptr;
    const auto*  n0  = num_reads > 0u ? static_cast<const uint16_t*>(reads[0].norm_w.dev_ptr) : nullptr;
    auto*        o0  = num_reads > 0u ? static_cast<uint16_t*>(reads[0].out.dev_ptr) : nullptr;
    const auto*  r1  = num_reads > 1u && !chain1 ? static_cast<const float*>(reads[1].read_logit.dev_ptr) : nullptr;
    const auto*  n1  = num_reads > 1u ? static_cast<const uint16_t*>(reads[1].norm_w.dev_ptr) : nullptr;
    auto*        o1  = num_reads > 1u ? static_cast<uint16_t*>(reads[1].out.dev_ptr) : nullptr;
    auto*        fq0 = has_fp8_0 ? static_cast<uint8_t*>(reads[0].fp8_q.dev_ptr) : nullptr;
    auto*        fs0 = has_fp8_0 ? static_cast<float*>(reads[0].fp8_scale.dev_ptr) : nullptr;
    const hipStream_t st = native(stream);
#define NC_WF(W, R, F8)                                                                                                  \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_wide_fused<W, R, F8>), dim3(gx), dim3(256), 0, st, sp, up, ep, wl, rl, mf,   \
                       r0, n0, o0, r1, n1, o1, fq0, fs0, num_tokens, num_streams, hidden_size, eps, chain1 ? 1u : 0u)
    if (write != nullptr) {
        if (num_reads == 0u) {
            NC_WF(true, 0u, false);
        } else if (num_reads == 1u) {
            if (has_fp8_0) {
                NC_WF(true, 1u, true);
            } else {
                NC_WF(true, 1u, false);
            }
        } else {
            if (has_fp8_0) {
                NC_WF(true, 2u, true);
            } else {
                NC_WF(true, 2u, false);
            }
        }
    } else if (num_reads == 1u) {
        if (has_fp8_0) {
            NC_WF(false, 1u, true);
        } else {
            NC_WF(false, 1u, false);
        }
    } else {
        if (has_fp8_0) {
            NC_WF(false, 2u, true);
        } else {
            NC_WF(false, 2u, false);
        }
    }
#undef NC_WF
    return hip_err(hipGetLastError(), "launch_wide_residual_fused");
}

namespace {
std::atomic<int> g_nc_w10_wide_fp8_override{-1};
} // namespace

bool nc_w10_wide_fp8_enabled() noexcept {
    const int ov = g_nc_w10_wide_fp8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NO_NC_W10_WIDE_FP8");
        return !(e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                  std::string_view(e) == "on"));
    }();
    return on;
}

void nc_set_w10_wide_fp8_override_for_test(int mode) noexcept {
    g_nc_w10_wide_fp8_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// =====================================================================================================================
// 2. Trunk norms
// =====================================================================================================================
Status launch_rmsnorm_bf16(HipStream& stream, DeviceView x_bf16, DeviceView weight_bf16, DeviceView out_bf16,
                           uint32_t num_tokens, uint32_t dim, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (dim == 0u) return bad("rmsnorm: dim == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("rmsnorm: eps must be finite and > 0");
    const uint64_t bytes = uint64_t(num_tokens) * dim * 2u;
    if (!fits(x_bf16, bytes) || !fits(out_bf16, bytes)) return bad("rmsnorm: x / out too small");
    if (!fits(weight_bf16, uint64_t(dim) * 2u)) return bad("rmsnorm: weight too small");
    if (x_bf16.dev_ptr != out_bf16.dev_ptr && overlap(x_bf16, bytes, out_bf16, bytes)) {
        return bad("rmsnorm: out must equal x or not overlap it");
    }
    const auto* xp = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    const auto* wp = static_cast<const uint16_t*>(weight_bf16.dev_ptr);
    auto*       yp = static_cast<uint16_t*>(out_bf16.dev_ptr);
    uint32_t    gx = 0u;
    if (dim <= 256u) {
        if (!token_grid(uint32_t((uint64_t(num_tokens) + 7u) / 8u), gx)) return bad("rmsnorm: num_tokens exceeds grid");
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_rmsnorm<false>), dim3(gx), dim3(256), 0, native(stream), xp, wp, yp,
                           num_tokens, dim, eps);
    } else {
        if (!token_grid(num_tokens, gx)) return bad("rmsnorm: num_tokens exceeds grid");
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_rmsnorm<true>), dim3(gx), dim3(256), 0, native(stream), xp, wp, yp,
                           num_tokens, dim, eps);
    }
    return hip_err(hipGetLastError(), "launch_rmsnorm_bf16");
}

Status launch_layernorm_bf16(HipStream& stream, DeviceView x_bf16, DeviceView weight_bf16, DeviceView bias_bf16,
                             DeviceView out_bf16, uint32_t num_tokens, uint32_t dim, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (dim == 0u) return bad("layernorm: dim == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("layernorm: eps must be finite and > 0");
    const uint64_t bytes = uint64_t(num_tokens) * dim * 2u;
    if (!fits(x_bf16, bytes) || !fits(out_bf16, bytes)) return bad("layernorm: x / out too small");
    if (!fits(weight_bf16, uint64_t(dim) * 2u) || !fits(bias_bf16, uint64_t(dim) * 2u)) {
        return bad("layernorm: weight / bias too small");
    }
    if (x_bf16.dev_ptr != out_bf16.dev_ptr && overlap(x_bf16, bytes, out_bf16, bytes)) {
        return bad("layernorm: out must equal x or not overlap it");
    }
    const auto* xp = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    const auto* wp = static_cast<const uint16_t*>(weight_bf16.dev_ptr);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16.dev_ptr);
    auto*       yp = static_cast<uint16_t*>(out_bf16.dev_ptr);
    uint32_t    gx = 0u;
    if (dim <= 256u) {
        if (!token_grid(uint32_t((uint64_t(num_tokens) + 7u) / 8u), gx)) return bad("layernorm: num_tokens exceeds grid");
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_layernorm<false>), dim3(gx), dim3(256), 0, native(stream), xp, wp, bp,
                           yp, num_tokens, dim, eps);
    } else {
        if (!token_grid(num_tokens, gx)) return bad("layernorm: num_tokens exceeds grid");
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_layernorm<true>), dim3(gx), dim3(256), 0, native(stream), xp, wp, bp,
                           yp, num_tokens, dim, eps);
    }
    return hip_err(hipGetLastError(), "launch_layernorm_bf16");
}

// =====================================================================================================================
// 3. TP vocab-sharded embedding gather
// =====================================================================================================================
Status launch_embed_gather_tp(HipStream& stream, DeviceView tok_ids_i32, DeviceView embed_bf16, DeviceView out_bf16,
                              uint32_t num_tokens, uint32_t hidden_size, uint32_t vocab_begin, uint32_t vocab_end) {
    if (num_tokens == 0u) return Status::Ok();
    if (hidden_size == 0u) return bad("embed_gather: hidden_size == 0");
    if (vocab_end <= vocab_begin) return bad("embed_gather: empty vocab shard");
    if (vocab_end > uint32_t(INT32_MAX)) return bad("embed_gather: vocab_end exceeds INT32_MAX");
    if (!fits(tok_ids_i32, uint64_t(num_tokens) * 4u)) return bad("embed_gather: tok_ids too small");
    if (!fits(embed_bf16, uint64_t(vocab_end - vocab_begin) * hidden_size * 2u)) {
        return bad("embed_gather: embed shard too small");
    }
    if (!fits(out_bf16, uint64_t(num_tokens) * hidden_size * 2u)) return bad("embed_gather: out too small");
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("embed_gather: num_tokens exceeds grid");
    const bool vec8 = (hidden_size & 7u) == 0u && aligned16(embed_bf16.dev_ptr) && aligned16(out_bf16.dev_ptr);
    const auto* ip  = static_cast<const int32_t*>(tok_ids_i32.dev_ptr);
    const auto* ep  = static_cast<const uint16_t*>(embed_bf16.dev_ptr);
    auto*       op  = static_cast<uint16_t*>(out_bf16.dev_ptr);
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_embed_gather_tp<true>), dim3(gx), dim3(256), 0, native(stream), ip, ep,
                           op, num_tokens, hidden_size, vocab_begin, vocab_end);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_embed_gather_tp<false>), dim3(gx), dim3(256), 0, native(stream), ip, ep,
                           op, num_tokens, hidden_size, vocab_begin, vocab_end);
    }
    return hip_err(hipGetLastError(), "launch_embed_gather_tp");
}

// =====================================================================================================================
// 3b. GDP q | k | v pack / split
// =====================================================================================================================
Status launch_pack_qkv_bf16(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                            DeviceView out_qkv_bf16, uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim,
                            uint32_t v_dim) {
    if (num_tokens == 0u) return Status::Ok();
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("pack_qkv: q_dim / k_dim / v_dim must be > 0");
    const uint64_t qb = uint64_t(num_tokens) * q_dim * 2u, kb = uint64_t(num_tokens) * k_dim * 2u,
                   vb = uint64_t(num_tokens) * v_dim * 2u, ob = qb + kb + vb;
    if (!fits(q_bf16, qb) || !fits(k_bf16, kb) || !fits(v_bf16, vb)) return bad("pack_qkv: q / k / v too small");
    if (!fits(out_qkv_bf16, ob)) return bad("pack_qkv: out too small");
    if (overlap(out_qkv_bf16, ob, q_bf16, qb) || overlap(out_qkv_bf16, ob, k_bf16, kb) ||
        overlap(out_qkv_bf16, ob, v_bf16, vb)) {
        return bad("pack_qkv: out overlaps an input");
    }
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("pack_qkv: num_tokens exceeds grid");
    const bool vec8 = ((q_dim | k_dim | v_dim) & 7u) == 0u && aligned16(q_bf16.dev_ptr) && aligned16(k_bf16.dev_ptr) &&
                      aligned16(v_bf16.dev_ptr) && aligned16(out_qkv_bf16.dev_ptr);
    const auto* qp = static_cast<const uint16_t*>(q_bf16.dev_ptr);
    const auto* kp = static_cast<const uint16_t*>(k_bf16.dev_ptr);
    const auto* vp = static_cast<const uint16_t*>(v_bf16.dev_ptr);
    auto*       op = static_cast<uint16_t*>(out_qkv_bf16.dev_ptr);
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_pack_qkv<true>), dim3(gx), dim3(256), 0, native(stream), qp, kp, vp, op,
                           num_tokens, q_dim, k_dim, v_dim);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_pack_qkv<false>), dim3(gx), dim3(256), 0, native(stream), qp, kp, vp, op,
                           num_tokens, q_dim, k_dim, v_dim);
    }
    return hip_err(hipGetLastError(), "launch_pack_qkv_bf16");
}

Status launch_split_qkv_bf16(HipStream& stream, DeviceView in_qkv_bf16, DeviceView q_bf16, DeviceView k_bf16,
                             DeviceView v_bf16, uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim) {
    if (num_tokens == 0u) return Status::Ok();
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("split_qkv: q_dim / k_dim / v_dim must be > 0");
    const uint64_t qb = uint64_t(num_tokens) * q_dim * 2u, kb = uint64_t(num_tokens) * k_dim * 2u,
                   vb = uint64_t(num_tokens) * v_dim * 2u, ib = qb + kb + vb;
    if (!fits(in_qkv_bf16, ib)) return bad("split_qkv: in too small");
    if (!fits(q_bf16, qb) || !fits(k_bf16, kb) || !fits(v_bf16, vb)) return bad("split_qkv: q / k / v too small");
    if (overlap(in_qkv_bf16, ib, q_bf16, qb) || overlap(in_qkv_bf16, ib, k_bf16, kb) ||
        overlap(in_qkv_bf16, ib, v_bf16, vb)) {
        return bad("split_qkv: an output overlaps in");
    }
    if (overlap(q_bf16, qb, k_bf16, kb) || overlap(q_bf16, qb, v_bf16, vb) || overlap(k_bf16, kb, v_bf16, vb)) {
        return bad("split_qkv: outputs overlap each other");
    }
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("split_qkv: num_tokens exceeds grid");
    const bool vec8 = ((q_dim | k_dim | v_dim) & 7u) == 0u && aligned16(in_qkv_bf16.dev_ptr) &&
                      aligned16(q_bf16.dev_ptr) && aligned16(k_bf16.dev_ptr) && aligned16(v_bf16.dev_ptr);
    const auto* ip = static_cast<const uint16_t*>(in_qkv_bf16.dev_ptr);
    auto*       qp = static_cast<uint16_t*>(q_bf16.dev_ptr);
    auto*       kp = static_cast<uint16_t*>(k_bf16.dev_ptr);
    auto*       vp = static_cast<uint16_t*>(v_bf16.dev_ptr);
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_split_qkv<true>), dim3(gx), dim3(256), 0, native(stream), ip, qp, kp, vp,
                           num_tokens, q_dim, k_dim, v_dim);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_split_qkv<false>), dim3(gx), dim3(256), 0, native(stream), ip, qp, kp, vp,
                           num_tokens, q_dim, k_dim, v_dim);
    }
    return hip_err(hipGetLastError(), "launch_split_qkv_bf16");
}

Status launch_split_cols4_bf16(HipStream& stream, DeviceView in_bf16, DeviceView out0, DeviceView out1, DeviceView out2,
                               DeviceView out3, uint32_t num_tokens, uint32_t d0, uint32_t d1, uint32_t d2,
                               uint32_t d3) {
    if (num_tokens == 0u) return Status::Ok();
    if (d0 == 0u || d1 == 0u || d2 == 0u) return bad("split_cols4: d0 / d1 / d2 must be > 0");
    const DeviceView outs[4] = {out0, out1, out2, out3};
    const uint32_t   dims[4] = {d0, d1, d2, d3};
    const uint32_t   n       = d3 != 0u ? 4u : 3u;
    const uint64_t   ib      = uint64_t(num_tokens) * (uint64_t(d0) + d1 + d2 + d3) * 2u;
    if (!fits(in_bf16, ib)) return bad("split_cols4: in too small");
    bool vec8 = ((d0 | d1 | d2 | d3) & 7u) == 0u && aligned16(in_bf16.dev_ptr);
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t ob = uint64_t(num_tokens) * dims[i] * 2u;
        if (!fits(outs[i], ob)) return bad("split_cols4: output too small");
        if (overlap(in_bf16, ib, outs[i], ob)) return bad("split_cols4: an output overlaps in");
        for (uint32_t j = 0; j < i; ++j) {
            if (overlap(outs[i], ob, outs[j], uint64_t(num_tokens) * dims[j] * 2u)) {
                return bad("split_cols4: outputs overlap each other");
            }
        }
        vec8 = vec8 && aligned16(outs[i].dev_ptr);
    }
    uint32_t gx = 0u;
    if (!token_grid(num_tokens, gx)) return bad("split_cols4: num_tokens exceeds grid");
    const auto* ip = static_cast<const uint16_t*>(in_bf16.dev_ptr);
    auto*       p0 = static_cast<uint16_t*>(out0.dev_ptr);
    auto*       p1 = static_cast<uint16_t*>(out1.dev_ptr);
    auto*       p2 = static_cast<uint16_t*>(out2.dev_ptr);
    auto*       p3 = d3 != 0u ? static_cast<uint16_t*>(out3.dev_ptr) : nullptr;
    if (vec8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_split_cols4<true>), dim3(gx), dim3(256), 0, native(stream), ip, p0, p1,
                           p2, p3, num_tokens, d0, d1, d2, d3);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_split_cols4<false>), dim3(gx), dim3(256), 0, native(stream), ip, p0, p1,
                           p2, p3, num_tokens, d0, d1, d2, d3);
    }
    return hip_err(hipGetLastError(), "launch_split_cols4_bf16");
}

// =====================================================================================================================
// 4. GDP mixer
// =====================================================================================================================
namespace {
Status gdp_conv_impl(HipStream& stream, DeviceView in_qkv_bf16, DeviceView w_q_bf16, DeviceView w_k_bf16,
                     DeviceView w_v_bf16, const ConvOut& out, SlotStateView conv_state, DeviceView cu_seqlens_i32,
                     DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, uint32_t num_tokens, uint32_t num_seqs,
                     uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t C, uint32_t in_stride);
} // namespace

Status launch_gdp_conv1d_silu_split(HipStream& stream, DeviceView in_qkv_bf16, DeviceView w_q_bf16, DeviceView w_k_bf16,
                                    DeviceView w_v_bf16, DeviceView out_q_bf16, DeviceView out_k_bf16,
                                    DeviceView out_v_bf16, SlotStateView conv_state, DeviceView cu_seqlens_i32,
                                    DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, uint32_t num_tokens,
                                    uint32_t num_seqs, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t conv_k,
                                    uint32_t in_row_stride) {
    if (num_tokens == 0u) return Status::Ok();
    if (conv_k != kGdpConvK) return bad("gdp_conv: conv_k must be 4");
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("gdp_conv: q_dim / k_dim / v_dim must be > 0");
    const uint64_t C64 = uint64_t(q_dim) + k_dim + v_dim;
    if (C64 > (uint64_t(1) << 24)) return bad("gdp_conv: too many channels");
    const uint32_t in_stride = in_row_stride == 0u ? uint32_t(C64) : in_row_stride;
    if (uint64_t(in_stride) < C64) return bad("gdp_conv: in_row_stride < q_dim + k_dim + v_dim");
    const uint64_t T = num_tokens, ib = ((T - 1u) * in_stride + C64) * 2u, qb = T * q_dim * 2u, kb = T * k_dim * 2u,
                   vb = T * v_dim * 2u;
    if (!fits(in_qkv_bf16, ib)) return bad("gdp_conv: in too small");
    if (!fits(out_q_bf16, qb) || !fits(out_k_bf16, kb) || !fits(out_v_bf16, vb)) return bad("gdp_conv: q / k / v too small");
    if (overlap(in_qkv_bf16, ib, out_q_bf16, qb) || overlap(in_qkv_bf16, ib, out_k_bf16, kb) ||
        overlap(in_qkv_bf16, ib, out_v_bf16, vb) || overlap(out_q_bf16, qb, out_k_bf16, kb) ||
        overlap(out_q_bf16, qb, out_v_bf16, vb) || overlap(out_k_bf16, kb, out_v_bf16, vb)) {
        return bad("gdp_conv: outputs overlap the input or each other");
    }
    ConvOut o{static_cast<uint16_t*>(out_q_bf16.dev_ptr), static_cast<uint16_t*>(out_k_bf16.dev_ptr),
              static_cast<uint16_t*>(out_v_bf16.dev_ptr), q_dim, k_dim, v_dim, 1u};
    return gdp_conv_impl(stream, in_qkv_bf16, w_q_bf16, w_k_bf16, w_v_bf16, o, conv_state, cu_seqlens_i32,
                         seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs, q_dim, k_dim, v_dim, uint32_t(C64),
                         in_stride);
}

Status launch_gdp_conv1d_silu(HipStream& stream, DeviceView in_qkv_bf16, DeviceView w_q_bf16, DeviceView w_k_bf16,
                              DeviceView w_v_bf16, DeviceView out_qkv_bf16, SlotStateView conv_state,
                              DeviceView cu_seqlens_i32, DeviceView seq_state_in_i32, DeviceView tok_state_out_i32,
                              uint32_t num_tokens, uint32_t num_seqs, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
                              uint32_t conv_k) {
    if (num_tokens == 0u) return Status::Ok();
    if (conv_k != kGdpConvK) return bad("gdp_conv: conv_k must be 4");
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("gdp_conv: q_dim / k_dim / v_dim must be > 0");
    const uint64_t C64 = uint64_t(q_dim) + k_dim + v_dim;
    if (C64 > (uint64_t(1) << 24)) return bad("gdp_conv: too many channels");
    const uint64_t bytes = uint64_t(num_tokens) * C64 * 2u;
    if (!fits(in_qkv_bf16, bytes) || !fits(out_qkv_bf16, bytes)) return bad("gdp_conv: in / out too small");
    if (overlap(in_qkv_bf16, bytes, out_qkv_bf16, bytes)) return bad("gdp_conv: out overlaps in");
    ConvOut o{static_cast<uint16_t*>(out_qkv_bf16.dev_ptr), nullptr, nullptr, q_dim, k_dim, v_dim, 0u};
    return gdp_conv_impl(stream, in_qkv_bf16, w_q_bf16, w_k_bf16, w_v_bf16, o, conv_state, cu_seqlens_i32,
                         seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs, q_dim, k_dim, v_dim, uint32_t(C64),
                         uint32_t(C64));
}

namespace {
Status gdp_conv_impl(HipStream& stream, DeviceView in_qkv_bf16, DeviceView w_q_bf16, DeviceView w_k_bf16,
                     DeviceView w_v_bf16, const ConvOut& out, SlotStateView conv_state, DeviceView cu_seqlens_i32,
                     DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, uint32_t num_tokens, uint32_t num_seqs,
                     uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t C, uint32_t in_stride) {
    Status s = check_ragged(cu_seqlens_i32, seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs);
    if (!s.ok()) return s;
    if (!fits(w_q_bf16, uint64_t(q_dim) * kGdpConvK * 2u) || !fits(w_k_bf16, uint64_t(k_dim) * kGdpConvK * 2u) ||
        !fits(w_v_bf16, uint64_t(v_dim) * kGdpConvK * 2u)) {
        return bad("gdp_conv: conv weights too small");
    }
    s = check_state(conv_state, uint64_t(kGdpConvK - 1u) * C * 2u, 2u);
    if (!s.ok()) return s;

    const hipStream_t st  = native(stream);
    const auto*       ip  = static_cast<const uint16_t*>(in_qkv_bf16.dev_ptr);
    const auto*       wq  = static_cast<const uint16_t*>(w_q_bf16.dev_ptr);
    const auto*       wk  = static_cast<const uint16_t*>(w_k_bf16.dev_ptr);
    const auto*       wv  = static_cast<const uint16_t*>(w_v_bf16.dev_ptr);
    auto*             stp = static_cast<uint16_t*>(conv_state.base.dev_ptr);
    const uint64_t    rec = conv_state.stride_bytes / 2u;
    const auto*       cu  = static_cast<const int32_t*>(cu_seqlens_i32.dev_ptr);
    const auto*       sin = static_cast<const int32_t*>(seq_state_in_i32.dev_ptr);
    const auto*       tot = static_cast<const int32_t*>(tok_state_out_i32.dev_ptr);
    const uint32_t    gc  = (C + 255u) / 256u;

    const uint32_t gx         = kernels::avoid_2048_wave_stall(gc, num_seqs, 256u);
    const uint32_t max_chunks = (num_tokens + kConvChunk - 1u) / kConvChunk + num_seqs;
    const uint32_t gy         = kernels::avoid_2048_wave_stall(max_chunks, gc, 256u);
    if (num_tokens >= 64u && gy <= kMaxGridY) {
        // Pass 1 never writes state; pass 2 (stream-ordered after it) is the only state writer.
        hipLaunchKernelGGL(k_nc_gdp_conv_parallel, dim3(gc, gy), dim3(256), 0, st, ip, wq, wk, wv, out,
                           static_cast<const uint16_t*>(stp), rec, cu, num_seqs, sin, q_dim, k_dim, C, in_stride);
        s = hip_err(hipGetLastError(), "launch_gdp_conv1d_silu(parallel)");
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_nc_gdp_conv_state_update, dim3(gx, num_seqs), dim3(256), 0, st, ip, stp, rec, cu, sin, tot,
                           C, in_stride);
        return hip_err(hipGetLastError(), "launch_gdp_conv1d_silu(state_update)");
    }
    hipLaunchKernelGGL(k_nc_gdp_conv, dim3(gx, num_seqs), dim3(256), 0, st, ip, wq, wk, wv, out, stp, rec, cu, sin, tot,
                       q_dim, k_dim, C, in_stride);
    return hip_err(hipGetLastError(), "launch_gdp_conv1d_silu");
}
} // namespace

Status launch_gdp_householder_step(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                   DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                   DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                   DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, DeviceView out_bf16,
                                   uint32_t num_tokens, uint32_t num_seqs, uint32_t num_heads,
                                   uint32_t num_householder, uint32_t dk, uint32_t dv, float l2_eps,
                                   uint32_t decay_row_stride, uint32_t beta_row_stride) {
    if (num_tokens == 0u) return Status::Ok();
    if (dk != kGdpDk || dv != kGdpDv) return bad("gdp_householder: requires dk == 128 and dv == 64");
    if (num_householder == 0u || num_householder > kGdpMaxHr) return bad("gdp_householder: num_householder must be in [1, 3]");
    if (num_heads == 0u || num_heads > 4096u) return bad("gdp_householder: num_heads must be in [1, 4096]");
    if (!(l2_eps > 0.0f) || !finite_f32(l2_eps)) return bad("gdp_householder: l2_eps must be finite and > 0");
    Status s = check_ragged(cu_seqlens_i32, seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs);
    if (!s.ok()) return s;
    const uint32_t dec_stride  = decay_row_stride == 0u ? num_heads : decay_row_stride;
    const uint32_t b_stride    = beta_row_stride == 0u ? (num_heads * num_householder) : beta_row_stride;
    if (dec_stride < num_heads || b_stride < num_heads * num_householder) {
        return bad("gdp_householder: decay / beta row stride too small");
    }
    const uint64_t th  = uint64_t(num_tokens) * num_heads;
    const uint64_t thr = th * num_householder;
    const uint64_t dec_bytes  = ((uint64_t(num_tokens) - 1u) * dec_stride + num_heads) * 2u;
    const uint64_t beta_bytes = ((uint64_t(num_tokens) - 1u) * b_stride + uint64_t(num_heads) * num_householder) * 2u;
    if (!fits(q_bf16, th * kGdpDk * 2u)) return bad("gdp_householder: q too small");
    if (!fits(k_bf16, thr * kGdpDk * 2u)) return bad("gdp_householder: k too small");
    if (!fits(v_bf16, thr * kGdpDv * 2u)) return bad("gdp_householder: v too small");
    if (!fits(decay_bf16, dec_bytes)) return bad("gdp_householder: decay too small");
    if (!fits(beta_bf16, beta_bytes)) return bad("gdp_householder: beta too small");
    if (!fits(a_log_f32, uint64_t(num_heads) * 4u) || !fits(dt_bias_f32, uint64_t(num_heads) * 4u)) {
        return bad("gdp_householder: a_log / dt_bias too small");
    }
    if (!fits(out_bf16, th * kGdpDv * 2u)) return bad("gdp_householder: out too small");
    if (!aligned16(q_bf16.dev_ptr) || !aligned16(k_bf16.dev_ptr)) return bad("gdp_householder: q / k must be 16 B aligned");
    s = check_state(ssm_state, uint64_t(num_heads) * kGdpDv * kGdpDk * 4u, 16u);
    if (!s.ok()) return s;

    const uint32_t gx = kernels::avoid_2048_wave_stall(num_heads * kGdpRowGroups, num_seqs, 256u / kGdpRowGroups);
#define NC_GDP_HH_LAUNCH(HR)                                                                                             \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_gdp_householder<HR, kGdpRowGroups>), dim3(gx, num_seqs),                     \
                       dim3(256u / kGdpRowGroups), 0, native(stream),                                                    \
                       static_cast<const uint16_t*>(q_bf16.dev_ptr), static_cast<const uint16_t*>(k_bf16.dev_ptr),       \
                       static_cast<const uint16_t*>(v_bf16.dev_ptr), static_cast<const uint16_t*>(decay_bf16.dev_ptr),   \
                       static_cast<const uint16_t*>(beta_bf16.dev_ptr), static_cast<const float*>(a_log_f32.dev_ptr),    \
                       static_cast<const float*>(dt_bias_f32.dev_ptr), static_cast<float*>(ssm_state.base.dev_ptr),      \
                       ssm_state.stride_bytes / 4u, static_cast<const int32_t*>(cu_seqlens_i32.dev_ptr),                 \
                       static_cast<const int32_t*>(seq_state_in_i32.dev_ptr),                                            \
                       static_cast<const int32_t*>(tok_state_out_i32.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr), \
                       num_heads, l2_eps, dec_stride, b_stride)
    if (num_householder == 1u) {
        NC_GDP_HH_LAUNCH(1u);
    } else if (num_householder == 2u) {
        NC_GDP_HH_LAUNCH(2u);
    } else {
        NC_GDP_HH_LAUNCH(3u);
    }
#undef NC_GDP_HH_LAUNCH
    return hip_err(hipGetLastError(), "launch_gdp_householder_step");
}

Status launch_gdp_gated_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView gate_bf16, DeviceView weight_bf16,
                                DeviceView out_bf16, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                                float eps, uint32_t gate_row_stride) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_heads == 0u || head_dim == 0u) return bad("gdp_gated_rmsnorm: num_heads / head_dim == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("gdp_gated_rmsnorm: eps must be finite and > 0");
    const uint32_t gstride = gate_row_stride == 0u ? (num_heads * head_dim) : gate_row_stride;
    if (gstride < num_heads * head_dim) return bad("gdp_gated_rmsnorm: gate_row_stride too small");
    const uint64_t groups = uint64_t(num_tokens) * num_heads;
    const uint64_t bytes  = groups * head_dim * 2u;
    const uint64_t gbytes = ((uint64_t(num_tokens) - 1u) * gstride + uint64_t(num_heads) * head_dim) * 2u;
    if (!fits(x_bf16, bytes) || !fits(gate_bf16, gbytes) || !fits(out_bf16, bytes)) {
        return bad("gdp_gated_rmsnorm: x / gate / out too small");
    }
    if (x_bf16.dev_ptr != out_bf16.dev_ptr && overlap(x_bf16, bytes, out_bf16, bytes)) {
        return bad("gdp_gated_rmsnorm: out must equal x or not overlap it");
    }
    if (overlap(gate_bf16, gbytes, out_bf16, bytes)) return bad("gdp_gated_rmsnorm: out overlaps gate");
    const uint64_t wfull = uint64_t(num_heads) * head_dim * 2u;
    uint32_t       w_per_channel = 0u;
    if (fits(weight_bf16, wfull)) {
        w_per_channel = 1u;
    } else if (!fits(weight_bf16, uint64_t(head_dim) * 2u)) {
        return bad("gdp_gated_rmsnorm: weight too small");
    }
    const uint64_t blocks = (groups + 7u) / 8u;
    if (blocks > kMaxGridX) return bad("gdp_gated_rmsnorm: too many groups");
    uint32_t gx = 0u;
    if (!token_grid(uint32_t(blocks), gx)) return bad("gdp_gated_rmsnorm: too many groups");
    hipLaunchKernelGGL(k_nc_gdp_gated_rmsnorm, dim3(gx), dim3(256), 0, native(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(gate_bf16.dev_ptr),
                       static_cast<const uint16_t*>(weight_bf16.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr),
                       groups, num_heads, head_dim, eps, w_per_channel, gstride);
    return hip_err(hipGetLastError(), "launch_gdp_gated_rmsnorm");
}

} // namespace magneto::nemochonk
