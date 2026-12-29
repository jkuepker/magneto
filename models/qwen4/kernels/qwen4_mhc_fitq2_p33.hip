// models/qwen4/kernels/qwen4_mhc_fitq2_p33.hip -- [P33] see qwen4_mhc_fitq2_p33.hpp. gfx1201 wave32, IEEE-strict
// (-fno-fast-math -ffp-contract=off), LDS-only barriers, no runtime-indexed private arrays.
//
// The device helpers marked "verbatim" are copies of the anonymous-namespace helpers of qwen4_mhc.hip: bit-exactness
// depends on them staying identical (test_qwen4_mhc_fitq2_p33_gpu.inc checks it).

#include "qwen4_mhc.hpp"  // workspace layout constants
#include "qwen4_mhc_fitq2_p33.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace magneto::qwen4 {
namespace {

using kernels::bf_hi;
using kernels::bf_lo;
using kernels::f2bf_rne;
using kernels::wave32_sum;

typedef __attribute__((ext_vector_type(8))) __bf16 p33_v8bf16;
typedef __attribute__((ext_vector_type(8))) float  p33_v8f32;

constexpr uint32_t kHidden   = 2048u;
constexpr uint32_t kLowrank  = 256u;
constexpr uint32_t kE        = 256u;
constexpr uint32_t kChunkK   = 128u;
constexpr uint32_t kChunks   = kHidden / kChunkK;              // 16
constexpr uint32_t kMaxT     = kQ4McFitq2P33MaxTokens;         // 16
constexpr uint32_t kMaxP     = 128u;                           // (token, expert) pairs
constexpr uint32_t kChunkPrt = kMaxT * kE;                     // floats per chunk partial slab
constexpr uint32_t kTokTile  = 4u;                             // up + mix token batch (reduce_scatter16's 4 x 4)
constexpr uint32_t kUpT      = 512u;                           // 16 waves
static_assert(uint64_t(kChunks) * kChunkPrt * 4u == kQ4HcRouterP28PartBytes, "router partial layout");

// ---- verbatim helpers ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void p33_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void p33_fence_compiler() { asm volatile("" ::: "memory"); }

__device__ __forceinline__ void p33_opaque(uint4& v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
#else
    (void)v;
#endif
}

__device__ __forceinline__ float p33_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float p33_silu(float v) { return v / (1.0f + expf(-v)); }

__device__ __forceinline__ float p33_dot8_i8(uint2 wv, float4 x0, float4 x1, float a) {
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

__device__ __forceinline__ float p33_up_dot16(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return p33_dot8_i8(make_uint2(w.x, w.y), x0, x1, 0.0f) + p33_dot8_i8(make_uint2(w.z, w.w), x2, x3, 0.0f);
}

__device__ __forceinline__ float p33_dot16_i8(uint4 wv, float4 x0, float4 x1, float4 x2, float4 x3, float a) {
    a = p33_dot8_i8(make_uint2(wv.x, wv.y), x0, x1, a);
    a = p33_dot8_i8(make_uint2(wv.z, wv.w), x2, x3, a);
    return a;
}

__device__ __forceinline__ float p33_dot8_bf(uint4 wv, float4 x0, float4 x1, float a) {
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

struct P33X16 {
    float4 k0, k1, k2, k3;
};
__device__ __forceinline__ P33X16 p33_x16_zero() {
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    P33X16       r;
    r.k0 = z;
    r.k1 = z;
    r.k2 = z;
    r.k3 = z;
    return r;
}
__device__ __forceinline__ P33X16 p33_x16_load(const float* p) {
    P33X16 r;
    r.k0 = *reinterpret_cast<const float4*>(p);
    r.k1 = *reinterpret_cast<const float4*>(p + 4u);
    r.k2 = *reinterpret_cast<const float4*>(p + 8u);
    r.k3 = *reinterpret_cast<const float4*>(p + 12u);
    return r;
}

__device__ __forceinline__ float p33_reduce_scatter16(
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

__device__ __forceinline__ p33_v8f32 p33_wmma_bf16(uint4 a, uint4 b, p33_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(p33_v8bf16, a),
                                                             __builtin_bit_cast(p33_v8bf16, b), c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ void p33_tk_lane_best(const float (&p)[8], uint32_t lane, float& bv, uint32_t& bi) {
    bv = -3.0f;
    bi = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (p[j] > bv) {
            bv = p[j];
            bi = j * 32u + lane;
        }
    }
}

// p28_tk_row<false, true>, verbatim.
__device__ __forceinline__ void p33_tk_row(const float* lg, int32_t* __restrict__ ids, float* __restrict__ wts, uint32_t t,
                                           uint32_t lane, uint32_t topk, uint32_t renorm, int32_t* s_ids) {
    const float kNegInf = __uint_as_float(0xFF800000u);
    float       p[8];
    float       m = kNegInf;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        p[j] = lg[j * 32u + lane];
        m    = fmaxf(m, p[j]);
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    float s = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        p[j] = expf(p[j] - m);
        s += p[j];
    }
    s += __shfl_xor(s, 1, 32);
    s += __shfl_xor(s, 2, 32);
    s += __shfl_xor(s, 4, 32);
    s += __shfl_xor(s, 8, 32);
    s += __shfl_xor(s, 16, 32);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) p[j] = p[j] / s;

    float    lbv;
    uint32_t lbi;
    p33_tk_lane_best(p, lane, lbv, lbi);
    float   my_w   = 0.0f;
    int32_t my_id  = 0;
    float   selsum = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (k >= topk) break;
        float    bv = lbv;
        uint32_t bi = lbi;
#pragma unroll
        for (uint32_t off = 16u; off >= 1u; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, 32);
            const uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        bool hit = false;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j * 32u + lane == bi) {
                p[j] = -2.0f;
                hit  = true;
            }
        }
        if (hit) p33_tk_lane_best(p, lane, lbv, lbi);
        if (lane == k) {
            my_w  = bv;
            my_id = static_cast<int32_t>(bi);
        }
        selsum += bv;
    }
    if (lane < topk) {
        ids[uint64_t(t) * topk + lane] = my_id;
        wts[uint64_t(t) * topk + lane] = (renorm != 0u) ? (my_w / selsum) : my_w;
        s_ids[t * topk + lane]         = my_id;
    }
}

// p28_dedup_tail, verbatim (threads >= 128 only take the barriers).
__device__ __forceinline__ void p33_dedup_tail(const int32_t* s_tk, int32_t* s_id, uint32_t* s_lead, uint32_t m,
                                               uint32_t topk, uint32_t E, uint32_t tile, uint32_t* __restrict__ d_counts,
                                               uint32_t* __restrict__ d_off, uint32_t* __restrict__ d_toff,
                                               uint32_t* __restrict__ d_sorted) {
    const uint32_t tid = threadIdx.x;
    const uint32_t P   = m * topk;
    const bool     own = tid < kMaxP;
    int32_t        eid = -1;
    if (tid < P) {
        const int32_t v = s_tk[tid];
        eid             = (v >= 0 && static_cast<uint32_t>(v) < E) ? v : -1;
    }
    if (own) {
        s_id[tid]   = eid;
        s_lead[tid] = 0u;
    }
    p33_lds_barrier();
    uint32_t pos = 0u, rank = 0u, cnt_e = 0u;
    if (eid >= 0) {
        for (uint32_t q = 0u; q < P; ++q) {
            const int32_t o = s_id[q];
            pos   += (o >= 0 && o < eid) ? 1u : 0u;
            rank  += (o == eid && q < tid) ? 1u : 0u;
            cnt_e += (o == eid) ? 1u : 0u;
        }
        pos += rank;
        d_sorted[pos] = tid;
        if ((rank % tile) == 0u) s_lead[pos] = 1u;
    }
    p33_lds_barrier();
    if (eid >= 0 && (rank % tile) == 0u) {
        uint32_t u = 0u;
        for (uint32_t q = 0u; q < pos; ++q) u += s_lead[q];
        const uint32_t rem = cnt_e - rank;
        d_off[u]           = static_cast<uint32_t>(eid);
        d_toff[u]          = pos | (((rem < tile) ? rem : tile) << 16);
    }
    if (tid == 0u) {
        uint32_t total = 0u, n_valid = 0u;
        for (uint32_t q = 0u; q < kMaxP; ++q) {
            total   += s_lead[q];
            n_valid += (s_id[q] >= 0) ? 1u : 0u;
        }
        d_counts[0] = total;
        d_counts[1] = n_valid;
    }
}

__device__ __forceinline__ uint4 p33_ld_u4_agent(const uint16_t* p) {
    uint64_t* const p64 = const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(p));
    const uint64_t  lo  = __hip_atomic_load(p64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t  hi  = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32), static_cast<uint32_t>(hi),
                      static_cast<uint32_t>(hi >> 32));
}

// p28_sg_row<true>, verbatim.
__device__ __forceinline__ void p33_sg_row(const uint16_t* xm, const uint16_t* __restrict__ gate_inp, float* __restrict__ sg_t,
                                           uint32_t lane) {
    float a = 0.0f;
    for (uint32_t c = lane * 8u; c < kHidden; c += 256u) {
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_inp + c);
        a += kernels::bf_dot8(gv, p33_ld_u4_agent(xm + c));
    }
    a = wave32_sum(a);
    if (lane == 0u) *sg_t = p33_sigmoid(a);
}

// ---- up + mix ------------------------------------------------------------------------------------------------------
// One half-wave = one hidden column d; hc_up_mix_w12_batch's arithmetic verbatim for every 4-token batch. x goes to HBM
// and, when s_x != nullptr, to LDS row t at column d - col0 (128-column rows).
__device__ __forceinline__ void p33_up_column(const float* __restrict__ hn, const float* __restrict__ dws,
                                              uint16_t* __restrict__ x_out, uint16_t* s_x, const uint4 w0, const uint4 w1,
                                              const uint4 w2, const uint4 w3, const float ws_mine, uint32_t m, uint32_t d,
                                              uint32_t col0, uint32_t lane, uint32_t sub) {
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const uint32_t c       = sub * 16u;
    const uint64_t ls      = kLowrank;
#pragma unroll 1
    for (uint32_t tb = 0u; tb < m; tb += kTokTile) {
        const uint32_t nm     = (m - tb) < kTokTile ? (m - tb) : kTokTile;
        const float    hn_val = (m_owner < nm) ? hn[(uint64_t(tb + m_owner) * 4u + s_owner) * kHidden + d] : 0.0f;
        const bool     ok1    = nm > 1u;
        const bool     ok2    = nm > 2u;
        const bool     ok3    = nm > 3u;
        const float*   xp     = dws + uint64_t(tb) * ls + c;

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        P33X16 xa = p33_x16_load(xp);
        P33X16 xb = p33_x16_zero();
        if (ok1) xb = p33_x16_load(xp + ls);
        d00 = p33_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
        d01 = p33_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
        d02 = p33_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
        d03 = p33_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
        p33_fence_compiler();
        if (ok2) xa = p33_x16_load(xp + 2ull * ls);
        if (ok1) {
            d10 = p33_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
            d11 = p33_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
            d12 = p33_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
            d13 = p33_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        p33_fence_compiler();
        if (ok3) xb = p33_x16_load(xp + 3ull * ls);
        if (ok2) {
            d20 = p33_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
            d21 = p33_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
            d22 = p33_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
            d23 = p33_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        if (ok3) {
            d30 = p33_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
            d31 = p33_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
            d32 = p33_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
            d33 = p33_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        const float dp_mine = p33_reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                                   d33, sub);
        const float    sig_val  = p33_sigmoid(dp_mine * ws_mine);
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hs = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hs, acc);
        }
        if (sub < nm) {
            const uint16_t v = f2bf_rne(acc / 4.0f);
            x_out[uint64_t(tb + sub) * kHidden + d] = v;
            if (s_x != nullptr) s_x[(tb + sub) * kChunkK + (d - col0)] = v;
        }
    }
}

// fitq2_q128_chunk's body for one row t of 128-column chunk c; `raw` = the lane's 4 BF16 (lane * 4 ..) of that row.
__device__ __forceinline__ void p33_q128_row(uint32_t rx, uint32_t ry, const uint32_t* __restrict__ sign_in,
                                             int8_t* __restrict__ a_i8, float* __restrict__ scale_blk,
                                             float* __restrict__ part_wsuma, uint32_t t, uint32_t c, uint32_t lane) {
    const float    inv_s128 = 1.0f / sqrtf(128.0f);
    const uint32_t sw       = sign_in[c * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
    float          v0 = bf_lo(rx), v1 = bf_hi(rx), v2 = bf_lo(ry), v3 = bf_hi(ry);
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
        const float b0 = __shfl_xor(v0, static_cast<int>(mask));
        const float b1 = __shfl_xor(v1, static_cast<int>(mask));
        const float b2 = __shfl_xor(v2, static_cast<int>(mask));
        const float b3 = __shfl_xor(v3, static_cast<int>(mask));
        v0 = hi ? (b0 - v0) : (v0 + b0);
        v1 = hi ? (b1 - v1) : (v1 + b1);
        v2 = hi ? (b2 - v2) : (v2 + b2);
        v3 = hi ? (b3 - v3) : (v3 + b3);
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
    int32_t     q0    = static_cast<int32_t>(rintf(v0 * s_inv));
    int32_t     q1    = static_cast<int32_t>(rintf(v1 * s_inv));
    int32_t     q2    = static_cast<int32_t>(rintf(v2 * s_inv));
    int32_t     q3    = static_cast<int32_t>(rintf(v3 * s_inv));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

    const uint32_t packed = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                            (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    reinterpret_cast<uint32_t*>(a_i8 + uint64_t(t) * kHidden + c * 128u)[lane] = packed;

    int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) {
        scale_blk[uint64_t(t) * 16u + c]  = sc;
        part_wsuma[uint64_t(t) * 16u + c] = sc * static_cast<float>(lsum);
    }
}

__device__ __forceinline__ void p33_q128_finalize(float* __restrict__ part_wsuma, float* __restrict__ wsuma_out, uint32_t m,
                                                  uint32_t tid) {
    if (tid < m) {
        uint32_t* const pw    = reinterpret_cast<uint32_t*>(part_wsuma + uint64_t(tid) * 16u);
        float           wsuma = 0.0f;
#pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
            wsuma += __uint_as_float(__hip_atomic_load(pw + c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        }
        wsuma_out[tid] = wsuma;
    }
}

// Relaxed agent ticket with self-reset; true for the `limit`-th arriver (tid 0 only).
__device__ __forceinline__ bool p33_ticket(uint32_t* ctr, uint32_t limit) {
    const uint32_t prev = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const bool     last = (prev + 1u == limit);
    if (last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return last;
}

// grid (16 | 64) x 512 (16 waves). kW16: WG = one 128-column chunk, x staged in LDS (4 KiB). !kW16: WG = 32 columns, the
// 4th arriver of chunk j runs the chunk's quantizer + router partial on x read back from L2.
template <bool kRouter, bool kW16>
__global__ __launch_bounds__(kUpT) void k_hc_up_fitq2_p33(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, const uint16_t* __restrict__ w_router,
    const uint16_t* __restrict__ gate_inp, float* __restrict__ lg, int32_t* __restrict__ ids, float* __restrict__ wts,
    float* __restrict__ sg, uint8_t* __restrict__ ws, uint32_t m, uint32_t topk, uint32_t renorm,
    uint32_t* __restrict__ d_counts, uint32_t* __restrict__ d_off, uint32_t* __restrict__ d_toff,
    uint32_t* __restrict__ d_sorted, uint32_t E, uint32_t tile, const uint32_t* __restrict__ sign_in, int8_t* __restrict__ a_i8,
    float* __restrict__ scale_blk_out, float* __restrict__ wsuma_out, uint8_t* __restrict__ qws) {
    constexpr uint32_t kColsPerWg = kW16 ? kChunkK : 32u;
    constexpr uint32_t kWgsChunk  = kChunkK / kColsPerWg;  // 1 | 4
    __shared__ __align__(16) uint16_t s_x[kW16 ? kMaxT * kChunkK : 8u];
    __shared__ uint32_t s_flag;

    const uint32_t b     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sub   = lane & 15u;
    const uint32_t half  = lane >> 4;
    const uint32_t j     = b / kWgsChunk;  // 128-column chunk
    const uint32_t l_idx = sub;
    const bool     tok_ok = l_idx < m;
    const uint32_t k_off  = j * kChunkK + half * 32u;

    // ---- every weight operand is issued up front ----
    uint4 wr[2][4];
    if constexpr (kRouter && kW16) {
        const uint16_t* wp = w_router + uint64_t(wid * 16u + l_idx) * kHidden + k_off;
#pragma unroll
        for (uint32_t g = 0u; g < 2u; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) wr[g][q] = *reinterpret_cast<const uint4*>(wp + g * 64u + q * 8u);
        }
    }
    if constexpr (kW16) {
        constexpr uint32_t kPairs = 4u;  // 4 passes x 16 waves x 2 columns = 128
        const uint32_t     col0   = b * kChunkK;
        uint4              wu[kPairs][4];
        float              wsv[kPairs];
#pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            const uint32_t d = col0 + p * 32u + wid * 2u + half;
            const int8_t*  wb = w_up_i8 + uint64_t(d) * kLowrank + sub * 16u;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                wu[p][s] = *reinterpret_cast<const uint4*>(wb + uint64_t(s) * kHidden * kLowrank);
            }
            wsv[p] = w_up_s[uint64_t(sub & 3u) * kHidden + d];
        }
#pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            const uint32_t d = col0 + p * 32u + wid * 2u + half;
            p33_up_column(hn, dws, x_out, s_x, wu[p][0], wu[p][1], wu[p][2], wu[p][3], wsv[p], m, d, col0, lane, sub);
        }
        p33_lds_barrier();  // s_x rows [0, m) complete
    } else {
        const uint32_t d  = b * 32u + wid * 2u + half;
        const int8_t*  wb = w_up_i8 + uint64_t(d) * kLowrank + sub * 16u;
        const uint4    w0 = *reinterpret_cast<const uint4*>(wb);
        const uint4    w1 = *reinterpret_cast<const uint4*>(wb + uint64_t(kHidden) * kLowrank);
        const uint4    w2 = *reinterpret_cast<const uint4*>(wb + 2ull * kHidden * kLowrank);
        const uint4    w3 = *reinterpret_cast<const uint4*>(wb + 3ull * kHidden * kLowrank);
        p33_up_column(hn, dws, x_out, nullptr, w0, w1, w2, w3, w_up_s[uint64_t(sub & 3u) * kHidden + d], m, d, 0u, lane,
                      sub);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        p33_lds_barrier();
        if (tid == 0u) {
            uint32_t* const ctr = kRouter ? reinterpret_cast<uint32_t*>(ws + kQ4HcRouterP28GroupOff) + j
                                          : reinterpret_cast<uint32_t*>(qws + kQ4HcQuantP30W2BlkOff) + j;
            s_flag = p33_ticket(ctr, kWgsChunk) ? 1u : 0u;
        }
        p33_lds_barrier();
        if (s_flag == 0u) return;  // WG-uniform
    }

    // ---- block-128 quantizer of chunk j: wave wid = row t ----
    float* const pwsuma = reinterpret_cast<float*>(qws + kQ4HcQuantP30W2WhtOff);
    if (wid < m) {
        uint32_t rx, ry;
        if constexpr (kW16) {
            const uint2 r = *reinterpret_cast<const uint2*>(&s_x[wid * kChunkK + lane * 4u]);
            rx            = r.x;
            ry            = r.y;
        } else {
            uint64_t* const xp  = reinterpret_cast<uint64_t*>(x_out + uint64_t(wid) * kHidden + j * 128u + lane * 4u);
            const uint64_t  raw = __hip_atomic_load(xp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            rx                  = static_cast<uint32_t>(raw);
            ry                  = static_cast<uint32_t>(raw >> 32);
        }
        p33_q128_row(rx, ry, sign_in, a_i8, scale_blk_out, pwsuma, wid, j, lane);
    }

    // ---- router partial of chunk j: wave wid = experts [16 wid, 16 wid + 16) ----
    if constexpr (kRouter) {
        float* const part = reinterpret_cast<float*>(ws + kQ4HcRouterP28PartOff);
        const uint4  z4   = make_uint4(0u, 0u, 0u, 0u);
        uint4        xv[2][4];
#pragma unroll
        for (uint32_t g = 0u; g < 2u; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                xv[g][q] = z4;
                if (tok_ok) {
                    if constexpr (kW16) {
                        xv[g][q] = *reinterpret_cast<const uint4*>(&s_x[l_idx * kChunkK + half * 32u + g * 64u + q * 8u]);
                    } else {
                        xv[g][q] = p33_ld_u4_agent(x_out + uint64_t(l_idx) * kHidden + k_off + g * 64u + q * 8u);
                    }
                }
            }
        }
        if constexpr (!kW16) {
            const uint16_t* wp = w_router + uint64_t(wid * 16u + l_idx) * kHidden + k_off;
#pragma unroll
            for (uint32_t g = 0u; g < 2u; ++g) {
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) wr[g][q] = *reinterpret_cast<const uint4*>(wp + g * 64u + q * 8u);
            }
        }
        p33_v8f32 acc = p33_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t g = 0u; g < 2u; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) acc = p33_wmma_bf16(wr[g][q], xv[g][q], acc);
        }
        if (tok_ok) {
            float* const dst = part + uint64_t(j) * kChunkPrt + uint64_t(l_idx) * kE + wid * 16u + half * 8u;
            *reinterpret_cast<float4*>(dst)      = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    p33_lds_barrier();
    if (tid == 0u) {
        uint32_t* const fin = kRouter ? reinterpret_cast<uint32_t*>(ws + kQ4HcRouterP28FinalOff)
                                      : reinterpret_cast<uint32_t*>(qws + kQ4HcQuantP30W2FinOff);
        s_flag = p33_ticket(fin, kChunks) ? 1u : 0u;
    }
    p33_lds_barrier();
    if (s_flag == 0u) return;

    p33_q128_finalize(pwsuma, wsuma_out, m, tid);

    if constexpr (kRouter) {
        __shared__ float    s_lg[kMaxT][kE];
        __shared__ int32_t  s_tk[kMaxP];
        __shared__ int32_t  s_id[kMaxP];
        __shared__ uint32_t s_lead[kMaxP];
        uint64_t* const part64 = reinterpret_cast<uint64_t*>(ws + kQ4HcRouterP28PartOff);
        if (tid < 256u) {
#pragma unroll 1
            for (uint32_t e = tid; e < m * (kE / 2u); e += 256u) {
                const uint32_t t    = e >> 7;
                const uint32_t c2   = e & 127u;
                const uint64_t base = uint64_t(t) * (kE / 2u) + c2;
                uint64_t       pv[kChunks];
#pragma unroll
                for (uint32_t i = 0u; i < kChunks; ++i) {
                    pv[i] = __hip_atomic_load(part64 + uint64_t(i) * (kChunkPrt / 2u) + base, __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT);
                }
                float plo[4], phi[4];
#pragma unroll
                for (uint32_t sp = 0u; sp < 4u; ++sp) {
                    float slo = __uint_as_float(static_cast<uint32_t>(pv[sp * 4u]));
                    float shi = __uint_as_float(static_cast<uint32_t>(pv[sp * 4u] >> 32));
#pragma unroll
                    for (uint32_t i = 1u; i < 4u; ++i) {
                        slo += __uint_as_float(static_cast<uint32_t>(pv[sp * 4u + i]));
                        shi += __uint_as_float(static_cast<uint32_t>(pv[sp * 4u + i] >> 32));
                    }
                    plo[sp] = slo;
                    phi[sp] = shi;
                }
                float lo = plo[0];
                float hi = phi[0];
#pragma unroll
                for (uint32_t sp = 1u; sp < 4u; ++sp) {
                    lo += plo[sp];
                    hi += phi[sp];
                }
                s_lg[t][2u * c2]                  = lo;
                s_lg[t][2u * c2 + 1u]             = hi;
                lg[uint64_t(t) * kE + 2u * c2]     = lo;
                lg[uint64_t(t) * kE + 2u * c2 + 1u] = hi;
            }
        }
        p33_lds_barrier();
        if (wid < 8u) {
#pragma unroll 1
            for (uint32_t tt = wid; tt < m; tt += 8u) {
                p33_tk_row(&s_lg[tt][0], ids, wts, tt, lane, topk, renorm, s_tk);
                if (sg != nullptr) p33_sg_row(x_out + uint64_t(tt) * kHidden, gate_inp, sg + tt, lane);
            }
        }
        if (d_counts == nullptr) return;
        p33_lds_barrier();
        p33_dedup_tail(s_tk, s_id, s_lead, m, topk, E, tile, d_counts, d_off, d_toff, d_sorted);
    }
}

// ---- down ----------------------------------------------------------------------------------------------------------
constexpr uint32_t kDownR      = 4u;    // W_down rows per WG
constexpr uint32_t kGrpTok     = 8u;    // max tokens per 8-wave group
constexpr uint32_t kGrpW       = 8u;    // waves per group (one "logical 256-thread row chain")
constexpr uint32_t kCoResident = 128u;  // 64 CUs x 2 WG

// grid (lowrank / 4 [+ hc]) x 512. Group g = wid >> 3 handles tokens [g * ng, min(m, (g + 1) * ng)), ng = ceil(m / 2).
// Per (row, token) the chain of k_hc_down_x_i8_wide_p18: logical thread tid & 255, dot16_i8 over k16 = 0, 1 (W_down) or
// dot8 over j = 0..3 (W_inj) from 0.0f, wave32_sum, ascending 8-wave merge, same epilogue.
__global__ __launch_bounds__(512) void k_hc_down_x_i8_p33(const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8,
                                                          const float* __restrict__ w_down_s,
                                                          const uint16_t* __restrict__ w_inj, float* __restrict__ dws,
                                                          float* __restrict__ inj, uint32_t num_tokens, uint32_t hc,
                                                          uint32_t lowrank) {
    __shared__ float s_part[2u][kGrpTok][kDownR][kGrpW];  // 2 KiB
    const uint32_t   nb      = lowrank / kDownR;
    const uint32_t   bx      = blockIdx.x;
    const bool       is_down = bx < nb;
    if (!is_down && (inj == nullptr || bx >= nb + hc)) return;  // block-uniform, before the barrier
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = (tid >> 5) & (kGrpW - 1u);
    const uint32_t grp   = tid >> 8;
    const uint32_t ltid  = tid & 255u;
    const uint32_t ng    = (num_tokens + 1u) >> 1;  // 1..8
    const uint32_t first = grp * ng;
    const uint32_t nt    = first < num_tokens ? ((num_tokens - first) < ng ? (num_tokens - first) : ng) : 0u;

    if (is_down) {
        uint4 wv[kDownR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kDownR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(bx * kDownR + q) * 8192u + k16 * 4096u +
                                                             ltid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* xb = hn + uint64_t(first + t) * 8192u + ltid * 16u;
            float        acc[kDownR];
#pragma unroll
            for (uint32_t q = 0u; q < kDownR; ++q) {
                acc[q] = 0.0f;
                p33_opaque(wv[q][0]);  // keep the int8 -> f32 unpack next to its dot (VGPR pressure)
                p33_opaque(wv[q][1]);
            }
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kDownR; ++q) acc[q] = p33_dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q]);
                p33_fence_compiler();
            }
#pragma unroll
            for (uint32_t q = 0u; q < kDownR; ++q) {
                const float a = wave32_sum(acc[q]);
                if (lane == 0u) s_part[grp][t][q][wave] = a;
            }
        }
    } else {
        const uint32_t ri = bx - nb;
        uint4          wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + (j * 256u + ltid) * 8u);
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* xb  = hn + uint64_t(first + t) * 8192u;
            float        acc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + ltid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                acc               = p33_dot8_bf(wq[j], a0, a1, acc);
            }
            const float a = wave32_sum(acc);
            if (lane == 0u) s_part[grp][t][0][wave] = a;
        }
    }
    p33_lds_barrier();
    if (tid < 2u * kGrpTok * kDownR) {  // one thread per (group, row slot, token slot)
        const uint32_t g  = tid / (kGrpTok * kDownR);
        const uint32_t r  = tid % (kGrpTok * kDownR);
        const uint32_t q  = r / kGrpTok;
        const uint32_t tt = r % kGrpTok;
        const uint32_t t  = g * ng + tt;
        if (tt < ng && t < num_tokens && (is_down || q == 0u)) {
            const float* sp  = &s_part[g][tt][q][0];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kGrpW; ++w) sum += sp[w];
            if (is_down) {
                const uint32_t row = bx * kDownR + q;
                dws[uint64_t(t) * lowrank + row] = p33_silu((sum * w_down_s[row]) / float(hc));
            } else {
                inj[uint64_t(t) * hc + (bx - nb)] = 2.0f * p33_sigmoid(sum / float(hc));
            }
        }
    }
}

// ---- host ----------------------------------------------------------------------------------------------------------
std::atomic<int>      g_up_override{-1};
std::atomic<int>      g_down_override{-1};
std::atomic<uint64_t> g_up_w16{0u};
std::atomic<uint64_t> g_up_w64{0u};
std::atomic<uint64_t> g_down{0u};

int up_mode() noexcept {
    const int ov = g_up_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_FITQ2_UP_P33");
        if (e == nullptr) return 0;
        const std::string_view v(e);
        return v == "0" ? 0 : (v == "16" ? 16 : (v == "64" ? 64 : (v == "1" ? 1 : 0)));
    }();
    return mode;
}

uint32_t w16_max_tokens() noexcept {
    static const uint32_t n = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_FITQ2_UP_P33_W16_MAXT");
        const long  v = e != nullptr ? std::strtol(e, nullptr, 10) : 2;
        return (v >= 1 && v <= long(kMaxT)) ? uint32_t(v) : 2u;
    }();
    return n;
}

bool down_on() noexcept {
    const int ov = g_down_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_DOWN_P33");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}

bool al(const void* p, uintptr_t a) noexcept { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }

template <bool kRouter>
bool launch_up(void* stream, const float* hn, const float* dws, const int8_t* w_up_i8, const float* w_up_s, uint16_t* x_out,
               const uint16_t* w_router, const uint16_t* gate_inp, float* lg, int32_t* ids, float* wts, float* sg, uint8_t* ws,
               uint32_t m, uint32_t topk, uint32_t renorm, uint32_t* d_counts, uint32_t* d_off, uint32_t* d_toff,
               uint32_t* d_sorted, uint32_t experts, uint32_t tile, const uint32_t* sign_in, int8_t* a_i8, float* scale_blk_out,
               float* wsuma_out, uint8_t* qws) noexcept {
    const int mode = up_mode();
    if (mode == 0 || m == 0u || m > kMaxT) return false;
    if (!al(hn, 16u) || !al(dws, 16u) || !al(w_up_i8, 16u) || !al(w_up_s, 4u) || !al(x_out, 16u) || !al(sign_in, 4u) ||
        !al(a_i8, 4u) || !al(scale_blk_out, 4u) || !al(wsuma_out, 4u) || !al(qws, 16u)) {
        return false;
    }
    const bool w16 = mode == 16 || (mode != 64 && m <= w16_max_tokens());
    const auto st  = static_cast<hipStream_t>(stream);
    const dim3 grid(w16 ? kChunks : kHidden / 32u);
    if (w16) {
        hipLaunchKernelGGL((k_hc_up_fitq2_p33<kRouter, true>), grid, dim3(kUpT), 0, st, hn, dws, w_up_i8, w_up_s, x_out,
                           w_router, gate_inp, lg, ids, wts, sg, ws, m, topk, renorm, d_counts, d_off, d_toff, d_sorted,
                           experts, tile, sign_in, a_i8, scale_blk_out, wsuma_out, qws);
        g_up_w16.fetch_add(1u, std::memory_order_relaxed);
    } else {
        hipLaunchKernelGGL((k_hc_up_fitq2_p33<kRouter, false>), grid, dim3(kUpT), 0, st, hn, dws, w_up_i8, w_up_s, x_out,
                           w_router, gate_inp, lg, ids, wts, sg, ws, m, topk, renorm, d_counts, d_off, d_toff, d_sorted,
                           experts, tile, sign_in, a_i8, scale_blk_out, wsuma_out, qws);
        g_up_w64.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
}

}  // namespace

bool launch_q4_hc_up_mix_quant_fitq2_p33(void* stream, const float* hn, const float* dws, const int8_t* w_up_i8,
                                         const float* w_up_s, uint16_t* x_out, const uint32_t* sign_in, int8_t* a_i8,
                                         float* scale_blk_out, float* wsuma_out, uint8_t* qws, uint32_t num_tokens) noexcept {
    return launch_up<false>(stream, hn, dws, w_up_i8, w_up_s, x_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, num_tokens, 0u, 0u, nullptr, nullptr, nullptr, nullptr, 0u, 0u, sign_in, a_i8,
                            scale_blk_out, wsuma_out, qws);
}

bool launch_q4_hc_up_mix_router_quant_fitq2_p33(void* stream, const float* hn, const float* dws, const int8_t* w_up_i8,
                                                const float* w_up_s, uint16_t* x_out, const uint16_t* w_router,
                                                const uint16_t* gate_inp, float* lg, int32_t* ids, float* wts, float* sg,
                                                uint8_t* ws, uint32_t num_tokens, uint32_t topk, uint32_t renorm,
                                                uint32_t* d_counts, uint32_t* d_off, uint32_t* d_toff, uint32_t* d_sorted,
                                                uint32_t experts, uint32_t tile, const uint32_t* sign_in, int8_t* a_i8,
                                                float* scale_blk_out, float* wsuma_out, uint8_t* qws) noexcept {
    if (experts != kE || topk == 0u || topk > 8u || uint64_t(num_tokens) * topk > kMaxP) return false;
    if (!al(w_router, 16u) || !al(lg, 4u) || !al(ids, 4u) || !al(wts, 4u) || !al(ws, 16u)) return false;
    if (sg != nullptr && !al(gate_inp, 16u)) return false;
    return launch_up<true>(stream, hn, dws, w_up_i8, w_up_s, x_out, w_router, gate_inp, lg, ids, wts, sg, ws, num_tokens, topk,
                           renorm, d_counts, d_off, d_toff, d_sorted, experts, tile, sign_in, a_i8, scale_blk_out, wsuma_out,
                           qws);
}

bool launch_q4_hc_down_x_i8_p33(void* stream, const float* hn, const int8_t* w_down_i8, const float* w_down_s,
                                const uint16_t* w_inj, float* dws, float* inj, uint32_t num_tokens, uint32_t hc,
                                uint32_t lowrank) noexcept {
    if (!down_on() || num_tokens < 2u || num_tokens > 2u * kGrpTok || hc != 4u) return false;
    if (lowrank == 0u || lowrank % kDownR != 0u) return false;
    if (!al(hn, 16u) || !al(w_down_i8, 16u) || !al(w_down_s, 4u) || !al(dws, 4u)) return false;
    if (inj != nullptr && !al(w_inj, 16u)) return false;
    const uint32_t wgs = lowrank / kDownR + (inj != nullptr ? hc : 0u);
    if (wgs > kCoResident) return false;
    hipLaunchKernelGGL(k_hc_down_x_i8_p33, dim3(wgs), dim3(512), 0, static_cast<hipStream_t>(stream), hn, w_down_i8, w_down_s,
                       w_inj, dws, inj, num_tokens, hc, lowrank);
    g_down.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

void qwen4_set_mhc_fitq2_up_p33_override_for_test(int mode) noexcept {
    g_up_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : (mode == 16 ? 16 : (mode == 64 ? 64 : 1))), std::memory_order_relaxed);
}
void qwen4_set_mhc_down_p33_override_for_test(int mode) noexcept {
    g_down_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
uint64_t qwen4_mhc_fitq2_up_p33_w16_launches_for_test() noexcept { return g_up_w16.load(std::memory_order_relaxed); }
uint64_t qwen4_mhc_fitq2_up_p33_w64_launches_for_test() noexcept { return g_up_w64.load(std::memory_order_relaxed); }
uint64_t qwen4_mhc_down_p33_launches_for_test() noexcept { return g_down.load(std::memory_order_relaxed); }
void     qwen4_reset_mhc_fitq2_p33_launches_for_test() noexcept {
    g_up_w16.store(0u, std::memory_order_relaxed);
    g_up_w64.store(0u, std::memory_order_relaxed);
    g_down.store(0u, std::memory_order_relaxed);
}

}  // namespace magneto::qwen4
