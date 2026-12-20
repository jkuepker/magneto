// models/nemochonk/kernels/nemochonk_mqa_wmma.hip -- NemoChonk DSA MQA prefill on BF16 WMMA (gfx1201 wave32).
// Fast-math TU (`*_wmma*.hip`). Contract and numerics: nemochonk_mqa_wmma.hpp.
//
//   k_nc_mqa_dense_wmma<FP8>  : grid (ceil(T / 16) [+ stall padding], Hq / 8), block 512 = 16 waves
//                               (wave = local Q head x 128-dim output half)
//   k_nc_mqa_sparse_wmma<FP8> : grid (T [+ stall padding], Hq / 8),             block 256 = 8 waves
//
// Operand layout (gfx12 wave32 16x16x16): A lane l = row l & 15, K elements 8 (l >> 4) .. +8; B lane l = column l & 15,
// same K elements; accumulator lane l = column l & 15, rows 8 (l >> 4) .. +8. Both kernels compute S^T = K Q^T
// (A = K tile rows = keys, B = Q rows = query columns), so the accumulator lane owns ONE query column and the keys
// 8 hh + e (+16): exactly the B-operand layout of O^T += V^T P^T (A = V^T rows = d). The FP32 P is split (hi, lo) and
// applied as two WMMAs against the exact BF16 V^T fragment.
//
// Dense barrier schedule per 32-key tile (s_kv.k / s_kv.vt share a union; s_row / s_ks / s_vs = key tables):
//   [stage K: read s_row] B1 [S^T: read k; softmax: read s_row, s_ks, s_vs] B2 [stage V^T: read s_row, write vt] B3
//   [O^T: read vt; write the next tile's s_row / s_ks / s_vs] B4
// Sparse barrier schedule per tile (key tables double-buffered by tile parity, separate K / V^T buffers):
//   [stage K, V^T: read s_row[b]] B1 [partial S^T -> s_part] B2 [write tables b ^ 1; softmax: read s_part, tables b;
//   O^T: read vt] B3
// Fast-math guards: masked scores use the finite sentinel kNeg = -1e30 and probabilities are SELECTED (sv > kNegHalf),
// never multiplied by a mask; exp arguments are <= 0 (s - m_new, m_run - m_new); 1 / l only when l > 0. Invalid keys
// (beyond the causal limit, unmapped pages, -1 / out-of-range topk entries) are zero rows in the K / V tiles.

#include "nemochonk_mqa_wmma.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace magneto::nemochonk {
namespace {

using kernels::bf_pack2;
using kernels::f2bf_rne;

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kHd       = kNcMqaWmmaHeadDim;    // 256
constexpr uint32_t kHG       = kNcMqaWmmaHeadGroup;  // 8 heads per block
constexpr uint32_t kBQ       = kNcMqaWmmaBQ;         // 16 query tokens (dense)
constexpr uint32_t kBK       = kNcMqaWmmaBK;         // 32 keys per tile
constexpr uint32_t kThreads  = 256u;  // sparse kernel: 8 waves
constexpr uint32_t kDThreads = 512u;  // dense kernel: 16 waves = 8 heads x 2 output-dim halves
constexpr uint32_t kKStride  = kHd + 8u;  // bf16 elements per K row in LDS (528 B)
constexpr uint32_t kVStride  = kBK + 8u;  // bf16 elements per V^T row in LDS (80 B)
constexpr uint32_t kNoRow    = 0xFFFFFFFFu;
constexpr float    kNeg      = -1.0e30f;  // finite "minus infinity"
constexpr float    kNegHalf  = -1.0e29f;
constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;
constexpr uint64_t kMaxGridY = 65535u;
static_assert(kDThreads / 32u == 2u * kHG, "dense: one wave per (local Q head, 128-dim output half)");
static_assert(kHd == 4u * 64u && kHd == (kThreads / 32u) * 32u && kBK == 32u,
              "sparse: 4 x 64-dim S^T slices x 2 key halves = 8 waves; O^T 32 dims per wave");

__device__ __forceinline__ void mqa_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Register-pressure fence (no instruction): blocks IR-level memory-op motion and machine scheduling across it.
__device__ __forceinline__ void reg_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_sched_barrier(0);
#endif
    asm volatile("" ::: "memory");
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

__device__ __forceinline__ v8bf16 u4_bf(uint4 u) { return __builtin_bit_cast(v8bf16, u); }

struct HL {
    v8bf16 hi;
    v8bf16 lo;
};

// hi = RNE_bf16(x), lo = RNE_bf16(x - hi); the conversion is integer bit math so fast-math cannot fold x - hi.
__device__ __forceinline__ HL split_hl(const float* x) {
    uint32_t hp[4];
    uint32_t lp[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float    x0 = x[2u * p], x1 = x[2u * p + 1u];
        const uint32_t h0 = f2bf_rne(x0), h1 = f2bf_rne(x1);
        hp[p]             = h0 | (h1 << 16);
        lp[p]             = bf_pack2(x0 - __uint_as_float(h0 << 16), x1 - __uint_as_float(h1 << 16));
    }
    HL r;
    r.hi = __builtin_bit_cast(v8bf16, make_uint4(hp[0], hp[1], hp[2], hp[3]));
    r.lo = __builtin_bit_cast(v8bf16, make_uint4(lp[0], lp[1], lp[2], lp[3]));
    return r;
}

// c += a * (b.hi + b.lo): exact BF16 A (V^T), FP32 P^T as a (hi, lo) B pair.
__device__ __forceinline__ v8f32 wmma2_b(v8f32 c, v8bf16 a, const HL& b) {
    c = wmma_bf16(a, b.hi, c);
    return wmma_bf16(a, b.lo, c);
}

// ---- FP8 E4M3FN -> BF16 (exact: every E4M3FN value is a BF16 value) ----------------------------------------------------
[[maybe_unused]] __device__ __forceinline__ float fp8_sw(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return __uint_as_float(0x7FC00000u);
    if (e == 0u) {
        const float v = static_cast<float>(m) * (1.0f / 512.0f);
        return s != 0u ? -v : v;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void fp8x4(uint32_t w, float* f) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    typedef float v2f __attribute__((ext_vector_type(2)));
    const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    f[0] = lo[0];
    f[1] = lo[1];
    f[2] = hi[0];
    f[3] = hi[1];
#else
    f[0] = fp8_sw(w & 0xFFu);
    f[1] = fp8_sw((w >> 8) & 0xFFu);
    f[2] = fp8_sw((w >> 16) & 0xFFu);
    f[3] = fp8_sw(w >> 24);
#endif
}

// The F32 decode of an E4M3 byte has 16 zero low bits, so the BF16 pattern is its high half (exact).
__device__ __forceinline__ uint4 fp8x8_to_bf16x8(uint2 u) {
    float f[8];
    fp8x4(u.x, f);
    fp8x4(u.y, f + 4);
    uint32_t r[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        r[p] = (__float_as_uint(f[2u * p]) >> 16) | (__float_as_uint(f[2u * p + 1u]) & 0xFFFF0000u);
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}

// 8 elements [c * 8, c * 8 + 8) of cache row `row` as 8 BF16 (zero row when row == kNoRow).
template <bool kFp8>
__device__ __forceinline__ uint4 kv_load8(const void* __restrict__ slab, uint32_t row, uint32_t c) {
    if (row == kNoRow) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kFp8) {
        const uint8_t* p = static_cast<const uint8_t*>(slab) + uint64_t(row) * kHd + c * 8u;
        return fp8x8_to_bf16x8(*reinterpret_cast<const uint2*>(p));
    } else {
        const uint16_t* p = static_cast<const uint16_t*>(slab) + uint64_t(row) * kHd + c * 8u;
        return *reinterpret_cast<const uint4*>(p);
    }
}

// Physical cache row of logical position `pos` of slot `slot` (kNoRow if the page entry is invalid).
__device__ __forceinline__ uint32_t kv_row(const int32_t* __restrict__ page_table, uint32_t maxp, uint32_t slot,
                                           uint32_t pos, uint32_t ptok, uint32_t num_pages) {
    const uint32_t lp = pos / ptok;
    if (lp >= maxp) return kNoRow;
    const int32_t pg = page_table[uint64_t(slot) * maxp + lp];
    if (pg < 0 || uint32_t(pg) >= num_pages) return kNoRow;
    return uint32_t(pg) * ptok + (pos - lp * ptok);
}

// Online-softmax step on one 32-key tile for this lane's query column (keys 8 hh + e and 16 + 8 hh + e). `sv` holds the
// scaled scores (kNeg when masked). Rescales o_acc, updates m_run / l_part, returns P' (= p, times v_scale for FP8) as two
// (hi, lo) B fragments.
template <uint32_t kNT>
__device__ __forceinline__ void softmax_tile(float (&sv)[16], const float* vsc, uint32_t hh, float& m_run, float& l_part,
                                             v8f32 (&o_acc)[kNT], HL& pb0, HL& pb1) {
    float mt = sv[0];
#pragma unroll
    for (uint32_t i = 1u; i < 16u; ++i) mt = fmaxf(mt, sv[i]);
    mt                = fmaxf(mt, __shfl_xor(mt, 16, 32));
    const float m_new = fmaxf(m_run, mt);
    const float corr  = expf(m_run - m_new);
    float       psum  = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float p = (sv[i] > kNegHalf) ? expf(sv[i] - m_new) : 0.0f;
        psum += p;
        const uint32_t krel = (i < 8u) ? (hh * 8u + i) : (16u + hh * 8u + (i - 8u));
        sv[i]               = (vsc != nullptr) ? p * vsc[krel] : p;
    }
    l_part = l_part * corr + psum;
    m_run  = m_new;
#pragma unroll
    for (uint32_t dt = 0u; dt < kNT; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
    }
    pb0 = split_hl(sv);
    pb1 = split_hl(sv + 8);
}

union DenseKv {
    uint16_t k[kBK * kKStride];   // K tile [32][264]
    uint16_t vt[kHd * kVStride];  // V^T tile [256][40]
};

// =====================================================================================================================
// Dense prefill: 16 token rows x 8 heads per block, one shared K / V^T tile load per 32 keys.
// 16 waves: wave w = (head hw = w >> 1, output half dh = w & 1). Both waves of a head compute the same S^T and softmax
// (identical instructions on identical data -> bit-identical P, m, l) and each accumulates O^T for its 128 output dims
// only: o_acc[8] = 64 VGPRs (was o_acc[16] = 128 + hoisted Q / K fragments -> spills). The S^T k-steps run as a rolled
// loop of 4-step groups (<= 4 Q + 8 K fragments in flight).
// =====================================================================================================================
template <bool kFp8>
__global__ __launch_bounds__(kDThreads, 1) void k_nc_mqa_dense_wmma(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    uint16_t* __restrict__ out, uint32_t T, uint32_t maxp, uint32_t ptok, uint32_t Hq, uint32_t topk,
    float attn_scale, uint32_t num_pages, uint32_t num_slots) {
    __shared__ __attribute__((aligned(16))) DenseKv s_kv;
    __shared__ uint32_t s_row[kBK];
    __shared__ float    s_ks[kBK];
    __shared__ float    s_vs[kBK];

    const uint32_t tq0 = blockIdx.x * kBQ;
    if (tq0 >= T) return;  // block-uniform stall-avoidance padding, before any barrier

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y * kHG + (w >> 1);
    const uint32_t dbase = (w & 1u) * (kHd / 2u);  // this wave's output dims [dbase, dbase + 128)
    const uint32_t qr   = lane & 15u;  // query row of this lane's S^T / O^T column
    const uint32_t hh   = lane >> 4;

    const uint32_t t    = tq0 + qr;
    const bool     in   = t < T;
    const int32_t  pos  = in ? tok_pos[t] : -1;
    const int32_t  sl   = in ? tok_slot[t] : -1;
    const bool     live = pos >= 0 && sl >= 0 && uint32_t(sl) < num_slots;
    const bool     sprs = live && topk_pos != nullptr && uint32_t(pos) + 1u > topk;
    const bool     elig = live && !sprs;

    // Padding rows: zeros (this wave's head and output half; lane half hh writes d in [dbase + 64 hh, +64)).
    if (in && !live) {
        uint4* dst = reinterpret_cast<uint4*>(out + (uint64_t(t) * Hq + h) * kHd + dbase + hh * 64u);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) dst[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    const uint32_t elig_mask = static_cast<uint32_t>(__ballot(elig)) & 0xFFFFu;
    uint32_t       done      = 0u;
    while ((elig_mask & ~done) != 0u) {  // block-uniform: every wave derives the same masks from the same rows
        const uint32_t r0    = uint32_t(__builtin_ctz(elig_mask & ~done));
        const int32_t  gslot = __shfl(sl, static_cast<int>(r0), 32);
        const bool     ing   = elig && sl == gslot;
        const uint32_t grp   = static_cast<uint32_t>(__ballot(ing)) & 0xFFFFu;
        int32_t        kmax  = ing ? pos : -1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kmax = max(kmax, __shfl_xor(kmax, off, 32));
        const int32_t   pos_q = ing ? pos : -1;
        const uint16_t* qrow  = q + (uint64_t(ing ? t : tq0) * Hq + h) * kHd;

        v8f32 o_acc[8];
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
        }
        float m_run  = kNeg;
        float l_part = 0.0f;

        auto key_tables = [&](int32_t kb) {
            if (tid < kBK) {
                const int32_t  key = kb + int32_t(tid);
                const uint32_t row = (key <= kmax) ? kv_row(page_table, maxp, uint32_t(gslot), uint32_t(key), ptok,
                                                            num_pages)
                                                   : kNoRow;
                s_row[tid] = row;
                if constexpr (kFp8) {
                    s_ks[tid] = (row != kNoRow) ? k_scale[row] : 0.0f;
                    s_vs[tid] = (row != kNoRow) ? v_scale[row] : 0.0f;
                }
            }
        };
        key_tables(0);
        mqa_lds_barrier();

        for (int32_t k0 = 0; k0 <= kmax; k0 += int32_t(kBK)) {
            // ---- stage K [32][256] (row-major, invalid keys = zero rows) ----
#pragma unroll 1
            for (uint32_t idx = tid; idx < kBK * (kHd / 8u); idx += kDThreads) {
                const uint32_t r = idx >> 5, c = idx & 31u;
                *reinterpret_cast<uint4*>(&s_kv.k[r * kKStride + c * 8u]) = kv_load8<kFp8>(k_slab, s_row[r], c);
            }
            mqa_lds_barrier();  // B1

            // ---- S^T = K Q^T (two 16-key sub-tiles), exact BF16 products ----
            v8f32 s0, s1;
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = 0.0f;
                s1[v] = 0.0f;
            }
#pragma unroll 1
            for (uint32_t kg = 0u; kg < kHd / 64u; ++kg) {  // 4 groups of 4 k-steps (rolled: bounds the fragments in flight)
#pragma unroll
                for (uint32_t kq = 0u; kq < 4u; ++kq) {
                    const uint32_t d0 = kg * 64u + kq * 16u + hh * 8u;
                    const uint4    qu = ing ? *reinterpret_cast<const uint4*>(qrow + d0) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4    ka = *reinterpret_cast<const uint4*>(&s_kv.k[qr * kKStride + d0]);
                    const uint4    kb = *reinterpret_cast<const uint4*>(&s_kv.k[(16u + qr) * kKStride + d0]);
                    s0                = wmma_bf16(u4_bf(ka), u4_bf(qu), s0);
                    s1                = wmma_bf16(u4_bf(kb), u4_bf(qu), s1);
                }
            }

            // ---- masked online softmax (causal per query row; unmapped keys masked) ----
            float sv[16];
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t kr0 = hh * 8u + v, kr1 = 16u + hh * 8u + v;
                const bool     ok0 = (k0 + int32_t(kr0) <= pos_q) && s_row[kr0] != kNoRow;
                const bool     ok1 = (k0 + int32_t(kr1) <= pos_q) && s_row[kr1] != kNoRow;
                const float    c0  = kFp8 ? s_ks[kr0] * attn_scale : attn_scale;
                const float    c1  = kFp8 ? s_ks[kr1] * attn_scale : attn_scale;
                sv[v]              = ok0 ? s0[v] * c0 : kNeg;
                sv[8u + v]         = ok1 ? s1[v] * c1 : kNeg;
            }
            HL pb0, pb1;
            softmax_tile<8u>(sv, kFp8 ? s_vs : nullptr, hh, m_run, l_part, o_acc, pb0, pb1);
            mqa_lds_barrier();  // B2: every wave is done reading s_kv.k

            // ---- stage V^T [256][32] (lane = key) into the same LDS ----
#pragma unroll 1
            for (uint32_t idx = tid; idx < kBK * (kHd / 8u); idx += kDThreads) {
                const uint32_t r = idx & 31u, c = idx >> 5;
                const uint4    u = kv_load8<kFp8>(v_slab, s_row[r], c);
                const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    s_kv.vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
                }
            }
            mqa_lds_barrier();  // B3

            // ---- O^T += V^T P^T over this wave's 8 output tiles (one P split pair live; <= 2 V^T tiles in flight) ----
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d  = dbase + dt * 16u + qr;
                const uint4    va = *reinterpret_cast<const uint4*>(&s_kv.vt[d * kVStride + hh * 8u]);
                const uint4    vb = *reinterpret_cast<const uint4*>(&s_kv.vt[d * kVStride + 16u + hh * 8u]);
                o_acc[dt]         = wmma2_b(o_acc[dt], u4_bf(va), pb0);
                o_acc[dt]         = wmma2_b(o_acc[dt], u4_bf(vb), pb1);
                if (dt & 1u) reg_fence();
            }
            if (k0 + int32_t(kBK) <= kmax) key_tables(k0 + int32_t(kBK));  // all table readers are past B3
            mqa_lds_barrier();  // B4: vt reads done before the next K stage; next tables visible
        }

        // ---- epilogue: out[t, h, :] = O / l (rows without any valid key -> 0) ----
        const float l = l_part + __shfl_xor(l_part, 16, 32);  // wave-uniform shuffle
        if (ing) {
            const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            uint16_t*   dst = out + (uint64_t(t) * Hq + h) * kHd;
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d0 = dbase + dt * 16u + hh * 8u;
                float          o[8];
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) o[v] = o_acc[dt][v] * inv;
                *reinterpret_cast<uint4*>(dst + d0) =
                    make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
            }
        }
        done |= grp;
    }
}

// =====================================================================================================================
// Sparse prefill: one token x 8 heads per block (heads = rows 0..7 of a 16-row tile), 32 gathered keys per tile.
// Waves: sub = w >> 2 (keys 0..15 | 16..31) x wg = w & 3 (64-dim slice of q . k) for S^T; all 8 waves split O^T over d
// (32 dims / wave). Every wave reduces the 4 slices of S^T in the same fixed order -> identical softmax in every wave.
// =====================================================================================================================
template <bool kFp8>
__global__ __launch_bounds__(kThreads) void k_nc_mqa_sparse_wmma(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    uint16_t* __restrict__ out, uint32_t T, uint32_t maxp, uint32_t ptok, uint32_t Hq, uint32_t topk,
    float attn_scale, uint32_t num_pages, uint32_t num_slots) {
    __shared__ __attribute__((aligned(16))) uint16_t s_k[kBK * kKStride];
    __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHd * kVStride];
    __shared__ float    s_part[2][4][kHG][16];
    __shared__ uint32_t s_row[2][kBK];
    __shared__ float    s_ks[2][kBK];
    __shared__ float    s_vs[2][kBK];

    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const int32_t pos = tok_pos[t];
    const int32_t sl  = tok_slot[t];
    if (pos < 0 || sl < 0 || uint32_t(sl) >= num_slots) return;  // padding: zeroed by the dense kernel
    if (uint32_t(pos) + 1u <= topk) return;                       // dense token: handled by the dense kernel

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t sub  = w >> 2;
    const uint32_t wg   = w & 3u;
    const uint32_t qr   = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const bool     q_in = qr < kHG;
    const uint32_t h0   = blockIdx.y * kHG;

    uint4           q_reg[4];
    const uint16_t* qbase = q + (uint64_t(t) * Hq + h0 + (q_in ? qr : 0u)) * kHd + wg * 64u;
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        q_reg[ks] = q_in ? *reinterpret_cast<const uint4*>(qbase + ks * 16u + hh * 8u) : make_uint4(0u, 0u, 0u, 0u);
    }

    v8f32 o_acc[2];
#pragma unroll
    for (uint32_t dl = 0u; dl < 2u; ++dl) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dl][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;

    const int32_t* tk     = topk_pos + uint64_t(t) * topk;
    auto           tables = [&](uint32_t k0, uint32_t b) {
        if (tid < kBK) {
            const uint32_t idx = k0 + tid;
            uint32_t       row = kNoRow;
            if (idx < topk) {
                const int32_t jj = tk[idx];
                if (jj >= 0 && jj <= pos) row = kv_row(page_table, maxp, uint32_t(sl), uint32_t(jj), ptok, num_pages);
            }
            s_row[b][tid] = row;
            if constexpr (kFp8) {
                s_ks[b][tid] = (row != kNoRow) ? k_scale[row] : 0.0f;
                s_vs[b][tid] = (row != kNoRow) ? v_scale[row] : 0.0f;
            }
        }
    };
    tables(0u, 0u);
    mqa_lds_barrier();

    const uint32_t ntiles = (topk + kBK - 1u) / kBK;
    for (uint32_t it = 0u; it < ntiles; ++it) {
        const uint32_t b = it & 1u;
#pragma unroll 1
        for (uint32_t idx = tid; idx < kBK * (kHd / 8u); idx += kThreads) {
            const uint32_t r = idx >> 5, c = idx & 31u;
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + c * 8u]) = kv_load8<kFp8>(k_slab, s_row[b][r], c);
        }
#pragma unroll 1
        for (uint32_t idx = tid; idx < kBK * (kHd / 8u); idx += kThreads) {
            const uint32_t r = idx & 31u, c = idx >> 5;
            const uint4    u = kv_load8<kFp8>(v_slab, s_row[b][r], c);
            const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s_vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
            }
        }
        mqa_lds_barrier();  // B1

        v8f32 s_acc;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) s_acc[v] = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint4 ka =
                *reinterpret_cast<const uint4*>(&s_k[(sub * 16u + qr) * kKStride + wg * 64u + ks * 16u + hh * 8u]);
            s_acc = wmma_bf16(u4_bf(ka), u4_bf(q_reg[ks]), s_acc);
        }
        if (q_in) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) s_part[sub][wg][qr][hh * 8u + v] = s_acc[v];
        }
        mqa_lds_barrier();  // B2

        if (it + 1u < ntiles) tables((it + 1u) * kBK, b ^ 1u);  // readers of tables b ^ 1 (tile it - 1) are past B3

        float sv[16];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t kr0 = hh * 8u + v, kr1 = 16u + hh * 8u + v;
            float          sum0 = 0.0f, sum1 = 0.0f;
            if (q_in) {
                sum0 = s_part[0][0][qr][kr0] + s_part[0][1][qr][kr0] + s_part[0][2][qr][kr0] + s_part[0][3][qr][kr0];
                sum1 = s_part[1][0][qr][kr0] + s_part[1][1][qr][kr0] + s_part[1][2][qr][kr0] + s_part[1][3][qr][kr0];
            }
            const bool  ok0 = q_in && s_row[b][kr0] != kNoRow;
            const bool  ok1 = q_in && s_row[b][kr1] != kNoRow;
            const float c0  = kFp8 ? s_ks[b][kr0] * attn_scale : attn_scale;
            const float c1  = kFp8 ? s_ks[b][kr1] * attn_scale : attn_scale;
            sv[v]           = ok0 ? sum0 * c0 : kNeg;
            sv[8u + v]      = ok1 ? sum1 * c1 : kNeg;
        }
        HL pb0, pb1;
        softmax_tile<2u>(sv, kFp8 ? s_vs[b] : nullptr, hh, m_run, l_part, o_acc, pb0, pb1);
#pragma unroll
        for (uint32_t dl = 0u; dl < 2u; ++dl) {
            const uint32_t d  = (w * 2u + dl) * 16u + qr;
            const uint4    va = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + hh * 8u]);
            const uint4    vb = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + 16u + hh * 8u]);
            o_acc[dl]         = wmma2_b(o_acc[dl], u4_bf(va), pb0);
            o_acc[dl]         = wmma2_b(o_acc[dl], u4_bf(vb), pb1);
        }
        mqa_lds_barrier();  // B3: s_k / s_vt / s_part reads done; next tables visible
    }

    const float l = l_part + __shfl_xor(l_part, 16, 32);
    if (!q_in) return;
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint16_t*   dst = out + (uint64_t(t) * Hq + h0 + qr) * kHd;
#pragma unroll
    for (uint32_t dl = 0u; dl < 2u; ++dl) {
        const uint32_t d0 = (w * 2u + dl) * 16u + hh * 8u;
        float          o[8];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o[v] = o_acc[dl][v] * inv;
        *reinterpret_cast<uint4*>(dst + d0) =
            make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
    }
}

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status mqa_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

constexpr const char* kFn = "launch_dsa_mqa_prefill_wmma";

Status mqa_bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, std::string(kFn) + ": " + msg); }

bool mqa_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }

bool mqa_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

uint32_t mqa_num_slots(const DeviceView& pt, uint32_t maxp) {
    if (!pt.valid() || maxp == 0u) return 0u;
    const uint64_t n = pt.size / (uint64_t(maxp) * 4u);
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

// Pages covered by a slab (elem_bytes per element) and, for FP8, by its per-row scale view. Rows (num_pages * ptok)
// are kept below 2^32 so a row index fits the kernels' uint32 tables.
uint32_t mqa_num_pages(const DeviceView& slab, const DeviceView* scale, uint32_t ptok, uint64_t elem_bytes) {
    if (!slab.valid() || ptok == 0u) return 0u;
    uint64_t n = slab.size / (uint64_t(ptok) * kHd * elem_bytes);
    if (scale != nullptr) n = std::min<uint64_t>(n, scale->valid() ? scale->size / (uint64_t(ptok) * 4u) : 0u);
    n = std::min<uint64_t>(n, (0xFFFFFFFEull) / ptok);
    return static_cast<uint32_t>(n);
}

template <bool kFp8>
Status mqa_launch(hipStream_t st, bool sparse, uint32_t T, uint32_t Hq, const DeviceView& q, const DeviceView& k,
                  const DeviceView& v, const DeviceView& ks, const DeviceView& vs, const DeviceView& pt,
                  const DeviceView& slot, const DeviceView& pos, const DeviceView& tk, const DeviceView& out,
                  uint32_t maxp, uint32_t ptok, uint32_t topk, float scale, uint32_t num_pages, uint32_t num_slots) {
    const uint32_t gy = Hq / kHG;
    const auto*    qp = static_cast<const uint16_t*>(q.dev_ptr);
    const auto*    kp = k.dev_ptr;
    const auto*    vp = v.dev_ptr;
    const auto*    ksp = kFp8 ? static_cast<const float*>(ks.dev_ptr) : nullptr;
    const auto*    vsp = kFp8 ? static_cast<const float*>(vs.dev_ptr) : nullptr;
    const auto*    ptp = static_cast<const int32_t*>(pt.dev_ptr);
    const auto*    slp = static_cast<const int32_t*>(slot.dev_ptr);
    const auto*    psp = static_cast<const int32_t*>(pos.dev_ptr);
    const auto*    tkp = sparse ? static_cast<const int32_t*>(tk.dev_ptr) : nullptr;
    auto*          op  = static_cast<uint16_t*>(out.dev_ptr);

    const uint32_t gxd = kernels::avoid_2048_wave_stall((T + kBQ - 1u) / kBQ, gy, kDThreads);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_mqa_dense_wmma<kFp8>), dim3(gxd, gy), dim3(kDThreads), 0, st, qp, kp, vp, ksp,
                       vsp, ptp, slp, psp, tkp, op, T, maxp, ptok, Hq, topk, scale, num_pages, num_slots);
    Status s = mqa_hip(hipGetLastError(), "launch_dsa_mqa_prefill_wmma(dense)");
    if (!s.ok() || !sparse) return s;
    const uint32_t gxs = kernels::avoid_2048_wave_stall(T, gy, kThreads);
    if (uint64_t(gxs) > kMaxGridX) return mqa_bad("sparse grid too large");
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_mqa_sparse_wmma<kFp8>), dim3(gxs, gy), dim3(kThreads), 0, st, qp, kp, vp, ksp,
                       vsp, ptp, slp, psp, tkp, op, T, maxp, ptok, Hq, topk, scale, num_pages, num_slots);
    return mqa_hip(hipGetLastError(), "launch_dsa_mqa_prefill_wmma(sparse)");
}

} // namespace

Status launch_dsa_mqa_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView k_slab, DeviceView v_slab,
                                   DeviceView page_table_i32, DeviceView tok_slot_i32, DeviceView tok_pos_i32,
                                   DeviceView topk_pos_i32, DeviceView out_bf16, uint32_t num_tokens,
                                   uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                                   uint32_t kv_head_dim, uint32_t topk, float attn_scale, DeviceView k_scale_f32,
                                   DeviceView v_scale_f32) {
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid();
    if (fp8 && (!k_scale_f32.valid() || !v_scale_f32.valid())) return mqa_bad("FP8 KV needs both K and V scales");
    if (num_tokens == 0u) return Status::Ok();
    if (!dsa_mqa_prefill_wmma_supported(num_q_heads_local, kv_head_dim)) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(kFn) + ": requires kv_head_dim == 256 and num_q_heads_local % 8 == 0");
    }
    if (max_pages_per_slot == 0u || page_tokens == 0u) return mqa_bad("max_pages_per_slot, page_tokens must be > 0");
    if (uint64_t(num_tokens) + kBQ > kMaxGridX || uint64_t(num_q_heads_local / kHG) > kMaxGridY) {
        return mqa_bad("num_tokens / num_q_heads_local too large");
    }
    const uint64_t T      = num_tokens;
    const uint64_t qbytes = T * num_q_heads_local * kv_head_dim * 2u;
    if (!mqa_holds(q_bf16, qbytes) || !mqa_holds(out_bf16, qbytes) || !mqa_holds(tok_slot_i32, T * 4u) ||
        !mqa_holds(tok_pos_i32, T * 4u)) {
        return mqa_bad("views too small");
    }
    const bool sparse = topk_pos_i32.valid();
    if (sparse) {
        if (topk == 0u) return mqa_bad("topk must be > 0 when topk_pos_i32 is given");
        if (topk_pos_i32.size < T * topk * 4u || !mqa_aligned(topk_pos_i32, 4u)) return mqa_bad("topk_pos_i32 too small");
    }
    const uint32_t num_slots = mqa_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages =
        fp8 ? std::min(mqa_num_pages(k_slab, &k_scale_f32, page_tokens, 1u), mqa_num_pages(v_slab, &v_scale_f32, page_tokens, 1u))
            : std::min(mqa_num_pages(k_slab, nullptr, page_tokens, 2u), mqa_num_pages(v_slab, nullptr, page_tokens, 2u));
    if (num_slots == 0u || num_pages == 0u) return mqa_bad("page table / slabs smaller than one slot / page");
    const uintptr_t kv_al = fp8 ? 8u : 16u;
    if (!mqa_aligned(q_bf16, 16u) || !mqa_aligned(out_bf16, 16u) || !mqa_aligned(k_slab, kv_al) ||
        !mqa_aligned(v_slab, kv_al) || !mqa_aligned(page_table_i32, 4u) || !mqa_aligned(tok_slot_i32, 4u) ||
        !mqa_aligned(tok_pos_i32, 4u) || (fp8 && (!mqa_aligned(k_scale_f32, 4u) || !mqa_aligned(v_scale_f32, 4u)))) {
        return mqa_bad("alignment (q / out 16 B, k/v 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }
    const hipStream_t st = static_cast<hipStream_t>(stream.native_handle());
    if (fp8) {
        return mqa_launch<true>(st, sparse, num_tokens, num_q_heads_local, q_bf16, k_slab, v_slab, k_scale_f32,
                                v_scale_f32, page_table_i32, tok_slot_i32, tok_pos_i32, topk_pos_i32, out_bf16,
                                max_pages_per_slot, page_tokens, topk, attn_scale, num_pages, num_slots);
    }
    return mqa_launch<false>(st, sparse, num_tokens, num_q_heads_local, q_bf16, k_slab, v_slab, k_scale_f32, v_scale_f32,
                             page_table_i32, tok_slot_i32, tok_pos_i32, topk_pos_i32, out_bf16, max_pages_per_slot,
                             page_tokens, topk, attn_scale, num_pages, num_slots);
}

} // namespace magneto::nemochonk
