// models/qwen4/kernels/qwen4_gdn_wmma.hip — Qwen4 GDN chunk-64 WY prefill (Class F; fast-math TU: `*_wmma*.hip`).
//
//   k_gdn_chunk_prep : pass 1, grid (chunk slots, nv), 256 thr, one chunk per block:
//                        L = -beta_i (k_i . k_j) e^{G_i - G_j} (j < i), P = (q_i . k_j) e^{G_i - G_j} (j <= i)   [exact FP32 SIMT]
//                        A = (I - L)^-1                              [FP32 SIMT, one thread per column, registers]
//                        W = A (beta e^G k),  U = A (beta v)          [WMMA]       -> workspace W, U, P (F32)
//   k_gdn_chunk_scan : pass 2, grid (nv * 8, seq slots), 256 thr: a block owns S[:, 16 v columns] (F32, LDS) and
//                      sweeps the chunks of its sequence:
//                        v' = U - W S,  o = e^G (Q S) + P v',  S = S e^{G_last} + (k e^{G_last - G})^T v'
//                      All matmuls are WMMA; the state S, gates, A, and every accumulation stay FP32.
//
// Numerics: every FP32 WMMA operand x is split into (hi, lo) BF16 (hi = RNE(x), lo = RNE(x - hi)) and a product
// a * b is accumulated as ah*bh + ah*bl + al*bh (`v_wmma_f32_16x16x16_bf16`, FP32 accumulation): relative operand
// error ~2^-16, so the kernel pair stays within the rel_l2 gates against the exact recurrent step.
//
// Operand layout (gfx12 wave32 16x16x16): A lane l = row l & 15, K elements 8 (l >> 4) .. +8; B lane l = column
// l & 15, same K elements; accumulator lane l = column l & 15, rows 8 (l >> 4) .. +8.
//
// Masking rules (the workspace is NOT initialized past what pass 1 writes): fragments are zero-filled by SELECT
// (never multiply-by-zero) for rows >= n; WMMA is only skipped on wave-uniform conditions, stores are masked per lane.
// Zero spills: every v8f32 array is fully unrolled with compile-time indices; barriers are LDS-only.

#include "qwen4_gdn_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf_pack2;
using kernels::f2bf_rne;

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kD        = detail::gdn::kHeadDim;  // 128
constexpr uint32_t kC        = detail::gdn::kChunk;    // 64
constexpr uint32_t kKS       = kD + 4u;                // padded F32 row stride of a [64][128] LDS tile (528 B)
constexpr uint32_t kAS       = kC + 4u;                // padded F32 row stride of the [64][64] A / L tile (272 B)
constexpr uint32_t kScanV    = 16u;                    // v columns per scan block
constexpr uint32_t kScanTile = kD / kScanV;            // 8 v tiles per head

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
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

struct HL {
    v8bf16 hi;
    v8bf16 lo;
};

// hi = RNE_bf16(x), lo = RNE_bf16(x - hi); the conversion is integer bit math so fast-math cannot fold x - hi.
__device__ __forceinline__ HL split_hl(v8f32 x) {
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

// c += a * b with (hi, lo) operands: ah*bh + ah*bl + al*bh.
__device__ __forceinline__ v8f32 wmma3(v8f32 c, const HL& a, const HL& b) {
    c = wmma_bf16(a.hi, b.hi, c);
    c = wmma_bf16(a.hi, b.lo, c);
    return wmma_bf16(a.lo, b.hi, c);
}

__device__ __forceinline__ v8f32 zero8() {
    v8f32 r;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) r[e] = 0.0f;
    return r;
}

// 8 consecutive F32 (16 B aligned) -> fragment registers.
__device__ __forceinline__ v8f32 load8(const float* p) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v8f32        r;
    r[0] = a.x;
    r[1] = a.y;
    r[2] = a.z;
    r[3] = a.w;
    r[4] = b.x;
    r[5] = b.y;
    r[6] = b.z;
    r[7] = b.w;
    return r;
}

// [T, nv] scalar index and [T, nv, 128] row base of chunk-relative row i (chunk starts at token tc).
__device__ __forceinline__ uint64_t ri(uint32_t tc, uint32_t i, uint32_t nv, uint32_t h) {
    return uint64_t(tc + i) * nv + h;
}
__device__ __forceinline__ uint64_t rb(uint32_t tc, uint32_t i, uint32_t nv, uint32_t h) {
    return ri(tc, i, nv, h) * kD;
}

// A linear chunk index g enumerates the chunks of all sequences in order (sequence s has ceil(len_s / 64) chunks);
// the grid is a fixed upper bound and blocks past the device-side total exit immediately (HipGraph-safe).
__device__ __forceinline__ bool locate_chunk(const int32_t* __restrict__ cu, uint32_t num_seqs, uint32_t g,
                                             uint32_t& c0, uint32_t& n) {
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  t0  = cu[s];
        const int32_t  t1  = cu[s + 1u];
        const uint32_t len = t1 > t0 ? static_cast<uint32_t>(t1 - t0) : 0u;
        const uint32_t cs  = (len + kC - 1u) / kC;
        if (g < acc + cs) {
            const uint32_t off = (g - acc) * kC;
            c0 = static_cast<uint32_t>(t0) + off;
            n  = (len - off) < kC ? (len - off) : kC;
            return true;
        }
        acc += cs;
    }
    return false;
}

// Gs[i] = inclusive cumulative log decay of the chunk (serial ascending; 0 past n); Bs[i] = beta (skipped if
// Bs == nullptr). Ends with a barrier (Gs / Bs visible to the whole block).
__device__ __forceinline__ void chunk_gates(const float* __restrict__ g, const float* __restrict__ beta, float* Gs,
                                            float* Bs, uint32_t tc, uint32_t n, uint32_t nv, uint32_t h,
                                            uint32_t tid) {
    if (tid < kC) {
        Gs[tid] = tid < n ? g[ri(tc, tid, nv, h)] : 0.0f;
        if (Bs != nullptr) Bs[tid] = tid < n ? beta[ri(tc, tid, nv, h)] : 0.0f;
    }
    q4_lds_barrier();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) {
            acc += Gs[i];
            Gs[i] = acc;
        }
    }
    q4_lds_barrier();
}

// Stage rows [0, n) of a [T, nv, 128] F32 tensor chunk into a padded [64][kKS] LDS tile (rows >= n zeroed).
__device__ __forceinline__ void stage_rows(const float* __restrict__ src, float* dst, uint32_t tc, uint32_t n,
                                           uint32_t nv, uint32_t h, uint32_t tid) {
    for (uint32_t idx = tid; idx < kC * (kD / 4u); idx += 256u) {
        const uint32_t i = idx >> 5, d4 = idx & 31u;
        float4         val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n) val = *reinterpret_cast<const float4*>(src + rb(tc, i, nv, h) + d4 * 4u);
        *reinterpret_cast<float4*>(dst + i * kKS + d4 * 4u) = val;
    }
}

// out[i][16 w + (l & 15)] = sum_j A[i][j] sc[j] X[j][16 w + (l & 15)] for the chunk rows i < n (X = Ks tile, rows >= n
// are zero; A is lower triangular so the k-step ks only feeds row tiles ti >= ks). Wave w owns d-tile w.
__device__ __forceinline__ void apply_A(const float* __restrict__ Am, const float* __restrict__ Ks,
                                        const float* __restrict__ sc, float* __restrict__ out, uint32_t tc,
                                        uint32_t n, uint32_t nv, uint32_t h, uint32_t w, uint32_t lane) {
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t dc  = w * 16u + r16;
    v8f32          acc[4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) acc[ti] = zero8();
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        if (ks * 16u < n) {  // wave-uniform
            v8f32 bv;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t j = ks * 16u + hh * 8u + e;
                bv[e]            = sc[j] * Ks[j * kKS + dc];
            }
            const HL bh = split_hl(bv);
#pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti >= ks && ti * 16u < n) {
                    const HL ah = split_hl(load8(Am + (ti * 16u + r16) * kAS + ks * 16u + hh * 8u));
                    acc[ti]     = wmma3(acc[ti], ah, bh);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t i = ti * 16u + hh * 8u + v;
            if (i < n) out[rb(tc, i, nv, h) + dc] = acc[ti][v];
        }
    }
}

// grid (chunk slots, nv), block 256 (8 waves). LDS ~52 KB.
__global__ __launch_bounds__(256) void k_gdn_chunk_prep(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ v, const float* __restrict__ beta,
                                                        const float* __restrict__ g,
                                                        const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                        uint32_t nv, float* __restrict__ Wout, float* __restrict__ Uout,
                                                        float* __restrict__ Pout) {
    __shared__ __attribute__((aligned(16))) float Ks[kC * kKS];  // K (then V) tile, padded rows
    __shared__ __attribute__((aligned(16))) float Am[kC * kAS];  // L -> A = (I - L)^-1 (lower triangular, rest 0)
    __shared__ float Ls[3u * 256u];                              // saved off-diagonal L blocks: L_{2,1}, L_{3,1}, L_{3,2}
    __shared__ float Ts[3u * 256u];                              // temporary block products for 16x16 inversion
    __shared__ float Gs[kC];
    __shared__ float Bs[kC];
    __shared__ float Cs[kC];  // beta * exp(G)

    uint32_t tc = 0u, n = 0u;
    if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;  // uniform over the block
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;

    stage_rows(k, Ks, tc, n, nv, h, tid);
    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // barrier inside: Ks, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;
    for (uint32_t idx = tid; idx < kC * kAS; idx += 256u) Am[idx] = 0.0f;
    q4_lds_barrier();

    // (1) L_raw = K K^T and P_raw = Q K^T in EXACT FP32 (4x4 register tiles, ascending-d fmaf chain): the (I - L)^-1
    //     amplifies any error in L, so L must not carry WMMA quantization. 16x16 threads, thread (ty, tx) owns
    //     rows 4 ty..4 ty + 3 x cols 4 tx..4 tx + 3; tiles strictly above the diagonal (tx > ty) are never used.
    {
        const uint32_t ty = tid >> 4, tx = tid & 15u;
        const uint32_t i0 = ty * 4u, j0 = tx * 4u;
        if (tx <= ty && i0 < n) {
            float accL[4][4], accP[4][4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    accL[a][b] = 0.0f;
                    accP[a][b] = 0.0f;
                }
            }
            for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                float4 ak[4], aq[4], bk[4];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) {
                    ak[a] = *reinterpret_cast<const float4*>(Ks + (i0 + a) * kKS + d4 * 4u);
                    aq[a] = (i0 + a < n) ? *reinterpret_cast<const float4*>(q + rb(tc, i0 + a, nv, h) + d4 * 4u)
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    bk[a] = *reinterpret_cast<const float4*>(Ks + (j0 + a) * kKS + d4 * 4u);
                }
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        accL[a][b] = fmaf(ak[a].x, bk[b].x, accL[a][b]);
                        accL[a][b] = fmaf(ak[a].y, bk[b].y, accL[a][b]);
                        accL[a][b] = fmaf(ak[a].z, bk[b].z, accL[a][b]);
                        accL[a][b] = fmaf(ak[a].w, bk[b].w, accL[a][b]);
                        accP[a][b] = fmaf(aq[a].x, bk[b].x, accP[a][b]);
                        accP[a][b] = fmaf(aq[a].y, bk[b].y, accP[a][b]);
                        accP[a][b] = fmaf(aq[a].z, bk[b].z, accP[a][b]);
                        accP[a][b] = fmaf(aq[a].w, bk[b].w, accP[a][b]);
                    }
                }
            }
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
                const uint32_t i = i0 + a;
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const uint32_t j  = j0 + b;
                    const float    ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);
                    if (i < n && j < i) Am[i * kAS + j] = -(Bs[i] * accL[a][b]) * ex;
                    if (i < n) Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? accP[a][b] * ex : 0.0f;
                }
            }
        } else if (tx > ty && i0 < n) {
            // Upper triangle of Pout: k_gdn_chunk_scan loads full 16x16 diagonal tiles and the workspace is NaN-poisoned.
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
                if (i0 + a < n) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) Pout[ri(tc, i0 + a, nv, h) * kC + j0 + b] = 0.0f;
                }
            }
        }
    }
    q4_lds_barrier();  // L complete in Am

    // (2) A = (I - L)^-1 via 4x4 block (16x16) triangular solve (35 barriers instead of 124, parallel off-diag GEMMs):
    //     Stage 2.0: waves 0..3 invert the four diagonal 16x16 blocks A_{b,b} in parallel.
    for (uint32_t i = 2u; i < 16u; ++i) {
        float      nv0 = 0.0f;
        const bool on  = (w < 4u) && (lane < i);
        if (on) {
            const uint32_t b  = w * 16u;
            const uint32_t r  = b + i;
            const uint32_t c  = b + lane;
            float          a  = Am[r * kAS + c];
            for (uint32_t k = lane + 1u; k < i; ++k) {
                a = fmaf(Am[r * kAS + (b + k)], Am[(b + k) * kAS + c], a);
            }
            nv0 = a;
        }
        q4_lds_barrier();
        if (on) Am[(w * 16u + i) * kAS + (w * 16u + lane)] = nv0;
        q4_lds_barrier();
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;
    // Save L_{2,1}, L_{3,1}, L_{3,2} before Step 2a overwrites (2,1) and (3,2).
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        Ls[0u * 256u + tid] = Am[(32u + br) * kAS + (16u + bc)];  // L_{2,1}
        Ls[1u * 256u + tid] = Am[(48u + br) * kAS + (16u + bc)];  // L_{3,1}
        Ls[2u * 256u + tid] = Am[(48u + br) * kAS + (32u + bc)];  // L_{3,2}
    }
    q4_lds_barrier();

    // Off-diagonal solve helpers: C[br, bc] = sum_k X[br, k] * Y[k, bc].
    auto mul_blk_am = [&](uint32_t px, uint32_t qx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        float s = 0.0f;
        const uint32_t r = px * 16u + br, cx = qx * 16u, ry = py * 16u, c = qy * 16u + bc;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) s = fmaf(Am[r * kAS + (cx + k)], Am[(ry + k) * kAS + c], s);
        return s;
    };
    auto mul_ls_am = [&](uint32_t l_idx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        float s = 0.0f;
        const uint32_t ry = py * 16u, c = qy * 16u + bc;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) s = fmaf(Ls[l_idx * 256u + br * 16u + k], Am[(ry + k) * kAS + c], s);
        return s;
    };
    auto mul_am_ts = [&](uint32_t px, uint32_t qx, uint32_t t_idx, uint32_t br, uint32_t bc) {
        float s = 0.0f;
        const uint32_t r = px * 16u + br, cx = qx * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) s = fmaf(Am[r * kAS + (cx + k)], Ts[t_idx * 256u + k * 16u + bc], s);
        return s;
    };

    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        // Step 2a: (1,0), (2,1), (3,2)
        if (n > 16u) Ts[0u * 256u + tid] = mul_blk_am(1u, 0u, 0u, 0u, br, bc);
        if (n > 32u) Ts[1u * 256u + tid] = mul_blk_am(2u, 1u, 1u, 1u, br, bc);
        if (n > 48u) Ts[2u * 256u + tid] = mul_blk_am(3u, 2u, 2u, 2u, br, bc);
        q4_lds_barrier();
        if (16u + br < n) Am[(16u + br) * kAS + (0u + bc)]  = mul_am_ts(1u, 1u, 0u, br, bc);
        if (32u + br < n) Am[(32u + br) * kAS + (16u + bc)] = mul_am_ts(2u, 2u, 1u, br, bc);
        if (48u + br < n) Am[(48u + br) * kAS + (32u + bc)] = mul_am_ts(3u, 3u, 2u, br, bc);
        q4_lds_barrier();

        // Step 2b: (2,0), (3,1)
        if (n > 32u) Ts[0u * 256u + tid] = mul_blk_am(2u, 0u, 0u, 0u, br, bc) + mul_ls_am(0u, 1u, 0u, br, bc);
        if (n > 48u) Ts[1u * 256u + tid] = mul_blk_am(3u, 1u, 1u, 1u, br, bc) + mul_ls_am(2u, 2u, 1u, br, bc);
        q4_lds_barrier();
        if (32u + br < n) Am[(32u + br) * kAS + (0u + bc)]  = mul_am_ts(2u, 2u, 0u, br, bc);
        if (48u + br < n) Am[(48u + br) * kAS + (16u + bc)] = mul_am_ts(3u, 3u, 1u, br, bc);
        q4_lds_barrier();

        // Step 2c: (3,0)
        if (n > 48u) {
            Ts[0u * 256u + tid] = mul_blk_am(3u, 0u, 0u, 0u, br, bc) + mul_ls_am(1u, 1u, 0u, br, bc) +
                                  mul_ls_am(2u, 2u, 0u, br, bc);
        }
        q4_lds_barrier();
        if (48u + br < n) Am[(48u + br) * kAS + (0u + bc)] = mul_am_ts(3u, 3u, 0u, br, bc);
        q4_lds_barrier();
    }

    // (3) W[i] = sum_{j <= i} A[i][j] (beta_j e^{G_j} k_j)
    apply_A(Am, Ks, Cs, Wout, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // everyone is done reading K

    // (4) U[i] = sum_{j <= i} A[i][j] (beta_j v_j): the K tile is reused for V.
    stage_rows(v, Ks, tc, n, nv, h, tid);
    q4_lds_barrier();
    apply_A(Am, Ks, Bs, Uout, tc, n, nv, h, w, lane);
}

// grid (nv * 8 [+ 1 padding block], seq slots), block 256 (8 waves). LDS ~21 KB: S[:, 16 cols] stays resident.
__global__ __launch_bounds__(256) void k_gdn_chunk_scan(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ g, const float* __restrict__ Win,
                                                        const float* __restrict__ Uin, const float* __restrict__ Pin,
                                                        float* state, uint64_t rec_f32,
                                                        const int32_t* __restrict__ cu_seqlens,
                                                        const int32_t* __restrict__ seq_in,
                                                        const int32_t* __restrict__ tok_out, uint16_t* __restrict__ o,
                                                        uint32_t num_seqs, uint32_t nv) {
    __shared__ __attribute__((aligned(16))) float Ss[kD * kScanV];  // S[:, v tile], [d][16]
    __shared__ __attribute__((aligned(16))) float Up[kC * kScanV];  // v' = U - W S, rows >= n are 0
    __shared__ __attribute__((aligned(16))) float Red[2u * 4u * 32u * 8u];  // split-K partials of (W S, Q S)
    __shared__ float Gs[kC];
    __shared__ float Es[kC];   // exp(G_last - G_i), 0 for i >= n
    __shared__ float EGs[kC];  // exp(G_i), 0 for i >= n

    const uint32_t h = blockIdx.x >> 3;  // kScanTile == 8
    if (h >= nv) return;  // block-uniform: padding block added by the launcher to dodge the 2048-wave stall
    const uint32_t s = blockIdx.y;
    if (s >= num_seqs) return;  // uniform
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const uint32_t mt   = w & 3u;  // row tile of the (W S, Q S, P v') products
    const uint32_t kh   = w >> 2;  // K half of the split-K products
    const uint32_t v0   = (blockIdx.x % kScanTile) * kScanV;
    const int32_t  t0   = cu_seqlens[s];
    const int32_t  t1   = cu_seqlens[s + 1u];
    const int32_t  rin  = seq_in[s];
    const uint64_t hoff = uint64_t(h) * kD * kD;

    for (uint32_t idx = tid; idx < kD * kScanV; idx += 256u) {
        const uint32_t d = idx >> 4, c = idx & 15u;
        Ss[idx] = rin >= 0 ? state[uint64_t(rin) * rec_f32 + hoff + uint64_t(d) * kD + v0 + c] : 0.0f;
    }

    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n  = static_cast<uint32_t>((t1 - c0) < static_cast<int32_t>(kC) ? (t1 - c0) : static_cast<int32_t>(kC));
        const uint32_t tc = static_cast<uint32_t>(c0);

        q4_lds_barrier();  // previous chunk is done with Gs / Es / EGs / Up / Red / Ss (and the Ss init is visible)
        chunk_gates(g, nullptr, Gs, nullptr, tc, n, nv, h, tid);  // barrier inside: Gs visible
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }

        // (a) split-K partials of W S and Q S for row tile mt (K half kh): both share the S fragments.
        v8f32 accw = zero8(), accq = zero8();
        if (mt * 16u < n) {  // wave-uniform
            const uint32_t i  = mt * 16u + r16;
            const bool     ok = i < n;
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t d0 = (kh * 4u + kk) * 16u + hh * 8u;
                v8f32          sv;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) sv[e] = Ss[(d0 + e) * kScanV + r16];
                const HL sb = split_hl(sv);
                v8f32    wv = zero8(), qv = zero8();
                if (ok) {
                    wv = load8(Win + rb(tc, i, nv, h) + d0);
                    qv = load8(q + rb(tc, i, nv, h) + d0);
                }
                accw = wmma3(accw, split_hl(wv), sb);
                accq = wmma3(accq, split_hl(qv), sb);
            }
        }
        if (kh == 1u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                Red[((0u * 4u + mt) * 32u + lane) * 8u + e] = accw[e];
                Red[((1u * 4u + mt) * 32u + lane) * 8u + e] = accq[e];
            }
        }
        q4_lds_barrier();
        if (kh == 0u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                accw[e] += Red[((0u * 4u + mt) * 32u + lane) * 8u + e];
                accq[e] += Red[((1u * 4u + mt) * 32u + lane) * 8u + e];
                const uint32_t i = mt * 16u + hh * 8u + e;
                Up[i * kScanV + r16] = i < n ? Uin[rb(tc, i, nv, h) + v0 + r16] - accw[e] : 0.0f;
            }
        }
        q4_lds_barrier();  // Up complete

        // (b) o = e^G (Q S) + P v'   (waves 0..3; P is lower triangular, so k-tiles ks <= mt)
        if (kh == 0u) {
            v8f32 oa;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) oa[e] = accq[e] * EGs[mt * 16u + hh * 8u + e];
            if (mt * 16u < n) {  // wave-uniform
                const uint32_t i  = mt * 16u + r16;
                const bool     ok = i < n;
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (ks <= mt && ks * 16u < n) {
                        v8f32 pv = zero8();
                        if (ok) pv = load8(Pin + ri(tc, i, nv, h) * kC + ks * 16u + hh * 8u);
                        v8f32 uv;
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) uv[e] = Up[(ks * 16u + hh * 8u + e) * kScanV + r16];
                        oa = wmma3(oa, split_hl(pv), split_hl(uv));
                    }
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                if (i < n) o[rb(tc, i, nv, h) + v0 + r16] = f2bf_rne(oa[e]);
            }
        }

        // (c) S[16 w + .., :] = S e^{G_last} + sum_i (k_i e^{G_last - G_i}) (x) v'_i   (wave w owns d-tile w; nobody
        // reads S any more in this chunk, so the in-place update is race-free)
        {
            const float e_last = expf(g_last);
            v8f32       sacc;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = Ss[(w * 16u + hh * 8u + e) * kScanV + r16] * e_last;
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    v8f32 kv, uv;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t i = ks * 16u + hh * 8u + e;
                        float          x = 0.0f;
                        if (i < n) x = k[rb(tc, i, nv, h) + w * 16u + r16] * Es[i];
                        kv[e] = x;
                        uv[e] = Up[i * kScanV + r16];
                    }
                    sacc = wmma3(sacc, split_hl(kv), split_hl(uv));
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) Ss[(w * 16u + hh * 8u + e) * kScanV + r16] = sacc[e];
        }
    }

    q4_lds_barrier();  // the final S was written by different lanes than the ones that store it
    if (t1 > t0) {
        const int32_t ro = tok_out[t1 - 1];
        if (ro >= 0) {
            for (uint32_t idx = tid; idx < kD * kScanV; idx += 256u) {
                const uint32_t d = idx >> 4, c = idx & 15u;
                state[uint64_t(ro) * rec_f32 + hoff + uint64_t(d) * kD + v0 + c] = Ss[idx];
            }
        }
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

} // namespace

Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                  const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                  const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out,
                                  const DeviceView& workspace) {
    namespace gd = detail::gdn;
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = gd::check_dims(dims);
    if (!s.ok()) return s;
    s = gd::check_batch(batch);
    if (!s.ok()) return s;
    s = gd::check_qkvbg(batch, dims, q, k, v, beta, g);
    if (!s.ok()) return s;
    const uint32_t nv = dims.num_v_heads;
    s = gd::check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!gd::fits(o_out, uint64_t(batch.num_tokens) * dims.v_dim() * 2u)) return gd::bad("o_out too small");
    if (!gd::fits(workspace, gdn_chunk64_workspace_bytes(batch.num_tokens, dims)) || !gd::aligned16(workspace)) {
        return gd::bad("chunk64 workspace too small / unaligned");
    }
    const uint64_t T  = batch.num_tokens;
    auto*          W  = static_cast<float*>(workspace.dev_ptr);
    float*         U  = W + T * nv * kD;
    float*         P  = U + T * nv * kD;
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const auto*    cu = static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr);

    // Upper bound on the chunk count of ANY partition of T tokens into num_seqs sequences; extra blocks exit on device.
    const uint32_t max_chunks = (batch.num_tokens + kC - 1u) / kC + batch.num_seqs;
    const uint32_t gx         = detail::moe_grid_avoid_stall(nv, max_chunks, 8u);
    hipLaunchKernelGGL(k_gdn_chunk_prep, dim3(gx, nv), dim3(256), 0, st, static_cast<const float*>(q.dev_ptr),
                       static_cast<const float*>(k.dev_ptr), static_cast<const float*>(v.dev_ptr),
                       static_cast<const float*>(beta.dev_ptr), static_cast<const float*>(g.dev_ptr), cu,
                       batch.num_seqs, nv, W, U, P);
    s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(prep)");
    if (!s.ok()) return s;
    // Waves per grid.y row must not be a multiple of 2048 (TP=1: 32*8 blocks * 8 waves = 2048): add one padding
    // block (h == nv) that exits at the top of the kernel.
    uint32_t gx2 = nv * kScanTile;
    if (((uint64_t(gx2) * 8u) & 2047u) == 0u) ++gx2;
    const uint32_t gy = detail::moe_grid_avoid_stall(gx2, batch.num_seqs, 8u);
    hipLaunchKernelGGL(k_gdn_chunk_scan, dim3(gx2, gy), dim3(256), 0, st,
                       static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                       static_cast<const float*>(g.dev_ptr), static_cast<const float*>(W),
                       static_cast<const float*>(U), static_cast<const float*>(P),
                       static_cast<float*>(state.base.dev_ptr), state.stride_bytes / 4u, cu,
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr),
                       static_cast<uint16_t*>(o_out.dev_ptr), batch.num_seqs, nv);
    return hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(scan)");
}

} // namespace magneto::qwen4
