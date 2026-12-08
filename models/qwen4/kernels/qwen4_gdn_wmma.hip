// models/qwen4/kernels/qwen4_gdn_wmma.hip — Qwen4 GDN chunk-64 WY prefill (Class F; fast-math TU: `*_wmma*.hip`).
//
//   k_gdn_chunk_prep : pass 1, grid (chunk slots, nv), 256 thr, one chunk per block:
//                        L = -beta_i (k_i . k_j) e^{G_i - G_j} (j < i), P = (q_i . k_j) e^{G_i - G_j} (j <= i)
//                          [k_gdn_chunk_prep_opt defaults to exact FP32 L (4x4 register tiles) + BF16-WMMA P
//                           (MAGNETO_Q4_GDN_PREP_WMMA_P=0: exact FP32 for both; MAGNETO_Q4_GDN_PREP_WMMA_LP=1:
//                           experimental wmma3 L / P) -- (I - L)^-1 amplifies L error, so L is never quantized;
//                           re-run the G0-Q chunk-vs-recurrent gate with each setting]
//                        A = (I - L)^-1                              [FP32 SIMT, one thread per column, registers]
//                        W = A (beta e^G k),  U = A (beta v)          [WMMA]       -> workspace W, U, P (F32)
//   k_gdn_chunk_scan : pass 2, grid (nv * 8, seq slots), 256 thr: a block owns S[:, 16 v columns] (F32, registers;
//                      its (hi, lo) BF16 split is published transposed in LDS each chunk) and sweeps the chunks of its
//                      sequence:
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
#include <cstdlib>
#include <string>
#include <string_view>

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
// When kSwizzle == true, float4 columns d4 are XOR-swizzled by (row >> 2) & 7 to eliminate 8-way LDS bank conflicts.
template <bool kSwizzle = false>
__device__ __forceinline__ void stage_rows(const float* __restrict__ src, float* dst, uint32_t tc, uint32_t n,
                                           uint32_t nv, uint32_t h, uint32_t tid) {
    for (uint32_t idx = tid; idx < kC * (kD / 4u); idx += 256u) {
        const uint32_t i       = idx >> 5, d4 = idx & 31u;
        const uint32_t d4_phys = kSwizzle ? (d4 ^ ((i >> 2) & 7u)) : d4;
        float4         val     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n) val = *reinterpret_cast<const float4*>(src + rb(tc, i, nv, h) + d4 * 4u);
        *reinterpret_cast<float4*>(dst + i * kKS + d4_phys * 4u) = val;
    }
}

// out[i][16 w + (l & 15)] = sum_j A[i][j] sc[j] X[j][16 w + (l & 15)] for the chunk rows i < n (X = Ks tile, rows >= n
// are zero; A is lower triangular so the k-step ks only feeds row tiles ti >= ks). Wave w owns d-tile w.
template <bool kSwizzle = false>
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
                const uint32_t j   = ks * 16u + hh * 8u + e;
                const uint32_t col = kSwizzle ? ((((dc >> 2) ^ ((j >> 2) & 7u)) << 2) | (dc & 3u)) : dc;
                bv[e]              = sc[j] * Ks[j * kKS + col];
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

__device__ __forceinline__ void q4_wave_lds_wait() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

// One lane's 8 consecutive F32 K elements d = 4 * d4a .. 4 * d4a + 7 of row `row` of a swizzled [64][kKS] tile
// (stage_rows<true>: float4 column d4 lives at d4 ^ ((row >> 2) & 7); d4a is even so d4a / d4a + 1 are a swizzle pair)
// as a (hi, lo) BF16 WMMA fragment.
__device__ __forceinline__ HL frag_hl_swz(const float* __restrict__ tile, uint32_t row, uint32_t d4a) {
    const uint32_t sw = (row >> 2) & 7u;
    const float*   p  = tile + row * kKS;
    const float4   a  = *reinterpret_cast<const float4*>(p + ((d4a ^ sw) * 4u));
    const float4   b  = *reinterpret_cast<const float4*>(p + (((d4a + 1u) ^ sw) * 4u));
    v8f32          x;
    x[0] = a.x;
    x[1] = a.y;
    x[2] = a.z;
    x[3] = a.w;
    x[4] = b.x;
    x[5] = b.y;
    x[6] = b.z;
    x[7] = b.w;
    return split_hl(x);
}

// One lane's 8 consecutive F32 elements (see frag_hl_swz) rounded RNE to a single BF16 WMMA fragment.
__device__ __forceinline__ v8bf16 frag_bf_swz(const float* __restrict__ tile, uint32_t row, uint32_t d4a) {
    const uint32_t sw = (row >> 2) & 7u;
    const float*   p  = tile + row * kKS;
    const float4   a  = *reinterpret_cast<const float4*>(p + ((d4a ^ sw) * 4u));
    const float4   b  = *reinterpret_cast<const float4*>(p + (((d4a + 1u) ^ sw) * 4u));
    return __builtin_bit_cast(v8bf16, make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y),
                                                 bf_pack2(b.z, b.w)));
}

// Balanced 256-thread k_gdn_chunk_prep (Step 1 selectable by kMode):
//   kMode == 2 (MAGNETO_Q4_GDN_PREP_WMMA_P, default): L_raw = K K^T stays 100% exact FP32 (4x4 register micro-tiles,
//     the d range split in two halves d = 0..63 / 64..127 across a lane pair that exchange partial sums with one xor-1
//     shuffle; the 16 diagonal 4x4 blocks run 6 exact dots over all d on threads 240..255; zero Q traffic there), while
//     P_raw = Q K^T runs on BF16 WMMA (v_wmma_f32_16x16x16_bf16, FP32 accumulation) over ONLY the 10 lower-triangular
//     16x16 tiles (compact table entry e -> (ti, tj <= ti); wave w owns entries w and w + 8). Q is loaded from global
//     memory exactly once, rounded to BF16 into PrepScratch::Qb (17,408 B, aliasing the inverse scratch; dead before
//     Am is zeroed); K fragments are rounded from the swizzled F32 Ks tile.
//   kMode == 0: exact FP32 ascending-d fmaf for L_raw / P_raw.
//     - Q is staged into LDS in two 64-dim halves (aliasing Am/Ls/Ts) with bank-conflict-free (row >> 2) & 7 swizzle.
//     - All 256 threads compute 2x4 lower-triangular tiles (240 off-diag + 16 diag-bottom) in lockstep ascending-d
//       fmaf; Wave 0 handles the 48 diag-top pairs (16x3) in 2 dots/lane across all 32 lanes.
//   kMode == 1 (MAGNETO_Q4_GDN_PREP_WMMA_LP=1): L_raw = K K^T and P_raw = Q K^T on WMMA with the (hi, lo) BF16 3-term product (wmma3,
//     ah*bh + ah*bl + al*bh, FP32 accumulation; ~2^-16 relative operand error, NOT bit-equal to the FP32 path).
//     The 16 (ti, tj) 16x16 tiles of the 4x4 tile grid are enumerated as slot = 4 ti + tj; wave w owns slots w and
//     w + 8 (10 lower-triangular tiles -> <= 2 matmul tiles per wave; the 6 tiles above the diagonal only store
//     zeros). Fragments are split on the fly: K from the swizzled F32 Ks tile in LDS, Q straight from global memory
//     (rows >= n zero-filled by SELECT), so no extra LDS, no Q staging and no extra barrier is needed, and nothing
//     in PrepScratch is clobbered before Step 2. Step 1 writes EVERY Am element (L below the diagonal, 1.0 on the
//     diagonal of rows < n, 0 elsewhere) and every Pout column of rows < n (0 above the diagonal).
//   - Stage 2.0 (16x16 diagonal inversion) uses wave-local s_wait_dscnt 0 (1 barrier instead of 28).
template <uint32_t kMode>
__global__ __launch_bounds__(256) void k_gdn_chunk_prep_opt(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wout, float* __restrict__ Uout, float* __restrict__ Pout) {
    constexpr uint32_t kQH  = 64u;
    constexpr uint32_t kQHS = kQH + 4u;  // 68 floats (272 B)
    union alignas(16) PrepScratch {
        struct {
            float Am[kC * kAS];   // 17,408 B
            float Ls[3u * 256u];  //  3,072 B
            float Ts[3u * 256u];  //  3,072 B
        } inv;                    // 23,552 B
        float    Qs[kC * kQHS];       // 17,408 B (live during Step 1 only; kMode 0)
        uint16_t Qb[kC * (kD + 8u)];  // 17,408 B BF16 Q (live during Step 1 only; kMode 2)
    };
    __shared__ __attribute__((aligned(16))) float Ks[kC * kKS];  // K (then V) tile, swizzled
    __shared__ PrepScratch sh;
    __shared__ float Gs[kC];
    __shared__ float Bs[kC];
    __shared__ float Cs[kC];  // beta * exp(G)
    static_assert(kC * kKS * sizeof(float) + sizeof(PrepScratch) + 3u * kC * sizeof(float) <= 65536u,
                  "k_gdn_chunk_prep_opt LDS must stay <= 64 KiB");

    uint32_t tc = 0u, n = 0u;
    if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;  // uniform over the block
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;

    stage_rows<true>(k, Ks, tc, n, nv, h, tid);
    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // barrier inside: Ks, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;

    if constexpr (kMode == 1u) {
        // (1) wmma3 L_raw / P_raw (see the kernel header). No barrier inside: tile slots are wave-uniform and every
        //     Am / Pout element is written by exactly one lane.
        const uint32_t r16 = lane & 15u;
        const uint32_t hh  = lane >> 4;
#pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t slot  = w + pass * 8u;
            const uint32_t ti    = slot >> 2;
            const uint32_t tj    = slot & 3u;
            const bool     calc  = (tj <= ti) && (ti * 16u < n);  // wave-uniform
            v8f32          accL  = zero8();
            v8f32          accP  = zero8();
            if (calc) {
                const uint32_t ia   = ti * 16u + r16;  // A row (K / Q row i)
                const uint32_t ib   = tj * 16u + r16;  // B column (K row j)
                const bool     q_ok = ia < n;
                const float*   qrow = q + rb(tc, q_ok ? ia : 0u, nv, h) + hh * 8u;  // clamped: rows >= n may be OOB
#pragma unroll
                for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                    const uint32_t d4a = ks * 4u + hh * 2u;
                    const HL       bk  = frag_hl_swz(Ks, ib, d4a);
                    const HL       ak  = frag_hl_swz(Ks, ia, d4a);
                    v8f32          qv  = load8(qrow + ks * 16u);
                    if (!q_ok) qv = zero8();  // select, never multiply-by-zero
                    const HL aq = split_hl(qv);
                    accL        = wmma3(accL, ak, bk);
                    accP        = wmma3(accP, aq, bk);
                }
            }
            // acc[e] = C[i = 16 ti + 8 hh + e][j = 16 tj + r16].
            const uint32_t j = tj * 16u + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i  = ti * 16u + hh * 8u + e;
                float          lv = 0.0f;
                float          pv = 0.0f;
                if (calc) {  // wave-uniform; j <= i is the per-lane triangle test (expf argument kept finite)
                    const float ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);
                    lv             = (j < i) ? -(Bs[i] * accL[e]) * ex : 0.0f;
                    pv             = (j <= i) ? accP[e] * ex : 0.0f;
                }
                sh.inv.Am[i * kAS + j] = (i < n) ? ((i == j) ? 1.0f : lv) : 0.0f;
                if (i < n) Pout[ri(tc, i, nv, h) * kC + j] = pv;
            }
        }
    } else if constexpr (kMode == 2u) {
        constexpr uint32_t kQbS = kD + 8u;  // 136 bf16 (272 B) per staged Q row
        // (1a) Q -> BF16 LDS (single global read of Q; rows >= n zero).
        for (uint32_t idx = tid; idx < kC * (kD / 4u); idx += 256u) {
            const uint32_t i   = idx >> 5;
            const uint32_t d4  = idx & 31u;
            float4         val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < n) val = *reinterpret_cast<const float4*>(q + rb(tc, i, nv, h) + d4 * 4u);
            *reinterpret_cast<uint2*>(sh.Qb + i * kQbS + d4 * 4u) =
                make_uint2(bf_pack2(val.x, val.y), bf_pack2(val.z, val.w));
        }
        q4_lds_barrier();

        // (1b) P_raw = Q K^T on BF16 WMMA over the 10 lower-triangular 16x16 tiles; the epilogue scales by
        //      e^{G_i - G_j} and writes every Pout element of rows < n of those tiles (0 above the diagonal).
        {
            const uint32_t r16 = lane & 15u;
            const uint32_t hh  = lane >> 4;
#pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t e = w + pass * 8u;
                if (e < 10u) {  // wave-uniform
                    const uint32_t ti = (e >= 6u) ? 3u : ((e >= 3u) ? 2u : ((e >= 1u) ? 1u : 0u));
                    const uint32_t tj = e - ti * (ti + 1u) / 2u;
                    if (ti * 16u < n) {  // wave-uniform
                        v8f32          accP = zero8();
                        const uint32_t ia   = ti * 16u + r16;
                        const uint32_t ib   = tj * 16u + r16;
#pragma unroll
                        for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                            const uint4  qa = *reinterpret_cast<const uint4*>(sh.Qb + ia * kQbS + ks * 16u + hh * 8u);
                            const v8bf16 bk = frag_bf_swz(Ks, ib, ks * 4u + hh * 2u);
                            accP            = wmma_bf16(__builtin_bit_cast(v8bf16, qa), bk, accP);
                        }
                        const uint32_t j = tj * 16u + r16;
#pragma unroll
                        for (uint32_t e2 = 0u; e2 < 8u; ++e2) {
                            const uint32_t i = ti * 16u + hh * 8u + e2;
                            if (i < n) {
                                const float ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);
                                Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? accP[e2] * ex : 0.0f;
                            }
                        }
                    }
                }
            }
            // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
            for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
                const uint32_t i  = idx >> 4;
                const uint32_t cb = idx & 15u;
                if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
                    *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }

        // (1c) L_raw = K K^T, exact FP32 ascending-d fmaf, 4x4 register micro-tiles (Ks only; Qb is not touched).
        auto fma4 = [](float acc, const float4& u, const float4& vv) {
            acc = fmaf(u.x, vv.x, acc);
            acc = fmaf(u.y, vv.y, acc);
            acc = fmaf(u.z, vv.z, acc);
            acc = fmaf(u.w, vv.w, acc);
            return acc;
        };
        float    fin[2][4];  // off-diagonal threads: raw L for rows 4 by + 2 half + a, cols 4 bx + b
        float    dg[6];      // diagonal-block threads: raw L (1,0) (2,0) (2,1) (3,0) (3,1) (3,2)
        uint32_t by = 0u, bx = 0u, half = 0u;
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) fin[a][b] = 0.0f;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 6u; ++e) dg[e] = 0.0f;
        if (tid < 240u) {
            const uint32_t u = tid >> 1;
            half             = tid & 1u;
            by               = static_cast<uint32_t>((1.0f + sqrtf(8.0f * static_cast<float>(u) + 1.0f)) * 0.5f);
            if (by * (by - 1u) / 2u > u) --by;
            if ((by + 1u) * by / 2u <= u) ++by;
            bx                = u - by * (by - 1u) / 2u;  // 0 <= bx < by <= 15
            const uint32_t i0 = by * 4u;
            const uint32_t j0 = bx * 4u;
            float          acc[4][4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = 0.0f;
            }
            if (i0 < n) {
                const uint32_t sw_i = by & 7u;
                const uint32_t sw_j = bx & 7u;
#pragma unroll 2
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    const uint32_t dg4 = half * 16u + d4;
                    float4         ak[4], bk[4];
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
                        ak[a] = *reinterpret_cast<const float4*>(Ks + (i0 + a) * kKS + ((dg4 ^ sw_i) * 4u));
                        bk[a] = *reinterpret_cast<const float4*>(Ks + (j0 + a) * kKS + ((dg4 ^ sw_j) * 4u));
                    }
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = fma4(acc[a][b], ak[a], bk[b]);
                    }
                }
            }
            // Lane pair (2u, 2u + 1): half 0 finalizes rows 0, 1 and half 1 rows 2, 3 (sum of the two d halves).
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const float send = half ? acc[a][b] : acc[a + 2u][b];
                    const float recv = __shfl_xor(send, 1, 32);
                    fin[a][b]        = (half ? acc[a + 2u][b] : acc[a][b]) + recv;
                }
            }
        } else {
            const uint32_t dr = tid - 240u;
            const uint32_t r0 = dr * 4u;
            if (r0 < n) {
                const uint32_t sw = dr & 7u;
#pragma unroll 2
                for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                    float4 rr[4];
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
                        rr[a] = *reinterpret_cast<const float4*>(Ks + (r0 + a) * kKS + ((d4 ^ sw) * 4u));
                    }
                    dg[0] = fma4(dg[0], rr[1], rr[0]);
                    dg[1] = fma4(dg[1], rr[2], rr[0]);
                    dg[2] = fma4(dg[2], rr[2], rr[1]);
                    dg[3] = fma4(dg[3], rr[3], rr[0]);
                    dg[4] = fma4(dg[4], rr[3], rr[1]);
                    dg[5] = fma4(dg[5], rr[3], rr[2]);
                }
            }
        }
        q4_lds_barrier();  // everyone is done reading Qb -> the inverse scratch (Am) may be overwritten

        for (uint32_t idx = tid; idx < kC * kAS; idx += 256u) sh.inv.Am[idx] = 0.0f;
        q4_lds_barrier();

        if (tid < 240u) {
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
                const uint32_t i = by * 4u + half * 2u + a;
                if (i < n) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const uint32_t j       = bx * 4u + b;
                        sh.inv.Am[i * kAS + j] = -(Bs[i] * fin[a][b]) * expf(Gs[i] - Gs[j]);
                    }
                }
            }
        } else {
            const uint32_t r0 = (tid - 240u) * 4u;
#pragma unroll
            for (uint32_t e = 0u; e < 6u; ++e) {
                const uint32_t ii = (e == 0u) ? 1u : ((e < 3u) ? 2u : 3u);
                const uint32_t jj = (e < 2u) ? 0u : ((e == 2u) ? 1u : (e - 3u));
                const uint32_t i  = r0 + ii;
                const uint32_t j  = r0 + jj;
                if (i < n) sh.inv.Am[i * kAS + j] = -(Bs[i] * dg[e]) * expf(Gs[i] - Gs[j]);
            }
        }
        if (tid < n) sh.inv.Am[tid * kAS + tid] = 1.0f;
    } else {
        // (1) Exact FP32 ascending-d fmaf for L_raw and P_raw across all 256 threads.
        uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
        if (by * by > tid) --by;
        if ((by + 1u) * (by + 1u) <= tid) ++by;
        const uint32_t rem = tid - by * by;
        const uint32_t bx  = rem >> 1;
        const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
        const uint32_t i0  = by * 4u + sub * 2u;
        const uint32_t j0  = bx * 4u;

        float accL[2][4];
        float accP[2][4];
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                accL[a][b] = 0.0f;
                accP[a][b] = 0.0f;
            }
        }
        float d_a = 0.0f;
        float d_b = 0.0f;

#pragma unroll
        for (uint32_t dh = 0u; dh < 2u; ++dh) {
            const uint32_t d4_base = dh * 16u;
            for (uint32_t idx = tid; idx < kC * (kQH / 4u); idx += 256u) {
                const uint32_t i       = idx >> 4;
                const uint32_t d4      = idx & 15u;
                const uint32_t d4_phys = d4 ^ ((i >> 2) & 7u);
                float4         val     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < n) val = *reinterpret_cast<const float4*>(q + rb(tc, i, nv, h) + (d4_base + d4) * 4u);
                *reinterpret_cast<float4*>(sh.Qs + i * kQHS + d4_phys * 4u) = val;
            }
            q4_lds_barrier();

            if (i0 < n) {
                const uint32_t sw_i0 = (i0 >> 2) & 7u;
                const uint32_t sw_j0 = (j0 >> 2) & 7u;
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    const uint32_t dq  = d4 ^ sw_i0;
                    const uint32_t dk  = (d4_base + d4) ^ sw_i0;
                    const uint32_t db  = (d4_base + d4) ^ sw_j0;
                    const float4   ak0 = *reinterpret_cast<const float4*>(Ks + (i0 + 0u) * kKS + dk * 4u);
                    const float4   ak1 = *reinterpret_cast<const float4*>(Ks + (i0 + 1u) * kKS + dk * 4u);
                    const float4   aq0 = *reinterpret_cast<const float4*>(sh.Qs + (i0 + 0u) * kQHS + dq * 4u);
                    const float4   aq1 = *reinterpret_cast<const float4*>(sh.Qs + (i0 + 1u) * kQHS + dq * 4u);
                    const float4   bk0 = *reinterpret_cast<const float4*>(Ks + (j0 + 0u) * kKS + db * 4u);
                    const float4   bk1 = *reinterpret_cast<const float4*>(Ks + (j0 + 1u) * kKS + db * 4u);
                    const float4   bk2 = *reinterpret_cast<const float4*>(Ks + (j0 + 2u) * kKS + db * 4u);
                    const float4   bk3 = *reinterpret_cast<const float4*>(Ks + (j0 + 3u) * kKS + db * 4u);
                    auto fma4 = [](float acc, const float4& u, const float4& vv) {
                        acc = fmaf(u.x, vv.x, acc);
                        acc = fmaf(u.y, vv.y, acc);
                        acc = fmaf(u.z, vv.z, acc);
                        acc = fmaf(u.w, vv.w, acc);
                        return acc;
                    };
                    accL[0][0] = fma4(accL[0][0], ak0, bk0);
                    accL[0][1] = fma4(accL[0][1], ak0, bk1);
                    accL[0][2] = fma4(accL[0][2], ak0, bk2);
                    accL[0][3] = fma4(accL[0][3], ak0, bk3);
                    accL[1][0] = fma4(accL[1][0], ak1, bk0);
                    accL[1][1] = fma4(accL[1][1], ak1, bk1);
                    accL[1][2] = fma4(accL[1][2], ak1, bk2);
                    accL[1][3] = fma4(accL[1][3], ak1, bk3);
                    accP[0][0] = fma4(accP[0][0], aq0, bk0);
                    accP[0][1] = fma4(accP[0][1], aq0, bk1);
                    accP[0][2] = fma4(accP[0][2], aq0, bk2);
                    accP[0][3] = fma4(accP[0][3], aq0, bk3);
                    accP[1][0] = fma4(accP[1][0], aq1, bk0);
                    accP[1][1] = fma4(accP[1][1], aq1, bk1);
                    accP[1][2] = fma4(accP[1][2], aq1, bk2);
                    accP[1][3] = fma4(accP[1][3], aq1, bk3);
                }
            }
            if (w == 0u) {
                const uint32_t k_blk      = lane & 15u;
                const uint32_t r_base     = k_blk * 4u;
                const bool     is_diag_pp = (lane >= 16u);
                if (r_base < n) {
                    const uint32_t sw = k_blk & 7u;
                    for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                        const uint32_t dq = d4 ^ sw;
                        const uint32_t dk = (d4_base + d4) ^ sw;
                        if (!is_diag_pp) {
                            const float4 ak1 = *reinterpret_cast<const float4*>(Ks + (r_base + 1u) * kKS + dk * 4u);
                            const float4 aq1 = *reinterpret_cast<const float4*>(sh.Qs + (r_base + 1u) * kQHS + dq * 4u);
                            const float4 bk0 = *reinterpret_cast<const float4*>(Ks + (r_base + 0u) * kKS + dk * 4u);
                            d_a = fmaf(ak1.x, bk0.x, d_a);
                            d_a = fmaf(ak1.y, bk0.y, d_a);
                            d_a = fmaf(ak1.z, bk0.z, d_a);
                            d_a = fmaf(ak1.w, bk0.w, d_a);
                            d_b = fmaf(aq1.x, bk0.x, d_b);
                            d_b = fmaf(aq1.y, bk0.y, d_b);
                            d_b = fmaf(aq1.z, bk0.z, d_b);
                            d_b = fmaf(aq1.w, bk0.w, d_b);
                        } else {
                            const float4 aq0 = *reinterpret_cast<const float4*>(sh.Qs + (r_base + 0u) * kQHS + dq * 4u);
                            const float4 aq1 = *reinterpret_cast<const float4*>(sh.Qs + (r_base + 1u) * kQHS + dq * 4u);
                            const float4 bk0 = *reinterpret_cast<const float4*>(Ks + (r_base + 0u) * kKS + dk * 4u);
                            const float4 bk1 = *reinterpret_cast<const float4*>(Ks + (r_base + 1u) * kKS + dk * 4u);
                            d_a = fmaf(aq0.x, bk0.x, d_a);
                            d_a = fmaf(aq0.y, bk0.y, d_a);
                            d_a = fmaf(aq0.z, bk0.z, d_a);
                            d_a = fmaf(aq0.w, bk0.w, d_a);
                            d_b = fmaf(aq1.x, bk1.x, d_b);
                            d_b = fmaf(aq1.y, bk1.y, d_b);
                            d_b = fmaf(aq1.z, bk1.z, d_b);
                            d_b = fmaf(aq1.w, bk1.w, d_b);
                        }
                    }
                }
            }
            q4_lds_barrier();
        }

        // Now sh.Qs is dead -> initialize sh.inv.Am to 0 before scattering L into Am.
        for (uint32_t idx = tid; idx < kC * kAS; idx += 256u) sh.inv.Am[idx] = 0.0f;
        q4_lds_barrier();

        if (i0 < n) {
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
                const uint32_t i = i0 + a;
                if (i < n) {
                    float pr[4];
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const uint32_t j = j0 + b;
                        if (j <= i) {
                            const float ex = expf(Gs[i] - Gs[j]);
                            if (j < i) sh.inv.Am[i * kAS + j] = -(Bs[i] * accL[a][b]) * ex;
                            pr[b] = accP[a][b] * ex;
                        } else {
                            pr[b] = 0.0f;
                        }
                    }
                    *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + j0) =
                        make_float4(pr[0], pr[1], pr[2], pr[3]);
                }
            }
        }
        if (w == 0u) {
            const uint32_t k_blk  = lane & 15u;
            const uint32_t r_base = k_blk * 4u;
            if (lane < 16u) {
                const uint32_t i = r_base + 1u;
                const uint32_t j = r_base;
                if (i < n) {
                    const float ex           = expf(Gs[i] - Gs[j]);
                    sh.inv.Am[i * kAS + j]   = -(Bs[i] * d_a) * ex;
                    Pout[ri(tc, i, nv, h) * kC + j] = d_b * ex;
                }
            } else {
                if (r_base < n) {
                    float* pr0 = Pout + ri(tc, r_base, nv, h) * kC + r_base;
                    pr0[0]     = d_a;
                    pr0[1]     = 0.0f;
                    pr0[2]     = 0.0f;
                    pr0[3]     = 0.0f;
                }
                if (r_base + 1u < n) {
                    float* pr1 = Pout + ri(tc, r_base + 1u, nv, h) * kC + r_base;
                    pr1[1]     = d_b;
                    pr1[2]     = 0.0f;
                    pr1[3]     = 0.0f;
                }
            }
        }
        for (uint32_t idx = tid; idx < 120u * 4u; idx += 256u) {
            const uint32_t u  = idx >> 2;
            const uint32_t a  = idx & 3u;
            uint32_t       ty = static_cast<uint32_t>((sqrtf(8.0f * static_cast<float>(u) + 1.0f) - 1.0f) * 0.5f + 1e-4f);
            while ((ty + 1u) * (ty + 2u) / 2u <= u) ++ty;
            while (ty * (ty + 1u) / 2u > u) --ty;
            const uint32_t tx   = u - ty * (ty + 1u) / 2u;
            const uint32_t by_u = 14u - ty;
            const uint32_t bx_u = 15u - tx;
            const uint32_t row  = by_u * 4u + a;
            if (row < n) {
                *reinterpret_cast<float4*>(Pout + ri(tc, row, nv, h) * kC + bx_u * 4u) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (tid < n) sh.inv.Am[tid * kAS + tid] = 1.0f;
    }
    q4_lds_barrier();  // L complete in Am, diag set to 1.0

    // (2) A = (I - L)^-1: waves 0..3 invert the four diagonal 16x16 blocks independently (wave-local s_wait_dscnt 0).
    if (w < 4u) {
        const uint32_t b = w * 16u;
        for (uint32_t i = 2u; i < 16u; ++i) {
            const bool on  = (lane < i);
            float      nv0 = 0.0f;
            if (on) {
                const uint32_t r = b + i;
                const uint32_t c = b + lane;
                float          a = sh.inv.Am[r * kAS + c];
                for (uint32_t k_idx = lane + 1u; k_idx < i; ++k_idx) {
                    a = fmaf(sh.inv.Am[r * kAS + (b + k_idx)], sh.inv.Am[(b + k_idx) * kAS + c], a);
                }
                nv0 = a;
            }
            q4_wave_lds_wait();
            if (on) sh.inv.Am[(b + i) * kAS + (b + lane)] = nv0;
            q4_wave_lds_wait();
        }
    }
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        sh.inv.Ls[0u * 256u + tid] = sh.inv.Am[(32u + br) * kAS + (16u + bc)];
        sh.inv.Ls[1u * 256u + tid] = sh.inv.Am[(48u + br) * kAS + (16u + bc)];
        sh.inv.Ls[2u * 256u + tid] = sh.inv.Am[(48u + br) * kAS + (32u + bc)];
    }
    q4_lds_barrier();

    auto mul_blk_am = [&](uint32_t px, uint32_t qx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        float          s = 0.0f;
        const uint32_t r = px * 16u + br, cx = qx * 16u, ry = py * 16u, c = qy * 16u + bc;
#pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) s = fmaf(sh.inv.Am[r * kAS + (cx + kk)], sh.inv.Am[(ry + kk) * kAS + c], s);
        return s;
    };
    auto mul_ls_am = [&](uint32_t l_idx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        float          s  = 0.0f;
        const uint32_t ry = py * 16u, c = qy * 16u + bc;
#pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) s = fmaf(sh.inv.Ls[l_idx * 256u + br * 16u + kk], sh.inv.Am[(ry + kk) * kAS + c], s);
        return s;
    };
    auto mul_am_ts = [&](uint32_t px, uint32_t qx, uint32_t t_idx, uint32_t br, uint32_t bc) {
        float          s = 0.0f;
        const uint32_t r = px * 16u + br, cx = qx * 16u;
#pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) s = fmaf(sh.inv.Am[r * kAS + (cx + kk)], sh.inv.Ts[t_idx * 256u + kk * 16u + bc], s);
        return s;
    };

    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        if (n > 16u) sh.inv.Ts[0u * 256u + tid] = mul_blk_am(1u, 0u, 0u, 0u, br, bc);
        if (n > 32u) sh.inv.Ts[1u * 256u + tid] = mul_blk_am(2u, 1u, 1u, 1u, br, bc);
        if (n > 48u) sh.inv.Ts[2u * 256u + tid] = mul_blk_am(3u, 2u, 2u, 2u, br, bc);
        q4_lds_barrier();
        if (16u + br < n) sh.inv.Am[(16u + br) * kAS + (0u + bc)]  = mul_am_ts(1u, 1u, 0u, br, bc);
        if (32u + br < n) sh.inv.Am[(32u + br) * kAS + (16u + bc)] = mul_am_ts(2u, 2u, 1u, br, bc);
        if (48u + br < n) sh.inv.Am[(48u + br) * kAS + (32u + bc)] = mul_am_ts(3u, 3u, 2u, br, bc);
        q4_lds_barrier();

        if (n > 32u) sh.inv.Ts[0u * 256u + tid] = mul_blk_am(2u, 0u, 0u, 0u, br, bc) + mul_ls_am(0u, 1u, 0u, br, bc);
        if (n > 48u) sh.inv.Ts[1u * 256u + tid] = mul_blk_am(3u, 1u, 1u, 1u, br, bc) + mul_ls_am(2u, 2u, 1u, br, bc);
        q4_lds_barrier();
        if (32u + br < n) sh.inv.Am[(32u + br) * kAS + (0u + bc)]  = mul_am_ts(2u, 2u, 0u, br, bc);
        if (48u + br < n) sh.inv.Am[(48u + br) * kAS + (16u + bc)] = mul_am_ts(3u, 3u, 1u, br, bc);
        q4_lds_barrier();

        if (n > 48u) {
            sh.inv.Ts[0u * 256u + tid] = mul_blk_am(3u, 0u, 0u, 0u, br, bc) + mul_ls_am(1u, 1u, 0u, br, bc) +
                                          mul_ls_am(2u, 2u, 0u, br, bc);
        }
        q4_lds_barrier();
        if (48u + br < n) sh.inv.Am[(48u + br) * kAS + (0u + bc)] = mul_am_ts(3u, 3u, 0u, br, bc);
        q4_lds_barrier();
    }

    // (3) W[i] = sum_{j <= i} A[i][j] (beta_j e^{G_j} k_j)
    apply_A<true>(sh.inv.Am, Ks, Cs, Wout, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // everyone is done reading K

    // (4) U[i] = sum_{j <= i} A[i][j] (beta_j v_j): the K tile is reused for V.
    stage_rows<true>(v, Ks, tc, n, nv, h, tid);
    q4_lds_barrier();
    apply_A<true>(sh.inv.Am, Ks, Bs, Uout, tc, n, nv, h, w, lane);
}

// (hi, lo) BF16 fragment pair <-> 2 x 16 B of LDS (both 16 B aligned).
__device__ __forceinline__ HL lds_load_hl(const uint16_t* hi, const uint16_t* lo) {
    HL r;
    r.hi = __builtin_bit_cast(v8bf16, *reinterpret_cast<const uint4*>(hi));
    r.lo = __builtin_bit_cast(v8bf16, *reinterpret_cast<const uint4*>(lo));
    return r;
}
__device__ __forceinline__ void lds_store_hl(uint16_t* hi, uint16_t* lo, const HL& x) {
    *reinterpret_cast<uint4*>(hi) = __builtin_bit_cast(uint4, x.hi);
    *reinterpret_cast<uint4*>(lo) = __builtin_bit_cast(uint4, x.lo);
}

constexpr uint32_t kShS = kD + 8u;  // padded BF16 row stride of the transposed S^T hi / lo tiles (272 B = 17 x 16 B)
constexpr uint32_t kUpS = kC + 8u;  // padded BF16 row stride of the transposed v'^T hi / lo tiles (144 B = 9 x 16 B)

// grid (nv * 8 [+ 1 padding block], seq slots), block 256 (8 waves). LDS 16,128 B (<= 16 KB: 8 blocks per WGP).
//   * S[:, 16 cols] is REGISTER-resident: wave w owns rows 16 w .. 16 w + 15 (its (c) accumulator, layout lane l ->
//     column l & 15, rows 8 (l >> 4) + e). Each chunk the owner publishes the (hi, lo) BF16 split of its rows as S^T
//     in LDS, so (a) loads ready-split B fragments with two 16 B reads (no per-wave F32 S reads + re-splits).
//   * (a) waves 0..3 = W S (-> v' = U - W S, published split as v'^T), waves 4..7 = Q S, row tile mt = w & 3, full K
//     in two accumulators (K halves 0..63 / 64..127, summed in the same order as the former split-K + LDS reduction:
//     bit-identical, no reduction buffer / barrier).
//   * (b) P v' k-tiles ks <= mt are split: wave 4 + mt ("holder", owns e^G (Q S) and o) takes [max(mt - 1, 0), mt],
//     wave mt ("helper") takes [0, mt - 1) (<= 2 tiles per wave; was 4 on wave 3 with waves 4..7 idle). Helper
//     partials go through Ob and the holder adds them after the NEXT barrier (chunk_gates of the next chunk / the
//     post-loop barrier), so the split adds no barrier. Only the FP32 sum order of the BF16 output o changes; S, v'
//     and every value feeding S are bit-identical to the unsplit kernel.
//   * 3 barriers per chunk (chunk_gates x 2 + "v' complete"), was 5. Hazards (writer -> reader, separating barrier):
//       Gs:      chunk_gates(c+1) write   vs  Es / EGs / g_last read (c)         -> "v' complete"(c)
//       Es/EGs:  write after chunk_gates(c) -> (b)/(c) read (c)                   -> "v' complete"(c)
//                write (c+1)              vs  (b)/(c) read (c)                    -> chunk_gates(c+1)
//       Ob:      helper (b) write (c)     ->  holder flush read (c+1 / post-loop) -> chunk_gates(c+1) / post-loop
//                holder flush read (c+1)  vs  helper (b) write (c+1)             -> "v' complete"(c+1)
//       S^T:     (c) write (c) / init     ->  (a) read (c+1)                      -> chunk_gates(c+1)
//                (a) read (c)             vs  (c) write (c)                       -> "v' complete"(c)
//       v'^T:    (a) write (c)            ->  (b)/(c) read (c)                    -> "v' complete"(c)
//                (b)/(c) read (c)         vs  (a) write (c+1)                     -> chunk_gates(c+1)
__global__ __launch_bounds__(256) void k_gdn_chunk_scan(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ g, const float* __restrict__ Win,
                                                        const float* __restrict__ Uin, const float* __restrict__ Pin,
                                                        float* state, uint64_t rec_f32,
                                                        const int32_t* __restrict__ cu_seqlens,
                                                        const int32_t* __restrict__ seq_in,
                                                        const int32_t* __restrict__ tok_out, uint16_t* __restrict__ o,
                                                        uint32_t num_seqs, uint32_t nv) {
    __shared__ __attribute__((aligned(16))) uint16_t Sh[kScanV * kShS];  // S^T hi: [v][d], BF16 RNE(S)
    __shared__ __attribute__((aligned(16))) uint16_t Sl[kScanV * kShS];  // S^T lo: [v][d], BF16 RNE(S - hi)
    __shared__ __attribute__((aligned(16))) uint16_t Uh[kScanV * kUpS];  // v'^T hi: [v][i], rows i >= n are 0
    __shared__ __attribute__((aligned(16))) uint16_t Ul[kScanV * kUpS];  // v'^T lo
    __shared__ __attribute__((aligned(16))) float    Ob[2u * 8u * 32u];  // helper P v' partials of row tiles 2, 3
    __shared__ __attribute__((aligned(16))) float    Gs[kC];
    __shared__ __attribute__((aligned(16))) float    Es[kC];   // exp(G_last - G_i), 0 for i >= n
    __shared__ __attribute__((aligned(16))) float    EGs[kC];  // exp(G_i), 0 for i >= n

    const uint32_t h = blockIdx.x >> 3;  // kScanTile == 8
    if (h >= nv) return;  // block-uniform: padding block added by the launcher to dodge the 2048-wave stall
    const uint32_t s = blockIdx.y;
    if (s >= num_seqs) return;  // uniform
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t w      = tid >> 5;
    const uint32_t r16    = lane & 15u;
    const uint32_t hh     = lane >> 4;
    const uint32_t mt     = w & 3u;    // row tile of the (W S | Q S) and P v' products
    const bool     holder = w >= 4u;   // waves 4..7: Q S and o; waves 0..3: W S and v'
    const uint32_t v0     = (blockIdx.x % kScanTile) * kScanV;
    const int32_t  t0     = cu_seqlens[s];
    const int32_t  t1     = cu_seqlens[s + 1u];
    const int32_t  rin    = seq_in[s];
    const uint64_t hoff   = uint64_t(h) * kD * kD;
    // (b) k-tile share of this wave (wave-uniform): tiles [bk0, bk0 + bcnt).
    const uint32_t bsplit = mt >= 2u ? mt - 1u : 0u;
    const uint32_t bk0    = holder ? bsplit : 0u;
    const uint32_t bcnt   = holder ? (mt + 1u - bsplit) : bsplit;
    // Lane-owned slices of the transposed hi / lo tiles: S^T row v = r16, d = 16 w + 8 hh .. + 8.
    const uint32_t sh_own = r16 * kShS + w * 16u + hh * 8u;

    v8f32 sacc = zero8();  // S[16 w + 8 hh + e][v0 + r16]
    if (rin >= 0) {
        const float* sp = state + uint64_t(rin) * rec_f32 + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sp[uint64_t(w * 16u + hh * 8u + e) * kD];
    }
    lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));

    // Pending o tile of the holder (chunk ptc, pn rows; pn == 0: none), completed after the next barrier.
    v8f32    opend = zero8();
    uint32_t ptc = 0u, pn = 0u;
    auto flush_o = [&]() {
        if (holder && mt * 16u < pn) {  // wave-uniform
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                float x = opend[e];
                if (mt >= 2u) x += Ob[((mt - 2u) * 8u + e) * 32u + lane];
                const uint32_t i = mt * 16u + hh * 8u + e;
                if (i < pn) o[rb(ptc, i, nv, h) + v0 + r16] = f2bf_rne(x);
            }
        }
    };

    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n  = static_cast<uint32_t>((t1 - c0) < static_cast<int32_t>(kC) ? (t1 - c0) : static_cast<int32_t>(kC));
        const uint32_t tc = static_cast<uint32_t>(c0);

        // No leading barrier: the two barriers inside chunk_gates separate this chunk's LDS writes from the previous
        // chunk's reads (see the hazard table above); chunk_gates itself only writes Gs, last read before "v' complete".
        chunk_gates(g, nullptr, Gs, nullptr, tc, n, nv, h, tid);  // barrier inside: Gs visible
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }
        flush_o();  // o of the previous chunk (its helper partials in Ob are visible)

        // (a) X S for row tile mt over the full K (X = W on waves 0..3, Q on waves 4..7); S^T fragments come pre-split.
        v8f32 xa0 = zero8(), xa1 = zero8();  // K halves: d < 64, d >= 64
        if (mt * 16u < n) {                  // wave-uniform
            const uint32_t i  = mt * 16u + r16;
            const bool     ok = i < n;
            const float*   X  = holder ? q : Win;
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t d0 = kk * 16u + hh * 8u;
                const HL       sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                v8f32          xv = zero8();
                if (ok) xv = load8(X + rb(tc, i, nv, h) + d0);
                if (kk < 4u) xa0 = wmma3(xa0, split_hl(xv), sb);
                else         xa1 = wmma3(xa1, split_hl(xv), sb);
            }
        }
        v8f32 xs;  // W S (waves 0..3) or Q S (waves 4..7); same sum order as the former kh0 + kh1 reduction
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) xs[e] = xa0[e] + xa1[e];
        if (!holder) {  // v' = U - W S for rows mt * 16 + 8 hh + e, published as v'^T (hi, lo)
            v8f32 up;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                up[e]            = i < n ? Uin[rb(tc, i, nv, h) + v0 + r16] - xs[e] : 0.0f;
            }
            const uint32_t uo = r16 * kUpS + mt * 16u + hh * 8u;
            lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
        }

        // Global operands of (b) and (c) do not depend on S / v': issue them before the barrier. Rows >= n (possibly
        // past T in the last chunk) are never loaded and stay zero.
        v8f32 pv[2];
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            pv[p]            = zero8();
            const uint32_t i = mt * 16u + r16;
            if (p < bcnt && mt * 16u < n && i < n) pv[p] = load8(Pin + ri(tc, i, nv, h) * kC + (bk0 + p) * 16u + hh * 8u);
        }
        v8f32 kr[4];  // raw k[i][16 w + r16], i = 16 ks + 8 hh + e
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = ks * 16u + hh * 8u + e;
                kr[ks][e]        = i < n ? k[rb(tc, i, nv, h) + w * 16u + r16] : 0.0f;
            }
        }
        q4_lds_barrier();  // v'^T complete, Es / EGs visible, every wave is done reading S^T

        // (b) o = e^G (Q S) + P v'   (P is lower triangular: k-tiles ks <= mt, shared by holder and helper)
        if (mt * 16u < n) {  // wave-uniform
            v8f32 ob = zero8();
            if (holder) {
                const v8f32 eg = load8(EGs + mt * 16u + hh * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) ob[e] = xs[e] * eg[e];
            }
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p < bcnt) {  // wave-uniform
                    const uint32_t uo = r16 * kUpS + (bk0 + p) * 16u + hh * 8u;
                    ob                = wmma3(ob, split_hl(pv[p]), lds_load_hl(Uh + uo, Ul + uo));
                }
            }
            if (holder) {
                opend = ob;
            } else if (bcnt != 0u) {  // helper of row tile 2 or 3
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) Ob[((mt - 2u) * 8u + e) * 32u + lane] = ob[e];
            }
        }
        ptc = tc;
        pn  = n;

        // (c) S[16 w + .., :] = S e^{G_last} + sum_i (k_i e^{G_last - G_i}) (x) v'_i   (wave w owns d-tile w in
        // registers), then publish the new S^T split (every (a) read of S^T is behind the barrier above).
        {
            const float e_last = expf(g_last);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sacc[e] * e_last;
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    const v8f32 es = load8(Es + ks * 16u + hh * 8u);  // 0 for i >= n (kr is 0 there too)
                    v8f32       kv;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) kv[e] = kr[ks][e] * es[e];
                    const uint32_t uo = r16 * kUpS + ks * 16u + hh * 8u;
                    sacc              = wmma3(sacc, split_hl(kv), lds_load_hl(Uh + uo, Ul + uo));
                }
            }
            lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));
        }
    }

    q4_lds_barrier();  // helper partials of the last chunk
    flush_o();
    if (t1 > t0) {
        const int32_t ro = tok_out[t1 - 1];
        if (ro >= 0) {
            float* sp = state + uint64_t(ro) * rec_f32 + hoff + v0 + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
        }
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

bool gdn_prep_opt_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_OPT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_GDN_PREP_WMMA_P (default 1): P_raw = Q K^T on BF16 WMMA (lower-triangular tiles) + exact FP32 4x4
// L_raw in k_gdn_chunk_prep_opt; "0" restores exact FP32 for both L_raw and P_raw. Read once and cached.
bool gdn_prep_wmma_p_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_WMMA_P");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_GDN_PREP_WMMA_LP (default 0): exact FP32 SIMT L/P passes G1-Q tiny parity + peak prefill speed;
// set to "1" to opt into experimental wmma3 (hi + lo BF16) L / P in k_gdn_chunk_prep_opt.
// Read once (first call) and cached: the launch is HipGraph-invariant.
bool gdn_prep_wmma_lp_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_WMMA_LP");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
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
    if (gdn_prep_opt_enabled()) {
        if (gdn_prep_wmma_lp_enabled()) {
            hipLaunchKernelGGL((k_gdn_chunk_prep_opt<1u>), dim3(gx, nv), dim3(256), 0, st,
                               static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                               static_cast<const float*>(v.dev_ptr), static_cast<const float*>(beta.dev_ptr),
                               static_cast<const float*>(g.dev_ptr), cu, batch.num_seqs, nv, W, U, P);
        } else if (gdn_prep_wmma_p_enabled()) {
            hipLaunchKernelGGL((k_gdn_chunk_prep_opt<2u>), dim3(gx, nv), dim3(256), 0, st,
                               static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                               static_cast<const float*>(v.dev_ptr), static_cast<const float*>(beta.dev_ptr),
                               static_cast<const float*>(g.dev_ptr), cu, batch.num_seqs, nv, W, U, P);
        } else {
            hipLaunchKernelGGL((k_gdn_chunk_prep_opt<0u>), dim3(gx, nv), dim3(256), 0, st,
                               static_cast<const float*>(q.dev_ptr), static_cast<const float*>(k.dev_ptr),
                               static_cast<const float*>(v.dev_ptr), static_cast<const float*>(beta.dev_ptr),
                               static_cast<const float*>(g.dev_ptr), cu, batch.num_seqs, nv, W, U, P);
        }
    } else {
        hipLaunchKernelGGL(k_gdn_chunk_prep, dim3(gx, nv), dim3(256), 0, st, static_cast<const float*>(q.dev_ptr),
                           static_cast<const float*>(k.dev_ptr), static_cast<const float*>(v.dev_ptr),
                           static_cast<const float*>(beta.dev_ptr), static_cast<const float*>(g.dev_ptr), cu,
                           batch.num_seqs, nv, W, U, P);
    }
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
