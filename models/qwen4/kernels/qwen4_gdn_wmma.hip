// models/qwen4/kernels/qwen4_gdn_wmma.hip — Qwen4 GDN chunk-64 WY prefill (Class F; fast-math TU: `*_wmma*.hip`).
//
//   k_gdn_chunk_prep : pass 1, grid (chunk slots, nv), 256 thr, one chunk per block:
//                        L = -beta_i (k_i . k_j) e^{G_i - G_j} (j < i), P = (q_i . k_j) e^{G_i - G_j} (j <= i)   [exact FP32 SIMT]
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

__device__ __forceinline__ void q4_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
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

// grid (chunk slots, nv), block 256 (8 waves). LDS ~58 KB (Qhi/Qlo unioned with Am/Ls/Ts).
__global__ __launch_bounds__(256) void k_gdn_chunk_prep(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ v, const float* __restrict__ beta,
                                                        const float* __restrict__ g,
                                                        const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                        uint32_t nv, float* __restrict__ Wout, float* __restrict__ Uout,
                                                        float* __restrict__ Pout) {
    union PrepShared {
        struct {
            float Am[kC * kAS];   // L -> A = (I - L)^-1 (lower triangular, rest 0)
            float Ls[3u * 256u];  // saved off-diagonal L blocks: L_{2,1}, L_{3,1}, L_{3,2}
            float Ts[3u * 256u];  // temporary block products for 16x16 inversion
        } inv;
        struct {
            uint4 Qhi[kC][8];     // Q (hi) BF16 slice [64][64], [i][c8 ^ (i & 7)]
            uint4 Qlo[kC][8];     // Q (lo) BF16 slice [64][64]
        } q;
    };
    __shared__ __attribute__((aligned(16))) float      Ks[kC * kKS];  // K (then V) tile, padded rows
    __shared__ __attribute__((aligned(16))) PrepShared sh;
    __shared__ float Gs[kC];
    __shared__ float Bs[kC];
    __shared__ float Cs[kC];  // beta * exp(G)

    uint32_t tc = 0u, n = 0u;
    if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;  // uniform over the block
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const uint32_t h    = blockIdx.y;

    stage_rows(k, Ks, tc, n, nv, h, tid);
    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // barrier inside: Ks, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;

    // (1a) P = Q K^T via wmma3 (hi+lo BF16 WMMA): Q is streamed in two K=64 slices through sh.q (unioned with
    //      sh.inv, unused until Step 1b), and the 10 lower-triangular 16x16 tiles are distributed across the 8 waves
    //      (waves 0, 1 own 2 tiles sharing tj; waves 2..7 own 1 tile). Only lower-triangular tiles are written.
    {
        const uint32_t ti0  = (w == 0u || w == 1u || w == 5u) ? 2u : (w == 2u ? 0u : (w <= 4u ? 1u : 3u));
        const uint32_t tj0  = (w == 0u || w == 2u || w == 3u) ? 0u : ((w == 1u || w == 4u) ? 1u : (w <= 6u ? 2u : 3u));
        const uint32_t ti1  = 3u;
        const bool     has0 = ti0 * 16u < n;
        const bool     has1 = (w < 2u) && (ti1 * 16u < n);
        v8f32          pacc0 = zero8();
        v8f32          pacc1 = zero8();

#pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
#pragma unroll
            for (uint32_t rep = 0u; rep < 2u; ++rep) {
                const uint32_t idx = rep * 256u + tid;
                const uint32_t i   = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t col = c8 ^ (i & 7u);
                if (i < n) {
                    const HL qhl     = split_hl(load8(q + rb(tc, i, nv, h) + kh * 64u + c8 * 8u));
                    sh.q.Qhi[i][col] = __builtin_bit_cast(uint4, qhl.hi);
                    sh.q.Qlo[i][col] = __builtin_bit_cast(uint4, qhl.lo);
                } else {
                    const uint4 z4   = make_uint4(0u, 0u, 0u, 0u);
                    sh.q.Qhi[i][col] = z4;
                    sh.q.Qlo[i][col] = z4;
                }
            }
            q4_lds_barrier();

            if (has0) {  // wave-uniform
                const uint32_t r0 = ti0 * 16u + r16;
                const uint32_t r1 = ti1 * 16u + r16;
                const uint32_t rk = tj0 * 16u + r16;
#pragma unroll
                for (uint32_t ks_loc = 0u; ks_loc < 4u; ++ks_loc) {
                    const uint32_t d_off  = kh * 64u + ks_loc * 16u + hh * 8u;
                    const HL       khl    = split_hl(load8(Ks + rk * kKS + d_off));
                    const uint32_t c_base = ks_loc * 2u + hh;
                    {
                        const uint32_t col0 = c_base ^ (r0 & 7u);
                        HL             q0;
                        q0.hi = __builtin_bit_cast(v8bf16, sh.q.Qhi[r0][col0]);
                        q0.lo = __builtin_bit_cast(v8bf16, sh.q.Qlo[r0][col0]);
                        pacc0 = wmma3(pacc0, q0, khl);
                    }
                    if (has1) {  // wave-uniform
                        const uint32_t col1 = c_base ^ (r1 & 7u);
                        HL             q1;
                        q1.hi = __builtin_bit_cast(v8bf16, sh.q.Qhi[r1][col1]);
                        q1.lo = __builtin_bit_cast(v8bf16, sh.q.Qlo[r1][col1]);
                        pacc1 = wmma3(pacc1, q1, khl);
                    }
                }
            }
            q4_lds_barrier();  // done reading sh.q slice (and before sh.inv.Am is written after kh=1)
        }

        auto store_p_tile = [&](uint32_t ti, uint32_t tj, const v8f32& acc) {
            const uint32_t j = tj * 16u + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = ti * 16u + hh * 8u + e;
                if (i < n) Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? acc[e] * expf(Gs[i] - Gs[j]) : 0.0f;
            }
        };
        if (has0) store_p_tile(ti0, tj0, pacc0);
        if (has1) store_p_tile(ti1, tj0, pacc1);
    }

    float* const Am = sh.inv.Am;
    float* const Ls = sh.inv.Ls;
    float* const Ts = sh.inv.Ts;

    // (1b) L = K K^T in EXACT FP32 (ascending-d fmaf chain): all 256 threads mapped evenly onto the 2,016
    //      strictly-lower pairs (i > j): threads 0..239 each compute one 2x4 off-diagonal tile (8 pairs), threads
    //      240..255 each compute one 4x4 diagonal block (6 strictly-lower pairs). Zeroing Am is overlapped with the
    //      register dot-product loop.
    {
        for (uint32_t idx = tid; idx < kC * kAS; idx += 256u) Am[idx] = 0.0f;

        float    accL[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) accL[e] = 0.0f;
        uint32_t i0 = 0u, j0 = 0u;

        if (tid < 240u) {
            const uint32_t tile_id = tid >> 1;
            const uint32_t half    = tid & 1u;
            const uint32_t u       = (tile_id * 2185u) >> 15;  // tile_id / 15 in 0..7
            const uint32_t v       = tile_id - u * 15u;
            const uint32_t ty_m1   = (u == 7u) ? 14u : ((v <= u) ? u : (13u - u));
            const uint32_t tx      = (u == 7u) ? v : ((v <= u) ? v : (v - u - 1u));
            const uint32_t ty      = ty_m1 + 1u;
            i0 = ty * 4u + half * 2u;
            j0 = tx * 4u;
            if (i0 < n) {
                for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                    const float4 ak0 = *reinterpret_cast<const float4*>(Ks + (i0 + 0u) * kKS + d4 * 4u);
                    const float4 ak1 = *reinterpret_cast<const float4*>(Ks + (i0 + 1u) * kKS + d4 * 4u);
                    float4       bk[4];
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) bk[b] = *reinterpret_cast<const float4*>(Ks + (j0 + b) * kKS + d4 * 4u);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        accL[b] = fmaf(ak0.x, bk[b].x, accL[b]);
                        accL[b] = fmaf(ak0.y, bk[b].y, accL[b]);
                        accL[b] = fmaf(ak0.z, bk[b].z, accL[b]);
                        accL[b] = fmaf(ak0.w, bk[b].w, accL[b]);
                        accL[4u + b] = fmaf(ak1.x, bk[b].x, accL[4u + b]);
                        accL[4u + b] = fmaf(ak1.y, bk[b].y, accL[4u + b]);
                        accL[4u + b] = fmaf(ak1.z, bk[b].z, accL[4u + b]);
                        accL[4u + b] = fmaf(ak1.w, bk[b].w, accL[4u + b]);
                    }
                }
            }
        } else {
            i0 = (tid - 240u) * 4u;
            if (i0 + 1u < n) {
                for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                    const float4 k0 = *reinterpret_cast<const float4*>(Ks + (i0 + 0u) * kKS + d4 * 4u);
                    const float4 k1 = *reinterpret_cast<const float4*>(Ks + (i0 + 1u) * kKS + d4 * 4u);
                    const float4 k2 = *reinterpret_cast<const float4*>(Ks + (i0 + 2u) * kKS + d4 * 4u);
                    const float4 k3 = *reinterpret_cast<const float4*>(Ks + (i0 + 3u) * kKS + d4 * 4u);
                    auto dot_step = [](float4 x, float4 y, float a) {
                        a = fmaf(x.x, y.x, a);
                        a = fmaf(x.y, y.y, a);
                        a = fmaf(x.z, y.z, a);
                        return fmaf(x.w, y.w, a);
                    };
                    accL[0] = dot_step(k1, k0, accL[0]);
                    accL[1] = dot_step(k2, k0, accL[1]);
                    accL[2] = dot_step(k2, k1, accL[2]);
                    accL[3] = dot_step(k3, k0, accL[3]);
                    accL[4] = dot_step(k3, k1, accL[4]);
                    accL[5] = dot_step(k3, k2, accL[5]);
                }
            }
        }
        q4_lds_barrier();  // uniform: Am zeroing complete
        if (tid < 240u) {
            if (i0 < n) {
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a) {
                    const uint32_t i = i0 + a;
                    if (i < n) {
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            const uint32_t j = j0 + b;
                            Am[i * kAS + j]  = -(Bs[i] * accL[a * 4u + b]) * expf(Gs[i] - Gs[j]);
                        }
                    }
                }
            }
        } else {
            if (i0 + 1u < n) Am[(i0 + 1u) * kAS + i0] = -(Bs[i0 + 1u] * accL[0]) * expf(Gs[i0 + 1u] - Gs[i0]);
            if (i0 + 2u < n) {
                Am[(i0 + 2u) * kAS + i0]        = -(Bs[i0 + 2u] * accL[1]) * expf(Gs[i0 + 2u] - Gs[i0]);
                Am[(i0 + 2u) * kAS + (i0 + 1u)] = -(Bs[i0 + 2u] * accL[2]) * expf(Gs[i0 + 2u] - Gs[i0 + 1u]);
            }
            if (i0 + 3u < n) {
                Am[(i0 + 3u) * kAS + i0]        = -(Bs[i0 + 3u] * accL[3]) * expf(Gs[i0 + 3u] - Gs[i0]);
                Am[(i0 + 3u) * kAS + (i0 + 1u)] = -(Bs[i0 + 3u] * accL[4]) * expf(Gs[i0 + 3u] - Gs[i0 + 1u]);
                Am[(i0 + 3u) * kAS + (i0 + 2u)] = -(Bs[i0 + 3u] * accL[5]) * expf(Gs[i0 + 3u] - Gs[i0 + 2u]);
            }
        }
    }
    q4_lds_barrier();  // L complete in Am

    // (2) A = (I - L)^-1 via 4x4 block (16x16) triangular solve (wave-local fences for Stage 2.0, parallel off-diag GEMMs):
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
        q4_wave_lds_fence();
        if (on) Am[(w * 16u + i) * kAS + (w * 16u + lane)] = nv0;
        q4_wave_lds_fence();
    }
    q4_lds_barrier();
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
