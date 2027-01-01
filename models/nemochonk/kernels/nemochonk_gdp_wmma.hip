// models/nemochonk/kernels/nemochonk_gdp_wmma.hip -- NemoChonk GDP (rank-H_r Householder Gated Delta Product) chunked WY
// prefill on BF16 WMMA (gfx1201 wave32). Fast-math TU (`*_wmma*.hip`: -ffast-math -ffp-contract=fast).
//
//   k_nc_gdp_wy_wmma<HR> : grid (nh [+ stall padding], num_seqs), block 128 (4 waves); sweeps the chunks of one
//                          (sequence, head). Math and layouts: nemochonk_gdp_wmma.hpp.
//   k_nc_gdp_wy_prep / k_nc_gdp_wy_scan : [NC-W5] 2-pass chunk-parallel variant (H_r = 3), documented at its section below.
//
// The rest of this comment describes k_nc_gdp_wy_wmma.
//
// Per chunk (n_tok <= 16 tokens, M = 16 HR sub-steps, n_sub = HR n_tok valid sub-steps), barriers B0..B5 (LDS-only):
//   B0 | stage raw BF16 k [M][128] / q [16][128] -> LDS (padding rows zero), per-row 1/||x|| (wave butterfly), beta, g
//   B1 | thread 0: inclusive prefix sum G (LDS, M serial adds)
//   B2 | K K^T (lower 16x16 tiles) and Q K^T on single-pass BF16 WMMA (raw BF16 operands => exact products, FP32 sums);
//        L_ij = beta_i rk_i rk_j e^{min(G_i - G_j, 0)} (kk)_ij -> lower triangle of mm;
//        P_tj = rq_t / sqrt(dk) rk_j e^{min(G_jt - G_j, 0)} (qk)_tj (j <= jt = HR t + HR - 1, else 0) -> ps
//   B3 | threads 0..M-1: column j of A = (I + L)^{-1} by exact FP32 forward substitution, stored transposed in the upper
//        triangle of mm (mm[j][i] = A[i][j], i > j; unit diagonal implicit)
//   B4 | -W = -A diag(beta e^G rk) K_raw: (hi, lo) A operand x exact BF16 K -> ws (FP32)
//   B5 | wave w (state rows v in [16 w, 16 w + 16)), registers only:
//          V'  = A diag(beta) V_raw  -  W S^T            (2-term + wmma3)
//          O   = diag(e^{G_jt} rq_t / sqrt(dk)) (Q_raw S^T) + P V'   (2-term + wmma3) -> out (BF16, rows < n_tok)
//          S^T = e^{G_last} S^T + K_raw^T diag(e^{G_last - G_i} rk_i) V'   (2-term)
//          chunk-end state record when tok_state_out[last token] >= 0
//
// Operand layout (gfx12 wave32 16x16x16): A lane l = row l & 15, K elements 8 (l >> 4) .. +8; B lane l = column l & 15,
// same K elements; accumulator lane l = column l & 15, rows 8 (l >> 4) .. +8. An S^T tile (rows k, columns v) held as an
// accumulator is therefore directly the B operand of W S^T / Q S^T, and a V' tile (rows i, columns v) directly the B
// operand of P V' and of the state update.
//
// Fast-math guards: every exp argument is <= 0 by construction (G non-increasing, differences clamped with fminf before
// expf, masked entries selected, never multiplied by zero); log_decay is clamped to >= -1e4 so G stays finite; padding
// sub-steps are exact no-ops (beta = rk = g = 0, zero k / v / q rows selected at load). Register arrays are indexed only
// by fully unrolled compile-time indices (PRIV = 0). Zero spills: loops that index no register array stay rolled
// (`#pragma unroll 1`: W, the U k-steps), and every unrolled S^T / V' iteration ends in reg_fence() (sched_barrier +
// compiler memory fence) so only that iteration's operands are live on top of S^T (64) + V' (24) + O (8) VGPRs.

#include "nemochonk_gdp_wmma.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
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

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kDk        = 128u;
constexpr uint32_t kDv        = 64u;
constexpr uint32_t kCt        = kNcGdpWmmaChunkTokens;  // 16 tokens per chunk
constexpr uint32_t kThreads   = kNcGdpWmmaThreads;      // 128
constexpr uint32_t kWaves     = kThreads / 32u;         // 4 (one 16-row v tile each)
constexpr uint32_t kKS        = kDk + 8u;               // bf16 row stride of the raw K / Q tiles (272 B)
constexpr uint32_t kWS        = kDk + 4u;               // f32 row stride of -W (528 B)
constexpr uint32_t kMaxGridY  = 65535u;
constexpr float    kInvSqrtDk = 0.0883883476483184405f;  // 1 / sqrt(128)
constexpr float    kMinLogDecay = -1.0e4f;
static_assert(kWaves * 16u == kDv, "one 16-row v tile per wave");
static_assert(kDk / 16u == 2u * kWaves, "two 16-column k tiles of W per wave");

__device__ __forceinline__ void gdp_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Register-pressure fence (no instruction): neither the IR passes (memory clobber) nor the machine scheduler
// (sched_barrier 0) may move loads / WMMAs across it, so the operands of an unrolled iteration are only live inside that
// iteration (the persistent set is S^T 64 + V' 24 + O 8 VGPRs; without fences the scheduler hoisted the LDS / global
// gathers of every unrolled iteration and spilled).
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

// c += a * b with two FP32 (hi, lo) operands: ah*bh + ah*bl + al*bh.
__device__ __forceinline__ v8f32 wmma3(v8f32 c, const HL& a, const HL& b) {
    c = wmma_bf16(a.hi, b.hi, c);
    c = wmma_bf16(a.hi, b.lo, c);
    return wmma_bf16(a.lo, b.hi, c);
}

// c += a * b with an FP32 (hi, lo) A operand and an exact BF16 B operand.
__device__ __forceinline__ v8f32 wmma2_a(v8f32 c, const HL& a, v8bf16 b) {
    c = wmma_bf16(a.hi, b, c);
    return wmma_bf16(a.lo, b, c);
}

// c += a * b with an exact BF16 A operand and an FP32 (hi, lo) B operand.
__device__ __forceinline__ v8f32 wmma2_b(v8f32 c, v8bf16 a, const HL& b) {
    c = wmma_bf16(a, b.hi, c);
    return wmma_bf16(a, b.lo, c);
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

__device__ __forceinline__ v8bf16 u4_bf(uint4 u) { return __builtin_bit_cast(v8bf16, u); }

// 8 BF16 bit patterns (element e = K index 8 hh + e) -> one B / A fragment.
__device__ __forceinline__ v8bf16 pack8(const uint32_t (&h)[8]) {
    return u4_bf(make_uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16)));
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return (x < 20.0f) ? log1pf(expf(x)) : x; }

template <uint32_t kHr>
struct GdpLds {
    static constexpr uint32_t kM  = 16u * kHr;  // sub-steps per chunk
    static constexpr uint32_t kMS = kM + 1u;    // f32 row stride of mm (L lower | A^T upper)
    static constexpr uint32_t kPS = kM + 4u;    // f32 row stride of ps (16 B aligned rows)
    __attribute__((aligned(16))) float    ws[kM * kWS];   // -W [M][128]
    __attribute__((aligned(16))) float    ps[kCt * kPS];  // P [16][M]
    __attribute__((aligned(16))) uint16_t kr[kM * kKS];   // raw BF16 k [M][128]
    __attribute__((aligned(16))) uint16_t qr[kCt * kKS];  // raw BF16 q [16][128]
    float mm[kM * kMS];
    float gs[kM];   // g, then inclusive prefix sum G
    float bt[kM];   // sigmoid(beta) (0 on padding)
    float rk[kM];   // 1 / ||k_raw|| (0 on padding)
    float rq[kCt];  // 1 / ||q_raw|| (0 on padding)
};

template <uint32_t kHr>
__global__ __launch_bounds__(kThreads, 1) void k_nc_gdp_wy_wmma(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ decay, const uint16_t* __restrict__ beta, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* state, uint64_t rec_f32, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seq_in, const int32_t* __restrict__ tok_out, uint16_t* __restrict__ out, uint32_t nh,
    float eps, uint32_t dec_stride, uint32_t beta_stride) {
    using Lds                 = GdpLds<kHr>;
    constexpr uint32_t kM     = Lds::kM;
    constexpr uint32_t kMS    = Lds::kMS;
    constexpr uint32_t kPS    = Lds::kPS;
    constexpr uint32_t kRows  = kM + kCt;               // staged rows (k sub-steps, then q tokens)
    constexpr uint32_t kNl    = kHr * (kHr + 1u) / 2u;  // lower K K^T tiles
    constexpr uint32_t kNt    = kNl + kHr;              // + Q K^T tiles
    static_assert(kRows % kWaves == 0u, "staged rows split evenly over the waves");
    __shared__ Lds sm;

    const uint32_t h = blockIdx.x;
    if (h >= nh) return;  // block-uniform stall-avoidance padding, before any barrier
    const uint32_t sq = blockIdx.y;
    const int32_t  t0 = cu_seqlens[sq];
    const int32_t  t1 = cu_seqlens[sq + 1u];
    if (t0 >= t1) return;  // block-uniform

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const uint32_t v0   = w * 16u;  // this wave's state rows / output columns
    const uint32_t vcol = v0 + r16;

    // ---- state S^T tiles: sT[kt] lane = column v = v0 + r16, rows k = 16 kt + 8 hh + e ----
    const uint64_t soff = (uint64_t(h) * kDv + vcol) * kDk + hh * 8u;
    v8f32          sT[8];
    {
        const int32_t rin = seq_in[sq];
#pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            if (rin >= 0) {
                sT[kt] = load8(state + uint64_t(rin) * rec_f32 + soff + kt * 16u);
            } else {
                sT[kt] = zero8();
            }
        }
    }

    const float neg_a = -expf(a_log[h]);
    const float dtb   = dt_bias[h];

    for (int32_t c0 = t0; c0 < t1;) {
        // ---- chunk length: up to 16 tokens, ending at the first tok_state_out >= 0 (wave-uniform in every wave) ----
        const uint32_t n_lim = uint32_t(t1 - c0) < kCt ? uint32_t(t1 - c0) : kCt;
        const bool     marked =
            (lane < n_lim) ? (tok_out[uint32_t(c0) + lane] >= 0) : false;
        const uint32_t mbits = static_cast<uint32_t>(__ballot(marked)) & 0xFFFFu;
        const uint32_t n_tok = mbits != 0u ? (uint32_t(__builtin_ctz(mbits)) + 1u) : n_lim;
        const uint32_t n_sub = n_tok * kHr;
        const uint32_t cu0   = uint32_t(c0);

        gdp_lds_barrier();  // B0: the previous chunk's LDS readers are done

        // ---- stage raw k / q rows + L2 norms + gates (wave w: rows w, w + 4, ...) ----
#pragma unroll 1
        for (uint32_t row = w; row < kRows; row += kWaves) {
            const bool     is_k = row < kM;
            const uint32_t tl   = is_k ? row / kHr : row - kM;
            const uint32_t rr   = is_k ? row - tl * kHr : 0u;
            const bool     ok   = tl < n_tok;
            const uint64_t th   = uint64_t(cu0 + tl) * nh + h;
            uint2          u    = make_uint2(0u, 0u);
            if (ok) {
                const uint16_t* src = is_k ? (k + (th * kHr + rr) * kDk) : (q + th * kDk);
                u                   = *reinterpret_cast<const uint2*>(src + lane * 4u);
            }
            uint16_t* dst = is_k ? (sm.kr + row * kKS) : (sm.qr + tl * kKS);
            *reinterpret_cast<uint2*>(dst + lane * 4u) = u;
            const float x0 = bf_lo(u.x), x1 = bf_hi(u.x), x2 = bf_lo(u.y), x3 = bf_hi(u.y);
            const float ss = wave32_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            if (lane == 0u) {
                const float rn = 1.0f / sqrtf(ss + eps);
                if (is_k) {
                    sm.rk[row] = ok ? rn : 0.0f;
                    sm.bt[row] =
                        ok ? sigmoid_f(bf2f(beta[uint64_t(cu0 + tl) * beta_stride + uint64_t(h) * kHr + rr])) : 0.0f;
                    float g = 0.0f;
                    if (ok && rr == 0u) {
                        const float ld = neg_a * softplus_f(bf2f(decay[uint64_t(cu0 + tl) * dec_stride + h]) + dtb);
                        g              = (ld > kMinLogDecay) ? ld : kMinLogDecay;
                    }
                    sm.gs[row] = g;
                } else {
                    sm.rq[tl] = ok ? rn : 0.0f;
                }
            }
        }
        gdp_lds_barrier();  // B1

        if (tid == 0u) {
            float acc = 0.0f;
#pragma unroll 1
            for (uint32_t j = 0u; j < kM; ++j) {
                acc       = acc + sm.gs[j];
                sm.gs[j] = acc;
            }
        }
        gdp_lds_barrier();  // B2

        // ---- K K^T (lower tiles) and Q K^T on single-pass BF16 WMMA (exact products) ----
#pragma unroll 1
        for (uint32_t u = w; u < kNt; u += kWaves) {  // wave-uniform
            uint32_t ri = 0u, cj = 0u;
            const bool is_kk = u < kNl;
            if (is_kk) {
                uint32_t rem = u;
                while (rem > ri) {
                    rem -= ri + 1u;
                    ++ri;
                }
                cj = rem;
            } else {
                cj = u - kNl;
            }
            const uint16_t* arow = is_kk ? (sm.kr + (ri * 16u + r16) * kKS) : (sm.qr + r16 * kKS);
            const uint16_t* brow = sm.kr + (cj * 16u + r16) * kKS;
            v8f32           acc  = zero8();
#pragma unroll
            for (uint32_t ks = 0u; ks < kDk / 16u; ++ks) {
                const uint4 a = *reinterpret_cast<const uint4*>(arow + ks * 16u + hh * 8u);
                const uint4 b = *reinterpret_cast<const uint4*>(brow + ks * 16u + hh * 8u);
                acc           = wmma_bf16(u4_bf(a), u4_bf(b), acc);
                if (ks & 1u) reg_fence();  // at most 2 k-steps of fragments in flight (S^T stays live: 64 VGPRs)
            }
            const uint32_t col = cj * 16u + r16;
            if (is_kk) {
                const float gj = sm.gs[col], kj = sm.rk[col];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t i = ri * 16u + hh * 8u + e;
                    if (col < i) {
                        const float lv = sm.bt[i] * sm.rk[i] * kj * expf(fminf(sm.gs[i] - gj, 0.0f)) * acc[e];
                        sm.mm[i * kMS + col] = (i < n_sub) ? lv : 0.0f;
                    }
                }
            } else {
                const float gj = sm.gs[col], kj = sm.rk[col];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t t  = hh * 8u + e;
                    const uint32_t jt = kHr * t + kHr - 1u;
                    const float    pv = sm.rq[t] * kInvSqrtDk * kj * expf(fminf(sm.gs[jt] - gj, 0.0f)) * acc[e];
                    sm.ps[t * kPS + col] = (t < n_tok && col <= jt) ? pv : 0.0f;
                }
            }
        }
        gdp_lds_barrier();  // B3

        // ---- A = (I + L)^{-1}: thread j owns column j (exact FP32 forward substitution; A^T in the upper triangle) ----
        if (tid < kM) {
            const uint32_t j = tid;
#pragma unroll 1
            for (uint32_t i = j + 1u; i < kM; ++i) {
                float acc = sm.mm[i * kMS + j];
#pragma unroll 1
                for (uint32_t l = j + 1u; l < i; ++l) acc = fmaf(sm.mm[i * kMS + l], sm.mm[j * kMS + l], acc);
                sm.mm[j * kMS + i] = -acc;
            }
        }
        gdp_lds_barrier();  // B4

        // ---- -W = -A diag(beta e^G rk) K_raw: wave w owns the k column tiles 2w, 2w + 1 ----
        // No register array is indexed here, so both loops stay rolled (one A split + two B gathers live at a time).
#pragma unroll 1
        for (uint32_t ri = 0u; ri < kHr; ++ri) {
            v8f32          acc0 = zero8(), acc1 = zero8();
            const uint32_t i    = ri * 16u + r16;
#pragma unroll 1
            for (uint32_t kj = 0u; kj <= ri; ++kj) {
                v8f32 af;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t j  = kj * 16u + hh * 8u + e;
                    const float    aij = (j < i) ? sm.mm[j * kMS + i] : ((j == i) ? 1.0f : 0.0f);
                    af[e]              = aij * (sm.bt[j] * expf(sm.gs[j]) * sm.rk[j]);
                }
                const HL a = split_hl(af);
                uint32_t b0[8], b1[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint16_t* kr = sm.kr + (kj * 16u + hh * 8u + e) * kKS + 2u * w * 16u + r16;
                    b0[e]              = kr[0];
                    b1[e]              = kr[16];
                }
                acc0 = wmma2_a(acc0, a, pack8(b0));
                acc1 = wmma2_a(acc1, a, pack8(b1));
                reg_fence();
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                float* wr = sm.ws + (ri * 16u + hh * 8u + e) * kWS + 2u * w * 16u + r16;
                wr[0]     = -acc0[e];
                wr[16]    = -acc1[e];
            }
        }
        gdp_lds_barrier();  // B5

        // ---- (a) V' = A diag(beta) V_raw  -  W S^T  (rows i, columns v0 .. v0 + 15) ----
        // it is unrolled (vn[it] is a register array); the kj accumulation loop stays rolled.
        v8f32 vn[kHr];
#pragma unroll
        for (uint32_t it = 0u; it < kHr; ++it) {
            v8f32          acc = zero8();
            const uint32_t i   = it * 16u + r16;
#pragma unroll 1
            for (uint32_t kj = 0u; kj <= it; ++kj) {
                v8f32    af;
                uint32_t vb[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t j   = kj * 16u + hh * 8u + e;
                    const float    aij = (j < i) ? sm.mm[j * kMS + i] : ((j == i) ? 1.0f : 0.0f);
                    af[e]              = aij * sm.bt[j];
                    const uint32_t tl  = j / kHr;
                    const uint32_t rr  = j - tl * kHr;
                    vb[e] = (j < n_sub) ? uint32_t(v[((uint64_t(cu0 + tl) * nh + h) * kHr + rr) * kDv + vcol]) : 0u;
                }
                acc = wmma2_a(acc, split_hl(af), pack8(vb));
                reg_fence();
            }
            vn[it] = acc;
        }

        // ---- (b) O = Q_raw S^T, and V' -= W S^T, sharing each S^T split ----
        // Live per kt iteration: one S^T split (8) + one Q fragment (4), then one W fragment + its split (16) per it.
        v8f32 o = zero8();
#pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const HL    s  = split_hl(sT[kt]);
            const uint4 qa = *reinterpret_cast<const uint4*>(sm.qr + r16 * kKS + kt * 16u + hh * 8u);
            o              = wmma2_b(o, u4_bf(qa), s);
#pragma unroll
            for (uint32_t it = 0u; it < kHr; ++it) {
                const v8f32 wf = load8(sm.ws + (it * 16u + r16) * kWS + kt * 16u + hh * 8u);
                vn[it]         = wmma3(vn[it], split_hl(wf), s);
                reg_fence();
            }
        }

        // ---- (c) O = diag(e^{G_jt} rq_t / sqrt(dk)) O + P V' -> out ----
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t  = hh * 8u + e;
            const float    sc = sm.rq[t] * kInvSqrtDk * expf(sm.gs[kHr * t + kHr - 1u]);
            o[e]              = (t < n_tok) ? o[e] * sc : 0.0f;
        }
#pragma unroll
        for (uint32_t it = 0u; it < kHr; ++it) {
            const v8f32 pf = load8(sm.ps + r16 * kPS + it * 16u + hh * 8u);
            o              = wmma3(o, split_hl(pf), split_hl(vn[it]));
            reg_fence();
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hh * 8u + e;
            if (t < n_tok) out[(uint64_t(cu0 + t) * nh + h) * kDv + vcol] = f2bf_rne(o[e]);
        }

        // ---- (d) S^T = e^{G_last} S^T + K_raw^T diag(e^{G_last - G_i} rk_i) V' ----
        const float g_last = sm.gs[n_sub - 1u];
        const float e_last = expf(g_last);
#pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sT[kt][e] *= e_last;
        }
#pragma unroll
        for (uint32_t it = 0u; it < kHr; ++it) {
            v8f32 vd;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i  = it * 16u + hh * 8u + e;
                const float    dv = expf(fminf(g_last - sm.gs[i], 0.0f)) * sm.rk[i];
                vd[e]             = (i < n_sub) ? vn[it][e] * dv : 0.0f;
            }
            const HL b = split_hl(vd);
#pragma unroll
            for (uint32_t kt = 0u; kt < 8u; ++kt) {  // one 8-element K^T gather live at a time (was hoisted: 3 x 8 x 8)
                uint32_t ka[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) ka[e] = sm.kr[(it * 16u + hh * 8u + e) * kKS + kt * 16u + r16];
                sT[kt] = wmma2_b(sT[kt], pack8(ka), b);
                reg_fence();
            }
        }

        // ---- (e) chunk-end state record ----
        const int32_t ro = tok_out[cu0 + n_tok - 1u];
        if (ro >= 0) {
            float* dp = state + uint64_t(ro) * rec_f32 + soff;
#pragma unroll
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                *reinterpret_cast<float4*>(dp + kt * 16u)      = make_float4(sT[kt][0], sT[kt][1], sT[kt][2], sT[kt][3]);
                *reinterpret_cast<float4*>(dp + kt * 16u + 4u) = make_float4(sT[kt][4], sT[kt][5], sT[kt][6], sT[kt][7]);
            }
        }
        c0 += int32_t(n_tok);
    }
}

// =====================================================================================================================
// [NC-W5] 2-pass chunk-parallel WY prefill (H_r = 3; math: nemochonk_gdp_wmma.hpp)
// =====================================================================================================================
//   k_nc_gdp_wy_prep : grid (chunk slots [+ stall padding], nh), 128 threads -> one workspace record per (chunk, head)
//   k_nc_gdp_wy_scan : grid (nh * 4 [+ stall padding], num_seqs), 128 threads; a block owns 16 state rows (v0 .. v0 + 15)
//                      and wave w holds the S^T tiles k in [32 w, 32 w + 32) in registers across all chunks
//
// "Row tile" rt of the stacked matrices: rt = 0..2 = sub-steps 16 rt .. 16 rt + 15, rt = 3 = the 16 output tokens. The
// tile list u = 0..8 -> (rt, cj) with cj <= min(rt, 2) covers the lower triangle of the 48 x 48 block (u = 0..5) and the
// full 16 x 48 output row (u = 6..8), so tile u of row rt starts at rt (rt + 1) / 2.
//
// Workspace record (F32, kW5RecF32 = 2400): 9 tiles [16 rows][16 cols] of [A B ; P A B] (row-major: 8 contiguous floats
// are one A-operand fragment), then G [16 tokens], rk [48 sub-steps], rq [16 tokens]. Every element is written by pass 1
// for every non-empty chunk (padding rows as zeros), so pass 2 never reads uninitialized workspace.
//
// Every mask is a SELECT (never a multiply by zero), every exp argument is <= 0, and register arrays are only indexed by
// fully unrolled constants. Barriers are LDS-only; all branches around WMMA / shuffles / barriers are wave-uniform.
constexpr uint32_t kW5Hr     = 3u;
constexpr uint32_t kW5Ct     = kNcGdpW5ChunkTokens;                // 16
constexpr uint32_t kW5M      = kW5Hr * kW5Ct;                      // 48 sub-steps
constexpr uint32_t kW5Rows   = kW5M + kW5Ct;                       // 64 stacked rows (K | Q)
constexpr uint32_t kW5Tiles  = 9u;
constexpr uint32_t kW5TileF  = 256u;
constexpr uint32_t kW5LS     = kW5M + 4u;                          // F32 row stride of L | P and A^T (208 B)
constexpr uint32_t kW5OffG   = kW5Tiles * kW5TileF;                // G [16]
constexpr uint32_t kW5OffR   = kW5OffG + kW5Ct;                    // rk [48] | rq [16]
constexpr uint32_t kW5RecF32 = static_cast<uint32_t>(kNcGdpW5RecordBytes / 4u);
static_assert(kW5OffR + kW5Rows <= kW5RecF32, "workspace record too small");
static_assert(kNcGdpW5VSplits * 16u == kDv, "one 16-row v tile per scan block");

// Tile index u -> (row tile, column tile); see above.
__device__ __forceinline__ void w5_tile(uint32_t u, uint32_t& rt, uint32_t& cj) {
    rt = u >= 6u ? 3u : (u >= 3u ? 2u : (u >= 1u ? 1u : 0u));
    cj = u - rt * (rt + 1u) / 2u;
}

__device__ __forceinline__ uint32_t w5_seq_chunks(int32_t t0, int32_t t1) {
    return t1 > t0 ? (static_cast<uint32_t>(t1 - t0) + kW5Ct - 1u) / kW5Ct : 0u;
}

// Chunk slot g -> first token and length; false for slots past the last chunk (stall / upper-bound padding).
__device__ __forceinline__ bool w5_locate_chunk(const int32_t* __restrict__ cu, uint32_t num_seqs, uint32_t g, uint32_t& c0,
                                                uint32_t& n_tok) {
    uint32_t base = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  t0 = cu[s];
        const int32_t  t1 = cu[s + 1u];
        const uint32_t nc = w5_seq_chunks(t0, t1);
        if (g < base + nc) {
            c0                  = static_cast<uint32_t>(t0) + (g - base) * kW5Ct;
            const uint32_t left = static_cast<uint32_t>(t1) - c0;
            n_tok               = left < kW5Ct ? left : kW5Ct;
            return true;
        }
        base += nc;
    }
    return false;
}

// Exact 3-way BF16 split x = hi + mi + lo, as packed words (4 lanes of 2 BF16 each). hi = RNE8(x) leaves a remainder of
// <= 16 significant bits and mi = RNE8(x - hi) one of <= 8, so lo is exact (barring BF16 underflow). The conversions are
// integer bit math; reassociating (x - hi) - mi is harmless because hi + mi is a multiple of ulp(x) and representable.
struct U3 {
    uint4 hi;
    uint4 mi;
    uint4 lo;
};

__device__ __forceinline__ U3 split3(v8f32 x) {
    uint32_t h[4], m[4], l[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float    x0 = x[2u * p], x1 = x[2u * p + 1u];
        const uint32_t h0 = f2bf_rne(x0), h1 = f2bf_rne(x1);
        const float    r0 = x0 - __uint_as_float(h0 << 16), r1 = x1 - __uint_as_float(h1 << 16);
        const uint32_t m0 = f2bf_rne(r0), m1 = f2bf_rne(r1);
        h[p]              = h0 | (h1 << 16);
        m[p]              = m0 | (m1 << 16);
        l[p]              = bf_pack2(r0 - __uint_as_float(m0 << 16), r1 - __uint_as_float(m1 << 16));
    }
    U3 r;
    r.hi = make_uint4(h[0], h[1], h[2], h[3]);
    r.mi = make_uint4(m[0], m[1], m[2], m[3]);
    r.lo = make_uint4(l[0], l[1], l[2], l[3]);
    return r;
}

// c += a * b, exact BF16 A operand x exact 3-way split B operand (every product exact, FP32 accumulation).
__device__ __forceinline__ v8f32 wmma3_exact(v8f32 c, v8bf16 a, const U3& b) {
    c = wmma_bf16(a, u4_bf(b.lo), c);
    c = wmma_bf16(a, u4_bf(b.mi), c);
    return wmma_bf16(a, u4_bf(b.hi), c);
}

// c += a * b with two split F32 operands: the 6 terms down to 2^-16 (mi * lo, lo * mi, lo * lo are <= ~2^-26 relative).
__device__ __forceinline__ v8f32 wmma6(v8f32 c, const U3& a, const U3& b) {
    c = wmma_bf16(u4_bf(a.mi), u4_bf(b.mi), c);
    c = wmma_bf16(u4_bf(a.lo), u4_bf(b.hi), c);
    c = wmma_bf16(u4_bf(a.hi), u4_bf(b.lo), c);
    c = wmma_bf16(u4_bf(a.mi), u4_bf(b.hi), c);
    c = wmma_bf16(u4_bf(a.hi), u4_bf(b.mi), c);
    return wmma_bf16(u4_bf(a.hi), u4_bf(b.hi), c);
}

__device__ __forceinline__ void store8(float* p, v8f32 x) {
    *reinterpret_cast<float4*>(p)     = make_float4(x[0], x[1], x[2], x[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(x[4], x[5], x[6], x[7]);
}

__device__ __forceinline__ float dot8(v8f32 a, v8f32 b, float acc) {
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) acc = fmaf(a[e], b[e], acc);
    return acc;
}

// ---------------------------------------------------------------------------------------------------------------------
// Pass 1
// ---------------------------------------------------------------------------------------------------------------------
struct W5PrepLds {
    union {
        __attribute__((aligned(16))) uint16_t raw[kW5Rows * kKS];  // stages 1-2: raw BF16 K [48][128] | Q [16][128]
        __attribute__((aligned(16))) float    at[kW5M * kW5LS];    // stages 3-4: A^T (row j = column j of A)
    };
    __attribute__((aligned(16))) float lp[kW5Rows * kW5LS];        // L [48][48] (strictly lower, rest 0) | P [16][48]
    float gt[kW5Ct];                                               // G after each token (inclusive prefix sum)
    float rk[kW5Rows];                                             // 1 / ||k|| [48] | 1 / ||q|| [16], 0 on padding
    float bt[kW5M];                                                // sigmoid(beta), 0 on padding
};
static_assert(sizeof(W5PrepLds) <= 32768u, "pass 1 must stay within half of the 64 KiB LDS");

__global__ __launch_bounds__(kThreads, 1) void k_nc_gdp_wy_prep(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ decay,
    const uint16_t* __restrict__ beta, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const int32_t* __restrict__ cu_seqlens, float* __restrict__ ws, uint32_t num_seqs, uint32_t nh, float eps,
    uint32_t dec_stride, uint32_t beta_stride) {
    __shared__ W5PrepLds sm;
    const uint32_t       h  = blockIdx.y;
    uint32_t             c0 = 0u, n_tok = 0u;
    if (!w5_locate_chunk(cu_seqlens, num_seqs, blockIdx.x, c0, n_tok)) return;  // block-uniform, before any barrier
    const uint32_t n_sub = n_tok * kW5Hr;
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t r16   = lane & 15u;
    const uint32_t hh    = lane >> 4;

    // ---- stage 1: raw rows (wave w: rows w, w + 4, ...; all loads issued before the first use), norms, gates ----
    {
        uint2 u[kW5Rows / kWaves];
#pragma unroll
        for (uint32_t n = 0u; n < kW5Rows / kWaves; ++n) {
            const uint32_t row = n * kWaves + w;
            const bool     isk = row < kW5M;
            const uint32_t tl  = isk ? row / kW5Hr : row - kW5M;
            u[n]               = make_uint2(0u, 0u);
            if (tl < n_tok) {
                const uint64_t  th  = uint64_t(c0 + tl) * nh + h;
                const uint16_t* src = isk ? k + (th * kW5Hr + (row - tl * kW5Hr)) * kDk : q + th * kDk;
                u[n]                = *reinterpret_cast<const uint2*>(src + lane * 4u);
            }
        }
#pragma unroll
        for (uint32_t n = 0u; n < kW5Rows / kWaves; ++n) {
            const uint32_t row = n * kWaves + w;
            const uint32_t tl  = row < kW5M ? row / kW5Hr : row - kW5M;
            const float    x0 = bf_lo(u[n].x), x1 = bf_hi(u[n].x), x2 = bf_lo(u[n].y), x3 = bf_hi(u[n].y);
            *reinterpret_cast<uint2*>(sm.raw + row * kKS + lane * 4u) = u[n];
            const float ss = wave32_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            if (lane == 0u) sm.rk[row] = tl < n_tok ? 1.0f / sqrtf(ss + eps) : 0.0f;
        }
    }
    if (w == 0u) {
        float g = 0.0f;
        if (lane < n_tok) {
            const float ld =
                -expf(a_log[h]) * softplus_f(bf2f(decay[uint64_t(c0 + lane) * dec_stride + h]) + dt_bias[h]);
            g = (ld > kMinLogDecay) ? ld : kMinLogDecay;
        }
#pragma unroll
        for (uint32_t d = 1u; d < kW5Ct; d <<= 1) {  // inclusive scan over the 16 tokens (all 32 lanes shuffle)
            const float up = __shfl_up(g, d, 32);
            if (lane >= d) g += up;
        }
        if (lane < kW5Ct) sm.gt[lane] = g;
    }
    if (tid < kW5M) {
        const uint32_t tl = tid / kW5Hr;
        float          b  = 0.0f;
        if (tl < n_tok) {
            b = sigmoid_f(bf2f(beta[uint64_t(c0 + tl) * beta_stride + uint64_t(h) * kW5Hr + (tid - tl * kW5Hr)]));
        }
        sm.bt[tid] = b;
    }
    gdp_lds_barrier();

    // ---- stage 2: K K^T -> L, Q K^T -> P (exact BF16 products); padding rows and the upper triangle are stored as 0 ----
#pragma unroll 1
    for (uint32_t u = w; u < kW5Tiles; u += kWaves) {  // wave-uniform
        uint32_t rt, cj;
        w5_tile(u, rt, cj);
        const uint16_t* arow = sm.raw + (rt * 16u + r16) * kKS + hh * 8u;
        const uint16_t* brow = sm.raw + (cj * 16u + r16) * kKS + hh * 8u;
        v8f32           acc  = zero8();
#pragma unroll
        for (uint32_t ks = 0u; ks < kDk / 16u; ++ks) {
            acc = wmma_bf16(u4_bf(*reinterpret_cast<const uint4*>(arow + ks * 16u)),
                            u4_bf(*reinterpret_cast<const uint4*>(brow + ks * 16u)), acc);
        }
        const uint32_t col = cj * 16u + r16;
        const float    gj = sm.gt[col / kW5Hr], kj = sm.rk[col];
        const bool     isk = rt < 3u;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i  = rt * 16u + hh * 8u + e;
            const uint32_t tl = isk ? i / kW5Hr : i - kW5M;
            const bool     on = tl < n_tok && (isk ? col < i : col < (tl + 1u) * kW5Hr);
            const float    sc = isk ? sm.bt[i] : kInvSqrtDk;
            const float    x  = sc * sm.rk[i] * kj * expf(fminf(sm.gt[tl] - gj, 0.0f)) * acc[e];
            sm.lp[i * kW5LS + col] = on ? x : 0.0f;
        }
    }
    gdp_lds_barrier();  // raw is dead from here on: A^T reuses its storage

    // ---- stage 3: A = (I + L)^{-1}, exact FP32 forward substitution, thread j owns column j (row j of A^T) ----
    //      A[i][j] = -sum_{l = j}^{i - 1} L[i][l] A[l][j]; whole groups of 8 are summed because L[i][l >= i] = 0 and
    //      A^T[j][l < j] = 0, A^T[j][l >= i] = 0 (initialized below, not written yet).
    if (tid < kW5M) {
        const uint32_t j  = tid;
        float*         aj = sm.at + j * kW5LS;
#pragma unroll
        for (uint32_t g = 0u; g < kW5M / 8u; ++g) {
            v8f32 x;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) x[e] = (g * 8u + e == j) ? 1.0f : 0.0f;
            store8(aj + g * 8u, x);
        }
#pragma unroll 1
        for (uint32_t i = j + 1u; i < n_sub; ++i) {
            const float*   li  = sm.lp + i * kW5LS;
            const uint32_t ge  = (i - 1u) >> 3;
            float          acc = 0.0f;
#pragma unroll 1
            for (uint32_t g = j >> 3; g <= ge; ++g) acc = dot8(load8(li + g * 8u), load8(aj + g * 8u), acc);
            aj[i] = -acc;
        }
    }
    gdp_lds_barrier();

    // ---- stage 4: [A B ; P A B] tiles + gates -> workspace ----
    float* rec = ws + (uint64_t(blockIdx.x) * nh + h) * kW5RecF32;
#pragma unroll 1
    for (uint32_t u = w; u < kW5Tiles; u += kWaves) {  // wave-uniform
        uint32_t rt, cj;
        w5_tile(u, rt, cj);
        const uint32_t row = rt * 16u + r16;
        const uint32_t j0  = cj * 16u + hh * 8u;
        v8f32          x   = zero8();
        if (rt < 3u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) x[e] = sm.at[(j0 + e) * kW5LS + row];
        } else {
            const float* pr = sm.lp + row * kW5LS;
#pragma unroll 1
            for (uint32_t g = 0u; g < kW5M / 8u; ++g) {
                const v8f32 p = load8(pr + g * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) x[e] = dot8(p, load8(sm.at + (j0 + e) * kW5LS + g * 8u), x[e]);
            }
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) x[e] *= sm.bt[j0 + e];
        store8(rec + u * kW5TileF + r16 * 16u + hh * 8u, x);
    }
    if (tid < kW5Ct) rec[kW5OffG + tid] = sm.gt[tid];
    if (tid < kW5Rows) rec[kW5OffR + tid] = sm.rk[tid];
}

// ---------------------------------------------------------------------------------------------------------------------
// Pass 2
// ---------------------------------------------------------------------------------------------------------------------
// Fragments exchanged between waves are stored in lane order (same lane of the reader = same tile position).
struct W5ScanLds {
    __attribute__((aligned(16))) uint16_t kr[kW5M * kKS];  // raw BF16 K; wave w only touches its columns [32 w, 32 w + 32)
    union {
        __attribute__((aligned(16))) float xp[kWaves * 3u * kW5TileF];  // partial [K ; Q] S^T tiles of the OTHER row tiles
        __attribute__((aligned(16))) float vp[3u * kW5TileF];           // V' (xp is dead once every wave has summed)
    };
    __attribute__((aligned(16))) uint32_t rs[3u * 32u * 12u];           // R, already split (hi | mi | lo)
    float gt[kW5Ct];
    float rk[kW5Rows];
};
static_assert(sizeof(W5ScanLds) <= 32768u, "pass 2 must stay within half of the 64 KiB LDS");

// xp slot of the partial that wave `from` computed for row tile `rt` (rt != from).
__device__ __forceinline__ uint32_t w5_xp_slot(uint32_t from, uint32_t rt) { return from * 3u + rt - (rt > from ? 1u : 0u); }

// Per chunk (barriers B0..B3):
//   B0 | load the record gates, tile row w of [A B ; P A B], raw v rows, and [K ; Q] columns [32 w, 32 w + 32);
//        partial X_w = [K ; Q][:, 32 w ..] S^T for all 4 row tiles; own row tile stays in registers, the others -> xp
//   B1 | wave w sums row tile w over the waves. w < 3: R = V_raw - e^G rk X -> split -> rs.  w = 3: O = d (Q S^T)
//   B2 | row tile w of [A B ; P A B] R.  w < 3: V' -> vp.  w = 3: O += ... -> out
//   B3 | S^T update of the own tiles, once per marked token (record) and once for the chunk end (running state)
__global__ __launch_bounds__(kThreads, 1) void k_nc_gdp_wy_scan(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ ws, float* state, uint64_t rec_f32, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seq_in, const int32_t* __restrict__ tok_out, uint16_t* __restrict__ out, uint32_t nh) {
    __shared__ W5ScanLds sm;
    if (blockIdx.x >= nh * kNcGdpW5VSplits) return;  // block-uniform stall-avoidance padding, before any barrier
    const uint32_t h  = blockIdx.x / kNcGdpW5VSplits;
    const uint32_t v0 = (blockIdx.x - h * kNcGdpW5VSplits) * 16u;
    const uint32_t sq = blockIdx.y;
    const int32_t  t0 = cu_seqlens[sq];
    const int32_t  t1 = cu_seqlens[sq + 1u];
    if (t0 >= t1) return;  // block-uniform

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const uint32_t vcol = v0 + r16;
    const uint32_t kc   = w * 32u + hh * 8u;       // first k column of this lane's [K ; Q] fragments (+16 for tile 1)
    const uint32_t cj_n = w < 3u ? w + 1u : 3u;    // non-zero column tiles of row tile w

    uint32_t slot = 0u;  // chunk slot of the sequence's first chunk (same enumeration as w5_locate_chunk)
    for (uint32_t s = 0u; s < sq; ++s) slot += w5_seq_chunks(cu_seqlens[s], cu_seqlens[s + 1u]);

    // ---- S^T tiles: lane = state row vcol, elements k = 32 w + 16 kk + 8 hh + e ----
    const uint64_t soff = (uint64_t(h) * kDv + vcol) * kDk + kc;
    const int32_t  rin  = seq_in[sq];
    v8f32          sT[2];
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        sT[kk] = zero8();
        if (rin >= 0) sT[kk] = load8(state + uint64_t(rin) * rec_f32 + soff + kk * 16u);
    }

    const uint32_t tend = static_cast<uint32_t>(t1);
    for (uint32_t c0 = static_cast<uint32_t>(t0); c0 < tend; c0 += kW5Ct, ++slot) {
        const uint32_t n_tok = tend - c0 < kW5Ct ? tend - c0 : kW5Ct;
        const uint32_t n_sub = n_tok * kW5Hr;
        const float*   rec   = ws + (uint64_t(slot) * nh + h) * kW5RecF32;

        gdp_lds_barrier();  // B0: the previous chunk's LDS readers are done

        // ---- global loads of the chunk (all issued before the first use; `tf` loaded after B2 to save 24 VGPRs) ----
        const bool mark = lane < n_tok ? tok_out[c0 + lane] >= 0 : false;
        uint4 xf[8];  // [row tile][kk]
#pragma unroll
        for (uint32_t rt = 0u; rt < 4u; ++rt) {
            const uint32_t i  = rt * 16u + r16;
            const uint32_t tl = rt < 3u ? i / kW5Hr : r16;
            xf[2u * rt]       = make_uint4(0u, 0u, 0u, 0u);
            xf[2u * rt + 1u]  = make_uint4(0u, 0u, 0u, 0u);
            if (tl < n_tok) {
                const uint64_t  th  = uint64_t(c0 + tl) * nh + h;
                const uint16_t* src = (rt < 3u ? k + (th * kW5Hr + (i - tl * kW5Hr)) * kDk : q + th * kDk) + kc;
                xf[2u * rt]         = *reinterpret_cast<const uint4*>(src);
                xf[2u * rt + 1u]    = *reinterpret_cast<const uint4*>(src + 16u);
            }
        }
        float vr[8];  // raw v of sub-steps 16 w + 8 hh + e (w < 3)
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i  = w * 16u + hh * 8u + e;
            const uint32_t tl = i / kW5Hr;
            vr[e]             = 0.0f;
            if (i < n_sub) vr[e] = bf2f(v[((uint64_t(c0 + tl) * nh + h) * kW5Hr + (i - tl * kW5Hr)) * kDv + vcol]);
        }
        if (tid < kW5Ct) sm.gt[tid] = rec[kW5OffG + tid];
        if (tid < kW5Rows) sm.rk[tid] = rec[kW5OffR + tid];
#pragma unroll
        for (uint32_t rt = 0u; rt < 3u; ++rt) {
            uint16_t* dst                       = sm.kr + (rt * 16u + r16) * kKS + kc;
            *reinterpret_cast<uint4*>(dst)      = xf[2u * rt];
            *reinterpret_cast<uint4*>(dst + 16) = xf[2u * rt + 1u];
        }

        // ---- partial [K ; Q] S^T over this wave's 32 k columns ----
        v8f32 xa[4];
#pragma unroll
        for (uint32_t rt = 0u; rt < 4u; ++rt) xa[rt] = zero8();
#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; ++kk) {
            const U3 s = split3(sT[kk]);
#pragma unroll
            for (uint32_t rt = 0u; rt < 4u; ++rt) xa[rt] = wmma3_exact(xa[rt], u4_bf(xf[2u * rt + kk]), s);
        }
        v8f32 x = zero8();
#pragma unroll
        for (uint32_t rt = 0u; rt < 4u; ++rt) {
            if (rt == w) {
                x = xa[rt];
            } else {
                store8(sm.xp + w5_xp_slot(w, rt) * kW5TileF + lane * 8u, xa[rt]);
            }
        }
        gdp_lds_barrier();  // B1

        // ---- row tile w: sum the 4 partials, then R (w < 3) or the scaled Q S^T (w = 3) ----
#pragma unroll
        for (uint32_t dw = 1u; dw < kWaves; ++dw) {
            const v8f32 y = load8(sm.xp + w5_xp_slot((w + dw) & 3u, w) * kW5TileF + lane * 8u);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) x[e] += y[e];
        }
        if (w < 3u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = w * 16u + hh * 8u + e;
                const float    r = vr[e] - expf(sm.gt[i / kW5Hr]) * sm.rk[i] * x[e];
                x[e]             = i < n_sub ? r : 0.0f;
            }
            const U3 r3 = split3(x);
            uint4*   rp = reinterpret_cast<uint4*>(sm.rs + (w * 32u + lane) * 12u);
            rp[0]       = r3.hi;
            rp[1]       = r3.mi;
            rp[2]       = r3.lo;
            x           = zero8();
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t  = hh * 8u + e;
                const float    sc = sm.rk[kW5M + t] * kInvSqrtDk * expf(sm.gt[t]);
                x[e]              = t < n_tok ? x[e] * sc : 0.0f;
            }
        }
        gdp_lds_barrier();  // B2

        // ---- x += (row tile w of [A B ; P A B]) R ----
#pragma unroll
        for (uint32_t cj = 0u; cj < 3u; ++cj) {
            if (cj < cj_n) {  // wave-uniform
                const v8f32  tf_cj = load8(rec + (w * (w + 1u) / 2u + cj) * kW5TileF + r16 * 16u + hh * 8u);
                const uint4* rp    = reinterpret_cast<const uint4*>(sm.rs + (cj * 32u + lane) * 12u);
                U3           r3;
                r3.hi = rp[0];
                r3.mi = rp[1];
                r3.lo = rp[2];
                x     = wmma6(x, split3(tf_cj), r3);
                reg_fence();
            }
        }
        if (w < 3u) {
            store8(sm.vp + w * kW5TileF + lane * 8u, x);
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = hh * 8u + e;
                if (t < n_tok) out[(uint64_t(c0 + t) * nh + h) * kDv + vcol] = f2bf_rne(x[e]);
            }
        }
        gdp_lds_barrier();  // B3

        // ---- state after token t, from the chunk's input state, for every marked token and (last) the chunk end ----
        v8f32    sn[2] = {sT[0], sT[1]};
        uint32_t todo  = (static_cast<uint32_t>(__ballot(mark)) & 0xFFFFu) | (1u << (n_tok - 1u));  // wave-uniform, != 0
        for (; todo != 0u; todo &= todo - 1u) {
            const uint32_t t    = static_cast<uint32_t>(__builtin_ctz(todo));
            const float    gref = sm.gt[t];
            const float    eg   = expf(gref);
#pragma unroll
            for (uint32_t kk = 0u; kk < 2u; ++kk) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) sn[kk][e] = sT[kk][e] * eg;
            }
#pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                v8f32 b = load8(sm.vp + it * kW5TileF + lane * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t i  = it * 16u + hh * 8u + e;
                    const uint32_t tl = i / kW5Hr;
                    const float    u  = expf(fminf(gref - sm.gt[tl], 0.0f)) * sm.rk[i];
                    b[e]              = tl <= t ? b[e] * u : 0.0f;
                }
                const U3 b3 = split3(b);
#pragma unroll
                for (uint32_t kk = 0u; kk < 2u; ++kk) {
                    uint32_t ka[8];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        ka[e] = sm.kr[(it * 16u + hh * 8u + e) * kKS + w * 32u + kk * 16u + r16];
                    }
                    sn[kk] = wmma3_exact(sn[kk], pack8(ka), b3);
                }
                reg_fence();
            }
            const int32_t ro = tok_out[c0 + t];
            if (ro >= 0) {
                float* dp = state + uint64_t(ro) * rec_f32 + soff;
                store8(dp, sn[0]);
                store8(dp + 16, sn[1]);
            }
        }
        sT[0] = sn[0];
        sT[1] = sn[1];
    }
}

// =====================================================================================================================
// [NC-W10] 2-WG/CU V-split GDP WY scan (`kVSplits` = 4 or 8, 16 or 8 state rows/block; 0-bit identical to
// k_nc_gdp_wy_scan):
//   * `kVSplits = 8` launches `nh * 8 = 96` blocks at TP=2 (`nh = 12`), filling all 64 gfx1201 CUs (was 48 blocks ->
//     25% idle!) and running 2 WGs/CU (`__launch_bounds__(128, 2)`, LDS 30,272 B <= 32 KiB) to hide the 4 barriers
//     and global memory latency per chunk.
//   * Prefetches `rec` tiles (`tf[0..cj_n-1]`) right after B1 (when `xf`/`xa` = 64 VGPRs are dead) so global reads
//     overlap the `sm.xp` reduction, `expf`, `split3(R)`, `sm.rs` stores, and B2.
//   * Reuses the wave's `tok_out` load (`ro_lane`) via `__shfl` in the state-update loop (zero redundant global load).
// =====================================================================================================================
template <uint32_t kVSplits>
__global__ __launch_bounds__(kThreads, 2) void k_nc_gdp_wy_scan_w10(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ ws, float* state, uint64_t rec_f32, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seq_in, const int32_t* __restrict__ tok_out, uint16_t* __restrict__ out, uint32_t nh) {
    static_assert(kVSplits == 4u || kVSplits == 8u, "kVSplits must be 4 or 8");
    constexpr uint32_t kVTile = kDv / kVSplits;
    __shared__ W5ScanLds sm;
    if (blockIdx.x >= nh * kVSplits) return;  // block-uniform stall-avoidance padding, before any barrier
    const uint32_t h  = blockIdx.x / kVSplits;
    const uint32_t v0 = (blockIdx.x - h * kVSplits) * kVTile;
    const uint32_t sq = blockIdx.y;
    const int32_t  t0 = cu_seqlens[sq];
    const int32_t  t1 = cu_seqlens[sq + 1u];
    if (t0 >= t1) return;  // block-uniform

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const bool     v_ok = (kVSplits == 4u) || (r16 < kVTile);
    const uint32_t vcol = v0 + (v_ok ? r16 : 0u);
    const uint32_t kc   = w * 32u + hh * 8u;
    const uint32_t cj_n = w < 3u ? w + 1u : 3u;

    uint32_t slot = 0u;
    for (uint32_t s = 0u; s < sq; ++s) slot += w5_seq_chunks(cu_seqlens[s], cu_seqlens[s + 1u]);

    const uint64_t soff = (uint64_t(h) * kDv + vcol) * kDk + kc;
    const int32_t  rin  = seq_in[sq];
    v8f32          sT[2];
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        sT[kk] = zero8();
        if (rin >= 0 && v_ok) sT[kk] = load8(state + uint64_t(rin) * rec_f32 + soff + kk * 16u);
    }

    const uint32_t tend = static_cast<uint32_t>(t1);
    for (uint32_t c0 = static_cast<uint32_t>(t0); c0 < tend; c0 += kW5Ct, ++slot) {
        const uint32_t n_tok = tend - c0 < kW5Ct ? tend - c0 : kW5Ct;
        const uint32_t n_sub = n_tok * kW5Hr;
        const float*   rec   = ws + (uint64_t(slot) * nh + h) * kW5RecF32;

        gdp_lds_barrier();  // B0

        const int32_t ro_lane = lane < n_tok ? tok_out[c0 + lane] : -1;
        const bool    mark    = ro_lane >= 0;
        uint4         xf[8];
#pragma unroll
        for (uint32_t rt = 0u; rt < 4u; ++rt) {
            const uint32_t i  = rt * 16u + r16;
            const uint32_t tl = rt < 3u ? i / kW5Hr : r16;
            xf[2u * rt]       = make_uint4(0u, 0u, 0u, 0u);
            xf[2u * rt + 1u]  = make_uint4(0u, 0u, 0u, 0u);
            if (tl < n_tok) {
                const uint64_t  th  = uint64_t(c0 + tl) * nh + h;
                const uint16_t* src = (rt < 3u ? k + (th * kW5Hr + (i - tl * kW5Hr)) * kDk : q + th * kDk) + kc;
                xf[2u * rt]         = *reinterpret_cast<const uint4*>(src);
                xf[2u * rt + 1u]    = *reinterpret_cast<const uint4*>(src + 16u);
            }
        }
        float vr[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i  = w * 16u + hh * 8u + e;
            const uint32_t tl = i / kW5Hr;
            vr[e]             = 0.0f;
            if (i < n_sub && v_ok) {
                vr[e] = bf2f(v[((uint64_t(c0 + tl) * nh + h) * kW5Hr + (i - tl * kW5Hr)) * kDv + vcol]);
            }
        }
        if (tid < kW5Ct) sm.gt[tid] = rec[kW5OffG + tid];
        if (tid < kW5Rows) sm.rk[tid] = rec[kW5OffR + tid];
#pragma unroll
        for (uint32_t rt = 0u; rt < 3u; ++rt) {
            uint16_t* dst                       = sm.kr + (rt * 16u + r16) * kKS + kc;
            *reinterpret_cast<uint4*>(dst)      = xf[2u * rt];
            *reinterpret_cast<uint4*>(dst + 16) = xf[2u * rt + 1u];
        }

        v8f32 xa[4];
#pragma unroll
        for (uint32_t rt = 0u; rt < 4u; ++rt) xa[rt] = zero8();
#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; ++kk) {
            const U3 s = split3(sT[kk]);
#pragma unroll
            for (uint32_t rt = 0u; rt < 4u; ++rt) xa[rt] = wmma3_exact(xa[rt], u4_bf(xf[2u * rt + kk]), s);
        }
        v8f32 x = zero8();
#pragma unroll
        for (uint32_t rt = 0u; rt < 4u; ++rt) {
            if (rt == w) {
                x = xa[rt];
            } else {
                store8(sm.xp + w5_xp_slot(w, rt) * kW5TileF + lane * 8u, xa[rt]);
            }
        }
        gdp_lds_barrier();  // B1

        // Prefetch `rec` tiles while `xf`/`xa` are dead, overlapping global latency with `sm.xp` sum, `split3`, and B2.
        v8f32 tf[3];
#pragma unroll
        for (uint32_t cj = 0u; cj < 3u; ++cj) {
            if (cj < cj_n) {
                tf[cj] = load8(rec + (w * (w + 1u) / 2u + cj) * kW5TileF + r16 * 16u + hh * 8u);
            } else {
                tf[cj] = zero8();
            }
        }

#pragma unroll
        for (uint32_t dw = 1u; dw < kWaves; ++dw) {
            const v8f32 y = load8(sm.xp + w5_xp_slot((w + dw) & 3u, w) * kW5TileF + lane * 8u);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) x[e] += y[e];
        }
        if (w < 3u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = w * 16u + hh * 8u + e;
                const float    r = vr[e] - expf(sm.gt[i / kW5Hr]) * sm.rk[i] * x[e];
                x[e]             = i < n_sub ? r : 0.0f;
            }
            const U3 r3 = split3(x);
            uint4*   rp = reinterpret_cast<uint4*>(sm.rs + (w * 32u + lane) * 12u);
            rp[0]       = r3.hi;
            rp[1]       = r3.mi;
            rp[2]       = r3.lo;
            x           = zero8();
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t  = hh * 8u + e;
                const float    sc = sm.rk[kW5M + t] * kInvSqrtDk * expf(sm.gt[t]);
                x[e]              = t < n_tok ? x[e] * sc : 0.0f;
            }
        }
        gdp_lds_barrier();  // B2

#pragma unroll
        for (uint32_t cj = 0u; cj < 3u; ++cj) {
            if (cj < cj_n) {
                const uint4* rp = reinterpret_cast<const uint4*>(sm.rs + (cj * 32u + lane) * 12u);
                U3           r3;
                r3.hi = rp[0];
                r3.mi = rp[1];
                r3.lo = rp[2];
                x     = wmma6(x, split3(tf[cj]), r3);
                reg_fence();
            }
        }
        if (w < 3u) {
            store8(sm.vp + w * kW5TileF + lane * 8u, x);
        } else if (v_ok) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = hh * 8u + e;
                if (t < n_tok) out[(uint64_t(c0 + t) * nh + h) * kDv + vcol] = f2bf_rne(x[e]);
            }
        }
        gdp_lds_barrier();  // B3

        v8f32    sn[2] = {sT[0], sT[1]};
        uint32_t todo  = (static_cast<uint32_t>(__ballot(mark)) & 0xFFFFu) | (1u << (n_tok - 1u));
        for (; todo != 0u; todo &= todo - 1u) {
            const uint32_t t    = static_cast<uint32_t>(__builtin_ctz(todo));
            const float    gref = sm.gt[t];
            const float    eg   = expf(gref);
#pragma unroll
            for (uint32_t kk = 0u; kk < 2u; ++kk) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) sn[kk][e] = sT[kk][e] * eg;
            }
#pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                v8f32 b = load8(sm.vp + it * kW5TileF + lane * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t i  = it * 16u + hh * 8u + e;
                    const uint32_t tl = i / kW5Hr;
                    const float    u  = expf(fminf(gref - sm.gt[tl], 0.0f)) * sm.rk[i];
                    b[e]              = tl <= t ? b[e] * u : 0.0f;
                }
                const U3 b3 = split3(b);
#pragma unroll
                for (uint32_t kk = 0u; kk < 2u; ++kk) {
                    uint32_t ka[8];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        ka[e] = sm.kr[(it * 16u + hh * 8u + e) * kKS + w * 32u + kk * 16u + r16];
                    }
                    sn[kk] = wmma3_exact(sn[kk], pack8(ka), b3);
                }
                reg_fence();
            }
            const int32_t ro = __shfl(ro_lane, static_cast<int>(t), 32);
            if (ro >= 0 && v_ok) {
                float* dp = state + uint64_t(ro) * rec_f32 + soff;
                store8(dp, sn[0]);
                store8(dp + 16, sn[1]);
            }
        }
        sT[0] = sn[0];
        sT[1] = sn[1];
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

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }
bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
bool finite_f32(float x) { return x == x && x - x == 0.0f; }

// Argument checks shared by both prefill launchers (the geometry has already been accepted by the caller).
Status check_prefill_args(const char* fn, const DeviceView& q, const DeviceView& k, const DeviceView& v,
                          const DeviceView& decay, const DeviceView& beta, const DeviceView& a_log,
                          const DeviceView& dt_bias, const SlotStateView& ssm_state, const DeviceView& cu_seqlens,
                          const DeviceView& seq_state_in, const DeviceView& tok_state_out, const DeviceView& out,
                          uint32_t num_tokens, uint32_t num_seqs, uint32_t num_heads, uint32_t num_householder,
                          float l2_eps, uint32_t dec_stride, uint32_t beta_stride) {
    auto bad = [fn](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what);
    };
    if (num_heads == 0u || num_heads > 4096u) return bad("num_heads must be in [1, 4096]");
    if (!(l2_eps > 0.0f) || !finite_f32(l2_eps)) return bad("l2_eps must be finite and > 0");
    if (num_seqs == 0u || num_seqs > kMaxGridY) return bad("num_seqs must be in [1, 65535]");
    if (num_tokens > uint32_t(INT32_MAX)) return bad("num_tokens exceeds INT32_MAX");
    if (!fits(cu_seqlens, uint64_t(num_seqs + 1u) * 4u)) return bad("cu_seqlens too small");
    if (!fits(seq_state_in, uint64_t(num_seqs) * 4u)) return bad("seq_state_in too small");
    if (!fits(tok_state_out, uint64_t(num_tokens) * 4u)) return bad("tok_state_out too small");
    if (dec_stride < num_heads || beta_stride < num_heads * num_householder) {
        return bad("decay / beta row stride too small");
    }
    const uint64_t th         = uint64_t(num_tokens) * num_heads;
    const uint64_t thr        = th * num_householder;
    const uint64_t dec_bytes  = ((uint64_t(num_tokens) - 1u) * dec_stride + num_heads) * 2u;
    const uint64_t beta_bytes = ((uint64_t(num_tokens) - 1u) * beta_stride + uint64_t(num_heads) * num_householder) * 2u;
    if (!fits(q, th * kDk * 2u)) return bad("q too small");
    if (!fits(k, thr * kDk * 2u)) return bad("k too small");
    if (!fits(v, thr * kDv * 2u)) return bad("v too small");
    if (!fits(decay, dec_bytes)) return bad("decay too small");
    if (!fits(beta, beta_bytes)) return bad("beta too small");
    if (!fits(a_log, uint64_t(num_heads) * 4u) || !fits(dt_bias, uint64_t(num_heads) * 4u)) {
        return bad("a_log / dt_bias too small");
    }
    if (!fits(out, th * kDv * 2u)) return bad("out too small");
    if (!aligned16(q.dev_ptr) || !aligned16(k.dev_ptr)) return bad("q / k must be 16 B aligned");
    const uint64_t rec_bytes = uint64_t(num_heads) * kDv * kDk * 4u;
    if (ssm_state.base.dev_ptr == nullptr || !aligned16(ssm_state.base.dev_ptr)) return bad("state base null / unaligned");
    if (ssm_state.stride_bytes < rec_bytes || (ssm_state.stride_bytes % 16u) != 0u) {
        return bad("state stride too small / not a multiple of 16 B");
    }
    if (ssm_state.base.size < rec_bytes) return bad("state view too small");
    return Status::Ok();
}

// ---- [NC-W5] & [NC-W10] knobs (same pattern as MAGNETO_NC_GEMV_W4) ----
std::atomic<int> g_nc_gdp_wmma_w5_override{-1};  // -1 = env / default (on), 0 = off, 1 = on
std::atomic<int> g_nc_w10_gdp_vsplit_override{-1};

bool nc_gdp_wmma_w5_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_GDP_WMMA_W5");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

bool nc_w10_gdp_vsplit_env() noexcept {
    static const bool on = []() {
        const char* off = std::getenv("MAGNETO_NO_NC_W10_GDP_VSPLIT");
        if (off != nullptr && (std::string_view(off) == "1" || std::string_view(off) == "true" ||
                               std::string_view(off) == "on")) {
            return false;
        }
        const char* e = std::getenv("MAGNETO_NC_W10_GDP_VSPLIT");
        return e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                std::string_view(e) == "on");
    }();
    return on;
}

uint32_t nc_w10_gdp_vsplits_env_override() noexcept {
    static const uint32_t forced = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_NC_W10_GDP_VSPLITS");
        if (e == nullptr) return 0u;
        if (std::string_view(e) == "4") return 4u;
        if (std::string_view(e) == "8") return 8u;
        return 0u;
    }();
    return forced;
}

} // namespace

Status launch_gdp_householder_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                           DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                           DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                           DeviceView seq_state_in_i32, DeviceView tok_state_out_i32,
                                           DeviceView out_bf16, uint32_t num_tokens, uint32_t num_seqs,
                                           uint32_t num_heads, uint32_t num_householder, uint32_t dk, uint32_t dv,
                                           float l2_eps, uint32_t decay_row_stride, uint32_t beta_row_stride) {
    if (num_tokens == 0u) return Status::Ok();
    if (!gdp_householder_prefill_wmma_supported(num_householder, dk, dv)) {
        return Status::Err(ErrorCode::Unsupported,
                           "launch_gdp_householder_prefill_wmma: requires dk == 128, dv == 64, num_householder in [1, 3]");
    }
    const uint32_t dec_stride = decay_row_stride == 0u ? num_heads : decay_row_stride;
    const uint32_t b_stride   = beta_row_stride == 0u ? (num_heads * num_householder) : beta_row_stride;
    if (Status s = check_prefill_args("launch_gdp_householder_prefill_wmma", q_bf16, k_bf16, v_bf16, decay_bf16,
                                      beta_bf16, a_log_f32, dt_bias_f32, ssm_state, cu_seqlens_i32, seq_state_in_i32,
                                      tok_state_out_i32, out_bf16, num_tokens, num_seqs, num_heads, num_householder,
                                      l2_eps, dec_stride, b_stride);
        !s.ok()) {
        return s;
    }

    const uint32_t    gx = kernels::avoid_2048_wave_stall(num_heads, num_seqs, kThreads);
    const hipStream_t st = static_cast<hipStream_t>(stream.native_handle());
#define NC_GDP_WY_LAUNCH(HR)                                                                                             \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_gdp_wy_wmma<HR>), dim3(gx, num_seqs), dim3(kThreads), 0, st,                \
                       static_cast<const uint16_t*>(q_bf16.dev_ptr), static_cast<const uint16_t*>(k_bf16.dev_ptr),       \
                       static_cast<const uint16_t*>(v_bf16.dev_ptr), static_cast<const uint16_t*>(decay_bf16.dev_ptr),   \
                       static_cast<const uint16_t*>(beta_bf16.dev_ptr), static_cast<const float*>(a_log_f32.dev_ptr),    \
                       static_cast<const float*>(dt_bias_f32.dev_ptr), static_cast<float*>(ssm_state.base.dev_ptr),      \
                       ssm_state.stride_bytes / 4u, static_cast<const int32_t*>(cu_seqlens_i32.dev_ptr),                 \
                       static_cast<const int32_t*>(seq_state_in_i32.dev_ptr),                                            \
                       static_cast<const int32_t*>(tok_state_out_i32.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr), \
                       num_heads, l2_eps, dec_stride, b_stride)
    if (num_householder == 1u) {
        NC_GDP_WY_LAUNCH(1u);
    } else if (num_householder == 2u) {
        NC_GDP_WY_LAUNCH(2u);
    } else {
        NC_GDP_WY_LAUNCH(3u);
    }
#undef NC_GDP_WY_LAUNCH
    return hip_err(hipGetLastError(), "launch_gdp_householder_prefill_wmma");
}

bool nc_gdp_wmma_w5_enabled() noexcept {
    const int ov = g_nc_gdp_wmma_w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_gdp_wmma_w5_env();
}

void nc_set_gdp_wmma_w5_override_for_test(int mode) noexcept {
    g_nc_gdp_wmma_w5_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_w10_gdp_vsplit_enabled() noexcept {
    const int ov = g_nc_w10_gdp_vsplit_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_w10_gdp_vsplit_env();
}

void nc_set_w10_gdp_vsplit_override_for_test(int mode) noexcept {
    g_nc_w10_gdp_vsplit_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint32_t nc_w10_gdp_vsplits(uint32_t num_heads, uint32_t num_seqs) noexcept {
    if (!nc_w10_gdp_vsplit_enabled()) return kNcGdpW5VSplits;
    if (const uint32_t forced = nc_w10_gdp_vsplits_env_override(); forced != 0u) return forced;
    return uint64_t(num_heads) * kNcGdpW5VSplits * num_seqs < 64u ? kNcGdpW10VSplits : kNcGdpW5VSplits;
}

Status launch_nc_gdp_prefill_wmma_w5(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                     DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                     DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                     DeviceView seq_state_in_i32, DeviceView tok_state_out_i32, DeviceView out_bf16,
                                     DeviceView workspace, uint32_t num_tokens, uint32_t num_seqs, uint32_t num_heads,
                                     uint32_t num_householder, uint32_t dk, uint32_t dv, float l2_eps,
                                     uint32_t decay_row_stride, uint32_t beta_row_stride) {
    constexpr const char* kFn = "launch_nc_gdp_prefill_wmma_w5";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_gdp_wmma_w5_enabled()) {
        return Status::Err(ErrorCode::Unsupported, std::string(kFn) + ": disabled (MAGNETO_NC_GDP_WMMA_W5=0)");
    }
    if (!nc_gdp_wmma_w5_supported(num_householder, dk, dv)) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(kFn) + ": requires dk == 128, dv == 64, num_householder == 3");
    }
    const uint32_t dec_stride = decay_row_stride == 0u ? num_heads : decay_row_stride;
    const uint32_t b_stride   = beta_row_stride == 0u ? (num_heads * num_householder) : beta_row_stride;
    if (Status s = check_prefill_args(kFn, q_bf16, k_bf16, v_bf16, decay_bf16, beta_bf16, a_log_f32, dt_bias_f32,
                                      ssm_state, cu_seqlens_i32, seq_state_in_i32, tok_state_out_i32, out_bf16,
                                      num_tokens, num_seqs, num_heads, num_householder, l2_eps, dec_stride, b_stride);
        !s.ok()) {
        return s;
    }
    if (!aligned16(workspace.dev_ptr) ||
        !fits(workspace, nc_gdp_wy_w5_workspace_bytes(num_tokens, num_heads, num_seqs))) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(kFn) + ": workspace too small / unaligned");
    }
    const uint32_t slots   = static_cast<uint32_t>(nc_gdp_wy_w5_chunk_slots(num_tokens, num_seqs));  // < 2^28
    const uint32_t gx1     = kernels::avoid_2048_wave_stall(slots, num_heads, kThreads);
    const bool     use_w10 = nc_w10_gdp_vsplit_enabled();
    const uint32_t vsplits = use_w10 ? nc_w10_gdp_vsplits(num_heads, num_seqs) : kNcGdpW5VSplits;
    const uint32_t gx2     = kernels::avoid_2048_wave_stall(num_heads * vsplits, num_seqs, kThreads);
    if (uint64_t(gx1) * kThreads > uint64_t(UINT32_MAX)) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(kFn) + ": num_tokens exceeds the pass-1 grid");
    }

    const auto*       q   = static_cast<const uint16_t*>(q_bf16.dev_ptr);
    const auto*       k   = static_cast<const uint16_t*>(k_bf16.dev_ptr);
    const auto*       cu  = static_cast<const int32_t*>(cu_seqlens_i32.dev_ptr);
    auto*             ws  = static_cast<float*>(workspace.dev_ptr);
    const hipStream_t st  = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_nc_gdp_wy_prep, dim3(gx1, num_heads), dim3(kThreads), 0, st, q, k,
                       static_cast<const uint16_t*>(decay_bf16.dev_ptr), static_cast<const uint16_t*>(beta_bf16.dev_ptr),
                       static_cast<const float*>(a_log_f32.dev_ptr), static_cast<const float*>(dt_bias_f32.dev_ptr), cu, ws,
                       num_seqs, num_heads, l2_eps, dec_stride, b_stride);
    if (Status s = hip_err(hipGetLastError(), "launch_nc_gdp_prefill_wmma_w5 (prep)"); !s.ok()) return s;
    const auto*    vp   = static_cast<const uint16_t*>(v_bf16.dev_ptr);
    const auto*    wsp  = static_cast<const float*>(ws);
    auto*          stp  = static_cast<float*>(ssm_state.base.dev_ptr);
    const uint64_t sf32 = ssm_state.stride_bytes / 4u;
    const auto*    sinp = static_cast<const int32_t*>(seq_state_in_i32.dev_ptr);
    const auto*    top  = static_cast<const int32_t*>(tok_state_out_i32.dev_ptr);
    auto*          outp = static_cast<uint16_t*>(out_bf16.dev_ptr);
    if (use_w10) {
        if (vsplits == kNcGdpW10VSplits) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_gdp_wy_scan_w10<kNcGdpW10VSplits>), dim3(gx2, num_seqs),
                               dim3(kThreads), 0, st, q, k, vp, wsp, stp, sf32, cu, sinp, top, outp, num_heads);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_gdp_wy_scan_w10<kNcGdpW5VSplits>), dim3(gx2, num_seqs),
                               dim3(kThreads), 0, st, q, k, vp, wsp, stp, sf32, cu, sinp, top, outp, num_heads);
        }
    } else {
        hipLaunchKernelGGL(k_nc_gdp_wy_scan, dim3(gx2, num_seqs), dim3(kThreads), 0, st, q, k, vp, wsp, stp, sf32, cu,
                           sinp, top, outp, num_heads);
    }
    return hip_err(hipGetLastError(), "launch_nc_gdp_prefill_wmma_w5 (scan)");
}

} // namespace magneto::nemochonk
