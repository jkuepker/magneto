// models/nemochonk/kernels/nemochonk_gdp_wmma.hip -- NemoChonk GDP (rank-H_r Householder Gated Delta Product) chunked WY
// prefill on BF16 WMMA (gfx1201 wave32). Fast-math TU (`*_wmma*.hip`: -ffast-math -ffp-contract=fast).
//
//   k_nc_gdp_wy_wmma<HR> : grid (nh [+ stall padding], num_seqs), block 128 (4 waves); sweeps the chunks of one
//                          (sequence, head). Math and layouts: nemochonk_gdp_wmma.hpp.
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

#include <cstdint>
#include <string>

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
    float eps) {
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
                    sm.bt[row] = ok ? sigmoid_f(bf2f(beta[th * kHr + rr])) : 0.0f;
                    float g    = 0.0f;
                    if (ok && rr == 0u) {
                        const float ld = neg_a * softplus_f(bf2f(decay[th]) + dtb);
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
    return Status::Err(ErrorCode::InvalidArgument, std::string("launch_gdp_householder_prefill_wmma: ") + what);
}

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }
bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
bool finite_f32(float x) { return x == x && x - x == 0.0f; }

} // namespace

Status launch_gdp_householder_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView k_bf16, DeviceView v_bf16,
                                           DeviceView decay_bf16, DeviceView beta_bf16, DeviceView a_log_f32,
                                           DeviceView dt_bias_f32, SlotStateView ssm_state, DeviceView cu_seqlens_i32,
                                           DeviceView seq_state_in_i32, DeviceView tok_state_out_i32,
                                           DeviceView out_bf16, uint32_t num_tokens, uint32_t num_seqs,
                                           uint32_t num_heads, uint32_t num_householder, uint32_t dk, uint32_t dv,
                                           float l2_eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (!gdp_householder_prefill_wmma_supported(num_householder, dk, dv)) {
        return Status::Err(ErrorCode::Unsupported,
                           "launch_gdp_householder_prefill_wmma: requires dk == 128, dv == 64, num_householder in [1, 3]");
    }
    if (num_heads == 0u || num_heads > 4096u) return bad("num_heads must be in [1, 4096]");
    if (!(l2_eps > 0.0f) || !finite_f32(l2_eps)) return bad("l2_eps must be finite and > 0");
    if (num_seqs == 0u || num_seqs > kMaxGridY) return bad("num_seqs must be in [1, 65535]");
    if (num_tokens > uint32_t(INT32_MAX)) return bad("num_tokens exceeds INT32_MAX");
    if (!fits(cu_seqlens_i32, uint64_t(num_seqs + 1u) * 4u)) return bad("cu_seqlens too small");
    if (!fits(seq_state_in_i32, uint64_t(num_seqs) * 4u)) return bad("seq_state_in too small");
    if (!fits(tok_state_out_i32, uint64_t(num_tokens) * 4u)) return bad("tok_state_out too small");
    const uint64_t th  = uint64_t(num_tokens) * num_heads;
    const uint64_t thr = th * num_householder;
    if (!fits(q_bf16, th * kDk * 2u)) return bad("q too small");
    if (!fits(k_bf16, thr * kDk * 2u)) return bad("k too small");
    if (!fits(v_bf16, thr * kDv * 2u)) return bad("v too small");
    if (!fits(decay_bf16, th * 2u)) return bad("decay too small");
    if (!fits(beta_bf16, thr * 2u)) return bad("beta too small");
    if (!fits(a_log_f32, uint64_t(num_heads) * 4u) || !fits(dt_bias_f32, uint64_t(num_heads) * 4u)) {
        return bad("a_log / dt_bias too small");
    }
    if (!fits(out_bf16, th * kDv * 2u)) return bad("out too small");
    if (!aligned16(q_bf16.dev_ptr) || !aligned16(k_bf16.dev_ptr)) return bad("q / k must be 16 B aligned");
    const uint64_t rec_bytes = uint64_t(num_heads) * kDv * kDk * 4u;
    if (ssm_state.base.dev_ptr == nullptr || !aligned16(ssm_state.base.dev_ptr)) return bad("state base null / unaligned");
    if (ssm_state.stride_bytes < rec_bytes || (ssm_state.stride_bytes % 16u) != 0u) {
        return bad("state stride too small / not a multiple of 16 B");
    }
    if (ssm_state.base.size < rec_bytes) return bad("state view too small");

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
                       num_heads, l2_eps)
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

} // namespace magneto::nemochonk
