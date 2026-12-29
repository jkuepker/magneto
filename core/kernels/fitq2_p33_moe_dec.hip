// core/kernels/fitq2_p33_moe_dec.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) Phase 33 FITQ 2.0 MoE Decode
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`) by `cmake/HipR9700.cmake`.
//   - LDS-only barriers (`lds_barrier()`), ZERO global atomics, ZERO runtime-indexed private arrays.
//   - HipGraph-safe: fixed grids with block-uniform early exits.
//
// Kernels:
//   A/B1. k_fitq2_p33_moe_w13<shmode, hot, 8|16> (256T): `(pair, h)` 128-col `w13`, 128-pair ballot dedup,
//                                                      `v_wmma_i32_16x16x16_iu8` for every row count, optional
//                                                      co-dispatched shared `gate/up`.
//   A2.   k_fitq2_p33_wsuma_reduce2<sg>         (256T): `wsuma[p] = part[2p] + part[2p+1]` (+ shared `sg`).
//   B2.   k_fitq2_p33_moe_c16_w2                (256T): `(pair, H/128)` `w2`, 16-row WMMA -> `y_pair`.
//   B3.   k_fitq2_p33_moe_c16_sum               (64T) : canonical `k = 0..topk-1` sum of `y_pair` -> `[T, H]`.
//
// The cold-code decoder, quantizer and shared-expert dot helpers are VERBATIM copies of `fitq2_p31_moe.hip` (they live
// in that TU's anonymous namespace). `w13` keeps p31's canonical 4-group block-128 FP32 order for 0-bit parity.

#include "fitq2_p33_moe_dec.hpp"

#include "fitq2_device.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

inline constexpr uint32_t kHotCodeMask = 0x1F80u; // bits 7..12 = fq2p5, fq3, fq3p5, fq4, fq4p5, fq5

__host__ __device__ __forceinline__ uint32_t u32_min(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

inline bool is_pow2_1_to_128(uint32_t v) noexcept {
    return v >= 1u && v <= 128u && (v & (v - 1u)) == 0u;
}

inline bool valid_fitq2_weight(FitqStorageKind k, Fitq2CodeType c) noexcept {
    if (k == FitqStorageKind::Plain8) return true;
    return k == FitqStorageKind::Packed && static_cast<uint8_t>(c) < kFitq2NumCodeTypes;
}

// ============================================================================
// 1. Compact Runtime Decoder for Cold Codes (0..6, 13, 14) & Generic Shared Codes
// ============================================================================
// Zero K-loop duplication: handles ALL 15 FITQ 2.0 codes bit-exact to `Fitq2Traits<CT>` using scalar
// block-uniform metadata + precomputed per-lane bit-window indices.

// Packed into ONE 32-bit word (1 SGPR instead of 10 -> prevents SGPR spills in cold fallback kernels).
struct Fq2RtCodeMeta {
    uint32_t p;

    __device__ __forceinline__ static constexpr Fq2RtCodeMeta pack(uint32_t family, uint32_t v, uint32_t l_bits,
                                                                   uint32_t sc_bits, uint32_t f_bits, uint32_t sc_mul,
                                                                   uint32_t delta, uint32_t wc, uint32_t wf) {
        const uint32_t v_enc = (v == 16u) ? 2u : ((v == 8u) ? 1u : 0u);
        const uint32_t l24   = (l_bits == 24u) ? 1u : 0u;
        return {(family & 7u) | (v_enc << 3) | (l24 << 5) | ((sc_bits & 15u) << 6) | ((f_bits & 7u) << 10) |
                ((sc_mul & 7u) << 13) | ((delta & 15u) << 16) | ((wc & 31u) << 20) | ((wf & 63u) << 25)};
    }
    __device__ __forceinline__ uint32_t family()  const { return p & 7u; }
    __device__ __forceinline__ uint32_t v()       const { return 4u << ((p >> 3) & 3u); }
    __device__ __forceinline__ uint32_t l_bits()  const { return ((p >> 5) & 1u) ? 24u : 32u; }
    __device__ __forceinline__ uint32_t sc_bits() const { return (p >> 6) & 15u; }
    __device__ __forceinline__ uint32_t f_bits()  const { return (p >> 10) & 7u; }
    __device__ __forceinline__ uint32_t sc_mul()  const { return (p >> 13) & 7u; }
    __device__ __forceinline__ uint32_t delta()   const { return (p >> 16) & 15u; }
    __device__ __forceinline__ uint32_t wc()      const { return (p >> 20) & 31u; }
    __device__ __forceinline__ uint32_t wf()      const { return (p >> 25) & 63u; }
    __device__ __forceinline__ uint32_t w()       const { return wc() + wf(); }
};

__device__ __forceinline__ Fq2RtCodeMeta fq2_rt_meta(uint32_t ct) {
    // Switch emits compact scalar select into ONE SGPR; ZERO private memory.
    switch (ct) {
        case 0u:  return Fq2RtCodeMeta::pack(0u, 16u, 32u,  8u, 0u, 1u, 0u,  4u,  0u); // fq0p5
        case 1u:  return Fq2RtCodeMeta::pack(1u, 16u, 32u, 12u, 0u, 1u, 0u,  6u,  0u); // fq0p75
        case 2u:  return Fq2RtCodeMeta::pack(2u,  8u, 32u,  8u, 0u, 1u, 0u,  8u,  0u); // fq1
        case 3u:  return Fq2RtCodeMeta::pack(3u,  8u, 32u, 10u, 0u, 1u, 0u, 10u,  0u); // fq1p25
        case 4u:  return Fq2RtCodeMeta::pack(3u,  8u, 32u, 12u, 0u, 1u, 0u, 12u,  0u); // fq1p5
        case 5u:  return Fq2RtCodeMeta::pack(3u,  4u, 32u,  7u, 0u, 1u, 0u, 14u,  0u); // fq1p75
        case 6u:  return Fq2RtCodeMeta::pack(4u,  4u, 32u,  8u, 0u, 1u, 0u, 16u,  0u); // fq2
        case 7u:  return Fq2RtCodeMeta::pack(4u,  4u, 32u, 10u, 0u, 1u, 0u, 20u,  0u); // fq2p5
        case 8u:  return Fq2RtCodeMeta::pack(3u,  4u, 32u,  8u, 1u, 1u, 8u, 16u,  8u); // fq3
        case 9u:  return Fq2RtCodeMeta::pack(3u,  4u, 24u,  6u, 2u, 1u, 4u, 12u, 16u); // fq3p5
        case 10u: return Fq2RtCodeMeta::pack(4u,  4u, 32u,  8u, 2u, 1u, 4u, 16u, 16u); // fq4
        case 11u: return Fq2RtCodeMeta::pack(4u,  4u, 32u, 10u, 2u, 1u, 4u, 20u, 16u); // fq4p5
        case 12u: return Fq2RtCodeMeta::pack(4u,  4u, 32u,  8u, 3u, 4u, 7u, 16u, 24u); // fq5
        case 13u: return Fq2RtCodeMeta::pack(4u,  4u, 24u,  6u, 4u, 3u, 4u, 12u, 32u); // fq5p5
        default:  return Fq2RtCodeMeta::pack(5u,  4u, 32u,  8u, 4u, 3u, 4u, 16u, 32u); // fq6 (14)
    }
}

struct Fq2RtLaneMap {
    uint8_t j0_0, j1_0, off0;
    uint8_t j0_1, j1_1, off1;
    uint8_t n, k_half;
};

__device__ __forceinline__ Fq2RtLaneMap fq2_rt_make_lane_map(const Fq2RtCodeMeta& mt, uint32_t lane) {
    const uint32_t wc     = mt.wc();
    const uint32_t sc_b   = mt.sc_bits();
    const uint32_t l_b    = mt.l_bits();
    const uint32_t B_c    = wc << 5;
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;
    Fq2RtLaneMap   m{};
    m.n      = static_cast<uint8_t>(n);
    m.k_half = static_cast<uint8_t>(k_half);

    if (mt.v() == 16u) {
        const uint32_t t0   = n;
        const uint32_t s0_0 = ((t0 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < wc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u);
    } else if (mt.v() == 8u) {
        const uint32_t t0   = (n << 1) | k_half;
        const uint32_t s0_0 = ((t0 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < wc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u);
    } else {
        const uint32_t t0   = (n << 2) | (k_half << 1);
        const uint32_t t1   = t0 + 1u;
        const uint32_t s0_0 = ((t0 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < wc) ? (j0_0 + 1u) : 0u;
        const uint32_t s0_1 = ((t1 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_1 = s0_1 >> 5;
        const uint32_t j1_1 = (j0_1 + 1u < wc) ? (j0_1 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(j0_1);
        m.j1_1 = static_cast<uint8_t>(j1_1);
        m.off1 = static_cast<uint8_t>(s0_1 & 31u);
    }
    return m;
}

template <bool kNT>
__device__ __forceinline__ uint2 fq2_rt_fetch_tile(const uint32_t* __restrict__ tile_ptr,
                                                   const Fq2RtCodeMeta& mt,
                                                   uint32_t lane) {
    uint32_t       wc   = 0u;
    uint32_t       wf   = 0u;
    const uint32_t mt_c = mt.wc();
    const uint32_t mt_f = mt.wf();
    if (lane < mt_c) {
        wc = kNT ? __builtin_nontemporal_load(tile_ptr + lane) : tile_ptr[lane];
    }
    if (mt_f > 0u && lane < mt_f) {
        wf = kNT ? __builtin_nontemporal_load(tile_ptr + mt_c + lane) : tile_ptr[mt_c + lane];
    }
    return make_uint2(wc, wf);
}

__device__ __forceinline__ uint2 fq2_rt_unpack_tile(uint2 regs,
                                                    const Fq2RtCodeMeta& mt,
                                                    const Fq2RtLaneMap& m) {
    const uint32_t wc_reg = regs.x;
    const uint32_t v      = mt.v();
    const uint32_t fam    = mt.family();
    if (v == 16u) {
        const uint32_t w0  = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1  = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st  = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t A   = st * fq2_k0(static_cast<uint32_t>(m.j0_1));
        const uint32_t S   = (fam == 1u) ? (A - ((A >> 1) & 0x55555555u)) : A;
        const uint32_t sh0 = static_cast<uint32_t>(m.k_half) << 2;
        return make_uint2((S >> sh0) & 0x03030303u, (S >> (sh0 + 2u)) & 0x03030303u);
    }
    if (v == 8u) {
        const uint32_t w0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1 = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t ph = static_cast<uint32_t>(m.j0_1);
        const uint32_t A  = st * fq2_k0(ph);
        if (fam == 2u) {
            return make_uint2(A & 0x0F0F0F0Fu, (A >> 4) & 0x0F0F0F0Fu);
        }
        const uint32_t B = st * fq2_k1(ph);
        return make_uint2(fq2_q2_from_word(A), fq2_q2_from_word(B));
    }

    const uint32_t w0_0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
    const uint32_t w1_0 = __shfl(wc_reg, static_cast<int>(m.j1_0));
    uint32_t x0 = fitq_align_msb_window(w0_0, w1_0, m.off0);
    if (mt.l_bits() == 24u) x0 >>= 8;

    const uint32_t w0_1 = __shfl(wc_reg, static_cast<int>(m.j0_1));
    const uint32_t w1_1 = __shfl(wc_reg, static_cast<int>(m.j1_1));
    uint32_t x1 = fitq_align_msb_window(w0_1, w1_1, m.off1);
    if (mt.l_bits() == 24u) x1 >>= 8;

    const uint32_t ph0 = static_cast<uint32_t>(m.k_half) << 1;
    const uint32_t ph1 = ph0 + 1u;
    uint32_t cv0 = 0u, cv1 = 0u;
    if (fam == 3u) {
        cv0 = fq2_q2_from_word(x0 * fq2_k0(ph0));
        cv1 = fq2_q2_from_word(x1 * fq2_k0(ph1));
    } else if (fam == 4u) {
        cv0 = fq2_q3_dev(x0, ph0);
        cv1 = fq2_q3_dev(x1, ph1);
    } else {
        cv0 = fq2_q4_dev(x0, ph0);
        cv1 = fq2_q4_dev(x1, ph1);
    }

    const uint32_t fb = mt.f_bits();
    if (fb == 0u) return make_uint2(cv0, cv1);

    const uint32_t wf_reg = regs.y;
    const uint32_t n      = static_cast<uint32_t>(m.n);
    const uint32_t k_half = static_cast<uint32_t>(m.k_half);
    uint32_t fv0 = 0u, fv1 = 0u;
    if (fb == 1u) {
        const uint32_t u  = __shfl(wf_reg, static_cast<int>(n >> 1));
        const uint32_t sh = ((n & 1u) << 2) | (k_half << 1);
        fv0 = (u >> sh) & 0x01010101u;
        fv1 = (u >> (sh + 1u)) & 0x01010101u;
    } else if (fb == 2u) {
        const uint32_t u = __shfl(wf_reg, static_cast<int>(n));
        if (k_half == 0u) {
            fv0 = u & 0x03030303u;
            fv1 = (u >> 2) & 0x03030303u;
        } else {
            fv0 = (u >> 4) & 0x03030303u;
            fv1 = (u >> 6) & 0x03030303u;
        }
    } else if (fb == 3u) {
        const uint32_t g        = n >> 1;
        const uint32_t u0       = __shfl(wf_reg, static_cast<int>(3u * g + 0u));
        const uint32_t u1       = __shfl(wf_reg, static_cast<int>(3u * g + 1u));
        const uint32_t u2       = __shfl(wf_reg, static_cast<int>(3u * g + 2u));
        const uint32_t pair_sel = ((n & 1u) << 1) | k_half;
        if (pair_sel == 0u) {
            fv0 = u0 & 0x07070707u;
            fv1 = (u0 >> 3) & 0x07070707u;
        } else if (pair_sel == 1u) {
            fv0 = u1 & 0x07070707u;
            fv1 = (u1 >> 3) & 0x07070707u;
        } else if (pair_sel == 2u) {
            fv0 = u2 & 0x07070707u;
            fv1 = (u2 >> 3) & 0x07070707u;
        } else {
            fv0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fv1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    } else {
        const uint32_t u = __shfl(wf_reg, static_cast<int>((n << 1) + k_half));
        fv0 = u & 0x0F0F0F0Fu;
        fv1 = (u >> 4) & 0x0F0F0F0Fu;
    }
    return make_uint2(mt.sc_mul() * cv0 + mt.delta() * fv0,
                      mt.sc_mul() * cv1 + mt.delta() * fv1);
}

// ============================================================================
// 2. Shared In-Wave `rot_in == 128` + Block-128 A8 Quantizer (0-Bit-Diff!)
// ============================================================================

__device__ __forceinline__ void fq2_p31_rot128_quant_b128_wave(uint16_t b0,
                                                               uint16_t b1,
                                                               uint16_t b2,
                                                               uint16_t b3,
                                                               const uint32_t* __restrict__ sign_in,
                                                               uint32_t nb,
                                                               uint32_t lane,
                                                               int8_t* __restrict__ a8_dst,
                                                               float* __restrict__ sc_dst,
                                                               float* __restrict__ wsuma_part_dst) {
    float v0 = bf2f(b0), v1 = bf2f(b1), v2 = bf2f(b2), v3 = bf2f(b3);
    const uint32_t sw = sign_in[nb * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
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
        const float r0 = __shfl_xor(v0, static_cast<int>(mask));
        const float r1 = __shfl_xor(v1, static_cast<int>(mask));
        const float r2 = __shfl_xor(v2, static_cast<int>(mask));
        const float r3 = __shfl_xor(v3, static_cast<int>(mask));
        v0 = hi ? (r0 - v0) : (v0 + r0);
        v1 = hi ? (r1 - v1) : (v1 + r1);
        v2 = hi ? (r2 - v2) : (v2 + r2);
        v3 = hi ? (r3 - v3) : (v3 + r3);
    }
    const float inv_s128 = 1.0f / sqrtf(128.0f);
    v0 *= inv_s128;
    v1 *= inv_s128;
    v2 *= inv_s128;
    v3 *= inv_s128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, 1e-8f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }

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

    reinterpret_cast<uint32_t*>(a8_dst)[lane] = pack4_i8(q0, q1, q2, q3);

    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor(lsum, off);
    }
    if (lane == 0u) {
        *sc_dst         = sc;
        *wsuma_part_dst = sc * static_cast<float>(lsum);
    }
}

// ---- Verbatim p31 shared-expert multi-row dot ----
// Shared-expert multi-row (`2..8` rows) dot over `[b_beg, b_end)` using `v_wmma_i32_16x16x16_iu8`
// (reading shared weights ONCE across all T tokens!).
template <int CT, bool kPlain8, bool kRuntime>
__device__ __forceinline__ void shared_dot_multi_wmma_impl(uint32_t ct,
                                                           const int8_t* __restrict__ a_i8,
                                                           const float* __restrict__ scale_blk_f32,
                                                           const void* __restrict__ w_payload,
                                                           uint32_t T,
                                                           uint32_t N,
                                                           uint32_t H,
                                                           uint32_t num_blks,
                                                           uint32_t row_w,
                                                           uint32_t b_beg,
                                                           uint32_t b_end,
                                                           uint32_t lane,
                                                           uint32_t l_idx,
                                                           uint32_t k_half,
                                                           float& r0, float& r1, float& r2, float& r3,
                                                           float& r4, float& r5, float& r6, float& r7) {
    if (b_beg >= b_end) return;
    const uint32_t  nt_n   = N >> 4;
    const uint32_t  ti     = row_w >> 4;
    const uint32_t* w32    = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  w8     = static_cast<const uint8_t*>(w_payload);
    const uint32_t  tj_beg = b_beg * 8u;
    const uint32_t  tj_end = b_end * 8u;

    [[maybe_unused]] Fq2RtCodeMeta        rt_mt{};
    [[maybe_unused]] Fq2RtLaneMap         rt_lm{};
    [[maybe_unused]] Fitq2TileLaneMap<CT> ct_lm{};
    [[maybe_unused]] uint32_t             kW     = 0u;
    [[maybe_unused]] uint32_t             t_step = 0u;
    [[maybe_unused]] const uint32_t*      pw0    = nullptr;
    if constexpr (!kPlain8) {
        (void)w8;
        if constexpr (kRuntime) {
            rt_mt = fq2_rt_meta(ct);
            rt_lm = fq2_rt_make_lane_map(rt_mt, lane);
            kW    = rt_mt.w();
        } else {
            (void)ct;
            ct_lm = make_fitq2_tile_lane_map<CT>(lane);
            kW    = Fitq2Traits<CT>::kW;
        }
        t_step = nt_n * kW;
        pw0    = w32 + static_cast<uint64_t>(ti) * kW;
    } else {
        (void)ct;
        (void)nt_n;
        (void)ti;
        (void)w32;
    }

    [[maybe_unused]] auto fetch_w = [&](uint32_t tj) -> uint2 {
        const uint32_t* p = pw0 + static_cast<uint64_t>(tj) * t_step;
        if constexpr (kRuntime) return fq2_rt_fetch_tile<true>(p, rt_mt, lane);
        else                    return fetch_tile2_16x16_regs_nt<CT>(p, lane);
    };
    [[maybe_unused]] auto unpack_w = [&](uint2 regs) -> uint2 {
        if constexpr (kRuntime) return fq2_rt_unpack_tile(regs, rt_mt, rt_lm);
        else                    return unpack_tile2_16x16_regs<CT>(regs, ct_lm);
    };

    const int8_t* a_lane_row = (l_idx < T) ? (a_i8 + static_cast<uint64_t>(l_idx) * H) : nullptr;
    [[maybe_unused]] uint2 rw0 = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 rw1 = make_uint2(0u, 0u);
    if constexpr (!kPlain8) {
        rw0 = fetch_w(tj_beg);
        if (tj_beg + 1u < tj_end) rw1 = fetch_w(tj_beg + 1u);
    }

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 q8;
            if constexpr (kPlain8) {
                q8 = load_plain8_tile_16x16_wave32(w8, N, H, row_w, tj << 4, lane);
            } else {
                const uint32_t tjf  = tj + 2u;
                const uint2    rw_f = (tjf < tj_end) ? fetch_w(tjf) : make_uint2(0u, 0u);
                q8  = unpack_w(rw0);
                rw0 = rw1;
                rw1 = rw_f;
            }
            const uint2 a_frag = (l_idx < T)
                ? *reinterpret_cast<const uint2*>(a_lane_row + (tj << 4) + (k_half << 3))
                : make_uint2(0u, 0u);
            acc = fitq_wmma_i32_iu8(a_frag, q8, acc);
        }
        if (k_half == 0u) {
            r0 += scale_blk_f32[0ULL * num_blks + b] * static_cast<float>(acc[0]);
            if (T > 1u) r1 += scale_blk_f32[1ULL * num_blks + b] * static_cast<float>(acc[1]);
            if (T > 2u) r2 += scale_blk_f32[2ULL * num_blks + b] * static_cast<float>(acc[2]);
            if (T > 3u) r3 += scale_blk_f32[3ULL * num_blks + b] * static_cast<float>(acc[3]);
            if (T > 4u) r4 += scale_blk_f32[4ULL * num_blks + b] * static_cast<float>(acc[4]);
            if (T > 5u) r5 += scale_blk_f32[5ULL * num_blks + b] * static_cast<float>(acc[5]);
            if (T > 6u) r6 += scale_blk_f32[6ULL * num_blks + b] * static_cast<float>(acc[6]);
            if (T > 7u) r7 += scale_blk_f32[7ULL * num_blks + b] * static_cast<float>(acc[7]);
        }
    }
}

struct Fq2P31SharedGuUni {
    const uint16_t* x_bf16;
    const uint16_t* gate_inp;
    const void*     gate_payload;
    const float*    gate_srow_f32;
    const uint32_t* gate_osigns;
    float           gate_unit;
    const void*     up_payload;
    const float*    up_srow_f32;
    const uint32_t* up_osigns;
    float           up_unit;
    uint16_t*       mid_bf16;
    float*          sg_f32;
    uint32_t        meta; // [0]=gp8, [1..4]=gct, [5..12]=grot, [13]=up8, [14..17]=uct, [18..25]=urot, [26..29]=Is>>7
};

// `wsuma[p] = part[2p] + part[2p+1]`; skipped pairs (`expert_ids < 0` / bad code) stay untouched, exactly like the
// unified kernel. `kSg` additionally computes `sg[t] = sigmoid(gate_inp . x[t])` (1 WG, `P <= 128`, `T <= 8`) in the
// same wave32 `bf_dot8` order as p31. It lives here (not in `w13`) to keep the `w13` kernel SGPR-spill free.
template <bool kSg>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p33_wsuma_reduce2(const float* __restrict__ wsuma_part,
                               const int32_t* __restrict__ expert_ids,
                               const Fitq2ExpertDesc* __restrict__ descs,
                               float* __restrict__ mid_wsuma_out,
                               const uint16_t* __restrict__ x_bf16,
                               const uint16_t* __restrict__ gate_inp,
                               float* __restrict__ sg_f32,
                               uint32_t T,
                               uint32_t P,
                               uint32_t H) {
    const uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p < P) {
        const int32_t e = expert_ids[p];
        if (e >= 0 && descs[static_cast<uint32_t>(e)].code_type < kFitq2NumCodeTypes) {
            mid_wsuma_out[p] = wsuma_part[p * 2u] + wsuma_part[p * 2u + 1u];
        }
    }
    if constexpr (kSg) {
        const uint32_t wave = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        for (uint32_t t = wave; t < T; t += 8u) {
            const uint16_t* xr = x_bf16 + static_cast<uint64_t>(t) * H;
            float acc = 0.0f;
            for (uint32_t c = lane * 8u; c < H; c += 256u) {
                const uint4 wv = *reinterpret_cast<const uint4*>(gate_inp + c);
                const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
                acc += bf_dot8(wv, xv);
            }
            acc = wave32_sum(acc);
            if (lane == 0u) sg_f32[t] = 1.0f / (1.0f + expf(-acc));
        }
    } else {
        (void)x_bf16; (void)gate_inp; (void)sg_f32; (void)T; (void)H;
    }
}

// ============================================================================
// A + B. Split-I `(pair, h)` `w13` (`P <= 128`) and high-occupancy `w2`
// ============================================================================

// Pops the lowest set bit of the 128-bit mask `(m0, m1, m2, m3)`; mask must be non-zero.
__device__ __forceinline__ uint32_t p33_pop128(uint32_t& m0, uint32_t& m1, uint32_t& m2, uint32_t& m3) {
    if (m0 != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m0));
        m0 &= m0 - 1u;
        return i;
    }
    if (m1 != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m1));
        m1 &= m1 - 1u;
        return 32u + i;
    }
    if (m2 != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m2));
        m2 &= m2 - 1u;
        return 64u + i;
    }
    const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m3));
    m3 &= m3 - 1u;
    return 96u + i;
}

// Zero-barrier wave32 `__ballot` dedup over `P <= 128` pairs. Returns true iff `pair` is the first pair routed to
// `my_e` (block-uniform), with `(m0..m3)` = all pairs routed to it.
__device__ __forceinline__ bool p33_owner128(const int32_t* __restrict__ expert_ids,
                                             uint32_t P,
                                             uint32_t pair,
                                             int32_t my_e,
                                             uint32_t lane,
                                             uint32_t& m0,
                                             uint32_t& m1,
                                             uint32_t& m2,
                                             uint32_t& m3) {
    m0 = static_cast<uint32_t>(__ballot((lane < P && expert_ids[lane] == my_e) ? 1 : 0));
    m1 = static_cast<uint32_t>(__ballot((lane + 32u < P && expert_ids[lane + 32u] == my_e) ? 1 : 0));
    m2 = static_cast<uint32_t>(__ballot((lane + 64u < P && expert_ids[lane + 64u] == my_e) ? 1 : 0));
    m3 = static_cast<uint32_t>(__ballot((lane + 96u < P && expert_ids[lane + 96u] == my_e) ? 1 : 0));
    uint32_t c0 = m0, c1 = m1, c2 = m2, c3 = m3;
    return p33_pop128(c0, c1, c2, c3) == pair;
}

// `kRows`-row `w13` WMMA: lane holds output rows `8*k_half + 0..7`, col `l_idx`. Same canonical 4-group block-128 FP32
// order as p31, so results match the `T <= 8` paths bit-for-bit.
template <int CT, bool kRuntime, uint32_t kRows>
__device__ __forceinline__ void p33_w13_rows(uint32_t ct,
                                               const int8_t* __restrict__ a_i8,
                                               const uint32_t* __restrict__ s_tok,
                                               const float (&s_sc)[kRows][32],
                                               const uint32_t* __restrict__ pg0,
                                               uint32_t rows,
                                               uint32_t H,
                                               uint32_t num_blks,
                                               uint32_t ti_delta_u,
                                               uint32_t lane,
                                               float (&tg)[8],
                                               float (&tu)[8]) {
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t nt_k   = num_blks * 8u;
    const uint32_t chunk  = (num_blks + 3u) >> 2;

    [[maybe_unused]] Fq2RtCodeMeta        rt_mt{};
    [[maybe_unused]] Fq2RtLaneMap         rt_lm{};
    [[maybe_unused]] Fitq2TileLaneMap<CT> ct_lm{};
    uint32_t                              kW = 0u;
    if constexpr (kRuntime) {
        rt_mt = fq2_rt_meta(ct);
        rt_lm = fq2_rt_make_lane_map(rt_mt, lane);
        kW    = rt_mt.w();
    } else {
        (void)ct;
        ct_lm = make_fitq2_tile_lane_map<CT>(lane);
        kW    = Fitq2Traits<CT>::kW;
    }
    const uint32_t t_step = (512u >> 4) * kW;
    const uint32_t u_off  = ti_delta_u * kW;

    auto fetch_w = [&](uint32_t off_u32) -> uint2 {
        const uint32_t* p = pg0 + off_u32;
        if constexpr (kRuntime) return fq2_rt_fetch_tile<true>(p, rt_mt, lane);
        else                    return fetch_tile2_16x16_regs_nt<CT>(p, lane);
    };
    auto unpack_w = [&](uint2 regs) -> uint2 {
        if constexpr (kRuntime) return fq2_rt_unpack_tile(regs, rt_mt, rt_lm);
        else                    return unpack_tile2_16x16_regs<CT>(regs, ct_lm);
    };

    const int8_t* a_lane_row = (l_idx < rows)
        ? (a_i8 + static_cast<uint64_t>(s_tok[l_idx]) * H + (k_half << 3))
        : nullptr;

    uint2 rg0 = fetch_w(0u);
    uint2 ru0 = fetch_w(u_off);
    [[maybe_unused]] uint2 rg1 = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 ru1 = make_uint2(0u, 0u);
    if constexpr (!kRuntime) {
        if (1u < nt_k) {
            rg1 = fetch_w(t_step);
            ru1 = fetch_w(t_step + u_off);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        tg[j] = 0.0f;
        tu[j] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t b_beg = g * chunk;
        const uint32_t b_end = u32_min(num_blks, b_beg + chunk);
        float gg[8], gu[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            gg[j] = 0.0f;
            gu[j] = 0.0f;
        }

        #pragma unroll 1
        for (uint32_t b = b_beg; b < b_end; ++b) {
            v8i32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
            v8i32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t tj0 = b * 8u;

            #pragma unroll 1
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tj = tj0 + t;
                uint2 bg, bu;
                if constexpr (kRuntime) {
                    uint2 rg_n = make_uint2(0u, 0u);
                    uint2 ru_n = make_uint2(0u, 0u);
                    if (tj + 1u < nt_k) {
                        const uint32_t off_n = (tj + 1u) * t_step;
                        rg_n = fetch_w(off_n);
                        ru_n = fetch_w(off_n + u_off);
                    }
                    bg  = unpack_w(rg0);
                    bu  = unpack_w(ru0);
                    rg0 = rg_n;
                    ru0 = ru_n;
                } else {
                    const uint32_t tjf = tj + 2u;
                    uint2 rg_f = make_uint2(0u, 0u);
                    uint2 ru_f = make_uint2(0u, 0u);
                    if (tjf < nt_k) {
                        const uint32_t off_f = tjf * t_step;
                        rg_f = fetch_w(off_f);
                        ru_f = fetch_w(off_f + u_off);
                    }
                    bg  = unpack_w(rg0);
                    bu  = unpack_w(ru0);
                    rg0 = rg1; ru0 = ru1;
                    rg1 = rg_f; ru1 = ru_f;
                }
                const uint2 a_frag = (a_lane_row != nullptr)
                    ? *reinterpret_cast<const uint2*>(a_lane_row + (tj << 4))
                    : make_uint2(0u, 0u);
                acc_g = fitq_wmma_i32_iu8(a_frag, bg, acc_g);
                acc_u = fitq_wmma_i32_iu8(a_frag, bu, acc_u);
            }

            // `kRows == 8`: `k_half == 1` results are never stored (rows <= 8); stay in bounds.
            const float* sc = &s_sc[(kRows == 8u) ? 0u : k_half * 8u][b];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                gg[j] += sc[j * 32u] * static_cast<float>(acc_g[j]);
                gu[j] += sc[j * 32u] * static_cast<float>(acc_u[j]);
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            tg[j] += gg[j];
            tu[j] += gu[j];
        }
    }
}

template <uint32_t kRows>
struct P33W13Lds {
    union {
        struct {
            float g[kRows][128];
            float u[kRows][128];
        } rt;
        float sh2[2][8][128]; // shared `gate` / `up` (8 KiB)
    } epi;
    float    sc[kRows][32];
    float    ws[kRows];
    float    wt[kRows];
    uint32_t slots[kRows];
    uint32_t tok[kRows];
};
static_assert(sizeof(P33W13Lds<8>) <= 10u * 1024u, "8-row w13 LDS must fit <= 10 KiB");
static_assert(sizeof(P33W13Lds<16>) <= 19u * 1024u, "16-row w13 LDS must fit <= 19 KiB (3 WGs/CU)");

// Grid: `[0, nb_is)` shared 128-col `Is` halves (only with `kHasShared`), then `2 * P` routed `(pair, h)` halves.
// `kShMode`: -1 = routed only; 0 = Plain8 shared `gate`+`up`; 12 / 14 = packed fq5 / fq6 shared `gate`+`up`
// (compile-time specialization: the generic runtime decoder next to the routed loops spills SGPRs).
template <int kShMode, bool kHotOnly, uint32_t kRows>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p33_moe_w13(const int8_t* __restrict__ a_i8,
                             const float* __restrict__ scale_blk_f32,
                             const float* __restrict__ wsuma_f32,
                             const int32_t* __restrict__ expert_ids,
                             const float* __restrict__ expert_wts,
                             const uint32_t* __restrict__ w13_slab,
                             const Fitq2ExpertDesc* __restrict__ descs,
                             const float* __restrict__ w13_srow_f32,
                             const uint32_t* __restrict__ w13_osigns_u32,
                             const uint32_t* __restrict__ w2_sign_in_u32,
                             uint16_t* __restrict__ mid_bf16_tmp,
                             int8_t* __restrict__ mid_a8_out,
                             float* __restrict__ mid_scale_blk_out,
                             float* __restrict__ wsuma_part_out, // [P, 2]
                             uint32_t cfg, // [0..4]=T, [5..9]=topk, [10..15]=H>>7, [16..23]=rot_out, [24..26]=act
                             float gate_cap,
                             float up_cap,
                             Fq2P31SharedGuUni sh_dev) {
    constexpr uint32_t kI  = 256u;
    constexpr uint32_t kN2 = 512u;
    const uint32_t T        = cfg & 31u;
    const uint32_t topk     = (cfg >> 5) & 31u;
    const uint32_t num_blks = (cfg >> 10) & 63u;
    const uint32_t H        = num_blks << 7;
    const uint32_t rot_out  = (cfg >> 16) & 255u;
    const uint32_t act      = (cfg >> 24) & 7u;
    const uint32_t P        = T * topk;
    uint32_t       bx       = blockIdx.x;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5; // 0..7
    const uint32_t lane     = tid & 31u;
    const uint32_t l_idx    = lane & 15u;
    const uint32_t k_half   = lane >> 4;

    __shared__ P33W13Lds<kRows> sl;

    if constexpr (kShMode >= 0) {
        const uint32_t meta  = sh_dev.meta;
        const uint32_t nb_is = (meta >> 26) & 15u;
        const uint32_t sh_Is = nb_is << 7;
        const uint32_t chunk = (num_blks + 3u) >> 2;
        if (bx < nb_is) {
            // 8 col-waves x 16 cols = 128 `Is` cols; every wave walks all 4 canonical K groups for all T tokens.
            const uint32_t row0  = bx * 128u;
            const uint32_t row_w = row0 + wave * 16u;
            const uint32_t loc   = wave * 16u + l_idx;
            #pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) { // 0 = gate, 1 = up
                const void*    w_pay = (pass == 0u) ? sh_dev.gate_payload : sh_dev.up_payload;
                float t0s = 0.0f, t1s = 0.0f, t2s = 0.0f, t3s = 0.0f;
                float t4s = 0.0f, t5s = 0.0f, t6s = 0.0f, t7s = 0.0f;
                #pragma unroll 1
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t hb = g * chunk;
                    const uint32_t he = u32_min(num_blks, hb + chunk);
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    shared_dot_multi_wmma_impl<(kShMode == 12) ? 12 : 14, kShMode == 0, false>(
                                          0u, a_i8, scale_blk_f32, w_pay, T, sh_Is, H, num_blks, row_w, hb, he,
                                          lane, l_idx, k_half, a0, a1, a2, a3, a4, a5, a6, a7);
                    t0s += a0; t1s += a1; t2s += a2; t3s += a3;
                    t4s += a4; t5s += a5; t6s += a6; t7s += a7;
                }
                if (k_half == 0u) {
                    sl.epi.sh2[pass][0][loc] = t0s;
                    if (T > 1u) sl.epi.sh2[pass][1][loc] = t1s;
                    if (T > 2u) sl.epi.sh2[pass][2][loc] = t2s;
                    if (T > 3u) sl.epi.sh2[pass][3][loc] = t3s;
                    if (T > 4u) sl.epi.sh2[pass][4][loc] = t4s;
                    if (T > 5u) sl.epi.sh2[pass][5][loc] = t5s;
                    if (T > 6u) sl.epi.sh2[pass][6][loc] = t6s;
                    if (T > 7u) sl.epi.sh2[pass][7][loc] = t7s;
                }
            }
            lds_barrier();

            if (wave < T) { // one wave per token: centre/scale, WHT-128, out_signs, SiLU * u
                const uint32_t g_is_p8 = meta & 1u;
                const uint32_t g_ct    = (meta >> 1) & 15u;
                const uint32_t g_rot   = (meta >> 5) & 255u;
                const uint32_t u_is_p8 = (meta >> 13) & 1u;
                const uint32_t u_ct    = (meta >> 14) & 15u;
                const uint32_t u_rot   = (meta >> 18) & 255u;
                const uint32_t t       = wave;
                const uint32_t col4    = lane * 4u;
                const float    ws      = wsuma_f32[t];
                const float    g_ctr   = (g_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(g_ct);
                const float    g_unit  = (g_is_p8 != 0u) ? 1.0f : sh_dev.gate_unit;
                const float    u_ctr   = (u_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(u_ct);
                const float    u_unit  = (u_is_p8 != 0u) ? 1.0f : sh_dev.up_unit;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c = col4 + i;
                    sl.epi.sh2[0][t][c] = (sh_dev.gate_srow_f32[row0 + c] * g_unit) * (sl.epi.sh2[0][t][c] - g_ctr * ws);
                    sl.epi.sh2[1][t][c] = (sh_dev.up_srow_f32[row0 + c] * u_unit) * (sl.epi.sh2[1][t][c] - u_ctr * ws);
                }
                wave32_hadamard_lds_128_strict(sl.epi.sh2[0][t], lane, g_rot);
                wave32_hadamard_lds_128_strict(sl.epi.sh2[1][t], lane, u_rot);

                const float4 g4 = *reinterpret_cast<const float4*>(sl.epi.sh2[0][t] + col4);
                const float4 u4 = *reinterpret_cast<const float4*>(sl.epi.sh2[1][t] + col4);
                float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                if (g_rot > 1u && sh_dev.gate_osigns != nullptr) {
                    g0 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 0u);
                    g1 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 1u);
                    g2 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 2u);
                    g3 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 3u);
                }
                if (u_rot > 1u && sh_dev.up_osigns != nullptr) {
                    u0 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 0u);
                    u1 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 1u);
                    u2 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 2u);
                    u3 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 3u);
                }
                const uint32_t b0 = f2bf_rne((g0 / (1.0f + expf(-g0))) * u0);
                const uint32_t b1 = f2bf_rne((g1 / (1.0f + expf(-g1))) * u1);
                const uint32_t b2 = f2bf_rne((g2 / (1.0f + expf(-g2))) * u2);
                const uint32_t b3 = f2bf_rne((g3 / (1.0f + expf(-g3))) * u3);
                uint16_t* dst = sh_dev.mid_bf16 + static_cast<uint64_t>(t) * sh_Is + row0 + col4;
                *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
            }
            return;
        }
        bx -= nb_is;
    } else {
        (void)sh_dev;
    }
    if (bx >= 2u * P) return;

    const uint32_t pair = bx >> 1;
    const uint32_t nb   = bx & 1u;
    const int32_t  my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    if (!p33_owner128(expert_ids, P, pair, my_e, lane, m0, m1, m2, m3)) return;

    const uint32_t  ti_g     = nb * 8u + wave;
    const uint32_t  col_loc  = wave * 16u + l_idx;
    const uint32_t  col_g    = nb * 128u + col_loc;
    const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
    const float*    sr_e     = w13_srow_f32 + static_cast<uint64_t>(e) * kN2;
    const float     centre   = fq2_centre_for_ct(ct);
    const float     sg_u     = sr_e[col_g] * desc.unit;
    const float     su_u     = sr_e[kI + col_g] * desc.unit;
    const uint32_t  kW_u32   = fq2_rt_meta(ct).w();
    const uint32_t* pg0      = exp_base + static_cast<uint64_t>(ti_g) * kW_u32;

    while ((m0 | m1 | m2 | m3) != 0u) {
        uint32_t rows = 0u;
        while ((m0 | m1 | m2 | m3) != 0u && rows < kRows) {
            const uint32_t sl_idx = p33_pop128(m0, m1, m2, m3);
            if (tid == 0u) {
                const uint32_t tk = (topk == 8u) ? (sl_idx >> 3) : (sl_idx / topk);
                sl.slots[rows] = sl_idx;
                sl.tok[rows]   = tk;
                sl.ws[rows]    = wsuma_f32[tk];
                sl.wt[rows]    = expert_wts[sl_idx];
            }
            ++rows;
        }
        lds_barrier();
        for (uint32_t idx = tid; idx < kRows * num_blks; idx += 256u) {
            const uint32_t r = idx / num_blks;
            const uint32_t b = idx - r * num_blks;
            sl.sc[r][b] = (r < rows) ? scale_blk_f32[static_cast<uint64_t>(sl.tok[r]) * num_blks + b] : 0.0f;
        }
        lds_barrier();

        float tg[8], tu[8];
        constexpr uint32_t kDU = kI >> 4; // gate -> up tile offset (16 n-tiles)
        if constexpr (!kHotOnly) {
            p33_w13_rows<10, true, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu);
        } else {
            switch (ct) {
                case 7u:  p33_w13_rows<7, false, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu); break;
                case 8u:  p33_w13_rows<8, false, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu); break;
                case 9u:  p33_w13_rows<9, false, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu); break;
                case 10u: p33_w13_rows<10, false, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu); break;
                case 11u: p33_w13_rows<11, false, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu); break;
                case 12u: p33_w13_rows<12, false, kRows>(ct, a_i8, sl.tok, sl.sc, pg0, rows, H, num_blks, kDU, lane, tg, tu); break;
                default: return; // unreachable: `kHotOnly` is host-gated on `code_mask`
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r = k_half * 8u + j;
            if (r < rows) {
                const float ws    = sl.ws[r];
                sl.epi.rt.g[r][col_loc] = sg_u * (tg[j] - centre * ws);
                sl.epi.rt.u[r][col_loc] = su_u * (tu[j] - centre * ws);
            }
        }
        lds_barrier();

        // One wave per row (rows `wave`, `wave + 8`): WHT-128 -> SwiGLU -> `w2_sign_in` -> WHT-128 -> A8.
        for (uint32_t j = wave; j < rows; j += 8u) {
            wave32_hadamard_lds_128_strict(sl.epi.rt.g[j], lane, rot_out);
            wave32_hadamard_lds_128_strict(sl.epi.rt.u[j], lane, rot_out);
            const uint32_t* os_e = (rot_out > 1u && w13_osigns_u32 != nullptr)
                                 ? (w13_osigns_u32 + static_cast<uint64_t>(e) * (kN2 >> 5))
                                 : nullptr;
            const uint32_t* sin_e  = w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
            const uint32_t  sl_idx = sl.slots[j];
            const float     wt     = sl.wt[j];
            const uint32_t  row0   = nb * 128u;
            const uint32_t  col4   = lane * 4u;
            const float4    g4     = *reinterpret_cast<const float4*>(sl.epi.rt.g[j] + col4);
            const float4    u4     = *reinterpret_cast<const float4*>(sl.epi.rt.u[j] + col4);
            float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
            float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
            if (os_e != nullptr) {
                g0 *= fitq_sign_at(os_e, row0 + col4 + 0u);
                g1 *= fitq_sign_at(os_e, row0 + col4 + 1u);
                g2 *= fitq_sign_at(os_e, row0 + col4 + 2u);
                g3 *= fitq_sign_at(os_e, row0 + col4 + 3u);
                u0 *= fitq_sign_at(os_e, kI + row0 + col4 + 0u);
                u1 *= fitq_sign_at(os_e, kI + row0 + col4 + 1u);
                u2 *= fitq_sign_at(os_e, kI + row0 + col4 + 2u);
                u3 *= fitq_sign_at(os_e, kI + row0 + col4 + 3u);
            }
            const uint16_t b0 = fitq_moe_act_bf16(g0, u0, wt, gate_cap, up_cap, act);
            const uint16_t b1 = fitq_moe_act_bf16(g1, u1, wt, gate_cap, up_cap, act);
            const uint16_t b2 = fitq_moe_act_bf16(g2, u2, wt, gate_cap, up_cap, act);
            const uint16_t b3 = fitq_moe_act_bf16(g3, u3, wt, gate_cap, up_cap, act);
            if (mid_bf16_tmp != nullptr) {
                uint16_t* md = mid_bf16_tmp + static_cast<uint64_t>(sl_idx) * kI + row0 + col4;
                *reinterpret_cast<uint2*>(md) = make_uint2(
                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                    static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
            }
            fq2_p31_rot128_quant_b128_wave(b0, b1, b2, b3, sin_e, nb, lane,
                                           mid_a8_out + static_cast<uint64_t>(sl_idx) * kI + row0,
                                           mid_scale_blk_out + static_cast<uint64_t>(sl_idx) * 2u + nb,
                                           wsuma_part_out + static_cast<uint64_t>(sl_idx) * 2u + nb);
        }
        if ((m0 | m1 | m2 | m3) != 0u) lds_barrier();
    }
}

// 16-row `w2` WMMA over `K = I = 256` (2 blocks x 8 tiles), `a` staged in LDS with a 272 B row stride.
template <int CT, bool kRuntime>
__device__ __forceinline__ void p33_w2_rows16(uint32_t ct,
                                              const int8_t (&s_a)[16][272],
                                              const float (&s_sc)[16][2],
                                              const uint32_t* __restrict__ pw0,
                                              uint32_t nt_n,
                                              uint32_t lane,
                                              float (&out)[8]) {
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    [[maybe_unused]] Fq2RtCodeMeta        rt_mt{};
    [[maybe_unused]] Fq2RtLaneMap         rt_lm{};
    [[maybe_unused]] Fitq2TileLaneMap<CT> ct_lm{};
    uint32_t                              kW = 0u;
    if constexpr (kRuntime) {
        rt_mt = fq2_rt_meta(ct);
        rt_lm = fq2_rt_make_lane_map(rt_mt, lane);
        kW    = rt_mt.w();
    } else {
        (void)ct;
        ct_lm = make_fitq2_tile_lane_map<CT>(lane);
        kW    = Fitq2Traits<CT>::kW;
    }
    const uint32_t t_step = nt_n * kW;

    auto fetch_w = [&](uint32_t tj) -> uint2 {
        const uint32_t* p = pw0 + tj * t_step;
        if constexpr (kRuntime) return fq2_rt_fetch_tile<true>(p, rt_mt, lane);
        else                    return fetch_tile2_16x16_regs_nt<CT>(p, lane);
    };
    auto unpack_w = [&](uint2 regs) -> uint2 {
        if constexpr (kRuntime) return fq2_rt_unpack_tile(regs, rt_mt, rt_lm);
        else                    return unpack_tile2_16x16_regs<CT>(regs, ct_lm);
    };

    uint2 r0 = fetch_w(0u);
    uint2 r1 = fetch_w(1u);
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) out[j] = 0.0f;

    #pragma unroll 1
    for (uint32_t b = 0u; b < 2u; ++b) {
        v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = b * 8u + t;
            const uint2    rf = (tj + 2u < 16u) ? fetch_w(tj + 2u) : make_uint2(0u, 0u);
            const uint2    q8 = unpack_w(r0);
            r0 = r1;
            r1 = rf;
            const uint2 a_frag = *reinterpret_cast<const uint2*>(&s_a[l_idx][(tj << 4) + (k_half << 3)]);
            acc = fitq_wmma_i32_iu8(a_frag, q8, acc);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            out[j] += s_sc[k_half * 8u + j][b] * static_cast<float>(acc[j]);
        }
    }
}

struct P33W2C16Lds {
    alignas(16) int8_t a[16][272]; // 256 + 16 B pad: avoids LDS bank conflicts across the 16 rows
    float    y[16][128];           // 8 KiB
    float    sc[16][2];
    float    ws[16];
    uint32_t slots[16];
};
static_assert(sizeof(P33W2C16Lds) <= 13u * 1024u, "P33W2C16Lds must fit <= 13 KiB (4 WGs/CU)");

// Grid `nb_h * P`: WG `(pair, nb)` owns 128 output cols; 8 waves x 16 cols.
template <bool kHotOnly>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p33_moe_c16_w2(const int8_t* __restrict__ mid_a8,
                            const float* __restrict__ mid_scale_blk_f32,
                            const float* __restrict__ mid_wsuma_f32,
                            const int32_t* __restrict__ expert_ids,
                            const uint32_t* __restrict__ w2_slab,
                            const Fitq2ExpertDesc* __restrict__ descs,
                            const float* __restrict__ w2_srow_f32,
                            const uint32_t* __restrict__ w2_osigns_u32,
                            uint16_t* __restrict__ y_pair_bf16,
                            uint32_t P,
                            uint32_t H,
                            uint32_t rot_out) {
    constexpr uint32_t kI = 256u;
    const uint32_t nb_h = H >> 7;
    const uint32_t bx   = blockIdx.x;
    if (bx >= nb_h * P) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    __shared__ P33W2C16Lds sl;

    const uint32_t pair = bx / nb_h;
    const uint32_t nb   = bx - pair * nb_h;
    const uint32_t row0 = nb * 128u;
    const int32_t  my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    if (!p33_owner128(expert_ids, P, pair, my_e, lane, m0, m1, m2, m3)) return;

    const uint32_t  loc    = wave * 16u + l_idx;
    const uint32_t  nt_n   = H >> 4;
    const float     centre = fq2_centre_for_ct(ct);
    const float     sr_u   = w2_srow_f32[static_cast<uint64_t>(e) * H + row0 + loc] * desc.unit;
    const uint32_t* pw0    = w2_slab + desc.payload_offset_u32
                             + static_cast<uint64_t>(nb * 8u + wave) * fq2_rt_meta(ct).w();

    while ((m0 | m1 | m2 | m3) != 0u) {
        uint32_t rows = 0u;
        while ((m0 | m1 | m2 | m3) != 0u && rows < 16u) {
            const uint32_t sl_idx = p33_pop128(m0, m1, m2, m3);
            if (tid == 0u) sl.slots[rows] = sl_idx;
            ++rows;
        }
        lds_barrier();
        {
            const uint32_t r = tid >> 4;          // 0..15 row
            const uint32_t c = (tid & 15u) << 4;  // 16 B chunk within 256 B
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) {
                v = *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(sl.slots[r]) * kI + c);
            }
            *reinterpret_cast<uint4*>(&sl.a[r][c]) = v;
        }
        if (tid < 32u) {
            const uint32_t r = tid >> 1;
            const uint32_t b = tid & 1u;
            sl.sc[r][b] = (r < rows) ? mid_scale_blk_f32[static_cast<uint64_t>(sl.slots[r]) * 2u + b] : 0.0f;
        }
        if (tid < rows) sl.ws[tid] = mid_wsuma_f32[sl.slots[tid]];
        lds_barrier();

        float acc[8];
        if constexpr (!kHotOnly) {
            p33_w2_rows16<10, true>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc);
        } else {
            switch (ct) {
                case 7u:  p33_w2_rows16<7, false>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc); break;
                case 8u:  p33_w2_rows16<8, false>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc); break;
                case 9u:  p33_w2_rows16<9, false>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc); break;
                case 10u: p33_w2_rows16<10, false>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc); break;
                case 11u: p33_w2_rows16<11, false>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc); break;
                case 12u: p33_w2_rows16<12, false>(ct, sl.a, sl.sc, pw0, nt_n, lane, acc); break;
                default: return; // unreachable: `kHotOnly` is host-gated on `code_mask`
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r = k_half * 8u + j;
            if (r < rows) sl.y[r][loc] = sr_u * (acc[j] - centre * sl.ws[r]);
        }
        lds_barrier();

        for (uint32_t j = wave; j < rows; j += 8u) {
            wave32_hadamard_lds_128_strict(sl.y[j], lane, rot_out);
            const uint32_t  os_stride = (H + 31u) >> 5;
            const uint32_t* os_e      = (rot_out > 1u && w2_osigns_u32 != nullptr)
                                      ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                                      : nullptr;
            const uint32_t  col4 = lane * 4u;
            const float4    v4   = *reinterpret_cast<const float4*>(sl.y[j] + col4);
            float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
            if (os_e != nullptr) {
                v0 *= fitq_sign_at(os_e, row0 + col4 + 0u);
                v1 *= fitq_sign_at(os_e, row0 + col4 + 1u);
                v2 *= fitq_sign_at(os_e, row0 + col4 + 2u);
                v3 *= fitq_sign_at(os_e, row0 + col4 + 3u);
            }
            const uint32_t b0 = f2bf_rne(v0);
            const uint32_t b1 = f2bf_rne(v1);
            const uint32_t b2 = f2bf_rne(v2);
            const uint32_t b3 = f2bf_rne(v3);
            uint16_t* dst = y_pair_bf16 + static_cast<uint64_t>(sl.slots[j]) * H + row0 + col4;
            *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
        if ((m0 | m1 | m2 | m3) != 0u) lds_barrier();
    }
}

// Canonical `k = 0..topk-1` FP32 sum; each thread owns 8 contiguous cols. Grid `(ceil(H / 512), T)`.
__global__ __launch_bounds__(64, 4)
void k_fitq2_p33_moe_c16_sum(const uint16_t* __restrict__ y_pair_bf16,
                             const int32_t* __restrict__ expert_ids,
                             const Fitq2ExpertDesc* __restrict__ descs,
                             void* __restrict__ y_out,
                             uint32_t out_is_f32,
                             uint32_t topk,
                             uint32_t H) {
    const uint32_t c = blockIdx.x * 512u + threadIdx.x * 8u;
    const uint32_t t = blockIdx.y;
    if (c >= H) return;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    const uint64_t p0 = static_cast<uint64_t>(t) * topk;
    #pragma unroll 1
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t e = expert_ids[p0 + k];
        if (e < 0 || descs[static_cast<uint32_t>(e)].code_type >= kFitq2NumCodeTypes) continue;
        const uint4 v = *reinterpret_cast<const uint4*>(y_pair_bf16 + (p0 + k) * H + c);
        r0 += bf2f(static_cast<uint16_t>(v.x & 0xFFFFu));
        r1 += bf2f(static_cast<uint16_t>(v.x >> 16));
        r2 += bf2f(static_cast<uint16_t>(v.y & 0xFFFFu));
        r3 += bf2f(static_cast<uint16_t>(v.y >> 16));
        r4 += bf2f(static_cast<uint16_t>(v.z & 0xFFFFu));
        r5 += bf2f(static_cast<uint16_t>(v.z >> 16));
        r6 += bf2f(static_cast<uint16_t>(v.w & 0xFFFFu));
        r7 += bf2f(static_cast<uint16_t>(v.w >> 16));
    }
    const uint64_t o = static_cast<uint64_t>(t) * H + c;
    if (out_is_f32 != 0u) {
        float* dst = static_cast<float*>(y_out) + o;
        *reinterpret_cast<float4*>(dst)      = make_float4(r0, r1, r2, r3);
        *reinterpret_cast<float4*>(dst + 4u) = make_float4(r4, r5, r6, r7);
    } else {
        uint16_t* dst = static_cast<uint16_t*>(y_out) + o;
        *reinterpret_cast<uint4*>(dst) = make_uint4(
            static_cast<uint32_t>(f2bf_rne(r0)) | (static_cast<uint32_t>(f2bf_rne(r1)) << 16),
            static_cast<uint32_t>(f2bf_rne(r2)) | (static_cast<uint32_t>(f2bf_rne(r3)) << 16),
            static_cast<uint32_t>(f2bf_rne(r4)) | (static_cast<uint32_t>(f2bf_rne(r5)) << 16),
            static_cast<uint32_t>(f2bf_rne(r6)) | (static_cast<uint32_t>(f2bf_rne(r7)) << 16));
    }
}

// ============================================================================
// Host gates & validation
// ============================================================================

std::atomic<int>      g_split2_override{-1};
std::atomic<int>      g_split2_min_t_override{-1};
std::atomic<int>      g_c16_override{-1};
std::atomic<int>      g_c16_min_t_override{-1};
std::atomic<uint64_t> g_cnt_split2{0u};
std::atomic<uint64_t> g_cnt_split2_shared{0u};
std::atomic<uint64_t> g_cnt_c16_w13{0u};
std::atomic<uint64_t> g_cnt_c16_w2{0u};

inline bool env_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline uint32_t env_u32_clamped(const char* name, uint32_t def, uint32_t lo, uint32_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const unsigned long x = std::strtoul(v, &end, 10);
    if (end == v) return def;
    return static_cast<uint32_t>(std::clamp<unsigned long>(x, lo, hi));
}

inline bool aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool shared_gu_ok(const Fitq2SharedMlpArgs* sh) noexcept {
    if (sh == nullptr) return true;
    if (sh->Is != 256u && sh->Is != 512u) return false;
    if (!valid_fitq2_weight(sh->gate_kind, sh->gate_code)) return false;
    if (!valid_fitq2_weight(sh->up_kind, sh->up_code)) return false;
    if (!is_pow2_1_to_128(sh->gate_rot_out) || !is_pow2_1_to_128(sh->up_rot_out)) return false;
    if (sh->gate_rot_out > 1u && sh->gate_osigns == nullptr) return false;
    if (sh->up_rot_out > 1u && sh->up_osigns == nullptr) return false;
    if (sh->x_bf16 == nullptr || sh->gate_inp_bf16 == nullptr ||
        sh->gate_payload == nullptr || sh->gate_srow_f32 == nullptr ||
        sh->up_payload == nullptr || sh->up_srow_f32 == nullptr ||
        sh->mid_bf16 == nullptr || sh->sg_f32 == nullptr) {
        return false;
    }
    return aligned16(sh->x_bf16) && aligned16(sh->gate_inp_bf16) &&
           (reinterpret_cast<uintptr_t>(sh->mid_bf16) & 7u) == 0u;
}

// Specialized shared kinds (see `k_fitq2_p33_moe_w13`): Plain8/Plain8 -> 0, fq5/fq5 -> 12, fq6/fq6 -> 14, else -1.
inline int shared_mode(const Fitq2SharedMlpArgs* sh) noexcept {
    if (sh == nullptr) return -1;
    if (sh->gate_kind != sh->up_kind) return -1;
    if (sh->gate_kind == FitqStorageKind::Plain8) return 0;
    if (sh->gate_code != sh->up_code) return -1;
    if (sh->gate_code == Fitq2CodeType::FQ5) return 12;
    if (sh->gate_code == Fitq2CodeType::FQ6) return 14;
    return -1;
}

// Shape contract shared by every `w13` path here (`T` / `P` limits are checked by the callers).
inline bool w13_shape_ok(const Fitq2MoeParams& p, uint32_t w2_rot_in) noexcept {
    if (p.topk == 0u || p.topk > 16u) return false;
    if (p.num_experts == 0u || p.num_experts > 65535u) return false;
    if (p.hidden_size < 128u || (p.hidden_size & 127u) != 0u || p.hidden_size > 4096u) return false;
    if (p.inter_size != 256u || w2_rot_in != 128u) return false;
    if (fitq2_eff_a8_block(p.hidden_size, p.a8_block_size) != 128u) return false;
    if (fitq2_eff_a8_block(p.inter_size, p.a8_block_size) != 128u) return false;
    return is_pow2_1_to_128(p.rot_out);
}

inline bool hot_only_mask(uint32_t code_mask) noexcept {
    const uint32_t mask = (code_mask & 0x7FFFu) ? (code_mask & 0x7FFFu) : 0x7FFFu;
    return (mask & ~kHotCodeMask) == 0u;
}

} // namespace

// ============================================================================
// Public host gates, counters & launchers
// ============================================================================

bool fitq2_p33_w13_split2_enabled() noexcept {
    const int ov = g_split2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = env_default_off("MAGNETO_FITQ2_P33_W13_SPLIT2");
    return v;
}

uint32_t fitq2_p33_w13_split2_min_t() noexcept {
    const int ov = g_split2_min_t_override.load(std::memory_order_relaxed);
    if (ov >= 0) return static_cast<uint32_t>(ov);
    static const uint32_t v = env_u32_clamped("MAGNETO_FITQ2_P33_W13_SPLIT2_MIN_T", 3u, 1u, 8u);
    return v;
}

bool fitq2_p33_moe_c16_enabled() noexcept {
    const int ov = g_c16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = env_default_off("MAGNETO_FITQ2_P33_MOE_C16");
    return v;
}

uint32_t fitq2_p33_moe_c16_min_t() noexcept {
    const int ov = g_c16_min_t_override.load(std::memory_order_relaxed);
    if (ov >= 0) return static_cast<uint32_t>(ov);
    static const uint32_t v = env_u32_clamped("MAGNETO_FITQ2_P33_MOE_C16_MIN_T", 9u, 1u, 16u);
    return v;
}

void fitq2_p33_set_w13_split2_override_for_test(int mode) noexcept {
    g_split2_override.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

void fitq2_p33_set_w13_split2_min_t_override_for_test(int min_t) noexcept {
    g_split2_min_t_override.store((min_t < 0) ? -1 : std::clamp(min_t, 1, 8), std::memory_order_relaxed);
}

void fitq2_p33_set_moe_c16_override_for_test(int mode) noexcept {
    g_c16_override.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

void fitq2_p33_set_moe_c16_min_t_override_for_test(int min_t) noexcept {
    g_c16_min_t_override.store((min_t < 0) ? -1 : std::clamp(min_t, 1, 16), std::memory_order_relaxed);
}

Fitq2P33MoeCounters fitq2_p33_moe_counters() noexcept {
    return {
        g_cnt_split2.load(std::memory_order_relaxed),
        g_cnt_split2_shared.load(std::memory_order_relaxed),
        g_cnt_c16_w13.load(std::memory_order_relaxed),
        g_cnt_c16_w2.load(std::memory_order_relaxed),
    };
}

void fitq2_p33_moe_reset_counters_for_test() noexcept {
    g_cnt_split2.store(0u, std::memory_order_relaxed);
    g_cnt_split2_shared.store(0u, std::memory_order_relaxed);
    g_cnt_c16_w13.store(0u, std::memory_order_relaxed);
    g_cnt_c16_w2.store(0u, std::memory_order_relaxed);
}

bool launch_fitq2_p33_moe_w13_split2(void* stream,
                                     const void* a_i8,
                                     const void* scale_blk_f32,
                                     const void* weighted_suma_f32,
                                     const void* expert_ids_i32,
                                     const void* expert_wts_f32,
                                     const void* w13_streams,
                                     const Fitq2ExpertDesc* w13_desc,
                                     const void* w13_srow_f32,
                                     const void* w13_osigns_u32,
                                     const void* w2_sign_in_u32,
                                     uint32_t w2_rot_in,
                                     void* mid_bf16_tmp,
                                     void* mid_a8_out,
                                     void* mid_scale_blk_out,
                                     void* mid_wsuma_out,
                                     const Fitq2MoeParams& p,
                                     void* splitk_ws,
                                     uint64_t splitk_ws_bytes,
                                     const Fitq2SharedMlpArgs* shared) {
    if (!fitq2_p33_w13_split2_enabled()) return false;
    const uint32_t T = p.num_rows;
    if (T == 0u || T > 8u || T < fitq2_p33_w13_split2_min_t()) return false;
    if (!w13_shape_ok(p, w2_rot_in) || !shared_gu_ok(shared)) return false;
    const int sh_mode = shared_mode(shared);
    if (shared != nullptr && sh_mode < 0) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || weighted_suma_f32 == nullptr ||
        expert_ids_i32 == nullptr || expert_wts_f32 == nullptr || w13_streams == nullptr ||
        w13_desc == nullptr || w13_srow_f32 == nullptr || w2_sign_in_u32 == nullptr ||
        mid_a8_out == nullptr || mid_scale_blk_out == nullptr || mid_wsuma_out == nullptr) {
        return false;
    }
    if (p.rot_out > 1u && w13_osigns_u32 == nullptr) return false;
    if (!aligned16(a_i8) || (reinterpret_cast<uintptr_t>(mid_bf16_tmp) & 7u) != 0u) return false;
    const uint32_t P = T * p.topk;
    if (splitk_ws == nullptr || !aligned16(splitk_ws) ||
        splitk_ws_bytes < static_cast<uint64_t>(P) * 2ULL * sizeof(float)) {
        return false;
    }

    auto s = static_cast<hipStream_t>(stream);
    Fq2P31SharedGuUni sh{};
    uint32_t          sh_wgs = 0u;
    if (shared != nullptr) {
        const uint32_t gp8 = (shared->gate_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        const uint32_t up8 = (shared->up_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        sh.x_bf16        = static_cast<const uint16_t*>(shared->x_bf16);
        sh.gate_inp      = static_cast<const uint16_t*>(shared->gate_inp_bf16);
        sh.gate_payload  = shared->gate_payload;
        sh.gate_srow_f32 = static_cast<const float*>(shared->gate_srow_f32);
        sh.gate_osigns   = static_cast<const uint32_t*>(shared->gate_osigns);
        sh.gate_unit     = shared->gate_unit;
        sh.up_payload    = shared->up_payload;
        sh.up_srow_f32   = static_cast<const float*>(shared->up_srow_f32);
        sh.up_osigns     = static_cast<const uint32_t*>(shared->up_osigns);
        sh.up_unit       = shared->up_unit;
        sh.mid_bf16      = static_cast<uint16_t*>(shared->mid_bf16);
        sh.sg_f32        = static_cast<float*>(shared->sg_f32);
        sh.meta          = gp8 | ((static_cast<uint32_t>(shared->gate_code) & 15u) << 1) |
                           ((shared->gate_rot_out & 255u) << 5) | (up8 << 13) |
                           ((static_cast<uint32_t>(shared->up_code) & 15u) << 14) |
                           ((shared->up_rot_out & 255u) << 18) | (((shared->Is >> 7) & 15u) << 26);
        sh_wgs = shared->Is >> 7;
    }

    const uint32_t cfg = (T & 31u) | ((p.topk & 31u) << 5) | (((p.hidden_size >> 7) & 63u) << 10) |
                         ((p.rot_out & 255u) << 16) | ((static_cast<uint32_t>(p.activation) & 7u) << 24);
    const uint32_t gx  = avoid_2048_wave_stall(2u * P + sh_wgs, 1u, 256u);
    auto*          part = static_cast<float*>(splitk_ws);

    auto launch = [&]<int kSh, bool kHot>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p33_moe_w13<kSh, kHot, 8u>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8), static_cast<const float*>(scale_blk_f32),
                           static_cast<const float*>(weighted_suma_f32),
                           static_cast<const int32_t*>(expert_ids_i32), static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint32_t*>(w13_streams), w13_desc,
                           static_cast<const float*>(w13_srow_f32), static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32), static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<int8_t*>(mid_a8_out), static_cast<float*>(mid_scale_blk_out), part,
                           cfg, p.gate_cap, p.up_cap, sh);
    };
    const bool  hot  = hot_only_mask(p.code_mask);
    const auto* eids = static_cast<const int32_t*>(expert_ids_i32);
    auto*       mws  = static_cast<float*>(mid_wsuma_out);
    auto launch_mode = [&]<int kSh>() {
        if (hot) launch.template operator()<kSh, true>();
        else     launch.template operator()<kSh, false>();
    };
    if (shared != nullptr) {
        if (sh_mode == 0)       launch_mode.template operator()<0>();
        else if (sh_mode == 12) launch_mode.template operator()<12>();
        else                    launch_mode.template operator()<14>();
        hipLaunchKernelGGL(k_fitq2_p33_wsuma_reduce2<true>, dim3(1), dim3(256), 0, s,
                           part, eids, w13_desc, mws, sh.x_bf16, sh.gate_inp, sh.sg_f32, T, P, p.hidden_size);
        g_cnt_split2_shared.fetch_add(1u, std::memory_order_relaxed);
    } else {
        launch_mode.template operator()<-1>();
        hipLaunchKernelGGL(k_fitq2_p33_wsuma_reduce2<false>, dim3((P + 255u) >> 8), dim3(256), 0, s,
                           part, eids, w13_desc, mws, nullptr, nullptr, nullptr, T, P, p.hidden_size);
    }
    g_cnt_split2.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool fitq2_p33_moe_c16_eligible(const Fitq2MoeParams& w13, const Fitq2MoeParams& w2, uint32_t w2_rot_in) noexcept {
    if (!fitq2_p33_moe_c16_enabled()) return false;
    const uint32_t T = w13.num_rows;
    if (T == 0u || T > 16u || T < fitq2_p33_moe_c16_min_t()) return false;
    if (w2.num_rows != T || w2.topk != w13.topk || w2.hidden_size != w13.hidden_size ||
        w2.inter_size != w13.inter_size) {
        return false;
    }
    if (static_cast<uint64_t>(T) * w13.topk > 128u) return false;
    return w13_shape_ok(w13, w2_rot_in) && is_pow2_1_to_128(w2.rot_out) &&
           fitq2_eff_a8_block(w2.inter_size, w2.a8_block_size) == 128u;
}

bool launch_fitq2_p33_moe_c16_w13(void* stream,
                                  const void* a_i8,
                                  const void* scale_blk_f32,
                                  const void* weighted_suma_f32,
                                  const void* expert_ids_i32,
                                  const void* expert_wts_f32,
                                  const void* w13_streams,
                                  const Fitq2ExpertDesc* w13_desc,
                                  const void* w13_srow_f32,
                                  const void* w13_osigns_u32,
                                  const void* w2_sign_in_u32,
                                  uint32_t w2_rot_in,
                                  void* mid_bf16_tmp,
                                  void* mid_a8_out,
                                  void* mid_scale_blk_out,
                                  void* mid_wsuma_out,
                                  const Fitq2MoeParams& p,
                                  void* wsuma_ws,
                                  uint64_t wsuma_ws_bytes) {
    if (!fitq2_p33_moe_c16_enabled()) return false;
    const uint32_t T = p.num_rows;
    if (T == 0u || T > 16u || T < fitq2_p33_moe_c16_min_t()) return false;
    if (!w13_shape_ok(p, w2_rot_in) || static_cast<uint64_t>(T) * p.topk > 128u) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || weighted_suma_f32 == nullptr ||
        expert_ids_i32 == nullptr || expert_wts_f32 == nullptr || w13_streams == nullptr ||
        w13_desc == nullptr || w13_srow_f32 == nullptr || w2_sign_in_u32 == nullptr ||
        mid_a8_out == nullptr || mid_scale_blk_out == nullptr || mid_wsuma_out == nullptr) {
        return false;
    }
    if (p.rot_out > 1u && w13_osigns_u32 == nullptr) return false;
    if (!aligned16(a_i8) || (reinterpret_cast<uintptr_t>(mid_bf16_tmp) & 7u) != 0u) return false;
    const uint32_t P = T * p.topk;
    if (wsuma_ws == nullptr || !aligned16(wsuma_ws) ||
        wsuma_ws_bytes < static_cast<uint64_t>(P) * 2ULL * sizeof(float)) {
        return false;
    }

    auto           s    = static_cast<hipStream_t>(stream);
    const uint32_t cfg  = (T & 31u) | ((p.topk & 31u) << 5) | (((p.hidden_size >> 7) & 63u) << 10) |
                          ((p.rot_out & 255u) << 16) | ((static_cast<uint32_t>(p.activation) & 7u) << 24);
    const uint32_t gx   = avoid_2048_wave_stall(2u * P, 1u, 256u);
    auto*          part = static_cast<float*>(wsuma_ws);

    auto launch = [&]<bool kHot>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p33_moe_w13<-1, kHot, 16u>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8), static_cast<const float*>(scale_blk_f32),
                           static_cast<const float*>(weighted_suma_f32),
                           static_cast<const int32_t*>(expert_ids_i32), static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint32_t*>(w13_streams), w13_desc,
                           static_cast<const float*>(w13_srow_f32), static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32), static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<int8_t*>(mid_a8_out), static_cast<float*>(mid_scale_blk_out), part,
                           cfg, p.gate_cap, p.up_cap, Fq2P31SharedGuUni{});
    };
    if (hot_only_mask(p.code_mask)) launch.template operator()<true>();
    else                            launch.template operator()<false>();
    hipLaunchKernelGGL(k_fitq2_p33_wsuma_reduce2<false>, dim3((P + 255u) >> 8), dim3(256), 0, s,
                       part, static_cast<const int32_t*>(expert_ids_i32), w13_desc,
                       static_cast<float*>(mid_wsuma_out), nullptr, nullptr, nullptr, T, P, p.hidden_size);
    g_cnt_c16_w13.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool launch_fitq2_p33_moe_c16_w2(void* stream,
                                 const void* mid_a8,
                                 const void* mid_scale_blk_f32,
                                 const void* mid_wsuma_f32,
                                 const void* expert_ids_i32,
                                 const void* w2_streams,
                                 const Fitq2ExpertDesc* w2_desc,
                                 const void* w2_srow_f32,
                                 const void* w2_osigns_u32,
                                 void* y_out,
                                 bool out_is_f32,
                                 const Fitq2MoeParams& p,
                                 void* y_pair_ws,
                                 uint64_t y_pair_ws_bytes) {
    if (!fitq2_p33_moe_c16_enabled()) return false;
    const uint32_t T = p.num_rows;
    if (T == 0u || T > 16u || T < fitq2_p33_moe_c16_min_t()) return false;
    if (p.topk == 0u || p.topk > 16u || static_cast<uint64_t>(T) * p.topk > 128u) return false;
    const uint32_t H = p.hidden_size;
    if (H < 128u || (H & 127u) != 0u || H > 4096u || p.inter_size != 256u) return false;
    if (fitq2_eff_a8_block(p.inter_size, p.a8_block_size) != 128u || !is_pow2_1_to_128(p.rot_out)) return false;
    if (mid_a8 == nullptr || mid_scale_blk_f32 == nullptr || mid_wsuma_f32 == nullptr ||
        expert_ids_i32 == nullptr || w2_streams == nullptr || w2_desc == nullptr ||
        w2_srow_f32 == nullptr || y_out == nullptr) {
        return false;
    }
    if (p.rot_out > 1u && w2_osigns_u32 == nullptr) return false;
    if (!aligned16(mid_a8) || !aligned16(y_out)) return false;
    const uint32_t P = T * p.topk;
    if (y_pair_ws == nullptr || !aligned16(y_pair_ws) ||
        y_pair_ws_bytes < static_cast<uint64_t>(P) * H * sizeof(uint16_t)) {
        return false;
    }

    auto           s      = static_cast<hipStream_t>(stream);
    auto*          y_pair = static_cast<uint16_t*>(y_pair_ws);
    const uint32_t gx     = avoid_2048_wave_stall((H >> 7) * P, 1u, 256u);

    auto launch = [&]<bool kHot>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p33_moe_c16_w2<kHot>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8), static_cast<const float*>(mid_scale_blk_f32),
                           static_cast<const float*>(mid_wsuma_f32), static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_streams), w2_desc,
                           static_cast<const float*>(w2_srow_f32), static_cast<const uint32_t*>(w2_osigns_u32),
                           y_pair, P, H, p.rot_out);
    };
    if (hot_only_mask(p.code_mask)) launch.template operator()<true>();
    else                            launch.template operator()<false>();
    hipLaunchKernelGGL(k_fitq2_p33_moe_c16_sum, dim3((H + 511u) >> 9, T), dim3(64), 0, s,
                       y_pair, static_cast<const int32_t*>(expert_ids_i32), w2_desc,
                       y_out, out_is_f32 ? 1u : 0u, p.topk, H);
    g_cnt_c16_w2.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

} // namespace magneto::kernels
