// core/kernels/fitq2_p31_moe.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) Phase 31 FITQ 2.0 Decode MoE + Shared Expert
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`) by `cmake/HipR9700.cmake`
// (filename does NOT match `_wmma`/`wmma_`).
//
// Hard `gfx1201` invariants:
//   - ZERO register spills (`PRIV=0, VSP=0, SSP=0`) across 100% of kernels (zero runtime-indexed local arrays!).
//   - LDS-only barriers (`lds_barrier()`, `g_inv=0`, NEVER `__syncthreads()`).
//   - ZERO global atomics anywhere in this TU.
//   - HipGraph-safe (cached host gates, fixed grids with block-uniform early exits, no host syncs, no allocs).
//   - 0-bit-diff `rows_exact` across `T = 1, 2, 4, 8` (canonical 4-group block-128 reduction in Stage 1; exact
//     ascending block-128 & `k = 0..topk-1` + `sg * shared_down` LAST in Stage 2).
//   - Hot-code compile-time specialization (`ct = 7..12`: `fq2p5..fq5`) + compact cold runtime fallback (`0..6, 13, 14`)
//     with 2-deep NT weight register prefetch for routed experts and L2-cached loads for shared_down (`T >= 2`).

#include "fitq2_p31_moe.hpp"

#include "fitq2_device.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

// ============================================================================
// 0. Host Gates, Env Thresholds, Counters & Common Helpers
// ============================================================================

std::atomic<int>      g_dec_override{-1};
std::atomic<int>      g_w13_sk_max_t_override{-1};
std::atomic<int>      g_w2_comb_min_t_override{-1};

std::atomic<uint64_t> g_cnt_w13_unified{0u};
std::atomic<uint64_t> g_cnt_w13_unified_shared{0u};
std::atomic<uint64_t> g_cnt_w13_sk_fast{0u};
std::atomic<uint64_t> g_cnt_w13_sk_fast_shared{0u};
std::atomic<uint64_t> g_cnt_w2_comb{0u};
std::atomic<uint64_t> g_cnt_w2_comb_shared{0u};
std::atomic<uint64_t> g_cnt_w2_p1p2_fast{0u};
std::atomic<uint64_t> g_cnt_w2_p1p2_shared{0u};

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

inline uint64_t align256_u64(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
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

// ============================================================================
// 3. Shared Expert Device Parameter PODs
// ============================================================================

struct Fq2P31SharedGuDev {
    const uint16_t* x_bf16;
    const uint16_t* gate_inp;
    const void*     gate_payload;
    const float*    gate_srow_f32;
    const uint32_t* gate_osigns;
    float           gate_unit;
    uint32_t        gate_is_p8;
    uint32_t        gate_ct;
    uint32_t        gate_rot_out;
    const void*     up_payload;
    const float*    up_srow_f32;
    const uint32_t* up_osigns;
    float           up_unit;
    uint32_t        up_is_p8;
    uint32_t        up_ct;
    uint32_t        up_rot_out;
    uint16_t*       mid_bf16;
    float*          sg_f32;
    uint32_t        Is;
};

struct Fq2P31SharedDownDev {
    const uint16_t* mid_bf16;
    const float*    sg_f32;
    const void*     down_payload;
    const float*    down_srow_f32;
    const uint32_t* down_sign_in;
    const uint32_t* down_osigns;
    float           down_unit;
    uint32_t        down_is_p8;
    uint32_t        down_ct;
    uint32_t        down_rot_out;
    uint32_t        Is;
};

// ============================================================================
// 4. Core 2-Deep Prefetch K-Loops (Compile-Time Hot `<CT>` + Compact Runtime)
// ============================================================================

// --- 4a. Routed `w13` 1-row SIMT over block range `[b_beg, b_end)` (2-deep NT prefetch) ---
template <int CT>
__device__ __forceinline__ void w13_simt_dot_range_ct(const int8_t* __restrict__ s_a_base,
                                                      const float* __restrict__ s_sc,
                                                      const uint32_t* __restrict__ exp_base,
                                                      uint32_t ti_g,
                                                      uint32_t ti_u,
                                                      uint32_t nt_n,
                                                      uint32_t b_beg,
                                                      uint32_t b_end,
                                                      uint32_t a_k_base,
                                                      uint32_t lane,
                                                      uint32_t k_half,
                                                      float& fp32_g,
                                                      float& fp32_u) {
    if (b_beg >= b_end) return;
    const auto     lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t tj_beg = b_beg * 8u;
    const uint32_t tj_end = b_end * 8u;
    constexpr uint64_t kW = Fitq2Traits<CT>::kW;
    const uint64_t t_step = static_cast<uint64_t>(nt_n) * kW;
    const uint32_t* pg0   = exp_base + static_cast<uint64_t>(ti_g) * kW;
    const uint32_t* pu0   = exp_base + static_cast<uint64_t>(ti_u) * kW;

    uint2 rg0 = fetch_tile2_16x16_regs_nt<CT>(pg0 + static_cast<uint64_t>(tj_beg) * t_step, lane);
    uint2 ru0 = fetch_tile2_16x16_regs_nt<CT>(pu0 + static_cast<uint64_t>(tj_beg) * t_step, lane);
    uint2 rg1 = (tj_beg + 1u < tj_end)
              ? fetch_tile2_16x16_regs_nt<CT>(pg0 + static_cast<uint64_t>(tj_beg + 1u) * t_step, lane)
              : make_uint2(0u, 0u);
    uint2 ru1 = (tj_beg + 1u < tj_end)
              ? fetch_tile2_16x16_regs_nt<CT>(pu0 + static_cast<uint64_t>(tj_beg + 1u) * t_step, lane)
              : make_uint2(0u, 0u);

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc_g = 0;
        int32_t acc_u = 0;
        const uint32_t tj0 = b * 8u;

        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj  = tj0 + t;
            const uint32_t tjf = tj + 2u;
            uint2 rg_f = make_uint2(0u, 0u);
            uint2 ru_f = make_uint2(0u, 0u);
            if (tjf < tj_end) {
                const uint64_t off_f = static_cast<uint64_t>(tjf) * t_step;
                rg_f = fetch_tile2_16x16_regs_nt<CT>(pg0 + off_f, lane);
                ru_f = fetch_tile2_16x16_regs_nt<CT>(pu0 + off_f, lane);
            }
            const uint2 qg = unpack_tile2_16x16_regs<CT>(rg0, lmap);
            const uint2 qu = unpack_tile2_16x16_regs<CT>(ru0, lmap);
            rg0 = rg1; ru0 = ru1;
            rg1 = rg_f; ru1 = ru_f;

            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
            acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
            acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
            acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
        }

        const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
        const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
        const float   sc    = s_sc[b];
        fp32_g += sc * static_cast<float>(tot_g);
        fp32_u += sc * static_cast<float>(tot_u);
    }
}

__device__ __forceinline__ void w13_simt_dot_range_rt(uint32_t ct,
                                                      const int8_t* __restrict__ s_a_base,
                                                      const float* __restrict__ s_sc,
                                                      const uint32_t* __restrict__ exp_base,
                                                      uint32_t ti_g,
                                                      uint32_t ti_u,
                                                      uint32_t nt_n,
                                                      uint32_t b_beg,
                                                      uint32_t b_end,
                                                      uint32_t a_k_base,
                                                      uint32_t lane,
                                                      uint32_t k_half,
                                                      float& fp32_g,
                                                      float& fp32_u) {
    if (b_beg >= b_end) return;
    const Fq2RtCodeMeta mt     = fq2_rt_meta(ct);
    const Fq2RtLaneMap  lmap   = fq2_rt_make_lane_map(mt, lane);
    const uint32_t      tj_beg = b_beg * 8u;
    const uint32_t      tj_end = b_end * 8u;
    const uint32_t      kW     = mt.w();
    const uint32_t      t_step = nt_n * kW;
    const uint32_t      u_off  = (ti_u - ti_g) * kW;
    const uint32_t*     pg0    = exp_base + static_cast<uint64_t>(ti_g) * kW;

    uint2 rg0 = fq2_rt_fetch_tile<true>(pg0 + tj_beg * t_step, mt, lane);
    uint2 ru0 = fq2_rt_fetch_tile<true>(pg0 + tj_beg * t_step + u_off, mt, lane);

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc_g = 0;
        int32_t acc_u = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 rg_n = make_uint2(0u, 0u);
            uint2 ru_n = make_uint2(0u, 0u);
            if (tj + 1u < tj_end) {
                const uint32_t off_n = (tj + 1u) * t_step;
                rg_n = fq2_rt_fetch_tile<true>(pg0 + off_n, mt, lane);
                ru_n = fq2_rt_fetch_tile<true>(pg0 + off_n + u_off, mt, lane);
            }
            const uint2 qg = fq2_rt_unpack_tile(rg0, mt, lmap);
            const uint2 qu = fq2_rt_unpack_tile(ru0, mt, lmap);
            rg0 = rg_n;
            ru0 = ru_n;

            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
            acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
            acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
            acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
        }
        const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
        const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
        const float   sc    = s_sc[b];
        fp32_g += sc * static_cast<float>(tot_g);
        fp32_u += sc * static_cast<float>(tot_u);
    }
}

template <bool kHotOnly>
__device__ __forceinline__ void w13_simt_dot_range_dispatch(uint32_t ct,
                                                            const int8_t* __restrict__ s_a_base,
                                                            const float* __restrict__ s_sc,
                                                            const uint32_t* __restrict__ exp_base,
                                                            uint32_t ti_g,
                                                            uint32_t ti_u,
                                                            uint32_t nt_n,
                                                            uint32_t b_beg,
                                                            uint32_t b_end,
                                                            uint32_t a_k_base,
                                                            uint32_t lane,
                                                            uint32_t k_half,
                                                            float& fp32_g,
                                                            float& fp32_u) {
    if constexpr (!kHotOnly) {
        w13_simt_dot_range_rt(ct, s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u);
        return;
    }
    switch (ct) {
        case 7u:  w13_simt_dot_range_ct<7>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 8u:  w13_simt_dot_range_ct<8>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 9u:  w13_simt_dot_range_ct<9>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 10u: w13_simt_dot_range_ct<10>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 11u: w13_simt_dot_range_ct<11>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 12u: w13_simt_dot_range_ct<12>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        default: break;
    }
}

// --- 4b. Routed `w13` Multi-Row (`2..8` rows) WMMA over all 4 canonical groups (2-deep NT prefetch) ---
// Reads `a_i8` directly from L1/L2 cache (<= 16 KiB total for T<=8) => ZERO `lds_barrier()` inside K-loop!
template <int CT, bool kRuntime, uint32_t kEpiCols = 256u>
__device__ __forceinline__ void w13_wmma_rows8_groups4(uint32_t ct,
                                                       const int8_t* __restrict__ a_i8,
                                                       const uint32_t* __restrict__ s_tok,
                                                       const float (&s_sc)[8][32],
                                                       float (&s_epi_g)[8][kEpiCols],
                                                       float (&s_epi_u)[8][kEpiCols],
                                                       const uint32_t* __restrict__ exp_base,
                                                       uint32_t rows,
                                                       uint32_t H,
                                                       uint32_t num_blks,
                                                       uint32_t ti_g,
                                                       uint32_t ti_u,
                                                       uint32_t nt_n,
                                                       uint32_t col_g,
                                                       uint32_t lane,
                                                       uint32_t l_idx,
                                                       uint32_t k_half) {
    const uint32_t nt_k  = num_blks * 8u;
    const uint32_t chunk = (num_blks + 3u) >> 2;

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

    const uint32_t  t_step = nt_n * kW;
    const uint32_t  u_off  = (ti_u - ti_g) * kW;
    const uint32_t* pg0    = exp_base + static_cast<uint64_t>(ti_g) * kW;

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

    #pragma unroll 1
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t b_beg = g * chunk;
        const uint32_t b_end = u32_min(num_blks, b_beg + chunk);
        float grp_g0 = 0.0f, grp_g1 = 0.0f, grp_g2 = 0.0f, grp_g3 = 0.0f;
        float grp_g4 = 0.0f, grp_g5 = 0.0f, grp_g6 = 0.0f, grp_g7 = 0.0f;
        float grp_u0 = 0.0f, grp_u1 = 0.0f, grp_u2 = 0.0f, grp_u3 = 0.0f;
        float grp_u4 = 0.0f, grp_u5 = 0.0f, grp_u6 = 0.0f, grp_u7 = 0.0f;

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

            if (k_half == 0u) {
                grp_g0 += s_sc[0][b] * static_cast<float>(acc_g[0]);
                grp_g1 += s_sc[1][b] * static_cast<float>(acc_g[1]);
                grp_g2 += s_sc[2][b] * static_cast<float>(acc_g[2]);
                grp_g3 += s_sc[3][b] * static_cast<float>(acc_g[3]);
                grp_g4 += s_sc[4][b] * static_cast<float>(acc_g[4]);
                grp_g5 += s_sc[5][b] * static_cast<float>(acc_g[5]);
                grp_g6 += s_sc[6][b] * static_cast<float>(acc_g[6]);
                grp_g7 += s_sc[7][b] * static_cast<float>(acc_g[7]);

                grp_u0 += s_sc[0][b] * static_cast<float>(acc_u[0]);
                grp_u1 += s_sc[1][b] * static_cast<float>(acc_u[1]);
                grp_u2 += s_sc[2][b] * static_cast<float>(acc_u[2]);
                grp_u3 += s_sc[3][b] * static_cast<float>(acc_u[3]);
                grp_u4 += s_sc[4][b] * static_cast<float>(acc_u[4]);
                grp_u5 += s_sc[5][b] * static_cast<float>(acc_u[5]);
                grp_u6 += s_sc[6][b] * static_cast<float>(acc_u[6]);
                grp_u7 += s_sc[7][b] * static_cast<float>(acc_u[7]);
            }
        }

        if (k_half == 0u) {
            if (g == 0u) {
                s_epi_g[0][col_g] = 0.0f + grp_g0; s_epi_u[0][col_g] = 0.0f + grp_u0;
                s_epi_g[1][col_g] = 0.0f + grp_g1; s_epi_u[1][col_g] = 0.0f + grp_u1;
                s_epi_g[2][col_g] = 0.0f + grp_g2; s_epi_u[2][col_g] = 0.0f + grp_u2;
                s_epi_g[3][col_g] = 0.0f + grp_g3; s_epi_u[3][col_g] = 0.0f + grp_u3;
                s_epi_g[4][col_g] = 0.0f + grp_g4; s_epi_u[4][col_g] = 0.0f + grp_u4;
                s_epi_g[5][col_g] = 0.0f + grp_g5; s_epi_u[5][col_g] = 0.0f + grp_u5;
                s_epi_g[6][col_g] = 0.0f + grp_g6; s_epi_u[6][col_g] = 0.0f + grp_u6;
                s_epi_g[7][col_g] = 0.0f + grp_g7; s_epi_u[7][col_g] = 0.0f + grp_u7;
            } else {
                s_epi_g[0][col_g] += grp_g0; s_epi_u[0][col_g] += grp_u0;
                s_epi_g[1][col_g] += grp_g1; s_epi_u[1][col_g] += grp_u1;
                s_epi_g[2][col_g] += grp_g2; s_epi_u[2][col_g] += grp_u2;
                s_epi_g[3][col_g] += grp_g3; s_epi_u[3][col_g] += grp_u3;
                s_epi_g[4][col_g] += grp_g4; s_epi_u[4][col_g] += grp_u4;
                s_epi_g[5][col_g] += grp_g5; s_epi_u[5][col_g] += grp_u5;
                s_epi_g[6][col_g] += grp_g6; s_epi_u[6][col_g] += grp_u6;
                s_epi_g[7][col_g] += grp_g7; s_epi_u[7][col_g] += grp_u7;
            }
        }
    }
}

template <bool kHotOnly, uint32_t kEpiCols = 256u>
__device__ __forceinline__ void w13_wmma_rows8_dispatch(uint32_t ct,
                                                        const int8_t* __restrict__ a_i8,
                                                        const uint32_t* __restrict__ s_tok,
                                                        const float (&s_sc)[8][32],
                                                        float (&s_epi_g)[8][kEpiCols],
                                                        float (&s_epi_u)[8][kEpiCols],
                                                        const uint32_t* __restrict__ exp_base,
                                                        uint32_t rows,
                                                        uint32_t H,
                                                        uint32_t num_blks,
                                                        uint32_t ti_g,
                                                        uint32_t ti_u,
                                                        uint32_t nt_n,
                                                        uint32_t col_g,
                                                        uint32_t lane,
                                                        uint32_t l_idx,
                                                        uint32_t k_half) {
    if constexpr (!kHotOnly) {
        w13_wmma_rows8_groups4<10, true, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half);
        return;
    }
    switch (ct) {
        case 7u:  w13_wmma_rows8_groups4<7, false, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half); break;
        case 8u:  w13_wmma_rows8_groups4<8, false, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half); break;
        case 9u:  w13_wmma_rows8_groups4<9, false, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half); break;
        case 10u: w13_wmma_rows8_groups4<10, false, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half); break;
        case 11u: w13_wmma_rows8_groups4<11, false, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half); break;
        case 12u: w13_wmma_rows8_groups4<12, false, kEpiCols>(ct, a_i8, s_tok, s_sc, s_epi_g, s_epi_u, exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g, lane, l_idx, k_half); break;
        default: break;
    }
}

// --- 4c. Single-Matrix Dot over `[b_beg, b_end)` for Routed `w2` & Shared `gate`/`up`/`down` ---
template <int CT, bool kNT>
__device__ __forceinline__ float single_dot_range_ct(const int8_t* __restrict__ s_a_base,
                                                     const float* __restrict__ s_sc,
                                                     const uint32_t* __restrict__ w_base,
                                                     uint32_t ti,
                                                     uint32_t nt_n,
                                                     uint32_t b_beg,
                                                     uint32_t b_end,
                                                     uint32_t a_k_base,
                                                     uint32_t lane,
                                                     uint32_t k_half) {
    if (b_beg >= b_end) return 0.0f;
    const auto     lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t tj_beg = b_beg * 8u;
    const uint32_t tj_end = b_end * 8u;
    constexpr uint64_t kW = Fitq2Traits<CT>::kW;
    const uint64_t t_step = static_cast<uint64_t>(nt_n) * kW;
    const uint32_t* pw0   = w_base + static_cast<uint64_t>(ti) * kW;

    auto fetch = [&](uint32_t tj) -> uint2 {
        const uint32_t* p = pw0 + static_cast<uint64_t>(tj) * t_step;
        if constexpr (kNT) return fetch_tile2_16x16_regs_nt<CT>(p, lane);
        else               return fetch_tile2_16x16_regs<CT>(p, lane);
    };

    uint2 rw0 = fetch(tj_beg);
    uint2 rw1 = (tj_beg + 1u < tj_end) ? fetch(tj_beg + 1u) : make_uint2(0u, 0u);
    float fp32_acc = 0.0f;

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj  = tj0 + t;
            const uint32_t tjf = tj + 2u;
            uint2 rw_f = (tjf < tj_end) ? fetch(tjf) : make_uint2(0u, 0u);
            const uint2 q8 = unpack_tile2_16x16_regs<CT>(rw0, lmap);
            rw0 = rw1;
            rw1 = rw_f;
            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += s_sc[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

template <bool kNT>
__device__ __forceinline__ float single_dot_range_rt(uint32_t ct,
                                                     const int8_t* __restrict__ s_a_base,
                                                     const float* __restrict__ s_sc,
                                                     const uint32_t* __restrict__ w_base,
                                                     uint32_t ti,
                                                     uint32_t nt_n,
                                                     uint32_t b_beg,
                                                     uint32_t b_end,
                                                     uint32_t a_k_base,
                                                     uint32_t lane,
                                                     uint32_t k_half) {
    if (b_beg >= b_end) return 0.0f;
    const Fq2RtCodeMeta mt     = fq2_rt_meta(ct);
    const Fq2RtLaneMap  lmap   = fq2_rt_make_lane_map(mt, lane);
    const uint32_t      tj_beg = b_beg * 8u;
    const uint32_t      tj_end = b_end * 8u;
    const uint64_t      kW     = mt.w();
    const uint64_t      t_step = static_cast<uint64_t>(nt_n) * kW;
    const uint32_t*     pw0    = w_base + static_cast<uint64_t>(ti) * kW;

    uint2 rw0 = fq2_rt_fetch_tile<kNT>(pw0 + static_cast<uint64_t>(tj_beg) * t_step, mt, lane);
    float fp32_acc = 0.0f;

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 rw_n = (tj + 1u < tj_end)
                       ? fq2_rt_fetch_tile<kNT>(pw0 + static_cast<uint64_t>(tj + 1u) * t_step, mt, lane)
                       : make_uint2(0u, 0u);
            const uint2 q8 = fq2_rt_unpack_tile(rw0, mt, lmap);
            rw0 = rw_n;
            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += s_sc[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

__device__ __forceinline__ float single_dot_range_plain8(const int8_t* __restrict__ s_a_base,
                                                         const float* __restrict__ s_sc,
                                                         const uint8_t* __restrict__ w_u8,
                                                         uint32_t N,
                                                         uint32_t K,
                                                         uint32_t row_w,
                                                         uint32_t b_beg,
                                                         uint32_t b_end,
                                                         uint32_t a_k_base,
                                                         uint32_t lane,
                                                         uint32_t k_half) {
    float fp32_acc = 0.0f;
    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj      = tj0 + t;
            const uint2    q8      = load_plain8_tile_16x16_wave32(w_u8, N, K, row_w, tj << 4, lane);
            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += s_sc[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

template <bool kHotOnly, bool kNT = true>
__device__ __forceinline__ float w2_dot_range_dispatch(uint32_t ct,
                                                       const int8_t* __restrict__ s_a_base,
                                                       const float* __restrict__ s_sc,
                                                       const uint32_t* __restrict__ w_base,
                                                       uint32_t ti,
                                                       uint32_t nt_n,
                                                       uint32_t b_beg,
                                                       uint32_t b_end,
                                                       uint32_t a_k_base,
                                                       uint32_t lane,
                                                       uint32_t k_half) {
    switch (ct) {
        case 7u:  return single_dot_range_ct<7, kNT>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
        case 8u:  return single_dot_range_ct<8, kNT>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
        case 9u:  return single_dot_range_ct<9, kNT>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
        case 10u: return single_dot_range_ct<10, kNT>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
        case 11u: return single_dot_range_ct<11, kNT>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
        case 12u: return single_dot_range_ct<12, kNT>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
        default:
            if constexpr (!kHotOnly) {
                return single_dot_range_rt<kNT>(ct, s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
            }
            return 0.0f;
    }
}

// Shared-expert single-row dot (supports Plain8 + Packed hot fq5/fq6 + compact runtime fallback).
template <bool kNT>
__device__ __forceinline__ float shared_dot_1row_dispatch(uint32_t is_p8,
                                                          uint32_t ct,
                                                          const int8_t* __restrict__ s_a_base,
                                                          const float* __restrict__ s_sc,
                                                          const void* __restrict__ w_payload,
                                                          uint32_t N,
                                                          uint32_t K,
                                                          uint32_t row_w,
                                                          uint32_t b_beg,
                                                          uint32_t b_end,
                                                          uint32_t a_k_base,
                                                          uint32_t lane,
                                                          uint32_t k_half) {
    if (is_p8 != 0u) {
        return single_dot_range_plain8(s_a_base, s_sc, static_cast<const uint8_t*>(w_payload),
                                       N, K, row_w, b_beg, b_end, a_k_base, lane, k_half);
    }
    const uint32_t* w32  = static_cast<const uint32_t*>(w_payload);
    const uint32_t  ti   = row_w >> 4;
    const uint32_t  nt_n = N >> 4;
    if (ct == 14u) return single_dot_range_ct<14, kNT>(s_a_base, s_sc, w32, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
    if (ct == 12u) return single_dot_range_ct<12, kNT>(s_a_base, s_sc, w32, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
    return single_dot_range_rt<kNT>(ct, s_a_base, s_sc, w32, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
}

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

__device__ __forceinline__ void shared_dot_multi_wmma(uint32_t is_p8,
                                                      uint32_t ct,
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
    if (is_p8 != 0u) {
        shared_dot_multi_wmma_impl<14, true, false>(ct, a_i8, scale_blk_f32, w_payload, T, N, H, num_blks, row_w,
                                                    b_beg, b_end, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
    } else {
        shared_dot_multi_wmma_impl<14, false, true>(ct, a_i8, scale_blk_f32, w_payload, T, N, H, num_blks, row_w,
                                                    b_beg, b_end, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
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

// ============================================================================
// 5. Stage 1A: 1-Launch ZERO-Split-K Unified `w13 + SwiGLU + WHT-128 + A8 Quant`
//    (+ In-WG `__ballot` Dedup + WMMA for `rows >= 2` + Co-Dispatched Shared `gate/up + sg`)
// ============================================================================

struct W13UnifiedLds {
    alignas(16) int8_t a_single[4096]; // H <= 4096 B for rows == 1 SIMT
    union {
        struct {
            float g[8][256]; // 8 KiB
            float u[8][256]; // 8 KiB
        } rt;
        float sh4[4][8][128]; // exact same 16 KiB for shared KW=2 4-group reduction!
    } epi;
    float    sc[8][32]; // 1 KiB
    float    ws[8];
    float    wt[8];
    float    wsuma_half[8][2];
    uint32_t slots[8];
    uint32_t tok[8];
};
static_assert(sizeof(W13UnifiedLds) <= 23u * 1024u, "W13UnifiedLds must fit <= 23 KiB (2 WGs/CU)");

template <bool kHasShared, bool kHotOnly>
__global__ __launch_bounds__(512, 1)
void k_fitq2_moe_w13_dec_unified(const int8_t* __restrict__ a_i8,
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
                                 float* __restrict__ mid_wsuma_out,
                                 uint32_t cfg, // [0..3]=T, [4..8]=topk, [9..14]=H>>7, [15..22]=rot_out, [23..25]=act
                                 float gate_cap,
                                 float up_cap,
                                 Fq2P31SharedGuUni sh_dev) {
    constexpr uint32_t kI  = 256u;
    constexpr uint32_t kN2 = 512u;
    const uint32_t T        = cfg & 15u;
    const uint32_t topk     = (cfg >> 4) & 31u;
    const uint32_t num_blks = (cfg >> 9) & 63u;
    const uint32_t H        = num_blks << 7;
    const uint32_t rot_out  = (cfg >> 15) & 255u;
    const uint32_t act      = (cfg >> 23) & 7u;
    const uint32_t P        = T * topk;
    const uint32_t bx       = blockIdx.x;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5; // 0..15
    const uint32_t lane     = tid & 31u;
    const uint32_t l_idx    = lane & 15u;
    const uint32_t k_half   = lane >> 4;
    const uint32_t chunk    = (num_blks + 3u) >> 2;

    __shared__ W13UnifiedLds sl;

    // ---- Branch 1: Co-Dispatched FITQ 2.0 Shared Expert (`gate + up + silu` AND `sg`) ----
    if constexpr (kHasShared) {
        if (bx >= P) {
            const uint32_t sh_blk = bx - P;
            const uint32_t meta   = sh_dev.meta;
            const uint32_t nb_is  = (meta >> 26) & 15u;
            const uint32_t sh_Is  = nb_is << 7;
            if (sh_blk == nb_is) {
                // `sg[t] = sigmoid(dot(gate_inp, x[t]))` in exact wave32 `bf_dot8` order.
                for (uint32_t t = wave; t < T; t += 16u) {
                    const uint16_t* xr = sh_dev.x_bf16 + static_cast<uint64_t>(t) * H;
                    float acc = 0.0f;
                    for (uint32_t c = lane * 8u; c < H; c += 256u) {
                        const uint4 wv = *reinterpret_cast<const uint4*>(sh_dev.gate_inp + c);
                        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
                        acc += bf_dot8(wv, xv);
                    }
                    acc = wave32_sum(acc);
                    if (lane == 0u) sh_dev.sg_f32[t] = 1.0f / (1.0f + expf(-acc));
                }
                return;
            }
            if (sh_blk >= nb_is) return; // stall-padding early exit

            // `NW = 8` col-waves x `KW = 2` K-waves = 16 waves: owns 128 cols (`nb = sh_blk`), all T tokens at once!
            const uint32_t nw    = wave & 7u;
            const uint32_t kw    = wave >> 3; // 0 => groups 0,1; 1 => groups 2,3
            const uint32_t row0  = sh_blk * 128u;
            const uint32_t row_w = row0 + nw * 16u;
            const uint32_t loc   = nw * 16u + l_idx;

            // Two passes: pass 0 = Gate -> Slot 0, pass 1 = Up -> Slot 1 (minimal live SGPRs -> SSP=0!).
            #pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t is_p8 = (pass == 0u) ? (meta & 1u) : ((meta >> 13) & 1u);
                const uint32_t s_ct  = (pass == 0u) ? ((meta >> 1) & 15u) : ((meta >> 14) & 15u);
                const void*    w_pay = (pass == 0u) ? sh_dev.gate_payload : sh_dev.up_payload;

                #pragma unroll 1
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t hb = ((kw << 1) + half) * chunk;
                    const uint32_t he = u32_min(num_blks, hb + chunk);
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    shared_dot_multi_wmma(is_p8, s_ct, a_i8, scale_blk_f32, w_pay,
                                          T, sh_Is, H, num_blks, row_w, hb, he,
                                          lane, l_idx, k_half, a0, a1, a2, a3, a4, a5, a6, a7);
                    if (k_half == 0u) {
                        if (kw == 0u) {
                            if (half == 0u) {
                                sl.epi.sh4[pass][0][loc] = 0.0f + a0;
                                if (T > 1u) sl.epi.sh4[pass][1][loc] = 0.0f + a1;
                                if (T > 2u) sl.epi.sh4[pass][2][loc] = 0.0f + a2;
                                if (T > 3u) sl.epi.sh4[pass][3][loc] = 0.0f + a3;
                                if (T > 4u) sl.epi.sh4[pass][4][loc] = 0.0f + a4;
                                if (T > 5u) sl.epi.sh4[pass][5][loc] = 0.0f + a5;
                                if (T > 6u) sl.epi.sh4[pass][6][loc] = 0.0f + a6;
                                if (T > 7u) sl.epi.sh4[pass][7][loc] = 0.0f + a7;
                            } else {
                                sl.epi.sh4[pass][0][loc] += a0;
                                if (T > 1u) sl.epi.sh4[pass][1][loc] += a1;
                                if (T > 2u) sl.epi.sh4[pass][2][loc] += a2;
                                if (T > 3u) sl.epi.sh4[pass][3][loc] += a3;
                                if (T > 4u) sl.epi.sh4[pass][4][loc] += a4;
                                if (T > 5u) sl.epi.sh4[pass][5][loc] += a5;
                                if (T > 6u) sl.epi.sh4[pass][6][loc] += a6;
                                if (T > 7u) sl.epi.sh4[pass][7][loc] += a7;
                            }
                        } else {
                            const uint32_t slot = pass + 1u + half;
                            sl.epi.sh4[slot][0][loc] = a0;
                            if (T > 1u) sl.epi.sh4[slot][1][loc] = a1;
                            if (T > 2u) sl.epi.sh4[slot][2][loc] = a2;
                            if (T > 3u) sl.epi.sh4[slot][3][loc] = a3;
                            if (T > 4u) sl.epi.sh4[slot][4][loc] = a4;
                            if (T > 5u) sl.epi.sh4[slot][5][loc] = a5;
                            if (T > 6u) sl.epi.sh4[slot][6][loc] = a6;
                            if (T > 7u) sl.epi.sh4[slot][7][loc] = a7;
                        }
                    }
                }
                lds_barrier();

                if (pass == 0u) {
                    if (wave < T) {
                        const uint32_t t      = wave;
                        const uint32_t col4   = lane * 4u;
                        const float    ws     = wsuma_f32[t];
                        const float    centre = (is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(s_ct);
                        const float    unit   = (is_p8 != 0u) ? 1.0f : sh_dev.gate_unit;
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint32_t c   = col4 + i;
                            const float    sum = (sl.epi.sh4[0][t][c] + sl.epi.sh4[1][t][c]) + sl.epi.sh4[2][t][c];
                            sl.epi.sh4[0][t][c] = (sh_dev.gate_srow_f32[row0 + c] * unit) * (sum - centre * ws);
                        }
                    }
                    lds_barrier();
                }
            }

            // 3. Fused WHT-128 + out_signs + SiLU*u -> `shared->mid_bf16`
            if (wave < T) {
                const uint32_t u_is_p8 = (meta >> 13) & 1u;
                const uint32_t u_ct    = (meta >> 14) & 15u;
                const uint32_t g_rot   = (meta >> 5) & 255u;
                const uint32_t u_rot   = (meta >> 18) & 255u;
                const uint32_t t       = wave;
                const uint32_t col4    = lane * 4u;
                const float    ws      = wsuma_f32[t];
                const float    centre  = (u_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(u_ct);
                const float    unit    = (u_is_p8 != 0u) ? 1.0f : sh_dev.up_unit;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c   = col4 + i;
                    const float    sum = (sl.epi.sh4[1][t][c] + sl.epi.sh4[2][t][c]) + sl.epi.sh4[3][t][c];
                    sl.epi.sh4[1][t][c] = (sh_dev.up_srow_f32[row0 + c] * unit) * (sum - centre * ws);
                }
                wave_lds_fence();
                wave32_hadamard_lds_128_strict(sl.epi.sh4[0][t], lane, g_rot);
                wave32_hadamard_lds_128_strict(sl.epi.sh4[1][t], lane, u_rot);

                const float4 g4 = *reinterpret_cast<const float4*>(sl.epi.sh4[0][t] + col4);
                const float4 u4 = *reinterpret_cast<const float4*>(sl.epi.sh4[1][t] + col4);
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
    } else {
        (void)sh_dev;
        if (bx >= P) return;
    }

    // ---- Branch 2: Routed Expert `w13` with Zero-Barrier Wave32 `__ballot` Deduplication ----
    const uint32_t pair = bx;
    const int32_t  my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    uint64_t rem_mask = 0ULL;
    if (P <= 64u) {
        const uint32_t eq_lo = static_cast<uint32_t>(__ballot((lane < P && expert_ids[lane] == my_e) ? 1 : 0));
        const uint32_t eq_hi = static_cast<uint32_t>(__ballot(((lane + 32u) < P && expert_ids[lane + 32u] == my_e) ? 1 : 0));
        const uint64_t mask  = static_cast<uint64_t>(eq_lo) | (static_cast<uint64_t>(eq_hi) << 32);
        const uint32_t first = static_cast<uint32_t>(__builtin_ctzll(mask));
        if (first != pair) return; // block-uniform early exit: first occurrence owns all rows of `my_e`!
        rem_mask = mask;
    } else {
        rem_mask = 1ULL; // fallback for P > 64 (topk > 8 & T == 8): no dedup, 1 row per WG
    }

    const uint32_t  ti_g      = wave;       // 0..15 (256 gate cols)
    const uint32_t  ti_u      = 16u + wave; // 16..31 (256 up cols)
    const uint32_t  col_g     = wave * 16u + l_idx;
    const uint32_t  nt_n      = kN2 >> 4; // 32
    const uint32_t* exp_base  = w13_slab + desc.payload_offset_u32;
    const float*    sr_e      = w13_srow_f32 + static_cast<uint64_t>(e) * kN2;
    const float     centre    = fq2_centre_for_ct(ct);
    const float     sg_u      = sr_e[col_g] * desc.unit;
    const float     su_u      = sr_e[kI + col_g] * desc.unit;

    while (rem_mask != 0ULL) {
        uint32_t rows = 0u;
        if (P <= 64u) {
            uint64_t tmp = rem_mask;
            while (tmp != 0ULL && rows < 8u) {
                const uint32_t sl_idx = static_cast<uint32_t>(__builtin_ctzll(tmp));
                tmp &= (tmp - 1ULL);
                if (tid == 0u) {
                    sl.slots[rows] = sl_idx;
                    const uint32_t tk = (topk == 8u) ? (sl_idx >> 3) : (sl_idx / topk);
                    sl.tok[rows] = tk;
                    sl.ws[rows]  = wsuma_f32[tk];
                    sl.wt[rows]  = expert_wts[sl_idx];
                }
                ++rows;
            }
            rem_mask = tmp;
        } else {
            rows = 1u;
            if (tid == 0u) {
                sl.slots[0] = pair;
                const uint32_t tk = (topk == 8u) ? (pair >> 3) : (pair / topk);
                sl.tok[0] = tk;
                sl.ws[0]  = wsuma_f32[tk];
                sl.wt[0]  = expert_wts[pair];
            }
            rem_mask = 0ULL;
        }
        lds_barrier();

        if (rows == 1u) {
            // Ultra-lean 1-row SIMT path: stage full `a_i8[tok, 0..H-1]` ONCE -> ZERO barriers inside K-loop!
            const uint32_t tk  = sl.tok[0];
            const uint32_t n16 = H >> 4;
            if (tid < n16) {
                reinterpret_cast<uint4*>(sl.a_single)[tid] =
                    *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(tk) * H + (tid << 4));
            }
            if (tid < num_blks) {
                sl.sc[0][tid] = scale_blk_f32[static_cast<uint64_t>(tk) * num_blks + tid];
            }
            lds_barrier();

            float sum_g = 0.0f;
            float sum_u = 0.0f;
            #pragma unroll 1
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t b_beg = g * chunk;
                const uint32_t b_end = u32_min(num_blks, b_beg + chunk);
                float grp_g = 0.0f;
                float grp_u = 0.0f;
                w13_simt_dot_range_dispatch<kHotOnly>(ct, sl.a_single, sl.sc[0], exp_base, ti_g, ti_u, nt_n,
                                                      b_beg, b_end, 0u, lane, k_half, grp_g, grp_u);
                sum_g += grp_g;
                sum_u += grp_u;
            }
            if (k_half == 0u) {
                const float ws = sl.ws[0];
                sl.epi.rt.g[0][col_g] = sg_u * (sum_g - centre * ws);
                sl.epi.rt.u[0][col_g] = su_u * (sum_u - centre * ws);
            }
            lds_barrier();
        } else {
            // Multi-row (`2..8` rows) WMMA path: reads expert weights ONCE & L1/L2 `a_i8` with ZERO K-loop barriers!
            const uint32_t sc_tot = 8u * num_blks;
            if (tid < sc_tot) {
                const uint32_t r = tid / num_blks;
                const uint32_t b = tid - r * num_blks;
                sl.sc[r][b] = (r < rows) ? scale_blk_f32[static_cast<uint64_t>(sl.tok[r]) * num_blks + b] : 0.0f;
            }
            lds_barrier();
            w13_wmma_rows8_dispatch<kHotOnly>(ct, a_i8, sl.tok, sl.sc, sl.epi.rt.g, sl.epi.rt.u,
                                              exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_g,
                                              lane, l_idx, k_half);
            if (k_half == 0u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (j < rows) {
                        const float ws = sl.ws[j];
                        sl.epi.rt.g[j][col_g] = sg_u * (sl.epi.rt.g[j][col_g] - centre * ws);
                        sl.epi.rt.u[j][col_g] = su_u * (sl.epi.rt.u[j][col_g] - centre * ws);
                    }
                }
            }
            lds_barrier();
        }

        // Parallel `R_out^{-1}` WHT-128 across up to 4 rows at once (all 16 waves busy!).
        for (uint32_t r0 = 0u; r0 < rows; r0 += 4u) {
            const uint32_t j   = r0 + (wave >> 2);
            const uint32_t sub = wave & 3u;
            if (j < rows) {
                if (sub == 0u)      wave32_hadamard_lds_128_strict(sl.epi.rt.g[j] + 0u,   lane, rot_out);
                else if (sub == 1u) wave32_hadamard_lds_128_strict(sl.epi.rt.g[j] + 128u, lane, rot_out);
                else if (sub == 2u) wave32_hadamard_lds_128_strict(sl.epi.rt.u[j] + 0u,   lane, rot_out);
                else                wave32_hadamard_lds_128_strict(sl.epi.rt.u[j] + 128u, lane, rot_out);
            }
        }
        lds_barrier();

        // Parallel SwiGLU + `w2_sign_in` + WHT-128 + Block-128 A8 quant across ALL `rows <= 8` (`2*rows <= 16` waves!).
        {
            const uint32_t* os_e = (rot_out > 1u && w13_osigns_u32 != nullptr)
                                 ? (w13_osigns_u32 + static_cast<uint64_t>(e) * (kN2 >> 5))
                                 : nullptr;
            const uint32_t* sin_e = w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
            const uint32_t j  = wave >> 1;
            const uint32_t nb = wave & 1u;
            if (j < rows) {
                const uint32_t sl_idx = sl.slots[j];
                const float    wt     = sl.wt[j];
                const uint32_t row0   = nb * 128u;
                const uint32_t col4   = lane * 4u;
                const float4   g4     = *reinterpret_cast<const float4*>(sl.epi.rt.g[j] + row0 + col4);
                const float4   u4     = *reinterpret_cast<const float4*>(sl.epi.rt.u[j] + row0 + col4);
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
                                               &sl.wsuma_half[j][nb]);
            }
        }
        lds_barrier();

        if (tid < rows) {
            mid_wsuma_out[sl.slots[tid]] = sl.wsuma_half[tid][0] + sl.wsuma_half[tid][1];
        }
        if (rem_mask != 0ULL) lds_barrier();
    }
}

// --- 5b. 2-WG/Expert Split (`nb = 0..1`, `256T = 8 waves`, 13.5 KiB LDS => 4 WGs/CU & ~90 active WGs on 64 CUs!) ---
struct W13Split2Lds {
    alignas(16) int8_t a_single[4096]; // H <= 4096 B for rows == 1 SIMT
    union {
        struct {
            float g[8][128]; // 4 KiB
            float u[8][128]; // 4 KiB
        } rt;
        float sh2[2][8][128]; // 8 KiB
    } epi;
    float    sc[8][32]; // 1 KiB
    float    ws[8];
    float    wt[8];
    uint32_t slots[8];
    uint32_t tok[8];
};
static_assert(sizeof(W13Split2Lds) <= 14u * 1024u, "W13Split2Lds must fit <= 14 KiB (4 WGs/CU)");

template <bool kHotOnly>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_dec_unified_split2(const int8_t* __restrict__ a_i8,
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
                                        float* __restrict__ wsuma_part_out, // [P, 2] L2-resident partial wsuma
                                        uint32_t cfg,
                                        float gate_cap,
                                        float up_cap) {
    constexpr uint32_t kI  = 256u;
    constexpr uint32_t kN2 = 512u;
    const uint32_t T        = cfg & 15u;
    const uint32_t topk     = (cfg >> 4) & 31u;
    const uint32_t num_blks = (cfg >> 9) & 63u;
    const uint32_t H        = num_blks << 7;
    const uint32_t rot_out  = (cfg >> 15) & 255u;
    const uint32_t act      = (cfg >> 23) & 7u;
    const uint32_t P        = T * topk;
    const uint32_t bx       = blockIdx.x;
    if (bx >= 2u * P) return;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5; // 0..7
    const uint32_t lane     = tid & 31u;
    const uint32_t l_idx    = lane & 15u;
    const uint32_t k_half   = lane >> 4;
    const uint32_t chunk    = (num_blks + 3u) >> 2;

    __shared__ W13Split2Lds sl;

    const uint32_t pair = bx >> 1;
    const uint32_t nb   = bx & 1u;
    const int32_t  my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    uint64_t rem_mask = 0ULL;
    if (P <= 64u) {
        const uint32_t eq_lo = static_cast<uint32_t>(__ballot((lane < P && expert_ids[lane] == my_e) ? 1 : 0));
        const uint32_t eq_hi = static_cast<uint32_t>(__ballot(((lane + 32u) < P && expert_ids[lane + 32u] == my_e) ? 1 : 0));
        const uint64_t mask  = static_cast<uint64_t>(eq_lo) | (static_cast<uint64_t>(eq_hi) << 32);
        const uint32_t first = static_cast<uint32_t>(__builtin_ctzll(mask));
        if (first != pair) return;
        rem_mask = mask;
    } else {
        rem_mask = 1ULL;
    }

    const uint32_t  ti_g     = nb * 8u + wave;
    const uint32_t  ti_u     = 16u + ti_g;
    const uint32_t  col_loc  = wave * 16u + l_idx;
    const uint32_t  col_g    = nb * 128u + col_loc;
    const uint32_t  nt_n     = kN2 >> 4;
    const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
    const float*    sr_e     = w13_srow_f32 + static_cast<uint64_t>(e) * kN2;
    const float     centre   = fq2_centre_for_ct(ct);
    const float     sg_u     = sr_e[col_g] * desc.unit;
    const float     su_u     = sr_e[kI + col_g] * desc.unit;

    while (rem_mask != 0ULL) {
        uint32_t rows = 0u;
        if (P <= 64u) {
            uint64_t tmp = rem_mask;
            while (tmp != 0ULL && rows < 8u) {
                const uint32_t sl_idx = static_cast<uint32_t>(__builtin_ctzll(tmp));
                tmp &= (tmp - 1ULL);
                if (tid == 0u) {
                    sl.slots[rows] = sl_idx;
                    const uint32_t tk = (topk == 8u) ? (sl_idx >> 3) : (sl_idx / topk);
                    sl.tok[rows] = tk;
                    sl.ws[rows]  = wsuma_f32[tk];
                    sl.wt[rows]  = expert_wts[sl_idx];
                }
                ++rows;
            }
            rem_mask = tmp;
        } else {
            rows = 1u;
            if (tid == 0u) {
                sl.slots[0] = pair;
                const uint32_t tk = (topk == 8u) ? (pair >> 3) : (pair / topk);
                sl.tok[0] = tk;
                sl.ws[0]  = wsuma_f32[tk];
                sl.wt[0]  = expert_wts[pair];
            }
            rem_mask = 0ULL;
        }
        lds_barrier();

        if (rows == 1u) {
            const uint32_t tk  = sl.tok[0];
            const uint32_t n16 = H >> 4;
            for (uint32_t idx = tid; idx < n16; idx += 256u) {
                reinterpret_cast<uint4*>(sl.a_single)[idx] =
                    *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(tk) * H + (idx << 4));
            }
            if (tid < num_blks) {
                sl.sc[0][tid] = scale_blk_f32[static_cast<uint64_t>(tk) * num_blks + tid];
            }
            lds_barrier();

            float sum_g = 0.0f;
            float sum_u = 0.0f;
            #pragma unroll 1
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t b_beg = g * chunk;
                const uint32_t b_end = u32_min(num_blks, b_beg + chunk);
                float grp_g = 0.0f, grp_u = 0.0f;
                w13_simt_dot_range_dispatch<kHotOnly>(ct, sl.a_single, sl.sc[0], exp_base, ti_g, ti_u, nt_n,
                                                      b_beg, b_end, 0u, lane, k_half, grp_g, grp_u);
                sum_g += grp_g;
                sum_u += grp_u;
            }
            if (k_half == 0u) {
                const float ws = sl.ws[0];
                sl.epi.rt.g[0][col_loc] = sg_u * (sum_g - centre * ws);
                sl.epi.rt.u[0][col_loc] = su_u * (sum_u - centre * ws);
            }
            lds_barrier();
        } else {
            const uint32_t sc_tot = 8u * num_blks;
            for (uint32_t idx = tid; idx < sc_tot; idx += 256u) {
                const uint32_t r = idx / num_blks;
                const uint32_t b = idx - r * num_blks;
                sl.sc[r][b] = (r < rows) ? scale_blk_f32[static_cast<uint64_t>(sl.tok[r]) * num_blks + b] : 0.0f;
            }
            lds_barrier();
            w13_wmma_rows8_dispatch<kHotOnly, 128u>(ct, a_i8, sl.tok, sl.sc, sl.epi.rt.g, sl.epi.rt.u,
                                                    exp_base, rows, H, num_blks, ti_g, ti_u, nt_n, col_loc,
                                                    lane, l_idx, k_half);
            if (k_half == 0u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (j < rows) {
                        const float ws = sl.ws[j];
                        sl.epi.rt.g[j][col_loc] = sg_u * (sl.epi.rt.g[j][col_loc] - centre * ws);
                        sl.epi.rt.u[j][col_loc] = su_u * (sl.epi.rt.u[j][col_loc] - centre * ws);
                    }
                }
            }
            lds_barrier();
        }

        // Parallel WHT-128 across 4 rows at once (2 waves/row: gate + up => all 8 waves busy!).
        for (uint32_t r0 = 0u; r0 < rows; r0 += 4u) {
            const uint32_t j   = r0 + (wave >> 1);
            const uint32_t sub = wave & 1u;
            if (j < rows) {
                if (sub == 0u) wave32_hadamard_lds_128_strict(sl.epi.rt.g[j], lane, rot_out);
                else           wave32_hadamard_lds_128_strict(sl.epi.rt.u[j], lane, rot_out);
            }
        }
        lds_barrier();

        // Parallel SwiGLU + `w2_sign_in` + WHT-128 + Block-128 A8 quant across ALL `rows <= 8` (1 wave/row!).
        if (wave < rows) {
            const uint32_t* os_e = (rot_out > 1u && w13_osigns_u32 != nullptr)
                                 ? (w13_osigns_u32 + static_cast<uint64_t>(e) * (kN2 >> 5))
                                 : nullptr;
            const uint32_t* sin_e = w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
            const uint32_t j      = wave;
            const uint32_t sl_idx = sl.slots[j];
            const float    wt     = sl.wt[j];
            const uint32_t row0   = nb * 128u;
            const uint32_t col4   = lane * 4u;
            const float4   g4     = *reinterpret_cast<const float4*>(sl.epi.rt.g[j] + col4);
            const float4   u4     = *reinterpret_cast<const float4*>(sl.epi.rt.u[j] + col4);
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
        if (rem_mask != 0ULL) lds_barrier();
    }
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_p31_sum_wsuma_2(const float* __restrict__ wsuma_part,
                             float* __restrict__ mid_wsuma_out,
                             uint32_t P) {
    const uint32_t p = blockIdx.x * 128u + threadIdx.x;
    if (p < P) mid_wsuma_out[p] = wsuma_part[p * 2u] + wsuma_part[p * 2u + 1u];
}

// Tiny 1-WG kernel combining `mid_wsuma_out[p] = wsuma_part[2*p] + wsuma_part[2*p+1]` and `sg_f32`.
__global__ __launch_bounds__(256, 2)
void k_fitq2_p31_sum_wsuma_and_sg(const float* __restrict__ wsuma_part,
                                  float* __restrict__ mid_wsuma_out,
                                  const uint16_t* __restrict__ x_bf16,
                                  const uint16_t* __restrict__ gate_inp,
                                  float* __restrict__ sg_f32,
                                  uint32_t T,
                                  uint32_t P,
                                  uint32_t H) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid < P) mid_wsuma_out[tid] = wsuma_part[tid * 2u] + wsuma_part[tid * 2u + 1u];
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
}

// Lean shared `gate + up + silu` kernel (`nb_is` WGs, zero routed/sg SGPRs => SSP=0!).
__global__ __launch_bounds__(256, 2)
void k_fitq2_p31_shared_gu_dec_256(const int8_t* __restrict__ a_i8,
                                   const float* __restrict__ scale_blk_f32,
                                   const float* __restrict__ wsuma_f32,
                                   uint32_t T,
                                   uint32_t num_blks,
                                   const void* __restrict__ gate_payload,
                                   const float* __restrict__ gate_srow_f32,
                                   const uint32_t* __restrict__ gate_osigns,
                                   float gate_unit,
                                   const void* __restrict__ up_payload,
                                   const float* __restrict__ up_srow_f32,
                                   const uint32_t* __restrict__ up_osigns,
                                   float up_unit,
                                   uint16_t* __restrict__ mid_bf16,
                                   uint32_t meta) {
    const uint32_t bx    = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t l_idx = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t nb_is = (meta >> 26) & 15u;
    const uint32_t sh_Is = nb_is << 7;
    const uint32_t H     = num_blks << 7;
    if (bx >= nb_is) return;

    __shared__ float s_sh2[2][8][128];
    const uint32_t chunk = (num_blks + 3u) >> 2;
    const uint32_t row0  = bx * 128u;
    const uint32_t row_w = row0 + wave * 16u;
    const uint32_t loc   = wave * 16u + l_idx;

    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t is_p8 = (pass == 0u) ? (meta & 1u) : ((meta >> 13) & 1u);
        const uint32_t s_ct  = (pass == 0u) ? ((meta >> 1) & 15u) : ((meta >> 14) & 15u);
        const void*    w_pay = (pass == 0u) ? gate_payload : up_payload;
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t hb = g * chunk;
            const uint32_t he = u32_min(num_blks, hb + chunk);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            shared_dot_multi_wmma(is_p8, s_ct, a_i8, scale_blk_f32, w_pay,
                                  T, sh_Is, H, num_blks, row_w, hb, he,
                                  lane, l_idx, k_half, a0, a1, a2, a3, a4, a5, a6, a7);
            if (k_half == 0u) {
                if (g == 0u) {
                    s_sh2[pass][0][loc] = 0.0f + a0;
                    if (T > 1u) s_sh2[pass][1][loc] = 0.0f + a1;
                    if (T > 2u) s_sh2[pass][2][loc] = 0.0f + a2;
                    if (T > 3u) s_sh2[pass][3][loc] = 0.0f + a3;
                    if (T > 4u) s_sh2[pass][4][loc] = 0.0f + a4;
                    if (T > 5u) s_sh2[pass][5][loc] = 0.0f + a5;
                    if (T > 6u) s_sh2[pass][6][loc] = 0.0f + a6;
                    if (T > 7u) s_sh2[pass][7][loc] = 0.0f + a7;
                } else {
                    s_sh2[pass][0][loc] += a0;
                    if (T > 1u) s_sh2[pass][1][loc] += a1;
                    if (T > 2u) s_sh2[pass][2][loc] += a2;
                    if (T > 3u) s_sh2[pass][3][loc] += a3;
                    if (T > 4u) s_sh2[pass][4][loc] += a4;
                    if (T > 5u) s_sh2[pass][5][loc] += a5;
                    if (T > 6u) s_sh2[pass][6][loc] += a6;
                    if (T > 7u) s_sh2[pass][7][loc] += a7;
                }
            }
        }
        lds_barrier();
        if (wave < T) {
            const uint32_t t      = wave;
            const uint32_t col4   = lane * 4u;
            const float    ws     = wsuma_f32[t];
            const float    centre = (is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(s_ct);
            const float    unit   = (is_p8 != 0u) ? 1.0f : ((pass == 0u) ? gate_unit : up_unit);
            const float*   srow_p = (pass == 0u) ? gate_srow_f32 : up_srow_f32;
            const uint32_t rot    = (pass == 0u) ? ((meta >> 5) & 255u) : ((meta >> 18) & 255u);
            const uint32_t* os_p  = (pass == 0u) ? gate_osigns : up_osigns;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t c = col4 + i;
                s_sh2[pass][t][c] = (srow_p[row0 + c] * unit) * (s_sh2[pass][t][c] - centre * ws);
            }
            wave_lds_fence();
            wave32_hadamard_lds_128_strict(s_sh2[pass][t], lane, rot);
            if (rot > 1u && os_p != nullptr) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) s_sh2[pass][t][col4 + i] *= fitq_sign_at(os_p, row0 + col4 + i);
            }
        }
        lds_barrier();
    }

    if (wave < T) {
        const uint32_t t    = wave;
        const uint32_t col4 = lane * 4u;
        const float4   g4   = *reinterpret_cast<const float4*>(s_sh2[0][t] + col4);
        const float4   u4   = *reinterpret_cast<const float4*>(s_sh2[1][t] + col4);
        const uint32_t b0   = f2bf_rne((g4.x / (1.0f + expf(-g4.x))) * u4.x);
        const uint32_t b1   = f2bf_rne((g4.y / (1.0f + expf(-g4.y))) * u4.y);
        const uint32_t b2   = f2bf_rne((g4.z / (1.0f + expf(-g4.z))) * u4.z);
        const uint32_t b3   = f2bf_rne((g4.w / (1.0f + expf(-g4.w))) * u4.w);
        uint16_t* dst = mid_bf16 + static_cast<uint64_t>(t) * sh_Is + row0 + col4;
        *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
    }
}

// ============================================================================
// 6. Stage 1B: 64-CU High-Occupancy 2-Launch Fast Split-K `w13` (+ Co-Dispatched Shared)
//    for `T <= w13_sk_max_t` (default `T = 1..2`): 0-BIT-DIFF with Stage 1A!
// ============================================================================

template <bool kHasShared, bool kHotOnly>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_dec_sk_p1(const int8_t* __restrict__ a_i8,
                               const float* __restrict__ scale_blk_f32,
                               const int32_t* __restrict__ expert_ids,
                               const uint32_t* __restrict__ w13_slab,
                               const Fitq2ExpertDesc* __restrict__ descs,
                               float* __restrict__ rt_partial_f32,
                               float* __restrict__ sh_partial_f32,
                               uint32_t T,
                               uint32_t topk,
                               uint32_t H,
                               Fq2P31SharedGuDev sh_dev) {
    constexpr uint32_t kI  = 256u;
    constexpr uint32_t kN2 = 512u;
    const uint32_t P           = T * topk;
    const uint32_t routed_blks = P * 8u; // 2 halves x 4 splits per pair
    const uint32_t bx          = blockIdx.x;
    const uint32_t tid         = threadIdx.x;
    const uint32_t wave        = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t l_idx       = lane & 15u;
    const uint32_t k_half      = lane >> 4;
    const uint32_t num_blks    = H >> 7;
    const uint32_t chunk       = (num_blks + 3u) >> 2;

    __shared__ alignas(16) int8_t s_a[1024]; // up to 8 blocks = 1024 B (H <= 4096)
    __shared__ float              s_sc[32];

    if constexpr (kHasShared) {
        if (bx >= routed_blks) {
            const uint32_t sh_blk  = bx - routed_blks;
            const uint32_t nb_is   = sh_dev.Is >> 7;
            const uint32_t sh_half = nb_is * 4u;
            const uint32_t sh_blks = sh_half * 2u;
            if (sh_blk == sh_blks) {
                for (uint32_t t = wave; t < T; t += 8u) {
                    const uint16_t* xr = sh_dev.x_bf16 + static_cast<uint64_t>(t) * H;
                    float acc = 0.0f;
                    for (uint32_t c = lane * 8u; c < H; c += 256u) {
                        const uint4 wv = *reinterpret_cast<const uint4*>(sh_dev.gate_inp + c);
                        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
                        acc += bf_dot8(wv, xv);
                    }
                    acc = wave32_sum(acc);
                    if (lane == 0u) sh_dev.sg_f32[t] = 1.0f / (1.0f + expf(-acc));
                }
                return;
            }
            if (sh_blk >= sh_blks) return;

            // Split shared `gate` (`sh_blk < sh_half`) and `up` (`sh_blk >= sh_half`) into separate WGs so shared
            // Plain8/fq6 WGs match routed WG byte footprint instead of forming a 2.1x tail straggler!
            const bool     is_up   = (sh_blk >= sh_half);
            const uint32_t sub_blk = is_up ? (sh_blk - sh_half) : sh_blk;
            const uint32_t split   = sub_blk & 3u;
            const uint32_t nb      = sub_blk >> 2;
            const uint32_t b_beg   = split * chunk;
            const uint32_t b_end   = u32_min(num_blks, b_beg + chunk);
            const uint32_t k_beg   = b_beg * 128u;
            const uint32_t row_w   = nb * 128u + wave * 16u;
            const uint32_t row_g   = row_w + l_idx;
            const uint32_t n16     = (b_end > b_beg) ? ((b_end - b_beg) * 8u) : 0u;
            const uint64_t sh_n2   = static_cast<uint64_t>(sh_dev.Is) * 2u;
            const uint32_t is_p8   = is_up ? sh_dev.up_is_p8 : sh_dev.gate_is_p8;
            const uint32_t s_ct    = is_up ? sh_dev.up_ct : sh_dev.gate_ct;
            const void*    w_pay   = is_up ? sh_dev.up_payload : sh_dev.gate_payload;
            const uint32_t dst_off = is_up ? (sh_dev.Is + row_g) : row_g;

            for (uint32_t t = 0u; t < T; ++t) {
                if (tid < n16) {
                    reinterpret_cast<uint4*>(s_a)[tid] =
                        *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(t) * H + k_beg + (tid << 4));
                }
                if (tid < num_blks) {
                    s_sc[tid] = scale_blk_f32[static_cast<uint64_t>(t) * num_blks + tid];
                }
                lds_barrier();

                const float fv = shared_dot_1row_dispatch<true>(is_p8, s_ct, s_a, s_sc, w_pay,
                                                                sh_dev.Is, H, row_w, b_beg, b_end, k_beg, lane, k_half);
                if (k_half == 0u) {
                    const uint64_t base = (static_cast<uint64_t>(split) * T + t) * sh_n2;
                    sh_partial_f32[base + dst_off] = fv;
                }
                if (t + 1u < T) lds_barrier();
            }
            return;
        }
    } else {
        (void)sh_partial_f32;
        (void)sh_dev;
        if (bx >= routed_blks) return;
    }

    const uint32_t split = bx & 3u;
    const uint32_t rem   = bx >> 2;
    const uint32_t nb    = rem & 1u;
    const uint32_t pair  = rem >> 1;

    const int32_t my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t r     = (topk == 8u) ? (pair >> 3) : (pair / topk);
    const uint32_t b_beg = split * chunk;
    const uint32_t b_end = u32_min(num_blks, b_beg + chunk);
    const uint32_t k_beg = b_beg * 128u;
    const uint32_t n16   = (b_end > b_beg) ? ((b_end - b_beg) * 8u) : 0u;

    if (tid < n16) {
        reinterpret_cast<uint4*>(s_a)[tid] =
            *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(r) * H + k_beg + (tid << 4));
    }
    if (tid < num_blks) {
        s_sc[tid] = scale_blk_f32[static_cast<uint64_t>(r) * num_blks + tid];
    }
    lds_barrier();

    const uint32_t row_w = nb * 128u + wave * 16u;
    const uint32_t row_g = row_w + l_idx;
    const uint32_t ti_g  = row_w >> 4;
    const uint32_t ti_u  = (kI + row_w) >> 4;
    float          fp_g  = 0.0f;
    float          fp_u  = 0.0f;
    w13_simt_dot_range_dispatch<kHotOnly>(ct, s_a, s_sc, w13_slab + desc.payload_offset_u32,
                                          ti_g, ti_u, kN2 >> 4, b_beg, b_end, k_beg, lane, k_half, fp_g, fp_u);

    if (k_half == 0u) {
        const uint64_t slot_base = (static_cast<uint64_t>(split) * P + pair) * kN2;
        rt_partial_f32[slot_base + row_g]      = fp_g;
        rt_partial_f32[slot_base + kI + row_g] = fp_u;
    }
}

template <bool kHasShared>
__global__ __launch_bounds__(256, 4)
void k_fitq2_moe_w13_dec_sk_p2_q128(const float* __restrict__ rt_partial_f32,
                                    const float* __restrict__ sh_partial_f32,
                                    const float* __restrict__ wsuma_f32,
                                    const int32_t* __restrict__ expert_ids,
                                    const float* __restrict__ expert_wts,
                                    const Fitq2ExpertDesc* __restrict__ descs,
                                    const float* __restrict__ w13_srow_f32,
                                    const uint32_t* __restrict__ w13_osigns_u32,
                                    const uint32_t* __restrict__ w2_sign_in_u32,
                                    uint16_t* __restrict__ mid_bf16_tmp,
                                    int8_t* __restrict__ mid_a8_out,
                                    float* __restrict__ mid_scale_blk_out,
                                    float* __restrict__ mid_wsuma_out,
                                    uint32_t T,
                                    uint32_t topk,
                                    uint32_t rot_out,
                                    float gate_cap,
                                    float up_cap,
                                    uint32_t act,
                                    Fq2P31SharedGuDev sh_dev) {
    constexpr uint32_t kI  = 256u;
    constexpr uint32_t kN2 = 512u;
    const uint32_t P       = T * topk;
    const uint32_t bx      = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;

    __shared__ float s_g[4][128];
    __shared__ float s_u[4][128];
    __shared__ float s_wsuma[2];

    if constexpr (kHasShared) {
        if (bx >= P) {
            const uint32_t t = bx - P;
            if (t >= T) return;
            const uint32_t nb_is = sh_dev.Is >> 7;
            const uint64_t sh_n2 = static_cast<uint64_t>(sh_dev.Is) * 2u;
            const uint64_t s_str = static_cast<uint64_t>(T) * sh_n2;
            const uint64_t t_off = static_cast<uint64_t>(t) * sh_n2;
            const float    ws    = wsuma_f32[t];
            const float    gc    = (sh_dev.gate_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(sh_dev.gate_ct);
            const float    uc    = (sh_dev.up_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(sh_dev.up_ct);
            const float    gu    = (sh_dev.gate_is_p8 != 0u) ? 1.0f : sh_dev.gate_unit;
            const float    uu    = (sh_dev.up_is_p8 != 0u) ? 1.0f : sh_dev.up_unit;

            for (uint32_t col = tid; col < sh_dev.Is; col += 256u) {
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (uint32_t sp = 0u; sp < 4u; ++sp) {
                    const uint64_t b = static_cast<uint64_t>(sp) * s_str + t_off;
                    sg += sh_partial_f32[b + col];
                    su += sh_partial_f32[b + sh_dev.Is + col];
                }
                const uint32_t nb  = col >> 7;
                const uint32_t loc = col & 127u;
                s_g[nb][loc] = (sh_dev.gate_srow_f32[col] * gu) * (sg - gc * ws);
                s_u[nb][loc] = (sh_dev.up_srow_f32[col] * uu) * (su - uc * ws);
            }
            lds_barrier();

            const uint32_t h_nb = wave >> 1;
            if (h_nb < nb_is) {
                if ((wave & 1u) == 0u) wave32_hadamard_lds_128_strict(s_g[h_nb], lane, sh_dev.gate_rot_out);
                else                   wave32_hadamard_lds_128_strict(s_u[h_nb], lane, sh_dev.up_rot_out);
            }
            lds_barrier();

            if (wave < nb_is) {
                const uint32_t nb   = wave;
                const uint32_t row0 = nb * 128u;
                const uint32_t col4 = lane * 4u;
                const float4   g4   = *reinterpret_cast<const float4*>(s_g[nb] + col4);
                const float4   u4   = *reinterpret_cast<const float4*>(s_u[nb] + col4);
                float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                if (sh_dev.gate_rot_out > 1u && sh_dev.gate_osigns != nullptr) {
                    g0 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 0u);
                    g1 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 1u);
                    g2 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 2u);
                    g3 *= fitq_sign_at(sh_dev.gate_osigns, row0 + col4 + 3u);
                }
                if (sh_dev.up_rot_out > 1u && sh_dev.up_osigns != nullptr) {
                    u0 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 0u);
                    u1 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 1u);
                    u2 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 2u);
                    u3 *= fitq_sign_at(sh_dev.up_osigns, row0 + col4 + 3u);
                }
                const uint32_t b0 = f2bf_rne((g0 / (1.0f + expf(-g0))) * u0);
                const uint32_t b1 = f2bf_rne((g1 / (1.0f + expf(-g1))) * u1);
                const uint32_t b2 = f2bf_rne((g2 / (1.0f + expf(-g2))) * u2);
                const uint32_t b3 = f2bf_rne((g3 / (1.0f + expf(-g3))) * u3);
                uint16_t* dst = sh_dev.mid_bf16 + static_cast<uint64_t>(t) * sh_dev.Is + row0 + col4;
                *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
            }
            return;
        }
    } else {
        (void)sh_partial_f32;
        (void)sh_dev;
        if (bx >= P) return;
    }

    const uint32_t        pair   = bx;
    const int32_t         my_e   = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e      = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc   = descs[e];
    const uint32_t        r      = (topk == 8u) ? (pair >> 3) : (pair / topk);
    const float           wt     = expert_wts[pair];
    const float           centre = fq2_centre_for_ct(desc.code_type);
    const float           ws     = wsuma_f32[r];
    const float*          sr_e   = w13_srow_f32 + static_cast<uint64_t>(e) * kN2;
    const uint64_t        s_str  = static_cast<uint64_t>(P) * kN2;
    const uint64_t        p_off  = static_cast<uint64_t>(pair) * kN2;

    {
        const uint32_t col = tid; // 0..255 == I
        float sum_g = 0.0f;
        float sum_u = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t base = static_cast<uint64_t>(s) * s_str + p_off;
            sum_g += rt_partial_f32[base + col];
            sum_u += rt_partial_f32[base + kI + col];
        }
        const uint32_t nb  = col >> 7;
        const uint32_t loc = col & 127u;
        s_g[nb][loc] = (sr_e[col] * desc.unit) * (sum_g - centre * ws);
        s_u[nb][loc] = (sr_e[kI + col] * desc.unit) * (sum_u - centre * ws);
    }
    lds_barrier();

    if (wave < 4u) {
        const uint32_t h_nb = wave >> 1;
        if ((wave & 1u) == 0u) wave32_hadamard_lds_128_strict(s_g[h_nb], lane, rot_out);
        else                   wave32_hadamard_lds_128_strict(s_u[h_nb], lane, rot_out);
    }
    lds_barrier();

    if (wave < 2u) {
        const uint32_t  nb   = wave;
        const uint32_t  row0 = nb * 128u;
        const uint32_t  col4 = lane * 4u;
        const uint32_t* os_e = (rot_out > 1u && w13_osigns_u32 != nullptr)
                             ? (w13_osigns_u32 + static_cast<uint64_t>(e) * (kN2 >> 5))
                             : nullptr;
        const uint32_t* sin_e = w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
        const float4    g4    = *reinterpret_cast<const float4*>(s_g[nb] + col4);
        const float4    u4    = *reinterpret_cast<const float4*>(s_u[nb] + col4);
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
            uint16_t* md = mid_bf16_tmp + static_cast<uint64_t>(pair) * kI + row0 + col4;
            *reinterpret_cast<uint2*>(md) = make_uint2(
                static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
        }
        fq2_p31_rot128_quant_b128_wave(b0, b1, b2, b3, sin_e, nb, lane,
                                       mid_a8_out + static_cast<uint64_t>(pair) * kI + row0,
                                       mid_scale_blk_out + static_cast<uint64_t>(pair) * 2u + nb,
                                       &s_wsuma[nb]);
    }
    lds_barrier();

    if (tid == 0u) {
        mid_wsuma_out[pair] = s_wsuma[0] + s_wsuma[1];
    }
}

// ============================================================================
// 7. Stage 2A: 1-Launch ZERO-Atomic Fused `w2 + Canonical Combine + Shared Down`
//    Grid `(H / 128, T)`, 512T (`NW=8 x KW=2`), ZERO `y_pair`, ZERO atomics!
// ============================================================================

struct W2CombLds {
    alignas(16) int8_t a[8][256];     // 2,048 B: staged `mid_a8[t, k]`
    alignas(16) int8_t sh_a[512];     // 512 B: in-WG quantized `shared->mid_bf16[t]`
    float              y0[8][128];    // 4,096 B: block 0 partial -> post-WHT BF16-rounded value
    float              y1[8][128];    // 4,096 B: block 1 partial
    float              sh_y0[128];    // 512 B
    float              sh_y1[128];    // 512 B
    float              acc[128];      // 512 B
    float              sc[8][2];      // 64 B
    float              ws[8];         // 32 B
    uint32_t           eids[8];       // 32 B
    float              sh_sc[4];      // 16 B
    float              sh_ws_part[4]; // 16 B
};
static_assert(sizeof(W2CombLds) <= 13u * 1024u, "W2CombLds must stay <= 13 KiB");

template <bool kHasShared, bool kHotOnly, bool kCachedSh>
__global__ __launch_bounds__(512, 1)
void k_fitq2_moe_w2_comb_shared_dec(const int8_t* __restrict__ mid_a8,
                                    const float* __restrict__ mid_scale_blk_f32,
                                    const float* __restrict__ mid_wsuma_f32,
                                    const int32_t* __restrict__ expert_ids,
                                    const uint32_t* __restrict__ w2_slab,
                                    const Fitq2ExpertDesc* __restrict__ descs,
                                    const float* __restrict__ w2_srow_f32,
                                    const uint32_t* __restrict__ w2_osigns_u32,
                                    void* __restrict__ y_out,
                                    uint32_t out_is_f32,
                                    uint32_t T,
                                    uint32_t topk,
                                    uint32_t H,
                                    uint32_t rot_out,
                                    Fq2P31SharedDownDev sh_dev) {
    constexpr uint32_t kI = 256u;
    const uint32_t nb   = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (t >= T || row0 >= H) return; // block-uniform early exit

    __shared__ W2CombLds sl;

    const uint32_t tid       = threadIdx.x;
    const uint32_t wave      = tid >> 5; // 0..15
    const uint32_t lane      = tid & 31u;
    const uint32_t l_idx     = lane & 15u;
    const uint32_t k_half    = lane >> 4;
    const uint32_t nw        = wave & 7u;
    const uint32_t kw        = wave >> 3; // 0 => block 0, 1 => block 1
    const uint32_t ti        = nb * 8u + nw;
    const uint32_t nt_n      = H >> 4;
    const uint32_t os_stride = (H + 31u) >> 5;

    if (tid < 128u) sl.acc[tid] = 0.0f;

    // Phase 1: Routed experts `w2` + WHT-128 + canonical `k=0..topk-1` sum (`sh_dev` completely dead here -> SSP=0!).
    for (uint32_t k0 = 0u; k0 < topk; k0 += 8u) {
        const uint32_t rem = u32_min(8u, topk - k0);
        if (tid < rem) {
            const uint32_t pair = t * topk + k0 + tid;
            sl.eids[tid]  = static_cast<uint32_t>(expert_ids[pair]);
            sl.ws[tid]    = mid_wsuma_f32[pair];
            sl.sc[tid][0] = mid_scale_blk_f32[static_cast<uint64_t>(pair) * 2u + 0u];
            sl.sc[tid][1] = mid_scale_blk_f32[static_cast<uint64_t>(pair) * 2u + 1u];
        }
        // Stage `rem` rows of `mid_a8` (`rem * 16 <= 128` uint4 loads).
        const uint32_t nv = rem * 16u;
        if (tid < nv) {
            const uint32_t j    = tid >> 4;
            const uint32_t c16  = (tid & 15u) << 4;
            const uint32_t pair = t * topk + k0 + j;
            *reinterpret_cast<uint4*>(&sl.a[j][c16]) =
                *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(pair) * kI + c16);
        }
        lds_barrier();

        // Stream all `rem` experts back-to-back with ZERO barriers inside the slot loop!
        const uint32_t loc = nw * 16u + l_idx;
        for (uint32_t j = 0u; j < rem; ++j) {
            const int32_t my_e = static_cast<int32_t>(sl.eids[j]);
            float part = 0.0f;
            if (my_e >= 0) {
                const uint32_t        e    = static_cast<uint32_t>(my_e);
                const Fitq2ExpertDesc desc = descs[e];
                const uint32_t        ct   = desc.code_type;
                if (ct < kFitq2NumCodeTypes) {
                    part = w2_dot_range_dispatch<kHotOnly, !kCachedSh>(ct, sl.a[j], sl.sc[j],
                                                                       w2_slab + desc.payload_offset_u32,
                                                                       ti, nt_n, kw, kw + 1u, 0u, lane, k_half);
                }
            }
            if (k_half == 0u) {
                if (kw == 0u) sl.y0[j][loc] = part;
                else          sl.y1[j][loc] = part;
            }
        }
        lds_barrier();

        // Parallel `R_out^{-1}` WHT-128 across waves `0..rem-1`.
        if (wave < rem) {
            const uint32_t j    = wave;
            const int32_t  my_e = static_cast<int32_t>(sl.eids[j]);
            const uint32_t col4 = lane * 4u;
            if (my_e < 0) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) sl.y0[j][col4 + i] = 0.0f;
            } else {
                const uint32_t        e      = static_cast<uint32_t>(my_e);
                const Fitq2ExpertDesc desc   = descs[e];
                const float           centre = fq2_centre_for_ct(desc.code_type);
                const float           ws     = sl.ws[j];
                const float*          sr_e   = w2_srow_f32 + static_cast<uint64_t>(e) * H;
                const uint32_t*       os_e   = (rot_out > 1u && w2_osigns_u32 != nullptr)
                                             ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                                             : nullptr;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c = col4 + i;
                    if (desc.code_type < kFitq2NumCodeTypes) {
                        const float sum = sl.y0[j][c] + sl.y1[j][c];
                        sl.y0[j][c] = (sr_e[row0 + c] * desc.unit) * (sum - centre * ws);
                    } else {
                        sl.y0[j][c] = 0.0f;
                    }
                }
                wave_lds_fence();
                wave32_hadamard_lds_128_strict(sl.y0[j], lane, rot_out);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c = col4 + i;
                    float v = sl.y0[j][c];
                    if (os_e != nullptr) v *= fitq_sign_at(os_e, row0 + c);
                    sl.y0[j][c] = bf2f(f2bf_rne(v));
                }
            }
        }
        lds_barrier();

        if (tid < 128u) {
            float acc = sl.acc[tid];
            for (uint32_t j = 0u; j < rem; ++j) acc += sl.y0[j][tid];
            sl.acc[tid] = acc;
        }
        if (k0 + 8u < topk) lds_barrier();
    }

    // Phase 2 (after routed pointers are all dead -> SSP=0!): quantize `shared->mid_bf16[t]`,
    // compute `shared_down` (L2-cached when `T >= 2`), WHT-128, and add `sg[t] * shared_down` LAST!
    if constexpr (kHasShared) {
        const uint32_t nb_is = sh_dev.Is >> 7;
        if (wave < nb_is) {
            const uint16_t* mp = sh_dev.mid_bf16 + static_cast<uint64_t>(t) * sh_dev.Is + wave * 128u + lane * 4u;
            const uint2     v  = *reinterpret_cast<const uint2*>(mp);
            const uint16_t  b0 = static_cast<uint16_t>(v.x & 0xFFFFu);
            const uint16_t  b1 = static_cast<uint16_t>(v.x >> 16);
            const uint16_t  b2 = static_cast<uint16_t>(v.y & 0xFFFFu);
            const uint16_t  b3 = static_cast<uint16_t>(v.y >> 16);
            fq2_p31_rot128_quant_b128_wave(b0, b1, b2, b3, sh_dev.down_sign_in, wave, lane,
                                           sl.sh_a + wave * 128u, &sl.sh_sc[wave], &sl.sh_ws_part[wave]);
        }
        lds_barrier();

        const bool     is256  = (sh_dev.Is == 256u);
        const uint32_t sh_beg = is256 ? kw : 0u;
        const uint32_t sh_end = is256 ? (kw + 1u) : nb_is;
        const uint32_t loc    = nw * 16u + l_idx;
        if (is256 || kw == 0u) {
            const uint32_t row_w = row0 + nw * 16u;
            const float    p_sh  = shared_dot_1row_dispatch<!kCachedSh>(
                sh_dev.down_is_p8, sh_dev.down_ct, sl.sh_a, sl.sh_sc, sh_dev.down_payload,
                H, sh_dev.Is, row_w, sh_beg, sh_end, 0u, lane, k_half);
            if (k_half == 0u) {
                if (is256) {
                    if (kw == 0u) sl.sh_y0[loc] = p_sh;
                    else          sl.sh_y1[loc] = p_sh;
                } else {
                    sl.sh_y0[loc] = p_sh;
                    sl.sh_y1[loc] = 0.0f;
                }
            }
        }
        lds_barrier();

        if (wave == 0u) {
            float sh_ws = 0.0f;
            for (uint32_t b = 0u; b < nb_is; ++b) sh_ws += sl.sh_ws_part[b];
            const float    centre = (sh_dev.down_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(sh_dev.down_ct);
            const float    unit   = (sh_dev.down_is_p8 != 0u) ? 1.0f : sh_dev.down_unit;
            const uint32_t col4   = lane * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t c   = col4 + i;
                const float    sum = sl.sh_y0[c] + sl.sh_y1[c];
                sl.sh_y0[c] = (sh_dev.down_srow_f32[row0 + c] * unit) * (sum - centre * sh_ws);
            }
            wave_lds_fence();
            wave32_hadamard_lds_128_strict(sl.sh_y0, lane, sh_dev.down_rot_out);
            if (sh_dev.down_rot_out > 1u && sh_dev.down_osigns != nullptr) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c = col4 + i;
                    sl.sh_y0[c] *= fitq_sign_at(sh_dev.down_osigns, row0 + c);
                }
            }
        }
        lds_barrier();
    } else {
        (void)sh_dev;
    }

    // Final canonical combine (+ `sg * shared_down` LAST) & store.
    if (tid < 128u) {
        float v = sl.acc[tid];
        if constexpr (kHasShared) {
            v = v + sh_dev.sg_f32[t] * sl.sh_y0[tid];
        }
        const uint64_t o = static_cast<uint64_t>(t) * H + row0 + tid;
        if (out_is_f32 != 0u) static_cast<float*>(y_out)[o]    = v;
        else                  static_cast<uint16_t*>(y_out)[o] = f2bf_rne(v);
    }
}

// ============================================================================
// 8. Stage 2B: 144-WG 64-CU High-Occupancy Fast `w2_p1_bf16` (+ Co-Dispatched Shared Down)
//    + Tiny L2-Resident `p2_sum` for `T < w2_comb_min_t` (0-BIT-DIFF with Stage 2A!)
// ============================================================================

template <bool kHasShared, bool kHotOnly>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_dec_p1_bf16_fast(const int8_t* __restrict__ mid_a8,
                                     const float* __restrict__ mid_scale_blk_f32,
                                     const float* __restrict__ mid_wsuma_f32,
                                     const int32_t* __restrict__ expert_ids,
                                     const uint32_t* __restrict__ w2_slab,
                                     const Fitq2ExpertDesc* __restrict__ descs,
                                     const float* __restrict__ w2_srow_f32,
                                     const uint32_t* __restrict__ w2_osigns_u32,
                                     uint16_t* __restrict__ y_pair_bf16,
                                     float* __restrict__ sh_down_f32,
                                     uint32_t T,
                                     uint32_t topk,
                                     uint32_t H,
                                     uint32_t rot_out,
                                     Fq2P31SharedDownDev sh_dev) {
    constexpr uint32_t kI = 256u;
    const uint32_t nb_h        = H >> 7;
    const uint32_t P           = T * topk;
    const uint32_t routed_blks = nb_h * P;
    const uint32_t bx          = blockIdx.x;
    const uint32_t tid         = threadIdx.x;
    const uint32_t wave        = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t l_idx       = lane & 15u;
    const uint32_t k_half      = lane >> 4;
    const uint32_t nt_n        = H >> 4;

    __shared__ alignas(16) int8_t s_a[512];
    __shared__ float              s_y[128];
    __shared__ float              s_sc[4];
    __shared__ float              s_ws_part[4];

    if constexpr (kHasShared) {
        if (bx >= routed_blks) {
            const uint32_t nb = bx - routed_blks;
            if (nb >= nb_h) return;
            const uint32_t row0  = nb * 128u;
            const uint32_t row_w = row0 + wave * 16u;
            const uint32_t loc   = wave * 16u + l_idx;
            const uint32_t nb_is = sh_dev.Is >> 7;
            const float    centre = (sh_dev.down_is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(sh_dev.down_ct);
            const float    unit   = (sh_dev.down_is_p8 != 0u) ? 1.0f : sh_dev.down_unit;
            const float    sr_u   = sh_dev.down_srow_f32[row0 + loc] * unit;

            for (uint32_t t = 0u; t < T; ++t) {
                if (wave < nb_is) {
                    const uint16_t* mp = sh_dev.mid_bf16 + static_cast<uint64_t>(t) * sh_dev.Is + wave * 128u + lane * 4u;
                    const uint2     v  = *reinterpret_cast<const uint2*>(mp);
                    fq2_p31_rot128_quant_b128_wave(static_cast<uint16_t>(v.x & 0xFFFFu),
                                                   static_cast<uint16_t>(v.x >> 16),
                                                   static_cast<uint16_t>(v.y & 0xFFFFu),
                                                   static_cast<uint16_t>(v.y >> 16),
                                                   sh_dev.down_sign_in, wave, lane,
                                                   s_a + wave * 128u, &s_sc[wave], &s_ws_part[wave]);
                }
                lds_barrier();

                const float acc = shared_dot_1row_dispatch<true>(
                    sh_dev.down_is_p8, sh_dev.down_ct, s_a, s_sc, sh_dev.down_payload,
                    H, sh_dev.Is, row_w, 0u, nb_is, 0u, lane, k_half);
                if (k_half == 0u) {
                    float sh_ws = 0.0f;
                    for (uint32_t b = 0u; b < nb_is; ++b) sh_ws += s_ws_part[b];
                    s_y[loc] = sr_u * (acc - centre * sh_ws);
                }
                lds_barrier();

                if (wave == 0u) {
                    wave32_hadamard_lds_128_strict(s_y, lane, sh_dev.down_rot_out);
                    const uint32_t col4 = lane * 4u;
                    const float4   v4   = *reinterpret_cast<const float4*>(s_y + col4);
                    float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
                    if (sh_dev.down_rot_out > 1u && sh_dev.down_osigns != nullptr) {
                        v0 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 0u);
                        v1 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 1u);
                        v2 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 2u);
                        v3 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 3u);
                    }
                    float* dst = sh_down_f32 + static_cast<uint64_t>(t) * H + row0 + col4;
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                }
                if (t + 1u < T) lds_barrier();
            }
            return;
        }
    } else {
        (void)sh_down_f32;
        (void)sh_dev;
        if (bx >= routed_blks) return;
    }

    const uint32_t pair = bx / nb_h;
    const uint32_t nb   = bx - pair * nb_h;
    const uint32_t row0 = nb * 128u;

    const int32_t my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    if (tid < 16u) {
        reinterpret_cast<uint4*>(s_a)[tid] =
            *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(pair) * kI + (tid << 4));
    }
    if (tid < 2u) {
        s_sc[tid] = mid_scale_blk_f32[static_cast<uint64_t>(pair) * 2u + tid];
    }
    lds_barrier();

    const uint32_t ti  = nb * 8u + wave;
    const uint32_t loc = wave * 16u + l_idx;
    const float    acc = w2_dot_range_dispatch<kHotOnly>(ct, s_a, s_sc, w2_slab + desc.payload_offset_u32,
                                                         ti, nt_n, 0u, 2u, 0u, lane, k_half);
    if (k_half == 0u) {
        const float centre = fq2_centre_for_ct(ct);
        const float ws     = mid_wsuma_f32[pair];
        const float sr_u   = w2_srow_f32[static_cast<uint64_t>(e) * H + row0 + loc] * desc.unit;
        s_y[loc] = sr_u * (acc - centre * ws);
    }
    lds_barrier();

    if (wave == 0u) {
        wave32_hadamard_lds_128_strict(s_y, lane, rot_out);
        const uint32_t  os_stride = (H + 31u) >> 5;
        const uint32_t* os_e      = (rot_out > 1u && w2_osigns_u32 != nullptr)
                                  ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                                  : nullptr;
        const uint32_t  col4 = lane * 4u;
        const float4    v4   = *reinterpret_cast<const float4*>(s_y + col4);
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
        uint16_t* dst = y_pair_bf16 + static_cast<uint64_t>(pair) * H + row0 + col4;
        *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
    }
}

template <bool kHasShared>
__global__ __launch_bounds__(256, 4)
void k_fitq2_moe_w2_dec_p2_sum_fast(const uint16_t* __restrict__ y_pair_bf16,
                                    const float* __restrict__ sh_down_f32,
                                    const float* __restrict__ sg_f32,
                                    void* __restrict__ y_out,
                                    uint32_t out_is_f32,
                                    uint32_t T,
                                    uint32_t topk,
                                    uint32_t H) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || c >= H) return;

    float rt = 0.0f;
    const uint64_t p0 = static_cast<uint64_t>(t) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        rt += bf2f(y_pair_bf16[(p0 + k) * H + c]);
    }
    const uint64_t o = static_cast<uint64_t>(t) * H + c;
    if constexpr (kHasShared) {
        rt = rt + sg_f32[t] * sh_down_f32[o];
    } else {
        (void)sh_down_f32;
        (void)sg_f32;
    }
    if (out_is_f32 != 0u) static_cast<float*>(y_out)[o]    = rt;
    else                  static_cast<uint16_t*>(y_out)[o] = f2bf_rne(rt);
}

// ============================================================================
// 9. Host Eligibility Helpers
// ============================================================================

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
    if ((reinterpret_cast<uintptr_t>(sh->x_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(sh->gate_inp_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(sh->mid_bf16) & 7u) != 0u) {
        return false;
    }
    return true;
}

inline bool shared_down_ok(const Fitq2SharedMlpArgs* sh) noexcept {
    if (sh == nullptr) return true;
    if (sh->Is != 256u && sh->Is != 512u) return false;
    if (!valid_fitq2_weight(sh->down_kind, sh->down_code)) return false;
    if (sh->down_rot_in != 128u || sh->down_sign_in == nullptr) return false;
    if (!is_pow2_1_to_128(sh->down_rot_out)) return false;
    if (sh->down_rot_out > 1u && sh->down_osigns == nullptr) return false;
    if (sh->mid_bf16 == nullptr || sh->sg_f32 == nullptr ||
        sh->down_payload == nullptr || sh->down_srow_f32 == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(sh->mid_bf16) & 7u) != 0u) return false;
    return true;
}

} // namespace

// ============================================================================
// 10. Public Host Gates, Counters, Eligibility & Launchers
// ============================================================================

bool fitq2_p31_moe_dec_enabled() noexcept {
    const int ov = g_dec_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_DEC_P31");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return env_on;
}

uint32_t fitq2_p31_moe_w13_sk_max_t() noexcept {
    const int ov = g_w13_sk_max_t_override.load(std::memory_order_relaxed);
    if (ov >= 0) return static_cast<uint32_t>(std::clamp(ov, 0, 8));
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_W13_SK_MAX_T");
        if (v == nullptr || v[0] == '\0') return 2u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(v, &end, 10);
        if (end == v) return 2u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 0ul, 8ul));
    }();
    return env_val;
}

uint32_t fitq2_p31_moe_w2_comb_min_t() noexcept {
    const int ov = g_w2_comb_min_t_override.load(std::memory_order_relaxed);
    if (ov >= 0) return static_cast<uint32_t>(std::clamp(ov, 1, 9));
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_W2_COMB_MIN_T");
        if (v == nullptr || v[0] == '\0') return 2u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(v, &end, 10);
        if (end == v) return 2u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 9ul));
    }();
    return env_val;
}

void fitq2_p31_moe_set_dec_override_for_test(int mode) {
    g_dec_override.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

void fitq2_p31_moe_set_w13_sk_max_t_override_for_test(int max_t) {
    g_w13_sk_max_t_override.store((max_t < 0) ? -1 : std::clamp(max_t, 0, 8), std::memory_order_relaxed);
}

void fitq2_p31_moe_set_w2_comb_min_t_override_for_test(int min_t) {
    g_w2_comb_min_t_override.store((min_t < 0) ? -1 : std::clamp(min_t, 1, 9), std::memory_order_relaxed);
}

Fitq2P31MoeCounters fitq2_p31_moe_counters() noexcept {
    return {
        g_cnt_w13_unified.load(std::memory_order_relaxed),
        g_cnt_w13_unified_shared.load(std::memory_order_relaxed),
        g_cnt_w13_sk_fast.load(std::memory_order_relaxed),
        g_cnt_w13_sk_fast_shared.load(std::memory_order_relaxed),
        g_cnt_w2_comb.load(std::memory_order_relaxed),
        g_cnt_w2_comb_shared.load(std::memory_order_relaxed),
        g_cnt_w2_p1p2_fast.load(std::memory_order_relaxed),
        g_cnt_w2_p1p2_shared.load(std::memory_order_relaxed),
    };
}

void fitq2_p31_moe_reset_counters_for_test() noexcept {
    g_cnt_w13_unified.store(0u, std::memory_order_relaxed);
    g_cnt_w13_unified_shared.store(0u, std::memory_order_relaxed);
    g_cnt_w13_sk_fast.store(0u, std::memory_order_relaxed);
    g_cnt_w13_sk_fast_shared.store(0u, std::memory_order_relaxed);
    g_cnt_w2_comb.store(0u, std::memory_order_relaxed);
    g_cnt_w2_comb_shared.store(0u, std::memory_order_relaxed);
    g_cnt_w2_p1p2_fast.store(0u, std::memory_order_relaxed);
    g_cnt_w2_p1p2_shared.store(0u, std::memory_order_relaxed);
}

bool fitq2_moe_w13_dec_unified_eligible(const Fitq2MoeParams& p,
                                        uint32_t w2_rot_in,
                                        const Fitq2SharedMlpArgs* shared) noexcept {
    if (!fitq2_p31_moe_dec_enabled()) return false;
    if (p.num_rows == 0u || p.num_rows > 8u) return false;
    if (p.topk == 0u || p.topk > 16u) return false;
    if (p.num_experts == 0u || p.num_experts > 65535u) return false;
    if (p.hidden_size < 128u || (p.hidden_size & 127u) != 0u || p.hidden_size > 4096u) return false;
    if (p.inter_size != 256u) return false;
    if (w2_rot_in != 128u) return false;
    if (fitq2_eff_a8_block(p.hidden_size, p.a8_block_size) != 128u) return false;
    if (fitq2_eff_a8_block(p.inter_size, p.a8_block_size) != 128u) return false;
    if (!is_pow2_1_to_128(p.rot_out)) return false;
    if (!shared_gu_ok(shared)) return false;
    return true;
}

bool fitq2_moe_w2_comb_shared_dec_eligible(const Fitq2MoeParams& p,
                                           const Fitq2SharedMlpArgs* shared) noexcept {
    if (!fitq2_p31_moe_dec_enabled()) return false;
    if (p.num_rows == 0u || p.num_rows > 8u) return false;
    if (p.topk == 0u || p.topk > 16u) return false;
    if (p.num_experts == 0u || p.num_experts > 65535u) return false;
    if (p.hidden_size < 128u || (p.hidden_size & 127u) != 0u || p.hidden_size > 8192u) return false;
    if (p.inter_size != 256u) return false;
    if (fitq2_eff_a8_block(p.inter_size, p.a8_block_size) != 128u) return false;
    if (!is_pow2_1_to_128(p.rot_out)) return false;
    if (!shared_down_ok(shared)) return false;
    return true;
}

bool launch_fitq2_moe_w13_dec_unified(void* stream,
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
    if (!fitq2_moe_w13_dec_unified_eligible(p, w2_rot_in, shared)) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || weighted_suma_f32 == nullptr ||
        expert_ids_i32 == nullptr || expert_wts_f32 == nullptr || w13_streams == nullptr ||
        w13_desc == nullptr || w13_srow_f32 == nullptr || w2_sign_in_u32 == nullptr ||
        mid_a8_out == nullptr || mid_scale_blk_out == nullptr || mid_wsuma_out == nullptr) {
        return false;
    }
    if (p.rot_out > 1u && w13_osigns_u32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(a_i8) & 15u) != 0u ||
        (mid_bf16_tmp != nullptr && (reinterpret_cast<uintptr_t>(mid_bf16_tmp) & 7u) != 0u)) {
        return false;
    }

    auto           s        = static_cast<hipStream_t>(stream);
    const uint32_t T        = p.num_rows;
    const uint32_t P        = T * p.topk;
    const uint32_t mask     = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const bool     hot_only = (mask & ~kHotCodeMask) == 0u;
    const bool     has_sh   = (shared != nullptr);

    Fq2P31SharedGuDev sh_dev{};
    if (has_sh) {
        sh_dev.x_bf16        = static_cast<const uint16_t*>(shared->x_bf16);
        sh_dev.gate_inp      = static_cast<const uint16_t*>(shared->gate_inp_bf16);
        sh_dev.gate_payload  = shared->gate_payload;
        sh_dev.gate_srow_f32 = static_cast<const float*>(shared->gate_srow_f32);
        sh_dev.gate_osigns   = static_cast<const uint32_t*>(shared->gate_osigns);
        sh_dev.gate_unit     = shared->gate_unit;
        sh_dev.gate_is_p8    = (shared->gate_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        sh_dev.gate_ct       = static_cast<uint32_t>(shared->gate_code);
        sh_dev.gate_rot_out  = shared->gate_rot_out;
        sh_dev.up_payload    = shared->up_payload;
        sh_dev.up_srow_f32   = static_cast<const float*>(shared->up_srow_f32);
        sh_dev.up_osigns     = static_cast<const uint32_t*>(shared->up_osigns);
        sh_dev.up_unit       = shared->up_unit;
        sh_dev.up_is_p8      = (shared->up_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        sh_dev.up_ct         = static_cast<uint32_t>(shared->up_code);
        sh_dev.up_rot_out    = shared->up_rot_out;
        sh_dev.mid_bf16      = static_cast<uint16_t*>(shared->mid_bf16);
        sh_dev.sg_f32        = static_cast<float*>(shared->sg_f32);
        sh_dev.Is            = shared->Is;
    }

    const auto* a_p   = static_cast<const int8_t*>(a_i8);
    const auto* sc_p  = static_cast<const float*>(scale_blk_f32);
    const auto* ws_p  = static_cast<const float*>(weighted_suma_f32);
    const auto* eid_p = static_cast<const int32_t*>(expert_ids_i32);
    const auto* ewt_p = static_cast<const float*>(expert_wts_f32);
    const auto* w13_p = static_cast<const uint32_t*>(w13_streams);
    const auto* sr_p  = static_cast<const float*>(w13_srow_f32);
    const auto* os_p  = static_cast<const uint32_t*>(w13_osigns_u32);
    const auto* sin_p = static_cast<const uint32_t*>(w2_sign_in_u32);
    auto*       mbf_p = static_cast<uint16_t*>(mid_bf16_tmp);
    auto*       ma8_p = static_cast<int8_t*>(mid_a8_out);
    auto*       msc_p = static_cast<float*>(mid_scale_blk_out);
    auto*       mws_p = static_cast<float*>(mid_wsuma_out);

    // Low-T (`T <= w13_sk_max_t`, default `T <= 2`): 64-CU 2-launch fast Split-K when `splitk_ws` fits.
    const uint32_t sk_max_t   = fitq2_p31_moe_w13_sk_max_t();
    const uint64_t rt_bytes   = align256_u64(4ULL * P * 512ULL * sizeof(float));
    const uint64_t sh_bytes   = has_sh ? align256_u64(4ULL * T * (2ULL * sh_dev.Is) * sizeof(float)) : 0ULL;
    const bool     use_sk     = (T <= sk_max_t) && (splitk_ws != nullptr) &&
                                (splitk_ws_bytes >= rt_bytes + sh_bytes) &&
                                ((reinterpret_cast<uintptr_t>(splitk_ws) & 15u) == 0u);

    if (use_sk) {
        auto*       rt_part = static_cast<float*>(splitk_ws);
        auto*       sh_part = reinterpret_cast<float*>(static_cast<uint8_t*>(splitk_ws) + rt_bytes);
        const uint32_t sh_wgs = has_sh ? ((sh_dev.Is >> 7) * 8u + 1u) : 0u;
        const uint32_t gx1    = avoid_2048_wave_stall(P * 8u + sh_wgs, 1u, 256u);
        const uint32_t gx2    = P + (has_sh ? T : 0u);

        auto launch_sk = [&]<bool kSh, bool kHot>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_dec_sk_p1<kSh, kHot>),
                               dim3(gx1), dim3(256), 0, s,
                               a_p, sc_p, eid_p, w13_p, w13_desc, rt_part, sh_part,
                               T, p.topk, p.hidden_size, sh_dev);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_dec_sk_p2_q128<kSh>),
                               dim3(gx2), dim3(256), 0, s,
                               rt_part, sh_part, ws_p, eid_p, ewt_p, w13_desc, sr_p, os_p, sin_p,
                               mbf_p, ma8_p, msc_p, mws_p,
                               T, p.topk, p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation), sh_dev);
        };
        if (has_sh) {
            if (hot_only) launch_sk.template operator()<true, true>();
            else          launch_sk.template operator()<true, false>();
            g_cnt_w13_sk_fast_shared.fetch_add(1u, std::memory_order_relaxed);
        } else {
            if (hot_only) launch_sk.template operator()<false, true>();
            else          launch_sk.template operator()<false, false>();
        }
        g_cnt_w13_sk_fast.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // 2-WG/Expert Split (opt-in `MAGNETO_FITQ2_MOE_W13_SPLIT2=1`; regressed DFlash/c=4 due to +80 launches/step).
    static const bool split2_env = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_W13_SPLIT2");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    const bool use_split2 = split2_env && (splitk_ws != nullptr) &&
                            (splitk_ws_bytes >= static_cast<uint64_t>(P) * 2ULL * sizeof(float)) &&
                            ((reinterpret_cast<uintptr_t>(splitk_ws) & 15u) == 0u);
    const uint32_t sh_wgs = has_sh ? ((sh_dev.Is >> 7) + 1u) : 0u;
    const uint32_t cfg    = (T & 15u) | ((p.topk & 31u) << 4) | (((p.hidden_size >> 7) & 63u) << 9) |
                            ((p.rot_out & 255u) << 15) | ((static_cast<uint32_t>(p.activation) & 7u) << 23);
    Fq2P31SharedGuUni sh_uni{};
    if (has_sh) {
        sh_uni.x_bf16        = sh_dev.x_bf16;
        sh_uni.gate_inp      = sh_dev.gate_inp;
        sh_uni.gate_payload  = sh_dev.gate_payload;
        sh_uni.gate_srow_f32 = sh_dev.gate_srow_f32;
        sh_uni.gate_osigns   = sh_dev.gate_osigns;
        sh_uni.gate_unit     = sh_dev.gate_unit;
        sh_uni.up_payload    = sh_dev.up_payload;
        sh_uni.up_srow_f32   = sh_dev.up_srow_f32;
        sh_uni.up_osigns     = sh_dev.up_osigns;
        sh_uni.up_unit       = sh_dev.up_unit;
        sh_uni.mid_bf16      = sh_dev.mid_bf16;
        sh_uni.sg_f32        = sh_dev.sg_f32;
        sh_uni.meta          = (sh_dev.gate_is_p8 & 1u) | ((sh_dev.gate_ct & 15u) << 1) |
                               ((sh_dev.gate_rot_out & 255u) << 5) | ((sh_dev.up_is_p8 & 1u) << 13) |
                               ((sh_dev.up_ct & 15u) << 14) | ((sh_dev.up_rot_out & 255u) << 18) |
                               (((sh_dev.Is >> 7) & 15u) << 26);
    }
    if (use_split2) {
        auto*          ws_part = static_cast<float*>(splitk_ws);
        const uint32_t gx2     = avoid_2048_wave_stall(2u * P, 1u, 256u);
        if (hot_only) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_dec_unified_split2<true>),
                               dim3(gx2), dim3(256), 0, s,
                               a_p, sc_p, ws_p, eid_p, ewt_p, w13_p, w13_desc, sr_p, os_p, sin_p,
                               mbf_p, ma8_p, msc_p, ws_part,
                               cfg, p.gate_cap, p.up_cap);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_dec_unified_split2<false>),
                               dim3(gx2), dim3(256), 0, s,
                               a_p, sc_p, ws_p, eid_p, ewt_p, w13_p, w13_desc, sr_p, os_p, sin_p,
                               mbf_p, ma8_p, msc_p, ws_part,
                               cfg, p.gate_cap, p.up_cap);
        }
        if (has_sh) {
            hipLaunchKernelGGL(k_fitq2_p31_shared_gu_dec_256,
                               dim3(sh_dev.Is >> 7), dim3(256), 0, s,
                               a_p, sc_p, ws_p, T, p.hidden_size >> 7,
                               sh_uni.gate_payload, sh_uni.gate_srow_f32, sh_uni.gate_osigns, sh_uni.gate_unit,
                               sh_uni.up_payload, sh_uni.up_srow_f32, sh_uni.up_osigns, sh_uni.up_unit,
                               sh_uni.mid_bf16, sh_uni.meta);
            hipLaunchKernelGGL(k_fitq2_p31_sum_wsuma_and_sg,
                               dim3(1), dim3(256), 0, s,
                               ws_part, mws_p, sh_uni.x_bf16, sh_uni.gate_inp, sh_uni.sg_f32,
                               T, P, p.hidden_size);
            g_cnt_w13_unified_shared.fetch_add(1u, std::memory_order_relaxed);
        } else {
            hipLaunchKernelGGL(k_fitq2_p31_sum_wsuma_2, dim3((P + 127u) >> 7), dim3(128), 0, s,
                               ws_part, mws_p, P);
        }
        g_cnt_w13_unified.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // 1-Launch ZERO-Split-K Unified (`T = 1..8`, 512T fallback when `splitk_ws == nullptr` or `SPLIT2=0`).
    const uint32_t gx = avoid_2048_wave_stall(P + sh_wgs, 1u, 512u);
    auto launch_uni = [&]<bool kSh, bool kHot>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_dec_unified<kSh, kHot>),
                           dim3(gx), dim3(512), 0, s,
                           a_p, sc_p, ws_p, eid_p, ewt_p, w13_p, w13_desc, sr_p, os_p, sin_p,
                           mbf_p, ma8_p, msc_p, mws_p,
                           cfg, p.gate_cap, p.up_cap, sh_uni);
    };
    if (has_sh) {
        if (hot_only) launch_uni.template operator()<true, true>();
        else          launch_uni.template operator()<true, false>();
        g_cnt_w13_unified_shared.fetch_add(1u, std::memory_order_relaxed);
    } else {
        if (hot_only) launch_uni.template operator()<false, true>();
        else          launch_uni.template operator()<false, false>();
    }
    g_cnt_w13_unified.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool launch_fitq2_moe_w2_comb_shared_dec(void* stream,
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
                                         void* scratch_ws,
                                         uint64_t scratch_ws_bytes,
                                         const Fitq2SharedMlpArgs* shared,
                                         bool skip_p2_sum,
                                         bool* out_skipped_p2) {
    if (out_skipped_p2 != nullptr) *out_skipped_p2 = false;
    if (!fitq2_moe_w2_comb_shared_dec_eligible(p, shared)) return false;
    if (mid_a8 == nullptr || mid_scale_blk_f32 == nullptr || mid_wsuma_f32 == nullptr ||
        expert_ids_i32 == nullptr || w2_streams == nullptr || w2_desc == nullptr ||
        w2_srow_f32 == nullptr || (!skip_p2_sum && y_out == nullptr)) {
        return false;
    }
    if (p.rot_out > 1u && w2_osigns_u32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(mid_a8) & 15u) != 0u) return false;

    auto           s        = static_cast<hipStream_t>(stream);
    const uint32_t T        = p.num_rows;
    const uint32_t P        = T * p.topk;
    const uint32_t H        = p.hidden_size;
    const uint32_t nb_h     = H >> 7;
    const uint32_t mask     = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const bool     hot_only = (mask & ~kHotCodeMask) == 0u;
    const bool     has_sh   = (shared != nullptr);

    Fq2P31SharedDownDev sh_dev{};
    if (has_sh) {
        sh_dev.mid_bf16      = static_cast<const uint16_t*>(shared->mid_bf16);
        sh_dev.sg_f32        = static_cast<const float*>(shared->sg_f32);
        sh_dev.down_payload  = shared->down_payload;
        sh_dev.down_srow_f32 = static_cast<const float*>(shared->down_srow_f32);
        sh_dev.down_sign_in  = static_cast<const uint32_t*>(shared->down_sign_in);
        sh_dev.down_osigns   = static_cast<const uint32_t*>(shared->down_osigns);
        sh_dev.down_unit     = shared->down_unit;
        sh_dev.down_is_p8    = (shared->down_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        sh_dev.down_ct       = static_cast<uint32_t>(shared->down_code);
        sh_dev.down_rot_out  = shared->down_rot_out;
        sh_dev.Is            = shared->Is;
    }

    const auto* ma_p  = static_cast<const int8_t*>(mid_a8);
    const auto* msc_p = static_cast<const float*>(mid_scale_blk_f32);
    const auto* mws_p = static_cast<const float*>(mid_wsuma_f32);
    const auto* eid_p = static_cast<const int32_t*>(expert_ids_i32);
    const auto* w2_p  = static_cast<const uint32_t*>(w2_streams);
    const auto* sr_p  = static_cast<const float*>(w2_srow_f32);
    const auto* os_p  = static_cast<const uint32_t*>(w2_osigns_u32);

    const uint32_t comb_min_t = fitq2_p31_moe_w2_comb_min_t();
    const uint64_t yp_bytes   = align256_u64(static_cast<uint64_t>(P) * H * sizeof(uint16_t));
    const uint64_t shd_bytes  = has_sh ? align256_u64(static_cast<uint64_t>(T) * H * sizeof(float)) : 0ULL;
    const bool     use_p1p2   = (T < comb_min_t) && (scratch_ws != nullptr) &&
                                (scratch_ws_bytes >= yp_bytes + shd_bytes) &&
                                ((reinterpret_cast<uintptr_t>(scratch_ws) & 15u) == 0u);

    if (use_p1p2) {
        auto*          y_pair = static_cast<uint16_t*>(scratch_ws);
        auto*          sh_dn  = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_ws) + yp_bytes);
        const uint32_t gx1    = avoid_2048_wave_stall(nb_h * P + (has_sh ? nb_h : 0u), 1u, 256u);
        const uint32_t gx2    = (H + 255u) >> 8;

        auto launch_p1p2 = [&]<bool kSh, bool kHot>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_dec_p1_bf16_fast<kSh, kHot>),
                               dim3(gx1), dim3(256), 0, s,
                               ma_p, msc_p, mws_p, eid_p, w2_p, w2_desc, sr_p, os_p,
                               y_pair, sh_dn, T, p.topk, H, p.rot_out, sh_dev);
            if (!skip_p2_sum) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_dec_p2_sum_fast<kSh>),
                                   dim3(gx2, T), dim3(256), 0, s,
                                   y_pair, sh_dn, sh_dev.sg_f32, y_out, out_is_f32 ? 1u : 0u,
                                   T, p.topk, H);
            }
        };
        if (has_sh) {
            if (hot_only) launch_p1p2.template operator()<true, true>();
            else          launch_p1p2.template operator()<true, false>();
            g_cnt_w2_p1p2_shared.fetch_add(1u, std::memory_order_relaxed);
        } else {
            if (hot_only) launch_p1p2.template operator()<false, true>();
            else          launch_p1p2.template operator()<false, false>();
        }
        g_cnt_w2_p1p2_fast.fetch_add(1u, std::memory_order_relaxed);
        if (skip_p2_sum && out_skipped_p2 != nullptr) *out_skipped_p2 = true;
        return true;
    }
    if (y_out == nullptr) return false;

    // 1-Launch ZERO-Atomic Fused `w2 + combine + shared_down` (`NW=8 x KW=2`, 512T).
    const uint32_t gx = avoid_2048_wave_stall(nb_h, T, 512u);
    auto launch_comb = [&]<bool kSh, bool kHot, bool kCached>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_comb_shared_dec<kSh, kHot, kCached>),
                           dim3(gx, T), dim3(512), 0, s,
                           ma_p, msc_p, mws_p, eid_p, w2_p, w2_desc, sr_p, os_p,
                           y_out, out_is_f32 ? 1u : 0u, T, p.topk, H, p.rot_out, sh_dev);
    };
    if (has_sh) {
        if (T >= 2u) {
            if (hot_only) launch_comb.template operator()<true, true, true>();
            else          launch_comb.template operator()<true, false, true>();
        } else {
            if (hot_only) launch_comb.template operator()<true, true, false>();
            else          launch_comb.template operator()<true, false, false>();
        }
        g_cnt_w2_comb_shared.fetch_add(1u, std::memory_order_relaxed);
    } else {
        if (hot_only) launch_comb.template operator()<false, true, false>();
        else          launch_comb.template operator()<false, false, false>();
    }
    g_cnt_w2_comb.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

} // namespace magneto::kernels
