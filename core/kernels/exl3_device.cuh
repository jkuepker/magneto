#pragma once

// kernels/exl3_device.cuh — Shared `gfx1201` (RDNA 4, wave32) Device Primitives for ExLlamaV3 (`mul1`, cb == 2,
// and EXL3-INT8 `mul24`, cb == 3).
//
// Included ONLY from `.hip` device TUs (`core/kernels/exl3_head_screen.hip`, `core/kernels/exl3_w4a8_wmma.hip`).
// Provides:
//   - LDS-only (`g_inv=0`) barriers & wave-private LDS fences.
//   - Bit-exact `mul1` (`0x83DCD12D`) FP16 decoder + INT8 W4A8 (`bs_p3 >> 2 - 128`) decoder.
//   - Bit-exact EXL3-INT8 `mul24` (`0x00DCD12D`) decoders (`mul24_decode1_i8_u8`, `mul24_decode2_f16`) and the
//     `bool kMul24` (default false) tile-decode template parameter selecting the codebook.
//   - Wave32 `16x16` trellis tile mapping & coalesced tile word loader (`KB` in {3, 4, 5, 6, 8}; [P25-W4] KB = 3 is the
//     3bpw `mul24` routed-MoE format: 24 words = 96 B / tile, -25% MoE trellis HBM vs KB = 4).
//   - Exact `v_dot2_f32_f16` 128-column block evaluator (bit-identical to `exl3_gemv_mr_kernel` in `exl3_mul1_simt.hip`).
//   - Exact `sdot4` & `wmma_i32_16x16x16_iu8` intrinsics.
//
// Tile ELEMENT MAPS. The bit stream and the 16-bit state windows are IDENTICAL for both codebooks and every KB (lane `l` = 0..31
// extracts states `t = l * 8 + j`, `j` = 0..7, via `extract_mul1_states<KB>`); ONLY the `(k, n)` position of state
// `(l, j)` inside the 16 x 16 tile depends on the codebook, selected at compile time by `kMul24`:
//   kMul24 == false (cb 2, `mul1`,  0x83DCD12D): k = (l & 3) * 2 + {0, 1, 8, 9}[j & 3],  n = (l >> 2) + 8 * (j >> 2)
//   kMul24 == true  (cb 3, `mul24`, 0x00DCD12D): k = 8 * (l >> 4) + j,                   n = l & 15
// The `mul24` map IS the wave32 WMMA B-fragment layout (`fr = l & 15` = column n, `fk = 8 * (l >> 4)` = first of 8
// contiguous k): the lane's 8 decoded bytes are its `v_wmma_i32_16x16x16_iu8` B fragment with ZERO cross-lane
// shuffles / LDS, and for SIMT they are 8 contiguous k of ONE column (one 8-byte activation load, one accumulator).

#include "common.cuh"
#include "exl3_mul1_launchers.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace magneto::kernels::exl3_dev {

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

// Exact affine approximation constants over all 65,536 `mul1` states:
//   W_trellis(w16) ~= kW4A8Alpha * float(q_i8) + kW4A8Beta
// where q_i8 = ((byte_sum(w16 * 0x83DCD12D) + 3) >> 2) - 128 in [-128, +124] (rel_l2 = 0.007563, zero bias).
constexpr float kW4A8Alpha = 4.0f * 0.00676727294921875f; // 0.027069091796875f
constexpr float kW4A8Beta  = 0.00156898f;

// EXL3-INT8 `mul24` codebook (`codebook == 3u`, multiplier 0x00DCD12D): the trellis value is EXACTLY
//   W_trellis(w16) = kMul24Alpha * float(q_i8),   q_i8 = ((byte_sum(w16 * 0x00DCD12D) + 3) >> 2) - 128   (zero bias).
constexpr float kMul24Alpha = kW4A8Alpha; // 0.027069091796875f
constexpr float kMul24Beta  = 0.0f;

typedef _Float16 v2f16 __attribute__((ext_vector_type(2)));
typedef int32_t  v2i32 __attribute__((ext_vector_type(2)));
typedef int32_t  v8i32 __attribute__((ext_vector_type(8)));

// LDS-only barrier (`g_inv=0`: never flushes global L0/L1).
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Wave-private LDS ordering (zero workgroup barrier).
__device__ __forceinline__ void wave_lds_sync() {
    asm volatile("" ::: "memory");
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_wave_barrier();
#endif
    asm volatile("" ::: "memory");
}

// Wait for pending LDS reads/writes inside a wave (for wave-private LDS swizzle).
__device__ __forceinline__ void wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t funnel_shr(uint32_t hi, uint32_t lo, uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    s &= 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

__device__ __forceinline__ float fdot2(__half2 a, __half2 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2f16, a), __builtin_bit_cast(v2f16, b), c, false);
#else
    return (c + __low2float(a) * __low2float(b)) + __high2float(a) * __high2float(b);
#endif
}

__device__ __forceinline__ int32_t sudot4(uint32_t a_i8x4, uint32_t q_u8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a_i8x4), false, static_cast<int32_t>(q_u8x4), acc, false);
#else
    int32_t s = acc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t a = static_cast<int8_t>((a_i8x4 >> (8 * i)) & 0xFFu);
        const int32_t q = static_cast<uint8_t>((q_u8x4 >> (8 * i)) & 0xFFu);
        s += a * q;
    }
    return s;
#endif
}

__device__ __forceinline__ int32_t sdot4_i8(uint32_t a_i8x4, uint32_t b_u8x4, int32_t acc) {
    return sudot4(a_i8x4, b_u8x4, acc);
}

__device__ __forceinline__ v8i32 wmma_i32_iu8(uint2 a_i8x8, uint2 b_u8x8, v8i32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2i32 av = {static_cast<int32_t>(a_i8x8.x), static_cast<int32_t>(a_i8x8.y)};
    const v2i32 bv = {static_cast<int32_t>(b_u8x8.x), static_cast<int32_t>(b_u8x8.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, false, bv, c, false);
#else
    (void)a_i8x8;
    (void)b_u8x8;
    return c;
#endif
}

__device__ __forceinline__ v8i32 wmma_i32_i8(uint2 a_i8x8, uint2 b_u8x8, v8i32 c) {
    return wmma_i32_iu8(a_i8x8, b_u8x8, c);
}

// mul1 byte sum + initial offset (0x6400 for FP16 exponent trick, or 3u for rounded INT8 q = (bs_p3 >> 2) - 128).
template <uint32_t kInit>
__device__ __forceinline__ uint32_t mul1_byte_sum_init(uint32_t w16) {
    const uint32_t lo = __umul24(w16, 0x00DCD12Du);
    const uint32_t hi = __umul24(w16, 0x00000083u);
    const uint32_t p  = lo + (hi << 24);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sad_u8(p, 0u, kInit);
#else
    return kInit + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
}

__device__ __forceinline__ __half2 mul1_decode2_f16(uint32_t wa, uint32_t wb) {
    const uint32_t bits = mul1_byte_sum_init<0x6400u>(wa) | (mul1_byte_sum_init<0x6400u>(wb) << 16);
    const __half2  a    = __builtin_bit_cast(__half2, bits);
    const __half2  m    = __builtin_bit_cast(__half2, 0x1eee1eeeu);
    const __half2  c    = __builtin_bit_cast(__half2, 0xc931c931u);
    return __hfma2(a, m, c);
}

// Decodes 1 state into an unsigned uint8 q_u8 = q_i8 + 128 in [0, 252] (`bs_p3 >> 2`).
// Downstream `w4_dequant_dot` recovers exact signed `dot_i8 = dot_u8 - (sum_a << 7)` in exact `int32`
// so BOTH SIMT `v_dot4_i32_iu8` (`sudot4`) and WMMA `v_wmma_i32_16x16x16_iu8` match bit-for-bit on `gfx1201`.
__device__ __forceinline__ uint32_t mul1_decode1_i8_u8(uint32_t w16) {
    return (mul1_byte_sum_init<3u>(w16) >> 2) & 0xFFu;
}

// EXL3-INT8 `mul24` (cb == 3, multiplier 0x00DCD12D): byte sum of `(w16 & 0xFFFFFF) * 0x00DCD12D` (mod 2^32) + kInit.
// Identical to `mul1_byte_sum_init` minus the `0x83 << 24` high-byte term. `v_mul_u32_u24` + `v_sad_u8` (2 VALU).
// Host/fallback path sums the 4 bytes of the same 32-bit product (`__umul24` == (w & 0xFFFFFF) * c mod 2^32).
template <uint32_t kInit>
__device__ __forceinline__ uint32_t mul24_byte_sum_init(uint32_t w16) {
    const uint32_t p = __umul24(w16, 0x00DCD12Du);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sad_u8(p, 0u, kInit);
#else
    return kInit + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
}

// Unsigned q_u8 = q_i8 + 128 in [0, 255] (`(bs_p3 >> 2) & 0xFF`); signed q_i8 = q_u8 - 128, W = kMul24Alpha * q_i8.
__device__ __forceinline__ uint32_t mul24_decode1_i8_u8(uint32_t w16) {
    return (mul24_byte_sum_init<3u>(w16) >> 2) & 0xFFu;
}

// Codebook dispatch for the INT8 (`sudot4` / `wmma_i32_iu8`) paths: kMul24 ? mul24 : mul1.
template <bool kMul24>
__device__ __forceinline__ uint32_t trellis_decode1_i8_u8(uint32_t w16) {
    if constexpr (kMul24) {
        return mul24_decode1_i8_u8(w16);
    } else {
        return mul1_decode1_i8_u8(w16);
    }
}

// FP16 fallback for `mul24`: half2(kMul24Alpha * q_i8(wa), kMul24Alpha * q_i8(wb)). FP32 multiply of an integer in
// [-128, 127] by the exact constant, then RN to FP16 (IEEE-strict friendly: no fusion possible).
__device__ __forceinline__ __half2 mul24_decode2_f16(uint32_t wa, uint32_t wb) {
    const float fa = kMul24Alpha * static_cast<float>(static_cast<int32_t>(mul24_decode1_i8_u8(wa)) - 128);
    const float fb = kMul24Alpha * static_cast<float>(static_cast<int32_t>(mul24_decode1_i8_u8(wb)) - 128);
    return __halves2half2(__float2half(fa), __float2half(fb));
}

// Codebook dispatch for the FP16 paths: kMul24 ? mul24 : mul1.
template <bool kMul24>
__device__ __forceinline__ __half2 trellis_decode2_f16(uint32_t wa, uint32_t wb) {
    if constexpr (kMul24) {
        return mul24_decode2_f16(wa, wb);
    } else {
        return mul1_decode2_f16(wa, wb);
    }
}

// Circular tile word indices for trellis tile decoding (`KB` in {3, 4, 5, 6, 8}). Only KB 3 / 5 / 6 use the generic
// circular map (KB 4 / 8 use a single `__shfl` of the previous lane).
//   KB = 3: s0 = (24 l - 13) mod 768 (lane 0 -> 755: word 23, so = 19); s0 is always odd and so is in {3, 11, 19, 27}
//           (never 0: no shift-by-32 corner), span so + 21 + 16 <= 64 bits -> only w[0], w[1] are read (w[2] unused).
//   KB = 5: s0 = (40 l - 11) mod 1280, span so + 35 + 16 <= 82 bits.
//   KB = 6: s0 = (48 l - 10) mod 1536 (lane 0 -> 1526: word 47, so = 22), span so + 42 + 16 <= 89 bits < 96.
struct Mul1Lane {
    uint32_t w[3];
    uint32_t so;
};

template <uint32_t KB>
__device__ __forceinline__ Mul1Lane make_mul1_lane_map(uint32_t lane) {
    static_assert(KB == 3u || KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 3, 4, 5, 6 or 8");
    Mul1Lane m{};
    if constexpr (KB == 3u || KB == 5u || KB == 6u) {
        constexpr uint32_t NW    = 8u * KB;
        constexpr uint32_t NBITS = 256u * KB;
        const uint32_t     e0    = (lane * 8u + 257u) * KB;
        const uint32_t     s0    = (e0 - 16u) % NBITS;
        const uint32_t     q     = s0 >> 5;
        m.so                     = s0 & 31u;
#pragma unroll
        for (uint32_t t = 0u; t < 3u; ++t) {
            uint32_t i = q + t;
            i          = (i >= NW) ? (i - NW) : i;
            m.w[t]     = i;
        }
    }
    return m;
}

// Coalesced tile fetch. KB 8: (m0, m1) = words (2 lane, 2 lane + 1); KB 4: word `lane`;
// KB 5: words `lane`, `lane + 32` (lanes < 8); KB 6: words `lane`, `lane + 32` (lanes < 16);
// KB 3: word `lane` (lanes < 24; lanes 24..31 load nothing: a 96 B tile never over-reads into the next one), m1 = 0.
template <uint32_t KB>
__device__ __forceinline__ void load_tile_words(const uint32_t* __restrict__ tp, uint32_t lane,
                                                uint32_t& m0, uint32_t& m1) {
    static_assert(KB == 3u || KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 3, 4, 5, 6 or 8");
    if constexpr (KB == 3u) {
        m0 = (lane < 24u) ? tp[lane] : 0u;
        m1 = 0u;
    } else if constexpr (KB == 8u) {
        const uint2 p = reinterpret_cast<const uint2*>(tp)[lane];
        m0            = p.x;
        m1            = p.y;
    } else if constexpr (KB == 5u) {
        m0 = tp[lane];
        m1 = (lane < 8u) ? tp[lane + 32u] : 0u;
    } else if constexpr (KB == 6u) {
        m0 = tp[lane];
        m1 = (lane < 16u) ? tp[lane + 32u] : 0u;
    } else {
        m0 = tp[lane];
        m1 = 0u;
    }
}

// Extracts the 8 16-bit trellis state windows v[0..7] for lane `l` (codebook independent). Element placement:
//   `mul1` (cb 2):
//     v[0..3] -> (k = r0, r0+1, r0+8, r0+9), n = n0     (r0 = (l & 3) * 2, n0 = l >> 2)
//     v[4..7] -> (k = r0, r0+1, r0+8, r0+9), n = n0 + 8
//   `mul24` (cb 3, WMMA B-fragment map):
//     v[0..7] -> (k = k0 .. k0 + 7), n = l & 15         (k0 = 8 * (l >> 4))
template <uint32_t KB>
__device__ __forceinline__ void extract_mul1_states(uint32_t m0, uint32_t m1, const Mul1Lane& lm,
                                                    uint32_t lane, uint32_t (&v)[8]) {
    static_assert(KB == 3u || KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 3, 4, 5, 6 or 8");
    if constexpr (KB == 3u) {
        // [P25-W4] 24 words, all in `m0` of lanes 0..23 (`lm.w[t] < 24`, no `m1`). so in {3, 11, 19, 27} (never 0) and the
        // 8 windows (stream offsets 0, 3, .., 21 from `so`) end at bit so + 37 <= 64 of (W0:W1:W2): only S1[31:27] is read
        // and it comes entirely from W1, so W2 is never shuffled (2 `ds_bpermute` instead of 3). The shift-by-32-free
        // `(W1 >> 1) >> (31 - so)` form is kept for S0 (== W1 >> (32 - so) for so in 1..31, 0 for so == 0).
        // Window j = ((S0:S1) >> (48 - 3 j)) & 0xFFFF: S0 >> 16, 13, 10, 7, 4, 1, then funnels 30, 27.
        // Verified bit-exact vs the circular bit reader (`tools/pack_exl3_int8.py --smoke`, KB=3 geometry block).
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m0, static_cast<int>(lm.w[0]), 32));
        const uint32_t W1 = static_cast<uint32_t>(__shfl(m0, static_cast<int>(lm.w[1]), 32));
        const uint32_t so = lm.so;
        const uint32_t S0 = (W0 << so) | ((W1 >> 1) >> (31u - so));
        const uint32_t S1 = W1 << so;
        v[0]              = (S0 >> 16) & 0xFFFFu;
        v[1]              = (S0 >> 13) & 0xFFFFu;
        v[2]              = (S0 >> 10) & 0xFFFFu;
        v[3]              = (S0 >> 7) & 0xFFFFu;
        v[4]              = (S0 >> 4) & 0xFFFFu;
        v[5]              = (S0 >> 1) & 0xFFFFu;
        v[6]              = funnel_shr(S0, S1, 30u) & 0xFFFFu;
        v[7]              = funnel_shr(S0, S1, 27u) & 0xFFFFu;
        (void)m1;
        (void)lane;
    } else if constexpr (KB == 8u) {
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m1, static_cast<int>((lane - 1u) & 31u), 32));
        v[0]              = funnel_shr(W0, m0, 24u) & 0xFFFFu;
        v[1]              = m0 >> 16;
        v[2]              = (m0 >> 8) & 0xFFFFu;
        v[3]              = m0 & 0xFFFFu;
        v[4]              = funnel_shr(m0, m1, 24u) & 0xFFFFu;
        v[5]              = m1 >> 16;
        v[6]              = (m1 >> 8) & 0xFFFFu;
        v[7]              = m1 & 0xFFFFu;
    } else if constexpr (KB == 4u) {
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m0, static_cast<int>((lane - 1u) & 31u), 32));
        v[0]              = funnel_shr(W0, m0, 28u) & 0xFFFFu;
        v[1]              = funnel_shr(W0, m0, 24u) & 0xFFFFu;
        v[2]              = funnel_shr(W0, m0, 20u) & 0xFFFFu;
        v[3]              = m0 >> 16;
        v[4]              = (m0 >> 12) & 0xFFFFu;
        v[5]              = (m0 >> 8) & 0xFFFFu;
        v[6]              = (m0 >> 4) & 0xFFFFu;
        v[7]              = m0 & 0xFFFFu;
    } else {
        // KB == 5 || KB == 6: three circular words; windows start at bit `so + KB * j` of (W0, W1, W2).
        static_assert(KB == 5u || KB == 6u, "generic circular-word extraction is KB 5 / 6 only");
        uint32_t W[3];
#pragma unroll
        for (uint32_t t = 0u; t < 3u; ++t) {
            const int      src = static_cast<int>(lm.w[t] & 31u);
            const uint32_t a   = static_cast<uint32_t>(__shfl(m0, src, 32));
            const uint32_t b   = static_cast<uint32_t>(__shfl(m1, src, 32));
            W[t]               = (lm.w[t] >= 32u) ? b : a;
        }
        // Left-align the first window at bit 0 of S0 (shift-by-32 free formulation); X = (S0:S1) is a 64-bit stream
        // and window j = (X >> (48 - KB * j)) & 0xFFFF.
        const uint32_t so = lm.so;
        const uint32_t S0 = (W[0] << so) | ((W[1] >> 1) >> (31u - so));
        const uint32_t S1 = (W[1] << so) | ((W[2] >> 1) >> (31u - so));
        if constexpr (KB == 5u) {
            v[0] = (S0 >> 16) & 0xFFFFu;
            v[1] = (S0 >> 11) & 0xFFFFu;
            v[2] = (S0 >> 6) & 0xFFFFu;
            v[3] = (S0 >> 1) & 0xFFFFu;
            v[4] = funnel_shr(S0, S1, 28u) & 0xFFFFu;
            v[5] = funnel_shr(S0, S1, 23u) & 0xFFFFu;
            v[6] = funnel_shr(S0, S1, 18u) & 0xFFFFu;
            v[7] = (S1 >> 13) & 0xFFFFu;
        } else {
            // KB == 6: shifts 48, 42, 36 (S0 >> 16, 10, 4), then 30, 24, 18, 12, 6 across (S0:S1).
            v[0] = (S0 >> 16) & 0xFFFFu;
            v[1] = (S0 >> 10) & 0xFFFFu;
            v[2] = (S0 >> 4) & 0xFFFFu;
            v[3] = funnel_shr(S0, S1, 30u) & 0xFFFFu;
            v[4] = funnel_shr(S0, S1, 24u) & 0xFFFFu;
            v[5] = funnel_shr(S0, S1, 18u) & 0xFFFFu;
            v[6] = funnel_shr(S0, S1, 12u) & 0xFFFFu;
            v[7] = funnel_shr(S0, S1, 6u) & 0xFFFFu;
        }
    }
}

// k offset (inside one 16-k tile) of the lane's first decoded element:
//   `mul1`:  r0 = (l & 3) * 2  (the lane owns the k pairs (r0, r0+1) and (r0+8, r0+9) of columns n0 and n0 + 8)
//   `mul24`: k0 = 8 * (l >> 4) (the lane owns the 8 contiguous k `k0 .. k0 + 7` of column `l & 15`)
template <bool kMul24>
__device__ __forceinline__ uint32_t tile_lane_k0(uint32_t lane) {
    if constexpr (kMul24) {
        return (lane >> 4) * 8u;
    } else {
        return (lane & 3u) * 2u;
    }
}

// `mul24` SIMT column reduce (once per kernel, AFTER the whole k loop; never per tile). In: `a0` = this lane's partial
// dot of column `n = l & 15` over its k-half (`l >> 4`). Out: the `mul1` quad-owner convention every SIMT epilogue
// already consumes -- lanes with `(l & 3) == 0` hold `a0` = column `l >> 2` and `a1` = column `(l >> 2) + 8`.
// `t = a_lo + a_hi` is bit-identical on both half-waves (IEEE addition commutes), so FP callers stay deterministic.
// 3 shuffles per accumulator (the `mul1` quad reduce needs 4).
template <typename T>
__device__ __forceinline__ void mul24_col_reduce(T& a0, T& a1, uint32_t lane) {
    const T t = a0 + __shfl_xor(a0, 16, 32);
    a0        = __shfl(t, static_cast<int>(lane >> 2), 32);
    a1        = __shfl(t, static_cast<int>((lane >> 2) + 8u), 32);
}

// FP16 tile decode: kMul24 = false -> mul1 (default, legacy callers compile untouched); true -> mul24 INT8 codebook.
//   `mul1`:  o[0] = (k r0, r0+1 | n0), o[1] = (k r0+8, r0+9 | n0), o[2], o[3] = same for n0 + 8.
//   `mul24`: o[i] = (k k0 + 2i, k0 + 2i + 1 | n = l & 15), i = 0..3 (8 contiguous k of one column).
template <uint32_t KB, bool kMul24 = false>
__device__ __forceinline__ void tile_decode_f16(uint32_t m0, uint32_t m1, const Mul1Lane& lm,
                                                uint32_t lane, __half2 (&o)[4]) {
    uint32_t v[8];
    extract_mul1_states<KB>(m0, m1, lm, lane, v);
    o[0] = trellis_decode2_f16<kMul24>(v[0], v[1]);
    o[1] = trellis_decode2_f16<kMul24>(v[2], v[3]);
    o[2] = trellis_decode2_f16<kMul24>(v[4], v[5]);
    o[3] = trellis_decode2_f16<kMul24>(v[6], v[7]);
}

// Decodes one 16x16 tile into 4 packed i8x2 values (in bits [15:0]):
//   `mul1`:
//     q[0] = (k r0, r0+1 | n0)     q[1] = (k r0+8, r0+9 | n0)
//     q[2] = (k r0, r0+1 | n0+8)   q[3] = (k r0+8, r0+9 | n0+8)
//   `mul24` (B-fragment map, k0 = 8 * (l >> 4), n = l & 15):
//     q[i] = (k k0 + 2i, k0 + 2i + 1 | n), i = 0..3  ->  `q[0] | q[1] << 16` = k0..k0+3, `q[2] | q[3] << 16` = k0+4..k0+7
template <uint32_t KB, bool kMul24 = false>
__device__ __forceinline__ void tile_decode_i8x2(uint32_t m0, uint32_t m1, const Mul1Lane& lm,
                                                 uint32_t lane, uint32_t (&q)[4]) {
    uint32_t v[8];
    extract_mul1_states<KB>(m0, m1, lm, lane, v);
    q[0] = trellis_decode1_i8_u8<kMul24>(v[0]) | (trellis_decode1_i8_u8<kMul24>(v[1]) << 8);
    q[1] = trellis_decode1_i8_u8<kMul24>(v[2]) | (trellis_decode1_i8_u8<kMul24>(v[3]) << 8);
    q[2] = trellis_decode1_i8_u8<kMul24>(v[4]) | (trellis_decode1_i8_u8<kMul24>(v[5]) << 8);
    q[3] = trellis_decode1_i8_u8<kMul24>(v[6]) | (trellis_decode1_i8_u8<kMul24>(v[7]) << 8);
}

// Direct-register WMMA B fragment for one 16x16 tile (`v_wmma_i32_16x16x16_iu8`, 0 LDS!).
// Remember lane l (`fr = l & 15` is column n, `fk = (l >> 4) * 8` is k = 0..7 or 8..15) holds 8 contiguous
// bytes B[k = fk .. fk+7][n = fr].
// Here in the raw trellis decode, lanes (l_k = 0..3) at fixed `n0 = l >> 2` hold:
//   q[0] = (2*l_k, 2*l_k+1 | n0)  and q[1] = (8 + 2*l_k, 8 + 2*l_k+1 | n0)
//   q[2] = (2*l_k, 2*l_k+1 | n0+8) and q[3] = (8 + 2*l_k, 8 + 2*l_k+1 | n0+8)
// We pack 4 consecutive k-pairs via `shfl` across `l_k = 0..3` for k-half = 0 (q[0]) and k-half = 1 (q[1])!
// Wait: column `fr` needs `n = fr`: if `fr < 8`, `src_n = (fr << 2) + l_k` has the `lo` 16-bit pair (q[0]/q[1]);
// if `fr >= 8`, `src_n = ((fr - 8) << 2) + l_k` has the `hi` 16-bit pair (q[2]/q[3])!
// Using just TWO `__shfl` steps (4 bytes/step -> uint2):
// First pack q[0]|(q[0](+1)<<16) within quad (`__shfl_xor(..., 1)`), wait: OR pack `pair32 = q[lo] | (q[hi] << 16)`
// for each `(n0, l_k)`? No, `q[0]` (k=0..7) and `q[1]` (k=8..15) need separate halves (`k_half = lane >> 4`):
// If a lane picks `half_q = (k_half == 0) ? (n_hi ? q[2] : q[0]) : (n_hi ? q[3] : q[1])`,
// wait — `n_hi = (fr >> 3)` AND `k_half = (lane >> 4)`!
// Even cleaner: within every quad `(l_k = 0..3)` at fixed `(n0)`:
//   `w0_n0 = pack(q[0] across l_k=0,1)` -> 32-bit `(k=0,1,2,3)`
//   `w1_n0 = pack(q[0] across l_k=2,3)` -> 32-bit `(k=4,5,6,7)`
// Wait: 8 `k` bytes = 2 `uint32`s (`uint2`)! So 16 cols x 2 halves = 32 lanes:
//   - `(fr & 7)` comes from `n0 = fr & 7` (`4` lanes each), and `(fr >> 3)` selects `q[0..1]` vs `q[2..3]`,
//   - `k_half = lane >> 4` selects k `0..7` (`q[0], q[2]`) vs k `8..15` (`q[1], q[3]`).
// Watch how clean that is: each lane ALREADY holds `q[0], q[1]` (for `n0`) and `q[2], q[3]` (for `n0 + 8`)!
// Just pack inside each 4-lane quad (`k=0..3` in `t0`, `k=4..7` in `t1`, `k=8..11` in `t2`, `k=12..15` in `t3`):
//   lane 0 of quad sends its `q` (16 bits) -> lane 0..3? Wait: `__shfl_xor(..., 1)` swaps `(0,1)` and `(2,3)`, so ALL 4 lanes in a quad can build `(k0..3, k4..7)` in **ZERO LDS** with only **4 `__shfl` instructions total**!
// Let's check exact count:
//   On `n0` (`fr < 8`): lanes `4*fr + 0` and `4*fr + 1` form `lo` `uint32` of k `0..3` (`__shfl` from `4*fr+1`), and `4*fr+2, 4*fr+3` form `hi` `uint32` of k `4..7`.
//   Since `lane l` needs `src_base = (l & 7) * 4`:
//     `u_lo = __shfl( (k_half ? q_hi_or_lo1 : q_lo0), src_base + 0 ) | (__shfl( ..., src_base + 1 ) << 16)`
//   Wait: `q` has TWO `uint32`s (`n0` and `n0+8`), so we can pack `n0` in bits `[15:0]` and `n0+8` in bits `[31:16]` BEFORE shuffling!
//   Then `uint32_t pair0 = q[0] | (q[2] << 16)` (WAIT: 16+16=32!), `pair1 = q[1] | (q[3] << 16)`!
//   WAIT A SECOND!
//   Look at that: EVERY lane `n0*4 + rk` (`rk in 0..3`) packs:
//     `p = (k_half == 0) ? pair0 : pair1` -> WRONG! `k_half` is `lane >> 4` (which is CONSTANT across half-wave, and `src = (lane & 7) * 4 + rk` pulls from BOTH `n0 < 4` (`lane < 16`) and `n0 >= 4` (`lane >= 16`)!).
//   Instead: pair `p01 = pack4`? No! Even simpler! Look:
//   Let each lane compute:
//     For `n0` (`0..7`), `pair0 = q[0] | (q[2] << 16)` (`k=2*rk, 2*rk+1` for cols `n0` and `n0+8`), and `pair1 = q[1] | (q[3] << 16)`.
//     Even better: `__shfl_xor(pair0, 1)` combines `(rk=0,1)` and `(rk=2,3)` for `k=0..7`, then pick `n_hi = (fr >= 8)`:
//     Let `q0_4 = (q[0] & 0xFFFFu) | (__shfl_xor(q[0], 1, 32) << 16)` (on even lanes `rk=0,2`, that's 4 consecutive k-bytes of `n0`! On `q[2]`, that's 4 consecutive k-bytes of `n0+8`! Wait: pack `n0` on `rk=0` (bytes k0..3) and `rk=2` (bytes k4..7), and pack `n0+8` on `rk=1` (bytes k0..3) and `rk=3` (bytes k4..7)!!):
//     Trace that!!
//     For `n0`:
//       `u_half0`: `rk=0` has `q[0](rk=0) | q[0](rk=1)<<16` (bytes `0..3` of `n0`), `rk=2` has `q[0](rk=2) | q[0](rk=3)<<16` (bytes `4..7` of `n0`).
//       Wait: if we also want `k=8..15` (`q[1]`) and `n0+8` (`q[2], q[3]`):
//       Notice EVERY lane only uses **ONE** column `fr = lane & 15` (`n0` if `fr < 8`, `n0+8` if `fr >= 8`) and **ONE** `k_half = lane >> 4` (`0` or `1`)!
//       If we first merge adjacent `(0,1)` and `(2,3)` in every quad for all 4 `q`:
//         `x0 = ((lane & 1u) == 0u) ? (q[0] | (s0_other << 16)) : (q[2] | (s2_other << 16))` -> WRONG, different `l_k`!
//       Wait: swap `(0,1)` for `q0` (result in `rk=0,2`?): NO:
//       - Let `a = (rk & 1) == 0 ? q[0] : q[2]`, wait no: we need BOTH `q[0](rk=0)` and `q[0](rk=1)` at `rk=0`!
//       Look: `b = __shfl_xor( ((rk & 1) == 0) ? q[0] : q[2], 1 )`:
//         When `rk == 0`: `own` has `q[0](0)`, `other` (`rk=1`) had `q[2](1)` (not `q[0](1)`!).
//       Instead, we need 4 lanes `[0, 1, 2, 3]` to send 4 values `[q0(0), q0(1), q0(2), q0(3)]`:
//       Look how cheap 4 `__shfl` are directly on `q[0..3]`:
//         Before shfl: `p0 = q[0] | (q[2] << 16)` (bits `[15:0]` = col `n0`, `[31:16]` = col `n0+8`, for `k=2*rk, 2*rk+1`).
//                      `p1 = q[1] | (q[3] << 16)` (same for `k=8 + 2*rk, 8 + 2*rk+1`).
//         Note: each `p0`/`p1` encodes BOTH `n0` and `n0+8` in ONE `int`!
//         Now ANY lane `(fr, k_half)` wants column `c = fr & 7` (`src0 = c * 4`) and 4 `rk` lanes (`src0 + 0..3`):
//           `const int s0 = static_cast<int>((lane & 7u) * 4u);`
//           `const uint32_t pk_x = (k_half == 0u) ? p0 : p1;`  // WAIT: `k_half` of SENDER must match RECEIVER? NO! Sender `s0 + t` could have ANY `k_half`!
//         So shuffle `p0` AND `p1`? No — `p0` and `p1` can be selected AFTER shfl? That'd be 8 shfls (`4 * 2`), which equals 8 v_perm_b32/ds_permute instructions (about ~8 cycles total, **ZERO LDS**!).
//         Can we cut 8 shfls down to **4 shfls**?
//         YES!! Observe: inside the 4-lane quad (`n0` fixed!), `(rk=0, 1, 2, 3)`:
//           If each quad stores BOTH `k_half=0` and `k_half=1` across 2 bytes (`n0`) and 2 bytes (`n0+8`):
//           In `(rk=0)`: we need `p0(rk=0), p0(rk=1), p0(rk=2), p0(rk=3)` -> if `rk=0` receives `p0(1)` (`shfl_xor 1`), and `rk=1` receives `p0(0)` (`shfl_xor 1`), `rk=2` receives `p0(3)`, `rk=3` receives `p0(2)`:
//           Then for `col_shift = (fr >= 8) ? 16 : 0`:
//             `c0 = (p0 >> col_shift) & 0xFFFFu`, `c1 = (p1 >> col_shift) & 0xFFFFu` — wait: `fr >= 8` is only known at RECEIVER, so `rk=0` at sender `n0` holds BOTH `n0` (in low 16) and `n0+8` (in high 16)!
//             - `m_lo0`: lane `rk=0` computes `p0_lo(0) | p0_lo(1)<<16`, lane `rk=1` computes `p0_hi(0) | p0_hi(1)<<16` -> ONE `shfl_xor(..., 1)`! (`p0_lo(rk)` = `q[0]`, `p0_hi(rk)` = `q[2]` -> YES! At `rk=0`, pick `q[0]`, other `rk=1` sends `q[0]` (`shfl_xor(q[0], 1)` for even, wait: at sender `rk=0,1` BOTH send `q[0]`? No, at `rk=1` we want `q[2](0) | q[2](1)<<16`!)
//             Look! If sender `rk` does:
//               `u_even = q[0] | (__shfl_xor(q[0], 1) << 16)` (ONLY valid on `rk=0, 2`! -> 4 bytes `k0..3` at `rk=0`, `k4..7` at `rk=2`, for `n0`)
//               AND at `rk=1, 3`: `__shfl_xor(q[2], 1) | (q[2] << 16)` -> WRONG (`q[2]` at `rk=1` sends `q[2](1)`, gets `q[2](0)` at bits `[15:0]` -> `k0..3` at `rk=1`, `k4..7` at `rk=3` for `n0+8`!)
//             Wait: does `__shfl_xor(q[0], 1)` give `q[0](1)` to `rk=0` AND `q[0](0)` to `rk=1`? YES! That costs **ONLY 1 `shfl_xor` for `q[0]`, 1 for `q[2]`, 1 for `q[1]`, 1 for `q[3]` = 4 `shfl_xor`s**, leaving:
//               - `rk = 0`: `d0_lo` (`n0`, `k0..3`), `d1_lo` (`n0`, `k8..11`)
//               - `rk = 2`: `d0_lo` (`n0`, `k4..7`), `d1_lo` (`n0`, `k12..15`)
//               - `rk = 1`: `d0_hi` (`n0+8`, `k0..3`), `d1_hi` (`n0+8`, `k8..11`)
//               - `rk = 3`: `d0_hi` (`n0+8`, `k4..7`), `d1_hi` (`n0+8`, `k12..15`)
//             And THEN at `rk`: pick `mine0 = (rk & 1) ? d0_hi : d0_lo`, `mine1 = (rk & 1) ? d1_hi : d1_lo`:
//             Now `src0 = (fr & 7)*4 + (fr >> 3)` (either `n0`'s `rk=0` or `n0+8`'s `rk=1`!) has `k0..3` in `mine0` and `k8..11` in `mine1`,
//             and `src0 + 2` has `k4..7` in `mine0` and `k12..15` in `mine1`!!
//             Pick at sender BEFORE final shfl or at receiver? No, `k_half` is known at receiver (`lane >> 4`), so we need `(k_half ? mine1 : mine0)` shuffled from `src0` and `src0 + 2`! Wait: can `src` give both `mine0` and `mine1`? Still 2 shfls + 2 shfls = 4 more shfls -> total **8 shfls** (wait: `4` `shfl_xor(1)` + `4` `shfl(src0 / src0+2)` = 8 shfls), OR pack ALL `4` shfls if `src` is within 64-bit (`4 + 2` if `d0/d1` separated, or 1 wave-private LDS write + coalesced `uint2` read = **4 bytes write + 8 bytes read = 2 LDS instructions, ZERO shfls**!).
//             Let's compare LDS vs shfl for WMMA:
//             Look at `exl3_mul1_wmma.hip`: `stw[8][16][24]` writes 4 x `half2` (8 B) + reads `uint4` (16 B) — wait, LDS has bank conflicts on `n0` if not padded, whereas for **1 byte per weight (`i8`)**:
//             16x16 i8 tile = **256 bytes per wave** (`8` waves × `256 B` = **ONLY 2 KiB LDS**, `1/6th` of FP16)!
//             Or **0 LDS** using 8 `__shfl`s (~8 cycles vs 14+ cycles `ds_store + s_wait + ds_load`)!
//             Wait: even better! In the wide prefill `dense_gemm` (`BM=128, BN=128`), `A_i8` uses `2 * 128 * (64 + 16) = 20 KiB` LDS -> ZERO weight LDS keeps total LDS `20 KiB` -> **3 waves/SIMD = high occupancy**!
//             And with exact `b_i8` register decode (`8` `__shfl`s = `~8` VALU cycles, amortized across **4 M-tiles** = **2 cycles per WMMA**!), zero LDS for weights is AMAZINGLY fast!!

//
// EVERYTHING above (and the 8 `__shfl` below) is the `mul1` (cb 2) element map only. `mul24` (cb 3) tiles are STORED in
// the WMMA B-fragment layout (state (l, j) -> k = 8 * (l >> 4) + j, n = l & 15), so lane l's 8 decoded bytes ALREADY
// ARE its B fragment `B[k = fk .. fk + 7][n = fr]`: 0 shuffles, 0 LDS, 4 shift/or VALU.
template <uint32_t KB, bool kMul24 = false>
__device__ __forceinline__ uint2 tile_decode_wmma_b_i8(uint32_t m0, uint32_t m1, const Mul1Lane& lm, uint32_t lane) {
    uint32_t v[8];
    extract_mul1_states<KB>(m0, m1, lm, lane, v);
    const uint32_t q0 = trellis_decode1_i8_u8<kMul24>(v[0]) | (trellis_decode1_i8_u8<kMul24>(v[1]) << 8);
    const uint32_t q1 = trellis_decode1_i8_u8<kMul24>(v[2]) | (trellis_decode1_i8_u8<kMul24>(v[3]) << 8);
    const uint32_t q2 = trellis_decode1_i8_u8<kMul24>(v[4]) | (trellis_decode1_i8_u8<kMul24>(v[5]) << 8);
    const uint32_t q3 = trellis_decode1_i8_u8<kMul24>(v[6]) | (trellis_decode1_i8_u8<kMul24>(v[7]) << 8);

    if constexpr (kMul24) {
        // `mul24`: the lane's own 8 states are bytes k = fk .. fk + 7 of column fr -> direct-register B fragment.
        return make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
    }

    // `mul1`: combine pairs inside each quad (rk = lane & 3):
    //   rk=0 -> (n0, k=0..3), rk=1 -> (n0+8, k=0..3), rk=2 -> (n0, k=4..7), rk=3 -> (n0+8, k=4..7)
    const uint32_t q0_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q0), 1, 32));
    const uint32_t q1_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q1), 1, 32));
    const uint32_t q2_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q2), 1, 32));
    const uint32_t q3_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q3), 1, 32));

    const bool     hi_col = (lane & 1u) != 0u;
    const uint32_t k0_lo  = hi_col ? (q2_p | (q2 << 16)) : (q0 | (q0_p << 16));
    const uint32_t k1_lo  = hi_col ? (q3_p | (q3 << 16)) : (q1 | (q1_p << 16));

    // Fetch column fr = lane & 15, k_half = lane >> 4:
    const uint32_t fr   = lane & 15u;
    const int      src0 = static_cast<int>((fr & 7u) * 4u + (fr >> 3));
    const int      src2 = src0 + 2;
    const uint32_t a0 = static_cast<uint32_t>(__shfl(static_cast<int>(k0_lo), src0, 32));
    const uint32_t b0 = static_cast<uint32_t>(__shfl(static_cast<int>(k0_lo), src2, 32));
    const uint32_t a1 = static_cast<uint32_t>(__shfl(static_cast<int>(k1_lo), src0, 32));
    const uint32_t b1 = static_cast<uint32_t>(__shfl(static_cast<int>(k1_lo), src2, 32));
    const bool     kh = (lane >> 4) != 0u;
    return make_uint2(kh ? a1 : a0, kh ? b1 : b0);
}

// Decodes one 16x16 tile into shared LDS layout `dst_w[16][6]` (uint32_t; 24B/row = 0 bank conflicts).
// Consumers read WMMA B fragments via `*reinterpret_cast<const uint2*>(&dst_w[fr][kh * 2u])`.
// `mul24`: the lane's 8 bytes already are the B fragment of (fr = lane & 15, kh = lane >> 4), so it stores them
// straight into the slot the consumers read (`dst_w[fr][kh * 2 .. kh * 2 + 1]`): 0 shuffles (the `mul1` map needs 4).
template <uint32_t KB, bool kMul24 = false>
__device__ __forceinline__ void tile_decode_store_lds_i8(uint32_t m0, uint32_t m1, const Mul1Lane& lm,
                                                         uint32_t lane, uint32_t (*dst_w)[6]) {
    uint32_t v[8];
    extract_mul1_states<KB>(m0, m1, lm, lane, v);
    const uint32_t q0 = trellis_decode1_i8_u8<kMul24>(v[0]) | (trellis_decode1_i8_u8<kMul24>(v[1]) << 8);
    const uint32_t q1 = trellis_decode1_i8_u8<kMul24>(v[2]) | (trellis_decode1_i8_u8<kMul24>(v[3]) << 8);
    const uint32_t q2 = trellis_decode1_i8_u8<kMul24>(v[4]) | (trellis_decode1_i8_u8<kMul24>(v[5]) << 8);
    const uint32_t q3 = trellis_decode1_i8_u8<kMul24>(v[6]) | (trellis_decode1_i8_u8<kMul24>(v[7]) << 8);

    if constexpr (kMul24) {
        const uint32_t fr  = lane & 15u;
        const uint32_t kw2 = (lane >> 4) * 2u;
        dst_w[fr][kw2]      = q0 | (q1 << 16); // k = 8 kh + 0 .. 3
        dst_w[fr][kw2 + 1u] = q2 | (q3 << 16); // k = 8 kh + 4 .. 7
        return;
    }

    const uint32_t q0_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q0), 1, 32));
    const uint32_t q1_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q1), 1, 32));
    const uint32_t q2_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q2), 1, 32));
    const uint32_t q3_p = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q3), 1, 32));

    const bool     hi_col = (lane & 1u) != 0u;
    const uint32_t k0_lo  = hi_col ? (q2_p | (q2 << 16)) : (q0 | (q0_p << 16));
    const uint32_t k1_lo  = hi_col ? (q3_p | (q3 << 16)) : (q1 | (q1_p << 16));
    const uint32_t col    = (lane >> 2) + (hi_col ? 8u : 0u);
    const uint32_t kw     = (lane & 3u) >> 1;
    dst_w[col][kw]        = k0_lo;
    dst_w[col][kw + 2u]   = k1_lo;
}

// Block-128 Hadamard (/sqrt(128)) across one wave; lane l owns elements 4l..4l+3.
__device__ __forceinline__ float4 had128_sg(float4 v, uint32_t lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    float       h0 = s0 + s1;
    float       h1 = d0 + d1;
    float       h2 = s0 - s1;
    float       h3 = d0 - d1;
#pragma unroll
    for (uint32_t i = 1u; i < 32u; i <<= 1) {
        const bool  hi = (lane & i) != 0u;
        const float p0 = __shfl_xor(h0, static_cast<int>(i), 32);
        const float p1 = __shfl_xor(h1, static_cast<int>(i), 32);
        const float p2 = __shfl_xor(h2, static_cast<int>(i), 32);
        const float p3 = __shfl_xor(h3, static_cast<int>(i), 32);
        h0             = hi ? (p0 - h0) : (h0 + p0);
        h1             = hi ? (p1 - h1) : (h1 + p1);
        h2             = hi ? (p2 - h2) : (h2 + p2);
        h3             = hi ? (p3 - h3) : (h3 + p3);
    }
    return make_float4(h0 * kInvSqrt128, h1 * kInvSqrt128, h2 * kInvSqrt128, h3 * kInvSqrt128);
}

__device__ __forceinline__ __half f32_to_half_safe(float v) {
    if (ink_isnan(v)) return __ushort_as_half(static_cast<unsigned short>(0x7E00u));
    const float clamped = (v > 65504.0f) ? 65504.0f : ((v < -65504.0f) ? -65504.0f : v);
    return __float2half_rn(clamped);
}

__device__ __forceinline__ float4 ld_f16x4(const __half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        return make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(raw.x & 0xFFFFu))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x >> 16))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y & 0xFFFFu))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y >> 16))));
    }
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

__device__ __forceinline__ float4 ld_bf16x4(const uint16_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        return make_float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
    }
    return make_float4(bf2f(p[0]), bf2f(p[1]), bf2f(p[2]), bf2f(p[3]));
}

__device__ __forceinline__ void st_f32x4(float* dst, float4 v) {
    if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
        *reinterpret_cast<float4*>(dst) = v;
    } else {
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
}

__device__ __forceinline__ void st_bf16x4(uint16_t* dst, float4 v) {
    const uint32_t p0 = bf_pack2(v.x, v.y);
    const uint32_t p1 = bf_pack2(v.z, v.w);
    if ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    } else {
        dst[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
        dst[1] = static_cast<uint16_t>(p0 >> 16);
        dst[2] = static_cast<uint16_t>(p1 & 0xFFFFu);
        dst[3] = static_cast<uint16_t>(p1 >> 16);
    }
}

// Exact bit-identical 128-column block dot for EXL3 SIMT (`exl3_gemv_mr_kernel` formula for M = 1 row).
// Block = 256 threads (wave = n-tile 0..7 of block `nb`), outputs all 128 F32 logits of block `nb` into `sm[128]`.
// `kMul24` selects BOTH the codebook decode and the tile element map (`mul24`: B-fragment map, per-lane single-column
// `fdot2` chain over 8 contiguous k + `mul24_col_reduce`), mirroring `exl3_gemv_mr_kernel<KB, MR, true>` op for op.
template <uint32_t KB, bool kMul24 = false>
__device__ __forceinline__ void exact_dot_block_128(const __half* __restrict__ x_rot,
                                                    const uint32_t* __restrict__ trellis,
                                                    const __half* __restrict__ svh,
                                                    float (&sm)[128],
                                                    uint32_t nb,
                                                    uint32_t K,
                                                    uint32_t N) {
    constexpr uint32_t NW   = 8u * KB;
    const uint32_t     tid  = threadIdx.x;
    const uint32_t     wave = tid >> 5;
    const uint32_t     lane = tid & 31u;
    const uint32_t     nt   = nb * 8u + wave;
    const uint32_t     NTc  = N >> 4;
    const uint32_t     KT   = K >> 4;
    const Mul1Lane     lm   = make_mul1_lane_map<KB>(lane);
    const uint32_t     r0   = tile_lane_k0<kMul24>(lane); // `mul1`: (lane & 3) * 2; `mul24`: 8 * (lane >> 4)
    const uint64_t     tstr = static_cast<uint64_t>(NTc) * NW;
    const uint32_t*    tp   = trellis + static_cast<uint64_t>(nt) * NW;
    const __half*      xk   = x_rot + r0;

    float a0 = 0.0f, a1 = 0.0f;
    uint32_t am0, am1, bm0 = 0u, bm1 = 0u;
    load_tile_words<KB>(tp, lane, am0, am1);
    if (KT > 1u) load_tile_words<KB>(tp + tstr, lane, bm0, bm1);

    auto dot_one = [&](uint32_t m0, uint32_t m1, const __half* xp) __attribute__((always_inline)) {
        __half2 o[4];
        tile_decode_f16<KB, kMul24>(m0, m1, lm, lane, o);
        if constexpr (kMul24) {
            // `mul24` B-fragment map: o[i] = (k r0 + 2i, r0 + 2i + 1 | n = lane & 15) -> ONE column, 8 contiguous k.
            // Same fixed `fdot2` chain as the `mul24` `exl3_dot_one` in `exl3_mul1_simt.hip` (0-bit-diff).
            a0 = fdot2(o[0], *reinterpret_cast<const __half2*>(xp), a0);
            a0 = fdot2(o[1], *reinterpret_cast<const __half2*>(xp + 2u), a0);
            a0 = fdot2(o[2], *reinterpret_cast<const __half2*>(xp + 4u), a0);
            a0 = fdot2(o[3], *reinterpret_cast<const __half2*>(xp + 6u), a0);
        } else {
            const __half2 xl = *reinterpret_cast<const __half2*>(xp);
            const __half2 xh = *reinterpret_cast<const __half2*>(xp + 8u);
            a0 = fdot2(o[0], xl, a0);
            a0 = fdot2(o[1], xh, a0);
            a1 = fdot2(o[2], xl, a1);
            a1 = fdot2(o[3], xh, a1);
        }
    };

    for (uint32_t i = 0u; i < KT; i += 2u) {
        uint32_t nam0 = 0u, nam1 = 0u, nbm0 = 0u, nbm1 = 0u;
        if (i + 2u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 2u) * tstr, lane, nam0, nam1);
        if (i + 3u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 3u) * tstr, lane, nbm0, nbm1);
        dot_one(am0, am1, xk + static_cast<uint64_t>(i) * 16u);
        if (i + 1u < KT) {
            dot_one(bm0, bm1, xk + static_cast<uint64_t>(i + 1u) * 16u);
        }
        am0 = nam0; am1 = nam1;
        bm0 = nbm0; bm1 = nbm1;
    }

    if constexpr (kMul24) {
        mul24_col_reduce(a0, a1, lane); // (lane & 3) == 0 lanes: a0 = column lane >> 2, a1 = column (lane >> 2) + 8
    } else {
        a0 += __shfl_xor(a0, 1, 32);
        a0 += __shfl_xor(a0, 2, 32);
        a1 += __shfl_xor(a1, 1, 32);
        a1 += __shfl_xor(a1, 2, 32);
    }

    if ((lane & 3u) == 0u) {
        sm[wave * 16u + (lane >> 2)]      = a0;
        sm[wave * 16u + (lane >> 2) + 8u] = a1;
    }
    lds_barrier();
    if (wave == 0u) {
        const uint32_t c4 = lane * 4u;
        const float4   sv = ld_f16x4(svh + nb * 128u + c4);
        const float4   p  = *reinterpret_cast<const float4*>(&sm[c4]);
        const float4   h  = had128_sg(p, lane);
        *reinterpret_cast<float4*>(&sm[c4]) = make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w);
    }
    lds_barrier();
}

} // namespace magneto::kernels::exl3_dev
