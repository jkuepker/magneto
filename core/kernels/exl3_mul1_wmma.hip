// kernels/exl3_mul1_wmma.hip — ExLlamaV3 `mul1` (cb == 2) EXL3 FP16-WMMA kernels (gfx1201, wave32).
//
// Fast-math TU (`*_wmma.hip`): prefill / large-batch paths.
//   (a) launch_exl3_reconstruct_had_f16: folds suh[K] + H128_K + trellis + H128_N + svh[N] into row-major
//       FP16 W_eff[K, n_count] (128x128 block tiles in LDS, butterfly H128 along both axes).
//   (b) launch_exl3_reconstruct_f16_fast: plain trellis decode -> row-major FP16 [K, n_count], one 16x16 tile per
//       wave, wave-private LDS transpose, coalesced uint4 stores.
//   (c) launch_exl3_gemm_bm16: fused on-the-fly FP16-WMMA dense projection for M in [1, 64] (no HBM weight
//       reconstruct): H128(x * suh) -> WMMA over trellis tiles decoded in registers -> H128 * svh epilogue.
//   (d) launch_exl3_moe_wmma_forward: GPU-side 2-pass expert bucketing (memset + hist + prefix + scatter,
//       graph-safe fixed grids with early exit, ZERO D2H syncs), grouped FP16-WMMA w13 (kBM = 64: +SiLU*up,
//       +down.suh, +H128_I -> mid_rot) and grouped FP16-WMMA w2 (H128_N * svh * wt -> either F32 atomic
//       accumulation straight into y_out, or deterministic ypair + combine).
//
// Trellis tile (16 k x 16 n) = 8 * K_BITS uint32 words, circular MSB-first bit stream of 256 * K_BITS bits;
// lane l: state j is the 16-bit window ending at bit ((l * 8 + j + 257) * K_BITS) mod (256 * K_BITS):
//   j = 0..3 -> (k = r0, r0+1, r0+8, r0+9), n = l >> 2; j = 4..7 -> same k, n = (l >> 2) + 8; r0 = (l & 3) * 2.
//
// WMMA operand convention (v_wmma_f32_16x16x16_f16, wave32): lane l, fr = l & 15, fk = (l >> 4) * 8:
//   A fragment = A[row = fr][k = fk .. fk+7]  (here: decoded weights, row = n)
//   B fragment = B[k = fk .. fk+7][col = fr]  (here: activations,     col = m)
//   D fragment = D[row = fk + i][col = fr], i = 0..7  (so D lane holds token m = fr, outputs n = fk + i).
//
// Tile ELEMENT MAP (compile-time `M24`; the bit stream / state windows are identical for both codebooks):
//   mul1  (M24 == false, cb 2): the map above, UNCHANGED. The wave transposes its tile through wave-private LDS
//         (`st*[n][k]`) to form the WMMA A fragment.
//   mul24 (M24 == true, cb 3, EXL3-INT8): state j of lane l -> k = 8 * (l >> 4) + j, n = l & 15, i.e. EXACTLY the
//         A-fragment layout above (row n = fr, k = fk .. fk + 7). The lane's 4 decoded half2 ARE its A fragment:
//         0 LDS stores / loads, 0 wave syncs, 0 shuffles per tile (`exl3_m24_a_frag`). Only the row-major
//         reconstruct kernels still stage through LDS (their OUTPUT layout needs the transpose, not the decode).

#include "exl3_mul1_launchers.hpp"
#include "common.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace magneto {
namespace kernels {

namespace {

constexpr float    kExl3InvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
constexpr uint32_t kBM             = 64u;                  // MoE WMMA rows per tile (4 x 16-row WMMA strips)

typedef _Float16 v8f16 __attribute__((ext_vector_type(8)));
typedef float    v8f32 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8f32 exl3_wmma_f16_16x16x16(v8f16 a, v8f16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// LDS-only workgroup barrier (no L0/L1 invalidate).
__device__ __forceinline__ void exl3_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Wave-private LDS ordering: compiler barrier only (LDS ops of one wave execute in order in hardware).
__device__ __forceinline__ void exl3_wave_lds_sync() {
    asm volatile("" ::: "memory");
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_wave_barrier();
#endif
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ uint32_t exl3_funnel_shr(uint32_t hi, uint32_t lo, uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    s &= 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// mul1 decode (bit-exact vs the scalar formula for all 65,536 states)
//   p     = w16 * 0x83DCD12D == v_mul_u32_u24(w16, 0xDCD12D) + (v_mul_u32_u24(w16, 0x83) << 24)
//   hbits = v_sad_u8(p, 0, 0x6400) = 0x6400 + sum of the 4 bytes of p   (byte sum + bias fused in ONE op)
//   val   = fma_f16(half(hbits), half(0x1eee), half(0xc931))
//
// Per-lane bit windows (lane l, state j = 0..7; MSB-first circular stream of 256 * KB bits; window j ends at bit
// (l * 8 + j + 257) * KB mod 256 * KB, i.e. starts at s_j = s_0 + j * KB with s_0 = (e_0 - 16) mod 256 * KB):
//   KB = 8: s_0 = 64 l - 8  -> word q = 2 l - 1 (mod 64), so = 24; span = 24 + 56 + 16 = 96 bits = 3 words
//           (W0, W1, W2) = tile words (2l-1, 2l, 2l+1).  The lane loads the uint2 (2l, 2l+1) = (W1, W2);
//           W0 = W2 of lane l-1 (ONE shuffle; lane 0 wraps to lane 31's word 63).
//   KB = 4: s_0 = 32 l - 12 -> word q = l - 1 (mod 32), so = 20; span = 20 + 28 + 16 = 64 bits = 2 words
//           (W0, W1) = tile words (l-1, l).  The lane loads word l (= W1); W0 = W1 of lane l-1 (ONE shuffle).
//   KB = 5: s_0 = (40 l - 11) mod 1280, so = s_0 & 31 <= 31, span <= 31 + 35 + 16 = 82 bits -> 3 circular words.
// ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t exl3_mul1_hbits(uint32_t w16) {
    const uint32_t lo = __umul24(w16, 0x00DCD12Du);
    const uint32_t hi = __umul24(w16, 0x00000083u);
    const uint32_t p  = lo + (hi << 24);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sad_u8(p, 0u, 0x6400u);
#else
    return 0x6400u + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
}

// Packed pair decode: result.x = decode(wa), result.y = decode(wb).  Precondition: wa, wb <= 0xFFFF.
__device__ __forceinline__ __half2 exl3_mul1_decode2(uint32_t wa, uint32_t wb) {
    const uint32_t bits = exl3_mul1_hbits(wa) | (exl3_mul1_hbits(wb) << 16);
    const __half2  a    = __builtin_bit_cast(__half2, bits);
    const __half2  m    = __builtin_bit_cast(__half2, 0x1eee1eeeu);
    const __half2  c    = __builtin_bit_cast(__half2, 0xc931c931u);
    return __hfma2(a, m, c);
}

// EXL3-INT8 `mul24` (codebook 3u, multiplier 0x00DCD12D): q_u8 = ((byte_sum(w16 * 0x00DCD12D) + 3) >> 2) & 0xFF,
// q_i8 = q_u8 - 128, W = kExl3Mul24Alpha * q_i8 (exact FP32 product of an integer in [-128, 127], RN to FP16).
// Bit-identical to `exl3_dev::mul24_decode2_f16` in `exl3_device.cuh` and to the SIMT `exl3_mul24_decode2`.
[[maybe_unused]] constexpr float kExl3Mul24Alpha = 4.0f * 0.00676727294921875f; // 0.027069091796875f == kW4A8Alpha

__device__ __forceinline__ uint32_t exl3_mul24_q_u8(uint32_t w16) {
    const uint32_t p = __umul24(w16, 0x00DCD12Du);
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t bs = __builtin_amdgcn_sad_u8(p, 0u, 3u);
#else
    const uint32_t bs = 3u + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
    return (bs >> 2) & 0xFFu;
}

__device__ __forceinline__ __half2 exl3_mul24_decode2(uint32_t wa, uint32_t wb) {
    const float fa = kExl3Mul24Alpha * static_cast<float>(static_cast<int32_t>(exl3_mul24_q_u8(wa)) - 128);
    const float fb = kExl3Mul24Alpha * static_cast<float>(static_cast<int32_t>(exl3_mul24_q_u8(wb)) - 128);
    return __halves2half2(__float2half(fa), __float2half(fb));
}

// Codebook dispatch: M24 ? mul24 : mul1.
template <bool M24>
__device__ __forceinline__ __half2 exl3_trellis_decode2(uint32_t wa, uint32_t wb) {
    if constexpr (M24) {
        return exl3_mul24_decode2(wa, wb);
    } else {
        return exl3_mul1_decode2(wa, wb);
    }
}

struct Exl3Mul1Lane {
    uint32_t w[4]; // KB 5: circular indices of the 3 covering words; KB 4/8: w[0] = shuffle source lane (l - 1)
    uint32_t so;   // KB 5: bit offset (0..31, MSB-first) of the first window inside word W0
};

template <uint32_t KB>
__device__ __forceinline__ Exl3Mul1Lane exl3_mul1_lane_map(uint32_t lane) {
    static_assert(KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 4, 5, 6 or 8");
    Exl3Mul1Lane m;
    m.w[0] = 0u;
    m.w[1] = 0u;
    m.w[2] = 0u;
    m.w[3] = 0u;
    m.so   = 0u;
    if constexpr (KB == 8u || KB == 4u) {
        m.w[0] = (lane + 31u) & 31u;
    } else {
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

// Coalesced tile fetch. KB 8: lane holds words (2 lane, 2 lane + 1) as one uint2; KB 4: word `lane`;
// KB 5: words `lane` and `lane + 32` (lanes < 8); KB 6: words `lane` and `lane + 32` (lanes < 16).
template <uint32_t KB>
__device__ __forceinline__ void exl3_load_tile_words(const uint32_t* __restrict__ tp, uint32_t lane,
                                                     uint32_t& m0, uint32_t& m1) {
    static_assert(KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 4, 5, 6 or 8");
    if constexpr (KB == 8u) {
        const uint2 v = *reinterpret_cast<const uint2*>(tp + 2u * lane);
        m0            = v.x;
        m1            = v.y;
    } else {
        m0 = tp[lane];
        if constexpr (KB > 4u) {
            m1 = (lane + 32u < 8u * KB) ? tp[lane + 32u] : 0u;
        } else {
            m1 = 0u;
        }
    }
}

// Decodes this lane's 8 states into 4 packed pairs.
//   mul1:  o[0] = (k r0, r0+1 | n0), o[1] = (k r0+8, r0+9 | n0), o[2], o[3] = same for n0 + 8.
//   mul24: o[i] = (k fk + 2i, fk + 2i + 1 | n = lane & 15), fk = 8 * (lane >> 4) (B-fragment element map).
template <uint32_t KB, bool M24>
__device__ __forceinline__ void exl3_mul1_tile_decode(uint32_t m0, uint32_t m1, const Exl3Mul1Lane& lm,
                                                      __half2 (&o)[4]) {
    static_assert(KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 4, 5, 6 or 8");
    uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
    if constexpr (KB == 8u) {
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m1, static_cast<int>(lm.w[0]), 32));
        const uint32_t W1 = m0;
        const uint32_t W2 = m1;
        // window j starts at bit 24 + 8 j of the 96-bit (W0, W1, W2) stream
        v0 = exl3_funnel_shr(W0, W1, 24u) & 0xFFFFu;
        v1 = W1 >> 16;
        v2 = (W1 >> 8) & 0xFFFFu;
        v3 = W1 & 0xFFFFu;
        v4 = exl3_funnel_shr(W1, W2, 24u) & 0xFFFFu;
        v5 = W2 >> 16;
        v6 = (W2 >> 8) & 0xFFFFu;
        v7 = W2 & 0xFFFFu;
    } else if constexpr (KB == 4u) {
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m0, static_cast<int>(lm.w[0]), 32));
        const uint32_t W1 = m0;
        // window j starts at bit 20 + 4 j of the 64-bit (W0, W1) stream
        v0 = exl3_funnel_shr(W0, W1, 28u) & 0xFFFFu;
        v1 = exl3_funnel_shr(W0, W1, 24u) & 0xFFFFu;
        v2 = exl3_funnel_shr(W0, W1, 20u) & 0xFFFFu;
        v3 = W1 >> 16;
        v4 = (W1 >> 12) & 0xFFFFu;
        v5 = (W1 >> 8) & 0xFFFFu;
        v6 = (W1 >> 4) & 0xFFFFu;
        v7 = W1 & 0xFFFFu;
    } else {
        uint32_t W[3];
#pragma unroll
        for (uint32_t t = 0u; t < 3u; ++t) {
            const uint32_t a = static_cast<uint32_t>(__shfl(m0, static_cast<int>(lm.w[t] & 31u), 32));
            const uint32_t b = static_cast<uint32_t>(__shfl(m1, static_cast<int>(lm.w[t] & 31u), 32));
            W[t]             = (lm.w[t] >= 32u) ? b : a;
        }
        // Left-align the first window at bit 0 of S0 (shift-by-32 free formulation); window j starts at bit KB * j
        // of X = (S0:S1), i.e. window j = (X >> (48 - KB * j)) & 0xFFFF.
        const uint32_t so = lm.so;
        const uint32_t S0 = (W[0] << so) | ((W[1] >> 1) >> (31u - so));
        const uint32_t S1 = (W[1] << so) | ((W[2] >> 1) >> (31u - so));
        if constexpr (KB == 5u) {
            v0 = (S0 >> 16) & 0xFFFFu;
            v1 = (S0 >> 11) & 0xFFFFu;
            v2 = (S0 >> 6) & 0xFFFFu;
            v3 = (S0 >> 1) & 0xFFFFu;
            v4 = exl3_funnel_shr(S0, S1, 28u) & 0xFFFFu;
            v5 = exl3_funnel_shr(S0, S1, 23u) & 0xFFFFu;
            v6 = exl3_funnel_shr(S0, S1, 18u) & 0xFFFFu;
            v7 = (S1 >> 13) & 0xFFFFu;
        } else {
            // KB == 6 (s0 = 48 l - 10 mod 1536, so + 42 + 16 <= 89 < 96): offsets 0, 6, 12, 18, 24, 30, 36, 42.
            v0 = (S0 >> 16) & 0xFFFFu;
            v1 = (S0 >> 10) & 0xFFFFu;
            v2 = (S0 >> 4) & 0xFFFFu;
            v3 = exl3_funnel_shr(S0, S1, 30u) & 0xFFFFu;
            v4 = exl3_funnel_shr(S0, S1, 24u) & 0xFFFFu;
            v5 = exl3_funnel_shr(S0, S1, 18u) & 0xFFFFu;
            v6 = exl3_funnel_shr(S0, S1, 12u) & 0xFFFFu;
            v7 = exl3_funnel_shr(S0, S1, 6u) & 0xFFFFu;
        }
    }
    o[0] = exl3_trellis_decode2<M24>(v0, v1);
    o[1] = exl3_trellis_decode2<M24>(v2, v3);
    o[2] = exl3_trellis_decode2<M24>(v4, v5);
    o[3] = exl3_trellis_decode2<M24>(v6, v7);
}

// mul24 (B-fragment element map): o[i] = (k fk + 2i, fk + 2i + 1 | n = fr) with fr = lane & 15, fk = 8 * (lane >> 4),
// so the lane's 4 decoded pairs, in order, are its WMMA A fragment A[row n = fr][k = fk .. fk + 7] -- the same 8
// FP16 values the mul1 path reads back from its wave-private LDS transpose (`stw[fr][fk .. fk + 7]`), with ZERO LDS.
__device__ __forceinline__ v8f16 exl3_m24_a_frag(const __half2 (&o)[4]) {
    return __builtin_bit_cast(v8f16, make_uint4(__builtin_bit_cast(uint32_t, o[0]), __builtin_bit_cast(uint32_t, o[1]),
                                                __builtin_bit_cast(uint32_t, o[2]), __builtin_bit_cast(uint32_t, o[3])));
}

// ----------------------------------------------------------------------------------------------------------------
// Block-128 Hadamard across one wave (scaled by 1/sqrt(128)); lane l owns elements 4l..4l+3.
// ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float4 exl3_had128_sg(float4 v, uint32_t lane) {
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
    return make_float4(h0 * kExl3InvSqrt128, h1 * kExl3InvSqrt128, h2 * kExl3InvSqrt128, h3 * kExl3InvSqrt128);
}

__device__ __forceinline__ __half exl3_f32_to_half_safe(float v) {
    if (ink_isnan(v)) {
        return __ushort_as_half(static_cast<unsigned short>(0x7E00u));
    }
    const float clamped = (v > 65504.0f) ? 65504.0f : ((v < -65504.0f) ? -65504.0f : v);
    return __float2half_rn(clamped);
}

__device__ __forceinline__ float exl3_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float4 exl3_ld_f16x4(const __half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        return make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(raw.x & 0xFFFFu))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x >> 16))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y & 0xFFFFu))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y >> 16))));
    }
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

__device__ __forceinline__ float4 exl3_ld_bf16x4(const uint16_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        return make_float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
    }
    return make_float4(bf2f(p[0]), bf2f(p[1]), bf2f(p[2]), bf2f(p[3]));
}

__device__ __forceinline__ void exl3_st_f16x4(__half* dst, float4 v) {
    const __half h0 = exl3_f32_to_half_safe(v.x);
    const __half h1 = exl3_f32_to_half_safe(v.y);
    const __half h2 = exl3_f32_to_half_safe(v.z);
    const __half h3 = exl3_f32_to_half_safe(v.w);
    if ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL) {
        const uint32_t p0 = static_cast<uint32_t>(__half_as_ushort(h0)) |
                            (static_cast<uint32_t>(__half_as_ushort(h1)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(__half_as_ushort(h2)) |
                            (static_cast<uint32_t>(__half_as_ushort(h3)) << 16);
        *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    } else {
        dst[0] = h0;
        dst[1] = h1;
        dst[2] = h2;
        dst[3] = h3;
    }
}

__device__ __forceinline__ void exl3_st_f32x4(float* dst, float4 v) {
    if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
        *reinterpret_cast<float4*>(dst) = v;
    } else {
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
}

// BF16 (RNE) x4 store.
__device__ __forceinline__ void exl3_st_bf16x4(uint16_t* dst, float4 v) {
    const uint16_t b0 = f2bf_rne(v.x);
    const uint16_t b1 = f2bf_rne(v.y);
    const uint16_t b2 = f2bf_rne(v.z);
    const uint16_t b3 = f2bf_rne(v.w);
    if ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                                    static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    } else {
        dst[0] = b0;
        dst[1] = b1;
        dst[2] = b2;
        dst[3] = b3;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// (a) Reconstruct W_eff = diag(suh) * H_K * W_trellis * H_N * diag(svh) (kApplyLeftHad = true) or
//     W_rot = W_trellis * H_N * diag(svh) (kApplyLeftHad = false) -> row-major FP16 [K, n_count]
//     grid = (K/128, n_count/128), block = 128 (4 waves). 128x128 FP32 tile in LDS (exactly 64 KiB).
// ----------------------------------------------------------------------------------------------------------------
template <uint32_t KB, bool M24, bool kApplyLeftHad = true>
__global__ __launch_bounds__(128) void exl3_reconstruct_had_kernel(const uint32_t* __restrict__ trellis,
                                                                   const __half* __restrict__ suh,
                                                                   const __half* __restrict__ svh,
                                                                   __half* __restrict__ out, uint32_t K,
                                                                   uint32_t N, uint32_t n_begin,
                                                                   uint32_t n_count) {
    constexpr uint32_t NW  = 8u * KB;
    const uint32_t     kb  = blockIdx.x;
    const uint32_t     nbl = blockIdx.y;
    if (kb >= (K >> 7) || nbl >= (n_count >> 7)) return;
    const uint32_t nb = (n_begin >> 7) + nbl;

    __shared__ __attribute__((aligned(16))) float T[128 * 128];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // 1. Decode the 8 x 8 trellis tiles of this 128 x 128 block into LDS.
    const Exl3Mul1Lane lm = exl3_mul1_lane_map<KB>(lane);
    const uint32_t     r0 = (lane & 3u) * 2u;
    const uint32_t     n0 = lane >> 2;
    for (uint32_t t = wave; t < 64u; t += 4u) {
        const uint32_t ktl = t >> 3;
        const uint32_t ntl = t & 7u;
        const uint32_t kt  = kb * 8u + ktl;
        const uint32_t nt  = nb * 8u + ntl;
        const uint32_t* tp = trellis + (static_cast<uint64_t>(kt) * (N >> 4) + nt) * NW;
        uint32_t        m0, m1;
        exl3_load_tile_words<KB>(tp, lane, m0, m1);
        __half2 o[4];
        exl3_mul1_tile_decode<KB, M24>(m0, m1, lm, o);
        if constexpr (M24) {
            // mul24 B-fragment map: o[i] = (k kq + 2i, kq + 2i + 1 | n = lane & 15), kq = 8 * (lane >> 4).
            (void)r0;
            (void)n0;
            const uint32_t rq = ktl * 16u + (lane >> 4) * 8u;
            const uint32_t cq = ntl * 16u + (lane & 15u);
            T[(rq + 0u) * 128u + cq] = __low2float(o[0]);
            T[(rq + 1u) * 128u + cq] = __high2float(o[0]);
            T[(rq + 2u) * 128u + cq] = __low2float(o[1]);
            T[(rq + 3u) * 128u + cq] = __high2float(o[1]);
            T[(rq + 4u) * 128u + cq] = __low2float(o[2]);
            T[(rq + 5u) * 128u + cq] = __high2float(o[2]);
            T[(rq + 6u) * 128u + cq] = __low2float(o[3]);
            T[(rq + 7u) * 128u + cq] = __high2float(o[3]);
            continue;
        }
        const uint32_t rb = ktl * 16u + r0;
        const uint32_t cb = ntl * 16u + n0;
        T[(rb)*128u + cb]            = __low2float(o[0]);
        T[(rb + 1u) * 128u + cb]     = __high2float(o[0]);
        T[(rb + 8u) * 128u + cb]     = __low2float(o[1]);
        T[(rb + 9u) * 128u + cb]     = __high2float(o[1]);
        T[(rb)*128u + cb + 8u]       = __low2float(o[2]);
        T[(rb + 1u) * 128u + cb + 8u] = __high2float(o[2]);
        T[(rb + 8u) * 128u + cb + 8u] = __low2float(o[3]);
        T[(rb + 9u) * 128u + cb + 8u] = __high2float(o[3]);
    }
    exl3_lds_barrier();

    // 2. H128 (/sqrt(128)) along N for every k-row.
    for (uint32_t r = wave; r < 128u; r += 4u) {
        float4* p = reinterpret_cast<float4*>(&T[r * 128u + lane * 4u]);
        *p        = exl3_had128_sg(*p, lane);
    }
    exl3_lds_barrier();

    if constexpr (kApplyLeftHad) {
        // 3. H128 (/sqrt(128)) along K for every n-column: one wave per column, lane owns k = 4*lane + 0..3
        //    (wave32 shuffle butterfly, 4 floats/lane); then * suh[k] * svh[n], written back in place.
        const float4 su = exl3_ld_f16x4(suh + kb * 128u + lane * 4u);
        for (uint32_t c = wave; c < 128u; c += 4u) {
            const uint32_t i0 = (lane * 4u) * 128u + c;
            const float4   hk = exl3_had128_sg(make_float4(T[i0], T[i0 + 128u], T[i0 + 256u], T[i0 + 384u]), lane);
            const float    sv = __half2float(svh[nb * 128u + c]);
            T[i0]              = (hk.x * su.x) * sv;
            T[i0 + 128u]       = (hk.y * su.y) * sv;
            T[i0 + 256u]       = (hk.z * su.z) * sv;
            T[i0 + 384u]       = (hk.w * su.w) * sv;
        }
        exl3_lds_barrier();
    } else {
        (void)suh;
    }

    // 4. Coalesced row-major FP16 stores.
    const float4 sv4 = kApplyLeftHad ? make_float4(1.0f, 1.0f, 1.0f, 1.0f) : exl3_ld_f16x4(svh + nb * 128u + lane * 4u);
    for (uint32_t r = wave; r < 128u; r += 4u) {
        float4 val = *reinterpret_cast<const float4*>(&T[r * 128u + lane * 4u]);
        if constexpr (!kApplyLeftHad) {
            val.x *= sv4.x;
            val.y *= sv4.y;
            val.z *= sv4.z;
            val.w *= sv4.w;
        }
        exl3_st_f16x4(out + (static_cast<uint64_t>(kb) * 128u + r) * n_count + nbl * 128u + lane * 4u, val);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// (b) Fast plain trellis decode -> row-major FP16 [K, n_count] (no Hadamard / suh / svh).
//     grid = (K/16, ceil(n_count/16/8)), block = 256 (wave = one 16x16 n-tile). LDS: wave-private 16x16 u16 tile
//     (4 KiB total); no block barriers (a wave whose n-tile is out of range simply exits).
//     One wave stores its tile as 16 rows x 2 uint4 = 32 lanes in ONE pass.
// ----------------------------------------------------------------------------------------------------------------
template <uint32_t KB, bool M24>
__global__ __launch_bounds__(256) void exl3_reconstruct_f16_fast_kernel(const uint32_t* __restrict__ trellis,
                                                                        uint16_t* __restrict__ out, uint32_t K,
                                                                        uint32_t N, uint32_t n_begin,
                                                                        uint32_t n_count) {
    constexpr uint32_t NW   = 8u * KB;
    const uint32_t     kt   = blockIdx.x;
    const uint32_t     wave = threadIdx.x >> 5;
    const uint32_t     lane = threadIdx.x & 31u;
    const uint32_t     ntl  = blockIdx.y * 8u + wave;
    if (kt >= (K >> 4)) return;
    if (ntl >= (n_count >> 4)) return;

    __shared__ __attribute__((aligned(16))) uint16_t st[8][16][16]; // [wave][k][n]

    const uint32_t* tp = trellis + (static_cast<uint64_t>(kt) * (N >> 4) + (n_begin >> 4) + ntl) * NW;
    uint32_t        m0, m1;
    exl3_load_tile_words<KB>(tp, lane, m0, m1);
    const Exl3Mul1Lane lm = exl3_mul1_lane_map<KB>(lane);
    __half2            o[4];
    exl3_mul1_tile_decode<KB, M24>(m0, m1, lm, o);

    uint16_t (*t)[16] = st[wave];
    const uint32_t n0 = lane >> 2;
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t u0 = __builtin_bit_cast(uint32_t, o[0]);
    const uint32_t u1 = __builtin_bit_cast(uint32_t, o[1]);
    const uint32_t u2 = __builtin_bit_cast(uint32_t, o[2]);
    const uint32_t u3 = __builtin_bit_cast(uint32_t, o[3]);
    exl3_wave_lds_sync();
    if constexpr (M24) {
        // mul24 B-fragment map: u_i = (k kq + 2i, kq + 2i + 1 | n = lane & 15), kq = 8 * (lane >> 4). The LDS stage stays
        // because the OUTPUT is row-major [k][n] (a lane owns a column strip), same 8 stores / 1 uint4 load as mul1.
        (void)n0;
        (void)r0;
        const uint32_t kq = (lane >> 4) * 8u;
        const uint32_t nq = lane & 15u;
        t[kq + 0u][nq]    = static_cast<uint16_t>(u0 & 0xFFFFu);
        t[kq + 1u][nq]    = static_cast<uint16_t>(u0 >> 16);
        t[kq + 2u][nq]    = static_cast<uint16_t>(u1 & 0xFFFFu);
        t[kq + 3u][nq]    = static_cast<uint16_t>(u1 >> 16);
        t[kq + 4u][nq]    = static_cast<uint16_t>(u2 & 0xFFFFu);
        t[kq + 5u][nq]    = static_cast<uint16_t>(u2 >> 16);
        t[kq + 6u][nq]    = static_cast<uint16_t>(u3 & 0xFFFFu);
        t[kq + 7u][nq]    = static_cast<uint16_t>(u3 >> 16);
    } else {
        t[r0][n0]            = static_cast<uint16_t>(u0 & 0xFFFFu);
        t[r0 + 1u][n0]       = static_cast<uint16_t>(u0 >> 16);
        t[r0 + 8u][n0]       = static_cast<uint16_t>(u1 & 0xFFFFu);
        t[r0 + 9u][n0]       = static_cast<uint16_t>(u1 >> 16);
        t[r0][n0 + 8u]       = static_cast<uint16_t>(u2 & 0xFFFFu);
        t[r0 + 1u][n0 + 8u]  = static_cast<uint16_t>(u2 >> 16);
        t[r0 + 8u][n0 + 8u]  = static_cast<uint16_t>(u3 & 0xFFFFu);
        t[r0 + 9u][n0 + 8u]  = static_cast<uint16_t>(u3 >> 16);
    }
    exl3_wave_lds_sync();

    const uint32_t row  = lane >> 1;
    const uint32_t col8 = (lane & 1u) * 8u;
    const uint4    v    = *reinterpret_cast<const uint4*>(&t[row][col8]);
    *reinterpret_cast<uint4*>(out + (static_cast<uint64_t>(kt) * 16u + row) * n_count + ntl * 16u + col8) = v;
}

// ----------------------------------------------------------------------------------------------------------------
// (c) Fused dense FP16-WMMA: y[M, N] = (H128_N(WMMA(x_rot, W_trellis)) / sqrt(128)) * svh, M <= 64 per launch.
//     grid = (N/128, 1), block = 256 (wave = n-tile of the 128-col block). Zero HBM weight reconstruct.
//     LDS: union { st[8][16][24] u16 (6 KiB) | ep[16][132] f32 (8448 B) }.
// ----------------------------------------------------------------------------------------------------------------
union Exl3GemmShared {
    uint16_t st[8][16][24];
    float    ep[16][132];
};

template <uint32_t KB, uint32_t NM, bool M24>
__global__ __launch_bounds__(256) void exl3_gemm_bm16_kernel(const __half* __restrict__ xr,
                                                             const uint32_t* __restrict__ trellis,
                                                             const __half* __restrict__ svh, void* __restrict__ y,
                                                             uint32_t M, uint32_t K, uint32_t N,
                                                             uint32_t out_is_f32) {
    constexpr uint32_t NW = 8u * KB;
    const uint32_t     nb = blockIdx.x;
    if (nb >= (N >> 7)) return;

    __shared__ __attribute__((aligned(16))) Exl3GemmShared sh;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t KT   = K >> 4;
    const uint32_t NTc  = N >> 4;
    const uint32_t nt   = nb * 8u + wave;

    const Exl3Mul1Lane lm   = exl3_mul1_lane_map<KB>(lane);
    const uint64_t     strd = static_cast<uint64_t>(NTc) * NW;
    const uint32_t*    tp   = trellis + static_cast<uint64_t>(nt) * NW;

    uint32_t d0, d1;
    exl3_load_tile_words<KB>(tp, lane, d0, d1);

    const v8f32 z8   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z8, acc1 = z8, acc2 = z8, acc3 = z8;

    uint16_t (*stw)[24] = sh.st[wave];
    const uint32_t n0   = lane >> 2;
    const uint32_t r0   = (lane & 3u) * 2u;
    const uint32_t fr   = lane & 15u;
    const uint32_t fk   = (lane >> 4) * 8u;

    const bool     ok0 = fr < M;
    const bool     ok1 = (NM > 1u) && (16u + fr < M);
    const bool     ok2 = (NM > 2u) && (32u + fr < M);
    const bool     ok3 = (NM > 3u) && (48u + fr < M);
    const __half*  xp  = xr + fk;
    const uint32_t ro0 = fr * K;
    const uint32_t ro1 = (16u + fr) * K;
    const uint32_t ro2 = (32u + fr) * K;
    const uint32_t ro3 = (48u + fr) * K;
    const uint4    z4  = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t kt = 0u; kt < KT; ++kt) {
        const uint32_t c0 = d0, c1 = d1;
        if (kt + 1u < KT) {
            tp += strd;
            exl3_load_tile_words<KB>(tp, lane, d0, d1);
        }
        const uint32_t k0 = kt * 16u;
        uint4          b0 = z4, b1 = z4, b2 = z4, b3 = z4;
        if (ok0) b0 = *reinterpret_cast<const uint4*>(xp + ro0 + k0);
        if (ok1) b1 = *reinterpret_cast<const uint4*>(xp + ro1 + k0);
        if (ok2) b2 = *reinterpret_cast<const uint4*>(xp + ro2 + k0);
        if (ok3) b3 = *reinterpret_cast<const uint4*>(xp + ro3 + k0);

        __half2 o[4];
        exl3_mul1_tile_decode<KB, M24>(c0, c1, lm, o);
        v8f16 af;
        if constexpr (M24) {
            // mul24: the decoded tile already is the A fragment (row n = fr, k = fk .. fk + 7): 0 LDS, 0 wave syncs.
            (void)stw;
            (void)n0;
            (void)r0;
            af = exl3_m24_a_frag(o);
        } else {
            exl3_wave_lds_sync();
            *reinterpret_cast<__half2*>(&stw[n0][r0])           = o[0];
            *reinterpret_cast<__half2*>(&stw[n0][r0 + 8u])      = o[1];
            *reinterpret_cast<__half2*>(&stw[n0 + 8u][r0])      = o[2];
            *reinterpret_cast<__half2*>(&stw[n0 + 8u][r0 + 8u]) = o[3];
            exl3_wave_lds_sync();
            af = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(&stw[fr][fk]));
            exl3_wave_lds_sync();
        }

        acc0 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b0), acc0);
        if constexpr (NM > 1u) acc1 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b1), acc1);
        if constexpr (NM > 2u) acc2 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b2), acc2);
        if constexpr (NM > 3u) acc3 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b3), acc3);
        (void)b1; // unused for small NM (keeps -Wunused-but-set-variable quiet)
        (void)b2;
        (void)b3;
    }
    (void)acc1;
    (void)acc2;
    (void)acc3;

    // Epilogue: one 16-row strip at a time through ep[16][132].
    const uint32_t nloc = wave * 16u + (lane >> 4) * 8u;
    const uint32_t c4   = lane * 4u;
    const float4   sv   = exl3_ld_f16x4(svh + nb * 128u + c4);
    auto           store_v8 = [](float* dst, v8f32 v) __attribute__((always_inline)) {
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
        dst[4] = v[4]; dst[5] = v[5]; dst[6] = v[6]; dst[7] = v[7];
    };
    auto strip_out = [&](uint32_t strip, v8f32 acc) __attribute__((always_inline)) {
        exl3_lds_barrier(); // st (previous loop / previous strip's ep reads) fully consumed
        store_v8(&sh.ep[fr][nloc], acc);
        exl3_lds_barrier();
        for (uint32_t r = wave; r < 16u; r += 8u) {
            const uint32_t row = strip * 16u + r;
            if (row >= M) break;
            const float4 h = exl3_had128_sg(*reinterpret_cast<const float4*>(&sh.ep[r][c4]), lane);
            const float4 v = make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w);
            const uint64_t o = static_cast<uint64_t>(row) * N + nb * 128u + c4;
            if (out_is_f32 != 0u) {
                exl3_st_f32x4(static_cast<float*>(y) + o, v);
            } else {
                exl3_st_bf16x4(static_cast<uint16_t*>(y) + o, v);
            }
        }
    };
    strip_out(0u, acc0);
    if constexpr (NM > 1u) {
        if (M > 16u) strip_out(1u, acc1);
    }
    if constexpr (NM > 2u) {
        if (M > 32u) strip_out(2u, acc2);
    }
    if constexpr (NM > 3u) {
        if (M > 48u) strip_out(3u, acc3);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// (d) MoE bucketing (graph-safe 2-pass). Pair order inside an expert is arbitrary (atomic cursor); every row's
//     result is independent of its slot, and the non-atomic combine is indexed by pair -> still deterministic.
// ----------------------------------------------------------------------------------------------------------------
// counts[e] += 1 per routed pair (invalid ids ignored; counts pre-zeroed). grid = ceil(P / 256), block = 256.
__global__ __launch_bounds__(256) void exl3_moe_hist_kernel(const int32_t* __restrict__ ids,
                                                            uint32_t* __restrict__ counts, uint32_t E, uint32_t P) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= P) return;
    const int32_t e = ids[i];
    if (e >= 0 && static_cast<uint32_t>(e) < E) atomicAdd(&counts[e], 1u);
}

// off[0..E] (exclusive prefix of counts), toff[0..E] (exclusive prefix of ceil(counts / kBM)), cursor[e] = off[e].
// grid = 1, block = 256.
__global__ __launch_bounds__(256) void exl3_moe_prefix_kernel(const uint32_t* __restrict__ counts,
                                                              uint32_t* __restrict__ off,
                                                              uint32_t* __restrict__ toff,
                                                              uint32_t* __restrict__ cursor, uint32_t E) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_a[8];
    __shared__ uint32_t s_b[8];

    const uint32_t per = (E + 255u) >> 8;
    const uint32_t eb  = tid * per;
    uint32_t       a = 0u, b = 0u;
    for (uint32_t i = 0u; i < per; ++i) {
        const uint32_t e = eb + i;
        if (e < E) {
            const uint32_t c = counts[e];
            a += c;
            b += (c + kBM - 1u) / kBM;
        }
    }
    const uint32_t xa = wave32_excl_scan_u32(a, lane);
    const uint32_t xb = wave32_excl_scan_u32(b, lane);
    const uint32_t ta = static_cast<uint32_t>(__shfl(static_cast<int>(xa + a), 31, 32));
    const uint32_t tb = static_cast<uint32_t>(__shfl(static_cast<int>(xb + b), 31, 32));
    if (lane == 0u) {
        s_a[wave] = ta;
        s_b[wave] = tb;
    }
    exl3_lds_barrier();
    uint32_t ba = 0u, bb = 0u, tota = 0u, totb = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t va = s_a[w];
        const uint32_t vb = s_b[w];
        ba += (w < wave) ? va : 0u;
        bb += (w < wave) ? vb : 0u;
        tota += va;
        totb += vb;
    }
    uint32_t ra = ba + xa;
    uint32_t rb = bb + xb;
    for (uint32_t i = 0u; i < per; ++i) {
        const uint32_t e = eb + i;
        if (e < E) {
            off[e]    = ra;
            toff[e]   = rb;
            cursor[e] = ra;
            const uint32_t c = counts[e];
            ra += c;
            rb += (c + kBM - 1u) / kBM;
        }
    }
    if (tid == 0u) {
        off[E]  = tota;
        toff[E] = totb;
    }
}

// sorted[atomicAdd(&cursor[e], 1)] = pair index. grid = ceil(P / 256), block = 256.
__global__ __launch_bounds__(256) void exl3_moe_scatter_kernel(const int32_t* __restrict__ ids,
                                                               uint32_t* __restrict__ cursor,
                                                               uint32_t* __restrict__ sorted, uint32_t E,
                                                               uint32_t P) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= P) return;
    const int32_t e = ids[i];
    if (e < 0 || static_cast<uint32_t>(e) >= E) return;
    const uint32_t pos = atomicAdd(&cursor[e], 1u);
    sorted[pos]        = i;
}

// Rotated activations in sorted order: xg[s] = H128(x[tok] * gate.suh[e]), xu[s] likewise with up.suh.
// grid = (ceil(K/128/4), P), block = 128.
__global__ __launch_bounds__(128) void exl3_moe_wmma_rot_kernel(const uint16_t* __restrict__ x,
                                                                const int32_t* __restrict__ ids,
                                                                const uint32_t* __restrict__ sorted,
                                                                const uint32_t* __restrict__ off,
                                                                const __half* __restrict__ gsuh,
                                                                const __half* __restrict__ usuh,
                                                                __half* __restrict__ xg, __half* __restrict__ xu,
                                                                uint32_t E, uint32_t K, uint32_t topk) {
    const uint32_t chunk = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (chunk >= (K >> 7)) return;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t c4    = chunk * 128u + lane * 4u;
    const uint32_t total = off[E];
    for (uint32_t s = blockIdx.y; s < total; s += gridDim.y) {
        const uint32_t pair = sorted[s];
        const int32_t  eid  = ids[pair];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue; // never bucketed; defensive
        const uint32_t e  = static_cast<uint32_t>(eid);
        const float4   xv = exl3_ld_bf16x4(x + static_cast<uint64_t>(pair / topk) * K + c4);
        const float4   sg = exl3_ld_f16x4(gsuh + static_cast<uint64_t>(e) * K + c4);
        const float4   su = exl3_ld_f16x4(usuh + static_cast<uint64_t>(e) * K + c4);
        exl3_st_f16x4(xg + static_cast<uint64_t>(s) * K + c4,
                      exl3_had128_sg(make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w), lane));
        exl3_st_f16x4(xu + static_cast<uint64_t>(s) * K + c4,
                      exl3_had128_sg(make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w), lane));
    }
}

// Finds expert + row window of tile `tile` (tile < toff[E]).
__device__ __forceinline__ void exl3_find_tile(const uint32_t* __restrict__ counts,
                                               const uint32_t* __restrict__ off,
                                               const uint32_t* __restrict__ toff, uint32_t E, uint32_t tile,
                                               uint32_t& e, uint32_t& rows, uint32_t& s0) {
    uint32_t lo = 0u, hi = E - 1u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi + 1u) >> 1;
        if (toff[mid] <= tile) lo = mid;
        else hi = mid - 1u;
    }
    e                    = lo;
    const uint32_t row0  = (tile - toff[e]) * kBM;
    const uint32_t cnt   = counts[e];
    rows                 = (cnt - row0 < kBM) ? (cnt - row0) : kBM;
    s0                   = off[e] + row0;
}

struct Exl3WmmaStage {
    uint16_t w[8][2][16][24]; // [wave][mat][n][k (padded)] f16 bit patterns (12 KiB)
};
struct Exl3WmmaEpi {
    float v[2][32][132]; // [mat | row half][row][n (padded)] (33,792 B)
};
union Exl3WmmaShared {
    Exl3WmmaStage st;
    Exl3WmmaEpi   ep;
};
static_assert(sizeof(Exl3WmmaShared) <= 65536u, "LDS per workgroup must be <= 64 KiB");

// Grouped w13: gate+up for one 64-row expert tile x one 128-col intermediate block.
// grid = (tiles, I/128), block = 256 (wave = n-tile of the 128-col block).
template <uint32_t KBG, uint32_t KBU, bool M24>
__global__ __launch_bounds__(256) void exl3_moe_wmma_w13_kernel(
    const __half* __restrict__ xg, const __half* __restrict__ xu, const uint32_t* __restrict__ tg,
    const uint32_t* __restrict__ tu, const __half* __restrict__ svg, const __half* __restrict__ svu,
    const __half* __restrict__ dsuh, const uint32_t* __restrict__ counts, const uint32_t* __restrict__ off,
    const uint32_t* __restrict__ toff, __half* __restrict__ mid, uint32_t E, uint32_t K, uint32_t I) {
    const uint32_t tile = blockIdx.x;
    const uint32_t nb   = blockIdx.y;
    if (tile >= toff[E]) return;
    if (nb >= (I >> 7)) return;
    uint32_t e, rows, s0;
    exl3_find_tile(counts, off, toff, E, tile, e, rows, s0);

    __shared__ __attribute__((aligned(16))) Exl3WmmaShared sh;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t KT   = K >> 4;
    const uint32_t NTc  = I >> 4;
    const uint32_t nt   = nb * 8u + wave;

    const Exl3Mul1Lane lmg  = exl3_mul1_lane_map<KBG>(lane);
    const Exl3Mul1Lane lmu  = exl3_mul1_lane_map<KBU>(lane);
    const uint64_t     strg = static_cast<uint64_t>(NTc) * (8u * KBG);
    const uint64_t     stru = static_cast<uint64_t>(NTc) * (8u * KBU);
    const uint32_t*    pg   = tg + static_cast<uint64_t>(e) * KT * NTc * (8u * KBG) + static_cast<uint64_t>(nt) * (8u * KBG);
    const uint32_t*    pu   = tu + static_cast<uint64_t>(e) * KT * NTc * (8u * KBU) + static_cast<uint64_t>(nt) * (8u * KBU);

    uint32_t g0, g1, u0, u1;
    exl3_load_tile_words<KBG>(pg, lane, g0, g1);
    exl3_load_tile_words<KBU>(pu, lane, u0, u1);

    const v8f32 z8  = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       ag0 = z8, ag1 = z8, ag2 = z8, ag3 = z8;
    v8f32       au0 = z8, au1 = z8, au2 = z8, au3 = z8;

    uint16_t (*stg)[24] = sh.st.w[wave][0];
    uint16_t (*stu)[24] = sh.st.w[wave][1];
    const uint32_t n0 = lane >> 2;
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t fr = lane & 15u;
    const uint32_t fk = (lane >> 4) * 8u;

    // Block-uniform strip activity (rows <= 16 -> strip 0 only, ...); per-lane row validity for the X loads.
    const bool a1  = rows > 16u;
    const bool a2  = rows > 32u;
    const bool a3  = rows > 48u;
    const bool ok0 = fr < rows;
    const bool ok1 = 16u + fr < rows;
    const bool ok2 = 32u + fr < rows;
    const bool ok3 = 48u + fr < rows;
    const __half*  xgp = xg + static_cast<uint64_t>(s0) * K + fk;
    const __half*  xup = xu + static_cast<uint64_t>(s0) * K + fk;
    const uint32_t ro0 = fr * K;
    const uint32_t ro1 = (16u + fr) * K;
    const uint32_t ro2 = (32u + fr) * K;
    const uint32_t ro3 = (48u + fr) * K;
    const uint4    z4  = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t kt = 0u; kt < KT; ++kt) {
        const uint32_t cg0 = g0, cg1 = g1, cu0 = u0, cu1 = u1;
        if (kt + 1u < KT) {
            pg += strg;
            pu += stru;
            exl3_load_tile_words<KBG>(pg, lane, g0, g1);
            exl3_load_tile_words<KBU>(pu, lane, u0, u1);
        }
        const uint32_t k0  = kt * 16u;
        uint4          bg0 = z4, bg1 = z4, bg2 = z4, bg3 = z4;
        uint4          bu0 = z4, bu1 = z4, bu2 = z4, bu3 = z4;
        if (ok0) {
            bg0 = *reinterpret_cast<const uint4*>(xgp + ro0 + k0);
            bu0 = *reinterpret_cast<const uint4*>(xup + ro0 + k0);
        }
        if (ok1) {
            bg1 = *reinterpret_cast<const uint4*>(xgp + ro1 + k0);
            bu1 = *reinterpret_cast<const uint4*>(xup + ro1 + k0);
        }
        if (ok2) {
            bg2 = *reinterpret_cast<const uint4*>(xgp + ro2 + k0);
            bu2 = *reinterpret_cast<const uint4*>(xup + ro2 + k0);
        }
        if (ok3) {
            bg3 = *reinterpret_cast<const uint4*>(xgp + ro3 + k0);
            bu3 = *reinterpret_cast<const uint4*>(xup + ro3 + k0);
        }

        __half2 og[4], ou[4];
        exl3_mul1_tile_decode<KBG, M24>(cg0, cg1, lmg, og);
        exl3_mul1_tile_decode<KBU, M24>(cu0, cu1, lmu, ou);
        v8f16 afg, afu;
        if constexpr (M24) {
            // mul24: the decoded gate / up tiles already are the A fragments (row n = fr, k = fk .. fk + 7): 0 LDS.
            (void)stg;
            (void)stu;
            (void)n0;
            (void)r0;
            afg = exl3_m24_a_frag(og);
            afu = exl3_m24_a_frag(ou);
        } else {
            exl3_wave_lds_sync();
            *reinterpret_cast<__half2*>(&stg[n0][r0])           = og[0];
            *reinterpret_cast<__half2*>(&stg[n0][r0 + 8u])      = og[1];
            *reinterpret_cast<__half2*>(&stg[n0 + 8u][r0])      = og[2];
            *reinterpret_cast<__half2*>(&stg[n0 + 8u][r0 + 8u]) = og[3];
            *reinterpret_cast<__half2*>(&stu[n0][r0])           = ou[0];
            *reinterpret_cast<__half2*>(&stu[n0][r0 + 8u])      = ou[1];
            *reinterpret_cast<__half2*>(&stu[n0 + 8u][r0])      = ou[2];
            *reinterpret_cast<__half2*>(&stu[n0 + 8u][r0 + 8u]) = ou[3];
            exl3_wave_lds_sync();
            afg = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(&stg[fr][fk]));
            afu = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(&stu[fr][fk]));
            exl3_wave_lds_sync();
        }

        ag0 = exl3_wmma_f16_16x16x16(afg, __builtin_bit_cast(v8f16, bg0), ag0);
        au0 = exl3_wmma_f16_16x16x16(afu, __builtin_bit_cast(v8f16, bu0), au0);
        if (a1) {
            ag1 = exl3_wmma_f16_16x16x16(afg, __builtin_bit_cast(v8f16, bg1), ag1);
            au1 = exl3_wmma_f16_16x16x16(afu, __builtin_bit_cast(v8f16, bu1), au1);
        }
        if (a2) {
            ag2 = exl3_wmma_f16_16x16x16(afg, __builtin_bit_cast(v8f16, bg2), ag2);
            au2 = exl3_wmma_f16_16x16x16(afu, __builtin_bit_cast(v8f16, bu2), au2);
        }
        if (a3) {
            ag3 = exl3_wmma_f16_16x16x16(afg, __builtin_bit_cast(v8f16, bg3), ag3);
            au3 = exl3_wmma_f16_16x16x16(afu, __builtin_bit_cast(v8f16, bu3), au3);
        }
    }

    // Epilogue: 32 rows per pass (two WMMA strips per matrix) through ep.v[2][32][132] (33,792 B).
    const uint32_t nloc = wave * 16u + (lane >> 4) * 8u;
    const uint32_t c4   = lane * 4u;
    const uint64_t eo   = static_cast<uint64_t>(e) * I + nb * 128u + c4;
    const float4   sg   = exl3_ld_f16x4(svg + eo);
    const float4   su   = exl3_ld_f16x4(svu + eo);
    const float4   sd   = exl3_ld_f16x4(dsuh + eo);
    auto store_v8 = [](float* dst, v8f32 v) __attribute__((always_inline)) {
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
        dst[4] = v[4]; dst[5] = v[5]; dst[6] = v[6]; dst[7] = v[7];
    };
    auto epi_pass = [&](uint32_t half_idx, v8f32 gA, v8f32 gB, v8f32 uA, v8f32 uB) __attribute__((always_inline)) {
        exl3_lds_barrier(); // previous readers of sh (st during the loop / ep of the previous pass) are done
        store_v8(&sh.ep.v[0][fr][nloc], gA);
        store_v8(&sh.ep.v[0][16u + fr][nloc], gB);
        store_v8(&sh.ep.v[1][fr][nloc], uA);
        store_v8(&sh.ep.v[1][16u + fr][nloc], uB);
        exl3_lds_barrier();
        for (uint32_t r = wave; r < 32u; r += 8u) {
            const uint32_t grow = half_idx * 32u + r;
            if (grow >= rows) break;
            const float4 hg  = exl3_had128_sg(*reinterpret_cast<const float4*>(&sh.ep.v[0][r][c4]), lane);
            const float4 hu  = exl3_had128_sg(*reinterpret_cast<const float4*>(&sh.ep.v[1][r][c4]), lane);
            const float4 act = make_float4(exl3_silu(hg.x * sg.x) * (hu.x * su.x) * sd.x,
                                           exl3_silu(hg.y * sg.y) * (hu.y * su.y) * sd.y,
                                           exl3_silu(hg.z * sg.z) * (hu.z * su.z) * sd.z,
                                           exl3_silu(hg.w * sg.w) * (hu.w * su.w) * sd.w);
            exl3_st_f16x4(mid + static_cast<uint64_t>(s0 + grow) * I + nb * 128u + c4, exl3_had128_sg(act, lane));
        }
    };
    epi_pass(0u, ag0, ag1, au0, au1);
    if (a2) epi_pass(1u, ag2, ag3, au2, au3);
}

// Grouped w2: z = H128_N(WMMA(mid_rot, W_down)) * svh * wt.
//   ATOMIC_W2: F32 atomicAdd straight into y[token, :] (y pre-zeroed);  else: y_pair[pair, :] (deterministic).
// grid = (tiles, N/128), block = 256.
template <uint32_t KB, bool ATOMIC_W2, bool M24>
__global__ __launch_bounds__(256) void exl3_moe_wmma_w2_kernel(
    const __half* __restrict__ mid, const uint32_t* __restrict__ td, const __half* __restrict__ svd,
    const float* __restrict__ wts, const uint32_t* __restrict__ sorted, const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ off, const uint32_t* __restrict__ toff, float* __restrict__ out, uint32_t E,
    uint32_t I, uint32_t N, uint32_t topk) {
    const uint32_t tile = blockIdx.x;
    const uint32_t nb   = blockIdx.y;
    if (tile >= toff[E]) return;
    if (nb >= (N >> 7)) return;
    uint32_t e, rows, s0;
    exl3_find_tile(counts, off, toff, E, tile, e, rows, s0);

    __shared__ __attribute__((aligned(16))) Exl3WmmaShared sh;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t KT   = I >> 4;
    const uint32_t NTc  = N >> 4;
    const uint32_t nt   = nb * 8u + wave;

    const Exl3Mul1Lane lm   = exl3_mul1_lane_map<KB>(lane);
    const uint64_t     strd = static_cast<uint64_t>(NTc) * (8u * KB);
    const uint32_t*    pd   = td + static_cast<uint64_t>(e) * KT * NTc * (8u * KB) + static_cast<uint64_t>(nt) * (8u * KB);

    uint32_t d0, d1;
    exl3_load_tile_words<KB>(pd, lane, d0, d1);

    const v8f32 z8   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z8, acc1 = z8, acc2 = z8, acc3 = z8;

    uint16_t (*stg)[24] = sh.st.w[wave][0];
    const uint32_t n0 = lane >> 2;
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t fr = lane & 15u;
    const uint32_t fk = (lane >> 4) * 8u;

    const bool     a1  = rows > 16u;
    const bool     a2  = rows > 32u;
    const bool     a3  = rows > 48u;
    const bool     ok0 = fr < rows;
    const bool     ok1 = 16u + fr < rows;
    const bool     ok2 = 32u + fr < rows;
    const bool     ok3 = 48u + fr < rows;
    const __half*  xp  = mid + static_cast<uint64_t>(s0) * I + fk;
    const uint32_t ro0 = fr * I;
    const uint32_t ro1 = (16u + fr) * I;
    const uint32_t ro2 = (32u + fr) * I;
    const uint32_t ro3 = (48u + fr) * I;
    const uint4    z4  = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t kt = 0u; kt < KT; ++kt) {
        const uint32_t c0 = d0, c1 = d1;
        if (kt + 1u < KT) {
            pd += strd;
            exl3_load_tile_words<KB>(pd, lane, d0, d1);
        }
        const uint32_t k0 = kt * 16u;
        uint4          b0 = z4, b1 = z4, b2 = z4, b3 = z4;
        if (ok0) b0 = *reinterpret_cast<const uint4*>(xp + ro0 + k0);
        if (ok1) b1 = *reinterpret_cast<const uint4*>(xp + ro1 + k0);
        if (ok2) b2 = *reinterpret_cast<const uint4*>(xp + ro2 + k0);
        if (ok3) b3 = *reinterpret_cast<const uint4*>(xp + ro3 + k0);
        __half2 o[4];
        exl3_mul1_tile_decode<KB, M24>(c0, c1, lm, o);
        v8f16 af;
        if constexpr (M24) {
            // mul24: the decoded tile already is the A fragment (row n = fr, k = fk .. fk + 7): 0 LDS, 0 wave syncs.
            (void)stg;
            (void)n0;
            (void)r0;
            af = exl3_m24_a_frag(o);
        } else {
            exl3_wave_lds_sync();
            *reinterpret_cast<__half2*>(&stg[n0][r0])           = o[0];
            *reinterpret_cast<__half2*>(&stg[n0][r0 + 8u])      = o[1];
            *reinterpret_cast<__half2*>(&stg[n0 + 8u][r0])      = o[2];
            *reinterpret_cast<__half2*>(&stg[n0 + 8u][r0 + 8u]) = o[3];
            exl3_wave_lds_sync();
            af = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(&stg[fr][fk]));
            exl3_wave_lds_sync();
        }
        acc0 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b0), acc0);
        if (a1) acc1 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b1), acc1);
        if (a2) acc2 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b2), acc2);
        if (a3) acc3 = exl3_wmma_f16_16x16x16(af, __builtin_bit_cast(v8f16, b3), acc3);
    }
    exl3_lds_barrier(); // all waves done with sh.st before it is reused as sh.ep

    {
        // 64 rows in one pass: rows 0..31 -> ep.v[0], rows 32..63 -> ep.v[1].
        const uint32_t nloc = wave * 16u + (lane >> 4) * 8u;
        auto store_v8 = [](float* dst, v8f32 v) __attribute__((always_inline)) {
            dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
            dst[4] = v[4]; dst[5] = v[5]; dst[6] = v[6]; dst[7] = v[7];
        };
        store_v8(&sh.ep.v[0][fr][nloc], acc0);
        store_v8(&sh.ep.v[0][16u + fr][nloc], acc1);
        store_v8(&sh.ep.v[1][fr][nloc], acc2);
        store_v8(&sh.ep.v[1][16u + fr][nloc], acc3);
    }
    exl3_lds_barrier();

    const uint32_t c4 = lane * 4u;
    const float4   sv = exl3_ld_f16x4(svd + static_cast<uint64_t>(e) * N + nb * 128u + c4);
    for (uint32_t r = wave; r < kBM; r += 8u) {
        if (r >= rows) break;
        const uint32_t pair = sorted[s0 + r];
        const float    wt   = wts[pair];
        const float4   h    = exl3_had128_sg(*reinterpret_cast<const float4*>(&sh.ep.v[r >> 5][r & 31u][c4]), lane);
        const float4   z    = make_float4((h.x * sv.x) * wt, (h.y * sv.y) * wt, (h.z * sv.z) * wt, (h.w * sv.w) * wt);
        if constexpr (ATOMIC_W2) {
            const uint32_t tok = pair / topk;
            float*         dst = out + static_cast<uint64_t>(tok) * N + nb * 128u + c4;
            atomicAdd(dst + 0, z.x);
            atomicAdd(dst + 1, z.y);
            atomicAdd(dst + 2, z.z);
            atomicAdd(dst + 3, z.w);
        } else {
            exl3_st_f32x4(out + static_cast<uint64_t>(pair) * N + nb * 128u + c4, z);
        }
    }
}

// Deterministic combine over t = 0..topk-1 (invalid experts skipped), 4 columns per thread.
// grid = (ceil(N / 1024), M), block = 256.
__global__ __launch_bounds__(256) void exl3_moe_wmma_combine_kernel(const float* __restrict__ ypair,
                                                                    const int32_t* __restrict__ ids, void* y,
                                                                    uint32_t E, uint32_t M, uint32_t N,
                                                                    uint32_t topk, uint32_t out_is_f32) {
    const uint32_t c = (blockIdx.x * 256u + threadIdx.x) * 4u;
    if (c >= N) return;
    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t t = 0u; t < topk; ++t) {
            const uint64_t pair = static_cast<uint64_t>(m) * topk + t;
            const int32_t  eid  = ids[pair];
            if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                const float4 v = *reinterpret_cast<const float4*>(ypair + pair * N + c);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
        }
        const uint64_t o = static_cast<uint64_t>(m) * N + c;
        if (out_is_f32 != 0u) {
            exl3_st_f32x4(static_cast<float*>(y) + o, acc);
        } else {
            exl3_st_bf16x4(static_cast<uint16_t*>(y) + o, acc);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// (e) FP8 dense prefill kernels (RDNA 4 FP8 WMMA via hipBLASLt).
// ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float4 exl3_wmma_ld_f32x4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ uint32_t exl3_wmma_pack4_fp8(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk    = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0u, false);
    pk             = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return pk;
#else
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    return 0u;
#endif
}

// Dynamic per-row quant BF16 [M, K] -> optional suh * H128_K -> FP8 E4M3 [M, K] + F32 scale[M].
// grid = (M, 1, 1), block = 256 (8 waves). Dynamic LDS holds rotated row floats when K <= 8192.
template <bool APPLY_HAD>
__global__ __launch_bounds__(256) void exl3_had_quant_fp8_kernel(const uint16_t* __restrict__ x_bf16,
                                                                 const __half* __restrict__ suh,
                                                                 uint8_t* __restrict__ out_fp8,
                                                                 float* __restrict__ out_scale_f32, uint32_t M,
                                                                 uint32_t K, uint32_t cache_in_lds) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    extern __shared__ float s_dyn[];
    float*                  s_max = s_dyn;        // [8] per-wave max + final scalar at s_max[0]
    float*                  s_row = s_dyn + 16u;  // 64-byte aligned cached row buffer when cache_in_lds != 0

    const uint32_t  tid  = threadIdx.x;
    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint16_t* xr   = x_bf16 + static_cast<uint64_t>(m) * K;
    uint8_t*        yr   = out_fp8 + static_cast<uint64_t>(m) * K;

    float local_max = 0.0f;
    if constexpr (APPLY_HAD) {
        const uint32_t num_kb = K >> 7;
        for (uint32_t kb = wave; kb < num_kb; kb += 8u) {
            const uint32_t c  = kb * 128u + lane * 4u;
            const float4   x4 = exl3_ld_bf16x4(xr + c);
            const float4   s4 = exl3_ld_f16x4(suh + c);
            const float4   h  = exl3_had128_sg(make_float4(x4.x * s4.x, x4.y * s4.y, x4.z * s4.z, x4.w * s4.w), lane);
            if (cache_in_lds != 0u) {
                *reinterpret_cast<float4*>(s_row + c) = h;
            }
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w))));
        }
    } else {
        (void)suh;
        for (uint32_t c = tid * 4u; c < K; c += 1024u) {
            const float4 x4 = exl3_ld_bf16x4(xr + c);
            if (cache_in_lds != 0u) {
                *reinterpret_cast<float4*>(s_row + c) = x4;
            }
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(x4.x), fabsf(x4.y)), fmaxf(fabsf(x4.z), fabsf(x4.w))));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    if (lane == 0u) s_max[wave] = local_max;
    exl3_lds_barrier();

    if (tid == 0u) {
        float row_max = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            row_max = fmaxf(row_max, s_max[w]);
        }
        const float scale = (row_max > 1e-12f) ? (row_max * (1.0f / 448.0f)) : 1.0f;
        out_scale_f32[m]  = scale;
        s_max[0]          = (row_max > 1e-12f) ? (448.0f / row_max) : 1.0f;
    }
    exl3_lds_barrier();

    const float inv_scale = s_max[0];
    if (cache_in_lds != 0u) {
        for (uint32_t c = tid * 4u; c < K; c += 1024u) {
            const float4 v = *reinterpret_cast<const float4*>(s_row + c);
            *reinterpret_cast<uint32_t*>(yr + c) =
                exl3_wmma_pack4_fp8(v.x * inv_scale, v.y * inv_scale, v.z * inv_scale, v.w * inv_scale);
        }
    } else if constexpr (APPLY_HAD) {
        const uint32_t num_kb = K >> 7;
        for (uint32_t kb = wave; kb < num_kb; kb += 8u) {
            const uint32_t c  = kb * 128u + lane * 4u;
            const float4   x4 = exl3_ld_bf16x4(xr + c);
            const float4   s4 = exl3_ld_f16x4(suh + c);
            const float4   h  = exl3_had128_sg(make_float4(x4.x * s4.x, x4.y * s4.y, x4.z * s4.z, x4.w * s4.w), lane);
            *reinterpret_cast<uint32_t*>(yr + c) =
                exl3_wmma_pack4_fp8(h.x * inv_scale, h.y * inv_scale, h.z * inv_scale, h.w * inv_scale);
        }
    } else {
        for (uint32_t c = tid * 4u; c < K; c += 1024u) {
            const float4 v = exl3_ld_bf16x4(xr + c);
            *reinterpret_cast<uint32_t*>(yr + c) =
                exl3_wmma_pack4_fp8(v.x * inv_scale, v.y * inv_scale, v.z * inv_scale, v.w * inv_scale);
        }
    }
}

// Fast plain trellis decode -> row-major FP8 E4M3 [n_count, K] for hipBLASLt trans_b=true B=[N, K], with per-column
// (per output n) scale w_scale[n] = amax_k|W[k, n]| / 448 (1 if amax == 0); stored FP8 = W / w_scale.
// Two passes over the same grid (decode is ALU-light):
//   PASS1 = true : decode only; per-column amax -> atomicMax on positive float bits in amax_bits[n_count].
//   PASS1 = false: decode, quantize with 448 / amax, write FP8; kbl == 0 blocks also publish w_scale[n].
// grid = (n_count / 16, ceil(K / 128)), block = 256 (8 waves = up to 8 K-tiles of 16 for one 16-row N-tile).
// LDS: sb[16][128] uint8_t (2 KiB, pass 2 only). Coalesced 128B global stores along K.
template <uint32_t KB, bool PASS1, bool M24>
__global__ __launch_bounds__(256) void exl3_reconstruct_fp8_tn_kernel(const uint32_t* __restrict__ trellis,
                                                                        uint8_t* __restrict__ out,
                                                                        uint32_t* __restrict__ amax_bits,
                                                                        float* __restrict__ w_scale, uint32_t K,
                                                                        uint32_t N, uint32_t n_begin,
                                                                        uint32_t n_count) {
    constexpr uint32_t NW   = 8u * KB;
    const uint32_t     ntl  = blockIdx.x;
    const uint32_t     kbl  = blockIdx.y;
    const uint32_t     wave = threadIdx.x >> 5;
    const uint32_t     lane = threadIdx.x & 31u;
    if (ntl >= (n_count >> 4)) return;
    const uint32_t kt0 = kbl * 8u;
    const uint32_t kt  = kt0 + wave;
    if (kt0 >= (K >> 4)) return;

    const uint32_t n0 = lane >> 2;

    if constexpr (!PASS1) {
        if (kbl == 0u && threadIdx.x < 16u) {
            const float am = __uint_as_float(amax_bits[ntl * 16u + threadIdx.x]);
            w_scale[ntl * 16u + threadIdx.x] = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
        }
    }
    __shared__ __attribute__((aligned(16))) uint8_t sb[PASS1 ? 1 : 16][128];

    if (kt < (K >> 4)) {
        const uint32_t* tp = trellis + (static_cast<uint64_t>(kt) * (N >> 4) + (n_begin >> 4) + ntl) * NW;
        uint32_t        m0, m1;
        exl3_load_tile_words<KB>(tp, lane, m0, m1);
        const Exl3Mul1Lane lm = exl3_mul1_lane_map<KB>(lane);
        __half2            o[4];
        exl3_mul1_tile_decode<KB, M24>(m0, m1, lm, o);

        const float v0 = __half2float(__low2half(o[0])), v1 = __half2float(__high2half(o[0]));
        const float v2 = __half2float(__low2half(o[1])), v3 = __half2float(__high2half(o[1]));
        const float v4 = __half2float(__low2half(o[2])), v5 = __half2float(__high2half(o[2]));
        const float v6 = __half2float(__low2half(o[3])), v7 = __half2float(__high2half(o[3]));

        if constexpr (M24) {
            // mul24 B-fragment map: v0..v7 = k kq .. kq + 7 (kq = 8 * (lane >> 4)) of ONE column nq = lane & 15, i.e. 8
            // CONTIGUOUS bytes of output row nq -- already the [n][k] layout of this kernel (no quad regrouping).
            (void)n0;
            const uint32_t nq = lane & 15u;
            if constexpr (PASS1) {
                float a = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                a       = fmaxf(a, __shfl_xor(a, 16)); // the other k-half of the same column
                if (lane < 16u) atomicMax(&amax_bits[ntl * 16u + nq], __float_as_uint(a));
            } else {
                const float    am   = __uint_as_float(amax_bits[ntl * 16u + nq]);
                const float    iq   = (am > 0.0f) ? (448.0f / am) : 1.0f;
                const uint32_t kq   = wave * 16u + (lane >> 4) * 8u;
                const uint32_t pk_a = exl3_wmma_pack4_fp8(v0 * iq, v1 * iq, v2 * iq, v3 * iq);
                const uint32_t pk_b = exl3_wmma_pack4_fp8(v4 * iq, v5 * iq, v6 * iq, v7 * iq);
                *reinterpret_cast<uint32_t*>(&sb[nq][kq])      = pk_a;
                *reinterpret_cast<uint32_t*>(&sb[nq][kq + 4u]) = pk_b;
            }
        } else if constexpr (PASS1) {
            // Lanes sharing (lane >> 2) cover the same two columns (n0, n0 + 8) over different k rows.
            float a_lo = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            float a_hi = fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)));
            a_lo = fmaxf(a_lo, __shfl_xor(a_lo, 1));
            a_hi = fmaxf(a_hi, __shfl_xor(a_hi, 1));
            a_lo = fmaxf(a_lo, __shfl_xor(a_lo, 2));
            a_hi = fmaxf(a_hi, __shfl_xor(a_hi, 2));
            if ((lane & 3u) == 0u) {
                atomicMax(&amax_bits[ntl * 16u + n0], __float_as_uint(a_lo));
                atomicMax(&amax_bits[ntl * 16u + n0 + 8u], __float_as_uint(a_hi));
            }
        } else {
            const float    am_lo = __uint_as_float(amax_bits[ntl * 16u + n0]);
            const float    am_hi = __uint_as_float(amax_bits[ntl * 16u + n0 + 8u]);
            const float    i_lo  = (am_lo > 0.0f) ? (448.0f / am_lo) : 1.0f;
            const float    i_hi  = (am_hi > 0.0f) ? (448.0f / am_hi) : 1.0f;
            const uint32_t r0    = (lane & 3u) * 2u;
            const uint32_t kcol  = wave * 16u;

            const uint32_t pk_lo = exl3_wmma_pack4_fp8(v0 * i_lo, v1 * i_lo, v2 * i_lo, v3 * i_lo);
            const uint32_t pk_hi = exl3_wmma_pack4_fp8(v4 * i_hi, v5 * i_hi, v6 * i_hi, v7 * i_hi);
            *reinterpret_cast<uint16_t*>(&sb[n0][kcol + r0])           = static_cast<uint16_t>(pk_lo & 0xFFFFu);
            *reinterpret_cast<uint16_t*>(&sb[n0][kcol + r0 + 8u])      = static_cast<uint16_t>(pk_lo >> 16);
            *reinterpret_cast<uint16_t*>(&sb[n0 + 8u][kcol + r0])      = static_cast<uint16_t>(pk_hi & 0xFFFFu);
            *reinterpret_cast<uint16_t*>(&sb[n0 + 8u][kcol + r0 + 8u]) = static_cast<uint16_t>(pk_hi >> 16);
        }
    }
    if constexpr (!PASS1) {
        exl3_lds_barrier();

        const uint32_t k_rem = K - kt0 * 16u;
        const uint32_t k_lim = (k_rem < 128u) ? k_rem : 128u;
        const uint32_t k_off = lane * 4u;
        if (k_off >= k_lim) return;

        const uint64_t row_base = static_cast<uint64_t>(ntl * 16u + wave * 2u) * K + kt0 * 16u + k_off;
        *reinterpret_cast<uint32_t*>(out + row_base)     = *reinterpret_cast<const uint32_t*>(&sb[wave * 2u][k_off]);
        *reinterpret_cast<uint32_t*>(out + row_base + K) = *reinterpret_cast<const uint32_t*>(&sb[wave * 2u + 1u][k_off]);
    }
}

// In-place post-GEMM epilogue on C[M, N] F32: C = H128_N(C * a_scale[m] * w_scale[n]) * svh[n] (w_scale optional).
// grid = (N / 128, ceil(M / 8)), block = 256 (8 waves = 8 rows).
__global__ __launch_bounds__(256) void exl3_had128_out_f32_scaled_inplace_kernel(
    float* __restrict__ c_f32, const float* __restrict__ a_scale_f32, const __half* __restrict__ svh,
    const float* __restrict__ w_scale_f32, uint32_t M, uint32_t N, uint32_t ldc) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (nb >= (N >> 7)) return;

    const uint32_t c0 = nb * 128u + lane * 4u;
    const float4   sv = svh ? exl3_ld_f16x4(svh + c0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    // Per-column FP8 weight scale: must be applied BEFORE the N-axis Hadamard.
    const float4 ws = w_scale_f32 ? *reinterpret_cast<const float4*>(w_scale_f32 + c0)
                                  : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    for (uint32_t m = blockIdx.y * 8u + wave; m < M; m += gridDim.y * 8u) {
        const float  sc = a_scale_f32 ? a_scale_f32[m] : 1.0f;
        float*       p  = c_f32 + static_cast<uint64_t>(m) * ldc + c0;
        const float4 v  = exl3_wmma_ld_f32x4(p);
        const float4 h  = exl3_had128_sg(make_float4(v.x * sc * ws.x, v.y * sc * ws.y, v.z * sc * ws.z, v.w * sc * ws.w), lane);
        exl3_st_f32x4(p,make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
    }
}

// In-place post-GEMM epilogue on C[M, N] BF16: C = H128_N(C) * svh[n] (when hipBLASLt already applied a_scale).
__global__ __launch_bounds__(256) void exl3_had128_out_bf16_inplace_kernel(uint16_t* __restrict__ c_bf16,
                                                                           const __half* __restrict__ svh, uint32_t M,
                                                                           uint32_t N) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (nb >= (N >> 7)) return;

    const uint32_t c0 = nb * 128u + lane * 4u;
    const float4   sv = svh ? exl3_ld_f16x4(svh + c0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    for (uint32_t m = blockIdx.y * 8u + wave; m < M; m += gridDim.y * 8u) {
        uint16_t*    p = c_bf16 + static_cast<uint64_t>(m) * N + c0;
        const float4 v = exl3_ld_bf16x4(p);
        const float4 h = exl3_had128_sg(v, lane);
        exl3_st_bf16x4(p, make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Host helpers
// ----------------------------------------------------------------------------------------------------------------
// k_bits: dense {4, 5, 6, 8}; MoE experts {4, 5, 6}. Codebook: 2u = mul1, 3u = EXL3-INT8 mul24.
inline bool exl3_kbits_ok(uint32_t kb) noexcept {
    return kb == 4u || kb == 5u || kb == 6u || kb == 8u;
}
inline bool exl3_moe_kbits_ok(uint32_t kb) noexcept {
    return kb == 4u || kb == 5u || kb == 6u;
}
inline bool exl3_codebook_ok(uint8_t cb) noexcept {
    return cb == kExl3CodebookMul1 || cb == kExl3CodebookMul24;
}
// w13 gate / up pairs: same k_bits for {4, 5, 6}, plus the legacy mixed (4, 5) / (5, 4).
inline bool exl3_moe_pair_ok(uint32_t kg, uint32_t ku) noexcept {
    return (kg == ku && exl3_moe_kbits_ok(kg)) || (kg == 4u && ku == 5u) || (kg == 5u && ku == 4u);
}

inline hipStream_t exl3_stream(void* s) {
    return static_cast<hipStream_t>(s);
}

inline uint64_t exl3_align256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

struct Exl3WmmaWsLayout {
    uint64_t counts, cursor, off, toff, sorted, xg, xu, mid, ypair, total;
};

// `ypair` is omitted (size 0) when atomic_w2 (F32 atomics accumulate straight into y_out).
inline Exl3WmmaWsLayout exl3_wmma_ws_layout(uint64_t P, uint64_t E, uint64_t K, uint64_t I, uint64_t N,
                                            bool atomic_w2) noexcept {
    Exl3WmmaWsLayout l{};
    uint64_t         o = 0ULL;
    l.counts           = o; o += exl3_align256(4ULL * E);
    l.cursor           = o; o += exl3_align256(4ULL * E);
    l.off              = o; o += exl3_align256(4ULL * (E + 1ULL));
    l.toff             = o; o += exl3_align256(4ULL * (E + 1ULL));
    l.sorted           = o; o += exl3_align256(4ULL * P);
    l.xg               = o; o += exl3_align256(2ULL * P * K);
    l.xu               = o; o += exl3_align256(2ULL * P * K);
    l.mid              = o; o += exl3_align256(2ULL * P * I);
    l.ypair            = o; o += atomic_w2 ? 0ULL : exl3_align256(4ULL * P * N);
    l.total            = o;
    return l;
}

template <uint32_t KB, bool M24, bool kApplyLeftHad = true>
void exl3_launch_reconstruct_had_kb(hipStream_t s, const Exl3LinearView& w, __half* out, uint32_t n_begin,
                                    uint32_t n_count) {
    const uint32_t gy = n_count >> 7;
    const uint32_t gx = avoid_2048_wave_stall(w.K >> 7, gy, 128u);
    exl3_reconstruct_had_kernel<KB, M24, kApplyLeftHad><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, s>>>(
        static_cast<const uint32_t*>(w.trellis_i16), static_cast<const __half*>(w.suh_f16),
        static_cast<const __half*>(w.svh_f16), out, w.K, w.N, n_begin, n_count);
}

template <uint32_t KB, bool M24>
void exl3_launch_reconstruct_fast_kb(hipStream_t s, const Exl3LinearView& w, uint16_t* out, uint32_t n_begin,
                                     uint32_t n_count) {
    const uint32_t gy = ((n_count >> 4) + 7u) >> 3;
    const uint32_t gx = avoid_2048_wave_stall(w.K >> 4, gy, 256u);
    exl3_reconstruct_f16_fast_kernel<KB, M24><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        static_cast<const uint32_t*>(w.trellis_i16), out, w.K, w.N, n_begin, n_count);
}

template <uint32_t KB, uint32_t NM, bool M24>
void exl3_launch_gemm_kb(hipStream_t s, const __half* xr, const Exl3LinearView& w, void* y, uint32_t m,
                         bool out_is_f32) {
    const uint32_t gx = avoid_2048_wave_stall(w.N >> 7, 1u, 256u);
    exl3_gemm_bm16_kernel<KB, NM, M24><<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, s>>>(
        xr, static_cast<const uint32_t*>(w.trellis_i16), static_cast<const __half*>(w.svh_f16), y, m, w.K, w.N,
        out_is_f32 ? 1u : 0u);
}

template <uint32_t KB, bool M24>
void exl3_launch_gemm_nm(hipStream_t s, const __half* xr, const Exl3LinearView& w, void* y, uint32_t m,
                         bool out_is_f32) {
    if (m <= 16u) exl3_launch_gemm_kb<KB, 1u, M24>(s, xr, w, y, m, out_is_f32);
    else if (m <= 32u) exl3_launch_gemm_kb<KB, 2u, M24>(s, xr, w, y, m, out_is_f32);
    else exl3_launch_gemm_kb<KB, 4u, M24>(s, xr, w, y, m, out_is_f32);
}

// k_bits dispatch for one codebook (callers validated `exl3_kbits_ok`).
template <bool M24>
void exl3_launch_reconstruct_had_cb(hipStream_t s, bool apply_left_had, const Exl3LinearView& w, __half* out,
                                    uint32_t n_begin, uint32_t n_count) {
    if (apply_left_had) {
        switch (w.k_bits) {
            case 4u: exl3_launch_reconstruct_had_kb<4u, M24, true>(s, w, out, n_begin, n_count); break;
            case 5u: exl3_launch_reconstruct_had_kb<5u, M24, true>(s, w, out, n_begin, n_count); break;
            case 6u: exl3_launch_reconstruct_had_kb<6u, M24, true>(s, w, out, n_begin, n_count); break;
            case 8u: exl3_launch_reconstruct_had_kb<8u, M24, true>(s, w, out, n_begin, n_count); break;
            default: break;
        }
    } else {
        switch (w.k_bits) {
            case 4u: exl3_launch_reconstruct_had_kb<4u, M24, false>(s, w, out, n_begin, n_count); break;
            case 5u: exl3_launch_reconstruct_had_kb<5u, M24, false>(s, w, out, n_begin, n_count); break;
            case 6u: exl3_launch_reconstruct_had_kb<6u, M24, false>(s, w, out, n_begin, n_count); break;
            case 8u: exl3_launch_reconstruct_had_kb<8u, M24, false>(s, w, out, n_begin, n_count); break;
            default: break;
        }
    }
}

template <bool M24>
void exl3_launch_reconstruct_fast_cb(hipStream_t s, const Exl3LinearView& w, uint16_t* out, uint32_t n_begin,
                                     uint32_t n_count) {
    switch (w.k_bits) {
        case 4u: exl3_launch_reconstruct_fast_kb<4u, M24>(s, w, out, n_begin, n_count); break;
        case 5u: exl3_launch_reconstruct_fast_kb<5u, M24>(s, w, out, n_begin, n_count); break;
        case 6u: exl3_launch_reconstruct_fast_kb<6u, M24>(s, w, out, n_begin, n_count); break;
        case 8u: exl3_launch_reconstruct_fast_kb<8u, M24>(s, w, out, n_begin, n_count); break;
        default: break;
    }
}

template <bool M24>
void exl3_launch_gemm_cb(hipStream_t s, const __half* xc, const Exl3LinearView& w, void* yc, uint32_t m,
                         bool out_is_f32) {
    switch (w.k_bits) {
        case 4u: exl3_launch_gemm_nm<4u, M24>(s, xc, w, yc, m, out_is_f32); break;
        case 5u: exl3_launch_gemm_nm<5u, M24>(s, xc, w, yc, m, out_is_f32); break;
        case 6u: exl3_launch_gemm_nm<6u, M24>(s, xc, w, yc, m, out_is_f32); break;
        case 8u: exl3_launch_gemm_nm<8u, M24>(s, xc, w, yc, m, out_is_f32); break;
        default: break;
    }
}

template <uint32_t KBG, uint32_t KBU, bool M24>
void exl3_launch_w13_t(hipStream_t s, uint32_t tiles, const __half* xg, const __half* xu, const Exl3MoeGroupView& g,
                       const Exl3MoeGroupView& u, const __half* dsuh, const uint32_t* counts, const uint32_t* off,
                       const uint32_t* toff, __half* mid) {
    const uint32_t gy = g.N >> 7;
    const uint32_t gx = avoid_2048_wave_stall(tiles, gy, 256u);
    exl3_moe_wmma_w13_kernel<KBG, KBU, M24><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        xg, xu, static_cast<const uint32_t*>(g.trellis_i16), static_cast<const uint32_t*>(u.trellis_i16),
        static_cast<const __half*>(g.svh_f16), static_cast<const __half*>(u.svh_f16), dsuh, counts, off, toff, mid,
        g.E, g.K, g.N);
}

// w13 gate/up dispatch for one codebook (callers validated `exl3_moe_pair_ok`).
template <bool M24>
void exl3_launch_w13_cb(hipStream_t s, uint32_t tiles, const __half* xg, const __half* xu, const Exl3MoeGroupView& g,
                        const Exl3MoeGroupView& u, const __half* dsuh, const uint32_t* counts, const uint32_t* off,
                        const uint32_t* toff, __half* mid) {
    if (g.k_bits == 4u && u.k_bits == 4u) exl3_launch_w13_t<4u, 4u, M24>(s, tiles, xg, xu, g, u, dsuh, counts, off, toff, mid);
    else if (g.k_bits == 4u && u.k_bits == 5u) exl3_launch_w13_t<4u, 5u, M24>(s, tiles, xg, xu, g, u, dsuh, counts, off, toff, mid);
    else if (g.k_bits == 5u && u.k_bits == 4u) exl3_launch_w13_t<5u, 4u, M24>(s, tiles, xg, xu, g, u, dsuh, counts, off, toff, mid);
    else if (g.k_bits == 5u && u.k_bits == 5u) exl3_launch_w13_t<5u, 5u, M24>(s, tiles, xg, xu, g, u, dsuh, counts, off, toff, mid);
    else if (g.k_bits == 6u && u.k_bits == 6u) exl3_launch_w13_t<6u, 6u, M24>(s, tiles, xg, xu, g, u, dsuh, counts, off, toff, mid);
}

template <uint32_t KB, bool ATOMIC_W2, bool M24>
void exl3_launch_w2_t(hipStream_t s, uint32_t tiles, const __half* mid, const Exl3MoeGroupView& d, const float* wts,
                      const uint32_t* sorted, const uint32_t* counts, const uint32_t* off, const uint32_t* toff,
                      float* out, uint32_t topk) {
    const uint32_t gy = d.N >> 7;
    const uint32_t gx = avoid_2048_wave_stall(tiles, gy, 256u);
    exl3_moe_wmma_w2_kernel<KB, ATOMIC_W2, M24><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        mid, static_cast<const uint32_t*>(d.trellis_i16), static_cast<const __half*>(d.svh_f16), wts, sorted,
        counts, off, toff, out, d.E, d.K, d.N, topk);
}

template <bool ATOMIC_W2>
void exl3_launch_w2_kb(hipStream_t s, uint32_t tiles, const __half* mid, const Exl3MoeGroupView& d, const float* wts,
                       const uint32_t* sorted, const uint32_t* counts, const uint32_t* off, const uint32_t* toff,
                       float* out, uint32_t topk) {
    const bool m24 = d.codebook == kExl3CodebookMul24;
    if (d.k_bits == 4u) {
        if (m24) exl3_launch_w2_t<4u, ATOMIC_W2, true>(s, tiles, mid, d, wts, sorted, counts, off, toff, out, topk);
        else exl3_launch_w2_t<4u, ATOMIC_W2, false>(s, tiles, mid, d, wts, sorted, counts, off, toff, out, topk);
    } else if (d.k_bits == 5u) {
        if (m24) exl3_launch_w2_t<5u, ATOMIC_W2, true>(s, tiles, mid, d, wts, sorted, counts, off, toff, out, topk);
        else exl3_launch_w2_t<5u, ATOMIC_W2, false>(s, tiles, mid, d, wts, sorted, counts, off, toff, out, topk);
    } else if (d.k_bits == 6u) {
        if (m24) exl3_launch_w2_t<6u, ATOMIC_W2, true>(s, tiles, mid, d, wts, sorted, counts, off, toff, out, topk);
        else exl3_launch_w2_t<6u, ATOMIC_W2, false>(s, tiles, mid, d, wts, sorted, counts, off, toff, out, topk);
    }
}

// Two-pass (amax, then FP8 quantize) plain-trellis -> FP8 reconstruct for one (KB, codebook).
template <uint32_t KB, bool M24>
void exl3_launch_fp8_tn_kb(hipStream_t s, uint32_t gx, uint32_t gy, const uint32_t* tr, uint8_t* out, uint32_t* am,
                           float* ws, const Exl3LinearView& w, uint32_t n_begin, uint32_t n_count) {
    exl3_reconstruct_fp8_tn_kernel<KB, true, M24><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        tr, out, am, ws, w.K, w.N, n_begin, n_count);
    exl3_reconstruct_fp8_tn_kernel<KB, false, M24><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        tr, out, am, ws, w.K, w.N, n_begin, n_count);
}

template <bool M24>
void exl3_launch_fp8_tn_cb(hipStream_t s, uint32_t gx, uint32_t gy, const uint32_t* tr, uint8_t* out, uint32_t* am,
                           float* ws, const Exl3LinearView& w, uint32_t n_begin, uint32_t n_count) {
    switch (w.k_bits) {
        case 4u: exl3_launch_fp8_tn_kb<4u, M24>(s, gx, gy, tr, out, am, ws, w, n_begin, n_count); break;
        case 5u: exl3_launch_fp8_tn_kb<5u, M24>(s, gx, gy, tr, out, am, ws, w, n_begin, n_count); break;
        case 6u: exl3_launch_fp8_tn_kb<6u, M24>(s, gx, gy, tr, out, am, ws, w, n_begin, n_count); break;
        case 8u: exl3_launch_fp8_tn_kb<8u, M24>(s, gx, gy, tr, out, am, ws, w, n_begin, n_count); break;
        default: break;
    }
}

} // namespace

// ================================================================================================================
// Public launchers
// ================================================================================================================
void launch_exl3_reconstruct_had_f16(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                     uint32_t n_count) {
    if (n_count == 0u || !exl3_kbits_ok(w.k_bits) || !exl3_codebook_ok(w.codebook) || w.K < 128u ||
        (w.K & 127u) != 0u || (n_begin & 127u) != 0u || (n_count & 127u) != 0u || n_begin + n_count > w.N) {
        return;
    }
    hipStream_t s   = exl3_stream(stream);
    __half*     out = static_cast<__half*>(out_f16_kn);
    if (w.codebook == kExl3CodebookMul24) {
        exl3_launch_reconstruct_had_cb<true>(s, true, w, out, n_begin, n_count);
    } else {
        exl3_launch_reconstruct_had_cb<false>(s, true, w, out, n_begin, n_count);
    }
}

void launch_exl3_reconstruct_rot_f16(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                     uint32_t n_count) {
    if (n_count == 0u || !exl3_kbits_ok(w.k_bits) || !exl3_codebook_ok(w.codebook) || w.K < 128u ||
        (w.K & 127u) != 0u || (n_begin & 127u) != 0u || (n_count & 127u) != 0u || n_begin + n_count > w.N) {
        return;
    }
    hipStream_t s   = exl3_stream(stream);
    __half*     out = static_cast<__half*>(out_f16_kn);
    if (w.codebook == kExl3CodebookMul24) {
        exl3_launch_reconstruct_had_cb<true>(s, false, w, out, n_begin, n_count);
    } else {
        exl3_launch_reconstruct_had_cb<false>(s, false, w, out, n_begin, n_count);
    }
}

void launch_exl3_reconstruct_f16_fast(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                      uint32_t n_count) {
    if (n_count == 0u || !exl3_kbits_ok(w.k_bits) || !exl3_codebook_ok(w.codebook) || w.K < 16u || (w.K & 15u) != 0u ||
        (n_begin & 15u) != 0u || (n_count & 15u) != 0u || n_begin + n_count > w.N) {
        return;
    }
    hipStream_t s   = exl3_stream(stream);
    uint16_t*   out = static_cast<uint16_t*>(out_f16_kn);
    if (w.codebook == kExl3CodebookMul24) {
        exl3_launch_reconstruct_fast_cb<true>(s, w, out, n_begin, n_count);
    } else {
        exl3_launch_reconstruct_fast_cb<false>(s, w, out, n_begin, n_count);
    }
}

void launch_exl3_gemm_bm16(void* stream, const void* x_bf16, const Exl3LinearView& w, void* y_out, uint32_t M,
                           bool out_is_f32, void* x_rot_scratch_f16) {
    if (M == 0u || !exl3_kbits_ok(w.k_bits) || !exl3_codebook_ok(w.codebook) || w.K < 128u || w.N < 128u ||
        (w.K & 127u) != 0u || (w.N & 127u) != 0u) {
        return;
    }
    hipStream_t s = exl3_stream(stream);
    launch_exl3_had128_bf16_to_f16(stream, x_bf16, w.suh_f16, x_rot_scratch_f16, M, w.K);

    const __half*  xr    = static_cast<const __half*>(x_rot_scratch_f16);
    const uint64_t y_esz = out_is_f32 ? 4ULL : 2ULL;
    for (uint32_t row = 0u; row < M; row += 64u) { // M <= 64 is the single-launch fast path
        const uint32_t m  = (M - row < 64u) ? (M - row) : 64u;
        const __half*  xc = xr + static_cast<uint64_t>(row) * w.K;
        void*          yc = static_cast<char*>(y_out) + static_cast<uint64_t>(row) * w.N * y_esz;
        if (w.codebook == kExl3CodebookMul24) {
            exl3_launch_gemm_cb<true>(s, xc, w, yc, m, out_is_f32);
        } else {
            exl3_launch_gemm_cb<false>(s, xc, w, yc, m, out_is_f32);
        }
    }
}

uint64_t exl3_moe_wmma_ws_bytes(uint32_t max_m, uint32_t topk, uint32_t E, uint32_t K, uint32_t I, uint32_t N,
                                bool atomic_w2) noexcept {
    const uint64_t P = static_cast<uint64_t>(max_m) * topk;
    return exl3_wmma_ws_layout(P, E, K, I, N, atomic_w2).total;
}

void launch_exl3_moe_wmma_forward(void* stream, const void* x_bf16, const void* expert_ids_i32,
                                  const void* expert_wts_f32, const Exl3MoeGroupView& gate_w,
                                  const Exl3MoeGroupView& up_w, const Exl3MoeGroupView& down_w, void* y_out,
                                  void* ws, uint32_t M, uint32_t topk, bool out_is_f32, bool atomic_w2) {
    const uint32_t P = M * topk;
    const uint32_t E = gate_w.E;
    const uint32_t K = gate_w.K;
    const uint32_t I = gate_w.N;
    const uint32_t N = down_w.N;
    if (P == 0u || E == 0u || up_w.E != E || down_w.E != E || up_w.K != K || up_w.N != I || down_w.K != I ||
        (K & 127u) != 0u || (I & 127u) != 0u || (N & 127u) != 0u || K == 0u || I == 0u || N == 0u ||
        !exl3_moe_pair_ok(gate_w.k_bits, up_w.k_bits) || !exl3_moe_kbits_ok(down_w.k_bits) ||
        !exl3_codebook_ok(gate_w.codebook) || gate_w.codebook != up_w.codebook ||
        !exl3_codebook_ok(down_w.codebook)) {
        return;
    }
    // The workspace layout (exl3_moe_wmma_ws_bytes) omits `ypair` when atomic_w2 is requested, so the
    // deterministic ypair + combine fallback is impossible for (atomic_w2 && BF16 out): F32 accumulation needs F32 y.
    if (atomic_w2 && !out_is_f32) {
        return;
    }
    hipStream_t      s = exl3_stream(stream);
    const Exl3WmmaWsLayout L = exl3_wmma_ws_layout(P, E, K, I, N, atomic_w2);
    char*            base   = static_cast<char*>(ws);
    uint32_t*        counts = reinterpret_cast<uint32_t*>(base + L.counts);
    uint32_t*        cursor = reinterpret_cast<uint32_t*>(base + L.cursor);
    uint32_t*        off    = reinterpret_cast<uint32_t*>(base + L.off);
    uint32_t*        toff   = reinterpret_cast<uint32_t*>(base + L.toff);
    uint32_t*        sorted = reinterpret_cast<uint32_t*>(base + L.sorted);
    __half*          xg     = reinterpret_cast<__half*>(base + L.xg);
    __half*          xu     = reinterpret_cast<__half*>(base + L.xu);
    __half*          mid    = reinterpret_cast<__half*>(base + L.mid);
    float*           ypair  = atomic_w2 ? nullptr : reinterpret_cast<float*>(base + L.ypair);
    const int32_t*   ids    = static_cast<const int32_t*>(expert_ids_i32);
    const float*     wts    = static_cast<const float*>(expert_wts_f32);

    // 1. GPU 2-pass bucketing (graph-safe: fixed grids, no host sync): memset + hist -> prefix -> scatter.
    (void)hipMemsetAsync(counts, 0, static_cast<size_t>(E) * 4u, s);
    const uint32_t gp = avoid_2048_wave_stall((P + 255u) >> 8, 1u, 256u); // blockIdx.x >= ceil(P/256) early-exits
    exl3_moe_hist_kernel<<<dim3(gp, 1, 1), dim3(256, 1, 1), 0, s>>>(ids, counts, E, P);
    exl3_moe_prefix_kernel<<<dim3(1, 1, 1), dim3(256, 1, 1), 0, s>>>(counts, off, toff, cursor, E);
    exl3_moe_scatter_kernel<<<dim3(gp, 1, 1), dim3(256, 1, 1), 0, s>>>(ids, cursor, sorted, E, P);

    // Atomic w2 accumulates into y_out (F32): zero it here so callers need not (< 1 us for M * N * 4 <= 6 MiB).
    if (atomic_w2) {
        (void)hipMemsetAsync(y_out, 0, static_cast<size_t>(M) * N * 4u, s);
    }

    // 2. Rotated activations in sorted order (rows >= off[E] early-exit).
    const uint32_t gyr = P < 65535u ? P : 65535u; // gridDim.y hardware limit; kernel grid-strides over s
    exl3_moe_wmma_rot_kernel<<<dim3(avoid_2048_wave_stall(((K >> 7) + 3u) >> 2, gyr, 128u), gyr, 1), dim3(128, 1, 1),
                               0, s>>>(
        static_cast<const uint16_t*>(x_bf16), ids, sorted, off, static_cast<const __half*>(gate_w.suh_f16),
        static_cast<const __half*>(up_w.suh_f16), xg, xu, E, K, topk);

    // 3. Grouped WMMA w13 -> mid_rot; 4. grouped WMMA w2 -> y_out (atomic) or y_pair.
    const uint32_t tiles = (P + kBM - 1u) / kBM + E; // upper bound of sum_e ceil(count_e / kBM)
    const __half*  dsuh  = static_cast<const __half*>(down_w.suh_f16);
    if (gate_w.codebook == kExl3CodebookMul24) {
        exl3_launch_w13_cb<true>(s, tiles, xg, xu, gate_w, up_w, dsuh, counts, off, toff, mid);
    } else {
        exl3_launch_w13_cb<false>(s, tiles, xg, xu, gate_w, up_w, dsuh, counts, off, toff, mid);
    }
    if (atomic_w2) {
        exl3_launch_w2_kb<true>(s, tiles, mid, down_w, wts, sorted, counts, off, toff, static_cast<float*>(y_out), topk);
        return;
    }
    exl3_launch_w2_kb<false>(s, tiles, mid, down_w, wts, sorted, counts, off, toff, ypair, topk);

    // 5. Deterministic k = 0..topk-1 combine (4 columns / thread).
    const uint32_t gyc = M < 65535u ? M : 65535u; // gridDim.y hardware limit; kernel grid-strides over m
    exl3_moe_wmma_combine_kernel<<<dim3(avoid_2048_wave_stall((N + 1023u) >> 10, gyc, 256u), gyc, 1), dim3(256, 1, 1),
                                   0, s>>>(
        ypair, ids, y_out, E, M, N, topk, out_is_f32 ? 1u : 0u);
}

void launch_exl3_had_quant_fp8(void* stream, const void* x_bf16, const void* suh_f16, void* out_fp8, void* out_scale_f32,
                               uint32_t M, uint32_t K, bool apply_had) {
    if (M == 0u || K == 0u || (K & 3u) != 0u) return;
    if (apply_had && (K < 128u || (K & 127u) != 0u || suh_f16 == nullptr)) return;
    hipStream_t     s            = exl3_stream(stream);
    const uint32_t  cache_in_lds = (K <= 8192u) ? 1u : 0u;
    const size_t    smem         = cache_in_lds ? (static_cast<size_t>(K) * sizeof(float) + 64u) : 64u;
    const uint16_t* x            = static_cast<const uint16_t*>(x_bf16);
    const __half*   suh          = static_cast<const __half*>(suh_f16);
    uint8_t*        out          = static_cast<uint8_t*>(out_fp8);
    float*          sc           = static_cast<float*>(out_scale_f32);
    if (apply_had) {
        exl3_had_quant_fp8_kernel<true><<<dim3(M, 1, 1), dim3(256, 1, 1), smem, s>>>(x, suh, out, sc, M, K, cache_in_lds);
    } else {
        exl3_had_quant_fp8_kernel<false><<<dim3(M, 1, 1), dim3(256, 1, 1), smem, s>>>(
            x, suh, out, sc, M, K, cache_in_lds);
    }
}

void launch_exl3_reconstruct_fp8_tn(void* stream, const Exl3LinearView& w, void* out_fp8_nk, uint32_t n_begin,
                                      uint32_t n_count, void* w_scale_f32) {
    if (n_count == 0u || !exl3_kbits_ok(w.k_bits) || !exl3_codebook_ok(w.codebook) || w.K < 16u || (w.K & 15u) != 0u ||
        (n_begin & 15u) != 0u || (n_count & 15u) != 0u || n_begin + n_count > w.N || w_scale_f32 == nullptr) {
        return;
    }
    hipStream_t     s   = exl3_stream(stream);
    const uint32_t* tr  = static_cast<const uint32_t*>(w.trellis_i16);
    uint8_t*        out = static_cast<uint8_t*>(out_fp8_nk);
    float*          ws  = static_cast<float*>(w_scale_f32);
    uint32_t*       am  = reinterpret_cast<uint32_t*>(ws + n_count);  // amax staging (second half)
    const uint32_t  gy  = ((w.K >> 4) + 7u) >> 3;
    const uint32_t  gx  = avoid_2048_wave_stall(n_count >> 4, gy, 256u);
    (void)hipMemsetAsync(am, 0, static_cast<size_t>(n_count) * 4u, s);
    if (w.codebook == kExl3CodebookMul24) {
        exl3_launch_fp8_tn_cb<true>(s, gx, gy, tr, out, am, ws, w, n_begin, n_count);
    } else {
        exl3_launch_fp8_tn_cb<false>(s, gx, gy, tr, out, am, ws, w, n_begin, n_count);
    }
}

void launch_exl3_had128_out_f32_scaled_inplace(void* stream, void* c_f32, const void* a_scale_f32, const void* svh_f16,
                                               uint32_t M, uint32_t N, const void* w_scale_f32, uint32_t ldc) {
    const uint32_t row_stride = (ldc != 0u) ? ldc : N;
    if (M == 0u || N < 128u || (N & 127u) != 0u || row_stride < N) return;
    hipStream_t    s  = exl3_stream(stream);
    const uint32_t gy = ((M + 7u) >> 3) < 65535u ? ((M + 7u) >> 3) : 65535u;
    const uint32_t gx = avoid_2048_wave_stall(N >> 7, gy, 256u);
    exl3_had128_out_f32_scaled_inplace_kernel<<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        static_cast<float*>(c_f32), static_cast<const float*>(a_scale_f32), static_cast<const __half*>(svh_f16),
        static_cast<const float*>(w_scale_f32), M, N, row_stride);
}

void launch_exl3_had128_out_bf16_inplace(void* stream, void* c_bf16, const void* svh_f16, uint32_t M, uint32_t N) {
    if (M == 0u || N < 128u || (N & 127u) != 0u) return;
    hipStream_t    s  = exl3_stream(stream);
    const uint32_t gy = ((M + 7u) >> 3) < 65535u ? ((M + 7u) >> 3) : 65535u;
    const uint32_t gx = avoid_2048_wave_stall(N >> 7, gy, 256u);
    exl3_had128_out_bf16_inplace_kernel<<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        static_cast<uint16_t*>(c_bf16), static_cast<const __half*>(svh_f16), M, N);
}

} // namespace kernels
} // namespace magneto
