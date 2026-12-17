// kernels/exl3_mul1_simt.hip — ExLlamaV3 `mul1` (cb == 2) EXL3 SIMT kernels (gfx1201, wave32).
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`). Every accumulation is a fixed-order chain
// (`v_dot2_f32_f16` over k-pairs, quad `__shfl_xor` reduce, fixed-order LDS / split-K sums), so results are
// rows_exact: M = 1 == every row of M = 2..16 (0-bit-diff), for both `launch_exl3_gemv_mr` and the MoE SIMT path.
//
//   W_eff[K, N] = diag(suh[K]) * (H128_K / sqrt(128)) * W_trellis[K, N] * (H128_N / sqrt(128)) * diag(svh[N])
//
// Trellis tile (16 k x 16 n) = 8 * K_BITS uint32 words, a circular MSB-first bit stream of 256 * K_BITS bits.
// Lane `l` owns 8 states j = 0..7; state j is the 16-bit window ending at bit ((l * 8 + j + 257) * K_BITS) mod
// (256 * K_BITS):
//   j = 0..3 -> (k = r0, r0 + 1, r0 + 8, r0 + 9), n = l >> 2          with r0 = (l & 3) * 2
//   j = 4..7 -> (k = r0, r0 + 1, r0 + 8, r0 + 9), n = (l >> 2) + 8
//
// Fast decode (1 shuffle for K_BITS 4 / 8, 3 words for K_BITS 5): the first window of lane l starts at bit
//   s0 = (l * 8 * KB + 257 * KB - 16) mod (256 * KB)
//   KB = 8: s0 = 64 l - 8 (mod 2048)  -> word 2l - 1, bit offset 24; words (2l - 1, 2l, 2l + 1) = (prev lane .y, .x, .y)
//   KB = 4: s0 = 32 l - 12 (mod 1024) -> word l - 1,  bit offset 20; words (l - 1, l) = (prev lane, own)
//   KB = 5: s0 = 40 l - 11 (mod 1280) -> 3 words, generic circular shuffles.
//   KB = 6: s0 = 48 l - 10 (mod 1536) -> 3 words (lane 0: word 47, so = 22), windows at bit offsets 6 j, m1 = word
//           `lane + 32` for lanes 0..15.
//   KB = 3: [P25-W4] s0 = 24 l - 13 (mod 768), so in {3, 11, 19, 27} (never 0) -> windows at bit offsets 3 j end <= bit 64: two
//           `__shfl(m0)` words (all 24 words live in lanes 0..23), `mul24` only (`exl3_kb3_ok`).
//
// Codebooks (`Exl3LinearView::codebook`): 2u = mul1 (0x83DCD12D, FP16 `fma(0x6400 + bs, 0x1eee, 0xc931)`), 3u = EXL3-INT8
// `mul24` (0x00DCD12D): half(0.027069091796875 * q_i8). Both dispatch via the compile-time `M24` template flag.
//
// `M24` ALSO selects the tile ELEMENT MAP (the bit stream / state windows above are identical for both codebooks):
//   mul1  (M24 == false): the (j -> k, n) map above, UNCHANGED.
//   mul24 (M24 == true):  state j of lane l -> k = 8 * (l >> 4) + j, n = l & 15 (the WMMA B-fragment layout): the
//     lane owns 8 CONTIGUOUS k of ONE column, so the dot is a single `v_dot2_f32_f16` chain over x[k0 .. k0 + 7]
//     (k0 = 8 * (l >> 4)) per row; `exl3_col_reduce` adds the two k-halves (`__shfl_xor(16)`) and re-emits the
//     quad-owner convention ((l & 3) == 0 lanes: a0 = column l >> 2, a1 = column (l >> 2) + 8) all epilogues consume.
//
// GEMV: grid = (N / 128, SK), block = 256 (8 waves = 8 n-tiles). SK == 1: ZERO-LDS dot loop + LDS row staging for the
// Hadamard epilogue. SK > 1 (deterministic from (K, N) only): F32 partials [SK][M][N] (zero LDS) + reduce kernel.

#include "exl3_mul1_launchers.hpp"
#include "common.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace magneto {
namespace kernels {

namespace {

[[maybe_unused]] constexpr float kExl3InvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

#if defined(__HIP_DEVICE_COMPILE__)
typedef _Float16 v2f16 __attribute__((ext_vector_type(2)));
#endif

// ----------------------------------------------------------------------------------------------------------------
// Barriers / bit helpers
// ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void exl3_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// ((hi:lo) >> s)[31:0] for s in 0..31 (`v_alignbit_b32`).
__device__ __forceinline__ uint32_t exl3_funnel_shr(uint32_t hi, uint32_t lo, uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    s &= 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

// c + a.x * b.x + a.y * b.y  (`v_dot2_f32_f16`, clamp = false). Same instruction / same operand order for every row.
__device__ __forceinline__ float exl3_fdot2(__half2 a, __half2 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2f16, a), __builtin_bit_cast(v2f16, b), c, false);
#else
    return (c + __low2float(a) * __low2float(b)) + __high2float(a) * __high2float(b);
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// mul1 decode (bit-exact vs the scalar formula for all 65,536 states)
//   p        = w16 * 0x83DCD12D  == v_mul_u32_u24(w16, 0xDCD12D) + (v_mul_u32_u24(w16, 0x83) << 24)  (full rate)
//   bits     = 0x6400 + v_sad_u8(p, 0, 0)  == v_sad_u8(p, 0, 0x6400)
//   val      = fma_f16(half(bits), half(0x1eee), half(0xc931))
// ----------------------------------------------------------------------------------------------------------------
// Returns 0x6400 + (sum of the 4 bytes of w16 * 0x83DCD12D).
__device__ __forceinline__ uint32_t exl3_mul1_byte_sum(uint32_t w16) {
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
    const uint32_t bits = exl3_mul1_byte_sum(wa) | (exl3_mul1_byte_sum(wb) << 16);
    const __half2  a    = __builtin_bit_cast(__half2, bits);
    const __half2  m    = __builtin_bit_cast(__half2, 0x1eee1eeeu);
    const __half2  c    = __builtin_bit_cast(__half2, 0xc931c931u);
    return __hfma2(a, m, c);
}

// EXL3-INT8 `mul24` (codebook 3u, multiplier 0x00DCD12D): q_u8 = ((byte_sum(w16 * 0x00DCD12D) + 3) >> 2) & 0xFF,
// q_i8 = q_u8 - 128, W = kExl3Mul24Alpha * q_i8 (exact FP32 product of an integer in [-128, 127], RN to FP16).
// `v_mul_u32_u24` + `v_sad_u8(p, 0, 3)`; bit-identical to `exl3_dev::mul24_decode2_f16` in `exl3_device.cuh`.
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

// Packed pair decode (mul24): result.x = alpha * q_i8(wa), result.y = alpha * q_i8(wb).  Precondition: wa, wb <= 0xFFFF.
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

// Circular tile word indices of the 3 words covering a lane's window span (only used for K_BITS == 5 / 6).
struct Exl3Mul1Lane {
    uint32_t w[3];
    uint32_t so; // bit offset (0..31, MSB-first) of the first window inside word w[0]
};

template <uint32_t KB>
__device__ __forceinline__ Exl3Mul1Lane exl3_mul1_lane_map(uint32_t lane) {
    static_assert(KB == 3u || KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 3, 4, 5, 6 or 8");
    constexpr uint32_t NW    = 8u * KB;
    constexpr uint32_t NBITS = 256u * KB;
    const uint32_t     e0    = (lane * 8u + 257u) * KB;
    const uint32_t     s0    = (e0 - 16u) % NBITS;
    const uint32_t     q     = s0 >> 5;
    Exl3Mul1Lane       m;
    m.so = s0 & 31u;
#pragma unroll
    for (uint32_t t = 0u; t < 3u; ++t) {
        uint32_t i = q + t;
        i          = (i >= NW) ? (i - NW) : i;
        m.w[t]     = i;
    }
    return m;
}

// Coalesced tile fetch.
//   KB == 4: m0 = word `lane`.
//   KB == 5: m0 = word `lane`, m1 = word `lane + 32` (lanes 0..7).
//   KB == 6: m0 = word `lane`, m1 = word `lane + 32` (lanes 0..15).
//   KB == 8: (m0, m1) = words (2 * lane, 2 * lane + 1) via one 8-byte load.
//   KB == 3: m0 = word `lane` (lanes 0..23; lanes 24..31 load nothing: never past the 96 B tile), m1 = 0.
template <uint32_t KB>
__device__ __forceinline__ void exl3_load_tile_words(const uint32_t* __restrict__ tp, uint32_t lane,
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
        m1 = 0u;
        if (lane < 8u) m1 = tp[lane + 32u];
    } else if constexpr (KB == 6u) {
        m0 = tp[lane];
        m1 = 0u;
        if (lane < 16u) m1 = tp[lane + 32u];
    } else {
        m0 = tp[lane];
        m1 = 0u;
    }
}

// Decodes this lane's 8 states into 4 packed pairs.
//   mul1:  o[0] = (k r0, r0+1 | n0), o[1] = (k r0+8, r0+9 | n0), o[2], o[3] = same for n0 + 8.
//   mul24: o[i] = (k k0 + 2i, k0 + 2i + 1 | n = lane & 15), k0 = 8 * (lane >> 4) (B-fragment element map).
template <uint32_t KB, bool M24>
__device__ __forceinline__ void exl3_mul1_tile_decode_fast(uint32_t m0, uint32_t m1, const Exl3Mul1Lane& lm,
                                                           uint32_t lane, __half2 (&o)[4]) {
    static_assert(KB == 3u || KB == 4u || KB == 5u || KB == 6u || KB == 8u, "EXL3 k_bits must be 3, 4, 5, 6 or 8");
    (void)m1;
    (void)lm;
    (void)lane;
    uint32_t v[8];
    if constexpr (KB == 3u) {
        // [P25-W4] 24 words in `m0` of lanes 0..23; s0 = (24 l - 13) mod 768 -> so in {3, 11, 19, 27} (never 0). The windows
        // (offsets 0, 3, .., 21 from `so`) end at bit so + 37 <= 64, so only W0 / W1 are shuffled and S1 = W1 << so
        // (bit-identical to `exl3_dev::extract_mul1_states<3u>`). Window j = ((S0:S1) >> (48 - 3 j)) & 0xFFFF.
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m0, static_cast<int>(lm.w[0]), 32));
        const uint32_t W1 = static_cast<uint32_t>(__shfl(m0, static_cast<int>(lm.w[1]), 32));
        const uint32_t so = lm.so;
        const uint32_t S0 = (W0 << so) | ((W1 >> 1) >> (31u - so));
        const uint32_t S1 = W1 << so;
        v[0]              = (S0 >> 16) & 0xFFFFu;                   // off 0
        v[1]              = (S0 >> 13) & 0xFFFFu;                   // off 3
        v[2]              = (S0 >> 10) & 0xFFFFu;                   // off 6
        v[3]              = (S0 >> 7) & 0xFFFFu;                    // off 9
        v[4]              = (S0 >> 4) & 0xFFFFu;                    // off 12
        v[5]              = (S0 >> 1) & 0xFFFFu;                    // off 15
        v[6]              = exl3_funnel_shr(S0, S1, 30u) & 0xFFFFu; // off 18
        v[7]              = exl3_funnel_shr(S0, S1, 27u) & 0xFFFFu; // off 21
    } else if constexpr (KB == 8u) {
        // W0 = word 2l - 1 (prev lane's .y; lane 0 -> lane 31 = word 63), W1 = m0, W2 = m1; windows start at bit 24 + 8 j.
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m1, static_cast<int>((lane - 1u) & 31u), 32));
        v[0]              = exl3_funnel_shr(W0, m0, 24u) & 0xFFFFu;
        v[1]              = m0 >> 16;
        v[2]              = (m0 >> 8) & 0xFFFFu;
        v[3]              = m0 & 0xFFFFu;
        v[4]              = exl3_funnel_shr(m0, m1, 24u) & 0xFFFFu;
        v[5]              = m1 >> 16;
        v[6]              = (m1 >> 8) & 0xFFFFu;
        v[7]              = m1 & 0xFFFFu;
    } else if constexpr (KB == 4u) {
        // W0 = word l - 1 (lane 0 -> word 31), W1 = m0; window j covers bits [20 + 4 j, 36 + 4 j) of (W0:W1).
        const uint32_t W0 = static_cast<uint32_t>(__shfl(m0, static_cast<int>((lane - 1u) & 31u), 32));
        v[0]              = exl3_funnel_shr(W0, m0, 28u) & 0xFFFFu;
        v[1]              = exl3_funnel_shr(W0, m0, 24u) & 0xFFFFu;
        v[2]              = exl3_funnel_shr(W0, m0, 20u) & 0xFFFFu;
        v[3]              = m0 >> 16;
        v[4]              = (m0 >> 12) & 0xFFFFu;
        v[5]              = (m0 >> 8) & 0xFFFFu;
        v[6]              = (m0 >> 4) & 0xFFFFu;
        v[7]              = m0 & 0xFFFFu;
    } else {
        // KB == 5 / 6: three circular words (KB 5: max so + 35 + 16 <= 82 < 96; KB 6: max so + 42 + 16 <= 89 < 96);
        // windows at offsets KB * j from bit `so`.
        uint32_t W[3];
#pragma unroll
        for (uint32_t t = 0u; t < 3u; ++t) {
            const int      src = static_cast<int>(lm.w[t] & 31u);
            const uint32_t a   = static_cast<uint32_t>(__shfl(m0, src, 32));
            const uint32_t b   = static_cast<uint32_t>(__shfl(m1, src, 32));
            W[t]               = (lm.w[t] >= 32u) ? b : a;
        }
        const uint32_t so = lm.so;
        const uint32_t S0 = (W[0] << so) | ((W[1] >> 1) >> (31u - so));
        const uint32_t S1 = (W[1] << so) | ((W[2] >> 1) >> (31u - so));
        if constexpr (KB == 5u) {
            v[0] = (S0 >> 16) & 0xFFFFu;
            v[1] = (S0 >> 11) & 0xFFFFu;
            v[2] = (S0 >> 6) & 0xFFFFu;
            v[3] = (S0 >> 1) & 0xFFFFu;
            v[4] = exl3_funnel_shr(S0, S1, 28u) & 0xFFFFu; // off 20
            v[5] = exl3_funnel_shr(S0, S1, 23u) & 0xFFFFu; // off 25
            v[6] = exl3_funnel_shr(S0, S1, 18u) & 0xFFFFu; // off 30
            v[7] = (S1 >> 13) & 0xFFFFu;                   // off 35 = word 1, r = 3
        } else {
            // KB == 6: window j = ((S0:S1) >> (48 - 6 j)) & 0xFFFF; offsets 0, 6, 12, 18, 24, 30, 36, 42.
            v[0] = (S0 >> 16) & 0xFFFFu;                   // off 0
            v[1] = (S0 >> 10) & 0xFFFFu;                   // off 6
            v[2] = (S0 >> 4) & 0xFFFFu;                    // off 12
            v[3] = exl3_funnel_shr(S0, S1, 30u) & 0xFFFFu; // off 18
            v[4] = exl3_funnel_shr(S0, S1, 24u) & 0xFFFFu; // off 24
            v[5] = exl3_funnel_shr(S0, S1, 18u) & 0xFFFFu; // off 30
            v[6] = exl3_funnel_shr(S0, S1, 12u) & 0xFFFFu; // off 36
            v[7] = exl3_funnel_shr(S0, S1, 6u) & 0xFFFFu;  // off 42
        }
    }
    o[0] = exl3_trellis_decode2<M24>(v[0], v[1]);
    o[1] = exl3_trellis_decode2<M24>(v[2], v[3]);
    o[2] = exl3_trellis_decode2<M24>(v[4], v[5]);
    o[3] = exl3_trellis_decode2<M24>(v[6], v[7]);
}

// ----------------------------------------------------------------------------------------------------------------
// Block-128 Hadamard (scaled by 1/sqrt(128)); lane l owns elements 4l..4l+3 of a 128-vector.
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

__device__ __forceinline__ float4 exl3_ld_f32x4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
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

// BF16 (RNE, == f2bf_rne / f32_to_bf16_rne) x4 store.
__device__ __forceinline__ void exl3_st_bf16x4(uint16_t* dst, float4 v) {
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

// out_is_f32 ? F32 : BF16 (RNE).
__device__ __forceinline__ void exl3_st_out4(void* dst, uint64_t idx, float4 v, bool f32) {
    if (f32) {
        exl3_st_f32x4(static_cast<float*>(dst) + idx, v);
    } else {
        exl3_st_bf16x4(static_cast<uint16_t*>(dst) + idx, v);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// SIMT dot over trellis tiles (ZERO LDS). Lane accumulates 2 columns (n0, n0 + 8) x MR rows with a fixed
// `v_dot2_f32_f16` chain (k pairs r0/r0+1, then r0+8/r0+9, tile after tile); callers quad-reduce with
// __shfl_xor(1), __shfl_xor(2). Row m reads x at element offset `xrow[m]` (halves) -- rows are independent.
// ----------------------------------------------------------------------------------------------------------------
template <uint32_t KB, uint32_t MR, bool M24>
__device__ __forceinline__ void exl3_dot_one(uint32_t m0, uint32_t m1, const Exl3Mul1Lane& lm, uint32_t lane,
                                             const __half* __restrict__ xk, const uint32_t (&xrow)[MR],
                                             float (&a0)[MR], float (&a1)[MR]) {
    __half2 o[4];
    exl3_mul1_tile_decode_fast<KB, M24>(m0, m1, lm, lane, o);
    if constexpr (M24) {
        // mul24 B-fragment map: o[i] = (k k0 + 2i, k0 + 2i + 1 | n = lane & 15); `xk` already points at k0 = 8 * (lane >> 4).
        // ONE column per lane -> one fixed-order 4-step `v_dot2_f32_f16` chain over 8 contiguous k (a1 is produced by
        // `exl3_col_reduce`). Same chain as `exl3_dev::exact_dot_block_128<KB, true>` (HeadScreen rescoring).
        (void)a1;
#pragma unroll
        for (uint32_t m = 0u; m < MR; ++m) {
            const __half* xp = xk + xrow[m];
            float         a  = a0[m];
            a                = exl3_fdot2(o[0], *reinterpret_cast<const __half2*>(xp), a);
            a                = exl3_fdot2(o[1], *reinterpret_cast<const __half2*>(xp + 2u), a);
            a                = exl3_fdot2(o[2], *reinterpret_cast<const __half2*>(xp + 4u), a);
            a                = exl3_fdot2(o[3], *reinterpret_cast<const __half2*>(xp + 6u), a);
            a0[m]            = a;
        }
        return;
    }
#pragma unroll
    for (uint32_t m = 0u; m < MR; ++m) {
        const __half2 xl = *reinterpret_cast<const __half2*>(xk + xrow[m]);
        const __half2 xh = *reinterpret_cast<const __half2*>(xk + xrow[m] + 8u);
        float         a  = a0[m];
        a                = exl3_fdot2(o[0], xl, a);
        a                = exl3_fdot2(o[1], xh, a);
        a0[m]            = a;
        float b          = a1[m];
        b                = exl3_fdot2(o[2], xl, b);
        b                = exl3_fdot2(o[3], xh, b);
        a1[m]            = b;
    }
}

// Software-pipelined (U = 2): tile pair (i, i + 1) is decoded / dotted while pair (i + 2, i + 3) is in flight.
template <uint32_t KB, uint32_t MR, bool M24>
__device__ __forceinline__ void exl3_dot_tiles(const uint32_t* __restrict__ trellis, uint32_t nt_cnt, uint32_t nt,
                                               uint32_t kt_total, uint32_t kt0, uint32_t kt_step,
                                               const __half* __restrict__ x, const uint32_t (&xrow)[MR],
                                               uint32_t lane, float (&a0)[MR], float (&a1)[MR]) {
    constexpr uint32_t NW = 8u * KB;
#pragma unroll
    for (uint32_t m = 0u; m < MR; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    if (kt0 >= kt_total) return;

    const Exl3Mul1Lane lm      = exl3_mul1_lane_map<KB>(lane);
    const uint32_t     r0      = M24 ? ((lane >> 4) * 8u) : ((lane & 3u) * 2u); // first k of the lane inside a tile
    const uint32_t     cnt     = (kt_total - kt0 + kt_step - 1u) / kt_step;
    const uint64_t     tstride = static_cast<uint64_t>(kt_step) * nt_cnt * NW;
    const uint64_t     xstep   = static_cast<uint64_t>(kt_step) * 16u;
    const uint32_t*    tp      = trellis + (static_cast<uint64_t>(kt0) * nt_cnt + nt) * NW;
    const __half*      xk      = x + static_cast<uint64_t>(kt0) * 16u + r0;

    uint32_t am0, am1, bm0 = 0u, bm1 = 0u;
    exl3_load_tile_words<KB>(tp, lane, am0, am1);
    if (cnt > 1u) exl3_load_tile_words<KB>(tp + tstride, lane, bm0, bm1);

    for (uint32_t i = 0u; i < cnt; i += 2u) {
        uint32_t nam0 = 0u, nam1 = 0u, nbm0 = 0u, nbm1 = 0u;
        if (i + 2u < cnt) exl3_load_tile_words<KB>(tp + static_cast<uint64_t>(i + 2u) * tstride, lane, nam0, nam1);
        if (i + 3u < cnt) exl3_load_tile_words<KB>(tp + static_cast<uint64_t>(i + 3u) * tstride, lane, nbm0, nbm1);
        exl3_dot_one<KB, MR, M24>(am0, am1, lm, lane, xk + static_cast<uint64_t>(i) * xstep, xrow, a0, a1);
        if (i + 1u < cnt) {
            exl3_dot_one<KB, MR, M24>(bm0, bm1, lm, lane, xk + static_cast<uint64_t>(i + 1u) * xstep, xrow, a0, a1);
        }
        am0 = nam0;
        am1 = nam1;
        bm0 = nbm0;
        bm1 = nbm1;
    }
}

template <uint32_t MR>
__device__ __forceinline__ void exl3_quad_reduce(float (&a0)[MR], float (&a1)[MR]) {
#pragma unroll
    for (uint32_t m = 0u; m < MR; ++m) {
        a0[m] += __shfl_xor(a0[m], 1, 32);
        a0[m] += __shfl_xor(a0[m], 2, 32);
        a1[m] += __shfl_xor(a1[m], 1, 32);
        a1[m] += __shfl_xor(a1[m], 2, 32);
    }
}

// Codebook-aware column reduce of the per-lane `exl3_dot_tiles` accumulators. Result (both codebooks): lanes with
// `(lane & 3) == 0` hold a0[m] = column `lane >> 2` and a1[m] = column `(lane >> 2) + 8` of the wave's 16-column tile.
//   mul1:  `exl3_quad_reduce` (unchanged).
//   mul24: lane l accumulated column `l & 15` over k-half `l >> 4`; `t = a_lo + a_hi` (`__shfl_xor(16)`, bit-identical
//          on both half-waves since IEEE addition commutes), then the two columns of the quad owner are gathered.
//          Once per kernel (never per tile), fixed order, independent per row -> rows_exact.
template <uint32_t MR, bool M24>
__device__ __forceinline__ void exl3_col_reduce(float (&a0)[MR], float (&a1)[MR], uint32_t lane) {
    if constexpr (M24) {
#pragma unroll
        for (uint32_t m = 0u; m < MR; ++m) {
            const float t = a0[m] + __shfl_xor(a0[m], 16, 32);
            a0[m]         = __shfl(t, static_cast<int>(lane >> 2), 32);
            a1[m]         = __shfl(t, static_cast<int>((lane >> 2) + 8u), 32);
        }
    } else {
        (void)lane;
        exl3_quad_reduce<MR>(a0, a1);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernels
// ----------------------------------------------------------------------------------------------------------------
template <bool M24>
__global__ void exl3_mul1_verify_kernel(__half* out) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 65536u) return;
    out[idx] = __low2half(exl3_trellis_decode2<M24>(idx, idx));
}

__global__ void exl3_bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = exl3_f32_to_half_safe(bf2f(in[i]));
    }
}

__global__ void exl3_f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = f2bf_rne(__half2float(in[i]));
    }
}

// grid = (ceil(K/128/4), min(rows, 65535)), block = 128 (4 waves, one 128-chunk per wave).
__global__ __launch_bounds__(128) void exl3_had_in_kernel(const uint16_t* __restrict__ in,
                                                          const __half* __restrict__ suh,
                                                          __half* __restrict__ out, uint32_t rows, uint32_t K) {
    const uint32_t chunk = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (chunk >= (K >> 7)) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c4   = chunk * 128u + lane * 4u;
    const float4   sv   = exl3_ld_f16x4(suh + c4);
    for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const uint64_t base = static_cast<uint64_t>(r) * K + c4;
        const float4   xv   = exl3_ld_bf16x4(in + base);
        const float4   v    = make_float4(xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w);
        exl3_st_f16x4(out + base, exl3_had128_sg(v, lane));
    }
}

// grid = (ceil(N/128/4), min(rows, 65535)), block = 128.
__global__ __launch_bounds__(128) void exl3_had_out_kernel(const __half* __restrict__ in,
                                                           const __half* __restrict__ svh, void* out,
                                                           uint32_t rows, uint32_t N, uint32_t out_is_f32) {
    const uint32_t chunk = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (chunk >= (N >> 7)) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c4   = chunk * 128u + lane * 4u;
    const float4   sv   = exl3_ld_f16x4(svh + c4);
    for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const uint64_t base = static_cast<uint64_t>(r) * N + c4;
        const float4   h    = exl3_had128_sg(exl3_ld_f16x4(in + base), lane);
        exl3_st_out4(out, base, make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w), out_is_f32 != 0u);
    }
}

// In-place F32: inout[r, :] = H128(inout[r, :]) * svh. grid = (ceil(N/128/4), min(rows, 65535)), block = 128.
__global__ __launch_bounds__(128) void exl3_had_out_f32_inplace_kernel(float* inout,
                                                                       const __half* __restrict__ svh,
                                                                       uint32_t rows, uint32_t N) {
    const uint32_t chunk = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (chunk >= (N >> 7)) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c4   = chunk * 128u + lane * 4u;
    const float4   sv   = exl3_ld_f16x4(svh + c4);
    for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const uint64_t base = static_cast<uint64_t>(r) * N + c4;
        const float4   h    = exl3_had128_sg(exl3_ld_f32x4(inout + base), lane);
        exl3_st_f32x4(inout + base, make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
    }
}

// Linear GEMV (SK == 1), MR_CAP row slots, `M_rows <= MR_CAP` live rows. grid = (N/128), block = 256: wave = n-tile.
// Padded slots (m >= M_rows) re-read row 0 (valid memory, result discarded).
template <uint32_t KB, uint32_t MR, bool M24>
__global__ __launch_bounds__(256) void exl3_gemv_mr_kernel(const __half* __restrict__ x_rot,
                                                           const uint32_t* __restrict__ trellis,
                                                           const __half* __restrict__ svh, void* y, uint32_t K,
                                                           uint32_t N, uint32_t M_rows, uint32_t out_is_f32) {
    const uint32_t nb = blockIdx.x;
    if (nb >= (N >> 7)) return;
    __shared__ __attribute__((aligned(16))) float sm[MR * 128];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t xrow[MR];
#pragma unroll
    for (uint32_t m = 0u; m < MR; ++m) {
        xrow[m] = ((m < M_rows) ? m : 0u) * K;
    }
    float a0[MR], a1[MR];
    exl3_dot_tiles<KB, MR, M24>(trellis, N >> 4, nb * 8u + wave, K >> 4, 0u, 1u, x_rot, xrow, lane, a0, a1);
    exl3_col_reduce<MR, M24>(a0, a1, lane);
    if ((lane & 3u) == 0u) {
#pragma unroll
        for (uint32_t m = 0u; m < MR; ++m) {
            sm[m * 128u + wave * 16u + (lane >> 2)]      = a0[m];
            sm[m * 128u + wave * 16u + (lane >> 2) + 8u] = a1[m];
        }
    }
    exl3_lds_barrier();
    const uint32_t c4 = lane * 4u;
    const float4   sv = exl3_ld_f16x4(svh + nb * 128u + c4);
    for (uint32_t r = wave; r < M_rows; r += 8u) {
        const float4 p = *reinterpret_cast<const float4*>(&sm[r * 128u + c4]);
        const float4 h = exl3_had128_sg(p, lane);
        exl3_st_out4(y, static_cast<uint64_t>(r) * N + nb * 128u + c4,
                     make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w), out_is_f32 != 0u);
    }
}

// Split-K GEMV partials (SK > 1, ZERO LDS). grid = (N/128, SK), block = 256. part = F32 [SK][M_rows][N].
template <uint32_t KB, uint32_t MR, bool M24>
__global__ __launch_bounds__(256) void exl3_gemv_mr_sk_kernel(const __half* __restrict__ x_rot,
                                                              const uint32_t* __restrict__ trellis,
                                                              float* __restrict__ part, uint32_t K, uint32_t N,
                                                              uint32_t M_rows, uint32_t SK) {
    const uint32_t nb = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    if (nb >= (N >> 7) || sk >= SK) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t xrow[MR];
#pragma unroll
    for (uint32_t m = 0u; m < MR; ++m) {
        xrow[m] = ((m < M_rows) ? m : 0u) * K;
    }
    float a0[MR], a1[MR];
    exl3_dot_tiles<KB, MR, M24>(trellis, N >> 4, nb * 8u + wave, K >> 4, sk, SK, x_rot, xrow, lane, a0, a1);
    exl3_col_reduce<MR, M24>(a0, a1, lane);
    if ((lane & 3u) == 0u) {
#pragma unroll
        for (uint32_t m = 0u; m < MR; ++m) {
            if (m < M_rows) {
                float* p = part + (static_cast<uint64_t>(sk) * M_rows + m) * N + nb * 128u + wave * 16u + (lane >> 2);
                p[0]     = a0[m];
                p[8]     = a1[m];
            }
        }
    }
}

// sum_{sk = 0..SK-1} part -> H128 * svh -> out. grid = (N/128, M_rows), block = 32.
__global__ __launch_bounds__(32) void exl3_gemv_sk_reduce_had_kernel(const float* __restrict__ part,
                                                                     const __half* __restrict__ svh, void* y,
                                                                     uint32_t N, uint32_t M_rows, uint32_t SK,
                                                                     uint32_t out_is_f32) {
    const uint32_t nb = blockIdx.x;
    if (nb >= (N >> 7)) return;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t c4   = lane * 4u;
    const uint64_t base = static_cast<uint64_t>(m) * N + nb * 128u + c4;
    const uint64_t sks  = static_cast<uint64_t>(M_rows) * N;

    float4 acc = exl3_ld_f32x4(part + base);
    for (uint32_t s = 1u; s < SK; ++s) {
        const float4 v = exl3_ld_f32x4(part + static_cast<uint64_t>(s) * sks + base);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const float4 h  = exl3_had128_sg(acc, lane);
    const float4 sv = exl3_ld_f16x4(svh + nb * 128u + c4);
    exl3_st_out4(y, base, make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w), out_is_f32 != 0u);
}

// Plain trellis decode -> row-major [K, n_count] FP16. grid = (K/16, ceil(n_count/16/8)), block = 256.
template <uint32_t KB, bool M24>
__global__ __launch_bounds__(256) void exl3_reconstruct_kernel(const uint32_t* __restrict__ trellis,
                                                               __half* __restrict__ out, uint32_t K, uint32_t N,
                                                               uint32_t n_begin, uint32_t n_count) {
    constexpr uint32_t NW = 8u * KB;
    const uint32_t     kt = blockIdx.x;
    if (kt >= (K >> 4)) return;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ntl  = blockIdx.y * 8u + wave;
    if (ntl >= (n_count >> 4)) return;
    const uint32_t nt = (n_begin >> 4) + ntl;

    const uint32_t* tp = trellis + (static_cast<uint64_t>(kt) * (N >> 4) + nt) * NW;
    uint32_t        m0, m1;
    exl3_load_tile_words<KB>(tp, lane, m0, m1);
    const Exl3Mul1Lane lm = exl3_mul1_lane_map<KB>(lane);
    __half2            o[4];
    exl3_mul1_tile_decode_fast<KB, M24>(m0, m1, lm, lane, o);

    if constexpr (M24) {
        // mul24 B-fragment map: o[i] = (k kq + 2i, kq + 2i + 1 | n = lane & 15), kq = 8 * (lane >> 4).
        const uint32_t kq = kt * 16u + (lane >> 4) * 8u;
        const uint32_t nq = ntl * 16u + (lane & 15u);
        __half*        c0 = out + static_cast<uint64_t>(kq) * n_count + nq;
        const uint64_t sq = n_count;
        c0[0]             = __low2half(o[0]);
        c0[sq]            = __high2half(o[0]);
        c0[2u * sq]       = __low2half(o[1]);
        c0[3u * sq]       = __high2half(o[1]);
        c0[4u * sq]       = __low2half(o[2]);
        c0[5u * sq]       = __high2half(o[2]);
        c0[6u * sq]       = __low2half(o[3]);
        c0[7u * sq]       = __high2half(o[3]);
        return;
    }
    const uint32_t k0 = kt * 16u + (lane & 3u) * 2u;
    const uint32_t n0 = ntl * 16u + (lane >> 2);
    const uint32_t n1 = n0 + 8u;
    __half*        r0 = out + static_cast<uint64_t>(k0) * n_count;
    const uint64_t s  = n_count;
    r0[n0]                 = __low2half(o[0]);
    r0[s + n0]             = __high2half(o[0]);
    r0[8u * s + n0]        = __low2half(o[1]);
    r0[9u * s + n0]        = __high2half(o[1]);
    r0[n1]                 = __low2half(o[2]);
    r0[s + n1]             = __high2half(o[2]);
    r0[8u * s + n1]        = __low2half(o[3]);
    r0[9u * s + n1]        = __high2half(o[3]);
}

// ----------------------------------------------------------------------------------------------------------------
// MoE SIMT
//
// Bucket header (first 4096 B of ws, uint32 words; built only when M >= 2 && E <= 256 && P <= 256):
//   [0] = T (tile count), [1] = n_valid, [256 + pos] = pair index at sorted position `pos` (valid pairs first, by
//   expert id then pair index; invalid pairs last), [512 + i] = tile word (e | start << 10 | len << 20), len in
//   {1, 2, 4, 8}, covering sorted positions [start, start + len) of expert e.
// Direct mode (hdr == nullptr): pos == pair, one row per block.
// All per-row arithmetic is independent of grouping -> rows_exact.
// ----------------------------------------------------------------------------------------------------------------
constexpr uint32_t kExl3HdrBytes   = 4096u;
constexpr uint32_t kExl3HdrSorted  = 256u;
constexpr uint32_t kExl3HdrTiles   = 512u;

// Deterministic (no atomics) 1-block bucketing. block = 256, P <= 256, E <= 256.
__global__ __launch_bounds__(256) void exl3_moe_small_bucket_kernel(const int32_t* __restrict__ ids,
                                                                    uint32_t* hdr, uint32_t E, uint32_t P) {
    __shared__ int32_t  sid[256];
    __shared__ uint32_t sn[256];
    const uint32_t      t = threadIdx.x;
    int32_t             v = -1;
    if (t < P) v = ids[t];
    sid[t] = v;
    exl3_lds_barrier();

    const bool     in_range = t < P;
    const uint32_t e        = static_cast<uint32_t>(sid[t]);
    const bool     valid    = in_range && sid[t] >= 0 && e < E;

    uint32_t lt = 0u, eq_before = 0u, eq_total = 0u, nvalid = 0u, inv_before = 0u;
    if (in_range) {
        for (uint32_t u = 0u; u < P; ++u) {
            const int32_t  s  = sid[u];
            const uint32_t su = static_cast<uint32_t>(s);
            const bool     sv = (s >= 0) && (su < E);
            nvalid += sv ? 1u : 0u;
            lt += (sv && valid && su < e) ? 1u : 0u;
            eq_total += (sv && valid && su == e) ? 1u : 0u;
            eq_before += (sv && valid && su == e && u < t) ? 1u : 0u;
            inv_before += (!sv && u < t) ? 1u : 0u;
        }
        const uint32_t pos = valid ? (lt + eq_before) : (nvalid + inv_before);
        hdr[kExl3HdrSorted + pos] = t;
    }
    const bool     first = valid && eq_before == 0u;
    const uint32_t cnt   = eq_total;
    sn[t]                = first ? ((cnt >> 3) + __popc(cnt & 7u)) : 0u;
    exl3_lds_barrier();

    if (first) {
        uint32_t idx = 0u;
        for (uint32_t u = 0u; u < t; ++u) idx += sn[u];
        uint32_t start = lt;
        for (uint32_t i = 0u; i < (cnt >> 3); ++i) {
            hdr[kExl3HdrTiles + idx] = e | (start << 10) | (8u << 20);
            ++idx;
            start += 8u;
        }
        const uint32_t rem = cnt & 7u;
        if ((rem & 4u) != 0u) {
            hdr[kExl3HdrTiles + idx] = e | (start << 10) | (4u << 20);
            ++idx;
            start += 4u;
        }
        if ((rem & 2u) != 0u) {
            hdr[kExl3HdrTiles + idx] = e | (start << 10) | (2u << 20);
            ++idx;
            start += 2u;
        }
        if ((rem & 1u) != 0u) {
            hdr[kExl3HdrTiles + idx] = e | (start << 10) | (1u << 20);
        }
    }
    if (t == 0u) {
        uint32_t total = 0u;
        for (uint32_t u = 0u; u < 256u; ++u) total += sn[u];
        hdr[0] = total;
        hdr[1] = nvalid;
    }
}

// Per-pair rotated activations. xrot = [2 (gate, up)][P][K] indexed by sorted position (pos == pair when hdr ==
// nullptr). Invalid pairs: mid[pair, :] = 0 (never read by the dot kernels). grid = (ceil(K/128/4), P), block = 128.
__global__ __launch_bounds__(128) void exl3_moe_rot_kernel(const uint16_t* __restrict__ x,
                                                           const int32_t* __restrict__ ids,
                                                           const uint32_t* hdr, const __half* __restrict__ gsuh,
                                                           const __half* __restrict__ usuh,
                                                           __half* __restrict__ xrot, __half* __restrict__ mid,
                                                           uint32_t E, uint32_t K, uint32_t I, uint32_t topk,
                                                           uint32_t P) {
    const uint32_t pos  = blockIdx.y;
    uint32_t       pair = pos;
    if (hdr != nullptr) pair = hdr[kExl3HdrSorted + pos];
    const int32_t  eid   = ids[pair];
    const bool     valid = eid >= 0 && static_cast<uint32_t>(eid) < E;
    if (!valid) {
        if (blockIdx.x == 0u) {
            for (uint32_t c = threadIdx.x * 4u; c < I; c += 512u) {
                exl3_st_f16x4(mid + static_cast<uint64_t>(pair) * I + c, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        }
        return;
    }
    const uint32_t chunk = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (chunk >= (K >> 7)) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c4   = chunk * 128u + lane * 4u;
    __half*        og   = xrot + static_cast<uint64_t>(pos) * K + c4;
    __half*        ou   = xrot + (static_cast<uint64_t>(P) + pos) * K + c4;
    const uint32_t e    = static_cast<uint32_t>(eid);
    const float4   xv   = exl3_ld_bf16x4(x + static_cast<uint64_t>(pair / topk) * K + c4);
    const float4   sg   = exl3_ld_f16x4(gsuh + static_cast<uint64_t>(e) * K + c4);
    const float4   su   = exl3_ld_f16x4(usuh + static_cast<uint64_t>(e) * K + c4);
    exl3_st_f16x4(og, exl3_had128_sg(make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w), lane));
    exl3_st_f16x4(ou, exl3_had128_sg(make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w), lane));
}

// gate/up/down-suh epilogue shared by the SK == 1 (LDS) and SK > 1 (reduce) paths:
//   mid = H128( silu(H(gs) * svg) * (H(us) * svu) * dsuh )   (gs, us = raw summed trellis dots)
__device__ __forceinline__ float4 exl3_moe_act_epi(float4 gs, float4 us, const __half* svg, const __half* svu,
                                                   const __half* dsuh, uint64_t eo, uint32_t lane) {
    const float4 hg  = exl3_had128_sg(gs, lane);
    const float4 hu  = exl3_had128_sg(us, lane);
    const float4 sg  = exl3_ld_f16x4(svg + eo);
    const float4 su  = exl3_ld_f16x4(svu + eo);
    const float4 sd  = exl3_ld_f16x4(dsuh + eo);
    const float4 act = make_float4(exl3_silu(hg.x * sg.x) * (hu.x * su.x) * sd.x,
                                   exl3_silu(hg.y * sg.y) * (hu.y * su.y) * sd.y,
                                   exl3_silu(hg.z * sg.z) * (hu.z * su.z) * sd.z,
                                   exl3_silu(hg.w * sg.w) * (hu.w * su.w) * sd.w);
    return exl3_had128_sg(act, lane);
}

// w13 body for R rows (rows at sorted positions start .. start + R - 1 of expert e). block = 512: waves 0..7 gate
// n-tiles, 8..15 up n-tiles; interleaved split-K slice `sk` of `SK`.
template <uint32_t KBG, uint32_t KBU, uint32_t R, bool M24>
__device__ __forceinline__ void exl3_moe_w13_rows(
    const __half* __restrict__ xrot, const uint32_t* hdr, const uint32_t* __restrict__ tg,
    const uint32_t* __restrict__ tu, const __half* __restrict__ svg, const __half* __restrict__ svu,
    const __half* __restrict__ dsuh, __half* __restrict__ mid, float* __restrict__ part, float* sm, uint32_t e,
    uint32_t start, uint32_t K, uint32_t I, uint32_t P, uint32_t nb, uint32_t sk, uint32_t SK) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = wave & 7u;
    const uint32_t g    = wave >> 3;
    const uint32_t KT   = K >> 4;
    const uint32_t NTc  = I >> 4;

    uint32_t xrow[R];
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        xrow[r] = (start + r) * K;
    }
    const __half* x = xrot + static_cast<uint64_t>(g) * P * K;
    float         a0[R], a1[R];
    if (g == 0u) {
        exl3_dot_tiles<KBG, R, M24>(tg + static_cast<uint64_t>(e) * KT * NTc * (8u * KBG), NTc, nb * 8u + wn, KT, sk,
                                    SK, x, xrow, lane, a0, a1);
    } else {
        exl3_dot_tiles<KBU, R, M24>(tu + static_cast<uint64_t>(e) * KT * NTc * (8u * KBU), NTc, nb * 8u + wn, KT, sk,
                                    SK, x, xrow, lane, a0, a1);
    }
    exl3_col_reduce<R, M24>(a0, a1, lane);

    if (SK > 1u) {
        // F32 partials [SK][2][P][I] indexed by sorted position (ZERO LDS use).
        if ((lane & 3u) == 0u) {
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) {
                float* p = part + ((static_cast<uint64_t>(sk) * 2u + g) * P + start + r) * I + nb * 128u + wn * 16u +
                           (lane >> 2);
                p[0] = a0[r];
                p[8] = a1[r];
            }
        }
        return;
    }

    if ((lane & 3u) == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            sm[(g * R + r) * 128u + wn * 16u + (lane >> 2)]      = a0[r];
            sm[(g * R + r) * 128u + wn * 16u + (lane >> 2) + 8u] = a1[r];
        }
    }
    exl3_lds_barrier();
    if (wave < R) {
        const uint32_t c4   = lane * 4u;
        uint32_t       pair = start + wave;
        if (hdr != nullptr) pair = hdr[kExl3HdrSorted + start + wave];
        const float4 gs = *reinterpret_cast<const float4*>(&sm[(0u * R + wave) * 128u + c4]);
        const float4 us = *reinterpret_cast<const float4*>(&sm[(1u * R + wave) * 128u + c4]);
        const uint64_t eo = static_cast<uint64_t>(e) * I + nb * 128u + c4;
        exl3_st_f16x4(mid + static_cast<uint64_t>(pair) * I + nb * 128u + c4,
                      exl3_moe_act_epi(gs, us, svg, svu, dsuh, eo, lane));
    }
}

// MoE w13: grid = (I/128, tiles or P, SK), block = 512.
template <uint32_t KBG, uint32_t KBU, bool M24>
__global__ __launch_bounds__(512) void exl3_moe_simt_w13_kernel(
    const __half* __restrict__ xrot, const int32_t* __restrict__ ids, const uint32_t* hdr,
    const uint32_t* __restrict__ tg, const uint32_t* __restrict__ tu, const __half* __restrict__ svg,
    const __half* __restrict__ svu, const __half* __restrict__ dsuh, __half* __restrict__ mid,
    float* __restrict__ part, uint32_t E, uint32_t K, uint32_t I, uint32_t P, uint32_t SK) {
    const uint32_t nb = blockIdx.x;
    const uint32_t sk = blockIdx.z;
    if (nb >= (I >> 7) || sk >= SK) return;
    const uint32_t ty = blockIdx.y;
    uint32_t       e, start, len;
    if (hdr != nullptr) {
        if (ty >= hdr[0]) return;
        const uint32_t tw = hdr[kExl3HdrTiles + ty];
        e                 = tw & 1023u;
        start             = (tw >> 10) & 1023u;
        len               = tw >> 20;
    } else {
        const int32_t eid = ids[ty];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) return;
        e     = static_cast<uint32_t>(eid);
        start = ty;
        len   = 1u;
    }
    __shared__ __attribute__((aligned(16))) float sm[2 * 8 * 128];
    switch (len) {
        case 8u:
            exl3_moe_w13_rows<KBG, KBU, 8u, M24>(xrot, hdr, tg, tu, svg, svu, dsuh, mid, part, sm, e, start, K, I, P,
                                                 nb, sk, SK);
            break;
        case 4u:
            exl3_moe_w13_rows<KBG, KBU, 4u, M24>(xrot, hdr, tg, tu, svg, svu, dsuh, mid, part, sm, e, start, K, I, P,
                                                 nb, sk, SK);
            break;
        case 2u:
            exl3_moe_w13_rows<KBG, KBU, 2u, M24>(xrot, hdr, tg, tu, svg, svu, dsuh, mid, part, sm, e, start, K, I, P,
                                                 nb, sk, SK);
            break;
        default:
            exl3_moe_w13_rows<KBG, KBU, 1u, M24>(xrot, hdr, tg, tu, svg, svu, dsuh, mid, part, sm, e, start, K, I, P,
                                                 nb, sk, SK);
            break;
    }
}

// SK_W13 > 1: sum partials (fixed sk order) -> shared epilogue -> mid. grid = (I/128, P), block = 32.
__global__ __launch_bounds__(32) void exl3_moe_w13_reduce_act_kernel(
    const float* __restrict__ part, const int32_t* __restrict__ ids, const uint32_t* hdr,
    const __half* __restrict__ svg, const __half* __restrict__ svu, const __half* __restrict__ dsuh,
    __half* __restrict__ mid, uint32_t E, uint32_t I, uint32_t P, uint32_t SK) {
    const uint32_t nb = blockIdx.x;
    if (nb >= (I >> 7)) return;
    const uint32_t pos  = blockIdx.y;
    uint32_t       pair = pos;
    if (hdr != nullptr) pair = hdr[kExl3HdrSorted + pos];
    const int32_t eid = ids[pair];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return; // mid zeroed by the rot kernel
    const uint32_t e    = static_cast<uint32_t>(eid);
    const uint32_t lane = threadIdx.x;
    const uint32_t c4   = lane * 4u;
    const uint64_t pi   = static_cast<uint64_t>(P) * I;
    const uint64_t base = static_cast<uint64_t>(pos) * I + nb * 128u + c4;

    float4 gs = exl3_ld_f32x4(part + base);
    float4 us = exl3_ld_f32x4(part + pi + base);
    for (uint32_t s = 1u; s < SK; ++s) {
        const float4 g = exl3_ld_f32x4(part + (static_cast<uint64_t>(s) * 2u) * pi + base);
        const float4 u = exl3_ld_f32x4(part + (static_cast<uint64_t>(s) * 2u + 1u) * pi + base);
        gs.x += g.x;
        gs.y += g.y;
        gs.z += g.z;
        gs.w += g.w;
        us.x += u.x;
        us.y += u.y;
        us.z += u.z;
        us.w += u.w;
    }
    const uint64_t eo = static_cast<uint64_t>(e) * I + nb * 128u + c4;
    exl3_st_f16x4(mid + static_cast<uint64_t>(pair) * I + nb * 128u + c4,
                  exl3_moe_act_epi(gs, us, svg, svu, dsuh, eo, lane));
}

// w2 body for R rows. block = 512: wave = (g << 3) | wn, g = interleaved split-K group (2), same for every R.
template <uint32_t KB, uint32_t R, bool M24>
__device__ __forceinline__ void exl3_moe_w2_rows(const __half* __restrict__ mid, const uint32_t* hdr,
                                                 const float* __restrict__ wts, const uint32_t* __restrict__ td,
                                                 const __half* __restrict__ svd, float* __restrict__ ypair,
                                                 float* sm, uint32_t e, uint32_t start, uint32_t I, uint32_t N,
                                                 uint32_t nb) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = wave & 7u;
    const uint32_t g    = wave >> 3;
    const uint32_t KT   = I >> 4;
    const uint32_t NTc  = N >> 4;

    uint32_t xrow[R];
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        uint32_t pr = start + r;
        if (hdr != nullptr) pr = hdr[kExl3HdrSorted + start + r];
        xrow[r] = pr * I;
    }
    float a0[R], a1[R];
    exl3_dot_tiles<KB, R, M24>(td + static_cast<uint64_t>(e) * KT * NTc * (8u * KB), NTc, nb * 8u + wn, KT, g, 2u,
                               mid, xrow, lane, a0, a1);
    exl3_col_reduce<R, M24>(a0, a1, lane);
    if ((lane & 3u) == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            sm[(g * R + r) * 128u + wn * 16u + (lane >> 2)]      = a0[r];
            sm[(g * R + r) * 128u + wn * 16u + (lane >> 2) + 8u] = a1[r];
        }
    }
    exl3_lds_barrier();
    if (wave < R) {
        const uint32_t c4   = lane * 4u;
        uint32_t       pair = start + wave;
        if (hdr != nullptr) pair = hdr[kExl3HdrSorted + start + wave];
        const float4 p  = *reinterpret_cast<const float4*>(&sm[(0u * R + wave) * 128u + c4]);
        const float4 q  = *reinterpret_cast<const float4*>(&sm[(1u * R + wave) * 128u + c4]);
        const float4 h  = exl3_had128_sg(make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w), lane);
        const float4 sv = exl3_ld_f16x4(svd + static_cast<uint64_t>(e) * N + nb * 128u + c4);
        const float  wt = wts[pair];
        exl3_st_f32x4(ypair + static_cast<uint64_t>(pair) * N + nb * 128u + c4,
                      make_float4((h.x * sv.x) * wt, (h.y * sv.y) * wt, (h.z * sv.z) * wt, (h.w * sv.w) * wt));
    }
}

// MoE w2: y_pair[pair, :] = H(z) * svh * wt (F32). grid = (N/128, tiles or P), block = 512.
template <uint32_t KB, bool M24>
__global__ __launch_bounds__(512) void exl3_moe_simt_w2_kernel(
    const __half* __restrict__ mid, const int32_t* __restrict__ ids, const uint32_t* hdr,
    const float* __restrict__ wts, const uint32_t* __restrict__ td, const __half* __restrict__ svd,
    float* __restrict__ ypair, uint32_t E, uint32_t I, uint32_t N) {
    const uint32_t nb = blockIdx.x;
    if (nb >= (N >> 7)) return;
    const uint32_t ty = blockIdx.y;
    uint32_t       e, start, len;
    if (hdr != nullptr) {
        if (ty >= hdr[0]) return;
        const uint32_t tw = hdr[kExl3HdrTiles + ty];
        e                 = tw & 1023u;
        start             = (tw >> 10) & 1023u;
        len               = tw >> 20;
    } else {
        const int32_t eid = ids[ty];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) return; // combine skips invalid pairs
        e     = static_cast<uint32_t>(eid);
        start = ty;
        len   = 1u;
    }
    __shared__ __attribute__((aligned(16))) float sm[2 * 8 * 128];
    switch (len) {
        case 8u: exl3_moe_w2_rows<KB, 8u, M24>(mid, hdr, wts, td, svd, ypair, sm, e, start, I, N, nb); break;
        case 4u: exl3_moe_w2_rows<KB, 4u, M24>(mid, hdr, wts, td, svd, ypair, sm, e, start, I, N, nb); break;
        case 2u: exl3_moe_w2_rows<KB, 2u, M24>(mid, hdr, wts, td, svd, ypair, sm, e, start, I, N, nb); break;
        default: exl3_moe_w2_rows<KB, 1u, M24>(mid, hdr, wts, td, svd, ypair, sm, e, start, I, N, nb); break;
    }
}

// Deterministic combine: y[m, c] = sum_{t = 0..topk-1} ypair[m * topk + t, c]. float4 per thread.
// grid = (ceil(N/4/256), M), block = 256.
__global__ __launch_bounds__(256) void exl3_moe_combine_kernel(const float* __restrict__ ypair,
                                                               const int32_t* __restrict__ ids, void* y,
                                                               uint32_t E, uint32_t N, uint32_t topk,
                                                               uint32_t out_is_f32) {
    const uint32_t c = (blockIdx.x * 256u + threadIdx.x) * 4u;
    if (c >= N) return;
    const uint32_t m   = blockIdx.y;
    float4         acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t t = 0u; t < topk; ++t) {
        const uint64_t pair = static_cast<uint64_t>(m) * topk + t;
        const int32_t  eid  = ids[pair];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
        const float4 v = exl3_ld_f32x4(ypair + pair * N + c);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    exl3_st_out4(y, static_cast<uint64_t>(m) * N + c, acc, out_is_f32 != 0u);
}

// ----------------------------------------------------------------------------------------------------------------
// Host helpers
// ----------------------------------------------------------------------------------------------------------------
inline hipStream_t exl3_stream(void* s) {
    return static_cast<hipStream_t>(s);
}

inline uint64_t exl3_align256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

inline bool exl3_kbits_ok(uint32_t kb) noexcept {
    return kb == 4u || kb == 5u || kb == 6u || kb == 8u;
}

// MoE experts (SIMT w13 / w2): k_bits in {4, 5, 6}.
inline bool exl3_moe_kbits_ok(uint32_t kb) noexcept {
    return kb == 4u || kb == 5u || kb == 6u;
}

// 2u = mul1, 3u = EXL3-INT8 mul24.
inline bool exl3_codebook_ok(uint8_t cb) noexcept {
    return cb == kExl3CodebookMul1 || cb == kExl3CodebookMul24;
}

// w13 gate / up pairs: same k_bits for {4, 5, 6}, plus the legacy mixed (4, 5) / (5, 4).
inline bool exl3_moe_pair_ok(uint32_t kg, uint32_t ku) noexcept {
    return (kg == ku && exl3_moe_kbits_ok(kg)) || (kg == 4u && ku == 5u) || (kg == 5u && ku == 4u);
}

// [P25-W4] k_bits 3 (3bpw, 24 words = 96 B / tile) exists for the EXL3-INT8 `mul24` codebook only (the only packer that emits
// it, `tools/pack_qwen4_3bpw_moe.py`): dense / reconstruct / MoE w2 accept (3, mul24), MoE w13 only the uniform pair (3, 3).
// `mul1` + k_bits 3 (and any mixed 3 / x pair) stays a silent no-op: never instantiated, never decoded as another width.
inline bool exl3_kb3_ok(uint32_t kb, uint8_t cb) noexcept {
    return kb == 3u && cb == kExl3CodebookMul24;
}

// Deterministic split-K factor from (K, N) only (never M).
inline uint32_t exl3_gemv_sk(uint32_t K, uint32_t N, bool has_scratch) noexcept {
    const uint32_t nb = N >> 7;
    if (!has_scratch || nb == 0u || nb >= 64u || N > 4096u) return 1u;
    uint32_t sk   = (64u + nb - 1u) / nb;
    const uint32_t kcap = (K >> 4) / 4u;
    if (kcap < sk) sk = kcap;
    if (sk > 16u) sk = 16u;
    return sk < 1u ? 1u : sk;
}

// Deterministic w13 split-K from (K, I) only.
inline uint32_t exl3_moe_w13_sk(uint32_t K, uint32_t I) noexcept {
    return (I <= 256u && (K >> 4) >= 16u) ? 4u : ((I <= 512u && (K >> 4) >= 8u) ? 2u : 1u);
}

template <uint32_t KB, uint32_t MR, bool M24>
void exl3_launch_gemv_t(hipStream_t s, const __half* xr, const Exl3LinearView& w, void* y, bool f32,
                        uint32_t m_rows, uint32_t sk, float* part) {
    const uint32_t nbk = w.N >> 7;
    const uint32_t* tr = static_cast<const uint32_t*>(w.trellis_i16);
    if (sk <= 1u) {
        const uint32_t gx = avoid_2048_wave_stall(nbk, 1u, 256u);
        exl3_gemv_mr_kernel<KB, MR, M24><<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, s>>>(
            xr, tr, static_cast<const __half*>(w.svh_f16), y, w.K, w.N, m_rows, f32 ? 1u : 0u);
    } else {
        const uint32_t gx = avoid_2048_wave_stall(nbk, sk, 256u);
        exl3_gemv_mr_sk_kernel<KB, MR, M24><<<dim3(gx, sk, 1), dim3(256, 1, 1), 0, s>>>(xr, tr, part, w.K, w.N,
                                                                                        m_rows, sk);
        const uint32_t gr = avoid_2048_wave_stall(nbk, m_rows, 32u);
        exl3_gemv_sk_reduce_had_kernel<<<dim3(gr, m_rows, 1), dim3(32, 1, 1), 0, s>>>(
            part, static_cast<const __half*>(w.svh_f16), y, w.N, m_rows, sk, f32 ? 1u : 0u);
    }
}

template <uint32_t KB, bool M24>
void exl3_launch_gemv_kb(hipStream_t s, uint32_t cap, const __half* xr, const Exl3LinearView& w, void* y, bool f32,
                         uint32_t m_rows, uint32_t sk, float* part) {
    switch (cap) {
        case 16u: exl3_launch_gemv_t<KB, 16u, M24>(s, xr, w, y, f32, m_rows, sk, part); break;
        case 8u: exl3_launch_gemv_t<KB, 8u, M24>(s, xr, w, y, f32, m_rows, sk, part); break;
        case 4u: exl3_launch_gemv_t<KB, 4u, M24>(s, xr, w, y, f32, m_rows, sk, part); break;
        case 2u: exl3_launch_gemv_t<KB, 2u, M24>(s, xr, w, y, f32, m_rows, sk, part); break;
        default: exl3_launch_gemv_t<KB, 1u, M24>(s, xr, w, y, f32, m_rows, sk, part); break;
    }
}

// k_bits dispatch for one codebook (callers validated `exl3_kbits_ok`).
template <bool M24>
void exl3_launch_gemv_cb(hipStream_t s, uint32_t kbits, uint32_t cap, const __half* xr, const Exl3LinearView& w,
                         void* y, bool f32, uint32_t m_rows, uint32_t sk, float* part) {
    switch (kbits) {
        case 3u: // [P25-W4] `mul24` only (callers validated `exl3_kb3_ok`)
            if constexpr (M24) exl3_launch_gemv_kb<3u, true>(s, cap, xr, w, y, f32, m_rows, sk, part);
            break;
        case 4u: exl3_launch_gemv_kb<4u, M24>(s, cap, xr, w, y, f32, m_rows, sk, part); break;
        case 5u: exl3_launch_gemv_kb<5u, M24>(s, cap, xr, w, y, f32, m_rows, sk, part); break;
        case 6u: exl3_launch_gemv_kb<6u, M24>(s, cap, xr, w, y, f32, m_rows, sk, part); break;
        case 8u: exl3_launch_gemv_kb<8u, M24>(s, cap, xr, w, y, f32, m_rows, sk, part); break;
        default: break;
    }
}

template <uint32_t KB, bool M24>
void exl3_launch_reconstruct_kb(hipStream_t s, const Exl3LinearView& w, __half* out, uint32_t n_begin,
                                uint32_t n_count) {
    const uint32_t gy = ((n_count >> 4) + 7u) >> 3;
    const uint32_t gx = avoid_2048_wave_stall(w.K >> 4, gy, 256u);
    exl3_reconstruct_kernel<KB, M24><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, s>>>(
        static_cast<const uint32_t*>(w.trellis_i16), out, w.K, w.N, n_begin, n_count);
}

template <bool M24>
void exl3_launch_reconstruct_cb(hipStream_t s, const Exl3LinearView& w, __half* out, uint32_t n_begin,
                                uint32_t n_count) {
    switch (w.k_bits) {
        case 3u: // [P25-W4] `mul24` only (callers validated `exl3_kb3_ok`)
            if constexpr (M24) exl3_launch_reconstruct_kb<3u, true>(s, w, out, n_begin, n_count);
            break;
        case 4u: exl3_launch_reconstruct_kb<4u, M24>(s, w, out, n_begin, n_count); break;
        case 5u: exl3_launch_reconstruct_kb<5u, M24>(s, w, out, n_begin, n_count); break;
        case 6u: exl3_launch_reconstruct_kb<6u, M24>(s, w, out, n_begin, n_count); break;
        case 8u: exl3_launch_reconstruct_kb<8u, M24>(s, w, out, n_begin, n_count); break;
        default: break;
    }
}

template <uint32_t KBG, uint32_t KBU, bool M24>
void exl3_launch_w13_t(hipStream_t s, const __half* xrot, const int32_t* ids, const uint32_t* hdr,
                       const Exl3MoeGroupView& g, const Exl3MoeGroupView& u, const __half* dsuh, __half* mid,
                       float* part, uint32_t P, uint32_t sk) {
    const uint32_t gx = avoid_2048_wave_stall(g.N >> 7, P * sk, 512u);
    exl3_moe_simt_w13_kernel<KBG, KBU, M24><<<dim3(gx, P, sk), dim3(512, 1, 1), 0, s>>>(
        xrot, ids, hdr, static_cast<const uint32_t*>(g.trellis_i16), static_cast<const uint32_t*>(u.trellis_i16),
        static_cast<const __half*>(g.svh_f16), static_cast<const __half*>(u.svh_f16), dsuh, mid, part, g.E, g.K, g.N,
        P, sk);
}

// w13 gate/up dispatch for one codebook (callers validated `exl3_moe_pair_ok`).
template <bool M24>
void exl3_launch_w13_cb(hipStream_t s, const __half* xrot, const int32_t* ids, const uint32_t* hdr,
                        const Exl3MoeGroupView& g, const Exl3MoeGroupView& u, const __half* dsuh, __half* mid,
                        float* part, uint32_t P, uint32_t sk) {
    if (g.k_bits == 4u && u.k_bits == 4u) exl3_launch_w13_t<4u, 4u, M24>(s, xrot, ids, hdr, g, u, dsuh, mid, part, P, sk);
    else if (g.k_bits == 4u && u.k_bits == 5u) exl3_launch_w13_t<4u, 5u, M24>(s, xrot, ids, hdr, g, u, dsuh, mid, part, P, sk);
    else if (g.k_bits == 5u && u.k_bits == 4u) exl3_launch_w13_t<5u, 4u, M24>(s, xrot, ids, hdr, g, u, dsuh, mid, part, P, sk);
    else if (g.k_bits == 5u && u.k_bits == 5u) exl3_launch_w13_t<5u, 5u, M24>(s, xrot, ids, hdr, g, u, dsuh, mid, part, P, sk);
    else if (g.k_bits == 6u && u.k_bits == 6u) exl3_launch_w13_t<6u, 6u, M24>(s, xrot, ids, hdr, g, u, dsuh, mid, part, P, sk);
    else if (g.k_bits == 3u && u.k_bits == 3u) { // [P25-W4] `mul24` only
        if constexpr (M24) exl3_launch_w13_t<3u, 3u, true>(s, xrot, ids, hdr, g, u, dsuh, mid, part, P, sk);
    }
}

template <uint32_t KB, bool M24>
void exl3_launch_w2_t(hipStream_t s, const __half* mid, const int32_t* ids, const uint32_t* hdr, const float* wts,
                      const Exl3MoeGroupView& d, float* ypair, uint32_t P) {
    const uint32_t gx = avoid_2048_wave_stall(d.N >> 7, P, 512u);
    exl3_moe_simt_w2_kernel<KB, M24><<<dim3(gx, P, 1), dim3(512, 1, 1), 0, s>>>(
        mid, ids, hdr, wts, static_cast<const uint32_t*>(d.trellis_i16), static_cast<const __half*>(d.svh_f16), ypair,
        d.E, d.K, d.N);
}

inline bool exl3_moe_bucketed(uint32_t M, uint32_t E, uint32_t P) noexcept {
    return M >= 2u && E <= 256u && P <= 256u;
}

} // namespace

// ================================================================================================================
// Public launchers
// ================================================================================================================
void launch_exl3_mul1_decode_verify(void* stream, void* out_f16_65536, uint8_t codebook) {
    if (!exl3_codebook_ok(codebook)) return;
    // 256 x 256 threads == exactly 2048 waves: bump (excess blocks early-exit via the idx guard).
    if (codebook == kExl3CodebookMul24) {
        exl3_mul1_verify_kernel<true><<<dim3(avoid_2048_wave_stall(256u, 1u, 256u), 1, 1), dim3(256, 1, 1), 0,
                                        exl3_stream(stream)>>>(static_cast<__half*>(out_f16_65536));
    } else {
        exl3_mul1_verify_kernel<false><<<dim3(avoid_2048_wave_stall(256u, 1u, 256u), 1, 1), dim3(256, 1, 1), 0,
                                         exl3_stream(stream)>>>(static_cast<__half*>(out_f16_65536));
    }
}

void launch_exl3_bf16_to_f16(void* stream, const void* in_bf16, void* out_f16, uint64_t num_elems) {
    if (num_elems == 0ULL) return;
    const uint64_t blocks = (num_elems + 255ULL) / 256ULL;
    const uint32_t gx     = avoid_2048_wave_stall(
        static_cast<uint32_t>(blocks < (1ULL << 20) ? blocks : (1ULL << 20)), 1u, 256u);
    exl3_bf16_to_f16_kernel<<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, exl3_stream(stream)>>>(
        static_cast<const uint16_t*>(in_bf16), static_cast<__half*>(out_f16), num_elems);
}

void launch_exl3_f16_to_bf16(void* stream, const void* in_f16, void* out_bf16, uint64_t num_elems) {
    if (num_elems == 0ULL) return;
    const uint64_t blocks = (num_elems + 255ULL) / 256ULL;
    const uint32_t gx     = avoid_2048_wave_stall(
        static_cast<uint32_t>(blocks < (1ULL << 20) ? blocks : (1ULL << 20)), 1u, 256u);
    exl3_f16_to_bf16_kernel<<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, exl3_stream(stream)>>>(
        static_cast<const __half*>(in_f16), static_cast<uint16_t*>(out_bf16), num_elems);
}

void launch_exl3_had128_bf16_to_f16(void* stream, const void* in_bf16, const void* suh_f16, void* out_f16,
                                    uint32_t rows, uint32_t K) {
    if (rows == 0u || K < 128u || (K & 127u) != 0u) return;
    const uint32_t gy = rows < 65535u ? rows : 65535u;
    const uint32_t gx = avoid_2048_wave_stall(((K >> 7) + 3u) >> 2, gy, 128u);
    exl3_had_in_kernel<<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, exl3_stream(stream)>>>(
        static_cast<const uint16_t*>(in_bf16), static_cast<const __half*>(suh_f16), static_cast<__half*>(out_f16),
        rows, K);
}

void launch_exl3_had128_out_f16(void* stream, const void* in_f16, const void* svh_f16, void* out_ptr, uint32_t rows,
                                uint32_t N, bool out_is_f32) {
    if (rows == 0u || N < 128u || (N & 127u) != 0u) return;
    const uint32_t gy = rows < 65535u ? rows : 65535u;
    const uint32_t gx = avoid_2048_wave_stall(((N >> 7) + 3u) >> 2, gy, 128u);
    exl3_had_out_kernel<<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, exl3_stream(stream)>>>(
        static_cast<const __half*>(in_f16), static_cast<const __half*>(svh_f16), out_ptr, rows, N,
        out_is_f32 ? 1u : 0u);
}

void launch_exl3_had128_out_f32_inplace(void* stream, void* inout_f32, const void* svh_f16, uint32_t rows,
                                        uint32_t N) {
    if (rows == 0u || N < 128u || (N & 127u) != 0u) return;
    const uint32_t gy = rows < 65535u ? rows : 65535u;
    const uint32_t gx = avoid_2048_wave_stall(((N >> 7) + 3u) >> 2, gy, 128u);
    exl3_had_out_f32_inplace_kernel<<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, exl3_stream(stream)>>>(
        static_cast<float*>(inout_f32), static_cast<const __half*>(svh_f16), rows, N);
}

uint64_t exl3_gemv_splitk_ws_bytes(uint32_t max_m, uint32_t max_n) noexcept {
    const uint64_t n = max_n < 4096u ? max_n : 4096u;
    return exl3_align256(16ULL * max_m * n * 4ULL);
}

void launch_exl3_gemv_mr(void* stream, const void* x_bf16, const Exl3LinearView& w, void* y_out, uint32_t M,
                         bool out_is_f32, void* x_rot_scratch_f16, void* splitk_f32_scratch) {
    if (M == 0u || !(exl3_kbits_ok(w.k_bits) || exl3_kb3_ok(w.k_bits, w.codebook)) || !exl3_codebook_ok(w.codebook) ||
        w.K < 128u || w.N < 128u || (w.K & 127u) != 0u || (w.N & 127u) != 0u) {
        return;
    }
    hipStream_t s = exl3_stream(stream);
    launch_exl3_had128_bf16_to_f16(stream, x_bf16, w.suh_f16, x_rot_scratch_f16, M, w.K);

    const __half*  xr     = static_cast<const __half*>(x_rot_scratch_f16);
    const uint64_t y_esz  = out_is_f32 ? 4ULL : 2ULL;
    const uint32_t sk     = exl3_gemv_sk(w.K, w.N, splitk_f32_scratch != nullptr);
    float*         part   = static_cast<float*>(splitk_f32_scratch);
    uint32_t       row    = 0u;
    while (row < M) {
        const uint32_t rem  = M - row;
        const uint32_t rows = rem < 16u ? rem : 16u;
        const uint32_t cap  = rows <= 1u ? 1u : (rows <= 2u ? 2u : (rows <= 4u ? 4u : (rows <= 8u ? 8u : 16u)));
        const __half*  xc   = xr + static_cast<uint64_t>(row) * w.K;
        void*          yc   = static_cast<char*>(y_out) + static_cast<uint64_t>(row) * w.N * y_esz;
        if (w.codebook == kExl3CodebookMul24) {
            exl3_launch_gemv_cb<true>(s, w.k_bits, cap, xc, w, yc, out_is_f32, rows, sk, part);
        } else {
            exl3_launch_gemv_cb<false>(s, w.k_bits, cap, xc, w, yc, out_is_f32, rows, sk, part);
        }
        row += rows;
    }
}

void launch_exl3_reconstruct_f16(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                 uint32_t n_count) {
    if (n_count == 0u || !(exl3_kbits_ok(w.k_bits) || exl3_kb3_ok(w.k_bits, w.codebook)) ||
        !exl3_codebook_ok(w.codebook) || w.K < 16u ||
        (w.K & 15u) != 0u || (n_begin & 15u) != 0u || (n_count & 15u) != 0u || n_begin + n_count > w.N) {
        return;
    }
    hipStream_t s   = exl3_stream(stream);
    __half*     out = static_cast<__half*>(out_f16_kn);
    if (w.codebook == kExl3CodebookMul24) {
        exl3_launch_reconstruct_cb<true>(s, w, out, n_begin, n_count);
    } else {
        exl3_launch_reconstruct_cb<false>(s, w, out, n_begin, n_count);
    }
}

uint64_t exl3_moe_simt_ws_bytes(uint32_t max_m, uint32_t topk, uint32_t K, uint32_t I, uint32_t E) noexcept {
    (void)E;
    const uint64_t P  = static_cast<uint64_t>(max_m) * topk;
    const uint32_t sk = exl3_moe_w13_sk(K, I);
    // [0, 4096): bucket header. Then either (w13) xrot [2][P][K] f16 + SK F32 partials [SK][2][P][I],
    // or (w2) y_pair [P][N = K] f32 (aliases xrot / partials; stream-ordered: w13 completes before w2).
    const uint64_t xrot_b = P * K * 4ULL;
    const uint64_t w13_b  = xrot_b + (sk > 1u ? static_cast<uint64_t>(sk) * 2ULL * P * I * 4ULL : 0ULL);
    const uint64_t w2_b   = P * K * 4ULL;
    return exl3_align256(static_cast<uint64_t>(kExl3HdrBytes) + (w13_b > w2_b ? w13_b : w2_b));
}

void launch_exl3_moe_simt_w13(void* stream, const void* x_bf16, const void* expert_ids_i32,
                              const Exl3MoeGroupView& gate_w, const Exl3MoeGroupView& up_w,
                              const void* down_suh_f16, void* mid_rot_f16, void* ws, uint32_t M, uint32_t topk) {
    const uint32_t P = M * topk;
    if (P == 0u || gate_w.K != up_w.K || gate_w.N != up_w.N || gate_w.E != up_w.E || (gate_w.K & 127u) != 0u ||
        (gate_w.N & 127u) != 0u || gate_w.K == 0u || gate_w.N == 0u ||
        !(exl3_moe_pair_ok(gate_w.k_bits, up_w.k_bits) ||
          (exl3_kb3_ok(gate_w.k_bits, gate_w.codebook) && exl3_kb3_ok(up_w.k_bits, up_w.codebook))) ||
        !exl3_codebook_ok(gate_w.codebook) || gate_w.codebook != up_w.codebook) {
        return;
    }
    hipStream_t    s    = exl3_stream(stream);
    char*          wsb  = static_cast<char*>(ws);
    __half*        xrot = reinterpret_cast<__half*>(wsb + kExl3HdrBytes);
    float*         part = reinterpret_cast<float*>(wsb + kExl3HdrBytes + static_cast<uint64_t>(P) * gate_w.K * 4ULL);
    const int32_t* ids  = static_cast<const int32_t*>(expert_ids_i32);
    const uint32_t K    = gate_w.K;
    const uint32_t I    = gate_w.N;
    const uint32_t sk   = exl3_moe_w13_sk(K, I);
    __half*        mid  = static_cast<__half*>(mid_rot_f16);
    const __half*  dsuh = static_cast<const __half*>(down_suh_f16);

    const bool      bucketed = exl3_moe_bucketed(M, gate_w.E, P);
    const uint32_t* hdr      = nullptr;
    if (bucketed) {
        uint32_t* hw = reinterpret_cast<uint32_t*>(wsb);
        exl3_moe_small_bucket_kernel<<<dim3(1, 1, 1), dim3(256, 1, 1), 0, s>>>(ids, hw, gate_w.E, P);
        hdr = hw;
    }

    const uint32_t gxr = avoid_2048_wave_stall(((K >> 7) + 3u) >> 2, P, 128u);
    exl3_moe_rot_kernel<<<dim3(gxr, P, 1), dim3(128, 1, 1), 0, s>>>(
        static_cast<const uint16_t*>(x_bf16), ids, hdr, static_cast<const __half*>(gate_w.suh_f16),
        static_cast<const __half*>(up_w.suh_f16), xrot, mid, gate_w.E, K, I, topk, P);

    if (gate_w.codebook == kExl3CodebookMul24) {
        exl3_launch_w13_cb<true>(s, xrot, ids, hdr, gate_w, up_w, dsuh, mid, part, P, sk);
    } else {
        exl3_launch_w13_cb<false>(s, xrot, ids, hdr, gate_w, up_w, dsuh, mid, part, P, sk);
    }
    if (sk > 1u) {
        const uint32_t gr = avoid_2048_wave_stall(I >> 7, P, 32u);
        exl3_moe_w13_reduce_act_kernel<<<dim3(gr, P, 1), dim3(32, 1, 1), 0, s>>>(
            part, ids, hdr, static_cast<const __half*>(gate_w.svh_f16), static_cast<const __half*>(up_w.svh_f16),
            dsuh, mid, gate_w.E, I, P, sk);
    }
}

void launch_exl3_moe_simt_w2(void* stream, const void* mid_rot_f16, const void* expert_ids_i32,
                             const void* expert_wts_f32, const Exl3MoeGroupView& down_w, void* y_out, void* ws,
                             uint32_t M, uint32_t topk, bool out_is_f32) {
    const uint32_t P = M * topk;
    if (P == 0u || down_w.K == 0u || down_w.N == 0u || (down_w.N & 127u) != 0u || (down_w.K & 15u) != 0u ||
        !(exl3_moe_kbits_ok(down_w.k_bits) || exl3_kb3_ok(down_w.k_bits, down_w.codebook)) ||
        !exl3_codebook_ok(down_w.codebook)) {
        return;
    }
    hipStream_t    s     = exl3_stream(stream);
    char*          wsb   = static_cast<char*>(ws);
    float*         ypair = reinterpret_cast<float*>(wsb + kExl3HdrBytes);
    const int32_t* ids   = static_cast<const int32_t*>(expert_ids_i32);
    const __half*  mid   = static_cast<const __half*>(mid_rot_f16);
    const float*   wts   = static_cast<const float*>(expert_wts_f32);
    // Same (M, E, P) decision as w13: the header was built there.
    const uint32_t* hdr = exl3_moe_bucketed(M, down_w.E, P) ? reinterpret_cast<const uint32_t*>(wsb) : nullptr;
    if (down_w.codebook == kExl3CodebookMul24) {
        switch (down_w.k_bits) {
            case 3u: exl3_launch_w2_t<3u, true>(s, mid, ids, hdr, wts, down_w, ypair, P); break; // [P25-W4]
            case 4u: exl3_launch_w2_t<4u, true>(s, mid, ids, hdr, wts, down_w, ypair, P); break;
            case 5u: exl3_launch_w2_t<5u, true>(s, mid, ids, hdr, wts, down_w, ypair, P); break;
            default: exl3_launch_w2_t<6u, true>(s, mid, ids, hdr, wts, down_w, ypair, P); break;
        }
    } else {
        switch (down_w.k_bits) {
            case 4u: exl3_launch_w2_t<4u, false>(s, mid, ids, hdr, wts, down_w, ypair, P); break;
            case 5u: exl3_launch_w2_t<5u, false>(s, mid, ids, hdr, wts, down_w, ypair, P); break;
            default: exl3_launch_w2_t<6u, false>(s, mid, ids, hdr, wts, down_w, ypair, P); break;
        }
    }
    const uint32_t gxc = avoid_2048_wave_stall((((down_w.N + 3u) >> 2) + 255u) >> 8, M, 256u);
    exl3_moe_combine_kernel<<<dim3(gxc, M, 1), dim3(256, 1, 1), 0, s>>>(ypair, ids, y_out, down_w.E, down_w.N, topk,
                                                                        out_is_f32 ? 1u : 0u);
}

} // namespace kernels
} // namespace magneto
