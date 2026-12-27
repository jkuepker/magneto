#pragma once

// core/kernels/fitq2_device.cuh — Shared `gfx1201` (RDNA 4, wave32) Device Primitives for FITQ 2.0
//
// Included ONLY from `.hip` device TUs (`core/kernels/fitq2_simt.hip`, `core/kernels/fitq2_wmma.hip`).
// Provides:
//   - Compile-time `Fitq2Traits<CT>` for ALL 15 unified FITQ 2.0 codes (`fq0p5`..`fq6`, CT = 0..14).
//   - Zero-LDS, 100%-coalesced wave32 `16x16` tile decoders for all 15 codes (`V=16`, `V=8`, `V=4`;
//     `V16_LIN`, `V16_TERN`, `U4_V8`, `Q2`, `Q3`, `Q4`; planar fine `f_bits = 0..4`), producing `uint2`
//     (`8 x uint8_t` per lane = exact `v_dot4_i32_iu8` & `v_wmma_i32_16x16x16_iu8` layout:
//     lane `n = lane & 15`, `k_half = lane >> 4` owns row `n`, cols `k_half*8 .. k_half*8+7`).
//   - Native `input_major` `[K/16, N/16, W]` tile addressing.
//   - Reuses `fitq_dev::lds_barrier()`, `fitq_dev::fitq_sudot4()`, `fitq_dev::fitq_wmma_i32_iu8()`,
//     `fitq_dev::fitq_align_msb_window()`, `fitq_dev::wave32_hadamard_lds_128_strict()`,
//     `fitq_dev::fitq_moe_act_bf16()`, `fitq_dev::fitq_sign_at()`, and `fitq_dev::load_plain8_tile_16x16_wave32()`.

#include "fitq2_launchers.hpp"
#include "fitq_device.cuh"

#include <hip/hip_runtime.h>

namespace magneto::kernels::fitq2_dev {

using fitq_dev::fitq_align_msb_window;
using fitq_dev::fitq_moe_act_bf16;
using fitq_dev::fitq_sign_at;
using fitq_dev::fitq_sudot4;
using fitq_dev::fitq_wmma_i32_iu8;
using fitq_dev::lds_barrier;
using fitq_dev::load_plain8_tile_16x16_wave32;
using fitq_dev::v2i32;
using fitq_dev::v8i32;
using fitq_dev::wave32_hadamard_lds_128_strict;

// ============================================================================
// 1. Host/Device Common Helpers & Compile-Time Traits for All 15 FITQ 2.0 Codes
// ============================================================================

inline uint32_t fitq2_eff_a8_block(uint32_t K, uint32_t a8_block_size) noexcept {
    if (K == 0u) return 0u;
    if (a8_block_size == 0u) return K;
    const uint32_t lpow2 = K & (~K + 1u);
    return (a8_block_size < lpow2) ? a8_block_size : lpow2;
}

__device__ __forceinline__ void wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a & 0xFF)) |
           (static_cast<uint32_t>(b & 0xFF) << 8) |
           (static_cast<uint32_t>(c & 0xFF) << 16) |
           (static_cast<uint32_t>(d & 0xFF) << 24);
}

template <int CT>
struct Fitq2Traits;

template <> struct Fitq2Traits<0> { // fq0p5: 0.50 bpw (V16_LIN, V=16, L=32, kS_c=8, f=0, W=4)
    static constexpr Fitq2Family kFamily = Fitq2Family::V16Lin;
    static constexpr uint32_t    kV = 16, kL = 32, kScBits = 8, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 4, kWf = 0, kW = 4, kSteps = 16;
    static constexpr float       kCentre = 1.5f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<1> { // fq0p75: 0.75 bpw (V16_TERN, V=16, L=32, kS_c=12, f=0, W=6)
    static constexpr Fitq2Family kFamily = Fitq2Family::V16Tern;
    static constexpr uint32_t    kV = 16, kL = 32, kScBits = 12, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 6, kWf = 0, kW = 6, kSteps = 16;
    static constexpr float       kCentre = 1.0f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<2> { // fq1: 1.00 bpw (U4_V8, V=8, L=32, kS_c=8, f=0, W=8)
    static constexpr Fitq2Family kFamily = Fitq2Family::U4V8;
    static constexpr uint32_t    kV = 8, kL = 32, kScBits = 8, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 8, kWf = 0, kW = 8, kSteps = 32;
    static constexpr float       kCentre = 7.5f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<3> { // fq1p25: 1.25 bpw (Q2, V=8, L=32, kS_c=10, f=0, W=10)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q2;
    static constexpr uint32_t    kV = 8, kL = 32, kScBits = 10, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 10, kWf = 0, kW = 10, kSteps = 32;
    static constexpr float       kCentre = 15.0f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<4> { // fq1p5: 1.50 bpw (Q2, V=8, L=32, kS_c=12, f=0, W=12)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q2;
    static constexpr uint32_t    kV = 8, kL = 32, kScBits = 12, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 12, kWf = 0, kW = 12, kSteps = 32;
    static constexpr float       kCentre = 15.0f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<5> { // fq1p75: 1.75 bpw (Q2, V=4, L=32, kS_c=7, f=0, W=14)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q2;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 7, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 14, kWf = 0, kW = 14, kSteps = 64;
    static constexpr float       kCentre = 15.0f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<6> { // fq2: 2.00 bpw (Q3, V=4, L=32, kS_c=8, f=0, W=16)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q3;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 8, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 16, kWf = 0, kW = 16, kSteps = 64;
    static constexpr float       kCentre = 22.5f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<7> { // fq2p5: 2.50 bpw (Q3, V=4, L=32, kS_c=10, f=0, W=20)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q3;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 10, kF = 0, kSc = 1, kDelta = 0;
    static constexpr uint32_t    kWc = 20, kWf = 0, kW = 20, kSteps = 64;
    static constexpr float       kCentre = 22.5f;
    static constexpr bool        kSplit  = false;
};
template <> struct Fitq2Traits<8> { // fq3: 3.00 bpw (Q2+1f, V=4, L=32, kS_c=8, f=1, sc=1, delta=8, W=24)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q2;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 8, kF = 1, kSc = 1, kDelta = 8;
    static constexpr uint32_t    kWc = 16, kWf = 8, kW = 24, kSteps = 64;
    static constexpr float       kCentre = 19.0f;
    static constexpr bool        kSplit  = true;
};
template <> struct Fitq2Traits<9> { // fq3p5: 3.50 bpw (Q2+2f, V=4, L=24, kS_c=6, f=2, sc=1, delta=4, W=28)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q2;
    static constexpr uint32_t    kV = 4, kL = 24, kScBits = 6, kF = 2, kSc = 1, kDelta = 4;
    static constexpr uint32_t    kWc = 12, kWf = 16, kW = 28, kSteps = 64;
    static constexpr float       kCentre = 21.0f;
    static constexpr bool        kSplit  = true;
};
template <> struct Fitq2Traits<10> { // fq4: 4.00 bpw (Q3+2f, V=4, L=32, kS_c=8, f=2, sc=1, delta=4, W=32)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q3;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 8, kF = 2, kSc = 1, kDelta = 4;
    static constexpr uint32_t    kWc = 16, kWf = 16, kW = 32, kSteps = 64;
    static constexpr float       kCentre = 28.5f;
    static constexpr bool        kSplit  = true;
};
template <> struct Fitq2Traits<11> { // fq4p5: 4.50 bpw (Q3+2f, V=4, L=32, kS_c=10, f=2, sc=1, delta=4, W=36)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q3;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 10, kF = 2, kSc = 1, kDelta = 4;
    static constexpr uint32_t    kWc = 20, kWf = 16, kW = 36, kSteps = 64;
    static constexpr float       kCentre = 28.5f;
    static constexpr bool        kSplit  = true;
};
template <> struct Fitq2Traits<12> { // fq5: 5.00 bpw (Q3+3f, V=4, L=32, kS_c=8, f=3, sc=4, delta=7, W=40)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q3;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 8, kF = 3, kSc = 4, kDelta = 7;
    static constexpr uint32_t    kWc = 16, kWf = 24, kW = 40, kSteps = 64;
    static constexpr float       kCentre = 114.5f;
    static constexpr bool        kSplit  = true;
};
template <> struct Fitq2Traits<13> { // fq5p5: 5.50 bpw (Q3+4f, V=4, L=24, kS_c=6, f=4, sc=3, delta=4, W=44)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q3;
    static constexpr uint32_t    kV = 4, kL = 24, kScBits = 6, kF = 4, kSc = 3, kDelta = 4;
    static constexpr uint32_t    kWc = 12, kWf = 32, kW = 44, kSteps = 64;
    static constexpr float       kCentre = 97.5f;
    static constexpr bool        kSplit  = true;
};
template <> struct Fitq2Traits<14> { // fq6: 6.00 bpw (Q4+4f, V=4, L=32, kS_c=8, f=4, sc=3, delta=4, W=48)
    static constexpr Fitq2Family kFamily = Fitq2Family::Q4;
    static constexpr uint32_t    kV = 4, kL = 32, kScBits = 8, kF = 4, kSc = 3, kDelta = 4;
    static constexpr uint32_t    kWc = 16, kWf = 32, kW = 48, kSteps = 64;
    static constexpr float       kCentre = 120.0f;
    static constexpr bool        kSplit  = true;
};

__device__ __forceinline__ float fq2_centre_for_ct(uint32_t ct) {
    static constexpr float kTable[15] = {
        1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
        19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f
    };
    return (ct < 15u) ? kTable[ct] : 0.0f;
}

// ============================================================================
// 2. Normative FITQ 2.0 Hash Constants & Coarse Evaluators (0-Bit-Diff vs C99)
// ============================================================================

__device__ __forceinline__ uint32_t fq2_k0(uint32_t phase) {
    return (phase == 0u) ? 0xA4B0A0D3u
         : (phase == 1u) ? 0x56A38BFBu
         : (phase == 2u) ? 0x67BC822Du
                         : 0xED744423u;
}

__device__ __forceinline__ uint32_t fq2_k1(uint32_t phase) {
    return (phase == 0u) ? 0xCA260199u
         : (phase == 1u) ? 0xE0A3BAE7u
         : (phase == 2u) ? 0x30541CA5u
                         : 0x6764AA37u;
}

// Sum of low and high nibble of each byte (0..30), bit-exact to `X - 15u * ((X >> 4) & 0x0F0F0F0Fu)`.
__device__ __forceinline__ uint32_t fq2_q2_from_word(uint32_t X) {
    return (X & 0x0F0F0F0Fu) + ((X >> 4) & 0x0F0F0F0Fu);
}

// Q3 (0..45): sum of A's nibbles + low nibble of B.
__device__ __forceinline__ uint32_t fq2_q3_dev(uint32_t st, uint32_t phase) {
    const uint32_t A = st * fq2_k0(phase);
    const uint32_t B = st * fq2_k1(phase);
    return fq2_q2_from_word(A) + (B & 0x0F0F0F0Fu);
}

// Q4 (0..60): sum of A's nibbles + sum of B's nibbles (zero byte carry since 60 <= 255).
__device__ __forceinline__ uint32_t fq2_q4_dev(uint32_t st, uint32_t phase) {
    const uint32_t A = st * fq2_k0(phase);
    const uint32_t B = st * fq2_k1(phase);
    return fq2_q2_from_word(A) + fq2_q2_from_word(B);
}

// ============================================================================
// 3. Zero-LDS Coalesced Wave32 16x16 Tile Decoder -> `uint2` (8 x u8 / lane)
// ============================================================================
// Lane `n = lane & 15`, `k_half = lane >> 4` receives row `n`, cols `k_half*8 .. k_half*8 + 7`:
//   - `V = 16` (fq0p5, fq0p75): 16 steps/tile = 1 step per row `t = n`, phase `ph = n & 3`,
//     4 quads `q = 0..3` -> `k_half = 0` takes `q = 0, 1`; `k_half = 1` takes `q = 2, 3`.
//   - `V = 8`  (fq1, fq1p25, fq1p5): 32 steps/tile = 2 steps per row `t = 2*n + k_half`,
//     phase `ph = ((n & 1) << 1) | k_half`, 2 quads `q = 0, 1` -> `.x = q0`, `.y = q1`.
//   - `V = 4`  (fq1p75..fq6): 64 steps/tile = 4 steps per row `t0 = 4*n + 2*k_half`, `t1 = t0 + 1`,
//     phases `ph0 = k_half << 1`, `ph1 = ph0 + 1`, planar fine `f_bits = 0..4`.

template <int CT>
struct Fitq2TileLaneMap {
    uint8_t j0_0, j1_0, off0;
    uint8_t j0_1, j1_1, off1;
    uint8_t n, k_half;
};

template <int CT>
__device__ __forceinline__ Fitq2TileLaneMap<CT> make_fitq2_tile_lane_map(uint32_t lane) {
    using Tr = Fitq2Traits<CT>;
    constexpr uint32_t B_c = Tr::kSteps * Tr::kScBits; // Always == 32 * kWc for full 256-val tile!
    static_assert(B_c == 32u * Tr::kWc, "Full 256-val FITQ 2.0 tile must have B_c == 32 * W_c");

    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;

    Fitq2TileLaneMap<CT> m{};
    m.n      = static_cast<uint8_t>(n);
    m.k_half = static_cast<uint8_t>(k_half);

    if constexpr (Tr::kV == 16u) {
        const uint32_t t0   = n;
        const uint32_t s0_0 = ((t0 + 1u) * Tr::kScBits + B_c - Tr::kL) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < Tr::kWc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u); // phase stored in j0_1
        m.j1_1 = 0u;
        m.off1 = 0u;
    } else if constexpr (Tr::kV == 8u) {
        const uint32_t t0   = (n << 1) | k_half;
        const uint32_t s0_0 = ((t0 + 1u) * Tr::kScBits + B_c - Tr::kL) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < Tr::kWc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u); // phase stored in j0_1
        m.j1_1 = 0u;
        m.off1 = 0u;
    } else { // kV == 4u
        const uint32_t t0   = (n << 2) | (k_half << 1);
        const uint32_t t1   = t0 + 1u;

        const uint32_t s0_0 = ((t0 + 1u) * Tr::kScBits + B_c - Tr::kL) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < Tr::kWc) ? (j0_0 + 1u) : 0u;

        const uint32_t s0_1 = ((t1 + 1u) * Tr::kScBits + B_c - Tr::kL) % B_c;
        const uint32_t j0_1 = s0_1 >> 5;
        const uint32_t j1_1 = (j0_1 + 1u < Tr::kWc) ? (j0_1 + 1u) : 0u;

        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(j0_1);
        m.j1_1 = static_cast<uint8_t>(j1_1);
        m.off1 = static_cast<uint8_t>(s0_1 & 31u);
    }
    return m;
}

// Native FITQ 2.0 `input_major` tile pointer: tile `(n_tile = ti, k_tile = tj)` at `(tj * nt_n + ti) * kW`.
template <int CT>
__device__ __forceinline__ const uint32_t* tile2_ptr_input_major(const uint32_t* __restrict__ streams,
                                                                 uint32_t nt_n,
                                                                 uint32_t ti,
                                                                 uint32_t tj) {
    return streams + (static_cast<uint64_t>(tj) * nt_n + ti) * Fitq2Traits<CT>::kW;
}

template <int CT>
__device__ __forceinline__ uint2 fetch_tile2_16x16_regs(const uint32_t* __restrict__ tile_ptr,
                                                        uint32_t lane) {
    using Tr = Fitq2Traits<CT>;
    static_assert(Tr::kWc <= 32u && Tr::kWf <= 32u, "Wave32 tile fetch requires W_c <= 32 and W_f <= 32");
    const uint32_t wc = (lane < Tr::kWc) ? tile_ptr[lane] : 0u;
    uint32_t wf = 0u;
    if constexpr (Tr::kSplit) {
        wf = (lane < Tr::kWf) ? tile_ptr[Tr::kWc + lane] : 0u;
    }
    return make_uint2(wc, wf);
}

// Non-temporal streaming variant (`global_load ... nt`) for decode GEMVs & HeadScreen rescore:
// prevents multi-MB weight streaming from thrashing R9700's 4 MiB L2 and evicting `a_i8` / KV cache.
// Pure cache-policy hint (identical bytes -> 0-bit-diff).
template <int CT>
__device__ __forceinline__ uint2 fetch_tile2_16x16_regs_nt(const uint32_t* __restrict__ tile_ptr,
                                                           uint32_t lane) {
    using Tr = Fitq2Traits<CT>;
    static_assert(Tr::kWc <= 32u && Tr::kWf <= 32u, "Wave32 tile fetch requires W_c <= 32 and W_f <= 32");
    const uint32_t wc = (lane < Tr::kWc) ? __builtin_nontemporal_load(tile_ptr + lane) : 0u;
    uint32_t wf = 0u;
    if constexpr (Tr::kSplit) {
        wf = (lane < Tr::kWf) ? __builtin_nontemporal_load(tile_ptr + Tr::kWc + lane) : 0u;
    }
    return make_uint2(wc, wf);
}

template <int CT>
__device__ __forceinline__ uint2 unpack_tile2_16x16_regs(uint2 regs,
                                                         const Fitq2TileLaneMap<CT>& m) {
    using Tr = Fitq2Traits<CT>;
    const uint32_t wc_reg = regs.x;

    if constexpr (Tr::kV == 16u) {
        const uint32_t w0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1 = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t A  = st * fq2_k0(static_cast<uint32_t>(m.j0_1));
        const uint32_t S  = (Tr::kFamily == Fitq2Family::V16Tern)
                          ? (A - ((A >> 1) & 0x55555555u))
                          : A;
        const uint32_t sh0 = static_cast<uint32_t>(m.k_half) << 2; // 0 for k_half=0, 4 for k_half=1
        return make_uint2((S >> sh0) & 0x03030303u,
                          (S >> (sh0 + 2u)) & 0x03030303u);
    } else if constexpr (Tr::kV == 8u) {
        const uint32_t w0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1 = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t ph = static_cast<uint32_t>(m.j0_1);
        const uint32_t A  = st * fq2_k0(ph);
        if constexpr (Tr::kFamily == Fitq2Family::U4V8) {
            return make_uint2(A & 0x0F0F0F0Fu, (A >> 4) & 0x0F0F0F0Fu);
        } else {
            const uint32_t B = st * fq2_k1(ph);
            return make_uint2(fq2_q2_from_word(A), fq2_q2_from_word(B));
        }
    } else { // kV == 4u
        const uint32_t w0_0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1_0 = __shfl(wc_reg, static_cast<int>(m.j1_0));
        uint32_t x0 = fitq_align_msb_window(w0_0, w1_0, m.off0);
        if constexpr (Tr::kL == 24u) x0 >>= 8;

        const uint32_t w0_1 = __shfl(wc_reg, static_cast<int>(m.j0_1));
        const uint32_t w1_1 = __shfl(wc_reg, static_cast<int>(m.j1_1));
        uint32_t x1 = fitq_align_msb_window(w0_1, w1_1, m.off1);
        if constexpr (Tr::kL == 24u) x1 >>= 8;

        const uint32_t ph0 = static_cast<uint32_t>(m.k_half) << 1;
        const uint32_t ph1 = ph0 + 1u;

        uint32_t cv0 = 0u, cv1 = 0u;
        if constexpr (Tr::kFamily == Fitq2Family::Q2) {
            cv0 = fq2_q2_from_word(x0 * fq2_k0(ph0));
            cv1 = fq2_q2_from_word(x1 * fq2_k0(ph1));
        } else if constexpr (Tr::kFamily == Fitq2Family::Q3) {
            cv0 = fq2_q3_dev(x0, ph0);
            cv1 = fq2_q3_dev(x1, ph1);
        } else { // Q4 (fq6)
            cv0 = fq2_q4_dev(x0, ph0);
            cv1 = fq2_q4_dev(x1, ph1);
        }

        if constexpr (!Tr::kSplit) {
            return make_uint2(cv0, cv1);
        } else {
            const uint32_t wf_reg = regs.y;
            const uint32_t n      = static_cast<uint32_t>(m.n);
            const uint32_t k_half = static_cast<uint32_t>(m.k_half);
            uint32_t fv0 = 0u, fv1 = 0u;

            if constexpr (Tr::kF == 1u) {
                // fq3: 8 steps/word, W_f = 8
                const uint32_t u  = __shfl(wf_reg, static_cast<int>(n >> 1));
                const uint32_t sh = ((n & 1u) << 2) | (k_half << 1);
                fv0 = (u >> sh) & 0x01010101u;
                fv1 = (u >> (sh + 1u)) & 0x01010101u;
            } else if constexpr (Tr::kF == 2u) {
                // fq3p5, fq4, fq4p5: 4 steps/word, W_f = 16
                const uint32_t u = __shfl(wf_reg, static_cast<int>(n));
                if (k_half == 0u) {
                    fv0 = u & 0x03030303u;
                    fv1 = (u >> 2) & 0x03030303u;
                } else {
                    fv0 = (u >> 4) & 0x03030303u;
                    fv1 = (u >> 6) & 0x03030303u;
                }
            } else if constexpr (Tr::kF == 3u) {
                // fq5: 8 steps/3 words, W_f = 24
                const uint32_t g  = n >> 1;
                const uint32_t u0 = __shfl(wf_reg, static_cast<int>(3u * g + 0u));
                const uint32_t u1 = __shfl(wf_reg, static_cast<int>(3u * g + 1u));
                const uint32_t u2 = __shfl(wf_reg, static_cast<int>(3u * g + 2u));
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
            } else { // kF == 4u (fq5p5, fq6): 2 steps/word, W_f = 32
                const uint32_t u = __shfl(wf_reg, static_cast<int>((n << 1) + k_half));
                fv0 = u & 0x0F0F0F0Fu;
                fv1 = (u >> 4) & 0x0F0F0F0Fu;
            }
            return make_uint2(Tr::kSc * cv0 + Tr::kDelta * fv0,
                              Tr::kSc * cv1 + Tr::kDelta * fv1);
        }
    }
}

template <int CT>
__device__ __forceinline__ uint2 decode_tile2_16x16_wave32(const uint32_t* __restrict__ tile_ptr,
                                                           uint32_t lane) {
    return unpack_tile2_16x16_regs<CT>(fetch_tile2_16x16_regs<CT>(tile_ptr, lane),
                                       make_fitq2_tile_lane_map<CT>(lane));
}

// ============================================================================
// 4. Shared General Block Hadamard (IEEE-Strict, `rot_in` in 1..4096) & Internal Launchers
// ============================================================================

__device__ __forceinline__ void block_hadamard_lds_strict(float* __restrict__ smem,
                                                          uint32_t n_elems,
                                                          uint32_t block,
                                                          uint32_t tid) {
    if (block <= 1u) return;
    uint32_t step = 1u;
    if (block >= 128u && (n_elems & 127u) == 0u) {
        const uint32_t wave      = tid >> 5;
        const uint32_t lane      = tid & 31u;
        const uint32_t num_waves = blockDim.x >> 5;
        for (uint32_t blk = wave * 128u; blk < n_elems; blk += num_waves * 128u) {
            float* buf = smem + blk;
            const uint32_t base = lane * 4u;
            float a0 = buf[base + 0u];
            float a1 = buf[base + 1u];
            float a2 = buf[base + 2u];
            float a3 = buf[base + 3u];
            {
                const float t0 = a0 + a1, t1 = a0 - a1;
                const float t2 = a2 + a3, t3 = a2 - a3;
                a0 = t0; a1 = t1; a2 = t2; a3 = t3;
            }
            {
                const float t0 = a0 + a2, t2 = a0 - a2;
                const float t1 = a1 + a3, t3 = a1 - a3;
                a0 = t0; a1 = t1; a2 = t2; a3 = t3;
            }
            #pragma unroll
            for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
                const bool  hi = (lane & mask) != 0u;
                const float b0 = __shfl_xor(a0, static_cast<int>(mask));
                const float b1 = __shfl_xor(a1, static_cast<int>(mask));
                const float b2 = __shfl_xor(a2, static_cast<int>(mask));
                const float b3 = __shfl_xor(a3, static_cast<int>(mask));
                a0 = hi ? (b0 - a0) : (a0 + b0);
                a1 = hi ? (b1 - a1) : (a1 + b1);
                a2 = hi ? (b2 - a2) : (a2 + b2);
                a3 = hi ? (b3 - a3) : (a3 + b3);
            }
            buf[base + 0u] = a0;
            buf[base + 1u] = a1;
            buf[base + 2u] = a2;
            buf[base + 3u] = a3;
        }
        lds_barrier();
        step = 128u;
    }
    const uint32_t half_n = n_elems >> 1;
    for (; step < block; step <<= 1) {
        const uint32_t mask = step - 1u;
        for (uint32_t p = tid; p < half_n; p += blockDim.x) {
            const uint32_t lo = p & mask;
            const uint32_t hi = p - lo;
            const uint32_t i0 = (hi << 1) | lo;
            const uint32_t i1 = i0 + step;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        lds_barrier();
    }
    const float inv_s = 1.0f / sqrtf(static_cast<float>(block));
    for (uint32_t i = tid; i < n_elems; i += blockDim.x) {
        smem[i] *= inv_s;
    }
    lds_barrier();
}

// Per-expert `R_in` + Block-128 A8 quantizer (defined in `fitq2_simt.hip`, called by both SIMT & WMMA MoE `w13`).
void launch_fitq2_rotate_quant_a8_b128_expert(void* stream,
                                              const void* x_bf16,
                                              const void* expert_ids_or_off_i32,
                                              bool is_grouped_off,
                                              uint32_t num_experts,
                                              const void* sign_in_table_u32,
                                              void* a_i8_out,
                                              void* scale_blk_f32_out,
                                              void* weighted_suma_f32_out,
                                              uint32_t total_pairs,
                                              uint32_t K,
                                              uint32_t rot_in,
                                              uint32_t a8_block_size);

} // namespace magneto::kernels::fitq2_dev
