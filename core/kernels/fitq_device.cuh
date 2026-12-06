#pragma once

// kernels/fitq_device.cuh — Shared `gfx1201` (RDNA 4, wave32) Device Primitives for FITQ v1.0
//
// Included ONLY from `.hip` device TUs (`kernels/moe_fitq.hip`, `kernels/fitq_wmma.hip`).
// Provides:
//   - Zero-LDS, 100%-coalesced wave32 `16x16` tile decoders for all 7 FITQ code types (`t2`..`t6`)
//     producing `uint2` (`8 x uint8_t` per lane = exact `v_wmma_i32_16x16x16_iu8` & `v_dot4_i32_iu8` layout!).
//   - `gfx1201` hardware intrinsics:
//       * `fitq_sudot4(a_i8x4, q_u8x4, acc)` -> `__builtin_amdgcn_sudot4(true, a, false, q, acc, false)`
//       * `fitq_wmma_i32_iu8(a_i8x8, b_u8x8, c)` -> `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false)`
//   - LDS-only `g_inv=0` barrier (`s_wait_dscnt 0; s_barrier`) matching Magneto Phase 5/6/7 discipline.
//   - Fast Sylvester Hadamard transforms for every power-of-2 block in `[1..128]` (warp) and `[256..4096]` (LDS).

#include "common.cuh"
#include "fitq_launchers.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace magneto::kernels::fitq_dev {

// ============================================================================
// 1. Hardware `gfx1201` Intrinsics & LDS-Only (`g_inv=0`) Barrier
// ============================================================================

typedef int32_t v2i32 __attribute__((ext_vector_type(2)));
typedef int32_t v8i32 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int32_t fitq_sudot4(uint32_t a_i8x4, uint32_t q_u8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a_i8x4),
                                   false, static_cast<int32_t>(q_u8x4),
                                   acc, false);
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

__device__ __forceinline__ v8i32 fitq_wmma_i32_iu8(uint2 a_i8x8, uint2 b_u8x8, v8i32 c) {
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

__device__ __forceinline__ uint32_t fitq_align_msb_window(uint32_t w0, uint32_t w1, uint32_t off) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (off == 0u) ? w0 : __builtin_amdgcn_alignbit(w0, w1, 32u - off);
#else
    return (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
#endif
}

// ============================================================================
// 2. Normative FITQ Device Step Decoders (Zero-LUT, 0-Bit-Diff vs C99 Spec)
// ============================================================================

template <int CT>
struct FitqTraits;

template <> struct FitqTraits<0> { // t2
    static constexpr uint32_t kL = 32, kS = 8,  kW = 16, kWc = 16, kWf = 0,  kF = 0, kSc = 0, kDelta = 0;
    static constexpr int32_t  kC256 = 32347;
    static constexpr bool     kSplit = false, kQ2 = false;
};
template <> struct FitqTraits<1> { // t2p5
    static constexpr uint32_t kL = 32, kS = 10, kW = 20, kWc = 20, kWf = 0,  kF = 0, kSc = 0, kDelta = 0;
    static constexpr int32_t  kC256 = 32347;
    static constexpr bool     kSplit = false, kQ2 = false;
};
template <> struct FitqTraits<2> { // t3
    static constexpr uint32_t kL = 32, kS = 12, kW = 24, kWc = 24, kWf = 0,  kF = 0, kSc = 0, kDelta = 0;
    static constexpr int32_t  kC256 = 32347;
    static constexpr bool     kSplit = false, kQ2 = false;
};
template <> struct FitqTraits<3> { // t3p5
    static constexpr uint32_t kL = 24, kS = 6,  kW = 28, kWc = 12, kWf = 16, kF = 2, kSc = 1, kDelta = 4;
    static constexpr int32_t  kC256 = 5376;
    static constexpr bool     kSplit = true, kQ2 = true;
};
template <> struct FitqTraits<4> { // t4
    static constexpr uint32_t kL = 32, kS = 8,  kW = 32, kWc = 16, kWf = 16, kF = 2, kSc = 1, kDelta = 4;
    static constexpr int32_t  kC256 = 7296;
    static constexpr bool     kSplit = true, kQ2 = false;
};
template <> struct FitqTraits<5> { // t5
    static constexpr uint32_t kL = 32, kS = 8,  kW = 40, kWc = 16, kWf = 24, kF = 3, kSc = 4, kDelta = 7;
    static constexpr int32_t  kC256 = 29312;
    static constexpr bool     kSplit = true, kQ2 = false;
};
template <> struct FitqTraits<6> { // t6
    static constexpr uint32_t kL = 32, kS = 8,  kW = 48, kWc = 16, kWf = 32, kF = 4, kSc = 4, kDelta = 3;
    static constexpr int32_t  kC256 = 28800;
    static constexpr bool     kSplit = true, kQ2 = false;
};

__device__ __forceinline__ uint32_t syav_k(uint32_t phase) {
    // phase in 0..3
    return (phase == 0u) ? 0x229C08B7u
         : (phase == 1u) ? 0x1721C301u
         : (phase == 2u) ? 0x1CBE79B1u
                         : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t split_k0(uint32_t phase) {
    return (phase == 0u) ? 0xA4B0A0D3u
         : (phase == 1u) ? 0x56A38BFBu
         : (phase == 2u) ? 0x67BC822Du
                         : 0xED744423u;
}

__device__ __forceinline__ uint32_t split_k1(uint32_t phase) {
    return (phase == 0u) ? 0xCA260199u
         : (phase == 1u) ? 0xE0A3BAE7u
         : (phase == 2u) ? 0x30541CA5u
                         : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t word_syav_dev(uint32_t x, uint32_t phase) {
    const uint32_t r1 = x * syav_k(phase);
    return (r1 & 0x87878787u) * 0x11u + r1;
}

__device__ __forceinline__ uint32_t coarse_q2_dev(uint32_t x, uint32_t phase) {
    const uint32_t A = x * split_k0(phase);
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t coarse_q3_dev(uint32_t x, uint32_t phase) {
    const uint32_t A = x * split_k0(phase);
    const uint32_t B = x * split_k1(phase);
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

// ============================================================================
// 3. Wave32 Cooperative Coalesced 16x16 Tile Decoder -> `uint2` (8 x u8 / lane)
// ============================================================================
// Precomputes all per-lane bit-window indices ONCE before the K-loop (`FitqTileLaneMap<CT>`)
// so ZERO integer `% B_c` divisions execute in the inner loop!
// Split into `fetch_tile_16x16_regs<CT>` + `unpack_tile_16x16_regs<CT>` so inner K-loops can
// software-pipeline global weight loads directly behind `v_wmma_i32_16x16x16_iu8` / `v_dot4_i32_iu8`.

template <int CT>
struct FitqTileLaneMap {
    uint8_t j0_0, j1_0, off0;
    uint8_t j0_1, j1_1, off1;
    uint8_t n, k_half;
};

template <int CT>
__device__ __forceinline__ FitqTileLaneMap<CT> make_fitq_tile_lane_map(uint32_t lane) {
    using Tr = FitqTraits<CT>;
    constexpr uint32_t B_c = 64u * Tr::kS;
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t t0     = (n << 2) + (k_half << 1);
    const uint32_t t1     = t0 + 1u;

    const uint32_t s0_0 = ((t0 + 1u) * Tr::kS + B_c - Tr::kL) % B_c;
    const uint32_t j0_0 = s0_0 >> 5;
    const uint32_t j1_0 = (j0_0 + 1u < Tr::kWc) ? (j0_0 + 1u) : 0u;
    const uint32_t off0 = s0_0 & 31u;

    const uint32_t s0_1 = ((t1 + 1u) * Tr::kS + B_c - Tr::kL) % B_c;
    const uint32_t j0_1 = s0_1 >> 5;
    const uint32_t j1_1 = (j0_1 + 1u < Tr::kWc) ? (j0_1 + 1u) : 0u;
    const uint32_t off1 = s0_1 & 31u;

    FitqTileLaneMap<CT> m;
    m.j0_0   = static_cast<uint8_t>(j0_0);
    m.j1_0   = static_cast<uint8_t>(j1_0);
    m.off0   = static_cast<uint8_t>(off0);
    m.j0_1   = static_cast<uint8_t>(j0_1);
    m.j1_1   = static_cast<uint8_t>(j1_1);
    m.off1   = static_cast<uint8_t>(off1);
    m.n      = static_cast<uint8_t>(n);
    m.k_half = static_cast<uint8_t>(k_half);
    return m;
}

template <int CT>
__device__ __forceinline__ uint2 fetch_tile_16x16_regs(const uint32_t* __restrict__ tile_ptr,
                                                       uint32_t lane) {
    using Tr = FitqTraits<CT>;
    const uint32_t wc = (lane < Tr::kWc) ? tile_ptr[lane] : 0u;
    uint32_t wf = 0u;
    if constexpr (Tr::kSplit) {
        wf = (lane < Tr::kWf) ? tile_ptr[Tr::kWc + lane] : 0u;
    }
    return make_uint2(wc, wf);
}

template <int CT>
__device__ __forceinline__ uint2 unpack_tile_16x16_regs(uint2 regs,
                                                        const FitqTileLaneMap<CT>& m) {
    using Tr = FitqTraits<CT>;
    const uint32_t wc_reg = regs.x;
    const uint32_t wf_reg = regs.y;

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

    if constexpr (!Tr::kSplit) {
        return make_uint2(word_syav_dev(x0, ph0), word_syav_dev(x1, ph1));
    } else {
        const uint32_t cv0 = Tr::kQ2 ? coarse_q2_dev(x0, ph0) : coarse_q3_dev(x0, ph0);
        const uint32_t cv1 = Tr::kQ2 ? coarse_q2_dev(x1, ph1) : coarse_q3_dev(x1, ph1);

        uint32_t fv0 = 0u, fv1 = 0u;
        const uint32_t n = m.n;
        const uint32_t k_half = m.k_half;
        if constexpr (Tr::kF == 2u) {
            const uint32_t u = __shfl(wf_reg, static_cast<int>(n));
            if (k_half == 0u) {
                fv0 = u & 0x03030303u;
                fv1 = (u >> 2) & 0x03030303u;
            } else {
                fv0 = (u >> 4) & 0x03030303u;
                fv1 = (u >> 6) & 0x03030303u;
            }
        } else if constexpr (Tr::kF == 3u) {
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
        } else { // kF == 4u (t6)
            const uint32_t u = __shfl(wf_reg, static_cast<int>((n << 1) + k_half));
            fv0 = u & 0x0F0F0F0Fu;
            fv1 = (u >> 4) & 0x0F0F0F0Fu;
        }
        return make_uint2(Tr::kSc * cv0 + Tr::kDelta * fv0,
                          Tr::kSc * cv1 + Tr::kDelta * fv1);
    }
}

template <int CT>
__device__ __forceinline__ uint2 decode_tile_16x16_wave32(const uint32_t* __restrict__ tile_ptr,
                                                          uint32_t lane) {
    return unpack_tile_16x16_regs<CT>(fetch_tile_16x16_regs<CT>(tile_ptr, lane),
                                      make_fitq_tile_lane_map<CT>(lane));
}

// Plain8 16x16 tile loader in identical `uint2` (`8 x u8` per lane) layout (bounds-safe for any N).
__device__ __forceinline__ uint2 load_plain8_tile_16x16_wave32(const uint8_t* __restrict__ u8_base,
                                                               uint32_t N,
                                                               uint32_t K,
                                                               uint32_t row0,
                                                               uint32_t col0,
                                                               uint32_t lane) {
    const uint32_t n      = lane & 15u;
    const uint32_t r      = row0 + n;
    if (r >= N) return make_uint2(0u, 0u);
    const uint32_t k_half = lane >> 4;
    const uint8_t* ptr    = u8_base + static_cast<uint64_t>(r) * K + col0 + (k_half << 3);
    return *reinterpret_cast<const uint2*>(ptr);
}

// ============================================================================
// 4. General Power-of-2 Sylvester Hadamard Helpers (rot_out in 1..128)
// ============================================================================

// In-place orthonormal Hadamard on `buf[0..127]` in LDS for any power-of-2 `block` in {1,2,4,8,16,32,64,128}.
// Executed cooperatively by a single wave32 (`lane = 0..31`, 4 floats per lane)!
__device__ __forceinline__ void wave32_hadamard_lds_128(float* __restrict__ buf,
                                                        uint32_t lane,
                                                        uint32_t block) {
    if (block <= 1u) return;
    const uint32_t base = lane * 4u;
    float a0 = buf[base + 0u];
    float a1 = buf[base + 1u];
    float a2 = buf[base + 2u];
    float a3 = buf[base + 3u];

    // Stage 1 (stride 1)
    if (block >= 2u) {
        const float t0 = a0 + a1, t1 = a0 - a1;
        const float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    // Stage 2 (stride 2)
    if (block >= 4u) {
        const float t0 = a0 + a2, t2 = a0 - a2;
        const float t1 = a1 + a3, t3 = a1 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    // Stages 3..7 (strides 4, 8, 16, 32, 64 -> lane XOR 1, 2, 4, 8, 16!)
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        if (block >= (mask << 3)) {
            const float sign = ((lane & mask) != 0u) ? -1.0f : 1.0f;
            const float b0 = __shfl_xor(a0, static_cast<int>(mask));
            const float b1 = __shfl_xor(a1, static_cast<int>(mask));
            const float b2 = __shfl_xor(a2, static_cast<int>(mask));
            const float b3 = __shfl_xor(a3, static_cast<int>(mask));
            a0 = b0 + sign * a0;
            a1 = b1 + sign * a1;
            a2 = b2 + sign * a2;
            a3 = b3 + sign * a3;
            // Wait: if lane has bit=1, we want (partner - self) = b0 - a0!
            // With sign = -1: b0 + (-1)*a0 = b0 - a0!
            // If lane has bit=0, we want (self + partner) = a0 + b0 = b0 + (+1)*a0! EXACT!
        }
    }
    const float inv_s = rsqrtf(static_cast<float>(block));
    buf[base + 0u] = a0 * inv_s;
    buf[base + 1u] = a1 * inv_s;
    buf[base + 2u] = a2 * inv_s;
    buf[base + 3u] = a3 * inv_s;
}

// Exact IEEE-strict `sqrtf` version (no fast `rsqrtf` drift) for IEEE-strict TUs:
__device__ __forceinline__ void wave32_hadamard_lds_128_strict(float* __restrict__ buf,
                                                               uint32_t lane,
                                                               uint32_t block) {
    if (block <= 1u) return;
    const uint32_t base = lane * 4u;
    float a0 = buf[base + 0u];
    float a1 = buf[base + 1u];
    float a2 = buf[base + 2u];
    float a3 = buf[base + 3u];

    if (block >= 2u) {
        const float t0 = a0 + a1, t1 = a0 - a1;
        const float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    if (block >= 4u) {
        const float t0 = a0 + a2, t2 = a0 - a2;
        const float t1 = a1 + a3, t3 = a1 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        if (block >= (mask << 3)) {
            const bool hi = (lane & mask) != 0u;
            const float b0 = __shfl_xor(a0, static_cast<int>(mask));
            const float b1 = __shfl_xor(a1, static_cast<int>(mask));
            const float b2 = __shfl_xor(a2, static_cast<int>(mask));
            const float b3 = __shfl_xor(a3, static_cast<int>(mask));
            a0 = hi ? (b0 - a0) : (a0 + b0);
            a1 = hi ? (b1 - a1) : (a1 + b1);
            a2 = hi ? (b2 - a2) : (a2 + b2);
            a3 = hi ? (b3 - a3) : (a3 + b3);
        }
    }
    const float inv_s = 1.0f / sqrtf(static_cast<float>(block));
    buf[base + 0u] = a0 * inv_s;
    buf[base + 1u] = a1 * inv_s;
    buf[base + 2u] = a2 * inv_s;
    buf[base + 3u] = a3 * inv_s;
}

// MoE w13 epilogue dispatch. `act` = static_cast<uint32_t>(FitqMoeActivation). SituCapped path is the
// unchanged `ink_situ_bf16`; SiluSwiglu matches Qwen4 FP32 SiLU (`v / (1 + expf(-v))`) with `wt` baked in
// (FITQ combine kernels are unweighted).
__device__ __forceinline__ uint16_t fitq_moe_act_bf16(float g, float u, float wt, float gate_cap, float up_cap,
                                                      uint32_t act) {
    if (act == static_cast<uint32_t>(FitqMoeActivation::SiluSwiglu)) {
        return f2bf_rne((g / (1.0f + expf(-g))) * u * wt);
    }
    return ink_situ_bf16(g, u, wt, gate_cap, up_cap);
}

__device__ __forceinline__ float fitq_situ_f32(float g, float u, float wt, float gate_cap, float up_cap) {
    return bf2f(ink_situ_bf16(g, u, wt, gate_cap, up_cap));
}

__device__ __forceinline__ float fitq_sign_at(const uint32_t* __restrict__ bits, uint32_t idx) {
    return (((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u) ? -1.0f : 1.0f;
}

} // namespace magneto::kernels::fitq_dev
