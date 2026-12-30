// core/kernels/fitq2_p31_dense.hip — Zero-Atomic LDS K-Wave FITQ 2.0 Dense Decode (`gfx1201`, RDNA 4, wave32)
//
// Dedicated IEEE-strict decode TU (`-O3 -fno-fast-math -ffp-contract=off` via `cmake/HipR9700.cmake`: filename does
// not match `(attn_prefill|_wmma|wmma_)`). Public pure-C++20 API: `core/kernels/fitq2_p31_dense.hpp`.
//
// Architecture:
//   - ZERO global Split-K scratch, ZERO global atomics, ZERO global fences (`g_inv = 0`), LDS-only `lds_barrier()`.
//   - Exact `0-bit-diff rows_exact` invariant (`M=1` SIMT == `M=2..3` SIMT == `M=4..8` WMMA == `M=9..16` WMMA, and
//     single == multi!):
//       * `rot_out > 1` (`kRot = true`):  `BN = 128`, `kNW = 4, kKW = 4, kTPW = 2` (512T, 16 waves/WG).
//       * `rot_out == 1` (`kRot = false`): `BN = 16`,  `kNW = 1, kKW = 8, kTPW = 1` (256T, 8 waves/WG).
//     Both SIMT and WMMA split `num_blks = K / b_a8` across the EXACT SAME `kKW` waves (`b = kw, kw + kKW, ...`),
//     compute the exact wrapping `int32` block dot product `acc_blk` (bit-identical between `v_dot4_i32_iu8` and
//     `v_wmma_i32_16x16x16_iu8`), accumulate `acc_f32 += scale_blk[m, b] * float(acc_blk)` in strict IEEE order,
//     write `acc_f32` into each K-wave's own LDS slice, execute ONE `lds_barrier()`, sum `s = 0..kKW-1` in canonical
//     order, evaluate `(s_row * eff_unit) * (sum - kCentre * wsuma[m])`, run strict register WHT
//     (`fq2_p31_hadamard_regs_strict`, bit-identical to `wave32_hadamard_lds_128_strict`), apply `out_signs`, and store.
//   - 2-stage cross-block rolling NT weight prefetch:
//       * Packed (`CT = 0..14`): 2 K-tiles per stage x `kTPW` N-tiles = 4 tiles in flight/wave (`fetch_tile2_16x16_regs_nt`).
//       * Plain8 (`IS_PLAIN8 = true`): 64-K chunk (`2 x uint4` = 32 B/lane/tile) x `kTPW` N-tiles (`__builtin_nontemporal_load`).
//     Prefetch rolls continuously across block-128 boundaries (`pair + 1 == pairs_per_blk` prefetches `(b + kKW, 0)`),
//     eliminating pipeline bubbles at every block boundary.
//   - VGPR & LDS budgets (100% `PRIV=0, VSP=0, SSP=0`, `__launch_bounds__(512, 1)` / `(256, 2)` => 192 VGPR cap):
//       * `kRot = true` (512T):  LDS = 2.1 KiB (`SimtM1`), 8.3 KiB (`SimtSmallM`), 16.5 KiB (`Wmma`, 8-row slice;
//         `M = 9..16` runs a clean 2-half pass reusing the exact same 16.5 KiB buffer).
//         VGPRs: ~50 (`SimtM1` Packed), ~70 (`SimtM1` Plain8), ~64 (`SimtSmallM` Packed), ~76 (`SimtSmallM` Plain8),
//                ~84 (`Wmma` Packed), ~104 (`Wmma` Plain8) — all far below the 192-VGPR cap!
//       * `kRot = false` (256T): LDS = 0.6 KiB (`SimtM1`), 2.5 KiB (`SimtSmallM`), 5.0 KiB (`Wmma`).
//         VGPRs: ~40..75 (`kTPW = 1`).

#include "fitq2_device.cuh"
#include "fitq2_p31_dense.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <initializer_list>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

// ============================================================================
// 1. Device Helpers (Non-Temporal Loads, Vector Sudot, Strict Register WHT, Store)
// ============================================================================

typedef uint32_t fq2_p31_v4u32 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 fq2_p31_ld_u4(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ uint4 fq2_p31_ld_u4_nt(const void* p) {
    const fq2_p31_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const fq2_p31_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ int32_t fq2_p31_sudot16(uint4 a8, uint4 w8, int32_t acc) {
    acc = fitq_sudot4(a8.x, w8.x, acc);
    acc = fitq_sudot4(a8.y, w8.y, acc);
    acc = fitq_sudot4(a8.z, w8.z, acc);
    acc = fitq_sudot4(a8.w, w8.w, acc);
    return acc;
}

// Register twin of `wave32_hadamard_lds_128_strict` (identical butterfly + IEEE-strict `1 / sqrtf` => 0-bit-diff).
// ALL 32 lanes of the wave must call it.
__device__ __forceinline__ void fq2_p31_hadamard_regs_strict(float& a0, float& a1, float& a2, float& a3,
                                                             uint32_t lane, uint32_t block) {
    if (block <= 1u) return;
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
    }
    const float inv_s = 1.0f / sqrtf(static_cast<float>(block));
    a0 *= inv_s;
    a1 *= inv_s;
    a2 *= inv_s;
    a3 *= inv_s;
}

__device__ __forceinline__ void fq2_p31_load_srow4(const float* __restrict__ s_row_f32,
                                                   uint32_t g0,
                                                   uint32_t N,
                                                   float (&sr)[4]) {
    sr[0] = 0.0f; sr[1] = 0.0f; sr[2] = 0.0f; sr[3] = 0.0f;
    if ((g0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(s_row_f32 + g0) & 15u) == 0u)) {
        const float4 s4 = *reinterpret_cast<const float4*>(s_row_f32 + g0);
        sr[0] = s4.x; sr[1] = s4.y; sr[2] = s4.z; sr[3] = s4.w;
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) sr[i] = s_row_f32[g0 + i];
        }
    }
}

__device__ __forceinline__ void fq2_p31_store4(float (&v)[4],
                                               const uint32_t* __restrict__ out_signs_u32,
                                               void* __restrict__ y_out,
                                               uint16_t* __restrict__ y_out2,
                                               uint32_t m_idx,
                                               uint32_t g0,
                                               uint32_t N,
                                               uint32_t rot_out,
                                               bool out_is_f32,
                                               uint32_t out_stride,
                                               uint32_t split_n) {
    if (rot_out > 1u && out_signs_u32 != nullptr) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) v[i] *= fitq_sign_at(out_signs_u32, g0 + i);
        }
    }

    const bool use_split2 = (!out_is_f32 && y_out2 != nullptr && split_n > 0u && split_n < N);
    if (out_is_f32) {
        const uint32_t ld  = (out_stride > 0u) ? out_stride : N;
        float*         dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m_idx) * ld + g0;
        if ((g0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) dst[i] = v[i];
            }
        }
        return;
    }

    if (!use_split2) {
        const uint32_t ld  = (out_stride > 0u) ? out_stride : N;
        uint16_t*      dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m_idx) * ld + g0;
        if ((g0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            const uint32_t b0 = f2bf_rne(v[0]), b1 = f2bf_rne(v[1]);
            const uint32_t b2 = f2bf_rne(v[2]), b3 = f2bf_rne(v[3]);
            *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) dst[i] = f2bf_rne(v[i]);
            }
        }
        return;
    }

    // Exact split_n output split into y_out [M, split_n] and y_out2 [M, N - split_n]
    const uint32_t  ld0 = split_n;
    const uint32_t  ld1 = N - split_n;
    uint16_t* const d0  = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m_idx) * ld0;
    uint16_t* const d1  = y_out2 + static_cast<uint64_t>(m_idx) * ld1;
    if ((g0 + 4u <= split_n) && ((reinterpret_cast<uintptr_t>(d0 + g0) & 7u) == 0u)) {
        const uint32_t b0 = f2bf_rne(v[0]), b1 = f2bf_rne(v[1]);
        const uint32_t b2 = f2bf_rne(v[2]), b3 = f2bf_rne(v[3]);
        *reinterpret_cast<uint2*>(d0 + g0) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
    } else if ((g0 >= split_n) && (g0 + 4u <= N) &&
               ((reinterpret_cast<uintptr_t>(d1 + (g0 - split_n)) & 7u) == 0u)) {
        const uint32_t b0 = f2bf_rne(v[0]), b1 = f2bf_rne(v[1]);
        const uint32_t b2 = f2bf_rne(v[2]), b3 = f2bf_rne(v[3]);
        *reinterpret_cast<uint2*>(d1 + (g0 - split_n)) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t gc = g0 + i;
            if (gc < split_n) d0[gc] = f2bf_rne(v[i]);
            else if (gc < N)  d1[gc - split_n] = f2bf_rne(v[i]);
        }
    }
}

// Shared LDS epilogue reducer for `r_cnt` rows (`m_base .. m_base + r_cnt - 1`) in `s_red[kKW][kMaxRows][kStride]`.
// Canonical reduction order `s = 0..kKW-1` guarantees 0-bit-diff between SIMT and WMMA!
template <int CT, bool IS_PLAIN8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, uint32_t kMaxRows>
__device__ __forceinline__ void fq2_p31_epilogue_half(const float* __restrict__ s_red,
                                                      const float* __restrict__ wsuma_f32,
                                                      const float* __restrict__ s_row_f32,
                                                      const uint32_t* __restrict__ out_signs_u32,
                                                      void* __restrict__ y_out,
                                                      uint16_t* __restrict__ y_out2,
                                                      uint32_t m_base,
                                                      uint32_t r_cnt,
                                                      uint32_t n0,
                                                      uint32_t N,
                                                      uint32_t rot_out,
                                                      float unit,
                                                      bool out_is_f32,
                                                      uint32_t out_stride,
                                                      uint32_t split_n,
                                                      uint32_t tid,
                                                      uint32_t wave,
                                                      uint32_t lane) {
    constexpr uint32_t BN       = 16u * kTPW * kNW;
    constexpr uint32_t kStride  = BN + 4u;
    constexpr float    kCentre  = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
    const float        eff_unit = IS_PLAIN8 ? 1.0f : unit;

    auto eval_quad = [&](uint32_t m_idx, uint32_t r_loc, uint32_t c_loc, float (&a)[4]) {
        const uint32_t g0 = n0 + c_loc;
        a[0] = 0.0f; a[1] = 0.0f; a[2] = 0.0f; a[3] = 0.0f;
        if (g0 >= N) return;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t s = 0u; s < kKW; ++s) {
            const float4 t4 = *reinterpret_cast<const float4*>(
                &s_red[(s * kMaxRows + r_loc) * kStride + c_loc]);
            sum[0] += t4.x;
            sum[1] += t4.y;
            sum[2] += t4.z;
            sum[3] += t4.w;
        }
        float sr[4];
        fq2_p31_load_srow4(s_row_f32, g0, N, sr);
        const float bias = kCentre * wsuma_f32[m_idx];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) {
                const float sr_u = sr[i] * eff_unit;
                a[i] = sr_u * (sum[i] - bias);
            }
        }
    };

    if constexpr (kRot) {
        constexpr uint32_t kWaves = kNW * kKW;
        static_assert(BN == 128u, "rot_out > 1 requires full 128-column WHT group in one WG");
        static_assert(kWaves >= kMaxRows, "one wave per row in half-pass");
        if (wave < r_cnt) {
            const uint32_t r_loc = wave;
            const uint32_t m_idx = m_base + r_loc;
            const uint32_t c_loc = lane * 4u;
            float a[4];
            eval_quad(m_idx, r_loc, c_loc, a);
            fq2_p31_hadamard_regs_strict(a[0], a[1], a[2], a[3], lane, rot_out);
            fq2_p31_store4(a, out_signs_u32, y_out, y_out2, m_idx, n0 + c_loc, N, rot_out,
                           out_is_f32, out_stride, split_n);
        }
    } else {
        constexpr uint32_t kQuadsPerRow = BN / 4u;
        const uint32_t     total_items  = r_cnt * kQuadsPerRow;
        if (tid < total_items) {
            const uint32_t r_loc = tid / kQuadsPerRow;
            const uint32_t c_loc = (tid % kQuadsPerRow) * 4u;
            const uint32_t m_idx = m_base + r_loc;
            float a[4];
            eval_quad(m_idx, r_loc, c_loc, a);
            fq2_p31_store4(a, out_signs_u32, y_out, y_out2, m_idx, n0 + c_loc, N, 1u,
                           out_is_f32, out_stride, split_n);
        }
    }
}

// ============================================================================
// 2. Register Prefetch Stages (Packed 2-K-Tile / Plain8 64-K Chunk)
// ============================================================================

template <bool IS_PLAIN8, uint32_t kTPW>
struct Fq2P31BStage;

template <uint32_t kTPW>
struct Fq2P31BStage<false, kTPW> {
    uint2 b[kTPW][2]; // 2 K-tiles x kTPW N-tiles = 2*kTPW tiles in flight per stage
};

template <uint32_t kTPW>
struct Fq2P31BStage<true, kTPW> {
    uint4 b[kTPW][2]; // 2 x uint4 (32 B/lane) x kTPW N-tiles per 64-K chunk
};

template <bool IS_PLAIN8, uint32_t kTPW>
struct Fq2P31ABStage;

template <uint32_t kTPW>
struct Fq2P31ABStage<false, kTPW> {
    uint2 a[2];       // 2 K-tiles of A (`uint2` = 8 x i8/lane per K-tile)
    uint2 b[kTPW][2]; // 2 K-tiles x kTPW N-tiles of Packed weights
};

template <uint32_t kTPW>
struct Fq2P31ABStage<true, kTPW> {
    uint4 a[2];       // 64-K chunk of A (`2 x uint4` = 32 x i8/lane)
    uint4 b[kTPW][2]; // 64-K chunk of Plain8 weights (`2 x uint4` / N-tile)
};

// ============================================================================
// 3. Unified Core Bodies: SimtM1 (M==1), SimtSmallM (M<wmma_min_m), Wmma (M<=16)
// ============================================================================

// Mode 0: Ultra-tight `M == 1` SIMT body (zero `if (M > 1)` branches, 2-stage cross-block rolling NT prefetch).
template <int CT, bool IS_PLAIN8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>
__device__ __forceinline__ void fq2_p31_simt_m1_body(const int8_t* __restrict__ a_i8,
                                                     const float* __restrict__ scale_blk_f32,
                                                     const float* __restrict__ wsuma_f32,
                                                     const void* __restrict__ w_payload,
                                                     const float* __restrict__ s_row_f32,
                                                     const uint32_t* __restrict__ out_signs_u32,
                                                     void* __restrict__ y_out,
                                                     uint16_t* __restrict__ y_out2,
                                                     uint32_t n0,
                                                     uint32_t N,
                                                     uint32_t K,
                                                     uint32_t rot_out,
                                                     uint32_t b_a8,
                                                     float unit,
                                                     bool out_is_f32,
                                                     uint32_t out_stride,
                                                     uint32_t split_n,
                                                     float* __restrict__ s_red) {
    constexpr uint32_t BN      = 16u * kTPW * kNW;
    constexpr uint32_t kStride = BN + 4u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t ng     = wave % kNW;
    const uint32_t kw     = wave / kNW;
    const uint32_t tc_beg = n0 + ng * (16u * kTPW);

    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t stages_per_blk = IS_PLAIN8 ? (b_a8 >> 6) : (tiles_per_blk >> 1);

    [[maybe_unused]] const uint32_t  nt_n        = N >> 4;
    [[maybe_unused]] const uint64_t  tile_stride = static_cast<uint64_t>(nt_n) * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const uint32_t* streams     = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint8_t*  p8_u8       = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto      lmap        = make_fitq2_tile_lane_map<CT>(lane);

    uint64_t woff[kTPW];
    bool     ok[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) {
        const uint32_t tc0 = tc_beg + 16u * t;
        if constexpr (IS_PLAIN8) {
            const uint32_t col = tc0 + l_idx;
            ok[t]   = col < N;
            woff[t] = static_cast<uint64_t>(ok[t] ? col : 0u) * K + (k_half << 5);
        } else {
            ok[t]   = tc0 < N;
            woff[t] = static_cast<uint64_t>((ok[t] ? tc0 : 0u) >> 4) * Fitq2Traits<CT>::kW;
        }
    }

    using Stage = Fq2P31ABStage<IS_PLAIN8, kTPW>;
    auto load_stage = [&](uint32_t b, uint32_t st) -> Stage {
        Stage s{};
        if constexpr (IS_PLAIN8) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            s.a[0] = z; s.a[1] = z;
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
            if (b < num_blks) {
                const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6);
                const int8_t*  ap    = a_i8 + k_off + (k_half << 5);
                s.a[0] = fq2_p31_ld_u4(ap);
                s.a[1] = fq2_p31_ld_u4(ap + 16u);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        const uint8_t* wp = p8_u8 + woff[t] + k_off;
                        s.b[t][0] = fq2_p31_ld_u4_nt(wp);
                        s.b[t][1] = fq2_p31_ld_u4_nt(wp + 16u);
                    }
                }
            }
        } else {
            const uint2 z = make_uint2(0u, 0u);
            s.a[0] = z; s.a[1] = z;
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
            if (b < num_blks) {
                const uint32_t tj0   = b * tiles_per_blk + (st << 1);
                const int8_t*  ap    = a_i8 + (static_cast<uint64_t>(tj0) << 4) + (k_half << 3);
                s.a[0] = *reinterpret_cast<const uint2*>(ap);
                s.a[1] = *reinterpret_cast<const uint2*>(ap + 16u);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        const uint32_t* base = streams + woff[t];
                        s.b[t][0] = fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj0) * tile_stride, lane);
                        s.b[t][1] = fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj0 + 1u) * tile_stride, lane);
                    }
                }
            }
        }
        return s;
    };

    float acc_f32[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) acc_f32[t] = 0.0f;

    if (kw < num_blks) {
        Stage cur = load_stage(kw, 0u);
        #pragma unroll 1
        for (uint32_t b = kw; b < num_blks; b += kKW) {
            int32_t acc_i32[kTPW];
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) acc_i32[t] = 0;

            #pragma unroll 1
            for (uint32_t st = 0u; st < stages_per_blk; ++st) {
                const bool     same_blk = (st + 1u < stages_per_blk);
                const uint32_t next_b   = same_blk ? b : (b + kKW);
                const uint32_t next_st  = same_blk ? (st + 1u) : 0u;
                const Stage    nxt      = load_stage(next_b, next_st);

                if constexpr (IS_PLAIN8) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        acc_i32[t] = fq2_p31_sudot16(cur.a[0], cur.b[t][0], acc_i32[t]);
                        acc_i32[t] = fq2_p31_sudot16(cur.a[1], cur.b[t][1], acc_i32[t]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t k = 0u; k < 2u; ++k) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < kTPW; ++t) {
                            const uint2 q8 = unpack_tile2_16x16_regs<CT>(cur.b[t][k], lmap);
                            acc_i32[t] = fitq_sudot4(cur.a[k].x, q8.x, acc_i32[t]);
                            acc_i32[t] = fitq_sudot4(cur.a[k].y, q8.y, acc_i32[t]);
                        }
                    }
                }
                cur = nxt;
            }

            const float sc = scale_blk_f32[b];
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) {
                const int32_t tot = acc_i32[t] + __shfl_xor(acc_i32[t], 16);
                acc_f32[t] += sc * static_cast<float>(tot);
            }
        }
    }

    if (k_half == 0u) {
        float* slice = &s_red[kw * kStride + ng * (16u * kTPW) + l_idx];
        #pragma unroll
        for (uint32_t t = 0u; t < kTPW; ++t) slice[16u * t] = acc_f32[t];
    }
    lds_barrier();

    fq2_p31_epilogue_half<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot, 1u>(
        s_red, wsuma_f32, s_row_f32, out_signs_u32, y_out, y_out2,
        0u, 1u, n0, N, rot_out, unit, out_is_f32, out_stride, split_n, tid, wave, lane);
}

// Mode 1: Small-M SIMT body (`M = 1..16` in 4-row chunks; primary use `M = 2, 3`, 0-bit-diff with M=1 & WMMA).
template <int CT, bool IS_PLAIN8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>
__device__ __forceinline__ void fq2_p31_simt_sm_body(const int8_t* __restrict__ a_i8,
                                                     const float* __restrict__ scale_blk_f32,
                                                     const float* __restrict__ wsuma_f32,
                                                     const void* __restrict__ w_payload,
                                                     const float* __restrict__ s_row_f32,
                                                     const uint32_t* __restrict__ out_signs_u32,
                                                     void* __restrict__ y_out,
                                                     uint16_t* __restrict__ y_out2,
                                                     uint32_t M,
                                                     uint32_t n0,
                                                     uint32_t N,
                                                     uint32_t K,
                                                     uint32_t rot_out,
                                                     uint32_t b_a8,
                                                     float unit,
                                                     bool out_is_f32,
                                                     uint32_t out_stride,
                                                     uint32_t split_n,
                                                     float* __restrict__ s_red) {
    constexpr uint32_t BN      = 16u * kTPW * kNW;
    constexpr uint32_t kStride = BN + 4u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t ng     = wave % kNW;
    const uint32_t kw     = wave / kNW;
    const uint32_t tc_beg = n0 + ng * (16u * kTPW);

    const uint32_t num_blks       = K / b_a8;
    const uint32_t tiles_per_blk  = b_a8 >> 4;
    const uint32_t stages_per_blk = IS_PLAIN8 ? (b_a8 >> 6) : (tiles_per_blk >> 1);

    [[maybe_unused]] const uint32_t  nt_n        = N >> 4;
    [[maybe_unused]] const uint64_t  tile_stride = static_cast<uint64_t>(nt_n) * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const uint32_t* streams     = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint8_t*  p8_u8       = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto      lmap        = make_fitq2_tile_lane_map<CT>(lane);

    uint64_t woff[kTPW];
    bool     ok[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) {
        const uint32_t tc0 = tc_beg + 16u * t;
        if constexpr (IS_PLAIN8) {
            const uint32_t col = tc0 + l_idx;
            ok[t]   = col < N;
            woff[t] = static_cast<uint64_t>(ok[t] ? col : 0u) * K + (k_half << 5);
        } else {
            ok[t]   = tc0 < N;
            woff[t] = static_cast<uint64_t>((ok[t] ? tc0 : 0u) >> 4) * Fitq2Traits<CT>::kW;
        }
    }

    using BStage = Fq2P31BStage<IS_PLAIN8, kTPW>;
    auto load_b = [&](uint32_t b, uint32_t st) -> BStage {
        BStage s{};
        if constexpr (IS_PLAIN8) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
            if (b < num_blks) {
                const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        const uint8_t* wp = p8_u8 + woff[t] + k_off;
                        s.b[t][0] = fq2_p31_ld_u4_nt(wp);
                        s.b[t][1] = fq2_p31_ld_u4_nt(wp + 16u);
                    }
                }
            }
        } else {
            const uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
            if (b < num_blks) {
                const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        const uint32_t* base = streams + woff[t];
                        s.b[t][0] = fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj0) * tile_stride, lane);
                        s.b[t][1] = fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj0 + 1u) * tile_stride, lane);
                    }
                }
            }
        }
        return s;
    };

    #pragma unroll 1
    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        float acc_f32[kTPW][4];
        #pragma unroll
        for (uint32_t t = 0u; t < kTPW; ++t) {
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) acc_f32[t][dm] = 0.0f;
        }

        if (kw < num_blks) {
            BStage cur = load_b(kw, 0u);
            #pragma unroll 1
            for (uint32_t b = kw; b < num_blks; b += kKW) {
                int32_t acc_i32[kTPW][4];
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    #pragma unroll
                    for (uint32_t dm = 0u; dm < 4u; ++dm) acc_i32[t][dm] = 0;
                }

                #pragma unroll 1
                for (uint32_t st = 0u; st < stages_per_blk; ++st) {
                    const bool     same_blk = (st + 1u < stages_per_blk);
                    const uint32_t next_b   = same_blk ? b : (b + kKW);
                    const uint32_t next_st  = same_blk ? (st + 1u) : 0u;
                    const BStage   nxt      = load_b(next_b, next_st);

                    if constexpr (IS_PLAIN8) {
                        const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6) +
                                               (k_half << 5);
                        #pragma unroll
                        for (uint32_t dm = 0u; dm < 4u; ++dm) {
                            if (dm < mr) {
                                const int8_t* ap = a_i8 + static_cast<uint64_t>(m0 + dm) * K + k_off;
                                const uint4   a0 = fq2_p31_ld_u4(ap);
                                const uint4   a1 = fq2_p31_ld_u4(ap + 16u);
                                #pragma unroll
                                for (uint32_t t = 0u; t < kTPW; ++t) {
                                    acc_i32[t][dm] = fq2_p31_sudot16(a0, cur.b[t][0], acc_i32[t][dm]);
                                    acc_i32[t][dm] = fq2_p31_sudot16(a1, cur.b[t][1], acc_i32[t][dm]);
                                }
                            }
                        }
                    } else {
                        const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                        #pragma unroll
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            const uint64_t col_off = (static_cast<uint64_t>(tj0 + k) << 4) + (k_half << 3);
                            uint2 am[4];
                            #pragma unroll
                            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                                am[dm] = (dm < mr)
                                    ? *reinterpret_cast<const uint2*>(
                                          a_i8 + static_cast<uint64_t>(m0 + dm) * K + col_off)
                                    : make_uint2(0u, 0u);
                            }
                            #pragma unroll
                            for (uint32_t t = 0u; t < kTPW; ++t) {
                                const uint2 q8 = unpack_tile2_16x16_regs<CT>(cur.b[t][k], lmap);
                                #pragma unroll
                                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                                    if (dm < mr) {
                                        acc_i32[t][dm] = fitq_sudot4(am[dm].x, q8.x, acc_i32[t][dm]);
                                        acc_i32[t][dm] = fitq_sudot4(am[dm].y, q8.y, acc_i32[t][dm]);
                                    }
                                }
                            }
                        }
                    }
                    cur = nxt;
                }

                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const float sc = scale_blk_f32[static_cast<uint64_t>(m0 + dm) * num_blks + b];
                        #pragma unroll
                        for (uint32_t t = 0u; t < kTPW; ++t) {
                            const int32_t tot = acc_i32[t][dm] + __shfl_xor(acc_i32[t][dm], 16);
                            acc_f32[t][dm] += sc * static_cast<float>(tot);
                        }
                    }
                }
            }
        }

        if (k_half == 0u) {
            float* slice = &s_red[kw * 4u * kStride + ng * (16u * kTPW) + l_idx];
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                if (dm < mr) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) slice[dm * kStride + 16u * t] = acc_f32[t][dm];
                }
            }
        }
        lds_barrier();

        fq2_p31_epilogue_half<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot, 4u>(
            s_red, wsuma_f32, s_row_f32, out_signs_u32, y_out, y_out2,
            m0, mr, n0, N, rot_out, unit, out_is_f32, out_stride, split_n, tid, wave, lane);

        if (m0 + 4u < M) lds_barrier();
    }
}

// Mode 2: INT8 WMMA body (`M = 1..16`, `v_wmma_i32_16x16x16_iu8`, 0-bit-diff with SIMT `M=1..3`!).
// Uses an 8-row LDS reduction buffer (`16.5 KiB` for `kRot`, `5.0 KiB` for `!kRot`):
//   - `M <= 8` (all DFlash verify steps `M = 4..8`): 1 pass, ONE `lds_barrier()`, `k_half==1` skips scale/store!
//   - `M = 9..16`: clean 2-half pass (`rows 0..7` then `rows 8..M-1`), zero extra LDS, zero bank conflicts!
template <int CT, bool IS_PLAIN8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>
__device__ __forceinline__ void fq2_p31_wmma_body(const int8_t* __restrict__ a_i8,
                                                  const float* __restrict__ scale_blk_f32,
                                                  const float* __restrict__ wsuma_f32,
                                                  const void* __restrict__ w_payload,
                                                  const float* __restrict__ s_row_f32,
                                                  const uint32_t* __restrict__ out_signs_u32,
                                                  void* __restrict__ y_out,
                                                  uint16_t* __restrict__ y_out2,
                                                  uint32_t M,
                                                  uint32_t n0,
                                                  uint32_t N,
                                                  uint32_t K,
                                                  uint32_t rot_out,
                                                  uint32_t b_a8,
                                                  float unit,
                                                  bool out_is_f32,
                                                  uint32_t out_stride,
                                                  uint32_t split_n,
                                                  float* __restrict__ s_red) {
    constexpr uint32_t BN      = 16u * kTPW * kNW;
    constexpr uint32_t kStride = BN + 4u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t ng     = wave % kNW;
    const uint32_t kw     = wave / kNW;
    const uint32_t rows   = min(M, 16u);
    const bool     a_ok   = l_idx < rows;
    const uint32_t tc_beg = n0 + ng * (16u * kTPW);

    const uint32_t num_blks       = K / b_a8;
    const uint32_t tiles_per_blk  = b_a8 >> 4;
    const uint32_t stages_per_blk = IS_PLAIN8 ? (b_a8 >> 6) : (tiles_per_blk >> 1);

    const int8_t* a_row_ptr = a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K +
                              (IS_PLAIN8 ? (k_half << 5) : (k_half << 3));

    [[maybe_unused]] const uint32_t  nt_n        = N >> 4;
    [[maybe_unused]] const uint64_t  tile_stride = static_cast<uint64_t>(nt_n) * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const uint32_t* streams     = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint8_t*  p8_u8       = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto      lmap        = make_fitq2_tile_lane_map<CT>(lane);

    uint64_t woff[kTPW];
    bool     ok[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) {
        const uint32_t tc0 = tc_beg + 16u * t;
        if constexpr (IS_PLAIN8) {
            const uint32_t col = tc0 + l_idx;
            ok[t]   = col < N;
            woff[t] = static_cast<uint64_t>(ok[t] ? col : 0u) * K + (k_half << 5);
        } else {
            ok[t]   = tc0 < N;
            woff[t] = static_cast<uint64_t>((ok[t] ? tc0 : 0u) >> 4) * Fitq2Traits<CT>::kW;
        }
    }

    using Stage = Fq2P31ABStage<IS_PLAIN8, kTPW>;
    auto load_stage = [&](uint32_t b, uint32_t st) -> Stage {
        Stage s{};
        if constexpr (IS_PLAIN8) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            s.a[0] = z; s.a[1] = z;
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
            if (b < num_blks) {
                const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6);
                if (a_ok) {
                    s.a[0] = fq2_p31_ld_u4(a_row_ptr + k_off);
                    s.a[1] = fq2_p31_ld_u4(a_row_ptr + k_off + 16u);
                }
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        const uint8_t* wp = p8_u8 + woff[t] + k_off;
                        s.b[t][0] = fq2_p31_ld_u4_nt(wp);
                        s.b[t][1] = fq2_p31_ld_u4_nt(wp + 16u);
                    }
                }
            }
        } else {
            const uint2 z = make_uint2(0u, 0u);
            s.a[0] = z; s.a[1] = z;
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
            if (b < num_blks) {
                const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                if (a_ok) {
                    const uint64_t off = static_cast<uint64_t>(tj0) << 4;
                    s.a[0] = *reinterpret_cast<const uint2*>(a_row_ptr + off);
                    s.a[1] = *reinterpret_cast<const uint2*>(a_row_ptr + off + 16u);
                }
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        const uint32_t* base = streams + woff[t];
                        s.b[t][0] = fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj0) * tile_stride, lane);
                        s.b[t][1] = fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj0 + 1u) * tile_stride, lane);
                    }
                }
            }
        }
        return s;
    };

    float acc_f32[kTPW][8];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc_f32[t][j] = 0.0f;
    }

    if (kw < num_blks) {
        Stage cur = load_stage(kw, 0u);
        #pragma unroll 1
        for (uint32_t b = kw; b < num_blks; b += kKW) {
            v8i32 acc_blk[kTPW];
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) acc_blk[t] = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 1
            for (uint32_t st = 0u; st < stages_per_blk; ++st) {
                const bool     same_blk = (st + 1u < stages_per_blk);
                const uint32_t next_b   = same_blk ? b : (b + kKW);
                const uint32_t next_st  = same_blk ? (st + 1u) : 0u;
                const Stage    nxt      = load_stage(next_b, next_st);

                if constexpr (IS_PLAIN8) {
                    // Step `ks` consumes K bytes `[32*k_half + 8*ks, +8)` on BOTH A and B (identical permutation => exact).
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const uint4 aq = cur.a[ks >> 1];
                        const uint2 af = (ks & 1u) ? make_uint2(aq.z, aq.w) : make_uint2(aq.x, aq.y);
                        #pragma unroll
                        for (uint32_t t = 0u; t < kTPW; ++t) {
                            const uint4 bq = cur.b[t][ks >> 1];
                            const uint2 bf = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
                            acc_blk[t] = fitq_wmma_i32_iu8(af, bf, acc_blk[t]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t k = 0u; k < 2u; ++k) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < kTPW; ++t) {
                            const uint2 bf = unpack_tile2_16x16_regs<CT>(cur.b[t][k], lmap);
                            acc_blk[t] = fitq_wmma_i32_iu8(cur.a[k], bf, acc_blk[t]);
                        }
                    }
                }
                cur = nxt;
            }

            // Block-128 FP32 scale & accumulate (when rows <= 8, k_half == 1 skips all loads & FP32 ops!)
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t r = k_half * 8u + j;
                if (r < rows) {
                    const float sc = scale_blk_f32[static_cast<uint64_t>(r) * num_blks + b];
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        acc_f32[t][j] += sc * static_cast<float>(acc_blk[t][j]);
                    }
                }
            }
        }
    }

    // Pass 0: rows 0 .. min(rows, 8) - 1 (for M <= 8, ONLY 1 barrier in the entire kernel!)
    const uint32_t rows0 = min(rows, 8u);
    if (k_half == 0u) {
        float* slice = &s_red[kw * 8u * kStride + ng * (16u * kTPW) + l_idx];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j < rows0) {
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) slice[j * kStride + 16u * t] = acc_f32[t][j];
            }
        }
    }
    lds_barrier();

    fq2_p31_epilogue_half<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot, 8u>(
        s_red, wsuma_f32, s_row_f32, out_signs_u32, y_out, y_out2,
        0u, rows0, n0, N, rot_out, unit, out_is_f32, out_stride, split_n, tid, wave, lane);

    // Pass 1 (block-uniform, ONLY when M > 8): rows 8 .. rows - 1
    if (rows > 8u) {
        lds_barrier();
        const uint32_t rows1 = rows - 8u;
        if (k_half == 1u) {
            float* slice = &s_red[kw * 8u * kStride + ng * (16u * kTPW) + l_idx];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j < rows1) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) slice[j * kStride + 16u * t] = acc_f32[t][j];
                }
            }
        }
        lds_barrier();

        fq2_p31_epilogue_half<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot, 8u>(
            s_red, wsuma_f32, s_row_f32, out_signs_u32, y_out, y_out2,
            8u, rows1, n0, N, rot_out, unit, out_is_f32, out_stride, split_n, tid, wave, lane);
    }
}

// ============================================================================
// 4. Multi-Target Descriptor Pack (Passed by Value in Kernarg, 100% SGPR-Uniform)
// ============================================================================

struct Fq2P31MultiTargetDev {
    const void*     w;
    const float*    sr;
    const uint32_t* os;
    void*           y;
    uint32_t        n;
    uint32_t        nb_off;
    float           unit;
    uint32_t        out_is_f32;
    uint32_t        rot_out;
};

struct Fq2P31MultiPack {
    Fq2P31MultiTargetDev t[4];
    uint32_t             num_targets;
    uint32_t             total_nb;
};

__device__ __forceinline__ Fq2P31MultiTargetDev fq2_p31_select_target(const Fq2P31MultiPack& pack, uint32_t nb) {
    if (pack.num_targets >= 4u && nb >= pack.t[3].nb_off) return pack.t[3];
    if (pack.num_targets >= 3u && nb >= pack.t[2].nb_off) return pack.t[2];
    if (pack.num_targets >= 2u && nb >= pack.t[1].nb_off) return pack.t[1];
    return pack.t[0];
}

// ============================================================================
// 5. Global Kernels: `k_fitq2_p31_dense_dec` & `k_fitq2_p31_dense_multi_dec`
// ============================================================================
// Mode enum: 0 = SimtM1, 1 = SimtSmallM, 2 = Wmma.
// Launch bounds: 512T (`kRot = true`) => (512, 1) [192 VGPR cap]; 256T (`kRot = false`) => (256, 2) [192 VGPR cap].

template <int CT, bool IS_PLAIN8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, int kMode>
__global__ __launch_bounds__(32u * kNW * kKW, (32u * kNW * kKW >= 512u) ? 1 : 2)
void k_fitq2_p31_dense_dec(const int8_t* __restrict__ a_i8,
                           const float* __restrict__ scale_blk_f32,
                           const float* __restrict__ wsuma_f32,
                           const void* __restrict__ w_payload,
                           const float* __restrict__ s_row_f32,
                           const uint32_t* __restrict__ out_signs_u32,
                           void* __restrict__ y_out,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           uint32_t rot_out,
                           uint32_t b_a8,
                           float unit,
                           bool out_is_f32,
                           uint32_t out_stride,
                           uint16_t* __restrict__ y_out2,
                           uint32_t split_n) {
    constexpr uint32_t BN       = 16u * kTPW * kNW;
    constexpr uint32_t kStride  = BN + 4u;
    constexpr uint32_t kMaxRows = (kMode == 0) ? 1u : ((kMode == 1) ? 4u : 8u);

    struct DecLds {
        alignas(16) float red[kKW * kMaxRows * kStride];
    };
    __shared__ DecLds sh;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= N) return; // block-uniform (`avoid_2048_wave_stall` padding), before any barrier

    if constexpr (kMode == 0) {
        (void)M;
        fq2_p31_simt_m1_body<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot>(
            a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32,
            y_out, y_out2, n0, N, K, rot_out, b_a8, unit, out_is_f32, out_stride, split_n, sh.red);
    } else if constexpr (kMode == 1) {
        fq2_p31_simt_sm_body<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot>(
            a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32,
            y_out, y_out2, M, n0, N, K, rot_out, b_a8, unit, out_is_f32, out_stride, split_n, sh.red);
    } else {
        fq2_p31_wmma_body<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot>(
            a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32,
            y_out, y_out2, M, n0, N, K, rot_out, b_a8, unit, out_is_f32, out_stride, split_n, sh.red);
    }
}

template <int CT, bool IS_PLAIN8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, int kMode>
__global__ __launch_bounds__(32u * kNW * kKW, (32u * kNW * kKW >= 512u) ? 1 : 2)
void k_fitq2_p31_dense_multi_dec(const int8_t* __restrict__ a_i8,
                                 const float* __restrict__ scale_blk_f32,
                                 const float* __restrict__ wsuma_f32,
                                 Fq2P31MultiPack pack,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t rot_out,
                                 uint32_t b_a8) {
    constexpr uint32_t BN       = 16u * kTPW * kNW;
    constexpr uint32_t kStride  = BN + 4u;
    constexpr uint32_t kMaxRows = (kMode == 0) ? 1u : ((kMode == 1) ? 4u : 8u);

    struct DecLds {
        alignas(16) float red[kKW * kMaxRows * kStride];
    };
    __shared__ DecLds sh;

    const uint32_t nb = blockIdx.x;
    if (nb >= pack.total_nb) return; // block-uniform (`avoid_2048_wave_stall` padding), before any barrier

    const Fq2P31MultiTargetDev tgt      = fq2_p31_select_target(pack, nb);
    const uint32_t             nb_local = nb - tgt.nb_off;
    const uint32_t             n0       = nb_local * BN;
    const uint32_t             N        = tgt.n;
    if (n0 >= N) return;

    const bool     out_is_f32 = (tgt.out_is_f32 != 0u);
    const uint32_t t_rot_out  = (tgt.rot_out != 0u) ? tgt.rot_out : rot_out;
    if constexpr (kMode == 0) {
        (void)M;
        fq2_p31_simt_m1_body<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot>(
            a_i8, scale_blk_f32, wsuma_f32, tgt.w, tgt.sr, tgt.os,
            tgt.y, nullptr, n0, N, K, t_rot_out, b_a8, tgt.unit, out_is_f32, 0u, 0u, sh.red);
    } else if constexpr (kMode == 1) {
        fq2_p31_simt_sm_body<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot>(
            a_i8, scale_blk_f32, wsuma_f32, tgt.w, tgt.sr, tgt.os,
            tgt.y, nullptr, M, n0, N, K, t_rot_out, b_a8, tgt.unit, out_is_f32, 0u, 0u, sh.red);
    } else {
        fq2_p31_wmma_body<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot>(
            a_i8, scale_blk_f32, wsuma_f32, tgt.w, tgt.sr, tgt.os,
            tgt.y, nullptr, M, n0, N, K, t_rot_out, b_a8, tgt.unit, out_is_f32, 0u, 0u, sh.red);
    }
}

// ============================================================================
// 6. Host Gates, Counters & Dispatch Helpers
// ============================================================================

std::atomic<int>      g_fq2_p31_dec_override{-1};
std::atomic<int>      g_fq2_p31_wmma_min_m_override{0};
std::atomic<int>      g_fq2_p31_max_m_override{0};

std::atomic<uint64_t> g_fq2_p31_dec_simt_m1{0u};
std::atomic<uint64_t> g_fq2_p31_dec_simt_sm{0u};
std::atomic<uint64_t> g_fq2_p31_dec_wmma{0u};
std::atomic<uint64_t> g_fq2_p31_multi_simt_m1{0u};
std::atomic<uint64_t> g_fq2_p31_multi_simt_sm{0u};
std::atomic<uint64_t> g_fq2_p31_multi_wmma{0u};
std::atomic<uint64_t> g_fq2_p31_dec_rot{0u};
std::atomic<uint64_t> g_fq2_p31_dec_plain8{0u};
std::atomic<uint64_t> g_fq2_p31_dec_packed{0u};

bool fq2_p31_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

uint32_t fq2_p31_env_u32(const char* name, uint32_t def, uint32_t lo, uint32_t hi) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return def;
    char* end = nullptr;
    const unsigned long x = std::strtoul(s, &end, 10);
    if (end == s || x == 0ul) return def;
    const uint32_t v = (x > static_cast<unsigned long>(hi)) ? hi : static_cast<uint32_t>(x);
    return (v < lo) ? lo : v;
}

constexpr bool fq2_p31_rot_ok(uint32_t r) noexcept {
    return r >= 1u && r <= 128u && (r & (r - 1u)) == 0u;
}

bool fq2_p31_is_aligned(const void* p, uintptr_t a) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

template <int CT, bool IS_PLAIN8>
void launch_dec_single_typed(hipStream_t s,
                             const int8_t* a_i8,
                             const float* scale_blk_f32,
                             const float* wsuma_f32,
                             const void* w_payload,
                             const float* s_row_f32,
                             const uint32_t* out_signs_u32,
                             void* y_out,
                             const Fitq2DenseParams& p,
                             uint32_t b_a8,
                             int mode) {
    auto launch_cfg = [&]<uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, int kMode>() {
        constexpr uint32_t BN       = 16u * kTPW * kNW;
        constexpr uint32_t kThreads = 32u * kNW * kKW;
        const uint32_t     groups   = (p.N + BN - 1u) / BN;
        const uint32_t     grid_x   = avoid_2048_wave_stall(groups, 1u, kThreads);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p31_dense_dec<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot, kMode>),
                           dim3(grid_x), dim3(kThreads), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32, y_out,
                           p.M, p.N, p.K, p.rot_out, b_a8, IS_PLAIN8 ? 1.0f : p.unit,
                           p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n);
    };
    auto by_mode = [&]<uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>() {
        if (mode == 0) {
            g_fq2_p31_dec_simt_m1.fetch_add(1u, std::memory_order_relaxed);
            launch_cfg.template operator()<kNW, kKW, kTPW, kRot, 0>();
        } else if (mode == 1) {
            g_fq2_p31_dec_simt_sm.fetch_add(1u, std::memory_order_relaxed);
            launch_cfg.template operator()<kNW, kKW, kTPW, kRot, 1>();
        } else {
            g_fq2_p31_dec_wmma.fetch_add(1u, std::memory_order_relaxed);
            launch_cfg.template operator()<kNW, kKW, kTPW, kRot, 2>();
        }
    };
    if (p.rot_out > 1u) {
        g_fq2_p31_dec_rot.fetch_add(1u, std::memory_order_relaxed);
        by_mode.template operator()<4u, 4u, 2u, true>();   // BN = 128, 512T
    } else {
        by_mode.template operator()<1u, 8u, 1u, false>();  // BN = 16, 256T
    }
}

template <int CT, bool IS_PLAIN8>
void launch_dec_multi_typed(hipStream_t s,
                            const int8_t* a_i8,
                            const float* scale_blk_f32,
                            const float* wsuma_f32,
                            const Fq2P31MultiPack& pack,
                            uint32_t M,
                            uint32_t K,
                            uint32_t rot_out,
                            uint32_t b_a8,
                            int mode) {
    auto launch_cfg = [&]<uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, int kMode>() {
        constexpr uint32_t kThreads = 32u * kNW * kKW;
        const uint32_t     grid_x   = avoid_2048_wave_stall(pack.total_nb, 1u, kThreads);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p31_dense_multi_dec<CT, IS_PLAIN8, kNW, kKW, kTPW, kRot, kMode>),
                           dim3(grid_x), dim3(kThreads), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, pack, M, K, rot_out, b_a8);
    };
    auto by_mode = [&]<uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>() {
        if (mode == 0) {
            g_fq2_p31_multi_simt_m1.fetch_add(1u, std::memory_order_relaxed);
            launch_cfg.template operator()<kNW, kKW, kTPW, kRot, 0>();
        } else if (mode == 1) {
            g_fq2_p31_multi_simt_sm.fetch_add(1u, std::memory_order_relaxed);
            launch_cfg.template operator()<kNW, kKW, kTPW, kRot, 1>();
        } else {
            g_fq2_p31_multi_wmma.fetch_add(1u, std::memory_order_relaxed);
            launch_cfg.template operator()<kNW, kKW, kTPW, kRot, 2>();
        }
    };
    if (rot_out > 1u) {
        g_fq2_p31_dec_rot.fetch_add(1u, std::memory_order_relaxed);
        by_mode.template operator()<4u, 4u, 2u, true>();   // BN = 128, 512T
    } else {
        by_mode.template operator()<1u, 8u, 1u, false>();  // BN = 16, 256T
    }
}

int fq2_p31_select_mode(uint32_t M) noexcept {
    const uint32_t wmma_min = fitq2_p31_dense_dec_wmma_min_m();
    if (M >= wmma_min) return 2; // WMMA
    return (M == 1u) ? 0 : 1;    // SimtM1 vs SimtSmallM
}

} // namespace

// ============================================================================
// 7. Public Host API
// ============================================================================

bool fitq2_p31_dense_dec_enabled() noexcept {
    const int ov = g_fq2_p31_dec_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = fq2_p31_env_default_on("MAGNETO_FITQ2_DENSE_DEC_P31");
    return env_on;
}

uint32_t fitq2_p31_dense_dec_wmma_min_m() noexcept {
    const int ov = g_fq2_p31_wmma_min_m_override.load(std::memory_order_relaxed);
    if (ov > 0) return std::min<uint32_t>(static_cast<uint32_t>(ov), kFitq2P31DecMaxM + 1u);
    static const uint32_t env_v = fq2_p31_env_u32(
        "MAGNETO_FITQ2_DENSE_DEC_P31_WMMA_MIN_M", kFitq2P31WmmaMinMDefault, 1u, kFitq2P31DecMaxM + 1u);
    return env_v;
}

uint32_t fitq2_p31_dense_dec_max_m() noexcept {
    const int ov = g_fq2_p31_max_m_override.load(std::memory_order_relaxed);
    if (ov > 0) return std::min<uint32_t>(static_cast<uint32_t>(ov), kFitq2P31DecMaxM);
    static const uint32_t env_v = fq2_p31_env_u32(
        "MAGNETO_FITQ2_DENSE_DEC_P31_MAX_M", kFitq2P31DecMaxM, 1u, kFitq2P31DecMaxM);
    return env_v;
}

void fitq2_p31_dense_set_dec_override_for_test(int mode) {
    g_fq2_p31_dec_override.store(mode, std::memory_order_relaxed);
}

void fitq2_p31_dense_set_wmma_min_m_override_for_test(int min_m) {
    g_fq2_p31_wmma_min_m_override.store(min_m, std::memory_order_relaxed);
}

void fitq2_p31_dense_set_max_m_override_for_test(int max_m) {
    g_fq2_p31_max_m_override.store(max_m, std::memory_order_relaxed);
}

bool fitq2_p31_dense_dec_eligible(const Fitq2DenseParams& p) noexcept {
    if (!fitq2_p31_dense_dec_enabled()) return false;
    if (p.kind != FitqStorageKind::Plain8 && p.kind != FitqStorageKind::Packed) return false;
    if (p.kind == FitqStorageKind::Packed) {
        if (static_cast<uint8_t>(p.code) >= kFitq2NumCodeTypes) return false;
        if ((p.N & 15u) != 0u) return false;
    }
    if (p.M == 0u || p.M > fitq2_p31_dense_dec_max_m()) return false;
    if (p.N == 0u || p.N > kFitq2P31DecMaxN) return false;
    if (p.K < 64u || (p.K & 63u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(p.K, p.a8_block_size);
    if (b_a8 < 64u || (b_a8 & 63u) != 0u || (p.K % b_a8) != 0u) return false;
    return fq2_p31_rot_ok(p.rot_out);
}

bool fitq2_p31_dense_multi_dec_eligible(const Fitq2DenseMultiTarget* targets,
                                        uint32_t num_targets,
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t rot_out,
                                        uint32_t a8_block_size,
                                        FitqStorageKind kind,
                                        Fitq2CodeType code) noexcept {
    if (!fitq2_p31_dense_dec_enabled()) return false;
    if (targets == nullptr || num_targets == 0u || num_targets > 4u) return false;
    if (kind != FitqStorageKind::Plain8 && kind != FitqStorageKind::Packed) return false;
    if (kind == FitqStorageKind::Packed && static_cast<uint8_t>(code) >= kFitq2NumCodeTypes) return false;
    if (M == 0u || M > fitq2_p31_dense_dec_max_m()) return false;
    if (K < 64u || (K & 63u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 < 64u || (b_a8 & 63u) != 0u || (K % b_a8) != 0u) return false;
    if (!fq2_p31_rot_ok(rot_out)) return false;

    for (uint32_t i = 0u; i < num_targets; ++i) {
        const Fitq2DenseMultiTarget& t     = targets[i];
        const uint32_t               t_rot = (t.rot_out != 0u) ? t.rot_out : rot_out;
        if (t.N == 0u || t.N > kFitq2P31DecMaxN) return false;
        if (kind == FitqStorageKind::Packed && (t.N & 15u) != 0u) return false;
        if (!fq2_p31_rot_ok(t_rot) || t_rot > rot_out) return false;
    }
    return true;
}

Fitq2P31DenseCounters fitq2_p31_dense_counters() noexcept {
    Fitq2P31DenseCounters c{};
    c.dec_simt_m1   = g_fq2_p31_dec_simt_m1.load(std::memory_order_relaxed);
    c.dec_simt_sm   = g_fq2_p31_dec_simt_sm.load(std::memory_order_relaxed);
    c.dec_wmma      = g_fq2_p31_dec_wmma.load(std::memory_order_relaxed);
    c.multi_simt_m1 = g_fq2_p31_multi_simt_m1.load(std::memory_order_relaxed);
    c.multi_simt_sm = g_fq2_p31_multi_simt_sm.load(std::memory_order_relaxed);
    c.multi_wmma    = g_fq2_p31_multi_wmma.load(std::memory_order_relaxed);
    c.dec_rot       = g_fq2_p31_dec_rot.load(std::memory_order_relaxed);
    c.dec_plain8    = g_fq2_p31_dec_plain8.load(std::memory_order_relaxed);
    c.dec_packed    = g_fq2_p31_dec_packed.load(std::memory_order_relaxed);
    return c;
}

void fitq2_p31_dense_reset_counters_for_test() noexcept {
    for (std::atomic<uint64_t>* a : {&g_fq2_p31_dec_simt_m1, &g_fq2_p31_dec_simt_sm, &g_fq2_p31_dec_wmma,
                                     &g_fq2_p31_multi_simt_m1, &g_fq2_p31_multi_simt_sm, &g_fq2_p31_multi_wmma,
                                     &g_fq2_p31_dec_rot, &g_fq2_p31_dec_plain8, &g_fq2_p31_dec_packed}) {
        a->store(0u, std::memory_order_relaxed);
    }
}

bool launch_fitq2_p31_dense_dec(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* wsuma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                const void* out_signs_u32,
                                void* y_out,
                                const Fitq2DenseParams& p) {
    if (!fitq2_p31_dense_dec_eligible(p)) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || wsuma_f32 == nullptr ||
        w_payload == nullptr || s_row_f32 == nullptr || y_out == nullptr) {
        return false;
    }
    if (p.rot_out > 1u && out_signs_u32 == nullptr) return false;
    const uintptr_t a_align = (p.kind == FitqStorageKind::Plain8) ? 16u : 8u;
    const uintptr_t w_align = (p.kind == FitqStorageKind::Plain8) ? 16u : 4u;
    if (!fq2_p31_is_aligned(a_i8, a_align) || !fq2_p31_is_aligned(w_payload, w_align)) return false;

    auto           s    = static_cast<hipStream_t>(stream);
    const auto*    a    = static_cast<const int8_t*>(a_i8);
    const auto*    sc   = static_cast<const float*>(scale_blk_f32);
    const auto*    ws   = static_cast<const float*>(wsuma_f32);
    const auto*    sr   = static_cast<const float*>(s_row_f32);
    const auto*    os   = static_cast<const uint32_t*>(out_signs_u32);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.K, p.a8_block_size);
    const int      mode = fq2_p31_select_mode(p.M);

    if (p.kind == FitqStorageKind::Plain8) {
        g_fq2_p31_dec_plain8.fetch_add(1u, std::memory_order_relaxed);
        launch_dec_single_typed<0, true>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode);
        return true;
    }

    g_fq2_p31_dec_packed.fetch_add(1u, std::memory_order_relaxed);
    switch (static_cast<uint8_t>(p.code)) {
        case 0u:  launch_dec_single_typed<0, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 1u:  launch_dec_single_typed<1, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 2u:  launch_dec_single_typed<2, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 3u:  launch_dec_single_typed<3, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 4u:  launch_dec_single_typed<4, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 5u:  launch_dec_single_typed<5, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 6u:  launch_dec_single_typed<6, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 7u:  launch_dec_single_typed<7, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 8u:  launch_dec_single_typed<8, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 9u:  launch_dec_single_typed<9, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 10u: launch_dec_single_typed<10, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 11u: launch_dec_single_typed<11, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 12u: launch_dec_single_typed<12, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 13u: launch_dec_single_typed<13, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        case 14u: launch_dec_single_typed<14, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, mode); return true;
        default:  return false;
    }
}

bool launch_fitq2_p31_dense_multi_dec(void* stream,
                                      const void* a_i8,
                                      const void* scale_blk_f32,
                                      const void* wsuma_f32,
                                      const Fitq2DenseMultiTarget* targets,
                                      uint32_t num_targets,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t rot_out,
                                      uint32_t a8_block_size,
                                      FitqStorageKind kind,
                                      Fitq2CodeType code) {
    if (!fitq2_p31_dense_multi_dec_eligible(targets, num_targets, M, K, rot_out, a8_block_size, kind, code)) {
        return false;
    }
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || wsuma_f32 == nullptr) return false;
    const uintptr_t a_align = (kind == FitqStorageKind::Plain8) ? 16u : 8u;
    const uintptr_t w_align = (kind == FitqStorageKind::Plain8) ? 16u : 4u;
    if (!fq2_p31_is_aligned(a_i8, a_align)) return false;

    const uint32_t  bn   = (rot_out > 1u) ? 128u : 16u;
    Fq2P31MultiPack pack{};
    pack.num_targets = num_targets;
    uint32_t nb_acc  = 0u;
    for (uint32_t i = 0u; i < num_targets; ++i) {
        const Fitq2DenseMultiTarget& src   = targets[i];
        const uint32_t               t_rot = (src.rot_out != 0u) ? src.rot_out : rot_out;
        if (src.w_payload == nullptr || src.s_row_f32 == nullptr || src.y_out == nullptr) return false;
        if (t_rot > 1u && src.out_signs_u32 == nullptr) return false;
        if (!fq2_p31_is_aligned(src.w_payload, w_align)) return false;
        pack.t[i].w          = src.w_payload;
        pack.t[i].sr         = static_cast<const float*>(src.s_row_f32);
        pack.t[i].os         = static_cast<const uint32_t*>(src.out_signs_u32);
        pack.t[i].y          = src.y_out;
        pack.t[i].n          = src.N;
        pack.t[i].nb_off     = nb_acc;
        pack.t[i].unit       = src.unit;
        pack.t[i].out_is_f32 = src.out_is_f32 ? 1u : 0u;
        pack.t[i].rot_out    = t_rot;
        nb_acc += (src.N + bn - 1u) / bn;
    }
    if (nb_acc == 0u) return false;
    pack.total_nb = nb_acc;

    auto           s    = static_cast<hipStream_t>(stream);
    const auto*    a    = static_cast<const int8_t*>(a_i8);
    const auto*    sc   = static_cast<const float*>(scale_blk_f32);
    const auto*    ws   = static_cast<const float*>(wsuma_f32);
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    const int      mode = fq2_p31_select_mode(M);

    if (kind == FitqStorageKind::Plain8) {
        g_fq2_p31_dec_plain8.fetch_add(1u, std::memory_order_relaxed);
        launch_dec_multi_typed<0, true>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode);
        return true;
    }

    g_fq2_p31_dec_packed.fetch_add(1u, std::memory_order_relaxed);
    switch (static_cast<uint8_t>(code)) {
        case 0u:  launch_dec_multi_typed<0, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 1u:  launch_dec_multi_typed<1, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 2u:  launch_dec_multi_typed<2, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 3u:  launch_dec_multi_typed<3, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 4u:  launch_dec_multi_typed<4, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 5u:  launch_dec_multi_typed<5, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 6u:  launch_dec_multi_typed<6, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 7u:  launch_dec_multi_typed<7, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 8u:  launch_dec_multi_typed<8, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 9u:  launch_dec_multi_typed<9, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 10u: launch_dec_multi_typed<10, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 11u: launch_dec_multi_typed<11, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 12u: launch_dec_multi_typed<12, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 13u: launch_dec_multi_typed<13, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        case 14u: launch_dec_multi_typed<14, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, mode); return true;
        default:  return false;
    }
}

} // namespace magneto::kernels
