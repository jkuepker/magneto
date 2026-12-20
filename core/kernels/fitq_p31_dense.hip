// kernels/fitq_p31_dense.hip — Phase 31 Wave 1 Dense FITQ (`p31w1-fitq-dense`, `gfx1201`, RDNA 4, wave32, 64 KiB LDS).
//
// Separate TU (zero conflict with `fitq_wmma.hip` / `fitq_p30w2_dense.hip`), compiled IEEE-strict (`-O3 -fno-fast-math
// -ffp-contract=off`: the file name does not match the fast-math regex of `cmake/HipR9700.cmake`). Host API + contract:
// `fitq_p31_dense.hpp`.
//
//   1. `k_fitq_p31_dense_dec<CT, IS_P8, NW, KW, TPW, ROT>` (`MAGNETO_FITQ_DENSE_DEC_P31`): Plain8 / Packed `M <= 16`
//      decode / verify WITHOUT Split-K scratch: per-K-wave LDS slices + ONE LDS-only barrier + fused epilogue.
//   2. hipBLASLt `I8 x I8 -> I32` (`MAGNETO_FITQ_P8_BLASLT_PF_P31`) + `k_fitq_p31_dense_bl_epi` (exact int32 accumulator
//      reconstruction + verbatim FP32 epilogue + WHT + out signs + BF16 / F32 / split2 stores) for Plain8 `M >= 256`.
//   3. `k_fitq_p31_dense_p8_to_s8`: one-time `w_u8 ^ 0x80` signed weight copy for (2).
//
// Exactness: identical int32 dot products + the verbatim FP32 epilogue of `k_fitq_dense_a8_wmma_1x8_p24` /
// `fitq_dense_bm16_sk_epilogue_wave` / `k_fitq_p8_*_p30w2` (`p31_hadamard_regs_strict` and `p31_store4` are verbatim
// copies of the P30W2 helpers) => 0-bit-diff vs `launch_fitq_dense_a8_wmma`, `launch_fitq_dense_a8_simt` and
// `launch_fitq_dense_p8_p30w2`, `rows_exact`.
// Synchronization: LDS-only `s_wait_dscnt 0; s_barrier` (`lds_barrier`), no global atomics, no fences, no `global_inv`,
// no scratch, no runtime allocations => HipGraph capture / replay safe.

#include "fitq_device.cuh"
#include "fitq_p30w2_dense.hpp"
#include "fitq_p31_dense.hpp"

#if defined(MAGNETO_HAS_HIPBLASLT)
#include <hipblaslt/hipblaslt.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

typedef uint32_t p31_v4u32 __attribute__((ext_vector_type(4)));

// Plain 16-byte load (activations / accumulators: keep them cached).
__device__ __forceinline__ uint4 p31_ld(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// Non-temporal 16-byte load (decode weights are streamed exactly once). Pure cache-policy hint => identical bytes.
__device__ __forceinline__ uint4 p31_ld_nt(const void* p) {
    const p31_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const p31_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ uint32_t p31_ld_nt_u32(const uint32_t* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ float p31_h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Verbatim copy of `p30w2_hadamard_regs_strict` (== `wave32_hadamard_regs_strict` of fitq_wmma.hip, the register twin of
// `wave32_hadamard_lds_128_strict`: identical butterfly / IEEE-strict `1 / sqrtf` order => 0-bit-diff). ALL 32 lanes call it.
__device__ __forceinline__ void p31_hadamard_regs_strict(float& a0, float& a1, float& a2, float& a3,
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
    a0 *= inv_s;
    a1 *= inv_s;
    a2 *= inv_s;
    a3 *= inv_s;
}

// Output-side split rule shared by every FITQ dense kernel (P17 W4): split output only for BF16, `0 < split_n < N`,
// `split_n % 128 == 0` (a 128-column group never straddles it).
__device__ __forceinline__ bool p31_use_split2(bool out_is_f32, const uint16_t* y_out2_bf16, uint32_t split_n,
                                               uint32_t N) {
    return !out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u;
}

// Verbatim copy of `p30w2_store4`: final stores of 4 consecutive (post-WHT) values `v[0..3]` = columns `g0 .. g0 + 3` of
// output row `m`: out signs (`rot_out > 1`), then F32 or BF16-RNE, `ld_out` / split2 addressing, 16 B / 8 B vector stores
// when the four columns are in range and aligned, else per-column.
__device__ __forceinline__ void p31_store4(float (&v)[4],
                                           const uint32_t* __restrict__ out_signs_u32,
                                           void* __restrict__ y_out,
                                           uint16_t* __restrict__ y_out2_bf16,
                                           uint32_t m,
                                           uint32_t g0,
                                           uint32_t N,
                                           uint32_t rot_out,
                                           bool out_is_f32,
                                           uint32_t ld_out,
                                           bool use_split2,
                                           uint32_t split_n) {
    if (out_is_f32) {
        float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m) * ld_out + g0;
        if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            if (rot_out > 1u) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(out_signs_u32, g0 + i);
            }
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) {
                    float t = v[i];
                    if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g0 + i);
                    dst[i] = t;
                }
            }
        }
        return;
    }
    const bool     in_second = use_split2 && g0 >= split_n;
    const uint32_t ld_bf16   = use_split2 ? (in_second ? (N - split_n) : split_n) : ld_out;
    uint16_t* dst = (in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out)) + static_cast<uint64_t>(m) * ld_bf16 +
                    (in_second ? (g0 - split_n) : g0);
    if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        uint32_t o[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float t = v[i];
            if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g0 + i);
            o[i] = static_cast<uint32_t>(f2bf_rne(t));
        }
        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) {
                float t = v[i];
                if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g0 + i);
                dst[i] = f2bf_rne(t);
            }
        }
    }
}

// `s_row` of the 4 columns `g0 .. g0 + 3` (columns >= N -> 0.0f), verbatim the P30W2 / Split-K epilogue load sequence.
__device__ __forceinline__ void p31_load_srow4(const uint16_t* __restrict__ s_row_f16, uint32_t g0, uint32_t N,
                                               float (&sr)[4]) {
    sr[0] = 0.0f; sr[1] = 0.0f; sr[2] = 0.0f; sr[3] = 0.0f;
    if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(s_row_f16 + g0) & 7u) == 0u)) {
        const uint2 r2 = *reinterpret_cast<const uint2*>(s_row_f16 + g0);
        sr[0] = p31_h2f(static_cast<uint16_t>(r2.x & 0xFFFFu));
        sr[1] = p31_h2f(static_cast<uint16_t>(r2.x >> 16));
        sr[2] = p31_h2f(static_cast<uint16_t>(r2.y & 0xFFFFu));
        sr[3] = p31_h2f(static_cast<uint16_t>(r2.y >> 16));
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) sr[i] = p31_h2f(s_row_f16[g0 + i]);
        }
    }
}

// ============================================================================
// 1. Decode / verify (`M <= 16`), NO Split-K: per-K-wave LDS slices
// ============================================================================
// Register prefetch stage of ONE wave for ONE `kKC`-K chunk (`kKC` = 64, or 128 for the Plain8 W2 variant).
//   Plain8 : A row `l_idx` bytes `[kKC / 2 * k_half, +kKC / 2)` (`kKC / 32` x uint4) + per N-tile the weight row `col`
//            bytes `[kKC / 2 * k_half, +kKC / 2)`. WMMA step `ks` (0 .. kKC / 16 - 1) uses bytes `[kKC / 2 * k_half + 8 ks,
//            +8)` on A and B alike (kKC = 64: exactly the W1 / P30W2 permutation).
//   Packed : (kKC = 64 only) A row `l_idx` bytes `[16 ks + 8 k_half, +8)` for ks = 0..3 (the trellis decoder's
//            K-permutation) + per N-tile the 4 raw tile register pairs (`wc`, `wf`) of K-tiles `4 kc + ks`.
template <bool IS_P8, uint32_t kTPW, uint32_t kKC>
struct P31DecStage;

template <uint32_t kTPW, uint32_t kKC>
struct P31DecStage<true, kTPW, kKC> {
    uint4 a[kKC / 32u];
    uint4 b[kTPW][kKC / 32u];
};

template <uint32_t kTPW, uint32_t kKC>
struct P31DecStage<false, kTPW, kKC> {
    uint2 a[4];
    uint2 b[kTPW][4];
};

// Grid: `ceil(N / BN)` WGs (padded by `avoid_2048_wave_stall`; padding WGs exit before any barrier). WG = `kNW * kKW`
// waves: wave `w` -> N-group `ng = w % kNW` (columns `n0 + ng * 16 kTPW + [0, 16 kTPW)` = `kTPW` N-tiles) and K-group
// `kw = w / kNW` (64-K chunks `kw, kw + kKW, ...`, interleaved so the WG's K-waves sweep `kKW * 64` contiguous K of every
// weight row at a time). 2-stage register ring: chunk `c + kKW` is in flight while chunk `c` is multiplied.
// Stage 1 (reduction): every wave stores its exact int32 D tiles (all 16 rows; rows >= M are exact zeros) into its OWN
// slice `red[kw][16][BN + 4]` (plain `ds_store_b32`, conflict-free: rows r and r + 8 are 32 banks apart), then ONE LDS-only
// barrier. Stage 2 (epilogue): the `kKW` slices are summed with 16-byte `ds_load_b128` (wrapping int32 => order-free,
// deterministic) and the verbatim FP32 epilogue runs:
//   - `kRot` (BN = 128): one wave per token, lane = 4 consecutive columns => register WHT (`rot_out` 2..128) + out signs.
//   - `!kRot` (BN = 32 / 16, `rot_out == 1`): thread `t` -> token `t / (BN / 4)`, columns `4 (t % (BN / 4)) .. +3`.
// LDS: <4, 4, 2, rot> 4 x 16 x 132 x 4 = 33,792 B; <1, 8, 2> 8 x 16 x 36 x 4 = 18,432 B; <1, 8, 1> 8 x 16 x 20 x 4 =
// 10,240 B. VGPRs (analytic): `kTPW` acc tiles (8 each) + 2 stages x 24 + ~25 addressing / lane map ~= 90 (<= 128 =>
// PRIV = VSP = SSP = 0 even at 512 threads in CU mode).
// W2 (`MAGNETO_FITQ_DENSE_DEC_P31_W2`): Plain8 `kKC = 128` instantiations — 64 contiguous K bytes per lane per weight row
// per chunk (2x the bytes in flight per wave at the same 2-stage ring depth, half the loop trips). VGPRs (analytic, <4, 4,
// 2, rot, 128>): stages 2 x (A 16 + B 32) = 96 + acc 16 + ~25 ~= 137 (<= 192 at 512 threads, 1 WG / CU => PRIV = 0).
template <int CT, bool IS_P8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, uint32_t kKC = 64u>
__global__ __launch_bounds__(32u * kNW * kKW, 1)
void k_fitq_p31_dense_dec(const int8_t* __restrict__ a_i8,
                          const float* __restrict__ amax_f32,
                          const int32_t* __restrict__ sum_a_i32,
                          const void* __restrict__ w_payload,
                          const uint16_t* __restrict__ s_row_f16,
                          const uint32_t* __restrict__ out_signs_u32,
                          void* __restrict__ y_out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint32_t rot_out,
                          float unit,
                          bool out_is_f32,
                          uint32_t ld_out,
                          uint16_t* __restrict__ y_out2_bf16,
                          uint32_t split_n) {
    constexpr uint32_t BN       = 16u * kTPW * kNW;
    constexpr uint32_t kWaves   = kNW * kKW;
    constexpr uint32_t kThreads = 32u * kWaves;
    constexpr uint32_t kStride  = BN + 4u;
    [[maybe_unused]] constexpr uint32_t kKQ = kKC / 32u; // Plain8 uint4 per lane per row per chunk (2 / 4)
    [[maybe_unused]] constexpr uint32_t kKH = kKC / 2u;  // Plain8 K bytes per lane per row per chunk (32 / 64)
    static_assert(kKC == 64u || (IS_P8 && kKC == 128u), "kKC 128 is Plain8-only");
    constexpr int32_t  kC256    = IS_P8 ? (128 * 256) : FitqTraits<CT>::kC256;
    [[maybe_unused]] constexpr uint32_t kW = FitqTraits<CT>::kW; // Packed tile words (unused for Plain8)
    static_assert(!kRot || BN == 128u, "rot_out > 1 needs the whole 128-column WHT group in one WG");
    static_assert(kRot || kThreads >= 16u * (BN / 4u), "one thread per (token, 4 columns)");
    static_assert(kWaves >= 1u && kWaves <= 32u && kTPW >= 1u && kTPW <= 2u, "WG shape");

    struct DecLds {
        alignas(16) uint32_t red[kKW * 16u * kStride];
    };
    __shared__ DecLds sh;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= N) return; // block-uniform (`avoid_2048_wave_stall` padding), before any barrier

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t ng     = wave % kNW;
    const uint32_t kw     = wave / kNW;
    const uint32_t rows   = min(M, 16u);
    const bool     a_ok   = l_idx < rows;
    const uint32_t nck    = K / kKC;
    const uint32_t tc_beg = n0 + ng * (16u * kTPW); // first column of this wave's first N-tile

    // A row base (rows >= M are never loaded).
    const int8_t* ap = a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K + (IS_P8 ? (kKH * k_half) : (8u * k_half));
    // Weight bases: Plain8 = byte offset of the lane's weight row (+ its 32-byte K half); Packed = u32 word offset of the
    // tile row `tc / 16` (K-tile 0). `ok`: Plain8 per lane (row in range), Packed per wave (whole tile; N % 16 == 0).
    uint64_t woff[kTPW];
    bool     ok[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) {
        const uint32_t tc0 = tc_beg + 16u * t;
        if constexpr (IS_P8) {
            const uint32_t col = tc0 + l_idx;
            ok[t]   = col < N;
            woff[t] = static_cast<uint64_t>(ok[t] ? col : 0u) * K + kKH * k_half;
        } else {
            ok[t]   = tc0 < N;
            woff[t] = static_cast<uint64_t>((ok[t] ? tc0 : 0u) >> 4) * (K >> 4) * kW;
        }
    }
    [[maybe_unused]] const uint8_t*  w8  = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const uint32_t* w32 = static_cast<const uint32_t*>(w_payload);

    using Stage = P31DecStage<IS_P8, kTPW, kKC>;
    auto load_stage = [&](uint32_t kc) -> Stage {
        Stage s{};
        if constexpr (IS_P8) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t q = 0u; q < kKQ; ++q) {
                s.a[q] = z;
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) s.b[t][q] = z;
            }
            if (kc < nck) {
                const uint64_t off = static_cast<uint64_t>(kc) * kKC;
                if (a_ok) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < kKQ; ++q) s.a[q] = p31_ld(ap + off + 16u * q);
                }
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) {
                        #pragma unroll
                        for (uint32_t q = 0u; q < kKQ; ++q) s.b[t][q] = p31_ld_nt(w8 + woff[t] + off + 16u * q);
                    }
                }
            }
        } else {
            using Tr = FitqTraits<CT>;
            const uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                s.a[ks] = z;
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) s.b[t][ks] = z;
            }
            if (kc < nck) {
                const uint64_t off = static_cast<uint64_t>(kc) * kKC;
                if (a_ok) {
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        s.a[ks] = *reinterpret_cast<const uint2*>(ap + off + 16u * ks);
                    }
                }
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    if (ok[t]) { // wave-uniform
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 4u; ++ks) {
                            const uint32_t* tp = w32 + woff[t] + static_cast<uint64_t>(kc * 4u + ks) * kW;
                            uint32_t wc = 0u;
                            uint32_t wf = 0u;
                            if (lane < Tr::kWc) wc = p31_ld_nt_u32(tp + lane);
                            if constexpr (Tr::kSplit) {
                                if (lane < Tr::kWf) wf = p31_ld_nt_u32(tp + Tr::kWc + lane);
                            }
                            s.b[t][ks] = make_uint2(wc, wf);
                        }
                    }
                }
            }
        }
        return s;
    };

    v8i32 acc[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) acc[t] = {0, 0, 0, 0, 0, 0, 0, 0};
    [[maybe_unused]] const FitqTileLaneMap<CT> lmap = make_fitq_tile_lane_map<CT>(lane);

    auto mma_stage = [&](const Stage& s) {
        if constexpr (IS_P8) {
            // Step `ks` consumes K bytes `[kKH k_half + 8 ks, +8)` on BOTH A and B (identical permutation => exact).
            #pragma unroll
            for (uint32_t ks = 0u; ks < kKC / 16u; ++ks) {
                const uint4 aq = s.a[ks >> 1];
                const uint2 af = (ks & 1u) ? make_uint2(aq.z, aq.w) : make_uint2(aq.x, aq.y);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    const uint4 bq = s.b[t][ks >> 1];
                    const uint2 bf = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
                    acc[t] = fitq_wmma_i32_iu8(af, bf, acc[t]);
                }
            }
        } else {
            // ALL 32 lanes run the shuffle-based tile decoder (out-of-range tiles hold zero words; never stored).
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    const uint2 bf = unpack_tile_16x16_regs<CT>(s.b[t][ks], lmap);
                    acc[t] = fitq_wmma_i32_iu8(s.a[ks], bf, acc[t]);
                }
            }
        }
    };

    Stage cur = load_stage(kw);
    for (uint32_t kc = kw; kc < nck; kc += kKW) {
        const Stage nxt = load_stage(kc + kKW); // zero (no loads) past the end
        mma_stage(cur);
        cur = nxt;
    }

    // Stage 1: this K-wave's slice. D layout: lane (`l_idx`, `k_half`) holds column `l_idx`, rows `8 k_half + j`.
    uint32_t* slice = &sh.red[kw * 16u * kStride + ng * (16u * kTPW) + l_idx];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t r = k_half * 8u + j;
        #pragma unroll
        for (uint32_t t = 0u; t < kTPW; ++t) slice[r * kStride + 16u * t] = static_cast<uint32_t>(acc[t][j]);
    }
    lds_barrier();

    // Stage 2: fused epilogue.
    const bool use_split2 = p31_use_split2(out_is_f32, y_out2_bf16, split_n, N);
    // `fitq_dense_bm16_sk_epilogue_wave` value math for 4 columns `n0 + c_loc .. +3` of token `m` (columns >= N -> 0.0f).
    auto values4 = [&](uint32_t m, uint32_t c_loc, float (&a)[4]) {
        const uint32_t g0 = n0 + c_loc;
        a[0] = 0.0f; a[1] = 0.0f; a[2] = 0.0f; a[3] = 0.0f;
        if (g0 >= N) return;
        uint32_t tot[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (uint32_t s = 0u; s < kKW; ++s) {
            const uint4 t4 = *reinterpret_cast<const uint4*>(&sh.red[(s * 16u + m) * kStride + c_loc]);
            tot[0] += t4.x;
            tot[1] += t4.y;
            tot[2] += t4.z;
            tot[3] += t4.w;
        }
        const float tok_s = (amax_f32[m] / 127.0f) * unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m]);
        float sr[4];
        p31_load_srow4(s_row_f16, g0, N, sr);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) a[i] = (256.0f * static_cast<float>(static_cast<int32_t>(tot[i])) - bias) * tok_s * sr[i];
        }
    };

    if constexpr (kRot) {
        // One wave per token (wave-uniform trip count, no barrier inside); ALL lanes run the WHT butterflies.
        for (uint32_t m = wave; m < rows; m += kWaves) {
            const uint32_t c_loc = lane * 4u;
            float a[4];
            values4(m, c_loc, a);
            p31_hadamard_regs_strict(a[0], a[1], a[2], a[3], lane, rot_out);
            p31_store4(a, out_signs_u32, y_out, y_out2_bf16, m, n0 + c_loc, N, rot_out, out_is_f32, ld_out,
                       use_split2, split_n);
        }
    } else {
        const uint32_t m = tid / (BN / 4u);
        if (m < rows) {
            const uint32_t c_loc = (tid % (BN / 4u)) * 4u;
            float a[4];
            values4(m, c_loc, a);
            p31_store4(a, out_signs_u32, y_out, y_out2_bf16, m, n0 + c_loc, N, 1u, out_is_f32, ld_out, use_split2,
                       split_n);
        }
    }
}

// ============================================================================
// 1b. W2 Plain8 prefill GEMM (`MAGNETO_FITQ_P8_PF_GEMM_W2_P31`): BM = 128 x BN = 256 x BK = 64, 4 x 4 wave grid
// ============================================================================
// Same mainloop discipline as `k_fitq_p8_pf_gemm_p30w2<128>` (double-buffered LDS A tiles with 80-B rows, 1-chunk-ahead A
// register prefetch, 2-chunk-deep `uint4` B register ring, zero weight LDS, ONE LDS-only barrier per chunk, L2-swizzled
// padded 1D grid) but 512 threads = 4 (M) x 4 (N) waves with a 32 x 64 wave tile (2 M-tiles x 4 N-tiles = 8 v8i32 acc):
//   - LDS A fragment reads per WMMA halve (2 `ds_read_b64` feed 8 WMMAs per step vs 4 for 8 in P30W2),
//   - global bytes per MAC drop ~27% (A 8 KiB + B 16 KiB per 4.2 MOP chunk vs 16 KiB per 2.1 MOP),
//   - per-WG fixed costs (prologue, s_tok, epilogue barriers) are amortized over 2x the output columns.
// Step `ks` uses K bytes `[32 k_half + 8 ks, +8)` on A and B alike (identical permutation => exact int32).
// Epilogue (after one barrier, `epi` aliases the A tiles): 4 passes `q = (pair, s)`: the 8 waves with `wm >> 1 == pair`
// stage tile rows `{wm * 32 + 16 s + [0, 16)}` (32 rows x 256 columns, stride 260 floats => rows r / r + 8 are 32 banks
// apart) as the verbatim `(256 * acc - bias) * tok_scale * s_row`; then all 16 waves take (row, 128-column group) items:
// register WHT (`rot_out`), out signs, F32 / BF16 stores (`out_stride`, `split2`). Pass start rows 0, 16, 64, 80 are
// monotone => `continue` on an empty pass skips every later pass too (block-uniform barriers).
// LDS: max(2 x 128 x 80 = 20,480, 32 x 260 x 4 = 33,280) + 1,024 = 34,304 B (1 WG / CU).
// VGPRs (analytic): 64 acc + 64 B ring + 4 A prefetch + 4 A fragments + ~25 ~= 161 <= 192 (`__launch_bounds__(512, 1)`
// = 16 waves / CU) => PRIV = VSP = SSP = 0 expected (verify with the ISA metadata dump).
__global__ __launch_bounds__(512, 1)
void k_fitq_p31_dense_pf_w2(const int8_t* __restrict__ a_i8,
                            const float* __restrict__ amax_f32,
                            const int32_t* __restrict__ sum_a_i32,
                            const uint8_t* __restrict__ w_u8,
                            const uint16_t* __restrict__ s_row_f16,
                            const uint32_t* __restrict__ out_signs_u32,
                            void* __restrict__ y_out,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            uint32_t rot_out,
                            bool out_is_f32,
                            uint32_t ld_out,
                            uint16_t* __restrict__ y_out2_bf16,
                            uint32_t split_n,
                            uint32_t swizzle_gm) {
    constexpr uint32_t BM         = 128u;
    constexpr uint32_t BN         = 256u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u;
    constexpr uint32_t kMT        = 2u;  // M-tiles per wave
    constexpr uint32_t kNT        = 4u;  // N-tiles per wave
    constexpr uint32_t kEpiRows   = 32u;
    constexpr uint32_t kEpiStride = BN + 4u;
    constexpr int32_t  kC256      = 128 * 256;

    const uint32_t nbk = (N + BN - 1u) / BN;
    const uint32_t mbk = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    if (pid >= nbk * mbk) return; // block-uniform padding exit, before any barrier

    uint32_t n_blk = 0u;
    uint32_t m_blk = 0u;
    if (swizzle_gm != 0u) {
        const uint32_t in_grp = swizzle_gm * nbk;
        const uint32_t grp    = pid / in_grp;
        const uint32_t first  = grp * swizzle_gm;
        const uint32_t gsz    = min(mbk - first, swizzle_gm);
        const uint32_t loc    = pid - grp * in_grp;
        m_blk                 = first + (loc % gsz);
        n_blk                 = loc / gsz;
    } else {
        m_blk = pid / nbk;
        n_blk = pid - m_blk * nbk;
    }
    const uint32_t m0 = m_blk * BM;
    const uint32_t n0 = n_blk * BN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t wm     = wave >> 2;
    const uint32_t wn     = wave & 3u;

    struct MainLds {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
    };
    union SharedMem {
        MainLds m;
        alignas(16) float epi[kEpiRows][kEpiStride];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * 1.0f * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    // ---- B (weights): 4 rows per lane (`col0 + 16 t`), 32 contiguous K bytes per row per chunk ----
    const uint32_t col0 = n0 + wn * 64u + l_idx;
    bool ok[kNT];
    #pragma unroll
    for (uint32_t t = 0u; t < kNT; ++t) ok[t] = (col0 + 16u * t) < N;
    const uint8_t* wbase = w_u8 + static_cast<uint64_t>(ok[0] ? col0 : 0u) * K + k_half * 32u;
    const uint64_t wstep = static_cast<uint64_t>(16u) * K; // tile t row = wbase + t * wstep (only read when ok[t])
    struct BRegs {
        uint4 v[kNT][2];
    };
    auto load_b = [&](uint32_t kc) -> BRegs {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        BRegs b;
        const uint64_t off = static_cast<uint64_t>(kc) * BK;
        #pragma unroll
        for (uint32_t t = 0u; t < kNT; ++t) {
            b.v[t][0] = z;
            b.v[t][1] = z;
            if (ok[t]) {
                const uint8_t* src = wbase + t * wstep + off;
                b.v[t][0] = p31_ld(src);
                b.v[t][1] = p31_ld(src + 16u);
            }
        }
        return b;
    };

    // ---- A (activations): 1 x 16 B per thread per chunk, rows >= `rows` zero-filled ----
    const uint32_t xr_row = tid >> 2;
    const uint32_t xr_col = (tid & 3u) << 4;
    auto prefetch_x = [&](uint32_t kc) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (xr_row < rows) {
            val = p31_ld(a_i8 + static_cast<uint64_t>(m0 + xr_row) * K + static_cast<uint64_t>(kc) * BK + xr_col);
        }
        return val;
    };
    auto store_x = [&](uint32_t buf, uint4 v) {
        *reinterpret_cast<uint4*>(&sh.m.x[buf][xr_row][xr_col]) = v;
    };

    v8i32 acc[kMT][kNT];
    #pragma unroll
    for (uint32_t i = 0u; i < kMT; ++i) {
        #pragma unroll
        for (uint32_t t = 0u; t < kNT; ++t) acc[i][t] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t a_row0 = wm * 32u + l_idx;
    auto run_chunk = [&](uint32_t buf, const BRegs& b) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_off = k_half * 32u + ks * 8u;
            const uint2    a0    = *reinterpret_cast<const uint2*>(&sh.m.x[buf][a_row0][k_off]);
            const uint2    a1    = *reinterpret_cast<const uint2*>(&sh.m.x[buf][a_row0 + 16u][k_off]);
            #pragma unroll
            for (uint32_t t = 0u; t < kNT; ++t) {
                const uint4 bq = b.v[t][ks >> 1];
                const uint2 bf = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
                acc[0][t] = fitq_wmma_i32_iu8(a0, bf, acc[0][t]);
                acc[1][t] = fitq_wmma_i32_iu8(a1, bf, acc[1][t]);
            }
        }
    };

    const uint32_t nck = K / BK; // eligibility: K % 64 == 0, K >= 64

    // Prologue: A chunk 0 -> LDS buf 0, A chunk 1 -> registers, B chunks 0 / 1 -> ring.
    uint4 xr = prefetch_x(0u);
    BRegs bA = load_b(0u);
    BRegs bB = bA;
    if (nck > 1u) bB = load_b(1u);
    store_x(0u, xr);
    if (nck > 1u) xr = prefetch_x(1u);
    lds_barrier(); // A buf 0 + `s_tok_*` published

    for (uint32_t kc = 0u; kc < nck; kc += 2u) {
        run_chunk(0u, bA);
        if (kc + 2u < nck) bA = load_b(kc + 2u);
        if (kc + 1u < nck) {
            store_x(1u, xr); // buf 1 was last read at chunk kc - 1, before the previous barrier
            if (kc + 2u < nck) xr = prefetch_x(kc + 2u);
            lds_barrier();
            run_chunk(1u, bB);
            if (kc + 3u < nck) bB = load_b(kc + 3u);
            if (kc + 2u < nck) {
                store_x(0u, xr); // buf 0 was last read at chunk kc, before the barrier above
                if (kc + 3u < nck) xr = prefetch_x(kc + 3u);
                lds_barrier();
            }
        }
    }

    // ---- Epilogue ----
    float sr[kNT];
    #pragma unroll
    for (uint32_t t = 0u; t < kNT; ++t) sr[t] = ok[t] ? p31_h2f(s_row_f16[col0 + 16u * t]) : 0.0f;
    const bool use_split2 = p31_use_split2(out_is_f32, y_out2_bf16, split_n, N);
    lds_barrier(); // every wave is done with the A tiles before `epi` overwrites them

    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t s    = q & 1u;
        const uint32_t pair = q >> 1;
        if (pair * 64u + s * 16u >= rows) continue; // this and every later pass is empty (block-uniform)
        if ((wm >> 1) == pair) { // wave-uniform
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t qr    = (wm & 1u) * 16u + k_half * 8u + j;
                const uint32_t r_loc = wm * 32u + s * 16u + k_half * 8u + j;
                const float    bias  = s_tok_bias[r_loc];
                const float    scale = s_tok_scale[r_loc];
                #pragma unroll
                for (uint32_t t = 0u; t < kNT; ++t) {
                    const float c = 256.0f * static_cast<float>(acc[s][t][j]) - bias;
                    sh.epi[qr][wn * 64u + 16u * t + l_idx] = c * scale * sr[t];
                }
            }
        }
        lds_barrier();

        for (uint32_t it = wave; it < kEpiRows * 2u; it += 16u) { // 4 (row, 128-column group) items per wave
            const uint32_t qr    = it & 31u;
            const uint32_t g     = it >> 5;
            const uint32_t r_loc = (pair * 2u + (qr >> 4)) * 32u + s * 16u + (qr & 15u);
            if (r_loc < rows) { // wave-uniform
                const float4 v4 = *reinterpret_cast<const float4*>(&sh.epi[qr][g * 128u + lane * 4u]);
                float v[4] = {v4.x, v4.y, v4.z, v4.w};
                p31_hadamard_regs_strict(v[0], v[1], v[2], v[3], lane, rot_out);
                p31_store4(v, out_signs_u32, y_out, y_out2_bf16, m0 + r_loc, n0 + g * 128u + lane * 4u, N, rot_out,
                           out_is_f32, ld_out, use_split2, split_n);
            }
        }
        if (q + 1u < 4u && ((q + 1u) >> 1) * 64u + ((q + 1u) & 1u) * 16u < rows) lds_barrier(); // `epi` rewritten next
    }
}

// ============================================================================
// 2. hipBLASLt prefill epilogue (one WG per accumulator row)
// ============================================================================
// `acc_s8[r, n] = sum_k a_i8[m, k] * w_s8[n, k]` (hipBLASLt, exact wrapping int32) with `w_s8 = w_u8 - 128` =>
// `acc_u8 = acc_s8 + 128 * sum_k a_i8[m, k]` (wrapping int32, bit-identical to the WMMA / SIMT accumulator). The row sum
// is recomputed HERE from `a_i8` (exact, `v_dot4_i32_iu8` with an all-ones u8 operand) so the reconstruction never depends
// on the caller's `sum_a_i32`; `sum_a_i32` only enters the verbatim FP32 bias exactly as in every other FITQ kernel.
// Then the 8 waves sweep the 128-column groups `g = wave, wave + 8, ...` (wave-uniform, no barrier inside): lane = 4
// consecutive columns => verbatim FP32 epilogue, register WHT (`rot_out`), out signs, F32 / BF16 / split2 stores.
// Requires `N % 4 == 0` (16-byte accumulator quads), `K % 16 == 0`, 16-byte aligned `a_i8` and `acc_s8`.
__global__ __launch_bounds__(256, 2)
void k_fitq_p31_dense_bl_epi(const int32_t* __restrict__ acc_s8,
                             const int8_t* __restrict__ a_i8,
                             const float* __restrict__ amax_f32,
                             const int32_t* __restrict__ sum_a_i32,
                             const uint16_t* __restrict__ s_row_f16,
                             const uint32_t* __restrict__ out_signs_u32,
                             void* __restrict__ y_out,
                             uint16_t* __restrict__ y_out2_bf16,
                             uint32_t m_base,
                             uint32_t rows,
                             uint32_t N,
                             uint32_t K,
                             uint32_t rot_out,
                             bool out_is_f32,
                             uint32_t ld_out,
                             uint32_t split_n) {
    constexpr int32_t kC256 = 128 * 256;
    __shared__ uint32_t s_part[8];

    const uint32_t r = blockIdx.x;
    if (r >= rows) return; // block-uniform padding exit, before the barrier
    const uint32_t m    = m_base + r;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // (1) exact sum of the token row (wrapping int32 => order-free).
    const int8_t* arow = a_i8 + static_cast<uint64_t>(m) * K;
    uint32_t      s    = 0u;
    for (uint32_t k = tid * 16u; k < K; k += 256u * 16u) {
        const uint4 v = p31_ld(arow + k);
        int32_t     t = 0;
        t = fitq_sudot4(v.x, 0x01010101u, t);
        t = fitq_sudot4(v.y, 0x01010101u, t);
        t = fitq_sudot4(v.z, 0x01010101u, t);
        t = fitq_sudot4(v.w, 0x01010101u, t);
        s += static_cast<uint32_t>(t);
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask >= 1u; mask >>= 1) s += __shfl_xor(s, static_cast<int>(mask));
    if (lane == 0u) s_part[wave] = s;
    lds_barrier();
    uint32_t rowsum = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) rowsum += s_part[w];
    const uint32_t corr = 128u * rowsum;

    // (2) verbatim epilogue over the 128-column groups.
    const bool     use_split2 = p31_use_split2(out_is_f32, y_out2_bf16, split_n, N);
    const float    tok_s      = (amax_f32[m] / 127.0f) * 1.0f * (1.0f / 256.0f);
    const float    bias       = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m]);
    const int32_t* crow       = acc_s8 + static_cast<uint64_t>(r) * N;
    const uint32_t ngroups    = (N + 127u) / 128u;
    for (uint32_t g = wave; g < ngroups; g += 8u) {
        const uint32_t g0 = g * 128u + lane * 4u;
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // columns >= N stay 0.0f (as in every FITQ epilogue)
        if (g0 < N) {
            const uint4   c4     = p31_ld(crow + g0); // N % 4 == 0 => 4 in-range columns, 16-byte aligned
            const int32_t tot[4] = {static_cast<int32_t>(c4.x + corr), static_cast<int32_t>(c4.y + corr),
                                    static_cast<int32_t>(c4.z + corr), static_cast<int32_t>(c4.w + corr)};
            float sr[4];
            p31_load_srow4(s_row_f16, g0, N, sr);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) a[i] = (256.0f * static_cast<float>(tot[i]) - bias) * tok_s * sr[i];
            }
        }
        p31_hadamard_regs_strict(a[0], a[1], a[2], a[3], lane, rot_out);
        p31_store4(a, out_signs_u32, y_out, y_out2_bf16, m, g0, N, rot_out, out_is_f32, ld_out, use_split2, split_n);
    }
}

// ============================================================================
// 3. One-time Plain8 -> signed int8 weight copy (`w ^ 0x80` == `w - 128` as int8)
// ============================================================================
__global__ __launch_bounds__(256)
void k_fitq_p31_dense_p8_to_s8(const uint4* __restrict__ src_v,
                               uint4* __restrict__ dst_v,
                               uint64_t n_vec,
                               const uint8_t* __restrict__ src_b,
                               uint8_t* __restrict__ dst_b,
                               uint64_t tail_beg,
                               uint64_t bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t gid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (uint64_t i = gid; i < n_vec; i += stride) {
        const uint4 v = src_v[i];
        dst_v[i] = make_uint4(v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u);
    }
    for (uint64_t i = tail_beg + gid; i < bytes; i += stride) dst_b[i] = static_cast<uint8_t>(src_b[i] ^ 0x80u);
}

// ============================================================================
// Host gates / counters
// ============================================================================
std::atomic<int>      g_p31_bl_override{-1};
std::atomic<int>      g_p31_dec_override{-1};
std::atomic<int>      g_p31_small_m_override{-1};
std::atomic<int>      g_p31_min_n_override{0};
std::atomic<int>      g_p31_chunk_rows_override{0};
std::atomic<uint64_t> g_p31_bl_pf{0u};
std::atomic<uint64_t> g_p31_bl_gemm{0u};
std::atomic<uint64_t> g_p31_bl_epi{0u};
std::atomic<uint64_t> g_p31_bl_rem{0u};
std::atomic<uint64_t> g_p31_bl_fallback{0u};
std::atomic<uint64_t> g_p31_dec{0u};
std::atomic<uint64_t> g_p31_dec_rot{0u};
std::atomic<uint64_t> g_p31_dec_bn16{0u};
std::atomic<uint64_t> g_p31_dec_packed{0u};
std::atomic<uint64_t> g_p31_dec_small_m{0u};
std::atomic<uint64_t> g_p31_lowered{0u};
// W2
std::atomic<int>      g_p31_pf_w2_override{-1};
std::atomic<int>      g_p31_pf_w2_min_blocks_override{0};
std::atomic<int>      g_p31_dec_w2_override{-1};
std::atomic<int>      g_p31_dec_w2_min_n_override{0};
std::atomic<int>      g_p31_dec_w2_rot_min_n_override{0};
std::atomic<uint64_t> g_p31_pf_w2{0u};
std::atomic<uint64_t> g_p31_dec_w2{0u};
std::atomic<uint64_t> g_p31_dec_w2_bn16{0u};
// P32 Slice 3
std::atomic<int>      g_p32_dec_small_n_override{-1};
std::atomic<uint64_t> g_p32_dec_small_n{0u};

// Decimal env value clamped to [1, max]; unset / empty / unparsable / 0 => `def`.
uint32_t p31_env_u32(const char* name, uint32_t def, uint32_t max) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return def;
    char* end = nullptr;
    const unsigned long x = std::strtoul(s, &end, 10);
    if (end == s || x == 0ul) return def;
    return static_cast<uint32_t>(x > static_cast<unsigned long>(max) ? max : x);
}

// Default ON; ONLY the exact string "0" disables.
bool p31_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

// Default OFF; any non-empty value not starting with '0' enables.
bool p31_env_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

constexpr bool p31_rot_ok(uint32_t r) noexcept {
    return r >= 1u && r <= 128u && (r & (r - 1u)) == 0u;
}

bool p31_is_aligned(const void* p, uintptr_t a) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

// Exactly the predicate every FITQ dense kernel applies (`p31_use_split2` / `p30w2_use_split2`).
[[maybe_unused]] bool p31_host_split2(const FitqDenseParams& p) noexcept {
    return !p.out_is_f32 && p.y_out2 != nullptr && p.split_n > 0u && p.split_n < p.N && (p.split_n & 127u) == 0u;
}

bool p31_dec_ptrs_ok(const void* a_i8, const void* w_payload, const void* out_signs, const FitqDenseParams& p) noexcept {
    if (a_i8 == nullptr || w_payload == nullptr || !p31_is_aligned(a_i8, 16u)) return false;
    if (!p31_is_aligned(w_payload, (p.kind == FitqStorageKind::Plain8) ? 16u : 4u)) return false;
    return p.rot_out <= 1u || out_signs != nullptr;
}

void p31_launch_dec(hipStream_t s,
                    const void* a_i8,
                    const void* amax_f32,
                    const void* sum_a_i32,
                    const void* w_payload,
                    const void* s_row_f16,
                    const void* out_signs_u32,
                    void* y_out,
                    const FitqDenseParams& p) {
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    auto run = [&]<int CT, bool IS_P8, uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>() {
        constexpr uint32_t BN       = 16u * kTPW * kNW;
        constexpr uint32_t kThreads = 32u * kNW * kKW;
        const uint32_t     groups   = (p.N + BN - 1u) / BN;
        const uint32_t     grid_x   = avoid_2048_wave_stall(groups, 1u, kThreads);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p31_dense_dec<CT, IS_P8, kNW, kKW, kTPW, kRot>),
                           dim3(grid_x), dim3(kThreads), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.K, p.rot_out, IS_P8 ? 1.0f : p.unit, p.out_is_f32, ld_out,
                           static_cast<uint16_t*>(p.y_out2), p.split_n);
    };
    auto by_cfg = [&]<int CT, bool IS_P8>() {
        if (p.rot_out > 1u) {
            g_p31_dec_rot.fetch_add(1u, std::memory_order_relaxed);
            run.template operator()<CT, IS_P8, 4u, 4u, 2u, true>();  // BN = 128, 512 threads
        } else if (p.N >= kFitqP31DecMinNDefault) {
            run.template operator()<CT, IS_P8, 1u, 8u, 2u, false>(); // BN = 32, 256 threads
        } else {
            g_p31_dec_bn16.fetch_add(1u, std::memory_order_relaxed);
            run.template operator()<CT, IS_P8, 1u, 8u, 1u, false>(); // BN = 16, 256 threads (2x WGs)
        }
    };
    g_p31_dec.fetch_add(1u, std::memory_order_relaxed);
    if (p.kind == FitqStorageKind::Plain8) {
        by_cfg.template operator()<0, true>();
        return;
    }
    g_p31_dec_packed.fetch_add(1u, std::memory_order_relaxed);
    switch (p.code) {
        case FitqCodeType::T2:   by_cfg.template operator()<0, false>(); return;
        case FitqCodeType::T2P5: by_cfg.template operator()<1, false>(); return;
        case FitqCodeType::T3:   by_cfg.template operator()<2, false>(); return;
        case FitqCodeType::T3P5: by_cfg.template operator()<3, false>(); return;
        case FitqCodeType::T4:   by_cfg.template operator()<4, false>(); return;
        case FitqCodeType::T5:   by_cfg.template operator()<5, false>(); return;
        case FitqCodeType::T6:   by_cfg.template operator()<6, false>(); return;
        default: break; // unreachable: `fitq_p31_dense_dec_eligible` rejects unknown codes
    }
}

// W2 Plain8 decode (`kKC = 128`). Caller checked `fitq_p31_dense_dec_w2_eligible` + `p31_dec_ptrs_ok`.
void p31_launch_dec_w2(hipStream_t s,
                       const void* a_i8,
                       const void* amax_f32,
                       const void* sum_a_i32,
                       const void* w_payload,
                       const void* s_row_f16,
                       const void* out_signs_u32,
                       void* y_out,
                       const FitqDenseParams& p) {
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    auto run = [&]<uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot>() {
        constexpr uint32_t BN       = 16u * kTPW * kNW;
        constexpr uint32_t kThreads = 32u * kNW * kKW;
        const uint32_t     groups   = (p.N + BN - 1u) / BN;
        const uint32_t     grid_x   = avoid_2048_wave_stall(groups, 1u, kThreads);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p31_dense_dec<0, true, kNW, kKW, kTPW, kRot, 128u>),
                           dim3(grid_x), dim3(kThreads), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.K, p.rot_out, 1.0f, p.out_is_f32, ld_out,
                           static_cast<uint16_t*>(p.y_out2), p.split_n);
    };
    g_p31_dec.fetch_add(1u, std::memory_order_relaxed);
    g_p31_dec_w2.fetch_add(1u, std::memory_order_relaxed);
    if (p.rot_out > 1u) {
        g_p31_dec_rot.fetch_add(1u, std::memory_order_relaxed);
        run.template operator()<4u, 4u, 2u, true>();   // BN = 128, 512 threads
    } else if (p.N < kFitqP31DecW2Bn32MinN) {
        g_p31_dec_w2_bn16.fetch_add(1u, std::memory_order_relaxed);
        run.template operator()<1u, 8u, 1u, false>();  // BN = 16, 256 threads (N = 2048: 128 WGs, N = 4096: 256)
    } else {
        run.template operator()<1u, 8u, 2u, false>();  // BN = 32, 256 threads
    }
}

// P32 small-N Plain8 decode. Caller checked `fitq_p31_dense_dec_small_n_eligible` + `p31_dec_ptrs_ok`.
void p32_launch_dec_small_n(hipStream_t s,
                            const void* a_i8,
                            const void* amax_f32,
                            const void* sum_a_i32,
                            const void* w_payload,
                            const void* s_row_f16,
                            const void* out_signs_u32,
                            void* y_out,
                            const FitqDenseParams& p) {
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    auto run = [&]<uint32_t kNW, uint32_t kKW, uint32_t kTPW, bool kRot, uint32_t kKC>() {
        constexpr uint32_t BN       = 16u * kTPW * kNW;
        constexpr uint32_t kThreads = 32u * kNW * kKW;
        const uint32_t     groups   = (p.N + BN - 1u) / BN;
        const uint32_t     grid_x   = avoid_2048_wave_stall(groups, 1u, kThreads);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p31_dense_dec<0, true, kNW, kKW, kTPW, kRot, kKC>),
                           dim3(grid_x), dim3(kThreads), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.K, p.rot_out, 1.0f, p.out_is_f32, ld_out,
                           static_cast<uint16_t*>(p.y_out2), p.split_n);
    };
    const bool kc128 = (p.K & 127u) == 0u;
    const bool kw8   = (p.K / (kc128 ? 128u : 64u)) >= 8u;
    g_p31_dec.fetch_add(1u, std::memory_order_relaxed);
    g_p32_dec_small_n.fetch_add(1u, std::memory_order_relaxed);
    if (p.rot_out > 1u) {
        g_p31_dec_rot.fetch_add(1u, std::memory_order_relaxed);
        if (kc128) run.template operator()<4u, 4u, 2u, true, 128u>(); // BN = 128, 512 threads
        else       run.template operator()<4u, 4u, 2u, true, 64u>();
    } else if (kw8) {
        if (kc128) run.template operator()<1u, 8u, 1u, false, 128u>(); // BN = 16, 256 threads
        else       run.template operator()<1u, 8u, 1u, false, 64u>();
    } else {
        if (kc128) run.template operator()<1u, 4u, 1u, false, 128u>(); // BN = 16, 128 threads
        else       run.template operator()<1u, 4u, 1u, false, 64u>();
    }
}

bool p31_pf_w2_ptrs_ok(const void* a_i8, const void* w_payload, const void* out_signs, uint32_t rot_out) noexcept {
    return a_i8 != nullptr && w_payload != nullptr && p31_is_aligned(a_i8, 16u) && p31_is_aligned(w_payload, 16u) &&
           (rot_out <= 1u || out_signs != nullptr);
}

// Same grouped-swizzle width as `p30w2_swizzle_gm` / `fitq_pf_1x8_swizzle_gm`.
uint32_t p31_swizzle_gm(uint32_t mbk, uint32_t nbk) noexcept {
    if (mbk < 2u || nbk < 2u) return 0u;
    return (mbk < 8u) ? mbk : 8u;
}

void p31_launch_pf_w2(hipStream_t s,
                      const void* a_i8,
                      const void* amax_f32,
                      const void* sum_a_i32,
                      const void* w_payload,
                      const void* s_row_f16,
                      const void* out_signs_u32,
                      void* y_out,
                      const FitqDenseParams& p) {
    const uint32_t nbk    = (p.N + 255u) / 256u;
    const uint32_t mbk    = (p.M + 127u) / 128u;
    const uint32_t grid_x = avoid_2048_wave_stall(nbk * mbk, 1u, 512u);
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    g_p31_pf_w2.fetch_add(1u, std::memory_order_relaxed);
    hipLaunchKernelGGL(k_fitq_p31_dense_pf_w2, dim3(grid_x), dim3(512), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       static_cast<const uint8_t*>(w_payload),
                       static_cast<const uint16_t*>(s_row_f16),
                       static_cast<const uint32_t*>(out_signs_u32),
                       y_out,
                       p.M, p.N, p.K, p.rot_out, p.out_is_f32, ld_out,
                       static_cast<uint16_t*>(p.y_out2), p.split_n, p31_swizzle_gm(mbk, nbk));
}

// Final GEMM stage of every P31 chain: W2 prefill GEMM when eligible, else `launch_fitq_dense_p8_p30w2` (verbatim).
void p31_gemm_fallback(void* stream,
                       const void* a_i8,
                       const void* amax_f32,
                       const void* sum_a_i32,
                       const void* w_payload,
                       const void* s_row_f16,
                       const void* out_signs_u32,
                       void* y_out,
                       const FitqDenseParams& p,
                       void* splitk_ws) {
    if (fitq_p31_dense_pf_w2_eligible(p) && p31_pf_w2_ptrs_ok(a_i8, w_payload, out_signs_u32, p.rot_out)) {
        p31_launch_pf_w2(static_cast<hipStream_t>(stream), a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16,
                         out_signs_u32, y_out, p);
        return;
    }
    launch_fitq_dense_p8_p30w2(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p,
                               splitk_ws);
}

// Remaining rows `[m0, p.M)` through `p31_gemm_fallback` on offset pointers (exact; same output addressing).
[[maybe_unused]] void p31_rows_fallback(void* stream,
                       const void* a_i8,
                       const void* amax_f32,
                       const void* sum_a_i32,
                       const void* w_payload,
                       const void* s_row_f16,
                       const void* out_signs_u32,
                       void* y_out,
                       const FitqDenseParams& p,
                       uint32_t m0,
                       void* splitk_ws) {
    if (m0 >= p.M) return;
    FitqDenseParams q = p;
    q.M = p.M - m0;
    const bool     split2 = p31_host_split2(p);
    const uint64_t eb     = p.out_is_f32 ? 4u : 2u;
    const uint64_t ld     = split2 ? p.split_n : ((p.out_stride > 0u) ? p.out_stride : p.N);
    if (split2) q.y_out2 = static_cast<uint8_t*>(p.y_out2) + static_cast<uint64_t>(m0) * (p.N - p.split_n) * 2u;
    p31_gemm_fallback(stream,
                      static_cast<const int8_t*>(a_i8) + static_cast<uint64_t>(m0) * p.K,
                      static_cast<const float*>(amax_f32) + m0,
                      static_cast<const int32_t*>(sum_a_i32) + m0,
                      w_payload, s_row_f16, out_signs_u32,
                      static_cast<uint8_t*>(y_out) + static_cast<uint64_t>(m0) * ld * eb, q, splitk_ws);
}

// ---- hipBLASLt chunk plan (pure host arithmetic, identical in `prepare` and the launcher) ----
struct P31BlPlan {
    uint64_t ws_cap = 0u; // hipBLASLt workspace bytes at the start of `ws` (multiple of 256)
    uint32_t mc     = 0u; // rows per full chunk
};

bool p31_bl_plan(uint32_t M, uint32_t N, uint64_t ws_bytes, P31BlPlan* out) noexcept {
    if (M < kFitqP31BlasltMinM || N == 0u) return false;
    const uint64_t cap       = std::min<uint64_t>(kFitqP31BlasltAlgoWsBytes, ws_bytes / 4u) & ~uint64_t(255u);
    const uint64_t acc_bytes = ws_bytes - cap;
    const uint64_t fit       = acc_bytes / (static_cast<uint64_t>(N) * 4u);
    const int      ov        = g_p31_chunk_rows_override.load(std::memory_order_relaxed);
    // W2: chunk heights are ALWAYS multiples of 256 (bounded algo-cache key set {256, 512, .., mc} for arbitrary prefill
    // lengths; the < 256-row tail runs through the exact GEMM fallback).
    uint64_t mc = std::min<uint64_t>(fit, M);
    if (ov > 0) mc = std::min<uint64_t>(mc, static_cast<uint64_t>(ov));
    mc &= ~uint64_t(kFitqP31BlasltChunkAlign - 1u);
    if (mc < kFitqP31BlasltMinM) return false;
    out->ws_cap = cap;
    out->mc     = static_cast<uint32_t>(mc);
    return true;
}

// Chunks: `mc` rows each, the last one `(M - m0) & ~255` (>= 256) rows; the < 256-row remainder (if any) runs through
// `p31_gemm_fallback`. Returns the end row of the hipBLASLt-covered range (a multiple of 256).
[[maybe_unused]] uint32_t p31_bl_covered_rows(uint32_t M, uint32_t mc) noexcept {
    (void)mc;
    return M & ~(kFitqP31BlasltChunkAlign - 1u);
}

#if defined(MAGNETO_HAS_HIPBLASLT)

constexpr int32_t kP31MaxDevices = 64;

struct P31BlKey {
    int32_t  dev    = -1;
    uint32_t m      = 0u;
    uint32_t n      = 0u;
    uint32_t k      = 0u;
    uint64_t ws_cap = 0u;
    bool operator==(const P31BlKey&) const noexcept = default;
};

struct P31BlKeyHash {
    size_t operator()(const P31BlKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.dev)) << 32) ^ k.m;
        h = h * 0x9E3779B97F4A7C15ULL ^ ((static_cast<uint64_t>(k.n) << 32) | k.k);
        h = h * 0x9E3779B97F4A7C15ULL ^ k.ws_cap;
        return static_cast<size_t>(h ^ (h >> 29));
    }
};

// Immutable after creation except `ok` (cleared if a launch ever fails => later calls fall back without re-querying).
struct P31BlEntry {
    std::atomic<bool>       ok{false};
    hipblasLtHandle_t       handle = nullptr;
    hipblasLtMatmulDesc_t   desc   = nullptr;
    hipblasLtMatrixLayout_t la     = nullptr; // our W_s8 [N, K] row-major == col-major (K x N, ld K), op T
    hipblasLtMatrixLayout_t lb     = nullptr; // our A    [m, K] row-major == col-major (K x m, ld K), op N
    hipblasLtMatrixLayout_t lc     = nullptr; // our C    [m, N] row-major == col-major (N x m, ld N), I32
    hipblasLtMatmulAlgo_t   algo{};
};

// Process-lifetime state, deliberately leaked (no static destruction after the HIP runtime has been torn down). Every
// handle / entry is keyed by an explicit device id (no device-agnostic singleton).
struct P31BlState {
    std::mutex        mu;
    hipblasLtHandle_t handle[kP31MaxDevices]        = {};
    bool              handle_failed[kP31MaxDevices] = {};
    std::unordered_map<P31BlKey, std::unique_ptr<P31BlEntry>, P31BlKeyHash> cache;
};

P31BlState& p31_bl_state() {
    static P31BlState* const s = new P31BlState();
    return *s;
}

class P31DevGuard {
public:
    explicit P31DevGuard(int dev) noexcept {
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess && cur != dev && hipSetDevice(dev) == hipSuccess) {
            prev_     = cur;
            switched_ = true;
        }
    }
    ~P31DevGuard() {
        if (switched_) (void)hipSetDevice(prev_);
    }
    P31DevGuard(const P31DevGuard&)            = delete;
    P31DevGuard& operator=(const P31DevGuard&) = delete;

private:
    int  prev_     = -1;
    bool switched_ = false;
};

int p31_stream_device(hipStream_t s) noexcept {
    hipDevice_t d = -1;
    if (s != nullptr && hipStreamGetDevice(s, &d) == hipSuccess) return static_cast<int>(d);
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess) return -1;
    return cur;
}

// Unknown capture state is treated as capturing (conservative: never create handles / algos then).
bool p31_is_capturing(hipStream_t s) noexcept {
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cs) != hipSuccess) return true;
    return cs != hipStreamCaptureStatusNone;
}

void p31_bl_destroy(P31BlEntry& e) noexcept {
    if (e.la != nullptr) (void)hipblasLtMatrixLayoutDestroy(e.la);
    if (e.lb != nullptr) (void)hipblasLtMatrixLayoutDestroy(e.lb);
    if (e.lc != nullptr) (void)hipblasLtMatrixLayoutDestroy(e.lc);
    if (e.desc != nullptr) (void)hipblasLtMatmulDescDestroy(e.desc);
    e.la = e.lb = e.lc = nullptr;
    e.desc = nullptr;
}

// Builds descriptors + pins the first heuristic algo whose workspace fits. Caller holds `st.mu`, NOT capturing.
void p31_bl_build(P31BlState& st, const P31BlKey& key, P31BlEntry& e) {
    if (key.dev < 0 || key.dev >= kP31MaxDevices) return;
    const P31DevGuard guard(key.dev);
    if (st.handle[key.dev] == nullptr) {
        if (st.handle_failed[key.dev]) return;
        hipblasLtHandle_t h = nullptr;
        if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS || h == nullptr) {
            st.handle_failed[key.dev] = true;
            return;
        }
        st.handle[key.dev] = h;
    }
    e.handle = st.handle[key.dev];

    constexpr hipblasStatus_t kOk = HIPBLAS_STATUS_SUCCESS;
    const hipblasOperation_t  op_a = HIPBLAS_OP_T;
    const hipblasOperation_t  op_b = HIPBLAS_OP_N;
    bool good = hipblasLtMatmulDescCreate(&e.desc, HIPBLAS_COMPUTE_32I, HIP_R_32I) == kOk;
    good = good && hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == kOk;
    good = good && hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == kOk;
    good = good && hipblasLtMatrixLayoutCreate(&e.la, HIP_R_8I, key.k, key.n, static_cast<int64_t>(key.k)) == kOk;
    good = good && hipblasLtMatrixLayoutCreate(&e.lb, HIP_R_8I, key.k, key.m, static_cast<int64_t>(key.k)) == kOk;
    good = good && hipblasLtMatrixLayoutCreate(&e.lc, HIP_R_32I, key.n, key.m, static_cast<int64_t>(key.n)) == kOk;

    hipblasLtMatmulPreference_t pref = nullptr;
    good = good && hipblasLtMatmulPreferenceCreate(&pref) == kOk;
    const uint64_t max_ws = key.ws_cap;
    good = good && hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                                                         sizeof(max_ws)) == kOk;
    bool picked = false;
    if (good) {
        constexpr int kMaxHeuristics = 8;
        hipblasLtMatmulHeuristicResult_t res[kMaxHeuristics]{};
        int cnt = 0;
        if (hipblasLtMatmulAlgoGetHeuristic(e.handle, e.desc, e.la, e.lb, e.lc, e.lc, pref, kMaxHeuristics, res,
                                            &cnt) == kOk) {
            for (int i = 0; i < cnt && i < kMaxHeuristics; ++i) {
                if (res[i].state == kOk && static_cast<uint64_t>(res[i].workspaceSize) <= key.ws_cap) {
                    e.algo = res[i].algo;
                    picked = true;
                    break;
                }
            }
        }
    }
    if (pref != nullptr) (void)hipblasLtMatmulPreferenceDestroy(pref);
    if (!picked) {
        p31_bl_destroy(e);
        return;
    }
    e.ok.store(true, std::memory_order_release);
}

// Lookup (capturing: lookup only) or create the entry. Returns nullptr when unavailable.
const P31BlEntry* p31_bl_resolve(const P31BlKey& key, bool capturing) {
    P31BlState&                 st = p31_bl_state();
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.cache.find(key);
    if (it == st.cache.end()) {
        if (capturing) return nullptr;
        auto e = std::make_unique<P31BlEntry>();
        p31_bl_build(st, key, *e);
        it = st.cache.emplace(key, std::move(e)).first;
    }
    const P31BlEntry* e = it->second.get();
    return e->ok.load(std::memory_order_acquire) ? e : nullptr;
}

// Resolves every distinct chunk height of `plan` for `(M, N, K)` (the full chunk and a partial last chunk >= 256).
bool p31_bl_resolve_all(int dev, uint32_t M, uint32_t N, uint32_t K, const P31BlPlan& plan, bool capturing,
                        const P31BlEntry** e_full, const P31BlEntry** e_last, uint32_t* last_rows) {
    const uint32_t covered = p31_bl_covered_rows(M, plan.mc);
    // Heights used: `plan.mc` for every full chunk; the last chunk may be shorter (>= 256) when `covered % mc != 0`.
    const uint32_t tail = covered % plan.mc;
    *last_rows          = tail;
    *e_full = p31_bl_resolve(P31BlKey{dev, plan.mc, N, K, plan.ws_cap}, capturing);
    if (*e_full == nullptr) return false;
    *e_last = *e_full;
    if (tail != 0u) {
        *e_last = p31_bl_resolve(P31BlKey{dev, tail, N, K, plan.ws_cap}, capturing);
        if (*e_last == nullptr) return false;
    }
    return true;
}

#endif // MAGNETO_HAS_HIPBLASLT

// hipBLASLt prefill. Returns true iff the output was fully produced (hipBLASLt chunks + exact remainder / failure
// fallback); false => nothing was launched and `bl_fallback` was counted (caller continues its fallback chain).
bool p31_try_blaslt(hipStream_t s,
                    const void* a_i8,
                    const void* amax_f32,
                    const void* sum_a_i32,
                    const void* w_payload,
                    const void* s_row_f16,
                    const void* out_signs_u32,
                    void* y_out,
                    const FitqDenseParams& p,
                    const FitqP31DenseBlasltArgs* bl,
                    void* splitk_ws) {
    auto fallback = [&]() {
        g_p31_bl_fallback.fetch_add(1u, std::memory_order_relaxed);
        return false;
    };
#if defined(MAGNETO_HAS_HIPBLASLT)
    if (bl == nullptr || bl->w_s8 == nullptr || bl->ws == nullptr || a_i8 == nullptr) return fallback();
    if (!p31_is_aligned(a_i8, 16u) || !p31_is_aligned(bl->w_s8, 16u) || !p31_is_aligned(bl->ws, 256u)) return fallback();
    if (p.rot_out > 1u && out_signs_u32 == nullptr) return fallback();
    P31BlPlan plan;
    if (!p31_bl_plan(p.M, p.N, bl->ws_bytes, &plan)) return fallback();
    const int  dev       = p31_stream_device(s);
    const bool capturing = p31_is_capturing(s);
    const P31BlEntry* e_full = nullptr;
    const P31BlEntry* e_last = nullptr;
    uint32_t          tail   = 0u;
    if (!p31_bl_resolve_all(dev, p.M, p.N, p.K, plan, capturing, &e_full, &e_last, &tail)) return fallback();

    const P31DevGuard guard(dev);
    const uint32_t    covered = p31_bl_covered_rows(p.M, plan.mc);
    const uint32_t    ld_out  = (p.out_stride > 0u) ? p.out_stride : p.N;
    int32_t*          acc     = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(bl->ws) + plan.ws_cap);
    const int32_t     alpha   = 1;
    const int32_t     beta    = 0;
    g_p31_bl_pf.fetch_add(1u, std::memory_order_relaxed);
    for (uint32_t m0 = 0u; m0 < covered;) {
        const uint32_t    rows = std::min(plan.mc, covered - m0);
        const P31BlEntry* e    = (rows == plan.mc) ? e_full : e_last;
        const hipblasStatus_t st =
            hipblasLtMatmul(e->handle, e->desc, &alpha,
                            bl->w_s8, e->la,
                            static_cast<const int8_t*>(a_i8) + static_cast<uint64_t>(m0) * p.K, e->lb,
                            &beta, acc, e->lc, acc, e->lc, &e->algo, bl->ws, plan.ws_cap, s);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            // Never expected after a successful heuristic; stay exact and stop using this entry.
            const_cast<P31BlEntry*>(e)->ok.store(false, std::memory_order_release);
            p31_rows_fallback(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p, m0,
                              splitk_ws);
            return true;
        }
        g_p31_bl_gemm.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t grid_x = avoid_2048_wave_stall(rows, 1u, 256u);
        hipLaunchKernelGGL(k_fitq_p31_dense_bl_epi, dim3(grid_x), dim3(256), 0, s,
                           static_cast<const int32_t*>(acc),
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           static_cast<uint16_t*>(p.y_out2),
                           m0, rows, p.N, p.K, p.rot_out, p.out_is_f32, ld_out, p.split_n);
        g_p31_bl_epi.fetch_add(1u, std::memory_order_relaxed);
        m0 += rows;
    }
    (void)tail;
    if (covered < p.M) {
        g_p31_bl_rem.fetch_add(1u, std::memory_order_relaxed);
        p31_rows_fallback(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p, covered,
                          splitk_ws);
    }
    return true;
#else
    (void)s; (void)a_i8; (void)amax_f32; (void)sum_a_i32; (void)w_payload; (void)s_row_f16; (void)out_signs_u32;
    (void)y_out; (void)p; (void)bl; (void)splitk_ws;
    return fallback();
#endif
}

} // namespace

// ---- public gates ----
bool fitq_p31_dense_blaslt_pf_enabled() noexcept {
    const int ov = g_p31_bl_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    // [P31W3 pruned] opt-in default 0: 2-pass I32 acc + epi was 2.5-3% slower than p30w2 across all 7 PF points (+728/+1328 MiB).
    static const bool env_on = p31_env_default_off("MAGNETO_FITQ_P8_BLASLT_PF_P31");
    return env_on;
}

bool fitq_p31_dense_dec_enabled() noexcept {
    const int ov = g_p31_dec_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = p31_env_default_on("MAGNETO_FITQ_DENSE_DEC_P31");
    return env_on;
}

bool fitq_p31_dense_dec_small_m_enabled() noexcept {
    const int ov = g_p31_small_m_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = p31_env_default_off("MAGNETO_FITQ_DENSE_DEC_P31_SMALL_M");
    return env_on;
}

void fitq_p31_dense_set_blaslt_pf_override_for_test(int mode) {
    g_p31_bl_override.store(mode, std::memory_order_relaxed);
}

void fitq_p31_dense_set_dec_override_for_test(int mode) {
    g_p31_dec_override.store(mode, std::memory_order_relaxed);
}

void fitq_p31_dense_set_dec_small_m_override_for_test(int mode) {
    g_p31_small_m_override.store(mode, std::memory_order_relaxed);
}

uint32_t fitq_p31_dense_dec_min_n() noexcept {
    const int ov = g_p31_min_n_override.load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<uint32_t>(ov);
    static const uint32_t env_v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_DENSE_DEC_P31_MIN_N");
        if (s == nullptr || s[0] == '\0') return kFitqP31DecMinNDefault;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s || x == 0ul) return kFitqP31DecMinNDefault;
        return static_cast<uint32_t>(x > static_cast<unsigned long>(kFitqP31DecMaxN) ? kFitqP31DecMaxN : x);
    }();
    return env_v;
}

void fitq_p31_dense_set_dec_min_n_override_for_test(int min_n) {
    g_p31_min_n_override.store(min_n, std::memory_order_relaxed);
}

void fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(int rows) {
    g_p31_chunk_rows_override.store(rows, std::memory_order_relaxed);
}

uint32_t fitq_p31_dense_wmma_min_m(uint32_t base_min_m) noexcept {
    return fitq_p31_dense_dec_enabled() ? std::min(base_min_m, kFitqP31WmmaMinM) : base_min_m;
}

bool fitq_p31_dense_blaslt_pf_eligible(const FitqDenseParams& p) noexcept {
    return fitq_p31_dense_blaslt_pf_enabled() && p.kind == FitqStorageKind::Plain8 && p.M >= kFitqP31BlasltMinM &&
           p.K >= 64u && (p.K & 63u) == 0u && p.N >= 128u && (p.N & 3u) == 0u && p31_rot_ok(p.rot_out);
}

bool fitq_p31_dense_dec_eligible(const FitqDenseParams& p) noexcept {
    if (!fitq_p31_dense_dec_enabled()) return false;
    if (p.kind != FitqStorageKind::Plain8 && p.kind != FitqStorageKind::Packed) return false;
    if (p.kind == FitqStorageKind::Packed) {
        if (static_cast<uint32_t>(p.code) > static_cast<uint32_t>(FitqCodeType::T6)) return false;
        if ((p.N & 15u) != 0u) return false;
    }
    if (p.M == 0u || p.M > kFitqP31DecMaxM) return false;
    if (p.K < 64u || (p.K & 63u) != 0u) return false;
    if (p.N < fitq_p31_dense_dec_min_n() || p.N > kFitqP31DecMaxN) return false;
    return p31_rot_ok(p.rot_out);
}

bool fitq_p31_dense_blaslt_prepare(void* stream, uint32_t M, uint32_t N, uint32_t K, uint64_t ws_bytes) {
    FitqDenseParams q{};
    q.M = M; q.N = N; q.K = K; q.rot_out = 1u; q.kind = FitqStorageKind::Plain8;
    if (!fitq_p31_dense_blaslt_pf_eligible(q)) return false;
    P31BlPlan plan;
    if (!p31_bl_plan(M, N, ws_bytes, &plan)) return false;
#if defined(MAGNETO_HAS_HIPBLASLT)
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (p31_is_capturing(s)) return false;
    const P31BlEntry* e_full = nullptr;
    const P31BlEntry* e_last = nullptr;
    uint32_t          tail   = 0u;
    return p31_bl_resolve_all(p31_stream_device(s), M, N, K, plan, /*capturing=*/false, &e_full, &e_last, &tail);
#else
    (void)stream;
    return false;
#endif
}

uint64_t fitq_p31_dense_blaslt_cached_algos() noexcept {
#if defined(MAGNETO_HAS_HIPBLASLT)
    P31BlState&                 st = p31_bl_state();
    std::lock_guard<std::mutex> lock(st.mu);
    return static_cast<uint64_t>(st.cache.size());
#else
    return 0u;
#endif
}

FitqP31DenseCounters fitq_p31_dense_counters() noexcept {
    FitqP31DenseCounters c{};
    c.bl_pf       = g_p31_bl_pf.load(std::memory_order_relaxed);
    c.bl_gemm     = g_p31_bl_gemm.load(std::memory_order_relaxed);
    c.bl_epi      = g_p31_bl_epi.load(std::memory_order_relaxed);
    c.bl_rem      = g_p31_bl_rem.load(std::memory_order_relaxed);
    c.bl_fallback = g_p31_bl_fallback.load(std::memory_order_relaxed);
    c.dec         = g_p31_dec.load(std::memory_order_relaxed);
    c.dec_rot     = g_p31_dec_rot.load(std::memory_order_relaxed);
    c.dec_bn16    = g_p31_dec_bn16.load(std::memory_order_relaxed);
    c.dec_packed  = g_p31_dec_packed.load(std::memory_order_relaxed);
    c.dec_small_m = g_p31_dec_small_m.load(std::memory_order_relaxed);
    c.lowered     = g_p31_lowered.load(std::memory_order_relaxed);
    c.pf_w2       = g_p31_pf_w2.load(std::memory_order_relaxed);
    c.dec_w2      = g_p31_dec_w2.load(std::memory_order_relaxed);
    c.dec_w2_bn16 = g_p31_dec_w2_bn16.load(std::memory_order_relaxed);
    c.dec_small_n = g_p32_dec_small_n.load(std::memory_order_relaxed);
    return c;
}

void fitq_p31_dense_reset_counters_for_test() noexcept {
    for (std::atomic<uint64_t>* a : {&g_p31_bl_pf, &g_p31_bl_gemm, &g_p31_bl_epi, &g_p31_bl_rem, &g_p31_bl_fallback,
                                     &g_p31_dec, &g_p31_dec_rot, &g_p31_dec_bn16, &g_p31_dec_packed,
                                     &g_p31_dec_small_m, &g_p31_lowered, &g_p31_pf_w2, &g_p31_dec_w2,
                                     &g_p31_dec_w2_bn16, &g_p32_dec_small_n}) {
        a->store(0u, std::memory_order_relaxed);
    }
}

// ---- W2 gates / predicates ----
bool fitq_p31_dense_pf_w2_enabled() noexcept {
    const int ov = g_p31_pf_w2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = p31_env_default_off("MAGNETO_FITQ_P8_PF_GEMM_W2_P31");
    return env_on;
}

bool fitq_p31_dense_dec_w2_enabled() noexcept {
    const int ov = g_p31_dec_w2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = p31_env_default_on("MAGNETO_FITQ_DENSE_DEC_P31_W2");
    return env_on;
}

void fitq_p31_dense_set_pf_w2_override_for_test(int mode) {
    g_p31_pf_w2_override.store(mode, std::memory_order_relaxed);
}

void fitq_p31_dense_set_dec_w2_override_for_test(int mode) {
    g_p31_dec_w2_override.store(mode, std::memory_order_relaxed);
}

uint32_t fitq_p31_dense_pf_w2_min_blocks() noexcept {
    const int ov = g_p31_pf_w2_min_blocks_override.load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<uint32_t>(ov);
    static const uint32_t env_v =
        p31_env_u32("MAGNETO_FITQ_P8_PF_GEMM_W2_P31_MIN_BLOCKS", kFitqP31PfW2MinBlocksDefault, 1u << 20);
    return env_v;
}

void fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(int blocks) {
    g_p31_pf_w2_min_blocks_override.store(blocks, std::memory_order_relaxed);
}

uint32_t fitq_p31_dense_dec_w2_min_n() noexcept {
    const int ov = g_p31_dec_w2_min_n_override.load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<uint32_t>(ov);
    static const uint32_t env_v =
        p31_env_u32("MAGNETO_FITQ_DENSE_DEC_P31_W2_MIN_N", kFitqP31DecW2MinNDefault, kFitqP31DecMaxN);
    return env_v;
}

void fitq_p31_dense_set_dec_w2_min_n_override_for_test(int min_n) {
    g_p31_dec_w2_min_n_override.store(min_n, std::memory_order_relaxed);
}

uint32_t fitq_p31_dense_dec_w2_rot_min_n() noexcept {
    const int ov = g_p31_dec_w2_rot_min_n_override.load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<uint32_t>(ov);
    static const uint32_t env_v =
        p31_env_u32("MAGNETO_FITQ_DENSE_DEC_P31_W2_ROT_MIN_N", kFitqP31DecW2RotMinNDefault, kFitqP31DecMaxN);
    return env_v;
}

void fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(int min_n) {
    g_p31_dec_w2_rot_min_n_override.store(min_n, std::memory_order_relaxed);
}

bool fitq_p31_dense_pf_w2_eligible(const FitqDenseParams& p) noexcept {
    if (!fitq_p31_dense_pf_w2_enabled()) return false;
    if (p.kind != FitqStorageKind::Plain8 || p.M < kFitqP31PfW2MinM || p.N == 0u) return false;
    if (p.K < 64u || (p.K & 63u) != 0u || !p31_rot_ok(p.rot_out)) return false;
    const uint64_t blocks = static_cast<uint64_t>((p.M + 127u) / 128u) * ((p.N + 255u) / 256u);
    return blocks >= fitq_p31_dense_pf_w2_min_blocks();
}

bool fitq_p31_dense_dec_w2_eligible(const FitqDenseParams& p) noexcept {
    if (!fitq_p31_dense_dec_enabled() || !fitq_p31_dense_dec_w2_enabled()) return false;
    if (p.kind != FitqStorageKind::Plain8) return false;
    if (p.M == 0u || p.M > kFitqP31DecMaxM) return false;
    if (p.K < 128u || (p.K & 127u) != 0u) return false;
    if (p.N > kFitqP31DecMaxN || !p31_rot_ok(p.rot_out)) return false;
    return p.N >= ((p.rot_out > 1u) ? fitq_p31_dense_dec_w2_rot_min_n() : fitq_p31_dense_dec_w2_min_n());
}

// ---- P32 Slice 3 gate / predicate ----
bool fitq_p31_dense_dec_small_n_enabled() noexcept {
    const int ov = g_p32_dec_small_n_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = p31_env_default_on("MAGNETO_FITQ_DENSE_DEC_SMALL_N_P32");
    return env_on;
}

void fitq_p31_dense_set_dec_small_n_override_for_test(int mode) {
    g_p32_dec_small_n_override.store(mode, std::memory_order_relaxed);
}

bool fitq_p31_dense_dec_small_n_eligible(const FitqDenseParams& p) noexcept {
    if (!fitq_p31_dense_dec_enabled() || !fitq_p31_dense_dec_small_n_enabled()) return false;
    if (p.kind != FitqStorageKind::Plain8) return false;
    if (p.M == 0u || p.M > kFitqP31DecMaxM) return false;
    if (p.K < 64u || (p.K & 63u) != 0u) return false;
    if (p.N > kFitqP31DecMaxN || !p31_rot_ok(p.rot_out)) return false;
    if (p.rot_out > 1u) return p.N >= kFitqP32DecSmallNRotMin && (p.N & 127u) == 0u;
    return p.N >= kFitqP32DecSmallNMin;
}

// ---- public launchers ----
void launch_fitq_p31_dense_p8_to_s8(void* stream, const void* w_u8, void* w_s8, uint64_t bytes) {
    if (bytes == 0u || w_u8 == nullptr || w_s8 == nullptr) return;
    const bool     vec      = p31_is_aligned(w_u8, 16u) && p31_is_aligned(w_s8, 16u);
    const uint64_t n_vec    = vec ? (bytes / 16u) : 0u;
    const uint64_t tail_beg = n_vec * 16u;
    const uint64_t work     = std::max<uint64_t>(n_vec, bytes - tail_beg);
    const uint32_t grid     = static_cast<uint32_t>(std::clamp<uint64_t>((work + 255u) / 256u, 1u, 8192u));
    hipLaunchKernelGGL(k_fitq_p31_dense_p8_to_s8, dim3(grid), dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint4*>(w_u8), static_cast<uint4*>(w_s8), n_vec,
                       static_cast<const uint8_t*>(w_u8), static_cast<uint8_t*>(w_s8), tail_beg, bytes);
}

void launch_fitq_p31_dense_wmma(void* stream,
                                const void* a_i8,
                                const void* amax_f32,
                                const void* sum_a_i32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_out,
                                const FitqDenseParams& p,
                                void* splitk_ws,
                                const FitqP31DenseBlasltArgs* bl) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (fitq_p31_dense_blaslt_pf_eligible(p) &&
        p31_try_blaslt(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p, bl, splitk_ws)) {
        return;
    }
    if (p31_dec_ptrs_ok(a_i8, w_payload, out_signs_u32, p)) {
        if (fitq_p31_dense_dec_w2_eligible(p)) {
            p31_launch_dec_w2(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p);
            return;
        }
        if (fitq_p31_dense_dec_eligible(p)) {
            p31_launch_dec(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p);
            return;
        }
        if (fitq_p31_dense_dec_small_n_eligible(p)) {
            p32_launch_dec_small_n(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p);
            return;
        }
    }
    p31_gemm_fallback(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p, splitk_ws);
}

void launch_fitq_p31_dense_simt(void* stream,
                                const void* a_i8,
                                const void* amax_f32,
                                const void* sum_a_i32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_out,
                                const FitqDenseParams& p,
                                void* splitk_f32_scratch) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    const bool dec_on = fitq_p31_dense_dec_enabled();
    const bool dense  = (p.kind == FitqStorageKind::Plain8 || p.kind == FitqStorageKind::Packed);
    // (a) WMMA threshold 8 -> 4 (lm_head-sized N keeps the SIMT GEMV fast paths).
    if (dec_on && dense && p.M >= kFitqP31WmmaMinM && p.M < 8u && p.N <= kFitqP31DecMaxN) {
        g_p31_lowered.fetch_add(1u, std::memory_order_relaxed);
        launch_fitq_p31_dense_wmma(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p,
                                   splitk_f32_scratch, nullptr);
        return;
    }
    // (b) opt-in: M in [1, 3] on the P31 LDS decode kernel (W2 variant first).
    if (p.M < kFitqP31WmmaMinM && fitq_p31_dense_dec_small_m_enabled() &&
        p31_dec_ptrs_ok(a_i8, w_payload, out_signs_u32, p)) {
        const bool w2 = fitq_p31_dense_dec_w2_eligible(p);
        if (w2 || fitq_p31_dense_dec_eligible(p)) {
            g_p31_dec_small_m.fetch_add(1u, std::memory_order_relaxed);
            hipStream_t s = static_cast<hipStream_t>(stream);
            if (w2) p31_launch_dec_w2(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p);
            else    p31_launch_dec(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p);
            return;
        }
        if (fitq_p31_dense_dec_small_n_eligible(p)) {
            g_p31_dec_small_m.fetch_add(1u, std::memory_order_relaxed);
            p32_launch_dec_small_n(static_cast<hipStream_t>(stream), a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16,
                                   out_signs_u32, y_out, p);
            return;
        }
    }
    launch_fitq_dense_a8_simt_p30w2(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p,
                                    splitk_f32_scratch);
}

} // namespace magneto::kernels
