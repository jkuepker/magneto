// core/kernels/fitq2_wmma.hip — High-Throughput `gfx1201` (RDNA 4) INT8 WMMA (`v_wmma_i32_16x16x16_iu8`)
// Dense GEMM + Grouped Heterogeneous MoE Prefill & Batched Decode Kernels for FITQ 2.0.
//
// Design invariants:
//   - 383 TOPS INT8 WMMA mainloop (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_i8, false, b_u8, c, false)`).
//   - ZERO weight LDS: every FITQ 2.0 `16x16` tile (all 15 codes `fq0p5`..`fq6`, native `input_major` `[K/16, N/16, W]`)
//     is fetched coalesced into wave registers and unpacked via `__shfl` straight into `uint2 b_frag`.
//   - Block-128 dynamic A8 scaling: accumulates exact `v8i32` across `b_a8 / 16` (=8) K-tiles, then converts and
//     accumulates `scale_blk[m, b] * float(acc_blk)` into `float[8]` accumulators, followed by the factored-centre
//     epilogue `s_row_f32[n] * unit * (acc_f32 - centre * weighted_suma[m])` and fused `R_out^{-1}`.
//   - LDS-only `g_inv=0` barriers (`lds_barrier()`), NEVER `__syncthreads()`.
//   - Strict VGPR budget (`PRIV=0, VSP=0, SSP=0` across 100% of compiled kernels): `__launch_bounds__(256, 2)`
//     for `<= 64` acc VGPRs (`BM=16/64` dense, `BM=16/32` w13, `BM=16/64` w2) and `__launch_bounds__(256, 1)`
//     for `128` acc VGPRs (`BM=128` dense, `BM=64` w13, `BM=128` w2).
//   - Cross-chunk rolling weight prefetch (`w_carry` / `wg_carry`+`wu_carry`), pipelined Plain8 half-chunk `uint4`
//     streaming, and LDS-preloaded `s_sc` (`scale_blk_f32`) eliminating per-block global scale loads inside K-loops.

#include "fitq2_device.cuh"

#include <type_traits>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

inline uint32_t fitq2_avoid_2048_stall_gy(uint32_t gx, uint32_t gy, uint32_t block_threads) noexcept {
    const uint32_t waves_per_blk = (block_threads + kWaveSize - 1u) / kWaveSize;
    const uint64_t per_y         = static_cast<uint64_t>(gx) * static_cast<uint64_t>(waves_per_blk);
    if (per_y == 0ULL || (per_y & 2047ULL) == 0ULL) return gy;
    uint32_t g = gy;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint64_t tot = static_cast<uint64_t>(g) * per_y;
        if (tot < 1984ULL) return g;
        const uint64_t rem = tot & 2047ULL;
        if (rem > 64ULL && rem < 1984ULL) return g;
        ++g;
    }
    return g;
}

inline uint32_t fitq2_dense_swizzle_gm(uint32_t mbk, uint32_t nbk) noexcept {
    if (mbk < 2u || nbk < 2u) return 0u;
    return (mbk < 8u) ? mbk : 8u;
}

// ============================================================================
// 0. Runtime Mixed-Code FITQ 2.0 Tile Helpers (All 15 Codes, SGPR-Uniform)
// ============================================================================
// Used by the single-launch mixed-code MoE WMMA kernels (`w13_any`, `w2_any`):
// every thread in a workgroup processes the same expert `e`, so `ct = desc.code_type`
// is 100% SGPR-uniform. Metadata is loaded from one 32-bit packed constant table
// entry, `fitq2_make_lane_map_any` packs the per-lane ring map into 2 VGPRs (`uint2`)
// before the K-loop, and `fitq2_wmma_fetch_tile_any` / `fitq2_wmma_unpack_any` execute
// compact scalar-branched decode with zero spills (`PRIV=0, VSP=0, SSP=0`).

struct Fitq2RuntimeMeta {
    uint32_t W;
    uint32_t Wc;
    uint32_t Wf;
    uint32_t sc_bits;
    uint32_t L;
};

__device__ __forceinline__ Fitq2RuntimeMeta fitq2_runtime_meta(uint32_t ct) {
    // Packed per-code entry: Wc | (Wf << 8) | (sc_bits << 16) | (L << 24)
    static constexpr uint32_t kPackedMeta[15] = {
        4u  | (0u  << 8) | (8u  << 16) | (32u << 24), // 0:  fq0p5
        6u  | (0u  << 8) | (12u << 16) | (32u << 24), // 1:  fq0p75
        8u  | (0u  << 8) | (8u  << 16) | (32u << 24), // 2:  fq1
        10u | (0u  << 8) | (10u << 16) | (32u << 24), // 3:  fq1p25
        12u | (0u  << 8) | (12u << 16) | (32u << 24), // 4:  fq1p5
        14u | (0u  << 8) | (7u  << 16) | (32u << 24), // 5:  fq1p75
        16u | (0u  << 8) | (8u  << 16) | (32u << 24), // 6:  fq2
        20u | (0u  << 8) | (10u << 16) | (32u << 24), // 7:  fq2p5
        16u | (8u  << 8) | (8u  << 16) | (32u << 24), // 8:  fq3
        12u | (16u << 8) | (6u  << 16) | (24u << 24), // 9:  fq3p5
        16u | (16u << 8) | (8u  << 16) | (32u << 24), // 10: fq4
        20u | (16u << 8) | (10u << 16) | (32u << 24), // 11: fq4p5
        16u | (24u << 8) | (8u  << 16) | (32u << 24), // 12: fq5
        12u | (32u << 8) | (6u  << 16) | (24u << 24), // 13: fq5p5
        16u | (32u << 8) | (8u  << 16) | (32u << 24), // 14: fq6
    };
    const uint32_t pk = kPackedMeta[ct];
    Fitq2RuntimeMeta m{};
    m.Wc      = pk & 0xFFu;
    m.Wf      = (pk >> 8) & 0xFFu;
    m.W       = m.Wc + m.Wf;
    m.sc_bits = (pk >> 16) & 0xFFu;
    m.L       = (pk >> 24) & 0xFFu;
    return m;
}

__device__ __forceinline__ uint2 fitq2_make_lane_map_any(uint32_t ct,
                                                         const Fitq2RuntimeMeta& meta,
                                                         uint32_t lane) {
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t B_c    = meta.Wc << 5;
    const uint32_t bias   = B_c - meta.L;

    auto step_loc = [&](uint32_t t, uint32_t& j0, uint32_t& j1, uint32_t& off) {
        const uint32_t raw = (t + 1u) * meta.sc_bits + bias;
        const uint32_t s0  = (raw >= B_c) ? (raw - B_c) : raw;
        j0                 = s0 >> 5;
        j1                 = (j0 + 1u < meta.Wc) ? (j0 + 1u) : 0u;
        off                = s0 & 31u;
    };

    uint32_t j0_0 = 0u, j1_0 = 0u, off0 = 0u;
    uint32_t j0_1 = 0u, j1_1 = 0u, off1 = 0u;
    if (ct < 2u) {
        // V = 16 (fq0p5, fq0p75)
        const uint32_t t0 = n;
        step_loc(t0, j0_0, j1_0, off0);
        j0_1 = t0 & 3u; // phase
    } else if (ct < 5u) {
        // V = 8 (fq1, fq1p25, fq1p5)
        const uint32_t t0 = (n << 1) | k_half;
        step_loc(t0, j0_0, j1_0, off0);
        j0_1 = t0 & 3u; // phase
    } else {
        // V = 4 (fq1p75..fq6)
        const uint32_t t0 = (n << 2) | (k_half << 1);
        step_loc(t0, j0_0, j1_0, off0);
        step_loc(t0 + 1u, j0_1, j1_1, off1);
    }
    const uint32_t map0 = j0_0 | (j1_0 << 8) | (off0 << 16) | (j0_1 << 24);
    const uint32_t map1 = j1_1 | (off1 << 8);
    return make_uint2(map0, map1);
}

__device__ __forceinline__ uint2 fitq2_wmma_fetch_tile_any(const uint32_t* __restrict__ tile_ptr,
                                                           uint32_t Wc,
                                                           uint32_t Wf,
                                                           uint32_t lane) {
    const uint32_t wc = (lane < Wc) ? tile_ptr[lane] : 0u;
    const uint32_t wf = (Wf != 0u && lane < Wf) ? tile_ptr[Wc + lane] : 0u;
    return make_uint2(wc, wf);
}

__device__ __forceinline__ uint2 fitq2_wmma_unpack_any(uint2 regs,
                                                       uint32_t ct,
                                                       uint2 lmap,
                                                       uint32_t lane) {
    const uint32_t wc_reg = regs.x;
    const uint32_t map0   = lmap.x;
    const uint32_t j0_0   = map0 & 0xFFu;
    const uint32_t j1_0   = (map0 >> 8) & 0xFFu;
    const uint32_t off0   = (map0 >> 16) & 0xFFu;
    const uint32_t j0_1   = (map0 >> 24) & 0xFFu;
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;

    const uint32_t w0_0 = __shfl(wc_reg, static_cast<int>(j0_0));
    const uint32_t w1_0 = __shfl(wc_reg, static_cast<int>(j1_0));
    uint32_t       x0   = fitq_align_msb_window(w0_0, w1_0, off0);

    // Dominant MoE fast path: V = 4 (`ct in 5..14`, `fq1p75..fq6`)
    if (__builtin_expect(ct >= 5u, 1)) {
        const uint32_t map1 = lmap.y;
        const uint32_t j1_1 = map1 & 0xFFu;
        const uint32_t off1 = (map1 >> 8) & 0xFFu;
        const uint32_t w0_1 = __shfl(wc_reg, static_cast<int>(j0_1));
        const uint32_t w1_1 = __shfl(wc_reg, static_cast<int>(j1_1));
        uint32_t       x1   = fitq_align_msb_window(w0_1, w1_1, off1);

        // `kL == 24` bitmask: `ct == 9` (fq3p5) or `ct == 13` (fq5p5)
        if (((0x2200u >> ct) & 1u) != 0u) {
            x0 >>= 8;
            x1 >>= 8;
        }

        // `ph0 = k_half << 1` (0 or 2), `ph1 = ph0 + 1` (1 or 3): 1 select each instead of 3-way ternary!
        const uint32_t k0_0 = (k_half == 0u) ? 0xA4B0A0D3u : 0x67BC822Du;
        const uint32_t k0_1 = (k_half == 0u) ? 0x56A38BFBu : 0xED744423u;
        uint32_t       cv0  = fq2_q2_from_word(x0 * k0_0);
        uint32_t       cv1  = fq2_q2_from_word(x1 * k0_1);

        // Non-Q2 coarse (`ct in {6,7,10,11,12,13,14}`): Q2 bitmask is `(1<<5)|(1<<8)|(1<<9) = 0x0320`.
        if (((0x0320u >> ct) & 1u) == 0u) {
            const uint32_t k1_0 = (k_half == 0u) ? 0xCA260199u : 0x30541CA5u;
            const uint32_t k1_1 = (k_half == 0u) ? 0xE0A3BAE7u : 0x6764AA37u;
            const uint32_t B0   = x0 * k1_0;
            const uint32_t B1   = x1 * k1_1;
            if (__builtin_expect(ct != 14u, 1)) {
                cv0 += B0 & 0x0F0F0F0Fu;
                cv1 += B1 & 0x0F0F0F0Fu;
            } else {
                cv0 += fq2_q2_from_word(B0);
                cv1 += fq2_q2_from_word(B1);
            }
        }

        if (ct < 8u) {
            return make_uint2(cv0, cv1);
        }

        // Split V = 4 (`ct in 8..14`)
        const uint32_t wf_reg = regs.y;
        if (__builtin_expect(ct <= 11u, 1)) {
            if (__builtin_expect(ct != 8u, 1)) {
                // fq3p5, fq4, fq4p5: f=2, sc=1, delta=4 (dominant MoE codes)
                const uint32_t u   = __shfl(wf_reg, static_cast<int>(n));
                const uint32_t sh  = k_half << 2;
                const uint32_t fv0 = (u >> sh) & 0x03030303u;
                const uint32_t fv1 = (u >> (sh + 2u)) & 0x03030303u;
                return make_uint2(cv0 + (fv0 << 2), cv1 + (fv1 << 2));
            }
            // fq3: f=1, sc=1, delta=8
            const uint32_t u   = __shfl(wf_reg, static_cast<int>(n >> 1));
            const uint32_t sh  = ((n & 1u) << 2) | (k_half << 1);
            const uint32_t fv0 = (u >> sh) & 0x01010101u;
            const uint32_t fv1 = (u >> (sh + 1u)) & 0x01010101u;
            return make_uint2(cv0 + (fv0 << 3), cv1 + (fv1 << 3));
        }
        if (ct == 12u) {
            // fq5: f=3, sc=4, delta=7 (branchless across lanes to avoid EXEC-mask SGPR pressure)
            const uint32_t g        = n >> 1;
            const uint32_t u0       = __shfl(wf_reg, static_cast<int>(3u * g + 0u));
            const uint32_t u1       = __shfl(wf_reg, static_cast<int>(3u * g + 1u));
            const uint32_t u2       = __shfl(wf_reg, static_cast<int>(3u * g + 2u));
            const uint32_t pair_sel = ((n & 1u) << 1) | k_half;
            const uint32_t u_sel    = (pair_sel == 0u) ? u0 : ((pair_sel == 1u) ? u1 : u2);
            const uint32_t fv0_012  = u_sel & 0x07070707u;
            const uint32_t fv1_012  = (u_sel >> 3) & 0x07070707u;
            const uint32_t fv0_3    = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            const uint32_t fv1_3    = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            const uint32_t fv0      = (pair_sel == 3u) ? fv0_3 : fv0_012;
            const uint32_t fv1      = (pair_sel == 3u) ? fv1_3 : fv1_012;
            return make_uint2((cv0 << 2) + 7u * fv0, (cv1 << 2) + 7u * fv1);
        }
        // fq5p5, fq6: f=4, sc=3, delta=4
        const uint32_t u   = __shfl(wf_reg, static_cast<int>((n << 1) + k_half));
        const uint32_t fv0 = u & 0x0F0F0F0Fu;
        const uint32_t fv1 = (u >> 4) & 0x0F0F0F0Fu;
        return make_uint2(3u * cv0 + (fv0 << 2), 3u * cv1 + (fv1 << 2));
    }

    // Cold path: V = 16 (`ct=0,1`) or V = 8 (`ct=2,3,4`); phase is stored in `j0_1`.
    const uint32_t A = x0 * fq2_k0(j0_1);
    if (ct < 2u) {
        const uint32_t S   = (ct == 1u) ? (A - ((A >> 1) & 0x55555555u)) : A;
        const uint32_t sh0 = k_half << 2;
        return make_uint2((S >> sh0) & 0x03030303u, (S >> (sh0 + 2u)) & 0x03030303u);
    }
    if (ct == 2u) {
        return make_uint2(A & 0x0F0F0F0Fu, (A >> 4) & 0x0F0F0F0Fu);
    }
    const uint32_t B = x0 * fq2_k1(j0_1);
    return make_uint2(fq2_q2_from_word(A), fq2_q2_from_word(B));
}

// ============================================================================
// 1. Dense INT8 WMMA Epilogue Store Helper (F32 / BF16 / Optional split_n)
// ============================================================================

__device__ __forceinline__ void wmma_store_dense_row(const float* __restrict__ s_row_buf,
                                                     const uint32_t* __restrict__ out_signs_u32,
                                                     void* __restrict__ y_out,
                                                     uint16_t* __restrict__ y_out2,
                                                     uint32_t m_idx,
                                                     uint32_t n0,
                                                     uint32_t N,
                                                     uint32_t rot_out,
                                                     bool out_is_f32,
                                                     uint32_t out_stride,
                                                     uint32_t split_n,
                                                     uint32_t lane) {
    const uint32_t col4   = lane * 4u;
    const uint32_t g_col0 = n0 + col4;
    const float4   v4     = *reinterpret_cast<const float4*>(s_row_buf + col4);
    float v[4] = {v4.x, v4.y, v4.z, v4.w};
    if (rot_out > 1u && out_signs_u32 != nullptr) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g_col0 + i < N) v[i] *= fitq_sign_at(out_signs_u32, g_col0 + i);
        }
    }

    const bool use_split2 = (!out_is_f32 && y_out2 != nullptr && split_n > 0u && split_n < N);
    if (out_is_f32) {
        const uint32_t ld  = (out_stride > 0u) ? out_stride : N;
        float*         dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m_idx) * ld + g_col0;
        if ((g_col0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g_col0 + i < N) dst[i] = v[i];
            }
        }
    } else if (!use_split2) {
        const uint32_t ld  = (out_stride > 0u) ? out_stride : N;
        uint16_t*      dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m_idx) * ld + g_col0;
        if ((g_col0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            const uint32_t b0 = f2bf_rne(v[0]), b1 = f2bf_rne(v[1]);
            const uint32_t b2 = f2bf_rne(v[2]), b3 = f2bf_rne(v[3]);
            *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g_col0 + i < N) dst[i] = f2bf_rne(v[i]);
            }
        }
    } else {
        const uint32_t  ld0 = split_n;
        const uint32_t  ld1 = N - split_n;
        uint16_t* const d0  = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m_idx) * ld0;
        uint16_t* const d1  = y_out2 + static_cast<uint64_t>(m_idx) * ld1;
        if ((g_col0 + 4u <= split_n) && ((reinterpret_cast<uintptr_t>(d0 + g_col0) & 7u) == 0u)) {
            const uint32_t b0 = f2bf_rne(v[0]), b1 = f2bf_rne(v[1]);
            const uint32_t b2 = f2bf_rne(v[2]), b3 = f2bf_rne(v[3]);
            *reinterpret_cast<uint2*>(d0 + g_col0) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        } else if ((g_col0 >= split_n) && (g_col0 + 4u <= N) &&
                   ((reinterpret_cast<uintptr_t>(d1 + (g_col0 - split_n)) & 7u) == 0u)) {
            const uint32_t b0 = f2bf_rne(v[0]), b1 = f2bf_rne(v[1]);
            const uint32_t b2 = f2bf_rne(v[2]), b3 = f2bf_rne(v[3]);
            *reinterpret_cast<uint2*>(d1 + (g_col0 - split_n)) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = g_col0 + i;
                if (gc < split_n) d0[gc] = f2bf_rne(v[i]);
                else if (gc < N)  d1[gc - split_n] = f2bf_rne(v[i]);
            }
        }
    }
}

// ============================================================================
// 2. Dense INT8 WMMA GEMM (`1x8` Wave Layout, `BM = 16`, `64`, or `128`, `BN = 128`, `BK = 64`)
// ============================================================================
// Each wave owns 16 output cols and `M_TILES = BM / 16` M-tiles (`1`, `4`, or `8`):
//   - `BM = 16`:  `acc_blk[1]` (8)  + `acc_f32[1][8]` (8)  = 16 acc VGPRs  (`__launch_bounds__(256, 2)`, ~10.1 KiB LDS)
//   - `BM = 64`:  `acc_blk[4]` (32) + `acc_f32[4][8]` (32) = 64 acc VGPRs  (`__launch_bounds__(256, 2)`, ~18.5 KiB LDS)
//   - `BM = 128`: `acc_blk[8]` (64) + `acc_f32[8][8]` (64) = 128 acc VGPRs (`__launch_bounds__(256, 1)`, ~37.0 KiB LDS)

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, (BM >= 128u) ? 1 : 2)
void k_fitq2_dense_a8_wmma(const int8_t* __restrict__ a_i8,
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
                           uint32_t split_n,
                           uint32_t swizzle_gm) {
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u; // 80 B/row -> bank-conflict-free LDS
    constexpr uint32_t M_TILES    = BM / 16u;
    constexpr uint32_t kMaxScBlks = 32u;
    constexpr uint32_t kScStride  = kMaxScBlks + 1u; // +1 pad -> 0 LDS bank conflicts between k_half=0 and k_half=1
    constexpr float    kCentre    = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
    // Host-gated fast path for BM >= 64: `num_blks <= 32`, `b_a8 >= 64`, `b_a8 % 64 == 0`, `K % 64 == 0`.
    // Eliminates all runtime `use_s_sc` / `chunk_aligned_blk` branches and global scale loads from the K-loop!
    constexpr bool     kFastPath  = (BM >= 64u);

    const uint32_t nbk = (N + BN - 1u) / BN;
    const uint32_t mbk = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    if (pid >= nbk * mbk) return;

    uint32_t m_blk = 0u;
    uint32_t n_blk = 0u;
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

    const uint32_t rows   = min(BM, M - m0);
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> output cols [n0 + wave*16, +16)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
        alignas(16) float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_sc[BM][kScStride];

    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const bool     use_s_sc      = kFastPath || (num_blks <= kMaxScBlks);

    if (tid < BM) {
        s_wsuma[tid] = (tid < rows) ? wsuma_f32[m0 + tid] : 0.0f;
    }
    if (use_s_sc) {
        for (uint32_t r_loc = wave; r_loc < BM; r_loc += 8u) {
            if (lane < num_blks) {
                s_sc[r_loc][lane] = (r_loc < rows)
                    ? scale_blk_f32[static_cast<uint64_t>(m0 + r_loc) * num_blks + lane]
                    : 0.0f;
            }
        }
    }

    v8i32 acc_blk[M_TILES];
    float acc_f32[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc_f32[ms][j] = 0.0f;
    }

    const uint32_t row_w  = n0 + wave * 16u;
    const uint32_t nt_k   = K >> 4;
    const int8_t*  a_m0   = a_i8 + static_cast<uint64_t>(m0) * K;

    [[maybe_unused]] const uint32_t  nt_n        = N >> 4;
    [[maybe_unused]] const uint32_t  ti          = row_w >> 4;
    [[maybe_unused]] const uint32_t* streams     = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint32_t  tile_stride = nt_n * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const uint32_t* w_base      = streams + static_cast<uint64_t>(ti) * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const uint8_t*  p8_u8       = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto      lmap        = make_fitq2_tile_lane_map<CT>(lane);

    constexpr uint32_t kTotalVecs     = (BM * BK) / 16u;              // 64 (BM=16), 256 (BM=64), 512 (BM=128)
    constexpr uint32_t kVecsPerThread = (kTotalVecs + 255u) / 256u;   // 1 (BM=16/64), 2 (BM=128)

    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v   = tid + i * 256u;
            uint4          val = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (kTotalVecs < 256u) {
                if (v < kTotalVecs) {
                    const uint32_t r_loc = v >> 2;
                    const uint32_t c_loc = (v & 3u) << 4;
                    if (r_loc < rows && (k_off + c_loc) < K) {
                        val = *reinterpret_cast<const uint4*>(
                            a_m0 + static_cast<uint64_t>(r_loc) * K + k_off + c_loc);
                    }
                }
            } else {
                const uint32_t r_loc = v >> 2;
                const uint32_t c_loc = (v & 3u) << 4;
                if (r_loc < rows) {
                    val = *reinterpret_cast<const uint4*>(
                        a_m0 + static_cast<uint64_t>(r_loc) * K + k_off + c_loc);
                }
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v = tid + i * 256u;
            if constexpr (kTotalVecs < 256u) {
                if (v < kTotalVecs) {
                    const uint32_t r_loc = v >> 2;
                    const uint32_t c_loc = (v & 3u) << 4;
                    *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
                }
            } else {
                const uint32_t r_loc = v >> 2;
                const uint32_t c_loc = (v & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
            }
        }
    };
    [[maybe_unused]] auto load_b_p8_half = [&](uint32_t k_off, uint32_t q) -> uint4 {
        const uint32_t col_k = k_off + (k_half << 5) + q * 16u;
        const uint32_t row_g = row_w + l_idx;
        uint4          val   = make_uint4(0u, 0u, 0u, 0u);
        if (row_g < N && col_k < K) {
            val = *reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(row_g) * K + col_k);
        }
        return val;
    };

    // Prime buffer 0 + first weight tile (Packed `w_carry` or Plain8 half-chunk `(0, 0)`)
    uint32_t buf = 0u;
    uint4    x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);

    [[maybe_unused]] uint2 w_carry  = make_uint2(0u, 0u);
    [[maybe_unused]] uint4 b_p8_cur = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (IS_PLAIN8) {
        if constexpr (kFastPath) {
            b_p8_cur = load_b_p8_half(0u, 0u);
        }
    } else {
        if (row_w < N && nt_k > 0u) {
            w_carry = fetch_tile2_16x16_regs<CT>(w_base, lane);
        }
    }
    store_x_regs(0u, x_regs);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) {
            prefetch_x_regs((kc + 1u) * BK, x_next);
        }

        const uint32_t tj0 = k_base >> 4;

        if constexpr (kFastPath) {
            if constexpr (IS_PLAIN8) {
                // Pipelined half-chunk uint4 streaming (bit-exact for b_a8 >= 64, b_a8 % 64 == 0, K % 64 == 0).
                // Use unroll 1 for BM=128 to keep peak VGPRs well below 256 (`PRIV=0`).
                #pragma unroll 1
                for (uint32_t q = 0u; q < 2u; ++q) {
                    uint4 b_p8_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (q == 0u) {
                        b_p8_nxt = load_b_p8_half(k_base, 1u);
                    } else if (has_next) {
                        b_p8_nxt = load_b_p8_half(k_base + BK, 0u);
                    }

                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t ks      = q * 2u + sub;
                        const uint32_t k_a_off = (k_half << 5) + ks * 8u;
                        const uint2    b_frag  = (sub == 0u) ? make_uint2(b_p8_cur.x, b_p8_cur.y)
                                                             : make_uint2(b_p8_cur.z, b_p8_cur.w);
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            const uint2 a_frag = *reinterpret_cast<const uint2*>(
                                &sh.x[buf][ms * 16u + l_idx][k_a_off]);
                            acc_blk[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                        }
                    }
                    b_p8_cur = b_p8_nxt;
                }
            } else {
                // Cross-chunk rolling weight prefetch with `#pragma unroll 1` to keep VGPRs strictly spill-free!
                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const uint32_t tj        = tj0 + ks;
                    const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                    uint2 w_nxt = make_uint2(0u, 0u);
                    if (row_w < N && (tj + 1u) < nt_k) {
                        w_nxt = fetch_tile2_16x16_regs<CT>(
                            w_base + static_cast<uint64_t>(tj + 1u) * tile_stride, lane);
                    }

                    uint2 b_frag = make_uint2(0u, 0u);
                    if (row_w < N) {
                        b_frag  = unpack_tile2_16x16_regs<CT>(w_carry, lmap);
                        w_carry = w_nxt;
                    }

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint2 a_frag = *reinterpret_cast<const uint2*>(
                            &sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                        acc_blk[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                    }
                }
            }

            if (has_next) {
                store_x_regs(next_buf, x_next);
            }
            blk_rem -= 4u;
            if (blk_rem == 0u) {
                const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc_f32[ms][j] += sc_base[(ms * 16u + j) * kScStride] * static_cast<float>(acc_blk[ms][j]);
                    }
                    acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
            if (has_next) {
                lds_barrier();
                buf = next_buf;
            }
        } else {
            // General BM=16 path: supports arbitrary `K % 16 == 0`, `b_a8 < 64`, and `K > 4096`.
            const uint32_t sub_lim = min(4u, (K - k_base) >> 4);
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < sub_lim; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                [[maybe_unused]] uint2 w_nxt = make_uint2(0u, 0u);
                if constexpr (!IS_PLAIN8) {
                    if (row_w < N && (tj + 1u) < nt_k) {
                        w_nxt = fetch_tile2_16x16_regs<CT>(
                            w_base + static_cast<uint64_t>(tj + 1u) * tile_stride, lane);
                    }
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if constexpr (IS_PLAIN8) {
                    b_frag = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                } else if (row_w < N) {
                    b_frag  = unpack_tile2_16x16_regs<CT>(w_carry, lmap);
                    w_carry = w_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(
                        &sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                }

                --blk_rem;
                if (blk_rem == 0u) {
                    if (use_s_sc) {
                        const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                acc_f32[ms][j] += sc_base[(ms * 16u + j) * kScStride] *
                                                  static_cast<float>(acc_blk[ms][j]);
                            }
                            acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t r_loc = ms * 16u + k_half * 8u + j;
                                const float    sc    = (r_loc < rows)
                                    ? scale_blk_f32[static_cast<uint64_t>(m0 + r_loc) * num_blks + blk_idx]
                                    : 0.0f;
                                acc_f32[ms][j] += sc * static_cast<float>(acc_blk[ms][j]);
                            }
                            acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                    ++blk_idx;
                    blk_rem = tiles_per_blk;
                }
            }

            if (has_next) {
                store_x_regs(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    }

    const uint32_t col_g    = row_w + l_idx;
    const float    eff_unit = IS_PLAIN8 ? 1.0f : unit;
    const float    sr_u     = (col_g < N) ? (s_row_f32[col_g] * eff_unit) : 0.0f;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&acc_row)[8]) {
        if (strip * 16u >= rows) return;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            sh.epi[r_sub][c_loc] = sr_u * (acc_row[j] - kCentre * s_wsuma[r_loc]);
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                wmma_store_dense_row(sh.epi[r_sub], out_signs_u32, y_out, y_out2,
                                     m0 + r_loc, n0, N, rot_out, out_is_f32, out_stride, split_n, lane);
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        emit_strip(strip, acc_f32[strip]);
    }
}

template <int CT, bool IS_PLAIN8>
void launch_dense_wmma_impl(hipStream_t s,
                            const int8_t* a_i8,
                            const float* scale_blk_f32,
                            const float* wsuma_f32,
                            const void* w_payload,
                            const float* s_row_f32,
                            const uint32_t* out_signs_u32,
                            void* y_out,
                            const Fitq2DenseParams& p,
                            uint32_t b_a8) {
    const uint32_t nbk     = (p.N + 127u) / 128u;
    const bool     fast_ok = ((p.K / b_a8) <= 32u) && (b_a8 >= 64u) &&
                             ((b_a8 & 63u) == 0u) && ((p.K & 63u) == 0u);
    auto launch_bm = [&](auto bm_tag) {
        constexpr uint32_t kBM = decltype(bm_tag)::value;
        const uint32_t mbk     = (p.M + kBM - 1u) / kBM;
        const uint32_t gx      = avoid_2048_wave_stall(nbk * mbk, 1u, 256u);
        const uint32_t swz_gm  = fitq2_dense_swizzle_gm(mbk, nbk);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_a8_wmma<CT, IS_PLAIN8, kBM>),
                           dim3(gx), dim3(256), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32, y_out,
                           p.M, p.N, p.K, p.rot_out, b_a8, p.unit,
                           p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n, swz_gm);
    };
    if (p.M <= 16u || !fast_ok) {
        launch_bm(std::integral_constant<uint32_t, 16u>{});
    } else if (p.M <= 64u) {
        launch_bm(std::integral_constant<uint32_t, 64u>{});
    } else {
        launch_bm(std::integral_constant<uint32_t, 128u>{});
    }
}

// ============================================================================
// 3. Tile-Indexed Grouped MoE Tile Builder (HipGraph Capture Safe, Zero D2H)
// ============================================================================

__global__ __launch_bounds__(256, 1)
void k_fitq2_moe_build_tiles(const int32_t* __restrict__ off_i32,
                             uint32_t* __restrict__ tile_desc_u32,
                             uint32_t* __restrict__ num_tiles_u32,
                             uint32_t num_experts,
                             uint32_t BM) {
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_chunk_total;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    uint32_t running_total = 0u;
    for (uint32_t e_base = 0u; e_base < num_experts; e_base += 256u) {
        const uint32_t e = e_base + tid;
        uint32_t nt = 0u;
        if (e < num_experts) {
            const uint32_t s0  = static_cast<uint32_t>(off_i32[e]);
            const uint32_t s1  = static_cast<uint32_t>(off_i32[e + 1u]);
            const uint32_t cnt = (s1 > s0) ? (s1 - s0) : 0u;
            nt                 = (cnt + BM - 1u) / BM;
        }

        uint32_t incl = nt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t t = __shfl_up(incl, d, 32);
            if (lane >= d) incl += t;
        }
        if (lane == 31u) s_wave_sum[wave] = incl;
        lds_barrier();

        if (wave == 0u) {
            const uint32_t ws = (lane < 8u) ? s_wave_sum[lane] : 0u;
            uint32_t wincl    = ws;
            #pragma unroll
            for (uint32_t d = 1u; d < 8u; d <<= 1) {
                const uint32_t t = __shfl_up(wincl, d, 32);
                if (lane >= d) wincl += t;
            }
            if (lane < 8u) s_wave_sum[lane] = wincl - ws;
            if (lane == 7u) s_chunk_total = wincl;
        }
        lds_barrier();

        const uint32_t base = running_total + s_wave_sum[wave] + (incl - nt);
        for (uint32_t j = 0u; j < nt; ++j) {
            tile_desc_u32[base + j] = (e << 16) | (j * BM);
        }
        running_total += s_chunk_total;
        lds_barrier();
    }
    if (tid == 0u) *num_tiles_u32 = running_total;
}

// ============================================================================
// 4. Heterogeneous Grouped MoE WMMA `w13` (`BM = 16`, `32`, or `64`, 1x8 Waves, PRIV=0)
// ============================================================================
// - `_tiled` (single-code): `BM = 16` (32 acc VGPRs) or `BM = 32` (64 acc VGPRs), `__launch_bounds__(256, 2)`.
// - `_any` (mixed-code): `BM = 16` or `32` (`(256, 2)`), plus `BM = 64` (`FUSED_GATHER=true`, 128 acc VGPRs,
//   `(256, 1)`, ~25.0 KiB LDS, host-gated on `num_blks <= 32, b_a8 >= 64, b_a8 % 64 == 0, H % 64 == 0`).

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_het_a8_wmma_tiled(const int8_t* __restrict__ a_i8,
                                       const float* __restrict__ scale_blk_f32,
                                       const float* __restrict__ wsuma_f32,
                                       const float* __restrict__ wts_f32,
                                       const int32_t* __restrict__ src_pair_i32,
                                       const int32_t* __restrict__ off_i32,
                                       const uint32_t* __restrict__ w13_slab,
                                       const Fitq2ExpertDesc* __restrict__ descs,
                                       const float* __restrict__ w13_srow_f32,
                                       const uint32_t* __restrict__ w13_osigns_u32,
                                       uint16_t* __restrict__ mid_bf16_out,
                                       const uint32_t* __restrict__ num_tiles_u32,
                                       const uint32_t* __restrict__ tile_desc_u32,
                                       uint32_t topk,
                                       uint32_t H,
                                       uint32_t I,
                                       uint32_t rot_out,
                                       uint32_t b_a8,
                                       float gate_cap,
                                       float up_cap,
                                       uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u;
    constexpr uint32_t M_TILES    = BM / 16u;
    constexpr uint32_t kMaxScBlks = 32u;
    constexpr uint32_t kScStride  = kMaxScBlks + 1u;
    constexpr bool     kFastPath  = (BM >= 32u);

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const Fitq2ExpertDesc desc = descs[e];
    if (desc.code_type != static_cast<uint32_t>(CT)) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
        struct {
            float g[16][BN];
            float u[16][BN];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ int32_t   s_tok[BM];
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_wt[BM];
    __shared__ float     s_sc[BM][kScStride];
    __shared__ uint32_t  s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }
    if (tid < BM) {
        if (tid < rows) {
            if (src_pair_i32 != nullptr) {
                const int32_t sp_raw = src_pair_i32[p0 + tid];
                if (sp_raw >= 0) {
                    const uint32_t src_p = static_cast<uint32_t>(sp_raw);
                    const uint32_t tok   = src_p / topk;
                    s_tok[tid]           = static_cast<int32_t>(tok);
                    s_wsuma[tid]         = wsuma_f32[tok];
                    s_wt[tid]            = wts_f32[src_p];
                } else {
                    s_tok[tid]   = -1;
                    s_wsuma[tid] = 0.0f;
                    s_wt[tid]    = 0.0f;
                }
            } else {
                s_tok[tid]   = static_cast<int32_t>(p0 + tid);
                s_wsuma[tid] = wsuma_f32[p0 + tid];
                s_wt[tid]    = wts_f32[p0 + tid];
            }
        } else {
            s_tok[tid]   = -1;
            s_wsuma[tid] = 0.0f;
            s_wt[tid]    = 0.0f;
        }
    }
    lds_barrier();

    const uint32_t num_blks      = H / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const bool     use_s_sc      = kFastPath || (num_blks <= kMaxScBlks);
    if (use_s_sc) {
        for (uint32_t r_loc = wave; r_loc < BM; r_loc += 8u) {
            if (lane < num_blks) {
                float val = 0.0f;
                if (r_loc < rows) {
                    const int32_t tk = s_tok[r_loc];
                    if (tk >= 0) {
                        val = scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) * num_blks + lane];
                    }
                }
                s_sc[r_loc][lane] = val;
            }
        }
    }

    v8i32 acc_blk_g[M_TILES];
    v8i32 acc_blk_u[M_TILES];
    float acc_f32_g[M_TILES][8];
    float acc_f32_u[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_f32_g[ms][j] = 0.0f;
            acc_f32_u[ms][j] = 0.0f;
        }
    }

    const uint32_t  nt_n        = N2 >> 4;
    const uint32_t  nt_k        = H >> 4;
    const uint32_t* exp_st      = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w       = n0 + wave * 16u;
    const bool      col_ok      = (row_w < I);
    const uint32_t  ti_g        = row_w >> 4;
    const uint32_t  tile_stride = nt_n * Fitq2Traits<CT>::kW;
    const uint32_t  delta_u     = (I >> 4) * Fitq2Traits<CT>::kW;
    const uint32_t* base_g      = exp_st + static_cast<uint64_t>(ti_g) * Fitq2Traits<CT>::kW;
    const auto      lmap        = make_fitq2_tile_lane_map<CT>(lane);

    constexpr uint32_t kTotalVecs = (BM * BK) / 16u; // 64 (BM=16), 128 (BM=32)
    auto prefetch_x_val = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (k_off + c_loc) < H) {
                const int32_t tk = s_tok[r_loc];
                if (tk >= 0) {
                    val = *reinterpret_cast<const uint4*>(
                        a_i8 + static_cast<uint64_t>(static_cast<uint32_t>(tk)) * H + k_off + c_loc);
                }
            }
        }
        return val;
    };
    auto store_x_val = [&](uint32_t buf_idx, uint4 val) {
        if (tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
        }
    };

    uint32_t    buf      = 0u;
    const uint4 x0_val   = prefetch_x_val(0u);
    uint2       wg_carry = make_uint2(0u, 0u);
    uint2       wu_carry = make_uint2(0u, 0u);
    if (col_ok && nt_k > 0u) {
        wg_carry = fetch_tile2_16x16_regs<CT>(base_g, lane);
        wu_carry = fetch_tile2_16x16_regs<CT>(base_g + delta_u, lane);
    }
    store_x_val(0u, x0_val);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next_val = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next_val = prefetch_x_val((kc + 1u) * BK);
        }

        const uint32_t tj0 = k_base >> 4;
        if constexpr (kFastPath) {
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    const uint32_t* pg_nxt = base_g + static_cast<uint64_t>(tj + 1u) * tile_stride;
                    wg_nxt = fetch_tile2_16x16_regs<CT>(pg_nxt, lane);
                    wu_nxt = fetch_tile2_16x16_regs<CT>(pg_nxt + delta_u, lane);
                }

                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (col_ok) {
                    bg       = unpack_tile2_16x16_regs<CT>(wg_carry, lmap);
                    bu       = unpack_tile2_16x16_regs<CT>(wu_carry, lmap);
                    wg_carry = wg_nxt;
                    wu_carry = wu_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk_g[ms]      = fitq_wmma_i32_iu8(a_frag, bg, acc_blk_g[ms]);
                    acc_blk_u[ms]      = fitq_wmma_i32_iu8(a_frag, bu, acc_blk_u[ms]);
                }
            }

            if (has_next) {
                store_x_val(next_buf, x_next_val);
            }
            blk_rem -= 4u;
            if (blk_rem == 0u) {
                const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float sc = sc_base[(ms * 16u + j) * kScStride];
                        acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                        acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                    }
                    acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                    acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
            if (has_next) {
                lds_barrier();
                buf = next_buf;
            }
        } else {
            const uint32_t sub_lim = min(4u, (H - k_base) >> 4);
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < sub_lim; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    const uint32_t* pg_nxt = base_g + static_cast<uint64_t>(tj + 1u) * tile_stride;
                    wg_nxt = fetch_tile2_16x16_regs<CT>(pg_nxt, lane);
                    wu_nxt = fetch_tile2_16x16_regs<CT>(pg_nxt + delta_u, lane);
                }

                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (col_ok) {
                    bg       = unpack_tile2_16x16_regs<CT>(wg_carry, lmap);
                    bu       = unpack_tile2_16x16_regs<CT>(wu_carry, lmap);
                    wg_carry = wg_nxt;
                    wu_carry = wu_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk_g[ms]      = fitq_wmma_i32_iu8(a_frag, bg, acc_blk_g[ms]);
                    acc_blk_u[ms]      = fitq_wmma_i32_iu8(a_frag, bu, acc_blk_u[ms]);
                }

                --blk_rem;
                if (blk_rem == 0u) {
                    if (use_s_sc) {
                        const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const float sc = sc_base[(ms * 16u + j) * kScStride];
                                acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                                acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                            }
                            acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                            acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t r_loc = ms * 16u + k_half * 8u + j;
                                float          sc    = 0.0f;
                                if (r_loc < rows) {
                                    const int32_t tk = s_tok[r_loc];
                                    if (tk >= 0) {
                                        sc = scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) * num_blks +
                                                           blk_idx];
                                    }
                                }
                                acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                                acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                            }
                            acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                            acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                    ++blk_idx;
                    blk_rem = tiles_per_blk;
                }
            }

            if (has_next) {
                store_x_val(next_buf, x_next_val);
                lds_barrier();
                buf = next_buf;
            }
        }
    }

    const uint32_t  e_ep      = s_ep[0];
    const uint32_t  p0_ep     = s_ep[1];
    const uint32_t  n0_ep     = s_ep[2];
    const float     unit_ep   = __uint_as_float(s_ep[3]);
    const uint32_t  rows_ep   = s_ep[4];
    const uint32_t  N2_ep     = I * 2u;
    const float*    sr_e      = w13_srow_f32 + static_cast<uint64_t>(e_ep) * N2_ep;
    const uint32_t  col_g     = n0_ep + wave * 16u + l_idx;
    const float     sg_u      = (col_g < I) ? (sr_e[col_g] * unit_ep) : 0.0f;
    const float     su_u      = (col_g < I) ? (sr_e[I + col_g] * unit_ep) : 0.0f;
    const uint32_t  os_stride = (N2_ep + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u && w13_osigns_u32 != nullptr)
                              ? (w13_osigns_u32 + static_cast<uint64_t>(e_ep) * os_stride)
                              : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&ag)[8], const float (&au)[8]) {
        if (strip * 16u >= rows_ep) return;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            const float    ws    = s_wsuma[r_loc];
            sh.epi.g[r_sub][c_loc] = sg_u * (ag[j] - Fitq2Traits<CT>::kCentre * ws);
            sh.epi.u[r_sub][c_loc] = su_u * (au[j] - Fitq2Traits<CT>::kCentre * ws);
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows_ep) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float    wt   = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t*      dst  = mid_bf16_out + static_cast<uint64_t>(p0_ep + r_loc) * I + n0_ep + col4;
                if ((n0_ep + col4 + 4u <= I) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (os_e != nullptr) {
                            vg *= fitq_sign_at(os_e, gc);
                            vu *= fitq_sign_at(os_e, I + gc);
                        }
                        o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        if (gc < I) {
                            float vg = sh.epi.g[r_sub][col4 + i];
                            float vu = sh.epi.u[r_sub][col4 + i];
                            if (os_e != nullptr) {
                                vg *= fitq_sign_at(os_e, gc);
                                vu *= fitq_sign_at(os_e, I + gc);
                            }
                            dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        emit_strip(strip, acc_f32_g[strip], acc_f32_u[strip]);
    }
}

// Single-launch mixed-code `w13` WMMA (`BM = 16`, `32`, or `64` for `FUSED_GATHER=true`, `PRIV=0, VSP=0, SSP=0`):
// handles all 15 FITQ 2.0 codes in one dispatch; `ct = desc.code_type` is 100% SGPR-uniform.
// Cross-chunk rolling weight prefetch (`wg_carry`, `wu_carry`), LDS-preloaded `s_sc[BM][33]`, and
// `s_ep[5]` epilogue metadata stash so epilogue scalars never eat SGPRs across the K-loop.
template <uint32_t BM, bool FUSED_GATHER>
__global__ __launch_bounds__(256, (BM >= 64u) ? 1 : 2)
void k_fitq2_moe_w13_het_a8_wmma_any(const int8_t* __restrict__ a_i8,
                                     const float* __restrict__ scale_blk_f32,
                                     const float* __restrict__ wsuma_f32,
                                     const float* __restrict__ wts_f32,
                                     const int32_t* __restrict__ src_pair_i32,
                                     const int32_t* __restrict__ off_i32,
                                     const uint32_t* __restrict__ w13_slab,
                                     const Fitq2ExpertDesc* __restrict__ descs,
                                     const float* __restrict__ w13_srow_f32,
                                     const uint32_t* __restrict__ w13_osigns_u32,
                                     uint16_t* __restrict__ mid_bf16_out,
                                     const uint32_t* __restrict__ num_tiles_u32,
                                     const uint32_t* __restrict__ tile_desc_u32,
                                     uint32_t topk,
                                     uint32_t H,
                                     uint32_t I,
                                     uint32_t rot_out,
                                     uint32_t b_a8,
                                     float gate_cap,
                                     float up_cap,
                                     uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u;
    constexpr uint32_t M_TILES    = BM / 16u;
    constexpr uint32_t kMaxScBlks = 32u;
    constexpr uint32_t kScStride  = kMaxScBlks + 1u;
    // Host-gated fast path for BM == 64 (FUSED_GATHER=true): `num_blks <= 32, b_a8 >= 64, b_a8 % 64 == 0, H % 64 == 0`.
    constexpr bool     kFastPath  = (BM >= 64u);

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
        struct {
            float g[16][BN];
            float u[16][BN];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ int32_t   s_tok[FUSED_GATHER ? BM : 1u];
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_wt[BM];
    __shared__ float     s_sc[BM][kScStride];
    __shared__ uint32_t  s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }

    if constexpr (FUSED_GATHER) {
        if (tid < BM) {
            if (tid < rows) {
                const int32_t sp_raw = src_pair_i32[p0 + tid];
                if (sp_raw >= 0) {
                    const uint32_t src_p = static_cast<uint32_t>(sp_raw);
                    const uint32_t tok   = src_p / topk;
                    s_tok[tid]           = static_cast<int32_t>(tok);
                    s_wsuma[tid]         = wsuma_f32[tok];
                    s_wt[tid]            = wts_f32[src_p];
                } else {
                    s_tok[tid]   = -1;
                    s_wsuma[tid] = 0.0f;
                    s_wt[tid]    = 0.0f;
                }
            } else {
                s_tok[tid]   = -1;
                s_wsuma[tid] = 0.0f;
                s_wt[tid]    = 0.0f;
            }
        }
        lds_barrier();
    } else {
        (void)src_pair_i32;
        (void)topk;
        (void)s_tok;
        if (tid < BM) {
            if (tid < rows) {
                s_wsuma[tid] = wsuma_f32[p0 + tid];
                s_wt[tid]    = wts_f32[p0 + tid];
            } else {
                s_wsuma[tid] = 0.0f;
                s_wt[tid]    = 0.0f;
            }
        }
    }

    const uint32_t num_blks      = H / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const bool     use_s_sc      = kFastPath || (num_blks <= kMaxScBlks);
    if (use_s_sc) {
        for (uint32_t r_loc = wave; r_loc < BM; r_loc += 8u) {
            if (lane < num_blks) {
                float val = 0.0f;
                if (r_loc < rows) {
                    if constexpr (FUSED_GATHER) {
                        const int32_t tk = s_tok[r_loc];
                        if (tk >= 0) {
                            val = scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) * num_blks + lane];
                        }
                    } else {
                        val = scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + lane];
                    }
                }
                s_sc[r_loc][lane] = val;
            }
        }
    }

    const Fitq2RuntimeMeta meta    = fitq2_runtime_meta(ct);
    const uint32_t         meta_W  = meta.W;
    const uint32_t         meta_Wc = meta.Wc;
    const uint32_t         meta_Wf = meta.Wf;
    const uint2            lmap    = fitq2_make_lane_map_any(ct, meta, lane);

    v8i32 acc_blk_g[M_TILES];
    v8i32 acc_blk_u[M_TILES];
    float acc_f32_g[M_TILES][8];
    float acc_f32_u[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_f32_g[ms][j] = 0.0f;
            acc_f32_u[ms][j] = 0.0f;
        }
    }

    const uint32_t  nt_n        = N2 >> 4;
    const uint32_t  nt_k        = H >> 4;
    const uint32_t* exp_st      = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w       = n0 + wave * 16u;
    const bool      col_ok      = (row_w < I);
    const uint32_t  ti_g        = row_w >> 4;
    const uint32_t  tile_stride = nt_n * meta_W;
    const uint32_t  delta_u     = (I >> 4) * meta_W;
    const uint32_t* base_g      = exp_st + static_cast<uint64_t>(ti_g) * meta_W;

    constexpr uint32_t kTotalVecs = (BM * BK) / 16u; // 64 (BM=16), 128 (BM=32), 256 (BM=64)

    // For BM=64 (`kFastPath`), precompute each thread's fixed activation row pointer so `a_i8`, `H`, `rows`,
    // and `s_tok` are 100% dead across the K-loop (frees SGPRs to hit `SSP=0`)!
    [[maybe_unused]] const int8_t* x_row_ptr = nullptr;
    if constexpr (kFastPath) {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        if (r_loc < rows) {
            if constexpr (FUSED_GATHER) {
                const int32_t tk = s_tok[r_loc];
                if (tk >= 0) {
                    x_row_ptr = a_i8 + static_cast<uint64_t>(static_cast<uint32_t>(tk)) * H + c_loc;
                }
            } else {
                x_row_ptr = a_i8 + static_cast<uint64_t>(p0 + r_loc) * H + c_loc;
            }
        }
    }

    auto prefetch_x_val = [&](uint32_t k_off) -> uint4 {
        if constexpr (kFastPath) {
            return (x_row_ptr != nullptr)
                ? *reinterpret_cast<const uint4*>(x_row_ptr + k_off)
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                if (r_loc < rows && (k_off + c_loc) < H) {
                    if constexpr (FUSED_GATHER) {
                        const int32_t tk = s_tok[r_loc];
                        if (tk >= 0) {
                            val = *reinterpret_cast<const uint4*>(
                                a_i8 + static_cast<uint64_t>(static_cast<uint32_t>(tk)) * H + k_off + c_loc);
                        }
                    } else {
                        val = *reinterpret_cast<const uint4*>(
                            a_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
                    }
                }
            }
            return val;
        }
    };
    auto store_x_val = [&](uint32_t buf_idx, uint4 val) {
        if constexpr (kTotalVecs < 256u) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
            }
        } else {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
        }
    };

    // Prime buffer 0 + first gate/up weight tiles (`tj = 0`)
    uint32_t    buf      = 0u;
    const uint4 x0_val   = prefetch_x_val(0u);
    uint2       wg_carry = make_uint2(0u, 0u);
    uint2       wu_carry = make_uint2(0u, 0u);
    if (col_ok && nt_k > 0u) {
        wg_carry = fitq2_wmma_fetch_tile_any(base_g, meta_Wc, meta_Wf, lane);
        wu_carry = fitq2_wmma_fetch_tile_any(base_g + delta_u, meta_Wc, meta_Wf, lane);
    }
    store_x_val(0u, x0_val);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next_val = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next_val = prefetch_x_val((kc + 1u) * BK);
        }

        const uint32_t tj0 = k_base >> 4;
        if constexpr (kFastPath) {
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    const uint32_t* pg_nxt = base_g + static_cast<uint64_t>(tj + 1u) * tile_stride;
                    wg_nxt = fitq2_wmma_fetch_tile_any(pg_nxt, meta_Wc, meta_Wf, lane);
                    wu_nxt = fitq2_wmma_fetch_tile_any(pg_nxt + delta_u, meta_Wc, meta_Wf, lane);
                }

                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (col_ok) {
                    bg       = fitq2_wmma_unpack_any(wg_carry, ct, lmap, lane);
                    bu       = fitq2_wmma_unpack_any(wu_carry, ct, lmap, lane);
                    wg_carry = wg_nxt;
                    wu_carry = wu_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk_g[ms]      = fitq_wmma_i32_iu8(a_frag, bg, acc_blk_g[ms]);
                    acc_blk_u[ms]      = fitq_wmma_i32_iu8(a_frag, bu, acc_blk_u[ms]);
                }
            }

            if (has_next) {
                store_x_val(next_buf, x_next_val);
            }
            blk_rem -= 4u;
            if (blk_rem == 0u) {
                const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float sc = sc_base[(ms * 16u + j) * kScStride];
                        acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                        acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                    }
                    acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                    acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
            if (has_next) {
                lds_barrier();
                buf = next_buf;
            }
        } else {
            const uint32_t sub_lim = min(4u, (H - k_base) >> 4);
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < sub_lim; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    const uint32_t* pg_nxt = base_g + static_cast<uint64_t>(tj + 1u) * tile_stride;
                    wg_nxt = fitq2_wmma_fetch_tile_any(pg_nxt, meta_Wc, meta_Wf, lane);
                    wu_nxt = fitq2_wmma_fetch_tile_any(pg_nxt + delta_u, meta_Wc, meta_Wf, lane);
                }

                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (col_ok) {
                    bg       = fitq2_wmma_unpack_any(wg_carry, ct, lmap, lane);
                    bu       = fitq2_wmma_unpack_any(wu_carry, ct, lmap, lane);
                    wg_carry = wg_nxt;
                    wu_carry = wu_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk_g[ms]      = fitq_wmma_i32_iu8(a_frag, bg, acc_blk_g[ms]);
                    acc_blk_u[ms]      = fitq_wmma_i32_iu8(a_frag, bu, acc_blk_u[ms]);
                }

                --blk_rem;
                if (blk_rem == 0u) {
                    if (use_s_sc) {
                        const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const float sc = sc_base[(ms * 16u + j) * kScStride];
                                acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                                acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                            }
                            acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                            acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t r_loc = ms * 16u + k_half * 8u + j;
                                float          sc    = 0.0f;
                                if (r_loc < rows) {
                                    if constexpr (FUSED_GATHER) {
                                        const int32_t tk = s_tok[r_loc];
                                        if (tk >= 0) {
                                            sc = scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) *
                                                                   num_blks +
                                                               blk_idx];
                                        }
                                    } else {
                                        sc = scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + blk_idx];
                                    }
                                }
                                acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                                acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                            }
                            acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                            acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                    ++blk_idx;
                    blk_rem = tiles_per_blk;
                }
            }

            if (has_next) {
                store_x_val(next_buf, x_next_val);
                lds_barrier();
                buf = next_buf;
            }
        }
    }

    const uint32_t  e_ep      = s_ep[0];
    const uint32_t  p0_ep     = s_ep[1];
    const uint32_t  n0_ep     = s_ep[2];
    const float     unit_ep   = __uint_as_float(s_ep[3]);
    const uint32_t  rows_ep   = s_ep[4];
    const uint32_t  N2_ep     = I * 2u;
    const float*    sr_e      = w13_srow_f32 + static_cast<uint64_t>(e_ep) * N2_ep;
    const uint32_t  col_g     = n0_ep + wave * 16u + l_idx;
    const float     sg_u      = (col_g < I) ? (sr_e[col_g] * unit_ep) : 0.0f;
    const float     su_u      = (col_g < I) ? (sr_e[I + col_g] * unit_ep) : 0.0f;
    const float     centre    = fq2_centre_for_ct(ct);
    const uint32_t  os_stride = (N2_ep + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u && w13_osigns_u32 != nullptr)
                              ? (w13_osigns_u32 + static_cast<uint64_t>(e_ep) * os_stride)
                              : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&ag)[8], const float (&au)[8]) {
        if (strip * 16u >= rows_ep) return;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub   = k_half * 8u + j;
            const uint32_t r_loc   = strip * 16u + r_sub;
            const float    ws      = s_wsuma[r_loc];
            sh.epi.g[r_sub][c_loc] = sg_u * (ag[j] - centre * ws);
            sh.epi.u[r_sub][c_loc] = su_u * (au[j] - centre * ws);
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows_ep) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float    wt   = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t*      dst  = mid_bf16_out + static_cast<uint64_t>(p0_ep + r_loc) * I + n0_ep + col4;
                if ((n0_ep + col4 + 4u <= I) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        float          vg = sh.epi.g[r_sub][col4 + i];
                        float          vu = sh.epi.u[r_sub][col4 + i];
                        if (os_e != nullptr) {
                            vg *= fitq_sign_at(os_e, gc);
                            vu *= fitq_sign_at(os_e, I + gc);
                        }
                        o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        if (gc < I) {
                            float vg = sh.epi.g[r_sub][col4 + i];
                            float vu = sh.epi.u[r_sub][col4 + i];
                            if (os_e != nullptr) {
                                vg *= fitq_sign_at(os_e, gc);
                                vu *= fitq_sign_at(os_e, I + gc);
                            }
                            dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        emit_strip(strip, acc_f32_g[strip], acc_f32_u[strip]);
    }
}

// ============================================================================
// 5. Heterogeneous Grouped MoE WMMA `w2` (`BM = 16`, `64`, or `128`, 1x8 Waves, PRIV=0)
// ============================================================================
// - `_tiled` (single-code): `BM = 16` (16 acc VGPRs) or `BM = 64` (64 acc VGPRs), `__launch_bounds__(256, 2)`.
// - `_any` (mixed-code): `BM = 16` or `64` (`(256, 2)`), plus `BM = 128` (128 acc VGPRs, `(256, 1)`,
//   ~29.0 KiB LDS, `kMaxScBlks=16`, host-gated on `num_blks <= 16, b_a8 >= 64, b_a8 % 64 == 0, I % 64 == 0`).

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_het_a8_wmma_tiled(const int8_t* __restrict__ mid_a8,
                                      const float* __restrict__ mid_scale_blk_f32,
                                      const float* __restrict__ mid_wsuma_f32,
                                      const int32_t* __restrict__ off_i32,
                                      const uint32_t* __restrict__ w2_slab,
                                      const Fitq2ExpertDesc* __restrict__ descs,
                                      const float* __restrict__ w2_srow_f32,
                                      const uint32_t* __restrict__ w2_osigns_u32,
                                      uint16_t* __restrict__ y_pair_bf16_out,
                                      const uint32_t* __restrict__ num_tiles_u32,
                                      const uint32_t* __restrict__ tile_desc_u32,
                                      uint32_t H,
                                      uint32_t I,
                                      uint32_t rot_out,
                                      uint32_t b_a8) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u;
    constexpr uint32_t M_TILES    = BM / 16u;
    constexpr uint32_t kMaxScBlks = 32u;
    constexpr uint32_t kScStride  = kMaxScBlks + 1u;
    constexpr bool     kFastPath  = (BM >= 64u);

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const Fitq2ExpertDesc desc = descs[e];
    if (desc.code_type != static_cast<uint32_t>(CT)) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
        alignas(16) float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_sc[BM][kScStride];
    __shared__ uint32_t  s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }

    const uint32_t num_blks      = I / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const bool     use_s_sc      = kFastPath || (num_blks <= kMaxScBlks);

    if (tid < BM) {
        s_wsuma[tid] = (tid < rows) ? mid_wsuma_f32[p0 + tid] : 0.0f;
    }
    if (use_s_sc) {
        for (uint32_t r_loc = wave; r_loc < BM; r_loc += 8u) {
            if (lane < num_blks) {
                s_sc[r_loc][lane] = (r_loc < rows)
                    ? mid_scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + lane]
                    : 0.0f;
            }
        }
    }

    v8i32 acc_blk[M_TILES];
    float acc_f32[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc_f32[ms][j] = 0.0f;
    }

    const uint32_t  nt_n        = H >> 4;
    const uint32_t  nt_k        = I >> 4;
    const uint32_t* exp_st      = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w       = n0 + wave * 16u;
    const bool      col_ok      = (row_w < H);
    const uint32_t  ti          = row_w >> 4;
    const uint32_t  tile_stride = nt_n * Fitq2Traits<CT>::kW;
    const uint32_t* base_w      = exp_st + static_cast<uint64_t>(ti) * Fitq2Traits<CT>::kW;
    const auto      lmap        = make_fitq2_tile_lane_map<CT>(lane);
    const int8_t*   mid_a8_p0   = mid_a8 + static_cast<uint64_t>(p0) * I;

    constexpr uint32_t kTotalVecs = (BM * BK) / 16u; // 64 (BM=16), 256 (BM=64)
    auto prefetch_x_val = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kTotalVecs < 256u) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                if (r_loc < rows && (k_off + c_loc) < I) {
                    val = *reinterpret_cast<const uint4*>(
                        mid_a8_p0 + static_cast<uint64_t>(r_loc) * I + k_off + c_loc);
                }
            }
        } else {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8_p0 + static_cast<uint64_t>(r_loc) * I + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x_val = [&](uint32_t buf_idx, uint4 val) {
        if constexpr (kTotalVecs < 256u) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
            }
        } else {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
        }
    };

    uint32_t    buf     = 0u;
    const uint4 x0_val  = prefetch_x_val(0u);
    uint2       w_carry = make_uint2(0u, 0u);
    if (col_ok && nt_k > 0u) {
        w_carry = fetch_tile2_16x16_regs<CT>(base_w, lane);
    }
    store_x_val(0u, x0_val);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next_val = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next_val = prefetch_x_val((kc + 1u) * BK);
        }

        const uint32_t tj0 = k_base >> 4;
        if constexpr (kFastPath) {
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 w_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    w_nxt = fetch_tile2_16x16_regs<CT>(base_w + static_cast<uint64_t>(tj + 1u) * tile_stride, lane);
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if (col_ok) {
                    b_frag  = unpack_tile2_16x16_regs<CT>(w_carry, lmap);
                    w_carry = w_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk[ms]        = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                }
            }

            if (has_next) {
                store_x_val(next_buf, x_next_val);
            }
            blk_rem -= 4u;
            if (blk_rem == 0u) {
                const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc_f32[ms][j] += sc_base[(ms * 16u + j) * kScStride] * static_cast<float>(acc_blk[ms][j]);
                    }
                    acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
            if (has_next) {
                lds_barrier();
                buf = next_buf;
            }
        } else {
            const uint32_t sub_lim = min(4u, (I - k_base) >> 4);
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < sub_lim; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 w_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    w_nxt = fetch_tile2_16x16_regs<CT>(base_w + static_cast<uint64_t>(tj + 1u) * tile_stride, lane);
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if (col_ok) {
                    b_frag  = unpack_tile2_16x16_regs<CT>(w_carry, lmap);
                    w_carry = w_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk[ms]        = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                }

                --blk_rem;
                if (blk_rem == 0u) {
                    if (use_s_sc) {
                        const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                acc_f32[ms][j] += sc_base[(ms * 16u + j) * kScStride] *
                                                  static_cast<float>(acc_blk[ms][j]);
                            }
                            acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t r_loc = ms * 16u + k_half * 8u + j;
                                const float    sc    = (r_loc < rows)
                                    ? mid_scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + blk_idx]
                                    : 0.0f;
                                acc_f32[ms][j] += sc * static_cast<float>(acc_blk[ms][j]);
                            }
                            acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                    ++blk_idx;
                    blk_rem = tiles_per_blk;
                }
            }

            if (has_next) {
                store_x_val(next_buf, x_next_val);
                lds_barrier();
                buf = next_buf;
            }
        }
    }

    const uint32_t  e_ep      = s_ep[0];
    const uint32_t  p0_ep     = s_ep[1];
    const uint32_t  n0_ep     = s_ep[2];
    const float     unit_ep   = __uint_as_float(s_ep[3]);
    const uint32_t  rows_ep   = s_ep[4];
    const float*    sr_e      = w2_srow_f32 + static_cast<uint64_t>(e_ep) * H;
    const uint32_t  col_g     = n0_ep + wave * 16u + l_idx;
    const float     sr_u      = (col_g < H) ? (sr_e[col_g] * unit_ep) : 0.0f;
    const uint32_t  os_stride = (H + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u && w2_osigns_u32 != nullptr)
                              ? (w2_osigns_u32 + static_cast<uint64_t>(e_ep) * os_stride)
                              : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&acc_row)[8]) {
        if (strip * 16u >= rows_ep) return;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            sh.epi[r_sub][c_loc] = sr_u * (acc_row[j] - Fitq2Traits<CT>::kCentre * s_wsuma[r_loc]);
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows_ep) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t*      dst  = y_pair_bf16_out + static_cast<uint64_t>(p0_ep + r_loc) * H + n0_ep + col4;
                if ((n0_ep + col4 + 4u <= H) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        float v = sh.epi[r_sub][col4 + i];
                        if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                        o[i] = static_cast<uint32_t>(f2bf_rne(v));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        if (gc < H) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                            dst[i] = f2bf_rne(v);
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        emit_strip(strip, acc_f32[strip]);
    }
}

// Single-launch mixed-code `w2` WMMA (`BM = 16`, `64`, or `128`, 1x8 Waves, `PRIV=0, VSP=0, SSP=0`):
// handles all 15 FITQ 2.0 codes in one dispatch; `ct = desc.code_type` is 100% SGPR-uniform.
// Cross-chunk rolling weight prefetch (`w_carry`), LDS-preloaded `s_sc[BM][kScStride]`, and
// `s_ep[5]` epilogue metadata stash so epilogue scalars never eat SGPRs across the K-loop.
template <uint32_t BM>
__global__ __launch_bounds__(256, (BM >= 128u) ? 1 : 2)
void k_fitq2_moe_w2_het_a8_wmma_any(const int8_t* __restrict__ mid_a8,
                                    const float* __restrict__ mid_scale_blk_f32,
                                    const float* __restrict__ mid_wsuma_f32,
                                    const int32_t* __restrict__ off_i32,
                                    const uint32_t* __restrict__ w2_slab,
                                    const Fitq2ExpertDesc* __restrict__ descs,
                                    const float* __restrict__ w2_srow_f32,
                                    const uint32_t* __restrict__ w2_osigns_u32,
                                    uint16_t* __restrict__ y_pair_bf16_out,
                                    const uint32_t* __restrict__ num_tiles_u32,
                                    const uint32_t* __restrict__ tile_desc_u32,
                                    uint32_t H,
                                    uint32_t I,
                                    uint32_t rot_out,
                                    uint32_t b_a8) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u;
    constexpr uint32_t M_TILES    = BM / 16u;
    constexpr uint32_t kMaxScBlks = (BM >= 128u) ? 16u : 32u;
    constexpr uint32_t kScStride  = kMaxScBlks + 1u;
    // Host-gated fast path for BM == 128: `num_blks <= 16, b_a8 >= 64, b_a8 % 64 == 0, I % 64 == 0`.
    constexpr bool     kFastPath  = (BM >= 128u);

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
        alignas(16) float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_sc[BM][kScStride];
    __shared__ uint32_t  s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }

    const uint32_t num_blks      = I / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const bool     use_s_sc      = kFastPath || (num_blks <= kMaxScBlks);

    if (tid < BM) {
        s_wsuma[tid] = (tid < rows) ? mid_wsuma_f32[p0 + tid] : 0.0f;
    }
    if (use_s_sc) {
        for (uint32_t r_loc = wave; r_loc < BM; r_loc += 8u) {
            if (lane < num_blks) {
                s_sc[r_loc][lane] = (r_loc < rows)
                    ? mid_scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + lane]
                    : 0.0f;
            }
        }
    }

    const Fitq2RuntimeMeta meta    = fitq2_runtime_meta(ct);
    const uint32_t         meta_W  = meta.W;
    const uint32_t         meta_Wc = meta.Wc;
    const uint32_t         meta_Wf = meta.Wf;
    const uint2            lmap    = fitq2_make_lane_map_any(ct, meta, lane);

    v8i32 acc_blk[M_TILES];
    float acc_f32[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc_f32[ms][j] = 0.0f;
    }

    const uint32_t  nt_n        = H >> 4;
    const uint32_t  nt_k        = I >> 4;
    const uint32_t* exp_st      = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w       = n0 + wave * 16u;
    const bool      col_ok      = (row_w < H);
    const uint32_t  ti          = row_w >> 4;
    const uint32_t  tile_stride = nt_n * meta_W;
    const uint32_t* base_w      = exp_st + static_cast<uint64_t>(ti) * meta_W;

    constexpr uint32_t kTotalVecs     = (BM * BK) / 16u;            // 64 (BM=16), 256 (BM=64), 512 (BM=128)
    constexpr uint32_t kVecsPerThread = (kTotalVecs + 255u) / 256u; // 1 (BM=16/64), 2 (BM=128)

    // For BM=128 (`kFastPath`), precompute each thread's 2 fixed activation row pointers so `mid_a8`, `I`, `rows`,
    // and `p0` are 100% dead across the K-loop (frees SGPRs to hit `SSP=0`)!
    [[maybe_unused]] const int8_t* x_row_ptr[kVecsPerThread];
    if constexpr (kFastPath) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            x_row_ptr[i]         = (r_loc < rows)
                ? (mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + c_loc)
                : nullptr;
        }
    }

    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            if constexpr (kFastPath) {
                out_regs[i] = (x_row_ptr[i] != nullptr)
                    ? *reinterpret_cast<const uint4*>(x_row_ptr[i] + k_off)
                    : make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint32_t v   = tid + i * 256u;
                uint4          val = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kTotalVecs < 256u) {
                    if (v < kTotalVecs) {
                        const uint32_t r_loc = v >> 2;
                        const uint32_t c_loc = (v & 3u) << 4;
                        if (r_loc < rows && (k_off + c_loc) < I) {
                            val = *reinterpret_cast<const uint4*>(
                                mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
                        }
                    }
                } else {
                    const uint32_t r_loc = v >> 2;
                    const uint32_t c_loc = (v & 3u) << 4;
                    if (r_loc < rows && (k_off + c_loc) < I) {
                        val = *reinterpret_cast<const uint4*>(
                            mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
                    }
                }
                out_regs[i] = val;
            }
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v = tid + i * 256u;
            if constexpr (kTotalVecs < 256u) {
                if (v < kTotalVecs) {
                    const uint32_t r_loc = v >> 2;
                    const uint32_t c_loc = (v & 3u) << 4;
                    *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
                }
            } else {
                const uint32_t r_loc = v >> 2;
                const uint32_t c_loc = (v & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
            }
        }
    };

    // Prime buffer 0 + first weight tile (`tj = 0`)
    uint32_t buf = 0u;
    uint4    x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    uint2 w_carry = make_uint2(0u, 0u);
    if (col_ok && nt_k > 0u) {
        w_carry = fitq2_wmma_fetch_tile_any(base_w, meta_Wc, meta_Wf, lane);
    }
    store_x_regs(0u, x_regs);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) {
            prefetch_x_regs((kc + 1u) * BK, x_next);
        }

        const uint32_t tj0 = k_base >> 4;
        if constexpr (kFastPath) {
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 w_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    w_nxt = fitq2_wmma_fetch_tile_any(base_w + static_cast<uint64_t>(tj + 1u) * tile_stride,
                                                      meta_Wc, meta_Wf, lane);
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if (col_ok) {
                    b_frag  = fitq2_wmma_unpack_any(w_carry, ct, lmap, lane);
                    w_carry = w_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk[ms]        = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                }
            }

            if (has_next) {
                store_x_regs(next_buf, x_next);
            }
            blk_rem -= 4u;
            if (blk_rem == 0u) {
                const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc_f32[ms][j] += sc_base[(ms * 16u + j) * kScStride] * static_cast<float>(acc_blk[ms][j]);
                    }
                    acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
            if (has_next) {
                lds_barrier();
                buf = next_buf;
            }
        } else {
            const uint32_t sub_lim = min(4u, (I - k_base) >> 4);
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < sub_lim; ++ks) {
                const uint32_t tj        = tj0 + ks;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 w_nxt = make_uint2(0u, 0u);
                if (col_ok && (tj + 1u) < nt_k) {
                    w_nxt = fitq2_wmma_fetch_tile_any(base_w + static_cast<uint64_t>(tj + 1u) * tile_stride,
                                                      meta_Wc, meta_Wf, lane);
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if (col_ok) {
                    b_frag  = fitq2_wmma_unpack_any(w_carry, ct, lmap, lane);
                    w_carry = w_nxt;
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_blk[ms]        = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
                }

                --blk_rem;
                if (blk_rem == 0u) {
                    if (use_s_sc) {
                        const float* sc_base = &s_sc[k_half * 8u][blk_idx];
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                acc_f32[ms][j] += sc_base[(ms * 16u + j) * kScStride] *
                                                  static_cast<float>(acc_blk[ms][j]);
                            }
                            acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t r_loc = ms * 16u + k_half * 8u + j;
                                const float    sc    = (r_loc < rows)
                                    ? mid_scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + blk_idx]
                                    : 0.0f;
                                acc_f32[ms][j] += sc * static_cast<float>(acc_blk[ms][j]);
                            }
                            acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                    ++blk_idx;
                    blk_rem = tiles_per_blk;
                }
            }

            if (has_next) {
                store_x_regs(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    }

    const uint32_t  e_ep      = s_ep[0];
    const uint32_t  p0_ep     = s_ep[1];
    const uint32_t  n0_ep     = s_ep[2];
    const float     unit_ep   = __uint_as_float(s_ep[3]);
    const uint32_t  rows_ep   = s_ep[4];
    const float*    sr_e      = w2_srow_f32 + static_cast<uint64_t>(e_ep) * H;
    const uint32_t  col_g     = n0_ep + wave * 16u + l_idx;
    const float     sr_u      = (col_g < H) ? (sr_e[col_g] * unit_ep) : 0.0f;
    const float     centre    = fq2_centre_for_ct(ct);
    const uint32_t  os_stride = (H + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u && w2_osigns_u32 != nullptr)
                              ? (w2_osigns_u32 + static_cast<uint64_t>(e_ep) * os_stride)
                              : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&acc_row)[8]) {
        if (strip * 16u >= rows_ep) return;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            sh.epi[r_sub][c_loc] = sr_u * (acc_row[j] - centre * s_wsuma[r_loc]);
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows_ep) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t*      dst  = y_pair_bf16_out + static_cast<uint64_t>(p0_ep + r_loc) * H + n0_ep + col4;
                if ((n0_ep + col4 + 4u <= H) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        float          v  = sh.epi[r_sub][col4 + i];
                        if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                        o[i] = static_cast<uint32_t>(f2bf_rne(v));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0_ep + col4 + i;
                        if (gc < H) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                            dst[i] = f2bf_rne(v);
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        emit_strip(strip, acc_f32[strip]);
    }
}

template <bool FUSED_GATHER>
void launch_fitq2_moe_w13_wmma_impl(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* wsuma_f32,
                                    const void* wts_f32,
                                    const void* src_pair_i32,
                                    const void* exp_off_i32,
                                    const void* w13_streams,
                                    const Fitq2ExpertDesc* w13_desc,
                                    const void* w13_srow_f32,
                                    const void* w13_osigns_u32,
                                    const void* w2_sign_in_u32,
                                    uint32_t w2_rot_in,
                                    void* tile_ws,
                                    void* mid_bf16_tmp,
                                    void* mid_a8_out,
                                    void* mid_scale_blk_out,
                                    void* mid_wsuma_out,
                                    uint32_t P,
                                    uint32_t T,
                                    const Fitq2MoeParams& p) {
    if (P == 0u || p.num_experts == 0u || p.inter_size == 0u || p.hidden_size == 0u || tile_ws == nullptr) return;
    if constexpr (FUSED_GATHER) {
        if (src_pair_i32 == nullptr || p.topk == 0u) return;
    }

    auto s              = static_cast<hipStream_t>(stream);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.hidden_size, p.a8_block_size);
    const uint32_t mask = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const uint32_t gx   = (p.inter_size + 127u) / 128u;
    const bool     is_mixed = ((mask & (mask - 1u)) != 0u);
    const bool     fast_ok  = ((p.hidden_size / b_a8) <= 32u) && (b_a8 >= 64u) &&
                              ((b_a8 & 63u) == 0u) && ((p.hidden_size & 63u) == 0u);

    auto*       num_tiles_u32 = reinterpret_cast<uint32_t*>(tile_ws);
    auto*       tile_desc_u32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off           = static_cast<const int32_t*>(exp_off_i32);

    uint32_t bm = 16u;
    if (is_mixed) {
        if constexpr (FUSED_GATHER) {
            bm = (T <= 64u) ? 16u : ((T > 256u && fast_ok) ? 64u : 32u);
        } else {
            bm = (T <= 64u) ? 16u : 32u;
        }
    } else {
        bm = (T <= 64u || !fast_ok) ? 16u : 32u;
    }
    const uint32_t max_tiles = (P < (P / bm + p.num_experts)) ? P : (P / bm + p.num_experts);
    const uint32_t gy_tiles  = fitq2_avoid_2048_stall_gy(gx, max_tiles, 256u);
    if (!p.reuse_tiles) {
        hipLaunchKernelGGL(k_fitq2_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           off, tile_desc_u32, num_tiles_u32, p.num_experts, bm);
    }

    const auto* a    = static_cast<const int8_t*>(a_i8);
    const auto* sc   = static_cast<const float*>(scale_blk_f32);
    const auto* ws   = static_cast<const float*>(wsuma_f32);
    const auto* wts  = static_cast<const float*>(wts_f32);
    const auto* sp   = FUSED_GATHER ? static_cast<const int32_t*>(src_pair_i32) : nullptr;
    const auto* slab = static_cast<const uint32_t*>(w13_streams);
    const auto* sr   = static_cast<const float*>(w13_srow_f32);
    const auto* os   = static_cast<const uint32_t*>(w13_osigns_u32);
    auto*       midb = static_cast<uint16_t*>(mid_bf16_tmp);

    if (is_mixed) {
        // Mixed-code layer: ONE single launch handles all active FITQ 2.0 codes!
        auto launch_any_bm = [&](auto bm_tag) {
            constexpr uint32_t kBM = decltype(bm_tag)::value;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_het_a8_wmma_any<kBM, FUSED_GATHER>),
                               dim3(gx, gy_tiles), dim3(256), 0, s,
                               a, sc, ws, wts, sp, off, slab, w13_desc, sr, os, midb,
                               num_tiles_u32, tile_desc_u32, p.topk,
                               p.hidden_size, p.inter_size, p.rot_out, b_a8,
                               p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
        };
        if constexpr (FUSED_GATHER) {
            if (bm == 64u)      launch_any_bm(std::integral_constant<uint32_t, 64u>{});
            else if (bm == 32u) launch_any_bm(std::integral_constant<uint32_t, 32u>{});
            else                launch_any_bm(std::integral_constant<uint32_t, 16u>{});
        } else {
            if (bm == 16u) launch_any_bm(std::integral_constant<uint32_t, 16u>{});
            else           launch_any_bm(std::integral_constant<uint32_t, 32u>{});
        }
    } else {
        auto launch_ct = [&](auto ct_tag) {
            constexpr int CT = decltype(ct_tag)::value;
            auto launch_bm = [&](auto bm_tag) {
                constexpr uint32_t kBM = decltype(bm_tag)::value;
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_het_a8_wmma_tiled<CT, kBM>),
                                   dim3(gx, gy_tiles), dim3(256), 0, s,
                                   a, sc, ws, wts, sp, off, slab, w13_desc, sr, os, midb,
                                   num_tiles_u32, tile_desc_u32, p.topk,
                                   p.hidden_size, p.inter_size, p.rot_out, b_a8,
                                   p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
            };
            if (bm == 16u) launch_bm(std::integral_constant<uint32_t, 16u>{});
            else           launch_bm(std::integral_constant<uint32_t, 32u>{});
        };
        switch (static_cast<uint32_t>(__builtin_ctz(mask))) {
            case 0u:  launch_ct(std::integral_constant<int, 0>{}); break;
            case 1u:  launch_ct(std::integral_constant<int, 1>{}); break;
            case 2u:  launch_ct(std::integral_constant<int, 2>{}); break;
            case 3u:  launch_ct(std::integral_constant<int, 3>{}); break;
            case 4u:  launch_ct(std::integral_constant<int, 4>{}); break;
            case 5u:  launch_ct(std::integral_constant<int, 5>{}); break;
            case 6u:  launch_ct(std::integral_constant<int, 6>{}); break;
            case 7u:  launch_ct(std::integral_constant<int, 7>{}); break;
            case 8u:  launch_ct(std::integral_constant<int, 8>{}); break;
            case 9u:  launch_ct(std::integral_constant<int, 9>{}); break;
            case 10u: launch_ct(std::integral_constant<int, 10>{}); break;
            case 11u: launch_ct(std::integral_constant<int, 11>{}); break;
            case 12u: launch_ct(std::integral_constant<int, 12>{}); break;
            case 13u: launch_ct(std::integral_constant<int, 13>{}); break;
            case 14u: launch_ct(std::integral_constant<int, 14>{}); break;
            default: break;
        }
    }

    // Fused per-expert `w2` R_in + block-128 A8 quantization of `mid_bf16_tmp`
    fitq2_dev::launch_fitq2_rotate_quant_a8_b128_expert(stream, mid_bf16_tmp, exp_off_i32, true,
                                                        p.num_experts, w2_sign_in_u32,
                                                        mid_a8_out, mid_scale_blk_out, mid_wsuma_out,
                                                        P, p.inter_size, w2_rot_in, p.a8_block_size);
}

} // namespace

// ============================================================================
// Public Host-Callable Launchers (`core/kernels/fitq2_launchers.hpp`)
// ============================================================================

void launch_fitq2_dense_a8_wmma(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* weighted_suma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                const void* out_signs_u32,
                                void* y_out,
                                const Fitq2DenseParams& p,
                                void* /*splitk_ws*/,
                                uint64_t /*splitk_ws_bytes*/) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    auto s              = static_cast<hipStream_t>(stream);
    const auto* a       = static_cast<const int8_t*>(a_i8);
    const auto* sc      = static_cast<const float*>(scale_blk_f32);
    const auto* ws      = static_cast<const float*>(weighted_suma_f32);
    const auto* sr      = static_cast<const float*>(s_row_f32);
    const auto* os      = static_cast<const uint32_t*>(out_signs_u32);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.K, p.a8_block_size);

    if (p.kind == FitqStorageKind::Plain8) {
        launch_dense_wmma_impl<0, true>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8);
        return;
    }

    switch (static_cast<uint8_t>(p.code)) {
        case 0u:  launch_dense_wmma_impl<0, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 1u:  launch_dense_wmma_impl<1, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 2u:  launch_dense_wmma_impl<2, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 3u:  launch_dense_wmma_impl<3, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 4u:  launch_dense_wmma_impl<4, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 5u:  launch_dense_wmma_impl<5, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 6u:  launch_dense_wmma_impl<6, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 7u:  launch_dense_wmma_impl<7, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 8u:  launch_dense_wmma_impl<8, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 9u:  launch_dense_wmma_impl<9, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 10u: launch_dense_wmma_impl<10, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 11u: launch_dense_wmma_impl<11, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 12u: launch_dense_wmma_impl<12, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 13u: launch_dense_wmma_impl<13, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        case 14u: launch_dense_wmma_impl<14, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8); break;
        default: break;
    }
}

void launch_fitq2_moe_w13_het_a8_wmma(void* stream,
                                      const void* a_sorted_i8,
                                      const void* scale_blk_sorted_f32,
                                      const void* wsuma_sorted_f32,
                                      const void* wts_sorted_f32,
                                      const void* exp_off_i32,
                                      const void* w13_streams,
                                      const Fitq2ExpertDesc* w13_desc,
                                      const void* w13_srow_f32,
                                      const void* w13_osigns_u32,
                                      const void* w2_sign_in_u32,
                                      uint32_t w2_rot_in,
                                      void* tile_ws,
                                      void* mid_bf16_tmp,
                                      void* mid_a8_out,
                                      void* mid_scale_blk_out,
                                      void* mid_wsuma_out,
                                      uint32_t P,
                                      uint32_t T,
                                      const Fitq2MoeParams& p) {
    launch_fitq2_moe_w13_wmma_impl<false>(
        stream, a_sorted_i8, scale_blk_sorted_f32, wsuma_sorted_f32, wts_sorted_f32,
        /*src_pair_i32=*/nullptr, exp_off_i32, w13_streams, w13_desc, w13_srow_f32, w13_osigns_u32,
        w2_sign_in_u32, w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out, mid_scale_blk_out, mid_wsuma_out,
        P, T, p);
}

void launch_fitq2_moe_w13_het_a8_wmma_gather(void* stream,
                                             const void* a_i8,
                                             const void* scale_blk_f32,
                                             const void* wsuma_f32,
                                             const void* wts_f32,
                                             const void* src_pair_i32,
                                             const void* exp_off_i32,
                                             const void* w13_streams,
                                             const Fitq2ExpertDesc* w13_desc,
                                             const void* w13_srow_f32,
                                             const void* w13_osigns_u32,
                                             const void* w2_sign_in_u32,
                                             uint32_t w2_rot_in,
                                             void* tile_ws,
                                             void* mid_bf16_tmp,
                                             void* mid_a8_out,
                                             void* mid_scale_blk_out,
                                             void* mid_wsuma_out,
                                             uint32_t P,
                                             uint32_t T,
                                             const Fitq2MoeParams& p) {
    launch_fitq2_moe_w13_wmma_impl<true>(
        stream, a_i8, scale_blk_f32, wsuma_f32, wts_f32, src_pair_i32,
        exp_off_i32, w13_streams, w13_desc, w13_srow_f32, w13_osigns_u32,
        w2_sign_in_u32, w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out, mid_scale_blk_out, mid_wsuma_out,
        P, T, p);
}

void launch_fitq2_moe_w2_het_a8_wmma(void* stream,
                                     const void* mid_a8,
                                     const void* mid_scale_blk_f32,
                                     const void* mid_wsuma_f32,
                                     const void* exp_off_i32,
                                     const void* w2_streams,
                                     const Fitq2ExpertDesc* w2_desc,
                                     const void* w2_srow_f32,
                                     const void* w2_osigns_u32,
                                     void* tile_ws,
                                     void* y_pair_bf16_out,
                                     uint32_t P,
                                     uint32_t T,
                                     const Fitq2MoeParams& p) {
    if (P == 0u || p.num_experts == 0u || p.hidden_size == 0u || p.inter_size == 0u || tile_ws == nullptr) return;
    auto s              = static_cast<hipStream_t>(stream);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.inter_size, p.a8_block_size);
    const uint32_t mask = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const uint32_t gx   = (p.hidden_size + 127u) / 128u;

    auto*       num_tiles_u32 = reinterpret_cast<uint32_t*>(tile_ws);
    auto*       tile_desc_u32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off           = static_cast<const int32_t*>(exp_off_i32);

    // Dispatch:
    //   - mixed-code: T <= 64 -> BM=16, 64 < T < 2048 -> BM=64, T >= 2048 (fast_ok_128) -> BM=128
    //   - single-code `_tiled`: T <= 64 or !fast_ok_64 -> BM=16, else BM=64
    // Only skip tile rebuild when p.reuse_tiles && bm == 16u (where both w13 and w2 share identical BM=16 tiles).
    const bool     is_mixed    = ((mask & (mask - 1u)) != 0u);
    const bool     align_ok    = (b_a8 >= 64u) && ((b_a8 & 63u) == 0u) && ((p.inter_size & 63u) == 0u);
    const bool     fast_ok_64  = align_ok && ((p.inter_size / b_a8) <= 32u);
    const bool     fast_ok_128 = align_ok && ((p.inter_size / b_a8) <= 16u);
    const uint32_t bm          = is_mixed
                               ? ((T <= 64u) ? 16u : ((T >= 2048u && fast_ok_128) ? 128u : 64u))
                               : ((T <= 64u || !fast_ok_64) ? 16u : 64u);
    const uint32_t max_tiles   = (P < (P / bm + p.num_experts)) ? P : (P / bm + p.num_experts);
    const uint32_t gy_tiles    = fitq2_avoid_2048_stall_gy(gx, max_tiles, 256u);
    if (!(p.reuse_tiles && bm == 16u)) {
        hipLaunchKernelGGL(k_fitq2_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           off, tile_desc_u32, num_tiles_u32, p.num_experts, bm);
    }

    const auto* ma   = static_cast<const int8_t*>(mid_a8);
    const auto* msc  = static_cast<const float*>(mid_scale_blk_f32);
    const auto* mws  = static_cast<const float*>(mid_wsuma_f32);
    const auto* slab = static_cast<const uint32_t*>(w2_streams);
    const auto* sr   = static_cast<const float*>(w2_srow_f32);
    const auto* os   = static_cast<const uint32_t*>(w2_osigns_u32);
    auto*       yp   = static_cast<uint16_t*>(y_pair_bf16_out);

    if (is_mixed) {
        // Mixed-code layer: ONE single launch handles all active FITQ 2.0 codes!
        auto launch_any_bm = [&](auto bm_tag) {
            constexpr uint32_t kBM = decltype(bm_tag)::value;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_wmma_any<kBM>),
                               dim3(gx, gy_tiles), dim3(256), 0, s,
                               ma, msc, mws, off, slab, w2_desc, sr, os, yp,
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, b_a8);
        };
        if (bm == 16u)      launch_any_bm(std::integral_constant<uint32_t, 16u>{});
        else if (bm == 64u) launch_any_bm(std::integral_constant<uint32_t, 64u>{});
        else                launch_any_bm(std::integral_constant<uint32_t, 128u>{});
    } else {
        auto launch_ct = [&](auto ct_tag) {
            constexpr int CT = decltype(ct_tag)::value;
            auto launch_bm = [&](auto bm_tag) {
                constexpr uint32_t kBM = decltype(bm_tag)::value;
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_wmma_tiled<CT, kBM>),
                                   dim3(gx, gy_tiles), dim3(256), 0, s,
                                   ma, msc, mws, off, slab, w2_desc, sr, os, yp,
                                   num_tiles_u32, tile_desc_u32,
                                   p.hidden_size, p.inter_size, p.rot_out, b_a8);
            };
            if (bm == 16u) launch_bm(std::integral_constant<uint32_t, 16u>{});
            else           launch_bm(std::integral_constant<uint32_t, 64u>{});
        };
        switch (static_cast<uint32_t>(__builtin_ctz(mask))) {
            case 0u:  launch_ct(std::integral_constant<int, 0>{}); break;
            case 1u:  launch_ct(std::integral_constant<int, 1>{}); break;
            case 2u:  launch_ct(std::integral_constant<int, 2>{}); break;
            case 3u:  launch_ct(std::integral_constant<int, 3>{}); break;
            case 4u:  launch_ct(std::integral_constant<int, 4>{}); break;
            case 5u:  launch_ct(std::integral_constant<int, 5>{}); break;
            case 6u:  launch_ct(std::integral_constant<int, 6>{}); break;
            case 7u:  launch_ct(std::integral_constant<int, 7>{}); break;
            case 8u:  launch_ct(std::integral_constant<int, 8>{}); break;
            case 9u:  launch_ct(std::integral_constant<int, 9>{}); break;
            case 10u: launch_ct(std::integral_constant<int, 10>{}); break;
            case 11u: launch_ct(std::integral_constant<int, 11>{}); break;
            case 12u: launch_ct(std::integral_constant<int, 12>{}); break;
            case 13u: launch_ct(std::integral_constant<int, 13>{}); break;
            case 14u: launch_ct(std::integral_constant<int, 14>{}); break;
            default: break;
        }
    }
}

} // namespace magneto::kernels
