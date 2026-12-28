// core/kernels/fitq2_prefill_wmma.hip — Fast-Math High-Occupancy `gfx1201` (RDNA 4, wave32) FITQ 2.0 Prefill Kernels.
//
// Compiled with `-ffast-math` by `cmake/HipR9700.cmake` (filename contains `_wmma` and is NOT excluded).
//   1. `k_fitq2_dense_pf_w2<CT, P8, BM>` : BM = 128 or 64, BN = 128, BK = 64, 256T (`__launch_bounds__(256, 2)` =>
//      2+ WGs/CU; ZERO `s_sc` LDS, L1-cached block scales, pipelined Plain8 + rolling Packed prefetch, fast-math FMA).
//   2. `k_fitq2_moe_w13_pf<COLD>`        : grouped MoE gate+up, BM = 64, BN = 128, BK = 64, 256T (`2 WGs/CU`),
//      compile-time hot codes `fq2p5..fq5` (7..12) + cold fallback, zero global atomics, fused A8 quant for `I <= 256`.
//   3. `k_fitq2_moe_w2_pf<ATOMIC, COLD>` : grouped MoE down, BM = 64, BN = 128, BK = 64, 256T (`3-4 WGs/CU`,
//      only 64 acc VGPRs, 10.5 KiB LDS), primary non-atomic coalesced `uint2` BF16 `y_pair` output.
//
// Invariants: `-Wall -Wextra -Werror`, `PRIV=0, VSP=0, SSP=0`, LDS-only `lds_barrier()`, stall-safe grids.

#include "fitq2_prefill_wmma.hpp"
#include "fitq2_device.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

constexpr uint32_t kPfBK       = 64u;
constexpr uint32_t kPfBKStride = kPfBK + 16u; // 80 B/row => conflict-free LDS banks
constexpr uint32_t kPfBN       = 128u;

std::atomic<uint32_t> g_dense_pf_min_blocks{0u};

inline uint32_t pf_avoid_2048_stall_gy(uint32_t gx, uint32_t gy, uint32_t threads) noexcept {
    const uint64_t per_y = static_cast<uint64_t>(gx) * ((threads + kWaveSize - 1u) / kWaveSize);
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

__device__ __forceinline__ void pf_store4(float (&v)[4],
                                          const uint32_t* __restrict__ out_signs,
                                          void* __restrict__ y_out,
                                          uint16_t* __restrict__ y_out2,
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
        if (rot_out > 1u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(out_signs, g0 + i);
        }
        if ((g0 + 4u) <= N && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) dst[i] = v[i];
            }
        }
        return;
    }
    const bool     in2 = use_split2 && g0 >= split_n;
    const uint32_t ld  = use_split2 ? (in2 ? (N - split_n) : split_n) : ld_out;
    uint16_t*      dst = (in2 ? y_out2 : static_cast<uint16_t*>(y_out)) + static_cast<uint64_t>(m) * ld +
                    (in2 ? (g0 - split_n) : g0);
    if ((g0 + 4u) <= N && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        uint32_t o[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float t = (rot_out > 1u) ? v[i] * fitq_sign_at(out_signs, g0 + i) : v[i];
            o[i]          = static_cast<uint32_t>(f2bf_rne(t));
        }
        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) {
                const float t = (rot_out > 1u) ? v[i] * fitq_sign_at(out_signs, g0 + i) : v[i];
                dst[i]        = f2bf_rne(t);
            }
        }
    }
}

// ============================================================================
// 1. High-Occupancy Dense Prefill GEMM: BM = 128 or 64, BN = 128, BK = 64, 256T (`2+ WGs/CU`)
// ============================================================================
// 2 M-waves x 4 N-waves = 8 waves (256 threads). ZERO `s_sc` LDS:
//   - BM = 128: M_TILES = 4, N_TILES = 2 -> 64 v8i32 + 64 float = 128 acc VGPRs, LDS = 20.5 KiB -> 2 WGs/CU!
//   - BM = 64:  M_TILES = 2, N_TILES = 2 -> 32 v8i32 + 32 float = 64 acc VGPRs,  LDS = 10.5 KiB -> 4 WGs/CU!

template <uint32_t BM>
union DpfLds {
    alignas(16) int8_t x[2][BM][kPfBKStride];
    alignas(16) float  epi[16][kPfBN];
};

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, (BM == 64u || IS_PLAIN8) ? 2 : 1)
void k_fitq2_dense_pf_w2(const int8_t* __restrict__ a_i8,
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
                         uint16_t* __restrict__ y_out2_bf16,
                         uint32_t split_n,
                         uint32_t swizzle_gm) {
    constexpr uint32_t kMT  = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t kNT  = 2u;
    constexpr uint32_t kVec = (BM == 128u) ? 2u : 1u;

    const uint32_t nbk = (N + kPfBN - 1u) / kPfBN;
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
    const uint32_t n0 = n_blk * kPfBN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t rows   = min(BM, M - m0);
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2; // 0..1
    const uint32_t n_wave = wave & 3u; // 0..3
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    __shared__ DpfLds<BM> sh;
    __shared__ float      s_wsuma[BM];
    if (tid < BM) s_wsuma[tid] = (tid < rows) ? wsuma_f32[m0 + tid] : 0.0f;

    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;

    v8i32 acc[kMT][kNT];
    float acc_f[kMT][kNT][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < kMT; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < kNT; ++ns) {
            acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc_f[ms][ns][j] = 0.0f;
        }
    }

    auto load_store_x = [&](uint32_t k_off, uint32_t buf_idx) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVec; ++i) {
            const uint32_t v  = tid + i * 256u;
            const uint32_t rr = v >> 2;
            const uint32_t cc = (v & 3u) << 4;
            const uint4    xv = (rr < rows)
                                    ? *reinterpret_cast<const uint4*>(
                                          a_i8 + static_cast<uint64_t>(m0 + rr) * K + k_off + cc)
                                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][rr][cc]) = xv;
        }
    };

    const uint32_t col_base = n0 + n_wave * 32u;
    const uint32_t nt_k     = K >> 4;
    [[maybe_unused]] const uint32_t  tile_stride = (N >> 4) * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const uint32_t* w_base =
        static_cast<const uint32_t*>(w_payload) + static_cast<uint64_t>(col_base >> 4) * Fitq2Traits<CT>::kW;
    [[maybe_unused]] const auto lmap = make_fitq2_tile_lane_map<CT>(lane);
    [[maybe_unused]] const uint8_t* p8 = static_cast<const uint8_t*>(w_payload);

    [[maybe_unused]] auto fetch_one_tile = [&](uint32_t tj, uint32_t ns) -> uint2 {
        if (col_base + 16u * ns < N && tj < nt_k) {
            return fetch_tile2_16x16_regs<CT>(
                w_base + static_cast<uint64_t>(tj) * tile_stride + ns * Fitq2Traits<CT>::kW, lane);
        }
        return make_uint2(0u, 0u);
    };
    [[maybe_unused]] auto fetch_tiles = [&](uint32_t tj, uint2 (&out)[kNT]) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < kNT; ++ns) out[ns] = fetch_one_tile(tj, ns);
    };
    [[maybe_unused]] auto load_p8_half = [&](uint32_t k_off, uint32_t q, uint4 (&out)[kNT]) {
        const uint32_t col_k = k_off + (k_half << 5) + q * 16u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < kNT; ++ns) {
            const uint32_t row_g = col_base + 16u * ns + l_idx;
            out[ns] = (row_g < N && col_k < K)
                          ? *reinterpret_cast<const uint4*>(p8 + static_cast<uint64_t>(row_g) * K + col_k)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    [[maybe_unused]] uint2 w_cur[kNT];
    [[maybe_unused]] uint4 b_cur[kNT];
    load_store_x(0u, 0u);
    if constexpr (IS_PLAIN8) {
        load_p8_half(0u, 0u, b_cur);
    } else {
        fetch_tiles(0u, w_cur);
    }
    lds_barrier();

    uint32_t       buf     = 0u;
    uint32_t       blk_idx = 0u;
    uint32_t       blk_rem = tiles_per_blk;
    const uint32_t num_kc  = K / kPfBK;

    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t k_base   = kc * kPfBK;
        const bool     has_next = (kc + 1u < num_kc);

        if constexpr (IS_PLAIN8) {
            #pragma unroll 1
            for (uint32_t q = 0u; q < 2u; ++q) {
                uint4 b_nxt[kNT];
                if (q == 0u)       load_p8_half(k_base, 1u, b_nxt);
                else if (has_next) load_p8_half(k_base + kPfBK, 0u, b_nxt);
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t a_off = (k_half << 5) + (q * 2u + sub) * 8u;
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMT; ++ms) {
                        const uint32_t r_loc = m_wave * (kMT * 16u) + ms * 16u + l_idx;
                        const uint2    af    = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][a_off]);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < kNT; ++ns) {
                            const uint2 bf = (sub == 0u) ? make_uint2(b_cur[ns].x, b_cur[ns].y)
                                                         : make_uint2(b_cur[ns].z, b_cur[ns].w);
                            acc[ms][ns] = fitq_wmma_i32_iu8(af, bf, acc[ms][ns]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t ns = 0u; ns < kNT; ++ns) b_cur[ns] = b_nxt[ns];
            }
        } else {
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t a_off  = ks * 16u + (k_half << 3);
                const uint32_t tj_nxt = kc * 4u + ks + 1u;
                #pragma unroll
                for (uint32_t ns = 0u; ns < kNT; ++ns) {
                    const uint2 bf = unpack_tile2_16x16_regs<CT>(w_cur[ns], lmap);
                    w_cur[ns]      = fetch_one_tile(tj_nxt, ns);
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMT; ++ms) {
                        const uint32_t r_loc = m_wave * (kMT * 16u) + ms * 16u + l_idx;
                        const uint2    af    = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][a_off]);
                        acc[ms][ns]          = fitq_wmma_i32_iu8(af, bf, acc[ms][ns]);
                    }
                }
            }
        }

        if (has_next) load_store_x(k_base + kPfBK, buf ^ 1u);
        blk_rem -= 4u;
        if (blk_rem == 0u) {
            const uint32_t r_base = m0 + m_wave * (kMT * 16u) + k_half * 8u;
            #pragma unroll
            for (uint32_t ms = 0u; ms < kMT; ++ms) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t rr = r_base + ms * 16u + j;
                    const float    sc = (rr < M)
                                            ? scale_blk_f32[static_cast<uint64_t>(rr) * num_blks + blk_idx]
                                            : 0.0f;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < kNT; ++ns) {
                        acc_f[ms][ns][j] += sc * static_cast<float>(acc[ms][ns][j]);
                    }
                }
                #pragma unroll
                for (uint32_t ns = 0u; ns < kNT; ++ns) acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
            ++blk_idx;
            blk_rem = tiles_per_blk;
        }
        if (has_next) {
            lds_barrier();
            buf ^= 1u;
        }
    }

    // ---- Epilogue: 2 * kMT strips of 16 rows x 128 cols ----
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    const float centre   = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
    float       sr[kNT];
    #pragma unroll
    for (uint32_t ns = 0u; ns < kNT; ++ns) {
        const uint32_t c = col_base + 16u * ns + l_idx;
        sr[ns]           = (c < N) ? (s_row_f32[c] * eff_unit) : 0.0f;
    }

    const bool     use_split2 = !out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N &&
                            (split_n & 127u) == 0u;
    const uint32_t ld_out = (out_stride > 0u) ? out_stride : N;

    lds_barrier(); // `epi` aliases `x`
    #pragma unroll 1
    for (uint32_t s = 0u; s < 2u * kMT; ++s) {
        const uint32_t strip_r0 = s * 16u;
        if (strip_r0 >= rows) break; // block-uniform
        const uint32_t owner_mw = s / kMT;
        const uint32_t owner_ms = s - owner_mw * kMT;
        if (m_wave == owner_mw) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t r_sub = k_half * 8u + j;
                const float    cw    = centre * s_wsuma[strip_r0 + r_sub];
                #pragma unroll
                for (uint32_t ns = 0u; ns < kNT; ++ns) {
                    float y = 0.0f;
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMT; ++ms) {
                        if (ms == owner_ms) y = acc_f[ms][ns][j];
                    }
                    sh.epi[r_sub][n_wave * 32u + ns * 16u + l_idx] = sr[ns] * (y - cw);
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t r_sub = wave + it * 8u;
            const uint32_t r_loc = strip_r0 + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const float4 v4   = *reinterpret_cast<const float4*>(&sh.epi[r_sub][lane * 4u]);
                float        v[4] = {v4.x, v4.y, v4.z, v4.w};
                pf_store4(v, out_signs_u32, y_out, y_out2_bf16, m0 + r_loc, n0 + lane * 4u, N, rot_out, out_is_f32,
                          ld_out, use_split2, split_n);
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 2. MoE Tile Builder, Zero-Atomic Wsuma Sum & Shared MoE BM=64 K-Loop
// ============================================================================

__global__ __launch_bounds__(256, 1)
void k_fitq2_pf_build_tiles(const int32_t* __restrict__ exp_off_i32,
                            uint32_t* __restrict__ tile_desc_u32,
                            uint32_t* __restrict__ num_tiles_u32,
                            uint32_t num_experts,
                            uint32_t bm) {
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_base;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid == 0u) s_base = 0u;
    lds_barrier();

    for (uint32_t e_base = 0u; e_base < num_experts; e_base += 256u) {
        const uint32_t e  = e_base + tid;
        uint32_t       nt = 0u;
        if (e < num_experts) {
            const int32_t cnt = exp_off_i32[e + 1u] - exp_off_i32[e];
            if (cnt > 0) nt = (static_cast<uint32_t>(cnt) + bm - 1u) / bm;
        }
        uint32_t x = nt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t n = static_cast<uint32_t>(__shfl_up(static_cast<int>(x), static_cast<int>(d)));
            if (lane >= d) x += n;
        }
        if (lane == 31u) s_wsum[wave] = x;
        lds_barrier();
        if (wave == 0u) {
            uint32_t w = (lane < 8u) ? s_wsum[lane] : 0u;
            #pragma unroll
            for (uint32_t d = 1u; d < 8u; d <<= 1) {
                const uint32_t n = static_cast<uint32_t>(__shfl_up(static_cast<int>(w), static_cast<int>(d)));
                if (lane >= d) w += n;
            }
            if (lane < 8u) s_wsum[lane] = w;
        }
        lds_barrier();
        const uint32_t off = s_base + ((wave > 0u) ? s_wsum[wave - 1u] : 0u) + (x - nt);
        for (uint32_t j = 0u; j < nt; ++j) tile_desc_u32[off + j] = (e << 16) | (j * bm);
        if (tid == 0u) s_base += s_wsum[7];
        lds_barrier();
    }
    if (tid == 0u) *num_tiles_u32 = s_base;
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_pf_sum_wsuma(const float* __restrict__ part_f32,
                          float* __restrict__ out_f32,
                          uint32_t P,
                          uint32_t num_blks) {
    const uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p >= P) return;
    float s = 0.0f;
    const float* row = part_f32 + static_cast<uint64_t>(p) * num_blks;
    for (uint32_t b = 0u; b < num_blks; ++b) s += row[b];
    out_f32[p] = s;
}

// Compact 1-K-loop SGPR-uniform FITQ 2.0 decoder (all 15 codes in ~4 KiB => 100% RDNA 4 L1 I-cache hit!).
struct PfRtMeta {
    uint32_t W, Wc, Wf, sc_bits, L;
};

__device__ __forceinline__ PfRtMeta pf_rt_meta(uint32_t ct) {
    static constexpr uint32_t kPacked[15] = {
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
    const uint32_t pk = kPacked[ct];
    PfRtMeta       m{};
    m.Wc      = pk & 0xFFu;
    m.Wf      = (pk >> 8) & 0xFFu;
    m.W       = m.Wc + m.Wf;
    m.sc_bits = (pk >> 16) & 0xFFu;
    m.L       = (pk >> 24) & 0xFFu;
    return m;
}

__device__ __forceinline__ uint2 pf_make_lmap_any(uint32_t ct, const PfRtMeta& m, uint32_t lane) {
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t B_c    = m.Wc << 5;
    const uint32_t bias   = B_c - m.L;
    auto step_loc = [&](uint32_t t, uint32_t& j0, uint32_t& j1, uint32_t& off) {
        const uint32_t raw = (t + 1u) * m.sc_bits + bias;
        const uint32_t s0  = (raw >= B_c) ? (raw - B_c) : raw;
        j0                 = s0 >> 5;
        j1                 = (j0 + 1u < m.Wc) ? (j0 + 1u) : 0u;
        off                = s0 & 31u;
    };
    uint32_t j0_0 = 0u, j1_0 = 0u, off0 = 0u, j0_1 = 0u, j1_1 = 0u, off1 = 0u;
    if (ct < 2u) {
        step_loc(n, j0_0, j1_0, off0);
        j0_1 = n & 3u;
    } else if (ct < 5u) {
        const uint32_t t0 = (n << 1) | k_half;
        step_loc(t0, j0_0, j1_0, off0);
        j0_1 = t0 & 3u;
    } else {
        const uint32_t t0 = (n << 2) | (k_half << 1);
        step_loc(t0, j0_0, j1_0, off0);
        step_loc(t0 + 1u, j0_1, j1_1, off1);
    }
    return make_uint2(j0_0 | (j1_0 << 8) | (off0 << 16) | (j0_1 << 24), j1_1 | (off1 << 8));
}

__device__ __forceinline__ uint2 pf_fetch_tile_any(const uint32_t* __restrict__ ptr, uint32_t Wc, uint32_t Wf,
                                                   uint32_t lane) {
    const uint32_t wc = (lane < Wc) ? ptr[lane] : 0u;
    const uint32_t wf = (Wf != 0u && lane < Wf) ? ptr[Wc + lane] : 0u;
    return make_uint2(wc, wf);
}

__device__ __forceinline__ uint2 pf_unpack_any(uint2 regs, uint32_t ct, uint2 lmap, uint32_t lane) {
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

    if (__builtin_expect(ct >= 5u, 1)) {
        const uint32_t map1 = lmap.y;
        const uint32_t j1_1 = map1 & 0xFFu;
        const uint32_t off1 = (map1 >> 8) & 0xFFu;
        const uint32_t w0_1 = __shfl(wc_reg, static_cast<int>(j0_1));
        const uint32_t w1_1 = __shfl(wc_reg, static_cast<int>(j1_1));
        uint32_t       x1   = fitq_align_msb_window(w0_1, w1_1, off1);

        if (((0x2200u >> ct) & 1u) != 0u) {
            x0 >>= 8;
            x1 >>= 8;
        }
        const uint32_t k0_0 = (k_half == 0u) ? 0xA4B0A0D3u : 0x67BC822Du;
        const uint32_t k0_1 = (k_half == 0u) ? 0x56A38BFBu : 0xED744423u;
        uint32_t       cv0  = fq2_q2_from_word(x0 * k0_0);
        uint32_t       cv1  = fq2_q2_from_word(x1 * k0_1);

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
        if (ct < 8u) return make_uint2(cv0, cv1);

        const uint32_t wf_reg = regs.y;
        if (__builtin_expect(ct <= 11u, 1)) {
            if (__builtin_expect(ct != 8u, 1)) {
                const uint32_t u   = __shfl(wf_reg, static_cast<int>(n));
                const uint32_t sh  = k_half << 2;
                const uint32_t fv0 = (u >> sh) & 0x03030303u;
                const uint32_t fv1 = (u >> (sh + 2u)) & 0x03030303u;
                return make_uint2(cv0 + (fv0 << 2), cv1 + (fv1 << 2));
            }
            const uint32_t u   = __shfl(wf_reg, static_cast<int>(n >> 1));
            const uint32_t sh  = ((n & 1u) << 2) | (k_half << 1);
            const uint32_t fv0 = (u >> sh) & 0x01010101u;
            const uint32_t fv1 = (u >> (sh + 1u)) & 0x01010101u;
            return make_uint2(cv0 + (fv0 << 3), cv1 + (fv1 << 3));
        }
        if (ct == 12u) {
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
        // ct == 13 (fq5p5) or 14 (fq6): f = 4, sc = 3, delta = 4
        const uint32_t u   = __shfl(wf_reg, static_cast<int>((n << 1) | k_half));
        const uint32_t fv0 = u & 0x0F0F0F0Fu;
        const uint32_t fv1 = (u >> 4) & 0x0F0F0F0Fu;
        return make_uint2(cv0 * 3u + (fv0 << 2), cv1 * 3u + (fv1 << 2));
    }

    // Cold V=16 (`ct < 2`) or V=8 (`ct in 2..4`)
    const uint32_t A = x0 * fq2_k0(j0_1);
    if (ct < 2u) {
        const uint32_t S   = (ct == 1u) ? (A - ((A >> 1) & 0x55555555u)) : A;
        const uint32_t sh0 = k_half << 2;
        return make_uint2((S >> sh0) & 0x03030303u, (S >> (sh0 + 2u)) & 0x03030303u);
    }
    if (ct == 2u) return make_uint2(A & 0x0F0F0F0Fu, (A >> 4) & 0x0F0F0F0Fu);
    const uint32_t B = x0 * fq2_k1(j0_1);
    return make_uint2(fq2_q2_from_word(A), fq2_q2_from_word(B));
}

// Single-K-loop fast-math MoE WMMA mainloop (`BM = 64` or `128`, `256T`, LDS-preloaded `s_sc`, 100% L1 I-cache hit!).
template <uint32_t BM, uint32_t NSTR, uint32_t SC_STRIDE>
__device__ __forceinline__ void pf_moe_kloop_any(const int8_t* x_row0,
                                                 const int8_t* x_row1,
                                                 int8_t (&x)[2][BM][kPfBKStride],
                                                 const float (&s_sc)[BM][SC_STRIDE],
                                                 const uint32_t* __restrict__ exp_st,
                                                 uint32_t ct,
                                                 uint32_t nt_n,
                                                 uint32_t nt_k,
                                                 uint32_t ti0,
                                                 uint32_t ti_delta,
                                                 bool col_ok,
                                                 uint32_t rows,
                                                 uint32_t tiles_per_blk,
                                                 float (&acc_f)[NSTR][BM / 16u][8]) {
    constexpr uint32_t kMT  = BM / 16u;
    constexpr bool     kTwo = (BM == 128u);

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    const PfRtMeta  meta        = pf_rt_meta(ct);
    const uint2     lmap        = pf_make_lmap_any(ct, meta, lane);
    const uint32_t  tile_stride = nt_n * meta.W;
    const uint32_t  s_delta     = ti_delta * meta.W;
    const uint32_t* base_w      = exp_st + static_cast<uint64_t>(ti0) * meta.W;

    auto prefetch_x = [&](uint32_t k_off, uint4& r0, uint4& r1) {
        r0 = (x_row0 != nullptr) ? *reinterpret_cast<const uint4*>(x_row0 + k_off) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kTwo) {
            r1 = (x_row1 != nullptr) ? *reinterpret_cast<const uint4*>(x_row1 + k_off) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_x = [&](uint32_t buf_idx, uint4 r0, uint4 r1) {
        *reinterpret_cast<uint4*>(&x[buf_idx][tid >> 2][(tid & 3u) << 4]) = r0;
        if constexpr (kTwo) {
            *reinterpret_cast<uint4*>(&x[buf_idx][(tid >> 2) + 64u][(tid & 3u) << 4]) = r1;
        }
    };
    auto fetch_w = [&](uint32_t tj, uint2 (&out)[NSTR]) {
        #pragma unroll
        for (uint32_t s = 0u; s < NSTR; ++s) {
            out[s] = make_uint2(0u, 0u);
            if (col_ok && tj < nt_k) {
                out[s] = pf_fetch_tile_any(base_w + static_cast<uint64_t>(tj) * tile_stride + s * s_delta,
                                           meta.Wc, meta.Wf, lane);
            }
        }
    };

    v8i32 acc[NSTR][kMT];
    #pragma unroll
    for (uint32_t s = 0u; s < NSTR; ++s) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < kMT; ++ms) {
            acc[s][ms] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc_f[s][ms][j] = 0.0f;
        }
    }

    uint4 xr0 = make_uint4(0u, 0u, 0u, 0u), xr1 = make_uint4(0u, 0u, 0u, 0u);
    uint2 w_cur[NSTR];
    prefetch_x(0u, xr0, xr1);
    fetch_w(0u, w_cur);
    store_x(0u, xr0, xr1);
    lds_barrier();

    uint32_t       buf     = 0u;
    uint32_t       blk_idx = 0u;
    uint32_t       blk_rem = tiles_per_blk;
    const uint32_t num_kc  = nt_k >> 2;

    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const bool has_next = (kc + 1u < num_kc);
        if (has_next) prefetch_x((kc + 1u) * kPfBK, xr0, xr1);

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint2 w_nxt[NSTR];
            fetch_w(kc * 4u + ks + 1u, w_nxt);
            const uint32_t a_off = ks * 16u + (k_half << 3);
            uint2          bf[NSTR];
            #pragma unroll
            for (uint32_t s = 0u; s < NSTR; ++s) {
                bf[s]    = pf_unpack_any(w_cur[s], ct, lmap, lane);
                w_cur[s] = w_nxt[s];
            }
            #pragma unroll
            for (uint32_t ms = 0u; ms < kMT; ++ms) {
                if (ms * 16u < rows) {
                    const uint2 af = *reinterpret_cast<const uint2*>(&x[buf][ms * 16u + l_idx][a_off]);
                    #pragma unroll
                    for (uint32_t s = 0u; s < NSTR; ++s) acc[s][ms] = fitq_wmma_i32_iu8(af, bf[s], acc[s][ms]);
                }
            }
        }

        if (has_next) store_x(buf ^ 1u, xr0, xr1);
        blk_rem -= 4u;
        if (blk_rem == 0u) {
            const float* sc_base = &s_sc[k_half * 8u][blk_idx];
            #pragma unroll
            for (uint32_t ms = 0u; ms < kMT; ++ms) {
                if (ms * 16u < rows) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float sc = sc_base[(ms * 16u + j) * SC_STRIDE];
                        #pragma unroll
                        for (uint32_t s = 0u; s < NSTR; ++s) {
                            acc_f[s][ms][j] += sc * static_cast<float>(acc[s][ms][j]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t s = 0u; s < NSTR; ++s) acc[s][ms] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
            ++blk_idx;
            blk_rem = tiles_per_blk;
        }
        if (has_next) {
            lds_barrier();
            buf ^= 1u;
        }
    }
}

// ============================================================================
// 3. Grouped MoE `w13`: BM = 64, BN = 128, BK = 64, 256T (`2 WGs/CU`, ZERO Atomics)
// ============================================================================

union W13Lds64 {
    alignas(16) int8_t x[2][64][kPfBKStride]; // 10,240 B
    struct {
        alignas(16) float g[16][kPfBN];       // 8,192 B
        alignas(16) float u[16][kPfBN];       // 8,192 B
    } epi;                                    // 16,384 B
};

__device__ __forceinline__ void pf_quant_block128_noatomic(float (&v)[4],
                                                           const uint32_t* __restrict__ sign_in,
                                                           uint32_t blk,
                                                           uint32_t lane,
                                                           int8_t* __restrict__ a8_row,
                                                           float* __restrict__ scale_row,
                                                           float* __restrict__ wsuma_part_dst) {
    if (sign_in != nullptr) {
        const uint32_t sw = sign_in[blk * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        if (sw & 1u) v[0] = -v[0];
        if (sw & 2u) v[1] = -v[1];
        if (sw & 4u) v[2] = -v[2];
        if (sw & 8u) v[3] = -v[3];
        {
            const float t0 = v[0] + v[1], t1 = v[0] - v[1];
            const float t2 = v[2] + v[3], t3 = v[2] - v[3];
            v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
        }
        {
            const float t0 = v[0] + v[2], t2 = v[0] - v[2];
            const float t1 = v[1] + v[3], t3 = v[1] - v[3];
            v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
        }
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool  hi = (lane & mask) != 0u;
            const float r0 = __shfl_xor(v[0], static_cast<int>(mask));
            const float r1 = __shfl_xor(v[1], static_cast<int>(mask));
            const float r2 = __shfl_xor(v[2], static_cast<int>(mask));
            const float r3 = __shfl_xor(v[3], static_cast<int>(mask));
            v[0] = hi ? (r0 - v[0]) : (v[0] + r0);
            v[1] = hi ? (r1 - v[1]) : (v[1] + r1);
            v[2] = hi ? (r2 - v[2]) : (v[2] + r2);
            v[3] = hi ? (r3 - v[3]) : (v[3] + r3);
        }
        constexpr float kInvS128 = 0.08838834764831845f; // 1 / sqrt(128)
        v[0] *= kInvS128; v[1] *= kInvS128; v[2] *= kInvS128; v[3] *= kInvS128;
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax       = fmaxf(amax, 1e-8f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));

    const float s_inv = 127.0f / amax;
    const float sc    = amax / 127.0f;
    int32_t     q[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        int32_t qi = static_cast<int32_t>(rintf(v[i] * s_inv));
        if (qi > 127) qi = 127;
        else if (qi < -127) qi = -127;
        q[i] = qi;
    }
    reinterpret_cast<uint32_t*>(a8_row + blk * 128u)[lane] = pack4_i8(q[0], q[1], q[2], q[3]);
    int32_t lsum = q[0] + q[1] + q[2] + q[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) {
        scale_row[blk]   = sc;
        *wsuma_part_dst  = sc * static_cast<float>(lsum);
    }
}

struct PfW13Args {
    const int8_t*          a_i8;
    const float*           scale_blk_f32;
    const float*           wsuma_f32;
    const float*           wts_f32;
    const int32_t*         src_pair_i32;
    const int32_t*         off_i32;
    const uint32_t*        w13_slab;
    const Fitq2ExpertDesc* descs;
    const float*           srow_f32;
    const uint32_t*        osigns_u32;
    const uint32_t*        w2_sign_in_u32;
    uint16_t*              mid_bf16;       // non-fused output OR partial wsuma scratch when fused
    int8_t*                mid_a8;
    float*                 mid_scale_blk;
    float*                 mid_wsuma;
    const uint32_t*        num_tiles_u32;
    const uint32_t*        tile_desc_u32;
    uint32_t               topk, H, I, rot_out, b_a8;
    float                  gate_cap, up_cap;
    uint32_t               act;
    uint32_t               fused;
};

__global__ __launch_bounds__(256, 1)
void k_fitq2_moe_w13_pf(const PfW13Args a) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *a.num_tiles_u32) return;
    const uint32_t td    = a.tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(a.off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(a.off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;
    const uint32_t n0 = blockIdx.x * kPfBN;
    if (n0 >= a.I) return;
    const Fitq2ExpertDesc desc = a.descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows   = min(64u, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7 (8 N-waves)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t kW13ScStride = 17u; // num_blks <= 16 (H <= 2048), +1 pad => 0 bank conflicts!
    __shared__ W13Lds64 sh;
    __shared__ int32_t  s_tok[64];
    __shared__ float    s_wsuma[64];
    __shared__ float    s_wt[64];
    __shared__ float    s_sc[64][kW13ScStride]; // 4,352 B -> total LDS 21.5 KiB (2+ WGs/CU!)

    if (tid < 64u) {
        int32_t tok = -1;
        float   ws  = 0.0f;
        float   wt  = 0.0f;
        if (tid < rows) {
            const int32_t sp = a.src_pair_i32[p0 + tid];
            if (sp >= 0) {
                tok = static_cast<int32_t>(static_cast<uint32_t>(sp) / a.topk);
                ws  = a.wsuma_f32[tok];
                wt  = a.wts_f32[sp];
            }
        }
        s_tok[tid]   = tok;
        s_wsuma[tid] = ws;
        s_wt[tid]    = wt;
    }
    lds_barrier();

    const uint32_t num_blks = a.H / a.b_a8;
    for (uint32_t r_loc = wave; r_loc < 64u; r_loc += 8u) {
        if (lane < num_blks) {
            const int32_t tk = s_tok[r_loc];
            s_sc[r_loc][lane] =
                (tk >= 0) ? a.scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) * num_blks + lane] : 0.0f;
        }
    }

    const int32_t tk_load = s_tok[tid >> 2];
    const int8_t* x_row   = (tk_load >= 0)
                                ? (a.a_i8 + static_cast<uint64_t>(static_cast<uint32_t>(tk_load)) * a.H + ((tid & 3u) << 4))
                                : nullptr;

    float           acc_f[2][4][8];
    const uint32_t* exp_st = a.w13_slab + desc.payload_offset_u32;
    const uint32_t  col_w  = n0 + wave * 16u;

    pf_moe_kloop_any<64u, 2u, kW13ScStride>(x_row, nullptr, sh.x, s_sc, exp_st, ct, (a.I * 2u) >> 4, a.H >> 4,
                                            col_w >> 4, a.I >> 4, col_w < a.I, rows, a.b_a8 >> 4, acc_f);

    const float     centre       = fq2_centre_for_ct(ct);
    const uint32_t  col_g        = col_w + l_idx;
    const float*    sr_e         = a.srow_f32 + static_cast<uint64_t>(e) * (a.I * 2u);
    const float     sg           = sr_e[col_g] * desc.unit;
    const float     su           = sr_e[a.I + col_g] * desc.unit;
    const uint32_t* os_e         = (a.rot_out > 1u && a.osigns_u32 != nullptr)
                                       ? a.osigns_u32 + static_cast<uint64_t>(e) * ((a.I * 2u + 31u) >> 5)
                                       : nullptr;
    const uint32_t* sin_e        = (a.w2_sign_in_u32 != nullptr)
                                       ? a.w2_sign_in_u32 + static_cast<uint64_t>(e) * ((a.I + 31u) >> 5)
                                       : nullptr;
    const bool      silu         = a.act == static_cast<uint32_t>(FitqMoeActivation::SiluSwiglu);
    const uint32_t  num_mid_blks = a.I >> 7;
    float*          wsuma_part   = reinterpret_cast<float*>(a.mid_bf16);

    lds_barrier(); // `epi` aliases `x`
    #pragma unroll 1
    for (uint32_t strip = 0u; strip < 4u; ++strip) {
        if (strip * 16u >= rows) break;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float    cw    = centre * s_wsuma[strip * 16u + r_sub];
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms == strip) {
                    g = acc_f[0][ms][j];
                    u = acc_f[1][ms][j];
                }
            }
            sh.epi.g[r_sub][wave * 16u + l_idx] = sg * (g - cw);
            sh.epi.u[r_sub][wave * 16u + l_idx] = su * (u - cw);
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t r_sub = wave + it * 8u;
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc >= rows) continue;
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, a.rot_out);
            wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, a.rot_out);
            const float    wt    = s_wt[r_loc];
            const uint32_t col4  = lane * 4u;
            const float4   g4    = *reinterpret_cast<const float4*>(&sh.epi.g[r_sub][col4]);
            const float4   u4    = *reinterpret_cast<const float4*>(&sh.epi.u[r_sub][col4]);
            float          gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float          uv[4] = {u4.x, u4.y, u4.z, u4.w};
            uint32_t       o[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = n0 + col4 + i;
                if (os_e != nullptr) {
                    gv[i] *= fitq_sign_at(os_e, gc);
                    uv[i] *= fitq_sign_at(os_e, a.I + gc);
                }
                o[i] = static_cast<uint32_t>(
                    silu ? f2bf_rne((gv[i] / (1.0f + __expf(-gv[i]))) * uv[i] * wt)
                         : fitq_moe_act_bf16(gv[i], uv[i], wt, a.gate_cap, a.up_cap, a.act));
            }
            const uint32_t p = p0 + r_loc;
            if (a.fused != 0u) {
                float v[4] = {bf2f(static_cast<uint16_t>(o[0])), bf2f(static_cast<uint16_t>(o[1])),
                              bf2f(static_cast<uint16_t>(o[2])), bf2f(static_cast<uint16_t>(o[3]))};
                const uint32_t blk = n0 >> 7;
                float* ws_dst      = (num_mid_blks == 1u)
                                         ? (a.mid_wsuma + p)
                                         : (wsuma_part + static_cast<uint64_t>(p) * num_mid_blks + blk);
                pf_quant_block128_noatomic(v, sin_e, blk, lane, a.mid_a8 + static_cast<uint64_t>(p) * a.I,
                                           a.mid_scale_blk + static_cast<uint64_t>(p) * num_mid_blks, ws_dst);
            } else {
                *reinterpret_cast<uint2*>(a.mid_bf16 + static_cast<uint64_t>(p) * a.I + n0 + col4) =
                    make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 4. Grouped MoE `w2`: BM = 64 or 128, BN = 128, BK = 64, 256T (`s_sc` in LDS + 32-row epilogue for BM=128)
// ============================================================================

template <uint32_t BM>
union W2Lds {
    alignas(16) int8_t x[2][BM][kPfBKStride]; // 10,240 B (BM=64) or 20,480 B (BM=128)
    alignas(16) float  epi[32][kPfBN];        // 16,384 B (32-row epilogue: 2 strips for BM=64, 4 for BM=128!)
};

struct PfW2Args {
    const int8_t*          mid_a8;
    const float*           mid_scale_blk_f32;
    const float*           mid_wsuma_f32;
    const int32_t*         src_pair_i32; // unused when !ATOMIC
    const int32_t*         off_i32;
    const uint32_t*        w2_slab;
    const Fitq2ExpertDesc* descs;
    const float*           srow_f32;
    const uint32_t*        osigns_u32;
    void*                  out_ptr;      // uint16_t* y_pair when !ATOMIC, float* dst_f32 when ATOMIC
    const uint32_t*        num_tiles_u32;
    const uint32_t*        tile_desc_u32;
    uint32_t               H, I, rot_out, b_a8, topk, T;
};

template <uint32_t BM, bool ATOMIC>
__global__ __launch_bounds__(256, (BM == 64u) ? 2 : 1)
void k_fitq2_moe_w2_pf(const PfW2Args a) {
    constexpr uint32_t kMT       = BM / 16u;
    constexpr uint32_t kScStride = 5u; // num_blks <= 4 (I <= 512), +1 pad => 0 bank conflicts!
    constexpr uint32_t kEpiRows  = 32u;
    constexpr uint32_t kStrips   = BM / kEpiRows; // 2 strips (BM=64) or 4 strips (BM=128)!

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *a.num_tiles_u32) return;
    const uint32_t td    = a.tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(a.off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(a.off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;
    const uint32_t n0 = blockIdx.x * kPfBN;
    if (n0 >= a.H) return;
    const Fitq2ExpertDesc desc = a.descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows   = min(BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7 (8 N-waves)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    __shared__ W2Lds<BM> sh;
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_sc[BM][kScStride];
    if (tid < BM) s_wsuma[tid] = (tid < rows) ? a.mid_wsuma_f32[p0 + tid] : 0.0f;
    const uint32_t num_blks = a.I / a.b_a8;
    for (uint32_t r_loc = wave; r_loc < BM; r_loc += 8u) {
        if (lane < num_blks) {
            s_sc[r_loc][lane] =
                (r_loc < rows) ? a.mid_scale_blk_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + lane] : 0.0f;
        }
    }

    const uint32_t r_ld0  = tid >> 2;
    const uint32_t c_ld   = (tid & 3u) << 4;
    const int8_t*  x_row0 = (r_ld0 < rows) ? (a.mid_a8 + static_cast<uint64_t>(p0 + r_ld0) * a.I + c_ld) : nullptr;
    const int8_t*  x_row1 =
        (BM == 128u && (r_ld0 + 64u) < rows)
            ? (a.mid_a8 + static_cast<uint64_t>(p0 + r_ld0 + 64u) * a.I + c_ld)
            : nullptr;

    float           acc_f[1][kMT][8];
    const uint32_t* exp_st = a.w2_slab + desc.payload_offset_u32;
    const uint32_t  col_w  = n0 + wave * 16u;

    pf_moe_kloop_any<BM, 1u, kScStride>(x_row0, x_row1, sh.x, s_sc, exp_st, ct, a.H >> 4, a.I >> 4, col_w >> 4, 0u,
                                        col_w < a.H, rows, a.b_a8 >> 4, acc_f);

    const float     centre = fq2_centre_for_ct(ct);
    const float     sr     = a.srow_f32[static_cast<uint64_t>(e) * a.H + col_w + l_idx] * desc.unit;
    const uint32_t* os_e   = (a.rot_out > 1u && a.osigns_u32 != nullptr)
                                 ? a.osigns_u32 + static_cast<uint64_t>(e) * ((a.H + 31u) >> 5)
                                 : nullptr;

    lds_barrier(); // `epi` aliases `x`
    #pragma unroll 1
    for (uint32_t strip = 0u; strip < kStrips; ++strip) {
        const uint32_t strip_r0 = strip * kEpiRows;
        if (strip_r0 >= rows) break;
        constexpr uint32_t kSubM = kEpiRows / 16u; // 1 (BM=64) or 2 (BM=128)
        #pragma unroll
        for (uint32_t sm = 0u; sm < kSubM; ++sm) {
            const uint32_t target_ms = strip * kSubM + sm;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t r_sub = sm * 16u + k_half * 8u + j;
                float          y     = 0.0f;
                #pragma unroll
                for (uint32_t ms = 0u; ms < kMT; ++ms) {
                    if (ms == target_ms) y = acc_f[0][ms][j];
                }
                sh.epi[r_sub][wave * 16u + l_idx] = sr * (y - centre * s_wsuma[strip_r0 + r_sub]);
            }
        }
        lds_barrier();

        constexpr uint32_t kRowsPerWave = kEpiRows / 8u; // 2 (BM=64) or 4 (BM=128)
        #pragma unroll
        for (uint32_t it = 0u; it < kRowsPerWave; ++it) {
            const uint32_t r_sub = wave + it * 8u;
            const uint32_t r_loc = strip_r0 + r_sub;
            if (r_loc >= rows) continue;
            float* row128 = sh.epi[r_sub];
            wave32_hadamard_lds_128_strict(row128, lane, a.rot_out);
            const uint32_t col4 = lane * 4u;
            const uint32_t gc0  = n0 + col4;
            const float4   v4   = *reinterpret_cast<const float4*>(row128 + col4);
            const float    v[4] = {v4.x, v4.y, v4.z, v4.w};
            if constexpr (ATOMIC) {
                const int32_t sp = a.src_pair_i32[p0 + r_loc];
                if (sp < 0) continue;
                const uint32_t tok = static_cast<uint32_t>(sp) / a.topk;
                if (tok >= a.T) continue;
                float* dst = static_cast<float*>(a.out_ptr) + static_cast<uint64_t>(tok) * a.H + gc0;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float t = (os_e != nullptr) ? v[i] * fitq_sign_at(os_e, gc0 + i) : v[i];
                    (void)unsafeAtomicAdd(dst + i, bf2f(f2bf_rne(t)));
                }
            } else {
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float t = (os_e != nullptr) ? v[i] * fitq_sign_at(os_e, gc0 + i) : v[i];
                    o[i]          = static_cast<uint32_t>(f2bf_rne(t));
                }
                uint16_t* dst = static_cast<uint16_t*>(a.out_ptr) + static_cast<uint64_t>(p0 + r_loc) * a.H + gc0;
                *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 5. Startup GPU Dequantization: FITQ 2.0 `[N, K]` -> Un-Rotated Original BF16
// ============================================================================
// Matches `unrotate_matrix_f64` (§7.4):
//   W_orig = diag(sign_out) * H_out * (diag(s_row * eff_unit) * (W_q - centre)) * H_in * diag(sign_in).

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_deq_row_in_f32(const void* __restrict__ w_payload,
                            const float* __restrict__ s_row_f32,
                            const uint32_t* __restrict__ sign_in_u32,
                            float* __restrict__ tmp_f32,
                            uint32_t N,
                            uint32_t K,
                            uint32_t rot_in,
                            float unit) {
    const uint32_t ti = blockIdx.x;
    const uint32_t n0 = ti * 16u;
    const uint32_t k0 = blockIdx.y * 128u;
    if (n0 >= N || k0 >= K) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7 -> 8 K-tiles of 16 across [k0, k0 + 128)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t tj     = blockIdx.y * 8u + wave;

    __shared__ float s_w[16][128];

    const uint32_t c0 = wave * 16u + (k_half << 3);
    if ((tj << 4) < K) {
        uint2 q8;
        if constexpr (IS_PLAIN8) {
            q8 = load_plain8_tile_16x16_wave32(static_cast<const uint8_t*>(w_payload), N, K, n0, tj << 4, lane);
        } else {
            const uint32_t  nt_n   = N >> 4;
            const auto      lmap   = make_fitq2_tile_lane_map<CT>(lane);
            const uint32_t* w_ptr  = static_cast<const uint32_t*>(w_payload) +
                                    (static_cast<uint64_t>(tj) * nt_n + ti) * Fitq2Traits<CT>::kW;
            const uint2     raw    = fetch_tile2_16x16_regs<CT>(w_ptr, lane);
            q8                     = unpack_tile2_16x16_regs<CT>(raw, lmap);
        }
        const float eff_u  = IS_PLAIN8 ? 1.0f : unit;
        const float centre = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
        const float sc     = (n0 + l_idx < N) ? (s_row_f32[n0 + l_idx] * eff_u) : 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            s_w[l_idx][c0 + i]      = sc * (static_cast<float>((q8.x >> (i * 8u)) & 0xFFu) - centre);
            s_w[l_idx][c0 + 4u + i] = sc * (static_cast<float>((q8.y >> (i * 8u)) & 0xFFu) - centre);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s_w[l_idx][c0 + i] = 0.0f;
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t r = wave + it * 8u;
        if (n0 + r >= N) continue;
        if (rot_in > 1u) wave32_hadamard_lds_128_strict(s_w[r], lane, rot_in);
        const uint32_t gc = k0 + lane * 4u;
        if (gc < K) {
            const float4 v4   = *reinterpret_cast<const float4*>(&s_w[r][lane * 4u]);
            float        v[4] = {v4.x, v4.y, v4.z, v4.w};
            if (rot_in > 1u && sign_in_u32 != nullptr) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(sign_in_u32, gc + i);
            }
            float* dst = tmp_f32 + static_cast<uint64_t>(n0 + r) * K + gc;
            if (gc + 4u <= K) {
                *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (gc + i < K) dst[i] = v[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_deq_f32_to_bf16_1d(const float* __restrict__ src_f32, uint16_t* __restrict__ dst_bf16, uint64_t n) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) dst_bf16[i] = f2bf_rne(src_f32[i]);
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_deq_col_out_bf16(const float* __restrict__ tmp_f32,
                              const uint32_t* __restrict__ out_signs_u32,
                              uint16_t* __restrict__ w_orig_bf16,
                              uint32_t N,
                              uint32_t K,
                              uint32_t rot_out) {
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t k0 = blockIdx.y * 16u;
    if (n0 >= N || k0 >= K) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_col[16][129]; // +1 pad => conflict-free

    for (uint32_t idx = tid; idx < 128u * 16u; idx += 256u) {
        const uint32_t r = idx >> 4;
        const uint32_t c = idx & 15u;
        s_col[c][r]      = (n0 + r < N && k0 + c < K) ? tmp_f32[static_cast<uint64_t>(n0 + r) * K + k0 + c] : 0.0f;
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t c = wave + it * 8u;
        if (k0 + c >= K) continue;
        wave32_hadamard_lds_128_strict(s_col[c], lane, rot_out);
        if (out_signs_u32 != nullptr) {
            const uint32_t r0 = lane * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (n0 + r0 + i < N) s_col[c][r0 + i] *= fitq_sign_at(out_signs_u32, n0 + r0 + i);
            }
        }
    }
    lds_barrier();

    for (uint32_t idx = tid; idx < 128u * 16u; idx += 256u) {
        const uint32_t r = idx >> 4;
        const uint32_t c = idx & 15u;
        if (n0 + r < N && k0 + c < K) {
            w_orig_bf16[static_cast<uint64_t>(n0 + r) * K + k0 + c] = f2bf_rne(s_col[c][r]);
        }
    }
}

// ============================================================================
// 6. FP8 E4M3FN Startup Weight Dequant + Row-Wise BF16->FP8 + F32 Outer Scale
// ============================================================================

__device__ __forceinline__ uint8_t pf_f32_to_fp8_e4m3fn(float x) {
    uint32_t      bits = __float_as_uint(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    bits &= 0x7FFFFFFFu;
    if (bits >= 0x43E00000u) return sign | 0x7Eu; // >= 448.0f, Inf, NaN -> max finite 448 (0x7E)
    if (bits < 0x3A800000u)  return sign;         // < 2^-10 -> 0
    const int32_t  exp = static_cast<int32_t>(bits >> 23) - 127;
    const uint32_t man = bits & 0x7FFFFFu;
    if (exp < -6) {
        const int32_t  shift = (-6 - exp) + 20;
        const uint32_t full  = 0x800000u | man;
        const uint32_t q     = full >> shift;
        const uint32_t rem   = full & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1);
        const uint32_t r     = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
        if (r >= 8u) return sign | 0x08u;
        return sign | static_cast<uint8_t>(r);
    }
    const uint32_t q       = man >> 20;
    const uint32_t rem     = man & 0xFFFFFu;
    uint32_t       m_round = q + ((rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ? 1u : 0u);
    int32_t        e_fp8   = exp + 7;
    if (m_round >= 8u) {
        m_round = 0u;
        ++e_fp8;
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && m_round >= 7u)) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((e_fp8 << 3) | m_round);
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_deq_col_out_f32_inplace(float* __restrict__ tmp_f32,
                                     const uint32_t* __restrict__ out_signs_u32,
                                     uint32_t N,
                                     uint32_t K,
                                     uint32_t rot_out) {
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t k0 = blockIdx.y * 16u;
    if (n0 >= N || k0 >= K) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_col[16][129];

    for (uint32_t idx = tid; idx < 128u * 16u; idx += 256u) {
        const uint32_t r = idx >> 4;
        const uint32_t c = idx & 15u;
        s_col[c][r]      = (n0 + r < N && k0 + c < K) ? tmp_f32[static_cast<uint64_t>(n0 + r) * K + k0 + c] : 0.0f;
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t c = wave + it * 8u;
        if (k0 + c >= K) continue;
        wave32_hadamard_lds_128_strict(s_col[c], lane, rot_out);
        if (out_signs_u32 != nullptr) {
            const uint32_t r0 = lane * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (n0 + r0 + i < N) s_col[c][r0 + i] *= fitq_sign_at(out_signs_u32, n0 + r0 + i);
            }
        }
    }
    lds_barrier();

    for (uint32_t idx = tid; idx < 128u * 16u; idx += 256u) {
        const uint32_t r = idx >> 4;
        const uint32_t c = idx & 15u;
        if (n0 + r < N && k0 + c < K) {
            tmp_f32[static_cast<uint64_t>(n0 + r) * K + k0 + c] = s_col[c][r];
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_f32_to_fp8_rowwise(const float* __restrict__ src_f32,
                                uint8_t* __restrict__ dst_fp8,
                                float* __restrict__ scale_out,
                                uint32_t N,
                                uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float*   src  = src_f32 + static_cast<uint64_t>(r) * K;
    uint8_t*       dst  = dst_fp8 + static_cast<uint64_t>(r) * K;

    __shared__ float s_max[8];

    float lmax = 0.0f;
    for (uint32_t c = tid * 4u; c < K; c += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(src + c);
        lmax           = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) s_max[wave] = lmax;
    lds_barrier();
    if (wave == 0u) {
        float w = (lane < 8u) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor(w, off));
        if (lane == 0u) s_max[0] = w;
    }
    lds_barrier();

    const float amax  = s_max[0];
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = 1.0f / scale;
    if (tid == 0u) scale_out[r] = scale;

    for (uint32_t c = tid * 4u; c < K; c += 1024u) {
        const float4   v  = *reinterpret_cast<const float4*>(src + c);
        const uint32_t b0 = pf_f32_to_fp8_e4m3fn(v.x * inv_s);
        const uint32_t b1 = pf_f32_to_fp8_e4m3fn(v.y * inv_s);
        const uint32_t b2 = pf_f32_to_fp8_e4m3fn(v.z * inv_s);
        const uint32_t b3 = pf_f32_to_fp8_e4m3fn(v.w * inv_s);
        *reinterpret_cast<uint32_t*>(dst + c) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Fast 1-pass LDS-cached row-wise BF16->FP8 quantizer (`K <= 4096, K % 8 == 0`: reads HBM ONCE at ~600 GB/s!).
__global__ __launch_bounds__(256, 2)
void k_fitq2_bf16_to_fp8_rowwise_lds(const uint16_t* __restrict__ src_bf16,
                                     uint8_t* __restrict__ dst_fp8,
                                     float* __restrict__ scale_out,
                                     uint32_t M,
                                     uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= M) return;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint16_t* src  = src_bf16 + static_cast<uint64_t>(r) * K;
    uint8_t*        dst  = dst_fp8 + static_cast<uint64_t>(r) * K;

    __shared__ uint16_t s_row[4096];
    __shared__ float    s_max[8];

    float lmax = 0.0f;
    for (uint32_t c = tid * 8u; c < K; c += 2048u) {
        const uint4 v4                            = *reinterpret_cast<const uint4*>(src + c);
        *reinterpret_cast<uint4*>(s_row + c)      = v4;
        const float f0 = bf2f(static_cast<uint16_t>(v4.x & 0xFFFFu));
        const float f1 = bf2f(static_cast<uint16_t>(v4.x >> 16));
        const float f2 = bf2f(static_cast<uint16_t>(v4.y & 0xFFFFu));
        const float f3 = bf2f(static_cast<uint16_t>(v4.y >> 16));
        const float f4 = bf2f(static_cast<uint16_t>(v4.z & 0xFFFFu));
        const float f5 = bf2f(static_cast<uint16_t>(v4.z >> 16));
        const float f6 = bf2f(static_cast<uint16_t>(v4.w & 0xFFFFu));
        const float f7 = bf2f(static_cast<uint16_t>(v4.w >> 16));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                                 fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) s_max[wave] = lmax;
    lds_barrier();
    if (wave == 0u) {
        float w = (lane < 8u) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor(w, off));
        if (lane == 0u) s_max[0] = w;
    }
    lds_barrier();

    const float amax  = s_max[0];
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = 1.0f / scale;
    if (tid == 0u) scale_out[r] = scale;

    for (uint32_t c = tid * 8u; c < K; c += 2048u) {
        const uint4    v4 = *reinterpret_cast<const uint4*>(s_row + c);
        const uint32_t p0 = static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.x & 0xFFFFu)) * inv_s)) |
                            (static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.x >> 16)) * inv_s)) << 8) |
                            (static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.y & 0xFFFFu)) * inv_s)) << 16) |
                            (static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.y >> 16)) * inv_s)) << 24);
        const uint32_t p1 = static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.z & 0xFFFFu)) * inv_s)) |
                            (static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.z >> 16)) * inv_s)) << 8) |
                            (static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.w & 0xFFFFu)) * inv_s)) << 16) |
                            (static_cast<uint32_t>(pf_f32_to_fp8_e4m3fn(bf2f(static_cast<uint16_t>(v4.w >> 16)) * inv_s)) << 24);
        *reinterpret_cast<uint2*>(dst + c) = make_uint2(p0, p1);
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_bf16_to_fp8_rowwise_2pass(const uint16_t* __restrict__ src_bf16,
                                       uint8_t* __restrict__ dst_fp8,
                                       float* __restrict__ scale_out,
                                       uint32_t M,
                                       uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= M) return;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint16_t* src  = src_bf16 + static_cast<uint64_t>(r) * K;
    uint8_t*        dst  = dst_fp8 + static_cast<uint64_t>(r) * K;

    __shared__ float s_max[8];
    float            lmax = 0.0f;
    for (uint32_t c = tid; c < K; c += 256u) lmax = fmaxf(lmax, fabsf(bf2f(src[c])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) s_max[wave] = lmax;
    lds_barrier();
    if (wave == 0u) {
        float w = (lane < 8u) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor(w, off));
        if (lane == 0u) s_max[0] = w;
    }
    lds_barrier();

    const float amax  = s_max[0];
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = 1.0f / scale;
    if (tid == 0u) scale_out[r] = scale;
    for (uint32_t c = tid; c < K; c += 256u) dst[c] = pf_f32_to_fp8_e4m3fn(bf2f(src[c]) * inv_s);
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_scale_f32_outer_inplace(float* __restrict__ y_f32,
                                     const float* __restrict__ a_scale,
                                     const float* __restrict__ w_scale,
                                     uint32_t M,
                                     uint32_t N) {
    const uint32_t n4 = N >> 2;
    const uint64_t i  = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const uint64_t tot = static_cast<uint64_t>(M) * n4;
    if (i >= tot) return;
    const uint32_t m  = static_cast<uint32_t>(i / n4);
    const uint32_t c4 = static_cast<uint32_t>(i - static_cast<uint64_t>(m) * n4);
    const float    as = a_scale[m];
    const float4   ws = reinterpret_cast<const float4*>(w_scale)[c4];
    float4*        yp = reinterpret_cast<float4*>(y_f32 + static_cast<uint64_t>(m) * N) + c4;
    float4         v  = *yp;
    v.x *= as * ws.x;
    v.y *= as * ws.y;
    v.z *= as * ws.z;
    v.w *= as * ws.w;
    *yp = v;
}

// ============================================================================
// Host helpers
// ============================================================================

bool pf_env_opt_in(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool pf_rot_ok(uint32_t r) noexcept { return r >= 1u && r <= 128u && (r & (r - 1u)) == 0u; }

bool pf_aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }

bool pf_a8_ok(uint32_t K, uint32_t b_a8) noexcept {
    return K >= 64u && (K & 63u) == 0u && b_a8 >= 64u && (b_a8 & 63u) == 0u && (K % b_a8) == 0u;
}

} // namespace

// ============================================================================
// Public launchers
// ============================================================================

void set_fitq2_dense_pf_w2_min_blocks(uint32_t min_blocks) noexcept {
    g_dense_pf_min_blocks.store(min_blocks, std::memory_order_relaxed);
}

bool launch_fitq2_dequant_orig_bf16(void* stream,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    const void* sign_in_u32,
                                    const void* out_signs_u32,
                                    void* tmp_f32,
                                    void* w_orig_bf16_out,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rot_in,
                                    uint32_t rot_out,
                                    float unit,
                                    FitqStorageKind kind,
                                    Fitq2CodeType code) {
    const bool p8     = kind == FitqStorageKind::Plain8;
    const bool packed = kind == FitqStorageKind::Packed;
    if (!(p8 || packed) || w_payload == nullptr || s_row_f32 == nullptr || tmp_f32 == nullptr ||
        w_orig_bf16_out == nullptr) {
        return false;
    }
    if (N == 0u || K == 0u || (N & 15u) != 0u || (K & 15u) != 0u) return false;
    if (!pf_rot_ok(rot_in) || !pf_rot_ok(rot_out) || (K % rot_in) != 0u || (N % rot_out) != 0u) return false;
    if (rot_in > 1u && sign_in_u32 == nullptr) return false;
    if (rot_out > 1u && out_signs_u32 == nullptr) return false;
    if (packed && static_cast<uint32_t>(code) > 14u) return false;

    auto           s   = static_cast<hipStream_t>(stream);
    const dim3     g1(N >> 4, (K + 127u) >> 7);
    auto           run1 = [&]<int CT, bool P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_deq_row_in_f32<CT, P8>), g1, dim3(256), 0, s, w_payload,
                           static_cast<const float*>(s_row_f32), static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<float*>(tmp_f32), N, K, rot_in, unit);
    };
    if (p8) {
        run1.template operator()<0, true>();
    } else {
        switch (static_cast<uint32_t>(code)) {
            case 0u:  run1.template operator()<0, false>(); break;
            case 1u:  run1.template operator()<1, false>(); break;
            case 2u:  run1.template operator()<2, false>(); break;
            case 3u:  run1.template operator()<3, false>(); break;
            case 4u:  run1.template operator()<4, false>(); break;
            case 5u:  run1.template operator()<5, false>(); break;
            case 6u:  run1.template operator()<6, false>(); break;
            case 7u:  run1.template operator()<7, false>(); break;
            case 8u:  run1.template operator()<8, false>(); break;
            case 9u:  run1.template operator()<9, false>(); break;
            case 10u: run1.template operator()<10, false>(); break;
            case 11u: run1.template operator()<11, false>(); break;
            case 12u: run1.template operator()<12, false>(); break;
            case 13u: run1.template operator()<13, false>(); break;
            case 14u: run1.template operator()<14, false>(); break;
            default:  return false;
        }
    }

    if (rot_out <= 1u) {
        const uint64_t total = static_cast<uint64_t>(N) * K;
        const uint32_t gx    = static_cast<uint32_t>((total + 255ULL) >> 8);
        hipLaunchKernelGGL(k_fitq2_deq_f32_to_bf16_1d, dim3(gx), dim3(256), 0, s, static_cast<const float*>(tmp_f32),
                           static_cast<uint16_t*>(w_orig_bf16_out), total);
    } else {
        const dim3 g2((N + 127u) >> 7, (K + 15u) >> 4);
        hipLaunchKernelGGL(k_fitq2_deq_col_out_bf16, g2, dim3(256), 0, s, static_cast<const float*>(tmp_f32),
                           static_cast<const uint32_t*>(out_signs_u32), static_cast<uint16_t*>(w_orig_bf16_out), N, K,
                           rot_out);
    }
    return true;
}

bool launch_fitq2_dequant_orig_fp8(void* stream,
                                   const void* w_payload,
                                   const void* s_row_f32,
                                   const void* sign_in_u32,
                                   const void* out_signs_u32,
                                   void* tmp_f32,
                                   void* w_orig_fp8_out,
                                   void* w_scale_f32_out,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t rot_in,
                                   uint32_t rot_out,
                                   float unit,
                                   FitqStorageKind kind,
                                   Fitq2CodeType code) {
    const bool p8     = kind == FitqStorageKind::Plain8;
    const bool packed = kind == FitqStorageKind::Packed;
    if (!(p8 || packed) || w_payload == nullptr || s_row_f32 == nullptr || tmp_f32 == nullptr ||
        w_orig_fp8_out == nullptr || w_scale_f32_out == nullptr) {
        return false;
    }
    if (N == 0u || K == 0u || (N & 15u) != 0u || (K & 15u) != 0u) return false;
    if (!pf_rot_ok(rot_in) || !pf_rot_ok(rot_out) || (K % rot_in) != 0u || (N % rot_out) != 0u) return false;
    if (rot_in > 1u && sign_in_u32 == nullptr) return false;
    if (rot_out > 1u && out_signs_u32 == nullptr) return false;
    if (packed && static_cast<uint32_t>(code) > 14u) return false;

    auto       s    = static_cast<hipStream_t>(stream);
    const dim3 g1(N >> 4, (K + 127u) >> 7);
    auto       run1 = [&]<int CT, bool P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_deq_row_in_f32<CT, P8>), g1, dim3(256), 0, s, w_payload,
                           static_cast<const float*>(s_row_f32), static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<float*>(tmp_f32), N, K, rot_in, unit);
    };
    if (p8) {
        run1.template operator()<0, true>();
    } else {
        switch (static_cast<uint32_t>(code)) {
            case 0u:  run1.template operator()<0, false>(); break;
            case 1u:  run1.template operator()<1, false>(); break;
            case 2u:  run1.template operator()<2, false>(); break;
            case 3u:  run1.template operator()<3, false>(); break;
            case 4u:  run1.template operator()<4, false>(); break;
            case 5u:  run1.template operator()<5, false>(); break;
            case 6u:  run1.template operator()<6, false>(); break;
            case 7u:  run1.template operator()<7, false>(); break;
            case 8u:  run1.template operator()<8, false>(); break;
            case 9u:  run1.template operator()<9, false>(); break;
            case 10u: run1.template operator()<10, false>(); break;
            case 11u: run1.template operator()<11, false>(); break;
            case 12u: run1.template operator()<12, false>(); break;
            case 13u: run1.template operator()<13, false>(); break;
            case 14u: run1.template operator()<14, false>(); break;
            default:  return false;
        }
    }

    if (rot_out > 1u) {
        const dim3 g2((N + 127u) >> 7, (K + 15u) >> 4);
        hipLaunchKernelGGL(k_fitq2_deq_col_out_f32_inplace, g2, dim3(256), 0, s, static_cast<float*>(tmp_f32),
                           static_cast<const uint32_t*>(out_signs_u32), N, K, rot_out);
    }

    hipLaunchKernelGGL(k_fitq2_f32_to_fp8_rowwise, dim3(N), dim3(256), 0, s, static_cast<const float*>(tmp_f32),
                       static_cast<uint8_t*>(w_orig_fp8_out), static_cast<float*>(w_scale_f32_out), N, K);
    return true;
}

void launch_fitq2_bf16_to_fp8_rowwise(void* stream,
                                      const void* x_bf16,
                                      void* x_fp8_out,
                                      void* a_scale_f32_out,
                                      uint32_t M,
                                      uint32_t K) {
    if (M == 0u || K == 0u) return;
    auto           s  = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall(M, 1u, 256u);
    if (K <= 4096u && (K & 7u) == 0u && pf_aligned(x_bf16, 16u) && pf_aligned(x_fp8_out, 8u)) {
        hipLaunchKernelGGL(k_fitq2_bf16_to_fp8_rowwise_lds, dim3(gx), dim3(256), 0, s,
                           static_cast<const uint16_t*>(x_bf16), static_cast<uint8_t*>(x_fp8_out),
                           static_cast<float*>(a_scale_f32_out), M, K);
    } else {
        hipLaunchKernelGGL(k_fitq2_bf16_to_fp8_rowwise_2pass, dim3(gx), dim3(256), 0, s,
                           static_cast<const uint16_t*>(x_bf16), static_cast<uint8_t*>(x_fp8_out),
                           static_cast<float*>(a_scale_f32_out), M, K);
    }
}

void launch_fitq2_scale_f32_outer_inplace(void* stream,
                                          void* y_f32,
                                          const void* a_scale_f32,
                                          const void* w_scale_f32,
                                          uint32_t M,
                                          uint32_t N) {
    if (M == 0u || N == 0u || (N & 3u) != 0u) return;
    auto           s   = static_cast<hipStream_t>(stream);
    const uint64_t tot = static_cast<uint64_t>(M) * (N >> 2);
    const uint32_t gx  = avoid_2048_wave_stall(static_cast<uint32_t>((tot + 255ULL) >> 8), 1u, 256u);
    hipLaunchKernelGGL(k_fitq2_scale_f32_outer_inplace, dim3(gx), dim3(256), 0, s, static_cast<float*>(y_f32),
                       static_cast<const float*>(a_scale_f32), static_cast<const float*>(w_scale_f32), M, N);
}

bool launch_fitq2_dense_pf_w2(void* stream,
                              const void* a_i8,
                              const void* scale_blk_f32,
                              const void* wsuma_f32,
                              const void* w_payload,
                              const void* s_row_f32,
                              const void* out_signs_u32,
                              void* y_out,
                              const Fitq2DenseParams& p) {
    // Opt-in only (production uses `W_orig_bf16 + hipBLASLt` or `fitq2_wmma` `BM=128`); test hook overrides.
    const uint32_t ovr_gate = g_dense_pf_min_blocks.load(std::memory_order_relaxed);
    if (ovr_gate == 0u && !pf_env_opt_in("MAGNETO_FITQ2_DENSE_PF_W2")) return false;
    const bool p8     = p.kind == FitqStorageKind::Plain8;
    const bool packed = p.kind == FitqStorageKind::Packed;
    if (!(p8 || packed) || p.M < 65u || p.N < 128u || p.K == 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(p.K, p.a8_block_size);
    if (!pf_a8_ok(p.K, b_a8)) return false;
    if (packed && ((p.N & 15u) != 0u || static_cast<uint32_t>(p.code) > 14u)) return false;
    if (!pf_rot_ok(p.rot_out) || (p.N % p.rot_out) != 0u || (p.rot_out > 1u && out_signs_u32 == nullptr)) return false;
    if (!pf_aligned(a_i8, 16u) || !pf_aligned(w_payload, p8 ? 16u : 4u)) return false;

    static const uint32_t bm_env = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ2_DENSE_PF_BM");
        if (v != nullptr) {
            if (std::strcmp(v, "64") == 0)  return 64u;
            if (std::strcmp(v, "128") == 0) return 128u;
        }
        return 0u; // auto: Plain8 -> 128 (2 WGs/CU), Packed -> 64 (4 WGs/CU)
    }();
    const uint32_t nbk    = (p.N + kPfBN - 1u) / kPfBN;
    const uint32_t mbk128 = (p.M + 127u) / 128u;
    const bool     use128 = p8 && (bm_env != 64u) && (p.M >= 128u) && (static_cast<uint64_t>(nbk) * mbk128 >= 64u);
    const uint32_t bm     = use128 ? 128u : 64u;
    const uint32_t mbk    = (p.M + bm - 1u) / bm;
    const uint32_t ovr    = g_dense_pf_min_blocks.load(std::memory_order_relaxed);
    if (static_cast<uint64_t>(nbk) * mbk < (ovr != 0u ? ovr : 16u)) return false;

    auto           s      = static_cast<hipStream_t>(stream);
    const uint32_t gx     = avoid_2048_wave_stall(nbk * mbk, 1u, 256u);
    const uint32_t swz_gm = (mbk < 2u || nbk < 2u) ? 0u : ((mbk < 8u) ? mbk : 8u);

    auto run_bm = [&]<int CT, bool P8, uint32_t BM>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_pf_w2<CT, P8, BM>), dim3(gx), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8), static_cast<const float*>(scale_blk_f32),
                           static_cast<const float*>(wsuma_f32), w_payload, static_cast<const float*>(s_row_f32),
                           static_cast<const uint32_t*>(out_signs_u32), y_out, p.M, p.N, p.K, p.rot_out, b_a8, p.unit,
                           p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n, swz_gm);
    };
    if (p8) {
        if (use128) run_bm.template operator()<0, true, 128u>();
        else        run_bm.template operator()<0, true, 64u>();
        return true;
    }
    auto run = [&]<int CT>() { run_bm.template operator()<CT, false, 64u>(); };
    switch (static_cast<uint32_t>(p.code)) {
        case 0u:  run.template operator()<0>(); break;
        case 1u:  run.template operator()<1>(); break;
        case 2u:  run.template operator()<2>(); break;
        case 3u:  run.template operator()<3>(); break;
        case 4u:  run.template operator()<4>(); break;
        case 5u:  run.template operator()<5>(); break;
        case 6u:  run.template operator()<6>(); break;
        case 7u:  run.template operator()<7>(); break;
        case 8u:  run.template operator()<8>(); break;
        case 9u:  run.template operator()<9>(); break;
        case 10u: run.template operator()<10>(); break;
        case 11u: run.template operator()<11>(); break;
        case 12u: run.template operator()<12>(); break;
        case 13u: run.template operator()<13>(); break;
        case 14u: run.template operator()<14>(); break;
        default:  return false;
    }
    return true;
}

bool launch_fitq2_moe_w13_pf_fast(void* stream,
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
    if (!pf_env_opt_in("MAGNETO_FITQ2_MOE_PF_FAST")) return false;
    const uint32_t H = p.hidden_size, I = p.inter_size, E = p.num_experts;
    if (P == 0u || T < 65u || E == 0u || E > 65535u || p.topk == 0u || tile_ws == nullptr || src_pair_i32 == nullptr ||
        mid_bf16_tmp == nullptr) {
        return false;
    }
    const uint32_t b_a8 = fitq2_eff_a8_block(H, p.a8_block_size);
    if ((H & 127u) != 0u || I == 0u || (I & 127u) != 0u || !pf_a8_ok(H, b_a8) || (H / b_a8) > 16u || !pf_rot_ok(p.rot_out)) return false;
    if (!pf_aligned(a_i8, 16u) || (w2_rot_in > 1u && w2_sign_in_u32 == nullptr)) return false;

    auto           s      = static_cast<hipStream_t>(stream);
    const bool     fused  = (I <= 512u) && (w2_rot_in == 1u || w2_rot_in == 128u) &&
                       fitq2_eff_a8_block(I, p.a8_block_size) == 128u && pf_aligned(mid_bf16_tmp, 4u);
    constexpr uint32_t bm = 64u;
    const uint32_t gx     = I / kPfBN;
    const uint32_t bound  = P / bm + E;
    const uint32_t max_t  = (P < bound) ? P : bound;
    const uint32_t gy     = pf_avoid_2048_stall_gy(gx, max_t, 256u);
    auto*          ntiles = static_cast<uint32_t*>(tile_ws);
    auto*          tdesc  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);

    hipLaunchKernelGGL(k_fitq2_pf_build_tiles, dim3(1), dim3(256), 0, s,
                       static_cast<const int32_t*>(exp_off_i32), tdesc, ntiles, E, bm);

    PfW13Args a{};
    a.a_i8           = static_cast<const int8_t*>(a_i8);
    a.scale_blk_f32  = static_cast<const float*>(scale_blk_f32);
    a.wsuma_f32      = static_cast<const float*>(wsuma_f32);
    a.wts_f32        = static_cast<const float*>(wts_f32);
    a.src_pair_i32   = static_cast<const int32_t*>(src_pair_i32);
    a.off_i32        = static_cast<const int32_t*>(exp_off_i32);
    a.w13_slab       = static_cast<const uint32_t*>(w13_streams);
    a.descs          = w13_desc;
    a.srow_f32       = static_cast<const float*>(w13_srow_f32);
    a.osigns_u32     = static_cast<const uint32_t*>(w13_osigns_u32);
    a.w2_sign_in_u32 = (fused && w2_rot_in == 128u) ? static_cast<const uint32_t*>(w2_sign_in_u32) : nullptr;
    a.mid_bf16       = static_cast<uint16_t*>(mid_bf16_tmp);
    a.mid_a8         = static_cast<int8_t*>(mid_a8_out);
    a.mid_scale_blk  = static_cast<float*>(mid_scale_blk_out);
    a.mid_wsuma      = static_cast<float*>(mid_wsuma_out);
    a.num_tiles_u32  = ntiles;
    a.tile_desc_u32  = tdesc;
    a.topk           = p.topk;
    a.H              = H;
    a.I              = I;
    a.rot_out        = p.rot_out;
    a.b_a8           = b_a8;
    a.gate_cap       = p.gate_cap;
    a.up_cap         = p.up_cap;
    a.act            = static_cast<uint32_t>(p.activation);
    a.fused          = fused ? 1u : 0u;

    hipLaunchKernelGGL(k_fitq2_moe_w13_pf, dim3(gx, gy), dim3(256), 0, s, a);

    if (fused) {
        const uint32_t num_mid_blks = I >> 7;
        if (num_mid_blks > 1u) {
            const uint32_t gx_s = (P + 255u) >> 8;
            hipLaunchKernelGGL(k_fitq2_pf_sum_wsuma, dim3(gx_s), dim3(256), 0, s,
                               static_cast<const float*>(mid_bf16_tmp), static_cast<float*>(mid_wsuma_out),
                               P, num_mid_blks);
        }
    } else {
        fitq2_dev::launch_fitq2_rotate_quant_a8_b128_expert(stream, mid_bf16_tmp, exp_off_i32, true, E,
                                                            w2_sign_in_u32, mid_a8_out, mid_scale_blk_out,
                                                            mid_wsuma_out, P, I, w2_rot_in, p.a8_block_size);
    }
    return true;
}

bool launch_fitq2_moe_w2_pf_fast(void* stream,
                                 const void* mid_a8,
                                 const void* mid_scale_blk_f32,
                                 const void* mid_wsuma_f32,
                                 const void* exp_off_i32,
                                 const void* w2_streams,
                                 const Fitq2ExpertDesc* w2_desc,
                                 const void* w2_srow_f32,
                                 const void* w2_osigns_u32,
                                 void* tile_ws,
                                 void* y_pair_bf16,
                                 uint32_t P,
                                 uint32_t T,
                                 const Fitq2MoeParams& p) {
    if (!pf_env_opt_in("MAGNETO_FITQ2_MOE_PF_FAST")) return false;
    const uint32_t H = p.hidden_size, I = p.inter_size, E = p.num_experts;
    if (P == 0u || T < 65u || E == 0u || E > 65535u || p.topk == 0u || tile_ws == nullptr || y_pair_bf16 == nullptr) {
        return false;
    }
    const uint32_t b_a8 = fitq2_eff_a8_block(I, p.a8_block_size);
    if (H == 0u || (H & 127u) != 0u || !pf_a8_ok(I, b_a8) || (I / b_a8) > 4u || !pf_rot_ok(p.rot_out)) return false;
    if (!pf_aligned(mid_a8, 16u) || (p.rot_out > 1u && w2_osigns_u32 == nullptr)) return false;

    static const uint32_t w2_bm_env = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_W2_PF_BM");
        if (v != nullptr) {
            if (std::strcmp(v, "64") == 0)  return 64u;
            if (std::strcmp(v, "128") == 0) return 128u;
        }
        return 0u; // auto: BM=128 when P >= 64 * E (avg >= 64 rows/expert), else BM=64
    }();
    const bool     use128 = (w2_bm_env == 128u) || (w2_bm_env == 0u && static_cast<uint64_t>(P) >= 64ULL * E);
    const uint32_t bm     = use128 ? 128u : 64u;
    auto           s      = static_cast<hipStream_t>(stream);
    const uint32_t gx     = H / kPfBN;
    const uint32_t bound  = P / bm + E;
    const uint32_t max_t  = (P < bound) ? P : bound;
    const uint32_t gy     = pf_avoid_2048_stall_gy(gx, max_t, 256u);
    auto*          ntiles = static_cast<uint32_t*>(tile_ws);
    auto*          tdesc  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);

    // Rebuild tiles whenever BM=128 (w13 built a BM=64 list) or caller didn't set reuse_tiles.
    if (use128 || !p.reuse_tiles) {
        hipLaunchKernelGGL(k_fitq2_pf_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(exp_off_i32), tdesc, ntiles, E, bm);
    }

    PfW2Args a{};
    a.mid_a8            = static_cast<const int8_t*>(mid_a8);
    a.mid_scale_blk_f32 = static_cast<const float*>(mid_scale_blk_f32);
    a.mid_wsuma_f32     = static_cast<const float*>(mid_wsuma_f32);
    a.src_pair_i32      = nullptr;
    a.off_i32           = static_cast<const int32_t*>(exp_off_i32);
    a.w2_slab           = static_cast<const uint32_t*>(w2_streams);
    a.descs             = w2_desc;
    a.srow_f32          = static_cast<const float*>(w2_srow_f32);
    a.osigns_u32        = static_cast<const uint32_t*>(w2_osigns_u32);
    a.out_ptr           = y_pair_bf16;
    a.num_tiles_u32     = ntiles;
    a.tile_desc_u32     = tdesc;
    a.H                 = H;
    a.I                 = I;
    a.rot_out           = p.rot_out;
    a.b_a8              = b_a8;
    a.topk              = p.topk;
    a.T                 = T;

    if (use128) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_pf<128u, false>), dim3(gx, gy), dim3(256), 0, s, a);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_pf<64u, false>), dim3(gx, gy), dim3(256), 0, s, a);
    }
    return true;
}

bool launch_fitq2_moe_w2_pf_atomic_fast(void* stream,
                                        const void* mid_a8,
                                        const void* mid_scale_blk_f32,
                                        const void* mid_wsuma_f32,
                                        const void* src_pair_i32,
                                        const void* exp_off_i32,
                                        const void* w2_streams,
                                        const Fitq2ExpertDesc* w2_desc,
                                        const void* w2_srow_f32,
                                        const void* w2_osigns_u32,
                                        void* tile_ws,
                                        void* dst_f32,
                                        uint32_t P,
                                        uint32_t T,
                                        const Fitq2MoeParams& p,
                                        bool dst_pre_seeded) {
    if (!pf_env_opt_in("MAGNETO_FITQ2_MOE_PF_FAST")) return false;
    const uint32_t H = p.hidden_size, I = p.inter_size, E = p.num_experts;
    if (P == 0u || T < 65u || E == 0u || E > 65535u || p.topk == 0u || tile_ws == nullptr || src_pair_i32 == nullptr ||
        dst_f32 == nullptr) {
        return false;
    }
    const uint32_t b_a8 = fitq2_eff_a8_block(I, p.a8_block_size);
    if (H == 0u || (H & 127u) != 0u || !pf_a8_ok(I, b_a8) || (I / b_a8) > 4u || !pf_rot_ok(p.rot_out)) return false;
    if (!pf_aligned(mid_a8, 16u) || (p.rot_out > 1u && w2_osigns_u32 == nullptr)) return false;

    auto           s      = static_cast<hipStream_t>(stream);
    constexpr uint32_t bm = 64u;
    const uint32_t gx     = H / kPfBN;
    const uint32_t bound  = P / bm + E;
    const uint32_t max_t  = (P < bound) ? P : bound;
    const uint32_t gy     = pf_avoid_2048_stall_gy(gx, max_t, 256u);
    auto*          ntiles = static_cast<uint32_t*>(tile_ws);
    auto*          tdesc  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);

    if (!dst_pre_seeded) (void)hipMemsetAsync(dst_f32, 0, static_cast<size_t>(T) * H * sizeof(float), s);
    hipLaunchKernelGGL(k_fitq2_pf_build_tiles, dim3(1), dim3(256), 0, s,
                       static_cast<const int32_t*>(exp_off_i32), tdesc, ntiles, E, bm);

    PfW2Args a{};
    a.mid_a8            = static_cast<const int8_t*>(mid_a8);
    a.mid_scale_blk_f32 = static_cast<const float*>(mid_scale_blk_f32);
    a.mid_wsuma_f32     = static_cast<const float*>(mid_wsuma_f32);
    a.src_pair_i32      = static_cast<const int32_t*>(src_pair_i32);
    a.off_i32           = static_cast<const int32_t*>(exp_off_i32);
    a.w2_slab           = static_cast<const uint32_t*>(w2_streams);
    a.descs             = w2_desc;
    a.srow_f32          = static_cast<const float*>(w2_srow_f32);
    a.osigns_u32        = static_cast<const uint32_t*>(w2_osigns_u32);
    a.out_ptr           = dst_f32;
    a.num_tiles_u32     = ntiles;
    a.tile_desc_u32     = tdesc;
    a.H                 = H;
    a.I                 = I;
    a.rot_out           = p.rot_out;
    a.b_a8              = b_a8;
    a.topk              = p.topk;
    a.T                 = T;

    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_pf<64u, true>), dim3(gx, gy), dim3(256), 0, s, a);
    return true;
}

} // namespace magneto::kernels
