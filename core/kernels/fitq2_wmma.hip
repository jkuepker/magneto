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
//   - Strict VGPR budget (`<= 64` acc VGPRs per wave at `__launch_bounds__(256, 2)`) and per-code template
//     specialization -> `PRIV=0, VSP=0, SSP=0` across 100% of compiled kernels.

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
// 2. Dense INT8 WMMA GEMM (`1x8` Wave Layout, `BM = 16` or `64`, `BN = 128`, `BK = 64`)
// ============================================================================
// Each wave owns 16 output cols and `M_TILES = BM / 16` M-tiles (`1` or `4`):
//   - `BM = 16`: `acc_blk[1]` (8) + `acc_f32[1][8]` (8) = 16 acc VGPRs -> `PRIV=0`
//   - `BM = 64`: `acc_blk[4]` (32) + `acc_f32[4][8]` (32) = 64 acc VGPRs -> `PRIV=0`

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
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
                           uint32_t split_n) {
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t BK        = 64u;
    constexpr uint32_t BK_STRIDE = BK + 16u; // 80 B/row -> bank-conflict-free LDS
    constexpr uint32_t M_TILES   = BM / 16u;
    constexpr float    kCentre   = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;

    const uint32_t nbk = (N + BN - 1u) / BN;
    const uint32_t mbk = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    if (pid >= nbk * mbk) return;

    const uint32_t m_blk = pid / nbk;
    const uint32_t n_blk = pid - m_blk * nbk;
    const uint32_t m0    = m_blk * BM;
    const uint32_t n0    = n_blk * BN;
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

    if (tid < BM) {
        s_wsuma[tid] = (tid < rows) ? wsuma_f32[m0 + tid] : 0.0f;
    }

    v8i32 acc_blk[M_TILES];
    float acc_f32[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc_f32[ms][j] = 0.0f;
    }

    const uint32_t nt_n          = N >> 4;
    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t row_w         = n0 + wave * 16u;
    const uint32_t ti            = row_w >> 4;

    [[maybe_unused]] const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);

    constexpr uint32_t kTotalVecs = (BM * BK) / 16u; // 64 (BM=16) or 256 (BM=64)
    auto load_x_to_lds = [&](uint32_t buf_idx, uint32_t k_off) {
        if constexpr (kTotalVecs <= 256u) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (r_loc < rows && (k_off + c_loc) < K) {
                    val = *reinterpret_cast<const uint4*>(
                        a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
                }
                *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
            }
        }
    };

    uint32_t buf = 0u;
    load_x_to_lds(0u, 0u);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next_val = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            const uint32_t k_off = (kc + 1u) * BK;
            if (r_loc < rows && (k_off + c_loc) < K) {
                x_next_val = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
        }

        const uint32_t sub_lim = min(4u, (K - k_base) >> 4);
        const uint32_t tj0     = k_base >> 4;

        [[maybe_unused]] uint2 w_cur = make_uint2(0u, 0u);
        if constexpr (!IS_PLAIN8) {
            if (row_w < N && sub_lim > 0u) {
                w_cur = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj0), lane);
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t tj        = tj0 + ks;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            [[maybe_unused]] uint2 w_nxt = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim && row_w < N) {
                    w_nxt = fetch_tile2_16x16_regs<CT>(
                        tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                }
            }

            uint2 b_frag = make_uint2(0u, 0u);
            if constexpr (IS_PLAIN8) {
                b_frag = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
            } else if (row_w < N) {
                b_frag = unpack_tile2_16x16_regs<CT>(w_cur, lmap);
                w_cur  = w_nxt;
            }

            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                acc_blk[ms]        = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
            }

            --blk_rem;
            if (blk_rem == 0u) {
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
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
        }

        if (has_next) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[next_buf][r_loc][c_loc]) = x_next_val;
            }
            lds_barrier();
            buf = next_buf;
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
    const uint32_t nbk = (p.N + 127u) / 128u;
    if (p.M <= 16u) {
        constexpr uint32_t kBM = 16u;
        const uint32_t mbk     = (p.M + kBM - 1u) / kBM;
        const uint32_t gx      = avoid_2048_wave_stall(nbk * mbk, 1u, 256u);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_a8_wmma<CT, IS_PLAIN8, kBM>),
                           dim3(gx), dim3(256), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32, y_out,
                           p.M, p.N, p.K, p.rot_out, b_a8, p.unit,
                           p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n);
    } else {
        constexpr uint32_t kBM = 64u;
        const uint32_t mbk     = (p.M + kBM - 1u) / kBM;
        const uint32_t gx      = avoid_2048_wave_stall(nbk * mbk, 1u, 256u);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_a8_wmma<CT, IS_PLAIN8, kBM>),
                           dim3(gx), dim3(256), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32, y_out,
                           p.M, p.N, p.K, p.rot_out, b_a8, p.unit,
                           p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n);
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
// 4. Heterogeneous Grouped MoE WMMA `w13` (`BM = 16` or `32`, 1x8 Waves, PRIV=0)
// ============================================================================
// `BM = 16` -> `M_TILES = 1` (32 acc VGPRs for gate+up); `BM = 32` -> `M_TILES = 2` (64 acc VGPRs).
// Templated per `CT in 0..14` with 1-instruction uniform early exit -> `PRIV=0` across all 15 codes!

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_het_a8_wmma_tiled(const int8_t* __restrict__ a_sorted_i8,
                                       const float* __restrict__ scale_blk_sorted_f32,
                                       const float* __restrict__ wsuma_sorted_f32,
                                       const float* __restrict__ wts_sorted_f32,
                                       const int32_t* __restrict__ off_i32,
                                       const uint32_t* __restrict__ w13_slab,
                                       const Fitq2ExpertDesc* __restrict__ descs,
                                       const float* __restrict__ w13_srow_f32,
                                       const uint32_t* __restrict__ w13_osigns_u32,
                                       uint16_t* __restrict__ mid_bf16_out,
                                       const uint32_t* __restrict__ num_tiles_u32,
                                       const uint32_t* __restrict__ tile_desc_u32,
                                       uint32_t H,
                                       uint32_t I,
                                       uint32_t rot_out,
                                       uint32_t b_a8,
                                       float gate_cap,
                                       float up_cap,
                                       uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BN        = 128u;
    constexpr uint32_t BK        = 64u;
    constexpr uint32_t BK_STRIDE = BK + 16u;
    constexpr uint32_t M_TILES   = BM / 16u;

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
    __shared__ float     s_wsuma[BM];
    __shared__ float     s_wt[BM];

    if (tid < BM) {
        if (tid < rows) {
            s_wsuma[tid] = wsuma_sorted_f32[p0 + tid];
            s_wt[tid]    = wts_sorted_f32[p0 + tid];
        } else {
            s_wsuma[tid] = 0.0f;
            s_wt[tid]    = 0.0f;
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

    const uint32_t  nt_n          = N2 >> 4;
    const uint32_t  num_blks      = H / b_a8;
    const uint32_t  tiles_per_blk = b_a8 >> 4;
    const uint32_t* exp_st        = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w         = n0 + wave * 16u;
    const uint32_t  ti_g          = row_w >> 4;
    const uint32_t  ti_u          = (I + row_w) >> 4;
    const auto      lmap          = make_fitq2_tile_lane_map<CT>(lane);

    constexpr uint32_t kTotalVecs = (BM * BK) / 16u; // 64 (BM=16) or 128 (BM=32)
    auto load_x_to_lds = [&](uint32_t buf_idx, uint32_t k_off) {
        if (tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < H) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
        }
    };

    uint32_t buf = 0u;
    load_x_to_lds(0u, 0u);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next_val = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            const uint32_t k_off = (kc + 1u) * BK;
            if (r_loc < rows && (k_off + c_loc) < H) {
                x_next_val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
        }

        const uint32_t sub_lim = min(4u, (H - k_base) >> 4);
        const uint32_t tj0     = k_base >> 4;
        uint2 wg_cur = make_uint2(0u, 0u);
        uint2 wu_cur = make_uint2(0u, 0u);
        if (row_w < I && sub_lim > 0u) {
            wg_cur = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(exp_st, nt_n, ti_g, tj0), lane);
            wu_cur = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(exp_st, nt_n, ti_u, tj0), lane);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t tj        = tj0 + ks;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt = make_uint2(0u, 0u);
            uint2 wu_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < I) {
                wg_nxt = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(exp_st, nt_n, ti_g, tj + 1u), lane);
                wu_nxt = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(exp_st, nt_n, ti_u, tj + 1u), lane);
            }

            uint2 bg = make_uint2(0u, 0u);
            uint2 bu = make_uint2(0u, 0u);
            if (row_w < I) {
                bg     = unpack_tile2_16x16_regs<CT>(wg_cur, lmap);
                bu     = unpack_tile2_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
            }

            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                acc_blk_g[ms]      = fitq_wmma_i32_iu8(a_frag, bg, acc_blk_g[ms]);
                acc_blk_u[ms]      = fitq_wmma_i32_iu8(a_frag, bu, acc_blk_u[ms]);
            }

            --blk_rem;
            if (blk_rem == 0u) {
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t r_loc = ms * 16u + k_half * 8u + j;
                        const float    sc    = (r_loc < rows)
                            ? scale_blk_sorted_f32[static_cast<uint64_t>(p0 + r_loc) * num_blks + blk_idx]
                            : 0.0f;
                        acc_f32_g[ms][j] += sc * static_cast<float>(acc_blk_g[ms][j]);
                        acc_f32_u[ms][j] += sc * static_cast<float>(acc_blk_u[ms][j]);
                    }
                    acc_blk_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                    acc_blk_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
        }

        if (has_next) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[next_buf][r_loc][c_loc]) = x_next_val;
            }
            lds_barrier();
            buf = next_buf;
        }
    }

    const float*    sr_e      = w13_srow_f32 + static_cast<uint64_t>(e) * N2;
    const uint32_t  col_g     = row_w + l_idx;
    const float     sg_u      = (col_g < I) ? (sr_e[col_g] * desc.unit) : 0.0f;
    const float     su_u      = (col_g < I) ? (sr_e[I + col_g] * desc.unit) : 0.0f;
    const uint32_t  os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u && w13_osigns_u32 != nullptr)
                              ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                              : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&ag)[8], const float (&au)[8]) {
        if (strip * 16u >= rows) return;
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
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float    wt   = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t*      dst  = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                if ((n0 + col4 + 4u <= I) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0 + col4 + i;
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
                        const uint32_t gc = n0 + col4 + i;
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
// 5. Heterogeneous Grouped MoE WMMA `w2` (`BM = 16` or `64`, 1x8 Waves, PRIV=0)
// ============================================================================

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

    constexpr uint32_t BN        = 128u;
    constexpr uint32_t BK        = 64u;
    constexpr uint32_t BK_STRIDE = BK + 16u;
    constexpr uint32_t M_TILES   = BM / 16u;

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

    if (tid < BM) {
        s_wsuma[tid] = (tid < rows) ? mid_wsuma_f32[p0 + tid] : 0.0f;
    }

    v8i32 acc_blk[M_TILES];
    float acc_f32[M_TILES][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_blk[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc_f32[ms][j] = 0.0f;
    }

    const uint32_t  nt_n          = H >> 4;
    const uint32_t  num_blks      = I / b_a8;
    const uint32_t  tiles_per_blk = b_a8 >> 4;
    const uint32_t* exp_st        = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w         = n0 + wave * 16u;
    const uint32_t  ti            = row_w >> 4;
    const auto      lmap          = make_fitq2_tile_lane_map<CT>(lane);

    constexpr uint32_t kTotalVecs = (BM * BK) / 16u; // 64 (BM=16) or 256 (BM=64)
    auto load_x_to_lds = [&](uint32_t buf_idx, uint32_t k_off) {
        if (tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < I) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = val;
        }
    };

    uint32_t buf = 0u;
    load_x_to_lds(0u, 0u);
    lds_barrier();

    uint32_t blk_idx = 0u;
    uint32_t blk_rem = tiles_per_blk;

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next_val = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && tid < kTotalVecs) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            const uint32_t k_off = (kc + 1u) * BK;
            if (r_loc < rows && (k_off + c_loc) < I) {
                x_next_val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
        }

        const uint32_t sub_lim = min(4u, (I - k_base) >> 4);
        const uint32_t tj0     = k_base >> 4;
        uint2 w_cur = make_uint2(0u, 0u);
        if (row_w < H && sub_lim > 0u) {
            w_cur = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(exp_st, nt_n, ti, tj0), lane);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t tj        = tj0 + ks;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < H) {
                w_nxt = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(exp_st, nt_n, ti, tj + 1u), lane);
            }

            uint2 b_frag = make_uint2(0u, 0u);
            if (row_w < H) {
                b_frag = unpack_tile2_16x16_regs<CT>(w_cur, lmap);
                w_cur  = w_nxt;
            }

            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                acc_blk[ms]        = fitq_wmma_i32_iu8(a_frag, b_frag, acc_blk[ms]);
            }

            --blk_rem;
            if (blk_rem == 0u) {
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
                ++blk_idx;
                blk_rem = tiles_per_blk;
            }
        }

        if (has_next) {
            if (tid < kTotalVecs) {
                const uint32_t r_loc = tid >> 2;
                const uint32_t c_loc = (tid & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.x[next_buf][r_loc][c_loc]) = x_next_val;
            }
            lds_barrier();
            buf = next_buf;
        }
    }

    const float*    sr_e      = w2_srow_f32 + static_cast<uint64_t>(e) * H;
    const uint32_t  col_g     = row_w + l_idx;
    const float     sr_u      = (col_g < H) ? (sr_e[col_g] * desc.unit) : 0.0f;
    const uint32_t  os_stride = (H + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u && w2_osigns_u32 != nullptr)
                              ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                              : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, const float (&acc_row)[8]) {
        if (strip * 16u >= rows) return;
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
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t*      dst  = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                if ((n0 + col4 + 4u <= H) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0 + col4 + i;
                        float v = sh.epi[r_sub][col4 + i];
                        if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                        o[i] = static_cast<uint32_t>(f2bf_rne(v));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t gc = n0 + col4 + i;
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
    if (P == 0u || p.num_experts == 0u || p.inter_size == 0u || p.hidden_size == 0u || tile_ws == nullptr) return;
    auto s              = static_cast<hipStream_t>(stream);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.hidden_size, p.a8_block_size);
    const uint32_t mask = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const uint32_t gx   = (p.inter_size + 127u) / 128u;

    auto*       num_tiles_u32 = reinterpret_cast<uint32_t*>(tile_ws);
    auto*       tile_desc_u32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off           = static_cast<const int32_t*>(exp_off_i32);

    const uint32_t bm        = (T <= 64u) ? 16u : 32u;
    const uint32_t max_tiles = (P < (P / bm + p.num_experts)) ? P : (P / bm + p.num_experts);
    const uint32_t gy_tiles  = fitq2_avoid_2048_stall_gy(gx, max_tiles, 256u);
    hipLaunchKernelGGL(k_fitq2_moe_build_tiles, dim3(1), dim3(256), 0, s,
                       off, tile_desc_u32, num_tiles_u32, p.num_experts, bm);

    const auto* a    = static_cast<const int8_t*>(a_sorted_i8);
    const auto* sc   = static_cast<const float*>(scale_blk_sorted_f32);
    const auto* ws   = static_cast<const float*>(wsuma_sorted_f32);
    const auto* wts  = static_cast<const float*>(wts_sorted_f32);
    const auto* slab = static_cast<const uint32_t*>(w13_streams);
    const auto* sr   = static_cast<const float*>(w13_srow_f32);
    const auto* os   = static_cast<const uint32_t*>(w13_osigns_u32);
    auto*       midb = static_cast<uint16_t*>(mid_bf16_tmp);

    auto launch_ct = [&](auto ct_tag) {
        constexpr int CT = decltype(ct_tag)::value;
        if ((mask & (1u << CT)) == 0u) return;
        if (bm == 16u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_het_a8_wmma_tiled<CT, 16u>),
                               dim3(gx, gy_tiles), dim3(256), 0, s,
                               a, sc, ws, wts, off, slab, w13_desc, sr, os, midb,
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, b_a8,
                               p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_het_a8_wmma_tiled<CT, 32u>),
                               dim3(gx, gy_tiles), dim3(256), 0, s,
                               a, sc, ws, wts, off, slab, w13_desc, sr, os, midb,
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, b_a8,
                               p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
        }
    };

    launch_ct(std::integral_constant<int, 0>{});
    launch_ct(std::integral_constant<int, 1>{});
    launch_ct(std::integral_constant<int, 2>{});
    launch_ct(std::integral_constant<int, 3>{});
    launch_ct(std::integral_constant<int, 4>{});
    launch_ct(std::integral_constant<int, 5>{});
    launch_ct(std::integral_constant<int, 6>{});
    launch_ct(std::integral_constant<int, 7>{});
    launch_ct(std::integral_constant<int, 8>{});
    launch_ct(std::integral_constant<int, 9>{});
    launch_ct(std::integral_constant<int, 10>{});
    launch_ct(std::integral_constant<int, 11>{});
    launch_ct(std::integral_constant<int, 12>{});
    launch_ct(std::integral_constant<int, 13>{});
    launch_ct(std::integral_constant<int, 14>{});

    // Fused per-expert `w2` R_in + block-128 A8 quantization of `mid_bf16_tmp`
    fitq2_dev::launch_fitq2_rotate_quant_a8_b128_expert(stream, mid_bf16_tmp, exp_off_i32, true,
                                                        p.num_experts, w2_sign_in_u32,
                                                        mid_a8_out, mid_scale_blk_out, mid_wsuma_out,
                                                        P, p.inter_size, w2_rot_in, p.a8_block_size);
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

    const uint32_t bm        = (T <= 64u) ? 16u : 64u;
    const uint32_t max_tiles = (P < (P / bm + p.num_experts)) ? P : (P / bm + p.num_experts);
    const uint32_t gy_tiles  = fitq2_avoid_2048_stall_gy(gx, max_tiles, 256u);
    hipLaunchKernelGGL(k_fitq2_moe_build_tiles, dim3(1), dim3(256), 0, s,
                       off, tile_desc_u32, num_tiles_u32, p.num_experts, bm);

    const auto* ma   = static_cast<const int8_t*>(mid_a8);
    const auto* msc  = static_cast<const float*>(mid_scale_blk_f32);
    const auto* mws  = static_cast<const float*>(mid_wsuma_f32);
    const auto* slab = static_cast<const uint32_t*>(w2_streams);
    const auto* sr   = static_cast<const float*>(w2_srow_f32);
    const auto* os   = static_cast<const uint32_t*>(w2_osigns_u32);
    auto*       yp   = static_cast<uint16_t*>(y_pair_bf16_out);

    auto launch_ct = [&](auto ct_tag) {
        constexpr int CT = decltype(ct_tag)::value;
        if ((mask & (1u << CT)) == 0u) return;
        if (bm == 16u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_wmma_tiled<CT, 16u>),
                               dim3(gx, gy_tiles), dim3(256), 0, s,
                               ma, msc, mws, off, slab, w2_desc, sr, os, yp,
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, b_a8);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_wmma_tiled<CT, 64u>),
                               dim3(gx, gy_tiles), dim3(256), 0, s,
                               ma, msc, mws, off, slab, w2_desc, sr, os, yp,
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, b_a8);
        }
    };

    launch_ct(std::integral_constant<int, 0>{});
    launch_ct(std::integral_constant<int, 1>{});
    launch_ct(std::integral_constant<int, 2>{});
    launch_ct(std::integral_constant<int, 3>{});
    launch_ct(std::integral_constant<int, 4>{});
    launch_ct(std::integral_constant<int, 5>{});
    launch_ct(std::integral_constant<int, 6>{});
    launch_ct(std::integral_constant<int, 7>{});
    launch_ct(std::integral_constant<int, 8>{});
    launch_ct(std::integral_constant<int, 9>{});
    launch_ct(std::integral_constant<int, 10>{});
    launch_ct(std::integral_constant<int, 11>{});
    launch_ct(std::integral_constant<int, 12>{});
    launch_ct(std::integral_constant<int, 13>{});
    launch_ct(std::integral_constant<int, 14>{});
}

} // namespace magneto::kernels
