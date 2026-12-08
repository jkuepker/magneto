// kernels/fitq_wmma.hip — High-Throughput `gfx1201` (RDNA 4) INT8 WMMA (`v_wmma_i32_16x16x16_iu8`)
// Prefill & Batched GEMM + Grouped MoE Prefill Kernels for FITQ v1.0.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`): `cmake/HipR9700.cmake` explicitly excludes
// `fitq_wmma.hip` from the `_wmma` fast-math rule because the mainloop is exact int32 WMMA. The float epilogue
// (`(256 * acc - c256 * sum_a) * tok_s * s_row`, `wave32_hadamard_*_strict`, BF16-RNE) is therefore the same IEEE
// expression sequence as the SIMT `M = 1` kernels (`rows_exact` 0-bit-diff).
// Architecture highlights:
//   - Hits R9700's 383 TOPS INT8 WMMA hardware tier (2x BF16/FP16 WMMA!) using native mixed-sign
//     `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_i8, false, b_u8, c_i32, false)`.
//   - ZERO weight LDS: every FITQ 16x16 tile (`t2`..`t6` or `plain8`) is loaded coalesced into
//     wave registers, decoded via `__shfl` straight into `uint2 b_u8`, and reused 4x across
//     4 M-tiles (`BM = 128`, `2 M-waves x 4 N-waves`, `BN = 128`, `BK = 64`).
//   - Double-buffered `X_i8` in 16 KiB LDS with `g_inv=0` LDS-only barriers (`s_wait_dscnt 0; s_barrier`).
//   - Fused epilogue: integer centre removal (`256*acc - c256*sum_a`), `tok_scale * s_row`,
//     in-place `R_out^{-1}` (`rot_out` in 1..128), and BF16 output (or `SiTU` for MoE `w13`).

#include "fitq_device.cuh"
#include "fitq_wmma_tiles.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <type_traits>

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

// ============================================================================
// 1. Dense INT8 WMMA GEMM (`BM = 128` or `64`, `BN = 128`, `BK = 64`, 256T)
// ============================================================================
// Wave grid: 2 M-waves x 4 N-waves = 8 waves (256 threads).
//   - `BM = 128`: M_TILES = 4 (each wave owns 64 tokens x 32 output cols -> 8 v8i32 accs = 64 VGPRs!)
//   - `BM = 64`:  M_TILES = 2 (each wave owns 32 tokens x 32 output cols -> 4 v8i32 accs = 32 VGPRs!)
// Double-buffered `X_i8[2][BM][64]` = 16 KiB (`BM=128`) or 8 KiB (`BM=64`), unioned with `epi[16][128]` (8 KiB).

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma(const int8_t* __restrict__ a_i8,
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
                          uint32_t out_stride,
                          uint16_t* __restrict__ y_out2_bf16 = nullptr,
                          uint32_t split_n = 0u) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u; // per M-wave (2 M-waves total)
    constexpr uint32_t N_TILES = 2u;                     // per N-wave (4 N-waves total -> 4*32 = 128)
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;
    const bool     use_split2 = (!out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && n0 >= split_n);
    const uint32_t ld_out     = use_split2 ? (in_second ? (N - split_n) : split_n)
                                           : ((out_stride > 0u) ? out_stride : N);
    const uint32_t dst_col0   = in_second ? (n0 - split_n) : n0;
    uint16_t* const bf16_base = in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out);

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2; // 0..1
    const uint32_t n_wave = wave & 3u; // 0..3
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u; // 80 B/row -> conflict-free LDS banks!
    // ZERO weight LDS (Packed AND Plain8): Packed tiles are decoded from registers (`__shfl`), Plain8 B fragments
    // stream straight from global into lane registers with the K dimension permuted identically on A and B.
    struct MainLds {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
    };
    union SharedMem {
        MainLds m;
        alignas(16) float epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    // Initialize accumulators
    v8i32 acc[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    [[maybe_unused]] const uint32_t nt_k = K >> 4;
    [[maybe_unused]] const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    // Precompute per-N-tile weight row pointers once before the K-loop
    uint32_t row_w_arr[N_TILES];
    [[maybe_unused]] const uint32_t* w_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns] = n0 + n_wave * 32u + ns * 16u;
        w_row_ptr[ns] = streams + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u); // 2 for BM=128, 1 for BM=64
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };
    // Plain8 only: lane (`l_idx`, `k_half`) owns weight row `row_w_arr[ns] + l_idx` and, for half-chunk `q` (0..1),
    // the 16 contiguous K bytes `[k_off + k_half*32 + q*16, +16)` of each N-tile (one uint4 per N-tile).
    // WMMA step `ks = 2q + sub` consumes K bytes `[(k_half << 5) + ks*8, +8)` for BOTH A (LDS) and B (regs): the
    // 16-wide WMMA K-dim is permuted identically on A and B and the 4 steps of a 64-wide chunk cover every K byte
    // exactly once => bit-exact (wrapping int32). Out-of-range rows / 16-byte K groups are zero-filled in both
    // operands (K % 16 == 0), which adds exactly 0 to the int32 accumulators.
    [[maybe_unused]] auto load_b_p8_half = [&](uint32_t k_off, uint32_t q, uint4 (&out_b)[N_TILES]) {
        const uint32_t col_k = k_off + (k_half << 5) + q * 16u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            const uint32_t row_g = row_w_arr[ns] + l_idx;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (row_g < N && col_k < K) {
                val = *reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(row_g) * K + col_k);
            }
            out_b[ns] = val;
        }
    };

    // Prime buffer 0 (+ Plain8 half-chunk (0, 0))
    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    [[maybe_unused]] uint4 b_cur[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) b_cur[ns] = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (IS_PLAIN8) {
        load_b_p8_half(0u, 0u, b_cur);
    }
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        // Issue global X_i8 loads for `kc + 1` into registers NOW behind 32 WMMAs!
        uint4 x_next[kVecsPerThread];
        if (has_next) {
            prefetch_x_regs((kc + 1u) * BK, x_next);
        }

        if constexpr (IS_PLAIN8) {
            // Half-chunk software pipeline: while the 16 (BM=128) / 8 (BM=64) WMMAs of half `q` run on `b_cur`,
            // the weights of the next half (`q = 1`, then `(kc + 1, q = 0)`) are in flight in `b_nxt`.
            // A partial last chunk simply multiplies zero-filled K groups: all 4 steps always run.
            uint4 b_nxt[N_TILES];
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) b_nxt[ns] = make_uint4(0u, 0u, 0u, 0u);

            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                if (q == 0u) {
                    load_b_p8_half(k_base, 1u, b_nxt);
                } else if (has_next) {
                    load_b_p8_half(k_base + BK, 0u, b_nxt);
                }

                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks      = q * 2u + sub;
                    const uint32_t k_a_off = (k_half << 5) + ks * 8u;

                    uint2 a_frag[M_TILES];
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                        a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.m.x[buf][r_loc][k_a_off]);
                    }

                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        const uint4 bq     = b_cur[ns];
                        const uint2 b_frag = (sub == 0u) ? make_uint2(bq.x, bq.y) : make_uint2(bq.z, bq.w);
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            acc[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], b_frag, acc[ms][ns]);
                        }
                    }
                }

                #pragma unroll
                for (uint32_t ns = 0u; ns < N_TILES; ++ns) b_cur[ns] = b_nxt[ns];
            }
        } else {
            const uint32_t sub_lim = min(4u, (K - k_base) >> 4);

            // Software-pipeline FITQ tile fetches across `ks = 0..sub_lim-1`
            uint2 w_cur[N_TILES];
            const uint32_t tj0 = k_base >> 4;
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                w_cur[ns] = (row_w_arr[ns] < N && sub_lim > 0u)
                    ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + static_cast<uint64_t>(tj0) * FitqTraits<CT>::kW, lane)
                    : make_uint2(0u, 0u);
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                // Issue global weight fetch for `ks + 1` before unpacking & executing WMMAs for `ks`
                uint2 w_nxt[N_TILES];
                if (ks + 1u < sub_lim) {
                    const uint32_t tj_n = (k_base >> 4) + ks + 1u;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        w_nxt[ns] = (row_w_arr[ns] < N)
                            ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + static_cast<uint64_t>(tj_n) * FitqTraits<CT>::kW, lane)
                            : make_uint2(0u, 0u);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) w_nxt[ns] = make_uint2(0u, 0u);
                }

                uint2 a_frag[M_TILES];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                    a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.m.x[buf][r_loc][k_sub_off]);
                }

                #pragma unroll
                for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                    uint2 b_frag = make_uint2(0u, 0u);
                    if (row_w_arr[ns] < N) {
                        b_frag = unpack_tile_16x16_regs<CT>(w_cur[ns], lmap);
                        w_cur[ns] = w_nxt[ns];
                    }
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        acc[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], b_frag, acc[ms][ns]);
                    }
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    // Preload `s_row` for this lane's 2 fixed output channels (`ns = 0, 1`)
    float sr_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sr_val[ns] = (col_g < N) ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;
    }

    // Epilogue: 16-row strips (`BM / 16` strips) reusing `sh.epi[16][128]` for fused `R_out^{-1}` + BF16 store
    // Compile-time unrolled `strip_ms` ensures `acc[M_TILES][N_TILES]` stays 100% in VGPRs (`PRIV=0`).
    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 acc_row[N_TILES]) {
        if (strip * 16u >= rows) return;
        const uint32_t strip_mw = strip / M_TILES;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float centered = 256.0f * static_cast<float>(acc_row[ns][j]) - s_tok_bias[r_loc];
                    sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4   = lane * 4u;
                const uint32_t g_col0 = n0 + col4;
                // Each lane owns 4 contiguous output columns: one 128-bit LDS read, then a 128-bit (F32) or
                // 64-bit (BF16) global store when the 4 columns are in range and the address is aligned.
                const float4 v4 = *reinterpret_cast<const float4*>(&sh.epi[r_sub][col4]);
                float v[4] = {v4.x, v4.y, v4.z, v4.w};
                if (out_is_f32) {
                    float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + r_loc) * ld_out + g_col0;
                    if ((g_col0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                        if (rot_out > 1u) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(out_signs_u32, g_col0 + i);
                        }
                        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (g_col0 + i < N) {
                                float t = v[i];
                                if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g_col0 + i);
                                dst[i] = t;
                            }
                        }
                    }
                } else {
                    uint16_t* dst = bf16_base + static_cast<uint64_t>(m0 + r_loc) * ld_out + dst_col0 + col4;
                    if ((g_col0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                        uint32_t o[4];
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            float t = v[i];
                            if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g_col0 + i);
                            o[i] = static_cast<uint32_t>(f2bf_rne(t));
                        }
                        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (g_col0 + i < N) {
                                float t = v[i];
                                if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g_col0 + i);
                                dst[i] = f2bf_rne(t);
                            }
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t mw = 0u; mw < 2u; ++mw) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            emit_strip(mw * M_TILES + ms, acc[ms]);
        }
    }
}

// ============================================================================
// 1a. Dense INT8 WMMA GEMM, 1 x 8 wave layout (`BM = 128`, `BN = 128`, `BK = 64`, 256T)
// ============================================================================
// Wave grid: 1 M-wave x 8 N-waves (`wave` owns output cols `n0 + wave * 16`), every wave owns ALL 8 M-tiles:
// `acc[8]` = 64 VGPRs. Each FITQ weight tile is fetched + unpacked exactly ONCE per block (the 2 x 4 layout of
// `k_fitq_dense_a8_wmma<..., 128>` decodes every tile twice, once per M-wave). The A fragment is streamed from LDS
// ONE M-tile at a time (2 VGPRs live). Integer accumulation order per output element is unchanged => 0-bit-diff vs
// the 2 x 4 kernel. Epilogue: 8 strips of 16 rows, ALL 8 waves write `sh.epi[16][128]` (`c_loc = wave*16 + l_idx`).

// `kOpt` (`MAGNETO_FITQ_1X8_OPT`): Packed only. The first weight tile of chunk `kc + 1` is fetched during the last K-step
// of chunk `kc` (baseline re-issues + waits for it at the top of every chunk). Plain8 is already carried across chunks.
template <int CT, bool IS_PLAIN8, bool kOpt = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_1x8(const int8_t* __restrict__ a_i8,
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
                              uint32_t out_stride,
                              uint16_t* __restrict__ y_out2_bf16 = nullptr,
                              uint32_t split_n = 0u) {
    constexpr uint32_t BM      = 128u;
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = 8u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;
    const bool     use_split2 = (!out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && n0 >= split_n);
    const uint32_t ld_out     = use_split2 ? (in_second ? (N - split_n) : split_n)
                                           : ((out_stride > 0u) ? out_stride : N);
    const uint32_t dst_col0   = in_second ? (n0 - split_n) : n0;
    uint16_t* const bf16_base = in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out);

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> output cols [n0 + wave*16, +16)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u; // 80 B/row -> conflict-free LDS banks
    struct MainLds {
        alignas(16) int8_t x[2][BM][BK_STRIDE]; // 20 KiB
    };
    union SharedMem {
        MainLds m;
        alignas(16) float epi[16][BN]; // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    [[maybe_unused]] const uint32_t nt_k = K >> 4;
    [[maybe_unused]] const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    [[maybe_unused]] const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    [[maybe_unused]] const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t row_w = n0 + wave * 16u;
    [[maybe_unused]] const uint32_t* w_row_ptr = streams + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u); // 2
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };
    // Plain8 only (see `k_fitq_dense_a8_wmma`): lane (`l_idx`, `k_half`) owns weight row `row_w + l_idx` and, for
    // half-chunk `q` (0..1), the 16 contiguous K bytes `[k_off + k_half*32 + q*16, +16)`. WMMA step `ks = 2q + sub`
    // consumes K bytes `[(k_half << 5) + ks*8, +8)` for BOTH A (LDS) and B (regs) => bit-exact (wrapping int32).
    [[maybe_unused]] auto load_b_p8_half = [&](uint32_t k_off, uint32_t q) -> uint4 {
        const uint32_t col_k = k_off + (k_half << 5) + q * 16u;
        const uint32_t row_g = row_w + l_idx;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row_g < N && col_k < K) {
            val = *reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(row_g) * K + col_k);
        }
        return val;
    };

    // Prime buffer 0 (+ Plain8 half-chunk (0, 0))
    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    [[maybe_unused]] uint4 b_cur = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (IS_PLAIN8) {
        b_cur = load_b_p8_half(0u, 0u);
    }
    // Packed + `kOpt`: weight tile carried across chunk boundaries (tile 0 here, then `tj0 + ks + 1` per step).
    [[maybe_unused]] uint2 w_carry = make_uint2(0u, 0u);
    if constexpr (!IS_PLAIN8 && kOpt) {
        if (row_w < N && nt_k > 0u) w_carry = fetch_tile_16x16_regs<CT>(w_row_ptr, lane);
    }
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) {
            prefetch_x_regs((kc + 1u) * BK, x_next);
        }

        if constexpr (IS_PLAIN8) {
            // Half-chunk software pipeline: while the 16 WMMAs of half `q` run on `b_cur`, the weights of the next
            // half (`q = 1`, then `(kc + 1, q = 0)`) are in flight in `b_nxt`. A partial last chunk multiplies
            // zero-filled K groups: all 4 steps always run.
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                uint4 b_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (q == 0u) {
                    b_nxt = load_b_p8_half(k_base, 1u);
                } else if (has_next) {
                    b_nxt = load_b_p8_half(k_base + BK, 0u);
                }

                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks      = q * 2u + sub;
                    const uint32_t k_a_off = (k_half << 5) + ks * 8u;
                    const uint2    b_frag  = (sub == 0u) ? make_uint2(b_cur.x, b_cur.y) : make_uint2(b_cur.z, b_cur.w);
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][ms * 16u + l_idx][k_a_off]);
                        acc[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc[ms]);
                    }
                }

                b_cur = b_nxt;
            }
        } else if constexpr (kOpt) {
            const uint32_t sub_lim = min(4u, (K - k_base) >> 4);
            const uint32_t tj0     = k_base >> 4;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                // Tile `tj0 + ks + 1` (the next chunk's first tile when `ks == 3`) is in flight during this step.
                uint2 w_nxt = make_uint2(0u, 0u);
                if (row_w < N && (tj0 + ks + 1u) < nt_k) {
                    w_nxt = fetch_tile_16x16_regs<CT>(w_row_ptr + static_cast<uint64_t>(tj0 + ks + 1u) * FitqTraits<CT>::kW, lane);
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w < N) {
                    b_frag = unpack_tile_16x16_regs<CT>(w_carry, lmap);
                    w_carry = w_nxt;
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc[ms]);
                }
            }
        } else {
            const uint32_t sub_lim = min(4u, (K - k_base) >> 4);

            // Software-pipeline FITQ tile fetches across `ks = 0..sub_lim-1` (ONE tile per wave: 4 VGPRs total)
            const uint32_t tj0 = k_base >> 4;
            uint2 w_cur = (row_w < N && sub_lim > 0u)
                ? fetch_tile_16x16_regs<CT>(w_row_ptr + static_cast<uint64_t>(tj0) * FitqTraits<CT>::kW, lane)
                : make_uint2(0u, 0u);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                // Issue global weight fetch for `ks + 1` before unpacking & executing WMMAs for `ks`
                uint2 w_nxt = make_uint2(0u, 0u);
                if (ks + 1u < sub_lim && row_w < N) {
                    w_nxt = fetch_tile_16x16_regs<CT>(w_row_ptr + static_cast<uint64_t>(tj0 + ks + 1u) * FitqTraits<CT>::kW, lane);
                }

                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w < N) {
                    b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                    w_cur = w_nxt;
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc[ms]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint32_t col_g   = row_w + l_idx;
    const float    sr_val  = (col_g < N) ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;

    // Epilogue: 8 strips of 16 rows reusing `sh.epi[16][128]`; compile-time unrolled strip index keeps `acc[8]` in VGPRs.
    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 acc_row) {
        if (strip * 16u >= rows) return;
        {
            const uint32_t c_loc = wave * 16u + l_idx;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t r_sub = k_half * 8u + j;
                const uint32_t r_loc = strip * 16u + r_sub;
                const float centered = 256.0f * static_cast<float>(acc_row[j]) - s_tok_bias[r_loc];
                sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val;
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4   = lane * 4u;
                const uint32_t g_col0 = n0 + col4;
                const float4 v4 = *reinterpret_cast<const float4*>(&sh.epi[r_sub][col4]);
                float v[4] = {v4.x, v4.y, v4.z, v4.w};
                if (out_is_f32) {
                    float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + r_loc) * ld_out + g_col0;
                    if ((g_col0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                        if (rot_out > 1u) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(out_signs_u32, g_col0 + i);
                        }
                        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (g_col0 + i < N) {
                                float t = v[i];
                                if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g_col0 + i);
                                dst[i] = t;
                            }
                        }
                    }
                } else {
                    uint16_t* dst = bf16_base + static_cast<uint64_t>(m0 + r_loc) * ld_out + dst_col0 + col4;
                    if ((g_col0 + 4u <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                        uint32_t o[4];
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            float t = v[i];
                            if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g_col0 + i);
                            o[i] = static_cast<uint32_t>(f2bf_rne(t));
                        }
                        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (g_col0 + i < N) {
                                float t = v[i];
                                if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g_col0 + i);
                                dst[i] = f2bf_rne(t);
                            }
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        emit_strip(strip, acc[strip]);
    }
}

// ============================================================================
// 1b. Low-M Batched Decode Dense INT8 WMMA (`BM = 16`, `BN = 128`, `BK = 64`, 256T)
// ============================================================================
// Wave grid: 1 M-wave x 8 N-waves = 8 waves (256 threads).
// Every wave owns 1 single `16x16` tile (16 tokens x 16 output cols -> 1 v8i32 acc = 8 VGPRs!).
// Eliminates 75% wasted M-lanes vs BM=64 at B=8..16 while staying 100% 0-bit-diff with SIMT & BM=64/128.

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_bm16(const int8_t* __restrict__ a_i8,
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
                               uint32_t out_stride) {
    constexpr uint32_t BM      = 16u;
    constexpr uint32_t BN      = 128u;
    // Plain8: BK = 128 (B fragments streamed straight from global into registers, NO weight LDS,
    // 1 barrier per 128-wide K chunk). Packed: BK = 64 (weights decoded from registers, unchanged).
    constexpr uint32_t BK      = IS_PLAIN8 ? 128u : 64u;
    constexpr uint32_t KS      = BK / 16u;           // WMMA K-steps per chunk (8 or 4)
    constexpr uint32_t kXPerRow = BK / 16u;          // 16-byte X vectors per token row (8 or 4)
    constexpr uint32_t kXVecs  = BM * kXPerRow;      // 128 or 64 X vectors per chunk
    constexpr uint32_t kXShift = IS_PLAIN8 ? 3u : 2u; // log2(kXPerRow)
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;
    const uint32_t ld_out = (out_stride > 0u) ? out_stride : N;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 (8 N-waves -> 8 * 16 = 128 cols)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u; // 144 B (Plain8) / 80 B (Packed) per row -> conflict-free LDS banks
    struct MainLds {
        alignas(16) int8_t x[2][BM][BK_STRIDE]; // 4.5 KiB (Plain8) / 2.5 KiB (Packed); uint4-accessed
    };
    union SharedMem {
        MainLds m;
        float   epi[BM][BN]; // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t nt_k    = K >> 4;
    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto lmap         = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t row_w      = n0 + wave * 16u;
    const uint32_t* w_row_ptr = streams + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x_reg = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < kXVecs) {
            const uint32_t r_loc = tid >> kXShift;
            const uint32_t c_loc = (tid & (kXPerRow - 1u)) << 4;
            if (r_loc < rows && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x_reg = [&](uint32_t buf_idx, uint4 in_reg) {
        if (tid < kXVecs) {
            const uint32_t r_loc = tid >> kXShift;
            const uint32_t c_loc = (tid & (kXPerRow - 1u)) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = in_reg;
        }
    };
    // Plain8 only: each lane owns output row `row_w + l_idx` and loads 64 contiguous K bytes
    // (`k_off + k_half * 64 .. +64`, 4 x uint4) straight into registers (no weight LDS, no extra barrier).
    // Out-of-range rows / partial 16-byte K groups are zero-filled (exact: they add 0 to the int32 acc).
    [[maybe_unused]] auto load_b_p8 = [&](uint32_t k_off, uint4 (&r)[4]) {
        const uint32_t row_g = row_w + l_idx;
        const uint32_t kk0   = k_off + (k_half << 6);
        const uint8_t* src   = p8_u8 + static_cast<uint64_t>(row_g) * K + kk0;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (row_g < N && (kk0 + q * 16u + 16u) <= K) {
                val = *reinterpret_cast<const uint4*>(src + q * 16u);
            }
            r[q] = val;
        }
    };

    uint32_t buf = 0u;
    [[maybe_unused]] uint4 b_cur[4];
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) b_cur[q] = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (IS_PLAIN8) {
        load_b_p8(0u, b_cur);
    }
    store_x_reg(0u, prefetch_x_reg(0u));
    lds_barrier();

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        [[maybe_unused]] const uint32_t k_base = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        [[maybe_unused]] uint4 b_next[4];
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) b_next[q] = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next = prefetch_x_reg((kc + 1u) * BK);
            if constexpr (IS_PLAIN8) {
                load_b_p8((kc + 1u) * BK, b_next);
            }
        }

        if constexpr (IS_PLAIN8) {
            // The `ks`-th WMMA consumes K bytes `[k_half*64 + ks*8, +8)` for BOTH A (LDS) and B (regs): the
            // 16-wide WMMA K-dim is permuted identically on A and B => bit-exact (wrapping int32, clamp=false).
            #pragma unroll
            for (uint32_t ks = 0u; ks < KS; ++ks) {
                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][l_idx][(k_half << 6) + ks * 8u]);
                const uint4 bq     = b_cur[ks >> 1];
                const uint2 b_frag = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
                acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
            }
        } else {
            const uint32_t sub_lim = min(KS, (K - k_base) >> 4);
            uint2 w_cur = make_uint2(0u, 0u);
            if (row_w < N && sub_lim > 0u) {
                w_cur = fetch_tile_16x16_regs<CT>(
                    w_row_ptr + static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW, lane);
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < KS; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 w_nxt = make_uint2(0u, 0u);
                if (ks + 1u < sub_lim && row_w < N) {
                    w_nxt = fetch_tile_16x16_regs<CT>(
                        w_row_ptr + static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW, lane);
                }

                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][l_idx][k_sub_off]);
                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w < N) {
                    b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                    w_cur = w_nxt;
                }
                acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
            }
        }

        if (has_next) {
            store_x_reg(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
            if constexpr (IS_PLAIN8) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) b_cur[q] = b_next[q];
            }
        }
    }

    const uint32_t col_g = row_w + l_idx;
    const float sr_val   = (col_g < N) ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float centered = 256.0f * static_cast<float>(acc[j]) - s_tok_bias[r_sub];
            sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_sub] * sr_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            if (out_is_f32) {
                float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + r_sub) * ld_out + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < N) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                        dst[i] = v;
                    }
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m0 + r_sub) * ld_out + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < N) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Grouped MoE INT8 WMMA Prefill (`w13` + `SiTU` and `w2`, `BM = 64` or `128`)
// ============================================================================
// Grid: `(num_n_blocks, num_m_tiles, num_experts)` — empty expert tiles early-exit in 1 instruction!

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_a8_wmma(const int8_t* __restrict__ a_sorted_i8,
                            const float* __restrict__ amax_sorted_f32,
                            const int32_t* __restrict__ suma_sorted_i32,
                            const float* __restrict__ wts_sorted_f32,
                            const int32_t* __restrict__ off_i32,
                            const void* __restrict__ w13_payload,
                            const uint16_t* __restrict__ w13_srow_f16,
                            const uint32_t* __restrict__ w13_osigns_u32,
                            uint16_t* __restrict__ mid_bf16_out,
                            uint32_t H,
                            uint32_t I,
                            uint32_t rot_out,
                            float unit,
                            float gate_cap,
                            float up_cap,
                            uint32_t act) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t N_TILES = 2u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t e   = blockIdx.z;
    const uint32_t s0  = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1  = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        struct {
            float g[16][BN];
            float u[16][BN];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    // Note: keep VGPRs low (`BM=64` -> `M_TILES=2`, 2*(2*2)=8 v8i32 = 64 VGPRs -> PRIV=0!)
    v8i32 acc_g[M_TILES][N_TILES];
    v8i32 acc_u[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc_g[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = H >> 4;
    const uint64_t exp_words = static_cast<uint64_t>(N2 >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* exp_st = static_cast<const uint32_t*>(w13_payload) + e * exp_words;
    const uint8_t*  exp_p8 = static_cast<const uint8_t*>(w13_payload) + static_cast<uint64_t>(e) * N2 * H;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    uint32_t row_w_arr[N_TILES];
    const uint32_t* wg_row_ptr[N_TILES];
    const uint32_t* wu_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns]  = n0 + n_wave * 32u + ns * 16u;
        wg_row_ptr[ns] = exp_st + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
        wu_row_ptr[ns] = exp_st + static_cast<uint64_t>((I + row_w_arr[ns]) >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < H) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        uint2 wg_cur[N_TILES], wu_cur[N_TILES];
        if constexpr (!IS_PLAIN8) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                if (row_w_arr[ns] < I && sub_lim > 0u) {
                    wg_cur[ns] = fetch_tile_16x16_regs<CT>(wg_row_ptr[ns] + toff0, lane);
                    wu_cur[ns] = fetch_tile_16x16_regs<CT>(wu_row_ptr[ns] + toff0, lane);
                } else {
                    wg_cur[ns] = make_uint2(0u, 0u);
                    wu_cur[ns] = make_uint2(0u, 0u);
                }
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt[N_TILES], wu_nxt[N_TILES];
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim) {
                    const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        if (row_w_arr[ns] < I) {
                            wg_nxt[ns] = fetch_tile_16x16_regs<CT>(wg_row_ptr[ns] + toff_n, lane);
                            wu_nxt[ns] = fetch_tile_16x16_regs<CT>(wu_row_ptr[ns] + toff_n, lane);
                        } else {
                            wg_nxt[ns] = make_uint2(0u, 0u);
                            wu_nxt[ns] = make_uint2(0u, 0u);
                        }
                    }
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (row_w_arr[ns] < I) {
                    if constexpr (IS_PLAIN8) {
                        bg = load_plain8_tile_16x16_wave32(exp_p8, N2, H, row_w_arr[ns], k_base + ks * 16u, lane);
                        bu = load_plain8_tile_16x16_wave32(exp_p8, N2, H, I + row_w_arr[ns], k_base + ks * 16u, lane);
                    } else {
                        bg = unpack_tile_16x16_regs<CT>(wg_cur[ns], lmap);
                        bu = unpack_tile_16x16_regs<CT>(wu_cur[ns], lmap);
                        wg_cur[ns] = wg_nxt[ns];
                        wu_cur[ns] = wu_nxt[ns];
                    }
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc_g[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], bg, acc_g[ms][ns]);
                    acc_u[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], bu, acc_u[ms][ns]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    float sg_val[N_TILES], su_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sg_val[ns] = (col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
        su_val[ns] = (col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;
    }

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    constexpr uint32_t kNumStrips = BM / 16u;
    for (uint32_t strip = 0u; strip < kNumStrips; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t strip_mw = strip / M_TILES;
        const uint32_t strip_ms = strip % M_TILES;

        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float ts = s_tok_scale[r_loc];
                    const float tb = s_tok_bias[r_loc];
                    sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[strip_ms][ns][j]) - tb) * ts * sg_val[ns];
                    sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[strip_ms][ns][j]) - tb) * ts * su_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                    }
                }
            }
        }
        lds_barrier();
    }
}

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_a8_wmma(const int8_t* __restrict__ mid_a8,
                           const float* __restrict__ mid_amax,
                           const int32_t* __restrict__ mid_suma,
                           const int32_t* __restrict__ off_i32,
                           const void* __restrict__ w2_payload,
                           const uint16_t* __restrict__ w2_srow_f16,
                           const uint32_t* __restrict__ w2_osigns_u32,
                           uint16_t* __restrict__ y_pair_bf16_out,
                           uint32_t H,
                           uint32_t I,
                           uint32_t rot_out,
                           float unit) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t N_TILES = 2u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t e   = blockIdx.z;
    const uint32_t s0  = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1  = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = I >> 4;
    const uint64_t exp_words = static_cast<uint64_t>(H >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* exp_st = static_cast<const uint32_t*>(w2_payload) + e * exp_words;
    const uint8_t*  exp_p8 = static_cast<const uint8_t*>(w2_payload) + static_cast<uint64_t>(e) * H * I;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    uint32_t row_w_arr[N_TILES];
    const uint32_t* w_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns] = n0 + n_wave * 32u + ns * 16u;
        w_row_ptr[ns] = exp_st + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < I) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        uint2 w_cur[N_TILES];
        if constexpr (!IS_PLAIN8) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                w_cur[ns] = (row_w_arr[ns] < H && sub_lim > 0u)
                    ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + toff0, lane)
                    : make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt[N_TILES];
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim) {
                    const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        w_nxt[ns] = (row_w_arr[ns] < H)
                            ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + toff_n, lane)
                            : make_uint2(0u, 0u);
                    }
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w_arr[ns] < H) {
                    if constexpr (IS_PLAIN8) {
                        b_frag = load_plain8_tile_16x16_wave32(exp_p8, H, I, row_w_arr[ns], k_base + ks * 16u, lane);
                    } else {
                        b_frag = unpack_tile_16x16_regs<CT>(w_cur[ns], lmap);
                        w_cur[ns] = w_nxt[ns];
                    }
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], b_frag, acc[ms][ns]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    float sr_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sr_val[ns] = (col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    }

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 acc_row[N_TILES]) {
        if (strip * 16u >= rows) return;
        const uint32_t strip_mw = strip / M_TILES;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float centered = 256.0f * static_cast<float>(acc_row[ns][j]) - s_tok_bias[r_loc];
                    sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t mw = 0u; mw < 2u; ++mw) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            emit_strip(mw * M_TILES + ms, acc[ms]);
        }
    }
}

// ============================================================================
// 3. Bucketed Heterogeneous-Expert MoE INT8 WMMA Prefill (`CT in 0..6`)
// ============================================================================
// Grid: `(num_n_blocks, num_m_tiles, bucket_count)` with `e = bucket_eids[blockIdx.z]`.
// Zero wasted blocks for non-matching code types; compile-time unrolled epilogue (`PRIV=0`).

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma(const int8_t* __restrict__ a_sorted_i8,
                                const float* __restrict__ amax_sorted_f32,
                                const int32_t* __restrict__ suma_sorted_i32,
                                const float* __restrict__ wts_sorted_f32,
                                const int32_t* __restrict__ off_i32,
                                const int32_t* __restrict__ bucket_eids,
                                const uint32_t* __restrict__ w13_slab,
                                const FitqExpertDesc* __restrict__ descs,
                                const uint16_t* __restrict__ w13_srow_f16,
                                const uint32_t* __restrict__ w13_osigns_u32,
                                uint16_t* __restrict__ mid_bf16_out,
                                uint32_t H,
                                uint32_t I,
                                uint32_t rot_out,
                                float gate_cap,
                                float up_cap,
                                uint32_t act) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = 4u; // 1 M-wave x 8 N-waves (BM=64 -> 4x weight reuse per FITQ unpack, 0 duplicate unpacks!)
    constexpr int32_t  kC256   = FitqTraits<CT>::kC256;

    const uint32_t e     = static_cast<uint32_t>(bucket_eids[blockIdx.z]);
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> 8 N-waves x 16 cols = 128 cols
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        struct {
            float g[16][BN];
            float u[16][BN];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g[M_TILES];
    v8i32 acc_u[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_g[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t nt_k    = H >> 4;
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const auto lmap        = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t  row_w      = n0 + wave * 16u;
    const uint32_t* wg_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_row_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        if (r_loc < rows && (k_off + c_loc) < H) {
            return *reinterpret_cast<const uint4*>(
                a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = v;
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
        uint2 wg_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wg_row_ptr + toff0, lane) : make_uint2(0u, 0u);
        uint2 wu_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wu_row_ptr + toff0, lane) : make_uint2(0u, 0u);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt = make_uint2(0u, 0u), wu_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < I) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                wg_nxt = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff_n, lane);
                wu_nxt = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff_n, lane);
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
            }

            if (row_w < I) {
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc_g[ms] = fitq_wmma_i32_iu8(a_frag[ms], bg, acc_g[ms]);
                    acc_u[ms] = fitq_wmma_i32_iu8(a_frag[ms], bu, acc_u[ms]);
                }
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val   = (col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val   = (col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            const float ts = s_tok_scale[r_loc];
            const float tb = s_tok_bias[r_loc];
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[strip][j]) - tb) * ts * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[strip][j]) - tb) * ts * su_val;
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                    }
                }
            }
        }
        lds_barrier();
    }
}

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma(const int8_t* __restrict__ mid_a8,
                               const float* __restrict__ mid_amax,
                               const int32_t* __restrict__ mid_suma,
                               const int32_t* __restrict__ off_i32,
                               const int32_t* __restrict__ bucket_eids,
                               const uint32_t* __restrict__ w2_slab,
                               const FitqExpertDesc* __restrict__ descs,
                               const uint16_t* __restrict__ w2_srow_f16,
                               const uint32_t* __restrict__ w2_osigns_u32,
                               uint16_t* __restrict__ y_pair_bf16_out,
                               uint32_t H,
                               uint32_t I,
                               uint32_t rot_out) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = BM / 16u; // 1 M-wave x 8 N-waves (4x/8x weight reuse per FITQ unpack, 0 duplicate unpacks!)
    constexpr int32_t  kC256   = FitqTraits<CT>::kC256;

    const uint32_t e     = static_cast<uint32_t>(bucket_eids[blockIdx.z]);
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> 8 N-waves x 16 cols = 128 cols
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc[ms] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t nt_k    = I >> 4;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const auto lmap        = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t  row_w     = n0 + wave * 16u;
    const uint32_t* w_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < I) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
        uint2 w_cur = (row_w < H && sub_lim > 0u)
            ? fetch_tile_16x16_regs<CT>(w_row_ptr + toff0, lane)
            : make_uint2(0u, 0u);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < H) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                w_nxt = fetch_tile_16x16_regs<CT>(w_row_ptr + toff_n, lane);
            }

            if (row_w < H) {
                const uint2 b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                w_cur = w_nxt;
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(a_frag, b_frag, acc[ms]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val   = (col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < M_TILES; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            const float centered = 256.0f * static_cast<float>(acc[strip][j]) - s_tok_bias[r_loc];
            sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val;
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 4. Single-Launch Concurrent Het MoE `BM = 16` INT8 WMMA (Batched Decode `B >= 8`)
// ============================================================================
// Grid: `(num_n_blocks, ceil(max_rows/16), num_experts)` — 1 launch instead of 7 bucketed
// launches, empty experts early-exit in 1 instruction, 8 N-waves x 1 M-tile (`acc_g/acc_u`
// = 16 VGPRs for `w13`, `acc` = 8 VGPRs for `w2` -> `PRIV=0`), 100% 0-bit-diff with SIMT!

inline constexpr int32_t kFitqWmmaC256Table[7] = {
    FitqTraits<0>::kC256, FitqTraits<1>::kC256, FitqTraits<2>::kC256,
    FitqTraits<3>::kC256, FitqTraits<4>::kC256, FitqTraits<5>::kC256,
    FitqTraits<6>::kC256
};

inline uint32_t fitq_avoid_2048_stall_gz(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t waves_per_blk) {
    const uint64_t per_z = uint64_t(gx) * gy * waves_per_blk;
    if (per_z == 0u || (per_z & 2047u) == 0u) return gz;
    uint32_t g = gz;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint64_t rem = (uint64_t(g) * per_z) & 2047u;
        if (rem > 64u && rem < (2048u - 64u)) break;
        ++g;
    }
    return g;
}

// `kAligned == true` (host-selected iff `H % 128 == 0 && I % 128 == 0`): every N tile (`row_w < I`) and every
// 128-wide K chunk is full, so all `row_w` / `sub_lim` / K-bound checks vanish and the 8 K-steps fully unroll
// with the NEXT chunk's first weight tile fetched during the last K-step (no chunk-boundary load bubble).
// The integer WMMA accumulation order is unchanged => bit-identical to `kAligned == false`.
template <int CT, bool kAligned, bool kOpt = false>
__device__ __forceinline__ void fitq_wmma_bm16_w13_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                         const uint32_t* __restrict__ exp_st,
                                                         int8_t (&sh_x)[2][16][144],
                                                         uint32_t p0,
                                                         uint32_t rows,
                                                         uint32_t H,
                                                         uint32_t I,
                                                         uint32_t row_w,
                                                         uint32_t tid,
                                                         uint32_t lane,
                                                         uint32_t l_idx,
                                                         uint32_t k_half,
                                                         v8i32& acc_g,
                                                         v8i32& acc_u) {
    constexpr uint32_t BK = 128u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_row_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            if (r_loc < rows && (kAligned || (k_off + c_loc) < H)) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
        }
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    if constexpr (kAligned && kOpt) {
        // `MAGNETO_FITQ_BM16_OPT`: 3-deep gate/up weight prefetch ring (tiles `t + 1`, `t + 2`, `t + 3` in flight while tile
        // `t` is consumed). Only 16 acc VGPRs here, so the extra 12 VGPRs stay far below the cap. `nt_tiles = num_k_chunks * 8
        // == nt_k >= 8`. Same (A, B) pairs in the same order => bit-identical int32 accumulators.
        const uint64_t kW       = FitqTraits<CT>::kW;
        const uint32_t nt_tiles = num_k_chunks * 8u;
        uint2 wg_c0 = fetch_tile_16x16_regs<CT>(wg_row_ptr, lane);
        uint2 wu_c0 = fetch_tile_16x16_regs<CT>(wu_row_ptr, lane);
        uint2 wg_c1 = fetch_tile_16x16_regs<CT>(wg_row_ptr + kW, lane);
        uint2 wu_c1 = fetch_tile_16x16_regs<CT>(wu_row_ptr + kW, lane);
        uint2 wg_c2 = fetch_tile_16x16_regs<CT>(wg_row_ptr + 2u * kW, lane);
        uint2 wu_c2 = fetch_tile_16x16_regs<CT>(wu_row_ptr + 2u * kW, lane);
        for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_k_chunks);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t t = kc * 8u + ks;
                uint2 wg_c3 = make_uint2(0u, 0u);
                uint2 wu_c3 = make_uint2(0u, 0u);
                if (t + 3u < nt_tiles) {
                    const uint64_t toff = static_cast<uint64_t>(t + 3u) * kW;
                    wg_c3 = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff, lane);
                    wu_c3 = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff, lane);
                }

                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_c0, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_c0, lmap);
                wg_c0 = wg_c1; wu_c0 = wu_c1;
                wg_c1 = wg_c2; wu_c1 = wu_c2;
                wg_c2 = wg_c3; wu_c2 = wu_c3;
                acc_g = fitq_wmma_i32_iu8(a_frag, bg, acc_g);
                acc_u = fitq_wmma_i32_iu8(a_frag, bu, acc_u);
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
        return;
    }
    if constexpr (kAligned) {
        // `row_w < I` holds for every wave (`n0 < I`, `I % 128 == 0`); `H % 128 == 0` => 8 full K-steps / chunk.
        const uint64_t kW = FitqTraits<CT>::kW;
        uint2 wg_cur = fetch_tile_16x16_regs<CT>(wg_row_ptr, lane);
        uint2 wu_cur = fetch_tile_16x16_regs<CT>(wu_row_ptr, lane);
        for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_k_chunks);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (ks + 1u < 8u || has_next) {
                    const uint64_t toff_n = static_cast<uint64_t>(kc * 8u + ks + 1u) * kW;
                    wg_nxt = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff_n, lane);
                    wu_nxt = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff_n, lane);
                }

                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                acc_g = fitq_wmma_i32_iu8(a_frag, bg, acc_g);
                acc_u = fitq_wmma_i32_iu8(a_frag, bu, acc_u);
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
        return;
    }

    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(8u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        uint2 wg_cur = make_uint2(0u, 0u);
        uint2 wu_cur = make_uint2(0u, 0u);
        if (row_w < I && sub_lim > 0u) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            wg_cur = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff0, lane);
            wu_cur = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff0, lane);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt = make_uint2(0u, 0u);
            uint2 wu_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < I) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                wg_nxt = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff_n, lane);
                wu_nxt = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff_n, lane);
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
            if (row_w < I) {
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                acc_g = fitq_wmma_i32_iu8(a_frag, bg, acc_g);
                acc_u = fitq_wmma_i32_iu8(a_frag, bu, acc_u);
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

// See `fitq_wmma_bm16_w13_kloop`: `kAligned` <=> `H % 128 == 0 && I % 128 == 0` (here `row_w < H` and
// full 128-wide K chunks over `I`).
template <int CT, bool kAligned>
__device__ __forceinline__ void fitq_wmma_bm16_w2_kloop(const int8_t* __restrict__ mid_a8,
                                                        const uint32_t* __restrict__ exp_st,
                                                        int8_t (&sh_x)[2][16][144],
                                                        uint32_t p0,
                                                        uint32_t rows,
                                                        uint32_t H,
                                                        uint32_t I,
                                                        uint32_t row_w,
                                                        uint32_t tid,
                                                        uint32_t lane,
                                                        uint32_t l_idx,
                                                        uint32_t k_half,
                                                        v8i32& acc) {
    constexpr uint32_t BK = 128u;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            if (r_loc < rows && (kAligned || (k_off + c_loc) < I)) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
        }
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    if constexpr (kAligned) {
        const uint64_t kW = FitqTraits<CT>::kW;
        uint2 w_cur = fetch_tile_16x16_regs<CT>(w_row_ptr, lane);
        for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_k_chunks);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint2 w_nxt = make_uint2(0u, 0u);
                if (ks + 1u < 8u || has_next) {
                    const uint64_t toff_n = static_cast<uint64_t>(kc * 8u + ks + 1u) * kW;
                    w_nxt = fetch_tile_16x16_regs<CT>(w_row_ptr + toff_n, lane);
                }

                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
                const uint2 b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                w_cur = w_nxt;
                acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
        return;
    }

    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(8u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        uint2 w_cur = make_uint2(0u, 0u);
        if (row_w < H && sub_lim > 0u) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            w_cur = fetch_tile_16x16_regs<CT>(w_row_ptr + toff0, lane);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < H) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                w_nxt = fetch_tile_16x16_regs<CT>(w_row_ptr + toff_n, lane);
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
            if (row_w < H) {
                const uint2 b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                w_cur = w_nxt;
                acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm16_all(const int8_t* __restrict__ a_sorted_i8,
                                         const float* __restrict__ amax_sorted_f32,
                                         const int32_t* __restrict__ suma_sorted_i32,
                                         const float* __restrict__ wts_sorted_f32,
                                         const int32_t* __restrict__ off_i32,
                                         const uint32_t* __restrict__ w13_slab,
                                         const FitqExpertDesc* __restrict__ descs,
                                         const uint16_t* __restrict__ w13_srow_f16,
                                         const uint32_t* __restrict__ w13_osigns_u32,
                                         uint16_t* __restrict__ mid_bf16_out,
                                         uint32_t H,
                                         uint32_t I,
                                         uint32_t rot_out,
                                         float gate_cap,
                                         float up_cap,
                                         uint32_t act,
                                         uint32_t num_experts) {
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t e = blockIdx.z;
    if (e >= num_experts) return;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        struct {
            float g[16][128];
            float u[16][128];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    // Aligned fast path: every N tile / K chunk is full (no `row_w < I`, `sub_lim`, K-bound or `g_col < I` checks).
    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        switch (ct) {
            case 0u: fitq_wmma_bm16_w13_kloop<0, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 1u: fitq_wmma_bm16_w13_kloop<1, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 2u: fitq_wmma_bm16_w13_kloop<2, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 3u: fitq_wmma_bm16_w13_kloop<3, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 4u: fitq_wmma_bm16_w13_kloop<4, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 5u: fitq_wmma_bm16_w13_kloop<5, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 6u: fitq_wmma_bm16_w13_kloop<6, true>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            default: break;
        }
    } else {
        switch (ct) {
            case 0u: fitq_wmma_bm16_w13_kloop<0, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 1u: fitq_wmma_bm16_w13_kloop<1, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 2u: fitq_wmma_bm16_w13_kloop<2, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 3u: fitq_wmma_bm16_w13_kloop<3, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 4u: fitq_wmma_bm16_w13_kloop<4, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 5u: fitq_wmma_bm16_w13_kloop<5, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 6u: fitq_wmma_bm16_w13_kloop<6, false>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            default: break;
        }
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `I % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = aligned && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 7u) == 0u);

    // Hoist this lane's 8 token scales / biases (rows `k_half*8 + j`) into registers once (written before the K loop).
    float ts_r[8];
    float tb_r[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ts_r[j] = s_tok_scale[k_half * 8u + j];
        tb_r[j] = s_tok_bias[k_half * 8u + j];
    }

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[j]) - tb_r[j]) * ts_r[j] * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[j]) - tb_r[j]) * ts_r[j] * su_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
            wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
            const float wt = s_wt[r_sub];
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_sub) * I + n0 + col4;
            if (vec_store) {
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    float vg = sh.epi.g[r_sub][col4 + i];
                    float vu = sh.epi.u[r_sub][col4 + i];
                    if (rot_out > 1u) {
                        vg *= fitq_sign_at(os_e, g_col);
                        vu *= fitq_sign_at(os_e, I + g_col);
                    }
                    o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                }
                *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma_bm16_all(const int8_t* __restrict__ mid_a8,
                                        const float* __restrict__ mid_amax,
                                        const int32_t* __restrict__ mid_suma,
                                        const int32_t* __restrict__ off_i32,
                                        const uint32_t* __restrict__ w2_slab,
                                        const FitqExpertDesc* __restrict__ descs,
                                        const uint16_t* __restrict__ w2_srow_f16,
                                        const uint32_t* __restrict__ w2_osigns_u32,
                                        uint16_t* __restrict__ y_pair_bf16_out,
                                        uint32_t H,
                                        uint32_t I,
                                        uint32_t rot_out,
                                        uint32_t num_experts) {
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t e = blockIdx.z;
    if (e >= num_experts) return;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        float  epi[16][128];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    // Aligned fast path: every N tile / K chunk is full (no `row_w < H`, `sub_lim`, K-bound or `g_col < H` checks).
    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        switch (ct) {
            case 0u: fitq_wmma_bm16_w2_kloop<0, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 1u: fitq_wmma_bm16_w2_kloop<1, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 2u: fitq_wmma_bm16_w2_kloop<2, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 3u: fitq_wmma_bm16_w2_kloop<3, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 4u: fitq_wmma_bm16_w2_kloop<4, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 5u: fitq_wmma_bm16_w2_kloop<5, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 6u: fitq_wmma_bm16_w2_kloop<6, true>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            default: break;
        }
    } else {
        switch (ct) {
            case 0u: fitq_wmma_bm16_w2_kloop<0, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 1u: fitq_wmma_bm16_w2_kloop<1, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 2u: fitq_wmma_bm16_w2_kloop<2, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 3u: fitq_wmma_bm16_w2_kloop<3, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 4u: fitq_wmma_bm16_w2_kloop<4, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 5u: fitq_wmma_bm16_w2_kloop<5, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 6u: fitq_wmma_bm16_w2_kloop<6, false>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
            default: break;
        }
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val = (aligned || col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `H % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = aligned && ((reinterpret_cast<uintptr_t>(y_pair_bf16_out) & 7u) == 0u);

    // Hoist this lane's 8 token scales / biases (rows `k_half*8 + j`) into registers once.
    float ts_r[8];
    float tb_r[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ts_r[j] = s_tok_scale[k_half * 8u + j];
        tb_r[j] = s_tok_bias[k_half * 8u + j];
    }

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float centered = 256.0f * static_cast<float>(acc[j]) - tb_r[j];
            sh.epi[r_sub][c_loc] = centered * ts_r[j] * sr_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_sub) * H + n0 + col4;
            if (vec_store) {
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    float v = sh.epi[r_sub][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                    o[i] = static_cast<uint32_t>(f2bf_rne(v));
                }
                *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4b. Single-Launch Concurrent Low-VGPR Het MoE Prefill WMMA (`BM=32 w13`, `BM=64 w2`)
// ============================================================================

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm32_w13_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                         const uint32_t* __restrict__ exp_st,
                                                         int8_t (&sh_x)[2][32][80],
                                                         uint32_t p0,
                                                         uint32_t rows,
                                                         uint32_t H,
                                                         uint32_t I,
                                                         uint32_t row_w,
                                                         uint32_t tid,
                                                         uint32_t lane,
                                                         uint32_t l_idx,
                                                         uint32_t k_half,
                                                         v8i32 acc_g[2],
                                                         v8i32 acc_u[2]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t* wg_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (k_off + c_loc) < H) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
        }
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_kc = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_kc);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
        uint2 wg_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wg_ptr + toff0, lane) : make_uint2(0u, 0u);
        uint2 wu_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wu_ptr + toff0, lane) : make_uint2(0u, 0u);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt = make_uint2(0u, 0u), wu_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < I) {
                const uint64_t toff_n = toff0 + static_cast<uint64_t>(ks + 1u) * FitqTraits<CT>::kW;
                wg_nxt = fetch_tile_16x16_regs<CT>(wg_ptr + toff_n, lane);
                wu_nxt = fetch_tile_16x16_regs<CT>(wu_ptr + toff_n, lane);
            }

            if (row_w < I) {
                const uint2 a0 = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
                const uint2 a1 = *reinterpret_cast<const uint2*>(&sh_x[buf][16u + l_idx][k_sub_off]);
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                acc_g[0] = fitq_wmma_i32_iu8(a0, bg, acc_g[0]);
                acc_u[0] = fitq_wmma_i32_iu8(a0, bu, acc_u[0]);
                acc_g[1] = fitq_wmma_i32_iu8(a1, bg, acc_g[1]);
                acc_u[1] = fitq_wmma_i32_iu8(a1, bu, acc_u[1]);
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm32_all(const int8_t* __restrict__ a_sorted_i8,
                                         const float* __restrict__ amax_sorted_f32,
                                         const int32_t* __restrict__ suma_sorted_i32,
                                         const float* __restrict__ wts_sorted_f32,
                                         const int32_t* __restrict__ off_i32,
                                         const uint32_t* __restrict__ w13_slab,
                                         const FitqExpertDesc* __restrict__ descs,
                                         const uint16_t* __restrict__ w13_srow_f16,
                                         const uint32_t* __restrict__ w13_osigns_u32,
                                         uint16_t* __restrict__ mid_bf16_out,
                                         uint32_t H,
                                         uint32_t I,
                                         uint32_t rot_out,
                                         float gate_cap,
                                         float up_cap,
                                         uint32_t act,
                                         uint32_t num_experts) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 128u;

    const uint32_t e = blockIdx.z;
    if (e >= num_experts) return;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> 8 N-waves x 16 cols (1x8 layout, 2x weight reuse, 0 dup unpacks!)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        int8_t x[2][32][80]; // 5 KiB
        struct {
            float g[16][128];
            float u[16][128];
        } epi;               // 16 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    v8i32 acc_u[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    switch (ct) {
        case 0u: fitq_wmma_bm32_w13_kloop<0>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 1u: fitq_wmma_bm32_w13_kloop<1>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 2u: fitq_wmma_bm32_w13_kloop<2>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 3u: fitq_wmma_bm32_w13_kloop<3>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 4u: fitq_wmma_bm32_w13_kloop<4>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 5u: fitq_wmma_bm32_w13_kloop<5>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 6u: fitq_wmma_bm32_w13_kloop<6>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        default: break;
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val   = (col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val   = (col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;
    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < 2u; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            const float ts = s_tok_scale[r_loc];
            const float tb = s_tok_bias[r_loc];
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[strip][j]) - tb) * ts * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[strip][j]) - tb) * ts * su_val;
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                    }
                }
            }
        }
        lds_barrier();
    }
}

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm64_w2_kloop(const int8_t* __restrict__ mid_a8,
                                                        const uint32_t* __restrict__ exp_st,
                                                        int8_t (&sh_x)[2][64][80],
                                                        uint32_t p0,
                                                        uint32_t rows,
                                                        uint32_t H,
                                                        uint32_t I,
                                                        uint32_t row_w,
                                                        uint32_t tid,
                                                        uint32_t lane,
                                                        uint32_t l_idx,
                                                        uint32_t k_half,
                                                        v8i32 acc[4]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        if (r_loc < rows && (k_off + c_loc) < I) {
            return *reinterpret_cast<const uint4*>(
                mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_kc = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_kc);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
        uint2 w_cur = (row_w < H && sub_lim > 0u)
            ? fetch_tile_16x16_regs<CT>(w_ptr + toff0, lane)
            : make_uint2(0u, 0u);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);
            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < H) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                w_nxt = fetch_tile_16x16_regs<CT>(w_ptr + toff_n, lane);
            }
            if (row_w < H) {
                const uint2 bf = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                w_cur = w_nxt;
                #pragma unroll
                for (uint32_t ms = 0u; ms < 4u; ++ms) {
                    const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(af, bf, acc[ms]);
                }
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma_bm64_all(const int8_t* __restrict__ mid_a8,
                                        const float* __restrict__ mid_amax,
                                        const int32_t* __restrict__ mid_suma,
                                        const int32_t* __restrict__ off_i32,
                                        const uint32_t* __restrict__ w2_slab,
                                        const FitqExpertDesc* __restrict__ descs,
                                        const uint16_t* __restrict__ w2_srow_f16,
                                        const uint32_t* __restrict__ w2_osigns_u32,
                                        uint16_t* __restrict__ y_pair_bf16_out,
                                        uint32_t H,
                                        uint32_t I,
                                        uint32_t rot_out,
                                        uint32_t num_experts) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;

    const uint32_t e = blockIdx.z;
    if (e >= num_experts) return;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7 -> 1x8 layout (4x weight reuse, 0 dup unpacks!)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        int8_t x[2][64][80]; // 10 KiB
        float  epi[16][128]; // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[4] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0},
                    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    switch (ct) {
        case 0u: fitq_wmma_bm64_w2_kloop<0>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 1u: fitq_wmma_bm64_w2_kloop<1>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 2u: fitq_wmma_bm64_w2_kloop<2>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 3u: fitq_wmma_bm64_w2_kloop<3>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 4u: fitq_wmma_bm64_w2_kloop<4>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 5u: fitq_wmma_bm64_w2_kloop<5>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 6u: fitq_wmma_bm64_w2_kloop<6>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        default: break;
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val   = (col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < 4u; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const uint32_t r_loc = strip * 16u + r_sub;
            const float centered = 256.0f * static_cast<float>(acc[strip][j]) - s_tok_bias[r_loc];
            sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val;
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 4e. Tile-Indexed Single-Launch Het MoE INT8 WMMA (`k_fitq_moe_build_tiles` + 4 `*_tiled` kernels)
// ============================================================================
// `k_fitq_moe_build_tiles` compacts every non-empty (expert, BM-row tile) of `off_i32 [E + 1]` into
// `tile_desc_u32[] = (e << 16) | (j * BM)` and writes `*num_tiles_u32`. The GEMM kernels then run a dense
// `(gx, max_tiles)` grid: block `blockIdx.y` is tile `tidx` and the (few) padding blocks beyond `*num_tiles_u32`
// (the `fitq_avoid_2048_stall_gz` pad) leave in their first instruction. The per-tile math is the exact same
// code as the `*_all` kernels => 0-bit-diff vs the (gx, gy, E)-grid launches.

__global__ __launch_bounds__(256, 1)
void k_fitq_moe_build_tiles(const int32_t* __restrict__ off_i32,
                            uint32_t* __restrict__ tile_desc_u32,
                            uint32_t* __restrict__ num_tiles_u32,
                            uint32_t num_experts,
                            uint32_t BM) {
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_chunk_total;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    // `num_experts` is a kernel argument => the chunk loop is block-uniform and every thread hits every barrier.
    uint32_t running_total = 0u;
    for (uint32_t e_base = 0u; e_base < num_experts; e_base += 256u) {
        const uint32_t e = e_base + tid;
        uint32_t nt = 0u;
        if (e < num_experts) {
            const uint32_t s0  = static_cast<uint32_t>(off_i32[e]);
            const uint32_t s1  = static_cast<uint32_t>(off_i32[e + 1u]);
            const uint32_t cnt = (s1 > s0) ? (s1 - s0) : 0u;
            nt = (cnt + BM - 1u) / BM;
        }

        // Intra-wave inclusive scan (Hillis-Steele via `__shfl_up`).
        uint32_t incl = nt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t t = __shfl_up(incl, d, 32);
            if (lane >= d) incl += t;
        }
        if (lane == 31u) s_wave_sum[wave] = incl;
        lds_barrier();

        // Wave 0 turns the 8 wave totals into exclusive wave offsets + the chunk total.
        if (wave == 0u) {
            const uint32_t ws = (lane < 8u) ? s_wave_sum[lane] : 0u;
            uint32_t wincl = ws;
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
        lds_barrier(); // `s_wave_sum` / `s_chunk_total` are reused by the next chunk
    }
    if (tid == 0u) *num_tiles_u32 = running_total;
}

template <bool kAligned, bool kOpt = false>
__device__ __forceinline__ void fitq_dispatch_bm16_w13(uint32_t ct,
                                                       const int8_t* __restrict__ a_sorted_i8,
                                                       const uint32_t* __restrict__ exp_st,
                                                       int8_t (&sh_x)[2][16][144],
                                                       uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                       uint32_t row_w, uint32_t tid, uint32_t lane,
                                                       uint32_t l_idx, uint32_t k_half,
                                                       v8i32& acc_g, v8i32& acc_u) {
    switch (ct) {
        case 0u: fitq_wmma_bm16_w13_kloop<0, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 1u: fitq_wmma_bm16_w13_kloop<1, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 2u: fitq_wmma_bm16_w13_kloop<2, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 3u: fitq_wmma_bm16_w13_kloop<3, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 4u: fitq_wmma_bm16_w13_kloop<4, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 5u: fitq_wmma_bm16_w13_kloop<5, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 6u: fitq_wmma_bm16_w13_kloop<6, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        default: break;
    }
}

template <bool kAligned>
__device__ __forceinline__ void fitq_dispatch_bm16_w2(uint32_t ct,
                                                      const int8_t* __restrict__ mid_a8,
                                                      const uint32_t* __restrict__ exp_st,
                                                      int8_t (&sh_x)[2][16][144],
                                                      uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                      uint32_t row_w, uint32_t tid, uint32_t lane,
                                                      uint32_t l_idx, uint32_t k_half,
                                                      v8i32& acc) {
    switch (ct) {
        case 0u: fitq_wmma_bm16_w2_kloop<0, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 1u: fitq_wmma_bm16_w2_kloop<1, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 2u: fitq_wmma_bm16_w2_kloop<2, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 3u: fitq_wmma_bm16_w2_kloop<3, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 4u: fitq_wmma_bm16_w2_kloop<4, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 5u: fitq_wmma_bm16_w2_kloop<5, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 6u: fitq_wmma_bm16_w2_kloop<6, kAligned>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        default: break;
    }
}

// BM = 32 `w13` K-loop with the `kAligned` fast path (`H % 128 == 0 && I % 128 == 0`): no `row_w < I` / `sub_lim` /
// K-bound checks, the 4 K-steps of a 64-wide chunk fully unroll and the NEXT chunk's first weight tiles are fetched
// during the last K-step (no chunk-boundary bubble). Integer accumulation order is unchanged => bit-identical.
template <int CT, bool kAligned>
__device__ __forceinline__ void fitq_wmma_bm32_w13_tiled_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                               const uint32_t* __restrict__ exp_st,
                                                               int8_t (&sh_x)[2][32][80],
                                                               uint32_t p0,
                                                               uint32_t rows,
                                                               uint32_t H,
                                                               uint32_t I,
                                                               uint32_t row_w,
                                                               uint32_t tid,
                                                               uint32_t lane,
                                                               uint32_t l_idx,
                                                               uint32_t k_half,
                                                               v8i32 acc_g[2],
                                                               v8i32 acc_u[2]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t* wg_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (kAligned || (k_off + c_loc) < H)) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
        }
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_kc = (H + BK - 1u) / BK;
    if constexpr (kAligned) {
        const uint64_t kW = FitqTraits<CT>::kW;
        uint2 wg_cur = fetch_tile_16x16_regs<CT>(wg_ptr, lane);
        uint2 wu_cur = fetch_tile_16x16_regs<CT>(wu_ptr, lane);
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (ks + 1u < 4u || has_next) {
                    const uint64_t toff_n = static_cast<uint64_t>(kc * 4u + ks + 1u) * kW;
                    wg_nxt = fetch_tile_16x16_regs<CT>(wg_ptr + toff_n, lane);
                    wu_nxt = fetch_tile_16x16_regs<CT>(wu_ptr + toff_n, lane);
                }

                const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                const uint2 a0 = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
                const uint2 a1 = *reinterpret_cast<const uint2*>(&sh_x[buf][16u + l_idx][k_sub_off]);
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                acc_g[0] = fitq_wmma_i32_iu8(a0, bg, acc_g[0]);
                acc_u[0] = fitq_wmma_i32_iu8(a0, bu, acc_u[0]);
                acc_g[1] = fitq_wmma_i32_iu8(a1, bg, acc_g[1]);
                acc_u[1] = fitq_wmma_i32_iu8(a1, bu, acc_u[1]);
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    } else {
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t k_base   = kc * BK;
            const uint32_t next_buf = buf ^ 1u;
            const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            uint2 wg_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wg_ptr + toff0, lane) : make_uint2(0u, 0u);
            uint2 wu_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wu_ptr + toff0, lane) : make_uint2(0u, 0u);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 wg_nxt = make_uint2(0u, 0u), wu_nxt = make_uint2(0u, 0u);
                if (ks + 1u < sub_lim && row_w < I) {
                    const uint64_t toff_n = toff0 + static_cast<uint64_t>(ks + 1u) * FitqTraits<CT>::kW;
                    wg_nxt = fetch_tile_16x16_regs<CT>(wg_ptr + toff_n, lane);
                    wu_nxt = fetch_tile_16x16_regs<CT>(wu_ptr + toff_n, lane);
                }

                if (row_w < I) {
                    const uint2 a0 = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
                    const uint2 a1 = *reinterpret_cast<const uint2*>(&sh_x[buf][16u + l_idx][k_sub_off]);
                    const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                    const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                    wg_cur = wg_nxt;
                    wu_cur = wu_nxt;
                    acc_g[0] = fitq_wmma_i32_iu8(a0, bg, acc_g[0]);
                    acc_u[0] = fitq_wmma_i32_iu8(a0, bu, acc_u[0]);
                    acc_g[1] = fitq_wmma_i32_iu8(a1, bg, acc_g[1]);
                    acc_u[1] = fitq_wmma_i32_iu8(a1, bu, acc_u[1]);
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    }
}

// BM = 64 `w2` K-loop with the `kAligned` fast path (`H % 128 == 0 && I % 128 == 0`), see above.
template <int CT, bool kAligned, bool kOpt = false>
__device__ __forceinline__ void fitq_wmma_bm64_w2_tiled_kloop(const int8_t* __restrict__ mid_a8,
                                                              const uint32_t* __restrict__ exp_st,
                                                              int8_t (&sh_x)[2][64][80],
                                                              uint32_t p0,
                                                              uint32_t rows,
                                                              uint32_t H,
                                                              uint32_t I,
                                                              uint32_t row_w,
                                                              uint32_t tid,
                                                              uint32_t lane,
                                                              uint32_t l_idx,
                                                              uint32_t k_half,
                                                              v8i32 acc[4]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        if (r_loc < rows && (kAligned || (k_off + c_loc) < I)) {
            return *reinterpret_cast<const uint4*>(
                mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_kc = (I + BK - 1u) / BK;
    if constexpr (kAligned && kOpt) {
        // `MAGNETO_FITQ_BM64_OPT`: 2-stage weight prefetch (tile `t + 2` is in flight while tile `t` is unpacked /
        // consumed). `kAligned` => `num_kc * 4 == nt_k >= 4`, so tiles 0 / 1 always exist. Every (A, B) tile pair is
        // still accumulated exactly once in the same order => bit-identical int32 accumulators.
        const uint64_t kW       = FitqTraits<CT>::kW;
        const uint32_t nt_tiles = num_kc * 4u;
        uint2 w_c0 = fetch_tile_16x16_regs<CT>(w_ptr, lane);
        uint2 w_c1 = fetch_tile_16x16_regs<CT>(w_ptr + kW, lane);
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t t = kc * 4u + ks;
                uint2 w_c2 = make_uint2(0u, 0u);
                if (t + 2u < nt_tiles) w_c2 = fetch_tile_16x16_regs<CT>(w_ptr + static_cast<uint64_t>(t + 2u) * kW, lane);

                const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                const uint2 bf = unpack_tile_16x16_regs<CT>(w_c0, lmap);
                w_c0 = w_c1;
                w_c1 = w_c2;
                #pragma unroll
                for (uint32_t ms = 0u; ms < 4u; ++ms) {
                    const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(af, bf, acc[ms]);
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    } else if constexpr (kAligned) {
        const uint64_t kW = FitqTraits<CT>::kW;
        uint2 w_cur = fetch_tile_16x16_regs<CT>(w_ptr, lane);
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint2 w_nxt = make_uint2(0u, 0u);
                if (ks + 1u < 4u || has_next) {
                    const uint64_t toff_n = static_cast<uint64_t>(kc * 4u + ks + 1u) * kW;
                    w_nxt = fetch_tile_16x16_regs<CT>(w_ptr + toff_n, lane);
                }

                const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                const uint2 bf = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                w_cur = w_nxt;
                #pragma unroll
                for (uint32_t ms = 0u; ms < 4u; ++ms) {
                    const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(af, bf, acc[ms]);
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    } else {
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t k_base   = kc * BK;
            const uint32_t next_buf = buf ^ 1u;
            const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            uint2 w_cur = (row_w < H && sub_lim > 0u)
                ? fetch_tile_16x16_regs<CT>(w_ptr + toff0, lane)
                : make_uint2(0u, 0u);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                uint2 w_nxt = make_uint2(0u, 0u);
                if (ks + 1u < sub_lim && row_w < H) {
                    const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                    w_nxt = fetch_tile_16x16_regs<CT>(w_ptr + toff_n, lane);
                }
                if (row_w < H) {
                    const uint2 bf = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                    w_cur = w_nxt;
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < 4u; ++ms) {
                        const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                        acc[ms] = fitq_wmma_i32_iu8(af, bf, acc[ms]);
                    }
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    }
}

template <bool kAligned>
__device__ __forceinline__ void fitq_dispatch_bm32_w13(uint32_t ct,
                                                       const int8_t* __restrict__ a_sorted_i8,
                                                       const uint32_t* __restrict__ exp_st,
                                                       int8_t (&sh_x)[2][32][80],
                                                       uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                       uint32_t row_w, uint32_t tid, uint32_t lane,
                                                       uint32_t l_idx, uint32_t k_half,
                                                       v8i32 acc_g[2], v8i32 acc_u[2]) {
    switch (ct) {
        case 0u: fitq_wmma_bm32_w13_tiled_kloop<0, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 1u: fitq_wmma_bm32_w13_tiled_kloop<1, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 2u: fitq_wmma_bm32_w13_tiled_kloop<2, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 3u: fitq_wmma_bm32_w13_tiled_kloop<3, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 4u: fitq_wmma_bm32_w13_tiled_kloop<4, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 5u: fitq_wmma_bm32_w13_tiled_kloop<5, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 6u: fitq_wmma_bm32_w13_tiled_kloop<6, kAligned>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        default: break;
    }
}

template <bool kAligned, bool kOpt = false>
__device__ __forceinline__ void fitq_dispatch_bm64_w2(uint32_t ct,
                                                      const int8_t* __restrict__ mid_a8,
                                                      const uint32_t* __restrict__ exp_st,
                                                      int8_t (&sh_x)[2][64][80],
                                                      uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                      uint32_t row_w, uint32_t tid, uint32_t lane,
                                                      uint32_t l_idx, uint32_t k_half,
                                                      v8i32 acc[4]) {
    switch (ct) {
        case 0u: fitq_wmma_bm64_w2_tiled_kloop<0, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 1u: fitq_wmma_bm64_w2_tiled_kloop<1, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 2u: fitq_wmma_bm64_w2_tiled_kloop<2, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 3u: fitq_wmma_bm64_w2_tiled_kloop<3, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 4u: fitq_wmma_bm64_w2_tiled_kloop<4, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 5u: fitq_wmma_bm64_w2_tiled_kloop<5, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 6u: fitq_wmma_bm64_w2_tiled_kloop<6, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        default: break;
    }
}

// ----------------------------------------------------------------------------
// 4e'. Low-row direct-register SIMT fast path for `bm16_tiled` (`rows <= kFitqSimtMaxRows`)
// ----------------------------------------------------------------------------
// At decode-batch `c = 16` (128 pairs over 256 experts) ~95% of the active (expert, tile) blocks own only 1..3
// rows, yet the `BM = 16` WMMA path zero-pads 13..15 rows and round-trips a `16 x 128` fp32 LDS epilogue.
// This path (block-uniform: depends only on kernel args + the tile descriptor) instead
//   * stages ONLY the `rows` activation rows once into LDS (single barrier, no per-chunk barriers),
//   * keeps the FITQ weight tile decode in registers exactly like the WMMA path (same `fetch/unpack` helpers, so
//     lane (n = lane & 15, k_half = lane >> 4) owns the 8 u8 weights of output row `row_w + n`, K bytes
//     `[tile*16 + k_half*8, +8)`), runs `v_dot4_i32_iu8` (signed A x UNSIGNED B => `fitq_sudot4`, NOT sdot4) per row,
//   * pipelines `D` weight tiles ahead (no per-chunk barrier => a deeper global-latency ring than the WMMA loop),
//   * sums the two `k_half` int32 partials with one `__shfl_xor(.., 16)` (wrapping int32 => bit-identical to WMMA),
//   * writes only `rows x 128` fp32 to LDS for the shared-structure Hadamard / SiTU / BF16 epilogue.
// The float epilogue expressions are copied verbatim from the WMMA path.
inline constexpr uint32_t kFitqSimtMaxRows = 4u;
inline constexpr uint32_t kFitqSimtKCapW13 = 2304u; // max hidden size H (K of w13)  => 4 x 2304 B = 9 KiB
inline constexpr uint32_t kFitqSimtKCapW2  = 1536u; // max inter size I  (K of w2)   => 4 x 1536 B = 6 KiB

// Block-uniform eligibility of a `bm16_tiled` (expert, row-tile) block for the SIMT path. The SAME predicate gates the
// split SIMT kernels (run iff true) and the WMMA kernels (skip iff true while split-SIMT is enabled), so exactly one
// of the two back-to-back launches processes every block (fixed upper-bound grid, HipGraph-safe).
__device__ __forceinline__ bool fitq_bm16_w13_simt_eligible(uint32_t simt_max_rows, uint32_t H, uint32_t I,
                                                            uint32_t rows) {
    return simt_max_rows != 0u && (((H | I) & 127u) == 0u) && H >= 128u && H <= kFitqSimtKCapW13 &&
           rows <= min(simt_max_rows, kFitqSimtMaxRows);
}
__device__ __forceinline__ bool fitq_bm16_w2_simt_eligible(uint32_t simt_max_rows, uint32_t H, uint32_t I,
                                                           uint32_t rows) {
    return simt_max_rows != 0u && (((H | I) & 127u) == 0u) && I >= 128u && I <= kFitqSimtKCapW2 &&
           rows <= min(simt_max_rows, kFitqSimtMaxRows);
}

struct FitqSimtLdsW13 {
    alignas(16) int8_t a[kFitqSimtMaxRows][kFitqSimtKCapW13];
    float g[kFitqSimtMaxRows][128];
    float u[kFitqSimtMaxRows][128];
};

struct FitqSimtLdsW2 {
    alignas(16) int8_t a[kFitqSimtMaxRows][kFitqSimtKCapW2];
    float y[kFitqSimtMaxRows][128];
};

// Cooperative stage of `rows (<= 4)` activation rows (`K % 16 == 0`) into LDS `sh_a[r * stride + c]`.
// Block-uniform entry; the lane-dependent trip count contains NO barrier.
__device__ __forceinline__ void fitq_simt_stage_a(int8_t* __restrict__ sh_a,
                                                  uint32_t stride,
                                                  const int8_t* __restrict__ src,
                                                  uint32_t p0,
                                                  uint32_t rows,
                                                  uint32_t K,
                                                  uint32_t tid) {
    const uint32_t vpr = K >> 4; // 16-byte vectors per row
    const uint32_t nv  = rows * vpr;
    for (uint32_t v = tid; v < nv; v += 256u) {
        const uint32_t r = v / vpr;
        const uint32_t c = (v - r * vpr) << 4;
        *reinterpret_cast<uint4*>(sh_a + static_cast<uint64_t>(r) * stride + c) =
            *reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(p0 + r) * K + c);
    }
}

// `w13` K-loop: gate + up weight tiles of 16 output rows, `D`-deep register ring over the 16-wide K tiles.
// `H % 128 == 0` (=> `nt_k % 8 == 0 >= 8 >= D`) is guaranteed by the caller, so the `ks` unroll (and thus the ring
// slot `ks % D`) is compile-time and no K-bound checks are needed. `g[4]` / `u[4]` are only indexed by constants.
template <int CT, uint32_t D, uint32_t kRows>
__device__ __forceinline__ void fitq_simt_w13_kloop(const int8_t* __restrict__ sh_a,
                                                    const uint32_t* __restrict__ exp_st,
                                                    uint32_t H,
                                                    uint32_t I,
                                                    uint32_t row_w,
                                                    uint32_t lane,
                                                    uint32_t k_half,
                                                    uint32_t rows,
                                                    int32_t (&g)[kRows],
                                                    int32_t (&u)[kRows]) {
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* wu_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * kW;

    uint2 rg[D];
    uint2 ru[D];
    #pragma unroll
    for (uint32_t s = 0u; s < D; ++s) {
        rg[s] = fetch_tile_16x16_regs<CT>(wg_ptr + static_cast<uint64_t>(s) * kW, lane);
        ru[s] = fetch_tile_16x16_regs<CT>(wu_ptr + static_cast<uint64_t>(s) * kW, lane);
    }

    const uint32_t num_kc = nt_k >> 3;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t s  = ks % D;
            const uint32_t t  = kc * 8u + ks;
            const uint32_t tn = t + D;
            const uint2 bg = unpack_tile_16x16_regs<CT>(rg[s], lmap);
            const uint2 bu = unpack_tile_16x16_regs<CT>(ru[s], lmap);
            if (tn < nt_k) {
                rg[s] = fetch_tile_16x16_regs<CT>(wg_ptr + static_cast<uint64_t>(tn) * kW, lane);
                ru[s] = fetch_tile_16x16_regs<CT>(wu_ptr + static_cast<uint64_t>(tn) * kW, lane);
            }
            const uint32_t koff = t * 16u + (k_half << 3);
            #pragma unroll
            for (uint32_t r = 0u; r < kRows; ++r) {
                if (kRows < kFitqSimtMaxRows || r < rows) { // `kRows < max` => `rows == kRows` exactly (no guard)
                    const uint2 a = *reinterpret_cast<const uint2*>(sh_a + r * kFitqSimtKCapW13 + koff);
                    g[r] = fitq_sudot4(a.y, bg.y, fitq_sudot4(a.x, bg.x, g[r]));
                    u[r] = fitq_sudot4(a.y, bu.y, fitq_sudot4(a.x, bu.x, u[r]));
                }
            }
        }
    }
}

// `w2` K-loop: one weight tile of 16 output rows (`row_w .. row_w + 15`), `D`-deep register ring over K = I.
template <int CT, uint32_t D, uint32_t kRows>
__device__ __forceinline__ void fitq_simt_w2_kloop(const int8_t* __restrict__ sh_a,
                                                   const uint32_t* __restrict__ exp_st,
                                                   uint32_t I,
                                                   uint32_t row_w,
                                                   uint32_t lane,
                                                   uint32_t k_half,
                                                   uint32_t rows,
                                                   int32_t (&acc)[kRows]) {
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;

    uint2 rw[D];
    #pragma unroll
    for (uint32_t s = 0u; s < D; ++s) {
        rw[s] = fetch_tile_16x16_regs<CT>(w_ptr + static_cast<uint64_t>(s) * kW, lane);
    }

    const uint32_t num_kc = nt_k >> 3;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t s  = ks % D;
            const uint32_t t  = kc * 8u + ks;
            const uint32_t tn = t + D;
            const uint2 b = unpack_tile_16x16_regs<CT>(rw[s], lmap);
            if (tn < nt_k) {
                rw[s] = fetch_tile_16x16_regs<CT>(w_ptr + static_cast<uint64_t>(tn) * kW, lane);
            }
            const uint32_t koff = t * 16u + (k_half << 3);
            #pragma unroll
            for (uint32_t r = 0u; r < kRows; ++r) {
                if (kRows < kFitqSimtMaxRows || r < rows) {
                    const uint2 a = *reinterpret_cast<const uint2*>(sh_a + r * kFitqSimtKCapW2 + koff);
                    acc[r] = fitq_sudot4(a.y, b.y, fitq_sudot4(a.x, b.x, acc[r]));
                }
            }
        }
    }
}

// Whole-tile SIMT `w13` path (`1 <= rows <= 4`, `H % 128 == 0 && I % 128 == 0`, `128 <= H <= kFitqSimtKCapW13`).
// MUST be entered block-uniformly: it contains exactly 2 `lds_barrier()`s, both outside any divergent branch.
template <uint32_t kRows, uint32_t D>
__device__ __forceinline__ void fitq_bm16_w13_simt_tile(const int8_t* __restrict__ a_sorted_i8,
                                                        const float* __restrict__ amax_sorted_f32,
                                                        const int32_t* __restrict__ suma_sorted_i32,
                                                        const float* __restrict__ wts_sorted_f32,
                                                        const uint32_t* __restrict__ exp_st,
                                                        const uint16_t* __restrict__ w13_srow_f16,
                                                        const uint32_t* __restrict__ w13_osigns_u32,
                                                        uint16_t* __restrict__ mid_bf16_out,
                                                        FitqSimtLdsW13& sh,
                                                        uint32_t e,
                                                        uint32_t ct,
                                                        float unit,
                                                        uint32_t p0,
                                                        uint32_t rows,
                                                        uint32_t H,
                                                        uint32_t I,
                                                        uint32_t n0,
                                                        uint32_t rot_out,
                                                        float gate_cap,
                                                        float up_cap,
                                                        uint32_t act) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = n0 + wave * 16u;
    const uint32_t N2     = I * 2u;

    fitq_simt_stage_a(&sh.a[0][0], kFitqSimtKCapW13, a_sorted_i8, p0, rows, H, tid);
    lds_barrier();

    int32_t g[kRows];
    int32_t u[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) { g[r] = 0; u[r] = 0; }
    const int8_t* sh_a = &sh.a[0][0];
    switch (ct) {
        case 0u: fitq_simt_w13_kloop<0, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        case 1u: fitq_simt_w13_kloop<1, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        case 2u: fitq_simt_w13_kloop<2, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        case 3u: fitq_simt_w13_kloop<3, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        case 4u: fitq_simt_w13_kloop<4, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        case 5u: fitq_simt_w13_kloop<5, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        case 6u: fitq_simt_w13_kloop<6, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u); break;
        default: break;
    }

    // Combine the two K halves (lane l and l + 16): wrapping int32 add == the WMMA's exact int32 accumulation.
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        g[r] += __shfl_xor(g[r], 16);
        u[r] += __shfl_xor(u[r], 16);
    }

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val = __half2float(__ushort_as_half(sr_e[col_g]));
    const float su_val = __half2float(__ushort_as_half(sr_e[I + col_g]));

    if (k_half == 0u) {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (kRows < kFitqSimtMaxRows || r < rows) {
                const float ts = (amax_sorted_f32[p0 + r] / 127.0f) * unit * (1.0f / 256.0f);
                const float tb = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + r]);
                sh.g[r][c_loc] = (256.0f * static_cast<float>(g[r]) - tb) * ts * sg_val;
                sh.u[r][c_loc] = (256.0f * static_cast<float>(u[r]) - tb) * ts * su_val;
            }
        }
    }
    lds_barrier();

    // `rows <= 4` => only waves 0..3 own a row (wave-uniform condition, no barrier inside).
    if (wave < kRows && (kRows < kFitqSimtMaxRows || wave < rows)) {
        const uint32_t r_sub = wave;
        const uint32_t os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const bool vec_store = ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 7u) == 0u);

        wave32_hadamard_lds_128_strict(sh.g[r_sub], lane, rot_out);
        wave32_hadamard_lds_128_strict(sh.u[r_sub], lane, rot_out);
        const float wt = wts_sorted_f32[p0 + r_sub];
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_sub) * I + n0 + col4;
        if (vec_store) {
            uint32_t o[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = n0 + col4 + i;
                float vg = sh.g[r_sub][col4 + i];
                float vu = sh.u[r_sub][col4 + i];
                if (rot_out > 1u) {
                    vg *= fitq_sign_at(os_e, g_col);
                    vu *= fitq_sign_at(os_e, I + g_col);
                }
                o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
            }
            *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = n0 + col4 + i;
                if (g_col < I) {
                    float vg = sh.g[r_sub][col4 + i];
                    float vu = sh.u[r_sub][col4 + i];
                    if (rot_out > 1u) {
                        vg *= fitq_sign_at(os_e, g_col);
                        vu *= fitq_sign_at(os_e, I + g_col);
                    }
                    dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                }
            }
        }
    }
}

// Whole-tile SIMT `w2` path (`1 <= rows <= 4`, `H % 128 == 0 && I % 128 == 0`, `128 <= I <= kFitqSimtKCapW2`).
// Contains exactly 2 `lds_barrier()`s, both outside any divergent branch.
template <uint32_t kRows, uint32_t D, bool kAtomicF32 = false>
__device__ __forceinline__ void fitq_bm16_w2_simt_tile(const int8_t* __restrict__ mid_a8,
                                                       const float* __restrict__ mid_amax,
                                                       const int32_t* __restrict__ mid_suma,
                                                       const uint32_t* __restrict__ exp_st,
                                                       const uint16_t* __restrict__ w2_srow_f16,
                                                       const uint32_t* __restrict__ w2_osigns_u32,
                                                       void* __restrict__ out_ptr,
                                                       FitqSimtLdsW2& sh,
                                                       uint32_t e,
                                                       uint32_t ct,
                                                       float unit,
                                                       uint32_t p0,
                                                       uint32_t rows,
                                                       uint32_t H,
                                                       uint32_t I,
                                                       uint32_t n0,
                                                       uint32_t rot_out,
                                                       const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                       uint32_t topk = 8u) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = n0 + wave * 16u;

    fitq_simt_stage_a(&sh.a[0][0], kFitqSimtKCapW2, mid_a8, p0, rows, I, tid);
    lds_barrier();

    int32_t acc[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) acc[r] = 0;
    const int8_t* sh_a = &sh.a[0][0];
    switch (ct) {
        case 0u: fitq_simt_w2_kloop<0, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        case 1u: fitq_simt_w2_kloop<1, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        case 2u: fitq_simt_w2_kloop<2, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        case 3u: fitq_simt_w2_kloop<3, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        case 4u: fitq_simt_w2_kloop<4, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        case 5u: fitq_simt_w2_kloop<5, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        case 6u: fitq_simt_w2_kloop<6, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc); break;
        default: break;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        acc[r] += __shfl_xor(acc[r], 16);
    }

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val = __half2float(__ushort_as_half(sr_e[col_g]));

    if (k_half == 0u) {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (kRows < kFitqSimtMaxRows || r < rows) {
                const float ts = (mid_amax[p0 + r] / 127.0f) * unit * (1.0f / 256.0f);
                const float tb = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + r]);
                const float centered = 256.0f * static_cast<float>(acc[r]) - tb;
                sh.y[r][c_loc] = centered * ts * sr_val;
            }
        }
    }
    lds_barrier();

    if (wave < kRows && (kRows < kFitqSimtMaxRows || wave < rows)) {
        const uint32_t r_sub = wave;
        const uint32_t os_stride = (H + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

        wave32_hadamard_lds_128_strict(sh.y[r_sub], lane, rot_out);
        const uint32_t col4 = lane * 4u;
        if constexpr (kAtomicF32) {
            const int32_t sp = src_pair_i32[p0 + r_sub];
            if (sp >= 0) {
                const uint32_t tok = (topk == 8u) ? (static_cast<uint32_t>(sp) >> 3) : (static_cast<uint32_t>(sp) / topk);
                float* dst_f = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * H + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.y[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        atomicAdd(dst_f + i, v);
                    }
                }
            }
        } else {
            uint16_t* y_pair_bf16_out = static_cast<uint16_t*>(out_ptr);
            const bool vec_store = ((reinterpret_cast<uintptr_t>(y_pair_bf16_out) & 7u) == 0u);
            uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_sub) * H + n0 + col4;
            if (vec_store) {
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    float v = sh.y[r_sub][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                    o[i] = static_cast<uint32_t>(f2bf_rne(v));
                }
                *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.y[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
    }
}

// Dedicated low-VGPR split-SIMT `w13` kernel (`MAGNETO_FITQ_BM16_SPLIT_SIMT`): launched back-to-back with
// `k_fitq_moe_w13_het_a8_wmma_bm16_tiled` on the SAME fixed upper-bound grid; each kernel early-exits for the
// complementary row range (same `fitq_bm16_w13_simt_eligible` predicate), so HipGraph capture sees a static topology.
// Row specialization: `rows == 1` (`kRows = 1`, no inner-row loop, 4-tile ring), `rows == 2` (`kRows = 2`, 2-tile ring),
// `rows 3..4` (`kRows = 4` guarded, 2-tile ring). All early exits precede the first `lds_barrier()` and are block-uniform.
__global__ __launch_bounds__(256, 4)
void k_fitq_moe_w13_het_simt_bm16_tiled(const int8_t* __restrict__ a_sorted_i8,
                                        const float* __restrict__ amax_sorted_f32,
                                        const int32_t* __restrict__ suma_sorted_i32,
                                        const float* __restrict__ wts_sorted_f32,
                                        const int32_t* __restrict__ off_i32,
                                        const uint32_t* __restrict__ w13_slab,
                                        const FitqExpertDesc* __restrict__ descs,
                                        const uint16_t* __restrict__ w13_srow_f16,
                                        const uint32_t* __restrict__ w13_osigns_u32,
                                        uint16_t* __restrict__ mid_bf16_out,
                                        const uint32_t* __restrict__ num_tiles_u32,
                                        const uint32_t* __restrict__ tile_desc_u32,
                                        uint32_t H,
                                        uint32_t I,
                                        uint32_t rot_out,
                                        float gate_cap,
                                        float up_cap,
                                        uint32_t act,
                                        uint32_t simt_max_rows) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    if (!fitq_bm16_w13_simt_eligible(simt_max_rows, H, I, rows)) return; // WMMA kernel owns this block

    __shared__ FitqSimtLdsW13 sh;
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    if (rows == 1u) {
        fitq_bm16_w13_simt_tile<1u, 4u>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, exp_st,
                                        w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh, e, ct, desc.unit, p0, rows,
                                        H, I, n0, rot_out, gate_cap, up_cap, act);
    } else if (rows == 2u) {
        fitq_bm16_w13_simt_tile<2u, 2u>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, exp_st,
                                        w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh, e, ct, desc.unit, p0, rows,
                                        H, I, n0, rot_out, gate_cap, up_cap, act);
    } else {
        fitq_bm16_w13_simt_tile<kFitqSimtMaxRows, 2u>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                                      exp_st, w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh, e, ct,
                                                      desc.unit, p0, rows, H, I, n0, rot_out, gate_cap, up_cap, act);
    }
}

template <bool kOpt = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm16_tiled(const int8_t* __restrict__ a_sorted_i8,
                                           const float* __restrict__ amax_sorted_f32,
                                           const int32_t* __restrict__ suma_sorted_i32,
                                           const float* __restrict__ wts_sorted_f32,
                                           const int32_t* __restrict__ off_i32,
                                           const uint32_t* __restrict__ w13_slab,
                                           const FitqExpertDesc* __restrict__ descs,
                                           const uint16_t* __restrict__ w13_srow_f16,
                                           const uint32_t* __restrict__ w13_osigns_u32,
                                           uint16_t* __restrict__ mid_bf16_out,
                                           const uint32_t* __restrict__ num_tiles_u32,
                                           const uint32_t* __restrict__ tile_desc_u32,
                                           uint32_t H,
                                           uint32_t I,
                                           uint32_t rot_out,
                                           float gate_cap,
                                           float up_cap,
                                           uint32_t act,
                                           uint32_t simt_max_rows,
                                           uint32_t split_simt) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        struct {
            float g[16][128];
            float u[16][128];
        } epi;
        FitqSimtLdsW13 simt; // aliases `x` / `epi`: the SIMT and WMMA paths are mutually exclusive per block
    };
    static_assert(sizeof(SharedMem) == 2u * 16u * 128u * sizeof(float), "SIMT LDS must not grow the w13 union");
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    // Block-uniform low-row SIMT fast path (`simt_max_rows == 0` disables it => `rows >= 1` never qualifies).
    if (fitq_bm16_w13_simt_eligible(simt_max_rows, H, I, rows)) {
        if (split_simt != 0u) return; // handled by `k_fitq_moe_w13_het_simt_bm16_tiled` (same grid, back-to-back)
        if (rows == 1u) {
            fitq_bm16_w13_simt_tile<1u, 4u>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                            w13_slab + desc.payload_offset_u32, w13_srow_f16, w13_osigns_u32,
                                            mid_bf16_out, sh.simt, e, ct, desc.unit, p0, rows, H, I, n0, rot_out,
                                            gate_cap, up_cap, act);
        } else {
            fitq_bm16_w13_simt_tile<kFitqSimtMaxRows, 4u>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32,
                                                          wts_sorted_f32, w13_slab + desc.payload_offset_u32,
                                                          w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh.simt, e, ct,
                                                          desc.unit, p0, rows, H, I, n0, rot_out, gate_cap, up_cap,
                                                          act);
        }
        return;
    }

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        fitq_dispatch_bm16_w13<true, kOpt>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    } else {
        fitq_dispatch_bm16_w13<false, kOpt>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `I % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = aligned && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 7u) == 0u);

    // Hoist this lane's 8 token scales / biases (rows `k_half*8 + j`) into registers once.
    float ts_r[8];
    float tb_r[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ts_r[j] = s_tok_scale[k_half * 8u + j];
        tb_r[j] = s_tok_bias[k_half * 8u + j];
    }

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[j]) - tb_r[j]) * ts_r[j] * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[j]) - tb_r[j]) * ts_r[j] * su_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
            wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
            const float wt = s_wt[r_sub];
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_sub) * I + n0 + col4;
            if (vec_store) {
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    float vg = sh.epi.g[r_sub][col4 + i];
                    float vu = sh.epi.u[r_sub][col4 + i];
                    if (rot_out > 1u) {
                        vg *= fitq_sign_at(os_e, g_col);
                        vu *= fitq_sign_at(os_e, I + g_col);
                    }
                    o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                }
                *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                    }
                }
            }
        }
    }
}

// Dedicated low-VGPR split-SIMT `w2` kernel, see `k_fitq_moe_w13_het_simt_bm16_tiled` (rings: 8 / 4 / 4 tiles).
template <bool kAtomicF32 = false>
__global__ __launch_bounds__(256, 4)
void k_fitq_moe_w2_het_simt_bm16_tiled(const int8_t* __restrict__ mid_a8,
                                       const float* __restrict__ mid_amax,
                                       const int32_t* __restrict__ mid_suma,
                                       const int32_t* __restrict__ off_i32,
                                       const uint32_t* __restrict__ w2_slab,
                                       const FitqExpertDesc* __restrict__ descs,
                                       const uint16_t* __restrict__ w2_srow_f16,
                                       const uint32_t* __restrict__ w2_osigns_u32,
                                       void* __restrict__ out_ptr,
                                       const uint32_t* __restrict__ num_tiles_u32,
                                       const uint32_t* __restrict__ tile_desc_u32,
                                       uint32_t H,
                                       uint32_t I,
                                       uint32_t rot_out,
                                       uint32_t simt_max_rows,
                                       const int32_t* __restrict__ src_pair_i32 = nullptr,
                                       uint32_t topk = 8u) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    if (!fitq_bm16_w2_simt_eligible(simt_max_rows, H, I, rows)) return; // WMMA kernel owns this block

    __shared__ FitqSimtLdsW2 sh;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    if (rows == 1u) {
        fitq_bm16_w2_simt_tile<1u, 8u, kAtomicF32>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16, w2_osigns_u32,
                                                   out_ptr, sh, e, ct, desc.unit, p0, rows, H, I, n0, rot_out,
                                                   src_pair_i32, topk);
    } else if (rows == 2u) {
        fitq_bm16_w2_simt_tile<2u, 4u, kAtomicF32>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16, w2_osigns_u32,
                                                   out_ptr, sh, e, ct, desc.unit, p0, rows, H, I, n0, rot_out,
                                                   src_pair_i32, topk);
    } else {
        fitq_bm16_w2_simt_tile<kFitqSimtMaxRows, 4u, kAtomicF32>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16,
                                                                 w2_osigns_u32, out_ptr, sh, e, ct, desc.unit, p0,
                                                                 rows, H, I, n0, rot_out, src_pair_i32, topk);
    }
}

template <bool kAtomicF32 = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma_bm16_tiled(const int8_t* __restrict__ mid_a8,
                                          const float* __restrict__ mid_amax,
                                          const int32_t* __restrict__ mid_suma,
                                          const int32_t* __restrict__ off_i32,
                                          const uint32_t* __restrict__ w2_slab,
                                          const FitqExpertDesc* __restrict__ descs,
                                          const uint16_t* __restrict__ w2_srow_f16,
                                          const uint32_t* __restrict__ w2_osigns_u32,
                                          void* __restrict__ out_ptr,
                                          const uint32_t* __restrict__ num_tiles_u32,
                                          const uint32_t* __restrict__ tile_desc_u32,
                                          uint32_t H,
                                          uint32_t I,
                                          uint32_t rot_out,
                                          uint32_t simt_max_rows,
                                          uint32_t split_simt,
                                          const int32_t* __restrict__ src_pair_i32 = nullptr,
                                          uint32_t topk = 8u) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        float  epi[16][128];
        FitqSimtLdsW2 simt; // aliases `x` / `epi`: the SIMT and WMMA paths are mutually exclusive per block
    };
    static_assert(sizeof(SharedMem) == 16u * 128u * sizeof(float), "SIMT LDS must not grow the w2 union");
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    // Block-uniform low-row SIMT fast path (`simt_max_rows == 0` disables it => `rows >= 1` never qualifies).
    if (fitq_bm16_w2_simt_eligible(simt_max_rows, H, I, rows)) {
        if (split_simt != 0u) return; // handled by `k_fitq_moe_w2_het_simt_bm16_tiled` (same grid, back-to-back)
        if (rows == 1u) {
            fitq_bm16_w2_simt_tile<1u, 8u, kAtomicF32>(mid_a8, mid_amax, mid_suma, w2_slab + desc.payload_offset_u32,
                                                       w2_srow_f16, w2_osigns_u32, out_ptr, sh.simt, e, ct, desc.unit,
                                                       p0, rows, H, I, n0, rot_out, src_pair_i32, topk);
        } else {
            fitq_bm16_w2_simt_tile<kFitqSimtMaxRows, 8u, kAtomicF32>(mid_a8, mid_amax, mid_suma,
                                                                     w2_slab + desc.payload_offset_u32, w2_srow_f16,
                                                                     w2_osigns_u32, out_ptr, sh.simt, e, ct,
                                                                     desc.unit, p0, rows, H, I, n0, rot_out,
                                                                     src_pair_i32, topk);
        }
        return;
    }

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        fitq_dispatch_bm16_w2<true>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        fitq_dispatch_bm16_w2<false>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val = (aligned || col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `H % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = !kAtomicF32 && aligned && ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u);

    // Hoist this lane's 8 token scales / biases (rows `k_half*8 + j`) into registers once.
    float ts_r[8];
    float tb_r[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ts_r[j] = s_tok_scale[k_half * 8u + j];
        tb_r[j] = s_tok_bias[k_half * 8u + j];
    }

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float centered = 256.0f * static_cast<float>(acc[j]) - tb_r[j];
            sh.epi[r_sub][c_loc] = centered * ts_r[j] * sr_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            if constexpr (kAtomicF32) {
                const int32_t sp = src_pair_i32[p0 + r_sub];
                if (sp >= 0) {
                    const uint32_t tok = (topk == 8u) ? (static_cast<uint32_t>(sp) >> 3) : (static_cast<uint32_t>(sp) / topk);
                    float* dst_f = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * H + n0 + col4;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        if (aligned || g_col < H) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                            atomicAdd(dst_f + i, v);
                        }
                    }
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(p0 + r_sub) * H + n0 + col4;
                if (vec_store) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                        o[i] = static_cast<uint32_t>(f2bf_rne(v));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        if (g_col < H) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                            dst[i] = f2bf_rne(v);
                        }
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm32_tiled(const int8_t* __restrict__ a_sorted_i8,
                                           const float* __restrict__ amax_sorted_f32,
                                           const int32_t* __restrict__ suma_sorted_i32,
                                           const float* __restrict__ wts_sorted_f32,
                                           const int32_t* __restrict__ off_i32,
                                           const uint32_t* __restrict__ w13_slab,
                                           const FitqExpertDesc* __restrict__ descs,
                                           const uint16_t* __restrict__ w13_srow_f16,
                                           const uint32_t* __restrict__ w13_osigns_u32,
                                           uint16_t* __restrict__ mid_bf16_out,
                                           const uint32_t* __restrict__ num_tiles_u32,
                                           const uint32_t* __restrict__ tile_desc_u32,
                                           uint32_t H,
                                           uint32_t I,
                                           uint32_t rot_out,
                                           float gate_cap,
                                           float up_cap,
                                           uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> 8 N-waves x 16 cols (1x8 layout, 2x weight reuse, 0 dup unpacks!)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][32][80]; // 5 KiB
        struct {
            float g[16][128];
            float u[16][128];
        } epi;                           // 16 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    v8i32 acc_u[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        fitq_dispatch_bm32_w13<true>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    } else {
        fitq_dispatch_bm32_w13<false>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val   = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val   = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;
    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `I % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = aligned && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 7u) == 0u);

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < 2u; ++strip) {
        if (strip * 16u >= rows) break;
        // This lane's 8 token scales / biases of the strip (rows `strip*16 + k_half*8 + j`), hoisted once per strip.
        float ts_r[8];
        float tb_r[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ts_r[j] = s_tok_scale[strip * 16u + k_half * 8u + j];
            tb_r[j] = s_tok_bias[strip * 16u + k_half * 8u + j];
        }
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[strip][j]) - tb_r[j]) * ts_r[j] * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[strip][j]) - tb_r[j]) * ts_r[j] * su_val;
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                if (vec_store) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        if (g_col < I) {
                            float vg = sh.epi.g[r_sub][col4 + i];
                            float vu = sh.epi.u[r_sub][col4 + i];
                            if (rot_out > 1u) {
                                vg *= fitq_sign_at(os_e, g_col);
                                vu *= fitq_sign_at(os_e, I + g_col);
                            }
                            dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                        }
                    }
                }
            }
        }
        lds_barrier();
    }
}

// BM = 64 `w13` tiled K-loop (`acc_g[4]`, `acc_u[4]` = 64 VGPRs): every FITQ gate/up weight tile is fetched and
// unpacked ONCE per K-step and reused across 4 M-tiles (half the global weight fetches + `unpack_tile_16x16_regs`
// ALU of `BM = 32`). The A fragment is streamed from LDS ONE M-tile at a time (2 VGPRs live, never `uint2 a[4]`).
// Integer accumulation order per output element is unchanged => bit-identical to the `BM = 32` kernel.
template <int CT, bool kAligned, bool kOpt = false>
__device__ __forceinline__ void fitq_wmma_bm64_w13_tiled_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                               const uint32_t* __restrict__ exp_st,
                                                               int8_t (&sh_x)[2][64][80],
                                                               uint32_t p0,
                                                               uint32_t rows,
                                                               uint32_t H,
                                                               uint32_t I,
                                                               uint32_t row_w,
                                                               uint32_t tid,
                                                               uint32_t lane,
                                                               uint32_t l_idx,
                                                               uint32_t k_half,
                                                               v8i32 acc_g[4],
                                                               v8i32 acc_u[4]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t* wg_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    // 64 rows x 4 x 16 B = 256 X vectors per chunk: exactly one `uint4` per thread.
    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        if (r_loc < rows && (kAligned || (k_off + c_loc) < H)) {
            val = *reinterpret_cast<const uint4*>(
                a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_kc = (H + BK - 1u) / BK;
    if constexpr (kAligned && kOpt) {
        // `MAGNETO_FITQ_BM64_OPT`: 2-stage gate/up weight prefetch (tile `t + 2` in flight while tile `t` is consumed).
        // Same (A, B) pairs accumulated in the same order => bit-identical int32 accumulators.
        const uint64_t kW       = FitqTraits<CT>::kW;
        const uint32_t nt_tiles = num_kc * 4u;
        uint2 wg_c0 = fetch_tile_16x16_regs<CT>(wg_ptr, lane);
        uint2 wu_c0 = fetch_tile_16x16_regs<CT>(wu_ptr, lane);
        uint2 wg_c1 = fetch_tile_16x16_regs<CT>(wg_ptr + kW, lane);
        uint2 wu_c1 = fetch_tile_16x16_regs<CT>(wu_ptr + kW, lane);
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t t = kc * 4u + ks;
                uint2 wg_c2 = make_uint2(0u, 0u);
                uint2 wu_c2 = make_uint2(0u, 0u);
                if (t + 2u < nt_tiles) {
                    const uint64_t toff = static_cast<uint64_t>(t + 2u) * kW;
                    wg_c2 = fetch_tile_16x16_regs<CT>(wg_ptr + toff, lane);
                    wu_c2 = fetch_tile_16x16_regs<CT>(wu_ptr + toff, lane);
                }

                const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_c0, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_c0, lmap);
                wg_c0 = wg_c1; wu_c0 = wu_c1;
                wg_c1 = wg_c2; wu_c1 = wu_c2;
                #pragma unroll
                for (uint32_t ms = 0u; ms < 4u; ++ms) {
                    const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_g[ms] = fitq_wmma_i32_iu8(af, bg, acc_g[ms]);
                    acc_u[ms] = fitq_wmma_i32_iu8(af, bu, acc_u[ms]);
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    } else if constexpr (kAligned) {
        const uint64_t kW = FitqTraits<CT>::kW;
        uint2 wg_cur = fetch_tile_16x16_regs<CT>(wg_ptr, lane);
        uint2 wu_cur = fetch_tile_16x16_regs<CT>(wu_ptr, lane);
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint2 wg_nxt = make_uint2(0u, 0u);
                uint2 wu_nxt = make_uint2(0u, 0u);
                if (ks + 1u < 4u || has_next) {
                    const uint64_t toff_n = static_cast<uint64_t>(kc * 4u + ks + 1u) * kW;
                    wg_nxt = fetch_tile_16x16_regs<CT>(wg_ptr + toff_n, lane);
                    wu_nxt = fetch_tile_16x16_regs<CT>(wu_ptr + toff_n, lane);
                }

                const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                #pragma unroll
                for (uint32_t ms = 0u; ms < 4u; ++ms) {
                    const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc_g[ms] = fitq_wmma_i32_iu8(af, bg, acc_g[ms]);
                    acc_u[ms] = fitq_wmma_i32_iu8(af, bu, acc_u[ms]);
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    } else {
        for (uint32_t kc = 0u; kc < num_kc; ++kc) {
            const uint32_t k_base   = kc * BK;
            const uint32_t next_buf = buf ^ 1u;
            const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
            const bool     has_next = (kc + 1u < num_kc);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            uint2 wg_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wg_ptr + toff0, lane) : make_uint2(0u, 0u);
            uint2 wu_cur = (row_w < I && sub_lim > 0u) ? fetch_tile_16x16_regs<CT>(wu_ptr + toff0, lane) : make_uint2(0u, 0u);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks >= sub_lim) break;
                const uint32_t k_sub_off = ks * 16u + (k_half << 3);

                uint2 wg_nxt = make_uint2(0u, 0u), wu_nxt = make_uint2(0u, 0u);
                if (ks + 1u < sub_lim && row_w < I) {
                    const uint64_t toff_n = toff0 + static_cast<uint64_t>(ks + 1u) * FitqTraits<CT>::kW;
                    wg_nxt = fetch_tile_16x16_regs<CT>(wg_ptr + toff_n, lane);
                    wu_nxt = fetch_tile_16x16_regs<CT>(wu_ptr + toff_n, lane);
                }

                if (row_w < I) {
                    const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                    const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                    wg_cur = wg_nxt;
                    wu_cur = wu_nxt;
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < 4u; ++ms) {
                        const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                        acc_g[ms] = fitq_wmma_i32_iu8(af, bg, acc_g[ms]);
                        acc_u[ms] = fitq_wmma_i32_iu8(af, bu, acc_u[ms]);
                    }
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
            }
        }
    }
}

template <bool kAligned, bool kOpt = false>
__device__ __forceinline__ void fitq_dispatch_bm64_w13(uint32_t ct,
                                                       const int8_t* __restrict__ a_sorted_i8,
                                                       const uint32_t* __restrict__ exp_st,
                                                       int8_t (&sh_x)[2][64][80],
                                                       uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                       uint32_t row_w, uint32_t tid, uint32_t lane,
                                                       uint32_t l_idx, uint32_t k_half,
                                                       v8i32 acc_g[4], v8i32 acc_u[4]) {
    switch (ct) {
        case 0u: fitq_wmma_bm64_w13_tiled_kloop<0, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 1u: fitq_wmma_bm64_w13_tiled_kloop<1, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 2u: fitq_wmma_bm64_w13_tiled_kloop<2, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 3u: fitq_wmma_bm64_w13_tiled_kloop<3, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 4u: fitq_wmma_bm64_w13_tiled_kloop<4, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 5u: fitq_wmma_bm64_w13_tiled_kloop<5, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 6u: fitq_wmma_bm64_w13_tiled_kloop<6, kAligned, kOpt>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        default: break;
    }
}

// Tile-indexed BM = 64 `w13` + `SiTU` (8 N-waves x 16 cols, 4 M-tiles per wave): 64 acc VGPRs, `PRIV=0`.
// Same 16 KiB LDS union as `bm32_tiled` (`x[2][64][80]` = 10 KiB overlaid with the 16 KiB `epi.{g,u}[16][128]`).
// `kMinBlocks` (`MAGNETO_FITQ_MOE_BM64_1X8`: 3 when ON, 2 when OFF) is the `__launch_bounds__` min-WGs/CU hint. The LDS
// union is 16 KiB, so 3 WGs/CU fit in LDS; the final active strip skips its trailing (block-uniform) `lds_barrier()`.
template <int kMinBlocks, bool kOpt = false>
__global__ __launch_bounds__(256, kMinBlocks)
void k_fitq_moe_w13_het_a8_wmma_bm64_tiled(const int8_t* __restrict__ a_sorted_i8,
                                           const float* __restrict__ amax_sorted_f32,
                                           const int32_t* __restrict__ suma_sorted_i32,
                                           const float* __restrict__ wts_sorted_f32,
                                           const int32_t* __restrict__ off_i32,
                                           const uint32_t* __restrict__ w13_slab,
                                           const FitqExpertDesc* __restrict__ descs,
                                           const uint16_t* __restrict__ w13_srow_f16,
                                           const uint32_t* __restrict__ w13_osigns_u32,
                                           uint16_t* __restrict__ mid_bf16_out,
                                           const uint32_t* __restrict__ num_tiles_u32,
                                           const uint32_t* __restrict__ tile_desc_u32,
                                           uint32_t H,
                                           uint32_t I,
                                           uint32_t rot_out,
                                           float gate_cap,
                                           float up_cap,
                                           uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> 8 N-waves x 16 cols (1x8 layout, 0 dup unpacks)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][64][80]; // 10 KiB
        struct {
            float g[16][128];
            float u[16][128];
        } epi;                           // 16 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g[4] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    v8i32 acc_u[4] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        fitq_dispatch_bm64_w13<true, kOpt>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    } else {
        fitq_dispatch_bm64_w13<false>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val   = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val   = (aligned || col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;
    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `I % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = aligned && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 7u) == 0u);

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < 4u; ++strip) {
        if (strip * 16u >= rows) break;
        // This lane's 8 token scales / biases of the strip (rows `strip*16 + k_half*8 + j`), hoisted once per strip.
        float ts_r[8];
        float tb_r[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ts_r[j] = s_tok_scale[strip * 16u + k_half * 8u + j];
            tb_r[j] = s_tok_bias[strip * 16u + k_half * 8u + j];
        }
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[strip][j]) - tb_r[j]) * ts_r[j] * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[strip][j]) - tb_r[j]) * ts_r[j] * su_val;
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                if (vec_store) {
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        if (g_col < I) {
                            float vg = sh.epi.g[r_sub][col4 + i];
                            float vu = sh.epi.u[r_sub][col4 + i];
                            if (rot_out > 1u) {
                                vg *= fitq_sign_at(os_e, g_col);
                                vu *= fitq_sign_at(os_e, I + g_col);
                            }
                            dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
                        }
                    }
                }
            }
        }
        // `rows` is block-uniform. Barrier only protects the next strip's overwrite of `sh.epi`: skip it after the
        // final active strip (`strip == 3` implies `(strip + 1) * 16 = 64 >= rows`, so it never fires there either).
        if ((strip + 1u) * 16u < rows) lds_barrier();
    }
}

template <int kMinBlocks, bool kAtomicF32 = false, bool kOpt = false>
__global__ __launch_bounds__(256, kMinBlocks)
void k_fitq_moe_w2_het_a8_wmma_bm64_tiled(const int8_t* __restrict__ mid_a8,
                                          const float* __restrict__ mid_amax,
                                          const int32_t* __restrict__ mid_suma,
                                          const int32_t* __restrict__ off_i32,
                                          const uint32_t* __restrict__ w2_slab,
                                          const FitqExpertDesc* __restrict__ descs,
                                          const uint16_t* __restrict__ w2_srow_f16,
                                          const uint32_t* __restrict__ w2_osigns_u32,
                                          void* __restrict__ out_ptr,
                                          const uint32_t* __restrict__ num_tiles_u32,
                                          const uint32_t* __restrict__ tile_desc_u32,
                                          uint32_t H,
                                          uint32_t I,
                                          uint32_t rot_out,
                                          const int32_t* __restrict__ src_pair_i32 = nullptr,
                                          uint32_t topk = 8u) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7 -> 1x8 layout (4x weight reuse, 0 dup unpacks!)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][64][80]; // 10 KiB
        float  epi[16][128];             // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[4] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0},
                    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    const bool aligned = (((H | I) & 127u) == 0u);
    if (aligned) {
        fitq_dispatch_bm64_w2<true, kOpt>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        fitq_dispatch_bm64_w2<false>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val   = (aligned || col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need `H % 4 == 0` (implied by `aligned`) and an 8-byte aligned base.
    const bool vec_store = !kAtomicF32 && aligned && ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u);

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < 4u; ++strip) {
        if (strip * 16u >= rows) break;
        // This lane's 8 token scales / biases of the strip, hoisted once per strip.
        float ts_r[8];
        float tb_r[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ts_r[j] = s_tok_scale[strip * 16u + k_half * 8u + j];
            tb_r[j] = s_tok_bias[strip * 16u + k_half * 8u + j];
        }
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float centered = 256.0f * static_cast<float>(acc[strip][j]) - tb_r[j];
            sh.epi[r_sub][c_loc] = centered * ts_r[j] * sr_val;
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                if constexpr (kAtomicF32) {
                    const int32_t sp = src_pair_i32[p0 + r_loc];
                    if (sp >= 0) {
                        const uint32_t tok = (topk == 8u) ? (static_cast<uint32_t>(sp) >> 3) : (static_cast<uint32_t>(sp) / topk);
                        float* dst_f = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * H + n0 + col4;
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint32_t g_col = n0 + col4 + i;
                            if (aligned || g_col < H) {
                                float v = sh.epi[r_sub][col4 + i];
                                if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                                atomicAdd(dst_f + i, v);
                            }
                        }
                    }
                } else {
                    uint16_t* dst = static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                    if (vec_store) {
                        uint32_t o[4];
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                            o[i] = static_cast<uint32_t>(f2bf_rne(v));
                        }
                        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint32_t g_col = n0 + col4 + i;
                            if (g_col < H) {
                                float v = sh.epi[r_sub][col4 + i];
                                if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                                dst[i] = f2bf_rne(v);
                            }
                        }
                    }
                }
            }
        }
        if ((strip + 1u) * 16u < rows) lds_barrier(); // block-uniform; see the `w13` kernel
    }
}

// ============================================================================
// 4c. Fused Plain8 `inproj4` & `inproj5` `BM = 16` INT8 WMMA (`M = 8..16`)
// ============================================================================
// 67 blocks covering all 8576 rows in 1 saturated launch (wq 24 + wk 8 + wv 8 + gate_r 27)!

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_inproj4_wmma_bm16(const int8_t* __restrict__ a8_quad,
                                     const float* __restrict__ amax_quad,
                                     const int32_t* __restrict__ suma_quad,
                                     const uint8_t* __restrict__ wq_p8,
                                     const uint8_t* __restrict__ wk_p8,
                                     const uint8_t* __restrict__ wv_p8,
                                     const uint8_t* __restrict__ wgr_p8,
                                     const uint16_t* __restrict__ wq_srow,
                                     const uint16_t* __restrict__ wk_srow,
                                     const uint16_t* __restrict__ wv_srow,
                                     const uint16_t* __restrict__ wgr_srow,
                                     const uint32_t* __restrict__ wq_osigns,
                                     const uint32_t* __restrict__ wk_osigns,
                                     const uint32_t* __restrict__ wv_osigns,
                                     const uint32_t* __restrict__ wgr_osigns,
                                     uint16_t* __restrict__ out_q,
                                     uint16_t* __restrict__ out_gate,
                                     uint16_t* __restrict__ out_k,
                                     uint16_t* __restrict__ out_v,
                                     uint16_t* __restrict__ out_r,
                                     uint32_t M) {
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t BK        = 64u;
    constexpr uint32_t K         = 2304u;
    constexpr uint32_t BK_STRIDE = BK + 16u;
    constexpr int32_t  kC256     = 128 * 256;

    const uint32_t bx = blockIdx.x; // 0..66
    if (bx >= 67u || M == 0u) return;

    uint32_t slot = 0u;
    uint32_t n0_loc = 0u;
    const uint8_t*  p8_u8   = wq_p8;
    const uint16_t* srow    = wq_srow;
    const uint32_t* osigns  = wq_osigns;
    uint16_t*       y_dst   = out_q;
    uint32_t        y_ld    = 3072u;
    uint32_t        y_off   = bx * 128u;

    if (bx < 24u) {
        slot = 0u; n0_loc = bx * 128u;
    } else if (bx < 32u) {
        slot = 1u; n0_loc = (bx - 24u) * 128u;
        p8_u8 = wk_p8; srow = wk_srow; osigns = wk_osigns;
        y_dst = out_k; y_ld = 1024u; y_off = n0_loc;
    } else if (bx < 40u) {
        slot = 2u; n0_loc = (bx - 32u) * 128u;
        p8_u8 = wv_p8; srow = wv_srow; osigns = wv_osigns;
        y_dst = out_v; y_ld = 1024u; y_off = n0_loc;
    } else {
        slot = 3u; n0_loc = (bx - 40u) * 128u;
        p8_u8 = wgr_p8; srow = wgr_srow; osigns = wgr_osigns;
        if (bx < 64u) {
            y_dst = out_gate; y_ld = 3072u; y_off = n0_loc;
        } else {
            y_dst = out_r; y_ld = 384u; y_off = n0_loc - 3072u;
        }
    }

    const int8_t*  a_i8    = a8_quad   + static_cast<uint64_t>(slot) * M * K;
    const float*   amax_f  = amax_quad + static_cast<uint64_t>(slot) * M;
    const int32_t* suma_i  = suma_quad + static_cast<uint64_t>(slot) * M;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        struct {
            int8_t  x[2][BM][BK_STRIDE]; // 2.5 KiB
            uint8_t w[BN][BK_STRIDE];    // 10 KiB
        } m;
        float epi[BM][BN];               // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M);
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f[tid] / 127.0f) * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_i[tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows) {
                return *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(r_loc) * K + k_off + c_loc);
            }
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = v;
        }
    };
    auto prefetch_w = [&](uint32_t k_off, uint4 out_r[2]) {
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            out_r[i] = *reinterpret_cast<const uint4*>(
                p8_u8 + static_cast<uint64_t>(n0_loc + r_loc) * K + k_off + c_loc);
        }
    };
    auto store_w = [&](const uint4 in_r[2]) {
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.w[r_loc][c_loc]) = in_r[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_reg = prefetch_x(0u);
    uint4 w_regs[2];
    prefetch_w(0u, w_regs);
    store_x(0u, x_reg);
    store_w(w_regs);
    lds_barrier();

    constexpr uint32_t kNumKc = K / BK; // 36
    for (uint32_t kc = 0u; kc < kNumKc; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool has_next = (kc + 1u < kNumKc);
        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_next[2];
        if (has_next) {
            x_next = prefetch_x((kc + 1u) * BK);
            prefetch_w((kc + 1u) * BK, w_next);
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);
            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][l_idx][k_sub_off]);
            const uint2 b_frag = *reinterpret_cast<const uint2*>(&sh.m.w[wave * 16u + l_idx][k_sub_off]);
            acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
        }
        if (has_next) {
            lds_barrier();
            store_w(w_next);
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint32_t col_loc = wave * 16u + l_idx;
    const float sr_val = __half2float(__ushort_as_half(srow[n0_loc + col_loc]));

    lds_barrier();
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t r_sub = k_half * 8u + j;
        const float centered = 256.0f * static_cast<float>(acc[j]) - s_tok_bias[r_sub];
        sh.epi[r_sub][col_loc] = centered * s_tok_scale[r_sub] * sr_val;
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, 128u);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_dst + static_cast<uint64_t>(r_sub) * y_ld + y_off + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float v = sh.epi[r_sub][col4 + i] * fitq_sign_at(osigns, n0_loc + col4 + i);
                dst[i] = f2bf_rne(v);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_inproj5_wmma_bm16(const int8_t* __restrict__ a_i8,
                                     const float* __restrict__ amax_f,
                                     const int32_t* __restrict__ suma_i,
                                     const uint8_t* __restrict__ p8_u8,
                                     const uint16_t* __restrict__ srow,
                                     const uint32_t* __restrict__ osigns,
                                     uint16_t* __restrict__ out_q,
                                     uint16_t* __restrict__ out_gate,
                                     uint16_t* __restrict__ out_k,
                                     uint16_t* __restrict__ out_v,
                                     uint16_t* __restrict__ out_r,
                                     uint32_t M,
                                     uint32_t K) {
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t BK        = 64u;
    constexpr uint32_t BK_STRIDE = BK + 16u;
    constexpr int32_t  kC256     = 128 * 256;

    const uint32_t bx = blockIdx.x; // 0..66
    if (bx >= 67u || M == 0u) return;
    const uint32_t n0 = bx * 128u;

    uint16_t* y_dst = out_q;
    uint32_t  y_ld  = 3072u;
    uint32_t  y_off = n0;
    if (bx < 24u) {
        y_dst = out_q; y_ld = 3072u; y_off = n0;
    } else if (bx < 48u) {
        y_dst = out_gate; y_ld = 3072u; y_off = n0 - 3072u;
    } else if (bx < 56u) {
        y_dst = out_k; y_ld = 1024u; y_off = n0 - 6144u;
    } else if (bx < 64u) {
        y_dst = out_v; y_ld = 1024u; y_off = n0 - 7168u;
    } else {
        y_dst = out_r; y_ld = 384u; y_off = n0 - 8192u;
    }

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        struct {
            int8_t  x[2][BM][BK_STRIDE];
            uint8_t w[BN][BK_STRIDE];
        } m;
        float epi[BM][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M);
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f[tid] / 127.0f) * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_i[tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (k_off + c_loc) < K) {
                return *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(r_loc) * K + k_off + c_loc);
            }
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = v;
        }
    };
    auto prefetch_w = [&](uint32_t k_off, uint4& out0, uint4& out1) {
        const uint32_t r0 = tid >> 2;
        const uint32_t c0 = (tid & 3u) << 4;
        const uint32_t r1 = (tid + 256u) >> 2;
        const uint32_t c1 = ((tid + 256u) & 3u) << 4;
        out0 = ((k_off + c0) < K)
            ? *reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(n0 + r0) * K + k_off + c0)
            : make_uint4(0u, 0u, 0u, 0u);
        out1 = ((k_off + c1) < K)
            ? *reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(n0 + r1) * K + k_off + c1)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_w = [&](uint4 in0, uint4 in1) {
        const uint32_t r0 = tid >> 2;
        const uint32_t c0 = (tid & 3u) << 4;
        const uint32_t r1 = (tid + 256u) >> 2;
        const uint32_t c1 = ((tid + 256u) & 3u) << 4;
        *reinterpret_cast<uint4*>(&sh.m.w[r0][c0]) = in0;
        *reinterpret_cast<uint4*>(&sh.m.w[r1][c1]) = in1;
    };

    uint32_t buf = 0u;
    uint4 x_reg = prefetch_x(0u);
    uint4 w_reg0, w_reg1;
    prefetch_w(0u, w_reg0, w_reg1);
    store_x(0u, x_reg);
    store_w(w_reg0, w_reg1);
    lds_barrier();

    const uint32_t num_kc = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (K - k_base) >> 4);
        const bool has_next = (kc + 1u < num_kc);
        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_next0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_next1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next = prefetch_x((kc + 1u) * BK);
            prefetch_w((kc + 1u) * BK, w_next0, w_next1);
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);
            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][l_idx][k_sub_off]);
            const uint2 b_frag = *reinterpret_cast<const uint2*>(&sh.m.w[wave * 16u + l_idx][k_sub_off]);
            acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
        }
        if (has_next) {
            lds_barrier();
            store_w(w_next0, w_next1);
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint32_t col_loc = wave * 16u + l_idx;
    const float sr_val = __half2float(__ushort_as_half(srow[n0 + col_loc]));

    lds_barrier();
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t r_sub = k_half * 8u + j;
        const float centered = 256.0f * static_cast<float>(acc[j]) - s_tok_bias[r_sub];
        sh.epi[r_sub][col_loc] = centered * s_tok_scale[r_sub] * sr_val;
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, 128u);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_dst + static_cast<uint64_t>(r_sub) * y_ld + y_off + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float v = sh.epi[r_sub][col4 + i] * fitq_sign_at(osigns, n0 + col4 + i);
                dst[i] = f2bf_rne(v);
            }
        }
    }
}

// ============================================================================
// 4d. Split-K `BM = 16` Packed INT8 WMMA (`S=4` for small-N large-K e.g. DFlash2-6.00bpw)
// ============================================================================

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_bm16_splitk_p1(const int8_t* __restrict__ a_i8,
                                         const void* __restrict__ w_payload,
                                         int32_t* __restrict__ partial_i32,
                                         uint32_t M,
                                         uint32_t N,
                                         uint32_t K,
                                         uint32_t num_splits) {
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    // Plain8: BK = 128, B fragments straight from global into registers (NO weight LDS, 1 barrier/chunk,
    // 4.5 KiB LDS). Packed: BK = 64 (weights decoded from registers, unchanged).
    constexpr uint32_t BK        = IS_PLAIN8 ? 128u : 64u;
    constexpr uint32_t KS        = BK / 16u;            // WMMA K-steps per chunk (8 or 4)
    constexpr uint32_t kXPerRow  = BK / 16u;            // 16-byte X vectors per token row (8 or 4)
    constexpr uint32_t kXVecs    = BM * kXPerRow;       // 128 or 64 X vectors per chunk
    constexpr uint32_t kXShift   = IS_PLAIN8 ? 3u : 2u; // log2(kXPerRow)
    constexpr uint32_t BK_STRIDE = BK + 16u;            // 144 B / 80 B per row

    const uint32_t n0    = blockIdx.x * BN;
    const uint32_t split = blockIdx.z;
    if (n0 >= N || split >= num_splits || M == 0u) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t rows   = min(BM, M);

    struct LdsT {
        alignas(16) int8_t x[2][BM][BK_STRIDE]; // uint4-accessed
    };
    __shared__ LdsT sh;

    // Split-K slices are whole BK chunks (`BK = 128` Plain8 / `64` Packed); the last chunk of the last
    // non-empty split may be partial (K % BK != 0) and is zero-masked per 16-byte K group.
    // Empty splits (`kc_beg >= kc_end`) still write exact int32 zeros below.
    const uint32_t total_kc = (K + BK - 1u) / BK;
    const uint32_t kc_chunk = (total_kc + num_splits - 1u) / num_splits;
    const uint32_t kc_beg   = split * kc_chunk;
    const uint32_t kc_end   = min(total_kc, kc_beg + kc_chunk);

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    if (kc_beg < kc_end) {
        const uint32_t  nt_k      = K >> 4;
        const auto      lmap      = make_fitq_tile_lane_map<CT>(lane);
        const uint32_t  row_w     = n0 + wave * 16u;
        const uint32_t* streams   = static_cast<const uint32_t*>(w_payload);
        const uint8_t*  p8_u8     = static_cast<const uint8_t*>(w_payload);
        const uint32_t* w_row_ptr = streams + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

        auto prefetch_x = [&](uint32_t k_off) -> uint4 {
            if (tid < kXVecs) {
                const uint32_t r_loc = tid >> kXShift;
                const uint32_t c_loc = (tid & (kXPerRow - 1u)) << 4;
                if (r_loc < rows && (k_off + c_loc) < K) {
                    return *reinterpret_cast<const uint4*>(
                        a_i8 + static_cast<uint64_t>(r_loc) * K + k_off + c_loc);
                }
            }
            return make_uint4(0u, 0u, 0u, 0u);
        };
        auto store_x = [&](uint32_t buf_idx, uint4 v) {
            if (tid < kXVecs) {
                const uint32_t r_loc = tid >> kXShift;
                const uint32_t c_loc = (tid & (kXPerRow - 1u)) << 4;
                *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = v;
            }
        };
        // Plain8 only: each lane owns output row `row_w + l_idx` and loads 64 contiguous K bytes
        // (`k_off + k_half * 64 .. +64`, 4 x uint4) straight into registers. Out-of-range rows / partial
        // 16-byte K groups are zero-filled (exact: they add 0 to the wrapping int32 accumulator).
        [[maybe_unused]] auto load_b_p8 = [&](uint32_t k_off, uint4 (&r)[4]) {
            const uint32_t row_g = row_w + l_idx;
            const uint32_t kk0   = k_off + (k_half << 6);
            const uint8_t* src   = p8_u8 + static_cast<uint64_t>(row_g) * K + kk0;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (row_g < N && (kk0 + q * 16u + 16u) <= K) {
                    val = *reinterpret_cast<const uint4*>(src + q * 16u);
                }
                r[q] = val;
            }
        };

        uint32_t buf = 0u;
        [[maybe_unused]] uint4 b_cur[4];
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) b_cur[q] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (IS_PLAIN8) {
            load_b_p8(kc_beg * BK, b_cur);
        }
        store_x(0u, prefetch_x(kc_beg * BK));
        lds_barrier();

        for (uint32_t kc = kc_beg; kc < kc_end; ++kc) {
            [[maybe_unused]] const uint32_t k_base = kc * BK;
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < kc_end);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            [[maybe_unused]] uint4 b_next[4];
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) b_next[q] = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                x_next = prefetch_x((kc + 1u) * BK);
                if constexpr (IS_PLAIN8) load_b_p8((kc + 1u) * BK, b_next);
            }

            if constexpr (IS_PLAIN8) {
                // The `ks`-th WMMA consumes K bytes `[k_half*64 + ks*8, +8)` for BOTH A (LDS) and B (regs):
                // the 16-wide WMMA K-dim is permuted identically on A and B => bit-exact (wrapping int32).
                #pragma unroll
                for (uint32_t ks = 0u; ks < KS; ++ks) {
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][l_idx][(k_half << 6) + ks * 8u]);
                    const uint4 bq     = b_cur[ks >> 1];
                    const uint2 b_frag = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
                    acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
                }
            } else {
                const uint32_t sub_lim = min(KS, (K - k_base) >> 4);
                uint2 w_cur = make_uint2(0u, 0u);
                if (row_w < N && sub_lim > 0u) {
                    w_cur = fetch_tile_16x16_regs<CT>(
                        w_row_ptr + static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW, lane);
                }

                #pragma unroll
                for (uint32_t ks = 0u; ks < KS; ++ks) {
                    if (ks >= sub_lim) break;
                    const uint32_t k_sub_off = ks * 16u + (k_half << 3);
                    uint2 w_nxt = make_uint2(0u, 0u);
                    if (ks + 1u < sub_lim && row_w < N) {
                        w_nxt = fetch_tile_16x16_regs<CT>(
                            w_row_ptr + static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW, lane);
                    }
                    const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.x[buf][l_idx][k_sub_off]);
                    uint2 b_frag = make_uint2(0u, 0u);
                    if (row_w < N) {
                        b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                        w_cur = w_nxt;
                    }
                    acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
                }
            }

            if (has_next) {
                store_x(next_buf, x_next);
                lds_barrier();
                buf = next_buf;
                if constexpr (IS_PLAIN8) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) b_cur[q] = b_next[q];
                }
            }
        }
    }

    const uint32_t col_g = n0 + wave * 16u + l_idx;
    if (col_g < N) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            if (r_sub < rows) {
                partial_i32[(static_cast<uint64_t>(split) * M + r_sub) * N + col_g] = acc[j];
            }
        }
    }
}

// Register-only twin of `wave32_hadamard_lds_128_strict` (identical butterfly / IEEE-strict `1/sqrtf` order, 0-bit-diff):
// the 128-wide orthonormal Hadamard of one wave32 whose lane `l` holds columns `4l .. 4l+3` in `a0..a3`.
__device__ __forceinline__ void wave32_hadamard_regs_strict(float& a0, float& a1, float& a2, float& a3,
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

__global__ __launch_bounds__(128, 2)
void k_fitq_dense_a8_wmma_bm16_splitk_p2(const int32_t* __restrict__ partial_i32,
                                         const float* __restrict__ amax_f32,
                                         const int32_t* __restrict__ sum_a_i32,
                                         const uint16_t* __restrict__ s_row_f16,
                                         const uint32_t* __restrict__ out_signs_u32,
                                         void* __restrict__ y_out,
                                         uint32_t M,
                                         uint32_t N,
                                         uint32_t rot_out,
                                         uint32_t num_splits,
                                         uint32_t ld_out,
                                         float unit,
                                         int32_t kC256,
                                         bool out_is_f32) {
    // 4 waves = 4 independent tokens per block (`m = blockIdx.y * 4 + wave`): every lane owns 4 contiguous
    // output columns in registers, so there is NO LDS and NO barrier (the wave32 Hadamard is pure
    // register + `__shfl_xor`). Early-exit on `m >= M` is wave-uniform and therefore deadlock-free.
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m    = blockIdx.y * 4u + wave;
    const uint32_t row0 = blockIdx.x * 128u;
    if (m >= M || row0 >= N) return;

    const uint32_t col4 = lane * 4u;
    const uint32_t g0   = row0 + col4;

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // columns >= N stay 0.0f (as the old `s_y[tid] = 0.0f`)
    if (g0 < N) {
        const uint64_t split_stride = static_cast<uint64_t>(M) * N;
        const int32_t* pbase = partial_i32 + static_cast<uint64_t>(m) * N + g0;
        int32_t tot[4] = {0, 0, 0, 0};
        // 128-bit loads need 4 full in-range columns and a 16-byte aligned `(s * M + m) * N + g0` for every split.
        const bool vec_in = ((g0 + 4u) <= N) && ((N & 3u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(partial_i32) & 15u) == 0u);
        if (vec_in) {
            for (uint32_t s = 0u; s < num_splits; ++s) {
                const int4 pv = *reinterpret_cast<const int4*>(pbase + static_cast<uint64_t>(s) * split_stride);
                tot[0] += pv.x;
                tot[1] += pv.y;
                tot[2] += pv.z;
                tot[3] += pv.w;
            }
        } else {
            for (uint32_t s = 0u; s < num_splits; ++s) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (g0 + i < N) tot[i] += pbase[static_cast<uint64_t>(s) * split_stride + i];
                }
            }
        }

        const float tok_s = (amax_f32[m] / 127.0f) * unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m]);
        float sr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(s_row_f16) & 7u) == 0u)) {
            const uint2 r2 = *reinterpret_cast<const uint2*>(s_row_f16 + g0);
            sr[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(r2.x & 0xFFFFu)));
            sr[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(r2.x >> 16)));
            sr[2] = __half2float(__ushort_as_half(static_cast<uint16_t>(r2.y & 0xFFFFu)));
            sr[3] = __half2float(__ushort_as_half(static_cast<uint16_t>(r2.y >> 16)));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) sr[i] = __half2float(__ushort_as_half(s_row_f16[g0 + i]));
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) a[i] = (256.0f * static_cast<float>(tot[i]) - bias) * tok_s * sr[i];
        }
    }

    // ALL 32 lanes (including those with `g0 >= N`) take part in the `__shfl_xor` butterflies.
    wave32_hadamard_regs_strict(a[0], a[1], a[2], a[3], lane, rot_out);

    if (out_is_f32) {
        float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m) * ld_out + g0;
        if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            if (rot_out > 1u) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) a[i] *= fitq_sign_at(out_signs_u32, g0 + i);
            }
            *reinterpret_cast<float4*>(dst) = make_float4(a[0], a[1], a[2], a[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) {
                    float v = a[i];
                    if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g0 + i);
                    dst[i] = v;
                }
            }
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m) * ld_out + g0;
        if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            uint32_t o[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                float v = a[i];
                if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g0 + i);
                o[i] = static_cast<uint32_t>(f2bf_rne(v));
            }
            *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) {
                    float v = a[i];
                    if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g0 + i);
                    dst[i] = f2bf_rne(v);
                }
            }
        }
    }
}

bool fitq_prefill_single_launch_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_PREFILL_SINGLE_LAUNCH");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// Max rows per BM=16 MoE tile for which the direct-register SIMT fast path replaces the WMMA tile.
// `MAGNETO_FITQ_BM16_SIMT_MAXROWS` (default 2, clamped to [0, 4]; 0 disables). Read once on the host and passed
// as a plain kernel argument => HipGraph-capture safe (the value is baked into the captured kernel node).
uint32_t fitq_bm16_simt_max_rows() noexcept {
    static const uint32_t v = []() -> uint32_t {
        constexpr uint32_t kDefaultSimtRows = 2u;
        const char* s = std::getenv("MAGNETO_FITQ_BM16_SIMT_MAXROWS");
        if (s == nullptr || s[0] == '\0') return kDefaultSimtRows;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return kDefaultSimtRows;
        return static_cast<uint32_t>(std::min<unsigned long>(x, kFitqSimtMaxRows));
    }();
    return v;
}

// `MAGNETO_FITQ_BM16_SPLIT_SIMT` (default OFF; `1` = launch separate low-VGPR SIMT kernels back-to-back with
// WMMA): inline SIMT inside `bm16_tiled` avoids +160 extra launches/step (+46.9 tok/s on 1x c=16). Read once on
// the host and only selects kernel args / launch => HipGraph-capture safe.
bool fitq_bm16_split_simt_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_BM16_SPLIT_SIMT");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// `MAGNETO_FITQ_MOE_BM64_1X8` (default OFF; `1` = `__launch_bounds__(256, 3)`): `(256, 2)` wins `4K` prefill
// (+26 tok/s on 1x FITQ5). Host-only kernel selection => HipGraph safe.
bool fitq_moe_bm64_1x8_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_BM64_1X8");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// `MAGNETO_FITQ_DENSE_1X8` (default ON; `0` disables): 1 x 8 wave layout for the `BM = 128` dense GEMM.
// Read once on the host and only selects which kernel is launched => HipGraph-capture safe.
bool fitq_dense_1x8_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_DENSE_1X8");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// `MAGNETO_FITQ_W13_BM64` (default ON; `0` disables): `BM = 64` tile-indexed het MoE `w13` for large prefill batches.
bool fitq_w13_bm64_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_W13_BM64");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// Phase 7B opt gates. Each is read ONCE from the environment (default ON; `0` restores the baseline kernels) and can be
// overridden at runtime by `fitq_set_wmma_opt_override_for_test` (-1 = use env). They are read on the HOST at launch time
// and only select which kernel instantiation is launched => HipGraph-capture safe.
//   which 0: `MAGNETO_FITQ_BM64_OPT`  (bm64 tiled w13 / w2: 2-stage weight prefetch)
//   which 1: `MAGNETO_FITQ_1X8_OPT`   (dense 1x8: K-loop register prefetch)
//   which 2: `MAGNETO_FITQ_BM16_OPT`  (bm16 tiled w13: WMMA K-loop weight prefetch)
constexpr int kFitqOptKinds = 3;
std::atomic<int> g_fitq_opt_override[kFitqOptKinds] = {{-1}, {-1}, {-1}};

bool fitq_wmma_opt_enabled(int which) noexcept {
    static const bool env_on[kFitqOptKinds] = {
        []() { const char* v = std::getenv("MAGNETO_FITQ_BM64_OPT");  return !(v != nullptr && v[0] == '0'); }(),
        []() { const char* v = std::getenv("MAGNETO_FITQ_1X8_OPT");   return !(v != nullptr && v[0] == '0'); }(),
        []() { const char* v = std::getenv("MAGNETO_FITQ_BM16_OPT");  return !(v != nullptr && v[0] == '0'); }(),
    };
    const int ov = g_fitq_opt_override[which].load(std::memory_order_relaxed);
    return (ov < 0) ? env_on[which] : (ov != 0);
}
bool fitq_bm64_opt_enabled() noexcept  { return fitq_wmma_opt_enabled(0); }
bool fitq_1x8_opt_enabled() noexcept   { return fitq_wmma_opt_enabled(1); }
bool fitq_bm16_opt_enabled() noexcept  { return fitq_wmma_opt_enabled(2); }

} // namespace

void fitq_set_wmma_opt_override_for_test(int which, int mode) {
    if (which >= 0 && which < kFitqOptKinds) g_fitq_opt_override[which].store(mode, std::memory_order_relaxed);
}

// ============================================================================
// Public Host Launchers
// ============================================================================

void launch_fitq_dense_a8_wmma(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* sum_a_i32,
                               const void* w_payload,
                               const void* s_row_f16,
                               const void* out_signs_u32,
                               void* y_bf16_out,
                               const FitqDenseParams& p,
                               void* splitk_ws) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.N + 127u) / 128u;
    const bool use_bm16 = (p.M <= 16u);
    const bool use_bm64 = (!use_bm16 && p.M <= 64u);
    const bool use_1x8  = (!use_bm16 && !use_bm64 && fitq_dense_1x8_enabled());
    const uint32_t gy = use_bm16 ? ((p.M + 15u) / 16u)
                      : (use_bm64 ? ((p.M + 63u) / 64u) : ((p.M + 127u) / 128u));
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;

    const uint32_t kSplits = (p.N <= 4096u) ? 4u : 2u;
    if (use_bm16 && splitk_ws != nullptr &&
        (p.kind == FitqStorageKind::Plain8 || p.kind == FitqStorageKind::Packed) &&
        p.N <= 8192u && p.K >= 2048u && p.rot_out <= 128u) {
        auto run_sk = [&]<int CT, bool IS_P8>() {
            const float   eff_unit = IS_P8 ? 1.0f : p.unit;
            const int32_t c256     = IS_P8 ? (128 * 256) : FitqTraits<CT>::kC256;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_bm16_splitk_p1<CT, IS_P8>),
                               dim3(gx, 1u, kSplits), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               w_payload,
                               static_cast<int32_t*>(splitk_ws),
                               p.M, p.N, p.K, kSplits);
            hipLaunchKernelGGL(k_fitq_dense_a8_wmma_bm16_splitk_p2,
                               dim3(gx, (p.M + 3u) / 4u), dim3(128), 0, s,
                               static_cast<const int32_t*>(splitk_ws),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.rot_out, kSplits, ld_out, eff_unit, c256, p.out_is_f32);
        };
        if (p.kind == FitqStorageKind::Plain8) {
            run_sk.template operator()<0, true>();
            return;
        }
        switch (p.code) {
            case FitqCodeType::T2:   run_sk.template operator()<0, false>(); return;
            case FitqCodeType::T2P5: run_sk.template operator()<1, false>(); return;
            case FitqCodeType::T3:   run_sk.template operator()<2, false>(); return;
            case FitqCodeType::T3P5: run_sk.template operator()<3, false>(); return;
            case FitqCodeType::T4:   run_sk.template operator()<4, false>(); return;
            case FitqCodeType::T5:   run_sk.template operator()<5, false>(); return;
            case FitqCodeType::T6:   run_sk.template operator()<6, false>(); return;
            default: break;
        }
    }

    auto run = [&]<int CT, bool IS_P8>() {
        if (use_bm16) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_bm16<CT, IS_P8>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out);
        } else if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma<CT, IS_P8, 64u>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out,
                               static_cast<uint16_t*>(p.y_out2), p.split_n);
        } else if (use_1x8) {
            auto run_1x8 = [&]<bool Opt>() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_1x8<CT, IS_P8, Opt>),
                                   dim3(gx, gy), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const float*>(amax_f32),
                                   static_cast<const int32_t*>(sum_a_i32),
                                   w_payload,
                                   static_cast<const uint16_t*>(s_row_f16),
                                   static_cast<const uint32_t*>(out_signs_u32),
                                   y_bf16_out,
                                   p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out,
                                   static_cast<uint16_t*>(p.y_out2), p.split_n);
            };
            // Plain8 has no opt path (already carried across chunks): never instantiate `Opt = true` for it.
            if constexpr (!IS_P8) {
                if (fitq_1x8_opt_enabled()) run_1x8.template operator()<true>();
                else                        run_1x8.template operator()<false>();
            } else {
                run_1x8.template operator()<false>();
            }
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma<CT, IS_P8, 128u>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out,
                               static_cast<uint16_t*>(p.y_out2), p.split_n);
        }
    };

    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
        return;
    }
    switch (p.code) {
        case FitqCodeType::T2:   run.template operator()<0, false>(); break;
        case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
        case FitqCodeType::T3:   run.template operator()<2, false>(); break;
        case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
        case FitqCodeType::T4:   run.template operator()<4, false>(); break;
        case FitqCodeType::T5:   run.template operator()<5, false>(); break;
        case FitqCodeType::T6:   run.template operator()<6, false>(); break;
        default: break;
    }
}

void launch_fitq_moe_w13_a8_wmma(void* stream,
                                 const void* a_sorted_i8,
                                 const void* amax_sorted_f32,
                                 const void* suma_sorted_i32,
                                 const void* wts_sorted_f32,
                                 const void* off_i32,
                                 const void* w13_payload,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,
                                 void* mid_a8_out,
                                 void* mid_amax_out,
                                 void* mid_suma_out,
                                 uint32_t total_pairs,
                                 uint32_t max_rows_per_expert,
                                 const FitqMoeParams& p) {
    if (total_pairs == 0u || max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    // Always use `BM = 64` for dual gate+up w13 so 2*(2*2)=8 v8i32 accs stay at 64 VGPRs (`PRIV=0`, 2 WGs/CU)!
    const uint32_t gy = (max_rows_per_expert + 63u) / 64u;
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_a8_wmma<CT, IS_P8, 64u>),
                           dim3(gx, gy, p.num_experts), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           w13_payload,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.unit, p.gate_cap, p.up_cap,
                           static_cast<uint32_t>(p.activation));
    };
    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
    } else {
        switch (p.code) {
            case FitqCodeType::T2:   run.template operator()<0, false>(); break;
            case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
            case FitqCodeType::T3:   run.template operator()<2, false>(); break;
            case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
            case FitqCodeType::T4:   run.template operator()<4, false>(); break;
            case FitqCodeType::T5:   run.template operator()<5, false>(); break;
            case FitqCodeType::T6:   run.template operator()<6, false>(); break;
            default: break;
        }
    }
    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32,
                                       /*is_grouped_off=*/true, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_a8_wmma(void* stream,
                                const void* mid_a8,
                                const void* mid_amax,
                                const void* mid_suma,
                                const void* off_i32,
                                const void* w2_payload,
                                const void* w2_srow_f16,
                                const void* w2_osigns_u32,
                                void* y_pair_bf16_out,
                                uint32_t max_rows_per_expert,
                                const FitqMoeParams& p) {
    if (max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    const bool use_bm64 = (max_rows_per_expert <= 64u);
    const uint32_t gy = use_bm64 ? ((max_rows_per_expert + 63u) / 64u)
                                 : ((max_rows_per_expert + 127u) / 128u);
    auto run = [&]<int CT, bool IS_P8>() {
        if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_a8_wmma<CT, IS_P8, 64u>),
                               dim3(gx, gy, p.num_experts), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               w2_payload,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out, p.unit);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_a8_wmma<CT, IS_P8, 128u>),
                               dim3(gx, gy, p.num_experts), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               w2_payload,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out, p.unit);
        }
    };
    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
        return;
    }
    switch (p.code) {
        case FitqCodeType::T2:   run.template operator()<0, false>(); break;
        case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
        case FitqCodeType::T3:   run.template operator()<2, false>(); break;
        case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
        case FitqCodeType::T4:   run.template operator()<4, false>(); break;
        case FitqCodeType::T5:   run.template operator()<5, false>(); break;
        case FitqCodeType::T6:   run.template operator()<6, false>(); break;
        default: break;
    }
}

void launch_fitq_moe_w13_het_a8_wmma(void* stream,
                                     const void* a_sorted_i8,
                                     const void* amax_sorted_f32,
                                     const void* suma_sorted_i32,
                                     const void* wts_sorted_f32,
                                     const void* off_i32,
                                     const void* w13_slab_u32,
                                     const FitqExpertDesc* w13_descs_dev,
                                     const uint32_t bucket_counts[kFitqNumCodeTypes],
                                     const void* const bucket_eids_dev[kFitqNumCodeTypes],
                                     const void* w13_srow_f16,
                                     const void* w13_osigns_u32,
                                     const void* w2_sign_in_u32,
                                     uint32_t w2_rot_in,
                                     void* mid_bf16_tmp,
                                     void* mid_a8_out,
                                     void* mid_amax_out,
                                     void* mid_suma_out,
                                     uint32_t total_pairs,
                                     uint32_t max_rows_per_expert,
                                     const FitqMoeParams& p) {
    if (total_pairs == 0u || max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    if (max_rows_per_expert <= 16u) {
        // Single-launch concurrent heterogeneous BM=16 INT8 WMMA across ALL experts!
        const uint32_t gz = fitq_avoid_2048_stall_gz(gx, 1u, p.num_experts, 8u);
        hipLaunchKernelGGL(k_fitq_moe_w13_het_a8_wmma_bm16_all,
                           dim3(gx, 1u, gz), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation), p.num_experts);
    } else if (max_rows_per_expert <= 32u && fitq_prefill_single_launch_enabled()) {
        // Short prompts (e.g. M=64..256): single-launch BM=32 cuts TTFT by 15-21% vs 6 bucketed launches!
        const uint32_t gy32 = (max_rows_per_expert + 31u) / 32u;
        const uint32_t gz32 = fitq_avoid_2048_stall_gz(gx, gy32, p.num_experts, 8u);
        hipLaunchKernelGGL(k_fitq_moe_w13_het_a8_wmma_bm32_all,
                           dim3(gx, gy32, gz32), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation), p.num_experts);
    } else {
        const uint32_t gy = (max_rows_per_expert + 63u) / 64u;
        auto run = [&]<int CT>() {
            const uint32_t cnt = bucket_counts[CT];
            if (cnt == 0u || bucket_eids_dev[CT] == nullptr) return;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma<CT, 64u>),
                               dim3(gx, gy, cnt), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_sorted_i8),
                               static_cast<const float*>(amax_sorted_f32),
                               static_cast<const int32_t*>(suma_sorted_i32),
                               static_cast<const float*>(wts_sorted_f32),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const int32_t*>(bucket_eids_dev[CT]),
                               static_cast<const uint32_t*>(w13_slab_u32),
                               w13_descs_dev,
                               static_cast<const uint16_t*>(w13_srow_f16),
                               static_cast<const uint32_t*>(w13_osigns_u32),
                               static_cast<uint16_t*>(mid_bf16_tmp),
                               p.hidden_size, p.inter_size,
                               p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
        };
        run.template operator()<0>();
        run.template operator()<1>();
        run.template operator()<2>();
        run.template operator()<3>();
        run.template operator()<4>();
        run.template operator()<5>();
        run.template operator()<6>();
    }

    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32,
                                       /*is_grouped_off=*/true, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_het_a8_wmma(void* stream,
                                    const void* mid_a8,
                                    const void* mid_amax,
                                    const void* mid_suma,
                                    const void* off_i32,
                                    const void* w2_slab_u32,
                                    const FitqExpertDesc* w2_descs_dev,
                                    const uint32_t bucket_counts[kFitqNumCodeTypes],
                                    const void* const bucket_eids_dev[kFitqNumCodeTypes],
                                    const void* w2_srow_f16,
                                    const void* w2_osigns_u32,
                                    void* y_pair_bf16_out,
                                    uint32_t max_rows_per_expert,
                                    const FitqMoeParams& p) {
    if (max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    if (max_rows_per_expert <= 16u) {
        // Single-launch concurrent heterogeneous BM=16 INT8 WMMA across ALL experts!
        const uint32_t gz = fitq_avoid_2048_stall_gz(gx, 1u, p.num_experts, 8u);
        hipLaunchKernelGGL(k_fitq_moe_w2_het_a8_wmma_bm16_all,
                           dim3(gx, 1u, gz), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           static_cast<uint16_t*>(y_pair_bf16_out),
                           p.hidden_size, p.inter_size, p.rot_out, p.num_experts);
        return;
    }
    if (max_rows_per_expert <= 32u && fitq_prefill_single_launch_enabled()) {
        const uint32_t gy64 = (max_rows_per_expert + 63u) / 64u;
        const uint32_t gz64 = fitq_avoid_2048_stall_gz(gx, gy64, p.num_experts, 8u);
        hipLaunchKernelGGL(k_fitq_moe_w2_het_a8_wmma_bm64_all,
                           dim3(gx, gy64, gz64), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           static_cast<uint16_t*>(y_pair_bf16_out),
                           p.hidden_size, p.inter_size, p.rot_out, p.num_experts);
        return;
    }
    const bool use_bm64 = (max_rows_per_expert <= 64u);
    const uint32_t gy = use_bm64 ? ((max_rows_per_expert + 63u) / 64u)
                                 : ((max_rows_per_expert + 127u) / 128u);
    auto run = [&]<int CT>() {
        const uint32_t cnt = bucket_counts[CT];
        if (cnt == 0u || bucket_eids_dev[CT] == nullptr) return;
        if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma<CT, 64u>),
                               dim3(gx, gy, cnt), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const int32_t*>(bucket_eids_dev[CT]),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma<CT, 128u>),
                               dim3(gx, gy, cnt), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const int32_t*>(bucket_eids_dev[CT]),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out);
        }
    };
    run.template operator()<0>();
    run.template operator()<1>();
    run.template operator()<2>();
    run.template operator()<3>();
    run.template operator()<4>();
    run.template operator()<5>();
    run.template operator()<6>();
}

// ============================================================================
// 4e. Tile-Indexed Single-Launch Het MoE INT8 WMMA host launchers
// ============================================================================
uint64_t fitq_moe_tile_ws_bytes(uint32_t total_pairs, uint32_t num_experts) {
    // 256 B header (`num_tiles_u32` at offset 0) + 256 B-aligned `tile_desc_u32[total_pairs + num_experts]`.
    return 256ULL + (((static_cast<uint64_t>(total_pairs) + static_cast<uint64_t>(num_experts)) * sizeof(uint32_t) + 255ULL) & ~255ULL);
}

void launch_fitq_moe_w13_het_a8_wmma_tiled(void* stream,
                                           const void* a_sorted_i8,
                                           const void* amax_sorted_f32,
                                           const void* suma_sorted_i32,
                                           const void* wts_sorted_f32,
                                           const void* off_i32,
                                           const void* w13_slab_u32,
                                           const FitqExpertDesc* w13_descs_dev,
                                           const void* w13_srow_f16,
                                           const void* w13_osigns_u32,
                                           const void* w2_sign_in_u32,
                                           uint32_t w2_rot_in,
                                           void* tile_ws,
                                           void* mid_bf16_tmp,
                                           void* mid_a8_out,
                                           void* mid_amax_out,
                                           void* mid_suma_out,
                                           uint32_t total_pairs,
                                           uint32_t max_rows_per_expert,
                                           const FitqMoeParams& p) {
    if (total_pairs == 0u || max_rows_per_expert == 0u || p.num_experts == 0u || tile_ws == nullptr) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t* num_tiles_u32  = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    if (max_rows_per_expert <= 16u) {
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 16u);
        const uint32_t max_tiles = std::min(total_pairs, p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        const uint32_t simt_rows = fitq_bm16_simt_max_rows();
        const uint32_t split     = (simt_rows != 0u && fitq_bm16_split_simt_enabled()) ? 1u : 0u;
        if (split != 0u) {
            hipLaunchKernelGGL(k_fitq_moe_w13_het_simt_bm16_tiled,
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_sorted_i8),
                               static_cast<const float*>(amax_sorted_f32),
                               static_cast<const int32_t*>(suma_sorted_i32),
                               static_cast<const float*>(wts_sorted_f32),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const uint32_t*>(w13_slab_u32),
                               w13_descs_dev,
                               static_cast<const uint16_t*>(w13_srow_f16),
                               static_cast<const uint32_t*>(w13_osigns_u32),
                               static_cast<uint16_t*>(mid_bf16_tmp),
                               static_cast<const uint32_t*>(num_tiles_u32),
                               static_cast<const uint32_t*>(tile_desc_u32),
                               p.hidden_size, p.inter_size,
                               p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation),
                               simt_rows);
        }
        // `MAGNETO_FITQ_BM16_OPT` (default ON): 3-deep WMMA K-loop weight prefetch ring for the aligned shape.
        auto launch_bm16_w13 = [&]<bool Opt>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm16_tiled<Opt>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<const uint32_t*>(num_tiles_u32),
                           static_cast<const uint32_t*>(tile_desc_u32),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation),
                           simt_rows, split);
        };
        if (fitq_bm16_opt_enabled()) launch_bm16_w13.template operator()<true>();
        else                         launch_bm16_w13.template operator()<false>();
    } else if (fitq_w13_bm64_enabled() &&
               (p.num_rows >= 1024u ||
                static_cast<uint64_t>(total_pairs) >= static_cast<uint64_t>(p.num_experts) * 32ULL)) {
        // BM = 64 tiles: tile count <= the BM = 32 count (`ceil(cnt/64) <= ceil(cnt/32)`), so the
        // `fitq_moe_tile_ws_bytes(total_pairs, num_experts)` workspace (`total_pairs + num_experts` descs) always suffices.
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 64u);
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run_w13 = [&]<int MinB, bool Opt>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm64_tiled<MinB, Opt>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<const uint32_t*>(num_tiles_u32),
                           static_cast<const uint32_t*>(tile_desc_u32),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
        };
        // `kOpt` (2-stage weight prefetch) is instantiated for `MinB = 2` only: the `(256, 3)` variant has the tightest
        // VGPR cap, so it keeps the baseline K-loop (no spill risk).
        if (fitq_moe_bm64_1x8_enabled())      run_w13.template operator()<3, false>();
        else if (fitq_bm64_opt_enabled())     run_w13.template operator()<2, true>();
        else                                  run_w13.template operator()<2, false>();
    } else {
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 32u);
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 31u) / 32u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        hipLaunchKernelGGL(k_fitq_moe_w13_het_a8_wmma_bm32_tiled,
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<const uint32_t*>(num_tiles_u32),
                           static_cast<const uint32_t*>(tile_desc_u32),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
    }

    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32,
                                       /*is_grouped_off=*/true, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

template <bool kAtomicF32>
void fitq_launch_moe_w2_tiled_impl(void* stream,
                                   const void* mid_a8,
                                   const void* mid_amax,
                                   const void* mid_suma,
                                   const void* off_i32,
                                   const void* w2_slab_u32,
                                   const FitqExpertDesc* w2_descs_dev,
                                   const void* w2_srow_f16,
                                   const void* w2_osigns_u32,
                                   const void* src_pair_i32,
                                   void* tile_ws,
                                   void* out_ptr,
                                   uint32_t total_pairs,
                                   uint32_t max_rows_per_expert,
                                   const FitqMoeParams& p) {
    if (total_pairs == 0u || max_rows_per_expert == 0u || p.num_experts == 0u || tile_ws == nullptr) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t* num_tiles_u32  = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    const auto* sp_ptr = static_cast<const int32_t*>(src_pair_i32);
    if (max_rows_per_expert <= 16u) {
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 16u);
        const uint32_t max_tiles = std::min(total_pairs, p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        const uint32_t simt_rows = fitq_bm16_simt_max_rows();
        const uint32_t split     = (simt_rows != 0u && fitq_bm16_split_simt_enabled()) ? 1u : 0u;
        if (split != 0u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_bm16_tiled<kAtomicF32>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               out_ptr,
                               static_cast<const uint32_t*>(num_tiles_u32),
                               static_cast<const uint32_t*>(tile_desc_u32),
                               p.hidden_size, p.inter_size, p.rot_out, simt_rows, sp_ptr, p.topk);
        }
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm16_tiled<kAtomicF32>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           out_ptr,
                           static_cast<const uint32_t*>(num_tiles_u32),
                           static_cast<const uint32_t*>(tile_desc_u32),
                           p.hidden_size, p.inter_size, p.rot_out, simt_rows, split, sp_ptr, p.topk);
    } else {
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 64u);
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run_w2 = [&]<int MinB, bool Opt>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm64_tiled<MinB, kAtomicF32, Opt>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               out_ptr,
                               static_cast<const uint32_t*>(num_tiles_u32),
                               static_cast<const uint32_t*>(tile_desc_u32),
                               p.hidden_size, p.inter_size, p.rot_out, sp_ptr, p.topk);
        };
        if (fitq_moe_bm64_1x8_enabled())      run_w2.template operator()<3, false>();
        else if (fitq_bm64_opt_enabled())     run_w2.template operator()<2, true>();
        else                                  run_w2.template operator()<2, false>();
    }
}

void launch_fitq_moe_w2_het_a8_wmma_tiled(void* stream,
                                          const void* mid_a8,
                                          const void* mid_amax,
                                          const void* mid_suma,
                                          const void* off_i32,
                                          const void* w2_slab_u32,
                                          const FitqExpertDesc* w2_descs_dev,
                                          const void* w2_srow_f16,
                                          const void* w2_osigns_u32,
                                          void* tile_ws,
                                          void* y_pair_bf16_out,
                                          uint32_t total_pairs,
                                          uint32_t max_rows_per_expert,
                                          const FitqMoeParams& p) {
    fitq_launch_moe_w2_tiled_impl<false>(stream, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32, w2_descs_dev,
                                         w2_srow_f16, w2_osigns_u32, nullptr, tile_ws, y_pair_bf16_out, total_pairs,
                                         max_rows_per_expert, p);
}

void launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(void* stream,
                                                 const void* mid_a8,
                                                 const void* mid_amax,
                                                 const void* mid_suma,
                                                 const void* off_i32,
                                                 const void* w2_slab_u32,
                                                 const FitqExpertDesc* w2_descs_dev,
                                                 const void* w2_srow_f16,
                                                 const void* w2_osigns_u32,
                                                 const void* src_pair_i32,
                                                 void* tile_ws,
                                                 void* out_f32,
                                                 uint32_t total_pairs,
                                                 uint32_t max_rows_per_expert,
                                                 const FitqMoeParams& p) {
    fitq_launch_moe_w2_tiled_impl<true>(stream, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32, w2_descs_dev,
                                        w2_srow_f16, w2_osigns_u32, src_pair_i32, tile_ws, out_f32, total_pairs,
                                        max_rows_per_expert, p);
}

// ============================================================================
// 5. BF16 WMMA Small Exact Projection (`sink_proj [24, 2304]`, `kv_taps [32, 2304]`)
// ============================================================================
namespace {

typedef __bf16 fitq_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  fitq_v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fitq_v8f32 fitq_wmma_bf16_16x16x16(fitq_v8bf16 a, fitq_v8bf16 b, fitq_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__global__ __launch_bounds__(256, 2)
void k_fitq_small_bf16_proj_wmma(const uint16_t* __restrict__ x_bf16,
                                 const uint16_t* __restrict__ w_bf16,
                                 uint16_t* __restrict__ y_bf16,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K) {
    constexpr uint32_t BM        = 64u;
    constexpr uint32_t BN        = 32u;
    constexpr uint32_t BK        = 32u;
    constexpr uint32_t BK_STRIDE = BK + 8u; // 40 bf16 = 80 B/row -> conflict-free LDS

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 1; // 0..3
    const uint32_t n_wave = wave & 1u; // 0..1
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    __shared__ uint16_t sh_x[2][BM][BK_STRIDE];
    __shared__ uint16_t sh_w[2][BN][BK_STRIDE];

    const uint32_t rows = min(BM, M - m0);
    const uint32_t xr_l = tid >> 2;
    const uint32_t xc_l = (tid & 3u) << 3;
    const uint32_t wr_l = tid >> 2;
    const uint32_t wc_l = (tid & 3u) << 3;

    auto load_x = [&](uint32_t k_off) -> uint4 {
        if (xr_l < rows && (k_off + xc_l) < K) {
            return *reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<uint64_t>(m0 + xr_l) * K + k_off + xc_l);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](uint32_t k_off) -> uint4 {
        if (tid < 128u && (n0 + wr_l) < N && (k_off + wc_l) < K) {
            return *reinterpret_cast<const uint4*>(
                w_bf16 + static_cast<uint64_t>(n0 + wr_l) * K + k_off + wc_l);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    uint32_t buf = 0u;
    *reinterpret_cast<uint4*>(&sh_x[0][xr_l][xc_l]) = load_x(0u);
    if (tid < 128u) {
        *reinterpret_cast<uint4*>(&sh_w[0][wr_l][wc_l]) = load_w(0u);
    }
    lds_barrier();

    fitq_v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t num_kc = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool has_next = (kc + 1u < num_kc);
        uint4 x_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_nxt = load_x((kc + 1u) * BK);
            w_nxt = load_w((kc + 1u) * BK);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ko = ks * 16u + (k_half << 3);
            const uint4 ax = *reinterpret_cast<const uint4*>(&sh_x[buf][m_wave * 16u + l_idx][ko]);
            const uint4 bx = *reinterpret_cast<const uint4*>(&sh_w[buf][n_wave * 16u + l_idx][ko]);
            acc = fitq_wmma_bf16_16x16x16(__builtin_bit_cast(fitq_v8bf16, ax),
                                          __builtin_bit_cast(fitq_v8bf16, bx),
                                          acc);
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&sh_x[next_buf][xr_l][xc_l]) = x_nxt;
            if (tid < 128u) {
                *reinterpret_cast<uint4*>(&sh_w[next_buf][wr_l][wc_l]) = w_nxt;
            }
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint32_t col_g = n0 + n_wave * 16u + l_idx;
    if (col_g < N) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_g = m0 + m_wave * 16u + k_half * 8u + j;
            if (row_g < M) {
                y_bf16[static_cast<uint64_t>(row_g) * N + col_g] = f2bf_rne(acc[j]);
            }
        }
    }
}

} // namespace

void launch_fitq_plain8_inproj4_wmma_bm16(void* stream, const FitqInProj4Params& p) {
    if (p.M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    launch_fitq_rotate_quant_a8_quad(stream, p);
    hipLaunchKernelGGL(k_fitq_plain8_inproj4_wmma_bm16,
                       dim3(67u), dim3(256), 0, s,
                       static_cast<const int8_t*>(p.a8_quad_scratch),
                       static_cast<const float*>(p.amax_quad_scratch),
                       static_cast<const int32_t*>(p.suma_quad_scratch),
                       static_cast<const uint8_t*>(p.wq_payload),
                       static_cast<const uint8_t*>(p.wk_payload),
                       static_cast<const uint8_t*>(p.wv_payload),
                       static_cast<const uint8_t*>(p.wgr_payload),
                       static_cast<const uint16_t*>(p.wq_srow_f16),
                       static_cast<const uint16_t*>(p.wk_srow_f16),
                       static_cast<const uint16_t*>(p.wv_srow_f16),
                       static_cast<const uint16_t*>(p.wgr_srow_f16),
                       static_cast<const uint32_t*>(p.wq_osigns_u32),
                       static_cast<const uint32_t*>(p.wk_osigns_u32),
                       static_cast<const uint32_t*>(p.wv_osigns_u32),
                       static_cast<const uint32_t*>(p.wgr_osigns_u32),
                       static_cast<uint16_t*>(p.out_q_bf16),
                       static_cast<uint16_t*>(p.out_gate_bf16),
                       static_cast<uint16_t*>(p.out_k_bf16),
                       static_cast<uint16_t*>(p.out_v_bf16),
                       static_cast<uint16_t*>(p.out_r_bf16),
                       p.M);
}

void launch_fitq_plain8_inproj5_wmma_bm16(void* stream,
                                          const void* a_i8,
                                          const void* amax_f32,
                                          const void* sum_a_i32,
                                          const void* w_payload,
                                          const void* s_row_f16,
                                          const void* out_signs_u32,
                                          void* out_q_bf16,
                                          void* out_gate_bf16,
                                          void* out_k_bf16,
                                          void* out_v_bf16,
                                          void* out_r_bf16,
                                          uint32_t M,
                                          uint32_t K) {
    if (M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_plain8_inproj5_wmma_bm16,
                       dim3(67u), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       static_cast<const uint8_t*>(w_payload),
                       static_cast<const uint16_t*>(s_row_f16),
                       static_cast<const uint32_t*>(out_signs_u32),
                       static_cast<uint16_t*>(out_q_bf16),
                       static_cast<uint16_t*>(out_gate_bf16),
                       static_cast<uint16_t*>(out_k_bf16),
                       static_cast<uint16_t*>(out_v_bf16),
                       static_cast<uint16_t*>(out_r_bf16),
                       M, K);
}

void launch_fitq_small_bf16_proj_wmma(void* stream,
                                      const void* x_bf16,
                                      const void* w_bf16,
                                      void* out_y_bf16,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K) {
    if (M == 0u || N == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (N + 31u) / 32u;
    const uint32_t gy = (M + 63u) / 64u;
    hipLaunchKernelGGL(k_fitq_small_bf16_proj_wmma,
                       dim3(gx, gy), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint16_t*>(w_bf16),
                       static_cast<uint16_t*>(out_y_bf16),
                       M, N, K);
}

} // namespace magneto::kernels
