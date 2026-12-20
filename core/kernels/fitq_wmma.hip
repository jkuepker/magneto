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
#include "fitq_p30w2_moe.hpp"
#include "fitq_p31_moe.hpp"
#include "fitq_wmma_p30.hpp"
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
// 1a-p24. Dense INT8 WMMA GEMM, 1 x 8 wave layout — P24 (`MAGNETO_FITQ_PF_1X8_P24`)
// ============================================================================
// Improvements over `k_fitq_dense_a8_wmma_1x8` (100% 0-bit-diff, <= 21 KiB LDS -> 2 WGs/CU, PRIV=0):
//   1. Linearized 1D grid padded via `avoid_2048_wave_stall` (eliminates exact 2048*k wave stalls at M=8192).
//   2. Workgroup-uniform grouped L2 tile swizzling (`swizzle_gm`, SGPR-only math): sweeps `swizzle_gm` M-blocks per
//      N-block so concurrent WGs reuse both weight tiles and activation strips in R9700's 4 MiB L2.
//   3. Zero-copy 2-chunk-deep A register prefetch (`x_a` / `x_b` ping-pong across unrolled 2-chunk iterations) +
//      4-slot zero-copy W register prefetch (`b0..b3` for Plain8 = 48 WMMAs / 1.5 chunks ahead; `w0..w3` for Packed =
//      32 WMMAs / 1 full chunk ahead) + double-buffered LDS A-fragment streaming inside the 8 M-tile WMMA loop.
template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_1x8_p24(const int8_t* __restrict__ a_i8,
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
                                  uint16_t* __restrict__ y_out2_bf16,
                                  uint32_t split_n,
                                  uint32_t swizzle_gm) {
    constexpr uint32_t BM      = 128u;
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = 8u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t nbk = (N + BN - 1u) / BN;
    const uint32_t mbk = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    if (pid >= nbk * mbk) return;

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

    const bool     use_split2 = (!out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && n0 >= split_n);
    const uint32_t ld_out     = use_split2 ? (in_second ? (N - split_n) : split_n)
                                           : ((out_stride > 0u) ? out_stride : N);
    const uint32_t dst_col0   = in_second ? (n0 - split_n) : n0;
    uint16_t* const bf16_base = in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out);

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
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
    [[maybe_unused]] auto load_b_p8_half = [&](uint32_t k_off, uint32_t q) -> uint4 {
        const uint32_t col_k = k_off + (k_half << 5) + q * 16u;
        const uint32_t row_g = row_w + l_idx;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row_g < N && col_k < K) {
            val = *reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(row_g) * K + col_k);
        }
        return val;
    };

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;

    // Prime 2-chunk-deep A register ring (`x_a` = even chunks, `x_b` = odd chunks) and 4-slot W register ring.
    uint4 x_a[kVecsPerThread];
    uint4 x_b[kVecsPerThread];
    #pragma unroll
    for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
        x_a[i] = make_uint4(0u, 0u, 0u, 0u);
        x_b[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    prefetch_x_regs(0u, x_a);
    if (num_k_chunks > 1u) prefetch_x_regs(BK, x_b);

    [[maybe_unused]] uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint4 b2 = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint4 b3 = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint2 w0 = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 w1 = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 w2 = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 w3 = make_uint2(0u, 0u);
    if constexpr (IS_PLAIN8) {
        b0 = load_b_p8_half(0u, 0u);
        b1 = load_b_p8_half(0u, 1u);
        if (num_k_chunks > 1u) {
            b2 = load_b_p8_half(BK, 0u);
            b3 = load_b_p8_half(BK, 1u);
        }
    } else {
        if (row_w < N) {
            if (0u < nt_k) w0 = fetch_tile_16x16_regs<CT>(w_row_ptr + 0ULL * FitqTraits<CT>::kW, lane);
            if (1u < nt_k) w1 = fetch_tile_16x16_regs<CT>(w_row_ptr + 1ULL * FitqTraits<CT>::kW, lane);
            if (2u < nt_k) w2 = fetch_tile_16x16_regs<CT>(w_row_ptr + 2ULL * FitqTraits<CT>::kW, lane);
            if (3u < nt_k) w3 = fetch_tile_16x16_regs<CT>(w_row_ptr + 3ULL * FitqTraits<CT>::kW, lane);
        }
    }

    store_x_regs(0u, x_a);
    lds_barrier();
    if (num_k_chunks > 2u) prefetch_x_regs(2u * BK, x_a);

    [[maybe_unused]] auto run_plain8_half = [&](uint32_t buf_idx, uint32_t q, const uint4& bq) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t ks      = q * 2u + sub;
            const uint32_t k_a_off = (k_half << 5) + ks * 8u;
            const uint2    b_frag  = (sub == 0u) ? make_uint2(bq.x, bq.y) : make_uint2(bq.z, bq.w);
            uint2 a_cur = *reinterpret_cast<const uint2*>(&sh.m.x[buf_idx][l_idx][k_a_off]);
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES - 1u; ++ms) {
                const uint2 a_nxt = *reinterpret_cast<const uint2*>(&sh.m.x[buf_idx][(ms + 1u) * 16u + l_idx][k_a_off]);
                acc[ms] = fitq_wmma_i32_iu8(a_cur, b_frag, acc[ms]);
                a_cur = a_nxt;
            }
            acc[M_TILES - 1u] = fitq_wmma_i32_iu8(a_cur, b_frag, acc[M_TILES - 1u]);
        }
    };
    [[maybe_unused]] auto run_packed_step = [&](uint32_t buf_idx, uint32_t ks, uint32_t tj_cur, uint2& w_slot) {
        if (tj_cur >= nt_k) return;
        const uint32_t k_sub_off = ks * 16u + (k_half << 3);
        uint2 b_frag = make_uint2(0u, 0u);
        if (row_w < N) {
            b_frag = unpack_tile_16x16_regs<CT>(w_slot, lmap);
            const uint32_t tj_next = tj_cur + 4u;
            w_slot = (tj_next < nt_k)
                ? fetch_tile_16x16_regs<CT>(w_row_ptr + static_cast<uint64_t>(tj_next) * FitqTraits<CT>::kW, lane)
                : make_uint2(0u, 0u);
        }
        uint2 a_cur = *reinterpret_cast<const uint2*>(&sh.m.x[buf_idx][l_idx][k_sub_off]);
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES - 1u; ++ms) {
            const uint2 a_nxt = *reinterpret_cast<const uint2*>(&sh.m.x[buf_idx][(ms + 1u) * 16u + l_idx][k_sub_off]);
            acc[ms] = fitq_wmma_i32_iu8(a_cur, b_frag, acc[ms]);
            a_cur = a_nxt;
        }
        acc[M_TILES - 1u] = fitq_wmma_i32_iu8(a_cur, b_frag, acc[M_TILES - 1u]);
    };

    for (uint32_t kc = 0u; kc < num_k_chunks; kc += 2u) {
        // Phase 0: even chunk `kc` from `sh.m.x[0]`
        const uint32_t k_base0 = kc * BK;
        if constexpr (IS_PLAIN8) {
            run_plain8_half(0u, 0u, b0);
            if (kc + 2u < num_k_chunks) b0 = load_b_p8_half(k_base0 + 2u * BK, 0u);
            run_plain8_half(0u, 1u, b1);
            if (kc + 2u < num_k_chunks) b1 = load_b_p8_half(k_base0 + 2u * BK, 1u);
        } else {
            const uint32_t tj0 = k_base0 >> 4;
            run_packed_step(0u, 0u, tj0 + 0u, w0);
            run_packed_step(0u, 1u, tj0 + 1u, w1);
            run_packed_step(0u, 2u, tj0 + 2u, w2);
            run_packed_step(0u, 3u, tj0 + 3u, w3);
        }

        if (kc + 1u < num_k_chunks) {
            store_x_regs(1u, x_b);
            if (kc + 3u < num_k_chunks) prefetch_x_regs((kc + 3u) * BK, x_b);
            lds_barrier();

            // Phase 1: odd chunk `kc + 1` from `sh.m.x[1]`
            const uint32_t k_base1 = (kc + 1u) * BK;
            if constexpr (IS_PLAIN8) {
                run_plain8_half(1u, 0u, b2);
                if (kc + 3u < num_k_chunks) b2 = load_b_p8_half(k_base1 + 2u * BK, 0u);
                run_plain8_half(1u, 1u, b3);
                if (kc + 3u < num_k_chunks) b3 = load_b_p8_half(k_base1 + 2u * BK, 1u);
            } else {
                const uint32_t tj1 = k_base1 >> 4;
                run_packed_step(1u, 0u, tj1 + 0u, w0);
                run_packed_step(1u, 1u, tj1 + 1u, w1);
                run_packed_step(1u, 2u, tj1 + 2u, w2);
                run_packed_step(1u, 3u, tj1 + 3u, w3);
            }

            if (kc + 2u < num_k_chunks) {
                store_x_regs(0u, x_a);
                if (kc + 4u < num_k_chunks) prefetch_x_regs((kc + 4u) * BK, x_a);
                lds_barrier();
            }
        }
    }

    const uint32_t col_g  = row_w + l_idx;
    const float    sr_val = (col_g < N) ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;

    // Epilogue: verbatim `k_fitq_dense_a8_wmma_1x8` (8 strips of 16 rows reusing `sh.epi[16][128]`).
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
                               uint32_t out_stride,
                               uint16_t* __restrict__ y_out2_bf16 = nullptr,
                               uint32_t split_n = 0u) {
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
    // P17 W4: exact BN = 128 split output (same predicate as `k_fitq_dense_a8_wmma_1x8`): columns `[0, split_n)` -> `y_out`,
    // `[split_n, N)` -> `y_out2` (both densely packed, `ld = split_n` / `N - split_n`).
    const bool     use_split2 = (!out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && n0 >= split_n);
    const uint32_t ld_out     = use_split2 ? (in_second ? (N - split_n) : split_n)
                                           : ((out_stride > 0u) ? out_stride : N);
    const uint32_t dst_col0   = in_second ? (n0 - split_n) : n0;
    uint16_t* const bf16_base = in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out);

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
                uint16_t* dst = bf16_base + static_cast<uint64_t>(m0 + r_sub) * ld_out + dst_col0 + col4;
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
// `kGather` (P25, `MAGNETO_FITQ_BM16_GATHER_P25`): read `a_i8` directly from unsorted `[T, H]` via `src_pair_i32[p] / topk`.
template <int CT, bool kAligned, bool kOpt = false, bool kGather = false>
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
                                                         v8i32& acc_u,
                                                         const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                         uint32_t topk = 8u) {
    constexpr uint32_t BK = 128u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_row_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    uint64_t g_row_off = 0u;
    if constexpr (kGather) {
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            if (r_loc < rows) {
                const uint32_t sp  = static_cast<uint32_t>(src_pair_i32[p0 + r_loc]);
                const uint32_t tok = (topk == 8u) ? (sp >> 3) : (sp / topk);
                g_row_off = static_cast<uint64_t>(tok) * H;
            }
        }
    } else {
        (void)src_pair_i32;
        (void)topk;
        (void)g_row_off;
    }

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            if (r_loc < rows && (kAligned || (k_off + c_loc) < H)) {
                if constexpr (kGather) {
                    val = *reinterpret_cast<const uint4*>(a_sorted_i8 + g_row_off + k_off + c_loc);
                } else {
                    val = *reinterpret_cast<const uint4*>(
                        a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
                }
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
// P17 W3 `kOpt` (`MAGNETO_FITQ_BM16_OPT`, aligned shape only): 3-deep register weight prefetch ring, mirroring
// `fitq_wmma_bm16_w13_kloop` (tiles `t + 1 .. t + 3` in flight while tile `t` is dequantized + consumed; +6 VGPRs).
template <int CT, bool kAligned, bool kOpt = false>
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
    if constexpr (kAligned && kOpt) {
        // `nt_tiles = num_k_chunks * 8 == I / 16 >= 8` (aligned => `I % 128 == 0`). Same (A, B) pairs in the same order
        // as the 1-deep path => bit-identical int32 accumulator.
        const uint64_t kW       = FitqTraits<CT>::kW;
        const uint32_t nt_tiles = num_k_chunks * 8u;
        uint2 w_c0 = fetch_tile_16x16_regs<CT>(w_row_ptr, lane);
        uint2 w_c1 = fetch_tile_16x16_regs<CT>(w_row_ptr + kW, lane);
        uint2 w_c2 = fetch_tile_16x16_regs<CT>(w_row_ptr + 2u * kW, lane);
        for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (kc + 1u < num_k_chunks);

            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) x_next = prefetch_x((kc + 1u) * BK);

            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t t = kc * 8u + ks;
                uint2 w_c3 = make_uint2(0u, 0u);
                if (t + 3u < nt_tiles) {
                    w_c3 = fetch_tile_16x16_regs<CT>(w_row_ptr + static_cast<uint64_t>(t + 3u) * kW, lane);
                }

                const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
                const uint2 b_frag = unpack_tile_16x16_regs<CT>(w_c0, lmap);
                w_c0 = w_c1;
                w_c1 = w_c2;
                w_c2 = w_c3;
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

// P17 W3 `kCT` (see `fitq_dispatch_bm64_w2`): `kCT >= 0` => ONE compile-time K-loop (no 7-way switch), `kCT == -2` =>
// every code type except t4 / t6, `kCT == -1` => all 7 (pre-P17). K-loop bodies are unchanged => 0-bit-diff.
// P23 `kCT == -3` (`MAGNETO_FITQ_DEC_P23`): ONLY t4 / t6 (2-way switch; the 5 other K-loop bodies are compiled out). The
// kernel early-exits block-uniformly on any other code type, and the host only selects it for `code_mask & 0x7F == 0x50`.
template <bool kAligned, bool kOpt = false, int kCT = -1, bool kGather = false>
__device__ __forceinline__ void fitq_dispatch_bm16_w13(uint32_t ct,
                                                       const int8_t* __restrict__ a_sorted_i8,
                                                       const uint32_t* __restrict__ exp_st,
                                                       int8_t (&sh_x)[2][16][144],
                                                       uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                       uint32_t row_w, uint32_t tid, uint32_t lane,
                                                       uint32_t l_idx, uint32_t k_half,
                                                       v8i32& acc_g, v8i32& acc_u,
                                                       const int32_t* __restrict__ sp = nullptr,
                                                       uint32_t tk = 8u) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm16_w13_kloop<(kCT >= 0 ? kCT : 0), kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w13_kloop<0, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w13_kloop<1, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w13_kloop<2, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w13_kloop<3, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_wmma_bm16_w13_kloop<4, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w13_kloop<5, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_wmma_bm16_w13_kloop<6, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            default: break;
        }
    }
}

template <bool kAligned, bool kOpt = false, int kCT = -1>
__device__ __forceinline__ void fitq_dispatch_bm16_w2(uint32_t ct,
                                                      const int8_t* __restrict__ mid_a8,
                                                      const uint32_t* __restrict__ exp_st,
                                                      int8_t (&sh_x)[2][16][144],
                                                      uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                      uint32_t row_w, uint32_t tid, uint32_t lane,
                                                      uint32_t l_idx, uint32_t k_half,
                                                      v8i32& acc) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm16_w2_kloop<(kCT >= 0 ? kCT : 0), kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w2_kloop<0, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w2_kloop<1, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w2_kloop<2, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w2_kloop<3, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_wmma_bm16_w2_kloop<4, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_wmma_bm16_w2_kloop<5, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_wmma_bm16_w2_kloop<6, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            default: break;
        }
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

// P17 `kCT` (compile-time code-type restriction, `MAGNETO_FITQ_MOE_T46_PF_P17`):
//   `kCT >= 0` : the block's expert is guaranteed to be code type `kCT` (kernel early-exits otherwise) => ONE K-loop
//                body, no per-block code-type switch (lower VGPR / I-cache pressure than the all-7 switch).
//   `kCT == -2`: every code type EXCEPT t4 / t6 (those are handled by the `kCT == 4` / `kCT == 6` launches).
//   `kCT == -1`: all 7 code types (pre-P17 behaviour).
//   `kCT == -3`: ONLY t4 / t6 (P30W2 `MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2`: ONE launch for both, block-uniform 2-way switch;
//                the 5 other K-loop bodies are compiled out; the kernel early-exits on any other code type).
// The K-loop bodies are the unchanged `fitq_wmma_bm64_w2_tiled_kloop<CT, ...>` => 0-bit-diff by construction.
template <bool kAligned, bool kOpt = false, int kCT = -1>
__device__ __forceinline__ void fitq_dispatch_bm64_w2(uint32_t ct,
                                                      const int8_t* __restrict__ mid_a8,
                                                      const uint32_t* __restrict__ exp_st,
                                                      int8_t (&sh_x)[2][64][80],
                                                      uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                      uint32_t row_w, uint32_t tid, uint32_t lane,
                                                      uint32_t l_idx, uint32_t k_half,
                                                      v8i32 acc[4]) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm64_w2_tiled_kloop<(kCT >= 0 ? kCT : 0), kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w2_tiled_kloop<0, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w2_tiled_kloop<1, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w2_tiled_kloop<2, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w2_tiled_kloop<3, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_wmma_bm64_w2_tiled_kloop<4, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w2_tiled_kloop<5, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_wmma_bm64_w2_tiled_kloop<6, kAligned, kOpt>(mid_a8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            default: break;
        }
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

// P17 W4 `MAGNETO_FITQ_MOE_BM16_SIMT_T46_P17` kernel specialization `kMode` of the dedicated split-SIMT kernels, derived on
// the host from `FitqMoeParams::code_mask` (a SUPERSET of the real code types): 0 = generic (all 7 code types), 1 = only
// t4, 2 = only t6, 3 = t4 and / or t6. It selects the tile helpers' `kCT` (`-1` all / `4` / `6` / `-3` = ONLY t4 / t6 => the
// 5 other K-loop bodies are compiled out of the single launch's decode switch). 0-bit-diff vs `kMode == 0`.
constexpr int fitq_simt_mode_kct(uint32_t kMode) {
    return kMode == 1u ? 4 : (kMode == 2u ? 6 : (kMode == 3u ? -3 : -1));
}
// Block-uniform: the expert's code type is representable by `kMode` (`kMode == 0`: always).
__device__ __forceinline__ bool fitq_simt_mode_accepts(uint32_t kMode, uint32_t ct) {
    return kMode == 0u || (kMode == 1u && ct == 4u) || (kMode == 2u && ct == 6u) || (kMode == 3u && (ct == 4u || ct == 6u));
}

// Cooperative stage of `rows (<= 4)` activation rows (`K % 16 == 0`) into LDS `sh_a[r * stride + c]`.
// Block-uniform entry; the lane-dependent trip count contains NO barrier.
// P25 `kGather`: read unsorted `src[tok]` (`tok = src_pair_i32[p0 + r] / topk`), avoiding `k_fitq_moe_gather_a8`.
template <bool kGather = false>
__device__ __forceinline__ void fitq_simt_stage_a(int8_t* __restrict__ sh_a,
                                                  uint32_t stride,
                                                  const int8_t* __restrict__ src,
                                                  uint32_t p0,
                                                  uint32_t rows,
                                                  uint32_t K,
                                                  uint32_t tid,
                                                  const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                  uint32_t topk = 8u) {
    if constexpr (!kGather) {
        (void)src_pair_i32;
        (void)topk;
    }
    const uint32_t vpr = K >> 4; // 16-byte vectors per row
    const uint32_t nv  = rows * vpr;
    for (uint32_t v = tid; v < nv; v += 256u) {
        const uint32_t r = v / vpr;
        const uint32_t c = (v - r * vpr) << 4;
        uint32_t src_row = p0 + r;
        if constexpr (kGather) {
            const uint32_t sp = static_cast<uint32_t>(src_pair_i32[p0 + r]);
            src_row = (topk == 8u) ? (sp >> 3) : (sp / topk);
        }
        *reinterpret_cast<uint4*>(sh_a + static_cast<uint64_t>(r) * stride + c) =
            *reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(src_row) * K + c);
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
// P17 W3 `kCT` (see `fitq_dispatch_bm64_w2`): `kCT >= 0` => the caller guarantees `ct == kCT` (compile-time K-loop, no 7-way
// switch); `kCT == -2` => `ct` is never t4 / t6; `kCT == -1` => any code type.
template <uint32_t kRows, uint32_t D, int kCT = -1, bool kGather = false>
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
                                                        uint32_t act,
                                                        const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                        uint32_t topk = 8u) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = n0 + wave * 16u;
    const uint32_t N2     = I * 2u;

    fitq_simt_stage_a<kGather>(&sh.a[0][0], kFitqSimtKCapW13, a_sorted_i8, p0, rows, H, tid, src_pair_i32, topk);
    lds_barrier();

    int32_t g[kRows];
    int32_t u[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) { g[r] = 0; u[r] = 0; }
    const int8_t* sh_a = &sh.a[0][0];
    if constexpr (kCT >= 0) {
        fitq_simt_w13_kloop<(kCT >= 0 ? kCT : 0), D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<0, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<1, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<2, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<3, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_simt_w13_kloop<4, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<5, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_simt_w13_kloop<6, D, kRows>(sh_a, exp_st, H, I, row_w, lane, k_half, rows, g, u);
                break;
            default: break;
        }
    }

    // Combine the two K halves (lane l and l + 16): wrapping int32 add == the WMMA's exact int32 accumulation.
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        g[r] += __shfl_xor(g[r], 16);
        u[r] += __shfl_xor(u[r], 16);
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val = __half2float(__ushort_as_half(sr_e[col_g]));
    const float su_val = __half2float(__ushort_as_half(sr_e[I + col_g]));

    if (k_half == 0u) {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (kRows < kFitqSimtMaxRows || r < rows) {
                uint32_t ia = p0 + r;
                if constexpr (kGather) {
                    const uint32_t sp = static_cast<uint32_t>(src_pair_i32[p0 + r]);
                    ia = (topk == 8u) ? (sp >> 3) : (sp / topk);
                }
                const float ts = (amax_sorted_f32[ia] / 127.0f) * unit * (1.0f / 256.0f);
                const float tb = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[ia]);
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
        uint32_t iw = p0 + r_sub;
        if constexpr (kGather) {
            iw = static_cast<uint32_t>(src_pair_i32[p0 + r_sub]);
        }
        const float wt = wts_sorted_f32[iw];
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
// P30W2 `kRoundBf16`: see `k_fitq_moe_w2_het_a8_wmma_bm64_tiled` (default `false` => pre-existing instantiations unchanged).
template <uint32_t kRows, uint32_t D, bool kAtomicF32 = false, int kCT = -1, bool kRoundBf16 = false>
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
    if constexpr (kCT >= 0) {
        fitq_simt_w2_kloop<(kCT >= 0 ? kCT : 0), D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<0, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<1, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<2, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<3, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_simt_w2_kloop<4, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<5, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_simt_w2_kloop<6, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc);
                break;
            default: break;
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        acc[r] += __shfl_xor(acc[r], 16);
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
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
                        if constexpr (kRoundBf16) {
                            (void)unsafeAtomicAdd(dst_f + i, bf2f(f2bf_rne(v))); // native no-return f32 add
                        } else {
                            atomicAdd(dst_f + i, v);
                        }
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
template <uint32_t kMode = 0u, bool kGather = false>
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
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;
    if (!fitq_simt_mode_accepts(kMode, ct)) return; // block-uniform, before any barrier (host `code_mask` contract)

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    if (!fitq_bm16_w13_simt_eligible(simt_max_rows, H, I, rows)) return; // WMMA kernel owns this block

    constexpr int kCT = fitq_simt_mode_kct(kMode);
    __shared__ FitqSimtLdsW13 sh;
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    if (rows == 1u) {
        fitq_bm16_w13_simt_tile<1u, 4u, kCT, kGather>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                                      exp_st, w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh, e, ct,
                                                      desc.unit, p0, rows, H, I, n0, rot_out, gate_cap, up_cap, act,
                                                      src_pair_i32, topk);
    } else if (rows == 2u) {
        fitq_bm16_w13_simt_tile<2u, 2u, kCT, kGather>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                                      exp_st, w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh, e, ct,
                                                      desc.unit, p0, rows, H, I, n0, rot_out, gate_cap, up_cap, act,
                                                      src_pair_i32, topk);
    } else {
        fitq_bm16_w13_simt_tile<kFitqSimtMaxRows, 2u, kCT, kGather>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32,
                                                                     wts_sorted_f32, exp_st, w13_srow_f16,
                                                                     w13_osigns_u32, mid_bf16_out, sh, e, ct, desc.unit,
                                                                     p0, rows, H, I, n0, rot_out, gate_cap, up_cap, act,
                                                                     src_pair_i32, topk);
    }
}

// P24 Lever 4A (`MAGNETO_FITQ_SHARED_FUSE_P24`): BF16 `shared_gate_up` co-dispatch helper for BM = 16 tiled `w13`.
// Exact 0-bit-diff mirror of `k_shared_gate_up_x` (2 output rows/block, T in [1..16], H <= 2048, H % 8 == 0,
// `bf_dot8` + `wave32_sum` + ascending wave sum w = 0..7 + IEEE-strict `sigmoid` / `silu` / `f2bf_rne`).
struct FitqWmmaSharedGateUpArgs {
    const uint16_t* x;
    const uint16_t* gw;
    const uint16_t* uw;
    const uint16_t* ginp;
    uint16_t*       mid;
    float*          sg;
    uint32_t        T;
    uint32_t        Is;
    uint32_t        routed_gy_limit;
};

__device__ __forceinline__ float fitq_wmma_sh_sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float fitq_wmma_sh_silu_f32(float v) { return v / (1.0f + expf(-v)); }

__device__ __forceinline__ void fitq_wmma_bf16_shared_gate_up_2row(const uint16_t* __restrict__ x,
                                                                   const uint16_t* __restrict__ gw,
                                                                   const uint16_t* __restrict__ uw,
                                                                   const uint16_t* __restrict__ ginp,
                                                                   uint16_t* __restrict__ mid,
                                                                   float* __restrict__ sgate,
                                                                   uint32_t tokens,
                                                                   uint32_t hidden,
                                                                   uint32_t inter,
                                                                   uint32_t sh_blk,
                                                                   float* __restrict__ s_part) {
    constexpr uint32_t kWaves = 8u;
    const uint32_t r0   = sh_blk * 2u;
    const uint32_t rows = inter + 1u;
    if (r0 >= rows) return; // block-uniform, before any barrier
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t c      = tid * 8u;
    const bool     active = (c < hidden);
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;

    uint4 wg0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        const uint16_t* g0p = (r0 < inter) ? (gw + static_cast<uint64_t>(r0) * hidden + c) : (ginp + c);
        wg0 = *reinterpret_cast<const uint4*>(g0p);
        if (r0 < inter) wu0 = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r0) * hidden + c);
        if (has_r1) {
            const uint16_t* g1p = (r1 < inter) ? (gw + static_cast<uint64_t>(r1) * hidden + c) : (ginp + c);
            wg1 = *reinterpret_cast<const uint4*>(g1p);
            if (r1 < inter) wu1 = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r1) * hidden + c);
        }
    }

    for (uint32_t t = 0u; t < tokens; ++t) {
        const uint4 xv = active ? *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t) * hidden + c)
                                : make_uint4(0u, 0u, 0u, 0u);
        const float g0 = wave32_sum(bf_dot8(wg0, xv));
        const float u0 = wave32_sum(bf_dot8(wu0, xv));
        const float g1 = wave32_sum(bf_dot8(wg1, xv));
        const float u1 = wave32_sum(bf_dot8(wu1, xv));
        if (lane == 0u) {
            s_part[((t * 2u + 0u) * 2u + 0u) * kWaves + wave] = g0;
            s_part[((t * 2u + 0u) * 2u + 1u) * kWaves + wave] = u0;
            s_part[((t * 2u + 1u) * 2u + 0u) * kWaves + wave] = g1;
            s_part[((t * 2u + 1u) * 2u + 1u) * kWaves + wave] = u1;
        }
    }
    lds_barrier();
    if (tid < tokens * 2u) {
        const uint32_t tt = tid >> 1;
        const uint32_t q  = tid & 1u;
        if (q == 0u || has_r1) {
            const uint32_t r   = r0 + q;
            const float*   spg = &s_part[((tt * 2u + q) * 2u + 0u) * kWaves];
            float          g   = spg[0];
            #pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) g += spg[w];
            if (r == inter) {
                sgate[tt] = fitq_wmma_sh_sigmoid_f32(g);
            } else {
                const float* spu = &s_part[((tt * 2u + q) * 2u + 1u) * kWaves];
                float        u   = spu[0];
                #pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[static_cast<uint64_t>(tt) * inter + r] = f2bf_rne(fitq_wmma_sh_silu_f32(g) * u);
            }
        }
    }
}

// Standalone 1-grid BF16 `shared_gate_up` fallback when a caller passes eligible `shared` (`p.num_rows <= 16`)
// with a conservative `max_rows_per_expert > 16` (so the BM=32/64/128 routed `w13` branch runs instead of BM=16).
// Uses the exact same `fitq_wmma_bf16_shared_gate_up_2row` helper => 0-bit-diff with co-dispatched BM=16 & SIMT!
__global__ __launch_bounds__(256, 2)
void k_fitq_bf16_shared_gate_up_standalone(FitqWmmaSharedGateUpArgs sh_args, uint32_t H) {
    __shared__ float s_part[16u * 2u * 2u * 8u]; // 2 KiB
    fitq_wmma_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid, sh_args.sg,
                                       sh_args.T, H, sh_args.Is, blockIdx.x, s_part);
}

// `kCT` (P17 W3, `MAGNETO_FITQ_MOE_T46_DEC_P17`): -1 = all 7 code types (pre-P17), 4 / 6 = only experts of that code type,
// -2 = all except t4 / t6 (the 3 launches share one tile grid; each block early-exits block-uniformly on a mismatch,
// before any LDS write / barrier). Both the WMMA K-loops and the inline SIMT tiles use the compile-time code type.
// `kShared` (P24, `MAGNETO_FITQ_SHARED_FUSE_P24`): blocks with `blockIdx.y >= sh_args.routed_gy_limit` co-dispatch BF16
// `shared_gate_up` into `sh_args.mid` / `sh_args.sg` (disjoint control flow, unioned 2 KiB LDS => zero LDS growth).
template <bool kOpt = false, int kCT = -1, bool kShared = false, bool kGather = false>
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
                                           uint32_t split_simt,
                                           FitqWmmaSharedGateUpArgs sh_args = {},
                                           const int32_t* __restrict__ src_pair_i32 = nullptr,
                                           uint32_t topk = 8u) {
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        struct {
            float g[16][128];
            float u[16][128];
        } epi;
        FitqSimtLdsW13 simt; // aliases `x` / `epi`: the SIMT and WMMA paths are mutually exclusive per block
        float sh_part[16u * 2u * 2u * 8u]; // 2 KiB: P24 BF16 shared_gate_up co-dispatch (disjoint from routed blocks)
    };
    static_assert(sizeof(SharedMem) == 2u * 16u * 128u * sizeof(float), "SIMT/shared LDS must not grow the w13 union");
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) {
            const uint32_t sh_blk = (blockIdx.y - sh_args.routed_gy_limit) * gridDim.x + blockIdx.x;
            fitq_wmma_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid, sh_args.sg,
                                               sh_args.T, H, sh_args.Is, sh_blk, sh.sh_part);
            return;
        }
    }

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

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

    // P17 W3: block-uniform code-type early exit (before any LDS write / barrier): `ct` comes from `descs[e]` of the
    // block's tile => every thread of the block takes the same branch.
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return; // P23: t4 / t6-only single launch (host `code_mask` contract)
    }

    // Block-uniform low-row SIMT fast path (`simt_max_rows == 0` disables it => `rows >= 1` never qualifies).
    if (fitq_bm16_w13_simt_eligible(simt_max_rows, H, I, rows)) {
        if (split_simt != 0u) return; // handled by `k_fitq_moe_w13_het_simt_bm16_tiled` (same grid, back-to-back)
        if (rows == 1u) {
            fitq_bm16_w13_simt_tile<1u, 4u, kCT, kGather>(a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                                          w13_slab + desc.payload_offset_u32, w13_srow_f16,
                                                          w13_osigns_u32, mid_bf16_out, sh.simt, e, ct, desc.unit, p0,
                                                          rows, H, I, n0, rot_out, gate_cap, up_cap, act, src_pair_i32,
                                                          topk);
        } else {
            fitq_bm16_w13_simt_tile<kFitqSimtMaxRows, 4u, kCT, kGather>(
                a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, w13_slab + desc.payload_offset_u32,
                w13_srow_f16, w13_osigns_u32, mid_bf16_out, sh.simt, e, ct, desc.unit, p0, rows, H, I, n0, rot_out,
                gate_cap, up_cap, act, src_pair_i32, topk);
        }
        return;
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            uint32_t ia = p0 + tid;
            uint32_t iw = p0 + tid;
            if constexpr (kGather) {
                iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
                ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            }
            s_tok_scale[tid] = (amax_sorted_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[ia]);
            s_wt[tid]        = wts_sorted_f32[iw];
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
        fitq_dispatch_bm16_w13<true, kOpt, kCT, kGather>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, src_pair_i32, topk);
    } else {
        fitq_dispatch_bm16_w13<false, kOpt, kCT, kGather>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, src_pair_i32, topk);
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

// ============================================================================
// P25 (`MAGNETO_FITQ_BM16_W13_QUANT_P25`): Fused BM=16 BN=256 `w13` (I == 256,
// rot_in_w2 == 256) with in-register WHT-256 + A8 quantize epilogue.
// 0-bit-diff vs `k_fitq_moe_w13_het_a8_wmma_bm16_tiled` + `k_fitq_rotate_quant_a8_expert_fast256`.
// ============================================================================
__device__ __forceinline__ uint32_t fitq_pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a) & 0xFFu) |
           ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(c) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(d) & 0xFFu) << 24);
}

__device__ __forceinline__ void fitq_bm16_w13_q256_epilogue_wave(float* __restrict__ sh_g,
                                                                   float* __restrict__ sh_u,
                                                                   const uint32_t* __restrict__ os_e,
                                                                   const uint32_t* __restrict__ sin_e,
                                                                   uint16_t* __restrict__ mid_bf16_out,
                                                                   int8_t* __restrict__ mid_a8_out,
                                                                   float* __restrict__ mid_amax_out,
                                                                   int32_t* __restrict__ mid_suma_out,
                                                                   uint32_t row_out,
                                                                   uint32_t lane,
                                                                   uint32_t rot_out,
                                                                   float wt,
                                                                   float gate_cap,
                                                                   float up_cap,
                                                                   uint32_t act,
                                                                   bool bf16_vec_store) {
    wave32_hadamard_lds_128_strict(sh_g, lane, rot_out);
    wave32_hadamard_lds_128_strict(sh_g + 128u, lane, rot_out);
    wave32_hadamard_lds_128_strict(sh_u, lane, rot_out);
    wave32_hadamard_lds_128_strict(sh_u + 128u, lane, rot_out);

    const uint32_t c0 = lane * 8u;
    float v[8];
    uint16_t bf[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t g_col = c0 + j;
        float vg = sh_g[g_col];
        float vu = sh_u[g_col];
        if (rot_out > 1u) {
            vg *= fitq_sign_at(os_e, g_col);
            vu *= fitq_sign_at(os_e, 256u + g_col);
        }
        bf[j] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
        v[j]  = bf2f(bf[j]);
    }
    if (mid_bf16_out != nullptr) {
        uint16_t* dst_bf = mid_bf16_out + static_cast<uint64_t>(row_out) * 256u + c0;
        if (bf16_vec_store) {
            *reinterpret_cast<uint4*>(dst_bf) = make_uint4(
                static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16),
                static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16),
                static_cast<uint32_t>(bf[4]) | (static_cast<uint32_t>(bf[5]) << 16),
                static_cast<uint32_t>(bf[6]) | (static_cast<uint32_t>(bf[7]) << 16));
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst_bf[j] = bf[j];
        }
    }

    // Exact 256-point WHT + A8 quantize matching `k_fitq_rotate_quant_a8_expert_fast256` (`kWpp == 1`).
    const uint32_t sw = sin_e[lane >> 2] >> ((lane & 3u) << 3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((sw >> j) & 1u) v[j] = -v[j];
    }
    // Stride 1
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    // Stride 2
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], b0 = v[j + 2], a1 = v[j + 1], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    // Stride 4
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = a + b; v[j + 4] = a - b;
    }
    // Strides 8, 16, 32, 64, 128 via wave32 shfl_xor
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        const bool hi = (lane & mask) != 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float b = __shfl_xor(v[j], static_cast<int>(mask));
            v[j] = hi ? (b - v[j]) : (v[j] + b);
        }
    }
    float lmax = 1e-8f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= 0.0625f;
        lmax = fmaxf(lmax, fabsf(v[j]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    }
    const float inv_s = 127.0f / lmax;
    int32_t lsum = 0;
    int32_t q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t qi = static_cast<int32_t>(rintf(v[j] * inv_s));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[j] = qi;
        lsum += qi;
    }
    const uint2 packed = make_uint2(fitq_pack4_i8(q[0], q[1], q[2], q[3]),
                                    fitq_pack4_i8(q[4], q[5], q[6], q[7]));
    reinterpret_cast<uint2*>(mid_a8_out + static_cast<uint64_t>(row_out) * 256u)[lane] = packed;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor(lsum, off);
    }
    if (lane == 0u) {
        mid_amax_out[row_out] = lmax;
        mid_suma_out[row_out] = lsum;
    }
}

struct FitqSimtLdsW13Q256 {
    alignas(16) int8_t a[kFitqSimtMaxRows][kFitqSimtKCapW13];
    float g[2][256];
    float u[2][256];
};

template <int CT, uint32_t D, uint32_t kRows>
__device__ __forceinline__ void fitq_simt_w13_q256_kloop(const int8_t* __restrict__ sh_a,
                                                         const uint32_t* __restrict__ exp_st,
                                                         uint32_t H,
                                                         uint32_t row_w,
                                                         uint32_t lane,
                                                         uint32_t k_half,
                                                         uint32_t rows,
                                                         int32_t (&g0)[kRows],
                                                         int32_t (&u0)[kRows],
                                                         int32_t (&g1)[kRows],
                                                         int32_t (&u1)[kRows]) {
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = H >> 4;
    const uint64_t n_step = 8u * static_cast<uint64_t>(nt_k) * kW;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg0_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* wg1_ptr = wg0_ptr + n_step;
    const uint32_t* wu0_ptr = exp_st + static_cast<uint64_t>((256u + row_w) >> 4) * nt_k * kW;
    const uint32_t* wu1_ptr = wu0_ptr + n_step;

    uint2 rg0[D], ru0[D], rg1[D], ru1[D];
    #pragma unroll
    for (uint32_t s = 0u; s < D; ++s) {
        const uint64_t off = static_cast<uint64_t>(s) * kW;
        rg0[s] = fetch_tile_16x16_regs<CT>(wg0_ptr + off, lane);
        ru0[s] = fetch_tile_16x16_regs<CT>(wu0_ptr + off, lane);
        rg1[s] = fetch_tile_16x16_regs<CT>(wg1_ptr + off, lane);
        ru1[s] = fetch_tile_16x16_regs<CT>(wu1_ptr + off, lane);
    }

    const uint32_t num_kc = nt_k >> 3;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t s  = ks % D;
            const uint32_t t  = kc * 8u + ks;
            const uint32_t tn = t + D;
            const uint2 bg0 = unpack_tile_16x16_regs<CT>(rg0[s], lmap);
            const uint2 bu0 = unpack_tile_16x16_regs<CT>(ru0[s], lmap);
            const uint2 bg1 = unpack_tile_16x16_regs<CT>(rg1[s], lmap);
            const uint2 bu1 = unpack_tile_16x16_regs<CT>(ru1[s], lmap);
            if (tn < nt_k) {
                const uint64_t off = static_cast<uint64_t>(tn) * kW;
                rg0[s] = fetch_tile_16x16_regs<CT>(wg0_ptr + off, lane);
                ru0[s] = fetch_tile_16x16_regs<CT>(wu0_ptr + off, lane);
                rg1[s] = fetch_tile_16x16_regs<CT>(wg1_ptr + off, lane);
                ru1[s] = fetch_tile_16x16_regs<CT>(wu1_ptr + off, lane);
            }
            const uint32_t koff = t * 16u + (k_half << 3);
            #pragma unroll
            for (uint32_t r = 0u; r < kRows; ++r) {
                if (kRows < kFitqSimtMaxRows || r < rows) {
                    const uint2 a = *reinterpret_cast<const uint2*>(sh_a + r * kFitqSimtKCapW13 + koff);
                    g0[r] = fitq_sudot4(a.y, bg0.y, fitq_sudot4(a.x, bg0.x, g0[r]));
                    u0[r] = fitq_sudot4(a.y, bu0.y, fitq_sudot4(a.x, bu0.x, u0[r]));
                    g1[r] = fitq_sudot4(a.y, bg1.y, fitq_sudot4(a.x, bg1.x, g1[r]));
                    u1[r] = fitq_sudot4(a.y, bu1.y, fitq_sudot4(a.x, bu1.x, u1[r]));
                }
            }
        }
    }
}

template <uint32_t kRows, uint32_t D, int kCT = -1, bool kGather = false>
__device__ __forceinline__ void fitq_bm16_w13_simt_q256_tile(const int8_t* __restrict__ a_sorted_i8,
                                                             const float* __restrict__ amax_sorted_f32,
                                                             const int32_t* __restrict__ suma_sorted_i32,
                                                             const float* __restrict__ wts_sorted_f32,
                                                             const uint32_t* __restrict__ exp_st,
                                                             const uint16_t* __restrict__ w13_srow_f16,
                                                             const uint32_t* __restrict__ w13_osigns_u32,
                                                             const uint32_t* __restrict__ w2_sign_in_u32,
                                                             uint16_t* __restrict__ mid_bf16_out,
                                                             int8_t* __restrict__ mid_a8_out,
                                                             float* __restrict__ mid_amax_out,
                                                             int32_t* __restrict__ mid_suma_out,
                                                             FitqSimtLdsW13Q256& sh,
                                                             uint32_t e,
                                                             uint32_t ct,
                                                             float unit,
                                                             uint32_t p0,
                                                             uint32_t rows,
                                                             uint32_t H,
                                                             uint32_t rot_out,
                                                             float gate_cap,
                                                             float up_cap,
                                                             uint32_t act,
                                                             const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                             uint32_t topk = 8u) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = wave * 16u;

    fitq_simt_stage_a<kGather>(&sh.a[0][0], kFitqSimtKCapW13, a_sorted_i8, p0, rows, H, tid, src_pair_i32, topk);
    lds_barrier();

    int32_t g0[kRows], u0[kRows], g1[kRows], u1[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) { g0[r] = 0; u0[r] = 0; g1[r] = 0; u1[r] = 0; }
    const int8_t* sh_a = &sh.a[0][0];
    if constexpr (kCT >= 0) {
        fitq_simt_w13_q256_kloop<(kCT >= 0 ? kCT : 0), D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1);
    } else {
        switch (ct) {
            case 0u: if constexpr (kCT != -3) fitq_simt_w13_q256_kloop<0, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            case 1u: if constexpr (kCT != -3) fitq_simt_w13_q256_kloop<1, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            case 2u: if constexpr (kCT != -3) fitq_simt_w13_q256_kloop<2, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            case 3u: if constexpr (kCT != -3) fitq_simt_w13_q256_kloop<3, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            case 4u: if constexpr (kCT != -2) fitq_simt_w13_q256_kloop<4, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            case 5u: if constexpr (kCT != -3) fitq_simt_w13_q256_kloop<5, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            case 6u: if constexpr (kCT != -2) fitq_simt_w13_q256_kloop<6, D, kRows>(sh_a, exp_st, H, row_w, lane, k_half, rows, g0, u0, g1, u1); break;
            default: break;
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        g0[r] += __shfl_xor(g0[r], 16);
        u0[r] += __shfl_xor(u0[r], 16);
        g1[r] += __shfl_xor(g1[r], 16);
        u1[r] += __shfl_xor(u1[r], 16);
    }

    const int32_t kC256  = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * 512u;
    const uint32_t c_loc = row_w + l_idx;
    const float sg0 = __half2float(__ushort_as_half(sr_e[c_loc]));
    const float sg1 = __half2float(__ushort_as_half(sr_e[128u + c_loc]));
    const float su0 = __half2float(__ushort_as_half(sr_e[256u + c_loc]));
    const float su1 = __half2float(__ushort_as_half(sr_e[384u + c_loc]));

    float ts[kRows], tb[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        if (kRows < kFitqSimtMaxRows || r < rows) {
            uint32_t ia = p0 + r;
            if constexpr (kGather) {
                const uint32_t sp = static_cast<uint32_t>(src_pair_i32[p0 + r]);
                ia = (topk == 8u) ? (sp >> 3) : (sp / topk);
            }
            ts[r] = (amax_sorted_f32[ia] / 127.0f) * unit * (1.0f / 256.0f);
            tb[r] = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[ia]);
        } else {
            ts[r] = 0.0f;
            tb[r] = 0.0f;
        }
    }

    const uint32_t* os_e  = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * 16u) : nullptr;
    const uint32_t* sin_e = w2_sign_in_u32 + static_cast<uint64_t>(e) * 8u;
    const bool bf16_vec   = (mid_bf16_out != nullptr) && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 15u) == 0u);

    if (k_half == 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            if (r < kRows && (kRows < kFitqSimtMaxRows || r < rows)) {
                sh.g[r][c_loc]        = (256.0f * static_cast<float>(g0[r]) - tb[r]) * ts[r] * sg0;
                sh.g[r][128u + c_loc] = (256.0f * static_cast<float>(g1[r]) - tb[r]) * ts[r] * sg1;
                sh.u[r][c_loc]        = (256.0f * static_cast<float>(u0[r]) - tb[r]) * ts[r] * su0;
                sh.u[r][128u + c_loc] = (256.0f * static_cast<float>(u1[r]) - tb[r]) * ts[r] * su1;
            }
        }
    }
    lds_barrier();
    if (wave < 2u && wave < rows) {
        uint32_t iw = p0 + wave;
        if constexpr (kGather) iw = static_cast<uint32_t>(src_pair_i32[p0 + wave]);
        fitq_bm16_w13_q256_epilogue_wave(sh.g[wave], sh.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out, mid_amax_out,
                                         mid_suma_out, p0 + wave, lane, rot_out, wts_sorted_f32[iw], gate_cap, up_cap,
                                         act, bf16_vec);
    }

    if constexpr (kRows > 2u) {
        if (rows > 2u) {
            lds_barrier();
            if (k_half == 0u) {
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    const uint32_t rr = 2u + r;
                    if (rr < rows) {
                        sh.g[r][c_loc]        = (256.0f * static_cast<float>(g0[rr]) - tb[rr]) * ts[rr] * sg0;
                        sh.g[r][128u + c_loc] = (256.0f * static_cast<float>(g1[rr]) - tb[rr]) * ts[rr] * sg1;
                        sh.u[r][c_loc]        = (256.0f * static_cast<float>(u0[rr]) - tb[rr]) * ts[rr] * su0;
                        sh.u[r][128u + c_loc] = (256.0f * static_cast<float>(u1[rr]) - tb[rr]) * ts[rr] * su1;
                    }
                }
            }
            lds_barrier();
            if (wave < 2u && (2u + wave) < rows) {
                uint32_t iw = p0 + 2u + wave;
                if constexpr (kGather) iw = static_cast<uint32_t>(src_pair_i32[p0 + 2u + wave]);
                fitq_bm16_w13_q256_epilogue_wave(sh.g[wave], sh.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                                 mid_amax_out, mid_suma_out, p0 + 2u + wave, lane, rot_out,
                                                 wts_sorted_f32[iw], gate_cap, up_cap, act, bf16_vec);
            }
        }
    }
}

template <uint32_t kMode = 0u, bool kGather = false>
__global__ __launch_bounds__(256, 1)
void k_fitq_moe_w13_het_simt_bm16_tiled_q256(const int8_t* __restrict__ a_sorted_i8,
                                             const float* __restrict__ amax_sorted_f32,
                                             const int32_t* __restrict__ suma_sorted_i32,
                                             const float* __restrict__ wts_sorted_f32,
                                             const int32_t* __restrict__ off_i32,
                                             const uint32_t* __restrict__ w13_slab,
                                             const FitqExpertDesc* __restrict__ descs,
                                             const uint16_t* __restrict__ w13_srow_f16,
                                             const uint32_t* __restrict__ w13_osigns_u32,
                                             const uint32_t* __restrict__ w2_sign_in_u32,
                                             uint16_t* __restrict__ mid_bf16_out,
                                             int8_t* __restrict__ mid_a8_out,
                                             float* __restrict__ mid_amax_out,
                                             int32_t* __restrict__ mid_suma_out,
                                             const uint32_t* __restrict__ num_tiles_u32,
                                             const uint32_t* __restrict__ tile_desc_u32,
                                             uint32_t H,
                                             uint32_t rot_out,
                                             float gate_cap,
                                             float up_cap,
                                             uint32_t act,
                                             uint32_t simt_max_rows,
                                             const int32_t* __restrict__ src_pair_i32 = nullptr,
                                             uint32_t topk = 8u) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    if (blockIdx.x != 0u) return;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;
    if (!fitq_simt_mode_accepts(kMode, ct)) return;

    const uint32_t rows = min(16u, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    if (!fitq_bm16_w13_simt_eligible(simt_max_rows, H, 256u, rows)) return;

    constexpr int kCT = fitq_simt_mode_kct(kMode);
    __shared__ FitqSimtLdsW13Q256 sh;
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    if (rows == 1u) {
        fitq_bm16_w13_simt_q256_tile<1u, 1u, kCT, kGather>(
            a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, exp_st, w13_srow_f16, w13_osigns_u32,
            w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh, e, ct, desc.unit, p0, rows, H,
            rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
    } else if (rows == 2u) {
        fitq_bm16_w13_simt_q256_tile<2u, 1u, kCT, kGather>(
            a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, exp_st, w13_srow_f16, w13_osigns_u32,
            w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh, e, ct, desc.unit, p0, rows, H,
            rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
    } else {
        fitq_bm16_w13_simt_q256_tile<kFitqSimtMaxRows, 1u, kCT, kGather>(
            a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, exp_st, w13_srow_f16, w13_osigns_u32,
            w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh, e, ct, desc.unit, p0, rows, H,
            rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
    }
}

template <int CT, bool kGather = false>
__device__ __forceinline__ void fitq_wmma_bm16_w13_q256_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                          const uint32_t* __restrict__ exp_st,
                                                          int8_t (&sh_x)[2][16][144],
                                                          uint32_t p0,
                                                          uint32_t rows,
                                                          uint32_t H,
                                                          uint32_t row_w,
                                                          uint32_t tid,
                                                          uint32_t lane,
                                                          uint32_t l_idx,
                                                          uint32_t k_half,
                                                          v8i32& acc_g0,
                                                          v8i32& acc_u0,
                                                          v8i32& acc_g1,
                                                          v8i32& acc_u1,
                                                          const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                          uint32_t topk = 8u) {
    constexpr uint32_t BK = 128u;
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = H >> 4;
    const uint64_t n_step = 8u * static_cast<uint64_t>(nt_k) * kW;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg0_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* wg1_ptr = wg0_ptr + n_step;
    const uint32_t* wu0_ptr = exp_st + static_cast<uint64_t>((256u + row_w) >> 4) * nt_k * kW;
    const uint32_t* wu1_ptr = wu0_ptr + n_step;

    uint64_t g_row_off = 0u;
    if constexpr (kGather) {
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            if (r_loc < rows) {
                const uint32_t sp  = static_cast<uint32_t>(src_pair_i32[p0 + r_loc]);
                const uint32_t tok = (topk == 8u) ? (sp >> 3) : (sp / topk);
                g_row_off = static_cast<uint64_t>(tok) * H;
            }
        }
    } else {
        (void)src_pair_i32;
        (void)topk;
        (void)g_row_off;
    }

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            if (r_loc < rows) {
                if constexpr (kGather) {
                    val = *reinterpret_cast<const uint4*>(a_sorted_i8 + g_row_off + k_off + c_loc);
                } else {
                    val = *reinterpret_cast<const uint4*>(
                        a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
                }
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

    const uint32_t num_k_chunks = H >> 7;
    uint2 wg0_cur = fetch_tile_16x16_regs<CT>(wg0_ptr, lane);
    uint2 wu0_cur = fetch_tile_16x16_regs<CT>(wu0_ptr, lane);
    uint2 wg1_cur = fetch_tile_16x16_regs<CT>(wg1_ptr, lane);
    uint2 wu1_cur = fetch_tile_16x16_regs<CT>(wu1_ptr, lane);

    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint2 wg0_nxt = make_uint2(0u, 0u), wu0_nxt = make_uint2(0u, 0u);
            uint2 wg1_nxt = make_uint2(0u, 0u), wu1_nxt = make_uint2(0u, 0u);
            if (ks + 1u < 8u || has_next) {
                const uint64_t toff_n = static_cast<uint64_t>(kc * 8u + ks + 1u) * kW;
                wg0_nxt = fetch_tile_16x16_regs<CT>(wg0_ptr + toff_n, lane);
                wu0_nxt = fetch_tile_16x16_regs<CT>(wu0_ptr + toff_n, lane);
                wg1_nxt = fetch_tile_16x16_regs<CT>(wg1_ptr + toff_n, lane);
                wu1_nxt = fetch_tile_16x16_regs<CT>(wu1_ptr + toff_n, lane);
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
            const uint2 bg0 = unpack_tile_16x16_regs<CT>(wg0_cur, lmap);
            const uint2 bu0 = unpack_tile_16x16_regs<CT>(wu0_cur, lmap);
            const uint2 bg1 = unpack_tile_16x16_regs<CT>(wg1_cur, lmap);
            const uint2 bu1 = unpack_tile_16x16_regs<CT>(wu1_cur, lmap);
            wg0_cur = wg0_nxt; wu0_cur = wu0_nxt;
            wg1_cur = wg1_nxt; wu1_cur = wu1_nxt;
            acc_g0 = fitq_wmma_i32_iu8(a_frag, bg0, acc_g0);
            acc_u0 = fitq_wmma_i32_iu8(a_frag, bu0, acc_u0);
            acc_g1 = fitq_wmma_i32_iu8(a_frag, bg1, acc_g1);
            acc_u1 = fitq_wmma_i32_iu8(a_frag, bu1, acc_u1);
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

template <int kCT = -1, bool kGather = false>
__device__ __forceinline__ void fitq_dispatch_bm16_w13_q256(uint32_t ct,
                                                            const int8_t* __restrict__ a_sorted_i8,
                                                            const uint32_t* __restrict__ exp_st,
                                                            int8_t (&sh_x)[2][16][144],
                                                            uint32_t p0, uint32_t rows, uint32_t H,
                                                            uint32_t row_w, uint32_t tid, uint32_t lane,
                                                            uint32_t l_idx, uint32_t k_half,
                                                            v8i32& acc_g0, v8i32& acc_u0,
                                                            v8i32& acc_g1, v8i32& acc_u1,
                                                            const int32_t* __restrict__ sp = nullptr,
                                                            uint32_t tk = 8u) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm16_w13_q256_kloop<(kCT >= 0 ? kCT : 0), kGather>(
            a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk);
    } else {
        switch (ct) {
            case 0u: if constexpr (kCT != -3) fitq_wmma_bm16_w13_q256_kloop<0, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            case 1u: if constexpr (kCT != -3) fitq_wmma_bm16_w13_q256_kloop<1, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            case 2u: if constexpr (kCT != -3) fitq_wmma_bm16_w13_q256_kloop<2, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            case 3u: if constexpr (kCT != -3) fitq_wmma_bm16_w13_q256_kloop<3, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            case 4u: if constexpr (kCT != -2) fitq_wmma_bm16_w13_q256_kloop<4, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            case 5u: if constexpr (kCT != -3) fitq_wmma_bm16_w13_q256_kloop<5, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            case 6u: if constexpr (kCT != -2) fitq_wmma_bm16_w13_q256_kloop<6, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0, acc_g1, acc_u1, sp, tk); break;
            default: break;
        }
    }
}

template <int kCT = -1, bool kShared = false, bool kGather = false>
__global__ __launch_bounds__(256, ((kCT >= 0 || kCT == -3) ? 2 : 1))
void k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256(const int8_t* __restrict__ a_sorted_i8,
                                                const float* __restrict__ amax_sorted_f32,
                                                const int32_t* __restrict__ suma_sorted_i32,
                                                const float* __restrict__ wts_sorted_f32,
                                                const int32_t* __restrict__ off_i32,
                                                const uint32_t* __restrict__ w13_slab,
                                                const FitqExpertDesc* __restrict__ descs,
                                                const uint16_t* __restrict__ w13_srow_f16,
                                                const uint32_t* __restrict__ w13_osigns_u32,
                                                const uint32_t* __restrict__ w2_sign_in_u32,
                                                uint16_t* __restrict__ mid_bf16_out,
                                                int8_t* __restrict__ mid_a8_out,
                                                float* __restrict__ mid_amax_out,
                                                int32_t* __restrict__ mid_suma_out,
                                                const uint32_t* __restrict__ num_tiles_u32,
                                                const uint32_t* __restrict__ tile_desc_u32,
                                                uint32_t H,
                                                uint32_t rot_out,
                                                float gate_cap,
                                                float up_cap,
                                                uint32_t act,
                                                uint32_t simt_max_rows,
                                                uint32_t split_simt,
                                                FitqWmmaSharedGateUpArgs sh_args = {},
                                                const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                uint32_t topk = 8u) {
    constexpr uint32_t BM = 16u;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        struct {
            float g[8][256];
            float u[8][256];
        } epi;
        FitqSimtLdsW13Q256 simt;
        float sh_part[16u * 2u * 2u * 8u];
    };
    static_assert(sizeof(SharedMem) == 2u * 8u * 256u * sizeof(float), "q256 LDS must stay 16 KiB");
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) {
            const uint32_t sh_blk = (blockIdx.y - sh_args.routed_gy_limit) * gridDim.x + blockIdx.x;
            fitq_wmma_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid, sh_args.sg,
                                               sh_args.T, H, sh_args.Is, sh_blk, sh.sh_part);
            return;
        }
    }

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    if (blockIdx.x != 0u) return;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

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

    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return;
    }

    if (fitq_bm16_w13_simt_eligible(simt_max_rows, H, 256u, rows)) {
        if (split_simt != 0u) return;
        if (rows == 1u) {
            fitq_bm16_w13_simt_q256_tile<1u, 1u, kCT, kGather>(
                a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, w13_slab + desc.payload_offset_u32,
                w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out,
                sh.simt, e, ct, desc.unit, p0, rows, H, rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
        } else {
            fitq_bm16_w13_simt_q256_tile<kFitqSimtMaxRows, 1u, kCT, kGather>(
                a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, w13_slab + desc.payload_offset_u32,
                w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out,
                sh.simt, e, ct, desc.unit, p0, rows, H, rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
        }
        return;
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            uint32_t ia = p0 + tid;
            uint32_t iw = p0 + tid;
            if constexpr (kGather) {
                iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
                ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            }
            s_tok_scale[tid] = (amax_sorted_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[ia]);
            s_wt[tid]        = wts_sorted_f32[iw];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_g1 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = wave * 16u;

    fitq_dispatch_bm16_w13_q256<kCT, kGather>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, row_w, tid, lane, l_idx,
                                              k_half, acc_g0, acc_u0, acc_g1, acc_u1, src_pair_i32, topk);

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * 512u;
    const uint32_t c_loc = row_w + l_idx;
    const float sg0 = __half2float(__ushort_as_half(sr_e[c_loc]));
    const float sg1 = __half2float(__ushort_as_half(sr_e[128u + c_loc]));
    const float su0 = __half2float(__ushort_as_half(sr_e[256u + c_loc]));
    const float su1 = __half2float(__ushort_as_half(sr_e[384u + c_loc]));

    const uint32_t* os_e  = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * 16u) : nullptr;
    const uint32_t* sin_e = w2_sign_in_u32 + static_cast<uint64_t>(e) * 8u;
    const bool bf16_vec   = (mid_bf16_out != nullptr) && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 15u) == 0u);

    lds_barrier();
    if (k_half == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float ts = s_tok_scale[j];
            const float tb = s_tok_bias[j];
            sh.epi.g[j][c_loc]        = (256.0f * static_cast<float>(acc_g0[j]) - tb) * ts * sg0;
            sh.epi.g[j][128u + c_loc] = (256.0f * static_cast<float>(acc_g1[j]) - tb) * ts * sg1;
            sh.epi.u[j][c_loc]        = (256.0f * static_cast<float>(acc_u0[j]) - tb) * ts * su0;
            sh.epi.u[j][128u + c_loc] = (256.0f * static_cast<float>(acc_u1[j]) - tb) * ts * su1;
        }
    }
    lds_barrier();
    if (wave < rows) {
        fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                         mid_amax_out, mid_suma_out, p0 + wave, lane, rot_out, s_wt[wave], gate_cap,
                                         up_cap, act, bf16_vec);
    }

    if (rows > 8u) {
        lds_barrier();
        if (k_half == 1u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float ts = s_tok_scale[8u + j];
                const float tb = s_tok_bias[8u + j];
                sh.epi.g[j][c_loc]        = (256.0f * static_cast<float>(acc_g0[j]) - tb) * ts * sg0;
                sh.epi.g[j][128u + c_loc] = (256.0f * static_cast<float>(acc_g1[j]) - tb) * ts * sg1;
                sh.epi.u[j][c_loc]        = (256.0f * static_cast<float>(acc_u0[j]) - tb) * ts * su0;
                sh.epi.u[j][128u + c_loc] = (256.0f * static_cast<float>(acc_u1[j]) - tb) * ts * su1;
            }
        }
        lds_barrier();
        if (8u + wave < rows) {
            fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                             mid_amax_out, mid_suma_out, p0 + 8u + wave, lane, rot_out,
                                             s_wt[8u + wave], gate_cap, up_cap, act, bf16_vec);
        }
    }
}

// Dedicated low-VGPR split-SIMT `w2` kernel, see `k_fitq_moe_w13_het_simt_bm16_tiled` (rings: 8 / 4 / 4 tiles).
template <bool kAtomicF32 = false, uint32_t kMode = 0u>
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
    if (!fitq_simt_mode_accepts(kMode, ct)) return; // block-uniform, before any barrier (host `code_mask` contract)

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    if (!fitq_bm16_w2_simt_eligible(simt_max_rows, H, I, rows)) return; // WMMA kernel owns this block

    constexpr int kCT = fitq_simt_mode_kct(kMode);
    __shared__ FitqSimtLdsW2 sh;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    if (rows == 1u) {
        fitq_bm16_w2_simt_tile<1u, 8u, kAtomicF32, kCT>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16, w2_osigns_u32,
                                                        out_ptr, sh, e, ct, desc.unit, p0, rows, H, I, n0, rot_out,
                                                        src_pair_i32, topk);
    } else if (rows == 2u) {
        fitq_bm16_w2_simt_tile<2u, 4u, kAtomicF32, kCT>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16, w2_osigns_u32,
                                                        out_ptr, sh, e, ct, desc.unit, p0, rows, H, I, n0, rot_out,
                                                        src_pair_i32, topk);
    } else {
        fitq_bm16_w2_simt_tile<kFitqSimtMaxRows, 4u, kAtomicF32, kCT>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16,
                                                                      w2_osigns_u32, out_ptr, sh, e, ct, desc.unit, p0,
                                                                      rows, H, I, n0, rot_out, src_pair_i32, topk);
    }
}

// `kOpt` (`MAGNETO_FITQ_BM16_OPT`) / `kCT` (`MAGNETO_FITQ_MOE_T46_DEC_P17`): see `k_fitq_moe_w13_het_a8_wmma_bm16_tiled`.
// P30W2 `kRoundBf16`: see `k_fitq_moe_w2_het_a8_wmma_bm64_tiled` (default `false` => pre-existing instantiations unchanged).
template <bool kAtomicF32 = false, bool kOpt = false, int kCT = -1, bool kRoundBf16 = false>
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

    // P17 W3: block-uniform code-type early exit (before any LDS write / barrier).
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return; // P23: t4 / t6-only single launch (host `code_mask` contract)
    }

    // Block-uniform low-row SIMT fast path (`simt_max_rows == 0` disables it => `rows >= 1` never qualifies).
    if (fitq_bm16_w2_simt_eligible(simt_max_rows, H, I, rows)) {
        if (split_simt != 0u) return; // handled by `k_fitq_moe_w2_het_simt_bm16_tiled` (same grid, back-to-back)
        if (rows == 1u) {
            fitq_bm16_w2_simt_tile<1u, 8u, kAtomicF32, kCT, kRoundBf16>(mid_a8, mid_amax, mid_suma,
                                                            w2_slab + desc.payload_offset_u32, w2_srow_f16,
                                                            w2_osigns_u32, out_ptr, sh.simt, e, ct, desc.unit, p0,
                                                            rows, H, I, n0, rot_out, src_pair_i32, topk);
        } else {
            fitq_bm16_w2_simt_tile<kFitqSimtMaxRows, 8u, kAtomicF32, kCT, kRoundBf16>(mid_a8, mid_amax, mid_suma,
                                                                          w2_slab + desc.payload_offset_u32,
                                                                          w2_srow_f16, w2_osigns_u32, out_ptr, sh.simt,
                                                                          e, ct, desc.unit, p0, rows, H, I, n0,
                                                                          rot_out, src_pair_i32, topk);
        }
        return;
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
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
        fitq_dispatch_bm16_w2<true, kOpt, kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        fitq_dispatch_bm16_w2<false, kOpt, kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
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
                            if constexpr (kRoundBf16) {
                                (void)unsafeAtomicAdd(dst_f + i, bf2f(f2bf_rne(v))); // native no-return f32 add
                            } else {
                                atomicAdd(dst_f + i, v);
                            }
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

// ============================================================================
// P25 (`MAGNETO_FITQ_DENSE_BM16_P25`): BM=16 BN=256 `w2` (`H % 256 == 0`,
// `I % 128 == 0`, `!kAtomicF32`). Halves tile launches and `mid_a8` HBM reads.
// ============================================================================
struct FitqSimtLdsW2Bn256 {
    alignas(16) int8_t a[kFitqSimtMaxRows][kFitqSimtKCapW2];
    float y[kFitqSimtMaxRows][256];
};

template <int CT, uint32_t D, uint32_t kRows>
__device__ __forceinline__ void fitq_simt_w2_bn256_kloop(const int8_t* __restrict__ sh_a,
                                                         const uint32_t* __restrict__ exp_st,
                                                         uint32_t I,
                                                         uint32_t row_w,
                                                         uint32_t lane,
                                                         uint32_t k_half,
                                                         uint32_t rows,
                                                         int32_t (&acc0)[kRows],
                                                         int32_t (&acc1)[kRows]) {
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = I >> 4;
    const uint64_t n_step = 8u * static_cast<uint64_t>(nt_k) * kW;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w0_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* w1_ptr = w0_ptr + n_step;

    uint2 rw0[D], rw1[D];
    #pragma unroll
    for (uint32_t s = 0u; s < D; ++s) {
        const uint64_t off = static_cast<uint64_t>(s) * kW;
        rw0[s] = fetch_tile_16x16_regs<CT>(w0_ptr + off, lane);
        rw1[s] = fetch_tile_16x16_regs<CT>(w1_ptr + off, lane);
    }

    const uint32_t num_kc = nt_k >> 3;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t s  = ks % D;
            const uint32_t t  = kc * 8u + ks;
            const uint32_t tn = t + D;
            const uint2 b0 = unpack_tile_16x16_regs<CT>(rw0[s], lmap);
            const uint2 b1 = unpack_tile_16x16_regs<CT>(rw1[s], lmap);
            if (tn < nt_k) {
                const uint64_t off = static_cast<uint64_t>(tn) * kW;
                rw0[s] = fetch_tile_16x16_regs<CT>(w0_ptr + off, lane);
                rw1[s] = fetch_tile_16x16_regs<CT>(w1_ptr + off, lane);
            }
            const uint32_t koff = t * 16u + (k_half << 3);
            #pragma unroll
            for (uint32_t r = 0u; r < kRows; ++r) {
                if (kRows < kFitqSimtMaxRows || r < rows) {
                    const uint2 a = *reinterpret_cast<const uint2*>(sh_a + r * kFitqSimtKCapW2 + koff);
                    acc0[r] = fitq_sudot4(a.y, b0.y, fitq_sudot4(a.x, b0.x, acc0[r]));
                    acc1[r] = fitq_sudot4(a.y, b1.y, fitq_sudot4(a.x, b1.x, acc1[r]));
                }
            }
        }
    }
}

template <uint32_t kRows, uint32_t D, int kCT = -1>
__device__ __forceinline__ void fitq_bm16_w2_simt_bn256_tile(const int8_t* __restrict__ mid_a8,
                                                             const float* __restrict__ mid_amax,
                                                             const int32_t* __restrict__ mid_suma,
                                                             const uint32_t* __restrict__ exp_st,
                                                             const uint16_t* __restrict__ w2_srow_f16,
                                                             const uint32_t* __restrict__ w2_osigns_u32,
                                                             uint16_t* __restrict__ y_pair_bf16_out,
                                                             FitqSimtLdsW2Bn256& sh,
                                                             uint32_t e,
                                                             uint32_t ct,
                                                             float unit,
                                                             uint32_t p0,
                                                             uint32_t rows,
                                                             uint32_t H,
                                                             uint32_t I,
                                                             uint32_t n0,
                                                             uint32_t rot_out) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = n0 + wave * 16u;

    fitq_simt_stage_a(&sh.a[0][0], kFitqSimtKCapW2, mid_a8, p0, rows, I, tid);
    lds_barrier();

    int32_t acc0[kRows], acc1[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) { acc0[r] = 0; acc1[r] = 0; }
    const int8_t* sh_a = &sh.a[0][0];
    if constexpr (kCT >= 0) {
        fitq_simt_w2_bn256_kloop<(kCT >= 0 ? kCT : 0), D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1);
    } else {
        switch (ct) {
            case 0u: if constexpr (kCT != -3) fitq_simt_w2_bn256_kloop<0, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            case 1u: if constexpr (kCT != -3) fitq_simt_w2_bn256_kloop<1, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            case 2u: if constexpr (kCT != -3) fitq_simt_w2_bn256_kloop<2, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            case 3u: if constexpr (kCT != -3) fitq_simt_w2_bn256_kloop<3, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            case 4u: if constexpr (kCT != -2) fitq_simt_w2_bn256_kloop<4, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            case 5u: if constexpr (kCT != -3) fitq_simt_w2_bn256_kloop<5, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            case 6u: if constexpr (kCT != -2) fitq_simt_w2_bn256_kloop<6, D, kRows>(sh_a, exp_st, I, row_w, lane, k_half, rows, acc0, acc1); break;
            default: break;
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        acc0[r] += __shfl_xor(acc0[r], 16);
        acc1[r] += __shfl_xor(acc1[r], 16);
    }

    const int32_t kC256  = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr0      = __half2float(__ushort_as_half(sr_e[col_g]));
    const float sr1      = __half2float(__ushort_as_half(sr_e[128u + col_g]));

    if (k_half == 0u) {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (kRows < kFitqSimtMaxRows || r < rows) {
                const float ts = (mid_amax[p0 + r] / 127.0f) * unit * (1.0f / 256.0f);
                const float tb = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + r]);
                sh.y[r][c_loc]        = (256.0f * static_cast<float>(acc0[r]) - tb) * ts * sr0;
                sh.y[r][128u + c_loc] = (256.0f * static_cast<float>(acc1[r]) - tb) * ts * sr1;
            }
        }
    }
    lds_barrier();

    // All 8 waves run Hadamard-128 in parallel: waves 0..3 own cols 0..127, waves 4..7 own cols 128..255.
    const uint32_t r_sub = wave & 3u;
    const uint32_t half  = wave >> 2;
    if (r_sub < kRows && (kRows < kFitqSimtMaxRows || r_sub < rows)) {
        const uint32_t os_stride = (H + 31u) >> 5;
        const uint32_t* os_e     = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t h_off     = half * 128u;
        const uint32_t col4      = lane * 4u;
        const bool vec_store     = ((reinterpret_cast<uintptr_t>(y_pair_bf16_out) & 7u) == 0u);

        wave32_hadamard_lds_128_strict(&sh.y[r_sub][h_off], lane, rot_out);
        uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_sub) * H + n0 + h_off + col4;
        if (vec_store) {
            uint32_t o[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                float v = sh.y[r_sub][h_off + col4 + i];
                if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + h_off + col4 + i);
                o[i] = static_cast<uint32_t>(f2bf_rne(v));
            }
            *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = n0 + h_off + col4 + i;
                float v = sh.y[r_sub][h_off + col4 + i];
                if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                dst[i] = f2bf_rne(v);
            }
        }
    }
}

template <uint32_t kMode = 0u>
__global__ __launch_bounds__(256, 4)
void k_fitq_moe_w2_het_simt_bm16_tiled_bn256(const int8_t* __restrict__ mid_a8,
                                             const float* __restrict__ mid_amax,
                                             const int32_t* __restrict__ mid_suma,
                                             const int32_t* __restrict__ off_i32,
                                             const uint32_t* __restrict__ w2_slab,
                                             const FitqExpertDesc* __restrict__ descs,
                                             const uint16_t* __restrict__ w2_srow_f16,
                                             const uint32_t* __restrict__ w2_osigns_u32,
                                             uint16_t* __restrict__ y_pair_bf16_out,
                                             const uint32_t* __restrict__ num_tiles_u32,
                                             const uint32_t* __restrict__ tile_desc_u32,
                                             uint32_t H,
                                             uint32_t I,
                                             uint32_t rot_out,
                                             uint32_t simt_max_rows) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * 256u;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;
    if (!fitq_simt_mode_accepts(kMode, ct)) return;

    const uint32_t rows = min(16u, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    if (!fitq_bm16_w2_simt_eligible(simt_max_rows, H, I, rows)) return;

    constexpr int kCT = fitq_simt_mode_kct(kMode);
    __shared__ FitqSimtLdsW2Bn256 sh;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    if (rows == 1u) {
        fitq_bm16_w2_simt_bn256_tile<1u, 4u, kCT>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16, w2_osigns_u32,
                                                  y_pair_bf16_out, sh, e, ct, desc.unit, p0, rows, H, I, n0, rot_out);
    } else if (rows == 2u) {
        fitq_bm16_w2_simt_bn256_tile<2u, 2u, kCT>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16, w2_osigns_u32,
                                                  y_pair_bf16_out, sh, e, ct, desc.unit, p0, rows, H, I, n0, rot_out);
    } else {
        fitq_bm16_w2_simt_bn256_tile<kFitqSimtMaxRows, 2u, kCT>(mid_a8, mid_amax, mid_suma, exp_st, w2_srow_f16,
                                                                w2_osigns_u32, y_pair_bf16_out, sh, e, ct, desc.unit,
                                                                p0, rows, H, I, n0, rot_out);
    }
}

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm16_w2_bn256_kloop(const int8_t* __restrict__ mid_a8,
                                                              const uint32_t* __restrict__ exp_st,
                                                              int8_t (&sh_x)[2][16][144],
                                                              uint32_t p0,
                                                              uint32_t rows,
                                                              uint32_t I,
                                                              uint32_t row_w,
                                                              uint32_t tid,
                                                              uint32_t lane,
                                                              uint32_t l_idx,
                                                              uint32_t k_half,
                                                              v8i32& acc0,
                                                              v8i32& acc1) {
    constexpr uint32_t BK = 128u;
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = I >> 4;
    const uint64_t n_step = 8u * static_cast<uint64_t>(nt_k) * kW;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w0_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* w1_ptr = w0_ptr + n_step;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            if (r_loc < rows) {
                val = *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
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

    const uint32_t num_k_chunks = I >> 7;
    uint2 w0_cur = fetch_tile_16x16_regs<CT>(w0_ptr, lane);
    uint2 w1_cur = fetch_tile_16x16_regs<CT>(w1_ptr, lane);
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint2 w0_nxt = make_uint2(0u, 0u);
            uint2 w1_nxt = make_uint2(0u, 0u);
            if (ks + 1u < 8u || has_next) {
                const uint64_t toff_n = static_cast<uint64_t>(kc * 8u + ks + 1u) * kW;
                w0_nxt = fetch_tile_16x16_regs<CT>(w0_ptr + toff_n, lane);
                w1_nxt = fetch_tile_16x16_regs<CT>(w1_ptr + toff_n, lane);
            }
            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
            const uint2 b0 = unpack_tile_16x16_regs<CT>(w0_cur, lmap);
            const uint2 b1 = unpack_tile_16x16_regs<CT>(w1_cur, lmap);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            acc0 = fitq_wmma_i32_iu8(a_frag, b0, acc0);
            acc1 = fitq_wmma_i32_iu8(a_frag, b1, acc1);
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

template <int kCT = -1>
__device__ __forceinline__ void fitq_dispatch_bm16_w2_bn256(uint32_t ct,
                                                            const int8_t* __restrict__ mid_a8,
                                                            const uint32_t* __restrict__ exp_st,
                                                            int8_t (&sh_x)[2][16][144],
                                                            uint32_t p0, uint32_t rows, uint32_t I,
                                                            uint32_t row_w, uint32_t tid, uint32_t lane,
                                                            uint32_t l_idx, uint32_t k_half,
                                                            v8i32& acc0, v8i32& acc1) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm16_w2_bn256_kloop<(kCT >= 0 ? kCT : 0)>(
            mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1);
    } else {
        switch (ct) {
            case 0u: if constexpr (kCT != -3) fitq_wmma_bm16_w2_bn256_kloop<0>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            case 1u: if constexpr (kCT != -3) fitq_wmma_bm16_w2_bn256_kloop<1>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            case 2u: if constexpr (kCT != -3) fitq_wmma_bm16_w2_bn256_kloop<2>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            case 3u: if constexpr (kCT != -3) fitq_wmma_bm16_w2_bn256_kloop<3>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            case 4u: if constexpr (kCT != -2) fitq_wmma_bm16_w2_bn256_kloop<4>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            case 5u: if constexpr (kCT != -3) fitq_wmma_bm16_w2_bn256_kloop<5>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            case 6u: if constexpr (kCT != -2) fitq_wmma_bm16_w2_bn256_kloop<6>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1); break;
            default: break;
        }
    }
}

template <int kCT = -1>
__global__ __launch_bounds__(256, 3)
void k_fitq_moe_w2_het_a8_wmma_bm16_tiled_bn256(const int8_t* __restrict__ mid_a8,
                                                const float* __restrict__ mid_amax,
                                                const int32_t* __restrict__ mid_suma,
                                                const int32_t* __restrict__ off_i32,
                                                const uint32_t* __restrict__ w2_slab,
                                                const FitqExpertDesc* __restrict__ descs,
                                                const uint16_t* __restrict__ w2_srow_f16,
                                                const uint32_t* __restrict__ w2_osigns_u32,
                                                uint16_t* __restrict__ y_pair_bf16_out,
                                                const uint32_t* __restrict__ num_tiles_u32,
                                                const uint32_t* __restrict__ tile_desc_u32,
                                                uint32_t H,
                                                uint32_t I,
                                                uint32_t rot_out,
                                                uint32_t simt_max_rows,
                                                uint32_t split_simt) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 256u;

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
        float epi[8][256];
        FitqSimtLdsW2Bn256 simt;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return;
    }

    if (fitq_bm16_w2_simt_eligible(simt_max_rows, H, I, rows)) {
        if (split_simt != 0u) return;
        if (rows == 1u) {
            fitq_bm16_w2_simt_bn256_tile<1u, 4u, kCT>(mid_a8, mid_amax, mid_suma, w2_slab + desc.payload_offset_u32,
                                                      w2_srow_f16, w2_osigns_u32, y_pair_bf16_out, sh.simt, e, ct,
                                                      desc.unit, p0, rows, H, I, n0, rot_out);
        } else {
            fitq_bm16_w2_simt_bn256_tile<kFitqSimtMaxRows, 4u, kCT>(
                mid_a8, mid_amax, mid_suma, w2_slab + desc.payload_offset_u32, w2_srow_f16, w2_osigns_u32,
                y_pair_bf16_out, sh.simt, e, ct, desc.unit, p0, rows, H, I, n0, rot_out);
        }
        return;
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    fitq_dispatch_bm16_w2_bn256<kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc0, acc1);

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr0      = __half2float(__ushort_as_half(sr_e[col_g]));
    const float sr1      = __half2float(__ushort_as_half(sr_e[128u + col_g]));

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e     = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
    const bool vec_store     = ((reinterpret_cast<uintptr_t>(y_pair_bf16_out) & 7u) == 0u);
    const uint32_t c_loc     = wave * 16u + l_idx;

    auto emit_strip = [&](uint32_t strip_row_base) {
        const uint32_t r_sub = wave;
        const uint32_t r_glb = strip_row_base + r_sub;
        if (r_glb < rows) {
            wave32_hadamard_lds_128_strict(&sh.epi[r_sub][0], lane, rot_out);
            wave32_hadamard_lds_128_strict(&sh.epi[r_sub][128], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst0 = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_glb) * H + n0 + col4;
            uint16_t* dst1 = dst0 + 128u;
            if (vec_store) {
                uint32_t o0[4], o1[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    float v0 = sh.epi[r_sub][col4 + i];
                    float v1 = sh.epi[r_sub][128u + col4 + i];
                    if (rot_out > 1u) {
                        v0 *= fitq_sign_at(os_e, n0 + col4 + i);
                        v1 *= fitq_sign_at(os_e, n0 + 128u + col4 + i);
                    }
                    o0[i] = static_cast<uint32_t>(f2bf_rne(v0));
                    o1[i] = static_cast<uint32_t>(f2bf_rne(v1));
                }
                *reinterpret_cast<uint2*>(dst0) = make_uint2(o0[0] | (o0[1] << 16), o0[2] | (o0[3] << 16));
                *reinterpret_cast<uint2*>(dst1) = make_uint2(o1[0] | (o1[1] << 16), o1[2] | (o1[3] << 16));
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g0 = n0 + col4 + i;
                    const uint32_t g1 = g0 + 128u;
                    float v0 = sh.epi[r_sub][col4 + i];
                    float v1 = sh.epi[r_sub][128u + col4 + i];
                    if (rot_out > 1u) {
                        v0 *= fitq_sign_at(os_e, g0);
                        v1 *= fitq_sign_at(os_e, g1);
                    }
                    dst0[i] = f2bf_rne(v0);
                    dst1[i] = f2bf_rne(v1);
                }
            }
        }
    };

    lds_barrier();
    if (k_half == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float ts = s_tok_scale[j];
            const float tb = s_tok_bias[j];
            sh.epi[j][c_loc]        = (256.0f * static_cast<float>(acc0[j]) - tb) * ts * sr0;
            sh.epi[j][128u + c_loc] = (256.0f * static_cast<float>(acc1[j]) - tb) * ts * sr1;
        }
    }
    lds_barrier();
    emit_strip(0u);

    if (rows > 8u) {
        lds_barrier();
        if (k_half == 1u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float ts = s_tok_scale[8u + j];
                const float tb = s_tok_bias[8u + j];
                sh.epi[j][c_loc]        = (256.0f * static_cast<float>(acc0[j]) - tb) * ts * sr0;
                sh.epi[j][128u + c_loc] = (256.0f * static_cast<float>(acc1[j]) - tb) * ts * sr1;
            }
        }
        lds_barrier();
        emit_strip(8u);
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
// P23 `kGather` (`MAGNETO_FITQ_PF_P23`): `a_sorted_i8` is the UNSORTED `[T, H]` activation and sorted row `p` reads token row
// `sorted_src_pair[p] / topk` (exactly the row `k_fitq_moe_gather_a8` would have copied to `a_sorted[p]`) => identical A
// bytes, identical WMMA sequence => 0-bit-diff. The token row offset is resolved ONCE per thread before the K-loop.
template <int CT, bool kAligned, bool kOpt = false, bool kGather = false>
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
                                                               v8i32 acc_u[4],
                                                               const int32_t* __restrict__ src_pair_i32 = nullptr,
                                                               uint32_t topk = 8u) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t* wg_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    // `kGather`: this thread's (fixed) staging row `tid >> 2` -> token row byte offset (0 for rows >= `rows`: never read).
    uint64_t g_row_off = 0u;
    if constexpr (kGather) {
        const uint32_t r_loc = tid >> 2;
        if (r_loc < rows) {
            const uint32_t sp  = static_cast<uint32_t>(src_pair_i32[p0 + r_loc]);
            const uint32_t tok = (topk == 8u) ? (sp >> 3) : (sp / topk);
            g_row_off = static_cast<uint64_t>(tok) * H;
        }
    } else {
        (void)src_pair_i32;
        (void)topk;
        (void)g_row_off;
    }

    // 64 rows x 4 x 16 B = 256 X vectors per chunk: exactly one `uint4` per thread.
    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_loc = (tid & 3u) << 4;
        if (r_loc < rows && (kAligned || (k_off + c_loc) < H)) {
            if constexpr (kGather) {
                val = *reinterpret_cast<const uint4*>(a_sorted_i8 + g_row_off + k_off + c_loc);
            } else {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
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

// `kCT` semantics: see `fitq_dispatch_bm64_w2` (P17 t4 / t6 per-expert specialization). `kGather` (P23): see
// `fitq_wmma_bm64_w13_tiled_kloop` (`sp` / `tk` = `sorted_src_pair` / `topk`, ignored unless `kGather`).
template <bool kAligned, bool kOpt = false, int kCT = -1, bool kGather = false>
__device__ __forceinline__ void fitq_dispatch_bm64_w13(uint32_t ct,
                                                       const int8_t* __restrict__ a_sorted_i8,
                                                       const uint32_t* __restrict__ exp_st,
                                                       int8_t (&sh_x)[2][64][80],
                                                       uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                       uint32_t row_w, uint32_t tid, uint32_t lane,
                                                       uint32_t l_idx, uint32_t k_half,
                                                       v8i32 acc_g[4], v8i32 acc_u[4],
                                                       const int32_t* __restrict__ sp = nullptr,
                                                       uint32_t tk = 8u) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm64_w13_tiled_kloop<(kCT >= 0 ? kCT : 0), kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
    } else {
        switch (ct) {
            // P30W2 `kCT == -3` (t4 / t6 only): the 5 other K-loop bodies are compiled out (no-op for every other `kCT`).
            case 0u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w13_tiled_kloop<0, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w13_tiled_kloop<1, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w13_tiled_kloop<2, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w13_tiled_kloop<3, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_wmma_bm64_w13_tiled_kloop<4, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_wmma_bm64_w13_tiled_kloop<5, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_wmma_bm64_w13_tiled_kloop<6, kAligned, kOpt, kGather>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, sp, tk);
                break;
            default: break;
        }
    }
}

// Tile-indexed BM = 64 `w13` + `SiTU` (8 N-waves x 16 cols, 4 M-tiles per wave): 64 acc VGPRs, `PRIV=0`.
// Same 16 KiB LDS union as `bm32_tiled` (`x[2][64][80]` = 10 KiB overlaid with the 16 KiB `epi.{g,u}[16][128]`).
// `kMinBlocks` (`MAGNETO_FITQ_MOE_BM64_1X8`: 3 when ON, 2 when OFF) is the `__launch_bounds__` min-WGs/CU hint. The LDS
// union is 16 KiB, so 3 WGs/CU fit in LDS; the final active strip skips its trailing (block-uniform) `lds_barrier()`.
// `kCT` (P17): -1 = all 7 code types (pre-P17), 4 / 6 = only experts of that code type, -2 = all except t4 / t6; the
// 3 launches share one tile grid and each block early-exits (block-uniform, before any barrier) on a code-type mismatch.
// P23 `kGather` (`MAGNETO_FITQ_PF_P23`, `launch_fitq_moe_w13_het_a8_wmma_tiled_gather`): `a_sorted_i8` / `amax_sorted_f32` /
// `suma_sorted_i32` are the UNSORTED per-token `[T, H]` / `[T]` / `[T]` arrays and `wts_sorted_f32` the per-pair `[T * topk]`
// routing weights; sorted row `p` resolves `sp = src_pair_i32[p]`, token `sp / topk` (bit-identical to the values
// `k_fitq_moe_gather_a8` copies). `kGather == false` ignores `src_pair_i32` / `topk` (pre-P23 code path).
template <int kMinBlocks, bool kOpt = false, int kCT = -1, bool kGather = false>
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
                                           uint32_t act,
                                           const int32_t* __restrict__ src_pair_i32,
                                           uint32_t topk) {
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
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return; // P30W2 unified t4 / t6 launch (block-uniform, before any barrier)
    }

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
            // `ia` = per-token index (amax / suma), `iw` = per-pair index (routing weight); both `p0 + tid` unless `kGather`.
            uint32_t ia = p0 + tid;
            uint32_t iw = p0 + tid;
            if constexpr (kGather) {
                iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
                ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            }
            s_tok_scale[tid] = (amax_sorted_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[ia]);
            s_wt[tid]        = wts_sorted_f32[iw];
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
        fitq_dispatch_bm64_w13<true, kOpt, kCT, kGather>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, src_pair_i32, topk);
    } else {
        fitq_dispatch_bm64_w13<false, false, kCT, kGather>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u, src_pair_i32, topk);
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

// `kCT`: see `k_fitq_moe_w13_het_a8_wmma_bm64_tiled` (P17 t4 / t6 per-expert specialization).
// P30W2 `kRoundBf16` (`kAtomicF32` only, `MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2`): round every per-pair term to BF16 before the
// `atomicAdd` (the exact value the BF16 `y_pair` path stores), so the F32 combine differs from `y_pair + scatter_combine` only
// in FP32 summation order. Default `false` => every pre-existing instantiation is byte-identical.
template <int kMinBlocks, bool kAtomicF32 = false, bool kOpt = false, int kCT = -1, bool kRoundBf16 = false>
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
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return; // P30W2 unified t4 / t6 launch (block-uniform, before any barrier)
    }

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
        fitq_dispatch_bm64_w2<true, kOpt, kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        fitq_dispatch_bm64_w2<false, false, kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc);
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
                                if constexpr (kRoundBf16) {
                                    (void)unsafeAtomicAdd(dst_f + i, bf2f(f2bf_rne(v))); // native no-return f32 add
                                } else {
                                    atomicAdd(dst_f + i, v);
                                }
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

// ----------------------------------------------------------------------------
// 4d'. P17 W4 `MAGNETO_FITQ_MOE_BM128_PF_P17`: BM = 128 tiled prefill MoE `w13` / `w2`
// ----------------------------------------------------------------------------
// Same 1 x 8 wave layout as `bm64_tiled` (8 N-waves x 16 columns, 256 threads) with 8 M-tiles per wave: every FITQ weight
// tile is fetched + unpacked ONCE per 128 token rows (2x the weight reuse of `BM = 64`). Per output element the int32
// accumulation order (K-tile order, one WMMA per K-tile) and the float epilogue expressions are IDENTICAL to `bm64` / `bm32`
// => 0-bit-diff. Aligned shapes only (`(H | I) % 128 == 0`, enforced by `fitq_moe_w13_uses_bm128`): no K / column bounds.
//
// VGPR budget (analytic; MUST be re-checked with `-Rpass-analysis=kernel-resource-usage` on gfx1201): `w13` holds
// `acc_g[8] + acc_u[8]` = 128 acc VGPRs + 4 (cur gate/up tile) + 4 (next tile) + 4 (unpacked `bg`/`bu`) + 2 (one streamed A
// fragment) + 8 (`x_next`: 2 x uint4) + lane map / pointers / scalars ~= 160-175 => under the `(256, 2)` cap, no spills.
// `w2` holds `acc[8]` = 64 VGPRs (~100 total). The A fragment is streamed from LDS ONE M-tile at a time (never `uint2 a[8]`),
// and the one-stage weight ring (no `kOpt` 2-stage prefetch) is deliberate: 16 WMMAs per K-step already hide the fetch.
// Only `kCT` in {-2, 4, 6} is instantiated (`-1` / the all-7 switch is never needed: BM128 requires the t46 prefill split).
constexpr uint32_t kFitqBm128LdsRows = 128u;

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm128_w13_tiled_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                                const uint32_t* __restrict__ exp_st,
                                                                int8_t (&sh_x)[2][128][80],
                                                                uint32_t p0,
                                                                uint32_t rows,
                                                                uint32_t H,
                                                                uint32_t I,
                                                                uint32_t row_w,
                                                                uint32_t tid,
                                                                uint32_t lane,
                                                                uint32_t l_idx,
                                                                uint32_t k_half,
                                                                v8i32 acc_g[8],
                                                                v8i32 acc_u[8]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint64_t kW     = FitqTraits<CT>::kW;

    const uint32_t* wg_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* wu_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * kW;

    // 128 rows x 4 x 16 B = 512 X vectors per chunk: exactly two `uint4` per thread (`v = tid + 256 * h`).
    auto prefetch_x = [&](uint32_t k_off, uint32_t h) -> uint4 {
        const uint32_t v     = tid + h * 256u;
        const uint32_t r_loc = v >> 2;
        const uint32_t c_loc = (v & 3u) << 4;
        if (r_loc < rows) {
            return *reinterpret_cast<const uint4*>(a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint32_t h, uint4 val) {
        const uint32_t v = tid + h * 256u;
        *reinterpret_cast<uint4*>(&sh_x[buf_idx][v >> 2][(v & 3u) << 4]) = val;
    };

    uint32_t buf = 0u;
    store_x(0u, 0u, prefetch_x(0u, 0u));
    store_x(0u, 1u, prefetch_x(0u, 1u));
    lds_barrier();

    const uint32_t num_kc = H / BK; // aligned: `H % 128 == 0`
    uint2 wg_cur = fetch_tile_16x16_regs<CT>(wg_ptr, lane);
    uint2 wu_cur = fetch_tile_16x16_regs<CT>(wu_ptr, lane);
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_kc);

        uint4 x_next0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x_next1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next0 = prefetch_x((kc + 1u) * BK, 0u);
            x_next1 = prefetch_x((kc + 1u) * BK, 1u);
        }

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
            for (uint32_t ms = 0u; ms < 8u; ++ms) {
                const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                acc_g[ms] = fitq_wmma_i32_iu8(af, bg, acc_g[ms]);
                acc_u[ms] = fitq_wmma_i32_iu8(af, bu, acc_u[ms]);
            }
        }

        if (has_next) {
            store_x(next_buf, 0u, x_next0);
            store_x(next_buf, 1u, x_next1);
            lds_barrier();
            buf = next_buf;
        }
    }
}

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm128_w2_tiled_kloop(const int8_t* __restrict__ mid_a8,
                                                               const uint32_t* __restrict__ exp_st,
                                                               int8_t (&sh_x)[2][128][80],
                                                               uint32_t p0,
                                                               uint32_t rows,
                                                               uint32_t I,
                                                               uint32_t row_w,
                                                               uint32_t tid,
                                                               uint32_t lane,
                                                               uint32_t l_idx,
                                                               uint32_t k_half,
                                                               v8i32 acc[8]) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint64_t kW     = FitqTraits<CT>::kW;
    const uint32_t* w_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;

    auto prefetch_x = [&](uint32_t k_off, uint32_t h) -> uint4 {
        const uint32_t v     = tid + h * 256u;
        const uint32_t r_loc = v >> 2;
        const uint32_t c_loc = (v & 3u) << 4;
        if (r_loc < rows) {
            return *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint32_t h, uint4 val) {
        const uint32_t v = tid + h * 256u;
        *reinterpret_cast<uint4*>(&sh_x[buf_idx][v >> 2][(v & 3u) << 4]) = val;
    };

    uint32_t buf = 0u;
    store_x(0u, 0u, prefetch_x(0u, 0u));
    store_x(0u, 1u, prefetch_x(0u, 1u));
    lds_barrier();

    const uint32_t num_kc = I / BK; // aligned: `I % 128 == 0`
    uint2 w_cur = fetch_tile_16x16_regs<CT>(w_ptr, lane);
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_kc);

        uint4 x_next0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x_next1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_next0 = prefetch_x((kc + 1u) * BK, 0u);
            x_next1 = prefetch_x((kc + 1u) * BK, 1u);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < 4u || has_next) {
                w_nxt = fetch_tile_16x16_regs<CT>(w_ptr + static_cast<uint64_t>(kc * 4u + ks + 1u) * kW, lane);
            }

            const uint32_t k_sub_off = ks * 16u + (k_half << 3);
            const uint2 bf = unpack_tile_16x16_regs<CT>(w_cur, lmap);
            w_cur = w_nxt;
            #pragma unroll
            for (uint32_t ms = 0u; ms < 8u; ++ms) {
                const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                acc[ms] = fitq_wmma_i32_iu8(af, bf, acc[ms]);
            }
        }

        if (has_next) {
            store_x(next_buf, 0u, x_next0);
            store_x(next_buf, 1u, x_next1);
            lds_barrier();
            buf = next_buf;
        }
    }
}

// `kCT` is 4 / 6 (ONE compile-time K-loop) or -2 (every code type except t4 / t6).
template <int kCT>
__device__ __forceinline__ void fitq_dispatch_bm128_w13(uint32_t ct,
                                                        const int8_t* __restrict__ a_sorted_i8,
                                                        const uint32_t* __restrict__ exp_st,
                                                        int8_t (&sh_x)[2][128][80],
                                                        uint32_t p0, uint32_t rows, uint32_t H, uint32_t I,
                                                        uint32_t row_w, uint32_t tid, uint32_t lane,
                                                        uint32_t l_idx, uint32_t k_half,
                                                        v8i32 acc_g[8], v8i32 acc_u[8]) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm128_w13_tiled_kloop<(kCT >= 0 ? kCT : 0)>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);
    } else {
        switch (ct) {
            case 0u: fitq_wmma_bm128_w13_tiled_kloop<0>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 1u: fitq_wmma_bm128_w13_tiled_kloop<1>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 2u: fitq_wmma_bm128_w13_tiled_kloop<2>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 3u: fitq_wmma_bm128_w13_tiled_kloop<3>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            case 5u: fitq_wmma_bm128_w13_tiled_kloop<5>(a_sorted_i8, exp_st, sh_x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
            default: break;
        }
    }
}

template <int kCT>
__device__ __forceinline__ void fitq_dispatch_bm128_w2(uint32_t ct,
                                                       const int8_t* __restrict__ mid_a8,
                                                       const uint32_t* __restrict__ exp_st,
                                                       int8_t (&sh_x)[2][128][80],
                                                       uint32_t p0, uint32_t rows, uint32_t I,
                                                       uint32_t row_w, uint32_t tid, uint32_t lane,
                                                       uint32_t l_idx, uint32_t k_half,
                                                       v8i32 acc[8]) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_wmma_bm128_w2_tiled_kloop<(kCT >= 0 ? kCT : 0)>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        switch (ct) {
            case 0u: fitq_wmma_bm128_w2_tiled_kloop<0>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 1u: fitq_wmma_bm128_w2_tiled_kloop<1>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 2u: fitq_wmma_bm128_w2_tiled_kloop<2>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 3u: fitq_wmma_bm128_w2_tiled_kloop<3>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 5u: fitq_wmma_bm128_w2_tiled_kloop<5>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            default: break;
        }
    }
}

// Tile-indexed BM = 128 `w13` + `SiTU` (8 N-waves x 16 cols, 8 M-tiles per wave): 128 acc VGPRs, `PRIV=0`. LDS union
// `x[2][128][80]` (20 KiB) overlaid with the 16 KiB `epi.{g,u}[16][128]`. The epilogue is the `bm64` one over 8 strips of 16 rows.
template <int kCT>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm128_tiled(const int8_t* __restrict__ a_sorted_i8,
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
    static_assert(kCT == -2 || kCT == 4 || kCT == 6, "BM128 is only instantiated for the t46 prefill split");
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = kFitqBm128LdsRows;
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
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else {
        if (ct == 4u || ct == 6u) return;
    }

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 -> 8 N-waves x 16 cols (1x8 layout)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][128][80]; // 20 KiB
        struct {
            float g[16][128];
            float u[16][128];
        } epi;                            // 16 KiB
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

    const v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_g[8];
    v8i32 acc_u[8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 8u; ++ms) {
        acc_g[ms] = zero8;
        acc_u[ms] = zero8;
    }
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    fitq_dispatch_bm128_w13<kCT>(ct, a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u);

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx; // aligned: `col_g < I`
    const float sg_val   = __half2float(__ushort_as_half(sr_e[col_g]));
    const float su_val   = __half2float(__ushort_as_half(sr_e[I + col_g]));
    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    // 8-byte (4 x BF16) vector stores need an 8-byte aligned base (`I % 4 == 0` is implied by the aligned shape).
    const bool vec_store = ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 7u) == 0u);

    lds_barrier();
    auto run_strip = [&]<uint32_t strip>() __attribute__((always_inline)) {
        if (strip * 16u >= rows) return;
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
        // Block-uniform: protects the next strip's overwrite of `sh.epi`; skipped after the final active strip.
        if ((strip + 1u) * 16u < rows) lds_barrier();
    };
    run_strip.template operator()<0u>();
    run_strip.template operator()<1u>();
    run_strip.template operator()<2u>();
    run_strip.template operator()<3u>();
    run_strip.template operator()<4u>();
    run_strip.template operator()<5u>();
    run_strip.template operator()<6u>();
    run_strip.template operator()<7u>();
}

// Tile-indexed BM = 128 `w2` (8 N-waves x 16 cols, 8 M-tiles per wave): 64 acc VGPRs, `PRIV=0`. LDS union `x[2][128][80]`
// (20 KiB) overlaid with the 8 KiB `epi[16][128]`.
template <bool kAtomicF32, int kCT>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma_bm128_tiled(const int8_t* __restrict__ mid_a8,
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
                                           const int32_t* __restrict__ src_pair_i32,
                                           uint32_t topk) {
    static_assert(kCT == -2 || kCT == 4 || kCT == 6, "BM128 is only instantiated for the t46 prefill split");
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = kFitqBm128LdsRows;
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
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else {
        if (ct == 4u || ct == 6u) return;
    }

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7 -> 1x8 layout
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][128][80]; // 20 KiB
        float  epi[16][128];              // 8 KiB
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

    const v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc[8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 8u; ++ms) acc[ms] = zero8;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    fitq_dispatch_bm128_w2<kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx; // aligned: `col_g < H`
    const float sr_val   = __half2float(__ushort_as_half(sr_e[col_g]));
    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    const bool vec_store = !kAtomicF32 && ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u);

    lds_barrier();
    #pragma unroll
    for (uint32_t strip = 0u; strip < 8u; ++strip) {
        if (strip * 16u >= rows) break;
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
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                            atomicAdd(dst_f + i, v);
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
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                            dst[i] = f2bf_rne(v);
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

// LDS of one Split-K WG (`x[2][BM = 16][BK + 16]`, uint4-accessed): 144 B / 80 B per row (Plain8 / Packed).
template <bool IS_PLAIN8>
struct FitqDenseSkLds {
    alignas(16) int8_t x[2][16][IS_PLAIN8 ? 144 : 80];
};

// Split-K phase 1 body (shared by `k_fitq_dense_a8_wmma_bm16_splitk_p1` and the P17 fused kernel): one WG computes its
// K slice (`split = blockIdx.z`) of the 128 output columns `[blockIdx.x * 128, +128)` and stores the exact int32 partials
// `partial_i32[(split * M + row) * N + col]` (empty slices store zeros). The CALLER guarantees `n0 < N`,
// `split < num_splits`, `M > 0` (the body has NO early exit, so the fused kernel can never skip its ticket).
template <int CT, bool IS_PLAIN8>
__device__ __forceinline__ void fitq_dense_bm16_splitk_p1_body(FitqDenseSkLds<IS_PLAIN8>& sh,
                                                               const int8_t* __restrict__ a_i8,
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

    const uint32_t n0    = blockIdx.x * BN;
    const uint32_t split = blockIdx.z;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t rows   = min(BM, M);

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

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_bm16_splitk_p1(const int8_t* __restrict__ a_i8,
                                         const void* __restrict__ w_payload,
                                         int32_t* __restrict__ partial_i32,
                                         uint32_t M,
                                         uint32_t N,
                                         uint32_t K,
                                         uint32_t num_splits) {
    if (blockIdx.x * 128u >= N || blockIdx.z >= num_splits || M == 0u) return;
    __shared__ FitqDenseSkLds<IS_PLAIN8> sh;
    fitq_dense_bm16_splitk_p1_body<CT, IS_PLAIN8>(sh, a_i8, w_payload, partial_i32, M, N, K, num_splits);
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

// Split-K phase 2 for ONE wave = ONE token `m` x the 128 columns `[row0, row0 + 128)` (shared by
// `k_fitq_dense_a8_wmma_bm16_splitk_p2` and the P17 fused kernel). Every lane owns 4 contiguous output columns in
// registers => NO LDS and NO barrier (the wave32 Hadamard is pure register + `__shfl_xor`); all 32 lanes must call it.
// `kCoherent` (fused kernel): the partials were written by OTHER workgroups of the same launch, so they are read with
// agent-scope relaxed atomic loads (bypass the non-coherent L0 without `global_inv`). Integer partial sums wrap, so the
// scalar-load sum is bit-identical to the 128-bit-load sum, and the split order `0 .. num_splits - 1` is unchanged.
template <bool kCoherent, bool kVec64 = false>
__device__ __forceinline__ void fitq_dense_bm16_sk_epilogue_wave(const int32_t* __restrict__ partial_i32,
                                                                 const float* __restrict__ amax_f32,
                                                                 const int32_t* __restrict__ sum_a_i32,
                                                                 const uint16_t* __restrict__ s_row_f16,
                                                                 const uint32_t* __restrict__ out_signs_u32,
                                                                 void* __restrict__ y_out,
                                                                 uint32_t m,
                                                                 uint32_t row0,
                                                                 uint32_t lane,
                                                                 uint32_t M,
                                                                 uint32_t N,
                                                                 uint32_t rot_out,
                                                                 uint32_t num_splits,
                                                                 uint32_t ld_out,
                                                                 float unit,
                                                                 int32_t kC256,
                                                                 bool out_is_f32,
                                                                 uint16_t* __restrict__ y_out2_bf16,
                                                                 uint32_t split_n) {
    const uint32_t col4 = lane * 4u;
    const uint32_t g0   = row0 + col4;
    // P17 W4 split output (`row0` is the 128-column group start, `split_n % 128 == 0` => a group never straddles).
    const bool     use_split2 = (!out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && row0 >= split_n);

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // columns >= N stay 0.0f (as the old `s_y[tid] = 0.0f`)
    if (g0 < N) {
        const uint64_t split_stride = static_cast<uint64_t>(M) * N;
        const int32_t* pbase = partial_i32 + static_cast<uint64_t>(m) * N + g0;
        int32_t tot[4] = {0, 0, 0, 0};
        // 128-bit loads need 4 full in-range columns and a 16-byte aligned `(s * M + m) * N + g0` for every split.
        [[maybe_unused]] const bool vec_in = !kCoherent && ((g0 + 4u) <= N) && ((N & 3u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(partial_i32) & 15u) == 0u);
        if constexpr (kCoherent) {
            const bool vec64_in = kVec64 && ((g0 + 4u) <= N) && ((N & 1u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(partial_i32) & 7u) == 0u);
            if (vec64_in) {
                for (uint32_t s = 0u; s < num_splits; ++s) {
                    const int32_t* src = pbase + static_cast<uint64_t>(s) * split_stride;
                    const uint64_t v01 = __hip_atomic_load(
                        const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(src)),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    const uint64_t v23 = __hip_atomic_load(
                        const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(src + 2)),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    tot[0] += static_cast<int32_t>(static_cast<uint32_t>(v01 & 0xFFFFFFFFULL));
                    tot[1] += static_cast<int32_t>(static_cast<uint32_t>(v01 >> 32));
                    tot[2] += static_cast<int32_t>(static_cast<uint32_t>(v23 & 0xFFFFFFFFULL));
                    tot[3] += static_cast<int32_t>(static_cast<uint32_t>(v23 >> 32));
                }
            } else {
                for (uint32_t s = 0u; s < num_splits; ++s) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (g0 + i < N) {
                            tot[i] += static_cast<int32_t>(__hip_atomic_load(
                                const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(
                                pbase + static_cast<uint64_t>(s) * split_stride + i)),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                        }
                    }
                }
            }
        } else if (vec_in) {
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
        const uint32_t ld_bf16 = use_split2 ? (in_second ? (N - split_n) : split_n) : ld_out;
        uint16_t* dst = (in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out)) +
                        static_cast<uint64_t>(m) * ld_bf16 + (in_second ? (g0 - split_n) : g0);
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
                                         bool out_is_f32,
                                         uint16_t* __restrict__ y_out2_bf16 = nullptr,
                                         uint32_t split_n = 0u) {
    // 4 waves = 4 independent tokens per block (`m = blockIdx.y * 4 + wave`). Early-exit on `m >= M` is wave-uniform
    // (no barrier in this kernel) and therefore deadlock-free.
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m    = blockIdx.y * 4u + wave;
    const uint32_t row0 = blockIdx.x * 128u;
    if (m >= M || row0 >= N) return;
    fitq_dense_bm16_sk_epilogue_wave<false>(partial_i32, amax_f32, sum_a_i32, s_row_f16, out_signs_u32, y_out, m, row0,
                                            lane, M, N, rot_out, num_splits, ld_out, unit, kC256, out_is_f32,
                                            y_out2_bf16, split_n);
}

// P17 W3 `MAGNETO_FITQ_DENSE_BM16_FUSED_SK_P17`: single-launch Split-K (`p1` + `p2`) with a self-resetting per-column-group
// ticket. Grid `(ceil(N / 128), 1, num_splits)`, 256 threads. WG `(x, z)` computes K slice `z` of the 128 columns
// `[x * 128, +128)` EXACTLY as `k_fitq_dense_a8_wmma_bm16_splitk_p1` and stores its int32 partials; the LAST of the
// `num_splits` WGs of column group `x` to take a ticket (`counters[x]`) then runs the `p2` epilogue (all 8 waves, one
// token per wave per iteration) over the 128 columns for all `M <= 16` tokens, summing the splits in the same order
// `0 .. num_splits - 1` => 0-bit-diff vs `p1 + p2`.
// Coherency (gfx1201, NO `global_inv`; same protocol as the w15 router split-K combine in `qwen4_router.hip`): every
// thread releases its partial stores at agent scope, the WG barrier orders all 8 waves before thread 0's relaxed
// agent-scope `fetch_add`; the last WG reads the other WGs' partials with agent-scope relaxed atomic loads (served by
// L2, never by the non-coherent L0) and so needs no acquire fence / cache invalidate. The last WG resets
// `counters[x] = 0` (all `num_splits` tickets of THIS launch are already taken) => the counter tail of `splitk_ws` is
// zero again for the next launch / HipGraph replay (the caller zeroes it ONCE).
// `blockIdx.x >= ceil(N / 128)` never exists and the only early exit (`n0 >= N`) is uniform over `blockIdx.z`, so every
// column group always collects exactly `num_splits` tickets. Empty K slices still store zeros and still take a ticket.
template <int CT, bool IS_PLAIN8, bool kP25 = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_bm16_splitk_fused(const int8_t* __restrict__ a_i8,
                                            const void* __restrict__ w_payload,
                                            int32_t* __restrict__ partial_i32,
                                            uint32_t* __restrict__ counters,
                                            const float* __restrict__ amax_f32,
                                            const int32_t* __restrict__ sum_a_i32,
                                            const uint16_t* __restrict__ s_row_f16,
                                            const uint32_t* __restrict__ out_signs_u32,
                                            void* __restrict__ y_out,
                                            uint32_t M,
                                            uint32_t N,
                                            uint32_t K,
                                            uint32_t rot_out,
                                            uint32_t num_splits,
                                            uint32_t ld_out,
                                            float unit,
                                            int32_t kC256,
                                            bool out_is_f32,
                                            uint16_t* __restrict__ y_out2_bf16 = nullptr,
                                            uint32_t split_n = 0u) {
    if (blockIdx.x * 128u >= N || blockIdx.z >= num_splits || M == 0u) return; // uniform over the whole column group
    __shared__ FitqDenseSkLds<IS_PLAIN8> sh;
    __shared__ uint32_t s_last;

    fitq_dense_bm16_splitk_p1_body<CT, IS_PLAIN8>(sh, a_i8, w_payload, partial_i32, M, N, K, num_splits);

    const uint32_t tid = threadIdx.x;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); // this thread's partial stores are device-visible ...
    lds_barrier();                                      // ... for every thread of the WG before the ticket
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(&counters[blockIdx.x], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last              = (prev + 1u == num_splits) ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return; // WG-uniform
    if (tid == 0u) __hip_atomic_store(&counters[blockIdx.x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 128u;
    for (uint32_t m = wave; m < M; m += 8u) { // wave-uniform trip count, no barrier inside
        fitq_dense_bm16_sk_epilogue_wave<true, kP25>(partial_i32, amax_f32, sum_a_i32, s_row_f16, out_signs_u32, y_out,
                                                     m, row0, lane, M, N, rot_out, num_splits, ld_out, unit, kC256,
                                                     out_is_f32, y_out2_bf16, split_n);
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
// P17 W4 test override (`fitq_set_bm16_split_simt_override_for_test`): -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_bm16_split_simt_override{-1};
bool fitq_bm16_split_simt_enabled() noexcept {
    const int ov = g_fitq_bm16_split_simt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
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

// P17 `MAGNETO_FITQ_MOE_T46_PF_P17` (default ON; `0` restores the single all-code-type bm64 launch): split the BM = 64
// tiled prefill `w13` / `w2` into 3 back-to-back launches on the same tile grid (all-except-{t4,t6}, t4-only, t6-only),
// each with a compile-time-specialized K-loop. Host-read only => HipGraph-capture safe. Test override: -1 = env,
// 0 = off, 1 = on.
std::atomic<int> g_fitq_t46_pf_p17_override{-1};
bool fitq_t46_pf_p17_enabled() noexcept {
    const int ov = g_fitq_t46_pf_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_T46_PF_P17");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

// P17 W2 `MAGNETO_FITQ_MOE_T46_MASK_P17` (default ON; `0` ignores `FitqMoeParams::code_mask` and launches every pass):
// host-side skip of the empty `{-2, 4, 6}` code-type passes of the t46 split. `p.code_mask` is a static property of the
// layer's loaded weights (bit `ct` set iff some expert has code type `ct`, same semantics as `FitqMoeGroup::code_mask`),
// so the launch sequence is fixed per layer => HipGraph capture simply omits the dead kernel nodes. Test override:
// -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_t46_mask_p17_override{-1};
bool fitq_t46_mask_p17_enabled() noexcept {
    const int ov = g_fitq_t46_mask_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_T46_MASK_P17");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

// P17 W3 `MAGNETO_FITQ_MOE_T46_DEC_P17` (default OFF / opt-in "1"; pruned in Wave 3 A/B: +80 extra MoE launches/step
// regressed Launch80 df lru -13.8..-14.8 tok/s on TP=2 and -5.0 tok/s on 1x; w2 kOpt stays ON for kCT = -1 via BM16_OPT).
// Test override: -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_t46_dec_p17_override{-1};
bool fitq_t46_dec_p17_enabled() noexcept {
    const int ov = g_fitq_t46_dec_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_T46_DEC_P17");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

// P17 W3 `MAGNETO_FITQ_DENSE_BM16_FUSED_SK_P17` (default ON; `0` keeps the 2-launch `p1` + `p2` Split-K): single-launch
// self-resetting-ticket Split-K, only used when the caller zeroed the counter tail (`FitqDenseParams::splitk_has_counters`).
// Test override: -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_dense_bm16_fused_sk_p17_override{-1};
bool fitq_dense_bm16_fused_sk_p17_enabled() noexcept {
    const int ov = g_fitq_dense_bm16_fused_sk_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_DENSE_BM16_FUSED_SK_P17");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

// P17 W3 `MAGNETO_FITQ_MOE_REUSE_TILES_P17` (default ON; `0` always rebuilds): `w2` skips `k_fitq_moe_build_tiles` when
// `FitqMoeParams::reuse_tiles` says the preceding `w13` launch left identical tile descriptors in `tile_ws`.
bool fitq_moe_reuse_tiles_p17_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_REUSE_TILES_P17");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// True iff `launch_fitq_moe_w13_het_a8_wmma_tiled` takes its BM = 64 branch (given `max_rows_per_expert > 16` AND the BM = 128
// branch (`fitq_moe_w13_uses_bm128`, checked first) is not taken); the `w2` BM = 64 branch may reuse the `w13` tile list only
// then (otherwise `w13` built BM = 32 / 128 descriptors).
bool fitq_moe_w13_uses_bm64(const FitqMoeParams& p, uint32_t total_pairs) noexcept {
    return fitq_w13_bm64_enabled() &&
           (p.num_rows >= 1024u || static_cast<uint64_t>(total_pairs) >= static_cast<uint64_t>(p.num_experts) * 32ULL);
}

// P17 W4 `MAGNETO_FITQ_MOE_BM16_SIMT_T46_P17` (default ON; `0` disables): the dedicated split-SIMT `bm16_tiled` kernels
// (only launched under `MAGNETO_FITQ_BM16_SPLIT_SIMT`) are launched ONCE with a compile-time `kMode` derived from
// `FitqMoeParams::code_mask` (ZERO extra launches), compiling the unused code-type decode bodies out. Host-read only =>
// HipGraph-capture safe. Test override: -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_moe_bm16_simt_t46_p17_override{-1};
bool fitq_moe_bm16_simt_t46_p17_enabled() noexcept {
    const int ov = g_fitq_moe_bm16_simt_t46_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_BM16_SIMT_T46_P17");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

// `kMode` of the split-SIMT kernels for a layer's `code_mask`: 0 = generic, 1 = t4 only, 2 = t6 only, 3 = t4 and / or t6.
// A mask with no valid bit (e.g. 0 = "unknown") or any other code type keeps the generic kernel.
uint32_t fitq_bm16_simt_t46_mode(uint32_t code_mask) noexcept {
    if (!fitq_moe_bm16_simt_t46_p17_enabled()) return 0u;
    const uint32_t m = code_mask & 0x7Fu;
    if (m == 0x10u) return 1u;
    if (m == 0x40u) return 2u;
    if (m == 0x50u) return 3u;
    return 0u;
}

// P23 `MAGNETO_FITQ_DEC_P23` (default ON; `0` restores the P17 all-code-type `kCT = -1` launch): the `BM = 16` tiled decode /
// verify MoE `w13` / `w2` (incl. the inline low-row SIMT tiles) are launched ONCE (zero extra launches, unlike the pruned
// `MAGNETO_FITQ_MOE_T46_DEC_P17` 3-pass split) with a compile-time `kCT` derived from the layer's static `code_mask`:
// 0x10 -> 4, 0x40 -> 6, 0x50 -> -3 (t4 / t6 2-way switch), anything else -> -1. The K-loop / epilogue bodies are the
// unchanged `kCT = -1` bodies => 0-bit-diff; only the unused code-type decoders are compiled out (I-cache / code size, and
// VGPRs whenever a pruned decoder was the max). Host-read only => HipGraph-capture safe. Override: -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_dec_p23_override{-1};

int fitq_dec_p23_kct(uint32_t code_mask) noexcept {
    if (!fitq_dec_p23_enabled()) return -1;
    const uint32_t m = code_mask & 0x7Fu;
    if (m == 0x10u) return 4;
    if (m == 0x40u) return 6;
    if (m == 0x50u) return -3;
    return -1;
}

// P23 `MAGNETO_FITQ_PF_P23` (default ON; `0` restores the pre-P23 prefill sequence): (a) gather-fused BM = 64 tiled `w13`
// (`launch_fitq_moe_w13_het_a8_wmma_tiled_gather`: the A tile rows / `amax` / `suma` / routing weight are read through
// `sorted_src_pair` straight from the unsorted `[T, H]` activations => no `k_fitq_moe_gather_a8` launch and no `a_sorted`
// write + re-read), (b) `topk == 8` fully-unrolled `scatter_combine` (all 8 pair loads in flight; moe_fitq.hip).
std::atomic<int> g_fitq_pf_p23_override{-1};

// P24 Lever 4B `MAGNETO_FITQ_PF_1X8_P24` (default ON; `"0"` restores P23 `k_fitq_dense_a8_wmma_1x8`).
std::atomic<int>      g_fitq_pf_1x8_p24_override{-1};
std::atomic<uint64_t> g_fitq_pf_1x8_p24_launches{0u};

inline uint32_t fitq_pf_1x8_swizzle_gm(uint32_t mbk, uint32_t nbk) noexcept {
    if (mbk < 2u || nbk < 2u) return 0u;
    return (mbk < 8u) ? mbk : 8u;
}

// P17 W4 `MAGNETO_FITQ_MOE_BM128_PF_P17` (opt-in `=1`; default OFF after A/B showed `BM=64` beats `BM=128` by +255..+328 tok/s
// on 4K/16K prefill due to `w13` `vgpr=205` occupancy). Host-read only => HipGraph-capture safe. Test override: -1 = env, 0 = off, 1 = on.
std::atomic<int> g_fitq_moe_bm128_pf_p17_override{-1};
bool fitq_moe_bm128_pf_p17_enabled() noexcept {
    const int ov = g_fitq_moe_bm128_pf_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_BM128_PF_P17");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

// True iff the tiled `w13` AND `w2` launchers take their `BM = 128` branch. ONE predicate shared by both launchers: `w2` may
// reuse the `w13` tile list only if both sides agree on the tile height (BM128 tiles are 128 rows high: reading them with a
// BM64 kernel would silently skip rows 64..127 of every tile). Requires the t46 prefill split (the BM128 kernels are only
// instantiated for `kCT` in {-2, 4, 6}), the aligned shape (`(H | I) % 128 == 0`: BM128 has no unaligned K-loop), and
// excludes `MAGNETO_FITQ_MOE_BM64_1X8` (the `(256, 3)` occupancy experiment, a BM64-only config).
bool fitq_moe_w13_uses_bm128(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert) noexcept {
    return fitq_moe_bm128_pf_p17_enabled() && fitq_t46_pf_p17_enabled() && !fitq_moe_bm64_1x8_enabled() &&
           max_rows_per_expert >= 128u && total_pairs >= 4096u && (((p.hidden_size | p.inter_size) & 127u) == 0u);
}

// Which t46 passes are needed: bit 0 = kCT -2 (any code type other than t4/t6), bit 1 = kCT 4, bit 2 = kCT 6.
// A mask with no valid code-type bit (e.g. 0, "unknown") conservatively keeps every pass.
constexpr uint32_t kFitqT46PassOther = 1u, kFitqT46PassT4 = 2u, kFitqT46PassT6 = 4u;
uint32_t fitq_t46_pass_mask(uint32_t code_mask) noexcept {
    constexpr uint32_t kAll = 7u;
    if (!fitq_t46_mask_p17_enabled()) return kAll;
    const uint32_t m = code_mask & 0x7Fu;
    if (m == 0u) return kAll;
    return ((m & 0x2Fu) != 0u ? kFitqT46PassOther : 0u) | (((m >> 4) & 1u) != 0u ? kFitqT46PassT4 : 0u) |
           (((m >> 6) & 1u) != 0u ? kFitqT46PassT6 : 0u);
}

} // namespace

// P17 test-only toggle (declared in `fitq_launchers.hpp`): -1 = cached env, 0 = force off, 1 = force on.
void fitq_set_t46_pf_p17_override_for_test(int mode) {
    g_fitq_t46_pf_p17_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_t46_mask_p17_override_for_test(int mode) {
    g_fitq_t46_mask_p17_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_t46_dec_p17_override_for_test(int mode) {
    g_fitq_t46_dec_p17_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_dense_bm16_fused_sk_p17_override_for_test(int mode) {
    g_fitq_dense_bm16_fused_sk_p17_override.store(mode, std::memory_order_relaxed);
}

// P17 W4 test-only toggles (declared in `fitq_launchers.hpp`): -1 = cached env, 0 = force off, 1 = force on.
void fitq_set_moe_bm16_simt_t46_p17_override_for_test(int mode) {
    g_fitq_moe_bm16_simt_t46_p17_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_moe_bm128_pf_p17_override_for_test(int mode) {
    g_fitq_moe_bm128_pf_p17_override.store(mode, std::memory_order_relaxed);
}

// Forces `MAGNETO_FITQ_BM16_SPLIT_SIMT` (the dedicated split-SIMT `bm16_tiled` kernels) on / off for A/B tests.
void fitq_set_bm16_split_simt_override_for_test(int mode) {
    g_fitq_bm16_split_simt_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_wmma_opt_override_for_test(int which, int mode) {
    if (which >= 0 && which < kFitqOptKinds) g_fitq_opt_override[which].store(mode, std::memory_order_relaxed);
}

// P23 gates (declared in `fitq_launchers.hpp`): env read ONCE, test override -1 = env, 0 = off, 1 = on.
bool fitq_dec_p23_enabled() noexcept {
    const int ov = g_fitq_dec_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_DEC_P23");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

bool fitq_pf_p23_enabled() noexcept {
    const int ov = g_fitq_pf_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_PF_P23");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

void fitq_set_dec_p23_override_for_test(int mode) {
    g_fitq_dec_p23_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_pf_p23_override_for_test(int mode) {
    g_fitq_pf_p23_override.store(mode, std::memory_order_relaxed);
}

bool fitq_pf_1x8_p24_enabled() noexcept {
    const int ov = g_fitq_pf_1x8_p24_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_PF_1X8_P24");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

void fitq_set_pf_1x8_p24_override_for_test(int mode) {
    g_fitq_pf_1x8_p24_override.store(mode, std::memory_order_relaxed);
}

uint64_t fitq_pf_1x8_p24_launches() noexcept {
    return g_fitq_pf_1x8_p24_launches.load(std::memory_order_relaxed);
}

void fitq_reset_p24_counters_for_test() noexcept {
    g_fitq_pf_1x8_p24_launches.store(0u, std::memory_order_relaxed);
    detail::fitq_reset_shared_fuse_p24_counters();
}

// P25 knobs (default ON; env `"0"` disables; read ONCE on host => HipGraph safe; overrides: -1=env, 0=off, 1=on).
namespace {
std::atomic<int>      g_fitq_bm16_gather_p25_override{-1};
std::atomic<int>      g_fitq_bm16_w13_quant_p25_override{-1};
std::atomic<int>      g_fitq_dense_bm16_p25_override{-1};
std::atomic<uint64_t> g_fitq_bm16_gather_p25_launches{0u};
std::atomic<uint64_t> g_fitq_bm16_w13_quant_p25_launches{0u};
std::atomic<uint64_t> g_fitq_dense_bm16_p25_sk_launches{0u};
std::atomic<uint64_t> g_fitq_dense_bm16_p25_w2_launches{0u};
} // namespace

bool fitq_bm16_gather_p25_enabled() noexcept {
    const int ov = g_fitq_bm16_gather_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_BM16_GATHER_P25");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

bool fitq_bm16_w13_quant_p25_enabled() noexcept {
    const int ov = g_fitq_bm16_w13_quant_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_BM16_W13_QUANT_P25");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env_on;
}

bool fitq_dense_bm16_p25_enabled() noexcept {
    const int ov = g_fitq_dense_bm16_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_DENSE_BM16_P25");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env_on;
}

void fitq_set_bm16_gather_p25_override_for_test(int mode) {
    g_fitq_bm16_gather_p25_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_bm16_w13_quant_p25_override_for_test(int mode) {
    g_fitq_bm16_w13_quant_p25_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_dense_bm16_p25_override_for_test(int mode) {
    g_fitq_dense_bm16_p25_override.store(mode, std::memory_order_relaxed);
}

uint64_t fitq_bm16_gather_p25_launches() noexcept {
    return g_fitq_bm16_gather_p25_launches.load(std::memory_order_relaxed);
}

uint64_t fitq_bm16_w13_quant_p25_launches() noexcept {
    return g_fitq_bm16_w13_quant_p25_launches.load(std::memory_order_relaxed);
}

uint64_t fitq_dense_bm16_p25_sk_launches() noexcept {
    return g_fitq_dense_bm16_p25_sk_launches.load(std::memory_order_relaxed);
}

uint64_t fitq_dense_bm16_p25_w2_launches() noexcept {
    return g_fitq_dense_bm16_p25_w2_launches.load(std::memory_order_relaxed);
}

namespace detail {
void fitq_reset_dense_bm16_p25_down_counters() noexcept; // defined in moe_fitq.hip
} // namespace detail

void fitq_reset_p25_counters_for_test() noexcept {
    g_fitq_bm16_gather_p25_launches.store(0u, std::memory_order_relaxed);
    g_fitq_bm16_w13_quant_p25_launches.store(0u, std::memory_order_relaxed);
    g_fitq_dense_bm16_p25_sk_launches.store(0u, std::memory_order_relaxed);
    g_fitq_dense_bm16_p25_w2_launches.store(0u, std::memory_order_relaxed);
    detail::fitq_reset_dense_bm16_p25_down_counters();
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

    const bool p25_dense = fitq_dense_bm16_p25_enabled();
    const bool fused_sk  = p.splitk_has_counters && fitq_dense_bm16_fused_sk_p17_enabled();
    uint32_t kSplits = (p.N <= 4096u) ? 4u : 2u;
    if (use_bm16 && p25_dense && splitk_ws != nullptr &&
        (p.kind == FitqStorageKind::Plain8 || p.kind == FitqStorageKind::Packed) &&
        p.N <= 8192u && p.K >= 2048u && p.rot_out <= 128u) {
        const uint64_t cap = fused_sk ? static_cast<uint64_t>(kFitqSplitkCounterOffset) : (1ULL << 20);
        const uint64_t row_bytes = static_cast<uint64_t>(p.M) * p.N * sizeof(int32_t);
        if (p.N <= 4096u && 8ULL * row_bytes <= cap) {
            kSplits = 8u;
        } else if (4ULL * row_bytes <= cap) {
            kSplits = 4u;
        }
    }
    if (use_bm16 && splitk_ws != nullptr &&
        (p.kind == FitqStorageKind::Plain8 || p.kind == FitqStorageKind::Packed) &&
        p.N <= 8192u && p.K >= 2048u && p.rot_out <= 128u) {
        const uint32_t gx_sk = p25_dense ? avoid_2048_wave_stall(gx, kSplits, 256u) : gx;
        const uint32_t gx_p2 = p25_dense ? avoid_2048_wave_stall(gx, (p.M + 3u) / 4u, 128u) : gx;
        auto run_sk = [&]<int CT, bool IS_P8>() {
            const float   eff_unit = IS_P8 ? 1.0f : p.unit;
            const int32_t c256     = IS_P8 ? (128 * 256) : FitqTraits<CT>::kC256;
            if (fused_sk) {
                if (p25_dense) {
                    g_fitq_dense_bm16_p25_sk_launches.fetch_add(1u, std::memory_order_relaxed);
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_bm16_splitk_fused<CT, IS_P8, true>),
                                       dim3(gx_sk, 1u, kSplits), dim3(256), 0, s,
                                       static_cast<const int8_t*>(a_i8),
                                       w_payload,
                                       static_cast<int32_t*>(splitk_ws),
                                       reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(splitk_ws) + kFitqSplitkCounterOffset),
                                       static_cast<const float*>(amax_f32),
                                       static_cast<const int32_t*>(sum_a_i32),
                                       static_cast<const uint16_t*>(s_row_f16),
                                       static_cast<const uint32_t*>(out_signs_u32),
                                       y_bf16_out,
                                       p.M, p.N, p.K, p.rot_out, kSplits, ld_out, eff_unit, c256, p.out_is_f32,
                                       static_cast<uint16_t*>(p.y_out2), p.split_n);
                } else {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_bm16_splitk_fused<CT, IS_P8, false>),
                                       dim3(gx_sk, 1u, kSplits), dim3(256), 0, s,
                                       static_cast<const int8_t*>(a_i8),
                                       w_payload,
                                       static_cast<int32_t*>(splitk_ws),
                                       reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(splitk_ws) + kFitqSplitkCounterOffset),
                                       static_cast<const float*>(amax_f32),
                                       static_cast<const int32_t*>(sum_a_i32),
                                       static_cast<const uint16_t*>(s_row_f16),
                                       static_cast<const uint32_t*>(out_signs_u32),
                                       y_bf16_out,
                                       p.M, p.N, p.K, p.rot_out, kSplits, ld_out, eff_unit, c256, p.out_is_f32,
                                       static_cast<uint16_t*>(p.y_out2), p.split_n);
                }
                return;
            }
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_bm16_splitk_p1<CT, IS_P8>),
                               dim3(gx_sk, 1u, kSplits), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               w_payload,
                               static_cast<int32_t*>(splitk_ws),
                               p.M, p.N, p.K, kSplits);
            hipLaunchKernelGGL(k_fitq_dense_a8_wmma_bm16_splitk_p2,
                               dim3(gx_p2, (p.M + 3u) / 4u), dim3(128), 0, s,
                               static_cast<const int32_t*>(splitk_ws),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.rot_out, kSplits, ld_out, eff_unit, c256, p.out_is_f32,
                               static_cast<uint16_t*>(p.y_out2), p.split_n);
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
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out,
                               static_cast<uint16_t*>(p.y_out2), p.split_n);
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
            if (fitq_pf_1x8_p24_enabled()) {
                const uint32_t total_tiles = gx * gy;
                const uint32_t grid_x      = avoid_2048_wave_stall(total_tiles, 1u, 256u);
                const uint32_t swz_gm      = fitq_pf_1x8_swizzle_gm(gy, gx);
                g_fitq_pf_1x8_p24_launches.fetch_add(1u, std::memory_order_relaxed);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_1x8_p24<CT, IS_P8>),
                                   dim3(grid_x, 1u), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const float*>(amax_f32),
                                   static_cast<const int32_t*>(sum_a_i32),
                                   w_payload,
                                   static_cast<const uint16_t*>(s_row_f16),
                                   static_cast<const uint32_t*>(out_signs_u32),
                                   y_bf16_out,
                                   p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out,
                                   static_cast<uint16_t*>(p.y_out2), p.split_n, swz_gm);
            } else {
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

namespace {

void fitq_launch_bf16_shared_gate_up_standalone(hipStream_t s, const FitqBf16SharedArgs& shared,
                                                uint32_t T, uint32_t H) {
    const uint32_t sh_blocks = (shared.Is + 2u) / 2u; // 2 rows/block covering `Is + 1` rows
    const uint32_t gx_sh     = avoid_2048_wave_stall(sh_blocks, 1u, 256u);
    FitqWmmaSharedGateUpArgs sh_dev{};
    sh_dev.x               = static_cast<const uint16_t*>(shared.x_bf16);
    sh_dev.gw              = static_cast<const uint16_t*>(shared.gate_w);
    sh_dev.uw              = static_cast<const uint16_t*>(shared.up_w);
    sh_dev.ginp            = static_cast<const uint16_t*>(shared.gate_inp);
    sh_dev.mid             = static_cast<uint16_t*>(shared.mid_bf16);
    sh_dev.sg              = static_cast<float*>(shared.sg_f32);
    sh_dev.T               = T;
    sh_dev.Is              = shared.Is;
    sh_dev.routed_gy_limit = 0u;
    detail::fitq_record_shared_fuse_p24_w13_launch();
    hipLaunchKernelGGL(k_fitq_bf16_shared_gate_up_standalone, dim3(gx_sh, 1u), dim3(256), 0, s, sh_dev, H);
}

void fitq_launch_moe_w13_tiled_impl(void* stream,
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
                                    const FitqMoeParams& p,
                                    const FitqBf16SharedArgs* shared,
                                    const void* src_pair_i32 = nullptr,
                                    uint32_t gather_topk = 0u) {
    if (total_pairs == 0u || max_rows_per_expert == 0u || p.num_experts == 0u || tile_ws == nullptr) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t* num_tiles_u32  = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    bool fused_q256_quant = false;
    if (max_rows_per_expert <= 16u) {
        if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
            hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                               static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                               p.num_experts, 16u);
        }
        const uint32_t max_tiles = std::min(total_pairs, p.num_experts);
        const uint32_t simt_rows = fitq_bm16_simt_max_rows();
        const uint32_t split     = (simt_rows != 0u && fitq_bm16_split_simt_enabled()) ? 1u : 0u;
        const bool do_shared     = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
        const bool do_gather     = (src_pair_i32 != nullptr && gather_topk != 0u);
        const bool do_q256       = fitq_bm16_w13_quant_p25_enabled() && p.inter_size == 256u && w2_rot_in == 256u &&
                                   w2_sign_in_u32 != nullptr && mid_a8_out != nullptr && mid_amax_out != nullptr &&
                                   mid_suma_out != nullptr && ((p.hidden_size & 127u) == 0u) && p.hidden_size >= 128u;
        fused_q256_quant = do_q256;
        const uint32_t gx_eff = do_q256 ? 1u : gx;
        const uint32_t gy     = fitq_avoid_2048_stall_gz(gx_eff, 1u, max_tiles, 8u);
        uint32_t gy_sh = gy;
        FitqWmmaSharedGateUpArgs sh_dev{};
        if (do_shared) {
            const uint32_t sh_blocks = (shared->Is + 2u) / 2u; // 2 rows/block covering `Is + 1` rows
            const uint32_t sh_gy     = (sh_blocks + gx_eff - 1u) / gx_eff;
            gy_sh                    = fitq_avoid_2048_stall_gz(gx_eff, 1u, max_tiles + sh_gy, 8u);
            sh_dev.x                 = static_cast<const uint16_t*>(shared->x_bf16);
            sh_dev.gw                = static_cast<const uint16_t*>(shared->gate_w);
            sh_dev.uw                = static_cast<const uint16_t*>(shared->up_w);
            sh_dev.ginp              = static_cast<const uint16_t*>(shared->gate_inp);
            sh_dev.mid               = static_cast<uint16_t*>(shared->mid_bf16);
            sh_dev.sg                = static_cast<float*>(shared->sg_f32);
            sh_dev.T                 = p.num_rows;
            sh_dev.Is                = shared->Is;
            sh_dev.routed_gy_limit   = max_tiles;
        }
        const auto* sp_ptr = static_cast<const int32_t*>(src_pair_i32);
        const uint32_t tk  = do_gather ? gather_topk : 8u;
        auto run_bm16_path = [&]<bool Gather>() {
            if (do_q256) {
                g_fitq_bm16_w13_quant_p25_launches.fetch_add(1u, std::memory_order_relaxed);
                const uint32_t simt_mode = fitq_bm16_simt_t46_mode(p.code_mask);
                const uint32_t split_q256 = (simt_mode != 0u) ? split : 0u;
                if (split_q256 != 0u) {
                    auto launch_simt_q256 = [&]<uint32_t kMode>() {
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_bm16_tiled_q256<kMode, Gather>),
                                           dim3(1u, gy), dim3(256), 0, s,
                                           static_cast<const int8_t*>(a_sorted_i8),
                                           static_cast<const float*>(amax_sorted_f32),
                                           static_cast<const int32_t*>(suma_sorted_i32),
                                           static_cast<const float*>(wts_sorted_f32),
                                           static_cast<const int32_t*>(off_i32),
                                           static_cast<const uint32_t*>(w13_slab_u32),
                                           w13_descs_dev,
                                           static_cast<const uint16_t*>(w13_srow_f16),
                                           static_cast<const uint32_t*>(w13_osigns_u32),
                                           static_cast<const uint32_t*>(w2_sign_in_u32),
                                           static_cast<uint16_t*>(mid_bf16_tmp),
                                           static_cast<int8_t*>(mid_a8_out),
                                           static_cast<float*>(mid_amax_out),
                                           static_cast<int32_t*>(mid_suma_out),
                                           static_cast<const uint32_t*>(num_tiles_u32),
                                           static_cast<const uint32_t*>(tile_desc_u32),
                                           p.hidden_size, p.rot_out, p.gate_cap, p.up_cap,
                                           static_cast<uint32_t>(p.activation), simt_rows, sp_ptr, tk);
                    };
                    switch (simt_mode) {
                        case 1u: launch_simt_q256.template operator()<1u>(); break;
                        case 2u: launch_simt_q256.template operator()<2u>(); break;
                        case 3u: launch_simt_q256.template operator()<3u>(); break;
                        default: break;
                    }
                }
                bool shared_pending = do_shared;
                auto launch_q256 = [&]<int CT>() {
                    if (shared_pending) {
                        shared_pending = false;
                        detail::fitq_record_shared_fuse_p24_w13_launch();
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256<CT, true, Gather>),
                                           dim3(1u, gy_sh), dim3(256), 0, s,
                                           static_cast<const int8_t*>(a_sorted_i8),
                                           static_cast<const float*>(amax_sorted_f32),
                                           static_cast<const int32_t*>(suma_sorted_i32),
                                           static_cast<const float*>(wts_sorted_f32),
                                           static_cast<const int32_t*>(off_i32),
                                           static_cast<const uint32_t*>(w13_slab_u32),
                                           w13_descs_dev,
                                           static_cast<const uint16_t*>(w13_srow_f16),
                                           static_cast<const uint32_t*>(w13_osigns_u32),
                                           static_cast<const uint32_t*>(w2_sign_in_u32),
                                           static_cast<uint16_t*>(mid_bf16_tmp),
                                           static_cast<int8_t*>(mid_a8_out),
                                           static_cast<float*>(mid_amax_out),
                                           static_cast<int32_t*>(mid_suma_out),
                                           static_cast<const uint32_t*>(num_tiles_u32),
                                           static_cast<const uint32_t*>(tile_desc_u32),
                                           p.hidden_size, p.rot_out, p.gate_cap, p.up_cap,
                                           static_cast<uint32_t>(p.activation), simt_rows, split_q256, sh_dev, sp_ptr, tk);
                    } else {
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256<CT, false, Gather>),
                                           dim3(1u, gy), dim3(256), 0, s,
                                           static_cast<const int8_t*>(a_sorted_i8),
                                           static_cast<const float*>(amax_sorted_f32),
                                           static_cast<const int32_t*>(suma_sorted_i32),
                                           static_cast<const float*>(wts_sorted_f32),
                                           static_cast<const int32_t*>(off_i32),
                                           static_cast<const uint32_t*>(w13_slab_u32),
                                           w13_descs_dev,
                                           static_cast<const uint16_t*>(w13_srow_f16),
                                           static_cast<const uint32_t*>(w13_osigns_u32),
                                           static_cast<const uint32_t*>(w2_sign_in_u32),
                                           static_cast<uint16_t*>(mid_bf16_tmp),
                                           static_cast<int8_t*>(mid_a8_out),
                                           static_cast<float*>(mid_amax_out),
                                           static_cast<int32_t*>(mid_suma_out),
                                           static_cast<const uint32_t*>(num_tiles_u32),
                                           static_cast<const uint32_t*>(tile_desc_u32),
                                           p.hidden_size, p.rot_out, p.gate_cap, p.up_cap,
                                           static_cast<uint32_t>(p.activation), simt_rows, split_q256,
                                           FitqWmmaSharedGateUpArgs{}, sp_ptr, tk);
                    }
                };
                if (fitq_t46_dec_p17_enabled()) {
                    const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
                    if ((passes & kFitqT46PassOther) != 0u) launch_q256.template operator()<-2>();
                    if ((passes & kFitqT46PassT4) != 0u)    launch_q256.template operator()<4>();
                    if ((passes & kFitqT46PassT6) != 0u)    launch_q256.template operator()<6>();
                } else {
                    switch (fitq_dec_p23_kct(p.code_mask)) {
                        case 4:  launch_q256.template operator()<4>();  break;
                        case 6:  launch_q256.template operator()<6>();  break;
                        case -3: launch_q256.template operator()<-3>(); break;
                        default: launch_q256.template operator()<-1>(); break;
                    }
                }
                return;
            }
            if (split != 0u) {
                auto launch_simt_w13 = [&]<uint32_t kMode>() {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_bm16_tiled<kMode, Gather>),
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
                                       simt_rows, sp_ptr, tk);
                };
                switch (fitq_bm16_simt_t46_mode(p.code_mask)) {
                    case 1u: launch_simt_w13.template operator()<1u>(); break;
                    case 2u: launch_simt_w13.template operator()<2u>(); break;
                    case 3u: launch_simt_w13.template operator()<3u>(); break;
                    default: launch_simt_w13.template operator()<0u>(); break;
                }
            }
            bool shared_pending = do_shared;
            auto launch_bm16_w13 = [&]<bool Opt, int CT>() {
                if (shared_pending) {
                    shared_pending = false;
                    detail::fitq_record_shared_fuse_p24_w13_launch();
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm16_tiled<Opt, CT, true, Gather>),
                                       dim3(gx, gy_sh), dim3(256), 0, s,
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
                                       simt_rows, split, sh_dev, sp_ptr, tk);
                } else {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm16_tiled<Opt, CT, false, Gather>),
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
                                       simt_rows, split, FitqWmmaSharedGateUpArgs{}, sp_ptr, tk);
                }
            };
            const bool bm16_opt = fitq_bm16_opt_enabled();
            auto launch_bm16_w13_sel = [&]<int CT>() {
                if (bm16_opt) launch_bm16_w13.template operator()<true, CT>();
                else          launch_bm16_w13.template operator()<false, CT>();
            };
            if (fitq_t46_dec_p17_enabled()) {
                const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
                if ((passes & kFitqT46PassOther) != 0u) launch_bm16_w13_sel.template operator()<-2>();
                if ((passes & kFitqT46PassT4) != 0u)    launch_bm16_w13_sel.template operator()<4>();
                if ((passes & kFitqT46PassT6) != 0u)    launch_bm16_w13_sel.template operator()<6>();
            } else {
                switch (fitq_dec_p23_kct(p.code_mask)) {
                    case 4:  launch_bm16_w13_sel.template operator()<4>();  break;
                    case 6:  launch_bm16_w13_sel.template operator()<6>();  break;
                    case -3: launch_bm16_w13_sel.template operator()<-3>(); break;
                    default: launch_bm16_w13_sel.template operator()<-1>(); break;
                }
            }
        };
        if (do_gather) run_bm16_path.template operator()<true>();
        else           run_bm16_path.template operator()<false>();
    } else if (fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert)) {
        // P17 W4 BM = 128 tiles (tile count <= the BM = 64 count, so the same `tile_ws` size always suffices). The `w2`
        // launcher takes its BM = 128 branch under the IDENTICAL predicate (`fitq_moe_w13_uses_bm128`).
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 128u);
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 127u) / 128u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run_w13_128 = [&]<int CT>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm128_tiled<CT>),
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
        // Same tile grid, up to 3 back-to-back launches (each block early-exits uniformly on a code-type mismatch);
        // `p.code_mask` drops passes that provably own zero tiles.
        const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
        if ((passes & kFitqT46PassOther) != 0u) run_w13_128.template operator()<-2>();
        if ((passes & kFitqT46PassT4) != 0u)    run_w13_128.template operator()<4>();
        if ((passes & kFitqT46PassT6) != 0u)    run_w13_128.template operator()<6>();
    } else if (fitq_moe_w13_uses_bm64(p, total_pairs)) {
        // BM = 64 tiles: tile count <= the BM = 32 count (`ceil(cnt/64) <= ceil(cnt/32)`), so the
        // `fitq_moe_tile_ws_bytes(total_pairs, num_experts)` workspace (`total_pairs + num_experts` descs) always suffices.
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                           p.num_experts, 64u);
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run_w13 = [&]<int MinB, bool Opt, int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm64_tiled<MinB, Opt, CT, false>),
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
                           static_cast<const int32_t*>(nullptr), p.topk);
        };
        // `kOpt` (2-stage weight prefetch) is instantiated for `MinB = 2` only: the `(256, 3)` variant has the tightest
        // VGPR cap, so it keeps the baseline K-loop (no spill risk).
        auto run_w13_sel = [&]<int CT>() {
            if (fitq_moe_bm64_1x8_enabled())      run_w13.template operator()<3, false, CT>();
            else if (fitq_bm64_opt_enabled())     run_w13.template operator()<2, true, CT>();
            else                                  run_w13.template operator()<2, false, CT>();
        };
        if (fitq_t46_pf_p17_enabled()) {
            // Same tile grid, 3 back-to-back launches; each block early-exits (uniform) on a code-type mismatch.
            // `p.code_mask` (static per layer) drops passes that provably own zero tiles (P17 W2).
            const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
            if ((passes & kFitqT46PassOther) != 0u) run_w13_sel.template operator()<-2>();
            if ((passes & kFitqT46PassT4) != 0u)    run_w13_sel.template operator()<4>();
            if ((passes & kFitqT46PassT6) != 0u)    run_w13_sel.template operator()<6>();
        } else {
            run_w13_sel.template operator()<-1>();
        }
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
    if (max_rows_per_expert > 16u && fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size)) {
        fitq_launch_bf16_shared_gate_up_standalone(s, *shared, p.num_rows, p.hidden_size);
    }

    if (!fused_q256_quant) {
        launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32,
                                           /*is_grouped_off=*/true, p.num_experts,
                                           w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                           total_pairs, p.inter_size, w2_rot_in);
    }
}

} // namespace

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
    fitq_launch_moe_w13_tiled_impl(stream, a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, off_i32,
                                   w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32,
                                   w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out,
                                   total_pairs, max_rows_per_expert, p, nullptr);
}

void launch_fitq_moe_w13_het_a8_wmma_tiled_shared(void* stream,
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
                                                  const FitqMoeParams& p,
                                                  const FitqBf16SharedArgs* shared) {
    fitq_launch_moe_w13_tiled_impl(stream, a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, off_i32,
                                   w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32,
                                   w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out,
                                   total_pairs, max_rows_per_expert, p, shared);
}

// P23 `MAGNETO_FITQ_PF_P23`: `launch_fitq_moe_gather_a8` + `launch_fitq_moe_w13_het_a8_wmma_tiled` in one call. When the
// tiled launcher would take its BM = 64 branch (same predicates, `MinB = 2`), the gather is FUSED into the `w13` A-tile
// loads (`kGather`): no gather launch, no `a_sorted` write + DRAM re-read. Otherwise (gate off, BM16 / BM32 / BM128,
// `MAGNETO_FITQ_MOE_BM64_1X8`) it runs the exact pre-P23 two-launch sequence into the caller's `*_sorted` scratch.
// NOTE: on the fused path the `*_sorted` scratch is NOT written (nothing downstream of `w13` reads it).
void launch_fitq_moe_w13_het_a8_wmma_tiled_gather(void* stream,
                                                  const void* a_i8,
                                                  const void* amax_f32,
                                                  const void* suma_i32,
                                                  const void* expert_wts_f32,
                                                  const void* sorted_src_pair_i32,
                                                  void* a_sorted_i8,
                                                  void* amax_sorted_f32,
                                                  void* suma_sorted_i32,
                                                  void* wts_sorted_f32,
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
                                                  const FitqMoeParams& p,
                                                  const void* active_pairs_i32,
                                                  const FitqBf16SharedArgs* shared) {
    // `active_pairs_i32 != nullptr` (device-side pair count: slots >= count hold no valid `sorted_src_pair`) keeps the exact
    // pre-P23 gather semantics (rows >= count left untouched) via the fallback.
    const bool bm16_gather = fitq_bm16_gather_p25_enabled() && total_pairs != 0u && max_rows_per_expert <= 16u &&
                             p.num_experts != 0u && p.topk != 0u && tile_ws != nullptr &&
                             sorted_src_pair_i32 != nullptr && active_pairs_i32 == nullptr;
    if (bm16_gather) {
        g_fitq_bm16_gather_p25_launches.fetch_add(1u, std::memory_order_relaxed);
        fitq_launch_moe_w13_tiled_impl(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, off_i32,
                                       w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32,
                                       w2_sign_in_u32, w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out,
                                       mid_amax_out, mid_suma_out, total_pairs, max_rows_per_expert,
                                       p, shared, sorted_src_pair_i32, p.topk);
        return;
    }

    const bool fused = fitq_pf_p23_enabled() && total_pairs != 0u && max_rows_per_expert > 16u && p.num_experts != 0u &&
                       p.topk != 0u && tile_ws != nullptr && sorted_src_pair_i32 != nullptr && active_pairs_i32 == nullptr &&
                       !fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert) &&
                       fitq_moe_w13_uses_bm64(p, total_pairs) && !fitq_moe_bm64_1x8_enabled();
    if (!fused) {
        launch_fitq_moe_gather_a8(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, a_sorted_i8,
                                  amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, total_pairs, p.topk, p.hidden_size,
                                  active_pairs_i32);
        fitq_launch_moe_w13_tiled_impl(stream, a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                       off_i32, w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32,
                                       w2_sign_in_u32, w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out, mid_amax_out,
                                       mid_suma_out, total_pairs, max_rows_per_expert, p, shared);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t* num_tiles_u32  = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    // Identical to the BM = 64 branch of `launch_fitq_moe_w13_het_a8_wmma_tiled` (tile list, grid, t46 passes).
    hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                       static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                       p.num_experts, 64u);
    const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
    const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
    auto run_w13 = [&]<bool Opt, int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm64_tiled<2, Opt, CT, true>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(suma_i32),
                           static_cast<const float*>(expert_wts_f32),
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
                           static_cast<const int32_t*>(sorted_src_pair_i32), p.topk);
    };
    auto run_w13_sel = [&]<int CT>() {
        if (fitq_bm64_opt_enabled()) run_w13.template operator()<true, CT>();
        else                         run_w13.template operator()<false, CT>();
    };
    if (fitq_t46_pf_p17_enabled()) {
        const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
        if ((passes & kFitqT46PassOther) != 0u) run_w13_sel.template operator()<-2>();
        if ((passes & kFitqT46PassT4) != 0u)    run_w13_sel.template operator()<4>();
        if ((passes & kFitqT46PassT6) != 0u)    run_w13_sel.template operator()<6>();
    } else {
        run_w13_sel.template operator()<-1>();
    }
    if (fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size)) {
        fitq_launch_bf16_shared_gate_up_standalone(s, *shared, p.num_rows, p.hidden_size);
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
    // P17 W3 `MAGNETO_FITQ_MOE_REUSE_TILES_P17`: the preceding `w13` launch built tile descriptors from the SAME `off_i32`,
    // `p.num_experts` and tile height `BM` (`tile_ws` is not touched in between) => skip the rebuild. BM = 16: both sides
    // key on `max_rows_per_expert <= 16`; BM = 64: only if `w13` also took its BM = 64 branch (else it built BM = 32 tiles).
    const bool reuse_ok = p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled();
    if (max_rows_per_expert <= 16u) {
        if (!reuse_ok) {
            hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                               static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                               p.num_experts, 16u);
        }
        const uint32_t max_tiles = std::min(total_pairs, p.num_experts);
        const uint32_t simt_rows = fitq_bm16_simt_max_rows();
        const uint32_t split     = (simt_rows != 0u && fitq_bm16_split_simt_enabled()) ? 1u : 0u;
        if constexpr (!kAtomicF32) {
            if (fitq_dense_bm16_p25_enabled() && ((p.hidden_size & 255u) == 0u) &&
                ((p.inter_size & 127u) == 0u) && p.inter_size >= 128u) {
                const uint32_t gx_bn256 = p.hidden_size / 256u;
                const uint32_t gy_bn256 = fitq_avoid_2048_stall_gz(gx_bn256, 1u, max_tiles, 8u);
                g_fitq_dense_bm16_p25_w2_launches.fetch_add(1u, std::memory_order_relaxed);
                if (split != 0u) {
                    auto launch_simt_w2_256 = [&]<uint32_t kMode>() {
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_bm16_tiled_bn256<kMode>),
                                           dim3(gx_bn256, gy_bn256), dim3(256), 0, s,
                                           static_cast<const int8_t*>(mid_a8),
                                           static_cast<const float*>(mid_amax),
                                           static_cast<const int32_t*>(mid_suma),
                                           static_cast<const int32_t*>(off_i32),
                                           static_cast<const uint32_t*>(w2_slab_u32),
                                           w2_descs_dev,
                                           static_cast<const uint16_t*>(w2_srow_f16),
                                           static_cast<const uint32_t*>(w2_osigns_u32),
                                           static_cast<uint16_t*>(out_ptr),
                                           static_cast<const uint32_t*>(num_tiles_u32),
                                           static_cast<const uint32_t*>(tile_desc_u32),
                                           p.hidden_size, p.inter_size, p.rot_out, simt_rows);
                    };
                    switch (fitq_bm16_simt_t46_mode(p.code_mask)) {
                        case 1u: launch_simt_w2_256.template operator()<1u>(); break;
                        case 2u: launch_simt_w2_256.template operator()<2u>(); break;
                        case 3u: launch_simt_w2_256.template operator()<3u>(); break;
                        default: launch_simt_w2_256.template operator()<0u>(); break;
                    }
                }
                auto launch_w2_256 = [&]<int CT>() {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm16_tiled_bn256<CT>),
                                       dim3(gx_bn256, gy_bn256), dim3(256), 0, s,
                                       static_cast<const int8_t*>(mid_a8),
                                       static_cast<const float*>(mid_amax),
                                       static_cast<const int32_t*>(mid_suma),
                                       static_cast<const int32_t*>(off_i32),
                                       static_cast<const uint32_t*>(w2_slab_u32),
                                       w2_descs_dev,
                                       static_cast<const uint16_t*>(w2_srow_f16),
                                       static_cast<const uint32_t*>(w2_osigns_u32),
                                       static_cast<uint16_t*>(out_ptr),
                                       static_cast<const uint32_t*>(num_tiles_u32),
                                       static_cast<const uint32_t*>(tile_desc_u32),
                                       p.hidden_size, p.inter_size, p.rot_out, simt_rows, split);
                };
                if (fitq_t46_dec_p17_enabled()) {
                    const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
                    if ((passes & kFitqT46PassOther) != 0u) launch_w2_256.template operator()<-2>();
                    if ((passes & kFitqT46PassT4) != 0u)    launch_w2_256.template operator()<4>();
                    if ((passes & kFitqT46PassT6) != 0u)    launch_w2_256.template operator()<6>();
                } else {
                    switch (fitq_dec_p23_kct(p.code_mask)) {
                        case 4:  launch_w2_256.template operator()<4>();  break;
                        case 6:  launch_w2_256.template operator()<6>();  break;
                        case -3: launch_w2_256.template operator()<-3>(); break;
                        default: launch_w2_256.template operator()<-1>(); break;
                    }
                }
                return;
            }
        }
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        if (split != 0u) {
            auto launch_simt_w2 = [&]<uint32_t kMode>() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_bm16_tiled<kAtomicF32, kMode>),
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
            };
            // ONE launch either way (P17 W4: `kMode` only prunes the decode switch of that launch at compile time).
            switch (fitq_bm16_simt_t46_mode(p.code_mask)) {
                case 1u: launch_simt_w2.template operator()<1u>(); break;
                case 2u: launch_simt_w2.template operator()<2u>(); break;
                case 3u: launch_simt_w2.template operator()<3u>(); break;
                default: launch_simt_w2.template operator()<0u>(); break;
            }
        }
        // `MAGNETO_FITQ_BM16_OPT` (default ON): 3-deep WMMA K-loop weight prefetch ring for the aligned shape.
        auto launch_bm16_w2 = [&]<bool Opt, int CT>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm16_tiled<kAtomicF32, Opt, CT>),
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
        };
        const bool bm16_opt = fitq_bm16_opt_enabled();
        auto launch_bm16_w2_sel = [&]<int CT>() {
            if (bm16_opt) launch_bm16_w2.template operator()<true, CT>();
            else          launch_bm16_w2.template operator()<false, CT>();
        };
        // P23 `MAGNETO_FITQ_DEC_P23`: ONE launch with the code-type decoders pruned at compile time from `p.code_mask`.
        // Same single launch / same blocks / same per-block work as `kCT = -1` => also safe for the FP32 atomic combine.
        auto launch_bm16_w2_p23 = [&]() {
            switch (fitq_dec_p23_kct(p.code_mask)) {
                case 4:  launch_bm16_w2_sel.template operator()<4>();  break;
                case 6:  launch_bm16_w2_sel.template operator()<6>();  break;
                case -3: launch_bm16_w2_sel.template operator()<-3>(); break;
                default: launch_bm16_w2_sel.template operator()<-1>(); break;
            }
        };
        // kAtomicF32 (FP32 atomicAdd combine) accumulates in a launch-order-dependent FP32 order across code-type
        // groups, so only the deterministic BF16 scatter path (`kAtomicF32 == false`) is split by code type.
        if constexpr (!kAtomicF32) {
            if (fitq_t46_dec_p17_enabled()) {
                const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
                if ((passes & kFitqT46PassOther) != 0u) launch_bm16_w2_sel.template operator()<-2>();
                if ((passes & kFitqT46PassT4) != 0u)    launch_bm16_w2_sel.template operator()<4>();
                if ((passes & kFitqT46PassT6) != 0u)    launch_bm16_w2_sel.template operator()<6>();
            } else {
                launch_bm16_w2_p23();
            }
        } else {
            launch_bm16_w2_p23();
        }
    } else if (fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert)) {
        // P17 W4 BM = 128: `w13` took the SAME branch (identical predicate, identical inputs) => its tile list is 128 rows
        // high and may be reused; otherwise rebuild with BM = 128 (a BM64 / BM32 list would be mis-read as 128-row tiles).
        if (!reuse_ok) {
            hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                               static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                               p.num_experts, 128u);
        }
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 127u) / 128u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run_w2_128 = [&]<int CT>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm128_tiled<kAtomicF32, CT>),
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
        // The FP32-atomic combine is split by code type too here (each pair adds exactly once; the cross-expert FP32 add
        // order is already scheduling-dependent within a single launch).
        const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
        if ((passes & kFitqT46PassOther) != 0u) run_w2_128.template operator()<-2>();
        if ((passes & kFitqT46PassT4) != 0u)    run_w2_128.template operator()<4>();
        if ((passes & kFitqT46PassT6) != 0u)    run_w2_128.template operator()<6>();
    } else {
        if (!(reuse_ok && fitq_moe_w13_uses_bm64(p, total_pairs))) {
            hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                               static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32,
                               p.num_experts, 64u);
        }
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run_w2 = [&]<int MinB, bool Opt, int CT>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm64_tiled<MinB, kAtomicF32, Opt, CT>),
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
        auto run_w2_sel = [&]<int CT>() {
            if (fitq_moe_bm64_1x8_enabled())      run_w2.template operator()<3, false, CT>();
            else if (fitq_bm64_opt_enabled())     run_w2.template operator()<2, true, CT>();
            else                                  run_w2.template operator()<2, false, CT>();
        };
        // kAtomicF32 (FP32 atomicAdd combine) accumulates in a launch-order-dependent FP32 order across code-type
        // groups, so only the deterministic BF16 scatter path (`kAtomicF32 == false`) is split by code type.
        if (!kAtomicF32 && fitq_t46_pf_p17_enabled()) {
            const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
            if ((passes & kFitqT46PassOther) != 0u) run_w2_sel.template operator()<-2>();
            if ((passes & kFitqT46PassT4) != 0u)    run_w2_sel.template operator()<4>();
            if ((passes & kFitqT46PassT6) != 0u)    run_w2_sel.template operator()<6>();
        } else {
            run_w2_sel.template operator()<-1>();
        }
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

// ============================================================================
// 6. Phase 30 Slice C (`fitq_wmma_p30.hpp`): t4/t6 FITQ MoE prefill (`MAGNETO_FITQ_MOE_PF_P30`) and Plain8
//    `rot_out == 1` trunk prefill (`MAGNETO_FITQ_P8_PF_P30`).
// ============================================================================
// Bit-exactness argument (all three kernels): the int32 WMMA accumulator of every output element is a sum of exact int8 x
// uint8 products over the SAME K range (integer addition is associative => the K-tile / wave / ring order is irrelevant),
// and every float epilogue expression is textually identical to the kernel it replaces in this IEEE-strict TU
// (`-fno-fast-math -ffp-contract=off`):
//   token scale  `(amax / 127.0f) * unit * (1.0f / 256.0f)`, token bias `float(kC256) * float(suma)`,
//   element      `(256.0f * float(acc) - bias) * scale * s_row`, then `wave32_hadamard_lds_128_strict`, out-sign, act / RNE.
// Hence 0-bit-diff vs `launch_fitq_moe_w13_het_a8_wmma_tiled_gather`, `launch_fitq_moe_w2_het_a8_wmma_tiled` and
// `launch_fitq_dense_a8_wmma`.
//
// Barrier discipline: every early exit (tile index, empty tile, `n0`, code type, padded 1D-grid block) is block-uniform and
// precedes the first `lds_barrier()`; every later barrier sits behind block-uniform conditions only (`rows`, `kc`, strip).
// All barriers are LDS-only `s_wait_dscnt 0; s_barrier` (`g_inv = 0`).
namespace {

constexpr uint32_t kP30Bm       = 64u;  // MoE tile height == the existing BM = 64 tile list (`tile_ws` interchangeable)
constexpr uint32_t kP30Bk       = 64u;  // K chunk (4 WMMA K-steps)
constexpr uint32_t kP30XStride  = 80u;  // 64 B + 16 B pad: same conflict-free LDS row stride as `bm64_tiled`
constexpr uint64_t kP30P8Bm128MinBlocks = 256u; // dense: BM = 128 only if it still yields >= 256 WGs (~2 waves of WGs)

// ----------------------------------------------------------------------------
// 6a. MoE `w13` (gate_up) K-loop: 512 threads, ONE wave = `kNT` 16-column weight streams x 4 M-tiles.
// ----------------------------------------------------------------------------
// `kNT == 1`: stream 0 = this wave's gate OR up rows (`acc[0][4]` = 32 VGPRs).
// `kNT == 2`: stream 0 = gate rows, stream 1 = up rows of the SAME 16 intermediate columns (`acc[2][4]` = 64 VGPRs).
// A tile staging: 64 rows x 64 B per chunk = 512 x `uint2` => exactly ONE 8-byte vector per thread; the gathered token row
// offset (`g_row_off`, `stage_ok`) is resolved once by the caller. Requires `H % 64 == 0` (host: `H % 128 == 0`), so every
// chunk is full and `nt_k = H / 16 >= 8`.
// Weight ring: 4 NAMED register slots per stream (`a0..a3` / `b0..b3`). Slot `ks` holds tile `4*kc + ks`; it is unpacked at
// K-step `ks` and immediately refilled with tile `4*kc + ks + 4`, so 3 tiles (+ the one being issued) are in flight while
// one tile feeds 4 (`kNT == 1`) / 8 (`kNT == 2`) WMMAs. The slot <-> K-step binding is static (fully unrolled 4-step
// chunk body): no register moves, no dynamically indexed arrays.
template <int CT, uint32_t kNT>
__device__ __forceinline__ void fitq_p30_w13_kloop(const int8_t* __restrict__ a_i8,
                                                   uint64_t g_row_off,
                                                   bool stage_ok,
                                                   const uint32_t* __restrict__ exp_st,
                                                   uint32_t row0,
                                                   uint32_t row1,
                                                   int8_t (&sh_x)[2][kP30Bm][kP30XStride],
                                                   uint32_t H,
                                                   uint32_t tid,
                                                   uint32_t lane,
                                                   uint32_t l_idx,
                                                   uint32_t k_half,
                                                   v8i32 (&acc)[kNT][4]) {
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = H >> 4;
    const uint32_t num_kc = H / kP30Bk;
    const auto     lmap   = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w0_ptr = exp_st + static_cast<uint64_t>(row0 >> 4) * nt_k * kW;
    [[maybe_unused]] const uint32_t* w1_ptr = exp_st + static_cast<uint64_t>(row1 >> 4) * nt_k * kW;
    const uint32_t r_loc = tid >> 3;        // 0..63
    const uint32_t c_loc = (tid & 7u) << 3; // 0, 8, .., 56

    auto load_x = [&](uint32_t k_off) -> uint2 {
        uint2 v = make_uint2(0u, 0u);
        if (stage_ok) v = *reinterpret_cast<const uint2*>(a_i8 + g_row_off + k_off + c_loc);
        return v;
    };
    auto store_x = [&](uint32_t b, uint2 v) {
        *reinterpret_cast<uint2*>(&sh_x[b][r_loc][c_loc]) = v;
    };
    auto fetch0 = [&](uint32_t t) -> uint2 {
        return (t < nt_k) ? fetch_tile_16x16_regs<CT>(w0_ptr + static_cast<uint64_t>(t) * kW, lane) : make_uint2(0u, 0u);
    };
    [[maybe_unused]] auto fetch1 = [&](uint32_t t) -> uint2 {
        return (t < nt_k) ? fetch_tile_16x16_regs<CT>(w1_ptr + static_cast<uint64_t>(t) * kW, lane) : make_uint2(0u, 0u);
    };

    uint2 a0 = fetch0(0u);
    uint2 a1 = fetch0(1u);
    uint2 a2 = fetch0(2u);
    uint2 a3 = fetch0(3u);
    uint2 b0 = make_uint2(0u, 0u);
    uint2 b1 = make_uint2(0u, 0u);
    uint2 b2 = make_uint2(0u, 0u);
    uint2 b3 = make_uint2(0u, 0u);
    if constexpr (kNT == 2u) {
        b0 = fetch1(0u);
        b1 = fetch1(1u);
        b2 = fetch1(2u);
        b3 = fetch1(3u);
    }

    store_x(0u, load_x(0u));
    lds_barrier(); // also publishes the caller's `s_tok_*` / `s_wt` stores (written before this call)

    auto step = [&](uint32_t b, uint32_t ks, uint32_t t_refill, uint2& sa, uint2& sb) {
        const uint2 bw0 = unpack_tile_16x16_regs<CT>(sa, lmap);
        sa = fetch0(t_refill);
        [[maybe_unused]] uint2 bw1 = make_uint2(0u, 0u);
        if constexpr (kNT == 2u) {
            bw1 = unpack_tile_16x16_regs<CT>(sb, lmap);
            sb  = fetch1(t_refill);
        } else {
            (void)sb;
        }
        const uint32_t k_sub = ks * 16u + (k_half << 3);
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[b][ms * 16u + l_idx][k_sub]);
            acc[0][ms] = fitq_wmma_i32_iu8(af, bw0, acc[0][ms]);
            if constexpr (kNT == 2u) {
                acc[1][ms] = fitq_wmma_i32_iu8(af, bw1, acc[1][ms]);
            }
        }
    };

    uint32_t buf = 0u;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const bool has_next = (kc + 1u < num_kc);
        uint2 x_next = make_uint2(0u, 0u);
        if (has_next) x_next = load_x((kc + 1u) * kP30Bk);

        const uint32_t t_refill = kc * 4u + 4u;
        step(buf, 0u, t_refill + 0u, a0, b0);
        step(buf, 1u, t_refill + 1u, a1, b1);
        step(buf, 2u, t_refill + 2u, a2, b2);
        step(buf, 3u, t_refill + 3u, a3, b3);

        if (has_next) {
            // Buffer `buf ^ 1` was last read in chunk `kc - 1`; every wave passed the barrier that ended it.
            store_x(buf ^ 1u, x_next);
            lds_barrier();
            buf ^= 1u;
        }
    }
}

// ----------------------------------------------------------------------------
// 6b. MoE `w13` kernel: tile-indexed, gather-fused, t4/t6 only, fused R_out^{-1} + act (+ `kNT == 2`: WHT-256 + A8 quant).
// ----------------------------------------------------------------------------
// `kNT == 1` (BN = 128 intermediate columns / block, `gx = I / 128`): waves 0..7 = gate tiles, waves 8..15 = up tiles.
//   Epilogue: 8 strips of 8 rows through `epi.{g,u}[8][128]` (8 KiB); waves 0..7 each own one row (2 strict Hadamards +
//   out-signs + `fitq_moe_act_bf16`, 4 x BF16 per lane) => verbatim `k_fitq_moe_w13_het_a8_wmma_bm64_tiled` math.
// `kNT == 2` (I == 256 only, BN = 256 = the whole row, `gx = 1`): wave w owns gate AND up of columns [16w, 16w + 16).
//   Epilogue: 16 strips of 4 rows through `epi.{g,u}[4][256]` (8 KiB); waves 0..3 each run `fitq_bm16_w13_q256_epilogue_wave`
//   (4 strict Hadamards, act, BF16 round, WHT-256, amax, A8 quantize, suma) => verbatim P25 q256 math, itself 0-bit-diff vs
//   BM = 64 `w13` + `k_fitq_rotate_quant_a8_expert_fast256`. `mid_bf16_out` may be nullptr (then it is not written).
// `kMode`: 1 = t4 only, 2 = t6 only, 3 = t4 or t6 (block-uniform 2-way switch; ONE launch for a mixed layer). A block whose
// expert has any other code type exits (the host only launches for `code_mask` subsets of 0x50).
// LDS: union{x[2][64][80] = 10 KiB, epi 8 KiB} + 3 x 64 floats = 10,976 B (<= 12 KiB).
// VGPRs (analytic; MUST be confirmed with the ISA dump): `kNT == 1` ~ 32 acc + 8 ring + 2 x-stage + ~30 misc ~= 72 (<= 96
// => 2 x 16-wave WGs / CU); `kNT == 2` ~ 64 acc + 16 ring + ~30 ~= 110. `__launch_bounds__(512, 1)` never forces a cap below
// the natural allocation (no spill pressure); the occupancy follows the real VGPR count.
template <uint32_t kNT, uint32_t kMode>
__global__ __launch_bounds__(512, 1)
void k_fitq_moe_w13_t46_pf_p30(const int8_t* __restrict__ a_i8,
                               const float* __restrict__ amax_f32,
                               const int32_t* __restrict__ suma_i32,
                               const float* __restrict__ wts_f32,
                               const int32_t* __restrict__ src_pair_i32,
                               const int32_t* __restrict__ off_i32,
                               const uint32_t* __restrict__ w13_slab,
                               const FitqExpertDesc* __restrict__ descs,
                               const uint16_t* __restrict__ w13_srow_f16,
                               const uint32_t* __restrict__ w13_osigns_u32,
                               const uint32_t* __restrict__ w2_sign_in_u32,
                               uint16_t* __restrict__ mid_bf16_out,
                               int8_t* __restrict__ mid_a8_out,
                               float* __restrict__ mid_amax_out,
                               int32_t* __restrict__ mid_suma_out,
                               const uint32_t* __restrict__ num_tiles_u32,
                               const uint32_t* __restrict__ tile_desc_u32,
                               uint32_t H,
                               uint32_t I,
                               uint32_t rot_out,
                               float gate_cap,
                               float up_cap,
                               uint32_t act,
                               uint32_t topk) {
    static_assert(kNT == 1u || kNT == 2u, "kNT must be 1 or 2");
    static_assert(kMode >= 1u && kMode <= 3u, "kMode must be 1 (t4), 2 (t6) or 3 (t4 / t6)");
    constexpr uint32_t BM  = kP30Bm;
    constexpr uint32_t BN  = 128u * kNT;               // intermediate columns per block
    constexpr uint32_t kSR = (kNT == 1u) ? 8u : 4u;    // epilogue strip rows

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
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
    if constexpr (kMode == 1u) {
        if (ct != 4u) return;
    } else if constexpr (kMode == 2u) {
        if (ct != 6u) return;
    } else {
        if (ct != 4u && ct != 6u) return;
    }

    const uint32_t rows   = min(BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..15
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][kP30Bm][kP30XStride]; // 10 KiB
        struct {
            float g[kSR][BN];
            float u[kSR][BN];
        } epi;                                        // 8 KiB
    };
    static_assert(sizeof(SharedMem) == 2u * kP30Bm * kP30XStride, "P30 w13 LDS union must stay 10 KiB");
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    // Per-row token scale / bias / routing weight (verbatim P23 gather semantics: `iw = src_pair[p]`, `ia = iw / topk`).
    const int32_t kC256 = (ct == 4u) ? FitqTraits<4>::kC256 : FitqTraits<6>::kC256;
    if (tid < BM) {
        if (tid < rows) {
            const uint32_t iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
            const uint32_t ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            s_tok_scale[tid] = (amax_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_i32[ia]);
            s_wt[tid]        = wts_f32[iw];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    // Register tok-row prefetch: this thread's fixed staging row (`tid >> 3`) -> gathered token row byte offset, once.
    const uint32_t stage_row = tid >> 3;
    const bool     stage_ok  = stage_row < rows;
    uint64_t g_row_off = 0u;
    if (stage_ok) {
        const uint32_t sp  = static_cast<uint32_t>(src_pair_i32[p0 + stage_row]);
        const uint32_t tok = (topk == 8u) ? (sp >> 3) : (sp / topk);
        g_row_off = static_cast<uint64_t>(tok) * H;
    }

    // Weight rows of this wave (row index into the stacked `[2I, H]` gate_up matrix of expert `e`).
    const uint32_t half  = (kNT == 1u) ? (wave >> 3) : 0u;                       // kNT == 1: 0 = gate wave, 1 = up wave
    const uint32_t c_loc = (kNT == 1u) ? ((wave & 7u) * 16u + l_idx) : (wave * 16u + l_idx); // column within the block
    const uint32_t row0  = (kNT == 1u) ? (half * I + n0 + (wave & 7u) * 16u) : (n0 + wave * 16u);
    const uint32_t row1  = I + n0 + wave * 16u;                                  // kNT == 2 only (up rows)

    v8i32 acc[kNT][4];
    #pragma unroll
    for (uint32_t s = 0u; s < kNT; ++s) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) acc[s][ms] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    if constexpr (kMode == 1u) {
        fitq_p30_w13_kloop<4, kNT>(a_i8, g_row_off, stage_ok, exp_st, row0, row1, sh.x, H, tid, lane, l_idx, k_half, acc);
    } else if constexpr (kMode == 2u) {
        fitq_p30_w13_kloop<6, kNT>(a_i8, g_row_off, stage_ok, exp_st, row0, row1, sh.x, H, tid, lane, l_idx, k_half, acc);
    } else {
        if (ct == 4u) {
            fitq_p30_w13_kloop<4, kNT>(a_i8, g_row_off, stage_ok, exp_st, row0, row1, sh.x, H, tid, lane, l_idx, k_half, acc);
        } else {
            fitq_p30_w13_kloop<6, kNT>(a_i8, g_row_off, stage_ok, exp_st, row0, row1, sh.x, H, tid, lane, l_idx, k_half, acc);
        }
    }

    // Epilogue constants (aligned shape: every column < I).
    const uint32_t  N2       = I * 2u;
    const uint16_t* sr_e     = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const float     s_val0   = __half2float(__ushort_as_half(sr_e[half * I + n0 + c_loc]));
    [[maybe_unused]] const float s_val1 =
        (kNT == 2u) ? __half2float(__ushort_as_half(sr_e[I + n0 + c_loc])) : 0.0f;
    const uint32_t  os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e      = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
    [[maybe_unused]] const uint32_t* sin_e =
        (kNT == 2u) ? (w2_sign_in_u32 + static_cast<uint64_t>(e) * ((I + 31u) >> 5)) : nullptr;
    const bool vec_store = (mid_bf16_out != nullptr) &&
                           ((reinterpret_cast<uintptr_t>(mid_bf16_out) & ((kNT == 1u) ? 7u : 15u)) == 0u);

    lds_barrier(); // `sh.epi` aliases `sh.x`: every wave must be done with its last A-fragment reads
    auto run_strip = [&]<uint32_t kS>() {
        constexpr uint32_t base = kS * kSR;
        constexpr uint32_t ms   = base >> 4;
        constexpr uint32_t h    = (base >> 3) & 1u;
        constexpr uint32_t j0   = base & 7u;
        if (base >= rows) return; // block-uniform
        if (k_half == h) {
            #pragma unroll
            for (uint32_t jj = 0u; jj < kSR; ++jj) {
                const uint32_t r  = base + jj;
                const float    ts = s_tok_scale[r];
                const float    tb = s_tok_bias[r];
                if constexpr (kNT == 1u) {
                    float* dst_row = (half != 0u) ? sh.epi.u[jj] : sh.epi.g[jj];
                    dst_row[c_loc] = (256.0f * static_cast<float>(acc[0][ms][j0 + jj]) - tb) * ts * s_val0;
                } else {
                    sh.epi.g[jj][c_loc] = (256.0f * static_cast<float>(acc[0][ms][j0 + jj]) - tb) * ts * s_val0;
                    sh.epi.u[jj][c_loc] = (256.0f * static_cast<float>(acc[kNT - 1u][ms][j0 + jj]) - tb) * ts * s_val1;
                }
            }
        }
        lds_barrier();
        if (wave < kSR) {
            const uint32_t r = base + wave;
            if (r < rows) {
                if constexpr (kNT == 1u) {
                    wave32_hadamard_lds_128_strict(sh.epi.g[wave], lane, rot_out);
                    wave32_hadamard_lds_128_strict(sh.epi.u[wave], lane, rot_out);
                    const float    wt   = s_wt[r];
                    const uint32_t col4 = lane * 4u;
                    uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r) * I + n0 + col4;
                    uint32_t o[4];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        float vg = sh.epi.g[wave][col4 + i];
                        float vu = sh.epi.u[wave][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        o[i] = static_cast<uint32_t>(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                    }
                    if (vec_store) {
                        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) dst[i] = static_cast<uint16_t>(o[i]);
                    }
                } else {
                    fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out,
                                                     mid_a8_out, mid_amax_out, mid_suma_out, p0 + r, lane, rot_out,
                                                     s_wt[r], gate_cap, up_cap, act, vec_store);
                }
            }
        }
        if constexpr (kS + 1u < BM / kSR) {
            if (base + kSR < rows) lds_barrier();
        }
    };
    if constexpr (kNT == 1u) {
        run_strip.template operator()<0u>();
        run_strip.template operator()<1u>();
        run_strip.template operator()<2u>();
        run_strip.template operator()<3u>();
        run_strip.template operator()<4u>();
        run_strip.template operator()<5u>();
        run_strip.template operator()<6u>();
        run_strip.template operator()<7u>();
    } else {
        run_strip.template operator()<0u>();
        run_strip.template operator()<1u>();
        run_strip.template operator()<2u>();
        run_strip.template operator()<3u>();
        run_strip.template operator()<4u>();
        run_strip.template operator()<5u>();
        run_strip.template operator()<6u>();
        run_strip.template operator()<7u>();
        run_strip.template operator()<8u>();
        run_strip.template operator()<9u>();
        run_strip.template operator()<10u>();
        run_strip.template operator()<11u>();
        run_strip.template operator()<12u>();
        run_strip.template operator()<13u>();
        run_strip.template operator()<14u>();
        run_strip.template operator()<15u>();
    }
    if constexpr (kNT == 1u) {
        (void)w2_sign_in_u32;
        (void)mid_a8_out;
        (void)mid_amax_out;
        (void)mid_suma_out;
    }
}

// ----------------------------------------------------------------------------
// 6c. MoE `w2` (down_proj): 256 threads, 1 x 8 wave layout (BN = 128), BM = 64, 4-slot rolling ring, t4/t6 only.
// ----------------------------------------------------------------------------
// A staging: 64 rows x 64 B = 256 x `uint4` per chunk => one 16-byte vector per thread. Requires `I % 64 == 0`
// (host: `I % 128 == 0` => `nt_k = I / 16 >= 8`).
template <int CT>
__device__ __forceinline__ void fitq_p30_w2_kloop(const int8_t* __restrict__ mid_a8,
                                                  const uint32_t* __restrict__ exp_st,
                                                  int8_t (&sh_x)[2][kP30Bm][kP30XStride],
                                                  uint32_t p0,
                                                  uint32_t rows,
                                                  uint32_t I,
                                                  uint32_t row_w,
                                                  uint32_t tid,
                                                  uint32_t lane,
                                                  uint32_t l_idx,
                                                  uint32_t k_half,
                                                  v8i32 (&acc)[4]) {
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = I >> 4;
    const uint32_t num_kc = I / kP30Bk;
    const auto     lmap   = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t r_loc  = tid >> 2;        // 0..63
    const uint32_t c_loc  = (tid & 3u) << 4; // 0, 16, 32, 48
    const bool stage_ok   = r_loc < rows;

    auto load_x = [&](uint32_t k_off) -> uint4 {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (stage_ok) v = *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
        return v;
    };
    auto store_x = [&](uint32_t b, uint4 v) {
        *reinterpret_cast<uint4*>(&sh_x[b][r_loc][c_loc]) = v;
    };
    auto fetch = [&](uint32_t t) -> uint2 {
        return (t < nt_k) ? fetch_tile_16x16_regs<CT>(w_ptr + static_cast<uint64_t>(t) * kW, lane) : make_uint2(0u, 0u);
    };

    uint2 q0 = fetch(0u);
    uint2 q1 = fetch(1u);
    uint2 q2 = fetch(2u);
    uint2 q3 = fetch(3u);

    store_x(0u, load_x(0u));
    lds_barrier(); // also publishes the caller's `s_tok_*` stores

    auto step = [&](uint32_t b, uint32_t ks, uint32_t t_refill, uint2& slot) {
        const uint2 bw = unpack_tile_16x16_regs<CT>(slot, lmap);
        slot = fetch(t_refill);
        const uint32_t k_sub = ks * 16u + (k_half << 3);
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[b][ms * 16u + l_idx][k_sub]);
            acc[ms] = fitq_wmma_i32_iu8(af, bw, acc[ms]);
        }
    };

    uint32_t buf = 0u;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const bool has_next = (kc + 1u < num_kc);
        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = load_x((kc + 1u) * kP30Bk);

        const uint32_t t_refill = kc * 4u + 4u;
        step(buf, 0u, t_refill + 0u, q0);
        step(buf, 1u, t_refill + 1u, q1);
        step(buf, 2u, t_refill + 2u, q2);
        step(buf, 3u, t_refill + 3u, q3);

        if (has_next) {
            store_x(buf ^ 1u, x_next);
            lds_barrier();
            buf ^= 1u;
        }
    }
}

// Epilogue verbatim `k_fitq_moe_w2_het_a8_wmma_bm64_tiled` (BF16 `y_pair`, `kAtomicF32 == false`): 4 strips of 16 rows
// through `epi[16][128]` (8 KiB, aliased with the 10 KiB A double buffer). LDS total 10,752 B. VGPRs (analytic): 32 acc +
// 8 ring + 4 x-stage + ~30 misc ~= 74 => `__launch_bounds__(256, 3)` (cap 128, never below the natural allocation) and
// 4 WGs / CU whenever the real count is <= 96.
template <uint32_t kMode>
__global__ __launch_bounds__(256, 3)
void k_fitq_moe_w2_t46_pf_p30(const int8_t* __restrict__ mid_a8,
                              const float* __restrict__ mid_amax,
                              const int32_t* __restrict__ mid_suma,
                              const int32_t* __restrict__ off_i32,
                              const uint32_t* __restrict__ w2_slab,
                              const FitqExpertDesc* __restrict__ descs,
                              const uint16_t* __restrict__ w2_srow_f16,
                              const uint32_t* __restrict__ w2_osigns_u32,
                              uint16_t* __restrict__ y_pair_out,
                              const uint32_t* __restrict__ num_tiles_u32,
                              const uint32_t* __restrict__ tile_desc_u32,
                              uint32_t H,
                              uint32_t I,
                              uint32_t rot_out) {
    static_assert(kMode >= 1u && kMode <= 3u, "kMode must be 1 (t4), 2 (t6) or 3 (t4 / t6)");
    constexpr uint32_t BM = kP30Bm;
    constexpr uint32_t BN = 128u;

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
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
    if constexpr (kMode == 1u) {
        if (ct != 4u) return;
    } else if constexpr (kMode == 2u) {
        if (ct != 6u) return;
    } else {
        if (ct != 4u && ct != 6u) return;
    }

    const uint32_t rows   = min(BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        alignas(16) int8_t x[2][kP30Bm][kP30XStride]; // 10 KiB
        float epi[16][BN];                            // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const int32_t kC256 = (ct == 4u) ? FitqTraits<4>::kC256 : FitqTraits<6>::kC256;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                    {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;
    if constexpr (kMode == 1u) {
        fitq_p30_w2_kloop<4>(mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
    } else if constexpr (kMode == 2u) {
        fitq_p30_w2_kloop<6>(mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        if (ct == 4u) {
            fitq_p30_w2_kloop<4>(mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
        } else {
            fitq_p30_w2_kloop<6>(mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
        }
    }

    const uint16_t* sr_e    = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t  col_g   = row_w + l_idx;
    const float     sr_val  = __half2float(__ushort_as_half(sr_e[col_g]));
    const uint32_t  os_stride = (H + 31u) >> 5;
    const uint32_t* os_e    = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
    const bool      vec_store = ((reinterpret_cast<uintptr_t>(y_pair_out) & 7u) == 0u);

    lds_barrier(); // `sh.epi` aliases `sh.x`
    #pragma unroll
    for (uint32_t strip = 0u; strip < 4u; ++strip) {
        if (strip * 16u >= rows) break; // block-uniform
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
            const uint32_t r_sub    = k_half * 8u + j;
            const float    centered = 256.0f * static_cast<float>(acc[strip][j]) - tb_r[j];
            sh.epi[r_sub][c_loc]    = centered * ts_r[j] * sr_val;
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_pair_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    float v = sh.epi[r_sub][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                    o[i] = static_cast<uint32_t>(f2bf_rne(v));
                }
                if (vec_store) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) dst[i] = static_cast<uint16_t>(o[i]);
                }
            }
        }
        if ((strip + 1u) * 16u < rows) lds_barrier(); // block-uniform
    }
}

// ----------------------------------------------------------------------------
// 6d. Plain8 `rot_out == 1` dense prefill GEMM (trunk GDN / GQA projections).
// ----------------------------------------------------------------------------
// 1 x 8 wave layout (wave w owns output columns [n0 + 16w, +16)), BM in {64, 128} (`M_TILES` = 4 / 8 M-tiles per wave),
// BN = 128, BK = 64. Main loop = the Plain8 branch of `k_fitq_dense_a8_wmma_1x8_p24` (2-chunk-deep A register ring
// `x_a` / `x_b` feeding double-buffered LDS A tiles, 4-slot B register ring `b0..b3` with the identical K permutation on A
// and B, a 1-ahead LDS A-fragment stream inside the M-tile loop, zero weight LDS), generalized over BM. The epilogue
// writes straight from the accumulator registers (rot_out == 1: no Hadamard, no out-signs, no `epi` LDS staging and no
// epilogue barriers); each `(ms, j)` store is 16 lanes x consecutive columns (32 B BF16 / 64 B F32 runs).
// LDS: BM = 128: 20,480 + 1,024 B; BM = 64: 10,240 + 512 B. VGPRs (analytic): BM = 128 ~ 64 acc + 16 B ring + 16 A ring +
// ~25 ~= 121 (`(256, 2)`), BM = 64 ~ 32 + 16 + 8 + ~25 ~= 81 (`(256, 3)`).
template <uint32_t BM>
__global__ __launch_bounds__(256, (BM == 128u) ? 2 : 3)
void k_fitq_dense_p8_pf_p30(const int8_t* __restrict__ a_i8,
                            const float* __restrict__ amax_f32,
                            const int32_t* __restrict__ sum_a_i32,
                            const uint8_t* __restrict__ w_u8,
                            const uint16_t* __restrict__ s_row_f16,
                            void* __restrict__ y_out,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            bool out_is_f32,
                            uint32_t ld_out,
                            uint32_t swizzle_gm) {
    static_assert(BM == 64u || BM == 128u, "P30 dense BM must be 64 or 128");
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t BK        = 64u;
    constexpr uint32_t BK_STRIDE = BK + 16u;
    constexpr uint32_t M_TILES   = BM / 16u;
    constexpr uint32_t kVecs     = (BM * BK) / (16u * 256u); // uint4 A vectors per thread per chunk: 2 / 1
    constexpr int32_t  kC256     = 128 * 256;

    const uint32_t nbk = (N + BN - 1u) / BN;
    const uint32_t mbk = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    if (pid >= nbk * mbk) return; // `avoid_2048_wave_stall` padding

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

    struct MainLds {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
    };
    __shared__ MainLds sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows     = min(BM, M - m0);
    const float    eff_unit = 1.0f; // Plain8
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
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t row_w = n0 + wave * 16u;

    auto prefetch_x_regs = [&](uint32_t k_off, uint4 (&out_regs)[kVecs]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecs; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 (&in_regs)[kVecs]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecs; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };
    // Lane (`l_idx`, `k_half`) owns weight row `row_w + l_idx` and, for half-chunk `q`, the 16 contiguous K bytes
    // `[k_off + k_half*32 + q*16, +16)`; WMMA step `ks = 2q + sub` consumes K bytes `[(k_half << 5) + ks*8, +8)` for BOTH
    // A (LDS) and B (regs) => the same int32 sum as the unpermuted order.
    auto load_b_p8_half = [&](uint32_t k_off, uint32_t q) -> uint4 {
        const uint32_t col_k = k_off + (k_half << 5) + q * 16u;
        const uint32_t row_g = row_w + l_idx;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row_g < N && col_k < K) {
            val = *reinterpret_cast<const uint4*>(w_u8 + static_cast<uint64_t>(row_g) * K + col_k);
        }
        return val;
    };

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;

    uint4 x_a[kVecs];
    uint4 x_b[kVecs];
    #pragma unroll
    for (uint32_t i = 0u; i < kVecs; ++i) {
        x_a[i] = make_uint4(0u, 0u, 0u, 0u);
        x_b[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    prefetch_x_regs(0u, x_a);
    if (num_k_chunks > 1u) prefetch_x_regs(BK, x_b);

    uint4 b0 = load_b_p8_half(0u, 0u);
    uint4 b1 = load_b_p8_half(0u, 1u);
    uint4 b2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b3 = make_uint4(0u, 0u, 0u, 0u);
    if (num_k_chunks > 1u) {
        b2 = load_b_p8_half(BK, 0u);
        b3 = load_b_p8_half(BK, 1u);
    }

    store_x_regs(0u, x_a);
    lds_barrier(); // also publishes `s_tok_*`
    if (num_k_chunks > 2u) prefetch_x_regs(2u * BK, x_a);

    auto run_half = [&](uint32_t buf_idx, uint32_t q, const uint4& bq) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t ks      = q * 2u + sub;
            const uint32_t k_a_off = (k_half << 5) + ks * 8u;
            const uint2    b_frag  = (sub == 0u) ? make_uint2(bq.x, bq.y) : make_uint2(bq.z, bq.w);
            uint2 a_cur = *reinterpret_cast<const uint2*>(&sh.x[buf_idx][l_idx][k_a_off]);
            #pragma unroll
            for (uint32_t ms = 0u; ms + 1u < M_TILES; ++ms) {
                const uint2 a_nxt = *reinterpret_cast<const uint2*>(&sh.x[buf_idx][(ms + 1u) * 16u + l_idx][k_a_off]);
                acc[ms] = fitq_wmma_i32_iu8(a_cur, b_frag, acc[ms]);
                a_cur = a_nxt;
            }
            acc[M_TILES - 1u] = fitq_wmma_i32_iu8(a_cur, b_frag, acc[M_TILES - 1u]);
        }
    };

    for (uint32_t kc = 0u; kc < num_k_chunks; kc += 2u) {
        // Phase 0: even chunk `kc` from `sh.x[0]`.
        const uint32_t k_base0 = kc * BK;
        run_half(0u, 0u, b0);
        if (kc + 2u < num_k_chunks) b0 = load_b_p8_half(k_base0 + 2u * BK, 0u);
        run_half(0u, 1u, b1);
        if (kc + 2u < num_k_chunks) b1 = load_b_p8_half(k_base0 + 2u * BK, 1u);

        if (kc + 1u < num_k_chunks) {
            // `sh.x[1]` was last read in phase 1 of the previous iteration (all waves passed its closing barrier).
            store_x_regs(1u, x_b);
            if (kc + 3u < num_k_chunks) prefetch_x_regs((kc + 3u) * BK, x_b);
            lds_barrier();

            // Phase 1: odd chunk `kc + 1` from `sh.x[1]`.
            const uint32_t k_base1 = (kc + 1u) * BK;
            run_half(1u, 0u, b2);
            if (kc + 3u < num_k_chunks) b2 = load_b_p8_half(k_base1 + 2u * BK, 0u);
            run_half(1u, 1u, b3);
            if (kc + 3u < num_k_chunks) b3 = load_b_p8_half(k_base1 + 2u * BK, 1u);

            if (kc + 2u < num_k_chunks) {
                store_x_regs(0u, x_a);
                if (kc + 4u < num_k_chunks) prefetch_x_regs((kc + 4u) * BK, x_a);
                lds_barrier();
            }
        }
    }

    // Register-direct epilogue (rot_out == 1): the verbatim `centered * scale * s_row` expression of the LDS-staged
    // kernels, then F32 or BF16-RNE. `s_tok_*` were published by the first barrier and are never rewritten.
    const uint32_t col_g  = row_w + l_idx;
    const bool     col_ok = col_g < N;
    const float    sr_val = col_ok ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_loc = ms * 16u + k_half * 8u + j;
            if (col_ok && r_loc < rows) {
                const float    centered = 256.0f * static_cast<float>(acc[ms][j]) - s_tok_bias[r_loc];
                const float    v        = centered * s_tok_scale[r_loc] * sr_val;
                const uint64_t o        = static_cast<uint64_t>(m0 + r_loc) * ld_out + col_g;
                if (out_is_f32) {
                    static_cast<float*>(y_out)[o] = v;
                } else {
                    static_cast<uint16_t*>(y_out)[o] = f2bf_rne(v);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6e. Host gates / counters.
// ----------------------------------------------------------------------------
std::atomic<int>      g_fitq_moe_pf_p30_override{-1};
std::atomic<int>      g_fitq_moe_pf_p30_q256_override{-1};
std::atomic<int>      g_fitq_p8_pf_p30_override{-1};
std::atomic<int>      g_fitq_p8_pf_p30_bm_override{0};
std::atomic<uint64_t> g_fitq_p30_w13_launches{0u};
std::atomic<uint64_t> g_fitq_p30_w13_q256_launches{0u};
std::atomic<uint64_t> g_fitq_p30_w2_launches{0u};
std::atomic<uint64_t> g_fitq_p30_p8_launches{0u};
std::atomic<uint64_t> g_fitq_p30_p8_bm64_launches{0u};

// `MAGNETO_FITQ_MOE_PF_P30` kernel mode for a validated t4/t6 `code_mask` subset: 1 = t4 only, 2 = t6 only, 3 = both.
uint32_t fitq_p30_moe_mode(uint32_t code_mask) noexcept {
    const uint32_t m = code_mask & 0x7Fu;
    if (m == 0x10u) return 1u;
    if (m == 0x40u) return 2u;
    return 3u;
}

} // namespace

bool fitq_moe_pf_p30_enabled() noexcept {
    const int ov = g_fitq_moe_pf_p30_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_PF_P30");
        return v != nullptr && v[0] != '\0' && v[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return env_on;
}

bool fitq_moe_pf_p30_q256_enabled() noexcept {
    const int ov = g_fitq_moe_pf_p30_q256_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_PF_P30_Q256");
        return v != nullptr && v[0] != '\0' && v[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return env_on;
}

bool fitq_p8_pf_p30_enabled() noexcept {
    const int ov = g_fitq_p8_pf_p30_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_P8_PF_P30");
        return v != nullptr && v[0] != '\0' && v[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return env_on;
}

void fitq_set_moe_pf_p30_override_for_test(int mode) {
    g_fitq_moe_pf_p30_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_moe_pf_p30_q256_override_for_test(int mode) {
    g_fitq_moe_pf_p30_q256_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_p8_pf_p30_override_for_test(int mode) {
    g_fitq_p8_pf_p30_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_p8_pf_p30_bm_override_for_test(int bm) {
    g_fitq_p8_pf_p30_bm_override.store(bm, std::memory_order_relaxed);
}

FitqP30Counters fitq_p30_counters() noexcept {
    FitqP30Counters c{};
    c.w13      = g_fitq_p30_w13_launches.load(std::memory_order_relaxed);
    c.w13_q256 = g_fitq_p30_w13_q256_launches.load(std::memory_order_relaxed);
    c.w2       = g_fitq_p30_w2_launches.load(std::memory_order_relaxed);
    c.p8       = g_fitq_p30_p8_launches.load(std::memory_order_relaxed);
    c.p8_bm64  = g_fitq_p30_p8_bm64_launches.load(std::memory_order_relaxed);
    return c;
}

void fitq_reset_p30_counters_for_test() noexcept {
    g_fitq_p30_w13_launches.store(0u, std::memory_order_relaxed);
    g_fitq_p30_w13_q256_launches.store(0u, std::memory_order_relaxed);
    g_fitq_p30_w2_launches.store(0u, std::memory_order_relaxed);
    g_fitq_p30_p8_launches.store(0u, std::memory_order_relaxed);
    g_fitq_p30_p8_bm64_launches.store(0u, std::memory_order_relaxed);
}

// ONE predicate for `w13` AND `w2`. Besides the t4/t6 subset it requires exactly the conditions under which the existing
// tiled `w13` launcher builds the BM = 64 tile list (`max_rows > 16`, `fitq_moe_w13_uses_bm64`, NOT `uses_bm128`); all of
// them are independent of `code_mask`, so `tile_ws` holds the identical BM = 64 list after ANY `w13` launcher of a layer
// that reaches here => `reuse_tiles` stays valid for every P30 / non-P30 `w13` x `w2` combination.
bool fitq_moe_pf_p30_eligible(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert) noexcept {
    const uint32_t m = p.code_mask & 0x7Fu;
    return fitq_moe_pf_p30_enabled() && total_pairs != 0u && p.num_experts != 0u && p.num_experts <= 65536u &&
           p.topk != 0u && max_rows_per_expert > 16u && m != 0u && (m & ~0x50u) == 0u && p.hidden_size >= 128u &&
           p.inter_size >= 128u && ((p.hidden_size | p.inter_size) & 127u) == 0u && p.rot_out >= 1u &&
           p.rot_out <= 128u && fitq_moe_w13_uses_bm64(p, total_pairs) &&
           !fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert);
}

bool fitq_p8_pf_p30_eligible(const FitqDenseParams& p) noexcept {
    return fitq_p8_pf_p30_enabled() && p.kind == FitqStorageKind::Plain8 && p.rot_out == 1u && p.M >= 64u &&
           p.N >= 128u && p.K >= 64u && (p.K & 63u) == 0u && (p.y_out2 == nullptr || p.split_n == 0u);
}

void launch_fitq_moe_w13_t46_pf_p30(void* stream,
                                    const void* a_i8,
                                    const void* amax_f32,
                                    const void* suma_i32,
                                    const void* expert_wts_f32,
                                    const void* sorted_src_pair_i32,
                                    void* a_sorted_i8,
                                    void* amax_sorted_f32,
                                    void* suma_sorted_i32,
                                    void* wts_sorted_f32,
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
                                    const FitqMoeParams& p,
                                    const void* active_pairs_i32,
                                    const FitqBf16SharedArgs* shared) {
    const bool p30 = sorted_src_pair_i32 != nullptr && active_pairs_i32 == nullptr && tile_ws != nullptr &&
                     off_i32 != nullptr && fitq_moe_pf_p30_eligible(p, total_pairs, max_rows_per_expert) &&
                     (p.rot_out <= 1u || w13_osigns_u32 != nullptr);
    if (!p30) {
        launch_fitq_moe_w13_het_a8_wmma_tiled_gather(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32,
                                                     a_sorted_i8, amax_sorted_f32, suma_sorted_i32, wts_sorted_f32,
                                                     off_i32, w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32,
                                                     w2_sign_in_u32, w2_rot_in, tile_ws, mid_bf16_tmp, mid_a8_out,
                                                     mid_amax_out, mid_suma_out, total_pairs, max_rows_per_expert, p,
                                                     active_pairs_i32, shared);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t* num_tiles_u32 = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    // Byte-identical to the BM = 64 list of the existing tiled `w13` (same kernel, same `off_i32`, same BM).
    hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                       static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32, p.num_experts, kP30Bm);
    const uint32_t max_tiles = std::min(total_pairs, (total_pairs + kP30Bm - 1u) / kP30Bm + p.num_experts);
    const uint32_t mode      = fitq_p30_moe_mode(p.code_mask);
    const bool     q256      = fitq_moe_pf_p30_q256_enabled() && p.inter_size == 256u && w2_rot_in == 256u &&
                               w2_sign_in_u32 != nullptr && mid_a8_out != nullptr && mid_amax_out != nullptr &&
                               mid_suma_out != nullptr;

    auto run = [&]<uint32_t kNT, uint32_t kMode>() {
        const uint32_t gx = p.inter_size / (128u * kNT);
        const uint32_t gy = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 16u); // 16 waves / block
        // Fused-quant instantiation: `mid_bf16_tmp` is not needed downstream => not written (nullptr).
        uint16_t* mid_bf16 = (kNT == 1u) ? static_cast<uint16_t*>(mid_bf16_tmp) : nullptr;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_t46_pf_p30<kNT, kMode>),
                           dim3(gx, gy), dim3(512), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(suma_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const int32_t*>(sorted_src_pair_i32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32),
                           mid_bf16,
                           static_cast<int8_t*>(mid_a8_out),
                           static_cast<float*>(mid_amax_out),
                           static_cast<int32_t*>(mid_suma_out),
                           static_cast<const uint32_t*>(num_tiles_u32),
                           static_cast<const uint32_t*>(tile_desc_u32),
                           p.hidden_size, p.inter_size, p.rot_out, p.gate_cap, p.up_cap,
                           static_cast<uint32_t>(p.activation), p.topk);
    };
    auto run_nt = [&]<uint32_t kNT>() {
        switch (mode) {
            case 1u:  run.template operator()<kNT, 1u>(); break;
            case 2u:  run.template operator()<kNT, 2u>(); break;
            default:  run.template operator()<kNT, 3u>(); break;
        }
    };
    g_fitq_p30_w13_launches.fetch_add(1u, std::memory_order_relaxed);
    if (q256) {
        g_fitq_p30_w13_q256_launches.fetch_add(1u, std::memory_order_relaxed);
        run_nt.template operator()<2u>();
    } else {
        run_nt.template operator()<1u>();
    }

    // Same tail as the existing BM = 64 gather path: standalone shared gate_up (only if the caller asked for it), then the
    // per-expert `R_in` + A8 quantizer unless the fused-Q256 epilogue already produced `mid_a8` / `mid_amax` / `mid_suma`.
    if (fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size)) {
        fitq_launch_bf16_shared_gate_up_standalone(s, *shared, p.num_rows, p.hidden_size);
    }
    if (!q256) {
        launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32, /*is_grouped_off=*/true, p.num_experts,
                                           w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs,
                                           p.inter_size, w2_rot_in);
    }
}

void launch_fitq_moe_w2_t46_pf_p30(void* stream,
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
    const bool p30 = tile_ws != nullptr && off_i32 != nullptr && y_pair_bf16_out != nullptr &&
                     fitq_moe_pf_p30_eligible(p, total_pairs, max_rows_per_expert) &&
                     (p.rot_out <= 1u || w2_osigns_u32 != nullptr);
    if (!p30) {
        launch_fitq_moe_w2_het_a8_wmma_tiled(stream, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32, w2_descs_dev,
                                             w2_srow_f16, w2_osigns_u32, tile_ws, y_pair_bf16_out, total_pairs,
                                             max_rows_per_expert, p);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t* num_tiles_u32 = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    // Eligibility implies the preceding `w13` (P30 or not) left the BM = 64 list in `tile_ws` (see the predicate), which
    // is exactly the existing BM = 64 `w2` reuse condition (`reuse_ok && fitq_moe_w13_uses_bm64`).
    if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
        hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(off_i32), tile_desc_u32, num_tiles_u32, p.num_experts, kP30Bm);
    }
    const uint32_t max_tiles = std::min(total_pairs, (total_pairs + kP30Bm - 1u) / kP30Bm + p.num_experts);
    const uint32_t gx        = p.hidden_size / 128u;
    const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
    auto run = [&]<uint32_t kMode>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_t46_pf_p30<kMode>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           static_cast<uint16_t*>(y_pair_bf16_out),
                           static_cast<const uint32_t*>(num_tiles_u32),
                           static_cast<const uint32_t*>(tile_desc_u32),
                           p.hidden_size, p.inter_size, p.rot_out);
    };
    g_fitq_p30_w2_launches.fetch_add(1u, std::memory_order_relaxed);
    switch (fitq_p30_moe_mode(p.code_mask)) {
        case 1u:  run.template operator()<1u>(); break;
        case 2u:  run.template operator()<2u>(); break;
        default:  run.template operator()<3u>(); break;
    }
}

void launch_fitq_dense_p8_r128_pf_p30(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* w_payload,
                                      const void* s_row_f16,
                                      const void* out_signs_u32,
                                      void* y_out,
                                      const FitqDenseParams& p,
                                      void* splitk_ws) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    if (!fitq_p8_pf_p30_eligible(p)) {
        launch_fitq_dense_a8_wmma(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p,
                                  splitk_ws);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t nbk    = (p.N + 127u) / 128u;
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    const int      bm_ov  = g_fitq_p8_pf_p30_bm_override.load(std::memory_order_relaxed);
    uint32_t bm = 0u;
    if (bm_ov == 64 || bm_ov == 128) {
        bm = static_cast<uint32_t>(bm_ov);
    } else {
        // BM = 128 halves the weight re-reads but only pays off while the grid still fills the GPU (>= ~2 WGs / CU).
        bm = (static_cast<uint64_t>(nbk) * ((p.M + 127u) / 128u) >= kP30P8Bm128MinBlocks) ? 128u : 64u;
    }
    auto run = [&]<uint32_t BM>() {
        const uint32_t mbk    = (p.M + BM - 1u) / BM;
        const uint32_t total  = nbk * mbk;
        const uint32_t grid_x = avoid_2048_wave_stall(total, 1u, 256u);
        const uint32_t swz_gm = fitq_pf_1x8_swizzle_gm(mbk, nbk);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_p8_pf_p30<BM>),
                           dim3(grid_x, 1u), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const uint8_t*>(w_payload),
                           static_cast<const uint16_t*>(s_row_f16),
                           y_out,
                           p.M, p.N, p.K, p.out_is_f32, ld_out, swz_gm);
    };
    g_fitq_p30_p8_launches.fetch_add(1u, std::memory_order_relaxed);
    if (bm == 64u) {
        g_fitq_p30_p8_bm64_launches.fetch_add(1u, std::memory_order_relaxed);
        run.template operator()<64u>();
    } else {
        run.template operator()<128u>();
    }
}

// ============================================================================
// 7. Phase 30 Wave 2 MoE (`fitq_p30w2_moe.hpp`): fused-q256 BM16 decode `w13`, unified t4 / t6 BM64 prefill, atomic `w2`.
// ============================================================================
// Gates / overrides / counters / the BF16 shared-down seed kernel live in `moe_fitq.hip`; everything here reuses the
// anonymous-namespace BM16 / BM64 MoE helpers of this TU (unchanged K-loop bodies and float epilogue expressions).
namespace {

using detail::FitqP30W2Event;

constexpr uint32_t kP30W2DecI      = 256u; // decode `w13` intermediate size (TP = 2) == `w2_rot_in`
constexpr uint32_t kP30W2DecEpiRows = 8u;  // WMMA epilogue strip rows (2 strips cover BM = 16)

// t4 AND t6 experts present (the only `code_mask` for which the P17 t4 / t6 split issues 2+ launches of the same stage).
inline bool fitq_p30w2_t46_both(uint32_t code_mask) noexcept {
    return (code_mask & 0x50u) == 0x50u;
}

// ----------------------------------------------------------------------------
// 7a. 512-thread BF16 shared `gate_up` co-dispatch: two independent 256-thread halves, half `h` of shared block `b` owns
// output rows `4b + 2h` and `4b + 2h + 1` and runs the exact `fitq_wmma_bf16_shared_gate_up_2row` math for them
// (`bf_dot8` -> `wave32_sum` per wave, ascending wave sum w = 0..7, IEEE-strict sigmoid / silu, `f2bf_rne`) =>
// 0-bit-diff vs `k_shared_gate_up_x`. ONE `lds_barrier()`, reached by all 512 threads (the only early exit is
// block-uniform and precedes it); a half past the last row computes on zeros and writes nothing.
// ----------------------------------------------------------------------------
// `a` by value (like the field-wise P24 helper): never takes the address of the by-value kernel argument (PRIV = 0).
__device__ __forceinline__ void fitq_p30w2_bf16_shared_gate_up_4row(const FitqWmmaSharedGateUpArgs a,
                                                                     uint32_t hidden,
                                                                     uint32_t sh_blk,
                                                                     float* __restrict__ s_part) {
    constexpr uint32_t kWaves    = 8u;
    constexpr uint32_t kHalfPart = 16u * 2u * 2u * kWaves; // 512 floats (2 KiB) per half
    const uint32_t inter      = a.Is;
    const uint32_t rows_total = inter + 1u;
    if (sh_blk * 4u >= rows_total) return; // block-uniform, before the barrier
    const uint32_t tid    = threadIdx.x;
    const uint32_t half   = tid >> 8;
    const uint32_t ltid   = tid & 255u;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = ltid >> 5;
    const uint32_t r0     = sh_blk * 4u + half * 2u;
    const bool     valid  = r0 < rows_total;
    const uint32_t c      = ltid * 8u;
    const bool     active = valid && (c < hidden);
    const bool     has_r1 = valid && ((r0 + 1u) < rows_total);
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    float* __restrict__ sp = s_part + half * kHalfPart;

    uint4 wg0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        const uint16_t* g0p = (r0 < inter) ? (a.gw + static_cast<uint64_t>(r0) * hidden + c) : (a.ginp + c);
        wg0 = *reinterpret_cast<const uint4*>(g0p);
        if (r0 < inter) wu0 = *reinterpret_cast<const uint4*>(a.uw + static_cast<uint64_t>(r0) * hidden + c);
        if (has_r1) {
            const uint16_t* g1p = (r1 < inter) ? (a.gw + static_cast<uint64_t>(r1) * hidden + c) : (a.ginp + c);
            wg1 = *reinterpret_cast<const uint4*>(g1p);
            if (r1 < inter) wu1 = *reinterpret_cast<const uint4*>(a.uw + static_cast<uint64_t>(r1) * hidden + c);
        }
    }

    for (uint32_t t = 0u; t < a.T; ++t) {
        const uint4 xv = active ? *reinterpret_cast<const uint4*>(a.x + static_cast<uint64_t>(t) * hidden + c)
                                : make_uint4(0u, 0u, 0u, 0u);
        const float g0 = wave32_sum(bf_dot8(wg0, xv));
        const float u0 = wave32_sum(bf_dot8(wu0, xv));
        const float g1 = wave32_sum(bf_dot8(wg1, xv));
        const float u1 = wave32_sum(bf_dot8(wu1, xv));
        if (lane == 0u && valid) {
            sp[((t * 2u + 0u) * 2u + 0u) * kWaves + wave] = g0;
            sp[((t * 2u + 0u) * 2u + 1u) * kWaves + wave] = u0;
            sp[((t * 2u + 1u) * 2u + 0u) * kWaves + wave] = g1;
            sp[((t * 2u + 1u) * 2u + 1u) * kWaves + wave] = u1;
        }
    }
    lds_barrier();
    if (valid && ltid < a.T * 2u) {
        const uint32_t tt = ltid >> 1;
        const uint32_t q  = ltid & 1u;
        if (q == 0u || has_r1) {
            const uint32_t r   = r0 + q;
            const float*   spg = &sp[((tt * 2u + q) * 2u + 0u) * kWaves];
            float          g   = spg[0];
            #pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) g += spg[w];
            if (r == inter) {
                a.sg[tt] = fitq_wmma_sh_sigmoid_f32(g);
            } else {
                const float* spu = &sp[((tt * 2u + q) * 2u + 1u) * kWaves];
                float        u   = spu[0];
                #pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                a.mid[static_cast<uint64_t>(tt) * inter + r] = f2bf_rne(fitq_wmma_sh_silu_f32(g) * u);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7b. `MAGNETO_FITQ_MOE_DEC_W13_P30W2`: BM16 decode `w13` (I == 256, w2_rot_in == 256), 512 threads = 16 waves, wave `w`
// owns gate rows [16w, 16w + 16) AND up rows [256 + 16w, +16) of the tile's expert => the block holds the whole 256-col
// row, so the SwiGLU + WHT-256 + A8 quantize epilogue (`fitq_bm16_w13_q256_epilogue_wave`) runs in-block.
//   - SIMT path (`rows <= simt_max_rows`, block-uniform): stage ONLY the `rows` gathered A rows (one barrier), per-wave
//     `fitq_simt_w13_kloop` (2 tile streams, 4-deep register ring, `v_dot4` over the real rows => no 16-row padding),
//     k-half shuffle combine, `rows x 256` fp32 to LDS, waves `0..rows-1` run the q256 epilogue.
//   - WMMA path: per-wave `fitq_wmma_bm16_w13_kloop` (`kOpt`: 3-deep weight ring; tid < 128 stage the gathered A tile),
//     then 2 strips of 8 rows through `epi.{g,u}[8][256]` (16 KiB), waves 0..7 run the q256 epilogue.
// Every float expression is copied verbatim from `k_fitq_moe_w13_het_a8_wmma_bm16_tiled` (+ the P25 q256 epilogue, itself
// 0-bit-diff vs `k_fitq_rotate_quant_a8_expert_fast256`). `kShared`: blocks `blockIdx.y >= sh_args.routed_gy_limit` run
// the 7a BF16 shared `gate_up` (4 rows / block). LDS: max(x 4.5 KiB, epi 16 KiB, SIMT 17 KiB, shared 4 KiB) + 192 B.
// VGPRs (analytic, MUST be confirmed on gfx1201): WMMA ~ 16 acc + 12 ring + 2 x-stage + 16 ts/tb + ~30 misc ~= 76;
// SIMT `kRows = 4` ~ 16 ring + 8 acc + ~30 ~= 54; q256 epilogue ~ 8 v + 8 q + ~20. `__launch_bounds__(512, 1)`.
// ----------------------------------------------------------------------------
struct FitqP30W2DecSimtLds {
    alignas(16) int8_t a[kFitqSimtMaxRows][kFitqSimtKCapW13]; // 9 KiB
    float g[kFitqSimtMaxRows][kP30W2DecI];                    // 4 KiB
    float u[kFitqSimtMaxRows][kP30W2DecI];                    // 4 KiB
};

union FitqP30W2DecLds {
    alignas(16) int8_t x[2][16][144]; // WMMA A double buffer (4.5 KiB)
    struct {
        float g[kP30W2DecEpiRows][kP30W2DecI];
        float u[kP30W2DecEpiRows][kP30W2DecI];
    } epi;                            // 16 KiB
    FitqP30W2DecSimtLds simt;         // 17 KiB
    float sh_part[2u * 16u * 2u * 2u * 8u]; // 4 KiB: 7a shared co-dispatch (2 halves)
};
static_assert(sizeof(FitqP30W2DecLds) <= 18u * 1024u, "P30W2 decode w13 LDS union must stay <= 18 KiB");

template <uint32_t kRows, uint32_t D, int kCT>
__device__ __forceinline__ void fitq_p30w2_dec_simt_tile(const int8_t* __restrict__ a_i8,
                                                         const float* __restrict__ amax_f32,
                                                         const int32_t* __restrict__ suma_i32,
                                                         const float* __restrict__ wts_f32,
                                                         const int32_t* __restrict__ src_pair_i32,
                                                         const uint32_t* __restrict__ exp_st,
                                                         const uint16_t* __restrict__ sr_e,
                                                         const uint32_t* __restrict__ os_e,
                                                         const uint32_t* __restrict__ sin_e,
                                                         uint16_t* __restrict__ mid_bf16_out,
                                                         int8_t* __restrict__ mid_a8_out,
                                                         float* __restrict__ mid_amax_out,
                                                         int32_t* __restrict__ mid_suma_out,
                                                         FitqP30W2DecSimtLds& sh,
                                                         uint32_t ct,
                                                         float unit,
                                                         uint32_t p0,
                                                         uint32_t rows,
                                                         uint32_t H,
                                                         uint32_t rot_out,
                                                         float gate_cap,
                                                         float up_cap,
                                                         uint32_t act,
                                                         uint32_t topk,
                                                         bool bf16_vec) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..15
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = wave * 16u; // gate rows [row_w, +16), up rows [256 + row_w, +16)

    // `fitq_simt_stage_a` strides by 256 threads: the first half stages, the second half only joins the barrier.
    if (tid < 256u) {
        fitq_simt_stage_a<true>(&sh.a[0][0], kFitqSimtKCapW13, a_i8, p0, rows, H, tid, src_pair_i32, topk);
    }
    lds_barrier();

    int32_t g[kRows];
    int32_t u[kRows];
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) { g[r] = 0; u[r] = 0; }
    const int8_t* sh_a = &sh.a[0][0];
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_simt_w13_kloop<(kCT >= 0 ? kCT : 0), D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<0, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<1, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<2, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<3, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            case 4u:
                if constexpr (kCT != -2) fitq_simt_w13_kloop<4, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            case 5u:
                if constexpr (kCT != -3) fitq_simt_w13_kloop<5, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            case 6u:
                if constexpr (kCT != -2) fitq_simt_w13_kloop<6, D, kRows>(sh_a, exp_st, H, kP30W2DecI, row_w, lane, k_half, rows, g, u);
                break;
            default: break;
        }
    }

    // Combine the two K halves (lane l and l + 16): wrapping int32 add == the WMMA's exact int32 accumulation.
    #pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        g[r] += __shfl_xor(g[r], 16);
        u[r] += __shfl_xor(u[r], 16);
    }

    const int32_t  kC256  = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    const uint32_t c_loc  = row_w + l_idx;
    const float    sg_val = __half2float(__ushort_as_half(sr_e[c_loc]));
    const float    su_val = __half2float(__ushort_as_half(sr_e[kP30W2DecI + c_loc]));
    if (k_half == 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (kRows < kFitqSimtMaxRows || r < rows) {
                const uint32_t sp = static_cast<uint32_t>(src_pair_i32[p0 + r]);
                const uint32_t ia = (topk == 8u) ? (sp >> 3) : (sp / topk);
                const float    ts = (amax_f32[ia] / 127.0f) * unit * (1.0f / 256.0f);
                const float    tb = static_cast<float>(kC256) * static_cast<float>(suma_i32[ia]);
                sh.g[r][c_loc] = (256.0f * static_cast<float>(g[r]) - tb) * ts * sg_val;
                sh.u[r][c_loc] = (256.0f * static_cast<float>(u[r]) - tb) * ts * su_val;
            }
        }
    }
    lds_barrier();

    // `rows <= kRows <= 4` => only waves 0..rows-1 own a row (wave-uniform, no barrier inside).
    if (wave < kRows && (kRows < kFitqSimtMaxRows || wave < rows)) {
        const uint32_t iw = static_cast<uint32_t>(src_pair_i32[p0 + wave]);
        fitq_bm16_w13_q256_epilogue_wave(sh.g[wave], sh.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out, mid_amax_out,
                                         mid_suma_out, p0 + wave, lane, rot_out, wts_f32[iw], gate_cap, up_cap, act,
                                         bf16_vec);
    }
}

// `a_i8` / `amax_f32` / `suma_i32`: UNSORTED per-token `[T, H]` / `[T]` / `[T]`; `wts_f32`: per-pair `[T * topk]`; sorted row
// `p` resolves `sp = src_pair_i32[p]`, token `sp / topk` (P25 `kGather` semantics, bit-identical to `k_fitq_moe_gather_a8`).
template <int kCT, bool kShared>
__global__ __launch_bounds__(512, 1)
void k_fitq_moe_w13_dec_q256_p30w2(const int8_t* __restrict__ a_i8,
                                   const float* __restrict__ amax_f32,
                                   const int32_t* __restrict__ suma_i32,
                                   const float* __restrict__ wts_f32,
                                   const int32_t* __restrict__ src_pair_i32,
                                   const int32_t* __restrict__ off_i32,
                                   const uint32_t* __restrict__ w13_slab,
                                   const FitqExpertDesc* __restrict__ descs,
                                   const uint16_t* __restrict__ w13_srow_f16,
                                   const uint32_t* __restrict__ w13_osigns_u32,
                                   const uint32_t* __restrict__ w2_sign_in_u32,
                                   uint16_t* __restrict__ mid_bf16_out,
                                   int8_t* __restrict__ mid_a8_out,
                                   float* __restrict__ mid_amax_out,
                                   int32_t* __restrict__ mid_suma_out,
                                   const uint32_t* __restrict__ num_tiles_u32,
                                   const uint32_t* __restrict__ tile_desc_u32,
                                   uint32_t H,
                                   uint32_t rot_out,
                                   float gate_cap,
                                   float up_cap,
                                   uint32_t act,
                                   uint32_t simt_max_rows,
                                   uint32_t topk,
                                   FitqWmmaSharedGateUpArgs sh_args) {
    constexpr uint32_t BM = 16u;
    constexpr uint32_t kI = kP30W2DecI;

    __shared__ FitqP30W2DecLds sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) { // block-uniform
            fitq_p30w2_bf16_shared_gate_up_4row(sh_args, H, blockIdx.y - sh_args.routed_gy_limit, sh.sh_part);
            return;
        }
    } else {
        (void)sh_args;
    }

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;
    // Block-uniform code-type early exit (before any LDS write / barrier), P17 / P23 `kCT` semantics.
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else if constexpr (kCT == -2) {
        if (ct == 4u || ct == 6u) return;
    } else if constexpr (kCT == -3) {
        if (ct != 4u && ct != 6u) return;
    }

    const uint32_t rows   = min(BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..15
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint16_t* sr_e   = w13_srow_f16 + static_cast<uint64_t>(e) * (2u * kI);
    const uint32_t* os_e   = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * ((2u * kI) >> 5)) : nullptr;
    const uint32_t* sin_e  = w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
    const bool bf16_vec    = (mid_bf16_out != nullptr) && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 15u) == 0u);

    // Block-uniform low-row SIMT path (zero 16-row WMMA padding).
    if (fitq_bm16_w13_simt_eligible(simt_max_rows, H, kI, rows)) {
        if (rows == 1u) {
            fitq_p30w2_dec_simt_tile<1u, 4u, kCT>(a_i8, amax_f32, suma_i32, wts_f32, src_pair_i32, exp_st, sr_e, os_e,
                                                  sin_e, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh.simt,
                                                  ct, desc.unit, p0, rows, H, rot_out, gate_cap, up_cap, act, topk,
                                                  bf16_vec);
        } else {
            fitq_p30w2_dec_simt_tile<kFitqSimtMaxRows, 4u, kCT>(a_i8, amax_f32, suma_i32, wts_f32, src_pair_i32, exp_st,
                                                                 sr_e, os_e, sin_e, mid_bf16_out, mid_a8_out,
                                                                 mid_amax_out, mid_suma_out, sh.simt, ct, desc.unit, p0,
                                                                 rows, H, rot_out, gate_cap, up_cap, act, topk,
                                                                 bf16_vec);
        }
        return;
    }

    // WMMA path. Per-row token scale / bias / routing weight (verbatim `bm16_tiled` `kGather` expressions).
    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            const uint32_t iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
            const uint32_t ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            s_tok_scale[tid] = (amax_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_i32[ia]);
            s_wt[tid]        = wts_f32[iw];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t row_w = wave * 16u;
    // Aligned (`H % 128 == 0`, `I == 256`), `kOpt` 3-deep weight ring, gather-fused A tile (the first K-chunk barrier
    // inside also publishes `s_tok_*` / `s_wt`).
    fitq_dispatch_bm16_w13<true, true, kCT, true>(ct, a_i8, exp_st, sh.x, p0, rows, H, kI, row_w, tid, lane, l_idx,
                                                  k_half, acc_g, acc_u, src_pair_i32, topk);

    const uint32_t c_loc  = row_w + l_idx;
    const float    sg_val = __half2float(__ushort_as_half(sr_e[c_loc]));
    const float    su_val = __half2float(__ushort_as_half(sr_e[kI + c_loc]));
    // This lane's 8 token scales / biases (rows `k_half * 8 + j`), hoisted once.
    float ts_r[8];
    float tb_r[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ts_r[j] = s_tok_scale[k_half * 8u + j];
        tb_r[j] = s_tok_bias[k_half * 8u + j];
    }

    lds_barrier(); // `sh.epi` aliases `sh.x`: every wave must be done with its last A-fragment reads
    #pragma unroll
    for (uint32_t strip = 0u; strip < 2u; ++strip) {
        if (strip * kP30W2DecEpiRows >= rows) break; // block-uniform
        if (k_half == strip) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                sh.epi.g[j][c_loc] = (256.0f * static_cast<float>(acc_g[j]) - tb_r[j]) * ts_r[j] * sg_val;
                sh.epi.u[j][c_loc] = (256.0f * static_cast<float>(acc_u[j]) - tb_r[j]) * ts_r[j] * su_val;
            }
        }
        lds_barrier();
        if (wave < kP30W2DecEpiRows) {
            const uint32_t r = strip * kP30W2DecEpiRows + wave;
            if (r < rows) {
                fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                                 mid_amax_out, mid_suma_out, p0 + r, lane, rot_out, s_wt[r], gate_cap,
                                                 up_cap, act, bf16_vec);
            }
        }
        // Only protects the strip-1 overwrite of `sh.epi` (block-uniform; never after the final active strip).
        if (strip == 0u && rows > kP30W2DecEpiRows) lds_barrier();
    }
}

inline void fitq_p30w2_build_tiles(hipStream_t s, const void* off_i32, void* tile_ws, uint32_t num_experts,
                                   uint32_t bm) {
    uint32_t* num_tiles_u32 = static_cast<uint32_t*>(tile_ws);
    uint32_t* tile_desc_u32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    hipLaunchKernelGGL(k_fitq_moe_build_tiles, dim3(1), dim3(256), 0, s, static_cast<const int32_t*>(off_i32),
                       tile_desc_u32, num_tiles_u32, num_experts, bm);
}

void fitq_p30w2_launch_dec_w13(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* suma_i32,
                               const void* expert_wts_f32,
                               const void* sorted_src_pair_i32,
                               const void* off_i32,
                               const void* w13_slab_u32,
                               const FitqExpertDesc* w13_descs_dev,
                               const void* w13_srow_f16,
                               const void* w13_osigns_u32,
                               const void* w2_sign_in_u32,
                               void* tile_ws,
                               void* mid_bf16_tmp,
                               void* mid_a8_out,
                               void* mid_amax_out,
                               void* mid_suma_out,
                               uint32_t total_pairs,
                               const FitqMoeParams& p,
                               const FitqBf16SharedArgs* shared) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    // Same BM = 16 tile list / reuse rule as the legacy `fitq_launch_moe_w13_tiled_impl` (so `w2` may reuse it).
    if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
        fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 16u);
    }
    const uint32_t max_tiles = std::min(total_pairs, p.num_experts); // <= 16 rows / expert => <= 1 tile / expert
    const uint32_t simt_rows = fitq_bm16_simt_max_rows();
    const bool     do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    uint32_t gy = fitq_avoid_2048_stall_gz(1u, 1u, max_tiles, 16u); // 16 waves / block
    FitqWmmaSharedGateUpArgs sh_dev{};
    if (do_shared) {
        const uint32_t sh_blocks = (shared->Is + 4u) / 4u; // 4 rows / block covering `Is + 1` rows
        gy                       = fitq_avoid_2048_stall_gz(1u, 1u, max_tiles + sh_blocks, 16u);
        sh_dev.x                 = static_cast<const uint16_t*>(shared->x_bf16);
        sh_dev.gw                = static_cast<const uint16_t*>(shared->gate_w);
        sh_dev.uw                = static_cast<const uint16_t*>(shared->up_w);
        sh_dev.ginp              = static_cast<const uint16_t*>(shared->gate_inp);
        sh_dev.mid               = static_cast<uint16_t*>(shared->mid_bf16);
        sh_dev.sg                = static_cast<float*>(shared->sg_f32);
        sh_dev.T                 = p.num_rows;
        sh_dev.Is                = shared->Is;
        sh_dev.routed_gy_limit   = max_tiles;
    }
    auto run = [&]<int CT, bool SH>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_dec_q256_p30w2<CT, SH>),
                           dim3(1u, gy), dim3(512), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(suma_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const int32_t*>(sorted_src_pair_i32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<int8_t*>(mid_a8_out),
                           static_cast<float*>(mid_amax_out),
                           static_cast<int32_t*>(mid_suma_out),
                           num_tiles_u32, tile_desc_u32,
                           p.hidden_size, p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation),
                           simt_rows, p.topk, sh_dev);
    };
    auto run_ct = [&]<bool SH>() {
        switch (fitq_dec_p23_kct(p.code_mask)) {
            case 4:  run.template operator()<4, SH>();  break;
            case 6:  run.template operator()<6, SH>();  break;
            case -3: run.template operator()<-3, SH>(); break;
            default: run.template operator()<-1, SH>(); break;
        }
    };
    detail::fitq_p30w2_record(FitqP30W2Event::DecW13);
    if (do_shared) {
        detail::fitq_p30w2_record(FitqP30W2Event::DecW13Shared);
        detail::fitq_record_shared_fuse_p24_w13_launch(); // P24 accounting: the shared gate_up rode on a `w13` launch
        run_ct.template operator()<true>();
    } else {
        run_ct.template operator()<false>();
    }
}

// 7c. `MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2` `w13`: the exact BM = 64 gather-fused tail of
// `launch_fitq_moe_w13_het_a8_wmma_tiled_gather` (same tile list / grid / kernels / epilogue), with the t4 + t6 passes
// merged into ONE `kCT = -3` launch (+ the `kCT = -2` launch iff other code types exist).
void fitq_p30w2_launch_pf_w13(void* stream,
                              const void* a_i8,
                              const void* amax_f32,
                              const void* suma_i32,
                              const void* expert_wts_f32,
                              const void* sorted_src_pair_i32,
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
                              const FitqMoeParams& p,
                              const FitqBf16SharedArgs* shared) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 64u);
    const uint32_t gx        = (p.inter_size + 127u) / 128u;
    const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
    const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
    auto run = [&]<bool Opt, int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm64_tiled<2, Opt, CT, true>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(suma_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           num_tiles_u32, tile_desc_u32,
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation),
                           static_cast<const int32_t*>(sorted_src_pair_i32), p.topk);
        detail::fitq_p30w2_record(FitqP30W2Event::PfW13);
    };
    auto run_sel = [&]<int CT>() {
        if (fitq_bm64_opt_enabled()) run.template operator()<true, CT>();
        else                         run.template operator()<false, CT>();
    };
    if ((fitq_t46_pass_mask(p.code_mask) & kFitqT46PassOther) != 0u) run_sel.template operator()<-2>();
    run_sel.template operator()<-3>();
    if (fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size)) {
        fitq_launch_bf16_shared_gate_up_standalone(s, *shared, p.num_rows, p.hidden_size);
    }
    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32, /*is_grouped_off=*/true, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs,
                                       p.inter_size, w2_rot_in);
}

} // namespace

// ---- 7d. host eligibility predicates ----
bool fitq_moe_dec_w13_p30w2_eligible(const FitqMoeParams& p, uint32_t w2_rot_in, uint32_t total_pairs,
                                     uint32_t max_rows_per_expert) noexcept {
    return fitq_moe_dec_w13_p30w2_enabled() && total_pairs != 0u && max_rows_per_expert != 0u &&
           max_rows_per_expert <= 16u && p.num_rows != 0u && p.num_experts != 0u && p.num_experts <= 65535u &&
           p.topk != 0u && p.inter_size == kP30W2DecI && w2_rot_in == kP30W2DecI && (p.hidden_size & 127u) == 0u &&
           p.hidden_size >= 128u && p.hidden_size <= kFitqSimtKCapW13 && p.rot_out >= 1u && p.rot_out <= 128u;
}

bool fitq_moe_pf_unified_p30w2_eligible(const FitqMoeParams& p, uint32_t total_pairs,
                                        uint32_t max_rows_per_expert) noexcept {
    return fitq_moe_pf_unified_p30w2_enabled() && total_pairs != 0u && p.num_experts != 0u &&
           p.num_experts <= 65535u && p.topk != 0u && max_rows_per_expert > 16u && fitq_p30w2_t46_both(p.code_mask) &&
           fitq_t46_pf_p17_enabled() && fitq_moe_w13_uses_bm64(p, total_pairs) &&
           !fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert) && !fitq_moe_bm64_1x8_enabled() &&
           !fitq_moe_pf_p30_eligible(p, total_pairs, max_rows_per_expert);
}

// ---- P31 Wave 2 `MAGNETO_FITQ_MOE_W2_BM64_1PASS_P31W2` (gate / override / counters live here: `fitq_p31_moe.hip` is frozen) ----
namespace {
std::atomic<int>      g_fitq_p31_moe_w2_bm64_1pass_override{-1};
std::atomic<uint64_t> g_fitq_p31_moe_w2_bm64_1pass_launches{0u};
std::atomic<uint64_t> g_fitq_p31_moe_w2_bm64_1pass_saved{0u};
} // namespace

bool fitq_p31_moe_w2_bm64_1pass_enabled() noexcept {
    static const bool env_on = []() { const char* v = std::getenv("MAGNETO_FITQ_MOE_W2_BM64_1PASS_P31W2");
                                      return !(v != nullptr && v[0] == '0' && v[1] == '\0'); }();
    const int ov = g_fitq_p31_moe_w2_bm64_1pass_override.load(std::memory_order_relaxed);
    return (ov >= 0) ? (ov != 0) : env_on;
}

void fitq_p31_moe_set_w2_bm64_1pass_override_for_test(int mode) {
    g_fitq_p31_moe_w2_bm64_1pass_override.store(mode, std::memory_order_relaxed);
}

FitqP31MoeW2OnePassCounters fitq_p31_moe_w2_bm64_1pass_counters() noexcept {
    return {g_fitq_p31_moe_w2_bm64_1pass_launches.load(std::memory_order_relaxed),
            g_fitq_p31_moe_w2_bm64_1pass_saved.load(std::memory_order_relaxed)};
}

void fitq_p31_moe_w2_bm64_1pass_reset_counters_for_test() noexcept {
    g_fitq_p31_moe_w2_bm64_1pass_launches.store(0u, std::memory_order_relaxed);
    g_fitq_p31_moe_w2_bm64_1pass_saved.store(0u, std::memory_order_relaxed);
}

// Gate ON, BM64 prefill branch exactly as the P30W2 unified predicate (P17 split ON, BM128 / 1x8 / P30 Slice C off), AND the
// legacy split would need >= 2 passes INCLUDING the `kCT = -2` "other" pass (t4 + t6 only layers keep their single
// specialized `kCT = -3` launch).
bool fitq_moe_w2_bm64_1pass_p31w2_eligible(const FitqMoeParams& p, uint32_t total_pairs,
                                           uint32_t max_rows_per_expert) noexcept {
    if (!fitq_p31_moe_w2_bm64_1pass_enabled() || total_pairs == 0u || p.num_experts == 0u || p.num_experts > 65535u ||
        p.topk == 0u || max_rows_per_expert <= 16u || !fitq_t46_pf_p17_enabled()) {
        return false;
    }
    const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
    if ((passes & kFitqT46PassOther) == 0u || passes == kFitqT46PassOther) return false;
    return fitq_moe_w13_uses_bm64(p, total_pairs) && !fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert) &&
           !fitq_moe_bm64_1x8_enabled() && !fitq_moe_pf_p30_eligible(p, total_pairs, max_rows_per_expert);
}

bool fitq_moe_w2_atomic_sh_p30w2_eligible(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert,
                                          const void* dst_f32, const void* src_pair_i32, const void* tile_ws,
                                          const FitqBf16SharedArgs* shared) noexcept {
    if (!fitq_moe_w2_atomic_sh_p30w2_enabled()) return false;
    if (total_pairs == 0u || max_rows_per_expert == 0u || p.num_rows == 0u || p.num_rows > 65535u ||
        p.num_experts == 0u || p.num_experts > 65535u || p.topk == 0u || p.hidden_size == 0u || p.inter_size == 0u) {
        return false;
    }
    if (dst_f32 == nullptr || src_pair_i32 == nullptr || tile_ws == nullptr) return false;
    // BM = 128 (opt-in `MAGNETO_FITQ_MOE_BM128_PF_P17`) has no BF16-rounded atomic epilogue: keep the legacy path there.
    if (max_rows_per_expert > 16u && fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert)) return false;
    if (fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size)) {
        // The seed writes the shared expert straight into `dst_f32`: only valid for the F32 `sh_out == dst_f32` contract.
        if (!shared->sh_out_is_f32 || shared->sh_out != dst_f32) return false;
    }
    return true;
}

// ---- 7e. public launchers ----
void launch_fitq_moe_w13_p30w2(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* suma_i32,
                               const void* expert_wts_f32,
                               const void* sorted_src_pair_i32,
                               void* a_sorted_i8,
                               void* amax_sorted_f32,
                               void* suma_sorted_i32,
                               void* wts_sorted_f32,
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
                               const FitqMoeParams& p,
                               const void* active_pairs_i32,
                               const FitqBf16SharedArgs* shared) {
    const bool ptrs_ok = sorted_src_pair_i32 != nullptr && active_pairs_i32 == nullptr && tile_ws != nullptr &&
                         off_i32 != nullptr && (p.rot_out <= 1u || w13_osigns_u32 != nullptr);
    if (ptrs_ok && w2_sign_in_u32 != nullptr && mid_a8_out != nullptr && mid_amax_out != nullptr &&
        mid_suma_out != nullptr && fitq_moe_dec_w13_p30w2_eligible(p, w2_rot_in, total_pairs, max_rows_per_expert)) {
        fitq_p30w2_launch_dec_w13(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, off_i32,
                                  w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, tile_ws,
                                  mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs, p, shared);
        return;
    }
    // The unified BM64 `w13` is the gather-fused (`MAGNETO_FITQ_PF_P23`) branch of the legacy launcher: it needs
    // `mid_bf16_tmp` (the separate per-expert quantizer reads it).
    if (ptrs_ok && mid_bf16_tmp != nullptr && fitq_pf_p23_enabled() &&
        fitq_moe_pf_unified_p30w2_eligible(p, total_pairs, max_rows_per_expert)) {
        fitq_p30w2_launch_pf_w13(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, off_i32,
                                 w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, w2_rot_in,
                                 tile_ws, mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs, p, shared);
        return;
    }
    launch_fitq_moe_w13_t46_pf_p30(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, a_sorted_i8,
                                   amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, off_i32, w13_slab_u32,
                                   w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, w2_rot_in, tile_ws,
                                   mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs,
                                   max_rows_per_expert, p, active_pairs_i32, shared);
}

void launch_fitq_moe_w2_p30w2(void* stream,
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
    const bool ptrs_ok = tile_ws != nullptr && off_i32 != nullptr && y_pair_bf16_out != nullptr &&
                         (p.rot_out <= 1u || w2_osigns_u32 != nullptr);
    // P31W2: ONE `kCT = -1` BM64 launch (same BM64 list `w13` left; same reuse rule) instead of the `-2` + `-3` / `-2` + `4` /
    // `6` split. Same per-expert K-loop bodies => 0-bit-diff.
    const bool one_pass = ptrs_ok && fitq_moe_w2_bm64_1pass_p31w2_eligible(p, total_pairs, max_rows_per_expert);
    const bool ok = ptrs_ok && fitq_moe_pf_unified_p30w2_eligible(p, total_pairs, max_rows_per_expert);
    if (!ok && !one_pass) {
        launch_fitq_moe_w2_t46_pf_p30(stream, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32, w2_descs_dev,
                                      w2_srow_f16, w2_osigns_u32, tile_ws, y_pair_bf16_out, total_pairs,
                                      max_rows_per_expert, p);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    // Eligibility implies `fitq_moe_w13_uses_bm64` => exactly the legacy BM = 64 `w2` reuse rule.
    if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
        fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 64u);
    }
    const uint32_t gx        = (p.hidden_size + 127u) / 128u;
    const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
    const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
    auto run = [&]<bool Opt, int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm64_tiled<2, false, Opt, CT>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           y_pair_bf16_out,
                           num_tiles_u32, tile_desc_u32,
                           p.hidden_size, p.inter_size, p.rot_out,
                           static_cast<const int32_t*>(nullptr), p.topk);
        detail::fitq_p30w2_record(FitqP30W2Event::PfW2);
    };
    auto run_sel = [&]<int CT>() {
        if (fitq_bm64_opt_enabled()) run.template operator()<true, CT>();
        else                         run.template operator()<false, CT>();
    };
    if (one_pass) {
        // Legacy would launch popcount(passes) kernels (`-2` / `-3` or `-2` / 4 / 6); the unified `-2` + `-3` path 2.
        const uint32_t passes = fitq_t46_pass_mask(p.code_mask);
        const uint32_t legacy = ((passes & 1u) != 0u) + ((passes & 2u) != 0u) + ((passes & 4u) != 0u);
        run_sel.template operator()<-1>();
        g_fitq_p31_moe_w2_bm64_1pass_launches.fetch_add(1u, std::memory_order_relaxed);
        g_fitq_p31_moe_w2_bm64_1pass_saved.fetch_add(legacy - 1u, std::memory_order_relaxed);
        return;
    }
    if ((fitq_t46_pass_mask(p.code_mask) & kFitqT46PassOther) != 0u) run_sel.template operator()<-2>();
    run_sel.template operator()<-3>();
}

bool launch_fitq_moe_w2_atomic_sh_p30w2(void* stream,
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
                                        void* dst_f32,
                                        uint32_t total_pairs,
                                        uint32_t max_rows_per_expert,
                                        const FitqMoeParams& p,
                                        const FitqBf16SharedArgs* shared,
                                        bool dst_pre_seeded) {
    if (!fitq_moe_w2_atomic_sh_p30w2_eligible(p, total_pairs, max_rows_per_expert, dst_f32, src_pair_i32, tile_ws,
                                              shared)) {
        return false;
    }
    if (off_i32 == nullptr || mid_a8 == nullptr || mid_amax == nullptr || mid_suma == nullptr ||
        (p.rot_out > 1u && w2_osigns_u32 == nullptr)) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t T = p.num_rows, H = p.hidden_size;

    // (1) `dst_f32` initialisation, stream-ordered BEFORE the routed atomics (HipGraph: kernel / memset node).
    if (fitq_bf16_shared_fuse_eligible(shared, T, H)) {
        detail::fitq_p30w2_launch_shared_seed(stream, *shared, T, H, dst_f32); // counts `SharedSeed`
    } else if (!dst_pre_seeded) {
        (void)hipMemsetAsync(dst_f32, 0, static_cast<size_t>(T) * H * sizeof(float), s);
        detail::fitq_p30w2_record(FitqP30W2Event::DstMemset);
    }

    // (2) routed `w2` with the BF16-rounded FP32 `atomicAdd` epilogue (tile list: exactly the legacy reuse rules).
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    const bool     reuse_ok = p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled();
    const uint32_t gx       = (H + 127u) / 128u;
    const auto*    sp_ptr   = static_cast<const int32_t*>(src_pair_i32);
    if (max_rows_per_expert <= 16u) {
        if (!reuse_ok) fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 16u);
        const uint32_t max_tiles = std::min(total_pairs, p.num_experts);
        const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        const uint32_t simt_rows = fitq_bm16_simt_max_rows();
        auto run = [&]<bool Opt, int CT>() {
            // `split_simt = 0`: the low-row SIMT tiles run inline (they carry the same BF16-rounded atomic epilogue).
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm16_tiled<true, Opt, CT, true>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               dst_f32,
                               num_tiles_u32, tile_desc_u32,
                               H, p.inter_size, p.rot_out, simt_rows, /*split_simt=*/0u, sp_ptr, p.topk);
            detail::fitq_p30w2_record(FitqP30W2Event::W2AtomicBm16);
        };
        auto run_sel = [&]<int CT>() {
            if (fitq_bm16_opt_enabled()) run.template operator()<true, CT>();
            else                         run.template operator()<false, CT>();
        };
        switch (fitq_dec_p23_kct(p.code_mask)) {
            case 4:  run_sel.template operator()<4>();  break;
            case 6:  run_sel.template operator()<6>();  break;
            case -3: run_sel.template operator()<-3>(); break;
            default: run_sel.template operator()<-1>(); break;
        }
        return true;
    }
    if (!(reuse_ok && fitq_moe_w13_uses_bm64(p, total_pairs))) {
        fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 64u);
    }
    const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
    const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
    auto run = [&]<bool Opt, int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm64_tiled<2, true, Opt, CT, true>),
                           dim3(gx, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           dst_f32,
                           num_tiles_u32, tile_desc_u32,
                           H, p.inter_size, p.rot_out, sp_ptr, p.topk);
        detail::fitq_p30w2_record(FitqP30W2Event::W2AtomicBm64);
    };
    auto run_sel = [&]<int CT>() {
        if (fitq_bm64_opt_enabled()) run.template operator()<true, CT>();
        else                         run.template operator()<false, CT>();
    };
    // (3) unified t4 / t6: `kCT = -3` (+ `-2` iff other code types); otherwise the legacy single all-type atomic launch.
    if (fitq_moe_pf_unified_p30w2_enabled() && fitq_t46_pf_p17_enabled() && fitq_p30w2_t46_both(p.code_mask)) {
        if ((fitq_t46_pass_mask(p.code_mask) & kFitqT46PassOther) != 0u) run_sel.template operator()<-2>();
        run_sel.template operator()<-3>();
    } else {
        run_sel.template operator()<-1>();
    }
    return true;
}

// ============================================================================
// 8. Phase 31 Wave 1 MoE (`fitq_p31_moe.hpp`): unified decode `w13`, zero-atomic fused `w2` + combine, single-launch
//    prefill `w2` (BM64 / new BM128-BK128).
// ============================================================================
// Gates / overrides / counters live in `fitq_p31_moe.hip`. Every kernel here re-uses this TU's anonymous-namespace K-loop
// and epilogue helpers (unchanged int32 accumulation + verbatim float expressions => 0-bit-diff by construction). All
// barriers are `lds_barrier()` (LDS-only `s_wait_dscnt 0; s_barrier`, `g_inv = 0`); every early exit is block-uniform and
// precedes the first barrier; tile-indexed kernels exit on `blockIdx.y >= *num_tiles_u32` (fixed upper-bound grid =>
// HipGraph-capture invariant).
namespace {

using detail::FitqP31MoeEvent;

constexpr uint32_t kP31DecSimtRows = 2u;     // (1) fixed per-tile SIMT threshold: rows 1 / 2 => exact-row `v_dot4`
constexpr uint32_t kP31CombMaxTopk = 16u;    // (2) max `topk`
constexpr uint32_t kP31CombABytes  = 8192u;  // (2) staged `mid_a8` bytes per WG (`topk * I` cap)
constexpr uint32_t kP31CombBN      = 128u;   // (2) output columns per WG (>= `rot_out`: whole Hadamard blocks)
constexpr uint32_t kP31Bm128BK     = 128u;   // (3) BM128 K chunk
constexpr uint32_t kP31Bm128Pitch  = 144u;   // (3) LDS row pitch (128 + 16 B pad)
constexpr uint32_t kP31PfBm128MinAvgRows = 64u; // (3) BM128 iff `total_pairs >= 64 * num_experts`

// Host `code_mask` -> compile-time code-type restriction: 0x10 -> 4, 0x40 -> 6, 0x50 -> -3, else -4 (all 7 types, ONE
// launch). Independent of `MAGNETO_FITQ_DEC_P23` / the P17 t4 / t6 split.
inline int fitq_p31_kct(uint32_t code_mask) noexcept {
    const uint32_t m = code_mask & 0x7Fu;
    if (m == 0x10u) return 4;
    if (m == 0x40u) return 6;
    if (m == 0x50u) return -3;
    return -4;
}

// The pre-existing helpers take `-1` for "all 7 code types"; P31 `-4` has exactly those semantics (every
// `if constexpr (kCT != -2 / -3)` guard passes), the distinct value only names the P31 instantiations.
constexpr int fitq_p31_inner_kct(int kct) noexcept {
    return (kct == -4) ? -1 : kct;
}

// Block-uniform code-type acceptance of a `kCT` instantiation.
template <int kCT>
__device__ __forceinline__ bool fitq_p31_ct_ok(uint32_t ct) {
    if (ct >= 7u) return false;
    if constexpr (kCT >= 0) {
        return ct == static_cast<uint32_t>(kCT);
    } else if constexpr (kCT == -3) {
        return ct == 4u || ct == 6u;
    } else {
        return true;
    }
}

// ----------------------------------------------------------------------------
// 8a. `MAGNETO_FITQ_MOE_DEC_UNIFIED_P31`: decode `w13` (I == 256, w2_rot_in == 256), ONE launch for every `code_mask`.
// Body = `k_fitq_moe_w13_dec_q256_p30w2` with (i) the P31 `kCT` (-4 = all 7 code types, block-uniform switch), (ii) a
// FIXED SIMT threshold with exact-row specializations (`rows == 1` -> `kRows = 1`, `rows == 2` -> `kRows = 2`, no row
// guards; `rows >= 3` -> BM16 `v_wmma_i32_16x16x16_iu8`), (iii) the same 7a BF16 shared `gate_up` co-dispatch.
// LDS: `FitqP30W2DecLds` (<= 18 KiB) + 192 B. `__launch_bounds__(512, 1)`.
// ----------------------------------------------------------------------------
template <int kCT, bool kShared>
__global__ __launch_bounds__(512, 1)
void k_fitq_moe_w13_dec_p31(const int8_t* __restrict__ a_i8,
                            const float* __restrict__ amax_f32,
                            const int32_t* __restrict__ suma_i32,
                            const float* __restrict__ wts_f32,
                            const int32_t* __restrict__ src_pair_i32,
                            const int32_t* __restrict__ off_i32,
                            const uint32_t* __restrict__ w13_slab,
                            const FitqExpertDesc* __restrict__ descs,
                            const uint16_t* __restrict__ w13_srow_f16,
                            const uint32_t* __restrict__ w13_osigns_u32,
                            const uint32_t* __restrict__ w2_sign_in_u32,
                            uint16_t* __restrict__ mid_bf16_out,
                            int8_t* __restrict__ mid_a8_out,
                            float* __restrict__ mid_amax_out,
                            int32_t* __restrict__ mid_suma_out,
                            const uint32_t* __restrict__ num_tiles_u32,
                            const uint32_t* __restrict__ tile_desc_u32,
                            uint32_t H,
                            uint32_t rot_out,
                            float gate_cap,
                            float up_cap,
                            uint32_t act,
                            uint32_t topk,
                            FitqWmmaSharedGateUpArgs sh_args) {
    static_assert(kCT == 4 || kCT == 6 || kCT == -3 || kCT == -4, "P31 decode w13 kCT must be 4 / 6 / -3 / -4");
    constexpr int      kIn = fitq_p31_inner_kct(kCT);
    constexpr uint32_t BM  = 16u;
    constexpr uint32_t kI  = kP30W2DecI;

    __shared__ FitqP30W2DecLds sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) { // block-uniform
            fitq_p30w2_bf16_shared_gate_up_4row(sh_args, H, blockIdx.y - sh_args.routed_gy_limit, sh.sh_part);
            return;
        }
    } else {
        (void)sh_args;
    }

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (!fitq_p31_ct_ok<kCT>(ct)) return; // block-uniform, before any LDS write / barrier

    const uint32_t rows   = min(BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..15
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint16_t* sr_e   = w13_srow_f16 + static_cast<uint64_t>(e) * (2u * kI);
    const uint32_t* os_e   = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * ((2u * kI) >> 5)) : nullptr;
    const uint32_t* sin_e  = w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
    const bool bf16_vec    = (mid_bf16_out != nullptr) && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 15u) == 0u);

    // Per-tile row-count specialization (block-uniform; FIXED threshold, independent of MAGNETO_FITQ_BM16_SIMT_MAXROWS).
    if (fitq_bm16_w13_simt_eligible(kP31DecSimtRows, H, kI, rows)) {
        if (rows == 1u) {
            fitq_p30w2_dec_simt_tile<1u, 4u, kIn>(a_i8, amax_f32, suma_i32, wts_f32, src_pair_i32, exp_st, sr_e, os_e,
                                                  sin_e, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh.simt,
                                                  ct, desc.unit, p0, rows, H, rot_out, gate_cap, up_cap, act, topk,
                                                  bf16_vec);
        } else {
            fitq_p30w2_dec_simt_tile<2u, 4u, kIn>(a_i8, amax_f32, suma_i32, wts_f32, src_pair_i32, exp_st, sr_e, os_e,
                                                  sin_e, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh.simt,
                                                  ct, desc.unit, p0, rows, H, rot_out, gate_cap, up_cap, act, topk,
                                                  bf16_vec);
        }
        return;
    }

    // WMMA path (rows >= 3): verbatim `k_fitq_moe_w13_dec_q256_p30w2`.
    const int32_t kC256 = (kIn >= 0) ? FitqTraits<(kIn >= 0 ? kIn : 0)>::kC256 : kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            const uint32_t iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
            const uint32_t ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            s_tok_scale[tid] = (amax_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_i32[ia]);
            s_wt[tid]        = wts_f32[iw];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t row_w = wave * 16u;
    fitq_dispatch_bm16_w13<true, true, kIn, true>(ct, a_i8, exp_st, sh.x, p0, rows, H, kI, row_w, tid, lane, l_idx,
                                                  k_half, acc_g, acc_u, src_pair_i32, topk);

    const uint32_t c_loc  = row_w + l_idx;
    const float    sg_val = __half2float(__ushort_as_half(sr_e[c_loc]));
    const float    su_val = __half2float(__ushort_as_half(sr_e[kI + c_loc]));
    float ts_r[8];
    float tb_r[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ts_r[j] = s_tok_scale[k_half * 8u + j];
        tb_r[j] = s_tok_bias[k_half * 8u + j];
    }

    lds_barrier(); // `sh.epi` aliases `sh.x`
    #pragma unroll
    for (uint32_t strip = 0u; strip < 2u; ++strip) {
        if (strip * kP30W2DecEpiRows >= rows) break; // block-uniform
        if (k_half == strip) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                sh.epi.g[j][c_loc] = (256.0f * static_cast<float>(acc_g[j]) - tb_r[j]) * ts_r[j] * sg_val;
                sh.epi.u[j][c_loc] = (256.0f * static_cast<float>(acc_u[j]) - tb_r[j]) * ts_r[j] * su_val;
            }
        }
        lds_barrier();
        if (wave < kP30W2DecEpiRows) {
            const uint32_t r = strip * kP30W2DecEpiRows + wave;
            if (r < rows) {
                fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                                 mid_amax_out, mid_suma_out, p0 + r, lane, rot_out, s_wt[r], gate_cap,
                                                 up_cap, act, bf16_vec);
            }
        }
        if (strip == 0u && rows > kP30W2DecEpiRows) lds_barrier(); // block-uniform
    }
}

void fitq_p31_launch_dec_w13(void* stream,
                             const void* a_i8,
                             const void* amax_f32,
                             const void* suma_i32,
                             const void* expert_wts_f32,
                             const void* sorted_src_pair_i32,
                             const void* off_i32,
                             const void* w13_slab_u32,
                             const FitqExpertDesc* w13_descs_dev,
                             const void* w13_srow_f16,
                             const void* w13_osigns_u32,
                             const void* w2_sign_in_u32,
                             void* tile_ws,
                             void* mid_bf16_tmp,
                             void* mid_a8_out,
                             void* mid_amax_out,
                             void* mid_suma_out,
                             uint32_t total_pairs,
                             const FitqMoeParams& p,
                             const FitqBf16SharedArgs* shared) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    // Same BM = 16 tile list / reuse rule as the legacy launcher (=> `w2` may keep `reuse_tiles`).
    if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
        fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 16u);
    }
    const uint32_t max_tiles = std::min(total_pairs, p.num_experts); // <= 16 rows / expert => <= 1 tile / expert
    const bool     do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    uint32_t gy = fitq_avoid_2048_stall_gz(1u, 1u, max_tiles, 16u);
    FitqWmmaSharedGateUpArgs sh_dev{};
    if (do_shared) {
        const uint32_t sh_blocks = (shared->Is + 4u) / 4u;
        gy                       = fitq_avoid_2048_stall_gz(1u, 1u, max_tiles + sh_blocks, 16u);
        sh_dev.x                 = static_cast<const uint16_t*>(shared->x_bf16);
        sh_dev.gw                = static_cast<const uint16_t*>(shared->gate_w);
        sh_dev.uw                = static_cast<const uint16_t*>(shared->up_w);
        sh_dev.ginp              = static_cast<const uint16_t*>(shared->gate_inp);
        sh_dev.mid               = static_cast<uint16_t*>(shared->mid_bf16);
        sh_dev.sg                = static_cast<float*>(shared->sg_f32);
        sh_dev.T                 = p.num_rows;
        sh_dev.Is                = shared->Is;
        sh_dev.routed_gy_limit   = max_tiles;
    }
    auto run = [&]<int CT, bool SH>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_dec_p31<CT, SH>),
                           dim3(1u, gy), dim3(512), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(suma_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const int32_t*>(sorted_src_pair_i32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<int8_t*>(mid_a8_out),
                           static_cast<float*>(mid_amax_out),
                           static_cast<int32_t*>(mid_suma_out),
                           num_tiles_u32, tile_desc_u32,
                           p.hidden_size, p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation),
                           p.topk, sh_dev);
    };
    const int kct = fitq_p31_kct(p.code_mask);
    auto run_ct = [&]<bool SH>() {
        switch (kct) {
            case 4:  run.template operator()<4, SH>();  break;
            case 6:  run.template operator()<6, SH>();  break;
            case -3: run.template operator()<-3, SH>(); break;
            default: run.template operator()<-4, SH>(); break;
        }
    };
    detail::fitq_p31_moe_record(FitqP31MoeEvent::DecW13);
    if (kct == -4) detail::fitq_p31_moe_record(FitqP31MoeEvent::DecW13All);
    if (do_shared) {
        detail::fitq_p31_moe_record(FitqP31MoeEvent::DecW13Shared);
        detail::fitq_record_shared_fuse_p24_w13_launch(); // P24 accounting: the shared gate_up rode on a `w13` launch
        run_ct.template operator()<true>();
    } else {
        run_ct.template operator()<false>();
    }
}

// ----------------------------------------------------------------------------
// 8d. `MAGNETO_FITQ_MOE_W13_DEC_P33`: decode `w13` (I == 256, w2_rot_in == 256, t4 / t6 layers), gather mode, sibling of
// `k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256`. Differences vs that kernel are SCHEDULING ONLY (the int32 WMMA accumulation
// is order-independent, the float epilogue is the very same `fitq_bm16_w13_q256_epilogue_wave` + verbatim `(256 acc - tb)
// ts s` expressions => 0-bit-diff vs `tiled` + `k_fitq_rotate_quant_a8_expert_fast256`, `rows_exact`):
//   * weight tiles are streamed with `__builtin_nontemporal_load` (the 4 x 16x16 tiles per wave are read exactly once =>
//     no L2 pollution of the `A` rows / BF16 shared weights),
//   * 2-stage register prefetch: the tiles of step `g + 2` are in flight while step `g` runs (legacy: 1 stage),
//   * the WHT-256 + A8 quantize stays FUSED in the epilogue (no `fast256` launch), grid `(1, gy)` unchanged (>= 128 WGs
//     whenever the tile list is, `fitq_avoid_2048_stall_gz`), LDS-only barriers, SIMT rows (<= `simt_max_rows`) run inline.
// ----------------------------------------------------------------------------
template <int CT>
__device__ __forceinline__ uint2 fitq_p33_fetch_tile_nt(const uint32_t* __restrict__ tile_ptr, uint32_t lane) {
    using Tr = FitqTraits<CT>;
    uint32_t wc = 0u;
    uint32_t wf = 0u;
    if (lane < Tr::kWc) wc = __builtin_nontemporal_load(tile_ptr + lane);
    if constexpr (Tr::kSplit) {
        if (lane < Tr::kWf) wf = __builtin_nontemporal_load(tile_ptr + Tr::kWc + lane);
    }
    return make_uint2(wc, wf);
}

template <int CT>
__device__ __forceinline__ void fitq_p33_w13_q256_kloop(const int8_t* __restrict__ a_i8,
                                                        const uint32_t* __restrict__ exp_st,
                                                        int8_t (&sh_x)[2][16][144],
                                                        uint32_t p0,
                                                        uint32_t rows,
                                                        uint32_t H,
                                                        uint32_t row_w,
                                                        uint32_t tid,
                                                        uint32_t lane,
                                                        uint32_t l_idx,
                                                        uint32_t k_half,
                                                        v8i32& acc_g0,
                                                        v8i32& acc_u0,
                                                        v8i32& acc_g1,
                                                        v8i32& acc_u1,
                                                        const int32_t* __restrict__ src_pair_i32,
                                                        uint32_t topk) {
    constexpr uint32_t BK = 128u;
    constexpr uint64_t kW = FitqTraits<CT>::kW;
    const uint32_t nt_k   = H >> 4;
    const uint64_t n_step = 8u * static_cast<uint64_t>(nt_k) * kW;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg0_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;
    const uint32_t* wg1_ptr = wg0_ptr + n_step;
    const uint32_t* wu0_ptr = exp_st + static_cast<uint64_t>((256u + row_w) >> 4) * nt_k * kW;
    const uint32_t* wu1_ptr = wu0_ptr + n_step;

    uint64_t g_row_off = 0u;
    if (tid < 128u) {
        const uint32_t r_loc = tid >> 3;
        if (r_loc < rows) {
            const uint32_t sp  = static_cast<uint32_t>(src_pair_i32[p0 + r_loc]);
            const uint32_t tok = (topk == 8u) ? (sp >> 3) : (sp / topk);
            g_row_off = static_cast<uint64_t>(tok) * H;
        }
    }
    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) {
            const uint32_t r_loc = tid >> 3;
            const uint32_t c_loc = (tid & 7u) << 4;
            if (r_loc < rows) val = *reinterpret_cast<const uint4*>(a_i8 + g_row_off + k_off + c_loc);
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

    const uint32_t num_k_chunks = H >> 7;
    const uint32_t num_steps    = num_k_chunks * 8u; // >= 8 (H >= 128)
    // 2-stage prefetch ring: `*_c` = step g, `*_n` = step g + 1 (step g + 2 is fetched inside the loop).
    uint2 wg0_c = fitq_p33_fetch_tile_nt<CT>(wg0_ptr, lane);
    uint2 wu0_c = fitq_p33_fetch_tile_nt<CT>(wu0_ptr, lane);
    uint2 wg1_c = fitq_p33_fetch_tile_nt<CT>(wg1_ptr, lane);
    uint2 wu1_c = fitq_p33_fetch_tile_nt<CT>(wu1_ptr, lane);
    uint2 wg0_n = fitq_p33_fetch_tile_nt<CT>(wg0_ptr + kW, lane);
    uint2 wu0_n = fitq_p33_fetch_tile_nt<CT>(wu0_ptr + kW, lane);
    uint2 wg1_n = fitq_p33_fetch_tile_nt<CT>(wg1_ptr + kW, lane);
    uint2 wu1_n = fitq_p33_fetch_tile_nt<CT>(wu1_ptr + kW, lane);

    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t g = kc * 8u + ks;
            uint2 wg0_f = make_uint2(0u, 0u), wu0_f = make_uint2(0u, 0u);
            uint2 wg1_f = make_uint2(0u, 0u), wu1_f = make_uint2(0u, 0u);
            if (g + 2u < num_steps) {
                const uint64_t toff_f = static_cast<uint64_t>(g + 2u) * kW;
                wg0_f = fitq_p33_fetch_tile_nt<CT>(wg0_ptr + toff_f, lane);
                wu0_f = fitq_p33_fetch_tile_nt<CT>(wu0_ptr + toff_f, lane);
                wg1_f = fitq_p33_fetch_tile_nt<CT>(wg1_ptr + toff_f, lane);
                wu1_f = fitq_p33_fetch_tile_nt<CT>(wu1_ptr + toff_f, lane);
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][ks * 16u + (k_half << 3)]);
            const uint2 bg0 = unpack_tile_16x16_regs<CT>(wg0_c, lmap);
            const uint2 bu0 = unpack_tile_16x16_regs<CT>(wu0_c, lmap);
            const uint2 bg1 = unpack_tile_16x16_regs<CT>(wg1_c, lmap);
            const uint2 bu1 = unpack_tile_16x16_regs<CT>(wu1_c, lmap);
            wg0_c = wg0_n; wu0_c = wu0_n; wg1_c = wg1_n; wu1_c = wu1_n;
            wg0_n = wg0_f; wu0_n = wu0_f; wg1_n = wg1_f; wu1_n = wu1_f;
            acc_g0 = fitq_wmma_i32_iu8(a_frag, bg0, acc_g0);
            acc_u0 = fitq_wmma_i32_iu8(a_frag, bu0, acc_u0);
            acc_g1 = fitq_wmma_i32_iu8(a_frag, bg1, acc_g1);
            acc_u1 = fitq_wmma_i32_iu8(a_frag, bu1, acc_u1);
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

template <int kCT, bool kShared>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256_p33(const int8_t* __restrict__ a_i8,
                                                    const float* __restrict__ amax_f32,
                                                    const int32_t* __restrict__ suma_i32,
                                                    const float* __restrict__ wts_f32,
                                                    const int32_t* __restrict__ src_pair_i32,
                                                    const int32_t* __restrict__ off_i32,
                                                    const uint32_t* __restrict__ w13_slab,
                                                    const FitqExpertDesc* __restrict__ descs,
                                                    const uint16_t* __restrict__ w13_srow_f16,
                                                    const uint32_t* __restrict__ w13_osigns_u32,
                                                    const uint32_t* __restrict__ w2_sign_in_u32,
                                                    uint16_t* __restrict__ mid_bf16_out,
                                                    int8_t* __restrict__ mid_a8_out,
                                                    float* __restrict__ mid_amax_out,
                                                    int32_t* __restrict__ mid_suma_out,
                                                    const uint32_t* __restrict__ num_tiles_u32,
                                                    const uint32_t* __restrict__ tile_desc_u32,
                                                    uint32_t H,
                                                    uint32_t rot_out,
                                                    float gate_cap,
                                                    float up_cap,
                                                    uint32_t act,
                                                    uint32_t simt_max_rows,
                                                    uint32_t topk,
                                                    FitqWmmaSharedGateUpArgs sh_args) {
    static_assert(kCT == 4 || kCT == 6 || kCT == -3, "P33 decode w13 kCT must be 4 / 6 / -3");
    constexpr uint32_t BM = 16u;

    union SharedMem {
        alignas(16) int8_t x[2][16][144];
        struct {
            float g[8][256];
            float u[8][256];
        } epi;
        FitqSimtLdsW13Q256 simt;
        float sh_part[16u * 2u * 2u * 8u];
    };
    static_assert(sizeof(SharedMem) == 2u * 8u * 256u * sizeof(float), "P33 q256 LDS must stay 16 KiB");
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) { // block-uniform
            const uint32_t sh_blk = blockIdx.y - sh_args.routed_gy_limit; // gridDim.x == 1
            fitq_wmma_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid, sh_args.sg,
                                               sh_args.T, H, sh_args.Is, sh_blk, sh.sh_part);
            return;
        }
    } else {
        (void)sh_args;
    }

    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;
    if constexpr (kCT >= 0) {
        if (ct != static_cast<uint32_t>(kCT)) return;
    } else {
        if (ct != 4u && ct != 6u) return; // kCT == -3
    }

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    if (fitq_bm16_w13_simt_eligible(simt_max_rows, H, 256u, rows)) {
        if (rows == 1u) {
            fitq_bm16_w13_simt_q256_tile<1u, 1u, kCT, true>(
                a_i8, amax_f32, suma_i32, wts_f32, w13_slab + desc.payload_offset_u32, w13_srow_f16, w13_osigns_u32,
                w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh.simt, e, ct, desc.unit, p0,
                rows, H, rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
        } else {
            fitq_bm16_w13_simt_q256_tile<kFitqSimtMaxRows, 1u, kCT, true>(
                a_i8, amax_f32, suma_i32, wts_f32, w13_slab + desc.payload_offset_u32, w13_srow_f16, w13_osigns_u32,
                w2_sign_in_u32, mid_bf16_out, mid_a8_out, mid_amax_out, mid_suma_out, sh.simt, e, ct, desc.unit, p0,
                rows, H, rot_out, gate_cap, up_cap, act, src_pair_i32, topk);
        }
        return;
    }

    const int32_t kC256 = (kCT >= 0) ? FitqTraits<(kCT >= 0 ? kCT : 0)>::kC256 : kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            const uint32_t iw = static_cast<uint32_t>(src_pair_i32[p0 + tid]);
            const uint32_t ia = (topk == 8u) ? (iw >> 3) : (iw / topk);
            s_tok_scale[tid] = (amax_f32[ia] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_i32[ia]);
            s_wt[tid]        = wts_f32[iw];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_g1 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = wave * 16u;

    // Per-tile code-type dispatch (block-uniform): only the t4 / t6 K-loops are instantiated.
    if constexpr (kCT >= 0) {
        fitq_p33_w13_q256_kloop<(kCT >= 0 ? kCT : 4)>(a_i8, exp_st, sh.x, p0, rows, H, row_w, tid, lane, l_idx, k_half,
                                                      acc_g0, acc_u0, acc_g1, acc_u1, src_pair_i32, topk);
    } else {
        if (ct == 4u) {
            fitq_p33_w13_q256_kloop<4>(a_i8, exp_st, sh.x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0,
                                       acc_g1, acc_u1, src_pair_i32, topk);
        } else {
            fitq_p33_w13_q256_kloop<6>(a_i8, exp_st, sh.x, p0, rows, H, row_w, tid, lane, l_idx, k_half, acc_g0, acc_u0,
                                       acc_g1, acc_u1, src_pair_i32, topk);
        }
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * 512u;
    const uint32_t c_loc = row_w + l_idx;
    const float sg0 = __half2float(__ushort_as_half(sr_e[c_loc]));
    const float sg1 = __half2float(__ushort_as_half(sr_e[128u + c_loc]));
    const float su0 = __half2float(__ushort_as_half(sr_e[256u + c_loc]));
    const float su1 = __half2float(__ushort_as_half(sr_e[384u + c_loc]));

    const uint32_t* os_e  = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * 16u) : nullptr;
    const uint32_t* sin_e = w2_sign_in_u32 + static_cast<uint64_t>(e) * 8u;
    const bool bf16_vec   = (mid_bf16_out != nullptr) && ((reinterpret_cast<uintptr_t>(mid_bf16_out) & 15u) == 0u);

    lds_barrier(); // `sh.epi` aliases `sh.x`; also publishes `s_tok_*` / `s_wt`
    if (k_half == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float ts = s_tok_scale[j];
            const float tb = s_tok_bias[j];
            sh.epi.g[j][c_loc]        = (256.0f * static_cast<float>(acc_g0[j]) - tb) * ts * sg0;
            sh.epi.g[j][128u + c_loc] = (256.0f * static_cast<float>(acc_g1[j]) - tb) * ts * sg1;
            sh.epi.u[j][c_loc]        = (256.0f * static_cast<float>(acc_u0[j]) - tb) * ts * su0;
            sh.epi.u[j][128u + c_loc] = (256.0f * static_cast<float>(acc_u1[j]) - tb) * ts * su1;
        }
    }
    lds_barrier();
    if (wave < rows) {
        fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                         mid_amax_out, mid_suma_out, p0 + wave, lane, rot_out, s_wt[wave], gate_cap,
                                         up_cap, act, bf16_vec);
    }

    if (rows > 8u) { // block-uniform
        lds_barrier();
        if (k_half == 1u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float ts = s_tok_scale[8u + j];
                const float tb = s_tok_bias[8u + j];
                sh.epi.g[j][c_loc]        = (256.0f * static_cast<float>(acc_g0[j]) - tb) * ts * sg0;
                sh.epi.g[j][128u + c_loc] = (256.0f * static_cast<float>(acc_g1[j]) - tb) * ts * sg1;
                sh.epi.u[j][c_loc]        = (256.0f * static_cast<float>(acc_u0[j]) - tb) * ts * su0;
                sh.epi.u[j][128u + c_loc] = (256.0f * static_cast<float>(acc_u1[j]) - tb) * ts * su1;
            }
        }
        lds_barrier();
        if (8u + wave < rows) {
            fitq_bm16_w13_q256_epilogue_wave(sh.epi.g[wave], sh.epi.u[wave], os_e, sin_e, mid_bf16_out, mid_a8_out,
                                             mid_amax_out, mid_suma_out, p0 + 8u + wave, lane, rot_out,
                                             s_wt[8u + wave], gate_cap, up_cap, act, bf16_vec);
        }
    }
}

// Host: legacy BM16 tile list / reuse rule (=> `w2` keeps `reuse_tiles`), fixed upper-bound grid `(1, gy)`.
void fitq_p33_launch_dec_w13(void* stream,
                             const void* a_i8,
                             const void* amax_f32,
                             const void* suma_i32,
                             const void* expert_wts_f32,
                             const void* sorted_src_pair_i32,
                             const void* off_i32,
                             const void* w13_slab_u32,
                             const FitqExpertDesc* w13_descs_dev,
                             const void* w13_srow_f16,
                             const void* w13_osigns_u32,
                             const void* w2_sign_in_u32,
                             void* tile_ws,
                             void* mid_bf16_tmp,
                             void* mid_a8_out,
                             void* mid_amax_out,
                             void* mid_suma_out,
                             uint32_t total_pairs,
                             const FitqMoeParams& p,
                             const FitqBf16SharedArgs* shared) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
        fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 16u);
    }
    const uint32_t max_tiles = std::min(total_pairs, p.num_experts);
    const uint32_t simt_rows = fitq_bm16_simt_max_rows();
    const bool     do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    uint32_t gy = fitq_avoid_2048_stall_gz(1u, 1u, max_tiles, 8u);
    FitqWmmaSharedGateUpArgs sh_dev{};
    if (do_shared) {
        const uint32_t sh_blocks = (shared->Is + 2u) / 2u; // 2 rows / block covering `Is + 1` rows
        gy                       = fitq_avoid_2048_stall_gz(1u, 1u, max_tiles + sh_blocks, 8u);
        sh_dev.x                 = static_cast<const uint16_t*>(shared->x_bf16);
        sh_dev.gw                = static_cast<const uint16_t*>(shared->gate_w);
        sh_dev.uw                = static_cast<const uint16_t*>(shared->up_w);
        sh_dev.ginp              = static_cast<const uint16_t*>(shared->gate_inp);
        sh_dev.mid               = static_cast<uint16_t*>(shared->mid_bf16);
        sh_dev.sg                = static_cast<float*>(shared->sg_f32);
        sh_dev.T                 = p.num_rows;
        sh_dev.Is                = shared->Is;
        sh_dev.routed_gy_limit   = max_tiles;
    }
    auto run = [&]<int CT, bool SH>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256_p33<CT, SH>),
                           dim3(1u, gy), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(suma_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const int32_t*>(sorted_src_pair_i32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           static_cast<int8_t*>(mid_a8_out),
                           static_cast<float*>(mid_amax_out),
                           static_cast<int32_t*>(mid_suma_out),
                           num_tiles_u32, tile_desc_u32,
                           p.hidden_size, p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation),
                           simt_rows, p.topk, sh_dev);
    };
    const int kct = fitq_p31_kct(p.code_mask); // eligibility guarantees 4 / 6 / -3
    auto run_ct = [&]<bool SH>() {
        switch (kct) {
            case 4:  run.template operator()<4, SH>();  break;
            case 6:  run.template operator()<6, SH>();  break;
            default: run.template operator()<-3, SH>(); break;
        }
    };
    detail::fitq_p33_moe_record_w13_dec(do_shared);
    if (do_shared) {
        detail::fitq_record_shared_fuse_p24_w13_launch();
        run_ct.template operator()<true>();
    } else {
        run_ct.template operator()<false>();
    }
}

// ----------------------------------------------------------------------------
// 8b. `MAGNETO_FITQ_MOE_W2_COMB_P31`: deterministic ZERO-atomic fused `w2` + scatter-combine (+ BF16 shared down),
// `T <= 16`. Grid `(H / 128, T)`, 256 threads = 8 waves x 16 output columns. Per WG (token `t`, columns
// `[n0, n0 + 128)`):
//   0. threads < topk load slot k's sorted row `pos = tok_pair_pos[t, k]` and expert `e = topk_ids[t, k]` (slot is
//      skipped iff `pos < 0`, or `e` / its code type is invalid for `kCT`, i.e. a slot the legacy `w2` never computes);
//      [kShared] waves 0..7 run the P24 / P25 `shared_down` GEMV for 16 columns each (`ci = j * 32 + lane` chunks,
//      ascending `j`, `a = 0; a += bf_dot8(down_w, mid)`, `wave32_sum`) -> `s.shd[c]`;
//   1. stage the valid slots' `mid_a8` rows (`topk * I <= 8 KiB`), barrier;
//   2. slot loop k = 0..topk-1 (block-uniform): `fitq_simt_w2_kloop<CT, 4, 1>` (exact int32 `v_dot4`), k-half shuffle,
//      `y[k][c] = (256 acc - c256 suma) * ts * s_row` (verbatim SIMT / WMMA epilogue expression), barrier;
//   3. waves own slot rows k = w, w + 8: `wave32_hadamard_lds_128_strict` -> out sign -> `bf2f(f2bf_rne(.))` (the exact
//      value the legacy `y_pair` holds), barrier;
//   4. threads < 128: `rt = 0.0f; rt += y[k][c]` over k = 0..topk-1 in canonical order (skipping invalid slots), then
//      `rt + sg[t] * shd[c]` (shared; no FMA: IEEE-strict TU) or `rt`, stored F32 / BF16-RNE.
// ZERO atomics, ZERO `y_pair` global traffic, ONE launch. LDS 17,024 B. 3 barriers, all block-uniform.
// ----------------------------------------------------------------------------
struct FitqP31SharedDown {
    const uint16_t* mid;     // [T, Is] BF16
    const float*    sg;      // [T]
    const uint16_t* down_w;  // [H, Is] BF16
    void*           sh_out;  // [T, H] F32 / BF16
    uint32_t        Is;
    uint32_t        out_f32; // 1 => F32 `sh_out`
};

struct FitqP31CombLds {
    alignas(16) int8_t a[kP31CombABytes];  // 8 KiB staged `mid_a8` rows (row k at `k * I`)
    float              y[kP31CombMaxTopk][kP31CombBN]; // 8 KiB per-slot routed rows
    float              shd[kP31CombBN];    // shared-down dot products
    int32_t            pos[kP31CombMaxTopk];
    uint32_t           e[kP31CombMaxTopk];
};
static_assert(sizeof(FitqP31CombLds) <= 17u * 1024u, "P31 comb LDS must stay <= 17 KiB");

template <int kCT>
__device__ __forceinline__ void fitq_p31_simt_w2_row(uint32_t ct,
                                                     const int8_t* __restrict__ sh_a,
                                                     const uint32_t* __restrict__ exp_st,
                                                     uint32_t I,
                                                     uint32_t row_w,
                                                     uint32_t lane,
                                                     uint32_t k_half,
                                                     int32_t (&acc)[1]) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_simt_w2_kloop<(kCT >= 0 ? kCT : 0), 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<0, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<1, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<2, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<3, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc);
                break;
            case 4u: fitq_simt_w2_kloop<4, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc); break;
            case 5u:
                if constexpr (kCT != -3) fitq_simt_w2_kloop<5, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc);
                break;
            case 6u: fitq_simt_w2_kloop<6, 4u, 1u>(sh_a, exp_st, I, row_w, lane, k_half, 1u, acc); break;
            default: break;
        }
    }
}

template <int kCT, bool kShared>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_comb_p31(const int8_t* __restrict__ mid_a8,
                            const float* __restrict__ mid_amax,
                            const int32_t* __restrict__ mid_suma,
                            const int32_t* __restrict__ topk_ids,
                            const int32_t* __restrict__ tok_pair_pos,
                            const uint32_t* __restrict__ w2_slab,
                            const FitqExpertDesc* __restrict__ descs,
                            const uint16_t* __restrict__ w2_srow_f16,
                            const uint32_t* __restrict__ w2_osigns_u32,
                            void* __restrict__ out_ptr,
                            uint32_t out_is_f32,
                            uint32_t H,
                            uint32_t I,
                            uint32_t rot_out,
                            uint32_t topk,
                            uint32_t num_experts,
                            FitqP31SharedDown shd_args) {
    static_assert(kCT == 4 || kCT == 6 || kCT == -3 || kCT == -4, "P31 comb kCT must be 4 / 6 / -3 / -4");
    constexpr int kIn = fitq_p31_inner_kct(kCT);
    const uint32_t n0 = blockIdx.x * kP31CombBN;
    const uint32_t t  = blockIdx.y;
    if (n0 >= H) return; // block-uniform, before any barrier

    __shared__ FitqP31CombLds sl;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    // 0. slot table.
    if (tid < kP31CombMaxTopk) {
        int32_t  pos = -1;
        uint32_t e   = 0u;
        if (tid < topk) {
            const uint64_t pi = static_cast<uint64_t>(t) * topk + tid;
            const int32_t  pp = tok_pair_pos[pi];
            const int32_t  ei = topk_ids[pi];
            if (pp >= 0 && ei >= 0 && static_cast<uint32_t>(ei) < num_experts &&
                fitq_p31_ct_ok<kCT>(descs[static_cast<uint32_t>(ei)].code_type)) {
                pos = pp;
                e   = static_cast<uint32_t>(ei);
            }
        }
        sl.pos[tid] = pos;
        sl.e[tid]   = e;
    }
    // 0'. shared down (independent of the slot table; P24 / P25 lane partition => bit-identical dot products).
    if constexpr (kShared) {
        const uint32_t nch = shd_args.Is >> 3;
        const uint16_t* mr = shd_args.mid + static_cast<uint64_t>(t) * shd_args.Is;
        #pragma unroll 1
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t c = wave * 16u + j;
            const uint64_t base = static_cast<uint64_t>(n0 + c) * shd_args.Is;
            float a = 0.0f;
            #pragma unroll
            for (uint32_t jj = 0u; jj < 2u; ++jj) { // `Is <= 512` => <= 2 chunks of 32 lanes x 8 BF16
                const uint32_t ci = jj * 32u + lane;
                if (ci < nch) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(shd_args.down_w + base + ci * 8u);
                    const uint4 mv = *reinterpret_cast<const uint4*>(mr + ci * 8u);
                    a += bf_dot8(wv, mv);
                }
            }
            a = wave32_sum(a);
            if (lane == 0u) sl.shd[c] = a;
        }
    }
    lds_barrier();

    // 1. stage the valid slots' `mid_a8` rows.
    {
        const uint32_t vpr = I >> 4;
        const uint32_t nv  = topk * vpr;
        for (uint32_t v = tid; v < nv; v += 256u) {
            const uint32_t k   = v / vpr;
            const uint32_t c   = (v - k * vpr) << 4;
            const int32_t  pos = sl.pos[k];
            if (pos >= 0) {
                *reinterpret_cast<uint4*>(&sl.a[k * I + c]) =
                    *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(pos) * I + c);
            }
        }
    }
    lds_barrier();

    // 2. per-slot exact int32 GEMV + verbatim pre-Hadamard epilogue -> `y[k][c]` (block-uniform slot loop, no barrier).
    const uint32_t row_w = n0 + wave * 16u;
    const uint32_t c_loc = wave * 16u + l_idx;
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t pos = sl.pos[k];
        if (pos < 0) continue; // block-uniform
        const uint32_t       e    = sl.e[k];
        const FitqExpertDesc desc = descs[e];
        const uint32_t       ct   = desc.code_type;
        int32_t acc[1] = {0};
        fitq_p31_simt_w2_row<kIn>(ct, &sl.a[k * I], w2_slab + desc.payload_offset_u32, I, row_w, lane, k_half, acc);
        acc[0] += __shfl_xor(acc[0], 16);
        if (k_half == 0u) {
            const int32_t kC256  = (kIn >= 0) ? FitqTraits<(kIn >= 0 ? kIn : 0)>::kC256 : kFitqWmmaC256Table[ct];
            const float   sr_val = __half2float(__ushort_as_half(w2_srow_f16[static_cast<uint64_t>(e) * H + row_w + l_idx]));
            const float   ts     = (mid_amax[pos] / 127.0f) * desc.unit * (1.0f / 256.0f);
            const float   tb     = static_cast<float>(kC256) * static_cast<float>(mid_suma[pos]);
            const float centered = 256.0f * static_cast<float>(acc[0]) - tb;
            sl.y[k][c_loc] = centered * ts * sr_val;
        }
    }
    lds_barrier();

    // 3. per-slot R_out^{-1} Hadamard + out signs + BF16 rounding (wave-owned rows, no barrier inside).
    {
        const uint32_t os_stride = (H + 31u) >> 5;
        for (uint32_t k = wave; k < topk; k += 8u) {
            if (sl.pos[k] < 0) continue; // wave-uniform
            const uint32_t* os_e =
                (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(sl.e[k]) * os_stride) : nullptr;
            wave32_hadamard_lds_128_strict(sl.y[k], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                float v = sl.y[k][col4 + i];
                if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                sl.y[k][col4 + i] = bf2f(f2bf_rne(v));
            }
        }
    }
    lds_barrier();

    // 4. canonical-order combine (+ shared) and store.
    if (tid < kP31CombBN) {
        const uint32_t c  = tid;
        float          rt = 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) {
            if (sl.pos[k] >= 0) rt += sl.y[k][c];
        }
        const uint64_t o = static_cast<uint64_t>(t) * H + n0 + c;
        if constexpr (kShared) {
            (void)out_ptr;    // the legacy fused combine writes `sh_out` only
            (void)out_is_f32;
            const float v = rt + shd_args.sg[t] * sl.shd[c];
            if (shd_args.out_f32 != 0u) static_cast<float*>(shd_args.sh_out)[o]    = v;
            else                        static_cast<uint16_t*>(shd_args.sh_out)[o] = f2bf_rne(v);
        } else {
            (void)shd_args;
            if (out_is_f32 != 0u) static_cast<float*>(out_ptr)[o]    = rt;
            else                  static_cast<uint16_t*>(out_ptr)[o] = f2bf_rne(rt);
        }
    }
}

// ----------------------------------------------------------------------------
// 8c. `MAGNETO_FITQ_MOE_PF_ALL_P31`: BM = 128 / BK = 128 double-buffered IU8 WMMA prefill `w2` (all code types, ONE
// launch). 256 threads = 8 N-waves x 16 columns x 8 M-tiles (16-row sub-tiles past `rows` skipped block-uniformly).
// A double buffer `x[2][128][144]` (36,864 B) unioned with `epi[16][128]` (8 KiB) + `s_tok_{scale,bias}` (1 KiB) =
// 37,888 B. Weight tiles: one-stage register ring (fetch tile t+1 while the 8 WMMAs of tile t run). Epilogue verbatim
// `k_fitq_moe_w2_het_a8_wmma_bm128_tiled` (+ the P30W2 BF16-rounded `unsafeAtomicAdd` variant). VGPRs (analytic, MUST be
// confirmed with `-Rpass-analysis=kernel-resource-usage`): 64 acc + 16 A prefetch + 4 weight + ~30 misc ~= 115.
// ----------------------------------------------------------------------------
template <int CT>
__device__ __forceinline__ void fitq_p31_bm128_w2_kloop(const int8_t* __restrict__ mid_a8,
                                                        const uint32_t* __restrict__ exp_st,
                                                        int8_t (&sh_x)[2][128][kP31Bm128Pitch],
                                                        uint32_t p0,
                                                        uint32_t rows,
                                                        uint32_t I,
                                                        uint32_t row_w,
                                                        uint32_t tid,
                                                        uint32_t lane,
                                                        uint32_t l_idx,
                                                        uint32_t k_half,
                                                        v8i32 (&acc)[8]) {
    constexpr uint32_t BK = kP31Bm128BK;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint64_t kW     = FitqTraits<CT>::kW;
    const uint32_t* w_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * kW;

    // 128 rows x 8 x 16 B = 1024 vectors per chunk: four `uint4` per thread (`v = tid + 256 * h`).
    auto prefetch_x = [&](uint32_t k_off, uint32_t h) -> uint4 {
        const uint32_t v     = tid + h * 256u;
        const uint32_t r_loc = v >> 3;
        const uint32_t c_loc = (v & 7u) << 4;
        if (r_loc < rows) {
            return *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint32_t h, uint4 val) {
        const uint32_t v = tid + h * 256u;
        *reinterpret_cast<uint4*>(&sh_x[buf_idx][v >> 3][(v & 7u) << 4]) = val;
    };

    uint32_t buf = 0u;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) store_x(0u, h, prefetch_x(0u, h));
    lds_barrier();

    const uint32_t num_kc = I / BK; // aligned: `I % 128 == 0`
    uint2 w_cur = fetch_tile_16x16_regs<CT>(w_ptr, lane);
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool     has_next = (kc + 1u < num_kc);

        uint4 x_next[4];
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            x_next[h] = has_next ? prefetch_x((kc + 1u) * BK, h) : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < 8u || has_next) {
                w_nxt = fetch_tile_16x16_regs<CT>(w_ptr + static_cast<uint64_t>(kc * 8u + ks + 1u) * kW, lane);
            }
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);
            const uint2 bf = unpack_tile_16x16_regs<CT>(w_cur, lmap);
            w_cur = w_nxt;
            #pragma unroll
            for (uint32_t ms = 0u; ms < 8u; ++ms) {
                if (ms * 16u < rows) { // block-uniform: skip empty 16-row sub-tiles
                    const uint2 af = *reinterpret_cast<const uint2*>(&sh_x[buf][ms * 16u + l_idx][k_sub_off]);
                    acc[ms] = fitq_wmma_i32_iu8(af, bf, acc[ms]);
                }
            }
        }

        if (has_next) {
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) store_x(next_buf, h, x_next[h]);
            lds_barrier();
            buf = next_buf;
        }
    }
}

// `kCT`: 4 / 6 (one compile-time K-loop), -3 (t4 / t6 2-way switch), -4 (all 7 code types).
template <int kCT>
__device__ __forceinline__ void fitq_p31_dispatch_bm128_w2(uint32_t ct,
                                                           const int8_t* __restrict__ mid_a8,
                                                           const uint32_t* __restrict__ exp_st,
                                                           int8_t (&sh_x)[2][128][kP31Bm128Pitch],
                                                           uint32_t p0, uint32_t rows, uint32_t I,
                                                           uint32_t row_w, uint32_t tid, uint32_t lane,
                                                           uint32_t l_idx, uint32_t k_half,
                                                           v8i32 (&acc)[8]) {
    if constexpr (kCT >= 0) {
        (void)ct;
        fitq_p31_bm128_w2_kloop<(kCT >= 0 ? kCT : 0)>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
    } else {
        switch (ct) {
            case 0u:
                if constexpr (kCT != -3) fitq_p31_bm128_w2_kloop<0>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 1u:
                if constexpr (kCT != -3) fitq_p31_bm128_w2_kloop<1>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 2u:
                if constexpr (kCT != -3) fitq_p31_bm128_w2_kloop<2>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 3u:
                if constexpr (kCT != -3) fitq_p31_bm128_w2_kloop<3>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 4u: fitq_p31_bm128_w2_kloop<4>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            case 5u:
                if constexpr (kCT != -3) fitq_p31_bm128_w2_kloop<5>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);
                break;
            case 6u: fitq_p31_bm128_w2_kloop<6>(mid_a8, exp_st, sh_x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc); break;
            default: break;
        }
    }
}

union FitqP31Bm128Lds {
    alignas(16) int8_t x[2][128][kP31Bm128Pitch]; // 36,864 B
    float epi[16][128];                           // 8 KiB
};
static_assert(sizeof(FitqP31Bm128Lds) + 2u * 128u * sizeof(float) == 37888u, "P31 BM128 LDS budget is 37,888 B");
static_assert(sizeof(FitqP31Bm128Lds) + 2u * 128u * sizeof(float) <= 64u * 1024u, "gfx1201: LDS <= 64 KiB / WG");

// `kAtomicF32`: `dst_f32[tok, n] += bf2f(f2bf_rne(term))` (`unsafeAtomicAdd`, P30W2 contract); else BF16 `y_pair`.
template <int kCT, bool kAtomicF32>
__global__ __launch_bounds__(256, 1)
void k_fitq_moe_w2_pf_bm128_p31(const int8_t* __restrict__ mid_a8,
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
                                const int32_t* __restrict__ src_pair_i32,
                                uint32_t topk) {
    static_assert(kCT == 4 || kCT == 6 || kCT == -3 || kCT == -4, "P31 BM128 kCT must be 4 / 6 / -3 / -4");
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;

    constexpr uint32_t BM = 128u;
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
    if (!fitq_p31_ct_ok<kCT>(ct)) return; // block-uniform, before any barrier

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5; // 0..7
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    __shared__ FitqP31Bm128Lds sh;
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

    const v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc[8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 8u; ++ms) acc[ms] = zero8;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    fitq_p31_dispatch_bm128_w2<kCT>(ct, mid_a8, exp_st, sh.x, p0, rows, I, row_w, tid, lane, l_idx, k_half, acc);

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx; // aligned: `col_g < H`
    const float sr_val   = __half2float(__ushort_as_half(sr_e[col_g]));
    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    const bool vec_store = !kAtomicF32 && ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u);

    lds_barrier(); // `sh.epi` aliases `sh.x`
    #pragma unroll
    for (uint32_t strip = 0u; strip < 8u; ++strip) {
        if (strip * 16u >= rows) break; // block-uniform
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
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                            (void)unsafeAtomicAdd(dst_f + i, bf2f(f2bf_rne(v))); // native no-return f32 add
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
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(os_e, n0 + col4 + i);
                            dst[i] = f2bf_rne(v);
                        }
                    }
                }
            }
        }
        if ((strip + 1u) * 16u < rows) lds_barrier(); // block-uniform; protects the next strip's `sh.epi` overwrite
    }
}

// ONE prefill `w2` launch (+ at most one tile-list build) for every `code_mask`: BM128 / BK128 for large buckets, else
// the existing BM64 kernel with `kCT` in {4, 6, -3, -1}. `atomic`: BF16-rounded F32 `unsafeAtomicAdd` into `out_ptr`
// (`[T, H]`, `src_pair_i32` required); else BF16 `y_pair` (`[total_pairs, H]`). Caller checked eligibility.
void fitq_p31_launch_pf_w2(hipStream_t s,
                           bool atomic,
                           const void* mid_a8,
                           const void* mid_amax,
                           const void* mid_suma,
                           const void* off_i32,
                           const void* w2_slab_u32,
                           const FitqExpertDesc* w2_descs_dev,
                           const void* w2_srow_f16,
                           const void* w2_osigns_u32,
                           void* tile_ws,
                           void* out_ptr,
                           const int32_t* src_pair_i32,
                           uint32_t total_pairs,
                           const FitqMoeParams& p) {
    const uint32_t* num_tiles_u32 = static_cast<const uint32_t*>(tile_ws);
    const uint32_t* tile_desc_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(tile_ws) + 256u);
    const uint32_t gx  = p.hidden_size / 128u;
    const int      kct = fitq_p31_kct(p.code_mask);

    if (fitq_moe_pf_all_p31_uses_bm128(p, total_pairs)) {
        // `w13` left a BM64 list: always rebuild with BM = 128 (nothing downstream of `w2` reads the tile list).
        fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 128u);
        detail::fitq_p31_moe_record(FitqP31MoeEvent::PfTilesBm128);
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 127u) / 128u + p.num_experts);
        const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run = [&]<int CT, bool A>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_pf_bm128_p31<CT, A>),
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
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, src_pair_i32, p.topk);
        };
        auto run_a = [&]<int CT>() {
            if (atomic) run.template operator()<CT, true>();
            else        run.template operator()<CT, false>();
        };
        switch (kct) {
            case 4:  run_a.template operator()<4>();  break;
            case 6:  run_a.template operator()<6>();  break;
            case -3: run_a.template operator()<-3>(); break;
            default: run_a.template operator()<-4>(); break;
        }
        detail::fitq_p31_moe_record(FitqP31MoeEvent::PfW2Bm128);
    } else {
        // Eligibility implies `fitq_moe_w13_uses_bm64` => exactly the legacy BM = 64 reuse rule.
        if (!(p.reuse_tiles && fitq_moe_reuse_tiles_p17_enabled())) {
            fitq_p30w2_build_tiles(s, off_i32, tile_ws, p.num_experts, 64u);
        }
        const uint32_t max_tiles = std::min(total_pairs, (total_pairs + 63u) / 64u + p.num_experts);
        const uint32_t gy        = fitq_avoid_2048_stall_gz(gx, 1u, max_tiles, 8u);
        auto run = [&]<bool Opt, int CT, bool A>() {
            // `kRoundBf16 == A`: the atomic variant rounds every per-pair term to BF16 (P30W2 contract).
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma_bm64_tiled<2, A, Opt, CT, A>),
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
                               num_tiles_u32, tile_desc_u32,
                               p.hidden_size, p.inter_size, p.rot_out, src_pair_i32, p.topk);
        };
        const bool opt = fitq_bm64_opt_enabled();
        auto run_a = [&]<int CT>() {
            if (atomic) {
                if (opt) run.template operator()<true, CT, true>();
                else     run.template operator()<false, CT, true>();
            } else {
                if (opt) run.template operator()<true, CT, false>();
                else     run.template operator()<false, CT, false>();
            }
        };
        switch (kct) {
            case 4:  run_a.template operator()<4>();  break;
            case 6:  run_a.template operator()<6>();  break;
            case -3: run_a.template operator()<-3>(); break;
            default: run_a.template operator()<-1>(); break;
        }
        detail::fitq_p31_moe_record(FitqP31MoeEvent::PfW2Bm64);
    }
    if (atomic) detail::fitq_p31_moe_record(FitqP31MoeEvent::PfW2Atomic);
}

} // namespace

// ---- 8d. host eligibility predicates ----
bool fitq_moe_dec_unified_p31_eligible(const FitqMoeParams& p, uint32_t w2_rot_in, uint32_t total_pairs,
                                       uint32_t max_rows_per_expert) noexcept {
    return fitq_p31_moe_dec_unified_enabled() && total_pairs != 0u && max_rows_per_expert != 0u &&
           max_rows_per_expert <= 16u && p.num_rows != 0u && p.num_experts != 0u && p.num_experts <= 65535u &&
           p.topk != 0u && p.inter_size == kP30W2DecI && w2_rot_in == kP30W2DecI && (p.hidden_size & 127u) == 0u &&
           p.hidden_size >= 128u && p.hidden_size <= kFitqSimtKCapW13 && p.rot_out >= 1u && p.rot_out <= 128u;
}

bool fitq_moe_w13_dec_p33_eligible(const FitqMoeParams& p, uint32_t w2_rot_in, uint32_t total_pairs,
                                   uint32_t max_rows_per_expert) noexcept {
    const uint32_t m = p.code_mask & 0x7Fu;
    return fitq_p33_moe_w13_dec_enabled() && total_pairs != 0u && max_rows_per_expert != 0u &&
           max_rows_per_expert <= 16u && p.num_rows != 0u && p.num_experts != 0u && p.num_experts <= 65535u &&
           p.topk != 0u && p.inter_size == kP30W2DecI && w2_rot_in == kP30W2DecI && (p.hidden_size & 127u) == 0u &&
           p.hidden_size >= 128u && p.hidden_size <= kFitqSimtKCapW13 && p.rot_out >= 1u && p.rot_out <= 128u &&
           (m == 0x10u || m == 0x40u || m == 0x50u);
}

bool fitq_moe_w2_comb_p31_eligible(const FitqMoeParams& p, uint32_t total_pairs) noexcept {
    const uint32_t ro = p.rot_out;
    return fitq_p31_moe_w2_comb_enabled() && total_pairs != 0u && p.num_rows != 0u && p.num_rows <= 16u &&
           p.topk != 0u && p.topk <= kP31CombMaxTopk && p.num_experts != 0u && p.num_experts <= 65535u &&
           (p.hidden_size & 127u) == 0u && (p.inter_size & 127u) == 0u && p.hidden_size >= 128u &&
           p.inter_size >= 128u && static_cast<uint64_t>(p.topk) * p.inter_size <= kP31CombABytes && ro >= 1u &&
           ro <= kP31CombBN && (ro & (ro - 1u)) == 0u;
}

bool fitq_moe_pf_all_p31_eligible(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert) noexcept {
    return fitq_p31_moe_pf_all_enabled() && total_pairs != 0u && max_rows_per_expert > 16u && p.num_experts != 0u &&
           p.num_experts <= 65535u && p.topk != 0u && (((p.hidden_size | p.inter_size) & 127u) == 0u) &&
           p.hidden_size >= 128u && p.inter_size >= 128u && p.rot_out >= 1u && p.rot_out <= 128u &&
           fitq_moe_w13_uses_bm64(p, total_pairs) && !fitq_moe_w13_uses_bm128(p, total_pairs, max_rows_per_expert) &&
           !fitq_moe_bm64_1x8_enabled() && !fitq_moe_pf_p30_eligible(p, total_pairs, max_rows_per_expert);
}

bool fitq_moe_pf_all_p31_uses_bm128(const FitqMoeParams& p, uint32_t total_pairs) noexcept {
    return static_cast<uint64_t>(total_pairs) >= static_cast<uint64_t>(kP31PfBm128MinAvgRows) * p.num_experts;
}

// ---- 8e. public launchers ----
void launch_fitq_moe_w13_p31(void* stream,
                             const void* a_i8,
                             const void* amax_f32,
                             const void* suma_i32,
                             const void* expert_wts_f32,
                             const void* sorted_src_pair_i32,
                             void* a_sorted_i8,
                             void* amax_sorted_f32,
                             void* suma_sorted_i32,
                             void* wts_sorted_f32,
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
                             const FitqMoeParams& p,
                             const void* active_pairs_i32,
                             const FitqBf16SharedArgs* shared) {
    const bool ptrs_ok = sorted_src_pair_i32 != nullptr && active_pairs_i32 == nullptr && tile_ws != nullptr &&
                         off_i32 != nullptr && (p.rot_out <= 1u || w13_osigns_u32 != nullptr) &&
                         w2_sign_in_u32 != nullptr && mid_a8_out != nullptr && mid_amax_out != nullptr &&
                         mid_suma_out != nullptr;
    // P33 (`MAGNETO_FITQ_MOE_W13_DEC_P33`) takes precedence over P31 / P30W2 for the t4 / t6 decode shape.
    if (ptrs_ok && fitq_moe_w13_dec_p33_eligible(p, w2_rot_in, total_pairs, max_rows_per_expert)) {
        fitq_p33_launch_dec_w13(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, off_i32,
                                w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, tile_ws,
                                mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs, p, shared);
        return;
    }
    const bool ok = ptrs_ok && fitq_moe_dec_unified_p31_eligible(p, w2_rot_in, total_pairs, max_rows_per_expert);
    if (ok) {
        fitq_p31_launch_dec_w13(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, off_i32,
                                w13_slab_u32, w13_descs_dev, w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, tile_ws,
                                mid_bf16_tmp, mid_a8_out, mid_amax_out, mid_suma_out, total_pairs, p, shared);
        return;
    }
    launch_fitq_moe_w13_p30w2(stream, a_i8, amax_f32, suma_i32, expert_wts_f32, sorted_src_pair_i32, a_sorted_i8,
                              amax_sorted_f32, suma_sorted_i32, wts_sorted_f32, off_i32, w13_slab_u32, w13_descs_dev,
                              w13_srow_f16, w13_osigns_u32, w2_sign_in_u32, w2_rot_in, tile_ws, mid_bf16_tmp,
                              mid_a8_out, mid_amax_out, mid_suma_out, total_pairs, max_rows_per_expert, p,
                              active_pairs_i32, shared);
}

bool launch_fitq_moe_w2_comb_p31(void* stream,
                                 const void* mid_a8,
                                 const void* mid_amax,
                                 const void* mid_suma,
                                 const void* topk_ids_i32,
                                 const void* tok_pair_pos_i32,
                                 const void* w2_slab_u32,
                                 const FitqExpertDesc* w2_descs_dev,
                                 const void* w2_srow_f16,
                                 const void* w2_osigns_u32,
                                 void* out_ptr,
                                 bool out_is_f32,
                                 uint32_t total_pairs,
                                 const FitqMoeParams& p,
                                 const FitqBf16SharedArgs* shared) {
    if (!fitq_moe_w2_comb_p31_eligible(p, total_pairs)) return false;
    if (mid_a8 == nullptr || mid_amax == nullptr || mid_suma == nullptr || topk_ids_i32 == nullptr ||
        tok_pair_pos_i32 == nullptr || w2_slab_u32 == nullptr || w2_descs_dev == nullptr || w2_srow_f16 == nullptr ||
        (p.rot_out > 1u && w2_osigns_u32 == nullptr)) {
        return false;
    }
    const uint32_t T = p.num_rows, H = p.hidden_size;
    const bool do_shared = fitq_bf16_shared_fuse_eligible(shared, T, H);
    if (!do_shared && out_ptr == nullptr) return false;
    FitqP31SharedDown sd{};
    if (do_shared) {
        sd.mid     = static_cast<const uint16_t*>(shared->mid_bf16);
        sd.sg      = static_cast<const float*>(shared->sg_f32);
        sd.down_w  = static_cast<const uint16_t*>(shared->down_w);
        sd.sh_out  = shared->sh_out;
        sd.Is      = shared->Is;
        sd.out_f32 = shared->sh_out_is_f32 ? 1u : 0u;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    auto run = [&]<int CT, bool SH>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_comb_p31<CT, SH>),
                           dim3(H / kP31CombBN, T), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(topk_ids_i32),
                           static_cast<const int32_t*>(tok_pair_pos_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           out_ptr, out_is_f32 ? 1u : 0u,
                           H, p.inter_size, p.rot_out, p.topk, p.num_experts, sd);
    };
    auto run_ct = [&]<bool SH>() {
        switch (fitq_p31_kct(p.code_mask)) {
            case 4:  run.template operator()<4, SH>();  break;
            case 6:  run.template operator()<6, SH>();  break;
            case -3: run.template operator()<-3, SH>(); break;
            default: run.template operator()<-4, SH>(); break;
        }
    };
    detail::fitq_p31_moe_record(FitqP31MoeEvent::W2Comb);
    if (do_shared) {
        detail::fitq_p31_moe_record(FitqP31MoeEvent::W2CombShared);
        run_ct.template operator()<true>();
    } else {
        run_ct.template operator()<false>();
    }
    return true;
}

void launch_fitq_moe_w2_p31(void* stream,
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
    const bool ok = tile_ws != nullptr && off_i32 != nullptr && y_pair_bf16_out != nullptr && mid_a8 != nullptr &&
                    mid_amax != nullptr && mid_suma != nullptr && (p.rot_out <= 1u || w2_osigns_u32 != nullptr) &&
                    fitq_moe_pf_all_p31_eligible(p, total_pairs, max_rows_per_expert);
    if (!ok) {
        launch_fitq_moe_w2_p30w2(stream, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32, w2_descs_dev, w2_srow_f16,
                                 w2_osigns_u32, tile_ws, y_pair_bf16_out, total_pairs, max_rows_per_expert, p);
        return;
    }
    fitq_p31_launch_pf_w2(static_cast<hipStream_t>(stream), /*atomic=*/false, mid_a8, mid_amax, mid_suma, off_i32,
                          w2_slab_u32, w2_descs_dev, w2_srow_f16, w2_osigns_u32, tile_ws, y_pair_bf16_out,
                          nullptr, total_pairs, p);
}

bool launch_fitq_moe_w2_atomic_sh_p31(void* stream,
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
                                      void* dst_f32,
                                      uint32_t total_pairs,
                                      uint32_t max_rows_per_expert,
                                      const FitqMoeParams& p,
                                      const FitqBf16SharedArgs* shared,
                                      bool dst_pre_seeded) {
    // The P30W2 atomic gate / contract stays authoritative: if it refuses, P31 launches nothing either.
    if (!fitq_moe_w2_atomic_sh_p30w2_eligible(p, total_pairs, max_rows_per_expert, dst_f32, src_pair_i32, tile_ws,
                                              shared)) {
        return false;
    }
    const bool p31_ok = off_i32 != nullptr && mid_a8 != nullptr && mid_amax != nullptr && mid_suma != nullptr &&
                        (p.rot_out <= 1u || w2_osigns_u32 != nullptr) &&
                        fitq_moe_pf_all_p31_eligible(p, total_pairs, max_rows_per_expert);
    if (!p31_ok) {
        return launch_fitq_moe_w2_atomic_sh_p30w2(stream, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32,
                                                  w2_descs_dev, w2_srow_f16, w2_osigns_u32, src_pair_i32, tile_ws,
                                                  dst_f32, total_pairs, max_rows_per_expert, p, shared,
                                                  dst_pre_seeded);
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t T = p.num_rows, H = p.hidden_size;
    // `dst_f32` initialisation, stream-ordered BEFORE the routed atomics (HipGraph: kernel / memset node).
    if (fitq_bf16_shared_fuse_eligible(shared, T, H)) {
        detail::fitq_p30w2_launch_shared_seed(stream, *shared, T, H, dst_f32);
        detail::fitq_p31_moe_record(FitqP31MoeEvent::PfDstInit);
    } else if (!dst_pre_seeded) {
        (void)hipMemsetAsync(dst_f32, 0, static_cast<size_t>(T) * H * sizeof(float), s);
        detail::fitq_p31_moe_record(FitqP31MoeEvent::PfDstInit);
    }
    fitq_p31_launch_pf_w2(s, /*atomic=*/true, mid_a8, mid_amax, mid_suma, off_i32, w2_slab_u32, w2_descs_dev,
                          w2_srow_f16, w2_osigns_u32, tile_ws, dst_f32, static_cast<const int32_t*>(src_pair_i32),
                          total_pairs, p);
    return true;
}

} // namespace magneto::kernels
