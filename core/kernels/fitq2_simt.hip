// core/kernels/fitq2_simt.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ 2.0 SIMT Kernels
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake`.
// Zero register spills (`PRIV=0, VSP=0, SSP=0`), LDS-only `g_inv=0` barriers (`lds_barrier()`),
// `rows_exact` 0-bit-diff (`M=1 == M=4 == M=8`), and 100% bit-exact conformance with FITQ 2.0
// (`FORMAT.md`) across all 15 unified trellis codes (`fq0p5`..`fq6`), `plain8`, native `input_major`
// `[K/16, N/16, W]` tiles, FP32 `s_row`, block-128 dynamic A8 activations, and all power-of-2
// rotations `rot_in` in [1..4096], `rot_out` in [1..128].

#include "fitq2_device.cuh"

#include <type_traits>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

// ============================================================================
// 1. G0 General Ring Decoder (All 15 FITQ 2.0 Codes, Full Tiles + Short Rings)
// ============================================================================

__device__ __forceinline__ uint32_t ring2_window_dev(const uint32_t* __restrict__ w,
                                                     uint32_t B,
                                                     uint32_t e,
                                                     uint32_t L) {
    const uint32_t s0 = (e + B - L) % B;
    if ((B & 31u) == 0u) {
        const uint32_t nw  = B >> 5;
        const uint32_t j0  = s0 >> 5;
        const uint32_t j1  = (j0 + 1u < nw) ? (j0 + 1u) : 0u;
        const uint32_t off = s0 & 31u;
        uint32_t s = fitq_align_msb_window(w[j0], w[j1], off);
        if (L == 24u) s >>= 8;
        return s;
    }
    uint32_t s = 0u;
    for (uint32_t i = 0u; i < L; ++i) {
        uint32_t pos = s0 + i;
        if (pos >= B) pos -= B;
        const uint32_t bit = (w[pos >> 5] >> (31u - (pos & 31u))) & 1u;
        s = (s << 1) | bit;
    }
    return s;
}

template <int CT>
__device__ __forceinline__ uint32_t ring2_fine_word_dev(const uint32_t* __restrict__ wf, uint32_t t) {
    using Tr = Fitq2Traits<CT>;
    if constexpr (Tr::kF == 0u) {
        (void)wf;
        (void)t;
        return 0u;
    } else if constexpr (Tr::kF == 1u) {
        return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    } else if constexpr (Tr::kF == 2u) {
        return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    } else if constexpr (Tr::kF == 3u) {
        const uint32_t g = t >> 3;
        const uint32_t s = t & 7u;
        if (s == 0u) return wf[3u * g + 0u] & 0x07070707u;
        if (s == 1u) return (wf[3u * g + 0u] >> 3) & 0x07070707u;
        if (s == 2u) return wf[3u * g + 1u] & 0x07070707u;
        if (s == 3u) return (wf[3u * g + 1u] >> 3) & 0x07070707u;
        if (s == 4u) return wf[3u * g + 2u] & 0x07070707u;
        if (s == 5u) return (wf[3u * g + 2u] >> 3) & 0x07070707u;
        if (s == 6u) {
            return ((wf[3u * g + 0u] >> 6) & 0x03030303u) | ((wf[3u * g + 1u] >> 4) & 0x04040404u);
        }
        return ((wf[3u * g + 1u] >> 7) & 0x01010101u) | ((wf[3u * g + 2u] >> 5) & 0x06060606u);
    } else { // kF == 4u
        const uint32_t u = wf[t >> 1];
        return ((t & 1u) != 0u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
}

template <int CT>
__global__ __launch_bounds__(64, 4)
void k_fitq2_decode_rings(const uint32_t* __restrict__ streams,
                          uint8_t* __restrict__ q_out,
                          uint32_t nvals,
                          uint32_t ring_words,
                          uint32_t num_rings) {
    using Tr = Fitq2Traits<CT>;
    const uint32_t ring_idx = blockIdx.x;
    if (ring_idx >= num_rings) return;

    const uint32_t n_steps = nvals / Tr::kV;
    const uint32_t B_c     = n_steps * Tr::kScBits;
    const uint32_t W_c     = (B_c + 31u) >> 5;
    const uint32_t* rw     = streams + static_cast<uint64_t>(ring_idx) * ring_words;
    uint32_t* dst32        = reinterpret_cast<uint32_t*>(q_out + static_cast<uint64_t>(ring_idx) * nvals);

    for (uint32_t t = threadIdx.x; t < n_steps; t += blockDim.x) {
        const uint32_t st = ring2_window_dev(rw, B_c, (t + 1u) * Tr::kScBits, Tr::kL);
        const uint32_t ph = t & 3u;

        if constexpr (Tr::kV == 16u) {
            const uint32_t A = st * fq2_k0(ph);
            const uint32_t S = (Tr::kFamily == Fitq2Family::V16Tern)
                             ? (A - ((A >> 1) & 0x55555555u))
                             : A;
            dst32[4u * t + 0u] = S & 0x03030303u;
            dst32[4u * t + 1u] = (S >> 2) & 0x03030303u;
            dst32[4u * t + 2u] = (S >> 4) & 0x03030303u;
            dst32[4u * t + 3u] = (S >> 6) & 0x03030303u;
        } else if constexpr (Tr::kV == 8u) {
            const uint32_t A = st * fq2_k0(ph);
            if constexpr (Tr::kFamily == Fitq2Family::U4V8) {
                dst32[2u * t + 0u] = A & 0x0F0F0F0Fu;
                dst32[2u * t + 1u] = (A >> 4) & 0x0F0F0F0Fu;
            } else {
                const uint32_t B = st * fq2_k1(ph);
                dst32[2u * t + 0u] = fq2_q2_from_word(A);
                dst32[2u * t + 1u] = fq2_q2_from_word(B);
            }
        } else { // kV == 4u
            uint32_t cv = 0u;
            if constexpr (Tr::kFamily == Fitq2Family::Q2) {
                cv = fq2_q2_from_word(st * fq2_k0(ph));
            } else if constexpr (Tr::kFamily == Fitq2Family::Q3) {
                cv = fq2_q3_dev(st, ph);
            } else {
                cv = fq2_q4_dev(st, ph);
            }
            if constexpr (!Tr::kSplit) {
                dst32[t] = cv;
            } else {
                const uint32_t fv = ring2_fine_word_dev<CT>(rw + W_c, t);
                dst32[t] = Tr::kSc * cv + Tr::kDelta * fv;
            }
        }
    }
}

template <int CT>
void dispatch_decode_rings_ct(hipStream_t s,
                              const uint32_t* streams,
                              uint8_t* q_out,
                              uint32_t nvals,
                              uint32_t num_rings) {
    using Tr = Fitq2Traits<CT>;
    const uint32_t n_steps = nvals / Tr::kV;
    const uint32_t wc      = (n_steps * Tr::kScBits + 31u) >> 5;
    uint32_t wf = 0u;
    if constexpr (Tr::kF == 1u)      wf = (n_steps + 7u) >> 3;
    else if constexpr (Tr::kF == 2u) wf = n_steps >> 2;
    else if constexpr (Tr::kF == 3u) wf = (3u * n_steps + 7u) >> 3;
    else if constexpr (Tr::kF == 4u) wf = n_steps >> 1;
    const uint32_t rw = wc + wf;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_decode_rings<CT>),
                       dim3(num_rings), dim3(64), 0, s,
                       streams, q_out, nvals, rw, num_rings);
}

// ============================================================================
// 2. Fused Input Rotation `R_in` + Block-128 Dynamic A8 Quantizer (FORMAT.md §4)
// ============================================================================

__device__ __forceinline__ float block_reduce_max_f32(float v, float* __restrict__ red_f, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off));
    }
    if (lane == 0u) red_f[wave] = v;
    lds_barrier();
    float m = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, red_f[w]);
    lds_barrier();
    return m;
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t v, int32_t* __restrict__ red_i, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    if (lane == 0u) red_i[wave] = v;
    lds_barrier();
    int32_t s = 0;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) s += red_i[w];
    lds_barrier();
    return s;
}

// Fast zero-LDS-Hadamard path for the canonical FITQ 2.0 case: `rot_in == 128 && b_a8 == 128`.
// Each wave32 owns a 128-element block (4 elements/lane): warp Hadamard-128 + warp max/quant/sum in registers!
// Only `s_wsuma[64]` (256 B LDS) is used so thread 0 sums `weighted_suma` in strictly ascending block order (0-bit-diff).
__device__ __forceinline__ void fitq2_rot128_quant_b128_row(const uint16_t* __restrict__ xr,
                                                            const uint32_t* __restrict__ sign_in_u32,
                                                            int8_t* __restrict__ ar,
                                                            float* __restrict__ scale_row,
                                                            float* __restrict__ wsuma_dst,
                                                            uint32_t K,
                                                            float* __restrict__ s_wsuma) {
    const uint32_t tid       = threadIdx.x;
    const uint32_t wave      = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t num_waves = blockDim.x >> 5;
    const uint32_t num_blks  = K >> 7;
    const float    inv_s128  = 1.0f / sqrtf(128.0f);

    for (uint32_t blk = wave; blk < num_blks; blk += num_waves) {
        const uint2 raw = reinterpret_cast<const uint2*>(xr + blk * 128u)[lane];
        float v0 = bf_lo(raw.x), v1 = bf_hi(raw.x);
        float v2 = bf_lo(raw.y), v3 = bf_hi(raw.y);

        const uint32_t sw = sign_in_u32[blk * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;

        // Stride 1
        {
            const float t0 = v0 + v1, t1 = v0 - v1;
            const float t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        // Stride 2
        {
            const float t0 = v0 + v2, t2 = v0 - v2;
            const float t1 = v1 + v3, t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        // Strides 4, 8, 16, 32, 64 via wave32 shfl_xor
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool  hi = (lane & mask) != 0u;
            const float b0 = __shfl_xor(v0, static_cast<int>(mask));
            const float b1 = __shfl_xor(v1, static_cast<int>(mask));
            const float b2 = __shfl_xor(v2, static_cast<int>(mask));
            const float b3 = __shfl_xor(v3, static_cast<int>(mask));
            v0 = hi ? (b0 - v0) : (v0 + b0);
            v1 = hi ? (b1 - v1) : (v1 + b1);
            v2 = hi ? (b2 - v2) : (v2 + b2);
            v3 = hi ? (b3 - v3) : (v3 + b3);
        }

        v0 *= inv_s128;
        v1 *= inv_s128;
        v2 *= inv_s128;
        v3 *= inv_s128;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, 1e-8f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off));
        }

        const float s_inv = 127.0f / amax;
        const float sc    = amax / 127.0f;

        int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
        int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
        int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
        int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
        if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

        reinterpret_cast<uint32_t*>(ar + blk * 128u)[lane] = pack4_i8(q0, q1, q2, q3);

        int32_t lsum = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor(lsum, off);
        }
        if (lane == 0u) {
            scale_row[blk] = sc;
            s_wsuma[blk]   = sc * static_cast<float>(lsum);
        }
    }
    lds_barrier();

    if (tid == 0u) {
        float wsuma = 0.0f;
        for (uint32_t b = 0u; b < num_blks; ++b) {
            wsuma += s_wsuma[b];
        }
        *wsuma_dst = wsuma;
    }
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_rotate_quant_a8_b128_fast128(const uint16_t* __restrict__ x_bf16,
                                          const uint32_t* __restrict__ sign_in_u32,
                                          int8_t* __restrict__ a_i8_out,
                                          float* __restrict__ scale_blk_out,
                                          float* __restrict__ wsuma_out,
                                          uint32_t M,
                                          uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_wsuma[64]; // K <= 8192 => <= 64 blocks
    const uint32_t num_blks = K >> 7;
    fitq2_rot128_quant_b128_row(x_bf16 + static_cast<uint64_t>(row) * K,
                                sign_in_u32,
                                a_i8_out + static_cast<uint64_t>(row) * K,
                                scale_blk_out + static_cast<uint64_t>(row) * num_blks,
                                wsuma_out + row,
                                K,
                                s_wsuma);
}

__device__ __forceinline__ void fitq2_rotate_quant_b128_generic_row(const uint16_t* __restrict__ xr,
                                                                    const uint32_t* __restrict__ sign_in_u32,
                                                                    int8_t* __restrict__ ar,
                                                                    float* __restrict__ scale_row,
                                                                    float* __restrict__ wsuma_dst,
                                                                    uint32_t K,
                                                                    uint32_t rot_in,
                                                                    uint32_t b_a8,
                                                                    float* __restrict__ smem,
                                                                    float* __restrict__ s_wsuma,
                                                                    float* __restrict__ red_f,
                                                                    int32_t* __restrict__ red_i) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (b_a8 <= 4096u) {
        const uint32_t unit_sz  = (rot_in > b_a8) ? rot_in : b_a8;
        const uint32_t chunk_sz = (unit_sz > 1u) ? ((4096u / unit_sz) * unit_sz) : 4096u;
        float running_wsuma     = 0.0f;

        for (uint32_t base = 0u; base < K; base += chunk_sz) {
            const uint32_t len = min(chunk_sz, K - base);
            for (uint32_t i = tid; i < len; i += 256u) {
                float v = bf2f(xr[base + i]);
                if (rot_in > 1u && sign_in_u32 != nullptr) v *= fitq_sign_at(sign_in_u32, base + i);
                smem[i] = v;
            }
            lds_barrier();
            block_hadamard_lds_strict(smem, len, rot_in, tid);

            const uint32_t chunk_blks = len / b_a8;
            const uint32_t blk_off    = base / b_a8;

            if (b_a8 <= 256u) {
                for (uint32_t b = wave; b < chunk_blks; b += 8u) {
                    float lmax = 1e-8f;
                    for (uint32_t i = lane; i < b_a8; i += 32u) {
                        lmax = fmaxf(lmax, fabsf(smem[b * b_a8 + i]));
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
                    const float inv_s = 127.0f / lmax;
                    const float sc    = lmax / 127.0f;
                    int32_t lsum = 0;
                    for (uint32_t i = lane; i < b_a8; i += 32u) {
                        int32_t qi = static_cast<int32_t>(rintf(smem[b * b_a8 + i] * inv_s));
                        if (qi > 127) qi = 127;
                        else if (qi < -127) qi = -127;
                        ar[base + b * b_a8 + i] = static_cast<int8_t>(qi);
                        lsum += qi;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
                    if (lane == 0u) {
                        scale_row[blk_off + b] = sc;
                        s_wsuma[b]             = sc * static_cast<float>(lsum);
                    }
                }
                lds_barrier();
                if (tid == 0u) {
                    for (uint32_t b = 0u; b < chunk_blks; ++b) running_wsuma += s_wsuma[b];
                }
                lds_barrier();
            } else {
                // b_a8 in {512, 1024, 2048, 4096}: all 256 threads cooperate per block
                for (uint32_t b = 0u; b < chunk_blks; ++b) {
                    const uint32_t boff = b * b_a8;
                    float lmax = 1e-8f;
                    for (uint32_t i = tid; i < b_a8; i += 256u) {
                        lmax = fmaxf(lmax, fabsf(smem[boff + i]));
                    }
                    const float amax  = block_reduce_max_f32(lmax, red_f, tid);
                    const float inv_s = 127.0f / amax;
                    const float sc    = amax / 127.0f;
                    int32_t lsum = 0;
                    for (uint32_t i = tid; i < b_a8; i += 256u) {
                        int32_t qi = static_cast<int32_t>(rintf(smem[boff + i] * inv_s));
                        if (qi > 127) qi = 127;
                        else if (qi < -127) qi = -127;
                        ar[base + boff + i] = static_cast<int8_t>(qi);
                        lsum += qi;
                    }
                    const int32_t sum_a = block_reduce_sum_i32(lsum, red_i, tid);
                    if (tid == 0u) {
                        scale_row[blk_off + b] = sc;
                        running_wsuma += sc * static_cast<float>(sum_a);
                    }
                }
                lds_barrier();
            }
        }
        if (tid == 0u) *wsuma_dst = running_wsuma;
        return;
    }

    // Whole-token A8 with K > 4096 (b_a8 == K > 4096): 2-pass over 4096-element chunks
    const uint32_t chunk_sz = (rot_in > 1u) ? ((4096u / rot_in) * rot_in) : 4096u;
    float local_max = 1e-8f;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = bf2f(xr[base + i]);
            if (rot_in > 1u && sign_in_u32 != nullptr) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds_strict(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) local_max = fmaxf(local_max, fabsf(smem[i]));
        lds_barrier();
    }
    const float amax  = block_reduce_max_f32(local_max, red_f, tid);
    const float inv_s = 127.0f / amax;
    const float sc    = amax / 127.0f;

    int32_t local_sum = 0;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = bf2f(xr[base + i]);
            if (rot_in > 1u && sign_in_u32 != nullptr) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds_strict(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            int32_t qi = static_cast<int32_t>(rintf(smem[i] * inv_s));
            if (qi > 127) qi = 127;
            else if (qi < -127) qi = -127;
            ar[base + i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        lds_barrier();
    }
    const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
    if (tid == 0u) {
        scale_row[0] = sc;
        *wsuma_dst   = sc * static_cast<float>(sum_a);
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_rotate_quant_a8_b128_generic(const uint16_t* __restrict__ x_bf16,
                                          const uint32_t* __restrict__ sign_in_u32,
                                          int8_t* __restrict__ a_i8_out,
                                          float* __restrict__ scale_blk_out,
                                          float* __restrict__ wsuma_out,
                                          uint32_t M,
                                          uint32_t K,
                                          uint32_t rot_in,
                                          uint32_t b_a8) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float   smem[4096];
    __shared__ float   s_wsuma[256];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint32_t num_blks = K / b_a8;
    fitq2_rotate_quant_b128_generic_row(x_bf16 + static_cast<uint64_t>(row) * K,
                                        sign_in_u32,
                                        a_i8_out + static_cast<uint64_t>(row) * K,
                                        scale_blk_out + static_cast<uint64_t>(row) * num_blks,
                                        wsuma_out + row,
                                        K, rot_in, b_a8,
                                        smem, s_wsuma, red_f, red_i);
}

__device__ __forceinline__ uint32_t fitq2_resolve_expert_row(const int32_t* __restrict__ ids_or_off,
                                                             bool is_grouped_off,
                                                             uint32_t num_experts,
                                                             uint32_t row) {
    if (!is_grouped_off) {
        return static_cast<uint32_t>(ids_or_off[row]);
    }
    uint32_t lo = 0u, hi = num_experts;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (static_cast<uint32_t>(ids_or_off[mid]) <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_rotate_quant_a8_b128_expert_fast128(const uint16_t* __restrict__ x_bf16,
                                                 const int32_t* __restrict__ ids_or_off,
                                                 bool is_grouped_off,
                                                 uint32_t num_experts,
                                                 const uint32_t* __restrict__ sign_in_table,
                                                 int8_t* __restrict__ a_i8_out,
                                                 float* __restrict__ scale_blk_out,
                                                 float* __restrict__ wsuma_out,
                                                 uint32_t total_pairs,
                                                 uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= total_pairs) return;
    if (is_grouped_off && row >= static_cast<uint32_t>(ids_or_off[num_experts])) return;

    __shared__ float s_wsuma[64];
    const uint32_t e           = fitq2_resolve_expert_row(ids_or_off, is_grouped_off, num_experts, row);
    const uint32_t sign_stride = (K + 31u) >> 5;
    const uint32_t* sin_u32    = sign_in_table + static_cast<uint64_t>(e) * sign_stride;
    const uint32_t num_blks    = K >> 7;

    fitq2_rot128_quant_b128_row(x_bf16 + static_cast<uint64_t>(row) * K,
                                sin_u32,
                                a_i8_out + static_cast<uint64_t>(row) * K,
                                scale_blk_out + static_cast<uint64_t>(row) * num_blks,
                                wsuma_out + row,
                                K,
                                s_wsuma);
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_rotate_quant_a8_b128_expert_generic(const uint16_t* __restrict__ x_bf16,
                                                 const int32_t* __restrict__ ids_or_off,
                                                 bool is_grouped_off,
                                                 uint32_t num_experts,
                                                 const uint32_t* __restrict__ sign_in_table,
                                                 int8_t* __restrict__ a_i8_out,
                                                 float* __restrict__ scale_blk_out,
                                                 float* __restrict__ wsuma_out,
                                                 uint32_t total_pairs,
                                                 uint32_t K,
                                                 uint32_t rot_in,
                                                 uint32_t b_a8) {
    const uint32_t row = blockIdx.x;
    if (row >= total_pairs) return;
    if (is_grouped_off && row >= static_cast<uint32_t>(ids_or_off[num_experts])) return;

    const uint32_t* sin_u32 = nullptr;
    if (rot_in > 1u && sign_in_table != nullptr) {
        const uint32_t e           = fitq2_resolve_expert_row(ids_or_off, is_grouped_off, num_experts, row);
        const uint32_t sign_stride = (K + 31u) >> 5;
        sin_u32                    = sign_in_table + static_cast<uint64_t>(e) * sign_stride;
    }

    __shared__ float   smem[4096];
    __shared__ float   s_wsuma[256];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint32_t num_blks = K / b_a8;
    fitq2_rotate_quant_b128_generic_row(x_bf16 + static_cast<uint64_t>(row) * K,
                                        sin_u32,
                                        a_i8_out + static_cast<uint64_t>(row) * K,
                                        scale_blk_out + static_cast<uint64_t>(row) * num_blks,
                                        wsuma_out + row,
                                        K, rot_in, b_a8,
                                        smem, s_wsuma, red_f, red_i);
}

// ============================================================================
// 3. SIMT Dense A8 Block-128 Decode / Verify (All 15 Codes + Plain8, `rows_exact`)
// ============================================================================

__device__ __forceinline__ void store_dense_epilogue_row(const float* __restrict__ s_row_buf,
                                                         const uint32_t* __restrict__ out_signs_u32,
                                                         void* __restrict__ y_out,
                                                         uint16_t* __restrict__ y_out2,
                                                         uint32_t m_idx,
                                                         uint32_t row0,
                                                         uint32_t N,
                                                         uint32_t rot_out,
                                                         bool out_is_f32,
                                                         uint32_t out_stride,
                                                         uint32_t split_n,
                                                         uint32_t lane) {
    const uint32_t col4   = lane * 4u;
    const uint32_t g_col0 = row0 + col4;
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
        // Exact split_n output split into y_out [M, split_n] and y_out2 [M, N - split_n]
        const uint32_t ld0 = split_n;
        const uint32_t ld1 = N - split_n;
        uint16_t* const d0 = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m_idx) * ld0;
        uint16_t* const d1 = y_out2 + static_cast<uint64_t>(m_idx) * ld1;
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

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_a8_simt(const int8_t* __restrict__ a_i8,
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
    const uint32_t nb   = blockIdx.x;
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_n          = N >> 4;
    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    constexpr float kCentre      = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
    const float     eff_unit     = IS_PLAIN8 ? 1.0f : unit;
    const float     sr_u         = (row_g < N) ? (s_row_f32[row_g] * eff_unit) : 0.0f;

    __shared__ float s_y[4][128];

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        float fp32_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (valid_w && num_blks > 0u) {
            const uint32_t ti = row_w >> 4;
            for (uint32_t b = 0u; b < num_blks; ++b) {
                int32_t acc[4] = {0, 0, 0, 0};
                const uint32_t tj0 = b * tiles_per_blk;

                uint2 cur_regs = make_uint2(0u, 0u);
                if constexpr (!IS_PLAIN8) {
                    cur_regs = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj0), lane);
                }
                for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                    const uint32_t tj = tj0 + t;
                    uint2 next_regs = make_uint2(0u, 0u);
                    if constexpr (!IS_PLAIN8) {
                        if (t + 1u < tiles_per_blk) {
                            next_regs = fetch_tile2_16x16_regs<CT>(
                                tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                        }
                    }
                    uint2 q8;
                    if constexpr (IS_PLAIN8) {
                        q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                    } else {
                        q8       = unpack_tile2_16x16_regs<CT>(cur_regs, lmap);
                        cur_regs = next_regs;
                    }
                    const uint32_t col_off = (tj << 4) + (k_half << 3);
                    #pragma unroll
                    for (uint32_t dm = 0u; dm < 4u; ++dm) {
                        if (dm < mr) {
                            const uint2 a8 = *reinterpret_cast<const uint2*>(
                                a_i8 + static_cast<uint64_t>(m0 + dm) * K + col_off);
                            acc[dm] = fitq_sudot4(a8.x, q8.x, acc[dm]);
                            acc[dm] = fitq_sudot4(a8.y, q8.y, acc[dm]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const int32_t tot = acc[dm] + __shfl_xor(acc[dm], 16);
                        const float   sc  = scale_blk_f32[static_cast<uint64_t>(m0 + dm) * num_blks + b];
                        fp32_acc[dm] += sc * static_cast<float>(tot);
                    }
                }
            }
        }

        if (k_half == 0u) {
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                if (dm < mr) {
                    const float ws = wsuma_f32[m0 + dm];
                    s_y[dm][wave * 16u + n_sub] = (row_g < N) ? (sr_u * (fp32_acc[dm] - kCentre * ws)) : 0.0f;
                }
            }
        }
        lds_barrier();

        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            store_dense_epilogue_row(s_y[wave], out_signs_u32, y_out, y_out2,
                                     m0 + wave, row0, N, rot_out, out_is_f32, out_stride, split_n, lane);
        }
        lds_barrier();
    }
}

// Low-M Split-K Pass 1 for Dense SIMT (`num_splits = 4`, `rows_exact` 0-bit-diff `M=1 == M=4 == M=8`)
template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_a8_simt_splitk_p1(const int8_t* __restrict__ a_i8,
                                     const float* __restrict__ scale_blk_f32,
                                     const void* __restrict__ w_payload,
                                     float* __restrict__ partial_f32,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     uint32_t b_a8,
                                     uint32_t num_splits) {
    const uint32_t nb    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t row0  = nb * 128u;
    if (row0 >= N || split >= num_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    if (row_w >= N) return;

    const uint32_t nt_n          = N >> 4;
    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t chunk         = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg         = split * chunk;
    const uint32_t b_end         = min(num_blks, b_beg + chunk);

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  ti      = row_w >> 4;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        float fp32_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t b = b_beg; b < b_end; ++b) {
            int32_t acc[4] = {0, 0, 0, 0};
            const uint32_t tj0 = b * tiles_per_blk;

            uint2 cur_regs = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                cur_regs = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj0), lane);
            }
            for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                const uint32_t tj = tj0 + t;
                uint2 next_regs = make_uint2(0u, 0u);
                if constexpr (!IS_PLAIN8) {
                    if (t + 1u < tiles_per_blk) {
                        next_regs = fetch_tile2_16x16_regs<CT>(
                            tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                    }
                }
                uint2 q8;
                if constexpr (IS_PLAIN8) {
                    q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                } else {
                    q8       = unpack_tile2_16x16_regs<CT>(cur_regs, lmap);
                    cur_regs = next_regs;
                }
                const uint32_t col_off = (tj << 4) + (k_half << 3);
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const uint2 a8 = *reinterpret_cast<const uint2*>(
                            a_i8 + static_cast<uint64_t>(m0 + dm) * K + col_off);
                        acc[dm] = fitq_sudot4(a8.x, q8.x, acc[dm]);
                        acc[dm] = fitq_sudot4(a8.y, q8.y, acc[dm]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                if (dm < mr) {
                    const int32_t tot = acc[dm] + __shfl_xor(acc[dm], 16);
                    const float   sc  = scale_blk_f32[static_cast<uint64_t>(m0 + dm) * num_blks + b];
                    fp32_acc[dm] += sc * static_cast<float>(tot);
                }
            }
        }

        if (k_half == 0u && row_g < N) {
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                if (dm < mr) {
                    const uint64_t dst = (static_cast<uint64_t>(split) * M + (m0 + dm)) * N + row_g;
                    partial_f32[dst]   = fp32_acc[dm];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_dense_a8_simt_splitk_p2(const float* __restrict__ partial_f32,
                                     const float* __restrict__ wsuma_f32,
                                     const float* __restrict__ s_row_f32,
                                     const uint32_t* __restrict__ out_signs_u32,
                                     void* __restrict__ y_out,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t rot_out,
                                     float eff_unit,
                                     float centre,
                                     uint32_t num_splits,
                                     bool out_is_f32,
                                     uint32_t out_stride,
                                     uint16_t* __restrict__ y_out2,
                                     uint32_t split_n) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (m >= M || row0 >= N) return;

    __shared__ float s_y[128];
    const uint32_t tid   = threadIdx.x;
    const uint32_t g_col = row0 + tid;

    if (g_col < N) {
        float sum = 0.0f;
        const uint64_t split_stride = static_cast<uint64_t>(M) * N;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            sum += partial_f32[static_cast<uint64_t>(s) * split_stride + static_cast<uint64_t>(m) * N + g_col];
        }
        const float sr_u = s_row_f32[g_col] * eff_unit;
        s_y[tid] = sr_u * (sum - centre * wsuma_f32[m]);
    } else {
        s_y[tid] = 0.0f;
    }
    lds_barrier();

    if (tid < 32u) {
        wave32_hadamard_lds_128_strict(s_y, tid, rot_out);
        store_dense_epilogue_row(s_y, out_signs_u32, y_out, y_out2,
                                 m, row0, N, rot_out, out_is_f32, out_stride, split_n, tid);
    }
}

inline uint32_t avoid_2048_wave_stall_fq2(uint32_t gx, uint32_t gy, uint32_t block_threads) noexcept {
    if (gx == 0u || gy == 0u) return gx;
    const uint32_t wpb = (block_threads + 31u) >> 5;
    while (true) {
        const uint32_t total_waves = gx * gy * wpb;
        const uint32_t rem         = total_waves & 2047u;
        if (total_waves >= 1984u && (rem <= 64u || rem >= 1984u)) {
            ++gx;
            continue;
        }
        break;
    }
    return gx;
}

typedef uint32_t fq2_v4u32 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 fq2_ld_u4_nt(const uint4* p) {
    const fq2_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const fq2_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ int32_t fq2_sudot16(uint4 a8, uint4 w8, int32_t acc) {
    acc = fitq_sudot4(a8.x, w8.x, acc);
    acc = fitq_sudot4(a8.y, w8.y, acc);
    acc = fitq_sudot4(a8.z, w8.z, acc);
    acc = fitq_sudot4(a8.w, w8.w, acc);
    return acc;
}

__device__ __forceinline__ void fq2_agent_release_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ float fq2_atomic_load_f32_agent(const float* ptr) {
    return __uint_as_float(__hip_atomic_load(
        const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(ptr)),
        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

// 1-Launch Fused Split-K Dense SIMT (`num_splits = 4` or `8`, `M <= 8`, `N <= 8192`, `rows_exact` 0-bit-diff).
// Optimizations: non-temporal weight tile loads (`fetch_tile2_16x16_regs_nt`), continuous rolling tile prefetch
// across block-128 boundaries, and LDS-staged `a_i8` (zero redundant L1/L2 activation traffic across 8 waves).
// Self-resetting agent-scope arrival ticket (`global_inv = 0`, 100% HipGraph capture/replay safe).
template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_a8_simt_fused_sk(const int8_t* __restrict__ a_i8,
                                    const float* __restrict__ scale_blk_f32,
                                    const float* __restrict__ wsuma_f32,
                                    const void* __restrict__ w_payload,
                                    const float* __restrict__ s_row_f32,
                                    const uint32_t* __restrict__ out_signs_u32,
                                    void* __restrict__ y_out,
                                    float* partial_f32,
                                    uint32_t* counters,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rot_out,
                                    uint32_t b_a8,
                                    float unit,
                                    uint32_t num_splits,
                                    bool out_is_f32,
                                    uint32_t out_stride,
                                    uint16_t* __restrict__ y_out2,
                                    uint32_t split_n) {
    union SharedBuf {
        alignas(16) int8_t a8[4][512]; // 2 KiB: stages [mr][chunk_bytes] when chunk_bytes <= 512
        alignas(16) float  y[8][128];  // 4 KiB: epilogue Hadamard buffer
    };
    __shared__ SharedBuf sh;
    __shared__ uint32_t  s_last;

    const uint32_t nb    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t row0  = nb * 128u;
    if (row0 >= N || split >= num_splits) return; // block-uniform (incl. stall-avoidance padding)

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_n          = N >> 4;
    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t chunk         = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg         = split * chunk;
    const uint32_t b_end         = min(num_blks, b_beg + chunk);
    const uint32_t k_beg         = b_beg * b_a8;
    const uint32_t chunk_bytes   = (b_end > b_beg) ? ((b_end - b_beg) * b_a8) : 0u;
    const bool     stage_a_lds   = (chunk_bytes > 0u && chunk_bytes <= 512u && (chunk_bytes & 15u) == 0u);
    const uint32_t tj_beg        = b_beg * tiles_per_blk;
    const uint32_t tj_end        = b_end * tiles_per_blk;

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  ti      = row_w >> 4;
    (void)streams;
    (void)p8_u8;
    (void)lmap;
    (void)nt_n;
    (void)ti;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        if (stage_a_lds) {
            const uint32_t n16 = chunk_bytes >> 4;
            const uint32_t tot = mr * n16;
            for (uint32_t idx = tid; idx < tot; idx += 256u) {
                const uint32_t dm = idx / n16;
                const uint32_t v  = idx - dm * n16;
                reinterpret_cast<uint4*>(sh.a8[dm])[v] = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + dm) * K + k_beg + (v << 4));
            }
            lds_barrier();
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (valid_w && b_beg < b_end) {
            uint2 cur_regs = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                cur_regs = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj_beg), lane);
            }
            for (uint32_t b = b_beg; b < b_end; ++b) {
                int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                const uint32_t tj0 = b * tiles_per_blk;

                for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                    const uint32_t tj = tj0 + t;
                    uint2 next_regs = make_uint2(0u, 0u);
                    if constexpr (!IS_PLAIN8) {
                        if (tj + 1u < tj_end) {
                            next_regs = fetch_tile2_16x16_regs_nt<CT>(
                                tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                        }
                    }
                    uint2 q8;
                    if constexpr (IS_PLAIN8) {
                        q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                    } else {
                        q8       = unpack_tile2_16x16_regs<CT>(cur_regs, lmap);
                        cur_regs = next_regs;
                    }
                    const uint32_t col_off = (tj << 4) + (k_half << 3);
                    const uint32_t loc_off = col_off - k_beg;
                    {
                        const uint2 a0 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[0] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 0u) * K + col_off);
                        i0 = fitq_sudot4(a0.x, q8.x, i0);
                        i0 = fitq_sudot4(a0.y, q8.y, i0);
                    }
                    if (mr > 1u) {
                        const uint2 a1 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[1] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 1u) * K + col_off);
                        i1 = fitq_sudot4(a1.x, q8.x, i1);
                        i1 = fitq_sudot4(a1.y, q8.y, i1);
                    }
                    if (mr > 2u) {
                        const uint2 a2 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[2] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 2u) * K + col_off);
                        i2 = fitq_sudot4(a2.x, q8.x, i2);
                        i2 = fitq_sudot4(a2.y, q8.y, i2);
                    }
                    if (mr > 3u) {
                        const uint2 a3 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[3] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 3u) * K + col_off);
                        i3 = fitq_sudot4(a3.x, q8.x, i3);
                        i3 = fitq_sudot4(a3.y, q8.y, i3);
                    }
                }
                {
                    const int32_t tot = i0 + __shfl_xor(i0, 16);
                    acc0 += scale_blk_f32[static_cast<uint64_t>(m0 + 0u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 1u) {
                    const int32_t tot = i1 + __shfl_xor(i1, 16);
                    acc1 += scale_blk_f32[static_cast<uint64_t>(m0 + 1u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 2u) {
                    const int32_t tot = i2 + __shfl_xor(i2, 16);
                    acc2 += scale_blk_f32[static_cast<uint64_t>(m0 + 2u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 3u) {
                    const int32_t tot = i3 + __shfl_xor(i3, 16);
                    acc3 += scale_blk_f32[static_cast<uint64_t>(m0 + 3u) * num_blks + b] * static_cast<float>(tot);
                }
            }
        }

        if (k_half == 0u && row_g < N) {
            const uint64_t base = static_cast<uint64_t>(split) * M * N + row_g;
            partial_f32[base + static_cast<uint64_t>(m0 + 0u) * N] = acc0;
            if (mr > 1u) partial_f32[base + static_cast<uint64_t>(m0 + 1u) * N] = acc1;
            if (mr > 2u) partial_f32[base + static_cast<uint64_t>(m0 + 2u) * N] = acc2;
            if (mr > 3u) partial_f32[base + static_cast<uint64_t>(m0 + 3u) * N] = acc3;
        }
        if (stage_a_lds && (m0 + 4u < M)) lds_barrier();
    }

    fq2_agent_release_fence();
    lds_barrier();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(counters + nb, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == num_splits);
        if (last) {
            __hip_atomic_store(counters + nb, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return;

    if (wave < M) {
        constexpr float kCentre      = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
        const float     eff_unit     = IS_PLAIN8 ? 1.0f : unit;
        const uint32_t  m            = wave;
        const uint32_t  col4         = lane * 4u;
        const uint64_t  split_stride = static_cast<uint64_t>(M) * N;
        const float     ws           = wsuma_f32[m];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < N) {
                float sum = 0.0f;
                for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                    sum += fq2_atomic_load_f32_agent(
                        partial_f32 + static_cast<uint64_t>(sp) * split_stride +
                        static_cast<uint64_t>(m) * N + g_col);
                }
                const float sr_u = s_row_f32[g_col] * eff_unit;
                sh.y[wave][col4 + i] = sr_u * (sum - kCentre * ws);
            } else {
                sh.y[wave][col4 + i] = 0.0f;
            }
        }
        wave32_hadamard_lds_128_strict(sh.y[wave], lane, rot_out);
        store_dense_epilogue_row(sh.y[wave], out_signs_u32, y_out, y_out2,
                                 m, row0, N, rot_out, out_is_f32, out_stride, split_n, lane);
    }
}

inline uint32_t fq2_dense_splitk_count(uint32_t N, uint32_t num_blks) noexcept {
    // 8-way Split-K for N <= 4096 (single N<=4096 uses <=1.0 MiB, multi Qwen4 TP=2 <=1.5 MiB == kFitqSplitkCounterOffset).
    // Shared across `dense_a8_simt`, `dense_multi_a8_simt`, and `dense_p8_r128_dec` so M=1..64 are 100% 0-bit-diff!
    return (N <= 4096u && num_blks >= 8u) ? 8u : 4u;
}

template <int CT, bool IS_PLAIN8>
void launch_dense_simt_impl(hipStream_t s,
                            const int8_t* a_i8,
                            const float* scale_blk_f32,
                            const float* wsuma_f32,
                            const void* w_payload,
                            const float* s_row_f32,
                            const uint32_t* out_signs_u32,
                            void* y_out,
                            const Fitq2DenseParams& p,
                            uint32_t b_a8,
                            void* splitk_f32_scratch,
                            uint64_t splitk_scratch_bytes) {
    const uint32_t nb_n     = (p.N + 127u) / 128u;
    const uint32_t num_blks = p.K / b_a8;

    // Split-K decision uses fixed `8u` rows (not `p.M`) so `M=1 == M=4 == M=8` is 100% 0-bit-diff!
    const uint32_t num_splits   = fq2_dense_splitk_count(p.N, num_blks);
    const uint64_t needed_bytes = static_cast<uint64_t>(num_splits) * 8ULL * p.N * sizeof(float);
    const bool use_splitk       = (splitk_f32_scratch != nullptr && p.M <= 8u && p.N <= 8192u &&
                                   num_blks >= num_splits && splitk_scratch_bytes >= needed_bytes);

    if (use_splitk) {
        float* partial = static_cast<float*>(splitk_f32_scratch);
        const bool use_fused_sk =
            (splitk_scratch_bytes >= kFitqDenseSplitkScratchBytes &&
             needed_bytes <= kFitqSplitkCounterOffset &&
             kFitqSplitkCounterOffset + static_cast<uint64_t>(nb_n) * sizeof(uint32_t) <= splitk_scratch_bytes);
        if (use_fused_sk) {
            const uint32_t gx = avoid_2048_wave_stall_fq2(nb_n, num_splits, 256u);
            auto* counters    = reinterpret_cast<uint32_t*>(
                static_cast<uint8_t*>(splitk_f32_scratch) + kFitqSplitkCounterOffset);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_a8_simt_fused_sk<CT, IS_PLAIN8>),
                               dim3(gx, num_splits), dim3(256), 0, s,
                               a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32, y_out,
                               partial, counters, p.M, p.N, p.K, p.rot_out, b_a8, p.unit, num_splits,
                               p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n);
            return;
        }
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_a8_simt_splitk_p1<CT, IS_PLAIN8>),
                           dim3(nb_n, num_splits), dim3(256), 0, s,
                           a_i8, scale_blk_f32, w_payload, partial,
                           p.M, p.N, p.K, b_a8, num_splits);
        const float eff_unit = IS_PLAIN8 ? 1.0f : p.unit;
        const float centre   = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
        hipLaunchKernelGGL(k_fitq2_dense_a8_simt_splitk_p2,
                           dim3(nb_n, p.M), dim3(128), 0, s,
                           partial, wsuma_f32, s_row_f32, out_signs_u32, y_out,
                           p.M, p.N, p.rot_out, eff_unit, centre, num_splits,
                           p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n);
        return;
    }

    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_a8_simt<CT, IS_PLAIN8>),
                       dim3(nb_n), dim3(256), 0, s,
                       a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, out_signs_u32, y_out,
                       p.M, p.N, p.K, p.rot_out, b_a8, p.unit,
                       p.out_is_f32, p.out_stride, static_cast<uint16_t*>(p.y_out2), p.split_n);
}

// ============================================================================
// 3b. Fused 1-Launch Multi-Projection Dense A8 SIMT (1..4 Targets, 0-Bit-Diff)
// ============================================================================

struct Fitq2MultiTargetDev {
    const void*     w;
    const float*    sr;
    const uint32_t* os;
    void*           y;
    uint32_t        n;
    uint32_t        nb_off;
    float           unit;
    uint32_t        out_is_f32;
};

struct Fitq2MultiTargetsPack {
    Fitq2MultiTargetDev t[4];
    uint32_t            num_targets;
    uint32_t            total_nb;
};

__device__ __forceinline__ Fitq2MultiTargetDev fq2_select_multi_target(const Fitq2MultiTargetsPack& pack,
                                                                       uint32_t nb) {
    if (pack.num_targets >= 4u && nb >= pack.t[3].nb_off) return pack.t[3];
    if (pack.num_targets >= 3u && nb >= pack.t[2].nb_off) return pack.t[2];
    if (pack.num_targets >= 2u && nb >= pack.t[1].nb_off) return pack.t[1];
    return pack.t[0];
}

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_multi_a8_simt(const int8_t* __restrict__ a_i8,
                                 const float* __restrict__ scale_blk_f32,
                                 const float* __restrict__ wsuma_f32,
                                 Fitq2MultiTargetsPack pack,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t rot_out,
                                 uint32_t b_a8) {
    const uint32_t nb = blockIdx.x;
    if (nb >= pack.total_nb) return;

    const Fitq2MultiTargetDev tgt = fq2_select_multi_target(pack, nb);
    const uint32_t nb_local       = nb - tgt.nb_off;
    const uint32_t row0           = nb_local * 128u;
    const uint32_t N              = tgt.n;
    if (row0 >= N) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_n          = N >> 4;
    const uint32_t num_blks      = K / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    constexpr float kCentre      = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
    const float     eff_unit     = IS_PLAIN8 ? 1.0f : tgt.unit;
    const float     sr_u         = (row_g < N) ? (tgt.sr[row_g] * eff_unit) : 0.0f;

    __shared__ float s_y[4][128];

    const uint32_t* streams = static_cast<const uint32_t*>(tgt.w);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(tgt.w);
    const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  ti      = row_w >> 4;
    (void)streams;
    (void)p8_u8;
    (void)lmap;
    (void)nt_n;
    (void)ti;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (valid_w && num_blks > 0u) {
            for (uint32_t b = 0u; b < num_blks; ++b) {
                int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                const uint32_t tj0 = b * tiles_per_blk;

                uint2 cur_regs = make_uint2(0u, 0u);
                if constexpr (!IS_PLAIN8) {
                    cur_regs = fetch_tile2_16x16_regs<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj0), lane);
                }
                for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                    const uint32_t tj = tj0 + t;
                    uint2 next_regs = make_uint2(0u, 0u);
                    if constexpr (!IS_PLAIN8) {
                        if (t + 1u < tiles_per_blk) {
                            next_regs = fetch_tile2_16x16_regs<CT>(
                                tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                        }
                    }
                    uint2 q8;
                    if constexpr (IS_PLAIN8) {
                        q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                    } else {
                        q8       = unpack_tile2_16x16_regs<CT>(cur_regs, lmap);
                        cur_regs = next_regs;
                    }
                    const uint32_t col_off = (tj << 4) + (k_half << 3);
                    {
                        const uint2 a0 = *reinterpret_cast<const uint2*>(
                            a_i8 + static_cast<uint64_t>(m0 + 0u) * K + col_off);
                        i0 = fitq_sudot4(a0.x, q8.x, i0);
                        i0 = fitq_sudot4(a0.y, q8.y, i0);
                    }
                    if (mr > 1u) {
                        const uint2 a1 = *reinterpret_cast<const uint2*>(
                            a_i8 + static_cast<uint64_t>(m0 + 1u) * K + col_off);
                        i1 = fitq_sudot4(a1.x, q8.x, i1);
                        i1 = fitq_sudot4(a1.y, q8.y, i1);
                    }
                    if (mr > 2u) {
                        const uint2 a2 = *reinterpret_cast<const uint2*>(
                            a_i8 + static_cast<uint64_t>(m0 + 2u) * K + col_off);
                        i2 = fitq_sudot4(a2.x, q8.x, i2);
                        i2 = fitq_sudot4(a2.y, q8.y, i2);
                    }
                    if (mr > 3u) {
                        const uint2 a3 = *reinterpret_cast<const uint2*>(
                            a_i8 + static_cast<uint64_t>(m0 + 3u) * K + col_off);
                        i3 = fitq_sudot4(a3.x, q8.x, i3);
                        i3 = fitq_sudot4(a3.y, q8.y, i3);
                    }
                }
                {
                    const int32_t tot = i0 + __shfl_xor(i0, 16);
                    acc0 += scale_blk_f32[static_cast<uint64_t>(m0 + 0u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 1u) {
                    const int32_t tot = i1 + __shfl_xor(i1, 16);
                    acc1 += scale_blk_f32[static_cast<uint64_t>(m0 + 1u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 2u) {
                    const int32_t tot = i2 + __shfl_xor(i2, 16);
                    acc2 += scale_blk_f32[static_cast<uint64_t>(m0 + 2u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 3u) {
                    const int32_t tot = i3 + __shfl_xor(i3, 16);
                    acc3 += scale_blk_f32[static_cast<uint64_t>(m0 + 3u) * num_blks + b] * static_cast<float>(tot);
                }
            }
        }

        if (k_half == 0u) {
            const uint32_t loc = wave * 16u + n_sub;
            s_y[0][loc] = (row_g < N) ? (sr_u * (acc0 - kCentre * wsuma_f32[m0 + 0u])) : 0.0f;
            if (mr > 1u) s_y[1][loc] = (row_g < N) ? (sr_u * (acc1 - kCentre * wsuma_f32[m0 + 1u])) : 0.0f;
            if (mr > 2u) s_y[2][loc] = (row_g < N) ? (sr_u * (acc2 - kCentre * wsuma_f32[m0 + 2u])) : 0.0f;
            if (mr > 3u) s_y[3][loc] = (row_g < N) ? (sr_u * (acc3 - kCentre * wsuma_f32[m0 + 3u])) : 0.0f;
        }
        lds_barrier();

        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            store_dense_epilogue_row(s_y[wave], tgt.os, tgt.y, nullptr,
                                     m0 + wave, row0, N, rot_out, tgt.out_is_f32 != 0u, 0u, 0u, lane);
        }
        lds_barrier();
    }
}

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_multi_a8_simt_fused_sk(const int8_t* __restrict__ a_i8,
                                          const float* __restrict__ scale_blk_f32,
                                          const float* __restrict__ wsuma_f32,
                                          Fitq2MultiTargetsPack pack,
                                          float* partial_f32,
                                          uint32_t* counters,
                                          uint32_t M,
                                          uint32_t K,
                                          uint32_t rot_out,
                                          uint32_t b_a8,
                                          uint32_t num_splits) {
    union SharedBuf {
        alignas(16) int8_t a8[4][512];
        alignas(16) float  y[8][128];
    };
    __shared__ SharedBuf sh;
    __shared__ uint32_t  s_last;

    const uint32_t nb    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (nb >= pack.total_nb || split >= num_splits) return; // block-uniform

    const Fitq2MultiTargetDev tgt = fq2_select_multi_target(pack, nb);
    const uint32_t nb_local       = nb - tgt.nb_off;
    const uint32_t row0           = nb_local * 128u;
    const uint32_t N              = tgt.n;
    if (row0 >= N) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_n           = N >> 4;
    const uint32_t num_blks       = K / b_a8;
    const uint32_t tiles_per_blk  = b_a8 >> 4;
    const uint32_t chunk          = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg          = split * chunk;
    const uint32_t b_end          = min(num_blks, b_beg + chunk);
    const uint32_t k_beg          = b_beg * b_a8;
    const uint32_t chunk_bytes    = (b_end > b_beg) ? ((b_end - b_beg) * b_a8) : 0u;
    const bool     stage_a_lds    = (chunk_bytes > 0u && chunk_bytes <= 512u && (chunk_bytes & 15u) == 0u);
    const uint32_t tj_beg         = b_beg * tiles_per_blk;
    const uint32_t tj_end         = b_end * tiles_per_blk;
    const uint32_t total_cols_pad = pack.total_nb * 128u;

    const uint32_t* streams = static_cast<const uint32_t*>(tgt.w);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(tgt.w);
    const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  ti      = row_w >> 4;
    (void)streams;
    (void)p8_u8;
    (void)lmap;
    (void)nt_n;
    (void)ti;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        if (stage_a_lds) {
            const uint32_t n16 = chunk_bytes >> 4;
            const uint32_t tot = mr * n16;
            for (uint32_t idx = tid; idx < tot; idx += 256u) {
                const uint32_t dm = idx / n16;
                const uint32_t v  = idx - dm * n16;
                reinterpret_cast<uint4*>(sh.a8[dm])[v] = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + dm) * K + k_beg + (v << 4));
            }
            lds_barrier();
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (valid_w && b_beg < b_end) {
            uint2 cur_regs = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                cur_regs = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj_beg), lane);
            }
            for (uint32_t b = b_beg; b < b_end; ++b) {
                int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                const uint32_t tj0 = b * tiles_per_blk;

                for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                    const uint32_t tj = tj0 + t;
                    uint2 next_regs = make_uint2(0u, 0u);
                    if constexpr (!IS_PLAIN8) {
                        if (tj + 1u < tj_end) {
                            next_regs = fetch_tile2_16x16_regs_nt<CT>(
                                tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                        }
                    }
                    uint2 q8;
                    if constexpr (IS_PLAIN8) {
                        q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                    } else {
                        q8       = unpack_tile2_16x16_regs<CT>(cur_regs, lmap);
                        cur_regs = next_regs;
                    }
                    const uint32_t col_off = (tj << 4) + (k_half << 3);
                    const uint32_t loc_off = col_off - k_beg;
                    {
                        const uint2 a0 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[0] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 0u) * K + col_off);
                        i0 = fitq_sudot4(a0.x, q8.x, i0);
                        i0 = fitq_sudot4(a0.y, q8.y, i0);
                    }
                    if (mr > 1u) {
                        const uint2 a1 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[1] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 1u) * K + col_off);
                        i1 = fitq_sudot4(a1.x, q8.x, i1);
                        i1 = fitq_sudot4(a1.y, q8.y, i1);
                    }
                    if (mr > 2u) {
                        const uint2 a2 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[2] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 2u) * K + col_off);
                        i2 = fitq_sudot4(a2.x, q8.x, i2);
                        i2 = fitq_sudot4(a2.y, q8.y, i2);
                    }
                    if (mr > 3u) {
                        const uint2 a3 = stage_a_lds
                            ? *reinterpret_cast<const uint2*>(sh.a8[3] + loc_off)
                            : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 3u) * K + col_off);
                        i3 = fitq_sudot4(a3.x, q8.x, i3);
                        i3 = fitq_sudot4(a3.y, q8.y, i3);
                    }
                }
                {
                    const int32_t tot = i0 + __shfl_xor(i0, 16);
                    acc0 += scale_blk_f32[static_cast<uint64_t>(m0 + 0u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 1u) {
                    const int32_t tot = i1 + __shfl_xor(i1, 16);
                    acc1 += scale_blk_f32[static_cast<uint64_t>(m0 + 1u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 2u) {
                    const int32_t tot = i2 + __shfl_xor(i2, 16);
                    acc2 += scale_blk_f32[static_cast<uint64_t>(m0 + 2u) * num_blks + b] * static_cast<float>(tot);
                }
                if (mr > 3u) {
                    const int32_t tot = i3 + __shfl_xor(i3, 16);
                    acc3 += scale_blk_f32[static_cast<uint64_t>(m0 + 3u) * num_blks + b] * static_cast<float>(tot);
                }
            }
        }

        if (k_half == 0u && row_g < N) {
            const uint32_t col_pad = nb * 128u + wave * 16u + n_sub;
            const uint64_t base    = static_cast<uint64_t>(split) * M * total_cols_pad + col_pad;
            partial_f32[base + static_cast<uint64_t>(m0 + 0u) * total_cols_pad] = acc0;
            if (mr > 1u) partial_f32[base + static_cast<uint64_t>(m0 + 1u) * total_cols_pad] = acc1;
            if (mr > 2u) partial_f32[base + static_cast<uint64_t>(m0 + 2u) * total_cols_pad] = acc2;
            if (mr > 3u) partial_f32[base + static_cast<uint64_t>(m0 + 3u) * total_cols_pad] = acc3;
        }
        if (stage_a_lds && (m0 + 4u < M)) lds_barrier();
    }

    fq2_agent_release_fence();
    lds_barrier();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(counters + nb, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == num_splits);
        if (last) {
            __hip_atomic_store(counters + nb, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return;

    if (wave < M) {
        constexpr float kCentre      = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
        const float     eff_unit     = IS_PLAIN8 ? 1.0f : tgt.unit;
        const uint32_t  m            = wave;
        const uint32_t  col4         = lane * 4u;
        const uint64_t  split_stride = static_cast<uint64_t>(M) * total_cols_pad;
        const float     ws           = wsuma_f32[m];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < N) {
                const uint32_t col_pad = nb * 128u + col4 + i;
                float sum = 0.0f;
                for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                    sum += fq2_atomic_load_f32_agent(
                        partial_f32 + static_cast<uint64_t>(sp) * split_stride +
                        static_cast<uint64_t>(m) * total_cols_pad + col_pad);
                }
                const float sr_u = tgt.sr[g_col] * eff_unit;
                sh.y[wave][col4 + i] = sr_u * (sum - kCentre * ws);
            } else {
                sh.y[wave][col4 + i] = 0.0f;
            }
        }
        wave32_hadamard_lds_128_strict(sh.y[wave], lane, rot_out);
        store_dense_epilogue_row(sh.y[wave], tgt.os, tgt.y, nullptr,
                                 m, row0, N, rot_out, tgt.out_is_f32 != 0u, 0u, 0u, lane);
    }
}

template <int CT, bool IS_PLAIN8>
void launch_dense_multi_simt_impl(hipStream_t s,
                                  const int8_t* a_i8,
                                  const float* scale_blk_f32,
                                  const float* wsuma_f32,
                                  const Fitq2MultiTargetsPack& pack,
                                  uint32_t M,
                                  uint32_t K,
                                  uint32_t rot_out,
                                  uint32_t b_a8,
                                  uint32_t num_splits,
                                  void* splitk_f32_scratch) {
    if (num_splits > 1u) {
        const uint32_t gx       = avoid_2048_wave_stall_fq2(pack.total_nb, num_splits, 256u);
        auto*          partial  = static_cast<float*>(splitk_f32_scratch);
        auto*          counters = reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(splitk_f32_scratch) + kFitqSplitkCounterOffset);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_multi_a8_simt_fused_sk<CT, IS_PLAIN8>),
                           dim3(gx, num_splits), dim3(256), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, pack, partial, counters,
                           M, K, rot_out, b_a8, num_splits);
        return;
    }
    const uint32_t gx = avoid_2048_wave_stall_fq2(pack.total_nb, 1u, 256u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_dense_multi_a8_simt<CT, IS_PLAIN8>),
                       dim3(gx), dim3(256), 0, s,
                       a_i8, scale_blk_f32, wsuma_f32, pack, M, K, rot_out, b_a8);
}

// ============================================================================
// 3c. Fused 1-Launch Plain8 `rot_in == 128` Decode Squeeze (0-Bit-Diff)
// ============================================================================

// In-LDS `rot_in == 128` block-128 A8 quantizer for one token row (0-bit-diff with `fitq2_rot128_quant_b128_row`).
// No barriers inside; caller places one `lds_barrier()` after quantizing `mr <= 4` rows, then reduces `s_ws_part`.
__device__ __forceinline__ void fitq2_rot128_quant_b128_lds_nobar(const uint16_t* __restrict__ xr,
                                                                  const uint32_t* __restrict__ sign_in_u32,
                                                                  int8_t* __restrict__ s_ar,
                                                                  float* __restrict__ s_sc_row,
                                                                  float* __restrict__ s_ws_part,
                                                                  uint32_t num_blks,
                                                                  uint32_t wave,
                                                                  uint32_t lane) {
    const float inv_s128 = 1.0f / sqrtf(128.0f);
    for (uint32_t blk = wave; blk < num_blks; blk += 8u) {
        const uint2 raw = reinterpret_cast<const uint2*>(xr + blk * 128u)[lane];
        float v0 = bf_lo(raw.x), v1 = bf_hi(raw.x);
        float v2 = bf_lo(raw.y), v3 = bf_hi(raw.y);

        const uint32_t sw = sign_in_u32[blk * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;

        {
            const float t0 = v0 + v1, t1 = v0 - v1;
            const float t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        {
            const float t0 = v0 + v2, t2 = v0 - v2;
            const float t1 = v1 + v3, t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool  hi = (lane & mask) != 0u;
            const float b0 = __shfl_xor(v0, static_cast<int>(mask));
            const float b1 = __shfl_xor(v1, static_cast<int>(mask));
            const float b2 = __shfl_xor(v2, static_cast<int>(mask));
            const float b3 = __shfl_xor(v3, static_cast<int>(mask));
            v0 = hi ? (b0 - v0) : (v0 + b0);
            v1 = hi ? (b1 - v1) : (v1 + b1);
            v2 = hi ? (b2 - v2) : (v2 + b2);
            v3 = hi ? (b3 - v3) : (v3 + b3);
        }

        v0 *= inv_s128;
        v1 *= inv_s128;
        v2 *= inv_s128;
        v3 *= inv_s128;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, 1e-8f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off));
        }

        const float s_inv = 127.0f / amax;
        const float sc    = amax / 127.0f;

        int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
        int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
        int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
        int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
        if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

        reinterpret_cast<uint32_t*>(s_ar + blk * 128u)[lane] = pack4_i8(q0, q1, q2, q3);

        int32_t lsum = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor(lsum, off);
        }
        if (lane == 0u) {
            s_sc_row[blk]  = sc;
            s_ws_part[blk] = sc * static_cast<float>(lsum);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_p8_r128_dec_single(const uint16_t* __restrict__ x_bf16,
                                      const uint32_t* __restrict__ sign_in_u32,
                                      int8_t* __restrict__ a_i8_ws,
                                      float* __restrict__ scale_blk_ws,
                                      float* __restrict__ wsuma_ws,
                                      const uint8_t* __restrict__ p8_u8,
                                      const float* __restrict__ s_row_f32,
                                      const uint32_t* __restrict__ out_signs_u32,
                                      void* __restrict__ y_out,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K,
                                      uint32_t rot_out,
                                      bool out_is_f32,
                                      uint32_t out_stride) {
    __shared__ int8_t s_a8[4][4096] __attribute__((aligned(16)));
    __shared__ float  s_sc[4][32];
    __shared__ float  s_ws_part[4][32];
    __shared__ float  s_wsuma[4];
    __shared__ float  s_y[4][128];

    const uint32_t nb   = blockIdx.x;
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return; // block-uniform

    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t r_in_w   = lane >> 3; // 0..3 (4 rows per wave, 8 lanes = 128 B contiguous per row!)
    const uint32_t c16      = lane & 7u; // 0..7 (16 B uint4 chunk within a 128-element block)
    const uint32_t num_blks = K >> 7;
    const uint32_t n16_k    = K >> 4;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        for (uint32_t dm = 0u; dm < mr; ++dm) {
            fitq2_rot128_quant_b128_lds_nobar(x_bf16 + static_cast<uint64_t>(m0 + dm) * K,
                                              sign_in_u32, s_a8[dm], s_sc[dm], s_ws_part[dm],
                                              num_blks, wave, lane);
        }
        lds_barrier();

        if (tid < mr) {
            float wsuma = 0.0f;
            for (uint32_t b = 0u; b < num_blks; ++b) wsuma += s_ws_part[tid][b];
            s_wsuma[tid] = wsuma;
            if (nb == 0u) wsuma_ws[m0 + tid] = wsuma;
        }
        if (nb == 0u) {
            for (uint32_t dm = 0u; dm < mr; ++dm) {
                uint4*       dst_a = reinterpret_cast<uint4*>(a_i8_ws + static_cast<uint64_t>(m0 + dm) * K);
                const uint4* src_a = reinterpret_cast<const uint4*>(s_a8[dm]);
                for (uint32_t i = tid; i < n16_k; i += 256u) dst_a[i] = src_a[i];
                if (tid < num_blks) {
                    scale_blk_ws[static_cast<uint64_t>(m0 + dm) * num_blks + tid] = s_sc[dm][tid];
                }
            }
        }
        lds_barrier();

        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t row_loc = wave * 16u + g * 4u + r_in_w;
            const uint32_t row_g   = row0 + row_loc;
            const bool     has_row = (row_g < N);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint32_t b = 0u; b < num_blks; ++b) {
                const uint4 wv = has_row
                    ? fq2_ld_u4_nt(reinterpret_cast<const uint4*>(
                          p8_u8 + static_cast<uint64_t>(row_g) * K + b * 128u) + c16)
                    : make_uint4(0u, 0u, 0u, 0u);
                {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(s_a8[0] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc0 += s_sc[0][b] * static_cast<float>(d);
                }
                if (mr > 1u) {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(s_a8[1] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc1 += s_sc[1][b] * static_cast<float>(d);
                }
                if (mr > 2u) {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(s_a8[2] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc2 += s_sc[2][b] * static_cast<float>(d);
                }
                if (mr > 3u) {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(s_a8[3] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc3 += s_sc[3][b] * static_cast<float>(d);
                }
            }

            if (c16 == 0u) {
                const float sr = has_row ? s_row_f32[row_g] : 0.0f;
                s_y[0][row_loc] = has_row ? (sr * (acc0 - 128.0f * s_wsuma[0])) : 0.0f;
                if (mr > 1u) s_y[1][row_loc] = has_row ? (sr * (acc1 - 128.0f * s_wsuma[1])) : 0.0f;
                if (mr > 2u) s_y[2][row_loc] = has_row ? (sr * (acc2 - 128.0f * s_wsuma[2])) : 0.0f;
                if (mr > 3u) s_y[3][row_loc] = has_row ? (sr * (acc3 - 128.0f * s_wsuma[3])) : 0.0f;
            }
        }
        lds_barrier();

        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            store_dense_epilogue_row(s_y[wave], out_signs_u32, y_out, nullptr,
                                     m0 + wave, row0, N, rot_out, out_is_f32, out_stride, 0u, lane);
        }
        lds_barrier();
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_dense_p8_r128_dec_fused_sk(const uint16_t* __restrict__ x_bf16,
                                        const uint32_t* __restrict__ sign_in_u32,
                                        int8_t* __restrict__ a_i8_ws,
                                        float* __restrict__ scale_blk_ws,
                                        float* __restrict__ wsuma_ws,
                                        const uint8_t* __restrict__ p8_u8,
                                        const float* __restrict__ s_row_f32,
                                        const uint32_t* __restrict__ out_signs_u32,
                                        void* __restrict__ y_out,
                                        float* partial_f32,
                                        uint32_t* counters,
                                        uint32_t M,
                                        uint32_t N,
                                        uint32_t K,
                                        uint32_t rot_out,
                                        uint32_t num_splits,
                                        bool out_is_f32,
                                        uint32_t out_stride) {
    union SharedBuf {
        alignas(16) int8_t a8[4][4096];
        alignas(16) float  y[8][128];
    };
    __shared__ SharedBuf sh;
    __shared__ float     s_sc[4][32];
    __shared__ float     s_ws_part[4][32];
    __shared__ float     s_wsuma_all[8];
    __shared__ uint32_t  s_last;

    const uint32_t nb    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t row0  = nb * 128u;
    if (row0 >= N || split >= num_splits) return; // block-uniform

    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t r_in_w   = lane >> 3;
    const uint32_t c16      = lane & 7u;
    const uint32_t num_blks = K >> 7;
    const uint32_t n16_k    = K >> 4;
    const uint32_t chunk    = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg    = split * chunk;
    const uint32_t b_end    = min(num_blks, b_beg + chunk);
    const bool     write_ws = (nb == 0u && split == 0u);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        for (uint32_t dm = 0u; dm < mr; ++dm) {
            fitq2_rot128_quant_b128_lds_nobar(x_bf16 + static_cast<uint64_t>(m0 + dm) * K,
                                              sign_in_u32, sh.a8[dm], s_sc[dm], s_ws_part[dm],
                                              num_blks, wave, lane);
        }
        lds_barrier();

        if (tid < mr) {
            float wsuma = 0.0f;
            for (uint32_t b = 0u; b < num_blks; ++b) wsuma += s_ws_part[tid][b];
            s_wsuma_all[m0 + tid] = wsuma;
            if (write_ws) wsuma_ws[m0 + tid] = wsuma;
        }
        if (write_ws) {
            for (uint32_t dm = 0u; dm < mr; ++dm) {
                uint4*       dst_a = reinterpret_cast<uint4*>(a_i8_ws + static_cast<uint64_t>(m0 + dm) * K);
                const uint4* src_a = reinterpret_cast<const uint4*>(sh.a8[dm]);
                for (uint32_t i = tid; i < n16_k; i += 256u) dst_a[i] = src_a[i];
                if (tid < num_blks) {
                    scale_blk_ws[static_cast<uint64_t>(m0 + dm) * num_blks + tid] = s_sc[dm][tid];
                }
            }
        }
        lds_barrier();

        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t row_loc = wave * 16u + g * 4u + r_in_w;
            const uint32_t row_g   = row0 + row_loc;
            const bool     has_row = (row_g < N);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint32_t b = b_beg; b < b_end; ++b) {
                const uint4 wv = has_row
                    ? fq2_ld_u4_nt(reinterpret_cast<const uint4*>(
                          p8_u8 + static_cast<uint64_t>(row_g) * K + b * 128u) + c16)
                    : make_uint4(0u, 0u, 0u, 0u);
                {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(sh.a8[0] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc0 += s_sc[0][b] * static_cast<float>(d);
                }
                if (mr > 1u) {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(sh.a8[1] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc1 += s_sc[1][b] * static_cast<float>(d);
                }
                if (mr > 2u) {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(sh.a8[2] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc2 += s_sc[2][b] * static_cast<float>(d);
                }
                if (mr > 3u) {
                    int32_t d = fq2_sudot16(reinterpret_cast<const uint4*>(sh.a8[3] + b * 128u)[c16], wv, 0);
                    d += __shfl_xor(d, 4);
                    d += __shfl_xor(d, 2);
                    d += __shfl_xor(d, 1);
                    acc3 += s_sc[3][b] * static_cast<float>(d);
                }
            }

            if (c16 == 0u && has_row) {
                const uint64_t base = static_cast<uint64_t>(split) * M * N + row_g;
                partial_f32[base + static_cast<uint64_t>(m0 + 0u) * N] = acc0;
                if (mr > 1u) partial_f32[base + static_cast<uint64_t>(m0 + 1u) * N] = acc1;
                if (mr > 2u) partial_f32[base + static_cast<uint64_t>(m0 + 2u) * N] = acc2;
                if (mr > 3u) partial_f32[base + static_cast<uint64_t>(m0 + 3u) * N] = acc3;
            }
        }
        if (m0 + 4u < M) lds_barrier();
    }

    fq2_agent_release_fence();
    lds_barrier();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(counters + nb, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == num_splits);
        if (last) {
            __hip_atomic_store(counters + nb, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return;

    if (wave < M) {
        const uint32_t m            = wave;
        const uint32_t col4         = lane * 4u;
        const uint64_t split_stride = static_cast<uint64_t>(M) * N;
        const float    ws           = s_wsuma_all[m];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < N) {
                float sum = 0.0f;
                for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                    sum += fq2_atomic_load_f32_agent(
                        partial_f32 + static_cast<uint64_t>(sp) * split_stride +
                        static_cast<uint64_t>(m) * N + g_col);
                }
                sh.y[wave][col4 + i] = s_row_f32[g_col] * (sum - 128.0f * ws);
            } else {
                sh.y[wave][col4 + i] = 0.0f;
            }
        }
        wave32_hadamard_lds_128_strict(sh.y[wave], lane, rot_out);
        store_dense_epilogue_row(sh.y[wave], out_signs_u32, y_out, nullptr,
                                 m, row0, N, rot_out, out_is_f32, out_stride, 0u, lane);
    }
}

// ============================================================================
// 3d. Fused 2-Launch FITQ 2.0 Shared-Expert MLP (Packed any code OR Plain8)
// ============================================================================

template <int CT, bool IS_PLAIN8>
__device__ __forceinline__ void fq2_dot_b128_rows4(const int8_t* __restrict__ a_i8,
                                                   const float* __restrict__ scale_blk_f32,
                                                   const void* __restrict__ w_payload,
                                                   uint32_t m0,
                                                   uint32_t mr,
                                                   uint32_t N,
                                                   uint32_t K,
                                                   uint32_t num_blks,
                                                   uint32_t row_w,
                                                   uint32_t b_beg,
                                                   uint32_t b_end,
                                                   uint32_t lane,
                                                   uint32_t k_half,
                                                   float& acc0,
                                                   float& acc1,
                                                   float& acc2,
                                                   float& acc3,
                                                   const int8_t* __restrict__ s_a_base = nullptr,
                                                   uint32_t s_a_stride = 0u) {
    const uint32_t  nt_n    = N >> 4;
    const uint32_t  ti      = row_w >> 4;
    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto      lmap    = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  tj_beg  = b_beg * 8u;
    const uint32_t  tj_end  = b_end * 8u;
    const uint32_t  k_beg   = b_beg * 128u;
    const bool      use_lds = (s_a_base != nullptr);
    (void)nt_n;
    (void)ti;
    (void)streams;
    (void)p8_u8;
    (void)lmap;

    uint2 cur_regs = make_uint2(0u, 0u);
    if constexpr (!IS_PLAIN8) {
        if (b_beg < b_end) {
            cur_regs = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(streams, nt_n, ti, tj_beg), lane);
        }
    }

    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        const uint32_t tj0 = b * 8u; // b_a8 == 128 => 8 tiles of 16 per block

        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 next_regs = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                if (tj + 1u < tj_end) {
                    next_regs = fetch_tile2_16x16_regs_nt<CT>(
                        tile2_ptr_input_major<CT>(streams, nt_n, ti, tj + 1u), lane);
                }
            }
            uint2 q8;
            if constexpr (IS_PLAIN8) {
                q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
            } else {
                q8       = unpack_tile2_16x16_regs<CT>(cur_regs, lmap);
                cur_regs = next_regs;
            }
            const uint32_t col_off = (tj << 4) + (k_half << 3);
            const uint32_t loc_off = col_off - k_beg;
            {
                const uint2 a0 = use_lds
                    ? *reinterpret_cast<const uint2*>(s_a_base + loc_off)
                    : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 0u) * K + col_off);
                i0 = fitq_sudot4(a0.x, q8.x, i0);
                i0 = fitq_sudot4(a0.y, q8.y, i0);
            }
            if (mr > 1u) {
                const uint2 a1 = use_lds
                    ? *reinterpret_cast<const uint2*>(s_a_base + s_a_stride + loc_off)
                    : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 1u) * K + col_off);
                i1 = fitq_sudot4(a1.x, q8.x, i1);
                i1 = fitq_sudot4(a1.y, q8.y, i1);
            }
            if (mr > 2u) {
                const uint2 a2 = use_lds
                    ? *reinterpret_cast<const uint2*>(s_a_base + 2u * s_a_stride + loc_off)
                    : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 2u) * K + col_off);
                i2 = fitq_sudot4(a2.x, q8.x, i2);
                i2 = fitq_sudot4(a2.y, q8.y, i2);
            }
            if (mr > 3u) {
                const uint2 a3 = use_lds
                    ? *reinterpret_cast<const uint2*>(s_a_base + 3u * s_a_stride + loc_off)
                    : *reinterpret_cast<const uint2*>(a_i8 + static_cast<uint64_t>(m0 + 3u) * K + col_off);
                i3 = fitq_sudot4(a3.x, q8.x, i3);
                i3 = fitq_sudot4(a3.y, q8.y, i3);
            }
        }
        {
            const int32_t tot = i0 + __shfl_xor(i0, 16);
            acc0 += scale_blk_f32[static_cast<uint64_t>(m0 + 0u) * num_blks + b] * static_cast<float>(tot);
        }
        if (mr > 1u) {
            const int32_t tot = i1 + __shfl_xor(i1, 16);
            acc1 += scale_blk_f32[static_cast<uint64_t>(m0 + 1u) * num_blks + b] * static_cast<float>(tot);
        }
        if (mr > 2u) {
            const int32_t tot = i2 + __shfl_xor(i2, 16);
            acc2 += scale_blk_f32[static_cast<uint64_t>(m0 + 2u) * num_blks + b] * static_cast<float>(tot);
        }
        if (mr > 3u) {
            const int32_t tot = i3 + __shfl_xor(i3, 16);
            acc3 += scale_blk_f32[static_cast<uint64_t>(m0 + 3u) * num_blks + b] * static_cast<float>(tot);
        }
    }
}

// Workspace layout inside `splitk_ws` (all < 520 KiB, far below `kFitqSplitkCounterOffset` = 1536 KiB):
//   [0,         256 KiB) : gate partials `float[num_splits][T][Is]` (max 16*8*512*4 = 256 KiB)
//   [256 KiB,   512 KiB) : up partials   `float[num_splits][T][Is]` (max 16*8*512*4 = 256 KiB)
//   [512 KiB,   516 KiB) : `mid_a8`         `int8_t[T][Is]`
//   [516 KiB, 516.25 KiB): `mid_scale_blk`  `float[T][nb_is]`
//   [516.25K, 516.5 KiB) : `mid_wsuma_part` `float[T][nb_is]`
//   [1536 KiB, ...    )  : `counters[nb_is]` (zero-initialized, self-reset to 0)
inline constexpr uint64_t kFq2ShPartGOff     = 0ULL;
inline constexpr uint64_t kFq2ShPartUOff     = 256ULL << 10;
inline constexpr uint64_t kFq2ShMidA8Off     = 512ULL << 10;
inline constexpr uint64_t kFq2ShMidScaleOff  = 516ULL << 10;
inline constexpr uint64_t kFq2ShMidWsumaOff  = (516ULL << 10) + 256ULL;

struct Fitq2SharedGuDev {
    const uint16_t* x_bf16;
    const int8_t*   a_i8;
    const float*    scale_blk_f32;
    const float*    wsuma_f32;
    const void*     gate_payload;
    const float*    gate_srow_f32;
    const uint32_t* gate_osigns;
    float           gate_unit;
    uint32_t        gate_rot_out;
    const void*     up_payload;
    const float*    up_srow_f32;
    const uint32_t* up_osigns;
    float           up_unit;
    uint32_t        up_rot_out;
    const uint32_t* down_sign_in;
    const uint16_t* gate_inp;
    uint16_t*       mid_bf16;
    float*          sg_f32;
    float*          part_g;
    float*          part_u;
    int8_t*         mid_a8;
    float*          mid_scale_blk;
    float*          mid_wsuma_part;
    uint32_t*       counters;
    uint32_t        T;
    uint32_t        H;
    uint32_t        Is;
    uint32_t        num_splits;
};

struct Fitq2SharedDownDev {
    const int8_t*   mid_a8;
    const float*    mid_scale_blk;
    const float*    mid_wsuma_part;
    const float*    sg_f32;
    const void*     down_payload;
    const float*    down_srow_f32;
    const uint32_t* down_osigns;
    const float*    rt_f32; // MAY alias `out` when out_is_f32 (no __restrict__)
    void*           out;
    float           down_unit;
    uint32_t        down_is_p8;
    uint32_t        down_ct;
    uint32_t        down_rot_out;
    uint32_t        T;
    uint32_t        H;
    uint32_t        Is;
    uint32_t        out_is_f32;
};

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_shared_gu_act_quant_simt(Fitq2SharedGuDev a) {
    union SharedBuf {
        alignas(16) int8_t a8[4][512];
        struct {
            float g[8][128];
            float u[8][128];
        } gu;
    };
    __shared__ SharedBuf sh;
    __shared__ uint32_t  s_last;

    const uint32_t tid        = threadIdx.x;
    const uint32_t wave       = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t nb_is      = a.Is >> 7;
    const uint32_t T          = a.T;
    const uint32_t H          = a.H;
    const uint32_t Is         = a.Is;
    const uint32_t num_splits = a.num_splits;

    // Extra WG computes `sg[t] = sigmoid(dot(gate_inp, x[t]))` in exact `k_shared_sgate` wave32 order.
    if (blockIdx.x >= nb_is * num_splits) {
        if (blockIdx.x == nb_is * num_splits) {
            for (uint32_t t = wave; t < T; t += 8u) {
                const uint16_t* xr = a.x_bf16 + static_cast<uint64_t>(t) * H;
                float acc = 0.0f;
                for (uint32_t c = lane * 8u; c < H; c += 256u) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(a.gate_inp + c);
                    const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
                    acc += bf_dot8(wv, xv);
                }
                acc = wave32_sum(acc);
                if (lane == 0u) a.sg_f32[t] = 1.0f / (1.0f + expf(-acc));
            }
        }
        return;
    }

    const uint32_t nb          = blockIdx.x / num_splits;
    const uint32_t split       = blockIdx.x - nb * num_splits;
    const uint32_t row0        = nb * 128u;
    const uint32_t n_sub       = lane & 15u;
    const uint32_t k_half      = lane >> 4;
    const uint32_t row_w       = row0 + wave * 16u;
    const uint32_t row_g       = row_w + n_sub;
    const uint32_t num_blks    = H >> 7;
    const uint32_t chunk       = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg       = split * chunk;
    const uint32_t b_end       = min(num_blks, b_beg + chunk);
    const uint32_t k_beg       = b_beg * 128u;
    const uint32_t n16_chunk   = (b_end > b_beg) ? ((b_end - b_beg) * 8u) : 0u; // <= 32 (<= 512 B) ALWAYS

    for (uint32_t m0 = 0u; m0 < T; m0 += 4u) {
        const uint32_t mr = min(4u, T - m0);
        if (n16_chunk > 0u) {
            const uint32_t tot = mr * n16_chunk;
            for (uint32_t idx = tid; idx < tot; idx += 256u) {
                const uint32_t dm = idx / n16_chunk;
                const uint32_t v  = idx - dm * n16_chunk;
                reinterpret_cast<uint4*>(sh.a8[dm])[v] = *reinterpret_cast<const uint4*>(
                    a.a_i8 + static_cast<uint64_t>(m0 + dm) * H + k_beg + (v << 4));
            }
            lds_barrier();
        }

        for (uint32_t gu = 0u; gu < 2u; ++gu) {
            const void* w_pay  = (gu == 0u) ? a.gate_payload : a.up_payload;
            float*      part_p = (gu == 0u) ? a.part_g : a.part_u;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (b_beg < b_end) {
                fq2_dot_b128_rows4<CT, IS_PLAIN8>(a.a_i8, a.scale_blk_f32, w_pay,
                                                  m0, mr, Is, H, num_blks, row_w, b_beg, b_end,
                                                  lane, k_half, acc0, acc1, acc2, acc3,
                                                  sh.a8[0], 512u);
            }
            if (k_half == 0u) {
                const uint64_t base = static_cast<uint64_t>(split) * T * Is + row_g;
                part_p[base + static_cast<uint64_t>(m0 + 0u) * Is] = acc0;
                if (mr > 1u) part_p[base + static_cast<uint64_t>(m0 + 1u) * Is] = acc1;
                if (mr > 2u) part_p[base + static_cast<uint64_t>(m0 + 2u) * Is] = acc2;
                if (mr > 3u) part_p[base + static_cast<uint64_t>(m0 + 3u) * Is] = acc3;
            }
        }
        if (n16_chunk > 0u && (m0 + 4u < T)) lds_barrier();
    }

    fq2_agent_release_fence();
    lds_barrier();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(a.counters + nb, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == num_splits);
        if (last) {
            __hip_atomic_store(a.counters + nb, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return;

    if (wave < T) {
        const uint32_t  t            = wave;
        const uint32_t  col4         = lane * 4u;
        const uint64_t  split_stride = static_cast<uint64_t>(T) * Is;
        const float     ws           = a.wsuma_f32[t];
        constexpr float kCentre      = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
        const float     g_unit       = IS_PLAIN8 ? 1.0f : a.gate_unit;
        const float     u_unit       = IS_PLAIN8 ? 1.0f : a.up_unit;

        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            float sum_g = 0.0f;
            float sum_u = 0.0f;
            for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                const uint64_t idx = static_cast<uint64_t>(sp) * split_stride + static_cast<uint64_t>(t) * Is + g_col;
                sum_g += fq2_atomic_load_f32_agent(a.part_g + idx);
                sum_u += fq2_atomic_load_f32_agent(a.part_u + idx);
            }
            sh.gu.g[wave][col4 + i] = (a.gate_srow_f32[g_col] * g_unit) * (sum_g - kCentre * ws);
            sh.gu.u[wave][col4 + i] = (a.up_srow_f32[g_col] * u_unit) * (sum_u - kCentre * ws);
        }

        wave32_hadamard_lds_128_strict(sh.gu.g[wave], lane, a.gate_rot_out);
        wave32_hadamard_lds_128_strict(sh.gu.u[wave], lane, a.up_rot_out);

        const float4 g4 = *reinterpret_cast<const float4*>(sh.gu.g[wave] + col4);
        const float4 u4 = *reinterpret_cast<const float4*>(sh.gu.u[wave] + col4);
        float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
        float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;

        if (a.gate_rot_out > 1u && a.gate_osigns != nullptr) {
            g0 *= fitq_sign_at(a.gate_osigns, row0 + col4 + 0u);
            g1 *= fitq_sign_at(a.gate_osigns, row0 + col4 + 1u);
            g2 *= fitq_sign_at(a.gate_osigns, row0 + col4 + 2u);
            g3 *= fitq_sign_at(a.gate_osigns, row0 + col4 + 3u);
        }
        if (a.up_rot_out > 1u && a.up_osigns != nullptr) {
            u0 *= fitq_sign_at(a.up_osigns, row0 + col4 + 0u);
            u1 *= fitq_sign_at(a.up_osigns, row0 + col4 + 1u);
            u2 *= fitq_sign_at(a.up_osigns, row0 + col4 + 2u);
            u3 *= fitq_sign_at(a.up_osigns, row0 + col4 + 3u);
        }

        const uint16_t b0 = f2bf_rne((g0 / (1.0f + expf(-g0))) * u0);
        const uint16_t b1 = f2bf_rne((g1 / (1.0f + expf(-g1))) * u1);
        const uint16_t b2 = f2bf_rne((g2 / (1.0f + expf(-g2))) * u2);
        const uint16_t b3 = f2bf_rne((g3 / (1.0f + expf(-g3))) * u3);

        uint16_t* mid_dst = a.mid_bf16 + static_cast<uint64_t>(t) * Is + row0 + col4;
        *reinterpret_cast<uint2*>(mid_dst) = make_uint2(
            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
            static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));

        // Exact `fitq2_rot128_quant_b128_row` wave32 Hadamard-128 + block-128 A8 quant of `[b0, b1, b2, b3]`:
        float v0 = bf2f(b0), v1 = bf2f(b1), v2 = bf2f(b2), v3 = bf2f(b3);
        const uint32_t sw = a.down_sign_in[nb * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;

        {
            const float t0 = v0 + v1, t1 = v0 - v1;
            const float t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        {
            const float t0 = v0 + v2, t2 = v0 - v2;
            const float t1 = v1 + v3, t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool  hi = (lane & mask) != 0u;
            const float r0 = __shfl_xor(v0, static_cast<int>(mask));
            const float r1 = __shfl_xor(v1, static_cast<int>(mask));
            const float r2 = __shfl_xor(v2, static_cast<int>(mask));
            const float r3 = __shfl_xor(v3, static_cast<int>(mask));
            v0 = hi ? (r0 - v0) : (v0 + r0);
            v1 = hi ? (r1 - v1) : (v1 + r1);
            v2 = hi ? (r2 - v2) : (v2 + r2);
            v3 = hi ? (r3 - v3) : (v3 + r3);
        }
        const float inv_s128 = 1.0f / sqrtf(128.0f);
        v0 *= inv_s128;
        v1 *= inv_s128;
        v2 *= inv_s128;
        v3 *= inv_s128;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, 1e-8f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off));
        }

        const float s_inv = 127.0f / amax;
        const float sc    = amax / 127.0f;

        int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
        int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
        int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
        int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
        if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

        reinterpret_cast<uint32_t*>(a.mid_a8 + static_cast<uint64_t>(t) * Is + row0)[lane] = pack4_i8(q0, q1, q2, q3);

        int32_t lsum = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor(lsum, off);
        }
        if (lane == 0u) {
            a.mid_scale_blk[static_cast<uint64_t>(t) * nb_is + nb]  = sc;
            a.mid_wsuma_part[static_cast<uint64_t>(t) * nb_is + nb] = sc * static_cast<float>(lsum);
        }
    }
}

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq2_shared_down_add_simt(Fitq2SharedDownDev a) {
    union SharedBuf {
        alignas(16) int8_t a8[4][512];
        alignas(16) float  y[4][128];
    };
    __shared__ SharedBuf sh;
    __shared__ float     s_wsuma[8];

    const uint32_t nb   = blockIdx.x;
    const uint32_t row0 = nb * 128u;
    const uint32_t H    = a.H;
    if (row0 >= H) return; // block-uniform

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const uint32_t T      = a.T;
    const uint32_t Is     = a.Is;
    const uint32_t nb_is  = Is >> 7;

    if (tid < T) {
        float ws = 0.0f;
        const float* part_r = a.mid_wsuma_part + static_cast<uint64_t>(tid) * nb_is;
        for (uint32_t b = 0u; b < nb_is; ++b) ws += part_r[b];
        s_wsuma[tid] = ws;
    }
    lds_barrier();

    constexpr float d_centre = IS_PLAIN8 ? 128.0f : Fitq2Traits<CT>::kCentre;
    const float     d_unit   = IS_PLAIN8 ? 1.0f : a.down_unit;
    const float     sr_u     = a.down_srow_f32[row_g] * d_unit;

    for (uint32_t m0 = 0u; m0 < T; m0 += 4u) {
        const uint32_t mr = min(4u, T - m0);
        const uint32_t n16 = Is >> 4;
        const uint32_t tot = mr * n16;
        for (uint32_t idx = tid; idx < tot; idx += 256u) {
            const uint32_t dm = idx / n16;
            const uint32_t v  = idx - dm * n16;
            reinterpret_cast<uint4*>(sh.a8[dm])[v] = *reinterpret_cast<const uint4*>(
                a.mid_a8 + static_cast<uint64_t>(m0 + dm) * Is + (v << 4));
        }
        lds_barrier();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        fq2_dot_b128_rows4<CT, IS_PLAIN8>(a.mid_a8, a.mid_scale_blk, a.down_payload,
                                          m0, mr, H, Is, nb_is, row_w, 0u, nb_is,
                                          lane, k_half, acc0, acc1, acc2, acc3,
                                          sh.a8[0], 512u);

        lds_barrier();
        if (k_half == 0u) {
            const uint32_t loc = wave * 16u + n_sub;
            sh.y[0][loc] = sr_u * (acc0 - d_centre * s_wsuma[m0 + 0u]);
            if (mr > 1u) sh.y[1][loc] = sr_u * (acc1 - d_centre * s_wsuma[m0 + 1u]);
            if (mr > 2u) sh.y[2][loc] = sr_u * (acc2 - d_centre * s_wsuma[m0 + 2u]);
            if (mr > 3u) sh.y[3][loc] = sr_u * (acc3 - d_centre * s_wsuma[m0 + 3u]);
        }
        lds_barrier();

        if (wave < mr) {
            const uint32_t t      = m0 + wave;
            const uint32_t col4   = lane * 4u;
            const uint32_t g_col0 = row0 + col4;

            wave32_hadamard_lds_128_strict(sh.y[wave], lane, a.down_rot_out);

            const float4 v4 = *reinterpret_cast<const float4*>(sh.y[wave] + col4);
            float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
            if (a.down_rot_out > 1u && a.down_osigns != nullptr) {
                v0 *= fitq_sign_at(a.down_osigns, g_col0 + 0u);
                v1 *= fitq_sign_at(a.down_osigns, g_col0 + 1u);
                v2 *= fitq_sign_at(a.down_osigns, g_col0 + 2u);
                v3 *= fitq_sign_at(a.down_osigns, g_col0 + 3u);
            }

            const float    sg  = a.sg_f32[t];
            const uint64_t idx = static_cast<uint64_t>(t) * H + g_col0;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            if (a.rt_f32 != nullptr) {
                const float* rp = a.rt_f32 + idx;
                if ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) {
                    const float4 rv = *reinterpret_cast<const float4*>(rp);
                    r0 = rv.x; r1 = rv.y; r2 = rv.z; r3 = rv.w;
                } else {
                    r0 = rp[0]; r1 = rp[1]; r2 = rp[2]; r3 = rp[3];
                }
            }

            const float o0 = r0 + sg * v0;
            const float o1 = r1 + sg * v1;
            const float o2 = r2 + sg * v2;
            const float o3 = r3 + sg * v3;

            if (a.out_is_f32 != 0u) {
                float* dst = static_cast<float*>(a.out) + idx;
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
                } else {
                    dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(a.out) + idx;
                const uint32_t b0 = f2bf_rne(o0), b1 = f2bf_rne(o1);
                const uint32_t b2 = f2bf_rne(o2), b3 = f2bf_rne(o3);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                } else {
                    dst[0] = static_cast<uint16_t>(b0);
                    dst[1] = static_cast<uint16_t>(b1);
                    dst[2] = static_cast<uint16_t>(b2);
                    dst[3] = static_cast<uint16_t>(b3);
                }
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 4. BF16 Shared-Expert Co-Dispatch & Combine Helpers (Exact 0-Bit-Diff Mirror)
// ============================================================================

struct Fitq2SimtSharedGateUpArgs {
    const uint16_t* x;
    const uint16_t* gw;
    const uint16_t* uw;
    const uint16_t* ginp;
    uint16_t*       mid;
    float*          sg;
    uint32_t        T;
    uint32_t        Is;
    uint32_t        routed_gy_limit;
    uint32_t        gx_routed;
    uint32_t        z_stride;
};

struct Fitq2SimtSharedDownArgs {
    const uint16_t* mid;
    const float*    sg;
    const uint16_t* down_w;
    void*           sh_out;
    uint32_t        Is;
    uint32_t        sh_out_is_f32;
};

__device__ __forceinline__ float fq2_sh_sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float fq2_sh_silu_f32(float v) { return v / (1.0f + expf(-v)); }

__device__ __forceinline__ void fq2_simt_bf16_shared_gate_up_4row(const uint16_t* __restrict__ x,
                                                                  const uint16_t* __restrict__ gw,
                                                                  const uint16_t* __restrict__ uw,
                                                                  const uint16_t* __restrict__ ginp,
                                                                  uint16_t* __restrict__ mid,
                                                                  float* __restrict__ sgate,
                                                                  uint32_t hidden,
                                                                  uint32_t inter,
                                                                  uint32_t sh_blk,
                                                                  float* __restrict__ s_part) {
    constexpr uint32_t kWaves = 8u;
    const uint32_t r0   = sh_blk * 4u;
    const uint32_t rows = inter + 1u;
    if (r0 >= rows) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t c      = tid * 8u;
    const bool     active = (c < hidden);
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const uint4    xv     = active ? *reinterpret_cast<const uint4*>(x + c) : z4;

    #pragma unroll 1
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = r0 + q;
        uint4 wg = z4, wu = z4;
        if (active && r < rows) {
            wg = *reinterpret_cast<const uint4*>((r < inter ? gw + static_cast<uint64_t>(r) * hidden : ginp) + c);
            if (r < inter) wu = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r) * hidden + c);
        }
        const float gv = wave32_sum(bf_dot8(wg, xv));
        const float uv = wave32_sum(bf_dot8(wu, xv));
        if (lane == 0u) {
            s_part[(q * 2u + 0u) * kWaves + wave] = gv;
            s_part[(q * 2u + 1u) * kWaves + wave] = uv;
        }
    }
    lds_barrier();
    if (tid < 4u) {
        const uint32_t r = r0 + tid;
        if (r < rows) {
            const float* spg = &s_part[(tid * 2u + 0u) * kWaves];
            float        g   = spg[0];
            #pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) g += spg[w];
            if (r == inter) {
                sgate[0] = fq2_sh_sigmoid_f32(g);
            } else {
                const float* spu = &s_part[(tid * 2u + 1u) * kWaves];
                float        u   = spu[0];
                #pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[r] = f2bf_rne(fq2_sh_silu_f32(g) * u);
            }
        }
    }
}

__device__ __forceinline__ void fq2_simt_bf16_shared_gate_up_2row(const uint16_t* __restrict__ x,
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
    if (r0 >= rows) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t c      = tid * 8u;
    const bool     active = (c < hidden);
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;

    const uint4 wg0 = active ? *reinterpret_cast<const uint4*>(
                                   (r0 < inter ? gw + static_cast<uint64_t>(r0) * hidden : ginp) + c)
                             : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wu0 = (active && r0 < inter)
                    ? *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r0) * hidden + c)
                    : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wg1 = (active && has_r1)
                    ? *reinterpret_cast<const uint4*>(
                          (r1 < inter ? gw + static_cast<uint64_t>(r1) * hidden : ginp) + c)
                    : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wu1 = (active && has_r1 && r1 < inter)
                    ? *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r1) * hidden + c)
                    : make_uint4(0u, 0u, 0u, 0u);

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
                sgate[tt] = fq2_sh_sigmoid_f32(g);
            } else {
                const float* spu = &s_part[((tt * 2u + q) * 2u + 1u) * kWaves];
                float        u   = spu[0];
                #pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[static_cast<uint64_t>(tt) * inter + r] = f2bf_rne(fq2_sh_silu_f32(g) * u);
            }
        }
    }
}

template <uint32_t kShNJ>
__device__ __forceinline__ void fq2_simt_w2_shared_combine_from_acc(float (&s_acc)[128],
                                                                    const Fitq2SimtSharedDownArgs& sh,
                                                                    uint32_t r,
                                                                    uint32_t row0,
                                                                    uint32_t H,
                                                                    uint32_t wave,
                                                                    uint32_t lane) {
    const uint32_t  nch = sh.Is >> 3;
    const uint16_t* mr  = sh.mid + static_cast<uint64_t>(r) * sh.Is;
    uint4           mv[kShNJ];
    #pragma unroll
    for (uint32_t j = 0u; j < kShNJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        mv[j] = (ci < nch) ? *reinterpret_cast<const uint4*>(mr + ci * 8u) : make_uint4(0u, 0u, 0u, 0u);
    }
    const float sgt = sh.sg[r];
    if constexpr (kShNJ == 1u) {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t c0   = wave * 16u + g * 4u;
            const uint32_t n0   = row0 + c0;
            const bool     has0 = (n0 + 0u) < H;
            const bool     has1 = (n0 + 1u) < H;
            const bool     has2 = (n0 + 2u) < H;
            const bool     has3 = (n0 + 3u) < H;
            const uint4    z4   = make_uint4(0u, 0u, 0u, 0u);
            uint4 w0 = z4, w1 = z4, w2 = z4, w3 = z4;
            if (lane < nch) {
                const uint64_t b0 = static_cast<uint64_t>(n0) * sh.Is + lane * 8u;
                if (has0) w0 = *reinterpret_cast<const uint4*>(sh.down_w + b0);
                if (has1) w1 = *reinterpret_cast<const uint4*>(sh.down_w + b0 + static_cast<uint64_t>(sh.Is));
                if (has2) w2 = *reinterpret_cast<const uint4*>(sh.down_w + b0 + 2ULL * sh.Is);
                if (has3) w3 = *reinterpret_cast<const uint4*>(sh.down_w + b0 + 3ULL * sh.Is);
            }
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (lane < nch) {
                if (has0) a0 += bf_dot8(w0, mv[0]);
                if (has1) a1 += bf_dot8(w1, mv[0]);
                if (has2) a2 += bf_dot8(w2, mv[0]);
                if (has3) a3 += bf_dot8(w3, mv[0]);
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            a2 = wave32_sum(a2);
            a3 = wave32_sum(a3);
            if (lane == 0u) {
                if (has0) s_acc[c0 + 0u] = s_acc[c0 + 0u] + sgt * a0;
                if (has1) s_acc[c0 + 1u] = s_acc[c0 + 1u] + sgt * a1;
                if (has2) s_acc[c0 + 2u] = s_acc[c0 + 2u] + sgt * a2;
                if (has3) s_acc[c0 + 3u] = s_acc[c0 + 3u] + sgt * a3;
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t c0   = wave * 16u + g * 2u;
            const uint32_t n0   = row0 + c0;
            const bool     has0 = (n0 + 0u) < H;
            const bool     has1 = (n0 + 1u) < H;
            uint4 w0[kShNJ], w1[kShNJ];
            #pragma unroll
            for (uint32_t j = 0u; j < kShNJ; ++j) {
                const uint32_t ci = j * 32u + lane;
                w0[j] = make_uint4(0u, 0u, 0u, 0u);
                w1[j] = make_uint4(0u, 0u, 0u, 0u);
                if (ci < nch) {
                    const uint64_t b0 = static_cast<uint64_t>(n0) * sh.Is + ci * 8u;
                    if (has0) w0[j] = *reinterpret_cast<const uint4*>(sh.down_w + b0);
                    if (has1) w1[j] = *reinterpret_cast<const uint4*>(sh.down_w + b0 + static_cast<uint64_t>(sh.Is));
                }
            }
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kShNJ; ++j) {
                const uint32_t ci = j * 32u + lane;
                if (ci < nch) {
                    if (has0) a0 += bf_dot8(w0[j], mv[j]);
                    if (has1) a1 += bf_dot8(w1[j], mv[j]);
                }
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                if (has0) s_acc[c0 + 0u] = s_acc[c0 + 0u] + sgt * a0;
                if (has1) s_acc[c0 + 1u] = s_acc[c0 + 1u] + sgt * a1;
            }
        }
    }
    wave_lds_fence();
    if (lane < 16u) {
        const uint32_t g_col = row0 + wave * 16u + lane;
        if (g_col < H) {
            const float    v   = s_acc[wave * 16u + lane];
            const uint64_t idx = static_cast<uint64_t>(r) * H + g_col;
            if (sh.sh_out_is_f32 != 0u) {
                static_cast<float*>(sh.sh_out)[idx] = v;
            } else {
                static_cast<uint16_t*>(sh.sh_out)[idx] = f2bf_rne(v);
            }
        }
    }
}

// ============================================================================
// 5. Heterogeneous MoE SIMT `w13` (`R = 1..16`, All 15 Codes, Block-128 A8)
// ============================================================================

template <int CT>
__device__ __forceinline__ void fitq2_moe_w13_dot_b128_range(const int8_t* __restrict__ ar,
                                                             const float* __restrict__ scale_row,
                                                             const uint32_t* __restrict__ exp_base,
                                                             uint32_t ti_g,
                                                             uint32_t ti_u,
                                                             uint32_t nt_n,
                                                             uint32_t tiles_per_blk,
                                                             uint32_t b_beg,
                                                             uint32_t b_end,
                                                             uint32_t lane,
                                                             uint32_t k_half,
                                                             float& fp32_g,
                                                             float& fp32_u,
                                                             const int8_t* __restrict__ s_a_chunk = nullptr) {
    if (b_beg >= b_end) return;
    const auto     lmap    = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t tj_beg  = b_beg * tiles_per_blk;
    const uint32_t tj_end  = b_end * tiles_per_blk;
    const uint32_t k_beg   = tj_beg << 4;
    const bool     use_lds = (s_a_chunk != nullptr);

    uint2 cg = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(exp_base, nt_n, ti_g, tj_beg), lane);
    uint2 cu = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(exp_base, nt_n, ti_u, tj_beg), lane);

    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc_g = 0;
        int32_t acc_u = 0;
        const uint32_t tj0 = b * tiles_per_blk;

        for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 ng = make_uint2(0u, 0u);
            uint2 nu = make_uint2(0u, 0u);
            if (tj + 1u < tj_end) {
                ng = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(exp_base, nt_n, ti_g, tj + 1u), lane);
                nu = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(exp_base, nt_n, ti_u, tj + 1u), lane);
            }
            const uint2 qg = unpack_tile2_16x16_regs<CT>(cg, lmap);
            const uint2 qu = unpack_tile2_16x16_regs<CT>(cu, lmap);
            cg = ng;
            cu = nu;

            const uint32_t col_off = (tj << 4) + (k_half << 3);
            const uint2    a8      = use_lds
                ? *reinterpret_cast<const uint2*>(s_a_chunk + (col_off - k_beg))
                : *reinterpret_cast<const uint2*>(ar + col_off);
            acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
            acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
            acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
            acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
        }

        const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
        const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
        const float   sc    = scale_row[b];
        fp32_g += sc * static_cast<float>(tot_g);
        fp32_u += sc * static_cast<float>(tot_u);
    }
}

template <int CT, bool kShared = false>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_het_a8_simt(const int8_t* __restrict__ a_i8,
                                 const float* __restrict__ scale_blk_f32,
                                 const float* __restrict__ wsuma_f32,
                                 const int32_t* __restrict__ expert_ids,
                                 const float* __restrict__ expert_wts,
                                 const uint32_t* __restrict__ w13_slab,
                                 const Fitq2ExpertDesc* __restrict__ descs,
                                 const float* __restrict__ w13_srow_f32,
                                 const uint32_t* __restrict__ w13_osigns_u32,
                                 uint16_t* __restrict__ mid_bf16_out,
                                 uint32_t R,
                                 uint32_t topk,
                                 uint32_t H,
                                 uint32_t I,
                                 uint32_t rot_out,
                                 uint32_t b_a8,
                                 float gate_cap,
                                 float up_cap,
                                 uint32_t act,
                                 Fitq2SimtSharedGateUpArgs sh_args = {}) {
    union SharedMem {
        struct {
            float s_g[128];
            float s_u[128];
        } rt;
        float s_part[kShared ? (16u * 2u * 2u * 8u) : 4u];
    };
    __shared__ SharedMem sh;

    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) {
            if (blockIdx.x >= sh_args.gx_routed) return;
            const uint32_t sh_blk = (blockIdx.y - sh_args.routed_gy_limit) * sh_args.gx_routed + blockIdx.x;
            if (sh_args.T == 1u) {
                fq2_simt_bf16_shared_gate_up_4row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                                  sh_args.sg, H, sh_args.Is, sh_blk, sh.s_part);
            } else {
                fq2_simt_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                                  sh_args.sg, sh_args.T, H, sh_args.Is, sh_blk, sh.s_part);
            }
            return;
        }
    }

    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= I) return;

    const uint32_t        e    = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc = descs[e];
    if (desc.code_type != static_cast<uint32_t>(CT)) return;

    const uint32_t r       = pair / topk;
    const float    wt      = expert_wts[pair];
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    const bool     valid_w = (row_w < I);

    const uint32_t N2            = I * 2u;
    const uint32_t nt_n          = N2 >> 4;
    const uint32_t num_blks      = H / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;

    float fp32_g = 0.0f;
    float fp32_u = 0.0f;
    if (valid_w && num_blks > 0u) {
        const uint32_t ti_g      = row_w >> 4;
        const uint32_t ti_u      = (I + row_w) >> 4;
        const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
        fitq2_moe_w13_dot_b128_range<CT>(a_i8 + static_cast<uint64_t>(r) * H,
                                         scale_blk_f32 + static_cast<uint64_t>(r) * num_blks,
                                         exp_base, ti_g, ti_u, nt_n, tiles_per_blk, 0u, num_blks,
                                         lane, k_half, fp32_g, fp32_u);
    }

    if (k_half == 0u) {
        const float  ws   = wsuma_f32[r];
        const float* sr_e = w13_srow_f32 + static_cast<uint64_t>(e) * N2;
        const float  sg   = (row_g < I) ? (sr_e[row_g] * desc.unit) : 0.0f;
        const float  su   = (row_g < I) ? (sr_e[I + row_g] * desc.unit) : 0.0f;
        sh.rt.s_g[wave * 16u + n_sub] = valid_w ? (sg * (fp32_g - Fitq2Traits<CT>::kCentre * ws)) : 0.0f;
        sh.rt.s_u[wave * 16u + n_sub] = valid_w ? (su * (fp32_u - Fitq2Traits<CT>::kCentre * ws)) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) wave32_hadamard_lds_128_strict(sh.rt.s_g, lane, rot_out);
    if (wave == 1u) wave32_hadamard_lds_128_strict(sh.rt.s_u, lane, rot_out);
    lds_barrier();

    if (wave == 0u) {
        const uint32_t os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u && w13_osigns_u32 != nullptr)
                             ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                             : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t*      dst  = mid_bf16_out + static_cast<uint64_t>(pair) * I + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < I) {
                float vg = sh.rt.s_g[col4 + i];
                float vu = sh.rt.s_u[col4 + i];
                if (os_e != nullptr) {
                    vg *= fitq_sign_at(os_e, g_col);
                    vu *= fitq_sign_at(os_e, I + g_col);
                }
                dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
            }
        }
    }
}

template <int CT, bool kShared = false>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_het_a8_simt_splitk_p1(const int8_t* __restrict__ a_i8,
                                           const float* __restrict__ scale_blk_f32,
                                           const int32_t* __restrict__ expert_ids,
                                           const uint32_t* __restrict__ w13_slab,
                                           const Fitq2ExpertDesc* __restrict__ descs,
                                           float* __restrict__ partial_f32,
                                           uint32_t R,
                                           uint32_t topk,
                                           uint32_t H,
                                           uint32_t I,
                                           uint32_t b_a8,
                                           uint32_t num_splits,
                                           Fitq2SimtSharedGateUpArgs sh_args = {}) {
    __shared__ float s_part[kShared ? (16u * 2u * 2u * 8u) : 4u];
    if constexpr (kShared) {
        if (blockIdx.y >= sh_args.routed_gy_limit) {
            if (blockIdx.x >= sh_args.gx_routed || blockIdx.z >= sh_args.z_stride) return;
            const uint32_t sh_blk =
                ((blockIdx.y - sh_args.routed_gy_limit) * sh_args.gx_routed + blockIdx.x) * sh_args.z_stride + blockIdx.z;
            if (sh_args.T == 1u) {
                fq2_simt_bf16_shared_gate_up_4row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                                  sh_args.sg, H, sh_args.Is, sh_blk, s_part);
            } else {
                fq2_simt_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                                  sh_args.sg, sh_args.T, H, sh_args.Is, sh_blk, s_part);
            }
            return;
        }
    }

    const uint32_t nb          = blockIdx.x;
    const uint32_t pair        = blockIdx.y;
    const uint32_t split       = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0        = nb * 128u;
    if (pair >= total_pairs || row0 >= I || split >= num_splits) return;

    const uint32_t        e    = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc = descs[e];
    if (desc.code_type != static_cast<uint32_t>(CT)) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    if (row_w >= I) return;

    const uint32_t r             = pair / topk;
    const uint32_t N2            = I * 2u;
    const uint32_t nt_n          = N2 >> 4;
    const uint32_t num_blks      = H / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t chunk         = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg         = split * chunk;
    const uint32_t b_end         = min(num_blks, b_beg + chunk);

    float fp32_g = 0.0f;
    float fp32_u = 0.0f;
    const uint32_t ti_g      = row_w >> 4;
    const uint32_t ti_u      = (I + row_w) >> 4;
    const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
    fitq2_moe_w13_dot_b128_range<CT>(a_i8 + static_cast<uint64_t>(r) * H,
                                     scale_blk_f32 + static_cast<uint64_t>(r) * num_blks,
                                     exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end,
                                     lane, k_half, fp32_g, fp32_u);

    if (k_half == 0u && row_g < I) {
        const uint64_t slot_base = (static_cast<uint64_t>(split) * total_pairs + pair) * (2ULL * I);
        partial_f32[slot_base + row_g]     = fp32_g;
        partial_f32[slot_base + I + row_g] = fp32_u;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_het_a8_simt_splitk_p1_any(const int8_t* __restrict__ a_i8,
                                               const float* __restrict__ scale_blk_f32,
                                               const int32_t* __restrict__ expert_ids,
                                               const uint32_t* __restrict__ w13_slab,
                                               const Fitq2ExpertDesc* __restrict__ descs,
                                               float* __restrict__ partial_f32,
                                               uint32_t R,
                                               uint32_t topk,
                                               uint32_t H,
                                               uint32_t I,
                                               uint32_t b_a8,
                                               uint32_t num_splits) {
    __shared__ alignas(16) int8_t s_a[512];

    const uint32_t nb          = blockIdx.x;
    const uint32_t pair        = blockIdx.y;
    const uint32_t split       = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0        = nb * 128u;
    if (pair >= total_pairs || row0 >= I || split >= num_splits) return;

    const uint32_t        e    = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;

    const uint32_t r             = pair / topk;
    const uint32_t N2            = I * 2u;
    const uint32_t nt_n          = N2 >> 4;
    const uint32_t num_blks      = H / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t chunk         = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg         = split * chunk;
    const uint32_t b_end         = min(num_blks, b_beg + chunk);
    const uint32_t k_beg         = b_beg * b_a8;
    const uint32_t chunk_bytes   = (b_end > b_beg) ? ((b_end - b_beg) * b_a8) : 0u;
    const bool     stage_a_lds   = (chunk_bytes > 0u && chunk_bytes <= 512u && (chunk_bytes & 15u) == 0u);
    const int8_t*  ar            = a_i8 + static_cast<uint64_t>(r) * H;

    if (stage_a_lds) {
        const uint32_t n16 = chunk_bytes >> 4;
        if (tid < n16) {
            reinterpret_cast<uint4*>(s_a)[tid] = *reinterpret_cast<const uint4*>(ar + k_beg + (tid << 4));
        }
        lds_barrier();
    }
    if (row_w >= I) return;

    float fp32_g = 0.0f;
    float fp32_u = 0.0f;
    const uint32_t  ti_g     = row_w >> 4;
    const uint32_t  ti_u     = (I + row_w) >> 4;
    const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
    const float*    sr       = scale_blk_f32 + static_cast<uint64_t>(r) * num_blks;
    const int8_t*   sa_ptr   = stage_a_lds ? s_a : nullptr;
    switch (ct) {
        case 0u:  fitq2_moe_w13_dot_b128_range<0>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 1u:  fitq2_moe_w13_dot_b128_range<1>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 2u:  fitq2_moe_w13_dot_b128_range<2>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 3u:  fitq2_moe_w13_dot_b128_range<3>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 4u:  fitq2_moe_w13_dot_b128_range<4>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 5u:  fitq2_moe_w13_dot_b128_range<5>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 6u:  fitq2_moe_w13_dot_b128_range<6>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 7u:  fitq2_moe_w13_dot_b128_range<7>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 8u:  fitq2_moe_w13_dot_b128_range<8>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 9u:  fitq2_moe_w13_dot_b128_range<9>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 10u: fitq2_moe_w13_dot_b128_range<10>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 11u: fitq2_moe_w13_dot_b128_range<11>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 12u: fitq2_moe_w13_dot_b128_range<12>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 13u: fitq2_moe_w13_dot_b128_range<13>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        case 14u: fitq2_moe_w13_dot_b128_range<14>(ar, sr, exp_base, ti_g, ti_u, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, fp32_g, fp32_u, sa_ptr); break;
        default: break;
    }

    if (k_half == 0u && row_g < I) {
        const uint64_t slot_base = (static_cast<uint64_t>(split) * total_pairs + pair) * (2ULL * I);
        partial_f32[slot_base + row_g]     = fp32_g;
        partial_f32[slot_base + I + row_g] = fp32_u;
    }
}

// Fused Split-K phase 2 + `w2` `rot_in == 128` block-128 A8 quantizer (`I in {128, 256, 384, 512}`, 0-bit-diff!).
// Eliminates `k_fitq2_rotate_quant_a8_b128_expert_fast128` (40 launches/step) AND the `mid_bf16` HBM read-back.
__global__ __launch_bounds__(256, 4)
void k_fitq2_moe_w13_het_a8_simt_splitk_p2_q128(const float* __restrict__ partial_f32,
                                                const float* __restrict__ wsuma_f32,
                                                const int32_t* __restrict__ expert_ids,
                                                const float* __restrict__ expert_wts,
                                                const Fitq2ExpertDesc* __restrict__ descs,
                                                const float* __restrict__ w13_srow_f32,
                                                const uint32_t* __restrict__ w13_osigns_u32,
                                                const uint32_t* __restrict__ w2_sign_in_u32,
                                                int8_t* __restrict__ mid_a8_out,
                                                float* __restrict__ mid_scale_blk_out,
                                                float* __restrict__ mid_wsuma_out,
                                                uint32_t R,
                                                uint32_t topk,
                                                uint32_t I,
                                                uint32_t rot_out,
                                                uint32_t num_splits,
                                                float gate_cap,
                                                float up_cap,
                                                uint32_t act) {
    const uint32_t pair        = blockIdx.x;
    const uint32_t total_pairs = R * topk;
    if (pair >= total_pairs) return;

    __shared__ float s_g[4][128];
    __shared__ float s_u[4][128];
    __shared__ float s_wsuma[4];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nb_i  = I >> 7; // 1..4
    const uint32_t N2    = I * 2u;

    const uint32_t        e      = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc   = descs[e];
    const uint32_t        r      = pair / topk;
    const float           wt     = expert_wts[pair];
    const float           centre = fq2_centre_for_ct(desc.code_type);
    const float           ws     = wsuma_f32[r];
    const float*          sr_e   = w13_srow_f32 + static_cast<uint64_t>(e) * N2;
    const uint64_t        split_stride = static_cast<uint64_t>(total_pairs) * N2;
    const uint64_t        pair_off     = static_cast<uint64_t>(pair) * N2;

    for (uint32_t col = tid; col < I; col += 256u) {
        float sum_g = 0.0f;
        float sum_u = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const uint64_t base = static_cast<uint64_t>(s) * split_stride + pair_off;
            sum_g += partial_f32[base + col];
            sum_u += partial_f32[base + I + col];
        }
        const uint32_t nb  = col >> 7;
        const uint32_t loc = col & 127u;
        s_g[nb][loc] = (sr_e[col] * desc.unit) * (sum_g - centre * ws);
        s_u[nb][loc] = (sr_e[I + col] * desc.unit) * (sum_u - centre * ws);
    }
    lds_barrier();

    // 2 waves per 128-block (`wave = 2*nb` does gate Hadamard, `2*nb + 1` does up Hadamard) -> 100% parallel!
    const uint32_t h_nb = wave >> 1;
    if (h_nb < nb_i) {
        if ((wave & 1u) == 0u) wave32_hadamard_lds_128_strict(s_g[h_nb], lane, rot_out);
        else                   wave32_hadamard_lds_128_strict(s_u[h_nb], lane, rot_out);
    }
    lds_barrier();

    if (wave < nb_i) {
        const uint32_t  nb        = wave;
        const uint32_t  row0      = nb * 128u;
        const uint32_t  col4      = lane * 4u;
        const uint32_t  os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e      = (rot_out > 1u && w13_osigns_u32 != nullptr)
                                  ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                                  : nullptr;

        uint16_t bq[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t gc = row0 + col4 + i;
            float vg = s_g[nb][col4 + i];
            float vu = s_u[nb][col4 + i];
            if (os_e != nullptr) {
                vg *= fitq_sign_at(os_e, gc);
                vu *= fitq_sign_at(os_e, I + gc);
            }
            bq[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
        }

        // Exact `fitq2_rot128_quant_b128_row` for expert `e` block `nb` (0-bit-diff!).
        const uint32_t  si_stride = (I + 31u) >> 5;
        const uint32_t* si_e      = w2_sign_in_u32 + static_cast<uint64_t>(e) * si_stride;
        float v0 = bf2f(bq[0]), v1 = bf2f(bq[1]), v2 = bf2f(bq[2]), v3 = bf2f(bq[3]);
        const uint32_t sw = si_e[nb * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;

        {
            const float t0 = v0 + v1, t1 = v0 - v1;
            const float t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        {
            const float t0 = v0 + v2, t2 = v0 - v2;
            const float t1 = v1 + v3, t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool  hi = (lane & mask) != 0u;
            const float r0 = __shfl_xor(v0, static_cast<int>(mask));
            const float r1 = __shfl_xor(v1, static_cast<int>(mask));
            const float r2 = __shfl_xor(v2, static_cast<int>(mask));
            const float r3 = __shfl_xor(v3, static_cast<int>(mask));
            v0 = hi ? (r0 - v0) : (v0 + r0);
            v1 = hi ? (r1 - v1) : (v1 + r1);
            v2 = hi ? (r2 - v2) : (v2 + r2);
            v3 = hi ? (r3 - v3) : (v3 + r3);
        }
        const float inv_s128 = 1.0f / sqrtf(128.0f);
        v0 *= inv_s128;
        v1 *= inv_s128;
        v2 *= inv_s128;
        v3 *= inv_s128;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, 1e-8f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off));
        }

        const float s_inv = 127.0f / amax;
        const float sc    = amax / 127.0f;

        int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
        int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
        int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
        int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
        if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

        reinterpret_cast<uint32_t*>(mid_a8_out + static_cast<uint64_t>(pair) * I + row0)[lane] =
            pack4_i8(q0, q1, q2, q3);

        int32_t lsum = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor(lsum, off);
        }
        if (lane == 0u) {
            mid_scale_blk_out[static_cast<uint64_t>(pair) * nb_i + nb] = sc;
            s_wsuma[nb]                                                = sc * static_cast<float>(lsum);
        }
    }
    lds_barrier();

    if (tid == 0u) {
        float tot_ws = 0.0f;
        for (uint32_t b = 0u; b < nb_i; ++b) tot_ws += s_wsuma[b];
        mid_wsuma_out[pair] = tot_ws;
    }
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_w13_het_a8_simt_splitk_p2(const float* __restrict__ partial_f32,
                                           const float* __restrict__ wsuma_f32,
                                           const int32_t* __restrict__ expert_ids,
                                           const float* __restrict__ expert_wts,
                                           const Fitq2ExpertDesc* __restrict__ descs,
                                           const float* __restrict__ w13_srow_f32,
                                           const uint32_t* __restrict__ w13_osigns_u32,
                                           uint16_t* __restrict__ mid_bf16_out,
                                           uint32_t R,
                                           uint32_t topk,
                                           uint32_t I,
                                           uint32_t rot_out,
                                           uint32_t num_splits,
                                           float gate_cap,
                                           float up_cap,
                                           uint32_t act) {
    const uint32_t nb          = blockIdx.x;
    const uint32_t pair        = blockIdx.y;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0        = nb * 128u;
    if (pair >= total_pairs || row0 >= I) return;

    __shared__ float s_g[128];
    __shared__ float s_u[128];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g_col = row0 + tid;

    const uint32_t        e      = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc   = descs[e];
    const uint32_t        r      = pair / topk;
    const float           wt     = expert_wts[pair];
    const uint32_t        N2     = I * 2u;
    const float           centre = fq2_centre_for_ct(desc.code_type);
    const float           ws     = wsuma_f32[r];

    if (g_col < I) {
        const uint64_t split_stride = static_cast<uint64_t>(total_pairs) * N2;
        const uint64_t pair_off     = static_cast<uint64_t>(pair) * N2;
        float sum_g = 0.0f;
        float sum_u = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const uint64_t base = static_cast<uint64_t>(s) * split_stride + pair_off;
            sum_g += partial_f32[base + g_col];
            sum_u += partial_f32[base + I + g_col];
        }
        const float* sr_e = w13_srow_f32 + static_cast<uint64_t>(e) * N2;
        s_g[tid] = (sr_e[g_col] * desc.unit) * (sum_g - centre * ws);
        s_u[tid] = (sr_e[I + g_col] * desc.unit) * (sum_u - centre * ws);
    } else {
        s_g[tid] = 0.0f;
        s_u[tid] = 0.0f;
    }
    lds_barrier();

    if (wave == 0u) wave32_hadamard_lds_128_strict(s_g, lane, rot_out);
    if (wave == 1u) wave32_hadamard_lds_128_strict(s_u, lane, rot_out);
    lds_barrier();

    if (wave == 0u) {
        const uint32_t os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u && w13_osigns_u32 != nullptr)
                             ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                             : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t*      dst  = mid_bf16_out + static_cast<uint64_t>(pair) * I + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t gc = row0 + col4 + i;
            if (gc < I) {
                float vg = s_g[col4 + i];
                float vu = s_u[col4 + i];
                if (os_e != nullptr) {
                    vg *= fitq_sign_at(os_e, gc);
                    vu *= fitq_sign_at(os_e, I + gc);
                }
                dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
            }
        }
    }
}

template <int CT, bool kShared>
void dispatch_moe_w13_simt_ct(hipStream_t s,
                              const int8_t* a_i8,
                              const float* scale_blk_f32,
                              const float* wsuma_f32,
                              const int32_t* expert_ids,
                              const float* expert_wts,
                              const uint32_t* w13_slab,
                              const Fitq2ExpertDesc* descs,
                              const float* w13_srow_f32,
                              const uint32_t* w13_osigns_u32,
                              uint16_t* mid_bf16_tmp,
                              float* splitk_partial,
                              uint32_t num_splits,
                              uint32_t b_a8,
                              const Fitq2MoeParams& p,
                              const Fitq2SimtSharedGateUpArgs& sh_args,
                              dim3 grid) {
    if (num_splits > 1u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_het_a8_simt_splitk_p1<CT, kShared>),
                           grid, dim3(256), 0, s,
                           a_i8, scale_blk_f32, expert_ids, w13_slab, descs, splitk_partial,
                           p.num_rows, p.topk, p.hidden_size, p.inter_size, b_a8, num_splits, sh_args);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w13_het_a8_simt<CT, kShared>),
                           grid, dim3(256), 0, s,
                           a_i8, scale_blk_f32, wsuma_f32, expert_ids, expert_wts,
                           w13_slab, descs, w13_srow_f32, w13_osigns_u32, mid_bf16_tmp,
                           p.num_rows, p.topk, p.hidden_size, p.inter_size, p.rot_out, b_a8,
                           p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation), sh_args);
    }
}

// ============================================================================
// 6. Heterogeneous MoE SIMT `w2` + Combine (All 15 Codes, Block-128 A8, Optional Shared)
// ============================================================================

template <int CT>
__device__ __forceinline__ float fitq2_moe_w2_dot_b128_range(const int8_t* __restrict__ ar,
                                                             const float* __restrict__ scale_row,
                                                             const uint32_t* __restrict__ exp_base,
                                                             uint32_t ti,
                                                             uint32_t nt_n,
                                                             uint32_t tiles_per_blk,
                                                             uint32_t b_beg,
                                                             uint32_t b_end,
                                                             uint32_t lane,
                                                             uint32_t k_half,
                                                             const int8_t* __restrict__ s_a_chunk = nullptr) {
    if (b_beg >= b_end) return 0.0f;
    const auto     lmap     = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t tj_beg   = b_beg * tiles_per_blk;
    const uint32_t tj_end   = b_end * tiles_per_blk;
    const uint32_t k_beg    = tj_beg << 4;
    const bool     use_lds  = (s_a_chunk != nullptr);
    float          fp32_acc = 0.0f;

    uint2 cur = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(exp_base, nt_n, ti, tj_beg), lane);
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * tiles_per_blk;
        for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 nxt = make_uint2(0u, 0u);
            if (tj + 1u < tj_end) {
                nxt = fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(exp_base, nt_n, ti, tj + 1u), lane);
            }
            const uint2 q8 = unpack_tile2_16x16_regs<CT>(cur, lmap);
            cur = nxt;
            const uint32_t col_off = (tj << 4) + (k_half << 3);
            const uint2    a8      = use_lds
                ? *reinterpret_cast<const uint2*>(s_a_chunk + (col_off - k_beg))
                : *reinterpret_cast<const uint2*>(ar + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += scale_row[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

template <int CT>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_het_a8_simt_splitk_p1(const int8_t* __restrict__ mid_a8,
                                          const float* __restrict__ mid_scale_blk_f32,
                                          const int32_t* __restrict__ expert_ids,
                                          const uint32_t* __restrict__ w2_slab,
                                          const Fitq2ExpertDesc* __restrict__ descs,
                                          float* __restrict__ partial_f32,
                                          uint32_t R,
                                          uint32_t topk,
                                          uint32_t H,
                                          uint32_t I,
                                          uint32_t b_a8,
                                          uint32_t num_splits) {
    const uint32_t nb          = blockIdx.x;
    const uint32_t pair        = blockIdx.y;
    const uint32_t split       = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0        = nb * 128u;
    if (pair >= total_pairs || row0 >= H || split >= num_splits) return;

    const uint32_t        e    = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc = descs[e];
    if (desc.code_type != static_cast<uint32_t>(CT)) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    if (row_w >= H) return;

    const uint32_t nt_n          = H >> 4;
    const uint32_t num_blks      = I / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t chunk         = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg         = split * chunk;
    const uint32_t b_end         = min(num_blks, b_beg + chunk);

    const float fp32_acc = fitq2_moe_w2_dot_b128_range<CT>(
        mid_a8 + static_cast<uint64_t>(pair) * I,
        mid_scale_blk_f32 + static_cast<uint64_t>(pair) * num_blks,
        w2_slab + desc.payload_offset_u32,
        row_w >> 4, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half);

    if (k_half == 0u && row_g < H) {
        const uint64_t dst = (static_cast<uint64_t>(split) * total_pairs + pair) * H + row_g;
        partial_f32[dst]   = fp32_acc;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_het_a8_simt_splitk_p1_any(const int8_t* __restrict__ mid_a8,
                                              const float* __restrict__ mid_scale_blk_f32,
                                              const int32_t* __restrict__ expert_ids,
                                              const uint32_t* __restrict__ w2_slab,
                                              const Fitq2ExpertDesc* __restrict__ descs,
                                              float* __restrict__ partial_f32,
                                              uint32_t R,
                                              uint32_t topk,
                                              uint32_t H,
                                              uint32_t I,
                                              uint32_t b_a8,
                                              uint32_t num_splits) {
    __shared__ alignas(16) int8_t s_a[512];

    const uint32_t nb          = blockIdx.x;
    const uint32_t pair        = blockIdx.y;
    const uint32_t split       = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0        = nb * 128u;
    if (pair >= total_pairs || row0 >= H || split >= num_splits) return;

    const uint32_t        e    = static_cast<uint32_t>(expert_ids[pair]);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;

    const uint32_t nt_n          = H >> 4;
    const uint32_t num_blks      = I / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t chunk         = (num_blks + num_splits - 1u) / num_splits;
    const uint32_t b_beg         = split * chunk;
    const uint32_t b_end         = min(num_blks, b_beg + chunk);
    const uint32_t k_beg         = b_beg * b_a8;
    const uint32_t chunk_bytes   = (b_end > b_beg) ? ((b_end - b_beg) * b_a8) : 0u;
    const bool     stage_a_lds   = (chunk_bytes > 0u && chunk_bytes <= 512u && (chunk_bytes & 15u) == 0u);

    const int8_t* ar = mid_a8 + static_cast<uint64_t>(pair) * I;
    if (stage_a_lds) {
        const uint32_t n16 = chunk_bytes >> 4;
        if (tid < n16) {
            reinterpret_cast<uint4*>(s_a)[tid] = *reinterpret_cast<const uint4*>(ar + k_beg + (tid << 4));
        }
        lds_barrier();
    }
    if (row_w >= H) return;

    const float*    sc_r     = mid_scale_blk_f32 + static_cast<uint64_t>(pair) * num_blks;
    const uint32_t* ebase    = w2_slab + desc.payload_offset_u32;
    const uint32_t  ti       = row_w >> 4;
    const int8_t*   sa_ptr   = stage_a_lds ? s_a : nullptr;
    float           fp32_acc = 0.0f;
    switch (ct) {
        case 0u:  fp32_acc = fitq2_moe_w2_dot_b128_range<0>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 1u:  fp32_acc = fitq2_moe_w2_dot_b128_range<1>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 2u:  fp32_acc = fitq2_moe_w2_dot_b128_range<2>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 3u:  fp32_acc = fitq2_moe_w2_dot_b128_range<3>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 4u:  fp32_acc = fitq2_moe_w2_dot_b128_range<4>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 5u:  fp32_acc = fitq2_moe_w2_dot_b128_range<5>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 6u:  fp32_acc = fitq2_moe_w2_dot_b128_range<6>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 7u:  fp32_acc = fitq2_moe_w2_dot_b128_range<7>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 8u:  fp32_acc = fitq2_moe_w2_dot_b128_range<8>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 9u:  fp32_acc = fitq2_moe_w2_dot_b128_range<9>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 10u: fp32_acc = fitq2_moe_w2_dot_b128_range<10>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 11u: fp32_acc = fitq2_moe_w2_dot_b128_range<11>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 12u: fp32_acc = fitq2_moe_w2_dot_b128_range<12>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 13u: fp32_acc = fitq2_moe_w2_dot_b128_range<13>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        case 14u: fp32_acc = fitq2_moe_w2_dot_b128_range<14>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, b_beg, b_end, lane, k_half, sa_ptr); break;
        default: break;
    }

    if (k_half == 0u && row_g < H) {
        const uint64_t dst = (static_cast<uint64_t>(split) * total_pairs + pair) * H + row_g;
        partial_f32[dst]   = fp32_acc;
    }
}

__device__ __forceinline__ void store_w2_combine_acc(const float (&s_acc)[128],
                                                     void* __restrict__ out_ptr,
                                                     uint32_t r,
                                                     uint32_t row0,
                                                     uint32_t H,
                                                     bool out_is_f32,
                                                     uint32_t tid) {
    if (tid < 128u) {
        const uint32_t g_col = row0 + tid;
        if (g_col < H) {
            const float    v   = s_acc[tid];
            const uint64_t idx = static_cast<uint64_t>(r) * H + g_col;
            if (out_is_f32) {
                static_cast<float*>(out_ptr)[idx] = v;
            } else {
                static_cast<uint16_t*>(out_ptr)[idx] = f2bf_rne(v);
            }
        }
    }
}

template <bool kShared = false, uint32_t kShNJ = 1u>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_het_a8_simt_splitk_p2_combine(const float* __restrict__ partial_f32,
                                                  const float* __restrict__ mid_wsuma_f32,
                                                  const int32_t* __restrict__ expert_ids,
                                                  const Fitq2ExpertDesc* __restrict__ descs,
                                                  const float* __restrict__ w2_srow_f32,
                                                  const uint32_t* __restrict__ w2_osigns_u32,
                                                  void* __restrict__ out_ptr,
                                                  uint32_t R,
                                                  uint32_t topk,
                                                  uint32_t H,
                                                  uint32_t rot_out,
                                                  uint32_t num_splits,
                                                  bool out_is_f32,
                                                  Fitq2SimtSharedDownArgs sh_args = {}) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (r >= R || row0 >= H) return;

    __shared__ float s_y[8][128];
    __shared__ float s_acc[128];

    const uint32_t tid         = threadIdx.x;
    const uint32_t wave        = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t col4        = lane * 4u;
    const uint32_t total_pairs = R * topk;
    const uint64_t split_str   = static_cast<uint64_t>(total_pairs) * H;
    const uint32_t os_stride   = (H + 31u) >> 5;

    if (tid < 128u) s_acc[tid] = 0.0f;
    lds_barrier();

    // Process up to 8 expert slots per pass (1 wave per slot -> 100% parallel for topk == 8!)
    for (uint32_t k0 = 0u; k0 < topk; k0 += 8u) {
        const uint32_t ks = k0 + wave;
        if (ks < topk) {
            const uint32_t        pair   = r * topk + ks;
            const uint32_t        e      = static_cast<uint32_t>(expert_ids[pair]);
            const Fitq2ExpertDesc desc   = descs[e];
            const float           centre = fq2_centre_for_ct(desc.code_type);
            const float           ws     = mid_wsuma_f32[pair];
            const float*          sr_e   = w2_srow_f32 + static_cast<uint64_t>(e) * H;
            const uint32_t*       os_e   = (rot_out > 1u && w2_osigns_u32 != nullptr)
                                         ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                                         : nullptr;

            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = row0 + col4 + i;
                if (gc < H && desc.code_type < kFitq2NumCodeTypes) {
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < num_splits; ++s) {
                        sum += partial_f32[static_cast<uint64_t>(s) * split_str + static_cast<uint64_t>(pair) * H + gc];
                    }
                    s_y[wave][col4 + i] = (sr_e[gc] * desc.unit) * (sum - centre * ws);
                } else {
                    s_y[wave][col4 + i] = 0.0f;
                }
            }
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = row0 + col4 + i;
                if (gc < H) {
                    float v = s_y[wave][col4 + i];
                    if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                    // Round per-expert output to BF16 to match y_pair + scatter_combine 0-bit-diff!
                    s_y[wave][col4 + i] = bf2f(f2bf_rne(v));
                }
            }
        }
        lds_barrier();

        const uint32_t rem = min(8u, topk - k0);
        if (tid < 128u) {
            float acc = s_acc[tid];
            for (uint32_t j = 0u; j < rem; ++j) acc += s_y[j][tid];
            s_acc[tid] = acc;
        }
        lds_barrier();
    }

    if constexpr (kShared) {
        fq2_simt_w2_shared_combine_from_acc<kShNJ>(s_acc, sh_args, r, row0, H, wave, lane);
        return;
    }
    store_w2_combine_acc(s_acc, out_ptr, r, row0, H, out_is_f32, tid);
}

// Zero-workspace single-pass heterogeneous MoE `w2` + combine (handles any `topk`, any `code_type` mix, `splitk_ws == nullptr`).
// Only ~4 VGPRs live across the `ct` switch (accumulators live in 1 KiB LDS `s_acc`/`s_y`) -> guaranteed `PRIV=0`!
template <bool kShared = false, uint32_t kShNJ = 1u>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_het_a8_simt_combine_single(const int8_t* __restrict__ mid_a8,
                                               const float* __restrict__ mid_scale_blk_f32,
                                               const float* __restrict__ mid_wsuma_f32,
                                               const int32_t* __restrict__ expert_ids,
                                               const uint32_t* __restrict__ w2_slab,
                                               const Fitq2ExpertDesc* __restrict__ descs,
                                               const float* __restrict__ w2_srow_f32,
                                               const uint32_t* __restrict__ w2_osigns_u32,
                                               void* __restrict__ out_ptr,
                                               uint32_t R,
                                               uint32_t topk,
                                               uint32_t H,
                                               uint32_t I,
                                               uint32_t rot_out,
                                               uint32_t b_a8,
                                               bool out_is_f32,
                                               Fitq2SimtSharedDownArgs sh_args = {}) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (r >= R || row0 >= H) return;

    __shared__ float s_acc[128];
    __shared__ float s_y[128];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_sub   = lane & 15u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t row_w   = row0 + wave * 16u;
    const uint32_t row_g   = row_w + n_sub;
    const bool     valid_w = (row_w < H);

    const uint32_t nt_n          = H >> 4;
    const uint32_t num_blks      = I / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t os_stride     = (H + 31u) >> 5;

    if (tid < 128u) s_acc[tid] = 0.0f;
    lds_barrier();

    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t        pair = r * topk + k;
        const uint32_t        e    = static_cast<uint32_t>(expert_ids[pair]);
        const Fitq2ExpertDesc desc = descs[e];
        const uint32_t        ct   = desc.code_type;

        float fp32_acc = 0.0f;
        if (valid_w && num_blks > 0u && ct < kFitq2NumCodeTypes) {
            const int8_t*   ar    = mid_a8 + static_cast<uint64_t>(pair) * I;
            const float*    sc_r  = mid_scale_blk_f32 + static_cast<uint64_t>(pair) * num_blks;
            const uint32_t* ebase = w2_slab + desc.payload_offset_u32;
            const uint32_t  ti    = row_w >> 4;
            switch (ct) {
                case 0u:  fp32_acc = fitq2_moe_w2_dot_b128_range<0>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 1u:  fp32_acc = fitq2_moe_w2_dot_b128_range<1>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 2u:  fp32_acc = fitq2_moe_w2_dot_b128_range<2>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 3u:  fp32_acc = fitq2_moe_w2_dot_b128_range<3>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 4u:  fp32_acc = fitq2_moe_w2_dot_b128_range<4>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 5u:  fp32_acc = fitq2_moe_w2_dot_b128_range<5>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 6u:  fp32_acc = fitq2_moe_w2_dot_b128_range<6>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 7u:  fp32_acc = fitq2_moe_w2_dot_b128_range<7>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 8u:  fp32_acc = fitq2_moe_w2_dot_b128_range<8>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 9u:  fp32_acc = fitq2_moe_w2_dot_b128_range<9>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 10u: fp32_acc = fitq2_moe_w2_dot_b128_range<10>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 11u: fp32_acc = fitq2_moe_w2_dot_b128_range<11>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 12u: fp32_acc = fitq2_moe_w2_dot_b128_range<12>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 13u: fp32_acc = fitq2_moe_w2_dot_b128_range<13>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                case 14u: fp32_acc = fitq2_moe_w2_dot_b128_range<14>(ar, sc_r, ebase, ti, nt_n, tiles_per_blk, 0u, num_blks, lane, k_half); break;
                default: break;
            }
        }

        if (k_half == 0u) {
            const float  centre = fq2_centre_for_ct(ct);
            const float  ws     = mid_wsuma_f32[pair];
            const float* sr_e   = w2_srow_f32 + static_cast<uint64_t>(e) * H;
            const float  sr_u   = (row_g < H) ? (sr_e[row_g] * desc.unit) : 0.0f;
            s_y[wave * 16u + n_sub] = (valid_w && ct < kFitq2NumCodeTypes) ? (sr_u * (fp32_acc - centre * ws)) : 0.0f;
        }
        lds_barrier();

        if (wave == 0u) {
            wave32_hadamard_lds_128_strict(s_y, lane, rot_out);
            const uint32_t* os_e = (rot_out > 1u && w2_osigns_u32 != nullptr)
                                 ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                                 : nullptr;
            const uint32_t col4 = lane * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = row0 + col4 + i;
                if (gc < H) {
                    float v = s_y[col4 + i];
                    if (os_e != nullptr) v *= fitq_sign_at(os_e, gc);
                    s_acc[col4 + i] += bf2f(f2bf_rne(v));
                }
            }
        }
        lds_barrier();
    }

    if constexpr (kShared) {
        fq2_simt_w2_shared_combine_from_acc<kShNJ>(s_acc, sh_args, r, row0, H, wave, lane);
        return;
    }
    store_w2_combine_acc(s_acc, out_ptr, r, row0, H, out_is_f32, tid);
}

// ============================================================================
// 7. Block-128 MoE Activation & Metadata Gather Kernel
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_gather_a8_b128(const int8_t* __restrict__ a_i8,
                                const float* __restrict__ scale_blk_f32,
                                const float* __restrict__ wsuma_f32,
                                const float* __restrict__ wts_f32,
                                const int32_t* __restrict__ src_pair_i32,
                                int8_t* __restrict__ a_sorted_i8,
                                float* __restrict__ scale_blk_sorted_f32,
                                float* __restrict__ wsuma_sorted_f32,
                                float* __restrict__ wts_sorted_f32,
                                uint32_t P,
                                uint32_t topk,
                                uint32_t H,
                                uint32_t num_blks) {
    const uint32_t dst = blockIdx.x;
    if (dst >= P) return;
    const int32_t sp_raw = src_pair_i32[dst];
    if (sp_raw < 0) return;

    const uint32_t src_p = static_cast<uint32_t>(sp_raw);
    const uint32_t r     = src_p / topk;
    const uint32_t tid   = threadIdx.x;

    if (tid == 0u) {
        wsuma_sorted_f32[dst] = wsuma_f32[r];
        wts_sorted_f32[dst]   = wts_f32[src_p];
    }

    const float* sc_src = scale_blk_f32 + static_cast<uint64_t>(r) * num_blks;
    float*       sc_dst = scale_blk_sorted_f32 + static_cast<uint64_t>(dst) * num_blks;
    for (uint32_t b = tid; b < num_blks; b += 256u) {
        sc_dst[b] = sc_src[b];
    }

    const uint4* src4 = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(r) * H);
    uint4*       dst4 = reinterpret_cast<uint4*>(a_sorted_i8 + static_cast<uint64_t>(dst) * H);
    const uint32_t n4 = H >> 4;
    for (uint32_t i = tid; i < n4; i += 256u) {
        dst4[i] = src4[i];
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_bf16_shared_gate_up_only(Fitq2SimtSharedGateUpArgs sh_args, uint32_t H) {
    __shared__ float s_part[16u * 2u * 2u * 8u];
    const uint32_t sh_blk = blockIdx.x;
    if (sh_args.T == 1u) {
        fq2_simt_bf16_shared_gate_up_4row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                          sh_args.sg, H, sh_args.Is, sh_blk, s_part);
    } else {
        fq2_simt_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                          sh_args.sg, sh_args.T, H, sh_args.Is, sh_blk, s_part);
    }
}

template <uint32_t kShNJ>
__global__ __launch_bounds__(256, 2)
void k_fitq2_bf16_shared_down_add_only(const float* __restrict__ rt_f32,
                                       const uint16_t* __restrict__ rt_bf16,
                                       bool rt_is_f32,
                                       Fitq2SimtSharedDownArgs sh,
                                       uint32_t R,
                                       uint32_t H) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (r >= R || row0 >= H) return;
    __shared__ float s_acc[128];
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid < 128u) {
        const uint32_t gc = row0 + tid;
        if (gc < H) {
            const uint64_t idx = static_cast<uint64_t>(r) * H + gc;
            s_acc[tid] = rt_is_f32 ? rt_f32[idx] : bf2f(rt_bf16[idx]);
        } else {
            s_acc[tid] = 0.0f;
        }
    }
    lds_barrier();
    fq2_simt_w2_shared_combine_from_acc<kShNJ>(s_acc, sh, r, row0, H, wave, lane);
}

} // namespace

// ============================================================================
// Internal Shared Per-Expert Quantizer Launcher (Used by SIMT & WMMA MoE w13)
// ============================================================================

namespace fitq2_dev {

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
                                              uint32_t a8_block_size) {
    if (total_pairs == 0u || K == 0u) return;
    auto s = static_cast<hipStream_t>(stream);
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);

    if (rot_in == 128u && b_a8 == 128u && (K & 127u) == 0u && K <= 8192u && sign_in_table_u32 != nullptr) {
        const uint32_t num_blks = K >> 7;
        const uint32_t waves    = (num_blks < 8u) ? num_blks : 8u;
        hipLaunchKernelGGL(k_fitq2_rotate_quant_a8_b128_expert_fast128,
                           dim3(total_pairs), dim3(waves * 32u), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const int32_t*>(expert_ids_or_off_i32),
                           is_grouped_off, num_experts,
                           static_cast<const uint32_t*>(sign_in_table_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(scale_blk_f32_out),
                           static_cast<float*>(weighted_suma_f32_out),
                           total_pairs, K);
        return;
    }

    hipLaunchKernelGGL(k_fitq2_rotate_quant_a8_b128_expert_generic,
                       dim3(total_pairs), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const int32_t*>(expert_ids_or_off_i32),
                       is_grouped_off, num_experts,
                       static_cast<const uint32_t*>(sign_in_table_u32),
                       static_cast<int8_t*>(a_i8_out),
                       static_cast<float*>(scale_blk_f32_out),
                       static_cast<float*>(weighted_suma_f32_out),
                       total_pairs, K, rot_in, b_a8);
}

} // namespace fitq2_dev

// ============================================================================
// Public Host-Callable Launchers (`core/kernels/fitq2_launchers.hpp`)
// ============================================================================

void launch_fitq2_decode_rings(void* stream,
                               const void* streams_u32,
                               void* q_out_u8,
                               Fitq2CodeType code,
                               uint32_t nvals,
                               uint32_t num_rings) {
    if (num_rings == 0u || nvals == 0u) return;
    auto s          = static_cast<hipStream_t>(stream);
    const auto* st  = static_cast<const uint32_t*>(streams_u32);
    auto*       out = static_cast<uint8_t*>(q_out_u8);

    switch (static_cast<uint8_t>(code)) {
        case 0u:  dispatch_decode_rings_ct<0>(s, st, out, nvals, num_rings); break;
        case 1u:  dispatch_decode_rings_ct<1>(s, st, out, nvals, num_rings); break;
        case 2u:  dispatch_decode_rings_ct<2>(s, st, out, nvals, num_rings); break;
        case 3u:  dispatch_decode_rings_ct<3>(s, st, out, nvals, num_rings); break;
        case 4u:  dispatch_decode_rings_ct<4>(s, st, out, nvals, num_rings); break;
        case 5u:  dispatch_decode_rings_ct<5>(s, st, out, nvals, num_rings); break;
        case 6u:  dispatch_decode_rings_ct<6>(s, st, out, nvals, num_rings); break;
        case 7u:  dispatch_decode_rings_ct<7>(s, st, out, nvals, num_rings); break;
        case 8u:  dispatch_decode_rings_ct<8>(s, st, out, nvals, num_rings); break;
        case 9u:  dispatch_decode_rings_ct<9>(s, st, out, nvals, num_rings); break;
        case 10u: dispatch_decode_rings_ct<10>(s, st, out, nvals, num_rings); break;
        case 11u: dispatch_decode_rings_ct<11>(s, st, out, nvals, num_rings); break;
        case 12u: dispatch_decode_rings_ct<12>(s, st, out, nvals, num_rings); break;
        case 13u: dispatch_decode_rings_ct<13>(s, st, out, nvals, num_rings); break;
        case 14u: dispatch_decode_rings_ct<14>(s, st, out, nvals, num_rings); break;
        default: break;
    }
}

void launch_fitq2_rotate_quant_a8_b128(void* stream,
                                       const void* x_bf16,
                                       const void* sign_in_u32,
                                       void* a_i8_out,
                                       void* scale_blk_f32_out,
                                       void* weighted_suma_f32_out,
                                       uint32_t M,
                                       uint32_t K,
                                       uint32_t rot_in,
                                       uint32_t a8_block_size) {
    if (M == 0u || K == 0u) return;
    auto s = static_cast<hipStream_t>(stream);
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);

    if (rot_in == 128u && b_a8 == 128u && (K & 127u) == 0u && K <= 8192u && sign_in_u32 != nullptr) {
        const uint32_t num_blks = K >> 7;
        const uint32_t waves    = (num_blks < 8u) ? num_blks : 8u;
        hipLaunchKernelGGL(k_fitq2_rotate_quant_a8_b128_fast128,
                           dim3(M), dim3(waves * 32u), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(scale_blk_f32_out),
                           static_cast<float*>(weighted_suma_f32_out),
                           M, K);
        return;
    }

    hipLaunchKernelGGL(k_fitq2_rotate_quant_a8_b128_generic,
                       dim3(M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint32_t*>(sign_in_u32),
                       static_cast<int8_t*>(a_i8_out),
                       static_cast<float*>(scale_blk_f32_out),
                       static_cast<float*>(weighted_suma_f32_out),
                       M, K, rot_in, b_a8);
}

void launch_fitq2_dense_a8_simt(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* weighted_suma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                const void* out_signs_u32,
                                void* y_out,
                                const Fitq2DenseParams& p,
                                void* splitk_f32_scratch,
                                uint64_t splitk_scratch_bytes) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    auto s              = static_cast<hipStream_t>(stream);
    const auto* a       = static_cast<const int8_t*>(a_i8);
    const auto* sc      = static_cast<const float*>(scale_blk_f32);
    const auto* ws      = static_cast<const float*>(weighted_suma_f32);
    const auto* sr      = static_cast<const float*>(s_row_f32);
    const auto* os      = static_cast<const uint32_t*>(out_signs_u32);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.K, p.a8_block_size);

    if (p.kind == FitqStorageKind::Plain8) {
        launch_dense_simt_impl<0, true>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8,
                                        splitk_f32_scratch, splitk_scratch_bytes);
        return;
    }

    switch (static_cast<uint8_t>(p.code)) {
        case 0u:  launch_dense_simt_impl<0, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 1u:  launch_dense_simt_impl<1, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 2u:  launch_dense_simt_impl<2, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 3u:  launch_dense_simt_impl<3, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 4u:  launch_dense_simt_impl<4, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 5u:  launch_dense_simt_impl<5, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 6u:  launch_dense_simt_impl<6, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 7u:  launch_dense_simt_impl<7, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 8u:  launch_dense_simt_impl<8, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 9u:  launch_dense_simt_impl<9, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 10u: launch_dense_simt_impl<10, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 11u: launch_dense_simt_impl<11, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 12u: launch_dense_simt_impl<12, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 13u: launch_dense_simt_impl<13, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        case 14u: launch_dense_simt_impl<14, false>(s, a, sc, ws, w_payload, sr, os, y_out, p, b_a8, splitk_f32_scratch, splitk_scratch_bytes); break;
        default: break;
    }
}

bool launch_fitq2_dense_multi_a8_simt(void* stream,
                                      const void* a_i8,
                                      const void* scale_blk_f32,
                                      const void* weighted_suma_f32,
                                      const Fitq2DenseMultiTarget* targets,
                                      uint32_t num_targets,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t rot_out,
                                      uint32_t a8_block_size,
                                      FitqStorageKind kind,
                                      Fitq2CodeType code,
                                      void* splitk_f32_scratch,
                                      uint64_t splitk_scratch_bytes) {
    if (targets == nullptr || num_targets == 0u || num_targets > 4u) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || weighted_suma_f32 == nullptr) return false;
    if (M == 0u || M > 8u || K == 0u || (K & 15u) != 0u) return false;
    if (rot_out == 0u || rot_out > 128u || (rot_out & (rot_out - 1u)) != 0u) return false;
    if (kind != FitqStorageKind::Packed && kind != FitqStorageKind::Plain8) return false;
    if (kind == FitqStorageKind::Packed && static_cast<uint8_t>(code) >= kFitq2NumCodeTypes) return false;

    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 == 0u || (b_a8 & 15u) != 0u || (K % b_a8) != 0u) return false;
    const uint32_t num_blks = K / b_a8;

    Fitq2MultiTargetsPack pack{};
    pack.num_targets = num_targets;
    uint32_t nb_acc  = 0u;
    for (uint32_t i = 0u; i < num_targets; ++i) {
        const Fitq2DenseMultiTarget& src = targets[i];
        if (src.w_payload == nullptr || src.s_row_f32 == nullptr || src.y_out == nullptr) return false;
        if (src.N == 0u || src.N > 8192u) return false;
        if (kind == FitqStorageKind::Packed && (src.N & 15u) != 0u) return false;
        if (rot_out > 1u && src.out_signs_u32 == nullptr) return false;
        pack.t[i].w          = src.w_payload;
        pack.t[i].sr         = static_cast<const float*>(src.s_row_f32);
        pack.t[i].os         = static_cast<const uint32_t*>(src.out_signs_u32);
        pack.t[i].y          = src.y_out;
        pack.t[i].n          = src.N;
        pack.t[i].nb_off     = nb_acc;
        pack.t[i].unit       = src.unit;
        pack.t[i].out_is_f32 = src.out_is_f32 ? 1u : 0u;
        nb_acc += (src.N + 127u) / 128u;
    }
    if (nb_acc == 0u) return false;
    pack.total_nb = nb_acc;

    // Match `launch_fitq2_dense_a8_simt` Split-K count on EVERY target so multi == per-target is 100% 0-bit-diff!
    const uint32_t cand_splits = fq2_dense_splitk_count(targets[0].N, num_blks);
    for (uint32_t i = 1u; i < num_targets; ++i) {
        if (fq2_dense_splitk_count(targets[i].N, num_blks) != cand_splits) return false;
    }
    const uint64_t total_cols_pad = static_cast<uint64_t>(pack.total_nb) * 128ULL;
    const uint64_t partials_bytes = static_cast<uint64_t>(cand_splits) * 8ULL * total_cols_pad * sizeof(float);
    const uint64_t counters_end   = kFitqSplitkCounterOffset + static_cast<uint64_t>(pack.total_nb) * sizeof(uint32_t);
    uint32_t       num_splits     = 1u;
    if (splitk_f32_scratch != nullptr && num_blks >= cand_splits) {
        if (splitk_scratch_bytes >= kFitqDenseSplitkScratchBytes &&
            partials_bytes <= kFitqSplitkCounterOffset &&
            counters_end <= splitk_scratch_bytes) {
            num_splits = cand_splits;
        } else {
            return false; // per-target would use Split-K, so fall back rather than silently switching to single-pass
        }
    }

    auto        s  = static_cast<hipStream_t>(stream);
    const auto* a  = static_cast<const int8_t*>(a_i8);
    const auto* sc = static_cast<const float*>(scale_blk_f32);
    const auto* ws = static_cast<const float*>(weighted_suma_f32);

    if (kind == FitqStorageKind::Plain8) {
        launch_dense_multi_simt_impl<0, true>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch);
        return true;
    }

    switch (static_cast<uint8_t>(code)) {
        case 0u:  launch_dense_multi_simt_impl<0, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 1u:  launch_dense_multi_simt_impl<1, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 2u:  launch_dense_multi_simt_impl<2, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 3u:  launch_dense_multi_simt_impl<3, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 4u:  launch_dense_multi_simt_impl<4, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 5u:  launch_dense_multi_simt_impl<5, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 6u:  launch_dense_multi_simt_impl<6, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 7u:  launch_dense_multi_simt_impl<7, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 8u:  launch_dense_multi_simt_impl<8, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 9u:  launch_dense_multi_simt_impl<9, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 10u: launch_dense_multi_simt_impl<10, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 11u: launch_dense_multi_simt_impl<11, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 12u: launch_dense_multi_simt_impl<12, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 13u: launch_dense_multi_simt_impl<13, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        case 14u: launch_dense_multi_simt_impl<14, false>(s, a, sc, ws, pack, M, K, rot_out, b_a8, num_splits, splitk_f32_scratch); return true;
        default:  return false;
    }
}

bool launch_fitq2_dense_p8_r128_dec(void* stream,
                                    const void* x_bf16,
                                    const void* sign_in_u32,
                                    void* a_i8_ws,
                                    void* scale_blk_ws,
                                    void* wsuma_ws,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    const void* out_signs_u32,
                                    void* y_out,
                                    const Fitq2DenseParams& p,
                                    void* splitk_f32_scratch,
                                    uint64_t splitk_scratch_bytes) {
    if (x_bf16 == nullptr || sign_in_u32 == nullptr || a_i8_ws == nullptr ||
        scale_blk_ws == nullptr || wsuma_ws == nullptr || w_payload == nullptr ||
        s_row_f32 == nullptr || y_out == nullptr) {
        return false;
    }
    if (p.kind != FitqStorageKind::Plain8 || p.y_out2 != nullptr) return false;
    if (p.M == 0u || p.M > 8u || p.N == 0u || p.N > 8192u) return false;
    if (p.K < 128u || (p.K & 127u) != 0u || p.K > 4096u) return false;
    if (p.rot_in != 128u || fitq2_eff_a8_block(p.K, p.a8_block_size) != 128u) return false;
    if (p.rot_out == 0u || p.rot_out > 128u || (p.rot_out & (p.rot_out - 1u)) != 0u) return false;
    if (p.rot_out > 1u && out_signs_u32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(x_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_i8_ws) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_payload) & 15u) != 0u) {
        return false;
    }

    auto           s          = static_cast<hipStream_t>(stream);
    const uint32_t nb_n       = (p.N + 127u) / 128u;
    const uint32_t num_blks   = p.K >> 7;
    const uint32_t num_splits = fq2_dense_splitk_count(p.N, num_blks);

    if (splitk_f32_scratch != nullptr && num_blks >= num_splits) {
        const uint64_t partials_bytes = static_cast<uint64_t>(num_splits) * 8ULL * p.N * sizeof(float);
        const uint64_t counters_end   = kFitqSplitkCounterOffset + static_cast<uint64_t>(nb_n) * sizeof(uint32_t);
        if (splitk_scratch_bytes < kFitqDenseSplitkScratchBytes ||
            partials_bytes > kFitqSplitkCounterOffset ||
            counters_end > splitk_scratch_bytes) {
            return false;
        }
        const uint32_t gx       = avoid_2048_wave_stall_fq2(nb_n, num_splits, 256u);
        auto*          partial  = static_cast<float*>(splitk_f32_scratch);
        auto*          counters = reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(splitk_f32_scratch) + kFitqSplitkCounterOffset);
        hipLaunchKernelGGL(k_fitq2_dense_p8_r128_dec_fused_sk,
                           dim3(gx, num_splits), dim3(256), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_ws),
                           static_cast<float*>(scale_blk_ws),
                           static_cast<float*>(wsuma_ws),
                           static_cast<const uint8_t*>(w_payload),
                           static_cast<const float*>(s_row_f32),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out, partial, counters,
                           p.M, p.N, p.K, p.rot_out, num_splits, p.out_is_f32, p.out_stride);
        return true;
    }

    const uint32_t gx = avoid_2048_wave_stall_fq2(nb_n, 1u, 256u);
    hipLaunchKernelGGL(k_fitq2_dense_p8_r128_dec_single,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint32_t*>(sign_in_u32),
                       static_cast<int8_t*>(a_i8_ws),
                       static_cast<float*>(scale_blk_ws),
                       static_cast<float*>(wsuma_ws),
                       static_cast<const uint8_t*>(w_payload),
                       static_cast<const float*>(s_row_f32),
                       static_cast<const uint32_t*>(out_signs_u32),
                       y_out, p.M, p.N, p.K, p.rot_out, p.out_is_f32, p.out_stride);
    return true;
}

bool launch_fitq2_shared_mlp_add_simt(void* stream, const Fitq2SharedMlpArgs& a, uint32_t T, uint32_t H) {
    if (T == 0u || T > 8u) return false;
    if (H < 128u || (H & 127u) != 0u || H > 4096u) return false;
    if (a.Is != 256u && a.Is != 512u) return false;
    if (fitq2_eff_a8_block(H, a.a8_block_size) != 128u || fitq2_eff_a8_block(a.Is, a.a8_block_size) != 128u) {
        return false;
    }
    if (a.down_rot_in != 128u || a.down_sign_in == nullptr) return false;
    if (a.gate_rot_out == 0u || a.gate_rot_out > 128u || (a.gate_rot_out & (a.gate_rot_out - 1u)) != 0u) return false;
    if (a.up_rot_out == 0u || a.up_rot_out > 128u || (a.up_rot_out & (a.up_rot_out - 1u)) != 0u) return false;
    if (a.down_rot_out == 0u || a.down_rot_out > 128u || (a.down_rot_out & (a.down_rot_out - 1u)) != 0u) return false;
    if (a.gate_rot_out > 1u && a.gate_osigns == nullptr) return false;
    if (a.up_rot_out > 1u && a.up_osigns == nullptr) return false;
    if (a.down_rot_out > 1u && a.down_osigns == nullptr) return false;

    auto valid_kind = [](FitqStorageKind k, Fitq2CodeType c) noexcept {
        if (k == FitqStorageKind::Plain8) return true;
        return (k == FitqStorageKind::Packed) && (static_cast<uint8_t>(c) < kFitq2NumCodeTypes);
    };
    if (!valid_kind(a.gate_kind, a.gate_code) ||
        !valid_kind(a.up_kind, a.up_code) ||
        !valid_kind(a.down_kind, a.down_code)) {
        return false;
    }
    if (a.x_bf16 == nullptr || a.a_i8 == nullptr || a.scale_blk_f32 == nullptr || a.wsuma_f32 == nullptr ||
        a.gate_payload == nullptr || a.gate_srow_f32 == nullptr ||
        a.up_payload == nullptr || a.up_srow_f32 == nullptr ||
        a.down_payload == nullptr || a.down_srow_f32 == nullptr ||
        a.gate_inp_bf16 == nullptr || a.mid_bf16 == nullptr || a.sg_f32 == nullptr ||
        a.splitk_ws == nullptr || a.out == nullptr) {
        return false;
    }
    if (a.gate_kind != a.up_kind || (a.gate_kind == FitqStorageKind::Packed && a.gate_code != a.up_code)) {
        return false;
    }
    if (a.splitk_bytes < kFitqDenseSplitkScratchBytes) return false;
    if ((reinterpret_cast<uintptr_t>(a.x_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a.gate_inp_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a.mid_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(a.splitk_ws) & 15u) != 0u) {
        return false;
    }

    auto* ws_bytes = static_cast<uint8_t*>(a.splitk_ws);
    auto  s        = static_cast<hipStream_t>(stream);

    Fitq2SharedGuDev gu{};
    gu.x_bf16         = static_cast<const uint16_t*>(a.x_bf16);
    gu.a_i8           = static_cast<const int8_t*>(a.a_i8);
    gu.scale_blk_f32  = static_cast<const float*>(a.scale_blk_f32);
    gu.wsuma_f32      = static_cast<const float*>(a.wsuma_f32);
    gu.gate_payload   = a.gate_payload;
    gu.gate_srow_f32  = static_cast<const float*>(a.gate_srow_f32);
    gu.gate_osigns    = static_cast<const uint32_t*>(a.gate_osigns);
    gu.gate_unit      = a.gate_unit;
    gu.gate_rot_out   = a.gate_rot_out;
    gu.up_payload     = a.up_payload;
    gu.up_srow_f32    = static_cast<const float*>(a.up_srow_f32);
    gu.up_osigns      = static_cast<const uint32_t*>(a.up_osigns);
    gu.up_unit        = a.up_unit;
    gu.up_rot_out     = a.up_rot_out;
    gu.down_sign_in   = static_cast<const uint32_t*>(a.down_sign_in);
    gu.gate_inp       = static_cast<const uint16_t*>(a.gate_inp_bf16);
    gu.mid_bf16       = static_cast<uint16_t*>(a.mid_bf16);
    gu.sg_f32         = static_cast<float*>(a.sg_f32);
    gu.part_g         = reinterpret_cast<float*>(ws_bytes + kFq2ShPartGOff);
    gu.part_u         = reinterpret_cast<float*>(ws_bytes + kFq2ShPartUOff);
    gu.mid_a8         = reinterpret_cast<int8_t*>(ws_bytes + kFq2ShMidA8Off);
    gu.mid_scale_blk  = reinterpret_cast<float*>(ws_bytes + kFq2ShMidScaleOff);
    gu.mid_wsuma_part = reinterpret_cast<float*>(ws_bytes + kFq2ShMidWsumaOff);
    gu.counters       = reinterpret_cast<uint32_t*>(ws_bytes + kFitqSplitkCounterOffset);
    gu.T              = T;
    gu.H              = H;
    gu.Is             = a.Is;
    const uint32_t num_blks_h = H >> 7;
    gu.num_splits     = (num_blks_h >= 16u) ? 16u : (num_blks_h >= 8u) ? 8u : 4u;

    const uint32_t nb_is = a.Is >> 7;
    const uint32_t gx1   = avoid_2048_wave_stall_fq2(nb_is * gu.num_splits + 1u, 1u, 256u);
    if (a.gate_kind == FitqStorageKind::Plain8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<0, true>), dim3(gx1), dim3(256), 0, s, gu);
    } else {
        switch (static_cast<uint8_t>(a.gate_code)) {
            case 0u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<0, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 1u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<1, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 2u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<2, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 3u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<3, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 4u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<4, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 5u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<5, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 6u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<6, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 7u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<7, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 8u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<8, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 9u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<9, false>),  dim3(gx1), dim3(256), 0, s, gu); break;
            case 10u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<10, false>), dim3(gx1), dim3(256), 0, s, gu); break;
            case 11u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<11, false>), dim3(gx1), dim3(256), 0, s, gu); break;
            case 12u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<12, false>), dim3(gx1), dim3(256), 0, s, gu); break;
            case 13u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<13, false>), dim3(gx1), dim3(256), 0, s, gu); break;
            case 14u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_gu_act_quant_simt<14, false>), dim3(gx1), dim3(256), 0, s, gu); break;
            default: return false;
        }
    }

    Fitq2SharedDownDev dn{};
    dn.mid_a8         = gu.mid_a8;
    dn.mid_scale_blk  = gu.mid_scale_blk;
    dn.mid_wsuma_part = gu.mid_wsuma_part;
    dn.sg_f32         = gu.sg_f32;
    dn.down_payload   = a.down_payload;
    dn.down_srow_f32  = static_cast<const float*>(a.down_srow_f32);
    dn.down_osigns    = static_cast<const uint32_t*>(a.down_osigns);
    dn.rt_f32         = static_cast<const float*>(a.rt_f32);
    dn.out            = a.out;
    dn.down_unit      = a.down_unit;
    dn.down_is_p8     = (a.down_kind == FitqStorageKind::Plain8) ? 1u : 0u;
    dn.down_ct        = static_cast<uint32_t>(a.down_code);
    dn.down_rot_out   = a.down_rot_out;
    dn.T              = T;
    dn.H              = H;
    dn.Is             = a.Is;
    dn.out_is_f32     = a.out_is_f32 ? 1u : 0u;

    const uint32_t gx2 = avoid_2048_wave_stall_fq2(H >> 7, 1u, 256u);
    if (a.down_kind == FitqStorageKind::Plain8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<0, true>), dim3(gx2), dim3(256), 0, s, dn);
    } else {
        switch (static_cast<uint8_t>(a.down_code)) {
            case 0u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<0, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 1u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<1, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 2u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<2, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 3u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<3, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 4u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<4, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 5u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<5, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 6u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<6, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 7u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<7, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 8u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<8, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 9u:  hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<9, false>),  dim3(gx2), dim3(256), 0, s, dn); break;
            case 10u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<10, false>), dim3(gx2), dim3(256), 0, s, dn); break;
            case 11u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<11, false>), dim3(gx2), dim3(256), 0, s, dn); break;
            case 12u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<12, false>), dim3(gx2), dim3(256), 0, s, dn); break;
            case 13u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<13, false>), dim3(gx2), dim3(256), 0, s, dn); break;
            case 14u: hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_shared_down_add_simt<14, false>), dim3(gx2), dim3(256), 0, s, dn); break;
            default: return false;
        }
    }
    return true;
}

void launch_fitq2_moe_w13_het_a8_simt(void* stream,
                                      const void* a_i8,
                                      const void* scale_blk_f32,
                                      const void* weighted_suma_f32,
                                      const void* expert_ids_i32,
                                      const void* expert_wts_f32,
                                      const void* w13_streams,
                                      const Fitq2ExpertDesc* w13_desc,
                                      const void* w13_srow_f32,
                                      const void* w13_osigns_u32,
                                      const void* w2_sign_in_u32,
                                      uint32_t w2_rot_in,
                                      void* mid_bf16_tmp,
                                      void* mid_a8_out,
                                      void* mid_scale_blk_out,
                                      void* mid_wsuma_out,
                                      const Fitq2MoeParams& p,
                                      void* splitk_ws,
                                      uint64_t splitk_ws_bytes,
                                      const FitqBf16SharedArgs* shared) {
    const uint32_t total_pairs = p.num_rows * p.topk;
    if (total_pairs == 0u || p.inter_size == 0u || p.hidden_size == 0u) return;

    auto s              = static_cast<hipStream_t>(stream);
    const uint32_t b_a8 = fitq2_eff_a8_block(p.hidden_size, p.a8_block_size);
    const uint32_t nb_i = (p.inter_size + 127u) / 128u;
    const uint32_t num_blks = p.hidden_size / b_a8;
    const uint32_t mask = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;

    constexpr uint32_t kCandSplits = 4u;
    const uint64_t needed_sk       = static_cast<uint64_t>(kCandSplits) * 8ULL * p.topk * (2ULL * p.inter_size) * sizeof(float);
    const uint32_t num_splits      = (splitk_ws != nullptr && p.num_rows <= 8u && num_blks >= kCandSplits &&
                                      splitk_ws_bytes >= needed_sk)
                                   ? kCandSplits
                                   : 1u;

    const bool do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    Fitq2SimtSharedGateUpArgs sh_args{};
    uint32_t gy_shared = total_pairs;
    if (do_shared) {
        const uint32_t rows_sh   = shared->Is + 1u;
        const uint32_t sh_blocks = (p.num_rows == 1u) ? ((rows_sh + 3u) / 4u) : ((rows_sh + 1u) / 2u);
        const uint32_t per_y     = nb_i * num_splits;
        const uint32_t extra_y   = (sh_blocks + per_y - 1u) / per_y;
        gy_shared                = total_pairs + extra_y;
        sh_args.x                = static_cast<const uint16_t*>(shared->x_bf16);
        sh_args.gw               = static_cast<const uint16_t*>(shared->gate_w);
        sh_args.uw               = static_cast<const uint16_t*>(shared->up_w);
        sh_args.ginp             = static_cast<const uint16_t*>(shared->gate_inp);
        sh_args.mid              = static_cast<uint16_t*>(shared->mid_bf16);
        sh_args.sg               = static_cast<float*>(shared->sg_f32);
        sh_args.T                = p.num_rows;
        sh_args.Is               = shared->Is;
        sh_args.routed_gy_limit  = total_pairs;
        sh_args.gx_routed        = nb_i;
        sh_args.z_stride         = num_splits;
    }

    const auto* a     = static_cast<const int8_t*>(a_i8);
    const auto* sc    = static_cast<const float*>(scale_blk_f32);
    const auto* ws    = static_cast<const float*>(weighted_suma_f32);
    const auto* eids  = static_cast<const int32_t*>(expert_ids_i32);
    const auto* ewts  = static_cast<const float*>(expert_wts_f32);
    const auto* slab  = static_cast<const uint32_t*>(w13_streams);
    const auto* sr    = static_cast<const float*>(w13_srow_f32);
    const auto* os    = static_cast<const uint32_t*>(w13_osigns_u32);
    auto*       mid_b = static_cast<uint16_t*>(mid_bf16_tmp);
    auto*       sk_p  = static_cast<float*>(splitk_ws);

    (void)gy_shared;
    if (do_shared) {
        const uint32_t rows_sh   = shared->Is + 1u;
        const uint32_t sh_blocks = (p.num_rows == 1u) ? ((rows_sh + 3u) / 4u) : ((rows_sh + 1u) / 2u);
        hipLaunchKernelGGL(k_fitq2_bf16_shared_gate_up_only,
                           dim3(sh_blocks), dim3(256), 0, s, sh_args, p.hidden_size);
    }
    if (num_splits > 1u && (mask & (mask - 1u)) != 0u) {
        // Mixed-code layer: single launch handles all active expert codes (eliminates up to 14 launches/layer).
        hipLaunchKernelGGL(k_fitq2_moe_w13_het_a8_simt_splitk_p1_any,
                           dim3(nb_i, total_pairs, num_splits), dim3(256), 0, s,
                           a, sc, eids, slab, w13_desc, sk_p,
                           p.num_rows, p.topk, p.hidden_size, p.inter_size, b_a8, num_splits);
    } else {
        auto launch_ct = [&](auto ct_tag) {
            constexpr int CT = decltype(ct_tag)::value;
            if ((mask & (1u << CT)) == 0u) return;
            const dim3 grid(nb_i, total_pairs, num_splits);
            dispatch_moe_w13_simt_ct<CT, false>(s, a, sc, ws, eids, ewts, slab, w13_desc, sr, os,
                                                mid_b, sk_p, num_splits, b_a8, p, sh_args, grid);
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

    if (num_splits > 1u) {
        const bool fuse_p2_q128 =
            (w2_rot_in == 128u && fitq2_eff_a8_block(p.inter_size, p.a8_block_size) == 128u &&
             (p.inter_size & 127u) == 0u && p.inter_size <= 512u && w2_sign_in_u32 != nullptr);
        if (fuse_p2_q128) {
            hipLaunchKernelGGL(k_fitq2_moe_w13_het_a8_simt_splitk_p2_q128,
                               dim3(total_pairs), dim3(256), 0, s,
                               sk_p, ws, eids, ewts, w13_desc, sr, os,
                               static_cast<const uint32_t*>(w2_sign_in_u32),
                               static_cast<int8_t*>(mid_a8_out),
                               static_cast<float*>(mid_scale_blk_out),
                               static_cast<float*>(mid_wsuma_out),
                               p.num_rows, p.topk, p.inter_size, p.rot_out, num_splits,
                               p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
            return;
        }
        hipLaunchKernelGGL(k_fitq2_moe_w13_het_a8_simt_splitk_p2,
                           dim3(nb_i, total_pairs), dim3(128), 0, s,
                           sk_p, ws, eids, ewts, w13_desc, sr, os, mid_b,
                           p.num_rows, p.topk, p.inter_size, p.rot_out, num_splits,
                           p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
    }

    // Fused per-expert `w2` R_in + block-128 A8 quantization of `mid_bf16_tmp`
    fitq2_dev::launch_fitq2_rotate_quant_a8_b128_expert(stream, mid_bf16_tmp, expert_ids_i32, false,
                                                        p.num_experts, w2_sign_in_u32,
                                                        mid_a8_out, mid_scale_blk_out, mid_wsuma_out,
                                                        total_pairs, p.inter_size, w2_rot_in, p.a8_block_size);
}

void launch_fitq2_moe_w2_het_a8_simt_combine(void* stream,
                                             const void* mid_a8,
                                             const void* mid_scale_blk_f32,
                                             const void* mid_wsuma_f32,
                                             const void* expert_ids_i32,
                                             const void* w2_streams,
                                             const Fitq2ExpertDesc* w2_desc,
                                             const void* w2_srow_f32,
                                             const void* w2_osigns_u32,
                                             void* y_out,
                                             bool out_is_f32,
                                             const Fitq2MoeParams& p,
                                             void* splitk_ws,
                                             uint64_t splitk_ws_bytes,
                                             const FitqBf16SharedArgs* shared) {
    const uint32_t total_pairs = p.num_rows * p.topk;
    if (total_pairs == 0u || p.hidden_size == 0u || p.inter_size == 0u) return;

    auto s                  = static_cast<hipStream_t>(stream);
    const uint32_t b_a8     = fitq2_eff_a8_block(p.inter_size, p.a8_block_size);
    const uint32_t num_blks = p.inter_size / b_a8;
    const uint32_t nb_h     = (p.hidden_size + 127u) / 128u;
    const uint32_t mask     = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;

    const bool do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    Fitq2SimtSharedDownArgs sh_args{};
    if (do_shared) {
        sh_args.mid           = static_cast<const uint16_t*>(shared->mid_bf16);
        sh_args.sg            = static_cast<const float*>(shared->sg_f32);
        sh_args.down_w        = static_cast<const uint16_t*>(shared->down_w);
        sh_args.sh_out        = shared->sh_out;
        sh_args.Is            = shared->Is;
        sh_args.sh_out_is_f32 = shared->sh_out_is_f32 ? 1u : 0u;
    }

    const auto* ma   = static_cast<const int8_t*>(mid_a8);
    const auto* msc  = static_cast<const float*>(mid_scale_blk_f32);
    const auto* mws  = static_cast<const float*>(mid_wsuma_f32);
    const auto* eids = static_cast<const int32_t*>(expert_ids_i32);
    const auto* slab = static_cast<const uint32_t*>(w2_streams);
    const auto* sr   = static_cast<const float*>(w2_srow_f32);
    const auto* os   = static_cast<const uint32_t*>(w2_osigns_u32);

    // Split-K path when scratch fits fixed `8u` rows (so `R=1 == R=4 == R=8` is 0-bit-diff!).
    uint32_t num_splits = 0u;
    if (splitk_ws != nullptr && p.num_rows <= 8u) {
        const uint64_t bytes_per_split = 8ULL * p.topk * p.hidden_size * sizeof(float);
        if (num_blks >= 4u && splitk_ws_bytes >= 4ULL * bytes_per_split) {
            num_splits = 4u;
        } else if (splitk_ws_bytes >= bytes_per_split) {
            num_splits = 1u;
        }
    }

    if (num_splits >= 1u) {
        auto* sk_p = static_cast<float*>(splitk_ws);
        if ((mask & (mask - 1u)) != 0u) {
            hipLaunchKernelGGL(k_fitq2_moe_w2_het_a8_simt_splitk_p1_any,
                               dim3(nb_h, total_pairs, num_splits), dim3(256), 0, s,
                               ma, msc, eids, slab, w2_desc, sk_p,
                               p.num_rows, p.topk, p.hidden_size, p.inter_size, b_a8, num_splits);
        } else {
            auto launch_p1 = [&](auto ct_tag) {
                constexpr int CT = decltype(ct_tag)::value;
                if ((mask & (1u << CT)) == 0u) return;
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_simt_splitk_p1<CT>),
                                   dim3(nb_h, total_pairs, num_splits), dim3(256), 0, s,
                                   ma, msc, eids, slab, w2_desc, sk_p,
                                   p.num_rows, p.topk, p.hidden_size, p.inter_size, b_a8, num_splits);
            };
            launch_p1(std::integral_constant<int, 0>{});
            launch_p1(std::integral_constant<int, 1>{});
            launch_p1(std::integral_constant<int, 2>{});
            launch_p1(std::integral_constant<int, 3>{});
            launch_p1(std::integral_constant<int, 4>{});
            launch_p1(std::integral_constant<int, 5>{});
            launch_p1(std::integral_constant<int, 6>{});
            launch_p1(std::integral_constant<int, 7>{});
            launch_p1(std::integral_constant<int, 8>{});
            launch_p1(std::integral_constant<int, 9>{});
            launch_p1(std::integral_constant<int, 10>{});
            launch_p1(std::integral_constant<int, 11>{});
            launch_p1(std::integral_constant<int, 12>{});
            launch_p1(std::integral_constant<int, 13>{});
            launch_p1(std::integral_constant<int, 14>{});
        }

        if (do_shared) {
            if (shared->Is <= 256u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_simt_splitk_p2_combine<true, 1u>),
                                   dim3(nb_h, p.num_rows), dim3(256), 0, s,
                                   sk_p, mws, eids, w2_desc, sr, os, y_out,
                                   p.num_rows, p.topk, p.hidden_size, p.rot_out, num_splits, out_is_f32, sh_args);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_simt_splitk_p2_combine<true, 2u>),
                                   dim3(nb_h, p.num_rows), dim3(256), 0, s,
                                   sk_p, mws, eids, w2_desc, sr, os, y_out,
                                   p.num_rows, p.topk, p.hidden_size, p.rot_out, num_splits, out_is_f32, sh_args);
            }
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_simt_splitk_p2_combine<false, 1u>),
                               dim3(nb_h, p.num_rows), dim3(256), 0, s,
                               sk_p, mws, eids, w2_desc, sr, os, y_out,
                               p.num_rows, p.topk, p.hidden_size, p.rot_out, num_splits, out_is_f32, sh_args);
        }
        return;
    }

    // Zero-workspace single-pass combine (works for any R, topk, and heterogeneous code mix)
    if (do_shared) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_simt_combine_single<false, 1u>),
                           dim3(nb_h, p.num_rows), dim3(256), 0, s,
                           ma, msc, mws, eids, slab, w2_desc, sr, os, sh_args.sh_out,
                           p.num_rows, p.topk, p.hidden_size, p.inter_size, p.rot_out, b_a8,
                           sh_args.sh_out_is_f32 != 0u, sh_args);
        if (shared->Is <= 256u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_bf16_shared_down_add_only<1u>),
                               dim3(nb_h, p.num_rows), dim3(256), 0, s,
                               static_cast<const float*>(sh_args.sh_out),
                               static_cast<const uint16_t*>(sh_args.sh_out),
                               sh_args.sh_out_is_f32 != 0u, sh_args, p.num_rows, p.hidden_size);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_bf16_shared_down_add_only<2u>),
                               dim3(nb_h, p.num_rows), dim3(256), 0, s,
                               static_cast<const float*>(sh_args.sh_out),
                               static_cast<const uint16_t*>(sh_args.sh_out),
                               sh_args.sh_out_is_f32 != 0u, sh_args, p.num_rows, p.hidden_size);
        }
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_het_a8_simt_combine_single<false, 1u>),
                           dim3(nb_h, p.num_rows), dim3(256), 0, s,
                           ma, msc, mws, eids, slab, w2_desc, sr, os, y_out,
                           p.num_rows, p.topk, p.hidden_size, p.inter_size, p.rot_out, b_a8, out_is_f32, sh_args);
    }
}

void launch_fitq2_moe_gather_a8_b128(void* stream,
                                     const void* a_i8,
                                     const void* scale_blk_f32,
                                     const void* weighted_suma_f32,
                                     const void* wts_f32,
                                     const void* src_pair_i32,
                                     void* a_sorted_i8,
                                     void* scale_blk_sorted_f32,
                                     void* wsuma_sorted_f32,
                                     void* wts_sorted_f32,
                                     uint32_t P,
                                     uint32_t topk,
                                     uint32_t H,
                                     uint32_t num_blks) {
    if (P == 0u || topk == 0u || H == 0u) return;
    auto s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq2_moe_gather_a8_b128,
                       dim3(P), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(scale_blk_f32),
                       static_cast<const float*>(weighted_suma_f32),
                       static_cast<const float*>(wts_f32),
                       static_cast<const int32_t*>(src_pair_i32),
                       static_cast<int8_t*>(a_sorted_i8),
                       static_cast<float*>(scale_blk_sorted_f32),
                       static_cast<float*>(wsuma_sorted_f32),
                       static_cast<float*>(wts_sorted_f32),
                       P, topk, H, num_blks);
}

} // namespace magneto::kernels
